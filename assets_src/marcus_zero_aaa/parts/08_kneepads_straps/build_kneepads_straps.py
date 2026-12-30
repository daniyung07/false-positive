"""Build Sgt. Marcus 'Zero' Cole — Part 08: Integrated Crye-Style Tactical Kneepads,
Black Stretch Gussets & Dual Rear Elastic Cinch Straps (Blender 5.3.1).

Outputs inside parts/08_kneepads_straps/:
  - kneepads_straps.blend   (isolated collection PART_KNEEPADS_STRAPS ONLY)
  - metadata.json           (exact patella centers, strap Z bands, radial clearances, bounds)
  - _self_qa_metrics.json   (automated Gates 1/2/3/7/8 + clearance checks)

Interface Contract (00_base_body/base_body.blend: knee_z = 0.5358 m, mid = 0.0000 m):
  - Pants (07_combat_pants_legs) sit at +6..9 mm outside base_body knee surface.
  - Black stretch-nylon gusset inner face sits at +9.6..10.2 mm, outer at +13.4 mm (~3.8 mm thick).
  - Molded polymer hard-shell kneecap nests inside gusset collar pocket from +12.0 mm lip
    up to +21.5 mm sculpted patella dome with raised outer rim, recessed channel, and 4 crisp
    horizontal curved traction ridges.
  - Dual horizontal rear elastic cinch straps (24 mm tall x 3.6 mm thick) wrap behind EACH knee:
      upper strap Z ~ 0.583..0.607 m (center 0.595 m)
      lower strap Z ~ 0.494..0.518 m (center 0.506 m)
    at +10.2..13.8 mm outside base_body back-of-knee surface, terminating into beveled
    matte-black nylon keeper loops + stitched anchor tabs on both lateral & medial gusset wings.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
TEX_DIR = PART_DIR / "textures"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
BASE_BODY_META = ASSET_DIR / "parts" / "00_base_body" / "metadata.json"
PANTS_META = ASSET_DIR / "parts" / "07_combat_pants_legs" / "metadata.json"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from common_utils import (
    MIN_ROUGHNESS,
    apply_smooth_by_angle,
    ensure_collection,
    link_to_collection,
    load_blueprint,
    reset_scene,
    sanitize_mesh,
)

COL_NAME = "PART_KNEEPADS_STRAPS"
KNEE_Z_DEFAULT = 0.5358


# ---------------------------------------------------------------------------
# 1. Texture-Backed Realistic PBR Materials (Blender 5.3.1, OpenGL +Y, sheen=0)
# ---------------------------------------------------------------------------

def _load_image(filename: str, colorspace: str) -> bpy.types.Image:
    path = TEX_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing texture: {path}; run generate_textures.py first")
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def _make_textured_pbr(
    name: str,
    prefix: str,
    uv_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    normal_strength: float = 0.85,
    metallic: float = 0.0,
    specular_ior: float = 0.42,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.35,
    ao_dark: float = 0.45,
    ao_dist: float = 0.045,
    rough_bias: float = 0.0,
    rough_min: float = 0.35,
    rough_max: float = 0.94,
    use_wear_attr: bool = False,
    wear_dust_rgb: tuple[float, float, float] = (0.145, 0.148, 0.132),
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (820, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (460, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1080, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-860, 0)
    mp.inputs["Scale"].default_value = uv_scale
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    # Albedo (sRGB)
    tex_alb = nt.nodes.new("ShaderNodeTexImage")
    tex_alb.location = (-560, 260)
    tex_alb.image = _load_image(f"{prefix}_albedo.png", "sRGB")
    nt.links.new(mp.outputs["Vector"], tex_alb.inputs["Vector"])

    col_out = tex_alb.outputs["Color"]

    # Optional per-vertex concrete dust / abrasion wear blend (used on hard shell!)
    wear_fac_out = None
    if use_wear_attr:
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "wear_mask"
        attr.location = (-560, 520)

        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-340, 520)
        nt.links.new(attr.outputs["Color"], sep.inputs["Color"])

        # Break up vertex wear gradient with fine world/object noise
        wnoise = nt.nodes.new("ShaderNodeTexNoise")
        wnoise.location = (-560, 720)
        wnoise.inputs["Scale"].default_value = 38.0
        wnoise.inputs["Detail"].default_value = 7.0
        wnoise.inputs["Roughness"].default_value = 0.65
        nt.links.new(tc.outputs["Object"], wnoise.inputs["Vector"])

        mult_w = nt.nodes.new("ShaderNodeMath")
        mult_w.operation = "MULTIPLY"
        mult_w.use_clamp = True
        mult_w.location = (-140, 560)
        nt.links.new(sep.outputs["Red"], mult_w.inputs[0])

        mr_w = nt.nodes.new("ShaderNodeMapRange")
        mr_w.location = (-340, 720)
        mr_w.inputs["From Min"].default_value = 0.25
        mr_w.inputs["From Max"].default_value = 0.82
        mr_w.inputs["To Min"].default_value = 0.32
        mr_w.inputs["To Max"].default_value = 1.0
        nt.links.new(wnoise.outputs["Fac"], mr_w.inputs["Value"])
        nt.links.new(mr_w.outputs["Result"], mult_w.inputs[1])

        mix_dust = nt.nodes.new("ShaderNodeMix")
        mix_dust.data_type = "RGBA"
        mix_dust.blend_type = "MIX"
        mix_dust.location = (60, 320)
        nt.links.new(mult_w.outputs["Value"], mix_dust.inputs["Factor"])
        nt.links.new(col_out, mix_dust.inputs["A"])
        mix_dust.inputs["B"].default_value = (*wear_dust_rgb, 1.0)
        col_out = mix_dust.outputs["Result"]
        wear_fac_out = mult_w.outputs["Value"]

        # Slight darkening inside crevices via Green channel (cavity)
        mix_cav = nt.nodes.new("ShaderNodeMix")
        mix_cav.data_type = "RGBA"
        mix_cav.blend_type = "MULTIPLY"
        mix_cav.location = (220, 300)
        nt.links.new(sep.outputs["Green"], mix_cav.inputs["Factor"])
        nt.links.new(col_out, mix_cav.inputs["A"])
        mix_cav.inputs["B"].default_value = (0.38, 0.40, 0.42, 1.0)
        col_out = mix_cav.outputs["Result"]

    # Crevice Ambient Occlusion grounding
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.location = (-140, 260)
    ao.samples = 8
    ao.inputs["Distance"].default_value = ao_dist

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.location = (240, 140)
    mix_ao.inputs["Factor"].default_value = ao_dark
    nt.links.new(col_out, mix_ao.inputs["A"])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

    # Roughness (Non-Color, strictly clamped >= 0.045)
    tex_rgh = nt.nodes.new("ShaderNodeTexImage")
    tex_rgh.location = (-560, -20)
    tex_rgh.image = _load_image(f"{prefix}_roughness.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], tex_rgh.inputs["Vector"])

    r_out = tex_rgh.outputs["Color"]
    if rough_bias != 0.0:
        add_r = nt.nodes.new("ShaderNodeMath")
        add_r.operation = "ADD"
        add_r.location = (-220, -40)
        nt.links.new(r_out, add_r.inputs[0])
        add_r.inputs[1].default_value = rough_bias
        r_out = add_r.outputs["Value"]

    if wear_fac_out is not None:
        mix_wr = nt.nodes.new("ShaderNodeMix")
        mix_wr.data_type = "FLOAT"
        mix_wr.location = (40, -60)
        nt.links.new(wear_fac_out, mix_wr.inputs["Factor"])
        nt.links.new(r_out, mix_wr.inputs["A"])
        mix_wr.inputs["B"].default_value = 0.84  # matte concrete dust raises roughness
        r_out = mix_wr.outputs["Result"]

    clamp_r = nt.nodes.new("ShaderNodeClamp")
    clamp_r.location = (240, -60)
    clamp_r.inputs["Min"].default_value = max(MIN_ROUGHNESS, rough_min)
    clamp_r.inputs["Max"].default_value = min(0.98, rough_max)
    nt.links.new(r_out, clamp_r.inputs["Value"])
    nt.links.new(clamp_r.outputs["Result"], bsdf.inputs["Roughness"])

    # Normal (Non-Color, OpenGL +Y tangent space)
    tex_nrm = nt.nodes.new("ShaderNodeTexImage")
    tex_nrm.location = (-560, -320)
    tex_nrm.image = _load_image(f"{prefix}_normal.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], tex_nrm.inputs["Vector"])

    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.location = (40, -280)
    nmap.space = "TANGENT"
    nmap.uv_map = "UVMap"
    nmap.inputs["Strength"].default_value = normal_strength
    nt.links.new(tex_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = specular_ior
    bsdf.inputs["Sheen Weight"].default_value = 0.0  # Gate: keep sheen 0 for clean UHD PBR
    bsdf.inputs["Coat Weight"].default_value = coat_weight
    bsdf.inputs["Coat Roughness"].default_value = max(MIN_ROUGHNESS, coat_roughness)
    return mat


def _make_stitch_material(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (400, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 0)
    # Dark slate-grey heavy-duty bonded nylon thread (reads cleanly on #232A31 gusset)
    bsdf.inputs["Base Color"].default_value = (0.068, 0.075, 0.084, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.80
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.30
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Roughness"].default_value = 0.38
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_piping_material(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (400, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 0)
    # Subtle darker cord piping lip outlining the gusset panel
    bsdf.inputs["Base Color"].default_value = (0.015, 0.019, 0.024, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.78
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.36
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Roughness"].default_value = 0.38
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# 2. Base-Body (+ Optional Pants) Leg Surface Sampler (Separate L/R BVHs)
# ---------------------------------------------------------------------------

class LegSurfaceSampler:
    """Smooth radial sampler around one leg axis of Marcus_BaseBody, floored against 07_combat_pants_legs."""

    def __init__(
        self,
        body_obj: bpy.types.Object,
        side: int,
        knee_z: float,
        pants_objs: list[bpy.types.Object] | None = None,
    ):
        """side = +1 for LEFT (+X), -1 for RIGHT (-X)."""
        self.side = int(side)
        self.knee_z = float(knee_z)
        self.bvh = self._build_half_leg_bvh(body_obj, side)
        self.pants_bvh = self._build_half_pants_bvh(pants_objs or [], side) if pants_objs else None
        self.z_centers = self._measure_axis_centers(body_obj, side)
        self.z_min = 0.38
        self.z_max = 0.70
        self.n_th = 144
        self.n_z = 65
        self._build_radius_grid()

    @staticmethod
    def _build_half_leg_bvh(body_obj: bpy.types.Object, side: int) -> BVHTree:
        mw = body_obj.matrix_world
        bm = bmesh.new()
        bm.from_mesh(body_obj.data)
        bm.transform(mw)
        drop = [v for v in bm.verts if (v.co.x * side < 0.008) or v.co.z < 0.25 or v.co.z > 0.82]
        if drop:
            bmesh.ops.delete(bm, geom=drop, context="VERTS")
        bm.normal_update()
        tree = BVHTree.FromBMesh(bm)
        bm.free()
        return tree

    @staticmethod
    def _build_half_pants_bvh(pants_objs: list[bpy.types.Object], side: int) -> BVHTree | None:
        bm_all = bmesh.new()
        for o in pants_objs:
            if o.type != "MESH":
                continue
            # Skip upper thigh cargo pockets & lower calf pockets outside knee band (Z 0.42..0.645)
            bm = bmesh.new()
            bm.from_mesh(o.data)
            bm.transform(o.matrix_world)
            drop = [v for v in bm.verts if (v.co.x * side < 0.008) or v.co.z < 0.38 or v.co.z > 0.665]
            if drop:
                bmesh.ops.delete(bm, geom=drop, context="VERTS")
            if len(bm.faces) > 0:
                vmap = {v: bm_all.verts.new(v.co) for v in bm.verts}
                for f in bm.faces:
                    try:
                        bm_all.faces.new([vmap[v] for v in f.verts])
                    except ValueError:
                        pass
            bm.free()
        if len(bm_all.faces) == 0:
            bm_all.free()
            return None
        bm_all.normal_update()
        tree = BVHTree.FromBMesh(bm_all)
        bm_all.free()
        return tree

    @staticmethod
    def _measure_axis_centers(body_obj: bpy.types.Object, side: int) -> list[tuple[float, float, float]]:
        mw = body_obj.matrix_world
        pts = [mw @ v.co for v in body_obj.data.vertices if (mw @ v.co).x * side > 0.015 and 0.30 <= (mw @ v.co).z <= 0.76]
        centers = []
        for k in range(24):
            zt = 0.34 + (0.72 - 0.34) * (k / 23.0)
            band = [p for p in pts if abs(p.z - zt) < 0.018]
            if len(band) >= 6:
                cx = sum(p.x for p in band) / len(band)
                cy = sum(p.y for p in band) / len(band)
                centers.append((zt, cx, cy))
        sm = []
        for i in range(len(centers)):
            wsum = xsum = ysum = 0.0
            for j in range(max(0, i - 2), min(len(centers), i + 3)):
                w = 1.0 - abs(j - i) * 0.28
                wsum += w
                xsum += centers[j][1] * w
                ysum += centers[j][2] * w
            sm.append((centers[i][0], xsum / wsum, ysum / wsum))
        return sm

    def axis_center(self, z: float) -> Vector:
        zc = self.z_centers
        if z <= zc[0][0]:
            return Vector((zc[0][1], zc[0][2], z))
        if z >= zc[-1][0]:
            return Vector((zc[-1][1], zc[-1][2], z))
        for i in range(len(zc) - 1):
            z0, x0, y0 = zc[i]
            z1, x1, y1 = zc[i + 1]
            if z0 <= z <= z1:
                t = (z - z0) / max(1e-8, z1 - z0)
                return Vector((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, z))
        return Vector((zc[-1][1], zc[-1][2], z))

    def dir_vec(self, theta: float) -> Vector:
        return Vector((self.side * math.sin(theta), -math.cos(theta), 0.0))

    def _raw_radius_bvh(self, tree: BVHTree, theta: float, z: float, fallback: float = 0.060) -> float:
        c = self.axis_center(z)
        d = self.dir_vec(theta)
        origin = c + d * 0.24
        hit, _nrm, _idx, _dist = tree.ray_cast(origin, -d, 0.30)
        if hit is not None:
            r = (hit - c).dot(d)
            if 0.025 < r < 0.145:
                return r
        return fallback

    def _build_radius_grid(self) -> None:
        raw = [[0.0] * self.n_th for _ in range(self.n_z)]
        raw_p = [[0.0] * self.n_th for _ in range(self.n_z)]
        for iz in range(self.n_z):
            z = self.z_min + (self.z_max - self.z_min) * (iz / (self.n_z - 1))
            for it in range(self.n_th):
                th = -math.pi + (2.0 * math.pi * it) / self.n_th
                rb = self._raw_radius_bvh(self.bvh, th, z, fallback=0.060)
                raw[iz][it] = rb
                if self.pants_bvh is not None:
                    raw_p[iz][it] = max(rb + 0.0045, self._raw_radius_bvh(self.pants_bvh, th, z, fallback=rb + 0.008))
                else:
                    raw_p[iz][it] = rb + 0.0085

        def _smooth(grid: list[list[float]], passes: int) -> list[list[float]]:
            cur = [row[:] for row in grid]
            for _ in range(passes):
                nxt = [[0.0] * self.n_th for _ in range(self.n_z)]
                for iz in range(self.n_z):
                    for it in range(self.n_th):
                        nxt[iz][it] = (
                            cur[iz][it] * 0.40
                            + cur[iz][(it - 1) % self.n_th] * 0.15
                            + cur[iz][(it + 1) % self.n_th] * 0.15
                            + cur[max(0, iz - 1)][it] * 0.15
                            + cur[min(self.n_z - 1, iz + 1)][it] * 0.15
                        )
                cur = nxt
            return [
                [max(cur[iz][it], grid[iz][it]) for it in range(self.n_th)]
                for iz in range(self.n_z)
            ]

        self.raw_grid = raw
        self.raw_pants_grid = raw_p
        # Body smooth surface + smooth pants outer envelope (never below raw pants!)
        self.smooth_grid = _smooth(raw, passes=2)
        self.pants_smooth_grid = _smooth(raw_p, passes=3)
        # Unified conformal base surface sitting cleanly outside BOTH body+9.6mm AND pants+1.4mm!
        self.fit_base_grid = [
            [max(self.smooth_grid[iz][it], self.pants_smooth_grid[iz][it] - 0.0082) for it in range(self.n_th)]
            for iz in range(self.n_z)
        ]

    @staticmethod
    def _bilinear(grid: list[list[float]], z_min: float, z_max: float, n_z: int, n_th: int, theta: float, z: float) -> float:
        zc = max(z_min, min(z_max, z))
        fz = ((zc - z_min) / (z_max - z_min)) * (n_z - 1)
        iz0 = min(n_z - 2, max(0, int(fz)))
        tz = fz - iz0

        th_w = ((theta + math.pi) % (2.0 * math.pi)) / (2.0 * math.pi) * n_th
        it0 = int(th_w) % n_th
        it1 = (it0 + 1) % n_th
        tt = th_w - math.floor(th_w)

        r00 = grid[iz0][it0]
        r10 = grid[iz0][it1]
        r01 = grid[iz0 + 1][it0]
        r11 = grid[iz0 + 1][it1]
        r0 = r00 * (1.0 - tt) + r10 * tt
        r1 = r01 * (1.0 - tt) + r11 * tt
        return r0 * (1.0 - tz) + r1 * tz

    def sample_radius(self, theta: float, z: float, use_raw: bool = False) -> float:
        # When not requesting raw base_body, return conformal fit base so gusset/shell/straps
        # clear BOTH base_body (+9.6..12mm) AND sculpted 07_combat_pants_legs cloth folds!
        grid = self.raw_grid if use_raw else self.fit_base_grid
        return self._bilinear(grid, self.z_min, self.z_max, self.n_z, self.n_th, theta, z)

    def sample_pants_radius(self, theta: float, z: float) -> float:
        return self._bilinear(self.pants_smooth_grid, self.z_min, self.z_max, self.n_z, self.n_th, theta, z)

    def sample_point(self, theta: float, z: float, dr: float = 0.0) -> Vector:
        c = self.axis_center(z)
        r = self.sample_radius(theta, z) + dr
        return c + self.dir_vec(theta) * r

    def sample_normal(self, theta: float, z: float, dr: float = 0.0) -> Vector:
        dth = 0.04
        dz = 0.005
        p_t0 = self.sample_point(theta - dth, z, dr)
        p_t1 = self.sample_point(theta + dth, z, dr)
        p_z0 = self.sample_point(theta, z - dz, dr)
        p_z1 = self.sample_point(theta, z + dz, dr)
        n = (p_t1 - p_t0).cross(p_z1 - p_z0)
        if n.length < 1e-8:
            return self.dir_vec(theta)
        n.normalize()
        if n.dot(self.dir_vec(theta)) < 0.0:
            n.negate()
        return n

    def raw_clearance(self, world_pt: Vector) -> float:
        loc, nrm, _i, _d = self.bvh.find_nearest(world_pt)
        if loc is None or nrm is None:
            return 0.0
        return (world_pt - loc).dot(nrm)

    def pants_clearance(self, world_pt: Vector) -> float | None:
        if self.pants_bvh is None:
            return None
        loc, nrm, _i, _d = self.pants_bvh.find_nearest(world_pt)
        if loc is None or nrm is None:
            return None
        return (world_pt - loc).dot(nrm)


# ---------------------------------------------------------------------------
# 3. Math Curves & Clean Manifold Quad-Slab Helpers
# ---------------------------------------------------------------------------

def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(1e-8, edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def catmull_rom_closed(ctrl: list[tuple[float, float]], samples: int) -> list[tuple[float, float]]:
    n = len(ctrl)
    out = []
    for k in range(samples):
        s = (k / samples) * n
        i = int(s) % n
        t = s - math.floor(s)
        p0 = ctrl[(i - 1) % n]
        p1 = ctrl[i]
        p2 = ctrl[(i + 1) % n]
        p3 = ctrl[(i + 2) % n]
        t2, t3 = t * t, t * t * t
        x = 0.5 * (
            (2.0 * p1[0])
            + (-p0[0] + p2[0]) * t
            + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
            + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
        )
        y = 0.5 * (
            (2.0 * p1[1])
            + (-p0[1] + p2[1]) * t
            + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
            + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
        )
        out.append((x, y))
    return out


def point_in_poly(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def signed_dist_poly(x: float, y: float, poly: list[tuple[float, float]]) -> float:
    """Negative inside, positive outside."""
    best2 = float("inf")
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        dx, dy = x1 - x0, y1 - y0
        l2 = dx * dx + dy * dy
        t = 0.0 if l2 < 1e-12 else max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / l2))
        px, py = x0 + dx * t, y0 + dy * t
        d2 = (x - px) ** 2 + (y - py) ** 2
        if d2 < best2:
            best2 = d2
    d = math.sqrt(best2)
    return -d if point_in_poly(x, y, poly) else d


def build_polar_patch_solid(
    name: str,
    sampler: LegSurfaceSampler,
    boundary_fn,
    dr_inner_fn,
    dr_outer_fn,
    uv_scale_m: float = 0.14,
    n_rings: int = 18,
    n_ang: int = 64,
    bevel_rings: int = 2,
    wear_fn=None,
    mat: bpy.types.Material | None = None,
    col: bpy.types.Collection | None = None,
) -> tuple[bpy.types.Object, list[tuple[float, float]]]:
    """Build a watertight, pure-quad closed patch mapped cleanly to a smooth star-shaped (theta, z) contour.

    Zero stair-step trimming! All boundary rings follow the exact silhouette edge cleanly,
    with concentric interior rings transitioning smoothly to a tiny quad-capped center pole?
    Better: use a 4-quad-capped concentric hub (zero triangles!) or tiny inner grid — here we use
    an inner rounded square grid morphed smoothly into concentric polar rings for 100% pure quads
    AND zero pole pinching!
    """
    # Sample boundary curve in (theta, z) space
    # Center of star parameterization (0, knee_z)
    th0, z0 = 0.0, sampler.knee_z
    bnd = [boundary_fn(2.0 * math.pi * k / n_ang) for k in range(n_ang)]

    # Build normalized grid via disk-to-square (Shirley-Chiu / FG elliptical grid) so TOPOLOGY = PURE QUADS!
    # side_n must be even and = n_ang // 4
    assert n_ang % 4 == 0
    m = n_ang // 4  # quads per side of square disk -> 4*m perimeter verts!

    def disk_uv_to_polar(sx: float, sy: float) -> tuple[float, float]:
        """Map square [-1,1]^2 smoothly onto unit disk (r, phi) with low corner distortion."""
        r_sq = sx * sx + sy * sy
        if r_sq < 1e-12:
            return 0.0, 0.0
        # Elliptical mapping (Nowell / Fong): crisp rounded edges, uniform center quads
        dx = sx * math.sqrt(max(0.0, 1.0 - 0.5 * sy * sy))
        dy = sy * math.sqrt(max(0.0, 1.0 - 0.5 * sx * sx))
        r = math.sqrt(dx * dx + dy * dy)
        phi = math.atan2(dy, dx)
        if phi < 0.0:
            phi += 2.0 * math.pi
        return min(1.0, r), phi

    def eval_tz(r_norm: float, phi: float) -> tuple[float, float]:
        bx, bz = boundary_fn(phi)
        return th0 + (bx - th0) * r_norm, z0 + (bz - z0) * r_norm

    # Compute exact grid coords on front & back surfaces
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    wear_layer = bm.loops.layers.color.new("wear_mask") if wear_fn is not None else None

    def make_uv_wear(th: float, z: float, r_norm: float, phi: float):
        # Metric-friendly UV mapping centered at patella
        r_ref = sampler.sample_radius(0.0, z0) + 0.015
        u = (th * r_ref) / uv_scale_m + 0.5
        v = (z - z0) / uv_scale_m + 0.5
        w = wear_fn(th, z, r_norm, phi) if wear_fn is not None else (0.0, 0.0, 0.0, 1.0)
        return (u, v), w

    # Front (outer) grid (m+1) x (m+1)
    top_v = [[None] * (m + 1) for _ in range(m + 1)]
    bot_v = [[None] * (m + 1) for _ in range(m + 1)]
    top_meta = [[None] * (m + 1) for _ in range(m + 1)]
    bot_meta = [[None] * (m + 1) for _ in range(m + 1)]

    for iy in range(m + 1):
        sy = -1.0 + 2.0 * (iy / m)
        for ix in range(m + 1):
            sx = -1.0 + 2.0 * (ix / m)
            r_n, phi = disk_uv_to_polar(sx, sy)
            th, z = eval_tz(r_n, phi)
            dr_o = dr_outer_fn(th, z, r_n, phi)
            dr_i = dr_inner_fn(th, z, r_n, phi)
            po = sampler.sample_point(th, z, dr_o)
            pi = sampler.sample_point(th, z, dr_i)
            top_v[iy][ix] = bm.verts.new(po)
            bot_v[iy][ix] = bm.verts.new(pi)
            top_meta[iy][ix] = make_uv_wear(th, z, r_n, phi)
            bot_meta[iy][ix] = make_uv_wear(th, z, r_n, phi)

    # Outer & inner faces
    for iy in range(m):
        for ix in range(m):
            f_top = bm.faces.new((top_v[iy][ix], top_v[iy][ix + 1], top_v[iy + 1][ix + 1], top_v[iy + 1][ix]))
            meta_t = (top_meta[iy][ix], top_meta[iy][ix + 1], top_meta[iy + 1][ix + 1], top_meta[iy + 1][ix])
            for lp, (uv, wm) in zip(f_top.loops, meta_t):
                lp[uv_layer].uv = uv
                if wear_layer is not None:
                    lp[wear_layer] = wm

            f_bot = bm.faces.new((bot_v[iy][ix], bot_v[iy + 1][ix], bot_v[iy + 1][ix + 1], bot_v[iy][ix + 1]))
            meta_b = (bot_meta[iy][ix], bot_meta[iy + 1][ix], bot_meta[iy + 1][ix + 1], bot_meta[iy][ix + 1])
            for lp, (uv, wm) in zip(f_bot.loops, meta_b):
                lp[uv_layer].uv = uv
                if wear_layer is not None:
                    lp[wear_layer] = (0.0, 0.25, 0.0, 1.0)

    # Ordered perimeter indices (CCW in (sx, sy))
    perim_coords = (
        [(ix, 0) for ix in range(m)]
        + [(m, iy) for iy in range(m)]
        + [(ix, m) for ix in range(m, 0, -1)]
        + [(0, iy) for iy in range(m, 0, -1)]
    )

    # Build rounded beveled sidewall rings connecting outer perimeter to inner perimeter
    rings_side = [[top_v[iy][ix] for (ix, iy) in perim_coords]]
    rings_meta = [[top_meta[iy][ix] for (ix, iy) in perim_coords]]
    if bevel_rings >= 1:
        for br in range(1, bevel_rings + 1):
            ang_b = (math.pi * br) / (bevel_rings + 1)
            # Bulge outward subtly along perimeter tangent normal for soft molded bevel
            t_in = 0.5 - 0.5 * math.cos(ang_b)
            bulge = math.sin(ang_b) * 0.0014
            row_v = []
            row_m = []
            for idx, (ix, iy) in enumerate(perim_coords):
                sx = -1.0 + 2.0 * (ix / m)
                sy = -1.0 + 2.0 * (iy / m)
                r_n, phi = disk_uv_to_polar(sx, sy)
                th, z = eval_tz(r_n, phi)
                bx_p, bz_p = boundary_fn(phi + 0.025)
                bx_m, bz_m = boundary_fn(phi - 0.025)
                # Outward normal in (theta, z) plane
                dt_b, dz_b = bx_p - bx_m, bz_p - bz_m
                # Metric tangent in meters
                r_ref = sampler.sample_radius(th, z) + 0.012
                nt = Vector((dz_b, -dt_b * r_ref))
                if nt.length > 1e-8:
                    nt.normalize()
                else:
                    nt = Vector((0.0, 1.0))
                # Ensure outward from center
                if nt.dot(Vector(((th - th0) * r_ref, z - z0))) < 0.0:
                    nt.negate()
                th_b = th + (nt.x * bulge) / max(0.03, r_ref)
                z_b = z + nt.y * bulge
                dr_o = dr_outer_fn(th, z, r_n, phi)
                dr_i = dr_inner_fn(th, z, r_n, phi)
                dr_mid = dr_o * (1.0 - t_in) + dr_i * t_in
                row_v.append(bm.verts.new(sampler.sample_point(th_b, z_b, dr_mid)))
                row_m.append(make_uv_wear(th_b, z_b, 1.0, phi))
            rings_side.append(row_v)
            rings_meta.append(row_m)

    rings_side.append([bot_v[iy][ix] for (ix, iy) in perim_coords])
    rings_meta.append([bot_meta[iy][ix] for (ix, iy) in perim_coords])

    np_len = len(perim_coords)
    for k in range(len(rings_side) - 1):
        r0, r1 = rings_side[k], rings_side[k + 1]
        m0, m1 = rings_meta[k], rings_meta[k + 1]
        for i in range(np_len):
            ni = (i + 1) % np_len
            f_s = bm.faces.new((r0[i], r1[i], r1[ni], r0[ni]))
            for lp, (uv, wm) in zip(f_s.loops, (m0[i], m1[i], m1[ni], m0[ni])):
                lp[uv_layer].uv = uv
                if wear_layer is not None:
                    lp[wear_layer] = (wm[0] * 0.45, wm[1], 0.0, 1.0)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    (col or bpy.context.scene.collection).objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    return obj, bnd


def create_closed_tube_on_surface(
    name: str,
    points: list[Vector],
    radius: float,
    sides: int = 8,
    closed: bool = True,
    mat: bpy.types.Material | None = None,
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Parallel-transport tubular piping welt (closed or open) with pure quad faces."""
    pts = [Vector(p) for p in points]
    n_pts = len(pts)
    t0 = ((pts[1] - pts[0]) if not closed else (pts[1] - pts[-1])).normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(t0.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    n_vec = (ref - t0 * ref.dot(t0)).normalized()
    b_vec = t0.cross(n_vec).normalized()

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    rings = []
    arc = [0.0]
    for i in range(n_pts):
        if i > 0:
            arc.append(arc[-1] + (pts[i] - pts[i - 1]).length)
        if closed:
            t = (pts[(i + 1) % n_pts] - pts[(i - 1) % n_pts]).normalized()
        elif i == 0:
            t = (pts[1] - pts[0]).normalized()
        elif i == n_pts - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = (pts[i + 1] - pts[i - 1]).normalized()
        if i > 0:
            rot_axis = prev_t.cross(t)
            if rot_axis.length > 1e-6:
                ang = prev_t.angle(t)
                rot = Matrix.Rotation(ang, 3, rot_axis.normalized())
                n_vec = (rot @ n_vec).normalized()
                b_vec = t.cross(n_vec).normalized()
        prev_t = t
        ring = []
        for s in range(sides):
            ang = 2.0 * math.pi * s / sides
            p = pts[i] + (n_vec * math.cos(ang) + b_vec * math.sin(ang)) * radius
            ring.append(bm.verts.new(p))
        rings.append(ring)

    seg_count = n_pts if closed else n_pts - 1
    for i in range(seg_count):
        ni = (i + 1) % n_pts
        r0, r1 = rings[i], rings[ni]
        u0 = arc[i] / 0.05
        u1 = (arc[i] + (pts[ni] - pts[i]).length) / 0.05
        for s in range(sides):
            ns = (s + 1) % sides
            f = bm.faces.new((r0[s], r0[ns], r1[ns], r1[s]))
            uvs = ((u0, s / sides), (u0, (s + 1) / sides), (u1, (s + 1) / sides), (u1, s / sides))
            for lp, uv in zip(f.loops, uvs):
                lp[uv_layer].uv = uv
    if not closed:
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    (col or bpy.context.scene.collection).objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def create_surface_stitches(
    name: str,
    poly_tz: list[tuple[float, float]],
    sampler: LegSurfaceSampler,
    dr_fn,
    stitch_len: float = 0.0052,
    gap_len: float = 0.0030,
    thread_radius: float = 0.00078,
    closed: bool = True,
    mat: bpy.types.Material | None = None,
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Single merged mesh of raised dashed saddle-stitch capsules hugging a knee surface curve."""
    pts = [sampler.sample_point(th, z, dr_fn(th, z)) for (th, z) in poly_tz]
    nrms = [sampler.sample_normal(th, z, dr_fn(th, z)) for (th, z) in poly_tz]
    if closed:
        pts.append(pts[0])
        nrms.append(nrms[0])

    cum = [0.0]
    for p0, p1 in zip(pts[:-1], pts[1:]):
        cum.append(cum[-1] + (p1 - p0).length)
    total = cum[-1]

    def sample_at(s: float) -> tuple[Vector, Vector]:
        for i in range(len(cum) - 1):
            if cum[i] <= s <= cum[i + 1]:
                u = (s - cum[i]) / max(1e-8, cum[i + 1] - cum[i])
                p = pts[i].lerp(pts[i + 1], u)
                n = nrms[i].lerp(nrms[i + 1], u).normalized()
                return p, n
        return pts[-1], nrms[-1]

    bm = bmesh.new()
    step = stitch_len + gap_len
    s = 0.0
    while s + stitch_len <= total:
        p0, n0 = sample_at(s)
        p1, n1 = sample_at(s + stitch_len)
        a = p0 + n0 * (thread_radius * 0.35)
        b = p1 + n1 * (thread_radius * 0.35)
        d = b - a
        if d.length > 1e-4:
            mid = (a + b) * 0.5
            quat = d.normalized().to_track_quat("Z", "X")
            # Crisp 4-sided rectangular thread prism (0 n-gons > 4!)
            bmesh.ops.create_cone(
                bm,
                cap_ends=True,
                cap_tris=False,
                segments=4,
                radius1=thread_radius,
                radius2=thread_radius,
                depth=d.length,
                matrix=Matrix.Translation(mid) @ quat.to_matrix().to_4x4(),
            )
        s += step
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    (col or bpy.context.scene.collection).objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


# ---------------------------------------------------------------------------
# 4. Exact Crye G3 / AirFlex Kneepad Contour Functions
# ---------------------------------------------------------------------------

def gusset_boundary_fn_factory(knee_z: float):
    """Smooth star-shaped contour in (theta_rad, z_m) matching refs/front, left_profile, back.

    theta=0 -> front patella (-Y), +theta -> lateral outer side, -theta -> medial inner side.
    Captures:
      - Swept black collar above hard shell (higher toward outer lateral corner!)
      - Lower contoured stretch drop panel down to Z=0.448 m
      - Swept upper/lower lateral & medial strap anchor wings with gentle C-notch between them
    """
    ctrl_deg_z = [
        # Going CCW starting at front-bottom? No, angle phi=0 is +theta (lateral), pi/2 is +Z (top)
        # Sorted in increasing angle around (0, knee_z):
        (98.0, knee_z + 0.056),     # upper lateral wing (meets upper strap Z=0.595)
        (82.0, knee_z + 0.080),     # upper lateral shoulder arch
        (46.0, knee_z + 0.098),     # outer brow peak (visible sweep in front.jpg!)
        (0.0, knee_z + 0.090),      # center top brow above shell
        (-42.0, knee_z + 0.094),    # medial brow corner
        (-76.0, knee_z + 0.078),    # upper medial shoulder
        (-94.0, knee_z + 0.056),    # upper medial wing (meets upper strap)
        (-73.0, knee_z + 0.015),    # medial C-notch waist between straps
        (-96.0, knee_z - 0.030),    # lower medial wing (generous margin past keeper!)
        (-84.0, knee_z - 0.062),    # lower medial taper
        (-36.0, knee_z - 0.084),    # lower front-medial hem
        (0.0, knee_z - 0.090),      # bottom front drop panel (Z ~ 0.446 m!)
        (40.0, knee_z - 0.082),     # lower front-lateral hem
        (86.0, knee_z - 0.064),     # lower lateral taper
        (100.0, knee_z - 0.030),    # lower lateral wing (generous margin past keeper!)
        (75.0, knee_z + 0.016),     # lateral C-notch waist (matching left_profile.jpg!)
    ]
    # Scale theta_rad to roughly match meters on knee (r ~ 0.068 m) so angle interpolation is balanced
    r_eq = 0.070
    ctrl_m = [(math.radians(th_d) * r_eq, z - knee_z) for th_d, z in ctrl_deg_z]
    dense_m = catmull_rom_closed(ctrl_m, samples=256)
    # Precompute angular ray-polygon lookup for fast exact star evaluation
    angles = [math.atan2(dz, dx) % (2.0 * math.pi) for dx, dz in dense_m]
    radii = [math.hypot(dx, dz) for dx, dz in dense_m]
    pairs = sorted(zip(angles, radii), key=lambda p: p[0])
    ang_s = [p[0] for p in pairs]
    rad_s = [p[1] for p in pairs]

    def bnd(phi: float) -> tuple[float, float]:
        p = phi % (2.0 * math.pi)
        # Binary/linear lookup in periodic sorted angles
        if p <= ang_s[0] or p >= ang_s[-1]:
            span = (ang_s[0] + 2.0 * math.pi) - ang_s[-1]
            t = ((p + 2.0 * math.pi - ang_s[-1]) if p < ang_s[0] else (p - ang_s[-1])) / max(1e-8, span)
            rm = rad_s[-1] * (1.0 - t) + rad_s[0] * t
        else:
            lo, hi = 0, len(ang_s) - 1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if ang_s[mid] <= p:
                    lo = mid
                else:
                    hi = mid
            t = (p - ang_s[lo]) / max(1e-8, ang_s[hi] - ang_s[lo])
            rm = rad_s[lo] * (1.0 - t) + rad_s[hi] * t
        th = (math.cos(p) * rm) / r_eq
        z = knee_z + math.sin(p) * rm
        return th, z

    return bnd


def shell_boundary_fn_factory(knee_z: float):
    """Classic Crye G3 / AirFlex ergonomic shield kneecap silhouette (~126 mm tall x ~102 mm wide top)."""
    z_off = 0.002  # centered slightly above patella midpoint (+0.538 m -> Z 0.475..0.601 m)
    ctrl_deg_z = [
        (42.5, knee_z + z_off + 0.022),   # wide upper-mid lateral edge
        (40.0, knee_z + z_off + 0.046),   # upper lateral rounded shoulder
        (24.0, knee_z + z_off + 0.060),   # upper arch right of crown
        (0.0, knee_z + z_off + 0.063),    # top brow crest (Z ~ 0.601 m)
        (-24.0, knee_z + z_off + 0.060),
        (-40.0, knee_z + z_off + 0.046),
        (-42.5, knee_z + z_off + 0.022),
        (-39.5, knee_z + z_off - 0.006),  # subtle ergonomic side waist
        (-35.5, knee_z + z_off - 0.036),  # tapered lower shield lobe
        (-21.0, knee_z + z_off - 0.058),
        (0.0, knee_z + z_off - 0.063),    # rounded bottom cup (Z ~ 0.475 m)
        (21.0, knee_z + z_off - 0.058),
        (35.5, knee_z + z_off - 0.036),
        (39.5, knee_z + z_off - 0.006),
    ]
    r_eq = 0.072
    ctrl_m = [(math.radians(th_d) * r_eq, z - knee_z) for th_d, z in ctrl_deg_z]
    dense_m = catmull_rom_closed(ctrl_m, samples=224)
    pairs = sorted(((math.atan2(dz, dx) % (2.0 * math.pi), math.hypot(dx, dz)) for dx, dz in dense_m), key=lambda p: p[0])
    ang_s = [p[0] for p in pairs]
    rad_s = [p[1] for p in pairs]

    def bnd(phi: float) -> tuple[float, float]:
        p = phi % (2.0 * math.pi)
        if p <= ang_s[0] or p >= ang_s[-1]:
            span = (ang_s[0] + 2.0 * math.pi) - ang_s[-1]
            t = ((p + 2.0 * math.pi - ang_s[-1]) if p < ang_s[0] else (p - ang_s[-1])) / max(1e-8, span)
            rm = rad_s[-1] * (1.0 - t) + rad_s[0] * t
        else:
            lo, hi = 0, len(ang_s) - 1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if ang_s[mid] <= p:
                    lo = mid
                else:
                    hi = mid
            t = (p - ang_s[lo]) / max(1e-8, ang_s[hi] - ang_s[lo])
            rm = rad_s[lo] * (1.0 - t) + rad_s[hi] * t
        th = (math.cos(p) * rm) / r_eq
        z = knee_z + math.sin(p) * rm
        return th, z

    return bnd


def shell_profile_height_and_wear(th: float, z: float, r_n: float, phi: float, knee_z: float) -> tuple[float, float, float]:
    """Return (extra_r_above_gusset, dust_wear_0_1, cavity_dark_0_1) for sculpted Crye AirFlex cap."""
    # Base ergonomic dome over patella
    dome = 0.0058 * max(0.0, 1.0 - (r_n * 0.90) ** 2.3)

    # Outer raised beveled rim (r_n in 0.78..0.95)
    rim_in = smoothstep(0.75, 0.83, r_n)
    rim_out = 1.0 - smoothstep(0.92, 1.0, r_n)
    rim = 0.0036 * rim_in * rim_out

    # Recessed inner perimeter groove channel (r_n in 0.69..0.80)
    ch_dip = -0.0020 * math.exp(-0.5 * ((r_n - 0.755) / 0.036) ** 2)

    # Crisp edge drop sealing down cleanly into gusset pocket
    edge_drop = -0.0018 * smoothstep(0.91, 1.0, r_n)

    # 4 crisp horizontal curved ribbed traction ridges across upper-to-mid kneecap!
    # Slight organic downward arch at the left/right edges matching front.jpg & left_profile.jpg
    z_rel = z - (knee_z + 0.002)
    z_curved = z_rel + 0.0072 * (th ** 2)
    rib_centers = (0.037, 0.025, 0.013, 0.001)
    rib_mask_r = 1.0 - smoothstep(0.68, 0.74, r_n)
    ribs = 0.0
    rib_groove_cav = 0.0
    rib_crest_wear = 0.0
    for rc in rib_centers:
        # Rounded flat-top molded rib
        d = abs(z_curved - rc)
        ridge = max(0.0, 1.0 - (d / 0.0040) ** 2.2)
        ribs = max(ribs, ridge)
        # Adjacent recess troughs right above/below each rib
        tr = math.exp(-0.5 * ((abs(z_curved - rc) - 0.0060) / 0.0019) ** 2)
        rib_groove_cav = max(rib_groove_cav, tr)
        rib_crest_wear = max(rib_crest_wear, smoothstep(0.62, 0.94, ridge))

    rib_h = (0.0026 * ribs - 0.0014 * rib_groove_cav) * rib_mask_r
    # Smooth lower belly pad bulge slightly prouder right below the ribs (patella contact apex)
    lower_belly = 0.0018 * math.exp(-0.5 * ((z_rel + 0.025) / 0.022) ** 2) * (1.0 - smoothstep(0.55, 0.75, r_n))

    extra = dome + rim + ch_dip + edge_drop + rib_h + lower_belly

    # Concrete-grey dust & abrasion weathering: heavy on lower leading cup, outer rim crest & rib tops
    lower_wear = smoothstep(0.012, -0.045, z_rel) * (1.0 - smoothstep(0.65, 0.94, r_n)) * 0.78
    rim_wear = rim_in * rim_out * smoothstep(0.02, -0.04, z_rel) * 0.55 + rim_in * rim_out * 0.22
    wear = max(lower_wear, rim_wear, rib_crest_wear * rib_mask_r * 0.48)
    wear = max(0.0, min(0.92, wear))

    # Cavity darkening inside perimeter groove and rib troughs
    groove_cav = math.exp(-0.5 * ((r_n - 0.755) / 0.032) ** 2) * 0.85
    cav = max(groove_cav, rib_groove_cav * rib_mask_r * 0.78)
    return extra, wear, cav


# ---------------------------------------------------------------------------
# 5. Dual Rear Elastic Straps & Beveled Side Tension Keeper Loops
# ---------------------------------------------------------------------------

def build_elastic_strap(
    name: str,
    sampler: LegSurfaceSampler,
    z_center: float,
    th_start_deg: float,
    th_end_deg: float,
    height_m: float = 0.024,
    thickness_m: float = 0.0036,
    dr_inner: float = 0.0102,
    rear_drop_m: float = 0.0025,
    n_u: int = 40,
    n_v: int = 6,
    mat: bpy.types.Material | None = None,
    col: bpy.types.Collection | None = None,
) -> tuple[bpy.types.Object, list[Vector]]:
    """Build a crisp closed beveled elastic webbing strap wrapping behind the knee."""
    # th_start_deg (lateral e.g. +82) -> 180 -> th_end_deg (medial e.g. 280 = -80)
    t0 = math.radians(th_start_deg)
    t1 = math.radians(th_end_deg)
    if t1 <= t0:
        t1 += 2.0 * math.pi

    # Sample raw chord radii and apply subtle tension-bridge smoothing across the popliteal fossa
    raw_rs = []
    thetas = [t0 + (t1 - t0) * (i / (n_u - 1)) for i in range(n_u)]
    zs = []
    for i, th in enumerate(thetas):
        u = i / (n_u - 1)
        # Subtle downward dip at dead rear (u=0.5) matching left_profile.jpg horizontal tension
        zt = z_center - rear_drop_m * math.sin(u * math.pi)
        zs.append(zt)
        raw_rs.append(sampler.sample_radius(th, zt))

    # 8-pass elastic tension smoothing keeping max(smoothed, raw) so straps bridge tautly with zero clip
    tension_rs = raw_rs[:]
    for _ in range(8):
        nxt = tension_rs[:]
        for i in range(1, n_u - 1):
            avg = (tension_rs[i - 1] + tension_rs[i + 1]) * 0.5
            nxt[i] = max(raw_rs[i], avg * 0.65 + tension_rs[i] * 0.35)
        tension_rs = nxt

    # Build closed beveled rectangular cross-section along curve
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    hw = height_m * 0.5
    ht = thickness_m * 0.5
    ch_w = 0.0014
    ch_t = 0.0009
    prof = [
        (-hw + ch_w, -ht),
        (-hw * 0.35, -ht),
        (hw * 0.35, -ht),
        (hw - ch_w, -ht),
        (hw, -ht + ch_t),
        (hw, ht - ch_t),
        (hw - ch_w, ht),
        (hw * 0.35, ht),
        (-hw * 0.35, ht),
        (-hw + ch_w, ht),
        (-hw, ht - ch_t),
        (-hw, -ht + ch_t),
    ]
    np_ring = len(prof)
    rings = []
    center_pts = []
    cum_u = [0.0]

    for i, (th, zt, rr) in enumerate(zip(thetas, zs, tension_rs)):
        c = sampler.axis_center(zt)
        d = sampler.dir_vec(th)
        r_mid = rr + dr_inner + ht
        p_mid = c + d * r_mid
        center_pts.append(p_mid)
        if i > 0:
            cum_u.append(cum_u[-1] + (p_mid - center_pts[-2]).length)
        up = Vector((0.0, 0.0, 1.0))
        # Subtle outward bevel crown across strap face
        ring_v = []
        for pv, pt in prof:
            crown = 0.00045 * (1.0 - (pv / hw) ** 2) if pt > 0 else 0.0
            ring_v.append(bm.verts.new(p_mid + up * pv + d * (pt + crown)))
        rings.append(ring_v)

    for i in range(n_u - 1):
        r0, r1 = rings[i], rings[i + 1]
        u0 = cum_u[i] / 0.048
        u1 = cum_u[i + 1] / 0.048
        for k in range(np_ring):
            nk = (k + 1) % np_ring
            v0 = (k / np_ring) * 3.0
            v1 = ((k + 1) / np_ring) * 3.0
            f = bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
            # Map V neatly across strap width on outer/inner flat faces
            for lp, uv in zip(f.loops, ((u0, v0), (u0, v1), (u1, v1), (u1, v0))):
                lp[uv_layer].uv = uv

    # End caps (quad-fan-free? 12-gon end cap passes <=12 law; split into clean quads for 0 n-gons!)
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # Triangulate/quad-clean the 12-gon end caps? Actually keep 0 n-gons > 4 by poking or splitting
    for f in [f for f in list(bm.faces) if len(f.verts) > 4]:
        bmesh.ops.triangulate(bm, faces=[f])
    for lp_f in bm.faces:
        for lp in lp_f.loops:
            if lp[uv_layer].uv.length == 0.0:
                lp[uv_layer].uv = (0.5, 0.5)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    (col or bpy.context.scene.collection).objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    return obj, center_pts


def build_keeper_loop_and_tab(
    name_prefix: str,
    sampler: LegSurfaceSampler,
    z_center: float,
    theta_deg: float,
    strap_height_m: float = 0.024,
    dr_base: float = 0.0102,
    is_lateral: bool = True,
    mat_hw: bpy.types.Material | None = None,
    mat_strap: bpy.types.Material | None = None,
    mat_stitch: bpy.types.Material | None = None,
    col: bpy.types.Collection | None = None,
) -> list[bpy.types.Object]:
    """Build a beveled hollow molded-nylon keeper loop / tri-glide buckle + folded anchor tab + bar-tack stitches."""
    th = math.radians(theta_deg)
    c = sampler.axis_center(z_center)
    n_out = sampler.sample_normal(th, z_center, dr_base)
    n_out = Vector((n_out.x, n_out.y, 0.0)).normalized()
    up = Vector((0.0, 0.0, 1.0))
    # Tangent pointing REARWARD (+Y on back)
    t_rear = up.cross(n_out).normalized()
    if t_rear.y < 0.0:
        t_rear.negate()

    # Local basis: X = rear tangent, Y = outward normal, Z = up
    rot_m = Matrix((
        (t_rear.x, n_out.x, up.x, 0.0),
        (t_rear.y, n_out.y, up.y, 0.0),
        (t_rear.z, n_out.z, up.z, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    p_surf = sampler.sample_point(th, z_center, dr_base + 0.0020)

    # 1. Hollow beveled rectangular keeper loop frame (4 joined solid bars around real webbing slot!)
    bm = bmesh.new()
    bar_w = 0.0046 if is_lateral else 0.0038
    loop_len = 0.0155 if is_lateral else 0.0125  # front-to-back extent
    inner_h = strap_height_m + 0.0018
    outer_h = inner_h + bar_w * 2.0
    frame_d = 0.0074 if is_lateral else 0.0064

    # Top and bottom horizontal rails
    for sz in (-1.0, 1.0):
        bmesh.ops.create_cube(
            bm,
            size=1.0,
            matrix=Matrix.Translation((0.0, frame_d * 0.14, sz * (inner_h + bar_w) * 0.5))
            @ Matrix.Diagonal((loop_len, frame_d, bar_w, 1.0)),
        )
    # Front and rear vertical crossbars (rear bar sits proud over elastic strap slot!)
    for sx in (-1.0, 1.0):
        bmesh.ops.create_cube(
            bm,
            size=1.0,
            matrix=Matrix.Translation((sx * (loop_len - bar_w) * 0.5, frame_d * 0.22, 0.0))
            @ Matrix.Diagonal((bar_w, frame_d * 0.82, outer_h, 1.0)),
        )
    # Lateral side gets a subtle center divider bar (tri-glide tension adjuster!)
    if is_lateral:
        bmesh.ops.create_cube(
            bm,
            size=1.0,
            matrix=Matrix.Translation((0.0, frame_d * 0.36, 0.0))
            @ Matrix.Diagonal((0.0038, frame_d * 0.44, outer_h * 0.96, 1.0)),
        )

    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.00075, segments=2, affect="EDGES", clamp_overlap=True)
    bmesh.ops.transform(bm, matrix=Matrix.Translation(p_surf) @ rot_m, verts=bm.verts)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # Add clean box UVs
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        n = f.normal
        for lp in f.loops:
            co = lp.vert.co
            if abs(n.x) > 0.7:
                lp[uv_layer].uv = (co.y * 18.0, co.z * 18.0)
            elif abs(n.y) > 0.7:
                lp[uv_layer].uv = (co.x * 18.0, co.z * 18.0)
            else:
                lp[uv_layer].uv = (co.x * 18.0, co.y * 18.0)

    m_hw = bpy.data.meshes.new(f"{name_prefix}_Loop")
    bm.to_mesh(m_hw)
    bm.free()
    o_hw = bpy.data.objects.new(f"{name_prefix}_Loop", m_hw)
    (col or bpy.context.scene.collection).objects.link(o_hw)
    if mat_hw:
        o_hw.data.materials.append(mat_hw)

    # 2. Short forward-facing folded anchor webbing tab bridging keeper into gusset wing
    tab_bm = bmesh.new()
    tab_len = 0.021
    bmesh.ops.create_cube(
        tab_bm,
        size=1.0,
        matrix=Matrix.Translation((-tab_len * 0.48, 0.0020, 0.0))
        @ Matrix.Diagonal((tab_len, 0.0038, strap_height_m * 0.96, 1.0)),
    )
    bmesh.ops.bevel(tab_bm, geom=list(tab_bm.edges), offset=0.0006, segments=1, affect="EDGES", clamp_overlap=True)
    bmesh.ops.transform(tab_bm, matrix=Matrix.Translation(p_surf) @ rot_m, verts=tab_bm.verts)
    bmesh.ops.recalc_face_normals(tab_bm, faces=tab_bm.faces)
    uv_t = tab_bm.loops.layers.uv.new("UVMap")
    for f in tab_bm.faces:
        for lp in f.loops:
            lp[uv_t].uv = ((lp.vert.co - p_surf).dot(t_rear) * 20.0, (lp.vert.co.z - z_center) * 40.0 + 0.5)
    m_tab = bpy.data.meshes.new(f"{name_prefix}_Tab")
    tab_bm.to_mesh(m_tab)
    tab_bm.free()
    o_tab = bpy.data.objects.new(f"{name_prefix}_Tab", m_tab)
    (col or bpy.context.scene.collection).objects.link(o_tab)
    if mat_strap:
        o_tab.data.materials.append(mat_strap)

    # 3. Crisp vertical bar-tack stitch ribs on anchor tab
    st_bm = bmesh.new()
    for sx_off in (-0.0145, -0.0110):
        for iz in range(5):
            zf = (-0.42 + 0.84 * (iz / 4.0)) * strap_height_m
            bmesh.ops.create_cube(
                st_bm,
                size=1.0,
                matrix=Matrix.Translation((sx_off, 0.0044, zf))
                @ Matrix.Diagonal((0.0014, 0.0010, 0.0032, 1.0)),
            )
    bmesh.ops.transform(st_bm, matrix=Matrix.Translation(p_surf) @ rot_m, verts=st_bm.verts)
    bmesh.ops.recalc_face_normals(st_bm, faces=st_bm.faces)
    m_st = bpy.data.meshes.new(f"{name_prefix}_BarTack")
    st_bm.to_mesh(m_st)
    st_bm.free()
    o_st = bpy.data.objects.new(f"{name_prefix}_BarTack", m_st)
    (col or bpy.context.scene.collection).objects.link(o_st)
    if mat_stitch:
        o_st.data.materials.append(mat_stitch)

    return [o_hw, o_tab, o_st]


# ---------------------------------------------------------------------------
# 6. Build One Complete Knee Assembly (Left or Right)
# ---------------------------------------------------------------------------

def build_knee_assembly(
    tag: str,
    sampler: LegSurfaceSampler,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> dict:
    knee_z = sampler.knee_z
    gusset_bnd = gusset_boundary_fn_factory(knee_z)
    shell_bnd = shell_boundary_fn_factory(knee_z)

    # --- A. Black Stretch-Nylon Knee Gusset Surround (+9.6..13.4 mm outside base_body) ---
    def gusset_inner_dr(th: float, z: float, r_n: float, phi: float) -> float:
        # Taper perimeter slightly inward by 0.6 mm so edge hugs pants seamlessly
        return 0.0096 - 0.0005 * smoothstep(0.88, 1.0, r_n)

    def gusset_outer_dr(th: float, z: float, r_n: float, phi: float) -> float:
        # Base 3.8 mm thick stretch-nylon surround (+13.4 mm outside base_body)
        base_t = 0.0134
        # Gentle anatomical tension pleats radiating on side flex wings (|theta| > 38 deg)
        wing_mask = smoothstep(0.58, 0.92, abs(th)) * (1.0 - smoothstep(0.82, 0.98, r_n))
        pleats = 0.0011 * math.sin((z - knee_z) * 145.0 + abs(th) * 3.5) * wing_mask
        # Subtle tapered bevel right at outer hem
        hem = -0.0022 * smoothstep(0.88, 1.0, r_n)
        return base_t + pleats + hem

    gusset_obj, gusset_poly = build_polar_patch_solid(
        f"Kneepad_Gusset_{tag}",
        sampler,
        gusset_bnd,
        gusset_inner_dr,
        gusset_outer_dr,
        uv_scale_m=0.075,
        n_ang=64,
        bevel_rings=2,
        mat=mats["gusset"],
        col=col,
    )
    apply_smooth_by_angle(gusset_obj, angle_deg=42.0, weighted_normal=True)

    # --- B. Gusset Perimeter Piping Welt + Double-Stitched Seam Lines ---
    piping_pts = [sampler.sample_point(th, z, 0.0114) for (th, z) in gusset_poly]
    piping_obj = create_closed_tube_on_surface(
        f"Kneepad_GussetPiping_{tag}",
        piping_pts,
        radius=0.00165,
        sides=8,
        closed=True,
        mat=mats["piping"],
        col=col,
    )
    apply_smooth_by_angle(piping_obj, angle_deg=55.0, weighted_normal=False)

    # Offset stitch line cleanly inside gusset piping & strictly clear of both keeper loops!
    inner_stitch_tz = [(th * 0.94, knee_z + (z - knee_z) * 0.94) for (th, z) in gusset_poly]
    stitch_outer_obj = create_surface_stitches(
        f"Kneepad_GussetStitches_Outer_{tag}",
        inner_stitch_tz,
        sampler,
        lambda th, z: gusset_outer_dr(th, z, 0.90, 0.0) + 0.00025,
        stitch_len=0.0052,
        gap_len=0.0032,
        thread_radius=0.00072,
        closed=True,
        mat=mats["stitch"],
        col=col,
    )

    # --- C. Molded Polymer Hard-Shell Kneecap (Crye G3 / AirFlex) ---
    def shell_inner_dr(th: float, z: float, r_n: float, phi: float) -> float:
        return 0.0102  # seated solidly inside gusset surface (+13.4 mm) — >=1.8 mm wall at rim!

    def shell_outer_dr(th: float, z: float, r_n: float, phi: float) -> float:
        extra, _w, _c = shell_profile_height_and_wear(th, z, r_n, phi, knee_z)
        return 0.0138 + extra

    def shell_wear_fn(th: float, z: float, r_n: float, phi: float):
        _e, wear, cav = shell_profile_height_and_wear(th, z, r_n, phi, knee_z)
        return (wear, cav, 0.0, 1.0)

    shell_obj, shell_poly = build_polar_patch_solid(
        f"Kneepad_Shell_{tag}",
        sampler,
        shell_bnd,
        shell_inner_dr,
        shell_outer_dr,
        uv_scale_m=0.125,
        n_ang=104,  # 26x26 pure-quad grid => crisp 4 traction ridges & clean perimeter channel!
        bevel_rings=3,
        wear_fn=shell_wear_fn,
        mat=mats["shell"],
        col=col,
    )
    apply_smooth_by_angle(shell_obj, angle_deg=38.0, weighted_normal=True)

    # Raised dark fabric pocket collar welt framing the hard shell tightly into the gusset
    collar_pts = [sampler.sample_point(th * 1.03, knee_z + (z - knee_z) * 1.03, 0.0138) for (th, z) in shell_poly]
    collar_obj = create_closed_tube_on_surface(
        f"Kneepad_ShellCollar_{tag}",
        collar_pts,
        radius=0.00235,
        sides=8,
        closed=True,
        mat=mats["gusset"],
        col=col,
    )
    apply_smooth_by_angle(collar_obj, angle_deg=50.0, weighted_normal=False)

    # Inner double-stitch ring clearly visible just outside shell collar welt
    collar_stitch_tz = [(th * 1.14, knee_z + (z - knee_z) * 1.135) for (th, z) in shell_poly]
    stitch_collar_obj = create_surface_stitches(
        f"Kneepad_GussetStitches_Collar_{tag}",
        collar_stitch_tz,
        sampler,
        lambda th, z: 0.01365,
        stitch_len=0.0046,
        gap_len=0.0028,
        thread_radius=0.00070,
        closed=True,
        mat=mats["stitch"],
        col=col,
    )

    # --- D. Dual Horizontal Rear Elastic Cinch Straps ---
    z_upper = 0.595
    z_lower = 0.506
    strap_h = 0.024
    strap_t = 0.0036
    strap_dr = 0.0102  # inner face +10.2 mm, outer face +13.8 mm (matches +10..13 mm contract!)

    strap_u_obj, strap_u_pts = build_elastic_strap(
        f"Kneepad_StrapUpper_{tag}",
        sampler,
        z_center=z_upper,
        th_start_deg=86.0,
        th_end_deg=278.0,  # -82 deg medial
        height_m=strap_h,
        thickness_m=strap_t,
        dr_inner=strap_dr,
        rear_drop_m=0.0022,
        n_u=44,
        mat=mats["strap"],
        col=col,
    )
    apply_smooth_by_angle(strap_u_obj, angle_deg=40.0, weighted_normal=True)

    strap_l_obj, strap_l_pts = build_elastic_strap(
        f"Kneepad_StrapLower_{tag}",
        sampler,
        z_center=z_lower,
        th_start_deg=86.0,
        th_end_deg=278.0,
        height_m=strap_h,
        thickness_m=strap_t,
        dr_inner=strap_dr,
        rear_drop_m=0.0018,
        n_u=44,
        mat=mats["strap"],
        col=col,
    )
    apply_smooth_by_angle(strap_l_obj, angle_deg=40.0, weighted_normal=True)

    # --- E. 4 Beveled Hollow Side Keeper Loops + Anchor Tabs + Bar-Tacks per Knee ---
    hw_objs = []
    for s_tag, zs_pos in (("Upper", z_upper), ("Lower", z_lower)):
        for side_tag, th_d, is_lat in (("Lat", 86.0, True), ("Med", -82.0, False)):
            hw_objs.extend(
                build_keeper_loop_and_tab(
                    f"Kneepad_Keeper_{s_tag}_{side_tag}_{tag}",
                    sampler,
                    z_center=zs_pos,
                    theta_deg=th_d,
                    strap_height_m=strap_h,
                    dr_base=strap_dr,
                    is_lateral=is_lat,
                    mat_hw=mats["hardware"],
                    mat_strap=mats["strap"],
                    mat_stitch=mats["stitch"],
                    col=col,
                )
            )

    # Measure radial clearances vs raw base_body and pants surfaces
    def measure_clr(obj: bpy.types.Object) -> dict:
        vals = [sampler.raw_clearance(obj.matrix_world @ v.co) for v in obj.data.vertices]
        return {
            "min_mm": round(min(vals) * 1000.0, 2),
            "mean_mm": round((sum(vals) / len(vals)) * 1000.0, 2),
            "max_mm": round(max(vals) * 1000.0, 2),
        }

    def measure_pants_clr(obj: bpy.types.Object) -> dict | None:
        if sampler.pants_bvh is None:
            return None
        vals = [sampler.pants_clearance(obj.matrix_world @ v.co) for v in obj.data.vertices]
        vals = [v for v in vals if v is not None]
        if not vals:
            return None
        return {
            "min_mm": round(min(vals) * 1000.0, 2),
            "mean_mm": round((sum(vals) / len(vals)) * 1000.0, 2),
            "max_mm": round(max(vals) * 1000.0, 2),
        }

    patella_pt = sampler.sample_point(0.0, knee_z + 0.002, 0.0)
    shell_apex = sampler.sample_point(0.0, knee_z + 0.002, shell_outer_dr(0.0, knee_z + 0.002, 0.0, 0.0))

    return {
        "side": "LEFT (+X)" if sampler.side > 0 else "RIGHT (-X)",
        "patella_base_m": [round(patella_pt.x, 5), round(patella_pt.y, 5), round(patella_pt.z, 5)],
        "shell_apex_m": [round(shell_apex.x, 5), round(shell_apex.y, 5), round(shell_apex.z, 5)],
        "upper_strap_z_band_m": [round(z_upper - strap_h * 0.5, 4), round(z_upper + strap_h * 0.5, 4)],
        "lower_strap_z_band_m": [round(z_lower - strap_h * 0.5, 4), round(z_lower + strap_h * 0.5, 4)],
        "clearances_vs_base_body": {
            "gusset": measure_clr(gusset_obj),
            "shell": measure_clr(shell_obj),
            "strap_upper": measure_clr(strap_u_obj),
            "strap_lower": measure_clr(strap_l_obj),
        },
        "clearances_vs_pants": {
            "gusset": measure_pants_clr(gusset_obj),
            "shell": measure_pants_clr(shell_obj),
            "strap_upper": measure_pants_clr(strap_u_obj),
            "strap_lower": measure_pants_clr(strap_l_obj),
        },
        "objects": [
            gusset_obj.name, piping_obj.name, stitch_outer_obj.name,
            shell_obj.name, collar_obj.name, stitch_collar_obj.name,
            strap_u_obj.name, strap_l_obj.name,
        ] + [o.name for o in hw_objs],
    }


# ---------------------------------------------------------------------------
# 7. Hygiene Sanitization, Self-QA Gates & Main Build
# ---------------------------------------------------------------------------

def audit_object_hygiene(obj: bpy.types.Object) -> dict:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    nm_edges = sum(1 for e in bm.edges if not e.is_manifold)
    zero_faces = sum(1 for f in bm.faces if f.calc_area() <= 1e-8)
    loose_verts = sum(1 for v in bm.verts if not v.link_edges)
    ngons_gt4 = sum(1 for f in bm.faces if len(f.verts) > 4)
    ngons_gt12 = sum(1 for f in bm.faces if len(f.verts) > 12)
    max_gon = max((len(f.verts) for f in bm.faces), default=0)
    verts = len(bm.verts)
    polys = len(bm.faces)
    bm.free()

    used_slots = {p.material_index for p in obj.data.polygons}
    unused_slots = max(0, len(obj.material_slots) - len(used_slots))
    sx, sy, sz = obj.scale
    scale_ok = (abs(sx - 1.0) < 1e-5 and abs(sy - 1.0) < 1e-5 and abs(sz - 1.0) < 1e-5)

    return {
        "name": obj.name,
        "verts": verts,
        "polys": polys,
        "non_manifold_edges": nm_edges,
        "zero_area_faces": zero_faces,
        "loose_verts": loose_verts,
        "ngons_gt4": ngons_gt4,
        "ngons_gt12": ngons_gt12,
        "max_gon": max_gon,
        "unused_mat_slots": unused_slots,
        "scale_applied": scale_ok,
        "pass": (
            nm_edges == 0
            and zero_faces == 0
            and loose_verts == 0
            and ngons_gt12 == 0
            and unused_slots == 0
            and scale_ok
        ),
    }


def main() -> None:
    scene = reset_scene(enable_extensions=False)
    bp = load_blueprint()
    knee_z = KNEE_Z_DEFAULT
    if BASE_BODY_META.exists():
        bb_meta = json.loads(BASE_BODY_META.read_text(encoding="utf-8"))
        knee_z = float(bb_meta.get("datums_m", {}).get("knee_z", KNEE_Z_DEFAULT))
    print(f"[kneepads] Using knee_z = {knee_z:.5f} m (from base_body metadata)")

    # Temporarily load Marcus_BaseBody for exact BVH radial sampling
    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if n == "Marcus_BaseBody"]
    base_obj = dt.objects[0]
    if base_obj is None:
        raise RuntimeError(f"Marcus_BaseBody not found in {BASE_BODY_BLEND}")
    scene.collection.objects.link(base_obj)
    bpy.context.view_layer.update()

    # Read-only load of 07_combat_pants_legs so gusset, shell & rear straps seat cleanly OUTSIDE actual cloth folds!
    pants_blend = ASSET_DIR / "parts" / "07_combat_pants_legs" / "combat_pants_legs.blend"
    pants_objs: list[bpy.types.Object] = []
    pants_cols: list[bpy.types.Collection] = []
    pants_note = "not_yet_available"
    if pants_blend.exists():
        with bpy.data.libraries.load(str(pants_blend), link=False) as (df, dt):
            dt.collections = [n for n in df.collections if n == "PART_COMBAT_PANTS_LEGS"]
        for pc in dt.collections:
            if pc is not None:
                pants_cols.append(pc)
                for o in list(pc.all_objects):
                    if o.type == "MESH":
                        scene.collection.objects.link(o)
                        pants_objs.append(o)
        bpy.context.view_layer.update()
        pants_note = f"conformed_against_{len(pants_objs)}_meshes_in_{pants_blend.name}"
        print(f"[kneepads] Loaded {len(pants_objs)} read-only pants meshes for clearance floor")

    sampler_L = LegSurfaceSampler(base_obj, side=+1, knee_z=knee_z, pants_objs=pants_objs)
    sampler_R = LegSurfaceSampler(base_obj, side=-1, knee_z=knee_z, pants_objs=pants_objs)

    col = ensure_collection(COL_NAME)

    # Create textured realistic PBR materials (OpenGL +Y normals, roughness >= 0.045, sheen=0)
    mats = {
        "shell": _make_textured_pbr(
            "Mat_Knee_Shell",
            "kneepad_shell",
            uv_scale=(1.0, 1.0, 1.0),
            normal_strength=0.90,
            metallic=0.04,
            specular_ior=0.46,
            coat_weight=0.05,
            coat_roughness=0.40,
            ao_dark=0.52,
            ao_dist=0.032,
            rough_min=0.44,
            rough_max=0.88,
            use_wear_attr=True,
            wear_dust_rgb=(0.140, 0.142, 0.128),
        ),
        "gusset": _make_textured_pbr(
            "Mat_Knee_Gusset",
            "kneepad_gusset",
            uv_scale=(2.2, 2.2, 1.0),
            normal_strength=0.72,
            metallic=0.0,
            specular_ior=0.34,
            coat_weight=0.0,
            ao_dark=0.58,
            ao_dist=0.035,
            rough_min=0.72,
            rough_max=0.95,
        ),
        "strap": _make_textured_pbr(
            "Mat_Knee_Strap",
            "kneepad_strap",
            uv_scale=(1.0, 1.0, 1.0),
            normal_strength=0.85,
            metallic=0.0,
            specular_ior=0.34,
            coat_weight=0.0,
            ao_dark=0.52,
            ao_dist=0.030,
            rough_min=0.70,
            rough_max=0.94,
        ),
        "hardware": _make_textured_pbr(
            "Mat_Knee_Hardware",
            "kneepad_hardware",
            uv_scale=(1.0, 1.0, 1.0),
            normal_strength=0.65,
            metallic=0.06,
            specular_ior=0.48,
            coat_weight=0.06,
            coat_roughness=0.36,
            ao_dark=0.50,
            ao_dist=0.020,
            rough_min=0.34,
            rough_max=0.62,
        ),
        "piping": _make_piping_material("Mat_Knee_Piping"),
        "stitch": _make_stitch_material("Mat_Knee_Stitch"),
    }

    info_L = build_knee_assembly("L", sampler_L, mats, col)
    info_R = build_knee_assembly("R", sampler_R, mats, col)

    # Remove temporary base body & read-only pants objects before sanitization & save!
    base_mesh = base_obj.data
    bpy.data.objects.remove(base_obj, do_unlink=True)
    bpy.data.meshes.remove(base_mesh, do_unlink=True)
    for po in pants_objs:
        pm = po.data
        bpy.data.objects.remove(po, do_unlink=True)
        if pm and pm.users == 0:
            bpy.data.meshes.remove(pm)
    for pc in pants_cols:
        bpy.data.collections.remove(pc)

    # Sanitize every mesh in PART_KNEEPADS_STRAPS & ensure scale=(1,1,1)
    for o in list(col.all_objects):
        if o.type == "MESH":
            sanitize_mesh(o, merge_dist=1e-6, apply_scale=True, remove_unused_materials=True, purge_orphans=False)
            link_to_collection(o, col)

    # Purge orphaned materials/meshes/images
    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass

    # Audit every mesh & material
    mesh_objs = [o for o in col.all_objects if o.type == "MESH"]
    obj_reports = [audit_object_hygiene(o) for o in sorted(mesh_objs, key=lambda x: x.name)]
    all_pts = [o.matrix_world @ Vector(c) for o in mesh_objs for c in o.bound_box]
    bmin = [round(min(p[i] for p in all_pts), 5) for i in range(3)]
    bmax = [round(max(p[i] for p in all_pts), 5) for i in range(3)]

    mat_reports = []
    for m in sorted(bpy.data.materials, key=lambda x: x.name):
        bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        sheen = float(bsdf.inputs["Sheen Weight"].default_value) if bsdf else 0.0
        r_def = float(bsdf.inputs["Roughness"].default_value) if bsdf else 1.0
        cr_def = float(bsdf.inputs["Coat Roughness"].default_value) if bsdf else 1.0
        mat_reports.append({
            "name": m.name,
            "users": m.users,
            "sheen_weight": round(sheen, 4),
            "roughness_default": round(r_def, 4),
            "coat_roughness_default": round(cr_def, 4),
            "pass": (m.users > 0 and r_def >= MIN_ROUGHNESS and cr_def >= MIN_ROUGHNESS and sheen == 0.0),
        })

    stray_objs = [o.name for o in bpy.data.objects if o not in set(col.all_objects)]
    qa = {
        "part": "08_kneepads_straps",
        "collection": COL_NAME,
        "blender_version": bpy.app.version_string,
        "object_count": len(obj_reports),
        "total_verts": sum(r["verts"] for r in obj_reports),
        "total_polys": sum(r["polys"] for r in obj_reports),
        "stray_objects": stray_objs,
        "unused_materials": [m["name"] for m in mat_reports if m["users"] == 0],
        "non_manifold_total": sum(r["non_manifold_edges"] for r in obj_reports),
        "zero_area_total": sum(r["zero_area_faces"] for r in obj_reports),
        "loose_verts_total": sum(r["loose_verts"] for r in obj_reports),
        "ngons_gt4_total": sum(r["ngons_gt4"] for r in obj_reports),
        "ngons_gt12_total": sum(r["ngons_gt12"] for r in obj_reports),
        "all_scales_unit": all(r["scale_applied"] for r in obj_reports),
        "materials": mat_reports,
        "objects": obj_reports,
        "all_passed": (
            len(stray_objs) == 0
            and all(r["pass"] for r in obj_reports)
            and all(m["pass"] for m in mat_reports)
        ),
    }

    blend_out = PART_DIR / "kneepads_straps.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))

    meta = {
        "part": "08_kneepads_straps",
        "blend_file": str(blend_out),
        "collection": COL_NAME,
        "blender_version": bpy.app.version_string,
        "knee_z_m": round(knee_z, 5),
        "pants_metadata_status": pants_note,
        "bounds_min_m": bmin,
        "bounds_max_m": bmax,
        "left": info_L,
        "right": info_R,
        "summary": {
            "object_count": qa["object_count"],
            "total_verts": qa["total_verts"],
            "total_polys": qa["total_polys"],
            "all_qa_passed": qa["all_passed"],
        },
        "textures": sorted(p.name for p in TEX_DIR.glob("*.png")),
        "swatch_refs": {
            "knee_shell_charcoal": bp["materials"]["knee_shell_charcoal"]["srgb_hex"],
            "knee_gusset_black": bp["materials"]["knee_gusset_black"]["srgb_hex"],
        },
    }

    (PART_DIR / "_self_qa_metrics.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    (PART_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[kneepads] Saved {blend_out}")
    print(f"[kneepads] QA all_passed={qa['all_passed']} objs={qa['object_count']} verts={qa['total_verts']} polys={qa['total_polys']} nm={qa['non_manifold_total']} ngons>4={qa['ngons_gt4_total']} ngons>12={qa['ngons_gt12_total']}")
    print(f"[kneepads] Clearances L={info_L['clearances_vs_base_body']}")
    print(f"[kneepads] Clearances R={info_R['clearances_vs_base_body']}")
    if not qa["all_passed"]:
        print(json.dumps(qa, indent=2))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
