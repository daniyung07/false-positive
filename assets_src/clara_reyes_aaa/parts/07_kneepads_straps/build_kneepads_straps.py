"""Build Dr. Clara 'Catalyst' Reyes — Part 07: Matte Olive-Drab Crye-Style Tactical Kneepads,
Dark Olive Stretch Gussets & Dual Rear Elastic Cinch Straps (Blender 5.3.1).

Outputs inside parts/07_kneepads_straps/:
  - kneepads_straps.blend   (isolated collection PART_KNEEPADS_STRAPS ONLY)
  - metadata.json           (exact patella centers, strap Z bands, radial clearances vs base_body & pants)
  - _self_qa_metrics.json   (automated hygiene, material, scale & clearance checks)

Interface Contract (00_base_body/base_body.blend: knee_z = 0.4796 m, X = 0.000000 m):
  - Tactical pants (06_tactical_pants) sit at +3.35..7.63 mm front / +4.50..12.57 mm back of knee.
  - Dark olive-charcoal stretch-nylon gusset panel sits at Z ~ 0.395..0.565 m, conformal outside
    BOTH base_body (+9.8..13.5 mm) AND 06_tactical_pants (>= +0.8 mm clearance).
  - Molded matte olive-drab polymer hard-shell kneecap (kneepad_olive #534E3F, sheen=0.0):
    Crye AirFlex ergonomic X-hourglass shield (Z ~ 0.420..0.544 m centered on Knee Z=0.4796 m),
    raised beveled outer rim, recessed inner perimeter channel, sweeping X-arch contour ridges,
    recessed side pockets, angled upper teardrop vent slits, subtle center curved flex contours,
    5 modeled low-profile recessed Delrin fastener rivets per knee, and concrete/mud dust scuffs.
  - Dual horizontal rear elastic cinch straps (24 mm wide x 3.5 mm thick dark olive woven elastic):
      upper strap Z = 0.525..0.549 m (center 0.537 m)
      lower strap Z = 0.435..0.459 m (center 0.447 m)
    wrapping behind EACH knee clear of base_body (+10..14.5 mm target) & 06_tactical_pants,
    terminating into 8 hollow beveled Delrin tri-glide keeper loops + folded anchor tabs + bar-tacks.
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
PANTS_BLEND = ASSET_DIR / "parts" / "06_tactical_pants" / "tactical_pants.blend"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from common_utils import (
    MIN_COAT_ROUGHNESS,
    MIN_ROUGHNESS,
    apply_smooth_by_angle,
    ensure_collection,
    link_to_collection,
    load_blueprint,
    reset_scene,
    sanitize_mesh,
)

COL_NAME = "PART_KNEEPADS_STRAPS"
KNEE_Z_DEFAULT = 0.4796


# ---------------------------------------------------------------------------
# 1. Texture-Backed Realistic PBR Materials (Blender 5.3.1, OpenGL +Y, sheen=0)
# ---------------------------------------------------------------------------

def _load_image(filename: str, colorspace: str) -> bpy.types.Image:
    path = TEX_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing texture: {path}; run generate_textures.py first")
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    try:
        img.pack()
    except Exception:
        pass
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
    ao_dark: float = 0.48,
    ao_dist: float = 0.040,
    rough_bias: float = 0.0,
    rough_min: float = 0.36,
    rough_max: float = 0.94,
    use_wear_attr: bool = False,
    wear_dust_rgb: tuple[float, float, float] = (0.195, 0.155, 0.105),
    cavity_mult_rgb: tuple[float, float, float] = (0.36, 0.36, 0.32),
    wear_rough_target: float = 0.86,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (860, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (480, 0)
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

    wear_fac_out = None
    if use_wear_attr:
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "wear_mask"
        attr.location = (-560, 520)

        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-340, 520)
        nt.links.new(attr.outputs["Color"], sep.inputs["Color"])

        wnoise = nt.nodes.new("ShaderNodeTexNoise")
        wnoise.location = (-560, 740)
        wnoise.inputs["Scale"].default_value = 36.0
        wnoise.inputs["Detail"].default_value = 7.0
        wnoise.inputs["Roughness"].default_value = 0.65
        nt.links.new(tc.outputs["Object"], wnoise.inputs["Vector"])

        mr_w = nt.nodes.new("ShaderNodeMapRange")
        mr_w.location = (-340, 740)
        mr_w.inputs["From Min"].default_value = 0.24
        mr_w.inputs["From Max"].default_value = 0.80
        mr_w.inputs["To Min"].default_value = 0.30
        mr_w.inputs["To Max"].default_value = 1.0
        nt.links.new(wnoise.outputs["Fac"], mr_w.inputs["Value"])

        mult_w = nt.nodes.new("ShaderNodeMath")
        mult_w.operation = "MULTIPLY"
        mult_w.use_clamp = True
        mult_w.location = (-140, 560)
        nt.links.new(sep.outputs["Red"], mult_w.inputs[0])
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

        mix_cav = nt.nodes.new("ShaderNodeMix")
        mix_cav.data_type = "RGBA"
        mix_cav.blend_type = "MULTIPLY"
        mix_cav.location = (220, 300)
        nt.links.new(sep.outputs["Green"], mix_cav.inputs["Factor"])
        nt.links.new(col_out, mix_cav.inputs["A"])
        mix_cav.inputs["B"].default_value = (*cavity_mult_rgb, 1.0)
        col_out = mix_cav.outputs["Result"]

    # Crevice AO grounding
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.location = (-140, 260)
    ao.samples = 8
    ao.inputs["Distance"].default_value = ao_dist

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.location = (250, 140)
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
        mix_wr.inputs["B"].default_value = wear_rough_target
        r_out = mix_wr.outputs["Result"]

    clamp_r = nt.nodes.new("ShaderNodeClamp")
    clamp_r.location = (250, -60)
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
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = coat_weight
    bsdf.inputs["Coat Roughness"].default_value = max(MIN_COAT_ROUGHNESS, coat_roughness)
    return mat


def _make_stitch_material(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (400, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 0)
    # Bonded dark olive-tan heavy-duty nylon thread (reads cleanly on dark olive gusset)
    bsdf.inputs["Base Color"].default_value = (0.092, 0.088, 0.068, 1.0)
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
    # Dark olive-charcoal cord piping lip outlining the gusset panel
    bsdf.inputs["Base Color"].default_value = (0.022, 0.023, 0.017, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.78
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.36
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Roughness"].default_value = 0.38
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# 2. Base-Body (+ Optional 06_tactical_pants) Leg Surface Sampler
# ---------------------------------------------------------------------------

class LegSurfaceSampler:
    """Smooth radial sampler around one leg axis of Clara_BaseBody, floored against 06_tactical_pants."""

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
        self.z_min = 0.34
        self.z_max = 0.62
        self.n_th = 144
        self.n_z = 65
        self._build_radius_grid()

    @staticmethod
    def _build_half_leg_bvh(body_obj: bpy.types.Object, side: int) -> BVHTree:
        mw = body_obj.matrix_world
        bm = bmesh.new()
        bm.from_mesh(body_obj.data)
        bm.transform(mw)
        drop = [v for v in bm.verts if (v.co.x * side < 0.008) or v.co.z < 0.24 or v.co.z > 0.72]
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
            # Ignore thigh cargo pocket / thigh straps / calf pockets that sit outside knee envelope
            nm_l = o.name.lower()
            if any(k in nm_l for k in ("cargo", "calfpocket", "thighstrap", "thighbuckle", "belt", "fly", "hip")):
                continue
            bm = bmesh.new()
            bm.from_mesh(o.data)
            bm.transform(o.matrix_world)
            drop = [v for v in bm.verts if (v.co.x * side < 0.008) or v.co.z < 0.32 or v.co.z > 0.64]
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
        pts = [mw @ v.co for v in body_obj.data.vertices if (mw @ v.co).x * side > 0.015 and 0.28 <= (mw @ v.co).z <= 0.68]
        centers = []
        for k in range(24):
            zt = 0.32 + (0.64 - 0.32) * (k / 23.0)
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

    def _raw_radius_bvh(self, tree: BVHTree, theta: float, z: float, fallback: float = 0.055) -> float:
        c = self.axis_center(z)
        d = self.dir_vec(theta)
        origin = c + d * 0.22
        hit, _nrm, _idx, _dist = tree.ray_cast(origin, -d, 0.28)
        if hit is not None:
            r = (hit - c).dot(d)
            if 0.020 < r < 0.140:
                return r
        return fallback

    def _build_radius_grid(self) -> None:
        raw = [[0.0] * self.n_th for _ in range(self.n_z)]
        raw_p = [[0.0] * self.n_th for _ in range(self.n_z)]
        for iz in range(self.n_z):
            z = self.z_min + (self.z_max - self.z_min) * (iz / (self.n_z - 1))
            for it in range(self.n_th):
                th = -math.pi + (2.0 * math.pi * it) / self.n_th
                rb = self._raw_radius_bvh(self.bvh, th, z, fallback=0.054)
                raw[iz][it] = rb
                if self.pants_bvh is not None:
                    raw_p[iz][it] = max(rb + 0.0040, self._raw_radius_bvh(self.pants_bvh, th, z, fallback=rb + 0.0075))
                else:
                    raw_p[iz][it] = rb + 0.0075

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
        self.smooth_grid = _smooth(raw, passes=2)
        self.pants_smooth_grid = _smooth(raw_p, passes=3)
        # Conformal base sits outside body (+9.6..10mm when dr=+0.0096) AND pants (+1.2mm min!)
        self.fit_base_grid = [
            [max(self.smooth_grid[iz][it], self.pants_smooth_grid[iz][it] - 0.0084) for it in range(self.n_th)]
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
# 3. Math Curves & Clean Manifold Pure-Quad Patch / Tube / Stitch Helpers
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


def dist_to_segment(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> tuple[float, float]:
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    t = 0.0 if l2 < 1e-12 else max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
    cx, cy = ax + vx * t, ay + vy * t
    return math.hypot(px - cx, py - cy), t


def build_polar_patch_solid(
    name: str,
    sampler: LegSurfaceSampler,
    boundary_fn,
    dr_inner_fn,
    dr_outer_fn,
    uv_scale_m: float = 0.13,
    n_ang: int = 64,
    bevel_rings: int = 2,
    wear_fn=None,
    mat: bpy.types.Material | None = None,
    col: bpy.types.Collection | None = None,
) -> tuple[bpy.types.Object, list[tuple[float, float]]]:
    """Watertight, 100% pure-quad elliptical-grid patch mapped onto any smooth star-shaped (theta, z) contour."""
    th0, z0 = 0.0, sampler.knee_z
    bnd = [boundary_fn(2.0 * math.pi * k / n_ang) for k in range(n_ang)]
    assert n_ang % 4 == 0
    m = n_ang // 4

    def disk_uv_to_polar(sx: float, sy: float) -> tuple[float, float]:
        if sx * sx + sy * sy < 1e-12:
            return 0.0, 0.0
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

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    wear_layer = bm.loops.layers.color.new("wear_mask") if wear_fn is not None else None

    r_ref_const = sampler.sample_radius(0.0, z0) + 0.012

    def make_uv_wear(th: float, z: float, r_norm: float, phi: float):
        u = (th * r_ref_const) / uv_scale_m + 0.5
        v = (z - z0) / uv_scale_m + 0.5
        w = wear_fn(th, z, r_norm, phi) if wear_fn is not None else (0.0, 0.0, 0.0, 1.0)
        return (u, v), w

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
            po = sampler.sample_point(th, z, dr_outer_fn(th, z, r_n, phi))
            pi = sampler.sample_point(th, z, dr_inner_fn(th, z, r_n, phi))
            top_v[iy][ix] = bm.verts.new(po)
            bot_v[iy][ix] = bm.verts.new(pi)
            top_meta[iy][ix] = make_uv_wear(th, z, r_n, phi)
            bot_meta[iy][ix] = make_uv_wear(th, z, r_n, phi)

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
            for lp, (uv, _wm) in zip(f_bot.loops, meta_b):
                lp[uv_layer].uv = uv
                if wear_layer is not None:
                    lp[wear_layer] = (0.0, 0.25, 0.0, 1.0)

    perim_coords = (
        [(ix, 0) for ix in range(m)]
        + [(m, iy) for iy in range(m)]
        + [(ix, m) for ix in range(m, 0, -1)]
        + [(0, iy) for iy in range(m, 0, -1)]
    )

    rings_side = [[top_v[iy][ix] for (ix, iy) in perim_coords]]
    rings_meta = [[top_meta[iy][ix] for (ix, iy) in perim_coords]]
    if bevel_rings >= 1:
        for br in range(1, bevel_rings + 1):
            ang_b = (math.pi * br) / (bevel_rings + 1)
            t_in = 0.5 - 0.5 * math.cos(ang_b)
            bulge = math.sin(ang_b) * 0.0013
            row_v = []
            row_m = []
            for ix, iy in perim_coords:
                sx = -1.0 + 2.0 * (ix / m)
                sy = -1.0 + 2.0 * (iy / m)
                r_n, phi = disk_uv_to_polar(sx, sy)
                th, z = eval_tz(r_n, phi)
                bx_p, bz_p = boundary_fn(phi + 0.025)
                bx_m, bz_m = boundary_fn(phi - 0.025)
                dt_b, dz_b = bx_p - bx_m, bz_p - bz_m
                r_ref = sampler.sample_radius(th, z) + 0.011
                nt = Vector((dz_b, -dt_b * r_ref))
                if nt.length > 1e-8:
                    nt.normalize()
                else:
                    nt = Vector((0.0, 1.0))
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
    prev_t = t0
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
    stitch_len: float = 0.0048,
    gap_len: float = 0.0028,
    thread_radius: float = 0.00072,
    closed: bool = True,
    mat: bpy.types.Material | None = None,
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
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
                return pts[i].lerp(pts[i + 1], u), nrms[i].lerp(nrms[i + 1], u).normalized()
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
# 4. Exact Clara Crye AirFlex / X-Hourglass Kneepad Contours (refs/*.jpg!)
# ---------------------------------------------------------------------------

def gusset_boundary_fn_factory(knee_z: float, z_upper_strap: float, z_lower_strap: float):
    """Smooth star-shaped carrier pad contour in (theta_rad, z_m), Z ~ 0.395..0.565 m."""
    ctrl_deg_z = [
        (98.0, z_upper_strap + 0.000),   # upper lateral strap wing
        (82.0, knee_z + 0.076),          # upper lateral arch
        (46.0, knee_z + 0.086),          # outer top brow peak (Z ~ 0.565 m)
        (0.0, knee_z + 0.083),           # center top brow
        (-44.0, knee_z + 0.085),         # medial top brow
        (-78.0, knee_z + 0.074),         # upper medial arch
        (-95.0, z_upper_strap + 0.000),  # upper medial strap wing
        (-72.0, knee_z + 0.012),         # medial C-notch waist between straps
        (-96.0, z_lower_strap + 0.000),  # lower medial strap wing
        (-84.0, knee_z - 0.058),         # lower medial taper
        (-40.0, knee_z - 0.079),         # lower front-medial hem
        (0.0, knee_z - 0.084),           # bottom drop panel (Z ~ 0.396 m!)
        (42.0, knee_z - 0.078),          # lower front-lateral hem
        (86.0, knee_z - 0.058),          # lower lateral taper
        (99.0, z_lower_strap + 0.000),   # lower lateral strap wing
        (74.0, knee_z + 0.012),          # lateral C-notch waist
    ]
    r_eq = 0.062
    ctrl_m = [(math.radians(th_d) * r_eq, z - knee_z) for th_d, z in ctrl_deg_z]
    dense_m = catmull_rom_closed(ctrl_m, samples=256)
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
        return (math.cos(p) * rm) / r_eq, knee_z + math.sin(p) * rm

    return bnd


def shell_boundary_fn_factory(knee_z: float):
    """Clara's rounded ergonomic X-waisted Crye shield (Z ~ 0.420..0.544 m, centered on knee_z+0.002)."""
    z_off = 0.002  # Z center = 0.4816 m -> range ~0.4196..0.5436 m
    ctrl_deg_z = [
        (46.0, knee_z + z_off + 0.028),   # broad upper-lateral lobe
        (42.0, knee_z + z_off + 0.048),   # upper lateral rounded shoulder
        (25.0, knee_z + z_off + 0.060),   # upper brow corner
        (0.0, knee_z + z_off + 0.062),    # top crest (Z = 0.5436 m)
        (-25.0, knee_z + z_off + 0.060),
        (-42.0, knee_z + z_off + 0.048),
        (-46.0, knee_z + z_off + 0.028),
        (-41.5, knee_z + z_off + 0.002),  # gentle hourglass side waist
        (-41.0, knee_z + z_off - 0.026),  # lower rounded lobe
        (-33.5, knee_z + z_off - 0.046),
        (-19.0, knee_z + z_off - 0.058),
        (0.0, knee_z + z_off - 0.062),    # bottom cup (Z = 0.4196 m)
        (19.0, knee_z + z_off - 0.058),
        (33.5, knee_z + z_off - 0.046),
        (41.0, knee_z + z_off - 0.026),
        (41.5, knee_z + z_off + 0.002),
    ]
    r_eq = 0.064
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
        return (math.cos(p) * rm) / r_eq, knee_z + math.sin(p) * rm

    return bnd


def shell_profile_height_and_wear(th: float, z: float, r_n: float, phi: float, knee_z: float) -> tuple[float, float, float]:
    """Sculpted olive Crye AirFlex / X-hourglass shield matching Clara refs (front/3q/left_profile).

    Returns (extra_r_above_gusset_m, dust_wear_0_1, cavity_dark_0_1).
    """
    del phi
    z_rel = z - (knee_z + 0.002)
    # Normalized shield coordinates: u in [-1, 1] width, v in [-1, 1] height
    u = (th * 0.064) / 0.048
    v = z_rel / 0.062

    # 1. Base ergonomic dome over patella (silky smooth C2 profile)
    dome = 0.0054 * max(0.0, 1.0 - (r_n * 0.88) ** 2.3)
    patella_apex = 0.0024 * math.exp(-0.5 * ((u / 0.38) ** 2 + ((v + 0.08) / 0.34) ** 2))

    # 2. Smooth molded raised outer shield rim + recessed perimeter channel groove (>=5 quads wide!)
    rim_in = smoothstep(0.74, 0.84, r_n)
    rim_out = 1.0 - smoothstep(0.91, 1.0, r_n)
    rim = 0.0034 * rim_in * rim_out
    ch_dip = -0.0019 * math.exp(-0.5 * ((r_n - 0.745) / 0.044) ** 2)
    edge_drop = -0.0018 * smoothstep(0.90, 1.0, r_n)

    # 3. Signature sweeping X-hourglass ridge frame (silky C2 Gaussian >=5 quads wide — ZERO sawtooth!)
    inside_mask = 1.0 - smoothstep(0.66, 0.77, r_n)
    au = abs(u)
    u_arch = 0.275 + 0.54 * (v * v)  # waist at ±0.275 (v=0), sweeping cleanly to ±0.72 at v=±0.90
    d_arch = au - u_arch

    x_ridge = 0.0024 * math.exp(-0.5 * (d_arch / 0.095) ** 2) * inside_mask
    x_groove_out = math.exp(-0.5 * ((d_arch - 0.165) / 0.062) ** 2) * inside_mask
    x_groove_in = math.exp(-0.5 * ((d_arch + 0.165) / 0.062) ** 2) * inside_mask

    # Gently stepped recessed lateral & medial side wing pockets outside the hourglass arches
    side_pocket_mask = smoothstep(0.02, 0.22, d_arch) * inside_mask
    side_pocket = -0.0019 * side_pocket_mask

    # Smooth upper & lower triangular basins between the arches (vents sit flush as aligned 3D inserts!)
    center_mask = 1.0 - smoothstep(-0.14, 0.04, d_arch)
    upper_basin = -0.00095 * smoothstep(0.16, 0.36, v) * center_mask * inside_mask
    lower_basin = -0.00075 * smoothstep(-0.16, -0.36, v) * center_mask * inside_mask

    # Soft pre-indentation directly beneath each 3D teardrop vent insert (smooth wide Gaussian, zero cliff!)
    d_vl, t_vl = dist_to_segment(au, v, 0.175, 0.26, 0.295, 0.51)
    vent_soft = math.exp(-0.5 * (d_vl / (0.075 + 0.025 * t_vl)) ** 2) * inside_mask
    vent_dip = -0.00065 * vent_soft

    # Subtle curved center flex contour across mid-patella bridge (wide smooth Gaussians!)
    v_curved = v + 0.10 * (u * u)
    bridge_mask = center_mask * math.exp(-0.5 * ((v - 0.01) / 0.19) ** 2) * (1.0 - smoothstep(0.20, 0.36, au))
    rib_cav = 0.0
    for vc in (0.095, -0.095):
        groove = math.exp(-0.5 * ((v_curved - vc) / 0.045) ** 2)
        rib_cav = max(rib_cav, groove)
    rib_h = -0.00055 * rib_cav * bridge_mask

    extra = (
        dome + patella_apex + rim + ch_dip + edge_drop
        + x_ridge - 0.00085 * x_groove_out - 0.00055 * x_groove_in
        + side_pocket + upper_basin + lower_basin + vent_dip + rib_h
    )

    # Restrained earthy concrete/mud dust wear (preserves rich matte olive-drab #534E3F!)
    lower_wear = smoothstep(0.005, -0.050, z_rel) * (1.0 - smoothstep(0.68, 0.96, r_n)) * 0.48
    rim_wear = rim_in * rim_out * (0.16 + 0.30 * smoothstep(0.012, -0.044, z_rel))
    apex_wear = math.exp(-0.5 * ((u / 0.38) ** 2 + ((v + 0.06) / 0.30) ** 2)) * 0.18
    ridge_wear = smoothstep(0.45, 0.95, x_ridge / 0.0024) * 0.24
    wear = max(lower_wear, rim_wear, apex_wear, ridge_wear)
    wear = max(0.0, min(0.72, wear))

    # Smooth dark cavity AO in perimeter groove, hourglass trenches, vent seats & flex lines
    groove_cav = math.exp(-0.5 * ((r_n - 0.745) / 0.038) ** 2) * 0.85
    cav = max(
        groove_cav,
        x_groove_out * 0.78,
        x_groove_in * 0.48,
        side_pocket_mask * 0.38,
        vent_soft * 0.45,
        rib_cav * bridge_mask * 0.55,
    )
    return extra, wear, cav


def build_shell_rivets(
    name: str,
    sampler: LegSurfaceSampler,
    knee_z: float,
    shell_bnd,
    dr_shell_outer_fn,
    mat: bpy.types.Material | None = None,
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """5 crisp beveled low-profile polymer fastener rivets seated flush on each hard-shell shield."""
    z_off = 0.002
    specs = [
        # (theta_deg, z_offset_from_center, radius_m, height_m)
        (26.5, +0.0365, 0.0036, 0.0019),   # upper lateral corner rivet
        (-26.5, +0.0365, 0.0036, 0.0019),  # upper medial corner rivet
        (0.0, +0.0430, 0.0029, 0.0015),    # top center dimple rivet
        (24.5, -0.0320, 0.0036, 0.0019),   # lower lateral corner rivet
        (-24.5, -0.0320, 0.0036, 0.0019),  # lower medial corner rivet
    ]
    bm = bmesh.new()
    for th_d, dz, rad, h in specs:
        th = math.radians(th_d)
        z = knee_z + z_off + dz
        dx = th * 0.064
        dy = z - knee_z
        phi = math.atan2(dy, dx) % (2.0 * math.pi)
        bx, bz = shell_bnd(phi)
        denom = math.hypot(bx * 0.064, bz - knee_z)
        r_n = min(0.98, math.hypot(dx, dy) / max(1e-6, denom))
        dr = dr_shell_outer_fn(th, z, r_n, phi) - 0.0005
        p = sampler.sample_point(th, z, dr)
        n = sampler.sample_normal(th, z, dr)
        rot = n.to_track_quat("Z", "Y").to_matrix().to_4x4()
        xf = Matrix.Translation(p) @ rot

        # Outer recessed washer collar (8-sided ring prism, clean quads!)
        bmesh.ops.create_cone(
            bm, cap_ends=True, cap_tris=False, segments=8,
            radius1=rad * 1.12, radius2=rad * 0.96, depth=h * 0.65,
            matrix=xf @ Matrix.Translation((0.0, 0.0, h * 0.32)),
        )
        # Inner slightly raised button head
        bmesh.ops.create_cone(
            bm, cap_ends=True, cap_tris=False, segments=8,
            radius1=rad * 0.68, radius2=rad * 0.50, depth=h * 0.55,
            matrix=xf @ Matrix.Translation((0.0, 0.0, h * 0.85)),
        )

    # Clean box/planar UVs + triangulate 8-gon caps so 0 n-gons > 4
    for f in [f for f in list(bm.faces) if len(f.verts) > 4]:
        bmesh.ops.triangulate(bm, faces=[f])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for lp in f.loops:
            lp[uv_layer].uv = (lp.vert.co.x * 28.0, lp.vert.co.z * 28.0)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    (col or bpy.context.scene.collection).objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def build_shell_vent_inserts(
    name: str,
    sampler: LegSurfaceSampler,
    knee_z: float,
    shell_bnd,
    dr_shell_outer_fn,
    mat_rim: bpy.types.Material | None = None,
    mat_slot: bpy.types.Material | None = None,
    col: bpy.types.Collection | None = None,
) -> list[bpy.types.Object]:
    """2 razor-clean aligned 3D teardrop ventilation slots (beveled frame + dark recessed slot core) per shield."""
    z_off = 0.002
    n_t = 14
    n_loop = 24

    def eval_shell_pt(u_val: float, v_val: float, dr_extra: float) -> Vector:
        th = (u_val * 0.048) / 0.064
        z = knee_z + z_off + v_val * 0.062
        dx = th * 0.064
        dy = z - knee_z
        phi = math.atan2(dy, dx) % (2.0 * math.pi)
        bx, bz = shell_bnd(phi)
        denom = math.hypot(bx * 0.064, bz - knee_z)
        r_n = min(0.98, math.hypot(dx, dy) / max(1e-6, denom))
        dr = dr_shell_outer_fn(th, z, r_n, phi) + dr_extra
        return sampler.sample_point(th, z, dr)

    def make_teardrop_contour(side_s: float, w_scale: float = 1.0, len_pad: float = 0.0) -> list[tuple[float, float]]:
        # Centerline from inner-lower (0.175, 0.26) -> outer-upper (0.295, 0.51)
        ax, ay = 0.175, 0.26
        bx, by = 0.295, 0.51
        dx, dy = bx - ax, by - ay
        ll = math.hypot(dx, dy)
        tx, ty = dx / ll, dy / ll
        nx, ny = -ty, tx
        ax -= tx * len_pad
        ay -= ty * len_pad
        bx += tx * len_pad
        by += ty * len_pad
        cx, cy = 0.5 * (ax + bx), 0.5 * (ay + by)
        hl = 0.5 * math.hypot(bx - ax, by - ay)
        pts = []
        for k in range(n_loop):
            ang = 2.0 * math.pi * k / n_loop
            s_along = math.cos(ang)       # -1 bottom tip .. +1 upper wide lobe
            s_across = math.sin(ang)
            # Teardrop taper: sleek narrow bottom tip, rounded fuller upper head
            t01 = 0.5 * (s_along + 1.0)
            half_w = (0.017 + 0.024 * (t01 ** 0.85)) * w_scale
            u_pt = (cx + tx * (s_along * hl) + nx * (s_across * half_w)) * side_s
            v_pt = cy + ty * (s_along * hl) + ny * (s_across * half_w)
            pts.append((u_pt, v_pt))
        return pts

    # 1. Dark recessed teardrop slot cores (closed watertight pure-quad solids hugging shell!)
    bm_slot = bmesh.new()
    bm_rim = bmesh.new()
    for side_s in (1.0, -1.0):
        # Inner dark slot plug sitting proud +0.45mm cleanly above the soft-indented basin
        ring_outer_uv = make_teardrop_contour(side_s, w_scale=0.82, len_pad=0.0)
        ring_top_uv = make_teardrop_contour(side_s, w_scale=0.68, len_pad=-0.008)
        v_bot = [bm_slot.verts.new(eval_shell_pt(u, v, -0.0012)) for u, v in ring_outer_uv]
        v_top = [bm_slot.verts.new(eval_shell_pt(u, v, 0.00045)) for u, v in ring_top_uv]
        for i in range(n_loop):
            ni = (i + 1) % n_loop
            bm_slot.faces.new((v_bot[i], v_bot[ni], v_top[ni], v_top[i]))
        # Clean closed front & back caps (triangulated only on tiny hidden core — zero n-gons > 4!)
        f_top = bm_slot.faces.new(v_top)
        f_bot = bm_slot.faces.new(list(reversed(v_bot)))
        bmesh.ops.triangulate(bm_slot, faces=[f_top, f_bot])

        # Subtle molded olive-shell teardrop collar bevel framing the dark slot seamlessly!
        c_in = make_teardrop_contour(side_s, w_scale=0.76, len_pad=-0.004)
        c_mid = make_teardrop_contour(side_s, w_scale=1.12, len_pad=0.012)
        c_out = make_teardrop_contour(side_s, w_scale=1.42, len_pad=0.026)
        r_b_in = [bm_rim.verts.new(eval_shell_pt(u, v, -0.0014)) for u, v in c_in]
        r_t_in = [bm_rim.verts.new(eval_shell_pt(u, v, 0.00095)) for u, v in c_in]
        r_t_mid = [bm_rim.verts.new(eval_shell_pt(u, v, 0.00110)) for u, v in c_mid]
        r_b_out = [bm_rim.verts.new(eval_shell_pt(u, v, -0.0012)) for u, v in c_out]
        for i in range(n_loop):
            ni = (i + 1) % n_loop
            bm_rim.faces.new((r_b_in[i], r_b_in[ni], r_t_in[ni], r_t_in[i]))
            bm_rim.faces.new((r_t_in[i], r_t_in[ni], r_t_mid[ni], r_t_mid[i]))
            bm_rim.faces.new((r_t_mid[i], r_t_mid[ni], r_b_out[ni], r_b_out[i]))
            bm_rim.faces.new((r_b_out[i], r_b_out[ni], r_b_in[ni], r_b_in[i]))

    out_objs = []
    for suf, bm, mat in (("_Slot", bm_slot, mat_slot), ("_Bezel", bm_rim, mat_rim)):
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        uv_l = bm.loops.layers.uv.new("UVMap")
        wear_l = bm.loops.layers.color.new("wear_mask")
        for f in bm.faces:
            for lp in f.loops:
                lp[uv_l].uv = (lp.vert.co.x * 8.0 + 0.5, lp.vert.co.z * 8.0 + 0.5)
                lp[wear_l] = (0.08, 0.25 if suf == "_Bezel" else 0.0, 0.0, 1.0)
        m = bpy.data.meshes.new(f"{name}{suf}")
        bm.to_mesh(m)
        bm.free()
        o = bpy.data.objects.new(f"{name}{suf}", m)
        (col or bpy.context.scene.collection).objects.link(o)
        if mat is not None:
            o.data.materials.append(mat)
        apply_smooth_by_angle(o, angle_deg=48.0, weighted_normal=False)
        out_objs.append(o)
    return out_objs


# ---------------------------------------------------------------------------
# 5. Dual Rear Elastic Straps & Beveled Hollow Delrin Tri-Glide Keepers
# ---------------------------------------------------------------------------

def build_elastic_strap(
    name: str,
    sampler: LegSurfaceSampler,
    z_center: float,
    th_start_deg: float,
    th_end_deg: float,
    height_m: float = 0.024,
    thickness_m: float = 0.0035,
    dr_inner: float = 0.0094,
    rear_drop_m: float = 0.0020,
    n_u: int = 44,
    mat: bpy.types.Material | None = None,
    col: bpy.types.Collection | None = None,
) -> tuple[bpy.types.Object, list[Vector]]:
    """Closed beveled dark-olive elastic webbing strap with rear-center mud/dust wear_mask."""
    t0 = math.radians(th_start_deg)
    t1 = math.radians(th_end_deg)
    if t1 <= t0:
        t1 += 2.0 * math.pi

    # Sample raw radii across the FULL 24 mm vertical strap height so neither top nor bottom rim clips pants!
    hw = height_m * 0.5
    raw_rs = []
    thetas = [t0 + (t1 - t0) * (i / (n_u - 1)) for i in range(n_u)]
    zs = []
    for i, th in enumerate(thetas):
        u = i / (n_u - 1)
        zt = z_center - rear_drop_m * math.sin(u * math.pi)
        zs.append(zt)
        r_max = max(
            sampler.sample_radius(th, zt + dz)
            for dz in (-hw, -hw * 0.5, 0.0, hw * 0.5, hw)
        )
        if sampler.pants_bvh is not None:
            rp_max = max(
                sampler.sample_pants_radius(th, zt + dz)
                for dz in (-hw, -hw * 0.5, 0.0, hw * 0.5, hw)
            )
            r_max = max(r_max, rp_max - dr_inner + 0.0010)
        raw_rs.append(r_max)

    # Tension-bridge smoothing strictly >= raw_rs so straps bridge tautly with zero pants clip
    tension_rs = raw_rs[:]
    for _ in range(8):
        nxt = tension_rs[:]
        for i in range(1, n_u - 1):
            avg = (tension_rs[i - 1] + tension_rs[i + 1]) * 0.5
            nxt[i] = max(raw_rs[i], avg * 0.65 + tension_rs[i] * 0.35)
        tension_rs = nxt

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    wear_layer = bm.loops.layers.color.new("wear_mask")
    ht = thickness_m * 0.5
    ch_w = 0.0014
    ch_t = 0.00085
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
    u_fracs = []
    cum_u = [0.0]

    for i, (th, zt, rr) in enumerate(zip(thetas, zs, tension_rs)):
        c = sampler.axis_center(zt)
        d = sampler.dir_vec(th)
        r_mid = rr + dr_inner + ht
        p_mid = c + d * r_mid
        center_pts.append(p_mid)
        u_fracs.append(i / (n_u - 1))
        if i > 0:
            cum_u.append(cum_u[-1] + (p_mid - center_pts[-2]).length)
        up = Vector((0.0, 0.0, 1.0))
        ring_v = []
        for pv, pt in prof:
            crown = 0.00042 * (1.0 - (pv / hw) ** 2) if pt > 0 else 0.0
            ring_v.append(bm.verts.new(p_mid + up * pv + d * (pt + crown)))
        rings.append(ring_v)

    for i in range(n_u - 1):
        r0, r1 = rings[i], rings[i + 1]
        u0 = cum_u[i] / 0.048
        u1 = cum_u[i + 1] / 0.048
        # Earthy mud/dust concentrated on center-back of strap (matching refs/back.jpg!)
        w0 = math.exp(-0.5 * ((u_fracs[i] - 0.5) / 0.24) ** 2) * 0.42
        w1 = math.exp(-0.5 * ((u_fracs[i + 1] - 0.5) / 0.24) ** 2) * 0.42
        for k in range(np_ring):
            nk = (k + 1) % np_ring
            v0 = (k / np_ring) * 3.0
            v1 = ((k + 1) / np_ring) * 3.0
            is_outer = prof[k][1] > 0.0 or prof[nk][1] > 0.0
            wm0 = (w0 if is_outer else 0.08, 0.08 if not is_outer else 0.0, 0.0, 1.0)
            wm1 = (w1 if is_outer else 0.08, 0.08 if not is_outer else 0.0, 0.0, 1.0)
            f = bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
            for lp, uv, wm in zip(f.loops, ((u0, v0), (u0, v1), (u1, v1), (u1, v0)), (wm0, wm0, wm1, wm1)):
                lp[uv_layer].uv = uv
                lp[wear_layer] = wm

    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in [f for f in list(bm.faces) if len(f.verts) > 4]:
        bmesh.ops.triangulate(bm, faces=[f])
    for f in bm.faces:
        for lp in f.loops:
            if lp[uv_layer].uv.length == 0.0:
                lp[uv_layer].uv = (0.5, 0.5)
                lp[wear_layer] = (0.0, 0.0, 0.0, 1.0)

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
    dr_base: float = 0.0094,
    is_lateral: bool = True,
    mat_hw: bpy.types.Material | None = None,
    mat_strap: bpy.types.Material | None = None,
    mat_stitch: bpy.types.Material | None = None,
    col: bpy.types.Collection | None = None,
) -> list[bpy.types.Object]:
    """Hollow beveled Delrin tri-glide keeper loop + folded anchor tab + bar-tack stitch ribs."""
    th = math.radians(theta_deg)
    n_out = sampler.sample_normal(th, z_center, dr_base)
    n_out = Vector((n_out.x, n_out.y, 0.0)).normalized()
    up = Vector((0.0, 0.0, 1.0))
    t_rear = up.cross(n_out).normalized()
    if t_rear.y < 0.0:
        t_rear.negate()

    rot_m = Matrix((
        (t_rear.x, n_out.x, up.x, 0.0),
        (t_rear.y, n_out.y, up.y, 0.0),
        (t_rear.z, n_out.z, up.z, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    # Match keeper loop center radius to strap's full-height envelope
    hw_s = strap_height_m * 0.5
    r_strap_env = max(
        sampler.sample_radius(th, z_center + dz)
        for dz in (-hw_s, 0.0, hw_s)
    )
    if sampler.pants_bvh is not None:
        rp_env = max(
            sampler.sample_pants_radius(th, z_center + dz)
            for dz in (-hw_s, 0.0, hw_s)
        )
        r_strap_env = max(r_strap_env, rp_env - dr_base + 0.0010)
    c_s = sampler.axis_center(z_center)
    p_surf = c_s + sampler.dir_vec(th) * (r_strap_env + dr_base + 0.0019)

    # 1. Hollow beveled rectangular tri-glide frame
    bm = bmesh.new()
    bar_w = 0.0044 if is_lateral else 0.0037
    loop_len = 0.0150 if is_lateral else 0.0124
    inner_h = strap_height_m + 0.0018
    outer_h = inner_h + bar_w * 2.0
    frame_d = 0.0072 if is_lateral else 0.0064

    for sz in (-1.0, 1.0):
        bmesh.ops.create_cube(
            bm, size=1.0,
            matrix=Matrix.Translation((0.0, frame_d * 0.14, sz * (inner_h + bar_w) * 0.5))
            @ Matrix.Diagonal((loop_len, frame_d, bar_w, 1.0)),
        )
    for sx in (-1.0, 1.0):
        bmesh.ops.create_cube(
            bm, size=1.0,
            matrix=Matrix.Translation((sx * (loop_len - bar_w) * 0.5, frame_d * 0.22, 0.0))
            @ Matrix.Diagonal((bar_w, frame_d * 0.82, outer_h, 1.0)),
        )
    if is_lateral:
        bmesh.ops.create_cube(
            bm, size=1.0,
            matrix=Matrix.Translation((0.0, frame_d * 0.36, 0.0))
            @ Matrix.Diagonal((0.0036, frame_d * 0.44, outer_h * 0.96, 1.0)),
        )

    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.00072, segments=2, affect="EDGES", clamp_overlap=True)
    bmesh.ops.transform(bm, matrix=Matrix.Translation(p_surf) @ rot_m, verts=bm.verts)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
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

    # 2. Forward-facing folded webbing anchor tab bridging keeper into gusset wing
    tab_bm = bmesh.new()
    tab_len = 0.020
    bmesh.ops.create_cube(
        tab_bm, size=1.0,
        matrix=Matrix.Translation((-tab_len * 0.48, 0.0020, 0.0))
        @ Matrix.Diagonal((tab_len, 0.0038, strap_height_m * 0.96, 1.0)),
    )
    bmesh.ops.bevel(tab_bm, geom=list(tab_bm.edges), offset=0.00058, segments=1, affect="EDGES", clamp_overlap=True)
    bmesh.ops.transform(tab_bm, matrix=Matrix.Translation(p_surf) @ rot_m, verts=tab_bm.verts)
    bmesh.ops.recalc_face_normals(tab_bm, faces=tab_bm.faces)
    uv_t = tab_bm.loops.layers.uv.new("UVMap")
    wear_t = tab_bm.loops.layers.color.new("wear_mask")
    for f in tab_bm.faces:
        for lp in f.loops:
            lp[uv_t].uv = ((lp.vert.co - p_surf).dot(t_rear) * 20.0, (lp.vert.co.z - z_center) * 40.0 + 0.5)
            lp[wear_t] = (0.06, 0.0, 0.0, 1.0)
    m_tab = bpy.data.meshes.new(f"{name_prefix}_Tab")
    tab_bm.to_mesh(m_tab)
    tab_bm.free()
    o_tab = bpy.data.objects.new(f"{name_prefix}_Tab", m_tab)
    (col or bpy.context.scene.collection).objects.link(o_tab)
    if mat_strap:
        o_tab.data.materials.append(mat_strap)

    # 3. Double vertical bar-tack stitch ribs on anchor tab
    st_bm = bmesh.new()
    for sx_off in (-0.0140, -0.0106):
        for iz in range(5):
            zf = (-0.42 + 0.84 * (iz / 4.0)) * strap_height_m
            bmesh.ops.create_cube(
                st_bm, size=1.0,
                matrix=Matrix.Translation((sx_off, 0.0043, zf))
                @ Matrix.Diagonal((0.0014, 0.0010, 0.0031, 1.0)),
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
    z_upper = 0.537   # exact strap band 0.525..0.549 m
    z_lower = 0.447   # exact strap band 0.435..0.459 m
    strap_h = 0.024   # 24 mm wide
    strap_t = 0.0035  # 3.5 mm thick
    # Conformal clearance off fit_base: >= +9.6mm off base_body AND >= +1.2mm off 06_tactical_pants!
    gusset_in_base = 0.0096
    gusset_out_base = 0.0132
    strap_dr = 0.0096

    gusset_bnd = gusset_boundary_fn_factory(knee_z, z_upper, z_lower)
    shell_bnd = shell_boundary_fn_factory(knee_z)

    # --- A. Dark Olive-Charcoal Stretch-Nylon Knee Gusset Surround ---
    def gusset_inner_dr(th: float, z: float, r_n: float, phi: float) -> float:
        del th, z, phi
        return gusset_in_base - 0.0005 * smoothstep(0.88, 1.0, r_n)

    def gusset_outer_dr(th: float, z: float, r_n: float, phi: float) -> float:
        del phi
        wing_mask = smoothstep(0.58, 0.92, abs(th)) * (1.0 - smoothstep(0.82, 0.98, r_n))
        pleats = 0.0010 * math.sin((z - knee_z) * 155.0 + abs(th) * 3.5) * wing_mask
        hem = -0.0020 * smoothstep(0.88, 1.0, r_n)
        return gusset_out_base + pleats + hem

    gusset_obj, gusset_poly = build_polar_patch_solid(
        f"Kneepad_Gusset_{tag}",
        sampler,
        gusset_bnd,
        gusset_inner_dr,
        gusset_outer_dr,
        uv_scale_m=0.072,
        n_ang=68,
        bevel_rings=2,
        mat=mats["gusset"],
        col=col,
    )
    apply_smooth_by_angle(gusset_obj, angle_deg=42.0, weighted_normal=True)

    # --- B. Gusset Perimeter Cord Piping Welt + Outer Saddle-Stitch Ring ---
    piping_pts = [sampler.sample_point(th, z, gusset_in_base + 0.0018) for (th, z) in gusset_poly]
    piping_obj = create_closed_tube_on_surface(
        f"Kneepad_GussetPiping_{tag}",
        piping_pts,
        radius=0.00155,
        sides=8,
        closed=True,
        mat=mats["piping"],
        col=col,
    )
    apply_smooth_by_angle(piping_obj, angle_deg=55.0, weighted_normal=False)

    inner_stitch_tz = [(th * 0.94, knee_z + (z - knee_z) * 0.94) for (th, z) in gusset_poly]
    stitch_outer_obj = create_surface_stitches(
        f"Kneepad_GussetStitches_Outer_{tag}",
        inner_stitch_tz,
        sampler,
        lambda th, z: gusset_outer_dr(th, z, 0.90, 0.0) + 0.00025,
        stitch_len=0.0048,
        gap_len=0.0029,
        thread_radius=0.00068,
        closed=True,
        mat=mats["stitch"],
        col=col,
    )

    # --- C. Sculpted Matte Olive-Drab Polymer Hard-Shell (Crye X-Hourglass Shield) ---
    def shell_inner_dr(th: float, z: float, r_n: float, phi: float) -> float:
        del th, z, r_n, phi
        return 0.0102

    def shell_outer_dr(th: float, z: float, r_n: float, phi: float) -> float:
        extra, _w, _c = shell_profile_height_and_wear(th, z, r_n, phi, knee_z)
        return 0.0136 + extra

    def shell_wear_fn(th: float, z: float, r_n: float, phi: float):
        _e, wear, cav = shell_profile_height_and_wear(th, z, r_n, phi, knee_z)
        return (wear, cav, 0.0, 1.0)

    shell_obj, shell_poly = build_polar_patch_solid(
        f"Kneepad_Shell_{tag}",
        sampler,
        shell_bnd,
        shell_inner_dr,
        shell_outer_dr,
        uv_scale_m=0.120,
        n_ang=200,  # 50x50 pure quads = razor-sharp hourglass ridge, bevel rim & diagonal teardrop vents!
        bevel_rings=3,
        wear_fn=shell_wear_fn,
        mat=mats["shell"],
        col=col,
    )
    apply_smooth_by_angle(shell_obj, angle_deg=38.0, weighted_normal=True)

    # 5 low-profile beveled polymer fastener rivets mounted flush on shield
    rivets_obj = build_shell_rivets(
        f"Kneepad_ShellRivets_{tag}",
        sampler,
        knee_z,
        shell_bnd,
        shell_outer_dr,
        mat=mats["hardware"],
        col=col,
    )
    apply_smooth_by_angle(rivets_obj, angle_deg=45.0, weighted_normal=False)

    # 2 razor-clean aligned 3D beveled teardrop ventilation slot inserts per shield
    vent_objs = build_shell_vent_inserts(
        f"Kneepad_ShellVents_{tag}",
        sampler,
        knee_z,
        shell_bnd,
        shell_outer_dr,
        mat_rim=mats["shell"],
        mat_slot=mats["piping"],
        col=col,
    )

    # Raised gusset collar welt cradling hard-shell edge tightly
    collar_pts = [sampler.sample_point(th * 1.03, knee_z + (z - knee_z) * 1.03, 0.0136) for (th, z) in shell_poly]
    collar_obj = create_closed_tube_on_surface(
        f"Kneepad_ShellCollar_{tag}",
        collar_pts,
        radius=0.0022,
        sides=8,
        closed=True,
        mat=mats["gusset"],
        col=col,
    )
    apply_smooth_by_angle(collar_obj, angle_deg=50.0, weighted_normal=False)

    collar_stitch_tz = [(th * 1.135, knee_z + (z - knee_z) * 1.13) for (th, z) in shell_poly]
    stitch_collar_obj = create_surface_stitches(
        f"Kneepad_GussetStitches_Collar_{tag}",
        collar_stitch_tz,
        sampler,
        lambda th, z: gusset_out_base + 0.00028,
        stitch_len=0.0044,
        gap_len=0.0026,
        thread_radius=0.00066,
        closed=True,
        mat=mats["stitch"],
        col=col,
    )

    # --- D. Dual Horizontal Rear Elastic Cinch Straps (Z 0.525..0.549 & 0.435..0.459 m) ---
    strap_u_obj, _ = build_elastic_strap(
        f"Kneepad_StrapUpper_{tag}",
        sampler,
        z_center=z_upper,
        th_start_deg=86.0,
        th_end_deg=278.0,  # -82 deg medial
        height_m=strap_h,
        thickness_m=strap_t,
        dr_inner=strap_dr,
        rear_drop_m=0.0020,
        n_u=44,
        mat=mats["strap"],
        col=col,
    )
    apply_smooth_by_angle(strap_u_obj, angle_deg=40.0, weighted_normal=True)

    strap_l_obj, _ = build_elastic_strap(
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

    # --- E. 4 Hollow Beveled Delrin Tri-Glide Keeper Loops + Anchor Tabs + Bar-Tacks per Knee ---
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

    def measure_clr(obj: bpy.types.Object) -> dict:
        vals = sorted(sampler.raw_clearance(obj.matrix_world @ v.co) for v in obj.data.vertices)
        n = len(vals)
        return {
            "min_mm": round(vals[0] * 1000.0, 2),
            "p05_mm": round(vals[int(0.05 * (n - 1))] * 1000.0, 2),
            "mean_mm": round((sum(vals) / n) * 1000.0, 2),
            "p95_mm": round(vals[int(0.95 * (n - 1))] * 1000.0, 2),
            "max_mm": round(vals[-1] * 1000.0, 2),
        }

    def measure_pants_clr(obj: bpy.types.Object) -> dict | None:
        if sampler.pants_bvh is None:
            return None
        vals = [sampler.pants_clearance(obj.matrix_world @ v.co) for v in obj.data.vertices]
        vals = sorted(v for v in vals if v is not None)
        if not vals:
            return None
        n = len(vals)
        pen = sum(1 for v in vals if v < -0.0001)
        return {
            "min_mm": round(vals[0] * 1000.0, 2),
            "p05_mm": round(vals[int(0.05 * (n - 1))] * 1000.0, 2),
            "mean_mm": round((sum(vals) / n) * 1000.0, 2),
            "max_mm": round(vals[-1] * 1000.0, 2),
            "penetrated_verts": pen,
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
            shell_obj.name, rivets_obj.name, collar_obj.name, stitch_collar_obj.name,
            strap_u_obj.name, strap_l_obj.name,
        ] + [o.name for o in vent_objs] + [o.name for o in hw_objs],
    }


# ---------------------------------------------------------------------------
# 7. Hygiene Audit & Main Build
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
    print(f"[clara_kneepads] Using knee_z = {knee_z:.5f} m (from base_body metadata)")

    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if n == "Clara_BaseBody"]
    base_obj = dt.objects[0]
    if base_obj is None:
        raise RuntimeError(f"Clara_BaseBody not found in {BASE_BODY_BLEND}")
    scene.collection.objects.link(base_obj)
    bpy.context.view_layer.update()

    pants_objs: list[bpy.types.Object] = []
    pants_cols: list[bpy.types.Collection] = []
    pants_note = "not_yet_available"
    if PANTS_BLEND.exists():
        with bpy.data.libraries.load(str(PANTS_BLEND), link=False) as (df, dt):
            dt.collections = [n for n in df.collections if n == "PART_TACTICAL_PANTS"]
        for pc in dt.collections:
            if pc is not None:
                pants_cols.append(pc)
                for o in list(pc.all_objects):
                    if o.type == "MESH":
                        scene.collection.objects.link(o)
                        pants_objs.append(o)
        bpy.context.view_layer.update()
        pants_note = f"conformed_against_{len(pants_objs)}_meshes_in_{PANTS_BLEND.name}"
        print(f"[clara_kneepads] Loaded {len(pants_objs)} read-only pants meshes for clearance floor")

    sampler_L = LegSurfaceSampler(base_obj, side=+1, knee_z=knee_z, pants_objs=pants_objs)
    sampler_R = LegSurfaceSampler(base_obj, side=-1, knee_z=knee_z, pants_objs=pants_objs)

    col = ensure_collection(COL_NAME)

    mats = {
        "shell": _make_textured_pbr(
            "Mat_Knee_Shell",
            "kneepad_shell",
            uv_scale=(1.0, 1.0, 1.0),
            normal_strength=0.92,
            metallic=0.04,
            specular_ior=0.44,
            coat_weight=0.06,
            coat_roughness=0.34,
            ao_dark=0.54,
            ao_dist=0.032,
            rough_min=0.46,
            rough_max=0.90,
            use_wear_attr=True,
            wear_dust_rgb=(0.112, 0.096, 0.066),   # subtle earthy olive-brown concrete dust (linear)
            cavity_mult_rgb=(0.24, 0.24, 0.19),
            wear_rough_target=0.86,
        ),
        "gusset": _make_textured_pbr(
            "Mat_Knee_Gusset",
            "kneepad_gusset",
            uv_scale=(2.2, 2.2, 1.0),
            normal_strength=0.72,
            metallic=0.0,
            specular_ior=0.34,
            coat_weight=0.0,
            ao_dark=0.56,
            ao_dist=0.032,
            rough_min=0.72,
            rough_max=0.96,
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
            ao_dist=0.028,
            rough_min=0.70,
            rough_max=0.94,
            use_wear_attr=True,
            wear_dust_rgb=(0.088, 0.076, 0.050),
            cavity_mult_rgb=(0.40, 0.40, 0.35),
            wear_rough_target=0.88,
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
            ao_dist=0.018,
            rough_min=0.35,
            rough_max=0.64,
        ),
        "piping": _make_piping_material("Mat_Knee_Piping"),
        "stitch": _make_stitch_material("Mat_Knee_Stitch"),
    }

    info_L = build_knee_assembly("L", sampler_L, mats, col)
    info_R = build_knee_assembly("R", sampler_R, mats, col)

    # Remove temporary read-only base body & pants objects before saving isolated PART_KNEEPADS_STRAPS!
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

    for o in list(col.all_objects):
        if o.type == "MESH":
            sanitize_mesh(o, merge_dist=1e-6, apply_scale=True, remove_unused_materials=True, purge_orphans=False)
            link_to_collection(o, col)

    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass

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
            "pass": (m.users > 0 and r_def >= MIN_ROUGHNESS and cr_def >= MIN_COAT_ROUGHNESS and sheen == 0.0),
        })

    stray_objs = [o.name for o in bpy.data.objects if o not in set(col.all_objects)]
    qa = {
        "part": "07_kneepads_straps",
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
        "part": "07_kneepads_straps",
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
            "kneepad_olive": bp["materials"]["kneepad_olive"]["srgb_hex"],
            "pants_olive_charcoal": bp["materials"]["pants_olive_charcoal"]["srgb_hex"],
        },
    }

    (PART_DIR / "_self_qa_metrics.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    (PART_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[clara_kneepads] Saved {blend_out}")
    print(f"[clara_kneepads] QA all_passed={qa['all_passed']} objs={qa['object_count']} verts={qa['total_verts']} polys={qa['total_polys']} nm={qa['non_manifold_total']} ngons>4={qa['ngons_gt4_total']} ngons>12={qa['ngons_gt12_total']}")
    print(f"[clara_kneepads] Bounds: min={bmin} max={bmax}")
    print(f"[clara_kneepads] Base clearances L={info_L['clearances_vs_base_body']}")
    print(f"[clara_kneepads] Base clearances R={info_R['clearances_vs_base_body']}")
    print(f"[clara_kneepads] Pants clearances L={info_L['clearances_vs_pants']}")
    print(f"[clara_kneepads] Pants clearances R={info_R['clearances_vs_pants']}")
    if not qa["all_passed"]:
        print(json.dumps(qa, indent=2))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
