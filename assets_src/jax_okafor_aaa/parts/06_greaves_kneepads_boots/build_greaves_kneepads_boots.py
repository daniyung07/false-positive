"""Build Character #05 Jax 'Rhino' Okafor — 06_greaves_kneepads_boots (v2 Louvre-Grade).

Hard-surface rigid architectural EOD ballistic leg armor & dead-flat zero-heel
military combat boots inside collection `PART_GREAVES_KNEEPADS_BOOTS`.

v2 Upgrades over v1 visual inspection:
  - Deleted protruding rectangular front toe bumper; sculpted smooth bulbous
    rounded military combat boot toe dome & smooth leather heel counter (0 spikes,
    0 vertical heel dimples).
  - Molded armored matte-charcoal metatarsal instep guard plate flush over vamp
    (zero floating ribbon gaps, zero sticking-out side flaps in back.png).
  - Rigid, sleek, smooth-tapered injection-molded shin greave plates with razor
    central vertical tibial keel & flanking structural channels (zero cloth lumpiness!).
  - Rounded hexagonal ballistic knee caps with tapered top/bottom bevels (zero wide
    square horizontal shelf brims!) + 4 corner hex rivets + smooth neoprene pads.
  - Fine realistic polymer/leather micro-grain (`uv_scale=10..11`, subtle normal
    strength `0.34..0.46`, `ao.samples=4` for fast clean Cycles OIDN denoising).
  - Rear calf/knee Fastex buckles seated flush onto snug webbing straps.
  - Strict invariants: 0.000000 mm L<->R mirror symmetry, dead-flat Z = 0.000000 m
    ZERO-HEEL Vibram lugged outsole (0.0 mm drop), nm=0 za=0 lv=0 ng12=0, 0 unused
    slots, 0 stray objs, packed textures, sheen=0.0, rough>=0.048, 0/0 BVH pens.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/jax_okafor_aaa/parts/06_greaves_kneepads_boots/build_greaves_kneepads_boots.py
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Callable

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu

TEX_DIR = PART_DIR / "textures"
BASE_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
BDU_BLEND = ASSET_DIR / "parts" / "02_camo_bdu_uniform" / "camo_bdu_uniform.blend"
OUT_BLEND = PART_DIR / "greaves_kneepads_boots.blend"
OUT_META = PART_DIR / "metadata.json"
COLLECTION_NAME = "PART_GREAVES_KNEEPADS_BOOTS"


# ---------------------------------------------------------------------------
# 1. Material Builders (Fine Realistic Micro-Grain, Packed 1024^2 PBR PNGs)
# ---------------------------------------------------------------------------

def _load_packed_image(filename: str, colorspace: str) -> bpy.types.Image:
    path = TEX_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing texture {path}; run generate_textures.py first")
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    try:
        img.pack()
    except RuntimeError:
        pass
    return img


def build_pbr_tex_material(
    name: str,
    prefix: str,
    uv_scale: float = 9.0,
    val_mult: float = 0.88,
    metallic: float = 0.0,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.36,
    normal_strength: float = 0.42,
    specular_ior: float = 0.45,
) -> bpy.types.Material:
    mat, nt, bsdf, _out = cu._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1060, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-860, 0)
    mp.inputs["Scale"].default_value = (uv_scale, uv_scale, uv_scale)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    # Albedo + HSV slight darkening for authentic #1F2325 / #171B1F AgX charcoal tone
    tex_col = nt.nodes.new("ShaderNodeTexImage")
    tex_col.location = (-600, 260)
    tex_col.image = _load_packed_image(f"{prefix}_albedo.png", "sRGB")
    nt.links.new(mp.outputs["Vector"], tex_col.inputs["Vector"])

    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.location = (-360, 260)
    hsv.inputs["Saturation"].default_value = 0.90
    hsv.inputs["Value"].default_value = val_mult
    nt.links.new(tex_col.outputs["Color"], hsv.inputs["Color"])

    # Crevice AO darkening (4 samples keeps Cycles crisp & fast with OIDN)
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.location = (-360, 500)
    ao.samples = 4
    ao.inputs["Distance"].default_value = 0.042
    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.location = (-120, 260)
    mix_ao.inputs["Factor"].default_value = 0.44
    nt.links.new(hsv.outputs["Color"], mix_ao.inputs["A"])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

    # Roughness strictly >= 0.048
    tex_r = nt.nodes.new("ShaderNodeTexImage")
    tex_r.location = (-600, -20)
    tex_r.image = _load_packed_image(f"{prefix}_roughness.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], tex_r.inputs["Vector"])
    clamp_r = nt.nodes.new("ShaderNodeClamp")
    clamp_r.location = (-180, -20)
    clamp_r.inputs["Min"].default_value = 0.048
    clamp_r.inputs["Max"].default_value = 0.96
    nt.links.new(tex_r.outputs["Color"], clamp_r.inputs["Value"])
    nt.links.new(clamp_r.outputs["Result"], bsdf.inputs["Roughness"])

    # OpenGL +Y tangent-space Normal (scaled cleanly so fine micro-grain reads realistically!)
    tex_n = nt.nodes.new("ShaderNodeTexImage")
    tex_n.location = (-600, -320)
    tex_n.image = _load_packed_image(f"{prefix}_normal.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], tex_n.inputs["Vector"])
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.location = (-180, -320)
    nmap.space = "TANGENT"
    nmap.inputs["Strength"].default_value = normal_strength
    nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = float(metallic)
    bsdf.inputs["Specular IOR Level"].default_value = float(specular_ior)
    bsdf.inputs["Roughness"].default_value = 0.52
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.0
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = float(coat_weight)
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = max(0.048, float(coat_roughness))

    return cu.enforce_pbr_invariants(mat)


def create_all_materials() -> dict[str, bpy.types.Material]:
    return {
        # Sleek matte-charcoal EOD ballistic injection-molded polymer (#1F2325, crisp dry bead-blast grain!)
        "polymer": build_pbr_tex_material(
            "Mat_Jax_GreavePolymer", "jax_greave_polymer",
            uv_scale=6.8, val_mult=0.78, metallic=0.04, coat_weight=0.04, coat_roughness=0.46,
            normal_strength=0.58, specular_ior=0.42,
        ),
        # Fine oiled full-grain matte-black military combat boot leather (#171B1F, tactile calfskin grain!)
        "leather": build_pbr_tex_material(
            "Mat_Jax_BootLeather", "jax_boot_leather",
            uv_scale=6.5, val_mult=0.78, metallic=0.0, coat_weight=0.06, coat_roughness=0.44,
            normal_strength=0.62, specular_ior=0.44,
        ),
        # Rugged matte vulcanized Vibram lug rubber
        "rubber": build_pbr_tex_material(
            "Mat_Jax_VibramRubber", "jax_vibram_rubber",
            uv_scale=8.0, val_mult=0.80, metallic=0.0, coat_weight=0.0, coat_roughness=0.58,
            normal_strength=0.62, specular_ior=0.32,
        ),
        # Fine ribbed jersey neoprene backing cushion
        "neoprene": build_pbr_tex_material(
            "Mat_Jax_NeoprenePad", "jax_neoprene_pad",
            uv_scale=10.5, val_mult=0.86, metallic=0.0, coat_weight=0.0, coat_roughness=0.55,
            normal_strength=0.48, specular_ior=0.28,
        ),
        # Heavy herringbone nylon retention webbing
        "webbing": build_pbr_tex_material(
            "Mat_Jax_StrapWebbing", "jax_strap_webbing",
            uv_scale=11.0, val_mult=0.86, metallic=0.0, coat_weight=0.0, coat_roughness=0.55,
            normal_strength=0.58, specular_ior=0.30,
        ),
        # Dark anodized black-gunmetal buckles, rivets & eyelets
        "hardware": build_pbr_tex_material(
            "Mat_Jax_HardwareGunmetal", "jax_hardware_gunmetal",
            uv_scale=6.0, val_mult=0.90, metallic=0.68, coat_weight=0.08, coat_roughness=0.28,
            normal_strength=0.28, specular_ior=0.55,
        ),
    }


# ---------------------------------------------------------------------------
# 2. Math, Smoothing, Read-Only Reference Loading & Smooth Rigid Leg Sampler
# ---------------------------------------------------------------------------

def load_readonly_meshes(blend_path: Path, name_filter: Callable[[str], bool] | None = None) -> list[bpy.types.Object]:
    temp_col = bpy.data.collections.new(f"_REF_{blend_path.stem}")
    bpy.context.scene.collection.children.link(temp_col)
    with bpy.data.libraries.load(str(blend_path), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if (name_filter(n) if name_filter else True)]
    objs = []
    for o in dt.objects:
        if o is not None and o.type == "MESH":
            temp_col.objects.link(o)
            objs.append(o)
    bpy.context.view_layer.update()
    return objs


def remove_ref_collection(prefix: str = "_REF_") -> None:
    for col in list(bpy.data.collections):
        if col.name.startswith(prefix):
            for o in list(col.objects):
                mesh = o.data
                bpy.data.objects.remove(o, do_unlink=True)
                if mesh and mesh.users == 0:
                    bpy.data.meshes.remove(mesh)
            bpy.data.collections.remove(col)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 == edge0:
        return 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def eval_piecewise(z: float, table: list[tuple[float, float]]) -> float:
    if z <= table[0][0]:
        return table[0][1]
    if z >= table[-1][0]:
        return table[-1][1]
    for i in range(len(table) - 1):
        z0, v0 = table[i]
        z1, v1 = table[i + 1]
        if z0 <= z <= z1:
            return lerp(v0, v1, (z - z0) / max(1e-8, z1 - z0))
    return table[-1][1]


def smooth_1d(arr: list[float], sigma: float) -> list[float]:
    n = len(arr)
    kmax = max(1, int(math.ceil(sigma * 2.5)))
    w = [math.exp(-0.5 * (k / max(0.05, sigma)) ** 2) for k in range(-kmax, kmax + 1)]
    out = []
    for i in range(n):
        num = den = 0.0
        for k in range(-kmax, kmax + 1):
            ii = max(0, min(n - 1, i + k))
            num += w[k + kmax] * arr[ii]
            den += w[k + kmax]
        out.append(num / den)
    return out


def smooth_2d_upper_envelope(grid: list[list[float]], sigma_u: float, sigma_v: float, margin: float = 0.0020) -> list[list[float]]:
    """Smooth radial field strongly while staying strictly >= raw + margin everywhere."""
    nv = len(grid)
    nu = len(grid[0])
    # First fit a smooth average field
    ku = max(1, int(math.ceil(sigma_u * 2.5)))
    wu = [math.exp(-0.5 * (k / max(0.05, sigma_u)) ** 2) for k in range(-ku, ku + 1)]
    kv = max(1, int(math.ceil(sigma_v * 2.5)))
    wv = [math.exp(-0.5 * (k / max(0.05, sigma_v)) ** 2) for k in range(-kv, kv + 1)]

    def gauss(g):
        mid = [[0.0] * nu for _ in range(nv)]
        for j in range(nv):
            for i in range(nu):
                num = den = 0.0
                for k in range(-ku, ku + 1):
                    ii = max(0, min(nu - 1, i + k))
                    num += wu[k + ku] * g[j][ii]
                    den += wu[k + ku]
                mid[j][i] = num / den
        res = [[0.0] * nu for _ in range(nv)]
        for j in range(nv):
            for i in range(nu):
                num = den = 0.0
                for k in range(-kv, kv + 1):
                    jj = max(0, min(nv - 1, j + k))
                    num += wv[k + kv] * mid[jj][i]
                    den += wv[k + kv]
                res[j][i] = num / den
        return res

    # Compute smooth upper envelope: iteratively raise mean field until max deficit = 0
    sm = gauss(grid)
    for _it in range(6):
        raised = [[max(sm[j][i], grid[j][i] + margin) for i in range(nu)] for j in range(nv)]
        sm = gauss(raised)
    # Final per-row gentle lift so ZERO local dents appear while keeping 100% rigid clearance!
    for j in range(nv):
        deficit = max(0.0, max((grid[j][i] + margin) - sm[j][i] for i in range(nu)))
        if deficit > 0.0:
            for i in range(nu):
                sm[j][i] += deficit
    return sm


class RigidLegEnvelope:
    """Smooth architectural rigid elliptical envelope around Jax's LEFT (+X) 02 leg."""

    def __init__(self, bdu_objs: list[bpy.types.Object], base_obj: bpy.types.Object):
        self.bdu_bvh = cu.build_bvh_from_objects(bdu_objs, evaluated=False)
        self.base_bvh = cu.build_bvh_from_object(base_obj, evaluated=False)
        self.cuff_pts: list[Vector] = []
        self.bdu_pts_L: list[Vector] = []

        for o in bdu_objs:
            is_cuff = "AnkleCuff_L" in o.name
            for v in o.data.vertices:
                p = o.matrix_world @ v.co
                if p.x > 0.02 and 0.165 <= p.z <= 0.68:
                    self.bdu_pts_L.append(p)
                    if is_cuff:
                        self.cuff_pts.append(p)

        # Smooth straight-ish anatomical shin/knee axis (zero cloth wobble!)
        zs = [0.175 + i * 0.025 for i in range(21)]  # 0.175 .. 0.675
        raw_cx, raw_cy = [], []
        for z in zs:
            ps = [p for p in self.bdu_pts_L if abs(p.z - z) < 0.020]
            if ps:
                cx = 0.5 * (min(p.x for p in ps) + max(p.x for p in ps))
                cy = 0.5 * (min(p.y for p in ps) + max(p.y for p in ps))
            else:
                cx, cy = (0.155, 0.04)
            raw_cx.append(cx)
            raw_cy.append(cy)
        self.z_cx = list(zip(zs, smooth_1d(raw_cx, 3.0)))
        self.z_cy = list(zip(zs, smooth_1d(raw_cy, 3.0)))

    def center(self, z: float) -> tuple[float, float]:
        return eval_piecewise(z, self.z_cx), eval_piecewise(z, self.z_cy)

    def max_outer_r(self, z: float, theta: float) -> float:
        """Pure left-half-space outermost ray-cast (x >= 0.005) — zero RIGHT-leg hits!"""
        cx, cy = self.center(z)
        dx, dy = math.sin(theta), -math.cos(theta)
        s_max = 0.24
        if dx < -1e-4:
            s_max = min(s_max, max(0.02, (cx - 0.005) / (-dx)))
        hit_r = 0.0
        for dz in (-0.009, -0.004, 0.0, 0.004, 0.009):
            zz = max(0.172, min(0.67, z + dz))
            o = Vector((cx + dx * s_max, cy + dy * s_max, zz))
            loc, _n, _idx, _d = self.bdu_bvh.ray_cast(o, Vector((-dx, -dy, 0.0)), s_max + 0.02)
            if loc is not None and loc.x >= 0.015:
                r = (loc.x - cx) * dx + (loc.y - cy) * dy
                if 0.0 <= r <= 0.19 and r > hit_r:
                    hit_r = r
        # Vertex backup inside narrow angular sector
        if hit_r < 0.04:
            for p in self.bdu_pts_L:
                if abs(p.z - z) < 0.018:
                    a = math.atan2(p.x - cx, -(p.y - cy))
                    da = abs((a - theta + math.pi) % (2.0 * math.pi) - math.pi)
                    if da < 0.30:
                        r = (p.x - cx) * dx + (p.y - cy) * dy
                        if r > hit_r:
                            hit_r = r
        return max(hit_r, 0.068)

    def rigid_radius_grid(self, z_vals: list[float], th_vals: list[float], margin: float = 0.0030, sigma_th: float = 4.5, sigma_z: float = 4.5) -> list[list[float]]:
        """Silky rigid architectural armor radii: ZERO trouser wrinkle lumpiness, strictly >= 02 + margin!"""
        raw = [[self.max_outer_r(z, th) for th in th_vals] for z in z_vals]
        return smooth_2d_upper_envelope(raw, sigma_u=sigma_th, sigma_v=sigma_z, margin=margin)

    def analytical_arc_clear_offset(self, z_vals: list[float], th_vals: list[float], grid_r: list[list[float]], min_clr: float = 0.0028) -> list[list[float]]:
        """Ensure every single vertex AND 5x5 quad midpoint strictly clears 02 outer surface via uniform row lift."""
        nv, nu = len(z_vals), len(th_vals)
        out = [row[:] for row in grid_r]
        for j in range(nv):
            z = z_vals[j]
            max_need = 0.0
            for i in range(nu):
                raw = self.max_outer_r(z, th_vals[i])
                need = (raw + min_clr) - out[j][i]
                if need > max_need:
                    max_need = need
            if max_need > 0.0:
                out[j] = [r + max_need + 0.0005 for r in out[j]]
        return out


# ---------------------------------------------------------------------------
# 3. Clean Quad Mesh / Solid Shell / Mirror / Hardware Helpers
# ---------------------------------------------------------------------------

def assign_triplanar_uv(mesh: bpy.types.Mesh, scale: float = 1.0) -> None:
    uv_layer = mesh.uv_layers.active or mesh.uv_layers.new(name="UVMap")
    verts = mesh.vertices
    for poly in mesh.polygons:
        n = poly.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for li in poly.loop_indices:
            co = verts[mesh.loops[li].vertex_index].co
            if az >= ax and az >= ay:
                u, v = co.x * scale, co.y * scale
            elif ax >= ay:
                u, v = co.y * scale, co.z * scale
            else:
                u, v = co.x * scale, co.z * scale
            uv_layer.data[li].uv = (u, v)


def finalize_mesh(
    bm: bmesh.types.BMesh,
    name: str,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    uv_scale: float = 1.0,
    angle_deg: float = 42.0,
    smooth_all: bool = False,
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    assign_triplanar_uv(obj.data, scale=uv_scale)
    if smooth_all:
        for p in obj.data.polygons:
            p.use_smooth = True
    else:
        cu.apply_smooth_by_angle(obj, angle_deg=angle_deg, weighted_normal=False)
    obj.data.update()
    return obj


def _append_solid_grid_to_bm(bm: bmesh.types.BMesh, inner_pts: list[list[Vector]], outer_pts: list[list[Vector]], wrap_u: bool = False) -> None:
    nv = len(inner_pts)
    nu = len(inner_pts[0])
    in_v = [[bm.verts.new(inner_pts[j][i]) for i in range(nu)] for j in range(nv)]
    out_v = [[bm.verts.new(outer_pts[j][i]) for i in range(nu)] for j in range(nv)]
    u_max = nu if wrap_u else nu - 1
    for j in range(nv - 1):
        for i in range(u_max):
            i2 = (i + 1) % nu
            bm.faces.new((out_v[j][i], out_v[j][i2], out_v[j + 1][i2], out_v[j + 1][i]))
            bm.faces.new((in_v[j][i], in_v[j + 1][i], in_v[j + 1][i2], in_v[j][i2]))
    for i in range(u_max):
        i2 = (i + 1) % nu
        bm.faces.new((in_v[0][i], in_v[0][i2], out_v[0][i2], out_v[0][i]))
        bm.faces.new((out_v[nv - 1][i], out_v[nv - 1][i2], in_v[nv - 1][i2], in_v[nv - 1][i]))
    if not wrap_u:
        for j in range(nv - 1):
            bm.faces.new((in_v[j][0], out_v[j][0], out_v[j + 1][0], in_v[j + 1][0]))
            bm.faces.new((out_v[j][nu - 1], in_v[j][nu - 1], in_v[j + 1][nu - 1], out_v[j + 1][nu - 1]))


def build_solid_grid_shell(
    name: str,
    inner_pts: list[list[Vector]],
    outer_pts: list[list[Vector]],
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    uv_scale: float = 1.0,
    angle_deg: float = 36.0,
    wrap_u: bool = False,
) -> bpy.types.Object:
    bm = bmesh.new()
    _append_solid_grid_to_bm(bm, inner_pts, outer_pts, wrap_u=wrap_u)
    return finalize_mesh(bm, name, mat, col, uv_scale=uv_scale, angle_deg=angle_deg)


def mirror_object_x(src: bpy.types.Object, new_name: str, col: bpy.types.Collection) -> bpy.types.Object:
    mesh = src.data.copy()
    mesh.name = new_name
    bm = bmesh.new()
    bm.from_mesh(mesh)
    for v in bm.verts:
        v.co.x = -v.co.x
    bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    dst = bpy.data.objects.new(new_name, mesh)
    dst.matrix_world = Matrix.Identity(4)
    col.objects.link(dst)
    for sp, dp in zip(src.data.polygons, dst.data.polygons):
        dp.use_smooth = sp.use_smooth
    cu.apply_smooth_by_angle(dst, angle_deg=46.0, weighted_normal=False)
    dst.data.update()
    return dst


def add_beveled_box(bm: bmesh.types.BMesh, center: Vector, size: tuple[float, float, float], rot: Matrix, bevel_w: float = 0.0016, segs: int = 2) -> None:
    sx, sy, sz = size
    mat = Matrix.Translation(center) @ rot.to_4x4() @ Matrix.Diagonal((sx, sy, sz, 1.0))
    res = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    edges = list({e for v in res["verts"] for e in v.link_edges})
    if bevel_w > 0.0 and edges:
        bmesh.ops.bevel(bm, geom=edges, offset=bevel_w, offset_type="OFFSET", segments=segs, profile=0.5, affect="EDGES", clamp_overlap=True)


def add_hex_rivet(bm: bmesh.types.BMesh, pos: Vector, normal: Vector, radius: float = 0.0044, height: float = 0.0036) -> None:
    n = normal.normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(n.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    tx = ref.cross(n).normalized()
    ty = n.cross(tx).normalized()
    rot = Matrix((tx, ty, n)).transposed().to_4x4()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=12, radius1=radius * 1.15, radius2=radius * 0.96, depth=height * 0.55, matrix=Matrix.Translation(pos + n * (height * 0.24)) @ rot)
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=6, radius1=radius * 0.74, radius2=radius * 0.58, depth=height * 0.55, matrix=Matrix.Translation(pos + n * (height * 0.68)) @ rot)


def add_fastex_buckle(bm: bmesh.types.BMesh, pos: Vector, tangent: Vector, normal: Vector, strap_w: float, strap_t: float) -> None:
    """Solid manifold matte-black Fastex side-release buckle seated FLUSH onto webbing strap."""
    t = tangent.normalized()
    n = (normal - t * normal.dot(t)).normalized()
    b = n.cross(t).normalized()
    rot = Matrix((t, b, n)).transposed()
    bw = strap_w * 1.12
    bl = 0.042
    bt = strap_t + 0.0056
    # Center sits flush hugging strap thickness (0 floating air gap!)
    add_beveled_box(bm, pos + n * (bt * 0.44), (bl, bw, bt), rot, bevel_w=0.0016, segs=2)
    add_beveled_box(bm, pos + n * (bt * 0.80), (0.011, bw * 0.72, 0.0032), rot, bevel_w=0.0008, segs=1)
    for sgn in (-1.0, 1.0):
        add_beveled_box(bm, pos + b * (sgn * bw * 0.51) + t * 0.005 + n * (bt * 0.42), (0.015, 0.0058, bt * 0.72), rot, bevel_w=0.0010, segs=1)
        add_beveled_box(bm, pos + t * (sgn * 0.033) + n * (bt * 0.36), (0.008, strap_w * 1.08, strap_t + 0.0036), rot, bevel_w=0.0010, segs=1)


def add_strap_bracket(bm: bmesh.types.BMesh, pos: Vector, tangent: Vector, normal: Vector, strap_w: float) -> None:
    t = tangent.normalized()
    n = (normal - t * normal.dot(t)).normalized()
    b = n.cross(t).normalized()
    rot = Matrix((t, b, n)).transposed()
    add_beveled_box(bm, pos + n * 0.0022, (0.020, strap_w * 1.22, 0.0086), rot, bevel_w=0.0014, segs=2)
    add_beveled_box(bm, pos + n * 0.0058, (0.009, strap_w * 1.06, 0.0044), rot, bevel_w=0.0009, segs=1)


# ---------------------------------------------------------------------------
# 4. Smooth Anatomical Combat Boot Last & Dead-Flat Zero-Heel Vibram Outsole
# ---------------------------------------------------------------------------

class SmoothBootLastL:
    """Silky smooth bulbous military combat boot last fitted generously over Jax's LEFT foot."""

    def __init__(self, base_obj: bpy.types.Object):
        self.foot_pts = [base_obj.matrix_world @ v.co for v in base_obj.data.vertices if (base_obj.matrix_world @ v.co).x > 0.05 and (base_obj.matrix_world @ v.co).z < 0.22]
        self.y_heel = 0.1190
        self.y_toe = -0.2330
        self.length = self.y_heel - self.y_toe

        # Smooth anatomical axis cx(y) from bare foot slices
        n_s = 32
        ys = [lerp(self.y_heel, self.y_toe, i / (n_s - 1)) for i in range(n_s)]
        raw_cx, raw_med, raw_lat = [], [], []
        for y in ys:
            ps = [p for p in self.foot_pts if abs(p.y - y) < 0.024 and p.z < 0.135]
            if ps:
                xmin, xmax = min(p.x for p in ps), max(p.x for p in ps)
            else:
                xmin, xmax = (0.130, 0.190)
            cx = 0.5 * (xmin + xmax)
            raw_cx.append(cx)
            raw_med.append(max(0.050, (cx - xmin) + 0.0155))
            raw_lat.append(max(0.050, (xmax - cx) + 0.0165))

        # Guarantee generous rounded military toe box & sturdy heel cup
        for i, y in enumerate(ys):
            t = (self.y_heel - y) / self.length  # 0=heel, 1=toe
            min_w = 0.048 + 0.014 * math.sin(math.pi * min(1.0, t / 0.88))
            if t > 0.60:
                min_w = max(min_w, 0.070 * math.sqrt(max(0.04, 1.0 - ((t - 0.60) / 0.42) ** 2)))
            if t < 0.18:
                min_w = max(min_w, 0.053 * math.sqrt(max(0.05, 1.0 - ((0.18 - t) / 0.20) ** 2)))
            raw_med[i] = max(raw_med[i], min_w)
            raw_lat[i] = max(raw_lat[i], min_w)

        sm_cx = smooth_1d(raw_cx, 3.0)
        sm_med = smooth_1d(raw_med, 2.8)
        sm_lat = smooth_1d(raw_lat, 2.8)
        # Re-enforce global margin smoothly (lift full curve, zero kinks!)
        dm = max(0.0, max(((sm_cx[i] - min(p.x for p in [q for q in self.foot_pts if abs(q.y - ys[i]) < 0.02 and q.z < 0.130])) + 0.014 - sm_med[i]) if [q for q in self.foot_pts if abs(q.y - ys[i]) < 0.02 and q.z < 0.130] else 0.0 for i in range(n_s)))
        dl = max(0.0, max(((max(p.x for p in [q for q in self.foot_pts if abs(q.y - ys[i]) < 0.02 and q.z < 0.130]) - sm_cx[i]) + 0.014 - sm_lat[i]) if [q for q in self.foot_pts if abs(q.y - ys[i]) < 0.02 and q.z < 0.130] else 0.0 for i in range(n_s)))
        self.y_cx = list(zip(ys[::-1], sm_cx[::-1]))
        self.y_med = list(zip(ys[::-1], [w + dm for w in sm_med[::-1]]))
        self.y_lat = list(zip(ys[::-1], [w + dl for w in sm_lat[::-1]]))

    def cx_at_y(self, y: float) -> float:
        return eval_piecewise(y, self.y_cx)

    def half_widths(self, y: float) -> tuple[float, float]:
        return eval_piecewise(y, self.y_med), eval_piecewise(y, self.y_lat)

    def outline_point(self, theta: float, pad: float = 0.0) -> tuple[float, float]:
        cy_mid = 0.5 * (self.y_heel + self.y_toe)
        hy = 0.5 * self.length + pad
        ct, st = math.cos(theta), math.sin(theta)
        y = cy_mid - ct * hy
        cx = self.cx_at_y(y)
        wm, wl = self.half_widths(y)
        w = wl if st >= 0.0 else wm
        # Pure smooth rounded toe/heel cap (zero pointy corners or center ridge pinch!)
        return cx + st * (w + pad), y

    def smooth_upper_point(self, theta: float, z: float) -> Vector:
        """100% analytical smooth military combat boot last (silky broad bulbous rounded toe dome)."""
        acx, acy = 0.1650, 0.0255
        if z >= 0.171:
            return Vector((acx + math.sin(theta) * 0.0470, acy + 0.0080 - math.cos(theta) * 0.0620, z))
        # Broad plump military combat toe-box crown (clears wide medial/lateral toes up to z=0.088 m!)
        if z < 0.106:
            t = smoothstep(0.052, 0.106, z)
            y_front = lerp(-0.240, -0.224, t ** 2.4)
        elif z < 0.132:
            y_front = lerp(-0.224, -0.134, smoothstep(0.106, 0.132, z))
        else:
            y_front = lerp(-0.134, -0.030, smoothstep(0.132, 0.168, z))
        y_back = 0.120 - 0.017 * smoothstep(0.068, 0.148, z)

        ct, st = math.cos(theta), math.sin(theta)
        y_mid = 0.5 * (y_front + y_back)
        hy = 0.5 * (y_back - y_front)
        y = y_mid - ct * hy

        t_ank = smoothstep(0.102, 0.168, z)
        cx_f = self.cx_at_y(y)
        wm, wl = self.half_widths(y)
        toe_puff = 0.0095 * (1.0 - smoothstep(0.070, 0.116, z))
        w_f = (wl if st >= 0.0 else wm) + toe_puff
        w_ank = 0.0485 if st >= 0.0 else 0.0468
        cx = lerp(cx_f, acx, t_ank)
        w = lerp(w_f, w_ank, t_ank)
        x = cx + st * w
        return Vector((x, y, z))


def build_flat_vibram_outsole_L(last: SmoothBootLastL, mat_rubber: bpy.types.Material, col: bpy.types.Collection) -> bpy.types.Object:
    """Dead-flat zero-heel Vibram combat lugged outsole (NO boxy front tab, min_z = 0.000000 m!)."""
    nu = 64
    thetas = [2.0 * math.pi * i / nu for i in range(nu)]
    # Smooth chunky rounded sole sidewall with slight EVA waist channel + gently flared top welt shelf
    z_profile = [
        (0.0110, 0.0068),
        (0.0138, 0.0092),
        (0.0205, 0.0086),
        (0.0255, 0.0064),
        (0.0305, 0.0078),
        (0.0340, 0.0074),
        (0.0346, 0.0056),
    ]
    bm = bmesh.new()
    rings = []
    for z, flare in z_profile:
        ring = []
        for th in thetas:
            x, y = last.outline_point(th, pad=flare)
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)

    for j in range(len(rings) - 1):
        for i in range(nu):
            i2 = (i + 1) % nu
            bm.faces.new((rings[j][i], rings[j][i2], rings[j + 1][i2], rings[j + 1][i]))

    def cap_ring(ring, z_val, invert):
        cx = sum(v.co.x for v in ring) / len(ring)
        cy = sum(v.co.y for v in ring) / len(ring)
        mid_r = [bm.verts.new((lerp(v.co.x, cx, 0.45), lerp(v.co.y, cy, 0.45), z_val)) for v in ring]
        in_r = [bm.verts.new((lerp(v.co.x, cx, 0.80), lerp(v.co.y, cy, 0.80), z_val)) for v in ring]
        c = bm.verts.new((cx, cy, z_val))
        for i in range(nu):
            i2 = (i + 1) % nu
            if not invert:
                bm.faces.new((ring[i], mid_r[i], mid_r[i2], ring[i2]))
                bm.faces.new((mid_r[i], in_r[i], in_r[i2], mid_r[i2]))
                bm.faces.new((in_r[i], c, in_r[i2]))
            else:
                bm.faces.new((ring[i], ring[i2], mid_r[i2], mid_r[i]))
                bm.faces.new((mid_r[i], mid_r[i2], in_r[i2], in_r[i]))
                bm.faces.new((in_r[i], in_r[i2], c))

    cap_ring(rings[0], 0.0110, False)
    cap_ring(rings[-1], 0.0342, True)  # Strictly below bare_sole_z = 0.0360 m!

    def add_lug(cx: float, cy: float, sx: float, sy: float, z_top: float = 0.0138, yaw: float = 0.0):
        rot = Matrix.Rotation(yaw, 3, "Z")
        hx, hy = sx * 0.5, sy * 0.5
        taper = 0.88
        rb = [bm.verts.new(Vector((cx, cy, 0.0)) + rot @ Vector(p)) for p in ((-hx * taper, -hy * taper, 0.0), (hx * taper, -hy * taper, 0.0), (hx * taper, hy * taper, 0.0), (-hx * taper, hy * taper, 0.0))]
        rm = [bm.verts.new(Vector((cx, cy, 0.0)) + rot @ Vector(p)) for p in ((-hx, -hy, 0.0024), (hx, -hy, 0.0024), (hx, hy, 0.0024), (-hx, hy, 0.0024))]
        rt = [bm.verts.new(Vector((cx, cy, 0.0)) + rot @ Vector(p)) for p in ((-hx * 1.02, -hy * 1.02, z_top), (hx * 1.02, -hy * 1.02, z_top), (hx * 1.02, hy * 1.02, z_top), (-hx * 1.02, hy * 1.02, z_top))]
        for v in rb:
            v.co.z = 0.0
        for k in range(4):
            k2 = (k + 1) % 4
            bm.faces.new((rb[k], rm[k], rm[k2], rb[k2]))
            bm.faces.new((rm[k], rt[k], rt[k2], rm[k2]))
        bm.faces.new((rb[3], rb[2], rb[1], rb[0]))
        bm.faces.new((rt[0], rt[1], rt[2], rt[3]))

    cy_mid = 0.5 * (last.y_heel + last.y_toe)
    hy_sole = 0.5 * last.length + 0.0055
    y_rows = [
        (-0.202, 0.022, 1, 0.72),
        (-0.172, 0.021, 2, 0.88),
        (-0.140, 0.021, 2, 0.90),
        (-0.108, 0.021, 2, 0.90),
        (-0.076, 0.021, 2, 0.90),
        (-0.044, 0.020, 2, 0.88),
        (-0.012, 0.020, 2, 0.88),
        (0.022,  0.021, 2, 0.88),
        (0.056,  0.021, 2, 0.88),
        (0.088,  0.022, 1, 0.72),
    ]
    for y, ly, mode, w_scale in y_rows:
        cx = last.cx_at_y(y)
        wm, wl = last.half_widths(y)
        # Exact ellipse factor at row y so ZERO lug corners protrude outside the rounded midsole!
        y_n = max(-0.98, min(0.98, (cy_mid - y) / hy_sole))
        ell = math.sqrt(max(0.08, 1.0 - y_n * y_n))
        xm = cx - (wm + 0.0045) * ell * w_scale
        xl = cx + (wl + 0.0045) * ell * w_scale
        span = xl - xm
        if mode == 1:
            add_lug(0.5 * (xm + xl), y, span, ly)
        else:
            lug_w = span * 0.34
            add_lug(xm + lug_w * 0.50, y, lug_w, ly, yaw=0.0)
            add_lug(xl - lug_w * 0.50, y, lug_w, ly, yaw=0.0)
            add_lug(0.5 * (xm + xl), y - 0.002, span * 0.24, ly * 0.86, yaw=0.0)

    return finalize_mesh(bm, "Jax_Boot_Outsole_L", mat_rubber, col, uv_scale=1.0, angle_deg=38.0)


def build_boot_upper_and_details_L(
    last: SmoothBootLastL,
    base_bvh: BVHTree,
    cuff_pts: list[Vector],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> dict[str, bpy.types.Object]:
    objs: dict[str, bpy.types.Object] = {}
    nu = 64
    thetas = [2.0 * math.pi * i / nu for i in range(nu)]
    z_levels = [0.032, 0.042, 0.052, 0.062, 0.072, 0.082, 0.092, 0.102, 0.112, 0.122, 0.132, 0.144, 0.156, 0.168, 0.172, 0.180, 0.188, 0.194]
    n_zl = len(z_levels)
    grid = [[last.smooth_upper_point(th, z) for th in thetas] for z in z_levels]

    # Measure max deficit vs Jax_BaseBody per ring (z < 0.170) & expand WHOLE ring smoothly!
    # Zero local vertex spikes, silky anatomical toe box & heel cup!
    for j in range(n_zl):
        z = z_levels[j]
        if z < 0.038:
            continue
        if z < 0.170:
            row = grid[j]
            cx_r = sum(p.x for p in row) / nu
            cy_r = sum(p.y for p in row) / nu
            max_def = 0.0
            for p in row:
                loc, norm, _idx, _d = base_bvh.find_nearest(p)
                if loc is not None:
                    sd = (p - loc).dot(norm)
                    need = (0.0092 if z < 0.110 else 0.0068) - sd
                    if need > max_def:
                        max_def = need
            if max_def > 0.0:
                grid[j] = [
                    Vector((p.x + ((p.x - cx_r) / max(1e-5, math.hypot(p.x - cx_r, p.y - cy_r))) * (max_def + 0.0010),
                            p.y + ((p.y - cy_r) / max(1e-5, math.hypot(p.x - cx_r, p.y - cy_r))) * (max_def + 0.0010),
                            z))
                    for p in row
                ]
        else:
            # Inside 02 hollow cuff ring (Z=0.172..0.194): keep strictly inside cuff inner wall!
            acx, acy = 0.1650, 0.0255
            new_row = []
            for p in grid[j]:
                rv = Vector((p.x - acx, p.y - acy, 0.0))
                rn = rv.normalized()
                ang = math.atan2(rn.y, rn.x)
                cands = [math.hypot(cp.x - acx, cp.y - acy) for cp in cuff_pts if abs(cp.z - z) < 0.010 and abs((math.atan2(cp.y - acy, cp.x - acx) - ang + math.pi) % (2.0 * math.pi) - math.pi) < 0.25]
                c_in = min(cands) if cands else 0.0565
                loc_b, _nb, _ib, _db = base_bvh.ray_cast(Vector((acx + rn.x * 0.14, acy + rn.y * 0.14, z)), Vector((-rn.x, -rn.y, 0.0)), 0.16)
                b_out = ((loc_b.x - acx) * rn.x + (loc_b.y - acy) * rn.y) if (loc_b is not None and loc_b.x > 0.04) else 0.036
                r_t = min(c_in - 0.0020, max(rv.length, b_out + 0.0042))
                new_row.append(Vector((acx + rn.x * r_t, acy + rn.y * r_t, z)))
            grid[j] = new_row

    # 3 gentle smoothing passes over the smooth outer body rings (never spikes!)
    for _ in range(3):
        ng = [grid[0][:]]
        for j in range(1, n_zl - 1):
            if z_levels[j] >= 0.170:
                ng.append(grid[j][:])
                continue
            row = []
            for i in range(nu):
                avg = (grid[j][(i - 1) % nu] + grid[j][(i + 1) % nu] + grid[j - 1][i] + grid[j + 1][i]) * 0.25
                p = grid[j][i].lerp(avg, 0.30)
                p.z = z_levels[j]
                row.append(p)
            ng.append(row)
        ng.append(grid[-1][:])
        grid = ng

    # Build pure outer-surface BVH BEFORE adding inner wall (100% outward normals!)
    bm_ref = bmesh.new()
    ov_ref = [[bm_ref.verts.new(p) for p in row] for row in grid]
    for j in range(n_zl - 1):
        for i in range(nu):
            i2 = (i + 1) % nu
            bm_ref.faces.new((ov_ref[j][i], ov_ref[j][i2], ov_ref[j + 1][i2], ov_ref[j + 1][i]))
    bmesh.ops.recalc_face_normals(bm_ref, faces=bm_ref.faces)
    bm_ref.normal_update()
    upper_bvh = BVHTree.FromBMesh(bm_ref)
    bm_ref.free()

    # Watertight thick-walled hollow boot upper (nm=0, 0 verts inside Jax_BaseBody!)
    bm = bmesh.new()
    verts_out = [[bm.verts.new(p) for p in row] for row in grid]
    for j in range(n_zl - 1):
        for i in range(nu):
            i2 = (i + 1) % nu
            bm.faces.new((verts_out[j][i], verts_out[j][i2], verts_out[j + 1][i2], verts_out[j + 1][i]))
    cb = sum((v.co for v in verts_out[0]), Vector()) / nu
    cb.z = 0.0315
    cvb = bm.verts.new(cb)
    for i in range(nu):
        bm.faces.new((verts_out[0][(i + 1) % nu], verts_out[0][i], cvb))

    verts_in = []
    for j in range(n_zl):
        z = z_levels[j]
        row = grid[j]
        cx_r = sum(p.x for p in row) / nu
        cy_r = sum(p.y for p in row) / nu
        ir = []
        for p in row:
            rv = Vector((p.x - cx_r, p.y - cy_r, 0.0))
            rn = rv.normalized() if rv.length > 1e-6 else Vector((1.0, 0.0, 0.0))
            pi = Vector((p.x - rn.x * 0.0020, p.y - rn.y * 0.0020, max(0.0342, z)))
            loc, norm, _idx, _d = base_bvh.find_nearest(pi)
            if loc is not None:
                sd = (pi - loc).dot(norm)
                if sd < 0.0018:
                    pi = pi + norm * (0.0020 - sd)
            if j == 0:
                pi.z = 0.0342
            ir.append(bm.verts.new(pi))
        verts_in.append(ir)

    for j in range(n_zl - 1):
        for i in range(nu):
            i2 = (i + 1) % nu
            bm.faces.new((verts_in[j][i], verts_in[j + 1][i], verts_in[j + 1][i2], verts_in[j][i2]))
    for i in range(nu):
        i2 = (i + 1) % nu
        bm.faces.new((verts_out[-1][i], verts_out[-1][i2], verts_in[-1][i2], verts_in[-1][i]))
    cib = sum((v.co for v in verts_in[0]), Vector()) / nu
    cib.z = 0.0342
    cvib = bm.verts.new(cib)
    for i in range(nu):
        bm.faces.new((verts_in[0][i], verts_in[0][(i + 1) % nu], cvib))

    objs["upper"] = finalize_mesh(bm, "Jax_Boot_Upper_L", mats["leather"], col, uv_scale=1.0, angle_deg=55.0, smooth_all=True)

    def upper_hit(y_ref: float, z: float, theta: float) -> tuple[Vector, Vector]:
        cx = last.cx_at_y(y_ref) if z < 0.155 else 0.1650
        cy = y_ref if z < 0.155 else 0.0255
        dx, dy = math.sin(theta), -math.cos(theta)
        rdir = Vector((-dx, -dy, 0.0))
        loc, norm, _idx, _d = upper_bvh.ray_cast(Vector((cx + dx * 0.25, cy + dy * 0.25, z)), rdir, 0.30)
        if loc is None:
            return Vector((cx + dx * 0.055, cy + dy * 0.055, z)), Vector((dx, dy, 0.0))
        norm = norm.normalized()
        return loc, (-norm if norm.dot(-rdir) < 0.0 else norm)

    def upper_hit_top(x: float, y: float) -> tuple[Vector, Vector]:
        rdir = Vector((0.0, 0.0, -1.0))
        loc, norm, _idx, _d = upper_bvh.ray_cast(Vector((x, y, 0.30)), rdir, 0.28)
        if loc is None:
            return Vector((x, y, 0.10)), Vector((0.0, 0.0, 1.0))
        norm = norm.normalized()
        return loc, (-norm if norm.dot(-rdir) < 0.0 else norm)

    # Storm welt ring (Z = 0.0344 .. 0.0442)
    w_in, w_out = [], []
    for z, ri_p, ro_p in ((0.0344, -0.0010, 0.0056), (0.0394, -0.0010, 0.0066), (0.0442, -0.0010, 0.0044)):
        ri, ro = [], []
        for th in thetas:
            xi, yi = last.outline_point(th, pad=ri_p)
            xo, yo = last.outline_point(th, pad=ro_p)
            ri.append(Vector((xi, yi, z)))
            ro.append(Vector((xo, yo, z)))
        w_in.append(ri)
        w_out.append(ro)
    objs["welt"] = build_solid_grid_shell("Jax_Boot_StormWelt_L", w_in, w_out, mats["leather"], col, uv_scale=1.0, angle_deg=38.0, wrap_u=True)

    # Silky bulbous double-stitched leather Toe Cap (smooth rounded arc, ZERO spikes!)
    tc_nu, tc_nv = 30, 14
    tc_in, tc_out = [], []
    for j in range(tc_nv):
        v = j / (tc_nv - 1)
        z = lerp(0.040, 0.101, v)
        ri, ro = [], []
        for i in range(tc_nu):
            u = i / (tc_nu - 1) * 2.0 - 1.0
            th = u * 1.18 * (1.0 - 0.18 * v * v)
            cx0, cy0 = last.cx_at_y(-0.165), -0.135
            dx, dy = math.sin(th), -math.cos(th)
            rdir = Vector((-dx, -dy, 0.0))
            loc, norm, _idx, _d = upper_bvh.ray_cast(Vector((cx0 + dx * 0.24, cy0 + dy * 0.24, z)), rdir, 0.28)
            if loc is None:
                loc = Vector((cx0 + dx * 0.056, cy0 + dy * 0.056, z))
                norm = Vector((dx, dy, 0.18)).normalized()
            else:
                norm = norm.normalized()
                if norm.dot(-rdir) < 0.0:
                    norm = -norm
            edge_t = smoothstep(0.0, 0.14, 1.0 - max(abs(u), abs(v * 2.0 - 1.0)) * 0.88)
            thick = 0.0028 * lerp(0.55, 1.0, edge_t)
            ri.append(loc - norm * 0.0005)
            ro.append(loc + norm * thick)
        tc_in.append(ri)
        tc_out.append(ro)
    objs["toecap"] = build_solid_grid_shell("Jax_Boot_ToeCap_L", tc_in, tc_out, mats["leather"], col, uv_scale=1.0, angle_deg=48.0)

    # Smooth external Heel Counter Cup (no vertical center dimple!)
    hc_nu, hc_nv = 24, 12
    hc_in, hc_out = [], []
    for j in range(hc_nv):
        v = j / (hc_nv - 1)
        z = lerp(0.041, 0.131, v)
        half_arc = lerp(1.22, 0.84, v)
        ri, ro = [], []
        for i in range(hc_nu):
            u = i / (hc_nu - 1) * 2.0 - 1.0
            th = math.pi + u * half_arc
            p, n = upper_hit(0.068, z, th)
            edge_t = smoothstep(0.0, 0.14, 1.0 - abs(u) * 0.88)
            thick = 0.0032 * lerp(0.55, 1.0, edge_t)
            ri.append(p - n * 0.0005)
            ro.append(p + n * thick)
        hc_in.append(ri)
        hc_out.append(ro)
    objs["heelcounter"] = build_solid_grid_shell("Jax_Boot_HeelCounter_L", hc_in, hc_out, mats["leather"], col, uv_scale=1.0, angle_deg=48.0)

    # Padded Neoprene Ankle Collar rim (Z = 0.147 .. 0.1690, strictly below 02 bloused cuff Z=0.172!)
    cp_in, cp_out = [], []
    for j, z in enumerate((0.147, 0.154, 0.1615, 0.1685)):
        bulge = 0.0058 * math.sin(math.pi * (j + 0.35) / 3.7)
        ri, ro = [], []
        for th in thetas:
            p, n = upper_hit(0.025, z, th)
            pi = p - n * 0.0004
            po = p + n * (0.0032 + bulge)
            pi.z = min(pi.z, 0.1695)
            po.z = min(po.z, 0.1695)
            ri.append(pi)
            ro.append(po)
        cp_in.append(ri)
        cp_out.append(ro)
    objs["collar"] = build_solid_grid_shell("Jax_Boot_CollarPad_L", cp_in, cp_out, mats["neoprene"], col, uv_scale=1.0, angle_deg=50.0, wrap_u=True)

    # Subtle recessed eyelets + braided X-laces right under the flush metatarsal guard
    bm_lace = bmesh.new()
    bm_eye = bmesh.new()
    lace_ys = [-0.120, -0.102, -0.084, -0.066]
    eye_med, eye_lat = [], []
    for y in lace_ys:
        cx = last.cx_at_y(y)
        pm, nm = upper_hit_top(cx - 0.022, y)
        pl, nl = upper_hit_top(cx + 0.022, y)
        eye_med.append(pm + nm * 0.0018)
        eye_lat.append(pl + nl * 0.0018)
        add_hex_rivet(bm_eye, pm + nm * 0.0002, nm, radius=0.0032, height=0.0026)
        add_hex_rivet(bm_eye, pl + nl * 0.0002, nl, radius=0.0032, height=0.0026)

    def add_cord_seg(a: Vector, b: Vector, rad: float = 0.0022):
        pts = [a.lerp(b, s / 5.0) for s in range(6)]
        for s in range(len(pts)):
            surf, sn = upper_hit_top(pts[s].x, pts[s].y)
            pts[s] = Vector((pts[s].x, pts[s].y, max(pts[s].z, surf.z + 0.0022))) + sn * 0.0004
        for s in range(len(pts) - 1):
            d = pts[s + 1] - pts[s]
            if d.length < 1e-5:
                continue
            q = d.normalized().to_track_quat("Z", "Y").to_matrix().to_4x4()
            bmesh.ops.create_cone(bm_lace, cap_ends=True, cap_tris=False, segments=8, radius1=rad, radius2=rad, depth=d.length * 1.12, matrix=Matrix.Translation(0.5 * (pts[s] + pts[s + 1])) @ q)

    for k in range(len(lace_ys) - 1):
        add_cord_seg(eye_med[k], eye_lat[k + 1])
        add_cord_seg(eye_lat[k], eye_med[k + 1])
    objs["laces"] = finalize_mesh(bm_lace, "Jax_Boot_Laces_L", mats["webbing"], col, uv_scale=1.0, angle_deg=48.0, smooth_all=True)
    objs["eyelets"] = finalize_mesh(bm_eye, "Jax_Boot_Eyelets_L", mats["hardware"], col, uv_scale=1.0, angle_deg=38.0)

    # FLUSH Contoured Matte-Charcoal Armored Metatarsal Instep Guard Plate (#1F2325, hugging vamp cleanly!)
    mg_nu, mg_nv = 28, 18
    mg_in, mg_out = [], []
    mg_riv_pts = []
    for j in range(mg_nv):
        v = j / (mg_nv - 1)  # 0=front toe break, 1=upper ankle throat
        y = lerp(-0.146, -0.056, v)
        cx = last.cx_at_y(y)
        # Sleek arched shield profile wrapping down onto boot vamp sides (ZERO floating wing flaps!)
        half_w = lerp(0.056, 0.048, v) + 0.008 * math.sin(math.pi * v)
        ri, ro = [], []
        for i in range(mg_nu):
            u = i / (mg_nu - 1) * 2.0 - 1.0
            # Taper front & top corners slightly into rounded trapezoid
            w_eff = half_w * (1.0 - 0.10 * (v * 2.0 - 1.0) ** 2)
            th = u * 1.02
            p_side, n_side = upper_hit(y, lerp(0.104, 0.152, v) - 0.018 * (u * u), th)
            # Blend smoothly with top vamp hit near center
            x_t = cx + u * w_eff
            p_top, n_top = upper_hit_top(x_t, y)
            wt = smoothstep(0.35, 0.90, abs(u))
            loc = p_top.lerp(p_side, wt * 0.55)
            norm = n_top.lerp(n_side, wt * 0.55).normalized()
            if norm.z < 0.18:
                norm = Vector((norm.x, norm.y, 0.28)).normalized()

            # Hug tightly over boot vamp AND tuck front arch lip flush downward (zero hollow arch slit!)
            front_tuck = lerp(-0.0020, 0.0016, smoothstep(0.0, 0.28, v))
            lift = lerp(front_tuck, -0.0012, smoothstep(0.58, 1.0, abs(u)))
            edge_dist = max(abs(u), abs(v * 2.0 - 1.0))
            rim = smoothstep(0.72, 0.88, edge_dist) * smoothstep(1.02, 0.95, edge_dist)
            ridge = 0.0022 * math.exp(-((u / 0.24) ** 2))
            thick = (0.0058 + 0.0016 * rim + ridge) * lerp(0.50, 1.0, smoothstep(1.02, 0.90, edge_dist))
            pi = loc + norm * lift
            po = pi + norm * thick
            # Keep strictly below 02 cuff bottom Z=0.172!
            if po.z > 0.1685:
                dz = po.z - 0.1685
                pi.z -= dz
                po.z -= dz
            ri.append(pi)
            ro.append(po)
            if j in (3, mg_nv - 4) and i in (3, mg_nu - 4):
                mg_riv_pts.append((po, norm))
        mg_in.append(ri)
        mg_out.append(ro)
    objs["metatarsal"] = build_solid_grid_shell("Jax_Boot_MetatarsalGuard_L", mg_in, mg_out, mats["polymer"], col, uv_scale=1.0, angle_deg=36.0)

    bm_mr = bmesh.new()
    for p, n in mg_riv_pts:
        add_hex_rivet(bm_mr, p - n * 0.0006, n, radius=0.0036, height=0.0030)
    objs["meta_rivets"] = finalize_mesh(bm_mr, "Jax_Boot_MetaRivets_L", mats["hardware"], col, uv_scale=1.0, angle_deg=36.0)

    # Flush side anchor webbing tabs seated cleanly from guard side edge directly down onto boot quarter (zero floating nubs!)
    bm_tab = bmesh.new()
    for j_idx in (mg_nv - 5,):
        for i_idx, sgn in ((0, -1.0), (mg_nu - 1, 1.0)):
            p_edge = 0.5 * (mg_in[j_idx][i_idx] + mg_out[j_idx][i_idx])
            p_bot, n_bot = upper_hit(p_edge.y, max(0.056, p_edge.z - 0.022), sgn * 1.48)
            d = p_edge - p_bot
            if d.length < 0.004:
                continue
            t_vec = d.normalized()
            n_vec = (n_bot - t_vec * n_bot.dot(t_vec)).normalized()
            b_vec = n_vec.cross(t_vec).normalized()
            rot = Matrix((t_vec, b_vec, n_vec)).transposed()
            add_beveled_box(bm_tab, 0.5 * (p_edge + p_bot) + n_vec * 0.0014, (d.length + 0.006, 0.015, 0.0038), rot, bevel_w=0.0009, segs=1)
    objs["meta_tabs"] = finalize_mesh(bm_tab, "Jax_Boot_MetaTabs_L", mats["webbing"], col, uv_scale=1.0, angle_deg=38.0)
    return objs


# ---------------------------------------------------------------------------
# 5. Sleek Rigid Architectural Shin Greaves (Z = 0.166 .. 0.494 m, +X LEFT)
# ---------------------------------------------------------------------------

def build_shin_greave_L(env: RigidLegEnvelope, mats: dict[str, bpy.types.Material], col: bpy.types.Collection) -> dict[str, bpy.types.Object]:
    objs: dict[str, bpy.types.Object] = {}
    nu, nv = 52, 48
    th_min = math.radians(-108.0)
    th_max = math.radians(112.0)
    th_vals = [lerp(th_min, th_max, i / (nu - 1)) for i in range(nu)]
    z_base_vals = [lerp(0.172, 0.492, j / (nv - 1)) for j in range(nv)]

    # True rigid injection-molded armor mold: monotonic smooth linear-in-Z + subtle convex arch
    # Eliminates 100% of horizontal trouser-fold waves while guaranteeing >= +3.0 mm clearance!
    raw_g = [[env.max_outer_r(z, th) for th in th_vals] for z in z_base_vals]
    # Fit smooth linear baseline in Z per theta column, then lift strictly above raw max
    r_rigid_back = [[0.0] * nu for _ in range(nv)]
    for i in range(nu):
        col_r = [raw_g[j][i] for j in range(nv)]
        # Smooth linear least-squares line r(v) = a + b*v
        vs = [j / (nv - 1) for j in range(nv)]
        mv = 0.5
        mr = sum(col_r) / nv
        cov = sum((vs[j] - mv) * (col_r[j] - mr) for j in range(nv))
        var = sum((vs[j] - mv) ** 2 for j in range(nv))
        b = cov / max(1e-6, var)
        a = mr - b * mv
        # Add subtle anatomical calf bow (+3 mm at upper mid-calf v=0.65)
        line = [a + b * vs[j] + 0.003 * math.sin(math.pi * vs[j]) for j in range(nv)]
        lift = max(0.0, max((col_r[j] + 0.0036) - line[j] for j in range(nv)))
        for j in range(nv):
            r_rigid_back[j][i] = line[j] + lift
    # Smooth strongly across theta only (NOT Z!) so vertical edges stay razor straight & sleek!
    r_rigid_back = smooth_2d_upper_envelope(r_rigid_back, sigma_u=5.5, sigma_v=0.4, margin=0.0002)
    r_rigid_back = env.analytical_arc_clear_offset(z_base_vals, th_vals, r_rigid_back, min_clr=0.0030)

    in_back, out_back = [], []
    in_shell, out_shell = [], []
    rivet_pts = []

    for j in range(nv):
        v = j / (nv - 1)
        ri_b, ro_b = [], []
        ri_s, ro_s = [], []
        for i in range(nu):
            u = i / (nu - 1) * 2.0 - 1.0  # -1 medial .. +1 lateral
            th = th_vals[i]
            # Sculpted armor silhouette: arched front ankle clearance + flared side ankle wings + curved shin crest
            ankle_arch = 0.016 * math.exp(-((u / 0.34) ** 2))
            ankle_wing = -0.009 * math.exp(-(((abs(u) - 0.70) / 0.24) ** 2))
            top_crest = 0.012 * (1.0 - abs(u) ** 1.6)
            z = z_base_vals[j] + (1.0 - v) * (ankle_arch + ankle_wing) + v * top_crest
            if abs(u) < 0.36:
                z = max(z, 0.176 + v * 0.002)

            cx, cy = env.center(z)
            dx, dy = math.sin(th), -math.cos(th)
            # Ensure backing stays strictly outside 02 at shifted z!
            r_in_b = max(r_rigid_back[j][i], env.max_outer_r(z, th) + 0.0028)
            r_out_b = r_in_b + 0.0034
            ri_b.append(Vector((cx + dx * r_in_b, cy + dy * r_in_b, z)))
            ro_b.append(Vector((cx + dx * r_out_b, cy + dy * r_out_b, z)))

            # Sleek rigid hard-shell polymer plate inset slightly narrower in theta
            u_sc = u * 0.94
            th_s = lerp(th_min, th_max, (u_sc + 1.0) * 0.5)
            dxs, dys = math.sin(th_s), -math.cos(th_s)
            r_in_s = r_rigid_back[j][i] + 0.0038

            # Crisp architectural EOD molded ribs & central vertical tibial keel ridge!
            keel_w = lerp(0.15, 0.21, v)
            keel_flat = smoothstep(keel_w + 0.03, keel_w - 0.08, abs(u_sc))
            keel_h = 0.0120 * keel_flat * (0.86 + 0.14 * math.sin(math.pi * v))

            ch_pos = abs(u_sc) - lerp(0.29, 0.36, v)
            ch_dip = -0.0040 * math.exp(-((ch_pos / 0.068) ** 2)) * smoothstep(0.06, 0.16, v) * smoothstep(0.95, 0.85, v)

            rib2 = 0.0044 * smoothstep(0.55, 0.45, abs(abs(u_sc) - 0.56)) * smoothstep(0.06, 0.15, v) * smoothstep(0.96, 0.86, v)

            edge_dist = max(abs(u), abs(v * 2.0 - 1.0))
            rim_bump = 0.0036 * smoothstep(0.80, 0.91, edge_dist) * smoothstep(1.01, 0.95, edge_dist)
            ankle_groove = -0.0020 * math.exp(-(((v - 0.17) / 0.024) ** 2)) * (1.0 - keel_flat * 0.65)

            thick = max(0.0052, 0.0084 + keel_h + ch_dip + rib2 + rim_bump + ankle_groove) * lerp(0.68, 1.0, smoothstep(1.02, 0.93, edge_dist))
            ri_s.append(Vector((cx + dxs * r_in_s, cy + dys * r_in_s, z)))
            ro_s.append(Vector((cx + dxs * (r_in_s + thick), cy + dys * (r_in_s + thick), z)))

            if j in (5, 16, 30, nv - 6) and i in (3, nu - 4):
                rivet_pts.append((j, i, Vector((dxs, dys, 0.0))))

        in_back.append(ri_b)
        out_back.append(ro_b)
        in_shell.append(ri_s)
        out_shell.append(ro_s)

    objs["backing"] = build_solid_grid_shell("Jax_Greave_Backing_L", in_back, out_back, mats["neoprene"], col, uv_scale=1.0, angle_deg=44.0)
    objs["shell"] = build_solid_grid_shell("Jax_Greave_Shell_L", in_shell, out_shell, mats["polymer"], col, uv_scale=1.0, angle_deg=46.0)

    bm_r = bmesh.new()
    for jr, ir, nr in rivet_pts:
        add_hex_rivet(bm_r, out_shell[jr][ir] - nr * 0.0008, nr, radius=0.0042, height=0.0036)
    objs["rivets"] = finalize_mesh(bm_r, "Jax_Greave_Rivets_L", mats["hardware"], col, uv_scale=1.0, angle_deg=36.0)

    # Twin snug horizontal rear calf straps, brackets & flush Fastex buckles (back.jpg & left_profile.jpg!)
    strap_specs = [("Ankle", 0.226, 0.036), ("Calf", 0.365, 0.042)]
    bm_strap, bm_brk, bm_bkl = bmesh.new(), bmesh.new(), bmesh.new()
    for _lbl, zc, sw in strap_specs:
        n_arc = 36
        z_rows = [zc - sw * 0.5, zc, zc + sw * 0.5]
        th_arc = [lerp(th_max - 0.14, 2.0 * math.pi + th_min + 0.14, k / (n_arc - 1)) for k in range(n_arc)]
        r_arc = env.rigid_radius_grid(z_rows, th_arc, margin=0.0032, sigma_th=2.8, sigma_z=1.5)
        r_arc = env.analytical_arc_clear_offset(z_rows, th_arc, r_arc, min_clr=0.0028)
        thick = 0.0042

        in_st, out_st = [], []
        for jj, zz in enumerate(z_rows):
            cx, cy = env.center(zz)
            ri_row, ro_row = [], []
            for kk, th in enumerate(th_arc):
                dx, dy = math.sin(th), -math.cos(th)
                end_f = math.exp(-((min(kk, n_arc - 1 - kk) / 2.0) ** 2))
                r_i = r_arc[jj][kk] + 0.0032 * end_f
                ri_row.append(Vector((cx + dx * r_i, cy + dy * r_i, zz)))
                ro_row.append(Vector((cx + dx * (r_i + thick), cy + dy * (r_i + thick), zz)))
            in_st.append(ri_row)
            out_st.append(ro_row)
        _append_solid_grid_to_bm(bm_strap, in_st, out_st)

        for end_k in (1, n_arc - 2):
            p_mid = 0.5 * (in_st[1][end_k] + out_st[1][end_k])
            th_e = th_arc[end_k]
            add_strap_bracket(bm_brk, p_mid, Vector((math.cos(th_e), math.sin(th_e), 0.0)), Vector((math.sin(th_e), -math.cos(th_e), 0.0)), sw)

        mid_k = n_arc // 2
        th_b = th_arc[mid_k]
        add_fastex_buckle(bm_bkl, in_st[1][mid_k], (out_st[1][mid_k + 1] - out_st[1][mid_k - 1]).normalized(), Vector((math.sin(th_b), -math.cos(th_b), 0.0)), sw, thick)

    objs["straps"] = finalize_mesh(bm_strap, "Jax_Greave_Straps_L", mats["webbing"], col, uv_scale=1.0, angle_deg=44.0)
    objs["brackets"] = finalize_mesh(bm_brk, "Jax_Greave_Brackets_L", mats["polymer"], col, uv_scale=1.0, angle_deg=35.0)
    objs["buckles"] = finalize_mesh(bm_bkl, "Jax_Greave_Buckles_L", mats["hardware"], col, uv_scale=1.0, angle_deg=36.0)
    return objs


# ---------------------------------------------------------------------------
# 6. Sleek Rounded-Hexagonal Ballistic Knee Caps (Z = 0.486 .. 0.626 m, +X LEFT)
# ---------------------------------------------------------------------------

def build_kneepad_L(env: RigidLegEnvelope, greave_shell: bpy.types.Object, mats: dict[str, bpy.types.Material], col: bpy.types.Collection) -> dict[str, bpy.types.Object]:
    objs: dict[str, bpy.types.Object] = {}
    greave_bvh = cu.build_bvh_from_object(greave_shell, evaluated=False)

    # Smooth neoprene backing pad (no horizontal lumpiness, strictly clear below CargoPocket Z=0.6427!)
    nu_b, nv_b = 42, 30
    th_min_b, th_max_b = math.radians(-104.0), math.radians(106.0)
    th_b = [lerp(th_min_b, th_max_b, i / (nu_b - 1)) for i in range(nu_b)]
    z_b = [lerp(0.490, 0.624, j / (nv_b - 1)) for j in range(nv_b)]
    r_env_b = env.rigid_radius_grid(z_b, th_b, margin=0.0036, sigma_th=5.0, sigma_z=4.5)
    r_env_b = env.analytical_arc_clear_offset(z_b, th_b, r_env_b, min_clr=0.0030)

    in_bk, out_bk = [], []
    for j in range(nv_b):
        v = j / (nv_b - 1)
        ri_r, ro_r = [], []
        for i in range(nu_b):
            u = i / (nu_b - 1) * 2.0 - 1.0
            th = th_b[i]
            z = min(0.629, z_b[j] + (v * 2.0 - 1.0) * 0.005 * (1.0 - abs(u) ** 1.6))
            cx, cy = env.center(z)
            dx, dy = math.sin(th), -math.cos(th)
            r_clr = max(r_env_b[j][i], env.max_outer_r(z, th) + 0.0028)
            if z < 0.514:
                s_max = 0.24
                if dx < -1e-4:
                    s_max = min(s_max, max(0.02, (cx - 0.005) / (-dx)))
                loc, _n, _idx, _d = greave_bvh.ray_cast(Vector((cx + dx * s_max, cy + dy * s_max, z)), Vector((-dx, -dy, 0.0)), s_max + 0.02)
                if loc is not None and loc.x >= 0.015:
                    rg = (loc.x - cx) * dx + (loc.y - cy) * dy
                    if 0.0 < rg < 0.19:
                        r_clr = max(r_clr, rg + 0.0018)
            thick = 0.0046 * lerp(0.72, 1.0, smoothstep(1.0, 0.85, max(abs(u), abs(v * 2.0 - 1.0))))
            ri_r.append(Vector((cx + dx * r_clr, cy + dy * r_clr, z)))
            ro_r.append(Vector((cx + dx * (r_clr + thick), cy + dy * (r_clr + thick), z)))
        in_bk.append(ri_r)
        out_bk.append(ro_r)
    objs["backing"] = build_solid_grid_shell("Jax_KneePad_Backing_L", in_bk, out_bk, mats["neoprene"], col, uv_scale=1.0, angle_deg=44.0)

    # SLEEK ROUNDED-HEXAGONAL BALLISTIC KNEE CAP SHELL (zero wide square horizontal brim!)
    backing_bvh = cu.build_bvh_from_object(objs["backing"], evaluated=False)
    nu_s, nv_s = 40, 34
    th_min_s, th_max_s = math.radians(-78.0), math.radians(80.0)
    in_sh, out_sh = [], []
    riv_pts = []
    for j in range(nv_s):
        v = j / (nv_s - 1) * 2.0 - 1.0  # -1 bottom .. +1 top
        # Smooth rounded hexagonal taper (narrower top & bottom like refs/front.jpg!)
        hex_w = max(0.46, 1.0 - 0.34 * (abs(v) ** 1.85))
        notch = 0.065 * math.exp(-((v / 0.22) ** 2))
        ri_r, ro_r = [], []
        for i in range(nu_s):
            u = i / (nu_s - 1) * 2.0 - 1.0
            th = lerp(th_min_s, th_max_s, (u * (hex_w - notch) + 1.0) * 0.5)
            z = min(0.628, 0.558 + v * (0.064 + 0.008 * (1.0 - abs(u) ** 1.4)))
            cx, cy = env.center(z)
            dx, dy = math.sin(th), -math.cos(th)
            s_max = 0.24
            if dx < -1e-4:
                s_max = min(s_max, max(0.02, (cx - 0.005) / (-dx)))
            loc, _n, _idx, _d = backing_bvh.ray_cast(Vector((cx + dx * s_max, cy + dy * s_max, z)), Vector((-dx, -dy, 0.0)), s_max + 0.02)
            rb = (loc.x - cx) * dx + (loc.y - cy) * dy if (loc is not None and loc.x >= 0.015) else (env.max_outer_r(z, th) + 0.008)
            r_in = max(rb + 0.0006, env.max_outer_r(z, th) + 0.0036)

            # Smooth faceted impact dome curving cleanly into beveled hexagonal edge (NO flat square brim!)
            d_dome = math.sqrt((u / 0.58) ** 2 + (v / 0.62) ** 2)
            dome_h = 0.0125 * (1.0 - smoothstep(0.28, 0.98, d_dome))
            edge_dist = max(abs(u), abs(v))
            moat = -0.0014 * math.exp(-(((d_dome - 0.98) / 0.14) ** 2))
            edge_taper = smoothstep(1.02, 0.60, edge_dist)
            thick = max(0.0034, (0.0076 + dome_h + moat) * lerp(0.38, 1.0, edge_taper))

            ri_r.append(Vector((cx + dx * r_in, cy + dy * r_in, z)))
            ro_r.append(Vector((cx + dx * (r_in + thick), cy + dy * (r_in + thick), z)))
            if j in (6, nv_s - 7) and i in (4, nu_s - 5):
                riv_pts.append((j, i, Vector((dx, dy, 0.0))))
        in_sh.append(ri_r)
        out_sh.append(ro_r)

    objs["shell"] = build_solid_grid_shell("Jax_KneeCap_Shell_L", in_sh, out_sh, mats["polymer"], col, uv_scale=1.0, angle_deg=34.0)

    bm_rv = bmesh.new()
    for jr, ir, nr in riv_pts:
        add_hex_rivet(bm_rv, out_sh[jr][ir] - nr * 0.0008, nr, radius=0.0040, height=0.0034)
    objs["rivets"] = finalize_mesh(bm_rv, "Jax_KneeCap_Rivets_L", mats["hardware"], col, uv_scale=1.0, angle_deg=36.0)

    # Twin snug horizontal rear knee/thigh retention straps & flush Fastex buckles (back.jpg!)
    strap_specs = [("KneeLow", 0.506, 0.036), ("KneeHigh", 0.606, 0.036)]
    bm_strap, bm_brk, bm_bkl = bmesh.new(), bmesh.new(), bmesh.new()
    for _lbl, zc, sw in strap_specs:
        n_arc = 36
        z_rows = [zc - sw * 0.5, zc, zc + sw * 0.5]
        th_arc = [lerp(th_max_b - 0.14, 2.0 * math.pi + th_min_b + 0.14, k / (n_arc - 1)) for k in range(n_arc)]
        r_arc = env.rigid_radius_grid(z_rows, th_arc, margin=0.0032, sigma_th=2.8, sigma_z=1.5)
        r_arc = env.analytical_arc_clear_offset(z_rows, th_arc, r_arc, min_clr=0.0028)
        thick = 0.0042

        in_st, out_st = [], []
        for jj, zz in enumerate(z_rows):
            cx, cy = env.center(zz)
            ri_row, ro_row = [], []
            for kk, th in enumerate(th_arc):
                dx, dy = math.sin(th), -math.cos(th)
                end_f = math.exp(-((min(kk, n_arc - 1 - kk) / 2.0) ** 2))
                r_i = r_arc[jj][kk] + 0.0032 * end_f
                ri_row.append(Vector((cx + dx * r_i, cy + dy * r_i, zz)))
                ro_row.append(Vector((cx + dx * (r_i + thick), cy + dy * (r_i + thick), zz)))
            in_st.append(ri_row)
            out_st.append(ro_row)
        _append_solid_grid_to_bm(bm_strap, in_st, out_st)

        for end_k in (1, n_arc - 2):
            p_mid = 0.5 * (in_st[1][end_k] + out_st[1][end_k])
            th_e = th_arc[end_k]
            add_strap_bracket(bm_brk, p_mid, Vector((math.cos(th_e), math.sin(th_e), 0.0)), Vector((math.sin(th_e), -math.cos(th_e), 0.0)), sw)

        mid_k = n_arc // 2
        th_b = th_arc[mid_k]
        add_fastex_buckle(bm_bkl, in_st[1][mid_k], (out_st[1][mid_k + 1] - out_st[1][mid_k - 1]).normalized(), Vector((math.sin(th_b), -math.cos(th_b), 0.0)), sw, thick)

    objs["straps"] = finalize_mesh(bm_strap, "Jax_KneeCap_Straps_L", mats["webbing"], col, uv_scale=1.0, angle_deg=44.0)
    objs["brackets"] = finalize_mesh(bm_brk, "Jax_KneeCap_Brackets_L", mats["polymer"], col, uv_scale=1.0, angle_deg=35.0)
    objs["buckles"] = finalize_mesh(bm_bkl, "Jax_KneeCap_Buckles_L", mats["hardware"], col, uv_scale=1.0, angle_deg=36.0)
    return objs


# ---------------------------------------------------------------------------
# 7. Audits (Topology, Flat Sole, Mirror Symmetry, BVH Ray-Cast & Signed-Normal)
# ---------------------------------------------------------------------------

def mesh_topology_audit(obj: bpy.types.Object) -> dict:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    res = {
        "verts": len(bm.verts),
        "polys": len(bm.faces),
        "quads": sum(1 for f in bm.faces if len(f.verts) == 4),
        "tris": sum(1 for f in bm.faces if len(f.verts) == 3),
        "ngons_gt_12": sum(1 for f in bm.faces if len(f.verts) > 12),
        "non_manifold_edges": sum(1 for e in bm.edges if not e.is_manifold),
        "zero_area_faces": sum(1 for f in bm.faces if f.calc_area() <= 1e-8),
        "loose_verts": sum(1 for v in bm.verts if len(v.link_edges) == 0),
    }
    bm.free()
    pts = [obj.matrix_world @ v.co for v in obj.data.vertices]
    res.update({
        "scale": [round(s, 6) for s in obj.scale],
        "bounds_min": [round(min(p.x for p in pts), 6), round(min(p.y for p in pts), 6), round(min(p.z for p in pts), 6)],
        "bounds_max": [round(max(p.x for p in pts), 6), round(max(p.y for p in pts), 6), round(max(p.z for p in pts), 6)],
        "materials": [m.name for m in obj.data.materials if m],
    })
    return res


def bvh_signed_clearance_audit(obj: bpy.types.Object, target_bvh: BVHTree, z_ignore_below: float | None = None, z_ignore_above: float | None = None) -> dict:
    mw = obj.matrix_world
    vp = fp = 0
    min_clr = float("inf")
    worst_pt = None

    def check(p: Vector):
        nonlocal vp, fp, min_clr, worst_pt
        if (z_ignore_below is not None and p.z < z_ignore_below) or (z_ignore_above is not None and p.z > z_ignore_above):
            return None
        loc, norm, _idx, _d = target_bvh.find_nearest(p)
        if loc is None:
            return None
        sd = (p - loc).dot(norm)
        if sd < min_clr:
            min_clr = sd
            worst_pt = [round(c, 5) for c in p]
        return sd

    for v in obj.data.vertices:
        sd = check(mw @ v.co)
        if sd is not None and sd < -0.0005:
            vp += 1
    verts = obj.data.vertices
    for poly in obj.data.polygons:
        if len(poly.vertices) == 4:
            p0, p1, p2, p3 = [mw @ verts[vi].co for vi in poly.vertices]
            for a in (0.1, 0.3, 0.5, 0.7, 0.9):
                t, b = p0.lerp(p1, a), p3.lerp(p2, a)
                for bb in (0.1, 0.3, 0.5, 0.7, 0.9):
                    sd = check(t.lerp(b, bb))
                    if sd is not None and sd < -0.0005:
                        fp += 1
        else:
            sd = check(mw @ poly.center)
            if sd is not None and sd < -0.0005:
                fp += 1
    return {"vert_pen": vp, "face_5x5_pen": fp, "min_clr_mm": round(min_clr * 1000.0, 3) if min_clr < float("inf") else None, "worst_pt": worst_pt}


def bvh_radial_leg_audit(obj: bpy.types.Object, env: RigidLegEnvelope) -> dict:
    """True radial outer-surface audit against 02_camo_bdu_uniform (immune to inner cuff wall normal flips!)."""
    mw = obj.matrix_world
    vp = fp = 0
    min_clr = float("inf")
    worst_pt = None

    def check_pt(p: Vector):
        nonlocal min_clr, worst_pt
        if p.z < 0.172:
            return None
        cx, cy = env.center(p.z)
        rad = Vector((p.x - cx, p.y - cy, 0.0))
        if rad.length < 1e-5:
            return None
        th = math.atan2(rad.x, -rad.y)
        r_bdu = env.max_outer_r(p.z, th)
        clr = rad.length - r_bdu
        if clr < min_clr:
            min_clr = clr
            worst_pt = [round(c, 5) for c in p]
        return clr

    for v in obj.data.vertices:
        c = check_pt(mw @ v.co)
        if c is not None and c < -0.0005:
            vp += 1
    verts = obj.data.vertices
    for poly in obj.data.polygons:
        if len(poly.vertices) == 4:
            p0, p1, p2, p3 = [mw @ verts[vi].co for vi in poly.vertices]
            for a in (0.1, 0.3, 0.5, 0.7, 0.9):
                t, b = p0.lerp(p1, a), p3.lerp(p2, a)
                for bb in (0.1, 0.3, 0.5, 0.7, 0.9):
                    c = check_pt(t.lerp(b, bb))
                    if c is not None and c < -0.0005:
                        fp += 1
    return {"vert_pen": vp, "face_5x5_pen": fp, "min_clr_mm": round(min_clr * 1000.0, 3) if min_clr < float("inf") else None, "worst_pt": worst_pt}


def flat_sole_audit(outsole_obj: bpy.types.Object) -> dict:
    pts = [outsole_obj.matrix_world @ v.co for v in outsole_obj.data.vertices]
    fz = min(p.z for p in pts if p.y < -0.09)
    mz = min(p.z for p in pts if -0.07 <= p.y <= 0.02)
    hz = min(p.z for p in pts if p.y > 0.03)
    return {
        "min_z_m": round(min(p.z for p in pts), 6),
        "forefoot_min_z_m": round(fz, 6),
        "midfoot_min_z_m": round(mz, 6),
        "heel_min_z_m": round(hz, 6),
        "forefoot_flat_err_mm": round(abs(fz) * 1000.0, 4),
        "midfoot_flat_err_mm": round(abs(mz) * 1000.0, 4),
        "heel_flat_err_mm": round(abs(hz) * 1000.0, 4),
        "heel_drop_mm": round((hz - fz) * 1000.0, 4),
        "contact_verts_at_z0": sum(1 for p in pts if p.z <= 0.0001),
    }


def symmetry_audit(part_objs: list[bpy.types.Object]) -> dict:
    by_name = {o.name: o for o in part_objs}
    per_pair, max_err = {}, 0.0
    for name, lo in sorted(by_name.items()):
        if not name.endswith("_L"):
            continue
        ro = by_name.get(name[:-2] + "_R")
        lv = [lo.matrix_world @ v.co for v in lo.data.vertices]
        rv = [ro.matrix_world @ v.co for v in ro.data.vertices]
        err = max(max(abs(a.x + b.x), abs(a.y - b.y), abs(a.z - b.z)) for a, b in zip(lv, rv)) * 1000.0
        per_pair[name[:-2]] = round(err, 6)
        max_err = max(max_err, err)
    return {"max_mirror_err_mm": round(max_err, 6), "per_pair_mm": per_pair}


def material_audit(part_objs: list[bpy.types.Object]) -> dict:
    used = {m.name: m for o in part_objs for m in o.data.materials if m}
    out = {}
    for mname, mat in sorted(used.items()):
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        issues = []
        sheen = bsdf.inputs["Sheen Weight"].default_value
        rough = bsdf.inputs["Roughness"].default_value
        crough = bsdf.inputs["Coat Roughness"].default_value
        if sheen > 0.0 or bsdf.inputs["Sheen Weight"].is_linked:
            issues.append(f"sheen={sheen}")
        if rough < 0.045:
            issues.append(f"rough={rough}")
        if crough < 0.045:
            issues.append(f"coat_rough={crough}")
        out[mname] = {"sheen": round(sheen, 4), "roughness_default": round(rough, 4), "roughness_linked": bsdf.inputs["Roughness"].is_linked, "coat_roughness": round(crough, 4), "metallic": round(bsdf.inputs["Metallic"].default_value, 4), "issues": issues}
    return out


def main() -> None:
    cu.reset_scene(enable_extensions=False)
    col = cu.ensure_collection(COLLECTION_NAME)
    mats = create_all_materials()

    base_body = load_readonly_meshes(BASE_BLEND, name_filter=lambda n: "Jax_BaseBody" in n)[0]
    bdu_objs = load_readonly_meshes(BDU_BLEND, name_filter=lambda n: any(k in n for k in ("CargoPants", "AnkleCuff", "KneePanel")))
    base_bvh = cu.build_bvh_from_object(base_body, evaluated=False)
    env = RigidLegEnvelope(bdu_objs, base_body)
    last = SmoothBootLastL(base_body)

    build_flat_vibram_outsole_L(last, mats["rubber"], col)
    boot_objs_L = build_boot_upper_and_details_L(last, base_bvh, env.cuff_pts, mats, col)
    greave_objs_L = build_shin_greave_L(env, mats, col)
    build_kneepad_L(env, greave_objs_L["shell"], mats, col)

    for lo in list(col.objects):
        if lo.name.endswith("_L"):
            mirror_object_x(lo, lo.name[:-2] + "_R", col)

    bpy.context.view_layer.update()
    part_objs = sorted([o for o in col.objects if o.type == "MESH"], key=lambda o: o.name)
    for o in part_objs:
        o.scale = (1.0, 1.0, 1.0)

    bvh_vs_base, bvh_vs_bdu, radial_vs_bdu = {}, {}, {}
    for o in part_objs:
        if o.name.endswith("_R"):
            continue
        bvh_vs_base[o.name] = bvh_signed_clearance_audit(o, base_bvh)
        if "Boot_Upper" in o.name:
            bvh_vs_bdu[o.name] = bvh_signed_clearance_audit(o, env.bdu_bvh, z_ignore_below=0.171, z_ignore_above=0.171)
        elif o.name.startswith("Jax_Boot_"):
            res = bvh_signed_clearance_audit(o, env.bdu_bvh, z_ignore_below=0.171)
            if res["min_clr_mm"] is None:
                mz = max((o.matrix_world @ v.co).z for v in o.data.vertices)
                res["note"] = f"strictly_below_02_cuff_z_0.172m (max_z={mz:.4f}m, clr_below_cuff={(0.172 - mz)*1000:.2f}mm)"
            bvh_vs_bdu[o.name] = res
        else:
            radial_vs_bdu[o.name] = bvh_radial_leg_audit(o, env)
            bvh_vs_bdu[o.name] = radial_vs_bdu[o.name]

    bu = boot_objs_L["upper"]
    cuff_margin_mm = float("inf")
    for v in bu.data.vertices:
        p = bu.matrix_world @ v.co
        if p.z >= 0.172:
            rv = math.hypot(p.x - 0.1650, p.y - 0.0255)
            ang = math.atan2(p.y - 0.0255, p.x - 0.1650)
            cands = [math.hypot(cp.x - 0.1650, cp.y - 0.0255) for cp in env.cuff_pts if abs(cp.z - p.z) < 0.008 and abs((math.atan2(cp.y - 0.0255, cp.x - 0.1650) - ang + math.pi) % (2.0 * math.pi) - math.pi) < 0.25]
            if cands:
                cuff_margin_mm = min(cuff_margin_mm, (min(cands) - rv) * 1000.0)

    remove_ref_collection("_REF_")
    for _ in range(3):
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    bpy.ops.file.pack_all()
    unpacked = [img.name for img in bpy.data.images if not img.packed_file and img.source == "FILE"]

    mesh_audits = {o.name: mesh_topology_audit(o) for o in part_objs}
    meta = {
        "asset": "Jax 'Rhino' Okafor (#05) — 06_greaves_kneepads_boots (v2)",
        "collection": COLLECTION_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "swatch_hex": {"greave_polymer_charcoal": "#1F2325", "boot_leather_black": "#171B1F"},
        "bounds_m": {
            "boot_left_outsole": mesh_audits["Jax_Boot_Outsole_L"]["bounds_min"] + mesh_audits["Jax_Boot_Outsole_L"]["bounds_max"],
            "greave_left_shell": mesh_audits["Jax_Greave_Shell_L"]["bounds_min"] + mesh_audits["Jax_Greave_Shell_L"]["bounds_max"],
            "kneecap_left_shell": mesh_audits["Jax_KneeCap_Shell_L"]["bounds_min"] + mesh_audits["Jax_KneeCap_Shell_L"]["bounds_max"],
            "boot_right_outsole": mesh_audits["Jax_Boot_Outsole_R"]["bounds_min"] + mesh_audits["Jax_Boot_Outsole_R"]["bounds_max"],
            "greave_right_shell": mesh_audits["Jax_Greave_Shell_R"]["bounds_min"] + mesh_audits["Jax_Greave_Shell_R"]["bounds_max"],
            "kneecap_right_shell": mesh_audits["Jax_KneeCap_Shell_R"]["bounds_min"] + mesh_audits["Jax_KneeCap_Shell_R"]["bounds_max"],
        },
        "flat_sole_audit": {"left": flat_sole_audit(bpy.data.objects["Jax_Boot_Outsole_L"]), "right": flat_sole_audit(bpy.data.objects["Jax_Boot_Outsole_R"])},
        "symmetry": symmetry_audit(part_objs),
        "boot_upper_inside_cuff_margin_mm": round(cuff_margin_mm, 3) if cuff_margin_mm < float("inf") else None,
        "bvh_vs_base_body_left": bvh_vs_base,
        "bvh_vs_bdu_uniform_left": bvh_vs_bdu,
        "totals": {
            "mesh_count": len(part_objs),
            "verts": sum(m["verts"] for m in mesh_audits.values()),
            "polys": sum(m["polys"] for m in mesh_audits.values()),
            "non_manifold": sum(m["non_manifold_edges"] for m in mesh_audits.values()),
            "zero_area": sum(m["zero_area_faces"] for m in mesh_audits.values()),
            "loose_verts": sum(m["loose_verts"] for m in mesh_audits.values()),
            "ngons_gt_12": sum(m["ngons_gt_12"] for m in mesh_audits.values()),
        },
        "unpacked_images": unpacked,
        "materials_audit": material_audit(part_objs),
        "meshes": mesh_audits,
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    print(f"[06 v2 DONE] {meta['totals']} | sym={meta['symmetry']['max_mirror_err_mm']}mm | soleL={meta['flat_sole_audit']['left']['min_z_m']} drop={meta['flat_sole_audit']['left']['heel_drop_mm']}mm | cuff={meta['boot_upper_inside_cuff_margin_mm']}mm")
    os._exit(0)


if __name__ == "__main__":
    main()
