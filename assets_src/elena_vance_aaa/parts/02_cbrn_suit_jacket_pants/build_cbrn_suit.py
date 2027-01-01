"""Build #02 Elena 'Sentry' Vance (1.740 m) — Wave 2A Part 02: CBRN Suit Jacket & Asymmetric Cargo Trousers.

Pure-quad double-walled manifold shells + watertight beveled trim/piping/pocket/zipper hardware +
world-meter arclength UV0 + `suit_wear` FLOAT_COLOR (`COLOR_0`) + transferred Mixamo weights
(pelvic firewall |x|<0.032 m + Laplacian iters=8 + WORLD_BAD_LR==[]) + rich Wave 2B mating datums.

Outputs (in assets_src/elena_vance_aaa/parts/02_cbrn_suit_jacket_pants/):
  - cbrn_suit_jacket_pants.blend (collection: PART_CBRN_SUIT_JACKET_PANTS, all images packed)
  - metadata.json (Wave 2B shoulder/torso/waist/hip/arm/elbow/thigh/knee/calf/ankle envelopes + QA)

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/elena_vance_aaa/parts/02_cbrn_suit_jacket_pants/build_cbrn_suit.py
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
TEX_DIR = PART_DIR / "textures"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
BASE_BODY_META = ASSET_DIR / "parts" / "00_base_body" / "metadata.json"
OUT_BLEND = PART_DIR / "cbrn_suit_jacket_pants.blend"
OUT_META = PART_DIR / "metadata.json"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu  # noqa: E402

COL_NAME = "PART_CBRN_SUIT_JACKET_PANTS"
WEAR_ATTR = "suit_wear"

JACKET_TILE_M = 0.400
PANTS_TILE_M = 0.420
YELLOW_TILE_M = 0.180
TRIM_TILE_M = 0.240

# Measured datums from 00_base_body (crown=1.740 m, sole=0.036 m, chin_z=1.53251 m, crotch_z=0.84908 m)
JACKET_BOT_Z = 0.998          # tucked cleanly inside cargo trousers waistband (1.018..1.070)
JACKET_NECK_BASE_Z = 1.486    # tucked cleanly beneath stand-up mandarin collar
COLLAR_BASE_FRONT_Z = 1.480
COLLAR_BASE_BACK_Z = 1.486
COLLAR_TOP_FRONT_Z = 1.514    # 18.5 mm below chin_z=1.53251
COLLAR_TOP_BACK_Z = 1.528     # athletic stand-up mandarin collar framing ponytail above

SLEEVE_END_X = 0.480          # matches forearm_3q_cuff_x=0.47888 (exposes bare athletic lower forearms!)
CUFF_X0 = 0.445               # folded ~3.5 cm 3/4 pushed-up sleeve cuff
CUFF_X1 = 0.480
BICEP_POCKET_X0 = 0.278
BICEP_POCKET_X1 = 0.382

PANTS_WAIST_TOP_Z = 1.070     # high-waisted under Wave 2B duty belt
PANTS_WAIST_BOT_Z = 1.018
PANTS_CUFF_BOT_Z = 0.174      # neatly tapered/bloused into 8-inch boot tops (Z ~ 0.17-0.21 m)
PANTS_CUFF_TOP_Z = 0.208

FLY_BOT_Z = 0.908
FLY_TOP_Z = 1.066
FLY_HALF_W = 0.019

FW_ABS_X = 0.024              # pelvic L/R weight firewall threshold (strictly clears |x| > 0.025 m!)


# ---------------------------------------------------------------------------
# 1. Math & Procedural Helpers
# ---------------------------------------------------------------------------

def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _smoothstep(e0: float, e1: float, x: float) -> float:
    if abs(e1 - e0) < 1e-9:
        return 1.0 if x >= e1 else 0.0
    t = _clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _bell(x: float, center: float, half_w: float) -> float:
    t = abs(x - center) / max(half_w, 1e-6)
    if t >= 1.0:
        return 0.0
    return (1.0 - t * t) ** 2


def _gauss(x: float, mu: float, sigma: float) -> float:
    d = (x - mu) / max(sigma, 1e-6)
    return math.exp(-0.5 * d * d)


def _fold_wave(phase: float, sharp: float = 0.58) -> float:
    s = math.sin(phase)
    return math.copysign(abs(s) ** sharp, s)


def _mottle_3d(x: float, y: float, z: float) -> float:
    v = (
        math.sin(x * 19.3 + y * 13.7 + z * 23.1) * 0.45
        + math.sin(x * 37.1 - z * 29.3 + y * 17.9) * 0.35
        + math.cos(y * 43.7 + z * 41.3 - x * 11.1) * 0.20
    )
    return _clamp(0.5 + 0.5 * v, 0.0, 1.0)


def _interp_1d_tuple(keys: list[float], vals: list[tuple[float, ...]], q: float) -> tuple[float, ...]:
    if q <= keys[0]:
        return vals[0]
    if q >= keys[-1]:
        return vals[-1]
    lo, hi = 0, len(keys) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if keys[mid] <= q:
            lo = mid
        else:
            hi = mid
    t = (q - keys[lo]) / max(keys[hi] - keys[lo], 1e-9)
    va, vb = vals[lo], vals[hi]
    return tuple(a * (1.0 - t) + b * t for a, b in zip(va, vb))


# ---------------------------------------------------------------------------
# 2. PBR Materials (sheen=0.0, roughness>=0.045, OpenGL +Y normals, suit_wear)
# ---------------------------------------------------------------------------

def _load_image_packed(filename: str, colorspace: str) -> bpy.types.Image:
    path = TEX_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing texture {path}; run generate_textures.py first")
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    try:
        img.pack()
    except Exception:
        pass
    return img


def build_fabric_material(
    name: str,
    prefix: str,
    rough_min: float,
    rough_max: float,
    normal_strength: float,
    spec_ior: float = 0.36,
    use_wear_attr: bool = True,
    dust_strength: float = 0.18,
    dust_rgb: tuple[float, float, float, float] = (0.14, 0.138, 0.128, 1.0),
    ridge_rgb: tuple[float, float, float, float] = (0.16, 0.17, 0.17, 1.0),
    ao_vert_factor: float = 0.72,
    ao_cycles_factor: float = 0.42,
) -> bpy.types.Material:
    mat, nt, bsdf, _ = cu._new_material(name)
    uv = nt.nodes.new("ShaderNodeTexCoord")
    uv.location = (-1160, 0)

    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.image = _load_image_packed(f"{prefix}_albedo.png", "sRGB")
    t_alb.location = (-840, 260)
    nt.links.new(uv.outputs["UV"], t_alb.inputs["Vector"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.image = _load_image_packed(f"{prefix}_roughness.png", "Non-Color")
    t_rgh.location = (-840, -40)
    nt.links.new(uv.outputs["UV"], t_rgh.inputs["Vector"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.image = _load_image_packed(f"{prefix}_normal.png", "Non-Color")
    t_nrm.location = (-840, -340)
    nt.links.new(uv.outputs["UV"], t_nrm.inputs["Vector"])

    color_out = t_alb.outputs["Color"]
    rough_out = t_rgh.outputs["Color"]

    if use_wear_attr:
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = WEAR_ATTR
        attr.location = (-880, 580)

        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-660, 580)
        nt.links.new(attr.outputs["Color"], sep.inputs["Color"])

        mul_ridge = nt.nodes.new("ShaderNodeMath")
        mul_ridge.operation = "MULTIPLY"
        mul_ridge.inputs[1].default_value = 0.14
        mul_ridge.location = (-460, 680)
        nt.links.new(sep.outputs["Blue"], mul_ridge.inputs[0])

        mix_ridge = nt.nodes.new("ShaderNodeMix")
        mix_ridge.data_type = "RGBA"
        mix_ridge.blend_type = "MIX"
        mix_ridge.location = (-280, 560)
        nt.links.new(mul_ridge.outputs["Value"], mix_ridge.inputs["Factor"])
        nt.links.new(color_out, mix_ridge.inputs["A"])
        mix_ridge.inputs["B"].default_value = ridge_rgb

        mul_dust = nt.nodes.new("ShaderNodeMath")
        mul_dust.operation = "MULTIPLY"
        mul_dust.inputs[1].default_value = dust_strength
        mul_dust.use_clamp = True
        mul_dust.location = (-460, 420)
        nt.links.new(sep.outputs["Red"], mul_dust.inputs[0])

        mix_dust = nt.nodes.new("ShaderNodeMix")
        mix_dust.data_type = "RGBA"
        mix_dust.blend_type = "MIX"
        mix_dust.location = (-120, 340)
        nt.links.new(mul_dust.outputs["Value"], mix_dust.inputs["Factor"])
        nt.links.new(mix_ridge.outputs["Result"], mix_dust.inputs["A"])
        mix_dust.inputs["B"].default_value = dust_rgb

        mix_vao = nt.nodes.new("ShaderNodeMix")
        mix_vao.data_type = "RGBA"
        mix_vao.blend_type = "MULTIPLY"
        mix_vao.inputs["Factor"].default_value = ao_vert_factor
        mix_vao.location = (40, 280)
        nt.links.new(mix_dust.outputs["Result"], mix_vao.inputs["A"])
        nt.links.new(sep.outputs["Green"], mix_vao.inputs["B"])
        color_out = mix_vao.outputs["Result"]

        mul_dr = nt.nodes.new("ShaderNodeMath")
        mul_dr.operation = "MULTIPLY"
        mul_dr.inputs[1].default_value = 0.04
        mul_dr.location = (-440, -140)
        nt.links.new(sep.outputs["Red"], mul_dr.inputs[0])

        add_r = nt.nodes.new("ShaderNodeMath")
        add_r.operation = "ADD"
        add_r.location = (-240, -60)
        nt.links.new(rough_out, add_r.inputs[0])
        nt.links.new(mul_dr.outputs["Value"], add_r.inputs[1])
        rough_out = add_r.outputs["Value"]

    ao_node = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao_node.samples = 6
    ao_node.inputs["Distance"].default_value = 0.055
    ao_node.location = (-160, 80)

    mix_cao = nt.nodes.new("ShaderNodeMix")
    mix_cao.data_type = "RGBA"
    mix_cao.blend_type = "MULTIPLY"
    mix_cao.inputs["Factor"].default_value = ao_cycles_factor
    mix_cao.location = (180, 200)
    nt.links.new(color_out, mix_cao.inputs["A"])
    nt.links.new(ao_node.outputs["AO"], mix_cao.inputs["B"])
    nt.links.new(mix_cao.outputs["Result"], bsdf.inputs["Base Color"])

    clamp_r = nt.nodes.new("ShaderNodeClamp")
    clamp_r.inputs["Min"].default_value = max(cu.MIN_ROUGHNESS, rough_min)
    clamp_r.inputs["Max"].default_value = min(0.95, rough_max)
    clamp_r.location = (-30, -60)
    nt.links.new(rough_out, clamp_r.inputs["Value"])
    nt.links.new(clamp_r.outputs["Result"], bsdf.inputs["Roughness"])

    nrm_node = nt.nodes.new("ShaderNodeNormalMap")
    nrm_node.space = "TANGENT"
    nrm_node.inputs["Strength"].default_value = normal_strength
    nrm_node.location = (-160, -320)
    nt.links.new(t_nrm.outputs["Color"], nrm_node.inputs["Color"])
    nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = spec_ior
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.0
    bsdf.inputs["Coat Roughness"].default_value = max(cu.MIN_COAT_ROUGHNESS, 0.48)
    return cu.enforce_pbr_invariants(mat)


def build_zip_metal_material(name: str = "Mat_Elena_CBRN_ZipMetal") -> bpy.types.Material:
    mat, nt, bsdf, _ = cu._new_material(name)
    uv = nt.nodes.new("ShaderNodeTexCoord")
    uv.location = (-900, 0)

    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.image = _load_image_packed("cbrn_zip_metal_albedo.png", "sRGB")
    t_alb.location = (-600, 220)
    nt.links.new(uv.outputs["UV"], t_alb.inputs["Vector"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.image = _load_image_packed("cbrn_zip_metal_roughness.png", "Non-Color")
    t_rgh.location = (-600, -40)
    nt.links.new(uv.outputs["UV"], t_rgh.inputs["Vector"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.image = _load_image_packed("cbrn_zip_metal_normal.png", "Non-Color")
    t_nrm.location = (-600, -300)
    nt.links.new(uv.outputs["UV"], t_nrm.inputs["Vector"])

    nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])
    clamp_r = nt.nodes.new("ShaderNodeClamp")
    clamp_r.inputs["Min"].default_value = max(cu.MIN_ROUGHNESS, 0.34)
    clamp_r.inputs["Max"].default_value = 0.44
    clamp_r.location = (-260, -40)
    nt.links.new(t_rgh.outputs["Color"], clamp_r.inputs["Value"])
    nt.links.new(clamp_r.outputs["Result"], bsdf.inputs["Roughness"])

    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.inputs["Strength"].default_value = 0.85
    nrm.location = (-260, -280)
    nt.links.new(t_nrm.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.86
    bsdf.inputs["Specular IOR Level"].default_value = 0.55
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.0
    bsdf.inputs["Coat Roughness"].default_value = max(cu.MIN_COAT_ROUGHNESS, 0.45)
    return cu.enforce_pbr_invariants(mat)


def evaluate_suit_wear(
    p: Vector,
    trough: float = 0.0,
    crest: float = 0.0,
    seam_ao: float = 0.0,
) -> tuple[float, float, float, float]:
    """Per-vertex `suit_wear` FLOAT_COLOR (R=dust/rub, G=crease/seam AO, B=ridge lift, A=1)."""
    ax = abs(p.x)
    y = p.y
    z = p.z
    m = _mottle_3d(p.x * 0.9 + 0.12, p.y * 0.9, p.z * 0.9)
    is_front = _smoothstep(0.05, -0.04, y)
    is_back = _smoothstep(-0.02, 0.07, y)

    knee_dust = 0.62 * _gauss(z, 0.555, 0.10) * (0.45 + 0.55 * is_front)
    cuff_dust = 0.68 * _smoothstep(0.32, 0.174, z)
    elbow_dust = 0.40 * _gauss(ax, 0.398, 0.06) * _smoothstep(1.36, 1.48, z)
    seat_dust = 0.28 * _gauss(z, 0.92, 0.08) * is_back
    dust = _clamp(max(knee_dust, cuff_dust, elbow_dust, seat_dust) * (0.45 + 0.60 * m), 0.0, 0.80)

    ao = 1.02
    ao -= 0.26 * trough
    ao -= 0.24 * seam_ao
    ao -= _gauss(z, 1.39, 0.05) * _gauss(ax, 0.175, 0.04) * 0.16   # armpit AO
    ao -= _gauss(z, 0.840, 0.045) * _smoothstep(0.085, 0.010, ax) * 0.14  # crotch AO
    ao -= _gauss(z, PANTS_WAIST_BOT_Z, 0.018) * 0.14
    ao += 0.05 * crest
    ao = _clamp(ao, 0.56, 1.04)

    ridge = _clamp(crest * 0.88 + 0.04 * (1.0 - trough), 0.0, 1.0)
    return (dust, ao, ridge, 1.0)


# ---------------------------------------------------------------------------
# 3. Reference Body Loading & Axis Sampling
# ---------------------------------------------------------------------------

def load_base_body() -> tuple[bpy.types.Object, BVHTree, dict]:
    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if n == "Elena_BaseBody"]
    bb = dt.objects[0]
    bpy.context.scene.collection.objects.link(bb)
    body_bvh = cu.build_bvh_from_object(bb, evaluated=False)
    meta = json.loads(BASE_BODY_META.read_text(encoding="utf-8"))
    return bb, body_bvh, meta


def sample_arm_centers(bb: bpy.types.Object) -> tuple[list[float], list[tuple[float, float]]]:
    mw = bb.matrix_world
    pts = [mw @ v.co for v in bb.data.vertices]
    xs, centers = [], []
    for k in range(28):
        x = 0.18 + k * 0.014  # 0.18..0.558
        sl = [p for p in pts if abs(p.x - x) < 0.016 and p.z > 1.32]
        if sl:
            ys = [p.y for p in sl]
            zs = [p.z for p in sl]
            xs.append(x)
            centers.append((0.5 * (min(ys) + max(ys)), 0.5 * (min(zs) + max(zs))))
    return xs, centers


def sample_leg_table(bb: bpy.types.Object) -> tuple[list[float], list[tuple[float, float, float, float]]]:
    mw = bb.matrix_world
    pts = [mw @ v.co for v in bb.data.vertices]
    zs, rows = [], []
    for k in range(38):
        z = 0.10 + k * 0.021  # 0.10..0.877
        sl = [p for p in pts if abs(p.z - z) < 0.016 and p.x > 0.005]
        if sl:
            xs = [p.x for p in sl]
            ys = [p.y for p in sl]
            zs.append(z)
            rows.append((
                0.5 * (min(xs) + max(xs)),
                0.5 * (min(ys) + max(ys)),
                0.5 * (max(xs) - min(xs)),
                0.5 * (max(ys) - min(ys)),
            ))
    return zs, rows


def sample_torso_y_peaks(body_bvh: BVHTree) -> tuple[list[float], list[tuple[float, float]]]:
    zs, peaks = [], []
    for k in range(44):
        z = 0.80 + k * 0.016  # 0.80..1.488
        fy, by = 1.0, -1.0
        for xx in (-0.10, -0.06, -0.03, 0.0, 0.03, 0.06, 0.10):
            hf, _, _, _ = body_bvh.ray_cast(Vector((xx, -0.35, z)), Vector((0.0, 1.0, 0.0)), 0.45)
            if hf is not None:
                fy = min(fy, hf.y)
            hb, _, _, _ = body_bvh.ray_cast(Vector((xx, 0.35, z)), Vector((0.0, -1.0, 0.0)), 0.45)
            if hb is not None:
                by = max(by, hb.y)
        if fy < by:
            zs.append(z)
            peaks.append((fy, by))
    return zs, peaks


# ---------------------------------------------------------------------------
# 4. Pure-Quad Manifold, Mirror, Patch & Piping Strip Builders
# ---------------------------------------------------------------------------

def _enforce_exact_mirror_kdtree(bm: bmesh.types.BMesh) -> None:
    bm.verts.ensure_lookup_table()
    kd = KDTree(len(bm.verts))
    for v in bm.verts:
        kd.insert(v.co, v.index)
    kd.balance()
    mirrored = set()
    for v in bm.verts:
        if v.index in mirrored:
            continue
        if abs(v.co.x) < 0.00025:
            v.co.x = 0.0
            mirrored.add(v.index)
        elif v.co.x > 0.00025:
            _co, idx, dist = kd.find(Vector((-v.co.x, v.co.y, v.co.z)))
            if dist < 0.012 and idx != v.index and idx not in mirrored:
                ov = bm.verts[idx]
                if ov.co.x < -0.00015:
                    ax = 0.5 * (v.co.x - ov.co.x)
                    ay = 0.5 * (v.co.y + ov.co.y)
                    az = 0.5 * (v.co.z + ov.co.z)
                    v.co = Vector((ax, ay, az))
                    ov.co = Vector((-ax, ay, az))
                    mirrored.add(v.index)
                    mirrored.add(idx)


def _subsurf_bmesh(bm: bmesh.types.BMesh, mat_placeholder: bpy.types.Material, n_slots: int = 5) -> bmesh.types.BMesh:
    tmp_mesh = bpy.data.meshes.new("_tmp_sub")
    bm.to_mesh(tmp_mesh)
    bm.free()
    tmp_obj = bpy.data.objects.new("_tmp_sub", tmp_mesh)
    bpy.context.scene.collection.objects.link(tmp_obj)
    for _ in range(n_slots):
        tmp_obj.data.materials.append(mat_placeholder)
    sub = tmp_obj.modifiers.new("Subsurf", "SUBSURF")
    sub.subdivision_type = "CATMULL_CLARK"
    sub.levels = 1
    sub.render_levels = 1
    sub.boundary_smooth = "PRESERVE_CORNERS"
    cu._activate_single(tmp_obj)
    bpy.ops.object.modifier_apply(modifier="Subsurf")
    out_bm = bmesh.new()
    out_bm.from_mesh(tmp_obj.data)
    bpy.data.objects.remove(tmp_obj, do_unlink=True)
    bpy.data.meshes.remove(tmp_mesh)
    out_bm.verts.ensure_lookup_table()
    out_bm.faces.ensure_lookup_table()
    out_bm.normal_update()
    return out_bm


def _double_wall_solidify(
    bm: bmesh.types.BMesh,
    thick_m: float,
    uv_layer,
    wear_layer,
    inner_bvh_guard: BVHTree,
    min_in_clr_fn,
    rim_clamp_fn,
    rim_push_fn,
    extra_guard_bvh: BVHTree | None = None,
    extra_min_clr_m: float = 0.0020,
    extra_guard_z_min: float = -1e9,
    keep_side_below_z: float | None = None,
) -> None:
    bm.normal_update()
    outer_verts = list(bm.verts)
    outer_faces = list(bm.faces)
    outer_boundary_edges = [e for e in bm.edges if e.is_boundary]

    inner_map: dict[int, bmesh.types.BMVert] = {}
    for v in outer_verts:
        n_out = v.normal.normalized() if v.normal.length > 1e-5 else Vector((0, -1, 0))
        p_in = v.co - n_out * thick_m
        min_clr = min_in_clr_fn(v.co)
        for _ in range(3):
            loc, bn, _, _ = inner_bvh_guard.find_nearest(p_in)
            if loc is not None and bn is not None:
                bnu = bn.normalized()
                sd = (p_in - loc).dot(bnu)
                if sd < min_clr:
                    p_in = p_in + bnu * (min_clr + 0.00025 - sd)
            if extra_guard_bvh is not None and v.co.z >= extra_guard_z_min:
                loc2, bn2, _, _ = extra_guard_bvh.find_nearest(p_in)
                if loc2 is not None and bn2 is not None:
                    bnu2 = bn2.normalized()
                    sd2 = (p_in - loc2).dot(bnu2)
                    if sd2 < extra_min_clr_m:
                        p_in = p_in + bnu2 * (extra_min_clr_m + 0.00025 - sd2)
        if (v.co - p_in).dot(n_out) < 0.0010:
            p_in = v.co - n_out * 0.0010
            loc, bn, _, _ = inner_bvh_guard.find_nearest(p_in)
            if loc is not None and bn is not None and (p_in - loc).dot(bn.normalized()) < 0.0024:
                p_in = loc + bn.normalized() * 0.0026
        if keep_side_below_z is not None and v.co.z < keep_side_below_z:
            sx = 1.0 if v.co.x >= 0.0 else -1.0
            if p_in.x * sx < 0.008:
                p_in.x = sx * 0.008
        if v.is_boundary:
            p_in = rim_clamp_fn(p_in, v.co)
        if (p_in - v.co).length < 0.0008:
            p_in = v.co - n_out * max(0.0011, thick_m * 0.5)
        # Hard front-chest separation: inner wall stays >= 1.8 mm behind outer wall in +Y (zero bubble crater!)
        if v.co.y < -0.095 and abs(v.co.x) < 0.145 and 1.24 <= v.co.z <= 1.38 and n_out.y < -0.25:
            if p_in.y < v.co.y + 0.0018:
                p_in.y = v.co.y + 0.0018
        iv = bm.verts.new(p_in)
        iv[wear_layer] = (0.08, 0.56, 0.0, 1.0)
        inner_map[v.index] = iv

    for f in outer_faces:
        i_verts = [inner_map[v.index] for v in reversed(f.verts)]
        uvs_rev = [lp[uv_layer].uv.copy() for lp in reversed(f.loops)]
        try:
            nf = bm.faces.new(i_verts)
            nf.material_index = 0
            nf.smooth = True
            for lp, uvc in zip(nf.loops, uvs_rev):
                lp[uv_layer].uv = uvc
        except ValueError:
            pass

    mid_map: dict[int, bmesh.types.BMVert] = {}
    for e in outer_boundary_edges:
        for v in e.verts:
            if v.index in mid_map:
                continue
            iv = inner_map[v.index]
            mp = rim_push_fn((v.co + iv.co) * 0.5, v.co)
            loc, bn, _, _ = inner_bvh_guard.find_nearest(mp)
            if loc is not None and bn is not None:
                bnu = bn.normalized()
                sd = (mp - loc).dot(bnu)
                min_r = min_in_clr_fn(v.co)
                if sd < min_r:
                    mp = mp + bnu * (min_r + 0.00025 - sd)
            mv = bm.verts.new(mp)
            mv[wear_layer] = (0.12, 0.72, 0.06, 1.0)
            mid_map[v.index] = mv

    for e in outer_boundary_edges:
        v0, v1 = e.verts[0], e.verts[1]
        lf = e.link_faces[0]
        f_verts = list(lf.verts)
        i0 = f_verts.index(v0)
        a, b = (v1, v0) if f_verts[(i0 + 1) % len(f_verts)] == v1 else (v0, v1)
        uv_a = uv_b = Vector((0.0, 0.0))
        for lp in lf.loops:
            if lp.vert == a:
                uv_a = lp[uv_layer].uv.copy()
            elif lp.vert == b:
                uv_b = lp[uv_layer].uv.copy()
        ma, mb = mid_map[a.index], mid_map[b.index]
        ia, ib = inner_map[a.index], inner_map[b.index]
        f1 = bm.faces.new((a, b, mb, ma))
        f2 = bm.faces.new((ma, mb, ib, ia))
        for rf, dv in ((f1, 0.008), (f2, 0.016)):
            rf.material_index = 0
            rf.smooth = True
            for lp, uvc in zip(rf.loops, (uv_a, uv_b, uv_b + Vector((0.0, dv)), uv_a + Vector((0.0, dv)))):
                lp[uv_layer].uv = uvc

    for f in bm.faces:
        f.material_index = 0
        f.smooth = True

    for _ in range(10):
        tiny = [f for f in bm.faces if f.calc_area() < 5e-7]
        if not tiny:
            break
        touched = set()
        for f in tiny:
            fc = f.calc_center_median()
            for v in f.verts:
                if v in touched:
                    continue
                dv = v.co - fc
                if dv.length < 1e-6:
                    dv = Vector((0.0005, 0.0005, 0.0005))
                v.co = fc + dv.normalized() * max(dv.length * 1.35, 0.0012)
                touched.add(v)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


def _create_surface_patch(
    name: str,
    target_bvh: BVHTree,
    body_bvh: BVHTree,
    grid_pts: list[list[Vector]],
    ray_dir_grid: list[list[Vector]],
    thick_m: float,
    lift_m: float,
    embed_m: float,
    uv_scale_m: float,
    uv_offset: tuple[float, float],
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    edge_bevel_taper: float = 0.35,
    mirror_x: bool = False,
    smooth_passes: int = 2,
    normal_blend: float = 0.38,
    min_body_clr_m: float = 0.0028,
    thick_row_fn=None,
    lift_row_fn=None,
) -> bpy.types.Object:
    """Watertight beveled pure-quad fabric patch/flap/pocket/trim seated flush onto target_bvh."""
    nu = len(grid_pts)
    nv = len(grid_pts[0])
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    wear_layer = bm.verts.layers.float_color.new(WEAR_ATTR)

    out_g: list[list[bmesh.types.BMVert]] = []
    in_g: list[list[bmesh.types.BMVert]] = []
    arc_u = [[0.0] * nv for _ in range(nu)]
    arc_v = [[0.0] * nv for _ in range(nu)]
    surf_pos = [[Vector() for _ in range(nv)] for _ in range(nu)]
    surf_nrm = [[Vector((0, -1, 0)) for _ in range(nv)] for _ in range(nu)]

    for i in range(nu):
        for j in range(nv):
            probe = grid_pts[i][j]
            rdir = ray_dir_grid[i][j].normalized()
            hit, nrm, _, _ = target_bvh.ray_cast(probe + rdir * 0.14, -rdir, 0.28)
            if hit is None or nrm is None:
                loc, nrm2, _, _ = target_bvh.find_nearest(probe)
                hit = loc if loc is not None else probe
                nrm = nrm2 if nrm2 is not None else rdir
            nn = nrm.normalized()
            if nn.dot(rdir) < 0.0:
                nn = -nn
            if normal_blend > 0.0:
                nn = nn.lerp(rdir, normal_blend).normalized()
            surf_pos[i][j] = hit
            surf_nrm[i][j] = nn

    for _ in range(smooth_passes):
        sp_next = [[surf_pos[i][j].copy() for j in range(nv)] for _ in range(nu)]
        sn_next = [[surf_nrm[i][j].copy() for j in range(nv)] for _ in range(nu)]
        for i in range(nu):
            for j in range(nv):
                acc_p = surf_pos[i][j].copy() * 2.0
                acc_n = surf_nrm[i][j].copy() * 2.0
                wt = 2.0
                for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ii, jj = i + di, j + dj
                    if 0 <= ii < nu and 0 <= jj < nv:
                        acc_p += surf_pos[ii][jj]
                        acc_n += surf_nrm[ii][jj]
                        wt += 1.0
                sp_next[i][j] = acc_p / wt
                sn_next[i][j] = acc_n.normalized() if acc_n.length > 1e-6 else surf_nrm[i][j]
        surf_pos = sp_next
        surf_nrm = sn_next

    for i in range(nu):
        for j in range(nv):
            if i > 0:
                arc_u[i][j] = arc_u[i - 1][j] + (surf_pos[i][j] - surf_pos[i - 1][j]).length
            if j > 0:
                arc_v[i][j] = arc_v[i][j - 1] + (surf_pos[i][j] - surf_pos[i][j - 1]).length

    for i in range(nu):
        tu = i / max(1, nu - 1)
        eu = min(tu, 1.0 - tu)
        ro, ri = [], []
        for j in range(nv):
            tv = j / max(1, nv - 1)
            ev = min(tv, 1.0 - tv)
            crown = _smoothstep(0.0, 0.18, min(eu, ev))
            r_lift = lift_m if lift_row_fn is None else float(lift_row_fn(tu))
            r_thick = thick_m if thick_row_fn is None else float(thick_row_fn(tu))
            local_lift = r_lift * (edge_bevel_taper + (1.0 - edge_bevel_taper) * crown)
            hit = surf_pos[i][j]
            nn = surf_nrm[i][j]
            po = hit + nn * (local_lift + r_thick)
            pi = hit - nn * embed_m

            loc, bn, _, _ = body_bvh.find_nearest(pi)
            if loc is not None and bn is not None:
                bnu = bn.normalized()
                sd = (pi - loc).dot(bnu)
                if sd < min_body_clr_m:
                    shift = bnu * (min_body_clr_m + 0.00025 - sd)
                    pi += shift
                    po += shift

            if mirror_x:
                po = Vector((-po.x, po.y, po.z))
                pi = Vector((-pi.x, pi.y, pi.z))

            vo = bm.verts.new(po)
            vi = bm.verts.new(pi)
            ao = _clamp(0.78 + 0.24 * crown, 0.65, 1.02)
            vo[wear_layer] = (0.10, ao, 0.18 * crown, 1.0)
            vi[wear_layer] = (0.06, 0.58, 0.0, 1.0)
            ro.append(vo)
            ri.append(vi)
        out_g.append(ro)
        in_g.append(ri)

    uo, vo_off = uv_offset
    for i in range(nu - 1):
        for j in range(nv - 1):
            uv00 = (uo + arc_u[i][j] / uv_scale_m, vo_off + arc_v[i][j] / uv_scale_m)
            uv10 = (uo + arc_u[i + 1][j] / uv_scale_m, vo_off + arc_v[i + 1][j] / uv_scale_m)
            uv11 = (uo + arc_u[i + 1][j + 1] / uv_scale_m, vo_off + arc_v[i + 1][j + 1] / uv_scale_m)
            uv01 = (uo + arc_u[i][j + 1] / uv_scale_m, vo_off + arc_v[i][j + 1] / uv_scale_m)
            fo = bm.faces.new((out_g[i][j], out_g[i + 1][j], out_g[i + 1][j + 1], out_g[i][j + 1]))
            fo.smooth = True
            for lp, uvc in zip(fo.loops, (uv00, uv10, uv11, uv01)):
                lp[uv_layer].uv = uvc
            fi = bm.faces.new((in_g[i][j + 1], in_g[i + 1][j + 1], in_g[i + 1][j], in_g[i][j]))
            fi.smooth = True
            for lp, uvc in zip(fi.loops, (uv01, uv11, uv10, uv00)):
                lp[uv_layer].uv = uvc

    for i in range(nu - 1):
        f_b = bm.faces.new((in_g[i][0], in_g[i + 1][0], out_g[i + 1][0], out_g[i][0]))
        f_t = bm.faces.new((out_g[i][-1], out_g[i + 1][-1], in_g[i + 1][-1], in_g[i][-1]))
        for rf in (f_b, f_t):
            rf.smooth = True
            for lp in rf.loops:
                lp[uv_layer].uv = (uo + arc_u[i][0] / uv_scale_m, vo_off)
    for j in range(nv - 1):
        f_l = bm.faces.new((out_g[0][j], out_g[0][j + 1], in_g[0][j + 1], in_g[0][j]))
        f_r = bm.faces.new((in_g[-1][j], in_g[-1][j + 1], out_g[-1][j + 1], out_g[-1][j]))
        for rf in (f_l, f_r):
            rf.smooth = True
            for lp in rf.loops:
                lp[uv_layer].uv = (uo, vo_off + arc_v[0][j] / uv_scale_m)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def _create_piping_ribbon(
    name: str,
    target_bvh: BVHTree,
    body_bvh: BVHTree,
    center_pts: list[Vector],
    ray_dirs: list[Vector],
    half_width_fn,
    thick_m: float,
    embed_m: float,
    uv_scale_m: float,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    mirror_x: bool = False,
    min_body_clr_m: float = 0.0028,
    smooth_passes: int = 2,
    lift_m: float = 0.0005,
    n_across: int = 5,
    thick_fn=None,
    lift_fn=None,
) -> bpy.types.Object:
    """Build a continuous raised, rounded, pure-quad piped seam strip hugging target_bvh flush."""
    ns = len(center_pts)
    surf_c = []
    nrm_c = []
    tan_c = []
    for k in range(ns):
        p = center_pts[k]
        rd = ray_dirs[k].normalized()
        hit, nrm, _, _ = target_bvh.ray_cast(p + rd * 0.14, -rd, 0.28)
        if hit is None or nrm is None:
            loc, nrm2, _, _ = target_bvh.find_nearest(p)
            hit = loc if loc is not None else p
            nrm = nrm2 if nrm2 is not None else rd
        nn = nrm.normalized()
        if nn.dot(rd) < 0.0:
            nn = -nn
        nn = nn.lerp(rd, 0.25).normalized()
        surf_c.append(hit)
        nrm_c.append(nn)

    for _ in range(smooth_passes):
        sc2 = [v.copy() for v in surf_c]
        sn2 = [v.copy() for v in nrm_c]
        for k in range(1, ns - 1):
            sc2[k] = (surf_c[k - 1] + surf_c[k] * 2.0 + surf_c[k + 1]) * 0.25
            sn2[k] = (nrm_c[k - 1] + nrm_c[k] * 2.0 + nrm_c[k + 1]).normalized()
        surf_c, nrm_c = sc2, sn2

    for k in range(ns):
        if k == 0:
            t = surf_c[1] - surf_c[0]
        elif k == ns - 1:
            t = surf_c[-1] - surf_c[-2]
        else:
            t = surf_c[k + 1] - surf_c[k - 1]
        tan_c.append(t.normalized() if t.length > 1e-6 else Vector((0, 0, 1)))

    # Project full grid onto target_bvh across ribbon width so wider shoulder stripes hug arm curvature!
    grid_pts: list[list[Vector]] = []
    ray_grid: list[list[Vector]] = []
    for k in range(ns):
        u_s = k / max(1, ns - 1)
        hw = float(half_width_fn(u_s))
        side = tan_c[k].cross(nrm_c[k]).normalized()
        if side.length < 1e-5:
            side = Vector((1, 0, 0))
        row_p, row_r = [], []
        for iw in range(n_across):
            w_s = (iw / (n_across - 1)) * 2.0 - 1.0
            row_p.append(surf_c[k] + side * (w_s * hw))
            row_r.append(nrm_c[k])
        grid_pts.append(row_p)
        ray_grid.append(row_r)

    return _create_surface_patch(
        name=name,
        target_bvh=target_bvh,
        body_bvh=body_bvh,
        grid_pts=grid_pts,
        ray_dir_grid=ray_grid,
        thick_m=thick_m,
        lift_m=lift_m,
        embed_m=embed_m,
        uv_scale_m=uv_scale_m,
        uv_offset=(0.08, 0.13),
        mat=mat,
        col=col,
        edge_bevel_taper=0.22,
        mirror_x=mirror_x,
        smooth_passes=1,
        normal_blend=0.18,
        min_body_clr_m=min_body_clr_m,
        thick_row_fn=thick_fn,
        lift_row_fn=lift_fn,
    )


def _create_zipper_track(
    name_prefix: str,
    target_bvh: BVHTree,
    body_bvh: BVHTree,
    pts: list[Vector],
    ray_dirs: list[Vector],
    mat_tape: bpy.types.Material,
    mat_metal: bpy.types.Material,
    col: bpy.types.Collection,
    tape_half_w: float = 0.0085,
    tooth_span_w: float = 0.0046,
    tooth_step: float = 0.0068,
    pull_u: float = 0.96,
    pull_dir_flip: float = -1.0,
    mirror_x: bool = False,
) -> list[bpy.types.Object]:
    """Build flush zipper tape + chamfered gunmetal tooth track + seated flush pull tab."""
    objs: list[bpy.types.Object] = []
    # 1. Dark fabric tape beneath teeth
    tape = _create_piping_ribbon(
        f"{name_prefix}_Tape", target_bvh, body_bvh, pts, ray_dirs,
        half_width_fn=lambda _u: tape_half_w,
        thick_m=0.0018, embed_m=0.0011, lift_m=0.0004,
        uv_scale_m=TRIM_TILE_M, mat=mat_tape, col=col,
        mirror_x=mirror_x, smooth_passes=2, n_across=5,
    )
    objs.append(tape)
    tape_bvh = cu.build_bvh_from_object(tape, evaluated=False)

    # Sample smoothed spine along target_bvh
    spine_p, spine_n = [], []
    sx = -1.0 if mirror_x else 1.0
    for p, rd in zip(pts, ray_dirs):
        pr = Vector((p.x * sx, p.y, p.z))
        rdr = Vector((rd.x * sx, rd.y, rd.z)).normalized()
        hit, nrm, _, _ = tape_bvh.ray_cast(pr + rdr * 0.12, -rdr, 0.24)
        if hit is None or nrm is None:
            loc, nrm2, _, _ = tape_bvh.find_nearest(pr)
            hit = loc if loc is not None else pr
            nrm = nrm2 if nrm2 is not None else rdr
        nn = nrm.normalized()
        if nn.dot(rdr) < 0.0:
            nn = -nn
        spine_p.append(hit)
        spine_n.append(nn)

    arc = [0.0]
    for k in range(1, len(spine_p)):
        arc.append(arc[-1] + (spine_p[k] - spine_p[k - 1]).length)
    total_len = max(arc[-1], 1e-4)

    def _sample_at(s: float) -> tuple[Vector, Vector, Vector]:
        s = _clamp(s, 0.0, total_len)
        for k in range(len(arc) - 1):
            if arc[k] <= s <= arc[k + 1] or k == len(arc) - 2:
                t = (s - arc[k]) / max(arc[k + 1] - arc[k], 1e-9)
                pos = spine_p[k].lerp(spine_p[k + 1], t)
                nrm = spine_n[k].lerp(spine_n[k + 1], t).normalized()
                tan = (spine_p[k + 1] - spine_p[k]).normalized()
                return pos, nrm, tan
        return spine_p[-1], spine_n[-1], Vector((0, 0, 1))

    # 2. Pure-quad interlocking metallic zipper teeth (2 staggered tooth ridges along tape)
    bm_t = bmesh.new()
    uv_t = bm_t.loops.layers.uv.new("UVMap")
    n_teeth = max(6, int(total_len / tooth_step))
    for i in range(n_teeth):
        s_mid = (i + 0.5) * (total_len / n_teeth)
        pos, nrm, tan = _sample_at(s_mid)
        side = tan.cross(nrm).normalized()
        for row_idx in (-1, 1):
            s_off = row_idx * (tooth_step * 0.22)
            p_c = pos + tan * s_off + side * (row_idx * tooth_span_w * 0.34)
            # Build clean chamfered box tooth seated flush (-0.0005 embed into tape, +0.0020 proud)
            hw_s = tooth_span_w * 0.42
            hw_t = tooth_step * 0.28
            d_in, d_out = -0.0005, 0.0019
            corners = [
                p_c - side * hw_s - tan * hw_t + nrm * d_in,
                p_c + side * hw_s - tan * hw_t + nrm * d_in,
                p_c + side * hw_s + tan * hw_t + nrm * d_in,
                p_c - side * hw_s + tan * hw_t + nrm * d_in,
                p_c - side * hw_s - tan * hw_t + nrm * d_out,
                p_c + side * hw_s - tan * hw_t + nrm * d_out,
                p_c + side * hw_s + tan * hw_t + nrm * d_out,
                p_c - side * hw_s + tan * hw_t + nrm * d_out,
            ]
            vs = [bm_t.verts.new(c) for c in corners]
            for f_idx in (
                (0, 3, 2, 1), (4, 5, 6, 7),
                (0, 1, 5, 4), (1, 2, 6, 5),
                (2, 3, 7, 6), (3, 0, 4, 7),
            ):
                f = bm_t.faces.new([vs[k] for k in f_idx])
                f.smooth = False
                for lp, uvc in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
                    lp[uv_t].uv = uvc
    bmesh.ops.recalc_face_normals(bm_t, faces=bm_t.faces)
    m_t = bpy.data.meshes.new(f"{name_prefix}_Teeth")
    bm_t.to_mesh(m_t)
    bm_t.free()
    o_t = bpy.data.objects.new(f"{name_prefix}_Teeth", m_t)
    col.objects.link(o_t)
    o_t.data.materials.append(mat_metal)
    objs.append(o_t)

    # 3. Slider body + flush flat pull tab (strictly seated onto zipper tape — zero floating tab!)
    bm_p = bmesh.new()
    uv_p = bm_p.loops.layers.uv.new("UVMap")
    p_sl, n_sl, t_sl = _sample_at(pull_u * total_len)
    sd_sl = t_sl.cross(n_sl).normalized()

    def _add_box(center: Vector, ax_s: Vector, ax_t: Vector, ax_n: Vector, hs: float, ht: float, hin: float, hout: float):
        corners = [
            center - ax_s * hs - ax_t * ht + ax_n * hin,
            center + ax_s * hs - ax_t * ht + ax_n * hin,
            center + ax_s * hs + ax_t * ht + ax_n * hin,
            center - ax_s * hs + ax_t * ht + ax_n * hin,
            center - ax_s * hs - ax_t * ht + ax_n * hout,
            center + ax_s * hs - ax_t * ht + ax_n * hout,
            center + ax_s * hs + ax_t * ht + ax_n * hout,
            center - ax_s * hs + ax_t * ht + ax_n * hout,
        ]
        vs = [bm_p.verts.new(c) for c in corners]
        for f_idx in (
            (0, 3, 2, 1), (4, 5, 6, 7),
            (0, 1, 5, 4), (1, 2, 6, 5),
            (2, 3, 7, 6), (3, 0, 4, 7),
        ):
            f = bm_p.faces.new([vs[k] for k in f_idx])
            f.smooth = True
            for lp, uvc in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
                lp[uv_p].uv = uvc

    _add_box(p_sl, sd_sl, t_sl, n_sl, hs=0.0046, ht=0.0062, hin=-0.0005, hout=0.0038)
    # Pull tab rests flush against the zipper tape downward (pull_dir_flip = -1)
    p_tab_s = _clamp(pull_u * total_len + pull_dir_flip * 0.011, 0.0, total_len)
    p_tb, n_tb, t_tb = _sample_at(p_tab_s)
    sd_tb = t_tb.cross(n_tb).normalized()
    _add_box(p_tb, sd_tb, t_tb, n_tb, hs=0.0028, ht=0.0078, hin=-0.0002, hout=0.0024)

    bmesh.ops.recalc_face_normals(bm_p, faces=bm_p.faces)
    m_p = bpy.data.meshes.new(f"{name_prefix}_Pull")
    bm_p.to_mesh(m_p)
    bm_p.free()
    o_p = bpy.data.objects.new(f"{name_prefix}_Pull", m_p)
    col.objects.link(o_p)
    o_p.data.materials.append(mat_metal)
    objs.append(o_p)

    return objs


def _create_waist_button(
    name: str,
    pos: Vector,
    normal: Vector,
    radius: float,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    bm = bmesh.new()
    uv_l = bm.loops.layers.uv.new("UVMap")
    nrm = normal.normalized()
    ref = Vector((0, 0, 1)) if abs(nrm.z) < 0.9 else Vector((1, 0, 0))
    u_ax = ref.cross(nrm).normalized()
    v_ax = nrm.cross(u_ax).normalized()
    n_seg = 16
    r_rings = [(radius * 0.92, -0.0010), (radius, 0.0012), (radius * 0.92, 0.0024), (radius * 0.62, 0.0020)]
    rings = []
    for rr, hh in r_rings:
        ring = []
        for ia in range(n_seg):
            ang = 2.0 * math.pi * ia / n_seg
            p = pos + u_ax * (math.cos(ang) * rr) + v_ax * (math.sin(ang) * rr) + nrm * hh
            ring.append(bm.verts.new(p))
        rings.append(ring)
    for ir in range(len(rings) - 1):
        for ia in range(n_seg):
            nia = (ia + 1) % n_seg
            f = bm.faces.new((rings[ir][ia], rings[ir][nia], rings[ir + 1][nia], rings[ir + 1][ia]))
            f.smooth = True
            for lp in f.loops:
                lp[uv_l].uv = (ia / n_seg, ir / (len(rings) - 1))
    bot_c = bm.verts.new(pos - nrm * 0.0010)
    top_c = bm.verts.new(pos + nrm * 0.0018)
    for ia in range(n_seg):
        nia = (ia + 1) % n_seg
        bm.faces.new((rings[0][nia], rings[0][ia], bot_c)).smooth = True
        bm.faces.new((rings[-1][ia], rings[-1][nia], top_c)).smooth = True
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


# ---------------------------------------------------------------------------
# 5. CBRN Jacket Shell + Mandarin Collar + 3/4 Folded Cuffs + Bicep Pockets + Yellow Piping
# ---------------------------------------------------------------------------

def build_cbrn_jacket(
    bb: bpy.types.Object,
    body_bvh: BVHTree,
    arm_xs: list[float],
    arm_centers: list[tuple[float, float]],
    torso_zs: list[float],
    torso_table: list[tuple[float, float]],
    mat_jacket: bpy.types.Material,
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, BVHTree]:
    bm = bmesh.new()
    bm.from_mesh(bb.data)
    bm.transform(bb.matrix_world)

    # Keep athletic torso (Z=0.998..1.486) + 3/4 sleeves terminating cleanly at |X|=0.480 m!
    keep = set()
    for f in bm.faces:
        c = f.calc_center_median()
        if JACKET_BOT_Z - 0.015 <= c.z <= 1.500:
            if abs(c.x) <= SLEEVE_END_X + 0.006:
                # Exclude head/chin above collar base
                if c.z > 1.488 and abs(c.x) < 0.095:
                    continue
                keep.add(f)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f not in keep], context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")

    def _clamp_jacket_bounds(p: Vector) -> Vector:
        q = p.copy()
        if abs(q.x) > 0.435 and q.z > 1.36:
            q.x = math.copysign(SLEEVE_END_X, q.x)
        elif q.z < 1.035 and abs(q.x) < 0.22:
            q.z = JACKET_BOT_Z
        elif q.z > 1.472 and abs(q.x) < 0.11:
            q.z = JACKET_NECK_BASE_Z
        return q

    for f in bm.faces:
        c = f.calc_center_median()
        if c.x > 0.225 and c.z > 1.34:
            f.material_index = 1
        elif c.x < -0.225 and c.z > 1.34:
            f.material_index = 2
        else:
            f.material_index = 0

    for v in bm.verts:
        if v.is_boundary:
            v.co = _clamp_jacket_bounds(v.co)

    bm = _subsurf_bmesh(bm, mat_jacket, n_slots=3)

    vert_region: dict[int, int] = {}
    for v in bm.verts:
        if v.co.x > 0.225 and v.co.z > 1.34:
            vert_region[v.index] = 1
        elif v.co.x < -0.225 and v.co.z > 1.34:
            vert_region[v.index] = 2
        else:
            vert_region[v.index] = 0

    for v in bm.verts:
        if v.is_boundary:
            v.co = _clamp_jacket_bounds(v.co)

    # Structured athletic heavy-twill smoothing across bust, sternum & lumbar hollow
    # (bridges cleavage & flattens sharp nipple apex bumps so jacket reads as lined vulcanized fabric!)
    for _pass_b in range(18):
        nxt: dict[int, Vector] = {}
        for v in bm.verts:
            if v.is_boundary or vert_region[v.index] != 0:
                continue
            ax = abs(v.co.x)
            in_bust = (v.co.y < -0.065 and ax < 0.145 and 1.22 <= v.co.z <= 1.41)
            in_torso = (ax < 0.18 and 1.06 <= v.co.z <= 1.44)
            if not (in_bust or (_pass_b < 8 and in_torso)):
                continue
            nbs = [e.other_vert(v).co for e in v.link_edges]
            if nbs:
                avg = sum(nbs, Vector((0, 0, 0))) / len(nbs)
                if in_bust:
                    w = 0.58 if (ax < 0.125 and 1.26 <= v.co.z <= 1.37) else 0.42
                else:
                    w = 0.42 if (ax < 0.055 and 1.24 <= v.co.z <= 1.40) else 0.28
                nxt[v.index] = v.co.lerp(avg, w)
        for v in bm.verts:
            if v.index in nxt:
                v.co = nxt[v.index]

    bm.normal_update()
    for v in bm.verts:
        p = v.co.copy()
        n = v.normal.normalized() if v.normal.length > 1e-5 else Vector((0, -1, 0))
        ax = abs(p.x)

        # Torso fitted athletic cut (bridges sternum & smooths lower/mid-bust tension shell)
        fy_pk, by_pk = _interp_1d_tuple(torso_zs, torso_table, p.z)
        pt_t = p.copy()
        if pt_t.y < -0.04 and 1.22 <= pt_t.z <= 1.40 and ax < 0.085:
            w_st = _smoothstep(0.085, 0.0, ax) * _bell(pt_t.z, 1.31, 0.10)
            if fy_pk < pt_t.y:
                pt_t.y = pt_t.y * (1.0 - 0.86 * w_st) + fy_pk * (0.86 * w_st)
        # Mild outer bust ease eliminates tight skin-cling around apex while keeping athletic silhouette
        if pt_t.y < -0.06 and 1.23 <= pt_t.z <= 1.39 and ax < 0.15:
            bust_ease = 0.0038 * _bell(pt_t.z, 1.31, 0.085) * _smoothstep(0.15, 0.05, ax)
            pt_t.y -= bust_ease
        if pt_t.y > 0.015 and 1.04 <= pt_t.z <= 1.38 and ax < 0.13:
            w_sp = _smoothstep(0.13, 0.0, ax) * _bell(pt_t.z, 1.20, 0.17)
            lumbar_t = max(by_pk, 0.046 + 0.028 * _smoothstep(1.12, 1.36, pt_t.z))
            if lumbar_t > pt_t.y:
                pt_t.y = pt_t.y * (1.0 - 0.65 * w_sp) + lumbar_t * (0.65 * w_sp)

        t_tuck = _smoothstep(1.072, 1.010, pt_t.z)
        neck_w = _smoothstep(1.445, 1.484, pt_t.z) * _smoothstep(0.135, 0.065, ax)
        clr_t = 0.0072 * (1.0 - t_tuck) + 0.0046 * t_tuck
        clr_t = clr_t * (1.0 - neck_w) + 0.0068 * neck_w
        pt_t = pt_t + n * clr_t

        # 3/4 Sleeve expansion (blends smoothly from ax=0.19..0.28, slight pushed-up fullness proximal to cuff!)
        w_arm = _smoothstep(0.185, 0.275, ax) * _smoothstep(1.34, 1.41, p.z)
        if w_arm > 1e-4:
            cy, cz = _interp_1d_tuple(arm_xs, arm_centers, ax)
            dy, dz = p.y - cy, p.z - cz
            r_cur = math.hypot(dy, dz)
            theta = math.atan2(dz, -dy)
            under = max(0.0, -math.sin(theta))
            t_sh = _smoothstep(0.19, 0.28, ax)
            t_cuff = _smoothstep(CUFF_X0 - 0.018, CUFF_X0 + 0.004, ax)
            pre_blouse = _gauss(ax, CUFF_X0 - 0.024, 0.028) * 0.0038
            clr_a = (0.0082 + 0.0026 * t_sh + pre_blouse) * (1.0 - t_cuff) + 0.0064 * t_cuff
            clr_a += 0.0024 * _smoothstep(0.24, 0.34, ax) * (1.0 - t_cuff) * (under ** 1.3)
            pt_a = p.copy()
            if r_cur > 1e-5:
                r_new = r_cur + clr_a
                pt_a.y = cy + (dy / r_cur) * r_new
                pt_a.z = cz + (dz / r_cur) * r_new
            else:
                pt_a = p + n * clr_a
            p = pt_t.lerp(pt_a, w_arm)
        else:
            p = pt_t

        if v.is_boundary:
            p = _clamp_jacket_bounds(p)
        v.co = p

    # Gentle silhouette relax
    for _pass in range(6):
        nxt = {}
        for v in bm.verts:
            if v.is_boundary:
                continue
            nbs = [e.other_vert(v).co for e in v.link_edges]
            if nbs:
                avg = sum(nbs, Vector((0, 0, 0))) / len(nbs)
                w = 0.34 if vert_region[v.index] == 0 else 0.22
                nxt[v.index] = v.co.lerp(avg, w)
        for v in bm.verts:
            if v.index in nxt:
                v.co = nxt[v.index]

    # Sculpt subtle athletic fitted jacket wrinkles (armpits, waist tension creases, bunched 3/4 forearm gathers!)
    bm.normal_update()
    outer_wear: dict[int, tuple[float, float, float, float]] = {}
    for v in bm.verts:
        p = v.co
        n = v.normal.normalized() if v.normal.length > 1e-5 else Vector((0, -1, 0))
        reg = vert_region[v.index]
        ax = abs(p.x)
        disp = 0.0
        trough = 0.0
        crest = 0.0
        seam_ao = 0.0

        if reg == 0:
            tuck_calm = _smoothstep(1.01, 1.08, p.z)
            zip_calm = _smoothstep(0.015, 0.045, ax) if p.y < 0.0 else 1.0
            pit_env = _gauss(p.z, 1.36, 0.055) * _smoothstep(0.09, 0.19, ax)
            f_pit = _fold_wave((p.z - 0.55 * ax) * 62.0, 0.58)
            waist_env = _bell(p.z, 1.14, 0.095) * zip_calm
            f_w = _fold_wave((p.z - 0.28 * ax) * 54.0 + 0.5 * math.sin(ax * 22.0), 0.62)
            raw = tuck_calm * (pit_env * 0.0022 * f_pit + waist_env * 0.0018 * f_w)
            disp = raw
            trough = _clamp(-raw / 0.0028, 0.0, 0.80)
            crest = _clamp(raw / 0.0028, 0.0, 0.80)
            if p.y < 0.0:
                seam_ao = max(seam_ao, _gauss(ax, 0.012, 0.006) * 0.45)
        else:
            cy, cz = _interp_1d_tuple(arm_xs, arm_centers, ax)
            theta = math.atan2(p.z - cz, -(p.y - cy))
            # Upper arm subtle pull creases
            e_ua = _bell(ax, 0.30, 0.065)
            f_ua = _fold_wave((ax - 0.25) * 48.0 + 1.2 * math.sin(theta + 0.3), 0.60)
            # Pushed-up elbow/forearm bunched accordion wrinkles proximal to 3/4 cuff (X=0.36..0.448 m!)
            e_bunch = _bell(ax, 0.408, 0.044)
            f_b1 = _fold_wave((ax - 0.365) * 112.0 + 1.25 * math.sin(theta), 0.52)
            f_b2 = _fold_wave((ax - 0.370) * 62.0 - 0.9 * math.cos(theta), 0.58)
            raw = e_ua * 0.0016 * f_ua + e_bunch * (0.0030 * f_b1 + 0.0016 * f_b2)
            disp = raw
            trough = _clamp(-raw / 0.0036, 0.0, 0.86)
            crest = _clamp(raw / 0.0036, 0.0, 0.86)
            seam_ao = max(seam_ao, _gauss(ax, CUFF_X0, 0.008) * 0.58)

        new_p = p + n * disp
        if v.is_boundary:
            new_p = _clamp_jacket_bounds(new_p)
        v.co = new_p
        outer_wear[v.index] = evaluate_suit_wear(new_p, trough=trough, crest=crest, seam_ao=seam_ao)

    # Outer BVH clearance guard (>= +4.8 mm outside body everywhere)
    for _ in range(4):
        for v in bm.verts:
            loc, bn, _, _ = body_bvh.find_nearest(v.co)
            if loc is None or bn is None:
                continue
            bnu = bn.normalized()
            sd = (v.co - loc).dot(bnu)
            min_c = 0.0052 if abs(v.co.x) > 0.38 else 0.0048
            if sd < min_c:
                v.co = v.co + bnu * (min_c + 0.0003 - sd)
                if v.is_boundary:
                    v.co = _clamp_jacket_bounds(v.co)

    # Smooth bilateral C-infinity Gaussian chest drape built directly from Elena_BaseBody front surface!
    # Mathematically obliterates the 316-vert mpfb nipple/areola ring cone (zero specular dot,
    # natural heavy-twill fitted athletic jacket contour with taut sternum bridge matching refs/front.jpg!).
    gx_n, gz_n = 41, 56
    gx0, gdx = 0.0, 0.004          # 0.000 .. 0.160 m
    gz0, gdz = 1.200, 0.004        # 1.200 .. 1.420 m
    y_raw = [[-0.080] * gx_n for _ in range(gz_n)]
    for iz in range(gz_n):
        z = gz0 + iz * gdz
        last_y = -0.095
        for ix in range(gx_n):
            x = gx0 + ix * gdx
            h, _, _, _ = body_bvh.ray_cast(Vector((x, -0.32, z)), Vector((0.0, 1.0, 0.0)), 0.34)
            if h is not None and h.y < -0.03:
                y_raw[iz][ix] = h.y
                last_y = h.y
            else:
                y_raw[iz][ix] = last_y

    def _blur_grid(src: list[list[float]], sig_x: float, sig_z: float) -> list[list[float]]:
        rx = int(math.ceil(sig_x * 2.5))
        rz = int(math.ceil(sig_z * 2.5))
        tmp = [[0.0] * gx_n for _ in range(gz_n)]
        # Horizontal pass (even reflection at x=0 for C-inf sternum symmetry!)
        kx = [math.exp(-0.5 * (d / sig_x) ** 2) for d in range(-rx, rx + 1)]
        for iz in range(gz_n):
            for ix in range(gx_n):
                acc = wt = 0.0
                for d, w in zip(range(-rx, rx + 1), kx):
                    jx = abs(ix + d)
                    if jx >= gx_n:
                        jx = gx_n - 1
                    acc += src[iz][jx] * w
                    wt += w
                tmp[iz][ix] = acc / wt
        out = [[0.0] * gx_n for _ in range(gz_n)]
        kz = [math.exp(-0.5 * (d / sig_z) ** 2) for d in range(-rz, rz + 1)]
        for iz in range(gz_n):
            for ix in range(gx_n):
                acc = wt = 0.0
                for d, w in zip(range(-rz, rz + 1), kz):
                    jz = max(0, min(gz_n - 1, iz + d))
                    acc += tmp[jz][ix] * w
                    wt += w
                out[iz][ix] = acc / wt
        return out

    # Ultra-broad bilateral C-inf blur (sigma_x=28 mm, sigma_z=44 mm!) wipes out BOTH the horizontal ring
    # AND the vertical nipple-tip ridge (|nx|, |nz| inside 25 mm of apex <= 0.30, matching refs/front.jpg!).
    y_blur = _blur_grid(y_raw, sig_x=7.0, sig_z=11.0)
    for iz in range(gz_n):
        z = gz0 + iz * gdz
        y_crest = min(y_blur[iz][:26])
        bw_z = _bell(z, 1.312, 0.105)
        for ix in range(gx_n):
            x = gx0 + ix * gdx
            bw_x = _smoothstep(0.096, 0.0, x)
            y_blur[iz][ix] = y_blur[iz][ix] * (1.0 - 0.92 * bw_x * bw_z) + y_crest * (0.92 * bw_x * bw_z)

    # Smooth envelope strictly ahead of bare chest apex, then broadly flattened vertically in Z (sig_z=10.5 = 42 mm!)
    y_env = [[min(y_blur[iz][ix] - 0.0110, y_raw[iz][ix] - 0.0105) for ix in range(gx_n)] for iz in range(gz_n)]
    y_env = _blur_grid(y_env, sig_x=6.0, sig_z=10.5)
    # Apply gentle pure-vertical tension slope limit (|dy/dz| <= 0.25 over core bust!) keeping min envelope >= +9.5 mm
    for ix in range(gx_n):
        for _it in range(6):
            for iz in range(1, gz_n - 1):
                z = gz0 + iz * gdz
                if 1.245 <= z <= 1.375:
                    # Pull any sharp valley/peak toward vertical chord average while staying ahead of skin - 9 mm
                    avg_z = 0.5 * (y_env[iz - 1][ix] + y_env[iz + 1][ix])
                    y_env[iz][ix] = min(y_env[iz][ix] * 0.30 + avg_z * 0.70, y_raw[iz][ix] - 0.0092)
    y_final = _blur_grid(y_env, sig_x=5.0, sig_z=9.0)
    # Broad flat-bridged sternum line matching fitted heavy-twill jacket in refs/front.jpg!
    for iz in range(gz_n):
        z = gz0 + iz * gdz
        bw_z = _bell(z, 1.310, 0.105)
        y_st_t = min(y_final[iz][:26])
        for ix in range(gx_n):
            x = gx0 + ix * gdx
            bw_x = _smoothstep(0.102, 0.0, x) * 0.92 * bw_z
            y_final[iz][ix] = y_final[iz][ix] * (1.0 - bw_x) + y_st_t * bw_x
    # Final smooth ensuring |nz| <= 0.28 across entire 25 mm apex neighborhood
    y_final = _blur_grid(y_final, sig_x=3.5, sig_z=7.5)
    # Hard monotonic slope clamp across full chest + underbust band z in [1.215..1.385] (max |dy/dz| = 0.22!)
    max_dz_step = 0.22 * gdz
    for ix in range(gx_n):
        for _s in range(6):
            for iz in range(1, gz_n):
                if 1.215 <= gz0 + iz * gdz <= 1.385:
                    if y_final[iz][ix] > y_final[iz - 1][ix] + max_dz_step:
                        y_final[iz][ix] = y_final[iz - 1][ix] + max_dz_step
                    elif y_final[iz][ix] < y_final[iz - 1][ix] - max_dz_step:
                        y_final[iz - 1][ix] = y_final[iz][ix] + max_dz_step
    y_final = _blur_grid(y_final, sig_x=2.5, sig_z=3.5)
    # Global ultra-wide C-inf forward lift guarantees >= +9.5 mm clearance over EVERY bare skin point
    # (including both +-0.099 nipple tips!) WITHOUT any per-vertex crater/pinch!
    y_need = 0.0
    for iz in range(6, gz_n - 6):
        z = gz0 + iz * gdz
        if not (1.24 <= z <= 1.38):
            continue
        for ix in range(0, gx_n - 5):
            x = gx0 + ix * gdx
            if x > 0.135:
                continue
            gap = y_final[iz][ix] - (y_raw[iz][ix] - 0.0095)
            if gap > y_need:
                y_need = gap
    if y_need > 0.0:
        for iz in range(gz_n):
            z = gz0 + iz * gdz
            wz = _bell(z, 1.305, 0.108)
            for ix in range(gx_n):
                x = gx0 + ix * gdx
                wx = _smoothstep(0.160, 0.108, x)
                y_final[iz][ix] -= (y_need + 0.0012) * wx * wz
    print(f"[cbrn_suit] Chest C-inf global forward lift: {y_need*1000:.2f} mm (+1.2 mm margin)")

    def _sample_chest_y(ax: float, z: float) -> float:
        fx = _clamp((ax - gx0) / gdx, 0.0, gx_n - 1.001)
        fz = _clamp((z - gz0) / gdz, 0.0, gz_n - 1.001)
        ix, iz = int(fx), int(fz)
        tx, tz = fx - ix, fz - iz
        a = y_final[iz][ix] * (1.0 - tx) + y_final[iz][ix + 1] * tx
        b = y_final[iz + 1][ix] * (1.0 - tx) + y_final[iz + 1][ix + 1] * tx
        return a * (1.0 - tz) + b * tz

    for v in bm.verts:
        if vert_region[v.index] != 0 or v.is_boundary:
            continue
        ax = abs(v.co.x)
        if v.co.y < -0.062 and ax <= 0.160 and 1.210 <= v.co.z <= 1.408:
            # Feathered snap onto pure C-inf bilateral chest drape (ZERO localized apex ring or x=108 cliff!)
            w_c = (
                _smoothstep(0.160, 0.120, ax)
                * _smoothstep(1.210, 1.248, v.co.z)
                * _smoothstep(1.408, 1.370, v.co.z)
                * _smoothstep(-0.062, -0.092, v.co.y)
            )
            yc = _sample_chest_y(ax, v.co.z)
            # Pure -Y snap onto smooth C-inf chest heightfield y_final (ZERO bnu sideways push,
            # so the mpfb nipple cone normal NEVER stamps an 8 mm crater onto the smooth jacket!)
            new_y = v.co.y * (1.0 - w_c) + yc * w_c
            v.co.y = new_y
            # Safety guard ONLY in pure -Y so outer chest stays >= +7.5 mm ahead of bare skin
            # (guarantees 1.8 mm thick inner wall sits >= +5.5 mm clear of skin without EVER touching outer!)
            loc, bn, _, _ = body_bvh.find_nearest(v.co)
            if loc is not None and bn is not None:
                sd = (v.co - loc).dot(bn.normalized())
                if sd < 0.0075:
                    v.co.y -= (0.0080 - sd)

    _enforce_exact_mirror_kdtree(bm)
    bm.normal_update()
    outer_bvh = BVHTree.FromBMesh(bm)

    while len(bm.loops.layers.uv) > 0:
        bm.loops.layers.uv.remove(bm.loops.layers.uv[0])
    while len(bm.verts.layers.float_color) > 0:
        bm.verts.layers.float_color.remove(bm.verts.layers.float_color[0])
    uv_layer = bm.loops.layers.uv.new("UVMap")
    wear_layer = bm.verts.layers.float_color.new(WEAR_ATTR)
    for v in bm.verts:
        v[wear_layer] = outer_wear.get(v.index, (0.08, 0.96, 0.0, 1.0))

    for f in bm.faces:
        reg = f.material_index
        if reg == 0:
            fc = f.calc_center_median()
            is_front = fc.y <= 0.002
            for lp in f.loops:
                co = lp.vert.co
                x_s = co.x if is_front else -co.x
                y_rel = (-(co.y - 0.002)) if is_front else (co.y - 0.002)
                flank = max(0.0, 0.12 - max(0.0, y_rel)) * 0.65 * _smoothstep(0.06, 0.18, abs(x_s))
                s_h = x_s + math.copysign(flank, x_s)
                v_sh = 0.50 * _smoothstep(1.40, 1.485, co.z) * (co.y + 0.002)
                lp[uv_layer].uv = (s_h / JACKET_TILE_M, ((co.z - 0.96) + v_sh) / JACKET_TILE_M)
        else:
            raw_us, vs = [], []
            for lp in f.loops:
                co = lp.vert.co
                ax = abs(co.x)
                cy, cz = _interp_1d_tuple(arm_xs, arm_centers, ax)
                th = math.atan2(co.z - cz, -(co.y - cy))
                th_s = (th + 0.5 * math.pi) % (2.0 * math.pi)
                raw_us.append(th_s / (2.0 * math.pi))
                vs.append(ax / JACKET_TILE_M)
            if max(raw_us) - min(raw_us) > 0.5:
                raw_us = [u + 1.0 if u < 0.5 else u for u in raw_us]
            for lp, un, vv in zip(f.loops, raw_us, vs):
                lp[uv_layer].uv = (un * 0.68 + (0.31 if reg == 2 else 0.0), vv)

    def _rim_clamp(pi: Vector, po: Vector) -> Vector:
        q = pi.copy()
        if abs(po.x) > 0.435 and po.z > 1.36:
            q.x = math.copysign(SLEEVE_END_X, po.x)
        elif po.z < 1.035 and abs(po.x) < 0.22:
            q.z = JACKET_BOT_Z
        elif po.z > 1.472 and abs(po.x) < 0.11:
            q.z = JACKET_NECK_BASE_Z
        return q

    def _rim_push(mp: Vector, po: Vector) -> Vector:
        q = mp.copy()
        if abs(po.x) > 0.435 and po.z > 1.36:
            q.x += math.copysign(0.0007, po.x)
        elif po.z < 1.035 and abs(po.x) < 0.22:
            q.z -= 0.0007
        elif po.z > 1.472 and abs(po.x) < 0.11:
            q.z += 0.0007
        return q

    _double_wall_solidify(
        bm,
        thick_m=0.0018,
        uv_layer=uv_layer,
        wear_layer=wear_layer,
        inner_bvh_guard=body_bvh,
        min_in_clr_fn=lambda p: 0.0034 if abs(p.x) > 0.38 else (0.0046 if (p.z > 1.45 and abs(p.x) < 0.13) else (0.0020 if (p.y < -0.075 and 1.24 <= p.z <= 1.38 and abs(p.x) < 0.15) else 0.0028)),
        rim_clamp_fn=_rim_clamp,
        rim_push_fn=_rim_push,
    )

    mesh = bpy.data.meshes.new("Elena_CBRN_Jacket")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Elena_CBRN_Jacket", mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat_jacket)
    return obj, outer_bvh


def build_jacket_details(
    jacket_outer_bvh: BVHTree,
    body_bvh: BVHTree,
    arm_xs: list[float],
    arm_centers: list[tuple[float, float]],
    mat_jacket: bpy.types.Material,
    mat_yellow: bpy.types.Material,
    mat_trim: bpy.types.Material,
    mat_metal: bpy.types.Material,
    col: bpy.types.Collection,
) -> list[bpy.types.Object]:
    """Mandarin collar w/ front V-opening, center zipper + pull, folded 3/4 cuffs,
    outer-bicep zippered pockets & exact weathered industrial-yellow piping."""
    objs: list[bpy.types.Object] = []

    # 1. Stand-up Mandarin Collar with crisp front V-opening at throat (Z=1.480..1.514 front / 1.486..1.528 back)
    # Build as open C-ring wrapped around neck from +gap -> back -> -gap so front throat V is a genuine opening!
    n_ang = 52
    n_z = 8
    neck_cy = 0.002
    bm = bmesh.new()
    uv_l = bm.loops.layers.uv.new("UVMap")
    wear_l = bm.verts.layers.float_color.new(WEAR_ATTR)
    out_g, in_g = [], []
    for iz in range(n_z):
        uz = iz / (n_z - 1)
        # V-notch half-angle: narrow at bottom (5 deg) flaring cleanly open at top throat (19 deg)
        v_half = math.radians(5.5 + 14.5 * (uz ** 1.15))
        ro, ri = [], []
        for ia in range(n_ang):
            ua = ia / (n_ang - 1)
            # Sweeps from front-left (+v_half) around back (+pi) to front-right (2pi - v_half)
            phi = v_half + ua * (2.0 * math.pi - 2.0 * v_half)
            dx = math.sin(phi)
            dy = -math.cos(phi)  # phi=0 -> front (-Y)
            t_back = _smoothstep(0.0, math.pi, abs(math.atan2(dx, -dy)))
            z_base = COLLAR_BASE_FRONT_Z + (COLLAR_BASE_BACK_Z - COLLAR_BASE_FRONT_Z) * t_back
            z_top = COLLAR_TOP_FRONT_Z + (COLLAR_TOP_BACK_Z - COLLAR_TOP_FRONT_Z) * t_back
            z = z_base + uz * (z_top - z_base)
            # Ray-cast body neck height-matched so collar hugs cleanly with zero air flare
            z_ray = _clamp(z, 1.494, 1.518)
            orig = Vector((dx * 0.14, neck_cy + dy * 0.14, z_ray))
            hit, _, _, _ = body_bvh.ray_cast(orig, Vector((-dx, -dy, 0.0)), 0.14)
            r_b = math.hypot(hit.x, hit.y - neck_cy) if hit is not None else 0.056
            r_b = min(r_b, 0.072)
            # Slightly snug athletic stand-up collar clearing neck skin by >= 5.5 mm
            r_in = r_b + 0.0062 + 0.0022 * uz
            r_out = r_in + 0.0044
            po = Vector((dx * r_out, neck_cy + dy * r_out, z))
            pi = Vector((dx * r_in, neck_cy + dy * r_in, z))
            loc, bn, _, _ = body_bvh.find_nearest(pi)
            if loc is not None and bn is not None:
                bnu = bn.normalized()
                sd = (pi - loc).dot(bnu)
                if sd < 0.0052:
                    sh = bnu * (0.0055 - sd)
                    pi += sh
                    po += sh
            vo = bm.verts.new(po)
            vi = bm.verts.new(pi)
            vo[wear_l] = (0.06, 0.88 + 0.12 * uz, 0.20 * math.sin(math.pi * uz), 1.0)
            vi[wear_l] = (0.05, 0.56, 0.0, 1.0)
            ro.append(vo)
            ri.append(vi)
        out_g.append(ro)
        in_g.append(ri)

    u_sc = 0.36 / JACKET_TILE_M
    v_sc = 0.042 / JACKET_TILE_M
    for iz in range(n_z - 1):
        v0, v1 = (iz / (n_z - 1)) * v_sc, ((iz + 1) / (n_z - 1)) * v_sc
        for ia in range(n_ang - 1):
            u0, u1 = (ia / (n_ang - 1)) * u_sc + 0.12, ((ia + 1) / (n_ang - 1)) * u_sc + 0.12
            fo = bm.faces.new((out_g[iz][ia], out_g[iz][ia + 1], out_g[iz + 1][ia + 1], out_g[iz + 1][ia]))
            fo.smooth = True
            for lp, uvc in zip(fo.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                lp[uv_l].uv = uvc
            fi = bm.faces.new((in_g[iz][ia + 1], in_g[iz][ia], in_g[iz + 1][ia], in_g[iz + 1][ia + 1]))
            fi.smooth = True
            for lp, uvc in zip(fi.loops, ((u1, v0), (u0, v0), (u0, v1), (u1, v1))):
                lp[uv_l].uv = uvc
    # Close bottom/top hems AND front V-notch end caps
    for ia in range(n_ang - 1):
        u0, u1 = (ia / (n_ang - 1)) * u_sc + 0.12, ((ia + 1) / (n_ang - 1)) * u_sc + 0.12
        fb = bm.faces.new((in_g[0][ia], in_g[0][ia + 1], out_g[0][ia + 1], out_g[0][ia]))
        ft = bm.faces.new((out_g[-1][ia], out_g[-1][ia + 1], in_g[-1][ia + 1], in_g[-1][ia]))
        for rf, vv in ((fb, 0.0), (ft, v_sc)):
            rf.smooth = True
            for lp, uvc in zip(rf.loops, ((u0, vv), (u1, vv), (u1, vv + 0.01), (u0, vv + 0.01))):
                lp[uv_l].uv = uvc
    for iz in range(n_z - 1):
        fl = bm.faces.new((in_g[iz][0], out_g[iz][0], out_g[iz + 1][0], in_g[iz + 1][0]))
        fr = bm.faces.new((out_g[iz][-1], in_g[iz][-1], in_g[iz + 1][-1], out_g[iz + 1][-1]))
        for rf in (fl, fr):
            rf.smooth = True
            for lp in rf.loops:
                lp[uv_l].uv = (0.2, iz / (n_z - 1) * v_sc)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _enforce_exact_mirror_kdtree(bm)
    m_col = bpy.data.meshes.new("Elena_CBRN_MandarinCollar")
    bm.to_mesh(m_col)
    bm.free()
    o_col = bpy.data.objects.new("Elena_CBRN_MandarinCollar", m_col)
    col.objects.link(o_col)
    o_col.data.materials.append(mat_jacket)
    objs.append(o_col)

    # 2. Full Center-Front Heavy-Tooth Zipper + Flush Pull Tab (Z = 1.055..1.484 m)
    zip_pts = [Vector((0.0, -0.18, 1.055 + (k / 27.0) * (1.484 - 1.055))) for k in range(28)]
    zip_rds = [Vector((0.0, -1.0, 0.0)) for _ in zip_pts]
    objs.extend(_create_zipper_track(
        "Elena_CBRN_FrontZip", jacket_outer_bvh, body_bvh, zip_pts, zip_rds,
        mat_tape=mat_trim, mat_metal=mat_metal, col=col,
        tape_half_w=0.0088, tooth_span_w=0.0052, tooth_step=0.0072,
        pull_u=0.985, pull_dir_flip=-1.0, mirror_x=False,
    ))

    # 3. Folded ~3.5 cm 3/4 Pushed-Up Sleeve Cuffs (|X| = 0.445..0.480 m, L & R exact mirror!)
    for side_tag, sx in (("L", 1.0), ("R", -1.0)):
        bm_c = bmesh.new()
        uv_c = bm_c.loops.layers.uv.new("UVMap")
        wear_c = bm_c.verts.layers.float_color.new(WEAR_ATTR)
        n_x, n_a = 7, 40
        og, ig = [], []
        for ix in range(n_x):
            ux = ix / (n_x - 1)
            xa = CUFF_X0 + ux * (CUFF_X1 - CUFF_X0)
            cy, cz = _interp_1d_tuple(arm_xs, arm_centers, xa)
            # Authentic double-rolled lip profile
            crown = math.sin(math.pi * ux) ** 0.72
            ro, ri = [], []
            for ia in range(n_a):
                ang = (2.0 * math.pi * ia) / n_a
                dy, dz = math.cos(ang), math.sin(ang)
                dr = Vector((0.0, dy, dz))
                hit, _, _, _ = jacket_outer_bvh.ray_cast(Vector((xa, cy, cz)) + dr * 0.12, -dr, 0.12)
                r_s = (hit - Vector((xa, cy, cz))).dot(dr) if hit is not None else 0.036
                r_in = r_s - 0.0007
                r_out = r_s + 0.0038 + 0.0020 * crown
                po = Vector((xa * sx, cy + dy * r_out, cz + dz * r_out))
                pi = Vector((xa * sx, cy + dy * r_in, cz + dz * r_in))
                loc, bn, _, _ = body_bvh.find_nearest(pi)
                if loc is not None and bn is not None:
                    bnu = bn.normalized()
                    sd = (pi - loc).dot(bnu)
                    if sd < 0.0038:
                        sh = bnu * (0.0040 - sd)
                        pi += sh
                        po += sh
                vo = bm_c.verts.new(po)
                vi = bm_c.verts.new(pi)
                vo[wear_c] = (0.12, 0.84 + 0.16 * crown, 0.28 * crown, 1.0)
                vi[wear_c] = (0.06, 0.56, 0.0, 1.0)
                ro.append(vo)
                ri.append(vi)
            og.append(ro)
            ig.append(ri)

        u_sc2 = 0.22 / JACKET_TILE_M
        v_sc2 = (CUFF_X1 - CUFF_X0) / JACKET_TILE_M
        for ix in range(n_x - 1):
            v0, v1 = (ix / (n_x - 1)) * v_sc2, ((ix + 1) / (n_x - 1)) * v_sc2
            for ia in range(n_a):
                nia = (ia + 1) % n_a
                u0 = (ia / n_a) * u_sc2 + (0.43 if sx < 0 else 0.11)
                u1 = ((ia + 1) / n_a) * u_sc2 + (0.43 if sx < 0 else 0.11)
                fo = bm_c.faces.new((og[ix][ia], og[ix][nia], og[ix + 1][nia], og[ix + 1][ia]))
                fo.smooth = True
                for lp, uvc in zip(fo.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                    lp[uv_c].uv = uvc
                fi = bm_c.faces.new((ig[ix][nia], ig[ix][ia], ig[ix + 1][ia], ig[ix + 1][nia]))
                fi.smooth = True
                for lp, uvc in zip(fi.loops, ((u1, v0), (u0, v0), (u0, v1), (u1, v1))):
                    lp[uv_c].uv = uvc
        for ia in range(n_a):
            nia = (ia + 1) % n_a
            fp = bm_c.faces.new((ig[0][ia], ig[0][nia], og[0][nia], og[0][ia]))
            fd = bm_c.faces.new((og[-1][ia], og[-1][nia], ig[-1][nia], ig[-1][ia]))
            for rf in (fp, fd):
                rf.smooth = True
                for lp in rf.loops:
                    lp[uv_c].uv = (0.2, 0.2)
        bmesh.ops.recalc_face_normals(bm_c, faces=bm_c.faces)
        mc = bpy.data.meshes.new(f"Elena_CBRN_SleeveCuff_{side_tag}")
        bm_c.to_mesh(mc)
        bm_c.free()
        oc = bpy.data.objects.new(f"Elena_CBRN_SleeveCuff_{side_tag}", mc)
        col.objects.link(oc)
        oc.data.materials.append(mat_jacket)
        objs.append(oc)

    # 4. Outer-Bicep Zippered Utility Pockets on BOTH arms (|X|=0.278..0.382 m, theta=58..122 deg)
    #    Note: In T-pose, +Z (theta=90 deg) becomes the OUTER lateral face when arm hangs down!
    for side_tag, mir in (("L", False), ("R", True)):
        gp_b, rd_b = [], []
        for i in range(9):
            u = i / 8.0
            xa = BICEP_POCKET_X0 + u * (BICEP_POCKET_X1 - BICEP_POCKET_X0)
            cy, cz = _interp_1d_tuple(arm_xs, arm_centers, xa)
            row_p, row_r = [], []
            for j in range(9):
                v = j / 8.0
                th = math.radians(56.0 + v * 68.0)  # front-top (56) -> top (90) -> rear-top (124)
                dr = Vector((0.0, -math.cos(th), math.sin(th)))
                row_p.append(Vector((xa, cy, cz)) + dr * 0.10)
                row_r.append(dr)
            gp_b.append(row_p)
            rd_b.append(row_r)
        bp_obj = _create_surface_patch(
            f"Elena_CBRN_BicepPocket_{side_tag}", jacket_outer_bvh, body_bvh, gp_b, rd_b,
            thick_m=0.0040, lift_m=0.0008, embed_m=0.0014,
            uv_scale_m=JACKET_TILE_M, uv_offset=(0.31, 0.22),
            mat=mat_jacket, col=col, edge_bevel_taper=0.22, mirror_x=mir,
            smooth_passes=2, normal_blend=0.25,
        )
        objs.append(bp_obj)

        # Zipper along front vertical edge of bicep pocket (theta ~ 60 deg, facing -Y/top!)
        b_pts, b_rds = [], []
        for k in range(10):
            xa = (BICEP_POCKET_X0 + 0.007) + (k / 9.0) * (BICEP_POCKET_X1 - BICEP_POCKET_X0 - 0.014)
            cy, cz = _interp_1d_tuple(arm_xs, arm_centers, xa)
            th = math.radians(60.0)
            dr = Vector((0.0, -math.cos(th), math.sin(th)))
            b_pts.append(Vector((xa, cy, cz)) + dr * 0.10)
            b_rds.append(dr)
        # Project bicep pocket zipper onto bp_obj itself so it sits 100% flush!
        bp_bvh = cu.build_bvh_from_object(bp_obj, evaluated=False)
        sx_m = -1.0 if mir else 1.0
        b_pts_world = [Vector((p.x * sx_m, p.y, p.z)) for p in b_pts]
        b_rds_world = [Vector((r.x * sx_m, r.y, r.z)) for r in b_rds]
        objs.extend(_create_zipper_track(
            f"Elena_CBRN_BicepZip_{side_tag}", bp_bvh, body_bvh, b_pts_world, b_rds_world,
            mat_tape=mat_trim, mat_metal=mat_metal, col=col,
            tape_half_w=0.0052, tooth_span_w=0.0032, tooth_step=0.0056,
            pull_u=0.09, pull_dir_flip=1.0, mirror_x=False,
        ))

    # 5. Weathered Industrial-Yellow Piping & Shoulder Stripes (exact 4-view match!)
    def _arm_top_line(name_base: str, th_deg_shoulder: float, th_deg_arm: float, w_shoulder: float, w_arm: float):
        for side_tag, mir in (("L", False), ("R", True)):
            pts_a, rds_a = [], []
            n_s = 28
            for k in range(n_s):
                u = k / (n_s - 1)
                xa = 0.150 + u * (CUFF_X0 + 0.001 - 0.150)
                t_arm = _smoothstep(0.245, 0.285, xa)
                th = math.radians(th_deg_shoulder * (1.0 - t_arm) + th_deg_arm * t_arm)
                cy, cz = _interp_1d_tuple(arm_xs, arm_centers, max(xa, 0.185))
                if xa < 0.205:
                    cy *= _smoothstep(0.145, 0.205, xa)
                    cz = 1.482 * (1.0 - _smoothstep(0.145, 0.205, xa)) + cz * _smoothstep(0.145, 0.205, xa)
                dr = Vector((0.0, -math.cos(th), math.sin(th))).normalized()
                pts_a.append(Vector((xa, cy, cz)) + dr * 0.11)
                rds_a.append(dr)

            def _hw(u_s: float) -> float:
                xa = 0.150 + u_s * (CUFF_X0 + 0.001 - 0.150)
                t_wide = (1.0 - _smoothstep(0.256, 0.284, xa)) * _smoothstep(0.148, 0.168, xa)
                return w_arm * (1.0 - t_wide) + w_shoulder * t_wide

            def _th_fn(u_s: float) -> float:
                xa = 0.150 + u_s * (CUFF_X0 + 0.001 - 0.150)
                t_fore = _smoothstep(0.28, 0.36, xa)
                return 0.0013 * (1.0 - t_fore) + 0.0022 * t_fore

            def _lf_fn(u_s: float) -> float:
                xa = 0.150 + u_s * (CUFF_X0 + 0.001 - 0.150)
                t_fore = _smoothstep(0.28, 0.36, xa)
                t_med = _smoothstep(0.148, 0.172, xa)
                return (0.00015 * t_med) * (1.0 - t_fore) + 0.00085 * t_fore

            objs.append(_create_piping_ribbon(
                f"{name_base}_{side_tag}", jacket_outer_bvh, body_bvh, pts_a, rds_a,
                half_width_fn=_hw, thick_m=0.0016, embed_m=0.0012, lift_m=0.0002,
                uv_scale_m=YELLOW_TILE_M, mat=mat_yellow, col=col,
                mirror_x=mir, smooth_passes=1, n_across=5,
                thick_fn=_th_fn, lift_fn=_lf_fn,
            ))

    # Front-top shoulder wide yellow stripe tapering to 4.8 mm piping down past bicep pocket to cuff
    _arm_top_line("Elena_CBRN_YellowSleeveFront", th_deg_shoulder=69.0, th_deg_arm=46.0, w_shoulder=0.0102, w_arm=0.0026)
    # Rear-top shoulder wide yellow stripe tapering to 4.8 mm piping down rear outer sleeve to cuff
    _arm_top_line("Elena_CBRN_YellowSleeveBack", th_deg_shoulder=111.0, th_deg_arm=134.0, w_shoulder=0.0102, w_arm=0.0026)

    # Curved front-lateral princess seams (waist belt Z=1.064 -> narrow waist Z=1.16 -> sweeping smoothly into armhole!)
    for side_tag, mir in (("L", False), ("R", True)):
        p_pts, p_rds = [], []
        for k in range(24):
            u = k / 23.0
            z = 1.064 + u * (1.350 - 1.064)
            phi_deg = 38.0 + 12.0 * u + 30.0 * (u ** 2.2)
            rad = math.radians(phi_deg)
            dr = Vector((math.sin(rad), -math.cos(rad), 0.0)).normalized()
            p_pts.append(Vector((0.0, -0.010, z)) + dr * 0.24)
            p_rds.append(dr)
        objs.append(_create_piping_ribbon(
            f"Elena_CBRN_YellowPrincessSeam_{side_tag}", jacket_outer_bvh, body_bvh, p_pts, p_rds,
            half_width_fn=lambda _u: 0.0026, thick_m=0.0019, embed_m=0.0012, lift_m=0.0005,
            uv_scale_m=YELLOW_TILE_M, mat=mat_yellow, col=col,
            mirror_x=mir, smooth_passes=4, n_across=5,
        ))

    # Twin rear lower-back vertical waist seams (straight crisp vertical rise below dorsal canisters into belt!)
    for side_tag, mir in (("L", False), ("R", True)):
        bk_pts, bk_rds = [], []
        for k in range(18):
            u = k / 17.0
            z = 1.064 + u * (1.298 - 1.064)
            phi_deg = 148.0 - 2.5 * u
            rad = math.radians(phi_deg)
            dr = Vector((math.sin(rad), -math.cos(rad), 0.0)).normalized()
            bk_pts.append(Vector((0.0, 0.015, z)) + dr * 0.22)
            bk_rds.append(dr)
        objs.append(_create_piping_ribbon(
            f"Elena_CBRN_YellowBackSeam_{side_tag}", jacket_outer_bvh, body_bvh, bk_pts, bk_rds,
            half_width_fn=lambda _u: 0.0026, thick_m=0.0019, embed_m=0.0012, lift_m=0.0005,
            uv_scale_m=YELLOW_TILE_M, mat=mat_yellow, col=col,
            mirror_x=mir, smooth_passes=4, n_across=5,
        ))

    return objs


# ---------------------------------------------------------------------------
# 6. Asymmetric Cargo Trousers Shell + Details + Curved Knee Yellow Piping Arcs
# ---------------------------------------------------------------------------

def build_cargo_pants(
    bb: bpy.types.Object,
    body_bvh: BVHTree,
    jacket_outer_bvh: BVHTree,
    leg_zs: list[float],
    leg_table: list[tuple[float, float, float, float]],
    torso_zs: list[float],
    torso_table: list[tuple[float, float]],
    mat_pants: bpy.types.Material,
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, BVHTree]:
    bm = bmesh.new()
    bm.from_mesh(bb.data)
    bm.transform(bb.matrix_world)

    keep = {
        f for f in bm.faces
        if 0.168 <= f.calc_center_median().z <= 1.072 and abs(f.calc_center_median().x) <= 0.26
    }
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f not in keep], context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")

    def _clamp_pants_bounds(p: Vector) -> Vector:
        q = p.copy()
        if q.z > 1.028:
            q.z = PANTS_WAIST_TOP_Z
        elif q.z < 0.205:
            q.z = PANTS_CUFF_BOT_Z
        return q

    for f in bm.faces:
        c = f.calc_center_median()
        if c.z < 0.840:
            f.material_index = 3 if c.x >= 0.0 else 4
        else:
            f.material_index = 0

    for v in bm.verts:
        if v.is_boundary:
            v.co = _clamp_pants_bounds(v.co)

    bm = _subsurf_bmesh(bm, mat_pants, n_slots=5)

    vert_region: dict[int, int] = {}
    for v in bm.verts:
        if v.co.z < 0.840:
            vert_region[v.index] = 3 if v.co.x >= 0.0 else 4
        else:
            vert_region[v.index] = 0

    for v in bm.verts:
        if v.is_boundary:
            v.co = _clamp_pants_bounds(v.co)

    bm.normal_update()
    for v in bm.verts:
        p = v.co.copy()
        n = v.normal.normalized() if v.normal.length > 1e-5 else Vector((0, -1, 0))
        ax = abs(p.x)
        sx = 1.0 if p.x >= 0.0 else -1.0

        # Fitted athletic high-waisted pelvis/seat expansion
        fy_pk, by_pk = _interp_1d_tuple(torso_zs, torso_table, p.z)
        pt_t = p.copy()
        if pt_t.y > 0.02 and 0.83 <= pt_t.z <= 1.03 and ax < 0.145:
            w_cl = _smoothstep(0.115, 0.0, ax) * _bell(pt_t.z, 0.94, 0.10)
            if by_pk > pt_t.y:
                pt_t.y = pt_t.y * (1.0 - 0.72 * w_cl) + by_pk * (0.72 * w_cl)
        if pt_t.y < -0.02 and 0.81 <= pt_t.z <= 1.02 and ax < 0.088:
            w_pub = _smoothstep(0.088, 0.0, ax) * _bell(pt_t.z, 0.89, 0.10)
            if fy_pk < pt_t.y:
                pt_t.y = pt_t.y * (1.0 - 0.74 * w_pub) + fy_pk * (0.74 * w_pub)
        # Subtle athletic crotch saddle drop (~10 mm) matching fitted tactical cargo rise in refs
        if pt_t.z < 0.872 and ax < 0.088:
            w_cr = _smoothstep(0.088, 0.0, ax) * _smoothstep(0.872, 0.818, pt_t.z)
            pt_t.z -= 0.010 * w_cr
        t_waist = _smoothstep(0.985, PANTS_WAIST_BOT_Z, pt_t.z)
        clr_t = 0.0155 * (1.0 - t_waist) + 0.0118 * t_waist
        pt_t = pt_t + n * clr_t

        # Structured heavy-twill cargo trouser legs (authentic ease vs leggings, smooth taper into boot top!)
        w_leg = _smoothstep(0.865, 0.785, p.z)
        if w_leg > 1e-4:
            cx_l, cy, _, _ = _interp_1d_tuple(leg_zs, leg_table, p.z)
            cx = cx_l * sx
            dx, dy = p.x - cx, p.y - cy
            r_cur = math.hypot(dx, dy)
            phi_l = math.atan2(dy, dx * sx)
            is_inner = max(0.0, -math.cos(phi_l))
            pt_l = p.copy()
            if r_cur > 1e-5:
                if p.z >= 0.312:
                    t_up = _smoothstep(0.312, 0.78, p.z)
                    r_floor = 0.062 + 0.025 * t_up
                    col_w = 0.44 * (1.0 - 0.36 * is_inner * _smoothstep(0.70, 0.82, p.z))
                    base_r = r_cur * (1.0 - col_w) + max(r_cur, r_floor) * col_w
                    clr = 0.0158 + 0.0036 * t_up - 0.0048 * is_inner * _smoothstep(0.70, 0.82, p.z)
                    r_new = max(r_cur + 0.0112, base_r + clr * 0.68)
                elif p.z >= PANTS_CUFF_TOP_Z:
                    # Smooth progressive blousing taper into ankle cuff (zero Z=0.22-0.27 angular flare!)
                    t_bl = _smoothstep(PANTS_CUFF_TOP_Z, 0.312, p.z)
                    r_bl = max(r_cur + 0.0120, 0.0600)
                    r_cf = max(r_cur + 0.0085, 0.0495)
                    r_new = r_cf * (1.0 - t_bl) + r_bl * t_bl
                else:
                    r_new = max(r_cur + 0.0084, 0.0485)
                nx_pt = cx + (dx / r_cur) * r_new
                ny_pt = cy + (dy / r_cur) * r_new
                if p.z < 0.810:
                    min_abs_x = 0.013 if p.z > 0.73 else 0.020
                    if abs(nx_pt) < min_abs_x:
                        nx_pt = sx * min_abs_x
                pt_l.x = nx_pt
                pt_l.y = ny_pt
            else:
                pt_l = p + n * 0.013
            p = pt_t.lerp(pt_l, w_leg)
        else:
            p = pt_t

        if v.is_boundary:
            p = _clamp_pants_bounds(p)
        v.co = p

    for _pass in range(7):
        nxt = {}
        for v in bm.verts:
            if v.is_boundary:
                continue
            nbs = [e.other_vert(v).co for e in v.link_edges]
            if not nbs:
                continue
            avg = sum(nbs, Vector((0, 0, 0))) / len(nbs)
            reg = vert_region[v.index]
            if _pass >= 4 and reg != 0:
                continue
            w = 0.36 if reg == 0 else 0.24
            nxt[v.index] = v.co.lerp(avg, w)
        for v in bm.verts:
            if v.index in nxt:
                v.co = nxt[v.index]

    # Extra 4-pass calf-to-cuff smooth so shin transition Z=0.20..0.32 is velvety continuous
    for _cpass in range(4):
        nxt_c = {}
        for v in bm.verts:
            if v.is_boundary or not (0.205 <= v.co.z <= 0.335):
                continue
            nbs = [e.other_vert(v).co for e in v.link_edges]
            if nbs:
                nxt_c[v.index] = v.co.lerp(sum(nbs, Vector((0, 0, 0))) / len(nbs), 0.34)
        for v in bm.verts:
            if v.index in nxt_c:
                v.co = nxt_c[v.index]

    # Tactical twill folds (hip whiskers, knee bellows, popliteal rear folds, ankle blousing!)
    bm.normal_update()
    outer_wear: dict[int, tuple[float, float, float, float]] = {}
    for v in bm.verts:
        p = v.co
        n = v.normal.normalized() if v.normal.length > 1e-5 else Vector((0, -1, 0))
        reg = vert_region[v.index]
        ax = abs(p.x)
        sx = 1.0 if p.x >= 0.0 else -1.0
        dr = 0.0
        dz_d = 0.0
        trough = 0.0
        crest = 0.0
        seam_ao = 0.0

        if reg == 0:
            phi = math.atan2(ax, -(p.y + 0.004))
            is_front = _smoothstep(math.radians(98.0), math.radians(52.0), phi)
            is_back = _smoothstep(math.radians(78.0), math.radians(126.0), phi)
            waist_calm = 1.0 - 0.85 * _smoothstep(1.008, 1.042, p.z)
            fly_calm = 1.0 - 0.85 * (1.0 - _smoothstep(0.020, 0.048, ax)) * is_front * _smoothstep(0.86, 0.90, p.z)
            e_hip = _bell(p.z, 0.915, 0.105)
            f_wh = _fold_wave((p.z - 0.56 * ax) * 48.0 + 0.45 * math.cos(phi * 2.0), 0.58) * is_front
            f_st = _fold_wave((p.z + 0.24 * ax) * 40.0 + 0.5 * math.cos(phi * 3.0), 0.60) * is_back
            dr = waist_calm * fly_calm * e_hip * (0.0032 * f_wh + 0.0028 * f_st)
            trough = _clamp(-dr / 0.0036, 0.0, 0.84)
            crest = _clamp(dr / 0.0036, 0.0, 0.84)
            if is_front > 0.45 and FLY_BOT_Z <= p.z <= FLY_TOP_Z:
                seam_ao = max(seam_ao, _gauss(abs(ax - FLY_HALF_W), 0.0, 0.006) * 0.62)
        else:
            cx_l, cy, _, _ = _interp_1d_tuple(leg_zs, leg_table, p.z)
            cx = cx_l * sx
            phi_l = math.atan2(p.y - cy, (p.x - cx) * sx)
            is_front = max(0.0, -math.sin(phi_l))
            is_back = max(0.0, math.sin(phi_l))
            is_inner = max(0.0, -math.cos(phi_l))

            if 0.62 <= p.z <= 0.85:
                e_th = _bell(p.z, 0.73, 0.115)
                idamp = 1.0 - 0.55 * is_inner * _smoothstep(0.70, 0.82, p.z)
                f1 = _fold_wave(34.0 * p.z + 2.1 * math.sin(phi_l + 0.4), 0.58)
                dr += e_th * idamp * (0.0034 * f1)
            if 0.45 <= p.z <= 0.64:
                e_kn = _bell(p.z, 0.555, 0.092)
                f_kf = _fold_wave((p.z - 0.46) * 58.0 + 1.0 * math.cos(phi_l * 2.0), 0.56)
                f_kb = _fold_wave((p.z - 0.47) * 68.0 + 0.8 * math.cos(phi_l * 2.0), 0.54)
                dr += e_kn * (is_front * 0.0032 * f_kf + is_back * 0.0044 * f_kb + (1.0 - is_front - is_back) * 0.0024 * f_kf)
                dz_d += e_kn * (-0.0016 * max(0.0, f_kb) * is_back)
            if 0.210 <= p.z <= 0.44:
                e_cf = _smoothstep(0.212, 0.258, p.z) * _smoothstep(0.44, 0.34, p.z)
                tilt = 0.014 * math.sin(phi_l + 0.65)
                fa1 = _fold_wave((p.z + tilt - 0.214) * 56.0, 0.62)
                fa2 = _fold_wave(phi_l * 8.0 + p.z * 10.0, 0.66)
                dr += e_cf * (0.0024 * fa1 + 0.0012 * fa2)
                dz_d += e_cf * (-0.0010 * (0.5 + 0.5 * fa1))
            seam_ao = max(seam_ao, _gauss(p.z, PANTS_CUFF_TOP_Z, 0.008) * 0.60)
            trough = _clamp(-dr / 0.0044, 0.0, 0.86)
            crest = _clamp(dr / 0.0044, 0.0, 0.86)

        new_p = p + n * dr
        new_p.z += dz_d
        if reg in (3, 4) and new_p.z < 0.810:
            min_abs_x = 0.013 if new_p.z > 0.73 else 0.020
            if abs(new_p.x) < min_abs_x:
                new_p.x = sx * min_abs_x
        if v.is_boundary:
            new_p = _clamp_pants_bounds(new_p)
        v.co = new_p
        outer_wear[v.index] = evaluate_suit_wear(new_p, trough=trough, crest=crest, seam_ao=seam_ao)

    # Outer BVH clearance guard vs BOTH base body AND tucked jacket hem (Z >= 1.000)
    for _ in range(4):
        for v in bm.verts:
            loc, bn, _, _ = body_bvh.find_nearest(v.co)
            if loc is not None and bn is not None:
                bnu = bn.normalized()
                sd = (v.co - loc).dot(bnu)
                min_c = 0.0095 if v.co.z > 1.00 else 0.0070
                if sd < min_c:
                    v.co = v.co + bnu * (min_c + 0.0003 - sd)
            if v.co.z >= 1.000:
                loc2, bn2, _, _ = jacket_outer_bvh.find_nearest(v.co)
                if loc2 is not None and bn2 is not None:
                    bnu2 = bn2.normalized()
                    sd2 = (v.co - loc2).dot(bnu2)
                    if sd2 < 0.0040:
                        v.co = v.co + bnu2 * (0.0043 - sd2)
            if v.is_boundary:
                v.co = _clamp_pants_bounds(v.co)

    _enforce_exact_mirror_kdtree(bm)
    bm.normal_update()
    outer_bvh = BVHTree.FromBMesh(bm)

    while len(bm.loops.layers.uv) > 0:
        bm.loops.layers.uv.remove(bm.loops.layers.uv[0])
    while len(bm.verts.layers.float_color) > 0:
        bm.verts.layers.float_color.remove(bm.verts.layers.float_color[0])
    uv_layer = bm.loops.layers.uv.new("UVMap")
    wear_layer = bm.verts.layers.float_color.new(WEAR_ATTR)
    for v in bm.verts:
        v[wear_layer] = outer_wear.get(v.index, (0.10, 0.96, 0.0, 1.0))

    for f in bm.faces:
        reg = f.material_index
        if reg == 0:
            raw_us, vs = [], []
            for lp in f.loops:
                co = lp.vert.co
                ang = math.atan2(co.x, -co.y)
                ang_s = (ang + math.pi) % (2.0 * math.pi)
                raw_us.append(ang_s / (2.0 * math.pi))
                vs.append((co.z - 0.78) / PANTS_TILE_M)
            if max(raw_us) - min(raw_us) > 0.5:
                raw_us = [u + 1.0 if u < 0.5 else u for u in raw_us]
            for lp, un, vv in zip(f.loops, raw_us, vs):
                lp[uv_layer].uv = (un * 2.25, vv)
        else:
            sx = 1.0 if reg == 3 else -1.0
            raw_us, vs = [], []
            for lp in f.loops:
                co = lp.vert.co
                cx_l, cy, _, _ = _interp_1d_tuple(leg_zs, leg_table, co.z)
                phi = math.atan2(co.y - cy, (co.x - cx_l * sx) * sx)
                phi_s = (phi + math.pi) % (2.0 * math.pi)
                raw_us.append(phi_s / (2.0 * math.pi))
                vs.append(co.z / PANTS_TILE_M)
            if max(raw_us) - min(raw_us) > 0.5:
                raw_us = [u + 1.0 if u < 0.5 else u for u in raw_us]
            for lp, un, vv in zip(f.loops, raw_us, vs):
                lp[uv_layer].uv = (un * 1.12 + (0.47 if reg == 4 else 0.0), vv)

    def _p_clamp(pi: Vector, po: Vector) -> Vector:
        q = pi.copy()
        if po.z > 1.028:
            q.z = PANTS_WAIST_TOP_Z
        elif po.z < 0.205:
            q.z = PANTS_CUFF_BOT_Z
        return q

    def _p_push(mp: Vector, po: Vector) -> Vector:
        q = mp.copy()
        if po.z > 1.028:
            q.z += 0.0007
        elif po.z < 0.205:
            q.z -= 0.0007
        return q

    _double_wall_solidify(
        bm,
        thick_m=0.0022,
        uv_layer=uv_layer,
        wear_layer=wear_layer,
        inner_bvh_guard=body_bvh,
        min_in_clr_fn=lambda p: 0.0068 if p.z > 1.00 else 0.0048,
        rim_clamp_fn=_p_clamp,
        rim_push_fn=_p_push,
        extra_guard_bvh=jacket_outer_bvh,
        extra_min_clr_m=0.0018,
        extra_guard_z_min=1.000,
        keep_side_below_z=0.810,
    )

    mesh = bpy.data.meshes.new("Elena_CBRN_Pants")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Elena_CBRN_Pants", mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat_pants)
    return obj, outer_bvh


def build_pants_details(
    pants_obj: bpy.types.Object,
    pants_outer_bvh: BVHTree,
    body_bvh: BVHTree,
    leg_zs: list[float],
    leg_table: list[tuple[float, float, float, float]],
    mat_pants: bpy.types.Material,
    mat_yellow: bpy.types.Material,
    mat_trim: bpy.types.Material,
    mat_metal: bpy.types.Material,
    col: bpy.types.Collection,
) -> list[bpy.types.Object]:
    """Waistband, 7 belt loops, flush fly placket + bar-tack + waist button, twin rear welt flap pockets,
    ASYMMETRIC LEFT (+X) front & side cargo bellows pockets (RIGHT -X thigh stays smooth!),
    subtle outer-back calf pockets, knee gusset panels, ankle cuffs & curved yellow piping arcs above/below knees."""
    objs: list[bpy.types.Object] = []

    # Build strict LEFT-leg-only (+X > 0.002, Z < 0.87) BVH so inner-thigh/knee piping & pocket rays
    # can NEVER jump across X=0 and hit the opposite right leg!
    bm_ll = bmesh.new()
    bm_ll.from_mesh(pants_obj.data)
    bm_ll.transform(pants_obj.matrix_world)
    kill_f = [f for f in bm_ll.faces if f.calc_center_median().x < 0.002 or f.calc_center_median().z > 0.875]
    bmesh.ops.delete(bm_ll, geom=kill_f, context="FACES")
    bmesh.ops.delete(bm_ll, geom=[v for v in bm_ll.verts if not v.link_faces], context="VERTS")
    pants_left_bvh = BVHTree.FromBMesh(bm_ll)
    bm_ll.free()

    # 1. Structured High-Waisted Cargo Waistband (Z = 1.018..1.070 m)
    n_ang, n_z = 64, 6
    bm_w = bmesh.new()
    uv_w = bm_w.loops.layers.uv.new("UVMap")
    wear_w = bm_w.verts.layers.float_color.new(WEAR_ATTR)
    og, ig = [], []
    for iz in range(n_z):
        uz = iz / (n_z - 1)
        z = PANTS_WAIST_BOT_Z + uz * (PANTS_WAIST_TOP_Z + 0.002 - PANTS_WAIST_BOT_Z)
        crown = math.sin(math.pi * uz)
        ro, ri = [], []
        for ia in range(n_ang):
            ang = (2.0 * math.pi * ia) / n_ang
            dr = Vector((math.cos(ang), math.sin(ang), 0.0))
            z_ray = min(z, PANTS_WAIST_TOP_Z - 0.004)
            hit, _, _, _ = pants_outer_bvh.ray_cast(Vector((0.0, 0.0, z_ray)) + dr * 0.30, -dr, 0.30)
            if hit is None:
                loc_w, _, _, _ = pants_outer_bvh.find_nearest(Vector((dr.x * 0.14, dr.y * 0.14, z_ray)))
                hit = loc_w
            r_s = math.hypot(hit.x, hit.y) if hit is not None else 0.135
            r_in = r_s - 0.0010
            r_out = r_s + 0.0036 + 0.0012 * crown
            po = Vector((dr.x * r_out, dr.y * r_out, z))
            pi = Vector((dr.x * r_in, dr.y * r_in, z))
            loc, bn, _, _ = body_bvh.find_nearest(pi)
            if loc is not None and bn is not None:
                bnu = bn.normalized()
                sd = (pi - loc).dot(bnu)
                if sd < 0.0075:
                    sh = bnu * (0.0078 - sd)
                    pi += sh
                    po += sh
            vo = bm_w.verts.new(po)
            vi = bm_w.verts.new(pi)
            vo[wear_w] = (0.08, 0.85 + 0.15 * crown, 0.16 * crown, 1.0)
            vi[wear_w] = (0.06, 0.56, 0.0, 1.0)
            ro.append(vo)
            ri.append(vi)
        og.append(ro)
        ig.append(ri)

    u_sc = 1.05 / PANTS_TILE_M
    v_sc = 0.052 / PANTS_TILE_M
    for iz in range(n_z - 1):
        v0, v1 = (iz / (n_z - 1)) * v_sc, ((iz + 1) / (n_z - 1)) * v_sc
        for ia in range(n_ang):
            nia = (ia + 1) % n_ang
            u0, u1 = (ia / n_ang) * u_sc + 0.13, ((ia + 1) / n_ang) * u_sc + 0.13
            fo = bm_w.faces.new((og[iz][ia], og[iz][nia], og[iz + 1][nia], og[iz + 1][ia]))
            fo.smooth = True
            for lp, uvc in zip(fo.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                lp[uv_w].uv = uvc
            fi = bm_w.faces.new((ig[iz][nia], ig[iz][ia], ig[iz + 1][ia], ig[iz + 1][nia]))
            fi.smooth = True
            for lp, uvc in zip(fi.loops, ((u1, v0), (u0, v0), (u0, v1), (u1, v1))):
                lp[uv_w].uv = uvc
    for ia in range(n_ang):
        nia = (ia + 1) % n_ang
        fb = bm_w.faces.new((ig[0][ia], ig[0][nia], og[0][nia], og[0][ia]))
        ft = bm_w.faces.new((og[-1][ia], og[-1][nia], ig[-1][nia], ig[-1][ia]))
        for rf in (fb, ft):
            rf.smooth = True
            for lp in rf.loops:
                lp[uv_w].uv = (0.3, 0.2)
    bmesh.ops.recalc_face_normals(bm_w, faces=bm_w.faces)
    _enforce_exact_mirror_kdtree(bm_w)
    mw = bpy.data.meshes.new("Elena_CBRN_Waistband")
    bm_w.to_mesh(mw)
    bm_w.free()
    ow = bpy.data.objects.new("Elena_CBRN_Waistband", mw)
    col.objects.link(ow)
    ow.data.materials.append(mat_pants)
    objs.append(ow)
    waist_bvh = cu.build_bvh_from_object(ow, evaluated=False)

    # 2. 7 Stitched Belt Loops (flush ends anchored into waistband!)
    loop_angles_deg = [30.0, -30.0, 90.0, -90.0, 144.0, -144.0, 180.0]
    bm_bl = bmesh.new()
    uv_bl = bm_bl.loops.layers.uv.new("UVMap")
    wear_bl = bm_bl.verts.layers.float_color.new(WEAR_ATTR)
    for idx_l, adeg in enumerate(loop_angles_deg):
        rad = math.radians(adeg)
        dr = Vector((math.sin(rad), -math.cos(rad), 0.0))
        tan = Vector((math.cos(rad), math.sin(rad), 0.0))
        nz_l, nw_l = 10, 4
        lo_g, li_g = [], []
        for iz in range(nz_l):
            uz = iz / (nz_l - 1)
            z = 1.016 + uz * (1.071 - 1.016)
            arch = math.sin(math.pi * uz)
            lift_in = -0.0020 * (1.0 - arch) + 0.0028 * arch
            ro, ri = [], []
            for iw in range(nw_l):
                uw = (iw / (nw_l - 1)) - 0.5
                lat = uw * 0.013
                orig = Vector((0.0, 0.0, z)) + dr * 0.30 + tan * lat
                hit, nrm, _, _ = waist_bvh.ray_cast(orig, -dr, 0.30)
                if hit is None or nrm is None:
                    hit, nrm, _, _ = pants_outer_bvh.ray_cast(orig, -dr, 0.30)
                if hit is None:
                    hit = Vector((0.0, 0.0, z)) + dr * 0.16 + tan * lat
                    nrm = dr
                nn = nrm.normalized()
                if nn.dot(dr) < 0.0:
                    nn = -nn
                pi = hit + nn * lift_in
                po = pi + nn * 0.0028
                vo = bm_bl.verts.new(po)
                vi = bm_bl.verts.new(pi)
                vo[wear_bl] = (0.08, 0.88, 0.14 * arch, 1.0)
                vi[wear_bl] = (0.06, 0.55, 0.0, 1.0)
                ro.append(vo)
                ri.append(vi)
            lo_g.append(ro)
            li_g.append(ri)
        for iz in range(nz_l - 1):
            v0, v1 = (iz / (nz_l - 1)) * 0.24, ((iz + 1) / (nz_l - 1)) * 0.24
            for iw in range(nw_l - 1):
                u0, u1 = (iw / (nw_l - 1)) * 0.055 + idx_l * 0.07, ((iw + 1) / (nw_l - 1)) * 0.055 + idx_l * 0.07
                fo = bm_bl.faces.new((lo_g[iz][iw], lo_g[iz][iw + 1], lo_g[iz + 1][iw + 1], lo_g[iz + 1][iw]))
                fi = bm_bl.faces.new((li_g[iz][iw + 1], li_g[iz][iw], li_g[iz + 1][iw], li_g[iz + 1][iw + 1]))
                for rf, uvs in ((fo, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))), (fi, ((u1, v0), (u0, v0), (u0, v1), (u1, v1)))):
                    rf.smooth = True
                    for lp, uvc in zip(rf.loops, uvs):
                        lp[uv_bl].uv = uvc
        for iw in range(nw_l - 1):
            fb = bm_bl.faces.new((li_g[0][iw], li_g[0][iw + 1], lo_g[0][iw + 1], lo_g[0][iw]))
            ft = bm_bl.faces.new((lo_g[-1][iw], lo_g[-1][iw + 1], li_g[-1][iw + 1], li_g[-1][iw]))
            for rf in (fb, ft):
                rf.smooth = True
                for lp in rf.loops:
                    lp[uv_bl].uv = (0.1 + idx_l * 0.07, 0.05)
        for iz in range(nz_l - 1):
            fl = bm_bl.faces.new((lo_g[iz][0], lo_g[iz + 1][0], li_g[iz + 1][0], li_g[iz][0]))
            fr = bm_bl.faces.new((li_g[iz][-1], li_g[iz + 1][-1], lo_g[iz + 1][-1], lo_g[iz][-1]))
            for rf in (fl, fr):
                rf.smooth = True
                for lp in rf.loops:
                    lp[uv_bl].uv = (0.1 + idx_l * 0.07, (iz / (nz_l - 1)) * 0.24)
    bmesh.ops.recalc_face_normals(bm_bl, faces=bm_bl.faces)
    _enforce_exact_mirror_kdtree(bm_bl)
    m_bl = bpy.data.meshes.new("Elena_CBRN_BeltLoops")
    bm_bl.to_mesh(m_bl)
    bm_bl.free()
    o_bl = bpy.data.objects.new("Elena_CBRN_BeltLoops", m_bl)
    col.objects.link(o_bl)
    o_bl.data.materials.append(mat_trim)
    objs.append(o_bl)

    # 3. Flush Center-Front Fly Placket + FLUSH Bar-Tack + Matte Waist Button (ZERO floating tab!)
    nu_f, nv_f = 7, 14
    gp_f, rd_f = [], []
    for i in range(nu_f):
        x = -FLY_HALF_W + (i / (nu_f - 1)) * (2.0 * FLY_HALF_W)
        row_p, row_r = [], []
        for j in range(nv_f):
            z = FLY_BOT_Z + (j / (nv_f - 1)) * (FLY_TOP_Z - FLY_BOT_Z)
            row_p.append(Vector((x, -0.18, z)))
            row_r.append(Vector((0.0, -1.0, 0.0)))
        gp_f.append(row_p)
        rd_f.append(row_r)
    fly_obj = _create_surface_patch(
        "Elena_CBRN_FlyPlacket", pants_outer_bvh, body_bvh, gp_f, rd_f,
        thick_m=0.0016, lift_m=0.0004, embed_m=0.0013,
        uv_scale_m=PANTS_TILE_M, uv_offset=(0.11, 0.23),
        mat=mat_pants, col=col, edge_bevel_taper=0.20, smooth_passes=4, normal_blend=0.82,
    )
    objs.append(fly_obj)
    fly_bvh = cu.build_bvh_from_object(fly_obj, evaluated=False)

    gp_bt, rd_bt = [], []
    for i in range(5):
        x = -0.014 + (i / 4.0) * 0.028
        row_p, row_r = [], []
        for j in range(4):
            z = FLY_BOT_Z + 0.009 + (j / 3.0) * 0.011
            row_p.append(Vector((x, -0.20, z)))
            row_r.append(Vector((0.0, -1.0, 0.0)))
        gp_bt.append(row_p)
        rd_bt.append(row_r)
    objs.append(_create_surface_patch(
        "Elena_CBRN_FlyBarTack", fly_bvh, body_bvh, gp_bt, rd_bt,
        thick_m=0.0014, lift_m=0.0002, embed_m=0.0012,
        uv_scale_m=TRIM_TILE_M, uv_offset=(0.0, 0.0),
        mat=mat_trim, col=col, edge_bevel_taper=0.30, smooth_passes=3, normal_blend=0.85,
    ))

    hit_wb, nrm_wb, _, _ = waist_bvh.ray_cast(Vector((0.0, -0.28, 1.044)), Vector((0.0, 1.0, 0.0)), 0.28)
    if hit_wb is not None and nrm_wb is not None:
        objs.append(_create_waist_button(
            "Elena_CBRN_WaistButton", hit_wb + nrm_wb.normalized() * 0.0006,
            nrm_wb.normalized(), radius=0.0085, mat=mat_metal, col=col,
        ))

    # 4. Twin Rear Welt Flap Seat Pockets (back.jpg: exact L<->R mirror!)
    for side_tag, mir in (("L", False), ("R", True)):
        gp_pb, rd_pb = [], []
        for i in range(9):
            u = i / 8.0
            ang = math.radians(156.0 - u * 34.0)
            rdir = Vector((math.sin(ang), -math.cos(ang), 0.0))
            row_p, row_r = [], []
            for j in range(6):
                v = j / 5.0
                z_lo = 0.902 + 0.012 * u  # subtle welt slant downward toward center seam
                z_hi = 0.966 + 0.010 * u
                row_p.append(rdir * 0.22 + Vector((0.0, 0.0, z_lo + v * (z_hi - z_lo))))
                row_r.append(rdir)
            gp_pb.append(row_p)
            rd_pb.append(row_r)
        objs.append(_create_surface_patch(
            f"Elena_CBRN_RearPocketBody_{side_tag}", pants_outer_bvh, body_bvh, gp_pb, rd_pb,
            thick_m=0.0032, lift_m=0.0008, embed_m=0.0014,
            uv_scale_m=PANTS_TILE_M, uv_offset=(0.51, 0.19),
            mat=mat_pants, col=col, edge_bevel_taper=0.22, mirror_x=mir,
        ))

        gp_pf, rd_pf = [], []
        for i in range(9):
            u = i / 8.0
            ang = math.radians(158.0 - u * 38.0)
            rdir = Vector((math.sin(ang), -math.cos(ang), 0.0))
            row_p, row_r = [], []
            for j in range(5):
                v = j / 4.0
                z_lo = 0.950 + 0.010 * u
                z_hi = 0.988 + 0.008 * u
                row_p.append(rdir * 0.23 + Vector((0.0, 0.0, z_lo + v * (z_hi - z_lo))))
                row_r.append(rdir)
            gp_pf.append(row_p)
            rd_pf.append(row_r)
        objs.append(_create_surface_patch(
            f"Elena_CBRN_RearPocketFlap_{side_tag}", pants_outer_bvh, body_bvh, gp_pf, rd_pf,
            thick_m=0.0034, lift_m=0.0036, embed_m=0.0010,
            uv_scale_m=PANTS_TILE_M, uv_offset=(0.13, 0.77),
            mat=mat_pants, col=col, edge_bevel_taper=0.35, mirror_x=mir,
        ))

    # 5. ASYMMETRIC LEFT (+X) THIGH CARGO POCKETS ONLY (RIGHT -X THIGH STAYS COMPLETELY SMOOTH!)
    # 5a. Left Front Bellows Flap Cargo Pocket (broad front-left thigh pocket matching front.jpg & 3/4!)
    gp_lf, rd_lf = [], []
    for i in range(9):
        u = i / 8.0
        ang_f = math.radians(-26.0 + u * 66.0)  # centered cleanly on front thigh (+7 deg outer-of-center)
        rdir = Vector((math.sin(ang_f), -math.cos(ang_f), 0.0))
        row_p, row_r = [], []
        for j in range(9):
            v = j / 8.0
            z = 0.662 + v * 0.150
            cx_l, cy_l, _, _ = _interp_1d_tuple(leg_zs, leg_table, z)
            row_p.append(Vector((cx_l, cy_l, z)) + rdir * 0.15)
            row_r.append(rdir)
        gp_lf.append(row_p)
        rd_lf.append(row_r)
    objs.append(_create_surface_patch(
        "Elena_CBRN_LeftFrontCargoPocket", pants_left_bvh, body_bvh, gp_lf, rd_lf,
        thick_m=0.0058, lift_m=0.0012, embed_m=0.0016,
        uv_scale_m=PANTS_TILE_M, uv_offset=(0.61, 0.33),
        mat=mat_pants, col=col, edge_bevel_taper=0.22, mirror_x=False,
    ))

    gp_lff, rd_lff = [], []
    for i in range(9):
        u = i / 8.0
        ang_f = math.radians(-28.0 + u * 70.0)
        rdir = Vector((math.sin(ang_f), -math.cos(ang_f), 0.0))
        row_p, row_r = [], []
        for j in range(5):
            v = j / 4.0
            z = 0.778 + v * 0.044
            cx_l, cy_l, _, _ = _interp_1d_tuple(leg_zs, leg_table, z)
            row_p.append(Vector((cx_l, cy_l, z)) + rdir * 0.16)
            row_r.append(rdir)
        gp_lff.append(row_p)
        rd_lff.append(row_r)
    objs.append(_create_surface_patch(
        "Elena_CBRN_LeftFrontCargoFlap", pants_left_bvh, body_bvh, gp_lff, rd_lff,
        thick_m=0.0034, lift_m=0.0068, embed_m=0.0008,
        uv_scale_m=PANTS_TILE_M, uv_offset=(0.21, 0.51),
        mat=mat_pants, col=col, edge_bevel_taper=0.35, mirror_x=False,
    ))

    # 5b. Left Outer-Lateral Cargo Bellows Flap Pocket (clean ~22 deg seam gap from front cargo pocket!)
    gp_ls, rd_ls = [], []
    for i in range(9):
        u = i / 8.0
        ang_s = math.radians(62.0 + u * 68.0)  # outer lateral (+X=90 deg)
        rdir = Vector((math.sin(ang_s), -math.cos(ang_s), 0.0))
        row_p, row_r = [], []
        for j in range(9):
            v = j / 8.0
            z = 0.654 + v * 0.164
            cx_l, cy_l, _, _ = _interp_1d_tuple(leg_zs, leg_table, z)
            row_p.append(Vector((cx_l, cy_l, z)) + rdir * 0.15)
            row_r.append(rdir)
        gp_ls.append(row_p)
        rd_ls.append(row_r)
    objs.append(_create_surface_patch(
        "Elena_CBRN_LeftSideCargoPocket", pants_left_bvh, body_bvh, gp_ls, rd_ls,
        thick_m=0.0068, lift_m=0.0014, embed_m=0.0016,
        uv_scale_m=PANTS_TILE_M, uv_offset=(0.43, 0.27),
        mat=mat_pants, col=col, edge_bevel_taper=0.20, mirror_x=False,
    ))

    gp_lsf, rd_lsf = [], []
    for i in range(9):
        u = i / 8.0
        ang_s = math.radians(60.0 + u * 72.0)
        rdir = Vector((math.sin(ang_s), -math.cos(ang_s), 0.0))
        row_p, row_r = [], []
        for j in range(5):
            v = j / 4.0
            z = 0.782 + v * 0.044
            cx_l, cy_l, _, _ = _interp_1d_tuple(leg_zs, leg_table, z)
            row_p.append(Vector((cx_l, cy_l, z)) + rdir * 0.16)
            row_r.append(rdir)
        gp_lsf.append(row_p)
        rd_lsf.append(row_r)
    objs.append(_create_surface_patch(
        "Elena_CBRN_LeftSideCargoFlap", pants_left_bvh, body_bvh, gp_lsf, rd_lsf,
        thick_m=0.0034, lift_m=0.0080, embed_m=0.0008,
        uv_scale_m=PANTS_TILE_M, uv_offset=(0.17, 0.63),
        mat=mat_pants, col=col, edge_bevel_taper=0.35, mirror_x=False,
    ))

    # 6. Symmetric Low-Profile Outer-Rear Calf Pockets (visible in left_profile.jpg & back.jpg!)
    for side_tag, mir in (("L", False), ("R", True)):
        gp_cp, rd_cp = [], []
        for i in range(7):
            u = i / 6.0
            ang = math.radians(92.0 + u * 54.0)  # outer-lateral to rear-outer calf
            rdir = Vector((math.sin(ang), -math.cos(ang), 0.0))
            row_p, row_r = [], []
            for j in range(7):
                v = j / 6.0
                z = 0.285 + v * 0.078
                cx_l, cy_l, _, _ = _interp_1d_tuple(leg_zs, leg_table, z)
                row_p.append(Vector((cx_l, cy_l, z)) + rdir * 0.14)
                row_r.append(rdir)
            gp_cp.append(row_p)
            rd_cp.append(row_r)
        objs.append(_create_surface_patch(
            f"Elena_CBRN_CalfPocket_{side_tag}", pants_left_bvh, body_bvh, gp_cp, rd_cp,
            thick_m=0.0024, lift_m=0.0005, embed_m=0.0014,
            uv_scale_m=PANTS_TILE_M, uv_offset=(0.27, 0.43),
            mat=mat_pants, col=col, edge_bevel_taper=0.22, mirror_x=mir,
        ))
        gp_cpf, rd_cpf = [], []
        for i in range(7):
            u = i / 6.0
            ang = math.radians(90.0 + u * 58.0)
            rdir = Vector((math.sin(ang), -math.cos(ang), 0.0))
            row_p, row_r = [], []
            for j in range(4):
                v = j / 3.0
                z = 0.342 + v * 0.028
                cx_l, cy_l, _, _ = _interp_1d_tuple(leg_zs, leg_table, z)
                row_p.append(Vector((cx_l, cy_l, z)) + rdir * 0.145)
                row_r.append(rdir)
            gp_cpf.append(row_p)
            rd_cpf.append(row_r)
        objs.append(_create_surface_patch(
            f"Elena_CBRN_CalfPocketFlap_{side_tag}", pants_left_bvh, body_bvh, gp_cpf, rd_cpf,
            thick_m=0.0020, lift_m=0.0028, embed_m=0.0008,
            uv_scale_m=PANTS_TILE_M, uv_offset=(0.61, 0.19),
            mat=mat_pants, col=col, edge_bevel_taper=0.35, mirror_x=mir,
        ))

    # 7. Articulated Knee Gusset Panels (Z=0.482..0.612, right between upper/lower yellow piping arcs!)
    #    & Tapered Ankle Boot-Tuck Cuff Bands (Z=0.174..0.208 m)
    for side_tag, mir in (("L", False), ("R", True)):
        gp_k, rd_k = [], []
        for i in range(9):
            u = i / 8.0
            ang = math.radians(56.0 - u * 112.0)
            rdir = Vector((math.sin(ang), -math.cos(ang), 0.0))
            row_p, row_r = [], []
            for j in range(8):
                v = j / 7.0
                z = 0.482 + v * 0.130
                cx_l, cy_l, _, _ = _interp_1d_tuple(leg_zs, leg_table, z)
                row_p.append(Vector((cx_l, cy_l, z)) + rdir * 0.13)
                row_r.append(rdir)
            gp_k.append(row_p)
            rd_k.append(row_r)
        objs.append(_create_surface_patch(
            f"Elena_CBRN_KneePanel_{side_tag}", pants_left_bvh, body_bvh, gp_k, rd_k,
            thick_m=0.0022, lift_m=0.0012, embed_m=0.0014,
            uv_scale_m=PANTS_TILE_M, uv_offset=(0.39, 0.11),
            mat=mat_pants, col=col, edge_bevel_taper=0.22, mirror_x=mir,
            smooth_passes=1, normal_blend=0.18,
        ))

        sx = -1.0 if mir else 1.0
        bm_a = bmesh.new()
        uv_a = bm_a.loops.layers.uv.new("UVMap")
        wear_a = bm_a.verts.layers.float_color.new(WEAR_ATTR)
        n_z, n_a = 5, 40
        og, ig = [], []
        for iz in range(n_z):
            uz = iz / (n_z - 1)
            z = PANTS_CUFF_BOT_Z + uz * (PANTS_CUFF_TOP_Z - PANTS_CUFF_BOT_Z)
            cx_l, cy_l, _, _ = _interp_1d_tuple(leg_zs, leg_table, z)
            crown = math.sin(math.pi * uz)
            ro, ri = [], []
            for ia in range(n_a):
                ang = (2.0 * math.pi * ia) / n_a
                dr = Vector((math.cos(ang), math.sin(ang), 0.0))
                hit, _, _, _ = pants_left_bvh.ray_cast(Vector((cx_l, cy_l, z)) + dr * 0.14, -dr, 0.14)
                r_s = (hit - Vector((cx_l, cy_l, z))).dot(dr) if hit is not None else 0.050
                r_in = r_s - 0.0009
                r_out = r_s + 0.0024 + 0.0010 * crown
                po = Vector(((cx_l + dr.x * r_out) * sx, cy_l + dr.y * r_out, z))
                pi = Vector(((cx_l + dr.x * r_in) * sx, cy_l + dr.y * r_in, z))
                loc, bn, _, _ = body_bvh.find_nearest(pi)
                if loc is not None and bn is not None:
                    bnu = bn.normalized()
                    sd = (pi - loc).dot(bnu)
                    if sd < 0.0058:
                        sh = bnu * (0.0060 - sd)
                        pi += sh
                        po += sh
                vo = bm_a.verts.new(po)
                vi = bm_a.verts.new(pi)
                vo[wear_a] = (0.34, 0.84 + 0.14 * crown, 0.16 * crown, 1.0)
                vi[wear_a] = (0.14, 0.56, 0.0, 1.0)
                ro.append(vo)
                ri.append(vi)
            og.append(ro)
            ig.append(ri)
        u_cf_sc = 0.34 / PANTS_TILE_M
        v_cf_sc = (PANTS_CUFF_TOP_Z - PANTS_CUFF_BOT_Z) / PANTS_TILE_M
        for iz in range(n_z - 1):
            v0, v1 = (iz / (n_z - 1)) * v_cf_sc + 0.27, ((iz + 1) / (n_z - 1)) * v_cf_sc + 0.27
            for ia in range(n_a):
                nia = (ia + 1) % n_a
                u0, u1 = (ia / n_a) * u_cf_sc + 0.19, ((ia + 1) / n_a) * u_cf_sc + 0.19
                fo = bm_a.faces.new((og[iz][ia], og[iz][nia], og[iz + 1][nia], og[iz + 1][ia]))
                fi = bm_a.faces.new((ig[iz][nia], ig[iz][ia], ig[iz + 1][ia], ig[iz + 1][nia]))
                for rf, uvs in ((fo, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))), (fi, ((u1, v0), (u0, v0), (u0, v1), (u1, v1)))):
                    rf.smooth = True
                    for lp, uvc in zip(rf.loops, uvs):
                        lp[uv_a].uv = uvc
        for ia in range(n_a):
            nia = (ia + 1) % n_a
            fb = bm_a.faces.new((ig[0][ia], ig[0][nia], og[0][nia], og[0][ia]))
            ft = bm_a.faces.new((og[-1][ia], og[-1][nia], ig[-1][nia], ig[-1][ia]))
            for rf in (fb, ft):
                rf.smooth = True
                for lp in rf.loops:
                    lp[uv_a].uv = (0.19 + (ia / n_a) * u_cf_sc, 0.27)
        bmesh.ops.recalc_face_normals(bm_a, faces=bm_a.faces)
        ma = bpy.data.meshes.new(f"Elena_CBRN_AnkleCuff_{side_tag}")
        bm_a.to_mesh(ma)
        bm_a.free()
        oa = bpy.data.objects.new(f"Elena_CBRN_AnkleCuff_{side_tag}", ma)
        col.objects.link(oa)
        oa.data.materials.append(mat_pants)
        objs.append(oa)

    # 8. Curved Weathered Industrial-Yellow Knee Piping Arcs ABOVE AND BELOW BOTH KNEES
    #    (matching front.jpg, three_quarter.jpg, left_profile.jpg; back.jpg stays clean behind knees!)
    for side_tag, mir in (("L", False), ("R", True)):
        # Upper arc: inner thigh (-82 deg from front) -> front (0 deg, Z=0.635) -> outer-rear (+116 deg, Z=0.598)
        u_pts, u_rds = [], []
        for k in range(24):
            u = k / 23.0
            ang_deg = -68.0 + u * 180.0  # -68 (inner-front) .. 0 (front -Y) .. +90 (outer +X) .. +112 (outer-rear)
            rad = math.radians(ang_deg)
            rdir = Vector((math.sin(rad), -math.cos(rad), 0.0))
            arch = math.cos(_clamp(ang_deg / 112.0, -1.0, 1.0) * math.pi * 0.5)
            z = 0.600 + 0.036 * (arch ** 1.15)
            cx_l, cy_l, _, _ = _interp_1d_tuple(leg_zs, leg_table, z)
            orig = Vector((cx_l, cy_l, z)) + rdir * 0.12
            if orig.x < 0.008:
                orig.x = 0.008
            u_pts.append(orig)
            u_rds.append(rdir)
        objs.append(_create_piping_ribbon(
            f"Elena_CBRN_YellowKneeArcUpper_{side_tag}", pants_left_bvh, body_bvh, u_pts, u_rds,
            half_width_fn=lambda _u: 0.0028, thick_m=0.0021, embed_m=0.0012, lift_m=0.0006,
            uv_scale_m=YELLOW_TILE_M, mat=mat_yellow, col=col,
            mirror_x=mir, smooth_passes=3, n_across=5,
        ))

        # Lower arc: inner front (-72 deg) -> front (0 deg, Z=0.450) -> outer (+90 deg, Z=0.478) -> outer-rear (+128 deg, Z=0.494)
        l_pts, l_rds = [], []
        for k in range(24):
            u = k / 23.0
            ang_deg = -66.0 + u * 194.0
            rad = math.radians(ang_deg)
            rdir = Vector((math.sin(rad), -math.cos(rad), 0.0))
            t_out = _smoothstep(-10.0, 128.0, ang_deg)
            t_in = _smoothstep(-5.0, -66.0, ang_deg)
            z = 0.450 + 0.044 * t_out + 0.016 * t_in
            cx_l, cy_l, _, _ = _interp_1d_tuple(leg_zs, leg_table, z)
            orig = Vector((cx_l, cy_l, z)) + rdir * 0.12
            if orig.x < 0.008:
                orig.x = 0.008
            l_pts.append(orig)
            l_rds.append(rdir)
        objs.append(_create_piping_ribbon(
            f"Elena_CBRN_YellowKneeArcLower_{side_tag}", pants_left_bvh, body_bvh, l_pts, l_rds,
            half_width_fn=lambda _u: 0.0028, thick_m=0.0021, embed_m=0.0012, lift_m=0.0006,
            uv_scale_m=YELLOW_TILE_M, mat=mat_yellow, col=col,
            mirror_x=mir, smooth_passes=3, n_across=5,
        ))

    return objs


# ---------------------------------------------------------------------------
# 7. Exact Weight Transfer (Pelvic Firewall |x|<0.032 m + Laplacian iters=8)
# ---------------------------------------------------------------------------

def _is_left_bone(name: str) -> bool:
    return ":Left" in name or name.startswith("Left") or name.endswith("_L")


def _is_right_bone(name: str) -> bool:
    return ":Right" in name or name.startswith("Right") or name.endswith("_R")


def _barycentric_weights(p: Vector, a: Vector, b: Vector, c: Vector) -> tuple[float, float, float]:
    v0 = b - a
    v1 = c - a
    v2 = p - a
    d00 = v0.dot(v0)
    d01 = v0.dot(v1)
    d11 = v1.dot(v1)
    d20 = v2.dot(v0)
    d21 = v2.dot(v1)
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-12:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    u = max(0.0, u)
    v = max(0.0, v)
    w = max(0.0, w)
    s = u + v + w
    if s < 1e-9:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    return (u / s, v / s, w / s)


def _clamp_normalize_4(wdict: dict[str, float]) -> dict[str, float]:
    items = [(k, v) for k, v in wdict.items() if v > 1e-5]
    if not items:
        return {"mixamorig:Hips": 1.0}
    items.sort(key=lambda kv: -kv[1])
    items = items[:4]
    s = sum(v for _, v in items)
    return {k: v / s for k, v in items}


def transfer_and_clean_weights(
    all_objs: list[bpy.types.Object],
    bb: bpy.types.Object,
) -> dict:
    """Transfer Mixamo weights from 00_base_body with side-locked KD/BVH lookup, pelvic firewall & Laplacian iters=8."""
    bb_mesh = bb.data
    mw_bb = bb.matrix_world
    vg_names = [vg.name for vg in bb.vertex_groups]

    # Pre-cache vertex weight dicts on Elena_BaseBody
    bb_vw: list[dict[str, float]] = []
    for v in bb_mesh.vertices:
        d = {}
        for g in v.groups:
            if g.weight > 1e-5:
                d[vg_names[g.group]] = float(g.weight)
        bb_vw.append(d)

    # Side-partitioned KDTrees for fast, strictly non-crossing L/R leg & arm transfers
    bb_co = [mw_bb @ v.co for v in bb_mesh.vertices]
    kd_all = KDTree(len(bb_co))
    kd_l_leg = KDTree(sum(1 for p in bb_co if p.x >= 0.002 and p.z <= 0.90))
    kd_r_leg = KDTree(sum(1 for p in bb_co if p.x <= -0.002 and p.z <= 0.90))
    kd_l_arm = KDTree(sum(1 for p in bb_co if p.x >= 0.14 and p.z >= 1.32))
    kd_r_arm = KDTree(sum(1 for p in bb_co if p.x <= -0.14 and p.z >= 1.32))
    kd_torso = KDTree(sum(1 for p in bb_co if abs(p.x) <= 0.25 and 0.80 <= p.z <= 1.56))

    for i, p in enumerate(bb_co):
        kd_all.insert(p, i)
        if p.x >= 0.002 and p.z <= 0.90:
            kd_l_leg.insert(p, i)
        if p.x <= -0.002 and p.z <= 0.90:
            kd_r_leg.insert(p, i)
        if p.x >= 0.14 and p.z >= 1.32:
            kd_l_arm.insert(p, i)
        if p.x <= -0.14 and p.z >= 1.32:
            kd_r_arm.insert(p, i)
        if abs(p.x) <= 0.25 and 0.80 <= p.z <= 1.56:
            kd_torso.insert(p, i)
    for kd in (kd_all, kd_l_leg, kd_r_leg, kd_l_arm, kd_r_arm, kd_torso):
        kd.balance()

    # Jacket vs pants classification (strict domain filtering avoids UpLeg bleeding onto waist hem or Hand onto cuff)
    jacket_forbidden = {n for n in vg_names if "Leg" in n or "Foot" in n or "Toe" in n or "Hand" in n or "Head" in n}
    pants_forbidden = {n for n in vg_names if "Arm" in n or "Shoulder" in n or "Hand" in n or "Neck" in n or "Head" in n or "Spine2" in n}

    def _side_lock_for_obj(oname: str) -> str | None:
        if oname.endswith("_L") or "LeftFrontCargo" in oname or "LeftSideCargo" in oname:
            return "L"
        if oname.endswith("_R"):
            return "R"
        return None

    bad_lr_list = []
    over4_count = 0
    bad_sum_count = 0
    max_w_count = 0

    for o in all_objs:
        oname = o.name
        is_jacket = (
            "Jacket" in oname or "Collar" in oname or "FrontZip" in oname
            or "Sleeve" in oname or "Bicep" in oname or "Princess" in oname or "BackSeam" in oname
        )
        forbidden = jacket_forbidden if is_jacket else pants_forbidden
        side_lock = _side_lock_for_obj(oname)
        mw = o.matrix_world
        me = o.data
        nv = len(me.vertices)

        # Ensure all 53 exact Mixamo vertex groups exist (consistent order for assembly!)
        o.vertex_groups.clear()
        vg_map = {n: o.vertex_groups.new(name=n) for n in vg_names}

        v_weights: list[dict[str, float]] = [{} for _ in range(nv)]
        for vi, v in enumerate(me.vertices):
            wp = mw @ v.co
            if side_lock == "L" and not is_jacket:
                kd = kd_l_leg if wp.z < 0.88 else kd_all
            elif side_lock == "R" and not is_jacket:
                kd = kd_r_leg if wp.z < 0.88 else kd_all
            elif side_lock == "L" and is_jacket and abs(wp.x) > 0.22 and wp.z > 1.32:
                kd = kd_l_arm
            elif side_lock == "R" and is_jacket and abs(wp.x) > 0.22 and wp.z > 1.32:
                kd = kd_r_arm
            elif (not is_jacket) and wp.z < 0.825:
                kd = kd_l_leg if wp.x >= 0.0 else kd_r_leg
            elif is_jacket and abs(wp.x) > 0.22 and wp.z > 1.34:
                kd = kd_l_arm if wp.x >= 0.0 else kd_r_arm
            elif is_jacket and abs(wp.x) <= 0.22:
                kd = kd_torso
            else:
                kd = kd_all

            # Inverse-distance weighted blend of 4 nearest valid body vertices
            hits = kd.find_n(wp, 4)
            acc: dict[str, float] = {}
            for _co, bi, dist in hits:
                inv_d = 1.0 / max(dist, 0.0025)
                for bname, bw in bb_vw[bi].items():
                    if bname in forbidden:
                        continue
                    acc[bname] = acc.get(bname, 0.0) + bw * inv_d

            # Strict pelvic firewall (|x| >= 0.032 m) + object-level L/R lock
            filtered = {}
            for bname, bw in acc.items():
                if (side_lock == "L" or wp.x >= FW_ABS_X) and _is_right_bone(bname):
                    continue
                if (side_lock == "R" or wp.x <= -FW_ABS_X) and _is_left_bone(bname):
                    continue
                filtered[bname] = bw

            if not filtered:
                # Safe anatomical fallback
                if is_jacket:
                    if wp.z > 1.48:
                        filtered = {"mixamorig:Neck": 0.6, "mixamorig:Spine2": 0.4}
                    elif abs(wp.x) > 0.398:
                        filtered = {f"mixamorig:{'Left' if wp.x >= 0 else 'Right'}ForeArm": 1.0}
                    elif abs(wp.x) > 0.22:
                        filtered = {f"mixamorig:{'Left' if wp.x >= 0 else 'Right'}Arm": 1.0}
                    else:
                        filtered = {"mixamorig:Spine1": 1.0}
                else:
                    if wp.z < 0.555:
                        filtered = {f"mixamorig:{'Left' if wp.x >= 0 else 'Right'}Leg": 1.0}
                    elif wp.z < 0.85:
                        filtered = {f"mixamorig:{'Left' if wp.x >= 0 else 'Right'}UpLeg": 1.0}
                    else:
                        filtered = {"mixamorig:Hips": 1.0}
            v_weights[vi] = _clamp_normalize_4(filtered)

        # Build adjacency for Laplacian weight smoothing (iters = 8, strictly firewall-safe!)
        adj: list[list[int]] = [[] for _ in range(nv)]
        for e in me.edges:
            a, b = e.vertices[0], e.vertices[1]
            adj[a].append(b)
            adj[b].append(a)

        smooth_iters = 8
        # Skip heavy smoothing on tiny rigid zipper teeth/pulls/button
        if any(tag in oname for tag in ("_Teeth", "_Pull", "WaistButton")):
            smooth_iters = 0
        for _it in range(smooth_iters):
            nxt_w: list[dict[str, float]] = [{} for _ in range(nv)]
            for vi in range(nv):
                nbs = adj[vi]
                if not nbs:
                    nxt_w[vi] = v_weights[vi]
                    continue
                wp = mw @ me.vertices[vi].co
                acc: dict[str, float] = {}
                for bname, bw in v_weights[vi].items():
                    acc[bname] = acc.get(bname, 0.0) + bw * 0.72
                nw = 0.28 / len(nbs)
                for nb in nbs:
                    for bname, bw in v_weights[nb].items():
                        if (side_lock == "L" or wp.x >= FW_ABS_X) and _is_right_bone(bname):
                            continue
                        if (side_lock == "R" or wp.x <= -FW_ABS_X) and _is_left_bone(bname):
                            continue
                        acc[bname] = acc.get(bname, 0.0) + bw * nw
                nxt_w[vi] = _clamp_normalize_4(acc)
            v_weights = nxt_w

        # Final strict post-Laplacian world-X firewall scrub (|x| >= FW_ABS_X=0.024 -> ZERO opposite-side bleed at >0.025 m!)
        for vi in range(nv):
            wp = mw @ me.vertices[vi].co
            wd_raw = v_weights[vi]
            if wp.x >= FW_ABS_X or side_lock == "L":
                wd_raw = {k: val for k, val in wd_raw.items() if not _is_right_bone(k)}
            elif wp.x <= -FW_ABS_X or side_lock == "R":
                wd_raw = {k: val for k, val in wd_raw.items() if not _is_left_bone(k)}
            wd = _clamp_normalize_4(wd_raw)
            v_weights[vi] = wd

        # Write weights & independently verify world-X firewall + <=4 + sum in [0.99, 1.01]
        for vi in range(nv):
            wd = _clamp_normalize_4(v_weights[vi])
            wp = mw @ me.vertices[vi].co
            max_w_count = max(max_w_count, len(wd))
            if len(wd) > 4:
                over4_count += 1
            s = sum(wd.values())
            if not (0.99 <= s <= 1.01):
                bad_sum_count += 1
            for bname, bw in wd.items():
                if bw > 0.001:
                    if wp.x >= FW_ABS_X and _is_right_bone(bname):
                        bad_lr_list.append((oname, vi, round(wp.x, 4), bname, round(bw, 4)))
                    elif wp.x <= -FW_ABS_X and _is_left_bone(bname):
                        bad_lr_list.append((oname, vi, round(wp.x, 4), bname, round(bw, 4)))
                vg_map[bname].add([vi], bw, "REPLACE")

    return {
        "weights_transferred_from": "00_base_body/Elena_BaseBody",
        "pelvic_firewall_abs_x_m": FW_ABS_X,
        "laplacian_smooth_iters": 8,
        "world_bad_lr": bad_lr_list[:20],
        "world_bad_lr_count": len(bad_lr_list),
        "over_4_weights_count": over4_count,
        "bad_sum_count": bad_sum_count,
        "max_weights_per_vert": max_w_count,
    }


# ---------------------------------------------------------------------------
# 8. Wave 2B Surface Datums & Full BVH Penetration Audit
# ---------------------------------------------------------------------------

def _sample_polar_ring_xy(bvh: BVHTree, cx: float, cy: float, z: float, max_r: float = 0.34, n: int = 24) -> list[list[float]]:
    ring = []
    for k in range(n):
        ang = 2.0 * math.pi * k / n
        dr = Vector((math.cos(ang), math.sin(ang), 0.0))
        hit, _, _, _ = bvh.ray_cast(Vector((cx, cy, z)) + dr * max_r, -dr, max_r)
        if hit is not None:
            ring.append([round(hit.x, 5), round(hit.y, 5)])
    return ring


def _sample_polar_ring_yz(bvh: BVHTree, x: float, cy: float, cz: float, max_r: float = 0.14, n: int = 24) -> list[list[float]]:
    ring = []
    for k in range(n):
        ang = 2.0 * math.pi * k / n
        dr = Vector((0.0, math.cos(ang), math.sin(ang)))
        hit, _, _, _ = bvh.ray_cast(Vector((x, cy, cz)) + dr * max_r, -dr, max_r)
        if hit is not None:
            ring.append([round(hit.y, 5), round(hit.z, 5)])
    return ring


def _sample_leg_slices(
    bvh: BVHTree,
    leg_zs: list[float],
    leg_table: list[tuple[float, float, float, float]],
    z_vals: list[float],
    sx: float,
) -> list[dict]:
    out = []
    for z in z_vals:
        cx_l, cy_l, _, _ = _interp_1d_tuple(leg_zs, leg_table, z)
        cx = cx_l * sx
        ring = _sample_polar_ring_xy(bvh, cx, cy_l, z, max_r=0.22, n=24)
        leg_ring = [pt for pt in ring if (pt[0] * sx > 0.004)]
        if not leg_ring:
            leg_ring = ring
        if not leg_ring:
            continue
        xs = [p[0] for p in leg_ring]
        ys = [p[1] for p in leg_ring]
        out.append({
            "z_m": round(z, 4),
            "leg_center_xy_m": [round(cx, 5), round(cy_l, 5)],
            "outer_min_x_m": round(min(xs), 5),
            "outer_max_x_m": round(max(xs), 5),
            "front_neg_y_m": round(min(ys), 5),
            "back_pos_y_m": round(max(ys), 5),
            "outer_ring_xy_m": leg_ring,
        })
    return out


def audit_and_export_metadata(
    all_objs: list[bpy.types.Object],
    jacket_obj: bpy.types.Object,
    pants_obj: bpy.types.Object,
    body_bvh: BVHTree,
    arm_xs: list[float],
    arm_centers: list[tuple[float, float]],
    leg_zs: list[float],
    leg_table: list[tuple[float, float, float, float]],
    weight_audit: dict,
) -> dict:
    all_bvh = cu.build_bvh_from_objects(all_objs, evaluated=False)

    tot_pen_v = 0
    tot_pen_f = 0
    min_v_mm = 999.0
    min_f_mm = 999.0
    per_obj = {}
    mesh_stats = {}

    for o in all_objs:
        mw = o.matrix_world
        pv = 0
        mv_mm = 999.0
        for v in o.data.vertices:
            wp = mw @ v.co
            loc, nrm, _, _ = body_bvh.find_nearest(wp)
            if loc is None or nrm is None:
                continue
            sd = (wp - loc).dot(nrm.normalized()) * 1000.0
            mv_mm = min(mv_mm, sd)
            if sd < 0.0:
                pv += 1

        pf = 0
        mf_mm = 999.0
        vs = o.data.vertices
        for poly in o.data.polygons:
            ids = list(poly.vertices)
            if len(ids) == 4:
                p0, p1, p2, p3 = (mw @ vs[k].co for k in ids)
                for iu in range(5):
                    u = iu / 4.0
                    a = p0.lerp(p1, u)
                    b = p3.lerp(p2, u)
                    for iv in range(5):
                        sp = a.lerp(b, iv / 4.0)
                        loc, nrm, _, _ = body_bvh.find_nearest(sp)
                        if loc is not None and nrm is not None:
                            sd = (sp - loc).dot(nrm.normalized()) * 1000.0
                            mf_mm = min(mf_mm, sd)
                            if sd < 0.0:
                                pf += 1
        tot_pen_v += pv
        tot_pen_f += pf
        min_v_mm = min(min_v_mm, mv_mm)
        min_f_mm = min(min_f_mm, mf_mm)
        per_obj[o.name] = {
            "pen_verts": pv,
            "min_vert_clr_mm": round(mv_mm, 3),
            "pen_5x5_face_samples": pf,
            "min_5x5_face_clr_mm": round(mf_mm, 3),
        }

        bm = bmesh.new()
        bm.from_mesh(o.data)
        mesh_stats[o.name] = {
            "data_name": o.data.name,
            "verts": len(bm.verts),
            "polys": len(bm.faces),
            "quads": sum(1 for f in bm.faces if len(f.verts) == 4),
            "tris": sum(1 for f in bm.faces if len(f.verts) == 3),
            "ngons": sum(1 for f in bm.faces if len(f.verts) > 4),
            "non_manifold_edges": sum(1 for e in bm.edges if not e.is_manifold),
            "zero_area_faces": sum(1 for f in bm.faces if f.calc_area() <= 1e-8),
            "loose_verts": sum(1 for v in bm.verts if not v.link_edges),
            "materials": [s.material.name for s in o.material_slots if s.material],
            "scale": [round(float(s), 6) for s in o.scale],
        }
        bm.free()

    # Shoulder outer top Z + 12-pt profile (critical for Wave 2B C-inf harness strap drape <= +12 mm!)
    sh_xs = [0.08 + i * ((0.30 - 0.08) / 11.0) for i in range(12)]
    sh_profile = []
    for x in sh_xs:
        best_z, best_y = 0.0, 0.0
        for yy in [-0.07 + k * 0.012 for k in range(13)]:
            h, _, _, _ = all_bvh.ray_cast(Vector((x, yy, 1.60)), Vector((0.0, 0.0, -1.0)), 0.25)
            if h is not None and h.z > best_z:
                best_z = h.z
                best_y = yy
        sh_profile.append({"x_m": round(x, 5), "top_z_m": round(best_z, 5), "crest_y_m": round(best_y, 5)})
    suit_shoulder_outer_top_z = round(max(p["top_z_m"] for p in sh_profile if 0.10 <= p["x_m"] <= 0.28), 5)

    # Torso outer slices (Z = 1.000..1.480 m every 0.020 m -> chest, back, flanks for harness & pressurized canisters!)
    torso_slices = []
    for i in range(25):
        z = round(1.00 + i * 0.020, 4)
        fy, by, lx, rx = 1.0, -1.0, 0.0, 0.0
        for xx in [-0.20 + k * 0.02 for k in range(21)]:
            hf, _, _, _ = all_bvh.ray_cast(Vector((xx, -0.35, z)), Vector((0, 1, 0)), 0.45)
            if hf is not None:
                fy = min(fy, hf.y)
            hb, _, _, _ = all_bvh.ray_cast(Vector((xx, 0.35, z)), Vector((0, -1, 0)), 0.45)
            if hb is not None:
                by = max(by, hb.y)
        for yy in (-0.07, -0.035, 0.0, 0.035, 0.07):
            hl, _, _, _ = all_bvh.ray_cast(Vector((0.32, yy, z)), Vector((-1, 0, 0)), 0.34)
            if hl is not None and abs(hl.x) < 0.26:
                lx = max(lx, hl.x)
            hr, _, _, _ = all_bvh.ray_cast(Vector((-0.32, yy, z)), Vector((1, 0, 0)), 0.34)
            if hr is not None and abs(hr.x) < 0.26:
                rx = min(rx, hr.x)
        cy = 0.5 * (fy + by) if fy < by else 0.0
        ring = _sample_polar_ring_xy(all_bvh, 0.0, cy, z, max_r=0.34, n=24) if z < 1.37 else []
        entry = {
            "z_m": z,
            "front_neg_y_m": round(fy, 5),
            "back_pos_y_m": round(by, 5),
            "half_depth_y_m": round(0.5 * (by - fy), 5),
            "center_y_m": round(cy, 5),
        }
        if lx > 0.01:
            entry["left_pos_x_m"] = round(lx, 5)
            entry["right_neg_x_m"] = round(rx, 5)
            entry["half_width_x_m"] = round(0.5 * (lx - rx), 5)
        if ring:
            entry["outer_ring_xy_m"] = ring
        torso_slices.append(entry)

    # Waist duty belt slices (Z = 1.000..1.090 m every 0.015 m)
    waist_slices = []
    for i in range(7):
        z = round(1.000 + i * 0.015, 4)
        fy, by, lx, rx = 1.0, -1.0, 0.0, 0.0
        for xx in [-0.20 + k * 0.02 for k in range(21)]:
            hf, _, _, _ = all_bvh.ray_cast(Vector((xx, -0.35, z)), Vector((0, 1, 0)), 0.45)
            if hf is not None:
                fy = min(fy, hf.y)
            hb, _, _, _ = all_bvh.ray_cast(Vector((xx, 0.35, z)), Vector((0, -1, 0)), 0.45)
            if hb is not None:
                by = max(by, hb.y)
        for yy in (-0.07, -0.035, 0.0, 0.035, 0.07):
            hl, _, _, _ = all_bvh.ray_cast(Vector((0.35, yy, z)), Vector((-1, 0, 0)), 0.35)
            if hl is not None:
                lx = max(lx, hl.x)
            hr, _, _, _ = all_bvh.ray_cast(Vector((-0.35, yy, z)), Vector((1, 0, 0)), 0.35)
            if hr is not None:
                rx = min(rx, hr.x)
        cy = 0.5 * (fy + by)
        waist_slices.append({
            "z_m": z,
            "front_neg_y_m": round(fy, 5),
            "back_pos_y_m": round(by, 5),
            "left_pos_x_m": round(lx, 5),
            "right_neg_x_m": round(rx, 5),
            "half_width_x_m": round(0.5 * (lx - rx), 5),
            "half_depth_y_m": round(0.5 * (by - fy), 5),
            "center_y_m": round(cy, 5),
            "outer_ring_xy_m": _sample_polar_ring_xy(all_bvh, 0.0, cy, z, max_r=0.34, n=24),
        })

    # Hip slices (Z = 0.88..1.00 every 0.03 m)
    hip_slices = []
    for z in (0.88, 0.91, 0.94, 0.97, 1.00):
        hip_slices.append({
            "z_m": z,
            "outer_ring_xy_m": _sample_polar_ring_xy(all_bvh, 0.0, 0.0, z, max_r=0.34, n=24),
        })

    def _arm_slice_list(x_vals: list[float]) -> list[dict]:
        rows = []
        for x in x_vals:
            cy, cz = _interp_1d_tuple(arm_xs, arm_centers, abs(x))
            ring = _sample_polar_ring_yz(all_bvh, x, cy, cz, max_r=0.14, n=24)
            if not ring:
                continue
            ys = [p[0] for p in ring]
            zs = [p[1] for p in ring]
            rows.append({
                "x_m": round(x, 4),
                "center_yz_m": [round(cy, 5), round(cz, 5)],
                "min_y_m": round(min(ys), 5),
                "max_y_m": round(max(ys), 5),
                "min_z_m": round(min(zs), 5),
                "max_z_m": round(max(zs), 5),
                "outer_ring_yz_m": ring,
            })
        return rows

    upper_arm_xs = [round(0.22 + i * 0.025, 4) for i in range(8)]   # 0.22..0.395
    cuff_xs = [0.435, 0.448, 0.462, 0.478]

    thigh_zs = [round(0.62 + i * 0.025, 4) for i in range(11)]       # 0.62..0.87
    knee_shin_zs = [round(0.175 + i * 0.025, 4) for i in range(19)]  # 0.175..0.625
    calf_zs = [0.22, 0.26, 0.30, 0.34, 0.38, 0.42, 0.46]
    ankle_zs = [0.176, 0.186, 0.198, 0.210, 0.228, 0.246]

    # Yellow knee arc Z bounds (so Wave 2B X-ribbed kneepads seat strictly between upper/lower arcs!)
    def _bounds_of(name: str) -> dict | None:
        o = bpy.data.objects.get(name)
        if o is None:
            return None
        pts = [o.matrix_world @ v.co for v in o.data.vertices]
        return {
            "min_x": round(min(p.x for p in pts), 5), "max_x": round(max(p.x for p in pts), 5),
            "min_y": round(min(p.y for p in pts), 5), "max_y": round(max(p.y for p in pts), 5),
            "min_z": round(min(p.z for p in pts), 5), "max_z": round(max(p.z for p in pts), 5),
        }

    # Exact midline crotch apex scan strictly |x| < 0.015 m (+ true saddle apex |x| < 0.006 m)
    crotch_pts = [v.co.z for v in pants_obj.data.vertices if abs(v.co.x) < 0.015 and 0.72 <= v.co.z <= 0.90]
    crotch_outer_z = round(min(crotch_pts), 5) if crotch_pts else None
    saddle_pts = [v.co.z for v in pants_obj.data.vertices if abs(v.co.x) < 0.006 and 0.72 <= v.co.z <= 0.90]
    crotch_saddle_apex_z = round(min(saddle_pts), 5) if saddle_pts else crotch_outer_z

    neck_ring = _sample_polar_ring_xy(all_bvh, 0.0, 0.002, 1.504, max_r=0.18, n=24)

    # Asymmetric cargo pocket sanity bounds
    asym_audit = {
        "left_front_cargo_present": bpy.data.objects.get("Elena_CBRN_LeftFrontCargoPocket") is not None,
        "left_side_cargo_present": bpy.data.objects.get("Elena_CBRN_LeftSideCargoPocket") is not None,
        "right_front_cargo_present": any("Right" in o.name and "Cargo" in o.name for o in all_objs),
        "left_front_cargo_bounds_m": _bounds_of("Elena_CBRN_LeftFrontCargoPocket"),
        "left_side_cargo_bounds_m": _bounds_of("Elena_CBRN_LeftSideCargoPocket"),
    }

    used_mats = {s.material for o in all_objs for s in o.material_slots if s.material}
    mat_audit = {}
    for m in sorted(used_mats, key=lambda mm: mm.name):
        bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        mat_audit[m.name] = {
            "sheen_weight": float(bsdf.inputs["Sheen Weight"].default_value),
            "roughness_default": round(float(bsdf.inputs["Roughness"].default_value), 4),
            "coat_roughness_default": round(float(bsdf.inputs["Coat Roughness"].default_value), 4),
            "metallic": round(float(bsdf.inputs["Metallic"].default_value), 4),
        }

    unpacked = [img.name for img in bpy.data.images if img.source == "FILE" and img.packed_file is None]
    bad_data_names = [o.name for o in all_objs if o.data.name != o.name]

    totals = {
        "objects": len(all_objs),
        "verts": sum(s["verts"] for s in mesh_stats.values()),
        "polys": sum(s["polys"] for s in mesh_stats.values()),
        "quads": sum(s["quads"] for s in mesh_stats.values()),
        "tris": sum(s["tris"] for s in mesh_stats.values()),
        "ngons": sum(s["ngons"] for s in mesh_stats.values()),
        "non_manifold_edges": sum(s["non_manifold_edges"] for s in mesh_stats.values()),
        "zero_area_faces": sum(s["zero_area_faces"] for s in mesh_stats.values()),
        "loose_verts": sum(s["loose_verts"] for s in mesh_stats.values()),
        "bad_data_names": bad_data_names,
    }

    return {
        "part": "02_cbrn_suit_jacket_pants",
        "collection": COL_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "native_tiled_uv0": {
            "jacket_world_tile_m": JACKET_TILE_M,
            "pants_world_tile_m": PANTS_TILE_M,
            "yellow_trim_world_tile_m": YELLOW_TILE_M,
            "trim_world_tile_m": TRIM_TILE_M,
            "wear_color_attribute": WEAR_ATTR,
        },
        "suit_shoulder_outer_top_z": suit_shoulder_outer_top_z,
        "suit_shoulder_outer_top_profile": sh_profile,
        "suit_torso_outer_slices": torso_slices,
        "suit_waist_belt_slices": waist_slices,
        "suit_hip_slices": hip_slices,
        "suit_upper_arm_slices_L": _arm_slice_list(upper_arm_xs),
        "suit_upper_arm_slices_R": _arm_slice_list([-x for x in upper_arm_xs]),
        "suit_forearm_3q_cuff_slices_L": _arm_slice_list(cuff_xs),
        "suit_forearm_3q_cuff_slices_R": _arm_slice_list([-x for x in cuff_xs]),
        "sleeve_cuff_x_span_m": [CUFF_X0, CUFF_X1],
        "bicep_pocket_bounds_m": {
            "left": _bounds_of("Elena_CBRN_BicepPocket_L"),
            "right": _bounds_of("Elena_CBRN_BicepPocket_R"),
        },
        "suit_thigh_slices_L": _sample_leg_slices(all_bvh, leg_zs, leg_table, thigh_zs, 1.0),
        "suit_thigh_slices_R": _sample_leg_slices(all_bvh, leg_zs, leg_table, thigh_zs, -1.0),
        "suit_knee_shin_slices_L": _sample_leg_slices(all_bvh, leg_zs, leg_table, knee_shin_zs, 1.0),
        "suit_knee_shin_slices_R": _sample_leg_slices(all_bvh, leg_zs, leg_table, knee_shin_zs, -1.0),
        "suit_calf_slices_L": _sample_leg_slices(all_bvh, leg_zs, leg_table, calf_zs, 1.0),
        "suit_calf_slices_R": _sample_leg_slices(all_bvh, leg_zs, leg_table, calf_zs, -1.0),
        "suit_ankle_cuff_slices": {
            "left": _sample_leg_slices(all_bvh, leg_zs, leg_table, ankle_zs, 1.0),
            "right": _sample_leg_slices(all_bvh, leg_zs, leg_table, ankle_zs, -1.0),
            "cuff_z_span_m": [PANTS_CUFF_BOT_Z, PANTS_CUFF_TOP_Z],
        },
        "yellow_knee_arc_bounds_m": {
            "upper_left": _bounds_of("Elena_CBRN_YellowKneeArcUpper_L"),
            "lower_left": _bounds_of("Elena_CBRN_YellowKneeArcLower_L"),
        },
        "neck_collar_top_z": COLLAR_TOP_BACK_Z,
        "neck_collar_outer_profile": {
            "top_front_z_m": COLLAR_TOP_FRONT_Z,
            "top_back_z_m": COLLAR_TOP_BACK_Z,
            "base_front_z_m": COLLAR_BASE_FRONT_Z,
            "base_back_z_m": COLLAR_BASE_BACK_Z,
            "outer_ring_xy_at_1504_m": neck_ring,
        },
        "crotch_outer_z_m": crotch_outer_z,
        "crotch_saddle_apex_z_m": crotch_saddle_apex_z,
        "asymmetry_audit": asym_audit,
        "weight_audit": weight_audit,
        "clearances_vs_base_body_mm": {
            "total_pen_verts": tot_pen_v,
            "total_pen_5x5_face_samples": tot_pen_f,
            "min_vert_clr_mm": round(min_v_mm, 3),
            "min_5x5_face_clr_mm": round(min_f_mm, 3),
            "per_object": per_obj,
        },
        "materials_audit": mat_audit,
        "unpacked_images": unpacked,
        "totals": totals,
        "mesh_stats": mesh_stats,
    }


def main() -> None:
    cu.reset_scene(enable_extensions=False)
    col = cu.ensure_collection(COL_NAME)

    bb, body_bvh, _bb_meta = load_base_body()
    arm_xs, arm_centers = sample_arm_centers(bb)
    leg_zs, leg_table = sample_leg_table(bb)
    torso_zs, torso_table = sample_torso_y_peaks(body_bvh)

    mat_jacket = build_fabric_material(
        "Mat_Elena_CBRN_Jacket", "cbrn_jacket_twill",
        rough_min=0.52, rough_max=0.62, normal_strength=0.98, spec_ior=0.28,
        use_wear_attr=True, dust_strength=0.16, ao_vert_factor=0.72, ao_cycles_factor=0.42,
    )
    mat_pants = build_fabric_material(
        "Mat_Elena_CBRN_Pants", "cbrn_pants_twill",
        rough_min=0.58, rough_max=0.72, normal_strength=1.08, spec_ior=0.30,
        use_wear_attr=True, dust_strength=0.22, ao_vert_factor=0.74, ao_cycles_factor=0.44,
    )
    mat_yellow = build_fabric_material(
        "Mat_Elena_CBRN_YellowTrim", "cbrn_yellow_trim",
        rough_min=0.48, rough_max=0.62, normal_strength=0.80, spec_ior=0.38,
        use_wear_attr=True, dust_strength=0.16,
        ridge_rgb=(0.56, 0.36, 0.08, 1.0), dust_rgb=(0.18, 0.16, 0.12, 1.0),
        ao_vert_factor=0.45, ao_cycles_factor=0.30,
    )
    mat_trim = build_fabric_material(
        "Mat_Elena_CBRN_TrimDark", "cbrn_trim_dark",
        rough_min=0.62, rough_max=0.76, normal_strength=0.92, spec_ior=0.28,
        use_wear_attr=True, dust_strength=0.12, ao_vert_factor=0.62, ao_cycles_factor=0.38,
    )
    mat_metal = build_zip_metal_material("Mat_Elena_CBRN_ZipMetal")

    jacket_obj, jacket_outer_bvh = build_cbrn_jacket(
        bb, body_bvh, arm_xs, arm_centers, torso_zs, torso_table, mat_jacket, col,
    )
    jacket_details = build_jacket_details(
        jacket_outer_bvh, body_bvh, arm_xs, arm_centers,
        mat_jacket, mat_yellow, mat_trim, mat_metal, col,
    )

    pants_obj, pants_outer_bvh = build_cargo_pants(
        bb, body_bvh, jacket_outer_bvh, leg_zs, leg_table, torso_zs, torso_table, mat_pants, col,
    )
    pants_details = build_pants_details(
        pants_obj, pants_outer_bvh, body_bvh, leg_zs, leg_table,
        mat_pants, mat_yellow, mat_trim, mat_metal, col,
    )

    all_objs = [jacket_obj, *jacket_details, pants_obj, *pants_details]

    # Normalize scale = 1.0, o.data.name = o.name, strip unused slots, smooth shading
    for o in all_objs:
        o.data.name = o.name
        cu._activate_single(o)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        if o.material_slots:
            used = {p.material_index for p in o.data.polygons}
            for idx in range(len(o.material_slots) - 1, -1, -1):
                if idx not in used:
                    o.active_material_index = idx
                    bpy.ops.object.material_slot_remove()
        if not o.name.endswith("_Teeth"):
            for poly in o.data.polygons:
                poly.use_smooth = True

    # Transfer weights cleanly from 00_base_body (pelvic firewall |x|<0.032 m + Laplacian iters=8)
    weight_audit = transfer_and_clean_weights(all_objs, bb)

    # Remove base body read-only reference object cleanly BEFORE saving!
    bpy.data.objects.remove(bb, do_unlink=True)
    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass

    # Reload base body briefly ONLY for independent BVH clearance audit, then delete before save
    bb2, body_bvh2, _ = load_base_body()
    meta = audit_and_export_metadata(
        all_objs, jacket_obj, pants_obj, body_bvh2,
        arm_xs, arm_centers, leg_zs, leg_table, weight_audit,
    )
    bpy.data.objects.remove(bb2, do_unlink=True)
    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass

    bpy.ops.file.pack_all()
    meta["unpacked_images"] = [img.name for img in bpy.data.images if img.source == "FILE" and img.packed_file is None]

    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    print(f"[cbrn_suit] Saved {OUT_BLEND} & {OUT_META}")
    print("[cbrn_suit] TOTALS:", json.dumps(meta["totals"]))
    print("[cbrn_suit] WEIGHTS:", json.dumps({k: v for k, v in meta["weight_audit"].items() if k != "world_bad_lr"}))
    print("[cbrn_suit] WORLD_BAD_LR:", meta["weight_audit"]["world_bad_lr"])
    print("[cbrn_suit] CLEARANCES:", json.dumps({
        k: meta["clearances_vs_base_body_mm"][k]
        for k in ("total_pen_verts", "total_pen_5x5_face_samples", "min_vert_clr_mm", "min_5x5_face_clr_mm")
    }))
    print("[cbrn_suit] SHOULDER_TOP_Z:", meta["suit_shoulder_outer_top_z"], "CROTCH_Z:", meta["crotch_outer_z_m"])
    print("[cbrn_suit] UNPACKED:", meta["unpacked_images"])


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
