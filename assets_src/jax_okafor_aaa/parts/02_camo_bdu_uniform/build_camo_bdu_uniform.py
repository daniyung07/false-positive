"""Build #05 Jax 'Rhino' Okafor (1.95 m) Urban Digital Camo Ripstop BDU Combat Shirt
& Loose Heavy Tactical Cargo Pants with Complete Wave 2B Mating Datums.

Outputs (strictly inside assets_src/jax_okafor_aaa/parts/02_camo_bdu_uniform/):
  - camo_bdu_uniform.blend  (isolated collection PART_CAMO_BDU_UNIFORM, packed 2K PBR PNGs)
  - metadata.json           (FULL Wave 2B mating datums for 03, 04, 05, 06 + BVH audit)

Inputs (read-only):
  - assets_src/jax_okafor_aaa/parts/00_base_body/{base_body.blend,metadata.json}
  - assets_src/jax_okafor_aaa/blueprint.json
  - textures/{urban_camo_ripstop,camo_trim_dark,bdu_button_matte}_{albedo,normal,roughness}.png

Hard laws honored strictly (Blender 5.3.1):
  - Separate pure-quad watertight double-walled shells (`Jax_BDU_Shirt` tucked into `Jax_BDU_CargoPants`),
    extracted cleanly from `Jax_BaseBody` quad manifold -> ZERO armhole gaps, ZERO crotch pinches,
    pure quads (`nm=0, za=0, lv=0`), exact `X = 0.000000` L<->R symmetry, applied scale `1.0`.
  - Native tiled 2K urban digital camo ripstop (`WORLD_TILE_M = 0.440 m`, `#141517/#2D2F30/#565857/#8F918C`),
    OpenGL +Y normal maps, roughness `[0.78, 0.92]`, `sheen = 0.0`, `coat_roughness >= 0.45`,
    linear `FLOAT_COLOR` `camo_wear` vertex attribute (R=scuff/dust wear, G=fold/seam AO, B=ridge lift).
  - Flush center-front fly placket & bar-tack tab seated 100% flush onto parent placket surface
    (ZERO floating crotch air-bridging!).
  - 0 BVH vertex + 0 5x5 bilinear face-sample penetrations vs `00_base_body`.
  - Complete Wave 2B mating datums exported for `03` gloves, `04` vest/pauldrons/elbow pads,
    `05` drop-leg thigh rigs & waist belt, `06` knee caps/shin greaves/boots.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/jax_okafor_aaa/parts/02_camo_bdu_uniform/build_camo_bdu_uniform.py
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
TEX_DIR = PART_DIR / "textures"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
BASE_BODY_META = ASSET_DIR / "parts" / "00_base_body" / "metadata.json"
OUT_BLEND = PART_DIR / "camo_bdu_uniform.blend"
OUT_META = PART_DIR / "metadata.json"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu  # noqa: E402

COL_NAME = "PART_CAMO_BDU_UNIFORM"
WEAR_ATTR = "camo_wear"

WORLD_TILE_M = 0.440
TRIM_TILE_M = 0.240

# Calibrated spatial datums for Jax 'Rhino' Okafor (1.95 m helmeted / 1.925 m bare)
# From 00_base_body/metadata.json:
#   bare_sole_z=0.036, crotch_z=0.83231, hips_z=1.05855, knee_z=0.55536,
#   ankle_z=0.13098, shoulder_top_z=1.63383, shoulder_outer_x=0.30604,
#   elbow_x=0.52813, wrist_x=0.83473, neck_z=1.65141, chin_z=1.66823
SHIRT_BOT_Z = 1.000         # tucked inside cargo pants waistband (1.016..1.074)
SHIRT_NECK_BASE_Z = 1.640   # base seam tucked inside raised stub collar (above 1.634 trap crest!)
COLLAR_TOP_FRONT_Z = 1.648  # >= 20 mm below chin_z=1.66823
COLLAR_TOP_BACK_Z = 1.656   # raised tactical stub collar mating into 01 balaclava & 04 collar
WRIST_CUFF_X0 = 0.788       # proximal seam of tailored sleeve wrist cuff band
WRIST_CUFF_X1 = 0.830       # distal cuff edge (wrist_x=0.83473; mates inside 03 glove cuff)

PANTS_WAIST_TOP_Z = 1.072   # cargo pants waistband top (right under 04 vest bottom edge)
PANTS_WAIST_BOT_Z = 1.022   # waistband bottom seam
PANTS_CUFF_BOT_Z = 0.172    # bloused trouser cuff hem (within 0.16..0.22 m for 06 greaves & boots)
PANTS_CUFF_TOP_Z = 0.204    # ankle cuff band top seam

FLY_BOT_Z = 0.908           # straight tailored J-stitch fly ending cleanly above thigh split
FLY_TOP_Z = 1.068
FLY_HALF_W = 0.020


# ---------------------------------------------------------------------------
# 1. Math, Noise & Cloth Fold Helpers
# ---------------------------------------------------------------------------

def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _smoothstep(e0: float, e1: float, x: float) -> float:
    if abs(e1 - e0) < 1e-8:
        return 1.0 if x >= e1 else 0.0
    t = _clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _bell(x: float, center: float, half_w: float) -> float:
    d = abs(x - center) / max(1e-6, half_w)
    if d >= 1.0:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * d))


def _gauss(x: float, mu: float, sigma: float) -> float:
    t = (x - mu) / max(1e-6, sigma)
    return math.exp(-0.5 * t * t)


def _nyco_fold(phase: float, sharp: float = 0.60) -> float:
    """Heavy 50/50 NyCo ripstop cloth pillow crest / crisp crease valley in [-1, 1]."""
    s = abs(math.sin(phase * 0.5))
    return (s ** sharp) * 2.0 - 1.0


def _mottle_3d(x: float, y: float, z: float) -> float:
    a = 0.5 + 0.5 * math.sin(x * 16.7 + z * 12.1 + 1.05 * math.cos(y * 19.3 - z * 8.9))
    b = 0.5 + 0.5 * math.cos(y * 31.2 - z * 24.4 + 0.90 * math.sin(x * 27.5 + y * 14.8))
    c = 0.5 + 0.5 * math.sin(x * 48.1 - y * 39.3 + z * 43.2)
    return _clamp(0.45 * a + 0.35 * b + 0.20 * c, 0.0, 1.0)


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
    t = (q - keys[lo]) / max(1e-8, keys[hi] - keys[lo])
    v0, v1 = vals[lo], vals[hi]
    return tuple(a * (1.0 - t) + b * t for a, b in zip(v0, v1))


def _load_image_packed(filename: str, colorspace: str) -> bpy.types.Image:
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


# ---------------------------------------------------------------------------
# 2. PBR Material Builders (Packed 2K Maps + `camo_wear` FLOAT_COLOR)
# ---------------------------------------------------------------------------

def build_camo_pbr_material(
    name: str,
    prefix: str,
    rough_min: float = 0.78,
    rough_max: float = 0.92,
    normal_strength: float = 1.08,
    use_wear_attr: bool = True,
    dust_strength: float = 0.24,
    ao_vert_factor: float = 0.78,
    ao_cycles_factor: float = 0.45,
    spec_ior: float = 0.26,
) -> bpy.types.Material:
    """Matte 50/50 NyCo urban digital camo ripstop Principled BSDF (sheen=0.0, rough in [0.78, 0.92])."""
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

        # Subtle fold-ridge wear lift (B)
        mul_ridge = nt.nodes.new("ShaderNodeMath")
        mul_ridge.operation = "MULTIPLY"
        mul_ridge.inputs[1].default_value = 0.16
        mul_ridge.location = (-460, 680)
        nt.links.new(sep.outputs["Blue"], mul_ridge.inputs[0])

        mix_ridge = nt.nodes.new("ShaderNodeMix")
        mix_ridge.data_type = "RGBA"
        mix_ridge.blend_type = "MIX"
        mix_ridge.location = (-280, 560)
        nt.links.new(mul_ridge.outputs["Value"], mix_ridge.inputs["Factor"])
        nt.links.new(color_out, mix_ridge.inputs["A"])
        mix_ridge.inputs["B"].default_value = (0.28, 0.29, 0.28, 1.0)

        # Subtle knee/elbow/cuff urban concrete dust rub (R)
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
        mix_dust.inputs["B"].default_value = (0.145, 0.142, 0.132, 1.0)

        # Crease & seam AO darkening (G)
        mix_vao = nt.nodes.new("ShaderNodeMix")
        mix_vao.data_type = "RGBA"
        mix_vao.blend_type = "MULTIPLY"
        mix_vao.inputs["Factor"].default_value = ao_vert_factor
        mix_vao.location = (40, 280)
        nt.links.new(mix_dust.outputs["Result"], mix_vao.inputs["A"])
        nt.links.new(sep.outputs["Green"], mix_vao.inputs["B"])
        color_out = mix_vao.outputs["Result"]

        # Slight extra matte roughness on dusty rubbed knees/cuffs
        mul_dr = nt.nodes.new("ShaderNodeMath")
        mul_dr.operation = "MULTIPLY"
        mul_dr.inputs[1].default_value = 0.045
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
    ao_node.inputs["Distance"].default_value = 0.06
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


def build_button_material(name: str = "Mat_Jax_BDU_Button") -> bpy.types.Material:
    """Matte dark slate melamine tactical BDU pocket/cuff button (sheen=0.0)."""
    mat, nt, bsdf, _ = cu._new_material(name)
    uv = nt.nodes.new("ShaderNodeTexCoord")
    uv.location = (-900, 0)

    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.image = _load_image_packed("bdu_button_matte_albedo.png", "sRGB")
    t_alb.location = (-600, 220)
    nt.links.new(uv.outputs["UV"], t_alb.inputs["Vector"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.image = _load_image_packed("bdu_button_matte_roughness.png", "Non-Color")
    t_rgh.location = (-600, -40)
    nt.links.new(uv.outputs["UV"], t_rgh.inputs["Vector"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.image = _load_image_packed("bdu_button_matte_normal.png", "Non-Color")
    t_nrm.location = (-600, -300)
    nt.links.new(uv.outputs["UV"], t_nrm.inputs["Vector"])

    nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])
    clamp_r = nt.nodes.new("ShaderNodeClamp")
    clamp_r.inputs["Min"].default_value = max(cu.MIN_ROUGHNESS, 0.46)
    clamp_r.inputs["Max"].default_value = 0.65
    clamp_r.location = (-260, -40)
    nt.links.new(t_rgh.outputs["Color"], clamp_r.inputs["Value"])
    nt.links.new(clamp_r.outputs["Result"], bsdf.inputs["Roughness"])

    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.inputs["Strength"].default_value = 0.85
    nrm.location = (-260, -280)
    nt.links.new(t_nrm.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.45
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.0
    bsdf.inputs["Coat Roughness"].default_value = max(cu.MIN_COAT_ROUGHNESS, 0.45)
    return cu.enforce_pbr_invariants(mat)


def evaluate_camo_wear(
    p: Vector,
    trough: float = 0.0,
    crest: float = 0.0,
    seam_ao: float = 0.0,
) -> tuple[float, float, float, float]:
    """Per-vertex `camo_wear` FLOAT_COLOR (R=dust/rub, G=crease/seam AO, B=ridge lift, A=1)."""
    ax = abs(p.x)
    y = p.y
    z = p.z
    m = _mottle_3d(p.x * 0.85 + 0.15, p.y * 0.85, p.z * 0.85)
    is_front = _smoothstep(0.05, -0.04, y)
    is_back = _smoothstep(-0.02, 0.07, y)

    knee_dust = 0.65 * _gauss(z, 0.54, 0.11) * (0.45 + 0.55 * is_front)
    cuff_dust = 0.72 * _smoothstep(0.32, 0.172, z)
    elbow_dust = 0.48 * _gauss(ax, 0.53, 0.08) * _smoothstep(1.42, 1.56, z)
    seat_dust = 0.36 * _gauss(z, 0.90, 0.09) * is_back
    dust = _clamp(max(knee_dust, cuff_dust, elbow_dust, seat_dust) * (0.45 + 0.65 * m), 0.0, 0.85)

    ao = 1.03
    ao -= 0.28 * trough
    ao -= 0.25 * seam_ao
    ao -= _gauss(z, 1.47, 0.055) * _gauss(ax, 0.21, 0.045) * 0.18  # armpit AO
    ao -= _gauss(z, 0.815, 0.050) * _smoothstep(0.095, 0.010, ax) * 0.16  # crotch AO
    ao -= _gauss(z, PANTS_WAIST_BOT_Z, 0.018) * 0.14  # under-waistband shadow
    ao += 0.05 * crest
    ao = _clamp(ao, 0.54, 1.04)

    ridge = _clamp(crest * 0.90 + 0.04 * (1.0 - trough), 0.0, 1.0)
    return (dust, ao, ridge, 1.0)


# ---------------------------------------------------------------------------
# 3. Reference Body Loading & Axis/Profile Sampling
# ---------------------------------------------------------------------------

def load_base_body() -> tuple[bpy.types.Object, BVHTree, dict]:
    meta = json.loads(BASE_BODY_META.read_text(encoding="utf-8"))
    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if n == "Jax_BaseBody"]
    bb = dt.objects[0]
    bpy.context.scene.collection.objects.link(bb)
    bb.hide_render = True
    bvh = cu.build_bvh_from_object(bb, evaluated=False)
    return bb, bvh, meta


def sample_arm_centers(bb: bpy.types.Object) -> tuple[list[float], list[tuple[float, float]]]:
    """Sample Left (+X) arm center (y, z) spine across X = 0.22..0.85 m."""
    xs = [round(0.22 + i * 0.025, 4) for i in range(26)]
    verts = [bb.matrix_world @ v.co for v in bb.data.vertices]
    centers: list[tuple[float, float]] = []
    for x in xs:
        band = [p for p in verts if abs(p.x - x) < 0.020 and p.z > 1.44]
        if band:
            cy = 0.5 * (min(p.y for p in band) + max(p.y for p in band))
            cz = 0.5 * (min(p.z for p in band) + max(p.z for p in band))
        else:
            cy, cz = 0.005, 1.569
        centers.append((cy, cz))
    # Smooth centerline slightly
    for _ in range(3):
        centers = [centers[0]] + [
            (0.25 * centers[i - 1][0] + 0.5 * centers[i][0] + 0.25 * centers[i + 1][0],
             0.25 * centers[i - 1][1] + 0.5 * centers[i][1] + 0.25 * centers[i + 1][1])
            for i in range(1, len(centers) - 1)
        ] + [centers[-1]]
    return xs, centers


def sample_leg_table(bb: bpy.types.Object) -> tuple[list[float], list[tuple[float, float, float, float]]]:
    """Sample Left (+X) leg center (cx, cy) and half-radii (rx, ry) across Z = 0.14..0.86 m."""
    zs = [round(0.14 + i * 0.025, 4) for i in range(30)]
    verts = [bb.matrix_world @ v.co for v in bb.data.vertices]
    table: list[tuple[float, float, float, float]] = []
    for z in zs:
        band = [p for p in verts if abs(p.z - z) < 0.022 and p.x > 0.015]
        if band:
            x0, x1 = min(p.x for p in band), max(p.x for p in band)
            y0, y1 = min(p.y for p in band), max(p.y for p in band)
            table.append((0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (x1 - x0), 0.5 * (y1 - y0)))
        else:
            table.append((0.145, 0.015, 0.06, 0.06))
    for _ in range(3):
        table = [table[0]] + [
            tuple(0.25 * table[i - 1][k] + 0.5 * table[i][k] + 0.25 * table[i + 1][k] for k in range(4))
            for i in range(1, len(table) - 1)
        ] + [table[-1]]
    return zs, table


def sample_torso_y_peaks(body_bvh: BVHTree) -> tuple[list[float], list[tuple[float, float]]]:
    """Sample front (-Y) and back (+Y) torso envelopes across Z = 0.80..1.66 m."""
    zs = [round(0.80 + i * 0.02, 4) for i in range(44)]
    table: list[tuple[float, float]] = []
    for z in zs:
        fy, by = 1.0, -1.0
        for xx in (-0.12, -0.08, -0.04, 0.0, 0.04, 0.08, 0.12):
            hf, _, _, _ = body_bvh.ray_cast(Vector((xx, -0.40, z)), Vector((0.0, 1.0, 0.0)), 0.55)
            if hf is not None:
                fy = min(fy, hf.y)
            hb, _, _, _ = body_bvh.ray_cast(Vector((xx, 0.40, z)), Vector((0.0, -1.0, 0.0)), 0.55)
            if hb is not None:
                by = max(by, hb.y)
        table.append((fy if fy < 0.2 else -0.10, by if by > -0.2 else 0.09))
    return zs, table


def _walk_boundary_rings(
    bm: bmesh.types.BMesh,
    seed_pred,
    max_rings: int = 24,
    max_ring_verts: int = 44,
) -> list[set[bmesh.types.BMVert]]:
    b_edges = [e for e in bm.edges if e.is_boundary and seed_pred(e)]
    ring = {v for e in b_edges for v in e.verts}
    if not ring:
        return []
    visited = set(ring)
    rings = [ring]
    for _ in range(max_rings - 1):
        nxt = set()
        for v in ring:
            for e in v.link_edges:
                ov = e.other_vert(v)
                if ov not in visited:
                    nxt.add(ov)
        if not nxt or len(nxt) > max_ring_verts:
            break
        visited |= nxt
        rings.append(nxt)
        ring = nxt
    return rings


def _enforce_exact_mirror_kdtree(bm: bmesh.types.BMesh) -> None:
    """Force mathematically exact X = 0.000000 L<->R mirror symmetry on symmetric BMesh shell."""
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
    """Apply Catmull-Clark Level 1 preserving material_index regions and pure-quad manifold."""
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
    extra_min_clr_m: float = 0.0025,
    extra_guard_z_min: float = -1e9,
    keep_side_below_z: float | None = None,
) -> None:
    """Turn open pure-quad garment shell into watertight double-walled pure-quad manifold."""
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
        # Never allow guard projection to collapse inner vertex onto outer vertex
        if (v.co - p_in).dot(n_out) < 0.0011:
            p_in = v.co - n_out * 0.0011
            loc, bn, _, _ = inner_bvh_guard.find_nearest(p_in)
            if loc is not None and bn is not None and (p_in - loc).dot(bn.normalized()) < 0.0030:
                p_in = loc + bn.normalized() * 0.0032
        if keep_side_below_z is not None and v.co.z < keep_side_below_z:
            sx = 1.0 if v.co.x >= 0.0 else -1.0
            if p_in.x * sx < 0.008:
                p_in.x = sx * 0.008
        if v.is_boundary:
            p_in = rim_clamp_fn(p_in, v.co)
        # Final micro-separation guarantee so sanitize_mesh(1e-6) cannot weld inner onto outer
        if (p_in - v.co).length < 0.0008:
            p_in = v.co - n_out * max(0.0012, thick_m * 0.5)
        iv = bm.verts.new(p_in)
        iv[wear_layer] = (0.10, 0.56, 0.0, 1.0)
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

    # Rounded 2-quad rim bevel along every open boundary loop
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
            mv[wear_layer] = (0.14, 0.72, 0.06, 1.0)
            mid_map[v.index] = mv

    for e in outer_boundary_edges:
        v0, v1 = e.verts[0], e.verts[1]
        lf = e.link_faces[0]
        f_verts = list(lf.verts)
        i0 = f_verts.index(v0)
        if f_verts[(i0 + 1) % len(f_verts)] == v1:
            a, b = v1, v0
        else:
            a, b = v0, v1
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

    # Guard against any sub-mm zero-area quads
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
    normal_blend: float = 0.35,
) -> bpy.types.Object:
    """Build a watertight beveled pure-quad fabric patch/flap/pocket seated flush onto target_bvh!

    Inner face sits at `-embed_m` relative to parent garment outer surface (strictly BVH-guarded
    outside `body_bvh` by >= +3.5 mm!) so patches NEVER float with air gaps or z-fight.
    """
    nu = len(grid_pts)
    nv = len(grid_pts[0])
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    wear_layer = bm.verts.layers.float_color.new(WEAR_ATTR)

    sx = -1.0 if mirror_x else 1.0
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
            orig = probe + rdir * 0.14
            hit, nrm, _, _ = target_bvh.ray_cast(orig, -rdir, 0.24)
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

    # Smooth sampled surface positions & normals to eliminate crease-driven patch ripples/flares
    for _ in range(smooth_passes):
        sp_next = [[surf_pos[i][j].copy() for j in range(nv)] for i in range(nu)]
        sn_next = [[surf_nrm[i][j].copy() for j in range(nv)] for i in range(nu)]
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

    # Compute world arc-length UVs so camo pixel scale stays 100% square & undistorted
    for i in range(nu):
        for j in range(nv):
            if i > 0:
                arc_u[i][j] = arc_u[i - 1][j] + (surf_pos[i][j] - surf_pos[i - 1][j]).length
            if j > 0:
                arc_v[i][j] = arc_v[i][j - 1] + (surf_pos[i][j] - surf_pos[i][j - 1]).length

    for i in range(nu):
        tu = i / max(1, nu - 1)
        eu = min(tu, 1.0 - tu)
        ro: list[bmesh.types.BMVert] = []
        ri: list[bmesh.types.BMVert] = []
        for j in range(nv):
            tv = j / max(1, nv - 1)
            ev = min(tv, 1.0 - tv)
            edge_dist = min(eu, ev)
            crown = _smoothstep(0.0, 0.18, edge_dist)
            local_lift = lift_m * (edge_bevel_taper + (1.0 - edge_bevel_taper) * crown)
            hit = surf_pos[i][j]
            nn = surf_nrm[i][j]

            po = hit + nn * (local_lift + thick_m)
            pi = hit - nn * embed_m

            # Guard inner face strictly outside 00_base_body (>= +3.2 mm)
            loc, bn, _, _ = body_bvh.find_nearest(pi)
            if loc is not None and bn is not None:
                bnu = bn.normalized()
                sd = (pi - loc).dot(bnu)
                if sd < 0.0034:
                    shift = bnu * (0.0036 - sd)
                    pi += shift
                    po += shift

            if mirror_x:
                po = Vector((-po.x, po.y, po.z))
                pi = Vector((-pi.x, pi.y, pi.z))

            vo = bm.verts.new(po)
            vi = bm.verts.new(pi)
            ao = _clamp(0.76 + 0.26 * crown, 0.62, 1.02)
            vo[wear_layer] = (0.12, ao, 0.18 * crown, 1.0)
            vi[wear_layer] = (0.08, 0.58, 0.0, 1.0)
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

    # Stitch all 4 perimeter rims cleanly with quads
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


# ---------------------------------------------------------------------------
# 4. BDU Combat Shirt (`Jax_BDU_Shirt`) + Stub Collar + Wrist Cuffs + Yoke
# ---------------------------------------------------------------------------

def build_bdu_shirt(
    bb: bpy.types.Object,
    body_bvh: BVHTree,
    arm_xs: list[float],
    arm_centers: list[tuple[float, float]],
    torso_zs: list[float],
    torso_table: list[tuple[float, float]],
    mat_camo: bpy.types.Material,
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, BVHTree, dict]:
    bm = bmesh.new()
    bm.from_mesh(bb.data)
    bm.transform(bb.matrix_world)

    keep = {
        f for f in bm.faces
        if SHIRT_BOT_Z <= f.calc_center_median().z <= 1.650 and abs(f.calc_center_median().x) <= 0.835
    }
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f not in keep], context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")

    def _clamp_shirt_bounds(p: Vector) -> Vector:
        q = p.copy()
        if abs(q.x) > 0.78:
            q.x = math.copysign(WRIST_CUFF_X1, q.x)
        elif q.z < 1.04:
            q.z = SHIRT_BOT_Z
        elif q.z > 1.625 and abs(q.x) < 0.095:
            q.z = SHIRT_NECK_BASE_Z
        return q

    for f in bm.faces:
        c = f.calc_center_median()
        if c.x > 0.305 and c.z > 1.44:
            f.material_index = 1
        elif c.x < -0.305 and c.z > 1.44:
            f.material_index = 2
        else:
            f.material_index = 0

    for v in bm.verts:
        if v.is_boundary:
            v.co = _clamp_shirt_bounds(v.co)

    bm = _subsurf_bmesh(bm, mat_camo, n_slots=3)

    vert_region: dict[int, int] = {}
    for v in bm.verts:
        if v.co.x > 0.305 and v.co.z > 1.44:
            vert_region[v.index] = 1
        elif v.co.x < -0.305 and v.co.z > 1.44:
            vert_region[v.index] = 2
        else:
            vert_region[v.index] = 0

    for v in bm.verts:
        if v.is_boundary:
            v.co = _clamp_shirt_bounds(v.co)

    # Relax sharp pec/abs grooves slightly before expanding -> authentic heavy ripstop BDU drape
    for _ in range(10):
        nxt: dict[int, Vector] = {}
        for v in bm.verts:
            if v.is_boundary or vert_region[v.index] != 0:
                continue
            if abs(v.co.x) < 0.24 and 1.10 <= v.co.z <= 1.56:
                nbs = [e.other_vert(v).co for e in v.link_edges]
                if nbs:
                    avg = sum(nbs, Vector((0, 0, 0))) / len(nbs)
                    nxt[v.index] = v.co.lerp(avg, 0.34)
        for v in bm.verts:
            if v.index in nxt:
                v.co = nxt[v.index]

    bm.normal_update()
    for v in bm.verts:
        p = v.co.copy()
        n = v.normal.normalized() if v.normal.length > 1e-5 else Vector((0, -1, 0))
        ax = abs(p.x)

        # Compute torso expansion
        fy_pk, by_pk = _interp_1d_tuple(torso_zs, torso_table, p.z)
        pt_t = p.copy()
        if pt_t.y > 0.02 and 1.04 <= pt_t.z <= 1.48 and ax < 0.16:
            w_sp = _smoothstep(0.16, 0.0, ax) * _bell(pt_t.z, 1.24, 0.22)
            lumbar_t = max(by_pk, 0.105 + 0.024 * _smoothstep(1.10, 1.42, pt_t.z))
            if lumbar_t > pt_t.y:
                pt_t.y = pt_t.y * (1.0 - 0.72 * w_sp) + lumbar_t * (0.72 * w_sp)
        if pt_t.y < -0.04 and 1.26 <= pt_t.z <= 1.52 and ax < 0.08:
            w_st = _smoothstep(0.08, 0.0, ax) * _bell(pt_t.z, 1.40, 0.13)
            if fy_pk < pt_t.y:
                pt_t.y = pt_t.y * (1.0 - 0.70 * w_st) + fy_pk * (0.70 * w_st)
        # Broaden waist/lats for heavy EOD-9 breacher loose BDU cut (eliminates tight hourglass taper!)
        waist_fill = _bell(pt_t.z, 1.15, 0.21)
        if ax > 0.06:
            pt_t.x += math.copysign(0.022 * waist_fill * _smoothstep(0.06, 0.14, ax), pt_t.x)
        if abs(pt_t.y) > 0.02:
            pt_t.y += math.copysign(0.008 * waist_fill, pt_t.y)
        t_tuck = _smoothstep(1.080, 1.015, pt_t.z)
        neck_w = _smoothstep(1.560, 1.630, pt_t.z) * _smoothstep(0.175, 0.085, ax)
        sh_w = _smoothstep(1.535, 1.605, pt_t.z) * _smoothstep(0.120, 0.230, ax)
        clr_t = (0.0175 * (1.0 - t_tuck) + 0.0085 * t_tuck)
        clr_t = clr_t * (1.0 - neck_w) + 0.0128 * neck_w
        clr_t = clr_t * (1.0 - 0.12 * sh_w)
        pt_t = pt_t + n * clr_t

        # Compute sleeve expansion (wide smooth blend across ax in [0.23..0.38] -> ZERO shoulder/back seam!)
        w_arm = _smoothstep(0.235, 0.375, ax) * _smoothstep(1.40, 1.48, p.z)
        if w_arm > 1e-4:
            cy, cz = _interp_1d_tuple(arm_xs, arm_centers, ax)
            dy, dz = p.y - cy, p.z - cz
            r_cur = math.hypot(dy, dz)
            theta = math.atan2(dz, -dy)
            under = max(0.0, -math.sin(theta))
            t_sh = _smoothstep(0.24, 0.36, ax)
            t_fore = _smoothstep(0.50, 0.76, ax)
            t_cuff = _smoothstep(0.755, WRIST_CUFF_X0 + 0.004, ax)
            pre_blouse = _bell(ax, 0.770, 0.028) * 0.0032
            clr_a = ((0.0160 + 0.0060 * t_sh - 0.0020 * t_fore + pre_blouse) * (1.0 - t_cuff)
                     + 0.0078 * t_cuff)
            sag = _smoothstep(0.28, 0.38, ax) * (1.0 - _smoothstep(0.73, WRIST_CUFF_X0, ax))
            clr_a += 0.0052 * sag * (under ** 1.35)
            pt_a = p.copy()
            if r_cur > 1e-5:
                r_floor = (0.056 * (1.0 - t_fore) + 0.044 * t_fore) * (1.0 - t_cuff) + 0.032 * t_cuff
                w_fl = 0.34 * t_sh * (1.0 - t_cuff)
                r_base = r_cur * (1.0 - w_fl) + max(r_cur, r_floor) * w_fl
                r_new = max(r_cur + clr_a, r_base + clr_a * 0.62)
                if ax >= WRIST_CUFF_X0:
                    r_new = r_cur + 0.0078
                pt_a.y = cy + (dy / r_cur) * r_new
                pt_a.z = cz + (dz / r_cur) * r_new
            else:
                pt_a = p + n * clr_a
            p = pt_t.lerp(pt_a, w_arm)
        else:
            p = pt_t

        if v.is_boundary:
            p = _clamp_shirt_bounds(p)
        v.co = p

    # Smooth shirt silhouette generously (eliminates shoulder/collarbone kinks & back scapula seam!)
    for _pass in range(10):
        nxt = {}
        for v in bm.verts:
            if v.is_boundary:
                continue
            nbs = [e.other_vert(v).co for e in v.link_edges]
            if nbs:
                avg = sum(nbs, Vector((0, 0, 0))) / len(nbs)
                w = 0.40 if vert_region[v.index] == 0 else 0.28
                nxt[v.index] = v.co.lerp(avg, w)
        for v in bm.verts:
            if v.index in nxt:
                v.co = nxt[v.index]

    # Sculpt authentic tailored-loose BDU shirt folds (armpits, upper arms, elbows, forearms!)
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
            phi = math.atan2(ax, -(p.y + 0.005))
            tuck_calm = _smoothstep(1.02, 1.12, p.z)
            sh_calm = 1.0 - 0.78 * _smoothstep(1.545, 1.605, p.z) * _smoothstep(0.08, 0.22, ax)
            calm = tuck_calm * sh_calm
            pit_env = _gauss(p.z, 1.46, 0.068) * _smoothstep(0.11, 0.24, ax)
            f_pit = _nyco_fold((p.z - 0.65 * ax) * 58.0, 0.56)
            ch_env = _bell(p.z, 1.28, 0.18)
            f_ch = _nyco_fold((p.z - 0.30 * ax) * 34.0 + 0.75 * math.cos(phi * 2.0), 0.62)
            raw = calm * (pit_env * 0.0036 * f_pit + ch_env * 0.0026 * f_ch)
            disp = raw
            trough = _clamp(-raw / 0.0040, 0.0, 0.85)
            crest = _clamp(raw / 0.0040, 0.0, 0.85)
        else:
            cy, cz = _interp_1d_tuple(arm_xs, arm_centers, ax)
            theta = math.atan2(p.z - cz, -(p.y - cy))
            front_in = max(0.0, math.cos(theta))
            top = max(0.0, math.sin(theta))
            sil = 0.74 + 0.26 * (1.0 - 0.6 * top)

            # Upper-arm diagonal pull creases from axilla
            e_ua = _bell(ax, 0.37, 0.095)
            f_ua = _nyco_fold((ax - 0.30) * 38.0 + 1.4 * math.sin(theta + 0.4), 0.58)
            # Elbow concentric flex compression pleats (X = 0.45..0.60 m!)
            e_el = _gauss(ax, 0.528, 0.062)
            f_el1 = _nyco_fold((ax - 0.528) * 62.0 + 1.65 * math.sin(theta), 0.54)
            f_el2 = _nyco_fold((ax - 0.520) * 36.0 - 1.40 * math.cos(theta + 0.3), 0.60)
            # Forearm diagonal gravity creases tapering to gathered wrist cuff
            e_fa = _bell(ax, 0.685, 0.090)
            f_fa = _nyco_fold((ax - 0.60) * 42.0 - 1.5 * math.sin(theta - 0.35) + 0.5 * math.cos(2.0 * theta), 0.60)
            # Wrist gather pleats just proximal to cuff band
            e_gath = _bell(ax, 0.772, 0.025)
            f_gath = _nyco_fold(theta * 12.0 + ax * 14.0, 0.58)

            raw = (
                e_ua * 0.0034 * f_ua
                + e_el * (0.0040 * f_el1 * (0.72 + 0.35 * front_in) + 0.0020 * f_el2)
                + e_fa * 0.0032 * f_fa
            ) * sil + e_gath * 0.0024 * f_gath
            disp = raw
            trough = _clamp(-raw / 0.0044, 0.0, 0.88)
            crest = _clamp(raw / 0.0044, 0.0, 0.88)
            seam_ao = max(seam_ao, _gauss(ax, WRIST_CUFF_X0, 0.008) * 0.58)

        new_p = p + n * disp
        if v.is_boundary:
            new_p = _clamp_shirt_bounds(new_p)
        v.co = new_p
        outer_wear[v.index] = evaluate_camo_wear(new_p, trough=trough, crest=crest, seam_ao=seam_ao)

    # Outer BVH clearance guard (>= +6.2 mm outside base body everywhere!)
    for _ in range(4):
        for v in bm.verts:
            loc, bn, _, _ = body_bvh.find_nearest(v.co)
            if loc is None or bn is None:
                continue
            bnu = bn.normalized()
            sd = (v.co - loc).dot(bnu)
            min_c = 0.0072 if abs(v.co.x) > 0.74 else 0.0068
            if sd < min_c:
                v.co = v.co + bnu * (min_c + 0.0003 - sd)
                if v.is_boundary:
                    v.co = _clamp_shirt_bounds(v.co)

    _enforce_exact_mirror_kdtree(bm)
    bm.normal_update()
    outer_bvh = BVHTree.FromBMesh(bm)

    # World-meter arclength UV0 (exact 0.440 m tile, zero stretched camo pixels!)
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
            fc = f.calc_center_median()
            is_front = fc.y <= 0.005
            for lp in f.loops:
                co = lp.vert.co
                x_s = co.x if is_front else -co.x
                y_rel = (-(co.y - 0.005)) if is_front else (co.y - 0.005)
                flank = max(0.0, 0.14 - max(0.0, y_rel)) * 0.65 * _smoothstep(0.08, 0.22, abs(x_s))
                s_h = x_s + math.copysign(flank, x_s)
                v_sh = 0.55 * _smoothstep(1.52, 1.62, co.z) * (co.y + 0.005)
                lp[uv_layer].uv = (s_h / WORLD_TILE_M, ((co.z - 0.95) + v_sh) / WORLD_TILE_M)
        else:
            raw_us, vs = [], []
            for lp in f.loops:
                co = lp.vert.co
                ax = abs(co.x)
                cy, cz = _interp_1d_tuple(arm_xs, arm_centers, ax)
                th = math.atan2(co.z - cz, -(co.y - cy))
                th_s = (th + 0.5 * math.pi) % (2.0 * math.pi)  # hide seam beneath armpit
                raw_us.append(th_s / (2.0 * math.pi))
                vs.append(ax / WORLD_TILE_M)
            if max(raw_us) - min(raw_us) > 0.5:
                raw_us = [u + 1.0 if u < 0.5 else u for u in raw_us]
            # Average sleeve circumference ~0.38 m -> 0.86 tiles around
            for lp, un, vv in zip(f.loops, raw_us, vs):
                lp[uv_layer].uv = (un * 0.86 + (0.31 if reg == 2 else 0.0), vv)

    def _rim_clamp(pi: Vector, po: Vector) -> Vector:
        q = pi.copy()
        if abs(po.x) > 0.78:
            q.x = math.copysign(WRIST_CUFF_X1, po.x)
        elif po.z < 1.04:
            q.z = SHIRT_BOT_Z
        elif po.z > 1.625 and abs(po.x) < 0.095:
            q.z = SHIRT_NECK_BASE_Z
        return q

    def _rim_push(mp: Vector, po: Vector) -> Vector:
        q = mp.copy()
        if abs(po.x) > 0.78:
            q.x += math.copysign(0.0008, po.x)
        elif po.z < 1.04:
            q.z -= 0.0008
        elif po.z > 1.625 and abs(po.x) < 0.095:
            q.z += 0.0008
        return q

    _double_wall_solidify(
        bm,
        thick_m=0.0022,
        uv_layer=uv_layer,
        wear_layer=wear_layer,
        inner_bvh_guard=body_bvh,
        min_in_clr_fn=lambda p: 0.0044 if abs(p.x) > 0.74 else (0.0072 if (p.z > 1.56 and abs(p.x) < 0.16) else 0.0038),
        rim_clamp_fn=_rim_clamp,
        rim_push_fn=_rim_push,
    )

    mesh = bpy.data.meshes.new("Jax_BDU_Shirt")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Jax_BDU_Shirt", mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat_camo)
    return obj, outer_bvh, {"verts": len(mesh.vertices), "polys": len(mesh.polygons)}


def build_shirt_details(
    shirt_outer_bvh: BVHTree,
    body_bvh: BVHTree,
    arm_xs: list[float],
    arm_centers: list[tuple[float, float]],
    mat_camo: bpy.types.Material,
    mat_trim: bpy.types.Material,
    mat_btn: bpy.types.Material,
    col: bpy.types.Collection,
) -> list[bpy.types.Object]:
    """Build raised stub collar, buttoned wrist cuffs, front shirt placket & shoulder yoke."""
    objs: list[bpy.types.Object] = []

    # 1. Raised tactical Mandarin stub collar (Z = 1.610..1.646 front / 1.654 back)
    n_ang = 56
    n_z = 8
    neck_cy = -0.012
    bm = bmesh.new()
    uv_l = bm.loops.layers.uv.new("UVMap")
    wear_l = bm.verts.layers.float_color.new(WEAR_ATTR)
    out_g, in_g = [], []
    for iz in range(n_z):
        uz = iz / (n_z - 1)
        ro, ri = [], []
        for ia in range(n_ang):
            phi = (2.0 * math.pi * ia) / n_ang
            dx = math.sin(phi)
            dy = -math.cos(phi)  # phi=0 -> front -Y
            t_back = _smoothstep(0.0, math.pi, abs(math.atan2(dx, -dy)))
            z_base = 1.620 + 0.008 * t_back
            z_top = COLLAR_TOP_FRONT_Z + (COLLAR_TOP_BACK_Z - COLLAR_TOP_FRONT_Z) * t_back
            z = z_base + uz * (z_top - z_base)
            # Sample strictly on cylindrical neck (z_ray=1.644) -> NEVER hits trapezius shelf!
            orig = Vector((dx * 0.16, neck_cy + dy * 0.16, 1.644))
            hit, _, _, _ = body_bvh.ray_cast(orig, Vector((-dx, -dy, 0.0)), 0.16)
            r_b = math.hypot(hit.x, hit.y - neck_cy) if hit is not None else 0.072
            r_b = min(r_b, 0.086)
            # Clean tailored collar standoff: snug at neck base, slightly flaring at top lip
            r_in = r_b + 0.0090 + 0.0030 * uz
            r_out = r_in + 0.0046
            po = Vector((dx * r_out, neck_cy + dy * r_out, z))
            pi = Vector((dx * r_in, neck_cy + dy * r_in, z))
            # Enforce exact X symmetry on collar
            loc, bn, _, _ = body_bvh.find_nearest(pi)
            if loc is not None and bn is not None:
                bnu = bn.normalized()
                sd = (pi - loc).dot(bnu)
                if sd < 0.0065:
                    sh = bnu * (0.0068 - sd)
                    pi += sh
                    po += sh
            vo = bm.verts.new(po)
            vi = bm.verts.new(pi)
            vo[wear_l] = (0.08, 0.86 + 0.14 * uz, 0.22 * math.sin(math.pi * uz), 1.0)
            vi[wear_l] = (0.08, 0.56, 0.0, 1.0)
            ro.append(vo)
            ri.append(vi)
        out_g.append(ro)
        in_g.append(ri)

    u_sc = 0.54 / WORLD_TILE_M
    v_sc = 0.046 / WORLD_TILE_M
    for iz in range(n_z - 1):
        v0, v1 = (iz / (n_z - 1)) * v_sc, ((iz + 1) / (n_z - 1)) * v_sc
        for ia in range(n_ang):
            nia = (ia + 1) % n_ang
            u0, u1 = (ia / n_ang) * u_sc + 0.17, ((ia + 1) / n_ang) * u_sc + 0.17
            fo = bm.faces.new((out_g[iz][ia], out_g[iz][nia], out_g[iz + 1][nia], out_g[iz + 1][ia]))
            fo.smooth = True
            for lp, uvc in zip(fo.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                lp[uv_l].uv = uvc
            fi = bm.faces.new((in_g[iz][nia], in_g[iz][ia], in_g[iz + 1][ia], in_g[iz + 1][nia]))
            fi.smooth = True
            for lp, uvc in zip(fi.loops, ((u1, v0), (u0, v0), (u0, v1), (u1, v1))):
                lp[uv_l].uv = uvc
    for ia in range(n_ang):
        nia = (ia + 1) % n_ang
        u0 = (ia / n_ang) * u_sc + 0.17
        u1 = ((ia + 1) / n_ang) * u_sc + 0.17
        fb = bm.faces.new((in_g[0][ia], in_g[0][nia], out_g[0][nia], out_g[0][ia]))
        ft = bm.faces.new((out_g[-1][ia], out_g[-1][nia], in_g[-1][nia], in_g[-1][ia]))
        for rf, vv in ((fb, 0.0), (ft, v_sc)):
            rf.smooth = True
            for lp, uvc in zip(rf.loops, ((u0, vv), (u1, vv), (u1, vv + 0.01), (u0, vv + 0.01))):
                lp[uv_l].uv = uvc
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _enforce_exact_mirror_kdtree(bm)
    m_col = bpy.data.meshes.new("Jax_BDU_StubCollar")
    bm.to_mesh(m_col)
    bm.free()
    o_col = bpy.data.objects.new("Jax_BDU_StubCollar", m_col)
    col.objects.link(o_col)
    o_col.data.materials.append(mat_camo)
    objs.append(o_col)

    # 2. Tailored wrist cuff bands (|X| = 0.788..0.830 m) + matte cuff button tab
    def _build_wrist_cuff(side_tag: str, sx: float) -> bpy.types.Object:
        bm_c = bmesh.new()
        uv_c = bm_c.loops.layers.uv.new("UVMap")
        wear_c = bm_c.verts.layers.float_color.new(WEAR_ATTR)
        n_x, n_a = 6, 40
        og, ig = [], []
        for ix in range(n_x):
            ux = ix / (n_x - 1)
            xa = WRIST_CUFF_X0 + ux * (WRIST_CUFF_X1 - WRIST_CUFF_X0)
            cy, cz = _interp_1d_tuple(arm_xs, arm_centers, xa)
            crown = math.sin(math.pi * ux)
            ro, ri = [], []
            for ia in range(n_a):
                ang = (2.0 * math.pi * ia) / n_a
                dy, dz = math.cos(ang), math.sin(ang)
                dr = Vector((0.0, dy, dz))
                # Ray-cast LEFT (+X) then mirror symmetrically
                hit, _, _, _ = shirt_outer_bvh.ray_cast(Vector((xa, cy, cz)) + dr * 0.12, -dr, 0.12)
                r_s = (hit - Vector((xa, cy, cz))).dot(dr) if hit is not None else 0.036
                r_in = r_s - 0.0005
                r_out = r_s + 0.0030 + 0.0010 * crown
                po = Vector((xa * sx, cy + dy * r_out, cz + dz * r_out))
                pi = Vector((xa * sx, cy + dy * r_in, cz + dz * r_in))
                loc, bn, _, _ = body_bvh.find_nearest(pi)
                if loc is not None and bn is not None:
                    bnu = bn.normalized()
                    sd = (pi - loc).dot(bnu)
                    if sd < 0.0046:
                        sh = bnu * (0.0048 - sd)
                        pi += sh
                        po += sh
                vo = bm_c.verts.new(po)
                vi = bm_c.verts.new(pi)
                vo[wear_c] = (0.14, 0.84 + 0.16 * crown, 0.25 * crown, 1.0)
                vi[wear_c] = (0.08, 0.58, 0.0, 1.0)
                ro.append(vo)
                ri.append(vi)
            og.append(ro)
            ig.append(ri)

        u_sc2 = 0.25 / WORLD_TILE_M
        v_sc2 = (WRIST_CUFF_X1 - WRIST_CUFF_X0) / WORLD_TILE_M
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
        mc = bpy.data.meshes.new(f"Jax_BDU_WristCuff_{side_tag}")
        bm_c.to_mesh(mc)
        bm_c.free()
        oc = bpy.data.objects.new(f"Jax_BDU_WristCuff_{side_tag}", mc)
        col.objects.link(oc)
        oc.data.materials.append(mat_camo)
        return oc

    objs.append(_build_wrist_cuff("L", 1.0))
    objs.append(_build_wrist_cuff("R", -1.0))

    # 3. Flush center-front shirt storm placket (Z = 1.055..1.622 m -> meets StubCollar base!)
    nu_p, nv_p = 6, 18
    gp_s, rd_s = [], []
    for i in range(nu_p):
        x = -0.020 + (i / (nu_p - 1)) * 0.040
        row_p, row_r = [], []
        for j in range(nv_p):
            z = 1.055 + (j / (nv_p - 1)) * (1.622 - 1.055)
            row_p.append(Vector((x, -0.18, z)))
            row_r.append(Vector((0.0, -1.0, 0.0)))
        gp_s.append(row_p)
        rd_s.append(row_r)
    objs.append(_create_surface_patch(
        "Jax_BDU_ShirtPlacket", shirt_outer_bvh, body_bvh, gp_s, rd_s,
        thick_m=0.0026, lift_m=0.0026, embed_m=0.0014,
        uv_scale_m=WORLD_TILE_M, uv_offset=(0.23, 0.41),
        mat=mat_camo, col=col, smooth_passes=1, normal_blend=0.45,
    ))

    # 4. Wrist cuff dark matte buttons (L & R, flush on dorsal-posterior outer cuff)
    cy_w, cz_w = _interp_1d_tuple(arm_xs, arm_centers, 0.808)
    for side_tag, sx in (("L", 1.0), ("R", -1.0)):
        hit, nrm, _, _ = shirt_outer_bvh.ray_cast(Vector((0.808, cy_w + 0.08, cz_w + 0.04)), Vector((0.0, -0.88, -0.45)).normalized(), 0.14)
        if hit is None:
            continue
        btn_pos = hit + nrm.normalized() * 0.0038
        btn_pos.x = abs(btn_pos.x) * sx
        btn_n = Vector((nrm.x * sx, nrm.y, nrm.z)).normalized()
        objs.append(_create_bdu_button(f"Jax_BDU_CuffButton_{side_tag}", btn_pos, btn_n, radius=0.0065, mat=mat_btn, col=col))

    return objs


def _create_bdu_button(
    name: str,
    pos: Vector,
    normal: Vector,
    radius: float,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Create a solid beveled pure-quad melamine 4-hole tactical button seated flush."""
    bm = bmesh.new()
    quat = normal.normalized().to_track_quat("Z", "X")
    xf = Matrix.Translation(pos) @ quat.to_matrix().to_4x4()
    segs = 8
    # Loft 5 beveled rings -> cap top & bottom with 3 pure quads each (zero tris, zero ngons!)
    r_prof = [
        (radius * 0.90, -0.0022),
        (radius * 1.00, 0.0002),
        (radius * 0.98, 0.0018),
        (radius * 0.72, 0.0022),
        (radius * 0.62, 0.0014),
    ]
    rings = []
    for rad, zz in r_prof:
        rings.append([
            bm.verts.new(xf @ Vector((rad * math.cos(2.0 * math.pi * k / segs), rad * math.sin(2.0 * math.pi * k / segs), zz)))
            for k in range(segs)
        ])
    for r0, r1 in zip(rings[:-1], rings[1:]):
        for k in range(segs):
            nk = (k + 1) % segs
            bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
    rt = rings[-1]
    rb = rings[0]
    for q in ((rt[0], rt[1], rt[2], rt[7]), (rt[7], rt[2], rt[3], rt[6]), (rt[6], rt[3], rt[4], rt[5])):
        bm.faces.new(q)
    for q in ((rb[7], rb[2], rb[1], rb[0]), (rb[6], rb[3], rb[2], rb[7]), (rb[5], rb[4], rb[3], rb[6])):
        bm.faces.new(q)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    uv_l = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        f.smooth = True
        for lp in f.loops:
            local = xf.inverted() @ lp.vert.co
            lp[uv_l].uv = (0.5 + local.x / (2.2 * radius), 0.5 + local.y / (2.2 * radius))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


# ---------------------------------------------------------------------------
# 5. Loose Heavy Tactical Cargo Pants (`Jax_BDU_CargoPants`) + Details
# ---------------------------------------------------------------------------

def build_cargo_pants(
    bb: bpy.types.Object,
    body_bvh: BVHTree,
    shirt_outer_bvh: BVHTree,
    leg_zs: list[float],
    leg_table: list[tuple[float, float, float, float]],
    torso_zs: list[float],
    torso_table: list[tuple[float, float]],
    mat_camo: bpy.types.Material,
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, BVHTree, dict]:
    bm = bmesh.new()
    bm.from_mesh(bb.data)
    bm.transform(bb.matrix_world)

    keep = {
        f for f in bm.faces
        if 0.165 <= f.calc_center_median().z <= 1.072 and abs(f.calc_center_median().x) <= 0.35
    }
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f not in keep], context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")

    def _clamp_pants_bounds(p: Vector) -> Vector:
        q = p.copy()
        if q.z > 1.02:
            q.z = PANTS_WAIST_TOP_Z
        elif q.z < 0.21:
            q.z = PANTS_CUFF_BOT_Z
        return q

    for f in bm.faces:
        c = f.calc_center_median()
        if c.z < 0.825:
            f.material_index = 3 if c.x >= 0.0 else 4
        else:
            f.material_index = 0

    for v in bm.verts:
        if v.is_boundary:
            v.co = _clamp_pants_bounds(v.co)

    bm = _subsurf_bmesh(bm, mat_camo, n_slots=5)

    vert_region: dict[int, int] = {}
    for v in bm.verts:
        if v.co.z < 0.825:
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

        # Compute pelvis/seat expansion
        fy_pk, by_pk = _interp_1d_tuple(torso_zs, torso_table, p.z)
        pt_t = p.copy()
        if pt_t.y > 0.02 and 0.78 <= pt_t.z <= 1.02 and ax < 0.165:
            w_cl = _smoothstep(0.135, 0.0, ax) * _bell(pt_t.z, 0.91, 0.12)
            if by_pk > pt_t.y:
                pt_t.y = pt_t.y * (1.0 - 0.88 * w_cl) + by_pk * (0.88 * w_cl)
            t_s = _smoothstep(0.79, 0.94, pt_t.z)
            lat = math.cos(_clamp(ax / 0.195, 0.0, 1.0) * math.pi * 0.5) ** 0.75
            seat_y = (0.105 * (1.0 - t_s) + 0.135 * t_s) * lat
            w_ub = _smoothstep(0.185, 0.03, ax) * _bell(pt_t.z, 0.85, 0.09)
            if seat_y > pt_t.y:
                pt_t.y = pt_t.y * (1.0 - 0.70 * w_ub) + seat_y * (0.70 * w_ub)
        if pt_t.y < -0.02 and 0.76 <= pt_t.z <= 1.00 and ax < 0.105:
            w_pub = _smoothstep(0.105, 0.0, ax) * _bell(pt_t.z, 0.86, 0.12)
            if fy_pk < pt_t.y:
                pt_t.y = pt_t.y * (1.0 - 0.80 * w_pub) + fy_pk * (0.80 * w_pub)
        if pt_t.z < 0.865 and ax < 0.105:
            w_cr = _smoothstep(0.105, 0.0, ax) * _smoothstep(0.865, 0.785, pt_t.z)
            pt_t.z -= 0.024 * w_cr
        t_waist = _smoothstep(0.96, PANTS_WAIST_BOT_Z, pt_t.z)
        clr_t = 0.0215 * (1.0 - t_waist) + 0.0170 * t_waist
        pt_t = pt_t + n * clr_t

        # Compute leg expansion smoothly blended across crotch Z in [0.77..0.85] -> ZERO hard cliff!
        w_leg = _smoothstep(0.855, 0.765, p.z)
        if w_leg > 1e-4:
            cx_l, cy, rx_b, ry_b = _interp_1d_tuple(leg_zs, leg_table, p.z)
            cx = cx_l * sx
            dx, dy = p.x - cx, p.y - cy
            r_cur = math.hypot(dx, dy)
            phi_l = math.atan2(dy, dx * sx)
            is_inner = max(0.0, -math.cos(phi_l))
            pt_l = p.copy()
            if r_cur > 1e-5:
                if p.z >= 0.255:
                    t_up = _smoothstep(0.255, 0.76, p.z)
                    r_floor = 0.072 + 0.032 * t_up
                    col_w = 0.56 * (1.0 - 0.38 * is_inner * _smoothstep(0.68, 0.80, p.z))
                    base_r = r_cur * (1.0 - col_w) + max(r_cur, r_floor) * col_w
                    clr = 0.0205 + 0.0050 * t_up - 0.0065 * is_inner * _smoothstep(0.68, 0.80, p.z)
                    r_new = max(r_cur + 0.0155, base_r + clr * 0.52)
                elif p.z >= PANTS_CUFF_TOP_Z:
                    pk = _gauss(p.z, 0.228, 0.022)
                    t_in = _smoothstep(0.232, PANTS_CUFF_TOP_Z, p.z)
                    r_bl = max(r_cur + 0.0215, 0.0745) + 0.0038 * pk
                    r_cf = max(r_cur + 0.0145, 0.0625)
                    r_new = r_bl * (1.0 - t_in) + r_cf * t_in
                else:
                    r_new = max(r_cur + 0.0145, 0.0615)

                nx_pt = cx + (dx / r_cur) * r_new
                ny_pt = cy + (dy / r_cur) * r_new
                if p.z < 0.790:
                    min_abs_x = 0.016 if p.z > 0.71 else 0.024
                    if abs(nx_pt) < min_abs_x:
                        nx_pt = sx * min_abs_x
                pt_l.x = nx_pt
                pt_l.y = ny_pt
            else:
                pt_l = p + n * 0.020
            p = pt_t.lerp(pt_l, w_leg)
        else:
            p = pt_t

        if v.is_boundary:
            p = _clamp_pants_bounds(p)
        v.co = p

    # Smooth pants silhouette gently (8 passes on hips/pelvis, 5 on legs) -> zero body-cling dimples!
    for _pass in range(8):
        nxt = {}
        for v in bm.verts:
            if v.is_boundary:
                continue
            nbs = [e.other_vert(v).co for e in v.link_edges]
            if not nbs:
                continue
            avg = sum(nbs, Vector((0, 0, 0))) / len(nbs)
            reg = vert_region[v.index]
            if _pass >= 5 and reg != 0:
                continue
            w = 0.40 if reg == 0 else 0.25
            nxt[v.index] = v.co.lerp(avg, w)
        for v in bm.verts:
            if v.index in nxt:
                v.co = nxt[v.index]

    # Sculpt heavy tactical NyCo cargo gravity folds (hip whiskers, knee bellows, popliteal folds, ankle blousing!)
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
            phi = math.atan2(ax, -(p.y + 0.005))
            is_front = _smoothstep(math.radians(102.0), math.radians(52.0), phi)
            is_back = _smoothstep(math.radians(78.0), math.radians(128.0), phi)
            waist_calm = 1.0 - 0.85 * _smoothstep(1.010, 1.045, p.z)
            fly_calm = 1.0 - 0.85 * (1.0 - _smoothstep(0.022, 0.050, ax)) * is_front * _smoothstep(0.84, 0.88, p.z)
            e_hip = _bell(p.z, 0.895, 0.115)
            f_wh = _nyco_fold((p.z - 0.56 * ax) * 44.0 + 0.45 * math.cos(phi * 2.0), 0.56) * is_front
            f_st = _nyco_fold((p.z + 0.25 * ax) * 38.0 + 0.55 * math.cos(phi * 3.0), 0.58) * is_back
            dr = waist_calm * fly_calm * e_hip * (0.0042 * f_wh + 0.0038 * f_st)
            trough = _clamp(-dr / 0.0044, 0.0, 0.86)
            crest = _clamp(dr / 0.0044, 0.0, 0.86)
            if is_front > 0.45 and FLY_BOT_Z <= p.z <= FLY_TOP_Z:
                seam_ao = max(seam_ao, _gauss(abs(ax - FLY_HALF_W), 0.0, 0.006) * 0.65)
        else:
            cx_l, cy, _, _ = _interp_1d_tuple(leg_zs, leg_table, p.z)
            cx = cx_l * sx
            phi_l = math.atan2(p.y - cy, (p.x - cx) * sx)
            is_front = max(0.0, -math.sin(phi_l))
            is_back = max(0.0, math.sin(phi_l))
            is_inner = max(0.0, -math.cos(phi_l))

            # 1) Thigh diagonal drape folds (Z=0.60..0.84)
            if 0.60 <= p.z <= 0.84:
                e_th = _bell(p.z, 0.72, 0.125)
                idamp = 1.0 - 0.55 * is_inner * _smoothstep(0.68, 0.80, p.z)
                f1 = _nyco_fold(30.0 * p.z + 2.2 * math.sin(phi_l + 0.4), 0.56)
                f2 = _nyco_fold(50.0 * p.z - 2.4 * math.cos(phi_l * 2.0 - 0.25), 0.60)
                dr += e_th * idamp * (0.0052 * f1 + 0.0024 * f2)
            # 2) Knee-bunching bellows folds & popliteal rear folds (Z=0.45..0.64)
            if 0.45 <= p.z <= 0.64:
                e_kn = _bell(p.z, 0.55, 0.095)
                f_kf = _nyco_fold((p.z - 0.46) * 56.0 + 1.15 * math.cos(phi_l * 2.0), 0.54)
                f_kb = _nyco_fold((p.z - 0.47) * 66.0 + 0.90 * math.cos(phi_l * 2.0), 0.52)
                dr += e_kn * (is_front * 0.0044 * f_kf + is_back * 0.0056 * f_kb + (1.0 - is_front - is_back) * 0.0032 * f_kf)
                dz_d += e_kn * (-0.0020 * max(0.0, f_kb) * is_back)
            # 3) Calf heavy vertical drape & ankle blousing creases (Z=0.20..0.46)
            if 0.20 <= p.z <= 0.46:
                e_cf = _smoothstep(PANTS_CUFF_TOP_Z, 0.228, p.z) * _smoothstep(0.46, 0.36, p.z)
                tilt = 0.016 * math.sin(phi_l + 0.65)
                fa1 = _nyco_fold((p.z + tilt - 0.204) * 64.0, 0.54)
                fa2 = _nyco_fold(phi_l * 11.0 + p.z * 10.0, 0.60)
                dr += e_cf * (0.0046 * fa1 + 0.0024 * fa2)
                dz_d += e_cf * (-0.0018 * (0.5 + 0.5 * fa1))
            seam_ao = max(seam_ao, _gauss(p.z, PANTS_CUFF_TOP_Z, 0.008) * 0.62)
            trough = _clamp(-dr / 0.0052, 0.0, 0.88)
            crest = _clamp(dr / 0.0052, 0.0, 0.88)

        new_p = p + n * dr
        new_p.z += dz_d
        if reg in (3, 4) and new_p.z < 0.790:
            min_abs_x = 0.015 if new_p.z > 0.71 else 0.022
            if abs(new_p.x) < min_abs_x:
                new_p.x = sx * min_abs_x
        if v.is_boundary:
            new_p = _clamp_pants_bounds(new_p)
        v.co = new_p
        outer_wear[v.index] = evaluate_camo_wear(new_p, trough=trough, crest=crest, seam_ao=seam_ao)

    # Outer BVH guard vs BOTH base body AND shirt lower hem (waist Z = 1.00..1.072!)
    for _ in range(4):
        for v in bm.verts:
            loc, bn, _, _ = body_bvh.find_nearest(v.co)
            if loc is not None and bn is not None:
                bnu = bn.normalized()
                sd = (v.co - loc).dot(bnu)
                min_c = 0.0130 if v.co.z > 1.00 else 0.0105
                if sd < min_c:
                    v.co = v.co + bnu * (min_c + 0.0003 - sd)
            if v.co.z >= 1.002:
                loc2, bn2, _, _ = shirt_outer_bvh.find_nearest(v.co)
                if loc2 is not None and bn2 is not None:
                    bnu2 = bn2.normalized()
                    sd2 = (v.co - loc2).dot(bnu2)
                    if sd2 < 0.0052:
                        v.co = v.co + bnu2 * (0.0055 - sd2)
            if v.is_boundary:
                v.co = _clamp_pants_bounds(v.co)

    _enforce_exact_mirror_kdtree(bm)
    bm.normal_update()
    outer_bvh = BVHTree.FromBMesh(bm)

    # World-meter arclength UV0 (exact 0.440 m tile!)
    while len(bm.loops.layers.uv) > 0:
        bm.loops.layers.uv.remove(bm.loops.layers.uv[0])
    while len(bm.verts.layers.float_color) > 0:
        bm.verts.layers.float_color.remove(bm.verts.layers.float_color[0])
    uv_layer = bm.loops.layers.uv.new("UVMap")
    wear_layer = bm.verts.layers.float_color.new(WEAR_ATTR)
    for v in bm.verts:
        v[wear_layer] = outer_wear.get(v.index, (0.12, 0.96, 0.0, 1.0))

    for f in bm.faces:
        reg = f.material_index
        if reg == 0:
            raw_us, vs = [], []
            for lp in f.loops:
                co = lp.vert.co
                ang = math.atan2(co.x, -co.y)  # 0=front -Y, pi=back +Y
                ang_s = (ang + math.pi) % (2.0 * math.pi)  # hide seam cleanly at center-back
                raw_us.append(ang_s / (2.0 * math.pi))
                vs.append((co.z - 0.72) / WORLD_TILE_M)
            if max(raw_us) - min(raw_us) > 0.5:
                raw_us = [u + 1.0 if u < 0.5 else u for u in raw_us]
            # Average pelvis circumference ~1.12 m -> 2.55 tiles around
            for lp, un, vv in zip(f.loops, raw_us, vs):
                lp[uv_layer].uv = (un * 2.55, vv)
        else:
            sx = 1.0 if reg == 3 else -1.0
            raw_us, vs = [], []
            for lp in f.loops:
                co = lp.vert.co
                cx_l, cy, _, _ = _interp_1d_tuple(leg_zs, leg_table, co.z)
                phi = math.atan2(co.y - cy, (co.x - cx_l * sx) * sx)
                phi_s = (phi + math.pi) % (2.0 * math.pi)  # hide seam cleanly at inner inseam
                raw_us.append(phi_s / (2.0 * math.pi))
                vs.append(co.z / WORLD_TILE_M)
            if max(raw_us) - min(raw_us) > 0.5:
                raw_us = [u + 1.0 if u < 0.5 else u for u in raw_us]
            # Average thigh circumference ~0.58 m -> 1.32 tiles around
            for lp, un, vv in zip(f.loops, raw_us, vs):
                lp[uv_layer].uv = (un * 1.32 + (0.47 if reg == 4 else 0.0), vv)

    def _p_clamp(pi: Vector, po: Vector) -> Vector:
        q = pi.copy()
        if po.z > 1.02:
            q.z = PANTS_WAIST_TOP_Z
        elif po.z < 0.21:
            q.z = PANTS_CUFF_BOT_Z
        return q

    def _p_push(mp: Vector, po: Vector) -> Vector:
        q = mp.copy()
        if po.z > 1.02:
            q.z += 0.0008
        elif po.z < 0.21:
            q.z -= 0.0008
        return q

    _double_wall_solidify(
        bm,
        thick_m=0.0026,
        uv_layer=uv_layer,
        wear_layer=wear_layer,
        inner_bvh_guard=body_bvh,
        min_in_clr_fn=lambda p: 0.0085 if p.z > 1.00 else 0.0068,
        rim_clamp_fn=_p_clamp,
        rim_push_fn=_p_push,
        extra_guard_bvh=shirt_outer_bvh,
        extra_min_clr_m=0.0020,
        extra_guard_z_min=1.002,
        keep_side_below_z=0.790,
    )

    mesh = bpy.data.meshes.new("Jax_BDU_CargoPants")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Jax_BDU_CargoPants", mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat_camo)
    return obj, outer_bvh, {"verts": len(mesh.vertices), "polys": len(mesh.polygons)}


def build_pants_details(
    pants_outer_bvh: BVHTree,
    body_bvh: BVHTree,
    leg_zs: list[float],
    leg_table: list[tuple[float, float, float, float]],
    mat_camo: bpy.types.Material,
    mat_trim: bpy.types.Material,
    mat_btn: bpy.types.Material,
    col: bpy.types.Collection,
) -> list[bpy.types.Object]:
    """Build waistband, 7 belt loops, flush fly placket+bar-tack, seat panel, 2 rear button-flap pockets,
    low-profile side cargo bellows pockets, knee panels, ankle cuffs & crisp double-needle seams."""
    objs: list[bpy.types.Object] = []

    # 1. Structured Cargo Pants Waistband (Z = 1.022..1.074 m)
    n_ang, n_z = 64, 6
    bm_w = bmesh.new()
    uv_w = bm_w.loops.layers.uv.new("UVMap")
    wear_w = bm_w.verts.layers.float_color.new(WEAR_ATTR)
    og, ig = [], []
    waist_cy = 0.0
    for iz in range(n_z):
        uz = iz / (n_z - 1)
        z = PANTS_WAIST_BOT_Z + uz * (PANTS_WAIST_TOP_Z + 0.002 - PANTS_WAIST_BOT_Z)
        crown = math.sin(math.pi * uz)
        ro, ri = [], []
        for ia in range(n_ang):
            ang = (2.0 * math.pi * ia) / n_ang
            dr = Vector((math.cos(ang), math.sin(ang), 0.0))
            z_ray = min(z, PANTS_WAIST_TOP_Z - 0.005)
            hit, _, _, _ = pants_outer_bvh.ray_cast(Vector((0.0, waist_cy, z_ray)) + dr * 0.34, -dr, 0.34)
            if hit is None:
                loc_w, _, _, _ = pants_outer_bvh.find_nearest(Vector((dr.x * 0.16, waist_cy + dr.y * 0.16, z_ray)))
                hit = loc_w
            r_s = math.hypot(hit.x, hit.y - waist_cy) if hit is not None else 0.15
            r_in = r_s - 0.0012
            r_out = r_s + 0.0044 + 0.0014 * crown
            po = Vector((dr.x * r_out, waist_cy + dr.y * r_out, z))
            pi = Vector((dr.x * r_in, waist_cy + dr.y * r_in, z))
            loc, bn, _, _ = body_bvh.find_nearest(pi)
            if loc is not None and bn is not None:
                bnu = bn.normalized()
                sd = (pi - loc).dot(bnu)
                if sd < 0.0095:
                    sh = bnu * (0.0098 - sd)
                    pi += sh
                    po += sh
            vo = bm_w.verts.new(po)
            vi = bm_w.verts.new(pi)
            vo[wear_w] = (0.10, 0.85 + 0.15 * crown, 0.18 * crown, 1.0)
            vi[wear_w] = (0.08, 0.56, 0.0, 1.0)
            ro.append(vo)
            ri.append(vi)
        og.append(ro)
        ig.append(ri)

    u_sc = 1.24 / WORLD_TILE_M
    v_sc = 0.052 / WORLD_TILE_M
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
    mw = bpy.data.meshes.new("Jax_BDU_Waistband")
    bm_w.to_mesh(mw)
    bm_w.free()
    ow = bpy.data.objects.new("Jax_BDU_Waistband", mw)
    col.objects.link(ow)
    ow.data.materials.append(mat_camo)
    objs.append(ow)

    waist_bvh = cu.build_bvh_from_object(ow, evaluated=False)

    # 2. 7 Stitched Belt Loops (Z = 1.016..1.074 m, ends anchored flush inside waistband!)
    loop_angles_deg = [30.0, -30.0, 90.0, -90.0, 144.0, -144.0, 180.0]  # 0 deg = front (-Y)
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
            z = 1.017 + uz * (1.073 - 1.017)
            # Ends dip cleanly INTO waistband (embed_m = -0.0022), middle arches +0.0055 proud for 05 belt!
            arch = math.sin(math.pi * uz)
            lift_in = -0.0022 * (1.0 - arch) + 0.0038 * arch
            ro, ri = [], []
            for iw in range(nw_l):
                uw = (iw / (nw_l - 1)) - 0.5
                lat = uw * 0.015  # 15 mm wide tactical belt loop
                orig = Vector((0.0, 0.0, z)) + dr * 0.34 + tan * lat
                hit, nrm, _, _ = waist_bvh.ray_cast(orig, -dr, 0.34)
                if hit is None or nrm is None:
                    hit, nrm, _, _ = pants_outer_bvh.ray_cast(orig, -dr, 0.34)
                if hit is None:
                    hit = Vector((0.0, 0.0, z)) + dr * 0.19 + tan * lat
                    nrm = dr
                nn = nrm.normalized()
                if nn.dot(dr) < 0.0:
                    nn = -nn
                pi = hit + nn * lift_in
                po = pi + nn * 0.0034
                vo = bm_bl.verts.new(po)
                vi = bm_bl.verts.new(pi)
                vo[wear_bl] = (0.10, 0.88, 0.15 * arch, 1.0)
                vi[wear_bl] = (0.08, 0.55, 0.0, 1.0)
                ro.append(vo)
                ri.append(vi)
            lo_g.append(ro)
            li_g.append(ri)
        for iz in range(nz_l - 1):
            for iw in range(nw_l - 1):
                fo = bm_bl.faces.new((lo_g[iz][iw], lo_g[iz][iw + 1], lo_g[iz + 1][iw + 1], lo_g[iz + 1][iw]))
                fi = bm_bl.faces.new((li_g[iz][iw + 1], li_g[iz][iw], li_g[iz + 1][iw], li_g[iz + 1][iw + 1]))
                for rf in (fo, fi):
                    rf.smooth = True
                    for lp in rf.loops:
                        lp[uv_bl].uv = (0.15 * idx_l + iw * 0.02, iz * 0.02)
        for iw in range(nw_l - 1):
            bm_bl.faces.new((li_g[0][iw], li_g[0][iw + 1], lo_g[0][iw + 1], lo_g[0][iw])).smooth = True
            bm_bl.faces.new((lo_g[-1][iw], lo_g[-1][iw + 1], li_g[-1][iw + 1], li_g[-1][iw])).smooth = True
        for iz in range(nz_l - 1):
            bm_bl.faces.new((lo_g[iz][0], lo_g[iz + 1][0], li_g[iz + 1][0], li_g[iz][0])).smooth = True
            bm_bl.faces.new((li_g[iz][-1], li_g[iz + 1][-1], lo_g[iz + 1][-1], lo_g[iz][-1])).smooth = True
    bmesh.ops.recalc_face_normals(bm_bl, faces=bm_bl.faces)
    _enforce_exact_mirror_kdtree(bm_bl)
    m_bl = bpy.data.meshes.new("Jax_BDU_BeltLoops")
    bm_bl.to_mesh(m_bl)
    bm_bl.free()
    o_bl = bpy.data.objects.new("Jax_BDU_BeltLoops", m_bl)
    col.objects.link(o_bl)
    o_bl.data.materials.append(mat_trim)
    objs.append(o_bl)

    # 3. Flush Center-Front Fly Placket (`Z = 0.858..1.068 m`) + Flush Bar-Tack Anchor Tab (ZERO air-bridging!)
    nu_f, nv_f = 7, 14
    gp_f, rd_f = [], []
    for i in range(nu_f):
        x = -FLY_HALF_W + (i / (nu_f - 1)) * (2.0 * FLY_HALF_W)
        row_p, row_r = [], []
        for j in range(nv_f):
            uz = j / (nv_f - 1)
            z = FLY_BOT_Z + uz * (FLY_TOP_Z - FLY_BOT_Z)
            row_p.append(Vector((x, -0.20, z)))
            row_r.append(Vector((0.0, -1.0, 0.0)))
        gp_f.append(row_p)
        rd_f.append(row_r)
    fly_obj = _create_surface_patch(
        "Jax_BDU_FlyPlacket", pants_outer_bvh, body_bvh, gp_f, rd_f,
        thick_m=0.0028, lift_m=0.0010, embed_m=0.0014,
        uv_scale_m=WORLD_TILE_M, uv_offset=(0.11, 0.23),
        mat=mat_camo, col=col, edge_bevel_taper=0.25, smooth_passes=4, normal_blend=0.82,
    )
    objs.append(fly_obj)

    # Bar-tack tab seated 100% FLUSH onto fly_obj outer surface (razor-straight bottom anchor!)
    fly_bvh = cu.build_bvh_from_object(fly_obj, evaluated=False)
    gp_bt, rd_bt = [], []
    for i in range(5):
        x = -0.015 + (i / 4.0) * 0.030
        row_p, row_r = [], []
        for j in range(4):
            z = FLY_BOT_Z + 0.010 + (j / 3.0) * 0.012
            row_p.append(Vector((x, -0.22, z)))
            row_r.append(Vector((0.0, -1.0, 0.0)))
        gp_bt.append(row_p)
        rd_bt.append(row_r)
    objs.append(_create_surface_patch(
        "Jax_BDU_FlyBarTack", fly_bvh, body_bvh, gp_bt, rd_bt,
        thick_m=0.0018, lift_m=0.0003, embed_m=0.0010,
        uv_scale_m=TRIM_TILE_M, uv_offset=(0.0, 0.0),
        mat=mat_trim, col=col, edge_bevel_taper=0.35, smooth_passes=3, normal_blend=0.85,
    ))

    # 4. Reinforced Horseshoe Seat Panel (back.jpg, tailored low-profile Z = 0.858..0.946 m)
    nu_s, nv_s = 15, 10
    gp_seat, rd_seat = [], []
    for i in range(nu_s):
        ux = (i / (nu_s - 1)) * 2.0 - 1.0
        x = ux * 0.138
        row_p, row_r = [], []
        for j in range(nv_s):
            uz = j / (nv_s - 1)
            z_lo = 0.858 + 0.018 * (ux * ux)
            z_hi = 0.944 - 0.014 * (ux * ux)
            z = z_lo + uz * (z_hi - z_lo)
            row_p.append(Vector((x, 0.22, z)))
            row_r.append(Vector((0.0, 1.0, 0.0)))
        gp_seat.append(row_p)
        rd_seat.append(row_r)
    objs.append(_create_surface_patch(
        "Jax_BDU_SeatPanel", pants_outer_bvh, body_bvh, gp_seat, rd_seat,
        thick_m=0.0018, lift_m=0.0004, embed_m=0.0012,
        uv_scale_m=WORLD_TILE_M, uv_offset=(0.29, 0.61),
        mat=mat_camo, col=col, edge_bevel_taper=0.25, smooth_passes=4, normal_blend=0.78,
    ))

    # 5. 2 Rear Button-Flap Hip/Seat Pockets (back.jpg, exact L<->R mirror!)
    for side_tag, mir in (("L", False), ("R", True)):
        # Pocket body (X = 0.045..0.165 m, Z = 0.895..1.005 m)
        gp_pb, rd_pb = [], []
        for i in range(9):
            u = i / 8.0
            x = 0.046 + u * 0.118
            ang = math.radians(155.0 - u * 34.0)  # rear-back sweeping outward
            rdir = Vector((math.sin(ang), -math.cos(ang), 0.0))
            row_p, row_r = [], []
            for j in range(8):
                v = j / 7.0
                z = 0.892 + v * 0.106
                row_p.append(rdir * 0.24 + Vector((0.0, 0.0, z)))
                row_r.append(rdir)
            gp_pb.append(row_p)
            rd_pb.append(row_r)
        pb_obj = _create_surface_patch(
            f"Jax_BDU_RearPocketBody_{side_tag}", pants_outer_bvh, body_bvh, gp_pb, rd_pb,
            thick_m=0.0040, lift_m=0.0012, embed_m=0.0016,
            uv_scale_m=WORLD_TILE_M, uv_offset=(0.53, 0.19),
            mat=mat_camo, col=col, edge_bevel_taper=0.25, mirror_x=mir,
        )
        objs.append(pb_obj)

        # Overlapping pocket button flap (Z = 0.962..1.012 m, slight downward center tab peak)
        gp_pf, rd_pf = [], []
        for i in range(9):
            u = i / 8.0
            ang = math.radians(156.0 - u * 36.0)
            rdir = Vector((math.sin(ang), -math.cos(ang), 0.0))
            mid_drop = 0.012 * _bell(u, 0.5, 0.45)
            row_p, row_r = [], []
            for j in range(6):
                v = j / 5.0
                z = (0.966 - mid_drop) + v * (1.012 - (0.966 - mid_drop))
                row_p.append(rdir * 0.25 + Vector((0.0, 0.0, z)))
                row_r.append(rdir)
            gp_pf.append(row_p)
            rd_pf.append(row_r)
        pf_obj = _create_surface_patch(
            f"Jax_BDU_RearPocketFlap_{side_tag}", pants_outer_bvh, body_bvh, gp_pf, rd_pf,
            thick_m=0.0042, lift_m=0.0054, embed_m=0.0010,
            uv_scale_m=WORLD_TILE_M, uv_offset=(0.13, 0.77),
            mat=mat_camo, col=col, edge_bevel_taper=0.35, mirror_x=mir,
        )
        objs.append(pf_obj)

        # Matte dark button seated flush on pocket flap center
        mid_ang = math.radians(138.0)
        mid_dir = Vector((math.sin(mid_ang), -math.cos(mid_ang), 0.0))
        pf_bvh_l = cu.build_bvh_from_object(pf_obj, evaluated=False)
        probe_dir = Vector((mid_dir.x * (-1.0 if mir else 1.0), mid_dir.y, 0.0))
        hit, nrm, _, _ = pf_bvh_l.ray_cast(probe_dir * 0.34 + Vector((0, 0, 0.976)), -probe_dir, 0.30)
        if hit is not None and nrm is not None:
            objs.append(_create_bdu_button(
                f"Jax_BDU_RearPocketButton_{side_tag}", hit + nrm.normalized() * 0.0012,
                nrm.normalized(), radius=0.0092, mat=mat_btn, col=col,
            ))

    # 6. Low-Profile Side Cargo Bellows Pockets (Z = 0.635..0.815 m, snug so 05 drop-leg rigs strap neatly over!)
    for side_tag, mir in (("L", False), ("R", True)):
        gp_cb, rd_cb = [], []
        for i in range(9):
            u = i / 8.0
            # Centered on outer thigh lateral axis (+X = 90 deg)
            ang = math.radians(122.0 - u * 64.0)  # back-outer to front-outer
            rdir = Vector((math.sin(ang), -math.cos(ang), 0.0))
            row_p, row_r = [], []
            for j in range(9):
                v = j / 8.0
                z = 0.635 + v * 0.175
                cx_l, cy_l, _, _ = _interp_1d_tuple(leg_zs, leg_table, z)
                row_p.append(Vector((cx_l, cy_l, z)) + rdir * 0.16)
                row_r.append(rdir)
            gp_cb.append(row_p)
            rd_cb.append(row_r)
        cb_obj = _create_surface_patch(
            f"Jax_BDU_CargoPocket_{side_tag}", pants_outer_bvh, body_bvh, gp_cb, rd_cb,
            thick_m=0.0075, lift_m=0.0022, embed_m=0.0018,
            uv_scale_m=WORLD_TILE_M, uv_offset=(0.67, 0.37),
            mat=mat_camo, col=col, edge_bevel_taper=0.20, mirror_x=mir,
        )
        objs.append(cb_obj)

        # Cargo pocket flap
        gp_cf, rd_cf = [], []
        for i in range(9):
            u = i / 8.0
            ang = math.radians(123.0 - u * 66.0)
            rdir = Vector((math.sin(ang), -math.cos(ang), 0.0))
            row_p, row_r = [], []
            for j in range(5):
                v = j / 4.0
                z = 0.778 + v * 0.046
                cx_l, cy_l, _, _ = _interp_1d_tuple(leg_zs, leg_table, z)
                row_p.append(Vector((cx_l, cy_l, z)) + rdir * 0.17)
                row_r.append(rdir)
            gp_cf.append(row_p)
            rd_cf.append(row_r)
        objs.append(_create_surface_patch(
            f"Jax_BDU_CargoPocketFlap_{side_tag}", pants_outer_bvh, body_bvh, gp_cf, rd_cf,
            thick_m=0.0040, lift_m=0.0096, embed_m=0.0005,
            uv_scale_m=WORLD_TILE_M, uv_offset=(0.21, 0.53),
            mat=mat_camo, col=col, edge_bevel_taper=0.35, mirror_x=mir,
        ))

    # 7. Articulated Double-Layer Knee Gusset Panels (Z = 0.48..0.62 m) + Ankle Cuff Bands (Z = 0.172..0.204 m)
    for side_tag, mir in (("L", False), ("R", True)):
        gp_k, rd_k = [], []
        for i in range(9):
            u = i / 8.0
            ang = math.radians(58.0 - u * 116.0)  # front arc around knee
            rdir = Vector((math.sin(ang), -math.cos(ang), 0.0))
            row_p, row_r = [], []
            for j in range(8):
                v = j / 7.0
                z = 0.482 + v * 0.136
                cx_l, cy_l, _, _ = _interp_1d_tuple(leg_zs, leg_table, z)
                row_p.append(Vector((cx_l, cy_l, z)) + rdir * 0.14)
                row_r.append(rdir)
            gp_k.append(row_p)
            rd_k.append(row_r)
        objs.append(_create_surface_patch(
            f"Jax_BDU_KneePanel_{side_tag}", pants_outer_bvh, body_bvh, gp_k, rd_k,
            thick_m=0.0024, lift_m=0.0006, embed_m=0.0012,
            uv_scale_m=WORLD_TILE_M, uv_offset=(0.39, 0.11),
            mat=mat_camo, col=col, edge_bevel_taper=0.25, mirror_x=mir,
        ))

        # Ankle blousing cuff band (Z = 0.172..0.204 m)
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
                hit, _, _, _ = pants_outer_bvh.ray_cast(Vector((cx_l, cy_l, z)) + dr * 0.16, -dr, 0.16)
                r_s = (hit - Vector((cx_l, cy_l, z))).dot(dr) if hit is not None else 0.064
                r_in = r_s - 0.0010
                r_out = r_s + 0.0032 + 0.0012 * crown
                po = Vector(((cx_l + dr.x * r_out) * sx, cy_l + dr.y * r_out, z))
                pi = Vector(((cx_l + dr.x * r_in) * sx, cy_l + dr.y * r_in, z))
                loc, bn, _, _ = body_bvh.find_nearest(pi)
                if loc is not None and bn is not None:
                    bnu = bn.normalized()
                    sd = (pi - loc).dot(bnu)
                    if sd < 0.0085:
                        sh = bnu * (0.0088 - sd)
                        pi += sh
                        po += sh
                vo = bm_a.verts.new(po)
                vi = bm_a.verts.new(pi)
                vo[wear_a] = (0.35, 0.84 + 0.14 * crown, 0.18 * crown, 1.0)
                vi[wear_a] = (0.14, 0.56, 0.0, 1.0)
                ro.append(vo)
                ri.append(vi)
            og.append(ro)
            ig.append(ri)
        for iz in range(n_z - 1):
            for ia in range(n_a):
                nia = (ia + 1) % n_a
                fo = bm_a.faces.new((og[iz][ia], og[iz][nia], og[iz + 1][nia], og[iz + 1][ia]))
                fi = bm_a.faces.new((ig[iz][nia], ig[iz][ia], ig[iz + 1][ia], ig[iz + 1][nia]))
                for rf in (fo, fi):
                    rf.smooth = True
                    for lp in rf.loops:
                        lp[uv_a].uv = ((ia / n_a) * 0.9 + 0.19, (iz / (n_z - 1)) * 0.08 + 0.27)
        for ia in range(n_a):
            nia = (ia + 1) % n_a
            bm_a.faces.new((ig[0][ia], ig[0][nia], og[0][nia], og[0][ia])).smooth = True
            bm_a.faces.new((og[-1][ia], og[-1][nia], ig[-1][nia], ig[-1][ia])).smooth = True
        bmesh.ops.recalc_face_normals(bm_a, faces=bm_a.faces)
        ma = bpy.data.meshes.new(f"Jax_BDU_AnkleCuff_{side_tag}")
        bm_a.to_mesh(ma)
        bm_a.free()
        oa = bpy.data.objects.new(f"Jax_BDU_AnkleCuff_{side_tag}", ma)
        col.objects.link(oa)
        oa.data.materials.append(mat_camo)
        objs.append(oa)

    return objs


# ---------------------------------------------------------------------------
# 6. Complete Wave 2B Mating Datums + BVH Penetration Audit
# ---------------------------------------------------------------------------

def _sample_polar_ring_xy(bvh: BVHTree, cx: float, cy: float, z: float, max_r: float = 0.36, n: int = 24) -> list[list[float]]:
    ring = []
    for k in range(n):
        ang = (2.0 * math.pi * k) / n
        d = Vector((math.cos(ang), math.sin(ang), 0.0))
        h, _, _, _ = bvh.ray_cast(Vector((cx, cy, z)) + d * max_r, -d, max_r)
        if h is not None:
            ring.append([round(h.x, 5), round(h.y, 5)])
    return ring


def _sample_polar_ring_yz(bvh: BVHTree, x: float, cy: float, cz: float, max_r: float = 0.16, n: int = 24) -> list[list[float]]:
    ring = []
    for k in range(n):
        ang = (2.0 * math.pi * k) / n
        d = Vector((0.0, math.cos(ang), math.sin(ang)))
        h, _, _, _ = bvh.ray_cast(Vector((x, cy, cz)) + d * max_r, -d, max_r)
        if h is not None:
            ring.append([round(h.y, 5), round(h.z, 5)])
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
        # Filter to the target leg side to avoid cross-hitting opposite trouser leg!
        leg_ring = [pt for pt in ring if (pt[0] * sx > 0.004)]
        if not leg_ring:
            leg_ring = ring
        xs = [p[0] for p in leg_ring]
        ys = [p[1] for p in leg_ring]
        if not xs:
            continue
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
    shirt_obj: bpy.types.Object,
    pants_obj: bpy.types.Object,
    body_bvh: BVHTree,
    arm_xs: list[float],
    arm_centers: list[tuple[float, float]],
    leg_zs: list[float],
    leg_table: list[tuple[float, float, float, float]],
) -> dict:
    # Build BVH of entire uniform (shirt+pants+details)
    all_bvh = cu.build_bvh_from_objects(all_objs, evaluated=False)
    shirt_bvh = cu.build_bvh_from_object(shirt_obj, evaluated=False)
    pants_bvh = cu.build_bvh_from_object(pants_obj, evaluated=False)

    # 1. Exact vertex + 5x5 bilinear face-sample penetration audit vs 00_base_body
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

    # 2. L<->R X=0.000000 symmetry bands
    all_pts = [o.matrix_world @ v.co for o in all_objs for v in o.data.vertices]
    sym_bands = {}
    for bname, pred in (
        ("FullUniform", lambda p: True),
        ("Collar (Z>1.61)", lambda p: p.z > 1.61 and abs(p.x) < 0.14),
        ("Sleeves/Cuffs (|X|>0.45)", lambda p: abs(p.x) > 0.45),
        ("Torso/Waist (Z 1.00..1.50)", lambda p: 1.00 <= p.z <= 1.50 and abs(p.x) < 0.28),
        ("CargoPants (Z<0.95)", lambda p: p.z < 0.95),
    ):
        xs = [p.x for p in all_pts if pred(p)]
        if xs:
            sym_bands[bname] = {
                "min_x": round(min(xs), 6),
                "max_x": round(max(xs), 6),
                "mid_x": round(0.5 * (min(xs) + max(xs)), 6),
            }

    # 3. Shoulder outer top Z + 10-pt profile (for 04 C-inf vest strap drape!)
    sh_xs = [0.08 + i * ((0.305 - 0.08) / 9.0) for i in range(10)]
    sh_profile = []
    for x in sh_xs:
        best_z, best_y = 0.0, 0.0
        for yy in [-0.08 + k * 0.015 for k in range(14)]:
            h, _, _, _ = all_bvh.ray_cast(Vector((x, yy, 1.75)), Vector((0.0, 0.0, -1.0)), 0.30)
            if h is not None and h.z > best_z:
                best_z = h.z
                best_y = yy
        sh_profile.append({"x_m": round(x, 5), "top_z_m": round(best_z, 5), "crest_y_m": round(best_y, 5)})
    suit_shoulder_outer_top_z = round(max(p["top_z_m"] for p in sh_profile if 0.10 <= p["x_m"] <= 0.305), 5)

    # 4. Torso outer slices (Z = 1.000..1.625 m every 2.5 cm for 04 blast vest, cummerbund & back pouches)
    torso_slices = []
    for i in range(26):
        z = round(1.00 + i * 0.025, 4)
        fy, by, lx, rx = 1.0, -1.0, 0.0, 0.0
        for xx in [-0.22 + k * 0.02 for k in range(23)]:
            hf, _, _, _ = all_bvh.ray_cast(Vector((xx, -0.45, z)), Vector((0, 1, 0)), 0.55)
            if hf is not None:
                fy = min(fy, hf.y)
            hb, _, _, _ = all_bvh.ray_cast(Vector((xx, 0.45, z)), Vector((0, -1, 0)), 0.55)
            if hb is not None:
                by = max(by, hb.y)
        for yy in (-0.08, -0.04, 0.0, 0.04, 0.08):
            hl, _, _, _ = all_bvh.ray_cast(Vector((0.40, yy, z)), Vector((-1, 0, 0)), 0.42)
            if hl is not None and abs(hl.x) < 0.34:
                lx = max(lx, hl.x)
            hr, _, _, _ = all_bvh.ray_cast(Vector((-0.40, yy, z)), Vector((1, 0, 0)), 0.42)
            if hr is not None and abs(hr.x) < 0.34:
                rx = min(rx, hr.x)
        cy = 0.5 * (fy + by) if fy < by else 0.0
        ring = _sample_polar_ring_xy(all_bvh, 0.0, cy, z, max_r=0.38, n=24) if z < 1.48 else []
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

    # 5. Waist belt slices (Z = 0.990..1.080 m every 1.5 cm, outer XY ring for 05 waist belt!)
    waist_slices = []
    for i in range(7):
        z = round(0.990 + i * 0.015, 4)
        fy, by, lx, rx = 1.0, -1.0, 0.0, 0.0
        for xx in [-0.22 + k * 0.02 for k in range(23)]:
            hf, _, _, _ = all_bvh.ray_cast(Vector((xx, -0.45, z)), Vector((0, 1, 0)), 0.55)
            if hf is not None:
                fy = min(fy, hf.y)
            hb, _, _, _ = all_bvh.ray_cast(Vector((xx, 0.45, z)), Vector((0, -1, 0)), 0.55)
            if hb is not None:
                by = max(by, hb.y)
        for yy in (-0.08, -0.04, 0.0, 0.04, 0.08):
            hl, _, _, _ = all_bvh.ray_cast(Vector((0.42, yy, z)), Vector((-1, 0, 0)), 0.42)
            if hl is not None:
                lx = max(lx, hl.x)
            hr, _, _, _ = all_bvh.ray_cast(Vector((-0.42, yy, z)), Vector((1, 0, 0)), 0.42)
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
            "outer_ring_xy_m": _sample_polar_ring_xy(all_bvh, 0.0, cy, z, max_r=0.38, n=24),
        })

    # 6. Upper arm & elbow slices (for 04 deltoid pauldrons & posterior elbow pads!)
    def _arm_slice_list(x_vals: list[float]) -> list[dict]:
        rows = []
        for x in x_vals:
            cy, cz = _interp_1d_tuple(arm_xs, arm_centers, abs(x))
            ring = _sample_polar_ring_yz(all_bvh, x, cy, cz, max_r=0.18, n=24)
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

    upper_arm_xs = [round(0.24 + i * 0.025, 4) for i in range(12)]  # 0.24..0.515
    elbow_xs = [round(0.46 + i * 0.020, 4) for i in range(8)]       # 0.46..0.60

    # 7. Thigh slices L/R (for 05 olive LEFT pouch & slim RIGHT carrier + twin horizontal thigh straps!)
    thigh_zs = [round(0.62 + i * 0.025, 4) for i in range(14)]  # 0.62..0.945
    thigh_L = _sample_leg_slices(all_bvh, leg_zs, leg_table, thigh_zs, 1.0)
    thigh_R = _sample_leg_slices(all_bvh, leg_zs, leg_table, thigh_zs, -1.0)

    # 8. Knee / Shin slices L/R (for 06 sculpted knee caps, full-length shin greaves & rear straps!)
    knee_shin_zs = [round(0.175 + i * 0.025, 4) for i in range(19)]  # 0.175..0.625
    knee_shin_L = _sample_leg_slices(all_bvh, leg_zs, leg_table, knee_shin_zs, 1.0)
    knee_shin_R = _sample_leg_slices(all_bvh, leg_zs, leg_table, knee_shin_zs, -1.0)

    # 9. Wrist cuff slices L/R (for 03 armored breacher gloves!)
    wrist_xs = [0.77, 0.785, 0.80, 0.815, 0.828]
    wrist_cuff_slices = {
        "left": _arm_slice_list(wrist_xs),
        "right": _arm_slice_list([-x for x in wrist_xs]),
        "cuff_x_span_m": [WRIST_CUFF_X0, WRIST_CUFF_X1],
    }

    # 10. Ankle cuff slices L/R (for 06 combat boots & shin greaves!)
    ankle_zs = [0.174, 0.184, 0.196, 0.210, 0.228, 0.245]
    ankle_cuff_slices = {
        "left": _sample_leg_slices(all_bvh, leg_zs, leg_table, ankle_zs, 1.0),
        "right": _sample_leg_slices(all_bvh, leg_zs, leg_table, ankle_zs, -1.0),
        "cuff_z_span_m": [PANTS_CUFF_BOT_Z, PANTS_CUFF_TOP_Z],
    }

    # 11. Neck collar outer profile (for 01 balaclava & 04 ballistic neck collar!)
    neck_ring = _sample_polar_ring_xy(all_bvh, 0.0, -0.012, 1.636, max_r=0.22, n=24)
    crotch_pts = [v.co.z for v in pants_obj.data.vertices if abs(v.co.x) < 0.015 and 0.72 <= v.co.z <= 0.90]
    crotch_outer_z = round(min(crotch_pts), 5) if crotch_pts else 0.806

    # Materials audit
    mat_audit = {}
    for m in bpy.data.materials:
        if not m.users:
            continue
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
    }

    return {
        "part": "02_camo_bdu_uniform",
        "collection": COL_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "native_tiled_uv0": {
            "urban_camo_world_tile_m": WORLD_TILE_M,
            "trim_world_tile_m": TRIM_TILE_M,
            "wear_color_attribute": WEAR_ATTR,
            "wear_channels": {
                "R": "knee_elbow_cuff_concrete_dust",
                "G": "fold_seam_armpit_crotch_ao",
                "B": "fold_crest_lift",
            },
        },
        "suit_shoulder_outer_top_z": suit_shoulder_outer_top_z,
        "suit_shoulder_outer_top_profile": sh_profile,
        "suit_torso_outer_slices": torso_slices,
        "suit_waist_belt_slices": waist_slices,
        "suit_upper_arm_slices": _arm_slice_list(upper_arm_xs),
        "suit_upper_arm_slices_L": _arm_slice_list(upper_arm_xs),
        "suit_upper_arm_slices_R": _arm_slice_list([-x for x in upper_arm_xs]),
        "suit_elbow_slices": _arm_slice_list(elbow_xs),
        "suit_elbow_slices_L": _arm_slice_list(elbow_xs),
        "suit_elbow_slices_R": _arm_slice_list([-x for x in elbow_xs]),
        "suit_thigh_slices_L": thigh_L,
        "suit_thigh_slices_R": thigh_R,
        "suit_knee_shin_slices_L": knee_shin_L,
        "suit_knee_shin_slices_R": knee_shin_R,
        "suit_wrist_cuff_slices": wrist_cuff_slices,
        "suit_ankle_cuff_slices": ankle_cuff_slices,
        "neck_collar_top_z": COLLAR_TOP_BACK_Z,
        "neck_collar_outer_profile": {
            "top_front_z_m": COLLAR_TOP_FRONT_Z,
            "top_back_z_m": COLLAR_TOP_BACK_Z,
            "base_z_m": SHIRT_NECK_BASE_Z,
            "outer_ring_xy_at_1636_m": neck_ring,
        },
        "crotch_outer_z_m": crotch_outer_z,
        "clearances_vs_base_body_mm": {
            "total_pen_verts": tot_pen_v,
            "total_pen_5x5_face_samples": tot_pen_f,
            "min_vert_clr_mm": round(min_v_mm, 3),
            "min_5x5_face_clr_mm": round(min_f_mm, 3),
            "per_object": per_obj,
        },
        "symmetry_audit": sym_bands,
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

    mat_camo = build_camo_pbr_material(
        "Mat_Jax_BDU_UrbanCamo", "urban_camo_ripstop",
        rough_min=0.78, rough_max=0.92, normal_strength=1.10,
        use_wear_attr=True, dust_strength=0.22, ao_vert_factor=0.78, ao_cycles_factor=0.45,
    )
    mat_trim = build_camo_pbr_material(
        "Mat_Jax_BDU_TrimDark", "camo_trim_dark",
        rough_min=0.78, rough_max=0.92, normal_strength=0.95,
        use_wear_attr=True, dust_strength=0.14, ao_vert_factor=0.65, ao_cycles_factor=0.42,
    )
    mat_btn = build_button_material("Mat_Jax_BDU_Button")

    shirt_obj, shirt_outer_bvh, _sinfo = build_bdu_shirt(
        bb, body_bvh, arm_xs, arm_centers, torso_zs, torso_table, mat_camo, col,
    )
    shirt_details = build_shirt_details(
        shirt_outer_bvh, body_bvh, arm_xs, arm_centers, mat_camo, mat_trim, mat_btn, col,
    )

    pants_obj, pants_outer_bvh, _pinfo = build_cargo_pants(
        bb, body_bvh, shirt_outer_bvh, leg_zs, leg_table, torso_zs, torso_table, mat_camo, col,
    )
    pants_details = build_pants_details(
        pants_outer_bvh, body_bvh, leg_zs, leg_table, mat_camo, mat_trim, mat_btn, col,
    )

    all_objs = [shirt_obj, *shirt_details, pants_obj, *pants_details]

    # Remove base body read-only reference object cleanly BEFORE saving!
    bpy.data.objects.remove(bb, do_unlink=True)

    # Apply scale = 1.0, smooth shading, remove any unused material slots (do NOT merge_doubles on watertight double-wall!)
    for o in all_objs:
        cu._activate_single(o)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        if o.material_slots:
            used = {p.material_index for p in o.data.polygons}
            for idx in range(len(o.material_slots) - 1, -1, -1):
                if idx not in used:
                    o.active_material_index = idx
                    bpy.ops.object.material_slot_remove()
        for poly in o.data.polygons:
            poly.use_smooth = True

    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass

    # Reload base body briefly ONLY for metadata BVH clearance audit, then delete before save
    bb2, body_bvh2, _ = load_base_body()
    meta = audit_and_export_metadata(all_objs, shirt_obj, pants_obj, body_bvh2, arm_xs, arm_centers, leg_zs, leg_table)
    bpy.data.objects.remove(bb2, do_unlink=True)
    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass

    # Pack all external images inside .blend
    bpy.ops.file.pack_all()
    meta["unpacked_images"] = [img.name for img in bpy.data.images if img.source == "FILE" and img.packed_file is None]

    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    print(f"[bdu] Saved {OUT_BLEND} & {OUT_META}")
    print("[bdu] TOTALS:", json.dumps(meta["totals"]))
    print("[bdu] CLEARANCES:", json.dumps({
        k: meta["clearances_vs_base_body_mm"][k]
        for k in ("total_pen_verts", "total_pen_5x5_face_samples", "min_vert_clr_mm", "min_5x5_face_clr_mm")
    }))
    print("[bdu] SYMMETRY:", json.dumps(meta["symmetry_audit"]))
    print("[bdu] UNPACKED:", meta["unpacked_images"])


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
