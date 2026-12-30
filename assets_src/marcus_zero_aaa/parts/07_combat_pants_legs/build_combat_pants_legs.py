"""Build AAA Crye G3 SWAT Steel-Blue Ripstop Combat Pants for Sgt. Marcus 'Zero' Cole.

Outputs (all inside parts/07_combat_pants_legs/):
  - combat_pants_legs.blend  (isolated collection PART_COMBAT_PANTS_LEGS, packed PBR PNGs)
  - metadata.json            (exact thigh/knee/calf/cuff radii & clearances for 06/08/09)
  - _self_qa_metrics.json    (automated Blender 5.3.1 hygiene & interface contract audit)

Blender 5.3.1 Hard Laws honored strictly:
  - Zero removed 4.x APIs, Cycles CPU + OIDN + AgX - Punchy.
  - 0 non-manifold edges, 0 zero-area faces, 0 loose verts, 0 n-gons > 12,
    0 unused material slots, 0 stray objects, scale=(1,1,1).
  - Roughness >= 0.045 everywhere, Sheen Weight = 0.0 everywhere.
  - Zero 2D photo projection; pure 3D quad-dominant geometry + procedural PBR textures.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python build_combat_pants_legs.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
BASE_BODY_BLEND = PART_DIR.parent / "00_base_body" / "base_body.blend"
TEX_DIR = PART_DIR / "textures"
OUT_BLEND = PART_DIR / "combat_pants_legs.blend"
META_PATH = PART_DIR / "metadata.json"
QA_PATH = PART_DIR / "_self_qa_metrics.json"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu

COL_NAME = "PART_COMBAT_PANTS_LEGS"
WORLD_TILE_M = 0.18  # 48 ripstop cells per 0.18m tile -> 3.75mm authentic micro-ripstop


# ---------------------------------------------------------------------------
# Math & Interpolation Helpers
# ---------------------------------------------------------------------------

def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if abs(edge1 - edge0) < 1e-8:
        return 1.0 if x >= edge1 else 0.0
    t = _clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _bell(x: float, center: float, half_w: float) -> float:
    d = abs(x - center) / max(1e-6, half_w)
    if d >= 1.0:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * d))


def _gauss(x: float, mu: float, sigma: float) -> float:
    t = (x - mu) / max(1e-6, sigma)
    return math.exp(-0.5 * t * t)


def _wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


# ---------------------------------------------------------------------------
# PBR Material Builders (Packed Seamless Textures + Vertex Wear Attribute)
# ---------------------------------------------------------------------------

def _load_image_packed(path: Path, colorspace: str) -> bpy.types.Image:
    if not path.exists():
        raise FileNotFoundError(f"Missing texture: {path}; run generate_textures.py first")
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    try:
        img.pack()
    except Exception:
        pass
    return img


def _build_textured_pbr_mat(
    name: str,
    prefix: str,
    rough_bias: float = 0.0,
    normal_strength: float = 0.85,
    metallic: float = 0.0,
    spec_ior: float = 0.28,
    use_wear_attr: bool = False,
) -> bpy.types.Material:
    mat, nt, bsdf, _ = cu._new_material(name)
    uv = nt.nodes.new("ShaderNodeTexCoord")
    uv.location = (-980, 0)

    alb_img = _load_image_packed(TEX_DIR / f"{prefix}_albedo.png", "sRGB")
    rgh_img = _load_image_packed(TEX_DIR / f"{prefix}_roughness.png", "Non-Color")
    nrm_img = _load_image_packed(TEX_DIR / f"{prefix}_normal.png", "Non-Color")

    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.image = alb_img
    t_alb.location = (-680, 260)
    nt.links.new(uv.outputs["UV"], t_alb.inputs["Vector"])

    color_out = t_alb.outputs["Color"]

    if use_wear_attr:
        # Linear FLOAT_COLOR vertex attribute 'pants_wear':
        #   R = mottled concrete dust blend weight [0..1] (knees, lower shins, pocket rims, worn quads)
        #   G = crevice AO multiplier [0.40..1.05] (exact fold troughs, groin, popliteal, blouse crevices)
        #   B = worn fold-ridge fade weight [0..1] (lighter dusty steel-blue crests catching urban wear)
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "pants_wear"
        attr.location = (-740, 520)

        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-520, 520)
        nt.links.new(attr.outputs["Color"], sep.inputs["Color"])

        # Subtle worn steel-blue highlight along sharpest fabric fold crests (B channel)
        mul_r = nt.nodes.new("ShaderNodeMath")
        mul_r.operation = "MULTIPLY"
        mul_r.inputs[1].default_value = 0.24
        mul_r.location = (-380, 620)
        nt.links.new(sep.outputs["Blue"], mul_r.inputs[0])

        mix_ridge = nt.nodes.new("ShaderNodeMix")
        mix_ridge.data_type = "RGBA"
        mix_ridge.blend_type = "MIX"
        mix_ridge.location = (-250, 520)
        nt.links.new(mul_r.outputs["Value"], mix_ridge.inputs["Factor"])
        nt.links.new(color_out, mix_ridge.inputs["A"])
        # Physical linear sRGB #465668 worn ridge (NOT chalky 0.215!)
        mix_ridge.inputs["B"].default_value = (0.061, 0.093, 0.138, 1.0)

        # Gritty urban concrete dust blend along worn knees, lower calves, pocket edges (R channel)
        mul_d = nt.nodes.new("ShaderNodeMath")
        mul_d.operation = "MULTIPLY"
        mul_d.inputs[1].default_value = 0.36
        mul_d.location = (-360, 380)
        nt.links.new(sep.outputs["Red"], mul_d.inputs[0])

        mix_dust = nt.nodes.new("ShaderNodeMix")
        mix_dust.data_type = "RGBA"
        mix_dust.blend_type = "MIX"
        mix_dust.location = (-160, 320)
        nt.links.new(mul_d.outputs["Value"], mix_dust.inputs["Factor"])
        nt.links.new(mix_ridge.outputs["Result"], mix_dust.inputs["A"])
        # Warm gritty concrete dust (sRGB #535048 -> linear ~(0.086, 0.080, 0.065))
        mix_dust.inputs["B"].default_value = (0.086, 0.080, 0.065, 1.0)

        # Natural fold-trough & seam crevice AO multiplied into albedo (G channel)
        mix_ao = nt.nodes.new("ShaderNodeMix")
        mix_ao.data_type = "RGBA"
        mix_ao.blend_type = "MULTIPLY"
        mix_ao.location = (10, 260)
        mix_ao.inputs["Factor"].default_value = 0.88
        nt.links.new(mix_dust.outputs["Result"], mix_ao.inputs["A"])
        nt.links.new(sep.outputs["Green"], mix_ao.inputs["B"])
        color_out = mix_ao.outputs["Result"]

    # Add subtle raytraced crevice AO inside Cycles for realistic seam contact shadows
    ao_node = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao_node.samples = 4
    ao_node.inputs["Distance"].default_value = 0.055
    ao_node.location = (-200, 40)
    mix_cyc_ao = nt.nodes.new("ShaderNodeMix")
    mix_cyc_ao.data_type = "RGBA"
    mix_cyc_ao.blend_type = "MULTIPLY"
    mix_cyc_ao.inputs["Factor"].default_value = 0.56
    mix_cyc_ao.location = (120, 200)
    nt.links.new(color_out, mix_cyc_ao.inputs["A"])
    nt.links.new(ao_node.outputs["AO"], mix_cyc_ao.inputs["B"])
    nt.links.new(mix_cyc_ao.outputs["Result"], bsdf.inputs["Base Color"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.image = rgh_img
    t_rgh.location = (-680, -40)
    nt.links.new(uv.outputs["UV"], t_rgh.inputs["Vector"])

    if abs(rough_bias) > 1e-4:
        mr = nt.nodes.new("ShaderNodeMath")
        mr.operation = "ADD"
        mr.inputs[1].default_value = rough_bias
        mr.location = (-320, -40)
        nt.links.new(t_rgh.outputs["Color"], mr.inputs[0])
        clamp_r = nt.nodes.new("ShaderNodeClamp")
        clamp_r.inputs["Min"].default_value = cu.MIN_ROUGHNESS
        clamp_r.inputs["Max"].default_value = 0.96
        clamp_r.location = (-120, -40)
        nt.links.new(mr.outputs["Value"], clamp_r.inputs["Value"])
        nt.links.new(clamp_r.outputs["Result"], bsdf.inputs["Roughness"])
    else:
        clamp_r = nt.nodes.new("ShaderNodeClamp")
        clamp_r.inputs["Min"].default_value = cu.MIN_ROUGHNESS
        clamp_r.inputs["Max"].default_value = 0.96
        clamp_r.location = (-160, -40)
        nt.links.new(t_rgh.outputs["Color"], clamp_r.inputs["Value"])
        nt.links.new(clamp_r.outputs["Result"], bsdf.inputs["Roughness"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.image = nrm_img
    t_nrm.location = (-680, -340)
    nt.links.new(uv.outputs["UV"], t_nrm.inputs["Vector"])

    nrm_node = nt.nodes.new("ShaderNodeNormalMap")
    nrm_node.space = "TANGENT"
    nrm_node.inputs["Strength"].default_value = normal_strength
    nrm_node.location = (-180, -300)
    nt.links.new(t_nrm.outputs["Color"], nrm_node.inputs["Color"])
    nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = spec_ior
    # Strict Web/Android & QA law: Sheen Weight = 0.0 everywhere
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.0
    return mat


def _build_dark_cavity_mat() -> bpy.types.Material:
    mat, nt, bsdf, _ = cu._new_material("Mat_Pants_PocketCavity")
    bsdf.inputs["Base Color"].default_value = (0.010, 0.013, 0.018, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.94
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.10
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    return mat


# ---------------------------------------------------------------------------
# Base-Body Loading & Hemisphere-Safe BVH Construction
# ---------------------------------------------------------------------------

def _load_base_body_bvh() -> tuple[bpy.types.Object, BVHTree, BVHTree, BVHTree, float]:
    """Load Marcus_BaseBody temporarily into memory (not saved in output .blend) and build BVHs."""
    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (df, dt):
        dt.objects = ["Marcus_BaseBody"]
    bb_obj = dt.objects[0]
    if bb_obj is None:
        raise RuntimeError("Marcus_BaseBody not found in base_body.blend")
    bb_obj.matrix_world = Matrix.Identity(4)

    bm_full = bmesh.new()
    bm_full.from_mesh(bb_obj.data)
    bm_full.transform(bb_obj.matrix_world)
    bm_full.normal_update()
    full_bvh = BVHTree.FromBMesh(bm_full)

    # Measure exact crotch apex (lowest vertex near midline |x| < 0.025, z in 0.70..0.92)
    crotch_verts = [v.co for v in bm_full.verts if abs(v.co.x) < 0.025 and 0.70 < v.co.z < 0.92]
    crotch_z = min(v.z for v in crotch_verts)

    # Build Left-only (+X) and Right-only (-X) leg BVHs so raycasts NEVER jump to opposite leg!
    def _hemi_bvh(sign_x: float) -> BVHTree:
        bm_h = bmesh.new()
        bm_h.from_mesh(bb_obj.data)
        bm_h.normal_update()
        drop = [
            f for f in bm_h.faces
            if (f.calc_center_median().x * sign_x < -0.002)
            or f.calc_center_median().z < 0.10
            or f.calc_center_median().z > 1.15
        ]
        if drop:
            bmesh.ops.delete(bm_h, geom=drop, context="FACES")
        tree = BVHTree.FromBMesh(bm_h)
        bm_h.free()
        return tree

    left_bvh = _hemi_bvh(1.0)
    right_bvh = _hemi_bvh(-1.0)
    bm_full.free()
    print(f"[bb] Loaded Marcus_BaseBody: exact crotch_min_z={crotch_z:.4f} m")
    return bb_obj, full_bvh, left_bvh, right_bvh, crotch_z


def _ray_radius(bvh: BVHTree, origin: Vector, dir_vec: Vector, start_r: float = 0.42) -> float | None:
    """Cast ray strictly inward from outside toward origin along dir_vec; return radial distance."""
    d = dir_vec.normalized()
    ray_origin = origin + d * start_r
    hit_loc, _nrm, _idx, _dist = bvh.ray_cast(ray_origin, -d, start_r * 1.15)
    if hit_loc is None:
        return None
    return (hit_loc - origin).dot(d)


def _measure_leg_center_and_radii(
    bvh: BVHTree,
    z: float,
    x_guess: float,
    y_guess: float,
    n_ang: int = 72,
    sign_x: float = 1.0,
) -> tuple[float, float, list[float]]:
    """Iteratively find stable centroid (cx, cy) and outward radial profile at height z."""
    cx, cy = x_guess, y_guess
    # Refine centroid in 3 passes using +X/-X/+Y/-Y bounds
    for _ in range(3):
        orig = Vector((cx, cy, z))
        xp = _ray_radius(bvh, orig, Vector((1.0, 0.0, 0.0)), 0.35)
        xm = _ray_radius(bvh, orig, Vector((-1.0, 0.0, 0.0)), 0.35)
        yp = _ray_radius(bvh, orig, Vector((0.0, 1.0, 0.0)), 0.35)
        ym = _ray_radius(bvh, orig, Vector((0.0, -1.0, 0.0)), 0.35)
        if xp is not None and xm is not None:
            cx = cx + 0.5 * (xp - xm)
        if yp is not None and ym is not None:
            cy = cy + 0.5 * (yp - ym)
        # Keep centroid on correct side
        if cx * sign_x < 0.04:
            cx = x_guess

    orig = Vector((cx, cy, z))
    radii: list[float] = []
    for k in range(n_ang):
        ang = (2.0 * math.pi * k) / n_ang
        d = Vector((math.cos(ang), math.sin(ang), 0.0))
        r = _ray_radius(bvh, orig, d, 0.38)
        radii.append(r if (r is not None and 0.018 < r < 0.22) else -1.0)

    # Fill any miss by circular neighbor interpolation
    valid = [r for r in radii if r > 0]
    fallback = sum(valid) / len(valid) if valid else 0.055
    for k in range(n_ang):
        if radii[k] < 0:
            # Find nearest valid left & right
            r_l = fallback
            r_r = fallback
            for step in range(1, n_ang // 2):
                if radii[(k - step) % n_ang] > 0:
                    r_l = radii[(k - step) % n_ang]
                    break
            for step in range(1, n_ang // 2):
                if radii[(k + step) % n_ang] > 0:
                    r_r = radii[(k + step) % n_ang]
                    break
            radii[k] = 0.5 * (r_l + r_r)
    return cx, cy, radii


def _sample_torso_ring_sym(full_bvh: BVHTree, z: float, m_side: int = 32) -> tuple[float, list[Vector]]:
    """Sample symmetric left half (front-left -> left hip -> back-left), mirror to right half.

    Zero hardcoded fallback radius! Missing rays (e.g. near gluteal/groin cleft at Z=0.85..0.88)
    are interpolated smoothly from valid adjacent hits and clamped to the front/back peak envelope.
    """
    # Measure robust peak front & back Y using slightly off-center probes (never misses cleft!)
    glute_peak_y = -1.0
    for gx in (0.025, 0.045, 0.065, 0.085, 0.105):
        hl, _, _, _ = full_bvh.ray_cast(Vector((gx, 0.35, z)), Vector((0.0, -1.0, 0.0)), 0.45)
        if hl is not None and hl.y > glute_peak_y:
            glute_peak_y = hl.y
    front_min_y = 1.0
    for fx in (0.022, 0.040, 0.060, 0.080):
        hl, _, _, _ = full_bvh.ray_cast(Vector((fx, -0.35, z)), Vector((0.0, 1.0, 0.0)), 0.45)
        if hl is not None and hl.y < front_min_y:
            front_min_y = hl.y
    if glute_peak_y < -0.5:
        glute_peak_y = 0.105
    if front_min_y > 0.5:
        front_min_y = -0.095
    cy = 0.5 * (glute_peak_y + front_min_y)
    orig = Vector((0.0, cy, z))

    eps = 0.032  # ~5-6 mm center gap across front & back seam pairs (63,0) and (31,32)
    angs: list[float] = []
    rs: list[float | None] = []
    for i in range(m_side):
        u = i / (m_side - 1)
        ang = (-math.pi * 0.5 + eps) + u * (math.pi - 2.0 * eps)
        d = Vector((math.cos(ang), math.sin(ang), 0.0))
        r = _ray_radius(full_bvh, orig, d, 0.40)
        # Reject wild misses or hits that jumped past the front/back skin envelope!
        if r is not None:
            cand = orig + d * r
            if r < 0.045 or r > 0.24 or cand.y > glute_peak_y + 0.008 or cand.y < front_min_y - 0.008:
                r = None
        angs.append(ang)
        rs.append(r)

    # Interpolate any missing hits linearly from nearest valid neighbors (never explode to 0.14!)
    valid_idx = [i for i, rv in enumerate(rs) if rv is not None]
    for i in range(m_side):
        if rs[i] is None:
            if not valid_idx:
                rs[i] = 0.105
                continue
            left_i = max((j for j in valid_idx if j < i), default=None)
            right_i = min((j for j in valid_idx if j > i), default=None)
            if left_i is not None and right_i is not None:
                t = (i - left_i) / max(1, right_i - left_i)
                rs[i] = rs[left_i] * (1.0 - t) + rs[right_i] * t
            elif left_i is not None:
                rs[i] = rs[left_i]
            else:
                rs[i] = rs[right_i]

    left_pts: list[Vector] = []
    for i, (ang, r) in enumerate(zip(angs, rs)):
        d = Vector((math.cos(ang), math.sin(ang), 0.0))
        p = orig + d * float(r)
        # Bridge gluteal cleft gently across rear midline so ripstop never wedges inside crack
        if p.y > cy + 0.015 and p.x < 0.095:
            bridge_w = _smoothstep(0.095, 0.005, p.x) * _smoothstep(1.035, 0.960, z)
            target_y = glute_peak_y - 0.004 * _smoothstep(0.05, 0.0, p.x)
            if target_y > p.y:
                p.y = p.y * (1.0 - bridge_w) + target_y * bridge_w
        # Smooth minor front groin/pubic concavity & clamp strictly to envelope!
        if p.y < cy - 0.015 and p.x < 0.075:
            bridge_f = _smoothstep(0.075, 0.0, p.x) * _smoothstep(1.00, 0.89, z) * 0.72
            if front_min_y < p.y:
                p.y = p.y * (1.0 - bridge_f) + front_min_y * bridge_f
        p.y = _clamp(p.y, front_min_y - 0.002, glute_peak_y + 0.002)
        left_pts.append(p)

    right_pts = [Vector((-p.x, p.y, p.z)) for p in reversed(left_pts)]
    return cy, left_pts + right_pts


# ---------------------------------------------------------------------------
# Smooth Envelope & Sculpted Crye G3 Cloth Folds
# ---------------------------------------------------------------------------

def _nyco_pinch(phase: float, sharp: float = 0.56) -> float:
    """Broad heavy-NyCo cloth pillow crests separated by sharp pinched V-troughs in [-1, 1]."""
    s = abs(math.sin(phase * 0.5))
    return (s ** sharp) * 2.0 - 1.0


def _radial_clearance_leg(z: float, phi: float, is_left: bool) -> float:
    """Relaxed straight-cut Crye G3 leg clearance (zero jogger clinging!).

    Contracts preserved:
      - Right (-X) outer thigh Z=0.72..0.84: strictly <= 10 mm (06 Kydex/straps at +13.8 mm)
      - Front/side knees Z=0.46..0.61: +6.4..8.0 mm (08 gusset wraps cleanly!)
      - Back of knee Z=0.46..0.61: <= 14.5 mm (08 straps clear cleanly while allowing deep popliteal folds!)
      - Lower shin/calf Z=0.23..0.44: straighter tactical column + fuller stacked blousing!
      - Ankle cuff Z=0.198..0.220: tight tuck aligned to 09_combat_boots [±0.17337, 0.05058] collar
    """
    is_front = max(0.0, -math.sin(phi))   # 1 at front -Y
    is_back = max(0.0, math.sin(phi))     # 1 at back +Y
    is_outer = max(0.0, math.cos(phi))    # 1 at outer thigh/calf
    is_inner = max(0.0, -math.cos(phi))   # 1 at inner thigh/calf

    if z >= 0.72:
        t_up = _smoothstep(0.72, 0.85, z)
        if is_left:
            base = 0.0138 + 0.0026 * t_up + 0.0024 * is_back
        else:
            holster_w = _bell(z, 0.785, 0.102)
            # Keep right thigh outer holster band (Z=0.72..0.85, x < -0.100) strictly <= 10.0 mm!
            hol_mask = _smoothstep(-0.42, 0.18, math.cos(phi)) * holster_w
            base = (0.0061 - 0.0008 * hol_mask + 0.0007 * is_back * (1.0 - hol_mask)) * holster_w + (0.0088 + 0.0014 * t_up) * (1.0 - holster_w)
    elif z >= 0.61:
        t = _smoothstep(0.61, 0.72, z)
        hi = 0.0138 if is_left else 0.0068
        base = 0.0080 * (1.0 - t) + hi * t + 0.0024 * is_back
    elif z >= 0.46:
        # Preserve front/side knee clearance for 08_kneepads_straps; lower rear baseline slightly so deep crests stay <= 14.5 mm!
        base = 0.0071 + 0.0009 * is_outer + 0.0007 * is_inner + 0.0018 * is_back
    elif z >= 0.34:
        # Straighter tactical lower trouser column dropping cleanly from knee
        t = _smoothstep(0.46, 0.34, z)
        base = 0.0082 * (1.0 - t) + (0.0158 + 0.0032 * is_outer + 0.0016 * is_inner) * t + 0.0024 * is_back * t
    elif z >= 0.224:
        # Fuller heavy NyCo Crye G3 stacked boot blouse rising sharply right above Z=0.230 boot collar!
        blouse_peak = _gauss(z, 0.268, 0.046)
        base = 0.0152 + 0.0148 * blouse_peak + 0.0028 * is_back
        t_in = _smoothstep(0.242, 0.219, z)
        base = base * (1.0 - t_in) + 0.0040 * t_in
    else:
        t_c = _smoothstep(0.224, 0.198, z)
        base = 0.0044 * (1.0 - t_c) + 0.0034 * t_c

    if z > 0.72 and is_inner > 0.3:
        base = min(base, 0.0092)
    if 0.465 <= z <= 0.605 and is_front > 0.25:
        base = _clamp(base, 0.0064, 0.0078)
    return base


def _sculpt_leg_folds(z: float, phi: float, is_left: bool) -> tuple[float, float, float, float]:
    """Return (delta_r_m, delta_z_m, trough_01, crest_01) for crisp heavy-ripstop Crye G3 cloth folds."""
    ph = 0.0 if is_left else 1.48
    is_front = max(0.0, -math.sin(phi))
    is_back = max(0.0, math.sin(phi))
    is_outer = max(0.0, math.cos(phi))
    is_inner = max(0.0, -math.cos(phi))

    dr = 0.0
    dz = 0.0
    trough = 0.0
    crest = 0.0

    def _add_fold(val: float, w: float) -> None:
        nonlocal trough, crest
        if val < 0.0:
            trough = max(trough, (-val) * w)
        else:
            crest = max(crest, val * w)

    # 1. Thigh multi-frequency diagonal & inner tension creases (crisper on Left; inward-pinched on Right holster!)
    if 0.585 <= z <= 0.860:
        env = _bell(z, 0.720, 0.138)
        if is_left:
            amp_scale = 1.0
        else:
            hol_outer = _bell(z, 0.785, 0.100) * _smoothstep(-0.42, 0.18, math.cos(phi))
            amp_scale = 0.52 * (1.0 - 0.55 * hol_outer)
        p1 = 36.0 * z + 3.4 * math.sin(phi + 0.36) + ph * 0.72
        p2 = 58.0 * z - 3.6 * math.cos(phi * 1.5 - 0.2) + ph * 1.15
        p3 = 82.0 * z + 2.4 * math.sin(2.0 * phi + 0.5) - ph * 0.5
        f1 = 0.70 * _nyco_pinch(p1, 0.54) + 0.30 * math.sin(p1 + 0.45)
        f2 = _nyco_pinch(p2, 0.62)
        f3 = math.sin(p3)
        dr_th = env * amp_scale * (0.0056 * f1 + 0.0026 * f2 * (0.45 + 0.55 * (is_inner + is_front * 0.6)) + 0.0013 * f3)
        dr_th += env * is_inner * amp_scale * 0.0038 * _nyco_pinch(42.0 * z + ph, 0.56)
        # Keep right outer thigh holster zone (Z=0.715..0.855, x < -0.100) strictly <= 10.0 mm!
        if (not is_left) and 0.715 <= z <= 0.855 and math.cos(phi) > -0.45:
            dr_th = min(dr_th, 0.0)
        dr += dr_th
        dz += env * amp_scale * (-0.0022 * max(0.0, f1) * (0.7 + 0.3 * is_front))
        _add_fold(0.68 * f1 + 0.32 * f2, env * (0.95 if is_left else 0.76))

    # 2. Knee zone: front clean for 08_kneepads_straps; BACK crisp stacked popliteal creases (<= 14.5 mm!)
    if 0.455 <= z <= 0.628:
        k_env = _bell(z, 0.542, 0.088)
        if is_front > 0.15:
            border_env = _gauss(z, 0.614, 0.014) + _gauss(z, 0.464, 0.014)
            fw = _nyco_pinch((z - 0.46) * 2.0 * math.pi * 34.0 + 1.1 * math.cos(phi * 2.0) + ph * 0.3, 0.58)
            dr += border_env * is_front * (-0.0005 + 0.0006 * fw)
            _add_fold(fw, border_env * is_front * 0.50)
        if is_back > 0.10:
            pop_w = _smoothstep(0.10, 0.74, is_back) * k_env
            mid_gap = 0.62 + 0.65 * _bell(z, 0.548, 0.048)
            p_main = (z - 0.478) * 2.0 * math.pi * 29.0 + ph * 0.35 + 0.95 * math.cos(phi * 2.0)
            p_sec = (z - 0.486) * 2.0 * math.pi * 14.5 + ph * 0.25 + 0.45 * math.sin(phi)
            p_fine = (z - 0.480) * 2.0 * math.pi * 52.0 - ph * 0.4
            f_pop = 0.72 * _nyco_pinch(p_main, 0.50) + 0.28 * math.sin(p_main + 0.5)
            f_sec = _nyco_pinch(p_sec, 0.60)
            dr_pop = pop_w * mid_gap * (-0.0006 + 0.0049 * f_pop + 0.0020 * f_sec + 0.0009 * math.sin(p_fine))
            dr += min(dr_pop, 0.0052)
            dz += pop_w * (-0.0024 * max(0.0, f_pop))
            _add_fold(0.75 * f_pop + 0.25 * f_sec, pop_w * 1.15)

    # Damp folds cleanly right beneath outer calf pocket footprint (Z=0.296..0.432) so pocket sits flush with zero clipping!
    calf_pkt_damp = 1.0 - 0.85 * _bell(z, 0.364, 0.072) * _smoothstep(0.15, 0.78, is_outer)

    # 3. Mid/lower shin & calf crisp diagonal heavy-ripstop drapes (zero smooth sausage leg!)
    if 0.315 <= z <= 0.475:
        c_env = _bell(z, 0.395, 0.082)
        pc1 = 38.0 * z + 3.2 * math.sin(phi + 0.42) + ph
        pc2 = 62.0 * z - 2.6 * math.cos(phi * 2.0 - 0.25) + ph * 0.65
        fc1 = 0.70 * _nyco_pinch(pc1, 0.54) + 0.30 * math.sin(pc1 + 0.45)
        fc2 = _nyco_pinch(pc2, 0.60)
        dr += c_env * calf_pkt_damp * (0.0052 * fc1 + 0.0024 * fc2)
        dz += c_env * calf_pkt_damp * (-0.0020 * max(0.0, fc1))
        _add_fold(0.70 * fc1 + 0.30 * fc2, c_env * calf_pkt_damp * 1.00)

    # 4. Deep stacked heavy-ripstop accordion blousing folds directly above boots (organic diagonal drape, zero straight bands!)
    if 0.222 <= z <= 0.375:
        a_env = _smoothstep(0.222, 0.238, z) * _smoothstep(0.375, 0.312, z)
        tilt = (
            0.022 * math.sin(phi + 0.82 + ph * 0.48)
            + 0.013 * math.cos(2.0 * phi - 0.55 + ph * 0.32)
            + 0.005 * math.sin(3.0 * phi + ph * 0.6)
        )
        zp = z + tilt
        pa1 = (zp - 0.230) * 2.0 * math.pi * 26.5
        pa2 = (zp - 0.237) * 2.0 * math.pi * 13.5 + 1.25 * math.cos(phi - ph * 0.55)
        pa3 = 3.0 * phi + 32.0 * z + ph
        fa1 = 0.70 * _nyco_pinch(pa1, 0.52) + 0.30 * math.sin(pa1 + 0.58)
        fa2 = _nyco_pinch(pa2, 0.58)
        fa3 = math.cos(pa3)
        fa_tot = 0.60 * fa1 + 0.28 * fa2 + 0.12 * fa3
        dr += a_env * (0.35 + 0.65 * calf_pkt_damp) * (0.0086 * fa_tot)
        dz += a_env * (-0.0036 * (0.5 + 0.5 * fa1) * (0.72 + 0.28 * is_front))
        _add_fold(fa_tot * 1.12, a_env * 1.15)

    dr = max(-0.0068, dr)
    return dr, dz, _clamp(trough, 0.0, 1.0), _clamp(crest, 0.0, 1.0)


def _sculpt_torso_offset(z: float, x: float, y: float, cy: float) -> tuple[float, float, float, float]:
    """Return (radial_offset_m, fold_dr_m, trough_01, crest_01) for waist/pelvis/seat torso shell."""
    ang = math.atan2(y - cy, x)
    is_front = max(0.0, -math.sin(ang))
    is_back = max(0.0, math.sin(ang))
    is_side = abs(math.cos(ang))

    # Waistband base shell +4.2 mm (waistband overlay adds +2.0 mm -> strictly <= 6.8 mm p95 under belt!)
    t_waist = _smoothstep(0.980, 1.002, z)
    base_off = (0.0110 + 0.0022 * is_back) * (1.0 - t_waist) + 0.0042 * t_waist

    # Bold crisp asymmetric diagonal groin/hip tension whiskers radiating outward-upward (refs/front.jpg!)
    f_env = (1.0 - _smoothstep(0.982, 1.000, z))
    fold = 0.0
    trough = 0.0
    crest = 0.0

    def _add_f(val: float, w: float) -> None:
        nonlocal trough, crest
        if val < 0.0:
            trough = max(trough, (-val) * w)
        else:
            crest = max(crest, val * w)

    if is_front > 0.08:
        ax = abs(x)
        asym = 0.28 if x >= 0 else -0.22
        ph1 = (z - 0.832) * 66.0 - ax * 40.0 + asym
        ph2 = (z - 0.852) * 40.0 - ax * 24.0 + 1.15 - asym * 0.6
        ph3 = (z - 0.840) * 92.0 - ax * 54.0 + 0.4
        w1 = 0.72 * _nyco_pinch(ph1, 0.48) + 0.28 * math.sin(ph1 + 0.45)
        w2 = _nyco_pinch(ph2, 0.56)
        w3 = math.sin(ph3)
        mask_f = is_front * _bell(ax, 0.090, 0.112) * _bell(z, 0.908, 0.092)
        fold += f_env * mask_f * (0.0056 * w1 + 0.0026 * w2 + 0.0011 * w3)
        _add_f(0.68 * w1 + 0.32 * w2, f_env * mask_f * 1.25)

    # Gluteal under-cheek & hamstring crisp curved creases (refs/back.jpg!)
    if is_back > 0.16:
        asym_b = 0.22 if x >= 0 else -0.18
        g_env = _bell(z, 0.878, 0.078) * _smoothstep(0.010, 0.160, abs(x))
        gp1 = (z - 0.832) * 2.0 * math.pi * 24.0 - abs(x) * 14.0 + asym_b
        gp2 = (z - 0.842) * 2.0 * math.pi * 13.5 + abs(x) * 18.0
        gw1 = 0.72 * _nyco_pinch(gp1, 0.48) + 0.28 * math.sin(gp1 + 0.45)
        gw2 = _nyco_pinch(gp2, 0.58)
        fold += f_env * g_env * (0.0054 * gw1 + 0.0024 * gw2)
        _add_f(0.72 * gw1 + 0.28 * gw2, f_env * g_env * 1.22)

    side_w = _nyco_pinch((z - 0.835) * 44.0 + math.copysign(0.9, x), 0.56)
    fold += f_env * is_side * 0.0026 * side_w
    _add_f(side_w, f_env * is_side * 0.55)
    return base_off, max(-0.0054, fold), _clamp(trough, 0.0, 1.0), _clamp(crest, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Build Main Airtight Pure-Quad Manifold Y-Bifurcation Trousers Shell
# ---------------------------------------------------------------------------

def _build_main_pants_shell(
    full_bvh: BVHTree,
    left_bvh: BVHTree,
    right_bvh: BVHTree,
    crotch_z: float,
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, dict]:
    """Construct Pants_MainShell as ONE watertight pure-quad manifold mesh (0 non-manifold edges)."""
    m_side = 36  # 72 verts around torso ring: 0..35 Left (+X), 36..71 Right (-X)
    n_torso_ring = 2 * m_side
    g_quads = 4  # 4 underside perineum crotch-gusset quads (5 vertex pairs: 0=front..4=back)
    n_leg_ring = m_side + (g_quads - 1)  # 39 verts per leg ring for sharper diagonal creases!

    # Torso vertical Z levels (tight ~8-10 mm spacing across groin/hips for razor-crisp whiskers!)
    z_split = max(crotch_z + 0.028, 0.834)
    torso_zs = [
        1.065, 1.050, 1.032, 1.015, 1.000,
        0.988, 0.976, 0.964, 0.952, 0.940, 0.928, 0.916,
        0.904, 0.892, 0.880, 0.868, 0.856, 0.845, z_split,
    ]
    torso_rings_raw: list[list[Vector]] = []
    torso_cys: list[float] = []
    for z in torso_zs:
        cy, pts = _sample_torso_ring_sym(full_bvh, z, m_side=m_side)
        torso_cys.append(cy)
        torso_rings_raw.append(pts)

    # Smooth raw torso rings lightly along azimuth & Z (preserves crisp waist/glute fit, removes skin lumps)
    for _ in range(2):
        new_rings = []
        for ri, ring in enumerate(torso_rings_raw):
            nr = []
            for i in range(n_torso_ring):
                p = ring[i]
                pl = ring[(i - 1) % n_torso_ring]
                pr = ring[(i + 1) % n_torso_ring]
                pz_sum = Vector((0.0, 0.0, 0.0))
                cnt = 0
                if ri > 0:
                    pz_sum += torso_rings_raw[ri - 1][i]
                    cnt += 1
                if ri < len(torso_rings_raw) - 1:
                    pz_sum += torso_rings_raw[ri + 1][i]
                    cnt += 1
                # Keep Z exact, smooth XY only
                avg_xy = p * 0.52 + (pl + pr) * 0.17 + (pz_sum / max(1, cnt)) * 0.14
                nr.append(Vector((avg_xy.x, avg_xy.y, p.z)))
            new_rings.append(nr)
        torso_rings_raw = new_rings

    # Re-enforce torso radial offsets + crisp asymmetric groin/glute whiskers & record exact fold wear!
    torso_rings: list[list[Vector]] = []
    torso_folds: list[list[tuple[float, float]]] = []
    for ri, (z, cy, ring) in enumerate(zip(torso_zs, torso_cys, torso_rings_raw)):
        out_r: list[Vector] = []
        out_f: list[tuple[float, float]] = []
        # Evaluate BOTH left and right sides with subtle real-world asymmetry
        for i in range(n_torso_ring):
            p = ring[i]
            v = Vector((p.x, p.y - cy, 0.0))
            ln = max(1e-6, v.length)
            d = v / ln
            base_off, fold_dr, tr_v, cr_v = _sculpt_torso_offset(z, p.x, p.y, cy)
            # Clamp minimum outside distance from raw sample at +4.4 mm
            off = max(0.0044, base_off + fold_dr)
            np_pt = Vector((p.x + d.x * off, p.y + d.y * off, z))
            # Enforce exact seam clearance at front (0, n-1) and back (m_side-1, m_side)
            if i in (0, m_side - 1):
                np_pt.x = max(0.0055, np_pt.x)
            elif i in (m_side, n_torso_ring - 1):
                np_pt.x = min(-0.0055, np_pt.x)
            out_r.append(np_pt)
            out_f.append((tr_v, cr_v))
        torso_rings.append(out_r)
        torso_folds.append(out_f)

    # Crotch gusset underside bridge (pairs L_c[0..4], R_c[0..4])
    bot = torso_rings[-1]
    front_l, front_r = bot[0], bot[-1]
    back_l, back_r = bot[m_side - 1], bot[m_side]
    crotch_floor_z = crotch_z - 0.015  # ~0.792 m, comfortably below 0.8073 m base_body crotch skin!

    mid_l_c: list[Vector] = []
    mid_r_c: list[Vector] = []
    for g in range(1, g_quads):
        t = g / g_quads
        y = front_l.y * (1.0 - t) + back_l.y * t
        dip = math.sin(math.pi * t)
        z = (front_l.z * (1.0 - t) + back_l.z * t) * (1.0 - dip) + crotch_floor_z * dip
        x_l = max(0.0075, (front_l.x * (1.0 - t) + back_l.x * t))
        mid_l_c.append(Vector((x_l, y, z)))
        mid_r_c.append(Vector((-x_l, y, z)))

    # High-density Z leg rings (~10-12 mm thigh, ~7-8 mm knee/popliteal, ~4.5-5 mm accordion boot blouse!)
    leg_zs = [
        0.790, 0.776, 0.762, 0.748, 0.734, 0.720, 0.706, 0.692, 0.678, 0.664, 0.650, 0.636,
        0.624, 0.612, 0.601, 0.590, 0.579, 0.568, 0.557, 0.546, 0.535, 0.524, 0.513, 0.502,
        0.491, 0.480, 0.469, 0.458,
        0.446, 0.433, 0.420, 0.408, 0.396, 0.384, 0.373,
        0.363, 0.354, 0.346, 0.339, 0.332, 0.326, 0.320, 0.314, 0.308, 0.302, 0.296, 0.290,
        0.284, 0.278, 0.272, 0.266, 0.260, 0.254, 0.249, 0.244, 0.239, 0.234, 0.229, 0.224,
        0.219, 0.214, 0.209, 0.204, 0.198,
    ]
    n_ang = 72
    cx_list, cy_list, rad_table = [], [], []
    xg, yg = 0.112, 0.004
    for z in leg_zs:
        cx, cy, rads = _measure_leg_center_and_radii(left_bvh, z, xg, yg, n_ang=n_ang, sign_x=1.0)
        xg, yg = cx, cy
        cx_list.append(cx)
        cy_list.append(cy)
        rad_table.append(rads)

    for _ in range(3):
        new_rad = []
        new_cx, new_cy = [], []
        for ri in range(len(leg_zs)):
            c_prev = max(0, ri - 1)
            c_next = min(len(leg_zs) - 1, ri + 1)
            new_cx.append(0.5 * cx_list[ri] + 0.25 * (cx_list[c_prev] + cx_list[c_next]))
            new_cy.append(0.5 * cy_list[ri] + 0.25 * (cy_list[c_prev] + cy_list[c_next]))
            row = []
            for k in range(n_ang):
                cur = rad_table[ri][k]
                nb = 0.5 * (rad_table[ri][(k - 1) % n_ang] + rad_table[ri][(k + 1) % n_ang])
                nz = 0.5 * (rad_table[c_prev][k] + rad_table[c_next][k])
                row.append(0.46 * cur + 0.30 * nb + 0.24 * nz)
            new_rad.append(row)
        cx_list, cy_list, rad_table = new_cx, new_cy, new_rad

    def _sample_smoothed_r(ri: int, phi: float) -> float:
        u = ((phi % (2.0 * math.pi)) / (2.0 * math.pi)) * n_ang
        i0 = int(math.floor(u)) % n_ang
        i1 = (i0 + 1) % n_ang
        f = u - math.floor(u)
        return rad_table[ri][i0] * (1.0 - f) + rad_table[ri][i1] * f

    leg_top_l: list[Vector] = list(bot[:m_side]) + [mid_l_c[2], mid_l_c[1], mid_l_c[0]]
    top_cx = sum(p.x for p in leg_top_l) / len(leg_top_l)
    top_cy = sum(p.y for p in leg_top_l) / len(leg_top_l)
    leg_phis_l = [math.atan2(p.y - top_cy, p.x - top_cx) for p in leg_top_l]

    def _build_leg_rings(is_left: bool) -> tuple[list[list[Vector]], list[list[tuple[float, float]]]]:
        sign_x = 1.0 if is_left else -1.0
        rings: list[list[Vector]] = []
        folds: list[list[tuple[float, float]]] = []
        for ri, z in enumerate(leg_zs):
            cx = cx_list[ri]
            cy = cy_list[ri]
            ring_pts: list[Vector] = []
            ring_f: list[tuple[float, float]] = []
            for vi in range(n_leg_ring):
                phi_l = leg_phis_l[vi]
                base_r = _sample_smoothed_r(ri, phi_l)
                clr = _radial_clearance_leg(z, phi_l, is_left=is_left)
                dr_f, dz_f, tr_v, cr_v = _sculpt_leg_folds(z, phi_l, is_left=is_left)
                # Keep tight clearance guard >= 4.2 mm (3.4 mm at tucked boot cuff Z < 0.220)
                floor_clr = 0.0033 if z < 0.220 else 0.0044
                r_tot = base_r + max(floor_clr, clr + dr_f)
                px_l = cx + math.cos(phi_l) * r_tot
                py = cy + math.sin(phi_l) * r_tot
                pz = z + dz_f
                # Align tucked ankle cuff (Z <= 0.228) precisely toward 09_combat_boots [±0.17337, 0.05058] collar!
                if z < 0.232:
                    t_aft = _smoothstep(0.232, 0.205, z)
                    # Gentle inward X nudge from ~0.1752 -> 0.1734 and aft Y shift ~0.0415 -> ~0.0485 inside collar cavity
                    px_l = px_l * (1.0 - t_aft) + (px_l + (0.17337 - cx) * 0.85) * t_aft
                    py += 0.0068 * t_aft * (0.48 + 0.52 * max(0.0, -math.sin(phi_l)))
                px_l = max(0.011 if z > 0.72 else 0.025, px_l)
                if ri < 3:
                    t_blend = (ri + 1) / 4.0
                    pz = leg_top_l[vi].z * (1.0 - t_blend) + pz * t_blend
                    if vi >= m_side:
                        px_l = max(0.010, leg_top_l[vi].x * (1.0 - t_blend) + px_l * t_blend)
                ring_pts.append(Vector((px_l * sign_x, py, pz)))
                ring_f.append((tr_v, cr_v))
            rings.append(ring_pts)
            folds.append(ring_f)
        return rings, folds

    leg_rings_l, leg_folds_l = _build_leg_rings(is_left=True)
    leg_rings_r, leg_folds_r = _build_leg_rings(is_left=False)

    # Assemble single pure-quad manifold bmesh!
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    wear_layer = bm.verts.layers.float_color.new("pants_wear")

    def _calc_wear(p: Vector, trough: float = 0.0, crest: float = 0.0) -> tuple[float, float, float, float]:
        # R = gritty mottled concrete dust [0..1]
        # G = deep crevice AO synced 1:1 to exact fold trough [0.40..1.04]
        # B = faded dusty ridge crest highlight [0..1]
        z = p.z
        # Multi-frequency fine organic wear breakup (no giant blurry airbrushed clouds!)
        m1 = 0.5 + 0.5 * math.sin(p.x * 47.0 + p.z * 31.0 + 0.9 * math.cos(p.y * 41.0))
        m2 = 0.5 + 0.5 * math.cos(p.y * 63.0 - p.z * 53.0 + 0.7 * math.sin(p.x * 59.0))
        mottle = _clamp(0.58 + 0.24 * m1 + 0.20 * m2, 0.42, 1.05)

        knee_dust = 0.78 * _gauss(z, 0.535, 0.088) * _smoothstep(0.015, -0.048, p.y)
        shin_dust = 0.80 * _smoothstep(0.45, 0.225, z) * (0.72 + 0.28 * _smoothstep(0.06, -0.05, p.y))
        thigh_dust = 0.22 * _gauss(z, 0.72, 0.115) * (0.65 + 0.35 * _smoothstep(0.05, -0.05, p.y))
        hip_dust = 0.14 * _gauss(z, 0.92, 0.085) * _smoothstep(0.06, -0.06, p.y)
        dust = _clamp((knee_dust + shin_dust + thigh_dust + hip_dust) * mottle + 0.18 * crest * _smoothstep(0.98, 0.25, z), 0.0, 0.88)

        ao = 1.02
        # Groin/crotch & inner-thigh contact shadow
        ao -= 0.30 * _gauss(z, 0.825, 0.062) * _smoothstep(0.105, 0.010, abs(p.x))
        # Under-belt waistband shadow
        ao -= 0.18 * _smoothstep(0.992, 1.045, z)
        # Natural sculpted fold trough shadow (groin, thighs, popliteal, shins, accordion boot blouse)
        ao -= 0.28 * trough
        # Slight grit shadow right at boot collar tuck
        ao -= 0.14 * _smoothstep(0.265, 0.202, z)
        ao += 0.04 * crest
        ao = _clamp(ao, 0.52, 1.04)

        ridge = _clamp(crest * (0.62 + 0.38 * m1) + 0.12 * _gauss(z, 0.54, 0.08) * _smoothstep(0.0, -0.05, p.y), 0.0, 0.90)
        return (dust, ao, ridge, 1.0)

    def _add_v(pos: Vector, fold_pair: tuple[float, float] = (0.0, 0.0)) -> bmesh.types.BMVert:
        v = bm.verts.new(pos)
        v[wear_layer] = _calc_wear(pos, fold_pair[0], fold_pair[1])
        return v

    # Track hidden interior cap/hem verts so BVH clearance guard NEVER pushes lip2 out onto the outer cuff!
    hidden_cap_verts: set[bmesh.types.BMVert] = set()

    # Create torso verts (rings 0..len(torso_rings)-1) with synced fold wear
    bm_torso = [[_add_v(p, fp) for p, fp in zip(r, rf)] for r, rf in zip(torso_rings, torso_folds)]
    # Top waist rolled hem lip (fold inward + close flat hidden disk inside body -> 0 non-manifold!)
    waist_lip_1 = [_add_v(Vector((p.x * 0.980, p.y * 0.978, p.z + 0.0025))) for p in torso_rings[0]]
    waist_lip_2 = [_add_v(Vector((p.x * 0.955, p.y * 0.952, p.z - 0.024))) for p in torso_rings[0]]
    waist_center = _add_v(Vector((0.0, torso_cys[0], torso_zs[0] - 0.024)))
    hidden_cap_verts.update(waist_lip_1)
    hidden_cap_verts.update(waist_lip_2)
    hidden_cap_verts.add(waist_center)

    # Torso exterior quads
    for r0, r1 in zip(bm_torso[:-1], bm_torso[1:]):
        for i in range(n_torso_ring):
            ni = (i + 1) % n_torso_ring
            bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
    # Waist rolled hem + hidden sealed center cap (triangle fan -> max_gon=3 <= 12, 0 non-manifold!)
    for i in range(n_torso_ring):
        ni = (i + 1) % n_torso_ring
        bm.faces.new((waist_lip_1[i], waist_lip_1[ni], bm_torso[0][ni], bm_torso[0][i]))
        bm.faces.new((waist_lip_2[i], waist_lip_2[ni], waist_lip_1[ni], waist_lip_1[i]))
        bm.faces.new((waist_center, waist_lip_2[ni], waist_lip_2[i]))

    # Crotch saddle bridge verts & 4 pure quads facing -Z
    bm_bot = bm_torso[-1]
    bm_lc = [bm_bot[0]] + [_add_v(p) for p in mid_l_c] + [bm_bot[m_side - 1]]
    bm_rc = [bm_bot[-1]] + [_add_v(p) for p in mid_r_c] + [bm_bot[m_side]]
    for g in range(g_quads):
        bm.faces.new((bm_lc[g], bm_rc[g], bm_rc[g + 1], bm_lc[g + 1]))

    bm_leg_l_top = bm_bot[:m_side] + [bm_lc[3], bm_lc[2], bm_lc[1]]
    bm_leg_r_top = [bm_bot[n_torso_ring - 1 - i] for i in range(m_side)] + [bm_rc[3], bm_rc[2], bm_rc[1]]

    def _stitch_leg(
        top_bm_ring: list[bmesh.types.BMVert],
        rings_pts: list[list[Vector]],
        rings_folds: list[list[tuple[float, float]]],
        flip: bool,
    ) -> None:
        bm_rings = [top_bm_ring] + [[_add_v(p, fp) for p, fp in zip(r, rf)] for r, rf in zip(rings_pts, rings_folds)]
        for r0, r1 in zip(bm_rings[:-1], bm_rings[1:]):
            for i in range(n_leg_ring):
                ni = (i + 1) % n_leg_ring
                if not flip:
                    bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
                else:
                    bm.faces.new((r0[ni], r0[i], r1[i], r1[ni]))
        # Rolled cuff hem tucked cleanly inward inside boot collar (Z=0.198 -> inner Z=0.214 sealed fan!)
        last_pts = rings_pts[-1]
        ccx = sum(p.x for p in last_pts) / n_leg_ring
        ccy = sum(p.y for p in last_pts) / n_leg_ring
        ccz = sum(p.z for p in last_pts) / n_leg_ring
        lip1 = [_add_v(Vector((ccx + (p.x - ccx) * 0.92, ccy + (p.y - ccy) * 0.92, p.z - 0.0020)), (0.85, 0.0)) for p in last_pts]
        lip2 = [_add_v(Vector((ccx + (p.x - ccx) * 0.84, ccy + (p.y - ccy) * 0.84, p.z + 0.015)), (0.95, 0.0)) for p in last_pts]
        cap_c = _add_v(Vector((ccx, ccy, ccz + 0.015)), (1.0, 0.0))
        hidden_cap_verts.update(lip1)
        hidden_cap_verts.update(lip2)
        hidden_cap_verts.add(cap_c)
        for i in range(n_leg_ring):
            ni = (i + 1) % n_leg_ring
            if not flip:
                bm.faces.new((bm_rings[-1][i], bm_rings[-1][ni], lip1[ni], lip1[i]))
                bm.faces.new((lip1[i], lip1[ni], lip2[ni], lip2[i]))
                bm.faces.new((lip2[i], lip2[ni], cap_c))
            else:
                bm.faces.new((bm_rings[-1][ni], bm_rings[-1][i], lip1[i], lip1[ni]))
                bm.faces.new((lip1[ni], lip1[i], lip2[i], lip2[ni]))
                bm.faces.new((lip2[ni], lip2[i], cap_c))

    _stitch_leg(bm_leg_l_top, leg_rings_l, leg_folds_l, flip=False)
    _stitch_leg(bm_leg_r_top, leg_rings_r, leg_folds_r, flip=True)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # Smooth pinched crotch bifurcation triangle facet locally (4-pass Laplacian)
    bm.verts.ensure_lookup_table()
    crotch_region = [v for v in bm.verts if v not in hidden_cap_verts and abs(v.co.x) < 0.078 and 0.775 < v.co.z < 0.880]
    for _ in range(4):
        new_pos = {}
        for v in crotch_region:
            nbs = [e.other_vert(v).co for e in v.link_edges]
            if nbs:
                avg = sum(nbs, Vector((0.0, 0.0, 0.0))) / len(nbs)
                new_pos[v] = v.co.lerp(avg, 0.42)
        for v, np_v in new_pos.items():
            v.co = np_v

    # Guarantee zero base_body skin poke-through on every EXTERIOR vertex (skip hidden interior hem caps!)
    pushed = 0
    for v in bm.verts:
        if v in hidden_cap_verts or v.co.z >= 1.0665 or (v.co.z < 0.200 and v.is_boundary):
            continue
        loc, nrm, _idx, _dist = full_bvh.find_nearest(v.co)
        if loc is None or nrm is None:
            continue
        signed = (v.co - loc).dot(nrm)
        if signed < -0.010:
            continue
        min_clr = 0.0034 if v.co.z < 0.220 else (0.0042 if v.co.z > 1.000 else 0.0048)
        if signed < min_clr:
            v.co = loc + nrm.normalized() * min_clr
            pushed += 1
    print(f"[pants] MainShell BVH clearance guard nudged {pushed} exterior verts (skipped {len(hidden_cap_verts)} hidden cap verts)")

    # Assign straight tailored cylindrical garment UVs (0.18 m tile -> 3.75 mm ripstop grain!)
    for f in bm.faces:
        fc = f.calc_center_median()
        if fc.z >= z_split - 0.008:
            # Pelvis panel centered at (0, 0)
            angles = [math.atan2(lp.vert.co.y, lp.vert.co.x) for lp in f.loops]
            # Unwrap branch cut across back center (+pi/2) or front safely per face
            a_ref = angles[0]
            for lp, a in zip(f.loops, angles):
                da = _wrap_angle(a - a_ref)
                au = a_ref + da
                u = (au * 0.165) / WORLD_TILE_M
                v_uv = (lp.vert.co.z - 0.20) / WORLD_TILE_M
                lp[uv_layer].uv = (u, v_uv)
        else:
            side_sign = 1.0 if fc.x >= 0.0 else -1.0
            cx = 0.148 * side_sign
            cy = 0.025
            angles = [math.atan2(lp.vert.co.y - cy, (lp.vert.co.x - cx) * side_sign) for lp in f.loops]
            a_ref = angles[0]
            for lp, a in zip(f.loops, angles):
                da = _wrap_angle(a - a_ref)
                au = a_ref + da
                # Average leg circumference ~0.46 m -> radius ~0.073 m
                u = (au * 0.076) / WORLD_TILE_M
                v_uv = (lp.vert.co.z - 0.20) / WORLD_TILE_M
                lp[uv_layer].uv = (u, v_uv)

    mesh = bpy.data.meshes.new("Pants_MainShell")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Pants_MainShell", mesh)
    col.objects.link(obj)
    cu.apply_smooth_by_angle(obj, angle_deg=48.0, weighted_normal=True)

    # Export exact geometry metadata dict for downstream parts (06/08/09)
    meta_info = {
        "crotch_base_body_min_z_m": round(crotch_z, 4),
        "crotch_pants_underside_z_m": round(crotch_floor_z, 4),
        "leg_zs": leg_zs,
        "cx_list": cx_list,
        "cy_list": cy_list,
    }
    return obj, meta_info


# ---------------------------------------------------------------------------
# Surface-Conforming Garment Detail Builders (100% Manifold, Clean UVs)
# ---------------------------------------------------------------------------

def _build_world_bvh(obj: bpy.types.Object) -> BVHTree:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.transform(obj.matrix_world)
    bm.normal_update()
    tree = BVHTree.FromBMesh(bm)
    bm.free()
    return tree


def _snap_to_bvh(bvh: BVHTree, pt: Vector, offset_m: float) -> tuple[Vector, Vector]:
    loc, nrm, _idx, _dist = bvh.find_nearest(pt)
    if loc is None or nrm is None:
        return pt, Vector((0.0, -1.0, 0.0))
    n = nrm.normalized()
    return loc + n * offset_m, n


def _assign_world_box_uv(bm: bmesh.types.BMesh, tile_m: float = WORLD_TILE_M) -> None:
    uv_layer = bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for lp in f.loops:
            c = lp.vert.co
            if az >= ax and az >= ay:
                lp[uv_layer].uv = (c.x / tile_m, c.y / tile_m)
            elif ax >= ay:
                lp[uv_layer].uv = (c.y / tile_m, c.z / tile_m)
            else:
                lp[uv_layer].uv = (c.x / tile_m, c.z / tile_m)


def _create_surface_panel_solid(
    name: str,
    outer_pts_grid: list[list[Vector]],
    nrms_grid: list[list[Vector]],
    thickness_grid: list[list[float]],
    embed_m: float = 0.0012,
    col: bpy.types.Collection | None = None,
    mat: bpy.types.Material | None = None,
    tile_m: float = WORLD_TILE_M,
) -> bpy.types.Object:
    """Create a watertight closed curved quad panel from an (nr x nc) grid over a BVH surface."""
    nr = len(outer_pts_grid)
    nc = len(outer_pts_grid[0])
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    wear_layer = bm.verts.layers.float_color.new("pants_wear")
    top_v = []
    bot_v = []
    for r in range(nr):
        tr, br = [], []
        for c in range(nc):
            p = outer_pts_grid[r][c]
            n = nrms_grid[r][c].normalized()
            th = thickness_grid[r][c]
            top_v_item = bm.verts.new(p + n * th)
            bot_v_item = bm.verts.new(p - n * embed_m)
            tr.append(top_v_item)
            br.append(bot_v_item)
        top_v.append(tr)
        bot_v.append(br)

    for r in range(nr - 1):
        for c in range(nc - 1):
            bm.faces.new((top_v[r][c], top_v[r][c + 1], top_v[r + 1][c + 1], top_v[r + 1][c]))
            bm.faces.new((bot_v[r][c + 1], bot_v[r][c], bot_v[r + 1][c], bot_v[r + 1][c + 1]))

    # Side walls (watertight!)
    for c in range(nc - 1):
        bm.faces.new((top_v[0][c + 1], top_v[0][c], bot_v[0][c], bot_v[0][c + 1]))
        bm.faces.new((top_v[-1][c], top_v[-1][c + 1], bot_v[-1][c + 1], bot_v[-1][c]))
    for r in range(nr - 1):
        bm.faces.new((top_v[r][0], top_v[r + 1][0], bot_v[r + 1][0], bot_v[r][0]))
        bm.faces.new((top_v[r + 1][-1], top_v[r][-1], bot_v[r][-1], bot_v[r + 1][-1]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # Parameterize panel UVs cleanly from arc grid coords (straight ripstop grain on every pocket!)
    u_len = [0.0]
    mid_r = nr // 2
    for c in range(nc - 1):
        u_len.append(u_len[-1] + (outer_pts_grid[mid_r][c + 1] - outer_pts_grid[mid_r][c]).length)
    v_len = [0.0]
    mid_c = nc // 2
    for r in range(nr - 1):
        v_len.append(v_len[-1] + (outer_pts_grid[r + 1][mid_c] - outer_pts_grid[r][mid_c]).length)
    pos_to_uv = {}
    for r in range(nr):
        vr = r / max(1, nr - 1)
        for c in range(nc):
            uc = abs((c / max(1, nc - 1)) * 2.0 - 1.0)
            p = outer_pts_grid[r][c]
            # Authentic weathered SWAT pocket wear: mottled gritty dust along lower panels, corners & rim edges
            m_p = 0.5 + 0.5 * math.sin(p.x * 37.0 + p.z * 29.0 + p.y * 23.0)
            m_p2 = 0.5 + 0.5 * math.cos(p.z * 51.0 - p.x * 43.0)
            rim_dust = (0.48 * _smoothstep(0.55, 0.0, vr) if p.z < 0.52 else 0.34 * _smoothstep(0.45, 0.0, vr))
            edge_dust = 0.30 * _smoothstep(0.58, 1.0, uc)
            dust = _clamp((rim_dust + edge_dust + 0.14 * m_p) * (0.65 + 0.55 * m_p2), 0.0, 0.88)
            ao = _clamp(0.99 - 0.18 * _smoothstep(0.70, 1.0, uc) - 0.14 * _smoothstep(0.24, 0.0, vr), 0.72, 1.03)
            ridge = _clamp(0.32 * _smoothstep(0.65, 1.0, uc) * m_p + 0.22 * _smoothstep(0.18, 0.0, vr) * m_p2, 0.0, 0.75)
            uv_val = (u_len[c] / tile_m, v_len[r] / tile_m)
            pos_to_uv[top_v[r][c]] = uv_val
            pos_to_uv[bot_v[r][c]] = uv_val
            top_v[r][c][wear_layer] = (dust, ao, ridge, 1.0)
            bot_v[r][c][wear_layer] = (dust * 0.65, max(0.62, ao - 0.18), 0.0, 1.0)
    for f in bm.faces:
        for lp in f.loops:
            lp[uv_layer].uv = pos_to_uv[lp.vert]

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    (col or bpy.context.scene.collection).objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    cu.apply_smooth_by_angle(obj, angle_deg=42.0, weighted_normal=True)
    return obj


def _create_bvh_stitch_line(
    name: str,
    pts_bvh: list[Vector],
    bvh: BVHTree,
    offset_m: float = 0.0020,
    stitch_len: float = 0.0052,
    gap_len: float = 0.0032,
    thread_r: float = 0.00075,
    col: bpy.types.Collection | None = None,
    mat: bpy.types.Material | None = None,
) -> bpy.types.Object:
    """Create a merged dashed raised topstitch mesh snapped accurately to BVH normals."""
    cum = [0.0]
    for p0, p1 in zip(pts_bvh[:-1], pts_bvh[1:]):
        cum.append(cum[-1] + (p1 - p0).length)
    total = cum[-1]

    def sample(s: float) -> Vector:
        for i in range(len(cum) - 1):
            if cum[i] <= s <= cum[i + 1]:
                span = max(1e-8, cum[i + 1] - cum[i])
                return pts_bvh[i].lerp(pts_bvh[i + 1], (s - cum[i]) / span)
        return pts_bvh[-1]

    bm = bmesh.new()
    step = stitch_len + gap_len
    s = 0.0
    while s + stitch_len <= total:
        q0, n0 = _snap_to_bvh(bvh, sample(s), offset_m)
        q1, n1 = _snap_to_bvh(bvh, sample(s + stitch_len), offset_m)
        d = q1 - q0
        if d.length > 1e-4:
            mid = (q0 + q1) * 0.5
            quat = d.normalized().to_track_quat("Z", "X")
            m = Matrix.Translation(mid) @ quat.to_matrix().to_4x4()
            bmesh.ops.create_cone(
                bm, cap_ends=True, cap_tris=False, segments=6,
                radius1=thread_r, radius2=thread_r, depth=d.length, matrix=m,
            )
        s += step
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _assign_world_box_uv(bm, tile_m=0.04)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    (col or bpy.context.scene.collection).objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    cu.apply_smooth_by_angle(obj, angle_deg=60.0, weighted_normal=False)
    return obj


def _create_surface_seam_welt(
    name: str,
    pts_raw: list[Vector],
    bvh: BVHTree,
    width: float = 0.0055,
    thickness: float = 0.0014,
    offset_m: float = 0.0001,
    col: bpy.types.Collection | None = None,
    mat: bpy.types.Material | None = None,
) -> bpy.types.Object:
    pts, nrms = [], []
    for p in pts_raw:
        sp, sn = _snap_to_bvh(bvh, p, offset_m + thickness * 0.35)
        pts.append(sp)
        nrms.append(sn)
    obj = cu.create_strap_along_points(name, pts, nrms, width=width, thickness=thickness, col=col)
    if mat is not None:
        obj.data.materials.append(mat)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    _assign_world_box_uv(bm, tile_m=WORLD_TILE_M)
    bm.to_mesh(obj.data)
    bm.free()
    cu.apply_smooth_by_angle(obj, angle_deg=45.0, weighted_normal=True)
    return obj


def _build_bellowed_pocket(
    name: str,
    pants_bvh: BVHTree,
    leg_center_fn,
    is_left: bool,
    phi_center: float,
    phi_half_span: float,
    z_bot: float,
    z_top: float,
    depth_m: float,
    flap_h: float,
    has_center_pleat: bool,
    col: bpy.types.Collection,
    mat_body: bpy.types.Material,
    mat_flap: bpy.types.Material,
    mat_stitch: bpy.types.Material,
    mat_hw: bpy.types.Material,
    z_tilt: float = 0.0,
) -> list[bpy.types.Object]:
    """Build a crisp 3D bellowed expandable cargo/utility pocket conforming to pants_bvh."""
    created: list[bpy.types.Object] = []
    sign_x = 1.0 if is_left else -1.0
    nc, nr = 15, 11

    pts_g, nrm_g, th_g = [], [], []
    for r in range(nr):
        vr = r / (nr - 1)  # 0 bottom -> 1 top
        row_p, row_n, row_t = [], [], []
        for c in range(nc):
            uc = (c / (nc - 1)) * 2.0 - 1.0  # -1..+1 across width
            phi = phi_center + uc * phi_half_span
            z = (z_bot + vr * (z_top - z_bot)) + uc * z_tilt
            cx, cy = leg_center_fn(z)
            d_dir = Vector((math.cos(phi) * sign_x, math.sin(phi), 0.0))
            orig = Vector((cx * sign_x, cy, z))
            # Cast inward from outside to hit pants outer shell accurately
            hit_loc, hit_nrm, _, _ = pants_bvh.ray_cast(orig + d_dir * 0.25, -d_dir, 0.28)
            if hit_loc is None:
                hit_loc, hit_nrm = _snap_to_bvh(pants_bvh, orig + d_dir * 0.09, 0.0)
            p = hit_loc
            n = hit_nrm.normalized()

            # Crisp squared tactical accordion bellows (steep flat gusset walls, NOT rounded balloon pod!)
            edge_u = 1.0 - abs(uc)
            side_prof = _smoothstep(0.0, 0.085, edge_u)
            bot_prof = _smoothstep(0.0, 0.10, vr)
            # Squared flat front face with subtle folded gusset lip & gentle top closure taper
            top_taper = 1.0 - 0.12 * _smoothstep(0.78, 1.0, vr)
            bulge = 1.0 + 0.04 * _bell(vr, 0.35, 0.38)
            # Crisp vertical accordion gusset ridge tucked right along left/right side walls
            gusset_wall = 0.14 * _gauss(abs(uc), 0.90, 0.045) * bot_prof
            # Twin crisp box-pleat creases (or center box pleat on cargo/utility pockets matching refs/left_profile.jpg!)
            pleat = 0.0
            if has_center_pleat:
                pleat = (
                    -0.30 * _gauss(uc, 0.0, 0.075)
                    + 0.10 * _gauss(abs(uc), 0.17, 0.06)
                ) * _smoothstep(0.0, 0.14, vr) * _smoothstep(1.0, 0.85, vr)
            else:
                pleat = -0.14 * _gauss(abs(uc), 0.62, 0.06) * _smoothstep(0.05, 0.18, vr) * _smoothstep(0.95, 0.82, vr)
            th = depth_m * (side_prof * (0.48 + 0.52 * bot_prof) * top_taper * bulge + gusset_wall + pleat)
            th = max(0.0018 * (side_prof * 0.5 + 0.5), th)
            row_p.append(p)
            row_n.append(n)
            row_t.append(th)
        pts_g.append(row_p)
        nrm_g.append(row_n)
        th_g.append(row_t)

    # Smooth pocket mounting baseline vertically along each column so stiff calf/thigh pockets
    # bridge cleanly over underlying trouser blouse folds (zero crushed soda-can dent!)
    for c in range(nc):
        p_bot = pts_g[0][c]
        p_top = pts_g[-1][c]
        n_avg = (nrm_g[0][c] + nrm_g[-1][c]).normalized()
        for r in range(1, nr - 1):
            vr = r / (nr - 1)
            lin = p_bot.lerp(p_top, vr)
            # Keep whichever is outermost between linear bridge and pants surface (zero gap, zero dent!)
            if (pts_g[r][c] - lin).dot(n_avg) < 0.0:
                pts_g[r][c] = lin
                nrm_g[r][c] = n_avg

    body = _create_surface_panel_solid(f"{name}_Body", pts_g, nrm_g, th_g, embed_m=0.0020, col=col, mat=mat_body)
    created.append(body)

    # Crisp flat-fronted overhanging beveled top flap (bridges cleanly across center box-pleat!)
    fnc, fnr = 15, 6
    fp_g, fn_g, ft_g = [], [], []
    flap_top_z = z_top + 0.006
    flap_bot_z = z_top - flap_h
    # Precompute smooth envelope depth across top of pocket body (ignoring center pleat valley!)
    top_env_th = [0.0] * fnc
    for c in range(fnc):
        uc = (c / (fnc - 1)) * 2.0 - 1.0
        # Map cleanly onto pocket depth ignoring pleat dip
        edge_u_b = 1.0 - abs(uc)
        top_env_th[c] = depth_m * (_smoothstep(0.0, 0.085, edge_u_b) * 0.90 + 0.10)

    for r in range(fnr):
        vr = r / (fnr - 1)  # 0 bottom lip -> 1 top sewn hinge
        row_p, row_n, row_t = [], [], []
        for c in range(fnc):
            uc = (c / (fnc - 1)) * 2.0 - 1.0
            corner_cut = 0.007 * _smoothstep(0.74, 1.0, abs(uc)) * (1.0 - vr)
            phi = phi_center + uc * (phi_half_span * 1.035)
            z = (flap_bot_z + vr * (flap_top_z - flap_bot_z)) + corner_cut + uc * z_tilt
            cx, cy = leg_center_fn(z)
            d_dir = Vector((math.cos(phi) * sign_x, math.sin(phi), 0.0))
            orig = Vector((cx * sign_x, cy, z))
            hl_p, hn_p, _, _ = pants_bvh.ray_cast(orig + d_dir * 0.25, -d_dir, 0.28)
            if hl_p is None:
                hl_p, hn_p = _snap_to_bvh(pants_bvh, orig + d_dir * 0.10, 0.0)
            p, n = hl_p, hn_p.normalized()
            # Smooth flap drape: stays proud over pocket mouth (vr=0..0.72), curves flush into pants seam at hinge (vr=1.0)!
            hinge_seal = 1.0 - _smoothstep(0.70, 1.0, vr)
            lift_over_body = (top_env_th[c] * 0.96 + 0.0014) * hinge_seal + 0.0008
            # Smooth rounded flap lip edge & tiny Velcro bulge
            edge_u = _smoothstep(0.0, 0.08, 1.0 - abs(uc))
            edge_v = _smoothstep(0.0, 0.18, vr) * _smoothstep(0.0, 0.16, 1.0 - vr)
            snap_bump = 0.0008 * _gauss(uc, 0.0, 0.10) * _gauss(vr, 0.28, 0.16)
            row_p.append(p + n * lift_over_body)
            row_n.append(n)
            row_t.append(0.0020 + 0.0012 * (0.45 + 0.55 * edge_u) * (0.55 + 0.45 * edge_v) + snap_bump)
        fp_g.append(row_p)
        fn_g.append(row_n)
        ft_g.append(row_t)

    flap = _create_surface_panel_solid(f"{name}_Flap", fp_g, fn_g, ft_g, embed_m=0.0042, col=col, mat=mat_flap)
    created.append(flap)

    # Raised dashed double-stitch perimeter along flap hem!
    flap_bvh = _build_world_bvh(flap)
    stitch_pts = []
    # Bottom edge left->right (inset slightly from flap perimeter)
    for c in range(1, fnc - 1):
        stitch_pts.append(fp_g[1][c] + fn_g[1][c] * ft_g[1][c])
    # Right edge up
    for r in range(2, fnr - 1):
        stitch_pts.append(fp_g[r][-2] + fn_g[r][-2] * ft_g[r][-2])
    # Top hinge right->left
    for c in range(fnc - 2, 0, -1):
        stitch_pts.append(fp_g[-2][c] + fn_g[-2][c] * ft_g[-2][c])
    # Left edge down
    for r in range(fnr - 2, 0, -1):
        stitch_pts.append(fp_g[r][1] + fn_g[r][1] * ft_g[r][1])
    created.append(_create_bvh_stitch_line(f"{name}_FlapStitch", stitch_pts, flap_bvh, offset_m=0.0004, col=col, mat=mat_stitch))

    # Pocket vertical body bar-tack/edge stitches
    body_bvh2 = _build_world_bvh(body)
    edge_l = [pts_g[r][1] + nrm_g[r][1] * th_g[r][1] for r in range(nr)]
    edge_r = [pts_g[r][-2] + nrm_g[r][-2] * th_g[r][-2] for r in range(nr)]
    created.append(_create_bvh_stitch_line(f"{name}_BodyStitchL", edge_l, body_bvh2, offset_m=0.0004, col=col, mat=mat_stitch))
    created.append(_create_bvh_stitch_line(f"{name}_BodyStitchR", edge_r, body_bvh2, offset_m=0.0004, col=col, mat=mat_stitch))
    return created


def _build_waistband_and_loops(
    pants_bvh: BVHTree,
    col: bpy.types.Collection,
    mat_reinf: bpy.types.Material,
    mat_stitch: bpy.types.Material,
    mat_hw: bpy.types.Material,
) -> list[bpy.types.Object]:
    created: list[bpy.types.Object] = []
    n_ang = 64
    z_bot, z_top = 1.005, 1.064
    zs = [z_bot, 1.020, 1.036, 1.052, z_top]

    # Build closed waistband band tightly wrapping Pants_MainShell (+1.5 mm thick -> total +6.5 mm over base_body!)
    pts_g, nrm_g, th_g = [], [], []
    # Find waist center Y
    cy = 0.002
    for z in zs:
        rp, rn, rt = [], [], []
        for k in range(n_ang + 1):
            ang = -math.pi * 0.5 + (2.0 * math.pi * k) / n_ang
            d = Vector((math.cos(ang), math.sin(ang), 0.0))
            orig = Vector((0.0, cy, z))
            hl, hn, _, _ = pants_bvh.ray_cast(orig + d * 0.35, -d, 0.35)
            if hl is None:
                hl, hn = _snap_to_bvh(pants_bvh, orig + d * 0.17, 0.0)
            rp.append(hl)
            rn.append(hn.normalized())
            rt.append(0.0020 if z in (z_bot, z_top) else 0.0022)
        pts_g.append(rp)
        nrm_g.append(rn)
        th_g.append(rt)

    # Weld ring into closed tubular band (no seam gap!)
    bm = bmesh.new()
    nr, nc = len(zs), n_ang
    top_v, bot_v = [], []
    for r in range(nr):
        tr, br = [], []
        for c in range(nc):
            p, n, th = pts_g[r][c], nrm_g[r][c], th_g[r][c]
            outer_pt = p + n * max(th, 0.0021)
            # Deterministic z-fight guard against Pants_MainShell facets
            sl, sn, _, _ = pants_bvh.find_nearest(outer_pt)
            if sl is not None and (outer_pt - sl).dot(sn) < 0.0019:
                outer_pt = sl + sn.normalized() * 0.0021
            tr.append(bm.verts.new(outer_pt))
            br.append(bm.verts.new(p - n * 0.0014))
        top_v.append(tr)
        bot_v.append(br)
    for r in range(nr - 1):
        for c in range(nc):
            nc_i = (c + 1) % nc
            bm.faces.new((top_v[r][c], top_v[r][nc_i], top_v[r + 1][nc_i], top_v[r + 1][c]))
            bm.faces.new((bot_v[r][nc_i], bot_v[r][c], bot_v[r + 1][c], bot_v[r + 1][nc_i]))
    for c in range(nc):
        nc_i = (c + 1) % nc
        bm.faces.new((top_v[0][nc_i], top_v[0][c], bot_v[0][c], bot_v[0][nc_i]))
        bm.faces.new((top_v[-1][c], top_v[-1][nc_i], bot_v[-1][nc_i], bot_v[-1][c]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _assign_world_box_uv(bm, tile_m=WORLD_TILE_M)
    mesh = bpy.data.meshes.new("Pants_Waistband")
    bm.to_mesh(mesh)
    bm.free()
    wb = bpy.data.objects.new("Pants_Waistband", mesh)
    col.objects.link(wb)
    wb.data.materials.append(mat_reinf)
    cu.apply_smooth_by_angle(wb, angle_deg=42.0, weighted_normal=True)
    created.append(wb)

    wb_bvh = _build_world_bvh(wb)
    # Double topstitching rails along waistband top & bottom
    for tag, z_s in (("Bot", z_bot + 0.004), ("Top", z_top - 0.004)):
        ring_s = []
        for k in range(n_ang + 1):
            ang = -math.pi * 0.5 + (2.0 * math.pi * k) / n_ang
            d = Vector((math.cos(ang), math.sin(ang), 0.0))
            hl, hn, _, _ = wb_bvh.ray_cast(Vector((0.0, cy, z_s)) + d * 0.35, -d, 0.35)
            if hl is not None:
                ring_s.append(hl)
        created.append(_create_bvh_stitch_line(f"Pants_WaistStitch_{tag}", ring_s, wb_bvh, offset_m=0.0005, col=col, mat=mat_stitch))

    # 7 modeled 3D belt loops (0°=-Y front; clear center-front for Cobra buckle!)
    loop_degs = [-32.0, 32.0, -92.0, 92.0, -140.0, 140.0, 180.0]
    for idx, deg in enumerate(loop_degs):
        # Convert deg (0 = -Y front, +90 = +X left, 180 = +Y back, -90 = -X right)
        ang = math.radians(deg - 90.0)
        d = Vector((math.cos(ang), math.sin(ang), 0.0))
        l_pts, l_nrms = [], []
        for j in range(9):
            t = j / 8.0
            z = 1.006 + t * 0.058
            hl, hn, _, _ = wb_bvh.ray_cast(Vector((0.0, cy, z)) + d * 0.35, -d, 0.35)
            if hl is None:
                hl, hn = _snap_to_bvh(wb_bvh, Vector((0.0, cy, z)) + d * 0.17, 0.0)
            # Subtle arched belt tunnel lift in center (<= 1.8 mm proud so duty belt clears smoothly!)
            lift = 0.0012 * math.sin(math.pi * t)
            l_pts.append(hl + hn.normalized() * (0.0011 + lift))
            l_nrms.append(hn.normalized())
        lp = cu.create_strap_along_points(f"Pants_BeltLoop_{idx}", l_pts, l_nrms, width=0.0125, thickness=0.0022, col=col)
        lp.data.materials.append(mat_reinf)
        bm_l = bmesh.new()
        bm_l.from_mesh(lp.data)
        _assign_world_box_uv(bm_l, tile_m=WORLD_TILE_M)
        bm_l.to_mesh(lp.data)
        bm_l.free()
        cu.apply_smooth_by_angle(lp, angle_deg=42.0, weighted_normal=True)
        created.append(lp)

    # Recessed blackened waist snap button slightly right-of-center (covered by Cobra buckle in Wave 3)
    hl_sn, hn_sn, _, _ = wb_bvh.ray_cast(Vector((-0.008, -0.35, 1.032)), Vector((0.0, 1.0, 0.0)), 0.35)
    if hl_sn is not None:
        bm_s = bmesh.new()
        quat = hn_sn.normalized().to_track_quat("Z", "X")
        mat_s = Matrix.Translation(hl_sn + hn_sn.normalized() * 0.0005) @ quat.to_matrix().to_4x4()
        bmesh.ops.create_cone(bm_s, cap_ends=True, cap_tris=True, segments=16, radius1=0.0075, radius2=0.0068, depth=0.0020, matrix=mat_s)
        bmesh.ops.recalc_face_normals(bm_s, faces=bm_s.faces)
        _assign_world_box_uv(bm_s, tile_m=0.04)
        ms = bpy.data.meshes.new("Pants_Waist_Snap")
        bm_s.to_mesh(ms)
        bm_s.free()
        snap = bpy.data.objects.new("Pants_Waist_Snap", ms)
        col.objects.link(snap)
        snap.data.materials.append(mat_hw)
        cu.apply_smooth_by_angle(snap, angle_deg=40.0, weighted_normal=True)
        created.append(snap)

    return created


def _init_wear_attr(obj: bpy.types.Object, dust: float = 0.08, ao: float = 0.90) -> None:
    bm_w = bmesh.new()
    bm_w.from_mesh(obj.data)
    wl = bm_w.verts.layers.float_color.get("pants_wear") or bm_w.verts.layers.float_color.new("pants_wear")
    for v in bm_w.verts:
        v[wl] = (dust, ao, 0.0, 1.0)
    bm_w.to_mesh(obj.data)
    bm_w.free()


def _build_front_fly_and_slash_pockets(
    pants_bvh: BVHTree,
    col: bpy.types.Collection,
    mat_ripstop: bpy.types.Material,
    mat_reinf: bpy.types.Material,
    mat_stitch: bpy.types.Material,
    mat_cavity: bpy.types.Material,
) -> list[bpy.types.Object]:
    created: list[bpy.types.Object] = []

    # 1. Flush matching-ripstop front fly placket with classic rounded J-curve seam & bar-tack!
    nr, nc = 14, 7
    pts_g, nrm_g, th_g = [], [], []
    for r in range(nr):
        vr = r / (nr - 1)  # 0 bottom crotch seam -> 1 waistband bottom
        z = 0.858 + vr * (1.006 - 0.858)
        # Smooth sweeping J-curve hooking inward to X=0 at bottom
        j_hook = _smoothstep(0.0, 0.30, vr) ** 0.72
        w_right = -0.028 * j_hook - 0.002
        w_left = 0.006
        row_p, row_n, row_t = [], [], []
        for c in range(nc):
            uc = c / (nc - 1)
            x = w_right * (1.0 - uc) + w_left * uc
            hl, hn, _, _ = pants_bvh.ray_cast(Vector((x, -0.35, z)), Vector((0.0, 1.0, 0.0)), 0.35)
            if hl is None:
                hl, hn = _snap_to_bvh(pants_bvh, Vector((x, -0.10, z)), 0.0)
            # Subtle flush fabric overlap (<= 1.2 mm!) tapering into seam at bottom & right edge
            edge_l = _smoothstep(0.0, 0.25, 1.0 - uc)
            edge_r = _smoothstep(0.0, 0.22, uc)
            edge_b = _smoothstep(0.0, 0.14, vr)
            th = 0.0005 + 0.0008 * edge_l * edge_r * edge_b
            row_p.append(hl)
            row_n.append(hn.normalized())
            row_t.append(th)
        pts_g.append(row_p)
        nrm_g.append(row_n)
        th_g.append(row_t)

    fly = _create_surface_panel_solid("Pants_Fly_Placket", pts_g, nrm_g, th_g, embed_m=0.0010, col=col, mat=mat_ripstop)
    created.append(fly)

    # Subtle center fly overlap shadow crease + sweeping double J-curve stitch + horizontal bar-tack
    j_pts = []
    for r in range(nr):
        vr = r / (nr - 1)
        z = 0.860 + vr * (1.004 - 0.860)
        j_hook = _smoothstep(0.0, 0.30, vr) ** 0.72
        x = -0.029 * j_hook - 0.001
        hl, _hn, _, _ = pants_bvh.ray_cast(Vector((x, -0.35, z)), Vector((0.0, 1.0, 0.0)), 0.35)
        if hl is not None:
            j_pts.append(hl)
    created.append(_create_bvh_stitch_line("Pants_Fly_JStitch", j_pts, pants_bvh, offset_m=0.0014, col=col, mat=mat_stitch))
    # Subtle bar-tack right at bottom of J-curve hook
    bt_pts = []
    for k in range(5):
        bx = -0.009 + (k / 4.0) * 0.012
        hl, _, _, _ = pants_bvh.ray_cast(Vector((bx, -0.35, 0.876)), Vector((0.0, 1.0, 0.0)), 0.35)
        if hl is not None:
            bt_pts.append(hl)
    if len(bt_pts) >= 2:
        created.append(_create_surface_seam_welt(
            "Pants_Fly_BarTack", bt_pts, pants_bvh,
            width=0.0024, thickness=0.0010, offset_m=0.0005, col=col, mat=mat_stitch,
        ))
    # Subtle vertical recessed shadow line along fly opening (+X edge)
    open_pts = []
    for k in range(10):
        z = 0.872 + (1.004 - 0.872) * (k / 9.0)
        hl, _, _, _ = pants_bvh.ray_cast(Vector((0.005, -0.35, z)), Vector((0.0, 1.0, 0.0)), 0.35)
        if hl is not None:
            open_pts.append(hl)
    if len(open_pts) >= 2:
        created.append(_create_surface_seam_welt(
            "Pants_Fly_OpenLine", open_pts, pants_bvh,
            width=0.0022, thickness=0.0006, offset_m=0.0001, col=col, mat=mat_cavity,
        ))

    # 2. Flush angled front slash hand pockets (<= 1.3 mm lip, zero rigid diagonal sticks!)
    for tag, sx in (("L", 1.0), ("R", -1.0)):
        welt_pts, cav_pts = [], []
        for k in range(15):
            t = k / 14.0
            ang_d = sx * (78.0 - 40.0 * t)
            ang = math.radians(ang_d - 90.0)
            z = 1.002 - 0.104 * (t ** 0.90)
            d = Vector((math.cos(ang), math.sin(ang), 0.0))
            hl, hn, _, _ = pants_bvh.ray_cast(Vector((0.0, 0.0, z)) + d * 0.35, -d, 0.35)
            if hl is not None:
                welt_pts.append(hl)
                cav_pts.append(hl + Vector((0.0, 0.0, 0.0026)))
        w_obj = _create_surface_seam_welt(
            f"Pants_SlashPocket_{tag}_Welt", welt_pts, pants_bvh,
            width=0.0072, thickness=0.0012, offset_m=0.00005, col=col, mat=mat_ripstop,
        )
        _init_wear_attr(w_obj, dust=0.14, ao=0.88)
        created.append(w_obj)
        created.append(_create_surface_seam_welt(
            f"Pants_SlashPocket_{tag}_Shadow", cav_pts, pants_bvh,
            width=0.0026, thickness=0.0006, offset_m=-0.00015, col=col, mat=mat_cavity,
        ))
        created.append(_create_bvh_stitch_line(
            f"Pants_SlashPocket_{tag}_Stitch", welt_pts, pants_bvh, offset_m=0.0013, col=col, mat=mat_stitch,
        ))

    return created


def _build_rear_horseshoe_saddle_and_pockets(
    pants_bvh: BVHTree,
    col: bpy.types.Collection,
    mat_ripstop: bpy.types.Material,
    mat_reinf: bpy.types.Material,
    mat_stitch: bpy.types.Material,
    mat_cavity: bpy.types.Material,
) -> list[bpy.types.Object]:
    """Build signature Crye G3 curved double-layer horseshoe saddle & 2 flush rear welt flap pockets (back.jpg!)."""
    created: list[bpy.types.Object] = []

    # 1. Flush double-layer reinforced horseshoe seat saddle (19x33 dense grid -> zero chord-sag sliver!)
    nr, nc = 19, 33
    pts_g, nrm_g, th_g = [], [], []
    for r in range(nr):
        vr = r / (nr - 1)
        row_p, row_n, row_t = [], [], []
        for c in range(nc):
            uc = (c / (nc - 1)) * 2.0 - 1.0
            arch_x = uc * (0.126 + 0.012 * math.sin(math.pi * vr))
            z_top = 0.780 + 0.122 * math.sqrt(max(0.0, 1.0 - (abs(uc) * 0.94) ** 2.3))
            z_bot = 0.758 + 0.048 * math.exp(-((uc / 0.42) ** 2))
            z = z_bot * (1.0 - vr) + z_top * vr
            hl, hn, _, _ = pants_bvh.ray_cast(Vector((arch_x, 0.35, z)), Vector((0.0, -1.0, 0.0)), 0.38)
            if hl is None:
                hl, hn = _snap_to_bvh(pants_bvh, Vector((arch_x, 0.11, z)), 0.0)
            edge_u = _smoothstep(0.0, 0.12, 1.0 - abs(uc))
            edge_top = _smoothstep(0.0, 0.12, 1.0 - vr)
            edge_bot = _smoothstep(0.0, 0.12, vr)
            th = 0.00145 + 0.00035 * edge_u * edge_top * edge_bot
            # Deterministic z-fight guard against curved gluteal facets on Pants_MainShell
            cand = hl + hn.normalized() * th
            sl, sn, _, _ = pants_bvh.find_nearest(cand)
            if sl is not None and (cand - sl).dot(sn) < 0.00135:
                th += 0.00145 - (cand - sl).dot(sn)
            row_p.append(hl)
            row_n.append(hn.normalized())
            row_t.append(th)
        pts_g.append(row_p)
        nrm_g.append(row_n)
        th_g.append(row_t)

    saddle = _create_surface_panel_solid(
        "Pants_Rear_HorseshoeSaddle", pts_g, nrm_g, th_g, embed_m=0.0014, col=col, mat=mat_reinf,
    )
    created.append(saddle)
    sad_bvh = _build_world_bvh(saddle)

    def _direct_stitch(sname: str, g_indices: list[tuple[int, int]], extra: float = 0.00050) -> bpy.types.Object:
        s_pts = [pts_g[rr][cc] + nrm_g[rr][cc] * (th_g[rr][cc] + extra) for (rr, cc) in g_indices]
        bm_st = bmesh.new()
        uv_l = bm_st.loops.layers.uv.new("UVMap")
        cum = [0.0]
        for a, b in zip(s_pts[:-1], s_pts[1:]):
            cum.append(cum[-1] + (b - a).length)
        tot = cum[-1]
        def samp(sv: float) -> Vector:
            for ii in range(len(cum) - 1):
                if cum[ii] <= sv <= cum[ii + 1]:
                    sp = max(1e-8, cum[ii + 1] - cum[ii])
                    return s_pts[ii].lerp(s_pts[ii + 1], (sv - cum[ii]) / sp)
            return s_pts[-1]
        slen, glen, tr = 0.0052, 0.0030, 0.00072
        sv = 0.0
        while sv + slen <= tot:
            q0, q1 = samp(sv), samp(sv + slen)
            dv = q1 - q0
            if dv.length > 1e-4:
                mid = (q0 + q1) * 0.5
                qt = dv.normalized().to_track_quat("Z", "X")
                bmesh.ops.create_cone(
                    bm_st, cap_ends=True, cap_tris=False, segments=6,
                    radius1=tr, radius2=tr, depth=dv.length,
                    matrix=Matrix.Translation(mid) @ qt.to_matrix().to_4x4(),
                )
            sv += slen + glen
        bmesh.ops.recalc_face_normals(bm_st, faces=bm_st.faces)
        for ff in bm_st.faces:
            for lp in ff.loops:
                lp[uv_l].uv = (lp.vert.co.x / 0.04, lp.vert.co.z / 0.04)
        ms = bpy.data.meshes.new(sname)
        bm_st.to_mesh(ms)
        bm_st.free()
        ob = bpy.data.objects.new(sname, ms)
        col.objects.link(ob)
        ob.data.materials.append(mat_stitch)
        cu.apply_smooth_by_angle(ob, angle_deg=60.0, weighted_normal=False)
        return ob

    idx_outer = [(r, 1) for r in range(1, nr - 1)] + [(nr - 2, c) for c in range(2, nc - 1)] + [(r, nc - 2) for r in range(nr - 3, 0, -1)]
    idx_inner = [(r, 2) for r in range(2, nr - 2)] + [(nr - 3, c) for c in range(3, nc - 2)] + [(r, nc - 3) for r in range(nr - 4, 1, -1)]
    created.append(_direct_stitch("Pants_RearSaddle_StitchOuter", idx_outer, extra=0.00050))
    created.append(_direct_stitch("Pants_RearSaddle_StitchInner", idx_inner, extra=0.00050))

    # Vertical center-back rise seam welt + topstitch (clean manifold construction, zero post-hoc bm_rs collapse!)
    rise_pts = []
    for k in range(20):
        z = 0.806 + (1.005 - 0.806) * (k / 19.0)
        hl, hn, _, _ = pants_bvh.ray_cast(Vector((0.0, 0.35, z)), Vector((0.0, -1.0, 0.0)), 0.35)
        if hl is not None:
            sad_extra = 0.00145 * _smoothstep(0.916, 0.892, z)
            rise_pts.append(hl + hn.normalized() * sad_extra)
    rise_nrms = []
    for p in rise_pts:
        _sl, sn, _, _ = pants_bvh.find_nearest(p)
        rise_nrms.append(sn.normalized() if sn is not None else Vector((0.0, 1.0, 0.0)))
    rise_obj = cu.create_strap_along_points("Pants_Rear_RiseSeam", rise_pts, rise_nrms, width=0.0056, thickness=0.0012, col=col)
    rise_obj.data.materials.append(mat_reinf)
    bm_ru = bmesh.new()
    bm_ru.from_mesh(rise_obj.data)
    _assign_world_box_uv(bm_ru, tile_m=WORLD_TILE_M)
    bm_ru.to_mesh(rise_obj.data)
    bm_ru.free()
    cu.apply_smooth_by_angle(rise_obj, angle_deg=45.0, weighted_normal=True)
    created.append(rise_obj)
    rise_seam_bvh = _build_world_bvh(rise_obj)
    created.append(_create_bvh_stitch_line("Pants_Rear_RiseStitch", rise_pts, rise_seam_bvh, offset_m=0.00055, col=col, mat=mat_stitch))

    # Subtle curved rear hip yoke seam cleanly ABOVE rear welt flap pockets
    yoke_pts = []
    for k in range(21):
        uc = (k / 20.0) * 2.0 - 1.0
        x = uc * 0.165
        z = 0.976 + 0.015 * (uc * uc)
        hl, _, _, _ = pants_bvh.ray_cast(Vector((x, 0.35, z)), Vector((0.0, -1.0, 0.0)), 0.35)
        if hl is not None:
            yoke_pts.append(hl)
    created.append(_create_surface_seam_welt(
        "Pants_Rear_YokeSeam", yoke_pts, pants_bvh,
        width=0.0046, thickness=0.0009, offset_m=0.00015, col=col, mat=mat_reinf,
    ))
    created.append(_create_bvh_stitch_line("Pants_Rear_YokeStitch", yoke_pts, pants_bvh, offset_m=0.0012, col=col, mat=mat_stitch))

    # 2. Two FLUSH Rear Welt Flap Pockets (matching steel-blue ripstop, zero dark floating bottom gap!)
    for tag, sx in (("L", 1.0), ("R", -1.0)):
        pnr, pnc = 6, 13
        fp_g, fn_g, ft_g = [], [], []
        for r in range(pnr):
            vr = r / (pnr - 1)
            row_p, row_n, row_t = [], [], []
            for c in range(pnc):
                uc = (c / (pnc - 1)) * 2.0 - 1.0
                x = sx * (0.088 + uc * 0.057)
                z_tilt = -0.007 * uc * sx
                corner = 0.006 * _smoothstep(0.72, 1.0, abs(uc)) * (1.0 - vr)
                z = (0.916 + vr * 0.046) + z_tilt + corner
                hl, hn, _, _ = pants_bvh.ray_cast(Vector((x, 0.35, z)), Vector((0.0, -1.0, 0.0)), 0.35)
                if hl is None:
                    hl, hn = _snap_to_bvh(pants_bvh, Vector((x, 0.125, z)), 0.0)
                curl = 0.0002 * (1.0 - vr)
                edge_u = _smoothstep(0.0, 0.12, 1.0 - abs(uc))
                edge_v = _smoothstep(0.0, 0.18, vr) * _smoothstep(0.0, 0.18, 1.0 - vr)
                row_p.append(hl + hn.normalized() * curl)
                row_n.append(hn.normalized())
                row_t.append(0.0014 + 0.0012 * (0.45 + 0.55 * edge_u) * (0.45 + 0.55 * edge_v))
            fp_g.append(row_p)
            fn_g.append(row_n)
            ft_g.append(row_t)

        rpkt = _create_surface_panel_solid(f"Pants_RearPocket_{tag}_Flap", fp_g, fn_g, ft_g, embed_m=0.0014, col=col, mat=mat_ripstop)
        created.append(rpkt)
        # Tight recessed pocket mouth line tucked directly beneath bottom flap hem (no floating gap!)
        lip_pts = [fp_g[0][c] - Vector((0.0, 0.0, 0.0008)) for c in range(1, pnc - 1)]
        created.append(_create_surface_seam_welt(
            f"Pants_RearPocket_{tag}_WeltShadow", lip_pts, pants_bvh,
            width=0.0028, thickness=0.0006, offset_m=-0.0001, col=col, mat=mat_cavity,
        ))
        rp_bvh = _build_world_bvh(rpkt)
        sp_pts = [fp_g[1][c] for c in range(1, pnc - 1)] + [fp_g[r][-2] for r in range(2, pnr - 1)] + [fp_g[-2][c] for c in range(pnc - 2, 0, -1)] + [fp_g[r][1] for r in range(pnr - 2, 0, -1)]
        created.append(_create_bvh_stitch_line(f"Pants_RearPocket_{tag}_Stitch", sp_pts, rp_bvh, offset_m=0.00045, col=col, mat=mat_stitch))

    return created


def _build_leg_outseams_inseams(
    pants_bvh: BVHTree,
    leg_center_fn,
    col: bpy.types.Collection,
    mat_reinf: bpy.types.Material,
    mat_stitch: bpy.types.Material,
) -> list[bpy.types.Object]:
    """Subtle flatlock double-stitched outer & inner trouser seams from waist/crotch to boot cuffs."""
    created: list[bpy.types.Object] = []
    for tag, sx in (("L", 1.0), ("R", -1.0)):
        # Outseam (runs straight down outer flank Z=0.206..1.005; <=0.8mm flat on right thigh!)
        out_pts = []
        for k in range(72):
            z = 0.206 + (1.004 - 0.206) * (k / 71.0)
            cx, cy = leg_center_fn(z) if z < 0.85 else (0.0, 0.0)
            d = Vector((sx, 0.0, 0.0))
            hl, _, _, _ = pants_bvh.ray_cast(Vector((cx * sx, cy, z)) + d * 0.35, -d, 0.35)
            if hl is not None:
                out_pts.append(hl)
        created.append(_create_surface_seam_welt(
            f"Pants_Outseam_{tag}", out_pts, pants_bvh,
            width=0.0040, thickness=0.00075, offset_m=0.00045, col=col, mat=mat_reinf,
        ))
        # Inseam (runs from crotch fork Z=0.790 down inner leg to Z=0.206!)
        in_pts = []
        for k in range(52):
            z = 0.206 + (0.785 - 0.206) * (k / 51.0)
            cx, cy = leg_center_fn(z)
            # Cast outward from midline X=0 toward leg inner face
            hl, _, _, _ = pants_bvh.ray_cast(Vector((0.0, cy, z)), Vector((sx, 0.0, 0.0)), cx + 0.04)
            if hl is not None:
                in_pts.append(hl)
        if len(in_pts) >= 2:
            created.append(_create_surface_seam_welt(
                f"Pants_Inseam_{tag}", in_pts, pants_bvh,
                width=0.0038, thickness=0.00075, offset_m=0.00045, col=col, mat=mat_reinf,
            ))
    return created


# ---------------------------------------------------------------------------
# Measurements Export for Downstream Parts (06 / 08 / 09) & Hard QA Audit
# ---------------------------------------------------------------------------

def _measure_contract_stats(
    pants_objs: list[bpy.types.Object],
    bb_full_bvh: BVHTree,
    leg_center_fn,
) -> tuple[dict, dict]:
    """Compute exact clearance stats against base_body and export knee/thigh/cuff radius tables."""
    # Combined BVH of Pants_MainShell + Pants_Waistband (for waist contract)
    main = bpy.data.objects["Pants_MainShell"]
    main_bvh = _build_world_bvh(main)

    def _hemi_main_bvh(sign_x: float) -> BVHTree:
        bm_hm = bmesh.new()
        bm_hm.from_mesh(main.data)
        bm_hm.transform(main.matrix_world)
        bm_hm.normal_update()
        drop = [f for f in bm_hm.faces if f.calc_center_median().x * sign_x < 0.002]
        if drop:
            bmesh.ops.delete(bm_hm, geom=drop, context="FACES")
        tr = BVHTree.FromBMesh(bm_hm)
        bm_hm.free()
        return tr

    main_bvh_l = _hemi_main_bvh(1.0)
    main_bvh_r = _hemi_main_bvh(-1.0)

    def _band_clr(obj_list: list[bpy.types.Object], z_lo: float, z_hi: float, x_cond=None, y_cond=None) -> dict:
        vals = []
        for o in obj_list:
            mw = o.matrix_world
            for v in o.data.vertices:
                wp = mw @ v.co
                if not (z_lo <= wp.z <= z_hi):
                    continue
                if x_cond and not x_cond(wp.x):
                    continue
                if y_cond and not y_cond(wp.y):
                    continue
                loc, nrm, _, _ = bb_full_bvh.find_nearest(wp)
                if loc is None or nrm is None:
                    continue
                signed = (wp - loc).dot(nrm)
                if signed < -0.008:
                    continue  # interior sealed cap disc
                vals.append(signed * 1000.0)
        if not vals:
            return {"count": 0}
        vals.sort()
        return {
            "count": len(vals),
            "min_mm": round(vals[0], 2),
            "p05_mm": round(vals[int(0.05 * (len(vals) - 1))], 2),
            "mean_mm": round(sum(vals) / len(vals), 2),
            "p95_mm": round(vals[int(0.95 * (len(vals) - 1))], 2),
            "max_mm": round(vals[-1], 2),
        }

    wb = bpy.data.objects["Pants_Waistband"]
    clearances = {
        "waistband_shell_z1000_1065": _band_clr([main], 1.000, 1.065),
        "waistband_outer_z1005_1064": _band_clr([wb], 1.005, 1.064),
        "right_thigh_holster_zone_z073_084": _band_clr([main], 0.730, 0.840, x_cond=lambda x: x < -0.015),
        "right_thigh_outer_holster_z073_084": _band_clr([main], 0.730, 0.840, x_cond=lambda x: x < -0.100),
        "left_thigh_shell_z073_084": _band_clr([main], 0.730, 0.840, x_cond=lambda x: x > 0.015),
        "knee_front_left_z046_061": _band_clr([main], 0.460, 0.610, x_cond=lambda x: x > 0.015, y_cond=lambda y: y < 0.015),
        "knee_front_right_z046_061": _band_clr([main], 0.460, 0.610, x_cond=lambda x: x < -0.015, y_cond=lambda y: y < 0.015),
        "knee_back_left_z046_061": _band_clr([main], 0.460, 0.610, x_cond=lambda x: x > 0.015, y_cond=lambda y: y > 0.045),
        "cuffs_z0195_0215": _band_clr([main], 0.195, 0.215),
    }

    # Exact outer pants radii table every 2cm across knee, thigh & ankle cuff for 08_kneepads_straps & 09_combat_boots!
    def _sample_profile(zs: list[float], sign_x: float) -> list[dict]:
        side_bvh = main_bvh_l if sign_x > 0 else main_bvh_r
        rows = []
        for z in zs:
            cx, cy = leg_center_fn(z)
            orig = Vector((cx * sign_x, cy, z))
            dirs = {
                "front_neg_y": Vector((0.0, -1.0, 0.0)),
                "back_pos_y": Vector((0.0, 1.0, 0.0)),
                "outer_x": Vector((sign_x, 0.0, 0.0)),
                "inner_x": Vector((-sign_x, 0.0, 0.0)),
                "front_outer": Vector((sign_x * 0.7071, -0.7071, 0.0)),
                "front_inner": Vector((-sign_x * 0.7071, -0.7071, 0.0)),
            }
            rec = {"z_m": round(z, 3), "center_xy_m": [round(cx * sign_x, 4), round(cy, 4)]}
            for k, dv in dirs.items():
                hl, _, _, _ = side_bvh.ray_cast(orig + dv * 0.20, -dv, 0.22)
                if hl is not None:
                    rec[k + "_r_m"] = round((hl - orig).dot(dv), 4)
            rows.append(rec)
        return rows

    profiles = {
        "left_thigh_holster_ref_pos_x": _sample_profile([0.70, 0.73, 0.76, 0.79, 0.82, 0.85], 1.0),
        "right_thigh_holster_zone_neg_x": _sample_profile([0.70, 0.73, 0.76, 0.79, 0.82, 0.85], -1.0),
        "left_knee_for_kneepads_pos_x": _sample_profile([0.44, 0.46, 0.48, 0.50, 0.52, 0.536, 0.56, 0.58, 0.60, 0.62], 1.0),
        "right_knee_for_kneepads_neg_x": _sample_profile([0.44, 0.46, 0.48, 0.50, 0.52, 0.536, 0.56, 0.58, 0.60, 0.62], -1.0),
        "left_cuff_boot_tuck_pos_x": _sample_profile([0.198, 0.205, 0.215, 0.225, 0.240, 0.260, 0.285], 1.0),
        "right_cuff_boot_tuck_neg_x": _sample_profile([0.198, 0.205, 0.215, 0.225, 0.240, 0.260, 0.285], -1.0),
    }
    return clearances, profiles


def _audit_scene(col: bpy.types.Collection) -> dict:
    total_verts = 0
    total_polys = 0
    non_manifold = 0
    zero_area = 0
    loose_verts = 0
    max_gon = 0
    ngons_gt_12 = 0
    unused_slots = 0
    unapplied_scale = 0
    stray = []

    col_set = set(col.all_objects)
    for o in bpy.data.objects:
        if o not in col_set:
            stray.append(o.name)

    per_obj = []
    for o in sorted(col.objects, key=lambda x: x.name):
        if o.type != "MESH":
            continue
        if any(abs(s - 1.0) > 1e-4 for s in o.scale):
            unapplied_scale += 1
        used = {p.material_index for p in o.data.polygons}
        for i, slot in enumerate(o.material_slots):
            if i not in used or slot.material is None:
                unused_slots += 1
        bm = bmesh.new()
        bm.from_mesh(o.data)
        nm = sum(1 for e in bm.edges if not e.is_manifold)
        za = sum(1 for f in bm.faces if f.calc_area() <= 1e-8)
        lv = sum(1 for v in bm.verts if not v.link_edges)
        mg = max((len(f.verts) for f in bm.faces), default=0)
        ngt = sum(1 for f in bm.faces if len(f.verts) > 12)
        non_manifold += nm
        zero_area += za
        loose_verts += lv
        max_gon = max(max_gon, mg)
        ngons_gt_12 += ngt
        total_verts += len(bm.verts)
        total_polys += len(bm.faces)
        per_obj.append({"name": o.name, "verts": len(bm.verts), "polys": len(bm.faces), "nm": nm, "max_gon": mg})
        bm.free()

    # Material audit (roughness >= 0.045, sheen == 0.0)
    bad_mats = []
    for m in bpy.data.materials:
        if m.users == 0:
            bad_mats.append(f"unused:{m.name}")
            continue
        nt = m.node_tree
        if nt:
            for n in nt.nodes:
                if n.type == "BSDF_PRINCIPLED":
                    sh = n.inputs["Sheen Weight"].default_value
                    if abs(sh) > 1e-5:
                        bad_mats.append(f"sheen:{m.name}={sh}")
                    rg = n.inputs["Roughness"]
                    if not rg.is_linked and rg.default_value < cu.MIN_ROUGHNESS:
                        bad_mats.append(f"rough:{m.name}={rg.default_value}")

    all_passed = (
        non_manifold == 0
        and zero_area == 0
        and loose_verts == 0
        and ngons_gt_12 == 0
        and unused_slots == 0
        and unapplied_scale == 0
        and len(stray) == 0
        and len(bad_mats) == 0
    )
    return {
        "all_passed": all_passed,
        "object_count": len(per_obj),
        "total_verts": total_verts,
        "total_polys": total_polys,
        "non_manifold_edges": non_manifold,
        "zero_area_faces": zero_area,
        "loose_verts": loose_verts,
        "max_gon": max_gon,
        "ngons_gt_12": ngons_gt_12,
        "unused_material_slots": unused_slots,
        "unapplied_scale_objects": unapplied_scale,
        "stray_objects": stray,
        "material_issues": bad_mats,
        "objects": per_obj,
    }


def main() -> None:
    cu.reset_scene(enable_extensions=False)
    col = cu.ensure_collection(COL_NAME)

    bb_obj, full_bvh, left_bvh, right_bvh, crotch_z = _load_base_body_bvh()

    # Create materials (ALL packed seamless PBR textures, sheen=0.0, roughness>=0.045)
    mat_ripstop = _build_textured_pbr_mat(
        "Mat_Pants_Ripstop", "ripstop_pants",
        rough_bias=0.0, normal_strength=1.08, metallic=0.0, spec_ior=0.28, use_wear_attr=True,
    )
    mat_reinf = _build_textured_pbr_mat(
        "Mat_Pants_Reinforced", "ripstop_reinforced",
        rough_bias=0.01, normal_strength=1.05, metallic=0.0, spec_ior=0.26, use_wear_attr=False,
    )
    mat_stitch = _build_textured_pbr_mat(
        "Mat_Pants_Stitch", "stitch_thread",
        rough_bias=0.02, normal_strength=0.82, metallic=0.0, spec_ior=0.22, use_wear_attr=False,
    )
    def _tone_mat(m: bpy.types.Material, sat: float, val: float) -> None:
        nt = m.node_tree
        bs = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        if bs.inputs["Base Color"].is_linked:
            src = bs.inputs["Base Color"].links[0].from_socket
            hv = nt.nodes.new("ShaderNodeHueSaturation")
            hv.inputs["Saturation"].default_value = sat
            hv.inputs["Value"].default_value = val
            hv.location = (180, 200)
            nt.links.new(src, hv.inputs["Color"])
            nt.links.new(hv.outputs["Color"], bs.inputs["Base Color"])

    _tone_mat(mat_ripstop, sat=0.92, val=0.72)
    _tone_mat(mat_reinf, sat=0.88, val=0.68)
    _tone_mat(mat_stitch, sat=0.68, val=0.56)
    mat_hw = _build_textured_pbr_mat(
        "Mat_Pants_Hardware", "pants_hardware",
        rough_bias=0.0, normal_strength=0.65, metallic=0.78, spec_ior=0.50, use_wear_attr=False,
    )
    mat_cavity = _build_dark_cavity_mat()

    # 1. Core pure-quad Y-bifurcation Crye G3 trousers shell
    main_shell, shell_meta = _build_main_pants_shell(full_bvh, left_bvh, right_bvh, crotch_z, col)
    main_shell.data.materials.append(mat_ripstop)
    pants_bvh = _build_world_bvh(main_shell)

    # Helper: smooth interpolated Left-side leg center (cx, cy) at any z
    leg_zs = shell_meta["leg_zs"]
    cx_list = shell_meta["cx_list"]
    cy_list = shell_meta["cy_list"]

    def leg_center_fn(z: float) -> tuple[float, float]:
        if z >= leg_zs[0]:
            return cx_list[0], cy_list[0]
        if z <= leg_zs[-1]:
            return cx_list[-1], cy_list[-1]
        for i in range(len(leg_zs) - 1):
            z0, z1 = leg_zs[i], leg_zs[i + 1]
            if z0 >= z >= z1:
                t = (z0 - z) / max(1e-6, z0 - z1)
                return cx_list[i] * (1.0 - t) + cx_list[i + 1] * t, cy_list[i] * (1.0 - t) + cy_list[i + 1] * t
        return cx_list[-1], cy_list[-1]

    # 2. Waistband (Z=1.005..1.064), 7 belt loops, waist snap
    _build_waistband_and_loops(pants_bvh, col, mat_reinf, mat_stitch, mat_hw)

    # 3. Front fly J-curve placket + angled front slash hand pockets
    _build_front_fly_and_slash_pockets(pants_bvh, col, mat_ripstop, mat_reinf, mat_stitch, mat_cavity)

    # 4. Rear signature horseshoe saddle + rise seam + yoke + 2 rear welt flap pockets (back.jpg!)
    _build_rear_horseshoe_saddle_and_pockets(pants_bvh, col, mat_ripstop, mat_reinf, mat_stitch, mat_cavity)

    # 5. ASYMMETRIC Thigh Cargo & Utility Pockets:
    #    - LEFT (+X) Thigh: Large bellowed expandable side cargo pocket
    _build_bellowed_pocket(
        name="Pants_ThighCargo_L",
        pants_bvh=pants_bvh,
        leg_center_fn=leg_center_fn,
        is_left=True,
        phi_center=math.radians(8.0),        # Outer left flank (+X), slightly aft matching back/left_profile
        phi_half_span=math.radians(36.0),    # ~13.2 cm wide across outer thigh!
        z_bot=0.648, z_top=0.848,            # 20 cm tall bellowed cargo pocket
        depth_m=0.0175, flap_h=0.050,
        has_center_pleat=True,
        col=col, mat_body=mat_ripstop, mat_flap=mat_ripstop, mat_stitch=mat_stitch, mat_hw=mat_hw,
        z_tilt=0.005,
    )
    #    - LEFT (+X) Thigh: Smaller front-thigh utility flap pocket (front.jpg & left_profile.jpg!)
    _build_bellowed_pocket(
        name="Pants_FrontUtil_L",
        pants_bvh=pants_bvh,
        leg_center_fn=leg_center_fn,
        is_left=True,
        phi_center=math.radians(-72.0),      # Front-outer left quad! Clears ThighCargo_L cleanly (~19 deg)!
        phi_half_span=math.radians(25.0),    # ~8.8 cm wide utility pocket
        z_bot=0.654, z_top=0.784,            # 13 cm tall
        depth_m=0.0120, flap_h=0.040,
        has_center_pleat=True,
        col=col, mat_body=mat_ripstop, mat_flap=mat_ripstop, mat_stitch=mat_stitch, mat_hw=mat_hw,
        z_tilt=-0.004,
    )
    #    - RIGHT (-X) Thigh: CLEAN LOW-PROFILE (ZERO cargo pocket fighting 06 Kydex holster!)

    # 6. BOTH Lower Legs (L & R): Compact outer calf/ankle cargo flap pockets (Z=0.285..0.415 m!)
    for tag, is_l in (("L", True), ("R", False)):
        _build_bellowed_pocket(
            name=f"Pants_CalfPocket_{tag}",
            pants_bvh=pants_bvh,
            leg_center_fn=leg_center_fn,
            is_left=is_l,
            phi_center=math.radians(6.0),    # Outer calf flank, slightly aft matching left_profile/back.jpg
            phi_half_span=math.radians(39.0),# ~9.6 cm wide
            z_bot=0.308, z_top=0.426,        # 11.8 cm tall (clear of knee strap >=0.45 and blouse <=0.30!)
            depth_m=0.0115, flap_h=0.036,
            has_center_pleat=False,
            col=col, mat_body=mat_ripstop, mat_flap=mat_ripstop, mat_stitch=mat_stitch, mat_hw=mat_hw,
            z_tilt=0.002,
        )

    # 7. Subtle flatlock outseams & inseams
    _build_leg_outseams_inseams(pants_bvh, leg_center_fn, col, mat_reinf, mat_stitch)

    # Remove temporary base_body mesh completely so saved .blend holds ONLY PART_COMBAT_PANTS_LEGS!
    bpy.data.objects.remove(bb_obj, do_unlink=True)
    # Reload fresh bb_obj mesh only for BVH measurements (Wait: full_bvh is still alive in memory!)
    bb_objs_in_col = [o for o in col.objects if o.type == "MESH"]

    # Hygiene sanitize every object in PART_COMBAT_PANTS_LEGS
    for o in bb_objs_in_col:
        cu.sanitize_mesh(o, merge_dist=1e-5, apply_scale=True, remove_unused_materials=True, purge_orphans=False)
    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    # Compute exact interface contract clearances & downstream radius profiles
    clearances, profiles = _measure_contract_stats(bb_objs_in_col, full_bvh, leg_center_fn)
    qa = _audit_scene(col)
    qa["clearances_vs_base_body_mm"] = clearances

    # Compute overall bounds
    pts_all = [o.matrix_world @ Vector(c) for o in bb_objs_in_col for c in o.bound_box]
    bmin = [round(min(p[i] for p in pts_all), 4) for i in range(3)]
    bmax = [round(max(p[i] for p in pts_all), 4) for i in range(3)]

    meta = {
        "asset": "Sgt. Marcus 'Zero' Cole — Crye G3 SWAT Steel-Blue Ripstop Combat Pants",
        "collection": COL_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": "5.3.1",
        "world_tile_m": WORLD_TILE_M,
        "ripstop_cell_size_mm": 3.75,
        "bounds_m": {"min": bmin, "max": bmax},
        "crotch": {
            "base_body_min_z_m": shell_meta["crotch_base_body_min_z_m"],
            "pants_underside_z_m": shell_meta["crotch_pants_underside_z_m"],
        },
        "asymmetry": {
            "left_pos_x": ["Pants_ThighCargo_L (bellowed outer thigh Z=0.648..0.848)", "Pants_FrontUtil_L (front quad Z=0.654..0.784)", "Pants_CalfPocket_L (outer calf Z=0.290..0.412)"],
            "right_neg_x": ["clean tapered thigh (NO cargo pocket; Z=0.73..0.84 clear for 06 Kydex holster)", "Pants_CalfPocket_R (outer calf Z=0.290..0.412)"],
        },
        "clearances_vs_base_body_mm": clearances,
        "radial_profiles_for_downstream_parts": profiles,
        "self_qa_summary": {
            "all_passed": qa["all_passed"],
            "object_count": qa["object_count"],
            "total_verts": qa["total_verts"],
            "total_polys": qa["total_polys"],
            "non_manifold_edges": qa["non_manifold_edges"],
            "zero_area_faces": qa["zero_area_faces"],
            "loose_verts": qa["loose_verts"],
            "max_gon": qa["max_gon"],
            "ngons_gt_12": qa["ngons_gt_12"],
            "unused_material_slots": qa["unused_material_slots"],
            "unapplied_scale_objects": qa["unapplied_scale_objects"],
            "stray_objects": qa["stray_objects"],
            "material_issues": qa["material_issues"],
        },
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    QA_PATH.write_text(json.dumps(qa, indent=2), encoding="utf-8")

    # Pack all textures & save clean isolated .blend
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    print(f"[done] Saved {OUT_BLEND} ({qa['object_count']} objs, {qa['total_verts']}v, {qa['total_polys']}p)")
    print(f"[qa] all_passed={qa['all_passed']} nm={qa['non_manifold_edges']} max_gon={qa['max_gon']} stray={qa['stray_objects']} bad_mats={qa['material_issues']}")
    print("[qa] CLEARANCES vs Marcus_BaseBody (mm):")
    for k, v in clearances.items():
        print(f"   {k}: {v}")


if __name__ == "__main__":
    main()
