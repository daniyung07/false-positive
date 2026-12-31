"""Build AAA Dark Olive-Charcoal 3.75 mm Micro-Ripstop Tactical Pants for Dr. Clara 'Catalyst' Reyes.

Outputs (all inside assets_src/clara_reyes_aaa/parts/06_tactical_pants/):
  - tactical_pants.blend   (isolated collection PART_TACTICAL_PANTS, packed PBR PNGs)
  - metadata.json          (exact thigh/knee/calf/cuff radii & clearances for 07_kneepads_straps)
  - _self_qa_metrics.json  (automated Blender 5.3.1 hygiene & interface contract audit)

Exact datums sourced dynamically from:
  - 00_base_body/base_body.blend (Clara_BaseBody, X=0.000000 m)
  - 08_combat_boots/metadata.json (collar_center_L/R, collar_inner_rx/ry, collar_z)
  - 02_scrubs_labcoat_arms/metadata.json (coat skirt clearance verification)

Strict asymmetry (#98):
  - LEFT (+X, viewer RIGHT in front): bellowed squared box-pleat thigh cargo pocket w/ beveled flap.
  - RIGHT (-X, viewer LEFT in front): clean low-profile outer thigh wrapped by 2 horizontal dark
    webbing retention straps w/ curved matte-black Fastex side-release buckles (Z~0.72-0.75 & 0.64-0.67).

Blender 5.3.1 Hard Laws honored strictly:
  - Zero removed 4.x APIs, Cycles CPU + OIDN + AgX - Punchy.
  - Native tiled UV0 micro-ripstop (0.18 m / 48 = 3.75 mm) — NEVER baked to unique 2K UV.
  - 0 non-manifold edges, 0 zero-area faces, 0 loose verts, 0 n-gons > 12,
    0 unused material slots, 0 stray objects, scale=(1,1,1).
  - Roughness >= 0.045 everywhere, Sheen Weight = 0.0 everywhere.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/clara_reyes_aaa/parts/06_tactical_pants/build_tactical_pants.py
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
BASE_BODY_BLEND = PART_DIR.parent / "00_base_body" / "base_body.blend"
BOOTS_META_PATH = PART_DIR.parent / "08_combat_boots" / "metadata.json"
COAT_META_PATH = PART_DIR.parent / "02_scrubs_labcoat_arms" / "metadata.json"
TEX_DIR = PART_DIR / "textures"
OUT_BLEND = PART_DIR / "tactical_pants.blend"
META_PATH = PART_DIR / "metadata.json"
QA_PATH = PART_DIR / "_self_qa_metrics.json"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu

COL_NAME = "PART_TACTICAL_PANTS"
WORLD_TILE_M = 0.18  # 48 ripstop cells per 0.18 m tile -> 3.75 mm authentic micro-ripstop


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
# PBR Material Builders (Packed Seamless Textures + Mud/Earth Wear Attribute)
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
    normal_strength: float = 1.0,
    metallic: float = 0.0,
    spec_ior: float = 0.28,
    use_wear_attr: bool = False,
    mud_strength: float = 0.58,
) -> bpy.types.Material:
    mat, nt, bsdf, _ = cu._new_material(name)
    uv = nt.nodes.new("ShaderNodeTexCoord")
    uv.location = (-1040, 0)

    alb_img = _load_image_packed(TEX_DIR / f"{prefix}_albedo.png", "sRGB")
    rgh_img = _load_image_packed(TEX_DIR / f"{prefix}_roughness.png", "Non-Color")
    nrm_img = _load_image_packed(TEX_DIR / f"{prefix}_normal.png", "Non-Color")

    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.image = alb_img
    t_alb.location = (-720, 260)
    nt.links.new(uv.outputs["UV"], t_alb.inputs["Vector"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.image = rgh_img
    t_rgh.location = (-720, -40)
    nt.links.new(uv.outputs["UV"], t_rgh.inputs["Vector"])

    color_out = t_alb.outputs["Color"]
    rough_out = t_rgh.outputs["Color"]

    if use_wear_attr:
        # Linear FLOAT_COLOR vertex attribute 'pants_wear':
        #   R = mottled earth/mud/concrete dust blend [0..1] (knees, lower shins, cuffs, seat!)
        #   G = crevice AO multiplier [0.44..1.04] (fold troughs, groin, popliteal, blouse creases)
        #   B = worn olive-slate fold-ridge fade [0..1]
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "pants_wear"
        attr.location = (-780, 560)

        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-560, 560)
        nt.links.new(attr.outputs["Color"], sep.inputs["Color"])

        # Subtle worn olive-slate highlight along sharpest fabric fold crests (B channel)
        mul_r = nt.nodes.new("ShaderNodeMath")
        mul_r.operation = "MULTIPLY"
        mul_r.inputs[1].default_value = 0.28
        mul_r.location = (-400, 660)
        nt.links.new(sep.outputs["Blue"], mul_r.inputs[0])

        mix_ridge = nt.nodes.new("ShaderNodeMix")
        mix_ridge.data_type = "RGBA"
        mix_ridge.blend_type = "MIX"
        mix_ridge.location = (-260, 560)
        nt.links.new(mul_r.outputs["Value"], mix_ridge.inputs["Factor"])
        nt.links.new(color_out, mix_ridge.inputs["A"])
        # Linear sRGB ~#414039 worn olive-charcoal crest
        mix_ridge.inputs["B"].default_value = (0.052, 0.051, 0.041, 1.0)

        # Warm mottled earth/mud/ochre grime concentrated on knees, lower shins, cuffs & seat (R channel)
        mul_d = nt.nodes.new("ShaderNodeMath")
        mul_d.operation = "MULTIPLY"
        mul_d.inputs[1].default_value = mud_strength
        mul_d.location = (-380, 400)
        nt.links.new(sep.outputs["Red"], mul_d.inputs[0])

        mix_dust = nt.nodes.new("ShaderNodeMix")
        mix_dust.data_type = "RGBA"
        mix_dust.blend_type = "MIX"
        mix_dust.location = (-160, 340)
        nt.links.new(mul_d.outputs["Value"], mix_dust.inputs["Factor"])
        nt.links.new(mix_ridge.outputs["Result"], mix_dust.inputs["A"])
        # Rich patchy dried earth/mud/ochre grime (sRGB ~#5B4631 -> linear ~(0.105, 0.064, 0.032))
        mix_dust.inputs["B"].default_value = (0.105, 0.064, 0.032, 1.0)

        # Fold-trough & seam crevice AO multiplied into albedo (G channel)
        mix_ao = nt.nodes.new("ShaderNodeMix")
        mix_ao.data_type = "RGBA"
        mix_ao.blend_type = "MULTIPLY"
        mix_ao.location = (20, 280)
        mix_ao.inputs["Factor"].default_value = 0.86
        nt.links.new(mix_dust.outputs["Result"], mix_ao.inputs["A"])
        nt.links.new(sep.outputs["Green"], mix_ao.inputs["B"])
        color_out = mix_ao.outputs["Result"]

        # Boost roughness subtly on dried mud regions so dirt reads authentically matte/chalky
        mul_mr = nt.nodes.new("ShaderNodeMath")
        mul_mr.operation = "MULTIPLY"
        mul_mr.inputs[1].default_value = 0.09
        mul_mr.location = (-440, -140)
        nt.links.new(sep.outputs["Red"], mul_mr.inputs[0])
        add_mr = nt.nodes.new("ShaderNodeMath")
        add_mr.operation = "ADD"
        add_mr.location = (-280, -60)
        nt.links.new(rough_out, add_mr.inputs[0])
        nt.links.new(mul_mr.outputs["Value"], add_mr.inputs[1])
        rough_out = add_mr.outputs["Value"]

    # Raytraced Cycles crevice AO for crisp strap, buckle, pocket & seam contact shadows
    ao_node = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao_node.samples = 4
    ao_node.inputs["Distance"].default_value = 0.055
    ao_node.location = (-180, 50)
    mix_cyc_ao = nt.nodes.new("ShaderNodeMix")
    mix_cyc_ao.data_type = "RGBA"
    mix_cyc_ao.blend_type = "MULTIPLY"
    mix_cyc_ao.inputs["Factor"].default_value = 0.54
    mix_cyc_ao.location = (120, 200)
    nt.links.new(color_out, mix_cyc_ao.inputs["A"])
    nt.links.new(ao_node.outputs["AO"], mix_cyc_ao.inputs["B"])
    nt.links.new(mix_cyc_ao.outputs["Result"], bsdf.inputs["Base Color"])

    if abs(rough_bias) > 1e-4:
        mr = nt.nodes.new("ShaderNodeMath")
        mr.operation = "ADD"
        mr.inputs[1].default_value = rough_bias
        mr.location = (-180, -40)
        nt.links.new(rough_out, mr.inputs[0])
        rough_out = mr.outputs["Value"]

    clamp_r = nt.nodes.new("ShaderNodeClamp")
    clamp_r.inputs["Min"].default_value = cu.MIN_ROUGHNESS
    clamp_r.inputs["Max"].default_value = 0.96
    clamp_r.location = (-20, -40)
    nt.links.new(rough_out, clamp_r.inputs["Value"])
    nt.links.new(clamp_r.outputs["Result"], bsdf.inputs["Roughness"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.image = nrm_img
    t_nrm.location = (-720, -360)
    nt.links.new(uv.outputs["UV"], t_nrm.inputs["Vector"])

    nrm_node = nt.nodes.new("ShaderNodeNormalMap")
    nrm_node.space = "TANGENT"
    nrm_node.inputs["Strength"].default_value = normal_strength
    nrm_node.location = (-180, -300)
    nt.links.new(t_nrm.outputs["Color"], nrm_node.inputs["Color"])
    nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = spec_ior
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.0
    return cu.enforce_pbr_invariants(mat)


def _build_dark_cavity_mat() -> bpy.types.Material:
    mat, nt, bsdf, _ = cu._new_material("Mat_Pants_PocketCavity")
    bsdf.inputs["Base Color"].default_value = (0.011, 0.012, 0.010, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.94
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.10
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    return cu.enforce_pbr_invariants(mat)


# ---------------------------------------------------------------------------
# Reference Inputs Loading (Clara_BaseBody + 08_combat_boots collar datums)
# ---------------------------------------------------------------------------

def _load_boot_collar_spec() -> dict:
    fallback = {
        "collar_z": 0.218,
        "collar_center_L": [0.1553, 0.03343, 0.218],
        "collar_center_R": [-0.1553, 0.03343, 0.218],
        "collar_inner_rx": 0.03764,
        "collar_inner_ry": 0.04038,
        "collar_outer_rx": 0.04444,
        "collar_outer_ry": 0.04758,
    }
    if not BOOTS_META_PATH.exists():
        print("[boots] WARN: 08_combat_boots/metadata.json not found, using fallback collar datums")
        return fallback
    data = json.loads(BOOTS_META_PATH.read_text(encoding="utf-8"))
    d = data.get("datums_m", {})
    out = {
        "collar_z": float(d.get("collar_z", fallback["collar_z"])),
        "collar_center_L": list(d.get("collar_center_L", fallback["collar_center_L"])),
        "collar_center_R": list(d.get("collar_center_R", fallback["collar_center_R"])),
        "collar_inner_rx": float(d.get("collar_inner_rx", fallback["collar_inner_rx"])),
        "collar_inner_ry": float(d.get("collar_inner_ry", fallback["collar_inner_ry"])),
        "collar_outer_rx": float(d.get("collar_outer_rx", fallback["collar_outer_rx"])),
        "collar_outer_ry": float(d.get("collar_outer_ry", fallback["collar_outer_ry"])),
    }
    print(
        f"[boots] Loaded collar datums: z={out['collar_z']:.4f} "
        f"center_L={out['collar_center_L']} inner_r=({out['collar_inner_rx']:.4f}, {out['collar_inner_ry']:.4f})"
    )
    return out


def _load_base_body_bvh() -> tuple[bpy.types.Object, BVHTree, BVHTree, BVHTree, float]:
    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (df, dt):
        dt.objects = ["Clara_BaseBody"]
    bb_obj = dt.objects[0]
    if bb_obj is None:
        raise RuntimeError("Clara_BaseBody not found in base_body.blend")
    bb_obj.matrix_world = Matrix.Identity(4)

    bm_full = bmesh.new()
    bm_full.from_mesh(bb_obj.data)
    bm_full.transform(bb_obj.matrix_world)
    bm_full.normal_update()
    full_bvh = BVHTree.FromBMesh(bm_full)

    # Measure exact female crotch apex dynamically (lowest midline vertex |x| < 0.025, z in 0.65..0.88)
    crotch_verts = [v.co for v in bm_full.verts if abs(v.co.x) < 0.025 and 0.65 < v.co.z < 0.88]
    crotch_z = min(v.z for v in crotch_verts)

    def _hemi_bvh(sign_x: float) -> BVHTree:
        bm_h = bmesh.new()
        bm_h.from_mesh(bb_obj.data)
        bm_h.normal_update()
        drop = [
            f for f in bm_h.faces
            if (f.calc_center_median().x * sign_x < -0.002)
            or f.calc_center_median().z < 0.08
            or f.calc_center_median().z > 1.06
        ]
        if drop:
            bmesh.ops.delete(bm_h, geom=drop, context="FACES")
        tree = BVHTree.FromBMesh(bm_h)
        bm_h.free()
        return tree

    left_bvh = _hemi_bvh(1.0)
    right_bvh = _hemi_bvh(-1.0)
    bm_full.free()
    print(f"[bb] Loaded Clara_BaseBody: exact crotch_min_z={crotch_z:.4f} m")
    return bb_obj, full_bvh, left_bvh, right_bvh, crotch_z


def _ray_radius(bvh: BVHTree, origin: Vector, dir_vec: Vector, start_r: float = 0.38) -> float | None:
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
    cx, cy = x_guess, y_guess
    for _ in range(3):
        orig = Vector((cx, cy, z))
        xp = _ray_radius(bvh, orig, Vector((1.0, 0.0, 0.0)), 0.32)
        xm = _ray_radius(bvh, orig, Vector((-1.0, 0.0, 0.0)), 0.32)
        yp = _ray_radius(bvh, orig, Vector((0.0, 1.0, 0.0)), 0.32)
        ym = _ray_radius(bvh, orig, Vector((0.0, -1.0, 0.0)), 0.32)
        if xp is not None and xm is not None:
            cx = cx + 0.5 * (xp - xm)
        if yp is not None and ym is not None:
            cy = cy + 0.5 * (yp - ym)
        if cx * sign_x < 0.035:
            cx = x_guess

    orig = Vector((cx, cy, z))
    radii: list[float] = []
    for k in range(n_ang):
        ang = (2.0 * math.pi * k) / n_ang
        d = Vector((math.cos(ang), math.sin(ang), 0.0))
        r = _ray_radius(bvh, orig, d, 0.35)
        radii.append(r if (r is not None and 0.015 < r < 0.20) else -1.0)

    valid = [r for r in radii if r > 0]
    fallback = sum(valid) / len(valid) if valid else 0.048
    for k in range(n_ang):
        if radii[k] < 0:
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


def _sample_torso_ring_sym(full_bvh: BVHTree, z: float, m_side: int = 36) -> tuple[float, list[Vector]]:
    glute_peak_y = -1.0
    for gx in (0.020, 0.038, 0.056, 0.074, 0.092):
        hl, _, _, _ = full_bvh.ray_cast(Vector((gx, 0.35, z)), Vector((0.0, -1.0, 0.0)), 0.45)
        if hl is not None and hl.y > glute_peak_y:
            glute_peak_y = hl.y
    front_min_y = 1.0
    for fx in (0.018, 0.035, 0.055, 0.075):
        hl, _, _, _ = full_bvh.ray_cast(Vector((fx, -0.35, z)), Vector((0.0, 1.0, 0.0)), 0.45)
        if hl is not None and hl.y < front_min_y:
            front_min_y = hl.y
    if glute_peak_y < -0.5:
        glute_peak_y = 0.115
    if front_min_y > 0.5:
        front_min_y = -0.095
    cy = 0.5 * (glute_peak_y + front_min_y)
    orig = Vector((0.0, cy, z))

    eps = 0.030
    angs: list[float] = []
    rs: list[float | None] = []
    for i in range(m_side):
        u = i / (m_side - 1)
        ang = (-math.pi * 0.5 + eps) + u * (math.pi - 2.0 * eps)
        d = Vector((math.cos(ang), math.sin(ang), 0.0))
        r = _ray_radius(full_bvh, orig, d, 0.38)
        if r is not None:
            cand = orig + d * r
            if r < 0.042 or r > 0.23 or cand.y > glute_peak_y + 0.008 or cand.y < front_min_y - 0.008:
                r = None
        angs.append(ang)
        rs.append(r)

    valid_idx = [i for i, rv in enumerate(rs) if rv is not None]
    for i in range(m_side):
        if rs[i] is None:
            if not valid_idx:
                rs[i] = 0.095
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
    for ang, r in zip(angs, rs):
        d = Vector((math.cos(ang), math.sin(ang), 0.0))
        p = orig + d * float(r)
        # Gently bridge female gluteal cleft across rear midline so ripstop never wedges in crack
        if p.y > cy + 0.014 and p.x < 0.092:
            bridge_w = _smoothstep(0.092, 0.005, p.x) * _smoothstep(0.925, 0.855, z)
            target_y = glute_peak_y - 0.004 * _smoothstep(0.045, 0.0, p.x)
            if target_y > p.y:
                p.y = p.y * (1.0 - bridge_w) + target_y * bridge_w
        if p.y < cy - 0.014 and p.x < 0.068:
            bridge_f = _smoothstep(0.068, 0.0, p.x) * _smoothstep(0.895, 0.785, z) * 0.74
            if front_min_y < p.y:
                p.y = p.y * (1.0 - bridge_f) + front_min_y * bridge_f
        p.y = _clamp(p.y, front_min_y - 0.002, glute_peak_y + 0.002)
        left_pts.append(p)

    right_pts = [Vector((-p.x, p.y, p.z)) for p in reversed(left_pts)]
    return cy, left_pts + right_pts


# ---------------------------------------------------------------------------
# Tailored Female Slim-Athletic Tactical Silhouette & Cloth Fold Sculpting
# ---------------------------------------------------------------------------

def _nyco_pinch(phase: float, sharp: float = 0.56) -> float:
    """Broad heavy-NyCo cloth pillow crests separated by sharp pinched V-troughs in [-1, 1]."""
    s = abs(math.sin(phase * 0.5))
    return (s ** sharp) * 2.0 - 1.0


def _radial_clearance_leg(z: float, phi: float, is_left: bool, collar_z: float) -> float:
    """Tailored female slim-athletic tactical clearance over Clara_BaseBody.

    Key contracts:
      - RIGHT (-X) thigh strap bands (Z=0.64..0.75): trim +5.2..6.8 mm so straps cinch naturally!
      - LEFT (+X) thigh under cargo pocket: relaxed +8.0..10.2 mm
      - Front/side knees (Z=0.415..0.545): +5.6..7.0 mm clean profile for 07_kneepads_straps
      - Back of knee (Z=0.415..0.545): strictly <= 14.5 mm (incl. popliteal crests!)
      - Stacked accordion blousing directly above boot collar (Z=0.220..0.320)
      - Tapered ankle cuff (Z=0.185..0.218) tucked inside 08_combat_boots inner collar
    """
    is_front = max(0.0, -math.sin(phi))
    is_back = max(0.0, math.sin(phi))
    is_outer = max(0.0, math.cos(phi))
    is_inner = max(0.0, -math.cos(phi))

    if z >= 0.63:
        t_up = _smoothstep(0.63, 0.76, z)
        if is_left:
            base = 0.0086 + 0.0022 * t_up + 0.0018 * is_back
        else:
            strap_zone = _bell(z, 0.695, 0.090)
            base = (0.0056 + 0.0008 * is_back) * strap_zone + (0.0076 + 0.0014 * t_up) * (1.0 - strap_zone)
    elif z >= 0.545:
        t = _smoothstep(0.545, 0.63, z)
        hi = 0.0086 if is_left else 0.0062
        base = 0.0068 * (1.0 - t) + hi * t + 0.0016 * is_back
    elif z >= 0.415:
        # Clean tailored knee zone for 07_kneepads_straps; lower rear baseline lets sharp popliteal creases pop <= 14.5 mm!
        base = 0.0058 + 0.0008 * is_outer + 0.0006 * is_inner + 0.0008 * is_back
    elif z >= 0.320:
        # Straighter slim-athletic tactical calf column (NOT baggy swat trousers)
        t = _smoothstep(0.415, 0.320, z)
        base = 0.0066 * (1.0 - t) + (0.0102 + 0.0018 * is_outer + 0.0010 * is_inner) * t + 0.0016 * is_back * t
    elif z >= collar_z + 0.003:
        # Sleeker stacked accordion blousing base right above Z=0.218 boot rim (NO balloon puff!)
        blouse_peak = _gauss(z, collar_z + 0.048, 0.046)
        base = 0.0074 + 0.0068 * blouse_peak + 0.0018 * is_back
        t_in = _smoothstep(collar_z + 0.016, collar_z - 0.001, z)
        base = base * (1.0 - t_in) + 0.0024 * t_in
    else:
        t_c = _smoothstep(collar_z + 0.003, 0.185, z)
        base = 0.0028 * (1.0 - t_c) + 0.0020 * t_c

    if z > 0.62 and is_inner > 0.3:
        base = min(base, 0.0078)
    if 0.420 <= z <= 0.540 and is_front > 0.25:
        base = _clamp(base, 0.0054, 0.0068)
    return base


def _sculpt_leg_folds(z: float, phi: float, is_left: bool, collar_z: float) -> tuple[float, float, float, float]:
    """Return (delta_r_m, delta_z_m, trough_01, crest_01) for crisp ripstop tactical folds."""
    ph = 0.0 if is_left else 1.52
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

    # 1. Thigh diagonal whiskers & subtle cinch pinch right beneath RIGHT thigh retention straps!
    if 0.525 <= z <= 0.775:
        env = _bell(z, 0.650, 0.125)
        amp_scale = 1.15 if is_left else 0.92
        p1 = 42.0 * z + 3.4 * math.sin(phi + 0.38) + ph * 0.70
        p2 = 66.0 * z - 3.6 * math.cos(phi * 1.5 - 0.22) + ph * 1.12
        p3 = 92.0 * z + 2.4 * math.sin(2.0 * phi + 0.45) - ph * 0.5
        f1 = 0.65 * _nyco_pinch(p1, 0.66) + 0.35 * math.sin(p1 + 0.45)
        f2 = _nyco_pinch(p2, 0.72)
        f3 = math.sin(p3)
        dr_th = env * amp_scale * (0.0052 * f1 + 0.0024 * f2 * (0.50 + 0.50 * (is_inner + is_front * 0.6)) + 0.0012 * f3)
        dr_th += env * is_inner * amp_scale * 0.0036 * _nyco_pinch(48.0 * z + ph, 0.68)
        # Physical fabric compression directly under RIGHT (-X) thigh straps (Z=0.696 & Z=0.622!)
        if not is_left:
            s_upper = _gauss(z, 0.696, 0.014)
            s_lower = _gauss(z, 0.622, 0.014)
            bunch_mid = _gauss(z, 0.659, 0.018)
            dr_th += -0.0020 * (s_upper + s_lower) + 0.0022 * bunch_mid
            if s_upper + s_lower > 0.30:
                trough = max(trough, 0.62 * _clamp(s_upper + s_lower, 0.0, 1.0))
        dr += dr_th
        dz += env * amp_scale * (-0.0020 * max(0.0, f1) * (0.7 + 0.3 * is_front))
        _add_fold(0.68 * f1 + 0.32 * f2, env * (1.05 if is_left else 0.92))

    # 2. Knee zone (0.415..0.555): clean front for 07_kneepads_straps; smooth popliteal creases <= 14.5 mm!
    if 0.410 <= z <= 0.562:
        k_env = _bell(z, 0.486, 0.078)
        if is_front > 0.15:
            border_env = _gauss(z, 0.550, 0.013) + _gauss(z, 0.418, 0.013)
            fw = _nyco_pinch((z - 0.42) * 2.0 * math.pi * 35.0 + 1.1 * math.cos(phi * 2.0) + ph * 0.3, 0.70)
            dr += border_env * is_front * (-0.0004 + 0.00060 * fw)
            _add_fold(fw, border_env * is_front * 0.58)
        if is_back > 0.10:
            pop_w = _smoothstep(0.10, 0.70, is_back) * k_env
            mid_gap = 0.68 + 0.55 * _bell(z, 0.486, 0.044)
            p_main = (z - 0.428) * 2.0 * math.pi * 30.0 + ph * 0.35 + 0.95 * math.cos(phi * 2.0)
            p_sec = (z - 0.436) * 2.0 * math.pi * 15.0 + ph * 0.25 + 0.45 * math.sin(phi)
            p_fine = (z - 0.430) * 2.0 * math.pi * 48.0 - ph * 0.4
            f_pop = 0.65 * _nyco_pinch(p_main, 0.68) + 0.35 * math.sin(p_main + 0.5)
            f_sec = _nyco_pinch(p_sec, 0.74)
            dr_pop = pop_w * mid_gap * (-0.0005 + 0.0046 * f_pop + 0.0020 * f_sec + 0.0008 * math.sin(p_fine))
            dr += min(dr_pop, 0.0056)  # base is 0.0066 rear -> capped <= 12.2 mm (< 14.5 mm hard limit!)
            dz += pop_w * (-0.0020 * max(0.0, f_pop))
            _add_fold(0.70 * f_pop + 0.30 * f_sec, pop_w * 1.15)

    # Damp folds subtly beneath compact outer calf/ankle pocket footprint (Z=0.312..0.406)
    calf_pkt_damp = 1.0 - 0.70 * _bell(z, 0.359, 0.052) * _smoothstep(0.22, 0.78, is_outer)

    # 3. Mid/lower shin & calf crisp diagonal drapes (matching refs/front.jpg & back.jpg!)
    if 0.295 <= z <= 0.432:
        c_env = _bell(z, 0.362, 0.068)
        pc1 = 44.0 * z + 3.2 * math.sin(phi + 0.44) + ph
        pc2 = 68.0 * z - 2.6 * math.cos(phi * 2.0 - 0.25) + ph * 0.65
        fc1 = 0.65 * _nyco_pinch(pc1, 0.66) + 0.35 * math.sin(pc1 + 0.45)
        fc2 = _nyco_pinch(pc2, 0.72)
        dr += c_env * calf_pkt_damp * (0.0052 * fc1 + 0.0024 * fc2)
        dz += c_env * calf_pkt_damp * (-0.0018 * max(0.0, fc1))
        _add_fold(0.68 * fc1 + 0.32 * fc2, c_env * calf_pkt_damp * 1.10)

    # 4. Crisp stacked accordion blousing folds directly above boot collar (Z=0.219..0.345 m — rounded, NO black slits!)
    if collar_z + 0.001 <= z <= 0.348:
        a_env = _smoothstep(collar_z + 0.001, collar_z + 0.012, z) * _smoothstep(0.348, 0.292, z)
        tilt = (
            0.018 * math.sin(phi + 0.78 + ph * 0.48)
            + 0.011 * math.cos(2.0 * phi - 0.50 + ph * 0.32)
            + 0.004 * math.sin(3.0 * phi + ph * 0.6)
        )
        zp = z + tilt
        # 4 organic diagonal accordion ridges stacking right above Z=0.218 boot collar (zero sharp single-row pinch!)
        pa1 = (zp - collar_z) * 2.0 * math.pi * 28.0
        pa2 = (zp - (collar_z + 0.007)) * 2.0 * math.pi * 14.5 + 1.15 * math.cos(phi - ph * 0.55)
        pa3 = 3.0 * phi + 34.0 * z + ph
        fa1 = 0.62 * _nyco_pinch(pa1, 0.68) + 0.38 * math.sin(pa1 + 0.55)
        fa2 = _nyco_pinch(pa2, 0.74)
        fa3 = math.cos(pa3)
        fa_tot = 0.62 * fa1 + 0.26 * fa2 + 0.12 * fa3
        dr += a_env * (0.48 + 0.52 * calf_pkt_damp) * (0.0082 * fa_tot)
        dz += a_env * (-0.0026 * (0.5 + 0.5 * fa1) * (0.72 + 0.28 * is_front))
        _add_fold(fa_tot * 1.15, a_env * 1.12)

    dr = max(-0.0062, dr)
    return dr, dz, _clamp(trough, 0.0, 1.0), _clamp(crest, 0.0, 1.0)


def _sculpt_torso_offset(z: float, x: float, y: float, cy: float) -> tuple[float, float, float, float]:
    ang = math.atan2(y - cy, x)
    is_front = max(0.0, -math.sin(ang))
    is_back = max(0.0, math.sin(ang))
    is_side = abs(math.cos(ang))

    t_waist = _smoothstep(0.875, 0.902, z)
    base_off = (0.0086 + 0.0018 * is_back) * (1.0 - t_waist) + 0.0041 * t_waist

    f_env = 1.0 - _smoothstep(0.878, 0.896, z)
    fold = 0.0
    trough = 0.0
    crest = 0.0

    def _add_f(val: float, w: float) -> None:
        nonlocal trough, crest
        if val < 0.0:
            trough = max(trough, (-val) * w)
        else:
            crest = max(crest, val * w)

    # Sharp diagonal hip/groin tension whiskers (refs/front.jpg!)
    if is_front > 0.08:
        ax = abs(x)
        asym = 0.28 if x >= 0 else -0.22
        ph1 = (z - 0.728) * 74.0 - ax * 46.0 + asym
        ph2 = (z - 0.748) * 46.0 - ax * 28.0 + 1.15 - asym * 0.6
        ph3 = (z - 0.736) * 102.0 - ax * 60.0 + 0.4
        w1 = 0.76 * _nyco_pinch(ph1, 0.40) + 0.24 * math.sin(ph1 + 0.45)
        w2 = _nyco_pinch(ph2, 0.46)
        w3 = math.sin(ph3)
        mask_f = is_front * _bell(ax, 0.082, 0.110) * _bell(z, 0.805, 0.090)
        fold += f_env * mask_f * (0.0068 * w1 + 0.0032 * w2 + 0.0014 * w3)
        _add_f(0.72 * w1 + 0.28 * w2, f_env * mask_f * 1.48)

    # Crisp gluteal under-cheek & hamstring creases (refs/back.jpg!)
    if is_back > 0.16:
        asym_b = 0.22 if x >= 0 else -0.18
        g_env = _bell(z, 0.778, 0.074) * _smoothstep(0.010, 0.148, abs(x))
        gp1 = (z - 0.732) * 2.0 * math.pi * 27.0 - abs(x) * 15.0 + asym_b
        gp2 = (z - 0.742) * 2.0 * math.pi * 15.0 + abs(x) * 19.0
        gw1 = 0.74 * _nyco_pinch(gp1, 0.40) + 0.26 * math.sin(gp1 + 0.45)
        gw2 = _nyco_pinch(gp2, 0.48)
        fold += f_env * g_env * (0.0062 * gw1 + 0.0028 * gw2)
        _add_f(0.72 * gw1 + 0.28 * gw2, f_env * g_env * 1.42)

    side_w = _nyco_pinch((z - 0.735) * 48.0 + math.copysign(0.9, x), 0.46)
    fold += f_env * is_side * 0.0030 * side_w
    _add_f(side_w, f_env * is_side * 0.72)
    return base_off, max(-0.0062, fold), _clamp(trough, 0.0, 1.0), _clamp(crest, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Build Main Airtight Pure-Quad Manifold Y-Bifurcation Trousers Shell
# ---------------------------------------------------------------------------

def _build_main_pants_shell(
    full_bvh: BVHTree,
    left_bvh: BVHTree,
    right_bvh: BVHTree,
    crotch_z: float,
    boot_spec: dict,
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, dict]:
    m_side = 36  # 72 verts around torso ring: 0..35 Left (+X), 36..71 Right (-X)
    n_torso_ring = 2 * m_side
    g_quads = 4  # 4 underside crotch-gusset pure quads (zero crotch triangle/shelf!)
    n_leg_ring = m_side + (g_quads - 1)  # 39 verts per leg ring

    collar_z = boot_spec["collar_z"]
    c_l_x, c_l_y = boot_spec["collar_center_L"][0], boot_spec["collar_center_L"][1]
    in_rx, in_ry = boot_spec["collar_inner_rx"], boot_spec["collar_inner_ry"]

    z_top = 0.945
    z_split = max(crotch_z + 0.028, 0.745)
    torso_zs = [
        z_top, 0.932, 0.918, 0.904, 0.892,
        0.880, 0.868, 0.856, 0.844, 0.832, 0.820, 0.808,
        0.796, 0.784, 0.772, 0.760, z_split,
    ]
    torso_rings_raw: list[list[Vector]] = []
    torso_cys: list[float] = []
    for z in torso_zs:
        cy, pts = _sample_torso_ring_sym(full_bvh, z, m_side=m_side)
        torso_cys.append(cy)
        torso_rings_raw.append(pts)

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
                avg_xy = p * 0.52 + (pl + pr) * 0.17 + (pz_sum / max(1, cnt)) * 0.14
                nr.append(Vector((avg_xy.x, avg_xy.y, p.z)))
            new_rings.append(nr)
        torso_rings_raw = new_rings

    torso_rings: list[list[Vector]] = []
    torso_folds: list[list[tuple[float, float]]] = []
    for z, cy, ring in zip(torso_zs, torso_cys, torso_rings_raw):
        out_r: list[Vector] = []
        out_f: list[tuple[float, float]] = []
        for i in range(n_torso_ring):
            p = ring[i]
            v = Vector((p.x, p.y - cy, 0.0))
            d = v / max(1e-6, v.length)
            base_off, fold_dr, tr_v, cr_v = _sculpt_torso_offset(z, p.x, p.y, cy)
            off = max(0.0041, base_off + fold_dr)
            np_pt = Vector((p.x + d.x * off, p.y + d.y * off, z))
            if i in (0, m_side - 1):
                np_pt.x = max(0.0052, np_pt.x)
            elif i in (m_side, n_torso_ring - 1):
                np_pt.x = min(-0.0052, np_pt.x)
            out_r.append(np_pt)
            out_f.append((tr_v, cr_v))
        torso_rings.append(out_r)
        torso_folds.append(out_f)

    bot = torso_rings[-1]
    front_l, front_r = bot[0], bot[-1]
    back_l, back_r = bot[m_side - 1], bot[m_side]
    crotch_floor_z = crotch_z - 0.014

    mid_l_c: list[Vector] = []
    mid_r_c: list[Vector] = []
    for g in range(1, g_quads):
        t = g / g_quads
        y = front_l.y * (1.0 - t) + back_l.y * t
        dip = math.sin(math.pi * t)
        z = (front_l.z * (1.0 - t) + back_l.z * t) * (1.0 - dip) + crotch_floor_z * dip
        x_l = max(0.0072, (front_l.x * (1.0 - t) + back_l.x * t))
        mid_l_c.append(Vector((x_l, y, z)))
        mid_r_c.append(Vector((-x_l, y, z)))

    # High-density Z rings: ~10-12 mm thigh, ~7-9 mm knee/popliteal, ~4.5-5 mm blousing & boot tuck
    leg_zs = [
        round(z, 4) for z in (
            [z_split - 0.032 - i * 0.013 for i in range(int((z_split - 0.032 - 0.560) / 0.013) + 1)]
            + [0.552, 0.542, 0.532, 0.522, 0.512, 0.502, 0.492, 0.482, 0.472, 0.462, 0.452, 0.442, 0.432, 0.422, 0.412]
            + [0.400, 0.388, 0.376, 0.365, 0.354, 0.344, 0.334, 0.325, 0.317, 0.309, 0.301, 0.293, 0.285, 0.278, 0.271, 0.264, 0.257, 0.250, 0.244, 0.238, 0.232, 0.226, 0.220, 0.215, 0.210, 0.204, 0.198, 0.191, 0.185]
        )
    ]
    # Ensure strictly descending unique Z values
    leg_zs = sorted(set(leg_zs), reverse=True)
    # Keep top leg transition ring directly below crotch bifurcation (~0.717 m)
    leg_zs = [z for z in leg_zs if z <= crotch_floor_z + 0.018]

    n_ang = 72
    cx_list, cy_list, rad_table = [], [], []
    xg, yg = 0.095, 0.008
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
                clr = _radial_clearance_leg(z, phi_l, is_left=is_left, collar_z=collar_z)
                dr_f, dz_f, tr_v, cr_v = _sculpt_leg_folds(z, phi_l, is_left=is_left, collar_z=collar_z)
                floor_clr = 0.0018 if z < collar_z - 0.002 else 0.0040
                r_tot = base_r + max(floor_clr, clr + dr_f)
                px_l = cx + math.cos(phi_l) * r_tot
                py = cy + math.sin(phi_l) * r_tot
                pz = z + dz_f
                # Align tucked ankle cuff (Z <= collar_z + 0.012) cleanly inside 08_combat_boots inner collar!
                if z < collar_z + 0.014:
                    t_aft = _smoothstep(collar_z + 0.014, collar_z - 0.012, z)
                    target_x = c_l_x + (px_l - cx)
                    target_y = c_l_y + (py - cy)
                    px_l = px_l * (1.0 - t_aft) + target_x * t_aft
                    py = py * (1.0 - t_aft) + target_y * t_aft
                    # Clamp tapered cuff strictly inside boot padded collar cavity (with >= 1.8 mm margin!)
                    if z <= collar_z + 0.001:
                        max_rx = in_rx - 0.0018
                        max_ry = in_ry - 0.0018
                        dx_c = px_l - c_l_x
                        dy_c = py - c_l_y
                        ell = math.sqrt((dx_c / max_rx) ** 2 + (dy_c / max_ry) ** 2)
                        if ell > 1.0:
                            scale_in = 1.0 - (1.0 - 1.0 / ell) * _smoothstep(collar_z + 0.002, collar_z - 0.008, z)
                            px_l = c_l_x + dx_c * scale_in
                            py = c_l_y + dy_c * scale_in
                px_l = max(0.010 if z > 0.65 else 0.022, px_l)
                if ri < 3:
                    t_blend = (ri + 1) / 4.0
                    pz = leg_top_l[vi].z * (1.0 - t_blend) + pz * t_blend
                    if vi >= m_side:
                        px_l = max(0.009, leg_top_l[vi].x * (1.0 - t_blend) + px_l * t_blend)
                ring_pts.append(Vector((px_l * sign_x, py, pz)))
                ring_f.append((tr_v, cr_v))
            rings.append(ring_pts)
            folds.append(ring_f)
        return rings, folds

    leg_rings_l, leg_folds_l = _build_leg_rings(is_left=True)
    leg_rings_r, leg_folds_r = _build_leg_rings(is_left=False)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    wear_layer = bm.verts.layers.float_color.new("pants_wear")

    def _calc_wear(p: Vector, trough: float = 0.0, crest: float = 0.0) -> tuple[float, float, float, float]:
        # R = rich mottled earth/mud/concrete wear concentrated on knees, lower shins, cuffs & seat!
        # G = deep crevice AO synced 1:1 to sculpted fold troughs [0.34..1.05]
        # B = worn olive-slate fold-ridge fade [0..1]
        z = p.z
        m1 = 0.5 + 0.5 * math.sin(p.x * 49.0 + p.z * 33.0 + 0.9 * math.cos(p.y * 43.0))
        m2 = 0.5 + 0.5 * math.cos(p.y * 67.0 - p.z * 57.0 + 0.8 * math.sin(p.x * 61.0))
        m3 = 0.5 + 0.5 * math.sin(p.x * 19.0 - p.z * 23.0 + 1.4 * math.sin(p.y * 29.0))
        # High-contrast patchy mottle (leaves clean dark olive-charcoal fabric showing between mud streaks!)
        raw_m = _clamp(0.42 * m1 + 0.32 * m2 + 0.26 * m3, 0.0, 1.0)
        mottle = _clamp((raw_m - 0.22) * 1.45, 0.08, 1.08)

        # Front knees (mud-smudged around Crye kneepads in refs/front.jpg!)
        knee_mud = 0.88 * _gauss(z, 0.480, 0.072) * _smoothstep(0.015, -0.048, p.y)
        # Lower shins, accordion blousing & cuffs (heavy dried mud Front + Back in refs/front & back!)
        shin_mud = 0.94 * _smoothstep(0.405, 0.220, z) * (0.76 + 0.24 * _smoothstep(0.06, -0.05, p.y))
        # Light localized thigh dust smears (keep thighs primarily dark olive-charcoal!)
        thigh_mud = (0.20 if p.x > 0 else 0.14) * _gauss(z, 0.610, 0.085) * (0.68 + 0.32 * _smoothstep(0.05, -0.05, p.y))
        # Seat / glute dust & ground-kneeling grime (refs/back.jpg!)
        seat_mud = 0.36 * _gauss(z, 0.775, 0.075) * _smoothstep(0.020, 0.100, p.y)
        mud = _clamp(
            (knee_mud + shin_mud + thigh_mud + seat_mud) * mottle
            + 0.12 * crest * _smoothstep(0.86, 0.22, z),
            0.0,
            0.96,
        )

        ao = 1.04
        ao -= 0.34 * _gauss(z, crotch_z + 0.015, 0.058) * _smoothstep(0.095, 0.008, abs(p.x))
        ao -= 0.22 * _smoothstep(0.885, 0.935, z)
        # Deep sculpted fold-trough AO (groin whiskers, thigh creases, popliteal, accordion blouse!)
        ao -= 0.30 * trough
        ao -= 0.16 * _smoothstep(collar_z + 0.032, collar_z - 0.012, z)
        ao += 0.08 * crest
        ao = _clamp(ao, 0.56, 1.06)

        ridge = _clamp(
            crest * (0.72 + 0.28 * m1)
            + 0.12 * _gauss(z, 0.48, 0.070) * _smoothstep(0.0, -0.048, p.y),
            0.0,
            0.95,
        )
        return (mud, ao, ridge, 1.0)

    def _add_v(pos: Vector, fold_pair: tuple[float, float] = (0.0, 0.0)) -> bmesh.types.BMVert:
        v = bm.verts.new(pos)
        v[wear_layer] = _calc_wear(pos, fold_pair[0], fold_pair[1])
        return v

    hidden_cap_verts: set[bmesh.types.BMVert] = set()

    bm_torso = [[_add_v(p, fp) for p, fp in zip(r, rf)] for r, rf in zip(torso_rings, torso_folds)]
    waist_lip_1 = [_add_v(Vector((p.x * 0.978, p.y * 0.976, p.z + 0.0022))) for p in torso_rings[0]]
    waist_lip_2 = [_add_v(Vector((p.x * 0.952, p.y * 0.948, p.z - 0.022))) for p in torso_rings[0]]
    waist_center = _add_v(Vector((0.0, torso_cys[0], torso_zs[0] - 0.022)))
    hidden_cap_verts.update(waist_lip_1)
    hidden_cap_verts.update(waist_lip_2)
    hidden_cap_verts.add(waist_center)

    for r0, r1 in zip(bm_torso[:-1], bm_torso[1:]):
        for i in range(n_torso_ring):
            ni = (i + 1) % n_torso_ring
            bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
    for i in range(n_torso_ring):
        ni = (i + 1) % n_torso_ring
        bm.faces.new((waist_lip_1[i], waist_lip_1[ni], bm_torso[0][ni], bm_torso[0][i]))
        bm.faces.new((waist_lip_2[i], waist_lip_2[ni], waist_lip_1[ni], waist_lip_1[i]))
        bm.faces.new((waist_center, waist_lip_2[ni], waist_lip_2[i]))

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
        last_pts = rings_pts[-1]
        ccx = sum(p.x for p in last_pts) / n_leg_ring
        ccy = sum(p.y for p in last_pts) / n_leg_ring
        ccz = sum(p.z for p in last_pts) / n_leg_ring
        lip1 = [_add_v(Vector((ccx + (p.x - ccx) * 0.92, ccy + (p.y - ccy) * 0.92, p.z - 0.0018)), (0.88, 0.0)) for p in last_pts]
        lip2 = [_add_v(Vector((ccx + (p.x - ccx) * 0.84, ccy + (p.y - ccy) * 0.84, p.z + 0.014)), (0.95, 0.0)) for p in last_pts]
        cap_c = _add_v(Vector((ccx, ccy, ccz + 0.014)), (1.0, 0.0))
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

    # Local 4-pass Laplacian smooth at crotch bifurcation so quads stay velvety-clean
    bm.verts.ensure_lookup_table()
    crotch_region = [
        v for v in bm.verts
        if v not in hidden_cap_verts and abs(v.co.x) < 0.068 and crotch_z - 0.032 < v.co.z < crotch_z + 0.072
    ]
    for _ in range(4):
        new_pos = {}
        for v in crotch_region:
            nbs = [e.other_vert(v).co for e in v.link_edges]
            if nbs:
                avg = sum(nbs, Vector((0.0, 0.0, 0.0))) / len(nbs)
                new_pos[v] = v.co.lerp(avg, 0.40)
        for v, np_v in new_pos.items():
            v.co = np_v

    # Smooth pinched single-strip fold valleys gently on legs (Z=0.220..0.560) so zero black slits appear!
    leg_smooth_region = [
        v for v in bm.verts
        if v not in hidden_cap_verts and 0.218 < v.co.z < 0.565
    ]
    for _ in range(2):
        new_pos_l = {}
        for v in leg_smooth_region:
            nbs = [e.other_vert(v).co for e in v.link_edges]
            if nbs:
                avg = sum(nbs, Vector((0.0, 0.0, 0.0))) / len(nbs)
                new_pos_l[v] = v.co.lerp(avg, 0.34)
        for v, np_v in new_pos_l.items():
            v.co = np_v

    # Guarantee zero Clara_BaseBody skin poke-through on every exterior vertex
    pushed = 0
    for v in bm.verts:
        if v in hidden_cap_verts or v.co.z >= z_top + 0.001:
            continue
        loc, nrm, _idx, _dist = full_bvh.find_nearest(v.co)
        if loc is None or nrm is None:
            continue
        signed = (v.co - loc).dot(nrm)
        if signed < -0.010:
            continue
        min_clr = 0.0018 if v.co.z < collar_z - 0.002 else (0.0040 if v.co.z > 0.890 else 0.0044)
        if signed < min_clr:
            v.co = loc + nrm.normalized() * min_clr
            pushed += 1
    print(f"[pants] MainShell BVH clearance guard nudged {pushed} exterior verts (skipped {len(hidden_cap_verts)} hidden cap verts)")

    # Continuous native tiled UV0 (0.18 m tile -> 3.75 mm micro-ripstop, ZERO horizontal thigh jump!).
    # Split cleanly at X=0 midline (hidden under Pants_Fly_Placket front & Pants_Rear_RiseSeam back).
    for f in bm.faces:
        fc = f.calc_center_median()
        side_sign = 1.0 if fc.x >= 0.0 else -1.0
        cx_uv = 0.112 * side_sign
        cy_uv = 0.008
        angles = [math.atan2(lp.vert.co.y - cy_uv, (lp.vert.co.x - cx_uv) * side_sign) for lp in f.loops]
        a_ref = angles[0]
        for lp, a in zip(f.loops, angles):
            au = a_ref + _wrap_angle(a - a_ref)
            lp[uv_layer].uv = ((au * 0.072) / WORLD_TILE_M, (lp.vert.co.z - 0.18) / WORLD_TILE_M)

    mesh = bpy.data.meshes.new("Pants_MainShell")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Pants_MainShell", mesh)
    col.objects.link(obj)
    cu.apply_smooth_by_angle(obj, angle_deg=48.0, weighted_normal=True)

    meta_info = {
        "z_top": z_top,
        "z_split": z_split,
        "crotch_base_body_min_z_m": round(crotch_z, 4),
        "crotch_pants_underside_z_m": round(crotch_floor_z, 4),
        "leg_zs": leg_zs,
        "cx_list": cx_list,
        "cy_list": cy_list,
    }
    return obj, meta_info


# ---------------------------------------------------------------------------
# Surface-Conforming Garment Detail Helpers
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
    nr = len(outer_pts_grid)
    nc = len(outer_pts_grid[0])
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    wear_layer = bm.verts.layers.float_color.new("pants_wear")
    top_v, bot_v = [], []
    for r in range(nr):
        tr, br = [], []
        for c in range(nc):
            p = outer_pts_grid[r][c]
            n = nrms_grid[r][c].normalized()
            th = thickness_grid[r][c]
            tr.append(bm.verts.new(p + n * th))
            br.append(bm.verts.new(p - n * embed_m))
        top_v.append(tr)
        bot_v.append(br)

    for r in range(nr - 1):
        for c in range(nc - 1):
            bm.faces.new((top_v[r][c], top_v[r][c + 1], top_v[r + 1][c + 1], top_v[r + 1][c]))
            bm.faces.new((bot_v[r][c + 1], bot_v[r][c], bot_v[r + 1][c], bot_v[r + 1][c + 1]))
    for c in range(nc - 1):
        bm.faces.new((top_v[0][c + 1], top_v[0][c], bot_v[0][c], bot_v[0][c + 1]))
        bm.faces.new((top_v[-1][c], top_v[-1][c + 1], bot_v[-1][c + 1], bot_v[-1][c]))
    for r in range(nr - 1):
        bm.faces.new((top_v[r][0], top_v[r + 1][0], bot_v[r + 1][0], bot_v[r][0]))
        bm.faces.new((top_v[r + 1][-1], top_v[r][-1], bot_v[r][-1], bot_v[r + 1][-1]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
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
            mp1 = 0.5 + 0.5 * math.sin(p.x * 39.0 + p.z * 31.0 + p.y * 25.0)
            mp2 = 0.5 + 0.5 * math.cos(p.z * 53.0 - p.x * 45.0)
            rim_dust = 0.62 * _smoothstep(0.65, 0.0, vr) if p.z < 0.44 else 0.34 * _smoothstep(0.45, 0.0, vr)
            edge_dust = 0.28 * _smoothstep(0.60, 1.0, uc)
            mud = _clamp((rim_dust + edge_dust + 0.16 * mp1) * (0.65 + 0.52 * mp2), 0.0, 0.90)
            ao = _clamp(0.99 - 0.18 * _smoothstep(0.70, 1.0, uc) - 0.15 * _smoothstep(0.24, 0.0, vr), 0.70, 1.03)
            ridge = _clamp(0.32 * _smoothstep(0.65, 1.0, uc) * mp1 + 0.22 * _smoothstep(0.18, 0.0, vr) * mp2, 0.0, 0.76)
            uv_val = (u_len[c] / tile_m, v_len[r] / tile_m)
            pos_to_uv[top_v[r][c]] = uv_val
            pos_to_uv[bot_v[r][c]] = uv_val
            top_v[r][c][wear_layer] = (mud, ao, ridge, 1.0)
            bot_v[r][c][wear_layer] = (mud * 0.65, max(0.60, ao - 0.18), 0.0, 1.0)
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
    offset_m: float = 0.0018,
    stitch_len: float = 0.0050,
    gap_len: float = 0.0030,
    thread_r: float = 0.00072,
    col: bpy.types.Collection | None = None,
    mat: bpy.types.Material | None = None,
) -> bpy.types.Object:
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
        q0, _n0 = _snap_to_bvh(bvh, sample(s), offset_m)
        q1, _n1 = _snap_to_bvh(bvh, sample(s + stitch_len), offset_m)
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
    width: float = 0.0052,
    thickness: float = 0.0013,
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


def _init_wear_attr(obj: bpy.types.Object, mud: float = 0.14, ao: float = 0.90) -> None:
    bm_w = bmesh.new()
    bm_w.from_mesh(obj.data)
    wl = bm_w.verts.layers.float_color.get("pants_wear") or bm_w.verts.layers.float_color.new("pants_wear")
    for v in bm_w.verts:
        v[wl] = (mud, ao, 0.0, 1.0)
    bm_w.to_mesh(obj.data)
    bm_w.free()


# ---------------------------------------------------------------------------
# Pockets, Waistband, Fly, Rear Seat & Seams
# ---------------------------------------------------------------------------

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
    z_tilt: float = 0.0,
) -> list[bpy.types.Object]:
    created: list[bpy.types.Object] = []
    sign_x = 1.0 if is_left else -1.0
    nc, nr = 15, 11

    pts_g, nrm_g, th_g = [], [], []
    for r in range(nr):
        vr = r / (nr - 1)
        row_p, row_n, row_t = [], [], []
        for c in range(nc):
            uc = (c / (nc - 1)) * 2.0 - 1.0
            phi = phi_center + uc * phi_half_span
            z = (z_bot + vr * (z_top - z_bot)) + uc * z_tilt
            cx, cy = leg_center_fn(z)
            d_dir = Vector((math.cos(phi) * sign_x, math.sin(phi), 0.0))
            orig = Vector((cx * sign_x, cy, z))
            hit_loc, hit_nrm, _, _ = pants_bvh.ray_cast(orig + d_dir * 0.25, -d_dir, 0.28)
            if hit_loc is None:
                hit_loc, hit_nrm = _snap_to_bvh(pants_bvh, orig + d_dir * 0.08, 0.0)
            p = hit_loc
            n = hit_nrm.normalized()

            edge_u = 1.0 - abs(uc)
            side_prof = _smoothstep(0.0, 0.085, edge_u)
            bot_prof = _smoothstep(0.0, 0.10, vr)
            top_taper = 1.0 - 0.12 * _smoothstep(0.78, 1.0, vr)
            bulge = 1.0 + 0.04 * _bell(vr, 0.35, 0.38)
            gusset_wall = 0.14 * _gauss(abs(uc), 0.90, 0.045) * bot_prof
            if has_center_pleat:
                pleat = (
                    -0.30 * _gauss(uc, 0.0, 0.075)
                    + 0.10 * _gauss(abs(uc), 0.17, 0.06)
                ) * _smoothstep(0.0, 0.14, vr) * _smoothstep(1.0, 0.85, vr)
            else:
                pleat = -0.12 * _gauss(abs(uc), 0.62, 0.06) * _smoothstep(0.05, 0.18, vr) * _smoothstep(0.95, 0.82, vr)
            th = depth_m * (side_prof * (0.48 + 0.52 * bot_prof) * top_taper * bulge + gusset_wall + pleat)
            th = max(0.0016 * (side_prof * 0.5 + 0.5), th)
            row_p.append(p)
            row_n.append(n)
            row_t.append(th)
        pts_g.append(row_p)
        nrm_g.append(row_n)
        th_g.append(row_t)

    # Bridge pocket baseline cleanly over underlying fabric folds (zero dent!)
    for c in range(nc):
        p_bot = pts_g[0][c]
        p_top = pts_g[-1][c]
        n_avg = (nrm_g[0][c] + nrm_g[-1][c]).normalized()
        for r in range(1, nr - 1):
            vr = r / (nr - 1)
            lin = p_bot.lerp(p_top, vr)
            if (pts_g[r][c] - lin).dot(n_avg) < 0.0:
                pts_g[r][c] = lin
                nrm_g[r][c] = n_avg

    body = _create_surface_panel_solid(f"{name}_Body", pts_g, nrm_g, th_g, embed_m=0.0020, col=col, mat=mat_body)
    created.append(body)

    fnc, fnr = 15, 6
    fp_g, fn_g, ft_g = [], [], []
    flap_top_z = z_top + 0.0055
    flap_bot_z = z_top - flap_h
    top_env_th = [
        depth_m * (_smoothstep(0.0, 0.085, 1.0 - abs((c / (fnc - 1)) * 2.0 - 1.0)) * 0.90 + 0.10)
        for c in range(fnc)
    ]

    for r in range(fnr):
        vr = r / (fnr - 1)
        row_p, row_n, row_t = [], [], []
        for c in range(fnc):
            uc = (c / (fnc - 1)) * 2.0 - 1.0
            corner_cut = 0.0065 * _smoothstep(0.74, 1.0, abs(uc)) * (1.0 - vr)
            phi = phi_center + uc * (phi_half_span * 1.035)
            z = (flap_bot_z + vr * (flap_top_z - flap_bot_z)) + corner_cut + uc * z_tilt
            cx, cy = leg_center_fn(z)
            d_dir = Vector((math.cos(phi) * sign_x, math.sin(phi), 0.0))
            orig = Vector((cx * sign_x, cy, z))
            hl_p, hn_p, _, _ = pants_bvh.ray_cast(orig + d_dir * 0.25, -d_dir, 0.28)
            if hl_p is None:
                hl_p, hn_p = _snap_to_bvh(pants_bvh, orig + d_dir * 0.08, 0.0)
            p, n = hl_p, hn_p.normalized()
            hinge_seal = 1.0 - _smoothstep(0.60, 1.0, vr) * 0.52
            lift_over_body = (top_env_th[c] * 0.94 + 0.0014) * hinge_seal + 0.0010
            edge_u = _smoothstep(0.0, 0.08, 1.0 - abs(uc))
            edge_v = _smoothstep(0.0, 0.18, vr) * _smoothstep(0.0, 0.16, 1.0 - vr)
            snap_bump = 0.0006 * _gauss(uc, 0.0, 0.10) * _gauss(vr, 0.28, 0.16)
            row_p.append(p + n * lift_over_body)
            row_n.append(n)
            row_t.append(0.0019 + 0.0010 * (0.45 + 0.55 * edge_u) * (0.55 + 0.45 * edge_v) + snap_bump)
        fp_g.append(row_p)
        fn_g.append(row_n)
        ft_g.append(row_t)

    flap = _create_surface_panel_solid(f"{name}_Flap", fp_g, fn_g, ft_g, embed_m=0.0065, col=col, mat=mat_flap)
    created.append(flap)

    flap_bvh = _build_world_bvh(flap)
    stitch_pts = (
        [fp_g[1][c] + fn_g[1][c] * ft_g[1][c] for c in range(1, fnc - 1)]
        + [fp_g[r][-2] + fn_g[r][-2] * ft_g[r][-2] for r in range(2, fnr - 1)]
        + [fp_g[-2][c] + fn_g[-2][c] * ft_g[-2][c] for c in range(fnc - 2, 0, -1)]
        + [fp_g[r][1] + fn_g[r][1] * ft_g[r][1] for r in range(fnr - 2, 0, -1)]
    )
    created.append(_create_bvh_stitch_line(f"{name}_FlapStitch", stitch_pts, flap_bvh, offset_m=0.00045, col=col, mat=mat_stitch))

    body_bvh2 = _build_world_bvh(body)
    edge_l = [pts_g[r][2] + nrm_g[r][2] * th_g[r][2] for r in range(nr)]
    edge_r = [pts_g[r][-3] + nrm_g[r][-3] * th_g[r][-3] for r in range(nr)]
    created.append(_create_bvh_stitch_line(f"{name}_BodyStitchL", edge_l, body_bvh2, offset_m=0.00045, col=col, mat=mat_stitch))
    created.append(_create_bvh_stitch_line(f"{name}_BodyStitchR", edge_r, body_bvh2, offset_m=0.00045, col=col, mat=mat_stitch))
    return created


def _build_right_thigh_retention_straps(
    pants_bvh: BVHTree,
    leg_center_fn,
    col: bpy.types.Collection,
    mat_web: bpy.types.Material,
    mat_buckle: bpy.types.Material,
    mat_hw: bpy.types.Material,
    mat_stitch: bpy.types.Material,
) -> list[bpy.types.Object]:
    """Build 2 horizontal dark retention straps w/ curved matte-black Fastex side-release buckles on RIGHT (-X) thigh.

    Matches refs/front.jpg & three_quarter.jpg strictly:
      - Upper strap: Z = 0.722..0.750 m (center 0.736 m, width 28 mm)
      - Lower strap: Z = 0.642..0.670 m (center 0.656 m, width 28 mm)
      - Curved Fastex buckles sit front-facing on Character RIGHT (-X) thigh!
      - Tri-glide keeper adjuster sits neatly on outer right flank.
    """
    created: list[bpy.types.Object] = []
    n_seg = 64

    # Build a RIGHT-only (-X) thigh BVH so strap rays NEVER hit the LEFT (+X) thigh!
    bm_r = bmesh.new()
    main = bpy.data.objects["Pants_MainShell"]
    bm_r.from_mesh(main.data)
    bm_r.transform(main.matrix_world)
    bm_r.normal_update()
    drop = [f for f in bm_r.faces if f.calc_center_median().x > 0.002 or f.calc_center_median().z < 0.56 or f.calc_center_median().z > 0.84]
    if drop:
        bmesh.ops.delete(bm_r, geom=drop, context="FACES")
    right_pants_bvh = BVHTree.FromBMesh(bm_r)
    bm_r.free()

    # On RIGHT leg (-X), outward is -X (angle pi) and front (-Y) is -pi/2.
    # Placed strictly below Clara_BaseBody crotch_z=0.7207 m (gap >= 10 mm clear of inner-thigh join!)
    # and well above kneepad top Z~0.555 m, matching refs/front.jpg & three_quarter.jpg!
    strap_defs = [
        ("Upper", 0.696, -math.pi * 0.5 - math.radians(10.0)),
        ("Lower", 0.622, -math.pi * 0.5 - math.radians(10.0)),
    ]

    for tag, z_c, buckle_ang in strap_defs:
        cx_l, cy = leg_center_fn(z_c)
        cx = -cx_l  # Character RIGHT is -X
        width = 0.027
        thick = 0.0030
        hw = width * 0.5

        # Closed continuous chamfered nylon webbing band hugging right_pants_bvh seamlessly!
        ring_pts = []
        ring_nrms = []
        for k in range(n_seg):
            ang = buckle_ang + (2.0 * math.pi * k) / n_seg
            d = Vector((math.cos(ang), math.sin(ang), 0.0))
            orig = Vector((cx, cy, z_c))
            hl, hn, _, _ = right_pants_bvh.ray_cast(orig + d * 0.25, -d, 0.28)
            if hl is None:
                hl, hn = _snap_to_bvh(right_pants_bvh, orig + d * 0.075, 0.0)
            n = hn.normalized()
            n_h = Vector((n.x, n.y, n.z * 0.20)).normalized()
            ring_pts.append(hl + n_h * 0.0004)
            ring_nrms.append(n_h)

        # Light azimuthal smoothing (prevents strap pinching into sharp cloth V-trough!)
        for _ in range(3):
            smoothed = []
            for k in range(n_seg):
                p = ring_pts[k]
                pl = ring_pts[(k - 1) % n_seg]
                pr = ring_pts[(k + 1) % n_seg]
                cand = p * 0.50 + (pl + pr) * 0.25
                sl, sn, _, _ = right_pants_bvh.find_nearest(cand)
                if sl is not None and (cand - sl).dot(sn) < 0.0005:
                    cand = sl + sn.normalized() * 0.0006
                smoothed.append(cand)
            ring_pts = smoothed

        bm = bmesh.new()
        uv_l = bm.loops.layers.uv.new("UVMap")
        ch = 0.0007
        prof = [
            (-hw + ch, 0.0), (hw - ch, 0.0),
            (hw, ch), (hw, thick - ch),
            (hw - ch, thick), (-hw + ch, thick),
            (-hw, thick - ch), (-hw, ch),
        ]
        n_prof = len(prof)
        bm_rings = []
        cum_len = [0.0]
        for k in range(1, n_seg + 1):
            cum_len.append(cum_len[-1] + (ring_pts[k % n_seg] - ring_pts[k - 1]).length)
        for k in range(n_seg):
            p = ring_pts[k]
            n = ring_nrms[k]
            up = Vector((0.0, 0.0, 1.0))
            bm_rings.append([bm.verts.new(p + up * u + n * v) for (u, v) in prof])
        for k in range(n_seg):
            nk = (k + 1) % n_seg
            u0 = cum_len[k] / 0.16
            u1 = cum_len[k + 1] / 0.16
            for j in range(n_prof):
                nj = (j + 1) % n_prof
                f = bm.faces.new((bm_rings[k][j], bm_rings[nk][j], bm_rings[nk][nj], bm_rings[k][nj]))
                v0 = j / n_prof
                v1 = (j + 1) / n_prof
                for lp, uv_pt in zip(f.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                    lp[uv_l].uv = uv_pt
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(f"Pants_ThighStrap_R_{tag}")
        bm.to_mesh(mesh)
        bm.free()
        strap_obj = bpy.data.objects.new(f"Pants_ThighStrap_R_{tag}", mesh)
        col.objects.link(strap_obj)
        strap_obj.data.materials.append(mat_web)
        cu.apply_smooth_by_angle(strap_obj, angle_deg=42.0, weighted_normal=True)
        created.append(strap_obj)

        # Curved matte-black Fastex side-release buckle conforming to right thigh curvature
        def _sample_strap_surf(d_ang: float) -> tuple[Vector, Vector, Vector]:
            ang = buckle_ang + d_ang
            d = Vector((math.cos(ang), math.sin(ang), 0.0))
            hl, hn, _, _ = right_pants_bvh.ray_cast(Vector((cx, cy, z_c)) + d * 0.25, -d, 0.28)
            if hl is None:
                hl, hn = _snap_to_bvh(right_pants_bvh, Vector((cx, cy, z_c)) + d * 0.075, 0.0)
            n = Vector((hn.x, hn.y, hn.z * 0.15)).normalized()
            tang = Vector((-math.sin(ang), math.cos(ang), 0.0)).normalized()
            return hl + n * (thick - 0.0005), n, tang

        b_center, b_nrm, b_tang = _sample_strap_surf(0.0)
        b_up = Vector((0.0, 0.0, 1.0))
        if b_tang.x < 0:
            b_tang = -b_tang
        r_curv = max(0.068, (Vector((b_center.x - cx, b_center.y - cy, 0.0))).length)

        def _curved_box(bm_b: bmesh.types.BMesh, u0: float, u1: float, v0: float, v1: float, n0: float, n1: float, seg_u: int = 4) -> None:
            rings = []
            for iu in range(seg_u + 1):
                tu = iu / seg_u
                s_u = u0 + tu * (u1 - u0)
                d_ang = s_u / r_curv
                ca, sa = math.cos(d_ang), math.sin(d_ang)
                n_loc = Vector((b_nrm.x * ca - b_nrm.y * sa, b_nrm.x * sa + b_nrm.y * ca, 0.0)).normalized()
                p_loc = Vector((cx, cy, z_c)) + n_loc * r_curv
                rings.append([
                    bm_b.verts.new(p_loc + b_up * v0 + n_loc * n0),
                    bm_b.verts.new(p_loc + b_up * v1 + n_loc * n0),
                    bm_b.verts.new(p_loc + b_up * v1 + n_loc * n1),
                    bm_b.verts.new(p_loc + b_up * v0 + n_loc * n1),
                ])
            for i in range(seg_u):
                a, b_r = rings[i], rings[i + 1]
                for j in range(4):
                    nj = (j + 1) % 4
                    bm_b.faces.new((a[j], b_r[j], b_r[nj], a[nj]))
            bm_b.faces.new(list(reversed(rings[0])))
            bm_b.faces.new(rings[-1])

        # Disjoint watertight beveled sub-shells (0 non-manifold edges, real Fastex release cutouts!)
        bm_bk = bmesh.new()
        _curved_box(bm_bk, -0.0285, 0.0028, -0.0172, 0.0172, -0.0012, 0.0020, seg_u=4)     # female back plate
        _curved_box(bm_bk, -0.0285, 0.0028, 0.0112, 0.0180, 0.0023, 0.0086, seg_u=4)      # female upper rail
        _curved_box(bm_bk, -0.0285, 0.0028, -0.0180, -0.0112, 0.0023, 0.0086, seg_u=4)    # female lower rail
        _curved_box(bm_bk, -0.0285, -0.0065, -0.0108, 0.0108, 0.0056, 0.0089, seg_u=3)    # shrouded face bridge
        _curved_box(bm_bk, -0.0295, -0.0228, -0.0170, 0.0170, -0.0008, 0.0085, seg_u=2)   # left webbing end-bar
        _curved_box(bm_bk, -0.0060, 0.0028, -0.0030, 0.0030, 0.0023, 0.0076, seg_u=2)     # center guide rib
        _curved_box(bm_bk, 0.0046, 0.0285, -0.0172, 0.0172, -0.0012, 0.0022, seg_u=4)     # male base spine
        _curved_box(bm_bk, 0.0150, 0.0285, -0.0178, 0.0178, 0.0025, 0.0084, seg_u=2)      # male body collar
        _curved_box(bm_bk, 0.0034, 0.0145, 0.0098, 0.0175, 0.0025, 0.0082, seg_u=2)       # upper release prong
        _curved_box(bm_bk, 0.0034, 0.0145, -0.0175, -0.0098, 0.0025, 0.0082, seg_u=2)     # lower release prong
        _curved_box(bm_bk, 0.0228, 0.0295, -0.0168, 0.0168, -0.0005, 0.0085, seg_u=2)     # right webbing end-bar

        bmesh.ops.bevel(bm_bk, geom=list(bm_bk.edges), offset=0.0007, segments=1, affect="EDGES", clamp_overlap=True)
        bmesh.ops.recalc_face_normals(bm_bk, faces=bm_bk.faces)
        _assign_world_box_uv(bm_bk, tile_m=0.08)
        m_bk = bpy.data.meshes.new(f"Pants_ThighBuckle_R_{tag}")
        bm_bk.to_mesh(m_bk)
        bm_bk.free()
        bk_obj = bpy.data.objects.new(f"Pants_ThighBuckle_R_{tag}", m_bk)
        col.objects.link(bk_obj)
        bk_obj.data.materials.append(mat_buckle)
        cu.apply_smooth_by_angle(bk_obj, angle_deg=38.0, weighted_normal=True)
        created.append(bk_obj)

        for ltag, d_ang, w_loop, mat_loop in (
            ("Keeper", math.radians(-28.0), 0.010, mat_web),
            ("TriGlide", math.radians(-78.0), 0.014, mat_hw),
        ):
            ang = buckle_ang + d_ang
            d = Vector((math.cos(ang), math.sin(ang), 0.0))
            hl, hn, _, _ = right_pants_bvh.ray_cast(Vector((cx, cy, z_c)) + d * 0.25, -d, 0.28)
            if hl is None:
                continue
            n_l = Vector((hn.x, hn.y, hn.z * 0.15)).normalized()
            t_l = Vector((-math.sin(ang), math.cos(ang), 0.0)).normalized()
            bm_loop = bmesh.new()
            m_k = Matrix.Translation(hl + n_l * (thick * 0.55)) @ Matrix((
                (t_l.x, n_l.x, 0.0, 0.0),
                (t_l.y, n_l.y, 0.0, 0.0),
                (0.0,   0.0,   1.0, 0.0),
                (0.0,   0.0,   0.0, 1.0),
            ))
            bmesh.ops.create_cube(
                bm_loop, size=1.0,
                matrix=m_k @ Matrix.Diagonal((w_loop, thick + 0.0044, width + 0.0046, 1.0)),
            )
            bmesh.ops.bevel(bm_loop, geom=list(bm_loop.edges), offset=0.0007, segments=1, affect="EDGES", clamp_overlap=True)
            bmesh.ops.recalc_face_normals(bm_loop, faces=bm_loop.faces)
            _assign_world_box_uv(bm_loop, tile_m=0.06)
            mk = bpy.data.meshes.new(f"Pants_Thigh{ltag}_R_{tag}")
            bm_loop.to_mesh(mk)
            bm_loop.free()
            ko = bpy.data.objects.new(f"Pants_Thigh{ltag}_R_{tag}", mk)
            col.objects.link(ko)
            ko.data.materials.append(mat_loop)
            cu.apply_smooth_by_angle(ko, angle_deg=40.0, weighted_normal=True)
            created.append(ko)

        # Subtle box-X bar-tack stitches anchoring webbing just behind buckle ends
        bt_pts = []
        for si in range(6):
            ang = buckle_ang + math.radians(-16.0 - si * 1.4)
            d = Vector((math.cos(ang), math.sin(ang), 0.0))
            hl, hn, _, _ = right_pants_bvh.ray_cast(Vector((cx, cy, z_c)) + d * 0.25, -d, 0.28)
            if hl is not None:
                bt_pts.append(hl + hn.normalized() * (thick + 0.0005))
        if len(bt_pts) >= 2:
            strap_bvh = _build_world_bvh(strap_obj)
            created.append(_create_bvh_stitch_line(f"Pants_ThighStrapStitch_R_{tag}", bt_pts, strap_bvh, offset_m=0.0005, col=col, mat=mat_stitch))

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
    z_bot, z_top = 0.892, 0.944
    zs = [z_bot, 0.905, 0.918, 0.931, z_top]
    cy = 0.005

    pts_g, nrm_g, th_g = [], [], []
    for z in zs:
        rp, rn, rt = [], [], []
        for k in range(n_ang + 1):
            ang = -math.pi * 0.5 + (2.0 * math.pi * k) / n_ang
            d = Vector((math.cos(ang), math.sin(ang), 0.0))
            orig = Vector((0.0, cy, z))
            hl, hn, _, _ = pants_bvh.ray_cast(orig + d * 0.35, -d, 0.35)
            if hl is None:
                hl, hn = _snap_to_bvh(pants_bvh, orig + d * 0.14, 0.0)
            rp.append(hl)
            rn.append(hn.normalized())
            rt.append(0.0019 if z in (z_bot, z_top) else 0.0021)
        pts_g.append(rp)
        nrm_g.append(rn)
        th_g.append(rt)

    bm = bmesh.new()
    nr, nc = len(zs), n_ang
    top_v, bot_v = [], []
    for r in range(nr):
        tr, br = [], []
        for c in range(nc):
            p, n, th = pts_g[r][c], nrm_g[r][c], th_g[r][c]
            outer_pt = p + n * max(th, 0.0020)
            sl, sn, _, _ = pants_bvh.find_nearest(outer_pt)
            if sl is not None and (outer_pt - sl).dot(sn) < 0.0018:
                outer_pt = sl + sn.normalized() * 0.0020
            tr.append(bm.verts.new(outer_pt))
            br.append(bm.verts.new(p - n * 0.0013))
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
    for tag, z_s in (("Bot", z_bot + 0.0038), ("Top", z_top - 0.0038)):
        ring_s = []
        for k in range(n_ang + 1):
            ang = -math.pi * 0.5 + (2.0 * math.pi * k) / n_ang
            d = Vector((math.cos(ang), math.sin(ang), 0.0))
            hl, _hn, _, _ = wb_bvh.ray_cast(Vector((0.0, cy, z_s)) + d * 0.35, -d, 0.35)
            if hl is not None:
                ring_s.append(hl)
        created.append(_create_bvh_stitch_line(f"Pants_WaistStitch_{tag}", ring_s, wb_bvh, offset_m=0.00045, col=col, mat=mat_stitch))

    loop_degs = [-32.0, 32.0, -92.0, 92.0, -140.0, 140.0, 180.0]
    for idx, deg in enumerate(loop_degs):
        ang = math.radians(deg - 90.0)
        d = Vector((math.cos(ang), math.sin(ang), 0.0))
        l_pts, l_nrms = [], []
        for j in range(9):
            t = j / 8.0
            z = z_bot + 0.001 + t * (z_top - z_bot - 0.002)
            hl, hn, _, _ = wb_bvh.ray_cast(Vector((0.0, cy, z)) + d * 0.35, -d, 0.35)
            if hl is None:
                hl, hn = _snap_to_bvh(wb_bvh, Vector((0.0, cy, z)) + d * 0.14, 0.0)
            lift = 0.0011 * math.sin(math.pi * t)
            l_pts.append(hl + hn.normalized() * (0.0010 + lift))
            l_nrms.append(hn.normalized())
        lp = cu.create_strap_along_points(f"Pants_BeltLoop_{idx}", l_pts, l_nrms, width=0.0115, thickness=0.0020, col=col)
        lp.data.materials.append(mat_reinf)
        bm_l = bmesh.new()
        bm_l.from_mesh(lp.data)
        _assign_world_box_uv(bm_l, tile_m=WORLD_TILE_M)
        bm_l.to_mesh(lp.data)
        bm_l.free()
        cu.apply_smooth_by_angle(lp, angle_deg=42.0, weighted_normal=True)
        created.append(lp)

    hl_sn, hn_sn, _, _ = wb_bvh.ray_cast(Vector((-0.007, -0.35, 0.918)), Vector((0.0, 1.0, 0.0)), 0.35)
    if hl_sn is not None:
        bm_s = bmesh.new()
        quat = hn_sn.normalized().to_track_quat("Z", "X")
        mat_s = Matrix.Translation(hl_sn + hn_sn.normalized() * 0.0005) @ quat.to_matrix().to_4x4()
        bmesh.ops.create_cone(bm_s, cap_ends=True, cap_tris=True, segments=16, radius1=0.0068, radius2=0.0062, depth=0.0019, matrix=mat_s)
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


def _build_front_fly_and_slash_pockets(
    pants_bvh: BVHTree,
    col: bpy.types.Collection,
    mat_ripstop: bpy.types.Material,
    mat_stitch: bpy.types.Material,
    mat_cavity: bpy.types.Material,
) -> list[bpy.types.Object]:
    created: list[bpy.types.Object] = []

    nr, nc = 14, 7
    pts_g, nrm_g, th_g = [], [], []
    for r in range(nr):
        vr = r / (nr - 1)
        z = 0.768 + vr * (0.894 - 0.768)
        j_hook = _smoothstep(0.0, 0.30, vr) ** 0.72
        w_right = -0.025 * j_hook - 0.002
        w_left = 0.005
        row_p, row_n, row_t = [], [], []
        for c in range(nc):
            uc = c / (nc - 1)
            x = w_right * (1.0 - uc) + w_left * uc
            hl, hn, _, _ = pants_bvh.ray_cast(Vector((x, -0.35, z)), Vector((0.0, 1.0, 0.0)), 0.35)
            if hl is None:
                hl, hn = _snap_to_bvh(pants_bvh, Vector((x, -0.09, z)), 0.0)
            edge_l = _smoothstep(0.0, 0.25, 1.0 - uc)
            edge_r = _smoothstep(0.0, 0.22, uc)
            edge_b = _smoothstep(0.0, 0.14, vr)
            th = 0.0005 + 0.00075 * edge_l * edge_r * edge_b
            row_p.append(hl)
            row_n.append(hn.normalized())
            row_t.append(th)
        pts_g.append(row_p)
        nrm_g.append(row_n)
        th_g.append(row_t)

    fly = _create_surface_panel_solid("Pants_Fly_Placket", pts_g, nrm_g, th_g, embed_m=0.0010, col=col, mat=mat_ripstop)
    created.append(fly)

    j_pts = []
    for r in range(nr):
        vr = r / (nr - 1)
        z = 0.770 + vr * (0.892 - 0.770)
        j_hook = _smoothstep(0.0, 0.30, vr) ** 0.72
        x = -0.026 * j_hook - 0.001
        hl, _hn, _, _ = pants_bvh.ray_cast(Vector((x, -0.35, z)), Vector((0.0, 1.0, 0.0)), 0.35)
        if hl is not None:
            j_pts.append(hl)
    created.append(_create_bvh_stitch_line("Pants_Fly_JStitch", j_pts, pants_bvh, offset_m=0.0013, col=col, mat=mat_stitch))

    bt_pts = []
    for k in range(5):
        bx = -0.008 + (k / 4.0) * 0.011
        hl, _, _, _ = pants_bvh.ray_cast(Vector((bx, -0.35, 0.785)), Vector((0.0, 1.0, 0.0)), 0.35)
        if hl is not None:
            bt_pts.append(hl)
    if len(bt_pts) >= 2:
        created.append(_create_surface_seam_welt(
            "Pants_Fly_BarTack", bt_pts, pants_bvh,
            width=0.0022, thickness=0.0010, offset_m=0.0005, col=col, mat=mat_stitch,
        ))

    open_pts = []
    for k in range(10):
        z = 0.782 + (0.892 - 0.782) * (k / 9.0)
        hl, _, _, _ = pants_bvh.ray_cast(Vector((0.0045, -0.35, z)), Vector((0.0, 1.0, 0.0)), 0.35)
        if hl is not None:
            open_pts.append(hl)
    if len(open_pts) >= 2:
        created.append(_create_surface_seam_welt(
            "Pants_Fly_OpenLine", open_pts, pants_bvh,
            width=0.0020, thickness=0.00055, offset_m=0.0001, col=col, mat=mat_cavity,
        ))

    for tag, sx in (("L", 1.0), ("R", -1.0)):
        welt_pts, cav_pts = [], []
        for k in range(15):
            t = k / 14.0
            ang_d = sx * (78.0 - 40.0 * t)
            ang = math.radians(ang_d - 90.0)
            z = 0.890 - 0.095 * (t ** 0.90)
            d = Vector((math.cos(ang), math.sin(ang), 0.0))
            hl, _hn, _, _ = pants_bvh.ray_cast(Vector((0.0, 0.0, z)) + d * 0.35, -d, 0.35)
            if hl is not None:
                welt_pts.append(hl)
                cav_pts.append(hl + Vector((0.0, 0.0, 0.0024)))
        w_obj = _create_surface_seam_welt(
            f"Pants_SlashPocket_{tag}_Welt", welt_pts, pants_bvh,
            width=0.0068, thickness=0.0011, offset_m=0.00005, col=col, mat=mat_ripstop,
        )
        _init_wear_attr(w_obj, mud=0.14, ao=0.88)
        created.append(w_obj)
        created.append(_create_surface_seam_welt(
            f"Pants_SlashPocket_{tag}_Shadow", cav_pts, pants_bvh,
            width=0.0024, thickness=0.00055, offset_m=-0.00015, col=col, mat=mat_cavity,
        ))
        created.append(_create_bvh_stitch_line(
            f"Pants_SlashPocket_{tag}_Stitch", welt_pts, pants_bvh, offset_m=0.0012, col=col, mat=mat_stitch,
        ))

    return created


def _build_rear_seat_and_pockets(
    pants_bvh: BVHTree,
    col: bpy.types.Collection,
    mat_ripstop: bpy.types.Material,
    mat_reinf: bpy.types.Material,
    mat_stitch: bpy.types.Material,
    mat_cavity: bpy.types.Material,
) -> list[bpy.types.Object]:
    created: list[bpy.types.Object] = []

    # Double-layer curved horseshoe seat reinforcement
    nr, nc = 19, 33
    pts_g, nrm_g, th_g = [], [], []
    for r in range(nr):
        vr = r / (nr - 1)
        row_p, row_n, row_t = [], [], []
        for c in range(nc):
            uc = (c / (nc - 1)) * 2.0 - 1.0
            arch_x = uc * (0.118 + 0.011 * math.sin(math.pi * vr))
            z_top = 0.705 + 0.110 * math.sqrt(max(0.0, 1.0 - (abs(uc) * 0.94) ** 2.3))
            z_bot = 0.686 + 0.044 * math.exp(-((uc / 0.42) ** 2))
            z = z_bot * (1.0 - vr) + z_top * vr
            hl, hn, _, _ = pants_bvh.ray_cast(Vector((arch_x, 0.35, z)), Vector((0.0, -1.0, 0.0)), 0.38)
            if hl is None:
                hl, hn = _snap_to_bvh(pants_bvh, Vector((arch_x, 0.105, z)), 0.0)
            edge_u = _smoothstep(0.0, 0.12, 1.0 - abs(uc))
            edge_top = _smoothstep(0.0, 0.12, 1.0 - vr)
            edge_bot = _smoothstep(0.0, 0.12, vr)
            th = 0.00135 + 0.00032 * edge_u * edge_top * edge_bot
            cand = hl + hn.normalized() * th
            sl, sn, _, _ = pants_bvh.find_nearest(cand)
            if sl is not None and (cand - sl).dot(sn) < 0.00125:
                th += 0.00135 - (cand - sl).dot(sn)
            row_p.append(hl)
            row_n.append(hn.normalized())
            row_t.append(th)
        pts_g.append(row_p)
        nrm_g.append(row_n)
        th_g.append(row_t)

    saddle = _create_surface_panel_solid("Pants_Rear_SeatReinforcement", pts_g, nrm_g, th_g, embed_m=0.0014, col=col, mat=mat_ripstop)
    created.append(saddle)

    def _direct_stitch(sname: str, g_indices: list[tuple[int, int]], extra: float = 0.00048) -> bpy.types.Object:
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

        slen, glen, tr = 0.0050, 0.0029, 0.00070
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
    created.append(_direct_stitch("Pants_RearSeat_StitchOuter", idx_outer))
    created.append(_direct_stitch("Pants_RearSeat_StitchInner", idx_inner))

    rise_pts = []
    for k in range(20):
        z = 0.722 + (0.892 - 0.722) * (k / 19.0)
        hl, hn, _, _ = pants_bvh.ray_cast(Vector((0.0, 0.35, z)), Vector((0.0, -1.0, 0.0)), 0.35)
        if hl is not None:
            sad_extra = 0.00135 * _smoothstep(0.825, 0.802, z)
            rise_pts.append(hl + hn.normalized() * sad_extra)
    rise_nrms = []
    for p in rise_pts:
        _sl, sn, _, _ = pants_bvh.find_nearest(p)
        rise_nrms.append(sn.normalized() if sn is not None else Vector((0.0, 1.0, 0.0)))
    rise_obj = cu.create_strap_along_points("Pants_Rear_RiseSeam", rise_pts, rise_nrms, width=0.0052, thickness=0.0011, col=col)
    rise_obj.data.materials.append(mat_reinf)
    bm_ru = bmesh.new()
    bm_ru.from_mesh(rise_obj.data)
    _assign_world_box_uv(bm_ru, tile_m=WORLD_TILE_M)
    bm_ru.to_mesh(rise_obj.data)
    bm_ru.free()
    cu.apply_smooth_by_angle(rise_obj, angle_deg=45.0, weighted_normal=True)
    created.append(rise_obj)
    rise_seam_bvh = _build_world_bvh(rise_obj)
    created.append(_create_bvh_stitch_line("Pants_Rear_RiseStitch", rise_pts, rise_seam_bvh, offset_m=0.0005, col=col, mat=mat_stitch))

    yoke_pts = []
    for k in range(21):
        uc = (k / 20.0) * 2.0 - 1.0
        x = uc * 0.148
        z = 0.866 + 0.014 * (uc * uc)
        hl, _, _, _ = pants_bvh.ray_cast(Vector((x, 0.35, z)), Vector((0.0, -1.0, 0.0)), 0.35)
        if hl is not None:
            yoke_pts.append(hl)
    created.append(_create_surface_seam_welt(
        "Pants_Rear_YokeSeam", yoke_pts, pants_bvh,
        width=0.0044, thickness=0.0009, offset_m=0.00015, col=col, mat=mat_reinf,
    ))
    created.append(_create_bvh_stitch_line("Pants_Rear_YokeStitch", yoke_pts, pants_bvh, offset_m=0.0012, col=col, mat=mat_stitch))

    # 2 flush rear welt flap pockets
    for tag, sx in (("L", 1.0), ("R", -1.0)):
        pnr, pnc = 6, 13
        fp_g, fn_g, ft_g = [], [], []
        for r in range(pnr):
            vr = r / (pnr - 1)
            row_p, row_n, row_t = [], [], []
            for c in range(pnc):
                uc = (c / (pnc - 1)) * 2.0 - 1.0
                x = sx * (0.078 + uc * 0.051)
                z_tilt = -0.006 * uc * sx
                corner = 0.0055 * _smoothstep(0.72, 1.0, abs(uc)) * (1.0 - vr)
                z = (0.816 + vr * 0.042) + z_tilt + corner
                hl, hn, _, _ = pants_bvh.ray_cast(Vector((x, 0.35, z)), Vector((0.0, -1.0, 0.0)), 0.35)
                if hl is None:
                    hl, hn = _snap_to_bvh(pants_bvh, Vector((x, 0.115, z)), 0.0)
                curl = 0.0002 * (1.0 - vr)
                edge_u = _smoothstep(0.0, 0.12, 1.0 - abs(uc))
                edge_v = _smoothstep(0.0, 0.18, vr) * _smoothstep(0.0, 0.18, 1.0 - vr)
                row_p.append(hl + hn.normalized() * curl)
                row_n.append(hn.normalized())
                row_t.append(0.0013 + 0.0011 * (0.45 + 0.55 * edge_u) * (0.45 + 0.55 * edge_v))
            fp_g.append(row_p)
            fn_g.append(row_n)
            ft_g.append(row_t)

        rpkt = _create_surface_panel_solid(f"Pants_RearPocket_{tag}_Flap", fp_g, fn_g, ft_g, embed_m=0.0014, col=col, mat=mat_ripstop)
        created.append(rpkt)
        lip_pts = [fp_g[0][c] - Vector((0.0, 0.0, 0.0008)) for c in range(1, pnc - 1)]
        created.append(_create_surface_seam_welt(
            f"Pants_RearPocket_{tag}_WeltShadow", lip_pts, pants_bvh,
            width=0.0026, thickness=0.00055, offset_m=-0.0001, col=col, mat=mat_cavity,
        ))
        rp_bvh = _build_world_bvh(rpkt)
        sp_pts = (
            [fp_g[1][c] for c in range(1, pnc - 1)]
            + [fp_g[r][-2] for r in range(2, pnr - 1)]
            + [fp_g[-2][c] for c in range(pnc - 2, 0, -1)]
            + [fp_g[r][1] for r in range(pnr - 2, 0, -1)]
        )
        created.append(_create_bvh_stitch_line(f"Pants_RearPocket_{tag}_Stitch", sp_pts, rp_bvh, offset_m=0.00045, col=col, mat=mat_stitch))

    return created


def _build_leg_outseams_inseams(
    pants_bvh: BVHTree,
    leg_center_fn,
    col: bpy.types.Collection,
    mat_reinf: bpy.types.Material,
) -> list[bpy.types.Object]:
    created: list[bpy.types.Object] = []
    for tag, sx in (("L", 1.0), ("R", -1.0)):
        out_pts = []
        for k in range(68):
            z = 0.195 + (0.892 - 0.195) * (k / 67.0)
            cx, cy = leg_center_fn(z) if z < 0.74 else (0.0, 0.0)
            d = Vector((sx, 0.0, 0.0))
            hl, _, _, _ = pants_bvh.ray_cast(Vector((cx * sx, cy, z)) + d * 0.35, -d, 0.35)
            if hl is not None:
                out_pts.append(hl)
        created.append(_create_surface_seam_welt(
            f"Pants_Outseam_{tag}", out_pts, pants_bvh,
            width=0.0026, thickness=0.00055, offset_m=0.00030, col=col, mat=mat_reinf,
        ))
        in_pts = []
        for k in range(48):
            z = 0.195 + (0.715 - 0.195) * (k / 47.0)
            cx, cy = leg_center_fn(z)
            hl, _, _, _ = pants_bvh.ray_cast(Vector((0.0, cy, z)), Vector((sx, 0.0, 0.0)), cx + 0.04)
            if hl is not None:
                in_pts.append(hl)
        if len(in_pts) >= 2:
            created.append(_create_surface_seam_welt(
                f"Pants_Inseam_{tag}", in_pts, pants_bvh,
                width=0.0025, thickness=0.00055, offset_m=0.00030, col=col, mat=mat_reinf,
            ))
    return created


# ---------------------------------------------------------------------------
# Measurements Export for 07_kneepads_straps & Hard QA Audit
# ---------------------------------------------------------------------------

def _measure_contract_stats(
    bb_full_bvh: BVHTree,
    leg_center_fn,
    boot_spec: dict,
) -> tuple[dict, dict]:
    main = bpy.data.objects["Pants_MainShell"]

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
                    continue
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
        "waistband_shell_z892_945": _band_clr([main], 0.892, 0.945),
        "waistband_outer_z892_944": _band_clr([wb], 0.892, 0.944),
        "right_thigh_strap_zone_z608_710": _band_clr([main], 0.608, 0.710, x_cond=lambda x: x < -0.015),
        "left_thigh_shell_z608_710": _band_clr([main], 0.608, 0.710, x_cond=lambda x: x > 0.015),
        "knee_front_left_z415_545": _band_clr([main], 0.415, 0.545, x_cond=lambda x: x > 0.015, y_cond=lambda y: y < 0.010),
        "knee_front_right_z415_545": _band_clr([main], 0.415, 0.545, x_cond=lambda x: x < -0.015, y_cond=lambda y: y < 0.010),
        "knee_back_left_z415_545": _band_clr([main], 0.415, 0.545, x_cond=lambda x: x > 0.015, y_cond=lambda y: y > 0.040),
        "knee_back_right_z415_545": _band_clr([main], 0.415, 0.545, x_cond=lambda x: x < -0.015, y_cond=lambda y: y > 0.040),
        "cuffs_z185_212": _band_clr([main], 0.185, 0.212),
    }

    # Verify cuff fit strictly inside 08_combat_boots inner collar
    c_lx, c_ly = boot_spec["collar_center_L"][0], boot_spec["collar_center_L"][1]
    in_rx, in_ry = boot_spec["collar_inner_rx"], boot_spec["collar_inner_ry"]
    cuff_max_ell = 0.0
    for v in main.data.vertices:
        wp = main.matrix_world @ v.co
        if wp.x > 0.02 and 0.185 <= wp.z <= boot_spec["collar_z"] - 0.002:
            ell = math.sqrt(((wp.x - c_lx) / in_rx) ** 2 + ((wp.y - c_ly) / in_ry) ** 2)
            cuff_max_ell = max(cuff_max_ell, ell)
    clearances["cuff_max_boot_inner_ellipse_ratio"] = round(cuff_max_ell, 4)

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
        "left_thigh_cargo_ref_pos_x": _sample_profile([0.58, 0.62, 0.66, 0.70, 0.74, 0.78], 1.0),
        "right_thigh_strap_zone_neg_x": _sample_profile([0.58, 0.622, 0.659, 0.696, 0.73, 0.77], -1.0),
        "left_knee_for_kneepads_pos_x": _sample_profile([0.40, 0.42, 0.44, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56], 1.0),
        "right_knee_for_kneepads_neg_x": _sample_profile([0.40, 0.42, 0.44, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56], -1.0),
        "left_cuff_boot_tuck_pos_x": _sample_profile([0.185, 0.195, 0.205, 0.215, 0.225, 0.240, 0.260, 0.285], 1.0),
        "right_cuff_boot_tuck_neg_x": _sample_profile([0.185, 0.195, 0.205, 0.215, 0.225, 0.240, 0.260, 0.285], -1.0),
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

    boot_spec = _load_boot_collar_spec()
    bb_obj, full_bvh, left_bvh, right_bvh, crotch_z = _load_base_body_bvh()

    # Materials (ALL packed seamless PBR textures, native tiled UV0 3.75 mm, sheen=0.0, roughness>=0.045)
    mat_ripstop = _build_textured_pbr_mat(
        "Mat_Pants_Ripstop_OliveCharcoal", "ripstop_pants",
        rough_bias=0.0, normal_strength=1.18, metallic=0.0, spec_ior=0.26, use_wear_attr=True, mud_strength=0.58,
    )
    mat_reinf = _build_textured_pbr_mat(
        "Mat_Pants_Reinforced", "ripstop_reinforced",
        rough_bias=0.01, normal_strength=1.12, metallic=0.0, spec_ior=0.25, use_wear_attr=False,
    )
    mat_web = _build_textured_pbr_mat(
        "Mat_Pants_ThighStrap_Webbing", "webbing_strap_olive",
        rough_bias=0.0, normal_strength=1.10, metallic=0.0, spec_ior=0.25, use_wear_attr=False,
    )
    mat_buckle = _build_textured_pbr_mat(
        "Mat_Pants_Fastex_Black", "fastex_buckle_black",
        rough_bias=0.0, normal_strength=0.72, metallic=0.06, spec_ior=0.38, use_wear_attr=False,
    )
    mat_stitch = _build_textured_pbr_mat(
        "Mat_Pants_Stitch", "stitch_thread",
        rough_bias=0.02, normal_strength=0.82, metallic=0.0, spec_ior=0.22, use_wear_attr=False,
    )
    mat_hw = _build_textured_pbr_mat(
        "Mat_Pants_Hardware", "pants_hardware",
        rough_bias=0.0, normal_strength=0.65, metallic=0.78, spec_ior=0.50, use_wear_attr=False,
    )
    mat_cavity = _build_dark_cavity_mat()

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

    _tone_mat(mat_ripstop, sat=0.92, val=0.68)
    _tone_mat(mat_reinf, sat=0.88, val=0.64)
    _tone_mat(mat_web, sat=0.86, val=0.68)
    _tone_mat(mat_buckle, sat=0.70, val=0.45)
    _tone_mat(mat_hw, sat=0.72, val=0.56)
    _tone_mat(mat_stitch, sat=0.70, val=0.56)

    # 1. Core pure-quad Y-bifurcation trousers shell (Z=0.185..0.945 m)
    main_shell, shell_meta = _build_main_pants_shell(full_bvh, left_bvh, right_bvh, crotch_z, boot_spec, col)
    main_shell.data.materials.append(mat_ripstop)
    pants_bvh = _build_world_bvh(main_shell)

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

    # 2. Waistband (Z=0.892..0.944 m), 7 belt loops, waist snap
    _build_waistband_and_loops(pants_bvh, col, mat_reinf, mat_stitch, mat_hw)

    # 3. Front fly J-stitch placket & angled slash hip pockets
    _build_front_fly_and_slash_pockets(pants_bvh, col, mat_ripstop, mat_stitch, mat_cavity)

    # 4. Rear double-layer seat reinforcement, rise seam, yoke & 2 flush welt flap pockets
    _build_rear_seat_and_pockets(pants_bvh, col, mat_ripstop, mat_reinf, mat_stitch, mat_cavity)

    # 5. STRICT ASYMMETRY (#98):
    #    - LEFT (+X, viewer RIGHT in front): Bellowed squared box-pleat thigh cargo pocket w/ beveled flap
    _build_bellowed_pocket(
        name="Pants_ThighCargo_L",
        pants_bvh=pants_bvh,
        leg_center_fn=leg_center_fn,
        is_left=True,
        phi_center=math.radians(-6.0),     # Outer-left slightly forward (peeks cleanly under lab coat hem!)
        phi_half_span=math.radians(34.0),  # Tailored female thigh cargo width
        z_bot=0.580, z_top=0.742,          # 16.2 cm tall, balanced with upper right thigh strap
        depth_m=0.0155, flap_h=0.044,
        has_center_pleat=True,
        col=col, mat_body=mat_ripstop, mat_flap=mat_ripstop, mat_stitch=mat_stitch,
        z_tilt=0.004,
    )
    #    - RIGHT (-X, viewer LEFT in front): Clean outer thigh wrapped by 2 horizontal retention straps
    #      w/ curved matte-black Fastex side-release buckles (Z=0.682..0.710 & Z=0.608..0.636)
    _build_right_thigh_retention_straps(
        pants_bvh=pants_bvh,
        leg_center_fn=leg_center_fn,
        col=col, mat_web=mat_web, mat_buckle=mat_buckle, mat_hw=mat_hw, mat_stitch=mat_stitch,
    )

    # 6. Slim low-profile outer calf/ankle cargo pockets (both legs, well clear of boot collar blousing & knee straps)
    for tag, is_l in (("L", True), ("R", False)):
        _build_bellowed_pocket(
            name=f"Pants_CalfPocket_{tag}",
            pants_bvh=pants_bvh,
            leg_center_fn=leg_center_fn,
            is_left=is_l,
            phi_center=math.radians(4.0),
            phi_half_span=math.radians(32.0),
            z_bot=0.312, z_top=0.404,
            depth_m=0.0068, flap_h=0.028,
            has_center_pleat=False,
            col=col, mat_body=mat_ripstop, mat_flap=mat_ripstop, mat_stitch=mat_stitch,
            z_tilt=0.002,
        )

    # 7. Flatlock outseams & inseams
    _build_leg_outseams_inseams(pants_bvh, leg_center_fn, col, mat_reinf)

    # Drop temporary base_body mesh so .blend saves ONLY PART_TACTICAL_PANTS
    bpy.data.objects.remove(bb_obj, do_unlink=True)
    col_objs = [o for o in col.objects if o.type == "MESH"]

    for o in col_objs:
        cu.sanitize_mesh(o, merge_dist=1e-5, apply_scale=True, remove_unused_materials=True, purge_orphans=False)
    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    clearances, profiles = _measure_contract_stats(full_bvh, leg_center_fn, boot_spec)
    qa = _audit_scene(col)
    qa["clearances_vs_base_body_mm"] = clearances

    pts_all = [o.matrix_world @ Vector(c) for o in col_objs for c in o.bound_box]
    bmin = [round(min(p[i] for p in pts_all), 4) for i in range(3)]
    bmax = [round(max(p[i] for p in pts_all), 4) for i in range(3)]

    coat_info = None
    if COAT_META_PATH.exists():
        cm = json.loads(COAT_META_PATH.read_text(encoding="utf-8"))
        coat_info = cm.get("coat_profile_slices_m", {})

    meta = {
        "asset": "Dr. Clara 'Catalyst' Reyes — Dark Olive-Charcoal 3.75 mm Micro-Ripstop Tactical Pants",
        "collection": COL_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": "5.3.1",
        "world_tile_m": WORLD_TILE_M,
        "ripstop_cell_size_mm": 3.75,
        "bounds_m": {"min": bmin, "max": bmax},
        "boot_collar_ref": boot_spec,
        "crotch": {
            "base_body_min_z_m": shell_meta["crotch_base_body_min_z_m"],
            "pants_underside_z_m": shell_meta["crotch_pants_underside_z_m"],
        },
        "asymmetry": {
            "left_pos_x": [
                "Pants_ThighCargo_L (bellowed box-pleat outer thigh Z=0.580..0.742)",
                "Pants_CalfPocket_L (slim outer calf Z=0.312..0.404)",
                "NO thigh retention straps",
            ],
            "right_neg_x": [
                "Pants_ThighStrap_R_Upper + Pants_ThighBuckle_R_Upper (Z=0.682..0.710, clear below crotch_z=0.7207)",
                "Pants_ThighStrap_R_Lower + Pants_ThighBuckle_R_Lower (Z=0.608..0.636)",
                "Pants_CalfPocket_R (slim outer calf Z=0.312..0.404)",
                "NO thigh cargo pocket",
            ],
        },
        "clearances_vs_base_body_mm": clearances,
        "radial_profiles_for_downstream_parts": profiles,
        "coat_profile_ref": coat_info,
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

    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    print(f"[done] Saved {OUT_BLEND} ({qa['object_count']} objs, {qa['total_verts']}v, {qa['total_polys']}p)")
    print(f"[qa] all_passed={qa['all_passed']} nm={qa['non_manifold_edges']} max_gon={qa['max_gon']} stray={qa['stray_objects']} bad_mats={qa['material_issues']}")
    print("[qa] CLEARANCES vs Clara_BaseBody (mm):")
    for k, v in clearances.items():
        print(f"   {k}: {v}")


if __name__ == "__main__":
    main()
