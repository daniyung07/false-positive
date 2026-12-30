"""Build Sgt. Marcus 'Zero' Cole — Wave 2A (v2 AAA Polish):
FAST High-Cut Ballistic Helmet, Stowed Tactical Goggles, Peltor ComTac Headset,
Boom Mic (LEFT +X ONLY), Y-Webbing Chinstrap, Contoured Chin Cup & H-Nape Fit System.

All geometry is fitted directly against the loaded `00_base_body/base_body.blend`
evaluated BVH (removed before saving so `helmet_goggles_comms.blend` contains
ONLY collection `PART_HELMET_GOGGLES_COMMS`).

Blender 5.3.1 Hard Laws honored strictly:
  - Zero removed 4.x APIs (no use_auto_smooth, scene.use_nodes, BLENDER_EEVEE_NEXT,
    action.fcurves, Boolean solver='FAST').
  - Cycles CPU + OIDN + AgX - Punchy.
  - All Principled BSDF Roughness & Coat Roughness >= 0.045.
  - Watertight manifold clean topology, scale (1,1,1), zero unused material slots.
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
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUT_BLEND = PART_DIR / "helmet_goggles_comms.blend"
OUT_META = PART_DIR / "metadata.json"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu  # noqa: E402

COLLECTION_NAME = "PART_HELMET_GOGGLES_COMMS"


# ---------------------------------------------------------------------------
# 1. Color, Spline & Specialized PBR Shaders (Blender 5.3.1, Roughness >= 0.045)
# ---------------------------------------------------------------------------

def _hex_to_lin(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals)


def _clamp_r(v: float) -> float:
    return max(cu.MIN_ROUGHNESS, min(0.98, float(v)))


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(1e-6, edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _catmull_rom(ctrl_pts: list[Vector], steps_per_seg: int = 6) -> list[Vector]:
    """Smooth C1 Catmull-Rom curve subdivision for spring wires, boom mic & straps."""
    if len(ctrl_pts) < 2:
        return list(ctrl_pts)
    out: list[Vector] = []
    n = len(ctrl_pts)
    for seg in range(n - 1):
        p0 = ctrl_pts[max(0, seg - 1)]
        p1 = ctrl_pts[seg]
        p2 = ctrl_pts[seg + 1]
        p3 = ctrl_pts[min(n - 1, seg + 2)]
        for s in range(steps_per_seg):
            t = s / steps_per_seg
            t2, t3 = t * t, t * t * t
            pt = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(pt)
    out.append(ctrl_pts[-1].copy())
    return out


def build_helmet_slate_material() -> bpy.types.Material:
    """Matte slate blue-grey ballistic composite shell with micro-stipple & crisp micro-speck scuffs."""
    base_rgb = _hex_to_lin("#3D4754")
    scuff_rgb = _hex_to_lin("#7A8490")
    mat, nt, bsdf, _ = cu._new_material("Mat_Helmet_Slate")
    vec = cu._add_uv_mapping(nt, (1.0, 1.0, 1.0), use_object=True)

    color_ao, wear_fac = cu._add_ao_dirt(
        nt, base_rgb, ao_dark=0.58, ao_dist=0.045, noise_scale=34.0, noise_amp=0.10, vec_out=vec
    )

    # Fine pinpoint paint chips / speckling (crisp matching back.jpg, not cloudy blotches)
    speck = nt.nodes.new("ShaderNodeTexVoronoi")
    speck.location = (-740, -280)
    speck.feature = "F1"
    speck.inputs["Scale"].default_value = 240.0
    nt.links.new(vec, speck.inputs["Vector"])

    scuff_noise = nt.nodes.new("ShaderNodeTexNoise")
    scuff_noise.location = (-740, -500)
    scuff_noise.inputs["Scale"].default_value = 38.0
    scuff_noise.inputs["Detail"].default_value = 10.0
    scuff_noise.inputs["Roughness"].default_value = 0.78
    nt.links.new(vec, scuff_noise.inputs["Vector"])

    scuff_mul = nt.nodes.new("ShaderNodeMath")
    scuff_mul.operation = "MULTIPLY"
    scuff_mul.location = (-480, -340)
    nt.links.new(speck.outputs["Distance"], scuff_mul.inputs[0])
    nt.links.new(scuff_noise.outputs["Fac"], scuff_mul.inputs[1])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-260, -340)
    ramp.color_ramp.elements[0].position = 0.44
    ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ramp.color_ramp.elements[1].position = 0.49
    ramp.color_ramp.elements[1].color = (0.30, 0.30, 0.30, 1.0)
    nt.links.new(scuff_mul.outputs["Value"], ramp.inputs["Fac"])

    mix_scuff = nt.nodes.new("ShaderNodeMix")
    mix_scuff.data_type = "RGBA"
    mix_scuff.location = (0, 160)
    nt.links.new(ramp.outputs["Color"], mix_scuff.inputs["Factor"])
    nt.links.new(color_ao, mix_scuff.inputs["A"])
    mix_scuff.inputs["B"].default_value = (*scuff_rgb, 1.0)
    nt.links.new(mix_scuff.outputs["Result"], bsdf.inputs["Base Color"])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (-20, -80)
    mr.inputs["To Min"].default_value = _clamp_r(0.47)
    mr.inputs["To Max"].default_value = _clamp_r(0.70)
    nt.links.new(wear_fac, mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    grain = nt.nodes.new("ShaderNodeTexNoise")
    grain.location = (-520, -680)
    grain.inputs["Scale"].default_value = 520.0
    grain.inputs["Detail"].default_value = 8.0
    grain.inputs["Roughness"].default_value = 0.65
    nt.links.new(vec, grain.inputs["Vector"])

    bump_mix = nt.nodes.new("ShaderNodeMix")
    bump_mix.data_type = "FLOAT"
    bump_mix.location = (-250, -560)
    bump_mix.inputs["Factor"].default_value = 0.25
    nt.links.new(grain.outputs["Fac"], bump_mix.inputs["A"])
    nt.links.new(ramp.outputs["Color"], bump_mix.inputs["B"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-20, -340)
    bump.inputs["Strength"].default_value = 0.13
    bump.inputs["Distance"].default_value = 0.0016
    nt.links.new(bump_mix.outputs["Result"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.06
    bsdf.inputs["Specular IOR Level"].default_value = 0.44
    bsdf.inputs["Coat Weight"].default_value = 0.06
    bsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.36)
    return mat


def build_velcro_material() -> bpy.types.Material:
    """Dark matte fuzzy loop-Velcro panel shader (restrained sheen so panels stay charcoal, not pale grey)."""
    base_rgb = _hex_to_lin("#181C21")
    mat, nt, bsdf, _ = cu._new_material("Mat_Velcro_Loop")
    vec = cu._add_uv_mapping(nt, (1.0, 1.0, 1.0), use_object=True)
    color_ao, _ = cu._add_ao_dirt(nt, base_rgb, ao_dark=0.65, ao_dist=0.025, noise_scale=70.0, noise_amp=0.12, vec_out=vec)
    nt.links.new(color_ao, bsdf.inputs["Base Color"])

    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.location = (-650, -320)
    vor.inputs["Scale"].default_value = 1350.0
    nt.links.new(vec, vor.inputs["Vector"])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-650, -520)
    noise.inputs["Scale"].default_value = 520.0
    noise.inputs["Detail"].default_value = 8.0
    nt.links.new(vec, noise.inputs["Vector"])

    mx = nt.nodes.new("ShaderNodeMix")
    mx.data_type = "FLOAT"
    mx.location = (-360, -360)
    mx.inputs["Factor"].default_value = 0.45
    nt.links.new(vor.outputs["Distance"], mx.inputs["A"])
    nt.links.new(noise.outputs["Fac"], mx.inputs["B"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-40, -280)
    bump.inputs["Strength"].default_value = 0.22
    bump.inputs["Distance"].default_value = 0.0014
    nt.links.new(mx.outputs["Result"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Roughness"].default_value = _clamp_r(0.96)
    bsdf.inputs["Specular IOR Level"].default_value = 0.14
    bsdf.inputs["Sheen Weight"].default_value = 0.04
    bsdf.inputs["Sheen Roughness"].default_value = _clamp_r(0.84)
    return mat


def build_woven_strap_material(name: str, hex_col: str, rough: float = 0.86, sheen: float = 0.07) -> bpy.types.Material:
    """Ribbed woven nylon/elastic strap shader."""
    base_rgb = _hex_to_lin(hex_col)
    mat, nt, bsdf, _ = cu._new_material(name)
    vec = cu._add_uv_mapping(nt, (1.0, 1.0, 1.0), use_object=True)
    color_ao, wear_fac = cu._add_ao_dirt(nt, base_rgb, ao_dark=0.62, ao_dist=0.03, noise_scale=44.0, noise_amp=0.12, vec_out=vec)
    nt.links.new(color_ao, bsdf.inputs["Base Color"])

    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "Z"
    wave.inputs["Scale"].default_value = 280.0
    wave.inputs["Distortion"].default_value = 0.5
    wave.location = (-650, -320)
    nt.links.new(vec, wave.inputs["Vector"])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (-40, -100)
    mr.inputs["To Min"].default_value = _clamp_r(rough - 0.06)
    mr.inputs["To Max"].default_value = _clamp_r(rough + 0.06)
    nt.links.new(wear_fac, mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-40, -300)
    bump.inputs["Strength"].default_value = 0.26
    bump.inputs["Distance"].default_value = 0.0018
    nt.links.new(wave.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Specular IOR Level"].default_value = 0.26
    bsdf.inputs["Sheen Weight"].default_value = sheen
    bsdf.inputs["Sheen Roughness"].default_value = _clamp_r(0.75)
    return mat


def build_foam_material(name: str, hex_col: str, rough: float = 0.94) -> bpy.types.Material:
    """Porous matte open-cell acoustic/impact/windscreen foam."""
    base_rgb = _hex_to_lin(hex_col)
    mat, nt, bsdf, _ = cu._new_material(name)
    vec = cu._add_uv_mapping(nt, (1.0, 1.0, 1.0), use_object=True)
    color_ao, _ = cu._add_ao_dirt(nt, base_rgb, ao_dark=0.65, ao_dist=0.025, noise_scale=85.0, noise_amp=0.14, vec_out=vec)
    nt.links.new(color_ao, bsdf.inputs["Base Color"])

    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.location = (-560, -300)
    vor.inputs["Scale"].default_value = 950.0
    nt.links.new(vec, vor.inputs["Vector"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-40, -260)
    bump.inputs["Strength"].default_value = 0.45
    bump.inputs["Distance"].default_value = 0.0018
    nt.links.new(vor.outputs["Distance"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Roughness"].default_value = _clamp_r(rough)
    bsdf.inputs["Specular IOR Level"].default_value = 0.16
    return mat


def build_all_materials(bp: dict) -> dict[str, bpy.types.Material]:
    comtac_lin = bp["materials"]["comtac_olive"]["linear_rgb"]
    lens_mat = cu.build_polycarbonate_material(
        "Mat_Goggle_Lens", tint_rgb=_hex_to_lin("#2A3138"), roughness=0.085, transmission=0.64, ior=1.49
    )
    lbsdf = lens_mat.node_tree.nodes.get("Principled BSDF")
    if lbsdf:
        lbsdf.inputs["Coat Weight"].default_value = 0.48
        lbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.068)
    return {
        "helmet": build_helmet_slate_material(),
        "velcro": build_velcro_material(),
        "rail": cu.build_polymer_material("Mat_Rail_Polymer", _hex_to_lin("#22262B"), roughness=0.50, metallic=0.08, coat=0.06, grain_scale=300.0, bump_strength=0.11),
        "rubber": cu.build_polymer_material("Mat_Black_Rubber", _hex_to_lin("#141618"), roughness=0.66, metallic=0.0, coat=0.02, grain_scale=380.0, bump_strength=0.14),
        "foam": build_foam_material("Mat_Foam_Black", "#141516", rough=0.94),
        "goggle_frame": cu.build_polymer_material("Mat_Goggle_Frame", _hex_to_lin("#181A1C"), roughness=0.48, metallic=0.02, coat=0.08, grain_scale=280.0, bump_strength=0.12),
        "goggle_lens": lens_mat,
        "elastic": build_woven_strap_material("Mat_Elastic_Strap", "#1C1F22", rough=0.88, sheen=0.06),
        "comtac_olive": cu.build_polymer_material("Mat_ComTac_Olive", comtac_lin, roughness=0.52, metallic=0.04, coat=0.06, grain_scale=290.0, bump_strength=0.11),
        "gunmetal": cu.build_gunmetal_material("Mat_Gunmetal_Hardware", _hex_to_lin("#32363B"), roughness=0.30, metallic=0.88),
        "webbing": build_woven_strap_material("Mat_Chinstrap_Webbing", "#262824", rough=0.86, sheen=0.06),
        "leather": cu.build_polymer_material("Mat_ChinCup_Leather", _hex_to_lin("#1B1D1B"), roughness=0.64, metallic=0.0, coat=0.05, grain_scale=340.0, bump_strength=0.16),
    }


def assign_material(obj: bpy.types.Object, mat: bpy.types.Material) -> None:
    obj.data.materials.clear()
    obj.data.materials.append(mat)


# ---------------------------------------------------------------------------
# 2. Parametric FAST High-Cut Helmet Shell Math (fitted to base_body.blend)
# ---------------------------------------------------------------------------

HELMET_CY = -0.028
HELMET_CZ = 1.720
HELMET_OUTER_CROWN_Z = 1.890  # Crown Velcro apex lands at ~1.8925 m (target 1.890-1.895 m)


def helmet_rim_z(abs_deg: float) -> float:
    """High-cut Ops-Core FAST lower rim elevation Z(m) — strictly C1-smooth across 38/68/106/136 deg."""
    z_front = 1.765
    z_ear_arch = 1.789
    z_rear = 1.703
    if abs_deg <= 38.0:
        return z_front
    elif abs_deg <= 68.0:
        return z_front + (z_ear_arch - z_front) * _smoothstep(38.0, 68.0, abs_deg)
    elif abs_deg <= 106.0:
        return z_ear_arch + 0.003 * _smoothstep(68.0, 87.0, abs_deg) * (1.0 - _smoothstep(87.0, 106.0, abs_deg))
    elif abs_deg <= 136.0:
        return z_ear_arch + (z_rear - z_ear_arch) * _smoothstep(106.0, 136.0, abs_deg)
    else:
        return z_rear - 0.003 * _smoothstep(136.0, 180.0, abs_deg)


def helmet_outer_point(theta_rad: float, v: float) -> Vector:
    """Outer surface point on FAST shell: theta=0 front(-Y), +pi/2 left(+X), pi back(+Y); v=0 rim -> 1 crown."""
    abs_deg = abs(math.degrees(theta_rad))
    z_rim = helmet_rim_z(abs_deg)
    s = math.sin(v * math.pi * 0.5)
    c = math.cos(v * math.pi * 0.5)
    z = z_rim + (HELMET_OUTER_CROWN_Z - z_rim) * (s ** 0.88)

    rx_base = 0.1075
    ry_front = 0.1310
    ry_back = 0.1380

    flare_t = (1.0 - _smoothstep(0.0, 0.22, v)) ** 1.35
    front_weight = max(0.0, math.cos(theta_rad)) ** 2.2
    back_weight = max(0.0, -math.cos(theta_rad)) ** 1.8
    side_weight = math.sin(theta_rad) ** 2

    flare_r = flare_t * (0.0080 * front_weight + 0.0090 * back_weight + 0.0030 * side_weight)
    dome_full = c ** 0.80
    ca, sa = math.cos(theta_rad), math.sin(theta_rad)
    ry = ry_front if ca >= 0.0 else ry_back

    p_exp = 2.0 / 2.18
    sx_unit = math.copysign(abs(sa) ** p_exp, sa)
    sy_unit = math.copysign(abs(ca) ** p_exp, ca)

    side_bulge = 1.0 + 0.04 * (1.0 - v) * side_weight * _smoothstep(0.0, 0.35, v)
    x = sx_unit * (rx_base * side_bulge * dome_full + flare_r)
    y = HELMET_CY - sy_unit * (ry * dome_full + flare_r)
    return Vector((x, y, z))


def helmet_outer_normal(theta_rad: float, v: float) -> Vector:
    eps_t = 0.008
    eps_v = 0.006
    p0 = helmet_outer_point(theta_rad, v)
    v1 = max(0.0, min(0.992, v + eps_v))
    pt = helmet_outer_point(theta_rad + eps_t, v) - p0
    pv = helmet_outer_point(theta_rad, v1) - p0
    n = pv.cross(pt)
    if n.length < 1e-8:
        return Vector((0.0, 0.0, 1.0))
    n.normalize()
    center_est = Vector((0.0, HELMET_CY, HELMET_CZ + 0.05))
    if n.dot(p0 - center_est) < 0.0:
        n.negate()
    return n


def solve_v_for_z(theta_rad: float, target_z: float) -> float:
    """Invert helmet_outer_point Z(theta, v) = target_z using bisection (guarantees dead-level straps!)."""
    lo, hi = 0.0, 0.995
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if helmet_outer_point(theta_rad, mid).z < target_z:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def build_helmet_shell_and_trim(col: bpy.types.Collection, mats: dict) -> tuple[bpy.types.Object, bpy.types.Object]:
    """Watertight solidified FAST ballistic shell (7.5 mm thick) + slimmer perimeter rubber rim trim."""
    n_az = 72
    n_lat = 20
    shell_thick = 0.0075

    bm = bmesh.new()
    outer_rings, inner_rings = [], []
    for j in range(n_lat):
        v = j / n_lat
        o_ring, i_ring = [], []
        for i in range(n_az):
            th = (2.0 * math.pi * i) / n_az
            if th > math.pi:
                th -= 2.0 * math.pi
            po = helmet_outer_point(th, v)
            no = helmet_outer_normal(th, v)
            o_ring.append(bm.verts.new(po))
            i_ring.append(bm.verts.new(po - no * shell_thick))
        outer_rings.append(o_ring)
        inner_rings.append(i_ring)

    top_out = bm.verts.new(Vector((0.0, HELMET_CY, HELMET_OUTER_CROWN_Z)))
    top_in = bm.verts.new(Vector((0.0, HELMET_CY, HELMET_OUTER_CROWN_Z - shell_thick)))
    for j in range(n_lat - 1):
        ro0, ro1 = outer_rings[j], outer_rings[j + 1]
        ri0, ri1 = inner_rings[j], inner_rings[j + 1]
        for i in range(n_az):
            ni = (i + 1) % n_az
            bm.faces.new((ro0[i], ro0[ni], ro1[ni], ro1[i]))
            bm.faces.new((ri0[ni], ri0[i], ri1[i], ri1[ni]))
    for i in range(n_az):
        ni = (i + 1) % n_az
        bm.faces.new((outer_rings[-1][i], outer_rings[-1][ni], top_out))
        bm.faces.new((inner_rings[-1][ni], inner_rings[-1][i], top_in))
        bm.faces.new((inner_rings[0][i], inner_rings[0][ni], outer_rings[0][ni], outer_rings[0][i]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Helmet_Shell")
    bm.to_mesh(mesh)
    bm.free()
    shell = bpy.data.objects.new("Helmet_Shell", mesh)
    col.objects.link(shell)
    assign_material(shell, mats["helmet"])
    cu.apply_smooth_by_angle(shell, angle_deg=42.0, weighted_normal=True)
    cu.unwrap_and_normalize_uv(shell, target_texel_density=1.0)

    # Slimmer refined perimeter rubber U-channel trim (~6.8 mm lip)
    bm_t = bmesh.new()
    prof = [
        (-0.0020, -0.0068),
        (0.0022, -0.0068),
        (0.0029, -0.0052),
        (0.0029, 0.0010),
        (0.0014, 0.0018),
        (-0.0024, 0.0018),
        (-0.0036, -0.0010),
        (-0.0032, -0.0052),
    ]
    trim_rings = []
    for i in range(n_az):
        th = (2.0 * math.pi * i) / n_az
        if th > math.pi:
            th -= 2.0 * math.pi
        p_rim = helmet_outer_point(th, 0.0)
        n_out = helmet_outer_normal(th, 0.0)
        p_next = helmet_outer_point(th + 0.02, 0.0)
        t_dir = (p_next - p_rim).normalized()
        up_dir = n_out.cross(t_dir).normalized()
        if up_dir.z < 0.0:
            up_dir.negate()
        n_orth = t_dir.cross(up_dir).normalized()
        if n_orth.dot(n_out) < 0.0:
            n_orth.negate()
        trim_rings.append([bm_t.verts.new(p_rim + n_orth * u + up_dir * w) for (u, w) in prof])
    m_p = len(prof)
    for i in range(n_az):
        ni = (i + 1) % n_az
        r0, r1 = trim_rings[i], trim_rings[ni]
        for k in range(m_p):
            nk = (k + 1) % m_p
            bm_t.faces.new((r0[k], r1[k], r1[nk], r0[nk]))
    bmesh.ops.recalc_face_normals(bm_t, faces=bm_t.faces)
    tmesh = bpy.data.meshes.new("Helmet_Rim_Trim")
    bm_t.to_mesh(tmesh)
    bm_t.free()
    trim = bpy.data.objects.new("Helmet_Rim_Trim", tmesh)
    col.objects.link(trim)
    assign_material(trim, mats["rubber"])
    cu.apply_smooth_by_angle(trim, angle_deg=45.0, weighted_normal=True)
    cu.unwrap_and_normalize_uv(trim, target_texel_density=1.0)
    return shell, trim


def build_interior_pads(col: bpy.types.Collection, mats: dict, head_bvh: BVHTree) -> bpy.types.Object:
    """7 beveled interior impact foam pads bridging scalp to inner helmet wall."""
    pads_spec = [
        ("crown", 0.0, 180.0, 0.72, 0.99),
        ("brow", 0.0, 56.0, 0.09, 0.34),
        ("side_L", 78.0, 44.0, 0.14, 0.48),
        ("side_R", -78.0, 44.0, 0.14, 0.48),
        ("parietal_L", 128.0, 38.0, 0.24, 0.56),
        ("parietal_R", -128.0, 38.0, 0.24, 0.56),
        ("occipital", 180.0, 54.0, 0.10, 0.38),
    ]
    bm_all = bmesh.new()
    for pname, tc_deg, tspan_deg, vlo, vhi in pads_spec:
        if pname == "crown":
            mat = Matrix.Translation((0.0, HELMET_CY, HELMET_OUTER_CROWN_Z - 0.024)) @ Matrix.Diagonal((0.092, 0.108, 0.032, 1.0))
            bmesh.ops.create_icosphere(bm_all, subdivisions=2, radius=0.5, matrix=mat)
            continue
        nu, nv = 6, 4
        outer_grid, inner_grid = [], []
        for iu in range(nu + 1):
            u = iu / nu
            th = math.radians(tc_deg - tspan_deg * 0.5 + tspan_deg * u)
            row_o, row_i = [], []
            for iv in range(nv + 1):
                v = vlo + (vhi - vlo) * (iv / nv)
                po = helmet_outer_point(th, v)
                no = helmet_outer_normal(th, v)
                p_wall = po - no * 0.0085
                loc, hnrm, _idx, _dist = head_bvh.find_nearest(p_wall)
                if loc is not None and (p_wall - loc).length < 0.045:
                    p_in = loc + hnrm.normalized() * 0.0018
                    if (p_wall - p_in).length > 0.026:
                        p_in = p_wall - no * 0.022
                    if (p_wall - p_in).dot(no) < 0.006:
                        p_in = p_wall - no * 0.010
                else:
                    p_in = p_wall - no * 0.018
                row_o.append(bm_all.verts.new(p_wall))
                row_i.append(bm_all.verts.new(p_in))
            outer_grid.append(row_o)
            inner_grid.append(row_i)
        for iu in range(nu):
            for iv in range(nv):
                bm_all.faces.new((outer_grid[iu][iv], outer_grid[iu + 1][iv], outer_grid[iu + 1][iv + 1], outer_grid[iu][iv + 1]))
                bm_all.faces.new((inner_grid[iu][iv + 1], inner_grid[iu + 1][iv + 1], inner_grid[iu + 1][iv], inner_grid[iu][iv]))
        for iu in range(nu):
            bm_all.faces.new((outer_grid[iu][0], inner_grid[iu][0], inner_grid[iu + 1][0], outer_grid[iu + 1][0]))
            bm_all.faces.new((outer_grid[iu + 1][nv], inner_grid[iu + 1][nv], inner_grid[iu][nv], outer_grid[iu][nv]))
        for iv in range(nv):
            bm_all.faces.new((inner_grid[0][iv], outer_grid[0][iv], outer_grid[0][iv + 1], inner_grid[0][iv + 1]))
            bm_all.faces.new((outer_grid[nu][iv], inner_grid[nu][iv], inner_grid[nu][iv + 1], outer_grid[nu][iv + 1]))
    bmesh.ops.recalc_face_normals(bm_all, faces=bm_all.faces)
    mesh = bpy.data.meshes.new("Helmet_Interior_Pads")
    bm_all.to_mesh(mesh)
    bm_all.free()
    obj = bpy.data.objects.new("Helmet_Interior_Pads", mesh)
    col.objects.link(obj)
    assign_material(obj, mats["foam"])
    cu.apply_smooth_by_angle(obj, angle_deg=48.0, weighted_normal=False)
    cu.unwrap_and_normalize_uv(obj, target_texel_density=1.0)
    return obj


# ---------------------------------------------------------------------------
# 3. Shell-Conforming Curved Panel Builder (Velcro, Rails, Loops)
# ---------------------------------------------------------------------------

def build_shell_patch(
    name: str,
    theta_deg_lo: float,
    theta_deg_hi: float,
    v_lo: float,
    v_hi: float,
    offset_m: float = 0.0005,
    thickness_m: float = 0.0022,
    nu: int = 10,
    nv: int = 8,
    chamfer_m: float = 0.0008,
    col: bpy.types.Collection | None = None,
    mat: bpy.types.Material | None = None,
    z_band: tuple[float, float] | None = None,
    theta_taper_fn=None,
) -> bpy.types.Object:
    """Build a crisp manifold curved panel lying flush on the FAST helmet outer surface.

    Optional `z_band=(z_lo, z_hi)` creates dead-level horizontal contours instead of following v!
    Optional `theta_taper_fn(w)` returns `(deg_lo, deg_hi)` for contoured shield/teardrop ARC wings!
    """
    bm = bmesh.new()
    outer_grid, inner_grid = [], []
    for iv in range(nv + 1):
        w = iv / nv
        t_lo, t_hi = theta_taper_fn(w) if theta_taper_fn else (theta_deg_lo, theta_deg_hi)
        row_o, row_i = [], []
        for iu in range(nu + 1):
            u = iu / nu
            th = math.radians(t_lo + (t_hi - t_lo) * u)
            if z_band is not None:
                z_val = z_band[0] + (z_band[1] - z_band[0]) * w
                v = solve_v_for_z(th, z_val)
            else:
                v = v_lo + (v_hi - v_lo) * w
            p = helmet_outer_point(th, v)
            n = helmet_outer_normal(th, v)
            edge_u = min(u, 1.0 - u)
            edge_w = min(w, 1.0 - w)
            t_loc = thickness_m if (edge_u > 0.0 and edge_w > 0.0) else max(0.0006, thickness_m - chamfer_m)
            row_i.append(bm.verts.new(p + n * offset_m))
            row_o.append(bm.verts.new(p + n * (offset_m + t_loc)))
        outer_grid.append(row_o)
        inner_grid.append(row_i)
    for iv in range(nv):
        for iu in range(nu):
            bm.faces.new((outer_grid[iv][iu], outer_grid[iv][iu + 1], outer_grid[iv + 1][iu + 1], outer_grid[iv + 1][iu]))
            bm.faces.new((inner_grid[iv + 1][iu], inner_grid[iv + 1][iu + 1], inner_grid[iv][iu + 1], inner_grid[iv][iu]))
    for iu in range(nu):
        bm.faces.new((outer_grid[0][iu], outer_grid[0][iu + 1], inner_grid[0][iu + 1], inner_grid[0][iu]))
        bm.faces.new((inner_grid[nv][iu], inner_grid[nv][iu + 1], outer_grid[nv][iu + 1], outer_grid[nv][iu]))
    for iv in range(nv):
        bm.faces.new((inner_grid[iv][0], outer_grid[iv][0], outer_grid[iv + 1][0], inner_grid[iv + 1][0]))
        bm.faces.new((outer_grid[iv][nu], inner_grid[iv][nu], inner_grid[iv + 1][nu], outer_grid[iv + 1][nu]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    (col or bpy.context.scene.collection).objects.link(obj)
    if mat:
        assign_material(obj, mat)
    return obj


def build_velcro_panels(col: bpy.types.Collection, mats: dict, shell_bvh: BVHTree) -> bpy.types.Object:
    """Loop-Velcro patches matching left_profile.jpg & back.jpg: smooth side rectangles + seamless crown arch."""
    parts = []
    # Sleeker contoured side Velcro patches matching refs/left_profile.jpg
    parts.append(build_shell_patch(
        "V_Side_L", 66.0, 114.0, 0.25, 0.62, offset_m=0.0002, thickness_m=0.0012, nu=12, nv=8, chamfer_m=0.0004,
        col=col, mat=mats["velcro"], z_band=(1.820, 1.860)
    ))
    parts.append(build_shell_patch(
        "V_Side_R", -114.0, -66.0, 0.25, 0.62, offset_m=0.0002, thickness_m=0.0012, nu=12, nv=8, chamfer_m=0.0004,
        col=col, mat=mats["velcro"], z_band=(1.820, 1.860)
    ))

    # Sleek thinner crown panel (narrower Y & trimmed arc so it does NOT look like an ear-to-ear mohawk!)
    bm_c = bmesh.new()
    nu, nv = 28, 6
    og, ig = [], []
    for iu in range(nu + 1):
        s = (iu / nu) * 2.0 - 1.0
        ang = s * math.radians(38.0)
        row_o, row_i = [], []
        for iv in range(nv + 1):
            w = (iv / nv) * 2.0 - 1.0
            y_target = HELMET_CY + w * 0.018
            origin = Vector((math.sin(ang) * 0.22, y_target, HELMET_CZ + math.cos(ang) * 0.25))
            target = Vector((0.0, y_target, HELMET_CZ + 0.02))
            direction = (target - origin).normalized()
            loc, nrm, _idx, _dist = shell_bvh.ray_cast(origin, direction, 0.40)
            if loc is None or nrm is None:
                loc = Vector((math.sin(ang) * 0.08, y_target, HELMET_OUTER_CROWN_Z - 0.02))
                nrm = Vector((math.sin(ang), 0.0, math.cos(ang))).normalized()
            nrm = nrm.normalized()
            if nrm.dot(-direction) < 0.0:
                nrm.negate()
            edge_w = min(iv / nv, 1.0 - iv / nv)
            t_loc = 0.0012 if edge_w > 0.0 else 0.0006
            row_i.append(bm_c.verts.new(loc + nrm * 0.0002))
            row_o.append(bm_c.verts.new(loc + nrm * (0.0002 + t_loc)))
        og.append(row_o)
        ig.append(row_i)
    for iu in range(nu):
        for iv in range(nv):
            bm_c.faces.new((og[iu][iv], og[iu + 1][iv], og[iu + 1][iv + 1], og[iu][iv + 1]))
            bm_c.faces.new((ig[iu][iv + 1], ig[iu + 1][iv + 1], ig[iu + 1][iv], ig[iu][iv]))
    for iu in range(nu):
        bm_c.faces.new((og[iu][0], ig[iu][0], ig[iu + 1][0], og[iu + 1][0]))
        bm_c.faces.new((og[iu + 1][nv], ig[iu + 1][nv], ig[iu][nv], og[iu][nv]))
    for iv in range(nv):
        bm_c.faces.new((ig[0][iv], og[0][iv], og[0][iv + 1], ig[0][iv + 1]))
        bm_c.faces.new((og[nu][iv], ig[nu][iv], ig[nu][iv + 1], og[nu][iv + 1]))
    bmesh.ops.recalc_face_normals(bm_c, faces=bm_c.faces)
    cmesh = bpy.data.meshes.new("V_Crown")
    bm_c.to_mesh(cmesh)
    bm_c.free()
    cobj = bpy.data.objects.new("V_Crown", cmesh)
    col.objects.link(cobj)
    assign_material(cobj, mats["velcro"])
    parts.append(cobj)

    joined = cu.join_objects(parts, "Helmet_Velcro_Panels")
    cu.apply_smooth_by_angle(joined, angle_deg=38.0, weighted_normal=True)
    cu.unwrap_and_normalize_uv(joined, target_texel_density=1.0)
    return joined


# ---------------------------------------------------------------------------
# 4. Contoured ARC Side Rails, Tapered Rear Wing, Hex Bolts & Slim Keeper Loops
# ---------------------------------------------------------------------------

def _create_hex_bolt(bm: bmesh.types.BMesh, center: Vector, normal: Vector, radius: float = 0.0044, height: float = 0.0030) -> None:
    q = normal.normalized().to_track_quat("Z", "X")
    base_m = Matrix.Translation(center) @ q.to_matrix().to_4x4()
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=12,
        radius1=radius * 1.18, radius2=radius * 1.14, depth=height * 0.40,
        matrix=base_m @ Matrix.Translation((0.0, 0.0, height * 0.20)),
    )
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=6,
        radius1=radius, radius2=radius * 0.88, depth=height * 0.80,
        matrix=base_m @ Matrix.Translation((0.0, 0.0, height * 0.65)),
    )


def build_arc_rails_and_hardware(col: bpy.types.Collection, mats: dict) -> tuple[bpy.types.Object, bpy.types.Object]:
    """Contoured Ops-Core ARC rails with tapered teardrop rear wings, sleek ribs & slim strap keepers."""
    rail_objs = []
    bolt_bm = bmesh.new()

    for side_label, sign in (("L", 1.0), ("R", -1.0)):
        # 1) Main horizontal upper rail track (dead-level Z band!)
        a_lo, a_hi = (54.0, 134.0) if sign > 0 else (-134.0, -54.0)
        track = build_shell_patch(
            f"ARC_Track_{side_label}", a_lo, a_hi, 0.0, 1.0,
            offset_m=0.0002, thickness_m=0.0056, nu=16, nv=4, chamfer_m=0.0012,
            col=col, mat=mats["rail"], z_band=(1.790, 1.816)
        )
        rail_objs.append(track)

        # Dovetail top/bottom flanges
        for tag, zb in (("Top", (1.810, 1.816)), ("Bot", (1.790, 1.796))):
            rail_objs.append(build_shell_patch(
                f"ARC_Lip{tag}_{side_label}",
                (64.0 if sign > 0 else -128.0), (128.0 if sign > 0 else -64.0),
                0.0, 1.0, offset_m=0.0054, thickness_m=0.0032, nu=12, nv=2, chamfer_m=0.0008,
                col=col, mat=mats["rail"], z_band=zb
            ))

        # 2) Front temple mounting tab + recessed hex screw
        fa_lo, fa_hi = (43.0, 58.0) if sign > 0 else (-58.0, -43.0)
        rail_objs.append(build_shell_patch(
            f"ARC_Front_{side_label}", fa_lo, fa_hi, 0.0, 1.0,
            offset_m=0.0002, thickness_m=0.0052, nu=6, nv=4, chamfer_m=0.0012,
            col=col, mat=mats["rail"], z_band=(1.776, 1.806)
        ))
        th_f = math.radians(sign * 50.0)
        vf = solve_v_for_z(th_f, 1.791)
        pf = helmet_outer_point(th_f, vf)
        nf = helmet_outer_normal(th_f, vf)
        _create_hex_bolt(bolt_bm, pf + nf * 0.0046, nf, radius=0.0043, height=0.0028)

        # 3) Sleek tapered teardrop rear wing (wider at upper rail arch, tapering around rear bolt boss!)
        def rear_taper(w: float, sgn: float = sign) -> tuple[float, float]:
            # w=0 bottom (Z=1.716), w=1 top (Z=1.806)
            inner = 148.0 - 7.0 * (1.0 - w) ** 1.4
            outer = 126.0 + 9.0 * (1.0 - w) ** 1.3
            lo_a, hi_a = outer, inner
            return (lo_a, hi_a) if sgn > 0 else (-hi_a, -lo_a)

        rail_objs.append(build_shell_patch(
            f"ARC_RearWing_{side_label}", 0.0, 0.0, 0.0, 1.0,
            offset_m=0.0002, thickness_m=0.0048, nu=10, nv=8, chamfer_m=0.0012,
            col=col, mat=mats["rail"], z_band=(1.716, 1.800), theta_taper_fn=rear_taper
        ))

        # Subtle molded vertical lightening slot ribs in upper wing (outer at 0.0066 m, cleanly BELOW strap!)
        for k_rib in range(3):
            def rib_taper(w: float, idx: int = k_rib, sgn: float = sign) -> tuple[float, float]:
                center = 131.5 + idx * 5.8 - w * 2.5
                lo_a, hi_a = center - 1.15, center + 1.15
                return (lo_a, hi_a) if sgn > 0 else (-hi_a, -lo_a)
            rail_objs.append(build_shell_patch(
                f"ARC_Rib_{side_label}_{k_rib}", 0.0, 0.0, 0.0, 1.0,
                offset_m=0.0048, thickness_m=0.0018, nu=2, nv=4, chamfer_m=0.0004,
                col=col, mat=mats["rail"], z_band=(1.748, 1.792), theta_taper_fn=rib_taper
            ))

        # Rear mounting circular boss + hex bolt
        th_r = math.radians(sign * 140.0)
        vr = solve_v_for_z(th_r, 1.737)
        pr = helmet_outer_point(th_r, vr)
        nr = helmet_outer_normal(th_r, vr)
        q_r = nr.to_track_quat("Z", "X")
        bm_boss = bmesh.new()
        bmesh.ops.create_cone(
            bm_boss, cap_ends=True, cap_tris=False, segments=16,
            radius1=0.0102, radius2=0.0080, depth=0.0056,
            matrix=Matrix.Translation(pr + nr * 0.0052) @ q_r.to_matrix().to_4x4(),
        )
        bmesh.ops.recalc_face_normals(bm_boss, faces=bm_boss.faces)
        boss_m = bpy.data.meshes.new(f"ARC_Boss_{side_label}")
        bm_boss.to_mesh(boss_m)
        bm_boss.free()
        boss_o = bpy.data.objects.new(f"ARC_Boss_{side_label}", boss_m)
        col.objects.link(boss_o)
        assign_material(boss_o, mats["rail"])
        rail_objs.append(boss_o)
        _create_hex_bolt(bolt_bm, pr + nr * 0.0076, nr, radius=0.0044, height=0.0030)

        # 4) Slim beveled vertical goggle-strap keeper loop (tunnel inner at 0.0092 m clears rear strap 0.0076 m!)
        ka_lo, ka_hi = (154.0, 158.5) if sign > 0 else (-158.5, -154.0)
        rail_objs.append(build_shell_patch(
            f"StrapKeeper_{side_label}", ka_lo, ka_hi, 0.0, 1.0,
            offset_m=0.0092, thickness_m=0.0030, nu=3, nv=4, chamfer_m=0.0007,
            col=col, mat=mats["rail"], z_band=(1.747, 1.793)
        ))
        for zb in ((1.746, 1.752), (1.788, 1.794)):
            rail_objs.append(build_shell_patch(
                f"StrapKeeperFoot_{side_label}_{zb[0]:.3f}", ka_lo, ka_hi, 0.0, 1.0,
                offset_m=0.0002, thickness_m=0.0102, nu=3, nv=2, chamfer_m=0.0004,
                col=col, mat=mats["rail"], z_band=zb
            ))

    rails = cu.join_objects(rail_objs, "Helmet_ARC_Rails")
    cu.apply_smooth_by_angle(rails, angle_deg=34.0, weighted_normal=True)
    cu.unwrap_and_normalize_uv(rails, target_texel_density=1.0)

    bmesh.ops.recalc_face_normals(bolt_bm, faces=bolt_bm.faces)
    bm_m = bpy.data.meshes.new("Helmet_Hardware_Bolts")
    bolt_bm.to_mesh(bm_m)
    bolt_bm.free()
    bolts = bpy.data.objects.new("Helmet_Hardware_Bolts", bm_m)
    col.objects.link(bolts)
    assign_material(bolts, mats["gunmetal"])
    cu.apply_smooth_by_angle(bolts, angle_deg=38.0, weighted_normal=True)
    cu.unwrap_and_normalize_uv(bolts, target_texel_density=1.0)
    return rails, bolts


# ---------------------------------------------------------------------------
# 5. Sleek Stowed Ballistic Goggles + Clear Lens + Dead-Level Elastic Strap
# ---------------------------------------------------------------------------

def _goggle_profile_z(u: float) -> tuple[float, float]:
    """Sleek low-profile tactical goggles silhouette Z(u) for u in [-1, 1] across brow.

    Lowered closer to helmet brow lip + smooth rounded upside-down-U nose arch (zero pointy spike!)
    matching refs/front.jpg & refs/three_quarter.jpg!
    """
    au = abs(u)
    # Soft rounded U-shaped nose bridge arch across center (smooth cosine bell!)
    nose_arch = 0.021 * (max(0.0, math.cos(min(1.0, au / 0.36) * math.pi * 0.5)) ** 1.6)
    corner_rise = 0.008 * (au ** 2.6)
    z_bot = 1.778 + nose_arch + corner_rise
    # Flatter soft-rectangular brow top curve matching classic ESS Profile NVG goggles
    z_top = 1.842 - 0.011 * (au ** 2.8)
    return z_bot, z_top


def _goggle_surface_point(u: float, t_height: float, out_offset: float) -> tuple[Vector, Vector]:
    th = math.radians(u * 43.0)
    z_bot, z_top = _goggle_profile_z(u)
    z_val = z_bot + (z_top - z_bot) * t_height
    v = solve_v_for_z(th, z_val)
    p = helmet_outer_point(th, v)
    # Strictly C-infinity smooth outward ellipsoidal dome normal (ZERO rim-derivative spikes!)
    n = Vector((p.x / (0.1075 * 0.1075), (p.y - HELMET_CY) / (0.1310 * 0.1310), (p.z - HELMET_CZ) / (0.170 * 0.170))).normalized()
    return p + n * out_offset, n


def build_goggles(col: bpy.types.Collection, mats: dict) -> list[bpy.types.Object]:
    """Build sleek low-profile goggle TPU frame (pure smooth loft), separate rounded strap lugs & vents, foam seal, dark inner recess, smoked dual-sided lens, & dead-level strap."""
    n_loop = 128

    def loop_uv(idx: int) -> tuple[float, float]:
        ang = (2.0 * math.pi * idx) / n_loop
        ca, sa = math.cos(ang), math.sin(ang)
        # Smooth squircle via radial L-p norm (ZERO infinite-derivative pinch at poles!)
        p_norm = 3.0
        denom = (abs(ca) ** p_norm + abs(sa) ** p_norm) ** (1.0 / p_norm)
        u = ca / max(1e-6, denom)
        s_raw = sa / max(1e-6, denom)
        return u, 0.5 + 0.5 * s_raw

    def map_ring(u0: float, t0: float, fu: float, fh: float) -> tuple[float, float]:
        tc = 0.50
        return u0 * fu, tc + (t0 - tc) * fh

    # ---- Goggle Frame (100% pure smooth closed loft — ZERO embedded cubes/bevels!) ----
    bm_f = bmesh.new()
    prof_rings = []
    ring_pts_check = []
    section_defs = [
        (1.02, 1.03, 0.003),   # outer back
        (1.03, 1.04, 0.011),   # outer mid
        (1.00, 1.00, 0.022),   # outer front chamfer
        (0.94, 0.91, 0.026),   # front bezel rim peak
        (0.88, 0.82, 0.023),   # inner bezel
        (0.87, 0.80, 0.015),   # lens recess groove
        (0.89, 0.83, 0.003),   # inner back
    ]
    for i in range(n_loop):
        u0, t0 = loop_uv(i)
        rv = []
        rp = []
        for fu, fh, off in section_defs:
            su, st = map_ring(u0, t0, fu, fh)
            pt, _n = _goggle_surface_point(su, st, off)
            rv.append(bm_f.verts.new(pt))
            rp.append(pt)
        prof_rings.append(rv)
        ring_pts_check.append(rp)

    # Guard: guarantee zero spiky edge jumps anywhere around the frame perimeter!
    max_step = max(
        (ring_pts_check[(i + 1) % n_loop][k] - ring_pts_check[i][k]).length
        for i in range(n_loop) for k in range(len(section_defs))
    )
    assert max_step < 0.008, f"Goggles_Frame spike detected: max_step={max_step:.4f}m"

    ns = len(section_defs)
    for i in range(n_loop):
        ni = (i + 1) % n_loop
        r0, r1 = prof_rings[i], prof_rings[ni]
        for k in range(ns):
            nk = (k + 1) % ns
            bm_f.faces.new((r0[k], r1[k], r1[nk], r0[nk]))

    bmesh.ops.recalc_face_normals(bm_f, faces=bm_f.faces)
    fm = bpy.data.meshes.new("Goggles_Frame")
    bm_f.to_mesh(fm)
    bm_f.free()
    frame_obj = bpy.data.objects.new("Goggles_Frame", fm)
    col.objects.link(frame_obj)
    assign_material(frame_obj, mats["goggle_frame"])
    cu.apply_smooth_by_angle(frame_obj, angle_deg=55.0, weighted_normal=False)
    cu.unwrap_and_normalize_uv(frame_obj, target_texel_density=1.0)

    # ---- Separate Smooth Rounded Strap Outrigger Pills (flush behind strap end, ZERO frame spikes!) ----
    bm_lg = bmesh.new()
    for sign in (-1.0, 1.0):
        p_lug, n_lug = _goggle_surface_point(sign * 0.99, 0.50, 0.0085)
        n_horiz = Vector((n_lug.x, n_lug.y, 0.0)).normalized()
        up_l = Vector((0.0, 0.0, 1.0))
        t_side = n_horiz.cross(up_l).normalized()
        rot_l = Matrix((
            (t_side.x, n_horiz.x, up_l.x, 0.0),
            (t_side.y, n_horiz.y, up_l.y, 0.0),
            (t_side.z, n_horiz.z, up_l.z, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ))
        # Smooth cylindrical pill (zero sharp box corners sticking past bezel!)
        bmesh.ops.create_cone(
            bm_lg, cap_ends=True, cap_tris=False, segments=16,
            radius1=0.0062, radius2=0.0062, depth=0.028,
            matrix=Matrix.Translation(p_lug) @ rot_l,
        )
    bmesh.ops.recalc_face_normals(bm_lg, faces=bm_lg.faces)
    lgm = bpy.data.meshes.new("Goggles_StrapLugs")
    bm_lg.to_mesh(lgm)
    bm_lg.free()
    lug_obj = bpy.data.objects.new("Goggles_StrapLugs", lgm)
    col.objects.link(lug_obj)
    assign_material(lug_obj, mats["goggle_frame"])
    cu.apply_smooth_by_angle(lug_obj, angle_deg=55.0, weighted_normal=False)
    cu.unwrap_and_normalize_uv(lug_obj, target_texel_density=1.0)

    # ---- Separate Subtle Top Perimeter Louver Vent Ribs ----
    bm_vt = bmesh.new()
    for k_v in range(5):
        u_v = -0.56 + k_v * 0.28
        p_v, n_v = _goggle_surface_point(u_v, 0.985, 0.013)
        q_v = n_v.to_track_quat("Y", "Z")
        res = bmesh.ops.create_cube(
            bm_vt, size=1.0,
            matrix=Matrix.Translation(p_v + Vector((0.0, 0.0, 0.0018))) @ q_v.to_matrix().to_4x4() @ Matrix.Diagonal((0.011, 0.007, 0.0024, 1.0))
        )
        ve = list({e for v in res["verts"] for e in v.link_edges})
        bmesh.ops.bevel(bm_vt, geom=ve, offset=0.0006, segments=1, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm_vt, faces=bm_vt.faces)
    vtm = bpy.data.meshes.new("Goggles_Vents")
    bm_vt.to_mesh(vtm)
    bm_vt.free()
    vt_obj = bpy.data.objects.new("Goggles_Vents", vtm)
    col.objects.link(vt_obj)
    assign_material(vt_obj, mats["goggle_frame"])
    cu.apply_smooth_by_angle(vt_obj, angle_deg=45.0, weighted_normal=False)
    cu.unwrap_and_normalize_uv(vt_obj, target_texel_density=1.0)

    # ---- Soft Closed-Cell Foam Gasket bridging Frame rear -> Helmet Shell flush ----
    bm_gm = bmesh.new()
    gm_defs = [
        (1.00, 1.01, -0.0018),
        (1.01, 1.02, 0.0052),
        (0.90, 0.84, 0.0052),
        (0.89, 0.83, -0.0018),
    ]
    gm_rings = []
    for i in range(n_loop):
        u0, t0 = loop_uv(i)
        rv = []
        for fu, fh, off in gm_defs:
            su, st = map_ring(u0, t0, fu, fh)
            pt, _n = _goggle_surface_point(su, st, off)
            rv.append(bm_gm.verts.new(pt))
        gm_rings.append(rv)
    for i in range(n_loop):
        ni = (i + 1) % n_loop
        r0, r1 = gm_rings[i], gm_rings[ni]
        for k in range(4):
            nk = (k + 1) % 4
            bm_gm.faces.new((r0[k], r1[k], r1[nk], r0[nk]))
    bmesh.ops.recalc_face_normals(bm_gm, faces=bm_gm.faces)
    gm = bpy.data.meshes.new("Goggles_Foam")
    bm_gm.to_mesh(gm)
    bm_gm.free()
    foam_obj = bpy.data.objects.new("Goggles_Foam", gm)
    col.objects.link(foam_obj)
    assign_material(foam_obj, mats["foam"])
    cu.apply_smooth_by_angle(foam_obj, angle_deg=48.0, weighted_normal=False)
    cu.unwrap_and_normalize_uv(foam_obj, target_texel_density=1.0)

    # ---- Dark Matte Inner Recess Backing Plate (so smoked lens shows recessed dark interior, NOT slate shell!) ----
    bm_bk = bmesh.new()
    nu_b, nv_b = 40, 12
    bk_out, bk_in = [], []
    for iu in range(nu_b + 1):
        u = (iu / nu_b) * 2.0 - 1.0
        su = u * 0.89
        ro, ri = [], []
        for iv in range(nv_b + 1):
            t_raw = iv / nv_b
            st = 0.50 + (t_raw - 0.5) * 0.82
            p_o, n_o = _goggle_surface_point(su, st, 0.0040)
            p_i = p_o - n_o * 0.0022
            ro.append(bm_bk.verts.new(p_o))
            ri.append(bm_bk.verts.new(p_i))
        bk_out.append(ro)
        bk_in.append(ri)
    for iu in range(nu_b):
        for iv in range(nv_b):
            bm_bk.faces.new((bk_out[iu][iv], bk_out[iu + 1][iv], bk_out[iu + 1][iv + 1], bk_out[iu][iv + 1]))
            bm_bk.faces.new((bk_in[iu][iv + 1], bk_in[iu + 1][iv + 1], bk_in[iu + 1][iv], bk_in[iu][iv]))
    for iu in range(nu_b):
        bm_bk.faces.new((bk_out[iu][0], bk_in[iu][0], bk_in[iu + 1][0], bk_out[iu + 1][0]))
        bm_bk.faces.new((bk_out[iu + 1][nv_b], bk_in[iu + 1][nv_b], bk_in[iu][nv_b], bk_out[iu][nv_b]))
    for iv in range(nv_b):
        bm_bk.faces.new((bk_in[0][iv], bk_out[0][iv], bk_out[0][iv + 1], bk_in[0][iv + 1]))
        bm_bk.faces.new((bk_out[nu_b][iv], bk_in[nu_b][iv], bk_in[nu_b][iv + 1], bk_out[nu_b][iv + 1]))
    bmesh.ops.recalc_face_normals(bm_bk, faces=bm_bk.faces)
    bkm = bpy.data.meshes.new("Goggles_InnerRecess")
    bm_bk.to_mesh(bkm)
    bm_bk.free()
    bk_obj = bpy.data.objects.new("Goggles_InnerRecess", bkm)
    col.objects.link(bk_obj)
    assign_material(bk_obj, mats["foam"])
    cu.apply_smooth_by_angle(bk_obj, angle_deg=55.0, weighted_normal=False)
    cu.unwrap_and_normalize_uv(bk_obj, target_texel_density=1.0)

    # ---- High-Res Curved Smoked Polycarbonate Visor Lens (real 2.0 mm dual-sided glass!) ----
    bm_l = bmesh.new()
    nu_l, nv_l = 48, 16
    outer_l, inner_l = [], []
    for iu in range(nu_l + 1):
        u = (iu / nu_l) * 2.0 - 1.0
        su = u * 0.905
        ro, ri = [], []
        for iv in range(nv_l + 1):
            t_raw = iv / nv_l
            st = 0.50 + (t_raw - 0.5) * 0.84
            dome_bow = 0.0038 * (1.0 - u * u) * math.sin(t_raw * math.pi)
            p_out, n_out = _goggle_surface_point(su, st, 0.0195 + dome_bow)
            p_in = p_out - n_out * 0.0020
            ro.append(bm_l.verts.new(p_out))
            ri.append(bm_l.verts.new(p_in))
        outer_l.append(ro)
        inner_l.append(ri)
    for iu in range(nu_l):
        for iv in range(nv_l):
            bm_l.faces.new((outer_l[iu][iv], outer_l[iu + 1][iv], outer_l[iu + 1][iv + 1], outer_l[iu][iv + 1]))
            bm_l.faces.new((inner_l[iu][iv + 1], inner_l[iu + 1][iv + 1], inner_l[iu + 1][iv], inner_l[iu][iv]))
    for iu in range(nu_l):
        bm_l.faces.new((outer_l[iu][0], inner_l[iu][0], inner_l[iu + 1][0], outer_l[iu + 1][0]))
        bm_l.faces.new((outer_l[iu + 1][nv_l], inner_l[iu + 1][nv_l], inner_l[iu][nv_l], outer_l[iu][nv_l]))
    for iv in range(nv_l):
        bm_l.faces.new((inner_l[0][iv], outer_l[0][iv], outer_l[0][iv + 1], inner_l[0][iv + 1]))
        bm_l.faces.new((outer_l[nu_l][iv], inner_l[nu_l][iv], inner_l[nu_l][iv + 1], outer_l[nu_l][iv + 1]))
    bmesh.ops.recalc_face_normals(bm_l, faces=bm_l.faces)
    lm = bpy.data.meshes.new("Goggles_Lens")
    bm_l.to_mesh(lm)
    bm_l.free()
    lens_obj = bpy.data.objects.new("Goggles_Lens", lm)
    col.objects.link(lens_obj)
    assign_material(lens_obj, mats["goggle_lens"])
    cu.apply_smooth_by_angle(lens_obj, angle_deg=65.0, weighted_normal=False)
    cu.unwrap_and_normalize_uv(lens_obj, target_texel_density=1.0)

    # ---- Dead-Level Thick Woven Elastic Wrap-Around Goggle Strap (tucked cleanly into ±40 deg lugs!) ----
    pts_s, nrms_s = [], []
    n_seg = 96
    for i in range(n_seg + 1):
        u = i / n_seg
        th_deg = 40.5 + u * (360.0 - 81.0)
        th_signed = th_deg if th_deg <= 180.0 else th_deg - 360.0
        th = math.radians(th_signed)
        adeg = abs(th_signed)

        back_drop = _smoothstep(48.0, 108.0, adeg)
        z_strap = 1.802 * (1.0 - back_drop) + 1.770 * back_drop
        v = solve_v_for_z(th, z_strap)
        p = helmet_outer_point(th, v)
        n_horiz = Vector((p.x, p.y - HELMET_CY, 0.0)).normalized()

        side_clear = 0.0056 * (1.0 - _smoothstep(147.0, 154.0, adeg))
        off = 0.0058 + side_clear
        pts_s.append(p + n_horiz * off)
        nrms_s.append(n_horiz)

    strap_obj = cu.create_strap_along_points(
        "Goggles_Strap", pts_s, nrms_s, width=0.026, thickness=0.0036, bevel_segments=1, col=col
    )
    assign_material(strap_obj, mats["elastic"])
    cu.apply_smooth_by_angle(strap_obj, angle_deg=42.0, weighted_normal=True)
    cu.unwrap_and_normalize_uv(strap_obj, target_texel_density=1.0)

    return [frame_obj, lug_obj, vt_obj, foam_obj, bk_obj, lens_obj, strap_obj]


# ---------------------------------------------------------------------------
# 6. Peltor ComTac Headset (Rounded Swivel Puck, Smooth Spline Wires, Sculpted Earcups, Left Boom Mic)
# ---------------------------------------------------------------------------

def build_comtac_and_boom_mic(col: bpy.types.Collection, mats: dict, head_bvh: BVHTree) -> list[bpy.types.Object]:
    objs = []
    ear_cy = -0.020
    ear_cz = 1.718

    for side_label, sign in (("L", 1.0), ("R", -1.0)):
        # 1) Sleek rounded oval ARC rail swivel adapter puck (NOT a square block!)
        th_m = math.radians(sign * 88.0)
        vm = solve_v_for_z(th_m, 1.805)
        p_mount = helmet_outer_point(th_m, vm)
        n_mount = helmet_outer_normal(th_m, vm)
        q_m = n_mount.to_track_quat("Z", "X")

        bm_m = bmesh.new()
        # Rounded stadium clamp base (proud of Goggles_Strap outer face at 0.0126 m!)
        base_m = Matrix.Translation(p_mount + n_mount * 0.0145) @ q_m.to_matrix().to_4x4()
        bmesh.ops.create_cone(
            bm_m, cap_ends=True, cap_tris=False, segments=20,
            radius1=0.017, radius2=0.0155, depth=0.013,
            matrix=base_m @ Matrix.Diagonal((0.92, 1.25, 1.0, 1.0)),
        )
        # Turret boss
        bmesh.ops.create_cone(
            bm_m, cap_ends=True, cap_tris=False, segments=18,
            radius1=0.0130, radius2=0.0115, depth=0.008,
            matrix=Matrix.Translation(p_mount + n_mount * 0.0225) @ q_m.to_matrix().to_4x4(),
        )
        # Lower wire-socket bar
        res_sb = bmesh.ops.create_cube(
            bm_m, size=1.0,
            matrix=base_m @ Matrix.Translation((0.0, -0.018, -0.002)) @ Matrix.Diagonal((0.022, 0.012, 0.012, 1.0))
        )
        sb_edges = list({e for v in res_sb["verts"] for e in v.link_edges})
        bmesh.ops.bevel(bm_m, geom=sb_edges, offset=0.0018, segments=2, affect="EDGES", clamp_overlap=True)
        bmesh.ops.recalc_face_normals(bm_m, faces=bm_m.faces)
        mm = bpy.data.meshes.new(f"ComTac_Mount_{side_label}")
        bm_m.to_mesh(mm)
        bm_m.free()
        m_obj = bpy.data.objects.new(f"ComTac_Mount_{side_label}", mm)
        col.objects.link(m_obj)
        assign_material(m_obj, mats["rail"])
        cu.apply_smooth_by_angle(m_obj, angle_deg=40.0, weighted_normal=True)
        cu.unwrap_and_normalize_uv(m_obj, target_texel_density=1.0)
        objs.append(m_obj)

        bm_s = bmesh.new()
        _create_hex_bolt(bm_s, p_mount + n_mount * 0.0260, n_mount, radius=0.0038, height=0.0026)
        bmesh.ops.recalc_face_normals(bm_s, faces=bm_s.faces)
        sm = bpy.data.meshes.new(f"ComTac_Screw_{side_label}")
        bm_s.to_mesh(sm)
        bm_s.free()
        s_obj = bpy.data.objects.new(f"ComTac_Screw_{side_label}", sm)
        col.objects.link(s_obj)
        assign_material(s_obj, mats["gunmetal"])
        objs.append(s_obj)

        # 2) Contoured Peltor ComTac olive earcup + smoothly sculpted rounded battery blister & mic dome!
        cup_ry = 0.036
        cup_rz = 0.044
        cup_inner_x = sign * 0.095

        bm_c = bmesh.new()
        n_ring = 32
        stations = [
            (0.000, 1.00, 1.00, 0.0),
            (0.006, 1.03, 1.03, 0.0),
            (0.017, 0.96, 0.97, -0.002),
            (0.026, 0.80, 0.82, -0.003),
            (0.031, 0.56, 0.60, -0.003),
        ]
        rings_c = []
        for dx, sy, sz, dy_off in stations:
            pts = []
            for k in range(n_ring):
                ang = (2.0 * math.pi * k) / n_ring
                ca, sa = math.cos(ang), math.sin(ang)
                p_exp = 2.0 / 2.65
                yy = ear_cy + dy_off + math.copysign(abs(ca) ** p_exp, ca) * (cup_ry * sy)
                zz = ear_cz + math.copysign(abs(sa) ** p_exp, sa) * (cup_rz * sz)
                cant = -0.0035 * (zz - ear_cz) / cup_rz
                xx = cup_inner_x + sign * (dx + cant)
                pts.append(bm_c.verts.new(Vector((xx, yy, zz))))
            rings_c.append(pts)
        for r0, r1 in zip(rings_c[:-1], rings_c[1:]):
            for k in range(n_ring):
                nk = (k + 1) % n_ring
                if sign > 0:
                    bm_c.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
                else:
                    bm_c.faces.new((r0[nk], r0[k], r1[k], r1[nk]))
        inner_center = bm_c.verts.new(Vector((cup_inner_x, ear_cy, ear_cz)))
        outer_center = bm_c.verts.new(Vector((cup_inner_x + sign * 0.032, ear_cy - 0.003, ear_cz)))
        for k in range(n_ring):
            nk = (k + 1) % n_ring
            if sign > 0:
                bm_c.faces.new((rings_c[0][nk], rings_c[0][k], inner_center))
                bm_c.faces.new((rings_c[-1][k], rings_c[-1][nk], outer_center))
            else:
                bm_c.faces.new((rings_c[0][k], rings_c[0][nk], inner_center))
                bm_c.faces.new((rings_c[-1][nk], rings_c[-1][k], outer_center))

        bmesh.ops.recalc_face_normals(bm_c, faces=bm_c.faces)
        cm = bpy.data.meshes.new(f"ComTac_Earcup_{side_label}")
        bm_c.to_mesh(cm)
        bm_c.free()
        cup_obj = bpy.data.objects.new(f"ComTac_Earcup_{side_label}", cm)
        col.objects.link(cup_obj)
        assign_material(cup_obj, mats["comtac_olive"])
        cu.apply_smooth_by_angle(cup_obj, angle_deg=60.0, weighted_normal=False)
        cu.unwrap_and_normalize_uv(cup_obj, target_texel_density=1.0)
        objs.append(cup_obj)

        # Cleanly beveled separate battery housing + upper ambient-mic dome (zero shell normal pinching!)
        bm_hd = bmesh.new()
        bat_m = (
            Matrix.Translation((cup_inner_x + sign * 0.029, ear_cy - 0.003, ear_cz - 0.015))
            @ Matrix.Diagonal((0.013, 0.052, 0.025, 1.0))
        )
        res_b = bmesh.ops.create_cube(bm_hd, size=1.0, matrix=bat_m)
        be = list({e for v in res_b["verts"] for e in v.link_edges})
        bmesh.ops.bevel(bm_hd, geom=be, offset=0.0046, segments=3, affect="EDGES", clamp_overlap=True)

        mic_m = (
            Matrix.Translation((cup_inner_x + sign * 0.027, ear_cy - 0.015, ear_cz + 0.018))
            @ Matrix.Diagonal((0.009, 0.015, 0.013, 1.0))
        )
        res_m = bmesh.ops.create_cube(bm_hd, size=1.0, matrix=mic_m)
        me = list({e for v in res_m["verts"] for e in v.link_edges})
        bmesh.ops.bevel(bm_hd, geom=me, offset=0.0034, segments=3, affect="EDGES", clamp_overlap=True)

        bmesh.ops.recalc_face_normals(bm_hd, faces=bm_hd.faces)
        hdm = bpy.data.meshes.new(f"ComTac_HousingDetails_{side_label}")
        bm_hd.to_mesh(hdm)
        bm_hd.free()
        hd_obj = bpy.data.objects.new(f"ComTac_HousingDetails_{side_label}", hdm)
        col.objects.link(hd_obj)
        assign_material(hd_obj, mats["comtac_olive"])
        cu.apply_smooth_by_angle(hd_obj, angle_deg=55.0, weighted_normal=False)
        cu.unwrap_and_normalize_uv(hd_obj, target_texel_density=1.0)
        objs.append(hd_obj)

        # Recessed low-profile dark rubberized +/- buttons on battery blister face (NO protruding pegs!)
        bm_bt = bmesh.new()
        for dy_b in (-0.007, 0.006):
            res_bt = bmesh.ops.create_cube(
                bm_bt, size=1.0,
                matrix=Matrix.Translation((cup_inner_x + sign * 0.036, ear_cy + dy_b, ear_cz - 0.015))
                @ Matrix.Diagonal((0.0030, 0.0065, 0.0075, 1.0)),
            )
            bte = list({e for v in res_bt["verts"] for e in v.link_edges})
            bmesh.ops.bevel(bm_bt, geom=bte, offset=0.0010, segments=2, affect="EDGES", clamp_overlap=True)
        bmesh.ops.recalc_face_normals(bm_bt, faces=bm_bt.faces)
        btm = bpy.data.meshes.new(f"ComTac_Btns_{side_label}")
        bm_bt.to_mesh(btm)
        bm_bt.free()
        bto = bpy.data.objects.new(f"ComTac_Btns_{side_label}", btm)
        col.objects.link(bto)
        assign_material(bto, mats["rubber"])
        objs.append(bto)

        # 3) Matte-black acoustic gel ear-cushion ring sealing snugly to skull around ear
        bm_q = bmesh.new()
        n_q, n_sec = 28, 12
        q_rings = []
        for k in range(n_q):
            ang = (2.0 * math.pi * k) / n_q
            ca, sa = math.cos(ang), math.sin(ang)
            p_exp = 2.0 / 2.65
            uy = math.copysign(abs(ca) ** p_exp, ca)
            uz = math.copysign(abs(sa) ** p_exp, sa)
            cy_pt = ear_cy + uy * (cup_ry * 0.88)
            cz_pt = ear_cz + uz * (cup_rz * 0.88)
            probe = Vector((sign * 0.088, cy_pt, cz_pt))
            loc, _hnrm, _idx, _dist = head_bvh.find_nearest(probe)
            in_x = max(0.068, min(0.083, abs(loc.x) - 0.0015)) if loc is not None else 0.075
            mid_x = sign * ((in_x + abs(cup_inner_x) + 0.002) * 0.5)
            half_wx = max(0.0085, (abs(cup_inner_x) + 0.002 - in_x) * 0.54)
            radial = Vector((0.0, uy, uz)).normalized()
            sec = []
            for j in range(n_sec):
                sa2 = (2.0 * math.pi * j) / n_sec
                px = mid_x + sign * math.cos(sa2) * half_wx
                py = cy_pt + radial.y * math.sin(sa2) * 0.0088
                pz = cz_pt + radial.z * math.sin(sa2) * 0.0088
                sec.append(bm_q.verts.new(Vector((px, py, pz))))
            q_rings.append(sec)
        for k in range(n_q):
            nk = (k + 1) % n_q
            r0, r1 = q_rings[k], q_rings[nk]
            for j in range(n_sec):
                nj = (j + 1) % n_sec
                bm_q.faces.new((r0[j], r1[j], r1[nj], r0[nj]))
        bmesh.ops.recalc_face_normals(bm_q, faces=bm_q.faces)
        qm = bpy.data.meshes.new(f"ComTac_EarPad_{side_label}")
        bm_q.to_mesh(qm)
        bm_q.free()
        q_obj = bpy.data.objects.new(f"ComTac_EarPad_{side_label}", qm)
        col.objects.link(q_obj)
        assign_material(q_obj, mats["rubber"])
        cu.apply_smooth_by_angle(q_obj, angle_deg=55.0, weighted_normal=False)
        cu.unwrap_and_normalize_uv(q_obj, target_texel_density=1.0)
        objs.append(q_obj)

        # 4) Silky-smooth Catmull-Rom spring-wire steel swivel arms (PROUD outside Goggles_Strap, ZERO clipping!)
        wire_objs = []
        p_root = p_mount + n_mount * 0.024
        for y_dir, y_target in (("F", ear_cy - 0.036), ("B", ear_cy + 0.032)):
            ctrl = [
                p_root + Vector((0.0, -0.007 if y_dir == "F" else 0.007, -0.011)),
                Vector((sign * 0.129, ear_cy + (-0.016 if y_dir == "F" else 0.016), 1.781)),
                Vector((sign * 0.126, y_target, 1.752)),
                Vector((cup_inner_x + sign * 0.021, y_target, 1.730)),
                Vector((cup_inner_x + sign * 0.015, y_target, 1.719)),
            ]
            smooth_pts = _catmull_rom(ctrl, steps_per_seg=6)
            w = cu.create_tube_along_points(
                f"ComTac_Wire_{side_label}_{y_dir}", smooth_pts, radius=0.0021, sides=10, closed_caps=True, col=col
            )
            assign_material(w, mats["gunmetal"])
            wire_objs.append(w)

            bm_cl = bmesh.new()
            bmesh.ops.create_cube(
                bm_cl, size=1.0,
                matrix=Matrix.Translation((cup_inner_x + sign * 0.015, y_target, 1.719)) @ Matrix.Diagonal((0.009, 0.009, 0.015, 1.0))
            )
            bmesh.ops.bevel(bm_cl, geom=list(bm_cl.edges), offset=0.0020, segments=2, affect="EDGES", clamp_overlap=True)
            bmesh.ops.recalc_face_normals(bm_cl, faces=bm_cl.faces)
            clm = bpy.data.meshes.new(f"ComTac_Clip_{side_label}_{y_dir}")
            bm_cl.to_mesh(clm)
            bm_cl.free()
            clo = bpy.data.objects.new(f"ComTac_Clip_{side_label}_{y_dir}", clm)
            col.objects.link(clo)
            assign_material(clo, mats["rail"])
            objs.append(clo)

        # Symmetrical lower-front strain relief stub
        stub_pts = [
            Vector((cup_inner_x + sign * 0.020, ear_cy - 0.028, ear_cz - 0.022)),
            Vector((cup_inner_x + sign * 0.016, ear_cy - 0.036, ear_cz - 0.028)),
        ]
        stub = cu.create_tube_along_points(f"ComTac_Stub_{side_label}", stub_pts, radius=0.0044, sides=10, col=col)
        assign_material(stub, mats["rail"])
        objs.append(stub)

        wires_joined = cu.join_objects(wire_objs, f"ComTac_WireArms_{side_label}")
        cu.apply_smooth_by_angle(wires_joined, angle_deg=60.0, weighted_normal=False)
        cu.unwrap_and_normalize_uv(wires_joined, target_texel_density=1.0)
        objs.append(wires_joined)

    # ---- ASYMMETRIC BOOM MICROPHONE — LEFT (+X) SIDE ONLY! ----
    bm_kn = bmesh.new()
    p_pivot = Vector((0.123, ear_cy - 0.030, ear_cz - 0.014))
    bmesh.ops.create_cone(
        bm_kn, cap_ends=True, cap_tris=False, segments=16,
        radius1=0.0092, radius2=0.0080, depth=0.013,
        matrix=Matrix.Translation(p_pivot) @ Matrix.Rotation(math.pi * 0.5, 4, "Y"),
    )
    bmesh.ops.bevel(bm_kn, geom=list(bm_kn.edges), offset=0.0014, segments=2, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm_kn, faces=bm_kn.faces)
    knm = bpy.data.meshes.new("BoomMic_Pivot_L")
    bm_kn.to_mesh(knm)
    bm_kn.free()
    kno = bpy.data.objects.new("BoomMic_Pivot_L", knm)
    col.objects.link(kno)
    assign_material(kno, mats["rail"])
    cu.apply_smooth_by_angle(kno, angle_deg=42.0, weighted_normal=True)
    objs.append(kno)

    arm_curve = _catmull_rom([
        Vector((0.124, -0.050, 1.703)),
        Vector((0.115, -0.089, 1.682)),
        Vector((0.089, -0.127, 1.666)),
        Vector((0.060, -0.148, 1.659)),
        Vector((0.040, -0.153, 1.658)),
    ], steps_per_seg=6)
    radii = [0.0044 if i < 2 else (0.0033 if i > len(arm_curve) - 3 else 0.0026) for i in range(len(arm_curve))]
    mic_arm = cu.create_tube_along_points("BoomMic_Arm_L", arm_curve, radius=radii, sides=12, closed_caps=True, col=col)
    assign_material(mic_arm, mats["rubber"])
    cu.apply_smooth_by_angle(mic_arm, angle_deg=60.0, weighted_normal=False)
    cu.unwrap_and_normalize_uv(mic_arm, target_texel_density=1.0)
    objs.append(mic_arm)

    ws_dir = (arm_curve[-1] - arm_curve[-3]).normalized()
    ws_center = arm_curve[-1] + ws_dir * 0.011
    q_ws = ws_dir.to_track_quat("Z", "X")
    bm_w = bmesh.new()
    bmesh.ops.create_uvsphere(bm_w, u_segments=16, v_segments=12, radius=1.0)
    for v in bm_w.verts:
        taper = 1.0 - 0.14 * max(0.0, -v.co.z)
        v.co.x *= 0.0076 * taper
        v.co.y *= 0.0086 * taper
        v.co.z *= 0.0135
        v.co = ws_center + (q_ws.to_matrix() @ v.co)
    bmesh.ops.recalc_face_normals(bm_w, faces=bm_w.faces)
    wm = bpy.data.meshes.new("BoomMic_Windscreen_L")
    bm_w.to_mesh(wm)
    bm_w.free()
    wso = bpy.data.objects.new("BoomMic_Windscreen_L", wm)
    col.objects.link(wso)
    assign_material(wso, mats["foam"])
    cu.apply_smooth_by_angle(wso, angle_deg=65.0, weighted_normal=False)
    cu.unwrap_and_normalize_uv(wso, target_texel_density=1.0)
    objs.append(wso)

    return objs


# ---------------------------------------------------------------------------
# 7. Y-Webbing Chinstrap (Tucked Into Shell!), Split-Joined Chin Cup & Scalloped Occipital Dial
# ---------------------------------------------------------------------------

def _project_outside_head(pt: Vector, head_bvh: BVHTree, clearance: float = 0.0022) -> tuple[Vector, Vector]:
    loc, nrm, _idx, _dist = head_bvh.find_nearest(pt)
    if loc is None or nrm is None:
        return pt, Vector((pt.x, pt.y, 0.0)).normalized()
    n = nrm.normalized()
    if (pt - loc).dot(n) < clearance:
        return loc + n * clearance, n
    return pt, n


def _create_triglide_buckle(name: str, loc: Vector, normal: Vector, up_dir: Vector, width: float, height: float, thick: float, col: bpy.types.Collection, mat: bpy.types.Material) -> bpy.types.Object:
    bm = bmesh.new()
    n = normal.normalized()
    u = (up_dir - n * up_dir.dot(n)).normalized()
    r = u.cross(n).normalized()
    rot = Matrix(((r.x, n.x, u.x, 0.0), (r.y, n.y, u.y, 0.0), (r.z, n.z, u.z, 0.0), (0.0, 0.0, 0.0, 1.0)))
    bar_t = 0.0032
    h_thick = thick * 0.80
    bars = [
        ((0.0, 0.0, height * 0.5 - bar_t * 0.5), (width - bar_t * 1.4, h_thick, bar_t)),
        ((0.0, 0.0, -height * 0.5 + bar_t * 0.5), (width - bar_t * 1.4, h_thick, bar_t)),
        ((0.0, 0.0, 0.0), (width - bar_t * 1.4, h_thick * 0.88, bar_t * 0.90)),
        ((-width * 0.5 + bar_t * 0.5, 0.0, 0.0), (bar_t, thick, height)),
        ((width * 0.5 - bar_t * 0.5, 0.0, 0.0), (bar_t, thick, height)),
    ]
    for pos, dim in bars:
        res = bmesh.ops.create_cube(
            bm, size=1.0,
            matrix=Matrix.Translation(loc) @ rot @ Matrix.Translation(pos) @ Matrix.Diagonal((dim[0], dim[1], dim[2], 1.0)),
        )
        bar_edges = list({e for v in res["verts"] for e in v.link_edges})
        bmesh.ops.bevel(bm, geom=bar_edges, offset=0.0005, segments=1, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    m = bpy.data.meshes.new(name)
    bm.to_mesh(m)
    bm.free()
    o = bpy.data.objects.new(name, m)
    col.objects.link(o)
    assign_material(o, mat)
    cu.apply_smooth_by_angle(o, angle_deg=38.0, weighted_normal=True)
    return o


def build_chinstrap_and_nape(col: bpy.types.Collection, mats: dict, head_bvh: BVHTree) -> list[bpy.types.Object]:
    objs = []
    buckle_objs = []

    # 1) Rear Occipital H-Nape Cradle & Fully-Visible Scalloped Ratchet Dial (lowered 10 mm!)
    dial_center = Vector((0.0, 0.080, 1.676))
    arc_pts, arc_nrms = [], []
    n_arc = 22
    for i in range(n_arc + 1):
        u = (i / n_arc) * 2.0 - 1.0
        ang = u * math.radians(66.0)
        raw = Vector((math.sin(ang) * 0.071, 0.011 + math.cos(ang) * 0.068, 1.676 - 0.006 * u * u))
        p_fit, _n_fit = _project_outside_head(raw, head_bvh, clearance=0.0072)
        arc_pts.append(p_fit)
        arc_nrms.append(Vector((p_fit.x, p_fit.y - 0.011, 0.0)).normalized())
    cradle = cu.create_strap_along_points("Nape_Cradle", arc_pts, arc_nrms, width=0.022, thickness=0.0060, bevel_segments=1, col=col)
    assign_material(cradle, mats["rail"])
    cu.apply_smooth_by_angle(cradle, angle_deg=38.0, weighted_normal=True)
    objs.append(cradle)

    # Continuous scalloped knurled dial knob (32-segment alternating ridge cylinder, ZERO gear spikes!)
    bm_n = bmesh.new()
    q_dial = Vector((0.0, 1.0, 0.0)).to_track_quat("Z", "X")
    m_dial = Matrix.Translation(dial_center) @ q_dial.to_matrix().to_4x4()
    n_knurl = 36
    depth_d = 0.012
    front_r, back_r = [], []
    for k in range(n_knurl):
        ang = (2.0 * math.pi * k) / n_knurl
        rad = 0.0176 if k % 2 == 0 else 0.0165
        front_r.append(bm_n.verts.new(m_dial @ Vector((math.cos(ang) * rad, math.sin(ang) * rad, depth_d * 0.5))))
        back_r.append(bm_n.verts.new(m_dial @ Vector((math.cos(ang) * rad, math.sin(ang) * rad, -depth_d * 0.5))))
    c_f = bm_n.verts.new(m_dial @ Vector((0.0, 0.0, depth_d * 0.56)))
    c_b = bm_n.verts.new(m_dial @ Vector((0.0, 0.0, -depth_d * 0.50)))
    for k in range(n_knurl):
        nk = (k + 1) % n_knurl
        bm_n.faces.new((back_r[k], front_r[k], front_r[nk], back_r[nk]))
        bm_n.faces.new((front_r[k], c_f, front_r[nk]))
        bm_n.faces.new((back_r[nk], c_b, back_r[k]))
    # Smooth recessed center cap button
    bmesh.ops.create_cone(
        bm_n, cap_ends=True, cap_tris=False, segments=20,
        radius1=0.0118, radius2=0.0108, depth=0.0145,
        matrix=m_dial,
    )
    bmesh.ops.recalc_face_normals(bm_n, faces=bm_n.faces)
    nm = bpy.data.meshes.new("Nape_Ratchet_Dial")
    bm_n.to_mesh(nm)
    bm_n.free()
    dial_o = bpy.data.objects.new("Nape_Ratchet_Dial", nm)
    col.objects.link(dial_o)
    assign_material(dial_o, mats["rail"])
    cu.apply_smooth_by_angle(dial_o, angle_deg=38.0, weighted_normal=True)
    cu.unwrap_and_normalize_uv(dial_o, target_texel_density=1.0)
    objs.append(dial_o)

    # 2) Y-Webbing Chinstrap Legs (front strap starts Z=1.806 INSIDE helmet rim pad — ZERO air gap!)
    for side_label, sign in (("L", 1.0), ("R", -1.0)):
        raw_front = [
            Vector((sign * 0.088, -0.066, 1.808)),  # securely tucked UP inside helmet rim!
            Vector((sign * 0.082, -0.068, 1.786)),  # exits cleanly under rim trim
            Vector((sign * 0.075, -0.070, 1.750)),
            Vector((sign * 0.074, -0.070, 1.716)),
            Vector((sign * 0.071, -0.069, 1.682)),
            Vector((sign * 0.065, -0.072, 1.656)),
            Vector((sign * 0.056, -0.080, 1.638)),
        ]
        f_pts, f_nrms = [], []
        for idx, p in enumerate(raw_front):
            # Don't push tucked top anchor outside outer shell
            pf = p if idx == 0 else _project_outside_head(p, head_bvh, clearance=0.0038)[0]
            f_pts.append(pf)
            f_nrms.append(Vector((sign * 0.92, -0.35, 0.0)).normalized())
        f_strap = cu.create_strap_along_points(f"Chinstrap_Front_{side_label}", f_pts, f_nrms, width=0.0155, thickness=0.0032, col=col)
        assign_material(f_strap, mats["webbing"])
        objs.append(f_strap)

        p_b1 = f_pts[2].lerp(f_pts[3], 0.48)
        buckle_objs.append(_create_triglide_buckle(
            f"Buckle_Temple_{side_label}", p_b1, f_nrms[2], Vector((0.0, 0.0, 1.0)), 0.022, 0.022, 0.0068, col, mats["rail"]
        ))

        raw_rear = _catmull_rom([
            Vector((sign * 0.056, 0.062, 1.676)),  # anchors cleanly into lowered nape cradle
            Vector((sign * 0.072, 0.036, 1.660)),
            Vector((sign * 0.073, 0.000, 1.646)),
            Vector((sign * 0.068, -0.038, 1.640)),
            Vector((sign * 0.056, -0.080, 1.638)),
        ], steps_per_seg=4)
        r_pts, r_nrms = [], []
        for p in raw_rear:
            pr, _nr = _project_outside_head(p, head_bvh, clearance=0.0072)
            r_pts.append(pr)
            # Continuous smooth outward normal (removes discontinuous if-sign twist crease!)
            r_nrms.append(Vector((sign * 1.05, (p.y - 0.005) * 4.5, -0.25)).normalized())
        r_strap = cu.create_strap_along_points(f"Chinstrap_Rear_{side_label}", r_pts, r_nrms, width=0.0155, thickness=0.0032, col=col)
        assign_material(r_strap, mats["webbing"])
        objs.append(r_strap)

        buckle_objs.append(_create_triglide_buckle(
            f"Buckle_YJunction_{side_label}", f_pts[-1] + Vector((sign * 0.002, -0.002, 0.0)),
            Vector((sign * 0.86, -0.45, -0.22)).normalized(), Vector((0.0, 0.65, 0.76)).normalized(),
            0.023, 0.024, 0.0072, col, mats["rail"]
        ))

        # Diagonal rear nape inner webbing straps tucking cleanly up inside rear helmet skirt
        nape_up = [
            Vector((sign * 0.044, 0.072, 1.678)),
            Vector((sign * 0.052, 0.076, 1.704)),
            Vector((sign * 0.056, 0.079, 1.728)),
        ]
        n_up_nrms = [Vector((sign * 0.45, 0.88, 0.0)).normalized() for _ in nape_up]
        nu_strap = cu.create_strap_along_points(f"Nape_InnerStrap_{side_label}", nape_up, n_up_nrms, width=0.015, thickness=0.003, col=col)
        assign_material(nu_strap, mats["webbing"])
        objs.append(nu_strap)

    # 3) Lower chinstrap split into LEFT & RIGHT legs tucking seamlessly INSIDE the padded Chin Cup!
    for side_label, sign in (("L", 1.0), ("R", -1.0)):
        seg_pts, seg_nrms = [], []
        for i in range(10):
            t = i / 9.0
            u = sign * (1.0 - t * 0.56)
            x = u * 0.056
            y = -0.136 + 0.056 * (u * u) ** 0.85
            z = 1.619 + 0.019 * (u * u) ** 0.90
            pf, _nf = _project_outside_head(Vector((x, y, z)), head_bvh, clearance=0.0030)
            seg_pts.append(pf)
            seg_nrms.append(Vector((x * 1.15, y + 0.06, -0.25)).normalized())
        ls = cu.create_strap_along_points(f"Chinstrap_Lower_{side_label}", seg_pts, seg_nrms, width=0.0155, thickness=0.0032, col=col)
        assign_material(ls, mats["webbing"])
        cu.apply_smooth_by_angle(ls, angle_deg=42.0, weighted_normal=False)
        objs.append(ls)

    # 4) Contoured snug-fit tapered matte-black Chin Cup (kisses chin skin cleanly, rounded beveled edges!)
    cup_pts, cup_nrms = [], []
    for i in range(17):
        u = (i / 16.0) * 2.0 - 1.0
        x = u * 0.032
        y = -0.135 + 0.018 * (u * u)
        z = 1.619 + 0.008 * (u * u)
        pf, _nf = _project_outside_head(Vector((x, y, z)), head_bvh, clearance=0.0020)
        cup_pts.append(pf)
        cup_nrms.append(Vector((x * 1.4, -0.92, -0.35)).normalized())
    chin_cup = cu.create_strap_along_points("Chinstrap_ChinCup", cup_pts, cup_nrms, width=0.0195, thickness=0.0046, bevel_segments=2, col=col)
    # Taper cup ends smoothly inward so it blends organically into lower webbing straps (zero blocky bricks!)
    for v in chin_cup.data.vertices:
        ax = min(1.0, abs(v.co.x) / 0.032)
        if ax > 0.65:
            t_taper = (ax - 0.65) / 0.35
            v.co.z = 1.622 + (v.co.z - 1.622) * (1.0 - 0.24 * t_taper)
    chin_cup.data.update()
    cu._activate_single(chin_cup)
    for mod in list(chin_cup.modifiers):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    assign_material(chin_cup, mats["leather"])
    cu.apply_smooth_by_angle(chin_cup, angle_deg=55.0, weighted_normal=False)
    cu.unwrap_and_normalize_uv(chin_cup, target_texel_density=1.0)
    objs.append(chin_cup)

    buckles = cu.join_objects(buckle_objs, "Chinstrap_Buckles")
    cu.apply_smooth_by_angle(buckles, angle_deg=36.0, weighted_normal=True)
    cu.unwrap_and_normalize_uv(buckles, target_texel_density=1.0)
    objs.append(buckles)

    return objs


# ---------------------------------------------------------------------------
# 8. Main Build Pipeline, Hygiene Sanitization & Metadata Export
# ---------------------------------------------------------------------------

def load_base_body_bvh() -> tuple[BVHTree, list[bpy.types.Object]]:
    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (_data_from, data_to):
        data_to.objects = ["Marcus_BaseBody"]
    bb = data_to.objects[0]
    bpy.context.scene.collection.objects.link(bb)
    bpy.context.view_layer.update()
    bvh = cu.build_bvh_from_object(bb, evaluated=True)
    return bvh, [bb]


def main() -> None:
    cu.reset_scene(enable_extensions=True)
    bp = cu.load_blueprint()
    col = cu.ensure_collection(COLLECTION_NAME)
    mats = build_all_materials(bp)

    head_bvh, temp_bb = load_base_body_bvh()

    shell, _trim = build_helmet_shell_and_trim(col, mats)
    bpy.context.view_layer.update()
    shell_bvh = cu.build_bvh_from_object(shell, evaluated=True)

    build_interior_pads(col, mats, head_bvh)
    build_velcro_panels(col, mats, shell_bvh)
    build_arc_rails_and_hardware(col, mats)
    build_goggles(col, mats)
    build_comtac_and_boom_mic(col, mats, head_bvh)
    build_chinstrap_and_nape(col, mats, head_bvh)

    for o in temp_bb:
        mesh_data = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        if mesh_data and mesh_data.users == 0:
            bpy.data.meshes.remove(mesh_data)

    all_objs = [o for o in col.all_objects if o.type == "MESH"]
    stats = {}
    all_pts = []
    for o in all_objs:
        cu._activate_single(o)
        for mod in list(o.modifiers):
            if mod.type != "WEIGHTED_NORMAL":
                try:
                    bpy.ops.object.modifier_apply(modifier=mod.name)
                except Exception:
                    pass
        info = cu.sanitize_mesh(o, merge_dist=1e-5, apply_scale=True, remove_unused_materials=True, purge_orphans=False)
        bm = bmesh.new()
        bm.from_mesh(o.data)
        ngon_faces = [f for f in bm.faces if len(f.verts) > 6]
        if ngon_faces:
            bmesh.ops.poke(bm, faces=ngon_faces)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm.to_mesh(o.data)
            o.data.update()
        non_m = sum(1 for e in bm.edges if not e.is_manifold)
        zero_f = sum(1 for f in bm.faces if f.calc_area() <= 1e-8)
        loose = sum(1 for v in bm.verts if not v.link_edges)
        max_gon = max((len(f.verts) for f in bm.faces), default=0)
        bm.free()
        info["non_manifold_edges"] = non_m
        info["zero_area_faces"] = zero_f
        info["loose_verts"] = loose
        info["max_gon"] = max_gon
        info["materials"] = [s.material.name for s in o.material_slots if s.material]
        stats[o.name] = info
        for corner in o.bound_box:
            all_pts.append(o.matrix_world @ Vector(corner))

    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass

    mn = [round(min(p[i] for p in all_pts), 5) for i in range(3)]
    mx = [round(max(p[i] for p in all_pts), 5) for i in range(3)]

    mic_ws = bpy.data.objects.get("BoomMic_Windscreen_L")
    mic_clearance = None
    if mic_ws:
        dists = []
        for v in mic_ws.data.vertices:
            wp = mic_ws.matrix_world @ v.co
            loc, _nrm, _, d = head_bvh.find_nearest(wp)
            if loc is not None:
                dists.append(d)
        mic_clearance = round(min(dists), 5) if dists else None

    OUT_BLEND.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    meta = {
        "part": COLLECTION_NAME,
        "version": "4.0",
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "coordinate_frame": {"forward": "-Y", "back": "+Y", "left": "+X", "right": "-X", "up": "+Z"},
        "bounds_m": {"min": mn, "max": mx},
        "helmet_outer_crown_z_m": mx[2],
        "boom_mic_side": "LEFT (+X) ONLY",
        "boom_mic_min_clearance_to_face_m": mic_clearance,
        "object_count": len(all_objs),
        "total_verts": sum(s["verts"] for s in stats.values()),
        "total_polys": sum(s["polys"] for s in stats.values()),
        "materials_used": sorted({m for s in stats.values() for m in s["materials"]}),
        "objects": stats,
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[build_helmet_goggles_comms v4] SAVED {OUT_BLEND}")
    print(f"[build_helmet_goggles_comms v4] bounds={mn}..{mx}, crown_z={mx[2]:.4f}, mic_clr={mic_clearance}m, objs={len(all_objs)}, polys={meta['total_polys']}")
    bad = {k: v for k, v in stats.items() if v["non_manifold_edges"] > 0 or v["zero_area_faces"] > 0 or v["loose_verts"] > 0 or v["max_gon"] > 12}
    if bad:
        print(f"[build_helmet_goggles_comms v4] WARN mesh hygiene issues: {bad}")
    else:
        print("[build_helmet_goggles_comms v4] MESH HYGIENE CLEAN: 0 non-manifold, 0 zero-area, 0 loose, 0 n-gons>12")


if __name__ == "__main__":
    main()
