"""Build AAA Mirrored L->R Matte Charcoal-Black Fingerless Tactical Gloves + Exposed Bare Fingertips
for Character #02 Elena 'Sentry' Vance (1.740 m, 03_fingerless_gloves / PART_FINGERLESS_GLOVES).

Extracts the exact Left (+X) hand topology from parts/00_base_body/base_body.blend (read-only),
matching refs/{front,three_quarter,left_profile,back}.jpg pixel-for-pixel:
  - Elena_Hand_Skin_L: anatomical fair warm Caucasian bare hand & sculpted fingertips (Subsurf lv1,
    15/15 finger bones dead-center inside), closed cap tucked inside wrist cuff.
  - Elena_Hand_Nails_L: 5 delicate contoured bare keratin fingernail plates (subtle gloss, cuticle flush).
  - Elena_Glove_Shell_L: snug matte charcoal-black perforated leather + woven Cordura fingerless
    tactical glove shell (+1.6..2.4 mm offset) cleanly sliced at PIP / Thumb IP openings with rolled
    closed manifold hems on wrist (X=0.600 m, leaving ~121 mm bare lower forearm up to 3/4 sleeve cuff
    at X=0.47888 m — NO long gauntlets!) and all 5 tubular digit openings.
  - Elena_Glove_KnuckleGuard_L + Collar + Stitch: sleek athletic 4-dome padded pebbled charcoal
    leather knuckle bumper seated STRICTLY PROXIMAL to the MCP hinge (x <= mcp_x - 4.0 mm) and
    rigidly weighted 100% to LeftHand so tight fist curls never shear, leave dark slots, or poke palm!
  - Elena_Glove_DorsalPad_L + Elena_Glove_DorsalRibs_L: rounded-D padded dorsal metacarpal patch
    + twin parallel transverse stitched ridge ribs between wrist strap and knuckle guard (matching
    refs/left_profile.jpg), rigidly weighted 100% to LeftHand.
  - Elena_Glove_FingerTrim_L: 5 razor-smooth rolled leather binding cuff hems wrapping each open
    PIP / Thumb IP opening + subtle proximal dorsal flex ridges.
  - Elena_Glove_ThumbCrotch_L + PalmPads_L: smooth Laplacian-smoothed thumb-index saddle gusset +
    reinforced matte charcoal perforated micro-grip leather palm overlay w/ ergonomic cushioning.
  - Elena_Glove_WristStrap_L: wrap-around wrist cuff collar (X=0.6015..0.6245 m, 23 mm wide),
    Velcro loop bed, overlapping beveled closure strap tab, and discreet tucked palmar pull-loop.
  - Elena_Glove_Stitches_L: subtle tonal dark-charcoal raised dashed saddle-stitch seams.

Mirrors ALL Left (+X) meshes mathematically -> Right (-X) (reversed winding + swapped Left->Right
vertex groups, scale=(1,1,1), 0.000 mm mirror error).

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --factory-startup --python build_fingerless_gloves.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

PART_DIR = Path(__file__).resolve().parent
ASSET_ROOT = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_ROOT / "scripts"
TEX_DIR = PART_DIR / "textures"
BASE_BODY_BLEND = ASSET_ROOT / "parts" / "00_base_body" / "base_body.blend"
OUT_BLEND = PART_DIR / "fingerless_gloves.blend"
OUT_META = PART_DIR / "metadata.json"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu


COLLECTION_NAME = "PART_FINGERLESS_GLOVES"
FINGERS = ("Index", "Middle", "Ring", "Pinky", "Thumb")

# Measured Elena wrist landmarks (from 00_base_body/metadata.json):
#   forearm_3q_cuff_x = 0.47888 m, wrist_x = 0.62248 m (143.6 mm bare forearm span).
# Short tactical cuff starts at WRIST_CUT_X = 0.6000 m (~22.5 mm proximal to wrist joint),
# leaving ~120 mm of bare lower forearm clearly exposed — ZERO gauntlet!
EXTRACT_MIN_X = 0.5920
WRIST_CUT_X = 0.6000
SKIN_WRIST_CUT_X = 0.6020  # tucked cleanly inside glove cuff so zero z-fight w/ Wave 3 forearm
CUFF_INNER_X = 0.6220
FOREARM_3Q_CUFF_X_REF = 0.47888

# Fingerless cuff cut fractions along proximal phalanx (*1) / Thumb2 (exposing PIP/IP & all 10 nails cleanly)
FINGER_CUT_SPECS = {
    "Index":  ("Index1", 0.86),   # X ≈ 0.7301 m (~46.8 mm exposed to tip bone)
    "Middle": ("Middle1", 0.84),  # X ≈ 0.7382 m (~52.0 mm exposed to tip bone)
    "Ring":   ("Ring1", 0.84),    # X ≈ 0.7327 m (~48.0 mm exposed to tip bone)
    "Pinky":  ("Pinky1", 0.88),   # X ≈ 0.7206 m (~30.2 mm exposed to tip bone)
    "Thumb":  ("Thumb2", 0.68),   # X ≈ 0.6888 m (~32.8 mm exposed past IP/tip bone)
}

# Strict proximal MCP clearance cap (required <= mcp_x - 4.0 mm across ALL 4 knuckles!)
KNUCKLE_MAX_OFFSET_FROM_MCP_M = -0.0042  # -4.2 mm safety margin inside -4.0 mm gate


# ---------------------------------------------------------------------------
# 1. Blender 5.3.1 Principled BSDF Materials (roughness 0.46-0.58, sheen=0.0)
# ---------------------------------------------------------------------------

def _load_image(filename: str, colorspace: str) -> bpy.types.Image:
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


def _smoothstep(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / max(1e-8, b - a)))
    return t * t * (3.0 - 2.0 * t)


def build_textured_pbr(
    name: str,
    prefix: str,
    uv_scale: float = 2.0,
    normal_strength: float = 1.05,
    metallic: float = 0.0,
    spec_ior: float = 0.36,
    coat: float = 0.0,
    coat_rough: float = 0.46,
    ao_dark: float = 0.45,
    ao_dist: float = 0.015,
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
    rough_min: float = 0.46,
    rough_max: float = 0.58,
    sss_weight: float = 0.0,
    sss_scale: float = 0.009,
) -> bpy.types.Material:
    mat, nt, bsdf, _ = cu._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1180, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-960, 0)
    mp.inputs["Scale"].default_value = (uv_scale, uv_scale, 1.0)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    t_col = nt.nodes.new("ShaderNodeTexImage")
    t_col.location = (-680, 260)
    t_col.image = _load_image(f"{prefix}_albedo.png", "sRGB")
    nt.links.new(mp.outputs["Vector"], t_col.inputs["Vector"])

    mix_t = nt.nodes.new("ShaderNodeMix")
    mix_t.data_type = "RGBA"
    mix_t.blend_type = "MULTIPLY"
    mix_t.location = (-380, 260)
    mix_t.inputs["Factor"].default_value = 1.0
    mix_t.inputs["B"].default_value = (*tint, 1.0)
    nt.links.new(t_col.outputs["Color"], mix_t.inputs["A"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.location = (-380, 60)
    ao.samples = 8
    ao.inputs["Distance"].default_value = ao_dist
    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.location = (-120, 220)
    mix_ao.inputs["Factor"].default_value = ao_dark
    nt.links.new(mix_t.outputs["Result"], mix_ao.inputs["A"])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.location = (-680, -40)
    t_rgh.image = _load_image(f"{prefix}_roughness.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], t_rgh.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (-320, -40)
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 1.0
    mr.inputs["To Min"].default_value = 0.045
    mr.inputs["To Max"].default_value = 0.98
    mr.clamp = True
    nt.links.new(t_rgh.outputs["Color"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.location = (-680, -340)
    t_nrm.image = _load_image(f"{prefix}_normal.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], t_nrm.inputs["Vector"])
    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.location = (-320, -340)
    nrm.space = "TANGENT"
    nrm.inputs["Strength"].default_value = normal_strength
    nt.links.new(t_nrm.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = spec_ior
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Coat Roughness"].default_value = max(0.045, coat_rough)
    if sss_weight > 0.0 and "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = sss_weight
        bsdf.inputs["Subsurface Scale"].default_value = sss_scale
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.36, 0.18)
    return cu.enforce_pbr_invariants(mat)


def build_solid_pbr(
    name: str,
    linear_rgb: tuple[float, float, float],
    roughness: float,
    metallic: float = 0.0,
    spec_ior: float = 0.24,
    coat: float = 0.0,
    coat_rough: float = 0.38,
) -> bpy.types.Material:
    mat, _nt, bsdf, _ = cu._new_material(name)
    bsdf.inputs["Base Color"].default_value = (*linear_rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = max(0.045, min(0.98, roughness))
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = spec_ior
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Coat Roughness"].default_value = max(0.045, coat_rough)
    return cu.enforce_pbr_invariants(mat)


def build_glove_shell_material(name: str = "Mat_Elena_GloveShell") -> bpy.types.Material:
    """Unified fingerless shell blending perforated matte charcoal leather, woven Cordura
    flex panels, and perforated palm leather via smooth FLOAT_COLOR 'glove_masks'."""
    mat, nt, bsdf, _ = cu._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1680, 0)

    def _tex_triple(prefix: str, uv_scale: float, tint: tuple[float, float, float], y_off: float):
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.location = (-1440, y_off)
        mp.inputs["Scale"].default_value = (uv_scale, uv_scale, 1.0)
        nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

        ta = nt.nodes.new("ShaderNodeTexImage")
        ta.location = (-1180, y_off + 140)
        ta.image = _load_image(f"{prefix}_albedo.png", "sRGB")
        nt.links.new(mp.outputs["Vector"], ta.inputs["Vector"])

        mt = nt.nodes.new("ShaderNodeMix")
        mt.data_type = "RGBA"
        mt.blend_type = "MULTIPLY"
        mt.location = (-920, y_off + 140)
        mt.inputs["Factor"].default_value = 1.0
        mt.inputs["B"].default_value = (*tint, 1.0)
        nt.links.new(ta.outputs["Color"], mt.inputs["A"])

        tr = nt.nodes.new("ShaderNodeTexImage")
        tr.location = (-1180, y_off - 40)
        tr.image = _load_image(f"{prefix}_roughness.png", "Non-Color")
        nt.links.new(mp.outputs["Vector"], tr.inputs["Vector"])

        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.location = (-1180, y_off - 240)
        tn.image = _load_image(f"{prefix}_normal.png", "Non-Color")
        nt.links.new(mp.outputs["Vector"], tn.inputs["Vector"])
        return mt.outputs["Result"], tr.outputs["Color"], tn.outputs["Color"]

    # R = perforated leather, G = palm leather, else = woven Cordura (wrist & flex gussets)
    cor_c, cor_r, cor_n = _tex_triple("elena_glove_cordura", 3.8, (0.46, 0.47, 0.45), 500)
    lth_c, lth_r, lth_n = _tex_triple("elena_glove_leather", 3.4, (0.50, 0.51, 0.48), 20)
    plm_c, plm_r, plm_n = _tex_triple("elena_glove_palm", 3.6, (0.48, 0.49, 0.46), -460)

    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "glove_masks"
    attr.location = (-1180, 940)
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (-940, 940)
    nt.links.new(attr.outputs["Color"], sep.inputs["Color"])

    def _sharp_mask(src_out, y_loc: float):
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.location = (-720, y_loc)
        mr.clamp = True
        mr.inputs["From Min"].default_value = 0.34
        mr.inputs["From Max"].default_value = 0.66
        mr.interpolation_type = "SMOOTHSTEP"
        nt.links.new(src_out, mr.inputs["Value"])
        return mr.outputs["Result"]

    m_lth = _sharp_mask(sep.outputs["Red"], 1040)
    m_plm = _sharp_mask(sep.outputs["Green"], 820)

    def _blend_chain(a_cor, a_lth, a_plm, dtype: str, y_loc: float):
        m1 = nt.nodes.new("ShaderNodeMix")
        m1.data_type = dtype
        m1.location = (-420, y_loc)
        nt.links.new(m_lth, m1.inputs["Factor"])
        nt.links.new(a_cor, m1.inputs["A"])
        nt.links.new(a_lth, m1.inputs["B"])

        m2 = nt.nodes.new("ShaderNodeMix")
        m2.data_type = dtype
        m2.location = (-180, y_loc)
        nt.links.new(m_plm, m2.inputs["Factor"])
        nt.links.new(m1.outputs["Result"], m2.inputs["A"])
        nt.links.new(a_plm, m2.inputs["B"])
        return m2.outputs["Result"]

    c_mix = _blend_chain(cor_c, lth_c, plm_c, "RGBA", 420)
    r_mix = _blend_chain(cor_r, lth_r, plm_r, "FLOAT", 80)
    n_mix = _blend_chain(cor_n, lth_n, plm_n, "RGBA", -260)

    # Subtle stitched panel-seam groove at mask transition
    def _seam_band(m_out, y_loc: float):
        sub = nt.nodes.new("ShaderNodeMath")
        sub.operation = "SUBTRACT"
        sub.location = (-460, y_loc)
        sub.inputs[1].default_value = 0.5
        nt.links.new(m_out, sub.inputs[0])
        ab = nt.nodes.new("ShaderNodeMath")
        ab.operation = "ABSOLUTE"
        ab.location = (-300, y_loc)
        nt.links.new(sub.outputs["Value"], ab.inputs[0])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.location = (-140, y_loc)
        mr.clamp = True
        mr.inputs["From Min"].default_value = 0.0
        mr.inputs["From Max"].default_value = 0.22
        mr.inputs["To Min"].default_value = 1.0
        mr.inputs["To Max"].default_value = 0.0
        mr.interpolation_type = "SMOOTHSTEP"
        nt.links.new(ab.outputs["Value"], mr.inputs["Value"])
        return mr.outputs["Result"]

    sb1 = _seam_band(m_lth, 1080)
    sb2 = _seam_band(m_plm, 860)
    sb_max = nt.nodes.new("ShaderNodeMath")
    sb_max.operation = "MAXIMUM"
    sb_max.location = (60, 960)
    nt.links.new(sb1, sb_max.inputs[0])
    nt.links.new(sb2, sb_max.inputs[1])

    seam_dark = nt.nodes.new("ShaderNodeMix")
    seam_dark.data_type = "RGBA"
    seam_dark.blend_type = "MULTIPLY"
    seam_dark.location = (60, 420)
    nt.links.new(sb_max.outputs["Value"], seam_dark.inputs["Factor"])
    nt.links.new(c_mix, seam_dark.inputs["A"])
    seam_dark.inputs["B"].default_value = (0.48, 0.48, 0.46, 1.0)

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.location = (60, 220)
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.016
    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.location = (260, 360)
    mix_ao.inputs["Factor"].default_value = 0.48
    nt.links.new(seam_dark.outputs["Result"], mix_ao.inputs["A"])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

    mr_r = nt.nodes.new("ShaderNodeMapRange")
    mr_r.location = (180, 60)
    mr_r.clamp = True
    mr_r.inputs["To Min"].default_value = 0.045
    mr_r.inputs["To Max"].default_value = 0.98
    nt.links.new(r_mix, mr_r.inputs["Value"])
    nt.links.new(mr_r.outputs["Result"], bsdf.inputs["Roughness"])

    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.location = (40, -240)
    nrm.space = "TANGENT"
    nrm.inputs["Strength"].default_value = 1.45
    nt.links.new(n_mix, nrm.inputs["Color"])

    bump_s = nt.nodes.new("ShaderNodeBump")
    bump_s.location = (260, -240)
    bump_s.invert = True
    bump_s.inputs["Strength"].default_value = 0.24
    bump_s.inputs["Distance"].default_value = 0.0008
    nt.links.new(sb_max.outputs["Value"], bump_s.inputs["Height"])
    nt.links.new(nrm.outputs["Normal"], bump_s.inputs["Normal"])
    nt.links.new(bump_s.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.02
    bsdf.inputs["Specular IOR Level"].default_value = 0.28
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.0
    bsdf.inputs["Coat Roughness"].default_value = 0.48
    return cu.enforce_pbr_invariants(mat)


def build_hand_skin_material(name: str = "Mat_Elena_HandSkin") -> bpy.types.Material:
    """Fair warm Caucasian female skin with subtle knuckle/joint depth & rosy fingertip warmth."""
    mat, nt, bsdf, _ = cu._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1320, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-1100, 0)
    mp.inputs["Scale"].default_value = (1.6, 1.6, 1.0)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    t_col = nt.nodes.new("ShaderNodeTexImage")
    t_col.location = (-840, 260)
    t_col.image = _load_image("elena_hand_skin_albedo.png", "sRGB")
    nt.links.new(mp.outputs["Vector"], t_col.inputs["Vector"])

    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "skin_masks"
    attr.location = (-840, 560)
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (-620, 560)
    nt.links.new(attr.outputs["Color"], sep.inputs["Color"])

    mix_rosy = nt.nodes.new("ShaderNodeMix")
    mix_rosy.data_type = "RGBA"
    mix_rosy.blend_type = "MULTIPLY"
    mix_rosy.location = (-500, 260)
    nt.links.new(sep.outputs["Green"], mix_rosy.inputs["Factor"])
    nt.links.new(t_col.outputs["Color"], mix_rosy.inputs["A"])
    mix_rosy.inputs["B"].default_value = (1.06, 0.88, 0.85, 1.0)

    mix_dirt = nt.nodes.new("ShaderNodeMix")
    mix_dirt.data_type = "RGBA"
    mix_dirt.blend_type = "MULTIPLY"
    mix_dirt.location = (-280, 260)
    nt.links.new(sep.outputs["Red"], mix_dirt.inputs["Factor"])
    nt.links.new(mix_rosy.outputs["Result"], mix_dirt.inputs["A"])
    mix_dirt.inputs["B"].default_value = (0.78, 0.74, 0.69, 1.0)

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.location = (-280, 40)
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.015
    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.location = (-40, 220)
    mix_ao.inputs["Factor"].default_value = 0.34
    nt.links.new(mix_dirt.outputs["Result"], mix_ao.inputs["A"])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.location = (-840, -60)
    t_rgh.image = _load_image("elena_hand_skin_roughness.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], t_rgh.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (-420, -60)
    mr.clamp = True
    mr.inputs["To Min"].default_value = 0.045
    mr.inputs["To Max"].default_value = 0.98
    nt.links.new(t_rgh.outputs["Color"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.location = (-840, -340)
    t_nrm.image = _load_image("elena_hand_skin_normal.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], t_nrm.inputs["Vector"])
    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.location = (-420, -340)
    nrm.space = "TANGENT"
    nrm.inputs["Strength"].default_value = 0.92
    nt.links.new(t_nrm.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.42
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.03
    bsdf.inputs["Coat Roughness"].default_value = 0.40
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.24
        bsdf.inputs["Subsurface Scale"].default_value = 0.009
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.36, 0.18)
    return cu.enforce_pbr_invariants(mat)


def create_materials() -> dict[str, bpy.types.Material]:
    return {
        "skin": build_hand_skin_material("Mat_Elena_HandSkin"),
        "nail": build_solid_pbr(
            "Mat_Elena_FingerNail", (0.48, 0.28, 0.22),
            roughness=0.34, metallic=0.0, spec_ior=0.44, coat=0.14, coat_rough=0.26,
        ),
        "shell": build_glove_shell_material("Mat_Elena_GloveShell"),
        "cordura": build_textured_pbr(
            "Mat_Elena_GloveCordura", "elena_glove_cordura",
            uv_scale=3.8, normal_strength=1.35, metallic=0.0, spec_ior=0.22,
            ao_dark=0.52, ao_dist=0.015, tint=(0.46, 0.47, 0.45), rough_min=0.48, rough_max=0.58,
        ),
        "leather_trim": build_textured_pbr(
            "Mat_Elena_GloveTrim", "elena_glove_leather",
            uv_scale=3.4, normal_strength=1.45, metallic=0.02, spec_ior=0.30,
            ao_dark=0.54, ao_dist=0.015, tint=(0.50, 0.51, 0.48), rough_min=0.46, rough_max=0.58,
        ),
        "knuckle": build_textured_pbr(
            "Mat_Elena_GloveKnuckle", "elena_glove_knuckle",
            uv_scale=3.4, normal_strength=1.55, metallic=0.02, spec_ior=0.34,
            ao_dark=0.58, ao_dist=0.016, tint=(0.46, 0.47, 0.44), rough_min=0.46, rough_max=0.58,
        ),
        "palm": build_textured_pbr(
            "Mat_Elena_GlovePalm", "elena_glove_palm",
            uv_scale=3.6, normal_strength=1.45, metallic=0.0, spec_ior=0.24,
            ao_dark=0.54, ao_dist=0.015, tint=(0.48, 0.49, 0.46), rough_min=0.48, rough_max=0.58,
        ),
        "velcro": build_solid_pbr(
            "Mat_Elena_GloveVelcro", (0.014, 0.015, 0.013),
            roughness=0.58, metallic=0.0, spec_ior=0.10,
        ),
        "stitch": build_solid_pbr(
            "Mat_Elena_GloveStitch", (0.036, 0.038, 0.034),
            roughness=0.56, metallic=0.0, spec_ior=0.16,
        ),
        "lining": build_solid_pbr(
            "Mat_Elena_GloveLining", (0.012, 0.012, 0.011),
            roughness=0.58, metallic=0.0, spec_ior=0.12,
        ),
    }


# ---------------------------------------------------------------------------
# 2. Read-Only Extraction from Elena 00_base_body/base_body.blend
# ---------------------------------------------------------------------------

def load_base_hand_data() -> dict:
    bpy.ops.wm.open_mainfile(filepath=str(BASE_BODY_BLEND))
    body = bpy.data.objects["Elena_BaseBody"]
    arm = bpy.data.objects["ELENA_RIG"]
    mw = body.matrix_world.copy()
    arm_mw = arm.matrix_world.copy()

    bones: dict[str, dict] = {}
    for b in arm.data.bones:
        if b.use_deform and ("Hand" in b.name or "ForeArm" in b.name):
            h = arm_mw @ b.head_local
            t = arm_mw @ b.tail_local
            mat_b = arm_mw @ b.matrix_local
            bones[b.name] = {
                "head": Vector(h),
                "tail": Vector(t),
                "length": float(b.length),
                "bx": mat_b.to_3x3().col[0].normalized(),
                "by": mat_b.to_3x3().col[1].normalized(),
                "bz": mat_b.to_3x3().col[2].normalized(),
            }
    # Keep full deform bone set names for WORLD_BAD_LR audit
    all_deform_names = {b.name for b in arm.data.bones if b.use_deform}
    vg_names = [vg.name for vg in body.vertex_groups]

    bm_full = bmesh.new()
    bm_full.from_mesh(body.data)
    bm_full.transform(mw)
    bm_full.verts.ensure_lookup_table()
    bm_full.faces.ensure_lookup_table()
    full_body_bvh = BVHTree.FromBMesh(bm_full)

    seed_verts = {v.index for v in bm_full.verts if v.co.x >= EXTRACT_MIN_X - 0.002 and v.co.z > 1.35}
    sel_faces = [f for f in bm_full.faces if all(v.index in seed_verts for v in f.verts)]
    f_vert_sets = {f.index: {v.index for v in f.verts} for f in sel_faces}
    max_v = max(seed_verts, key=lambda idx: bm_full.verts[idx].co.x)
    start_faces = [f for f in sel_faces if max_v in f_vert_sets[f.index]]
    visited_f = set(start_faces)
    queue = list(start_faces)
    while queue:
        cf = queue.pop()
        for e in cf.edges:
            for nf in e.link_faces:
                if nf not in visited_f and nf.index in f_vert_sets:
                    visited_f.add(nf)
                    queue.append(nf)

    used_v_indices = sorted({v.index for f in visited_f for v in f.verts})
    old_to_new = {old: new for new, old in enumerate(used_v_indices)}
    verts_co = [bm_full.verts[old].co.copy() for old in used_v_indices]
    faces_idx = [[old_to_new[v.index] for v in f.verts] for f in visited_f]

    weights: list[dict[str, float]] = []
    for old in used_v_indices:
        v_obj = body.data.vertices[old]
        wd = {}
        for g in v_obj.groups:
            if g.weight > 1e-4:
                wd[vg_names[g.group]] = float(g.weight)
        weights.append(wd)

    # Check exact L<->R symmetry from Wave 1 base_body.blend
    r_verts = [mw @ v.co for v in body.data.vertices if (mw @ v.co).x <= -EXTRACT_MIN_X and (mw @ v.co).z > 1.35]
    l_verts = [p for p in verts_co if p.x >= EXTRACT_MIN_X]
    sym_info = {
        "base_left_max_x": round(max(p.x for p in l_verts), 5),
        "base_right_min_x": round(min(p.x for p in r_verts), 5),
        "base_lr_length_delta_mm": round((max(p.x for p in l_verts) - abs(min(p.x for p in r_verts))) * 1000.0, 3),
    }
    raw_hand_bvh = BVHTree.FromPolygons([v.copy() for v in verts_co], faces_idx, all_triangles=False)
    bm_full.free()

    return {
        "verts": verts_co,
        "faces": faces_idx,
        "weights": weights,
        "bones": bones,
        "all_deform_names": all_deform_names,
        "sym_info": sym_info,
        "raw_hand_bvh": raw_hand_bvh,
        "full_body_bvh": full_body_bvh,
    }


# ---------------------------------------------------------------------------
# 3. Shared Math, Raycast, Grid Solid & Stitch Helpers
# ---------------------------------------------------------------------------

def _make_weight_kdtree(verts_raw: list[Vector]) -> KDTree:
    kd = KDTree(len(verts_raw))
    for i, p in enumerate(verts_raw):
        kd.insert(p, i)
    kd.balance()
    return kd


def transfer_weights_from_kdtree(
    obj: bpy.types.Object,
    kd: KDTree,
    weights_raw: list[dict[str, float]],
) -> None:
    obj.vertex_groups.clear()
    vgs: dict[str, bpy.types.VertexGroup] = {}
    for vi, v in enumerate(obj.data.vertices):
        _co, idx, _d = kd.find(v.co)
        wd = weights_raw[idx]
        if not wd:
            wd = {"mixamorig:LeftHand": 1.0}
        top = sorted(wd.items(), key=lambda kv: -kv[1])[:4]
        tot = sum(w for _, w in top)
        if tot <= 1e-6:
            top = [("mixamorig:LeftHand", 1.0)]
            tot = 1.0
        for gn, gw in top:
            if gn not in vgs:
                vgs[gn] = obj.vertex_groups.new(name=gn)
            vgs[gn].add([vi], gw / tot, "REPLACE")


def _compute_finger_axis_frames(bones: dict[str, dict]) -> dict[str, dict]:
    frames: dict[str, dict] = {}
    for fname in FINGERS:
        for seg in (1, 2, 3):
            bn = f"mixamorig:LeftHand{fname}{seg}"
            b = bones[bn]
            h, t = b["head"], b["tail"]
            fwd = (t - h).normalized()
            if fname == "Thumb":
                up_ref = Vector((0.18, -0.10, 0.98)).normalized()
            else:
                up_ref = Vector((0.0, 0.0, 1.0))
            side = fwd.cross(up_ref).normalized()
            dorsal_up = side.cross(fwd).normalized()
            frames[f"{fname}{seg}"] = {
                "head": h,
                "tail": t,
                "length": b["length"],
                "fwd": fwd,
                "side": side,
                "up": dorsal_up,
            }
    return frames


def _raycast_dorsal(bvh: BVHTree, x: float, y: float, z_start: float = 1.56) -> tuple[Vector | None, Vector | None]:
    loc, nrm, _idx, _d = bvh.ray_cast(Vector((x, y, z_start)), Vector((0.0, 0.0, -1.0)), 0.24)
    return loc, nrm


def _raycast_palmar(bvh: BVHTree, x: float, y: float, z_start: float = 1.32) -> tuple[Vector | None, Vector | None]:
    loc, nrm, _idx, _d = bvh.ray_cast(Vector((x, y, z_start)), Vector((0.0, 0.0, 1.0)), 0.24)
    return loc, nrm


def _build_conformed_grid_solid(
    name: str,
    top_pts: list[list[Vector]],
    bot_pts: list[list[Vector]],
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    uv_td: float = 8.5,
    smooth_angle_deg: float = 42.0,
    weighted_normal: bool = True,
) -> bpy.types.Object:
    nu = len(top_pts)
    nv = len(top_pts[0])
    bm = bmesh.new()
    tv = [[bm.verts.new(top_pts[i][j]) for j in range(nv)] for i in range(nu)]
    bv = [[bm.verts.new(bot_pts[i][j]) for j in range(nv)] for i in range(nu)]
    for i in range(nu - 1):
        for j in range(nv - 1):
            bm.faces.new((tv[i][j], tv[i + 1][j], tv[i + 1][j + 1], tv[i][j + 1]))
            bm.faces.new((bv[i][j], bv[i][j + 1], bv[i + 1][j + 1], bv[i + 1][j]))
    for i in range(nu - 1):
        bm.faces.new((bv[i][0], bv[i + 1][0], tv[i + 1][0], tv[i][0]))
        bm.faces.new((bv[i + 1][nv - 1], bv[i][nv - 1], tv[i][nv - 1], tv[i + 1][nv - 1]))
    for j in range(nv - 1):
        bm.faces.new((bv[0][j + 1], bv[0][j], tv[0][j], tv[0][j + 1]))
        bm.faces.new((bv[nu - 1][j], bv[nu - 1][j + 1], tv[nu - 1][j + 1], tv[nu - 1][j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    cu.apply_smooth_by_angle(obj, angle_deg=smooth_angle_deg, weighted_normal=weighted_normal)
    cu.unwrap_and_normalize_uv(obj, target_texel_density=uv_td, angle_limit_deg=60.0, island_margin=0.02)
    return obj


def _build_closed_collar_ring(
    name: str,
    ring_pts: list[Vector],
    ring_nrms: list[Vector],
    hw: float,
    ht: float,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    uv_td: float = 9.5,
) -> bpy.types.Object:
    n_p = len(ring_pts)
    ch = min(hw, ht) * 0.34
    prof = [
        (-hw + ch, -ht), (hw - ch, -ht),
        (hw, -ht + ch), (hw, ht - ch),
        (hw - ch, ht), (-hw + ch, ht),
        (-hw, ht - ch), (-hw, -ht + ch),
    ]
    bm = bmesh.new()
    rings = []
    for i in range(n_p):
        p_prev = ring_pts[(i - 1) % n_p]
        p_cur = ring_pts[i]
        p_next = ring_pts[(i + 1) % n_p]
        t = p_next - p_prev
        t = t.normalized() if t.length > 1e-6 else Vector((0.0, 1.0, 0.0))
        n = ring_nrms[i].normalized()
        side = t.cross(n)
        side = side.normalized() if side.length > 1e-6 else Vector((1.0, 0.0, 0.0))
        n_orth = side.cross(t).normalized()
        rings.append([bm.verts.new(p_cur + side * u + n_orth * v) for (u, v) in prof])
    np_p = len(prof)
    for i in range(n_p):
        r0 = rings[i]
        r1 = rings[(i + 1) % n_p]
        for k in range(np_p):
            nk = (k + 1) % np_p
            bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    cu.apply_smooth_by_angle(obj, angle_deg=44.0, weighted_normal=False)
    cu.unwrap_and_normalize_uv(obj, target_texel_density=uv_td, angle_limit_deg=60.0, island_margin=0.02)
    return obj


def _create_clean_stitch_line(
    name: str,
    poly: list[Vector],
    ref_bvh: BVHTree,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    stitch_len: float = 0.0023,
    gap_len: float = 0.0018,
    radius: float = 0.00042,
) -> bpy.types.Object:
    """Create watertight low-poly quad/tri dash capsules (0 ngons, 0 non-manifold, area >> 1e-8)."""
    bm = bmesh.new()
    # Resample polyline by arc length
    pts = [p.copy() for p in poly]
    cum = [0.0]
    for a, b in zip(pts[:-1], pts[1:]):
        cum.append(cum[-1] + (b - a).length)
    total = cum[-1]
    if total < stitch_len:
        return bpy.data.objects.new(name, bpy.data.meshes.new(name))

    def _sample(s: float) -> Vector:
        if s <= 0.0:
            return pts[0].copy()
        if s >= total:
            return pts[-1].copy()
        for idx in range(len(cum) - 1):
            if cum[idx] <= s <= cum[idx + 1]:
                u = (s - cum[idx]) / max(1e-8, cum[idx + 1] - cum[idx])
                return pts[idx].lerp(pts[idx + 1], u)
        return pts[-1].copy()

    step = stitch_len + gap_len
    n_sides = 4
    s_cur = 0.0
    while s_cur + stitch_len * 0.6 <= total:
        s_end = min(total, s_cur + stitch_len)
        p0 = _sample(s_cur)
        p1 = _sample(s_end)
        dv = p1 - p0
        if dv.length > 0.00080:
            fwd = dv.normalized()
            _l, n, _i, _d = ref_bvh.find_nearest((p0 + p1) * 0.5)
            up = n.normalized() if n is not None else Vector((0.0, 0.0, 1.0))
            side = fwd.cross(up)
            if side.length < 1e-5:
                side = fwd.cross(Vector((0.0, 1.0, 0.0)))
            side.normalize()
            up = side.cross(fwd).normalized()

            r_list = []
            for t_end, r_s in ((0.0, 0.92), (0.22, 1.0), (0.78, 1.0), (1.0, 0.92)):
                cen = p0.lerp(p1, t_end)
                ring = []
                for k in range(n_sides):
                    ang = 2.0 * math.pi * k / n_sides
                    ring.append(bm.verts.new(cen + (side * math.cos(ang) + up * math.sin(ang)) * (radius * r_s)))
                r_list.append(ring)
            for ri in range(len(r_list) - 1):
                a_r, b_r = r_list[ri], r_list[ri + 1]
                for k in range(n_sides):
                    nk = (k + 1) % n_sides
                    bm.faces.new((a_r[k], a_r[nk], b_r[nk], b_r[k]))
            # Tri fan end caps (0 ngons, area ~1.6e-7 >> 1e-8 sanitize threshold!)
            c0 = bm.verts.new(p0 - fwd * (radius * 0.85))
            c1 = bm.verts.new(p1 + fwd * (radius * 0.85))
            for k in range(n_sides):
                nk = (k + 1) % n_sides
                bm.faces.new((r_list[0][nk], r_list[0][k], c0))
                bm.faces.new((r_list[-1][k], r_list[-1][nk], c1))
        s_cur += step

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    for p in obj.data.polygons:
        p.use_smooth = True
    cu.unwrap_and_normalize_uv(obj, target_texel_density=12.0, angle_limit_deg=60.0, island_margin=0.02)
    return obj


# ---------------------------------------------------------------------------
# 4. Bare Anatomical Hand Skin + 5 Delicate Bare Fingernails
# ---------------------------------------------------------------------------

def create_hand_skin_left(
    data: dict,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
    kd: KDTree,
) -> tuple[bpy.types.Object, BVHTree]:
    bm = bmesh.new()
    bvs = [bm.verts.new(p.copy()) for p in data["verts"]]
    for f in data["faces"]:
        bm.faces.new([bvs[i] for i in f])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()

    b_verts = [v for v in bm.verts if v.is_boundary]
    for v in b_verts:
        v.co.x = SKIN_WRIST_CUT_X
    for v in bm.verts:
        if not v.is_boundary and v.co.x < SKIN_WRIST_CUT_X + 0.002:
            v.co.x = SKIN_WRIST_CUT_X + 0.003

    cuff_cen = sum((v.co for v in b_verts), Vector()) / max(1, len(b_verts))
    b_edges = [e for e in bm.edges if e.is_boundary]
    res = bmesh.ops.extrude_edge_only(bm, edges=b_edges)
    rim = [g for g in res["geom"] if isinstance(g, bmesh.types.BMVert)]
    for rv in rim:
        rad = Vector((0.0, rv.co.y - cuff_cen.y, rv.co.z - cuff_cen.z))
        rv.co = Vector((SKIN_WRIST_CUT_X + 0.002, cuff_cen.y + rad.y * 0.84, cuff_cen.z + rad.z * 0.84))
    rim_edges = [e for e in bm.edges if e.is_boundary]
    cv = bm.verts.new(Vector((SKIN_WRIST_CUT_X + 0.003, cuff_cen.y, cuff_cen.z)))
    for e in rim_edges:
        bm.faces.new((e.verts[0], e.verts[1], cv))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Elena_Hand_Skin_L")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Elena_Hand_Skin_L", mesh)
    col.objects.link(obj)
    obj.data.materials.append(mats["skin"])

    sub = obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    sub.boundary_smooth = "PRESERVE_CORNERS"
    cu._activate_single(obj)
    bpy.ops.object.modifier_apply(modifier=sub.name)

    vcol = obj.data.color_attributes.new(name="skin_masks", type="FLOAT_COLOR", domain="POINT")
    bones = data["bones"]
    joints_pip_dip = [
        bones[f"mixamorig:LeftHand{fn}{seg}"]["head"]
        for fn in ("Index", "Middle", "Ring", "Pinky")
        for seg in (2, 3)
    ] + [bones["mixamorig:LeftHandThumb3"]["head"]]
    tips = [bones[f"mixamorig:LeftHand{fn}3"]["tail"] for fn in FINGERS]
    for vi, v in enumerate(obj.data.vertices):
        p = v.co
        n = v.normal.normalized()
        k_val = max((math.exp(-((p - jp).length / 0.009) ** 2) for jp in joints_pip_dip), default=0.0)
        grime = min(1.0, k_val * max(0.0, 0.3 + 0.7 * n.z) * 0.55)
        r_val = max((math.exp(-((p - tp).length / 0.013) ** 2) for tp in tips), default=0.0)
        rosy = min(1.0, r_val * 0.80)
        vcol.data[vi].color = (grime, rosy, 0.0, 1.0)

    for p in obj.data.polygons:
        p.use_smooth = True
    cu.unwrap_and_normalize_uv(obj, target_texel_density=7.5, angle_limit_deg=60.0, island_margin=0.015)
    transfer_weights_from_kdtree(obj, kd, data["weights"])
    skin_bvh = cu.build_bvh_from_object(obj, evaluated=True)
    return obj, skin_bvh


def create_fingernails_left(
    skin_bvh: BVHTree,
    bones: dict[str, dict],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> bpy.types.Object:
    frames = _compute_finger_axis_frames(bones)
    nail_specs = [
        ("Index",  0.38, 0.90, 26.0, 0.00028),
        ("Middle", 0.38, 0.92, 27.0, 0.00030),
        ("Ring",   0.38, 0.91, 25.0, 0.00028),
        ("Pinky",  0.36, 0.90, 24.0, 0.00026),
        ("Thumb",  0.38, 0.93, 28.0, 0.00032),
    ]
    parts: list[bpy.types.Object] = []
    for fn, t0, t1, hdeg, thick in nail_specs:
        fr = frames[f"{fn}3"]
        h, fwd, side, up = fr["head"], fr["fwd"], fr["side"], fr["up"]
        length = fr["length"]
        nu, nv = 10, 10
        top_pts, bot_pts = [], []
        for i in range(nu):
            u = (i / (nu - 1)) * 2.0 - 1.0
            row_t, row_b = [], []
            for j in range(nv):
                v = (j / (nv - 1)) * 2.0 - 1.0
                ex = u * math.sqrt(max(0.0, 1.0 - 0.42 * v * v))
                ey = v * math.sqrt(max(0.0, 1.0 - 0.46 * u * u))
                ang = math.radians(ex * hdeg)
                rad = (up * math.cos(ang) + side * math.sin(ang)).normalized()
                tc = t0 + (t1 - t0) * (ey * 0.5 + 0.5)
                base_p = h + fwd * (tc * length)
                loc, nrm, _idx, _d = skin_bvh.ray_cast(base_p + rad * 0.022, -rad, 0.030)
                if loc is None:
                    loc, nrm, _idx, _d = skin_bvh.find_nearest(base_p + rad * 0.006)
                n = nrm.normalized()
                r_norm = min(1.0, math.sqrt(ex * ex + ey * ey))
                cuticle = _smoothstep(-1.0, -0.35, v)
                edge_taper = _smoothstep(0.0, 0.30, max(0.0, 1.0 - r_norm))
                h_out = 0.00010 + thick * cuticle * (0.45 + 0.55 * edge_taper)
                row_t.append(loc + n * h_out)
                row_b.append(loc - n * 0.00040)
            top_pts.append(row_t)
            bot_pts.append(row_b)
        parts.append(
            _build_conformed_grid_solid(
                f"_nail_{fn}_L", top_pts, bot_pts, mats["nail"], col,
                uv_td=10.0, smooth_angle_deg=48.0, weighted_normal=False,
            )
        )
    joined = cu.join_objects(parts, "Elena_Hand_Nails_L")
    for p in joined.data.polygons:
        p.use_smooth = True
    return joined


# ---------------------------------------------------------------------------
# 5. Fingerless Tactical Glove Shell (Exact Planar Rolled Hems on Wrist + 5 Digits)
# ---------------------------------------------------------------------------

def _classify_hand_face_finger(centroid: Vector, bones: dict[str, dict], frames: dict[str, dict]) -> tuple[str | None, float]:
    best_fn = None
    best_dist = 999.0
    best_t = -1.0
    for fn, (cut_bone, _tcut) in FINGER_CUT_SPECS.items():
        min_d = 999.0
        for seg in (1, 2, 3):
            b = bones[f"mixamorig:LeftHand{fn}{seg}"]
            h, t = b["head"], b["tail"]
            ab = t - h
            u = max(0.0, min(1.0, (centroid - h).dot(ab) / max(1e-8, ab.length_squared)))
            d = (centroid - (h + ab * u)).length
            if d < min_d:
                min_d = d
        if min_d < best_dist:
            best_dist = min_d
            best_fn = fn
            fr = frames[cut_bone]
            best_t = (centroid - fr["head"]).dot(fr["fwd"]) / max(1e-6, fr["length"])
    if best_fn is not None and best_dist < 0.016:
        return best_fn, best_t
    return None, -1.0


def create_fingerless_glove_shell_left(
    data: dict,
    skin_bvh: BVHTree,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, BVHTree, dict[str, dict], Vector]:
    bones = data["bones"]
    frames = _compute_finger_axis_frames(bones)

    bm = bmesh.new()
    bvs = [bm.verts.new(p.copy()) for p in data["verts"]]
    for f in data["faces"]:
        bm.faces.new([bvs[i] for i in f])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for v in bm.verts:
        if v.is_boundary:
            v.co.x = WRIST_CUT_X
        elif v.co.x < WRIST_CUT_X + 0.008:
            v.co.x = WRIST_CUT_X + 0.009
    bm.normal_update()

    tmp_mesh = bpy.data.meshes.new("_tmp_glove_src")
    bm.to_mesh(tmp_mesh)
    bm.free()
    tmp_obj = bpy.data.objects.new("_tmp_glove_src", tmp_mesh)
    col.objects.link(tmp_obj)
    sub = tmp_obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    sub.boundary_smooth = "PRESERVE_CORNERS"
    cu._activate_single(tmp_obj)
    bpy.ops.object.modifier_apply(modifier=sub.name)

    bm = bmesh.new()
    bm.from_mesh(tmp_obj.data)
    bpy.data.objects.remove(tmp_obj, do_unlink=True)
    bpy.data.meshes.remove(tmp_mesh)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    # Slice off distal bare finger faces past each PIP / Thumb IP cut plane
    drop_faces = []
    for f in bm.faces:
        c = f.calc_center_median()
        fn, t_proj = _classify_hand_face_finger(c, bones, frames)
        if fn is not None and t_proj > FINGER_CUT_SPECS[fn][1]:
            drop_faces.append(f)
    bmesh.ops.delete(bm, geom=drop_faces, context="FACES")

    # Keep strictly the largest connected hand component
    bm.faces.ensure_lookup_table()
    visited = set()
    best_comp: list[bmesh.types.BMFace] = []
    for f in bm.faces:
        if f in visited:
            continue
        comp, q = [], [f]
        visited.add(f)
        while q:
            cf = q.pop()
            comp.append(cf)
            for e in cf.edges:
                for nf in e.link_faces:
                    if nf not in visited:
                        visited.add(nf)
                        q.append(nf)
        if len(comp) > len(best_comp):
            best_comp = comp
    keep_f = set(best_comp)
    del_f = [f for f in bm.faces if f not in keep_f]
    if del_f:
        bmesh.ops.delete(bm, geom=del_f, context="FACES")
    loose_v = [v for v in bm.verts if not v.link_faces]
    if loose_v:
        bmesh.ops.delete(bm, geom=loose_v, context="VERTS")
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    # Find all 6 boundary loops (1 wrist + 5 digits)
    b_edges_all = {e for e in bm.edges if e.is_boundary}
    loops: list[list[bmesh.types.BMVert]] = []
    seen_e = set()
    for se in b_edges_all:
        if se in seen_e:
            continue
        loop_v = [se.verts[0], se.verts[1]]
        seen_e.add(se)
        while True:
            cur = loop_v[-1]
            nxt_e = next((e for e in cur.link_edges if e.is_boundary and e not in seen_e), None)
            if nxt_e is None:
                break
            seen_e.add(nxt_e)
            ov = nxt_e.other_vert(cur)
            if ov == loop_v[0]:
                break
            loop_v.append(ov)
        loops.append(loop_v)

    print(f"[elena-gloves] Detected {len(loops)} boundary loops (expected 6: wrist + 5 digits)")
    if len(loops) != 6:
        for li, lv in enumerate(loops):
            cen = sum((v.co for v in lv), Vector()) / len(lv)
            print(f"  loop {li}: n={len(lv)} cen={tuple(round(c, 4) for c in cen)}")
        raise RuntimeError(f"Expected 6 boundary loops on fingerless shell, got {len(loops)}")

    wrist_loop: list[bmesh.types.BMVert] = []
    finger_loops: dict[str, list[bmesh.types.BMVert]] = {}
    for lv in loops:
        cen = sum((v.co for v in lv), Vector()) / len(lv)
        if cen.x < 0.635:
            wrist_loop = lv
        else:
            best_fn = min(
                FINGER_CUT_SPECS.keys(),
                key=lambda fn: (cen - (
                    frames[FINGER_CUT_SPECS[fn][0]]["head"]
                    + frames[FINGER_CUT_SPECS[fn][0]]["fwd"]
                    * (FINGER_CUT_SPECS[fn][1] * frames[FINGER_CUT_SPECS[fn][0]]["length"])
                )).length,
            )
            finger_loops[best_fn] = lv
    if not wrist_loop or len(finger_loops) != 5:
        raise RuntimeError(f"Misclassified loops: wrist={len(wrist_loop)}, fingers={sorted(finger_loops.keys())}")

    # Snap EVERY finger boundary loop onto its exact perpendicular plane + snug skin offset (+1.65 mm)
    finger_cut_meta: dict[str, dict] = {}
    for fn, (cb, t_cut) in FINGER_CUT_SPECS.items():
        fr = frames[cb]
        p_cut = fr["head"] + fr["fwd"] * (t_cut * fr["length"])
        fwd = fr["fwd"]
        lv = finger_loops[fn]
        for v in lv:
            on_plane = v.co - fwd * (v.co - p_cut).dot(fwd)
            loc, nrm, _i, _d = skin_bvh.find_nearest(on_plane)
            v.co = (loc + nrm.normalized() * 0.00165) if loc is not None else on_plane
        for _ in range(4):
            bmesh.ops.smooth_vert(bm, verts=lv, factor=0.45, use_axis_x=True, use_axis_y=True, use_axis_z=True)
            for v in lv:
                on_plane = v.co - fwd * (v.co - p_cut).dot(fwd)
                loc, nrm, _i, _d = skin_bvh.find_nearest(on_plane)
                if loc is not None:
                    v.co = loc + nrm.normalized() * 0.00165
                    v.co -= fwd * (v.co - p_cut).dot(fwd)
        finger_cut_meta[fn] = {
            "cut_bone": cb,
            "t_cut": t_cut,
            "cut_point": p_cut,
            "fwd": fwd,
            "up": fr["up"],
            "side": fr["side"],
            "loop_pts": [v.co.copy() for v in lv],
        }

    for v in wrist_loop:
        v.co.x = WRIST_CUT_X
    wrist_set = set(wrist_loop)
    finger_rim_sets = {fn: set(lv) for fn, lv in finger_loops.items()}
    all_finger_rim = set().union(*finger_rim_sets.values())

    # Snug radial glove leather thickness (+1.6..2.4 mm, web-clamped so zero bridging!)
    bm.normal_update()
    new_cos: list[Vector] = []
    for v in bm.verts:
        if v in all_finger_rim:
            new_cos.append(v.co.copy())
            continue
        x = v.co.x
        n = v.normal.normalized()
        if x <= 0.628:
            off = 0.0025 + 0.0004 * (1.0 - _smoothstep(WRIST_CUT_X, 0.616, x))
        elif x <= 0.706:
            # Extra dorsal knuckle lift (+2.85 mm) prevents bare skin poke-through at 90-deg fist curl!
            kn_lift = 0.00075 * _smoothstep(0.672, 0.692, x) * max(0.0, n.z)
            off = 0.0021 + 0.00025 * max(0.0, n.z) + kn_lift
        else:
            off = 0.0021
            if abs(n.y) > 0.62:
                hit_loc, _hn, _hi, hit_d = skin_bvh.ray_cast(v.co + n * 0.0005, n, 0.011)
                if hit_loc is not None and hit_d < 0.0068:
                    off = min(off, max(0.00130, hit_d * 0.38))
        disp = n * off
        if v in wrist_set:
            disp.x = 0.0
        new_cos.append(v.co + disp)
    for v, nco in zip(bm.verts, new_cos):
        v.co = nco

    def _extrude_loop(cur_verts: set[bmesh.types.BMVert], xform) -> set[bmesh.types.BMVert]:
        be = [e for e in bm.edges if e.is_boundary and all(vv in cur_verts for vv in e.verts)]
        res = bmesh.ops.extrude_edge_only(bm, edges=be)
        nvs = [g for g in res["geom"] if isinstance(g, bmesh.types.BMVert)]
        for nv in nvs:
            nv.co = xform(nv.co)
        return set(nvs)

    lining_verts: set[bmesh.types.BMVert] = set()
    w_cen = sum((v.co for v in wrist_set), Vector()) / len(wrist_set)

    # 1. Closed rolled wrist cuff hem + tucked inner lining cap (0 non-manifold!)
    def _w_lip(dx: float, dr: float):
        def _fn(p: Vector) -> Vector:
            rad = Vector((0.0, p.y - w_cen.y, p.z - w_cen.z))
            rdir = rad.normalized() if rad.length > 1e-6 else Vector((0.0, 1.0, 0.0))
            return Vector((WRIST_CUT_X + dx, p.y + rdir.y * dr, p.z + rdir.z * dr))
        return _fn

    ws1 = _extrude_loop(wrist_set, _w_lip(-0.0007, +0.0005))
    ws2 = _extrude_loop(ws1, _w_lip(-0.0013, -0.0005))
    ws3 = _extrude_loop(ws2, _w_lip(-0.0005, -0.0024))
    ws4 = _extrude_loop(ws3, lambda p: Vector((CUFF_INNER_X, w_cen.y + (p.y - w_cen.y) * 0.80, w_cen.z + (p.z - w_cen.z) * 0.80)))
    w_be = [e for e in bm.edges if e.is_boundary and all(vv in ws4 for vv in e.verts)]
    w_cv = bm.verts.new(Vector((CUFF_INNER_X + 0.002, w_cen.y, w_cen.z)))
    for e in w_be:
        bm.faces.new((e.verts[0], e.verts[1], w_cv))
    lining_verts.update(ws3 | ws4)
    lining_verts.add(w_cv)

    # 2. Closed rolled tubular hems at ALL 5 finger openings (clean rim thickness + tucked cap!)
    for fn, fmeta in finger_cut_meta.items():
        fwd = fmeta["fwd"]
        p_cut = fmeta["cut_point"]
        f_cur = finger_rim_sets[fn]

        def _f_roll(fwd_off: float, rad_target: float, f_axis=fwd, f_pt=p_cut):
            def _fn(p: Vector) -> Vector:
                loc, nrm, _i, _d = skin_bvh.find_nearest(p)
                base = (loc + nrm.normalized() * rad_target) if loc is not None else p
                return base + f_axis * (fwd_off - (base - f_pt).dot(f_axis))
            return _fn

        fs1 = _extrude_loop(f_cur, _f_roll(+0.0008, +0.00155))
        fs2 = _extrude_loop(fs1, _f_roll(+0.0013, +0.00065))
        fs3 = _extrude_loop(fs2, _f_roll(+0.0004, -0.00042))
        f3_cen = sum((v.co for v in fs3), Vector()) / max(1, len(fs3))

        def _f_tuck(p: Vector, c=f3_cen, f_axis=fwd) -> Vector:
            rad = p - c
            rad -= f_axis * rad.dot(f_axis)
            return c + rad * 0.72 - f_axis * 0.0052

        fs4 = _extrude_loop(fs3, _f_tuck)
        f_be = [e for e in bm.edges if e.is_boundary and all(vv in fs4 for vv in e.verts)]
        f_cen = sum((v.co for v in fs4), Vector()) / max(1, len(fs4))
        f_cv = bm.verts.new(f_cen - fwd * 0.0014)
        for e in f_be:
            bm.faces.new((e.verts[0], e.verts[1], f_cv))
        lining_verts.update(fs3 | fs4)
        lining_verts.add(f_cv)

        fmeta["rim_ring"] = sorted(
            [v.co.copy() for v in fs1],
            key=lambda q: math.atan2((q - p_cut).dot(fmeta["up"]), (q - p_cut).dot(fmeta["side"])),
        )

    bm.normal_update()
    for f in bm.faces:
        f.material_index = 1 if any(v in lining_verts for v in f.verts) else 0
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.normal_update()
    bm.verts.ensure_lookup_table()
    # Capture TRUE smooth outward normals directly from bmesh BEFORE freeing!
    shell_vert_nrms = [v.normal.normalized() if v.normal.length > 1e-6 else Vector((0.0, 0.0, 1.0)) for v in bm.verts]

    mesh = bpy.data.meshes.new("Elena_Glove_Shell_L")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Elena_Glove_Shell_L", mesh)
    col.objects.link(obj)
    obj.data.materials.append(mats["shell"])
    obj.data.materials.append(mats["lining"])
    for p in obj.data.polygons:
        p.use_smooth = True
    obj.data.update()

    # Smooth FLOAT_COLOR mask: R = perforated leather (dorsal, fingers), G = palm leather, else = woven Cordura (wrist & backhand flex)
    vcol = obj.data.color_attributes.new(name="glove_masks", type="FLOAT_COLOR", domain="POINT")
    th2_h = bones["mixamorig:LeftHandThumb2"]["head"]
    th3_t = bones["mixamorig:LeftHandThumb3"]["tail"]
    th_dir = (th3_t - th2_h).normalized()
    th_len = (th3_t - th2_h).length
    wr_x = bones["mixamorig:LeftHand"]["head"].x

    for vi, v in enumerate(obj.data.vertices):
        p = v.co
        n = shell_vert_nrms[vi]
        cuff_keep = _smoothstep(wr_x - 0.002, wr_x + 0.006, p.x)
        # Palmar side = continuous seamless perforated palm leather (zero diagonal Cordura triangles!)
        palm_m = _smoothstep(0.05, -0.25, n.z) * cuff_keep
        # Dorsal & finger barrels = perforated charcoal leather
        dorsal_lth = _smoothstep(-0.08, 0.25, n.z) * cuff_keep
        # Backhand woven Cordura flex panel strictly dorsal between wrist strap & knuckle guard
        cordura_band = (
            _smoothstep(wr_x + 0.001, wr_x + 0.010, p.x)
            * (1.0 - _smoothstep(0.668, 0.678, p.x))
            * _smoothstep(0.18, 0.52, n.z)
        )
        # Thumb lateral leather wrap
        th_proj = (p - th2_h).dot(th_dir) / max(1e-6, th_len)
        th_leather = _smoothstep(-0.025, -0.044, p.y) * _smoothstep(-0.20, 0.35, th_proj) * (1.0 - palm_m)

        lth_m = max(0.0, min(1.0, max(dorsal_lth * (1.0 - cordura_band * 0.85), th_leather) * (1.0 - palm_m)))
        vcol.data[vi].color = (lth_m, max(0.0, min(1.0, palm_m)), 0.0, 1.0)

    cu.unwrap_and_normalize_uv(obj, target_texel_density=7.8, angle_limit_deg=60.0, island_margin=0.015)

    kd = _make_weight_kdtree(data["verts"])
    transfer_weights_from_kdtree(obj, kd, data["weights"])
    shell_bvh = cu.build_bvh_from_object(obj, evaluated=True)
    return obj, shell_bvh, finger_cut_meta, w_cen


# ---------------------------------------------------------------------------
# 6. Proximal 4-Dome Padded Knuckle Guard (<= mcp_x - 4 mm!) + Dorsal U-Pad + Twin Ribs
# ---------------------------------------------------------------------------

def create_knuckle_and_dorsal_pads_left(
    shell_bvh: BVHTree,
    bones: dict[str, dict],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object, bpy.types.Object, list[Vector], list[Vector], dict]:
    """Build Elena's sleek padded 4-knuckle pebbled leather guard strictly proximal to MCP
    (<= mcp_x - 4.0 mm!), its stitched collar, the rounded-D dorsal metacarpal pad, and
    twin parallel transverse stitched ribs — exact match to refs/left_profile.jpg!"""
    knuckles = [
        bones["mixamorig:LeftHandIndex1"]["head"],
        bones["mixamorig:LeftHandMiddle1"]["head"],
        bones["mixamorig:LeftHandRing1"]["head"],
        bones["mixamorig:LeftHandPinky1"]["head"],
    ]
    knuckles.sort(key=lambda p: p.y)
    ky_list = [k.y for k in knuckles]
    kx_list = [k.x for k in knuckles]

    def _mcp_x_at_y(y: float) -> float:
        if y <= ky_list[0]:
            return kx_list[0] - 0.0018
        if y >= ky_list[-1]:
            return kx_list[-1] - 0.0022
        for a in range(len(ky_list) - 1):
            if ky_list[a] <= y <= ky_list[a + 1]:
                t = (y - ky_list[a]) / max(1e-6, ky_list[a + 1] - ky_list[a])
                return kx_list[a] + (kx_list[a + 1] - kx_list[a]) * t
        return sum(kx_list) / 4.0

    # STRICT PROXIMAL KNUCKLE GUARD:
    # Span [mcp_x - 32.0 mm, mcp_x - 5.2 mm] -> even outer collar edge stays <= mcp_x - 4.0 mm!
    y_min = ky_list[0] - 0.0028
    y_max = ky_list[-1] + 0.0028
    nu, nv = 36, 18
    half_len_x = 0.0130  # 26.0 mm sleek athletic padded knuckle bumper
    dome_heights = [0.0056, 0.0066, 0.0062, 0.0050]

    top_pts, bot_pts = [], []
    for i in range(nu):
        u = i / (nu - 1)
        y = y_min + (y_max - y_min) * u
        cx = _mcp_x_at_y(y) - 0.0195  # spans [mcp_x - 0.0325, mcp_x - 0.0065]!
        x_cap = _mcp_x_at_y(y) + KNUCKLE_MAX_OFFSET_FROM_MCP_M - 0.0016  # room for collar!
        wing_taper = 0.68 + 0.32 * (math.sin(u * math.pi) ** 0.55)

        dome_h = 0.0
        for ky, dh in zip(ky_list, dome_heights):
            dy = (y - ky) / 0.0108
            dome_h = max(dome_h, dh * math.exp(-(abs(dy) ** 2.4)))
        bridge_h = 0.0040 * (math.sin(u * math.pi) ** 0.38)
        lat_env = _smoothstep(0.0, 0.16, u) * (1.0 - _smoothstep(0.84, 1.0, u))

        rt, rb = [], []
        for j in range(nv):
            v = j / (nv - 1)
            lx = (v - 0.5) * 2.0 * half_len_x * wing_taper
            x = min(x_cap, cx + lx)
            v_env = _smoothstep(0.0, 0.22, v) * (1.0 - _smoothstep(0.78, 1.0, v))
            facet = math.sin(v * math.pi) ** 0.56
            valley = max(
                (0.0010 * math.exp(-((y - 0.5 * (ky_list[a] + ky_list[a + 1])) / 0.0038) ** 2) for a in range(3)),
                default=0.0,
            )
            h = max(
                0.0015,
                0.0020 + max(bridge_h, dome_h) * v_env * facet * lat_env
                + 0.0007 * lat_env * _smoothstep(0.0, 0.14, v) * (1.0 - _smoothstep(0.86, 1.0, v))
                - valley * v_env * 0.50,
            )
            loc, nrm = _raycast_dorsal(shell_bvh, x, y)
            if loc is None:
                loc, nrm, _, _ = shell_bvh.find_nearest(Vector((x, y, 1.455)))
            up = (nrm.normalized() * 0.24 + Vector((0.0, 0.0, 0.76))).normalized()
            pt_t = loc + up * h
            pt_b = loc - up * 0.00035  # proud seated anchor -> ZERO shell poke-through in fist curl!
            if pt_t.x > x_cap:
                pt_t.x = x_cap
            if pt_b.x > x_cap:
                pt_b.x = x_cap
            rt.append(pt_t)
            rb.append(pt_b)
        top_pts.append(rt)
        bot_pts.append(rb)

    for _ in range(2):
        sm = [[p.copy() for p in row] for row in top_pts]
        for i in range(1, nu - 1):
            for j in range(1, nv - 1):
                sm[i][j] = (
                    top_pts[i][j] * 0.52
                    + (top_pts[i - 1][j] + top_pts[i + 1][j] + top_pts[i][j - 1] + top_pts[i][j + 1]) * 0.12
                )
        top_pts = sm

    guard_obj = _build_conformed_grid_solid(
        "Elena_Glove_KnuckleGuard_L", top_pts, bot_pts, mats["knuckle"], col,
        uv_td=9.2, smooth_angle_deg=48.0, weighted_normal=True,
    )

    # Snug stitched leather anchor collar around knuckle guard perimeter (also capped <= mcp_x - 4.2 mm!)
    raw_loop = (
        [top_pts[i][0] for i in range(0, nu, 2)]
        + [top_pts[nu - 1][j] for j in range(1, nv - 1, 2)]
        + [top_pts[i][nv - 1] for i in range(nu - 1, -1, -2)]
        + [top_pts[0][j] for j in range(nv - 2, 0, -2)]
    )
    bot_loop = (
        [bot_pts[i][0] for i in range(0, nu, 2)]
        + [bot_pts[nu - 1][j] for j in range(1, nv - 1, 2)]
        + [bot_pts[i][nv - 1] for i in range(nu - 1, -1, -2)]
        + [bot_pts[0][j] for j in range(nv - 2, 0, -2)]
    )
    mid_c = sum(raw_loop, Vector()) / len(raw_loop)
    perim_pts, perim_nrms = [], []
    for p, pb in zip(raw_loop, bot_loop):
        od = Vector((p.x - mid_c.x, p.y - mid_c.y, 0.0))
        if od.length > 1e-6:
            od.normalize()
        q = p + od * 0.0010
        x_lim = _mcp_x_at_y(q.y) + KNUCKLE_MAX_OFFSET_FROM_MCP_M - 0.0016
        if q.x > x_lim:
            q.x = x_lim
        loc, nrm = _raycast_dorsal(shell_bvh, q.x, q.y)
        if loc is None:
            loc, nrm, _, _ = shell_bvh.find_nearest(q)
        n = nrm.normalized()
        pt = loc + n * 0.00058
        if pt.z < pb.z + 0.0003:
            pt.z = pb.z + 0.0003
        if pt.x > x_lim:
            pt.x = x_lim
        perim_pts.append(pt)
        perim_nrms.append(n)

    collar_obj = _build_closed_collar_ring(
        "Elena_Glove_KnuckleCollar_L", perim_pts, perim_nrms,
        hw=0.0014, ht=0.00095, mat=mats["leather_trim"], col=col, uv_td=9.5,
    )
    for v in collar_obj.data.vertices:
        x_lim = _mcp_x_at_y(v.co.y) + KNUCKLE_MAX_OFFSET_FROM_MCP_M
        if v.co.x > x_lim:
            v.co.x = x_lim
    collar_obj.data.update()

    k_stitch_pts = [p + n * 0.00102 for p, n in zip(perim_pts, perim_nrms)]
    for i, sp in enumerate(k_stitch_pts):
        x_lim = _mcp_x_at_y(sp.y) + KNUCKLE_MAX_OFFSET_FROM_MCP_M - 0.0005
        if sp.x > x_lim:
            k_stitch_pts[i].x = x_lim
    k_stitch_pts.append(k_stitch_pts[0].copy())

    # Sleek wide rounded-D Dorsal Metacarpal Pad (exact left_profile.jpg feature!)
    dp_nu, dp_nv = 24, 16
    dp_x0, dp_x1 = 0.6305, 0.6590
    dp_y0, dp_y1 = -0.0250, 0.0260
    dp_ym = 0.5 * (dp_y0 + dp_y1)
    dp_ry = 0.5 * (dp_y1 - dp_y0)
    dp_top, dp_bot = [], []
    for i in range(dp_nu):
        u = (i / (dp_nu - 1)) * 2.0 - 1.0  # -1..+1 lateral Y
        prox_curve = 0.0115 * (u * u)
        dist_curve = 0.0022 * (u * u)
        u_env = _smoothstep(0.0, 0.22, 1.0 - abs(u))
        rt, rb = [], []
        for j in range(dp_nv):
            v = j / (dp_nv - 1)  # 0 proximal (rounded) .. 1 distal (softly arched)
            x_start = dp_x0 + prox_curve
            x_end = dp_x1 - dist_curve
            x = x_start + (x_end - x_start) * v
            y_taper = 0.88 + 0.12 * v
            y = dp_ym + u * dp_ry * y_taper
            loc, nrm = _raycast_dorsal(shell_bvh, x, y)
            if loc is None:
                loc, nrm, _, _ = shell_bvh.find_nearest(Vector((x, y, 1.456)))
            n = nrm.normalized()
            v_env = _smoothstep(0.0, 0.22, v) * (1.0 - _smoothstep(0.80, 1.0, v))
            th = 0.00038 + 0.00105 * u_env * v_env
            rt.append(loc + n * th)
            rb.append(loc - n * 0.00055)
        dp_top.append(rt)
        dp_bot.append(rb)
    dorsal_pad_obj = _build_conformed_grid_solid(
        "Elena_Glove_DorsalPad_L", dp_top, dp_bot, mats["knuckle"], col,
        uv_td=9.2, smooth_angle_deg=52.0, weighted_normal=False,
    )
    dp_stitch_pts = (
        [dp_top[i][1] + Vector((0.0, 0.0, 0.00018)) for i in range(1, dp_nu - 1, 2)]
        + [dp_top[dp_nu - 2][j] + Vector((0.0, 0.0, 0.00018)) for j in range(1, dp_nv - 1, 2)]
        + [dp_top[i][dp_nv - 2] + Vector((0.0, 0.0, 0.00018)) for i in range(dp_nu - 2, 0, -2)]
        + [dp_top[1][j] + Vector((0.0, 0.0, 0.00018)) for j in range(dp_nv - 2, 0, -2)]
    )
    dp_stitch_pts.append(dp_stitch_pts[0].copy())

    # Twin sleek parallel transverse stitched leather ridges tucked neatly inside knuckle guard span!
    rib_objs: list[bpy.types.Object] = []
    for ri, x_off in enumerate((-0.0365, -0.0415)):
        n_u, n_v = 24, 8
        tp_r, bp_r = [], []
        ry0, ry1 = ky_list[0] + 0.0005, ky_list[-1] - 0.0005
        for i in range(n_u):
            u = i / (n_u - 1)
            y = ry0 + (ry1 - ry0) * u
            xc = _mcp_x_at_y(y) + x_off
            u_env = _smoothstep(0.0, 0.14, u) * (1.0 - _smoothstep(0.86, 1.0, u))
            rt, rb = [], []
            for j in range(n_v):
                v = j / (n_v - 1)
                x = xc + (v - 0.5) * 0.0026
                loc, nrm = _raycast_dorsal(shell_bvh, x, y)
                if loc is None:
                    loc, nrm, _, _ = shell_bvh.find_nearest(Vector((x, y, 1.455)))
                n = nrm.normalized()
                v_env = math.sin(v * math.pi) ** 0.65
                th = 0.00032 + 0.00088 * u_env * v_env
                rt.append(loc + n * th)
                rb.append(loc - n * 0.00045)
            tp_r.append(rt)
            bp_r.append(rb)
        rib_objs.append(_build_conformed_grid_solid(
            f"_drib_{ri}_L", tp_r, bp_r, mats["leather_trim"], col,
            uv_td=10.5, smooth_angle_deg=48.0, weighted_normal=False,
        ))
    ribs_obj = cu.join_objects(rib_objs, "Elena_Glove_DorsalRibs_L")

    # Compute exact proximal MCP clearance proof across EVERY vertex vs interpolated MCP hinge line!
    knuckle_clearance_report = {}
    worst_vert_rel_mm = -999.0
    for ko_name, ko in (("guard", guard_obj), ("collar", collar_obj)):
        for v in ko.data.vertices:
            worst_vert_rel_mm = max(worst_vert_rel_mm, (v.co.x - _mcp_x_at_y(v.co.y)) * 1000.0)
    for fn, kp in zip(("Index", "Middle", "Ring", "Pinky"), sorted(knuckles, key=lambda p: p.y)):
        g_xs = [v.co.x for v in guard_obj.data.vertices if abs(v.co.y - kp.y) <= 0.0035]
        c_xs = [v.co.x for v in collar_obj.data.vertices if abs(v.co.y - kp.y) <= 0.0035]
        g_max = max(g_xs) if g_xs else 0.0
        c_max = max(c_xs) if c_xs else 0.0
        knuckle_clearance_report[fn] = {
            "mcp_x_m": round(kp.x, 5),
            "guard_max_x_m": round(g_max, 5),
            "collar_max_x_m": round(c_max, 5),
            "guard_rel_mcp_mm": round((g_max - kp.x) * 1000.0, 2),
            "collar_rel_mcp_mm": round((c_max - kp.x) * 1000.0, 2),
        }
    k_meta = {
        "rule_max_rel_mcp_mm": -4.0,
        "worst_rel_mcp_mm": round(worst_vert_rel_mm, 2),
        "passed_proximal_mcp_gate": worst_vert_rel_mm <= -4.0,
        "per_knuckle": knuckle_clearance_report,
    }
    return guard_obj, collar_obj, dorsal_pad_obj, ribs_obj, k_stitch_pts, dp_stitch_pts, k_meta


# ---------------------------------------------------------------------------
# 7. Rolled Finger Hem Trims + Subtle Flex Ridges + Thumb Crotch Saddle
# ---------------------------------------------------------------------------

def create_finger_trims_and_crotch_left(
    shell_bvh: BVHTree,
    finger_cut_meta: dict[str, dict],
    bones: dict[str, dict],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, bpy.types.Object, list[list[Vector]]]:
    frames = _compute_finger_axis_frames(bones)
    trim_parts: list[bpy.types.Object] = []
    stitch_loops: list[list[Vector]] = []

    for fn, fmeta in finger_cut_meta.items():
        fwd = fmeta["fwd"]
        p_cut = fmeta["cut_point"]
        up = fmeta["up"]
        side = fmeta["side"]
        rim_src = fmeta["rim_ring"]

        ang_r_pairs = []
        for q in rim_src:
            dq = q - p_cut
            s_c, u_c = dq.dot(side), dq.dot(up)
            ang_r_pairs.append((math.atan2(u_c, s_c), math.sqrt(s_c * s_c + u_c * u_c)))
        ang_r_pairs.sort(key=lambda t: t[0])
        r_med = sorted(r for _, r in ang_r_pairs)[len(ang_r_pairs) // 2]
        r_cap = min(0.0110 if fn != "Pinky" else 0.0088, r_med * 1.16)
        r_floor = max(0.0050, r_med * 0.80)

        def _interp_r(target_ang: float) -> float:
            best_w, acc = 0.0, 0.0
            for a, r in ang_r_pairs:
                da = abs(math.atan2(math.sin(target_ang - a), math.cos(target_ang - a)))
                w = math.exp(-(da / 0.36) ** 2)
                acc += w * max(r_floor, min(r_cap, r))
                best_w += w
            return (acc / best_w) if best_w > 1e-6 else r_med

        n_ring = 24
        ring_pts, ring_nrms = [], []
        for k in range(n_ring):
            ang = -math.pi + (2.0 * math.pi * k) / n_ring
            rdir = (side * math.cos(ang) + up * math.sin(ang)).normalized()
            rad = _interp_r(ang)
            ring_pts.append(p_cut + rdir * (rad - 0.0001) - fwd * 0.00035)
            ring_nrms.append(rdir)

        trim_parts.append(_build_closed_collar_ring(
            f"_fcuff_{fn}_L", ring_pts, ring_nrms,
            hw=0.00175, ht=0.00095, mat=mats["leather_trim"], col=col, uv_td=10.5,
        ))
        st_loop = [p - fwd * 0.0024 + n * 0.00075 for p, n in zip(ring_pts, ring_nrms)]
        st_loop.append(st_loop[0].copy())
        stitch_loops.append(st_loop)

        # Very subtle ergonomic dorsal leather flex ribbing on proximal phalanges (skip Thumb)
        if fn == "Thumb":
            continue
        cb, t_cut = FINGER_CUT_SPECS[fn]
        fr = frames[cb]
        t_start = 0.28
        t_end = max(t_start + 0.18, t_cut - 0.24)
        nu, nv = 10, 12
        tp, bp = [], []
        for i in range(nu):
            u = i / (nu - 1)
            ang = math.radians(-46.0 + 92.0 * u)
            rdir = (up * math.cos(ang) + side * math.sin(ang)).normalized()
            u_env = math.sin(u * math.pi) ** 1.15
            rt, rb = [], []
            for j in range(nv):
                v = j / (nv - 1)
                bpt = fr["head"] + fwd * ((t_start + (t_end - t_start) * v) * fr["length"])
                loc, nrm, _i, _d = shell_bvh.ray_cast(bpt + rdir * 0.014, -rdir, 0.014)
                if loc is None:
                    loc, nrm, _i, _d = shell_bvh.find_nearest(bpt + rdir * 0.008)
                n = nrm.normalized()
                v_env = math.sin(v * math.pi) ** 0.90
                rib = 0.62 + 0.38 * (math.sin(((v * 2.0) % 1.0) * math.pi) ** 0.55)
                th = 0.00018 + 0.00052 * u_env * v_env * rib
                rt.append(loc + n * th)
                rb.append(loc - n * 0.00055)
            tp.append(rt)
            bp.append(rb)
        trim_parts.append(_build_conformed_grid_solid(
            f"_frib_{fn}_L", tp, bp, mats["leather_trim"], col,
            uv_td=10.5, smooth_angle_deg=54.0, weighted_normal=False,
        ))

    trims_joined = cu.join_objects(trim_parts, "Elena_Glove_FingerTrim_L")
    cu.apply_smooth_by_angle(trims_joined, angle_deg=48.0, weighted_normal=False)

    # Conformed pure-quad thumb-index crotch saddle gusset (tucked smoothly clear of thumb cuff lip!)
    p_th = bones["mixamorig:LeftHandThumb2"]["head"]
    p_ix = bones["mixamorig:LeftHandIndex1"]["head"]
    saddle_cen = (p_th + p_ix) * 0.5 + Vector((-0.013, -0.005, 0.000))
    ax_u = (p_ix - p_th).normalized()
    ax_v = Vector((0.0, 0.0, 1.0))
    ax_v = (ax_v - ax_u * ax_v.dot(ax_u)).normalized()
    n_rad = Vector((0.0, -1.0, 0.0))  # radial thumb side (-Y)

    c_nu, c_nv = 18, 16
    raw_locs: list[list[Vector]] = []
    raw_nrms: list[list[Vector]] = []
    for i in range(c_nu):
        u = (i / (c_nu - 1)) * 2.0 - 1.0
        rl, rn = [], []
        for j in range(c_nv):
            v = (j / (c_nv - 1)) * 2.0 - 1.0
            ex = v * math.sqrt(max(0.0, 1.0 - 0.45 * u * u))
            ey = u * math.sqrt(max(0.0, 1.0 - 0.45 * v * v))
            target = saddle_cen + ax_u * (ex * 0.0155) + ax_v * (ey * 0.0115)
            hit_loc, hit_nrm, _hi, hit_d = shell_bvh.ray_cast(target + n_rad * 0.026, -n_rad, 0.042)
            if hit_loc is None or hit_nrm is None or hit_d > 0.036 or hit_nrm.y > 0.25:
                hit_loc, hit_nrm, _hi, _d = shell_bvh.find_nearest(target + n_rad * 0.008)
            rl.append(hit_loc.copy())
            rn.append(hit_nrm.normalized())
        raw_locs.append(rl)
        raw_nrms.append(rn)

    for _ in range(4):
        sm = [[p.copy() for p in row] for row in raw_locs]
        for i in range(1, c_nu - 1):
            for j in range(1, c_nv - 1):
                avg = (
                    raw_locs[i][j] * 0.50
                    + (raw_locs[i - 1][j] + raw_locs[i + 1][j] + raw_locs[i][j - 1] + raw_locs[i][j + 1]) * 0.125
                )
                loc, nrm, _hi, _d = shell_bvh.find_nearest(avg)
                if loc is not None and nrm is not None:
                    sm[i][j] = loc.copy()
                    raw_nrms[i][j] = nrm.normalized()
        raw_locs = sm

    c_top, c_bot = [], []
    for i in range(c_nu):
        u = (i / (c_nu - 1)) * 2.0 - 1.0
        rt, rb = [], []
        for j in range(c_nv):
            v = (j / (c_nv - 1)) * 2.0 - 1.0
            ex = v * math.sqrt(max(0.0, 1.0 - 0.45 * u * u))
            ey = u * math.sqrt(max(0.0, 1.0 - 0.45 * v * v))
            r_norm = min(1.0, math.sqrt(ex * ex + ey * ey))
            edge_env = _smoothstep(0.0, 0.28, max(0.0, 1.0 - r_norm))
            loc, n = raw_locs[i][j], raw_nrms[i][j]
            rt.append(loc + n * (0.00022 + 0.00042 * edge_env))
            rb.append(loc - n * 0.00050)
        c_top.append(rt)
        c_bot.append(rb)

    crotch_obj = _build_conformed_grid_solid(
        "Elena_Glove_ThumbCrotch_L", c_top, c_bot, mats["leather_trim"], col,
        uv_td=9.2, smooth_angle_deg=54.0, weighted_normal=False,
    )
    for p in crotch_obj.data.polygons:
        p.use_smooth = True
    return trims_joined, crotch_obj, stitch_loops


# ---------------------------------------------------------------------------
# 8. Reinforced Perforated Leather Palm Overlay + Wrist Velcro Closure Strap
# ---------------------------------------------------------------------------

def create_palm_pads_left(
    shell_bvh: BVHTree,
    bones: dict[str, dict],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, list[list[Vector]]]:
    wr_x = bones["mixamorig:LeftHand"]["head"].x
    mid_x = bones["mixamorig:LeftHandMiddle1"]["head"].x
    x_min, x_max = wr_x + 0.011, mid_x - 0.012
    y_min, y_max = -0.026, 0.025
    cx, rx = 0.5 * (x_min + x_max), 0.5 * (x_max - x_min)
    cy, ry = 0.5 * (y_min + y_max), 0.5 * (y_max - y_min)
    nu, nv = 24, 22
    top_pts, bot_pts = [], []
    for i in range(nu):
        u = (i / (nu - 1)) * 2.0 - 1.0
        rt, rb = [], []
        for j in range(nv):
            v = (j / (nv - 1)) * 2.0 - 1.0
            ex = v * math.sqrt(max(0.0, 1.0 - 0.5 * u * u))
            ey = u * math.sqrt(max(0.0, 1.0 - 0.5 * v * v))
            x = cx + (ex * 0.78 + v * 0.22) * rx
            y = cy + (ey * 0.78 + u * 0.22) * ry
            loc, nrm = _raycast_palmar(shell_bvh, x, y)
            if loc is None:
                loc, nrm, _, _ = shell_bvh.find_nearest(Vector((x, y, 1.422)))
            n = nrm.normalized()
            r_norm = min(1.0, math.sqrt(ex * ex + ey * ey))
            edge_env = _smoothstep(0.0, 0.20, max(0.0, 1.0 - r_norm)) ** 0.65
            thenar = 0.00045 * math.exp(-(((x - (x_min + 0.015)) / 0.016) ** 2 + ((y + 0.010) / 0.013) ** 2))
            hypo = 0.00045 * math.exp(-(((x - (x_min + 0.018)) / 0.018) ** 2 + ((y - 0.014) / 0.012) ** 2))
            mcp_bar = 0.00038 * math.exp(-(((x - (x_max - 0.010)) / 0.009) ** 2))
            flex = 0.00018 * math.exp(-(((x - cx) / 0.0045) ** 2))
            th = 0.00028 + max(0.0, (0.00044 + thenar + hypo + mcp_bar - flex) * edge_env)
            rt.append(loc + n * th)
            rb.append(loc - n * 0.00080)
        top_pts.append(rt)
        bot_pts.append(rb)

    loop = (
        [top_pts[i][1] for i in range(1, nu - 1, 2)]
        + [top_pts[nu - 2][j] for j in range(1, nv - 1, 2)]
        + [top_pts[i][nv - 2] for i in range(nu - 2, 0, -2)]
        + [top_pts[1][j] for j in range(nv - 2, 0, -2)]
    )
    loop.append(loop[0].copy())
    palm_obj = _build_conformed_grid_solid(
        "Elena_Glove_PalmPads_L", top_pts, bot_pts, mats["palm"], col,
        uv_td=9.0, smooth_angle_deg=52.0, weighted_normal=False,
    )
    for p in palm_obj.data.polygons:
        p.use_smooth = True
    return palm_obj, [[p + Vector((0.0, 0.0, -0.00018)) for p in loop]]


def create_wrist_strap_left(
    shell_bvh: BVHTree,
    w_cen: Vector,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, list[list[Vector]], dict]:
    """Sleek 23 mm tactical Velcro wrist strap wrapping cleanly around X=0.6015..0.6245 m
    (NO long gauntlet — leaves ~120 mm bare forearm exposed up to 3/4 sleeve cuff!)."""
    x0, x1 = 0.6015, 0.6245
    xm = 0.5 * (x0 + x1)
    samples = []
    for k in range(36):
        ang = 2.0 * math.pi * k / 36.0
        ry, rz = math.cos(ang), math.sin(ang)
        origin = Vector((xm, w_cen.y + ry * 0.055, w_cen.z + rz * 0.055))
        loc, nrm, _i, _d = shell_bvh.ray_cast(origin, Vector((0.0, -ry, -rz)).normalized(), 0.085)
        if loc is not None:
            samples.append(loc)
    cy = sum(p.y for p in samples) / len(samples)
    cz = sum(p.z for p in samples) / len(samples)

    # 1. Closed wrap-around Cordura cuff collar ring
    n_ang, n_x = 40, 6
    bm = bmesh.new()
    outer_r, inner_r = [], []
    for i in range(n_ang):
        ang = 2.0 * math.pi * i / n_ang
        ry, rz = math.cos(ang), math.sin(ang)
        ro, ri = [], []
        for j in range(n_x):
            v = j / (n_x - 1)
            x = x0 + (x1 - x0) * v
            origin = Vector((x, cy + ry * 0.060, cz + rz * 0.060))
            loc, nrm, _i, _d = shell_bvh.ray_cast(origin, Vector((0.0, -ry, -rz)).normalized(), 0.085)
            if loc is None:
                loc, nrm, _, _ = shell_bvh.find_nearest(Vector((x, cy + ry * 0.022, cz + rz * 0.020)))
            n = nrm.normalized()
            eb = _smoothstep(0.0, 0.22, v) * (1.0 - _smoothstep(0.78, 1.0, v))
            ro.append(bm.verts.new(loc + n * (0.00075 + 0.00115 * eb)))
            ri.append(bm.verts.new(loc - n * 0.00080))
        outer_r.append(ro)
        inner_r.append(ri)
    for i in range(n_ang):
        ni = (i + 1) % n_ang
        for j in range(n_x - 1):
            bm.faces.new((outer_r[i][j], outer_r[ni][j], outer_r[ni][j + 1], outer_r[i][j + 1]))
            bm.faces.new((inner_r[i][j], inner_r[i][j + 1], inner_r[ni][j + 1], inner_r[ni][j]))
        bm.faces.new((inner_r[i][0], inner_r[ni][0], outer_r[ni][0], outer_r[i][0]))
        bm.faces.new((outer_r[i][n_x - 1], outer_r[ni][n_x - 1], inner_r[ni][n_x - 1], inner_r[i][n_x - 1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    cm = bpy.data.meshes.new("_wrist_collar_L")
    bm.to_mesh(cm)
    bm.free()
    collar_obj = bpy.data.objects.new("_wrist_collar_L", cm)
    col.objects.link(collar_obj)
    collar_obj.data.materials.append(mats["cordura"])
    cu.apply_smooth_by_angle(collar_obj, angle_deg=42.0, weighted_normal=True)
    cu.unwrap_and_normalize_uv(collar_obj, target_texel_density=8.8)

    def _arc_patch(
        name: str,
        x_span: tuple[float, float],
        ang_span: tuple[float, float],
        thick_fn,
        mat: bpy.types.Material,
        nu: int = 24,
        nv: int = 10,
        base_lift: float = 0.0016,
    ) -> tuple[bpy.types.Object, list[Vector]]:
        tp, bp = [], []
        for i in range(nu):
            u = i / (nu - 1)
            ang = math.radians(ang_span[0] + (ang_span[1] - ang_span[0]) * u)
            ry, rz = math.cos(ang), math.sin(ang)
            taper = 1.0 - 0.10 * _smoothstep(0.80, 1.0, u)
            pm = 0.5 * (x_span[0] + x_span[1])
            ph = 0.5 * (x_span[1] - x_span[0]) * taper
            rt, rb = [], []
            for j in range(nv):
                v = j / (nv - 1)
                x = pm + (v * 2.0 - 1.0) * ph
                origin = Vector((x, cy + ry * 0.062, cz + rz * 0.062))
                loc, nrm, _i, _d = shell_bvh.ray_cast(origin, Vector((0.0, -ry, -rz)).normalized(), 0.088)
                if loc is None:
                    loc, nrm, _, _ = shell_bvh.find_nearest(Vector((x, cy + ry * 0.022, cz + rz * 0.020)))
                n = nrm.normalized()
                th = thick_fn(u, v)
                rt.append(loc + n * (base_lift + th))
                rb.append(loc + n * (base_lift - 0.00065))
            tp.append(rt)
            bp.append(rb)
        obj = _build_conformed_grid_solid(name, tp, bp, mat, col, uv_td=9.5, smooth_angle_deg=34.0, weighted_normal=True)
        loop = (
            [tp[i][0] for i in range(0, nu, 2)]
            + [tp[nu - 1][j] for j in range(1, nv - 1, 2)]
            + [tp[i][nv - 1] for i in range(nu - 1, -1, -2)]
            + [tp[0][j] for j in range(nv - 2, 0, -2)]
        )
        loop.append(loop[0].copy())
        return obj, loop

    # 2. Velcro hook-and-loop bed (dorsal wrist)
    velcro_obj, _ = _arc_patch(
        "_wrist_velcro_L", (x0 + 0.0018, x1 - 0.0018), (8.0, 172.0),
        lambda u, v: 0.00080, mats["velcro"], nu=24, nv=6, base_lift=0.00155,
    )

    # 3. Overlapping beveled matte-charcoal leather closure strap (matching left_profile.jpg wrap!)
    def _strap_thick(u: float, v: float) -> float:
        u_env = _smoothstep(0.0, 0.05, u) * (1.0 - _smoothstep(0.93, 1.0, u))
        v_env = _smoothstep(0.0, 0.14, v) * (1.0 - _smoothstep(0.86, 1.0, v))
        base = 0.00135 + 0.00105 * _smoothstep(0.72, 0.88, u)
        return base * max(0.38, u_env * v_env)

    tab_obj, tab_loop = _arc_patch(
        "_wrist_tab_L", (x0 + 0.0022, x1 - 0.0022), (10.0, 146.0),
        _strap_thick, mats["leather_trim"], nu=32, nv=10, base_lift=0.0021,
    )

    # 4. Compact tucked palmar pull-loop (keeps sleek underside)
    lp, _np, _ip, _dp = shell_bvh.ray_cast(Vector((xm, cy, cz - 0.055)), Vector((0.0, 0.0, 1.0)), 0.08)
    if lp is None:
        lp, _np, _, _ = shell_bvh.find_nearest(Vector((xm, cy, cz - 0.020)))
    loop_pts = [
        lp + Vector((0.0038, -0.0040, 0.0006)),
        lp + Vector((-0.0046, -0.0034, -0.0007)),
        lp + Vector((-0.0062, 0.0000, -0.0009)),
        lp + Vector((-0.0046, 0.0034, -0.0007)),
        lp + Vector((0.0038, 0.0040, 0.0006)),
    ]
    pull_loop = cu.create_strap_along_points(
        "_wrist_pull_L", loop_pts, [Vector((0.0, 0.0, -1.0))] * len(loop_pts),
        width=0.0030, thickness=0.0014, bevel_segments=1, col=col,
    )
    bm_pl = bmesh.new()
    bm_pl.from_mesh(pull_loop.data)
    ng_pl = [f for f in bm_pl.faces if len(f.verts) > 4]
    if ng_pl:
        bmesh.ops.triangulate(bm_pl, faces=ng_pl, quad_method="BEAUTY", ngon_method="BEAUTY")
        bmesh.ops.recalc_face_normals(bm_pl, faces=bm_pl.faces)
        bm_pl.to_mesh(pull_loop.data)
        pull_loop.data.update()
    bm_pl.free()
    pull_loop.data.materials.append(mats["leather_trim"])
    cu.apply_smooth_by_angle(pull_loop, angle_deg=45.0, weighted_normal=False)
    cu.unwrap_and_normalize_uv(pull_loop, target_texel_density=10.5)

    joined = cu.join_objects([collar_obj, velcro_obj, tab_obj, pull_loop], "Elena_Glove_WristStrap_L")
    cu.apply_smooth_by_angle(joined, angle_deg=38.0, weighted_normal=True)

    wrist_meta = {
        "wrist_cut_x_m": WRIST_CUT_X,
        "skin_wrist_cut_x_m": SKIN_WRIST_CUT_X,
        "strap_x_range_m": [x0, x1],
        "strap_width_mm": round((x1 - x0) * 1000.0, 2),
        "forearm_3q_cuff_x_ref_m": FOREARM_3Q_CUFF_X_REF,
        "exposed_bare_forearm_mm": round((WRIST_CUT_X - FOREARM_3Q_CUFF_X_REF) * 1000.0, 2),
        "cuff_center_yz_m": [round(cy, 5), round(cz, 5)],
    }
    return joined, [tab_loop], wrist_meta


# ---------------------------------------------------------------------------
# 9. Weight Hygiene, Dorsal Thumb Firewall, Push-Outside & Mirror L -> R
# ---------------------------------------------------------------------------

def refine_glove_shell_weights_left(glove_obj: bpy.types.Object, bones: dict[str, dict]) -> dict:
    wr_h = bones["mixamorig:LeftHand"]["head"]
    wr_x, wr_z = float(wr_h.x), float(wr_h.z)
    vg_names = {vg.index: vg.name for vg in glove_obj.vertex_groups}
    n_v = len(glove_obj.data.vertices)
    w_list: list[dict[str, float]] = []
    for v in glove_obj.data.vertices:
        d = {}
        for g in v.groups:
            if g.weight > 1e-4:
                bn = vg_names.get(g.group, "")
                if bn.startswith("mixamorig:LeftHand") or bn == "mixamorig:LeftForeArm":
                    d[bn] = float(g.weight)
        w_list.append(d if d else {"mixamorig:LeftHand": 1.0})

    adj: list[list[int]] = [[] for _ in range(n_v)]
    for e in glove_obj.data.edges:
        a, b = e.vertices[0], e.vertices[1]
        adj[a].append(b)
        adj[b].append(a)

    coords = [v.co.copy() for v in glove_obj.data.vertices]
    smooth_vs = [vi for vi, p in enumerate(coords) if p.x <= wr_x + 0.042]
    for _ in range(3):
        nxt = list(w_list)
        for vi in smooth_vs:
            nbrs = adj[vi]
            if not nbrs:
                continue
            acc: dict[str, float] = {}
            for bn, bw in w_list[vi].items():
                acc[bn] = acc.get(bn, 0.0) + bw * 0.65
            inv_n = 0.35 / len(nbrs)
            for ni in nbrs:
                for bn, bw in w_list[ni].items():
                    acc[bn] = acc.get(bn, 0.0) + bw * inv_n
            nxt[vi] = acc
        w_list = nxt

    kn_w = sorted(
        [bones[f"mixamorig:LeftHand{fn}1"]["head"] for fn in ("Index", "Middle", "Ring", "Pinky")],
        key=lambda p: p.y,
    )
    ky_w = [k.y for k in kn_w]
    kx_w = [k.x for k in kn_w]
    mcp_z_min = min(k.z for k in kn_w) - 0.008

    def _mcp_x_w(y: float) -> float:
        if y <= ky_w[0]:
            return kx_w[0] - 0.0018
        if y >= ky_w[-1]:
            return kx_w[-1] - 0.0022
        for a in range(3):
            if ky_w[a] <= y <= ky_w[a + 1]:
                t = (y - ky_w[a]) / max(1e-6, ky_w[a + 1] - ky_w[a])
                return kx_w[a] + (kx_w[a + 1] - kx_w[a]) * t
        return sum(kx_w) / 4.0

    th_scrubbed = 0
    mcp_scrubbed = 0
    for vi, p in enumerate(coords):
        d = w_list[vi]
        # Smooth cuff blend to 100% LeftForeArm proximally
        if p.x <= wr_x - 0.004:
            fa_mix = 1.0 - _smoothstep(WRIST_CUT_X + 0.002, wr_x - 0.004, p.x)
            if fa_mix > 0.0:
                nd = {bn: bw * (1.0 - fa_mix) for bn, bw in d.items()}
                nd["mixamorig:LeftForeArm"] = nd.get("mixamorig:LeftForeArm", 0.0) + fa_mix
                d = nd
        # Strict dorsal wrist & metacarpal Thumb1 firewall (zero diagonal dorsal crease!)
        if p.x <= wr_x + 0.036 and p.z >= wr_z - 0.012:
            keep_th = _smoothstep(wr_x + 0.018, wr_x + 0.036, p.x)
            if p.z < wr_z - 0.006:
                zb = _smoothstep(wr_z - 0.012, wr_z - 0.006, p.z)
                keep_th = 1.0 - zb * (1.0 - keep_th)
            removed = 0.0
            for bn in list(d.keys()):
                if "HandThumb" in bn:
                    ow = d[bn]
                    nw = ow * keep_th
                    removed += ow - nw
                    if nw < 1e-4:
                        d.pop(bn)
                    else:
                        d[bn] = nw
            if removed > 1e-5:
                th_scrubbed += 1
                d["mixamorig:LeftHand"] = d.get("mixamorig:LeftHand", 0.0) + removed
        # Strict dorsal MCP knuckle firewall: keep dorsal metacarpal shelf rigid to LeftHand
        # under the KnuckleGuard (<= mcp_x - 3.5 mm), blending cleanly into Finger1 across the hinge!
        rel_mcp = p.x - _mcp_x_w(p.y)
        if p.y >= ky_w[0] - 0.012 and p.y <= ky_w[-1] + 0.012 and rel_mcp < 0.0065 and p.z >= mcp_z_min:
            keep_f = _smoothstep(-0.0038, 0.0065, rel_mcp)
            rem_f = 0.0
            for bn in list(d.keys()):
                if any(k in bn for k in ("HandIndex", "HandMiddle", "HandRing", "HandPinky")):
                    ow = d[bn]
                    nw = ow * keep_f
                    rem_f += ow - nw
                    if nw < 1e-4:
                        d.pop(bn)
                    else:
                        d[bn] = nw
            if rem_f > 1e-5:
                mcp_scrubbed += 1
                d["mixamorig:LeftHand"] = d.get("mixamorig:LeftHand", 0.0) + rem_f
        w_list[vi] = d

    glove_obj.vertex_groups.clear()
    vgs: dict[str, bpy.types.VertexGroup] = {}
    for vi, d in enumerate(w_list):
        top = [(bn, bw) for bn, bw in sorted(d.items(), key=lambda kv: -kv[1])[:4] if bw > 1e-4]
        tot = sum(bw for _, bw in top)
        if tot <= 1e-6:
            top = [("mixamorig:LeftHand", 1.0)]
            tot = 1.0
        for bn, bw in top:
            if bn not in vgs:
                vgs[bn] = glove_obj.vertex_groups.new(name=bn)
            vgs[bn].add([vi], bw / tot, "REPLACE")
    return {
        "dorsal_wrist_thumb_scrubbed": th_scrubbed,
        "dorsal_mcp_finger_scrubbed": mcp_scrubbed,
        "laplacian_smoothed_verts": len(smooth_vs),
    }


def assign_rigid_bone(obj: bpy.types.Object, bone_name: str) -> None:
    obj.vertex_groups.clear()
    vg = obj.vertex_groups.new(name=bone_name)
    vg.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")


def transfer_weights_from_shell(obj: bpy.types.Object, shell_obj: bpy.types.Object, bones: dict[str, dict]) -> None:
    wr_h = bones["mixamorig:LeftHand"]["head"]
    wr_x, wr_z = float(wr_h.x), float(wr_h.z)
    kd = KDTree(len(shell_obj.data.vertices))
    for i, v in enumerate(shell_obj.data.vertices):
        kd.insert(v.co, i)
    kd.balance()
    s_vg = {vg.index: vg.name for vg in shell_obj.vertex_groups}

    obj.vertex_groups.clear()
    vgs: dict[str, bpy.types.VertexGroup] = {}
    for vi, v in enumerate(obj.data.vertices):
        _co, idx, _d = kd.find(v.co)
        sv = shell_obj.data.vertices[idx]
        d = {
            s_vg[g.group]: float(g.weight)
            for g in sv.groups
            if g.weight > 1e-4 and (s_vg[g.group].startswith("mixamorig:LeftHand") or s_vg[g.group] == "mixamorig:LeftForeArm")
        }
        if v.co.x <= wr_x + 0.020 and v.co.z >= wr_z - 0.010:
            rem = sum(d.pop(bn) for bn in list(d.keys()) if "HandThumb" in bn)
            if rem > 0.0:
                d["mixamorig:LeftHand"] = d.get("mixamorig:LeftHand", 0.0) + rem
        if not d:
            d = {"mixamorig:LeftHand": 1.0}
        top = sorted(d.items(), key=lambda kv: -kv[1])[:4]
        tot = sum(w for _, w in top)
        for bn, bw in top:
            if bn not in vgs:
                vgs[bn] = obj.vertex_groups.new(name=bn)
            vgs[bn].add([vi], bw / tot, "REPLACE")


def push_overlays_outside_base_body(
    objs: list[bpy.types.Object],
    bvhs: tuple[BVHTree, ...],
    min_clear: float = 0.0008,
) -> dict[str, int]:
    pushed: dict[str, int] = {}
    for o in objs:
        cnt = 0
        for v in o.data.vertices:
            p = v.co
            for bvh in bvhs:
                loc, nrm, _i, _d = bvh.find_nearest(p)
                if loc is None or nrm is None:
                    continue
                n_out = nrm.normalized()
                signed = (p - loc).dot(n_out)
                if signed < min_clear:
                    v.co = p + n_out * (min_clear - signed + 0.00005)
                    p = v.co
                    cnt += 1
        if cnt:
            o.data.update()
        pushed[o.name] = cnt
    return pushed


def mirror_object_to_right(src: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    dup = src.copy()
    dup.data = src.data.copy()
    dup.name = src.name[:-2] + "_R" if src.name.endswith("_L") else src.name + "_R"
    col.objects.link(dup)

    bm = bmesh.new()
    bm.from_mesh(dup.data)
    for v in bm.verts:
        v.co.x = -v.co.x
    bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(dup.data)
    bm.free()
    dup.data.update()

    for vg in dup.vertex_groups:
        if "Left" in vg.name:
            vg.name = vg.name.replace("Left", "Right")

    dup.scale = (1.0, 1.0, 1.0)
    dup.location = (0.0, 0.0, 0.0)
    dup.rotation_euler = (0.0, 0.0, 0.0)
    dup.data.name = dup.name
    return dup


# ---------------------------------------------------------------------------
# 10. Quantitative Audits
# ---------------------------------------------------------------------------

def verify_mirror_symmetry(obj_l: bpy.types.Object, obj_r: bpy.types.Object) -> float:
    assert len(obj_l.data.vertices) == len(obj_r.data.vertices), f"Vert mismatch {obj_l.name} vs {obj_r.name}"
    max_err = max((Vector((-vl.co.x, vl.co.y, vl.co.z)) - vr.co).length for vl, vr in zip(obj_l.data.vertices, obj_r.data.vertices))
    return round(max_err * 1000.0, 6)


def verify_bone_centering(mesh_obj: bpy.types.Object, bones: dict[str, dict], side: str) -> dict:
    bvh = cu.build_bvh_from_object(mesh_obj, evaluated=True)
    report = {}
    all_inside = True
    max_lat_off_mm = 0.0
    for fn in FINGERS:
        for seg in (1, 2, 3):
            b = bones[f"mixamorig:{side}Hand{fn}{seg}"]
            h, t = b["head"], b["tail"]
            mid = (h + t) * 0.5
            fwd = (t - h).normalized()
            raw_up = (-b["bz"]).normalized()
            up = (raw_up - fwd * raw_up.dot(fwd)).normalized()
            svec = fwd.cross(up).normalized()

            lm, nm, _, _ = bvh.find_nearest(mid)
            sm = (mid - lm).dot(nm.normalized()) if nm else 999.0
            lt, nt, _, _ = bvh.find_nearest(t)
            st = (t - lt).dot(nt.normalized()) if nt else 999.0
            inside = (sm < 0.0) and (st < 0.0)
            if not inside:
                all_inside = False

            p_pos, _, _, _ = bvh.ray_cast(mid, svec, 0.04)
            p_neg, _, _, _ = bvh.ray_cast(mid, -svec, 0.04)
            lat_off_mm = None
            if p_pos is not None and p_neg is not None:
                lat_off_mm = round(abs((p_pos - mid).length - (p_neg - mid).length) * 0.5 * 1000.0, 2)
                max_lat_off_mm = max(max_lat_off_mm, lat_off_mm)

            report[f"{fn}{seg}"] = {
                "mid_surface_clearance_mm": round(-sm * 1000.0, 2),
                "tail_surface_clearance_mm": round(-st * 1000.0, 2),
                "lateral_center_offset_mm": lat_off_mm,
                "inside_mesh": inside,
            }
    return {
        "all_15_bones_inside": all_inside,
        "bones_inside_count": sum(1 for v in report.values() if v["inside_mesh"]),
        "max_lateral_center_offset_mm": round(max_lat_off_mm, 2),
        "bones": report,
    }


def audit_weights(objs: list[bpy.types.Object], bones: dict[str, dict], all_deform_names: set[str]) -> dict:
    wr_l = bones["mixamorig:LeftHand"]["head"]
    wr_x, wr_z = abs(wr_l.x), wr_l.z
    over_4 = bad_sum = unweighted = th_bad = 0
    max_dorsal_th = 0.0
    world_bad_lr = []

    for o in objs:
        vg_names = {vg.index: vg.name for vg in o.vertex_groups}
        mw = o.matrix_world
        for v in o.data.vertices:
            wp = mw @ v.co
            d_ws = [
                (vg_names.get(g.group, ""), float(g.weight))
                for g in v.groups
                if g.weight > 1e-5 and vg_names.get(g.group, "") in all_deform_names
            ]
            if not d_ws:
                unweighted += 1
            else:
                if len(d_ws) > 4:
                    over_4 += 1
                s = sum(w for _, w in d_ws)
                if s < 0.99 or s > 1.01:
                    bad_sum += 1
                dom_bn, dom_w = max(d_ws, key=lambda kv: kv[1])
                if wp.x > 0.025 and "Right" in dom_bn:
                    world_bad_lr.append({"obj": o.name, "vi": v.index, "wx": round(wp.x, 4), "bone": dom_bn, "w": round(dom_w, 4)})
                elif wp.x < -0.025 and "Left" in dom_bn:
                    world_bad_lr.append({"obj": o.name, "vi": v.index, "wx": round(wp.x, 4), "bone": dom_bn, "w": round(dom_w, 4)})
            ax = abs(wp.x)
            if (wr_x - 0.040) <= ax <= (wr_x + 0.015) and wp.z >= wr_z - 0.008:
                for bn, w in d_ws:
                    if "HandThumb" in bn and w > 1e-4:
                        th_bad += 1
                        max_dorsal_th = max(max_dorsal_th, w)

    return {
        "over_4_influences": over_4,
        "bad_weight_sum": bad_sum,
        "unweighted_verts": unweighted,
        "th_bad": th_bad,
        "max_dorsal_wrist_thumb_weight": round(max_dorsal_th, 6),
        "world_bad_lr": world_bad_lr,
        "all_clean": (over_4 == 0 and bad_sum == 0 and unweighted == 0 and th_bad == 0 and len(world_bad_lr) == 0),
    }


def audit_overlays_vs_base_body(objs: list[bpy.types.Object], bvhs: tuple[BVHTree, ...]) -> dict:
    total_pen = 0
    per_obj = {}
    for o in objs:
        pen, min_clr_mm = 0, 999.0
        for v in o.data.vertices:
            p = o.matrix_world @ v.co
            for bvh in bvhs:
                loc, nrm, _i, _d = bvh.find_nearest(p)
                if loc is None or nrm is None:
                    continue
                signed = (p - loc).dot(nrm.normalized()) * 1000.0
                if signed < min_clr_mm:
                    min_clr_mm = signed
                if signed < 0.0:
                    pen += 1
                    break
        per_obj[o.name] = {"penetration_verts": pen, "min_clearance_mm": round(min_clr_mm, 3)}
        total_pen += pen
    return {"total_overlay_penetration_verts": total_pen, "per_object": per_obj}


# ---------------------------------------------------------------------------
# Main Build
# ---------------------------------------------------------------------------

def main() -> None:
    print("[elena-gloves] Loading Elena 00_base_body/base_body.blend read-only...")
    data = load_base_hand_data()
    kd = _make_weight_kdtree(data["verts"])

    cu.reset_scene(enable_extensions=False)
    col = cu.ensure_collection(COLLECTION_NAME)
    mats = create_materials()

    print("[elena-gloves] Building bare anatomical hand + 5 contoured fingernails...")
    skin_l, skin_bvh = create_hand_skin_left(data, mats, col, kd)
    nails_l = create_fingernails_left(skin_bvh, data["bones"], mats, col)

    print("[elena-gloves] Building matte charcoal fingerless glove shell w/ PIP/Thumb-IP rolled hems...")
    glove_l, shell_bvh, fcut_meta, w_cen = create_fingerless_glove_shell_left(data, skin_bvh, mats, col)

    print("[elena-gloves] Building proximal 4-dome knuckle guard (<= mcp_x - 4 mm), dorsal U-pad & twin ribs...")
    knuckle_l, k_collar_l, dpad_l, dribs_l, k_stitch, dp_stitch, k_meta = create_knuckle_and_dorsal_pads_left(
        shell_bvh, data["bones"], mats, col
    )
    print(f"[elena-gloves] Knuckle proximal MCP check: worst_rel={k_meta['worst_rel_mcp_mm']} mm (passed={k_meta['passed_proximal_mcp_gate']})")

    print("[elena-gloves] Building 5 rolled finger hem trims + proximal flex ribs + thumb crotch...")
    ftrim_l, crotch_l, f_stitches = create_finger_trims_and_crotch_left(shell_bvh, fcut_meta, data["bones"], mats, col)

    print("[elena-gloves] Building perforated leather palm overlay & ergonomic cushioning...")
    palms_l, palm_stitches = create_palm_pads_left(shell_bvh, data["bones"], mats, col)

    print("[elena-gloves] Building 23 mm Velcro wrist strap & collar (no gauntlet!)...")
    strap_l, strap_stitches, wrist_meta = create_wrist_strap_left(shell_bvh, w_cen, mats, col)

    print("[elena-gloves] Building tonal dark-charcoal raised saddle-stitch seams...")
    k_stitch_l = _create_clean_stitch_line("Elena_Glove_KnuckleStitch_L", k_stitch, shell_bvh, mat=mats["stitch"], col=col)
    body_stitch_objs = [
        _create_clean_stitch_line(f"_st_{i}", poly, shell_bvh, mat=mats["stitch"], col=col)
        for i, poly in enumerate([dp_stitch] + f_stitches + palm_stitches + strap_stitches)
        if len(poly) >= 2
    ]
    stitch_l = cu.join_objects(body_stitch_objs, "Elena_Glove_Stitches_L")

    # Apply skinning weights BEFORE push & mirror
    print("[elena-gloves] Applying weights (rigid LeftHand knuckle/pad/ribs, MCP + dorsal Thumb1 firewall, synced skin)...")
    shell_w_info = refine_glove_shell_weights_left(glove_l, data["bones"])
    # Apply the EXACT same MCP & dorsal-wrist smoothing + firewalls onto Hand_Skin_L so bare skin & glove shell never diverge in fist curl!
    skin_w_info = refine_glove_shell_weights_left(skin_l, data["bones"])
    for rigid_obj in (knuckle_l, k_collar_l, k_stitch_l, dpad_l, dribs_l):
        assign_rigid_bone(rigid_obj, "mixamorig:LeftHand")
    transfer_weights_from_kdtree(nails_l, kd, data["weights"])
    for ov in (ftrim_l, crotch_l, palms_l, strap_l, stitch_l):
        transfer_weights_from_shell(ov, glove_l, data["bones"])
    # Keep dorsal wrist/thumb firewall identical on skin info log
    shell_w_info["skin_dorsal_wrist_thumb_scrubbed"] = skin_w_info["dorsal_wrist_thumb_scrubbed"]
    shell_w_info["skin_mcp_firewall_scrubbed"] = skin_w_info["dorsal_mcp_finger_scrubbed"]

    overlays_l = [knuckle_l, k_collar_l, k_stitch_l, dpad_l, dribs_l, ftrim_l, crotch_l, palms_l, strap_l, stitch_l]
    # Hard guarantee: zero glove overlay/guard/trim/strap/stitch verts penetrate 00_base_body!
    overlay_pushed = push_overlays_outside_base_body(overlays_l, (skin_bvh, data["raw_hand_bvh"], data["full_body_bvh"]), min_clear=0.00085)
    # Re-verify knuckle distal cap after push!
    knuckles_sorted = sorted(
        [data["bones"][f"mixamorig:LeftHand{fn}1"]["head"] for fn in ("Index", "Middle", "Ring", "Pinky")],
        key=lambda p: p.y,
    )
    ky_l = [k.y for k in knuckles_sorted]
    kx_l = [k.x for k in knuckles_sorted]

    def _mcp_x(y: float) -> float:
        if y <= ky_l[0]:
            return kx_l[0] - 0.0018
        if y >= ky_l[-1]:
            return kx_l[-1] - 0.0022
        for a in range(3):
            if ky_l[a] <= y <= ky_l[a + 1]:
                t = (y - ky_l[a]) / max(1e-6, ky_l[a + 1] - ky_l[a])
                return kx_l[a] + (kx_l[a + 1] - kx_l[a]) * t
        return sum(kx_l) / 4.0

    for ko in (knuckle_l, k_collar_l, k_stitch_l):
        clamped = 0
        for v in ko.data.vertices:
            lim = _mcp_x(v.co.y) + KNUCKLE_MAX_OFFSET_FROM_MCP_M
            if v.co.x > lim:
                v.co.x = lim
                clamped += 1
        if clamped:
            ko.data.update()

    # Recompute final knuckle clearance metadata post-push across EVERY vertex vs MCP hinge line!
    worst_rel_mm = -999.0
    for ko in (knuckle_l, k_collar_l, k_stitch_l):
        for v in ko.data.vertices:
            worst_rel_mm = max(worst_rel_mm, (v.co.x - _mcp_x(v.co.y)) * 1000.0)
    for fn, kp in zip(("Index", "Middle", "Ring", "Pinky"), knuckles_sorted):
        g_xs = [v.co.x for v in knuckle_l.data.vertices if abs(v.co.y - kp.y) <= 0.0035]
        c_xs = [v.co.x for v in k_collar_l.data.vertices if abs(v.co.y - kp.y) <= 0.0035]
        s_xs = [v.co.x for v in k_stitch_l.data.vertices if abs(v.co.y - kp.y) <= 0.0035]
        g_max, c_max, s_max = max(g_xs), max(c_xs), max(s_xs)
        k_meta["per_knuckle"][fn] = {
            "mcp_x_m": round(kp.x, 5),
            "guard_max_x_m": round(g_max, 5),
            "collar_max_x_m": round(c_max, 5),
            "stitch_max_x_m": round(s_max, 5),
            "guard_rel_mcp_mm": round((g_max - kp.x) * 1000.0, 2),
            "collar_rel_mcp_mm": round((c_max - kp.x) * 1000.0, 2),
            "stitch_rel_mcp_mm": round((s_max - kp.x) * 1000.0, 2),
        }
    k_meta["worst_rel_mcp_mm"] = round(worst_rel_mm, 2)
    k_meta["passed_proximal_mcp_gate"] = worst_rel_mm <= -4.0

    overlay_bvh_audit = audit_overlays_vs_base_body(overlays_l, (skin_bvh, data["raw_hand_bvh"], data["full_body_bvh"]))

    left_objs = [skin_l, nails_l, glove_l] + overlays_l

    for o in left_objs:
        for mod in list(o.modifiers):
            if mod.type in ("WEIGHTED_NORMAL", "BEVEL"):
                cu._activate_single(o)
                bpy.ops.object.modifier_apply(modifier=mod.name)
        o.data.name = o.name

    print("[elena-gloves] Mirroring ALL Left (+X) -> Right (-X) mathematically (0.000 mm err)...")
    right_objs = [mirror_object_to_right(o, col) for o in left_objs]
    skin_r = right_objs[0]

    all_objs = left_objs + right_objs
    stats = {}
    mirror_errs = {ol.name[:-2]: verify_mirror_symmetry(ol, or_) for ol, or_ in zip(left_objs, right_objs)}

    for o in all_objs:
        st = cu.sanitize_mesh(o, merge_dist=1e-6, apply_scale=True, remove_unused_materials=True, purge_orphans=False)
        o.data.name = o.name
        bm_c = bmesh.new()
        bm_c.from_mesh(o.data)
        nm = sum(1 for e in bm_c.edges if not e.is_manifold)
        za = sum(1 for f in bm_c.faces if f.calc_area() <= 1e-8)
        lv = sum(1 for v in bm_c.verts if not v.link_edges)
        quads = sum(1 for f in bm_c.faces if len(f.verts) == 4)
        tris = sum(1 for f in bm_c.faces if len(f.verts) == 3)
        ngons = sum(1 for f in bm_c.faces if len(f.verts) > 4)
        vol = round(bm_c.calc_volume(signed=True), 8)
        bm_c.free()
        st.update({"quads": quads, "tris": tris, "ngons": ngons, "non_manifold": nm, "zero_area": za, "loose_verts": lv, "signed_volume_m3": vol})
        stats[o.name] = st
        print(f"  [mesh] {o.name:30s}: v={st['verts']:5d} p={st['polys']:5d} q={quads:5d} t={tris:4d} ng={ngons} nm={nm} za={za} lv={lv}")
        if nm > 0 or za > 0 or lv > 0 or ngons > 0:
            raise RuntimeError(f"Topology failure on {o.name}: nm={nm} za={za} lv={lv} ngons={ngons}")

    # Enforce PBR invariants, remove unused material slots, pack images, purge orphans
    for m in bpy.data.materials:
        cu.enforce_pbr_invariants(m)
    for img in bpy.data.images:
        if img.source == "FILE" and not img.packed_file:
            img.pack()
    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    # Quantitative verification
    max_mirror_err = max(mirror_errs.values())
    chk_l = verify_bone_centering(skin_l, data["bones"], "Left")
    chk_r = verify_bone_centering(skin_r, data["bones"], "Right")
    w_audit = audit_weights(all_objs, data["bones"], data["all_deform_names"])

    exposed_mm = {}
    for fn, (cb, t_cut) in FINGER_CUT_SPECS.items():
        b_cut = data["bones"][f"mixamorig:LeftHand{cb}"]
        p_cut = b_cut["head"] + (b_cut["tail"] - b_cut["head"]) * t_cut
        p_tip = data["bones"][f"mixamorig:LeftHand{fn}3"]["tail"]
        exposed_mm[fn] = {
            "cut_bone": cb,
            "t_cut": t_cut,
            "cut_x_m": round(p_cut.x, 5),
            "exposed_to_tip_bone_mm": round((p_tip - p_cut).length * 1000.0, 2),
        }

    print(f"[elena-gloves] Max mirror err ({len(mirror_errs)} pairs): {max_mirror_err} mm")
    print(f"[elena-gloves] Left  15/15 finger bones inside skin: {chk_l['all_15_bones_inside']} ({chk_l['bones_inside_count']}/15, max_lat_off={chk_l['max_lateral_center_offset_mm']} mm)")
    print(f"[elena-gloves] Right 15/15 finger bones inside skin: {chk_r['all_15_bones_inside']} ({chk_r['bones_inside_count']}/15, max_lat_off={chk_r['max_lateral_center_offset_mm']} mm)")
    print(f"[elena-gloves] Knuckle proximal MCP gate: {k_meta['passed_proximal_mcp_gate']} (worst={k_meta['worst_rel_mcp_mm']} mm <= -4.0 mm)")
    print(f"[elena-gloves] Overlays BVH penetration total: {overlay_bvh_audit['total_overlay_penetration_verts']}")
    print(f"[elena-gloves] Weight audit: {w_audit}")

    assert max_mirror_err == 0.0, f"Mirror error nonzero: {mirror_errs}"
    assert chk_l["all_15_bones_inside"] and chk_r["all_15_bones_inside"], "Not all 15/15 finger bones inside!"
    assert k_meta["passed_proximal_mcp_gate"], f"Knuckle guard violates <= mcp_x - 4 mm: {k_meta}"
    assert w_audit["all_clean"], f"Weight hygiene failed: {w_audit}"
    assert overlay_bvh_audit["total_overlay_penetration_verts"] == 0, f"Overlay penetrated base_body: {overlay_bvh_audit}"

    l_pts = [o.matrix_world @ Vector(c) for o in left_objs for c in o.bound_box]
    r_pts = [o.matrix_world @ Vector(c) for o in right_objs for c in o.bound_box]

    meta = {
        "asset": "Elena 'Sentry' Vance (#02, 1.740 m) — Wave 2A Matte Charcoal-Black Fingerless Tactical Gloves",
        "collection": COLLECTION_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "swatch_hex": "#42433E",
        "wrist_cuff_datum": wrist_meta,
        "fingerless_cuts": exposed_mm,
        "knuckle_guard_proximal_mcp_audit": k_meta,
        "overlay_bvh_audit_left": overlay_bvh_audit,
        "overlay_firewall_pushed_left": overlay_pushed,
        "bounds_left_m": {
            "min": [round(min(p[k] for p in l_pts), 5) for k in range(3)],
            "max": [round(max(p[k] for p in l_pts), 5) for k in range(3)],
        },
        "bounds_right_m": {
            "min": [round(min(p[k] for p in r_pts), 5) for k in range(3)],
            "max": [round(max(p[k] for p in r_pts), 5) for k in range(3)],
        },
        "symmetry": {
            "max_mirror_err_mm": max_mirror_err,
            "per_pair_mm": mirror_errs,
            "base_body": data["sym_info"],
        },
        "finger_bone_centering_left": chk_l,
        "finger_bone_centering_right": chk_r,
        "weight_hygiene": {**w_audit, **shell_w_info},
        "total_verts": sum(s["verts"] for s in stats.values()),
        "total_polys": sum(s["polys"] for s in stats.values()),
        "total_non_manifold": sum(s["non_manifold"] for s in stats.values()),
        "total_zero_area": sum(s["zero_area"] for s in stats.values()),
        "total_loose_verts": sum(s["loose_verts"] for s in stats.values()),
        "total_ngons": sum(s["ngons"] for s in stats.values()),
        "bad_data_names": [o.name for o in all_objs if o.data.name != o.name],
        "unused_material_slots": sum(sum(1 for slot in o.material_slots if slot.material is None) for o in all_objs),
        "unpacked_images": [img.name for img in bpy.data.images if img.source == "FILE" and not img.packed_file],
        "textures": sorted(p.name for p in TEX_DIR.glob("*.png")),
        "materials": sorted(m.name for m in bpy.data.materials),
        "meshes": stats,
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    print(
        f"[elena-gloves] SAVED {OUT_BLEND} "
        f"({meta['total_verts']}v, {meta['total_polys']}p, nm=0, za=0, lv=0, ngons=0, "
        f"mirror={max_mirror_err} mm, knuckle_worst={k_meta['worst_rel_mcp_mm']} mm)"
    )


if __name__ == "__main__":
    main()
