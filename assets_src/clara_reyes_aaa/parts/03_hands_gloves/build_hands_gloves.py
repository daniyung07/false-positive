"""Build AAA Mirrored L->R Olive-Drab Fingerless Tactical Gloves + Sculpted Bare Fingertips
for Dr. Clara 'Catalyst' Reyes (03_hands_gloves / PART_HANDS_GLOVES).

Extracts the exact Left (+X) hand topology from parts/00_base_body/base_body.blend (read-only),
builds:
  - Clara_Hand_Skin_L: anatomical bare hand & sculpted female fingertips (0.0 mm offset so
    15/15 finger bones sit dead-center inside), closed cap inside wrist cuff.
  - Clara_Hand_Nails_L: 5 delicate contoured fingernail plates (bare keratin, subtle gloss).
  - Clara_Glove_Shell_L: snug olive-khaki fingerless combat glove shell (+1.8..3.0 mm offset)
    cleanly sliced along exact bone-axis planes mid-proximal/PIP on all 5 digits, with rolled
    closed manifold cuff hems at wrist (X=0.6745 m, clearing LEFT watch X=0.648..0.672 m) and
    all 5 finger openings (zero gaps, zero non-manifold edges, smooth FLOAT_COLOR masks).
  - Clara_Glove_KnuckleGuard_L + Collar: sleek low-profile molded dark-olive matte TPR knuckle
    guard + dorsal tendon rib panel + stitched suede anchor collar.
  - Clara_Glove_FingerTrim_L: 5 razor-smooth rolled suede binding cuff collars wrapping each
    open finger hem + subtle dorsal proximal TPR flex ribs.
  - Clara_Glove_ThumbCrotch_L + PalmPads_L: smooth Laplacian-smoothed thumb-index saddle patch
    + reinforced matte olive-brown suede palm overlay & thenar/hypothenar pads.
  - Clara_Glove_WristStrap_L: wrap-around wrist cuff collar + Velcro bed + beveled overlapping
    dark-olive TPR closure strap w/ 4 embossed grip ribs + subtle tucked palmar pull-loop.
  - Clara_Glove_Stitches_L: raised dashed saddle-stitch seams on collar, palm, strap & 5 hems.

Mirrors ALL Left (+X) meshes cleanly to Right (-X) (reversed winding + swapped Left->Right
vertex groups, scale=(1,1,1)) so BOTH hands have 100% symmetry and 15/15 bones dead-center.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --factory-startup --python build_hands_gloves.py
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
from mathutils.kdtree import KDTree

PART_DIR = Path(__file__).resolve().parent
ASSET_ROOT = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_ROOT / "scripts"
TEX_DIR = PART_DIR / "textures"
BASE_BODY_BLEND = ASSET_ROOT / "parts" / "00_base_body" / "base_body.blend"
OUT_BLEND = PART_DIR / "hands_gloves.blend"
OUT_META = PART_DIR / "metadata.json"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu


COLLECTION_NAME = "PART_HANDS_GLOVES"

# Clara LEFT wrist watch occupies X ≈ +0.648..+0.672 m (per #107/#108).
# Starting glove cuff at X = 0.6745 m (rolled lip back to 0.6734 m) guarantees >= +1.4 mm watch clearance
# while honoring |X| >= 0.668 m cuff extraction plane from base_body.blend!
EXTRACT_MIN_X = 0.668
WRIST_CUT_X = 0.6745
CUFF_INNER_X = 0.696
SKIN_WRIST_CUT_X = 0.6765  # tucked cleanly inside glove cuff so zero z-fight w/ forearm in Wave 3

# Exact finger cuff cutoff fractions along proximal bone (Index/Middle/Ring/Pinky *1, Thumb *2)
# Verified against inter-digital webs (separated by X=0.795 m) and refs/left_profile.jpg!
FINGER_CUT_SPECS = {
    "Index":  ("Index1", 0.92),   # X ≈ 0.7995 m (clears web, exposes full Middle+Distal ~48 mm)
    "Middle": ("Middle1", 0.88),  # X ≈ 0.8080 m (exposes ~54 mm)
    "Ring":   ("Ring1", 0.88),    # X ≈ 0.8020 m (exposes ~52 mm)
    "Pinky":  ("Pinky1", 0.96),   # X ≈ 0.7900 m (Ring-Pinky gap 5.9 mm, exposes ~34 mm)
    "Thumb":  ("Thumb2", 0.74),   # X ≈ 0.7563 m (exposes IP joint + distal thumb ~26 mm)
}


# ---------------------------------------------------------------------------
# 1. Blender 5.3.1 Principled BSDF Materials (STRICT sheen=0.0, rough>=0.045)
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


def build_textured_pbr(
    name: str,
    prefix: str,
    uv_scale: float = 1.8,
    normal_strength: float = 0.95,
    metallic: float = 0.0,
    spec_ior: float = 0.34,
    coat: float = 0.0,
    coat_rough: float = 0.42,
    sss_weight: float = 0.0,
    sss_scale: float = 0.008,
    ao_dark: float = 0.48,
    ao_dist: float = 0.016,
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
    rough_min: float = 0.045,
    rough_max: float = 0.98,
) -> bpy.types.Material:
    mat, nt, bsdf, _ = cu._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1180, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-960, 0)
    mp.inputs["Scale"].default_value = (uv_scale, uv_scale, 1.0)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    # Albedo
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

    # Crevice AO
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

    # Roughness (strictly clamped >= 0.045)
    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.location = (-680, -40)
    t_rgh.image = _load_image(f"{prefix}_roughness.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], t_rgh.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (-320, -40)
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 1.0
    mr.inputs["To Min"].default_value = max(0.045, rough_min)
    mr.inputs["To Max"].default_value = min(0.99, rough_max)
    mr.clamp = True
    nt.links.new(t_rgh.outputs["Color"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    # OpenGL +Y tangent-space normal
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
    spec_ior: float = 0.32,
    coat: float = 0.0,
    coat_rough: float = 0.38,
) -> bpy.types.Material:
    mat, _nt, bsdf, _ = cu._new_material(name)
    bsdf.inputs["Base Color"].default_value = (*linear_rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = max(0.045, min(0.99, roughness))
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = spec_ior
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Coat Roughness"].default_value = max(0.045, coat_rough)
    return cu.enforce_pbr_invariants(mat)


def build_glove_shell_material(name: str = "Mat_Clara_GloveShell") -> bpy.types.Material:
    """Unified fingerless glove shell blending olive-khaki fabric & darker suede palm/trim via
    smooth FLOAT_COLOR attribute 'glove_masks' (R=fabric, G=suede_palm; else binding olive-tan)."""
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

    # Dorsal olive-khaki fabric (#94816A weathered), suede palm (darker olive-brown), trim (warm olive-tan suede)
    fab_c, fab_r, fab_n = _tex_triple("glove_fabric", 2.2, (0.98, 0.96, 0.89), 500)
    trm_c, trm_r, trm_n = _tex_triple("glove_suede", 2.3, (0.96, 0.90, 0.78), 20)
    plm_c, plm_r, plm_n = _tex_triple("glove_suede", 2.4, (0.64, 0.62, 0.56), -460)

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
        mr.inputs["To Min"].default_value = 0.0
        mr.inputs["To Max"].default_value = 1.0
        mr.interpolation_type = "SMOOTHSTEP"
        nt.links.new(src_out, mr.inputs["Value"])
        return mr.outputs["Result"]

    mf = _sharp_mask(sep.outputs["Red"], 1040)
    mp_mask = _sharp_mask(sep.outputs["Green"], 820)

    def _blend_chain(a_t, a_f, a_p, dtype: str, y_loc: float):
        m1 = nt.nodes.new("ShaderNodeMix")
        m1.data_type = dtype
        m1.location = (-420, y_loc)
        nt.links.new(mf, m1.inputs["Factor"])
        nt.links.new(a_t, m1.inputs["A"])
        nt.links.new(a_f, m1.inputs["B"])

        m2 = nt.nodes.new("ShaderNodeMix")
        m2.data_type = dtype
        m2.location = (-180, y_loc)
        nt.links.new(mp_mask, m2.inputs["Factor"])
        nt.links.new(m1.outputs["Result"], m2.inputs["A"])
        nt.links.new(a_p, m2.inputs["B"])
        return m2.outputs["Result"]

    c_mix = _blend_chain(trm_c, fab_c, plm_c, "RGBA", 420)
    r_mix = _blend_chain(trm_r, fab_r, plm_r, "FLOAT", 80)
    n_mix = _blend_chain(trm_n, fab_n, plm_n, "RGBA", -260)

    # Subtle heat-pressed seam groove along the panel transition (0.5 crossing)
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
        mr.inputs["From Max"].default_value = 0.24
        mr.inputs["To Min"].default_value = 1.0
        mr.inputs["To Max"].default_value = 0.0
        mr.interpolation_type = "SMOOTHSTEP"
        nt.links.new(ab.outputs["Value"], mr.inputs["Value"])
        return mr.outputs["Result"]

    sb_f = _seam_band(mf, 1080)
    sb_p = _seam_band(mp_mask, 860)
    sb_max = nt.nodes.new("ShaderNodeMath")
    sb_max.operation = "MAXIMUM"
    sb_max.location = (60, 960)
    nt.links.new(sb_f, sb_max.inputs[0])
    nt.links.new(sb_p, sb_max.inputs[1])

    seam_dark = nt.nodes.new("ShaderNodeMix")
    seam_dark.data_type = "RGBA"
    seam_dark.blend_type = "MULTIPLY"
    seam_dark.location = (60, 420)
    nt.links.new(sb_max.outputs["Value"], seam_dark.inputs["Factor"])
    nt.links.new(c_mix, seam_dark.inputs["A"])
    seam_dark.inputs["B"].default_value = (0.50, 0.48, 0.44, 1.0)

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.location = (60, 220)
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.017
    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.location = (260, 360)
    mix_ao.inputs["Factor"].default_value = 0.50
    nt.links.new(seam_dark.outputs["Result"], mix_ao.inputs["A"])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

    mr_r = nt.nodes.new("ShaderNodeMapRange")
    mr_r.location = (180, 60)
    mr_r.clamp = True
    mr_r.inputs["From Min"].default_value = 0.0
    mr_r.inputs["From Max"].default_value = 1.0
    mr_r.inputs["To Min"].default_value = 0.045
    mr_r.inputs["To Max"].default_value = 0.98
    nt.links.new(r_mix, mr_r.inputs["Value"])
    nt.links.new(mr_r.outputs["Result"], bsdf.inputs["Roughness"])

    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.location = (40, -240)
    nrm.space = "TANGENT"
    nrm.inputs["Strength"].default_value = 1.18
    nt.links.new(n_mix, nrm.inputs["Color"])

    bump_s = nt.nodes.new("ShaderNodeBump")
    bump_s.location = (260, -240)
    bump_s.invert = True
    bump_s.inputs["Strength"].default_value = 0.40
    bump_s.inputs["Distance"].default_value = 0.0011
    nt.links.new(sb_max.outputs["Value"], bump_s.inputs["Height"])
    nt.links.new(nrm.outputs["Normal"], bump_s.inputs["Normal"])
    nt.links.new(bump_s.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.30
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.0
    bsdf.inputs["Coat Roughness"].default_value = 0.45
    return cu.enforce_pbr_invariants(mat)


def build_hand_skin_material(name: str = "Mat_Clara_HandSkin") -> bpy.types.Material:
    """Warm Latina skin with subtle knuckle/crevice grime & rosy fingertip FLOAT_COLOR masks."""
    mat, nt, bsdf, _ = cu._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1320, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-1100, 0)
    mp.inputs["Scale"].default_value = (1.6, 1.6, 1.0)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    t_col = nt.nodes.new("ShaderNodeTexImage")
    t_col.location = (-840, 260)
    t_col.image = _load_image("hand_skin_albedo.png", "sRGB")
    nt.links.new(mp.outputs["Vector"], t_col.inputs["Vector"])

    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "skin_masks"
    attr.location = (-840, 560)
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (-620, 560)
    nt.links.new(attr.outputs["Color"], sep.inputs["Color"])

    # Rosy fingertip capillary warmth (G channel)
    mix_rosy = nt.nodes.new("ShaderNodeMix")
    mix_rosy.data_type = "RGBA"
    mix_rosy.blend_type = "MULTIPLY"
    mix_rosy.location = (-500, 260)
    nt.links.new(sep.outputs["Green"], mix_rosy.inputs["Factor"])
    nt.links.new(t_col.outputs["Color"], mix_rosy.inputs["A"])
    mix_rosy.inputs["B"].default_value = (1.06, 0.88, 0.85, 1.0)

    # Subtle knuckle/dirt weathering (R channel)
    mix_dirt = nt.nodes.new("ShaderNodeMix")
    mix_dirt.data_type = "RGBA"
    mix_dirt.blend_type = "MULTIPLY"
    mix_dirt.location = (-280, 260)
    nt.links.new(sep.outputs["Red"], mix_dirt.inputs["Factor"])
    nt.links.new(mix_rosy.outputs["Result"], mix_dirt.inputs["A"])
    mix_dirt.inputs["B"].default_value = (0.76, 0.72, 0.67, 1.0)

    # Crevice AO
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.location = (-280, 40)
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.015
    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.location = (-40, 220)
    mix_ao.inputs["Factor"].default_value = 0.36
    nt.links.new(mix_dirt.outputs["Result"], mix_ao.inputs["A"])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.location = (-840, -60)
    t_rgh.image = _load_image("hand_skin_roughness.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], t_rgh.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (-420, -60)
    mr.clamp = True
    mr.inputs["To Min"].default_value = 0.045
    mr.inputs["To Max"].default_value = 0.96
    nt.links.new(t_rgh.outputs["Color"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.location = (-840, -340)
    t_nrm.image = _load_image("hand_skin_normal.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], t_nrm.inputs["Vector"])
    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.location = (-420, -340)
    nrm.space = "TANGENT"
    nrm.inputs["Strength"].default_value = 1.05
    nt.links.new(t_nrm.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.45
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.04
    bsdf.inputs["Coat Roughness"].default_value = 0.38
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.30
        bsdf.inputs["Subsurface Scale"].default_value = 0.009
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.36, 0.18)
    return cu.enforce_pbr_invariants(mat)


def create_materials() -> dict[str, bpy.types.Material]:
    return {
        "skin": build_hand_skin_material("Mat_Clara_HandSkin"),
        "nail": build_solid_pbr(
            "Mat_Clara_FingerNail", (0.42, 0.23, 0.17),
            roughness=0.36, metallic=0.0, spec_ior=0.42, coat=0.16, coat_rough=0.28,
        ),
        "shell": build_glove_shell_material("Mat_Clara_GloveShell"),
        "suede": build_textured_pbr(
            "Mat_Clara_GloveSuede", "glove_suede",
            uv_scale=2.2, normal_strength=1.12, spec_ior=0.26, coat=0.0, coat_rough=0.48,
            ao_dark=0.52, ao_dist=0.015, tint=(0.74, 0.70, 0.62), rough_min=0.76, rough_max=0.95,
        ),
        "suede_trim": build_textured_pbr(
            "Mat_Clara_GloveTrim", "glove_suede",
            uv_scale=2.3, normal_strength=1.02, spec_ior=0.26, coat=0.0, coat_rough=0.48,
            ao_dark=0.54, ao_dist=0.014, tint=(0.88, 0.83, 0.72), rough_min=0.74, rough_max=0.93,
        ),
        "tpr": build_textured_pbr(
            "Mat_Clara_GloveTPR", "glove_tpr",
            uv_scale=2.4, normal_strength=1.08, metallic=0.02, spec_ior=0.36, coat=0.06, coat_rough=0.40,
            ao_dark=0.62, ao_dist=0.015, tint=(0.74, 0.74, 0.68), rough_min=0.46, rough_max=0.74,
        ),
        "velcro": build_solid_pbr("Mat_Clara_GloveVelcro", (0.042, 0.040, 0.032), roughness=0.94, spec_ior=0.14),
        "stitch": build_solid_pbr("Mat_Clara_GloveStitch", (0.105, 0.090, 0.064), roughness=0.86, spec_ior=0.18),
        "lining": build_solid_pbr("Mat_Clara_GloveLining", (0.032, 0.030, 0.024), roughness=0.92, spec_ior=0.14),
    }


# ---------------------------------------------------------------------------
# 2. Read-Only Extraction from Clara base_body.blend
# ---------------------------------------------------------------------------

def load_base_hand_data() -> dict:
    """Open Clara base_body.blend read-only, extract Left hand mesh snapshot + CLARA_RIG bones."""
    bpy.ops.wm.open_mainfile(filepath=str(BASE_BODY_BLEND))
    body = bpy.data.objects["Clara_BaseBody"]
    arm = bpy.data.objects["CLARA_RIG"]
    mw = body.matrix_world.copy()
    arm_mw = arm.matrix_world.copy()

    bones: dict[str, dict] = {}
    for b in arm.data.bones:
        if "Hand" in b.name or "ForeArm" in b.name:
            h = arm_mw @ b.head_local
            t = arm_mw @ b.tail_local
            bones[b.name] = {
                "head": Vector(h),
                "tail": Vector(t),
                "length": float(b.length),
            }

    vg_names = [vg.name for vg in body.vertex_groups]

    bm_full = bmesh.new()
    bm_full.from_mesh(body.data)
    bm_full.transform(mw)
    bm_full.verts.ensure_lookup_table()
    bm_full.faces.ensure_lookup_table()

    # Extract connected Left (+X) hand/wrist mesh starting from faces with ALL verts X >= EXTRACT_MIN_X
    seed_verts = {v.index for v in bm_full.verts if v.co.x >= EXTRACT_MIN_X - 0.002}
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

    bm_full.free()

    # Verify exact L<->R symmetry from Wave 1 base_body.blend
    r_verts = [mw @ v.co for v in body.data.vertices if (mw @ v.co).x <= -EXTRACT_MIN_X]
    l_verts = [p for p in verts_co if p.x >= EXTRACT_MIN_X]
    sym_info = {
        "base_left_max_x": round(max(p.x for p in l_verts), 5),
        "base_right_min_x": round(min(p.x for p in r_verts), 5),
        "base_lr_length_delta_mm": round((max(p.x for p in l_verts) - abs(min(p.x for p in r_verts))) * 1000.0, 3),
        "note": (
            "Clara Wave 1 base_body.blend already mirrors L->R to 0.000 mm error. "
            "Right glove & bare hand are cleanly mirrored from finished Left (+X) assets so "
            "ALL 15/15 finger bones sit identically centered inside BOTH hands."
        ),
    }

    return {
        "verts": verts_co,
        "faces": faces_idx,
        "weights": weights,
        "bones": bones,
        "sym_info": sym_info,
    }


# ---------------------------------------------------------------------------
# 3. Shared Math, KDTree Weight Transfer & Geometry Helpers
# ---------------------------------------------------------------------------

def _smoothstep(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / max(1e-8, b - a)))
    return t * t * (3.0 - 2.0 * t)


def _dominant_bone(wdict: dict[str, float]) -> str:
    if not wdict:
        return "mixamorig:LeftHand"
    return max(wdict.items(), key=lambda kv: kv[1])[0]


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
    """Assign clean <=4 normalized bone weights to every vertex via KDTree lookup."""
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
    for fname in ("Index", "Middle", "Ring", "Pinky", "Thumb"):
        for seg in (1, 2, 3):
            bn = f"mixamorig:LeftHand{fname}{seg}"
            b = bones[bn]
            h, t = b["head"], b["tail"]
            fwd = (t - h).normalized()
            if fname == "Thumb":
                up_ref = Vector((0.14, -0.10, 0.98)).normalized()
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


def _raycast_dorsal(bvh: BVHTree, x: float, y: float, z_start: float = 1.52) -> tuple[Vector | None, Vector | None]:
    loc, nrm, _idx, _d = bvh.ray_cast(Vector((x, y, z_start)), Vector((0.0, 0.0, -1.0)), 0.28)
    return loc, nrm


def _raycast_palmar(bvh: BVHTree, x: float, y: float, z_start: float = 1.24) -> tuple[Vector | None, Vector | None]:
    loc, nrm, _idx, _d = bvh.ray_cast(Vector((x, y, z_start)), Vector((0.0, 0.0, 1.0)), 0.28)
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
    """Build a closed chamfered 8-vert loop band around a closed polyline (0 non-manifold!)."""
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


# ---------------------------------------------------------------------------
# 4. Bare Anatomical Hand Skin (Exact base_body Surface, Closed Cap, 15/15 Bones)
# ---------------------------------------------------------------------------

def create_hand_skin_left(
    data: dict,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
    kd: KDTree,
) -> tuple[bpy.types.Object, BVHTree]:
    """Subdivided exact Left bare hand capped cleanly inside glove wrist cuff at SKIN_WRIST_CUT_X."""
    bm = bmesh.new()
    bvs = [bm.verts.new(p.copy()) for p in data["verts"]]
    for f in data["faces"]:
        bm.faces.new([bvs[i] for i in f])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Trim boundary wrist ring flush to SKIN_WRIST_CUT_X (inside glove cuff so zero z-fight in Wave 3)
    b_verts = [v for v in bm.verts if v.is_boundary]
    for v in b_verts:
        v.co.x = SKIN_WRIST_CUT_X
    for v in bm.verts:
        if not v.is_boundary and v.co.x < SKIN_WRIST_CUT_X + 0.002:
            v.co.x = SKIN_WRIST_CUT_X + 0.003

    # Slightly pull the proximal cap rim inward -0.6 mm so it always hides inside cuff lining
    cuff_cen = sum((v.co for v in b_verts), Vector()) / max(1, len(b_verts))
    b_edges = [e for e in bm.edges if e.is_boundary]
    res = bmesh.ops.extrude_edge_only(bm, edges=b_edges)
    rim = [g for g in res["geom"] if isinstance(g, bmesh.types.BMVert)]
    for rv in rim:
        rad = Vector((0.0, rv.co.y - cuff_cen.y, rv.co.z - cuff_cen.z))
        rv.co = Vector((SKIN_WRIST_CUT_X + 0.002, cuff_cen.y + rad.y * 0.85, cuff_cen.z + rad.z * 0.85))
    rim_edges = [e for e in bm.edges if e.is_boundary]
    cv = bm.verts.new(Vector((SKIN_WRIST_CUT_X + 0.003, cuff_cen.y, cuff_cen.z)))
    for e in rim_edges:
        bm.faces.new((e.verts[0], e.verts[1], cv))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Clara_Hand_Skin_L")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Clara_Hand_Skin_L", mesh)
    col.objects.link(obj)
    obj.data.materials.append(mats["skin"])

    # Catmull-Clark Subsurf lv1 for silky-smooth female bare fingers
    sub = obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    sub.boundary_smooth = "PRESERVE_CORNERS"
    cu._activate_single(obj)
    bpy.ops.object.modifier_apply(modifier=sub.name)

    # Smooth vertex-color skin masks: R = knuckle grime/creases, G = warm rosy fingertip capillaries
    vcol = obj.data.color_attributes.new(name="skin_masks", type="FLOAT_COLOR", domain="POINT")
    bones = data["bones"]
    joints_pip_dip = [
        bones[f"mixamorig:LeftHand{fn}{seg}"]["head"]
        for fn in ("Index", "Middle", "Ring", "Pinky")
        for seg in (2, 3)
    ] + [bones["mixamorig:LeftHandThumb3"]["head"]]
    tips = [
        bones[f"mixamorig:LeftHand{fn}3"]["tail"]
        for fn in ("Index", "Middle", "Ring", "Pinky", "Thumb")
    ]
    for vi, v in enumerate(obj.data.vertices):
        p = v.co
        n = v.normal.normalized()
        # Knuckle grime slightly stronger on dorsal joints
        k_val = 0.0
        for jp in joints_pip_dip:
            d = (p - jp).length
            k_val = max(k_val, math.exp(-(d / 0.0095) ** 2))
        grime = min(1.0, k_val * max(0.0, 0.3 + 0.7 * n.z) * 0.65)
        # Rosy warmth on distal tips
        r_val = 0.0
        for tp in tips:
            d = (p - tp).length
            r_val = max(r_val, math.exp(-(d / 0.014) ** 2))
        rosy = min(1.0, r_val * 0.85)
        vcol.data[vi].color = (grime, rosy, 0.0, 1.0)

    for p in obj.data.polygons:
        p.use_smooth = True
    cu.unwrap_and_normalize_uv(obj, target_texel_density=7.5, angle_limit_deg=60.0, island_margin=0.015)
    transfer_weights_from_kdtree(obj, kd, data["weights"])
    skin_bvh = cu.build_bvh_from_object(obj, evaluated=True)
    return obj, skin_bvh


# ---------------------------------------------------------------------------
# 5. Subtle Bare Female Fingernails (5 Distal Tips, Embedded Cuticle, Zero Gap)
# ---------------------------------------------------------------------------

def create_fingernails_left(
    skin_bvh: BVHTree,
    bones: dict[str, dict],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Build 5 anatomically contoured thin keratin fingernail plates on distal phalanges."""
    frames = _compute_finger_axis_frames(bones)
    nail_specs = [
        # (finger, t_start, t_end, half_w_deg, thickness)
        ("Index",  0.38, 0.90, 27.0, 0.00028),
        ("Middle", 0.38, 0.92, 28.0, 0.00030),
        ("Ring",   0.38, 0.91, 26.0, 0.00028),
        ("Pinky",  0.36, 0.90, 25.0, 0.00026),
        ("Thumb",  0.38, 0.93, 29.0, 0.00032),
    ]
    parts: list[bpy.types.Object] = []
    for fn, t0, t1, hdeg, thick in nail_specs:
        fr = frames[f"{fn}3"]
        h, fwd, side, up = fr["head"], fr["fwd"], fr["side"], fr["up"]
        length = fr["length"]
        nu, nv = 10, 10
        top_pts: list[list[Vector]] = []
        bot_pts: list[list[Vector]] = []
        for i in range(nu):
            u = (i / (nu - 1)) * 2.0 - 1.0  # -1..+1 across width
            row_t, row_b = [], []
            for j in range(nv):
                v = (j / (nv - 1)) * 2.0 - 1.0  # -1 cuticle .. +1 free tip
                # Rounded almond-oval nail outline
                ex = u * math.sqrt(max(0.0, 1.0 - 0.42 * v * v))
                ey = v * math.sqrt(max(0.0, 1.0 - 0.46 * u * u))
                ang = math.radians(ex * hdeg)
                rad = (up * math.cos(ang) + side * math.sin(ang)).normalized()
                tc = t0 + (t1 - t0) * (ey * 0.5 + 0.5)
                base_p = h + fwd * (tc * length)
                loc, nrm, _idx, _d = skin_bvh.ray_cast(base_p + rad * 0.024, -rad, 0.032)
                if loc is None:
                    loc, nrm, _idx, _d = skin_bvh.find_nearest(base_p + rad * 0.006)
                n = nrm.normalized()
                r_norm = min(1.0, math.sqrt(ex * ex + ey * ey))
                # Gentle arched keratin thickness tapering flush at cuticle (ey -> -1)
                cuticle = _smoothstep(-1.0, -0.35, v)
                edge_taper = _smoothstep(0.0, 0.30, max(0.0, 1.0 - r_norm))
                h_out = 0.00010 + thick * cuticle * (0.45 + 0.55 * edge_taper)
                row_t.append(loc + n * h_out)
                row_b.append(loc - n * 0.00045)
            top_pts.append(row_t)
            bot_pts.append(row_b)
        parts.append(
            _build_conformed_grid_solid(
                f"_nail_{fn}_L", top_pts, bot_pts, mats["nail"], col,
                uv_td=10.0, smooth_angle_deg=48.0, weighted_normal=False,
            )
        )
    joined = cu.join_objects(parts, "Clara_Hand_Nails_L")
    for p in joined.data.polygons:
        p.use_smooth = True
    return joined


# ---------------------------------------------------------------------------
# 6. Fingerless Tactical Glove Shell (Exact Planar Rolled Hems on Wrist + 5 Digits)
# ---------------------------------------------------------------------------

def _classify_hand_face_finger(centroid: Vector, bones: dict[str, dict], frames: dict[str, dict]) -> tuple[str | None, float]:
    """Return (finger_name, proj_along_cut_bone_fraction) for distal phalange face culling."""
    # Check each finger distance to its 1..3 bone segments; pick closest digit
    best_fn = None
    best_dist = 999.0
    best_t = -1.0
    for fn, (cut_bone, _tcut) in FINGER_CUT_SPECS.items():
        # Distance to proximal+middle+distal bone polyline
        min_d = 999.0
        for seg in (1, 2, 3):
            b = bones[f"mixamorig:LeftHand{fn}{seg}"]
            h, t = b["head"], b["tail"]
            ab = t - h
            u = max(0.0, min(1.0, (centroid - h).dot(ab) / max(1e-8, ab.length_squared)))
            pt = h + ab * u
            d = (centroid - pt).length
            if d < min_d:
                min_d = d
        if min_d < best_dist:
            best_dist = min_d
            best_fn = fn
            fr = frames[cut_bone]
            best_t = (centroid - fr["head"]).dot(fr["fwd"]) / max(1e-6, fr["length"])
    if best_fn is not None and best_dist < 0.017:
        return best_fn, best_t
    return None, -1.0


def create_fingerless_glove_shell_left(
    data: dict,
    skin_bvh: BVHTree,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, BVHTree, dict[str, dict]]:
    """Build snug fingerless olive glove shell with exact planar rolled hems on wrist + 5 digits."""
    bones = data["bones"]
    frames = _compute_finger_axis_frames(bones)

    # Start from Catmull-Clark subdivided clean base hand (super smooth circular finger cross-sections!)
    bm = bmesh.new()
    bvs = [bm.verts.new(p.copy()) for p in data["verts"]]
    for f in data["faces"]:
        bm.faces.new([bvs[i] for i in f])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # Trim wrist edge flush onto WRIST_CUT_X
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

    # Delete distal bare finger faces past each finger's cut plane
    drop_faces = []
    for f in bm.faces:
        c = f.calc_center_median()
        fn, t_proj = _classify_hand_face_finger(c, bones, frames)
        if fn is not None:
            _cb, t_cut = FINGER_CUT_SPECS[fn]
            if t_proj > t_cut:
                drop_faces.append(f)
    bmesh.ops.delete(bm, geom=drop_faces, context="FACES")

    # Keep strictly the largest connected hand component
    bm.faces.ensure_lookup_table()
    visited = set()
    best_comp: list[bmesh.types.BMFace] = []
    for f in bm.faces:
        if f in visited:
            continue
        comp = []
        q = [f]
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

    # Identify all 6 boundary loops (1 wrist loop + 5 finger openings)
    b_edges_all = {e for e in bm.edges if e.is_boundary}
    loops: list[list[bmesh.types.BMVert]] = []
    seen_e = set()
    for se in b_edges_all:
        if se in seen_e:
            continue
        # Walk loop
        loop_v = [se.verts[0], se.verts[1]]
        seen_e.add(se)
        while True:
            cur = loop_v[-1]
            nxt_e = None
            for e in cur.link_edges:
                if e.is_boundary and e not in seen_e:
                    nxt_e = e
                    break
            if nxt_e is None:
                break
            seen_e.add(nxt_e)
            ov = nxt_e.other_vert(cur)
            if ov == loop_v[0]:
                break
            loop_v.append(ov)
        loops.append(loop_v)
    print(f"[gloves] Detected {len(loops)} boundary loops (expected 6: wrist + 5 fingers)")
    if len(loops) != 6:
        for li, lv in enumerate(loops):
            cen = sum((v.co for v in lv), Vector()) / len(lv)
            print(f"  loop {li}: n={len(lv)} cen={tuple(round(c,4) for c in cen)}")
        raise RuntimeError(f"Expected 6 boundary loops on fingerless shell, got {len(loops)}")

    # Classify each boundary loop
    wrist_loop: list[bmesh.types.BMVert] = []
    finger_loops: dict[str, list[bmesh.types.BMVert]] = {}
    for lv in loops:
        cen = sum((v.co for v in lv), Vector()) / len(lv)
        if cen.x < 0.70:
            wrist_loop = lv
        else:
            # Match closest finger cut point
            best_fn = min(
                FINGER_CUT_SPECS.keys(),
                key=lambda fn: (cen - (frames[FINGER_CUT_SPECS[fn][0]]["head"]
                                       + frames[FINGER_CUT_SPECS[fn][0]]["fwd"]
                                       * (FINGER_CUT_SPECS[fn][1] * frames[FINGER_CUT_SPECS[fn][0]]["length"]))).length,
            )
            finger_loops[best_fn] = lv

    if not wrist_loop or len(finger_loops) != 5:
        raise RuntimeError(f"Misclassified loops: wrist={len(wrist_loop)}, fingers={sorted(finger_loops.keys())}")

    # Snap EVERY finger boundary loop cleanly onto its exact planar ring perpendicular to bone axis!
    # Also compute radial offset +2.0..2.9 mm across the shell (clamped inside webs).
    finger_cut_meta: dict[str, dict] = {}
    for fn, (cb, t_cut) in FINGER_CUT_SPECS.items():
        fr = frames[cb]
        p_cut = fr["head"] + fr["fwd"] * (t_cut * fr["length"])
        fwd = fr["fwd"]
        lv = finger_loops[fn]
        # Snap loop vertices onto exact perpendicular plane + snug skin offset (+1.85 mm)
        for v in lv:
            delta = v.co - p_cut
            proj = delta.dot(fwd)
            on_plane = v.co - fwd * proj
            loc, nrm, _i, _d = skin_bvh.find_nearest(on_plane)
            if loc is not None:
                # Project outward from bone axis so finger rim is clean & symmetric
                v.co = loc + nrm.normalized() * 0.0018
            else:
                v.co = on_plane
        # Smooth tangentially constrained to plane & skin_bvh
        for _ in range(4):
            bmesh.ops.smooth_vert(bm, verts=lv, factor=0.45, use_axis_x=True, use_axis_y=True, use_axis_z=True)
            for v in lv:
                proj = (v.co - p_cut).dot(fwd)
                on_plane = v.co - fwd * proj
                loc, nrm, _i, _d = skin_bvh.find_nearest(on_plane)
                if loc is not None:
                    v.co = loc + nrm.normalized() * 0.0018
                    # Re-snap plane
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

    # Snap wrist boundary flush to WRIST_CUT_X
    for v in wrist_loop:
        v.co.x = WRIST_CUT_X
    wrist_set = set(wrist_loop)
    finger_rim_sets = {fn: set(lv) for fn, lv in finger_loops.items()}
    all_finger_rim = set().union(*finger_rim_sets.values())

    # Apply anatomical radial offset (+2.0..2.9 mm glove thickness) to ALL non-finger-rim verts
    bm.normal_update()
    new_cos: list[Vector] = []
    for v in bm.verts:
        if v in all_finger_rim:
            new_cos.append(v.co.copy())
            continue
        x, y, z = v.co.x, v.co.y, v.co.z
        n = v.normal.normalized()
        if x <= 0.700:
            off = 0.0029 + 0.0005 * (1.0 - _smoothstep(WRIST_CUT_X, 0.688, x))
        elif x <= 0.768:
            # Metacarpal palm & dorsal body
            off = 0.0025 + 0.0003 * max(0.0, n.z)
        else:
            # Proximal finger sleeve tapering smoothly down to 1.80 mm at hem
            off = 0.00195
            if x > 0.770 and abs(n.y) > 0.65:
                hit_loc, _hn, _hi, hit_d = skin_bvh.ray_cast(v.co + n * 0.0006, n, 0.011)
                if hit_loc is not None and hit_d < 0.0072:
                    off = min(off, max(0.00135, hit_d * 0.36))
        disp = n * off
        if v in wrist_set:
            disp.x = 0.0
        new_cos.append(v.co + disp)
    for v, nco in zip(bm.verts, new_cos):
        v.co = nco

    # Helper to extrude a specific boundary vertex set
    def _extrude_loop(cur_verts: set[bmesh.types.BMVert], xform) -> set[bmesh.types.BMVert]:
        be = [e for e in bm.edges if e.is_boundary and all(vv in cur_verts for vv in e.verts)]
        res = bmesh.ops.extrude_edge_only(bm, edges=be)
        nvs = [g for g in res["geom"] if isinstance(g, bmesh.types.BMVert)]
        for nv in nvs:
            nv.co = xform(nv.co)
        return set(nvs)

    lining_verts: set[bmesh.types.BMVert] = set()

    # 1. Close WRIST cuff with smooth rolled lip + inner lining + end cap (0 non-manifold!)
    w_cen = sum((v.co for v in wrist_set), Vector()) / len(wrist_set)

    def _w_lip(dx: float, dr: float):
        def _fn(p: Vector) -> Vector:
            rad = Vector((0.0, p.y - w_cen.y, p.z - w_cen.z))
            rdir = rad.normalized() if rad.length > 1e-6 else Vector((0, 1, 0))
            return Vector((WRIST_CUT_X + dx, p.y + rdir.y * dr, p.z + rdir.z * dr))
        return _fn

    ws1 = _extrude_loop(wrist_set, _w_lip(-0.0008, +0.0006))
    ws2 = _extrude_loop(ws1, _w_lip(-0.0015, -0.0006))
    ws3 = _extrude_loop(ws2, _w_lip(-0.0006, -0.0028))

    def _w_inner(p: Vector) -> Vector:
        rad = Vector((0.0, p.y - w_cen.y, p.z - w_cen.z))
        return Vector((CUFF_INNER_X, w_cen.y + rad.y * 0.80, w_cen.z + rad.z * 0.80))

    ws4 = _extrude_loop(ws3, _w_inner)
    w_be = [e for e in bm.edges if e.is_boundary and all(vv in ws4 for vv in e.verts)]
    w_cv = bm.verts.new(Vector((CUFF_INNER_X + 0.002, w_cen.y, w_cen.z)))
    for e in w_be:
        bm.faces.new((e.verts[0], e.verts[1], w_cv))
    lining_verts.update(ws3)
    lining_verts.update(ws4)
    lining_verts.add(w_cv)

    # 2. Close ALL 5 FINGER open hems cleanly around bare skin (rolled lip + tuck -0.5 mm inside skin + cap!)
    for fn, fmeta in finger_cut_meta.items():
        fwd = fmeta["fwd"]
        p_cut = fmeta["cut_point"]
        f_cur = finger_rim_sets[fn]

        def _f_roll(fwd_off: float, rad_target: float, f_axis=fwd, f_pt=p_cut):
            def _fn(p: Vector) -> Vector:
                loc, nrm, _i, _d = skin_bvh.find_nearest(p)
                if loc is not None:
                    base = loc + nrm.normalized() * rad_target
                else:
                    base = p
                # Maintain desired axial position relative to cut plane
                return base + f_axis * (fwd_off - (base - f_pt).dot(f_axis))
            return _fn

        fs1 = _extrude_loop(f_cur, _f_roll(+0.0009, +0.0017))
        fs2 = _extrude_loop(fs1, _f_roll(+0.0014, +0.0007))
        fs3 = _extrude_loop(fs2, _f_roll(+0.0005, -0.00045))
        # Pinch-free tucked inner sleeve: shrink radially toward loop centroid + shift -5.5 mm proximally
        f3_cen = sum((v.co for v in fs3), Vector()) / max(1, len(fs3))

        def _f_inner_tuck(p: Vector, c=f3_cen, f_axis=fwd) -> Vector:
            rad = p - c
            rad -= f_axis * rad.dot(f_axis)
            return c + rad * 0.72 - f_axis * 0.0055

        fs4 = _extrude_loop(fs3, _f_inner_tuck)
        f_be = [e for e in bm.edges if e.is_boundary and all(vv in fs4 for vv in e.verts)]
        f_cen = sum((v.co for v in fs4), Vector()) / max(1, len(fs4))
        f_cv = bm.verts.new(f_cen - fwd * 0.0015)
        for e in f_be:
            bm.faces.new((e.verts[0], e.verts[1], f_cv))
        lining_verts.update(fs3)
        lining_verts.update(fs4)
        lining_verts.add(f_cv)

        # Store refined lip ring points for the razor-smooth leather trim collar & stitch seam!
        fmeta["rim_ring"] = sorted(
            [v.co.copy() for v in fs1],
            key=lambda q: math.atan2((q - p_cut).dot(fmeta["up"]), (q - p_cut).dot(fmeta["side"])),
        )

    bm.normal_update()
    for f in bm.faces:
        if any(v in lining_verts for v in f.verts):
            f.material_index = 1
        else:
            f.material_index = 0
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new("Clara_Glove_Shell_L")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Clara_Glove_Shell_L", mesh)
    col.objects.link(obj)
    obj.data.materials.append(mats["shell"])
    obj.data.materials.append(mats["lining"])

    # Compute smooth analytical panel masks (R=olive_fabric, G=dark_suede_palm, else warm olive-tan trim)
    vcol = obj.data.color_attributes.new(name="glove_masks", type="FLOAT_COLOR", domain="POINT")
    th2_h = bones["mixamorig:LeftHandThumb2"]["head"]
    th3_t = bones["mixamorig:LeftHandThumb3"]["tail"]
    th_dir = (th3_t - th2_h).normalized()
    th_len = (th3_t - th2_h).length

    for vi, v in enumerate(obj.data.vertices):
        p = v.co
        n = v.normal.normalized()
        x, y = p.x, p.y
        cuff_keep = _smoothstep(0.680, 0.686, x)
        # Dorsal olive-khaki fabric panel (smooth curved wraps)
        dorsal_m = _smoothstep(0.08, 0.40, n.z)
        # Palmar darker olive-brown suede panel
        thumb_proj = (p - th2_h).dot(th_dir) / max(1e-6, th_len)
        thumb_zone = _smoothstep(-0.025, -0.044, y) * (1.0 - _smoothstep(0.768, 0.785, x))
        palm_m = _smoothstep(-0.06, -0.34, n.z) * cuff_keep
        # Curved warm olive-tan suede reinforcement panel flanking radial thumb base (matches left_profile.jpg!)
        thumb_arc = thumb_zone * (1.0 - _smoothstep(0.28, 0.56, thumb_proj)) * _smoothstep(-0.35, 0.35, n.z)
        # Finger rim collar trim fades cleanly to warm trim suede ~4 mm proximal of open hems
        hem_trim = 1.0
        for fn, fmeta in finger_cut_meta.items():
            dist_ax = (p - fmeta["cut_point"]).dot(fmeta["fwd"])
            if dist_ax > -0.008 and (p - fmeta["cut_point"]).length < 0.018:
                hem_trim *= 1.0 - _smoothstep(-0.006, -0.001, dist_ax)
        fab_m = max(0.0, min(1.0, dorsal_m * cuff_keep * hem_trim * (1.0 - thumb_arc * 0.85) * (1.0 - palm_m)))
        palm_m = max(0.0, min(1.0, palm_m * hem_trim))
        vcol.data[vi].color = (fab_m, palm_m, 0.0, 1.0)

    for p in obj.data.polygons:
        p.use_smooth = True
    cu.unwrap_and_normalize_uv(obj, target_texel_density=7.2, angle_limit_deg=60.0, island_margin=0.015)

    # KDTree bone weight transfer
    kd = _make_weight_kdtree(data["verts"])
    transfer_weights_from_kdtree(obj, kd, data["weights"])
    shell_bvh = cu.build_bvh_from_object(obj, evaluated=True)
    return obj, shell_bvh, finger_cut_meta


# ---------------------------------------------------------------------------
# 7. Sleek Low-Profile Molded Dark-Olive Knuckle Guard + Collar + Tendon Panel
# ---------------------------------------------------------------------------

def create_knuckle_guard_left(
    shell_bvh: BVHTree,
    bones: dict[str, dict],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, bpy.types.Object, list[Vector]]:
    """Low-profile matte olive-drab molded knuckle guard matching Clara's refs + stitched collar."""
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
            return kx_list[0] - 0.0020
        if y >= ky_list[-1]:
            return kx_list[-1] - 0.0022
        for a in range(len(ky_list) - 1):
            if ky_list[a] <= y <= ky_list[a + 1]:
                t = (y - ky_list[a]) / max(1e-6, ky_list[a + 1] - ky_list[a])
                return kx_list[a] + (kx_list[a + 1] - kx_list[a]) * t
        return sum(kx_list) / 4.0

    y_min = ky_list[0] - 0.0068
    y_max = ky_list[-1] + 0.0052
    nu = 34
    nv = 18
    half_len_x = 0.0155  # ~31 mm low-profile sleek tactical knuckle pad (matches female hand!)
    dome_heights = [0.0050, 0.0060, 0.0058, 0.0046]  # subtle realistic tactical domes (NOT bulky brick)

    top_pts: list[list[Vector]] = []
    bot_pts: list[list[Vector]] = []
    for i in range(nu):
        u = i / (nu - 1)
        y = y_min + (y_max - y_min) * u
        cx = _mcp_x_at_y(y) - 0.0058
        wing_taper = 0.78 + 0.22 * (math.sin(u * math.pi) ** 0.50)
        dome_h = 0.0
        for ky, dh in zip(ky_list, dome_heights):
            dy = (y - ky) / 0.0102
            dome_h = max(dome_h, dh * math.exp(-(abs(dy) ** 2.4)))
        bridge_h = 0.0036 * (math.sin(u * math.pi) ** 0.35)
        lat_env = _smoothstep(0.0, 0.14, u) * (1.0 - _smoothstep(0.86, 1.0, u))
        row_t, row_b = [], []
        for j in range(nv):
            v = j / (nv - 1)
            lx = (v - 0.5) * 2.0 * half_len_x * wing_taper
            x = cx + lx
            v_env = _smoothstep(0.0, 0.20, v) * (1.0 - _smoothstep(0.80, 1.0, v))
            facet = math.sin(v * math.pi) ** 0.58
            groove = 0.0007 * math.exp(-((v - 0.30) / 0.055) ** 2) + 0.0007 * math.exp(-((v - 0.70) / 0.055) ** 2)
            valley = 0.0
            for a in range(3):
                ym = 0.5 * (ky_list[a] + ky_list[a + 1])
                valley = max(valley, 0.0010 * math.exp(-((y - ym) / 0.0038) ** 2))
            h = max(0.0009, 0.0011 + max(bridge_h, dome_h) * v_env * facet * lat_env
                    + 0.0008 * lat_env * _smoothstep(0.0, 0.12, v) * (1.0 - _smoothstep(0.88, 1.0, v))
                    - groove * lat_env * 0.65 - valley * v_env * 0.65)
            loc, nrm = _raycast_dorsal(shell_bvh, x, y)
            if loc is None:
                loc, nrm, _, _ = shell_bvh.find_nearest(Vector((x, y, 1.392)))
            up = (nrm.normalized() * 0.24 + Vector((0.0, 0.0, 0.76))).normalized()
            row_t.append(loc + up * h)
            row_b.append(loc - up * 0.0014)
        top_pts.append(row_t)
        bot_pts.append(row_b)

    for _ in range(2):
        sm = [[p.copy() for p in row] for row in top_pts]
        for i in range(1, nu - 1):
            for j in range(1, nv - 1):
                sm[i][j] = top_pts[i][j] * 0.52 + (
                    top_pts[i - 1][j] + top_pts[i + 1][j] + top_pts[i][j - 1] + top_pts[i][j + 1]
                ) * 0.12
        top_pts = sm

    guard_obj = _build_conformed_grid_solid(
        "Clara_Glove_KnuckleGuard_L", top_pts, bot_pts, mats["tpr"], col,
        uv_td=9.0, smooth_angle_deg=44.0, weighted_normal=True,
    )

    # Subtle stitched suede anchor collar wrapping outside knuckle guard perimeter
    raw_loop = (
        [top_pts[i][0] for i in range(0, nu, 2)]
        + [top_pts[nu - 1][j] for j in range(1, nv - 1, 2)]
        + [top_pts[i][nv - 1] for i in range(nu - 1, -1, -2)]
        + [top_pts[0][j] for j in range(nv - 2, 0, -2)]
    )
    mid_c = sum(raw_loop, Vector()) / len(raw_loop)
    perim_pts, perim_nrms = [], []
    for p in raw_loop:
        out_dir = Vector((p.x - mid_c.x, p.y - mid_c.y, 0.0))
        if out_dir.length > 1e-6:
            out_dir.normalize()
        q = p + out_dir * 0.0024
        loc, nrm = _raycast_dorsal(shell_bvh, q.x, q.y)
        if loc is None:
            loc, nrm, _, _ = shell_bvh.find_nearest(q)
        perim_pts.append(loc + nrm.normalized() * 0.0005)
        perim_nrms.append(nrm.normalized())

    collar_obj = _build_closed_collar_ring(
        "Clara_Glove_KnuckleCollar_L", perim_pts, perim_nrms,
        hw=0.0022, ht=0.0012, mat=mats["suede_trim"], col=col, uv_td=9.0,
    )

    stitch_pts = [p + n * 0.00125 for p, n in zip(perim_pts, perim_nrms)]
    stitch_pts.append(stitch_pts[0])
    return guard_obj, collar_obj, stitch_pts


# ---------------------------------------------------------------------------
# 8. Open Finger Rolled Cuff Trims + Proximal TPR Ribs + Thumb Crotch Saddle
# ---------------------------------------------------------------------------

def create_finger_trims_and_crotch_left(
    shell_bvh: BVHTree,
    skin_bvh: BVHTree,
    finger_cut_meta: dict[str, dict],
    bones: dict[str, dict],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, bpy.types.Object, list[list[Vector]]]:
    """Build 5 crisp rolled open cuff binding collars + dorsal proximal TPR ribs + thumb crotch patch."""
    frames = _compute_finger_axis_frames(bones)
    trim_parts: list[bpy.types.Object] = []
    stitch_loops: list[list[Vector]] = []

    for fn, fmeta in finger_cut_meta.items():
        fwd = fmeta["fwd"]
        p_cut = fmeta["cut_point"]
        up = fmeta["up"]
        side = fmeta["side"]
        # Use THIS finger's own rolled hem lip vertices (ZERO neighbor-finger raycast bridging!)
        rim_src = fmeta["rim_ring"]
        # Fit clean polar radius profile directly from rim_src so ring is 24-pt smooth & locked onto finger
        ang_r_pairs = []
        for q in rim_src:
            dq = q - p_cut
            s_c = dq.dot(side)
            u_c = dq.dot(up)
            ang = math.atan2(u_c, s_c)
            r = math.sqrt(s_c * s_c + u_c * u_c)
            ang_r_pairs.append((ang, r))
        ang_r_pairs.sort(key=lambda t: t[0])
        r_med = sorted(r for _, r in ang_r_pairs)[len(ang_r_pairs) // 2]
        r_cap = min(0.0115 if fn != "Pinky" else 0.0092, r_med * 1.18)
        r_floor = max(0.0055, r_med * 0.80)

        def _interp_r(target_ang: float) -> float:
            # Periodic linear interpolation with gentle clamp
            best_w = 0.0
            acc = 0.0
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
            pt_on_rim = p_cut + rdir * (rad - 0.0001) - fwd * 0.0004
            ring_pts.append(pt_on_rim)
            ring_nrms.append(rdir)

        trim_obj = _build_closed_collar_ring(
            f"_fcuff_{fn}_L", ring_pts, ring_nrms,
            hw=0.0019, ht=0.00105, mat=mats["suede_trim"], col=col, uv_td=10.5,
        )
        trim_parts.append(trim_obj)
        # Subtle stitch loop ~2.6 mm proximal of each open cuff rim!
        st_loop = [p - fwd * 0.0026 + n * 0.00085 for p, n in zip(ring_pts, ring_nrms)]
        st_loop.append(st_loop[0])
        stitch_loops.append(st_loop)

        # Subtle low-profile dark-olive dorsal flex rib strip on covered proximal phalanx (skip bulky thumb tab)
        if fn == "Thumb":
            continue
        cb, t_cut = FINGER_CUT_SPECS[fn]
        fr = frames[cb]
        t_start = 0.24
        t_end = max(t_start + 0.26, t_cut - 0.20)
        nu, nv = 8, 12
        tp, bp = [], []
        for i in range(nu):
            u = i / (nu - 1)
            ang = math.radians(-38.0 + 76.0 * u)
            rdir = (up * math.cos(ang) + side * math.sin(ang)).normalized()
            u_env = _smoothstep(0.0, 0.25, u) * (1.0 - _smoothstep(0.75, 1.0, u))
            rt, rb = [], []
            for j in range(nv):
                v = j / (nv - 1)
                tc = t_start + (t_end - t_start) * v
                bpt = fr["head"] + fwd * (tc * fr["length"])
                # Short-range dorsal raycast (<= 14 mm) so adjacent fingers are NEVER hit!
                loc, nrm, _i, _d = shell_bvh.ray_cast(bpt + rdir * 0.015, -rdir, 0.015)
                if loc is None:
                    loc, nrm, _i, _d = shell_bvh.find_nearest(bpt + rdir * 0.009)
                n = nrm.normalized()
                v_env = _smoothstep(0.0, 0.18, v) * (1.0 - _smoothstep(0.82, 1.0, v))
                rib = 0.48 + 0.52 * (math.sin(((v * 2.0) % 1.0) * math.pi) ** 0.55)
                th = 0.00040 + 0.00125 * u_env * v_env * rib
                rt.append(loc + n * th)
                rb.append(loc - n * 0.00075)
            tp.append(rt)
            bp.append(rb)
        trim_parts.append(
            _build_conformed_grid_solid(
                f"_frib_{fn}_L", tp, bp, mats["tpr"], col,
                uv_td=9.5, smooth_angle_deg=40.0, weighted_normal=True,
            )
        )

    trims_joined = cu.join_objects(trim_parts, "Clara_Glove_FingerTrim_L")
    cu.apply_smooth_by_angle(trims_joined, angle_deg=42.0, weighted_normal=True)

    # Smooth Laplacian-smoothed thumb-index suede crotch saddle patch (ZERO 90-deg quad notches!)
    shell_obj = bpy.data.objects["Clara_Glove_Shell_L"]
    bm_s = bmesh.new()
    bm_s.from_mesh(shell_obj.data)
    bm_s.verts.ensure_lookup_table()
    bm_s.faces.ensure_lookup_table()
    # Compute saddle center between Thumb1.tail / Thumb2.head and Index1.head
    saddle_cen = (bones["mixamorig:LeftHandThumb2"]["head"] + bones["mixamorig:LeftHandIndex1"]["head"]) * 0.5
    saddle_cen += Vector((-0.010, -0.006, 0.001))
    sel_faces = []
    for f in bm_s.faces:
        if f.material_index == 1:
            continue
        c = f.calc_center_median()
        dx = (c.x - saddle_cen.x) / 0.025
        dy = (c.y - saddle_cen.y) / 0.017
        dz = (c.z - saddle_cen.z) / 0.022
        if (dx * dx + dy * dy + dz * dz) <= 1.0 and f.normal.y < 0.28:
            sel_faces.append(f)

    # Keep largest edge-connected component
    sel_set = set(sel_faces)
    visited = set()
    best_comp = []
    for sf in sel_faces:
        if sf in visited:
            continue
        comp = []
        q = [sf]
        visited.add(sf)
        while q:
            cf = q.pop()
            comp.append(cf)
            for e in cf.edges:
                for nf in e.link_faces:
                    if nf in sel_set and nf not in visited:
                        visited.add(nf)
                        q.append(nf)
        if len(comp) > len(best_comp):
            best_comp = comp

    keep_v = {v.index for f in best_comp for v in f.verts}
    bm_out = bmesh.new()
    vmap = {vi: bm_out.verts.new(bm_s.verts[vi].co.copy()) for vi in sorted(keep_v)}
    for f in best_comp:
        try:
            bm_out.faces.new([vmap[v.index] for v in f.verts])
        except ValueError:
            pass
    bm_s.free()

    b_vs = [v for v in bm_out.verts if v.is_boundary]
    for _ in range(8):
        bmesh.ops.smooth_vert(bm_out, verts=b_vs, factor=0.55, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        for v in b_vs:
            loc, _nrm, _i, _d = shell_bvh.find_nearest(v.co)
            if loc is not None:
                v.co = loc
    bmesh.ops.smooth_vert(bm_out, verts=list(bm_out.verts), factor=0.25, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    b_set = set(b_vs)
    for v in bm_out.verts:
        loc, nrm, _i, _d = shell_bvh.find_nearest(v.co)
        if loc is not None:
            lift = 0.00030 if v in b_set else 0.00078
            v.co = loc + nrm.normalized() * lift
    bmesh.ops.recalc_face_normals(bm_out, faces=bm_out.faces)
    res_ext = bmesh.ops.extrude_face_region(bm_out, geom=list(bm_out.faces))
    inner_verts = [g for g in res_ext["geom"] if isinstance(g, bmesh.types.BMVert)]
    for v in inner_verts:
        loc, nrm, _i, _d = shell_bvh.find_nearest(v.co)
        if loc is not None:
            v.co = loc - nrm.normalized() * 0.00090
    bmesh.ops.recalc_face_normals(bm_out, faces=bm_out.faces)
    cm = bpy.data.meshes.new("Clara_Glove_ThumbCrotch_L")
    bm_out.to_mesh(cm)
    bm_out.free()
    crotch_obj = bpy.data.objects.new("Clara_Glove_ThumbCrotch_L", cm)
    col.objects.link(crotch_obj)
    crotch_obj.data.materials.append(mats["suede"])
    sub_c = crotch_obj.modifiers.new("Subsurf", "SUBSURF")
    sub_c.levels = 1
    sub_c.render_levels = 1
    cu._activate_single(crotch_obj)
    bpy.ops.object.modifier_apply(modifier=sub_c.name)
    for p in crotch_obj.data.polygons:
        p.use_smooth = True
    cu.unwrap_and_normalize_uv(crotch_obj, target_texel_density=8.5)
    return trims_joined, crotch_obj, stitch_loops


# ---------------------------------------------------------------------------
# 9. Reinforced Matte Suede Palm Overlay & Ergonomic Cushion Pads
# ---------------------------------------------------------------------------

def create_palm_pads_left(
    shell_bvh: BVHTree,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, list[list[Vector]]]:
    """One cohesive matte olive-brown suede palm overlay with integral sculpted ergonomic
    thenar, hypothenar, and MCP comfort cushions (ZERO overlapping pancake seams!)."""
    stitch_loops: list[list[Vector]] = []

    x_min, x_max = 0.706, 0.774
    y_min, y_max = -0.021, 0.036
    cx = 0.5 * (x_min + x_max)
    rx = 0.5 * (x_max - x_min)
    cy = 0.5 * (y_min + y_max)
    ry = 0.5 * (y_max - y_min)
    nu, nv = 24, 22
    top_pts, bot_pts = [], []
    for i in range(nu):
        u = (i / (nu - 1)) * 2.0 - 1.0
        rt, rb = [], []
        for j in range(nv):
            v = (j / (nv - 1)) * 2.0 - 1.0
            ex = v * math.sqrt(max(0.0, 1.0 - 0.5 * u * u))
            ey = u * math.sqrt(max(0.0, 1.0 - 0.5 * v * v))
            # Soft ergonomic rounded-rectangle contour
            vv = ex * 0.78 + v * 0.22
            uu = ey * 0.78 + u * 0.22
            x = cx + vv * rx
            y = cy + uu * ry
            loc, nrm = _raycast_palmar(shell_bvh, x, y)
            if loc is None:
                loc, nrm, _, _ = shell_bvh.find_nearest(Vector((x, y, 1.358)))
            n = nrm.normalized()
            r_norm = min(1.0, math.sqrt(ex * ex + ey * ey))
            edge_env = _smoothstep(0.0, 0.22, max(0.0, 1.0 - r_norm)) ** 0.70
            # Integral ergonomic cushions (NO overlapping separate oval meshes!)
            thenar = 0.00095 * math.exp(-(((x - 0.725) / 0.017) ** 2 + ((y + 0.007) / 0.014) ** 2))
            hypo = 0.00095 * math.exp(-(((x - 0.728) / 0.020) ** 2 + ((y - 0.023) / 0.013) ** 2))
            mcp_bar = 0.00075 * math.exp(-(((x - 0.761) / 0.010) ** 2))
            # Subtle recessed flex channel across mid-palm
            flex = 0.00028 * math.exp(-(((x - 0.744) / 0.0045) ** 2))
            th = 0.00042 + max(0.0, (0.00068 + thenar + hypo + mcp_bar - flex) * edge_env)
            rt.append(loc + n * th)
            rb.append(loc - n * 0.0011)
        top_pts.append(rt)
        bot_pts.append(rb)

    # Flush outer rim saddle-stitch loop directly on the outer perimeter bevel (zero buried stitches!)
    loop = (
        [top_pts[i][1] for i in range(1, nu - 1, 2)]
        + [top_pts[nu - 2][j] for j in range(1, nv - 1, 2)]
        + [top_pts[i][nv - 2] for i in range(nu - 2, 0, -2)]
        + [top_pts[1][j] for j in range(nv - 2, 0, -2)]
    )
    loop.append(loop[0])
    stitch_loops.append([p + Vector((0.0, 0.0, -0.00018)) for p in loop])

    palm_obj = _build_conformed_grid_solid(
        "Clara_Glove_PalmPads_L", top_pts, bot_pts, mats["suede"], col,
        uv_td=8.8, smooth_angle_deg=52.0, weighted_normal=False,
    )
    for p in palm_obj.data.polygons:
        p.use_smooth = True
    return palm_obj, stitch_loops


# ---------------------------------------------------------------------------
# 10. Wrist Closure Strap, Collar & Subtle Pull-Loop (Clears LEFT Watch <= 0.672 m)
# ---------------------------------------------------------------------------

def create_wrist_strap_left(
    shell_bvh: BVHTree,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, list[list[Vector]]]:
    stitch_loops: list[list[Vector]] = []
    # Measure Clara's wrist centerline around X = 0.686 m (LeftHand.head)
    samples = []
    for k in range(36):
        ang = 2.0 * math.pi * k / 36.0
        ry, rz = math.cos(ang), math.sin(ang)
        origin = Vector((0.686, 0.014 + ry * 0.055, 1.380 + rz * 0.055))
        loc, nrm, _i, _d = shell_bvh.ray_cast(origin, Vector((0.0, -ry, -rz)).normalized(), 0.085)
        if loc is not None:
            samples.append((ang, loc, nrm.normalized()))
    cx_y = sum(p.y for _, p, _ in samples) / len(samples)
    cx_z = sum(p.z for _, p, _ in samples) / len(samples)

    # 1. Closed wrap-around wrist cuff collar ring (X = 0.676..0.697 m, 21 mm wide)
    n_ang, n_x = 40, 6
    x0, x1 = 0.676, 0.697
    bm = bmesh.new()
    outer_r, inner_r = [], []
    for i in range(n_ang):
        ang = 2.0 * math.pi * i / n_ang
        ry, rz = math.cos(ang), math.sin(ang)
        ro, ri = [], []
        for j in range(n_x):
            v = j / (n_x - 1)
            x = x0 + (x1 - x0) * v
            origin = Vector((x, cx_y + ry * 0.060, cx_z + rz * 0.060))
            loc, nrm, _i, _d = shell_bvh.ray_cast(origin, Vector((0.0, -ry, -rz)).normalized(), 0.085)
            if loc is None:
                loc, nrm, _, _ = shell_bvh.find_nearest(Vector((x, cx_y + ry * 0.022, cx_z + rz * 0.019)))
            n = nrm.normalized()
            eb = _smoothstep(0.0, 0.22, v) * (1.0 - _smoothstep(0.78, 1.0, v))
            ro.append(bm.verts.new(loc + n * (0.0007 + 0.0012 * eb)))
            ri.append(bm.verts.new(loc - n * 0.0009))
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
    collar_obj.data.materials.append(mats["suede_trim"])
    cu.apply_smooth_by_angle(collar_obj, angle_deg=42.0, weighted_normal=True)
    cu.unwrap_and_normalize_uv(collar_obj, target_texel_density=8.5)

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
            taper = 1.0 - 0.16 * _smoothstep(0.76, 1.0, u)
            xm = 0.5 * (x_span[0] + x_span[1])
            xh = 0.5 * (x_span[1] - x_span[0]) * taper
            rt, rb = [], []
            for j in range(nv):
                v = j / (nv - 1)
                x = xm + (v * 2.0 - 1.0) * xh
                origin = Vector((x, cx_y + ry * 0.062, cx_z + rz * 0.062))
                loc, nrm, _i, _d = shell_bvh.ray_cast(origin, Vector((0.0, -ry, -rz)).normalized(), 0.088)
                if loc is None:
                    loc, nrm, _, _ = shell_bvh.find_nearest(Vector((x, cx_y + ry * 0.022, cx_z + rz * 0.019)))
                n = nrm.normalized()
                th = thick_fn(u, v)
                rt.append(loc + n * (base_lift + th))
                rb.append(loc + n * (base_lift - 0.0007))
            tp.append(rt)
            bp.append(rb)
        obj = _build_conformed_grid_solid(name, tp, bp, mat, col, uv_td=9.5, smooth_angle_deg=34.0, weighted_normal=True)
        loop = (
            [tp[i][0] for i in range(0, nu, 2)]
            + [tp[nu - 1][j] for j in range(1, nv - 1, 2)]
            + [tp[i][nv - 1] for i in range(nu - 1, -1, -2)]
            + [tp[0][j] for j in range(nv - 2, 0, -2)]
        )
        loop.append(loop[0])
        return obj, loop

    velcro_obj, _ = _arc_patch(
        "_wrist_velcro_L", (0.678, 0.695), (16.0, 168.0),
        lambda u, v: 0.00085, mats["velcro"], nu=22, nv=6, base_lift=0.0016,
    )

    def _strap_thick(u: float, v: float) -> float:
        u_env = _smoothstep(0.0, 0.06, u) * (1.0 - _smoothstep(0.92, 1.0, u))
        v_env = _smoothstep(0.0, 0.14, v) * (1.0 - _smoothstep(0.86, 1.0, v))
        base = 0.0013 + 0.0015 * _smoothstep(0.60, 0.78, u)
        rib = 0.0
        if 0.68 <= u <= 0.94:
            phase = ((u - 0.68) / 0.26) * 4.0
            rib = 0.00095 * (math.sin((phase - math.floor(phase)) * math.pi) ** 0.5)
        return (base + rib) * max(0.35, u_env * v_env)

    tab_obj, tab_loop = _arc_patch(
        "_wrist_tab_L", (0.679, 0.694), (18.0, 146.0),
        _strap_thick, mats["tpr"], nu=34, nv=10, base_lift=0.0022,
    )
    stitch_loops.append(tab_loop)

    # Compact tucked palmar pull-loop strictly >= 0.6745 m (+2.5 mm watch clearance!)
    lp, _np, _ip, _dp = shell_bvh.ray_cast(Vector((0.685, cx_y, cx_z - 0.055)), Vector((0.0, 0.0, 1.0)), 0.08)
    if lp is None:
        lp, _np, _, _ = shell_bvh.find_nearest(Vector((0.685, cx_y, cx_z - 0.019)))
    loop_pts = [
        lp + Vector((0.0040, -0.0044, 0.0006)),
        lp + Vector((-0.0055, -0.0038, -0.0008)),
        lp + Vector((-0.0072, 0.0000, -0.0010)),
        lp + Vector((-0.0055, 0.0038, -0.0008)),
        lp + Vector((0.0040, 0.0044, 0.0006)),
    ]
    pull_loop = cu.create_strap_along_points(
        "_wrist_pull_L", loop_pts, [Vector((0.0, 0.0, -1.0))] * len(loop_pts),
        width=0.0034, thickness=0.0016, bevel_segments=1, col=col,
    )
    pull_loop.data.materials.append(mats["tpr"])
    cu.apply_smooth_by_angle(pull_loop, angle_deg=45.0, weighted_normal=False)
    cu.unwrap_and_normalize_uv(pull_loop, target_texel_density=10.5)

    joined = cu.join_objects([collar_obj, velcro_obj, tab_obj, pull_loop], "Clara_Glove_WristStrap_L")
    cu.apply_smooth_by_angle(joined, angle_deg=38.0, weighted_normal=True)
    return joined, stitch_loops


# ---------------------------------------------------------------------------
# 11. Raised Saddle-Stitching Mesh
# ---------------------------------------------------------------------------

def create_stitch_mesh_left(
    polylines: list[list[Vector]],
    ref_bvh: BVHTree,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> bpy.types.Object:
    objs: list[bpy.types.Object] = []
    for idx, poly in enumerate(polylines):
        if len(poly) < 2:
            continue
        n_acc = Vector((0, 0, 0))
        for p in poly[:: max(1, len(poly) // 8)]:
            _l, n, _i, _d = ref_bvh.find_nearest(p)
            if n is not None:
                n_acc += n.normalized()
        n_avg = n_acc.normalized() if n_acc.length > 1e-6 else Vector((0.0, 0.0, 1.0))
        st = cu.create_stitch_line(
            f"_st_{idx}", poly, n_avg,
            stitch_len=0.0023, gap_len=0.0018, thread_radius=0.00036, col=col,
        )
        st.data.materials.append(mats["stitch"])
        objs.append(st)
    joined = cu.join_objects(objs, "Clara_Glove_Stitches_L")
    for p in joined.data.polygons:
        p.use_smooth = True
    return joined


# ---------------------------------------------------------------------------
# 12. Mirror L -> R (Reversed Winding + Swapped Vertex Groups + Scale=(1,1,1))
# ---------------------------------------------------------------------------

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
    return dup


# ---------------------------------------------------------------------------
# 13. Quantitative Bone Containment & Fingerless Coverage Verification
# ---------------------------------------------------------------------------

def verify_bone_containment(mesh_obj: bpy.types.Object, bones: dict[str, dict], side: str) -> dict:
    bvh = cu.build_bvh_from_object(mesh_obj, evaluated=True)
    report = {}
    all_inside = True
    for fn in ("Index", "Middle", "Ring", "Pinky", "Thumb"):
        for seg in (1, 2, 3):
            bn = f"mixamorig:{side}Hand{fn}{seg}"
            b = bones[bn]
            mid = (b["head"] + b["tail"]) * 0.5
            loc, nrm, _i, dist = bvh.find_nearest(mid)
            signed_mid = (mid - loc).dot(nrm.normalized()) if nrm else 999.0
            loc_t, nrm_t, _it, dist_t = bvh.find_nearest(b["tail"])
            signed_tail = (b["tail"] - loc_t).dot(nrm_t.normalized()) if nrm_t else 999.0
            is_in = (signed_mid < 0.0) and (signed_tail < 0.0)
            if not is_in:
                all_inside = False
            report[f"{fn}{seg}"] = {
                "mid_surface_clearance_mm": round(-signed_mid * 1000.0, 2),
                "tail_surface_clearance_mm": round(-signed_tail * 1000.0, 2),
                "inside_mesh": is_in,
            }
    return {"all_15_bones_inside": all_inside, "bones": report}


# ---------------------------------------------------------------------------
# Main Build
# ---------------------------------------------------------------------------

def main() -> None:
    print("[gloves] Extracting Left hand data read-only from Clara base_body.blend...")
    data = load_base_hand_data()
    kd = _make_weight_kdtree(data["verts"])

    cu.reset_scene(enable_extensions=False)
    col = cu.ensure_collection(COLLECTION_NAME)
    mats = create_materials()

    print("[gloves] Building bare anatomical female hand + sculpted fingernails...")
    skin_l, skin_bvh = create_hand_skin_left(data, mats, col, kd)
    nails_l = create_fingernails_left(skin_bvh, data["bones"], mats, col)

    print("[gloves] Building fingerless olive-drab glove shell w/ planar rolled hems...")
    glove_l, shell_bvh, fcut_meta = create_fingerless_glove_shell_left(data, skin_bvh, mats, col)

    print("[gloves] Building low-profile molded dark-olive knuckle guard + collar + dorsal pad...")
    knuckle_l, k_collar_l, k_stitch = create_knuckle_guard_left(shell_bvh, data["bones"], mats, col)

    print("[gloves] Building 5 rolled finger cuff trims + proximal ribs + thumb crotch...")
    ftrim_l, crotch_l, f_stitches = create_finger_trims_and_crotch_left(
        shell_bvh, skin_bvh, fcut_meta, data["bones"], mats, col
    )

    print("[gloves] Building reinforced matte suede palm overlay & cushion pads...")
    palms_l, palm_stitches = create_palm_pads_left(shell_bvh, mats, col)

    print("[gloves] Building wrist closure strap + collar + tucked pull-loop...")
    strap_l, strap_stitches = create_wrist_strap_left(shell_bvh, mats, col)

    print("[gloves] Building raised saddle-stitch seams...")
    all_stitches = [k_stitch] + f_stitches + palm_stitches + strap_stitches
    stitch_l = create_stitch_mesh_left(all_stitches, shell_bvh, mats, col)

    # Transfer clean <=4 CLARA_RIG bone weights to ALL attached Left glove sub-parts
    for attach_obj in (nails_l, knuckle_l, k_collar_l, ftrim_l, crotch_l, palms_l, strap_l, stitch_l):
        transfer_weights_from_kdtree(attach_obj, kd, data["weights"])

    left_objs = [skin_l, nails_l, glove_l, knuckle_l, k_collar_l, ftrim_l, crotch_l, palms_l, strap_l, stitch_l]

    print("[gloves] Mirroring ALL Left (+X) meshes -> Right (-X) w/ reversed winding & swapped VGs...")
    right_objs = [mirror_object_to_right(o, col) for o in left_objs]
    skin_r = right_objs[0]

    stats = {}
    for o in left_objs + right_objs:
        for mod in list(o.modifiers):
            if mod.type in ("WEIGHTED_NORMAL", "BEVEL"):
                cu._activate_single(o)
                bpy.ops.object.modifier_apply(modifier=mod.name)
        st = cu.sanitize_mesh(o, merge_dist=1e-6, apply_scale=True, remove_unused_materials=True, purge_orphans=False)
        bm_chk = bmesh.new()
        bm_chk.from_mesh(o.data)
        nm = sum(1 for e in bm_chk.edges if not e.is_manifold)
        quads = sum(1 for f in bm_chk.faces if len(f.verts) == 4)
        tris = sum(1 for f in bm_chk.faces if len(f.verts) == 3)
        ngons = sum(1 for f in bm_chk.faces if len(f.verts) > 4)
        if nm > 0:
            nms = [e for e in bm_chk.edges if not e.is_manifold]
            print(f"  [ERR nm] {o.name}: {nm} edges; sample:", [(len(e.link_faces), tuple(round(c, 5) for c in e.verts[0].co)) for e in nms[:4]])
        bm_chk.free()
        st.update({"quads": quads, "tris": tris, "ngons": ngons, "non_manifold": nm})
        stats[o.name] = st
        print(f"  [mesh] {o.name:28s}: v={st['verts']:5d} p={st['polys']:5d} q={quads} t={tris} ng={ngons} nm={nm}")
        if nm > 0:
            raise RuntimeError(f"Non-manifold edges remain on {o.name}: {nm}")

    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    # Quantitative 15/15 finger bone containment on BOTH bare hands!
    chk_l = verify_bone_containment(skin_l, data["bones"], "Left")
    chk_r = verify_bone_containment(skin_r, data["bones"], "Right")
    print(f"[gloves] Left  15/15 finger bones inside skin/hand: {chk_l['all_15_bones_inside']}")
    print(f"[gloves] Right 15/15 finger bones inside skin/hand: {chk_r['all_15_bones_inside']}")

    # Exposed bare finger length summary + watch clearance audit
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

    all_pts_l = [o.matrix_world @ Vector(c) for o in left_objs for c in o.bound_box]
    all_pts_r = [o.matrix_world @ Vector(c) for o in right_objs for c in o.bound_box]
    glove_pts_l = [glove_l.matrix_world @ Vector(c) for c in glove_l.bound_box]
    strap_pts_l = [strap_l.matrix_world @ Vector(c) for c in strap_l.bound_box]
    glove_min_x = min(p.x for p in glove_pts_l)
    strap_min_x = min(p.x for p in strap_pts_l)
    strap_max_x = max(p.x for p in strap_pts_l)

    meta = {
        "asset": "Dr. Clara 'Catalyst' Reyes — Wave 2A Olive-Drab Fingerless Tactical Gloves",
        "collection": COLLECTION_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "extract_min_x_m": EXTRACT_MIN_X,
        "wrist_cut_x_m": WRIST_CUT_X,
        "cuff_inner_x_m": CUFF_INNER_X,
        "skin_wrist_cut_x_m": SKIN_WRIST_CUT_X,
        "glove_cuff_min_x_m": round(glove_min_x, 5),
        "wrist_strap_x_range_m": [round(strap_min_x, 5), round(strap_max_x, 5)],
        "left_watch_max_x_ref_m": 0.672,
        "left_watch_clearance_mm": round((glove_min_x - 0.672) * 1000.0, 2),
        "bounds_left_m": {
            "min": [round(min(p[k] for p in all_pts_l), 5) for k in range(3)],
            "max": [round(max(p[k] for p in all_pts_l), 5) for k in range(3)],
        },
        "bounds_right_m": {
            "min": [round(min(p[k] for p in all_pts_r), 5) for k in range(3)],
            "max": [round(max(p[k] for p in all_pts_r), 5) for k in range(3)],
        },
        "fingerless_cuts": exposed_mm,
        "total_verts": sum(s["verts"] for s in stats.values()),
        "total_polys": sum(s["polys"] for s in stats.values()),
        "total_non_manifold": sum(s["non_manifold"] for s in stats.values()),
        "textures": sorted(p.name for p in TEX_DIR.glob("*.png")),
        "materials": sorted(m.name for m in bpy.data.materials),
        "base_body_symmetry": data["sym_info"],
        "skin_bone_containment_left": chk_l,
        "skin_bone_containment_right": chk_r,
        "meshes": stats,
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    print(f"[gloves] Saved {OUT_BLEND} ({meta['total_verts']} verts, {meta['total_polys']} polys, nm={meta['total_non_manifold']}, watch_clr={meta['left_watch_clearance_mm']} mm)")


if __name__ == "__main__":
    main()
