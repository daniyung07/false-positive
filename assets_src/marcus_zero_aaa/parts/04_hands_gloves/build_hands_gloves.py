"""Build AAA Left & Right Tactical Combat Gloves (04_hands_gloves / PART_HANDS_GLOVES).

Extracts the exact Left (+X) hand & wrist topology from parts/00_base_body/base_body.blend
(read-only), tailors an anatomically snug Mechanix M-Pact / Oakley SI tactical combat glove
with closed bound-edge wrist cuff, sculpted 4-dome hard molded knuckle armor bar + stitched
anchor collar, articulated dorsal finger/thumb TPR armor pods & pleats, wrapped fingertip
leather caps, thumb-crotch saddle overlay, contoured palm diamond-grip overlay + thenar /
hypothenar cushion pads, beveled TPR/Velcro wrist closure strap with embossed grip ribs,
palmar pull-loop, and dashed raised saddle-stitching.

Mirrors the finished Left (+X) glove cleanly to Right (-X) (reversing face winding +
renaming Left->Right vertex groups, keeping scale=(1,1,1) everywhere) so:
  1. Left & Right gloves have crisp 100% mirrored symmetry.
  2. All 15 finger phalange bone pivots per hand in MARCUS_RIG stay centered inside BOTH gloves!
     (NOTE: raw MPFB hm08 Marcus_BaseBody has ~12 mm Z drop & ~7 mm shorter |X| on the raw Right
     hand while MARCUS_RIG bones are exact X-mirrors; documented in metadata.json for Wave 3.)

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
WRIST_CUT_X = 0.725
CUFF_INNER_X = 0.758


# ---------------------------------------------------------------------------
# 1. Texture-Driven Blender 5.3.1 Principled BSDF Materials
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
    uv_scale: float = 12.0,
    normal_strength: float = 0.85,
    metallic: float = 0.0,
    spec_ior: float = 0.38,
    sheen: float = 0.0,
    coat: float = 0.0,
    coat_rough: float = 0.36,
    ao_dark: float = 0.48,
    ao_dist: float = 0.018,
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> bpy.types.Material:
    mat, nt, bsdf, _ = cu._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1150, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-950, 0)
    mp.inputs["Scale"].default_value = (uv_scale, uv_scale, 1.0)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    # Albedo
    t_col = nt.nodes.new("ShaderNodeTexImage")
    t_col.location = (-680, 260)
    t_col.image = _load_image(f"{prefix}_albedo.png", "sRGB")
    nt.links.new(mp.outputs["Vector"], t_col.inputs["Vector"])

    # Subtle tint multiply
    mix_t = nt.nodes.new("ShaderNodeMix")
    mix_t.data_type = "RGBA"
    mix_t.blend_type = "MULTIPLY"
    mix_t.location = (-380, 260)
    mix_t.inputs["Factor"].default_value = 1.0
    mix_t.inputs["B"].default_value = (*tint, 1.0)
    nt.links.new(t_col.outputs["Color"], mix_t.inputs["A"])

    # Crevice AO darkening so knuckle valleys, finger webs, stitch grooves pop crisply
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

    # Roughness (clamped strictly >= 0.045 via MapRange)
    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.location = (-680, -40)
    t_rgh.image = _load_image(f"{prefix}_roughness.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], t_rgh.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (-320, -40)
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 1.0
    mr.inputs["To Min"].default_value = 0.045
    mr.inputs["To Max"].default_value = 0.99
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
    bsdf.inputs["Sheen Weight"].default_value = sheen
    bsdf.inputs["Sheen Roughness"].default_value = 0.62
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Coat Roughness"].default_value = max(0.045, coat_rough)
    return mat


def build_solid_pbr(
    name: str,
    linear_rgb: tuple[float, float, float],
    roughness: float,
    metallic: float = 0.0,
    spec_ior: float = 0.35,
) -> bpy.types.Material:
    mat, _nt, bsdf, _ = cu._new_material(name)
    bsdf.inputs["Base Color"].default_value = (*linear_rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = max(0.045, min(0.99, roughness))
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = spec_ior
    return mat


def build_glove_shell_material(name: str = "Mat_Glove_Shell") -> bpy.types.Material:
    """Unified glove shell shader blending TrekDry fabric, Clarino leather & palm grip via smooth
    vertex-color attributes (mask_fabric = R, mask_palm = G) with a crisp subtle seam groove."""
    mat, nt, bsdf, _ = cu._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1650, 0)

    def _tex_triple(prefix: str, uv_scale: float, tint: tuple[float, float, float], y_off: float):
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.location = (-1420, y_off)
        mp.inputs["Scale"].default_value = (uv_scale, uv_scale, 1.0)
        nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

        ta = nt.nodes.new("ShaderNodeTexImage")
        ta.location = (-1160, y_off + 140)
        ta.image = _load_image(f"{prefix}_albedo.png", "sRGB")
        nt.links.new(mp.outputs["Vector"], ta.inputs["Vector"])

        mt = nt.nodes.new("ShaderNodeMix")
        mt.data_type = "RGBA"
        mt.blend_type = "MULTIPLY"
        mt.location = (-900, y_off + 140)
        mt.inputs["Factor"].default_value = 1.0
        mt.inputs["B"].default_value = (*tint, 1.0)
        nt.links.new(ta.outputs["Color"], mt.inputs["A"])

        tr = nt.nodes.new("ShaderNodeTexImage")
        tr.location = (-1160, y_off - 40)
        tr.image = _load_image(f"{prefix}_roughness.png", "Non-Color")
        nt.links.new(mp.outputs["Vector"], tr.inputs["Vector"])

        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.location = (-1160, y_off - 240)
        tn.image = _load_image(f"{prefix}_normal.png", "Non-Color")
        nt.links.new(mp.outputs["Vector"], tn.inputs["Vector"])
        return mt.outputs["Result"], tr.outputs["Color"], tn.outputs["Color"]

    fab_c, fab_r, fab_n = _tex_triple("glove_fabric", 1.6, (0.58, 0.60, 0.59), 480)
    lea_c, lea_r, lea_n = _tex_triple("glove_leather", 1.8, (0.48, 0.49, 0.48), 0)
    plm_c, plm_r, plm_n = _tex_triple("glove_palm_grip", 2.2, (0.44, 0.45, 0.44), -480)

    # Read smooth panel masks from vertex color attribute "glove_masks" (R=fabric, G=palm; else leather)
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "glove_masks"
    attr.location = (-1160, 920)
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (-940, 920)
    nt.links.new(attr.outputs["Color"], sep.inputs["Color"])

    # Sharpen slightly into anti-aliased ~2.5 mm tailored seam curves (zero jagged quad steps!)
    def _sharp_mask(src_out, y_loc: float):
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.location = (-720, y_loc)
        mr.clamp = True
        mr.inputs["From Min"].default_value = 0.36
        mr.inputs["From Max"].default_value = 0.64
        mr.inputs["To Min"].default_value = 0.0
        mr.inputs["To Max"].default_value = 1.0
        mr.interpolation_type = "SMOOTHSTEP"
        nt.links.new(src_out, mr.inputs["Value"])
        return mr.outputs["Result"]

    mf = _sharp_mask(sep.outputs["Red"], 1040)
    mp_mask = _sharp_mask(sep.outputs["Green"], 820)

    # Helper to blend leather -> fabric -> palm for color, roughness, normal
    def _blend_chain(a_l, a_f, a_p, dtype: str, y_loc: float):
        m1 = nt.nodes.new("ShaderNodeMix")
        m1.data_type = dtype
        m1.location = (-420, y_loc)
        nt.links.new(mf, m1.inputs["Factor"])
        nt.links.new(a_l, m1.inputs["A"])
        nt.links.new(a_f, m1.inputs["B"])

        m2 = nt.nodes.new("ShaderNodeMix")
        m2.data_type = dtype
        m2.location = (-180, y_loc)
        nt.links.new(mp_mask, m2.inputs["Factor"])
        nt.links.new(m1.outputs["Result"], m2.inputs["A"])
        nt.links.new(a_p, m2.inputs["B"])
        return m2.outputs["Result"]

    c_mix = _blend_chain(lea_c, fab_c, plm_c, "RGBA", 420)
    r_mix = _blend_chain(lea_r, fab_r, plm_r, "FLOAT", 80)
    n_mix = _blend_chain(lea_n, fab_n, plm_n, "RGBA", -260)

    # Subtle dark seam groove exactly along the 0.5 transition of mf & mp_mask (tailored heat-welded border!)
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

    # Darken seam groove subtly (0.58x) + crevice AO
    seam_dark = nt.nodes.new("ShaderNodeMix")
    seam_dark.data_type = "RGBA"
    seam_dark.blend_type = "MULTIPLY"
    seam_dark.location = (60, 420)
    nt.links.new(sb_max.outputs["Value"], seam_dark.inputs["Factor"])
    nt.links.new(c_mix, seam_dark.inputs["A"])
    seam_dark.inputs["B"].default_value = (0.48, 0.48, 0.48, 1.0)

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.location = (60, 220)
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.017
    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.location = (260, 360)
    mix_ao.inputs["Factor"].default_value = 0.56
    nt.links.new(seam_dark.outputs["Result"], mix_ao.inputs["A"])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

    # Roughness strictly >= 0.045
    mr_r = nt.nodes.new("ShaderNodeMapRange")
    mr_r.location = (180, 60)
    mr_r.clamp = True
    mr_r.inputs["From Min"].default_value = 0.0
    mr_r.inputs["From Max"].default_value = 1.0
    mr_r.inputs["To Min"].default_value = 0.045
    mr_r.inputs["To Max"].default_value = 0.99
    nt.links.new(r_mix, mr_r.inputs["Value"])
    nt.links.new(mr_r.outputs["Result"], bsdf.inputs["Roughness"])

    # Tangent-space OpenGL +Y normal + subtle seam groove bump
    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.location = (40, -240)
    nrm.space = "TANGENT"
    nrm.inputs["Strength"].default_value = 1.06
    nt.links.new(n_mix, nrm.inputs["Color"])

    bump_s = nt.nodes.new("ShaderNodeBump")
    bump_s.location = (260, -240)
    bump_s.invert = True
    bump_s.inputs["Strength"].default_value = 0.42
    bump_s.inputs["Distance"].default_value = 0.0012
    nt.links.new(sb_max.outputs["Value"], bump_s.inputs["Height"])
    nt.links.new(nrm.outputs["Normal"], bump_s.inputs["Normal"])
    nt.links.new(bump_s.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.30
    bsdf.inputs["Sheen Weight"].default_value = 0.03
    bsdf.inputs["Sheen Roughness"].default_value = 0.62
    bsdf.inputs["Coat Weight"].default_value = 0.02
    bsdf.inputs["Coat Roughness"].default_value = 0.46
    return mat


def create_materials() -> dict[str, bpy.types.Material]:
    return {
        "shell": build_glove_shell_material("Mat_Glove_Shell"),
        "leather": build_textured_pbr(
            "Mat_Glove_Leather", "glove_leather",
            uv_scale=1.8, normal_strength=1.08, spec_ior=0.34, sheen=0.01, coat=0.03, coat_rough=0.46,
            ao_dark=0.56, ao_dist=0.016, tint=(0.48, 0.49, 0.48),
        ),
        "palm": build_textured_pbr(
            "Mat_Glove_PalmGrip", "glove_palm_grip",
            uv_scale=2.2, normal_strength=1.18, spec_ior=0.34, sheen=0.01, coat=0.02, coat_rough=0.48,
            ao_dark=0.58, ao_dist=0.016, tint=(0.44, 0.45, 0.44),
        ),
        "armor": build_textured_pbr(
            "Mat_Glove_KnuckleArmor", "glove_armor",
            uv_scale=2.4, normal_strength=0.85, metallic=0.04, spec_ior=0.42, coat=0.08, coat_rough=0.42,
            ao_dark=0.62, ao_dist=0.016, tint=(0.62, 0.62, 0.60),
        ),
        "tpr": build_textured_pbr(
            "Mat_Glove_TPR", "glove_tpr",
            uv_scale=2.2, normal_strength=0.92, metallic=0.0, spec_ior=0.30, coat=0.03, coat_rough=0.48,
            ao_dark=0.60, ao_dist=0.014, tint=(0.52, 0.53, 0.51),
        ),
        "velcro": build_solid_pbr("Mat_Glove_VelcroLoop", (0.011, 0.012, 0.011), roughness=0.94, spec_ior=0.14),
        "stitch": build_solid_pbr("Mat_Glove_Stitch", (0.032, 0.033, 0.031), roughness=0.82, spec_ior=0.20),
        "lining": build_solid_pbr("Mat_Glove_InnerLining", (0.008, 0.009, 0.009), roughness=0.90, spec_ior=0.16),
    }


# ---------------------------------------------------------------------------
# 2. Read-Only Extraction from base_body.blend
# ---------------------------------------------------------------------------

def load_base_hand_data() -> dict:
    """Open base_body.blend read-only, extract Left hand mesh snapshot + MARCUS_RIG bone dict."""
    bpy.ops.wm.open_mainfile(filepath=str(BASE_BODY_BLEND))
    body = bpy.data.objects["Marcus_BaseBody"]
    arm = bpy.data.objects["MARCUS_RIG"]
    mw = body.matrix_world.copy()
    arm_mw = arm.matrix_world.copy()

    # Record bone coords (both Left and Right for verification/metadata)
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

    # Build vertex group name map
    vg_names = [vg.name for vg in body.vertex_groups]

    # Raw world positions & weights for full left arm/hand X >= 0.70
    bm_full = bmesh.new()
    bm_full.from_mesh(body.data)
    bm_full.transform(mw)
    bm_full.verts.ensure_lookup_table()
    bm_full.faces.ensure_lookup_table()

    # Extract connected hand/wrist mesh starting from faces with all verts X >= 0.722 m
    seed_verts = {v.index for v in bm_full.verts if v.co.x >= 0.722}
    # Keep faces where ALL vertices are in seed_verts
    sel_faces = [f for f in bm_full.faces if all(v.index in seed_verts for v in f.verts)]
    # Connected component containing the fingertip (max X)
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

    # Vertex weights dict per new vertex
    weights: list[dict[str, float]] = []
    for old in used_v_indices:
        v_obj = body.data.vertices[old]
        wd = {}
        for g in v_obj.groups:
            if g.weight > 1e-4:
                wd[vg_names[g.group]] = float(g.weight)
        weights.append(wd)

    bm_full.free()

    # Also store raw right hand bounds for asymmetry documentation
    r_verts = [mw @ v.co for v in body.data.vertices if (mw @ v.co).x <= -0.725]
    r_wrist = [p for p in r_verts if -0.750 <= p.x <= -0.725]
    l_wrist = [p for p in verts_co if 0.725 <= p.x <= 0.750]
    asym_info = {
        "raw_left_wrist_z_range": [round(min(p.z for p in l_wrist), 5), round(max(p.z for p in l_wrist), 5)],
        "raw_right_wrist_z_range": [round(min(p.z for p in r_wrist), 5), round(max(p.z for p in r_wrist), 5)],
        "raw_left_max_x": round(max(p.x for p in verts_co), 5),
        "raw_right_min_x": round(min(p.x for p in r_verts), 5),
        "wrist_z_center_delta_mm": round(
            ((sum(p.z for p in l_wrist) / len(l_wrist)) - (sum(p.z for p in r_wrist) / len(r_wrist))) * 1000.0, 2
        ),
        "finger_length_delta_mm": round((max(p.x for p in verts_co) - abs(min(p.x for p in r_verts))) * 1000.0, 2),
        "note": (
            "Raw MPFB hm08 Marcus_BaseBody has ~12-16mm Z drop and ~7mm shorter |X| on the raw Right hand "
            "while MARCUS_RIG Left/Right bones are exact X-mirrors. Right glove is cleanly mirrored from Left "
            "so both gloves match MARCUS_RIG finger pivots 0.0mm centered with crisp symmetry."
        ),
    }

    return {
        "verts": verts_co,
        "faces": faces_idx,
        "weights": weights,
        "bones": bones,
        "asym_info": asym_info,
    }


# ---------------------------------------------------------------------------
# 3. Left Glove Core Shell (Tailored Offset + Closed Rolled Cuff)
# ---------------------------------------------------------------------------

def _dominant_bone(wdict: dict[str, float]) -> str:
    if not wdict:
        return "mixamorig:LeftHand"
    return max(wdict.items(), key=lambda kv: kv[1])[0]


def _smoothstep(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / max(1e-8, b - a)))
    return t * t * (3.0 - 2.0 * t)


def build_base_bvh(verts: list[Vector], faces: list[list[int]]) -> BVHTree:
    bm = bmesh.new()
    bv = [bm.verts.new(p) for p in verts]
    for f in faces:
        bm.faces.new([bv[i] for i in f])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    tree = BVHTree.FromBMesh(bm)
    bm.free()
    return tree


def _compute_finger_axis_frames(bones: dict[str, dict]) -> dict[str, dict]:
    """Compute local orthonormal frame (fwd, side, dorsal_up) for every Left phalanx."""
    frames: dict[str, dict] = {}
    for fname in ("Index", "Middle", "Ring", "Pinky", "Thumb"):
        for seg in (1, 2, 3):
            bn = f"mixamorig:LeftHand{fname}{seg}"
            b = bones[bn]
            h, t = b["head"], b["tail"]
            fwd = (t - h).normalized()
            if fname == "Thumb":
                # Thumb dorsal normal points outward-upward-forward (-Y, +Z roughly)
                up_ref = Vector((0.15, -0.35, 0.92)).normalized()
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


def create_glove_shell_left(
    data: dict,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, BVHTree]:
    """Build snug subdivided Left tactical glove shell with closed rolled/bound wrist cuff."""
    verts_raw: list[Vector] = data["verts"]
    faces_raw: list[list[int]] = data["faces"]
    weights_raw: list[dict[str, float]] = data["weights"]

    # Create temporary bmesh for smooth outward normals & cuff flattening
    bm = bmesh.new()
    bvs = [bm.verts.new(p.copy()) for p in verts_raw]
    for f in faces_raw:
        bm.faces.new([bvs[i] for i in f])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Record boundary loop (wrist opening)
    b_verts = [v for v in bm.verts if v.is_boundary]
    for v in b_verts:
        # Smoothly align wrist cuff edge flush onto vertical plane X = WRIST_CUT_X
        v.co.x = WRIST_CUT_X

    # Smooth 1 ring next to cuff slightly so transition from X=0.725 is clean & natural
    adj_ring = set()
    for v in b_verts:
        for e in v.link_edges:
            ov = e.other_vert(v)
            if not ov.is_boundary:
                adj_ring.add(ov)
    for v in adj_ring:
        if v.co.x < WRIST_CUT_X + 0.012:
            v.co.x = WRIST_CUT_X + 0.014

    bm.normal_update()

    # Build BVH of raw base hand for nearest-distance safety clamping in finger webs
    raw_bvh = build_base_bvh([v.co.copy() for v in bm.verts], [[v.index for v in f.verts] for f in bm.faces])

    # Apply anatomically tailored radial offset (never puffs fingers into mittens!)
    new_cos: list[Vector] = []
    for v in bm.verts:
        wd = weights_raw[v.index]
        dom = _dominant_bone(wd)
        x, y, z = v.co.x, v.co.y, v.co.z
        n = v.normal.normalized()

        # Default snug leather/fabric glove clearance
        if x <= 0.758:
            # Wrist cuff comfortably overlaps bare wrist / distal bloodied gauze
            off = 0.0033 + 0.0007 * (1.0 - _smoothstep(WRIST_CUT_X, 0.742, x))
        elif x <= 0.848 and "Thumb" not in dom:
            # Dorsal/palmar metacarpal shell
            off = 0.0028 + 0.0004 * max(0.0, n.z)
        else:
            # Finger / thumb phalanges — crisp snug glove fit (zero sausage puff!)
            off = 0.00215
            # Slight extra trim inside tight inter-digital web between Middle/Ring/Index/Pinky
            if x > 0.848 and x < 0.895 and abs(n.y) > 0.65:
                # Check distance to adjacent finger along +/-Y
                hit_loc, _hn, _hi, hit_d = raw_bvh.ray_cast(v.co + n * 0.0008, n, 0.012)
                if hit_loc is not None and hit_d < 0.0085:
                    off = min(off, max(0.0014, hit_d * 0.34))
            # Slightly prouder fingertip pad
            if x > 0.905 and n.x > 0.5:
                off = 0.00235

        # Keep cuff opening ring strictly planar at X = WRIST_CUT_X
        disp = n * off
        if v.is_boundary:
            disp.x = 0.0
        new_cos.append(v.co + disp)

    for v, nco in zip(bm.verts, new_cos):
        v.co = nco

    # Gentle tangential smoothing pass on wrist edge only
    cuff_b = [v for v in bm.verts if v.is_boundary]
    bmesh.ops.smooth_vert(bm, verts=cuff_b, factor=0.35, use_axis_x=False, use_axis_y=True, use_axis_z=True)
    for v in cuff_b:
        v.co.x = WRIST_CUT_X

    # Compute wrist cuff centroid for clean inward thickness roll + dark interior cap
    cuff_center = sum((v.co for v in cuff_b), Vector()) / max(1, len(cuff_b))

    # Build manifold closed rolled/bound cuff edge (zero non-manifold edges, real 3.5 mm thickness!)
    # Step A: Extrude slightly outward in X for rounded bound cuff lip
    def _extrude_boundary(cur_verts, transform_fn):
        b_edges = [e for e in bm.edges if e.is_boundary and all(vv in cur_verts for vv in e.verts)]
        res = bmesh.ops.extrude_edge_only(bm, edges=b_edges)
        new_v = [g for g in res["geom"] if isinstance(g, bmesh.types.BMVert)]
        for nv in new_v:
            nv.co = transform_fn(nv.co)
        return set(new_v)

    s0 = set(cuff_b)
    # Round binding lip around rim (+0.7 mm outward radial flare, -1.2 mm -X)
    def lip1(p: Vector) -> Vector:
        rad = Vector((0.0, p.y - cuff_center.y, p.z - cuff_center.z))
        rdir = rad.normalized() if rad.length > 1e-6 else Vector((0, 1, 0))
        return Vector((WRIST_CUT_X - 0.0012, p.y + rdir.y * 0.0007, p.z + rdir.z * 0.0007))

    def lip2(p: Vector) -> Vector:
        rad = Vector((0.0, p.y - cuff_center.y, p.z - cuff_center.z))
        rdir = rad.normalized() if rad.length > 1e-6 else Vector((0, 1, 0))
        return Vector((WRIST_CUT_X - 0.0022, p.y - rdir.y * 0.0008, p.z - rdir.z * 0.0008))

    def lip3(p: Vector) -> Vector:
        rad = Vector((0.0, p.y - cuff_center.y, p.z - cuff_center.z))
        rdir = rad.normalized() if rad.length > 1e-6 else Vector((0, 1, 0))
        return Vector((WRIST_CUT_X - 0.0012, p.y - rdir.y * 0.0033, p.z - rdir.z * 0.0033))

    def inner_sleeve(p: Vector) -> Vector:
        rad = Vector((0.0, p.y - cuff_center.y, p.z - cuff_center.z))
        rdir = rad.normalized() if rad.length > 1e-6 else Vector((0, 1, 0))
        return Vector((CUFF_INNER_X, cuff_center.y + rad.y * 0.80, cuff_center.z + rad.z * 0.80))

    s1 = _extrude_boundary(s0, lip1)
    s2 = _extrude_boundary(s1, lip2)
    s3 = _extrude_boundary(s2, lip3)
    s4 = _extrude_boundary(s3, inner_sleeve)

    # Close hidden inner wrist end with a clean quad/fan cap centered at CUFF_INNER_X
    inner_center = Vector((CUFF_INNER_X + 0.002, cuff_center.y, cuff_center.z))
    b_edges_inner = [e for e in bm.edges if e.is_boundary and all(vv in s4 for vv in e.verts)]
    cv = bm.verts.new(inner_center)
    for e in b_edges_inner:
        bm.faces.new((e.verts[0], e.verts[1], cv))

    # Tag only interior sleeve lining vs exterior Mat_Glove_Shell (slots: 0=shell, 1=lining)
    bm.normal_update()
    for f in bm.faces:
        if any(v in s3 or v in s4 or v is cv for v in f.verts):
            f.material_index = 1
        else:
            f.material_index = 0

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Marcus_Glove_L")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Marcus_Glove_L", mesh)
    col.objects.link(obj)
    obj.data.materials.append(mats["shell"])
    obj.data.materials.append(mats["lining"])

    # Transfer Left hand vertex groups from nearest original vertex
    vgs_created: dict[str, bpy.types.VertexGroup] = {}
    from mathutils.kdtree import KDTree
    kd = KDTree(len(verts_raw))
    for i, p in enumerate(verts_raw):
        kd.insert(p, i)
    kd.balance()
    for vi, v in enumerate(obj.data.vertices):
        _co, idx, _d = kd.find(v.co)
        wd = weights_raw[idx]
        top = sorted(wd.items(), key=lambda kv: -kv[1])[:4]
        tot = sum(w for _, w in top)
        if tot > 1e-6:
            for gn, gw in top:
                if gn not in vgs_created:
                    vgs_created[gn] = obj.vertex_groups.new(name=gn)
                vgs_created[gn].add([vi], gw / tot, "REPLACE")

    # Apply Catmull-Clark Subsurf level 1 FIRST for silky-smooth organic hand/finger silhouettes
    sub = obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    sub.boundary_smooth = "PRESERVE_CORNERS"
    cu._activate_single(obj)
    bpy.ops.object.modifier_apply(modifier=sub.name)

    # Compute razor-smooth analytical panel mask vertex color ("glove_masks": R=fabric, G=palm, else leather)
    # ZERO quad stair-steps at FPP distance!
    vcol = obj.data.color_attributes.new(name="glove_masks", type="FLOAT_COLOR", domain="POINT")
    bones = data["bones"]
    th2_h = bones["mixamorig:LeftHandThumb2"]["head"]
    th3_t = bones["mixamorig:LeftHandThumb3"]["tail"]
    th_dir = (th3_t - th2_h).normalized()
    th_len = (th3_t - th2_h).length

    for vi, v in enumerate(obj.data.vertices):
        p = v.co
        n = v.normal.normalized()
        x, y, z = p.x, p.y, p.z

        # Smooth distal fingertip Clarino leather cap factor (0=tip leather, 1=finger back fabric)
        tip_keep = 1.0
        if y < -0.024:
            # Index
            tip_keep *= 1.0 - _smoothstep(0.903, 0.913, x)
        elif -0.024 <= y <= 0.004:
            # Middle
            tip_keep *= 1.0 - _smoothstep(0.920, 0.930, x)
        elif 0.004 < y <= 0.029:
            # Ring
            tip_keep *= 1.0 - _smoothstep(0.909, 0.919, x)
        else:
            # Pinky
            tip_keep *= 1.0 - _smoothstep(0.882, 0.891, x)
        # Thumb bone-axis cap + leather wrap across entire thumb distal half (zero diagonal zig-zag!)
        thumb_proj = (p - th2_h).dot(th_dir) / max(1e-6, th_len)
        thumb_zone = _smoothstep(-0.032, -0.056, y) * (1.0 - _smoothstep(0.865, 0.885, x))
        thumb_tip_keep = 1.0 - _smoothstep(0.10, 0.28, thumb_proj) * thumb_zone
        # Smooth cuff lip leather collar factor (0=leather rim, 1=fabric beyond X=0.733)
        cuff_keep = _smoothstep(0.730, 0.736, x)
        # Dorsal-vs-lateral smooth transition (wraps cleanly around curved hand flanks!)
        dorsal_keep = _smoothstep(0.10, 0.42, n.z)
        # Keep proximal palm-back flank clean (no sawtooth up wrist!)
        palm_m = _smoothstep(-0.06, -0.34, n.z) * cuff_keep * (1.0 - thumb_zone * _smoothstep(0.35, 0.65, thumb_proj))
        # On thumb distal & lateral fingertips, blend straight to leather
        fab_m = dorsal_keep * cuff_keep * tip_keep * thumb_tip_keep * (1.0 - palm_m)
        fab_m = max(0.0, min(1.0, fab_m))
        palm_m = max(0.0, min(1.0, palm_m * tip_keep))
        vcol.data[vi].color = (fab_m, palm_m, 0.0, 1.0)

    # Clean smooth shading + unwrap
    for p in obj.data.polygons:
        p.use_smooth = True
    cu.unwrap_and_normalize_uv(obj, target_texel_density=6.5, angle_limit_deg=60.0, island_margin=0.015)

    # Build BVH of subdivided glove shell for exact zero-gap conformant armor/pad placement!
    shell_bvh = cu.build_bvh_from_object(obj, evaluated=True)
    return obj, shell_bvh


# ---------------------------------------------------------------------------
# 4. Raycast-Conformed Surface Solid Builder Helper
# ---------------------------------------------------------------------------

def _raycast_dorsal(bvh: BVHTree, x: float, y: float, z_start: float = 1.65) -> tuple[Vector, Vector] | tuple[None, None]:
    loc, nrm, _idx, _d = bvh.ray_cast(Vector((x, y, z_start)), Vector((0.0, 0.0, -1.0)), 0.30)
    return loc, nrm


def _raycast_palmar(bvh: BVHTree, x: float, y: float, z_start: float = 1.38) -> tuple[Vector, Vector] | tuple[None, None]:
    loc, nrm, _idx, _d = bvh.ray_cast(Vector((x, y, z_start)), Vector((0.0, 0.0, 1.0)), 0.30)
    return loc, nrm


def _build_conformed_grid_solid(
    name: str,
    top_pts: list[list[Vector]],
    bot_pts: list[list[Vector]],
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    uv_td: float = 8.0,
    smooth_angle_deg: float = 42.0,
    weighted_normal: bool = True,
) -> bpy.types.Object:
    """Create a closed manifold pure-quad solid between two matched (NU x NV) surface grids."""
    nu = len(top_pts)
    nv = len(top_pts[0])
    bm = bmesh.new()
    tv = [[bm.verts.new(top_pts[i][j]) for j in range(nv)] for i in range(nu)]
    bv = [[bm.verts.new(bot_pts[i][j]) for j in range(nv)] for i in range(nu)]

    for i in range(nu - 1):
        for j in range(nv - 1):
            # Top & bottom faces
            bm.faces.new((tv[i][j], tv[i + 1][j], tv[i + 1][j + 1], tv[i][j + 1]))
            bm.faces.new((bv[i][j], bv[i][j + 1], bv[i + 1][j + 1], bv[i + 1][j]))
    # Perimeter side walls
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


# ---------------------------------------------------------------------------
# 5. Hard Molded Knuckle Armor Bar + Stitched Leather Collar
# ---------------------------------------------------------------------------

def create_knuckle_armor_left(
    shell_bvh: BVHTree,
    bones: dict[str, dict],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, bpy.types.Object, list[Vector]]:
    """Sculpted 4-dome Oakley/Mechanix hard knuckle polymer shell + stitched anchor collar."""
    knuckles = [
        bones["mixamorig:LeftHandIndex1"]["head"],
        bones["mixamorig:LeftHandMiddle1"]["head"],
        bones["mixamorig:LeftHandRing1"]["head"],
        bones["mixamorig:LeftHandPinky1"]["head"],
    ]
    # Sort by Y ascending (Index -0.0346 -> Pinky +0.0377)
    knuckles.sort(key=lambda p: p.y)
    ky_list = [k.y for k in knuckles]
    kx_list = [k.x for k in knuckles]

    def _mcp_x_at_y(y: float) -> float:
        # Smooth piecewise linear interpolation of the curved knuckle arc
        if y <= ky_list[0]:
            return kx_list[0] - 0.0025
        if y >= ky_list[-1]:
            return kx_list[-1] - 0.0030
        for a in range(len(ky_list) - 1):
            if ky_list[a] <= y <= ky_list[a + 1]:
                t = (y - ky_list[a]) / max(1e-6, ky_list[a + 1] - ky_list[a])
                return kx_list[a] + (kx_list[a + 1] - kx_list[a]) * t
        return sum(kx_list) / 4.0

    y_min = ky_list[0] - 0.0084   # stays cleanly on dorsal Index knuckle (no edge fall-off)
    y_max = ky_list[-1] + 0.0058  # stays cleanly on dorsal Pinky knuckle
    nu = 36  # across Y
    nv = 18  # across X (proximal -> distal)

    half_len_x = 0.0175  # ~35 mm front-to-back tactical knuckle guard span
    dome_heights = [0.0082, 0.0096, 0.0092, 0.0076]  # Index, Middle, Ring, Pinky

    top_pts: list[list[Vector]] = []
    bot_pts: list[list[Vector]] = []
    collar_ring: list[Vector] = []

    for i in range(nu):
        u = i / (nu - 1)
        y = y_min + (y_max - y_min) * u
        cx = _mcp_x_at_y(y) - 0.0055  # centered just proximal of MCP line like real Oakley SI armor
        # Gently taper X span at pinky & index lateral wings
        wing_taper = 0.78 + 0.22 * math.sin(u * math.pi) ** 0.5
        row_t: list[Vector] = []
        row_b: list[Vector] = []

        # Knuckle dome envelope along Y (4 anatomical rounded-trapezoidal knuckles)
        dome_h = 0.0
        for ky, dh in zip(ky_list, dome_heights):
            dy = (y - ky) / 0.0112
            val = math.exp(- (abs(dy) ** 2.6))
            dome_h = max(dome_h, dh * val)
        # Bridge connecting the 4 domes into one solid molded bar
        bridge_h = 0.0052 * (math.sin(u * math.pi) ** 0.35)
        lateral_env = _smoothstep(0.0, 0.14, u) * (1.0 - _smoothstep(0.86, 1.0, u))

        for j in range(nv):
            v = j / (nv - 1)
            lx = (v - 0.5) * 2.0 * half_len_x * wing_taper
            x = cx + lx

            # Longitudinal arch profile (beveled proximal & distal edges, proud crest mid-bar)
            v_env = _smoothstep(0.0, 0.22, v) * (1.0 - _smoothstep(0.76, 1.0, v))
            # Crisp faceted bevel shoulder + subtle twin recessed dorsal contour grooves
            facet = math.sin(v * math.pi) ** 0.60
            # Subtle twin tactical vent/contour flutes across middle bridge
            groove = 0.0009 * math.exp(-((v - 0.28) / 0.055) ** 2) + 0.0009 * math.exp(-((v - 0.72) / 0.055) ** 2)
            # Valleys between adjacent knuckle domes
            valley = 0.0
            for a in range(3):
                ym = 0.5 * (ky_list[a] + ky_list[a + 1])
                valley = max(valley, 0.0014 * math.exp(-((y - ym) / 0.0040) ** 2))

            base_elev = 0.0014 + (max(bridge_h, dome_h) * v_env * facet * lateral_env)
            # Subtle chamfer bevel lip along front & rear rim
            lip = 0.0013 * lateral_env * _smoothstep(0.0, 0.12, v) * (1.0 - _smoothstep(0.88, 1.0, v))
            h = max(0.0011, base_elev + lip - groove * lateral_env * 0.7 - valley * v_env * 0.75)

            loc, nrm = _raycast_dorsal(shell_bvh, x, y)
            if loc is None:
                # fallback nearest
                loc, nrm, _idx, _d = shell_bvh.find_nearest(Vector((x, y, 1.535)))
            up = nrm.normalized()
            # Keep extrusion strongly +Z biased so adjacent curved knuckle rows never fold/pinch
            up = (up * 0.22 + Vector((0.0, 0.0, 0.78))).normalized()
            row_t.append(loc + up * h)
            row_b.append(loc - up * 0.0016)  # seated -1.6 mm cleanly inside glove back (zero floating!)
        top_pts.append(row_t)
        bot_pts.append(row_b)

    # One gentle interior smoothing pass removes any faceted micro-kinks while keeping crisp 4 domes
    for _ in range(2):
        sm = [[p.copy() for p in row] for row in top_pts]
        for i in range(1, nu - 1):
            for j in range(1, nv - 1):
                sm[i][j] = (top_pts[i][j] * 0.52 + (top_pts[i - 1][j] + top_pts[i + 1][j] + top_pts[i][j - 1] + top_pts[i][j + 1]) * 0.12)
        top_pts = sm

    armor_obj = _build_conformed_grid_solid(
        "Glove_KnuckleGuard_L", top_pts, bot_pts, mats["armor"], col,
        uv_td=8.5, smooth_angle_deg=44.0, weighted_normal=True,
    )

    # Subtle rounded stitched leather anchor collar wrapping cleanly OUTSIDE armor perimeter
    perim_pts: list[Vector] = []
    perim_nrms: list[Vector] = []
    raw_loop = (
        [top_pts[i][0] for i in range(0, nu, 2)]
        + [top_pts[nu - 1][j] for j in range(1, nv - 1, 2)]
        + [top_pts[i][nv - 1] for i in range(nu - 1, -1, -2)]
        + [top_pts[0][j] for j in range(nv - 2, 0, -2)]
    )
    mid_c = sum(raw_loop, Vector()) / len(raw_loop)
    for p in raw_loop:
        out_dir = Vector((p.x - mid_c.x, p.y - mid_c.y, 0.0))
        if out_dir.length > 1e-6:
            out_dir.normalize()
        q = p + out_dir * 0.0028
        loc, nrm = _raycast_dorsal(shell_bvh, q.x, q.y)
        if loc is None:
            loc, nrm, _, _ = shell_bvh.find_nearest(q)
        perim_pts.append(loc + nrm.normalized() * 0.0005)
        perim_nrms.append(nrm.normalized())

    # Closed chamfered 8-vertex ring loft (ZERO end-caps, ZERO duplicate endpoints, 0 non-manifold!)
    n_p = len(perim_pts)
    hw, ht = 0.0026, 0.0014
    ch = min(hw, ht) * 0.34
    prof = [
        (-hw + ch, -ht), (hw - ch, -ht),
        (hw, -ht + ch), (hw, ht - ch),
        (hw - ch, ht), (-hw + ch, ht),
        (-hw, ht - ch), (-hw, -ht + ch),
    ]
    bm_c = bmesh.new()
    rings_c = []
    for i in range(n_p):
        p_prev = perim_pts[(i - 1) % n_p]
        p_cur = perim_pts[i]
        p_next = perim_pts[(i + 1) % n_p]
        t = (p_next - p_prev)
        t = t.normalized() if t.length > 1e-6 else Vector((0.0, 1.0, 0.0))
        n = perim_nrms[i]
        side = t.cross(n)
        side = side.normalized() if side.length > 1e-6 else Vector((1.0, 0.0, 0.0))
        n_orth = side.cross(t).normalized()
        rings_c.append([bm_c.verts.new(p_cur + side * u + n_orth * v) for (u, v) in prof])
    np_prof = len(prof)
    for i in range(n_p):
        r0 = rings_c[i]
        r1 = rings_c[(i + 1) % n_p]
        for k in range(np_prof):
            nk = (k + 1) % np_prof
            bm_c.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
    bmesh.ops.recalc_face_normals(bm_c, faces=bm_c.faces)
    cm = bpy.data.meshes.new("Glove_KnuckleCollar_L")
    bm_c.to_mesh(cm)
    bm_c.free()
    collar_obj = bpy.data.objects.new("Glove_KnuckleCollar_L", cm)
    col.objects.link(collar_obj)
    collar_obj.data.materials.append(mats["leather"])
    cu.apply_smooth_by_angle(collar_obj, angle_deg=45.0, weighted_normal=False)
    cu.unwrap_and_normalize_uv(collar_obj, target_texel_density=8.0)

    # Outer stitch line along collar perimeter (closed polyline)
    stitch_pts = [p + n * 0.0014 for p, n in zip(perim_pts, perim_nrms)]
    stitch_pts.append(stitch_pts[0])
    return armor_obj, collar_obj, stitch_pts


# ---------------------------------------------------------------------------
# 6. Articulated Finger & Thumb Dorsal Armor Pods + Pleats
# ---------------------------------------------------------------------------

def _build_curved_finger_pad(
    name: str,
    shell_bvh: BVHTree,
    frame: dict,
    t0: float,
    t1: float,
    ang_half_deg: float,
    thick_max: float,
    ribs: int,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Build a curved multi-ribbed dorsal armor pod conformed radially onto a finger phalanx."""
    h, fwd, side, up = frame["head"], frame["fwd"], frame["side"], frame["up"]
    length = frame["length"]
    nu = 10  # across arc angle
    nv = max(8, ribs * 6)  # along bone axis

    top_pts: list[list[Vector]] = []
    bot_pts: list[list[Vector]] = []
    for i in range(nu):
        u = i / (nu - 1)
        ang = math.radians(-ang_half_deg + 2.0 * ang_half_deg * u)
        rad_dir = (up * math.cos(ang) + side * math.sin(ang)).normalized()
        u_env = _smoothstep(0.0, 0.22, u) * (1.0 - _smoothstep(0.78, 1.0, u))
        row_t: list[Vector] = []
        row_b: list[Vector] = []
        for j in range(nv):
            v = j / (nv - 1)
            t_cur = t0 + (t1 - t0) * v
            base_pt = h + fwd * (t_cur * length)
            # Raycast OUTWARD from bone center -> hits inner surface? No, cast INWARD from outside!
            loc, nrm, _idx, _d = shell_bvh.ray_cast(base_pt + rad_dir * 0.032, -rad_dir, 0.040)
            if loc is None:
                loc, nrm, _idx, _d = shell_bvh.find_nearest(base_pt + rad_dir * 0.011)
            n = nrm.normalized()
            v_env = _smoothstep(0.0, 0.16, v) * (1.0 - _smoothstep(0.84, 1.0, v))
            # Crisp accordion/armor rib waves
            if ribs > 1:
                rib_phase = (v * ribs) % 1.0
                rib_prof = 0.42 + 0.58 * (math.sin(rib_phase * math.pi) ** 0.55)
            else:
                rib_prof = math.sin(v * math.pi) ** 0.50
            thick = 0.0005 + thick_max * u_env * v_env * rib_prof
            row_t.append(loc + n * thick)
            row_b.append(loc - n * 0.0008)
        top_pts.append(row_t)
        bot_pts.append(row_b)

    return _build_conformed_grid_solid(
        name, top_pts, bot_pts, mat, col, uv_td=9.0, smooth_angle_deg=38.0, weighted_normal=True
    )


def create_finger_guards_left(
    shell_bvh: BVHTree,
    bones: dict[str, dict],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, list[bpy.types.Object]]:
    """Articulated dorsal TPR armor pods/pleats on Index/Middle/Ring/Pinky/Thumb + Thumb crotch."""
    frames = _compute_finger_axis_frames(bones)
    parts: list[bpy.types.Object] = []

    finger_specs = [
        # (name, phalanx, t0, t1, half_deg, thick, ribs, mat_key)
        ("Index", 1, 0.28, 0.88, 50.0, 0.0026, 3, "tpr"),
        ("Index", 2, 0.16, 0.82, 46.0, 0.0020, 2, "tpr"),
        ("Middle", 1, 0.30, 0.88, 50.0, 0.0028, 3, "tpr"),
        ("Middle", 2, 0.16, 0.82, 46.0, 0.0021, 2, "tpr"),
        ("Ring", 1, 0.28, 0.88, 50.0, 0.0026, 3, "tpr"),
        ("Ring", 2, 0.16, 0.82, 46.0, 0.0020, 2, "tpr"),
        ("Pinky", 1, 0.26, 0.86, 48.0, 0.0023, 2, "tpr"),
        ("Pinky", 2, 0.14, 0.80, 44.0, 0.0018, 2, "tpr"),
        # Thumb sleek rounded dorsal pad on proximal-distal joint ONLY (no side-sticking flap!)
        ("Thumb", 2, 0.18, 0.72, 40.0, 0.0018, 2, "tpr"),
    ]
    for fn, seg, t0, t1, hdeg, thk, ribs, mkey in finger_specs:
        pad = _build_curved_finger_pad(
            f"Glove_FingerPad_{fn}{seg}_L",
            shell_bvh,
            frames[f"{fn}{seg}"],
            t0, t1, hdeg, thk, ribs,
            mats[mkey], col,
        )
        parts.append(pad)

    # Reinforced thumb-index saddle patch extracted cleanly around the concave web
    # using smooth ellipsoidal distance + 8-pass boundary Laplacian smoothing constrained to shell_bvh!
    glove_obj = bpy.data.objects["Marcus_Glove_L"]
    bm_s = bmesh.new()
    bm_s.from_mesh(glove_obj.data)
    bm_s.verts.ensure_lookup_table()
    bm_s.faces.ensure_lookup_table()
    saddle_cen = Vector((0.824, -0.044, 1.514))
    sel_faces = []
    for f in bm_s.faces:
        c = f.calc_center_median()
        if f.material_index == 1:
            continue  # skip inner wrist lining
        # Smooth ellipsoid around thumb-index web saddle
        dx = (c.x - saddle_cen.x) / 0.029
        dy = (c.y - saddle_cen.y) / 0.020
        dz = (c.z - saddle_cen.z) / 0.024
        if (dx * dx + dy * dy + dz * dz) <= 1.0 and f.normal.y < 0.25:
            sel_faces.append(f)

    # Keep strictly the largest edge-connected component
    sel_set = set(sel_faces)
    visited_c = set()
    best_comp = []
    for sf in sel_faces:
        if sf in visited_c:
            continue
        comp = []
        q = [sf]
        visited_c.add(sf)
        while q:
            cf = q.pop()
            comp.append(cf)
            for e in cf.edges:
                for nf in e.link_faces:
                    if nf in sel_set and nf not in visited_c:
                        visited_c.add(nf)
                        q.append(nf)
        if len(comp) > len(best_comp):
            best_comp = comp
    sel_faces = best_comp

    keep_v = {v.index for f in sel_faces for v in f.verts}
    bm_out = bmesh.new()
    vmap = {}
    for vi in sorted(keep_v):
        v_src = bm_s.verts[vi]
        vmap[vi] = bm_out.verts.new(v_src.co.copy())
    for f in sel_faces:
        try:
            bm_out.faces.new([vmap[v.index] for v in f.verts])
        except ValueError:
            pass
    bm_s.free()

    # Smooth boundary loop + interior 8 passes strictly hugging shell_bvh (eliminates ALL 90-deg quad notches!)
    b_vs = [v for v in bm_out.verts if v.is_boundary]
    for _ in range(8):
        bmesh.ops.smooth_vert(bm_out, verts=b_vs, factor=0.55, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        for v in b_vs:
            loc, _nrm, _idx, _d = shell_bvh.find_nearest(v.co)
            if loc is not None:
                v.co = loc
    bmesh.ops.smooth_vert(bm_out, verts=list(bm_out.verts), factor=0.25, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    # Apply subtle rounded dome thickness (0.35 mm tapered rim -> 0.85 mm center) before inward solidify!
    b_set = set(b_vs)
    for v in bm_out.verts:
        loc, nrm, _idx, _d = shell_bvh.find_nearest(v.co)
        if loc is not None:
            lift = 0.00035 if v in b_set else 0.00080
            v.co = loc + nrm.normalized() * lift

    # Solidify cleanly inward -0.9 mm into glove shell (closed manifold, 0 nm!)
    bmesh.ops.recalc_face_normals(bm_out, faces=bm_out.faces)
    res_ext = bmesh.ops.extrude_face_region(bm_out, geom=list(bm_out.faces))
    inner_verts = [g for g in res_ext["geom"] if isinstance(g, bmesh.types.BMVert)]
    for v in inner_verts:
        loc, nrm, _idx, _d = shell_bvh.find_nearest(v.co)
        if loc is not None:
            v.co = loc - nrm.normalized() * 0.00095
    bmesh.ops.recalc_face_normals(bm_out, faces=bm_out.faces)
    cmesh = bpy.data.meshes.new("Glove_ThumbCrotch_L")
    bm_out.to_mesh(cmesh)
    bm_out.free()
    crotch_obj = bpy.data.objects.new("Glove_ThumbCrotch_L", cmesh)
    col.objects.link(crotch_obj)
    crotch_obj.data.materials.append(mats["leather"])
    # 1x Catmull-Clark Subsurf makes outer curve razor-smooth!
    sub_c = crotch_obj.modifiers.new("Subsurf", "SUBSURF")
    sub_c.levels = 1
    sub_c.render_levels = 1
    cu._activate_single(crotch_obj)
    bpy.ops.object.modifier_apply(modifier=sub_c.name)
    for p in crotch_obj.data.polygons:
        p.use_smooth = True
    cu.unwrap_and_normalize_uv(crotch_obj, target_texel_density=8.0)

    joined = cu.join_objects(parts, "Glove_FingerGuards_L")
    cu.apply_smooth_by_angle(joined, angle_deg=42.0, weighted_normal=True)
    return joined, [crotch_obj]


# ---------------------------------------------------------------------------
# 7. Reinforced Palm Overlay, Contoured Cushions & Stitching
# ---------------------------------------------------------------------------

def create_palm_pads_left(
    shell_bvh: BVHTree,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, list[list[Vector]]]:
    """Contoured palm leather overlay + sculpted thenar & hypothenar ergonomic cushion pads."""
    stitch_loops: list[list[Vector]] = []

    def _palmar_oval_pad(
        name: str,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        thick: float,
        nu: int = 16,
        nv: int = 14,
        power: float = 2.6,
        bevel_band: float = 0.22,
        tilt_y: float = 0.0,
        mat_key: str = "palm",
        record_stitch: bool = False,
    ) -> bpy.types.Object:
        top_pts: list[list[Vector]] = []
        bot_pts: list[list[Vector]] = []
        cx = 0.5 * (x_range[0] + x_range[1])
        rx = 0.5 * (x_range[1] - x_range[0])
        cy = 0.5 * (y_range[0] + y_range[1])
        ry = 0.5 * (y_range[1] - y_range[0])
        for i in range(nu):
            u = (i / (nu - 1)) * 2.0 - 1.0  # -1..+1 along Y
            row_t, row_b = [], []
            for j in range(nv):
                v = (j / (nv - 1)) * 2.0 - 1.0  # -1..+1 along X
                # Elliptical disk mapping (zero collinear corners, clean isotropic quads!)
                # Blend subtly toward soft rounded-rect via power for tactical ergonomic outline
                blend = min(1.0, max(0.0, (power - 2.0) * 0.35))
                ex = v * math.sqrt(max(0.0, 1.0 - 0.5 * u * u))
                ey = u * math.sqrt(max(0.0, 1.0 - 0.5 * v * v))
                vv = ex * (1.0 - blend * 0.35) + v * (blend * 0.35)
                uu = ey * (1.0 - blend * 0.35) + u * (blend * 0.35)
                x = cx + vv * rx
                y = cy + uu * ry + vv * tilt_y
                loc, nrm = _raycast_palmar(shell_bvh, x, y)
                if loc is None:
                    loc, nrm, _, _ = shell_bvh.find_nearest(Vector((x, y, 1.495)))
                n = nrm.normalized()
                # Soft anatomical pillow dome fading to crisp 0.7 mm lip at rim (never zero-area!)
                r_norm = min(1.0, math.sqrt(ex * ex + ey * ey))
                dist_edge = max(0.0, 1.0 - r_norm)
                prof = _smoothstep(0.0, bevel_band, dist_edge) ** 0.72
                th = 0.0007 + thick * prof
                row_t.append(loc + n * th)
                row_b.append(loc - n * 0.0012)
            top_pts.append(row_t)
            bot_pts.append(row_b)

        if record_stitch:
            loop = (
                [top_pts[i][0] for i in range(0, nu, 2)]
                + [top_pts[nu - 1][j] for j in range(1, nv - 1, 2)]
                + [top_pts[i][nv - 1] for i in range(nu - 1, -1, -2)]
                + [top_pts[0][j] for j in range(nv - 2, 0, -2)]
            )
            loop.append(loop[0])
            stitch_loops.append([p + Vector((0.0, 0.0, -0.0004)) for p in loop])

        return _build_conformed_grid_solid(
            name, top_pts, bot_pts, mats[mat_key], col, uv_td=8.5, smooth_angle_deg=52.0, weighted_normal=False
        )

    # Main reinforced palm grip patch
    palm_main = _palmar_oval_pad(
        "Glove_PalmMain_L", (0.774, 0.852), (-0.022, 0.036),
        thick=0.0013, nu=18, nv=16, power=3.0, bevel_band=0.18, mat_key="palm", record_stitch=True,
    )
    # Thenar (thumb base) ergonomic impact cushion (clean subtle cushion, no oval stitch ring crossing palm)
    pad_thenar = _palmar_oval_pad(
        "Glove_PalmThenar_L", (0.772, 0.816), (-0.034, -0.004),
        thick=0.0018, nu=12, nv=12, power=2.4, bevel_band=0.40, tilt_y=-0.005, mat_key="leather", record_stitch=False,
    )
    # Hypothenar (ulnar pinky-heel) cushion pad
    pad_hypo = _palmar_oval_pad(
        "Glove_PalmHypothenar_L", (0.768, 0.822), (0.011, 0.038),
        thick=0.0019, nu=12, nv=12, power=2.4, bevel_band=0.40, tilt_y=0.003, mat_key="leather", record_stitch=False,
    )
    # MCP palmar grip strip beneath the 4 finger roots
    pad_mcp = _palmar_oval_pad(
        "Glove_PalmMCP_L", (0.831, 0.854), (-0.032, 0.038),
        thick=0.0016, nu=16, nv=8, power=3.2, bevel_band=0.28, mat_key="palm", record_stitch=False,
    )

    joined = cu.join_objects([palm_main, pad_thenar, pad_hypo, pad_mcp], "Glove_PalmPads_L")
    for p in joined.data.polygons:
        p.use_smooth = True
    return joined, stitch_loops


# ---------------------------------------------------------------------------
# 8. Wrist Closure Tab, Cuff Collar & Palmar Pull Loop
# ---------------------------------------------------------------------------

def create_wrist_strap_left(
    shell_bvh: BVHTree,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, list[list[Vector]]]:
    """Wrist collar band + beveled overlapping dorsal TPR/Velcro closure tab + pull loop."""
    stitch_loops: list[list[Vector]] = []

    # Measure wrist centerline around X = 0.742 m
    samples = []
    for k in range(36):
        ang = 2.0 * math.pi * k / 36.0
        ry = math.cos(ang)
        rz = math.sin(ang)
        origin = Vector((0.742, 0.008 + ry * 0.06, 1.522 + rz * 0.06))
        d = Vector((0.0, -ry, -rz)).normalized()
        loc, nrm, _idx, _d = shell_bvh.ray_cast(origin, d, 0.09)
        if loc is not None:
            samples.append((ang, loc, nrm.normalized()))
    cx_y = sum(p.y for _, p, _ in samples) / len(samples)
    cx_z = sum(p.z for _, p, _ in samples) / len(samples)

    # 1. Closed wrap-around wrist cuff collar ring (X = 0.728..0.758, 30 mm wide)
    n_ang = 40
    n_x = 6
    x0, x1 = 0.728, 0.758
    bm = bmesh.new()
    outer_r: list[list[bmesh.types.BMVert]] = []
    inner_r: list[list[bmesh.types.BMVert]] = []
    for i in range(n_ang):
        ang = 2.0 * math.pi * i / n_ang
        ry, rz = math.cos(ang), math.sin(ang)
        ro, ri = [], []
        for j in range(n_x):
            v = j / (n_x - 1)
            x = x0 + (x1 - x0) * v
            origin = Vector((x, cx_y + ry * 0.065, cx_z + rz * 0.065))
            d = Vector((0.0, -ry, -rz)).normalized()
            loc, nrm, _idx, _d = shell_bvh.ray_cast(origin, d, 0.09)
            if loc is None:
                loc, nrm, _, _ = shell_bvh.find_nearest(Vector((x, cx_y + ry * 0.025, cx_z + rz * 0.022)))
            n = nrm.normalized()
            edge_bevel = _smoothstep(0.0, 0.22, v) * (1.0 - _smoothstep(0.78, 1.0, v))
            ro.append(bm.verts.new(loc + n * (0.0008 + 0.0014 * edge_bevel)))
            ri.append(bm.verts.new(loc - n * 0.0010))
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
    cmesh = bpy.data.meshes.new("Glove_WristCollar_L")
    bm.to_mesh(cmesh)
    bm.free()
    collar_obj = bpy.data.objects.new("Glove_WristCollar_L", cmesh)
    col.objects.link(collar_obj)
    collar_obj.data.materials.append(mats["leather"])
    cu.apply_smooth_by_angle(collar_obj, angle_deg=42.0, weighted_normal=True)
    cu.unwrap_and_normalize_uv(collar_obj, target_texel_density=8.0)

    # 2. Recessed Velcro loop patch on dorsal-radial wrist (visible at strap edge)
    def _wrist_arc_patch(
        name: str,
        x_span: tuple[float, float],
        ang_deg_span: tuple[float, float],
        thick_fn,
        mat: bpy.types.Material,
        nu: int = 24,
        nv: int = 10,
        base_lift: float = 0.0018,
    ) -> tuple[bpy.types.Object, list[Vector]]:
        tp, bp = [], []
        for i in range(nu):
            u = i / (nu - 1)
            ang = math.radians(ang_deg_span[0] + (ang_deg_span[1] - ang_deg_span[0]) * u)
            ry, rz = math.cos(ang), math.sin(ang)
            rt, rb = [], []
            # Taper width subtly at free pull-tab tip (u -> 1)
            taper = 1.0 - 0.16 * (_smoothstep(0.76, 1.0, u))
            xm = 0.5 * (x_span[0] + x_span[1])
            xh = 0.5 * (x_span[1] - x_span[0]) * taper
            for j in range(nv):
                v = j / (nv - 1)
                x = xm + (v * 2.0 - 1.0) * xh
                origin = Vector((x, cx_y + ry * 0.068, cx_z + rz * 0.068))
                d = Vector((0.0, -ry, -rz)).normalized()
                loc, nrm, _idx, _d = shell_bvh.ray_cast(origin, d, 0.095)
                if loc is None:
                    loc, nrm, _, _ = shell_bvh.find_nearest(Vector((x, cx_y + ry * 0.025, cx_z + rz * 0.022)))
                n = nrm.normalized()
                th = thick_fn(u, v)
                rt.append(loc + n * (base_lift + th))
                rb.append(loc + n * (base_lift - 0.0008))
            tp.append(rt)
            bp.append(rb)
        obj = _build_conformed_grid_solid(name, tp, bp, mat, col, uv_td=9.0, smooth_angle_deg=34.0, weighted_normal=True)
        loop = (
            [tp[i][0] for i in range(0, nu, 2)]
            + [tp[nu - 1][j] for j in range(1, nv - 1, 2)]
            + [tp[i][nv - 1] for i in range(nu - 1, -1, -2)]
            + [tp[0][j] for j in range(nv - 2, 0, -2)]
        )
        loop.append(loop[0])
        return obj, loop

    # Velcro bed spans angle 18..162 deg (+Y ulnar -> +Z dorsal -> -Y radial)
    velcro_obj, _ = _wrist_arc_patch(
        "Glove_WristVelcro_L",
        (0.731, 0.755),
        (16.0, 166.0),
        lambda u, v: 0.0009,
        mats["velcro"],
        nu=22, nv=6, base_lift=0.0018,
    )

    # Overlapping beveled TPR closure strap tab with 4 embossed horizontal grip ribs!
    def _strap_thick(u: float, v: float) -> float:
        u_env = _smoothstep(0.0, 0.06, u) * (1.0 - _smoothstep(0.92, 1.0, u))
        v_env = _smoothstep(0.0, 0.14, v) * (1.0 - _smoothstep(0.86, 1.0, v))
        # Proud molded pull-tab end near radial side (u in 0.70..0.96)
        base = 0.0015 + 0.0018 * _smoothstep(0.60, 0.78, u)
        # 4 embossed grip ribs across the pull tongue
        rib = 0.0
        if 0.68 <= u <= 0.94:
            phase = ((u - 0.68) / 0.26) * 4.0
            frac = phase - math.floor(phase)
            rib = 0.0011 * (math.sin(frac * math.pi) ** 0.5)
        return (base + rib) * max(0.35, u_env * v_env)

    tab_obj, tab_loop = _wrist_arc_patch(
        "Glove_WristTab_L",
        (0.732, 0.754),
        (18.0, 146.0),
        _strap_thick,
        mats["tpr"],
        nu=34, nv=10, base_lift=0.0024,
    )
    stitch_loops.append(tab_loop)

    # 3. Classic subtle palmar pull-loop tucked neatly under proximal rim
    origin_p = Vector((0.730, cx_y, cx_z - 0.06))
    lp, np_, _ip, _dp = shell_bvh.ray_cast(origin_p, Vector((0.0, 0.0, 1.0)), 0.08)
    if lp is None:
        lp, np_, _, _ = shell_bvh.find_nearest(Vector((0.730, cx_y, cx_z - 0.022)))
    loop_pts = [
        lp + Vector((0.005, -0.0055, 0.0005)),
        lp + Vector((-0.0065, -0.0045, -0.0008)),
        lp + Vector((-0.0085, 0.000, -0.0010)),
        lp + Vector((-0.0065, 0.0045, -0.0008)),
        lp + Vector((0.005, 0.0055, 0.0005)),
    ]
    pull_loop = cu.create_strap_along_points(
        "Glove_PullLoop_L", loop_pts,
        [Vector((0.0, 0.0, -1.0))] * len(loop_pts),
        width=0.0042, thickness=0.0022, bevel_segments=1, col=col,
    )
    pull_loop.data.materials.append(mats["tpr"])
    cu.apply_smooth_by_angle(pull_loop, angle_deg=45.0, weighted_normal=False)
    cu.unwrap_and_normalize_uv(pull_loop, target_texel_density=10.0)

    joined = cu.join_objects([collar_obj, velcro_obj, tab_obj, pull_loop], "Glove_WristStrap_L")
    cu.apply_smooth_by_angle(joined, angle_deg=38.0, weighted_normal=True)
    return joined, stitch_loops


# ---------------------------------------------------------------------------
# 9. Dashed Raised Saddle-Stitching Mesh
# ---------------------------------------------------------------------------

def create_stitch_mesh_left(
    stitch_polylines: list[list[Vector]],
    shell_bvh: BVHTree,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> bpy.types.Object:
    objs: list[bpy.types.Object] = []
    for idx, poly in enumerate(stitch_polylines):
        if len(poly) < 2:
            continue
        # Compute average outward normal from BVH at midpoint
        n_acc = Vector((0, 0, 0))
        for p in poly[:: max(1, len(poly) // 8)]:
            _l, n, _i, _d = shell_bvh.find_nearest(p)
            if n is not None:
                n_acc += n.normalized()
        n_avg = n_acc.normalized() if n_acc.length > 1e-6 else Vector((0.0, 0.0, 1.0))
        st = cu.create_stitch_line(
            f"_st_{idx}", poly, n_avg,
            stitch_len=0.0032, gap_len=0.0022, thread_radius=0.00055, col=col,
        )
        st.data.materials.append(mats["stitch"])
        objs.append(st)
    joined = cu.join_objects(objs, "Glove_Stitches_L")
    for p in joined.data.polygons:
        p.use_smooth = True
    return joined


# ---------------------------------------------------------------------------
# 10. Mirror Left -> Right (Flip Winding, Swap Vertex Group Names, Scale=1)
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

    # Swap Left -> Right vertex group names cleanly
    for vg in dup.vertex_groups:
        if "Left" in vg.name:
            vg.name = vg.name.replace("Left", "Right")

    # Re-apply clean weighted normal modifier setting if present
    dup.scale = (1.0, 1.0, 1.0)
    dup.location = (0.0, 0.0, 0.0)
    dup.rotation_euler = (0.0, 0.0, 0.0)
    return dup


# ---------------------------------------------------------------------------
# 11. Quantitative Bone Containment Verification
# ---------------------------------------------------------------------------

def verify_bone_containment(glove_obj: bpy.types.Object, bones: dict[str, dict], side: str) -> dict:
    """Measure clearance from every finger bone midpoint & tail to glove shell surface."""
    bvh = cu.build_bvh_from_object(glove_obj, evaluated=True)
    # Also compute vertex bounds per finger region using raycasts in +/-Y and +/-Z
    report = {}
    all_inside = True
    for fn in ("Index", "Middle", "Ring", "Pinky", "Thumb"):
        for seg in (1, 2, 3):
            bn = f"mixamorig:{side}Hand{fn}{seg}"
            b = bones[bn]
            mid = (b["head"] + b["tail"]) * 0.5
            loc, nrm, _i, dist = bvh.find_nearest(mid)
            # Signed dot: inside if (mid - loc).dot(nrm) < 0
            signed_mid = (mid - loc).dot(nrm.normalized()) if nrm else 999.0
            loc_t, nrm_t, _it, dist_t = bvh.find_nearest(b["tail"])
            signed_tail = (b["tail"] - loc_t).dot(nrm_t.normalized()) if nrm_t else 999.0
            is_in = (signed_mid < 0.0) and (signed_tail < 0.0)
            if not is_in:
                all_inside = False
            report[f"{fn}{seg}"] = {
                "mid_surface_clearance_mm": round(-signed_mid * 1000.0, 2),
                "mid_nearest_mm": round(dist * 1000.0, 2),
                "tail_surface_clearance_mm": round(-signed_tail * 1000.0, 2),
                "tail_nearest_mm": round(dist_t * 1000.0, 2),
                "inside_glove": is_in,
            }
    return {"all_15_bones_inside": all_inside, "bones": report}


# ---------------------------------------------------------------------------
# Main Build
# ---------------------------------------------------------------------------

def main() -> None:
    print("[gloves] Extracting base hand data read-only from base_body.blend...")
    data = load_base_hand_data()

    # Reset cleanly to empty metric Cycles CPU + AgX scene
    scene = cu.reset_scene(enable_extensions=False)
    col = cu.ensure_collection(COLLECTION_NAME)
    mats = create_materials()

    print("[gloves] Building Left tactical glove shell (+X)...")
    glove_l, shell_bvh = create_glove_shell_left(data, mats, col)

    print("[gloves] Building hard molded knuckle armor + collar...")
    knuckle_l, k_collar_l, k_stitch = create_knuckle_armor_left(shell_bvh, data["bones"], mats, col)

    print("[gloves] Building articulated finger/thumb armor pods + thumb crotch...")
    fingers_l, extra_l = create_finger_guards_left(shell_bvh, data["bones"], mats, col)

    print("[gloves] Building reinforced palm overlay & cushion pads...")
    palms_l, palm_stitches = create_palm_pads_left(shell_bvh, mats, col)

    print("[gloves] Building beveled wrist closure strap + collar + pull loop...")
    strap_l, strap_stitches = create_wrist_strap_left(shell_bvh, mats, col)

    print("[gloves] Building raised saddle-stitch seams...")
    all_stitches = [k_stitch] + palm_stitches + strap_stitches
    stitch_l = create_stitch_mesh_left(all_stitches, shell_bvh, mats, col)

    left_objs = [glove_l, knuckle_l, k_collar_l, fingers_l] + extra_l + [palms_l, strap_l, stitch_l]

    print("[gloves] Mirroring Left (+X) -> Right (-X) with reversed winding & swapped VGs...")
    right_objs = [mirror_object_to_right(o, col) for o in left_objs]
    glove_r = right_objs[0]

    # Hygiene sanitize every object (clean loose/zero-area, normals, scale=1, drop unused mats)
    stats = {}
    for o in left_objs + right_objs:
        for mod in list(o.modifiers):
            if mod.type in ("WEIGHTED_NORMAL", "BEVEL"):
                cu._activate_single(o)
                bpy.ops.object.modifier_apply(modifier=mod.name)
        # Pre-check zero-area faces before sanitize_mesh deletes them
        bm_pre = bmesh.new()
        bm_pre.from_mesh(o.data)
        zf_pre = [f for f in bm_pre.faces if f.calc_area() <= 1e-8]
        if zf_pre:
            print(f"  [WARN pre-sanitize] {o.name}: {len(zf_pre)} tiny faces <= 1e-8:",
                  [(round(f.calc_area(), 11), tuple(round(c, 5) for c in f.calc_center_median())) for f in zf_pre[:5]])
        bm_pre.free()
        st = cu.sanitize_mesh(o, merge_dist=1e-6, apply_scale=True, remove_unused_materials=True, purge_orphans=False)
        bm_chk = bmesh.new()
        bm_chk.from_mesh(o.data)
        nm = sum(1 for e in bm_chk.edges if not e.is_manifold)
        quads = sum(1 for f in bm_chk.faces if len(f.verts) == 4)
        tris = sum(1 for f in bm_chk.faces if len(f.verts) == 3)
        ngons = sum(1 for f in bm_chk.faces if len(f.verts) > 4)
        if nm > 0:
            nms = [e for e in bm_chk.edges if not e.is_manifold]
            print(f"  [ERR nm] {o.name}: {nm} edges; sample:", [(len(e.link_faces), tuple(round(c,5) for c in e.verts[0].co), tuple(round(c,5) for c in e.verts[1].co)) for e in nms[:4]])
        bm_chk.free()
        st.update({"quads": quads, "tris": tris, "ngons": ngons, "non_manifold": nm})
        stats[o.name] = st
        print(f"  [mesh] {o.name:24s}: v={st['verts']:5d} p={st['polys']:5d} q={quads} t={tris} ng={ngons} nm={nm}")
        if nm > 0:
            raise RuntimeError(f"Non-manifold edges remain on {o.name}: {nm}")

    # Purge any orphan datablocks
    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    # Quantitative bone-inside-glove verification on BOTH hands!
    bone_chk_l = verify_bone_containment(glove_l, data["bones"], "Left")
    bone_chk_r = verify_bone_containment(glove_r, data["bones"], "Right")
    print(f"[gloves] Left 15/15 finger bones inside glove:  {bone_chk_l['all_15_bones_inside']}")
    print(f"[gloves] Right 15/15 finger bones inside glove: {bone_chk_r['all_15_bones_inside']}")

    # Compute overall bounds
    all_pts = [o.matrix_world @ Vector(c) for o in left_objs for c in o.bound_box]
    l_min = [round(min(p[k] for p in all_pts), 5) for k in range(3)]
    l_max = [round(max(p[k] for p in all_pts), 5) for k in range(3)]
    all_pts_r = [o.matrix_world @ Vector(c) for o in right_objs for c in o.bound_box]
    r_min = [round(min(p[k] for p in all_pts_r), 5) for k in range(3)]
    r_max = [round(max(p[k] for p in all_pts_r), 5) for k in range(3)]

    meta = {
        "asset": "Sgt. Marcus 'Zero' Cole — Wave 2A Tactical Combat Gloves",
        "collection": COLLECTION_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "wrist_cut_x_m": WRIST_CUT_X,
        "cuff_inner_x_m": CUFF_INNER_X,
        "bounds_left_m": {"min": l_min, "max": l_max},
        "bounds_right_m": {"min": r_min, "max": r_max},
        "total_verts": sum(s["verts"] for s in stats.values()),
        "total_polys": sum(s["polys"] for s in stats.values()),
        "total_non_manifold": sum(s["non_manifold"] for s in stats.values()),
        "textures": sorted(p.name for p in TEX_DIR.glob("*.png")),
        "materials": sorted(m.name for m in bpy.data.materials),
        "base_body_asymmetry_finding": data["asym_info"],
        "bone_containment_left": bone_chk_l,
        "bone_containment_right": bone_chk_r,
        "meshes": stats,
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Save clean blend file containing ONLY PART_HANDS_GLOVES
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    print(f"[gloves] Saved {OUT_BLEND} ({meta['total_verts']} verts, {meta['total_polys']} polys, nm={meta['total_non_manifold']})")


if __name__ == "__main__":
    main()
