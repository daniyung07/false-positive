"""Build AAA Heavy Matte-Black Hard-Knuckle Armored Breacher Gloves for #05 Jax 'Rhino' Okafor
(03_armored_tactical_gloves / PART_ARMORED_GLOVES, 1.95 m helmeted / 1.925 m bare).

Features:
  - Extracts Left (+X) muscular male hand/wrist read-only from parts/00_base_body/base_body.blend.
  - Strict weaponless horizontal T-pose; flares heavy neoprene wrist cuff (X=0.772..0.834 m) cleanly
    so 02_camo_bdu_uniform sleeve cuff tucks neatly inside with zero skin gap or poke-through.
  - Multi-material glTF-native PBR construction (NO vertex-color shader mix chains; 100% packed
    1024x1024 PNGs, OpenGL +Y normals, sheen=0.0, roughness>=0.045, coat_roughness>=0.045):
      * Mat_Jax_Glove_Nylon        (matte ballistic ripstop nylon dorsal shell / fourchettes)
      * Mat_Jax_Glove_Leather      (pebbled Clarino synthetic leather fingertips / thumb wrap / trim)
      * Mat_Jax_Glove_PalmGrip     (reinforced suede + diamond-silicone grip tread palm)
      * Mat_Jax_Glove_KnuckleArmor (hard molded matte carbon-polymer knuckle guard, #2D2D2C)
      * Mat_Jax_Glove_RubberPad    (matte TPR dorsal finger/thumb bumpers, ribs, strap tab, pull-loop)
      * Mat_Jax_Glove_Neoprene     (dense ribbed jersey neoprene wrist cuff)
      * Mat_Jax_Glove_VelcroLoop   (matte black hook-and-loop strap bed)
      * Mat_Jax_Glove_Stitch       (heavy bonded charcoal saddle-stitching)
      * Mat_Jax_Glove_InnerLining  (dark interior cuff bore lining)
  - Solid manifold pure-quad / quad-tri topology (nm=0, za=0, lv=0, ngons=0) across EVERY mesh.
  - Exact 0.000 mm L<->R mathematical mirror symmetry (X=0.000000).
  - Rigid bone weights on knuckle armor (100% LeftHand/RightHand) & each finger/thumb dorsal bumper
    pad (100% owning phalanx) so armor stays solid in fist curl with zero rubbery stretch!
  - Smooth C2 <=4 normalized weights, WORLD_BAD_LR == [], th_bad == 0, zero dorsal wrist Thumb1 crease.
  - 0 BVH penetrations vs 00_base_body (raw, subsurf, and full body) across exterior shell AND ALL
    overlays/armor/pads/straps/collars/stitches.
  - 15/15 finger bones dead-center inside BOTH Left & Right gloves.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --factory-startup --python build_armored_gloves.py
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
OUT_BLEND = PART_DIR / "armored_tactical_gloves.blend"
OUT_META = PART_DIR / "metadata.json"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu  # noqa: E402


COLLECTION_NAME = "PART_ARMORED_GLOVES"

# Heavy breacher cuff spans ~62 mm proximal of wrist_x (0.83473 m) so 02 BDU sleeve cuff tucks inside cleanly.
CUFF_PROXIMAL_X = 0.7720
CUFF_NECK_X = 0.7760
CUFF_END_X = 0.8340
EXTRACT_MARGIN_X = 0.7450

FINGERS = ("Index", "Middle", "Ring", "Pinky", "Thumb")


# ---------------------------------------------------------------------------
# 0. Math Helpers
# ---------------------------------------------------------------------------

def _smoothstep(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / max(1e-8, b - a)))
    return t * t * (3.0 - 2.0 * t)


def _dominant_bone(wdict: dict[str, float]) -> str:
    if not wdict:
        return "mixamorig:LeftHand"
    return max(wdict.items(), key=lambda kv: kv[1])[0]


def _pt_seg_dist(p: Vector, a: Vector, b: Vector) -> tuple[float, float, Vector]:
    ab = b - a
    l2 = ab.length_squared
    if l2 < 1e-12:
        return (p - a).length, 0.0, a.copy()
    t = max(0.0, min(1.0, (p - a).dot(ab) / l2))
    proj = a + ab * t
    return (p - proj).length, t, proj


# ---------------------------------------------------------------------------
# 1. Packed glTF-Native Blender 5.3.1 PBR Materials (sheen=0.0, rough>=0.045)
# ---------------------------------------------------------------------------

def _load_packed_image(filename: str, colorspace: str) -> bpy.types.Image:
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


def _build_textured_pbr(
    name: str,
    prefix: str,
    uv_scale: float = 1.0,
    normal_strength: float = 1.0,
    metallic: float = 0.0,
    spec_ior: float = 0.36,
    coat: float = 0.0,
    coat_rough: float = 0.34,
    ao_dark: float = 0.48,
    ao_dist: float = 0.016,
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> bpy.types.Material:
    mat, nt, bsdf, _ = cu._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1180, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-960, 0)
    mp.inputs["Scale"].default_value = (uv_scale, uv_scale, 1.0)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    t_col = nt.nodes.new("ShaderNodeTexImage")
    t_col.location = (-690, 260)
    t_col.image = _load_packed_image(f"{prefix}_albedo.png", "sRGB")
    nt.links.new(mp.outputs["Vector"], t_col.inputs["Vector"])

    if tint != (1.0, 1.0, 1.0):
        mix_t = nt.nodes.new("ShaderNodeMix")
        mix_t.data_type = "RGBA"
        mix_t.blend_type = "MULTIPLY"
        mix_t.location = (-400, 260)
        mix_t.inputs["Factor"].default_value = 1.0
        mix_t.inputs["B"].default_value = (*tint, 1.0)
        nt.links.new(t_col.outputs["Color"], mix_t.inputs["A"])
        col_out = mix_t.outputs["Result"]
    else:
        col_out = t_col.outputs["Color"]

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.location = (-400, 60)
    ao.samples = 8
    ao.inputs["Distance"].default_value = ao_dist
    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.location = (-140, 220)
    mix_ao.inputs["Factor"].default_value = ao_dark
    nt.links.new(col_out, mix_ao.inputs["A"])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.location = (-690, -50)
    t_rgh.image = _load_packed_image(f"{prefix}_roughness.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], t_rgh.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (-330, -50)
    mr.clamp = True
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 1.0
    mr.inputs["To Min"].default_value = 0.048
    mr.inputs["To Max"].default_value = 0.99
    nt.links.new(t_rgh.outputs["Color"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.location = (-690, -350)
    t_nrm.image = _load_packed_image(f"{prefix}_normal.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], t_nrm.inputs["Vector"])
    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.location = (-330, -350)
    nrm.space = "TANGENT"
    nrm.inputs["Strength"].default_value = normal_strength
    nt.links.new(t_nrm.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = spec_ior
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Coat Roughness"].default_value = max(0.048, coat_rough)
    return cu.enforce_pbr_invariants(mat)


def _build_solid_pbr(
    name: str,
    linear_rgb: tuple[float, float, float],
    roughness: float,
    metallic: float = 0.0,
    spec_ior: float = 0.25,
) -> bpy.types.Material:
    mat, _nt, bsdf, _ = cu._new_material(name)
    bsdf.inputs["Base Color"].default_value = (*linear_rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = max(0.048, min(0.99, roughness))
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = spec_ior
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.0
    bsdf.inputs["Coat Roughness"].default_value = 0.45
    return cu.enforce_pbr_invariants(mat)


def create_materials() -> dict[str, bpy.types.Material]:
    return {
        "nylon": _build_textured_pbr(
            "Mat_Jax_Glove_Nylon", "jax_glove_nylon",
            uv_scale=2.2, normal_strength=1.12, spec_ior=0.28, coat=0.0, coat_rough=0.46,
            ao_dark=0.54, ao_dist=0.018, tint=(0.76, 0.77, 0.76),
        ),
        "leather": _build_textured_pbr(
            "Mat_Jax_Glove_Leather", "jax_glove_leather",
            uv_scale=2.0, normal_strength=1.10, spec_ior=0.40, coat=0.06, coat_rough=0.38,
            ao_dark=0.54, ao_dist=0.016, tint=(0.68, 0.69, 0.68),
        ),
        "palm": _build_textured_pbr(
            "Mat_Jax_Glove_PalmGrip", "jax_glove_palm_grip",
            uv_scale=2.4, normal_strength=1.28, spec_ior=0.34, coat=0.02, coat_rough=0.44,
            ao_dark=0.56, ao_dist=0.016, tint=(0.72, 0.72, 0.71),
        ),
        # Blueprint glove_knuckle_black #2D2D2C: metallic=0.06, rough~0.46, coat=0.14, coat_rough=0.28
        "armor": _build_textured_pbr(
            "Mat_Jax_Glove_KnuckleArmor", "jax_glove_knuckle_armor",
            uv_scale=2.6, normal_strength=0.95, metallic=0.06, spec_ior=0.48, coat=0.14, coat_rough=0.28,
            ao_dark=0.58, ao_dist=0.018, tint=(0.82, 0.82, 0.81),
        ),
        "rubber": _build_textured_pbr(
            "Mat_Jax_Glove_RubberPad", "jax_glove_rubber_pad",
            uv_scale=2.4, normal_strength=1.08, metallic=0.0, spec_ior=0.30, coat=0.04, coat_rough=0.42,
            ao_dark=0.58, ao_dist=0.015, tint=(0.68, 0.69, 0.68),
        ),
        "neoprene": _build_textured_pbr(
            "Mat_Jax_Glove_Neoprene", "jax_glove_neoprene",
            uv_scale=2.0, normal_strength=1.14, metallic=0.0, spec_ior=0.22, coat=0.0, coat_rough=0.48,
            ao_dark=0.56, ao_dist=0.018, tint=(0.72, 0.73, 0.72),
        ),
        "velcro": _build_solid_pbr("Mat_Jax_Glove_VelcroLoop", (0.011, 0.012, 0.011), roughness=0.95, spec_ior=0.12),
        "stitch": _build_solid_pbr("Mat_Jax_Glove_Stitch", (0.032, 0.033, 0.031), roughness=0.80, spec_ior=0.18),
        "lining": _build_solid_pbr("Mat_Jax_Glove_InnerLining", (0.008, 0.008, 0.009), roughness=0.92, spec_ior=0.14),
    }


# ---------------------------------------------------------------------------
# 2. Read-Only Extraction from Jax 00_base_body/base_body.blend
# ---------------------------------------------------------------------------

def load_base_hand_data() -> dict:
    bpy.ops.wm.open_mainfile(filepath=str(BASE_BODY_BLEND))
    body = bpy.data.objects["Jax_BaseBody"]
    arm = bpy.data.objects["JAX_RIG"]
    mw = body.matrix_world.copy()
    arm_mw = arm.matrix_world.copy()

    bones: dict[str, dict] = {}
    for b in arm.data.bones:
        if "Hand" in b.name or "ForeArm" in b.name:
            h = arm_mw @ b.head_local
            t = arm_mw @ b.tail_local
            m3 = (arm_mw @ b.matrix_local).to_3x3()
            bones[b.name] = {
                "head": Vector(h),
                "tail": Vector(t),
                "length": float(b.length),
                "bx": m3.col[0].normalized(),
                "by": m3.col[1].normalized(),
                "bz": m3.col[2].normalized(),
            }

    vg_names = [vg.name for vg in body.vertex_groups]

    bm_full = bmesh.new()
    bm_full.from_mesh(body.data)
    bm_full.transform(mw)
    bm_full.verts.ensure_lookup_table()
    bm_full.faces.ensure_lookup_table()

    full_body_verts = [v.co.copy() for v in bm_full.verts]
    full_body_faces = [[v.index for v in f.verts] for f in bm_full.faces]

    seed_verts = {v.index for v in bm_full.verts if v.co.x >= EXTRACT_MARGIN_X and v.co.z >= 1.44}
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
                bn = vg_names[g.group]
                if bn.startswith("mixamorig:LeftHand") or bn == "mixamorig:LeftForeArm":
                    wd[bn] = float(g.weight)
        weights.append(wd)

    bm_full.free()

    r_verts = [mw @ v.co for v in body.data.vertices if (mw @ v.co).x <= -CUFF_PROXIMAL_X and (mw @ v.co).z >= 1.44]
    l_verts = [p for p in verts_co if p.x >= CUFF_PROXIMAL_X]
    sym_info = {
        "base_left_max_x_m": round(max(p.x for p in l_verts), 5),
        "base_right_min_x_m": round(min(p.x for p in r_verts), 5),
        "base_lr_length_delta_mm": round((max(p.x for p in l_verts) - abs(min(p.x for p in r_verts))) * 1000.0, 3),
        "wrist_x_m": round(float(bones["mixamorig:LeftHand"]["head"].x), 5),
    }

    return {
        "verts": verts_co,
        "faces": faces_idx,
        "weights": weights,
        "bones": bones,
        "sym_info": sym_info,
        "full_body_verts": full_body_verts,
        "full_body_faces": full_body_faces,
    }


def _compute_finger_frames(bones: dict[str, dict]) -> dict[str, dict]:
    frames: dict[str, dict] = {}
    for fn in FINGERS:
        for seg in (1, 2, 3):
            b = bones[f"mixamorig:LeftHand{fn}{seg}"]
            h, t = b["head"], b["tail"]
            fwd = (t - h).normalized()
            raw_up = (-b["bz"]).normalized()
            dorsal_up = (raw_up - fwd * raw_up.dot(fwd)).normalized()
            side = fwd.cross(dorsal_up).normalized()
            dorsal_up = side.cross(fwd).normalized()
            frames[f"{fn}{seg}"] = {
                "head": h,
                "tail": t,
                "length": b["length"],
                "fwd": fwd,
                "side": side,
                "up": dorsal_up,
            }
    return frames


def _build_bvh(verts: list[Vector], faces: list[list[int]]) -> BVHTree:
    bm = bmesh.new()
    bvs = [bm.verts.new(p.copy()) for p in verts]
    for f in faces:
        try:
            bm.faces.new([bvs[i] for i in f])
        except ValueError:
            pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.normal_update()
    tree = BVHTree.FromBMesh(bm)
    bm.free()
    return tree


def _build_subsurf_bvh(verts: list[Vector], faces: list[list[int]]) -> BVHTree:
    bm = bmesh.new()
    bvs = [bm.verts.new(p.copy()) for p in verts]
    for f in faces:
        try:
            bm.faces.new([bvs[i] for i in f])
        except ValueError:
            pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    tmp_mesh = bpy.data.meshes.new("_TmpBaseHandSub")
    bm.to_mesh(tmp_mesh)
    bm.free()
    tmp_obj = bpy.data.objects.new("_TmpBaseHandSub", tmp_mesh)
    bpy.context.scene.collection.objects.link(tmp_obj)
    sub = tmp_obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    bvh = cu.build_bvh_from_object(tmp_obj, evaluated=True)
    bpy.data.objects.remove(tmp_obj, do_unlink=True)
    bpy.data.meshes.remove(tmp_mesh, do_unlink=True)
    return bvh


# ---------------------------------------------------------------------------
# 3. Clean Quad/Tri Helper Builders (Zero Ngons, Zero Non-Manifold!)
# ---------------------------------------------------------------------------

def _build_conformed_grid_solid(
    name: str,
    top_pts: list[list[Vector]],
    bot_pts: list[list[Vector]],
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    uv_td: float = 9.0,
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


def _create_clean_quad_strap(
    name: str,
    points: list[Vector],
    normals: list[Vector],
    width: float,
    thickness: float,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Closed manifold beveled-octagonal-section strap loft with pure-quad walls & tri-fan endcaps (0 ngons!)."""
    hw = width * 0.5
    ht = thickness * 0.5
    ch = min(hw, ht) * 0.34
    prof = [
        (-hw + ch, -ht), (hw - ch, -ht),
        (hw, -ht + ch), (hw, ht - ch),
        (hw - ch, ht), (-hw + ch, ht),
        (-hw, ht - ch), (-hw, -ht + ch),
    ]
    n_pts = len(points)
    np_p = len(prof)
    bm = bmesh.new()
    rings = []
    for i in range(n_pts):
        p_prev = points[max(0, i - 1)]
        p_next = points[min(n_pts - 1, i + 1)]
        t = (p_next - p_prev)
        t = t.normalized() if t.length > 1e-6 else Vector((1.0, 0.0, 0.0))
        n = normals[i].normalized()
        side = t.cross(n)
        side = side.normalized() if side.length > 1e-6 else Vector((0.0, 1.0, 0.0))
        n_orth = side.cross(t).normalized()
        rings.append([bm.verts.new(points[i] + side * u + n_orth * v) for (u, v) in prof])
    for i in range(n_pts - 1):
        r0, r1 = rings[i], rings[i + 1]
        for k in range(np_p):
            nk = (k + 1) % np_p
            bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
    # Tri-fan closed endcaps (strictly zero ngons!)
    c0 = bm.verts.new(sum((v.co for v in rings[0]), Vector()) / np_p)
    c1 = bm.verts.new(sum((v.co for v in rings[-1]), Vector()) / np_p)
    for k in range(np_p):
        nk = (k + 1) % np_p
        bm.faces.new((rings[0][nk], rings[0][k], c0))
        bm.faces.new((rings[-1][k], rings[-1][nk], c1))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    cu.apply_smooth_by_angle(obj, angle_deg=44.0, weighted_normal=False)
    cu.unwrap_and_normalize_uv(obj, target_texel_density=10.0)
    return obj


def _create_clean_stitch_line(
    name: str,
    points: list[Vector],
    shell_bvh: BVHTree,
    stitch_len: float = 0.0036,
    gap_len: float = 0.0024,
    thread_radius: float = 0.00062,
    mat: bpy.types.Material | None = None,
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Dashed saddle-stitch cylinders using cap_tris=True (0 ngons, 0 non-manifold!)."""
    cum = [0.0]
    for p0, p1 in zip(points[:-1], points[1:]):
        cum.append(cum[-1] + (p1 - p0).length)
    total = cum[-1]

    def sample_at(s: float) -> Vector:
        for i in range(len(cum) - 1):
            if cum[i] <= s <= cum[i + 1]:
                span = max(1e-8, cum[i + 1] - cum[i])
                return points[i].lerp(points[i + 1], (s - cum[i]) / span)
        return points[-1]

    bm = bmesh.new()
    step = stitch_len + gap_len
    s = 0.0
    while s + stitch_len <= total:
        a = sample_at(s)
        b = sample_at(s + stitch_len)
        d = b - a
        if d.length > 1e-5:
            mid = (a + b) * 0.5
            _loc, nrm, _i, _dd = shell_bvh.find_nearest(mid)
            n = nrm.normalized() if nrm is not None and nrm.length > 1e-5 else Vector((0.0, 0.0, 1.0))
            p0 = a + n * (thread_radius * 0.25)
            p1 = b + n * (thread_radius * 0.25)
            dv = p1 - p0
            quat = dv.normalized().to_track_quat("Z", "X")
            xform = Matrix.Translation((p0 + p1) * 0.5) @ quat.to_matrix().to_4x4()
            bmesh.ops.create_cone(
                bm,
                cap_ends=True,
                cap_tris=True,  # ZERO ngons!
                segments=6,
                radius1=thread_radius,
                radius2=thread_radius,
                depth=dv.length,
                matrix=xform,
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
    for p in obj.data.polygons:
        p.use_smooth = True
    return obj


# ---------------------------------------------------------------------------
# 4. Left Armored Glove Shell (Pure Quads + Flared Neoprene Cuff + 5 Slots)
# ---------------------------------------------------------------------------

def _raycast_dorsal(bvh: BVHTree, x: float, y: float, z_start: float = 1.72) -> tuple[Vector | None, Vector | None]:
    loc, nrm, _idx, _d = bvh.ray_cast(Vector((x, y, z_start)), Vector((0.0, 0.0, -1.0)), 0.34)
    return loc, nrm


def _raycast_palmar(bvh: BVHTree, x: float, y: float, z_start: float = 1.40) -> tuple[Vector | None, Vector | None]:
    loc, nrm, _idx, _d = bvh.ray_cast(Vector((x, y, z_start)), Vector((0.0, 0.0, 1.0)), 0.34)
    return loc, nrm


def create_glove_shell_left(
    data: dict,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, BVHTree, dict, dict, dict, BVHTree, BVHTree, BVHTree]:
    raw_hand_bvh = _build_bvh(data["verts"], data["faces"])
    sub_hand_bvh = _build_subsurf_bvh(data["verts"], data["faces"])
    full_body_bvh = _build_bvh(data["full_body_verts"], data["full_body_faces"])

    bm = bmesh.new()
    bvs = [bm.verts.new(p.copy()) for p in data["verts"]]
    for f in data["faces"]:
        bm.faces.new([bvs[i] for i in f])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Snap near-cut vertices to avoid sliver tris at CUFF_NECK_X
    for v in bm.verts:
        if abs(v.co.x - CUFF_NECK_X) < 0.0055:
            v.co.x = CUFF_NECK_X

    geom_all = list(bm.verts) + list(bm.edges) + list(bm.faces)
    bmesh.ops.bisect_plane(
        bm,
        geom=geom_all,
        dist=1e-5,
        plane_co=Vector((CUFF_NECK_X, 0.0, 0.0)),
        plane_no=Vector((1.0, 0.0, 0.0)),
        clear_inner=True,
        clear_outer=False,
    )
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1.5e-4)

    # Keep main connected hand component
    visited = set()
    best_comp = []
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
    keep = set(best_comp)
    drop_f = [f for f in bm.faces if f not in keep]
    if drop_f:
        bmesh.ops.delete(bm, geom=drop_f, context="FACES")
    loose_v = [v for v in bm.verts if not v.link_faces]
    if loose_v:
        bmesh.ops.delete(bm, geom=loose_v, context="VERTS")
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Flatten cuff edge strictly onto X = CUFF_NECK_X
    b_verts = [v for v in bm.verts if v.is_boundary]
    for v in b_verts:
        v.co.x = CUFF_NECK_X
    bm.normal_update()

    # KDTree for raw hand weight lookup
    kd_pre = KDTree(len(data["verts"]))
    for i, p in enumerate(data["verts"]):
        kd_pre.insert(p, i)
    kd_pre.balance()

    wrist_x = float(data["bones"]["mixamorig:LeftHand"]["head"].x)

    # Heavy breacher glove radial offsets (beefy leather/nylon + flared neoprene gauntlet cuff!)
    new_cos: list[Vector] = []
    for v in bm.verts:
        p = v.co
        n = v.normal.normalized()
        _c, idx, _d = kd_pre.find(p)
        dom = _dominant_bone(data["weights"][idx])

        if p.x <= wrist_x + 0.004:
            # Flared neoprene gauntlet cuff overlapping 02 BDU sleeve cuff cleanly!
            flare = 1.0 - _smoothstep(CUFF_NECK_X, wrist_x + 0.002, p.x)
            off = 0.0034 + 0.0046 * flare  # +8.0 mm at proximal rim -> +3.4 mm at wrist crease
        elif p.x <= 0.942 and "Thumb" not in dom:
            # Heavy ballistic dorsal / reinforced palmar metacarpals
            off = 0.0031 + 0.0005 * max(0.0, n.z)
        else:
            # Beefy gloved male fingers & thumb (zero mitten puff, clean interdigital gaps!)
            off = 0.00275
            if p.x > 0.925 and abs(n.y) > 0.52:
                hit_loc, _hn, _hi, hit_d = raw_hand_bvh.ray_cast(p + n * 0.0005, n, 0.014)
                if hit_loc is not None and (hit_d + 0.0005) < 0.0095:
                    gap = hit_d + 0.0005
                    off = min(off, max(0.00175, gap * 0.35))
            # Slightly prouder fingertip leather cap
            if p.x > 0.985 and n.x > 0.45:
                off = 0.00295

        disp = n * off
        if v.is_boundary:
            disp.x = 0.0
        new_cos.append(p + disp)

    for v, nco in zip(bm.verts, new_cos):
        v.co = nco

    # Gentle tangential smoothing on cuff rim only
    b_verts = [v for v in bm.verts if v.is_boundary]
    bmesh.ops.smooth_vert(bm, verts=b_verts, factor=0.30, use_axis_x=False, use_axis_y=True, use_axis_z=True)
    for v in b_verts:
        v.co.x = CUFF_NECK_X

    cuff_cen = sum((v.co for v in b_verts), Vector()) / max(1, len(b_verts))

    # Build thick rolled leather-bound neoprene cuff rim at X = CUFF_PROXIMAL_X..CUFF_NECK_X
    # returning cleanly inward along the wrist bore (keeping inner wall OUTSIDE 00_base_body!)
    def _extrude_ring(cur_set: set[bmesh.types.BMVert], x_target: float, radial_delta: float, radial_scale: float = 1.0):
        edges = [e for e in bm.edges if e.is_boundary and all(vv in cur_set for vv in e.verts)]
        res = bmesh.ops.extrude_edge_only(bm, edges=edges)
        nxt = [g for g in res["geom"] if isinstance(g, bmesh.types.BMVert)]
        for nv in nxt:
            rad = Vector((0.0, nv.co.y - cuff_cen.y, nv.co.z - cuff_cen.z))
            rlen = rad.length
            rdir = rad / max(rlen, 1e-6)
            new_r = rlen * radial_scale + radial_delta
            nv.co = Vector((x_target, cuff_cen.y + rdir.y * new_r, cuff_cen.z + rdir.z * new_r))
        return set(nxt)

    s0 = set(b_verts)
    s1 = _extrude_ring(s0, CUFF_NECK_X - 0.0014, +0.0012)      # proud cuff binding shoulder
    s2 = _extrude_ring(s1, CUFF_PROXIMAL_X - 0.0004, +0.0006)  # proximal edge crest (X~0.772 post-subsurf)
    s3 = _extrude_ring(s2, CUFF_PROXIMAL_X - 0.0002, -0.0018)  # rounded bound rim curve
    s4 = _extrude_ring(s3, CUFF_NECK_X + 0.0010, -0.0032)      # inner neoprene return wall (+4.8 mm outside skin!)
    s5 = _extrude_ring(s4, CUFF_NECK_X + 0.0180, -0.0038)      # deeper dark inner bore wall (+3.0 mm outside skin!)
    s6 = _extrude_ring(s5, CUFF_NECK_X + 0.0240, 0.0, radial_scale=0.80)  # recessed hidden cap ring

    cap_edges = [e for e in bm.edges if e.is_boundary and all(vv in s6 for vv in e.verts)]
    cv = bm.verts.new(Vector((CUFF_NECK_X + 0.0260, cuff_cen.y, cuff_cen.z)))
    for e in cap_edges:
        bm.faces.new((e.verts[0], e.verts[1], cv))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Jax_Glove_L")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Jax_Glove_L", mesh)
    col.objects.link(obj)

    # Assign exact 00_base_body vertex weights BEFORE Catmull-Clark Subsurf lv1 for C2 weight smoothness!
    vgs_pre: dict[str, bpy.types.VertexGroup] = {}
    for vi, v in enumerate(obj.data.vertices):
        if v.co.x <= 0.806:
            wd = {"mixamorig:LeftForeArm": 1.0}
        else:
            _co, idx, _d = kd_pre.find(v.co)
            wd = data["weights"][idx] or {"mixamorig:LeftHand": 1.0}
        tot = sum(wd.values())
        if tot <= 1e-6:
            wd = {"mixamorig:LeftHand": 1.0}
            tot = 1.0
        for bn, bw in wd.items():
            if bn not in vgs_pre:
                vgs_pre[bn] = obj.vertex_groups.new(name=bn)
            vgs_pre[bn].add([vi], bw / tot, "REPLACE")

    # Catmull-Clark Subsurf lv1 -> 100% pure quads, silky muscular breacher hand & rolled cuff rim!
    sub = obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    sub.boundary_smooth = "PRESERVE_CORNERS"
    cu._activate_single(obj)
    bpy.ops.object.modifier_apply(modifier=sub.name)

    # Identify hidden internal wrist bore cap vertices (deep recessed inner face)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.normal_update()
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    cap_vert_indices: set[int] = set()
    lining_vert_indices: set[int] = set()
    for v in bm.verts:
        p = v.co
        rad_yz = math.hypot(p.y - cuff_cen.y, p.z - cuff_cen.z)
        # Inner wall points toward cuff centerline
        rad_dir = Vector((0.0, p.y - cuff_cen.y, p.z - cuff_cen.z))
        r_dot = v.normal.dot(rad_dir.normalized()) if rad_dir.length > 1e-5 else 0.0
        if p.x <= CUFF_NECK_X + 0.029 and rad_yz < 0.029 and v.normal.x < -0.35 and p.x > CUFF_NECK_X + 0.015:
            cap_vert_indices.add(v.index)
            lining_vert_indices.add(v.index)
        elif p.x <= CUFF_NECK_X + 0.026 and r_dot < -0.25:
            lining_vert_indices.add(v.index)

    # Subtle muscular breacher palm/tendon contours (preserving exact finger centerlines)
    bones = data["bones"]
    mcp_list = [
        bones["mixamorig:LeftHandIndex1"]["head"],
        bones["mixamorig:LeftHandMiddle1"]["head"],
        bones["mixamorig:LeftHandRing1"]["head"],
        bones["mixamorig:LeftHandPinky1"]["head"],
    ]
    for v in bm.verts:
        if v.index in lining_vert_indices or v.co.x <= CUFF_NECK_X + 0.002:
            continue
        p = v.co
        n = v.normal.normalized()
        if n.z > 0.35 and 0.855 <= p.x <= 0.960:
            for mc in mcp_list:
                d2 = ((p.x - (mc.x - 0.006)) / 0.013) ** 2 + ((p.y - mc.y) / 0.011) ** 2
                if d2 < 4.0:
                    v.co += Vector((0.0, 0.0, 0.00055 * math.exp(-d2) * _smoothstep(0.35, 0.78, n.z)))

    # Hard Post-Sculpt BVH Penetration Firewall vs ALL 3 base_body BVHs (>= +1.4 mm exterior clearance!)
    firewall_pushed = 0
    for _pass in range(3):
        moved = 0
        for v in bm.verts:
            if v.index in cap_vert_indices:
                continue
            p = v.co
            min_clear = 0.00145 if v.index not in lining_vert_indices else 0.00090
            for bvh_ref in (sub_hand_bvh, raw_hand_bvh, full_body_bvh):
                loc, nrm, _idx, _dist = bvh_ref.find_nearest(p)
                if loc is None or nrm is None:
                    continue
                n_out = nrm.normalized()
                signed = (p - loc).dot(n_out)
                if signed < min_clear:
                    v.co = p + n_out * (min_clear - signed + 0.00005)
                    p = v.co
                    firewall_pushed += 1
                    moved += 1
        if moved == 0:
            break

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.normal_update()

    # Exact BVH clearance check across ALL exterior verts
    ext_raw, ext_sub, ext_full = [], [], []
    for v in bm.verts:
        if v.index in cap_vert_indices:
            continue
        p = v.co
        lr, nr, _, _ = raw_hand_bvh.find_nearest(p)
        ext_raw.append((p - lr).dot(nr.normalized()) * 1000.0)
        ls, ns, _, _ = sub_hand_bvh.find_nearest(p)
        ext_sub.append((p - ls).dot(ns.normalized()) * 1000.0)
        lf, nf, _, _ = full_body_bvh.find_nearest(p)
        ext_full.append((p - lf).dot(nf.normalized()) * 1000.0)

    clearance_report = {
        "exterior_verts_audited": len(ext_raw),
        "hidden_proximal_endcap_verts": len(cap_vert_indices),
        "penetration_vs_raw_base_verts": sum(1 for c in ext_raw if c < 0.0),
        "penetration_vs_subsurf_base_verts": sum(1 for c in ext_sub if c < 0.0),
        "penetration_vs_full_body_verts": sum(1 for c in ext_full if c < 0.0),
        "base_body_penetration_verts": max(
            sum(1 for c in ext_raw if c < 0.0),
            sum(1 for c in ext_sub if c < 0.0),
            sum(1 for c in ext_full if c < 0.0),
        ),
        "firewall_verts_adjusted": firewall_pushed,
        "min_exterior_clearance_raw_mm": round(min(ext_raw), 3),
        "min_exterior_clearance_sub_mm": round(min(ext_sub), 3),
        "min_exterior_clearance_full_mm": round(min(ext_full), 3),
        "median_clearance_sub_mm": round(sorted(ext_sub)[len(ext_sub) // 2], 3),
    }
    assert clearance_report["base_body_penetration_verts"] == 0, f"Glove shell penetration: {clearance_report}"

    # Direct glTF-native face-level material slots (0=leather, 1=neoprene, 2=lining)
    # ZERO jagged quad stair-steps! Rich ripstop nylon back panel & diamond-grip palm overlays
    # are modeled as smooth contoured 3D panels sitting flush over this unified pebbled leather base shell.
    for f in bm.faces:
        c = f.calc_center_median()
        if all(v.index in cap_vert_indices for v in f.verts) or (
            sum(1 for v in f.verts if v.index in lining_vert_indices) >= 3
        ):
            f.material_index = 2  # dark inner cuff bore lining
        elif c.x <= CUFF_END_X:
            f.material_index = 1  # dense ribbed neoprene cuff (seam hidden cleanly beneath Glove_WristCollar)
        else:
            f.material_index = 0  # unified matte-black pebbled Clarino leather hand/fingers/thumb

    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    for mkey in ("leather", "neoprene", "lining"):
        obj.data.materials.append(mats[mkey])

    for p in obj.data.polygons:
        p.use_smooth = True
    cu.unwrap_and_normalize_uv(obj, target_texel_density=7.0, angle_limit_deg=60.0, island_margin=0.015)

    # Measure wrist cuff cross-sections (both outer shell & inner lining bore!) for 02_camo_bdu_uniform mating
    wrist_slices = {}
    for xq in (0.772, 0.776, 0.785, 0.795, 0.805, 0.815, 0.825, 0.83473):
        outer_band = [
            v.co for v in obj.data.vertices
            if abs(v.co.x - xq) <= 0.0040 and v.index not in lining_vert_indices
        ]
        inner_band = [
            v.co for v in obj.data.vertices
            if abs(v.co.x - xq) <= 0.0040 and v.index in lining_vert_indices and v.index not in cap_vert_indices
        ]
        entry: dict = {}
        if outer_band:
            ys = [p.y for p in outer_band]
            zs = [p.z for p in outer_band]
            entry["outer_center_yz_m"] = [round(0.5 * (min(ys) + max(ys)), 5), round(0.5 * (min(zs) + max(zs)), 5)]
            entry["outer_half_width_y_m"] = round(0.5 * (max(ys) - min(ys)), 5)
            entry["outer_half_height_z_m"] = round(0.5 * (max(zs) - min(zs)), 5)
            entry["outer_y_range_m"] = [round(min(ys), 5), round(max(ys), 5)]
            entry["outer_z_range_m"] = [round(min(zs), 5), round(max(zs), 5)]
        if inner_band:
            ys = [p.y for p in inner_band]
            zs = [p.z for p in inner_band]
            entry["inner_bore_half_width_y_m"] = round(0.5 * (max(ys) - min(ys)), 5)
            entry["inner_bore_half_height_z_m"] = round(0.5 * (max(zs) - min(zs)), 5)
        if entry:
            wrist_slices[f"x_{xq:.5f}"] = entry

    wrist_meta = {
        "proximal_cuff_x_m": round(min(v.co.x for v in obj.data.vertices), 5),
        "cuff_neck_x_m": CUFF_NECK_X,
        "cuff_end_x_m": CUFF_END_X,
        "wrist_joint_x_m": round(wrist_x, 5),
        "proximal_extension_mm": round((wrist_x - min(v.co.x for v in obj.data.vertices)) * 1000.0, 2),
        "cuff_center_yz_m": [round(cuff_cen.y, 5), round(cuff_cen.z, 5)],
        "slices_left_m": wrist_slices,
    }

    shell_bvh = cu.build_bvh_from_object(obj, evaluated=True)
    return obj, shell_bvh, wrist_meta, clearance_report, {"cuff_cen": cuff_cen, "lining": lining_vert_indices}, raw_hand_bvh, sub_hand_bvh, full_body_bvh


# ---------------------------------------------------------------------------
# 5. Heavy Molded Hard-Polymer 4-Dome Knuckle Guard + Collar + Metacarpal Ribs
# ---------------------------------------------------------------------------

def create_knuckle_armor_left(
    shell_bvh: BVHTree,
    bones: dict[str, dict],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object, list[Vector]]:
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
            return kx_list[0] - 0.0025
        if y >= ky_list[-1]:
            return kx_list[-1] - 0.0030
        for a in range(len(ky_list) - 1):
            if ky_list[a] <= y <= ky_list[a + 1]:
                t = (y - ky_list[a]) / max(1e-6, ky_list[a + 1] - ky_list[a])
                return kx_list[a] + (kx_list[a + 1] - kx_list[a]) * t
        return sum(kx_list) / 4.0

    # Keep hard-polymer knuckle guard STRICTLY proximal to MCP flexion pivot (x <= mcp_x - 4 mm)
    # and squarely on top of the flat dorsal metacarpal shelf -> ZERO shear/poke-through in tight fist!
    y_min = ky_list[0] + 0.0035
    y_max = ky_list[-1] - 0.0010
    nu, nv = 40, 20
    half_len_x = 0.0160  # ~32 mm front-to-back armored EOD-9 breacher knuckle shell
    dome_heights = [0.0108, 0.0124, 0.0118, 0.0096]

    top_pts: list[list[Vector]] = []
    bot_pts: list[list[Vector]] = []

    for i in range(nu):
        u = i / (nu - 1)
        y = y_min + (y_max - y_min) * u
        cx = _mcp_x_at_y(y) - 0.0200  # spans [mcp_x - 0.036, mcp_x - 0.004]: clears 90-deg fist curl!
        wing_taper = 0.86 + 0.14 * (math.sin(u * math.pi) ** 0.5)
        row_t: list[Vector] = []
        row_b: list[Vector] = []

        dome_h = 0.0
        for ky, dh in zip(ky_list, dome_heights):
            dy = (y - ky) / 0.0135
            dome_h = max(dome_h, dh * math.exp(-(abs(dy) ** 2.6)))
        bridge_h = 0.0072 * (math.sin(u * math.pi) ** 0.35)
        lat_env = _smoothstep(0.0, 0.10, u) * (1.0 - _smoothstep(0.90, 1.0, u))

        for j in range(nv):
            v = j / (nv - 1)
            lx = (v - 0.5) * 2.0 * half_len_x * wing_taper
            x = cx + lx
            v_env = _smoothstep(0.0, 0.18, v) * (1.0 - _smoothstep(0.80, 1.0, v))
            facet = math.sin(v * math.pi) ** 0.52
            groove = 0.0010 * math.exp(-((v - 0.26) / 0.052) ** 2) + 0.0010 * math.exp(-((v - 0.74) / 0.052) ** 2)
            valley = 0.0
            for a in range(3):
                ym = 0.5 * (ky_list[a] + ky_list[a + 1])
                valley = max(valley, 0.0014 * math.exp(-((y - ym) / 0.0046) ** 2))
            lip = 0.0018 * lat_env * _smoothstep(0.0, 0.12, v) * (1.0 - _smoothstep(0.88, 1.0, v))
            h = max(0.0022, 0.0024 + max(bridge_h, dome_h) * v_env * facet * lat_env + lip - groove * lat_env * 0.65 - valley * v_env * 0.60)

            loc, nrm = _raycast_dorsal(shell_bvh, x, y)
            if loc is None:
                loc, nrm, _, _ = shell_bvh.find_nearest(Vector((x, y, 1.60)))
            up = (nrm.normalized() * 0.18 + Vector((0.0, 0.0, 0.82))).normalized()
            row_t.append(loc + up * h)
            # Seat bottom cleanly inside glove shell (STILL >= +1.5 mm OUTSIDE 00_base_body!)
            row_b.append(loc - up * 0.00105)
        top_pts.append(row_t)
        bot_pts.append(row_b)

    for _ in range(2):
        sm = [[p.copy() for p in row] for row in top_pts]
        for i in range(1, nu - 1):
            for j in range(1, nv - 1):
                sm[i][j] = (
                    top_pts[i][j] * 0.52
                    + (top_pts[i - 1][j] + top_pts[i + 1][j] + top_pts[i][j - 1] + top_pts[i][j + 1]) * 0.12
                )
        top_pts = sm

    armor_obj = _build_conformed_grid_solid(
        "Glove_KnuckleGuard_L", top_pts, bot_pts, mats["armor"], col,
        uv_td=8.5, smooth_angle_deg=44.0, weighted_normal=True,
    )

    # Leather anchor collar hugging armor skirt tightly (od=0.0014, zero drop-off slot!)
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
        q = p + od * 0.0014
        loc, nrm = _raycast_dorsal(shell_bvh, q.x, q.y)
        if loc is None:
            loc, nrm, _, _ = shell_bvh.find_nearest(q)
        n = nrm.normalized()
        # Keep collar seated directly on shell surface without ever dropping into a side undercut!
        pt = loc + n * 0.00075
        if pt.z < pb.z + 0.0004:
            pt.z = pb.z + 0.0004
        perim_pts.append(pt)
        perim_nrms.append(n)

    n_p = len(perim_pts)
    hw, ht = 0.0031, 0.0014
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
        p_next = perim_pts[(i + 1) % n_p]
        t = p_next - p_prev
        t = t.normalized() if t.length > 1e-6 else Vector((0.0, 1.0, 0.0))
        n = perim_nrms[i]
        side = t.cross(n)
        side = side.normalized() if side.length > 1e-6 else Vector((1.0, 0.0, 0.0))
        n_orth = side.cross(t).normalized()
        rings_c.append([bm_c.verts.new(perim_pts[i] + side * u + n_orth * v) for (u, v) in prof])
    for i in range(n_p):
        r0, r1 = rings_c[i], rings_c[(i + 1) % n_p]
        for k in range(len(prof)):
            nk = (k + 1) % len(prof)
            bm_c.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
    bmesh.ops.recalc_face_normals(bm_c, faces=bm_c.faces)
    cm = bpy.data.meshes.new("Glove_KnuckleCollar_L")
    bm_c.to_mesh(cm)
    bm_c.free()
    collar_obj = bpy.data.objects.new("Glove_KnuckleCollar_L", cm)
    col.objects.link(collar_obj)
    collar_obj.data.materials.append(mats["leather"])
    cu.apply_smooth_by_angle(collar_obj, angle_deg=45.0, weighted_normal=False)
    cu.unwrap_and_normalize_uv(collar_obj, target_texel_density=8.5)

    # Contoured ballistic ripstop nylon dorsal panel between cuff (x=0.831) & knuckle collar (x=0.916)
    # Tapered smoothly to wrist width proximally ([-0.023,+0.027] -> [-0.032,+0.033]) -> ZERO overhang gap!
    tp_bp, bp_bp = [], []
    bp_nu, bp_nv = 20, 14
    for i in range(bp_nu):
        u = i / (bp_nu - 1)
        u_env = _smoothstep(0.0, 0.14, u) * (1.0 - _smoothstep(0.86, 1.0, u))
        rt, rb = [], []
        for j in range(bp_nv):
            v = j / (bp_nv - 1)
            xx = 0.828 + 0.084 * v
            y_lo = -0.023 * (1.0 - v) + (-0.031) * v
            y_hi = 0.027 * (1.0 - v) + 0.033 * v
            yy = y_lo + (y_hi - y_lo) * u
            loc, nrm = _raycast_dorsal(shell_bvh, xx, yy)
            if loc is None:
                loc, nrm, _, _ = shell_bvh.find_nearest(Vector((xx, yy, 1.59)))
            up = (nrm.normalized() * 0.40 + Vector((0.0, 0.0, 0.60))).normalized()
            v_env = _smoothstep(0.0, 0.06, v) * (1.0 - _smoothstep(0.94, 1.0, v))
            th = 0.00050 + 0.00065 * u_env * v_env
            rt.append(loc + up * th)
            rb.append(loc - up * 0.00065)
        tp_bp.append(rt)
        bp_bp.append(rb)
    back_panel_obj = _build_conformed_grid_solid(
        "Glove_DorsalBackPanel_L", tp_bp, bp_bp, mats["nylon"], col,
        uv_td=8.0, smooth_angle_deg=44.0, weighted_normal=True,
    )

    # 3 Molded matte-rubber dorsal metacarpal impact ribs resting crisply proud on back panel!
    rib_objs: list[bpy.types.Object] = []
    for ri, y_off in enumerate((-0.017, +0.002, +0.021)):
        tp_r, bp_r = [], []
        n_u, n_v = 8, 16
        x0, x1 = 0.842, 0.896
        for i in range(n_u):
            u = i / (n_u - 1)
            yy = y_off + (u - 0.5) * 0.0095
            rt, rb = [], []
            u_env = _smoothstep(0.0, 0.25, u) * (1.0 - _smoothstep(0.75, 1.0, u))
            for j in range(n_v):
                v = j / (n_v - 1)
                xx = x0 + (x1 - x0) * v
                loc, nrm = _raycast_dorsal(shell_bvh, xx, yy)
                if loc is None:
                    loc, nrm, _, _ = shell_bvh.find_nearest(Vector((xx, yy, 1.59)))
                up = nrm.normalized()
                v_env = _smoothstep(0.0, 0.18, v) * (1.0 - _smoothstep(0.82, 1.0, v))
                th = 0.0016 + 0.0023 * u_env * v_env
                rt.append(loc + up * th)
                rb.append(loc + up * 0.0002)
            tp_r.append(rt)
            bp_r.append(rb)
        rib_objs.append(_build_conformed_grid_solid(
            f"Glove_MetaRib_{ri}_L", tp_r, bp_r, mats["rubber"], col,
            uv_td=9.5, smooth_angle_deg=38.0, weighted_normal=True,
        ))
    ribs_obj = cu.join_objects(rib_objs, "Glove_DorsalRibs_L")

    stitch_pts = [p + n * 0.00125 for p, n in zip(perim_pts, perim_nrms)]
    stitch_pts.append(stitch_pts[0])
    return armor_obj, collar_obj, back_panel_obj, ribs_obj, stitch_pts


# ---------------------------------------------------------------------------
# 6. Segmented Dorsal Finger & Thumb Bumper Pads + Thumb-Crotch Saddle
# ---------------------------------------------------------------------------

def _build_curved_bumper_pad(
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
    h, fwd, side, up = frame["head"], frame["fwd"], frame["side"], frame["up"]
    length = frame["length"]
    nu = 10
    nv = max(10, ribs * 6)

    top_pts, bot_pts = [], []
    for i in range(nu):
        u = i / (nu - 1)
        ang = math.radians(-ang_half_deg + 2.0 * ang_half_deg * u)
        rad_dir = (up * math.cos(ang) + side * math.sin(ang)).normalized()
        u_env = _smoothstep(0.0, 0.20, u) * (1.0 - _smoothstep(0.80, 1.0, u))
        row_t, row_b = [], []
        for j in range(nv):
            v = j / (nv - 1)
            t_cur = t0 + (t1 - t0) * v
            base_pt = h + fwd * (t_cur * length)
            loc, nrm, _idx, _d = shell_bvh.ray_cast(base_pt + rad_dir * 0.036, -rad_dir, 0.045)
            if loc is None:
                loc, nrm, _, _ = shell_bvh.find_nearest(base_pt + rad_dir * 0.014)
            n = nrm.normalized()
            v_env = _smoothstep(0.0, 0.14, v) * (1.0 - _smoothstep(0.86, 1.0, v))
            if ribs > 1:
                rib_phase = (v * ribs) % 1.0
                rib_prof = 0.40 + 0.60 * (math.sin(rib_phase * math.pi) ** 0.50)
            else:
                rib_prof = math.sin(v * math.pi) ** 0.45
            thick = 0.00065 + thick_max * u_env * v_env * rib_prof
            row_t.append(loc + n * thick)
            # Seated -0.75 mm into glove shell (STILL >= +1.5 mm OUTSIDE 00_base_body!)
            row_b.append(loc - n * 0.00075)
        top_pts.append(row_t)
        bot_pts.append(row_b)

    return _build_conformed_grid_solid(
        name, top_pts, bot_pts, mat, col, uv_td=9.5, smooth_angle_deg=38.0, weighted_normal=True
    )


def create_finger_guards_left(
    shell_bvh: BVHTree,
    bones: dict[str, dict],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, bpy.types.Object]:
    frames = _compute_finger_frames(bones)
    pad_objs: list[bpy.types.Object] = []

    # Heavy segmented breacher dorsal finger bumper pads matching left_profile.jpg!
    finger_specs = [
        ("Index", 1, 0.24, 0.90, 52.0, 0.0034, 3, "rubber"),
        ("Index", 2, 0.14, 0.84, 48.0, 0.0026, 2, "rubber"),
        ("Middle", 1, 0.26, 0.90, 52.0, 0.0037, 3, "rubber"),
        ("Middle", 2, 0.14, 0.84, 48.0, 0.0028, 2, "rubber"),
        ("Ring", 1, 0.24, 0.90, 52.0, 0.0034, 3, "rubber"),
        ("Ring", 2, 0.14, 0.84, 48.0, 0.0026, 2, "rubber"),
        ("Pinky", 1, 0.22, 0.88, 50.0, 0.0030, 2, "rubber"),
        ("Pinky", 2, 0.14, 0.82, 46.0, 0.0023, 2, "rubber"),
        # Thumb dorsal armored knuckle pad across MCP/IP
        ("Thumb", 2, 0.16, 0.78, 44.0, 0.0028, 2, "rubber"),
    ]
    for fn, seg, t0, t1, hdeg, thk, ribs, mkey in finger_specs:
        pad = _build_curved_bumper_pad(
            f"Glove_FingerPad_{fn}{seg}_L",
            shell_bvh,
            frames[f"{fn}{seg}"],
            t0, t1, hdeg, thk, ribs,
            mats[mkey], col,
        )
        # RIGID single-phalanx vertex group -> zero rubbery bend/stretch during fist curl!
        bn = f"mixamorig:LeftHand{fn}{seg}"
        vg = pad.vertex_groups.new(name=bn)
        vg.add(list(range(len(pad.data.vertices))), 1.0, "REPLACE")
        pad_objs.append(pad)

    joined_pads = cu.join_objects(pad_objs, "Glove_FingerGuards_L")
    cu.apply_smooth_by_angle(joined_pads, angle_deg=42.0, weighted_normal=True)

    # Reinforced leather thumb-crotch saddle overlay around concave web
    glove_obj = bpy.data.objects["Jax_Glove_L"]
    bm_s = bmesh.new()
    bm_s.from_mesh(glove_obj.data)
    bm_s.verts.ensure_lookup_table()
    bm_s.faces.ensure_lookup_table()
    # Center saddle strictly inside the concave thumb-index web (CLEAR of Glove_KnuckleCollar_L!)
    th1_t = bones["mixamorig:LeftHandThumb1"]["tail"]
    idx1_h = bones["mixamorig:LeftHandIndex1"]["head"]
    saddle_cen = th1_t.lerp(idx1_h, 0.36) + Vector((-0.008, -0.004, -0.008))

    sel_faces = []
    for f in bm_s.faces:
        if f.material_index == 2:
            continue
        c = f.calc_center_median()
        if c.z > 1.572 or c.x > (idx1_h.x - 0.017) or c.x < 0.855:
            continue  # stay strictly clear of rigid knuckle guard/collar & cuff!
        dx = (c.x - saddle_cen.x) / 0.024
        dy = (c.y - saddle_cen.y) / 0.018
        dz = (c.z - saddle_cen.z) / 0.018
        if (dx * dx + dy * dy + dz * dz) <= 1.0 and f.normal.y < 0.15:
            sel_faces.append(f)

    sel_set = set(sel_faces)
    visited_c, best_comp = set(), []
    for sf in sel_faces:
        if sf in visited_c:
            continue
        comp, q = [], [sf]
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

    # Drop any pinch corner vertices/faces (where a vertex belongs to >=2 disconnected face fans)
    # so extrude_face_region produces a strictly 0 non-manifold closed shell!
    sel_set = set(sel_faces)
    while sel_set:
        bad_v = None
        v_faces: dict[bmesh.types.BMVert, list[bmesh.types.BMFace]] = {}
        for f in sel_set:
            for v in f.verts:
                v_faces.setdefault(v, []).append(f)
        for v, flist in v_faces.items():
            # Count connected fans around v strictly within sel_set
            rem = set(flist)
            fans = 0
            while rem:
                fans += 1
                f0 = rem.pop()
                fq = [f0]
                while fq:
                    cf = fq.pop()
                    for e in cf.edges:
                        if v in e.verts:
                            for nf in e.link_faces:
                                if nf in rem:
                                    rem.remove(nf)
                                    fq.append(nf)
            if fans > 1:
                bad_v = v
                break
        if bad_v is None:
            break
        # Drop smallest fan(s) or all faces incident to pinch vertex
        for f in v_faces[bad_v]:
            sel_set.discard(f)
    sel_faces = list(sel_set)

    keep_v = {v.index for f in sel_faces for v in f.verts}
    bm_out = bmesh.new()
    vmap = {vi: bm_out.verts.new(bm_s.verts[vi].co.copy()) for vi in sorted(keep_v)}
    for f in sel_faces:
        try:
            bm_out.faces.new([vmap[v.index] for v in f.verts])
        except ValueError:
            pass
    bm_s.free()

    b_vs = [v for v in bm_out.verts if v.is_boundary]
    for _ in range(8):
        bmesh.ops.smooth_vert(bm_out, verts=b_vs, factor=0.55, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        for v in b_vs:
            loc, _nrm, _idx, _d = shell_bvh.find_nearest(v.co)
            if loc is not None:
                v.co = loc
    bmesh.ops.smooth_vert(bm_out, verts=list(bm_out.verts), factor=0.30, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    b_set = set(b_vs)
    for v in bm_out.verts:
        loc, nrm, _idx, _d = shell_bvh.find_nearest(v.co)
        if loc is not None:
            v.co = loc + nrm.normalized() * (0.00065 if v in b_set else 0.00130)

    bmesh.ops.recalc_face_normals(bm_out, faces=bm_out.faces)
    res_ext = bmesh.ops.extrude_face_region(bm_out, geom=list(bm_out.faces))
    inner_vs = [g for g in res_ext["geom"] if isinstance(g, bmesh.types.BMVert)]
    for v in inner_vs:
        loc, nrm, _idx, _d = shell_bvh.find_nearest(v.co)
        if loc is not None:
            v.co = loc - nrm.normalized() * 0.00060  # >=1.25 mm rim height -> zero sub-1e-8 faces!
    bmesh.ops.recalc_face_normals(bm_out, faces=bm_out.faces)
    cmesh = bpy.data.meshes.new("Glove_ThumbCrotch_L")
    bm_out.to_mesh(cmesh)
    bm_out.free()
    crotch_obj = bpy.data.objects.new("Glove_ThumbCrotch_L", cmesh)
    col.objects.link(crotch_obj)
    crotch_obj.data.materials.append(mats["leather"])
    sub_c = crotch_obj.modifiers.new("Subsurf", "SUBSURF")
    sub_c.levels = 1
    sub_c.render_levels = 1
    cu._activate_single(crotch_obj)
    bpy.ops.object.modifier_apply(modifier=sub_c.name)
    for p in crotch_obj.data.polygons:
        p.use_smooth = True
    cu.unwrap_and_normalize_uv(crotch_obj, target_texel_density=8.5)

    return joined_pads, crotch_obj


# ---------------------------------------------------------------------------
# 7. Reinforced Palm Grip Overlay & Cushion Pads (Jax Male Hand Proportions)
# ---------------------------------------------------------------------------

def create_palm_pads_left(
    shell_bvh: BVHTree,
    bones: dict[str, dict],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, list[list[Vector]]]:
    stitch_loops: list[list[Vector]] = []
    wr_x = bones["mixamorig:LeftHand"]["head"].x
    idx_x = bones["mixamorig:LeftHandIndex1"]["head"].x
    idx_y = bones["mixamorig:LeftHandIndex1"]["head"].y
    pnk_y = bones["mixamorig:LeftHandPinky1"]["head"].y

    def _palmar_pad(
        name: str,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        thick: float,
        nu: int = 16,
        nv: int = 14,
        power: float = 2.8,
        bevel_band: float = 0.24,
        tilt_y: float = 0.0,
        mat_key: str = "palm",
        record_stitch: bool = False,
    ) -> bpy.types.Object:
        top_pts, bot_pts = [], []
        cx = 0.5 * (x_range[0] + x_range[1])
        rx = 0.5 * (x_range[1] - x_range[0])
        cy = 0.5 * (y_range[0] + y_range[1])
        ry = 0.5 * (y_range[1] - y_range[0])
        for i in range(nu):
            u = (i / (nu - 1)) * 2.0 - 1.0
            rt, rb = [], []
            for j in range(nv):
                v = (j / (nv - 1)) * 2.0 - 1.0
                blend = min(1.0, max(0.0, (power - 2.0) * 0.35))
                ex = v * math.sqrt(max(0.0, 1.0 - 0.5 * u * u))
                ey = u * math.sqrt(max(0.0, 1.0 - 0.5 * v * v))
                vv = ex * (1.0 - blend * 0.35) + v * (blend * 0.35)
                uu = ey * (1.0 - blend * 0.35) + u * (blend * 0.35)
                x = cx + vv * rx
                y = cy + uu * ry + vv * tilt_y
                loc, nrm = _raycast_palmar(shell_bvh, x, y)
                if loc is None:
                    loc, nrm, _, _ = shell_bvh.find_nearest(Vector((x, y, 1.535)))
                n = nrm.normalized()
                r_norm = min(1.0, math.sqrt(ex * ex + ey * ey))
                dist_edge = max(0.0, 1.0 - r_norm)
                prof = _smoothstep(0.0, bevel_band, dist_edge) ** 0.72
                th = 0.00075 + thick * prof
                rt.append(loc + n * th)
                rb.append(loc - n * 0.00085)
            top_pts.append(rt)
            bot_pts.append(rb)

        if record_stitch:
            loop = (
                [top_pts[i][1] for i in range(1, nu - 1, 2)]
                + [top_pts[nu - 2][j] for j in range(1, nv - 1, 2)]
                + [top_pts[i][nv - 2] for i in range(nu - 2, 0, -2)]
                + [top_pts[1][j] for j in range(nv - 2, 0, -2)]
            )
            cen_l = sum(loop, Vector()) / len(loop)
            inset = []
            for p in loop:
                q = cen_l.lerp(p, 0.86)
                lq, nq = _raycast_palmar(shell_bvh, q.x, q.y)
                if lq is not None and nq is not None:
                    inset.append(lq + nq.normalized() * (0.00075 + thick * 0.96 + 0.00045))
                else:
                    inset.append(q + Vector((0.0, 0.0, -0.0006)))
            inset.append(inset[0])
            stitch_loops.append(inset)

        return _build_conformed_grid_solid(
            name, top_pts, bot_pts, mats[mat_key], col, uv_td=8.5, smooth_angle_deg=52.0, weighted_normal=False
        )

    palm_main = _palmar_pad(
        "Glove_PalmMain_L", (wr_x + 0.022, idx_x - 0.004), (idx_y + 0.015, pnk_y + 0.004),
        thick=0.0017, nu=18, nv=16, power=3.0, bevel_band=0.20, mat_key="palm", record_stitch=True,
    )
    pad_thenar = _palmar_pad(
        "Glove_PalmThenar_L", (wr_x + 0.020, wr_x + 0.072), (idx_y - 0.002, idx_y + 0.032),
        thick=0.0022, nu=12, nv=12, power=2.4, bevel_band=0.40, tilt_y=-0.006, mat_key="leather",
    )
    pad_hypo = _palmar_pad(
        "Glove_PalmHypothenar_L", (wr_x + 0.016, wr_x + 0.080), (pnk_y - 0.026, pnk_y + 0.006),
        thick=0.0024, nu=12, nv=12, power=2.4, bevel_band=0.40, tilt_y=0.004, mat_key="leather",
    )
    pad_mcp = _palmar_pad(
        "Glove_PalmMCP_L", (idx_x - 0.024, idx_x + 0.004), (idx_y + 0.006, pnk_y + 0.006),
        thick=0.0019, nu=16, nv=8, power=3.2, bevel_band=0.28, mat_key="palm",
    )

    joined = cu.join_objects([palm_main, pad_thenar, pad_hypo, pad_mcp], "Glove_PalmPads_L")
    for p in joined.data.polygons:
        p.use_smooth = True
    return joined, stitch_loops


# ---------------------------------------------------------------------------
# 8. Heavy Stitched Neoprene Cuff Band, Velcro Loop & Cinch Strap Tab + Pull-Loop
# ---------------------------------------------------------------------------

def create_wrist_strap_left(
    shell_bvh: BVHTree,
    cuff_cen: Vector,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, list[list[Vector]]]:
    stitch_loops: list[list[Vector]] = []
    cy, cz = float(cuff_cen.y), float(cuff_cen.z)

    # 1. Thick stitched neoprene wrist cuff collar band (X = 0.780..0.832, 52 mm wide)
    n_ang, n_x = 44, 7
    x0, x1 = 0.780, 0.832
    bm = bmesh.new()
    outer_r, inner_r = [], []
    for i in range(n_ang):
        ang = 2.0 * math.pi * i / n_ang
        ry, rz = math.cos(ang), math.sin(ang)
        ro, ri = [], []
        for j in range(n_x):
            v = j / (n_x - 1)
            x = x0 + (x1 - x0) * v
            origin = Vector((x, cy + ry * 0.075, cz + rz * 0.075))
            d = Vector((0.0, -ry, -rz)).normalized()
            loc, nrm, _idx, _d = shell_bvh.ray_cast(origin, d, 0.11)
            if loc is None:
                loc, nrm, _, _ = shell_bvh.find_nearest(Vector((x, cy + ry * 0.032, cz + rz * 0.026)))
            n = nrm.normalized()
            edge_bev = _smoothstep(0.0, 0.18, v) * (1.0 - _smoothstep(0.82, 1.0, v))
            ro.append(bm.verts.new(loc + n * (0.0010 + 0.0019 * edge_bev)))
            ri.append(bm.verts.new(loc - n * 0.0008))
        outer_r.append(ro)
        inner_r.append(ri)

    for i in range(n_ang):
        ni = (i + 1) % n_ang
        for j in range(n_x - 1):
            bm.faces.new((outer_r[i][j], outer_r[ni][j], outer_r[ni][j + 1], outer_r[i][j + 1]))
            bm.faces.new((inner_r[i][j], inner_r[i][j + 1], inner_r[ni][j + 1], inner_r[ni][j]))
        bm.faces.new((inner_r[i][0], inner_r[ni][0], outer_r[ni][0], outer_r[i][0]))
        bm.faces.new((outer_r[i][n_x - 1], outer_r[ni][n_x - 1], inner_r[ni][n_x - 1], inner_r[i][n_x - 1]))
    # Distal & proximal perimeter stitch rings on wrist cuff (capture BEFORE bm.free()!)
    # Seated directly on top of the flat beveled collar interior (x=0.786 / 0.825 -> ZERO rim clip!)
    for ring_idx, x_tgt in ((1, 0.7855), (n_x - 2, 0.8245)):
        lifted = []
        for i in range(n_ang):
            ang = 2.0 * math.pi * i / n_ang
            ry, rz = math.cos(ang), math.sin(ang)
            origin = Vector((x_tgt, cy + ry * 0.075, cz + rz * 0.075))
            d = Vector((0.0, -ry, -rz)).normalized()
            loc, nrm, _idx, _d = shell_bvh.ray_cast(origin, d, 0.11)
            if loc is None:
                loc, nrm, _, _ = shell_bvh.find_nearest(Vector((x_tgt, cy + ry * 0.032, cz + rz * 0.026)))
            n = nrm.normalized()
            lifted.append(loc + n * 0.00295)
        lifted.append(lifted[0])
        stitch_loops.append(lifted)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    cmesh = bpy.data.meshes.new("Glove_WristCollar_L")
    bm.to_mesh(cmesh)
    bm.free()
    collar_obj = bpy.data.objects.new("Glove_WristCollar_L", cmesh)
    col.objects.link(collar_obj)
    collar_obj.data.materials.append(mats["neoprene"])
    cu.apply_smooth_by_angle(collar_obj, angle_deg=42.0, weighted_normal=True)
    cu.unwrap_and_normalize_uv(collar_obj, target_texel_density=8.0)

    def _wrist_arc_patch(
        name: str,
        x_span: tuple[float, float],
        ang_span: tuple[float, float],
        thick_fn,
        mat: bpy.types.Material,
        nu: int = 28,
        nv: int = 10,
        base_lift: float = 0.0022,
    ) -> tuple[bpy.types.Object, list[Vector]]:
        tp, bp = [], []
        for i in range(nu):
            u = i / (nu - 1)
            ang = math.radians(ang_span[0] + (ang_span[1] - ang_span[0]) * u)
            ry, rz = math.cos(ang), math.sin(ang)
            taper = 1.0 - 0.14 * _smoothstep(0.78, 1.0, u)
            xm = 0.5 * (x_span[0] + x_span[1])
            xh = 0.5 * (x_span[1] - x_span[0]) * taper
            rt, rb = [], []
            for j in range(nv):
                v = j / (nv - 1)
                x = xm + (v * 2.0 - 1.0) * xh
                origin = Vector((x, cy + ry * 0.080, cz + rz * 0.080))
                d = Vector((0.0, -ry, -rz)).normalized()
                loc, nrm, _idx, _d = shell_bvh.ray_cast(origin, d, 0.115)
                if loc is None:
                    loc, nrm, _, _ = shell_bvh.find_nearest(Vector((x, cy + ry * 0.032, cz + rz * 0.026)))
                n = nrm.normalized()
                th = thick_fn(u, v)
                rt.append(loc + n * (base_lift + th))
                rb.append(loc + n * (base_lift - 0.0010))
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

    # 2. Velcro loop bed across dorsal-ulnar-radial wrist (14..172 deg)
    velcro_obj, _ = _wrist_arc_patch(
        "Glove_WristVelcro_L", (0.789, 0.822), (14.0, 172.0),
        lambda u, v: 0.0010, mats["velcro"], nu=24, nv=6, base_lift=0.0022,
    )

    # 3. Heavy molded rubberized TPR Velcro cinch strap tab with 4 crisp grip ribs!
    def _strap_thick(u: float, v: float) -> float:
        u_env = _smoothstep(0.0, 0.06, u) * (1.0 - _smoothstep(0.92, 1.0, u))
        v_env = _smoothstep(0.0, 0.14, v) * (1.0 - _smoothstep(0.86, 1.0, v))
        base = 0.0019 + 0.0022 * _smoothstep(0.56, 0.76, u)
        rib = 0.0
        if 0.64 <= u <= 0.94:
            phase = ((u - 0.64) / 0.30) * 4.0
            frac = phase - math.floor(phase)
            rib = 0.0021 * (math.sin(frac * math.pi) ** 0.42)
        return (base + rib) * max(0.38, u_env * v_env)

    tab_obj, tab_loop = _wrist_arc_patch(
        "Glove_WristTab_L", (0.790, 0.821), (18.0, 152.0),
        _strap_thick, mats["rubber"], nu=44, nv=10, base_lift=0.0029,
    )
    stitch_loops.append(tab_loop)

    # 4. Sleek rounded U-arch palmar webbing pull-loop tucked neatly under proximal cuff rim
    lp, _np, _ip, _dp = shell_bvh.ray_cast(Vector((0.779, cy, cz - 0.075)), Vector((0.0, 0.0, 1.0)), 0.10)
    if lp is None:
        lp, _np, _, _ = shell_bvh.find_nearest(Vector((0.779, cy, cz - 0.028)))
    loop_pts = []
    for k in range(15):
        t = k / 14.0
        ang = math.pi * t
        px = 0.005 - 0.015 * math.sin(ang)
        py = -0.0075 * math.cos(ang)
        pz = -0.0012 * math.sin(ang) + 0.0005 * (1.0 - math.sin(ang))
        loop_pts.append(lp + Vector((px, py, pz)))
    pull_loop = _create_clean_quad_strap(
        "Glove_PullLoop_L", loop_pts,
        [Vector((0.0, 0.0, -1.0))] * len(loop_pts),
        width=0.0046, thickness=0.0022, mat=mats["rubber"], col=col,
    )

    joined = cu.join_objects([collar_obj, velcro_obj, tab_obj, pull_loop], "Glove_WristStrap_L")
    cu.apply_smooth_by_angle(joined, angle_deg=38.0, weighted_normal=True)
    return joined, stitch_loops


# ---------------------------------------------------------------------------
# 9. Skin Weighting, Firewall (th_bad=0, WORLD_BAD_LR=[]), Base-Body BVH Guard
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
            if g.weight > 1e-5:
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
    smooth_vs = [
        vi for vi, p in enumerate(coords)
        if (0.795 <= p.x <= 0.875) or (0.855 <= p.x <= 0.945 and p.y <= -0.010)
    ]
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

    th_scrubbed = 0
    for vi, p in enumerate(coords):
        d = w_list[vi]
        # Smooth cuff blend to 100% LeftForeArm proximally
        if p.x <= 0.822:
            fa_mix = 1.0 - _smoothstep(0.806, 0.822, p.x)
            if fa_mix > 0.0:
                nd = {bn: bw * (1.0 - fa_mix) for bn, bw in d.items()}
                nd["mixamorig:LeftForeArm"] = nd.get("mixamorig:LeftForeArm", 0.0) + fa_mix
                d = nd
        # Strict dorsal wrist Thumb1 firewall (zero diagonal dorsal crease in fist curl!)
        if p.x <= wr_x + 0.036 and p.z >= wr_z - 0.014:
            keep_th = _smoothstep(wr_x + 0.018, wr_x + 0.036, p.x)
            if p.z < wr_z - 0.008:
                zb = _smoothstep(wr_z - 0.014, wr_z - 0.008, p.z)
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
    return {"dorsal_wrist_thumb_scrubbed": th_scrubbed, "laplacian_smoothed_verts": len(smooth_vs)}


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
        d = {}
        for g in sv.groups:
            if g.weight > 1e-4:
                bn = s_vg.get(g.group, "")
                if bn.startswith("mixamorig:LeftHand") or bn == "mixamorig:LeftForeArm":
                    d[bn] = float(g.weight)
        # Enforce strict dorsal wrist Thumb1 firewall on overlays too!
        if v.co.x <= wr_x + 0.018 and v.co.z >= wr_z - 0.010:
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
    return dup


# ---------------------------------------------------------------------------
# 10. Quantitative Audits (Mirror, 15/15 Bones, Weights, Base-Body BVH)
# ---------------------------------------------------------------------------

def verify_mirror_symmetry(obj_l: bpy.types.Object, obj_r: bpy.types.Object) -> float:
    assert len(obj_l.data.vertices) == len(obj_r.data.vertices), f"Vert mismatch {obj_l.name} vs {obj_r.name}"
    max_err = 0.0
    for vl, vr in zip(obj_l.data.vertices, obj_r.data.vertices):
        err = (Vector((-vl.co.x, vl.co.y, vl.co.z)) - vr.co).length
        if err > max_err:
            max_err = err
    return round(max_err * 1000.0, 6)


def verify_bone_centering(mesh_obj: bpy.types.Object, bones: dict[str, dict], side: str) -> dict:
    bvh = cu.build_bvh_from_object(mesh_obj, evaluated=True)
    report = {}
    all_inside = True
    max_lat_off_mm = 0.0
    for fn in FINGERS:
        for seg in (1, 2, 3):
            bn = f"mixamorig:{side}Hand{fn}{seg}"
            b = bones[bn]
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
                rp, rn = (p_pos - mid).length, (p_neg - mid).length
                lat_off_mm = round(abs(rp - rn) * 0.5 * 1000.0, 2)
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


def audit_weights(objs: list[bpy.types.Object], bones: dict[str, dict]) -> dict:
    wr_l = bones["mixamorig:LeftHand"]["head"]
    wr_x, wr_z = abs(wr_l.x), wr_l.z
    deform_names = set(bones.keys())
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
                if g.weight > 1e-5 and vg_names.get(g.group, "") in deform_names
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
            if (wr_x - 0.045) <= ax <= (wr_x + 0.016) and wp.z >= wr_z - 0.008:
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
        pen = 0
        min_clr_mm = 999.0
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
    print("[jax-gloves] Loading Jax 00_base_body/base_body.blend read-only...")
    data = load_base_hand_data()

    cu.reset_scene(enable_extensions=False)
    col = cu.ensure_collection(COLLECTION_NAME)
    mats = create_materials()

    print("[jax-gloves] Building heavy breacher Left glove shell (+X)...")
    glove_l, shell_bvh, wrist_meta, shell_clr, cuff_info, raw_bvh, sub_bvh, full_bvh = create_glove_shell_left(data, mats, col)

    print("[jax-gloves] Building hard molded 4-dome knuckle guard + collar + ripstop back panel + metacarpal ribs...")
    knuckle_l, k_collar_l, back_panel_l, d_ribs_l, k_stitch = create_knuckle_armor_left(shell_bvh, data["bones"], mats, col)

    print("[jax-gloves] Building segmented dorsal finger/thumb bumper pads + thumb-crotch saddle...")
    fingers_l, crotch_l = create_finger_guards_left(shell_bvh, data["bones"], mats, col)

    print("[jax-gloves] Building reinforced diamond-grip palm overlay & cushions...")
    palms_l, palm_stitches = create_palm_pads_left(shell_bvh, data["bones"], mats, col)

    print("[jax-gloves] Building stitched neoprene cuff band, Velcro bed, cinch strap tab & pull-loop...")
    strap_l, strap_stitches = create_wrist_strap_left(shell_bvh, cuff_info["cuff_cen"], mats, col)

    print("[jax-gloves] Building raised quad/tri saddle-stitching (0 ngons)...")
    k_stitch_l = _create_clean_stitch_line("Glove_KnuckleStitch_L", k_stitch, shell_bvh, mat=mats["stitch"], col=col)
    body_stitch_objs = [
        _create_clean_stitch_line(f"_st_{i}", poly, shell_bvh, mat=mats["stitch"], col=col)
        for i, poly in enumerate(palm_stitches + strap_stitches)
        if len(poly) >= 2
    ]
    stitch_l = cu.join_objects(body_stitch_objs, "Glove_Stitches_L")

    # Apply skinning weights BEFORE push/mirror so every vertex carries exact Mixamo groups
    print("[jax-gloves] Skinning Left glove shell + rigid armor + overlays (WORLD_BAD_LR==[], th_bad==0)...")
    shell_w_info = refine_glove_shell_weights_left(glove_l, data["bones"])
    # Rigid 100% LeftHand on knuckle guard plate, leather anchor collar, its stitch ring, back panel & ribs!
    for rigid_obj in (knuckle_l, k_collar_l, k_stitch_l, back_panel_l, d_ribs_l):
        assign_rigid_bone(rigid_obj, "mixamorig:LeftHand")
    # Note: fingers_l already has exact 100% single-phalanx rigid weights per bumper pad!
    for ov in (crotch_l, palms_l, strap_l, stitch_l):
        transfer_weights_from_shell(ov, glove_l, data["bones"])

    overlays_l = [knuckle_l, k_collar_l, k_stitch_l, back_panel_l, d_ribs_l, fingers_l, crotch_l, palms_l, strap_l, stitch_l]
    # Hard guarantee: zero overlay/armor/pad/strap/stitch verts penetrate 00_base_body!
    overlay_pushed = push_overlays_outside_base_body(overlays_l, (sub_bvh, raw_bvh, full_bvh), min_clear=0.0009)
    overlay_bvh_audit = audit_overlays_vs_base_body(overlays_l, (sub_bvh, raw_bvh, full_bvh))

    left_objs = [glove_l] + overlays_l

    # Apply WeightedNormal/Bevel modifiers cleanly before mirroring
    for o in left_objs:
        for mod in list(o.modifiers):
            if mod.type in ("WEIGHTED_NORMAL", "BEVEL"):
                cu._activate_single(o)
                bpy.ops.object.modifier_apply(modifier=mod.name)

    print("[jax-gloves] Mirroring Left (+X) -> Right (-X) mathematically (0.000 mm err)...")
    right_objs = [mirror_object_to_right(o, col) for o in left_objs]
    glove_r = right_objs[0]

    all_objs = left_objs + right_objs
    stats = {}
    mirror_errs = {}
    for ol, or_ in zip(left_objs, right_objs):
        mirror_errs[ol.name[:-2]] = verify_mirror_symmetry(ol, or_)

    for o in all_objs:
        st = cu.sanitize_mesh(o, merge_dist=1e-6, apply_scale=True, remove_unused_materials=True, purge_orphans=False)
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
        print(f"  [mesh] {o.name:24s}: v={st['verts']:5d} p={st['polys']:5d} q={quads:5d} t={tris:4d} ng={ngons} nm={nm} za={za} lv={lv}")
        if nm > 0 or za > 0 or lv > 0 or ngons > 0:
            raise RuntimeError(f"Topology failure on {o.name}: nm={nm} za={za} lv={lv} ngons={ngons}")

    # Enforce PBR invariants on all materials + pack images + purge orphans
    for m in bpy.data.materials:
        cu.enforce_pbr_invariants(m)
    for img in bpy.data.images:
        if img.source == "FILE" and not img.packed_file:
            img.pack()
    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    # Quantitative verification audits
    max_mirror_err = max(mirror_errs.values())
    chk_l = verify_bone_centering(glove_l, data["bones"], "Left")
    chk_r = verify_bone_centering(glove_r, data["bones"], "Right")
    w_audit = audit_weights(all_objs, data["bones"])

    print(f"[jax-gloves] Max mirror err across all 9 L<->R pairs: {max_mirror_err} mm")
    print(f"[jax-gloves] Left  15/15 finger bones inside: {chk_l['all_15_bones_inside']} ({chk_l['bones_inside_count']}/15, max_lat_off={chk_l['max_lateral_center_offset_mm']} mm)")
    print(f"[jax-gloves] Right 15/15 finger bones inside: {chk_r['all_15_bones_inside']} ({chk_r['bones_inside_count']}/15, max_lat_off={chk_r['max_lateral_center_offset_mm']} mm)")
    print(f"[jax-gloves] Shell clearance vs 00_base_body: {shell_clr}")
    print(f"[jax-gloves] Overlays BVH penetration total: {overlay_bvh_audit['total_overlay_penetration_verts']} (pushed: {overlay_pushed})")
    print(f"[jax-gloves] Weight audit: {w_audit}")

    assert max_mirror_err == 0.0, f"Mirror err nonzero: {mirror_errs}"
    assert chk_l["all_15_bones_inside"] and chk_r["all_15_bones_inside"], "Not all 15/15 finger bones inside!"
    assert w_audit["all_clean"], f"Weight hygiene failed: {w_audit}"
    assert shell_clr["base_body_penetration_verts"] == 0, "Glove shell penetrated base_body!"
    assert overlay_bvh_audit["total_overlay_penetration_verts"] == 0, f"Overlay penetrated base_body: {overlay_bvh_audit}"

    l_all_pts = [o.matrix_world @ Vector(c) for o in left_objs for c in o.bound_box]
    r_all_pts = [o.matrix_world @ Vector(c) for o in right_objs for c in o.bound_box]

    meta = {
        "asset": "Jax 'Rhino' Okafor (#05, 1.95 m) — Wave 2A Heavy Matte-Black Hard-Knuckle Armored Breacher Gloves",
        "collection": COLLECTION_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "swatch_hex": "#2D2D2C",
        "wrist_cuff_datum": wrist_meta,
        "base_body_clearance_left": shell_clr,
        "overlay_bvh_audit_left": overlay_bvh_audit,
        "overlay_firewall_pushed_left": overlay_pushed,
        "bounds_left_m": {
            "min": [round(min(p[k] for p in l_all_pts), 5) for k in range(3)],
            "max": [round(max(p[k] for p in l_all_pts), 5) for k in range(3)],
        },
        "bounds_right_m": {
            "min": [round(min(p[k] for p in r_all_pts), 5) for k in range(3)],
            "max": [round(max(p[k] for p in r_all_pts), 5) for k in range(3)],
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
        "unpacked_images": [img.name for img in bpy.data.images if img.source == "FILE" and not img.packed_file],
        "textures": sorted(p.name for p in TEX_DIR.glob("*.png")),
        "materials": sorted(m.name for m in bpy.data.materials),
        "meshes": stats,
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    print(
        f"[jax-gloves] SAVED {OUT_BLEND} "
        f"({meta['total_verts']}v, {meta['total_polys']}p, nm=0, za=0, lv=0, ngons=0, err={max_mirror_err} mm)"
    )


if __name__ == "__main__":
    main()
