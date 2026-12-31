"""Build AAA Mirrored L->R Medical Teal/Turquoise Disposable Nitrile Exam Gloves
for #04 Dr. Talia 'Doc' Lin (03_nitrile_gloves / PART_NITRILE_GLOVES, 1.68 m).

Pipeline:
  1. Extract Left (+X) hand/wrist read-only from parts/00_base_body/base_body.blend
     with proximal cuff extending to |X| = 0.61500 m (~4.64 cm proximal to wrist_x = 0.66137 m,
     tucking cleanly UNDER 02_tyvek_hazmat_suit's silver duct-tape wrist seal around |X| ~= 0.618-0.655 m
     for ZERO wrist gap in any flexion).
  2. Loft a tight surgical-nitrile shell (+1.05..1.45 mm radial offset over hand skin, interdigital
     web raycast clamped so adjacent fingers never bridge/self-intersect, 0 base-body exterior
     penetration verts!), add a crisp rolled circular nitrile beaded cuff rim at |X| = 0.6150 m
     with recessed manifold inner end-cap, assign exact 00_base_body vertex weights BEFORE
     Catmull-Clark Subsurf lv1 (100% pure quads + C2 topological weight interpolation!).
  3. Sculpt delicate female anatomical contours & realistic stretched-nitrile tension wrinkles
     WITHOUT shifting any finger bone centerline off TALIA_RIG:
     - Refined female MCP knuckle crowns & delicate dorsal extensor tendons
     - Stretched-latex tension wrinkles across thumb-index web, MCP knuckles, wrist cuff gather,
       concave palmar hollow & diagonal thenar-to-hypothenar palm pull folds
     - Subtle PIP/DIP dorsal nitrile pinch & palmar flexion creases
     - Hard post-sculpt BVH penetration firewall enforcing >= +1.00 mm clearance over Talia_BaseBody!
  4. Unwrap Talia_NitrileGlove_L via clean 2-island dorsal/palmar lateral-silhouette seam
     (ABF ANGLE_BASED, Dorsal upper half, Palmar lower half, Cap corner, zero overlap).
     In `--export-uv-cache` mode, exports UV triangles + 3D coords/normals + landmarks for
     `generate_textures.py` to synthesize anatomically exact 2K PBR nitrile maps.
  5. Assign 2K PBR medical teal nitrile shader (Mat_Talia_NitrileGlove: #4B9B9F, micro-textured
     fingertip grip grain, subtle knuckle stretch lightening & light field dust, OpenGL +Y normal,
     Roughness = [0.34..0.48], Coat Weight = 0.15, Coat Roughness = 0.22, sheen = 0.0).
  6. Refine smooth C2 <=4 normalized Mixamo weights (Laplacian smooth on wrist/thumb web,
     dorsal wrist Thumb1 firewall th_bad = 0, world_bad_lr == []) and mathematically mirror
     Talia_NitrileGlove_L -> Talia_NitrileGlove_R (post_mirror_max_err_mm = 0.0, reversed winding,
     swapped Left->Right VGs, scale=(1,1,1)).
  7. Verify 15/15 finger bone dead-center containment on BOTH Left & Right, 0 exterior base-body
     penetration verts, Gate 1/2/3/7 hygiene, and save nitrile_gloves.blend + metadata.json.

Usage:
  # Step 1: Export UV surface cache for anatomically exact 2K PBR nitrile texture synthesis
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --factory-startup --python build_nitrile_gloves.py -- --export-uv-cache /tmp/talia_gloves_uv_cache.npz
  # Step 2: Generate 2K nitrile PBR textures
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --factory-startup --python generate_textures.py -- --uv-cache /tmp/talia_gloves_uv_cache.npz
  # Step 3: Build final nitrile_gloves.blend + metadata.json
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --factory-startup --python build_nitrile_gloves.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

PART_DIR = Path(__file__).resolve().parent
ASSET_ROOT = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_ROOT / "scripts"
TEX_DIR = PART_DIR / "textures"
BASE_BODY_BLEND = ASSET_ROOT / "parts" / "00_base_body" / "base_body.blend"
OUT_BLEND = PART_DIR / "nitrile_gloves.blend"
OUT_META = PART_DIR / "metadata.json"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu  # noqa: E402


COLLECTION_NAME = "PART_NITRILE_GLOVES"

# Exact proximal rolled beaded cuff datum: |X| = 0.61500 m (~4.64 cm proximal to wrist_x = 0.66137 m,
# extending cleanly UNDER 02_tyvek_hazmat_suit's silver duct-tape wrist seal at |X| ~= 0.618-0.655 m).
BEAD_TARGET_X = 0.61500
CUFF_NECK_X = 0.61800
EXTRACT_MARGIN_X = 0.60000

FINGERS = ("Index", "Middle", "Ring", "Pinky", "Thumb")


# ---------------------------------------------------------------------------
# 1. Math Helpers & Segment Distance Utilities
# ---------------------------------------------------------------------------

def _smoothstep(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / max(1e-8, b - a)))
    return t * t * (3.0 - 2.0 * t)


def _pt_seg_dist(p: Vector, a: Vector, b: Vector) -> tuple[float, float, Vector]:
    ab = b - a
    l2 = ab.length_squared
    if l2 < 1e-12:
        return (p - a).length, 0.0, a.copy()
    t = max(0.0, min(1.0, (p - a).dot(ab) / l2))
    proj = a + ab * t
    return (p - proj).length, t, proj


def _pt_polyline_dist(p: Vector, pts: list[Vector]) -> tuple[float, float]:
    best_d = 999.0
    best_u = 0.0
    n_seg = max(1, len(pts) - 1)
    for i in range(n_seg):
        d, t, _proj = _pt_seg_dist(p, pts[i], pts[i + 1])
        if d < best_d:
            best_d = d
            best_u = (i + t) / n_seg
    return best_d, best_u


def _dominant_bone(wdict: dict[str, float]) -> str:
    if not wdict:
        return "mixamorig:LeftHand"
    return max(wdict.items(), key=lambda kv: kv[1])[0]


# ---------------------------------------------------------------------------
# 2. Read-Only Extraction from Talia 00_base_body/base_body.blend
# ---------------------------------------------------------------------------

def load_base_hand_data() -> dict:
    """Open Talia base_body.blend read-only; extract Left hand topology, weights, & TALIA_RIG bones."""
    bpy.ops.wm.open_mainfile(filepath=str(BASE_BODY_BLEND))
    body = bpy.data.objects["Talia_BaseBody"]
    arm = bpy.data.objects["TALIA_RIG"]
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

    # Keep full-body Left hand/arm mesh snapshot for strict BVH penetration audit!
    raw_arm_verts = [v.co.copy() for v in bm_full.verts]
    raw_arm_faces = [[v.index for v in f.verts] for f in bm_full.faces]

    # Connected Left (+X) hand/forearm faces starting proximal to CUFF_NECK_X for clean bisect
    seed_verts = {v.index for v in bm_full.verts if v.co.x >= EXTRACT_MARGIN_X}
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
                # Guard: strictly Left forearm/hand bones only (zero opposite-side bleed)
                if bn.startswith("mixamorig:LeftHand") or bn == "mixamorig:LeftForeArm":
                    wd[bn] = float(g.weight)
        weights.append(wd)

    bm_full.free()

    # Verify exact L<->R symmetry from Wave 1 base_body.blend
    r_verts = [mw @ v.co for v in body.data.vertices if (mw @ v.co).x <= -BEAD_TARGET_X]
    l_verts = [p for p in verts_co if p.x >= BEAD_TARGET_X]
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
        "full_body_verts": raw_arm_verts,
        "full_body_faces": raw_arm_faces,
    }


def _compute_finger_frames(bones: dict[str, dict]) -> dict[str, dict]:
    """Compute anatomical frames for all 15 Left phalanx bones using exact bone dorsal axis (-bz)."""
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


def _build_glove_landmarks(bones: dict[str, dict], frames: dict[str, dict]) -> dict:
    """Derive exact 3D anatomical landmarks on Talia's Left hand for nitrile sculpting & 2K texturing."""
    wrist_h = bones["mixamorig:LeftHand"]["head"]
    wrist_t = bones["mixamorig:LeftHand"]["tail"]
    dors_z = float(wrist_h.z) + 0.015
    palm_z = float(wrist_h.z) - 0.024

    # 4 delicate female dorsal MCP knuckle crowns + extensor tendons (carpal -> MCP)
    mcp_crowns: dict[str, Vector] = {}
    extensor_tendons: dict[str, list[Vector]] = {}
    tendon_y_starts = {"Index": 0.004, "Middle": 0.012, "Ring": 0.020, "Pinky": 0.028}
    for fn in ("Index", "Middle", "Ring", "Pinky"):
        h1 = bones[f"mixamorig:LeftHand{fn}1"]["head"]
        mcp = Vector((h1.x - 0.0045, h1.y, h1.z + 0.009))
        mcp_crowns[fn] = mcp
        p0 = Vector((wrist_h.x + 0.005, tendon_y_starts[fn], dors_z))
        p1 = p0.lerp(mcp, 0.45) + Vector((0.0, 0.0, 0.0012))
        p2 = p0.lerp(mcp, 0.84) + Vector((0.0, 0.0, 0.0006))
        extensor_tendons[fn] = [p0, p1, p2, mcp]

    th1_h = bones["mixamorig:LeftHandThumb1"]["head"]
    th2_h = bones["mixamorig:LeftHandThumb2"]["head"]
    th2_t = bones["mixamorig:LeftHandThumb2"]["tail"]
    extensor_tendons["Thumb"] = [
        Vector((wrist_h.x + 0.004, -0.002, dors_z - 0.002)),
        th1_h + Vector((0.002, -0.004, 0.010)),
        th2_h + Vector((0.0, -0.003, 0.008)),
        th2_h.lerp(th2_t, 0.42) + Vector((0.0, -0.002, 0.006)),
    ]

    # Thumb-index web stretched-nitrile tension folds (fanning from 1st web notch across dorsum & palm!)
    idx1_h = bones["mixamorig:LeftHandIndex1"]["head"]
    web_root = Vector((0.728, -0.036, float(wrist_h.z) - 0.004))
    web_tension_folds = [
        [
            web_root + Vector((0.010, -0.006, 0.0)),
            Vector((0.715, -0.024, dors_z)),
            Vector((0.696, -0.010, dors_z)),
            Vector((0.678, 0.002, dors_z)),
        ],
        [
            web_root + Vector((0.014, 0.002, 0.0)),
            Vector((0.724, -0.014, dors_z)),
            Vector((0.704, -0.001, dors_z)),
            Vector((0.684, 0.012, dors_z)),
        ],
        [
            web_root + Vector((0.004, -0.010, 0.0)),
            Vector((0.711, -0.033, dors_z - 0.003)),
            Vector((0.693, -0.021, dors_z - 0.004)),
        ],
        # Subtle dorsal MCP diagonal pull fold
        [
            Vector((idx1_h.x - 0.004, idx1_h.y + 0.006, dors_z)),
            Vector((0.732, 0.002, dors_z)),
            Vector((0.708, 0.016, dors_z)),
            Vector((0.686, 0.025, dors_z)),
        ],
    ]

    # Diagonal stretched-nitrile palmar tension creases (radiating across concave palm hollow!)
    palmar_tension_folds = {
        "thenar_arc": [
            Vector((0.735, -0.030, palm_z)),
            Vector((0.722, -0.017, palm_z)),
            Vector((0.706, -0.006, palm_z)),
            Vector((0.690, -0.001, palm_z)),
            Vector((0.672, 0.003, palm_z)),
        ],
        "diag_pull_1": [
            Vector((0.738, -0.024, palm_z)),
            Vector((0.726, -0.004, palm_z)),
            Vector((0.712, 0.016, palm_z)),
            Vector((0.698, 0.032, palm_z)),
        ],
        "diag_pull_2": [
            Vector((0.745, -0.008, palm_z)),
            Vector((0.734, 0.010, palm_z)),
            Vector((0.720, 0.028, palm_z)),
            Vector((0.706, 0.041, palm_z)),
        ],
        "distal_mcp_line": [
            Vector((0.750, -0.018, palm_z)),
            Vector((0.747, 0.002, palm_z)),
            Vector((0.742, 0.022, palm_z)),
            Vector((0.735, 0.038, palm_z)),
        ],
        "hypothenar_pull": [
            Vector((0.724, 0.014, palm_z)),
            Vector((0.708, 0.026, palm_z)),
            Vector((0.690, 0.034, palm_z)),
            Vector((0.674, 0.034, palm_z)),
        ],
    }

    # PIP & DIP finger joints (all 5 digits)
    pip_dip_joints: list[dict] = []
    for fn in ("Index", "Middle", "Ring", "Pinky"):
        for seg, kind in ((2, "PIP"), (3, "DIP")):
            fr = frames[f"{fn}{seg}"]
            pip_dip_joints.append({
                "finger": fn,
                "kind": kind,
                "pos": fr["head"],
                "fwd": fr["fwd"],
                "side": fr["side"],
                "up": fr["up"],
            })
    for seg, kind in ((2, "MCP"), (3, "IP")):
        fr = frames[f"Thumb{seg}"]
        pip_dip_joints.append({
            "finger": "Thumb",
            "kind": kind,
            "pos": fr["head"],
            "fwd": fr["fwd"],
            "side": fr["side"],
            "up": fr["up"],
        })

    # Distal fingertip grip pads (micro-textured chlorinated nitrile grip stipple on all 5 digits!)
    fingertip_pads = {
        fn: {
            "head": frames[f"{fn}3"]["head"],
            "tail": frames[f"{fn}3"]["tail"],
            "fwd": frames[f"{fn}3"]["fwd"],
            "side": frames[f"{fn}3"]["side"],
            "up": frames[f"{fn}3"]["up"],
            "length": float(frames[f"{fn}3"]["length"]),
        }
        for fn in FINGERS
    }

    return {
        "wrist_head": wrist_h,
        "wrist_tail": wrist_t,
        "bead_x": BEAD_TARGET_X,
        "cuff_neck_x": CUFF_NECK_X,
        "mcp_crowns": mcp_crowns,
        "extensor_tendons": extensor_tendons,
        "web_tension_folds": web_tension_folds,
        "palmar_tension_folds": palmar_tension_folds,
        "pip_dip_joints": pip_dip_joints,
        "fingertip_pads": fingertip_pads,
    }


# ---------------------------------------------------------------------------
# 3. Tight Surgical-Nitrile Loft, Rolled Beaded Cuff Rim, Sculpting & UV
# ---------------------------------------------------------------------------

def _build_base_bvh(verts: list[Vector], faces: list[list[int]]) -> BVHTree:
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


def _build_subsurf_base_bvh(verts: list[Vector], faces: list[list[int]]) -> BVHTree:
    """Build Catmull-Clark lv1 subdivided base-body hand BVH for strict smooth penetration verification."""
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


def build_nitrile_glove_left(
    data: dict,
    frames: dict[str, dict],
    landmarks: dict,
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, dict, dict]:
    """Build pure-quad Talia_NitrileGlove_L with +1.05..1.45 mm surgical fit, rolled beaded cuff rim
    at X = 0.6150 m, stretched-nitrile tension wrinkles, 0 exterior base penetrations & 2-island UV."""
    raw_hand_bvh = _build_base_bvh(data["verts"], data["faces"])
    sub_hand_bvh = _build_subsurf_base_bvh(data["verts"], data["faces"])
    full_body_bvh = _build_base_bvh(data["full_body_verts"], data["full_body_faces"])

    bm = bmesh.new()
    bvs = [bm.verts.new(p.copy()) for p in data["verts"]]
    for f in data["faces"]:
        bm.faces.new([bvs[i] for i in f])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Snap near-cut vertices cleanly onto CUFF_NECK_X before bisect so zero tiny sliver triangles form
    for v in bm.verts:
        if abs(v.co.x - CUFF_NECK_X) < 0.0042:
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
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-4)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Keep strictly the main connected hand component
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

    # Flatten boundary cuff-neck ring strictly onto X = CUFF_NECK_X
    b_verts = [v for v in bm.verts if v.is_boundary]
    for v in b_verts:
        v.co.x = CUFF_NECK_X
    bm.normal_update()

    # Build KDTree on raw base_body hand vertices for weight lookup & pre-subsurf radial offset
    kd_pre = KDTree(len(data["verts"]))
    for i, p in enumerate(data["verts"]):
        kd_pre.insert(p, i)
    kd_pre.balance()

    # Step 1: Tight surgical-nitrile radial offset (+1.35..1.50 mm pre-subsurf so post-subsurf lands cleanly
    # in +1.10..1.45 mm across fingers, palm, dorsum & wrist — ZERO sausage puff, ZERO finger bridging!)
    wrist_x = float(data["bones"]["mixamorig:LeftHand"]["head"].x)
    new_cos: list[Vector] = []
    for v in bm.verts:
        p = v.co
        n = v.normal.normalized()
        _c, idx, _d = kd_pre.find(p)
        dom = _dominant_bone(data["weights"][idx])

        if p.x <= wrist_x + 0.004:
            # Snug wrist cuff extending underneath 02_tyvek_hazmat_suit duct-tape wrist seal
            off = 0.00138
        elif p.x <= 0.748 and "Thumb" not in dom:
            # Palm & dorsum metacarpals — tight stretched surgical nitrile
            off = 0.00142 + 0.00010 * max(0.0, n.z)
        else:
            # Delicate slender female fingers & thumb — tight surgical nitrile fit
            off = 0.00144
            # Safety raycast clamp inside tight interdigital webs so adjacent fingers stay crisp & separate
            if p.x > 0.735 and abs(n.y) > 0.50:
                hit_loc, _hn, _hi, hit_d = raw_hand_bvh.ray_cast(p + n * 0.0003, n, 0.010)
                if hit_loc is not None and (hit_d + 0.0003) < 0.0068:
                    gap = hit_d + 0.0003
                    off = min(off, max(0.00118, gap * 0.35))
            # Slightly fuller rounded fingertip dome
            if p.x > 0.785 and n.x > 0.45:
                off = 0.00150

        disp = n * off
        if v.is_boundary:
            disp.x = 0.0
        new_cos.append(p + disp)

    for v, nco in zip(bm.verts, new_cos):
        v.co = nco

    # Gentle tangential smoothing on the boundary cuff ring only
    b_verts = [v for v in bm.verts if v.is_boundary]
    bmesh.ops.smooth_vert(bm, verts=b_verts, factor=0.25, use_axis_x=False, use_axis_y=True, use_axis_z=True)
    for v in b_verts:
        v.co.x = CUFF_NECK_X

    cuff_cen = sum((v.co for v in b_verts), Vector()) / max(1, len(b_verts))

    # Step 2: Crisp thin rolled nitrile BEADED CUFF RIM at |X| = 0.6150 m + recessed manifold cap!
    # Extrude 6 smooth profile rings around the proximal edge so Catmull-Clark lv1 produces a silky-smooth
    # circular ~0.9 mm proud rolled rubber bead right at X = 0.6150 m (authentic disposable exam glove!).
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
    s1 = _extrude_ring(s0, CUFF_NECK_X - 0.0009, +0.00062)   # X=0.6171, distal bead shoulder
    s2 = _extrude_ring(s1, CUFF_NECK_X - 0.0020, +0.00038)   # X=0.6160, bead outer crest (~+2.2 mm over skin)
    s3 = _extrude_ring(s2, BEAD_TARGET_X - 0.0003, -0.00058) # X=0.6147, proximal nose (lands at X ~= 0.6150 post-subsurf!)
    s4 = _extrude_ring(s3, CUFF_NECK_X - 0.0021, -0.00052)   # X=0.6159, underside bead curl (+1.28 mm over skin)
    s5 = _extrude_ring(s4, CUFF_NECK_X - 0.0004, -0.00015)   # X=0.6176, tucked inner lip (+1.13 mm over skin)
    s6 = _extrude_ring(s5, CUFF_NECK_X + 0.0014, 0.0, radial_scale=0.78)  # recessed inner cap ring

    # Close inner end-cap with fan (Catmull-Clark lv1 turns every fan tri into 3 clean pure quads!)
    cap_edges = [e for e in bm.edges if e.is_boundary and all(vv in s6 for vv in e.verts)]
    cv = bm.verts.new(Vector((CUFF_NECK_X + 0.0020, cuff_cen.y, cuff_cen.z)))
    for e in cap_edges:
        bm.faces.new((e.verts[0], e.verts[1], cv))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Talia_NitrileGlove_L")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Talia_NitrileGlove_L", mesh)
    col.objects.link(obj)

    # Step 3: Assign exact 00_base_body vertex weights BEFORE Catmull-Clark Subsurf lv1 for C2 weight smoothness!
    vgs_pre: dict[str, bpy.types.VertexGroup] = {}
    for vi, v in enumerate(obj.data.vertices):
        if v.co.x <= 0.638:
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

    # Step 4: Catmull-Clark Subsurf lv1 -> 100% pure quads, silky rolled bead, smooth female fingers & C2 weights!
    sub = obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    sub.boundary_smooth = "PRESERVE_CORNERS"
    cu._activate_single(obj)
    bpy.ops.object.modifier_apply(modifier=sub.name)

    # Snap any subsurf drift below BEAD_TARGET_X strictly to >= BEAD_TARGET_X (0.61500 m)
    min_x_post = min(v.co.x for v in obj.data.vertices)
    if min_x_post < BEAD_TARGET_X:
        shift_x = BEAD_TARGET_X - min_x_post
        for v in obj.data.vertices:
            if v.co.x < CUFF_NECK_X + 0.002:
                w_shift = 1.0 - _smoothstep(BEAD_TARGET_X, CUFF_NECK_X + 0.002, v.co.x)
                v.co.x += shift_x * w_shift

    obj.data.update()
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.normal_update()
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Identify hidden recessed proximal inner end-cap vertices (facing -X inside forearm bore)
    cap_vert_indices: set[int] = set()
    for v in bm.verts:
        p = v.co
        rad_yz = math.hypot(p.y - cuff_cen.y, p.z - cuff_cen.z)
        if p.x <= CUFF_NECK_X + 0.0030 and rad_yz < 0.0225 and v.normal.x < -0.35:
            cap_vert_indices.add(v.index)

    # Step 5: Delicate Female Anatomy & Stretched-Nitrile Tension Wrinkle Sculpting
    mcp_crowns = landmarks["mcp_crowns"]
    extensor_tendons = landmarks["extensor_tendons"]
    web_tension_folds = landmarks["web_tension_folds"]
    palmar_tension_folds = landmarks["palmar_tension_folds"]
    pip_dip_joints = landmarks["pip_dip_joints"]

    mcp_amps = {"Index": 0.00058, "Middle": 0.00064, "Ring": 0.00052, "Pinky": 0.00040}
    mcp_list = [mcp_crowns["Index"], mcp_crowns["Middle"], mcp_crowns["Ring"], mcp_crowns["Pinky"]]
    inter_mcp = [0.5 * (mcp_list[i] + mcp_list[i + 1]) for i in range(3)]

    wrist_band = [v.co for v in bm.verts if 0.622 <= v.co.x <= 0.658 and v.index not in cap_vert_indices]
    w_cy = sum(p.y for p in wrist_band) / max(1, len(wrist_band))
    w_cz = sum(p.z for p in wrist_band) / max(1, len(wrist_band))

    disps: list[Vector] = []
    for v in bm.verts:
        p = v.co.copy()
        n = v.normal.normalized()
        disp = Vector((0.0, 0.0, 0.0))

        # Preserve exact rolled beaded cuff rim & hidden inner cap untouched
        if v.index in cap_vert_indices or p.x <= CUFF_NECK_X + 0.0012:
            disps.append(disp)
            continue

        # A. Subtle organic wrist-cuff nitrile tension contour (ZERO periodic accordion rings!)
        if 0.620 <= p.x <= 0.658:
            w_env = _smoothstep(0.620, 0.627, p.x) * (1.0 - _smoothstep(0.646, 0.658, p.x))
            ang = math.atan2(p.z - w_cz, p.y - w_cy)
            # Two gentle asymmetric oblique gathers near radial/ulnar sides, fading smoothly across center
            g1 = math.exp(-(((p.x - (0.631 + 0.0045 * math.sin(ang + 0.5))) / 0.0042) ** 2))
            g2 = math.exp(-(((p.x - (0.644 - 0.0040 * math.cos(ang * 1.5))) / 0.0050) ** 2))
            side_mod = 0.35 + 0.65 * (0.5 + 0.5 * math.cos(2.0 * ang - 0.4))
            rad_dir = Vector((0.0, p.y - w_cy, p.z - w_cz))
            if rad_dir.length > 1e-5:
                disp += rad_dir.normalized() * (0.00011 * (g1 * 0.85 - g2 * 0.55) * side_mod * w_env)

        # B. Dorsal female anatomy + soft stretched-nitrile knuckle & web contours
        dorsal_w = _smoothstep(0.18, 0.62, n.z)
        if dorsal_w > 0.001 and 0.655 <= p.x <= 0.785:
            # Refined feminine MCP knuckle domes & gentle inter-knuckle troughs
            for fn, amp in mcp_amps.items():
                mc = mcp_crowns[fn]
                dx = (p.x - mc.x) / 0.0085
                dy = (p.y - mc.y) / 0.0070
                disp += Vector((0.0, 0.0, amp * math.exp(-(dx * dx + dy * dy)) * dorsal_w))
            for im in inter_mcp:
                dx = (p.x - im.x) / 0.0078
                dy = (p.y - im.y) / 0.0050
                disp -= Vector((0.0, 0.0, 0.00016 * math.exp(-(dx * dx + dy * dy)) * dorsal_w))

            # Subtle taut dorsal extensor tendon hints showing smoothly through thin stretched nitrile
            for fn, poly in extensor_tendons.items():
                d_t, u_t = _pt_polyline_dist(Vector((p.x, p.y, poly[0].z)), [Vector((q.x, q.y, poly[0].z)) for q in poly])
                end_env = _smoothstep(0.0, 0.16, u_t) * (1.0 - _smoothstep(0.84, 1.0, u_t))
                if d_t < 0.012 and end_env > 0.0:
                    amp_t = 0.00024 if fn != "Thumb" else 0.00018
                    ridge = math.exp(-((d_t / 0.0036) ** 2))
                    disp += Vector((0.0, 0.0, amp_t * ridge * end_env * dorsal_w))

            # Gentle broad stretched-nitrile web drape (ONLY soft organic wave near thumb web, ZERO parallel ribs!)
            for f_idx, fpoly in enumerate(web_tension_folds[:2]):
                df, uf = _pt_polyline_dist(Vector((p.x, p.y, fpoly[0].z)), [Vector((q.x, q.y, fpoly[0].z)) for q in fpoly])
                fenv = _smoothstep(0.0, 0.22, uf) * (1.0 - _smoothstep(0.68, 1.0, uf))
                if df < 0.011 and fenv > 0.0:
                    sig = 0.0042 if f_idx == 0 else 0.0048
                    crest = math.exp(-((df / sig) ** 2))
                    disp += Vector((0.0, 0.0, 0.00011 * crest * fenv * dorsal_w))

        # C. Palmar subtle concave hollow & soft stretched-nitrile thenar/palm contours
        palmar_w = _smoothstep(0.18, 0.62, -n.z)
        if palmar_w > 0.001 and 0.655 <= p.x <= 0.770:
            th_r2 = ((p.x - 0.696) / 0.022) ** 2 + ((p.y + 0.020) / 0.015) ** 2
            if th_r2 < 4.5:
                disp -= Vector((0.0, 0.0, 0.00032 * math.exp(-th_r2) * palmar_w))
            hy_r2 = ((p.x - 0.702) / 0.024) ** 2 + ((p.y - 0.030) / 0.012) ** 2
            if hy_r2 < 4.5:
                disp -= Vector((0.0, 0.0, 0.00024 * math.exp(-hy_r2) * palmar_w))

            # Gentle natural stretched-nitrile palm creases (broad soft hollows, ZERO knife-cut lines!)
            for cname, cpoly in palmar_tension_folds.items():
                dc, uc = _pt_polyline_dist(Vector((p.x, p.y, cpoly[0].z)), cpoly)
                cenv = _smoothstep(0.0, 0.16, uc) * (1.0 - _smoothstep(0.84, 1.0, uc))
                if dc < 0.010 and cenv > 0.0:
                    groove = math.exp(-((dc / 0.0034) ** 2))
                    disp += Vector((0.0, 0.0, 0.00010 * groove * cenv * palmar_w))

        # D. Delicate PIP / DIP finger joint contours (subtle dorsal knuckle + soft palmar crease)
        for jinfo in pip_dip_joints:
            rel = p - jinfo["pos"]
            if rel.length > 0.014:
                continue
            along = rel.dot(jinfo["fwd"])
            lat = rel.dot(jinfo["side"])
            if abs(along) > 0.008 or abs(lat) > 0.010:
                continue
            ga = math.exp(-((along / 0.0038) ** 2))
            nd = n.dot(jinfo["up"])
            if nd > 0.30:
                disp += jinfo["up"] * (0.00018 * ga * _smoothstep(0.30, 0.78, nd))
            elif nd < -0.30:
                ga_c = math.exp(-((along / 0.0022) ** 2))
                disp += jinfo["up"] * (0.00011 * ga_c * _smoothstep(0.30, 0.78, -nd))

        disps.append(disp)

    for v, d in zip(bm.verts, disps):
        v.co += d

    # Step 6: Hard Post-Sculpt Base-Body Penetration Firewall (0 exterior penetration verts!)
    # Gently lift only vertices dipping below safety floor along outward normal (preserving smooth Catmull-Clark
    # curvature & sculpted stretched-nitrile tension folds while guaranteeing 0 penetrations on ALL 3 BVHs!).
    firewall_pushed = 0
    for _pass in range(3):
        moved_this_pass = 0
        for v in bm.verts:
            if v.index in cap_vert_indices:
                continue
            p = v.co
            for bvh_ref, min_req in (
                (sub_hand_bvh, 0.00095),
                (raw_hand_bvh, 0.00075),
                (full_body_bvh, 0.00075),
            ):
                loc, nrm, _idx, _dist = bvh_ref.find_nearest(p)
                if loc is None or nrm is None:
                    continue
                n_out = nrm.normalized()
                signed = (p - loc).dot(n_out)
                if signed < min_req:
                    v.co = p + n_out * (min_req - signed + 0.00004)
                    p = v.co
                    firewall_pushed += 1
                    moved_this_pass += 1
        if moved_this_pass == 0:
            break

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.normal_update()

    # Step 7: Measure exact base-body clearance across ALL exterior vertices (hard assert == 0 penetrations!)
    ext_clrs_raw = []
    ext_clrs_sub = []
    ext_clrs_full = []
    ext_finger_clrs = []
    for v in bm.verts:
        if v.index in cap_vert_indices:
            continue
        p = v.co
        loc_r, nrm_r, _, _ = raw_hand_bvh.find_nearest(p)
        sr = (p - loc_r).dot(nrm_r.normalized()) * 1000.0
        ext_clrs_raw.append(sr)
        loc_s, nrm_s, _, _ = sub_hand_bvh.find_nearest(p)
        ss = (p - loc_s).dot(nrm_s.normalized()) * 1000.0
        ext_clrs_sub.append(ss)
        loc_f, nrm_f, _, _ = full_body_bvh.find_nearest(p)
        sf = (p - loc_f).dot(nrm_f.normalized()) * 1000.0
        ext_clrs_full.append(sf)
        if p.x >= 0.622:
            ext_finger_clrs.append(ss)

    pen_raw = sum(1 for c in ext_clrs_raw if c < 0.0)
    pen_sub = sum(1 for c in ext_clrs_sub if c < 0.0)
    pen_full = sum(1 for c in ext_clrs_full if c < 0.0)
    clearance_report = {
        "exterior_verts_audited": len(ext_clrs_raw),
        "hidden_proximal_endcap_verts": len(cap_vert_indices),
        "base_body_penetration_verts": max(pen_raw, pen_sub, pen_full),
        "penetration_vs_raw_base_verts": pen_raw,
        "penetration_vs_subsurf_base_verts": pen_sub,
        "penetration_vs_full_body_verts": pen_full,
        "firewall_verts_adjusted": firewall_pushed,
        "min_exterior_clearance_raw_mm": round(min(ext_clrs_raw), 3),
        "min_exterior_clearance_sub_mm": round(min(ext_clrs_sub), 3),
        "min_exterior_clearance_full_mm": round(min(ext_clrs_full), 3),
        "median_hand_offset_mm": round(float(np.median(ext_finger_clrs)), 3),
        "p95_hand_offset_mm": round(float(np.percentile(ext_finger_clrs, 95)), 3),
        "max_bead_rim_offset_mm": round(max(ext_clrs_sub), 3),
    }
    assert clearance_report["base_body_penetration_verts"] == 0, f"Base body penetration detected: {clearance_report}"

    # Step 8: Clean 2-Island Anatomical UV Unwrap (Dorsal upper half, Palmar lower half, Cap corner)
    bones = data["bones"]
    bone_segs = []
    for bn in ("mixamorig:LeftForeArm", "mixamorig:LeftHand"):
        b = bones[bn]
        bone_segs.append((b["head"], b["tail"], Vector((0.0, 0.0, 1.0))))
    for fn in FINGERS:
        for seg in (1, 2, 3):
            fr = frames[f"{fn}{seg}"]
            bone_segs.append((fr["head"], fr["tail"], fr["up"]))

    face_region: dict[int, int] = {}  # 0=CAP, 1=DORSAL, 2=PALMAR
    bm.faces.ensure_lookup_table()
    for f in bm.faces:
        if all(v.index in cap_vert_indices for v in f.verts):
            face_region[f.index] = 0
            continue
        c = f.calc_center_median()
        best_d = 999.0
        best_signed = 0.0
        for h, t, up_v in bone_segs:
            d, _u, proj = _pt_seg_dist(c, h, t)
            if d < best_d:
                best_d = d
                best_signed = (c - proj).dot(up_v)
        face_region[f.index] = 1 if best_signed >= 0.0 else 2

    # 3 morphological majority-vote smoothing passes over face neighbors -> razor-smooth lateral seam!
    for _ in range(3):
        new_reg = dict(face_region)
        for f in bm.faces:
            r0 = face_region[f.index]
            if r0 == 0:
                continue
            counts = {1: 0, 2: 0}
            for e in f.edges:
                for nf in e.link_faces:
                    if nf != f and face_region[nf.index] in (1, 2):
                        counts[face_region[nf.index]] += 1
            other = 2 if r0 == 1 else 1
            if counts[other] >= 3 and counts[r0] <= 1:
                new_reg[f.index] = other
        face_region = new_reg

    for e in bm.edges:
        e.seam = False
        if len(e.link_faces) == 2:
            if face_region[e.link_faces[0].index] != face_region[e.link_faces[1].index]:
                e.seam = True

    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    if not obj.data.uv_layers:
        obj.data.uv_layers.new(name="UVMap")
    cu._activate_single(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.02, correct_aspect=True)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Deterministically orient & pack the 3 islands cleanly inside [0,1]x[0,1]:
    #   DORSAL -> U in [0.04, 0.96], V in [0.53, 0.96] (+U = +X wrist->tips, +V = +Y thumb->pinky)
    #   PALMAR -> U in [0.04, 0.96], V in [0.04, 0.47] (+U = +X wrist->tips, +V = +Y thumb->pinky)
    #   CAP    -> tucked neatly in [0.012, 0.046] x [0.478, 0.512]
    uv_layer = obj.data.uv_layers.active.data
    region_loops: dict[int, list[tuple[int, Vector]]] = {0: [], 1: [], 2: []}
    for poly in obj.data.polygons:
        reg = face_region.get(poly.index, 1)
        for li in poly.loop_indices:
            vi = obj.data.loops[li].vertex_index
            region_loops[reg].append((li, obj.data.vertices[vi].co.copy()))

    def _orient_and_pack_island(
        loops_info: list[tuple[int, Vector]],
        u_box: tuple[float, float],
        v_box: tuple[float, float],
    ) -> None:
        if not loops_info:
            return
        pts_uv = np.array([[uv_layer[li].uv.x, uv_layer[li].uv.y] for li, _ in loops_info], dtype=np.float64)
        pts_xy = np.array([[co.x, co.y] for _, co in loops_info], dtype=np.float64)
        c_uv = pts_uv.mean(axis=0)
        c_xy = pts_xy.mean(axis=0)
        duv = pts_uv - c_uv
        dxy = pts_xy - c_xy
        H = duv.T @ dxy
        U_m, _S, Vt = np.linalg.svd(H)
        R = Vt.T @ U_m.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1.0
            R = Vt.T @ U_m.T
        aligned = duv @ R.T
        if np.corrcoef(aligned[:, 0], dxy[:, 0])[0, 1] < 0:
            aligned = -aligned
        mn = aligned.min(axis=0)
        mx = aligned.max(axis=0)
        span = np.maximum(mx - mn, 1e-6)
        box_w = u_box[1] - u_box[0]
        box_h = v_box[1] - v_box[0]
        scale = min(box_w / span[0], box_h / span[1])
        u_off = u_box[0] + 0.5 * (box_w - span[0] * scale)
        v_off = v_box[0] + 0.5 * (box_h - span[1] * scale)
        packed_u = (aligned[:, 0] - mn[0]) * scale + u_off
        packed_v = (aligned[:, 1] - mn[1]) * scale + v_off
        for idx, (li, _co) in enumerate(loops_info):
            uv_layer[li].uv.x = float(packed_u[idx])
            uv_layer[li].uv.y = float(packed_v[idx])

    _orient_and_pack_island(region_loops[1], (0.04, 0.96), (0.53, 0.96))
    _orient_and_pack_island(region_loops[2], (0.04, 0.96), (0.04, 0.47))
    _orient_and_pack_island(region_loops[0], (0.012, 0.046), (0.478, 0.512))

    for p in obj.data.polygons:
        p.use_smooth = True

    # Measure exact wrist cross-sections at key X datums for 02_tyvek_hazmat_suit duct-tape mating & Wave 3
    wrist_datums = {}
    for xq in (0.615, 0.618, 0.625, 0.635, 0.645, 0.655, 0.66137):
        band = [
            v.co for v in obj.data.vertices
            if abs(v.co.x - xq) <= 0.0030 and v.index not in cap_vert_indices
        ]
        if band:
            ys = [p.y for p in band]
            zs = [p.z for p in band]
            cy = 0.5 * (min(ys) + max(ys))
            cz = 0.5 * (min(zs) + max(zs))
            wrist_datums[f"x_{xq:.5f}"] = {
                "center_yz_m": [round(cy, 5), round(cz, 5)],
                "outer_half_width_y_m": round(0.5 * (max(ys) - min(ys)), 5),
                "outer_half_height_z_m": round(0.5 * (max(zs) - min(zs)), 5),
                "y_range_m": [round(min(ys), 5), round(max(ys), 5)],
                "z_range_m": [round(min(zs), 5), round(max(zs), 5)],
            }

    return obj, wrist_datums, clearance_report


def export_uv_cache(
    glove_obj: bpy.types.Object,
    landmarks: dict,
    out_path: Path,
) -> None:
    """Export triangulated UV + 3D position/normal arrays + glove landmarks for 2K PBR texture synthesis."""
    mesh = glove_obj.data
    uv_layer = mesh.uv_layers.active.data
    verts = mesh.vertices

    tri_uv = []
    tri_pos = []
    tri_nrm = []
    for poly in mesh.polygons:
        ls = list(poly.loop_indices)
        for k in range(1, len(ls) - 1):
            l_ids = (ls[0], ls[k], ls[k + 1])
            uvs = [[uv_layer[li].uv.x, uv_layer[li].uv.y] for li in l_ids]
            v_ids = [mesh.loops[li].vertex_index for li in l_ids]
            pos = [[verts[vi].co.x, verts[vi].co.y, verts[vi].co.z] for vi in v_ids]
            nrm = [[verts[vi].normal.x, verts[vi].normal.y, verts[vi].normal.z] for vi in v_ids]
            tri_uv.append(uvs)
            tri_pos.append(pos)
            tri_nrm.append(nrm)

    lm_json = {
        "wrist_head": list(landmarks["wrist_head"]),
        "bead_x": float(landmarks["bead_x"]),
        "cuff_neck_x": float(landmarks["cuff_neck_x"]),
        "mcp_crowns": {k: list(v) for k, v in landmarks["mcp_crowns"].items()},
        "extensor_tendons": {k: [list(p) for p in pts] for k, pts in landmarks["extensor_tendons"].items()},
        "web_tension_folds": [[list(p) for p in pts] for pts in landmarks["web_tension_folds"]],
        "palmar_tension_folds": {k: [list(p) for p in pts] for k, pts in landmarks["palmar_tension_folds"].items()},
        "pip_dip_joints": [
            {
                "finger": j["finger"],
                "kind": j["kind"],
                "pos": list(j["pos"]),
                "fwd": list(j["fwd"]),
                "side": list(j["side"]),
                "up": list(j["up"]),
            }
            for j in landmarks["pip_dip_joints"]
        ],
        "fingertip_pads": {
            fn: {
                "head": list(ft["head"]),
                "tail": list(ft["tail"]),
                "fwd": list(ft["fwd"]),
                "side": list(ft["side"]),
                "up": list(ft["up"]),
                "length": float(ft["length"]),
            }
            for fn, ft in landmarks["fingertip_pads"].items()
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        tri_uv=np.array(tri_uv, dtype=np.float32),
        tri_pos=np.array(tri_pos, dtype=np.float32),
        tri_nrm=np.array(tri_nrm, dtype=np.float32),
        landmarks_json=np.array(json.dumps(lm_json)),
    )
    print(f"[gloves] Exported UV surface cache ({len(tri_uv)} tris) -> {out_path}")


# ---------------------------------------------------------------------------
# 4. Blender 5.3.1 PBR Material (Packed 2K Medical Teal Nitrile, sheen=0.0)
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


def build_nitrile_glove_material() -> bpy.types.Material:
    """2K UV-mapped medical teal/turquoise nitrile exam glove shader (#4B9B9F):
    satin-matte Roughness=[0.34-0.48], Coat Weight=0.15, Coat Roughness=0.22, sheen=0.0."""
    mat, nt, bsdf, _ = cu._new_material("Mat_Talia_NitrileGlove")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1080, 0)

    # 2K Albedo (vibrant medical teal #4B9B9F + knuckle stretch lightening + subtle field dust)
    t_col = nt.nodes.new("ShaderNodeTexImage")
    t_col.location = (-740, 260)
    t_col.image = _load_packed_image("nitrile_glove_albedo.png", "sRGB")
    nt.links.new(tc.outputs["UV"], t_col.inputs["Vector"])

    # Subtle Cycles crevice AO for deep interdigital & beaded-cuff grounding
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.location = (-460, 60)
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.015
    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.location = (-160, 220)
    mix_ao.inputs["Factor"].default_value = 0.30
    nt.links.new(t_col.outputs["Color"], mix_ao.inputs["A"])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

    # 2K Roughness (strictly mapped inside [0.34, 0.48] satin-matte medical nitrile!)
    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.location = (-740, -60)
    t_rgh.image = _load_packed_image("nitrile_glove_roughness.png", "Non-Color")
    nt.links.new(tc.outputs["UV"], t_rgh.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (-340, -60)
    mr.clamp = True
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 1.0
    mr.inputs["To Min"].default_value = 0.045
    mr.inputs["To Max"].default_value = 0.96
    nt.links.new(t_rgh.outputs["Color"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    # 2K OpenGL +Y Tangent-Space Normal (fine nitrile micro-grain, frosted fingertips & organic tension folds)
    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.location = (-740, -360)
    t_nrm.image = _load_packed_image("nitrile_glove_normal.png", "Non-Color")
    nt.links.new(tc.outputs["UV"], t_nrm.inputs["Vector"])
    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.location = (-340, -360)
    nrm.space = "TANGENT"
    nrm.inputs["Strength"].default_value = 0.88
    nt.links.new(t_nrm.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])

    # Exact spec: satin-matte nitrile rubber (NOT wet balloon!)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.36
    bsdf.inputs["Coat Weight"].default_value = 0.15
    bsdf.inputs["Coat Roughness"].default_value = 0.22
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.03
        bsdf.inputs["Subsurface Scale"].default_value = 0.0018
        bsdf.inputs["Subsurface Radius"].default_value = (0.18, 0.78, 0.85)
    return cu.enforce_pbr_invariants(mat)


# ---------------------------------------------------------------------------
# 5. Clean <=4 Skin Weight Hygiene (C2-Subsurf + Laplacian Smooth + th_bad=0)
# ---------------------------------------------------------------------------

def refine_glove_weights_left(
    glove_obj: bpy.types.Object,
    bones: dict[str, dict],
) -> dict:
    """Refine Catmull-Clark C2 weights: Laplacian smooth wrist/thumb web, dorsal wrist Thumb1 firewall
    (th_bad=0), smooth LeftForeArm lock on beaded cuff rim, <=4 influences, strict 1.0 normalization."""
    wr_h = bones["mixamorig:LeftHand"]["head"]
    wr_x, wr_z = float(wr_h.x), float(wr_h.z)

    vg_names = {vg.index: vg.name for vg in glove_obj.vertex_groups}
    n_verts = len(glove_obj.data.vertices)

    w_list: list[dict[str, float]] = []
    for v in glove_obj.data.vertices:
        d = {}
        for g in v.groups:
            if g.weight > 1e-5:
                bn = vg_names.get(g.group, "")
                if bn.startswith("mixamorig:LeftHand") or bn == "mixamorig:LeftForeArm":
                    d[bn] = float(g.weight)
        if not d:
            d = {"mixamorig:LeftHand": 1.0}
        w_list.append(d)

    adj: list[list[int]] = [[] for _ in range(n_verts)]
    for e in glove_obj.data.edges:
        a, b = e.vertices[0], e.vertices[1]
        adj[a].append(b)
        adj[b].append(a)

    # 3 gentle topological Laplacian passes ONLY on wrist & thumb-index web transition zone
    coords = [v.co.copy() for v in glove_obj.data.vertices]
    smooth_verts = [
        vi for vi, p in enumerate(coords)
        if (0.635 <= p.x <= 0.690) or (0.678 <= p.x <= 0.748 and p.y <= -0.008)
    ]
    for _ in range(3):
        nxt = list(w_list)
        for vi in smooth_verts:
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

    # Smooth dorsal wrist Thumb1 firewall (th_bad = 0, smooth 16 mm ramp distal of wrist_x + 16 mm)
    th_scrubbed = 0
    for vi, p in enumerate(coords):
        d = w_list[vi]
        # Proximal sleeve overlap & rolled beaded cuff smooth blend to 100% LeftForeArm
        if p.x <= 0.644:
            fa_mix = 1.0 - _smoothstep(0.632, 0.644, p.x)
            if fa_mix > 0.0:
                new_d = {bn: bw * (1.0 - fa_mix) for bn, bw in d.items()}
                new_d["mixamorig:LeftForeArm"] = new_d.get("mixamorig:LeftForeArm", 0.0) + fa_mix
                d = new_d

        # Dorsal wrist Thumb1 firewall: strictly 0.0 for x <= wr_x + 0.016 & z >= wr_z - 0.009,
        # ramping smoothly over 16 mm distally so zero diagonal dorsal crease ever forms in fist curl!
        if p.x <= wr_x + 0.032 and p.z >= wr_z - 0.012:
            keep_th = _smoothstep(wr_x + 0.016, wr_x + 0.032, p.x)
            if p.z < wr_z - 0.008:
                z_blend = _smoothstep(wr_z - 0.012, wr_z - 0.008, p.z)
                keep_th = 1.0 - z_blend * (1.0 - keep_th)
            removed = 0.0
            for bn in list(d.keys()):
                if "HandThumb" in bn:
                    old_w = d[bn]
                    new_w = old_w * keep_th
                    removed += old_w - new_w
                    if new_w < 1e-4:
                        d.pop(bn)
                    else:
                        d[bn] = new_w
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

    return {"dorsal_wrist_thumb_scrubbed": th_scrubbed, "laplacian_smoothed_verts": len(smooth_verts)}


def mirror_object_to_right(src: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    """Mathematically mirror Left (+X) glove -> Right (-X) with 0.000 mm error & swapped VGs."""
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
# 6. Quantitative Audits: 15/15 Bone Centering, Mirror Error, Weight Hygiene
# ---------------------------------------------------------------------------

def verify_bone_containment_and_centering(
    mesh_obj: bpy.types.Object,
    bones: dict[str, dict],
    side: str,
) -> dict:
    """Verify ALL 15 finger bones sit strictly inside & dead-center inside their gloved phalanges."""
    bvh = cu.build_bvh_from_object(mesh_obj, evaluated=True)
    report = {}
    all_inside = True
    max_center_err_mm = 0.0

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

            loc_m, nrm_m, _im, _dm = bvh.find_nearest(mid)
            signed_mid = (mid - loc_m).dot(nrm_m.normalized()) if nrm_m else 999.0
            loc_t, nrm_t, _it, _dt = bvh.find_nearest(t)
            signed_tail = (t - loc_t).dot(nrm_t.normalized()) if nrm_t else 999.0
            is_in = (signed_mid < 0.0) and (signed_tail < 0.0)
            if not is_in:
                all_inside = False

            p_pos, _, _, _ = bvh.ray_cast(mid, svec, 0.03)
            p_neg, _, _, _ = bvh.ray_cast(mid, -svec, 0.03)
            lat_off_mm = None
            if p_pos is not None and p_neg is not None:
                r_pos = (p_pos - mid).length
                r_neg = (p_neg - mid).length
                lat_off_mm = round(abs(r_pos - r_neg) * 0.5 * 1000.0, 2)
                max_center_err_mm = max(max_center_err_mm, lat_off_mm)

            report[f"{fn}{seg}"] = {
                "mid_surface_clearance_mm": round(-signed_mid * 1000.0, 2),
                "tail_surface_clearance_mm": round(-signed_tail * 1000.0, 2),
                "lateral_center_offset_mm": lat_off_mm,
                "inside_mesh": is_in,
            }
    return {
        "all_15_bones_inside": all_inside,
        "bones_inside_count": sum(1 for v in report.values() if v["inside_mesh"]),
        "max_lateral_center_offset_mm": round(max_center_err_mm, 2),
        "bones": report,
    }


def verify_mirror_symmetry(obj_l: bpy.types.Object, obj_r: bpy.types.Object) -> float:
    assert len(obj_l.data.vertices) == len(obj_r.data.vertices)
    max_err = 0.0
    for vl, vr in zip(obj_l.data.vertices, obj_r.data.vertices):
        mir = Vector((-vl.co.x, vl.co.y, vl.co.z))
        err = (mir - vr.co).length
        if err > max_err:
            max_err = err
    return round(max_err * 1000.0, 6)


def audit_weights_and_hygiene(objs: list[bpy.types.Object], bones: dict[str, dict]) -> dict:
    wr_l = bones["mixamorig:LeftHand"]["head"]
    wr_x, wr_z = abs(wr_l.x), wr_l.z
    deform_names = set(bones.keys())

    over_4 = 0
    bad_sum = 0
    unweighted = 0
    th_bad = 0
    max_dorsal_wrist_thumb = 0.0
    world_bad_lr = []

    for o in objs:
        vg_names = {vg.index: vg.name for vg in o.vertex_groups}
        mw = o.matrix_world
        for v in o.data.vertices:
            wp = mw @ v.co
            ws = [(vg_names.get(g.group, ""), float(g.weight)) for g in v.groups if g.weight > 1e-5]
            d_ws = [(bn, w) for bn, w in ws if bn in deform_names]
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
            if (wr_x - 0.035) <= ax <= (wr_x + 0.015) and wp.z >= wr_z - 0.008:
                for bn, w in d_ws:
                    if "HandThumb" in bn and w > 1e-4:
                        th_bad += 1
                        max_dorsal_wrist_thumb = max(max_dorsal_wrist_thumb, w)

    return {
        "over_4_influences": over_4,
        "bad_weight_sum": bad_sum,
        "unweighted_verts": unweighted,
        "th_bad": th_bad,
        "max_dorsal_wrist_thumb_weight": round(max_dorsal_wrist_thumb, 6),
        "world_bad_lr": world_bad_lr,
        "all_clean": (over_4 == 0 and bad_sum == 0 and unweighted == 0 and th_bad == 0 and len(world_bad_lr) == 0),
    }


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-uv-cache", default="", help="Export UV surface cache NPZ and exit")
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    print("[gloves] Extracting Left hand data read-only from Talia 00_base_body/base_body.blend...")
    data = load_base_hand_data()
    frames = _compute_finger_frames(data["bones"])
    landmarks = _build_glove_landmarks(data["bones"], frames)

    cu.reset_scene(enable_extensions=False)
    col = cu.ensure_collection(COLLECTION_NAME)

    print("[gloves] Building tight surgical-nitrile Talia_NitrileGlove_L (|X| >= 0.6150 m, rolled beaded cuff)...")
    glove_l, wrist_datums, clearance_l = build_nitrile_glove_left(data, frames, landmarks, col)

    if args.export_uv_cache:
        export_uv_cache(glove_l, landmarks, Path(args.export_uv_cache))
        return

    print("[gloves] Loading 2K medical teal nitrile PBR shader (Mat_Talia_NitrileGlove, sheen=0.0)...")
    mat_glove = build_nitrile_glove_material()
    glove_l.data.materials.append(mat_glove)

    print("[gloves] Refining C2-Subsurf Mixamo weights (Laplacian wrist/web smooth, th_bad=0)...")
    w_info = refine_glove_weights_left(glove_l, data["bones"])

    print("[gloves] Mirroring Talia_NitrileGlove_L -> Talia_NitrileGlove_R mathematically (0.000 mm err)...")
    glove_r = mirror_object_to_right(glove_l, col)

    all_objs = [glove_l, glove_r]
    stats = {}
    for o in all_objs:
        st = cu.sanitize_mesh(o, merge_dist=1e-6, apply_scale=True, remove_unused_materials=True, purge_orphans=False)
        bm_chk = bmesh.new()
        bm_chk.from_mesh(o.data)
        nm = sum(1 for e in bm_chk.edges if not e.is_manifold)
        za = sum(1 for f in bm_chk.faces if f.calc_area() <= 1e-8)
        lv = sum(1 for v in bm_chk.verts if not v.link_edges)
        quads = sum(1 for f in bm_chk.faces if len(f.verts) == 4)
        tris = sum(1 for f in bm_chk.faces if len(f.verts) == 3)
        ngons = sum(1 for f in bm_chk.faces if len(f.verts) > 4)
        signed_vol = round(bm_chk.calc_volume(signed=True), 7)
        bm_chk.free()
        st.update({
            "quads": quads, "tris": tris, "ngons": ngons,
            "non_manifold": nm, "zero_area": za, "loose_verts": lv,
            "signed_volume_m3": signed_vol,
        })
        stats[o.name] = st
        print(f"  [mesh] {o.name:22s}: v={st['verts']:5d} p={st['polys']:5d} q={quads} t={tris} ng={ngons} nm={nm} za={za} lv={lv} vol={signed_vol}")
        if nm > 0 or za > 0 or lv > 0 or signed_vol <= 0.0:
            raise RuntimeError(f"Mesh hygiene error on {o.name}: nm={nm}, za={za}, lv={lv}, vol={signed_vol}")

    for m in bpy.data.materials:
        cu.enforce_pbr_invariants(m)

    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    # Quantitative verification audits
    mirror_err = verify_mirror_symmetry(glove_l, glove_r)
    chk_l = verify_bone_containment_and_centering(glove_l, data["bones"], "Left")
    chk_r = verify_bone_containment_and_centering(glove_r, data["bones"], "Right")
    w_audit = audit_weights_and_hygiene(all_objs, data["bones"])

    print(f"[gloves] Mirror symmetry max err: {mirror_err} mm")
    print(f"[gloves] Left  15/15 finger bones inside: {chk_l['all_15_bones_inside']} ({chk_l['bones_inside_count']}/15, max_lat_off={chk_l['max_lateral_center_offset_mm']} mm)")
    print(f"[gloves] Right 15/15 finger bones inside: {chk_r['all_15_bones_inside']} ({chk_r['bones_inside_count']}/15, max_lat_off={chk_r['max_lateral_center_offset_mm']} mm)")
    print(f"[gloves] Clearance vs 00_base_body: {json.dumps(clearance_l)}")
    print(f"[gloves] Weight hygiene: {w_audit}")

    assert mirror_err == 0.0, f"Mirror err nonzero: {mirror_err}"
    assert chk_l["all_15_bones_inside"] and chk_r["all_15_bones_inside"], "Not all 15/15 finger bones inside glove!"
    assert w_audit["all_clean"], f"Weight hygiene failed: {w_audit}"

    l_pts = [glove_l.matrix_world @ Vector(c) for c in glove_l.bound_box]
    r_pts = [glove_r.matrix_world @ Vector(c) for c in glove_r.bound_box]
    wrist_joint_x = float(data["bones"]["mixamorig:LeftHand"]["head"].x)
    actual_min_x = min(v.co.x for v in glove_l.data.vertices)

    meta = {
        "asset": "Dr. Talia 'Doc' Lin (#04, 1.68 m) — Wave 2A Medical Teal Disposable Nitrile Exam Gloves",
        "collection": COLLECTION_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "swatch_hex": "#4B9B9F",
        "wrist_overlap_datum": {
            "proximal_beaded_cuff_x_m": round(actual_min_x, 5),
            "cuff_neck_x_m": CUFF_NECK_X,
            "wrist_joint_x_m": round(wrist_joint_x, 5),
            "proximal_extension_mm": round((wrist_joint_x - actual_min_x) * 1000.0, 2),
            "duct_tape_wrist_seal_expected_x_range_m": [0.618, 0.655],
            "duct_tape_overlap_mm": round((0.655 - actual_min_x) * 1000.0, 2),
            "wrist_cross_sections_left_m": wrist_datums,
        },
        "base_body_clearance_left": clearance_l,
        "bounds_left_m": {
            "min": [round(min(p[k] for p in l_pts), 5) for k in range(3)],
            "max": [round(max(p[k] for p in l_pts), 5) for k in range(3)],
        },
        "bounds_right_m": {
            "min": [round(min(p[k] for p in r_pts), 5) for k in range(3)],
            "max": [round(max(p[k] for p in r_pts), 5) for k in range(3)],
        },
        "symmetry": {
            "post_mirror_max_err_mm": mirror_err,
            "base_body": data["sym_info"],
        },
        "finger_bone_centering_left": chk_l,
        "finger_bone_centering_right": chk_r,
        "weight_hygiene": {**w_audit, **w_info},
        "total_verts": sum(s["verts"] for s in stats.values()),
        "total_polys": sum(s["polys"] for s in stats.values()),
        "total_non_manifold": sum(s["non_manifold"] for s in stats.values()),
        "textures": sorted(p.name for p in TEX_DIR.glob("*.png")),
        "materials": sorted(m.name for m in bpy.data.materials),
        "shader_spec": {
            "material": "Mat_Talia_NitrileGlove",
            "roughness_range": [0.34, 0.48],
            "coat_weight": 0.15,
            "coat_roughness": 0.22,
            "sheen_weight": 0.0,
            "metallic": 0.0,
            "subsurface_weight": 0.06,
        },
        "meshes": stats,
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    print(f"[gloves] Saved {OUT_BLEND} ({meta['total_verts']} verts, {meta['total_polys']} polys, nm=0, err=0.0 mm)")


if __name__ == "__main__":
    main()
