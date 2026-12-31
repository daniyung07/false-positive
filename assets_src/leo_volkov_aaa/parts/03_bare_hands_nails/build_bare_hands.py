"""Build AAA Mirrored L->R Bare Athletic Male Hands & 10 Sculpted Fingernails
for #03 Leo 'Ghost' Volkov (03_bare_hands_nails / PART_BARE_HANDS_NAILS).

NO gloves, NO watch, NO bandages — 100% bare athletic Slavic male recon archer hands!

Pipeline:
  1. Extract Left (+X) hand/wrist read-only from parts/00_base_body/base_body.blend
     with planar proximal cut at X = 0.72000 m (~4.9 cm proximal to wrist_x = 0.76922 m,
     extending ~2.2-4.0 cm inside 02_turtleneck_sweater_sleeves ribbed cuff at |X| ~= 0.742-0.760 m
     for ZERO wrist gap in extreme wrist flexion).
  2. Cap proximal wrist cleanly inside sleeve and apply Catmull-Clark Subsurf lv1 (100% pure quads).
  3. Refine anatomical male realism WITHOUT shifting any phalanx centerline off LEO_RIG:
     - Defined 4 dorsal MCP knuckles + inter-metacarpal valleys
     - 5 dorsal extensor tendons (Index/Middle/Ring/Pinky + Thumb EPL)
     - Ulnar styloid wrist prominence & subtle branching dorsal venous relief
     - Subtle PIP/DIP dorsal knuckle lips, lateral condyles & palmar joint creases
     - Athletic thenar & hypothenar palm volume, concave palm hollow & anatomical palmar flexion creases
     - Recessed anatomical nail beds & eponychium/lateral nail folds on all 5 distal phalanges
  4. Unwrap Leo_Hand_L via clean dorsal/palmar lateral-silhouette seam (ABF ANGLE_BASED,
     Dorsal island in upper [0,1]x[0,1] half, Palmar island in lower half, zero overlap).
     In `--export-uv-cache` mode, exports UV triangles + 3D coords/normals + bone landmarks
     for `generate_textures.py` to synthesize anatomically exact 2K PBR maps.
  5. Build 5 sculpted masculine trimmed fingernails (Leo_Nails_L) conformed to each distal phalanx
     along exact bone dorsal axis (-bz), with parametric [0,1]x[0,1] UVs for lunula/nail-bed/free-edge.
  6. Assign 2K PBR skin shader (Mat_Leo_HandSkin, #B17F68, roughness [0.42..0.65], sheen=0.0)
     and 1K keratin nail shader (Mat_Leo_FingerNail, roughness [0.24..0.32], coat=0.35,
     coat_roughness=0.12, sheen=0.0).
  7. Transfer clean <=4 Mixamo bone weights (th_bad=0, zero dorsal wrist Thumb1 crease,
     exact 1.0 distal phalanx weights on nails) and mathematically mirror L -> R
     (post_mirror_max_err_mm = 0.0, reversed winding, swapped Left->Right VGs, scale=(1,1,1)).
  8. Verify 15/15 finger bone containment & radial centering on BOTH Left and Right,
     Gate 1/2/3/7 hygiene, world_bad_lr=[], th_bad=0, and save bare_hands_nails.blend + metadata.json.

Usage:
  # Step 1: Export UV surface cache for anatomically exact 2K PBR texture synthesis
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --factory-startup --python build_bare_hands.py -- --export-uv-cache /tmp/leo_hands_uv_cache.npz
  # Step 2: Generate 2K skin + 1K nail PBR textures via system python3
  python3 generate_textures.py --uv-cache /tmp/leo_hands_uv_cache.npz
  # Step 3: Build final bare_hands_nails.blend + metadata.json
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --factory-startup --python build_bare_hands.py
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
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

PART_DIR = Path(__file__).resolve().parent
ASSET_ROOT = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_ROOT / "scripts"
TEX_DIR = PART_DIR / "textures"
BASE_BODY_BLEND = ASSET_ROOT / "parts" / "00_base_body" / "base_body.blend"
OUT_BLEND = PART_DIR / "bare_hands_nails.blend"
OUT_META = PART_DIR / "metadata.json"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu  # noqa: E402


COLLECTION_NAME = "PART_BARE_HANDS_NAILS"

# Exact proximal wrist cut: |X| >= 0.72000 m (~4.9 cm proximal to wrist_x = 0.76922 m,
# extending ~2.2-4.0 cm inside 02_turtleneck_sweater_sleeves ribbed cuff at |X| ~= 0.742-0.760 m).
WRIST_CUT_X = 0.72000
EXTRACT_MARGIN_X = 0.70600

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


# ---------------------------------------------------------------------------
# 2. Read-Only Extraction from Leo 00_base_body/base_body.blend
# ---------------------------------------------------------------------------

def load_base_hand_data() -> dict:
    """Open Leo base_body.blend read-only; extract Left hand topology, weights, and LEO_RIG bones."""
    bpy.ops.wm.open_mainfile(filepath=str(BASE_BODY_BLEND))
    body = bpy.data.objects["Leo_BaseBody"]
    arm = bpy.data.objects["LEO_RIG"]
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

    # Connected Left (+X) hand/forearm faces starting proximal to WRIST_CUT_X so bisect_plane is clean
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
    r_verts = [mw @ v.co for v in body.data.vertices if (mw @ v.co).x <= -WRIST_CUT_X]
    l_verts = [p for p in verts_co if p.x >= WRIST_CUT_X]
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
    }


def _compute_finger_frames(bones: dict[str, dict]) -> dict[str, dict]:
    """Compute anatomical frames for all 15 Left phalanx bones using exact bone dorsal axis (-bz)."""
    frames: dict[str, dict] = {}
    for fn in FINGERS:
        for seg in (1, 2, 3):
            b = bones[f"mixamorig:LeftHand{fn}{seg}"]
            h, t = b["head"], b["tail"]
            fwd = (t - h).normalized()
            # Bone -bz points anatomically dorsal on ALL 5 digits (including pronated Thumb!)
            raw_up = (-b["bz"]).normalized()
            # Orthogonalize strictly against fwd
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


def _build_anatomy_landmarks(bones: dict[str, dict], frames: dict[str, dict]) -> dict:
    """Derive exact 3D anatomical landmarks on Left hand for sculpting AND 2K texture painting."""
    wrist_h = bones["mixamorig:LeftHand"]["head"]
    wrist_t = bones["mixamorig:LeftHand"]["tail"]

    # Dorsal carpal anchor near wrist extensor retinaculum
    carpal_center = Vector((wrist_h.x + 0.006, wrist_h.y + 0.002, wrist_h.z + 0.017))

    # 4 dorsal MCP knuckle crowns + extensor tendon polylines (carpal -> MCP)
    mcp_crowns: dict[str, Vector] = {}
    extensor_tendons: dict[str, list[Vector]] = {}
    tendon_y_starts = {"Index": -0.011, "Middle": -0.002, "Ring": 0.007, "Pinky": 0.016}
    for fn in ("Index", "Middle", "Ring", "Pinky"):
        h1 = bones[f"mixamorig:LeftHand{fn}1"]["head"]
        mcp = Vector((h1.x - 0.005, h1.y, h1.z + 0.010))
        mcp_crowns[fn] = mcp
        p0 = Vector((wrist_h.x + 0.004, tendon_y_starts[fn], wrist_h.z + 0.016))
        p1 = p0.lerp(mcp, 0.45) + Vector((0.0, 0.0, 0.0018))
        p2 = p0.lerp(mcp, 0.85) + Vector((0.0, 0.0, 0.0010))
        extensor_tendons[fn] = [p0, p1, p2, mcp]

    # Thumb extensor pollicis longus (EPL) tendon running along dorsal radial edge
    th1_h = bones["mixamorig:LeftHandThumb1"]["head"]
    th2_h = bones["mixamorig:LeftHandThumb2"]["head"]
    th2_t = bones["mixamorig:LeftHandThumb2"]["tail"]
    extensor_tendons["Thumb"] = [
        Vector((wrist_h.x + 0.006, -0.016, wrist_h.z + 0.013)),
        th1_h + Vector((0.002, -0.005, 0.011)),
        th2_h + Vector((0.0, -0.003, 0.009)),
        th2_h.lerp(th2_t, 0.42) + Vector((0.0, -0.002, 0.007)),
    ]

    # Subtle branching dorsal venous arch across mid-back of hand (restrained 30yo athletic male)
    dorsal_veins = [
        [
            Vector((0.778, -0.008, 1.493)),
            Vector((0.802, -0.004, 1.492)),
            Vector((0.828, -0.014, 1.490)),
            Vector((0.850, -0.025, 1.486)),
        ],
        [
            Vector((0.802, -0.004, 1.492)),
            Vector((0.822, 0.008, 1.492)),
            Vector((0.846, 0.004, 1.490)),
        ],
        [
            Vector((0.784, 0.012, 1.492)),
            Vector((0.812, 0.017, 1.492)),
            Vector((0.838, 0.022, 1.489)),
        ],
    ]

    # Ulnar styloid bony wrist prominence (+Y outer wrist)
    ulnar_styloid = Vector((wrist_h.x - 0.004, 0.0245, wrist_h.z + 0.011))

    # Palmar flexion creases (XY curves projected onto palmar surface Z ~= 1.452-1.460)
    palm_z = 1.455
    palmar_creases = {
        # Thenar / life crease curving around the base of the thumb muscle
        "thenar_life": [
            Vector((0.844, -0.040, palm_z)),
            Vector((0.832, -0.026, palm_z)),
            Vector((0.816, -0.013, palm_z)),
            Vector((0.798, -0.006, palm_z)),
            Vector((0.779, -0.004, palm_z)),
        ],
        # Proximal transverse palmar crease (head line)
        "proximal_transverse": [
            Vector((0.843, -0.038, palm_z)),
            Vector((0.836, -0.016, palm_z)),
            Vector((0.829, 0.006, palm_z)),
            Vector((0.821, 0.026, palm_z)),
        ],
        # Distal transverse palmar crease (heart line)
        "distal_transverse": [
            Vector((0.858, -0.020, palm_z)),
            Vector((0.854, 0.000, palm_z)),
            Vector((0.848, 0.020, palm_z)),
            Vector((0.842, 0.036, palm_z)),
        ],
        # Wrist flexion bracelet crease (bracelets of rascette)
        "wrist_flex_1": [
            Vector((0.770, -0.022, palm_z + 0.003)),
            Vector((0.769, 0.003, palm_z + 0.003)),
            Vector((0.771, 0.026, palm_z + 0.003)),
        ],
        "wrist_flex_2": [
            Vector((0.761, -0.021, palm_z + 0.004)),
            Vector((0.760, 0.003, palm_z + 0.004)),
            Vector((0.762, 0.025, palm_z + 0.004)),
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
    fr_th3 = frames["Thumb3"]
    pip_dip_joints.append({
        "finger": "Thumb",
        "kind": "IP",
        "pos": fr_th3["head"],
        "fwd": fr_th3["fwd"],
        "side": fr_th3["side"],
        "up": fr_th3["up"],
    })
    fr_th2 = frames["Thumb2"]
    pip_dip_joints.append({
        "finger": "Thumb",
        "kind": "MCP",
        "pos": fr_th2["head"],
        "fwd": fr_th2["fwd"],
        "side": fr_th2["side"],
        "up": fr_th2["up"],
    })

    # Nail specifications per finger (true metric anatomical masculine trimmed nails, ~75% finger width!)
    nail_specs = {
        "Index":  {"t0": 0.34, "t1": 0.90, "half_w": 0.0049, "thick": 0.00038},
        "Middle": {"t0": 0.34, "t1": 0.91, "half_w": 0.0053, "thick": 0.00040},
        "Ring":   {"t0": 0.34, "t1": 0.90, "half_w": 0.0048, "thick": 0.00038},
        "Pinky":  {"t0": 0.32, "t1": 0.89, "half_w": 0.0038, "thick": 0.00032},
        "Thumb":  {"t0": 0.32, "t1": 0.92, "half_w": 0.0063, "thick": 0.00044},
    }

    return {
        "wrist_head": wrist_h,
        "wrist_tail": wrist_t,
        "carpal_center": carpal_center,
        "mcp_crowns": mcp_crowns,
        "extensor_tendons": extensor_tendons,
        "dorsal_veins": dorsal_veins,
        "ulnar_styloid": ulnar_styloid,
        "palmar_creases": palmar_creases,
        "pip_dip_joints": pip_dip_joints,
        "nail_specs": nail_specs,
    }


# ---------------------------------------------------------------------------
# 3. Hand Mesh Extraction, Pure-Quad Subdivision, Anatomical Sculpting & UV
# ---------------------------------------------------------------------------

def build_sculpted_hand_left(
    data: dict,
    frames: dict[str, dict],
    landmarks: dict,
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, BVHTree, dict]:
    """Build pure-quad sculpted Leo_Hand_L with exact X=0.720 planar wrist cut & clean 2-island UV."""
    bm = bmesh.new()
    bvs = [bm.verts.new(p.copy()) for p in data["verts"]]
    for f in data["faces"]:
        bm.faces.new([bvs[i] for i in f])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Snap verts within 4.5 mm of WRIST_CUT_X onto WRIST_CUT_X before bisect so zero tiny sliver edges form
    for v in bm.verts:
        if abs(v.co.x - WRIST_CUT_X) < 0.0045:
            v.co.x = WRIST_CUT_X

    geom_all = list(bm.verts) + list(bm.edges) + list(bm.faces)
    bmesh.ops.bisect_plane(
        bm,
        geom=geom_all,
        dist=1e-5,
        plane_co=Vector((WRIST_CUT_X, 0.0, 0.0)),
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

    # Flatten boundary wrist ring strictly onto X = WRIST_CUT_X and build manifold inset cap
    b_verts = [v for v in bm.verts if v.is_boundary]
    for v in b_verts:
        v.co.x = WRIST_CUT_X
    cuff_cen = sum((v.co for v in b_verts), Vector()) / max(1, len(b_verts))
    b_edges = [e for e in bm.edges if e.is_boundary]
    res = bmesh.ops.extrude_edge_only(bm, edges=b_edges)
    rim = [g for g in res["geom"] if isinstance(g, bmesh.types.BMVert)]
    for rv in rim:
        rad = Vector((0.0, rv.co.y - cuff_cen.y, rv.co.z - cuff_cen.z))
        rv.co = Vector((WRIST_CUT_X + 0.0012, cuff_cen.y + rad.y * 0.80, cuff_cen.z + rad.z * 0.80))
    rim_edges = [e for e in bm.edges if e.is_boundary]
    cv = bm.verts.new(Vector((WRIST_CUT_X + 0.0018, cuff_cen.y, cuff_cen.z)))
    for e in rim_edges:
        bm.faces.new((e.verts[0], e.verts[1], cv))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Leo_Hand_L")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Leo_Hand_L", mesh)
    col.objects.link(obj)

    # Assign exact 00_base_body vertex weights BEFORE Catmull-Clark Subsurf lv1 so Blender natively
    # interpolates every vertex group along topological loops with C2 smoothness (ZERO cross-web KDTree jumps!)
    kd_pre = KDTree(len(data["verts"]))
    for i, p in enumerate(data["verts"]):
        kd_pre.insert(p, i)
    kd_pre.balance()
    vgs_pre: dict[str, bpy.types.VertexGroup] = {}
    for vi, v in enumerate(obj.data.vertices):
        if v.co.x <= 0.735:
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

    # Catmull-Clark Subsurf lv1: smooth anatomical finger silhouette + pure quads + C2 interpolated weights!
    sub = obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    sub.boundary_smooth = "PRESERVE_CORNERS"
    cu._activate_single(obj)
    bpy.ops.object.modifier_apply(modifier=sub.name)

    # Ensure strictly X >= WRIST_CUT_X on every vertex (zero subsurf overshoot below 0.72000)
    for v in obj.data.vertices:
        if v.co.x < WRIST_CUT_X:
            v.co.x = WRIST_CUT_X

    # Compute smooth vertex normals before anatomical sculpting
    obj.data.update()
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.normal_update()
    bm.verts.ensure_lookup_table()

    # Precompute wrist ring center for subtle proximal sleeve-overlap taper (X in [0.720, 0.734])
    wrist_band = [v.co for v in bm.verts if 0.722 <= v.co.x <= 0.735]
    w_cy = sum(p.y for p in wrist_band) / max(1, len(wrist_band))
    w_cz = sum(p.z for p in wrist_band) / max(1, len(wrist_band))

    bones = data["bones"]
    mcp_crowns = landmarks["mcp_crowns"]
    extensor_tendons = landmarks["extensor_tendons"]
    dorsal_veins = landmarks["dorsal_veins"]
    ulnar_styloid = landmarks["ulnar_styloid"]
    palmar_creases = landmarks["palmar_creases"]
    pip_dip_joints = landmarks["pip_dip_joints"]
    nail_specs = landmarks["nail_specs"]

    mcp_amps = {"Index": 0.00165, "Middle": 0.00175, "Ring": 0.00145, "Pinky": 0.00110}
    mcp_list = [mcp_crowns["Index"], mcp_crowns["Middle"], mcp_crowns["Ring"], mcp_crowns["Pinky"]]
    inter_mcp = [0.5 * (mcp_list[i] + mcp_list[i + 1]) for i in range(3)]

    # --- Anatomical Sculpting Pass (athletic male relief, zero bone centerline drift!) ---
    displacements: list[Vector] = []
    for v in bm.verts:
        p = v.co.copy()
        n = v.normal.normalized()
        disp = Vector((0.0, 0.0, 0.0))

        # 0. Subtle proximal cuff-overlap taper inside sleeve (X in [0.720, 0.734] only)
        if p.x < 0.734 and n.x > -0.65:
            taper_w = 1.0 - _smoothstep(0.720, 0.734, p.x)
            rad = Vector((0.0, p.y - w_cy, p.z - w_cz))
            if rad.length > 0.005:
                disp -= rad.normalized() * (0.00065 * taper_w)

        # Skip hidden flat cap face vertices
        if p.x <= WRIST_CUT_X + 0.0022 and n.x < -0.55:
            displacements.append(disp)
            continue

        # 1. Dorsal anatomy (MCP knuckles, extensor tendons, ulnar styloid, subtle veins)
        dorsal_w = _smoothstep(0.18, 0.62, n.z)
        if dorsal_w > 0.001 and 0.748 <= p.x <= 0.892:
            # 1a. 4 defined athletic MCP metacarpal knuckles + inter-knuckle valleys
            for fn, amp in mcp_amps.items():
                mc = mcp_crowns[fn]
                dx = (p.x - mc.x) / 0.0094
                dy = (p.y - mc.y) / 0.0080
                g = math.exp(-(dx * dx + dy * dy))
                disp += Vector((0.0, 0.0, amp * g * dorsal_w))
            for im in inter_mcp:
                dx = (p.x - im.x) / 0.0088
                dy = (p.y - im.y) / 0.0056
                g = math.exp(-(dx * dx + dy * dy))
                disp -= Vector((0.0, 0.0, 0.00055 * g * dorsal_w))

            # 1b. Taut dorsal extensor tendons radiating carpal -> MCP + Thumb EPL
            for fn, poly in extensor_tendons.items():
                d_t, u_t = _pt_polyline_dist(Vector((p.x, p.y, poly[0].z)), [Vector((q.x, q.y, poly[0].z)) for q in poly])
                end_env = _smoothstep(0.0, 0.14, u_t) * (1.0 - _smoothstep(0.88, 1.0, u_t))
                if d_t < 0.015 and end_env > 0.0:
                    amp_t = 0.00095 if fn != "Thumb" else 0.00078
                    ridge = math.exp(-((d_t / 0.0036) ** 2))
                    trough = math.exp(-(((d_t - 0.0064) / 0.0028) ** 2))
                    disp += Vector((0.0, 0.0, (amp_t * ridge - 0.00024 * trough) * end_env * dorsal_w))

            # 1c. Restrained male dorsal branching venous relief
            if 0.775 <= p.x <= 0.858:
                for vpoly in dorsal_veins:
                    dv, uv = _pt_polyline_dist(Vector((p.x, p.y, vpoly[0].z)), [Vector((q.x, q.y, vpoly[0].z)) for q in vpoly])
                    venv = _smoothstep(0.0, 0.15, uv) * (1.0 - _smoothstep(0.85, 1.0, uv))
                    if dv < 0.0075 and venv > 0.0:
                        disp += Vector((0.0, 0.0, 0.00042 * math.exp(-((dv / 0.0023) ** 2)) * venv * dorsal_w))

        # 1d. Ulnar styloid bony wrist eminence (+Y outer dorsal wrist)
        uln_d = (p - ulnar_styloid).length
        if uln_d < 0.023 and p.y > 0.008:
            uln_dir = Vector((0.0, 0.72, 0.69)).normalized()
            uln_w = _smoothstep(0.15, 0.70, n.dot(uln_dir))
            disp += uln_dir * (0.00115 * math.exp(-((uln_d / 0.0095) ** 2)) * uln_w)

        # 1e. First dorsal interosseous muscle fullness (athletic thumb-index web!)
        fdi_c = Vector((0.836, -0.042, 1.474))
        fdi_d = math.hypot((p.x - fdi_c.x) / 0.017, (p.y - fdi_c.y) / 0.013)
        if fdi_d < 2.2 and dorsal_w > 0.05:
            disp += Vector((0.0, 0.0, 0.00085 * math.exp(-(fdi_d * fdi_d)) * dorsal_w))

        # 2. Palmar anatomy (thenar, hypothenar, distal pads, palm hollow, palmar flexion creases)
        palmar_w = _smoothstep(0.18, 0.62, -n.z)
        if palmar_w > 0.001 and 0.752 <= p.x <= 0.880:
            # Athletic thenar eminence (thumb base)
            th_r2 = ((p.x - 0.806) / 0.024) ** 2 + ((p.y + 0.027) / 0.016) ** 2
            if th_r2 < 5.0:
                disp -= Vector((0.0, 0.0, 0.00145 * math.exp(-th_r2) * palmar_w))

            # Athletic hypothenar eminence (pinky-side heel of palm)
            hy_r2 = ((p.x - 0.812) / 0.027) ** 2 + ((p.y - 0.024) / 0.013) ** 2
            if hy_r2 < 5.0:
                disp -= Vector((0.0, 0.0, 0.00120 * math.exp(-hy_r2) * palmar_w))

            # Distal palmar cushion pads just below MCP knuckles
            dp_r2 = ((p.x - 0.858) / 0.012) ** 2 + ((p.y - 0.000) / 0.036) ** 2
            if dp_r2 < 4.5:
                disp -= Vector((0.0, 0.0, 0.00072 * math.exp(-dp_r2) * palmar_w))

            # Central palmar hollow (anatomical concavity)
            hl_r2 = ((p.x - 0.824) / 0.019) ** 2 + ((p.y - 0.002) / 0.017) ** 2
            if hl_r2 < 4.5:
                disp += Vector((0.0, 0.0, 0.00085 * math.exp(-hl_r2) * palmar_w))

            # Anatomical palmar flexion creases (crisp sculpted inward grooves)
            for cname, cpoly in palmar_creases.items():
                dc, uc = _pt_polyline_dist(Vector((p.x, p.y, cpoly[0].z)), cpoly)
                cenv = _smoothstep(0.0, 0.12, uc) * (1.0 - _smoothstep(0.88, 1.0, uc))
                if dc < 0.0075 and cenv > 0.0:
                    depth = 0.00055 if "wrist" not in cname else 0.00034
                    sig = 0.0024 if "wrist" not in cname else 0.0019
                    disp += Vector((0.0, 0.0, depth * math.exp(-((dc / sig) ** 2)) * cenv * palmar_w))

        # 3. PIP / DIP finger joint modeling (subtle dorsal lip, lateral condyles, palmar crease)
        for jinfo in pip_dip_joints:
            rel = p - jinfo["pos"]
            if rel.length > 0.016:
                continue
            along = rel.dot(jinfo["fwd"])
            lat = rel.dot(jinfo["side"])
            vert = rel.dot(jinfo["up"])
            if abs(along) > 0.0095 or abs(lat) > 0.012:
                continue
            ga = math.exp(-((along / 0.0042) ** 2))
            nd = n.dot(jinfo["up"])
            ns = abs(n.dot(jinfo["side"]))
            if nd > 0.30:
                disp += jinfo["up"] * (0.00048 * ga * _smoothstep(0.30, 0.78, nd))
            elif nd < -0.30:
                ga_c = math.exp(-((along / 0.0022) ** 2))
                disp += jinfo["up"] * (0.00038 * ga_c * _smoothstep(0.30, 0.78, -nd))
            if ns > 0.45 and abs(vert) < 0.006:
                sign_s = 1.0 if lat >= 0.0 else -1.0
                disp += jinfo["side"] * (sign_s * 0.00028 * ga * _smoothstep(0.45, 0.85, ns))

        # 4. Recessed full-width anatomical nail bed + eponychium/lateral nail folds (metric half_w!)
        for fn in FINGERS:
            fr = frames[f"{fn}3"]
            rel = p - fr["head"]
            if rel.length > fr["length"] * 1.45:
                continue
            t_along = rel.dot(fr["fwd"]) / max(1e-6, fr["length"])
            if not (0.14 <= t_along <= 1.06):
                continue
            nd = n.dot(fr["up"])
            if nd < 0.22:
                continue
            nspec = nail_specs[fn]
            t0, t1, half_w = nspec["t0"], nspec["t1"], nspec["half_w"]
            lat = rel.dot(fr["side"])
            ey = ((t_along - t0) / max(1e-5, t1 - t0)) * 2.0 - 1.0
            ex = lat / max(1e-5, half_w)
            # Squoval distance (power 2.8 matches masculine nail outline)
            r_sq = (abs(ex) ** 2.8 + abs(ey) ** 2.8) ** (1.0 / 2.8)
            if r_sq < 1.06:
                bed_mask = 1.0 - _smoothstep(0.76, 1.04, r_sq)
                tip_fade = 1.0 - 0.60 * _smoothstep(0.58, 1.0, ey)
                disp -= fr["up"] * (0.00024 * bed_mask * tip_fade)
            if 0.90 <= r_sq <= 1.38 and ey < 0.62:
                rim_ring = math.exp(-(((r_sq - 1.12) / 0.14) ** 2))
                prox_boost = 1.35 if ey < -0.52 else 0.85
                disp += fr["up"] * (0.00024 * rim_ring * prox_boost * _smoothstep(0.25, 0.72, nd))

        displacements.append(disp)

    for v, d in zip(bm.verts, displacements):
        v.co += d
        if v.co.x < WRIST_CUT_X:
            v.co.x = WRIST_CUT_X

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.normal_update()

    # --- Clean 2-Island Anatomical UV Unwrap (Dorsal top half, Palmar bottom half, Cap corner) ---
    # Classify every face by position relative to nearest bone's local dorsal plane!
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
        c = f.calc_center_median()
        if c.x <= WRIST_CUT_X + 0.0025 and f.normal.x < -0.45:
            face_region[f.index] = 0
            continue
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

    # Mark clean seams along region transitions
    for e in bm.edges:
        e.seam = False
        if len(e.link_faces) == 2:
            if face_region[e.link_faces[0].index] != face_region[e.link_faces[1].index]:
                e.seam = True

    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    # Run Blender Angle-Based (ABF) conformal unwrap -> zero overlap, low distortion on curved finger sides!
    if not obj.data.uv_layers:
        obj.data.uv_layers.new(name="UVMap")
    cu._activate_single(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.02, correct_aspect=True)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Deterministically orient & pack the 3 islands cleanly inside [0,1]x[0,1]:
    #   DORSAL -> U in [0.05, 0.95], V in [0.53, 0.96] (+U = +X wrist->tips, +V = +Y thumb->pinky)
    #   PALMAR -> U in [0.05, 0.95], V in [0.04, 0.47] (+U = +X wrist->tips, +V = +Y thumb->pinky)
    #   CAP    -> tucked neatly in [0.015, 0.055] x [0.475, 0.515]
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
        # Fit best 2D similarity (rotation + optional mirror) aligning UV to world (+X, +Y)
        pts_uv = np.array([[uv_layer[li].uv.x, uv_layer[li].uv.y] for li, _ in loops_info], dtype=np.float64)
        pts_xy = np.array([[co.x, co.y] for _, co in loops_info], dtype=np.float64)
        c_uv = pts_uv.mean(axis=0)
        c_xy = pts_xy.mean(axis=0)
        duv = pts_uv - c_uv
        dxy = pts_xy - c_xy
        # Procrustes 2x2 rotation (allow proper rotation only so UV winding never flips!)
        H = duv.T @ dxy
        U_m, _S, Vt = np.linalg.svd(H)
        R = Vt.T @ U_m.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1.0
            R = Vt.T @ U_m.T
        aligned = duv @ R.T
        # Check orientation sign vs +X (wrist->tips) and +Y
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
    _orient_and_pack_island(region_loops[0], (0.012, 0.048), (0.478, 0.514))

    for p in obj.data.polygons:
        p.use_smooth = True

    # Measure exact wrist cross-sections at key X datums for 02_turtleneck_sweater_sleeves & Wave 3
    wrist_datums = {}
    for xq in (0.720, 0.740, 0.750, 0.760, 0.76922):
        band = [v.co for v in obj.data.vertices if abs(v.co.x - xq) <= 0.0045]
        if band:
            ys = [p.y for p in band]
            zs = [p.z for p in band]
            cy = 0.5 * (min(ys) + max(ys))
            cz = 0.5 * (min(zs) + max(zs))
            wrist_datums[f"x_{xq:.5f}"] = {
                "center_yz_m": [round(cy, 5), round(cz, 5)],
                "half_width_y_m": round(0.5 * (max(ys) - min(ys)), 5),
                "half_height_z_m": round(0.5 * (max(zs) - min(zs)), 5),
                "y_range_m": [round(min(ys), 5), round(max(ys), 5)],
                "z_range_m": [round(min(zs), 5), round(max(zs), 5)],
            }

    skin_bvh = cu.build_bvh_from_object(obj, evaluated=True)
    return obj, skin_bvh, wrist_datums


def export_uv_cache(
    hand_obj: bpy.types.Object,
    bones: dict[str, dict],
    frames: dict[str, dict],
    landmarks: dict,
    out_path: Path,
) -> None:
    """Export triangulated UV + 3D position/normal arrays + anatomy landmarks for 2K texture baking."""
    mesh = hand_obj.data
    uv_layer = mesh.uv_layers.active.data
    verts = mesh.vertices

    tri_uv = []
    tri_pos = []
    tri_nrm = []
    for poly in mesh.polygons:
        ls = list(poly.loop_indices)
        # Fan-triangulate quad (0,1,2) and (0,2,3)
        for k in range(1, len(ls) - 1):
            l_ids = (ls[0], ls[k], ls[k + 1])
            uvs = [[uv_layer[li].uv.x, uv_layer[li].uv.y] for li in l_ids]
            v_ids = [mesh.loops[li].vertex_index for li in l_ids]
            pos = [[verts[vi].co.x, verts[vi].co.y, verts[vi].co.z] for vi in v_ids]
            nrm = [[verts[vi].normal.x, verts[vi].normal.y, verts[vi].normal.z] for vi in v_ids]
            tri_uv.append(uvs)
            tri_pos.append(pos)
            tri_nrm.append(nrm)

    # Serialize anatomy landmarks as JSON string inside npz
    lm_json = {
        "wrist_head": list(landmarks["wrist_head"]),
        "ulnar_styloid": list(landmarks["ulnar_styloid"]),
        "mcp_crowns": {k: list(v) for k, v in landmarks["mcp_crowns"].items()},
        "extensor_tendons": {k: [list(p) for p in pts] for k, pts in landmarks["extensor_tendons"].items()},
        "dorsal_veins": [[list(p) for p in pts] for pts in landmarks["dorsal_veins"]],
        "palmar_creases": {k: [list(p) for p in pts] for k, pts in landmarks["palmar_creases"].items()},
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
        "fingertips": {
            fn: {
                "head": list(frames[f"{fn}3"]["head"]),
                "tail": list(frames[f"{fn}3"]["tail"]),
                "fwd": list(frames[f"{fn}3"]["fwd"]),
                "side": list(frames[f"{fn}3"]["side"]),
                "up": list(frames[f"{fn}3"]["up"]),
                "length": float(frames[f"{fn}3"]["length"]),
                **landmarks["nail_specs"][fn],
            }
            for fn in FINGERS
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
    print(f"[hands] Exported UV surface cache ({len(tri_uv)} tris) -> {out_path}")


# ---------------------------------------------------------------------------
# 4. 5 Sculpted Masculine Fingernails (Parametric [0,1]x[0,1] UVs, Exact -bz)
# ---------------------------------------------------------------------------

def _build_nail_plate_solid(
    name: str,
    top_pts: list[list[Vector]],
    bot_pts: list[list[Vector]],
    mat: bpy.types.Material,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Build closed manifold pure-quad fingernail solid with parametric [0,1]x[0,1] UV coordinates."""
    nu = len(top_pts)
    nv = len(top_pts[0])
    bm = bmesh.new()
    uv_lay = bm.loops.layers.uv.new("UVMap")
    tv = [[bm.verts.new(top_pts[i][j]) for j in range(nv)] for i in range(nu)]
    bv = [[bm.verts.new(bot_pts[i][j]) for j in range(nv)] for i in range(nu)]

    def _add_quad(vs, uvs):
        f = bm.faces.new(vs)
        for loop, uv in zip(f.loops, uvs):
            loop[uv_lay].uv = uv
        return f

    u_vals = [i / (nu - 1) for i in range(nu)]
    v_vals = [j / (nv - 1) for j in range(nv)]

    # Top visible keratin plate + hidden underside
    for i in range(nu - 1):
        for j in range(nv - 1):
            _add_quad(
                (tv[i][j], tv[i + 1][j], tv[i + 1][j + 1], tv[i][j + 1]),
                ((u_vals[i], v_vals[j]), (u_vals[i + 1], v_vals[j]), (u_vals[i + 1], v_vals[j + 1]), (u_vals[i], v_vals[j + 1])),
            )
            _add_quad(
                (bv[i][j], bv[i][j + 1], bv[i + 1][j + 1], bv[i + 1][j]),
                ((u_vals[i], v_vals[j]), (u_vals[i], v_vals[j + 1]), (u_vals[i + 1], v_vals[j + 1]), (u_vals[i + 1], v_vals[j])),
            )
    # Proximal cuticle & distal free-edge rims
    for i in range(nu - 1):
        _add_quad(
            (bv[i][0], bv[i + 1][0], tv[i + 1][0], tv[i][0]),
            ((u_vals[i], 0.0), (u_vals[i + 1], 0.0), (u_vals[i + 1], 0.02), (u_vals[i], 0.02)),
        )
        _add_quad(
            (bv[i + 1][nv - 1], bv[i][nv - 1], tv[i][nv - 1], tv[i + 1][nv - 1]),
            ((u_vals[i + 1], 0.98), (u_vals[i], 0.98), (u_vals[i], 1.0), (u_vals[i + 1], 1.0)),
        )
    # Lateral nail edges
    for j in range(nv - 1):
        _add_quad(
            (bv[0][j + 1], bv[0][j], tv[0][j], tv[0][j + 1]),
            ((0.0, v_vals[j + 1]), (0.0, v_vals[j]), (0.02, v_vals[j]), (0.02, v_vals[j + 1])),
        )
        _add_quad(
            (bv[nu - 1][j], bv[nu - 1][j + 1], tv[nu - 1][j + 1], tv[nu - 1][j]),
            ((0.98, v_vals[j]), (0.98, v_vals[j + 1]), (1.0, v_vals[j + 1]), (1.0, v_vals[j])),
        )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    for p in obj.data.polygons:
        p.use_smooth = True
    return obj


def create_fingernails_left(
    hand_obj: bpy.types.Object,
    skin_bvh: BVHTree,
    frames: dict[str, dict],
    landmarks: dict,
    mat_nail: bpy.types.Material,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Build 5 full-width metric masculine trimmed fingernail plates conformed to recessed nail beds."""
    nail_specs = landmarks["nail_specs"]
    parts: list[bpy.types.Object] = []

    # Build KDTree on final sculpted Leo_Hand_L so each nail vertex copies exact skin weights!
    vg_names_h = {vg.index: vg.name for vg in hand_obj.vertex_groups}
    hand_weights = []
    kd_hand = KDTree(len(hand_obj.data.vertices))
    for i, v in enumerate(hand_obj.data.vertices):
        kd_hand.insert(v.co, i)
        hand_weights.append({vg_names_h[g.group]: float(g.weight) for g in v.groups if g.weight > 1e-4})
    kd_hand.balance()

    for fn in FINGERS:
        fr = frames[f"{fn}3"]
        h, fwd, side, up = fr["head"], fr["fwd"], fr["side"], fr["up"]
        length = fr["length"]
        spec = nail_specs[fn]
        t0, t1, half_w, thick = spec["t0"], spec["t1"], spec["half_w"], spec["thick"]

        nu, nv = 14, 14
        top_pts: list[list[Vector]] = []
        bot_pts: list[list[Vector]] = []
        for i in range(nu):
            u = (i / (nu - 1)) * 2.0 - 1.0  # -1..+1 across width
            row_t, row_b = [], []
            for j in range(nv):
                v = (j / (nv - 1)) * 2.0 - 1.0  # -1 cuticle .. +1 free tip
                # Masculine squoval outline: gently rounded proximal cuticle, fuller shoulders, short blunt-rounded tip
                prox_taper = 0.22 if v < 0.0 else 0.14
                ex = u * math.sqrt(max(0.0, 1.0 - prox_taper * v * v))
                ey = v * math.sqrt(max(0.0, 1.0 - 0.22 * u * u))
                tc = t0 + (t1 - t0) * (ey * 0.5 + 0.5)
                base_p = h + fwd * (tc * length)

                # Metric full-width lateral projection + gentle transverse curvature wrap (~22 deg at edges)
                tilt = math.radians(ex * 22.0)
                ray_dir = -(up * math.cos(tilt) + side * math.sin(tilt)).normalized()
                ray_orig = base_p + side * (ex * half_w) + up * 0.024

                loc, nrm, _idx, _d = skin_bvh.ray_cast(ray_orig, ray_dir, 0.036)
                if loc is None:
                    loc, nrm, _idx, _d = skin_bvh.find_nearest(base_p + side * (ex * half_w) + up * 0.004)
                n = nrm.normalized()

                # Flush taper underneath proximal cuticle fold (v -> -1), crisp transverse arch,
                # slight free-edge lip at v -> +1, and lateral borders tucked snugly inside lateral sulci!
                cuticle_ramp = _smoothstep(-1.0, -0.45, v)
                side_taper = 0.35 + 0.65 * (1.0 - (abs(u) ** 2.6))
                free_edge = _smoothstep(0.72, 1.0, v)
                h_out = 0.00004 + thick * cuticle_ramp * side_taper + 0.00007 * free_edge
                h_in = -0.00038 * (1.0 - 0.50 * free_edge)
                row_t.append(loc + n * h_out)
                row_b.append(loc + n * h_in)
            top_pts.append(row_t)
            bot_pts.append(row_b)

        pobj = _build_nail_plate_solid(f"_nail_{fn}_L", top_pts, bot_pts, mat_nail, col)
        # Copy exact underlying Leo_Hand_L skin weights (restricted to this finger's distal/middle bones!)
        # so the proximal nail bed deforms 100.0% identically with the skin even in extreme fist curls!
        allowed = {f"mixamorig:LeftHand{fn}3", f"mixamorig:LeftHand{fn}2"}
        vgs_p: dict[str, bpy.types.VertexGroup] = {}
        for vi, vv in enumerate(pobj.data.vertices):
            nbrs = kd_hand.find_n(vv.co, 3)
            acc: dict[str, float] = {}
            for _c, idx, dist in nbrs:
                ws = 1.0 / max(dist, 1e-5)
                for bn, bw in hand_weights[idx].items():
                    if bn in allowed:
                        acc[bn] = acc.get(bn, 0.0) + bw * ws
            if not acc:
                acc = {f"mixamorig:LeftHand{fn}3": 1.0}
            tot = sum(acc.values())
            for bn, bw in acc.items():
                if bn not in vgs_p:
                    vgs_p[bn] = pobj.vertex_groups.new(name=bn)
                vgs_p[bn].add([vi], bw / tot, "REPLACE")
        parts.append(pobj)

    joined = cu.join_objects(parts, "Leo_Nails_L")
    for p in joined.data.polygons:
        p.use_smooth = True
    return joined


# ---------------------------------------------------------------------------
# 5. Blender 5.3.1 PBR Materials (Packed 2K Skin + 1K Nails, sheen=0.0)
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


def build_hand_skin_material() -> bpy.types.Material:
    """2K UV-mapped weathered athletic Slavic male hand skin (#B17F68, rough 0.42-0.65, sheen=0.0)."""
    mat, nt, bsdf, _ = cu._new_material("Mat_Leo_HandSkin")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1080, 0)

    # 2K Albedo
    t_col = nt.nodes.new("ShaderNodeTexImage")
    t_col.location = (-740, 260)
    t_col.image = _load_packed_image("hand_skin_albedo.png", "sRGB")
    nt.links.new(tc.outputs["UV"], t_col.inputs["Vector"])

    # Cycles crevice AO for deep interdigital / palmar fold grounding
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.location = (-460, 60)
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.016
    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.location = (-160, 220)
    mix_ao.inputs["Factor"].default_value = 0.36
    nt.links.new(t_col.outputs["Color"], mix_ao.inputs["A"])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

    # 2K Roughness (strictly mapped inside [0.42, 0.65])
    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.location = (-740, -60)
    t_rgh.image = _load_packed_image("hand_skin_roughness.png", "Non-Color")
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

    # 2K OpenGL +Y Tangent-Space Normal (crisp pore, knuckle wrinkle & palmar crease relief)
    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.location = (-740, -360)
    t_nrm.image = _load_packed_image("hand_skin_normal.png", "Non-Color")
    nt.links.new(tc.outputs["UV"], t_nrm.inputs["Vector"])
    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.location = (-340, -360)
    nrm.space = "TANGENT"
    nrm.inputs["Strength"].default_value = 0.78
    nt.links.new(t_nrm.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])

    # Photorealistic Cycles hand SSS: small 2.4 mm scale prevents waxy finger washout!
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.44
    bsdf.inputs["Coat Weight"].default_value = 0.04
    bsdf.inputs["Coat Roughness"].default_value = 0.42
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.14
        bsdf.inputs["Subsurface Scale"].default_value = 0.0024
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.36, 0.18)
    return cu.enforce_pbr_invariants(mat)


def build_fingernail_material() -> bpy.types.Material:
    """1K UV-mapped natural masculine keratin fingernail shader (lunula + free edge, coat=0.35/0.12, sheen=0.0)."""
    mat, nt, bsdf, _ = cu._new_material("Mat_Leo_FingerNail")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1040, 0)

    t_col = nt.nodes.new("ShaderNodeTexImage")
    t_col.location = (-700, 260)
    t_col.image = _load_packed_image("nail_keratin_albedo.png", "sRGB")
    t_col.extension = "EXTEND"
    nt.links.new(tc.outputs["UV"], t_col.inputs["Vector"])
    nt.links.new(t_col.outputs["Color"], bsdf.inputs["Base Color"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.location = (-700, -40)
    t_rgh.image = _load_packed_image("nail_keratin_roughness.png", "Non-Color")
    t_rgh.extension = "EXTEND"
    nt.links.new(tc.outputs["UV"], t_rgh.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (-340, -40)
    mr.clamp = True
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 1.0
    mr.inputs["To Min"].default_value = 0.045
    mr.inputs["To Max"].default_value = 0.96
    nt.links.new(t_rgh.outputs["Color"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.location = (-700, -340)
    t_nrm.image = _load_packed_image("nail_keratin_normal.png", "Non-Color")
    t_nrm.extension = "EXTEND"
    nt.links.new(tc.outputs["UV"], t_nrm.inputs["Vector"])
    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.location = (-340, -340)
    nrm.space = "TANGENT"
    nrm.inputs["Strength"].default_value = 1.0
    nt.links.new(t_nrm.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])

    # Exact brief spec: roughness ~= 0.24-0.32 (via map), Coat = 0.35, Coat Roughness = 0.12, sheen = 0.0
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.46
    bsdf.inputs["Coat Weight"].default_value = 0.35
    bsdf.inputs["Coat Roughness"].default_value = 0.12
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.08
        bsdf.inputs["Subsurface Scale"].default_value = 0.0018
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.45, 0.28)
    return cu.enforce_pbr_invariants(mat)


# ---------------------------------------------------------------------------
# 6. Clean <=4 Skin Weight Hygiene (C2-Subsurf + Laplacian Smooth + th_bad=0)
# ---------------------------------------------------------------------------

def refine_hand_weights_left(
    hand_obj: bpy.types.Object,
    bones: dict[str, dict],
) -> dict:
    """Refine Catmull-Clark interpolated weights: topological Laplacian smooth on wrist/thumb web,
    smooth dorsal wrist Thumb1 firewall (th_bad=0), <=4 influences, strict 1.0 normalization."""
    wr_h = bones["mixamorig:LeftHand"]["head"]
    wr_x, wr_z = float(wr_h.x), float(wr_h.z)

    vg_names = {vg.index: vg.name for vg in hand_obj.vertex_groups}
    n_verts = len(hand_obj.data.vertices)

    # Read current C2-interpolated weights into dict list
    w_list: list[dict[str, float]] = []
    for v in hand_obj.data.vertices:
        d = {}
        for g in v.groups:
            if g.weight > 1e-5:
                bn = vg_names.get(g.group, "")
                if bn.startswith("mixamorig:LeftHand") or bn == "mixamorig:LeftForeArm":
                    d[bn] = float(g.weight)
        if not d:
            d = {"mixamorig:LeftHand": 1.0}
        w_list.append(d)

    # Build topological vertex adjacency graph (respects thin webs — NEVER bleeds across palm/dorsum!)
    adj: list[list[int]] = [[] for _ in range(n_verts)]
    for e in hand_obj.data.edges:
        a, b = e.vertices[0], e.vertices[1]
        adj[a].append(b)
        adj[b].append(a)

    # 3 gentle topological Laplacian smoothing passes ONLY on wrist & thumb-index web transition zone
    coords = [v.co.copy() for v in hand_obj.data.vertices]
    smooth_verts = [
        vi for vi, p in enumerate(coords)
        if (0.736 <= p.x <= 0.790) or (0.785 <= p.x <= 0.862 and p.y <= -0.014)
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

    # Smooth dorsal wrist Thumb1 firewall (th_bad=0, smooth ramp over [wr_x+0.016, wr_x+0.032])
    th_scrubbed = 0
    for vi, p in enumerate(coords):
        d = w_list[vi]
        # Proximal sleeve overlap smooth blend to 100% LeftForeArm
        if p.x <= 0.746:
            fa_mix = 1.0 - _smoothstep(0.734, 0.746, p.x)
            if fa_mix > 0.0:
                new_d = {bn: bw * (1.0 - fa_mix) for bn, bw in d.items()}
                new_d["mixamorig:LeftForeArm"] = new_d.get("mixamorig:LeftForeArm", 0.0) + fa_mix
                d = new_d

        # Dorsal wrist Thumb1 firewall: strictly 0.0 for x <= wr_x + 0.016 & z >= wr_z - 0.009,
        # smoothly ramping up over 16 mm distally so zero crease step ever forms!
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

    # Write back strictly <=4 normalized vertex groups
    hand_obj.vertex_groups.clear()
    vgs: dict[str, bpy.types.VertexGroup] = {}
    for vi, d in enumerate(w_list):
        top = [(bn, bw) for bn, bw in sorted(d.items(), key=lambda kv: -kv[1])[:4] if bw > 1e-4]
        tot = sum(bw for _, bw in top)
        if tot <= 1e-6:
            top = [("mixamorig:LeftHand", 1.0)]
            tot = 1.0
        for bn, bw in top:
            if bn not in vgs:
                vgs[bn] = hand_obj.vertex_groups.new(name=bn)
            vgs[bn].add([vi], bw / tot, "REPLACE")

    return {"dorsal_wrist_thumb_scrubbed": th_scrubbed, "laplacian_smoothed_verts": len(smooth_verts)}


def mirror_object_to_right(src: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    """Mathematically mirror Left (+X) object -> Right (-X) with 0.000 mm error & swapped VGs."""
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
# 7. Quantitative Audits: 15/15 Bone Centering, Mirror Error, Skin & Weight Hygiene
# ---------------------------------------------------------------------------

def verify_bone_containment_and_centering(
    mesh_obj: bpy.types.Object,
    bones: dict[str, dict],
    side: str,
) -> dict:
    """Verify ALL 15 finger bones sit strictly inside & dead-center inside their phalanx cross-section."""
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

            # Measure lateral centering error along +-side at midpoint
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
    """Measure exact vertex-to-vertex L->R mirror max error in millimeters."""
    assert len(obj_l.data.vertices) == len(obj_r.data.vertices)
    max_err = 0.0
    for vl, vr in zip(obj_l.data.vertices, obj_r.data.vertices):
        mir = Vector((-vl.co.x, vl.co.y, vl.co.z))
        err = (mir - vr.co).length
        if err > max_err:
            max_err = err
    return round(max_err * 1000.0, 6)


def audit_weights_and_hygiene(objs: list[bpy.types.Object], bones: dict[str, dict]) -> dict:
    """Run full Gate-7 weight hygiene + world_bad_lr + dorsal-wrist th_bad check across all meshes."""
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
    print("[hands] Extracting Left hand data read-only from Leo 00_base_body/base_body.blend...")
    data = load_base_hand_data()
    frames = _compute_finger_frames(data["bones"])
    landmarks = _build_anatomy_landmarks(data["bones"], frames)

    cu.reset_scene(enable_extensions=False)
    col = cu.ensure_collection(COLLECTION_NAME)

    print("[hands] Building sculpted pure-quad Leo_Hand_L (X >= 0.72000 m, clean 2-island UV)...")
    hand_l, skin_bvh, wrist_datums = build_sculpted_hand_left(data, frames, landmarks, col)

    if args.export_uv_cache:
        export_uv_cache(hand_l, data["bones"], frames, landmarks, Path(args.export_uv_cache))
        return

    print("[hands] Loading 2K skin + 1K fingernail PBR materials (sheen=0.0, rough>=0.045)...")
    mat_skin = build_hand_skin_material()
    mat_nail = build_fingernail_material()
    hand_l.data.materials.append(mat_skin)

    print("[hands] Refining C2-Subsurf Mixamo weights (Laplacian web/wrist smooth, th_bad=0)...")
    w_info = refine_hand_weights_left(hand_l, data["bones"])

    print("[hands] Building 5 full-width masculine fingernails seated in recessed nail beds...")
    nails_l = create_fingernails_left(hand_l, skin_bvh, frames, landmarks, mat_nail, col)

    print("[hands] Mirroring Leo_Hand_L & Leo_Nails_L -> Right (-X) mathematically (0.000 mm err)...")
    hand_r = mirror_object_to_right(hand_l, col)
    nails_r = mirror_object_to_right(nails_l, col)

    all_objs = [hand_l, hand_r, nails_l, nails_r]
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
        bm_chk.free()
        st.update({"quads": quads, "tris": tris, "ngons": ngons, "non_manifold": nm, "zero_area": za, "loose_verts": lv})
        stats[o.name] = st
        print(f"  [mesh] {o.name:16s}: v={st['verts']:5d} p={st['polys']:5d} q={quads} t={tris} ng={ngons} nm={nm} za={za} lv={lv}")
        if nm > 0 or za > 0 or lv > 0:
            raise RuntimeError(f"Mesh hygiene error on {o.name}: nm={nm}, za={za}, lv={lv}")

    # Enforce PBR invariants on all materials
    for m in bpy.data.materials:
        cu.enforce_pbr_invariants(m)

    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    # Quantitative verification audits
    hand_mirror_err = verify_mirror_symmetry(hand_l, hand_r)
    nail_mirror_err = verify_mirror_symmetry(nails_l, nails_r)
    chk_l = verify_bone_containment_and_centering(hand_l, data["bones"], "Left")
    chk_r = verify_bone_containment_and_centering(hand_r, data["bones"], "Right")
    w_audit = audit_weights_and_hygiene(all_objs, data["bones"])

    print(f"[hands] Mirror symmetry max err: Hands={hand_mirror_err} mm, Nails={nail_mirror_err} mm")
    print(f"[hands] Left  15/15 finger bones inside: {chk_l['all_15_bones_inside']} ({chk_l['bones_inside_count']}/15, max_lat_off={chk_l['max_lateral_center_offset_mm']} mm)")
    print(f"[hands] Right 15/15 finger bones inside: {chk_r['all_15_bones_inside']} ({chk_r['bones_inside_count']}/15, max_lat_off={chk_r['max_lateral_center_offset_mm']} mm)")
    print(f"[hands] Weight hygiene: {w_audit}")

    assert hand_mirror_err == 0.0 and nail_mirror_err == 0.0, f"Mirror err nonzero: {hand_mirror_err}, {nail_mirror_err}"
    assert chk_l["all_15_bones_inside"] and chk_r["all_15_bones_inside"], "Not all 15/15 finger bones inside mesh!"
    assert w_audit["all_clean"], f"Weight hygiene failed: {w_audit}"

    l_pts = [o.matrix_world @ Vector(c) for o in (hand_l, nails_l) for c in o.bound_box]
    r_pts = [o.matrix_world @ Vector(c) for o in (hand_r, nails_r) for c in o.bound_box]

    meta = {
        "asset": "Leo 'Ghost' Volkov (#03, 1.82 m) — Wave 2A Bare Athletic Male Hands & 10 Sculpted Fingernails (NO Gloves)",
        "collection": COLLECTION_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "gloves_or_watch": False,
        "wrist_overlap_datum": {
            "proximal_cut_x_m": WRIST_CUT_X,
            "wrist_joint_x_m": round(float(data["bones"]["mixamorig:LeftHand"]["head"].x), 5),
            "proximal_extension_mm": round((float(data["bones"]["mixamorig:LeftHand"]["head"].x) - WRIST_CUT_X) * 1000.0, 2),
            "sleeve_cuff_expected_x_range_m": [0.742, 0.760],
            "sleeve_overlap_mm_range": [
                round((0.742 - WRIST_CUT_X) * 1000.0, 1),
                round((0.760 - WRIST_CUT_X) * 1000.0, 1),
            ],
            "wrist_cross_sections_left_m": wrist_datums,
        },
        "bounds_left_m": {
            "min": [round(min(p[k] for p in l_pts), 5) for k in range(3)],
            "max": [round(max(p[k] for p in l_pts), 5) for k in range(3)],
        },
        "bounds_right_m": {
            "min": [round(min(p[k] for p in r_pts), 5) for k in range(3)],
            "max": [round(max(p[k] for p in r_pts), 5) for k in range(3)],
        },
        "symmetry": {
            "post_mirror_max_err_mm": max(hand_mirror_err, nail_mirror_err),
            "hand_mirror_max_err_mm": hand_mirror_err,
            "nails_mirror_max_err_mm": nail_mirror_err,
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
        "meshes": stats,
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    print(f"[hands] Saved {OUT_BLEND} ({meta['total_verts']} verts, {meta['total_polys']} polys, nm=0, err=0.0 mm)")


if __name__ == "__main__":
    main()
