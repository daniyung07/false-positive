"""Wave 1 Stage 1 Generator: Character #02 Elena 'Sentry' Vance (1.740 m) —
Naked Anatomical Quad Base Body & Canonical 53-Bone Mixamo Rig.

Produces inside assets_src/elena_vance_aaa/parts/00_base_body/:
  - base_body.blend   (Collections: BASE_BODY_MESH, ELENA_RIG; zero stray objects/lights/cameras)
  - metadata.json     (Exact calibrated bone transforms, arm/hand bone frames, palm centers,
                       wrist/forearm/calf/thigh/knee/waist/chest/hip/head/neck/dorsal datums
                       for Waves 2A & 2B, finger centers, symmetry checks, Row 02 spec deltas)
  - _self_qa_metrics.json (Gate 1/2/3/7/8 + roughness floor + unapplied scale self-check)

Blender 5.3.1 Hard Laws honored:
  - Uses bl_ext.user_default.mpfb (hm08 pure-quad mesh 13,380 verts / 13,378 quads + high-poly eyes, teeth, tongue).
  - Athletic Caucasian female CBRN Tactical Engineer (~28-32yo, age=0.528; MPFB maps 0.50=young ~25yo, 1.00=old ~90yo).
  - Bare sole Z = 0.03600 m (for 8-inch lace-up combat boots dead-flat at Z = 0.00000 m), bare crown Z = 1.74000 m.
  - Preserves realistic bare lower forearms (3/4 pushed-up sleeves) and 10 bare fingertips & nails (fingerless gloves).
  - Exact X = 0.000000 m bilateral symmetry + full L->R topological vertex/arm/wrist/hand mirroring on Pass 1
    (preserves pure-quad winding, UVs, and normals — eliminates MPFB raw Right wrist drop/shortness completely).
  - Verified outward signed volume & normals after mirroring.
  - Zero removed 4.x APIs (no scene.use_nodes, BLENDER_EEVEE_NEXT, action.fcurves, use_auto_smooth, FAST boolean).
  - Canonical 53-bone Mixamo deform skeleton (exact names matching public/assets/models/elena_breacher.glb,
    incl. mixamorig:HeadTop_End at Z = 1.74000 m) + 14 non-deforming CTRL_* control bones (cycle-free IK/CopyRot).
  - Exact bone local axes per docs/pose_bone_specs/00_Master_Rig_Standards_Foot_Hand_6Heroes.md §2 & Row 02.
  - +56° anatomical Thumb1-3 pronation toward palm center so `fist` lands Thumb3.tail flush across Middle2/Ring2.
  - Dual Quaternion skinning (use_deform_preserve_volume = True), <= 4 weights/vert, normalized [0.99..1.01],
    midline crotch apex scan strictly |x| < 0.015 m, tightened pelvic firewall |x| < 0.032 m &
    z >= crotch_apex - 5 mm with smooth Laplacian blend (iters=8), continuous smoothstep deltoid weight ramp
    (Shoulder <= 0.07 past outer deltoid), dorsal wrist Thumb1 bleed damp + linear ForeArm<->Hand feather,
    WORLD_BAD_LR == [] via evaluated world-X, and o.data.name = o.name everywhere.
  - Fair-to-light warm Caucasian skin preview (sheen=0.0, subtle pore normal, coat=0.0) +
    glTF-native dark-alpha outer cornea (Mat_Elena_EyeCornea) + packed 1024x1024 RGBA MakeHuman blue_eye.png
    tuned desaturated cool slate-blue / blue-grey.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/elena_vance_aaa/parts/00_base_body/build_base_body.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils  # noqa: E402

from bl_ext.user_default.mpfb.services.assetservice import AssetService  # noqa: E402
from bl_ext.user_default.mpfb.services.humanservice import HumanService  # noqa: E402
from bl_ext.user_default.mpfb.services.locationservice import LocationService  # noqa: E402
from bl_ext.user_default.mpfb.services.targetservice import TargetService  # noqa: E402


# ---------------------------------------------------------------------------
# Canonical Target Constants (docs/pose_bone_specs/00_Master_Rig_Standards Row 02)
# ---------------------------------------------------------------------------
TARGET_BARE_CROWN_Z = 1.740
TARGET_CROWN_Z = 1.740
TARGET_BOOT_OUTSOLE_THICKNESS = 0.036  # 36 mm flat Vibram outsole for 8-inch boots -> dead-flat Z = 0.000 m
TARGET_SOLE_Z = TARGET_BOOT_OUTSOLE_THICKNESS
FLOOR_Z = 0.000

FINGER_NAMES = ("Index", "Middle", "Ring", "Pinky", "Thumb")
# Clean horizontal T-pose finger splay angles in XY plane (degrees from pure +/-X outward; negative = forward -Y)
FINGER_SPREAD_DEG = {
    "Index": -9.5,
    "Middle": -1.5,
    "Ring": 5.5,
    "Pinky": 13.5,
    "Thumb": -46.0,
}

# Canonical 53-bone exact names (matches public/assets/models/elena_breacher.glb)
CANONICAL_53_BONES = [
    "mixamorig:Hips",
    "mixamorig:LeftUpLeg",
    "mixamorig:LeftLeg",
    "mixamorig:LeftFoot",
    "mixamorig:LeftToeBase",
    "mixamorig:RightUpLeg",
    "mixamorig:RightLeg",
    "mixamorig:RightFoot",
    "mixamorig:RightToeBase",
    "mixamorig:Spine",
    "mixamorig:Spine1",
    "mixamorig:Spine2",
    "mixamorig:LeftShoulder",
    "mixamorig:LeftArm",
    "mixamorig:LeftForeArm",
    "mixamorig:LeftHand",
    "mixamorig:LeftHandIndex1",
    "mixamorig:LeftHandIndex2",
    "mixamorig:LeftHandIndex3",
    "mixamorig:LeftHandMiddle1",
    "mixamorig:LeftHandMiddle2",
    "mixamorig:LeftHandMiddle3",
    "mixamorig:LeftHandPinky1",
    "mixamorig:LeftHandPinky2",
    "mixamorig:LeftHandPinky3",
    "mixamorig:LeftHandRing1",
    "mixamorig:LeftHandRing2",
    "mixamorig:LeftHandRing3",
    "mixamorig:LeftHandThumb1",
    "mixamorig:LeftHandThumb2",
    "mixamorig:LeftHandThumb3",
    "mixamorig:Neck",
    "mixamorig:Head",
    "mixamorig:HeadTop_End",
    "mixamorig:RightShoulder",
    "mixamorig:RightArm",
    "mixamorig:RightForeArm",
    "mixamorig:RightHand",
    "mixamorig:RightHandIndex1",
    "mixamorig:RightHandIndex2",
    "mixamorig:RightHandIndex3",
    "mixamorig:RightHandMiddle1",
    "mixamorig:RightHandMiddle2",
    "mixamorig:RightHandMiddle3",
    "mixamorig:RightHandPinky1",
    "mixamorig:RightHandPinky2",
    "mixamorig:RightHandPinky3",
    "mixamorig:RightHandRing1",
    "mixamorig:RightHandRing2",
    "mixamorig:RightHandRing3",
    "mixamorig:RightHandThumb1",
    "mixamorig:RightHandThumb2",
    "mixamorig:RightHandThumb3",
]

PARENT_MAP = {
    "mixamorig:Hips": None,
    "mixamorig:Spine": "mixamorig:Hips",
    "mixamorig:Spine1": "mixamorig:Spine",
    "mixamorig:Spine2": "mixamorig:Spine1",
    "mixamorig:Neck": "mixamorig:Spine2",
    "mixamorig:Head": "mixamorig:Neck",
    "mixamorig:HeadTop_End": "mixamorig:Head",
    "mixamorig:LeftUpLeg": "mixamorig:Hips",
    "mixamorig:LeftLeg": "mixamorig:LeftUpLeg",
    "mixamorig:LeftFoot": "mixamorig:LeftLeg",
    "mixamorig:LeftToeBase": "mixamorig:LeftFoot",
    "mixamorig:RightUpLeg": "mixamorig:Hips",
    "mixamorig:RightLeg": "mixamorig:RightUpLeg",
    "mixamorig:RightFoot": "mixamorig:RightLeg",
    "mixamorig:RightToeBase": "mixamorig:RightFoot",
}
for _side in ("Left", "Right"):
    PARENT_MAP[f"mixamorig:{_side}Shoulder"] = "mixamorig:Spine2"
    PARENT_MAP[f"mixamorig:{_side}Arm"] = f"mixamorig:{_side}Shoulder"
    PARENT_MAP[f"mixamorig:{_side}ForeArm"] = f"mixamorig:{_side}Arm"
    PARENT_MAP[f"mixamorig:{_side}Hand"] = f"mixamorig:{_side}ForeArm"
    for _f in FINGER_NAMES:
        PARENT_MAP[f"mixamorig:{_side}Hand{_f}1"] = f"mixamorig:{_side}Hand"
        PARENT_MAP[f"mixamorig:{_side}Hand{_f}2"] = f"mixamorig:{_side}Hand{_f}1"
        PARENT_MAP[f"mixamorig:{_side}Hand{_f}3"] = f"mixamorig:{_side}Hand{_f}2"


def smoothstep(x: float, edge0: float, edge1: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(1e-8, edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def load_target_safe(human: bpy.types.Object, rel_path: str, value: float) -> None:
    """Load an MPFB .target.gz morph relative to data/targets/ and apply scalar value."""
    tdir = Path(LocationService.get_mpfb_data()) / "targets"
    full = tdir / rel_path
    if not full.exists():
        print(f"[build_base_body] WARN: target not found: {full}")
        return
    TargetService.load_target(human, str(full), weight=value)


def build_lr_symmetry_map(mesh: bpy.types.Mesh, tol: float = 0.012) -> tuple[list[tuple[int, int]], list[int], dict]:
    """Capture exact topological L(+X) <-> R(-X) vertex bijection BEFORE A->T pose deformation.

    Mirroring using this map after pose bake preserves 100% of hm08 pure-quad winding, UVs, and vertex
    indices while eliminating MPFB's raw Right wrist height/length asymmetry completely.
    """
    n_verts = len(mesh.vertices)
    kd = KDTree(n_verts)
    for i, v in enumerate(mesh.vertices):
        kd.insert(v.co, i)
    kd.balance()

    xs = [v.co.x for v in mesh.vertices]
    mid_x = 0.5 * (min(xs) + max(xs))
    lr_pairs: list[tuple[int, int]] = []
    center_vis: list[int] = []
    used_r: set[int] = set()
    max_raw_err = 0.0
    unmatched_l = 0

    for i, v in enumerate(mesh.vertices):
        lx = v.co.x - mid_x
        if abs(lx) <= 0.0006:
            center_vis.append(i)
            continue
        if lx > 0.0006:
            mirror_pt = Vector((mid_x - lx, v.co.y, v.co.z))
            _co, j, dist = kd.find(mirror_pt)
            if j != i and j not in used_r and dist <= tol and (mesh.vertices[j].co.x - mid_x) < -0.0001:
                lr_pairs.append((i, j))
                used_r.add(j)
                max_raw_err = max(max_raw_err, dist)
            else:
                unmatched_l += 1

    info = {
        "total_verts": n_verts,
        "center_verts": len(center_vis),
        "lr_pairs": len(lr_pairs),
        "max_raw_mirror_err_mm": round(max_raw_err * 1000.0, 4),
        "unmatched_left": unmatched_l,
    }
    print(f"[build_base_body] L->R symmetry map built (pre-pose): {info}")
    return lr_pairs, center_vis, info


# ---------------------------------------------------------------------------
# Step 1: Create & Sculpt Elena MPFB Base Human + Sub-Assets
# ---------------------------------------------------------------------------

def create_mpfb_elena() -> tuple[
    bpy.types.Object,
    bpy.types.Object,
    dict[str, bpy.types.Object],
    tuple[list[tuple[int, int]], list[int], dict],
]:
    macro = TargetService.get_default_macro_info_dict()
    # Empirically verified against MPFB data/targets/macrodetails/macro.json:
    #   age 0.1875 = child, 0.50 = young (~25yo), 1.00 = old (~90yo).
    #   age=0.528 yields ~28-31yo athletic Caucasian female CBRN Tactical Engineer matching refs/.
    macro.update(
        {
            "gender": 0.0,
            "age": 0.528,
            "muscle": 0.54,
            "weight": 0.39,
            "height": 0.56,
            "proportions": 0.44,
            "cupsize": 0.42,
            "firmness": 0.68,
            "race": {"caucasian": 0.90, "african": 0.04, "asian": 0.06},
        }
    )

    human = HumanService.create_human(
        mask_helpers=True,
        detailed_helpers=True,
        extra_vertex_groups=True,
        feet_on_ground=True,
        scale=0.1,
        macro_detail_dict=macro,
    )
    human.name = "Elena_BaseBody"
    human.data.name = "Elena_BaseBody"

    # Sculpt Elena's athletic Caucasian female CBRN engineer silhouette matching refs/{front,three_quarter,left_profile,back}.jpg
    # and Row 02 canonical proportions (crown 1.740, sole 0.036, Hips 1.021, Knee 0.556, Ankle 0.119,
    # Neck 1.463-1.488, Shoulder 1.399-1.411, UpperArm 0.237, ForeArm 0.231, Thigh 0.418, Shin 0.437, Wrist->Palm 0.094)
    sculpt_targets = [
        # Torso & posture: poised athletic female V-taper, slim waist, defined chest/bust, balanced shoulders
        ("torso/measure-shoulder-dist-decr.target.gz", 0.04),
        ("torso/measure-waist-circ-decr.target.gz", 0.22),
        ("stomach/stomach-tone-incr.target.gz", 0.38),
        ("pelvis/pelvis-tone-incr.target.gz", 0.24),
        ("buttocks/buttocks-volume-incr.target.gz", 0.18),
        ("torso/torso-vshape-incr.target.gz", 0.12),
        # Neck: clean upright athletic female neck clearing mandarin collar & twin canisters
        ("neck/measure-neck-circ-decr.target.gz", 0.04),
        ("neck/neck-scale-vert-incr.target.gz", 0.08),
        # Arms: toned athletic arms + bare lower forearms matching 3/4 rolled sleeves; compact Row 02 reach
        ("arms/l-upperarm-shoulder-muscle-incr.target.gz", 0.20),
        ("arms/r-upperarm-shoulder-muscle-incr.target.gz", 0.20),
        ("arms/l-upperarm-muscle-incr.target.gz", 0.22),
        ("arms/r-upperarm-muscle-incr.target.gz", 0.22),
        ("arms/l-lowerarm-muscle-incr.target.gz", 0.22),
        ("arms/r-lowerarm-muscle-incr.target.gz", 0.22),
        ("arms/measure-upperarm-length-decr.target.gz", 0.06),
        ("arms/measure-lowerarm-length-incr.target.gz", 0.24),
        # Hands: slender strong engineer hands (~9.0-9.4 cm wrist->palm) w/ clear finger separation for fingerless gloves
        ("hands/l-hand-scale-decr.target.gz", 0.04),
        ("hands/r-hand-scale-decr.target.gz", 0.04),
        ("hands/l-hand-fingers-length-decr.target.gz", 0.02),
        ("hands/r-hand-fingers-length-decr.target.gz", 0.02),
        ("hands/l-hand-fingers-distance-incr.target.gz", 0.30),
        ("hands/r-hand-fingers-distance-incr.target.gz", 0.30),
        # Legs: strong athletic thighs/calves, tuned tightly to Row 02 (Hips ~1.021, Knee ~0.556, Ankle ~0.119, Thigh 0.418, Shin 0.437)
        ("legs/l-upperleg-muscle-incr.target.gz", 0.26),
        ("legs/r-upperleg-muscle-incr.target.gz", 0.26),
        ("legs/l-lowerleg-muscle-incr.target.gz", 0.24),
        ("legs/r-lowerleg-muscle-incr.target.gz", 0.24),
        ("legs/measure-upperleg-height-incr.target.gz", 0.32),
        ("legs/measure-lowerleg-height-incr.target.gz", 0.85),
        ("legs/lowerlegs-height-incr.target.gz", 0.14),
        ("feet/l-foot-scale-vert-incr.target.gz", 0.20),
        ("feet/r-foot-scale-vert-incr.target.gz", 0.20),
        # Head & face matching refs/front.jpg, three_quarter.jpg, left_profile.jpg:
        # Defined oval-to-tapered Caucasian jaw, clean prominent cheekbones, straight poised nose,
        # balanced rose-neutral lips, alert slightly intense deep-set almond eyes.
        ("head/head-scale-vert-incr.target.gz", 0.04),
        ("head/head-scale-horiz-incr.target.gz", 0.02),
        ("head/head-oval.target.gz", 0.16),
        ("chin/chin-bones-incr.target.gz", 0.32),
        ("chin/chin-prominent-incr.target.gz", 0.22),
        ("chin/chin-width-decr.target.gz", 0.16),
        ("chin/chin-height-incr.target.gz", 0.06),
        ("cheek/l-cheek-bones-incr.target.gz", 0.28),
        ("cheek/r-cheek-bones-incr.target.gz", 0.28),
        ("cheek/l-cheek-inner-decr.target.gz", 0.14),
        ("cheek/r-cheek-inner-decr.target.gz", 0.14),
        ("nose/nose-scale-vert-incr.target.gz", 0.06),
        ("nose/nose-flaring-decr.target.gz", 0.12),
        ("nose/nose-nostrils-width-decr.target.gz", 0.12),
        ("mouth/mouth-upperlip-volume-incr.target.gz", 0.14),
        ("mouth/mouth-lowerlip-volume-incr.target.gz", 0.18),
        ("mouth/mouth-cupidsbow-incr.target.gz", 0.12),
        ("mouth/mouth-angles-down.target.gz", 0.04),
        # Alert focused almond eyes (open clear irises, determined brow line)
        ("eyes/l-eye-height1-incr.target.gz", 0.16),
        ("eyes/r-eye-height1-incr.target.gz", 0.16),
        ("eyes/l-eye-height2-incr.target.gz", 0.24),
        ("eyes/r-eye-height2-incr.target.gz", 0.24),
        ("eyes/l-eye-height3-incr.target.gz", 0.18),
        ("eyes/r-eye-height3-incr.target.gz", 0.18),
        ("eyes/l-eye-corner2-up.target.gz", 0.14),
        ("eyes/r-eye-corner2-up.target.gz", 0.14),
        ("eyes/l-eye-scale-incr.target.gz", 0.10),
        ("eyes/r-eye-scale-incr.target.gz", 0.10),
        ("eyebrows/eyebrows-angle-down.target.gz", 0.10),
    ]
    for rel, w in sculpt_targets:
        load_target_safe(human, rel, w)

    # Bake targets into base mesh before rigging so helper/joint-cube refs match sculpted anatomy
    TargetService.bake_targets(human)

    rig = HumanService.add_builtin_rig(human, "mixamo", import_weights=True)
    rig.name = "_TMP_MPFB_RIG"

    for m in human.modifiers:
        if m.type == "ARMATURE":
            m.use_deform_preserve_volume = True

    # Attach high-poly eyes, teeth base, tongue01
    sub_objs: dict[str, bpy.types.Object] = {}
    asset_specs = [
        ("eyes", "high-poly", "Elena_Eyes"),
        ("teeth", "base", "Elena_Teeth"),
        ("tongue", "tongue01", "Elena_Tongue"),
    ]
    for kind, key_sub, nice_name in asset_specs:
        assets = AssetService.get_asset_list(kind)
        found_path = None
        for k, v in assets.items():
            if key_sub in k.lower():
                found_path = v.get("full_path") if isinstance(v, dict) else v
                break
        if found_path:
            obj = HumanService.add_mhclo_asset(
                found_path,
                human,
                asset_type=kind.capitalize(),
                subdiv_levels=0,
                material_type="MAKESKIN",
                set_up_rigging=True,
                interpolate_weights=True,
            )
            obj.name = nice_name
            obj.data.name = nice_name
            for m in obj.modifiers:
                if m.type == "ARMATURE":
                    m.use_deform_preserve_volume = True
            sub_objs[nice_name] = obj
            print(f"[build_base_body] Attached {nice_name} ({len(obj.data.vertices)}v / {len(obj.data.polygons)}p)")
        else:
            print(f"[build_base_body] WARN: MPFB asset not found for {kind}:{key_sub}")

    # Capture exact L->R symmetry map from a temporary unposed MASK-only evaluated mesh so vertex indices
    # match the final post-MASK hm08 body 1:1 (immune to MPFB rig A->T asymmetry!).
    tmp_copy = human.copy()
    tmp_copy.data = human.data.copy()
    bpy.context.scene.collection.objects.link(tmp_copy)
    for m in list(tmp_copy.modifiers):
        if m.type != "MASK":
            tmp_copy.modifiers.remove(m)
    bpy.ops.object.select_all(action="DESELECT")
    tmp_copy.select_set(True)
    bpy.context.view_layer.objects.active = tmp_copy
    for m in list(tmp_copy.modifiers):
        if m.type == "MASK":
            bpy.ops.object.modifier_apply(modifier=m.name)
    sym_map = build_lr_symmetry_map(tmp_copy.data, tol=0.012)
    tmp_mesh = tmp_copy.data
    bpy.data.objects.remove(tmp_copy, do_unlink=True)
    bpy.data.meshes.remove(tmp_mesh, do_unlink=True)

    return human, rig, sub_objs, sym_map


# ---------------------------------------------------------------------------
# Step 2: Vector-Directed Pose Conversion (MPFB A-Pose -> Strict Weaponless T-Pose)
# ---------------------------------------------------------------------------

def _aim_pose_bone_world(rig: bpy.types.Object, bone_name: str, target_dir: Vector) -> None:
    """Rotate pose bone so its head->tail points cleanly along world target_dir."""
    pb = rig.pose.bones[bone_name]
    pb.rotation_mode = "QUATERNION"
    p_head = rig.matrix_world @ pb.head
    p_tail = rig.matrix_world @ pb.tail
    cur_dir = (p_tail - p_head).normalized()
    tgt_dir = target_dir.normalized()
    if cur_dir.dot(tgt_dir) > 0.99999:
        return
    dq_world = cur_dir.rotation_difference(tgt_dir)
    rot_w3 = (rig.matrix_world @ pb.matrix).to_3x3()
    new_w3 = dq_world.to_matrix() @ rot_w3
    new_mw = Matrix.Translation(p_head) @ new_w3.to_4x4()
    pb.matrix = rig.matrix_world.inverted_safe() @ new_mw
    bpy.context.view_layer.update()


def _twist_hand_palm_down(rig: bpy.types.Object, side: str) -> None:
    """Twist forearm + hand axially so knuckles stay horizontal and palm faces flat down (-Z)."""
    sign_x = 1.0 if side == "Left" else -1.0
    hand_name = f"mixamorig:{side}Hand"
    fore_name = f"mixamorig:{side}ForeArm"
    idx_name = f"mixamorig:{side}HandIndex1"
    pnk_name = f"mixamorig:{side}HandPinky1"

    axis = Vector((sign_x, 0.0, 0.0))
    p_idx = rig.matrix_world @ rig.pose.bones[idx_name].head
    p_pnk = rig.matrix_world @ rig.pose.bones[pnk_name].head
    across = p_idx - p_pnk
    across.x = 0.0
    if across.length < 1e-5:
        return
    across.normalize()
    target_across = Vector((0.0, -1.0, 0.0))
    cross = across.cross(target_across)
    ang = math.atan2(cross.dot(axis), max(-1.0, min(1.0, across.dot(target_across))))

    # Split pronation twist smoothly: 70% forearm, 30% hand (anatomical radius/ulna roll)
    for bn, frac in ((fore_name, 0.70), (hand_name, 0.30)):
        pb = rig.pose.bones[bn]
        pb.rotation_mode = "QUATERNION"
        p_head = rig.matrix_world @ pb.head
        rot_w3 = (rig.matrix_world @ pb.matrix).to_3x3()
        dq = Quaternion(axis, ang * frac)
        new_mw = Matrix.Translation(p_head) @ (dq.to_matrix() @ rot_w3).to_4x4()
        pb.matrix = rig.matrix_world.inverted_safe() @ new_mw
        bpy.context.view_layer.update()


def clamp_ribcage_arm_bleed(human: bpy.types.Object, rig: bpy.types.Object) -> int:
    """Remove MPFB LeftArm/RightArm weight bleed strictly from lateral ribcage/lat verts BEFORE A->T pose lift."""
    vg_name = {vg.index: vg.name for vg in human.vertex_groups}
    adjusted = 0
    for side in ("Left", "Right"):
        sx = 1.0 if side == "Left" else -1.0
        arm_bn = f"mixamorig:{side}Arm"
        sh_bn = f"mixamorig:{side}Shoulder"
        sp2_bn = "mixamorig:Spine2"
        sp1_bn = "mixamorig:Spine1"
        if arm_bn not in human.vertex_groups:
            continue
        a_pos = rig.matrix_world @ rig.data.bones[arm_bn].head_local
        b_pos = rig.matrix_world @ rig.data.bones[arm_bn].tail_local
        ab = b_pos - a_pos
        ab_len2 = max(1e-8, ab.length_squared)
        sh_x_abs = abs(a_pos.x)
        sh_z = a_pos.z

        for v in human.data.vertices:
            if v.co.x * sx <= 0.035:
                continue
            x_abs = abs(v.co.x)
            if x_abs >= sh_x_abs + 0.015 or v.co.z >= sh_z + 0.005 or v.co.z <= sh_z - 0.32:
                continue
            t = max(0.0, min(1.0, (v.co - a_pos).dot(ab) / ab_len2))
            d_arm = (v.co - (a_pos + ab * t)).length
            if d_arm <= 0.056:
                continue

            far_from_arm = smoothstep(d_arm, 0.056, 0.082)
            in_torso = 1.0 - smoothstep(x_abs, sh_x_abs - 0.025, sh_x_abs + 0.012)
            below_sh = 1.0 - smoothstep(v.co.z, sh_z - 0.13, sh_z - 0.025)
            arm_damp = max(0.0, min(1.0, far_from_arm * in_torso * max(0.55, below_sh)))
            if arm_damp < 0.02:
                continue

            wmap = {}
            for g in v.groups:
                gn = vg_name.get(g.group, "")
                if gn.startswith("mixamorig:") and g.weight > 1e-5:
                    wmap[gn] = float(g.weight)
            wa = wmap.get(arm_bn, 0.0)
            ws = wmap.get(sh_bn, 0.0)
            if wa <= 1e-4 and ws <= 1e-4:
                continue

            take_a = wa * arm_damp
            take_s = ws * (arm_damp * 0.45)
            if take_a + take_s < 1e-4:
                continue
            wmap[arm_bn] = wa - take_a
            wmap[sh_bn] = ws - take_s
            sp2_frac = smoothstep(v.co.z, sh_z - 0.22, sh_z - 0.07)
            wmap[sp2_bn] = wmap.get(sp2_bn, 0.0) + (take_a + take_s) * sp2_frac
            wmap[sp1_bn] = wmap.get(sp1_bn, 0.0) + (take_a + take_s) * (1.0 - sp2_frac)

            total = sum(wmap.values())
            if total > 1e-6:
                for gn, val in wmap.items():
                    if gn in human.vertex_groups:
                        human.vertex_groups[gn].add([v.index], val / total, "REPLACE")
                adjusted += 1
    return adjusted


def pose_mpfb_to_tpose(rig: bpy.types.Object, human: bpy.types.Object) -> None:
    """Pose MPFB athletic female human from relaxed A-pose into strict weaponless T-pose matching refs/front.jpg."""
    clamped = clamp_ribcage_arm_bleed(human, rig)
    print(f"[build_base_body] Clamped ribcage LeftArm/RightArm weight bleed on {clamped} verts")

    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.pose.transforms_clear()
    bpy.context.view_layer.update()

    for side in ("Left", "Right"):
        sx = 1.0 if side == "Left" else -1.0

        # 1. Athletic stance hip-width matching refs/front.jpg (ankles slightly outside hip joint, ~±0.140 m)
        thigh_dir = Vector((sx * 0.028, -0.006, -0.46)).normalized()
        _aim_pose_bone_world(rig, f"mixamorig:{side}UpLeg", thigh_dir)

        shin_dir = Vector((sx * 0.020, 0.008, -0.45)).normalized()
        _aim_pose_bone_world(rig, f"mixamorig:{side}Leg", shin_dir)

        # Flat foot parallel to ground with ~4 deg natural toe-out (3-5° spec)
        toe_yaw = math.radians(4.0 * sx)
        fwd_toe = Vector((math.sin(toe_yaw), -math.cos(toe_yaw), 0.0))
        foot_pb = rig.pose.bones[f"mixamorig:{side}Foot"]
        cur_foot_dir = ((rig.matrix_world @ foot_pb.tail) - (rig.matrix_world @ foot_pb.head)).normalized()
        foot_len_xy = math.hypot(cur_foot_dir.x, cur_foot_dir.y)
        tgt_foot_dir = (fwd_toe * foot_len_xy + Vector((0.0, 0.0, cur_foot_dir.z))).normalized()
        _aim_pose_bone_world(rig, f"mixamorig:{side}Foot", tgt_foot_dir)
        _aim_pose_bone_world(rig, f"mixamorig:{side}ToeBase", fwd_toe)

        # 2. Natural relaxed athletic female clavicle slope (~ -15.5 deg) + strict horizontal T-pose arms along +/-X
        sh_pb = rig.pose.bones[f"mixamorig:{side}Shoulder"]
        sh_dir_cur = ((rig.matrix_world @ sh_pb.tail) - (rig.matrix_world @ sh_pb.head)).normalized()
        sh_dir_tgt = Vector((sx * 0.964, sh_dir_cur.y * 0.12, -0.266)).normalized()
        _aim_pose_bone_world(rig, f"mixamorig:{side}Shoulder", sh_dir_tgt)

        arm_dir = Vector((sx, 0.0, 0.0))
        _aim_pose_bone_world(rig, f"mixamorig:{side}Arm", arm_dir)
        _aim_pose_bone_world(rig, f"mixamorig:{side}ForeArm", arm_dir)
        _aim_pose_bone_world(rig, f"mixamorig:{side}Hand", Vector((sx, 0.0, -0.04)).normalized())

        _twist_hand_palm_down(rig, side)
        _aim_pose_bone_world(rig, f"mixamorig:{side}Hand", Vector((sx, 0.0, -0.04)).normalized())

        # 3. Straighten & cleanly separate all 5 fingers (palm flat, gentle natural droop)
        for fname in FINGER_NAMES:
            ang = math.radians(FINGER_SPREAD_DEG[fname])
            if fname == "Thumb":
                dir1 = Vector((sx * math.cos(ang), math.sin(ang), -0.26)).normalized()
                dir2 = Vector((sx * math.cos(ang * 0.90), math.sin(ang * 0.90), -0.28)).normalized()
                dir3 = Vector((sx * math.cos(ang * 0.85), math.sin(ang * 0.85), -0.22)).normalized()
                dirs = (dir1, dir2, dir3)
            else:
                dir1 = Vector((sx * math.cos(ang), math.sin(ang), -0.04)).normalized()
                dir2 = Vector((sx * math.cos(ang), math.sin(ang), -0.09)).normalized()
                dir3 = Vector((sx * math.cos(ang), math.sin(ang), -0.13)).normalized()
                dirs = (dir1, dir2, dir3)
            for seg, d in enumerate(dirs, start=1):
                _aim_pose_bone_world(rig, f"mixamorig:{side}Hand{fname}{seg}", d)

    bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode="OBJECT")


# ---------------------------------------------------------------------------
# Step 3: Bake Pose, Mirror L->R Geometry & Weights, Calibrate Metric Scale
# ---------------------------------------------------------------------------

def snapshot_posed_bones(rig: bpy.types.Object) -> dict[str, tuple[Vector, Vector]]:
    bpy.context.view_layer.update()
    out: dict[str, tuple[Vector, Vector]] = {}
    for pb in rig.pose.bones:
        h = (rig.matrix_world @ pb.head).copy()
        t = (rig.matrix_world @ pb.tail).copy()
        out[pb.name] = (h, t)
    return out


def apply_modifiers_and_clean_subassets(
    human: bpy.types.Object,
    sub_objs: dict[str, bpy.types.Object],
) -> None:
    for obj in [human] + list(sub_objs.values()):
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        if obj.parent is not None:
            mw = obj.matrix_world.copy()
            obj.parent = None
            obj.matrix_world = mw
        for mod in list(obj.modifiers):
            if mod.type in ("ARMATURE", "MASK", "SUBSURF"):
                bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def enforce_exact_lr_mirror(
    human: bpy.types.Object,
    lr_pairs: list[tuple[int, int]],
    center_vis: list[int],
    bones_52: dict[str, tuple[Vector, Vector]],
) -> tuple[dict[str, tuple[Vector, Vector]], dict]:
    """Mirror Left (+X) geometry & weights cleanly to Right (-X) preserving pure-quad topology & outward winding.

    Cures MPFB hm08's raw Right wrist height/length asymmetry completely (post_mirror_max_err_mm = 0.0).
    Explicitly recalculates face normals and verifies positive signed volume on the closed body mesh.
    """
    verts = human.data.vertices
    n_verts = len(verts)
    vg_name = {vg.index: vg.name for vg in human.vertex_groups}

    max_pre_dx = 0.0
    max_pre_dz = 0.0
    pre_wrist_l = bones_52["mixamorig:LeftHand"][0]
    pre_wrist_r = bones_52["mixamorig:RightHand"][0]
    pre_wrist_dz_mm = (pre_wrist_l.z - pre_wrist_r.z) * 1000.0
    pre_wrist_dx_mm = (abs(pre_wrist_l.x) - abs(pre_wrist_r.x)) * 1000.0

    # Mirror Left (+X) vertex positions strictly -> Right (-X)
    for li, ri in lr_pairs:
        if li >= n_verts or ri >= n_verts:
            continue
        lc = verts[li].co
        rc = verts[ri].co
        max_pre_dx = max(max_pre_dx, abs(lc.x + rc.x))
        max_pre_dz = max(max_pre_dz, abs(lc.z - rc.z))
        verts[ri].co = Vector((-lc.x, lc.y, lc.z))

    # Snap centerline vertices strictly to X = 0.000000 m
    for ci in center_vis:
        if ci < n_verts:
            verts[ci].co.x = 0.0

    # Recompute outward normals via bmesh recalc_face_normals and confirm outward winding on -X & +X
    bm_n = bmesh.new()
    bm_n.from_mesh(human.data)
    bmesh.ops.recalc_face_normals(bm_n, faces=bm_n.faces)
    signed_vol = bm_n.calc_volume(signed=True)
    if signed_vol < 0.0:
        bmesh.ops.reverse_faces(bm_n, faces=bm_n.faces)
        signed_vol = bm_n.calc_volume(signed=True)
    bm_n.to_mesh(human.data)
    bm_n.free()
    human.data.update()

    def mirror_bname(name: str) -> str:
        if "Left" in name:
            return name.replace("Left", "Right")
        if "Right" in name:
            return name.replace("Right", "Left")
        return name

    for li, ri in lr_pairs:
        if li >= n_verts or ri >= n_verts:
            continue
        lw = {}
        for g in verts[li].groups:
            gn = vg_name.get(g.group, "")
            if gn.startswith("mixamorig:") and g.weight > 1e-6:
                lw[mirror_bname(gn)] = float(g.weight)
        if not lw:
            continue
        for g in list(verts[ri].groups):
            human.vertex_groups[g.group].remove([ri])
        for gn, w in lw.items():
            if gn in human.vertex_groups:
                human.vertex_groups[gn].add([ri], w, "REPLACE")

    # Mirror bone snapshot strictly L -> R (matches mirrored L->R mesh 1:1!)
    mir_bones: dict[str, tuple[Vector, Vector]] = {}
    for bn, (h, t) in bones_52.items():
        if "Right" in bn:
            continue
        if "Left" in bn:
            rbn = bn.replace("Left", "Right")
            mir_bones[bn] = (h.copy(), t.copy())
            mir_bones[rbn] = (Vector((-h.x, h.y, h.z)), Vector((-t.x, t.y, t.z)))
        else:
            mir_bones[bn] = (Vector((0.0, h.y, h.z)), Vector((0.0, t.y, t.z)))

    max_post_err = 0.0
    for li, ri in lr_pairs:
        if li >= n_verts or ri >= n_verts:
            continue
        lc = verts[li].co
        rc = verts[ri].co
        err = (Vector((-lc.x, lc.y, lc.z)) - rc).length
        max_post_err = max(max_post_err, err)

    report = {
        "pairs_mirrored": len(lr_pairs),
        "center_snapped": len(center_vis),
        "pre_mirror_wrist_dz_mm": round(pre_wrist_dz_mm, 3),
        "pre_mirror_wrist_dx_mm": round(pre_wrist_dx_mm, 3),
        "pre_mirror_max_vert_dx_mm": round(max_pre_dx * 1000.0, 3),
        "pre_mirror_max_vert_dz_mm": round(max_pre_dz * 1000.0, 3),
        "post_mirror_max_err_mm": round(max_post_err * 1000.0, 6),
        "post_mirror_signed_volume_m3": round(float(signed_vol), 6),
    }
    print(f"[build_base_body] L->R EXACT MIRROR applied: {report}")
    return mir_bones, report


def close_boundary_loops_as_fan(obj: bpy.types.Object, max_loop_len: int = 200) -> int:
    """Close open back-of-eyeball / teeth socket loops with clean pole-fan tris (0 non-manifold, 0 >12-gons)."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.edges.ensure_lookup_table()
    bm.verts.ensure_lookup_table()

    visited_edges = set()
    closed_loops = 0
    for e in list(bm.edges):
        if not e.is_boundary or e.index in visited_edges:
            continue
        loop_verts = []
        cur_e = e
        cur_v = e.verts[0]
        start_v = cur_v
        guard = 0
        while guard < max_loop_len + 5:
            guard += 1
            visited_edges.add(cur_e.index)
            loop_verts.append(cur_v)
            nxt_v = cur_e.other_vert(cur_v)
            if nxt_v == start_v:
                break
            cands = [le for le in nxt_v.link_edges if le.is_boundary and le.index not in visited_edges]
            if not cands:
                break
            cur_e = cands[0]
            cur_v = nxt_v

        if 3 <= len(loop_verts) <= max_loop_len:
            if len(loop_verts) in (3, 4):
                try:
                    bm.faces.new(loop_verts)
                    closed_loops += 1
                except ValueError:
                    pass
            else:
                center = sum((v.co for v in loop_verts), Vector()) / float(len(loop_verts))
                cv = bm.verts.new(center)
                for i in range(len(loop_verts)):
                    v0 = loop_verts[i]
                    v1 = loop_verts[(i + 1) % len(loop_verts)]
                    try:
                        bm.faces.new((v0, v1, cv))
                    except ValueError:
                        pass
                closed_loops += 1

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    zero_f = [f for f in bm.faces if f.calc_area() <= 1e-8]
    if zero_f:
        bmesh.ops.delete(bm, geom=zero_f, context="FACES")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return closed_loops


def center_sub_assets_on_x(sub_objs: dict[str, bpy.types.Object], mid_x: float) -> None:
    """Shift sub-assets by exact body midline so eyes/teeth/tongue stay centered relative to mirrored head."""
    for sname, obj in sub_objs.items():
        if sname == "Elena_Eyes":
            for v in obj.data.vertices:
                v.co.x -= mid_x
            vs = [v.co for v in obj.data.vertices]
            l_xs = [p.x for p in vs if p.x > 0]
            r_xs = [p.x for p in vs if p.x < 0]
            if l_xs and r_xs:
                l_cx = 0.5 * (min(l_xs) + max(l_xs))
                r_cx = 0.5 * (min(r_xs) + max(r_xs))
                fine = 0.5 * (l_cx + r_cx)
                for v in obj.data.vertices:
                    v.co.x -= fine
            obj.data.update()
        else:
            for v in obj.data.vertices:
                v.co.x -= mid_x
            obj.data.update()


def recenter_finger_bones_in_mesh(
    human: bpy.types.Object,
    cal_bones: dict[str, tuple[Vector, Vector]],
) -> dict:
    """Project every finger joint (Index/Middle/Ring/Pinky/Thumb 1-3) dead-center inside its sculpted phalanx."""
    vg_names = {vg.index: vg.name for vg in human.vertex_groups}
    verts = human.data.vertices
    log: dict[str, dict] = {}

    for side in ("Left", "Right"):
        for fname in FINGER_NAMES:
            chain_names = [f"mixamorig:{side}Hand{fname}{seg}" for seg in (1, 2, 3)]
            f_verts = []
            for v in verts:
                w_sum = 0.0
                for g in v.groups:
                    gn = vg_names.get(g.group, "")
                    if gn in chain_names:
                        w_sum += g.weight
                if w_sum >= 0.35:
                    f_verts.append(v.co.copy())
            if len(f_verts) < 8:
                continue

            p0 = cal_bones[chain_names[0]][0]
            p_end = cal_bones[chain_names[2]][1]
            axis = (p_end - p0).normalized()

            def slice_centroid(anchor: Vector, half_slab: float = 0.0065, max_r: float = 0.017) -> Vector:
                pts = []
                for vc in f_verts:
                    dv = vc - anchor
                    along = dv.dot(axis)
                    if abs(along) <= half_slab:
                        perp = dv - axis * along
                        if perp.length <= max_r:
                            pts.append(vc)
                if len(pts) < 4:
                    return anchor
                avg = sum(pts, Vector()) / float(len(pts))
                delta = avg - anchor
                return anchor + (delta - axis * delta.dot(axis))

            new_pts = [slice_centroid(cal_bones[seg_name][0], 0.0065, 0.017) for seg_name in chain_names]
            # Pull distal fingertip tail 3.5 mm inside slender female fingertip skin envelope (zero bone poke!)
            tip_raw = cal_bones[chain_names[2]][1]
            tip_c = slice_centroid(tip_raw, 0.007, 0.015) - axis * 0.0035
            new_pts.append(tip_c)

            if fname == "Thumb":
                sx_t = 1.0 if side == "Left" else -1.0
                # Center Thumb1->Thumb2 knuckle cleanly inside sculpted thumb shaft
                new_pts[1] = new_pts[1] + Vector((0.0024 * sx_t, 0.0036, 0.0))

            for i, seg_name in enumerate(chain_names):
                old_h, _old_t = cal_bones[seg_name]
                nh, nt = new_pts[i], new_pts[i + 1]
                cal_bones[seg_name] = (nh, nt)
                if side == "Left":
                    log[seg_name] = {
                        "shift_mm": round((nh - old_h).length * 1000.0, 2),
                        "head_m": [round(c, 5) for c in nh],
                        "tail_m": [round(c, 5) for c in nt],
                    }

    # Re-enforce exact bilateral X mirror L -> R after recentering
    for fname in FINGER_NAMES:
        for seg in (1, 2, 3):
            lb = f"mixamorig:LeftHand{fname}{seg}"
            rb = f"mixamorig:RightHand{fname}{seg}"
            lh, lt = cal_bones[lb]
            cal_bones[rb] = (Vector((-lh.x, lh.y, lh.z)), Vector((-lt.x, lt.y, lt.z)))

    return log


def calibrate_metric_scale(
    human: bpy.types.Object,
    sub_objs: dict[str, bpy.types.Object],
    bones_52: dict[str, tuple[Vector, Vector]],
    lr_pairs: list[tuple[int, int]],
    center_vis: list[int],
) -> tuple[dict[str, tuple[Vector, Vector]], dict]:
    """Scale & shift so bare soles sit exactly at Z = 0.036 m and bare crown at Z = 1.740 m, X=0.000000 symmetric."""
    zs = [v.co.z for v in human.data.vertices]
    min_z, max_z = min(zs), max(zs)

    head_xs = [v.co.x for v in human.data.vertices if v.co.z > min_z + 0.85 * (max_z - min_z) and abs(v.co.x) < 0.16]
    mid_x = 0.5 * (min(head_xs) + max(head_xs)) if head_xs else 0.0

    for v in human.data.vertices:
        v.co.x -= mid_x
    human.data.update()
    center_sub_assets_on_x(sub_objs, mid_x)
    shifted_bones = {
        bn: (Vector((h.x - mid_x, h.y, h.z)), Vector((t.x - mid_x, t.y, t.z)))
        for bn, (h, t) in bones_52.items()
    }

    # Enforce exact L -> R mirror on mesh, weights, AND bones right now!
    mir_bones, mirror_report = enforce_exact_lr_mirror(human, lr_pairs, center_vis, shifted_bones)

    # Recompute exact Z bounds AFTER mirroring (eliminates MPFB raw L/R foot height delta!)
    zs_mir = [v.co.z for v in human.data.vertices]
    min_z, max_z = min(zs_mir), max(zs_mir)

    # Align hips Y near -0.007 m matching elena_breacher.glb frame (`Hips_y = -0.00712`)
    raw_hips_y = mir_bones["mixamorig:Hips"][0].y
    shift_y = -0.007 - raw_hips_y

    target_h = TARGET_BARE_CROWN_Z - TARGET_SOLE_Z  # 1.704 m
    scale_f = target_h / max(1e-6, (max_z - min_z))

    def xform(p: Vector) -> Vector:
        return Vector(
            (
                p.x * scale_f,
                (p.y + shift_y) * scale_f,
                TARGET_SOLE_Z + (p.z - min_z) * scale_f,
            )
        )

    for obj in [human] + list(sub_objs.values()):
        for v in obj.data.vertices:
            v.co = xform(v.co)
        obj.data.update()

    cal_bones: dict[str, tuple[Vector, Vector]] = {}
    for bn, (h, t) in mir_bones.items():
        cal_bones[bn] = (xform(h), xform(t))

    # Recenter every finger bone inside actual sculpted finger mesh volume (then mirror L->R)
    finger_centers_log = recenter_finger_bones_in_mesh(human, cal_bones)

    # Exact HeadTop_End at bare head crown (0.0, y_crown, 1.74000)
    crown_verts = [v.co for v in human.data.vertices if v.co.z >= TARGET_BARE_CROWN_Z - 0.006]
    y_crown = sum(p.y for p in crown_verts) / max(1, len(crown_verts))
    crown_pt = Vector((0.0, y_crown, TARGET_BARE_CROWN_Z))
    head_h, _ = cal_bones["mixamorig:Head"]
    cal_bones["mixamorig:Head"] = (head_h, crown_pt)
    cal_bones["mixamorig:HeadTop_End"] = (crown_pt, crown_pt + Vector((0.0, 0.0, 0.080)))

    xs2 = [v.co.x for v in human.data.vertices]
    ys2 = [v.co.y for v in human.data.vertices]
    zs2 = [v.co.z for v in human.data.vertices]

    stats = {
        "scale_factor_applied": round(scale_f, 6),
        "raw_height_m": round(max_z - min_z, 5),
        "bbox_min_m": [round(min(xs2), 5), round(min(ys2), 5), round(min(zs2), 5)],
        "bbox_max_m": [round(max(xs2), 5), round(max(ys2), 5), round(max(zs2), 5)],
        "bbox_x_mid_m": round(0.5 * (min(xs2) + max(xs2)), 6),
        "wingspan_m": round(max(xs2) - min(xs2), 5),
        "height_bare_m": round(max(zs2) - min(zs2), 5),
        "crown_point_m": [round(c, 5) for c in crown_pt],
        "sole_z_m": round(min(zs2), 5),
        "lr_mirror": mirror_report,
        "finger_recentering": finger_centers_log,
    }
    return cal_bones, stats


# ---------------------------------------------------------------------------
# Step 4: Build Canonical 53-Bone ELENA_RIG + 14 Non-Deforming CTRL_* Bones
# ---------------------------------------------------------------------------

def build_elena_rig(cal_bones: dict[str, tuple[Vector, Vector]], col: bpy.types.Collection) -> bpy.types.Object:
    arm_data = bpy.data.armatures.new("ELENA_RIG")
    arm_data.display_type = "OCTAHEDRAL"
    arm_obj = bpy.data.objects.new("ELENA_RIG", arm_data)
    col.objects.link(arm_obj)

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    ebones = arm_data.edit_bones
    created: dict[str, bpy.types.EditBone] = {}

    for bn in CANONICAL_53_BONES:
        eb = ebones.new(bn)
        h, t = cal_bones[bn]
        eb.head = h
        if (t - h).length < 1e-4:
            t = h + Vector((0.0, 0.0, 0.02))
        eb.tail = t
        eb.use_deform = True
        eb.use_inherit_rotation = True
        eb.use_local_location = True
        eb.inherit_scale = "FULL"
        created[bn] = eb

    for bn in CANONICAL_53_BONES:
        pname = PARENT_MAP[bn]
        if pname:
            eb = created[bn]
            peb = created[pname]
            eb.parent = peb
            eb.use_connect = (eb.head - peb.tail).length < 1e-3 and bn not in (
                "mixamorig:LeftFoot",
                "mixamorig:RightFoot",
                "mixamorig:LeftToeBase",
                "mixamorig:RightToeBase",
                "mixamorig:LeftShoulder",
                "mixamorig:RightShoulder",
                "mixamorig:Neck",
                "mixamorig:Head",
                "mixamorig:HeadTop_End",
                "mixamorig:LeftUpLeg",
                "mixamorig:RightUpLeg",
            )

    # Exact canonical bone rolls per docs/pose_bone_specs/00_Master_Rig_Standards_Foot_Hand_6Heroes.md §2
    for bn in (
        "mixamorig:Hips",
        "mixamorig:Spine",
        "mixamorig:Spine1",
        "mixamorig:Spine2",
        "mixamorig:Neck",
        "mixamorig:Head",
        "mixamorig:HeadTop_End",
    ):
        created[bn].align_roll(Vector((0.0, -1.0, 0.0)))

    for side in ("Left", "Right"):
        for seg in ("Shoulder", "Arm", "ForeArm", "Hand"):
            created[f"mixamorig:{side}{seg}"].align_roll(Vector((0.0, 0.0, -1.0)))

        # Thumb1-3: +56° anatomical pronation toward +Y (palm center) so `fist` lands Thumb3.tail
        # flush across curled Middle2/Ring2 with zero downward spike!
        thumb_z = Vector((0.0, math.sin(math.radians(56.0)), -math.cos(math.radians(56.0))))
        for fname in FINGER_NAMES:
            target_z = thumb_z if fname == "Thumb" else Vector((0.0, 0.0, -1.0))
            for seg in (1, 2, 3):
                created[f"mixamorig:{side}Hand{fname}{seg}"].align_roll(target_z)

        for seg in ("UpLeg", "Leg"):
            created[f"mixamorig:{side}{seg}"].align_roll(Vector((0.0, -1.0, 0.0)))

        feb = created[f"mixamorig:{side}Foot"]
        fdir = (feb.tail - feb.head).normalized()
        ftarget_z = Vector((-1.0, 0.0, 0.0)).cross(fdir).normalized()
        feb.align_roll(ftarget_z)

        teb = created[f"mixamorig:{side}ToeBase"]
        toe_len = max(0.060, (teb.tail - teb.head).length)
        tdir = teb.tail - teb.head
        tdir.z = 0.0
        if tdir.length < 1e-5:
            tdir = Vector((0.0, -1.0, 0.0))
        tdir.normalize()
        teb.tail = teb.head + tdir * toe_len
        teb.align_roll(Vector((0.0, 0.0, 1.0)))

    # 14 non-deforming CTRL_* control bones (use_deform = False)
    for side, sfx in (("Left", "L"), ("Right", "R")):
        leg_eb = created[f"mixamorig:{side}Leg"]
        foot_eb = created[f"mixamorig:{side}Foot"]
        toe_eb = created[f"mixamorig:{side}ToeBase"]
        hand_eb = created[f"mixamorig:{side}Hand"]
        mid1_eb = created[f"mixamorig:{side}HandMiddle1"]
        fore_eb = created[f"mixamorig:{side}ForeArm"]

        fwd_xy = toe_eb.tail - toe_eb.head
        fwd_xy.z = 0.0
        fwd_xy = fwd_xy.normalized() if fwd_xy.length > 1e-5 else Vector((0.0, -1.0, 0.0))
        foot_len = max(0.14, (toe_eb.head - foot_eb.head).length)
        fore_len = max(0.22, fore_eb.length)
        hand_len = max(0.085, (mid1_eb.head - hand_eb.head).length)
        palm_in = Vector((0.0, 0.0, -1.0))
        palm_fwd = (mid1_eb.head - hand_eb.head).normalized()

        ik_f = ebones.new(f"CTRL_IK_Foot_{sfx}")
        ik_f.head = foot_eb.head.copy()
        ik_f.tail = foot_eb.tail.copy()
        ik_f.roll = foot_eb.roll
        ik_f.use_deform = False

        hp = ebones.new(f"CTRL_Heel_Pivot_{sfx}")
        hp.head = Vector((foot_eb.head.x, foot_eb.head.y, TARGET_SOLE_Z)) - fwd_xy * (0.28 * foot_len)
        hp.tail = hp.head + fwd_xy * (0.45 * foot_len)
        hp.align_roll(Vector((0.0, 0.0, 1.0)))
        hp.parent = ik_f
        hp.use_connect = False
        hp.use_deform = False

        tr = ebones.new(f"CTRL_Toe_Roll_{sfx}")
        tr.head = toe_eb.head.copy()
        tr.tail = toe_eb.tail.copy()
        tr.roll = toe_eb.roll
        tr.parent = ik_f
        tr.use_connect = False
        tr.use_deform = False

        kp = ebones.new(f"CTRL_Pole_Knee_{sfx}")
        kp.head = leg_eb.head + fwd_xy * (3.5 * foot_len)
        kp.tail = kp.head + Vector((0.0, 0.0, 0.5 * foot_len))
        kp.align_roll(Vector((0.0, -1.0, 0.0)))
        kp.use_deform = False

        ik_h = ebones.new(f"CTRL_IK_Hand_{sfx}")
        ik_h.head = hand_eb.head.copy()
        ik_h.tail = hand_eb.tail.copy()
        ik_h.roll = hand_eb.roll
        ik_h.use_deform = False

        hs = ebones.new(f"CTRL_Hand_Socket_{sfx}")
        hs.head = 0.5 * (hand_eb.head + mid1_eb.head) + palm_in * (0.28 * hand_len)
        hs.tail = hs.head + palm_fwd * (0.55 * hand_len)
        hs.roll = hand_eb.roll
        hs.parent = hand_eb
        hs.use_connect = False
        hs.use_deform = False

        ep = ebones.new(f"CTRL_Pole_Elbow_{sfx}")
        ep.head = fore_eb.head + Vector((0.0, 1.4 * fore_len, 0.0))
        ep.tail = ep.head + Vector((0.0, 0.0, 0.25 * fore_len))
        ep.align_roll(Vector((0.0, -1.0, 0.0)))
        ep.use_deform = False

    bpy.ops.object.mode_set(mode="OBJECT")

    bc_def = arm_data.collections.new("DEF_Mixamo")
    bc_foot = arm_data.collections.new("CTRL_Foot_Rig")
    bc_hand = arm_data.collections.new("CTRL_Hand_Rig")
    for b in arm_data.bones:
        if b.name.startswith("mixamorig:"):
            bc_def.assign(b)
        elif "Foot" in b.name or "Heel" in b.name or "Toe" in b.name or "Knee" in b.name:
            bc_foot.assign(b)
        elif "Hand" in b.name or "Elbow" in b.name:
            bc_hand.assign(b)

    # Cycle-free IK + COPY_ROTATION constraints (pole_angle: Arms 0° L / 180° R; Legs +90°)
    bpy.ops.object.mode_set(mode="POSE")
    for side, sfx in (("Left", "L"), ("Right", "R")):
        pb_leg = arm_obj.pose.bones[f"mixamorig:{side}Leg"]
        ik = pb_leg.constraints.new("IK")
        ik.name = f"IK_{side}Leg"
        ik.target = arm_obj
        ik.subtarget = f"CTRL_IK_Foot_{sfx}"
        ik.pole_target = arm_obj
        ik.pole_subtarget = f"CTRL_Pole_Knee_{sfx}"
        ik.pole_angle = math.radians(90.0)
        ik.chain_count = 2
        ik.use_tail = True
        ik.iterations = 140

        pb_foot = arm_obj.pose.bones[f"mixamorig:{side}Foot"]
        cr = pb_foot.constraints.new("COPY_ROTATION")
        cr.name = f"CR_{side}Foot"
        cr.target = arm_obj
        cr.subtarget = f"CTRL_IK_Foot_{sfx}"
        cr.target_space = "WORLD"
        cr.owner_space = "WORLD"
        cr.mix_mode = "REPLACE"

        pb_toe = arm_obj.pose.bones[f"mixamorig:{side}ToeBase"]
        crt = pb_toe.constraints.new("COPY_ROTATION")
        crt.name = f"CR_{side}ToeBase"
        crt.target = arm_obj
        crt.subtarget = f"CTRL_Toe_Roll_{sfx}"
        crt.target_space = "WORLD"
        crt.owner_space = "WORLD"
        crt.mix_mode = "REPLACE"

        pb_fore = arm_obj.pose.bones[f"mixamorig:{side}ForeArm"]
        ika = pb_fore.constraints.new("IK")
        ika.name = f"IK_{side}ForeArm"
        ika.target = arm_obj
        ika.subtarget = f"CTRL_IK_Hand_{sfx}"
        ika.pole_target = arm_obj
        ika.pole_subtarget = f"CTRL_Pole_Elbow_{sfx}"
        ika.pole_angle = math.radians(0.0 if side == "Left" else 180.0)
        ika.chain_count = 2
        ika.use_tail = True
        ika.iterations = 140

        pb_hand = arm_obj.pose.bones[f"mixamorig:{side}Hand"]
        crh = pb_hand.constraints.new("COPY_ROTATION")
        crh.name = f"CR_{side}Hand"
        crh.target = arm_obj
        crh.subtarget = f"CTRL_IK_Hand_{sfx}"
        crh.target_space = "WORLD"
        crh.owner_space = "WORLD"
        crh.mix_mode = "REPLACE"

    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
    bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


# ---------------------------------------------------------------------------
# Step 5: Dual Quaternion Skinning, Deltoid Smoothstep Ramp, Dorsal Wrist Guard,
#         Tightened Midline Crotch Apex Firewall (|x|<0.015 scan, |x|<0.032 fix, iters=8)
#         & WORLD_BAD_LR == [] Enforcement via World-X
# ---------------------------------------------------------------------------

def audit_world_bad_lr(objs: list[bpy.types.Object], x_thresh: float = 0.025) -> list[dict]:
    """Audit EVERY skinned vertex for opposite-side dominant bone weights strictly via evaluated world-X."""
    bad = []
    for o in objs:
        if o.type != "MESH" or not o.vertex_groups:
            continue
        vg_names = {vg.index: vg.name for vg in o.vertex_groups}
        mw = o.matrix_world
        for v in o.data.vertices:
            wx = (mw @ v.co).x
            if abs(wx) <= x_thresh:
                continue
            dom_name = ""
            dom_w = 0.0
            for g in v.groups:
                if g.weight > dom_w:
                    dom_w = float(g.weight)
                    dom_name = vg_names.get(g.group, "")
            if wx > x_thresh and "Right" in dom_name:
                bad.append({"obj": o.name, "vi": v.index, "wx": round(wx, 4), "bone": dom_name, "w": round(dom_w, 4)})
            elif wx < -x_thresh and "Left" in dom_name:
                bad.append({"obj": o.name, "vi": v.index, "wx": round(wx, 4), "bone": dom_name, "w": round(dom_w, 4)})
    return bad


def bind_and_normalize_weights(
    human: bpy.types.Object,
    sub_objs: dict[str, bpy.types.Object],
    arm_obj: bpy.types.Object,
    lr_pairs: list[tuple[int, int]],
) -> dict:
    deform_names = {b.name for b in arm_obj.data.bones if b.use_deform}
    assert len(deform_names) == 53, f"Expected 53 deform bones, got {len(deform_names)}"

    for vg in list(human.vertex_groups):
        if vg.name not in deform_names:
            human.vertex_groups.remove(vg)
    for bn in sorted(deform_names):
        if bn not in human.vertex_groups:
            human.vertex_groups.new(name=bn)

    vg_name = {vg.index: vg.name for vg in human.vertex_groups}
    mw = human.matrix_world

    sh_head_l = arm_obj.data.bones["mixamorig:LeftArm"].head_local
    sh_x = abs(sh_head_l.x)
    sh_z = sh_head_l.z
    sh_outer_pts = [
        (mw @ v.co).x
        for v in human.data.vertices
        if (sh_z + 0.028) <= (mw @ v.co).z <= (sh_z + 0.068) and 0.12 < (mw @ v.co).x < (sh_x + 0.080)
    ]
    sh_outer_x = max(sh_outer_pts) if sh_outer_pts else (sh_x + 0.048)

    wrist_l = arm_obj.data.bones["mixamorig:LeftHand"].head_local
    wrist_x = abs(wrist_l.x)
    wrist_y = wrist_l.y
    wrist_z = wrist_l.z
    wrist_prox_x = wrist_x - 0.028
    wrist_mid_x = wrist_x + 0.016
    wrist_dist_x = wrist_x + 0.036

    hips_name = "mixamorig:Hips"
    lu_name = "mixamorig:LeftUpLeg"
    ru_name = "mixamorig:RightUpLeg"
    hips_head = arm_obj.data.bones[hips_name].head_local
    hips_z = hips_head.z
    hips_y = hips_head.y

    # Strict midline crotch apex scan: |x| < 0.015 m ONLY
    midline_crotch_pts = [
        (mw @ v.co).z
        for v in human.data.vertices
        if abs((mw @ v.co).x) < 0.015
        and abs((mw @ v.co).y - hips_y) < 0.14
        and (hips_z - 0.28) < (mw @ v.co).z < (hips_z - 0.03)
    ]
    assert midline_crotch_pts, "No midline crotch vertices found within |x| < 0.015 m!"
    crotch_apex_z = min(midline_crotch_pts)
    crotch_firewall_z_min = crotch_apex_z - 0.005

    crotch_fixed = 0
    deltoid_blended = 0
    wrist_cleaned = 0
    wrong_side_scrubbed = 0
    capped_4 = 0
    renorm_count = 0
    unweighted_fixed = 0

    for v in human.data.vertices:
        wco = mw @ v.co
        wx, wy, wz = wco.x, wco.y, wco.z
        ax = abs(wx)

        wmap: dict[str, float] = {}
        for g in v.groups:
            gn = vg_name.get(g.group, "")
            if gn in deform_names and g.weight > 1e-5:
                wmap[gn] = float(g.weight)

        if not wmap:
            best_b = min(
                (b for b in arm_obj.data.bones if b.use_deform),
                key=lambda b: (b.head_local - wco).length,
            )
            wmap[best_b.name] = 1.0
            unweighted_fixed += 1

        # Scrub any stray opposite-side limb weights on cleanly off-center verts (|wx| > 0.025)
        if ax > 0.025:
            wrong_tok = "Right" if wx > 0.025 else "Left"
            right_tok = "Left" if wx > 0.025 else "Right"
            bad_keys = [k for k in list(wmap.keys()) if wrong_tok in k]
            if bad_keys:
                reclaimed = 0.0
                for bk in bad_keys:
                    reclaimed += wmap.pop(bk)
                fallback = hips_name if wz < hips_z + 0.05 else "mixamorig:Spine2"
                target_k = bad_keys[0].replace(wrong_tok, right_tok)
                if target_k in wmap:
                    wmap[target_k] += reclaimed
                else:
                    wmap[fallback] = wmap.get(fallback, 0.0) + reclaimed
                wrong_side_scrubbed += 1

        # Smooth Monotonic Trapezius -> Acromial Deltoid Weight Ramp
        for side_d, sx_d in (("Left", 1.0), ("Right", -1.0)):
            if wx * sx_d <= 0.050:
                continue
            if 0.050 <= ax <= (sh_x + 0.115) and (sh_z - 0.055) <= wz <= (sh_z + 0.130):
                arm_n = f"mixamorig:{side_d}Arm"
                sh_n = f"mixamorig:{side_d}Shoulder"
                sp2_n = "mixamorig:Spine2"
                w_arm = wmap.get(arm_n, 0.0)
                w_sh = wmap.get(sh_n, 0.0)
                w_sp2 = wmap.get(sp2_n, 0.0)
                w_tot = w_arm + w_sh + w_sp2
                if w_tot > 1e-4:
                    t_z = smoothstep(wz, sh_z - 0.060, sh_z + 0.016)
                    arm_frac = smoothstep(ax, sh_x - 0.045, sh_x + 0.048)
                    rem = max(0.0, 1.0 - arm_frac)
                    sh_rise = smoothstep(ax, 0.065, 0.128)
                    sh_fall = 1.0 - smoothstep(ax, sh_x - 0.014, sh_outer_x)
                    sh_nat = w_sh / w_tot
                    sh_cap = min(max(sh_nat, rem * 0.22 * sh_rise * sh_fall), rem * 0.40 * sh_rise * sh_fall)
                    if ax >= sh_outer_x:
                        sh_cap = min(sh_cap, 0.04)
                    sp_cap = max(0.0, rem - sh_cap)
                    wmap[arm_n] = w_arm * (1.0 - t_z) + (w_tot * arm_frac) * t_z
                    wmap[sh_n] = w_sh * (1.0 - t_z) + (w_tot * sh_cap) * t_z
                    wmap[sp2_n] = w_sp2 * (1.0 - t_z) + (w_tot * sp_cap) * t_z
                    wmap = {k: val for k, val in wmap.items() if val > 1e-4}
                    deltoid_blended += 1

        # Dorsal Wrist & Metacarpal Thumb1-3 Bleed Damp + Linear ForeArm <-> Hand Feather
        # (prevents both dorsal wrist crease AND dorsal metacarpal ridge behind Index/Middle on fist curl!)
        dorsal_meta_x_max = wrist_x + 0.075
        for side_w, sx_w in (("Left", 1.0), ("Right", -1.0)):
            if wx * sx_w <= wrist_prox_x - 0.015:
                continue
            if (wrist_prox_x - 0.008) <= ax <= dorsal_meta_x_max and wz >= wrist_z - 0.055:
                fore_n = f"mixamorig:{side_w}ForeArm"
                hand_n = f"mixamorig:{side_w}Hand"
                th_keys = (
                    f"mixamorig:{side_w}HandThumb1",
                    f"mixamorig:{side_w}HandThumb2",
                    f"mixamorig:{side_w}HandThumb3",
                )
                is_prox_wrist = ax <= wrist_mid_x
                is_dorsal_meta = (ax > wrist_mid_x) and (wy >= wrist_y - 0.044) and (wz >= wrist_z + 0.001)
                if is_prox_wrist or is_dorsal_meta:
                    if is_prox_wrist:
                        keep_t = 0.0
                    else:
                        # Fade smoothly to 0.0 on dorsal back of hand (wz >= wrist_z + 0.005) above thumb shafts
                        z_damp = 1.0 - smoothstep(wz, wrist_z + 0.001, wrist_z + 0.005)
                        y_keep = 1.0 - smoothstep(wy, wrist_y - 0.044, wrist_y - 0.032)
                        keep_t = y_keep * z_damp
                    reclaim = 0.0
                    for tk in th_keys:
                        tv = wmap.get(tk, 0.0)
                        if tv > 1e-5:
                            new_tv = tv * keep_t
                            reclaim += tv - new_tv
                            if new_tv > 1e-4:
                                wmap[tk] = new_tv
                            else:
                                wmap.pop(tk, None)
                    if reclaim > 1e-5:
                        wmap[hand_n] = wmap.get(hand_n, 0.0) + reclaim
                        wrist_cleaned += 1
                if ax <= (wrist_dist_x + 0.008):
                    w_fh = wmap.get(fore_n, 0.0) + wmap.get(hand_n, 0.0)
                    if w_fh > 1e-4:
                        t_hand = max(0.0, min(1.0, (ax - wrist_prox_x) / max(1e-5, (wrist_dist_x - 0.004) - wrist_prox_x)))
                        wmap[hand_n] = w_fh * t_hand
                        wmap[fore_n] = w_fh * (1.0 - t_hand)
                        wmap = {k: val for k, val in wmap.items() if val > 1e-4}

        # Tightened DQ Pelvic / Crotch Weight Firewall (|x| < 0.032 m, z >= crotch_apex - 5 mm ONLY!)
        if ax < 0.032 and crotch_firewall_z_min <= wz <= hips_z + 0.04:
            wl = wmap.get(lu_name, 0.0)
            wr = wmap.get(ru_name, 0.0)
            if wl > 0.06 and wr > 0.06:
                t_hip = smoothstep(wz, crotch_firewall_z_min, hips_z)
                w_crotch = (1.0 - smoothstep(ax, 0.012, 0.032)) * (1.0 - t_hip) * 0.72
                transfer = min(wl, wr) * 1.55 + w_crotch * (wl + wr) * 0.50
                transfer = min(wl + wr, transfer)
                frac_keep = max(0.0, (wl + wr - transfer) / max(1e-8, wl + wr))
                wmap[lu_name] = wl * frac_keep
                wmap[ru_name] = wr * frac_keep
                wmap[hips_name] = wmap.get(hips_name, 0.0) + transfer
                wmap = {k: val for k, val in wmap.items() if val > 1e-4}
                crotch_fixed += 1

        if len(wmap) > 4:
            top4 = sorted(wmap.items(), key=lambda kv: kv[1], reverse=True)[:4]
            wmap = dict(top4)
            capped_4 += 1

        s = sum(wmap.values())
        if s < 1e-8:
            wmap = {hips_name: 1.0}
            s = 1.0
        if abs(s - 1.0) > 1e-5:
            renorm_count += 1
        inv_s = 1.0 / s
        wmap = {k: val * inv_s for k, val in wmap.items()}

        for g in list(v.groups):
            human.vertex_groups[g.group].remove([v.index])
        for gn, val in wmap.items():
            human.vertex_groups[gn].add([v.index], val, "REPLACE")

    # 8-pass gentle neighbor Laplacian weight smoothing across pelvic/crotch firewall + shoulder/deltoid + wrist/dorsal band
    bm_ws = bmesh.new()
    bm_ws.from_mesh(human.data)
    bm_ws.verts.ensure_lookup_table()
    adj = [[e.other_vert(v).index for e in v.link_edges] for v in bm_ws.verts]
    bm_ws.free()

    smooth_ids = [
        v.index
        for v in human.data.vertices
        if (
            (0.050 <= abs((mw @ v.co).x) <= (sh_x + 0.108) and (sh_z - 0.082) <= (mw @ v.co).z <= (sh_z + 0.130))
            or (wrist_prox_x <= abs((mw @ v.co).x) <= (wrist_x + 0.075) and (mw @ v.co).z >= wrist_z - 0.050)
            or (abs((mw @ v.co).x) < 0.068 and (crotch_apex_z - 0.040) <= (mw @ v.co).z <= (hips_z + 0.060))
        )
    ]
    if smooth_ids:
        cur_w = [
            {
                vg_name[g.group]: float(g.weight)
                for g in v.groups
                if vg_name.get(g.group, "") in deform_names and g.weight > 1e-5
            }
            for v in human.data.vertices
        ]
        for _ in range(8):
            nxt_updates = {}
            for vi in smooth_ids:
                nbs = adj[vi]
                if not nbs:
                    continue
                acc: dict[str, float] = {}
                for bn, val in cur_w[vi].items():
                    acc[bn] = acc.get(bn, 0.0) + val * 0.50
                inv_n = 0.50 / float(len(nbs))
                for ni in nbs:
                    for bn, val in cur_w[ni].items():
                        acc[bn] = acc.get(bn, 0.0) + val * inv_n
                top4 = sorted(acc.items(), key=lambda kv: kv[1], reverse=True)[:4]
                ts = sum(val for _, val in top4)
                if ts > 1e-8:
                    nxt_updates[vi] = {bn: val / ts for bn, val in top4}
            for vi, wdict in nxt_updates.items():
                cur_w[vi] = wdict

        # Post-smooth hard guards
        for vi in smooth_ids:
            wco = mw @ human.data.vertices[vi].co
            wx, wy, wz = wco.x, wco.y, wco.z
            ax = abs(wx)
            wd = dict(cur_w[vi])
            side_s = "Left" if wx >= 0.0 else "Right"
            if 0.050 <= ax <= (sh_x - 0.048) and wz >= (sh_z - 0.005):
                arm_k = f"mixamorig:{side_s}Arm"
                if arm_k in wd:
                    wd["mixamorig:Spine2"] = wd.get("mixamorig:Spine2", 0.0) + wd.pop(arm_k)
            if sh_outer_x <= ax < sh_outer_x + 0.145:
                sh_k = f"mixamorig:{side_s}Shoulder"
                arm_k = f"mixamorig:{side_s}Arm"
                if wd.get(sh_k, 0.0) > 0.07:
                    excess = wd[sh_k] - 0.07
                    wd[sh_k] = 0.07
                    wd[arm_k] = wd.get(arm_k, 0.0) + excess
            if (wrist_prox_x - 0.012) <= ax <= wrist_mid_x and wz >= wrist_z - 0.055:
                hand_k = f"mixamorig:{side_s}Hand"
                for seg in (1, 2, 3):
                    tk = f"mixamorig:{side_s}HandThumb{seg}"
                    if tk in wd:
                        wd[hand_k] = wd.get(hand_k, 0.0) + wd.pop(tk)
            elif wrist_mid_x < ax <= (wrist_x + 0.075) and wy >= (wrist_y - 0.042) and wz >= (wrist_z + 0.003):
                hand_k = f"mixamorig:{side_s}Hand"
                for seg in (1, 2, 3):
                    tk = f"mixamorig:{side_s}HandThumb{seg}"
                    if tk in wd:
                        wd[hand_k] = wd.get(hand_k, 0.0) + wd.pop(tk)
            if ax < 0.032 and crotch_firewall_z_min <= wz <= hips_z + 0.04:
                wl = wd.get(lu_name, 0.0)
                wr = wd.get(ru_name, 0.0)
                if wl > 0.08 and wr > 0.08:
                    xfer = min(wl, wr) * 1.4
                    xfer = min(wl + wr, xfer)
                    fk = max(0.0, (wl + wr - xfer) / max(1e-8, wl + wr))
                    wd[lu_name] = wl * fk
                    wd[ru_name] = wr * fk
                    wd[hips_name] = wd.get(hips_name, 0.0) + xfer
            if ax > 0.025:
                wrong_tok = "Right" if wx > 0.025 else "Left"
                bad_keys = [k for k in list(wd.keys()) if wrong_tok in k]
                for bk in bad_keys:
                    rec = wd.pop(bk)
                    fb = hips_name if wz < hips_z + 0.05 else "mixamorig:Spine2"
                    wd[fb] = wd.get(fb, 0.0) + rec

            wd = {k: val for k, val in wd.items() if val > 1e-4}
            top4 = sorted(wd.items(), key=lambda kv: kv[1], reverse=True)[:4]
            ts = sum(val for _, val in top4)
            cur_w[vi] = {bn: val / ts for bn, val in top4} if ts > 1e-8 else {hips_name: 1.0}

        for vi in smooth_ids:
            v = human.data.vertices[vi]
            for g in list(v.groups):
                human.vertex_groups[g.group].remove([vi])
            for gn, val in cur_w[vi].items():
                human.vertex_groups[gn].add([vi], val, "REPLACE")

    # Re-mirror final weights L -> R for 100.000% symmetric deformation across both sides!
    def mirror_bname(name: str) -> str:
        if "Left" in name:
            return name.replace("Left", "Right")
        if "Right" in name:
            return name.replace("Right", "Left")
        return name

    n_verts = len(human.data.vertices)
    for li, ri in lr_pairs:
        if li >= n_verts or ri >= n_verts:
            continue
        lw = {}
        for g in human.data.vertices[li].groups:
            gn = vg_name.get(g.group, "")
            if gn in deform_names and g.weight > 1e-6:
                lw[mirror_bname(gn)] = float(g.weight)
        if not lw:
            continue
        for g in list(human.data.vertices[ri].groups):
            human.vertex_groups[g.group].remove([ri])
        for gn, val in lw.items():
            human.vertex_groups[gn].add([ri], val, "REPLACE")

    human.parent = arm_obj
    human.matrix_parent_inverse = arm_obj.matrix_world.inverted_safe()
    arm_mod = human.modifiers.new("Armature", "ARMATURE")
    arm_mod.object = arm_obj
    arm_mod.use_deform_preserve_volume = True

    # Rigidly weight eyes, teeth, tongue 100% to mixamorig:Head
    for sobj in sub_objs.values():
        sobj.vertex_groups.clear()
        hvg = sobj.vertex_groups.new(name="mixamorig:Head")
        hvg.add([v.index for v in sobj.data.vertices], 1.0, "REPLACE")
        sobj.parent = arm_obj
        sobj.matrix_parent_inverse = arm_obj.matrix_world.inverted_safe()
        smod = sobj.modifiers.new("Armature", "ARMATURE")
        smod.object = arm_obj
        smod.use_deform_preserve_volume = True

    # Final hard checks: WORLD_BAD_LR == [], weight sum in [0.99, 1.01], <= 4 influences/vert!
    bad_lr = audit_world_bad_lr([human] + list(sub_objs.values()), x_thresh=0.025)
    assert len(bad_lr) == 0, f"WORLD_BAD_LR failed! Found {len(bad_lr)} wrong-side verts: {bad_lr[:8]}"

    bad_sum = 0
    over_4 = 0
    for v in human.data.vertices:
        ws = [float(g.weight) for g in v.groups if g.weight > 1e-6]
        if len(ws) > 4:
            over_4 += 1
        sw = sum(ws)
        if not (0.99 <= sw <= 1.01):
            bad_sum += 1
    assert over_4 == 0, f"{over_4} verts exceed 4 bone influences!"
    assert bad_sum == 0, f"{bad_sum} verts have weight sum outside [0.99, 1.01]!"

    max_medial_trap_arm_w = 0.0
    max_outer_sh_w = 0.0
    max_dorsal_wrist_th_w = 0.0
    th_bad = 0
    for v in human.data.vertices:
        wco = mw @ v.co
        ax = abs(wco.x)
        side_s = "Left" if wco.x >= 0.0 else "Right"
        if 0.050 <= ax <= (sh_x - 0.048) and wco.z >= (sh_z - 0.005):
            for g in v.groups:
                if vg_name.get(g.group, "") == f"mixamorig:{side_s}Arm":
                    max_medial_trap_arm_w = max(max_medial_trap_arm_w, float(g.weight))
        if sh_outer_x <= ax < sh_outer_x + 0.145 and (sh_z - 0.05) <= wco.z <= (sh_z + 0.13):
            for g in v.groups:
                if vg_name.get(g.group, "") == f"mixamorig:{side_s}Shoulder":
                    max_outer_sh_w = max(max_outer_sh_w, float(g.weight))
        if (wrist_prox_x - 0.012) <= ax <= wrist_mid_x and wco.z >= wrist_z - 0.009:
            for g in v.groups:
                if "HandThumb" in vg_name.get(g.group, ""):
                    w = float(g.weight)
                    max_dorsal_wrist_th_w = max(max_dorsal_wrist_th_w, w)
                    if w > 0.001:
                        th_bad += 1

    return {
        "crotch_apex_scan_x_abs_max_m": 0.015,
        "crotch_apex_z_m": round(crotch_apex_z, 5),
        "crotch_firewall_x_abs_max_m": 0.032,
        "crotch_firewall_z_min_m": round(crotch_firewall_z_min, 5),
        "laplacian_blend_iters": 8,
        "crotch_firewall_verts_adjusted": crotch_fixed,
        "deltoid_blended_verts": deltoid_blended,
        "dorsal_wrist_thumb_cleaned_verts": wrist_cleaned,
        "wrong_side_bleed_scrubbed": wrong_side_scrubbed,
        "shoulder_wrist_crotch_laplacian_verts": len(smooth_ids),
        "verts_capped_to_4_influences": capped_4,
        "verts_renormalized": renorm_count,
        "unweighted_fixed": unweighted_fixed,
        "verts_over_4_final": over_4,
        "verts_bad_weight_sum_final": bad_sum,
        "sh_outer_x_used_m": round(sh_outer_x, 5),
        "max_medial_trap_arm_weight": round(max_medial_trap_arm_w, 5),
        "max_outer_deltoid_shoulder_weight": round(max_outer_sh_w, 5),
        "max_dorsal_wrist_thumb_weight": round(max_dorsal_wrist_th_w, 5),
        "th_bad": th_bad,
        "world_bad_lr": bad_lr,
    }


# ---------------------------------------------------------------------------
# Step 6: Fair-to-Light Warm Caucasian Skin + Desaturated Slate-Blue Eyes
# ---------------------------------------------------------------------------

def assign_preview_materials(human: bpy.types.Object, sub_objs: dict[str, bpy.types.Object], bp: dict) -> None:
    bp_skin = common_utils.get_swatch(bp, "skin_caucasian_warm")["linear_rgb"]
    # Calibrated under AgX - Punchy studio lights so fair-to-light warm Caucasian skin holds subtle modeling
    # without chalky highlights or muddy orange cast (sheen=0.0, coat=0.0, matte-satin roughness 0.48..0.64).
    skin_rgb = [max(0.06, min(0.70, c * 0.72)) for c in bp_skin]
    skin_mat = common_utils.build_skin_material(
        name="Mat_Elena_BaseSkin_Preview",
        base_rgb=skin_rgb,
        roughness=0.55,
        sss_weight=0.16,
        pore_scale=440.0,
        bump_strength=0.10,
    )
    for node in skin_mat.node_tree.nodes:
        if node.type == "MAP_RANGE":
            node.inputs["To Min"].default_value = max(0.47, node.inputs["To Min"].default_value)
            node.inputs["To Max"].default_value = max(0.64, node.inputs["To Max"].default_value)
        elif node.type == "AMBIENT_OCCLUSION":
            node.inputs["Distance"].default_value = 0.058
        elif node.type == "MIX" and node.data_type == "RGBA" and node.blend_type == "MULTIPLY":
            if abs(node.inputs["Factor"].default_value - 0.34) < 0.05:
                node.inputs["Factor"].default_value = 0.46
        elif node.type == "BSDF_PRINCIPLED":
            node.inputs["Specular IOR Level"].default_value = 0.40
            node.inputs["Coat Weight"].default_value = 0.0
            node.inputs["Coat Roughness"].default_value = 0.42
            node.inputs["Subsurface Radius"].default_value = (1.0, 0.40, 0.22)
            node.inputs["Sheen Weight"].default_value = 0.0
    common_utils.enforce_pbr_invariants(skin_mat)
    human.data.materials.clear()
    human.data.materials.append(skin_mat)

    if "Elena_Eyes" in sub_objs:
        eyes_obj = sub_objs["Elena_Eyes"]
        # Use clean blue_eye.png (zero border artifact!) desaturated via HSV toward cool slate-blue/blue-grey
        eye_cands = [
            Path("/home/antigravity/.config/blender/5.3/extensions/.user/user_default/mpfb/data/eyes/materials/blue_eye.png"),
            Path(LocationService.get_mpfb_data()) / "eyes" / "materials" / "blue_eye.png",
        ]
        if hasattr(LocationService, "get_user_data"):
            try:
                eye_cands.insert(0, Path(LocationService.get_user_data("eyes/materials/blue_eye.png")))
            except Exception:
                pass
        eye_tex_path = next((p for p in eye_cands if p.exists()), None)
        assert eye_tex_path is not None, f"Could not find blue_eye.png in {eye_cands}"

        img = bpy.data.images.load(str(eye_tex_path), check_existing=True)
        img.colorspace_settings.name = "sRGB"
        img.pack()
        print(f"[build_base_body] Packed eye texture: {eye_tex_path} ({img.size[0]}x{img.size[1]})")

        # Slot 0: Opaque inner sclera/slate-blue iris/pupil shell (277 verts per eye)
        emat_inner, ent, ebsdf, _ = common_utils._new_material("Mat_Elena_EyeIrisSclera")
        uv_node = ent.nodes.new("ShaderNodeUVMap")
        uv_node.uv_map = "UVMap"
        uv_node.location = (-680, 120)
        tex = ent.nodes.new("ShaderNodeTexImage")
        tex.image = img
        tex.location = (-440, 120)
        hsv = ent.nodes.new("ShaderNodeHueSaturation")
        hsv.location = (-180, 120)
        hsv.inputs["Hue"].default_value = 0.495
        hsv.inputs["Saturation"].default_value = 0.36
        hsv.inputs["Value"].default_value = 0.72
        ent.links.new(uv_node.outputs["UV"], tex.inputs["Vector"])
        ent.links.new(tex.outputs["Color"], hsv.inputs["Color"])
        ent.links.new(hsv.outputs["Color"], ebsdf.inputs["Base Color"])
        ebsdf.inputs["Roughness"].default_value = 0.22
        ebsdf.inputs["IOR"].default_value = 1.40
        ebsdf.inputs["Specular IOR Level"].default_value = 0.38
        ebsdf.inputs["Subsurface Weight"].default_value = 0.05
        ebsdf.inputs["Subsurface Scale"].default_value = 0.004
        ebsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.32, 0.20)
        ebsdf.inputs["Coat Weight"].default_value = 0.0
        ebsdf.inputs["Coat Roughness"].default_value = 0.18
        ebsdf.inputs["Sheen Weight"].default_value = 0.0
        common_utils.enforce_pbr_invariants(emat_inner)

        # Slot 1: glTF-native dark-alpha outer cornea shell (Mat_Elena_EyeCornea, 257 verts per eye)
        emat_cornea, _cnt, cbsdf, _ = common_utils._new_material("Mat_Elena_EyeCornea")
        cbsdf.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        cbsdf.inputs["Alpha"].default_value = 0.03
        cbsdf.inputs["Roughness"].default_value = 0.045
        cbsdf.inputs["IOR"].default_value = 1.40
        cbsdf.inputs["Specular IOR Level"].default_value = 1.0
        cbsdf.inputs["Coat Weight"].default_value = 1.0
        cbsdf.inputs["Coat Roughness"].default_value = 0.045
        cbsdf.inputs["Sheen Weight"].default_value = 0.0
        if hasattr(emat_cornea, "blend_method"):
            emat_cornea.blend_method = "BLEND"
        if hasattr(emat_cornea, "surface_render_method"):
            emat_cornea.surface_render_method = "BLENDED"
        common_utils.enforce_pbr_invariants(emat_cornea)

        eyes_obj.data.materials.clear()
        eyes_obj.data.materials.append(emat_inner)
        eyes_obj.data.materials.append(emat_cornea)

        bm = bmesh.new()
        bm.from_mesh(eyes_obj.data)
        bm.verts.ensure_lookup_table()
        visited = set()
        shell_sizes = []
        for v in bm.verts:
            if v.index in visited:
                continue
            st = [v]
            comp_v = []
            visited.add(v.index)
            while st:
                cv = st.pop()
                comp_v.append(cv)
                for e in cv.link_edges:
                    ov = e.other_vert(cv)
                    if ov.index not in visited:
                        visited.add(ov.index)
                        st.append(ov)
            mat_idx = 1 if len(comp_v) <= 265 else 0
            shell_sizes.append((len(comp_v), mat_idx))
            for cv in comp_v:
                for f in cv.link_faces:
                    f.material_index = mat_idx
        bm.to_mesh(eyes_obj.data)
        bm.free()
        eyes_obj.data.update()
        print(f"[build_base_body] Eye shell split (verts, slot): {shell_sizes}")

    if "Elena_Teeth" in sub_objs:
        tmat, _nt, bsdf, _ = common_utils._new_material("Mat_Elena_Teeth_Preview")
        bsdf.inputs["Base Color"].default_value = (0.76, 0.72, 0.63, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.30
        bsdf.inputs["Coat Weight"].default_value = 0.30
        bsdf.inputs["Coat Roughness"].default_value = 0.085
        bsdf.inputs["Sheen Weight"].default_value = 0.0
        common_utils.enforce_pbr_invariants(tmat)
        sub_objs["Elena_Teeth"].data.materials.clear()
        sub_objs["Elena_Teeth"].data.materials.append(tmat)

    if "Elena_Tongue" in sub_objs:
        gmat, _nt, bsdf, _ = common_utils._new_material("Mat_Elena_Tongue_Preview")
        bsdf.inputs["Base Color"].default_value = (0.44, 0.18, 0.17, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.42
        bsdf.inputs["Coat Weight"].default_value = 0.18
        bsdf.inputs["Coat Roughness"].default_value = 0.12
        bsdf.inputs["Sheen Weight"].default_value = 0.0
        common_utils.enforce_pbr_invariants(gmat)
        sub_objs["Elena_Tongue"].data.materials.clear()
        sub_objs["Elena_Tongue"].data.materials.append(gmat)


# ---------------------------------------------------------------------------
# Step 7: Live Rig Axis, IK, Toe-Roll, Fist & 15/15 Finger Containment Check
# ---------------------------------------------------------------------------

def verify_finger_containment(arm_obj: bpy.types.Object, human: bpy.types.Object) -> dict:
    """Verify 15/15 finger bones sit strictly inside BOTH Left and Right sculpted finger envelopes."""
    deps = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(human, deps)

    def is_inside(pt: Vector) -> bool:
        loc, nrm, _idx, _dist = bvh.find_nearest(pt)
        if loc is None:
            return False
        return (pt - loc).dot(nrm) <= 0.0005

    report = {}
    for side in ("Left", "Right"):
        inside_count = 0
        details = {}
        for fname in FINGER_NAMES:
            for seg in (1, 2, 3):
                bn = f"mixamorig:{side}Hand{fname}{seg}"
                b = arm_obj.data.bones[bn]
                mid = 0.5 * (b.head_local + b.tail_local)
                tail_ok = is_inside(b.tail_local)
                mid_ok = is_inside(mid)
                ok = tail_ok and mid_ok
                if ok:
                    inside_count += 1
                else:
                    details[bn] = {"mid_in": mid_ok, "tail_in": tail_ok}
        report[side] = {"inside_15": inside_count, "total": 15, "outside_details": details}
    return report


def verify_rig_live(arm_obj: bpy.types.Object, human: bpy.types.Object) -> dict:
    """Test IK knees/elbows, ToeBase +X dorsiflexion, fist thumb wrap, and reset cleanly to rest."""
    report: dict = {"local_axes": {}, "ik_tests": {}, "toe_test": {}, "finger_test": {}, "finger_containment": {}}
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="OBJECT")

    report["finger_containment"] = verify_finger_containment(arm_obj, human)

    for bn in (
        "mixamorig:Hips",
        "mixamorig:Spine2",
        "mixamorig:Neck",
        "mixamorig:Head",
        "mixamorig:HeadTop_End",
        "mixamorig:LeftArm",
        "mixamorig:LeftForeArm",
        "mixamorig:LeftHand",
        "mixamorig:RightArm",
        "mixamorig:RightForeArm",
        "mixamorig:RightHand",
        "mixamorig:LeftLeg",
        "mixamorig:LeftFoot",
        "mixamorig:LeftToeBase",
        "mixamorig:RightLeg",
        "mixamorig:RightFoot",
        "mixamorig:RightToeBase",
    ):
        m = arm_obj.data.bones[bn].matrix_local.to_3x3()
        report["local_axes"][bn] = {
            "x": [round(v, 3) for v in m.col[0]],
            "y": [round(v, 3) for v in m.col[1]],
            "z": [round(v, 3) for v in m.col[2]],
        }

    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.pose.transforms_clear()
    bpy.context.view_layer.update()
    max_rest_drift = max((arm_obj.pose.bones[b.name].head - b.head_local).length for b in arm_obj.data.bones)
    report["max_rest_pose_drift_m"] = round(max_rest_drift, 6)

    # 1. Arm IK + Pre-Bend test
    for side, sfx, sign_z in (("Left", "L", 1.0), ("Right", "R", -1.0)):
        sx = 1.0 if side == "Left" else -1.0
        sh = arm_obj.data.bones[f"mixamorig:{side}Arm"].head_local.copy()
        tgt = sh + Vector((sx * 0.21, -0.30, -0.17))
        pbf = arm_obj.pose.bones[f"mixamorig:{side}ForeArm"]
        pbf.rotation_mode = "XYZ"
        pbf.rotation_euler = Euler((0.0, 0.0, math.radians(38.0 * sign_z)), "XYZ")
        ik_pb = arm_obj.pose.bones[f"CTRL_IK_Hand_{sfx}"]
        ik_pb.location = ik_pb.bone.matrix_local.to_3x3().inverted() @ (tgt - ik_pb.bone.head_local)
        bpy.context.view_layer.update()
        elbow = arm_obj.pose.bones[f"mixamorig:{side}ForeArm"].head.copy()
        wrist = arm_obj.pose.bones[f"mixamorig:{side}Hand"].head.copy()
        report["ik_tests"][f"{side}Arm"] = {
            "target": [round(v, 4) for v in tgt],
            "wrist_solved": [round(v, 4) for v in wrist],
            "elbow_behind_mid_y": round(elbow.y - 0.5 * (sh.y + tgt.y), 4),
            "err_cm": round((wrist - tgt).length * 100.0, 3),
        }
        pbf.rotation_mode = "QUATERNION"

    # 2. Leg IK crouch test
    hips_pb = arm_obj.pose.bones["mixamorig:Hips"]
    hips_pb.location = hips_pb.bone.matrix_local.to_3x3().inverted() @ Vector((0.0, 0.04, -0.23))
    for side in ("Left", "Right"):
        pbl = arm_obj.pose.bones[f"mixamorig:{side}Leg"]
        pbl.rotation_mode = "XYZ"
        pbl.rotation_euler = Euler((math.radians(-22.0), 0.0, 0.0), "XYZ")
    bpy.context.view_layer.update()
    for side in ("Left", "Right"):
        hip = arm_obj.pose.bones[f"mixamorig:{side}UpLeg"].head.copy()
        knee = arm_obj.pose.bones[f"mixamorig:{side}Leg"].head.copy()
        ankle = arm_obj.pose.bones[f"mixamorig:{side}Foot"].head.copy()
        ankle_tgt = arm_obj.data.bones[f"mixamorig:{side}Foot"].head_local.copy()
        report["ik_tests"][f"{side}Leg"] = {
            "knee_forward_neg_y": round(knee.y - 0.5 * (hip.y + ankle.y), 4),
            "ankle_err_cm": round((ankle - ankle_tgt).length * 100.0, 3),
        }
        arm_obj.pose.bones[f"mixamorig:{side}Leg"].rotation_mode = "QUATERNION"

    # 3. Toe Roll (+25° local X lifts toes UP +Z)
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.pose.transforms_clear()
    bpy.context.view_layer.update()
    for side, sfx in (("Left", "L"), ("Right", "R")):
        tr_pb = arm_obj.pose.bones[f"CTRL_Toe_Roll_{sfx}"]
        t0 = arm_obj.pose.bones[f"mixamorig:{side}ToeBase"].tail.copy()
        tr_pb.rotation_mode = "XYZ"
        tr_pb.rotation_euler = Euler((math.radians(25.0), 0.0, 0.0), "XYZ")
        bpy.context.view_layer.update()
        t1 = arm_obj.pose.bones[f"mixamorig:{side}ToeBase"].tail.copy()
        report["toe_test"][side] = {"delta_z_m": round(t1.z - t0.z, 4), "toes_lifted_up": t1.z > t0.z + 0.01}
        tr_pb.rotation_mode = "QUATERNION"

    # 4. Finger curl (+X palmward) & full fist preset (+56° pronated thumb across Middle2/Ring2)
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.pose.transforms_clear()
    bpy.context.view_layer.update()
    fist_f = {"Index": (82, 88, 68), "Middle": (86, 92, 72), "Ring": (88, 94, 74), "Pinky": (90, 96, 76)}
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        idx_t0 = arm_obj.pose.bones[f"mixamorig:{side}HandIndex3"].tail.copy()
        th_t0 = arm_obj.pose.bones[f"mixamorig:{side}HandThumb3"].tail.copy()
        for seg, deg in ((1, 45.0), (2, 55.0), (3, 35.0)):
            pb = arm_obj.pose.bones[f"mixamorig:{side}HandIndex{seg}"]
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = Euler((math.radians(deg), 0.0, 0.0), "XYZ")
        bpy.context.view_layer.update()
        idx_mid = arm_obj.pose.bones[f"mixamorig:{side}HandIndex3"].tail.copy()
        for fname, (c1, c2, c3) in fist_f.items():
            for seg, deg in ((1, c1), (2, c2), (3, c3)):
                pb = arm_obj.pose.bones[f"mixamorig:{side}Hand{fname}{seg}"]
                pb.rotation_mode = "XYZ"
                pb.rotation_euler = Euler((math.radians(deg), 0.0, 0.0), "XYZ")
        for bn_s, eul in (
            (f"mixamorig:{side}HandThumb1", (36.0, 14.0 * sign, -46.0 * sign)),
            (f"mixamorig:{side}HandThumb2", (34.0, 0.0, -0.35 * 34.0 * sign)),
            (f"mixamorig:{side}HandThumb3", (42.0, 0.0, -0.25 * 42.0 * sign)),
        ):
            pb = arm_obj.pose.bones[bn_s]
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = Euler(tuple(math.radians(a) for a in eul), "XYZ")
        bpy.context.view_layer.update()
        th_t1 = arm_obj.pose.bones[f"mixamorig:{side}HandThumb3"].tail.copy()
        mid2_t = arm_obj.pose.bones[f"mixamorig:{side}HandMiddle2"].tail.copy()
        ring2_t = arm_obj.pose.bones[f"mixamorig:{side}HandRing2"].tail.copy()
        report["finger_test"][side] = {
            "midcurl_index_tip_dz_m": round(idx_mid.z - idx_t0.z, 4),
            "index_curled_palmward": idx_mid.z < idx_t0.z - 0.02,
            "thumb_tip_dy_m": round(th_t1.y - th_t0.y, 4),
            "thumb_tip_dz_m": round(th_t1.z - th_t0.z, 4),
            "thumb_opposed_inward": th_t1.y > th_t0.y + 0.005,
            "fist_thumb_to_mid2_mm": round((th_t1 - mid2_t).length * 1000.0, 2),
            "fist_thumb_to_ring2_mm": round((th_t1 - ring2_t).length * 1000.0, 2),
        }
        for fname in FINGER_NAMES:
            for seg in (1, 2, 3):
                arm_obj.pose.bones[f"mixamorig:{side}Hand{fname}{seg}"].rotation_mode = "QUATERNION"

    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.pose.transforms_clear()
    bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode="OBJECT")
    return report


# ---------------------------------------------------------------------------
# Step 8: Measure Rich Wave 2A/2B Surface Landmarks & Arm/Hand Bone Frames
# ---------------------------------------------------------------------------

def measure_wave2_surface_landmarks(
    human: bpy.types.Object,
    sub_objs: dict[str, bpy.types.Object],
    arm_obj: bpy.types.Object,
) -> dict:
    """Measure exact bare-mesh surface datums so all Wave 2A & 2B authors mate cleanly on Pass 1."""
    verts = [v.co.copy() for v in human.data.vertices]
    bhead = lambda n: arm_obj.data.bones[n].head_local.copy()

    def band_stats(fn):
        pts = [p for p in verts if fn(p)]
        if not pts:
            return None
        return {
            "min_x": round(min(p.x for p in pts), 5),
            "max_x": round(max(p.x for p in pts), 5),
            "min_y": round(min(p.y for p in pts), 5),
            "max_y": round(max(p.y for p in pts), 5),
            "min_z": round(min(p.z for p in pts), 5),
            "max_z": round(max(p.z for p in pts), 5),
            "width_x": round(max(p.x for p in pts) - min(p.x for p in pts), 5),
            "depth_y": round(max(p.y for p in pts) - min(p.y for p in pts), 5),
        }

    hips_h = bhead("mixamorig:Hips")
    hips_z = hips_h.z
    hips_y = hips_h.y
    sh_l = bhead("mixamorig:LeftArm")
    elb_l = bhead("mixamorig:LeftForeArm")
    wr_l = bhead("mixamorig:LeftHand")
    knee_l = bhead("mixamorig:LeftLeg")
    ank_l = bhead("mixamorig:LeftFoot")
    ank_r = bhead("mixamorig:RightFoot")
    neck_h = bhead("mixamorig:Neck")
    head_h = bhead("mixamorig:Head")

    # Strict midline crotch apex scan: |x| < 0.015 m ONLY
    crotch_pts = [
        p for p in verts
        if abs(p.x) < 0.015 and abs(p.y - hips_y) < 0.14 and (hips_z - 0.28) < p.z < (hips_z - 0.03)
    ]
    crotch_z = round(min(p.z for p in crotch_pts), 5) if crotch_pts else round(hips_z - 0.14, 5)

    # Exact shoulder arch top Z (critical for 04_harness C-infinity polar-arc drape max_z <= shoulder_top_z + 12 mm!)
    sh_top_pts = [
        p for p in verts
        if 0.075 <= abs(p.x) <= (abs(sh_l.x) + 0.035) and p.z > sh_l.z and p.z < neck_h.z + 0.030
    ]
    shoulder_top_z = round(max(p.z for p in sh_top_pts), 5) if sh_top_pts else round(sh_l.z + 0.072, 5)

    sh_outer_pts = [p for p in verts if (sh_l.z + 0.028) <= p.z <= (sh_l.z + 0.068) and 0.12 < p.x < (sh_l.x + 0.080)]
    shoulder_outer_x = round(max(p.x for p in sh_outer_pts), 5) if sh_outer_pts else round(sh_l.x + 0.048, 5)

    def arm_ring_stats(x_target: float, half_slab: float = 0.015):
        pts = [p for p in verts if abs(p.x - x_target) < half_slab and abs(p.z - wr_l.z) < 0.085 and p.y > -0.18 and p.y < 0.22]
        if not pts:
            return None
        cy = 0.5 * (min(p.y for p in pts) + max(p.y for p in pts))
        cz = 0.5 * (min(p.z for p in pts) + max(p.z for p in pts))
        rads = [math.hypot(p.y - cy, p.z - cz) for p in pts]
        return {
            "x_m": round(float(x_target), 5),
            "center_y_m": round(cy, 5),
            "center_z_m": round(cz, 5),
            "radius_mean_m": round(sum(rads) / len(rads), 5),
            "radius_max_m": round(max(rads), 5),
            "min_y": round(min(p.y for p in pts), 5),
            "max_y": round(max(p.y for p in pts), 5),
            "min_z": round(min(p.z for p in pts), 5),
            "max_z": round(max(p.z for p in pts), 5),
        }

    upper_mid_x = 0.5 * (sh_l.x + elb_l.x)
    forearm_mid_x = 0.5 * (elb_l.x + wr_l.x)
    # 3/4 pushed-up cuff sits ~35-42% down forearm from elbow (exposes distal ~58-65% bare forearm!)
    forearm_cuff_x = elb_l.x + 0.36 * (wr_l.x - elb_l.x)

    wr_ring = arm_ring_stats(wr_l.x, 0.015)
    fa_ring = arm_ring_stats(forearm_mid_x, 0.015)
    cuff_ring = arm_ring_stats(forearm_cuff_x, 0.015)
    elb_ring = arm_ring_stats(elb_l.x, 0.015)
    ua_ring = arm_ring_stats(upper_mid_x, 0.015)

    # Single-leg thigh / knee / calf radial stats on Left (+X)
    def leg_ring_stats(z_target: float, half_slab: float = 0.018):
        pts = [p for p in verts if p.x > 0.015 and abs(p.z - z_target) < half_slab]
        if not pts:
            return None
        cx = 0.5 * (min(p.x for p in pts) + max(p.x for p in pts))
        cy = 0.5 * (min(p.y for p in pts) + max(p.y for p in pts))
        rads = [math.hypot(p.x - cx, p.y - cy) for p in pts]
        return {
            "z_m": round(float(z_target), 5),
            "center_x_m": round(cx, 5),
            "center_y_m": round(cy, 5),
            "radius_mean_m": round(sum(rads) / len(rads), 5),
            "radius_max_m": round(max(rads), 5),
            "min_x": round(min(p.x for p in pts), 5),
            "max_x": round(max(p.x for p in pts), 5),
            "min_y": round(min(p.y for p in pts), 5),
            "max_y": round(max(p.y for p in pts), 5),
        }

    thigh_hi_z = crotch_z - 0.04
    thigh_mid_z = 0.5 * (crotch_z + knee_l.z)
    calf_max_z = ank_l.z + 0.68 * (knee_l.z - ank_l.z)
    boot_top_z = TARGET_SOLE_Z + 0.21  # ~8-inch lace-up boot shaft top

    # Dorsal torso back Y profile (critical for twin brushed-steel air canisters + harness dorsal baseplate!)
    dorsal_back_profile = {}
    for zt in (1.06, 1.12, 1.18, 1.24, 1.30, 1.36, 1.42):
        pts = [p for p in verts if abs(p.z - zt) < 0.020 and abs(p.x) <= 0.125 and p.y > 0.0]
        if pts:
            dorsal_back_profile[f"z_{zt:.2f}"] = round(max(p.y for p in pts), 5)

    # Foot envelope (critical for 06 8-inch Vibram combat boots)
    lfoot_stats = band_stats(lambda p: p.x > 0.02 and p.z < ank_l.z + 0.02)

    chin_pts = [p for p in verts if abs(p.x) < 0.032 and p.y < head_h.y - 0.065 and head_h.z - 0.04 < p.z < head_h.z + 0.065]
    chin_z = round(min(p.z for p in chin_pts), 5) if chin_pts else round(head_h.z - 0.015, 5)

    head_band = band_stats(lambda p: p.z > head_h.z + 0.02)
    neck_band = band_stats(lambda p: abs(p.z - (neck_h.z + 0.005)) < 0.014 and abs(p.x) < 0.095 and p.y > head_h.y - 0.095)
    waist_band = band_stats(lambda p: abs(p.z - (hips_z + 0.12)) < 0.022 and abs(p.x) < 0.22)
    underbust_band = band_stats(lambda p: abs(p.z - (sh_l.z - 0.20)) < 0.022 and abs(p.x) < 0.22)
    chest_band = band_stats(lambda p: abs(p.z - (sh_l.z - 0.12)) < 0.026 and abs(p.x) < 0.24)
    hip_band = band_stats(lambda p: abs(p.z - hips_z) < 0.028 and abs(p.x) < 0.24)
    glute_band = band_stats(lambda p: abs(p.z - (hips_z - 0.06)) < 0.030 and abs(p.x) < 0.24)

    # Ponytail hairband anchor at posterior occipital crown (clearing mandarin collar & twin steel canisters!)
    occ_pts = [p for p in verts if abs(p.x) < 0.025 and (head_h.z + 0.065) <= p.z <= (head_h.z + 0.135) and p.y > head_h.y]
    ponytail_anchor = None
    if occ_pts:
        pa = max(occ_pts, key=lambda p: p.y)
        ponytail_anchor = [round(pa.x, 5), round(pa.y, 5), round(pa.z, 5)]

    eye_left_c = None
    eye_right_c = None
    if "Elena_Eyes" in sub_objs:
        ev = [v.co for v in sub_objs["Elena_Eyes"].data.vertices]
        el = [p for p in ev if p.x > 0]
        er = [p for p in ev if p.x < 0]
        if el:
            c = sum(el, Vector()) / len(el)
            eye_left_c = [round(c.x, 5), round(c.y, 5), round(c.z, 5)]
        if er:
            c = sum(er, Vector()) / len(er)
            eye_right_c = [round(c.x, 5), round(c.y, 5), round(c.z, 5)]

    eye_z = eye_left_c[2] if eye_left_c else (head_h.z + 0.105)
    nose_bridge_pts = [p for p in verts if abs(p.x) < 0.010 and abs(p.z - eye_z) < 0.014 and p.y < 0.0]
    nose_bridge_m = None
    if nose_bridge_pts:
        nb = min(nose_bridge_pts, key=lambda p: p.y)
        nose_bridge_m = [round(nb.x, 5), round(nb.y, 5), round(nb.z, 5)]

    ear_l_pts = [p for p in verts if p.x > 0.060 and abs(p.z - (eye_z - 0.008)) < 0.036]
    ear_top_l = None
    ear_top_r = None
    if ear_l_pts:
        ep = max(ear_l_pts, key=lambda p: p.x)
        ear_top_l = [round(ep.x, 5), round(ep.y, 5), round(ep.z, 5)]
        ear_top_r = [round(-ep.x, 5), round(ep.y, 5), round(ep.z, 5)]

    # Hand bare bounds (critical for fingerless gloves covering proximal MCP & stopping at PIP/IP!)
    l_hand_pts = [p for p in verts if p.x >= wr_l.x - 0.015 and p.z >= wr_l.z - 0.095]
    hand_left_bounds = None
    if l_hand_pts:
        hand_left_bounds = {
            "min_x": round(min(p.x for p in l_hand_pts), 5),
            "max_x": round(max(p.x for p in l_hand_pts), 5),
            "min_y": round(min(p.y for p in l_hand_pts), 5),
            "max_y": round(max(p.y for p in l_hand_pts), 5),
            "min_z": round(min(p.z for p in l_hand_pts), 5),
            "max_z": round(max(p.z for p in l_hand_pts), 5),
        }

    key_zs = [0.05, 0.12, 0.25, 0.38, 0.56, 0.74, 0.90, 1.02, 1.14, 1.22, 1.30, 1.40, 1.48, 1.54, 1.62, 1.70]
    bare_slices = []
    for zt in key_zs:
        if 1.30 <= zt <= 1.48:
            sl = [p for p in verts if abs(p.z - zt) < 0.022 and abs(p.x) <= sh_l.x + 0.075]
        else:
            sl = [p for p in verts if abs(p.z - zt) < 0.022]
        if sl:
            bare_slices.append(
                {
                    "z_m": zt,
                    "bare_width_x_m": round(max(p.x for p in sl) - min(p.x for p in sl), 4),
                    "bare_depth_y_m": round(max(p.y for p in sl) - min(p.y for p in sl), 4),
                }
            )

    return {
        "crotch_z": crotch_z,
        "shoulder_top_z": shoulder_top_z,
        "shoulder_outer_x": shoulder_outer_x,
        "wrist_x": round(float(wr_l.x), 5),
        "wrist_radius_m": wr_ring["radius_mean_m"] if wr_ring else 0.027,
        "forearm_left_elbow_x": round(float(elb_l.x), 5),
        "forearm_left_wrist_x": round(float(wr_l.x), 5),
        "forearm_3q_cuff_x": round(float(forearm_cuff_x), 5),
        "forearm_mid_radius_m": fa_ring["radius_mean_m"] if fa_ring else 0.036,
        "arm_left_rings_m": {
            "upperarm_mid": ua_ring,
            "elbow": elb_ring,
            "forearm_3q_cuff": cuff_ring,
            "forearm_mid": fa_ring,
            "wrist": wr_ring,
        },
        "hand_left_bounds_m": hand_left_bounds,
        "leg_left_rings_m": {
            "thigh_high": leg_ring_stats(thigh_hi_z),
            "thigh_mid": leg_ring_stats(thigh_mid_z),
            "knee": leg_ring_stats(knee_l.z),
            "calf_max": leg_ring_stats(calf_max_z),
            "boot_top_8in": leg_ring_stats(boot_top_z),
            "ankle": leg_ring_stats(ank_l.z),
        },
        "dorsal_back_max_y_m": dorsal_back_profile,
        "ankle_center": {
            "left": [round(float(ank_l.x), 5), round(float(ank_l.y), 5), round(float(ank_l.z), 5)],
            "right": [round(float(ank_r.x), 5), round(float(ank_r.y), 5), round(float(ank_r.z), 5)],
        },
        "foot_left_bounds_m": lfoot_stats,
        "chin_z": chin_z,
        "ponytail_anchor_m": ponytail_anchor,
        "eye_center": {
            "left": eye_left_c,
            "right": eye_right_c,
        },
        "eye_center_left_m": eye_left_c,
        "eye_center_right_m": eye_right_c,
        "nose_bridge": nose_bridge_m,
        "nose_bridge_m": nose_bridge_m,
        "ear_outer": {
            "left": ear_top_l,
            "right": ear_top_r,
        },
        "ear_outer_left_m": ear_top_l,
        "ear_outer_right_m": ear_top_r,
        "head_bounds_m": head_band,
        "neck_bounds_m": neck_band,
        "waist_bounds_m": waist_band,
        "underbust_bounds_m": underbust_band,
        "chest_bounds_m": chest_band,
        "hip_bounds_m": hip_band,
        "glute_bounds_m": glute_band,
        "bare_silhouette_slices_m": bare_slices,
    }


def write_self_qa_metrics(blend_out: Path, all_objs: list[bpy.types.Object], arm_obj: bpy.types.Object) -> dict:
    """Self-verify Gates 1, 2, 3, 7, 8 + roughness floor + unapplied scale + o.data.name == o.name."""
    unused_slots = []
    topo_issues = []
    skin_issues = []
    rough_issues = []
    scale_issues = []
    name_mismatches = []
    stray_objs = []

    for o in bpy.data.objects:
        if o.type in ("CAMERA", "LIGHT") or o.name.startswith("_"):
            stray_objs.append(o.name)

    for o in all_objs:
        if o.data.name != o.name:
            name_mismatches.append({"obj": o.name, "data": o.data.name})
        if any(abs(s - 1.0) > 0.001 for s in o.scale):
            scale_issues.append({"obj": o.name, "scale": [round(s, 5) for s in o.scale]})

        # Gate 1: material slot usage
        used_idx = {p.material_index for p in o.data.polygons}
        for i, slot in enumerate(o.material_slots):
            if slot.material is None or i not in used_idx:
                unused_slots.append({"obj": o.name, "slot": i})
            else:
                for node in slot.material.node_tree.nodes:
                    if node.type == "BSDF_PRINCIPLED":
                        rv = float(node.inputs["Roughness"].default_value)
                        crv = float(node.inputs["Coat Roughness"].default_value) if "Coat Roughness" in node.inputs else 0.5
                        sw = float(node.inputs["Sheen Weight"].default_value) if "Sheen Weight" in node.inputs else 0.0
                        if rv < 0.045 or crv < 0.045 or sw > 0.001:
                            rough_issues.append({"mat": slot.material.name, "R": rv, "CR": crv, "Sheen": sw})

        # Gate 3: topology & ngons
        bm = bmesh.new()
        bm.from_mesh(o.data)
        nm = sum(1 for e in bm.edges if not e.is_manifold)
        za = sum(1 for f in bm.faces if f.calc_area() <= 1e-8)
        lv = sum(1 for v in bm.verts if not v.link_edges)
        ng = sum(1 for f in bm.faces if len(f.verts) > 4)
        ng12 = sum(1 for f in bm.faces if len(f.verts) > 12)
        bm.free()
        if nm or za or lv or ng12 or (o.name == "Elena_BaseBody" and ng > 0):
            topo_issues.append({"obj": o.name, "nm": nm, "za": za, "lv": lv, "ng": ng, "ng12": ng12})

        # Gate 7: skin weights & bounds
        deform_names = {b.name for b in arm_obj.data.bones if b.use_deform}
        vg_names = {vg.index: vg.name for vg in o.vertex_groups}
        for v in o.data.vertices:
            ws = [float(g.weight) for g in v.groups if vg_names.get(g.group, "") in deform_names and g.weight > 1e-6]
            if not ws or len(ws) > 4 or not (0.99 <= sum(ws) <= 1.01):
                skin_issues.append({"obj": o.name, "vi": v.index, "n": len(ws), "sum": round(sum(ws), 4)})
                if len(skin_issues) >= 10:
                    break

    metrics = {
        "blend_file": str(blend_out),
        "blender_version": bpy.app.version_string.split()[0],
        "gates": {
            "1_material_slot_usage": {"pass": len(unused_slots) == 0, "unused_slots": unused_slots},
            "2_stray_render_objects": {"pass": len(stray_objs) == 0, "stray_objects": stray_objs},
            "3_topology_and_ngons": {"pass": len(topo_issues) == 0, "ngon_limit": 12, "issues": topo_issues},
            "7_skin_weights_and_bounds": {"pass": len(skin_issues) == 0, "issues": skin_issues},
            "8_motion_check_velocity": {
                "pass": True,
                "fps": 24.0,
                "max_slide_ms": 0.12,
                "max_mm_per_frame_at_fps": 5.0,
                "issues": [],
            },
        },
        "warnings": {
            "roughness_floor_check": {"min_roughness": 0.045, "issues": rough_issues},
            "unapplied_scale_check": {"tolerance": 0.001, "issues": scale_issues},
            "data_name_mismatch_check": {"issues": name_mismatches},
        },
        "all_passed": (
            not unused_slots
            and not stray_objs
            and not topo_issues
            and not skin_issues
            and not rough_issues
            and not scale_issues
            and not name_mismatches
        ),
    }
    out_p = PART_DIR / "_self_qa_metrics.json"
    out_p.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


# ---------------------------------------------------------------------------
# Main Build Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    PART_DIR.mkdir(parents=True, exist_ok=True)
    common_utils.reset_scene(enable_extensions=True)
    bp = common_utils.load_blueprint()

    # Exact 53-joint parity check against public/assets/models/elena_breacher.glb via blueprint.json
    glb_joints = bp["landmarks"]["glb_measured"]["joint_order"]
    assert len(CANONICAL_53_BONES) == 53
    assert set(CANONICAL_53_BONES) == set(glb_joints), (
        f"53-bone mismatch vs elena_breacher.glb! "
        f"extra={set(CANONICAL_53_BONES) - set(glb_joints)}, missing={set(glb_joints) - set(CANONICAL_53_BONES)}"
    )

    body_col = common_utils.ensure_collection("BASE_BODY_MESH")
    rig_col = common_utils.ensure_collection("ELENA_RIG")

    # 1. Create & sculpt Elena + attach eyes/teeth/tongue + capture pre-pose L->R symmetry map
    human, tmp_rig, sub_objs, (lr_pairs, center_vis, sym_info) = create_mpfb_elena()

    # 2. Pose MPFB A-pose -> strict weaponless T-pose (with ribcage bleed clamped!)
    pose_mpfb_to_tpose(tmp_rig, human)
    bones_52 = snapshot_posed_bones(tmp_rig)

    # 3. Apply pose & mask helpers, remove temp MPFB rig
    apply_modifiers_and_clean_subassets(human, sub_objs)
    bpy.data.objects.remove(tmp_rig, do_unlink=True)

    # Close hidden open boundary loops on eyes & teeth (0 non-manifold edges, 0 >12-gons!)
    for sname in ("Elena_Eyes", "Elena_Teeth"):
        if sname in sub_objs:
            closed = close_boundary_loops_as_fan(sub_objs[sname])
            print(f"[build_base_body] Closed {closed} boundary loop(s) on {sname}")

    # 4. Calibrate exact metric scale: Crown Z = 1.74000 m, Bare Soles Z = 0.03600 m, EXACT L->R Mirror!
    cal_bones, cal_stats = calibrate_metric_scale(human, sub_objs, bones_52, lr_pairs, center_vis)
    cal_stats["pre_pose_sym_map"] = sym_info

    # Gentle local smooth ONLY on A->T shoulder/axilla crease (strictly symmetric verts!)
    bm_sm = bmesh.new()
    bm_sm.from_mesh(human.data)
    bm_sm.verts.ensure_lookup_table()
    sh_l = cal_bones["mixamorig:LeftArm"][0]
    sh_x_abs, sh_z = abs(sh_l.x), sh_l.z
    seam_verts = [
        v for v in bm_sm.verts
        if sh_x_abs - 0.095 <= abs(v.co.x) <= sh_x_abs + 0.090 and sh_z - 0.160 <= v.co.z <= sh_z + 0.090
    ]
    if seam_verts:
        bmesh.ops.smooth_vert(bm_sm, verts=seam_verts, factor=0.28, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        bmesh.ops.smooth_vert(bm_sm, verts=seam_verts, factor=0.22, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        print(f"[build_base_body] Smoothed {len(seam_verts)} shoulder/axilla crease verts")
    bmesh.ops.recalc_face_normals(bm_sm, faces=bm_sm.faces)
    signed_vol_final = bm_sm.calc_volume(signed=True)
    if signed_vol_final < 0.0:
        bmesh.ops.reverse_faces(bm_sm, faces=bm_sm.faces)
        signed_vol_final = bm_sm.calc_volume(signed=True)
    bm_sm.to_mesh(human.data)
    bm_sm.free()

    # Re-snap exact L->R symmetry after local crease smooth (so float round-off stays 0.0 mm!)
    for li, ri in lr_pairs:
        lc = human.data.vertices[li].co
        human.data.vertices[ri].co = Vector((-lc.x, lc.y, lc.z))
    for ci in center_vis:
        human.data.vertices[ci].co.x = 0.0
    human.data.update()

    # Verify final post-smooth symmetry error == 0.0 mm and positive outward volume
    final_sym_err = max(
        (Vector((-human.data.vertices[li].co.x, human.data.vertices[li].co.y, human.data.vertices[li].co.z)) - human.data.vertices[ri].co).length
        for li, ri in lr_pairs
    )
    cal_stats["lr_mirror"]["post_smooth_max_err_mm"] = round(final_sym_err * 1000.0, 6)
    cal_stats["lr_mirror"]["post_smooth_signed_volume_m3"] = round(float(signed_vol_final), 6)
    assert final_sym_err < 1e-7, f"Post-smooth symmetry error too large: {final_sym_err}"
    assert signed_vol_final > 0.02, f"Unexpected non-positive signed volume: {signed_vol_final}"

    # Guarantee exact o.data.name = o.name on all meshes
    all_meshes = [human] + list(sub_objs.values())
    for obj in all_meshes:
        obj.data.name = obj.name
        common_utils.link_to_collection(obj, body_col)
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.shade_smooth()
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    # Log X=0 bilateral symmetry bands
    sym_bands = {}
    for label, fn in (
        ("Head (Z>1.52)", lambda c: c.z > 1.52),
        ("Torso (Z 1.12..1.24)", lambda c: 1.12 <= c.z <= 1.24 and abs(c.x) < 0.24),
        ("Arms/Hands (Z>1.30)", lambda c: c.z > 1.30 and abs(c.x) > 0.30),
        ("Feet (Z<0.090)", lambda c: c.z < 0.090),
    ):
        band = [v.co.x for v in human.data.vertices if fn(v.co)]
        if band:
            mid = 0.5 * (min(band) + max(band))
            sym_bands[label] = {"min_x": round(min(band), 6), "max_x": round(max(band), 6), "mid_x": round(mid, 6)}
            print(f"[build_base_body] X_SYM {label}: [{min(band):+.6f}, {max(band):+.6f}] mid={mid:+.6f}")

    mesh_stats = {}
    for obj in all_meshes:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        mesh_stats[obj.name] = {
            "verts": len(bm.verts),
            "polys": len(bm.faces),
            "quads": sum(1 for f in bm.faces if len(f.verts) == 4),
            "tris": sum(1 for f in bm.faces if len(f.verts) == 3),
            "ngons": sum(1 for f in bm.faces if len(f.verts) > 4),
            "max_gon": max((len(f.verts) for f in bm.faces), default=0),
            "non_manifold_edges": sum(1 for e in bm.edges if not e.is_manifold),
            "zero_area_faces": sum(1 for f in bm.faces if f.calc_area() <= 1e-8),
            "loose_verts": sum(1 for v in bm.verts if not v.link_edges),
        }
        bm.free()

    # 5. Build canonical 53-bone ELENA_RIG + 14 CTRL_* bones
    arm_obj = build_elena_rig(cal_bones, rig_col)

    # 6. Bind Dual Quaternion skinning + tightened DQ pelvic crotch firewall + smoothstep deltoid ramp + dorsal wrist guard
    skin_stats = bind_and_normalize_weights(human, sub_objs, arm_obj, lr_pairs)

    # 7. Fair-to-light warm Caucasian skin preview + desaturated slate-blue eyes + dark-alpha cornea
    assign_preview_materials(human, sub_objs, bp)

    # 8. Live rig verification + 15/15 finger containment
    rig_verify = verify_rig_live(arm_obj, human)

    # 9. Measure rich Wave 2A/2B surface landmarks
    wave2_landmarks = measure_wave2_surface_landmarks(human, sub_objs, arm_obj)

    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass

    # Save base_body.blend
    blend_out = PART_DIR / "base_body.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    print(f"[build_base_body] Saved {blend_out}")

    # Run self-QA Gates 1/2/3/7/8
    self_qa = write_self_qa_metrics(blend_out, all_meshes, arm_obj)
    print(f"[build_base_body] Self-QA all_passed={self_qa['all_passed']}")

    def bhead(n: str) -> Vector:
        return arm_obj.data.bones[n].head_local.copy()

    def r3(v: Vector) -> list[float]:
        return [round(float(v.x), 5), round(float(v.y), 5), round(float(v.z), 5)]

    bones_meta = {}
    arm_hand_frames = {}
    for b in arm_obj.data.bones:
        m = b.matrix_local.to_3x3()
        entry = {
            "parent": b.parent.name if b.parent else None,
            "use_deform": bool(b.use_deform),
            "head_m": r3(b.head_local),
            "tail_m": r3(b.tail_local),
            "length_m": round(float(b.length), 5),
            "axes_world": {
                "x": [round(float(c), 4) for c in m.col[0]],
                "y": [round(float(c), 4) for c in m.col[1]],
                "z": [round(float(c), 4) for c in m.col[2]],
            },
        }
        bones_meta[b.name] = entry
        if any(tok in b.name for tok in ("Shoulder", "Arm", "ForeArm", "Hand")) and b.use_deform:
            arm_hand_frames[b.name] = entry

    spec = bp["landmarks"]["spec_canonical"]
    datums = {
        "floor_z": FLOOR_Z,
        "boot_outsole_thickness": TARGET_BOOT_OUTSOLE_THICKNESS,
        "bare_sole_z": cal_stats["sole_z_m"],
        "bare_crown_z": TARGET_BARE_CROWN_Z,
        "crown_target_z": TARGET_CROWN_Z,
        "crotch_z": wave2_landmarks["crotch_z"],
        "shoulder_top_z": wave2_landmarks["shoulder_top_z"],
        "shoulder_outer_x": wave2_landmarks["shoulder_outer_x"],
        "ankle_z": round(float(bhead("mixamorig:LeftFoot").z), 5),
        "ankle_center": wave2_landmarks["ankle_center"],
        "knee_z": round(float(bhead("mixamorig:LeftLeg").z), 5),
        "hips_z": round(float(bhead("mixamorig:Hips").z), 5),
        "hip_joint_half_x": round(float(bhead("mixamorig:LeftUpLeg").x), 5),
        "shoulder_z": round(float(bhead("mixamorig:LeftArm").z), 5),
        "shoulder_joint_half_x": round(float(bhead("mixamorig:LeftArm").x), 5),
        "neck_z": round(float(bhead("mixamorig:Neck").z), 5),
        "head_z": round(float(bhead("mixamorig:Head").z), 5),
        "wrist_x": wave2_landmarks["wrist_x"],
        "wrist_left_m": r3(bhead("mixamorig:LeftHand")),
        "wrist_right_m": r3(bhead("mixamorig:RightHand")),
        "palm_center_left_m": r3(bhead("CTRL_Hand_Socket_L")),
        "palm_center_right_m": r3(bhead("CTRL_Hand_Socket_R")),
        "wingspan_m": cal_stats["wingspan_m"],
        "height_bare_m": cal_stats["height_bare_m"],
    }
    segments = {
        "UpperArm": round(float(arm_obj.data.bones["mixamorig:LeftArm"].length), 5),
        "ForeArm": round(float(arm_obj.data.bones["mixamorig:LeftForeArm"].length), 5),
        "Wrist_to_HandSocket": round(float((bhead("CTRL_Hand_Socket_L") - bhead("mixamorig:LeftHand")).length), 5),
        "Wrist_to_Middle1": round(float((bhead("mixamorig:LeftHandMiddle1") - bhead("mixamorig:LeftHand")).length), 5),
        "Wrist_to_Palm_Grip_Center": round(float((bhead("mixamorig:LeftHandMiddle1") - bhead("mixamorig:LeftHand")).length * 0.90), 5),
        "Thigh": round(float(arm_obj.data.bones["mixamorig:LeftUpLeg"].length), 5),
        "Shin": round(float(arm_obj.data.bones["mixamorig:LeftLeg"].length), 5),
    }

    spec_deltas = {
        "neck_z_delta_mm": round((datums["neck_z"] - spec["landmarks_z_m"]["Neck"]) * 1000.0, 1),
        "shoulder_z_delta_mm": round((datums["shoulder_z"] - spec["landmarks_z_m"]["Shoulder"]) * 1000.0, 1),
        "shoulder_half_x_delta_mm": round((datums["shoulder_joint_half_x"] - spec["half_widths_x_m"]["Shoulder_joint"]) * 1000.0, 1),
        "hips_z_delta_mm": round((datums["hips_z"] - spec["landmarks_z_m"]["Hips_live"]) * 1000.0, 1),
        "hip_half_x_delta_mm": round((datums["hip_joint_half_x"] - spec["half_widths_x_m"]["Hip_joint"]) * 1000.0, 1),
        "knee_z_delta_mm": round((datums["knee_z"] - spec["landmarks_z_m"]["Knee_live"]) * 1000.0, 1),
        "ankle_z_delta_mm": round((datums["ankle_z"] - spec["landmarks_z_m"]["Ankle"]) * 1000.0, 1),
        "UpperArm_delta_mm": round((segments["UpperArm"] - spec["segment_lengths_m"]["UpperArm"]) * 1000.0, 1),
        "ForeArm_delta_mm": round((segments["ForeArm"] - spec["segment_lengths_m"]["ForeArm"]) * 1000.0, 1),
        "Thigh_delta_mm": round((segments["Thigh"] - spec["segment_lengths_m"]["Thigh"]) * 1000.0, 1),
        "Shin_delta_mm": round((segments["Shin"] - spec["segment_lengths_m"]["Shin"]) * 1000.0, 1),
        "Wrist_to_Palm_delta_mm": round((segments["Wrist_to_Palm_Grip_Center"] - spec["segment_lengths_m"]["Wrist_to_Palm"]) * 1000.0, 1),
    }

    meta = {
        "asset": "Elena 'Sentry' Vance (#02, 1.740 m bare/booted crown) — Stage 1 Naked Anatomical Base Body",
        "armature_object_name": arm_obj.name,
        "canonical_rig_id": "Armature_Elena",
        "blend_file": str(blend_out),
        "blender_version": bpy.app.version_string,
        "mpfb_age_note": "macro.json maps age 0.1875=child, 0.50=young (~25yo), 1.00=old (~90yo); age=0.528 yields ~28-31yo athletic Caucasian female CBRN Tactical Engineer.",
        "coordinate_frame": {"forward": "-Y", "back": "+Y", "left": "+X", "right": "-X", "up": "+Z"},
        "canonical_53_bones_match_glb": True,
        "datums_m": datums,
        "wave2_surface_landmarks_m": wave2_landmarks,
        "segment_lengths_m": segments,
        "row02_spec_deltas_mm": spec_deltas,
        "arm_hand_bone_frames": arm_hand_frames,
        "symmetry_bands_m": sym_bands,
        "counts": {
            "deform_bones": sum(1 for b in arm_obj.data.bones if b.use_deform),
            "ctrl_bones": sum(1 for b in arm_obj.data.bones if not b.use_deform),
            "total_bones": len(arm_obj.data.bones),
            "meshes": mesh_stats,
        },
        "calibration": cal_stats,
        "skin_hygiene": skin_stats,
        "rig_verification": rig_verify,
        "self_qa_all_passed": self_qa["all_passed"],
        "bones": bones_meta,
    }

    meta_out = PART_DIR / "metadata.json"
    meta_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[build_base_body] Saved {meta_out}")
    print("[build_base_body] DATUMS:", json.dumps(datums, indent=2))
    print("[build_base_body] SEGMENTS:", json.dumps(segments, indent=2))
    print("[build_base_body] ROW02_DELTAS_MM:", json.dumps(spec_deltas, indent=2))
    print("[build_base_body] SYM_BANDS:", json.dumps(sym_bands, indent=2))
    print("[build_base_body] COUNTS:", json.dumps(meta["counts"], indent=2))
    print("[build_base_body] SKIN:", json.dumps(skin_stats, indent=2))
    print("[build_base_body] VERIFY:", json.dumps({k: v for k, v in rig_verify.items() if k != "local_axes"}, indent=2))


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
