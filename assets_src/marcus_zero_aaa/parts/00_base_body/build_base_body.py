"""Wave 1 Stage 1 Generator: Sgt. Marcus 'Zero' Cole — Naked Anatomical Base Body & Canonical 53-Bone Mixamo Rig.

Produces inside assets_src/marcus_zero_aaa/parts/00_base_body/:
  - base_body.blend   (Collections: BASE_BODY_MESH, MARCUS_RIG; zero stray objects/lights/cameras)
  - metadata.json     (Exact calibrated bone transforms, anatomical datums, finger centers, counts)

Blender 5.3.1 Hard Laws honored:
  - Uses bl_ext.user_default.mpfb (hm08 quad mesh 13,380 verts / 13,378 quads + high-poly eyes, teeth, tongue).
  - Zero removed 4.x APIs (no scene.use_nodes, BLENDER_EEVEE_NEXT, action.fcurves, use_auto_smooth, FAST boolean).
  - Canonical 53-bone Mixamo deform skeleton (exact names matching marcus_meshy_swat.glb, incl. mixamorig:HeadTop_End)
    + 14 non-deforming CTRL_* control bones (cycle-free IK/CopyRot constraints).
  - Exact bone local axes per docs/pose_bone_specs/00_Master_Rig_Standards_Foot_Hand_6Heroes.md §2.
  - Dual Quaternion skinning (use_deform_preserve_volume = True), <= 4 weights/vert, normalized [0.99..1.01],
    and DQ pelvic crotch firewall.
  - Roughness >= 0.045 on every material.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/marcus_zero_aaa/parts/00_base_body/build_base_body.py
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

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
# Canonical Target Constants (docs/pose_bone_specs/00_Master_Rig_Standards)
# ---------------------------------------------------------------------------
TARGET_BARE_CROWN_Z = 1.850
TARGET_BOOT_OUTSOLE_THICKNESS = 0.032
TARGET_SOLE_Z = TARGET_BOOT_OUTSOLE_THICKNESS  # 0.032 m flat bare soles -> boots sit at 0.000 m
FLOOR_Z = 0.000

FINGER_NAMES = ("Index", "Middle", "Ring", "Pinky", "Thumb")
# Gentle horizontal T-pose finger splay angles in XY plane (degrees from pure +/-X outward; negative = forward -Y)
FINGER_SPREAD_DEG = {
    "Index": -9.0,
    "Middle": -1.5,
    "Ring": 5.5,
    "Pinky": 13.5,
    "Thumb": -46.0,
}

# Canonical 53-bone exact names (matches public/assets/models/marcus_meshy_swat.glb)
CANONICAL_53_BONES = [
    "mixamorig:Hips",
    "mixamorig:Spine",
    "mixamorig:Spine1",
    "mixamorig:Spine2",
    "mixamorig:Neck",
    "mixamorig:Head",
    "mixamorig:HeadTop_End",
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
    "mixamorig:LeftHandRing1",
    "mixamorig:LeftHandRing2",
    "mixamorig:LeftHandRing3",
    "mixamorig:LeftHandPinky1",
    "mixamorig:LeftHandPinky2",
    "mixamorig:LeftHandPinky3",
    "mixamorig:LeftHandThumb1",
    "mixamorig:LeftHandThumb2",
    "mixamorig:LeftHandThumb3",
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
    "mixamorig:RightHandRing1",
    "mixamorig:RightHandRing2",
    "mixamorig:RightHandRing3",
    "mixamorig:RightHandPinky1",
    "mixamorig:RightHandPinky2",
    "mixamorig:RightHandPinky3",
    "mixamorig:RightHandThumb1",
    "mixamorig:RightHandThumb2",
    "mixamorig:RightHandThumb3",
    "mixamorig:LeftUpLeg",
    "mixamorig:LeftLeg",
    "mixamorig:LeftFoot",
    "mixamorig:LeftToeBase",
    "mixamorig:RightUpLeg",
    "mixamorig:RightLeg",
    "mixamorig:RightFoot",
    "mixamorig:RightToeBase",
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


# ---------------------------------------------------------------------------
# Step 1: Create & Sculpt Marcus MPFB Base Human + Sub-Assets
# ---------------------------------------------------------------------------

def create_mpfb_marcus() -> tuple[bpy.types.Object, bpy.types.Object, dict[str, bpy.types.Object]]:
    macro = TargetService.get_default_macro_info_dict()
    # ~38yo athletic/muscular SWAT male, Caucasian/Mediterranean build (balanced proportions -> hits 00_Master_Rig_Standards)
    macro.update(
        {
            "gender": 1.0,
            "age": 0.56,
            "muscle": 0.62,
            "weight": 0.48,
            "height": 0.58,
            "proportions": 0.30,
            "cupsize": 0.0,
            "firmness": 0.45,
            "race": {"caucasian": 0.94, "african": 0.06, "asian": 0.0},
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
    human.name = "Marcus_BaseBody"
    human.data.name = "Marcus_BaseBody_Mesh"

    # Sculpt Marcus athletic SWAT silhouette + canonical segment lengths + rugged jawline/brow/alert eyes matching refs/*.jpg
    sculpt_targets = [
        # Torso: athletic V-taper, taut smooth pectorals (no under-pec pinch crease)
        ("torso/measure-shoulder-dist-incr.target.gz", 0.02),
        ("torso/torso-muscle-pectoral-incr.target.gz", 0.06),
        ("torso/measure-waist-circ-decr.target.gz", 0.14),
        ("stomach/stomach-tone-incr.target.gz", 0.34),
        # Strong neck / traps (visible trap slope matching refs/front.jpg)
        ("neck/measure-neck-circ-incr.target.gz", 0.28),
        ("neck/neck-scale-horiz-incr.target.gz", 0.12),
        ("neck/neck-scale-depth-incr.target.gz", 0.08),
        ("neck/neck-scale-vert-incr.target.gz", 0.16),
        # Canonical arm/leg segment lengths + muscular deltoids, forearms, thighs & calves
        ("arms/l-upperarm-shoulder-muscle-incr.target.gz", 0.26),
        ("arms/r-upperarm-shoulder-muscle-incr.target.gz", 0.26),
        ("arms/l-upperarm-muscle-incr.target.gz", 0.28),
        ("arms/r-upperarm-muscle-incr.target.gz", 0.28),
        ("arms/l-lowerarm-muscle-incr.target.gz", 0.32),
        ("arms/r-lowerarm-muscle-incr.target.gz", 0.32),
        ("arms/measure-upperarm-length-incr.target.gz", 0.02),
        # Hands: proportional ~18.0 cm hands (hits canonical wingspan ~1.856 m!)
        ("hands/l-hand-scale-decr.target.gz", 0.36),
        ("hands/r-hand-scale-decr.target.gz", 0.36),
        ("hands/l-hand-fingers-length-decr.target.gz", 0.16),
        ("hands/r-hand-fingers-length-decr.target.gz", 0.16),
        ("hands/l-hand-fingers-distance-incr.target.gz", 0.22),
        ("hands/r-hand-fingers-distance-incr.target.gz", 0.22),
        # Legs: trim shins/thighs toward canonical 0.432m / 0.405m & knee Z=0.532m / hips Z=0.998m
        ("legs/l-upperleg-muscle-incr.target.gz", 0.26),
        ("legs/r-upperleg-muscle-incr.target.gz", 0.26),
        ("legs/l-lowerleg-muscle-incr.target.gz", 0.22),
        ("legs/r-lowerleg-muscle-incr.target.gz", 0.22),
        ("legs/measure-upperleg-height-decr.target.gz", 0.36),
        ("legs/measure-lowerleg-height-decr.target.gz", 0.56),
        ("feet/l-foot-scale-vert-incr.target.gz", 0.22),
        ("feet/r-foot-scale-vert-incr.target.gz", 0.22),
        # Head size + rugged firm jawline, cheekbones, brow, nose & focused wide-open alert eyes matching refs/front.jpg
        ("head/head-scale-vert-incr.target.gz", 0.10),
        ("head/head-scale-horiz-incr.target.gz", 0.08),
        ("head/head-rectangular.target.gz", 0.16),
        ("chin/chin-width-incr.target.gz", 0.28),
        ("chin/chin-bones-incr.target.gz", 0.34),
        ("chin/chin-prominent-incr.target.gz", 0.20),
        ("chin/chin-height-incr.target.gz", 0.10),
        ("cheek/l-cheek-bones-incr.target.gz", 0.18),
        ("cheek/r-cheek-bones-incr.target.gz", 0.18),
        ("nose/nose-curve-convex.target.gz", 0.16),
        ("nose/nose-scale-vert-incr.target.gz", 0.10),
        ("forehead/forehead-trans-forward.target.gz", 0.14),
        ("eyes/l-eye-height1-incr.target.gz", 0.14),
        ("eyes/r-eye-height1-incr.target.gz", 0.14),
        ("eyes/l-eye-height2-incr.target.gz", 0.18),
        ("eyes/r-eye-height2-incr.target.gz", 0.18),
        ("eyes/l-eye-height3-incr.target.gz", 0.14),
        ("eyes/r-eye-height3-incr.target.gz", 0.14),
        ("eyes/l-eye-scale-incr.target.gz", 0.06),
        ("eyes/r-eye-scale-incr.target.gz", 0.06),
    ]
    for rel, w in sculpt_targets:
        load_target_safe(human, rel, w)

    # Bake targets into base mesh before rigging so helper/joint-cube refs match sculpted anatomy
    TargetService.bake_targets(human)
    rig = HumanService.add_builtin_rig(human, "mixamo", import_weights=True)
    rig.name = "_TMP_MPFB_RIG"

    # Enable Dual Quaternion skinning right away for smooth A->T pose deformation
    for m in human.modifiers:
        if m.type == "ARMATURE":
            m.use_deform_preserve_volume = True

    # Attach high-poly eyes, teeth base, tongue01 (sub-objects for Wave 2 head-face-neck)
    sub_objs: dict[str, bpy.types.Object] = {}
    asset_specs = [
        ("eyes", "high-poly", "Marcus_Eyes"),
        ("teeth", "base", "Marcus_Teeth"),
        ("tongue", "tongue01", "Marcus_Tongue"),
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
            obj.data.name = f"{nice_name}_Mesh"
            for m in obj.modifiers:
                if m.type == "ARMATURE":
                    m.use_deform_preserve_volume = True
            sub_objs[nice_name] = obj
            print(f"[build_base_body] Attached {nice_name} ({len(obj.data.vertices)}v / {len(obj.data.polygons)}p)")
        else:
            print(f"[build_base_body] WARN: MPFB asset not found for {kind}:{key_sub}")

    return human, rig, sub_objs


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

    axis = Vector((sign_x, 0.0, 0.0))  # outward along arm
    p_idx = rig.matrix_world @ rig.pose.bones[idx_name].head
    p_pnk = rig.matrix_world @ rig.pose.bones[pnk_name].head
    # Vector across palm from Pinky knuckle to Index knuckle should point forward (-Y)
    across = (p_idx - p_pnk)
    across.x = 0.0
    if across.length < 1e-5:
        return
    across.normalize()
    target_across = Vector((0.0, -1.0, 0.0))
    # Signed angle around world +X/+axis
    cross = across.cross(target_across)
    ang = math.atan2(cross.dot(axis), max(-1.0, min(1.0, across.dot(target_across))))

    # Split pronation twist smoothly: 70% forearm, 30% hand (anatomical radius/ulna roll!)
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
    """Remove MPFB LeftArm/RightArm weight bleed strictly from lateral ribcage/lat verts BEFORE A->T pose lift.

    Uses exact 3D distance `d_arm` from vertex to the upper-arm bone segment so NO bicep/tricep/deltoid vertex
    (d_arm <= 0.068 m) is ever stripped, while stray ribcage/lat vertices (d_arm >= 0.084 m, inward of shoulder)
    transfer cleanly to Spine2/Spine1 — eliminating both bat-wings AND detached arms.
    """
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
            if v.co.x * sx <= 0.04:
                continue
            x_abs = abs(v.co.x)
            # Strict spatial bounds: strictly inward of shoulder joint and below shoulder top
            if x_abs >= sh_x_abs + 0.015 or v.co.z >= sh_z + 0.005 or v.co.z <= sh_z - 0.34:
                continue
            # Exact distance to upper-arm bone segment (MPFB upper arm radius ~0.042..0.062 m; ribcage >= 0.084 m)
            t = max(0.0, min(1.0, (v.co - a_pos).dot(ab) / ab_len2))
            d_arm = (v.co - (a_pos + ab * t)).length
            if d_arm <= 0.068:
                continue  # 100% pure arm/deltoid/bicep/tricep vertex — DO NOT TOUCH!

            far_from_arm = smoothstep(d_arm, 0.068, 0.098)
            in_torso = 1.0 - smoothstep(x_abs, sh_x_abs - 0.025, sh_x_abs + 0.012)
            below_sh = 1.0 - smoothstep(v.co.z, sh_z - 0.14, sh_z - 0.03)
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
            sp2_frac = smoothstep(v.co.z, sh_z - 0.24, sh_z - 0.08)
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
    """Pose MPFB human from relaxed A-pose into strict weaponless T-pose matching refs/front.jpg."""
    clamped = clamp_ribcage_arm_bleed(human, rig)
    print(f"[build_base_body] Clamped ribcage LeftArm/RightArm weight bleed on {clamped} verts")

    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.pose.transforms_clear()
    bpy.context.view_layer.update()

    # Keep head upright and spine neutral-centered
    for side in ("Left", "Right"):
        sx = 1.0 if side == "Left" else -1.0

        # 1. Straighten legs with slight hip-width stance matching front.jpg (ankles ~±0.165 m)
        thigh_dir = Vector((sx * 0.030, -0.008, -0.46)).normalized()
        _aim_pose_bone_world(rig, f"mixamorig:{side}UpLeg", thigh_dir)

        shin_dir = Vector((sx * 0.022, 0.008, -0.45)).normalized()
        _aim_pose_bone_world(rig, f"mixamorig:{side}Leg", shin_dir)

        # Flat foot parallel to ground with ~4 deg toe-out
        toe_yaw = math.radians(4.0 * sx)
        fwd_toe = Vector((math.sin(toe_yaw), -math.cos(toe_yaw), 0.0))
        foot_pb = rig.pose.bones[f"mixamorig:{side}Foot"]
        cur_foot_dir = ((rig.matrix_world @ foot_pb.tail) - (rig.matrix_world @ foot_pb.head)).normalized()
        foot_len_xy = math.hypot(cur_foot_dir.x, cur_foot_dir.y)
        tgt_foot_dir = (fwd_toe * foot_len_xy + Vector((0.0, 0.0, cur_foot_dir.z))).normalized()
        _aim_pose_bone_world(rig, f"mixamorig:{side}Foot", tgt_foot_dir)
        _aim_pose_bone_world(rig, f"mixamorig:{side}ToeBase", fwd_toe)

        # 2. Natural anatomical clavicle slope (gently downward ~ -12 deg, NOT shrugged up!)
        #    + straight horizontal arm along +/-X (strict T-pose matching refs/front.jpg)
        sh_pb = rig.pose.bones[f"mixamorig:{side}Shoulder"]
        sh_dir_cur = ((rig.matrix_world @ sh_pb.tail) - (rig.matrix_world @ sh_pb.head)).normalized()
        sh_dir_tgt = Vector((sx * 0.975, sh_dir_cur.y * 0.12, -0.220)).normalized()
        _aim_pose_bone_world(rig, f"mixamorig:{side}Shoulder", sh_dir_tgt)

        arm_dir = Vector((sx, 0.0, 0.0))
        _aim_pose_bone_world(rig, f"mixamorig:{side}Arm", arm_dir)
        _aim_pose_bone_world(rig, f"mixamorig:{side}ForeArm", arm_dir)
        _aim_pose_bone_world(rig, f"mixamorig:{side}Hand", Vector((sx, 0.0, -0.04)).normalized())

        # Twist forearm + hand so palm faces DOWN (-Z) and thumb points FORWARD (-Y)
        _twist_hand_palm_down(rig, side)
        _aim_pose_bone_world(rig, f"mixamorig:{side}Hand", Vector((sx, 0.0, -0.04)).normalized())

        # 3. Straighten & cleanly separate all 5 fingers (palm flat, tiny relaxed droop)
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
# Step 3: Bake Pose, Mask Helpers, Calibrate Metric Scale & Close Open Loops
# ---------------------------------------------------------------------------

def snapshot_posed_bones(rig: bpy.types.Object) -> dict[str, tuple[Vector, Vector]]:
    """Capture world-space (head, tail) of all 52 posed MPFB Mixamo bones before removing temp rig."""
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
    """Apply Armature + Hide helpers Mask cleanly, leaving watertight 100% quad hm08 body."""
    all_meshes = [human] + list(sub_objs.values())
    for obj in all_meshes:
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
        # Walk connected boundary loop
        loop_edges = []
        loop_verts = []
        cur_e = e
        cur_v = e.verts[0]
        start_v = cur_v
        guard = 0
        while guard < max_loop_len + 5:
            guard += 1
            visited_edges.add(cur_e.index)
            loop_edges.append(cur_e)
            loop_verts.append(cur_v)
            nxt_v = cur_e.other_vert(cur_v)
            if nxt_v == start_v:
                break
            cands = [le for le in nxt_v.link_edges if le.is_boundary and le.index not in visited_edges]
            if not cands:
                break
            cur_e = cands[0]
            cur_v = nxt_v

        if len(loop_verts) >= 3 and len(loop_verts) <= max_loop_len:
            if len(loop_verts) == 3:
                try:
                    bm.faces.new(loop_verts)
                    closed_loops += 1
                except ValueError:
                    pass
            elif len(loop_verts) == 4:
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


def calibrate_metric_scale(
    human: bpy.types.Object,
    sub_objs: dict[str, bpy.types.Object],
    bones_52: dict[str, tuple[Vector, Vector]],
) -> tuple[dict[str, tuple[Vector, Vector]], dict]:
    """Scale & shift so bare soles sit exactly at Z = 0.032 m and bare crown at Z = 1.850 m, X symmetric."""
    xs = [v.co.x for v in human.data.vertices]
    ys = [v.co.y for v in human.data.vertices]
    zs = [v.co.z for v in human.data.vertices]
    min_z, max_z = min(zs), max(zs)
    # Center strictly on torso/head bilateral symmetry midline (eliminates fingertip asymmetry drift!)
    head_xs = [v.co.x for v in human.data.vertices if v.co.z > min_z + 0.85 * (max_z - min_z) and abs(v.co.x) < 0.14]
    mid_x = 0.5 * (min(head_xs) + max(head_xs)) if head_xs else 0.5 * (min(xs) + max(xs))
    # Align foot ankle-to-hip line near Y=0.012 matching blueprint/GLB frame
    raw_hips_y = bones_52["mixamorig:Hips"][0].y
    shift_y = 0.012 - raw_hips_y

    target_h = TARGET_BARE_CROWN_Z - TARGET_SOLE_Z  # 1.818 m
    scale_f = target_h / max(1e-6, (max_z - min_z))

    def xform(p: Vector) -> Vector:
        return Vector(
            (
                (p.x - mid_x) * scale_f,
                (p.y + shift_y) * scale_f,
                TARGET_SOLE_Z + (p.z - min_z) * scale_f,
            )
        )

    for obj in [human] + list(sub_objs.values()):
        for v in obj.data.vertices:
            v.co = xform(v.co)
        obj.data.update()

    # Exact symmetry Enforcement on bone positions (average L/R mirror)
    cal_bones: dict[str, tuple[Vector, Vector]] = {}
    for bn, (h, t) in bones_52.items():
        cal_bones[bn] = (xform(h), xform(t))

    # Snap flat toes cleanly to exact sole plane offset (approx +0.014 m above sole_z -> 0.046 m)
    # and enforce exact bilateral symmetry on Left/Right bone pairs
    for bn in list(cal_bones.keys()):
        if "Left" in bn:
            rbn = bn.replace("Left", "Right")
            if rbn in cal_bones:
                lh, lt = cal_bones[bn]
                rh, rt = cal_bones[rbn]
                ah = Vector((0.5 * (lh.x - rh.x), 0.5 * (lh.y + rh.y), 0.5 * (lh.z + rh.z)))
                at = Vector((0.5 * (lt.x - rt.x), 0.5 * (lt.y + rt.y), 0.5 * (lt.z + rt.z)))
                cal_bones[bn] = (ah, at)
                cal_bones[rbn] = (Vector((-ah.x, ah.y, ah.z)), Vector((-at.x, at.y, at.z)))
        elif bn in ("mixamorig:Hips", "mixamorig:Spine", "mixamorig:Spine1", "mixamorig:Spine2", "mixamorig:Neck", "mixamorig:Head"):
            h, t = cal_bones[bn]
            cal_bones[bn] = (Vector((0.0, h.y, h.z)), Vector((0.0, t.y, t.z)))

    # Recenter every finger bone inside actual sculpted finger mesh volume
    finger_centers_log = recenter_finger_bones_in_mesh(human, cal_bones)

    # Recompute exact bbox after calibration
    xs2 = [v.co.x for v in human.data.vertices]
    ys2 = [v.co.y for v in human.data.vertices]
    zs2 = [v.co.z for v in human.data.vertices]

    # Exact HeadTop_End at bare head crown (0, y_crown, 1.850)
    crown_verts = [v.co for v in human.data.vertices if v.co.z >= TARGET_BARE_CROWN_Z - 0.006]
    y_crown = sum(p.y for p in crown_verts) / max(1, len(crown_verts))
    crown_pt = Vector((0.0, y_crown, TARGET_BARE_CROWN_Z))
    head_h, _ = cal_bones["mixamorig:Head"]
    cal_bones["mixamorig:Head"] = (head_h, crown_pt)
    cal_bones["mixamorig:HeadTop_End"] = (crown_pt, crown_pt + Vector((0.0, 0.0, 0.080)))

    stats = {
        "scale_factor_applied": round(scale_f, 6),
        "raw_height_m": round(max_z - min_z, 5),
        "bbox_min_m": [round(min(xs2), 5), round(min(ys2), 5), round(min(zs2), 5)],
        "bbox_max_m": [round(max(xs2), 5), round(max(ys2), 5), round(max(zs2), 5)],
        "wingspan_m": round(max(xs2) - min(xs2), 5),
        "height_bare_m": round(max(zs2) - min(zs2), 5),
        "crown_point_m": [round(c, 5) for c in crown_pt],
        "sole_z_m": round(min(zs2), 5),
        "finger_recentering": finger_centers_log,
    }
    return cal_bones, stats


def recenter_finger_bones_in_mesh(
    human: bpy.types.Object,
    cal_bones: dict[str, tuple[Vector, Vector]],
) -> dict:
    """Project every finger joint (Index/Middle/Ring/Pinky/Thumb 1-3) strictly to its finger tube centroid."""
    # Precompute vertex positions + dominant bone weight per vertex for ultra-fast exact finger isolation
    vg_names = {vg.index: vg.name for vg in human.vertex_groups}
    verts = human.data.vertices
    log: dict[str, dict] = {}

    for side in ("Left", "Right"):
        for fname in FINGER_NAMES:
            # Gather vertices weighted predominantly to this finger (all 3 phalanges)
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

            # Chain axis from joint 1 head to joint 3 tail
            p0 = cal_bones[chain_names[0]][0]
            p_end = cal_bones[chain_names[2]][1]
            axis = (p_end - p0).normalized()

            def slice_centroid(anchor: Vector, half_slab: float = 0.008, max_r: float = 0.016) -> Vector:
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
                # Keep original along-axis coordinate, snap perpendicular Y/Z dead-center!
                delta = avg - anchor
                return anchor + (delta - axis * delta.dot(axis))

            # Snap each joint head & tail3 inside its sculpted phalanx
            new_pts = []
            for seg_name in chain_names:
                new_pts.append(slice_centroid(cal_bones[seg_name][0], 0.006, 0.016))
            # Fingertip: snap centered then pull 2.5 mm inside fingertip skin envelope (zero bone poke!)
            tip_raw = cal_bones[chain_names[2]][1]
            tip_c = slice_centroid(tip_raw, 0.007, 0.014) - axis * 0.0025
            new_pts.append(tip_c)

            for i, seg_name in enumerate(chain_names):
                old_h, old_t = cal_bones[seg_name]
                nh, nt = new_pts[i], new_pts[i + 1]
                cal_bones[seg_name] = (nh, nt)
                if side == "Left":
                    log[seg_name] = {
                        "shift_mm": round((nh - old_h).length * 1000.0, 2),
                        "head_m": [round(c, 5) for c in nh],
                        "tail_m": [round(c, 5) for c in nt],
                    }

    # Re-enforce exact bilateral X symmetry after recentering
    for fname in FINGER_NAMES:
        for seg in (1, 2, 3):
            lb = f"mixamorig:LeftHand{fname}{seg}"
            rb = f"mixamorig:RightHand{fname}{seg}"
            lh, lt = cal_bones[lb]
            rh, rt = cal_bones[rb]
            ah = Vector((0.5 * (lh.x - rh.x), 0.5 * (lh.y + rh.y), 0.5 * (lh.z + rh.z)))
            at = Vector((0.5 * (lt.x - rt.x), 0.5 * (lt.y + rt.y), 0.5 * (lt.z + rt.z)))
            cal_bones[lb] = (ah, at)
            cal_bones[rb] = (Vector((-ah.x, ah.y, ah.z)), Vector((-at.x, at.y, at.z)))

    return log


# ---------------------------------------------------------------------------
# Step 4: Build Canonical 53-Bone MARCUS_RIG + 14 Non-Deforming CTRL_* Bones
# ---------------------------------------------------------------------------

def build_marcus_rig(cal_bones: dict[str, tuple[Vector, Vector]], col: bpy.types.Collection) -> bpy.types.Object:
    arm_data = bpy.data.armatures.new("MARCUS_RIG_Data")
    arm_data.display_type = "OCTAHEDRAL"
    arm_obj = bpy.data.objects.new("MARCUS_RIG", arm_data)
    col.objects.link(arm_obj)

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    ebones = arm_data.edit_bones
    created: dict[str, bpy.types.EditBone] = {}

    # 1. Create all 53 canonical Mixamo deform bones
    for bn in CANONICAL_53_BONES:
        eb = ebones.new(bn)
        h, t = cal_bones[bn]
        eb.head = h
        # Ensure non-zero bone length
        if (t - h).length < 1e-4:
            t = h + Vector((0.0, 0.0, 0.02))
        eb.tail = t
        eb.use_deform = True
        eb.use_inherit_rotation = True
        eb.use_local_location = True
        eb.inherit_scale = "FULL"
        created[bn] = eb

    # Parent hierarchy (connected only along continuous limb/finger segments where head==parent.tail)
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
    # Spine / Head: +Y up, +Z forward (-Y_world) -> +X = (+1, 0, 0)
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

    # Arms: +Z downward (0, 0, -1) -> Left +X=(0,+1,0) elbow back (pole 0°); Right +X=(0,-1,0) (pole 180°)
    for side in ("Left", "Right"):
        for seg in ("Shoulder", "Arm", "ForeArm", "Hand"):
            eb = created[f"mixamorig:{side}{seg}"]
            eb.align_roll(Vector((0.0, 0.0, -1.0)))

        # Fingers: Index-Pinky +Z downward (palmward -Z) -> +X curls down into palm!
        # Thumb1-3: anatomical 56° pronation toward +Y (pinky/palm center) so §4 `fist` preset tucks
        # Thumb3.tail flush across curled Index2/Middle2/Ring2 (-0.027 m) with zero hanging tip below palm!
        thumb_z = Vector((0.0, math.sin(math.radians(56.0)), -math.cos(math.radians(56.0))))
        for fname in FINGER_NAMES:
            target_z = thumb_z if fname == "Thumb" else Vector((0.0, 0.0, -1.0))
            for seg in (1, 2, 3):
                eb = created[f"mixamorig:{side}Hand{fname}{seg}"]
                eb.align_roll(target_z)

        # Legs: +Y down, +Z forward (-Y_world) -> +X = (-1, 0, 0) (pre-bend -22° X bends shin backward +Y)
        for seg in ("UpLeg", "Leg"):
            created[f"mixamorig:{side}{seg}"].align_roll(Vector((0.0, -1.0, 0.0)))

        # Foot: +X = (-1, 0, 0), +Y forward-down toward ToeBase, +Z up-forward
        feb = created[f"mixamorig:{side}Foot"]
        fdir = (feb.tail - feb.head).normalized()
        ftarget_z = Vector((-1.0, 0.0, 0.0)).cross(fdir).normalized()
        feb.align_roll(ftarget_z)

        # ToeBase: level horizontal along foot axis, +Z straight UP (0, 0, +1) -> +X ≈ (-1, 0, 0)
        teb = created[f"mixamorig:{side}ToeBase"]
        toe_len = max(0.055, (teb.tail - teb.head).length)
        tdir = teb.tail - teb.head
        tdir.z = 0.0
        if tdir.length < 1e-5:
            tdir = Vector((0.0, -1.0, 0.0))
        tdir.normalize()
        teb.tail = teb.head + tdir * toe_len
        teb.align_roll(Vector((0.0, 0.0, 1.0)))

    # 2. Install all 14 non-deforming CTRL_* control bones (use_deform = False)
    ctrl_defs: dict[str, dict] = {}
    for side, sfx in (("Left", "L"), ("Right", "R")):
        hip_eb = created[f"mixamorig:{side}UpLeg"]
        leg_eb = created[f"mixamorig:{side}Leg"]
        foot_eb = created[f"mixamorig:{side}Foot"]
        toe_eb = created[f"mixamorig:{side}ToeBase"]
        hand_eb = created[f"mixamorig:{side}Hand"]
        mid1_eb = created[f"mixamorig:{side}HandMiddle1"]
        fore_eb = created[f"mixamorig:{side}ForeArm"]

        fwd_xy = (toe_eb.tail - toe_eb.head)
        fwd_xy.z = 0.0
        fwd_xy = fwd_xy.normalized() if fwd_xy.length > 1e-5 else Vector((0.0, -1.0, 0.0))
        foot_len = max(0.14, (toe_eb.head - foot_eb.head).length)
        fore_len = max(0.24, fore_eb.length)
        hand_len = max(0.085, (mid1_eb.head - hand_eb.head).length)
        palm_in = Vector((0.0, 0.0, -1.0))
        palm_fwd = (mid1_eb.head - hand_eb.head).normalized()

        # Foot IK (world root)
        ik_f = ebones.new(f"CTRL_IK_Foot_{sfx}")
        ik_f.head = foot_eb.head.copy()
        ik_f.tail = foot_eb.tail.copy()
        ik_f.roll = foot_eb.roll
        ik_f.use_deform = False

        # Heel Pivot (child of CTRL_IK_Foot, sits on bare heel datum Z = TARGET_SOLE_Z)
        hp = ebones.new(f"CTRL_Heel_Pivot_{sfx}")
        hp.head = Vector((foot_eb.head.x, foot_eb.head.y, TARGET_SOLE_Z)) - fwd_xy * (0.28 * foot_len)
        hp.tail = hp.head + fwd_xy * (0.45 * foot_len)
        hp.align_roll(Vector((0.0, 0.0, 1.0)))
        hp.parent = ik_f
        hp.use_connect = False
        hp.use_deform = False

        # Toe Roll (child of CTRL_IK_Foot, exact ball-of-foot hinge)
        tr = ebones.new(f"CTRL_Toe_Roll_{sfx}")
        tr.head = toe_eb.head.copy()
        tr.tail = toe_eb.tail.copy()
        tr.roll = toe_eb.roll
        tr.parent = ik_f
        tr.use_connect = False
        tr.use_deform = False

        # Knee Pole (world root, forward along fwd_xy)
        kp = ebones.new(f"CTRL_Pole_Knee_{sfx}")
        kp.head = leg_eb.head + fwd_xy * (3.5 * foot_len)
        kp.tail = kp.head + Vector((0.0, 0.0, 0.5 * foot_len))
        kp.align_roll(Vector((0.0, -1.0, 0.0)))
        kp.use_deform = False

        # Hand IK (world root)
        ik_h = ebones.new(f"CTRL_IK_Hand_{sfx}")
        ik_h.head = hand_eb.head.copy()
        ik_h.tail = hand_eb.tail.copy()
        ik_h.roll = hand_eb.roll
        ik_h.use_deform = False

        # Hand Socket (child of deform Hand bone, centered on palm grip)
        hs = ebones.new(f"CTRL_Hand_Socket_{sfx}")
        hs.head = 0.5 * (hand_eb.head + mid1_eb.head) + palm_in * (0.28 * hand_len)
        hs.tail = hs.head + palm_fwd * (0.55 * hand_len)
        hs.roll = hand_eb.roll
        hs.parent = hand_eb
        hs.use_connect = False
        hs.use_deform = False

        # Elbow Pole (world root, behind character +Y)
        ep = ebones.new(f"CTRL_Pole_Elbow_{sfx}")
        ep.head = fore_eb.head + Vector((0.0, 1.4 * fore_len, 0.0))
        ep.tail = ep.head + Vector((0.0, 0.0, 0.25 * fore_len))
        ep.align_roll(Vector((0.0, -1.0, 0.0)))
        ep.use_deform = False

        ctrl_defs[sfx] = {"ik_f": ik_f.name, "kp": kp.name, "tr": tr.name, "ik_h": ik_h.name, "ep": ep.name}

    bpy.ops.object.mode_set(mode="OBJECT")

    # 3. Organize into Blender 5.3.1 Bone Collections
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

    # 4. Attach cycle-free IK + COPY_ROTATION constraints per §3
    #    Note pole_angle: Arms 0° L / 180° R; Legs +90° (we verify live empirically below!)
    bpy.ops.object.mode_set(mode="POSE")
    for side, sfx in (("Left", "L"), ("Right", "R")):
        # Leg IK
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

        # Foot copy rotation
        pb_foot = arm_obj.pose.bones[f"mixamorig:{side}Foot"]
        cr = pb_foot.constraints.new("COPY_ROTATION")
        cr.name = f"CR_{side}Foot"
        cr.target = arm_obj
        cr.subtarget = f"CTRL_IK_Foot_{sfx}"
        cr.target_space = "WORLD"
        cr.owner_space = "WORLD"
        cr.mix_mode = "REPLACE"

        # ToeBase copy rotation
        pb_toe = arm_obj.pose.bones[f"mixamorig:{side}ToeBase"]
        crt = pb_toe.constraints.new("COPY_ROTATION")
        crt.name = f"CR_{side}ToeBase"
        crt.target = arm_obj
        crt.subtarget = f"CTRL_Toe_Roll_{sfx}"
        crt.target_space = "WORLD"
        crt.owner_space = "WORLD"
        crt.mix_mode = "REPLACE"

        # Arm IK (pole_angle: 0° L / 180° R)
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

        # Hand copy rotation
        pb_hand = arm_obj.pose.bones[f"mixamorig:{side}Hand"]
        crh = pb_hand.constraints.new("COPY_ROTATION")
        crh.name = f"CR_{side}Hand"
        crh.target = arm_obj
        crh.subtarget = f"CTRL_IK_Hand_{sfx}"
        crh.target_space = "WORLD"
        crh.owner_space = "WORLD"
        crh.mix_mode = "REPLACE"

    # Keep all pose bones in QUATERNION mode at exact identity
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
    bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


# ---------------------------------------------------------------------------
# Step 5: Skin Binding, DQ Pelvic Crotch Firewall, Max-4 Weight Normalization
# ---------------------------------------------------------------------------

def bind_and_normalize_weights(
    human: bpy.types.Object,
    sub_objs: dict[str, bpy.types.Object],
    arm_obj: bpy.types.Object,
) -> dict:
    deform_names = {b.name for b in arm_obj.data.bones if b.use_deform}
    assert len(deform_names) == 53, f"Expected 53 deform bones, got {len(deform_names)}"

    # Strip non-deform MPFB helper vertex groups (keep only the 53 canonical deform groups)
    for vg in list(human.vertex_groups):
        if vg.name not in deform_names:
            human.vertex_groups.remove(vg)
    for bn in sorted(deform_names):
        if bn not in human.vertex_groups:
            human.vertex_groups.new(name=bn)

    # Ensure smooth blend weights onto Mixamo bones & DQ pelvic crotch firewall
    vg_idx = {vg.name: vg.index for vg in human.vertex_groups}
    vg_name = {vg.index: vg.name for vg in human.vertex_groups}

    crotch_fixed = 0
    deltoid_blended = 0
    capped_4 = 0
    renorm_count = 0
    unweighted_fixed = 0

    hips_name = "mixamorig:Hips"
    lu_name = "mixamorig:LeftUpLeg"
    ru_name = "mixamorig:RightUpLeg"

    for v in human.data.vertices:
        wmap: dict[str, float] = {}
        for g in v.groups:
            gn = vg_name.get(g.group, "")
            if gn in deform_names and g.weight > 1e-5:
                wmap[gn] = float(g.weight)

        # Fallback if any vertex was unweighted (assign nearest deform bone head)
        if not wmap:
            best_b = min(
                (b for b in arm_obj.data.bones if b.use_deform),
                key=lambda b: (b.head_local - v.co).length,
            )
            wmap[best_b.name] = 1.0
            unweighted_fixed += 1

        # Smooth Superior/Acromial Deltoid Weight Blend (continuous ramp — zero stair-step cutoff!)
        for side_d, sx_d in (("Left", 1.0), ("Right", -1.0)):
            if v.co.x * sx_d <= 0.11:
                continue
            sh_head = arm_obj.data.bones[f"mixamorig:{side_d}Arm"].head_local
            sh_x = abs(sh_head.x)
            sh_z = sh_head.z
            ax = abs(v.co.x)
            if (sh_x - 0.085) <= ax <= (sh_x + 0.095) and (sh_z - 0.055) <= v.co.z <= (sh_z + 0.115):
                arm_n = f"mixamorig:{side_d}Arm"
                sh_n = f"mixamorig:{side_d}Shoulder"
                sp2_n = "mixamorig:Spine2"
                w_arm = wmap.get(arm_n, 0.0)
                if w_arm > 1e-4:
                    w_ramp = smoothstep(w_arm, 0.0, 0.55)
                    t_top = smoothstep(v.co.z, sh_z - 0.045, sh_z + 0.050)
                    t_out = 1.0 - smoothstep(ax, sh_x - 0.025, sh_x + 0.085)
                    t_med = 1.0 - smoothstep(ax, sh_x - 0.075, sh_x + 0.030)
                    env = w_ramp * t_top * t_out
                    sh_add = w_arm * env * (0.35 + 0.30 * t_med)
                    sp_add = w_arm * env * (0.28 * t_med)
                    total_take = min(w_arm * 0.72, sh_add + sp_add)
                    if total_take > 1e-4:
                        wmap[arm_n] = w_arm - total_take
                        frac_sh = sh_add / max(1e-8, sh_add + sp_add)
                        wmap[sh_n] = wmap.get(sh_n, 0.0) + total_take * frac_sh
                        if sp_add > 1e-4:
                            wmap[sp2_n] = wmap.get(sp2_n, 0.0) + total_take * (1.0 - frac_sh)
                        deltoid_blended += 1

        # DQ Pelvic / Crotch Weight Firewall (docs/pose_bone_specs §6.2)
        if abs(v.co.x) < 0.055 and v.co.z > 0.72:
            wl = wmap.get(lu_name, 0.0)
            wr = wmap.get(ru_name, 0.0)
            if wl > 0.08 and wr > 0.08:
                t_hip = smoothstep(v.co.z, 0.72, 0.998)
                w_crotch = (1.0 - smoothstep(abs(v.co.x), 0.025, 0.075)) * (1.0 - t_hip) * 0.65
                transfer = min(wl, wr) * 1.4 + w_crotch * (wl + wr) * 0.55
                transfer = min(wl + wr, transfer)
                frac_keep = max(0.0, (wl + wr - transfer) / max(1e-8, wl + wr))
                wmap[lu_name] = wl * frac_keep
                wmap[ru_name] = wr * frac_keep
                wmap[hips_name] = wmap.get(hips_name, 0.0) + transfer
                # Clean near-zero entries
                wmap = {k: val for k, val in wmap.items() if val > 1e-4}
                crotch_fixed += 1

        # Cap strictly at <= 4 bone influences per vertex
        if len(wmap) > 4:
            top4 = sorted(wmap.items(), key=lambda kv: kv[1], reverse=True)[:4]
            wmap = dict(top4)
            capped_4 += 1

        # Normalize strictly to sum == 1.0
        s = sum(wmap.values())
        if s < 1e-8:
            wmap = {hips_name: 1.0}
            s = 1.0
        if abs(s - 1.0) > 1e-5:
            renorm_count += 1
        inv_s = 1.0 / s
        wmap = {k: val * inv_s for k, val in wmap.items()}

        # Rewrite vertex weights cleanly
        for g in list(v.groups):
            human.vertex_groups[g.group].remove([v.index])
        for gn, val in wmap.items():
            human.vertex_groups[gn].add([v.index], val, "REPLACE")

    # 3-pass neighbor Laplacian weight smoothing strictly across shoulder/trapezius cap (zero stair-steps!)
    bm_ws = bmesh.new()
    bm_ws.from_mesh(human.data)
    bm_ws.verts.ensure_lookup_table()
    adj = [[e.other_vert(v).index for e in v.link_edges] for v in bm_ws.verts]
    bm_ws.free()
    sh_l = arm_obj.data.bones["mixamorig:LeftArm"].head_local
    sh_x_abs, sh_z = abs(sh_l.x), sh_l.z
    smooth_ids = [
        v.index for v in human.data.vertices
        if (sh_x_abs - 0.11) <= abs(v.co.x) <= (sh_x_abs + 0.11) and (sh_z - 0.08) <= v.co.z <= (sh_z + 0.13)
    ]
    if smooth_ids:
        cur_w = []
        for v in human.data.vertices:
            cur_w.append({vg_name[g.group]: float(g.weight) for g in v.groups if vg_name.get(g.group, "") in deform_names and g.weight > 1e-5})
        for _ in range(4):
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
        for vi in smooth_ids:
            v = human.data.vertices[vi]
            for g in list(v.groups):
                human.vertex_groups[g.group].remove([vi])
            for gn, val in cur_w[vi].items():
                human.vertex_groups[gn].add([vi], val, "REPLACE")

    # Parent + Armature modifier (Dual Quaternion skinning ON!)
    human.parent = arm_obj
    human.matrix_parent_inverse = arm_obj.matrix_world.inverted_safe()
    arm_mod = human.modifiers.new("Armature", "ARMATURE")
    arm_mod.object = arm_obj
    arm_mod.use_deform_preserve_volume = True

    # Rigidly weight eyes, teeth, tongue 100% to mixamorig:Head
    for sname, sobj in sub_objs.items():
        sobj.vertex_groups.clear()
        hvg = sobj.vertex_groups.new(name="mixamorig:Head")
        all_idx = [v.index for v in sobj.data.vertices]
        hvg.add(all_idx, 1.0, "REPLACE")
        sobj.parent = arm_obj
        sobj.matrix_parent_inverse = arm_obj.matrix_world.inverted_safe()
        smod = sobj.modifiers.new("Armature", "ARMATURE")
        smod.object = arm_obj
        smod.use_deform_preserve_volume = True

    return {
        "crotch_firewall_verts_adjusted": crotch_fixed,
        "deltoid_blended_verts": deltoid_blended,
        "verts_capped_to_4_influences": capped_4,
        "verts_renormalized": renorm_count,
        "unweighted_fixed": unweighted_fixed,
    }


# ---------------------------------------------------------------------------
# Step 6: Realistic Matte Preview Materials (roughness >= 0.045)
# ---------------------------------------------------------------------------

def assign_preview_materials(human: bpy.types.Object, sub_objs: dict[str, bpy.types.Object], bp: dict) -> None:
    _bp_skin = common_utils.get_swatch(bp, "face_skin")["linear_rgb"]
    # Warm athletic tanned matte clay-skin midtone (slightly deeper than brightest highlight swatch so AgX shows sculpted anatomy crisply)
    skin_rgb = [max(0.05, c * 0.58) for c in _bp_skin]
    skin_mat = common_utils.build_skin_material(
        name="Mat_Marcus_BaseSkin_Preview",
        base_rgb=skin_rgb,
        roughness=0.52,
        sss_weight=0.18,
        pore_scale=360.0,
        bump_strength=0.12,
    )
    for node in skin_mat.node_tree.nodes:
        if node.type == "MAP_RANGE":
            node.inputs["To Min"].default_value = max(0.42, node.inputs["To Min"].default_value)
            node.inputs["To Max"].default_value = max(0.58, node.inputs["To Max"].default_value)
        elif node.type == "AMBIENT_OCCLUSION":
            node.inputs["Distance"].default_value = 0.065
        elif node.type == "MIX" and node.data_type == "RGBA" and node.blend_type == "MULTIPLY":
            if abs(node.inputs["Factor"].default_value - 0.38) < 0.05:
                node.inputs["Factor"].default_value = 0.52
        elif node.type == "BSDF_PRINCIPLED":
            node.inputs["Coat Weight"].default_value = 0.0
    human.data.materials.clear()
    human.data.materials.append(skin_mat)

    if "Marcus_Eyes" in sub_objs:
        emat, nt, bsdf, _ = common_utils._new_material("Mat_Marcus_Eye_Preview")
        eye_cands = [
            Path("/home/antigravity/.config/blender/5.3/extensions/.user/user_default/mpfb/data/eyes/materials/brown_eye.png"),
            Path(LocationService.get_mpfb_data()) / "eyes" / "materials" / "brown_eye.png",
        ]
        if hasattr(LocationService, "get_user_data"):
            try:
                eye_cands.insert(0, Path(LocationService.get_user_data("eyes/materials/brown_eye.png")))
            except Exception:
                pass
        eye_tex_path = next((p for p in eye_cands if p.exists()), None)
        assert eye_tex_path is not None, f"Could not find brown_eye.png in {eye_cands}"
        img = bpy.data.images.load(str(eye_tex_path), check_existing=True)
        img.colorspace_settings.name = "sRGB"
        img.pack()
        uv_node = nt.nodes.new("ShaderNodeUVMap")
        uv_node.uv_map = "UVMap"
        uv_node.location = (-500, 120)
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        tex.location = (-260, 120)
        nt.links.new(uv_node.outputs["UV"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
        bsdf.inputs["Roughness"].default_value = 0.08
        bsdf.inputs["Specular IOR Level"].default_value = 0.65
        bsdf.inputs["Coat Weight"].default_value = 0.85
        bsdf.inputs["Coat Roughness"].default_value = 0.05
        sub_objs["Marcus_Eyes"].data.materials.clear()
        sub_objs["Marcus_Eyes"].data.materials.append(emat)
        print(f"[build_base_body] Packed eye texture: {eye_tex_path}")

    if "Marcus_Teeth" in sub_objs:
        tmat, nt, bsdf, _ = common_utils._new_material("Mat_Marcus_Teeth_Preview")
        bsdf.inputs["Base Color"].default_value = (0.68, 0.64, 0.56, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.36
        sub_objs["Marcus_Teeth"].data.materials.clear()
        sub_objs["Marcus_Teeth"].data.materials.append(tmat)

    if "Marcus_Tongue" in sub_objs:
        gmat, nt, bsdf, _ = common_utils._new_material("Mat_Marcus_Tongue_Preview")
        bsdf.inputs["Base Color"].default_value = (0.42, 0.18, 0.17, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.44
        sub_objs["Marcus_Tongue"].data.materials.clear()
        sub_objs["Marcus_Tongue"].data.materials.append(gmat)


# ---------------------------------------------------------------------------
# Step 7: Live Rig Axis, IK, Toe-Roll & Finger-Curl Verification
# ---------------------------------------------------------------------------

def verify_rig_live(arm_obj: bpy.types.Object) -> dict:
    """Temporarily test IK knees/elbows, ToeBase +X dorsiflexion, and Finger/Thumb curls, then reset cleanly."""
    report: dict = {"local_axes": {}, "ik_tests": {}, "toe_test": {}, "finger_test": {}}
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="OBJECT")

    # 1. Record exact rest local axes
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

    # Check rest pose drift with constraints active
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.pose.transforms_clear()
    bpy.context.view_layer.update()
    max_rest_drift = 0.0
    for b in arm_obj.data.bones:
        pb = arm_obj.pose.bones[b.name]
        drift = (pb.head - b.head_local).length
        max_rest_drift = max(max_rest_drift, drift)
    report["max_rest_pose_drift_m"] = round(max_rest_drift, 6)

    # 2. Test Arm IK + Pre-Bend (verify elbow goes BACK/OUTWARD, zero flip!)
    for side, sfx, sign_z in (("Left", "L", 1.0), ("Right", "R", -1.0)):
        sx = 1.0 if side == "Left" else -1.0
        sh = arm_obj.data.bones[f"mixamorig:{side}Arm"].head_local.copy()
        tgt = sh + Vector((sx * 0.24, -0.32, -0.18))
        # Seed pre-bend
        pbf = arm_obj.pose.bones[f"mixamorig:{side}ForeArm"]
        pbf.rotation_mode = "XYZ"
        pbf.rotation_euler = Euler((0.0, 0.0, math.radians(38.0 * sign_z)), "XYZ")
        ik_pb = arm_obj.pose.bones[f"CTRL_IK_Hand_{sfx}"]
        ik_pb.location = ik_pb.bone.matrix_local.to_3x3().inverted() @ (tgt - ik_pb.bone.head_local)
        bpy.context.view_layer.update()
        elbow = arm_obj.pose.bones[f"mixamorig:{side}ForeArm"].head.copy()
        wrist = arm_obj.pose.bones[f"mixamorig:{side}Hand"].head.copy()
        err_cm = (wrist - tgt).length * 100.0
        report["ik_tests"][f"{side}Arm"] = {
            "target": [round(v, 4) for v in tgt],
            "wrist_solved": [round(v, 4) for v in wrist],
            "elbow_pos": [round(v, 4) for v in elbow],
            "elbow_behind_mid_y": round(elbow.y - 0.5 * (sh.y + tgt.y), 4),
            "err_cm": round(err_cm, 3),
        }
        pbf.rotation_mode = "QUATERNION"

    # 3. Test Leg IK crouch (drop Hips -0.25m, verify knees bend FORWARD -Y!)
    hips_pb = arm_obj.pose.bones["mixamorig:Hips"]
    hips_pb.location = Vector((0.0, -0.02, -0.25))  # note Hips local Z is fwd, Y is up! Let's use matrix_local
    hips_pb.location = hips_pb.bone.matrix_local.to_3x3().inverted() @ Vector((0.0, 0.04, -0.25))
    for side in ("Left", "Right"):
        pbl = arm_obj.pose.bones[f"mixamorig:{side}Leg"]
        pbl.rotation_mode = "XYZ"
        pbl.rotation_euler = Euler((math.radians(-22.0), 0.0, 0.0), "XYZ")
    bpy.context.view_layer.update()
    for side, sfx in (("Left", "L"), ("Right", "R")):
        hip = arm_obj.pose.bones[f"mixamorig:{side}UpLeg"].head.copy()
        knee = arm_obj.pose.bones[f"mixamorig:{side}Leg"].head.copy()
        ankle = arm_obj.pose.bones[f"mixamorig:{side}Foot"].head.copy()
        ankle_tgt = arm_obj.data.bones[f"mixamorig:{side}Foot"].head_local.copy()
        report["ik_tests"][f"{side}Leg"] = {
            "hip": [round(v, 4) for v in hip],
            "knee": [round(v, 4) for v in knee],
            "knee_forward_neg_y": round(knee.y - 0.5 * (hip.y + ankle.y), 4),
            "ankle_err_cm": round((ankle - ankle_tgt).length * 100.0, 3),
        }
        arm_obj.pose.bones[f"mixamorig:{side}Leg"].rotation_mode = "QUATERNION"

    # 4. Test Toe Roll (+25° local X must lift toes UP +Z)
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

    # 5. Test Finger Curl (+X down into palm) & Thumb Inward Opposition (-Z L / +Z R)
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.pose.transforms_clear()
    bpy.context.view_layer.update()
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        idx_t0 = arm_obj.pose.bones[f"mixamorig:{side}HandIndex3"].tail.copy()
        for seg, deg in ((1, 45.0), (2, 55.0), (3, 35.0)):
            pb = arm_obj.pose.bones[f"mixamorig:{side}HandIndex{seg}"]
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = Euler((math.radians(deg), 0.0, 0.0), "XYZ")
        th_t0 = arm_obj.pose.bones[f"mixamorig:{side}HandThumb3"].tail.copy()
        pb_t1 = arm_obj.pose.bones[f"mixamorig:{side}HandThumb1"]
        pb_t1.rotation_mode = "XYZ"
        pb_t1.rotation_euler = Euler((math.radians(24.0), math.radians(14.0 * sign), math.radians(-44.0 * sign)), "XYZ")
        bpy.context.view_layer.update()
        idx_t1 = arm_obj.pose.bones[f"mixamorig:{side}HandIndex3"].tail.copy()
        th_t1 = arm_obj.pose.bones[f"mixamorig:{side}HandThumb3"].tail.copy()
        report["finger_test"][side] = {
            "index_tip_dz_m": round(idx_t1.z - idx_t0.z, 4),
            "index_curled_palmward": idx_t1.z < idx_t0.z - 0.02,
            "thumb_tip_dy_m": round(th_t1.y - th_t0.y, 4),
            "thumb_tip_dz_m": round(th_t1.z - th_t0.z, 4),
            "thumb_opposed_inward": th_t1.y > th_t0.y + 0.005,
        }
        for seg in (1, 2, 3):
            arm_obj.pose.bones[f"mixamorig:{side}HandIndex{seg}"].rotation_mode = "QUATERNION"
        pb_t1.rotation_mode = "QUATERNION"

    # Reset cleanly to rest pose
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.pose.transforms_clear()
    bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode="OBJECT")
    return report


# ---------------------------------------------------------------------------
# Main Build Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    PART_DIR.mkdir(parents=True, exist_ok=True)
    scene = common_utils.reset_scene(enable_extensions=True)
    bp = common_utils.load_blueprint()

    body_col = common_utils.ensure_collection("BASE_BODY_MESH")
    rig_col = common_utils.ensure_collection("MARCUS_RIG")

    # 1. Create & sculpt Marcus + attach eyes/teeth/tongue
    human, tmp_rig, sub_objs = create_mpfb_marcus()

    # 2. Pose from MPFB A-pose into strict weaponless T-pose (with ribcage bleed clamped!)
    pose_mpfb_to_tpose(tmp_rig, human)
    bones_52 = snapshot_posed_bones(tmp_rig)

    # 3. Apply pose & mask helpers, remove temp MPFB rig
    apply_modifiers_and_clean_subassets(human, sub_objs)
    bpy.data.objects.remove(tmp_rig, do_unlink=True)

    # Close hidden open boundary loops on eyes & teeth (0 non-manifold edges, 0 >12-gons!)
    for sname in ("Marcus_Eyes", "Marcus_Teeth"):
        if sname in sub_objs:
            closed = close_boundary_loops_as_fan(sub_objs[sname])
            print(f"[build_base_body] Closed {closed} boundary loop(s) on {sname}")

    # 4. Calibrate exact metric scale: Crown Z = 1.850 m, Bare Soles Z = 0.032 m
    cal_bones, cal_stats = calibrate_metric_scale(human, sub_objs, bones_52)

    # Smooth any subtle A->T pose pinch on shoulder/axilla fold + sub-pectoral under-fold crease (zero global shrinkage!)
    bm_sm = bmesh.new()
    bm_sm.from_mesh(human.data)
    bm_sm.verts.ensure_lookup_table()
    sh_l = cal_bones["mixamorig:LeftArm"][0]
    sh_x_abs, sh_z = abs(sh_l.x), sh_l.z
    seam_verts = []
    pec_verts = []
    for v in bm_sm.verts:
        ax = abs(v.co.x)
        if sh_x_abs - 0.11 <= ax <= sh_x_abs + 0.10 and sh_z - 0.19 <= v.co.z <= sh_z + 0.10:
            seam_verts.append(v)
        if 0.032 <= ax <= 0.155 and v.co.y < -0.055 and (sh_z - 0.24) <= v.co.z <= (sh_z - 0.11):
            pec_verts.append(v)
    if seam_verts:
        bmesh.ops.smooth_vert(bm_sm, verts=seam_verts, factor=0.38, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        bmesh.ops.smooth_vert(bm_sm, verts=seam_verts, factor=0.32, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        print(f"[build_base_body] Smoothed {len(seam_verts)} shoulder/axilla crease verts")
    if pec_verts:
        for _ in range(3):
            bmesh.ops.smooth_vert(bm_sm, verts=pec_verts, factor=0.45, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        print(f"[build_base_body] Smoothed {len(pec_verts)} sub-pectoral crease verts")
    bm_sm.to_mesh(human.data)
    human.data.update()
    bm_sm.free()

    # Log X=0 bilateral symmetry band check
    for label, fn in (
        ("Head (Z>1.65)", lambda c: c.z > 1.65),
        ("Torso (Z 1.28..1.32)", lambda c: 1.28 <= c.z <= 1.32 and abs(c.x) < 0.22),
        ("Feet (Z<0.08)", lambda c: c.z < 0.08),
    ):
        band = [v.co.x for v in human.data.vertices if fn(v.co)]
        if band:
            print(f"[build_base_body] X_SYM {label}: [{min(band):+.5f}, {max(band):+.5f}] mid={0.5*(min(band)+max(band)):+.5f}")

    # Clean hygiene (preserve vertex weights, zero loose verts, zero zero-area faces, smooth normals, scale 1,1,1)
    for obj in [human] + list(sub_objs.values()):
        common_utils.link_to_collection(obj, body_col)
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.shade_smooth()
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    # Verify hm08 stays 100% pure quads, 0 non-manifold, 0 loose, 0 zero-area
    mesh_stats = {}
    for obj in [human] + list(sub_objs.values()):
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

    # 5. Build clean canonical 53-bone MARCUS_RIG + 14 non-deforming CTRL_* bones
    arm_obj = build_marcus_rig(cal_bones, rig_col)

    # 6. Bind Dual Quaternion skinning + DQ pelvic crotch firewall + <= 4 weights normalized
    skin_stats = bind_and_normalize_weights(human, sub_objs, arm_obj)

    # 7. Matte neutral warm skin preview materials (roughness >= 0.42 on skin, >= 0.045 everywhere)
    assign_preview_materials(human, sub_objs, bp)

    # 8. Live verify axes, rest drift, IK knee/elbow bend directions, toe-roll, and finger/thumb opposition
    rig_verify = verify_rig_live(arm_obj)

    # Purge unused orphan datablocks cleanly
    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass

    # Save base_body.blend
    blend_out = PART_DIR / "base_body.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    print(f"[build_base_body] Saved {blend_out}")

    # Measure key anatomical landmarks & segment lengths for metadata.json
    def bhead(n: str) -> Vector:
        return arm_obj.data.bones[n].head_local.copy()

    def btail(n: str) -> Vector:
        return arm_obj.data.bones[n].tail_local.copy()

    def r3(v: Vector) -> list[float]:
        return [round(float(v.x), 5), round(float(v.y), 5), round(float(v.z), 5)]

    bones_meta = {}
    for b in arm_obj.data.bones:
        m = b.matrix_local.to_3x3()
        bones_meta[b.name] = {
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

    meta = {
        "asset": "Sgt. Marcus 'Zero' Cole — Stage 1 Naked Anatomical Base Body",
        "blend_file": str(blend_out),
        "blender_version": bpy.app.version_string,
        "coordinate_frame": {"forward": "-Y", "back": "+Y", "left": "+X", "right": "-X", "up": "+Z"},
        "datums_m": {
            "floor_z": FLOOR_Z,
            "boot_outsole_thickness": TARGET_BOOT_OUTSOLE_THICKNESS,
            "bare_sole_z": cal_stats["sole_z_m"],
            "bare_crown_z": TARGET_BARE_CROWN_Z,
            "helmet_target_crown_z": 1.890,
            "ankle_z": round(float(bhead("mixamorig:LeftFoot").z), 5),
            "knee_z": round(float(bhead("mixamorig:LeftLeg").z), 5),
            "hips_z": round(float(bhead("mixamorig:Hips").z), 5),
            "hip_joint_half_x": round(float(bhead("mixamorig:LeftUpLeg").x), 5),
            "shoulder_z": round(float(bhead("mixamorig:LeftArm").z), 5),
            "shoulder_joint_half_x": round(float(bhead("mixamorig:LeftArm").x), 5),
            "neck_z": round(float(bhead("mixamorig:Neck").z), 5),
            "head_z": round(float(bhead("mixamorig:Head").z), 5),
            "wrist_left_m": r3(bhead("mixamorig:LeftHand")),
            "wrist_right_m": r3(bhead("mixamorig:RightHand")),
            "palm_center_left_m": r3(bhead("CTRL_Hand_Socket_L")),
            "palm_center_right_m": r3(bhead("CTRL_Hand_Socket_R")),
            "wingspan_m": cal_stats["wingspan_m"],
            "height_bare_m": cal_stats["height_bare_m"],
        },
        "segment_lengths_m": {
            "UpperArm": round(float(arm_obj.data.bones["mixamorig:LeftArm"].length), 5),
            "ForeArm": round(float(arm_obj.data.bones["mixamorig:LeftForeArm"].length), 5),
            "Wrist_to_HandSocket": round(float((bhead("CTRL_Hand_Socket_L") - bhead("mixamorig:LeftHand")).length), 5),
            "Wrist_to_Middle1": round(float((bhead("mixamorig:LeftHandMiddle1") - bhead("mixamorig:LeftHand")).length), 5),
            "Wrist_to_Palm_Grip_Center": round(float((bhead("mixamorig:LeftHandMiddle1") - bhead("mixamorig:LeftHand")).length * 0.90), 5),
            "Thigh": round(float(arm_obj.data.bones["mixamorig:LeftUpLeg"].length), 5),
            "Shin": round(float(arm_obj.data.bones["mixamorig:LeftLeg"].length), 5),
        },
        "counts": {
            "deform_bones": sum(1 for b in arm_obj.data.bones if b.use_deform),
            "ctrl_bones": sum(1 for b in arm_obj.data.bones if not b.use_deform),
            "total_bones": len(arm_obj.data.bones),
            "meshes": mesh_stats,
        },
        "calibration": cal_stats,
        "skin_hygiene": skin_stats,
        "rig_verification": rig_verify,
        "bones": bones_meta,
    }

    meta_out = PART_DIR / "metadata.json"
    meta_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[build_base_body] Saved {meta_out}")
    print("[build_base_body] SUMMARY DATUMS:", json.dumps(meta["datums_m"], indent=2))
    print("[build_base_body] SEGMENTS:", json.dumps(meta["segment_lengths_m"], indent=2))
    print("[build_base_body] COUNTS:", json.dumps(meta["counts"], indent=2))
    print("[build_base_body] SKIN:", json.dumps(skin_stats, indent=2))
    print("[build_base_body] VERIFY:", json.dumps(rig_verify, indent=2))


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
