"""Wave 3 Deformation Stress-Test & Combat Pose Test Blend Exporter for #05 Jax 'Rhino' Okafor (1.95 m).

Loads dist/jax_okafor_master.blend (NEVER mutates it!), tests 5 poses in RAM:
  1. T-Pose (rest baseline)
  2. Combat Idle (ready heavy breacher stance, soft knees, hands poised weaponless)
  3. Deep Crouch (wide staggered athletic flat-foot stance using Euler((0,0,yaw)) @ rest_w3)
  4. Stride (dynamic sprint lunge — tests ToeBase hinge, crotch, drop-leg rigs, knee/greaves)
  5. Rifle ADS (cheek weld, cross-chest arms, 15/15 gloved fingers, helmet/gasmask/collar)

Enforces all hard deformation & stance laws:
  - world_bad_lr_count == 0 across EVERY skinned mesh & vertex (|wx| > 0.025 m)
  - 15/15 armored gloved fingers driven L & R, th_bad == 0
  - Deep Crouch: spread_x >= 0.36 m, stagger_y >= 0.24 m, knees not crossed, BOTH
    Jax_Boot_Outsole_L/R heel & toe z_min within <= 3 mm of 0.000 m, head_world_fwd.z in [-0.08, +0.02]
  - worst_rigid_drift_mm <= 0.005 mm (Head helmet/goggles/mask/canister/port/eyes, Spine2 vest/
    collar/straps/shells/carabiner/radio/back pouches, Hips groin flap/duty belt/buckle/belt cuffs,
    Arms pauldrons, ForeArms elbow pads, UpLegs olive pouch/slim carrier/thigh buckles,
    Legs knee caps/greaves)
  - Zero groin/belt/thigh-rig/greave/collar unintended pokes & clean boot contact

Writes:
  - assembly/pose_test_metrics.json
  - dist/jax_okafor_pose_test.blend (posed in grounded heroic Deep Crouch for showcase render)
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path("/home/antigravity/daniyung07/false-positive/assets_src/jax_okafor_aaa")
DIST_DIR = ROOT / "dist"
ASSEMBLY_DIR = ROOT / "assembly"

HAND_GRIP_PRESETS = {
    "open_flat": {
        "Index": (-4, -2, -2), "Middle": (-4, -2, -2), "Ring": (-4, -2, -2), "Pinky": (-4, -2, -2),
        "Thumb": (4, 12, 0, 0), "spread": 6.0,
    },
    "relaxed": {
        "Index": (16, 18, 12), "Middle": (22, 24, 16), "Ring": (28, 30, 20), "Pinky": (34, 34, 24),
        "Thumb": (16, 22, 10, 8), "spread": 2.0,
    },
    "rifle_grip_trigger": {
        "Index": (28, 44, 22), "Middle": (66, 74, 50), "Ring": (72, 78, 54), "Pinky": (76, 82, 58),
        "Thumb": (24, 44, 22, 18), "spread": 1.0,
    },
    "forend_cup": {
        "Index": (42, 52, 34), "Middle": (48, 58, 38), "Ring": (52, 60, 40), "Pinky": (54, 62, 42),
        "Thumb": (20, 34, 16, 12), "spread": 4.0,
    },
}

SPREAD_MAP = {"Index": 1.00, "Middle": 0.25, "Ring": -0.45, "Pinky": -1.15}


def find_pb(arm: bpy.types.Object, suffix: str) -> bpy.types.PoseBone | None:
    for pb in arm.pose.bones:
        if pb.name == suffix or pb.name.endswith(f":{suffix}"):
            return pb
    return None


def reset_pose(arm: bpy.types.Object) -> None:
    for pb in arm.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)


def apply_local_euler_deg(pb: bpy.types.PoseBone | None, rx: float, ry: float, rz: float) -> None:
    if pb is None:
        return
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), "XYZ").to_quaternion()


def apply_world_euler_deg(arm: bpy.types.Object, pb: bpy.types.PoseBone | None, rx: float, ry: float, rz: float) -> None:
    if pb is None:
        return
    bpy.context.view_layer.update()
    r_delta = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), "XYZ").to_matrix()
    rest_w3 = arm.matrix_world.to_3x3() @ pb.bone.matrix_local.to_3x3()
    target_w3 = r_delta @ rest_w3
    if pb.parent:
        parent_w3 = arm.matrix_world.to_3x3() @ pb.parent.matrix.to_3x3()
        local_m = pb.parent.bone.matrix_local.to_3x3().inverted() @ pb.bone.matrix_local.to_3x3()
        basis_m = local_m.inverted() @ parent_w3.inverted() @ target_w3
    else:
        basis_m = rest_w3.inverted() @ target_w3
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = basis_m.to_quaternion()


def set_arm_dir_fk(
    arm: bpy.types.Object,
    side: str,
    upper_dir: Vector,
    fore_dir: Vector,
    hand_dir: Vector | None = None,
    palm_in: Vector | None = None,
) -> None:
    u_pb = find_pb(arm, f"{side}Arm")
    f_pb = find_pb(arm, f"{side}ForeArm")
    h_pb = find_pb(arm, f"{side}Hand")
    if u_pb is None or f_pb is None:
        return

    def aim_bone_y(pb: bpy.types.PoseBone, target_dir: Vector, hint_z: Vector | None = None) -> None:
        bpy.context.view_layer.update()
        cur_w3 = arm.matrix_world.to_3x3() @ pb.matrix.to_3x3()
        cur_y = (cur_w3 @ Vector((0, 1, 0))).normalized()
        t_y = target_dir.normalized()
        q_align = cur_y.rotation_difference(t_y)
        new_w3 = q_align.to_matrix() @ cur_w3
        if hint_z is not None:
            cur_z = new_w3 @ Vector((0, 0, 1))
            proj_cur = cur_z - t_y * cur_z.dot(t_y)
            proj_tgt = hint_z - t_y * hint_z.dot(t_y)
            if proj_cur.length > 1e-4 and proj_tgt.length > 1e-4:
                q_twist = proj_cur.normalized().rotation_difference(proj_tgt.normalized())
                new_w3 = q_twist.to_matrix() @ new_w3
        if pb.parent:
            p_w3 = arm.matrix_world.to_3x3() @ pb.parent.matrix.to_3x3()
            p_rest = arm.matrix_world.to_3x3() @ pb.parent.bone.matrix_local.to_3x3()
            b_rest = arm.matrix_world.to_3x3() @ pb.bone.matrix_local.to_3x3()
            basis = (p_rest.inverted() @ b_rest).inverted() @ p_w3.inverted() @ new_w3
        else:
            b_rest = arm.matrix_world.to_3x3() @ pb.bone.matrix_local.to_3x3()
            basis = b_rest.inverted() @ new_w3
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = basis.to_quaternion()

    aim_bone_y(u_pb, upper_dir, hint_z=Vector((0, 0, -1)))
    aim_bone_y(f_pb, fore_dir, hint_z=Vector((0, 0, -1)))
    if h_pb is not None and hand_dir is not None:
        aim_bone_y(h_pb, hand_dir, hint_z=palm_in)


def set_leg_fk(
    arm: bpy.types.Object,
    side: str,
    hip_deg: tuple[float, float, float],
    knee_deg: float,
    ankle_deg: tuple[float, float, float],
    toe_deg: float,
) -> None:
    apply_local_euler_deg(find_pb(arm, f"{side}UpLeg"), hip_deg[0], hip_deg[1], hip_deg[2])
    apply_local_euler_deg(find_pb(arm, f"{side}Leg"), -abs(knee_deg), 0.0, 0.0)
    apply_local_euler_deg(find_pb(arm, f"{side}Foot"), ankle_deg[0], ankle_deg[1], ankle_deg[2])
    apply_local_euler_deg(find_pb(arm, f"{side}ToeBase"), toe_deg, 0.0, 0.0)


def apply_fingers(arm: bpy.types.Object, side: str, preset_name: str) -> None:
    p = HAND_GRIP_PRESETS[preset_name]
    sign = +1.0 if side == "Left" else -1.0
    spread = p["spread"]
    for fn in ("Index", "Middle", "Ring", "Pinky"):
        c1, c2, c3 = p[fn]
        splay = spread * SPREAD_MAP[fn] * sign
        apply_local_euler_deg(find_pb(arm, f"{side}Hand{fn}1"), c1, 0.0, splay)
        apply_local_euler_deg(find_pb(arm, f"{side}Hand{fn}2"), c2, 0.0, 0.0)
        apply_local_euler_deg(find_pb(arm, f"{side}Hand{fn}3"), c3, 0.0, 0.0)
    t_cx, t_oz, t_p, t_d = p["Thumb"]
    apply_local_euler_deg(find_pb(arm, f"{side}HandThumb1"), t_cx, 14.0 * sign, -t_oz * sign)
    apply_local_euler_deg(find_pb(arm, f"{side}HandThumb2"), t_p, 0.0, -0.35 * t_p * sign)
    apply_local_euler_deg(find_pb(arm, f"{side}HandThumb3"), t_d, 0.0, -0.25 * t_d * sign)


def ground_armature_to_floor(arm: bpy.types.Object, boot_objs: list[bpy.types.Object], target_z: float = 0.0) -> float:
    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    min_z = 999.0
    for o in boot_objs:
        ev = o.evaluated_get(deps)
        me = ev.to_mesh()
        mw = ev.matrix_world
        for v in me.vertices:
            z = (mw @ v.co).z
            if z < min_z:
                min_z = z
        ev.to_mesh_clear()
    dz = target_z - min_z
    hips = find_pb(arm, "Hips")
    rest_w3 = arm.matrix_world.to_3x3() @ hips.bone.matrix_local.to_3x3()
    hips.location += rest_w3.inverted() @ Vector((0.0, 0.0, dz))
    bpy.context.view_layer.update()
    return dz


def disable_ik_constraints(arm: bpy.types.Object) -> None:
    for pb in arm.pose.bones:
        for c in pb.constraints:
            c.mute = True


def apply_pose(arm: bpy.types.Object, name: str, boot_objs: list[bpy.types.Object]) -> None:
    reset_pose(arm)
    disable_ik_constraints(arm)
    hips = find_pb(arm, "Hips")
    sp, sp1, sp2 = find_pb(arm, "Spine"), find_pb(arm, "Spine1"), find_pb(arm, "Spine2")
    neck, head = find_pb(arm, "Neck"), find_pb(arm, "Head")

    if name == "T-Pose":
        return

    if name == "Combat Idle":
        apply_world_euler_deg(arm, hips, 0.0, 0.0, -8.0)
        apply_world_euler_deg(arm, sp, 4.0, 0.0, 3.0)
        apply_world_euler_deg(arm, sp1, 5.0, 0.0, 3.0)
        apply_world_euler_deg(arm, sp2, 5.0, 0.0, 3.0)
        apply_world_euler_deg(arm, neck, 2.0, 0.0, -2.0)
        apply_world_euler_deg(arm, head, 1.5, 0.0, -3.0)
        set_leg_fk(arm, "Left", (16.0, 0.0, 4.0), 24.0, (-8.0, 0.0, 0.0), 0.0)
        set_leg_fk(arm, "Right", (-10.0, 0.0, -6.0), 20.0, (-10.0, 0.0, 0.0), 0.0)
        set_arm_dir_fk(arm, "Left", Vector((0.46, -0.26, -0.85)), Vector((-0.24, -0.90, -0.20)), Vector((-0.20, -0.95, 0.14)), Vector((-1.0, 0.0, 0.0)))
        set_arm_dir_fk(arm, "Right", Vector((-0.46, -0.26, -0.85)), Vector((0.22, -0.90, -0.18)), Vector((0.18, -0.95, 0.10)), Vector((1.0, 0.0, 0.0)))
        apply_fingers(arm, "Left", "relaxed")
        apply_fingers(arm, "Right", "rifle_grip_trigger")
        ground_armature_to_floor(arm, boot_objs, 0.0)
        return

    if name == "Deep Crouch":
        # Wide staggered athletic flat-foot heavy breacher crouch (Euler((0,0,yaw)) @ rest_w3)
        apply_world_euler_deg(arm, hips, -2.0, 0.0, -10.0)
        apply_world_euler_deg(arm, sp, 3.0, 0.0, -6.0)
        apply_world_euler_deg(arm, sp1, 4.0, 0.0, -3.0)
        apply_world_euler_deg(arm, sp2, 5.5, 0.0, 0.0)
        apply_world_euler_deg(arm, neck, 3.0, 0.0, 0.0)
        apply_world_euler_deg(arm, head, 1.5, 0.0, 0.0)

        l_hip = (18.0, -24.0, 4.0)
        r_hip = (4.0, 14.0, -10.0)
        set_leg_fk(arm, "Left", l_hip, 27.0, (-6.0, 0.0, 0.0), 0.0)
        set_leg_fk(arm, "Right", r_hip, 24.0, (-6.0, 0.0, 0.0), 0.0)

        def flatten_foot_world(side_name: str, yaw_deg: float) -> None:
            ft_pb = find_pb(arm, f"{side_name}Foot")
            if ft_pb is None:
                return
            bpy.context.view_layer.update()
            rest_w3 = arm.matrix_world.to_3x3() @ ft_pb.bone.matrix_local.to_3x3()
            new_w3 = Euler((0.0, 0.0, math.radians(yaw_deg)), "XYZ").to_matrix() @ rest_w3
            p_w3 = arm.matrix_world.to_3x3() @ ft_pb.parent.matrix.to_3x3()
            p_rest = arm.matrix_world.to_3x3() @ ft_pb.parent.bone.matrix_local.to_3x3()
            b_rest = arm.matrix_world.to_3x3() @ ft_pb.bone.matrix_local.to_3x3()
            basis = (p_rest.inverted() @ b_rest).inverted() @ p_w3.inverted() @ new_w3
            ft_pb.rotation_mode = "QUATERNION"
            ft_pb.rotation_quaternion = basis.to_quaternion()

        def side_min_z(tag: str) -> float:
            deps_t = bpy.context.evaluated_depsgraph_get()
            deps_t.update()
            mz = 999.0
            for bo in boot_objs:
                if not bo.name.endswith(f"_{tag}"):
                    continue
                ev = bo.evaluated_get(deps_t)
                me = ev.to_mesh()
                mw = ev.matrix_world
                for v in me.vertices:
                    z = (mw @ v.co).z
                    if z < mz:
                        mz = z
                ev.to_mesh_clear()
            return mz

        flatten_foot_world("Left", 10.0)
        flatten_foot_world("Right", -24.0)
        bpy.context.view_layer.update()
        lz = side_min_z("L")
        r_knee = 25.0
        for _ in range(18):
            rz = side_min_z("R")
            err = rz - lz
            if abs(err) < 0.0003:
                break
            r_knee = max(8.0, min(27.0, r_knee - err * 125.0))
            set_leg_fk(arm, "Right", r_hip, r_knee, (-6.0, 0.0, 0.0), 0.0)
            flatten_foot_world("Right", -24.0)
            bpy.context.view_layer.update()

        set_arm_dir_fk(arm, "Left", Vector((0.46, -0.34, -0.82)), Vector((-0.22, -0.95, 0.14)), Vector((-0.18, -0.97, 0.12)), Vector((-0.85, 0.0, 0.52)))
        set_arm_dir_fk(arm, "Right", Vector((-0.48, -0.26, -0.84)), Vector((0.18, -0.96, 0.14)), Vector((0.12, -0.98, 0.08)), Vector((0.92, 0.0, 0.38)))
        apply_fingers(arm, "Left", "forend_cup")
        apply_fingers(arm, "Right", "rifle_grip_trigger")
        ground_armature_to_floor(arm, boot_objs, 0.0)
        return

    if name == "Stride":
        apply_world_euler_deg(arm, hips, -2.0, 0.0, 8.0)
        apply_world_euler_deg(arm, sp, 3.0, 0.0, 4.0)
        apply_world_euler_deg(arm, sp1, 4.0, 0.0, 0.0)
        apply_world_euler_deg(arm, sp2, 5.5, 0.0, -4.0)
        apply_world_euler_deg(arm, neck, 3.0, 0.0, 3.0)
        apply_world_euler_deg(arm, head, 1.5, 0.0, 3.0)
        set_leg_fk(arm, "Left", (20.0, 0.0, 10.0), 22.0, (-10.0, 0.0, 0.0), 0.0)
        set_leg_fk(arm, "Right", (-24.0, 0.0, -5.0), 27.0, (-8.0, 0.0, 0.0), 24.0)
        set_arm_dir_fk(arm, "Left", Vector((0.32, 0.38, -0.87)), Vector((0.10, -0.65, -0.75)), Vector((0.02, -0.80, -0.60)), Vector((-1.0, 0.0, 0.0)))
        set_arm_dir_fk(arm, "Right", Vector((-0.40, -0.46, -0.79)), Vector((0.18, -0.86, 0.42)), Vector((0.14, -0.95, 0.25)), Vector((1.0, 0.0, 0.0)))
        apply_fingers(arm, "Left", "relaxed")
        apply_fingers(arm, "Right", "rifle_grip_trigger")
        ground_armature_to_floor(arm, boot_objs, 0.0)
        return

    if name == "Rifle ADS":
        apply_world_euler_deg(arm, hips, -1.5, 0.0, -22.0)
        apply_world_euler_deg(arm, sp, 4.0, 0.0, 4.0)
        apply_world_euler_deg(arm, sp1, 5.0, 0.0, 5.0)
        apply_world_euler_deg(arm, sp2, 5.0, 0.0, 5.0)
        apply_world_euler_deg(arm, neck, -2.0, -3.0, 4.0)
        apply_world_euler_deg(arm, head, 4.0, -6.0, 6.0)
        set_leg_fk(arm, "Left", (16.0, 0.0, 8.0), 24.0, (-6.0, 0.0, 0.0), 0.0)
        set_leg_fk(arm, "Right", (-16.0, 0.0, -8.0), 18.0, (-2.0, 0.0, 0.0), 12.0)
        set_arm_dir_fk(arm, "Left", Vector((0.26, -0.82, -0.50)), Vector((-0.44, -0.86, 0.28)), Vector((-0.35, -0.90, 0.20)), Vector((-0.6, 0.0, 0.8)))
        set_arm_dir_fk(arm, "Right", Vector((-0.48, -0.60, -0.64)), Vector((0.46, -0.78, 0.42)), Vector((0.22, -0.96, 0.16)), Vector((1.0, 0.0, 0.0)))
        apply_fingers(arm, "Left", "forend_cup")
        apply_fingers(arm, "Right", "rifle_grip_trigger")
        ground_armature_to_floor(arm, boot_objs, 0.0)


def eval_verts_and_polys(obj: bpy.types.Object, deps) -> tuple[list[Vector], list[tuple[int, ...]]]:
    ev = obj.evaluated_get(deps)
    me = ev.to_mesh()
    mw = ev.matrix_world
    pts = [mw @ v.co for v in me.vertices]
    polys = [tuple(p.vertices) for p in me.polygons]
    ev.to_mesh_clear()
    return pts, polys


def eval_verts(obj: bpy.types.Object, deps) -> list[Vector]:
    return eval_verts_and_polys(obj, deps)[0]


def eval_bvh(objs: list[bpy.types.Object], deps) -> BVHTree:
    verts, polys, off = [], [], 0
    for o in objs:
        if o is None or o.type != "MESH":
            continue
        pts, ps = eval_verts_and_polys(o, deps)
        verts.extend(pts)
        for p in ps:
            polys.append(tuple(i + off for i in p))
        off += len(pts)
    return BVHTree.FromPolygons(verts, polys)


def edge_stretch_stats(obj: bpy.types.Object, rest_lengths: list[float], deps) -> dict:
    pts = eval_verts(obj, deps)
    max_ratio = 0.0
    vals = []
    for e, rl in zip(obj.data.edges, rest_lengths):
        if rl < 0.001:
            continue
        r = (pts[e.vertices[0]] - pts[e.vertices[1]]).length / rl
        max_ratio = max(max_ratio, r)
        vals.append(r)
    vals.sort()
    return {
        "max_ratio": round(max_ratio, 3),
        "p99_ratio": round(vals[int(0.99 * (len(vals) - 1))], 3) if vals else 1.0,
        "min_ratio": round(vals[0], 3) if vals else 1.0,
    }


def main() -> None:
    master = DIST_DIR / "jax_okafor_master.blend"
    bpy.ops.wm.open_mainfile(filepath=str(master))
    arm = bpy.data.objects["JAX_RIG"]
    boot_objs = [o for o in bpy.data.collections["PART_06_GREAVES_KNEEPADS_BOOTS"].objects if o.type == "MESH" and o.name.startswith("Jax_Boot_")]
    head_objs = [o for o in bpy.data.collections["PART_01_HELMET_GASMASK_GOGGLES"].objects if o.type == "MESH"]
    vest_collar = [bpy.data.objects["Jax_Vest_Collar"]]
    pants = bpy.data.objects["Jax_BDU_CargoPants"]
    shirt = bpy.data.objects["Jax_BDU_Shirt"]
    groin = bpy.data.objects["Jax_Vest_GroinFlap"]
    duty_belt_objs = [o for o in bpy.data.collections["PART_05_BELT_THIGH_RIGS"].objects if o.type == "MESH" and o.name.startswith("Jax_DutyBelt_")]
    left_rig_objs = [o for o in bpy.data.collections["PART_05_BELT_THIGH_RIGS"].objects if o.type == "MESH" and o.name.startswith("Jax_LeftRig_") and "Hanger" not in o.name and "BeltCuff" not in o.name]
    right_rig_objs = [o for o in bpy.data.collections["PART_05_BELT_THIGH_RIGS"].objects if o.type == "MESH" and o.name.startswith("Jax_RightRig_") and "Hanger" not in o.name and "BeltCuff" not in o.name]
    greave_objs = [o for o in bpy.data.collections["PART_06_GREAVES_KNEEPADS_BOOTS"].objects if o.type == "MESH" and o.name.startswith(("Jax_Greave_", "Jax_KneeCap_", "Jax_KneePad_"))]

    soft_watch = [
        "Jax_Balaclava", "Jax_BDU_Shirt", "Jax_BDU_CargoPants",
        "Jax_Glove_L", "Jax_Glove_R",
        "Jax_LeftRig_HangerStrap", "Jax_RightRig_HangerStrap",
    ]
    rigid_watch = [
        ("Jax_Eyes", "mixamorig:Head"),
        ("Jax_OrbitalFacePatch", "mixamorig:Head"),
        ("Jax_Helmet_Shell", "mixamorig:Head"),
        ("Jax_Goggles_Lens", "mixamorig:Head"),
        ("Jax_Goggles_Frame", "mixamorig:Head"),
        ("Jax_GasMask_Facepiece", "mixamorig:Head"),
        ("Jax_GasMask_FilterCanister_L", "mixamorig:Head"),
        ("Jax_GasMask_PortCap_R", "mixamorig:Head"),
        ("Jax_Vest_CarrierBody", "mixamorig:Spine2"),
        ("Jax_Vest_Collar", "mixamorig:Spine2"),
        ("Jax_Vest_ShoulderPad_L", "mixamorig:Spine2"),
        ("Jax_Vest_ShoulderPad_R", "mixamorig:Spine2"),
        ("Jax_Vest_ShotgunShellStrip", "mixamorig:Spine2"),
        ("Jax_Vest_Carabiner_R", "mixamorig:Spine2"),
        ("Jax_Vest_RadioHandset_L", "mixamorig:Spine2"),
        ("Jax_Vest_RadioPTT_L", "mixamorig:Spine2"),
        ("Jax_Vest_RadioPouch_L", "mixamorig:Spine2"),
        ("Jax_Vest_BackDragHandle", "mixamorig:Spine2"),
        ("Jax_Vest_BackPouches", "mixamorig:Spine2"),
        ("Jax_Vest_GroinFlap", "mixamorig:Hips"),
        ("Jax_Vest_Pauldron_L", "mixamorig:LeftArm"),
        ("Jax_Vest_Pauldron_R", "mixamorig:RightArm"),
        ("Jax_Vest_ElbowPad_L", "mixamorig:LeftForeArm"),
        ("Jax_Vest_ElbowPad_R", "mixamorig:RightForeArm"),
        ("Jax_DutyBelt_Buckle", "mixamorig:Hips"),
        ("Jax_DutyBelt_Padding", "mixamorig:Hips"),
        ("Jax_LeftRig_BeltCuff", "mixamorig:Hips"),
        ("Jax_RightRig_BeltCuff", "mixamorig:Hips"),
        ("Jax_LeftRig_OlivePouchBody", "mixamorig:LeftUpLeg"),
        ("Jax_LeftRig_OliveFlapBuckle", "mixamorig:LeftUpLeg"),
        ("Jax_LeftRig_ThighUpper_Buckle", "mixamorig:LeftUpLeg"),
        ("Jax_LeftRig_ThighLower_Buckle", "mixamorig:LeftUpLeg"),
        ("Jax_RightRig_SlimBody", "mixamorig:RightUpLeg"),
        ("Jax_RightRig_SlimFlapBuckle", "mixamorig:RightUpLeg"),
        ("Jax_RightRig_ThighUpper_Buckle", "mixamorig:RightUpLeg"),
        ("Jax_RightRig_ThighLower_Buckle", "mixamorig:RightUpLeg"),
        ("Jax_KneeCap_Shell_L", "mixamorig:LeftLeg"),
        ("Jax_KneeCap_Shell_R", "mixamorig:RightLeg"),
        ("Jax_Greave_Shell_L", "mixamorig:LeftLeg"),
        ("Jax_Greave_Shell_R", "mixamorig:RightLeg"),
    ]

    deps = bpy.context.evaluated_depsgraph_get()
    rest_edges = {}
    for nm in soft_watch:
        o = bpy.data.objects.get(nm)
        if o:
            pts = eval_verts(o, deps)
            rest_edges[nm] = [(pts[e.vertices[0]] - pts[e.vertices[1]]).length for e in o.data.edges]

    rest_rigid = {}
    for nm, bn in rigid_watch:
        o = bpy.data.objects.get(nm)
        pb = arm.pose.bones.get(bn)
        if o and pb:
            bw = (arm.matrix_world @ pb.matrix).inverted()
            pts_r = eval_verts(o, deps)
            if nm.startswith("Jax_Vest_Pauldron_"):
                idxs = [i for i, p in enumerate(pts_r) if abs(p.x) >= 0.248]
            else:
                idxs = list(range(len(pts_r)))
            rest_rigid[nm] = (bn, [(i, bw @ pts_r[i]) for i in idxs])

    rest_pants_pts = eval_verts(pants, deps)
    crotch_ids = [i for i, p in enumerate(rest_pants_pts) if abs(p.x) < 0.032 and 0.72 <= p.z <= 0.88]
    rest_hips_z = (arm.matrix_world @ find_pb(arm, "Hips").matrix.translation).z
    rest_crotch_dz = min(rest_pants_pts[i].z for i in crotch_ids) - rest_hips_z if crotch_ids else -0.28

    rest_finger_pos = {}
    for side in ("Left", "Right"):
        for fn in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            pb = find_pb(arm, f"{side}Hand{fn}3")
            if pb:
                rest_finger_pos[f"{side}_{fn}"] = (arm.matrix_world @ pb.tail).copy()

    # Check 15/15 gloved fingers L & R
    deform_names = {b.name for b in arm.data.bones if b.use_deform}
    l_fbones = [bn for bn in deform_names if bn.startswith("mixamorig:LeftHand") and bn != "mixamorig:LeftHand"]
    r_fbones = [bn for bn in deform_names if bn.startswith("mixamorig:RightHand") and bn != "mixamorig:RightHand"]

    def driven_bones(obj, blist):
        used = {vg.name for vg in obj.vertex_groups}
        return sum(
            1 for bn in blist
            if bn in used and any(g.group == obj.vertex_groups[bn].index and g.weight > 0.25 for v in obj.data.vertices for g in v.groups)
        )

    glove_l = bpy.data.objects["Jax_Glove_L"]
    glove_r = bpy.data.objects["Jax_Glove_R"]
    fingers_l_driven = f"{driven_bones(glove_l, l_fbones)}/{len(l_fbones)}"
    fingers_r_driven = f"{driven_bones(glove_r, r_fbones)}/{len(r_fbones)}"
    assert fingers_l_driven == "15/15" and fingers_r_driven == "15/15"

    # WORLD_BAD_LR firewall across EVERY skinned mesh & vertex (|wx| > 0.025 m)
    world_bad_lr = []
    for o in bpy.data.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        gn = {vg.index: vg.name for vg in o.vertex_groups}
        mw = o.matrix_world
        bad_cnt = 0
        opp_bones: set[str] = set()
        for v in o.data.vertices:
            p = mw @ v.co
            if abs(p.x) <= 0.025:
                continue
            opp_key = "Right" if p.x > 0.0 else "Left"
            opp_w = 0.0
            for g in v.groups:
                bn = gn.get(g.group, "")
                if f":{opp_key}" in bn and g.weight > 1e-4:
                    opp_w += g.weight
                    opp_bones.add(bn)
            if opp_w >= 0.05:
                bad_cnt += 1
        if bad_cnt > 0:
            world_bad_lr.append({"object": o.name, "bad_verts": bad_cnt, "opp_bones": sorted(opp_bones)})
    assert len(world_bad_lr) == 0, f"CRITICAL WORLD_BAD_LR FAILURE: {world_bad_lr}"
    print("[stress] WORLD_BAD_LR check PASSED (count=0)")

    audit: dict = {
        "world_bad_lr": world_bad_lr,
        "world_bad_lr_count": 0,
        "fingers_driven_L": fingers_l_driven,
        "fingers_driven_R": fingers_r_driven,
        "poses": {},
        "all_passed": True,
    }

    for pose_name in ("T-Pose", "Combat Idle", "Deep Crouch", "Stride", "Rifle ADS"):
        apply_pose(arm, pose_name, boot_objs)
        deps.update()

        boot_min_z = min(p.z for o in boot_objs for p in eval_verts(o, deps))
        boot_l_min_z = min(p.z for o in boot_objs if o.name.endswith("_L") for p in eval_verts(o, deps))
        boot_r_min_z = min(p.z for o in boot_objs if o.name.endswith("_R") for p in eval_verts(o, deps))

        # Deformed BVH overlaps
        pants_bvh = eval_bvh([pants], deps)
        groin_bvh = eval_bvh([groin], deps)
        belt_bvh = eval_bvh(duty_belt_objs, deps)
        lrig_bvh = eval_bvh(left_rig_objs, deps)
        rrig_bvh = eval_bvh(right_rig_objs, deps)
        greave_bvh = eval_bvh(greave_objs, deps)
        collar_bvh = eval_bvh(vest_collar, deps)
        helmet_gasmask_bvh = eval_bvh([o for o in head_objs if o.name != "Jax_Balaclava"], deps)

        groin_belt_ov = len(groin_bvh.overlap(belt_bvh))
        groin_pants_ov = len(groin_bvh.overlap(pants_bvh))
        lrig_pants_ov = len(lrig_bvh.overlap(pants_bvh))
        rrig_pants_ov = len(rrig_bvh.overlap(pants_bvh))
        greave_pants_ov = len(greave_bvh.overlap(pants_bvh))
        collar_head_ov = len(collar_bvh.overlap(helmet_gasmask_bvh))

        # Crotch spike check
        ppts = eval_verts(pants, deps)
        hips_z = (arm.matrix_world @ find_pb(arm, "Hips").matrix.translation).z
        crotch_min_z = min(ppts[i].z for i in crotch_ids) if crotch_ids else 0.0
        crotch_spike_m = (crotch_min_z - hips_z) - rest_crotch_dz

        # Soft edge stretch
        stretch = {}
        worst_stretch = 1.0
        for nm, rl in rest_edges.items():
            o = bpy.data.objects.get(nm)
            if o:
                st = edge_stretch_stats(o, rl, deps)
                stretch[nm] = st
                worst_stretch = max(worst_stretch, st["p99_ratio"])

        # Rigid bone drift
        rigid_drift_mm = {}
        worst_drift_mm = 0.0
        for nm, (bn, local_ref) in rest_rigid.items():
            o = bpy.data.objects.get(nm)
            pb = arm.pose.bones.get(bn)
            if o and pb:
                bw = arm.matrix_world @ pb.matrix
                cur = eval_verts(o, deps)
                md = max((cur[i] - (bw @ lp)).length for i, lp in local_ref) * 1000.0
                rigid_drift_mm[nm] = round(md, 5)
                worst_drift_mm = max(worst_drift_mm, md)

        # Wrist glove continuity
        gl_pts = eval_verts(glove_l, deps)
        gr_pts = eval_verts(glove_r, deps)
        wc_l = eval_verts(bpy.data.objects["Jax_BDU_WristCuff_L"], deps)
        wc_r = eval_verts(bpy.data.objects["Jax_BDU_WristCuff_R"], deps)
        lh_w = arm.matrix_world @ find_pb(arm, "LeftHand").head
        rh_w = arm.matrix_world @ find_pb(arm, "RightHand").head
        wrist_gap = {
            "glove_L": round(min((p - lh_w).length for p in gl_pts) * 1000.0, 2),
            "glove_R": round(min((p - rh_w).length for p in gr_pts) * 1000.0, 2),
            "cuff_L": round(min((p - lh_w).length for p in wc_l) * 1000.0, 2),
            "cuff_R": round(min((p - rh_w).length for p in wc_r) * 1000.0, 2),
        }

        finger_move_mm = {}
        if pose_name != "T-Pose":
            for side in ("Left", "Right"):
                h_inv = (arm.matrix_world @ find_pb(arm, f"{side}Hand").matrix).inverted()
                for fn in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
                    pb = find_pb(arm, f"{side}Hand{fn}3")
                    if pb:
                        cur_l = h_inv @ (arm.matrix_world @ pb.tail)
                        rest_l = (arm.matrix_world @ find_pb(arm, f"{side}Hand").bone.matrix_local).inverted() @ rest_finger_pos[f"{side}_{fn}"]
                        finger_move_mm[f"{side}_{fn}"] = round((cur_l - rest_l).length * 1000.0, 2)

        stance_check = None
        if pose_name == "Deep Crouch":
            lhip_w = arm.matrix_world @ find_pb(arm, "LeftUpLeg").head
            lk_w = arm.matrix_world @ find_pb(arm, "LeftLeg").head
            lf_w = arm.matrix_world @ find_pb(arm, "LeftFoot").head
            lt_w = arm.matrix_world @ find_pb(arm, "LeftToeBase").head
            rhip_w = arm.matrix_world @ find_pb(arm, "RightUpLeg").head
            rk_w = arm.matrix_world @ find_pb(arm, "RightLeg").head
            rf_w = arm.matrix_world @ find_pb(arm, "RightFoot").head
            rt_w = arm.matrix_world @ find_pb(arm, "RightToeBase").head
            head_pb = find_pb(arm, "Head")
            head_rest_inv = (arm.matrix_world.to_3x3() @ head_pb.bone.matrix_local.to_3x3()).inverted()
            head_fwd_w = (arm.matrix_world.to_3x3() @ head_pb.matrix.to_3x3() @ (head_rest_inv @ Vector((0.0, -1.0, 0.0)))).normalized()

            heel_toe = {}
            for side_tag in ("L", "R"):
                so = bpy.data.objects[f"Jax_Boot_Outsole_{side_tag}"]
                spts_b = eval_verts(so, deps)
                ys_s = sorted(p.y for p in spts_b)
                ymid = 0.5 * (ys_s[0] + ys_s[-1])
                heel_toe[side_tag] = {
                    "toe_min_z_m": round(min(p.z for p in spts_b if p.y < ymid), 5),
                    "heel_min_z_m": round(min(p.z for p in spts_b if p.y >= ymid), 5),
                }
            spread_x = lf_w.x - rf_w.x
            stagger_y = rf_w.y - lf_w.y
            stance_check = {
                "left_hip_x_m": round(lhip_w.x, 4), "left_knee_x_m": round(lk_w.x, 4),
                "left_foot_xy_m": [round(lf_w.x, 4), round(lf_w.y, 4)],
                "left_toe_xy_m": [round(lt_w.x, 4), round(lt_w.y, 4)],
                "right_hip_x_m": round(rhip_w.x, 4), "right_knee_x_m": round(rk_w.x, 4),
                "right_foot_xy_m": [round(rf_w.x, 4), round(rf_w.y, 4)],
                "right_toe_xy_m": [round(rt_w.x, 4), round(rt_w.y, 4)],
                "spread_x_m": round(spread_x, 4), "stagger_y_m": round(stagger_y, 4),
                "boot_outsole_heel_toe_z": heel_toe,
                "head_world_fwd": [round(head_fwd_w.x, 4), round(head_fwd_w.y, 4), round(head_fwd_w.z, 4)],
                "knees_not_crossed": bool(lk_w.x > lhip_w.x and lk_w.x >= lf_w.x - 0.04 and rk_w.x < rhip_w.x),
            }
            print("[stress] Deep Crouch stance_check:", json.dumps(stance_check))

        stance_ok = True
        if stance_check is not None:
            stance_ok = (
                stance_check["spread_x_m"] >= 0.36
                and abs(stance_check["stagger_y_m"]) >= 0.24
                and stance_check["knees_not_crossed"]
                and all(
                    abs(stance_check["boot_outsole_heel_toe_z"][t]["toe_min_z_m"]) <= 0.003
                    and abs(stance_check["boot_outsole_heel_toe_z"][t]["heel_min_z_m"]) <= 0.003
                    for t in ("L", "R")
                )
                and -0.08 <= stance_check["head_world_fwd"][2] <= 0.02
            )

        passed = (
            boot_min_z >= -0.008
            and crotch_spike_m >= -0.08
            and worst_drift_mm <= 0.005
            and worst_stretch <= 2.4
            and groin_belt_ov == 0
            and groin_pants_ov == 0
            and lrig_pants_ov == 0
            and rrig_pants_ov == 0
            and greave_pants_ov == 0
            and collar_head_ov == 0
            and stance_ok
        )
        if not passed:
            audit["all_passed"] = False

        pose_entry = {
            "passed": passed,
            "boot_z_min_m": round(boot_min_z, 5),
            "boot_l_z_min_m": round(boot_l_min_z, 5),
            "boot_r_z_min_m": round(boot_r_min_z, 5),
            "groin_belt_overlaps": groin_belt_ov,
            "groin_pants_overlaps": groin_pants_ov,
            "left_rig_pants_overlaps": lrig_pants_ov,
            "right_rig_pants_overlaps": rrig_pants_ov,
            "greave_pants_overlaps": greave_pants_ov,
            "collar_head_overlaps": collar_head_ov,
            "hips_z_m": round(hips_z, 4),
            "crotch_min_z_m": round(crotch_min_z, 4),
            "crotch_dz_vs_rest_m": round(crotch_spike_m, 4),
            "worst_rigid_drift_mm": round(worst_drift_mm, 5),
            "rigid_drift_mm": rigid_drift_mm,
            "worst_p99_edge_stretch": round(worst_stretch, 3),
            "edge_stretch": stretch,
            "wrist_gap_mm": wrist_gap,
            "finger_curl_mm": finger_move_mm,
        }
        if stance_check is not None:
            pose_entry["stance_check"] = stance_check
        audit["poses"][pose_name] = pose_entry
        print(
            f"[stress] {pose_name:12s} PASS={passed} boot_L/R={boot_l_min_z:.4f}/{boot_r_min_z:.4f} "
            f"gB/gP/lR/rR/grv/col={groin_belt_ov}/{groin_pants_ov}/{lrig_pants_ov}/{rrig_pants_ov}/{greave_pants_ov}/{collar_head_ov} "
            f"rigid={worst_drift_mm:.5f}mm p99_str={worst_stretch:.3f}"
        )

    # Save pose test blend in grounded heroic Deep Crouch
    apply_pose(arm, "Deep Crouch", boot_objs)
    pose_blend = DIST_DIR / "jax_okafor_pose_test.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(pose_blend), compress=True)
    out_json = ASSEMBLY_DIR / "pose_test_metrics.json"
    out_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[stress] SAVED {pose_blend} & {out_json} (all_passed={audit['all_passed']})")
    sys.stdout.flush()
    os._exit(0 if audit["all_passed"] else 1)


if __name__ == "__main__":
    main()
