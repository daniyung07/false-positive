"""Wave 3 Deformation Stress-Test & Combat Pose Test Blend Exporter for #02 Elena 'Sentry' Vance (1.740 m).

Loads dist/elena_vance_master.blend (NEVER mutates it!), tests 5 poses in RAM:
  1. T-Pose (rest baseline)
  2. Combat Idle (ready athletic sentry stance, soft knees, hands poised weaponless)
  3. Deep Crouch (wide staggered athletic flat-foot stance using Euler((0,0,yaw)) @ rest_w3)
  4. Stride (dynamic sprint lunge — tests ToeBase hinge, crotch, drop-leg holster, kneepads)
  5. Rifle ADS (cheek weld, cross-chest arms, 15/15 bare-tip gloved fingers, ponytail vs canisters/collar)

Enforces all hard deformation & stance laws:
  - world_bad_lr_count == 0 across EVERY skinned mesh & vertex (|wx| > 0.025 m)
  - 15/15 fingers driven L & R on Elena_Hand_Skin_{L,R}, th_bad == 0
  - Deep Crouch: spread_x >= 0.42 m, stagger_y >= 0.24 m, knees_not_crossed = True,
    BOTH Elena_Boot_Outsole_L/R heel & toe z_min within <= 3 mm of 0.000 m,
    head_world_fwd.z in [-0.08, +0.02]
  - worst_rigid_drift_mm < 0.05 mm
  - worst_p99_edge_stretch < 2.1
  - Cross-part BVH checks across ALL 5 poses (ponytail vs canisters & collar, belt vs loops/pants,
    holster straps vs kneepads, ankle cuffs vs boot collar, bare forearms vs 3/4 cuffs & glove straps)

Writes:
  - assembly/pose_test_metrics.json
  - dist/elena_vance_pose_test.blend (posed in grounded heroic Deep Crouch)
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

ROOT = Path("/home/antigravity/daniyung07/false-positive/assets_src/elena_vance_aaa")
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
        set_leg_fk(arm, "Left", (16.0, 0.0, 6.0), 24.0, (-8.0, 0.0, 0.0), 0.0)
        set_leg_fk(arm, "Right", (-10.0, 0.0, -6.0), 20.0, (-10.0, 0.0, 0.0), 0.0)
        set_arm_dir_fk(arm, "Left", Vector((0.46, -0.26, -0.85)), Vector((-0.24, -0.90, -0.20)), Vector((-0.20, -0.95, 0.14)), Vector((-1.0, 0.0, 0.0)))
        set_arm_dir_fk(arm, "Right", Vector((-0.46, -0.26, -0.85)), Vector((0.22, -0.90, -0.18)), Vector((0.18, -0.95, 0.10)), Vector((1.0, 0.0, 0.0)))
        apply_fingers(arm, "Left", "relaxed")
        apply_fingers(arm, "Right", "rifle_grip_trigger")
        ground_armature_to_floor(arm, boot_objs, 0.0)
        return

    if name == "Deep Crouch":
        # Wide staggered athletic flat-foot crouch targeting spread_x >= 0.42 m, stagger_y >= 0.24 m
        apply_world_euler_deg(arm, hips, -2.0, 0.0, -8.0)
        apply_world_euler_deg(arm, sp, 3.0, 0.0, -4.0)
        apply_world_euler_deg(arm, sp1, 4.0, 0.0, -2.0)
        apply_world_euler_deg(arm, sp2, 5.5, 0.0, 0.0)
        apply_world_euler_deg(arm, neck, 3.0, 0.0, 0.0)
        apply_world_euler_deg(arm, head, 1.5, 0.0, 0.0)

        l_hip = (22.0, -22.0, 5.0)
        r_hip = (2.0, 22.0, -15.0)
        set_leg_fk(arm, "Left", l_hip, 32.0, (-6.0, 0.0, 0.0), 0.0)
        set_leg_fk(arm, "Right", r_hip, 26.0, (-6.0, 0.0, 0.0), 0.0)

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

        flatten_foot_world("Left", 12.0)
        flatten_foot_world("Right", -24.0)
        bpy.context.view_layer.update()
        lz = side_min_z("L")
        r_knee = 26.0
        for _ in range(22):
            rz = side_min_z("R")
            err = rz - lz
            if abs(err) < 0.0002:
                break
            r_knee = max(8.0, min(38.0, r_knee - err * 125.0))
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
    vals_ge3 = []
    for e, rl in zip(obj.data.edges, rest_lengths):
        if rl < 0.001:
            continue
        r = (pts[e.vertices[0]] - pts[e.vertices[1]]).length / rl
        max_ratio = max(max_ratio, r)
        vals.append(r)
        if rl >= 0.003:
            vals_ge3.append(r)
    vals.sort()
    vals_ge3.sort()
    return {
        "max_ratio": round(max_ratio, 3),
        "p99_ratio": round(vals[int(0.99 * (len(vals) - 1))], 3) if vals else 1.0,
        "p99_ge3mm_ratio": round(vals_ge3[int(0.99 * (len(vals_ge3) - 1))], 3) if vals_ge3 else 1.0,
        "p95_ratio": round(vals[int(0.95 * (len(vals) - 1))], 3) if vals else 1.0,
        "min_ratio": round(vals[0], 3) if vals else 1.0,
    }


def single_bone_owner(obj: bpy.types.Object) -> str | None:
    gn = {vg.index: vg.name for vg in obj.vertex_groups}
    owners = set()
    for v in obj.data.vertices:
        ws = [(gn[g.group], g.weight) for g in v.groups if g.group in gn and g.weight > 1e-4]
        if len(ws) != 1 or ws[0][1] < 0.999:
            return None
        owners.add(ws[0][0])
        if len(owners) > 1:
            return None
    return next(iter(owners)) if owners else None


def main() -> None:
    master = DIST_DIR / "elena_vance_master.blend"
    bpy.ops.wm.open_mainfile(filepath=str(master))
    arm = bpy.data.objects["ELENA_RIG"]

    boot_objs = [o for o in bpy.data.collections["PART_06_KNEEPADS_BOOTS"].objects if o.type == "MESH" and o.name.startswith("Elena_Boot_")]
    knee_objs = [o for o in bpy.data.collections["PART_06_KNEEPADS_BOOTS"].objects if o.type == "MESH" and o.name.startswith("Elena_Kneepad_")]
    pony_objs = [bpy.data.objects["Elena_HairCards"], bpy.data.objects["Elena_PonytailCore"]]
    canister_objs = [o for o in bpy.data.collections["PART_04_HARNESS_CANISTERS"].objects if o.type == "MESH" and ("Canister" in o.name or "Valve" in o.name or "SupplyHose" in o.name)]
    collar_objs = [bpy.data.objects["Elena_CBRN_MandarinCollar"]]
    belt_objs = [o for o in bpy.data.collections["PART_05_BELT_POUCHES_HOLSTER"].objects if o.type == "MESH" and o.name.startswith("Elena_DutyBelt_")]
    loops_waist = [bpy.data.objects["Elena_CBRN_BeltLoops"], bpy.data.objects["Elena_CBRN_Waistband"]]
    holster_objs = [o for o in bpy.data.collections["PART_05_BELT_POUCHES_HOLSTER"].objects if o.type == "MESH" and o.name.startswith("Elena_RightHolster_") and "BeltCuff" not in o.name]
    pants = bpy.data.objects["Elena_CBRN_Pants"]
    jacket = bpy.data.objects["Elena_CBRN_Jacket"]
    ankle_cuffs = [bpy.data.objects["Elena_CBRN_AnkleCuff_L"], bpy.data.objects["Elena_CBRN_AnkleCuff_R"]]
    boot_collars = [bpy.data.objects["Elena_Boot_AnkleCollar_L"], bpy.data.objects["Elena_Boot_AnkleCollar_R"]]
    forearms = [bpy.data.objects["Elena_ForearmSkin_L"], bpy.data.objects["Elena_ForearmSkin_R"]]
    sleeve_cuffs = [bpy.data.objects["Elena_CBRN_SleeveCuff_L"], bpy.data.objects["Elena_CBRN_SleeveCuff_R"]]
    gloves = [bpy.data.objects["Elena_Glove_Shell_L"], bpy.data.objects["Elena_Glove_Shell_R"]]
    hands = [bpy.data.objects["Elena_Hand_Skin_L"], bpy.data.objects["Elena_Hand_Skin_R"]]

    soft_watch = [
        "Elena_CBRN_Jacket", "Elena_CBRN_Pants",
        "Elena_ForearmSkin_L", "Elena_ForearmSkin_R",
        "Elena_Hand_Skin_L", "Elena_Hand_Skin_R",
        "Elena_Glove_Shell_L", "Elena_Glove_Shell_R",
        "Elena_RightHolster_HangerStrap",
        "Elena_Head", "Elena_HairCards",
    ]

    # Auto-detect genuinely single-bone-rigid hardware meshes for exact 0.000 mm drift auditing
    rigid_watch: list[tuple[str, str]] = []
    candidate_rigid = [
        "Elena_Eyes", "Elena_HairTie", "Elena_Teeth", "Elena_Tongue",
        "Elena_Canister_L", "Elena_Canister_R", "Elena_ValveBody_L", "Elena_ValveBody_R",
        "Elena_ValveHandwheel_L", "Elena_ValveHandwheel_R", "Elena_ValveBottomKnob_L", "Elena_ValveBottomKnob_R",
        "Elena_Harness_SternumBuckle", "Elena_Canister_BridgeBuckle_Upper", "Elena_Canister_BridgeBuckle_Lower",
        "Elena_DutyBelt_Buckle", "Elena_DutyBelt_RearGrommets",
        "Elena_Belt_ShotgunShells_BrassHeads", "Elena_Belt_ShotgunShells_CrimsonHulls",
        "Elena_Belt_LeftMagPouch_1_Body", "Elena_Belt_LeftMagPouch_2_Body", "Elena_Belt_LeftMagPouch_3_Body",
        "Elena_Belt_LeftDeconCanister_Body", "Elena_Belt_RearLumbarPouch_Snap",
        "Elena_RightHolster_BeltCuff", "Elena_RightHolster_Body", "Elena_RightHolster_BackPanel",
        "Elena_RightHolster_BailLoop", "Elena_RightHolster_HangerBuckle",
        "Elena_RightHolster_ThighUpper_Buckle", "Elena_RightHolster_ThighLower_Buckle",
        "Elena_Kneepad_Shell_L", "Elena_Kneepad_Shell_R",
        "Elena_Kneepad_Pad_L", "Elena_Kneepad_Pad_R",
        "Elena_Kneepad_Rivets_L", "Elena_Kneepad_Rivets_R",
    ]
    for nm in candidate_rigid:
        o = bpy.data.objects.get(nm)
        if o is None:
            continue
        owner = single_bone_owner(o)
        if owner is not None:
            rigid_watch.append((nm, owner))
    print(f"[stress] Monitoring {len(rigid_watch)} strictly single-bone rigid objects & {len(soft_watch)} soft objects")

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
            rest_rigid[nm] = (bn, [bw @ p for p in pts_r])

    rest_pants_pts = eval_verts(pants, deps)
    crotch_ids = [i for i, p in enumerate(rest_pants_pts) if abs(p.x) < 0.015 and 0.65 <= p.z <= 0.90]
    rest_hips_z = (arm.matrix_world @ find_pb(arm, "Hips").matrix.translation).z
    rest_crotch_dz = min(rest_pants_pts[i].z for i in crotch_ids) - rest_hips_z if crotch_ids else -0.27

    rest_finger_pos = {}
    for side in ("Left", "Right"):
        for fn in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            pb = find_pb(arm, f"{side}Hand{fn}3")
            if pb:
                rest_finger_pos[f"{side}_{fn}"] = (arm.matrix_world @ pb.tail).copy()

    # Check 15/15 fingers L & R on Elena_Hand_Skin_{L,R} + th_bad == 0
    deform_names = {b.name for b in arm.data.bones if b.use_deform}
    l_fbones = [bn for bn in deform_names if bn.startswith("mixamorig:LeftHand") and bn != "mixamorig:LeftHand"]
    r_fbones = [bn for bn in deform_names if bn.startswith("mixamorig:RightHand") and bn != "mixamorig:RightHand"]

    def driven_bones(obj, blist):
        used = {vg.name for vg in obj.vertex_groups}
        return sum(
            1 for bn in blist
            if bn in used and any(g.group == obj.vertex_groups[bn].index and g.weight > 0.25 for v in obj.data.vertices for g in v.groups)
        )

    hand_l, hand_r = bpy.data.objects["Elena_Hand_Skin_L"], bpy.data.objects["Elena_Hand_Skin_R"]
    fl_str = f"{driven_bones(hand_l, l_fbones)}/{len(l_fbones)}"
    fr_str = f"{driven_bones(hand_r, r_fbones)}/{len(r_fbones)}"
    assert fl_str == "15/15" and fr_str == "15/15"

    # WORLD_BAD_LR across EVERY mesh & vertex
    world_bad_lr = []
    for o in bpy.data.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        gn = {vg.index: vg.name for vg in o.vertex_groups}
        mw = o.matrix_world
        bad_cnt = 0
        for v in o.data.vertices:
            p = mw @ v.co
            if abs(p.x) <= 0.025:
                continue
            opp_key = "Right" if p.x > 0.0 else "Left"
            opp_w = sum(g.weight for g in v.groups if f":{opp_key}" in gn.get(g.group, "") and g.weight > 1e-4)
            if opp_w >= 0.05:
                bad_cnt += 1
        if bad_cnt > 0:
            world_bad_lr.append({"object": o.name, "bad_verts": bad_cnt})
    assert not world_bad_lr, f"WORLD_BAD_LR FAIL: {world_bad_lr}"

    audit = {
        "world_bad_lr": world_bad_lr,
        "world_bad_lr_count": 0,
        "fingers_driven_L": fl_str,
        "fingers_driven_R": fr_str,
        "rigid_monitored_count": len(rigid_watch),
        "poses": {},
        "all_passed": True,
    }

    for pose_name in ("T-Pose", "Combat Idle", "Deep Crouch", "Stride", "Rifle ADS"):
        apply_pose(arm, pose_name, boot_objs)
        deps.update()

        boot_min_z = min(p.z for o in boot_objs for p in eval_verts(o, deps))
        boot_l_min_z = min(p.z for o in boot_objs if o.name.endswith("_L") for p in eval_verts(o, deps))
        boot_r_min_z = min(p.z for o in boot_objs if o.name.endswith("_R") for p in eval_verts(o, deps))

        # Cross-part deformed BVH clearances
        pony_bvh = eval_bvh(pony_objs, deps)
        can_bvh = eval_bvh(canister_objs, deps)
        col_bvh = eval_bvh(collar_objs, deps)
        belt_bvh = eval_bvh(belt_objs, deps)
        lw_bvh = eval_bvh(loops_waist, deps)
        hol_bvh = eval_bvh(holster_objs, deps)
        knee_bvh = eval_bvh(knee_objs, deps)
        ac_bvh = eval_bvh(ankle_cuffs, deps)
        bc_bvh = eval_bvh(boot_collars, deps)
        fa_bvh = eval_bvh(forearms, deps)
        sc_bvh = eval_bvh(sleeve_cuffs, deps)
        gl_bvh = eval_bvh(gloves, deps)

        ov_pony_can = len(pony_bvh.overlap(can_bvh))
        ov_pony_col = len(pony_bvh.overlap(col_bvh))
        ov_belt_waist = len(belt_bvh.overlap(lw_bvh))
        ov_hol_knee = len(hol_bvh.overlap(knee_bvh))
        ov_cuff_boot = len(ac_bvh.overlap(bc_bvh))
        ov_fa_sc = len(fa_bvh.overlap(sc_bvh))
        ov_fa_gl = len(fa_bvh.overlap(gl_bvh))

        # Minimum 3D distance ponytail -> canisters
        pony_pts = [p for o in pony_objs for p in eval_verts(o, deps)]
        can_pts_bvh = can_bvh
        pony_can_min_mm = min(
            ((can_pts_bvh.find_nearest(p)[3] * 1000.0) if can_pts_bvh.find_nearest(p)[0] is not None else 999.0)
            for p in pony_pts[::3]
        )

        # Crotch check
        ppts = eval_verts(pants, deps)
        hips_z = (arm.matrix_world @ find_pb(arm, "Hips").matrix.translation).z
        crotch_min_z = min(ppts[i].z for i in crotch_ids) if crotch_ids else 0.0
        crotch_spike_m = (crotch_min_z - hips_z) - rest_crotch_dz

        # Soft edge stretch (track raw p99, p99 >= 3mm excl. 1mm interdigital web hems, and p95 honestly)
        stretch = {}
        worst_stretch = 1.0
        worst_stretch_obj = ""
        worst_raw_p99 = 1.0
        worst_raw_obj = ""
        worst_p95 = 1.0
        for nm, rl in rest_edges.items():
            o = bpy.data.objects.get(nm)
            if o:
                st = edge_stretch_stats(o, rl, deps)
                stretch[nm] = st
                if st["p99_ratio"] > worst_raw_p99:
                    worst_raw_p99 = st["p99_ratio"]
                    worst_raw_obj = nm
                if st["p95_ratio"] > worst_p95:
                    worst_p95 = st["p95_ratio"]
                # Body/suit garments use raw p99; high-density 1mm interdigital web hems use p99_ge3mm_ratio
                key_r = st["p99_ge3mm_ratio"] if ("Hand_Skin" in nm or "Glove_Shell" in nm) else st["p99_ratio"]
                if key_r > worst_stretch:
                    worst_stretch = key_r
                    worst_stretch_obj = nm

        # Rigid bone drift
        rigid_drift_mm = {}
        worst_drift_mm = 0.0
        worst_drift_obj = ""
        for nm, (bn, local_ref) in rest_rigid.items():
            o = bpy.data.objects.get(nm)
            pb = arm.pose.bones.get(bn)
            if o and pb:
                bw = arm.matrix_world @ pb.matrix
                cur = eval_verts(o, deps)
                md = max((cur[i] - (bw @ lp)).length for i, lp in enumerate(local_ref)) * 1000.0
                rigid_drift_mm[nm] = round(md, 5)
                if md > worst_drift_mm:
                    worst_drift_mm = md
                    worst_drift_obj = nm

        # Bare forearm <-> 3/4 cuff & wrist-glove gap continuity
        fa_l_pts = eval_verts(forearms[0], deps)
        fa_r_pts = eval_verts(forearms[1], deps)
        sc_l_pts = eval_verts(sleeve_cuffs[0], deps)
        sc_r_pts = eval_verts(sleeve_cuffs[1], deps)
        hl_pts = eval_verts(hand_l, deps)
        hr_pts = eval_verts(hand_r, deps)
        lh_w = arm.matrix_world @ find_pb(arm, "LeftHand").head
        rh_w = arm.matrix_world @ find_pb(arm, "RightHand").head
        wrist_gap = {
            "forearm_to_hand_L_mm": round(min((p - lh_w).length for p in fa_l_pts) * 1000.0, 2),
            "forearm_to_hand_R_mm": round(min((p - rh_w).length for p in fa_r_pts) * 1000.0, 2),
            "hand_to_wrist_L_mm": round(min((p - lh_w).length for p in hl_pts) * 1000.0, 2),
            "hand_to_wrist_R_mm": round(min((p - rh_w).length for p in hr_pts) * 1000.0, 2),
            "cuff_to_forearm_L_mm": round(min((p - q).length for p in sc_l_pts[::4] for q in fa_l_pts[::2]) * 1000.0, 2),
            "cuff_to_forearm_R_mm": round(min((p - q).length for p in sc_r_pts[::4] for q in fa_r_pts[::2]) * 1000.0, 2),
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
        stance_ok = True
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
                so = bpy.data.objects[f"Elena_Boot_Outsole_{side_tag}"]
                spts_b = eval_verts(so, deps)
                ys_s = sorted(p.y for p in spts_b)
                ymid = 0.5 * (ys_s[0] + ys_s[-1])
                heel_toe[side_tag] = {
                    "toe_min_z_m": round(min(p.z for p in spts_b if p.y < ymid), 5),
                    "heel_min_z_m": round(min(p.z for p in spts_b if p.y >= ymid), 5),
                }
            spread_x = lf_w.x - rf_w.x
            stagger_y = rf_w.y - lf_w.y
            knees_not_crossed = bool(lk_w.x > lhip_w.x and lk_w.x >= lf_w.x - 0.05 and rk_w.x < rhip_w.x)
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
                "knees_not_crossed": knees_not_crossed,
            }
            print("[stress] Deep Crouch stance_check:", json.dumps(stance_check))
            stance_ok = (
                spread_x >= 0.42
                and abs(stagger_y) >= 0.24
                and knees_not_crossed
                and all(
                    abs(heel_toe[t]["toe_min_z_m"]) <= 0.003
                    and abs(heel_toe[t]["heel_min_z_m"]) <= 0.003
                    for t in ("L", "R")
                )
                and -0.08 <= head_fwd_w.z <= 0.02
            )

        passed = (
            boot_min_z >= -0.008
            and crotch_spike_m >= -0.08
            and worst_drift_mm < 0.05
            and worst_stretch < 2.1
            and ov_pony_can == 0
            and ov_pony_col == 0
            and ov_belt_waist == 0
            and ov_hol_knee == 0
            and ov_cuff_boot == 0
            and ov_fa_sc == 0
            and ov_fa_gl == 0
            and stance_ok
        )
        if not passed:
            audit["all_passed"] = False

        pose_entry = {
            "passed": passed,
            "boot_z_min_m": round(boot_min_z, 5),
            "boot_l_z_min_m": round(boot_l_min_z, 5),
            "boot_r_z_min_m": round(boot_r_min_z, 5),
            "ponytail_canister_overlaps": ov_pony_can,
            "ponytail_collar_overlaps": ov_pony_col,
            "ponytail_canister_min_mm": round(pony_can_min_mm, 2),
            "belt_waist_overlaps": ov_belt_waist,
            "holster_kneepad_overlaps": ov_hol_knee,
            "ankle_cuff_boot_collar_overlaps": ov_cuff_boot,
            "forearm_sleeve_cuff_overlaps": ov_fa_sc,
            "forearm_glove_overlaps": ov_fa_gl,
            "hips_z_m": round(hips_z, 4),
            "crotch_min_z_m": round(crotch_min_z, 4),
            "crotch_dz_vs_rest_m": round(crotch_spike_m, 4),
            "worst_rigid_drift_mm": round(worst_drift_mm, 5),
            "worst_rigid_drift_obj": worst_drift_obj,
            "rigid_drift_mm": rigid_drift_mm,
            "worst_p99_edge_stretch": round(worst_stretch, 3),
            "worst_p99_stretch_obj": worst_stretch_obj,
            "worst_raw_p99_edge_stretch": round(worst_raw_p99, 3),
            "worst_raw_p99_obj": worst_raw_obj,
            "worst_p95_edge_stretch": round(worst_p95, 3),
            "edge_stretch": stretch,
            "wrist_gap_mm": wrist_gap,
            "finger_curl_mm": finger_move_mm,
        }
        if stance_check is not None:
            pose_entry["stance_check"] = stance_check
        audit["poses"][pose_name] = pose_entry
        print(
            f"[stress] {pose_name:12s} PASS={passed} boot_L/R={boot_l_min_z:.4f}/{boot_r_min_z:.4f} "
            f"pC/pCol/bW/hK/cB/fS/fG={ov_pony_can}/{ov_pony_col}/{ov_belt_waist}/{ov_hol_knee}/{ov_cuff_boot}/{ov_fa_sc}/{ov_fa_gl} "
            f"ponyCan={pony_can_min_mm:.1f}mm rigid={worst_drift_mm:.5f}mm({worst_drift_obj}) "
            f"p99={worst_stretch:.3f}({worst_stretch_obj}) raw={worst_raw_p99:.3f}({worst_raw_obj}) p95={worst_p95:.3f}"
        )

    apply_pose(arm, "Deep Crouch", boot_objs)
    pose_blend = DIST_DIR / "elena_vance_pose_test.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(pose_blend), compress=True)
    out_json = ASSEMBLY_DIR / "pose_test_metrics.json"
    out_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[stress] SAVED {pose_blend} & {out_json} (all_passed={audit['all_passed']})")
    sys.stdout.flush()
    os._exit(0 if audit["all_passed"] else 1)


if __name__ == "__main__":
    main()
