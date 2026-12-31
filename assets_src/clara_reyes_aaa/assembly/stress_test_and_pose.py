"""Wave 3 Deformation Stress-Test & Combat Pose Test Blend Exporter for Dr. Clara Reyes (Blender 5.3.1).

Loads dist/clara_reyes_master.blend (NEVER mutates it!), tests 5 poses in RAM:
  1. T-Pose (rest baseline)
  2. Combat Idle (ready stance, soft knees, slight forward lean, relaxed weaponless hands)
  3. Deep Crouch (heroic wide staggered low-ready tactical stance — stresses DQ pelvic crotch firewall,
     coat skirt over thighs, kneepads lower strap, flat boots)
  4. Stride (asymmetric sprint lunge — stresses boot ToeBase hinge, coat skirt, shoulders, harness)
  5. Rifle ADS (cheek weld, cross-chest arms, 15-bone rifle_grip_trigger + forend_cup curls)

Enforces Marcus v4.1 flat-foot & stance laws:
  - Euler((0, 0, yaw)) @ rest_w3 horizontal rest-bone foot orientation (NEVER hardcode target_y.z!)
  - Verified UpLeg abduction signs (spread_x >= 0.34 m, stagger_y >= 0.20 m, knees tracking outward over toes, 0 crossed legs)
  - BOTH Boot_Outsole_L/R heel & toe z_min within <= 3 mm of 0.000 m
  - Level/chin-tucked gaze (head_world_fwd.z in [-0.08, +0.02])
  - collar_poke_verts == 0 across ALL poses
  - rigid_drift <= 0.005 mm
  - 0 lab-coat thigh poke-throughs & 0 kneepad lower-strap pants poke-throughs in Deep Crouch & Stride

Writes:
  - assembly/deformation_audit.json
  - dist/clara_reyes_pose_test.blend (posed in grounded heroic Deep Crouch for render_11_pose_combat_test.png)
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path("/home/antigravity/daniyung07/false-positive/assets_src/clara_reyes_aaa")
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
    ul = find_pb(arm, f"{side}UpLeg")
    ll = find_pb(arm, f"{side}Leg")
    ft = find_pb(arm, f"{side}Foot")
    tb = find_pb(arm, f"{side}ToeBase")
    apply_local_euler_deg(ul, hip_deg[0], hip_deg[1], hip_deg[2])
    apply_local_euler_deg(ll, -abs(knee_deg), 0.0, 0.0)
    apply_local_euler_deg(ft, ankle_deg[0], ankle_deg[1], ankle_deg[2])
    apply_local_euler_deg(tb, toe_deg, 0.0, 0.0)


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
    local_shift = rest_w3.inverted() @ Vector((0.0, 0.0, dz))
    hips.location += local_shift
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
        set_leg_fk(arm, "Left", (18.0, 0.0, 4.0), 26.0, (-8.0, 0.0, 0.0), 0.0)
        set_leg_fk(arm, "Right", (-10.0, 0.0, -6.0), 22.0, (-12.0, 0.0, 0.0), 0.0)
        set_arm_dir_fk(arm, "Left", Vector((0.40, -0.30, -0.86)), Vector((-0.30, -0.88, -0.25)), Vector((-0.25, -0.94, 0.15)), Vector((-1.0, 0.0, 0.0)))
        set_arm_dir_fk(arm, "Right", Vector((-0.36, -0.22, -0.90)), Vector((0.22, -0.90, -0.22)), Vector((0.22, -0.95, 0.10)), Vector((1.0, 0.0, 0.0)))
        apply_fingers(arm, "Left", "relaxed")
        apply_fingers(arm, "Right", "rifle_grip_trigger")
        ground_armature_to_floor(arm, boot_objs, 0.0)
        return

    if name == "Deep Crouch":
        # Heroic Wide Low-Ready Tactical Stance (calibrated to 1.70m Clara; Marcus v4.1 flat-foot & stance laws)
        apply_world_euler_deg(arm, hips, 10.0, 0.0, -16.0)
        apply_world_euler_deg(arm, sp, 4.0, 0.0, 5.0)
        apply_world_euler_deg(arm, sp1, 4.0, 0.0, 5.0)
        apply_world_euler_deg(arm, sp2, 3.0, 0.0, 6.0)
        # Level chin-tucked gaze: head_world_fwd.z in [-0.08, +0.02]
        apply_world_euler_deg(arm, neck, 3.0, 0.0, 0.0)
        apply_world_euler_deg(arm, head, 2.5, 0.0, 0.0)

        # Left foot forward (-Y) & abducted outward (+X); Right foot staggered back (+Y) & abducted outward (-X)
        l_hip = (38.0, -34.0, -1.5)
        r_hip = (16.0, 14.0, -9.0)
        set_leg_fk(arm, "Left", l_hip, 44.0, (-6.0, 0.0, 0.0), 0.0)
        set_leg_fk(arm, "Right", r_hip, 40.0, (-6.0, 0.0, 0.0), 0.0)

        def flatten_foot_world(side_name: str, yaw_deg: float) -> None:
            ft_pb = find_pb(arm, f"{side_name}Foot")
            if ft_pb is None:
                return
            bpy.context.view_layer.update()
            # Marcus v4.1 law: Euler((0,0,yaw)) @ rest_w3 keeps heel & toe dead-flat on Z=0.000m!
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

        flatten_foot_world("Left", 8.0)
        flatten_foot_world("Right", -26.0)
        bpy.context.view_layer.update()
        lz = side_min_z("L")
        r_knee = 40.0
        for _ in range(14):
            rz = side_min_z("R")
            err = rz - lz
            if abs(err) < 0.0004:
                break
            r_knee = max(12.0, min(85.0, r_knee - err * 130.0))
            set_leg_fk(arm, "Right", r_hip, r_knee, (-6.0, 0.0, 0.0), 0.0)
            flatten_foot_world("Right", -26.0)
            bpy.context.view_layer.update()

        # Low-ready tactical guard arms (strong elbows, forearms clear of chest rig/radio/shears!)
        set_arm_dir_fk(arm, "Left", Vector((0.48, -0.34, -0.81)), Vector((-0.24, -0.94, 0.14)), Vector((-0.18, -0.97, 0.12)), Vector((-0.85, 0.0, 0.52)))
        set_arm_dir_fk(arm, "Right", Vector((-0.46, -0.24, -0.85)), Vector((0.18, -0.95, 0.12)), Vector((0.12, -0.98, 0.08)), Vector((0.92, 0.0, 0.38)))
        apply_fingers(arm, "Left", "forend_cup")
        apply_fingers(arm, "Right", "rifle_grip_trigger")
        ground_armature_to_floor(arm, boot_objs, 0.0)
        return

    if name == "Stride":
        apply_world_euler_deg(arm, hips, 10.0, 0.0, 8.0)
        apply_world_euler_deg(arm, sp, 5.0, 0.0, -4.0)
        apply_world_euler_deg(arm, sp1, 5.0, 0.0, -5.0)
        apply_world_euler_deg(arm, sp2, 5.0, 0.0, -5.0)
        apply_world_euler_deg(arm, neck, 2.0, 0.0, 3.0)
        apply_world_euler_deg(arm, head, 1.0, 0.0, 3.0)
        set_leg_fk(arm, "Left", (42.0, 0.0, 3.0), 26.0, (-14.0, 0.0, 0.0), 0.0)
        set_leg_fk(arm, "Right", (-30.0, 0.0, -4.0), 46.0, (-8.0, 0.0, 0.0), 28.0)
        set_arm_dir_fk(arm, "Left", Vector((0.24, 0.42, -0.88)), Vector((0.08, -0.65, -0.75)), Vector((0.0, -0.80, -0.60)), Vector((-1.0, 0.0, 0.0)))
        set_arm_dir_fk(arm, "Right", Vector((-0.22, -0.52, -0.83)), Vector((0.18, -0.86, 0.42)), Vector((0.14, -0.95, 0.25)), Vector((1.0, 0.0, 0.0)))
        apply_fingers(arm, "Left", "relaxed")
        apply_fingers(arm, "Right", "rifle_grip_trigger")
        ground_armature_to_floor(arm, boot_objs, 0.0)
        return

    if name == "Rifle ADS":
        apply_world_euler_deg(arm, hips, 0.0, 0.0, -24.0)
        apply_world_euler_deg(arm, sp, 4.0, 0.0, 4.0)
        apply_world_euler_deg(arm, sp1, 5.0, 0.0, 5.0)
        apply_world_euler_deg(arm, sp2, 5.0, 0.0, 5.0)
        apply_world_euler_deg(arm, neck, -2.0, -4.0, 4.0)
        apply_world_euler_deg(arm, head, 4.0, -8.0, 6.0)
        set_leg_fk(arm, "Left", (22.0, 0.0, 6.0), 28.0, (-6.0, 0.0, 0.0), 0.0)
        set_leg_fk(arm, "Right", (-16.0, 0.0, -6.0), 18.0, (-2.0, 0.0, 0.0), 12.0)
        set_arm_dir_fk(arm, "Left", Vector((0.24, -0.82, -0.52)), Vector((-0.45, -0.85, 0.28)), Vector((-0.35, -0.90, 0.20)), Vector((-0.6, 0.0, 0.8)))
        set_arm_dir_fk(arm, "Right", Vector((-0.46, -0.60, -0.64)), Vector((0.46, -0.78, 0.42)), Vector((0.22, -0.96, 0.16)), Vector((1.0, 0.0, 0.0)))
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
    pts, _ = eval_verts_and_polys(obj, deps)
    return pts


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
        cur = (pts[e.vertices[0]] - pts[e.vertices[1]]).length
        r = cur / rl
        if r > max_ratio:
            max_ratio = r
        vals.append(r)
    vals.sort()
    return {
        "max_ratio": round(max_ratio, 3),
        "p99_ratio": round(vals[int(0.99 * (len(vals) - 1))], 3) if vals else 1.0,
        "min_ratio": round(vals[0], 3) if vals else 1.0,
    }


def main() -> None:
    master = DIST_DIR / "clara_reyes_master.blend"
    bpy.ops.wm.open_mainfile(filepath=str(master))
    arm = bpy.data.objects["CLARA_RIG"]
    boot_objs = [o for o in bpy.data.collections["PART_08_COMBAT_BOOTS"].objects if o.type == "MESH"]

    soft_watch = [
        "Clara_HeadHairNeck", "Scrubs_Torso", "LabCoat_Body", "LabCoat_Sleeve_L", "LabCoat_Sleeve_R",
        "Forearm_Bare_L", "Forearm_Bare_R", "Clara_Hand_Skin_L", "Clara_Hand_Skin_R",
        "Clara_Glove_Shell_L", "Clara_Glove_Shell_R", "Pants_MainShell",
        "Kneepad_Gusset_L", "Kneepad_Gusset_R", "Kneepad_StrapLower_L", "Kneepad_StrapLower_R",
    ]
    rigid_watch = [
        ("Clara_Eyes", "mixamorig:Head"),
        ("Clara_HairBunCore", "mixamorig:Head"),
        ("Resp_FacepieceShell", "mixamorig:Spine2"),
        ("Harness_Panel_L", "mixamorig:Spine2"),
        ("Harness_FastexBuckles", "mixamorig:Spine2"),
        ("BP_MainBody", "mixamorig:Spine2"),
        ("BP_IV_Bag", "mixamorig:Spine2"),
        ("Watch_Case_L", "mixamorig:LeftForeArm"),
        ("Pants_ThighBuckle_R_Upper", "mixamorig:RightUpLeg"),
        ("Kneepad_Shell_L", "mixamorig:LeftLeg"),
        ("Kneepad_Shell_R", "mixamorig:RightLeg"),
        ("Clara_Glove_KnuckleGuard_L", "mixamorig:LeftHand"),
        ("Clara_Glove_KnuckleGuard_R", "mixamorig:RightHand"),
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
            rest_rigid[nm] = (bn, [bw @ p for p in eval_verts(o, deps)])

    pants = bpy.data.objects["Pants_MainShell"]
    rest_pants_pts = eval_verts(pants, deps)
    crotch_ids = [i for i, p in enumerate(rest_pants_pts) if abs(p.x) < 0.052 and 0.69 <= p.z <= 0.79]
    rest_hips_z = (arm.matrix_world @ find_pb(arm, "Hips").matrix.translation).z
    rest_crotch_dz = min(rest_pants_pts[i].z for i in crotch_ids) - rest_hips_z if crotch_ids else -0.20

    rest_finger_pos = {}
    for side in ("Left", "Right"):
        for fn in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            pb = find_pb(arm, f"{side}Hand{fn}3")
            if pb:
                rest_finger_pos[f"{side}_{fn}"] = (arm.matrix_world @ pb.tail).copy()

    # Pre-identify coat skirt poly indices (rest Z < 0.88) for pose-time thigh poke-through check
    coat_body = bpy.data.objects["LabCoat_Body"]
    coat_mw = coat_body.matrix_world
    coat_skirt_verts = {v.index for v in coat_body.data.vertices if (coat_mw @ v.co).z < 0.88}
    coat_skirt_polys = [p.index for p in coat_body.data.polygons if all(vi in coat_skirt_verts for vi in p.vertices)]
    pants_thigh_objs = [
        o for o in bpy.data.collections["PART_06_TACTICAL_PANTS"].objects
        if o.type == "MESH" and o.name in (
            "Pants_MainShell", "Pants_ThighCargo_L_Body", "Pants_ThighCargo_L_Flap",
            "Pants_ThighStrap_R_Upper", "Pants_ThighStrap_R_Lower",
            "Pants_ThighBuckle_R_Upper", "Pants_ThighBuckle_R_Lower",
        )
    ]

    # Hard WORLD_BAD_LR check on rest T-Pose across ALL skinned meshes (zero wrong-side limb weighting!)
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
            if abs(p.x) <= 0.020:
                continue
            opp_key = "Right" if p.x > 0.0 else "Left"
            opp_w = 0.0
            for g in v.groups:
                bn = gn.get(g.group, "")
                if f":{opp_key}" in bn and g.weight > 1e-4:
                    opp_w += g.weight
                    opp_bones.add(bn)
            if opp_w >= 0.08:
                bad_cnt += 1
        if bad_cnt > 0:
            world_bad_lr.append({"object": o.name, "bad_verts": bad_cnt, "opp_bones": sorted(opp_bones)})
    assert len(world_bad_lr) == 0, f"CRITICAL WORLD_BAD_LR FAILURE: {world_bad_lr}"
    print(f"[stress] WORLD_BAD_LR check PASSED (count=0)")

    audit: dict = {"world_bad_lr": world_bad_lr, "world_bad_lr_count": 0, "poses": {}, "all_passed": True}
    for pose_name in ("T-Pose", "Combat Idle", "Deep Crouch", "Stride", "Rifle ADS"):
        apply_pose(arm, pose_name, boot_objs)
        deps.update()

        boot_min_z = min(p.z for o in boot_objs for p in eval_verts(o, deps))
        boot_l_min_z = min(p.z for o in boot_objs if o.name.endswith("_L") for p in eval_verts(o, deps))
        boot_r_min_z = min(p.z for o in boot_objs if o.name.endswith("_R") for p in eval_verts(o, deps))

        # Collar poke-through check (rays toward lower neck/clavicle excluding open front scrubs V-neck!)
        collar_poke_count = 0
        hm_obj = bpy.data.objects.get("Clara_HeadHairNeck")
        if hm_obj:
            scene_now = bpy.context.scene
            sp2_pb = find_pb(arm, "Spine2")
            nk_pb = find_pb(arm, "Neck")
            torso_c = arm.matrix_world @ ((sp2_pb.tail + nk_pb.head) * 0.5) if (sp2_pb and nk_pb) else Vector((0, 0, 1.42))
            sp2_w3 = (arm.matrix_world.to_3x3() @ sp2_pb.matrix.to_3x3()) if sp2_pb else Matrix.Identity(3)
            sp2_rest_inv = (arm.matrix_world.to_3x3() @ sp2_pb.bone.matrix_local.to_3x3()).inverted() if sp2_pb else Matrix.Identity(3)
            t_rot = sp2_w3 @ sp2_rest_inv
            fwd_w = (t_rot @ Vector((0, -1, 0))).normalized()
            right_w = (t_rot @ Vector((-1, 0, 0))).normalized()
            up_w = (t_rot @ Vector((0, 0, 1))).normalized()
            hm_rest = hm_obj.data.vertices
            hm_mw = hm_obj.matrix_world
            ray_dirs = [
                -fwd_w,
                fwd_w,
                (-fwd_w * 0.866 + right_w * 0.5).normalized(),
                (-fwd_w * 0.866 - right_w * 0.5).normalized(),
            ]
            for d_in in ray_dirs:
                side_ax = d_in.cross(up_w)
                if side_ax.length < 1e-4:
                    continue
                side_ax.normalize()
                for iu in range(-100, 101, 7):
                    for iz in range(-45, 18, 7):
                        tgt = torso_c + side_ax * (iu / 1000.0) + up_w * (iz / 1000.0)
                        hit, _loc, _nrm, idx, obj, _mat = scene_now.ray_cast(deps, tgt - d_in * 0.45, d_in, distance=0.70)
                        if hit and obj == hm_obj:
                            poly = hm_obj.data.polygons[idx]
                            pr = hm_mw @ poly.center
                            # Exclude intentionally exposed open scrubs V-neck (front) and bare neck above collar rim (Z >= 1.418)
                            in_vneck = (pr.y < 0.015 and abs(pr.x) < 0.062 and pr.z > (1.345 + abs(pr.x) * 1.15))
                            if not in_vneck and pr.z < 1.415:
                                collar_poke_count += 1

        # Lab-coat skirt vs thigh/pants overlap check in deformed pose!
        cpts, cpolys = eval_verts_and_polys(coat_body, deps)
        skirt_bvh = BVHTree.FromPolygons(cpts, [cpolys[pi] for pi in coat_skirt_polys])
        pants_bvh_pose = eval_bvh(pants_thigh_objs, deps)
        coat_thigh_overlaps = len(skirt_bvh.overlap(pants_bvh_pose))

        # Kneepad lower-strap vs Pants_MainShell overlap check in deformed pose!
        pants_main_bvh_pose = eval_bvh([pants], deps)
        kp_lower_bvh = eval_bvh([bpy.data.objects["Kneepad_StrapLower_L"], bpy.data.objects["Kneepad_StrapLower_R"]], deps)
        kp_strap_lower_overlaps = len(kp_lower_bvh.overlap(pants_main_bvh_pose))

        # Crotch spike check
        ppts = eval_verts(pants, deps)
        hips_z = (arm.matrix_world @ find_pb(arm, "Hips").matrix.translation).z
        crotch_min_z = min(ppts[i].z for i in crotch_ids) if crotch_ids else 0.0
        crotch_spike_m = (crotch_min_z - hips_z) - rest_crotch_dz

        # Soft stretch
        stretch = {}
        worst_stretch = 1.0
        for nm, rl in rest_edges.items():
            o = bpy.data.objects.get(nm)
            if o:
                st = edge_stretch_stats(o, rl, deps)
                stretch[nm] = st
                if st["p99_ratio"] > worst_stretch:
                    worst_stretch = st["p99_ratio"]

        # Rigid bone drift
        rigid_drift_mm = {}
        worst_drift_mm = 0.0
        for nm, (bn, local_ref) in rest_rigid.items():
            o = bpy.data.objects.get(nm)
            pb = arm.pose.bones.get(bn)
            if o and pb:
                bw = arm.matrix_world @ pb.matrix
                cur = eval_verts(o, deps)
                md = max((cur[i] - (bw @ local_ref[i])).length for i in range(len(cur))) * 1000.0
                rigid_drift_mm[nm] = round(md, 5)
                worst_drift_mm = max(worst_drift_mm, md)

        # Wrist seam gaps
        gl_l = eval_verts(bpy.data.objects["Clara_Glove_Shell_L"], deps)
        fa_l = eval_verts(bpy.data.objects["Forearm_Bare_L"], deps)
        gl_r = eval_verts(bpy.data.objects["Clara_Glove_Shell_R"], deps)
        fa_r = eval_verts(bpy.data.objects["Forearm_Bare_R"], deps)
        lh_w = arm.matrix_world @ find_pb(arm, "LeftHand").head
        rh_w = arm.matrix_world @ find_pb(arm, "RightHand").head
        wrist_gap = {
            "glove_L": round(min((p - lh_w).length for p in gl_l) * 1000.0, 2),
            "glove_R": round(min((p - rh_w).length for p in gl_r) * 1000.0, 2),
            "forearm_L": round(min((p - lh_w).length for p in fa_l) * 1000.0, 2),
            "forearm_R": round(min((p - rh_w).length for p in fa_r) * 1000.0, 2),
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
            head_fwd_local = head_rest_inv @ Vector((0.0, -1.0, 0.0))
            head_fwd_w = (arm.matrix_world.to_3x3() @ head_pb.matrix.to_3x3() @ head_fwd_local).normalized()

            heel_toe = {}
            for side_tag in ("L", "R"):
                so = bpy.data.objects[f"Boot_Outsole_{side_tag}"]
                spts = eval_verts(so, deps)
                sys_sorted = sorted(p.y for p in spts)
                ymid = 0.5 * (sys_sorted[0] + sys_sorted[-1])
                heel_toe[side_tag] = {
                    "toe_min_z_m": round(min(p.z for p in spts if p.y < ymid), 5),
                    "heel_min_z_m": round(min(p.z for p in spts if p.y >= ymid), 5),
                }
            spread_x = lf_w.x - rf_w.x
            stagger_y = rf_w.y - lf_w.y
            stance_check = {
                "left_hip_x_m": round(lhip_w.x, 4),
                "left_knee_x_m": round(lk_w.x, 4),
                "left_foot_xy_m": [round(lf_w.x, 4), round(lf_w.y, 4)],
                "left_toe_xy_m": [round(lt_w.x, 4), round(lt_w.y, 4)],
                "right_hip_x_m": round(rhip_w.x, 4),
                "right_knee_x_m": round(rk_w.x, 4),
                "right_foot_xy_m": [round(rf_w.x, 4), round(rf_w.y, 4)],
                "right_toe_xy_m": [round(rt_w.x, 4), round(rt_w.y, 4)],
                "spread_x_m": round(spread_x, 4),
                "stagger_y_m": round(stagger_y, 4),
                "boot_outsole_heel_toe_z": heel_toe,
                "head_world_fwd": [round(head_fwd_w.x, 4), round(head_fwd_w.y, 4), round(head_fwd_w.z, 4)],
            }
            print("[stress] Deep Crouch stance_check:", json.dumps(stance_check))
            assert spread_x >= 0.34, f"Deep Crouch spread_x {spread_x:.3f} < 0.34 m"
            assert lf_w.y < rf_w.y and abs(stagger_y) >= 0.20, f"Deep Crouch stagger_y {stagger_y:.3f} invalid"
            assert lk_w.x > lhip_w.x and lk_w.x >= lf_w.x - 0.04, f"Left knee alignment invalid: hip={lhip_w.x:.3f} knee={lk_w.x:.3f} foot={lf_w.x:.3f}"
            assert rk_w.x < rhip_w.x, f"Right knee alignment invalid: hip={rhip_w.x:.3f} knee={rk_w.x:.3f}"
            for st_tag in ("L", "R"):
                assert abs(heel_toe[st_tag]["toe_min_z_m"]) <= 0.003, f"Boot_{st_tag} toe_min_z out of range: {heel_toe[st_tag]}"
                assert abs(heel_toe[st_tag]["heel_min_z_m"]) <= 0.003, f"Boot_{st_tag} heel_min_z out of range: {heel_toe[st_tag]}"
            assert -0.08 <= head_fwd_w.z <= 0.02, f"Head fwd.z {head_fwd_w.z:.4f} outside [-0.08, +0.02]"

        passed = (
            boot_min_z >= -0.008
            and collar_poke_count == 0
            and crotch_spike_m >= -0.08
            and worst_drift_mm <= 0.005
            and worst_stretch <= 2.4
            and coat_thigh_overlaps == 0
            and kp_strap_lower_overlaps == 0
        )
        if not passed:
            audit["all_passed"] = False

        pose_entry = {
            "passed": passed,
            "boot_z_min_m": round(boot_min_z, 5),
            "boot_l_z_min_m": round(boot_l_min_z, 5),
            "boot_r_z_min_m": round(boot_r_min_z, 5),
            "collar_poke_verts": collar_poke_count,
            "coat_skirt_thigh_overlaps": coat_thigh_overlaps,
            "kneepad_strap_lower_overlaps": kp_strap_lower_overlaps,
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
            f"collar={collar_poke_count} coat_ov={coat_thigh_overlaps} kp_ov={kp_strap_lower_overlaps} "
            f"rigid={worst_drift_mm:.5f}mm p99_str={worst_stretch:.3f}"
        )

    # Save pose test blend in heroic Deep Crouch for render_11_pose_combat_test.png
    apply_pose(arm, "Deep Crouch", boot_objs)
    pose_blend = DIST_DIR / "clara_reyes_pose_test.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(pose_blend), compress=True)
    out_json = ASSEMBLY_DIR / "deformation_audit.json"
    out_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[stress] SAVED {pose_blend} & {out_json} (all_passed={audit['all_passed']})")
    sys.stdout.flush()
    assert audit["all_passed"], "One or more poses failed deformation stress test!"
    os._exit(0)


if __name__ == "__main__":
    main()
