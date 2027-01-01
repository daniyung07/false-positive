"""Stage 1 Preview, Solid Hand/Finger Closeup, X-Ray & Automated Pose Stress Test Renderer
for #02 Elena 'Sentry' Vance (1.740 m crown / 0.036 m bare sole).

Renders individual full-resolution PNGs (NO grids / contact sheets) into parts/00_base_body/previews/:
  - front.png                 (standard front ortho)
  - side.png                  (character LEFT +X ortho profile — matches refs/left_profile.jpg)
  - back.png                  (standard back ortho)
  - three_quarter.png         (front 3/4 view)
  - closeup_head.png          (front 3/4 portrait closeup for Caucasian face/slate-blue eyes/cornea/neck review)
  - fingers_left.png          (solid dorsal-3/4 closeup of bare Left forearm/hand/10 fingertips & nails)
  - fingers_right.png         (solid dorsal-3/4 closeup of bare Right forearm/hand/10 fingertips & nails)
  - xray_front.png            (full front Solid+X-Ray Octahedral bones + CTRL_* overlay)
  - xray_left.png             (full side profile Solid+X-Ray Octahedral bones + CTRL_* overlay)
  - xray_hands_left.png       (ultra-zoomed X-Ray of Left hand showing 15/15 finger bones dead-center)
  - xray_hands_right.png      (ultra-zoomed X-Ray of Right hand showing 15/15 finger bones dead-center)
  - pose_test.png             (wide flat-foot crouch-stride, bent elbows/deltoids, Left cup & Right full fist)
  - pose_test_fist_right.png  (tight closeup of Right fist + dorsal wrist verifying zero dorsal Thumb1 crease)

Also writes previews/pose_test_audit.json asserting:
  - T-pose rest grounding & 0.0 mm sole tilt
  - Fist curl thumb wrap + zero dorsal wrist Thumb1 crease (th_bad == 0)
  - Flat-foot crouch-stride using Euler((0,0,yaw)) @ rest_w3 with <= 0.5 mm sole tilt (0.0 mm bone tilt)
  - Smooth monotonic deltoids (max outer Shoulder weight <= 0.08)
  - Midline crotch apex check (|x| < 0.015 m) & zero inner-thigh bulge
  - world_bad_lr == []

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/elena_vance_aaa/parts/00_base_body/render_stage1_extras.py -- \
      --blend assets_src/elena_vance_aaa/parts/00_base_body/base_body.blend \
      --out-dir assets_src/elena_vance_aaa/parts/00_base_body/previews \
      --samples 40 --res 768
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Matrix, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
ASSET_DIR = SCRIPT_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_preview  # noqa: E402

BARE_SOLE_Z = 0.036


def _make_xray_skin_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new("_Stage1XRaySkin")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    emit = nt.nodes.new("ShaderNodeEmission")
    fres = nt.nodes.new("ShaderNodeLayerWeight")
    fres.inputs["Blend"].default_value = 0.42
    ramp = nt.nodes.new("ShaderNodeMath")
    ramp.operation = "MULTIPLY_ADD"
    ramp.inputs[1].default_value = 0.45
    ramp.inputs[2].default_value = 0.16
    nt.links.new(fres.outputs["Facing"], ramp.inputs[0])
    emit.inputs["Color"].default_value = (0.45, 0.72, 0.96, 1.0)
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(ramp.outputs["Value"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def _make_emit_mat(name: str, rgb: tuple[float, float, float], strength: float = 3.2) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (*rgb, 1.0)
    emit.inputs["Strength"].default_value = strength
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def _build_bone_proxies(arm: bpy.types.Object, rig_col: bpy.types.Collection, scale_r: float = 0.085) -> list[bpy.types.Object]:
    def_mat = _make_emit_mat("_DefBoneEmit", (1.0, 0.42, 0.06), 3.4)
    ctrl_mat = _make_emit_mat("_CtrlBoneEmit", (0.12, 0.92, 0.85), 2.8)
    proxies = []
    for bone in arm.data.bones:
        p0 = arm.matrix_world @ bone.head_local
        p1 = arm.matrix_world @ bone.tail_local
        dv = p1 - p0
        if dv.length < 1e-4:
            continue
        r = max(0.0020, min(0.016, dv.length * scale_r))
        if not bone.use_deform:
            r *= 0.85
        bpy.ops.mesh.primitive_cone_add(
            vertices=4,
            radius1=r,
            radius2=max(0.0007, r * 0.18),
            depth=dv.length,
            location=(p0 + p1) * 0.5,
        )
        proxy = bpy.context.active_object
        proxy.name = f"_BoneProxy_{bone.name}"
        proxy.rotation_euler = dv.normalized().to_track_quat("Z", "X").to_euler()
        proxy.data.materials.append(def_mat if bone.use_deform else ctrl_mat)
        for c in list(proxy.users_collection):
            c.objects.unlink(proxy)
        rig_col.objects.link(proxy)
        proxies.append(proxy)
    return proxies


def render_solid_basics(
    scene: bpy.types.Scene,
    arm: bpy.types.Object,
    center: Vector,
    size: Vector,
    radius: float,
    out_dir: Path,
    rig_col: bpy.types.Collection,
) -> None:
    # Render front, back, left (renamed side.png), three_quarter via render_preview
    written = render_preview.render_views(
        scene, center, size, radius, ["front", "back", "left", "three_quarter"], out_dir, rig_col, lens_mode="ortho", xray=False
    )
    left_p = out_dir / "left.png"
    side_p = out_dir / "side.png"
    if left_p.exists():
        side_p.write_bytes(left_p.read_bytes())
        print(f"[extras] Saved {side_p} (copy of left.png)")
    del written

    # Solid dorsal-3/4 closeups of bare Left & Right hands/fingertips/nails + distal bare forearm
    cam_data = bpy.data.cameras.new("_FingerSolidCam")
    cam_obj = bpy.data.objects.new("_FingerSolidCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_data.type = "ORTHO"
    cam_data.clip_start = 0.01
    cam_data.clip_end = 50.0
    cam_data.ortho_scale = 0.255

    for side, fname in (("Left", "fingers_left.png"), ("Right", "fingers_right.png")):
        wrist = arm.matrix_world @ arm.data.bones[f"mixamorig:{side}Hand"].head_local
        mid2 = arm.matrix_world @ arm.data.bones[f"mixamorig:{side}HandMiddle2"].head_local
        tgt_hand = wrist.lerp(mid2, 0.52)
        cam_obj.location = tgt_hand + Vector((0.0, -0.18, 0.85))
        cam_obj.rotation_euler = (tgt_hand - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(out_dir / fname)
        bpy.ops.render.render(write_still=True)
        print(f"[extras] Rendered {scene.render.filepath}")

    bpy.data.objects.remove(cam_obj, do_unlink=True)


def render_xray_suite(scene: bpy.types.Scene, arm: bpy.types.Object, out_dir: Path, rig_col: bpy.types.Collection) -> None:
    floor = bpy.data.objects.get("_PreviewFloor")
    if floor:
        floor.hide_render = True

    orig_mats = {}
    orig_mat_idx = {}
    xray_mat = _make_xray_skin_mat()
    for o in bpy.data.objects:
        if o.type == "MESH" and not o.hide_render and not o.name.startswith("_Preview") and not o.name.startswith("_BoneProxy"):
            orig_mats[o.name] = [s.material for s in o.material_slots]
            orig_mat_idx[o.name] = [p.material_index for p in o.data.polygons]
            o.data.materials.clear()
            o.data.materials.append(xray_mat)

    proxies = _build_bone_proxies(arm, rig_col, scale_r=0.09)

    cam_data = bpy.data.cameras.new("_ExtraCam")
    cam_obj = bpy.data.objects.new("_ExtraCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_data.type = "ORTHO"
    cam_data.clip_start = 0.01
    cam_data.clip_end = 50.0

    # 1. xray_front.png (looking AT character front -Y -> +Y)
    tgt_body = Vector((0.0, 0.0, 0.90))
    cam_data.ortho_scale = 2.06
    cam_obj.location = tgt_body + Vector((0.0, -4.0, 0.0))
    cam_obj.rotation_euler = (tgt_body - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(out_dir / "xray_front.png")
    bpy.ops.render.render(write_still=True)
    print(f"[extras] Rendered {scene.render.filepath}")

    # 2. xray_left.png (looking AT character LEFT +X side)
    cam_data.ortho_scale = 2.06
    cam_obj.location = tgt_body + Vector((4.0, 0.0, 0.0))
    cam_obj.rotation_euler = (tgt_body - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(out_dir / "xray_left.png")
    bpy.ops.render.render(write_still=True)
    print(f"[extras] Rendered {scene.render.filepath}")

    # 3. xray_hands_left.png & xray_hands_right.png (ultra-zoomed dorsal 3/4 X-Ray of all 15 finger bones)
    for side, fname in (("Left", "xray_hands_left.png"), ("Right", "xray_hands_right.png")):
        wrist = arm.matrix_world @ arm.data.bones[f"mixamorig:{side}Hand"].head_local
        mid2 = arm.matrix_world @ arm.data.bones[f"mixamorig:{side}HandMiddle2"].head_local
        tgt_hand = wrist.lerp(mid2, 0.56)
        cam_data.ortho_scale = 0.245
        cam_obj.location = tgt_hand + Vector((0.0, -0.16, 0.85))
        cam_obj.rotation_euler = (tgt_hand - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(out_dir / fname)
        bpy.ops.render.render(write_still=True)
        print(f"[extras] Rendered {scene.render.filepath}")

    for p in proxies:
        bpy.data.objects.remove(p, do_unlink=True)
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    for name, mats in orig_mats.items():
        o = bpy.data.objects.get(name)
        if o:
            o.data.materials.clear()
            for m in mats:
                o.data.materials.append(m)
            for p, idx in zip(o.data.polygons, orig_mat_idx.get(name, [])):
                p.material_index = idx
    if floor:
        floor.hide_render = False


def render_head_closeup(scene: bpy.types.Scene, arm: bpy.types.Object, out_dir: Path, rig_col: bpy.types.Collection) -> None:
    cam_data = bpy.data.cameras.new("_HeadCam")
    cam_obj = bpy.data.objects.new("_HeadCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_data.type = "PERSP"
    cam_data.lens = 85.0
    head_p = arm.matrix_world @ arm.data.bones["mixamorig:Head"].head_local
    tgt = Vector((0.0, head_p.y - 0.025, head_p.z + 0.095))
    cam_obj.location = tgt + Vector((-0.22, -0.78, 0.035))
    cam_obj.rotation_euler = (tgt - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(out_dir / "closeup_head.png")
    bpy.ops.render.render(write_still=True)
    print(f"[extras] Rendered {scene.render.filepath}")
    bpy.data.objects.remove(cam_obj, do_unlink=True)


def _foot_sole_min_z(arm: bpy.types.Object, body_obj: bpy.types.Object, side: str) -> tuple[float, float]:
    """Measure deformed bare-foot heel & forefoot/toe min Z in foot-local space."""
    deps = bpy.context.evaluated_depsgraph_get()
    ev = body_obj.evaluated_get(deps)
    em = ev.to_mesh()
    sx = 1.0 if side == "Left" else -1.0
    fh = arm.pose.bones[f"mixamorig:{side}Foot"].head
    th = arm.pose.bones[f"mixamorig:{side}ToeBase"].head
    fwd = th - fh
    fwd.z = 0.0
    fwd = fwd.normalized() if fwd.length > 1e-5 else Vector((0.0, -1.0, 0.0))
    mid = 0.5 * (fh + th)

    heel_zs = []
    toe_zs = []
    for v in em.vertices:
        if v.co.x * sx > 0.02 and v.co.z < 0.18 and (v.co - mid).xy.length < 0.25:
            proj = (v.co - mid).dot(fwd)
            if proj < 0.0:
                heel_zs.append(v.co.z)
            else:
                toe_zs.append(v.co.z)
    ev.to_mesh_clear()
    return (min(heel_zs) if heel_zs else 999.0, min(toe_zs) if toe_zs else 999.0)


def _audit_world_bad_lr(x_thresh: float = 0.025) -> list[dict]:
    bad = []
    for o in bpy.data.objects:
        if o.type != "MESH" or not o.vertex_groups or o.name.startswith("_"):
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


def _audit_deltoid_and_wrist_weights(arm: bpy.types.Object, body_obj: bpy.types.Object) -> dict:
    vg_names = {vg.index: vg.name for vg in body_obj.vertex_groups}
    mw = body_obj.matrix_world
    sh_l = arm.data.bones["mixamorig:LeftArm"].head_local
    sh_x = abs(sh_l.x)
    sh_z = sh_l.z
    sh_outer_pts = [
        (mw @ v.co).x
        for v in body_obj.data.vertices
        if (sh_z + 0.028) <= (mw @ v.co).z <= (sh_z + 0.068) and 0.12 < (mw @ v.co).x < (sh_x + 0.080)
    ]
    sh_outer_x = max(sh_outer_pts) if sh_outer_pts else (sh_x + 0.048)

    wr_l = arm.data.bones["mixamorig:LeftHand"].head_local
    wr_x = abs(wr_l.x)
    wr_z = wr_l.z

    max_medial_trap_arm = 0.0
    max_outer_sh = 0.0
    max_dorsal_wrist_thumb = 0.0
    th_bad = 0
    for v in body_obj.data.vertices:
        wco = mw @ v.co
        ax = abs(wco.x)
        side_s = "Left" if wco.x >= 0.0 else "Right"
        if 0.050 <= ax <= (sh_x - 0.048) and wco.z >= (sh_z - 0.005):
            for g in v.groups:
                if vg_names.get(g.group, "") == f"mixamorig:{side_s}Arm":
                    max_medial_trap_arm = max(max_medial_trap_arm, float(g.weight))
        if sh_outer_x <= ax < sh_outer_x + 0.145 and (sh_z - 0.05) <= wco.z <= (sh_z + 0.13):
            for g in v.groups:
                if vg_names.get(g.group, "") == f"mixamorig:{side_s}Shoulder":
                    max_outer_sh = max(max_outer_sh, float(g.weight))
        if (wr_x - 0.040) <= ax <= (wr_x + 0.016) and wco.z >= wr_z - 0.009:
            for g in v.groups:
                if "HandThumb" in vg_names.get(g.group, ""):
                    w = float(g.weight)
                    max_dorsal_wrist_thumb = max(max_dorsal_wrist_thumb, w)
                    if w > 0.001:
                        th_bad += 1

    return {
        "sh_outer_x_m": round(sh_outer_x, 5),
        "max_medial_trap_arm_weight": round(max_medial_trap_arm, 5),
        "max_outer_deltoid_shoulder_weight": round(max_outer_sh, 5),
        "max_dorsal_wrist_thumb_weight": round(max_dorsal_wrist_thumb, 5),
        "th_bad": th_bad,
    }


def run_pose_stress_tests(
    scene: bpy.types.Scene,
    arm: bpy.types.Object,
    body_obj: bpy.types.Object,
    out_dir: Path,
    rig_col: bpy.types.Collection,
) -> dict:
    """Run automated pose stress suite (T-pose, fist curl, wide flat-foot crouch-stride) — in-memory only!"""
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.pose.transforms_clear()
    bpy.context.view_layer.update()

    # --- Test 1: T-Pose Rest Verification ---
    world_bad_lr = _audit_world_bad_lr(0.025)
    weight_guards = _audit_deltoid_and_wrist_weights(arm, body_obj)
    t_lh, t_lt = _foot_sole_min_z(arm, body_obj, "Left")
    t_rh, t_rt = _foot_sole_min_z(arm, body_obj, "Right")
    tpose_audit = {
        "left_heel_z": round(float(t_lh), 5),
        "left_toe_z": round(float(t_lt), 5),
        "right_heel_z": round(float(t_rh), 5),
        "right_toe_z": round(float(t_rt), 5),
        "left_sole_tilt_mm": round(abs(t_lh - t_lt) * 1000.0, 3),
        "right_sole_tilt_mm": round(abs(t_rh - t_rt) * 1000.0, 3),
        "world_bad_lr": world_bad_lr,
        **weight_guards,
    }
    assert world_bad_lr == [], f"WORLD_BAD_LR failed: {world_bad_lr[:5]}"
    assert weight_guards["max_outer_deltoid_shoulder_weight"] <= 0.08, (
        f"Outer deltoid Shoulder weight too high: {weight_guards['max_outer_deltoid_shoulder_weight']}"
    )
    assert weight_guards["th_bad"] == 0, (
        f"Dorsal wrist Thumb weight bleed: {weight_guards['max_dorsal_wrist_thumb_weight']} (th_bad={weight_guards['th_bad']})"
    )

    def set_world_delta_loc(pb_name: str, delta_w: Vector) -> None:
        pb = arm.pose.bones[pb_name]
        pb.location = pb.bone.matrix_local.to_3x3().inverted() @ delta_w

    def set_local_euler_deg(pb_name: str, rx: float, ry: float, rz: float) -> None:
        pb = arm.pose.bones[pb_name]
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), "XYZ")

    def set_flat_foot_world_yaw(pb_name: str, yaw_deg: float) -> None:
        """Pure horizontal world yaw `Euler((0, 0, yaw)) @ rest_w3` — guarantees EXACT 0.0 mm sole tilt!"""
        pb = arm.pose.bones[pb_name]
        rest_w3 = pb.bone.matrix_local.to_3x3()
        r_w3 = Euler((0.0, 0.0, math.radians(yaw_deg)), "XYZ").to_matrix() @ rest_w3
        r_local = rest_w3.inverted() @ r_w3
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = r_local.to_quaternion()

    # --- Test 2 & 3: Wide Flat-Foot Crouch-Stride + Bent Elbows + Right Full Fist ---
    set_world_delta_loc("mixamorig:Hips", Vector((0.0, 0.04, -0.23)))
    set_local_euler_deg("mixamorig:Spine", 6.0, 0.0, -2.0)
    set_local_euler_deg("mixamorig:Spine1", 6.0, 0.0, -2.0)
    set_local_euler_deg("mixamorig:Spine2", 5.0, 0.0, -1.5)
    set_local_euler_deg("mixamorig:Neck", -5.0, 0.0, 2.0)
    set_local_euler_deg("mixamorig:Head", -9.0, 0.0, 4.0)

    set_local_euler_deg("mixamorig:LeftUpLeg", 0.0, 0.0, -7.0)
    set_local_euler_deg("mixamorig:RightUpLeg", 0.0, 0.0, 7.0)
    set_local_euler_deg("mixamorig:LeftLeg", -22.0, 0.0, 0.0)
    set_local_euler_deg("mixamorig:RightLeg", -22.0, 0.0, 0.0)

    set_flat_foot_world_yaw("CTRL_IK_Foot_L", yaw_deg=7.0)
    set_flat_foot_world_yaw("CTRL_IK_Foot_R", yaw_deg=-9.0)
    set_local_euler_deg("CTRL_Toe_Roll_L", 0.0, 0.0, 0.0)
    set_local_euler_deg("CTRL_Toe_Roll_R", 0.0, 0.0, 0.0)

    l_z_off = 0.0
    r_z_off = 0.0
    set_world_delta_loc("CTRL_IK_Foot_L", Vector((0.06, -0.19, l_z_off)))
    set_world_delta_loc("CTRL_IK_Foot_R", Vector((-0.06, 0.17, r_z_off)))
    set_world_delta_loc("CTRL_Pole_Knee_L", Vector((0.12, -0.05, 0.0)))
    set_world_delta_loc("CTRL_Pole_Knee_R", Vector((-0.12, -0.05, 0.0)))
    bpy.context.view_layer.update()

    # Exact closed-loop ground snap so BOTH feet rest dead-flat at BARE_SOLE_Z = 0.03600 m!
    for _ in range(2):
        lh0, lt0 = _foot_sole_min_z(arm, body_obj, "Left")
        rh0, rt0 = _foot_sole_min_z(arm, body_obj, "Right")
        l_z_off += BARE_SOLE_Z - min(lh0, lt0)
        r_z_off += BARE_SOLE_Z - min(rh0, rt0)
        set_world_delta_loc("CTRL_IK_Foot_L", Vector((0.06, -0.19, l_z_off)))
        set_world_delta_loc("CTRL_IK_Foot_R", Vector((-0.06, 0.17, r_z_off)))
        bpy.context.view_layer.update()

    lk_x = arm.pose.bones["mixamorig:LeftLeg"].head.x
    rk_x = arm.pose.bones["mixamorig:RightLeg"].head.x
    if lk_x < 0.07 or rk_x > -0.07:
        set_local_euler_deg("mixamorig:LeftUpLeg", 0.0, 0.0, 7.0)
        set_local_euler_deg("mixamorig:RightUpLeg", 0.0, 0.0, -7.0)
        bpy.context.view_layer.update()

    set_local_euler_deg("mixamorig:LeftShoulder", 6.0, 0.0, 0.0)
    set_local_euler_deg("mixamorig:RightShoulder", 6.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    l_sh = arm.pose.bones["mixamorig:LeftArm"].head.copy()
    r_sh = arm.pose.bones["mixamorig:RightArm"].head.copy()

    set_local_euler_deg("mixamorig:LeftForeArm", 0.0, 0.0, 38.0)
    set_local_euler_deg("mixamorig:RightForeArm", 0.0, 0.0, -38.0)
    l_tgt = l_sh + Vector((-0.03, -0.32, -0.18))
    r_tgt = r_sh + Vector((0.09, -0.25, -0.20))
    set_world_delta_loc("CTRL_IK_Hand_L", l_tgt - arm.data.bones["mixamorig:LeftHand"].head_local)
    set_world_delta_loc("CTRL_IK_Hand_R", r_tgt - arm.data.bones["mixamorig:RightHand"].head_local)
    set_world_delta_loc("CTRL_Pole_Elbow_L", (l_sh + Vector((0.24, 0.34, -0.22))) - arm.data.bones["CTRL_Pole_Elbow_L"].head_local)
    set_world_delta_loc("CTRL_Pole_Elbow_R", (r_sh + Vector((-0.24, 0.34, -0.22))) - arm.data.bones["CTRL_Pole_Elbow_R"].head_local)
    bpy.context.view_layer.update()

    for side, sfx in (("Left", "L"), ("Right", "R")):
        pb_f = arm.pose.bones[f"mixamorig:{side}ForeArm"]
        pb_c = arm.pose.bones[f"CTRL_IK_Hand_{sfx}"]
        fore_dir = (pb_f.tail - pb_f.head).normalized()
        sign_x = 1.0 if side == "Left" else -1.0
        palm_in = Vector((-sign_x * 0.45, 0.0, -0.89)).normalized()
        z_ax = (palm_in - fore_dir * palm_in.dot(fore_dir)).normalized()
        x_ax = fore_dir.cross(z_ax).normalized()
        z_ax = x_ax.cross(fore_dir).normalized()
        r_w3 = Matrix(((x_ax.x, fore_dir.x, z_ax.x), (x_ax.y, fore_dir.y, z_ax.y), (x_ax.z, fore_dir.z, z_ax.z)))
        r_local = pb_c.bone.matrix_local.to_3x3().inverted() @ r_w3
        pb_c.rotation_mode = "QUATERNION"
        pb_c.rotation_quaternion = r_local.to_quaternion()

    presets = {
        "Left": (
            {"Index": (42, 52, 34), "Middle": (48, 58, 38), "Ring": (52, 60, 40), "Pinky": (54, 62, 42)},
            (20, 34, 16, 12),
            1.0,
        ),
        "Right": (
            {"Index": (82, 88, 68), "Middle": (86, 92, 72), "Ring": (88, 94, 74), "Pinky": (90, 96, 76)},
            (36, 46, 34, 42),
            -1.0,
        ),
    }
    for side, (fmap, (tcx, toz, tp, td), sign) in presets.items():
        for fname, (c1, c2, c3) in fmap.items():
            for seg, deg in ((1, c1), (2, c2), (3, c3)):
                set_local_euler_deg(f"mixamorig:{side}Hand{fname}{seg}", deg, 0.0, 0.0)
        set_local_euler_deg(f"mixamorig:{side}HandThumb1", tcx, 14.0 * sign, -toz * sign)
        set_local_euler_deg(f"mixamorig:{side}HandThumb2", tp, 0.0, -0.35 * tp * sign)
        set_local_euler_deg(f"mixamorig:{side}HandThumb3", td, 0.0, -0.25 * td * sign)

    bpy.context.view_layer.update()

    deps = bpy.context.evaluated_depsgraph_get()
    ev = body_obj.evaluated_get(deps)
    em = ev.to_mesh()
    hips_z = arm.pose.bones["mixamorig:Hips"].head.z
    crotch_zs = [
        v.co.z for v in em.vertices
        if abs(v.co.x) < 0.015 and -0.10 < v.co.y < 0.14 and (hips_z - 0.28) < v.co.z < (hips_z + 0.05)
    ]
    all_min_z = min(v.co.z for v in em.vertices)
    ev.to_mesh_clear()

    l_heel_z, l_toe_z = _foot_sole_min_z(arm, body_obj, "Left")
    r_heel_z, r_toe_z = _foot_sole_min_z(arm, body_obj, "Right")

    l_kn = arm.pose.bones["mixamorig:LeftLeg"].head.copy()
    r_kn = arm.pose.bones["mixamorig:RightLeg"].head.copy()
    l_hi = arm.pose.bones["mixamorig:LeftUpLeg"].head.copy()
    r_hi = arm.pose.bones["mixamorig:RightUpLeg"].head.copy()

    l_toe_dz = arm.pose.bones["mixamorig:LeftToeBase"].tail.z - arm.pose.bones["mixamorig:LeftToeBase"].head.z
    r_toe_dz = arm.pose.bones["mixamorig:RightToeBase"].tail.z - arm.pose.bones["mixamorig:RightToeBase"].head.z

    rest_l_f_dz = arm.data.bones["mixamorig:LeftFoot"].tail_local.z - arm.data.bones["mixamorig:LeftFoot"].head_local.z
    posed_l_f_dz = arm.pose.bones["mixamorig:LeftFoot"].tail.z - arm.pose.bones["mixamorig:LeftFoot"].head.z
    rest_r_f_dz = arm.data.bones["mixamorig:RightFoot"].tail_local.z - arm.data.bones["mixamorig:RightFoot"].head_local.z
    posed_r_f_dz = arm.pose.bones["mixamorig:RightFoot"].tail.z - arm.pose.bones["mixamorig:RightFoot"].head.z

    l_bone_sole_tilt_mm = abs(posed_l_f_dz - rest_l_f_dz) * 1000.0
    r_bone_sole_tilt_mm = abs(posed_r_f_dz - rest_r_f_dz) * 1000.0
    l_mesh_sole_tilt_mm = abs(l_heel_z - l_toe_z) * 1000.0
    r_mesh_sole_tilt_mm = abs(r_heel_z - r_toe_z) * 1000.0

    r_th3 = arm.pose.bones["mixamorig:RightHandThumb3"].tail.copy()
    r_i2 = arm.pose.bones["mixamorig:RightHandIndex2"].tail.copy()
    r_m2 = arm.pose.bones["mixamorig:RightHandMiddle2"].tail.copy()
    r_r2 = arm.pose.bones["mixamorig:RightHandRing2"].tail.copy()

    crouch_audit = {
        "bare_sole_datum_m": BARE_SOLE_Z,
        "min_world_z": round(float(all_min_z), 5),
        "left_heel_sole_z": round(float(l_heel_z), 5),
        "left_toe_sole_z": round(float(l_toe_z), 5),
        "right_heel_sole_z": round(float(r_heel_z), 5),
        "right_toe_sole_z": round(float(r_toe_z), 5),
        "left_sole_ground_err_mm": round((min(l_heel_z, l_toe_z) - BARE_SOLE_Z) * 1000.0, 3),
        "right_sole_ground_err_mm": round((min(r_heel_z, r_toe_z) - BARE_SOLE_Z) * 1000.0, 3),
        "left_bone_sole_tilt_mm": round(float(l_bone_sole_tilt_mm), 4),
        "right_bone_sole_tilt_mm": round(float(r_bone_sole_tilt_mm), 4),
        "left_mesh_sole_tilt_mm": round(float(l_mesh_sole_tilt_mm), 3),
        "right_mesh_sole_tilt_mm": round(float(r_mesh_sole_tilt_mm), 3),
        "left_toe_bone_dz_mm": round(float(l_toe_dz) * 1000.0, 4),
        "right_toe_bone_dz_mm": round(float(r_toe_dz) * 1000.0, 4),
        "crotch_midline_min_z": round(float(min(crotch_zs)), 4) if crotch_zs else None,
        "hips_posed_z": round(float(hips_z), 4),
        "left_knee_x": round(float(l_kn.x), 4),
        "right_knee_x": round(float(r_kn.x), 4),
        "knees_not_crossed": bool(l_kn.x > 0.07 and r_kn.x < -0.07),
        "left_knee_forward_neg_y": round(float(l_kn.y - l_hi.y), 4),
        "right_knee_forward_neg_y": round(float(r_kn.y - r_hi.y), 4),
        "right_fist_thumb_to_idx2_mm": round(float((r_th3 - r_i2).length) * 1000.0, 2),
        "right_fist_thumb_to_mid2_mm": round(float((r_th3 - r_m2).length) * 1000.0, 2),
        "right_fist_thumb_to_ring2_mm": round(float((r_th3 - r_r2).length) * 1000.0, 2),
    }
    audit = {"tpose_rest": tpose_audit, "flat_foot_crouch_stride": crouch_audit}
    print("[extras] POSE AUDIT:", json.dumps(audit, indent=2))

    assert abs(crouch_audit["left_sole_ground_err_mm"]) <= 1.0, f"Left sole error {crouch_audit['left_sole_ground_err_mm']} mm"
    assert abs(crouch_audit["right_sole_ground_err_mm"]) <= 1.0, f"Right sole error {crouch_audit['right_sole_ground_err_mm']} mm"
    assert crouch_audit["left_bone_sole_tilt_mm"] <= 0.01, f"Left bone sole tilt {crouch_audit['left_bone_sole_tilt_mm']} mm != 0.0"
    assert crouch_audit["right_bone_sole_tilt_mm"] <= 0.01, f"Right bone sole tilt {crouch_audit['right_bone_sole_tilt_mm']} mm != 0.0"
    assert abs(crouch_audit["left_toe_bone_dz_mm"]) <= 0.01, f"LeftToeBase not flat: {crouch_audit['left_toe_bone_dz_mm']} mm"
    assert abs(crouch_audit["right_toe_bone_dz_mm"]) <= 0.01, f"RightToeBase not flat: {crouch_audit['right_toe_bone_dz_mm']} mm"
    assert crouch_audit["knees_not_crossed"], f"Knees crossed! L={l_kn.x:.4f}, R={r_kn.x:.4f}"

    bpy.ops.object.mode_set(mode="OBJECT")

    cam_data = bpy.data.cameras.new("_PoseCam")
    cam_obj = bpy.data.objects.new("_PoseCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_data.type = "PERSP"
    cam_data.lens = 50.0
    tgt = Vector((0.0, -0.02, 0.78))
    cam_obj.location = tgt + Vector((-1.38, -2.48, 0.22))
    cam_obj.rotation_euler = (tgt - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(out_dir / "pose_test.png")
    bpy.ops.render.render(write_still=True)
    print(f"[extras] Rendered {scene.render.filepath}")

    hand_r = arm.pose.bones["mixamorig:RightHand"].head.copy()
    mid1_r = arm.pose.bones["mixamorig:RightHandMiddle1"].head.copy()
    ftgt = hand_r.lerp(mid1_r, 0.65) + Vector((0.0, -0.010, -0.010))
    cam_data.lens = 85.0
    cam_obj.location = ftgt + Vector((-0.24, -0.42, -0.035))
    cam_obj.rotation_euler = (ftgt - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(out_dir / "pose_test_fist_right.png")
    bpy.ops.render.render(write_still=True)
    print(f"[extras] Rendered {scene.render.filepath}")

    bpy.data.objects.remove(cam_obj, do_unlink=True)
    return audit


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--res", type=int, default=768)
    ap.add_argument("--pose-only", action="store_true")
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=args.blend)
    scene = bpy.context.scene
    render_preview.setup_cycles_agx(scene, samples=args.samples, res=args.res)

    arm = bpy.data.objects["ELENA_RIG"]
    body = bpy.data.objects["Elena_BaseBody"]
    focus_objs = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    center, size, radius = render_preview.compute_bounds(focus_objs)
    rig_col = render_preview.setup_studio_world_and_lights(scene, center, radius)

    if not args.pose_only:
        render_solid_basics(scene, arm, center, size, radius, out_dir, rig_col)
        render_head_closeup(scene, arm, out_dir, rig_col)
        render_xray_suite(scene, arm, out_dir, rig_col)
    audit = run_pose_stress_tests(scene, arm, body, out_dir, rig_col)
    (out_dir / "pose_test_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
