"""Stage 1 Extra Visual & Deformation Proof Renderer for Marcus Base Body.

Renders individual full-res PNGs (NO contact sheets/grids) into parts/00_base_body/previews/:
  - xray_left.png             (full side profile Solid+X-Ray Octahedral bones + CTRL_* overlay)
  - xray_fingers_right.png    (tight closeup X-Ray of Right hand showing all 15 finger bones)
  - xray_fingers_left.png     (tight closeup X-Ray of Left hand showing all 15 finger bones)
  - closeup_head.png          (front 3/4 portrait closeup for jaw/brow/nose/neck anatomy review)
  - pose_test_crouch_stride.png (temporary crouch/stride + bent elbows + curled fingers proof; NEVER mutates .blend)

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/marcus_zero_aaa/parts/00_base_body/render_stage1_extras.py -- \
      --blend assets_src/marcus_zero_aaa/parts/00_base_body/base_body.blend \
      --out-dir assets_src/marcus_zero_aaa/parts/00_base_body/previews \
      --samples 32 --res 768
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
ASSET_DIR = SCRIPT_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_preview  # noqa: E402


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


def _build_bone_proxies(arm: bpy.types.Object, rig_col: bpy.types.Collection, scale_r: float = 0.08) -> list[bpy.types.Object]:
    def_mat = _make_emit_mat("_DefBoneEmit", (1.0, 0.42, 0.06), 3.4)
    ctrl_mat = _make_emit_mat("_CtrlBoneEmit", (0.12, 0.92, 0.85), 2.8)
    proxies = []
    for bone in arm.data.bones:
        p0 = arm.matrix_world @ bone.head_local
        p1 = arm.matrix_world @ bone.tail_local
        dv = p1 - p0
        if dv.length < 1e-4:
            continue
        # Classic Blender octahedral bone diamond silhouette (wide near 15% from head, tapering to tail)
        r = max(0.0022, min(0.018, dv.length * scale_r))
        if not bone.use_deform:
            r *= 0.85
        bpy.ops.mesh.primitive_cone_add(
            vertices=4,
            radius1=r,
            radius2=max(0.0008, r * 0.18),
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


def render_xray_suite(scene: bpy.types.Scene, arm: bpy.types.Object, out_dir: Path, rig_col: bpy.types.Collection) -> None:
    floor = bpy.data.objects.get("_PreviewFloor")
    if floor:
        floor.hide_render = True

    orig_mats = {}
    xray_mat = _make_xray_skin_mat()
    for o in bpy.data.objects:
        if o.type == "MESH" and not o.hide_render and not o.name.startswith("_Preview") and not o.name.startswith("_BoneProxy"):
            orig_mats[o.name] = [s.material for s in o.material_slots]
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

    # 1. xray_left.png (looking AT character LEFT +X side)
    tgt_body = Vector((0.0, 0.0, 0.94))
    cam_data.ortho_scale = 2.15
    cam_obj.location = tgt_body + Vector((3.8, 0.0, 0.0))
    cam_obj.rotation_euler = (tgt_body - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(out_dir / "xray_left.png")
    bpy.ops.render.render(write_still=True)
    print(f"[extras] Rendered {scene.render.filepath}")

    # 2. xray_fingers_right.png & xray_fingers_left.png (dorsal-angled closeups showing all 5 fingers & palm socket)
    for side, fname in (("Right", "xray_fingers_right.png"), ("Left", "xray_fingers_left.png")):
        wrist = arm.matrix_world @ arm.data.bones[f"mixamorig:{side}Hand"].head_local
        mid2 = arm.matrix_world @ arm.data.bones[f"mixamorig:{side}HandMiddle2"].head_local
        tgt_hand = wrist.lerp(mid2, 0.58)
        cam_data.ortho_scale = 0.28
        # View from slightly above-back-front so all 5 digits separate clearly in depth & width
        cam_obj.location = tgt_hand + Vector((0.0, -0.18, 0.85))
        cam_obj.rotation_euler = (tgt_hand - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
        # Keep wrist-to-fingers oriented neatly horizontally left/right in frame
        scene.render.filepath = str(out_dir / fname)
        bpy.ops.render.render(write_still=True)
        print(f"[extras] Rendered {scene.render.filepath}")

    # Cleanup proxies & restore materials
    for p in proxies:
        bpy.data.objects.remove(p, do_unlink=True)
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    for name, mats in orig_mats.items():
        o = bpy.data.objects.get(name)
        if o:
            o.data.materials.clear()
            for m in mats:
                o.data.materials.append(m)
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
    tgt = Vector((0.0, head_p.y - 0.03, head_p.z + 0.085))
    cam_obj.location = tgt + Vector((-0.24, -0.78, 0.04))
    cam_obj.rotation_euler = (tgt - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(out_dir / "closeup_head.png")
    bpy.ops.render.render(write_still=True)
    print(f"[extras] Rendered {scene.render.filepath}")
    bpy.data.objects.remove(cam_obj, do_unlink=True)


def render_pose_test_crouch_stride(
    scene: bpy.types.Scene,
    arm: bpy.types.Object,
    body_obj: bpy.types.Object,
    out_dir: Path,
    rig_col: bpy.types.Collection,
) -> dict:
    """Pose into deep tactical crouch/stride + bent elbows + curled fingers (in-memory only, never saved)."""
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.pose.transforms_clear()
    bpy.context.view_layer.update()

    def set_world_delta_loc(pb_name: str, delta_w: Vector) -> None:
        pb = arm.pose.bones[pb_name]
        pb.location = pb.bone.matrix_local.to_3x3().inverted() @ delta_w

    def set_local_euler_deg(pb_name: str, rx: float, ry: float, rz: float) -> None:
        pb = arm.pose.bones[pb_name]
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), "XYZ")

    # 1. Deep crouch + forward lean + subtle torso twist
    set_world_delta_loc("mixamorig:Hips", Vector((0.0, 0.05, -0.27)))
    set_local_euler_deg("mixamorig:Spine", 6.0, 0.0, -2.0)
    set_local_euler_deg("mixamorig:Spine1", 6.0, 0.0, -2.0)
    set_local_euler_deg("mixamorig:Spine2", 5.0, 0.0, -1.5)
    set_local_euler_deg("mixamorig:Neck", -5.0, 0.0, 2.0)
    set_local_euler_deg("mixamorig:Head", -10.0, 0.0, 4.0)

    # 2. Asymmetric stride: Left foot planted forward flat, Right foot planted back with heel lift + flat toe roll!
    #    Note local +X = (-1, 0, 0): local -26° X lifts heel (world +26° pitch), local +26° X dorsiflexes toes flat!
    set_local_euler_deg("mixamorig:LeftLeg", -22.0, 0.0, 0.0)
    set_local_euler_deg("mixamorig:RightLeg", -22.0, 0.0, 0.0)
    set_world_delta_loc("CTRL_IK_Foot_L", Vector((0.03, -0.22, 0.0)))
    set_world_delta_loc("CTRL_IK_Foot_R", Vector((-0.02, 0.22, 0.052)))
    set_local_euler_deg("CTRL_IK_Foot_R", -26.0, 0.0, 0.0)  # heel lift (world +26°)
    set_local_euler_deg("CTRL_Toe_Roll_R", 26.0, 0.0, 0.0)   # local +X dorsiflexion keeps toes dead-flat!
    set_local_euler_deg("CTRL_Toe_Roll_L", 0.0, 0.0, 0.0)

    # Evaluate posed shoulder world positions BEFORE placing world-root hand IK & elbow poles
    bpy.context.view_layer.update()
    l_sh = arm.pose.bones["mixamorig:LeftArm"].head.copy()
    r_sh = arm.pose.bones["mixamorig:RightArm"].head.copy()

    # 3. Slight natural shoulder drop/protraction + bent elbows with pole targets tracking posed shoulders
    set_local_euler_deg("mixamorig:LeftShoulder", 0.0, 0.0, 8.0)
    set_local_euler_deg("mixamorig:RightShoulder", 0.0, 0.0, -8.0)
    bpy.context.view_layer.update()
    l_sh = arm.pose.bones["mixamorig:LeftArm"].head.copy()
    r_sh = arm.pose.bones["mixamorig:RightArm"].head.copy()

    set_local_euler_deg("mixamorig:LeftForeArm", 0.0, 0.0, 38.0)
    set_local_euler_deg("mixamorig:RightForeArm", 0.0, 0.0, -38.0)
    l_tgt = l_sh + Vector((-0.04, -0.34, -0.20))
    r_tgt = r_sh + Vector((0.10, -0.27, -0.22))
    set_world_delta_loc("CTRL_IK_Hand_L", l_tgt - arm.data.bones["mixamorig:LeftHand"].head_local)
    set_world_delta_loc("CTRL_IK_Hand_R", r_tgt - arm.data.bones["mixamorig:RightHand"].head_local)
    set_world_delta_loc("CTRL_Pole_Elbow_L", (l_sh + Vector((0.28, 0.36, -0.26))) - arm.data.bones["CTRL_Pole_Elbow_L"].head_local)
    set_world_delta_loc("CTRL_Pole_Elbow_R", (r_sh + Vector((-0.28, 0.36, -0.26))) - arm.data.bones["CTRL_Pole_Elbow_R"].head_local)
    bpy.context.view_layer.update()

    # Align CTRL_IK_Hand_L/R smoothly with solved forearm axes (zero wrist corkscrew!)
    for side, sfx, inward_roll_deg in (("Left", "L", -20.0), ("Right", "R", 20.0)):
        pb_f = arm.pose.bones[f"mixamorig:{side}ForeArm"]
        pb_c = arm.pose.bones[f"CTRL_IK_Hand_{sfx}"]
        fore_dir = (pb_f.tail - pb_f.head).normalized()
        # Orthonormal palm basis: +Y along forearm, +Z pointing downward/inward
        sign_x = 1.0 if side == "Left" else -1.0
        palm_in = Vector((-sign_x * 0.45, 0.0, -0.89)).normalized()
        z_ax = (palm_in - fore_dir * palm_in.dot(fore_dir)).normalized()
        x_ax = fore_dir.cross(z_ax).normalized()
        z_ax = x_ax.cross(fore_dir).normalized()
        from mathutils import Matrix
        r_w3 = Matrix(((x_ax.x, fore_dir.x, z_ax.x), (x_ax.y, fore_dir.y, z_ax.y), (x_ax.z, fore_dir.z, z_ax.z)))
        r_local = pb_c.bone.matrix_local.to_3x3().inverted() @ r_w3
        pb_c.rotation_mode = "QUATERNION"
        pb_c.rotation_quaternion = r_local.to_quaternion()

    # 4. Curled 15-bone fingers: Left forend_cup, Right fist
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

    # Evaluate deformed mesh stats (check zero DQ crotch spike!)
    deps = bpy.context.evaluated_depsgraph_get()
    ev = body_obj.evaluated_get(deps)
    em = ev.to_mesh()
    crotch_zs = [v.co.z for v in em.vertices if abs(v.co.x) < 0.06 and -0.15 < v.co.y < 0.15 and 0.35 < v.co.z < 0.85]
    all_min_z = min(v.co.z for v in em.vertices)
    ev.to_mesh_clear()

    l_el = arm.pose.bones["mixamorig:LeftForeArm"].head.copy()
    r_el = arm.pose.bones["mixamorig:RightForeArm"].head.copy()
    l_kn = arm.pose.bones["mixamorig:LeftLeg"].head.copy()
    r_kn = arm.pose.bones["mixamorig:RightLeg"].head.copy()
    l_hi = arm.pose.bones["mixamorig:LeftUpLeg"].head.copy()
    r_hi = arm.pose.bones["mixamorig:RightUpLeg"].head.copy()

    r_toe_h = arm.pose.bones["mixamorig:RightToeBase"].head.copy()
    r_toe_t = arm.pose.bones["mixamorig:RightToeBase"].tail.copy()
    r_toe_dz = r_toe_t.z - r_toe_h.z
    assert abs(r_toe_dz) < 0.005, f"Rear RightToeBase not flat: dz={r_toe_dz:.4f} m"

    r_th3 = arm.pose.bones["mixamorig:RightHandThumb3"].tail.copy()
    r_i2 = arm.pose.bones["mixamorig:RightHandIndex2"].tail.copy()
    r_m2 = arm.pose.bones["mixamorig:RightHandMiddle2"].tail.copy()

    audit = {
        "min_world_z": round(float(all_min_z), 4),
        "crotch_saddle_min_z": round(float(min(crotch_zs)), 4) if crotch_zs else None,
        "left_knee_forward_neg_y": round(float(l_kn.y - l_hi.y), 4),
        "right_knee_forward_neg_y": round(float(r_kn.y - r_hi.y), 4),
        "left_elbow_y": round(float(l_el.y), 4),
        "right_elbow_y": round(float(r_el.y), 4),
        "right_toe_dz_m": round(float(r_toe_dz), 5),
        "right_fist_thumb_to_idx2_m": round(float((r_th3 - r_i2).length), 4),
        "right_fist_thumb_to_mid2_m": round(float((r_th3 - r_m2).length), 4),
        "left_wrist_pos": [round(float(v), 4) for v in arm.pose.bones["mixamorig:LeftHand"].head],
        "right_wrist_pos": [round(float(v), 4) for v in arm.pose.bones["mixamorig:RightHand"].head],
    }
    bpy.ops.object.mode_set(mode="OBJECT")

    # Render front-3/4 dynamic camera (50mm)
    cam_data = bpy.data.cameras.new("_PoseCam")
    cam_obj = bpy.data.objects.new("_PoseCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_data.type = "PERSP"
    cam_data.lens = 50.0
    tgt = Vector((0.0, -0.04, 0.80))
    cam_obj.location = tgt + Vector((-1.45, -2.55, 0.25))
    cam_obj.rotation_euler = (tgt - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(out_dir / "pose_test_crouch_stride.png")
    bpy.ops.render.render(write_still=True)
    print(f"[extras] Rendered {scene.render.filepath}")

    # Zoomed closeup of Right fist proving pronated thumb wraps flush across curled Index2/Middle2
    hand_r = arm.pose.bones["mixamorig:RightHand"].head.copy()
    mid1_r = arm.pose.bones["mixamorig:RightHandMiddle1"].head.copy()
    ftgt = hand_r.lerp(mid1_r, 0.72) + Vector((0.0, -0.015, -0.02))
    cam_data.lens = 85.0
    cam_obj.location = ftgt + Vector((-0.24, -0.44, -0.10))
    cam_obj.rotation_euler = (ftgt - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(out_dir / "pose_test_fist_right.png")
    bpy.ops.render.render(write_still=True)
    print(f"[extras] Rendered {scene.render.filepath}")

    print("[extras] POSE AUDIT:", json.dumps(audit, indent=2))
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    return audit


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--res", type=int, default=768)
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=args.blend)
    scene = bpy.context.scene
    render_preview.setup_cycles_agx(scene, samples=args.samples, res=args.res)

    arm = bpy.data.objects["MARCUS_RIG"]
    body = bpy.data.objects["Marcus_BaseBody"]
    focus_objs = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    center, size, radius = render_preview.compute_bounds(focus_objs)
    rig_col = render_preview.setup_studio_world_and_lights(scene, center, radius)

    render_xray_suite(scene, arm, out_dir, rig_col)
    render_head_closeup(scene, arm, out_dir, rig_col)
    audit = render_pose_test_crouch_stride(scene, arm, body, out_dir, rig_col)
    (out_dir / "pose_test_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
