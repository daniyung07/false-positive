#!/usr/bin/env python3
"""Render ALL 12 individual 1024x1024 full-res v3.0 PNGs directly from dist/clara_reyes_export_ao.blend."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

REPO = Path("/home/antigravity/daniyung07/false-positive")
ROOT = REPO / "assets_src" / "clara_reyes_aaa"
BLEND = ROOT / "dist" / "clara_reyes_export_ao.blend"
OUT_DIR = ROOT / "renders"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / "assets_src" / "shared_v3"))
sys.path.insert(0, str(ROOT / "assembly"))
import studio_lookdev_v3 as s3
import stress_test_and_pose as sp


def _render_cam(scene, col, name, target, az, height_m, lens_mm, fill_frac, out_path, elev_deg=0.0):
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Punchy"
    scene.view_settings.exposure = 0.0
    cam = s3.make_beauty_camera(col, name, target, az, height_m, lens_mm=lens_mm, fill_frac=fill_frac, elev_deg=elev_deg)
    scene.camera = cam
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    return str(out_path)


def main():
    if "--" in sys.argv and len(sys.argv) > sys.argv.index("--") + 1:
        samples = int(sys.argv[sys.argv.index("--") + 1])
    elif len(sys.argv) > 1 and sys.argv[1].isdigit():
        samples = int(sys.argv[1])
    else:
        samples = 48
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    arm = bpy.data.objects["CLARA_RIG"]
    sp.reset_pose(arm)
    bpy.context.view_layer.update()

    meshes = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    st = s3.setup_studio_v3(meshes, samples=samples, res_x=1024, res_y=1024, view_transform="AgX", look="AgX - Punchy", exposure=0.0)
    scene = bpy.context.scene
    scene.cycles.transparent_max_bounces = 128
    col = st["studio_col"]
    h = st["height"]
    c = st["center"]
    mx = st["bounds_max"]

    # 1-4 + 8-11 via shared studio suite (LookDev_Relaxed_T beauty + Ortho + Pose 00 Neutral!)
    rendered = s3.render_v3_verification_suite(
        st,
        out_dir=OUT_DIR,
        arm=arm,
        use_relaxed_t=True,
        render_ortho_qa=True,
        render_neutral_parity=True,
        render_beauty_front=True,
        render_beauty_3q=True,
        render_beauty_back=True,
        render_face_macro=True,
        beauty_prefix="v3_",
    )

    with s3.apply_lookdev_relaxed_t(arm):
        # 3. Left profile (+90 deg) — rotate cyclorama to match camera azimuth (zero black void band!)
        cyc = st.get("cyclorama")
        if cyc is not None:
            cyc.rotation_euler.z = math.radians(90.0)
            bpy.context.view_layer.update()
        rendered["left"] = _render_cam(scene, col, "Cam_Left90", c, 90.0, h, 90.0, 0.80, OUT_DIR / "v3_left_90mm.png")
        if cyc is not None:
            cyc.rotation_euler.z = 0.0
            bpy.context.view_layer.update()
        # 6. Torso/chest/coat blood & folds closeup
        rendered["torso"] = _render_cam(scene, col, "Cam_Torso90", Vector((0.0, -0.02, 0.98)), -10.0, 0.78, 90.0, 0.82, OUT_DIR / "v3_torso_90mm.png")
        # 7. Legs/thigh straps/kneepads/boots grounding closeup
        rendered["legs_boots"] = _render_cam(scene, col, "Cam_Legs90", Vector((0.0, -0.02, 0.40)), -12.0, 0.84, 90.0, 0.84, OUT_DIR / "v3_legs_boots_90mm.png")

    # 12. Deep Crouch combat pose rendered directly from export_ao.blend (exact v3 textures + AO!)
    boot_objs = [o for o in meshes if "outsole" in o.name.lower() or "boot" in o.name.lower()]
    sp.apply_pose(arm, "Deep Crouch", boot_objs)

    # Merged boot meshes in export_ao.blend lack _L/_R suffixes, so balance L (wx>0) vs R (wx<0) explicitly!
    def _side_min_z_world(is_left: bool) -> float:
        deps_t = bpy.context.evaluated_depsgraph_get()
        deps_t.update()
        mz = 999.0
        for bo in boot_objs:
            ev = bo.evaluated_get(deps_t)
            me = ev.to_mesh()
            mw = ev.matrix_world
            for v in me.vertices:
                w = mw @ v.co
                if (w.x > 0.0) == is_left and w.z < mz:
                    mz = w.z
            ev.to_mesh_clear()
        return mz

    def _flatten_right_foot(yaw_deg: float = -26.0) -> None:
        from mathutils import Euler
        ft_pb = sp.find_pb(arm, "RightFoot")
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

    r_hip = (16.0, 14.0, -9.0)
    r_knee = 40.0
    lz = _side_min_z_world(True)
    for _ in range(14):
        rz = _side_min_z_world(False)
        err = rz - lz
        if abs(err) < 0.0004:
            break
        r_knee = max(12.0, min(85.0, r_knee - err * 130.0))
        sp.set_leg_fk(arm, "Right", r_hip, r_knee, (-6.0, 0.0, 0.0), 0.0)
        _flatten_right_foot(-26.0)
        bpy.context.view_layer.update()
    sp.ground_armature_to_floor(arm, boot_objs, 0.0)

    bpy.context.view_layer.update()
    mn_p, mx_p = s3.hero_world_bounds(meshes)
    h_p = max(1.0, mx_p.z - mn_p.z)
    c_p = Vector(((mn_p.x + mx_p.x) * 0.5, (mn_p.y + mx_p.y) * 0.5, mn_p.z + h_p * 0.50))
    rendered["pose_combat"] = _render_cam(scene, col, "Cam_PoseCombat", c_p, -26.0, h_p, 90.0, 0.78, OUT_DIR / "v3_pose_combat_90mm.png", elev_deg=6.0)
    sp.reset_pose(arm)
    print(f"[render-clara-v3] DONE {len(rendered)} PNGs:", list(rendered.keys()))


if __name__ == "__main__":
    main()
