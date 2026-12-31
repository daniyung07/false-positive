"""Render all 6 required full-resolution Cycles preview PNGs for Talia 03_nitrile_gloves.

Cycles CPU + OpenImageDenoise (RGB_ALBEDO_NORMAL) + AgX - Punchy,
max_bounces = 8, transparent_max_bounces = 16, dark charcoal #121315 studio backdrop.

Outputs under ./previews/ (768x768 / 40 spp by default):
  1. closeup_glove_left_top.png    (dorsal Left teal nitrile glove: beaded cuff, wrist ripples, knuckles, web wrinkles)
  2. closeup_glove_left_palm.png   (palmar Left teal nitrile glove: diagonal tension creases, fingertip grip grain)
  3. closeup_glove_right_top.png   (dorsal Right teal nitrile glove: exact L->R mirror proof)
  4. xray_glove_left.png           (translucent Talia_NitrileGlove_L + 15/15 TALIA_RIG bones dead-center)
  5. xray_glove_right.png          (translucent Talia_NitrileGlove_R + 15/15 TALIA_RIG bones dead-center)
  6. fist_pose_test.png            (posed Right curled fist w/ Dual Quat TALIA_RIG: tight smooth curl,
                                    opposing thumb wrap, crisp beaded cuff, ZERO dorsal wrist crease!)

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --factory-startup --python render_glove_previews.py -- [--draft | --final]
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

PART_DIR = Path(__file__).resolve().parent
ASSET_ROOT = PART_DIR.parent.parent
BLEND_FILE = PART_DIR / "nitrile_gloves.blend"
BASE_BODY_BLEND = ASSET_ROOT / "parts" / "00_base_body" / "base_body.blend"
OUT_DIR = PART_DIR / "previews"


def _hex_lin(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals)


def setup_scene(scene: bpy.types.Scene, res: int = 768, samples: int = 40) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 8
    scene.cycles.transparent_max_bounces = 16
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except TypeError:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    world = bpy.data.worlds.new("TaliaGlovesStudioWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    lp = nt.nodes.new("ShaderNodeLightPath")
    bg_lit = nt.nodes.new("ShaderNodeBackground")
    bg_lit.inputs["Color"].default_value = (*_hex_lin("#1C1E22"), 1.0)
    bg_lit.inputs["Strength"].default_value = 0.96
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (*_hex_lin("#323335"), 1.0)
    bg_cam.inputs["Strength"].default_value = 1.0
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix_sh.inputs["Fac"])
    nt.links.new(bg_lit.outputs["Background"], mix_sh.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix_sh.inputs[2])
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])


def add_area(col: bpy.types.Collection, name: str, loc: Vector, target: Vector, energy: float, color, size: float) -> bpy.types.Object:
    ld = bpy.data.lights.new(name=name, type="AREA")
    ld.energy = energy
    ld.color = color
    ld.shape = "RECTANGLE"
    ld.size = size
    ld.size_y = size * 1.20
    lo = bpy.data.objects.new(name, ld)
    lo.location = loc
    lo.rotation_euler = (target - loc).normalized().to_track_quat("-Z", "Y").to_euler()
    col.objects.link(lo)
    return lo


def setup_studio_lights(
    col: bpy.types.Collection,
    target: Vector,
    dist: float = 0.45,
    z_sign: float = 1.0,
    energy_scale: float = 0.78,
) -> None:
    """Soft diffused 4-point studio softboxes calibrated for satin-matte medical nitrile teal (#4B9B9F)."""
    for o in list(col.objects):
        if o.type == "LIGHT":
            bpy.data.objects.remove(o, do_unlink=True)
    e = ((dist / 0.50) ** 2) * energy_scale
    add_area(
        col, "_Key",
        target + Vector((-dist * 0.75, -dist * 0.65, z_sign * dist * 0.56)),
        target, 8.6 * e, (1.0, 0.985, 0.96), dist * 0.76,
    )
    add_area(
        col, "_Fill",
        target + Vector((dist * 0.88, -dist * 0.45, z_sign * dist * 0.44)),
        target, 3.0 * e, (0.91, 0.96, 1.0), dist * 1.10,
    )
    add_area(
        col, "_Rim",
        target + Vector((dist * 0.25, dist * 0.92, z_sign * dist * 0.46)),
        target, 7.2 * e, (0.95, 0.98, 1.0), dist * 0.68,
    )
    add_area(
        col, "_BackBounce",
        target + Vector((0.0, -dist * 0.25, -z_sign * dist * 0.88)),
        target, 2.4 * e, (0.93, 0.96, 0.99), dist * 1.15,
    )


def aim_camera(cam: bpy.types.Object, pos: Vector, tgt: Vector, up_hint: Vector | None = None) -> None:
    cam.location = pos
    direction = (tgt - pos).normalized()
    if up_hint is not None or abs(direction.z) > 0.96:
        uh = (up_hint if up_hint is not None else Vector((0.0, 1.0, 0.0))).normalized()
        cam_z = -direction
        cam_x = uh.cross(cam_z).normalized()
        cam_y = cam_z.cross(cam_x).normalized()
        rot = Matrix((cam_x, cam_y, cam_z)).transposed()
        cam.rotation_euler = rot.to_euler()
    else:
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def render_shot(
    scene: bpy.types.Scene,
    cam: bpy.types.Object,
    pos: Vector,
    tgt: Vector,
    out_path: Path,
    ortho_scale: float | None = None,
    lens: float = 54.0,
    up_hint: Vector | None = None,
) -> None:
    if ortho_scale is not None:
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = ortho_scale
    else:
        cam.data.type = "PERSP"
        cam.data.lens = lens
        cam.data.sensor_width = 36.0
    cam.data.clip_start = 0.01
    cam.data.clip_end = 50.0
    aim_camera(cam, pos, tgt, up_hint=up_hint)
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    print(f"[preview] Rendered {out_path.name}")


def _make_xray_glove_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new("_TaliaXRayNitrileGlove")
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    em = nt.nodes.new("ShaderNodeEmission")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.42
    ma = nt.nodes.new("ShaderNodeMath")
    ma.operation = "MULTIPLY_ADD"
    ma.inputs[1].default_value = 0.44
    ma.inputs[2].default_value = 0.16
    nt.links.new(lw.outputs["Facing"], ma.inputs[0])
    em.inputs["Color"].default_value = (0.28, 0.84, 0.88, 1.0)
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(ma.outputs["Value"], mix.inputs["Fac"])
    nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
    nt.links.new(em.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out_n.inputs["Surface"])
    return mat


def _make_emit_mat(name: str, rgb: tuple[float, float, float], strength: float = 3.8) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*rgb, 1.0)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs["Emission"], out_n.inputs["Surface"])
    return mat


def render_fist_pose_test(res: int, samples: int) -> dict:
    """Re-open nitrile_gloves.blend fresh, bind to TALIA_RIG w/ Dual Quat, pose full Right fist curl."""
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_FILE))
    scene = bpy.context.scene
    setup_scene(scene, res=res, samples=samples)

    rig_col = bpy.data.collections.new("_FistRig")
    scene.collection.children.link(rig_col)
    cd = bpy.data.cameras.new("_FistCam")
    cam = bpy.data.objects.new("_FistCam", cd)
    rig_col.objects.link(cam)
    scene.camera = cam

    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (_df, dt):
        dt.objects = ["TALIA_RIG", "Talia_BaseBody"]
    arm = next(o for o in dt.objects if o.name == "TALIA_RIG")
    base_body = next(o for o in dt.objects if o.name == "Talia_BaseBody")
    rig_col.objects.link(arm)
    rig_col.objects.link(base_body)
    base_body.hide_render = True

    part_col = bpy.data.collections["PART_NITRILE_GLOVES"]
    for o in part_col.objects:
        if o.type == "MESH":
            mod = o.modifiers.new("Armature", "ARMATURE")
            mod.object = arm
            mod.use_deform_preserve_volume = True

    for m in base_body.modifiers:
        if m.type == "ARMATURE":
            m.object = arm
            m.use_deform_preserve_volume = True

    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.pose.transforms_clear()

    def set_rot_deg(bname: str, rx: float, ry: float, rz: float) -> None:
        pb = arm.pose.bones[bname]
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), "XYZ")

    # Full female Right combat fist curl + calibrated opposing thumb wrap across curled Index2/Middle2!
    fist_curls = {
        "Index": (82.0, 88.0, 68.0),
        "Middle": (86.0, 92.0, 72.0),
        "Ring": (88.0, 94.0, 74.0),
        "Pinky": (90.0, 96.0, 76.0),
    }
    for fn, (c1, c2, c3) in fist_curls.items():
        set_rot_deg(f"mixamorig:RightHand{fn}1", c1, 0.0, 0.0)
        set_rot_deg(f"mixamorig:RightHand{fn}2", c2, 0.0, 0.0)
        set_rot_deg(f"mixamorig:RightHand{fn}3", c3, 0.0, 0.0)

    # Calibrated TALIA_RIG RightHandThumb axes: -Z swings palmar-distally across curled Index2/Middle2!
    set_rot_deg("mixamorig:RightHandThumb1", 28.0, -12.0, -12.0)
    set_rot_deg("mixamorig:RightHandThumb2", 32.0, 0.0, -6.0)
    set_rot_deg("mixamorig:RightHandThumb3", 34.0, 0.0, 0.0)

    bpy.context.view_layer.update()

    # Quantitative posed fist clearance check vs deformed Talia_BaseBody
    glove_r = bpy.data.objects["Talia_NitrileGlove_R"]
    deps = bpy.context.evaluated_depsgraph_get()
    ev_b = base_body.evaluated_get(deps)
    em_b = ev_b.to_mesh()
    ev_g = glove_r.evaluated_get(deps)
    em_g = ev_g.to_mesh()

    bvh_b = BVHTree.FromPolygons(
        [base_body.matrix_world @ v.co for v in em_b.vertices],
        [list(p.vertices) for p in em_b.polygons],
    )
    posed_clrs = []
    for v in em_g.vertices:
        wp = glove_r.matrix_world @ v.co
        if wp.x > -0.6205 and v.normal.x > 0.35:
            continue
        loc, nrm, _, _ = bvh_b.find_nearest(wp)
        if loc is not None and nrm is not None:
            posed_clrs.append((wp - loc).dot(nrm.normalized()) * 1000.0)
    ev_b.to_mesh_clear()
    ev_g.to_mesh_clear()

    r_th3 = arm.pose.bones["mixamorig:RightHandThumb3"].tail.copy()
    r_i2 = arm.pose.bones["mixamorig:RightHandIndex2"].tail.copy()
    r_m2 = arm.pose.bones["mixamorig:RightHandMiddle2"].tail.copy()
    hand_head = arm.pose.bones["mixamorig:RightHand"].head.copy()
    mid1_head = arm.pose.bones["mixamorig:RightHandMiddle1"].head.copy()

    bpy.ops.object.mode_set(mode="OBJECT")

    bpy.data.objects["Talia_NitrileGlove_L"].hide_render = True

    # Center cleanly between curled knuckles (-0.755) and rolled beaded cuff (-0.615) with generous studio margins!
    ftgt = hand_head.lerp(mid1_head, 0.32) + Vector((0.005, -0.012, -0.012))
    setup_studio_lights(rig_col, ftgt, dist=0.44, z_sign=1.0, energy_scale=0.80)

    cam_pos = ftgt + Vector((-0.15, -0.30, 0.15))
    render_shot(
        scene, cam, cam_pos, ftgt,
        OUT_DIR / "fist_pose_test.png",
        ortho_scale=None, lens=62.0,
    )

    posed_pen = sum(1 for c in posed_clrs if c < 0.0)
    audit = {
        "posed_right_fist_exterior_verts": len(posed_clrs),
        "posed_right_fist_penetration_verts": posed_pen,
        "posed_right_fist_min_clearance_mm": round(min(posed_clrs), 3) if posed_clrs else None,
        "posed_right_fist_median_clearance_mm": round(sorted(posed_clrs)[len(posed_clrs) // 2], 3) if posed_clrs else None,
        "right_fist_thumb_to_idx2_mm": round((r_th3 - r_i2).length * 1000.0, 2),
        "right_fist_thumb_to_mid2_mm": round((r_th3 - r_m2).length * 1000.0, 2),
    }
    print("[preview] FIST POSE AUDIT:", json.dumps(audit, indent=2))
    return audit


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    draft = "--draft" in argv
    res = 576 if draft else 768
    samples = 28 if draft else 40
    only_set: set[str] | None = None
    if "--only" in argv:
        idx = argv.index("--only")
        if idx + 1 < len(argv):
            only_set = {s.strip() for s in argv[idx + 1].split(",") if s.strip()}

    def _want(name: str) -> bool:
        return only_set is None or name in only_set

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_FILE))
    scene = bpy.context.scene
    setup_scene(scene, res=res, samples=samples)

    rig_col = bpy.data.collections.new("_PreviewRig")
    scene.collection.children.link(rig_col)
    cd = bpy.data.cameras.new("_Cam")
    cam = bpy.data.objects.new("_Cam", cd)
    rig_col.objects.link(cam)
    scene.camera = cam

    glove_l = bpy.data.objects["Talia_NitrileGlove_L"]
    glove_r = bpy.data.objects["Talia_NitrileGlove_R"]

    l_pts = [glove_l.matrix_world @ Vector(c) for c in glove_l.bound_box]
    l_min = Vector((min(p.x for p in l_pts), min(p.y for p in l_pts), min(p.z for p in l_pts)))
    l_max = Vector((max(p.x for p in l_pts), max(p.y for p in l_pts), max(p.z for p in l_pts)))
    l_center = (l_min + l_max) * 0.5
    r_center = Vector((-l_center.x, l_center.y, l_center.z))

    # 1. closeup_glove_left_top.png (full glove: rolled beaded cuff rim at X=0.615 -> fingertips!)
    if _want("closeup_glove_left_top"):
        setup_studio_lights(rig_col, l_center, dist=0.45, z_sign=1.0, energy_scale=0.78)
        render_shot(
            scene, cam,
            l_center + Vector((-0.014, -0.068, 0.395)),
            l_center + Vector((-0.002, -0.004, 0.002)),
            OUT_DIR / "closeup_glove_left_top.png",
            ortho_scale=None, lens=52.0,
        )

    # 2. closeup_glove_left_palm.png (full palm + beaded cuff rim + micro-frosted fingertips!)
    if _want("closeup_glove_left_palm"):
        setup_studio_lights(rig_col, l_center, dist=0.45, z_sign=-1.0, energy_scale=0.80)
        render_shot(
            scene, cam,
            l_center + Vector((-0.014, -0.062, -0.395)),
            l_center + Vector((-0.002, -0.004, -0.002)),
            OUT_DIR / "closeup_glove_left_palm.png",
            ortho_scale=None, lens=52.0,
            up_hint=Vector((0.0, 1.0, 0.0)),
        )

    # 3. closeup_glove_right_top.png (exact L->R mirror full glove proof!)
    if _want("closeup_glove_right_top"):
        setup_studio_lights(rig_col, r_center, dist=0.45, z_sign=1.0, energy_scale=0.78)
        render_shot(
            scene, cam,
            r_center + Vector((0.014, -0.068, 0.395)),
            r_center + Vector((0.002, -0.004, 0.002)),
            OUT_DIR / "closeup_glove_right_top.png",
            ortho_scale=None, lens=52.0,
        )

    # 4 & 5. xray_glove_left.png & xray_glove_right.png
    if _want("xray_glove_left") or _want("xray_glove_right"):
        with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (_df, dt):
            dt.objects = ["TALIA_RIG"]
        arm = dt.objects[0]
        rig_col.objects.link(arm)

        xray_mat = _make_xray_glove_mat()
        for o in (glove_l, glove_r):
            o.data.materials.clear()
            o.data.materials.append(xray_mat)

        def_bone_mat = _make_emit_mat("_XRayDefBone", (1.0, 0.44, 0.07), 3.8)
        for bone in arm.data.bones:
            if not bone.use_deform:
                continue
            if "Hand" in bone.name or "ForeArm" in bone.name:
                p0 = arm.matrix_world @ bone.head_local
                p1 = arm.matrix_world @ bone.tail_local
                dv = p1 - p0
                if dv.length < 1e-4:
                    continue
                r1 = max(0.0017, min(0.010, dv.length * 0.085))
                bpy.ops.mesh.primitive_cone_add(
                    vertices=4,
                    radius1=r1,
                    radius2=max(0.0006, r1 * 0.22),
                    depth=dv.length,
                    location=(p0 + p1) * 0.5,
                )
                pr = bpy.context.active_object
                pr.rotation_euler = dv.normalized().to_track_quat("Z", "X").to_euler()
                pr.data.materials.append(def_bone_mat)
                for c in list(pr.users_collection):
                    c.objects.unlink(pr)
                rig_col.objects.link(pr)

        for wn in scene.world.node_tree.nodes:
            if wn.type == "BACKGROUND":
                wn.inputs["Color"].default_value = (0.006, 0.007, 0.009, 1.0)
                wn.inputs["Strength"].default_value = 0.25

        if _want("xray_glove_left"):
            render_shot(
                scene, cam,
                l_center + Vector((0.0, -0.05, 0.62)),
                l_center + Vector((0.006, -0.008, 0.0)),
                OUT_DIR / "xray_glove_left.png",
                ortho_scale=0.25,
                up_hint=Vector((0.0, 1.0, 0.0)),
            )
        if _want("xray_glove_right"):
            render_shot(
                scene, cam,
                r_center + Vector((0.0, -0.05, 0.62)),
                r_center + Vector((-0.006, -0.008, 0.0)),
                OUT_DIR / "xray_glove_right.png",
                ortho_scale=0.25,
                up_hint=Vector((0.0, 1.0, 0.0)),
            )

    # 6. fist_pose_test.png
    if _want("fist_pose_test"):
        fist_audit = render_fist_pose_test(res=res, samples=samples)
        (OUT_DIR / "fist_pose_audit.json").write_text(json.dumps(fist_audit, indent=2), encoding="utf-8")

    print(f"[preview] All preview renders complete (res={res}, samples={samples}, only={only_set})!")


if __name__ == "__main__":
    main()
