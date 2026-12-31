"""Render all 6 required full-resolution Cycles preview PNGs for Leo 03_bare_hands_nails.

Cycles CPU + OpenImageDenoise (RGB_ALBEDO_NORMAL) + AgX - Punchy,
max_bounces = 8, transparent_max_bounces = 16, dark charcoal #121315 studio backdrop.

Outputs under ./previews/ (768x768 / 40 spp by default):
  1. closeup_hand_left_top.png    (dorsal Left bare hand + 5 sculpted nails)
  2. closeup_hand_left_palm.png   (palmar Left bare hand: thenar/hypothenar/creases/calluses)
  3. closeup_hand_right_top.png   (dorsal Right bare hand + 5 sculpted nails, L->R mirror proof)
  4. xray_hand_left.png           (translucent Leo_Hand_L + 15/15 LEO_RIG finger bones dead-center)
  5. xray_hand_right.png          (translucent Leo_Hand_R + 15/15 LEO_RIG finger bones dead-center)
  6. fist_pose_test.png           (posed Right fist curl w/ Dual Quat LEO_RIG: smooth thumb wrap,
                                   zero dorsal wrist Thumb1 crease, seated nails!)

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --factory-startup --python render_hand_previews.py -- [--draft | --final]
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
BLEND_FILE = PART_DIR / "bare_hands_nails.blend"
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

    world = bpy.data.worlds.new("LeoHandsStudioWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    lp = nt.nodes.new("ShaderNodeLightPath")
    bg_lit = nt.nodes.new("ShaderNodeBackground")
    bg_lit.inputs["Color"].default_value = (*_hex_lin("#1C1E22"), 1.0)
    bg_lit.inputs["Strength"].default_value = 0.95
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
    dist: float = 0.48,
    z_sign: float = 1.0,
    energy_scale: float = 0.80,
) -> None:
    """Raking 4-point macro skin lighting sculpted to reveal tendons, knuckles, pores, nails & palm creases."""
    for o in list(col.objects):
        if o.type == "LIGHT":
            bpy.data.objects.remove(o, do_unlink=True)
    e = ((dist / 0.50) ** 2) * energy_scale
    # Crisp 3.4:1 raking key-to-fill ratio carves out tendons, knuckles, pores & creases without washing out skin!
    add_area(
        col, "_Key",
        target + Vector((-dist * 0.78, -dist * 0.62, z_sign * dist * 0.54)),
        target, 9.6 * e, (1.0, 0.96, 0.91), dist * 0.48,
    )
    add_area(
        col, "_Fill",
        target + Vector((dist * 0.88, -dist * 0.42, z_sign * dist * 0.44)),
        target, 2.8 * e, (0.86, 0.92, 1.0), dist * 0.95,
    )
    add_area(
        col, "_Rim",
        target + Vector((dist * 0.25, dist * 0.92, z_sign * dist * 0.46)),
        target, 8.2 * e, (0.94, 0.97, 1.0), dist * 0.52,
    )
    add_area(
        col, "_BackBounce",
        target + Vector((0.0, -dist * 0.25, -z_sign * dist * 0.90)),
        target, 2.6 * e, (0.92, 0.94, 0.98), dist * 1.05,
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
    lens: float = 65.0,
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


def _make_xray_skin_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new("_LeoXRayHandSkin")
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
    ma.inputs[1].default_value = 0.42
    ma.inputs[2].default_value = 0.16
    nt.links.new(lw.outputs["Facing"], ma.inputs[0])
    em.inputs["Color"].default_value = (0.42, 0.76, 0.98, 1.0)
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
    """Re-open bare_hands_nails.blend fresh, bind to LEO_RIG w/ Dual Quat, pose full masculine Right fist."""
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
        dt.objects = ["LEO_RIG"]
    arm = dt.objects[0]
    rig_col.objects.link(arm)

    # Bind all 4 meshes to LEO_RIG with Dual Quaternion skinning (matching master assembly!)
    part_col = bpy.data.collections["PART_BARE_HANDS_NAILS"]
    for o in part_col.objects:
        if o.type == "MESH":
            mod = o.modifiers.new("Armature", "ARMATURE")
            mod.object = arm
            mod.use_deform_preserve_volume = True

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

    # Full masculine Right combat fist curl (4 fingers + anatomically measured opposing thumb wrap!)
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

    # Measured LEO_RIG RightHandThumb local axes: +X flexes palmar-ulnar, -Z swings palmar across Index2/Middle2!
    set_rot_deg("mixamorig:RightHandThumb1", 30.0, -12.0, -10.0)
    set_rot_deg("mixamorig:RightHandThumb2", 34.0, 0.0, -6.0)
    set_rot_deg("mixamorig:RightHandThumb3", 36.0, 0.0, 0.0)

    bpy.context.view_layer.update()

    # Quantitative posed nail-to-skin seating audit on curled Right fist!
    hand_r = bpy.data.objects["Leo_Hand_R"]
    nails_r = bpy.data.objects["Leo_Nails_R"]
    deps = bpy.context.evaluated_depsgraph_get()
    ev_h = hand_r.evaluated_get(deps)
    em_h = ev_h.to_mesh()
    ev_n = nails_r.evaluated_get(deps)
    em_n = ev_n.to_mesh()

    bvh_h = BVHTree.FromPolygons(
        [hand_r.matrix_world @ v.co for v in em_h.vertices],
        [list(p.vertices) for p in em_h.polygons],
    )
    nail_dists = []
    for v in em_n.vertices:
        wp = nails_r.matrix_world @ v.co
        loc, nrm, _i, dist = bvh_h.find_nearest(wp)
        if loc is not None:
            nail_dists.append(float(dist) * 1000.0)
    ev_h.to_mesh_clear()
    ev_n.to_mesh_clear()

    r_th3 = arm.pose.bones["mixamorig:RightHandThumb3"].tail.copy()
    r_i2 = arm.pose.bones["mixamorig:RightHandIndex2"].tail.copy()
    r_m2 = arm.pose.bones["mixamorig:RightHandMiddle2"].tail.copy()
    hand_head = arm.pose.bones["mixamorig:RightHand"].head.copy()
    mid1_head = arm.pose.bones["mixamorig:RightHandMiddle1"].head.copy()

    bpy.ops.object.mode_set(mode="OBJECT")

    # Hide Left hand so camera frames strictly the posed Right fist cleanly
    bpy.data.objects["Leo_Hand_L"].hide_render = True
    bpy.data.objects["Leo_Nails_L"].hide_render = True

    ftgt = hand_head.lerp(mid1_head, 0.50) + Vector((-0.005, -0.014, -0.016))
    setup_studio_lights(rig_col, ftgt, dist=0.42, z_sign=1.0, energy_scale=0.80)

    # 3/4 dorsal-anterior macro angle clearly displaying curled knuckles, wrapped thumb, seated nails & smooth dorsal wrist!
    cam_pos = ftgt + Vector((-0.14, -0.25, 0.14))
    render_shot(
        scene, cam, cam_pos, ftgt,
        OUT_DIR / "fist_pose_test.png",
        ortho_scale=None, lens=76.0,
    )

    audit = {
        "posed_right_fist_nail_max_surface_dist_mm": round(max(nail_dists), 3) if nail_dists else None,
        "posed_right_fist_nail_mean_surface_dist_mm": round(sum(nail_dists) / len(nail_dists), 3) if nail_dists else None,
        "right_fist_thumb_to_idx2_mm": round((r_th3 - r_i2).length * 1000.0, 2),
        "right_fist_thumb_to_mid2_mm": round((r_th3 - r_m2).length * 1000.0, 2),
        "nails_seated_cleanly": bool(nail_dists and max(nail_dists) < 1.0),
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

    hand_l = bpy.data.objects["Leo_Hand_L"]
    hand_r = bpy.data.objects["Leo_Hand_R"]
    nails_l = bpy.data.objects["Leo_Nails_L"]
    nails_r = bpy.data.objects["Leo_Nails_R"]

    l_pts = [hand_l.matrix_world @ Vector(c) for c in hand_l.bound_box]
    l_min = Vector((min(p.x for p in l_pts), min(p.y for p in l_pts), min(p.z for p in l_pts)))
    l_max = Vector((max(p.x for p in l_pts), max(p.y for p in l_pts), max(p.z for p in l_pts)))
    l_center = (l_min + l_max) * 0.5
    r_center = Vector((-l_center.x, l_center.y, l_center.z))

    # 1. closeup_hand_left_top.png
    if _want("closeup_hand_left_top"):
        setup_studio_lights(rig_col, l_center, dist=0.45, z_sign=1.0, energy_scale=0.80)
        render_shot(
            scene, cam,
            l_center + Vector((-0.025, -0.085, 0.375)),
            l_center + Vector((0.008, -0.008, 0.002)),
            OUT_DIR / "closeup_hand_left_top.png",
            ortho_scale=None, lens=60.0,
        )

    # 2. closeup_hand_left_palm.png
    if _want("closeup_hand_left_palm"):
        setup_studio_lights(rig_col, l_center, dist=0.45, z_sign=-1.0, energy_scale=0.82)
        render_shot(
            scene, cam,
            l_center + Vector((-0.025, -0.075, -0.375)),
            l_center + Vector((0.008, -0.008, -0.002)),
            OUT_DIR / "closeup_hand_left_palm.png",
            ortho_scale=None, lens=60.0,
            up_hint=Vector((0.0, 1.0, 0.0)),
        )

    # 3. closeup_hand_right_top.png
    if _want("closeup_hand_right_top"):
        setup_studio_lights(rig_col, r_center, dist=0.45, z_sign=1.0, energy_scale=0.80)
        render_shot(
            scene, cam,
            r_center + Vector((0.025, -0.085, 0.375)),
            r_center + Vector((-0.008, -0.008, 0.002)),
            OUT_DIR / "closeup_hand_right_top.png",
            ortho_scale=None, lens=60.0,
        )

    # 4 & 5. xray_hand_left.png & xray_hand_right.png
    if _want("xray_hand_left") or _want("xray_hand_right"):
        with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (_df, dt):
            dt.objects = ["LEO_RIG"]
        arm = dt.objects[0]
        rig_col.objects.link(arm)

        xray_mat = _make_xray_skin_mat()
        for o in (hand_l, hand_r):
            o.data.materials.clear()
            o.data.materials.append(xray_mat)
        nails_l.hide_render = True
        nails_r.hide_render = True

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
                r1 = max(0.0018, min(0.011, dv.length * 0.085))
                bpy.ops.mesh.primitive_cone_add(
                    vertices=4,
                    radius1=r1,
                    radius2=max(0.0007, r1 * 0.22),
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

        if _want("xray_hand_left"):
            render_shot(
                scene, cam,
                l_center + Vector((0.0, -0.06, 0.65)),
                l_center + Vector((0.010, -0.010, 0.0)),
                OUT_DIR / "xray_hand_left.png",
                ortho_scale=0.27,
                up_hint=Vector((0.0, 1.0, 0.0)),
            )
        if _want("xray_hand_right"):
            render_shot(
                scene, cam,
                r_center + Vector((0.0, -0.06, 0.65)),
                r_center + Vector((-0.010, -0.010, 0.0)),
                OUT_DIR / "xray_hand_right.png",
                ortho_scale=0.27,
                up_hint=Vector((0.0, 1.0, 0.0)),
            )

    # 6. fist_pose_test.png
    if _want("fist_pose_test"):
        fist_audit = render_fist_pose_test(res=res, samples=samples)
        (OUT_DIR / "fist_pose_audit.json").write_text(json.dumps(fist_audit, indent=2), encoding="utf-8")
    print(f"[preview] Preview renders complete (res={res}, samples={samples}, only={only_set})!")


if __name__ == "__main__":
    main()
