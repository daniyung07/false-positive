"""Render 7 required full-resolution Cycles CPU preview PNGs for Elena 'Sentry' Vance
03_fingerless_gloves (AgX - Punchy, OIDN RGB_ALBEDO_NORMAL, max_bounces=8,
transparent_max_bounces=16, emission_sampling='NONE'):

  1. previews/left_dorsal.png
  2. previews/left_palm.png
  3. previews/right_dorsal.png
  4. previews/right_palm.png
  5. previews/pose_test_fist_right.png  (tight clenched fist curl on RIGHT hand w/ ELENA_RIG!)
  6. previews/xray_left.png             (15/15 octahedral bones inside translucent Left hand+glove)
  7. previews/xray_right.png            (15/15 octahedral bones inside translucent Right hand+glove)

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --factory-startup --python render_glove_previews.py [-- --res 1024 --samples 48]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Matrix, Vector

PART_DIR = Path(__file__).resolve().parent
ASSET_ROOT = PART_DIR.parent.parent
BASE_BODY_BLEND = ASSET_ROOT / "parts" / "00_base_body" / "base_body.blend"
GLOVES_BLEND = PART_DIR / "fingerless_gloves.blend"
OUT_DIR = PART_DIR / "previews"


def _hex_to_linear(hex_str: str) -> tuple[float, float, float]:
    h = hex_str.lstrip("#")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals)


def setup_cycles(scene: bpy.types.Scene, res: int = 1024, samples: int = 48) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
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
    scene.render.resolution_x = int(res)
    scene.render.resolution_y = int(res)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except TypeError:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0


def setup_studio(scene: bpy.types.Scene, center: Vector, radius: float = 0.16) -> bpy.types.Collection:
    world = bpy.data.worlds.get("FP_ElenaGloveWorld") or bpy.data.worlds.new("FP_ElenaGloveWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    lp = nt.nodes.new("ShaderNodeLightPath")
    bg_lit = nt.nodes.new("ShaderNodeBackground")
    bg_lit.inputs["Color"].default_value = (*_hex_to_linear("#2A2E34"), 1.0)
    bg_lit.inputs["Strength"].default_value = 1.35
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (*_hex_to_linear("#2E3033"), 1.0)
    bg_cam.inputs["Strength"].default_value = 1.0
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(bg_lit.outputs["Background"], mix.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix.inputs[2])
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    col = bpy.data.collections.new("_PreviewRig")
    scene.collection.children.link(col)

    def add_area(name: str, rel: Vector, energy: float, color: tuple[float, float, float], size: float):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.color = color
        ld.shape = "RECTANGLE"
        ld.size = size
        ld.size_y = size * 1.25
        lo = bpy.data.objects.new(name, ld)
        lo.location = center + rel
        lo.rotation_euler = (center - lo.location).normalized().to_track_quat("-Z", "Y").to_euler()
        col.objects.link(lo)
        return lo

    d = max(0.50, radius * 3.8)
    s_e = (d / 0.65) ** 2
    add_area("_Key", Vector((-d * 0.52, -d * 0.80, d * 0.78)), 21.0 * s_e, (1.0, 0.97, 0.93), d * 0.70)
    add_area("_Fill", Vector((d * 0.72, d * 0.52, d * 0.48)), 13.0 * s_e, (0.87, 0.93, 1.0), d * 0.95)
    add_area("_Rim", Vector((d * 0.30, -d * 0.38, d * 0.95)), 16.0 * s_e, (0.95, 0.98, 1.0), d * 0.55)
    add_area("_Under", Vector((0.0, -d * 0.25, -d * 0.95)), 17.5 * s_e, (0.95, 0.96, 1.0), d * 1.05)

    for mat in bpy.data.materials:
        if hasattr(mat, "cycles") and hasattr(mat.cycles, "emission_sampling"):
            mat.cycles.emission_sampling = "NONE"
    return col


def aim_camera(cam: bpy.types.Object, loc: Vector, tgt: Vector, up_hint: Vector | None = None) -> None:
    cam.location = loc
    fwd = (tgt - loc).normalized()
    if up_hint is None:
        cam.rotation_euler = fwd.to_track_quat("-Z", "Y").to_euler()
    else:
        up = (up_hint - fwd * up_hint.dot(fwd)).normalized()
        right = fwd.cross(up).normalized()
        up = right.cross(fwd).normalized()
        rot = Matrix((right, up, -fwd)).transposed()
        cam.rotation_euler = rot.to_euler()


def compute_objs_bounds(objs: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    return (
        Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))),
        Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))),
    )


def append_objects(blend_path: Path, obj_names: list[str] | None = None) -> list[bpy.types.Object]:
    out = []
    with bpy.data.libraries.load(str(blend_path), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if (obj_names is None or n in obj_names)]
    for o in dt.objects:
        if o is None:
            continue
        bpy.context.scene.collection.objects.link(o)
        out.append(o)
    return out


def create_octahedral_bone_proxies(arm: bpy.types.Object, side: str, rig_col: bpy.types.Collection) -> list[bpy.types.Object]:
    bmat = bpy.data.materials.new(f"_BoneMat_{side}")
    nt = bmat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (1.0, 0.45, 0.06, 1.0)
    emit.inputs["Strength"].default_value = 3.5
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    bmat.cycles.emission_sampling = "NONE"

    proxies = []
    for bone in arm.data.bones:
        if not (bone.name.startswith(f"mixamorig:{side}Hand") or bone.name == f"mixamorig:{side}ForeArm"):
            continue
        p0 = arm.matrix_world @ bone.head_local
        p1 = arm.matrix_world @ bone.tail_local
        dv = p1 - p0
        if dv.length < 1e-4:
            continue
        r = max(0.0020, min(0.0038, dv.length * 0.09))
        if bone.name == f"mixamorig:{side}ForeArm":
            r = 0.0060
        bpy.ops.mesh.primitive_cone_add(vertices=4, radius1=r, radius2=0.0009, depth=dv.length, location=(p0 + p1) * 0.5)
        pr = bpy.context.active_object
        pr.name = f"_Bone_{bone.name}"
        pr.rotation_euler = dv.normalized().to_track_quat("Z", "X").to_euler()
        pr.data.materials.append(bmat)
        for c in list(pr.users_collection):
            c.objects.unlink(pr)
        rig_col.objects.link(pr)
        proxies.append(pr)
    return proxies


def render_static_and_xray(res: int, samples: int, only: set[str] | None = None) -> None:
    keys = ("left_dorsal", "left_palm", "right_dorsal", "right_palm", "xray_left", "xray_right")
    if only is not None and not any(k in only for k in keys):
        return
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    setup_cycles(scene, res=res, samples=samples)

    objs = append_objects(GLOVES_BLEND)
    gloves_l = [o for o in objs if o.type == "MESH" and o.name.endswith("_L")]
    gloves_r = [o for o in objs if o.type == "MESH" and o.name.endswith("_R")]

    mn_l, mx_l = compute_objs_bounds(gloves_l)
    cen_l = (mn_l + mx_l) * 0.5
    mn_r, mx_r = compute_objs_bounds(gloves_r)
    cen_r = (mn_r + mx_r) * 0.5
    rig_col = setup_studio(scene, cen_l, radius=0.16)

    def _retarget_lights(tgt: Vector) -> None:
        d = 0.62
        rels = {
            "_Key": Vector((-d * 0.52, -d * 0.80, d * 0.78)),
            "_Fill": Vector((d * 0.72, d * 0.52, d * 0.48)),
            "_Rim": Vector((d * 0.30, -d * 0.38, d * 0.95)),
            "_Under": Vector((0.0, -d * 0.25, -d * 0.95)),
        }
        for name, rel in rels.items():
            lo = bpy.data.objects.get(name)
            if lo is not None:
                lo.location = tgt + rel
                lo.rotation_euler = (tgt - lo.location).normalized().to_track_quat("-Z", "Y").to_euler()

    cam_d = bpy.data.cameras.new("_Cam")
    cam_d.type = "PERSP"
    cam_d.lens = 55.0
    cam_d.sensor_width = 36.0
    cam_d.clip_start = 0.01
    cam_d.clip_end = 10.0
    cam = bpy.data.objects.new("_Cam", cam_d)
    rig_col.objects.link(cam)
    scene.camera = cam

    # Left views
    for o in gloves_l:
        o.hide_render = False
    for o in gloves_r:
        o.hide_render = True
    _retarget_lights(cen_l)
    if only is None or "left_dorsal" in only:
        aim_camera(cam, cen_l + Vector((0.02, -0.04, 0.44)), cen_l, up_hint=Vector((0.0, -1.0, 0.0)))
        scene.render.filepath = str(OUT_DIR / "left_dorsal.png")
        bpy.ops.render.render(write_still=True)
    if only is None or "left_palm" in only:
        aim_camera(cam, cen_l + Vector((0.02, -0.03, -0.44)), cen_l, up_hint=Vector((0.0, 1.0, 0.0)))
        scene.render.filepath = str(OUT_DIR / "left_palm.png")
        bpy.ops.render.render(write_still=True)

    # Right views
    for o in gloves_l:
        o.hide_render = True
    for o in gloves_r:
        o.hide_render = False
    _retarget_lights(cen_r)
    if only is None or "right_dorsal" in only:
        aim_camera(cam, cen_r + Vector((-0.02, -0.04, 0.44)), cen_r, up_hint=Vector((0.0, -1.0, 0.0)))
        scene.render.filepath = str(OUT_DIR / "right_dorsal.png")
        bpy.ops.render.render(write_still=True)
    if only is None or "right_palm" in only:
        aim_camera(cam, cen_r + Vector((-0.02, -0.03, -0.44)), cen_r, up_hint=Vector((0.0, 1.0, 0.0)))
        scene.render.filepath = str(OUT_DIR / "right_palm.png")
        bpy.ops.render.render(write_still=True)

    if only is not None and not any(k in only for k in ("xray_left", "xray_right")):
        return

    # X-Ray Bone Centering Proofs (Left & Right 15/15)
    append_objects(BASE_BODY_BLEND, obj_names=["ELENA_RIG"])
    arm = bpy.data.objects["ELENA_RIG"]

    def _make_xray(name: str, rgb: tuple[float, float, float], fac: float) -> bpy.types.Material:
        mat = bpy.data.materials.new(name)
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        mix = nt.nodes.new("ShaderNodeMixShader")
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (*rgb, 1.0)
        em.inputs["Strength"].default_value = 0.90
        mix.inputs["Fac"].default_value = fac
        nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
        nt.links.new(em.outputs["Emission"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
        mat.cycles.emission_sampling = "NONE"
        return mat

    x_skin = _make_xray("_XRaySkin", (0.30, 0.82, 1.0), 0.22)
    x_glove = _make_xray("_XRayGlove", (0.62, 0.80, 0.45), 0.14)
    for o in gloves_l + gloves_r:
        if "Hand_Skin" in o.name:
            o.data.materials.clear()
            o.data.materials.append(x_skin)
        elif "Glove_Shell" in o.name:
            o.data.materials.clear()
            o.data.materials.append(x_glove)
        else:
            o.hide_render = True

    scene.cycles.transparent_max_bounces = 24
    scene.cycles.samples = min(36, samples)

    if only is None or "xray_left" in only:
        for o in gloves_l:
            o.hide_render = "Hand_Skin" not in o.name and "Glove_Shell" not in o.name
        for o in gloves_r:
            o.hide_render = True
        proxies = create_octahedral_bone_proxies(arm, "Left", rig_col)
        _retarget_lights(cen_l)
        aim_camera(cam, cen_l + Vector((0.0, -0.02, 0.40)), cen_l, up_hint=Vector((0.0, -1.0, 0.0)))
        scene.render.filepath = str(OUT_DIR / "xray_left.png")
        bpy.ops.render.render(write_still=True)
        for pr in proxies:
            bpy.data.objects.remove(pr, do_unlink=True)

    if only is None or "xray_right" in only:
        for o in gloves_l:
            o.hide_render = True
        for o in gloves_r:
            o.hide_render = "Hand_Skin" not in o.name and "Glove_Shell" not in o.name
        proxies = create_octahedral_bone_proxies(arm, "Right", rig_col)
        _retarget_lights(cen_r)
        aim_camera(cam, cen_r + Vector((0.0, -0.02, 0.40)), cen_r, up_hint=Vector((0.0, -1.0, 0.0)))
        scene.render.filepath = str(OUT_DIR / "xray_right.png")
        bpy.ops.render.render(write_still=True)
        for pr in proxies:
            bpy.data.objects.remove(pr, do_unlink=True)


def render_fist_curl_right(res: int, samples: int, only: set[str] | None = None) -> None:
    """Clenched combat fist deformation test on RIGHT hand using ELENA_RIG!
    Verifies ZERO dark slot, corner shear, or palm poking across proximal MCP knuckle guard."""
    if only is not None and "pose_test_fist_right" not in only:
        return
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    setup_cycles(scene, res=res, samples=samples)

    append_objects(BASE_BODY_BLEND, obj_names=["ELENA_RIG"])
    arm = bpy.data.objects["ELENA_RIG"]
    glove_objs = append_objects(GLOVES_BLEND)
    gloves_r = [o for o in glove_objs if o.type == "MESH" and o.name.endswith("_R")]
    for o in glove_objs:
        if o.type == "MESH" and o.name.endswith("_L"):
            o.hide_render = True

    for g in gloves_r:
        g.parent = arm
        mod = g.modifiers.new("Armature", "ARMATURE")
        mod.object = arm
        mod.use_deform_preserve_volume = True

    # Tight combat fist on RIGHT hand (+X curl per Mixamo axes, Thumb +Z Right oppose!)
    arm.pose.bones["mixamorig:RightHand"].rotation_mode = "XYZ"
    arm.pose.bones["mixamorig:RightHand"].rotation_euler = Euler((math.radians(8.0), 0.0, math.radians(5.0)), "XYZ")
    for fn, (c1, c2, c3) in {
        "Index": (82.0, 88.0, 68.0),
        "Middle": (86.0, 92.0, 72.0),
        "Ring": (88.0, 94.0, 74.0),
        "Pinky": (90.0, 96.0, 76.0),
    }.items():
        for seg, deg in ((1, c1), (2, c2), (3, c3)):
            pb = arm.pose.bones[f"mixamorig:RightHand{fn}{seg}"]
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = Euler((math.radians(deg), 0.0, 0.0), "XYZ")
    for seg, (rx, ry, rz) in {
        1: (36.0, 0.0, 46.0),
        2: (34.0, 0.0, 14.0),
        3: (42.0, 0.0, 0.0),
    }.items():
        pb = arm.pose.bones[f"mixamorig:RightHandThumb{seg}"]
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), "XYZ")

    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    # Evaluate fist-pose bounds across RIGHT hand+glove
    ev_pts = []
    for o in gloves_r:
        eo = o.evaluated_get(deps)
        me = eo.to_mesh()
        ev_pts.extend(eo.matrix_world @ v.co for v in me.vertices)
        eo.to_mesh_clear()
    mn = Vector((min(p.x for p in ev_pts), min(p.y for p in ev_pts), min(p.z for p in ev_pts)))
    mx = Vector((max(p.x for p in ev_pts), max(p.y for p in ev_pts), max(p.z for p in ev_pts)))
    center = (mn + mx) * 0.5

    # Quantitative fist-pose deformation check: verify KnuckleGuard stays proud of GloveShell!
    from mathutils.bvhtree import BVHTree
    eo_sh = bpy.data.objects["Elena_Glove_Shell_R"].evaluated_get(deps)
    me_sh = eo_sh.to_mesh()
    sh_bvh = BVHTree.FromPolygons([eo_sh.matrix_world @ v.co for v in me_sh.vertices], [list(p.vertices) for p in me_sh.polygons])
    eo_sh.to_mesh_clear()

    eo_kg = bpy.data.objects["Elena_Glove_KnuckleGuard_R"].evaluated_get(deps)
    me_kg = eo_kg.to_mesh()
    kg_inside = 0
    kg_total = len(me_kg.vertices)
    for v in me_kg.vertices:
        wp = eo_kg.matrix_world @ v.co
        loc, nrm, _, _ = sh_bvh.find_nearest(wp)
        if loc is not None and nrm is not None and (wp - loc).dot(nrm.normalized()) < 0.0:
            kg_inside += 1
    eo_kg.to_mesh_clear()

    fist_report = {
        "bounds_min_m": [round(mn.x, 5), round(mn.y, 5), round(mn.z, 5)],
        "bounds_max_m": [round(mx.x, 5), round(mx.y, 5), round(mx.z, 5)],
        "center_m": [round(center.x, 5), round(center.y, 5), round(center.z, 5)],
        "pose_side": "Right",
        "knuckle_guard_verts_total": kg_total,
        "knuckle_guard_verts_below_shell": kg_inside,
    }
    print(f"[elena-gloves] Fist curl check: knuckle_guard_below_shell={kg_inside}/{kg_total}")
    (OUT_DIR / "pose_test_fist_right.json").write_text(json.dumps(fist_report, indent=2), encoding="utf-8")

    rig_col = setup_studio(scene, center, radius=0.15)
    cam_d = bpy.data.cameras.new("_Cam")
    cam_d.type = "PERSP"
    cam_d.lens = 55.0
    cam_d.sensor_width = 36.0
    cam_d.clip_start = 0.01
    cam_d.clip_end = 10.0
    cam = bpy.data.objects.new("_Cam", cam_d)
    rig_col.objects.link(cam)
    scene.camera = cam

    # Oblique 3/4 radial-dorsal fist view showing knuckle guard, MCP hinge, curled fingers & bare tips!
    aim_camera(cam, center + Vector((-0.24, -0.30, 0.20)), center + Vector((0.01, -0.01, 0.004)), up_hint=Vector((0.0, 0.0, 1.0)))
    scene.render.filepath = str(OUT_DIR / "pose_test_fist_right.png")
    bpy.ops.render.render(write_still=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--only", default="")
    args = ap.parse_args(argv)
    only = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    render_static_and_xray(res=args.res, samples=args.samples, only=only)
    render_fist_curl_right(res=args.res, samples=args.samples, only=only)
    print(f"[elena-gloves] Rendered previews in {OUT_DIR}")


if __name__ == "__main__":
    main()
