"""Render 6 individual 1024x1024 Cycles CPU preview PNGs for Jax Okafor's
03_armored_tactical_gloves (AgX - Punchy, max_bounces=8, transparent_max_bounces=16,
emission_sampling='NONE', OIDN RGB_ALBEDO_NORMAL, dark charcoal #121315 backdrop):

  1. previews/dorsal_left.png               (full dorsal view Left +X glove)
  2. previews/palm_left.png                 (full palmar view Left +X glove)
  3. previews/side_cuff_knuckle_closeup.png (3/4 side closeup: knuckle plate, bumpers, cuff, Velcro tab)
  4. previews/xray_fingers_left.png         (ultra-zoomed X-Ray Octahedral bones Left +X 15/15)
  5. previews/xray_fingers_right.png        (ultra-zoomed X-Ray Octahedral bones Right -X 15/15)
  6. previews/fist_curl_test.png            (curled fist deformation test on JAX_RIG!)

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --factory-startup --python render_glove_previews.py [-- --samples 56 --res 1024]
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector

PART_DIR = Path(__file__).resolve().parent
ASSET_ROOT = PART_DIR.parent.parent
BASE_BODY_BLEND = ASSET_ROOT / "parts" / "00_base_body" / "base_body.blend"
GLOVES_BLEND = PART_DIR / "armored_tactical_gloves.blend"
OUT_DIR = PART_DIR / "previews"


def _hex_to_linear(hex_str: str) -> tuple[float, float, float]:
    h = hex_str.lstrip("#")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals)


def setup_cycles(scene: bpy.types.Scene, res: int = 1024, samples: int = 56) -> None:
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
    scene.view_settings.exposure = 0.15


def setup_studio(scene: bpy.types.Scene, center: Vector, radius: float = 0.18) -> bpy.types.Collection:
    world = bpy.data.worlds.get("FP_GloveWorld") or bpy.data.worlds.new("FP_GloveWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    lp = nt.nodes.new("ShaderNodeLightPath")
    bg_lit = nt.nodes.new("ShaderNodeBackground")
    bg_lit.inputs["Color"].default_value = (*_hex_to_linear("#2C3036"), 1.0)
    bg_lit.inputs["Strength"].default_value = 1.45
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (*_hex_to_linear("#323335"), 1.0)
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

    d = max(0.55, radius * 3.8)
    s_e = (d / 0.72) ** 2
    # Crisp raking 4-light cinema setup tuned for matte-black carbon/leather/rubber separation!
    add_area("_Key", Vector((-d * 0.55, -d * 0.85, d * 0.75)), 24.0 * s_e, (1.0, 0.97, 0.93), d * 0.72)
    add_area("_Fill", Vector((d * 0.70, d * 0.55, d * 0.50)), 14.0 * s_e, (0.86, 0.92, 1.0), d * 0.95)
    add_area("_Rim", Vector((d * 0.35, -d * 0.40, d * 0.95)), 18.0 * s_e, (0.95, 0.98, 1.0), d * 0.55)
    add_area("_Under", Vector((0.0, -d * 0.30, -d * 0.95)), 18.0 * s_e, (0.94, 0.96, 1.0), d * 1.05)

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
        from mathutils import Matrix
        rot = Matrix((right, up, -fwd)).transposed()
        cam.rotation_euler = rot.to_euler()


def compute_objs_bounds(objs: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return mn, mx


def append_collection_or_rig(blend_path: Path, obj_names: list[str] | None = None, col_name: str | None = None) -> list[bpy.types.Object]:
    out = []
    with bpy.data.libraries.load(str(blend_path), link=False) as (df, dt):
        if obj_names is not None:
            dt.objects = [n for n in df.objects if n in obj_names]
        else:
            dt.objects = list(df.objects)
    for o in dt.objects:
        if o is None:
            continue
        if col_name:
            if o.name not in bpy.context.scene.collection.objects:
                bpy.context.scene.collection.objects.link(o)
        else:
            bpy.context.scene.collection.objects.link(o)
        out.append(o)
    return out


def bind_gloves_to_rig(gloves: list[bpy.types.Object], arm: bpy.types.Object) -> None:
    for g in gloves:
        g.parent = arm
        mod = g.modifiers.new("Armature", "ARMATURE")
        mod.object = arm
        mod.use_deform_preserve_volume = True


def create_octahedral_bone_proxies(arm: bpy.types.Object, side: str, rig_col: bpy.types.Collection) -> list[bpy.types.Object]:
    bmat = bpy.data.materials.new(f"_BoneMat_{side}")
    nt = bmat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (1.0, 0.45, 0.06, 1.0)
    emit.inputs["Strength"].default_value = 3.2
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
        r = max(0.0022, min(0.0042, dv.length * 0.095))
        if bone.name == f"mixamorig:{side}ForeArm":
            r = 0.0065
        bpy.ops.mesh.primitive_cone_add(
            vertices=4,
            radius1=r,
            radius2=0.0010,
            depth=dv.length,
            location=(p0 + p1) * 0.5,
        )
        pr = bpy.context.active_object
        pr.name = f"_Bone_{bone.name}"
        pr.rotation_euler = dv.normalized().to_track_quat("Z", "X").to_euler()
        pr.data.materials.append(bmat)
        for c in list(pr.users_collection):
            c.objects.unlink(pr)
        rig_col.objects.link(pr)
        proxies.append(pr)
    return proxies


def render_static_views(res: int, samples: int, only: set[str] | None = None) -> None:
    need_static = only is None or any(k in only for k in ("dorsal_left", "palm_left", "side_cuff_knuckle_closeup", "xray_fingers_left", "xray_fingers_right"))
    if not need_static:
        return
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    setup_cycles(scene, res=res, samples=samples)

    objs = append_collection_or_rig(GLOVES_BLEND)
    gloves_l = [o for o in objs if o.type == "MESH" and o.name.endswith("_L")]
    gloves_r = [o for o in objs if o.type == "MESH" and o.name.endswith("_R")]
    for r in gloves_r:
        r.hide_render = True

    mn, mx = compute_objs_bounds(gloves_l)
    center = (mn + mx) * 0.5
    rig_col = setup_studio(scene, center, radius=0.18)

    cam_d = bpy.data.cameras.new("_Cam")
    cam_d.type = "PERSP"
    cam_d.lens = 55.0
    cam_d.sensor_width = 36.0
    cam_d.clip_start = 0.01
    cam_d.clip_end = 10.0
    cam = bpy.data.objects.new("_Cam", cam_d)
    rig_col.objects.link(cam)
    scene.camera = cam

    # 1. Dorsal Left (+X)
    if only is None or "dorsal_left" in only:
        aim_camera(cam, center + Vector((0.02, -0.04, 0.50)), center, up_hint=Vector((0.0, -1.0, 0.0)))
        scene.render.filepath = str(OUT_DIR / "dorsal_left.png")
        bpy.ops.render.render(write_still=True)

    # 2. Palm Left (+X)
    if only is None or "palm_left" in only:
        aim_camera(cam, center + Vector((0.02, -0.03, -0.50)), center, up_hint=Vector((0.0, 1.0, 0.0)))
        scene.render.filepath = str(OUT_DIR / "palm_left.png")
        bpy.ops.render.render(write_still=True)

    # 3. Side cuff / knuckle / Velcro cinch strap closeup (low oblique profile matching left_profile.jpg!)
    if only is None or "side_cuff_knuckle_closeup" in only:
        tgt_side = center + Vector((-0.035, 0.005, 0.012))
        aim_camera(cam, tgt_side + Vector((-0.24, 0.28, 0.16)), tgt_side, up_hint=Vector((0.0, 0.0, 1.0)))
        scene.render.filepath = str(OUT_DIR / "side_cuff_knuckle_closeup.png")
        bpy.ops.render.render(write_still=True)

    if only is not None and not any(k in only for k in ("xray_fingers_left", "xray_fingers_right")):
        return

    # 4 & 5. X-Ray Octahedral bone views (Left +X & Right -X, 15/15 centered verification!)
    arm_objs = append_collection_or_rig(BASE_BODY_BLEND, obj_names=["JAX_RIG"])
    arm = bpy.data.objects["JAX_RIG"]

    xray_mat = bpy.data.materials.new("_XRayGlove")
    nt = xray_mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.28, 0.72, 1.0, 1.0)
    em.inputs["Strength"].default_value = 0.85
    mix.inputs["Fac"].default_value = 0.22
    nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
    nt.links.new(em.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    xray_mat.cycles.emission_sampling = "NONE"

    for g in gloves_l + gloves_r:
        if g.name in ("Jax_Glove_L", "Jax_Glove_R"):
            g.data.materials.clear()
            g.data.materials.append(xray_mat)
        else:
            g.hide_render = True

    scene.cycles.transparent_max_bounces = 24
    if only is None or "xray_fingers_left" in only:
        bpy.data.objects["Jax_Glove_L"].hide_render = False
        bpy.data.objects["Jax_Glove_R"].hide_render = True
        proxies_l = create_octahedral_bone_proxies(arm, "Left", rig_col)
        gl_mn, gl_mx = compute_objs_bounds([bpy.data.objects["Jax_Glove_L"]])
        gl_c = (gl_mn + gl_mx) * 0.5 + Vector((0.025, -0.008, 0.0))
        aim_camera(cam, gl_c + Vector((0.0, -0.04, 0.44)), gl_c, up_hint=Vector((0.0, -1.0, 0.0)))
        scene.render.filepath = str(OUT_DIR / "xray_fingers_left.png")
        bpy.ops.render.render(write_still=True)
        for pr in proxies_l:
            bpy.data.objects.remove(pr, do_unlink=True)

    if only is None or "xray_fingers_right" in only:
        bpy.data.objects["Jax_Glove_L"].hide_render = True
        bpy.data.objects["Jax_Glove_R"].hide_render = False
        proxies_r = create_octahedral_bone_proxies(arm, "Right", rig_col)
        gr_mn, gr_mx = compute_objs_bounds([bpy.data.objects["Jax_Glove_R"]])
        gr_c = (gr_mn + gr_mx) * 0.5 + Vector((-0.025, -0.008, 0.0))
        aim_camera(cam, gr_c + Vector((0.0, -0.04, 0.44)), gr_c, up_hint=Vector((0.0, -1.0, 0.0)))
        scene.render.filepath = str(OUT_DIR / "xray_fingers_right.png")
        bpy.ops.render.render(write_still=True)
        for pr in proxies_r:
            bpy.data.objects.remove(pr, do_unlink=True)
    del arm_objs


def render_fist_curl_test(res: int, samples: int, only: set[str] | None = None) -> None:
    """Pose Left hand into a realistic clenched combat fist and render close-up deformation check."""
    if only is not None and not any(k in only for k in ("fist_curl_test", "fist_curl_side")):
        return
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    setup_cycles(scene, res=res, samples=samples)

    base_objs = append_collection_or_rig(BASE_BODY_BLEND, obj_names=["JAX_RIG"])
    del base_objs
    arm = bpy.data.objects["JAX_RIG"]
    glove_objs = append_collection_or_rig(GLOVES_BLEND)
    gloves_l = [o for o in glove_objs if o.type == "MESH" and o.name.endswith("_L")]
    gloves_r = [o for o in glove_objs if o.type == "MESH" and o.name.endswith("_R")]
    for r in gloves_r:
        r.hide_render = True
    bind_gloves_to_rig(gloves_l, arm)

    # Exact QA tight combat fist preset (+X curl per Mixamo axes, Thumb -Z Left oppose!)
    arm.pose.bones["mixamorig:LeftHand"].rotation_mode = "XYZ"
    arm.pose.bones["mixamorig:LeftHand"].rotation_euler = Euler((math.radians(8.0), 0.0, math.radians(-5.0)), "XYZ")
    for fn, (c1, c2, c3) in {
        "Index": (82.0, 88.0, 68.0),
        "Middle": (86.0, 92.0, 72.0),
        "Ring": (88.0, 94.0, 74.0),
        "Pinky": (90.0, 96.0, 76.0),
    }.items():
        for seg, deg in ((1, c1), (2, c2), (3, c3)):
            pb = arm.pose.bones[f"mixamorig:LeftHand{fn}{seg}"]
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = Euler((math.radians(deg), 0.0, 0.0), "XYZ")
    # Thumb curl + oppose (-Z Left) wrapping across Index/Middle middle phalanges
    for seg, (rx, ry, rz) in {
        1: (36.0, 0.0, -46.0),
        2: (34.0, 0.0, -14.0),
        3: (42.0, 0.0, 0.0),
    }.items():
        pb = arm.pose.bones[f"mixamorig:LeftHandThumb{seg}"]
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), "XYZ")

    bpy.context.view_layer.update()
    mn, mx = compute_objs_bounds(gloves_l)
    center = (mn + mx) * 0.5
    rig_col = setup_studio(scene, center, radius=0.16)

    cam_d = bpy.data.cameras.new("_Cam")
    cam_d.type = "PERSP"
    cam_d.lens = 55.0
    cam_d.sensor_width = 36.0
    cam_d.clip_start = 0.01
    cam_d.clip_end = 10.0
    cam = bpy.data.objects.new("_Cam", cam_d)
    rig_col.objects.link(cam)
    scene.camera = cam

    # Oblique 3/4 view (matches QA fist_curl_test angle)
    if only is None or "fist_curl_test" in only:
        aim_camera(cam, center + Vector((0.26, -0.32, 0.22)), center + Vector((-0.01, -0.01, 0.005)), up_hint=Vector((0.0, 0.0, 1.0)))
        scene.render.filepath = str(OUT_DIR / "fist_curl_test.png")
        bpy.ops.render.render(write_still=True)

    # Side-on radial Index-MCP knuckle corner closeup view
    if only is None or "fist_curl_side" in only:
        aim_camera(cam, center + Vector((0.04, -0.38, 0.06)), center + Vector((0.02, -0.01, 0.005)), up_hint=Vector((0.0, 0.0, 1.0)))
        scene.render.filepath = str(OUT_DIR / "fist_curl_side.png")
        bpy.ops.render.render(write_still=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--samples", type=int, default=56)
    ap.add_argument("--only", default="", help="Comma-separated view names to render")
    args = ap.parse_args(argv)
    only = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    render_static_views(res=args.res, samples=args.samples, only=only)
    render_fist_curl_test(res=args.res, samples=args.samples, only=only)
    label = f"{len(only)} selected" if only else "7/7"
    print(f"[jax-gloves] Rendered {label} individual {args.res}x{args.res} Cycles CPU previews in {OUT_DIR}")


if __name__ == "__main__":
    main()
