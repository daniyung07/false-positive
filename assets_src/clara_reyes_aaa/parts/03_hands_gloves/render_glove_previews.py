"""Render all 7 required full-resolution studio & X-ray preview PNGs for Clara 03_hands_gloves.

Renders inside Cycles CPU + OIDN (RGB_ALBEDO_NORMAL) + AgX - Punchy (max_bounces=8, transparent_max_bounces=16):
  - previews/front.png                  (both gloves + bare fingertips, front -Y)
  - previews/back.png                   (both gloves + bare fingertips, back +Y)
  - previews/closeup_glove_left_top.png
  - previews/closeup_glove_left_palm.png
  - previews/closeup_glove_right_top.png
  - previews/xray_glove_bones_left.png  (CLARA_RIG bones inside translucent Left hand+glove)
  - previews/xray_glove_bones_right.png (CLARA_RIG bones inside translucent Right hand+glove)

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --factory-startup --python render_glove_previews.py -- [--draft | --final]
"""

from __future__ import annotations

import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

PART_DIR = Path(__file__).resolve().parent
ASSET_ROOT = PART_DIR.parent.parent
BLEND_FILE = PART_DIR / "hands_gloves.blend"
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
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except TypeError:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    world = bpy.data.worlds.new("ClaraGloveStudioWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    lp = nt.nodes.new("ShaderNodeLightPath")
    bg_lit = nt.nodes.new("ShaderNodeBackground")
    bg_lit.inputs["Color"].default_value = (*_hex_lin("#1A1B1E"), 1.0)
    bg_lit.inputs["Strength"].default_value = 1.05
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
    ld.size_y = size * 1.25
    lo = bpy.data.objects.new(name, ld)
    lo.location = loc
    lo.rotation_euler = (target - loc).normalized().to_track_quat("-Z", "Y").to_euler()
    col.objects.link(lo)
    return lo


def setup_lights_for_target(col: bpy.types.Collection, target: Vector, dist: float, energy_scale: float = 1.0) -> None:
    for o in list(col.objects):
        if o.type == "LIGHT":
            bpy.data.objects.remove(o, do_unlink=True)
    e = ((dist / 0.50) ** 2) * energy_scale
    add_area(col, "_Key", target + Vector((-dist * 0.52, -dist * 0.65, dist * 0.85)), target, 10.5 * e, (1.0, 0.97, 0.93), dist * 0.72)
    add_area(col, "_Fill", target + Vector((dist * 0.85, -dist * 0.45, dist * 0.40)), target, 6.2 * e, (0.88, 0.93, 1.0), dist * 0.95)
    add_area(col, "_Rim", target + Vector((dist * 0.30, dist * 0.88, dist * 0.72)), target, 11.5 * e, (0.95, 0.98, 1.0), dist * 0.65)
    add_area(col, "_UnderFill", target + Vector((0.0, -dist * 0.30, -dist * 0.92)), target, 7.6 * e, (0.94, 0.95, 0.98), dist * 1.05)


def render_shot(
    scene: bpy.types.Scene,
    cam: bpy.types.Object,
    lights_col: bpy.types.Collection,
    pos: Vector,
    tgt: Vector,
    out_path: Path,
    ortho_scale: float | None = None,
    lens: float = 58.0,
    light_dist: float = 0.50,
    energy_scale: float = 1.0,
) -> None:
    setup_lights_for_target(lights_col, tgt, light_dist, energy_scale=energy_scale)
    if ortho_scale is not None:
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = ortho_scale
    else:
        cam.data.type = "PERSP"
        cam.data.lens = lens
        cam.data.sensor_width = 36.0
    cam.data.clip_start = 0.01
    cam.data.clip_end = 50.0
    cam.location = pos
    direction = (tgt - pos).normalized()
    if abs(direction.z) > 0.97:
        up_hint = Vector((0.0, 1.0, 0.0))
        cam_z = -direction
        cam_x = up_hint.cross(cam_z).normalized()
        cam_y = cam_z.cross(cam_x).normalized()
        rot = Matrix((cam_x, cam_y, cam_z)).transposed()
        cam.rotation_euler = rot.to_euler()
    else:
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    print(f"[preview] Rendered {out_path.name}")


def main() -> None:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    draft = "--draft" in argv
    res = 576 if draft else 768
    samples = 28 if draft else 40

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

    # Compute exact centers from saved glove/hand objects
    part_col = bpy.data.collections["PART_HANDS_GLOVES"]
    l_pts = [o.matrix_world @ Vector(c) for o in part_col.objects if o.type == "MESH" and o.name.endswith("_L") for c in o.bound_box]
    l_min = Vector((min(p.x for p in l_pts), min(p.y for p in l_pts), min(p.z for p in l_pts)))
    l_max = Vector((max(p.x for p in l_pts), max(p.y for p in l_pts), max(p.z for p in l_pts)))
    l_center = (l_min + l_max) * 0.5
    r_center = Vector((-l_center.x, l_center.y, l_center.z))
    mid_center = Vector((0.0, l_center.y, l_center.z))

    # 1. Pair Front & Back (tight 3:1 studio frame showing full mirrored span cleanly)
    scene.render.resolution_x = 1536 if not draft else 1152
    scene.render.resolution_y = 512 if not draft else 384
    scene.cycles.samples = samples
    render_shot(
        scene, cam, rig_col,
        mid_center + Vector((0.0, -1.55, 0.08)), mid_center,
        OUT_DIR / "front.png", ortho_scale=1.84, light_dist=1.40, energy_scale=1.08,
    )
    render_shot(
        scene, cam, rig_col,
        mid_center + Vector((0.0, 1.55, 0.08)), mid_center,
        OUT_DIR / "back.png", ortho_scale=1.84, light_dist=1.40, energy_scale=1.08,
    )

    # 2. Hero closeups (square full-res!)
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.cycles.samples = samples

    render_shot(
        scene, cam, rig_col,
        l_center + Vector((-0.04, -0.10, 0.36)), l_center + Vector((0.0, -0.004, 0.004)),
        OUT_DIR / "closeup_glove_left_top.png", ortho_scale=None, lens=55.0, light_dist=0.45, energy_scale=1.10,
    )
    render_shot(
        scene, cam, rig_col,
        l_center + Vector((-0.04, -0.08, -0.38)), l_center + Vector((-0.002, -0.006, -0.004)),
        OUT_DIR / "closeup_glove_left_palm.png", ortho_scale=None, lens=55.0, light_dist=0.45, energy_scale=1.25,
    )
    render_shot(
        scene, cam, rig_col,
        r_center + Vector((0.04, -0.10, 0.36)), r_center + Vector((0.0, -0.004, 0.004)),
        OUT_DIR / "closeup_glove_right_top.png", ortho_scale=None, lens=55.0, light_dist=0.45, energy_scale=1.10,
    )

    # 3. X-Ray Bone Centering Proofs (append CLARA_RIG temporarily — zero mutation to saved .blend!)
    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (_df, dt):
        dt.objects = ["CLARA_RIG"]
    arm = dt.objects[0]
    rig_col.objects.link(arm)

    xray_skin_mat = bpy.data.materials.new("_XRaySkin")
    nt = xray_skin_mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.35, 0.85, 0.95, 1.0)
    em.inputs["Strength"].default_value = 0.95
    mix.inputs["Fac"].default_value = 0.24
    nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
    nt.links.new(em.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out_n.inputs["Surface"])

    xray_glove_mat = bpy.data.materials.new("_XRayGlove")
    gnt = xray_glove_mat.node_tree
    gnt.nodes.clear()
    gout = gnt.nodes.new("ShaderNodeOutputMaterial")
    gmix = gnt.nodes.new("ShaderNodeMixShader")
    gtr = gnt.nodes.new("ShaderNodeBsdfTransparent")
    gem = gnt.nodes.new("ShaderNodeEmission")
    gem.inputs["Color"].default_value = (0.62, 0.82, 0.42, 1.0)
    gem.inputs["Strength"].default_value = 0.85
    gmix.inputs["Fac"].default_value = 0.16
    gnt.links.new(gtr.outputs["BSDF"], gmix.inputs[1])
    gnt.links.new(gem.outputs["Emission"], gmix.inputs[2])
    gnt.links.new(gmix.outputs["Shader"], gout.inputs["Surface"])

    for o in part_col.objects:
        if o.type != "MESH":
            continue
        if "Stitches" in o.name or "Nails" in o.name or "Knuckle" in o.name or "Palm" in o.name or "FingerTrim" in o.name or "WristStrap" in o.name or "ThumbCrotch" in o.name:
            o.hide_render = True
            continue
        o.data.materials.clear()
        if "Hand_Skin" in o.name:
            o.data.materials.append(xray_skin_mat)
        else:
            o.data.materials.append(xray_glove_mat)

    bone_mat = bpy.data.materials.new("_XRayBone")
    bnt = bone_mat.node_tree
    bnt.nodes.clear()
    bout = bnt.nodes.new("ShaderNodeOutputMaterial")
    bem = bnt.nodes.new("ShaderNodeEmission")
    bem.inputs["Color"].default_value = (1.0, 0.45, 0.08, 1.0)
    bem.inputs["Strength"].default_value = 4.2
    bnt.links.new(bem.outputs["Emission"], bout.inputs["Surface"])

    for bone in arm.data.bones:
        if "Hand" in bone.name or "ForeArm" in bone.name:
            p0 = arm.matrix_world @ bone.head_local
            p1 = arm.matrix_world @ bone.tail_local
            dv = p1 - p0
            if dv.length < 1e-4:
                continue
            bpy.ops.mesh.primitive_cone_add(
                vertices=4,
                radius1=max(0.0020, dv.length * 0.085),
                radius2=0.0009,
                depth=dv.length,
                location=(p0 + p1) * 0.5,
            )
            pr = bpy.context.active_object
            pr.rotation_euler = dv.normalized().to_track_quat("Z", "X").to_euler()
            pr.data.materials.append(bone_mat)
            for c in list(pr.users_collection):
                c.objects.unlink(pr)
            rig_col.objects.link(pr)

    for wn in scene.world.node_tree.nodes:
        if wn.type == "BACKGROUND":
            wn.inputs["Color"].default_value = (0.005, 0.006, 0.008, 1.0)
            wn.inputs["Strength"].default_value = 0.2
    scene.cycles.samples = 24 if draft else 32

    render_shot(
        scene, cam, rig_col,
        l_center + Vector((0.0, 0.0, 0.50)), l_center + Vector((0.0, -0.006, 0.0)),
        OUT_DIR / "xray_glove_bones_left.png", ortho_scale=0.25, light_dist=0.50,
    )
    render_shot(
        scene, cam, rig_col,
        r_center + Vector((0.0, 0.0, 0.50)), r_center + Vector((0.0, -0.006, 0.0)),
        OUT_DIR / "xray_glove_bones_right.png", ortho_scale=0.25, light_dist=0.50,
    )
    print(f"[preview] All 7 preview renders complete (draft={draft}, res={res}, samples={samples})!")


if __name__ == "__main__":
    main()
