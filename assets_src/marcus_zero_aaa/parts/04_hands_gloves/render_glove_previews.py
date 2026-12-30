"""Render all 8 required full-resolution studio & X-ray preview PNGs for 04_hands_gloves.

Renders inside Cycles CPU + OIDN + AgX - Punchy (dark charcoal #1A1B1E studio matching refs):
  - previews/front.png                  (both gloves, front -Y)
  - previews/back.png                   (both gloves, back +Y)
  - previews/closeup_glove_left_top.png
  - previews/closeup_glove_left_palm.png
  - previews/closeup_glove_right_top.png
  - previews/closeup_glove_right_side.png
  - previews/xray_glove_bones_left.png  (MARCUS_RIG bones inside translucent Left glove)
  - previews/xray_glove_bones_right.png (MARCUS_RIG bones inside translucent Right glove)

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --factory-startup --python render_glove_previews.py
"""

from __future__ import annotations

import math
from pathlib import Path

import bpy
from mathutils import Vector

PART_DIR = Path(__file__).resolve().parent
ASSET_ROOT = PART_DIR.parent.parent
BLEND_FILE = PART_DIR / "hands_gloves.blend"
BASE_BODY_BLEND = ASSET_ROOT / "parts" / "00_base_body" / "base_body.blend"
OUT_DIR = PART_DIR / "previews"


def _hex_lin(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals)


def setup_scene(scene: bpy.types.Scene, res: int = 896, samples: int = 40) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transparent_max_bounces = 8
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

    # Studio backdrop matching refs (#1A1B1E)
    world = bpy.data.worlds.new("GloveStudioWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (*_hex_lin("#181A1D"), 1.0)
    bg.inputs["Strength"].default_value = 0.95
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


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


def setup_lights_for_target(col: bpy.types.Collection, target: Vector, dist: float, energy_scale: float = 1.0) -> list[bpy.types.Object]:
    for o in list(col.objects):
        if o.type == "LIGHT":
            bpy.data.objects.remove(o, do_unlink=True)
    e = ((dist / 0.55) ** 2) * energy_scale
    return [
        add_area(col, "_Key", target + Vector((-dist * 0.55, -dist * 0.65, dist * 0.85)), target, 10.5 * e, (1.0, 0.97, 0.93), dist * 0.7),
        add_area(col, "_Fill", target + Vector((dist * 0.85, -dist * 0.45, dist * 0.40)), target, 6.2 * e, (0.88, 0.93, 1.0), dist * 0.95),
        add_area(col, "_Rim", target + Vector((dist * 0.30, dist * 0.85, dist * 0.70)), target, 12.0 * e, (0.95, 0.98, 1.0), dist * 0.65),
        add_area(col, "_UnderFill", target + Vector((0.0, -dist * 0.30, -dist * 0.92)), target, 8.0 * e, (0.92, 0.94, 0.98), dist * 1.1),
    ]


def render_shot(
    scene: bpy.types.Scene,
    cam: bpy.types.Object,
    lights_col: bpy.types.Collection,
    pos: Vector,
    tgt: Vector,
    out_path: Path,
    ortho_scale: float | None = None,
    lens: float = 60.0,
    light_dist: float = 0.55,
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
    # Track -Z to target, +Y up (avoid gimbal lock for straight top/bottom shots)
    direction = (tgt - pos).normalized()
    if abs(direction.z) > 0.98:
        # Use +Y (or -Y) as camera up so fingers point cleanly horizontally
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        # Better: align fingers left-to-right cleanly!
        up_hint = Vector((0.0, 1.0, 0.0)) if direction.z < 0 else Vector((0.0, 1.0, 0.0))
        cam_z = -direction
        cam_x = up_hint.cross(cam_z).normalized()
        cam_y = cam_z.cross(cam_x).normalized()
        from mathutils import Matrix
        rot = Matrix((cam_x, cam_y, cam_z)).transposed()
        cam.rotation_euler = rot.to_euler()
    else:
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    print(f"[preview] Rendered {out_path.name}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_FILE))
    scene = bpy.context.scene
    setup_scene(scene, res=896, samples=40)

    rig_col = bpy.data.collections.new("_PreviewRig")
    scene.collection.children.link(rig_col)
    cd = bpy.data.cameras.new("_Cam")
    cam = bpy.data.objects.new("_Cam", cd)
    rig_col.objects.link(cam)
    scene.camera = cam

    l_center = Vector((0.838, -0.008, 1.508))
    r_center = Vector((-0.838, -0.008, 1.508))
    mid_center = Vector((0.0, -0.008, 1.508))

    import sys
    closeups_only = "--closeups-only" in sys.argv
    right_side_only = "--right-side-only" in sys.argv

    if not closeups_only and not right_side_only:
        # 1. Pair Front & Back (framed tight enough so both gloves & knuckle guards read clearly)
        scene.render.resolution_x = 1280
        scene.render.resolution_y = 640
        scene.cycles.samples = 20
        scene.cycles.adaptive_threshold = 0.028
        render_shot(
            scene, cam, rig_col,
            mid_center + Vector((0.0, -1.65, 0.08)), mid_center,
            OUT_DIR / "front.png", ortho_scale=2.05, light_dist=1.45, energy_scale=1.1,
        )
        render_shot(
            scene, cam, rig_col,
            mid_center + Vector((0.0, 1.65, 0.08)), mid_center,
            OUT_DIR / "back.png", ortho_scale=2.05, light_dist=1.45, energy_scale=1.1,
        )

    # 2. Hero close-ups (768x768, crisp OIDN)
    scene.render.resolution_x = 768
    scene.render.resolution_y = 768
    scene.cycles.samples = 28
    scene.cycles.adaptive_threshold = 0.025

    if not right_side_only:
        # Left Top (dorsal 3/4 slightly angled overhead showing knuckle domes, finger ribs, wrist tab)
        render_shot(
            scene, cam, rig_col,
            l_center + Vector((-0.08, -0.14, 0.42)), l_center + Vector((0.0, -0.005, 0.006)),
            OUT_DIR / "closeup_glove_left_top.png", ortho_scale=None, lens=55.0, light_dist=0.52, energy_scale=1.25,
        )
        # Left Palm (clean underside view showing diamond grip palm, thenar/hypothenar pads, thumb crotch, pull loop)
        render_shot(
            scene, cam, rig_col,
            l_center + Vector((-0.05, -0.10, -0.44)), l_center + Vector((-0.002, -0.010, -0.004)),
            OUT_DIR / "closeup_glove_left_palm.png", ortho_scale=None, lens=55.0, light_dist=0.52, energy_scale=1.35,
        )
        # Right Top (mirrored dorsal 3/4 proving crisp symmetry!)
        render_shot(
            scene, cam, rig_col,
            r_center + Vector((0.08, -0.14, 0.42)), r_center + Vector((0.0, -0.005, 0.006)),
            OUT_DIR / "closeup_glove_right_top.png", ortho_scale=None, lens=55.0, light_dist=0.52, energy_scale=1.25,
        )
    # Right Side / Profile (outer index-thumb side matching left_profile.jpg silhouette + wrist tab!)
    render_shot(
        scene, cam, rig_col,
        r_center + Vector((0.06, -0.40, 0.14)), r_center + Vector((0.005, -0.004, 0.006)),
        OUT_DIR / "closeup_glove_right_side.png", ortho_scale=None, lens=58.0, light_dist=0.52, energy_scale=1.25,
    )

    if closeups_only or right_side_only:
        print("[preview] Selected closeup render(s) complete!")
        return

    # 3. X-Ray Bone Centering Proofs (append MARCUS_RIG temporarily, zero mutation to saved .blend!)
    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (df, dt):
        dt.objects = ["MARCUS_RIG"]
    arm = dt.objects[0]
    rig_col.objects.link(arm)

    xray_mat = bpy.data.materials.new("_XRayGlove")
    nt = xray_mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.30, 0.72, 1.0, 1.0)
    em.inputs["Strength"].default_value = 1.15
    mix.inputs["Fac"].default_value = 0.28
    nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
    nt.links.new(em.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out_n.inputs["Surface"])

    # Only keep main glove shells + translucent knuckle/pads for ultra-clear bone visibility
    part_col = bpy.data.collections["PART_HANDS_GLOVES"]
    for o in part_col.objects:
        if o.type == "MESH":
            if "Stitches" in o.name:
                o.hide_render = True
                continue
            o.data.materials.clear()
            o.data.materials.append(xray_mat)

    bone_mat = bpy.data.materials.new("_XRayBone")
    bnt = bone_mat.node_tree
    bnt.nodes.clear()
    bout = bnt.nodes.new("ShaderNodeOutputMaterial")
    bem = bnt.nodes.new("ShaderNodeEmission")
    bem.inputs["Color"].default_value = (1.0, 0.45, 0.08, 1.0)
    bem.inputs["Strength"].default_value = 4.0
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
                radius1=max(0.0022, dv.length * 0.085),
                radius2=0.0010,
                depth=dv.length,
                location=(p0 + p1) * 0.5,
            )
            pr = bpy.context.active_object
            pr.rotation_euler = dv.normalized().to_track_quat("Z", "X").to_euler()
            pr.data.materials.append(bone_mat)
            for c in list(pr.users_collection):
                c.objects.unlink(pr)
            rig_col.objects.link(pr)

    # Pure dark background for sharp X-ray contrast
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.005, 0.006, 0.008, 1.0)
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.2
    scene.cycles.samples = 20

    render_shot(
        scene, cam, rig_col,
        l_center + Vector((0.0, 0.0, 0.55)), l_center + Vector((0.0, -0.010, 0.0)),
        OUT_DIR / "xray_glove_bones_left.png", ortho_scale=0.28, light_dist=0.55,
    )
    render_shot(
        scene, cam, rig_col,
        r_center + Vector((0.0, 0.0, 0.55)), r_center + Vector((0.0, -0.010, 0.0)),
        OUT_DIR / "xray_glove_bones_right.png", ortho_scale=0.28, light_dist=0.55,
    )
    print("[preview] All 8 preview renders complete!")


if __name__ == "__main__":
    main()
