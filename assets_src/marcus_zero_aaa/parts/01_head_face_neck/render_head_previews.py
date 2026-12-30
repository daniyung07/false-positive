"""Cycles CPU portrait & turnaround preview renderer for 01_head_face_neck.

Renders all 8 individual full-resolution PNGs matching refs/ dark charcoal studio (#121315),
85mm telephoto portrait framing (zero wide-angle nose distortion), OIDN, and AgX - Punchy.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/marcus_zero_aaa/parts/01_head_face_neck/render_head_previews.py -- \
      --blend .../head_face_neck.blend --out-dir .../previews --samples 48
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def _hex_to_linear(hex_str: str) -> tuple[float, float, float]:
    h = hex_str.lstrip("#")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals)


def setup_cycles(scene: bpy.types.Scene, samples: int, res: int) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.018
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 16
    scene.cycles.sample_clamp_indirect = 8.0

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
    scene.view_settings.exposure = -0.25


def setup_portrait_studio(scene: bpy.types.Scene, target: Vector) -> bpy.types.Collection:
    world = bpy.data.worlds.get("FP_HeadStudioWorld") or bpy.data.worlds.new("FP_HeadStudioWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (*_hex_to_linear("#16171A"), 1.0)
    bg.inputs["Strength"].default_value = 0.28
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    old = bpy.data.collections.get("_PreviewRig")
    if old:
        for o in list(old.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.collections.remove(old)
    rig = bpy.data.collections.new("_PreviewRig")
    scene.collection.children.link(rig)

    def add_area(name: str, loc: Vector, aim: Vector, energy: float, color: tuple[float, float, float], sx: float, sy: float, spread_deg: float = 75.0):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.color = color
        ld.shape = "DISK"
        ld.size = sx
        if hasattr(ld, "spread"):
            ld.spread = math.radians(spread_deg)
        lo = bpy.data.objects.new(name=name, object_data=ld)
        lo.location = loc
        lo.rotation_euler = (aim - loc).normalized().to_track_quat("-Z", "Y").to_euler()
        rig.objects.link(lo)
        return lo

    # Moody grounded studio lighting matching refs/front.jpg (dramatic key-to-fill, natural dark charcoal skin/hair depth)
    add_area("_KeyLight", target + Vector((-0.88, -0.96, 0.56)), target, 20.0, (1.0, 0.95, 0.90), 0.68, 0.68, 70.0)
    add_area("_FillLight", target + Vector((0.98, -0.82, 0.20)), target, 5.2, (0.84, 0.91, 1.0), 0.95, 0.95, 90.0)
    add_area("_RimLight_L", target + Vector((0.55, 0.88, 0.52)), target, 12.5, (0.94, 0.97, 1.0), 0.52, 0.52, 65.0)
    add_area("_RimLight_R", target + Vector((-0.62, 0.84, 0.36)), target, 7.5, (0.96, 0.96, 1.0), 0.60, 0.60, 75.0)
    add_area("_BounceFill", target + Vector((0.0, -0.95, -0.35)), target + Vector((0.0, 0.0, 0.02)), 2.2, (1.0, 0.93, 0.86), 0.80, 0.50, 105.0)
    return rig


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--samples", type=int, default=44)
    ap.add_argument("--res", type=int, default=896)
    ap.add_argument("--closeup-res", type=int, default=1024)
    ap.add_argument("--views", default="all")
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=str(Path(args.blend)))
    scene = bpy.context.scene
    setup_cycles(scene, args.samples, args.res)

    col = bpy.data.collections.get("PART_HEAD_FACE_NECK")
    if col is not None:
        col_objs = set(col.all_objects)
        for o in bpy.data.objects:
            if o.type == "MESH":
                o.hide_render = o not in col_objs

    # Compute head center from Marcus_HeadFaceNeck
    head_obj = bpy.data.objects.get("Marcus_HeadFaceNeck")
    if head_obj:
        pts = [head_obj.matrix_world @ v.co for v in head_obj.data.vertices]
        z_min = min(p.z for p in pts)
        z_max = max(p.z for p in pts)
    else:
        z_min, z_max = 1.50, 1.852

    full_target = Vector((0.0, -0.028, (z_min + z_max) * 0.5))
    face_target = Vector((0.0, -0.072, 1.716))

    rig = setup_portrait_studio(scene, face_target)

    cam_data = bpy.data.cameras.new("_HeadPreviewCam")
    cam_data.type = "PERSP"
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.02
    cam_data.clip_end = 50.0
    cam_obj = bpy.data.objects.new("_HeadPreviewCam", cam_data)
    rig.objects.link(cam_obj)
    scene.camera = cam_obj

    # View table: (dir_from_target, target, lens_mm, dist_m, res)
    # 85mm telephoto gives faithful portrait proportions matching refs/
    views_spec = {
        "front": (Vector((0.0, -1.0, 0.02)).normalized(), full_target, 70.0, 0.96, args.res),
        "three_quarter": (Vector((-0.44, -0.895, 0.06)).normalized(), full_target, 70.0, 0.96, args.res),
        "left": (Vector((1.0, -0.02, 0.01)).normalized(), full_target, 70.0, 0.96, args.res),
        "right": (Vector((-1.0, -0.02, 0.01)).normalized(), full_target, 70.0, 0.96, args.res),
        "back": (Vector((0.0, 1.0, 0.04)).normalized(), full_target, 70.0, 0.96, args.res),
        "closeup_face_front": (Vector((0.0, -1.0, 0.02)).normalized(), face_target, 85.0, 0.72, args.closeup_res),
        "closeup_face_three_quarter": (Vector((-0.42, -0.905, 0.07)).normalized(), face_target, 85.0, 0.72, args.closeup_res),
        "closeup_face_left": (Vector((0.995, -0.08, 0.02)).normalized(), Vector((0.0, -0.045, 1.714)), 85.0, 0.76, args.closeup_res),
    }

    if args.views.strip().lower() == "all":
        selected = list(views_spec.keys())
    else:
        selected = [v.strip() for v in args.views.split(",") if v.strip()]

    for vname in selected:
        if vname not in views_spec:
            print(f"[render_head_previews] WARN: unknown view '{vname}'")
            continue
        vdir, vtgt, lens_mm, dist_m, res = views_spec[vname]
        scene.render.resolution_x = int(res)
        scene.render.resolution_y = int(res)
        cam_data.lens = float(lens_mm)
        cam_obj.location = vtgt + vdir * dist_m
        cam_obj.rotation_euler = (vtgt - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
        out_path = out_dir / f"{vname}.png"
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        print(f"[render_head_previews] Rendered {out_path}")


if __name__ == "__main__":
    main()
