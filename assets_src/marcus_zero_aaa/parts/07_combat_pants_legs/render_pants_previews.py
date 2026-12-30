"""Render standardized Cycles CPU + OIDN + AgX - Punchy previews for 07_combat_pants_legs.

Renders all 8 requested individual proof PNGs with base_body.blend clay context:
  - front.png, three_quarter.png, left.png, right.png, back.png
  - closeup_rear_saddle.png, closeup_left_cargo.png, closeup_lower_legs_blouse.png

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python render_pants_previews.py -- [--views all|list] [--samples 40]
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

PART_DIR = Path(__file__).resolve().parent
BLEND_PATH = PART_DIR / "combat_pants_legs.blend"
BASE_BODY_PATH = PART_DIR.parent / "00_base_body" / "base_body.blend"
OUT_DIR = PART_DIR / "previews"


def _hex_to_linear(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals)


def _setup_cycles(scene: bpy.types.Scene, samples: int, res: int) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 8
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


def _setup_studio(scene: bpy.types.Scene, target: Vector) -> bpy.types.Collection:
    world = bpy.data.worlds.get("FP_StudioWorld") or bpy.data.worlds.new("FP_StudioWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (*_hex_to_linear("#1A1B1E"), 1.0)
    bg.inputs["Strength"].default_value = 1.15
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    rig = bpy.data.collections.new("_PreviewRig")
    scene.collection.children.link(rig)

    bpy.ops.mesh.primitive_circle_add(vertices=48, radius=6.0, fill_type="NGON", location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "_PreviewFloor"
    for c in list(floor.users_collection):
        c.objects.unlink(floor)
    rig.objects.link(floor)
    fmat = bpy.data.materials.new("_PreviewFloorMat")
    fbsdf = fmat.node_tree.nodes.get("Principled BSDF")
    if fbsdf:
        fbsdf.inputs["Base Color"].default_value = (*_hex_to_linear("#26272A"), 1.0)
        fbsdf.inputs["Roughness"].default_value = 0.86
    floor.data.materials.append(fmat)

    def add_area(name: str, loc: Vector, energy: float, color: tuple[float, float, float], size_x: float, size_y: float):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.color = color
        ld.shape = "RECTANGLE"
        ld.size = size_x
        ld.size_y = size_y
        lo = bpy.data.objects.new(name=name, object_data=ld)
        lo.location = loc
        lo.rotation_euler = (target - loc).normalized().to_track_quat("-Z", "Y").to_euler()
        rig.objects.link(lo)

    # Studio 4-point raking light so cloth folds, double stitches, and 3.75mm ripstop pop crisply
    add_area("_Key", target + Vector((-1.95, -2.35, 1.35)), 310.0, (1.0, 0.97, 0.93), 1.45, 2.2)
    add_area("_Fill", target + Vector((2.25, -1.80, 0.65)), 165.0, (0.86, 0.92, 1.0), 1.8, 2.2)
    add_area("_RimL", target + Vector((1.55, 2.20, 1.30)), 230.0, (0.93, 0.97, 1.0), 1.2, 2.0)
    add_area("_RimR", target + Vector((-1.60, 2.15, 0.85)), 175.0, (0.96, 0.97, 1.0), 1.5, 2.0)
    add_area("_SideRake", target + Vector((2.10, 0.35, 0.45)), 85.0, (0.98, 0.95, 0.90), 0.9, 1.8)
    return rig


def _append_base_body(rig: bpy.types.Collection) -> None:
    if not BASE_BODY_PATH.exists():
        return
    with bpy.data.libraries.load(str(BASE_BODY_PATH), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if n == "Marcus_BaseBody"]
    gmat = bpy.data.materials.new("_GhostBaseBodyMat")
    bsdf = gmat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.16, 0.145, 0.135, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.72
    for o in dt.objects:
        if o is not None and o.type == "MESH":
            rig.objects.link(o)
            o.data.materials.clear()
            o.data.materials.append(gmat)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", default="all")
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--closeup-samples", type=int, default=56)
    ap.add_argument("--no-base-body", action="store_true")
    args = ap.parse_args(argv)

    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    scene = bpy.context.scene
    col = bpy.data.collections.get("PART_COMBAT_PANTS_LEGS")
    if col is None:
        raise ValueError("Collection PART_COMBAT_PANTS_LEGS not found")
    col_objs = set(col.all_objects)
    for o in bpy.data.objects:
        if o.type == "MESH":
            o.hide_render = o not in col_objs

    center = Vector((0.0, 0.02, 0.625))
    rig = _setup_studio(scene, center)
    if not args.no_base_body:
        _append_base_body(rig)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cam_d = bpy.data.cameras.new("_PreviewCam")
    cam_o = bpy.data.objects.new("_PreviewCam", cam_d)
    rig.objects.link(cam_o)
    scene.camera = cam_o
    cam_d.clip_start = 0.02
    cam_d.clip_end = 50.0

    # (direction from target, target xyz, ortho_scale, res, is_closeup)
    views = {
        "front": (Vector((0.0, -1.0, 0.0)), Vector((0.0, 0.02, 0.615)), 1.08, 768, False),
        "three_quarter": (Vector((0.48, -0.87, 0.07)).normalized(), Vector((0.0, 0.02, 0.615)), 1.08, 768, False),
        "left": (Vector((1.0, 0.0, 0.0)), Vector((0.0, 0.02, 0.615)), 1.08, 768, False),
        "right": (Vector((-1.0, 0.0, 0.0)), Vector((0.0, 0.02, 0.615)), 1.08, 768, False),
        "back": (Vector((0.0, 1.0, 0.0)), Vector((0.0, 0.02, 0.615)), 1.08, 768, False),
        "closeup_rear_saddle": (Vector((-0.14, 0.985, -0.06)).normalized(), Vector((0.0, 0.08, 0.875)), 0.50, 768, True),
        "closeup_left_cargo": (Vector((0.83, -0.55, 0.06)).normalized(), Vector((0.175, 0.00, 0.745)), 0.42, 768, True),
        "closeup_lower_legs_blouse": (Vector((0.46, -0.88, 0.08)).normalized(), Vector((0.02, 0.02, 0.345)), 0.56, 768, True),
    }

    want = list(views.keys()) if args.views == "all" else [v.strip() for v in args.views.split(",") if v.strip()]
    for vname in want:
        vdir, vtgt, oscale, res, is_cu = views[vname]
        _setup_cycles(scene, args.closeup_samples if is_cu else args.samples, res)
        cam_d.type = "ORTHO"
        cam_d.ortho_scale = oscale
        cam_o.location = vtgt + vdir * 3.0
        cam_o.rotation_euler = (vtgt - cam_o.location).normalized().to_track_quat("-Z", "Y").to_euler()
        out_p = OUT_DIR / f"{vname}.png"
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        print(f"[render] saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
