#!/usr/bin/env python3
"""Render standardized studio views + 3 macro detail close-ups for 04_respirator_harness.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/clara_reyes_aaa/parts/04_respirator_harness/render_custom_previews.py -- \
      [--draft | --final] [--views front,three_quarter,left,right,back,closeup_respirator,closeup_shears_vials_right,closeup_radio_badges_left]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import bpy
from mathutils import Vector

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
BLEND_PATH = PART_DIR / "respirator_harness.blend"
BASE_BODY_PATH = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUT_DIR = PART_DIR / "previews"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_preview as rp  # noqa: E402


def render_custom_views(scene: bpy.types.Scene, rig_col: bpy.types.Collection, views: list[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cam_data = bpy.data.cameras.new("_CustomCam")
    cam_data.type = "ORTHO"
    cam_data.clip_start = 0.02
    cam_data.clip_end = 50.0
    cam_obj = bpy.data.objects.new("_CustomCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj

    # Framing table: (direction_from_target, target_xyz, ortho_scale_m)
    torso_center = Vector((0.0, 0.0, 1.19))
    view_table = {
        "front": (Vector((0.0, -1.0, 0.0)), torso_center, 0.72),
        "back": (Vector((0.0, 1.0, 0.0)), torso_center, 0.72),
        "left": (Vector((1.0, 0.0, 0.0)), torso_center, 0.72),    # looking AT Character LEFT (+X)
        "right": (Vector((-1.0, 0.0, 0.0)), torso_center, 0.72),  # looking AT Character RIGHT (-X)
        "three_quarter": (Vector((-0.44, -0.89, 0.08)).normalized(), torso_center, 0.72),
        "closeup_respirator": (Vector((-0.20, -0.96, 0.14)).normalized(), Vector((0.0, -0.095, 1.385)), 0.24),
        "closeup_shears_vials_right": (Vector((-0.52, -0.85, 0.06)).normalized(), Vector((-0.098, -0.105, 1.165)), 0.30),
        "closeup_radio_badges_left": (Vector((0.46, -0.88, 0.08)).normalized(), Vector((0.105, -0.095, 1.225)), 0.34),
    }

    for vname in views:
        key = vname.strip().lower()
        if key not in view_table:
            print(f"[preview] WARN: unknown view {key}")
            continue
        vdir, tgt, scale = view_table[key]
        cam_data.ortho_scale = scale
        cam_obj.location = tgt + vdir * 2.8
        cam_obj.rotation_euler = (tgt - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
        out_path = out_dir / f"{key}.png"
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        print(f"[preview] Rendered {out_path}")


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--draft", action="store_true")
    grp.add_argument("--final", action="store_true")
    ap.add_argument("--res", type=int, default=None)
    ap.add_argument("--samples", type=int, default=None)
    ap.add_argument(
        "--views",
        default="front,three_quarter,left,right,back,closeup_respirator,closeup_shears_vials_right,closeup_radio_badges_left",
    )
    args = ap.parse_args(argv)
    if args.draft:
        res, samples = 576, 28
    else:
        res, samples = 768, 40
    if args.res is not None:
        res = args.res
    if args.samples is not None:
        samples = args.samples

    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    scene = bpy.context.scene
    rp.setup_cycles_agx(scene, samples=samples, res=res)
    # Tighter studio light rig centered around upper torso/chest
    rig_col = rp.setup_studio_world_and_lights(scene, Vector((0.0, 0.0, 1.18)), 0.55)
    if BASE_BODY_PATH.exists():
        rp.append_base_body(BASE_BODY_PATH, rig_col)

    views = [v.strip() for v in args.views.split(",") if v.strip()]
    render_custom_views(scene, rig_col, views, OUT_DIR)


if __name__ == "__main__":
    main()
