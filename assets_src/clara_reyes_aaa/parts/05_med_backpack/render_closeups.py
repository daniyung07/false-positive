"""Render all 8 required studio proof views (plus optional rear_three_quarter) for 05_med_backpack.

Uses the exact studio world, 4-light rig, Cycles CPU + OIDN + AgX - Punchy (max_bounces=8,
transparent_max_bounces=16) from scripts/render_preview.py.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_preview as rp


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", default=str(PART_DIR / "med_backpack.blend"))
    ap.add_argument("--base-body", default=str(ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"))
    ap.add_argument("--out-dir", default=str(PART_DIR / "renders"))
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--views", default=None)
    ap.add_argument("--include-body-in-closeups", action="store_true")
    args = ap.parse_args(argv)
    if args.draft:
        args.res, args.samples = 576, 28
    else:
        args.res, args.samples = 768, 40
    return args


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=args.blend)
    scene = bpy.context.scene
    rp.setup_cycles_agx(scene, samples=args.samples, res=args.res)

    target_col = bpy.data.collections.get("PART_MED_BACKPACK")
    col_objs = list(target_col.all_objects) if target_col else list(bpy.data.objects)
    focus_objs = [o for o in col_objs if o.type == "MESH" and not o.hide_render]
    center, size, radius = rp.compute_bounds(focus_objs)
    rig_col = rp.setup_studio_world_and_lights(scene, center, radius)

    # Append base_body ghost reference for macro alignment views
    bb_objs = []
    bb_path = Path(args.base_body)
    if bb_path.exists():
        bb_objs = rp.append_base_body(bb_path, rig_col)

    cam_data = bpy.data.cameras.new("_BP_Cam")
    cam_obj = bpy.data.objects.new("_BP_Cam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_data.type = "ORTHO"
    cam_data.clip_start = 0.02
    cam_data.clip_end = 100.0

    # Framing center focused cleanly on upper torso + pack
    pack_tgt = Vector((0.0, 0.14, 1.19))
    macro_scale = 0.72  # shows pack + shoulders/hips/arms context cleanly!

    # View table: (cam_dir, target, ortho_scale, show_base_body)
    view_defs = {
        "front": (Vector((0.0, -1.0, 0.0)), Vector((0.0, 0.06, 1.20)), 0.74, True),
        "back": (Vector((0.0, 1.0, 0.0)), Vector((0.0, 0.18, 1.19)), 0.72, True),
        "left": (Vector((1.0, 0.0, 0.0)), Vector((0.0, 0.12, 1.20)), 0.68, True),
        "right": (Vector((-1.0, 0.0, 0.0)), Vector((0.0, 0.12, 1.20)), 0.68, True),
        "three_quarter": (Vector((-0.44, -0.89, 0.08)).normalized(), Vector((0.0, 0.08, 1.20)), 0.76, True),
        "rear_three_quarter": (Vector((0.46, 0.88, 0.12)).normalized(), Vector((0.0, 0.16, 1.19)), 0.68, True),
        "closeup_iv_bag_tubing": (Vector((0.08, 0.99, 0.04)).normalized(), Vector((0.005, 0.270, 1.205)), 0.36, False),
        "closeup_paracord_side_right": (Vector((-0.68, 0.72, 0.04)).normalized(), Vector((-0.095, 0.220, 1.145)), 0.42, False),
        "closeup_canister_side_left": (Vector((0.78, 0.62, 0.06)).normalized(), Vector((0.120, 0.205, 1.175)), 0.38, False),
    }

    selected = (
        [v.strip() for v in args.views.split(",") if v.strip()]
        if args.views
        else list(view_defs.keys())
    )

    for vkey in selected:
        if vkey not in view_defs:
            print(f"[render_closeups] WARN unknown view {vkey}")
            continue
        vdir, vtgt, oscale, show_bb = view_defs[vkey]
        for bbo in bb_objs:
            bbo.hide_render = not (show_bb or args.include_body_in_closeups)
        cam_data.ortho_scale = oscale
        cam_obj.location = vtgt + vdir * 3.2
        cam_obj.rotation_euler = (vtgt - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
        out_p = out_dir / f"{vkey}.png"
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        print(f"[render_closeups] Rendered {out_p} ({args.res}px / {args.samples}spp)")


if __name__ == "__main__":
    main()
