"""Dedicated Cycles CPU preview renderer for 01_head_face_sunglasses (all 8 individual proof angles).

Renders 768px / 40 spp (or --draft 576px / 24 spp), Cycles CPU + OIDN (RGB_ALBEDO_NORMAL) +
AgX - Punchy, max_bounces=8, transparent_max_bounces=16, 85mm telephoto portrait lens:
  - front.png
  - three_quarter.png
  - left.png
  - right.png
  - back.png
  - closeup_face_front.png
  - closeup_face_three_quarter.png
  - closeup_side_shades_fade.png

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/leo_volkov_aaa/parts/01_head_face_sunglasses/render_head_previews.py -- \
      [--draft] [--views front,three_quarter,...] [--hide-shades]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import bpy
from mathutils import Vector

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
BLEND_PATH = PART_DIR / "head_face_sunglasses.blend"
OUT_DIR = PART_DIR / "previews"

sys.path.insert(0, str(ASSET_DIR / "scripts"))
import render_preview  # noqa: E402


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true", help="576px / 24 spp fast iteration")
    ap.add_argument("--samples", type=int, default=None)
    ap.add_argument("--res", type=int, default=None)
    ap.add_argument(
        "--views",
        default="front,three_quarter,left,right,back,closeup_face_front,closeup_face_three_quarter,closeup_side_shades_fade",
    )
    ap.add_argument("--hide-shades", action="store_true", help="Diagnostic toggle to inspect eyes/brows behind lenses")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args(argv)

    default_res, default_spp = (576, 24) if args.draft else (768, 40)
    res = default_res if args.res is None else int(args.res)
    spp = default_spp if args.samples is None else int(args.samples)

    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    scene = bpy.context.scene
    render_preview.setup_cycles_agx(scene, samples=spp, res=res)

    col = bpy.data.collections.get("PART_HEAD_FACE_SUNGLASSES")
    if col is not None:
        col_objs = set(col.all_objects)
        for o in bpy.data.objects:
            if o.type == "MESH":
                o.hide_render = o not in col_objs

    if args.hide_shades:
        for nm in ("Leo_Sunglasses_Frame", "Leo_Sunglasses_Lens_L", "Leo_Sunglasses_Lens_R"):
            so = bpy.data.objects.get(nm)
            if so is not None:
                so.hide_render = True

    head_mid = Vector((0.0, -0.025, 1.668))
    rig_col = render_preview.setup_studio_world_and_lights(scene, head_mid, 0.25)

    # Hide studio floor for bust portrait framing so dark charcoal studio backdrop stays clean
    floor = bpy.data.objects.get("_PreviewFloor")
    if floor is not None:
        floor.hide_render = True

    cam_data = bpy.data.cameras.new("_HeadCam")
    cam_obj = bpy.data.objects.new("_HeadCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_data.type = "PERSP"
    cam_data.lens = 85.0
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.01
    cam_data.clip_end = 50.0

    face_tgt = Vector((0.0, -0.088, 1.694))
    side_shades_tgt = Vector((0.018, -0.048, 1.716))

    view_table = {
        "front": (head_mid + Vector((0.0, -1.16, 0.02)), head_mid, 85.0),
        "three_quarter": (head_mid + Vector((-0.55, -1.02, 0.05)), head_mid, 85.0),
        "left": (head_mid + Vector((1.16, -0.02, 0.02)), head_mid, 85.0),
        "right": (head_mid + Vector((-1.16, -0.02, 0.02)), head_mid, 85.0),
        "back": (head_mid + Vector((0.0, 1.16, 0.04)), head_mid, 85.0),
        "closeup_face_front": (face_tgt + Vector((0.0, -0.60, 0.015)), face_tgt, 85.0),
        "closeup_face_three_quarter": (face_tgt + Vector((-0.27, -0.54, 0.035)), face_tgt, 85.0),
        "closeup_side_shades_fade": (side_shades_tgt + Vector((0.64, -0.14, 0.025)), side_shades_tgt, 85.0),
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    req = [v.strip() for v in args.views.split(",") if v.strip()]
    for name in req:
        if name not in view_table:
            print(f"[render_head_previews] WARN unknown view {name}")
            continue
        pos, tgt, lens = view_table[name]
        cam_data.lens = lens
        cam_obj.location = pos
        cam_obj.rotation_euler = (tgt - pos).normalized().to_track_quat("-Z", "Y").to_euler()
        out_p = out_dir / f"{name}.png"
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        print(f"[render_head_previews] Rendered {out_p} ({res}px/{spp}spp)")


if __name__ == "__main__":
    main()
