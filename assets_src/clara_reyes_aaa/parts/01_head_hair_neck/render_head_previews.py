"""Dedicated Cycles CPU preview renderer for 01_head_hair_neck (all 8 individual proof angles).

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/clara_reyes_aaa/parts/01_head_hair_neck/render_head_previews.py -- \
      [--draft] [--views front,three_quarter,...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
BLEND_PATH = PART_DIR / "head_hair_neck.blend"
META_PATH = PART_DIR / "metadata.json"
OUT_DIR = PART_DIR / "previews"

sys.path.insert(0, str(ASSET_DIR / "scripts"))
import render_preview  # noqa: E402


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true", help="576px / 28 spp fast iteration")
    ap.add_argument(
        "--views",
        default="front,three_quarter,left,right,back,closeup_face_front,closeup_face_three_quarter,closeup_bun_left",
    )
    args = ap.parse_args(argv)

    res, spp = (576, 28) if args.draft else (768, 40)
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    scene = bpy.context.scene
    render_preview.setup_cycles_agx(scene, samples=spp, res=res)

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    lm = meta["landmarks_m"]
    bun_c = Vector(meta["bun_anchor_m"]["center"])
    head_mid = Vector((0.0, 0.015, 1.568))
    rig_col = render_preview.setup_studio_world_and_lights(scene, head_mid, 0.24)

    cam_data = bpy.data.cameras.new("_HeadCam")
    cam_obj = bpy.data.objects.new("_HeadCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_data.type = "PERSP"
    cam_data.lens = 85.0  # crisp portrait telephoto lens — zero wide-angle nose distortion!
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.01
    cam_data.clip_end = 50.0

    face_tgt = Vector((0.0, -0.088, 1.566))
    bun_tgt = Vector((0.0, 0.055, 1.662))

    # (camera_pos, target, lens_mm)
    view_table = {
        "front": (head_mid + Vector((0.0, -1.18, 0.02)), head_mid, 85.0),
        "three_quarter": (head_mid + Vector((-0.56, -1.04, 0.05)), head_mid, 85.0),
        "left": (head_mid + Vector((1.18, 0.0, 0.02)), head_mid, 85.0),
        "right": (head_mid + Vector((-1.18, 0.0, 0.02)), head_mid, 85.0),
        "back": (head_mid + Vector((0.0, 1.18, 0.04)), head_mid, 85.0),
        "closeup_face_front": (face_tgt + Vector((0.0, -0.58, 0.01)), face_tgt, 85.0),
        "closeup_face_three_quarter": (face_tgt + Vector((-0.26, -0.52, 0.03)), face_tgt, 85.0),
        "closeup_bun_left": (bun_tgt + Vector((0.68, 0.24, 0.06)), bun_tgt, 85.0),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    req = [v.strip() for v in args.views.split(",") if v.strip()]
    for name in req:
        if name not in view_table:
            print(f"[render_head_previews] WARN unknown view {name}")
            continue
        pos, tgt, lens = view_table[name]
        cam_data.lens = lens
        cam_obj.location = pos
        cam_obj.rotation_euler = (tgt - pos).normalized().to_track_quat("-Z", "Y").to_euler()
        out_p = OUT_DIR / f"{name}.png"
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        print(f"[render_head_previews] Rendered {out_p} ({res}px/{spp}spp)")


if __name__ == "__main__":
    main()
