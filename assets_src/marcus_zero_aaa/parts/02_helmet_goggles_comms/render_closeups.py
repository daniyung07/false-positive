"""Render dedicated tight close-up proofs (`closeup_goggles_front.png`, `closeup_comms_left.png`)
plus optional `closeup_nape_back.png` for 02_helmet_goggles_comms using shared render_preview.py rig."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
BLEND_PATH = PART_DIR / "helmet_goggles_comms.blend"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUT_DIR = PART_DIR / "previews"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_preview as rp  # noqa: E402


def main() -> None:
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    scene = bpy.context.scene
    rp.setup_cycles_agx(scene, samples=24, res=768)

    col = bpy.data.collections.get("PART_HELMET_GOGGLES_COMMS")
    col_objs = set(col.all_objects) if col else set(bpy.data.objects)
    focus = [o for o in col_objs if o.type == "MESH" and not o.hide_render]
    center, size, radius = rp.compute_bounds(focus)
    rig_col = rp.setup_studio_world_and_lights(scene, center, radius)

    if BASE_BODY_BLEND.exists():
        rp.append_base_body(BASE_BODY_BLEND, rig_col)

    cam_data = bpy.data.cameras.new("_CloseupCam")
    cam_data.type = "PERSP"
    cam_data.lens = 65.0
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.02
    cam_data.clip_end = 50.0
    cam_obj = bpy.data.objects.new("_CloseupCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj

    shots = [
        ("closeup_goggles_front.png", Vector((0.0, -0.10, 1.805)), Vector((-0.14, -0.60, 1.820))),
        ("closeup_comms_left.png", Vector((0.055, -0.050, 1.715)), Vector((0.58, -0.22, 1.735))),
        ("closeup_nape_back.png", Vector((0.0, 0.065, 1.705)), Vector((0.0, 0.52, 1.690))),
    ]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fname, tgt, loc in shots:
        cam_obj.location = loc
        cam_obj.rotation_euler = (tgt - loc).normalized().to_track_quat("-Z", "Y").to_euler()
        out_path = OUT_DIR / fname
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        print(f"[render_closeups] Rendered {out_path}")


if __name__ == "__main__":
    main()
