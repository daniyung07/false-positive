"""Render all 7 required full-res Cycles CPU studio previews for 02_turtleneck_sweater_sleeves
with 00_base_body loaded read-only for anatomical fit, chin/neck, armpit & wrist context.

Outputs (768x768, 40 spp, Cycles CPU + OIDN RGB_ALBEDO_NORMAL + AgX - Punchy,
max_bounces=8, transparent_max_bounces=16):
  previews/front.png
  previews/three_quarter.png
  previews/left.png
  previews/right.png
  previews/back.png
  previews/closeup_collar_chest.png
  previews/closeup_elbow_cuff.png

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/leo_volkov_aaa/parts/02_turtleneck_sweater_sleeves/render_sweater_previews.py
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import bpy
from mathutils import Vector

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
BLEND_PATH = PART_DIR / "turtleneck_sweater_sleeves.blend"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUT_DIR = PART_DIR / "previews"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_preview as rp  # noqa: E402


def append_base_body_realistic_context(base_blend: Path, rig_col: bpy.types.Collection) -> list[bpy.types.Object]:
    """Append 00_base_body read-only keeping realistic Slavic skin shader so any poke-through pops instantly!"""
    appended = []
    with bpy.data.libraries.load(str(base_blend), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if n in ("Leo_BaseBody", "Leo_Eyes")]
    for o in dt.objects:
        if o is None or o.type != "MESH":
            continue
        rig_col.objects.link(o)
        appended.append(o)
    return appended


def render_shot(
    scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    cam_data: bpy.types.Camera,
    out_path: Path,
    cam_loc: Vector,
    target: Vector,
    ortho_scale: float | None = None,
    lens_mm: float = 55.0,
) -> None:
    if ortho_scale is not None:
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = ortho_scale
    else:
        cam_data.type = "PERSP"
        cam_data.lens = lens_mm
        cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.02
    cam_data.clip_end = 100.0
    cam_obj.location = cam_loc
    cam_obj.rotation_euler = (target - cam_loc).normalized().to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    print(f"[preview] Rendered {out_path}", flush=True)


def main() -> None:
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    scene = bpy.context.scene
    rp.setup_cycles_agx(scene, samples=40, res=768)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Studio lights centered on Leo's upper body & full T-pose wingspan
    studio_center = Vector((0.0, 0.0, 1.32))
    rig_col = rp.setup_studio_world_and_lights(scene, studio_center, radius=0.92)
    append_base_body_realistic_context(BASE_BODY_BLEND, rig_col)

    cam_data = bpy.data.cameras.new("_SweaterCam")
    cam_obj = bpy.data.objects.new("_SweaterCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj

    # 1-5: Full sweater + arms + head/waist context views (matching Leo refs framing!)
    # Sweater spans X in [-0.96, +0.96] (with bare hands), Z in [0.94, 1.82] (with head).
    center_upper = Vector((0.0, 0.0, 1.36))
    render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "front.png",
        cam_loc=center_upper + Vector((0.0, -3.6, 0.0)),
        target=center_upper,
        ortho_scale=1.98,
    )
    render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "three_quarter.png",
        cam_loc=center_upper + Vector((-1.45, -3.30, 0.16)),
        target=center_upper,
        ortho_scale=1.82,
    )
    render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "back.png",
        cam_loc=center_upper + Vector((0.0, 3.6, 0.0)),
        target=center_upper,
        ortho_scale=1.98,
    )
    # Left (+X) and Right (-X) profiles framed cleanly on upper torso, collar, shoulder & arm
    center_side = Vector((0.0, 0.0, 1.36))
    render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "left.png",
        cam_loc=center_side + Vector((3.2, 0.0, 0.0)),
        target=center_side,
        ortho_scale=1.18,
    )
    render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "right.png",
        cam_loc=center_side + Vector((-3.2, 0.0, 0.0)),
        target=center_side,
        ortho_scale=1.18,
    )

    # 6: Macro closeup of folded turtleneck collar, chin clearance, collar-shoulder join, vertical rib-knit & chest folds
    tgt_collar = Vector((0.0, -0.02, 1.44))
    render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "closeup_collar_chest.png",
        cam_loc=tgt_collar + Vector((-0.30, -1.05, 0.12)),
        target=tgt_collar,
        ortho_scale=0.58,
    )

    # 7: Macro closeup of posterior-dorsal LEFT elbow patch, forearm accordion creases & 5 cm ribbed wrist cuff + bare wrist!
    tgt_elbow = Vector((0.585, 0.015, 1.475))
    render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "closeup_elbow_cuff.png",
        cam_loc=tgt_elbow + Vector((0.18, 0.92, 0.18)),
        target=tgt_elbow,
        ortho_scale=0.56,
    )


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
