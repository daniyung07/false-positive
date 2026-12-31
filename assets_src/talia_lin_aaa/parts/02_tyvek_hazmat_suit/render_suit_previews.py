"""Render all 8 required full-res Cycles CPU studio previews for 02_tyvek_hazmat_suit
with 00_base_body loaded read-only for anatomical fit, neck, wrist & ankle clearance context.

Outputs (768x768, 40 spp, Cycles CPU + OIDN RGB_ALBEDO_NORMAL + AgX - Punchy,
max_bounces=8, transparent_max_bounces=16):
  previews/front.png
  previews/three_quarter.png
  previews/left.png
  previews/right.png
  previews/back.png
  previews/closeup_zipper_crinkles.png
  previews/closeup_wrist_duct_tape.png
  previews/closeup_legs_calf_bands.png

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/talia_lin_aaa/parts/02_tyvek_hazmat_suit/render_suit_previews.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import bpy
from mathutils import Vector

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
BLEND_PATH = PART_DIR / "tyvek_hazmat_suit.blend"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUT_DIR = PART_DIR / "previews"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_preview as rp  # noqa: E402


def append_base_body_realistic_context(base_blend: Path, rig_col: bpy.types.Collection) -> list[bpy.types.Object]:
    """Append 00_base_body read-only keeping realistic skin shader so ANY poke-through pops instantly!"""
    appended = []
    with bpy.data.libraries.load(str(base_blend), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if n in ("Talia_BaseBody", "Talia_Eyes")]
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

    # Studio lights centered on full 1.68 m Talia coverall + T-pose wingspan
    studio_center = Vector((0.0, 0.0, 0.86))
    rig_col = rp.setup_studio_world_and_lights(scene, studio_center, radius=0.96)
    append_base_body_realistic_context(BASE_BODY_BLEND, rig_col)

    cam_data = bpy.data.cameras.new("_SuitCam")
    cam_obj = bpy.data.objects.new("_SuitCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj

    # 1-5: Full-body T-pose studio views matching refs/{front,three_quarter,left_profile,back}.jpg
    center_full = Vector((0.0, 0.0, 0.85))
    render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "front.png",
        cam_loc=center_full + Vector((0.0, -3.8, 0.0)),
        target=center_full,
        ortho_scale=1.94,
    )
    render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "three_quarter.png",
        cam_loc=center_full + Vector((-1.52, -3.45, 0.14)),
        target=center_full,
        ortho_scale=1.88,
    )
    render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "back.png",
        cam_loc=center_full + Vector((0.0, 3.8, 0.0)),
        target=center_full,
        ortho_scale=1.94,
    )
    render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "left.png",
        cam_loc=center_full + Vector((3.4, 0.0, 0.0)),
        target=center_full,
        ortho_scale=1.84,
    )
    render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "right.png",
        cam_loc=center_full + Vector((-3.4, 0.0, 0.0)),
        target=center_full,
        ortho_scale=1.84,
    )

    # 6: Macro closeup of front storm-flap zipper placket, horizontal chest seam, collar & papery Tyvek crinkles
    tgt_zip = Vector((0.0, -0.04, 1.14))
    render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "closeup_zipper_crinkles.png",
        cam_loc=tgt_zip + Vector((-0.34, -1.10, 0.14)),
        target=tgt_zip,
        ortho_scale=0.66,
    )

    # 7: Macro closeup of crinkled silver-grey duct tape wrist seal, overlapping lap edge & gathered cuff (LEFT wrist +X)
    tgt_wrist = Vector((0.625, 0.015, 1.348))
    render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "closeup_wrist_duct_tape.png",
        cam_loc=tgt_wrist + Vector((-0.10, -0.62, 0.24)),
        target=tgt_wrist,
        ortho_scale=0.28,
    )

    # 8: Macro closeup of muddy lower legs, calf blousing overhang, elasticated calf bands & lower ankle cuffs
    tgt_legs = Vector((0.0, -0.02, 0.30))
    render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "closeup_legs_calf_bands.png",
        cam_loc=tgt_legs + Vector((-0.38, -1.15, 0.12)),
        target=tgt_legs,
        ortho_scale=0.58,
    )


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
