"""Render all 8 required full-resolution Cycles CPU studio previews for Part 04
(04_harness_quiver_strap_armguard) with read-only 02_turtleneck_sweater_sleeves + 00_base_body context.

Outputs (768x768, 40 spp, Cycles CPU + OIDN RGB_ALBEDO_NORMAL + AgX - Punchy,
max_bounces=8, transparent_max_bounces=16):
  previews/front.png
  previews/three_quarter.png
  previews/left.png
  previews/right.png
  previews/back.png
  previews/closeup_chest_harness_sling.png
  previews/closeup_back_quiver_arrows.png
  previews/closeup_left_armguard.png

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/leo_volkov_aaa/parts/04_harness_quiver_strap_armguard/render_part_previews.py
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
BLEND_PATH = PART_DIR / "harness_quiver_strap_armguard.blend"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
SWEATER_BLEND = ASSET_DIR / "parts" / "02_turtleneck_sweater_sleeves" / "turtleneck_sweater_sleeves.blend"
OUT_DIR = PART_DIR / "previews"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_preview as rp  # noqa: E402


def append_read_only_context(rig_col: bpy.types.Collection) -> None:
    """Append 00_base_body (Leo_BaseBody, Leo_Eyes) and 02_turtleneck_sweater_sleeves read-only."""
    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if n in ("Leo_BaseBody", "Leo_Eyes")]
    for o in dt.objects:
        if o is not None and o.type == "MESH":
            rig_col.objects.link(o)

    with bpy.data.libraries.load(str(SWEATER_BLEND), link=False) as (df, dt):
        dt.objects = [n for n in df.objects]
    for o in dt.objects:
        if o is not None and o.type == "MESH":
            rig_col.objects.link(o)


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
    only_shots: set[str] | None = None
    if "--" in sys.argv:
        extra = sys.argv[sys.argv.index("--") + 1 :]
        if "--shots" in extra:
            idx = extra.index("--shots")
            if idx + 1 < len(extra):
                only_shots = {s.strip() for s in extra[idx + 1].split(",") if s.strip()}

    def want(name: str) -> bool:
        return only_shots is None or name in only_shots

    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    scene = bpy.context.scene
    rp.setup_cycles_agx(scene, samples=40, res=768)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    studio_center = Vector((0.0, 0.0, 1.34))
    rig_col = rp.setup_studio_world_and_lights(scene, studio_center, radius=0.92)
    append_read_only_context(rig_col)

    # Boost back key/rim light slightly so back quiver, waxed canvas patina & 7 feather arrows read super crisply!
    for lobj in rig_col.objects:
        if lobj.type == "LIGHT" and lobj.name in ("_RimLight", "_BackFill"):
            lobj.data.energy *= 1.45

    cam_data = bpy.data.cameras.new("_Part04Cam")
    cam_obj = bpy.data.objects.new("_Part04Cam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj

    center_upper = Vector((0.0, 0.0, 1.37))
    if want("front"):
        render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "front.png",
            cam_loc=center_upper + Vector((0.0, -3.6, 0.0)),
            target=center_upper,
            ortho_scale=1.92,
        )
    if want("three_quarter"):
        render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "three_quarter.png",
            cam_loc=center_upper + Vector((-1.42, -3.30, 0.16)),
            target=center_upper,
            ortho_scale=1.78,
        )
    if want("back"):
        render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "back.png",
            cam_loc=center_upper + Vector((0.0, 3.6, 0.0)),
            target=center_upper,
            ortho_scale=1.92,
        )
    center_side = Vector((0.0, 0.02, 1.38))
    if want("left"):
        render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "left.png",
            cam_loc=center_side + Vector((3.2, 0.0, 0.0)),
            target=center_side,
            ortho_scale=1.08,
        )
    if want("right"):
        render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "right.png",
            cam_loc=center_side + Vector((-3.2, 0.0, 0.0)),
            target=center_side,
            ortho_scale=1.08,
        )

    tgt_chest = Vector((0.0, -0.04, 1.35))
    if want("closeup_chest_harness_sling"):
        render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "closeup_chest_harness_sling.png",
            cam_loc=tgt_chest + Vector((-0.24, -1.25, 0.10)),
            target=tgt_chest,
            ortho_scale=0.58,
        )

    tgt_quiver = Vector((-0.01, 0.10, 1.35))
    if want("closeup_back_quiver_arrows"):
        render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "closeup_back_quiver_arrows.png",
            cam_loc=tgt_quiver + Vector((-0.10, 1.35, 0.08)),
            target=tgt_quiver,
            ortho_scale=0.72,
        )

    tgt_arm = Vector((0.655, -0.005, 1.480))
    if want("closeup_left_armguard"):
        render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "closeup_left_armguard.png",
            cam_loc=tgt_arm + Vector((0.12, -0.78, 0.42)),
            target=tgt_arm,
            ortho_scale=0.34,
        )


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
