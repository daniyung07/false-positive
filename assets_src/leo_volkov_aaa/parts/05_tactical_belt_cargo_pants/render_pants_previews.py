"""Render all 9 required full-res Cycles CPU studio previews for 05_tactical_belt_cargo_pants
with read-only 00_base_body + 02_turtleneck_sweater_sleeves + 06_combat_boots fit context.

Outputs (768x768, 40 spp, Cycles CPU + OIDN RGB_ALBEDO_NORMAL + AgX - Punchy,
max_bounces=8, transparent_max_bounces=16):
  previews/front.png
  previews/three_quarter.png
  previews/left.png
  previews/right.png
  previews/back.png
  previews/closeup_belt_fly.png
  previews/closeup_knee_cargo.png
  previews/closeup_rear_saddle.png
  previews/closeup_boot_tuck.png

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/leo_volkov_aaa/parts/05_tactical_belt_cargo_pants/render_pants_previews.py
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
BLEND_PATH = PART_DIR / "tactical_belt_cargo_pants.blend"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
SWEATER_BLEND = ASSET_DIR / "parts" / "02_turtleneck_sweater_sleeves" / "turtleneck_sweater_sleeves.blend"
BOOTS_BLEND = ASSET_DIR / "parts" / "06_combat_boots" / "combat_boots.blend"
OUT_DIR = PART_DIR / "previews"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_preview as rp  # noqa: E402


def _append_meshes(blend_path: Path, rig_col: bpy.types.Collection, names: set[str] | None = None) -> list[bpy.types.Object]:
    """Append read-only mating context meshes preserving their authentic packed PBR materials."""
    appended = []
    with bpy.data.libraries.load(str(blend_path), link=False) as (df, dt):
        if names is not None:
            dt.objects = [n for n in df.objects if n in names]
        else:
            dt.objects = list(df.objects)
    for o in dt.objects:
        if o is None or o.type != "MESH":
            continue
        rig_col.objects.link(o)
        appended.append(o)
    return appended


def _render_shot(
    scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    cam_data: bpy.types.Camera,
    out_path: Path,
    cam_loc: Vector,
    target: Vector,
    ortho_scale: float,
) -> None:
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = ortho_scale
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

    # Studio lights centered on Leo's lower body + waist/belt + boots
    studio_center = Vector((0.0, 0.0, 0.62))
    rig_col = rp.setup_studio_world_and_lights(scene, studio_center, radius=0.72)

    # Load read-only mating parts with real PBR shaders so any skin/sweater/boot poke pops immediately!
    _append_meshes(BASE_BODY_BLEND, rig_col, names={"Leo_BaseBody"})
    _append_meshes(SWEATER_BLEND, rig_col, names=None)
    _append_meshes(BOOTS_BLEND, rig_col, names=None)

    cam_data = bpy.data.cameras.new("_PantsPreviewCam")
    cam_obj = bpy.data.objects.new("_PantsPreviewCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj

    # 1-5: Full lower-body + waist/sweater-tuck + combat-boots orthographic turnaround (matches Leo refs!)
    center_full = Vector((0.0, 0.0, 0.61))
    _render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "front.png",
        cam_loc=center_full + Vector((0.0, -3.4, 0.0)),
        target=center_full,
        ortho_scale=1.34,
    )
    _render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "three_quarter.png",
        cam_loc=center_full + Vector((-1.38, -3.12, 0.12)),
        target=center_full,
        ortho_scale=1.34,
    )
    _render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "left.png",
        cam_loc=center_full + Vector((3.2, 0.0, 0.0)),
        target=center_full,
        ortho_scale=1.30,
    )
    _render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "right.png",
        cam_loc=center_full + Vector((-3.2, 0.0, 0.0)),
        target=center_full,
        ortho_scale=1.30,
    )
    _render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "back.png",
        cam_loc=center_full + Vector((0.0, 3.4, 0.0)),
        target=center_full,
        ortho_scale=1.34,
    )

    # 6: Closeup — 45 mm belt, center quick-release buckle, 6 belt loops w/ bar-tacks, sweater waist tuck, J-stitch fly & slash pockets
    tgt_belt = Vector((0.0, -0.05, 0.935))
    _render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "closeup_belt_fly.png",
        cam_loc=tgt_belt + Vector((-0.20, -1.05, 0.08)),
        target=tgt_belt,
        ortho_scale=0.46,
    )

    # 7: Closeup — LEFT (+X) outer-thigh bellowed cargo pocket (box pleat & flush top-pinned flap) + integrated sewn fabric knee panel!
    tgt_knee = Vector((0.14, -0.015, 0.605))
    _render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "closeup_knee_cargo.png",
        cam_loc=tgt_knee + Vector((0.76, -0.82, 0.05)),
        target=tgt_knee,
        ortho_scale=0.50,
    )

    # 8: Closeup — Rear waist/belt loops + 2 flush rear flap pockets + dense 19x33 curved horseshoe seat saddle w/ double stitching!
    tgt_rear = Vector((0.0, 0.08, 0.855))
    _render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "closeup_rear_saddle.png",
        cam_loc=tgt_rear + Vector((0.15, 1.05, 0.04)),
        target=tgt_rear,
        ortho_scale=0.48,
    )

    # 9: Closeup — Lower-leg stacked blousing folds & zero-poke boot-shaft cuff tuck into 06_combat_boots!
    tgt_boot = Vector((0.0, 0.0, 0.225))
    _render_shot(
        scene, cam_obj, cam_data, OUT_DIR / "closeup_boot_tuck.png",
        cam_loc=tgt_boot + Vector((-0.34, -1.05, 0.14)),
        target=tgt_boot,
        ortho_scale=0.48,
    )


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
