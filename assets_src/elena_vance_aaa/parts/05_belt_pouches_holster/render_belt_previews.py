"""Render all 8 individual 1024x1024 Cycles CPU previews for 05_belt_pouches_holster
(#02 Elena 'Sentry' Vance, 1.740 m) with 02_cbrn_suit_jacket_pants + 00_base_body loaded read-only.

Outputs (1024x1024, 36 spp, Cycles CPU + OIDN RGB_ALBEDO_NORMAL + AgX - Punchy, #121315 backdrop):
  previews/front.png
  previews/three_quarter.png
  previews/right_profile.png
  previews/left_profile.png
  previews/back.png
  previews/front_shells_mags_closeup.png
  previews/right_holster_closeup.png
  previews/back_grommets_pouches_closeup.png

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/elena_vance_aaa/parts/05_belt_pouches_holster/render_belt_previews.py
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
BLEND_PATH = PART_DIR / "belt_pouches_holster.blend"
SUIT_BLEND = ASSET_DIR / "parts" / "02_cbrn_suit_jacket_pants" / "cbrn_suit_jacket_pants.blend"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUT_DIR = PART_DIR / "previews"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_preview as rp  # noqa: E402


def append_context(blend_path: Path, rig_col: bpy.types.Collection, keep_names: set[str] | None = None) -> None:
    with bpy.data.libraries.load(str(blend_path), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if (keep_names is None or n in keep_names)]
    for o in dt.objects:
        if o is None or o.type != "MESH":
            continue
        rig_col.objects.link(o)


def render_shot(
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
    print(f"[preview05] Rendered {out_path}", flush=True)


def main() -> None:
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    scene = bpy.context.scene
    rp.setup_cycles_agx(scene, samples=28, res=1024)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    studio_center = Vector((0.0, 0.0, 0.86))
    rig_col = rp.setup_studio_world_and_lights(scene, studio_center, radius=0.92)
    append_context(SUIT_BLEND, rig_col)
    append_context(BASE_BODY_BLEND, rig_col, keep_names={"Elena_BaseBody", "Elena_Eyes"})

    for m in bpy.data.materials:
        if hasattr(m, "cycles") and hasattr(m.cycles, "emission_sampling"):
            try:
                m.cycles.emission_sampling = "NONE"
            except Exception:
                pass

    cam_data = bpy.data.cameras.new("_BeltCam")
    cam_obj = bpy.data.objects.new("_BeltCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj

    cf = Vector((0.0, 0.0, 0.85))
    # 1-5: Waist-to-knee asymmetric belt + empty holster views (-Y front, +Y back, +X Left, -X Right)
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "front.png", cf + Vector((0.0, -3.2, 0.0)), cf, 0.86)
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "three_quarter.png", cf + Vector((-1.10, -2.90, 0.22)), cf, 0.88)
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "right_profile.png", Vector((-0.04, 0.0, 0.86)) + Vector((-3.2, 0.0, 0.0)), Vector((-0.04, 0.0, 0.86)), 0.82)
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "left_profile.png", Vector((0.04, 0.0, 0.86)) + Vector((3.2, 0.0, 0.0)), Vector((0.04, 0.0, 0.86)), 0.82)
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "back.png", cf + Vector((0.0, 3.2, 0.0)), cf, 0.86)

    # 6: Closeup front belt — centered buckle, 4x 12ga shotgun shells (brass UP, crimson down) & 3x mag pouches + decon top
    t_front = Vector((0.0, -0.06, 1.038))
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "front_shells_mags_closeup.png", t_front + Vector((0.0, -1.65, 0.14)), t_front, 0.50)

    # 7: Closeup RIGHT (-X) EMPTY vertical MOLLE drop-leg holster, bail loop (look slightly down into mouth!), hanger & twin thigh straps
    t_hol = Vector((-0.18, -0.01, 0.775))
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "right_holster_closeup.png", t_hol + Vector((-0.95, -0.82, 0.56)), t_hol, 0.48)

    # 8: Closeup BACK belt — 2x2 gunmetal grommets, compact right lumbar snap pouch, hip pouch, decon top & rear-left pouch
    t_back = Vector((0.0, 0.06, 1.035))
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "back_grommets_pouches_closeup.png", t_back + Vector((0.0, 1.65, 0.10)), t_back, 0.52)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
