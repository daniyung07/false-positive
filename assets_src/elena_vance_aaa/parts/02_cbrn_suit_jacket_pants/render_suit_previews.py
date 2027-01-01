"""Render all 8 individual 1024x1024 Cycles CPU previews for 02_cbrn_suit_jacket_pants
(#02 Elena 'Sentry' Vance, 1.740 m) with 00_base_body loaded read-only keeping realistic skin shader
so bare lower forearms, throat V-opening, hands, and any poke-through pop unmistakably!

Outputs (1024x1024, 48 spp, Cycles CPU + OIDN RGB_ALBEDO_NORMAL + AgX - Punchy,
max_bounces=8, transparent_max_bounces=16, emission_sampling="NONE", #121315 backdrop):
  previews/front.png
  previews/three_quarter.png
  previews/left_profile.png
  previews/right_profile.png
  previews/back.png
  previews/collar_zip_closeup.png
  previews/sleeve_cuff_pocket_closeup.png
  previews/thigh_asymmetry_closeup.png

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/elena_vance_aaa/parts/02_cbrn_suit_jacket_pants/render_suit_previews.py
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
BLEND_PATH = PART_DIR / "cbrn_suit_jacket_pants.blend"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUT_DIR = PART_DIR / "previews"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_preview as rp  # noqa: E402


def append_base_body_context(base_blend: Path, rig_col: bpy.types.Collection) -> list[bpy.types.Object]:
    appended = []
    with bpy.data.libraries.load(str(base_blend), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if n in ("Elena_BaseBody", "Elena_Eyes")]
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
    rp.setup_cycles_agx(scene, samples=48, res=1024)
    for m in bpy.data.materials:
        if hasattr(m, "cycles") and hasattr(m.cycles, "emission_sampling"):
            try:
                m.cycles.emission_sampling = "NONE"
            except Exception:
                pass

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    studio_center = Vector((0.0, 0.0, 0.88))
    rig_col = rp.setup_studio_world_and_lights(scene, studio_center, radius=1.08)
    append_base_body_context(BASE_BODY_BLEND, rig_col)

    cam_data = bpy.data.cameras.new("_SuitCam")
    cam_obj = bpy.data.objects.new("_SuitCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj

    # 1-5: Full-body 1.740 m T-pose studio views (-Y front, +Y back, +X Left, -X Right)
    cf = Vector((0.0, 0.0, 0.88))
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "front.png", cf + Vector((0.0, -4.2, 0.0)), cf, 2.02)
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "three_quarter.png", cf + Vector((-1.65, -3.75, 0.16)), cf, 1.98)
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "left_profile.png", cf + Vector((3.8, 0.0, 0.0)), cf, 1.94)
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "right_profile.png", cf + Vector((-3.8, 0.0, 0.0)), cf, 1.94)
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "back.png", cf + Vector((0.0, 4.2, 0.0)), cf, 2.02)

    # 6: Closeup mandarin collar V-opening, center heavy zipper + pull tab & front-lateral princess seams
    t6 = Vector((0.0, -0.04, 1.32))
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "collar_zip_closeup.png", t6 + Vector((-0.24, -1.45, 0.12)), t6, 0.56)

    # 7: Closeup Left (+X) 3/4 sleeve cuff, bunched forearm wrinkles, outer-bicep zip pocket, yellow stripes & bare forearm
    t7 = Vector((0.38, -0.02, 1.44))
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "sleeve_cuff_pocket_closeup.png", t7 + Vector((0.06, -1.25, 0.58)), t7, 0.44)

    # 8: Closeup thighs asymmetry (LEFT +X front+side cargo pockets vs smooth RIGHT -X thigh!), fly bar-tack & knee piping arcs
    t8 = Vector((0.0, -0.04, 0.72))
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "thigh_asymmetry_closeup.png", t8 + Vector((0.28, -1.75, 0.10)), t8, 0.74)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
