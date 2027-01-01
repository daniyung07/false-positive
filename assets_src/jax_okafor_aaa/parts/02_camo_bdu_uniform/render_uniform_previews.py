"""Render all 8 individual 1024x1024 Cycles CPU previews for 02_camo_bdu_uniform
(#05 Jax 'Rhino' Okafor, 1.95 m) with 00_base_body loaded read-only so any poke-through
or gap pops immediately.

Outputs (1024x1024, 48 spp, Cycles CPU + OIDN RGB_ALBEDO_NORMAL + AgX - Punchy,
max_bounces=8, transparent_max_bounces=16, emission_sampling="NONE", #121315 backdrop):
  previews/front.png
  previews/three_quarter.png
  previews/left.png
  previews/right.png
  previews/back.png
  previews/closeup_torso_collar_fly.png
  previews/closeup_sleeves_wrists.png
  previews/closeup_back_pockets_knees_cuffs.png

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/jax_okafor_aaa/parts/02_camo_bdu_uniform/render_uniform_previews.py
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
BLEND_PATH = PART_DIR / "camo_bdu_uniform.blend"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUT_DIR = PART_DIR / "previews"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_preview as rp  # noqa: E402


def append_base_body_context(base_blend: Path, rig_col: bpy.types.Collection) -> list[bpy.types.Object]:
    """Append Jax_BaseBody & Jax_Eyes read-only keeping realistic skin shader so poke-through pops."""
    appended = []
    with bpy.data.libraries.load(str(base_blend), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if n in ("Jax_BaseBody", "Jax_Eyes")]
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
    # Enforce emission_sampling="NONE" across all materials
    for m in bpy.data.materials:
        if hasattr(m, "cycles") and hasattr(m.cycles, "emission_sampling"):
            try:
                m.cycles.emission_sampling = "NONE"
            except Exception:
                pass

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    studio_center = Vector((0.0, 0.0, 0.96))
    rig_col = rp.setup_studio_world_and_lights(scene, studio_center, radius=1.18)
    append_base_body_context(BASE_BODY_BLEND, rig_col)

    cam_data = bpy.data.cameras.new("_UniformCam")
    cam_obj = bpy.data.objects.new("_UniformCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj

    # 1-5: Full-body 1.95 m T-pose studio views (-Y front, +Y back, +X Left, -X Right)
    cf = Vector((0.0, 0.0, 0.96))
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "front.png", cf + Vector((0.0, -4.4, 0.0)), cf, 2.24)
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "three_quarter.png", cf + Vector((-1.78, -3.95, 0.16)), cf, 2.18)
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "left.png", cf + Vector((4.0, 0.0, 0.0)), cf, 2.16)
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "right.png", cf + Vector((-4.0, 0.0, 0.0)), cf, 2.16)
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "back.png", cf + Vector((0.0, 4.4, 0.0)), cf, 2.24)

    # 6: Closeup front camo torso, raised stub collar, waistband, belt loops & flush fly placket
    t6 = Vector((0.0, -0.05, 1.24))
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "closeup_torso_collar_fly.png", t6 + Vector((-0.36, -1.55, 0.14)), t6, 0.88)

    # 7: Closeup Left (+X) sleeve, elbow flex pleats, ripstop camo & buttoned wrist cuff
    t7 = Vector((0.60, 0.0, 1.56))
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "closeup_sleeves_wrists.png", t7 + Vector((-0.12, -1.05, 0.22)), t7, 0.62)

    # 8: Closeup back pockets, reinforced seat, knee folds, ankle cuffs (slightly low 3/4 rear)
    t8 = Vector((0.0, 0.04, 0.62))
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "closeup_back_pockets_knees_cuffs.png", t8 + Vector((0.46, 1.72, 0.16)), t8, 0.96)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
