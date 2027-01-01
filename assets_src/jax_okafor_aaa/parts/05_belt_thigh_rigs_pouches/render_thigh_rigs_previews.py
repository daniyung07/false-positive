"""Render all 7 individual 1024x1024 Cycles CPU previews for 05_belt_thigh_rigs_pouches
(#05 Jax 'Rhino' Okafor, 1.95 m) with 02_camo_bdu_uniform + 00_base_body loaded read-only
so any clipping, daylight gap, or seam artifact pops immediately.

Outputs (1024x1024, 48 spp, Cycles CPU + OIDN RGB_ALBEDO_NORMAL + AgX - Punchy,
max_bounces=8, transparent_max_bounces=16, emission_sampling="NONE", #121315 backdrop):
  previews/front.png
  previews/three_quarter.png
  previews/left_profile.png
  previews/right_profile.png
  previews/back.png
  previews/closeup_left_olive_pouch.png
  previews/closeup_right_slim_carrier.png

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/jax_okafor_aaa/parts/05_belt_thigh_rigs_pouches/render_thigh_rigs_previews.py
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
BLEND_PATH = PART_DIR / "belt_thigh_rigs_pouches.blend"
UNIFORM_BLEND = ASSET_DIR / "parts" / "02_camo_bdu_uniform" / "camo_bdu_uniform.blend"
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
    rp.setup_cycles_agx(scene, samples=36, res=1024)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    studio_center = Vector((0.0, 0.0, 0.82))
    rig_col = rp.setup_studio_world_and_lights(scene, studio_center, radius=0.95)
    append_context(UNIFORM_BLEND, rig_col)
    append_context(BASE_BODY_BLEND, rig_col, keep_names={"Jax_BaseBody", "Jax_Eyes"})

    # Enforce emission_sampling="NONE" across all loaded materials
    for m in bpy.data.materials:
        if hasattr(m, "cycles") and hasattr(m.cycles, "emission_sampling"):
            try:
                m.cycles.emission_sampling = "NONE"
            except Exception:
                pass

    cam_data = bpy.data.cameras.new("_ThighRigCam")
    cam_obj = bpy.data.objects.new("_ThighRigCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj

    cf = Vector((0.0, 0.0, 0.82))
    # 1-5: Waist-to-knee asymmetric rig showcase (-Y front, +Y back, +X Left, -X Right)
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "front.png", cf + Vector((0.0, -3.2, 0.0)), cf, 0.90)
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "three_quarter.png", cf + Vector((1.05, -2.95, 0.16)), cf, 0.92)
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "left_profile.png", Vector((0.06, 0.0, 0.82)) + Vector((3.2, 0.0, 0.0)), Vector((0.06, 0.0, 0.82)), 0.88)
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "right_profile.png", Vector((-0.06, 0.0, 0.82)) + Vector((-3.2, 0.0, 0.0)), Vector((-0.06, 0.0, 0.82)), 0.88)
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "back.png", cf + Vector((0.0, 3.2, 0.0)), cf, 0.90)

    # 6: Closeup LEFT (+X) olive demolition pouch, flap buckle, side MOLLE, hanger & twin thigh straps
    t_left = Vector((0.20, -0.01, 0.815))
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "closeup_left_olive_pouch.png", t_left + Vector((0.88, -0.92, 0.14)), t_left, 0.54)

    # 7: Closeup RIGHT (-X) slim charcoal breaching/mag carrier, top insert/flap/buckle, hanger & twin thigh straps
    t_right = Vector((-0.19, -0.01, 0.815))
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "closeup_right_slim_carrier.png", t_right + Vector((-0.88, -0.92, 0.14)), t_right, 0.54)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
