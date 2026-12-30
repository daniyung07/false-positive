"""Render 8 standardized 768px Cycles CPU + OIDN + AgX - Punchy previews for 06_belt_holster_pouches.

Renders with neutral clay base_body.blend context so belt/pouch/holster fit and clearances read cleanly.
Outputs:
  previews/front.png
  previews/three_quarter.png
  previews/left.png
  previews/right.png
  previews/back.png
  previews/closeup_cobra_buckle.png
  previews/closeup_olive_pouch_left.png
  previews/closeup_holster_right.png
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
BLEND_PATH = PART_DIR / "belt_holster_pouches.blend"
BASE_BODY = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
META_PATH = PART_DIR / "metadata.json"
OUT_DIR = PART_DIR / "previews"

sys.path.insert(0, str(SCRIPTS_DIR))
import render_preview as rp  # noqa: E402


def main() -> None:
    samples = 24
    res = 768
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    scene = bpy.context.scene
    rp.setup_cycles_agx(scene, samples=samples, res=res)
    scene.cycles.adaptive_threshold = 0.032
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    bmin = Vector(meta["qa"]["bbox_min_m"])
    bmax = Vector(meta["qa"]["bbox_max_m"])
    center = (bmin + bmax) * 0.5
    size = bmax - bmin
    radius = max(size.x, size.y, size.z) * 0.62

    rig_col = rp.setup_studio_world_and_lights(scene, center, radius)
    # Soft front-center studio bounce panel so anodized Cobra buckle & Kydex bevels catch crisp rim highlights
    fl_d = bpy.data.lights.new("_FrontSpecFill", type="AREA")
    fl_d.energy = 28.0
    fl_d.color = (0.96, 0.98, 1.0)
    fl_d.shape = "RECTANGLE"
    fl_d.size = 1.4
    fl_d.size_y = 0.9
    fl_o = bpy.data.objects.new("_FrontSpecFill", fl_d)
    fl_o.location = Vector((0.12, -1.65, 1.28))
    fl_o.rotation_euler = (Vector((0.0, -0.10, 0.96)) - fl_o.location).normalized().to_track_quat("-Z", "Y").to_euler()
    rig_col.objects.link(fl_o)

    # Soft right-side fill so empty Kydex holster cavity & hex bolts read sharply
    sr_d = bpy.data.lights.new("_RightHolsterFill", type="AREA")
    sr_d.energy = 22.0
    sr_d.color = (0.94, 0.96, 1.0)
    sr_d.shape = "RECTANGLE"
    sr_d.size = 0.9
    sr_d.size_y = 0.9
    sr_o = bpy.data.objects.new("_RightHolsterFill", sr_d)
    sr_o.location = Vector((-1.35, -0.45, 1.20))
    sr_o.rotation_euler = (Vector((-0.24, 0.0, 0.80)) - sr_o.location).normalized().to_track_quat("-Z", "Y").to_euler()
    rig_col.objects.link(sr_o)

    rp.append_base_body(BASE_BODY, rig_col)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cam_data = bpy.data.cameras.new("_CustomCam")
    cam_obj = bpy.data.objects.new("_CustomCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_data.clip_start = 0.02
    cam_data.clip_end = 100.0

    # Key focal positions from metadata
    cobra_c = Vector(meta["cobra_buckle"]["center_m"])
    hol_mouth = Vector(meta["asymmetry"]["right_kydex_holster_rig"]["holster"]["mouth_center_m"])

    # (filename, mode, lens_or_ortho, target, dir_vec, dist_or_scale)
    shots = [
        ("front.png", "ORTHO", 0.72, Vector((0.0, 0.0, 0.895)), Vector((0.0, -1.0, 0.0)), 2.8),
        ("three_quarter.png", "PERSP", 52.0, Vector((0.0, 0.0, 0.895)), Vector((-0.44, -0.89, 0.12)).normalized(), 1.25),
        ("left.png", "ORTHO", 0.68, Vector((0.0, 0.0, 0.905)), Vector((1.0, 0.0, 0.0)), 2.8),
        ("right.png", "ORTHO", 0.68, Vector((0.0, 0.0, 0.905)), Vector((-1.0, 0.0, 0.0)), 2.8),
        ("back.png", "ORTHO", 0.72, Vector((0.0, 0.0, 0.895)), Vector((0.0, 1.0, 0.0)), 2.8),
        ("closeup_cobra_buckle.png", "PERSP", 68.0, cobra_c + Vector((0.0, 0.0, 0.0)), Vector((-0.14, -0.97, 0.14)).normalized(), 0.36),
        ("closeup_olive_pouch_left.png", "PERSP", 62.0, Vector((0.20, 0.0, 1.015)), Vector((0.88, -0.42, 0.22)).normalized(), 0.50),
        # Elevated 3/4 view looking right down into the EMPTY hollow Kydex holster mouth!
        ("closeup_holster_right.png", "PERSP", 60.0, hol_mouth + Vector((0.0, 0.0, -0.055)), Vector((-0.68, -0.46, 0.56)).normalized(), 0.50),
    ]

    for fname, ctype, lens_val, tgt, vdir, dist in shots:
        cam_data.type = ctype
        if ctype == "ORTHO":
            cam_data.ortho_scale = lens_val
        else:
            cam_data.lens = lens_val
            cam_data.sensor_width = 36.0
        cam_obj.location = tgt + vdir * dist
        cam_obj.rotation_euler = (tgt - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
        out_p = OUT_DIR / fname
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        print(f"[render_previews] Rendered {out_p}")


if __name__ == "__main__":
    main()
