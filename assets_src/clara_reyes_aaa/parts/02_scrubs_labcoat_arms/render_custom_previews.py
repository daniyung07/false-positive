"""Custom Cycles CPU preview renderer for Clara Reyes Wave 2A (02_scrubs_labcoat_arms).

Renders all 8 required full-res PNGs individually:
  - front, three_quarter, left, right, back
  - closeup_armband_tattoos_right (shows RIGHT -X yellow REYES armband, flattened cuff, & inked forearm!)
  - closeup_watch_left            (shows LEFT +X clean bare forearm & matte-black tactical wristwatch!)
  - closeup_coat_hem_back         (shows rear center vent split, ragged frayed hem tears, & blood/mud weathering!)

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python render_custom_previews.py -- [--draft | --final]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import bpy
from mathutils import Vector

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_preview as rp  # noqa: E402

BLEND_PATH = PART_DIR / "scrubs_labcoat_arms.blend"
BASE_BODY_PATH = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUT_DIR = PART_DIR / "previews"


def render_custom_views(samples: int, res: int, views_filter: set[str] | None = None) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    scene = bpy.context.scene
    rp.setup_cycles_agx(scene, samples=samples, res=res)

    target_col = bpy.data.collections.get("PART_SCRUBS_LABCOAT_ARMS")
    focus_objs = [o for o in target_col.all_objects if o.type == "MESH" and not o.hide_render]
    center, size, radius = rp.compute_bounds(focus_objs)
    rig_col = rp.setup_studio_world_and_lights(scene, center, radius)

    # Append base_body ghost (head/hands/legs subtle dark clay silhouette for instant alignment checks!)
    if BASE_BODY_PATH.exists():
        rp.append_base_body(BASE_BODY_PATH, rig_col)

    # 1. Standard 5 views via shared render_preview logic (front, back, left, right, three_quarter)
    std_views = [v for v in ["front", "three_quarter", "left", "right", "back"] if views_filter is None or v in views_filter]
    if std_views:
        rp.render_views(scene, center, size, radius, std_views, OUT_DIR, rig_col, lens_mode="ortho", xray=False)

    # 2. Dedicated perspective/ortho closeup cameras for asymmetry & garment craft proofs
    cam_data = bpy.data.cameras.new("_CustomCam")
    cam_obj = bpy.data.objects.new("_CustomCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_data.clip_start = 0.02
    cam_data.clip_end = 50.0

    custom_shots = [
        # (name, cam_type, target, dir_vec, ortho_scale_or_dist, lens_mm)
        (
            "closeup_armband_tattoos_right",
            "ORTHO",
            Vector((-0.475, 0.012, 1.380)),
            Vector((-0.05, -0.82, 0.57)).normalized(),  # elevated front angle shows REYES on +Z outer & sleeve cuff & forearm tattoos!
            0.52,
            50.0,
        ),
        (
            "closeup_armband_top_right",
            "ORTHO",
            Vector((-0.305, 0.015, 1.382)),
            Vector((-0.02, -0.10, 0.99)).normalized(),  # top +Z view = exact outer face when arm is lowered!
            0.22,
            50.0,
        ),
        (
            "closeup_watch_left",
            "ORTHO",
            Vector((0.628, 0.014, 1.386)),
            Vector((0.28, -0.68, 0.68)).normalized(),  # front-dorsal 3/4 view showing bare left arm + watch bezel/dial/strap!
            0.22,
            50.0,
        ),
        (
            "closeup_coat_hem_back",
            "ORTHO",
            Vector((0.0, 0.145, 0.720)),
            Vector((0.08, 0.99, 0.04)).normalized(),  # rear center vent split + frayed jagged bottom hem + blood/mud weathering!
            0.58,
            50.0,
        ),
    ]

    for name, ctype, tgt, direction, scale_or_dist, lens_mm in custom_shots:
        if views_filter is not None and name not in views_filter:
            continue
        cam_data.type = ctype
        if ctype == "ORTHO":
            cam_data.ortho_scale = scale_or_dist
            dist = 2.6
        else:
            cam_data.lens = lens_mm
            dist = scale_or_dist
        cam_obj.location = tgt + direction * dist
        cam_obj.rotation_euler = (tgt - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
        out_path = OUT_DIR / f"{name}.png"
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        print(f"[render_custom_previews] Rendered {out_path}")


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--views", default=None)
    args = ap.parse_args(argv)
    if args.draft:
        res, samples = 576, 28
    else:
        res, samples = 768, 40
    vf = {v.strip() for v in args.views.split(",") if v.strip()} if args.views else None
    render_custom_views(samples=samples, res=res, views_filter=vf)


if __name__ == "__main__":
    main()
