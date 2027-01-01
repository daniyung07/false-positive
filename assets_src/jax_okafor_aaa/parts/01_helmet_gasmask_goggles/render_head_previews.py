#!/usr/bin/env python3
"""Render 8 individual 1024x1024 Cycles CPU proof shots for Jax Part 01 (Helmet, Goggles, Gas Mask, Balaclava).

Uses AgX - Punchy, max_bounces=8, transparent_max_bounces=16, emission_sampling="NONE",
OpenImageDenoise (RGB_ALBEDO_NORMAL), and #121315 studio backdrop (bg_cam #323335).
Loads base_body.blend read-only strictly as a realistic head/eyes/neck fit reference during render.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector


PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
BLEND_PATH = PART_DIR / "helmet_gasmask_goggles.blend"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUT_DIR = PART_DIR / "previews"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_preview  # noqa: E402


def _append_ref_head_meshes(rig_col: bpy.types.Collection) -> None:
    """Append real Jax_BaseBody + Jax_Eyes read-only with original materials for smoked-lens & seam fit checks."""
    keep_names = {"Jax_BaseBody", "Jax_Eyes", "Jax_Teeth", "Jax_Tongue"}
    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if n in keep_names]
    for o in dt.objects:
        if o is not None and o.type == "MESH":
            rig_col.objects.link(o)


def _enforce_emission_none() -> None:
    for m in bpy.data.materials:
        if hasattr(m, "cycles") and hasattr(m.cycles, "emission_sampling"):
            try:
                m.cycles.emission_sampling = "NONE"
            except Exception:
                pass


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--views", default=None)
    args = ap.parse_args(argv)

    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    scene = bpy.context.scene
    render_preview.setup_cycles_agx(scene, samples=args.samples, res=args.res)
    scene.cycles.max_bounces = 8
    scene.cycles.transparent_max_bounces = 16
    _enforce_emission_none()

    # Head/helmet assembly center & radius calibrated for sharp studio key/rim separation on dark matte armor
    target = Vector((0.0, -0.052, 1.768))
    rig_col = render_preview.setup_studio_world_and_lights(scene, target, radius=0.38)
    floor = bpy.data.objects.get("_PreviewFloor")
    if floor:
        floor.hide_render = True

    _append_ref_head_meshes(rig_col)
    _enforce_emission_none()

    cam_data = bpy.data.cameras.new("_HeadPreviewCam")
    cam_obj = bpy.data.objects.new("_HeadPreviewCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_data.type = "ORTHO"
    cam_data.clip_start = 0.02
    cam_data.clip_end = 50.0

    # 8 required individual 1024x1024 views
    views = [
        ("front", Vector((0.0, -1.0, 0.02)), Vector((0.0, -0.05, 1.765)), 0.50),
        ("three_quarter", Vector((-0.38, -0.92, 0.07)), Vector((0.0, -0.055, 1.765)), 0.50),
        ("left_profile", Vector((1.0, 0.0, 0.01)), Vector((0.0, -0.055, 1.765)), 0.50),
        ("right_profile", Vector((-1.0, 0.0, 0.01)), Vector((0.0, -0.055, 1.765)), 0.50),
        ("back", Vector((0.0, 1.0, 0.02)), Vector((0.0, -0.04, 1.765)), 0.50),
        ("closeup_front_mask_goggles", Vector((-0.16, -0.98, 0.05)), Vector((0.005, -0.140, 1.785)), 0.33),
        ("closeup_left_canister_rail", Vector((0.76, -0.64, 0.05)), Vector((0.055, -0.095, 1.780)), 0.31),
        ("closeup_back_helmet_balaclava", Vector((0.36, 0.92, 0.06)), Vector((0.0, 0.015, 1.760)), 0.35),
    ]
    filter_set = {v.strip() for v in args.views.split(",")} if args.views else None

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for name, vdir, vtgt, oscale in views:
        if filter_set and name not in filter_set:
            continue
        cam_data.ortho_scale = oscale
        cam_obj.location = vtgt + vdir.normalized() * 1.9
        cam_obj.rotation_euler = (vtgt - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
        out_path = OUT_DIR / f"{name}.png"
        scene.render.filepath = str(out_path)
        tv = time.time()
        bpy.ops.render.render(write_still=True)
        print(f"[render_01] {name}.png rendered in {time.time() - tv:.1f}s -> {out_path}")
    print(f"[render_01] Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
