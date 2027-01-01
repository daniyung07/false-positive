#!/usr/bin/env python3
"""Render all 7 individual full-resolution Cycles CPU preview PNGs for
Character #02 Elena 'Sentry' Vance — Wave 2B Part 06 (06_kneepads_boots).

Views rendered cleanly (one file per view, NO grids/contact sheets):
  - previews/front.png
  - previews/left_profile.png
  - previews/back.png
  - previews/kneepad_front_closeup.png
  - previews/kneepad_back_straps_closeup.png
  - previews/boot_3quarter_closeup.png
  - previews/boot_sole_bottom.png  (floor hidden for unobstructed tread view)

Loads 06_kneepads_boots/kneepads_boots.blend overlaid on read-only 00_base_body
+ 02_cbrn_suit_jacket_pants so cuff-tuck, yellow knee arcs, straps, and zero-heel
ground contact at Z=0.000 m are inspected in exact assembled context!

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/elena_vance_aaa/parts/06_kneepads_boots/render_previews.py -- \
      [--res 768] [--samples 40]
"""

from __future__ import annotations

import argparse
import math
import os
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

PART_BLEND = PART_DIR / "kneepads_boots.blend"
BASE_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
SUIT_BLEND = ASSET_DIR / "parts" / "02_cbrn_suit_jacket_pants" / "cbrn_suit_jacket_pants.blend"
OUT_DIR = PART_DIR / "previews"


def _append_collection(blend_path: Path, col_name: str) -> list[bpy.types.Object]:
    with bpy.data.libraries.load(str(blend_path), link=False) as (data_from, data_to):
        if col_name in data_from.collections:
            data_to.collections = [col_name]
        else:
            raise RuntimeError(f"Collection {col_name} missing in {blend_path}")
    added: list[bpy.types.Object] = []
    for c in data_to.collections:
        if c is not None:
            bpy.context.scene.collection.children.link(c)
            added.extend([o for o in c.objects if o.type == "MESH"])
    return added


def _append_base_body() -> list[bpy.types.Object]:
    with bpy.data.libraries.load(str(BASE_BLEND), link=False) as (data_from, data_to):
        targets = [n for n in data_from.objects if n == "Elena_BaseBody"]
        data_to.objects = targets
    col = bpy.data.collections.new("_RefBaseBody")
    bpy.context.scene.collection.children.link(col)
    added = []
    for o in data_to.objects:
        if o is not None:
            col.objects.link(o)
            added.append(o)
    return added


def _make_cam(name: str, loc: Vector, target: Vector, lens_mm: float = 55.0, ortho_scale: float | None = None) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new(name)
    if ortho_scale is not None:
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = ortho_scale
    else:
        cam_data.type = "PERSP"
        cam_data.lens = lens_mm
    cam_data.clip_start = 0.01
    cam_data.clip_end = 50.0
    cam_obj = bpy.data.objects.new(name, cam_data)
    cam_obj.location = loc
    direction = (target - loc).normalized()
    up_axis = "Y" if abs(direction.z) < 0.99 else "Z"
    # When looking straight up at sole (+Z), keep heel toward +Y and toes toward -Y!
    if direction.z > 0.98:
        cam_obj.rotation_euler = (math.pi, 0.0, 0.0)
    else:
        cam_obj.rotation_euler = direction.to_track_quat("-Z", up_axis).to_euler()
    bpy.context.scene.collection.objects.link(cam_obj)
    return cam_obj


def _add_under_light(rig_col: bpy.types.Collection, loc: Vector, target: Vector, energy: float, size: float) -> bpy.types.Object:
    ldata = bpy.data.lights.new("_SoleFill", type="AREA")
    ldata.energy = energy
    ldata.color = (0.98, 0.97, 0.94)
    ldata.shape = "RECTANGLE"
    ldata.size = size
    ldata.size_y = size
    lobj = bpy.data.objects.new("_SoleFill", ldata)
    lobj.location = loc
    lobj.rotation_euler = (target - loc).normalized().to_track_quat("-Z", "Y").to_euler()
    rig_col.objects.link(lobj)
    return lobj


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--res", type=int, default=896)
    p.add_argument("--samples", type=int, default=44)
    return p.parse_args(argv)


def main() -> None:
    args = _parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Start clean scene & append Part 06 + read-only 00 + 02 context
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    rp.setup_cycles_agx(scene, samples=args.samples, res=args.res)

    _append_base_body()
    _append_collection(SUIT_BLEND, "PART_CBRN_SUIT_JACKET_PANTS")
    _append_collection(PART_BLEND, "PART_KNEEPADS_BOOTS")

    # Studio lighting centered on lower body / legs (Z = 0.34 m)
    rig_target = Vector((0.0, 0.0, 0.34))
    rig_col = rp.setup_studio_world_and_lights(scene, target=rig_target, radius=0.68)
    floor_obj = bpy.data.objects.get("_PreviewFloor")

    # Add dedicated gentle cool-warm rim/front fill so weathered olive-slate & dark Vibram lugs read clearly!
    def _add_extra(name: str, loc: Vector, tgt: Vector, energy: float, col_rgb: tuple[float, float, float], size: float) -> None:
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.color = col_rgb
        ld.shape = "RECTANGLE"
        ld.size = size
        ld.size_y = size
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = (tgt - loc).normalized().to_track_quat("-Z", "Y").to_euler()
        rig_col.objects.link(lo)

    _add_extra("_LowFrontBounce", Vector((0.0, -1.65, 0.14)), Vector((0.0, 0.0, 0.22)), 24.0, (0.95, 0.96, 1.0), 1.4)
    _add_extra("_RearRimRight", Vector((-1.15, 1.25, 0.72)), Vector((0.0, 0.0, 0.42)), 38.0, (0.94, 0.97, 1.0), 1.0)
    _add_extra("_RearRimLeft", Vector((1.25, 1.15, 0.65)), Vector((0.0, 0.0, 0.38)), 42.0, (1.0, 0.97, 0.92), 1.0)

    # 7 Individual Full-Resolution Proof Views
    views = [
        ("front", Vector((0.0, -1.48, 0.35)), Vector((0.0, 0.0, 0.34)), 58.0, None, True),
        ("left_profile", Vector((1.48, -0.02, 0.35)), Vector((0.12, -0.01, 0.34)), 58.0, None, True),
        ("back", Vector((0.0, 1.48, 0.35)), Vector((0.0, 0.0, 0.34)), 58.0, None, True),
        ("kneepad_front_closeup", Vector((0.36, -0.56, 0.565)), Vector((0.122, -0.035, 0.545)), 68.0, None, True),
        ("kneepad_back_straps_closeup", Vector((0.38, 0.54, 0.565)), Vector((0.122, 0.020, 0.545)), 68.0, None, True),
        ("boot_3quarter_closeup", Vector((0.50, -0.46, 0.165)), Vector((0.145, -0.060, 0.105)), 62.0, None, True),
        ("boot_sole_bottom", Vector((0.155, -0.065, -0.48)), Vector((0.155, -0.065, 0.010)), 52.0, 0.30, False),
    ]

    for vname, loc, tgt, lens_mm, ortho_s, show_floor in views:
        if floor_obj is not None:
            floor_obj.hide_render = not show_floor
        under_l = None
        if not show_floor:
            under_l = _add_under_light(rig_col, Vector((0.28, -0.22, -0.55)), Vector((0.155, -0.065, 0.005)), 18.0, 0.55)
        cam = _make_cam(f"_Cam_{vname}", loc, tgt, lens_mm=lens_mm, ortho_scale=ortho_s)
        scene.camera = cam
        out_path = OUT_DIR / f"{vname}.png"
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        print(f"[render_previews] Rendered {out_path}")
        bpy.data.objects.remove(cam, do_unlink=True)
        if under_l is not None:
            bpy.data.objects.remove(under_l, do_unlink=True)

    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
