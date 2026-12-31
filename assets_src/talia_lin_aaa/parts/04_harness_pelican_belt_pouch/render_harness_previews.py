"""Render 8 individual 1024x1024 Cycles CPU studio previews for 04_harness_pelican_belt_pouch
over 02_tyvek_hazmat_suit (+ 00_base_body head/hands context read-only) for exact fit,
asymmetry, shoulder-drape, buckle, pouch & Pelican case verification.

Outputs (1024x1024, 48 spp, Cycles CPU + OIDN RGB_ALBEDO_NORMAL + AgX - Punchy,
max_bounces=8, transparent_max_bounces=16, emission_sampling="NONE", #121315 studio):
  previews/front.png
  previews/three_quarter.png
  previews/left_profile.png
  previews/right_profile.png
  previews/back.png
  previews/closeup_shoulder_sternum.png
  previews/closeup_left_belt_pouch.png
  previews/closeup_right_pelican_case.png

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/talia_lin_aaa/parts/04_harness_pelican_belt_pouch/render_harness_previews.py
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
BLEND_PATH = PART_DIR / "harness_pelican_belt_pouch.blend"
SUIT_BLEND = ASSET_DIR / "parts" / "02_tyvek_hazmat_suit" / "tyvek_hazmat_suit.blend"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUT_DIR = PART_DIR / "previews"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_preview as rp  # noqa: E402


def _enforce_emission_none(scene: bpy.types.Scene) -> None:
    for mat in bpy.data.materials:
        if hasattr(mat, "cycles") and hasattr(mat.cycles, "emission_sampling"):
            try:
                mat.cycles.emission_sampling = "NONE"
            except Exception:
                pass
    if hasattr(scene.cycles, "emission_sampling"):
        try:
            scene.cycles.emission_sampling = "NONE"
        except Exception:
            pass


def _append_collection_readonly(blend_path: Path, col_name: str, rig_col: bpy.types.Collection) -> list[bpy.types.Object]:
    out = []
    if not blend_path.exists():
        print(f"[preview] WARN: missing context blend {blend_path}", flush=True)
        return out
    with bpy.data.libraries.load(str(blend_path), link=False) as (df, dt):
        if col_name in df.collections:
            dt.collections = [col_name]
    for col in dt.collections:
        if col is None:
            continue
        for o in list(col.objects):
            if o is not None and o.type == "MESH":
                rig_col.objects.link(o)
                out.append(o)
    return out


def _append_named_objects(blend_path: Path, names: tuple[str, ...], rig_col: bpy.types.Collection) -> list[bpy.types.Object]:
    out = []
    if not blend_path.exists():
        return out
    with bpy.data.libraries.load(str(blend_path), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if n in names]
    for o in dt.objects:
        if o is not None and o.type == "MESH":
            rig_col.objects.link(o)
            out.append(o)
    return out


def _set_dark_studio_bg(scene: bpy.types.Scene) -> None:
    """Ensure camera rays hit neutral dark charcoal #121315 (after AgX - Punchy)."""
    world = scene.world
    if world is None or world.node_tree is None:
        return
    nt = world.node_tree
    for n in nt.nodes:
        if n.type == "BACKGROUND":
            # Distinguish camera bg (strength 1.0) vs lighting bg (1.08)
            if abs(n.inputs["Strength"].default_value - 1.0) < 0.02:
                # #121315 after AgX - Punchy maps closely from ~#262729 linear-adjusted camera bg
                n.inputs["Color"].default_value = (*rp._hex_to_linear("#262729"), 1.0)
                n.inputs["Strength"].default_value = 1.0
            else:
                # Slightly cooler-brighter ambient bounce so matte-black Pelican ribs & dark hardware stay crisp
                n.inputs["Color"].default_value = (*rp._hex_to_linear("#272A30"), 1.0)
                n.inputs["Strength"].default_value = 1.25


def _render_shot(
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
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    scene = bpy.context.scene
    rp.setup_cycles_agx(scene, samples=36, res=1024)
    _enforce_emission_none(scene)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    studio_center = Vector((0.0, 0.0, 0.94))
    rig_col = rp.setup_studio_world_and_lights(scene, studio_center, radius=0.92)
    _set_dark_studio_bg(scene)
    # Slightly lift fill/rim so matte-black Pelican ribs & buckle bevels separate cleanly against #121315
    for o in rig_col.objects:
        if o.type == "LIGHT":
            if o.name == "_FillLight":
                o.data.energy *= 1.32
            elif o.name == "_RimLight":
                o.data.energy *= 1.28
            elif o.name == "_BackFill":
                o.data.energy *= 1.35

    # Read-only context: full 02_tyvek_hazmat_suit + 00_base_body anatomical mesh
    _append_collection_readonly(SUIT_BLEND, "PART_TYVEK_HAZMAT_SUIT", rig_col)
    _append_named_objects(BASE_BODY_BLEND, ("Talia_BaseBody", "Talia_Eyes"), rig_col)
    _enforce_emission_none(scene)

    cam_data = bpy.data.cameras.new("_HarnessCam")
    cam_obj = bpy.data.objects.new("_HarnessCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj

    # Parse optional --shots filter after '--'
    requested = None
    if "--" in sys.argv:
        args = sys.argv[sys.argv.index("--") + 1 :]
        if "--shots" in args:
            si = args.index("--shots")
            if si + 1 < len(args):
                requested = {s.strip() for s in args[si + 1].split(",") if s.strip()}

    def want(tag: str) -> bool:
        return requested is None or tag in requested

    # 1-5: Full-body T-pose studio views matching refs/{front,three_quarter,left_profile,back}.jpg
    c_full = Vector((0.0, 0.0, 0.96))
    if want("front"):
        _render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "front.png",
            cam_loc=c_full + Vector((0.0, -3.6, 0.0)),
            target=c_full,
            ortho_scale=1.52,
        )
    if want("three_quarter"):
        _render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "three_quarter.png",
            cam_loc=c_full + Vector((-1.52, -3.28, 0.14)),
            target=c_full,
            ortho_scale=1.48,
        )
    if want("left_profile"):
        _render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "left_profile.png",
            cam_loc=c_full + Vector((3.2, 0.0, 0.0)),
            target=c_full,
            ortho_scale=1.32,
        )
    if want("right_profile"):
        _render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "right_profile.png",
            cam_loc=c_full + Vector((-3.2, 0.0, 0.0)),
            target=c_full,
            ortho_scale=1.32,
        )
    if want("back"):
        _render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "back.png",
            cam_loc=c_full + Vector((0.0, 3.6, 0.0)),
            target=c_full,
            ortho_scale=1.52,
        )

    # 6: Macro closeup of shoulder-arc drape, upper D-rings/loops, sternum buckle & diagonal tri-glide
    tgt_sh = Vector((0.0, -0.04, 1.28))
    if want("closeup_shoulder_sternum"):
        _render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "closeup_shoulder_sternum.png",
            cam_loc=tgt_sh + Vector((-0.24, -1.10, 0.22)),
            target=tgt_sh,
            ortho_scale=0.52,
        )

    # 7: Macro closeup of LEFT (+X) waist belt, MOLLE rungs, dead-center Fastex buckle & olive flap-top pouch
    tgt_pouch = Vector((0.14, -0.02, 0.91))
    if want("closeup_left_belt_pouch"):
        _render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "closeup_left_belt_pouch.png",
            cam_loc=tgt_pouch + Vector((0.68, -0.78, 0.16)),
            target=tgt_pouch,
            ortho_scale=0.42,
        )

    # 8: Macro closeup of RIGHT (-X) ribbed matte-black Pelican biocontainment case, latches, handle, valve & swivel clip
    tgt_pel = Vector((-0.25, -0.01, 0.77))
    if want("closeup_right_pelican_case"):
        _render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "closeup_right_pelican_case.png",
            cam_loc=tgt_pel + Vector((-0.78, -0.68, 0.24)),
            target=tgt_pel,
            ortho_scale=0.46,
        )


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
