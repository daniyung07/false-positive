"""Render all 9 standardized Cycles CPU previews for PART_PLATE_CARRIER_VEST with base_body context.

Views:
  front.png, three_quarter.png, left.png, right.png, back.png,
  closeup_chest_admin_ptt.png, closeup_mags.png, closeup_back_pack.png, closeup_radio_antenna.png
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
BLEND_PATH = PART_DIR / "plate_carrier_vest.blend"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUT_DIR = PART_DIR / "previews"

sys.path.insert(0, str(SCRIPTS_DIR))
import render_preview as rp  # noqa: E402


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    scene = bpy.context.scene
    rp.setup_cycles_agx(scene, samples=18, res=768)
    scene.cycles.adaptive_threshold = 0.03

    focus_objs = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    center, size, radius = rp.compute_bounds(focus_objs)
    rig_col = rp.setup_studio_world_and_lights(scene, center, radius)

    # Boost key/fill/rim gently so dark navy 1000D Cordura basketweave & black hardware read crisply
    for name, mult in (("_KeyLight", 1.25), ("_FillLight", 1.35), ("_RimLight", 1.30), ("_BackFill", 1.35)):
        lo = bpy.data.objects.get(name)
        if lo and lo.type == "LIGHT":
            lo.data.energy *= mult

    # Overlay neutral charcoal-grey base_body for authentic torso/arm/neck clearance & fit reading
    if BASE_BODY_BLEND.exists():
        rp.append_base_body(BASE_BODY_BLEND, rig_col)

    cam_data = bpy.data.cameras.new("_VestCam")
    cam_obj = bpy.data.objects.new("_VestCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_data.clip_start = 0.02
    cam_data.clip_end = 50.0

    # Framing center slightly shifted to torso/vest span (Z=1.35, includes whip antenna tip Z=1.635)
    torso_center = Vector((0.0, 0.0, 1.355))

    # (filename, cam_type, ortho_scale_or_lens, dist, target, dir_vec, samples)
    shots = [
        ("front.png", "ORTHO", 0.72, 2.2, torso_center, Vector((0.0, -1.0, 0.0)), 18),
        ("back.png", "ORTHO", 0.72, 2.2, torso_center, Vector((0.0, 1.0, 0.0)), 18),
        ("left.png", "ORTHO", 0.72, 2.2, torso_center, Vector((1.0, 0.0, 0.0)), 18),
        ("right.png", "ORTHO", 0.72, 2.2, torso_center, Vector((-1.0, 0.0, 0.0)), 18),
        ("three_quarter.png", "PERSP", 52.0, 1.12, torso_center, Vector((-0.44, -0.89, 0.07)).normalized(), 20),
        ("closeup_chest_admin_ptt.png", "PERSP", 55.0, 0.56, Vector((0.005, -0.145, 1.430)), Vector((-0.14, -0.98, 0.10)).normalized(), 24),
        ("closeup_mags.png", "PERSP", 55.0, 0.60, Vector((0.00, -0.165, 1.245)), Vector((-0.26, -0.95, 0.17)).normalized(), 24),
        ("closeup_back_pack.png", "PERSP", 50.0, 0.78, Vector((0.00, 0.185, 1.325)), Vector((0.28, 0.94, 0.16)).normalized(), 24),
        ("closeup_radio_antenna.png", "PERSP", 55.0, 0.66, Vector((0.165, -0.025, 1.385)), Vector((0.80, -0.58, 0.16)).normalized(), 24),
    ]

    # Optional --views filter after '--'
    only_views = None
    if "--views" in sys.argv:
        vi = sys.argv.index("--views")
        if vi + 1 < len(sys.argv):
            only_views = {v.strip() for v in sys.argv[vi + 1].split(",") if v.strip()}

    # Hide floor in close-ups/ortho so background stays pure #121315 charcoal like refs
    floor = bpy.data.objects.get("_PreviewFloor")
    if floor:
        floor.hide_render = True

    for fname, ctype, val, dist, tgt, dvec, spp in shots:
        stem = fname.replace(".png", "")
        if only_views and fname not in only_views and stem not in only_views:
            continue
        cam_data.type = ctype
        if ctype == "ORTHO":
            cam_data.ortho_scale = val
        else:
            cam_data.lens = val
            cam_data.sensor_width = 36.0
        cam_obj.location = tgt + dvec * dist
        cam_obj.rotation_euler = (tgt - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
        scene.cycles.samples = spp
        out_p = OUT_DIR / fname
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        print(f"[render_vest_previews] Rendered {out_p}")


if __name__ == "__main__":
    main()
