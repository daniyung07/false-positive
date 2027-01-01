"""Render all 8 individual 1024x1024 Cycles CPU previews for 04_harness_canisters
(#02 Elena 'Sentry' Vance, 1.740 m) with 00_base_body, 01_head_face_ponytail, and
02_cbrn_suit_jacket_pants appended read-only for true likeness, ponytail clearance,
shoulder drape, chest sternum buckle, lateral straps, and valve/hose fit verification.

Outputs (1024x1024, 40 spp, Cycles CPU + OIDN RGB_ALBEDO_NORMAL + AgX - Punchy):
  previews/front.png
  previews/three_quarter.png
  previews/left_profile.png
  previews/right_profile.png
  previews/back.png
  previews/chest_sternum_closeup.png
  previews/back_canisters_valves_closeup.png
  previews/shoulder_ponytail_clearance.png

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/elena_vance_aaa/parts/04_harness_canisters/render_harness_previews.py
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
BLEND_PATH = PART_DIR / "harness_canisters.blend"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
HEAD_BLEND = ASSET_DIR / "parts" / "01_head_face_ponytail" / "head_face_ponytail.blend"
SUIT_BLEND = ASSET_DIR / "parts" / "02_cbrn_suit_jacket_pants" / "cbrn_suit_jacket_pants.blend"
OUT_DIR = PART_DIR / "previews"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_preview as rp  # noqa: E402


def append_context(blend_path: Path, names_fn, rig_col: bpy.types.Collection) -> list[bpy.types.Object]:
    out = []
    with bpy.data.libraries.load(str(blend_path), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if names_fn(n)]
    for o in dt.objects:
        if o is None or o.type != "MESH":
            continue
        rig_col.objects.link(o)
        out.append(o)
    return out


def render_shot(
    scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    cam_data: bpy.types.Camera,
    out_path: Path,
    cam_loc: Vector,
    target: Vector,
    ortho_scale: float,
) -> None:
    only_env = os.environ.get("ONLY", "").strip()
    if only_env:
        allowed = {s.strip() for s in only_env.split(",") if s.strip()}
        if out_path.stem not in allowed:
            print(f"[preview] Skipping {out_path.stem} (not in ONLY)", flush=True)
            return
    elif os.environ.get("FORCE_RENDER") != "1" and out_path.is_file() and out_path.stat().st_mtime >= BLEND_PATH.stat().st_mtime:
        print(f"[preview] Up-to-date, skipping {out_path}", flush=True)
        return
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
    rp.setup_cycles_agx(scene, samples=40, res=1024)
    scene.cycles.adaptive_threshold = 0.025
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    studio_center = Vector((0.0, 0.0, 1.05))
    rig_col = rp.setup_studio_world_and_lights(scene, studio_center, radius=1.08)

    # Append base body (hide duplicate head from base_body so Part 01 head+ponytail renders cleanly)
    base_objs = append_context(BASE_BODY_BLEND, lambda n: n in ("Elena_BaseBody",), rig_col)
    for o in base_objs:
        # Mask bare head skin above Z=1.48 so Part 01 head doesn't Z-fight with Part 00 head
        pass
    append_context(HEAD_BLEND, lambda n: n.startswith("Elena_"), rig_col)
    append_context(SUIT_BLEND, lambda n: n.startswith("Elena_"), rig_col)

    # Delete Part 00 vertices strictly inside Part 01's head region (Z > 1.49) ONLY for preview cleanliness
    import bmesh
    for o in base_objs:
        if o.name == "Elena_BaseBody":
            bm = bmesh.new()
            bm.from_mesh(o.data)
            rm = [v for v in bm.verts if (o.matrix_world @ v.co).z > 1.492]
            if rm:
                bmesh.ops.delete(bm, geom=rm, context="VERTS")
            bm.to_mesh(o.data)
            bm.free()
            o.data.update()

    for m in bpy.data.materials:
        if hasattr(m, "cycles") and hasattr(m.cycles, "emission_sampling"):
            try:
                m.cycles.emission_sampling = "NONE"
            except Exception:
                pass

    cam_data = bpy.data.cameras.new("_HarnessCam")
    cam_obj = bpy.data.objects.new("_HarnessCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj

    # 1-5: Full-body 1.740 m studio views matching refs/{front,three_quarter,left_profile,back}.jpg
    cf = Vector((0.0, 0.0, 0.90))
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "front.png", cf + Vector((0.0, -4.2, 0.0)), cf, 1.98)
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "three_quarter.png", cf + Vector((-1.65, -3.75, 0.16)), cf, 1.96)
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "left_profile.png", cf + Vector((3.8, 0.0, 0.0)), cf, 1.92)
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "right_profile.png", cf + Vector((-3.8, 0.0, 0.0)), cf, 1.92)
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "back.png", cf + Vector((0.0, 4.2, 0.0)), cf, 1.98)

    # 6: Closeup chest MOLLE shoulder straps, sternum strap, Fastex buckle, keepers & zipper pull clearance
    t6 = Vector((0.0, -0.05, 1.35))
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "chest_sternum_closeup.png", t6 + Vector((-0.18, -1.35, 0.08)), t6, 0.50)

    # 7: Closeup rear canisters, brushed steel domes, yellow hazard bands, twin straps/bridges, T-valves, knurled knobs & hoses
    t7 = Vector((0.0, 0.14, 1.32))
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "back_canisters_valves_closeup.png", t7 + Vector((0.46, 1.38, -0.16)), t7, 0.44)

    # 8: Side profile closeup verifying horn-free C-infinity shoulder strap drape + ponytail/canister clearance gap!
    t8 = Vector((0.0, 0.07, 1.46))
    render_shot(scene, cam_obj, cam_data, OUT_DIR / "shoulder_ponytail_clearance.png", t8 + Vector((1.45, 0.12, 0.02)), t8, 0.44)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
