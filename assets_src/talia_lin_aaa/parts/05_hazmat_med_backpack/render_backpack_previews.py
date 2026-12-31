"""Render 7 individual 1024x1024 Cycles CPU studio previews for 05_hazmat_med_backpack
over 02_tyvek_hazmat_suit (+ 00_base_body) loaded strictly read-only as anatomical context.

Outputs (1024x1024, 48 spp, Cycles CPU + OIDN RGB_ALBEDO_NORMAL + AgX - Punchy,
max_bounces=8, transparent_max_bounces=16, emission_sampling="NONE", #121315 studio):
  1. previews/back.png
  2. previews/left_profile.png
  3. previews/right_profile.png
  4. previews/three_quarter_back_left.png
  5. previews/three_quarter_back_right.png
  6. previews/closeup_lumbar_side.png
  7. previews/closeup_canister_molle.png

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/talia_lin_aaa/parts/05_hazmat_med_backpack/render_backpack_previews.py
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
BLEND_PATH = PART_DIR / "hazmat_med_backpack.blend"
SUIT_BLEND = ASSET_DIR / "parts" / "02_tyvek_hazmat_suit" / "tyvek_hazmat_suit.blend"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
HARNESS_BLEND = ASSET_DIR / "parts" / "04_harness_pelican_belt_pouch" / "harness_pelican_belt_pouch.blend"
OUT_DIR = PART_DIR / "previews"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_preview as rp  # noqa: E402


def append_meshes_readonly(blend_path: Path, rig_col: bpy.types.Collection, prefix: str | None = None) -> list[bpy.types.Object]:
    if not blend_path.exists():
        return []
    appended: list[bpy.types.Object] = []
    with bpy.data.libraries.load(str(blend_path), link=False) as (df, dt):
        if prefix:
            dt.objects = [n for n in df.objects if n.startswith(prefix)]
        else:
            dt.objects = [n for n in df.objects]
    for o in dt.objects:
        if o is None or o.type != "MESH":
            continue
        rig_col.objects.link(o)
        appended.append(o)
    return appended


def _ensure_emission_none() -> None:
    for mat in bpy.data.materials:
        if hasattr(mat, "cycles") and hasattr(mat.cycles, "emission_sampling"):
            try:
                mat.cycles.emission_sampling = "NONE"
            except Exception:
                pass


def render_shot(
    scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    cam_data: bpy.types.Camera,
    out_path: Path,
    cam_loc: Vector,
    target: Vector,
    ortho_scale: float | None = None,
    lens_mm: float = 65.0,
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
    samples = 48
    if "--samples" in sys.argv:
        idx = sys.argv.index("--samples")
        samples = int(sys.argv[idx + 1])
    rp.setup_cycles_agx(scene, samples=samples, res=1024)
    _ensure_emission_none()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Studio lights centered on pack + upper torso so stone-grey Cordura, olive MOLLE & matte-black buckles all model richly
    studio_center = Vector((0.0, 0.14, 1.15))
    rig_col = rp.setup_studio_world_and_lights(scene, studio_center, radius=0.62)

    # Keep suit & base body strictly in _PreviewRig (read-only context, never saved back)
    append_meshes_readonly(SUIT_BLEND, rig_col, prefix="Talia_TyvekSuit_")
    append_meshes_readonly(BASE_BODY_BLEND, rig_col, prefix="Talia_BaseBody")
    if "--with-harness" in sys.argv and HARNESS_BLEND.exists():
        append_meshes_readonly(HARNESS_BLEND, rig_col)
    _ensure_emission_none()

    cam_data = bpy.data.cameras.new("_PackCam")
    cam_obj = bpy.data.objects.new("_PackCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj

    only_views = None
    if "--views" in sys.argv:
        idx = sys.argv.index("--views")
        only_views = {v.strip() for v in sys.argv[idx + 1].split(",") if v.strip()}

    def want(name: str) -> bool:
        return only_views is None or name in only_views

    # 1. Orthographic BACK (matches refs/back.jpg framing on upper body & hips)
    tgt_back = Vector((0.0, 0.12, 1.14))
    if want("back"):
        render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "back.png",
            cam_loc=tgt_back + Vector((0.0, 2.8, 0.0)),
            target=tgt_back,
            ortho_scale=0.92,
        )

    # 2. Orthographic LEFT profile (looking AT Character LEFT +X, matches refs/left_profile.jpg)
    tgt_prof = Vector((0.0, 0.11, 1.15))
    if want("left_profile"):
        render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "left_profile.png",
            cam_loc=tgt_prof + Vector((2.6, 0.0, 0.0)),
            target=tgt_prof,
            ortho_scale=0.80,
        )

    # 3. Orthographic RIGHT profile (looking AT Character RIGHT -X, symmetry check)
    if want("right_profile"):
        render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "right_profile.png",
            cam_loc=tgt_prof + Vector((-2.6, 0.0, 0.0)),
            target=tgt_prof,
            ortho_scale=0.80,
        )

    # 4. 3/4 Back-Left (Character LEFT +X side visible, slightly elevated)
    tgt_34 = Vector((0.0, 0.17, 1.16))
    if want("three_quarter_back_left"):
        render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "three_quarter_back_left.png",
            cam_loc=tgt_34 + Vector((0.92, 1.18, 0.24)),
            target=tgt_34,
            ortho_scale=None,
            lens_mm=70.0,
        )

    # 5. 3/4 Back-Right (Character RIGHT -X side visible, slightly elevated)
    if want("three_quarter_back_right"):
        render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "three_quarter_back_right.png",
            cam_loc=tgt_34 + Vector((-0.92, 1.18, 0.24)),
            target=tgt_34,
            ortho_scale=None,
            lens_mm=70.0,
        )

    # 6. Lumbar / Side-Clearance Closeup (pure side grazing shot inspecting back-panel vs Tyvek spine curve)
    tgt_lumbar = Vector((0.0, 0.10, 1.13))
    if want("closeup_lumbar_side"):
        render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "closeup_lumbar_side.png",
            cam_loc=tgt_lumbar + Vector((1.65, -0.10, 0.0)),
            target=tgt_lumbar,
            ortho_scale=0.52,
        )

    # 7. Canister & MOLLE Closeup (tight 3/4 rear-left macro on MOLLE, bar-tacks, buckles, zippers, Velcro & canister)
    tgt_macro = Vector((0.06, 0.22, 1.13))
    if want("closeup_canister_molle"):
        render_shot(
            scene, cam_obj, cam_data, OUT_DIR / "closeup_canister_molle.png",
            cam_loc=tgt_macro + Vector((0.46, 0.62, 0.14)),
            target=tgt_macro,
            ortho_scale=None,
            lens_mm=80.0,
        )


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
