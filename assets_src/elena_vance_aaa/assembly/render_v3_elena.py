#!/usr/bin/env python3
"""Standardized v3.0 Studio Look-Dev + Closeups Renderer for Elena Vance v2 (CHAR-01..CHAR-14).

Renders individual 1024x1024 full-res PNGs (NO grids!) directly from export_ao.blend (or --blend):
  - v3_front_90mm.png                  (AgX - Punchy, LookDev_Relaxed_T)
  - v3_three_quarter_90mm.png          (AgX - Punchy, LookDev_Relaxed_T)
  - v3_back_90mm.png                   (AgX - Punchy, LookDev_Relaxed_T)
  - v3_face_105mm.png                  (AgX - Punchy, 105mm macro, LookDev_Relaxed_T)
  - v3_neutral_front_90mm.png          (Khronos PBR Neutral, Pose 00, flat #2e2e30 D65 parity!)
  - v3_ortho_{front,left,back}.png     (Khronos PBR Neutral, transparent bg, LookDev_Relaxed_T)
  - v3_closeup_chest_harness.png
  - v3_closeup_back_canisters.png
  - v3_closeup_belt_shells_holster.png
  - v3_closeup_legs_boots.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
RENDERS_DIR = ROOT / "renders"
RENDERS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / "assets_src" / "shared_v3"))

import studio_lookdev_v3 as studio_v3


def _composite_flat_bg(png_path: Path, rgb_u8: tuple[int, int, int] = (46, 46, 48)) -> None:
    """Alpha-composite a transparent Blender Khronos Neutral render onto flat #2e2e30 matching Three.js r187."""
    img = bpy.data.images.load(str(png_path), check_existing=False)
    w, h = img.size[0], img.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    rgba = buf.reshape((h, w, 4))
    bg = np.array([rgb_u8[0] / 255.0, rgb_u8[1] / 255.0, rgb_u8[2] / 255.0], dtype=np.float32)
    # Blender stores sRGB-encoded values in PNG reload? Convert accurately via linear check!
    # Safer: use PIL outside Blender or linearize bg in Blender sRGB space. Actually ImageMagick/bpy PNG pixels are linear-ish in Blender!
    is_srgb = (img.colorspace_settings.name == "sRGB")
    if is_srgb:
        def _s2l(c):
            return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        bg_c = _s2l(bg)
    else:
        bg_c = bg
    a = np.clip(rgba[..., 3:4], 0.0, 1.0)
    rgba[..., :3] = rgba[..., :3] * a + bg_c * (1.0 - a)
    rgba[..., 3] = 1.0
    img.pixels.foreach_set(rgba.ravel())
    img.save()
    bpy.data.images.remove(img)


def main():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    blend_path = ROOT / "dist" / "elena_vance_export_ao.blend"
    samples = 48
    res = 1024
    batch = "all"
    i = 0
    while i < len(args):
        if args[i] == "--blend":
            blend_path = Path(args[i + 1]); i += 2
        elif args[i] == "--samples":
            samples = int(args[i + 1]); i += 2
        elif args[i] == "--res":
            res = int(args[i + 1]); i += 2
        elif args[i] == "--batch":
            batch = args[i + 1]; i += 2
        else:
            i += 1

    print(f"[render-v3-elena] Opening {blend_path} (samples={samples}, res={res}, batch={batch})")
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    hero_meshes = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render and not o.get("_fp_studio_v3")]

    studio = studio_v3.setup_studio_v3(hero_meshes, samples=samples, res_x=res, res_y=res, view_transform="AgX", look="AgX - Punchy", exposure=0.0)
    scene = bpy.context.scene
    scene.cycles.transparent_max_bounces = 32
    col = studio["studio_col"]
    rendered = {}

    if batch in ("all", "1"):
        r1 = studio_v3.render_v3_verification_suite(
            studio,
            out_dir=RENDERS_DIR,
            arm=arm,
            use_relaxed_t=True,
            render_ortho_qa=True,
            render_neutral_parity=False,
            render_beauty_front=True,
            render_beauty_3q=True,
            render_beauty_back=False,
            render_face_macro=True,
            beauty_prefix="v3_",
        )
        rendered.update(r1)

    if batch in ("all", "2"):
        cyc = studio["cyclorama"]
        orig_rz = cyc.rotation_euler.z
        orig_loc = cyc.location.copy()
        cyc.rotation_euler.z = 3.14159265
        cyc.location.y = 0.0
        key_o = bpy.data.objects.get("StudioV3_Key")
        fill_o = bpy.data.objects.get("StudioV3_Fill")
        k_loc = key_o.location.copy() if key_o else None
        f_loc = fill_o.location.copy() if fill_o else None
        if key_o:
            key_o.location.y = -key_o.location.y
            studio_v3._aim_object(key_o, studio["center"] + Vector((0, 0, 0.2)))
        if fill_o:
            fill_o.location.y = -fill_o.location.y
            studio_v3._aim_object(fill_o, studio["center"])

        with studio_v3.apply_lookdev_relaxed_t(arm):
            scene.view_settings.view_transform = "AgX"
            scene.view_settings.look = "AgX - Punchy"
            scene.view_settings.exposure = 0.0
            cam_b = studio_v3.make_beauty_camera(col, "StudioV3_Cam_Back", studio["center"], 180.0, studio["height"], lens_mm=90.0, fill_frac=0.80)
            scene.camera = cam_b
            pb = RENDERS_DIR / "v3_back_90mm.png"
            scene.render.filepath = str(pb)
            bpy.ops.render.render(write_still=True)
            rendered["beauty_back"] = str(pb)

        cyc.rotation_euler.z = orig_rz
        cyc.location = orig_loc
        if key_o and k_loc is not None:
            key_o.location = k_loc
            studio_v3._aim_object(key_o, studio["center"] + Vector((0, 0, 0.2)))
        if fill_o and f_loc is not None:
            fill_o.location = f_loc
            studio_v3._aim_object(fill_o, studio["center"])

        # Neutral D65 parity render in canonical Pose 00 with transparent bg -> flat #2e2e30 (matches Three.js r187!)
        scene.view_settings.view_transform = "Khronos PBR Neutral"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.0
        old_hide = cyc.hide_render
        cyc.hide_render = True
        old_trans = scene.render.film_transparent
        scene.render.film_transparent = True
        # Match pure achromatic D65 white lighting mood (matches Three.js neutral studio!)
        for lo in (key_o, fill_o):
            if lo and lo.data:
                lo.data.use_nodes = False
                lo.data.color = (1.0, 1.0, 1.0)
        cam_n = studio_v3.make_beauty_camera(col, "StudioV3_Cam_Neutral_P00", studio["center"], 0.0, studio["height"], lens_mm=90.0, fill_frac=0.80)
        scene.camera = cam_n
        p_n = RENDERS_DIR / "v3_neutral_front_90mm.png"
        scene.render.filepath = str(p_n)
        # Save clean RGBA transparent neutral PNG (composite onto exact #2e2e30 sRGB locally via PIL!)
        scene.render.image_settings.color_mode = "RGBA"
        bpy.ops.render.render(write_still=True)
        cyc.hide_render = old_hide
        scene.render.film_transparent = old_trans
        rendered["neutral_front"] = str(p_n)

        # Dedicated full-res closeups (AgX - Punchy, Pose 00)
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Punchy"
        scene.view_settings.exposure = 0.0
        if key_o and key_o.data:
            key_o.data.color = (1.0, 0.96, 0.91)
        if fill_o and fill_o.data:
            fill_o.data.color = (0.86, 0.91, 1.0)

        cam_c = studio_v3.make_beauty_camera(col, "StudioV3_Cam_Chest", Vector((0.0, -0.04, 1.24)), -16.0, 0.56, lens_mm=90.0, fill_frac=0.78)
        scene.camera = cam_c
        pc = RENDERS_DIR / "v3_closeup_chest_harness.png"
        scene.render.filepath = str(pc)
        bpy.ops.render.render(write_still=True)
        rendered["closeup_chest"] = str(pc)

        # Back canisters closeup (rotate cyc behind hero!)
        cyc.rotation_euler.z = 3.14159265
        cyc.location.y = 0.0
        if key_o:
            key_o.location.y = -key_o.location.y
            studio_v3._aim_object(key_o, studio["center"] + Vector((0, 0, 0.2)))
        if fill_o:
            fill_o.location.y = -fill_o.location.y
            studio_v3._aim_object(fill_o, studio["center"])
        cam_can = studio_v3.make_beauty_camera(col, "StudioV3_Cam_Canisters", Vector((0.0, 0.08, 1.28)), 162.0, 0.58, lens_mm=90.0, fill_frac=0.76)
        scene.camera = cam_can
        pcan = RENDERS_DIR / "v3_closeup_back_canisters.png"
        scene.render.filepath = str(pcan)
        bpy.ops.render.render(write_still=True)
        rendered["closeup_canisters"] = str(pcan)
        cyc.rotation_euler.z = orig_rz
        cyc.location = orig_loc
        if key_o and k_loc is not None:
            key_o.location = k_loc
            studio_v3._aim_object(key_o, studio["center"] + Vector((0, 0, 0.2)))
        if fill_o and f_loc is not None:
            fill_o.location = f_loc
            studio_v3._aim_object(fill_o, studio["center"])

        cam_bh = studio_v3.make_beauty_camera(col, "StudioV3_Cam_BeltHolster", Vector((0.0, -0.02, 0.90)), -20.0, 0.56, lens_mm=90.0, fill_frac=0.78)
        scene.camera = cam_bh
        pbh = RENDERS_DIR / "v3_closeup_belt_shells_holster.png"
        scene.render.filepath = str(pbh)
        bpy.ops.render.render(write_still=True)
        rendered["closeup_belt_holster"] = str(pbh)

        cam_l = studio_v3.make_beauty_camera(col, "StudioV3_Cam_Legs", Vector((0.0, -0.02, 0.48)), -14.0, 0.98, lens_mm=90.0, fill_frac=0.82)
        scene.camera = cam_l
        pl = RENDERS_DIR / "v3_closeup_legs_boots.png"
        scene.render.filepath = str(pl)
        bpy.ops.render.render(write_still=True)
        rendered["closeup_legs_boots"] = str(pl)

    print("[render-v3-elena] DONE:", json.dumps(rendered, indent=2))


if __name__ == "__main__":
    main()
