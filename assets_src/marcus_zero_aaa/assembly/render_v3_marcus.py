#!/usr/bin/env python3
"""Standardized v3.0 Studio Look-Dev + Closeups Renderer for Marcus Zero v5 Pilot (CHAR-01..CHAR-14).

Renders individual 1024x1024 full-res PNGs (NO grids!):
  - v3_front_90mm.png          (AgX - Punchy, LookDev_Relaxed_T)
  - v3_three_quarter_90mm.png  (AgX - Punchy, LookDev_Relaxed_T)
  - v3_back_90mm.png           (AgX - Punchy, LookDev_Relaxed_T)
  - v3_face_105mm.png          (AgX - Punchy, 105mm macro, LookDev_Relaxed_T)
  - v3_neutral_front_90mm.png  (Khronos PBR Neutral, Pose 00 -> exact Gate 7 Three.js parity!)
  - v3_ortho_{front,left,back}.png (Khronos PBR Neutral, transparent bg, LookDev_Relaxed_T)
  - v3_closeup_vest.png
  - v3_closeup_bandage_hand.png
  - v3_closeup_legs_boots.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector

REPO = Path("/home/antigravity/daniyung07/false-positive")
ROOT = REPO / "assets_src" / "marcus_zero_aaa"
RENDERS_DIR = ROOT / "renders"
RENDERS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / "assets_src" / "shared_v3"))

import studio_lookdev_v3 as studio_v3


def main():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    blend_path = ROOT / "dist" / "marcus_zero_export_ao.blend"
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

    print(f"[render-v3] Opening {blend_path} (samples={samples}, res={res}, batch={batch})")
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    arm = bpy.data.objects.get("MARCUS_RIG")
    hero_meshes = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render and not o.get("_fp_studio_v3")]

    studio = studio_v3.setup_studio_v3(hero_meshes, samples=samples, res_x=res, res_y=res, view_transform="AgX", look="AgX - Punchy", exposure=0.0)
    scene = bpy.context.scene
    col = studio["studio_col"]
    rendered = {}

    if batch in ("all", "1"):
        # Beauty Front, 3Q, Face macro & Ortho QA (Relaxed-T matching refs/front.jpg subtle arm drop)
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
        # Back 90mm: rotate cyclorama 180° around Z so curved backdrop sits behind the hero (NEVER behind camera!)
        cyc = studio["cyclorama"]
        orig_rz = cyc.rotation_euler.z
        orig_loc = cyc.location.copy()
        cyc.rotation_euler.z = 3.14159265
        cyc.location.y = 0.0
        # Move key/fill temporarily to illuminate back evenly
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
            cam_b = studio_v3.make_beauty_camera(col, "StudioV3_Cam_Back_Fix", studio["center"], 180.0, studio["height"], lens_mm=90.0, fill_frac=0.80)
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

        # Neutral parity render in canonical Pose 00 (exact bone match & flat neutral D65 studio matching Three.js GLB!)
        orig_cyc_hide = cyc.hide_render
        orig_key_col = tuple(key_o.data.color) if key_o else None
        orig_fill_col = tuple(fill_o.data.color) if fill_o else None
        orig_bg_node = scene.world.node_tree.nodes.get("Background") if scene.world and scene.world.node_tree else None
        orig_bg_col = tuple(orig_bg_node.inputs["Color"].default_value) if orig_bg_node else None
        orig_bg_str = float(orig_bg_node.inputs["Strength"].default_value) if orig_bg_node else None
        orig_use_nodes = scene.world.use_nodes if scene.world else None

        cyc.hide_render = True
        if key_o:
            key_o.data.color = (1.0, 1.0, 1.0)
        if fill_o:
            fill_o.data.color = (1.0, 1.0, 1.0)
        orig_film_t = bool(scene.render.film_transparent)
        orig_color_mode = scene.render.image_settings.color_mode
        scene.render.film_transparent = True
        scene.render.image_settings.color_mode = "RGBA"

        scene.view_settings.view_transform = "Khronos PBR Neutral"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.0
        cam_n = studio_v3.make_beauty_camera(col, "StudioV3_Cam_Neutral_P00", studio["center"], 0.0, studio["height"], lens_mm=90.0, fill_frac=0.80)
        scene.camera = cam_n
        p_n = RENDERS_DIR / "v3_neutral_front_90mm.png"
        scene.render.filepath = str(p_n)
        bpy.ops.render.render(write_still=True)

        # Composite RGBA directly onto exact achromatic #2e2e30 ([46,46,48]) matching threejs_parity_v3.py!
        import numpy as _np
        _im = bpy.data.images.load(str(p_n), check_existing=False)
        _w, _h = _im.size[0], _im.size[1]
        _buf = _np.empty(_w * _h * 4, dtype=_np.float32)
        _im.pixels.foreach_get(_buf)
        _buf = _buf.reshape((_h, _w, 4))
        _a = _buf[..., 3:4]
        _bg = _np.array([46.0 / 255.0, 46.0 / 255.0, 48.0 / 255.0], dtype=_np.float32)
        _buf[..., :3] = _np.clip(_buf[..., :3] * _a + _bg * (1.0 - _a), 0.0, 1.0)
        _buf[..., 3] = 1.0
        _im.pixels.foreach_set(_buf.ravel())
        _im.file_format = "PNG"
        _im.save_render(filepath=str(p_n)) if False else _im.save()
        bpy.data.images.remove(_im)
        rendered["neutral_front"] = str(p_n)

        # Restore cyclorama, film & lighting for AgX closeups
        scene.render.film_transparent = orig_film_t
        scene.render.image_settings.color_mode = orig_color_mode
        cyc.hide_render = orig_cyc_hide
        if key_o and orig_key_col is not None:
            key_o.data.color = orig_key_col
        if fill_o and orig_fill_col is not None:
            fill_o.data.color = orig_fill_col
        if orig_bg_node is not None and orig_bg_col is not None:
            orig_bg_node.inputs["Color"].default_value = orig_bg_col
            orig_bg_node.inputs["Strength"].default_value = orig_bg_str

        # Dedicated full-res closeups (AgX - Punchy, Pose 00)
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Punchy"
        scene.view_settings.exposure = 0.0

        cam_v = studio_v3.make_beauty_camera(col, "StudioV3_Cam_Vest", Vector((0.02, -0.05, 1.32)), -18.0, 0.56, lens_mm=90.0, fill_frac=0.78)
        scene.camera = cam_v
        pv = RENDERS_DIR / "v3_closeup_vest.png"
        scene.render.filepath = str(pv)
        bpy.ops.render.render(write_still=True)
        rendered["closeup_vest"] = str(pv)

        cam_bh = studio_v3.make_beauty_camera(col, "StudioV3_Cam_Bandage", Vector((0.73, 0.0, 1.52)), 10.0, 0.34, lens_mm=90.0, fill_frac=0.74, elev_deg=6.0)
        scene.camera = cam_bh
        pbh = RENDERS_DIR / "v3_closeup_bandage_hand.png"
        scene.render.filepath = str(pbh)
        bpy.ops.render.render(write_still=True)
        rendered["closeup_bandage"] = str(pbh)

        cam_l = studio_v3.make_beauty_camera(col, "StudioV3_Cam_Legs", Vector((0.02, -0.03, 0.54)), -14.0, 1.06, lens_mm=90.0, fill_frac=0.82)
        scene.camera = cam_l
        pl = RENDERS_DIR / "v3_closeup_legs_boots.png"
        scene.render.filepath = str(pl)
        bpy.ops.render.render(write_still=True)
        rendered["closeup_legs_boots"] = str(pl)

    print("[render-v3] DONE:", json.dumps(rendered, indent=2))


if __name__ == "__main__":
    main()
