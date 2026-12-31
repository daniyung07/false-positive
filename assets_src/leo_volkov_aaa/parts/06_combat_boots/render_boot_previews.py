#!/usr/bin/env python3
"""Render all 8 individual full-resolution Cycles CPU / OIDN / AgX - Punchy previews
for #03 Leo 'Ghost' Volkov 06_combat_boots.

Exact required preview filenames:
  front.png, three_quarter.png, left.png, right.png, back.png,
  closeup_boot_side.png, closeup_boot_front_laces.png, closeup_sole_bottom.png

Studio calibration matches assets_src/leo_volkov_aaa/scripts/render_preview.py:
  - Camera-ray dark charcoal backdrop, split lighting world so dark charcoal-olive leather
    and weathered ochre trail dust read cleanly without washout or crushed blacks
  - Subtle matte floor at Z=0 (sheen=0.0) for grounded contact shadows
  - Cycles CPU, OIDN (RGB_ALBEDO_NORMAL), max_bounces=8, transparent_max_bounces=16,
    emission_sampling='NONE', AgX - Punchy
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
BLEND_PATH = PART_DIR / "combat_boots.blend"
META_PATH = PART_DIR / "metadata.json"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUT_DIR = PART_DIR / "previews"


def _hex_to_lin(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals)


def setup_scene(scene: bpy.types.Scene, samples: int = 40) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 8
    scene.cycles.transparent_max_bounces = 16
    if hasattr(scene.cycles, "emission_sampling"):
        scene.cycles.emission_sampling = "NONE"
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except TypeError:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0


def add_area(col, name, loc: Vector, target: Vector, energy: float, color, sx: float, sy: float):
    ld = bpy.data.lights.new(name, type="AREA")
    ld.energy = energy
    ld.color = color
    ld.shape = "RECTANGLE"
    ld.size = sx
    ld.size_y = sy
    lo = bpy.data.objects.new(name, ld)
    lo.location = loc
    lo.rotation_euler = (target - loc).normalized().to_track_quat("-Z", "Y").to_euler()
    col.objects.link(lo)
    return lo


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true", help="Fast draft (576/28)")
    ap.add_argument("--final", action="store_true", help="Final review (768/40)")
    ap.add_argument("--samples", type=int, default=None)
    ap.add_argument("--only", default=None, help="Comma-separated shot names without .png")
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    is_draft = bool(args.draft and not args.final)
    samples = args.samples if args.samples is not None else (28 if is_draft else 40)
    sq_res = 576 if is_draft else 768
    cl_w, cl_h = (768, 576) if is_draft else (960, 768)
    only = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    scene = bpy.context.scene
    setup_scene(scene, samples=samples)

    meta = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}
    l_bounds = meta.get("foot_bounds", {}).get("left", {})
    l_min = Vector(l_bounds.get("min_m", [0.10, -0.22, 0.0]))
    l_max = Vector(l_bounds.get("max_m", [0.24, 0.11, 0.25]))
    left_mid = (l_min + l_max) * 0.5
    center_pair = Vector((0.0, left_mid.y, left_mid.z))

    # Split camera ray from lighting ray so dark charcoal-olive leather & dusty toe pop cleanly
    world = bpy.data.worlds.new("_BootWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    lp = nt.nodes.new("ShaderNodeLightPath")
    bg_lit = nt.nodes.new("ShaderNodeBackground")
    bg_lit.inputs["Color"].default_value = (*_hex_to_lin("#1E2024"), 1.0)
    bg_lit.inputs["Strength"].default_value = 1.25
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (*_hex_to_lin("#1E1F22"), 1.0)
    bg_cam.inputs["Strength"].default_value = 1.0
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix_sh.inputs["Fac"])
    nt.links.new(bg_lit.outputs["Background"], mix_sh.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix_sh.inputs[2])
    wout = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(mix_sh.outputs["Shader"], wout.inputs["Surface"])

    rig = bpy.data.collections.new("_PreviewRig")
    scene.collection.children.link(rig)

    bpy.ops.mesh.primitive_circle_add(vertices=64, radius=8.0, fill_type="NGON", location=(0.0, left_mid.y, 0.0))
    floor = bpy.context.active_object
    floor.name = "_BootFloor"
    for c in list(floor.users_collection):
        c.objects.unlink(floor)
    rig.objects.link(floor)
    fmat = bpy.data.materials.new("_BootFloorMat")
    fnt = fmat.node_tree
    fnt.nodes.clear()
    fout = fnt.nodes.new("ShaderNodeOutputMaterial")
    fbsdf = fnt.nodes.new("ShaderNodeBsdfPrincipled")
    fbsdf.inputs["Base Color"].default_value = (*_hex_to_lin("#18191C"), 1.0)
    fbsdf.inputs["Roughness"].default_value = 0.90
    if "Sheen Weight" in fbsdf.inputs:
        fbsdf.inputs["Sheen Weight"].default_value = 0.0
    ftc = fnt.nodes.new("ShaderNodeTexCoord")
    flen = fnt.nodes.new("ShaderNodeVectorMath")
    flen.operation = "LENGTH"
    fmr = fnt.nodes.new("ShaderNodeMapRange")
    fmr.inputs["From Min"].default_value = 0.55
    fmr.inputs["From Max"].default_value = 2.80
    fmr.inputs["To Min"].default_value = 1.0
    fmr.inputs["To Max"].default_value = 0.0
    fmr.clamp = True
    fnt.links.new(ftc.outputs["Object"], flen.inputs[0])
    fnt.links.new(flen.outputs["Value"], fmr.inputs["Value"])
    fnt.links.new(fmr.outputs["Result"], fbsdf.inputs["Alpha"])
    fnt.links.new(fbsdf.outputs["BSDF"], fout.inputs["Surface"])
    floor.data.materials.append(fmat)

    # Neutral matte clay Leo legs for shaft fit & collar clearance context
    bb_objs = []
    if BASE_BODY_BLEND.exists():
        with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (df, dt):
            dt.objects = ["Leo_BaseBody"] if "Leo_BaseBody" in df.objects else []
        gmat = bpy.data.materials.new("_ClayLegsMat")
        gbsdf = gmat.node_tree.nodes.get("Principled BSDF")
        gbsdf.inputs["Base Color"].default_value = (0.14, 0.145, 0.155, 1.0)
        gbsdf.inputs["Roughness"].default_value = 0.82
        if "Sheen Weight" in gbsdf.inputs:
            gbsdf.inputs["Sheen Weight"].default_value = 0.0
        for o in dt.objects:
            if o:
                rig.objects.link(o)
                o.data.materials.clear()
                o.data.materials.append(gmat)
                bb_objs.append(o)

    # Balanced cinema studio lighting tuned for dark charcoal-olive leather & dusty toe caps
    add_area(rig, "_Key", center_pair + Vector((-1.10, -1.24, 0.86)), center_pair, 44.0, (1.0, 0.97, 0.92), 1.00, 1.15)
    add_area(rig, "_Fill", center_pair + Vector((1.28, -0.90, 0.48)), center_pair, 22.0, (0.88, 0.92, 1.0), 1.40, 1.30)
    add_area(rig, "_Rim", center_pair + Vector((0.58, 1.18, 0.78)), center_pair, 48.0, (0.95, 0.97, 1.0), 1.05, 0.90)
    add_area(rig, "_LowBounce", center_pair + Vector((0.0, -1.00, 0.03)), center_pair + Vector((0.0, 0.0, 0.09)), 6.5, (0.96, 0.95, 0.98), 1.20, 0.38)
    add_area(rig, "_BackLow", center_pair + Vector((-0.82, 1.12, 0.36)), center_pair, 20.0, (0.96, 0.96, 1.0), 1.05, 0.95)

    # Dedicated raking underside lights (enabled only on outsole bottom shot)
    under_tgt = Vector((left_mid.x, left_mid.y, 0.0))
    under_key = add_area(rig, "_UnderKey", under_tgt + Vector((0.38, -0.30, -0.36)), under_tgt, 24.0, (1.0, 0.97, 0.92), 0.50, 0.54)
    under_fill = add_area(rig, "_UnderFill", under_tgt + Vector((-0.28, 0.26, -0.46)), under_tgt, 10.0, (0.88, 0.93, 1.0), 0.60, 0.60)
    under_key.hide_render = True
    under_fill.hide_render = True

    cam_d = bpy.data.cameras.new("_BootCam")
    cam_d.clip_start = 0.01
    cam_d.clip_end = 80.0
    cam = bpy.data.objects.new("_BootCam", cam_d)
    rig.objects.link(cam)
    scene.camera = cam

    def render_shot(
        fname: str,
        pos: Vector,
        tgt: Vector,
        res_x: int,
        res_y: int,
        lens: float = 54.0,
        ortho_scale: float | None = None,
        up_axis: str = "Y",
    ):
        stem = fname.replace(".png", "")
        if only is not None and stem not in only and fname not in only:
            return
        scene.render.resolution_x = res_x
        scene.render.resolution_y = res_y
        if ortho_scale is not None:
            cam_d.type = "ORTHO"
            cam_d.ortho_scale = ortho_scale
        else:
            cam_d.type = "PERSP"
            cam_d.lens = lens
            cam_d.sensor_width = 36.0
        cam.location = pos
        cam.rotation_euler = (tgt - pos).normalized().to_track_quat("-Z", up_axis).to_euler()
        out = OUT_DIR / fname
        scene.render.filepath = str(out)
        bpy.ops.render.render(write_still=True)
        print(f"[render_boot_previews] Wrote {out}")

    # 5 turnaround shots (clean 85mm tele-portrait perspective matching refs)
    tgt_pair = Vector((0.0, left_mid.y + 0.006, left_mid.z + 0.008))
    render_shot("front.png", tgt_pair + Vector((0.0, -1.56, 0.09)), tgt_pair, sq_res, sq_res, lens=85.0)
    render_shot("three_quarter.png", tgt_pair + Vector((-0.68, -1.42, 0.17)), tgt_pair, sq_res, sq_res, lens=85.0)
    render_shot("left.png", tgt_pair + Vector((1.52, 0.0, 0.07)), tgt_pair, sq_res, sq_res, lens=85.0)
    render_shot("right.png", tgt_pair + Vector((-1.52, 0.0, 0.07)), tgt_pair, sq_res, sq_res, lens=85.0)
    render_shot("back.png", tgt_pair + Vector((0.0, 1.56, 0.09)), tgt_pair, sq_res, sq_res, lens=85.0)

    # Closeup 1: Left boot lateral profile (+X side) showing dusty toe cap, derby seam, heel counter & side lugs
    cl_side_tgt = Vector((left_mid.x, left_mid.y, 0.120))
    render_shot("closeup_boot_side.png", cl_side_tgt + Vector((0.59, -0.02, 0.028)), cl_side_tgt, cl_w, cl_h, lens=54.0)

    # Closeup 2: Left boot front-3/4 lacing throat, 9 pairs eyelets/speed-hooks, braided laces, bow & aglets
    lace_tgt = Vector((left_mid.x - 0.002, left_mid.y - 0.048, 0.156))
    render_shot("closeup_boot_front_laces.png", lace_tgt + Vector((0.20, -0.49, 0.21)), lace_tgt, cl_w, cl_h, lens=56.0)

    # Closeup 3: Left boot underside Vibram lugs (floor & legs & right boot hidden, raking underside key)
    floor.hide_render = True
    for o in bb_objs:
        o.hide_render = True
    under_key.hide_render = False
    under_fill.hide_render = False
    for o in bpy.data.objects:
        if o.type == "MESH" and o.name.endswith("_R"):
            o.hide_render = True
    sole_tgt = Vector((left_mid.x, left_mid.y, 0.004))
    render_shot("closeup_sole_bottom.png", sole_tgt + Vector((0.09, -0.11, -0.62)), sole_tgt, cl_w, cl_h, lens=52.0, up_axis="Y")


if __name__ == "__main__":
    main()
