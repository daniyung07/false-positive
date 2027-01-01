"""Render 8 individual 1024x1024 Cycles CPU previews for Jax 06_greaves_kneepads_boots
over read-only 02_camo_bdu_uniform (+ 00_base_body) context.

Studio setup matches scripts/render_preview.py (#121315 dark charcoal backdrop after
AgX - Punchy, 4-point cinema lighting, max_bounces=8, transparent_max_bounces=16,
OpenImageDenoise RGB_ALBEDO_NORMAL, emission_sampling='NONE').

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/jax_okafor_aaa/parts/06_greaves_kneepads_boots/render_greaves_boots_previews.py -- \
      [--samples 44] [--res 1024] [--only view1,view2]
"""

from __future__ import annotations

import argparse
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

import render_preview as rp

BLEND_06 = PART_DIR / "greaves_kneepads_boots.blend"
BLEND_02 = ASSET_DIR / "parts" / "02_camo_bdu_uniform" / "camo_bdu_uniform.blend"
BLEND_00 = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUT_DIR = PART_DIR / "previews"


def append_collection_meshes(blend_path: Path, name_filter=None, rig_col=None) -> list[bpy.types.Object]:
    with bpy.data.libraries.load(str(blend_path), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if (name_filter(n) if name_filter else True)]
    objs = []
    for o in dt.objects:
        if o is not None and o.type == "MESH":
            rig_col.objects.link(o)
            objs.append(o)
    return objs


def setup_studio_lights_custom(scene: bpy.types.Scene, center: Vector, span: float) -> bpy.types.Collection:
    world = bpy.data.worlds.get("FP_StudioWorld") or bpy.data.worlds.new("FP_StudioWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    lp = nt.nodes.new("ShaderNodeLightPath")
    bg_lit = nt.nodes.new("ShaderNodeBackground")
    bg_lit.inputs["Color"].default_value = (*rp._hex_to_linear("#26292E"), 1.0)
    bg_lit.inputs["Strength"].default_value = 1.35
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (*rp._hex_to_linear("#323335"), 1.0)
    bg_cam.inputs["Strength"].default_value = 1.0
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix_sh.inputs["Fac"])
    nt.links.new(bg_lit.outputs["Background"], mix_sh.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix_sh.inputs[2])
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    rig = bpy.data.collections.new("_PreviewRig")
    scene.collection.children.link(rig)

    # Subtle matte studio floor strictly at Z = 0.000000 m so flat boot grounding pops crisply!
    bpy.ops.mesh.primitive_circle_add(
        vertices=64, radius=10.0, fill_type="NGON", location=(0.0, 0.0, 0.0)
    )
    floor = bpy.context.active_object
    floor.name = "_PreviewFloor"
    for c in list(floor.users_collection):
        c.objects.unlink(floor)
    rig.objects.link(floor)
    fmat = bpy.data.materials.new("_PreviewFloorMat")
    bsdf = fmat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*rp._hex_to_linear("#1B1C1E"), 1.0)
        bsdf.inputs["Roughness"].default_value = 0.94
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.12
        if "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = 0.0
        if "Coat Roughness" in bsdf.inputs:
            bsdf.inputs["Coat Roughness"].default_value = 0.65
    floor.data.materials.append(fmat)

    def add_area(name: str, loc: Vector, target: Vector, energy: float, color, size: float):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.color = color
        ld.shape = "RECTANGLE"
        ld.size = size
        ld.size_y = size * 1.25
        lo = bpy.data.objects.new(name=name, object_data=ld)
        lo.location = loc
        lo.rotation_euler = (target - loc).normalized().to_track_quat("-Z", "Y").to_euler()
        rig.objects.link(lo)

    d = max(1.85, span * 2.4)
    sc = (d / 2.2) ** 2
    add_area("_Key",      center + Vector((-d * 0.72, -d * 0.90, d * 0.65)), center, 245.0 * sc, (1.0, 0.98, 0.95), 1.75)
    add_area("_Fill",     center + Vector((d * 0.98,  -d * 0.68, d * 0.36)), center, 180.0 * sc, (0.89, 0.94, 1.0), 2.30)
    add_area("_RimBack",  center + Vector((d * 0.75,   d * 1.15, d * 0.95)), center, 210.0 * sc, (0.94, 0.97, 1.0), 3.00)
    add_area("_LowSkim",  center + Vector((-d * 0.35, -d * 0.95, 0.18)),     Vector((0.0, -0.05, 0.09)), 68.0 * sc, (0.96, 0.97, 1.0), 1.45)
    add_area("_BackFill", center + Vector((-d * 0.75,  d * 1.05, d * 0.48)), center, 145.0 * sc, (0.95, 0.96, 1.0), 2.80)
    return rig


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=44)
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--only", type=str, default="")
    args = ap.parse_args(argv)

    bpy.ops.wm.open_mainfile(filepath=str(BLEND_06))
    scene = bpy.context.scene
    rp.setup_cycles_agx(scene, samples=args.samples, res=args.res)
    for mat in bpy.data.materials:
        if hasattr(mat, "cycles") and hasattr(mat.cycles, "emission_sampling"):
            try:
                mat.cycles.emission_sampling = "NONE"
            except Exception:
                pass

    rig_col = setup_studio_lights_custom(scene, Vector((0.0, -0.02, 0.34)), 0.85)
    # Load 02 urban-camo trousers + cuffs + knee panels (full real PBR material!) & 00 base body inside
    append_collection_meshes(BLEND_02, name_filter=lambda n: any(k in n for k in ("CargoPants", "AnkleCuff", "KneePanel", "CargoPocket")), rig_col=rig_col)
    base_objs = append_collection_meshes(BLEND_00, name_filter=lambda n: "Jax_BaseBody" in n, rig_col=rig_col)
    # Hide base body behind trousers/boots only if needed? No, keep visible so ANY bare skin leak is caught immediately!
    del base_objs

    cam_data = bpy.data.cameras.new("_PreviewCam")
    cam_obj = bpy.data.objects.new("_PreviewCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj

    # 8 calibrated views (all 1024x1024 individual PNGs, NO grids!)
    # (-Y = FWD, +Y = BACK, +X = LEFT, -X = RIGHT, +Z = UP)
    shots = [
        ("front",                          "ORTHO", Vector((0.0, -2.20, 0.36)),    Vector((0.0, -0.02, 0.36)),    0.86, 0.0),
        ("three_quarter",                  "PERSP", Vector((0.92, -1.52, 0.56)),   Vector((0.02, -0.02, 0.33)),   0.0,  50.0),
        ("left_profile",                   "ORTHO", Vector((2.20, -0.04, 0.36)),   Vector((0.0, -0.04, 0.36)),    0.86, 0.0),
        ("right_profile",                  "ORTHO", Vector((-2.20, -0.04, 0.36)),  Vector((0.0, -0.04, 0.36)),    0.86, 0.0),
        ("back",                           "ORTHO", Vector((0.0, 2.20, 0.36)),     Vector((0.0, 0.02, 0.36)),     0.86, 0.0),
        ("closeup_knee_greave_front_side", "PERSP", Vector((0.58, -0.78, 0.50)),   Vector((0.15, -0.02, 0.42)),   0.0,  55.0),
        ("closeup_rear_straps_buckles",    "PERSP", Vector((0.36, 0.88, 0.46)),    Vector((0.09, 0.09, 0.41)),    0.0,  55.0),
        ("closeup_metatarsal_flat_sole",   "PERSP", Vector((0.68, -0.46, 0.14)),   Vector((0.165, -0.065, 0.085)), 0.0, 58.0),
    ]

    only = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, ctype, loc, tgt, ortho_s, lens in shots:
        if only and name not in only:
            continue
        cam_data.type = ctype
        cam_data.clip_start = 0.02
        cam_data.clip_end = 40.0
        if ctype == "ORTHO":
            cam_data.ortho_scale = ortho_s
        else:
            cam_data.lens = lens
        cam_obj.location = loc
        cam_obj.rotation_euler = (tgt - loc).normalized().to_track_quat("-Z", "Y").to_euler()
        out_path = OUT_DIR / f"{name}.png"
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        print(f"[render] Saved {out_path}")

    os._exit(0)


if __name__ == "__main__":
    main()
