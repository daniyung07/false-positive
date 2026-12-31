"""Render standardized Cycles CPU + OIDN + AgX - Punchy previews for Clara 06_tactical_pants.

Renders all 8 requested individual proof PNGs with Clara_BaseBody clay reference:
  - front.png, three_quarter.png, left.png, right.png, back.png
  - closeup_thigh_straps_right.png, closeup_cargo_left.png, closeup_lower_legs_blouse.png

Optional flags:
  --draft            Fast draft preset (576px, 28 spp)
  --samples 40       Explicit full-view Cycles samples (default 40)
  --closeup-samples  Explicit closeup Cycles samples (default 48)
  --res 768          Explicit square resolution (default 768)
  --with-boots       Append 08_combat_boots/combat_boots.blend ghost/real check overlay
  --with-coat        Append 02_scrubs_labcoat_arms/scrubs_labcoat_arms.blend overlay check

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python render_pants_previews.py -- [--draft] [--views all|list]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import bpy
from mathutils import Vector

PART_DIR = Path(__file__).resolve().parent
BLEND_PATH = PART_DIR / "tactical_pants.blend"
BASE_BODY_PATH = PART_DIR.parent / "00_base_body" / "base_body.blend"
BOOTS_PATH = PART_DIR.parent / "08_combat_boots" / "combat_boots.blend"
COAT_PATH = PART_DIR.parent / "02_scrubs_labcoat_arms" / "scrubs_labcoat_arms.blend"
OUT_DIR = PART_DIR / "previews"


def _hex_to_linear(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals)


def _setup_cycles(scene: bpy.types.Scene, samples: int, res: int) -> None:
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
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except TypeError:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0


def _setup_studio(scene: bpy.types.Scene, target: Vector) -> bpy.types.Collection:
    world = bpy.data.worlds.get("FP_StudioWorld") or bpy.data.worlds.new("FP_StudioWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    lp = nt.nodes.new("ShaderNodeLightPath")
    bg_lit = nt.nodes.new("ShaderNodeBackground")
    bg_lit.inputs["Color"].default_value = (*_hex_to_linear("#161719"), 1.0)
    bg_lit.inputs["Strength"].default_value = 0.72
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (*_hex_to_linear("#262729"), 1.0)
    bg_cam.inputs["Strength"].default_value = 1.0
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix_sh.inputs["Fac"])
    nt.links.new(bg_lit.outputs["Background"], mix_sh.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix_sh.inputs[2])
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    rig = bpy.data.collections.new("_PreviewRig")
    scene.collection.children.link(rig)

    bpy.ops.mesh.primitive_circle_add(vertices=48, radius=6.0, fill_type="NGON", location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "_PreviewFloor"
    for c in list(floor.users_collection):
        c.objects.unlink(floor)
    rig.objects.link(floor)
    fmat = bpy.data.materials.new("_PreviewFloorMat")
    fbsdf = fmat.node_tree.nodes.get("Principled BSDF")
    if fbsdf:
        fbsdf.inputs["Base Color"].default_value = (*_hex_to_linear("#1E1F21"), 1.0)
        fbsdf.inputs["Roughness"].default_value = 0.88
        if "Sheen Weight" in fbsdf.inputs:
            fbsdf.inputs["Sheen Weight"].default_value = 0.0
    floor.data.materials.append(fmat)

    def add_area(name: str, loc: Vector, energy: float, color: tuple[float, float, float], size_x: float, size_y: float):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.color = color
        ld.shape = "RECTANGLE"
        ld.size = size_x
        ld.size_y = size_y
        lo = bpy.data.objects.new(name=name, object_data=ld)
        lo.location = loc
        lo.rotation_euler = (target - loc).normalized().to_track_quat("-Z", "Y").to_euler()
        rig.objects.link(lo)

    # Balanced raking cinema studio lighting — crisp specular/fold sculpting on dark olive-charcoal
    # ripstop without blowing out clay base body or washing mud/webbing to khaki!
    add_area("_Key", target + Vector((-1.85, -2.25, 1.25)), 215.0, (1.0, 0.97, 0.93), 1.35, 2.0)
    add_area("_Fill", target + Vector((2.20, -1.75, 0.65)), 105.0, (0.86, 0.92, 1.0), 1.8, 2.2)
    add_area("_RimL", target + Vector((1.55, 2.15, 1.25)), 155.0, (0.93, 0.97, 1.0), 1.2, 2.0)
    add_area("_RimR", target + Vector((-1.55, 2.10, 0.80)), 120.0, (0.96, 0.97, 1.0), 1.5, 2.0)
    add_area("_SideRakeL", target + Vector((2.05, 0.25, 0.45)), 65.0, (0.98, 0.95, 0.90), 0.8, 1.8)
    add_area("_SideRakeR", target + Vector((-2.05, -0.35, 0.55)), 62.0, (0.98, 0.96, 0.92), 0.8, 1.8)
    return rig


def _append_base_body(rig: bpy.types.Collection) -> None:
    if not BASE_BODY_PATH.exists():
        return
    with bpy.data.libraries.load(str(BASE_BODY_PATH), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if n == "Clara_BaseBody"]
    gmat = bpy.data.materials.new("_GhostBaseBodyMat")
    bsdf = gmat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.16, 0.145, 0.135, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.72
        if "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = 0.0
    for o in dt.objects:
        if o is not None and o.type == "MESH":
            rig.objects.link(o)
            o.data.materials.clear()
            o.data.materials.append(gmat)


def _append_overlay(path: Path, rig: bpy.types.Collection, prefix: str = "", mat_tint: tuple[float, float, float] | None = None) -> None:
    if not path.exists():
        return
    with bpy.data.libraries.load(str(path), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if not prefix or n.startswith(prefix)]
    gmat = None
    if mat_tint is not None:
        gmat = bpy.data.materials.new(f"_OverlayMat_{path.stem}")
        bsdf = gmat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (*mat_tint, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.80
            if "Sheen Weight" in bsdf.inputs:
                bsdf.inputs["Sheen Weight"].default_value = 0.0
    for o in dt.objects:
        if o is not None and o.type == "MESH":
            rig.objects.link(o)
            if gmat is not None:
                o.data.materials.clear()
                o.data.materials.append(gmat)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", default="all")
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--samples", type=int, default=None)
    ap.add_argument("--closeup-samples", type=int, default=None)
    ap.add_argument("--res", type=int, default=None)
    ap.add_argument("--no-base-body", action="store_true")
    ap.add_argument("--with-boots", action="store_true")
    ap.add_argument("--with-coat", action="store_true")
    ap.add_argument("--out-subdir", default="")
    args = ap.parse_args(argv)

    res = args.res if args.res is not None else (576 if args.draft else 768)
    samples = args.samples if args.samples is not None else (28 if args.draft else 40)
    cu_samples = args.closeup_samples if args.closeup_samples is not None else (32 if args.draft else 48)

    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    scene = bpy.context.scene
    col = bpy.data.collections.get("PART_TACTICAL_PANTS")
    if col is None:
        raise ValueError("Collection PART_TACTICAL_PANTS not found")
    col_objs = set(col.all_objects)
    for o in bpy.data.objects:
        if o.type == "MESH":
            o.hide_render = o not in col_objs

    center = Vector((0.0, 0.015, 0.565))
    rig = _setup_studio(scene, center)
    if not args.no_base_body:
        _append_base_body(rig)
    if args.with_boots:
        _append_overlay(BOOTS_PATH, rig)
    if args.with_coat:
        _append_overlay(COAT_PATH, rig, prefix="LabCoat_", mat_tint=(0.45, 0.45, 0.43))

    out_dir = OUT_DIR / args.out_subdir if args.out_subdir else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    cam_d = bpy.data.cameras.new("_PreviewCam")
    cam_o = bpy.data.objects.new("_PreviewCam", cam_d)
    rig.objects.link(cam_o)
    scene.camera = cam_o
    cam_d.clip_start = 0.02
    cam_d.clip_end = 50.0

    # Character coords: -Y front, +Y back, +X char LEFT, -X char RIGHT
    views = {
        "front": (Vector((0.0, -1.0, 0.0)), Vector((0.0, 0.015, 0.565)), 0.94, res, False),
        "three_quarter": (Vector((-0.44, -0.89, 0.08)).normalized(), Vector((0.0, 0.015, 0.565)), 0.94, res, False),
        "left": (Vector((1.0, 0.0, 0.0)), Vector((0.0, 0.015, 0.565)), 0.94, res, False),
        "right": (Vector((-1.0, 0.0, 0.0)), Vector((0.0, 0.015, 0.565)), 0.94, res, False),
        "back": (Vector((0.0, 1.0, 0.0)), Vector((0.0, 0.015, 0.565)), 0.94, res, False),
        "closeup_thigh_straps_right": (Vector((-0.58, -0.81, 0.06)).normalized(), Vector((-0.112, 0.000, 0.660)), 0.34, res, True),
        "closeup_cargo_left": (Vector((0.83, -0.55, 0.06)).normalized(), Vector((0.145, 0.005, 0.655)), 0.36, res, True),
        "closeup_lower_legs_blouse": (Vector((-0.38, -0.92, 0.08)).normalized(), Vector((0.0, 0.02, 0.285)), 0.50, res, True),
        "closeup_rear_seat": (Vector((0.16, 0.985, -0.05)).normalized(), Vector((0.0, 0.07, 0.805)), 0.44, res, True),
    }

    want = list(views.keys())[:-1] if args.views == "all" else [v.strip() for v in args.views.split(",") if v.strip()]
    for vname in want:
        vdir, vtgt, oscale, rpx, is_cu = views[vname]
        _setup_cycles(scene, cu_samples if is_cu else samples, rpx)
        cam_d.type = "ORTHO"
        cam_d.ortho_scale = oscale
        cam_o.location = vtgt + vdir * 3.0
        cam_o.rotation_euler = (vtgt - cam_o.location).normalized().to_track_quat("-Z", "Y").to_euler()
        out_p = out_dir / f"{vname}.png"
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        print(f"[render] saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
