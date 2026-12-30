"""Render all 8 individual full-resolution Cycles CPU / OIDN / AgX - Punchy previews for 09_combat_boots.

Calibrated neutral-dark studio lighting matching refs/{front,three_quarter,left_profile,back}.jpg
so dusty matte-black/charcoal boots read richly without overexposing the #26272A floor.
"""

from __future__ import annotations

from pathlib import Path

import bpy
from mathutils import Vector

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
BLEND_PATH = PART_DIR / "combat_boots.blend"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUT_DIR = PART_DIR / "previews"


def _hex_to_lin(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals)


def setup_scene(scene: bpy.types.Scene, samples: int = 44) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transparent_max_bounces = 8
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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    scene = bpy.context.scene
    setup_scene(scene, samples=44)

    # Dark charcoal studio world matching refs (#161719)
    world = bpy.data.worlds.new("_BootWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (*_hex_to_lin("#141517"), 1.0)
    bg.inputs["Strength"].default_value = 0.85
    wout = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], wout.inputs["Surface"])

    rig = bpy.data.collections.new("_PreviewRig")
    scene.collection.children.link(rig)

    # Matte dark charcoal studio floor at Z=0 (large enough to fill bottom horizon cleanly)
    bpy.ops.mesh.primitive_circle_add(vertices=64, radius=6.0, fill_type="NGON", location=(0.0, -0.05, 0.0))
    floor = bpy.context.active_object
    floor.name = "_BootFloor"
    for c in list(floor.users_collection):
        c.objects.unlink(floor)
    rig.objects.link(floor)
    fmat = bpy.data.materials.new("_BootFloorMat")
    fbsdf = fmat.node_tree.nodes.get("Principled BSDF")
    fbsdf.inputs["Base Color"].default_value = (*_hex_to_lin("#1B1C1F"), 1.0)
    fbsdf.inputs["Roughness"].default_value = 0.88
    floor.data.materials.append(fmat)

    # Append neutral muted clay base_body legs for realistic shaft fit context
    bb_objs = []
    if BASE_BODY_BLEND.exists():
        with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (df, dt):
            dt.objects = ["Marcus_BaseBody"] if "Marcus_BaseBody" in df.objects else []
        gmat = bpy.data.materials.new("_ClayLegsMat")
        gbsdf = gmat.node_tree.nodes.get("Principled BSDF")
        gbsdf.inputs["Base Color"].default_value = (0.14, 0.145, 0.155, 1.0)
        gbsdf.inputs["Roughness"].default_value = 0.82
        for o in dt.objects:
            if o:
                rig.objects.link(o)
                o.data.materials.clear()
                o.data.materials.append(gmat)
                bb_objs.append(o)

    # Calibrated cinema studio 3-point + raking rim (crisp dark specular on sheen=0.0 black leather!)
    center_pair = Vector((0.0, -0.055, 0.115))
    add_area(rig, "_Key", center_pair + Vector((-1.05, -1.18, 0.76)), center_pair, 42.0, (1.0, 0.97, 0.93), 0.90, 1.05)
    add_area(rig, "_Fill", center_pair + Vector((1.20, -0.88, 0.44)), center_pair, 23.0, (0.87, 0.92, 1.0), 1.35, 1.25)
    add_area(rig, "_Rim", center_pair + Vector((0.58, 1.12, 0.72)), center_pair, 48.0, (0.94, 0.97, 1.0), 1.00, 0.85)
    add_area(rig, "_LowBounce", center_pair + Vector((0.0, -0.95, -0.05)), center_pair + Vector((0.0, 0.0, 0.08)), 8.0, (0.95, 0.95, 0.98), 1.10, 0.35)
    add_area(rig, "_BackLow", center_pair + Vector((-0.78, 1.08, 0.34)), center_pair, 22.0, (0.95, 0.96, 1.0), 1.00, 0.90)

    # Underside raking lights (enabled only for outsole bottom shot!)
    under_key = add_area(rig, "_UnderKey", Vector((0.52, -0.34, -0.36)), Vector((0.18, -0.05, 0.0)), 22.0, (1.0, 0.97, 0.92), 0.50, 0.55)
    under_fill = add_area(rig, "_UnderFill", Vector((-0.20, 0.24, -0.45)), Vector((0.18, -0.05, 0.0)), 9.0, (0.88, 0.93, 1.0), 0.60, 0.60)
    under_key.hide_render = True
    under_fill.hide_render = True

    cam_d = bpy.data.cameras.new("_BootCam")
    cam_d.clip_start = 0.01
    cam_d.clip_end = 50.0
    cam = bpy.data.objects.new("_BootCam", cam_d)
    rig.objects.link(cam)
    scene.camera = cam

    import sys
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    only = None
    if "--only" in argv:
        only = {s.strip() for s in argv[argv.index("--only") + 1].split(",") if s.strip()}
    if "--samples" in argv:
        scene.cycles.samples = int(argv[argv.index("--samples") + 1])

    def render_shot(fname: str, pos: Vector, tgt: Vector, res_x: int, res_y: int, lens: float = 55.0, ortho_scale: float | None = None, up_axis: str = "Y"):
        if only is not None and fname.replace(".png", "") not in only and fname not in only:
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

    # 5 turnaround shots
    tgt_pair = Vector((0.0, -0.045, 0.125))
    render_shot("front.png", tgt_pair + Vector((0.0, -1.65, 0.08)), tgt_pair, 768, 768, ortho_scale=0.62)
    render_shot("three_quarter.png", tgt_pair + Vector((-0.68, -1.52, 0.19)), tgt_pair, 768, 768, ortho_scale=0.62)
    render_shot("left.png", tgt_pair + Vector((1.65, 0.0, 0.06)), tgt_pair, 768, 768, ortho_scale=0.60)
    render_shot("right.png", tgt_pair + Vector((-1.65, 0.0, 0.06)), tgt_pair, 768, 768, ortho_scale=0.60)
    render_shot("back.png", tgt_pair + Vector((0.0, 1.65, 0.08)), tgt_pair, 768, 768, ortho_scale=0.62)

    # Closeup 1: Left boot lateral profile (+X side)
    left_mid = Vector((0.180, -0.048, 0.118))
    render_shot("closeup_boot_left_side.png", left_mid + Vector((0.58, -0.04, 0.03)), left_mid, 960, 768, lens=52.0)

    # Closeup 2: Left boot front-3/4 lacing throat, eyelets, speed-hooks, bow knot & aglets
    lace_tgt = Vector((0.178, -0.095, 0.148))
    render_shot("closeup_boot_laces_front.png", lace_tgt + Vector((0.19, -0.46, 0.21)), lace_tgt, 960, 768, lens=56.0)

    # Closeup 3: Left boot underside Vibram lugs (floor & legs hidden, raking underside key!)
    floor.hide_render = True
    for o in bb_objs:
        o.hide_render = True
    under_key.hide_render = False
    under_fill.hide_render = False
    for o in bpy.data.objects:
        if o.type == "MESH" and o.name.endswith("_R"):
            o.hide_render = True
    sole_tgt = Vector((0.180, -0.052, 0.004))
    render_shot("closeup_outsole_bottom.png", sole_tgt + Vector((0.10, -0.14, -0.60)), sole_tgt, 960, 768, lens=52.0, up_axis="Y")


if __name__ == "__main__":
    main()
