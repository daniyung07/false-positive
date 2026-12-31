"""Render standardized Cycles CPU + OIDN + AgX - Punchy preview views
for Clara 07_kneepads_straps with base_body.blend context (studio #323335 camera backdrop).

Renders 8 required views:
  - front.png, three_quarter.png, left.png, right.png, back.png
  - closeup_kneepad_front.png, closeup_kneepad_side.png, closeup_kneepad_back_straps.png

Plus optional 3 read-only Wave-3 fit proofs overlaying actual 06_tactical_pants/tactical_pants.blend:
  - fit_pants_front.png, fit_pants_side.png, fit_pants_back.png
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
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
PANTS_BLEND = ASSET_DIR / "parts" / "06_tactical_pants" / "tactical_pants.blend"
META_PATH = PART_DIR / "metadata.json"
SCRIPTS_DIR = ASSET_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from render_preview import _hex_to_linear, setup_cycles_agx


def setup_knee_studio(scene: bpy.types.Scene, center: Vector, radius: float) -> bpy.types.Collection:
    world = bpy.data.worlds.get("FP_KneeWorld") or bpy.data.worlds.new("FP_KneeWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    lp = nt.nodes.new("ShaderNodeLightPath")
    bg_lit = nt.nodes.new("ShaderNodeBackground")
    bg_lit.inputs["Color"].default_value = (*_hex_to_linear("#1E1F22"), 1.0)
    bg_lit.inputs["Strength"].default_value = 1.25
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (*_hex_to_linear("#323335"), 1.0)
    bg_cam.inputs["Strength"].default_value = 1.0
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix_sh.inputs["Fac"])
    nt.links.new(bg_lit.outputs["Background"], mix_sh.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix_sh.inputs[2])
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    rig = bpy.data.collections.new("_KneePreviewRig")
    scene.collection.children.link(rig)

    bpy.ops.mesh.primitive_circle_add(vertices=48, radius=5.0, fill_type="NGON", location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "_PreviewFloor"
    for c in list(floor.users_collection):
        c.objects.unlink(floor)
    rig.objects.link(floor)
    fmat = bpy.data.materials.new("_FloorMat")
    fbsdf = fmat.node_tree.nodes.get("Principled BSDF")
    if fbsdf:
        fbsdf.inputs["Base Color"].default_value = (*_hex_to_linear("#26272A"), 1.0)
        fbsdf.inputs["Roughness"].default_value = 0.86
        fbsdf.inputs["Sheen Weight"].default_value = 0.0
        fbsdf.inputs["Coat Roughness"].default_value = 0.35
    floor.data.materials.append(fmat)

    def add_area(name: str, loc: Vector, tgt: Vector, energy: float, color: tuple[float, float, float], size: float):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.color = color
        ld.shape = "RECTANGLE"
        ld.size = size
        ld.size_y = size * 1.25
        lo = bpy.data.objects.new(name=name, object_data=ld)
        lo.location = loc
        lo.rotation_euler = (tgt - loc).normalized().to_track_quat("-Z", "Y").to_euler()
        rig.objects.link(lo)
        return lo

    d = max(1.6, radius * 4.2)
    e = (d / 2.2) ** 2
    add_area("_Key", center + Vector((-d * 0.65, -d * 0.88, d * 0.45)), center, 195.0 * e, (1.0, 0.97, 0.93), 1.1)
    add_area("_Fill", center + Vector((d * 0.95, -d * 0.62, d * 0.18)), center, 118.0 * e, (0.86, 0.92, 1.0), 1.45)
    add_area("_RimL", center + Vector((d * 0.62, d * 0.85, d * 0.48)), center, 160.0 * e, (0.94, 0.97, 1.0), 0.95)
    add_area("_BackFill", center + Vector((-d * 0.55, d * 0.92, d * 0.25)), center, 125.0 * e, (0.95, 0.96, 1.0), 1.35)
    return rig


def append_ghost_base(base_blend: Path, rig_col: bpy.types.Collection) -> list[bpy.types.Object]:
    with bpy.data.libraries.load(str(base_blend), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if n == "Clara_BaseBody"]
    ghost_mat = bpy.data.materials.new("_GhostBodyMat")
    bsdf = ghost_mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.145, 0.160, 0.180, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.82
        bsdf.inputs["Sheen Weight"].default_value = 0.0
        bsdf.inputs["Coat Roughness"].default_value = 0.35
    out = []
    for o in dt.objects:
        if o is not None and o.type == "MESH":
            rig_col.objects.link(o)
            o.data.materials.clear()
            o.data.materials.append(ghost_mat)
            out.append(o)
    return out


def append_pants_context(pants_blend: Path, rig_col: bpy.types.Collection) -> list[bpy.types.Object]:
    if not pants_blend.exists():
        return []
    with bpy.data.libraries.load(str(pants_blend), link=False) as (df, dt):
        dt.collections = [n for n in df.collections if n == "PART_TACTICAL_PANTS"]
    out = []
    for col in dt.collections:
        if col is None:
            continue
        for o in col.all_objects:
            if o is not None and o.type == "MESH":
                rig_col.objects.link(o)
                o.hide_render = True
                out.append(o)
    return out


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--res", type=int, default=768)
    ap.add_argument("--only", default="", help="Comma-separated view names (empty = all 11)")
    args = ap.parse_args(argv)

    blend_path = PART_DIR / "kneepads_straps.blend"
    out_dir = PART_DIR / "previews"
    out_dir.mkdir(parents=True, exist_ok=True)

    knee_z = 0.4816
    left_knee = Vector((0.127, 0.011, knee_z))
    if META_PATH.exists():
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        pb = meta.get("left", {}).get("patella_base_m")
        if pb:
            left_knee = Vector((pb[0], pb[1] + 0.045, pb[2]))
            knee_z = pb[2]
    knee_center = Vector((0.0, left_knee.y, knee_z))

    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    scene = bpy.context.scene
    setup_cycles_agx(scene, samples=args.samples, res=args.res)

    rig = setup_knee_studio(scene, knee_center, radius=0.34)
    body_objs = append_ghost_base(BASE_BODY_BLEND, rig)
    pants_objs = append_pants_context(PANTS_BLEND, rig)

    cam_d = bpy.data.cameras.new("_Cam")
    cam_d.clip_start = 0.02
    cam_d.clip_end = 50.0
    cam_o = bpy.data.objects.new("_Cam", cam_d)
    rig.objects.link(cam_o)
    scene.camera = cam_o

    view_specs = {
        "front": ("ORTHO", 0.56, Vector((0.0, -1.0, 0.0)), knee_center, 2.2, False),
        "back": ("ORTHO", 0.56, Vector((0.0, 1.0, 0.0)), knee_center, 2.2, False),
        "left": ("ORTHO", 0.54, Vector((1.0, 0.0, 0.0)), knee_center, 2.2, False),
        "right": ("ORTHO", 0.54, Vector((-1.0, 0.0, 0.0)), knee_center, 2.2, False),
        "three_quarter": ("ORTHO", 0.56, Vector((-0.44, -0.89, 0.06)).normalized(), knee_center, 2.2, False),
        "closeup_kneepad_front": ("PERSP", 65.0, Vector((0.14, -0.99, 0.04)).normalized(), left_knee + Vector((0.0, -0.025, 0.002)), 0.56, False),
        "closeup_kneepad_side": ("PERSP", 65.0, Vector((0.97, -0.22, 0.03)).normalized(), left_knee + Vector((0.01, 0.005, 0.004)), 0.58, False),
        "closeup_kneepad_back_straps": ("PERSP", 65.0, Vector((0.28, 0.96, 0.02)).normalized(), left_knee + Vector((0.0, 0.020, 0.006)), 0.62, False),
        "fit_pants_front": ("PERSP", 60.0, Vector((-0.26, -0.96, 0.05)).normalized(), knee_center + Vector((0.0, -0.01, 0.0)), 0.96, True),
        "fit_pants_side": ("PERSP", 65.0, Vector((0.96, -0.26, 0.03)).normalized(), left_knee + Vector((0.01, 0.005, 0.004)), 0.60, True),
        "fit_pants_back": ("PERSP", 65.0, Vector((0.25, 0.96, 0.02)).normalized(), left_knee + Vector((0.0, 0.020, 0.006)), 0.66, True),
    }

    selected = [s.strip() for s in args.only.split(",") if s.strip()] if args.only else list(view_specs.keys())
    for vname in selected:
        if vname not in view_specs:
            raise ValueError(f"Unknown view {vname}")
        ctype, val, vdir, tgt, dist, show_pants = view_specs[vname]
        if show_pants and not pants_objs:
            print(f"[render_kneepads] SKIP {vname} (no pants blend)")
            continue
        for o in pants_objs:
            o.hide_render = not show_pants
        for o in body_objs:
            o.hide_render = show_pants
        cam_d.type = ctype
        if ctype == "ORTHO":
            cam_d.ortho_scale = val
            cam_o.location = tgt + vdir * dist
        else:
            cam_d.lens = val
            cam_d.sensor_width = 36.0
            cam_o.location = tgt + vdir * dist
        cam_o.rotation_euler = (tgt - cam_o.location).normalized().to_track_quat("-Z", "Y").to_euler()
        out_p = out_dir / f"{vname}.png"
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        print(f"[render_kneepads] Rendered {out_p}")


if __name__ == "__main__":
    main()
