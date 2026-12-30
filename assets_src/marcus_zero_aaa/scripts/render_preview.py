"""Standardized Cycles CPU preview renderer for Sgt. Marcus 'Zero' Cole AAA assets.

Matches the reference studio dark charcoal backdrop (#121315), 3-point lighting,
AgX - Punchy color management, and calibrated ortho / 50mm telephoto framing.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/marcus_zero_aaa/scripts/render_preview.py -- \
      --blend path/to/part.blend \
      --collection CollectionName \
      --out-dir path/to/out \
      --views front,back,left,right,three_quarter,closeup \
      [--base-body path/to/base_body.blend] \
      [--samples 32] [--res 768] [--xray] [--lens ortho|50]
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def _hex_to_linear(hex_str: str) -> tuple[float, float, float]:
    h = hex_str.lstrip("#")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals)


def setup_cycles_agx(scene: bpy.types.Scene, samples: int = 32, res: int = 768) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.025
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 8

    scene.render.resolution_x = int(res)
    scene.render.resolution_y = int(res)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except TypeError:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0


def setup_studio_world_and_lights(scene: bpy.types.Scene, target: Vector, radius: float) -> bpy.types.Collection:
    # Dark charcoal studio backdrop matching reference (#121315 after AgX - Punchy)
    world = bpy.data.worlds.get("FP_StudioWorld") or bpy.data.worlds.new("FP_StudioWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (*_hex_to_linear("#1A1B1E"), 1.0)
    bg.inputs["Strength"].default_value = 1.15
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Remove old preview rig if re-running inside a saved file
    old = bpy.data.collections.get("_PreviewRig")
    if old:
        for o in list(old.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.collections.remove(old)
    rig = bpy.data.collections.new("_PreviewRig")
    scene.collection.children.link(rig)

    # Subtle matte studio floor at Z=0 so boots/grounding cast realistic contact shadows
    bpy.ops.mesh.primitive_circle_add(vertices=48, radius=max(4.0, radius * 5.5), fill_type="NGON", location=(target.x, target.y, 0.0))
    floor = bpy.context.active_object
    floor.name = "_PreviewFloor"
    for c in list(floor.users_collection):
        c.objects.unlink(floor)
    rig.objects.link(floor)
    fmat = bpy.data.materials.new("_PreviewFloorMat")
    fbsdf = fmat.node_tree.nodes.get("Principled BSDF")
    if fbsdf:
        fbsdf.inputs["Base Color"].default_value = (*_hex_to_linear("#26272A"), 1.0)
        fbsdf.inputs["Roughness"].default_value = 0.86
    floor.data.materials.append(fmat)

    def add_area(name: str, loc: Vector, energy: float, color: tuple[float, float, float], size: float):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.color = color
        ldata.shape = "RECTANGLE"
        ldata.size = size
        ldata.size_y = size * 1.35
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        lobj.location = loc
        direction = (target - loc).normalized()
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        rig.objects.link(lobj)
        return lobj

    d = max(1.8, radius * 3.0)
    scale_e = (d / 3.2) ** 2
    # 3-point neutral cinema studio lighting (stronger fill & rim so dark navy/black gear reads crisply)
    add_area("_KeyLight", target + Vector((-d * 0.72, -d * 0.90, d * 0.62)), 380.0 * scale_e, (1.0, 0.97, 0.93), max(1.1, radius * 1.6))
    add_area("_FillLight", target + Vector((d * 0.95, -d * 0.70, d * 0.25)), 185.0 * scale_e, (0.86, 0.92, 1.0), max(1.6, radius * 2.2))
    add_area("_RimLight", target + Vector((d * 0.48, d * 0.92, d * 0.68)), 260.0 * scale_e, (0.94, 0.97, 1.0), max(1.0, radius * 1.3))
    add_area("_BackFill", target + Vector((-d * 0.55, d * 0.85, d * 0.30)), 120.0 * scale_e, (0.95, 0.96, 1.0), max(1.4, radius * 1.8))
    return rig


def compute_bounds(objs: list[bpy.types.Object]) -> tuple[Vector, Vector, float]:
    pts = []
    deps = bpy.context.evaluated_depsgraph_get()
    for o in objs:
        if o.type != "MESH" or o.hide_render:
            continue
        ev = o.evaluated_get(deps)
        for corner in ev.bound_box:
            pts.append(o.matrix_world @ Vector(corner))
    if not pts:
        return Vector((0, 0, 0.95)), Vector((0.6, 0.3, 1.9)), 1.1
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    center = (mn + mx) * 0.5
    size = mx - mn
    # Ensure full human height frames nicely with ~8% top/bottom margin
    radius = max(size.x, size.y, size.z) * 0.58
    return center, size, max(0.18, radius)


def append_base_body(base_blend: Path, rig_col: bpy.types.Collection) -> list[bpy.types.Object]:
    """Append base body meshes from --base-body with subtle clay override so part alignment pops cleanly."""
    appended = []
    with bpy.data.libraries.load(str(base_blend), link=False) as (data_from, data_to):
        data_to.objects = [n for n in data_from.objects]
    ghost_mat = bpy.data.materials.new("_GhostBaseBodyMat")
    bsdf = ghost_mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.19, 0.20, 0.22, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.78
    for o in data_to.objects:
        if o is None:
            continue
        if o.type == "MESH":
            rig_col.objects.link(o)
            o.data.materials.clear()
            o.data.materials.append(ghost_mat)
            appended.append(o)
    return appended


def render_views(
    scene: bpy.types.Scene,
    target: Vector,
    size: Vector,
    radius: float,
    views: list[str],
    out_dir: Path,
    rig_col: bpy.types.Collection,
    lens_mode: str = "ortho",
    xray: bool = False,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cam_data = bpy.data.cameras.new("_PreviewCam")
    cam_obj = bpy.data.objects.new("_PreviewCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj

    # Standard character directions: -Y front, +Y back, +X char LEFT, -X char RIGHT
    span_z = max(0.28, size.z)
    span_w = max(0.28, max(size.x, size.y))
    ortho_scale = max(span_z * 1.18, span_w * 1.18)

    if lens_mode == "50":
        cam_data.type = "PERSP"
        cam_data.lens = 50.0
        cam_data.sensor_width = 36.0
        hfov = 2.0 * math.atan((cam_data.sensor_width * 0.5) / cam_data.lens)
        dist = (ortho_scale * 0.5) / math.tan(hfov * 0.5)
    else:
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = ortho_scale
        dist = max(3.6, ortho_scale * 2.4)

    cam_data.clip_start = 0.02
    cam_data.clip_end = 100.0

    # View table: (offset_dir, target_override, scale_mult)
    view_defs = {
        "front": (Vector((0.0, -1.0, 0.0)), target, 1.0),
        "back": (Vector((0.0, 1.0, 0.0)), target, 1.0),
        "left": (Vector((1.0, 0.0, 0.0)), target, 1.0),    # looking AT character LEFT side (+X)
        "right": (Vector((-1.0, 0.0, 0.0)), target, 1.0),  # looking AT character RIGHT side (-X)
        "three_quarter": (Vector((-0.42, -0.91, 0.05)).normalized(), target, 1.0),
        "closeup": (
            Vector((-0.24, -0.96, 0.14)).normalized(),
            Vector((target.x, target.y, target.z + size.z * 0.24)),
            0.52,
        ),
    }

    written = []
    for vname in views:
        vkey = vname.strip().lower()
        if vkey not in view_defs:
            print(f"[render_preview] WARN: unknown view '{vkey}', skipping")
            continue
        vdir, vtgt, smult = view_defs[vkey]
        if cam_data.type == "ORTHO":
            cam_data.ortho_scale = ortho_scale * smult
            d = dist
        else:
            d = dist * smult
        cam_obj.location = vtgt + vdir * d
        cam_obj.rotation_euler = (vtgt - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()

        out_path = out_dir / f"{vkey}.png"
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        written.append(out_path)
        print(f"[render_preview] Rendered {out_path}")

    if xray:
        # Render translucent X-ray overlay pass showing internal armature bones & mesh overlap
        floor = bpy.data.objects.get("_PreviewFloor")
        if floor:
            floor.hide_render = True
        orig_mats = {}
        xray_mat = bpy.data.materials.new("_XRayMat")
        nt = xray_mat.node_tree
        nt.nodes.clear()
        out_n = nt.nodes.new("ShaderNodeOutputMaterial")
        mix = nt.nodes.new("ShaderNodeMixShader")
        transp = nt.nodes.new("ShaderNodeBsdfTransparent")
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Color"].default_value = (0.35, 0.72, 1.0, 1.0)
        emit.inputs["Strength"].default_value = 1.0
        mix.inputs["Fac"].default_value = 0.28
        nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
        nt.links.new(emit.outputs["Emission"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out_n.inputs["Surface"])

        for o in bpy.data.objects:
            if o.type == "MESH" and not o.hide_render and o.name != "_PreviewFloor":
                orig_mats[o.name] = [s.material for s in o.material_slots]
                o.data.materials.clear()
                o.data.materials.append(xray_mat)
        # Visualize armature bones as glowing orange octahedral/stick proxies for X-Ray audit
        bone_mat = bpy.data.materials.new("_XRayBoneMat")
        bnt = bone_mat.node_tree
        bnt.nodes.clear()
        bout = bnt.nodes.new("ShaderNodeOutputMaterial")
        bemit = bnt.nodes.new("ShaderNodeEmission")
        bemit.inputs["Color"].default_value = (1.0, 0.45, 0.08, 1.0)
        bemit.inputs["Strength"].default_value = 3.5
        bnt.links.new(bemit.outputs["Emission"], bout.inputs["Surface"])

        for arm in [o for o in bpy.data.objects if o.type == "ARMATURE" and not o.hide_render]:
            for bone in arm.data.bones:
                p0 = arm.matrix_world @ bone.head_local
                p1 = arm.matrix_world @ bone.tail_local
                dv = p1 - p0
                if dv.length < 1e-4:
                    continue
                bpy.ops.mesh.primitive_cone_add(
                    vertices=4,
                    radius1=max(0.005, dv.length * 0.08),
                    radius2=0.002,
                    depth=dv.length,
                    location=(p0 + p1) * 0.5,
                )
                proxy = bpy.context.active_object
                proxy.rotation_euler = dv.normalized().to_track_quat("Z", "X").to_euler()
                proxy.data.materials.append(bone_mat)
                for c in list(proxy.users_collection):
                    c.objects.unlink(proxy)
                rig_col.objects.link(proxy)

        cam_data.ortho_scale = ortho_scale
        cam_obj.location = target + Vector((0.0, -1.0, 0.0)) * dist
        cam_obj.rotation_euler = (target - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
        xp = out_dir / "xray_front.png"
        scene.render.filepath = str(xp)
        bpy.ops.render.render(write_still=True)
        written.append(xp)
        print(f"[render_preview] Rendered {xp}")
    return written


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True, help="Input .blend file")
    ap.add_argument("--collection", default=None, help="Collection to render (all renderable if omitted)")
    ap.add_argument("--out-dir", required=True, help="Output directory for PNG views")
    ap.add_argument("--views", default="front,back,left,right,three_quarter,closeup")
    ap.add_argument("--base-body", default=None, help="Optional base_body.blend overlaid as subtle grey reference")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--res", type=int, default=768)
    ap.add_argument("--lens", choices=["ortho", "50"], default="ortho")
    ap.add_argument("--xray", action="store_true")
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    blend_path = Path(args.blend)
    out_dir = Path(args.out_dir)

    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    scene = bpy.context.scene
    setup_cycles_agx(scene, samples=args.samples, res=args.res)

    if args.collection:
        target_col = bpy.data.collections.get(args.collection)
        if target_col is None:
            raise ValueError(f"Collection '{args.collection}' not found in {blend_path}")
        col_objs = set(target_col.all_objects)
        for o in bpy.data.objects:
            if o.type == "MESH":
                o.hide_render = o not in col_objs
        focus_objs = [o for o in col_objs if o.type == "MESH" and not o.hide_render]
    else:
        focus_objs = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]

    center, size, radius = compute_bounds(focus_objs)
    rig_col = setup_studio_world_and_lights(scene, center, radius)

    if args.base_body:
        bb_path = Path(args.base_body)
        if bb_path.exists():
            append_base_body(bb_path, rig_col)

    views = [v.strip() for v in args.views.split(",") if v.strip()]
    render_views(scene, center, size, radius, views, out_dir, rig_col, lens_mode=args.lens, xray=args.xray)


if __name__ == "__main__":
    main()
