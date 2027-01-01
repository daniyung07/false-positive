"""Dedicated Cycles CPU preview renderer for Elena Vance 01_head_face_ponytail (7 individual proof shots).

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/elena_vance_aaa/parts/01_head_face_ponytail/render_head_previews.py -- \
      [--draft] [--views front,three_quarter,left_profile,right_profile,back,eyes_macro,ponytail_clearance]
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
BLEND_PATH = PART_DIR / "head_face_ponytail.blend"
BASE_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
META_PATH = PART_DIR / "metadata.json"
OUT_DIR = PART_DIR / "previews"

sys.path.insert(0, str(ASSET_DIR / "scripts"))
import render_preview  # noqa: E402


def _add_canister_plane_indicator(rig_col: bpy.types.Collection) -> bpy.types.Object:
    """Temporary studio-only thin translucent reference plane at Y=0.140 m for ponytail_clearance proof shot."""
    bm_mesh = bpy.data.meshes.new("_CanisterDatumPlane")
    verts = [
        (-0.14, 0.140, 1.38),
        (0.14, 0.140, 1.38),
        (0.14, 0.140, 1.66),
        (-0.14, 0.140, 1.66),
    ]
    bm_mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
    bm_mesh.update()
    obj = bpy.data.objects.new("_CanisterDatumPlane", bm_mesh)
    rig_col.objects.link(obj)
    mat = bpy.data.materials.new("_CanisterDatumMat")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.95, 0.65, 0.15, 1.0)
    em.inputs["Strength"].default_value = 0.70
    mix.inputs["Fac"].default_value = 0.09
    nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
    nt.links.new(em.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    obj.data.materials.append(mat)
    obj.hide_render = True
    return obj


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true", help="576px / 28 spp fast iteration")
    ap.add_argument("--final", action="store_true", help="768px / 48 spp proof shots")
    ap.add_argument("--hero", action="store_true", help="1024px / 56 spp crisp proof shots")
    ap.add_argument(
        "--views",
        default="front,three_quarter,left_profile,right_profile,back,eyes_macro,ponytail_clearance",
    )
    args = ap.parse_args(argv)

    if args.draft:
        res, spp = 576, 28
    elif args.hero:
        res, spp = 1024, 56
    else:
        res, spp = 768, 48

    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    scene = bpy.context.scene
    render_preview.setup_cycles_agx(scene, samples=spp, res=res)

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    lm = meta["landmarks_m"]
    eye_l = Vector(lm["eye_L"])
    head_mid = Vector((0.0, 0.015, 1.612))
    rig_col = render_preview.setup_studio_world_and_lights(scene, head_mid, 0.24)

    # Ghosted Part 00 shoulders/upper-back cleanly bisected at Z=1.425m (ZERO z-fighting, clean cut edge!)
    ghost_objs = []
    if BASE_BLEND.exists():
        import bmesh as _bm
        ghost_objs = render_preview.append_base_body(BASE_BLEND, rig_col)
        for go in ghost_objs:
            go.hide_render = True
            if go.name == "Elena_BaseBody":
                bm_g = _bm.new()
                bm_g.from_mesh(go.data)
                _bm.ops.bisect_plane(
                    bm_g,
                    geom=list(bm_g.verts) + list(bm_g.edges) + list(bm_g.faces),
                    dist=1e-5,
                    plane_co=Vector((0.0, 0.0, 1.400)),
                    plane_no=Vector((0.0, 0.0, 1.0)),
                    clear_outer=True,
                    clear_inner=False,
                )
                bm_g.to_mesh(go.data)
                bm_g.free()
                go.data.update()
    datum_plane = _add_canister_plane_indicator(rig_col)

    cam_data = bpy.data.cameras.new("_HeadCam")
    cam_obj = bpy.data.objects.new("_HeadCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_data.type = "PERSP"
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.01
    cam_data.clip_end = 50.0

    eyes_tgt = Vector((0.0, eye_l.y - 0.008, eye_l.z + 0.006))
    clear_tgt = Vector((0.0, 0.090, 1.576))

    # (camera_pos, target, lens_mm, show_clearance_overlays)
    view_table = {
        "front": (head_mid + Vector((0.0, -1.16, 0.02)), head_mid, 85.0, False),
        "three_quarter": (head_mid + Vector((-0.56, -1.02, 0.05)), head_mid, 85.0, False),
        "left_profile": (head_mid + Vector((1.16, 0.01, 0.02)), head_mid, 85.0, False),
        "right_profile": (head_mid + Vector((-1.16, 0.01, 0.02)), head_mid, 85.0, False),
        "back": (head_mid + Vector((0.0, 1.18, 0.03)), head_mid, 85.0, False),
        "eyes_macro": (eyes_tgt + Vector((-0.08, -0.36, 0.01)), eyes_tgt, 85.0, False),
        "ponytail_clearance": (clear_tgt + Vector((0.86, 0.00, 0.01)), clear_tgt, 85.0, True),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    req = [v.strip() for v in args.views.split(",") if v.strip()]
    for name in req:
        if name not in view_table:
            print(f"[render_head_previews] WARN unknown view '{name}'")
            continue
        pos, tgt, lens, show_clr = view_table[name]
        for go in ghost_objs:
            # Show ONLY shoulders/back/neck body reference (not duplicate eyes/teeth/head overlapping skin!)
            go.hide_render = (not show_clr) or (go.name != "Elena_BaseBody")
        datum_plane.hide_render = not show_clr
        cam_data.lens = lens
        cam_obj.location = pos
        cam_obj.rotation_euler = (tgt - pos).normalized().to_track_quat("-Z", "Y").to_euler()
        out_p = OUT_DIR / f"{name}.png"
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        print(f"[render_head_previews] Rendered {out_p} ({res}px/{spp}spp)")


if __name__ == "__main__":
    main()
