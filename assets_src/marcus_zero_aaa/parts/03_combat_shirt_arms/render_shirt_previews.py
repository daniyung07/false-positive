"""Render standardized Cycles CPU + OIDN + AgX - Punchy proof views for 03_combat_shirt_arms.

Renders ALL 9 required individual PNGs into ./previews/:
  - front.png, back.png, left.png, right.png, three_quarter.png
  - closeup_sleeve_patch_left.png
  - closeup_bandage_left.png
  - closeup_forearm_right.png
  - closeup_collar.png
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
BLEND_PATH = PART_DIR / "combat_shirt_arms.blend"
BASE_BODY_PATH = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUT_DIR = PART_DIR / "previews"

sys.path.insert(0, str(SCRIPTS_DIR))
import render_preview as rp  # noqa: E402


def append_subtle_base_body(rig_col: bpy.types.Collection) -> list[bpy.types.Object]:
    """Append base_body head/neck/hands/legs strictly for seam-alignment visual context during render."""
    with bpy.data.libraries.load(str(BASE_BODY_PATH), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if n in ("Marcus_BaseBody", "Marcus_Eyes")]
    ghost_mat = bpy.data.materials.new("_GhostSkinCtx")
    bsdf = ghost_mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        # Neutral darker slate clay so shirt colors & bare forearm skin stand out crisply
        bsdf.inputs["Base Color"].default_value = (0.14, 0.145, 0.155, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.82
    import bmesh
    out = []
    for o in dt.objects:
        if o is None or o.type != "MESH":
            continue
        rig_col.objects.link(o)
        # Hide raw hm08 sagging right arm (per #14) strictly inside temporary preview ghost context
        if o.name == "Marcus_BaseBody":
            bm = bmesh.new()
            bm.from_mesh(o.data)
            rm = [v for v in bm.verts if v.co.x < -0.25 and v.co.z > 1.38]
            if rm:
                bmesh.ops.delete(bm, geom=rm, context="VERTS")
            bm.to_mesh(o.data)
            bm.free()
        o.data.materials.clear()
        o.data.materials.append(ghost_mat)
        out.append(o)
    return out


def render_shot(
    scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    cam_data: bpy.types.Camera,
    name: str,
    target: Vector,
    view_dir: Vector,
    ortho_scale: float,
    res: int = 768,
    samples: int = 24,
    persp_lens: float | None = None,
) -> Path:
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.cycles.samples = samples
    vdir = view_dir.normalized()
    if persp_lens is not None:
        cam_data.type = "PERSP"
        cam_data.lens = persp_lens
        cam_data.sensor_width = 36.0
        hfov = 2.0 * math.atan(18.0 / persp_lens)
        dist = (ortho_scale * 0.5) / math.tan(hfov * 0.5)
    else:
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = ortho_scale
        dist = max(2.2, ortho_scale * 2.5)
    cam_obj.location = target + vdir * dist
    cam_obj.rotation_euler = (target - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
    out_path = OUT_DIR / f"{name}.png"
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    print(f"[render_shirt_previews] Wrote {out_path}")
    return out_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    scene = bpy.context.scene
    rp.setup_cycles_agx(scene, samples=28, res=768)

    focus_objs = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    center, size, radius = rp.compute_bounds(focus_objs)
    rig_col = rp.setup_studio_world_and_lights(scene, Vector((0.0, 0.0, 1.32)), max(0.85, radius))

    floor = bpy.data.objects.get("_PreviewFloor")
    if floor:
        floor.hide_render = True

    ctx_objs = append_subtle_base_body(rig_col)

    cam_data = bpy.data.cameras.new("_ShirtCam")
    cam_data.clip_start = 0.01
    cam_data.clip_end = 50.0
    cam_obj = bpy.data.objects.new("_ShirtCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj

    closeups_only = "--closeups-only" in sys.argv
    v3_polish = "--v3-polish" in sys.argv
    v4_qa = "--v4-qa" in sys.argv
    v5_skin = "--v5-skin" in sys.argv
    torso_mid = Vector((0.0, 0.0, 1.33))
    if not closeups_only and not v5_skin:
        render_shot(scene, cam_obj, cam_data, "front", torso_mid, Vector((0.0, -1.0, 0.02)), 1.72, res=896, samples=28)
        if not v3_polish:
            render_shot(scene, cam_obj, cam_data, "back", torso_mid, Vector((0.0, 1.0, 0.02)), 1.72, res=896, samples=28)
        if not v3_polish and not v4_qa:
            render_shot(scene, cam_obj, cam_data, "left", Vector((0.20, 0.0, 1.35)), Vector((1.0, -0.18, 0.04)), 1.28, res=768, samples=24)
            render_shot(scene, cam_obj, cam_data, "right", Vector((-0.20, 0.0, 1.35)), Vector((-1.0, -0.18, 0.04)), 1.28, res=768, samples=24)
            render_shot(scene, cam_obj, cam_data, "three_quarter", torso_mid, Vector((-0.44, -0.89, 0.08)), 1.65, res=896, samples=28, persp_lens=50.0)

    render_shot(
        scene, cam_obj, cam_data, "closeup_collar",
        Vector((0.0, -0.01, 1.545)), Vector((-0.26, -0.95, 0.16)), 0.36, res=768, samples=32, persp_lens=65.0,
    )

    for o in ctx_objs:
        o.hide_render = True

    if not v3_polish and not v5_skin:
        render_shot(
            scene, cam_obj, cam_data, "closeup_sleeve_patch_left",
            Vector((0.325, -0.005, 1.560)), Vector((0.12, -0.16, 0.98)), 0.24, res=768, samples=32, persp_lens=70.0,
        )
    render_shot(
        scene, cam_obj, cam_data, "closeup_bandage_left",
        Vector((0.660, 0.002, 1.520)), Vector((0.06, -0.86, 0.50)), 0.28, res=768, samples=32, persp_lens=65.0,
    )
    render_shot(
        scene, cam_obj, cam_data, "closeup_forearm_right",
        Vector((-0.660, 0.002, 1.520)), Vector((-0.06, -0.86, 0.50)), 0.28, res=768, samples=32, persp_lens=65.0,
    )

    print("[render_shirt_previews] All 9 individual full-res PNGs complete!")


if __name__ == "__main__":
    main()
