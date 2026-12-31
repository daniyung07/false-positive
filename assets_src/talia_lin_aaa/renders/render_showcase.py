"""AAA Cycles CPU Studio Showcase, Macro, X-Ray, Pose & Public GLB Roundtrip Render Suite
for #04 Dr. Talia "Doc" Lin (1.68 m bare skull crown / ~1.70 m hooded crown).

Matches refs/{front,three_quarter,left_profile,back}.jpg dark charcoal seamless cyclorama
(#121315) with calibrated telephoto framing, 5-light studio softbox rig rotated per camera
azimuth, Cycles CPU + OpenImageDenoise (RGB_ALBEDO_NORMAL), AgX - Punchy color management,
max_bounces = 8, transparent_max_bounces = 16 (24 in X-Ray), and emission_sampling = "NONE"
so clear polycarbonate safety glasses, dark-alpha eye corneas, feathered brows/lashes/bangs,
and X-Ray bone shells render crystal-clear without black ray cutoff.

Blender 5.3.1 compatible ONLY (no scene.use_nodes, no scene.node_tree, no mat.use_nodes,
no BLENDER_EEVEE_NEXT, no action.fcurves, no mesh.use_auto_smooth). Ends with os._exit(0)
after flushing stdout/stderr to avoid headless EGL teardown hangs.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \\
      --background --python assets_src/talia_lin_aaa/renders/render_showcase.py -- \\
      --mode {all,turnarounds,closeups,xray,pose,roundtrip} \\
      [--views render_01_front,render_05_closeup_head_glasses_n95_hood] \\
      [--res 1024] [--samples-hero 72] [--samples-fast 56]
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Iterable

import bmesh
import bpy
from mathutils import Vector

# Repository-relative default paths (Dr. Talia "Doc" Lin AAA)
RENDERS_DIR = Path(__file__).resolve().parent
ASSET_ROOT = RENDERS_DIR.parent
REPO_ROOT = ASSET_ROOT.parent.parent
DIST_DIR = ASSET_ROOT / "dist"
DEFAULT_MASTER_BLEND = DIST_DIR / "talia_lin_master.blend"
DEFAULT_POSE_BLEND = DIST_DIR / "talia_lin_pose_test.blend"
DEFAULT_PUBLIC_GLB = REPO_ROOT / "public" / "assets" / "models" / "talia_lin_aaa.glb"
MANIFEST_PATH = RENDERS_DIR / "render_manifest.json"

STUDIO_COL_NAME = "_ShowcaseStudioRig"

# Canonical #04 Dr. Talia "Doc" Lin stature & anatomical landmarks (blueprint.json + parts/*/metadata.json)
TALIA_BARE_CROWN_Z = 1.680
TALIA_HOODED_CROWN_Z = 1.700
TALIA_HIPS_Z = 0.899
TALIA_HEAD_Z = 1.566
TALIA_KNEE_Z = 0.475

# Exact matched pad for render_01_front & render_12_glb_roundtrip_front so PIL diff is 1:1 aligned
FRONT_FRAME_PAD = 1.12


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _hex_to_linear(hex_str: str) -> tuple[float, float, float]:
    h = hex_str.lstrip("#")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals)


def _new_material(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    # Blender 5.3.1 materials natively expose node_tree without calling deprecated use_nodes.
    return bpy.data.materials.new(name=name)


def _clear_existing_lights_and_cams(scene: bpy.types.Scene) -> None:
    """Disable any stray lights or cameras stored inside the asset .blend."""
    for obj in list(bpy.data.objects):
        if obj.type in {"LIGHT", "CAMERA"}:
            obj.hide_render = True
            obj.hide_viewport = True


def _get_or_create_studio_col(scene: bpy.types.Scene) -> bpy.types.Collection:
    old = bpy.data.collections.get(STUDIO_COL_NAME)
    if old is not None:
        for obj in list(old.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(old)
    col = bpy.data.collections.new(STUDIO_COL_NAME)
    scene.collection.children.link(col)
    return col


def setup_cycles_agx(
    scene: bpy.types.Scene,
    samples: int,
    res: int,
    adaptive_threshold: float = 0.032,
    transparent_max_bounces: int = 16,
    persistent_data: bool = True,
) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.render.threads_mode = "AUTO"
    scene.cycles.samples = int(samples)
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = float(adaptive_threshold)
    if hasattr(scene.cycles, "adaptive_min_samples"):
        scene.cycles.adaptive_min_samples = min(16, int(samples))
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    if hasattr(scene.cycles, "denoising_input_passes"):
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"

    # Mandatory bounce floors for clear polycarbonate safety glasses, dark-alpha corneas,
    # feathered brows/lashes/bangs, and X-Ray bone shells.
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = max(16, int(transparent_max_bounces))
    scene.cycles.volume_bounces = 0
    scene.cycles.sample_clamp_direct = 8.0
    scene.cycles.sample_clamp_indirect = 4.0

    if hasattr(scene.cycles, "emission_sampling"):
        try:
            scene.cycles.emission_sampling = "NONE"
        except Exception:
            pass

    scene.render.resolution_x = int(res)
    scene.render.resolution_y = int(res)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = False
    scene.render.use_persistent_data = bool(persistent_data)

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except TypeError:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


def build_studio_world(scene: bpy.types.Scene, hex_color: str = "#121315", strength: float = 0.36) -> None:
    world = bpy.data.worlds.get("_ShowcaseWorld") or bpy.data.worlds.new("_ShowcaseWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (*_hex_to_linear(hex_color), 1.0)
    bg.inputs["Strength"].default_value = float(strength)
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def build_cyclorama(col: bpy.types.Collection, z_floor: float = 0.0) -> bpy.types.Object:
    """Large 360-deg seamless curved dark charcoal cyclorama dish (flat matte floor catching soft shadows)."""
    mesh = bpy.data.meshes.new("_ShowcaseCycloramaMesh")
    bm = bmesh.new()

    segs_u = 72
    r_flat = 8.0
    r_curve = 4.5
    curve_steps = 18
    wall_top_z = 14.0

    profile: list[tuple[float, float]] = [(0.35, z_floor), (2.2, z_floor), (5.0, z_floor), (r_flat, z_floor)]
    for i in range(1, curve_steps + 1):
        ang = (math.pi * 0.5) * (i / curve_steps)
        r = r_flat + r_curve * math.sin(ang)
        z = z_floor + r_curve * (1.0 - math.cos(ang))
        profile.append((r, z))
    profile.append((r_flat + r_curve, z_floor + wall_top_z))

    rings = []
    center_v = bm.verts.new((0.0, 0.0, z_floor))
    for r, z in profile:
        ring = []
        for s in range(segs_u):
            theta = (2.0 * math.pi * s) / segs_u
            ring.append(bm.verts.new((r * math.cos(theta), r * math.sin(theta), z)))
        rings.append(ring)

    first_ring = rings[0]
    for s in range(segs_u):
        s_next = (s + 1) % segs_u
        bm.faces.new((center_v, first_ring[s], first_ring[s_next]))

    for ri in range(len(rings) - 1):
        r0 = rings[ri]
        r1 = rings[ri + 1]
        for s in range(segs_u):
            s_next = (s + 1) % segs_u
            bm.faces.new((r0[s], r1[s], r1[s_next], r0[s_next]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bm.faces[0].normal.z < 0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)

    for f in bm.faces:
        f.smooth = True

    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("_ShowcaseCyclorama", mesh)
    col.objects.link(obj)

    mat = _new_material("_ShowcaseCycloramaMat")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*_hex_to_linear("#16171A"), 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.90
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.08
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    obj.data.materials.append(mat)
    return obj


def build_xray_floor_grid(col: bpy.types.Collection, z_floor: float = 0.0) -> bpy.types.Object:
    """Subtle emissive reference grid at Z=0.000m for X-Ray flat boot-grounding audit."""
    mesh = bpy.data.meshes.new("_XRayFloorGridMesh")
    bm = bmesh.new()

    half = 1.6
    step = 0.2
    thick = 0.0018
    n = int(round((half * 2.0) / step))
    for i in range(n + 1):
        coord = -half + i * step
        v0 = bm.verts.new((-half, coord - thick, z_floor))
        v1 = bm.verts.new((half, coord - thick, z_floor))
        v2 = bm.verts.new((half, coord + thick, z_floor))
        v3 = bm.verts.new((-half, coord + thick, z_floor))
        bm.faces.new((v0, v1, v2, v3))

        v4 = bm.verts.new((coord - thick, -half, z_floor))
        v5 = bm.verts.new((coord + thick, -half, z_floor))
        v6 = bm.verts.new((coord + thick, half, z_floor))
        v7 = bm.verts.new((coord - thick, half, z_floor))
        bm.faces.new((v4, v5, v6, v7))

    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("_XRayFloorGrid", mesh)
    col.objects.link(obj)
    mat = _new_material("_XRayFloorGridMat")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (0.28, 0.56, 0.78, 1.0)
    emit.inputs["Strength"].default_value = 0.85
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    obj.data.materials.append(mat)
    return obj


def _make_area_light(
    col: bpy.types.Collection,
    name: str,
    size_x: float,
    size_y: float,
    color: tuple[float, float, float],
    spread_deg: float = 120.0,
) -> bpy.types.Object:
    ldata = bpy.data.lights.new(name=name, type="AREA")
    ldata.shape = "RECTANGLE"
    ldata.size = float(size_x)
    ldata.size_y = float(size_y)
    ldata.color = color
    if hasattr(ldata, "spread"):
        ldata.spread = math.radians(spread_deg)
    obj = bpy.data.objects.new(name=name, object_data=ldata)
    col.objects.link(obj)
    return obj


def build_studio_lights(col: bpy.types.Collection) -> dict[str, bpy.types.Object]:
    """5-light studio softbox rig calibrated to Talia refs/*.jpg (off-white Tyvek highlight headroom)."""
    return {
        "key": _make_area_light(col, "_KeySoftbox", 1.50, 2.10, (1.0, 0.97, 0.93), spread_deg=140.0),
        "fill": _make_area_light(col, "_FillSoftbox", 2.60, 2.80, (0.86, 0.92, 1.0), spread_deg=155.0),
        "rim": _make_area_light(col, "_RimStrip", 0.75, 1.95, (0.96, 0.98, 1.0), spread_deg=125.0),
        "kick": _make_area_light(col, "_KickerStrip", 0.75, 1.75, (0.94, 0.97, 1.0), spread_deg=130.0),
        "top": _make_area_light(col, "_TopHairFill", 1.70, 1.40, (0.98, 0.98, 1.0), spread_deg=145.0),
    }


def aim_studio_lights(
    lights: dict[str, bpy.types.Object],
    target: Vector,
    cam_pos: Vector,
    d_light: float,
    key_elev_fac: float = 0.54,
    key_mult: float = 0.92,
    key_side_fac: float = 0.56,
    portrait_mode: bool = False,
) -> None:
    """Position lights relative to camera azimuth; slightly controlled key protects off-white Tyvek texture."""
    to_cam_xy = Vector((cam_pos.x - target.x, cam_pos.y - target.y, 0.0))
    if to_cam_xy.length < 1e-5:
        to_cam_xy = Vector((0.0, -1.0, 0.0))
    to_cam_xy.normalize()
    fwd_xy = -to_cam_xy
    up = Vector((0.0, 0.0, 1.0))
    cam_right = fwd_xy.cross(up).normalized()
    cam_left = -cam_right

    scale_e = (d_light / 3.2) ** 2 * key_mult
    key_fwd_fac = math.sqrt(max(0.04, 1.0 - key_side_fac * key_side_fac))

    if portrait_mode:
        # Soft butterfly/Rembrandt key catching clear polycarbonate glasses reflections, N95 contours & skin pores
        fill_vec = (to_cam_xy * 0.72 + cam_right * 0.68 + up * 0.14).normalized() * (d_light * 1.15)
        top_vec = (-to_cam_xy * 0.20 + up * 1.0).normalized() * (d_light * 0.96)
        lights["key"].data.size, lights["key"].data.size_y = 1.65, 1.80
        lights["fill"].data.size, lights["fill"].data.size_y = 2.50, 2.20
        key_e, fill_e, top_e = 148.0 * scale_e, 72.0 * scale_e, 38.0 * scale_e
    else:
        fill_vec = (to_cam_xy * 0.64 + cam_right * 0.77 + up * 0.24).normalized() * (d_light * 1.12)
        top_vec = (to_cam_xy * 0.14 + up * 1.0).normalized() * (d_light * 0.95)
        lights["key"].data.size, lights["key"].data.size_y = 1.50, 2.10
        lights["fill"].data.size, lights["fill"].data.size_y = 2.60, 2.80
        key_e, fill_e, top_e = 152.0 * scale_e, 72.0 * scale_e, 36.0 * scale_e

    specs = {
        "key": (
            (to_cam_xy * key_fwd_fac + cam_left * key_side_fac + up * key_elev_fac).normalized() * d_light,
            key_e,
        ),
        "fill": (fill_vec, fill_e),
        "rim": (
            (-to_cam_xy * 0.72 + cam_right * 0.56 + up * 0.66).normalized() * (d_light * 0.96),
            195.0 * scale_e,
        ),
        "kick": (
            (-to_cam_xy * 0.76 + cam_left * 0.58 + up * 0.46).normalized() * (d_light * 1.04),
            102.0 * scale_e,
        ),
        "top": (top_vec, top_e),
    }

    for k, (offset, energy) in specs.items():
        lobj = lights[k]
        lobj.location = target + offset
        aim_dir = (target - lobj.location).normalized()
        lobj.rotation_euler = aim_dir.to_track_quat("-Z", "Y").to_euler()
        lobj.data.energy = float(energy)


def _is_effectively_hidden_render(obj: bpy.types.Object) -> bool:
    if obj.hide_render:
        return True
    if obj.users_collection:
        if all(col.hide_render for col in obj.users_collection):
            return True
    return False


def get_renderable_asset_meshes() -> list[bpy.types.Object]:
    out = []
    studio_col = bpy.data.collections.get(STUDIO_COL_NAME)
    studio_objs = set(studio_col.all_objects) if studio_col else set()
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj in studio_objs:
            continue
        if obj.name.startswith("_Showcase") or obj.name.startswith("_XRay"):
            continue
        if _is_effectively_hidden_render(obj):
            continue
        out.append(obj)
    return out


def get_matching_meshes(
    col_keywords: tuple[str, ...],
    obj_keywords: tuple[str, ...] = (),
) -> list[bpy.types.Object]:
    """Find renderable asset meshes matching collection or object name substrings."""
    studio_col = bpy.data.collections.get(STUDIO_COL_NAME)
    studio_objs = set(studio_col.all_objects) if studio_col else set()
    ckws = [k.upper() for k in col_keywords]
    okws = [k.upper() for k in obj_keywords]
    matched: list[bpy.types.Object] = []
    seen: set[str] = set()

    if ckws:
        for col in bpy.data.collections:
            cname = col.name.upper()
            if any(k in cname for k in ckws):
                for obj in col.all_objects:
                    if (
                        obj.type == "MESH"
                        and obj not in studio_objs
                        and obj.name not in seen
                        and not _is_effectively_hidden_render(obj)
                    ):
                        matched.append(obj)
                        seen.add(obj.name)

    if okws:
        for obj in get_renderable_asset_meshes():
            if obj.name in seen:
                continue
            oname = obj.name.upper()
            if any(k in oname for k in okws):
                matched.append(obj)
                seen.add(obj.name)

    return matched


def compute_bounds(objs: Iterable[bpy.types.Object]) -> tuple[Vector, Vector, Vector, Vector]:
    """Return (min_v, max_v, center, size) across evaluated depsgraph world bounding boxes."""
    deps = bpy.context.evaluated_depsgraph_get()
    pts: list[Vector] = []
    for obj in objs:
        ev = obj.evaluated_get(deps)
        mw = ev.matrix_world
        for corner in ev.bound_box:
            pts.append(mw @ Vector(corner))
    if not pts:
        mn = Vector((-0.836, -0.199, 0.0))
        mx = Vector((0.836, 0.302, TALIA_HOODED_CROWN_Z))
        return mn, mx, (mn + mx) * 0.5, mx - mn
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return mn, mx, (mn + mx) * 0.5, mx - mn


def compute_camera_distance(span: float, lens_mm: float, sensor_width_mm: float = 36.0) -> float:
    hfov = 2.0 * math.atan((sensor_width_mm * 0.5) / lens_mm)
    return (span * 0.5) / math.tan(hfov * 0.5)


def setup_camera(col: bpy.types.Collection) -> bpy.types.Object:
    cdata = bpy.data.cameras.new("_ShowcaseCam")
    cdata.sensor_width = 36.0
    cdata.clip_start = 0.03
    cdata.clip_end = 80.0
    cobj = bpy.data.objects.new("_ShowcaseCam", cdata)
    col.objects.link(cobj)
    return cobj


def render_shot(
    scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    lights: dict[str, bpy.types.Object],
    target: Vector,
    view_dir: Vector,
    frame_span: float,
    lens_mm: float,
    out_path: Path,
    source_file: Path,
    d_light: float,
    key_elev_fac: float = 0.54,
    key_mult: float = 0.92,
    min_cam_dist: float = 0.0,
    key_side_fac: float = 0.56,
    portrait_mode: bool = False,
) -> dict:
    cam_obj.data.type = "PERSP"
    cam_obj.data.lens = float(lens_mm)
    dist = max(min_cam_dist, compute_camera_distance(frame_span, lens_mm, cam_obj.data.sensor_width))
    vdir = view_dir.normalized()
    cam_pos = target + vdir * dist
    cam_obj.location = cam_pos
    cam_obj.rotation_euler = (target - cam_pos).normalized().to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj

    aim_studio_lights(
        lights,
        target,
        cam_pos,
        d_light=d_light,
        key_elev_fac=key_elev_fac,
        key_mult=key_mult,
        key_side_fac=key_side_fac,
        portrait_mode=portrait_mode,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out_path)
    t0 = time.monotonic()
    bpy.ops.render.render(write_still=True)
    elapsed = time.monotonic() - t0
    size_bytes = out_path.stat().st_size if out_path.exists() else 0
    print(
        f"[render_showcase] SAVED {out_path} "
        f"(lens={lens_mm:.0f}mm, dist={dist:.2f}m, span={frame_span:.2f}m, "
        f"spp={scene.cycles.samples}, tb={scene.cycles.transparent_max_bounces}, "
        f"{elapsed:.1f}s, {size_bytes}B)"
    )
    return {
        "name": out_path.stem,
        "filename": out_path.name,
        "path": str(out_path),
        "source_file": str(source_file),
        "resolution": [int(scene.render.resolution_x), int(scene.render.resolution_y)],
        "samples": int(scene.cycles.samples),
        "adaptive_threshold": round(float(scene.cycles.adaptive_threshold), 4),
        "max_bounces": int(scene.cycles.max_bounces),
        "transparent_max_bounces": int(scene.cycles.transparent_max_bounces),
        "emission_sampling": str(getattr(scene.cycles, "emission_sampling", "UNKNOWN")),
        "lens_mm": round(float(lens_mm), 2),
        "dist_m": round(float(dist), 4),
        "span_m": round(float(frame_span), 4),
        "target_xyz": [round(float(target.x), 4), round(float(target.y), 4), round(float(target.z), 4)],
        "view_dir": [round(float(vdir.x), 4), round(float(vdir.y), 4), round(float(vdir.z), 4)],
        "elapsed_sec": round(float(elapsed), 3),
        "file_bytes": int(size_bytes),
        "timestamp_utc": _utc_now_iso(),
    }


def find_armature() -> bpy.types.Object | None:
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    for a in arms:
        if "TALIA" in a.name.upper():
            return a
    return arms[0] if arms else None


def get_bone_world_head_tail(arm: bpy.types.Object, bone_name: str) -> tuple[Vector, Vector] | None:
    pbone = arm.pose.bones.get(bone_name)
    if pbone is not None:
        return arm.matrix_world @ pbone.head, arm.matrix_world @ pbone.tail
    bone = arm.data.bones.get(bone_name)
    if bone is not None:
        return arm.matrix_world @ bone.head_local, arm.matrix_world @ bone.tail_local
    return None


def _compute_full_frame_span(mn: Vector, mx: Vector, view_dir: Vector, pad: float = 1.12) -> float:
    """Project all 8 bbox corners onto camera right/up axes for exact tight square framing."""
    v = view_dir.normalized()
    fwd = -v
    world_up = Vector((0.0, 0.0, 1.0))
    if abs(fwd.dot(world_up)) > 0.96:
        world_up = Vector((0.0, 1.0, 0.0))
    right = fwd.cross(world_up).normalized()
    cam_up = right.cross(fwd).normalized()

    corners = [
        Vector((x, y, z))
        for x in (mn.x, mx.x)
        for y in (mn.y, mx.y)
        for z in (mn.z, mx.z)
    ]
    xs = [c.dot(right) for c in corners]
    ys = [c.dot(cam_up) for c in corners]
    w = max(xs) - min(xs)
    h = max(ys) - min(ys)
    return max(w, h) * pad


def build_xray_scene_overlays(col: bpy.types.Collection, meshes: list[bpy.types.Object], arm: bpy.types.Object):
    """Apply translucent blue Fresnel shell to meshes and generate true 4-sided Octahedral deform bones."""
    xray_mat = _new_material("_XRayShellMat")
    nt = xray_mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (0.34, 0.72, 1.0, 1.0)
    emit.inputs["Strength"].default_value = 1.15

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.35
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.08, 0.08, 0.08, 1.0)
    ramp.color_ramp.elements[1].position = 0.92
    ramp.color_ramp.elements[1].color = (0.56, 0.56, 0.56, 1.0)

    nt.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    orig_mats: list[tuple[bpy.types.Object, list[bpy.types.Material | None]]] = []
    for obj in meshes:
        orig_mats.append((obj, [slot.material for slot in obj.material_slots]))
        obj.data.materials.clear()
        obj.data.materials.append(xray_mat)

    def _make_emit_mat(mname: str, rgb: tuple[float, float, float], strength: float) -> bpy.types.Material:
        m = _new_material(mname)
        mnt = m.node_tree
        mnt.nodes.clear()
        mo = mnt.nodes.new("ShaderNodeOutputMaterial")
        me = mnt.nodes.new("ShaderNodeEmission")
        me.inputs["Color"].default_value = (*rgb, 1.0)
        me.inputs["Strength"].default_value = strength
        mnt.links.new(me.outputs["Emission"], mo.inputs["Surface"])
        return m

    mat_std = _make_emit_mat("_XRayBoneStdMat", (1.0, 0.42, 0.07), 3.6)
    mat_end = _make_emit_mat("_XRayBoneEndMat", (1.0, 0.90, 0.16), 4.6)
    mat_joint = _make_emit_mat("_XRayJointMat", (1.0, 0.96, 0.78), 4.2)

    bone_objs: list[bpy.types.Object] = []
    deform_names: list[str] = []
    non_deform_names: list[str] = []
    for bone in arm.data.bones:
        if not bone.use_deform:
            non_deform_names.append(bone.name)
            continue
        deform_names.append(bone.name)
        ht = get_bone_world_head_tail(arm, bone.name)
        if ht is None:
            continue
        p0, p1 = ht
        dv = p1 - p0
        length = dv.length
        if length < 1e-4:
            continue
        axis = dv.normalized()
        up_ref = Vector((0.0, 1.0, 0.0)) if abs(axis.y) < 0.9 else Vector((1.0, 0.0, 0.0))
        u = axis.cross(up_ref).normalized()
        v = axis.cross(u).normalized()

        is_finger = any(
            k in bone.name
            for k in ("HandThumb", "HandIndex", "HandMiddle", "HandRing", "HandPinky")
        )
        is_end = "HeadTop_End" in bone.name or "ToeBase" in bone.name
        if is_finger:
            r = max(0.0011, min(0.0031, length * 0.13))
        else:
            r = max(0.0028, min(0.0170, length * 0.115))
        shoulder = p0 + axis * (length * 0.16)

        bm = bmesh.new()
        vh = bm.verts.new(p0)
        vt = bm.verts.new(p1)
        c0 = bm.verts.new(shoulder + u * r)
        c1 = bm.verts.new(shoulder + v * r)
        c2 = bm.verts.new(shoulder - u * r)
        c3 = bm.verts.new(shoulder - v * r)
        ring = (c0, c1, c2, c3)
        for i in range(4):
            ni = (i + 1) % 4
            bm.faces.new((vh, ring[ni], ring[i]))
            bm.faces.new((vt, ring[i], ring[ni]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bmesh_data = bpy.data.meshes.new(f"_Octa_{bone.name}")
        bm.to_mesh(bmesh_data)
        bm.free()

        bo = bpy.data.objects.new(f"_Octa_{bone.name}", bmesh_data)
        col.objects.link(bo)
        bo.data.materials.append(mat_end if is_end else mat_std)
        bone_objs.append(bo)

        j_r = r * (0.48 if is_finger else 0.42)
        bmj = bmesh.new()
        bmesh.ops.create_uvsphere(bmj, u_segments=10, v_segments=6, radius=j_r)
        jmesh = bpy.data.meshes.new(f"_Joint_{bone.name}")
        bmj.to_mesh(jmesh)
        bmj.free()
        jo = bpy.data.objects.new(f"_Joint_{bone.name}", jmesh)
        jo.location = p0
        col.objects.link(jo)
        jo.data.materials.append(mat_joint)
        bone_objs.append(jo)

    has_head_top = any("HeadTop_End" in n for n in deform_names)
    print(
        f"[render_showcase] X-Ray deform bones built: {len(deform_names)} "
        f"(non-deform={len(non_deform_names)}, HeadTop_End={has_head_top})"
    )
    return orig_mats, bone_objs, deform_names, non_deform_names


def _hand_bbox_from_bones(arm: bpy.types.Object | None, side: str) -> tuple[Vector, Vector, Vector]:
    """Compute tight bounding box around LEFT (+X) or RIGHT (-X) gloved hand + all 15 finger phalanges."""
    pts: list[Vector] = []
    if arm is not None:
        for bone in arm.data.bones:
            if not bone.use_deform:
                continue
            if f"{side}Hand" in bone.name:
                ht = get_bone_world_head_tail(arm, bone.name)
                if ht:
                    pts.extend(ht)
    if not pts:
        # Talia 03_nitrile_gloves/metadata.json fallback
        sx = 1.0 if side == "Left" else -1.0
        mn = Vector((sx * 0.655, -0.072, 1.317))
        mx = Vector((sx * 0.836, 0.057, 1.372))
        if mn.x > mx.x:
            mn.x, mx.x = mx.x, mn.x
        return mn, mx, (mn + mx) * 0.5
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    mn -= Vector((0.015, 0.015, 0.014))
    mx += Vector((0.015, 0.015, 0.014))
    return mn, mx, (mn + mx) * 0.5


def run_turnarounds(
    master_blend: Path,
    res: int,
    samples: int,
    views: set[str] | None,
) -> list[dict]:
    shot_names = {
        "render_01_front",
        "render_02_three_quarter",
        "render_03_left_profile",
        "render_03b_right_profile",
        "render_04_back",
    }
    if views and not (views & shot_names):
        return []

    bpy.ops.wm.open_mainfile(filepath=str(master_blend))
    scene = bpy.context.scene
    _clear_existing_lights_and_cams(scene)
    col = _get_or_create_studio_col(scene)
    setup_cycles_agx(scene, samples=samples, res=res, adaptive_threshold=0.032, transparent_max_bounces=16)
    build_studio_world(scene, "#121315", 0.36)
    build_cyclorama(col, z_floor=0.0)
    lights = build_studio_lights(col)
    cam = setup_camera(col)

    meshes = get_renderable_asset_meshes()
    mn, mx, center, size = compute_bounds(meshes)
    print(f"[render_showcase] Master bounds min={tuple(round(v, 4) for v in mn)} max={tuple(round(v, 4) for v in mx)}")

    tgt = Vector((center.x, center.y, center.z))
    d_light = max(3.0, max(size.x, size.z) * 1.85)

    # Note: refs/three_quarter.jpg angles Talia's torso/nose slightly toward viewer-RIGHT (+X),
    # exposing her RIGHT (-X) cheek, broad ribbed side of the RIGHT Pelican case, and stone-grey
    # medical pack peeking behind her right flank (camera stands front-RIGHT -X, -Y at ~22 deg).
    shots = [
        ("render_01_front", Vector((0.0, -1.0, 0.0)), tgt, 60.0, FRONT_FRAME_PAD, 0.54, 0.92),
        (
            "render_02_three_quarter",
            Vector((-math.sin(math.radians(22.0)), -math.cos(math.radians(22.0)), 0.03)).normalized(),
            tgt,
            60.0,
            1.14,
            0.56,
            0.94,
        ),
        ("render_03_left_profile", Vector((1.0, 0.0, 0.0)), tgt, 80.0, 1.14, 0.54, 0.94),
        ("render_03b_right_profile", Vector((-1.0, 0.0, 0.0)), tgt, 80.0, 1.14, 0.54, 0.96),
        ("render_04_back", Vector((0.0, 1.0, 0.0)), tgt, 60.0, FRONT_FRAME_PAD, 0.54, 0.94),
    ]

    records: list[dict] = []
    for name, vdir, stgt, lens, pad, key_elev, key_mult in shots:
        if views and name not in views:
            continue
        span = _compute_full_frame_span(mn, mx, vdir, pad=pad)
        records.append(
            render_shot(
                scene,
                cam,
                lights,
                target=stgt,
                view_dir=vdir,
                frame_span=span,
                lens_mm=lens,
                out_path=RENDERS_DIR / f"{name}.png",
                source_file=master_blend,
                d_light=d_light,
                key_elev_fac=key_elev,
                key_mult=key_mult,
            )
        )
    return records


def run_closeups(
    master_blend: Path,
    res: int,
    samples: int,
    views: set[str] | None,
) -> list[dict]:
    canonical_names = {
        "render_05_closeup_head_glasses_n95_hood",
        "render_06_closeup_harness_sling_zipper_pouch",
        "render_06b_closeup_backpack_canisters_hood",
        "render_07_closeup_duct_tape_nitrile_gloves",
        "render_07b_closeup_pelican_case_right_hip",
        "render_08_closeup_tyvek_legs_muddy_overboots",
    }
    if views and not (views & canonical_names):
        return []

    bpy.ops.wm.open_mainfile(filepath=str(master_blend))
    scene = bpy.context.scene
    _clear_existing_lights_and_cams(scene)
    col = _get_or_create_studio_col(scene)
    setup_cycles_agx(scene, samples=samples, res=res, adaptive_threshold=0.028, transparent_max_bounces=16)
    build_studio_world(scene, "#121315", 0.36)
    build_cyclorama(col, z_floor=0.0)
    lights = build_studio_lights(col)
    cam = setup_camera(col)

    arm = find_armature()

    # 1) Upper face, dark-brown eyes, bangs, clear polycarbonate safety glasses, white 3M valved N95,
    #    aluminum nose clip, yellow straps, gathered Tyvek hood rim
    head_objs = get_matching_meshes(
        ("HEAD", "GOGGLES", "HOOD"),
        ("HEAD", "EYE", "BROW", "LASH", "BANGS", "GLASSES", "N95", "TYVEKHOOD"),
    )
    if head_objs:
        h_mn, h_mx, h_ctr, _h_sz = compute_bounds(head_objs)
        head_top_z = max(TALIA_HOODED_CROWN_Z, h_mx.z)
        head_bot_z = min(1.375, h_mn.z)
        head_cx = h_ctr.x
    else:
        head_top_z = TALIA_HOODED_CROWN_Z
        head_bot_z = 1.375
        head_cx = 0.0
    head_tgt = Vector((head_cx, -0.025, (head_bot_z + head_top_z) * 0.5))
    head_span = max(0.39, (head_top_z - head_bot_z) * 1.18)

    # 2) Front torso macro: C-infinity horn-free shoulder drape, sternum buckle, diagonal crossbody sling
    #    (LEFT +X -> RIGHT -X) + center tri-glide, Tyvek zipper placket + chest seam, LEFT (+X) belt pouch
    chest_objs = get_matching_meshes(
        (),
        ("HARNESS_SHOULDER", "HARNESS_STERNUM", "CROSSBODYSLING_FRONT", "WAISTBELT", "LEFTBELTPOUCH"),
    )
    if chest_objs:
        c_mn, c_mx, _c_ctr, _c_sz = compute_bounds(chest_objs)
        z_lo = min(c_mn.z, 0.850) - 0.045
        z_hi = max(c_mx.z, 1.412) + 0.045
        cx_lo = min(c_mn.x, -0.220)
        cx_hi = max(c_mx.x, 0.250)
        chest_tgt = Vector(((cx_lo + cx_hi) * 0.5 + 0.015, -0.045, (z_lo + z_hi) * 0.5))
        chest_span = max(0.70, (z_hi - z_lo) * 1.08, (cx_hi - cx_lo) * 1.35)
    else:
        chest_tgt = Vector((0.02, -0.045, 1.13))
        chest_span = 0.74

    # 3) Rear-3/4 macro: stone-grey Cordura pack, Velcro admin pocket, 5-row olive MOLLE, Fastex buckles,
    #    bilateral decon canisters, lumbar fit vs suit & twin vertical rear hood seams
    pack_objs = get_matching_meshes(
        ("BACKPACK",),
        ("PACK_", "TYVEKHOOD"),
    )
    if pack_objs:
        p_mn, p_mx, _p_ctr, _p_sz = compute_bounds(pack_objs)
        pz_lo = min(p_mn.z, 0.945) - 0.055
        pz_hi = max(p_mx.z, TALIA_HOODED_CROWN_Z) + 0.035
        px_lo = min(p_mn.x, -0.210)
        px_hi = max(p_mx.x, 0.210)
        pack_tgt = Vector(((px_lo + px_hi) * 0.5, max(0.11, (p_mn.y + p_mx.y) * 0.45), (pz_lo + pz_hi) * 0.5))
        pack_span = max(0.88, (pz_hi - pz_lo) * 1.08, (px_hi - px_lo) * 1.50)
    else:
        pack_tgt = Vector((0.0, 0.14, 1.32))
        pack_span = 0.92

    # 4) LEFT (+X) silver cloth-scrim duct-tape wrist seal overlapping rolled cuff of vibrant teal nitrile glove
    hl_mn, hl_mx, hl_ctr = _hand_bbox_from_bones(arm, "Left")
    tape_l_objs = get_matching_meshes((), ("WRISTTAPE_L",))
    if tape_l_objs:
        tl_mn, _tl_mx, tl_ctr, _tl_sz = compute_bounds(tape_l_objs)
        left_x_min = min(tl_mn.x, 0.618) - 0.055
        left_z = (tl_ctr.z + hl_ctr.z) * 0.5
    else:
        left_x_min = 0.563
        left_z = hl_ctr.z
    left_x_max = max(hl_mx.x, 0.836) + 0.015
    left_arm_tgt = Vector(((left_x_min + left_x_max) * 0.5, -0.005, left_z))
    left_arm_span = max(0.32, (left_x_max - left_x_min) * 1.14)

    # 5) RIGHT (-X) hip matte-black ribbed Pelican case, dual front throw latches, gasket seam, pressure valve,
    #    top carry handle, swivel snap-hook & D-ring, corner scuffs, clearance vs thigh/suit
    pel_objs = get_matching_meshes((), ("RIGHTPELICAN", "CROSSBODYSLING_FRONTCLIP", "CROSSBODYSLING_REARCLIP"))
    if pel_objs:
        pel_mn, pel_mx, pel_ctr, pel_sz = compute_bounds(pel_objs)
        # Include waist belt above & thigh/suit margin inboard so hang clearance reads unmistakably
        pz0 = min(pel_mn.z, 0.620) - 0.040
        pz1 = max(pel_mx.z, 0.955) + 0.030
        pel_x_min = min(pel_mn.x, -0.390) - 0.025
        pel_x_max = max(pel_mx.x, -0.105)
        pel_tgt = Vector(((pel_x_min + pel_x_max) * 0.5, pel_ctr.y, (pz0 + pz1) * 0.5))
        pel_span = max(0.46, (pz1 - pz0) * 1.18, pel_sz.y * 1.48)
    else:
        pel_tgt = Vector((-0.26, -0.015, 0.785))
        pel_span = 0.48

    # 6) Lower body: earthy mud grime on knees/shins, elasticated calf bands, muddy Tyvek overboots,
    #    dead-flat notched charcoal-olive Vibram outsoles grounded at Z=0
    boot_objs = get_matching_meshes(("BOOT",), ("HAZMATBOOT", "CALFBAND"))
    if boot_objs:
        b_mn, _b_mx, _b_ctr, b_sz = compute_bounds(boot_objs)
        z_floor = min(0.0, b_mn.z)
        x_pad_span = b_sz.x * 1.55
    else:
        z_floor = 0.0
        x_pad_span = 0.72
    top_leg_z = 0.800  # Captures thighs/knees mud grime down through calf bands & flat Vibram lugs
    legs_tgt = Vector((0.0, -0.035, (z_floor + top_leg_z) * 0.5 - 0.015))
    legs_span = max(0.92, (top_leg_z - z_floor) * 1.12, x_pad_span)

    # Format: (name, view_dir, target, span, lens_mm, d_light, key_elev, key_mult, key_side, portrait_mode)
    shots = [
        (
            "render_05_closeup_head_glasses_n95_hood",
            Vector((0.30, -0.95, 0.04)).normalized(),  # ~17.5 deg front-left: eyes, bangs, clear glasses, N95, yellow straps, hood
            head_tgt,
            head_span,
            85.0,
            2.60,
            0.34,
            0.94,
            0.52,
            True,
        ),
        (
            "render_06_closeup_harness_sling_zipper_pouch",
            Vector((0.26, -0.96, 0.03)).normalized(),  # ~15 deg front-left: C-inf drape, sternum, sling+tri-glide, zipper, LEFT pouch
            chest_tgt,
            chest_span,
            70.0,
            2.85,
            0.50,
            0.94,
            0.58,
            False,
        ),
        (
            "render_06b_closeup_backpack_canisters_hood",
            Vector((-0.24, 0.97, 0.05)).normalized(),  # ~14 deg rear-right: Cordura pack, Velcro, 5-row MOLLE, canisters, lumbar, hood seams
            pack_tgt,
            pack_span,
            75.0,
            2.90,
            0.52,
            0.96,
            0.56,
            False,
        ),
        (
            "render_07_closeup_duct_tape_nitrile_gloves",
            Vector((0.06, -0.68, 0.73)).normalized(),  # Elevated front-dorsal macro: silver duct-tape seal over teal nitrile cuff & fingers
            left_arm_tgt,
            left_arm_span,
            80.0,
            2.50,
            0.60,
            0.96,
            0.54,
            False,
        ),
        (
            "render_07b_closeup_pelican_case_right_hip",
            Vector((-0.78, -0.60, 0.16)).normalized(),  # Front-right angled macro: ribs, latches, valve, gasket, handle, snap-hook, thigh gap
            pel_tgt,
            pel_span,
            75.0,
            2.65,
            0.44,
            1.22,
            0.52,
            False,
        ),
        (
            "render_08_closeup_tyvek_legs_muddy_overboots",
            Vector((0.30, -0.95, 0.02)).normalized(),  # Low front-left 3/4: knee/shin mud, calf bands, muddy overboots, flat Vibram lugs at Z=0
            legs_tgt,
            legs_span,
            65.0,
            3.10,
            0.42,
            0.94,
            0.56,
            False,
        ),
    ]

    records: list[dict] = []
    for name, vdir, stgt, span, lens, d_light, key_elev, key_mult, key_side, pmode in shots:
        if views and name not in views:
            continue
        records.append(
            render_shot(
                scene,
                cam,
                lights,
                target=stgt,
                view_dir=vdir,
                frame_span=span,
                lens_mm=lens,
                out_path=RENDERS_DIR / f"{name}.png",
                source_file=master_blend,
                d_light=d_light,
                key_elev_fac=key_elev,
                key_mult=key_mult,
                key_side_fac=key_side,
                portrait_mode=pmode,
            )
        )
    return records


def run_xray(
    master_blend: Path,
    res: int,
    samples: int,
    views: set[str] | None,
) -> list[dict]:
    shot_names = {
        "render_09_rig_xray_front",
        "render_10_rig_xray_fingers_left",
        "render_10b_rig_xray_fingers_right",
    }
    if views and not (views & shot_names):
        return []

    bpy.ops.wm.open_mainfile(filepath=str(master_blend))
    scene = bpy.context.scene
    _clear_existing_lights_and_cams(scene)
    col = _get_or_create_studio_col(scene)
    # 24 transparent bounces prevents black ray cutoff through layered glasses/hood/suit/harness/pack
    setup_cycles_agx(
        scene,
        samples=samples,
        res=res,
        adaptive_threshold=0.040,
        transparent_max_bounces=24,
        persistent_data=False,
    )
    build_studio_world(scene, "#0D1014", 0.35)
    grid = build_xray_floor_grid(col, z_floor=0.0)
    lights = build_studio_lights(col)
    cam = setup_camera(col)

    arm = find_armature()
    if arm is None:
        raise RuntimeError(f"No armature found in {master_blend}")

    meshes = get_renderable_asset_meshes()
    mn, mx, center, _size = compute_bounds(meshes)
    _orig_mats, _bone_objs, deform_names, non_deform_names = build_xray_scene_overlays(col, meshes, arm)

    hl_mn, hl_mx, hl_ctr = _hand_bbox_from_bones(arm, "Left")
    hr_mn, hr_mx, hr_ctr = _hand_bbox_from_bones(arm, "Right")
    hl_span = max(hl_mx.x - hl_mn.x, hl_mx.y - hl_mn.y, hl_mx.z - hl_mn.z) * 1.18
    hr_span = max(hr_mx.x - hr_mn.x, hr_mx.y - hr_mn.y, hr_mx.z - hr_mn.z) * 1.18

    records: list[dict] = []
    if not views or "render_09_rig_xray_front" in views:
        grid.hide_render = False
        vdir = Vector((0.0, -1.0, 0.0))
        span = _compute_full_frame_span(mn, mx, vdir, pad=FRONT_FRAME_PAD)
        records.append(
            render_shot(
                scene,
                cam,
                lights,
                target=center,
                view_dir=vdir,
                frame_span=span,
                lens_mm=60.0,
                out_path=RENDERS_DIR / "render_09_rig_xray_front.png",
                source_file=master_blend,
                d_light=3.3,
            )
        )

    grid.hide_render = True
    if not views or "render_10_rig_xray_fingers_left" in views:
        records.append(
            render_shot(
                scene,
                cam,
                lights,
                target=hl_ctr,
                view_dir=Vector((0.0, -0.18, 0.98)).normalized(),
                frame_span=max(0.22, hl_span),
                lens_mm=75.0,
                out_path=RENDERS_DIR / "render_10_rig_xray_fingers_left.png",
                source_file=master_blend,
                d_light=2.2,
            )
        )

    if not views or "render_10b_rig_xray_fingers_right" in views:
        records.append(
            render_shot(
                scene,
                cam,
                lights,
                target=hr_ctr,
                view_dir=Vector((0.0, -0.18, 0.98)).normalized(),
                frame_span=max(0.22, hr_span),
                lens_mm=75.0,
                out_path=RENDERS_DIR / "render_10b_rig_xray_fingers_right.png",
                source_file=master_blend,
                d_light=2.2,
            )
        )

    def _bone_z(name_sub: str) -> list[float] | None:
        for bn in deform_names:
            if bn.endswith(name_sub):
                ht = get_bone_world_head_tail(arm, bn)
                if ht:
                    return [round(ht[0].z, 5), round(ht[1].z, 5)]
        return None

    left_fingers = [n for n in deform_names if "LeftHand" in n and not n.endswith("LeftHand")]
    right_fingers = [n for n in deform_names if "RightHand" in n and not n.endswith("RightHand")]
    report_path = RENDERS_DIR / "xray_bone_report.json"
    report_path.write_text(
        json.dumps(
            {
                "source_blend": str(master_blend),
                "armature_name": arm.name,
                "deform_bone_count": len(deform_names),
                "non_deform_bone_count": len(non_deform_names),
                "has_head_top_end": any("HeadTop_End" in n for n in deform_names),
                "left_finger_bone_count": len(left_fingers),
                "right_finger_bone_count": len(right_fingers),
                "landmarks_head_tail_z_m": {
                    "Hips": _bone_z("Hips"),
                    "Neck": _bone_z("Neck"),
                    "Head": _bone_z("Head"),
                    "HeadTop_End": _bone_z("HeadTop_End"),
                    "LeftFoot": _bone_z("LeftFoot"),
                    "RightFoot": _bone_z("RightFoot"),
                    "LeftToeBase": _bone_z("LeftToeBase"),
                    "RightToeBase": _bone_z("RightToeBase"),
                },
                "mesh_bounds_min_m": [round(v, 5) for v in mn],
                "mesh_bounds_max_m": [round(v, 5) for v in mx],
                "deform_bones": deform_names,
            },
            indent=2,
        )
    )
    print(f"[render_showcase] SAVED {report_path}")
    return records


def run_pose(
    pose_blend: Path,
    res: int,
    samples: int,
    views: set[str] | None,
) -> list[dict]:
    if views and "render_11_pose_combat_test" not in views:
        return []
    bpy.ops.wm.open_mainfile(filepath=str(pose_blend))
    scene = bpy.context.scene
    _clear_existing_lights_and_cams(scene)
    col = _get_or_create_studio_col(scene)
    setup_cycles_agx(scene, samples=samples, res=res, adaptive_threshold=0.032, transparent_max_bounces=16)
    build_studio_world(scene, "#121315", 0.36)
    build_cyclorama(col, z_floor=0.0)
    lights = build_studio_lights(col)
    cam = setup_camera(col)

    meshes = get_renderable_asset_meshes()
    mn, mx, center, size = compute_bounds(meshes)
    print(f"[render_showcase] Pose-test bounds min={tuple(round(v, 4) for v in mn)} max={tuple(round(v, 4) for v in mx)}")

    # Front-RIGHT (-X, -Y) showcases Pelican case vs crouched right thigh, backpack profile & grounded boots
    vdir = Vector((-0.46, -0.88, 0.14)).normalized()
    span = _compute_full_frame_span(mn, mx, vdir, pad=1.18)
    d_light = max(3.0, max(size.x, size.y, size.z) * 1.9)
    return [
        render_shot(
            scene,
            cam,
            lights,
            target=center,
            view_dir=vdir,
            frame_span=span,
            lens_mm=55.0,
            out_path=RENDERS_DIR / "render_11_pose_combat_test.png",
            source_file=pose_blend,
            d_light=d_light,
            key_elev_fac=0.56,
            key_mult=0.98,
        )
    ]


def _compute_pil_diff_via_sys_python(img_a: Path, img_b: Path) -> dict | None:
    """Compute RGB mean_abs_diff / fg_mean_abs_diff / rmse / max_abs_diff via host python3 PIL."""
    if not img_a.exists() or not img_b.exists():
        return None

    py_bin = shutil.which("python3") or "/opt/pyenv/shims/python3"
    code = (
        "import json, sys\n"
        "from PIL import Image, ImageChops, ImageStat\n"
        "a = Image.open(sys.argv[1]).convert('RGB')\n"
        "b = Image.open(sys.argv[2]).convert('RGB')\n"
        "if a.size != b.size: b = b.resize(a.size, Image.Resampling.BICUBIC)\n"
        "diff = ImageChops.difference(a, b)\n"
        "st = ImageStat.Stat(diff)\n"
        "mean_rgb = [round(v, 4) for v in st.mean]\n"
        "rms_rgb = [round(v, 4) for v in st.rms]\n"
        "mad = round(sum(st.mean) / 3.0, 4)\n"
        "rmse = round(sum(st.rms) / 3.0, 4)\n"
        "max_d = max(hi for (_lo, hi) in st.extrema)\n"
        "ga = a.get_flattened_data() if hasattr(a, 'get_flattened_data') else a.getdata()\n"
        "gb = b.get_flattened_data() if hasattr(b, 'get_flattened_data') else b.getdata()\n"
        "fg = [sum(abs(x-y) for x,y in zip(c1,c2))/3.0 for c1,c2 in zip(ga,gb) if max(c1)>25 or max(c2)>25]\n"
        "fg_mad = round(sum(fg)/max(1,len(fg)), 4)\n"
        "print(json.dumps({'ref_image': sys.argv[1], 'cmp_image': sys.argv[2], "
        "'size': list(a.size), 'mean_abs_diff_255': mad, 'mean_abs_diff_norm': round(mad / 255.0, 6), "
        "'mean_abs_diff_rgb': mean_rgb, 'fg_mean_abs_diff_255': fg_mad, "
        "'rmse_255': rmse, 'rmse_rgb': rms_rgb, 'max_abs_diff_255': max_d}))\n"
    )
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"PYTHONHOME", "PYTHONPATH", "PYTHONEXECUTABLE"}
    }
    try:
        res = subprocess.run(
            [py_bin, "-c", code, str(img_a), str(img_b)],
            capture_output=True,
            text=True,
            check=True,
            env=clean_env,
        )
        return json.loads(res.stdout.strip())
    except Exception as exc:
        print(f"[render_showcase] WARN: PIL diff helper failed: {exc}")
        return None


def _inspect_bsdf_socket(node: bpy.types.Node, name: str):
    inp = node.inputs.get(name)
    if inp is None:
        return None
    if inp.is_linked:
        return "linked"
    val = inp.default_value
    if hasattr(val, "__len__") and not isinstance(val, str):
        return [round(float(v), 4) for v in val]
    return round(float(val), 4)


def run_roundtrip(
    public_glb: Path,
    res: int,
    samples: int,
    views: set[str] | None,
) -> list[dict]:
    if views and "render_12_glb_roundtrip_front" not in views:
        return []

    # Strictly fresh empty scene proving zero loss in the shipped public/assets/models/talia_lin_aaa.glb
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    bpy.ops.import_scene.gltf(filepath=str(public_glb))

    col = _get_or_create_studio_col(scene)
    setup_cycles_agx(scene, samples=samples, res=res, adaptive_threshold=0.032, transparent_max_bounces=16)
    build_studio_world(scene, "#121315", 0.36)
    build_cyclorama(col, z_floor=0.0)
    lights = build_studio_lights(col)
    cam = setup_camera(col)

    meshes = get_renderable_asset_meshes()
    mn, mx, center, size = compute_bounds(meshes)
    arm = find_armature()
    bone_names = [b.name for b in arm.data.bones] if arm else []
    ctrl_bones = [n for n in bone_names if n.startswith("CTRL")]
    has_head_top = any("HeadTop_End" in n for n in bone_names)

    # Audit materials, packed images, roughness/coat_roughness, sheen, glTF cornea & clear safety glasses
    mat_count = sum(1 for m in bpy.data.materials if not m.name.startswith("_Showcase"))
    img_count = len(bpy.data.images)
    low_rough_mats = []
    low_coat_rough_mats = []
    sheen_mats = []
    cornea_mats = []
    glasses_mats = []
    for m in bpy.data.materials:
        if m.name.startswith("_Showcase") or not m.node_tree:
            continue
        for node in m.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                r_in = node.inputs.get("Roughness")
                if r_in and not r_in.is_linked and r_in.default_value < 0.0449:
                    low_rough_mats.append((m.name, round(r_in.default_value, 4)))
                cr_in = node.inputs.get("Coat Roughness")
                cw_in = node.inputs.get("Coat Weight")
                if (
                    cr_in
                    and not cr_in.is_linked
                    and cw_in
                    and (cw_in.is_linked or cw_in.default_value > 0.001)
                    and cr_in.default_value < 0.0449
                ):
                    low_coat_rough_mats.append((m.name, round(cr_in.default_value, 4)))
                s_in = node.inputs.get("Sheen Weight")
                if s_in and not s_in.is_linked and s_in.default_value > 0.001:
                    sheen_mats.append((m.name, round(s_in.default_value, 4)))
                up = m.name.upper()
                if "CORNEA" in up:
                    cornea_mats.append(
                        {
                            "name": m.name,
                            "base_color": _inspect_bsdf_socket(node, "Base Color"),
                            "alpha": _inspect_bsdf_socket(node, "Alpha"),
                            "roughness": _inspect_bsdf_socket(node, "Roughness"),
                            "coat_weight": _inspect_bsdf_socket(node, "Coat Weight"),
                            "coat_roughness": _inspect_bsdf_socket(node, "Coat Roughness"),
                            "transmission_weight": _inspect_bsdf_socket(node, "Transmission Weight"),
                            "sheen_weight": _inspect_bsdf_socket(node, "Sheen Weight"),
                            "blend_method": getattr(m, "blend_method", None),
                            "surface_render_method": getattr(m, "surface_render_method", None),
                        }
                    )
                if "SAFETYGLASSES" in up or "GLASSES" in up or "LENS" in up:
                    glasses_mats.append(
                        {
                            "name": m.name,
                            "base_color": _inspect_bsdf_socket(node, "Base Color"),
                            "alpha": _inspect_bsdf_socket(node, "Alpha"),
                            "roughness": _inspect_bsdf_socket(node, "Roughness"),
                            "specular_ior_level": _inspect_bsdf_socket(node, "Specular IOR Level"),
                            "ior": _inspect_bsdf_socket(node, "IOR"),
                            "transmission_weight": _inspect_bsdf_socket(node, "Transmission Weight"),
                            "coat_weight": _inspect_bsdf_socket(node, "Coat Weight"),
                            "coat_roughness": _inspect_bsdf_socket(node, "Coat Roughness"),
                            "sheen_weight": _inspect_bsdf_socket(node, "Sheen Weight"),
                            "blend_method": getattr(m, "blend_method", None),
                            "surface_render_method": getattr(m, "surface_render_method", None),
                        }
                    )

    vdir = Vector((0.0, -1.0, 0.0))
    span = _compute_full_frame_span(mn, mx, vdir, pad=FRONT_FRAME_PAD)
    d_light = max(3.0, max(size.x, size.z) * 1.85)
    out_png = RENDERS_DIR / "render_12_glb_roundtrip_front.png"
    rec = render_shot(
        scene,
        cam,
        lights,
        target=center,
        view_dir=vdir,
        frame_span=span,
        lens_mm=60.0,
        out_path=out_png,
        source_file=public_glb,
        d_light=d_light,
        key_elev_fac=0.54,
        key_mult=0.92,
    )

    pil_diff = _compute_pil_diff_via_sys_python(RENDERS_DIR / "render_01_front.png", out_png)

    report = {
        "glb_path": str(public_glb),
        "glb_bytes": public_glb.stat().st_size if public_glb.exists() else 0,
        "mesh_count": len(meshes),
        "armature_found": arm is not None,
        "armature_name": arm.name if arm else None,
        "bone_count": len(bone_names),
        "ctrl_bone_count": len(ctrl_bones),
        "has_head_top_end": has_head_top,
        "material_count": mat_count,
        "image_count": img_count,
        "bounds_min_m": [round(v, 5) for v in mn],
        "bounds_max_m": [round(v, 5) for v in mx],
        "low_roughness_mats": low_rough_mats,
        "low_coat_roughness_mats": low_coat_rough_mats,
        "nonzero_sheen_mats": sheen_mats,
        "cornea_materials": cornea_mats,
        "safety_glasses_materials": glasses_mats,
        "pil_diff_vs_render_01_front": pil_diff,
    }
    report_path = RENDERS_DIR / "roundtrip_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"[render_showcase] GLB roundtrip report: {json.dumps(report)}")
    return [rec]


def update_manifest(new_records: list[dict], args: argparse.Namespace) -> None:
    if MANIFEST_PATH.exists():
        try:
            existing = json.loads(MANIFEST_PATH.read_text())
        except Exception:
            existing = {}
    else:
        existing = {}

    shots_map: dict[str, dict] = {}
    for entry in existing.get("shots", []):
        if isinstance(entry, dict) and entry.get("name"):
            shots_map[entry["name"]] = entry
    for rec in new_records:
        shots_map[rec["name"]] = rec

    ordered_names = [
        "render_01_front",
        "render_02_three_quarter",
        "render_03_left_profile",
        "render_03b_right_profile",
        "render_04_back",
        "render_05_closeup_head_glasses_n95_hood",
        "render_06_closeup_harness_sling_zipper_pouch",
        "render_06b_closeup_backpack_canisters_hood",
        "render_07_closeup_duct_tape_nitrile_gloves",
        "render_07b_closeup_pelican_case_right_hip",
        "render_08_closeup_tyvek_legs_muddy_overboots",
        "render_09_rig_xray_front",
        "render_10_rig_xray_fingers_left",
        "render_10b_rig_xray_fingers_right",
        "render_11_pose_combat_test",
        "render_12_glb_roundtrip_front",
    ]
    ordered_shots = [shots_map[n] for n in ordered_names if n in shots_map]
    for k, v in shots_map.items():
        if k not in ordered_names:
            ordered_shots.append(v)

    total_elapsed = round(sum(float(s.get("elapsed_sec", 0.0)) for s in ordered_shots), 3)
    manifest = {
        "asset": "#04 Dr. Talia 'Doc' Lin (1.68 m bare / 1.70 m hooded)",
        "updated_utc": _utc_now_iso(),
        "blender_version": bpy.app.version_string,
        "engine": "CYCLES",
        "device": "CPU",
        "denoiser": "OPENIMAGEDENOISE",
        "denoising_input_passes": "RGB_ALBEDO_NORMAL",
        "view_transform": "AgX",
        "look": "AgX - Punchy",
        "studio_backdrop_hex": "#121315",
        "cyclorama_floor_hex": "#16171A",
        "max_bounces": 8,
        "transparent_max_bounces_hero": 16,
        "transparent_max_bounces_xray": 24,
        "emission_sampling": "NONE",
        "last_run_args": {
            "mode": args.mode,
            "res": args.res,
            "samples_hero": args.samples_hero,
            "samples_fast": args.samples_fast,
            "views": args.views or args.only or "ALL",
            "master_blend": str(Path(args.master_blend).resolve()),
            "pose_blend": str(Path(args.pose_blend).resolve()),
            "public_glb": str(Path(args.public_glb).resolve()),
        },
        "total_shots": len(ordered_shots),
        "expected_shots": len(ordered_names),
        "total_elapsed_sec": total_elapsed,
        "shots": ordered_shots,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print(f"[render_showcase] SAVED {MANIFEST_PATH} ({len(ordered_shots)}/{len(ordered_names)} shots, {total_elapsed:.1f}s total)")


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["all", "full", "turnarounds", "closeups", "xray", "pose", "roundtrip"],
        default="all",
    )
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--samples-hero", type=int, default=72)
    ap.add_argument("--samples-fast", type=int, default=56)
    ap.add_argument(
        "--views",
        default="",
        help="Comma-separated render stems (without .png) to re-render selectively",
    )
    ap.add_argument(
        "--only",
        default="",
        help="Alias for --views (comma-separated render stems)",
    )
    ap.add_argument("--master-blend", default=str(DEFAULT_MASTER_BLEND))
    ap.add_argument("--pose-blend", default=str(DEFAULT_POSE_BLEND))
    ap.add_argument("--public-glb", default=str(DEFAULT_PUBLIC_GLB))
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    raw_views = ",".join(s for s in (args.views, args.only) if s.strip())
    views = {s.strip().removesuffix(".png") for s in raw_views.split(",") if s.strip()} or None
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)

    master_blend = Path(args.master_blend).resolve()
    pose_blend = Path(args.pose_blend).resolve()
    public_glb = Path(args.public_glb).resolve()

    run_all = args.mode in ("all", "full")
    records: list[dict] = []
    if run_all or args.mode == "turnarounds":
        records.extend(run_turnarounds(master_blend, args.res, args.samples_hero, views))
    if run_all or args.mode == "closeups":
        records.extend(run_closeups(master_blend, args.res, args.samples_hero, views))
    if run_all or args.mode == "xray":
        records.extend(run_xray(master_blend, args.res, args.samples_fast, views))
    if run_all or args.mode == "pose":
        records.extend(run_pose(pose_blend, args.res, args.samples_hero, views))
    if run_all or args.mode == "roundtrip":
        records.extend(run_roundtrip(public_glb, args.res, args.samples_fast, views))

    update_manifest(records, args)
    print(f"[render_showcase] DONE mode={args.mode} rendered={len(records)} files")
    sys.stdout.flush()
    sys.stderr.flush()


if __name__ == "__main__":
    main()
    os._exit(0)
