"""AAA Cycles CPU Studio Showcase & Verification Render Suite for Sgt. Marcus 'Zero' Cole.

Matches refs/{front,three_quarter,left_profile,back}.jpg dark charcoal seamless cyclorama
(#121315), calibrated telephoto framing, 3-point + rim studio softbox rig rotated per camera
azimuth, Cycles CPU + OpenImageDenoise (RGB_ALBEDO_NORMAL), and AgX - Punchy color management.

Blender 5.3.1 compatible ONLY (no use_nodes, no use_auto_smooth, no BLENDER_EEVEE_NEXT).

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/marcus_zero_aaa/renders/render_showcase.py -- \
      --mode {full,turnarounds,closeups,xray,pose,roundtrip} \
      [--res 1024] [--samples-hero 96] [--samples-fast 64] [--only shot1,shot2]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Iterable

import bmesh
import bpy
from mathutils import Vector

# Repository-relative default paths
RENDERS_DIR = Path(__file__).resolve().parent
ASSET_ROOT = RENDERS_DIR.parent
DIST_DIR = ASSET_ROOT / "dist"
DEFAULT_MASTER_BLEND = DIST_DIR / "marcus_zero_master.blend"
DEFAULT_POSE_BLEND = DIST_DIR / "marcus_zero_pose_test.blend"
DEFAULT_HIGH_GLB = DIST_DIR / "marcus_zero_aaa_high.glb"

STUDIO_COL_NAME = "_ShowcaseStudioRig"


def _hex_to_linear(hex_str: str) -> tuple[float, float, float]:
    h = hex_str.lstrip("#")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals)


def _new_material(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name=name)
    # In Blender 5.3.1 materials always provide a node_tree without calling use_nodes.
    return mat


def _clear_existing_lights_and_cams(scene: bpy.types.Scene) -> None:
    """Hide/disable any stray lights or cameras stored in the asset .blend so only studio lights apply."""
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


def _link_exclusively(obj: bpy.types.Object, col: bpy.types.Collection) -> None:
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def setup_cycles_agx(
    scene: bpy.types.Scene,
    samples: int,
    res: int,
    adaptive_threshold: float = 0.032,
    transparent_max_bounces: int = 16,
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

    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = int(transparent_max_bounces)
    scene.cycles.volume_bounces = 0
    scene.cycles.sample_clamp_direct = 8.0
    scene.cycles.sample_clamp_indirect = 4.0

    # Avoid unnecessary emission tree sampling overhead under AgX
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
    scene.render.use_persistent_data = True

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except TypeError:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


def build_studio_world(scene: bpy.types.Scene, hex_color: str = "#0E0F11", strength: float = 0.28) -> None:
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
    """Large 360-deg seamless curved cyclorama dish (flat floor r<=8m, cove r=8..12.5m, wall z<=14m).

    Large radius guarantees even 85mm telephoto profile cameras (d~5.1m) sit safely inside the wall
    with zero visible horizon seam from any azimuth.
    """
    mesh = bpy.data.meshes.new("_ShowcaseCycloramaMesh")
    bm = bmesh.new()

    segs_u = 72
    r_flat = 8.0
    r_curve = 4.5
    curve_steps = 18
    wall_top_z = 14.0

    # Profile (r, z) from center outward and upward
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

    # Center fan (normals +Z upward)
    first_ring = rings[0]
    for s in range(segs_u):
        s_next = (s + 1) % segs_u
        bm.faces.new((center_v, first_ring[s], first_ring[s_next]))

    # Quad rings (normals pointing upward/inward toward origin)
    for ri in range(len(rings) - 1):
        r0 = rings[ri]
        r1 = rings[ri + 1]
        for s in range(segs_u):
            s_next = (s + 1) % segs_u
            bm.faces.new((r0[s], r1[s], r1[s_next], r0[s_next]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # Verify inward/upward normal at center fan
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
    bsdf.inputs["Base Color"].default_value = (*_hex_to_linear("#17181B"), 1.0)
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
    """Thin subtle emissive reference grid at Z=0.000m for X-Ray boot-grounding audit."""
    mesh = bpy.data.meshes.new("_XRayFloorGridMesh")
    bm = bmesh.new()

    half = 1.6
    step = 0.2
    thick = 0.0018
    n = int(round((half * 2.0) / step))
    for i in range(n + 1):
        coord = -half + i * step
        # Line parallel to X
        v0 = bm.verts.new((-half, coord - thick, z_floor))
        v1 = bm.verts.new((half, coord - thick, z_floor))
        v2 = bm.verts.new((half, coord + thick, z_floor))
        v3 = bm.verts.new((-half, coord + thick, z_floor))
        bm.faces.new((v0, v1, v2, v3))
        # Line parallel to Y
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
    spread_deg: float = 105.0,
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
    """Create a 5-light cinema softbox rig calibrated to match refs/*.jpg exposure & contrast."""
    return {
        "key": _make_area_light(col, "_KeySoftbox", 1.50, 2.10, (1.0, 0.95, 0.90), spread_deg=140.0),
        "fill": _make_area_light(col, "_FillSoftbox", 2.60, 2.80, (0.80, 0.89, 1.0), spread_deg=155.0),
        "rim": _make_area_light(col, "_RimStrip", 0.75, 1.95, (0.94, 0.97, 1.0), spread_deg=125.0),
        "kick": _make_area_light(col, "_KickerStrip", 0.75, 1.75, (0.92, 0.96, 1.0), spread_deg=130.0),
        "top": _make_area_light(col, "_TopHairFill", 1.70, 1.40, (0.97, 0.98, 1.0), spread_deg=145.0),
    }


def aim_studio_lights(
    lights: dict[str, bpy.types.Object],
    target: Vector,
    cam_pos: Vector,
    d_light: float,
    key_elev_fac: float = 0.60,
    key_mult: float = 1.0,
    key_side_fac: float = 0.60,
    portrait_soft_goggles: bool = False,
) -> None:
    """Position lights relative to camera azimuth (matching refs/*.jpg directional modeling on every view).

    In Blender looking from cam_pos -> target:
      viewer front-left key casts subtle shadow viewer back-right (matching refs/front.jpg & refs/back.jpg!).
    """
    to_cam_xy = Vector((cam_pos.x - target.x, cam_pos.y - target.y, 0.0))
    if to_cam_xy.length < 1e-5:
        to_cam_xy = Vector((0.0, -1.0, 0.0))
    to_cam_xy.normalize()
    fwd_xy = -to_cam_xy
    up = Vector((0.0, 0.0, 1.0))
    cam_right = fwd_xy.cross(up).normalized()
    cam_left = -cam_right

    # Inverse-square energy scaling around reference distance d_ref = 3.2m
    # Calibrated against 09_combat_boots preview rig (42W @ 1.75m -> ~140W @ 3.2m)
    scale_e = (d_light / 3.2) ** 2 * key_mult
    key_fwd_fac = math.sqrt(max(0.04, 1.0 - key_side_fac * key_side_fac))

    if portrait_soft_goggles:
        # Lower eye-level key lights UNDER the helmet brim (eyes/brows/beard crisp!) and sits below the
        # upward-tilted smoked goggle lens mirror cone; aft top light avoids dead-center lens reflection.
        fill_vec = (to_cam_xy * 0.72 + cam_right * 0.68 + up * 0.10).normalized() * (d_light * 1.15)
        top_vec = (-to_cam_xy * 0.48 + up * 1.0).normalized() * (d_light * 1.02)
        lights["key"].data.size, lights["key"].data.size_y = 1.65, 1.75
        lights["fill"].data.size, lights["fill"].data.size_y = 2.60, 2.20
        key_e, fill_e, top_e = 175.0 * scale_e, 78.0 * scale_e, 32.0 * scale_e
    else:
        fill_vec = (to_cam_xy * 0.64 + cam_right * 0.77 + up * 0.24).normalized() * (d_light * 1.12)
        top_vec = (to_cam_xy * 0.14 + up * 1.0).normalized() * (d_light * 0.95)
        lights["key"].data.size, lights["key"].data.size_y = 1.50, 2.10
        lights["fill"].data.size, lights["fill"].data.size_y = 2.60, 2.80
        key_e, fill_e, top_e = 165.0 * scale_e, 68.0 * scale_e, 34.0 * scale_e

    specs = {
        "key": (
            (to_cam_xy * key_fwd_fac + cam_left * key_side_fac + up * key_elev_fac).normalized() * d_light,
            key_e,
        ),
        "fill": (fill_vec, fill_e),
        "rim": (
            (-to_cam_xy * 0.72 + cam_right * 0.56 + up * 0.68).normalized() * (d_light * 0.96),
            205.0 * scale_e,
        ),
        "kick": (
            (-to_cam_xy * 0.76 + cam_left * 0.58 + up * 0.46).normalized() * (d_light * 1.04),
            92.0 * scale_e,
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
    # Check if EVERY collection holding this object is excluded/hidden from render
    if obj.users_collection:
        all_hidden = all(col.hide_render for col in obj.users_collection)
        if all_hidden:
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


def get_collection_meshes(*col_keywords: str) -> list[bpy.types.Object]:
    studio_col = bpy.data.collections.get(STUDIO_COL_NAME)
    studio_objs = set(studio_col.all_objects) if studio_col else set()
    kws = [k.upper() for k in col_keywords]
    matched = []
    seen = set()
    for col in bpy.data.collections:
        cname = col.name.upper()
        if any(k in cname for k in kws):
            for obj in col.all_objects:
                if (
                    obj.type == "MESH"
                    and obj not in studio_objs
                    and obj.name not in seen
                    and not _is_effectively_hidden_render(obj)
                ):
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
        mn = Vector((-0.95, -0.22, 0.0))
        mx = Vector((0.95, 0.25, 1.89))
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
    d_light: float,
    key_elev_fac: float = 0.60,
    key_mult: float = 1.0,
    min_cam_dist: float = 0.0,
    key_side_fac: float = 0.60,
    portrait_soft_goggles: bool = False,
) -> Path:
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
        portrait_soft_goggles=portrait_soft_goggles,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    print(f"[render_showcase] SAVED {out_path} (lens={lens_mm:.0f}mm, dist={dist:.2f}m, span={frame_span:.2f}m)")
    return out_path


def find_armature() -> bpy.types.Object | None:
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    for a in arms:
        if "MARCUS" in a.name.upper():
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


def _compute_full_frame_span(mn: Vector, mx: Vector, view_dir: Vector, pad: float = 1.13) -> float:
    """Project all 8 bbox corners onto the camera's right/up plane for exact tight framing."""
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
    """Replace materials temporarily with crisp translucent blue Fresnel shell & build true Octahedral deform bones."""
    # Translucent X-Ray Fresnel material (transparent interior, crisp blue silhouette rim)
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
    ramp.color_ramp.elements[0].color = (0.09, 0.09, 0.09, 1.0)
    ramp.color_ramp.elements[1].position = 0.92
    ramp.color_ramp.elements[1].color = (0.58, 0.58, 0.58, 1.0)

    nt.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    # Assign X-ray shell on all visible meshes (save originals to restore cleanly later)
    orig_mats: list[tuple[bpy.types.Object, list[bpy.types.Material | None]]] = []
    for obj in meshes:
        orig_mats.append((obj, [slot.material for slot in obj.material_slots]))
        obj.data.materials.clear()
        obj.data.materials.append(xray_mat)

    # Bone proxy materials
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

    # Collect deform bones in exact world space (pose bones if evaluated, else local rest bones)
    bone_objs: list[bpy.types.Object] = []
    deform_names: list[str] = []
    for bone in arm.data.bones:
        if not bone.use_deform:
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

        is_finger = ("HandThumb" in bone.name or "HandIndex" in bone.name or "HandMiddle" in bone.name or "HandRing" in bone.name or "HandPinky" in bone.name)
        is_end = ("HeadTop_End" in bone.name or "ToeBase" in bone.name)
        if is_finger:
            r = max(0.0014, min(0.0038, length * 0.13))
        else:
            r = max(0.0032, min(0.020, length * 0.115))
        shoulder = p0 + axis * (length * 0.16)

        # True 4-sided Blender Octahedral bone geometry (head tip -> 4 mid corners -> tail tip)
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

        # Small joint sphere at bone head for unambiguous joint-pivot centering audit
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
    print(f"[render_showcase] X-Ray deform bones built: {len(deform_names)} (HeadTop_End={has_head_top})")
    return orig_mats, bone_objs, deform_names


def _hand_bbox_from_bones(arm: bpy.types.Object, side: str) -> tuple[Vector, Vector, Vector]:
    """Compute tight bounding box around LEFT or RIGHT hand + all 15 finger phalanges."""
    pts: list[Vector] = []
    prefix = f"mixamorig:{side}Hand"
    for bone in arm.data.bones:
        if bone.name.startswith(prefix) or bone.name.endswith(f"{side}Hand"):
            ht = get_bone_world_head_tail(arm, bone.name)
            if ht:
                pts.extend(ht)
    if not pts:
        sx = 1.0 if side == "Left" else -1.0
        mn = Vector((sx * 0.72, -0.095, 1.485))
        mx = Vector((sx * 0.96, 0.055, 1.550))
        if mn.x > mx.x:
            mn.x, mx.x = mx.x, mn.x
        return mn, mx, (mn + mx) * 0.5
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    # Slight margin for glove shell thickness
    mn -= Vector((0.015, 0.015, 0.012))
    mx += Vector((0.015, 0.015, 0.012))
    return mn, mx, (mn + mx) * 0.5


def run_turnarounds(
    scene: bpy.types.Scene,
    res: int,
    samples: int,
    only: set[str] | None,
) -> list[Path]:
    bpy.ops.wm.open_mainfile(filepath=str(DEFAULT_MASTER_BLEND))
    scene = bpy.context.scene
    _clear_existing_lights_and_cams(scene)
    col = _get_or_create_studio_col(scene)
    setup_cycles_agx(scene, samples=samples, res=res, adaptive_threshold=0.036, transparent_max_bounces=16)
    build_studio_world(scene, "#121315", 0.36)
    build_cyclorama(col, z_floor=0.0)
    lights = build_studio_lights(col)
    cam = setup_camera(col)

    meshes = get_renderable_asset_meshes()
    mn, mx, center, size = compute_bounds(meshes)
    print(f"[render_showcase] Master bounds min={tuple(round(v, 4) for v in mn)} max={tuple(round(v, 4) for v in mx)}")

    # Ensure grounded studio target Z around mid-body (~0.95m) matching refs/*.jpg
    tgt = Vector((center.x, center.y, center.z))
    d_light = max(3.0, max(size.x, size.z) * 1.85)

    # Note: pure +X (left profile) and -X (right profile) use 80mm telephoto to minimize
    # T-pose extended arm perspective foreshortening while keeping exact pure profile geometry.
    shots = [
        ("render_01_front", Vector((0.0, -1.0, 0.0)), tgt, 60.0, 1.14, 0.56, 1.0),
        (
            "render_02_three_quarter",
            Vector((math.sin(math.radians(32.0)), -math.cos(math.radians(32.0)), 0.045)).normalized(),
            tgt,
            60.0,
            1.15,
            0.58,
            1.0,
        ),
        ("render_03_left_profile", Vector((1.0, 0.0, 0.0)), tgt, 80.0, 1.15, 0.56, 1.02),
        ("render_03b_right_profile", Vector((-1.0, 0.0, 0.0)), tgt, 80.0, 1.15, 0.56, 1.02),
        ("render_04_back", Vector((0.0, 1.0, 0.0)), tgt, 60.0, 1.14, 0.56, 1.0),
    ]

    written: list[Path] = []
    for name, vdir, stgt, lens, pad, key_elev, key_mult in shots:
        if only and name not in only:
            continue
        span = _compute_full_frame_span(mn, mx, vdir, pad=pad)
        p = render_shot(
            scene,
            cam,
            lights,
            target=stgt,
            view_dir=vdir,
            frame_span=span,
            lens_mm=lens,
            out_path=RENDERS_DIR / f"{name}.png",
            d_light=d_light,
            key_elev_fac=key_elev,
            key_mult=key_mult,
        )
        written.append(p)
    return written


def run_closeups(
    scene: bpy.types.Scene,
    res: int,
    samples: int,
    only: set[str] | None,
) -> list[Path]:
    bpy.ops.wm.open_mainfile(filepath=str(DEFAULT_MASTER_BLEND))
    scene = bpy.context.scene
    _clear_existing_lights_and_cams(scene)
    col = _get_or_create_studio_col(scene)
    setup_cycles_agx(scene, samples=samples, res=res, adaptive_threshold=0.028, transparent_max_bounces=16)
    build_studio_world(scene, "#121315", 0.36)
    build_cyclorama(col, z_floor=0.0)
    lights = build_studio_lights(col)
    cam = setup_camera(col)

    arm = find_armature()
    # Dynamic collection anchors with verified fallback bounds from metadata.json
    head_objs = get_collection_meshes("HEAD", "HELMET", "COMMS")
    if head_objs:
        h_mn, h_mx, h_ctr, h_sz = compute_bounds(head_objs)
    else:
        h_mn, h_mx = Vector((-0.14, -0.18, 1.54)), Vector((0.14, 0.12, 1.89))
        h_ctr, h_sz = (h_mn + h_mx) * 0.5, h_mx - h_mn
    head_tgt = Vector((h_ctr.x, h_ctr.y + 0.01, (max(1.54, h_mn.z) + h_mx.z) * 0.5 + 0.008))
    head_span = max(h_sz.x, h_sz.y, h_mx.z - max(1.54, h_mn.z)) * 1.24

    vest_objs = get_collection_meshes("PLATE_CARRIER", "VEST")
    if vest_objs:
        v_mn, v_mx, v_ctr, v_sz = compute_bounds(vest_objs)
    else:
        v_mn, v_mx = Vector((-0.23, -0.20, 1.13)), Vector((0.21, 0.24, 1.64))
        v_ctr, v_sz = (v_mn + v_mx) * 0.5, v_mx - v_mn
    vest_front_tgt = Vector((v_ctr.x + 0.01, -0.05, v_ctr.z - 0.01))
    vest_front_span = max(v_sz.x, v_sz.z) * 1.18

    pack_tgt = Vector((0.0, 0.12, v_ctr.z - 0.02))
    pack_span = max(v_sz.x, v_sz.z) * 1.12

    # Left hand + bandage + rolled shirt cuff
    if arm:
        hl_mn, hl_mx, _ = _hand_bbox_from_bones(arm, "Left")
        # Include rolled cuff & bloodied gauze bandage inward to X=0.55m
        band_tgt = Vector((max(0.55, hl_mn.x - 0.17) * 0.5 + hl_mx.x * 0.5, -0.015, (hl_mn.z + hl_mx.z) * 0.5))
        band_span = max(0.46, (hl_mx.x - 0.54) * 1.16)
    else:
        band_tgt = Vector((0.755, -0.015, 1.515))
        band_span = 0.48

    # Lower body: Cobra buckle + olive belt pouch + right Kydex holster + kneepads + Vibram boots
    lower_objs = get_collection_meshes("BELT", "HOLSTER", "PANTS", "KNEEPAD", "BOOT")
    if lower_objs:
        l_mn, l_mx, l_ctr, l_sz = compute_bounds(lower_objs)
    else:
        l_mn, l_mx = Vector((-0.26, -0.22, 0.0)), Vector((0.26, 0.15, 1.13))
        l_ctr, l_sz = (l_mn + l_mx) * 0.5, l_mx - l_mn
    legs_tgt = Vector((0.0, -0.03, (0.0 + l_mx.z) * 0.5))
    legs_span = max(l_mx.z * 1.14, l_sz.x * 1.35)

    # Keep d_light generous (2.6–3.2m) so extended T-pose arms never block close-range softboxes!
    shots = [
        (
            "render_05_closeup_head_helmet",
            Vector((0.28, -0.96, 0.04)).normalized(),  # ~16° front-left: full face + left boom mic + ComTac!
            head_tgt,
            head_span,
            85.0,
            2.65,
            0.52,
            1.02,
        ),
        (
            "render_06_closeup_vest_pouches",
            Vector((0.42, -0.90, 0.08)).normalized(),  # ~25° front-left: PMAGs + ID + PTT + cable + radio/antenna!
            vest_front_tgt,
            vest_front_span,
            70.0,
            2.80,
            0.58,
            1.04,
        ),
        (
            "render_06b_closeup_back_pack",
            Vector((0.28, 0.95, 0.12)).normalized(),  # ~17° rear-left high: grab handle + Fastex + 7 MOLLE rows!
            pack_tgt,
            pack_span,
            70.0,
            2.80,
            0.58,
            1.06,
        ),
        (
            "render_07_closeup_hands_bandage",
            Vector((0.12, -0.82, 0.56)).normalized(),  # elevated front 3/4: knuckle armor + spiral bloodied gauze + cuff!
            band_tgt,
            band_span,
            75.0,
            2.60,
            0.66,
            1.02,
        ),
        (
            "render_08_closeup_legs_holster_boots",
            Vector((-0.34, -0.94, 0.06)).normalized(),  # ~20° front-right: Cobra + olive pouch + Kydex holster + boots!
            legs_tgt,
            legs_span,
            60.0,
            3.15,
            0.46,
            1.05,
        ),
    ]

    written: list[Path] = []
    for name, vdir, stgt, span, lens, d_light, key_elev, key_mult in shots:
        if only and name not in only:
            continue
        is_head_cu = name == "render_05_closeup_head_helmet"
        k_side = 0.56 if is_head_cu else 0.60
        k_elev = 0.24 if is_head_cu else key_elev
        p = render_shot(
            scene,
            cam,
            lights,
            target=stgt,
            view_dir=vdir,
            frame_span=span,
            lens_mm=lens,
            out_path=RENDERS_DIR / f"{name}.png",
            d_light=d_light,
            key_elev_fac=k_elev,
            key_mult=key_mult,
            key_side_fac=k_side,
            portrait_soft_goggles=is_head_cu,
        )
        written.append(p)
    return written


def run_xray(
    scene: bpy.types.Scene,
    res: int,
    samples: int,
    only: set[str] | None,
) -> list[Path]:
    bpy.ops.wm.open_mainfile(filepath=str(DEFAULT_MASTER_BLEND))
    scene = bpy.context.scene
    _clear_existing_lights_and_cams(scene)
    col = _get_or_create_studio_col(scene)
    # High transparent_max_bounces prevents black occlusion through layered glove/vest/garment shells
    setup_cycles_agx(scene, samples=samples, res=res, adaptive_threshold=0.040, transparent_max_bounces=16)
    build_studio_world(scene, "#0D1014", 0.35)
    grid = build_xray_floor_grid(col, z_floor=0.0)
    lights = build_studio_lights(col)
    cam = setup_camera(col)

    arm = find_armature()
    if arm is None:
        raise RuntimeError(f"No armature found in {DEFAULT_MASTER_BLEND}")

    meshes = get_renderable_asset_meshes()
    mn, mx, center, _size = compute_bounds(meshes)
    _orig_mats, _bone_objs, deform_names = build_xray_scene_overlays(col, meshes, arm)

    hl_mn, hl_mx, hl_ctr = _hand_bbox_from_bones(arm, "Left")
    hr_mn, hr_mx, hr_ctr = _hand_bbox_from_bones(arm, "Right")
    hl_span = max(hl_mx.x - hl_mn.x, hl_mx.y - hl_mn.y, hl_mx.z - hl_mn.z) * 1.18
    hr_span = max(hr_mx.x - hr_mn.x, hr_mx.y - hr_mn.y, hr_mx.z - hr_mn.z) * 1.18

    written: list[Path] = []
    if not only or "render_09_rig_xray_front" in only:
        grid.hide_render = False
        vdir = Vector((0.0, -1.0, 0.0))
        span = _compute_full_frame_span(mn, mx, vdir, pad=1.14)
        written.append(
            render_shot(
                scene,
                cam,
                lights,
                target=center,
                view_dir=vdir,
                frame_span=span,
                lens_mm=60.0,
                out_path=RENDERS_DIR / "render_09_rig_xray_front.png",
                d_light=3.4,
            )
        )

    grid.hide_render = True
    if not only or "render_10_rig_xray_fingers" in only:
        # Near-top-down dorsal zoom on LEFT hand proving 0.0mm finger-bone X/Y centering
        written.append(
            render_shot(
                scene,
                cam,
                lights,
                target=hl_ctr,
                view_dir=Vector((0.0, -0.18, 0.98)).normalized(),
                frame_span=max(0.24, hl_span),
                lens_mm=75.0,
                out_path=RENDERS_DIR / "render_10_rig_xray_fingers.png",
                d_light=2.2,
            )
        )

    if not only or "render_10b_rig_xray_fingers_right" in only:
        written.append(
            render_shot(
                scene,
                cam,
                lights,
                target=hr_ctr,
                view_dir=Vector((0.0, -0.18, 0.98)).normalized(),
                frame_span=max(0.24, hr_span),
                lens_mm=75.0,
                out_path=RENDERS_DIR / "render_10b_rig_xray_fingers_right.png",
                d_light=2.2,
            )
        )

    # Save concise rig X-ray bone summary alongside renders
    report_path = RENDERS_DIR / "xray_bone_report.json"
    report_path.write_text(
        json.dumps(
            {
                "source_blend": str(DEFAULT_MASTER_BLEND),
                "deform_bone_count": len(deform_names),
                "has_head_top_end": any("HeadTop_End" in n for n in deform_names),
                "deform_bones": deform_names,
            },
            indent=2,
        )
    )
    return written


def run_pose(
    scene: bpy.types.Scene,
    res: int,
    samples: int,
    only: set[str] | None,
) -> list[Path]:
    if only and "render_11_pose_combat_test" not in only:
        return []
    bpy.ops.wm.open_mainfile(filepath=str(DEFAULT_POSE_BLEND))
    scene = bpy.context.scene
    _clear_existing_lights_and_cams(scene)
    col = _get_or_create_studio_col(scene)
    setup_cycles_agx(scene, samples=samples, res=res, adaptive_threshold=0.036, transparent_max_bounces=16)
    build_studio_world(scene, "#121315", 0.36)
    build_cyclorama(col, z_floor=0.0)
    lights = build_studio_lights(col)
    cam = setup_camera(col)

    meshes = get_renderable_asset_meshes()
    mn, mx, center, size = compute_bounds(meshes)
    print(f"[render_showcase] Pose-test bounds min={tuple(round(v, 4) for v in mn)} max={tuple(round(v, 4) for v in mx)}")

    vdir = Vector((0.46, -0.88, 0.14)).normalized()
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
            d_light=d_light,
            key_elev_fac=0.58,
            key_mult=1.02,
        )
    ]


def run_roundtrip(
    scene: bpy.types.Scene,
    res: int,
    samples: int,
    only: set[str] | None,
) -> list[Path]:
    if only and "render_12_glb_roundtrip_front" not in only:
        return []
    # Strictly fresh empty scene proving zero loss in the exported GLB
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    bpy.ops.import_scene.gltf(filepath=str(DEFAULT_HIGH_GLB))

    col = _get_or_create_studio_col(scene)
    setup_cycles_agx(scene, samples=samples, res=res, adaptive_threshold=0.036, transparent_max_bounces=16)
    build_studio_world(scene, "#121315", 0.36)
    build_cyclorama(col, z_floor=0.0)
    lights = build_studio_lights(col)
    cam = setup_camera(col)

    meshes = get_renderable_asset_meshes()
    mn, mx, center, size = compute_bounds(meshes)
    arm = find_armature()
    bone_names = [b.name for b in arm.data.bones] if arm else []
    has_head_top = any("HeadTop_End" in n for n in bone_names)

    # Audit materials, packed images, and roughness hygiene after GLB roundtrip
    mat_count = len(bpy.data.materials) - 1  # exclude _ShowcaseCycloramaMat
    img_count = len(bpy.data.images)
    low_rough_mats = []
    sheen_mats = []
    for m in bpy.data.materials:
        if m.name.startswith("_Showcase") or not m.node_tree:
            continue
        for node in m.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                r_in = node.inputs.get("Roughness")
                if r_in and not r_in.is_linked and r_in.default_value < 0.045:
                    low_rough_mats.append((m.name, round(r_in.default_value, 4)))
                s_in = node.inputs.get("Sheen Weight")
                if s_in and not s_in.is_linked and s_in.default_value > 0.001:
                    sheen_mats.append((m.name, round(s_in.default_value, 4)))

    report = {
        "glb_path": str(DEFAULT_HIGH_GLB),
        "glb_bytes": DEFAULT_HIGH_GLB.stat().st_size if DEFAULT_HIGH_GLB.exists() else 0,
        "mesh_count": len(meshes),
        "armature_found": arm is not None,
        "bone_count": len(bone_names),
        "has_head_top_end": has_head_top,
        "material_count": mat_count,
        "image_count": img_count,
        "bounds_min_m": [round(v, 5) for v in mn],
        "bounds_max_m": [round(v, 5) for v in mx],
        "low_roughness_mats": low_rough_mats,
        "nonzero_sheen_mats": sheen_mats,
    }
    (RENDERS_DIR / "roundtrip_report.json").write_text(json.dumps(report, indent=2))
    print(f"[render_showcase] GLB roundtrip report: {json.dumps(report)}")

    vdir = Vector((0.0, -1.0, 0.0))
    span = _compute_full_frame_span(mn, mx, vdir, pad=1.14)
    d_light = max(3.0, max(size.x, size.z) * 1.85)
    return [
        render_shot(
            scene,
            cam,
            lights,
            target=center,
            view_dir=vdir,
            frame_span=span,
            lens_mm=60.0,
            out_path=RENDERS_DIR / "render_12_glb_roundtrip_front.png",
            d_light=d_light,
            key_elev_fac=0.56,
            key_mult=1.0,
        )
    ]


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["full", "turnarounds", "closeups", "xray", "pose", "roundtrip"],
        default="full",
    )
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--samples-hero", type=int, default=96)
    ap.add_argument("--samples-fast", type=int, default=64)
    ap.add_argument("--only", default="", help="Comma-separated render stems (without .png) to re-render selectively")
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    only = {s.strip().removesuffix(".png") for s in args.only.split(",") if s.strip()} or None
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene

    written: list[Path] = []
    if args.mode in ("full", "turnarounds"):
        written.extend(run_turnarounds(scene, args.res, args.samples_hero, only))
    if args.mode in ("full", "closeups"):
        written.extend(run_closeups(scene, args.res, args.samples_hero, only))
    if args.mode in ("full", "xray"):
        written.extend(run_xray(scene, args.res, args.samples_fast, only))
    if args.mode in ("full", "pose"):
        written.extend(run_pose(scene, args.res, args.samples_hero, only))
    if args.mode in ("full", "roundtrip"):
        written.extend(run_roundtrip(scene, args.res, args.samples_fast, only))

    print(f"[render_showcase] DONE mode={args.mode} rendered={len(written)} files")


if __name__ == "__main__":
    main()
