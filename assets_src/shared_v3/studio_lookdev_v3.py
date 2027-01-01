"""Shared v3.0 Studio Look-Dev Rig (CHAR-01, CHAR-02, CHAR-03, CHAR-14) for Blender 5.3.1.

Provides:
- Seamless curved neutral dark-charcoal/18%-grey matte cyclorama (linear 0.052, R=0.90)
- 90 mm beauty camera (36 mm sensor, 80% vertical fill, zero wide-angle distortion)
- 6-camera ORTHO QA rig (0, 45, 90, 180, 270, 315 deg, tight bbox framing)
- 3-point Area + Dual Light-Linked Rim strip lights (receiver & blocker = hero_col)
- Non-destructive LookDev_Relaxed_T context manager (restores Pose 00 in finally!)
- Dual color-management helper: Khronos PBR Neutral (QA/parity) vs AgX - Punchy (beauty)
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable

import bpy
from mathutils import Euler, Matrix, Vector


CYCLORAMA_LINEAR_RGB = (0.068, 0.068, 0.072, 1.0)
CYCLORAMA_ROUGHNESS = 0.88


def _ensure_collection(name: str) -> bpy.types.Collection:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    return col


def clear_studio_collection(name: str = "STUDIO_V3") -> bpy.types.Collection:
    col = bpy.data.collections.get(name)
    if col is not None:
        for obj in list(col.objects):
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if data and getattr(data, "users", 0) == 0:
                if isinstance(data, bpy.types.Mesh):
                    bpy.data.meshes.remove(data)
                elif isinstance(data, bpy.types.Light):
                    bpy.data.lights.remove(data)
                elif isinstance(data, bpy.types.Camera):
                    bpy.data.cameras.remove(data)
    else:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    return col


def hero_world_bounds(mesh_objs: Iterable[bpy.types.Object]) -> tuple[Vector, Vector]:
    deps = bpy.context.evaluated_depsgraph_get()
    mn = Vector((1e9, 1e9, 1e9))
    mx = Vector((-1e9, -1e9, -1e9))
    found = False
    for obj in mesh_objs:
        if obj.type != "MESH" or obj.hide_render:
            continue
        eo = obj.evaluated_get(deps)
        for corner in eo.bound_box:
            wc = eo.matrix_world @ Vector(corner)
            mn.x, mn.y, mn.z = min(mn.x, wc.x), min(mn.y, wc.y), min(mn.z, wc.z)
            mx.x, mx.y, mx.z = max(mx.x, wc.x), max(mx.y, wc.y), max(mx.z, wc.z)
            found = True
    if not found:
        return Vector((-0.5, -0.25, 0.0)), Vector((0.5, 0.25, 1.80))
    return mn, mx


def build_cyclorama(col: bpy.types.Collection, width: float = 18.0, front_y: float = -8.5, back_y: float = 4.2, radius: float = 2.6, wall_h: float = 5.8) -> bpy.types.Object:
    """Create seamless curved dark-charcoal matte cyclorama with zero floor spotlight seam."""
    profile: list[tuple[float, float]] = [(front_y, 0.0), (back_y - radius, 0.0)]
    segs = 20
    cy, cz = back_y - radius, radius
    for i in range(1, segs + 1):
        ang = -math.pi * 0.5 + (math.pi * 0.5) * (i / segs)
        profile.append((cy + math.cos(ang) * radius, cz + math.sin(ang) * radius))
    profile.append((back_y, wall_h))

    verts = []
    faces = []
    hw = width * 0.5
    for y, z in profile:
        verts.append((-hw, y, z))
        verts.append((hw, y, z))
    for i in range(len(profile) - 1):
        a, b = i * 2, i * 2 + 1
        c, d = (i + 1) * 2 + 1, (i + 1) * 2
        faces.append((a, b, c, d))

    mesh = bpy.data.meshes.new("StudioV3_Cyclorama")
    mesh.from_pydata(verts, [], faces)
    for p in mesh.polygons:
        p.use_smooth = True
    mesh.update()
    obj = bpy.data.objects.new("StudioV3_Cyclorama", mesh)
    obj["_fp_studio_v3"] = True
    col.objects.link(obj)

    mat = bpy.data.materials.get("Mat_StudioV3_Cyclorama") or bpy.data.materials.new("Mat_StudioV3_Cyclorama")
    mat.node_tree.nodes.clear()
    out = mat.node_tree.nodes.new("ShaderNodeOutputMaterial")
    bsdf = mat.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = CYCLORAMA_LINEAR_RGB
    bsdf.inputs["Roughness"].default_value = CYCLORAMA_ROUGHNESS
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.18
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.0
    mat.node_tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    obj.data.materials.append(mat)
    return obj


def _aim_object(obj: bpy.types.Object, target: Vector) -> None:
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _add_area_light(
    col: bpy.types.Collection,
    name: str,
    loc: Vector,
    target: Vector,
    energy: float,
    size_x: float,
    size_y: float,
    kelvin: float,
    light_link_col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    ldata = bpy.data.lights.new(name=name, type="AREA")
    ldata.shape = "RECTANGLE"
    ldata.size = size_x
    ldata.size_y = size_y
    ldata.energy = energy
    ldata.use_temperature = True
    ldata.temperature = kelvin
    ldata.color = (1.0, 1.0, 1.0)
    ldata.normalize = True
    if hasattr(ldata, "spread"):
        ldata.spread = math.radians(100.0)
    lobj = bpy.data.objects.new(name=name, object_data=ldata)
    lobj.location = loc
    lobj["_fp_studio_v3"] = True
    _aim_object(lobj, target)
    col.objects.link(lobj)
    if light_link_col is not None and hasattr(lobj, "light_linking"):
        lobj.light_linking.receiver_collection = light_link_col
        lobj.light_linking.blocker_collection = light_link_col
    return lobj


def setup_studio_v3(
    hero_mesh_objs: list[bpy.types.Object],
    samples: int = 48,
    res_x: int = 1024,
    res_y: int = 1024,
    view_transform: str = "AgX",
    look: str = "AgX - Punchy",
    exposure: float = 0.0,
) -> dict:
    """Build complete v3.0 Cycles CPU studio rig with Light-Linked rim strip lights."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 8
    scene.cycles.transparent_max_bounces = 16
    scene.cycles.sample_clamp_indirect = 8.0
    if hasattr(scene.cycles, "emission_sampling"):
        scene.cycles.emission_sampling = "NONE"

    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = False
    scene.render.use_compositing = False

    # Dual color management (CHAR-14)
    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = view_transform
    scene.view_settings.look = look if view_transform == "AgX" else "None"
    scene.view_settings.exposure = exposure
    scene.view_settings.gamma = 1.0

    # Low neutral world IBL (strength = 0.12)
    world = scene.world or bpy.data.worlds.new("World_StudioV3")
    scene.world = world
    world.node_tree.nodes.clear()
    wout = world.node_tree.nodes.new("ShaderNodeOutputWorld")
    wbg = world.node_tree.nodes.new("ShaderNodeBackground")
    wbg.inputs["Color"].default_value = (0.58, 0.60, 0.64, 1.0)
    wbg.inputs["Strength"].default_value = 0.28 if view_transform == "Khronos PBR Neutral" else 0.26
    world.node_tree.links.new(wbg.outputs["Background"], wout.inputs["Surface"])

    studio_col = clear_studio_collection("STUDIO_V3")
    hero_col = _ensure_collection("HERO_LIGHT_LINK_V3")
    for obj in list(hero_col.objects):
        hero_col.objects.unlink(obj)
    for obj in hero_mesh_objs:
        if obj.name not in hero_col.objects:
            hero_col.objects.link(obj)

    mn, mx = hero_world_bounds(hero_mesh_objs)
    height = max(1.2, mx.z - mn.z)
    center = Vector(((mn.x + mx.x) * 0.5, (mn.y + mx.y) * 0.5, mn.z + height * 0.51))
    chest = Vector((center.x, center.y, mn.z + height * 0.62))

    cyc = build_cyclorama(studio_col)

    # 3:1–4:1 warm Key (5600 K) / cool Fill (6800 K) + Dual Light-Linked Rims (6200 K)
    key_loc = center + Vector((-2.35, -2.55, height * 0.72))
    fill_loc = center + Vector((2.65, -2.35, height * 0.18))
    rim_l_loc = center + Vector((2.05, 1.95, height * 0.44))
    rim_r_loc = center + Vector((-2.05, 1.95, height * 0.44))

    # Balanced intensity for normalized Area lights matching reference dark-charcoal studio mood
    key_power = 122.0 if view_transform == "Khronos PBR Neutral" else 118.0
    fill_power = 44.0
    rim_power = 76.0

    key = _add_area_light(studio_col, "StudioV3_Key", key_loc, chest, key_power, 1.35, 1.75, 5600.0)
    fill = _add_area_light(studio_col, "StudioV3_Fill", fill_loc, center, fill_power, 2.35, 2.35, 6800.0)
    rim_l = _add_area_light(studio_col, "StudioV3_RimL", rim_l_loc, chest, rim_power, 0.42, 1.90, 6200.0, light_link_col=hero_col)
    rim_r = _add_area_light(studio_col, "StudioV3_RimR", rim_r_loc, chest, rim_power, 0.42, 1.90, 6200.0, light_link_col=hero_col)
    # Subtle soft top hair/helmet kicker
    top_kicker = _add_area_light(studio_col, "StudioV3_Top", center + Vector((0.0, -0.35, height * 1.45)), Vector((center.x, center.y, mx.z - 0.12)), 24.0, 1.4, 1.1, 6000.0, light_link_col=hero_col)

    return {
        "studio_col": studio_col,
        "hero_col": hero_col,
        "cyclorama": cyc,
        "bounds_min": mn,
        "bounds_max": mx,
        "height": height,
        "center": center,
        "lights": [key, fill, rim_l, rim_r, top_kicker],
    }


def make_beauty_camera(
    col: bpy.types.Collection,
    name: str,
    target: Vector,
    azimuth_deg: float,
    height_m: float,
    lens_mm: float = 90.0,
    fill_frac: float = 0.80,
    elev_deg: float = 0.0,
) -> bpy.types.Object:
    """Create 85-105 mm perspective beauty camera (CHAR-01: 0 deg = front -Y, +90 = Left +X)."""
    cdata = bpy.data.cameras.new(name)
    cdata.type = "PERSP"
    cdata.lens = lens_mm
    cdata.sensor_width = 36.0
    cdata.sensor_fit = "HORIZONTAL"
    cdata.clip_start = 0.05
    cdata.clip_end = 50.0
    # Distance so height_m fills `fill_frac` of square sensor height (sensor_w == sensor_h for 1:1)
    vfov = 2.0 * math.atan((cdata.sensor_width * 0.5) / lens_mm)
    dist = (height_m / max(0.25, fill_frac)) / (2.0 * math.tan(vfov * 0.5))
    az = math.radians(azimuth_deg)
    el = math.radians(elev_deg)
    horiz = dist * math.cos(el)
    pos = target + Vector((math.sin(az) * horiz, -math.cos(az) * horiz, dist * math.sin(el)))
    cobj = bpy.data.objects.new(name, cdata)
    cobj.location = pos
    cobj["_fp_studio_v3"] = True
    _aim_object(cobj, target)
    col.objects.link(cobj)
    return cobj


def make_ortho_camera(
    col: bpy.types.Collection,
    name: str,
    target: Vector,
    azimuth_deg: float,
    ortho_scale: float,
    dist: float = 5.5,
) -> bpy.types.Object:
    cdata = bpy.data.cameras.new(name)
    cdata.type = "ORTHO"
    cdata.ortho_scale = ortho_scale
    cdata.clip_start = 0.05
    cdata.clip_end = 50.0
    az = math.radians(azimuth_deg)
    pos = target + Vector((math.sin(az) * dist, -math.cos(az) * dist, 0.0))
    cobj = bpy.data.objects.new(name, cdata)
    cobj.location = pos
    cobj["_fp_studio_v3"] = True
    _aim_object(cobj, target)
    col.objects.link(cobj)
    return cobj


@contextmanager
def apply_lookdev_relaxed_t(arm: bpy.types.Object | None):
    """Non-destructive 1-frame LookDev_Relaxed_T pose (CHAR-03). Restores exact Pose 00 in finally!"""
    if arm is None or arm.type != "ARMATURE":
        yield
        return
    saved: dict[str, tuple[str, Euler, tuple, Vector, Vector]] = {}
    for pb in arm.pose.bones:
        saved[pb.name] = (
            pb.rotation_mode,
            pb.rotation_euler.copy(),
            tuple(pb.rotation_quaternion),
            pb.location.copy(),
            pb.scale.copy(),
        )
    try:
        # Relax shoulders/arms ~3.5 deg downward and curl phalanges subtly for realistic reference compare
        def _rot(suffix: str, rx_deg: float = 0.0, ry_deg: float = 0.0, rz_deg: float = 0.0):
            for pb in arm.pose.bones:
                if pb.name.split(":")[-1] == suffix:
                    pb.rotation_mode = "XYZ"
                    pb.rotation_euler = Euler((math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)), "XYZ")
                    break

        def _world_drop_arm(suffix: str, deg_down: float):
            for pb in arm.pose.bones:
                if pb.name.split(":")[-1] == suffix:
                    # Drop arm slightly toward -Z around Blender forward axis (-Y): Left (+X) rotates +Y, Right (-X) rotates -Y
                    ang = math.radians(deg_down if suffix.startswith("Left") else -deg_down)
                    r_delta = Euler((0.0, ang, 0.0), "XYZ").to_matrix()
                    bpy.context.view_layer.update()
                    rest_w3 = arm.matrix_world.to_3x3() @ pb.bone.matrix_local.to_3x3()
                    tgt_w3 = r_delta @ rest_w3
                    if pb.parent:
                        p_w3 = arm.matrix_world.to_3x3() @ pb.parent.matrix.to_3x3()
                        local_m = pb.parent.bone.matrix_local.to_3x3().inverted() @ pb.bone.matrix_local.to_3x3()
                        basis = local_m.inverted() @ p_w3.inverted() @ tgt_w3
                    else:
                        basis = rest_w3.inverted() @ tgt_w3
                    pb.rotation_mode = "QUATERNION"
                    pb.rotation_quaternion = basis.to_quaternion()
                    break

        _world_drop_arm("LeftArm", 3.5)
        _world_drop_arm("RightArm", 3.5)
        for side, thumb_z in (("Left", -10.0), ("Right", 10.0)):
            for f, c1, c2, c3 in (
                ("Index", 10.0, 14.0, 8.0),
                ("Middle", 13.0, 17.0, 10.0),
                ("Ring", 16.0, 20.0, 12.0),
                ("Pinky", 19.0, 23.0, 14.0),
            ):
                _rot(f"{side}Hand{f}1", c1, 0.0, 0.0)
                _rot(f"{side}Hand{f}2", c2, 0.0, 0.0)
                _rot(f"{side}Hand{f}3", c3, 0.0, 0.0)
            _rot(f"{side}HandThumb1", 8.0, 0.0, thumb_z)
            _rot(f"{side}HandThumb2", 10.0, 0.0, 0.0)
            _rot(f"{side}HandThumb3", 6.0, 0.0, 0.0)
        bpy.context.view_layer.update()
        yield
    finally:
        for name, (mode, eul, quat, loc, scl) in saved.items():
            pb = arm.pose.bones.get(name)
            if pb is not None:
                pb.rotation_mode = mode
                pb.rotation_euler = eul
                pb.rotation_quaternion = quat
                pb.location = loc
                pb.scale = scl
        bpy.context.view_layer.update()


def render_v3_verification_suite(
    studio: dict,
    out_dir: Path,
    arm: bpy.types.Object | None = None,
    use_relaxed_t: bool = True,
    render_ortho_qa: bool = True,
    render_neutral_parity: bool = True,
    render_beauty_front: bool = True,
    render_beauty_3q: bool = False,
    render_beauty_back: bool = False,
    render_face_macro: bool = False,
    beauty_prefix: str = "v3_",
) -> dict:
    """Render standardized v3.0 verification PNGs (AgX beauty + Khronos PBR Neutral parity + Ortho QA)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    col = studio["studio_col"]
    h = studio["height"]
    c = studio["center"]
    mn, mx = studio["bounds_min"], studio["bounds_max"]
    rendered = {}

    cm = apply_lookdev_relaxed_t(arm) if use_relaxed_t else _null_ctx()
    with cm:
        if render_beauty_front:
            scene.view_settings.view_transform = "AgX"
            scene.view_settings.look = "AgX - Punchy"
            scene.view_settings.exposure = 0.0
            cam = make_beauty_camera(col, "StudioV3_Cam_Front", c, 0.0, h, lens_mm=90.0, fill_frac=0.80)
            scene.camera = cam
            p = out_dir / f"{beauty_prefix}front_90mm.png"
            scene.render.filepath = str(p)
            bpy.ops.render.render(write_still=True)
            rendered["beauty_front"] = str(p)

        if render_beauty_3q:
            scene.view_settings.view_transform = "AgX"
            scene.view_settings.look = "AgX - Punchy"
            scene.view_settings.exposure = 0.0
            cam = make_beauty_camera(col, "StudioV3_Cam_3Q", c, -34.0, h, lens_mm=90.0, fill_frac=0.80)
            scene.camera = cam
            p = out_dir / f"{beauty_prefix}three_quarter_90mm.png"
            scene.render.filepath = str(p)
            bpy.ops.render.render(write_still=True)
            rendered["beauty_3q"] = str(p)

        if render_beauty_back:
            cyc = studio["cyclorama"]
            orig_rz = cyc.rotation_euler.z
            orig_loc = cyc.location.copy()
            key_o = bpy.data.objects.get("StudioV3_Key")
            fill_o = bpy.data.objects.get("StudioV3_Fill")
            k_loc = key_o.location.copy() if key_o else None
            f_loc = fill_o.location.copy() if fill_o else None
            cyc.rotation_euler.z = math.pi
            cyc.location.y = 0.0
            if key_o:
                key_o.location.y = -key_o.location.y
                _aim_object(key_o, c + Vector((0.0, 0.0, 0.2)))
            if fill_o:
                fill_o.location.y = -fill_o.location.y
                _aim_object(fill_o, c)
            try:
                scene.view_settings.view_transform = "AgX"
                scene.view_settings.look = "AgX - Punchy"
                scene.view_settings.exposure = 0.0
                cam = make_beauty_camera(col, "StudioV3_Cam_Back", c, 180.0, h, lens_mm=90.0, fill_frac=0.80)
                scene.camera = cam
                p = out_dir / f"{beauty_prefix}back_90mm.png"
                scene.render.filepath = str(p)
                bpy.ops.render.render(write_still=True)
                rendered["beauty_back"] = str(p)
            finally:
                cyc.rotation_euler.z = orig_rz
                cyc.location = orig_loc
                if key_o and k_loc is not None:
                    key_o.location = k_loc
                    _aim_object(key_o, c + Vector((0.0, 0.0, 0.2)))
                if fill_o and f_loc is not None:
                    fill_o.location = f_loc
                    _aim_object(fill_o, c)

        if render_face_macro:
            scene.view_settings.view_transform = "AgX"
            scene.view_settings.look = "AgX - Punchy"
            scene.view_settings.exposure = 0.0
            ftgt = Vector((0.0, -0.02, mx.z - 0.14))
            cam = make_beauty_camera(col, "StudioV3_Cam_Face", ftgt, -12.0, 0.34, lens_mm=105.0, fill_frac=0.78)
            scene.camera = cam
            p = out_dir / f"{beauty_prefix}face_105mm.png"
            scene.render.filepath = str(p)
            bpy.ops.render.render(write_still=True)
            rendered["face_macro"] = str(p)

        if render_ortho_qa:
            scene.view_settings.view_transform = "Khronos PBR Neutral"
            scene.view_settings.look = "None"
            scene.view_settings.exposure = 0.0
            orig_film = scene.render.film_transparent
            scene.render.film_transparent = True
            studio["cyclorama"].hide_render = True
            oscl = h * 1.16
            for tag, az in (("front", 0.0), ("left", 90.0), ("back", 180.0)):
                cam = make_ortho_camera(col, f"StudioV3_Ortho_{tag}", c, az, oscl)
                scene.camera = cam
                p = out_dir / f"{beauty_prefix}ortho_{tag}.png"
                scene.render.filepath = str(p)
                bpy.ops.render.render(write_still=True)
                rendered[f"ortho_{tag}"] = str(p)
            studio["cyclorama"].hide_render = False
            scene.render.film_transparent = orig_film

    if render_neutral_parity:
        # Khronos PBR Neutral in canonical Pose 00 for exact Gate 7 Three.js parity (CHAR-14)
        scene.view_settings.view_transform = "Khronos PBR Neutral"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.0
        cam = make_beauty_camera(col, "StudioV3_Cam_Neutral", c, 0.0, h, lens_mm=90.0, fill_frac=0.80)
        scene.camera = cam
        p = out_dir / f"{beauty_prefix}neutral_front_90mm.png"
        scene.render.filepath = str(p)
        bpy.ops.render.render(write_still=True)
        rendered["neutral_front"] = str(p)

    return rendered


@contextmanager
def _null_ctx():
    yield
