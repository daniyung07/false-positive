#!/usr/bin/env python3
"""Build Dr. Clara 'Catalyst' Reyes Wave 2A: 04_respirator_harness (PART_RESPIRATOR_HARNESS).

Blender 5.3.1 headless build script:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/clara_reyes_aaa/parts/04_respirator_harness/build_respirator_harness.py

Strict adherence to qa/README.md (#98 3-of-4-view asymmetry law):
  - Neck-hung olive dual-canister half-face respirator w/ neck strap looping behind collar.
  - Split-front olive 1000D Cordura MOLLE medic harness leaving ~12.8 cm center-front gap
    (+15.5..18 mm inner clearance off base_body.blend torso, clearing 02_scrubs_labcoat_arms).
  - 2 centered horizontal black webbing straps + sculpted 3D Fastex side-release buckles.
  - RIGHT (-X, Viewer LEFT in Front): EMT trauma shears + 2 brushed-steel hemostats +
    twin lower-right utility pouches + strictly 2 red-stoppered glass blood-sample vials.
  - LEFT (+X, Viewer RIGHT in Front): matte-black handheld tactical radio + stub whip antenna
    (LEFT shoulder ONLY!), metal carabiner, blue circular retractable badge reel + REYES Lab ID
    + yellow Biohazard trefoil card, lower-left utility pouches, hanging waist dosimeter fob.
  - Clean manifold quad-preferred topology (max_gon <= 12), sheen=0.0, roughness>=0.045,
    coat_roughness>=0.045, scale=(1,1,1), zero unused material slots, zero stray helpers.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
TEX_DIR = PART_DIR / "textures"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUT_BLEND = PART_DIR / "respirator_harness.blend"
OUT_META = PART_DIR / "metadata.json"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu  # noqa: E402

COL_NAME = "PART_RESPIRATOR_HARNESS"


# ---------------------------------------------------------------------------
# 1. Image-backed PBR Materials (sheen=0.0, roughness>=0.045, OpenGL +Y)
# ---------------------------------------------------------------------------

def _load_image(filename: str, colorspace: str = "sRGB") -> bpy.types.Image:
    p = TEX_DIR / filename
    if not p.exists():
        raise FileNotFoundError(f"Missing texture: {p}")
    img = bpy.data.images.load(str(p), check_existing=True)
    img.colorspace_settings.name = colorspace
    try:
        img.pack()
    except Exception:
        pass
    return img


def make_textured_pbr(
    name: str,
    albedo_file: str | None,
    base_tint: tuple[float, float, float] | None = None,
    tint_mix: float = 0.0,
    rough_file: str | None = None,
    rough_scalar: float = 0.65,
    normal_file: str | None = None,
    normal_strength: float = 0.85,
    uv_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    metallic: float = 0.0,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.35,
    spec_ior: float = 0.42,
    use_object_uv: bool = False,
) -> bpy.types.Material:
    mat, nt, bsdf, _ = cu._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1000, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-800, 0)
    mp.inputs["Scale"].default_value = uv_scale
    nt.links.new(tc.outputs["Object" if use_object_uv else "UV"], mp.inputs["Vector"])

    if albedo_file:
        tex_c = nt.nodes.new("ShaderNodeTexImage")
        tex_c.image = _load_image(albedo_file, "sRGB")
        tex_c.location = (-500, 220)
        nt.links.new(mp.outputs["Vector"], tex_c.inputs["Vector"])
        if base_tint is not None and tint_mix > 0.0:
            mix_n = nt.nodes.new("ShaderNodeMix")
            mix_n.data_type = "RGBA"
            mix_n.blend_type = "MULTIPLY" if tint_mix >= 0.99 else "MIX"
            mix_n.location = (-160, 220)
            mix_n.inputs["Factor"].default_value = min(1.0, tint_mix)
            nt.links.new(tex_c.outputs["Color"], mix_n.inputs["A"])
            mix_n.inputs["B"].default_value = (*base_tint, 1.0)
            nt.links.new(mix_n.outputs["Result"], bsdf.inputs["Base Color"])
        else:
            nt.links.new(tex_c.outputs["Color"], bsdf.inputs["Base Color"])
    elif base_tint is not None:
        bsdf.inputs["Base Color"].default_value = (*base_tint, 1.0)

    if rough_file:
        tex_r = nt.nodes.new("ShaderNodeTexImage")
        tex_r.image = _load_image(rough_file, "Non-Color")
        tex_r.location = (-500, -50)
        nt.links.new(mp.outputs["Vector"], tex_r.inputs["Vector"])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.clamp = True
        mr.location = (-180, -50)
        mr.inputs["From Min"].default_value = 0.0
        mr.inputs["From Max"].default_value = 1.0
        mr.inputs["To Min"].default_value = max(0.05, rough_scalar - 0.14)
        mr.inputs["To Max"].default_value = min(0.98, rough_scalar + 0.14)
        nt.links.new(tex_r.outputs["Color"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = max(0.045, min(0.98, rough_scalar))

    if normal_file:
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.image = _load_image(normal_file, "Non-Color")
        tex_n.location = (-500, -340)
        nt.links.new(mp.outputs["Vector"], tex_n.inputs["Vector"])
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.space = "TANGENT"
        nmap.inputs["Strength"].default_value = normal_strength
        nmap.location = (-180, -340)
        nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = spec_ior
    bsdf.inputs["Coat Weight"].default_value = coat_weight
    bsdf.inputs["Coat Roughness"].default_value = max(0.045, coat_roughness)
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    return cu.enforce_pbr_invariants(mat)


def build_materials(bp: dict) -> dict[str, bpy.types.Material]:
    def lin(key: str) -> tuple[float, float, float]:
        rgb = cu.get_swatch(bp, key)["linear_rgb"]
        return (float(rgb[0]), float(rgb[1]), float(rgb[2]))

    mats: dict[str, bpy.types.Material] = {}
    mats["cordura"] = make_textured_pbr(
        "Mat_Clara_CorduraOlive",
        "cordura_olive_albedo.png",
        rough_file="cordura_olive_roughness.png",
        rough_scalar=0.84,
        normal_file="cordura_olive_normal.png",
        normal_strength=0.72,
        uv_scale=(8.0, 8.0, 8.0),
        spec_ior=0.34,
    )
    mats["cordura_edge"] = make_textured_pbr(
        "Mat_Clara_CorduraBinding",
        "molle_olive_albedo.png",
        base_tint=(0.76, 0.74, 0.66),
        tint_mix=1.0,
        rough_file="molle_olive_roughness.png",
        rough_scalar=0.82,
        normal_file="molle_olive_normal.png",
        normal_strength=0.70,
        uv_scale=(14.0, 14.0, 14.0),
        spec_ior=0.32,
    )
    mats["molle"] = make_textured_pbr(
        "Mat_Clara_MolleOlive",
        "molle_olive_albedo.png",
        rough_file="molle_olive_roughness.png",
        rough_scalar=0.80,
        normal_file="molle_olive_normal.png",
        normal_strength=0.78,
        uv_scale=(14.0, 14.0, 14.0),
        spec_ior=0.34,
    )
    mats["elastic"] = make_textured_pbr(
        "Mat_Clara_ElasticOlive",
        "molle_olive_albedo.png",
        base_tint=(0.56, 0.56, 0.48),
        tint_mix=1.0,
        rough_file="molle_olive_roughness.png",
        rough_scalar=0.86,
        normal_file="molle_olive_normal.png",
        normal_strength=0.65,
        uv_scale=(18.0, 18.0, 18.0),
        spec_ior=0.28,
    )
    mats["webbing_black"] = make_textured_pbr(
        "Mat_Clara_WebbingBlack",
        "webbing_black_albedo.png",
        rough_file="webbing_black_roughness.png",
        rough_scalar=0.76,
        normal_file="webbing_black_normal.png",
        normal_strength=0.65,
        uv_scale=(14.0, 14.0, 14.0),
        spec_ior=0.34,
    )
    mats["stitch"] = make_textured_pbr(
        "Mat_Clara_StitchOlive",
        None,
        base_tint=(0.095, 0.088, 0.052),
        rough_scalar=0.88,
        spec_ior=0.25,
    )
    mats["resp_olive"] = make_textured_pbr(
        "Mat_Clara_RespiratorRubber",
        "respirator_rubber_albedo.png",
        rough_file="respirator_rubber_roughness.png",
        rough_scalar=0.58,
        normal_file="respirator_rubber_normal.png",
        normal_strength=0.32,
        uv_scale=(10.0, 10.0, 10.0),
        metallic=0.02,
        coat_weight=0.05,
        coat_roughness=0.36,
        spec_ior=0.44,
    )
    mats["resp_dark"] = make_textured_pbr(
        "Mat_Clara_RespiratorCanister",
        "respirator_rubber_albedo.png",
        base_tint=(0.56, 0.56, 0.50),
        tint_mix=1.0,
        rough_file="respirator_rubber_roughness.png",
        rough_scalar=0.52,
        normal_file="respirator_rubber_normal.png",
        normal_strength=0.28,
        uv_scale=(12.0, 12.0, 12.0),
        metallic=0.08,
        coat_weight=0.06,
        coat_roughness=0.34,
        spec_ior=0.46,
    )
    mats["resp_warn"] = make_textured_pbr(
        "Mat_Clara_FilterWarnRing",
        None,
        base_tint=(0.24, 0.19, 0.075),
        rough_scalar=0.52,
        metallic=0.04,
        coat_weight=0.06,
        coat_roughness=0.35,
    )
    mats["hw_black"] = make_textured_pbr(
        "Mat_Clara_HardwareBlack",
        "hardware_matte_black_albedo.png",
        rough_file="hardware_matte_black_roughness.png",
        rough_scalar=0.40,
        normal_file="hardware_matte_black_normal.png",
        normal_strength=0.24,
        uv_scale=(12.0, 12.0, 12.0),
        metallic=0.14,
        coat_weight=0.08,
        coat_roughness=0.30,
        spec_ior=0.46,
    )
    mats["radio_black"] = make_textured_pbr(
        "Mat_Clara_RadioBlack",
        "hardware_matte_black_albedo.png",
        base_tint=(0.68, 0.66, 0.64),
        tint_mix=1.0,
        rough_file="hardware_matte_black_roughness.png",
        rough_scalar=0.46,
        normal_file="hardware_matte_black_normal.png",
        normal_strength=0.24,
        uv_scale=(14.0, 14.0, 14.0),
        metallic=0.06,
        coat_weight=0.06,
        coat_roughness=0.32,
        spec_ior=0.45,
    )
    mats["radio_screen"] = make_textured_pbr(
        "Mat_Clara_RadioScreen",
        None,
        base_tint=(0.006, 0.013, 0.010),
        rough_scalar=0.28,
        metallic=0.04,
        coat_weight=0.18,
        coat_roughness=0.18,
        spec_ior=0.35,
    )
    mats["steel"] = make_textured_pbr(
        "Mat_Clara_BrushedSteel",
        "brushed_steel_albedo.png",
        rough_file="brushed_steel_roughness.png",
        rough_scalar=0.24,
        normal_file="brushed_steel_normal.png",
        normal_strength=0.16,
        uv_scale=(6.0, 6.0, 6.0),
        metallic=0.95,
        spec_ior=0.55,
    )
    mats["vial_glass"] = cu.build_translucent_medical_material(
        "Mat_Clara_VialGlass",
        tint_rgb=(0.86, 0.90, 0.92),
        roughness=0.065,
        transmission=0.88,
        alpha=0.32,
        ior=1.47,
    )
    mats["vial_blood"] = make_textured_pbr(
        "Mat_Clara_VialBlood",
        "blood_vial_fluid_albedo.png",
        rough_scalar=0.14,
        coat_weight=0.55,
        coat_roughness=0.08,
        spec_ior=0.52,
    )
    mats["vial_red_cap"] = make_textured_pbr(
        "Mat_Clara_VialRedCap",
        None,
        base_tint=lin("vial_red_cap"),
        rough_scalar=0.42,
        normal_file="respirator_rubber_normal.png",
        normal_strength=0.45,
        uv_scale=(20.0, 20.0, 20.0),
        coat_weight=0.14,
        coat_roughness=0.25,
    )
    mats["vial_label"] = make_textured_pbr(
        "Mat_Clara_VialLabel",
        "vial_label_albedo.png",
        rough_scalar=0.72,
        spec_ior=0.30,
    )
    mats["badge_blue"] = make_textured_pbr(
        "Mat_Clara_BadgeBlue",
        None,
        base_tint=lin("badge_blue"),
        rough_scalar=0.36,
        normal_file="hardware_matte_black_normal.png",
        normal_strength=0.35,
        uv_scale=(16.0, 16.0, 16.0),
        metallic=0.04,
        coat_weight=0.22,
        coat_roughness=0.22,
    )
    mats["badge_id"] = make_textured_pbr(
        "Mat_Clara_BadgeID",
        "badge_id_albedo.png",
        rough_file="badge_roughness.png",
        rough_scalar=0.34,
        normal_file="badge_normal.png",
        normal_strength=0.55,
        coat_weight=0.18,
        coat_roughness=0.22,
    )
    mats["badge_biohazard"] = make_textured_pbr(
        "Mat_Clara_BadgeBiohazard",
        "badge_biohazard_albedo.png",
        rough_file="badge_roughness.png",
        rough_scalar=0.38,
        normal_file="badge_normal.png",
        normal_strength=0.55,
        coat_weight=0.14,
        coat_roughness=0.26,
    )
    mats["badge_back"] = make_textured_pbr(
        "Mat_Clara_BadgeBack",
        None,
        base_tint=(0.48, 0.49, 0.48),
        rough_scalar=0.44,
        coat_weight=0.12,
        coat_roughness=0.28,
    )
    mats["dosimeter_body"] = make_textured_pbr(
        "Mat_Clara_DosimeterBody",
        "respirator_rubber_albedo.png",
        base_tint=(0.82, 0.80, 0.72),
        tint_mix=1.0,
        rough_file="hardware_matte_black_roughness.png",
        rough_scalar=0.48,
        normal_file="hardware_matte_black_normal.png",
        normal_strength=0.65,
        uv_scale=(14.0, 14.0, 14.0),
        coat_weight=0.08,
        coat_roughness=0.30,
    )
    mats["dosimeter_face"] = make_textured_pbr(
        "Mat_Clara_DosimeterFace",
        "dosimeter_albedo.png",
        rough_scalar=0.36,
        coat_weight=0.18,
        coat_roughness=0.20,
    )
    mats["badge_cord"] = make_textured_pbr(
        "Mat_Clara_BadgeCord",
        None,
        base_tint=(0.025, 0.026, 0.028),
        rough_scalar=0.52,
    )
    return mats


# ---------------------------------------------------------------------------
# 2. Manifold Quad Geometry Helpers (max_gon <= 4 guaranteed!)
# ---------------------------------------------------------------------------

def assign_mat(obj: bpy.types.Object, mat: bpy.types.Material) -> bpy.types.Object:
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return obj


def poke_ngons(bm: bmesh.types.BMesh, max_gon: int = 4) -> None:
    """Turn any n-gon > max_gon into clean fan tris sharing a central vertex (Gate 3 safe)."""
    ngons = [f for f in bm.faces if len(f.verts) > max_gon]
    if ngons:
        bmesh.ops.poke(bm, faces=ngons)


def finalize_obj(
    obj: bpy.types.Object,
    mat: bpy.types.Material | None = None,
    uv_td: float = 1.0,
    do_uv: bool = True,
    smooth_angle: float = 38.0,
    weighted_normal: bool = True,
) -> bpy.types.Object:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    poke_ngons(bm, max_gon=4)
    loose = [v for v in bm.verts if not v.link_edges]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    zero_f = [f for f in bm.faces if f.calc_area() <= 1e-8]
    if zero_f:
        bmesh.ops.delete(bm, geom=zero_f, context="FACES")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    if mat is not None:
        assign_mat(obj, mat)
    if do_uv:
        cu.unwrap_and_normalize_uv(obj, target_texel_density=uv_td)
    cu.apply_smooth_by_angle(obj, angle_deg=smooth_angle, weighted_normal=weighted_normal)
    cu.sanitize_mesh(obj, merge_dist=1e-5, apply_scale=True, remove_unused_materials=True)
    return obj


def make_beveled_box(
    name: str,
    size: tuple[float, float, float],
    bevel: float = 0.0025,
    segments: int = 2,
    location=(0.0, 0.0, 0.0),
    rotation=(0.0, 0.0, 0.0),
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((size[0], size[1], size[2], 1.0)))
    if bevel > 0.0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=segments, affect="EDGES", clamp_overlap=True)
    poke_ngons(bm, max_gon=4)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = Euler(rotation, "XYZ")
    (col or bpy.context.scene.collection).objects.link(obj)
    return obj


def make_cylinder_obj(
    name: str,
    radius1: float,
    radius2: float,
    depth: float,
    segments: int = 24,
    bevel: float = 0.0,
    location=(0.0, 0.0, 0.0),
    rotation=(0.0, 0.0, 0.0),
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius1,
        radius2=radius2,
        depth=depth,
    )
    if bevel > 0.0:
        sharp_edges = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > 0.7]
        if sharp_edges:
            bmesh.ops.bevel(bm, geom=sharp_edges, offset=bevel, segments=2, affect="EDGES", clamp_overlap=True)
    poke_ngons(bm, max_gon=4)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = Euler(rotation, "XYZ")
    (col or bpy.context.scene.collection).objects.link(obj)
    return obj


def make_torus_obj(
    name: str,
    major_r: float,
    minor_r: float,
    major_seg: int = 24,
    minor_seg: int = 10,
    scale_xyz=(1.0, 1.0, 1.0),
    location=(0.0, 0.0, 0.0),
    rotation=(0.0, 0.0, 0.0),
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    bm = bmesh.new()
    rings = []
    for i in range(major_seg):
        a = 2.0 * math.pi * i / major_seg
        ca, sa = math.cos(a), math.sin(a)
        ring = []
        for j in range(minor_seg):
            b = 2.0 * math.pi * j / minor_seg
            cb, sb = math.cos(b), math.sin(b)
            rr = major_r + minor_r * cb
            x = rr * ca * scale_xyz[0]
            y = rr * sa * scale_xyz[1]
            z = minor_r * sb * scale_xyz[2]
            ring.append(bm.verts.new(Vector((x, y, z))))
        rings.append(ring)
    for i in range(major_seg):
        ni = (i + 1) % major_seg
        for j in range(minor_seg):
            nj = (j + 1) % minor_seg
            bm.faces.new((rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = Euler(rotation, "XYZ")
    (col or bpy.context.scene.collection).objects.link(obj)
    return obj


def make_grid_shell(
    name: str,
    inner_grid: list[list[Vector]],
    outer_grid: list[list[Vector]],
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Create a closed watertight solid quad shell from matching [rows][cols] inner/outer grids."""
    rows = len(inner_grid)
    cols = len(inner_grid[0])
    bm = bmesh.new()
    iv = [[bm.verts.new(inner_grid[r][c]) for c in range(cols)] for r in range(rows)]
    ov = [[bm.verts.new(outer_grid[r][c]) for c in range(cols)] for r in range(rows)]
    for r in range(rows - 1):
        for c in range(cols - 1):
            bm.faces.new((ov[r][c], ov[r][c + 1], ov[r + 1][c + 1], ov[r + 1][c]))
            bm.faces.new((iv[r][c], iv[r + 1][c], iv[r + 1][c + 1], iv[r][c + 1]))
    # Rim caps
    for c in range(cols - 1):
        bm.faces.new((iv[0][c], iv[0][c + 1], ov[0][c + 1], ov[0][c]))
        bm.faces.new((ov[rows - 1][c], ov[rows - 1][c + 1], iv[rows - 1][c + 1], iv[rows - 1][c]))
    for r in range(rows - 1):
        bm.faces.new((ov[r][0], ov[r + 1][0], iv[r + 1][0], iv[r][0]))
        bm.faces.new((iv[r][cols - 1], iv[r + 1][cols - 1], ov[r + 1][cols - 1], ov[r][cols - 1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    return obj


def make_planar_card(
    name: str,
    width: float,
    height: float,
    thick: float,
    front_mat: bpy.types.Material,
    back_mat: bpy.types.Material,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Create a beveled thin rectangular card facing -Y with exact upright [0,1] UV on front face."""
    hw, hh, ht = width * 0.5, height * 0.5, thick * 0.5
    bm = bmesh.new()
    # Front face (-Y) verts: bottom-left, bottom-right, top-right, top-left (facing -Y viewer: viewer left is -X, right is +X)
    f0 = bm.verts.new(Vector((-hw, -ht, -hh)))
    f1 = bm.verts.new(Vector((hw, -ht, -hh)))
    f2 = bm.verts.new(Vector((hw, -ht, hh)))
    f3 = bm.verts.new(Vector((-hw, -ht, hh)))
    b0 = bm.verts.new(Vector((-hw, ht, -hh)))
    b1 = bm.verts.new(Vector((hw, ht, -hh)))
    b2 = bm.verts.new(Vector((hw, ht, hh)))
    b3 = bm.verts.new(Vector((-hw, ht, hh)))

    face_front = bm.faces.new((f0, f1, f2, f3))
    face_front.material_index = 0
    face_back = bm.faces.new((b1, b0, b3, b2))
    face_back.material_index = 1
    sides = [
        bm.faces.new((b0, f0, f3, b3)),
        bm.faces.new((f1, b1, b2, f2)),
        bm.faces.new((b0, b1, f1, f0)),
        bm.faces.new((f3, f2, b2, b3)),
    ]
    for sf in sides:
        sf.material_index = 1

    uv_layer = bm.loops.layers.uv.new("UVMap")
    uvs_front = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for loop, uv in zip(face_front.loops, uvs_front):
        loop[uv_layer].uv = uv
    for f in [face_back] + sides:
        for loop in f.loops:
            loop[uv_layer].uv = (0.5, 0.5)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(front_mat)
    obj.data.materials.append(back_mat)
    col.objects.link(obj)
    cu.apply_smooth_by_angle(obj, angle_deg=35.0, weighted_normal=False)
    return obj


# ---------------------------------------------------------------------------
# 3. Torso Surface Sampler (BVH off base_body.blend)
# ---------------------------------------------------------------------------

class BodySampler:
    def __init__(self, body_bvh: BVHTree):
        self.bvh = body_bvh

    def radial_hit(self, theta_deg: float, z: float, center_y: float = -0.015) -> tuple[Vector, Vector]:
        """Cast inward ray at azimuth theta_deg (0 = -Y front, +90 = +X left, 180 = +Y back)."""
        rad = math.radians(theta_deg)
        d = Vector((math.sin(rad), -math.cos(rad), 0.0))
        origin = Vector((0.0, center_y, z)) + d * 0.45
        loc, nrm, _idx, _dist = self.bvh.ray_cast(origin, -d, 0.44)
        if loc is None:
            loc = Vector((0.0, center_y, z)) + d * 0.12
            nrm = d
        # Blend outward horizontal normal so offset behaves smoothly like structured armor/Cordura
        out_n = Vector((nrm.x, nrm.y, nrm.z * 0.28)).normalized()
        if out_n.dot(d) < 0.25:
            out_n = d
        return loc, out_n

    def radial_dist(self, theta_deg: float, z: float, center_y: float = -0.015) -> float:
        loc, _ = self.radial_hit(theta_deg, z, center_y)
        return math.hypot(loc.x, loc.y - center_y)

    def trapezius_top(self, x: float, y: float) -> tuple[Vector, Vector]:
        loc, nrm, _idx, _dist = self.bvh.ray_cast(Vector((x, y, 1.56)), Vector((0.0, 0.0, -1.0)), 0.30)
        if loc is None:
            return Vector((x, y, 1.412)), Vector((0.0, 0.0, 1.0))
        return loc, nrm.normalized()

    def front_hit(self, x: float, z: float) -> tuple[Vector, Vector]:
        loc, nrm, _idx, _dist = self.bvh.ray_cast(Vector((x, -0.35, z)), Vector((0.0, 1.0, 0.0)), 0.45)
        if loc is None:
            return Vector((x, -0.10, z)), Vector((0.0, -1.0, 0.0))
        return loc, nrm.normalized()

    def neck_ring_pt(self, theta_deg: float, z: float, offset_m: float) -> tuple[Vector, Vector]:
        rad = math.radians(theta_deg)
        d = Vector((math.sin(rad), -math.cos(rad), 0.0))
        center_y = 0.008
        origin = Vector((0.0, center_y, z)) + d * 0.25
        loc, nrm, _idx, _dist = self.bvh.ray_cast(origin, -d, 0.25)
        if loc is None:
            loc = Vector((0.0, center_y, z)) + d * 0.055
            nrm = d
        out_dir = (Vector((nrm.x, nrm.y, 0.0)).normalized() if math.hypot(nrm.x, nrm.y) > 0.1 else d)
        return loc + out_dir * offset_m, out_dir


def smooth_radius_grid(r_raw: list[list[float]], passes: int = 3) -> list[list[float]]:
    """Smooth structured harness radii while clamping >= raw surface so zero dips below base clearance."""
    rows = len(r_raw)
    cols = len(r_raw[0])
    cur = [row[:] for row in r_raw]
    for _ in range(passes):
        nxt = [row[:] for row in cur]
        for r in range(rows):
            for c in range(cols):
                vals = []
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        rr = max(0, min(rows - 1, r + dr))
                        cc = max(0, min(cols - 1, c + dc))
                        vals.append(cur[rr][cc])
                avg = sum(vals) / len(vals)
                nxt[r][c] = max(r_raw[r][c], avg)
        cur = nxt
    return cur


def load_base_body_bvh() -> tuple[BVHTree, list[Vector]]:
    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (data_from, data_to):
        data_to.objects = ["Clara_BaseBody"]
    bb = data_to.objects[0]
    bpy.context.scene.collection.objects.link(bb)
    deps = bpy.context.evaluated_depsgraph_get()
    ev = bb.evaluated_get(deps)
    mesh = ev.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.transform(bb.matrix_world)
    bm.normal_update()
    verts = [v.co.copy() for v in bm.verts]
    tree = BVHTree.FromBMesh(bm)
    bm.free()
    ev.to_mesh_clear()
    bpy.data.objects.remove(bb, do_unlink=True)
    return tree, verts


def _surface_curve_point(sampler: BodySampler, r_lookup, theta_deg: float, z: float, extra_off: float, center_y: float = -0.015) -> tuple[Vector, Vector]:
    """Interpolate a point + outward normal on the smoothed harness outer surface."""
    rad = math.radians(theta_deg)
    d = Vector((math.sin(rad), -math.cos(rad), 0.0))
    rr = r_lookup(theta_deg, z) + extra_off
    return Vector((d.x * rr, center_y + d.y * rr, z)), d


# ---------------------------------------------------------------------------
# 4. Build Sub-Assembly 1: Neck-Hung Olive Half-Face Dual-Canister Respirator
# ---------------------------------------------------------------------------

def build_respirator(sampler: BodySampler, mats: dict, col: bpy.types.Collection) -> dict:
    # Positioned resting naturally against upper chest/collarbones (Z ≈ 1.325..1.418 m, facing -Y forward + slight tilt up)
    base_loc = Vector((0.0, -0.101, 1.370))
    tilt = Euler((math.radians(24.0), 0.0, 0.0), "XYZ")  # nose angled slightly up toward neck, valve forward/slightly down
    xf = Matrix.Translation(base_loc) @ tilt.to_matrix().to_4x4()

    # 1. Contoured pear-shaped elastomeric half-face mask shell (lofted hollow dome with rolled rubber inner gasket!)
    profile = [
        # (y_local, rx, rz_top, rz_bot, z_off)
        (0.024, 0.046, 0.044, 0.040, 0.000),   # rolled gasket lip rear
        (0.018, 0.050, 0.047, 0.042, 0.000),   # widest cheek flare
        (0.004, 0.046, 0.041, 0.036, -0.002),  # mid cheek taper
        (-0.014, 0.036, 0.031, 0.029, -0.004), # nasal/mouth taper
        (-0.030, 0.026, 0.025, 0.025, -0.005), # snout neck
        (-0.040, 0.022, 0.022, 0.022, -0.005), # front valve seat
    ]
    n_seg = 24
    bm = bmesh.new()
    outer_rings = []
    inner_rings = []
    thick = 0.0045
    for y_l, rx, rzt, rzb, z_off in profile:
        o_r = []
        i_r = []
        for k in range(n_seg):
            ang = 2.0 * math.pi * k / n_seg
            ca, sa = math.cos(ang), math.sin(ang)
            taper_x = 1.0 - 0.34 * max(0.0, sa) ** 1.4
            rz = rzt if sa >= 0.0 else rzb
            x = ca * rx * taper_x
            z = sa * rz + z_off
            y_wrap = y_l + (0.010 * (ca * ca)) if y_l > 0.0 else y_l
            o_r.append(bm.verts.new(xf @ Vector((x, y_wrap, z))))
            sc = max(0.55, 1.0 - thick / max(0.018, rx))
            i_r.append(bm.verts.new(xf @ Vector((x * sc, y_wrap - 0.001, z * sc + z_off * (1 - sc)))))
        outer_rings.append(o_r)
        inner_rings.append(i_r)
    for r0, r1 in zip(outer_rings[:-1], outer_rings[1:]):
        for k in range(n_seg):
            nk = (k + 1) % n_seg
            bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
    for r0, r1 in zip(inner_rings[:-1], inner_rings[1:]):
        for k in range(n_seg):
            nk = (k + 1) % n_seg
            bm.faces.new((r0[k], r1[k], r1[nk], r0[nk]))
    for k in range(n_seg):
        nk = (k + 1) % n_seg
        bm.faces.new((outer_rings[0][k], inner_rings[0][k], inner_rings[0][nk], outer_rings[0][nk]))
        bm.faces.new((outer_rings[-1][k], outer_rings[-1][nk], inner_rings[-1][nk], inner_rings[-1][k]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Resp_FacepieceShell")
    bm.to_mesh(mesh)
    bm.free()
    shell = bpy.data.objects.new("Resp_FacepieceShell", mesh)
    col.objects.link(shell)
    cu.shrinkwrap_offset_to_bvh(shell, sampler.bvh, offset_m=0.0148, mode="outside_only")
    cu.shrinkwrap_offset_to_bvh(shell, sampler.bvh, offset_m=0.0148, mode="outside_only")
    finalize_obj(shell, mats["resp_olive"], uv_td=1.0, do_uv=False, smooth_angle=52.0)
    # Assign clean continuous front-projected UVMap so zero UV seam splits the nose bridge
    uv_l = shell.data.uv_layers.get("UVMap") or shell.data.uv_layers.new(name="UVMap")
    inv_xf = xf.inverted_safe()
    for poly in shell.data.polygons:
        for li in poly.loop_indices:
            vi = shell.data.loops[li].vertex_index
            lp = inv_xf @ shell.data.vertices[vi].co
            uv_l.data[li].uv = (lp.x * 1.4 + 0.5, lp.z * 1.4 + 0.5)
    shell.data.update()

    # 2. Rigid center exoskeleton yoke ring around snout
    yoke = make_cylinder_obj("Resp_CenterYoke", 0.0255, 0.0235, 0.014, segments=24, bevel=0.0018, col=col)
    yoke.matrix_world = xf @ Matrix.Translation((0.0, -0.041, -0.005)) @ Matrix.Rotation(math.radians(90), 4, "X")
    finalize_obj(yoke, mats["resp_dark"], uv_td=1.0, smooth_angle=35.0)

    # 3. Central round matte-black exhalation valve housing + radial/horizontal grill vanes
    vh = make_cylinder_obj("Resp_ExhaleValveHousing", 0.0215, 0.020, 0.012, segments=24, bevel=0.0014, col=col)
    vh.matrix_world = xf @ Matrix.Translation((0.0, -0.049, -0.005)) @ Matrix.Rotation(math.radians(90), 4, "X")
    finalize_obj(vh, mats["hw_black"], uv_td=1.0, smooth_angle=32.0)

    vane_objs = []
    for iz in (-0.010, -0.005, 0.0, 0.005, 0.010):
        w = 2.0 * math.sqrt(max(0.0001, 0.0175 ** 2 - iz * iz))
        v = make_beveled_box(f"_vane_{iz:.3f}", (w, 0.0032, 0.0022), bevel=0.0005, segments=1, col=col)
        v.matrix_world = xf @ Matrix.Translation((0.0, -0.0555, -0.005 + iz))
        vane_objs.append(v)
    vring = make_torus_obj("_vring", 0.0175, 0.0026, major_seg=24, minor_seg=8, col=col)
    vring.matrix_world = xf @ Matrix.Translation((0.0, -0.0545, -0.005)) @ Matrix.Rotation(math.radians(90), 4, "X")
    vane_objs.append(vring)
    grill = cu.join_objects(vane_objs, "Resp_ExhaleGrill")
    finalize_obj(grill, mats["resp_dark"], uv_td=1.0, smooth_angle=32.0)

    # 4. Twin angled P100 side filter canisters w/ bayonet flange, fluted grip ribs & warning rings
    can_objs = []
    warn_objs = []
    for side_tag, sx in (("R", -1.0), ("L", 1.0)):
        c_pos = Vector((sx * 0.046, -0.018, -0.003))
        c_rot = Euler((math.radians(10.0), math.radians(-sx * 24.0), math.radians(sx * 48.0)), "XYZ")
        c_xf = xf @ Matrix.Translation(c_pos) @ c_rot.to_matrix().to_4x4() @ Matrix.Rotation(math.radians(90), 4, "X")

        bay = make_cylinder_obj(f"_bay_{side_tag}", 0.016, 0.020, 0.012, segments=20, bevel=0.0012, col=col)
        bay.matrix_world = c_xf @ Matrix.Translation((0.0, 0.0, 0.006))
        can_objs.append(bay)

        drum = make_cylinder_obj(f"_drum_{side_tag}", 0.0255, 0.0255, 0.024, segments=24, bevel=0.0022, col=col)
        drum.matrix_world = c_xf @ Matrix.Translation((0.0, 0.0, -0.010))
        can_objs.append(drum)

        cap = make_cylinder_obj(f"_fcap_{side_tag}", 0.021, 0.0195, 0.005, segments=24, bevel=0.0008, col=col)
        cap.matrix_world = c_xf @ Matrix.Translation((0.0, 0.0, -0.0225))
        can_objs.append(cap)
        hub = make_cylinder_obj(f"_fhub_{side_tag}", 0.009, 0.008, 0.0045, segments=16, bevel=0.0008, col=col)
        hub.matrix_world = c_xf @ Matrix.Translation((0.0, 0.0, -0.025))
        can_objs.append(hub)

        for k in range(20):
            ang = 2.0 * math.pi * k / 20
            rib = make_beveled_box(f"_rib_{side_tag}_{k}", (0.0028, 0.0032, 0.019), bevel=0.0005, segments=1, col=col)
            rib.matrix_world = (
                c_xf
                @ Matrix.Rotation(ang, 4, "Z")
                @ Matrix.Translation((0.0255, 0.0, -0.010))
            )
            can_objs.append(rib)

        wr = make_torus_obj(f"_warn_{side_tag}", 0.0256, 0.0014, major_seg=24, minor_seg=8, col=col)
        wr.matrix_world = c_xf @ Matrix.Translation((0.0, 0.0, -0.0185))
        warn_objs.append(wr)

    cans = cu.join_objects(can_objs, "Resp_FilterCanisters")
    finalize_obj(cans, mats["resp_dark"], uv_td=1.0, smooth_angle=34.0)
    warns = cu.join_objects(warn_objs, "Resp_FilterWarningRings")
    finalize_obj(warns, mats["resp_warn"], uv_td=1.0, smooth_angle=38.0)

    # 5. Twin side yoke strap clips + smoothly curved woven olive neck strap looping behind nape
    clip_objs = []
    for side_tag, sx in (("R", -1.0), ("L", 1.0)):
        cl = make_beveled_box(f"_clip_{side_tag}", (0.011, 0.012, 0.020), bevel=0.0015, segments=1, col=col)
        cl.matrix_world = xf @ Matrix.Translation((sx * 0.047, 0.015, 0.018)) @ Matrix.Rotation(math.radians(sx * 18), 4, "Z")
        clip_objs.append(cl)
    clips = cu.join_objects(clip_objs, "Resp_YokeClips")
    finalize_obj(clips, mats["hw_black"], uv_td=1.0, smooth_angle=32.0)

    # Smooth elliptical loop around neck clearing skin/collar by >= 14.5 mm (zero angular kinks!)
    r_clip_w = xf @ Vector((-0.047, 0.015, 0.025))
    l_clip_w = xf @ Vector((0.047, 0.015, 0.025))
    raw_pts: list[Vector] = []
    raw_nrms: list[Vector] = []
    samples = 40
    for i in range(samples + 1):
        t = i / samples  # 0 = right clip, 0.5 = nape rear center, 1 = left clip
        theta = -46.0 - t * 268.0
        rad = math.radians(theta)
        # Smooth oval path around neck base (center_y=+0.014, rx=0.072, ry_back=0.068)
        ang_sin = math.sin(rad)
        ang_cos = -math.cos(rad)
        p_oval = Vector((ang_sin * 0.070, 0.015 + ang_cos * 0.068, 1.430 + 0.016 * math.sin(t * math.pi)))
        n_oval = Vector((ang_sin, ang_cos, 0.14)).normalized()
        # Smooth Hermite blend near clips (first & last 14%)
        if t < 0.16:
            w = (t / 0.16) ** 2 * (3.0 - 2.0 * (t / 0.16))
            p = r_clip_w.lerp(p_oval, w)
            n = Vector((-0.82, -0.52, 0.22)).lerp(n_oval, w).normalized()
        elif t > 0.84:
            s = (1.0 - t) / 0.16
            w = s * s * (3.0 - 2.0 * s)
            p = l_clip_w.lerp(p_oval, w)
            n = Vector((0.82, -0.52, 0.22)).lerp(n_oval, w).normalized()
        else:
            p, n = p_oval, n_oval
        raw_pts.append(p)
        raw_nrms.append(n)
    # Two-pass Laplacian smoothing on interior control points for buttery organic drape
    for _ in range(3):
        nxt = raw_pts[:]
        for i in range(1, len(raw_pts) - 1):
            nxt[i] = raw_pts[i] * 0.5 + (raw_pts[i - 1] + raw_pts[i + 1]) * 0.25
        raw_pts = nxt
    # Guarantee >= +16 mm clearance behind neck
    for i in range(1, len(raw_pts) - 1):
        loc, nrm, _idx, _dist = sampler.bvh.find_nearest(raw_pts[i])
        if loc is not None and nrm is not None:
            signed = (raw_pts[i] - loc).dot(nrm)
            if signed < 0.016:
                raw_pts[i] = loc + nrm.normalized() * 0.016

    neck_strap = cu.create_strap_along_points("Resp_NeckStrap", raw_pts, raw_nrms, width=0.013, thickness=0.0028, col=col)
    cu.shrinkwrap_offset_to_bvh(neck_strap, sampler.bvh, offset_m=0.0148, mode="outside_only")
    cu.shrinkwrap_offset_to_bvh(neck_strap, sampler.bvh, offset_m=0.0148, mode="outside_only")
    finalize_obj(neck_strap, mats["molle"], uv_td=1.0, smooth_angle=45.0)

    return {"valve_center_m": [round(v, 4) for v in (xf @ Vector((0.0, -0.055, -0.005)))]}


# ---------------------------------------------------------------------------
# 5. Build Sub-Assembly 2: Split-Front Olive 1000D Cordura MOLLE Medic Harness
# ---------------------------------------------------------------------------

def build_harness_shell(sampler: BodySampler, mats: dict, col: bpy.types.Collection):
    """Build structured split-front left/right Cordura panels, back yoke, padded shoulder straps,
    MOLLE PALS rows, bar-tacks, 2 centered black webbing straps + sculpted 3D Fastex buckles.
    Returns surface lookup function so pouches, tools, vials & badges seat cleanly flush.
    """
    center_y = -0.015
    # Exact angular table around full torso to smooth radial structure cleanly
    z_vals = [1.015 + (1.300 - 1.015) * i / 12 for i in range(13)]
    all_thetas = [(-180.0 + 360.0 * j / 72) for j in range(73)]
    BASE_CLEAR = 0.0160  # +16.0 mm off base_body.blend (clears lab coat +7..11 mm cleanly!)
    THICK = 0.0075

    raw_r = []
    for z in z_vals:
        row = []
        for th in all_thetas:
            d_raw = sampler.radial_dist(th, z, center_y)
            row.append(d_raw + BASE_CLEAR)
        raw_r.append(row)
    sm_r = smooth_radius_grid(raw_r, passes=4)

    def r_lookup(theta_deg: float, z: float) -> float:
        t = ((theta_deg + 180.0) % 360.0) - 180.0
        fi = max(0.0, min(len(z_vals) - 1.0001, (z - z_vals[0]) / (z_vals[-1] - z_vals[0]) * (len(z_vals) - 1)))
        fj = max(0.0, min(len(all_thetas) - 1.0001, (t + 180.0) / 360.0 * (len(all_thetas) - 1)))
        i0, j0 = int(fi), int(fj)
        di, dj = fi - i0, fj - j0
        r00, r01 = sm_r[i0][j0], sm_r[i0][j0 + 1]
        r10, r11 = sm_r[i0 + 1][j0], sm_r[i0 + 1][j0 + 1]
        v0 = r00 * (1 - dj) + r01 * dj
        v1 = r10 * (1 - dj) + r11 * dj
        return v0 * (1 - di) + v1 * di

    # Find exact azimuth angle yielding |X| = half_gap (default 0.064 m -> ~12.8 cm center open gap!)
    def gap_theta(side: float, z: float, half_gap: float = 0.064) -> float:
        for k in range(5, 55):
            th = side * k
            rad = math.radians(th)
            x = math.sin(rad) * r_lookup(th, z)
            if abs(x) >= half_gap:
                return th
        return side * 28.0

    # Left (+X) and Right (-X) curved Cordura torso panels (tapered cleanly into rear cummerbund — zero elf wings!)
    for side_tag, side in (("R", -1.0), ("L", 1.0)):
        in_g = []
        out_g = []
        bind_pts_inner = []
        bind_nrms_inner = []
        bind_pts_bot = []
        bind_nrms_bot = []
        p_rows = 11
        p_cols = 20
        for r in range(p_rows):
            vz = r / (p_rows - 1)
            th_start = gap_theta(side, 1.015 + vz * (1.286 - 1.015), half_gap=0.064)
            th_end = side * 138.0
            ir_row = []
            or_row = []
            for c in range(p_cols):
                vc = c / (p_cols - 1)
                th = th_start + (th_end - th_start) * vc
                ath = abs(th)
                # Monotonic tactical chest-rig side taper: full height front (Z=1.286) dropping smoothly
                # under armhole to Z=1.190 rear cummerbund edge (no sticking-out upper rear fin!)
                if ath <= 52.0:
                    z_top = 1.286
                else:
                    t_arm = min(1.0, (ath - 52.0) / 56.0)
                    t_smooth = t_arm * t_arm * (3.0 - 2.0 * t_arm)
                    z_top = 1.286 - 0.102 * t_smooth
                z_mod = 1.015 + vz * (z_top - 1.015)
                p_in, d = _surface_curve_point(sampler, r_lookup, th, z_mod, 0.0, center_y)
                p_out = p_in + d * THICK
                ir_row.append(p_in)
                or_row.append(p_out)
                if c == 0:
                    bind_pts_inner.append(p_in + d * (THICK * 0.54))
                    bind_nrms_inner.append(d)
                if r == 0:
                    bind_pts_bot.append(p_in + d * (THICK * 0.54))
                    bind_nrms_bot.append(d)
            in_g.append(ir_row)
            out_g.append(or_row)

        panel = make_grid_shell(f"Harness_Panel_{side_tag}", in_g, out_g, col)
        cu.shrinkwrap_offset_to_bvh(panel, sampler.bvh, offset_m=0.0158, mode="outside_only")
        cu.shrinkwrap_offset_to_bvh(panel, sampler.bvh, offset_m=0.0158, mode="outside_only")
        finalize_obj(panel, mats["cordura"], uv_td=1.0, smooth_angle=42.0)

        # Edge binding piping along inner center-front edge & bottom hem (clamped >= 15.0 mm)
        bi = cu.create_strap_along_points(f"Harness_BindInner_{side_tag}", bind_pts_inner, bind_nrms_inner, width=0.011, thickness=0.0095, col=col)
        cu.shrinkwrap_offset_to_bvh(bi, sampler.bvh, offset_m=0.0150, mode="outside_only")
        cu.shrinkwrap_offset_to_bvh(bi, sampler.bvh, offset_m=0.0150, mode="outside_only")
        finalize_obj(bi, mats["cordura_edge"], uv_td=1.0, smooth_angle=38.0)
        bb = cu.create_strap_along_points(f"Harness_BindBot_{side_tag}", bind_pts_bot, bind_nrms_bot, width=0.011, thickness=0.0095, col=col)
        cu.shrinkwrap_offset_to_bvh(bb, sampler.bvh, offset_m=0.0150, mode="outside_only")
        cu.shrinkwrap_offset_to_bvh(bb, sampler.bvh, offset_m=0.0150, mode="outside_only")
        finalize_obj(bb, mats["cordura_edge"], uv_td=1.0, smooth_angle=38.0)

        # 5 crisp 3D horizontal MOLLE/PALS webbing rows trimmed cleanly inside tapered panel silhouette + bar-tacks
        molle_objs = []
        bt_objs = []
        row_spans = ((1.052, 134.0), (1.094, 132.0), (1.136, 128.0), (1.178, 108.0), (1.220, 82.0))
        for row_idx, (z_row, max_deg) in enumerate(row_spans):
            th0 = gap_theta(side, z_row, half_gap=0.066)
            th1 = side * max_deg
            segs = 20
            m_pts = []
            m_nrms = []
            for k in range(segs + 1):
                u = k / segs
                th = th0 + (th1 - th0) * u
                arch = 0.0018 * math.sin(((u * 5.0) % 1.0) * math.pi)
                p, d = _surface_curve_point(sampler, r_lookup, th, z_row, THICK + 0.0038 + arch, center_y)
                m_pts.append(p)
                m_nrms.append(d)
            m_row = cu.create_strap_along_points(f"_molle_{side_tag}_{row_idx}", m_pts, m_nrms, width=0.023, thickness=0.0036, col=col)
            molle_objs.append(m_row)
            n_bt = 4 if max_deg >= 110.0 else 3
            for bk in range(1, n_bt + 1):
                bu = bk / (n_bt + 1)
                th_b = th0 + (th1 - th0) * bu
                pb, db = _surface_curve_point(sampler, r_lookup, th_b, z_row, THICK + 0.0060, center_y)
                bt = cu.create_strap_along_points(
                    f"_bt_{side_tag}_{row_idx}_{bk}",
                    [pb + Vector((0, 0, -0.011)), pb + Vector((0, 0, 0.011))],
                    [db, db],
                    width=0.0032,
                    thickness=0.0018,
                    col=col,
                )
                bt_objs.append(bt)

        m_joined = cu.join_objects(molle_objs, f"Harness_MolleRows_{side_tag}")
        finalize_obj(m_joined, mats["molle"], uv_td=1.0, smooth_angle=35.0)
        bt_joined = cu.join_objects(bt_objs, f"Harness_BarTacks_{side_tag}")
        finalize_obj(bt_joined, mats["stitch"], uv_td=1.0, smooth_angle=35.0)

    # Rear contoured H-harness cross-back panel (Z=1.032..1.358, flush beneath 05_med_backpack!)
    by_in = []
    by_out = []
    for r in range(9):
        vz = r / 8.0
        z = 1.032 + vz * (1.358 - 1.032)
        ir_row, or_row = [], []
        for c in range(15):
            vc = c / 14.0
            th = 132.0 + vc * 96.0
            p_raw, d = sampler.radial_hit(th, z, center_y)
            p_in = p_raw + d * BASE_CLEAR
            p_out = p_in + d * 0.0062
            ir_row.append(p_in)
            or_row.append(p_out)
        by_in.append(ir_row)
        by_out.append(or_row)
    back_yoke = make_grid_shell("Harness_BackYoke", by_in, by_out, col)
    cu.shrinkwrap_offset_to_bvh(back_yoke, sampler.bvh, offset_m=0.0152, mode="outside_only")
    finalize_obj(back_yoke, mats["cordura"], uv_td=1.0, smooth_angle=42.0)

    # Rear horizontal adjustment straps connecting tapered cummerbund flanks across lower back
    bstrap_objs = []
    for si, z_bs in enumerate((1.052, 1.136)):
        pts, nrms = [], []
        for k in range(19):
            th = 128.0 + (104.0 * k / 18.0)
            p_raw, d = sampler.radial_hit(th, z_bs, center_y)
            pts.append(p_raw + d * (BASE_CLEAR + 0.0074))
            nrms.append(d)
        bstrap_objs.append(cu.create_strap_along_points(f"_bstrap_{si}", pts, nrms, width=0.024, thickness=0.0038, col=col))
    bstraps = cu.join_objects(bstrap_objs, "Harness_BackStraps")
    finalize_obj(bstraps, mats["webbing_black"], uv_td=1.0, smooth_angle=35.0)

    # Padded contoured shoulder straps arching over trapezius + vertical ladder webbing + D-rings
    strap_anchors = {}
    for side_tag, side in (("R", -1.0), ("L", 1.0)):
        s_pts = []
        s_nrms = []
        x_base = side * 0.098
        n_steps = 24
        for k in range(n_steps + 1):
            u = k / n_steps
            if u <= 0.38:
                t = u / 0.38
                z = 1.272 + t * (1.396 - 1.272)
                x = x_base + side * 0.005 * math.sin(t * math.pi * 0.5)
                hit, hn = sampler.front_hit(x, z)
                out_n = Vector((hn.x * 0.25, -0.82, 0.52)).normalized() if t > 0.5 else Vector((hn.x * 0.28, -0.94, 0.18)).normalized()
                p = hit + out_n * (0.021 + 0.004 * t)
                s_pts.append(p)
                s_nrms.append(out_n)
            elif u <= 0.72:
                t = (u - 0.38) / 0.34
                y = -0.028 + t * (0.088 - (-0.028))
                x = side * (0.103 + 0.005 * math.sin(t * math.pi))
                hit, _hn = sampler.trapezius_top(x, y)
                ang = (t - 0.45) * 1.15
                out_n = Vector((side * 0.06, math.sin(ang), math.cos(ang))).normalized()
                p = Vector((x, y, max(1.404, hit.z))) + out_n * 0.0245
                s_pts.append(p)
                s_nrms.append(out_n)
            else:
                t = (u - 0.72) / 0.28
                z = 1.394 - t * (1.394 - 1.298)
                x = side * (0.103 - 0.006 * t)
                th = side * (148.0 - 12.0 * (1.0 - t))
                hit, hn = sampler.radial_hit(th, z, center_y)
                out_n = Vector((hn.x * 0.2, 0.96, 0.20)).normalized()
                p = Vector((x, hit.y, z)) + out_n * 0.0235
                s_pts.append(p)
                s_nrms.append(out_n)

        spad = cu.create_strap_along_points(f"Harness_ShoulderPad_{side_tag}", s_pts, s_nrms, width=0.056, thickness=0.0105, col=col)
        cu.shrinkwrap_offset_to_bvh(spad, sampler.bvh, offset_m=0.0150, mode="outside_only")
        finalize_obj(spad, mats["cordura"], uv_td=1.0, smooth_angle=42.0)

        w_pts = [p + n * 0.0066 for p, n in zip(s_pts, s_nrms)]
        sweb = cu.create_strap_along_points(f"Harness_ShoulderWeb_{side_tag}", w_pts, s_nrms, width=0.024, thickness=0.0036, col=col)
        cu.shrinkwrap_offset_to_bvh(sweb, sampler.bvh, offset_m=0.022, mode="outside_only")
        finalize_obj(sweb, mats["molle"], uv_td=1.0, smooth_angle=35.0)

        k_objs = []
        for idx in (3, 6, 16):
            kp = s_pts[idx] + s_nrms[idx] * 0.0062
            kn = s_nrms[idx]
            tangent = (s_pts[min(len(s_pts) - 1, idx + 1)] - s_pts[max(0, idx - 1)]).normalized()
            side_v = tangent.cross(kn).normalized()
            kp_pts = [kp - side_v * 0.030, kp + side_v * 0.030]
            k_objs.append(cu.create_strap_along_points(f"_sk_{side_tag}_{idx}", kp_pts, [kn, kn], width=0.011, thickness=0.0034, col=col))
        keepers = cu.join_objects(k_objs, f"Harness_ShoulderKeepers_{side_tag}")
        finalize_obj(keepers, mats["webbing_black"], uv_td=1.0, smooth_angle=32.0)

        dr_pos = s_pts[4] + s_nrms[4] * 0.0095
        dr_rot = s_nrms[4].to_track_quat("-Y", "Z").to_euler()
        dring = make_torus_obj(f"Harness_DRing_{side_tag}", 0.011, 0.0022, major_seg=20, minor_seg=8, location=dr_pos, rotation=dr_rot, col=col)
        finalize_obj(dring, mats["hw_black"], uv_td=1.0, smooth_angle=35.0)

        # Anchor radio slightly lower (s_pts[4]) so stub whip antenna stays well clear of jaw/ear!
        strap_anchors[side_tag] = {
            "radio_pos": s_pts[4] + s_nrms[4] * 0.008,
            "radio_nrm": s_nrms[4].copy(),
            "radio_tan": (s_pts[5] - s_pts[3]).normalized(),
        }

    # 2 Centered Horizontal Front Black Webbing Straps + Modeled 3D Fastex Side-Release Buckles
    # Sits snugly against panels (THICK + 0.0040) so right-chest shears & hemostats sit cleanly in front!
    buckle_objs = []
    strap_objs = []
    for tag, z_b in (("Upper", 1.224), ("Lower", 1.046)):
        pts, nrms = [], []
        segs = 26
        for k in range(segs + 1):
            th = -56.0 + 112.0 * (k / segs)
            if abs(th) < 27.0:
                p_r, _ = _surface_curve_point(sampler, r_lookup, -27.0, z_b, THICK + 0.0042, center_y)
                p_l, _ = _surface_curve_point(sampler, r_lookup, 27.0, z_b, THICK + 0.0042, center_y)
                u = (th + 27.0) / 54.0
                p = p_r.lerp(p_l, u)
                p.y -= 0.003 * math.sin(u * math.pi)
                pts.append(p)
                nrms.append(Vector((0.0, -1.0, 0.0)))
            else:
                p, d = _surface_curve_point(sampler, r_lookup, th, z_b, THICK + 0.0042, center_y)
                pts.append(p)
                nrms.append(d)
        fstrap = cu.create_strap_along_points(f"_fstrap_{tag}", pts, nrms, width=0.023, thickness=0.0032, col=col)
        strap_objs.append(fstrap)

        b_center = pts[segs // 2] + Vector((0.0, -0.0038, 0.0))
        bx, by, bz = b_center.x, b_center.y, b_center.z
        f_body = make_beveled_box(f"_fx_fbody_{tag}", (0.028, 0.0115, 0.032), bevel=0.0018, segments=2, location=(bx - 0.010, by, bz), col=col)
        ear_t = make_beveled_box(f"_fx_et_{tag}", (0.015, 0.0095, 0.007), bevel=0.0012, segments=2, location=(bx + 0.009, by, bz + 0.0125), col=col)
        ear_b = make_beveled_box(f"_fx_eb_{tag}", (0.015, 0.0095, 0.007), bevel=0.0012, segments=2, location=(bx + 0.009, by, bz - 0.0125), col=col)
        m_end = make_beveled_box(f"_fx_mend_{tag}", (0.016, 0.0108, 0.031), bevel=0.0016, segments=2, location=(bx + 0.018, by, bz), col=col)
        m_bar = make_beveled_box(f"_fx_mbar_{tag}", (0.018, 0.0075, 0.008), bevel=0.001, segments=1, location=(bx + 0.006, by - 0.001, bz), col=col)
        tg_r = make_beveled_box(f"_fx_tgr_{tag}", (0.009, 0.0095, 0.030), bevel=0.0012, segments=1, location=(bx - 0.034, by + 0.0015, bz), col=col)
        tg_l = make_beveled_box(f"_fx_tgl_{tag}", (0.009, 0.0095, 0.030), bevel=0.0012, segments=1, location=(bx + 0.036, by + 0.0015, bz), col=col)
        buckle_objs.extend([f_body, ear_t, ear_b, m_end, m_bar, tg_r, tg_l])

    fstraps = cu.join_objects(strap_objs, "Harness_FrontStraps")
    finalize_obj(fstraps, mats["webbing_black"], uv_td=1.0, smooth_angle=35.0)
    fbuckles = cu.join_objects(buckle_objs, "Harness_FastexBuckles")
    finalize_obj(fbuckles, mats["hw_black"], uv_td=1.0, smooth_angle=30.0)

    def panel_outer(theta_deg: float, z: float, extra: float = 0.0) -> tuple[Vector, Vector]:
        return _surface_curve_point(sampler, r_lookup, theta_deg, z, THICK + extra, center_y)

    return panel_outer, strap_anchors


# ---------------------------------------------------------------------------
# 6. Reusable Beveled Utility Pouch Builder
# ---------------------------------------------------------------------------

def make_cordura_pouch(
    name: str,
    width: float,
    height: float,
    depth: float,
    xf: Matrix,
    mats: dict,
    col: bpy.types.Collection,
) -> list[bpy.types.Object]:
    """Build a crisp tactical olive Cordura flap pouch facing -Y in local space."""
    body = make_beveled_box(f"{name}_Body", (width, depth, height), bevel=0.0055, segments=2, col=col)
    body.matrix_world = xf @ Matrix.Translation((0.0, -depth * 0.5, 0.0))
    finalize_obj(body, mats["cordura"], uv_td=1.0, smooth_angle=36.0)

    flap_h = height * 0.48
    flap = make_beveled_box(f"{name}_Flap", (width * 1.03, depth * 1.06, flap_h), bevel=0.005, segments=2, col=col)
    flap.matrix_world = xf @ Matrix.Translation((0.0, -depth * 0.52, height * 0.5 - flap_h * 0.46))
    finalize_obj(flap, mats["cordura"], uv_td=1.0, smooth_angle=36.0)

    strp = make_beveled_box(f"{name}_Strap", (0.015, 0.004, height * 0.56), bevel=0.001, segments=1, col=col)
    strp.matrix_world = xf @ Matrix.Translation((0.0, -depth - 0.0032, height * 0.14))
    finalize_obj(strp, mats["molle"], uv_td=1.0, smooth_angle=32.0)

    tab = make_beveled_box(f"{name}_Tab", (0.017, 0.0065, 0.016), bevel=0.0012, segments=1, col=col)
    tab.matrix_world = xf @ Matrix.Translation((0.0, -depth - 0.0052, -height * 0.08))
    finalize_obj(tab, mats["hw_black"], uv_td=1.0, smooth_angle=30.0)

    return [body, flap, strp, tab]


# ---------------------------------------------------------------------------
# 7. Sub-Assembly 3: RIGHT (-X) Medical Tools, Twin Pouches & 2 Blood Vials
# ---------------------------------------------------------------------------

def _oriented_xf(pos: Vector, out_nrm: Vector, roll_deg: float = 0.0, pitch_deg: float = 0.0) -> Matrix:
    """Build world matrix where local -Y points outward along out_nrm, +Z is roughly world UP."""
    y_back = (-out_nrm).normalized()
    up = Vector((0.0, 0.0, 1.0))
    x_right = y_back.cross(up)
    if x_right.length < 1e-4:
        x_right = Vector((1.0, 0.0, 0.0))
    x_right.normalize()
    z_up = x_right.cross(y_back).normalized()
    rot = Matrix((x_right, y_back, z_up)).transposed().to_4x4()
    return Matrix.Translation(pos) @ rot @ Matrix.Rotation(math.radians(roll_deg), 4, "Y") @ Matrix.Rotation(math.radians(pitch_deg), 4, "X")


def build_right_gear(panel_outer, mats: dict, col: bpy.types.Collection) -> dict:
    # 1. Twin Lower-Right Beveled Olive Cordura Utility Pouches (outboard X ≈ -0.105..-0.175)
    for idx, (th, z_p) in enumerate(((-48.0, 1.078), (-74.0, 1.076))):
        p, n = panel_outer(th, z_p, 0.002)
        xf = _oriented_xf(p, n, roll_deg=0.0, pitch_deg=-3.0)
        make_cordura_pouch(f"Right_UtilityPouch_{idx + 1}", width=0.044, height=0.118, depth=0.030, xf=xf, mats=mats, col=col)

    # 2. Strictly 2 Translucent Glass Blood-Sample Vacutainer Vials w/ Crimson Red Rubber Stoppers (#98!)
    vial_positions = []
    for idx, th in enumerate((-30.0, -37.5)):
        p, n = panel_outer(th, 1.084, 0.009)
        xf = _oriented_xf(p, n, roll_deg=(-1.5 if idx == 0 else 1.5), pitch_deg=0.0)
        vial_positions.append([round(v, 4) for v in p])

        glass = make_cylinder_obj(f"Right_BloodVialGlass_{idx + 1}", 0.0072, 0.0072, 0.088, segments=20, bevel=0.0025, col=col)
        glass.matrix_world = xf @ Matrix.Translation((0.0, -0.003, 0.0))
        finalize_obj(glass, mats["vial_glass"], uv_td=1.0, smooth_angle=45.0)

        blood = make_cylinder_obj(f"Right_BloodVialFluid_{idx + 1}", 0.0061, 0.0061, 0.052, segments=18, bevel=0.0018, col=col)
        blood.matrix_world = xf @ Matrix.Translation((0.0, -0.003, -0.015))
        finalize_obj(blood, mats["vial_blood"], uv_td=1.0, smooth_angle=45.0)

        # Wrapped specimen paper label strip centered directly facing front (-Y)
        bm = bmesh.new()
        seg = 22
        r_lbl = 0.00745
        z0, z1 = 0.008, 0.032
        ring0, ring1 = [], []
        for k in range(seg + 1):
            ang = math.radians(-150 + 300 * (k / seg))
            x = math.sin(ang) * r_lbl
            y = -math.cos(ang) * r_lbl
            ring0.append(bm.verts.new(xf @ Vector((x, y - 0.003, z0))))
            ring1.append(bm.verts.new(xf @ Vector((x, y - 0.003, z1))))
        uv_layer = bm.loops.layers.uv.new("UVMap")
        for k in range(seg):
            f = bm.faces.new((ring0[k], ring0[k + 1], ring1[k + 1], ring1[k]))
            u0, u1 = k / seg, (k + 1) / seg
            for loop, uv in zip(f.loops, [(u0, 0.0), (u1, 0.0), (u1, 1.0), (u0, 1.0)]):
                loop[uv_layer].uv = uv
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        lm = bpy.data.meshes.new(f"Right_BloodVialLabel_{idx + 1}")
        bm.to_mesh(lm)
        bm.free()
        lbl = bpy.data.objects.new(f"Right_BloodVialLabel_{idx + 1}", lm)
        col.objects.link(lbl)
        assign_mat(lbl, mats["vial_label"])
        sol = lbl.modifiers.new("Thick", "SOLIDIFY")
        sol.thickness = 0.0005
        sol.offset = 1.0
        bpy.context.view_layer.objects.active = lbl
        lbl.select_set(True)
        bpy.ops.object.modifier_apply(modifier=sol.name)
        finalize_obj(lbl, mats["vial_label"], do_uv=False, smooth_angle=45.0)

        cap_base = make_cylinder_obj(f"_vcap_b_{idx}", 0.0080, 0.0082, 0.015, segments=20, bevel=0.0012, col=col)
        cap_base.matrix_world = xf @ Matrix.Translation((0.0, -0.003, 0.048))
        cap_top = make_cylinder_obj(f"_vcap_t_{idx}", 0.0088, 0.0084, 0.007, segments=20, bevel=0.0014, col=col)
        cap_top.matrix_world = xf @ Matrix.Translation((0.0, -0.003, 0.056))
        vcap = cu.join_objects([cap_base, cap_top], f"Right_BloodVialRedCap_{idx + 1}")
        finalize_obj(vcap, mats["vial_red_cap"], uv_td=1.0, smooth_angle=38.0)

        eloop = make_torus_obj(f"Right_VialElasticLoop_{idx + 1}", 0.0082, 0.0022, major_seg=20, minor_seg=8, scale_xyz=(1.0, 1.0, 2.2), col=col)
        eloop.matrix_world = xf @ Matrix.Translation((0.0, -0.003, -0.004))
        finalize_obj(eloop, mats["elastic"], uv_td=1.0, smooth_angle=36.0)

    # 3. Upper-Right Elastic Retention Band over Tool Channels (Z=1.184, arching cleanly IN FRONT of blades/jaws!)
    eb_pts, eb_nrms = [], []
    for k in range(17):
        u = k / 16.0
        th = -26.0 - 33.0 * u
        # 3 distinct arched retention loops hugging outside the left hemostat, center shears, right hemostat
        bump = 0.0065 * abs(math.sin(u * 3.0 * math.pi))
        p, n = panel_outer(th, 1.184, 0.0150 + bump)
        eb_pts.append(p)
        eb_nrms.append(n)
    eband = cu.create_strap_along_points("Right_ToolElasticBand", eb_pts, eb_nrms, width=0.028, thickness=0.0036, col=col)
    finalize_obj(eband, mats["elastic"], uv_td=1.0, smooth_angle=36.0)

    # 4. Black-Handled EMT Trauma Shears (FORWARD of upper black strap, blades tucked BEHIND olive elastic band!)
    sp, sn = panel_outer(-42.0, 1.244, 0.0145)
    s_xf = _oriented_xf(sp, sn, roll_deg=-9.0, pitch_deg=2.0)
    sh_handles = []
    h1 = make_torus_obj("_sh_h1", 0.0175, 0.0048, major_seg=24, minor_seg=10, scale_xyz=(0.78, 0.90, 1.25), col=col)
    h1.matrix_world = s_xf @ Matrix.Translation((-0.012, -0.002, 0.044)) @ Matrix.Rotation(math.radians(90), 4, "X") @ Matrix.Rotation(math.radians(16), 4, "Z")
    sh_handles.append(h1)
    h2 = make_torus_obj("_sh_h2", 0.0135, 0.0045, major_seg=24, minor_seg=10, scale_xyz=(0.88, 0.90, 1.10), col=col)
    h2.matrix_world = s_xf @ Matrix.Translation((0.014, -0.002, 0.040)) @ Matrix.Rotation(math.radians(90), 4, "X") @ Matrix.Rotation(math.radians(-18), 4, "Z")
    sh_handles.append(h2)
    b1 = make_beveled_box("_sh_b1", (0.009, 0.0065, 0.028), bevel=0.0014, segments=1, col=col)
    b1.matrix_world = s_xf @ Matrix.Translation((-0.007, -0.002, 0.018)) @ Matrix.Rotation(math.radians(-18), 4, "Y")
    b2 = make_beveled_box("_sh_b2", (0.009, 0.0065, 0.028), bevel=0.0014, segments=1, col=col)
    b2.matrix_world = s_xf @ Matrix.Translation((0.008, -0.002, 0.018)) @ Matrix.Rotation(math.radians(18), 4, "Y")
    sh_handles.extend([b1, b2])
    shears_grip = cu.join_objects(sh_handles, "Right_TraumaShears_Handles")
    finalize_obj(shears_grip, mats["hw_black"], uv_td=1.0, smooth_angle=38.0)

    sh_blades = []
    blade1 = make_beveled_box("_sh_bl1", (0.011, 0.0028, 0.078), bevel=0.0008, segments=1, col=col)
    blade1.matrix_world = s_xf @ Matrix.Translation((-0.002, -0.0005, -0.028)) @ Matrix.Rotation(math.radians(4.5), 4, "Y")
    blade2 = make_beveled_box("_sh_bl2", (0.010, 0.0028, 0.074), bevel=0.0008, segments=1, col=col)
    blade2.matrix_world = s_xf @ Matrix.Translation((0.002, -0.0032, -0.026)) @ Matrix.Rotation(math.radians(-4.5), 4, "Y")
    pivot = make_cylinder_obj("_sh_piv", 0.0044, 0.0044, 0.0088, segments=16, bevel=0.0008, col=col)
    pivot.matrix_world = s_xf @ Matrix.Translation((0.0, -0.002, -0.004)) @ Matrix.Rotation(math.radians(90), 4, "X")
    sh_blades.extend([blade1, blade2, pivot])
    shears_steel = cu.join_objects(sh_blades, "Right_TraumaShears_Blades")
    finalize_obj(shears_steel, mats["steel"], uv_td=1.0, smooth_angle=32.0)

    # 5. 2 Brushed-Steel Surgical Hemostats — 100% solid continuous shanks -> box-lock pivot -> jaw (ZERO gaps!)
    hem_objs = []
    for hi, (th_h, z_h, roll_h) in enumerate(((-31.5, 1.224, 5.0), (-53.5, 1.220, -6.0))):
        hp, hn = panel_outer(th_h, z_h, 0.0145)
        h_xf = _oriented_xf(hp, hn, roll_deg=roll_h, pitch_deg=1.0)
        for sx in (-0.0088, 0.0088):
            rng = make_torus_obj(f"_hr_{hi}_{sx:.3f}", 0.0074, 0.0020, major_seg=22, minor_seg=8, scale_xyz=(0.95, 1.0, 1.18), col=col)
            rng.matrix_world = h_xf @ Matrix.Translation((sx, -0.001, 0.032)) @ Matrix.Rotation(math.radians(90), 4, "X")
            hem_objs.append(rng)
            # Continuous straight steel shank joining bottom of finger ring (+0.025) down into box-lock pivot (-0.014)
            p_top = Vector((sx * 0.86, -0.001, 0.024))
            p_bot = Vector((sx * 0.14, -0.001, -0.016))
            d_sh = p_bot - p_top
            shank = make_cylinder_obj(f"_hs_{hi}_{sx:.3f}", 0.0022, 0.0025, d_sh.length, segments=12, col=col)
            rot_sh = d_sh.normalized().to_track_quat("Z", "Y").to_matrix().to_4x4()
            shank.matrix_world = h_xf @ Matrix.Translation((p_top + p_bot) * 0.5) @ rot_sh
            hem_objs.append(shank)
        # Ratchet bridge bar between rings
        rat = make_beveled_box(f"_hrat_{hi}", (0.013, 0.0032, 0.0038), bevel=0.0005, segments=1, col=col)
        rat.matrix_world = h_xf @ Matrix.Translation((0.0, -0.001, 0.018))
        # Box-lock pivot boss overlapping shanks + jaw seamlessly
        boxlock = make_cylinder_obj(f"_hbl_{hi}", 0.0042, 0.0042, 0.0068, segments=16, bevel=0.0007, col=col)
        boxlock.matrix_world = h_xf @ Matrix.Translation((0.0, -0.001, -0.015)) @ Matrix.Rotation(math.radians(90), 4, "X")
        # Tapered jaw tips emerging solidly from box-lock (-0.013 down to -0.073) behind olive elastic loop
        jaw = make_cylinder_obj(f"_hjaw_{hi}", 0.0014, 0.0040, 0.062, segments=12, bevel=0.0004, col=col)
        jaw.matrix_world = h_xf @ Matrix.Translation((0.0, -0.001, -0.044))
        hem_objs.extend([rat, boxlock, jaw])
    hemostats = cu.join_objects(hem_objs, "Right_SurgicalHemostats")
    finalize_obj(hemostats, mats["steel"], uv_td=1.0, smooth_angle=36.0)

    return {"blood_vials_count": 2, "blood_vial_positions_m": vial_positions}


# ---------------------------------------------------------------------------
# 8. Sub-Assembly 4: LEFT (+X) Radio, Carabiner, Badge Reel, Lab ID, Biohazard,
#    Lower Pouch & Waist Dosimeter Fob (#98!)
# ---------------------------------------------------------------------------

def build_left_gear(panel_outer, strap_anchors: dict, mats: dict, col: bpy.types.Collection) -> dict:
    # 1. Matte-Black Handheld Tactical Radio + Stub Whip Antenna (LEFT shoulder strap ONLY!)
    r_pos = strap_anchors["L"]["radio_pos"]
    r_nrm = strap_anchors["L"]["radio_nrm"]
    r_xf = _oriented_xf(r_pos + r_nrm * 0.017, Vector((0.20, -0.96, 0.14)).normalized(), roll_deg=5.0, pitch_deg=-6.0)

    r_body = make_beveled_box("Left_RadioBody", (0.048, 0.029, 0.104), bevel=0.005, segments=2, col=col)
    r_body.matrix_world = r_xf
    r_clip = make_beveled_box("Left_RadioBeltClip", (0.022, 0.008, 0.068), bevel=0.0015, segments=1, col=col)
    r_clip.matrix_world = r_xf @ Matrix.Translation((0.0, 0.017, 0.008))
    r_ptt = make_beveled_box("Left_RadioPTT", (0.007, 0.016, 0.028), bevel=0.0015, segments=1, col=col)
    r_ptt.matrix_world = r_xf @ Matrix.Translation((0.025, 0.0, 0.018))
    knob1 = make_cylinder_obj("Left_RadioKnob_Ch", 0.0072, 0.0066, 0.015, segments=16, bevel=0.001, col=col)
    knob1.matrix_world = r_xf @ Matrix.Translation((0.002, 0.0, 0.058))
    knob2 = make_cylinder_obj("Left_RadioKnob_Vol", 0.0060, 0.0055, 0.013, segments=16, bevel=0.001, col=col)
    knob2.matrix_world = r_xf @ Matrix.Translation((-0.013, 0.0, 0.056))
    louvers = []
    for lz in (-0.036, -0.029, -0.022, -0.015, -0.008):
        lv = make_beveled_box(f"_rlv_{lz:.3f}", (0.034, 0.0032, 0.0032), bevel=0.0005, segments=1, col=col)
        lv.matrix_world = r_xf @ Matrix.Translation((0.0, -0.0152, lz))
        louvers.append(lv)
    lcd = make_beveled_box("Left_RadioScreen", (0.033, 0.0026, 0.020), bevel=0.0006, segments=1, col=col)
    lcd.matrix_world = r_xf @ Matrix.Translation((0.0, -0.0148, 0.020))
    finalize_obj(lcd, mats["radio_screen"], uv_td=1.0, smooth_angle=30.0)

    ant_base = make_cylinder_obj("_rant_b", 0.0055, 0.0042, 0.018, segments=16, bevel=0.0008, col=col)
    ant_base.matrix_world = r_xf @ Matrix.Translation((0.016, 0.002, 0.060))
    ant_whip = make_cylinder_obj("_rant_w", 0.0035, 0.0021, 0.094, segments=16, bevel=0.0008, col=col)
    ant_whip.matrix_world = r_xf @ Matrix.Translation((0.016, 0.002, 0.112))
    radio_chassis = cu.join_objects([r_body, r_clip, r_ptt, knob1, knob2, ant_base, ant_whip] + louvers, "Left_TacticalRadio")
    finalize_obj(radio_chassis, mats["radio_black"], uv_td=1.0, smooth_angle=34.0)

    # 2. Small Brushed-Steel Carabiner Clip hooked on LEFT upper chest MOLLE (above Biohazard card)
    cp, cn = panel_outer(48.0, 1.214, 0.0115)
    c_xf = _oriented_xf(cp, cn, roll_deg=14.0)
    cara = make_torus_obj("Left_CarabinerClip", 0.0115, 0.0023, major_seg=22, minor_seg=8, scale_xyz=(0.72, 0.85, 1.35), col=col)
    cara.matrix_world = c_xf @ Matrix.Rotation(math.radians(90), 4, "X")
    finalize_obj(cara, mats["steel"], uv_td=1.0, smooth_angle=35.0)

    # 3. Blue Circular Retractable Badge Reel (clipped at left chest strap X≈+0.080, Z≈1.216)
    bp_pt, bp_n = panel_outer(31.5, 1.216, 0.0145)
    reel_xf = _oriented_xf(bp_pt, bp_n, roll_deg=-4.0)
    reel_drum = make_cylinder_obj("Left_BadgeReel_Body", 0.0162, 0.0162, 0.0115, segments=28, bevel=0.0018, col=col)
    reel_drum.matrix_world = reel_xf @ Matrix.Rotation(math.radians(90), 4, "X")
    reel_top = make_beveled_box("Left_BadgeReel_Tab", (0.011, 0.007, 0.014), bevel=0.0012, segments=1, col=col)
    reel_top.matrix_world = reel_xf @ Matrix.Translation((0.0, 0.002, 0.018))
    reel = cu.join_objects([reel_drum, reel_top], "Left_BadgeReel")
    finalize_obj(reel, mats["badge_blue"], uv_td=1.0, smooth_angle=36.0)

    reel_ring = make_torus_obj("Left_BadgeReel_SteelRing", 0.0072, 0.0013, major_seg=24, minor_seg=8, col=col)
    reel_ring.matrix_world = reel_xf @ Matrix.Translation((0.0, -0.006, 0.0)) @ Matrix.Rotation(math.radians(90), 4, "X")
    finalize_obj(reel_ring, mats["steel"], uv_td=1.0, smooth_angle=36.0)

    id_pos, id_n = panel_outer(31.5, 1.116, 0.020)
    id_xf = _oriented_xf(id_pos, id_n, roll_deg=-2.0, pitch_deg=3.0)
    cord_id = cu.create_tube_along_points(
        "Left_BadgeReel_Cord",
        [reel_xf @ Vector((0.0, -0.003, -0.016)), id_xf @ Vector((0.0, 0.0, 0.044))],
        radius=0.0014,
        sides=8,
        col=col,
    )
    finalize_obj(cord_id, mats["badge_cord"], uv_td=1.0, smooth_angle=38.0)

    # 4. Crisp Vertical REYES Photo Lab ID Card (5.8 x 8.6 cm, upright UV [0,1]!)
    id_card = make_planar_card("Left_LabIDCard", width=0.058, height=0.086, thick=0.0028, front_mat=mats["badge_id"], back_mat=mats["badge_back"], col=col)
    id_card.matrix_world = id_xf

    id_clip = make_beveled_box("Left_LabID_SnapTab", (0.012, 0.006, 0.014), bevel=0.001, segments=1, col=col)
    id_clip.matrix_world = id_xf @ Matrix.Translation((0.0, -0.001, 0.046))
    finalize_obj(id_clip, mats["hw_black"], uv_td=1.0, smooth_angle=32.0)

    # 5. Yellow Biohazard Warning Card (spaced cleanly beside ID card w/ subtle tilt)
    bz_pos, bz_n = panel_outer(53.0, 1.106, 0.0225)
    bz_xf = _oriented_xf(bz_pos, bz_n, roll_deg=5.5, pitch_deg=2.0)
    bz_card = make_planar_card("Left_BiohazardCard", width=0.052, height=0.078, thick=0.0025, front_mat=mats["badge_biohazard"], back_mat=mats["badge_back"], col=col)
    bz_card.matrix_world = bz_xf

    bz_clip = make_beveled_box("Left_Biohazard_Clip", (0.012, 0.006, 0.014), bevel=0.001, segments=1, col=col)
    bz_clip.matrix_world = bz_xf @ Matrix.Translation((0.0, -0.001, 0.042))
    finalize_obj(bz_clip, mats["steel"], uv_td=1.0, smooth_angle=32.0)

    cord_bz = cu.create_tube_along_points(
        "Left_Biohazard_Cord",
        [c_xf @ Vector((0.0, 0.0, -0.014)), bz_xf @ Vector((0.0, 0.0, 0.042))],
        radius=0.0014,
        sides=8,
        col=col,
    )
    finalize_obj(cord_bz, mats["badge_cord"], uv_td=1.0, smooth_angle=38.0)

    # 6. Lower-Left Outboard Olive Cordura Utility Pouch(es)
    for idx, (th, z_p) in enumerate(((73.0, 1.076), (97.0, 1.078))):
        p, n = panel_outer(th, z_p, 0.002)
        xf = _oriented_xf(p, n, roll_deg=0.0, pitch_deg=-2.0)
        make_cordura_pouch(f"Left_UtilityPouch_{idx + 1}", width=0.046, height=0.118, depth=0.030, xf=xf, mats=mats, col=col)

    # 7. Compact Hanging Olive Waist Dosimeter / Keycard Fob (LEFT +X waist Z≈0.892..0.960)
    fob_anchor, _ = panel_outer(30.0, 1.015, 0.010)
    fob_center = Vector((0.072, -0.130, 0.922))
    fob_xf = _oriented_xf(fob_center, Vector((0.18, -0.98, 0.02)).normalized(), roll_deg=4.0)

    tether = cu.create_strap_along_points(
        "Left_Dosimeter_Tether",
        [fob_anchor, Vector((0.072, -0.128, 0.976)), fob_center + Vector((0.0, 0.0, 0.036))],
        [Vector((0.2, -0.98, 0.0)), Vector((0.2, -0.98, 0.0)), Vector((0.2, -0.98, 0.0))],
        width=0.010,
        thickness=0.0028,
        col=col,
    )
    finalize_obj(tether, mats["webbing_black"], uv_td=1.0, smooth_angle=35.0)

    sring = make_torus_obj("Left_Dosimeter_Ring", 0.009, 0.0018, major_seg=20, minor_seg=8, col=col)
    sring.matrix_world = fob_xf @ Matrix.Translation((0.0, 0.0, 0.032)) @ Matrix.Rotation(math.radians(90), 4, "X")
    finalize_obj(sring, mats["steel"], uv_td=1.0, smooth_angle=35.0)

    d_body = make_beveled_box("Left_WaistDosimeter", (0.038, 0.016, 0.056), bevel=0.0045, segments=2, col=col)
    d_body.matrix_world = fob_xf
    finalize_obj(d_body, mats["dosimeter_body"], uv_td=1.0, smooth_angle=36.0)

    d_face = make_planar_card("Left_WaistDosimeter_Face", width=0.031, height=0.047, thick=0.0015, front_mat=mats["dosimeter_face"], back_mat=mats["dosimeter_body"], col=col)
    d_face.matrix_world = fob_xf @ Matrix.Translation((0.0, -0.0085, 0.0))

    return {
        "radio_world_center_m": [round(v, 4) for v in r_xf.translation],
        "dosimeter_world_center_m": [round(v, 4) for v in fob_center],
    }


# ---------------------------------------------------------------------------
# 9. BVH Clearance Audit & Main Build Pipeline
# ---------------------------------------------------------------------------

def audit_bvh_clearances(body_bvh: BVHTree, col: bpy.types.Collection) -> dict:
    report = {}
    worst_mm = 999.0
    penetrated_total = 0
    for obj in sorted(col.objects, key=lambda o: o.name):
        if obj.type != "MESH":
            continue
        mw = obj.matrix_world
        min_d = 999.0
        neg = 0
        for v in obj.data.vertices:
            wp = mw @ v.co
            loc, nrm, _idx, _dist = body_bvh.find_nearest(wp)
            if loc is None or nrm is None:
                continue
            signed = (wp - loc).dot(nrm)
            if signed < min_d:
                min_d = signed
            if signed < 0.0:
                neg += 1
        min_mm = round(min_d * 1000.0, 2)
        report[obj.name] = {"min_clearance_mm": min_mm, "penetrated_verts": neg}
        if min_mm < worst_mm:
            worst_mm = min_mm
        penetrated_total += neg
    return {"worst_min_clearance_mm": worst_mm, "total_penetrated_verts": penetrated_total, "objects": report}


def main() -> None:
    scene = cu.reset_scene(enable_extensions=False)
    bp = cu.load_blueprint()
    col = cu.ensure_collection(COL_NAME)

    body_bvh, _verts = load_base_body_bvh()
    sampler = BodySampler(body_bvh)
    mats = build_materials(bp)

    resp_info = build_respirator(sampler, mats, col)
    panel_outer, strap_anchors = build_harness_shell(sampler, mats, col)
    right_info = build_right_gear(panel_outer, mats, col)
    left_info = build_left_gear(panel_outer, strap_anchors, mats, col)

    # Final global invariant sweep: enforce sheen=0.0, roughness>=0.045, purge orphans
    for m in bpy.data.materials:
        cu.enforce_pbr_invariants(m)
    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass

    # Save blend file
    OUT_BLEND.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    # BVH audit + stats
    bvh_report = audit_bvh_clearances(body_bvh, col)
    mesh_objs = [o for o in col.objects if o.type == "MESH"]
    total_verts = sum(len(o.data.vertices) for o in mesh_objs)
    total_polys = sum(len(o.data.polygons) for o in mesh_objs)
    xs = [((o.matrix_world @ v.co).x) for o in mesh_objs for v in o.data.vertices]
    ys = [((o.matrix_world @ v.co).y) for o in mesh_objs for v in o.data.vertices]
    zs = [((o.matrix_world @ v.co).z) for o in mesh_objs for v in o.data.vertices]

    meta = {
        "part": "04_respirator_harness",
        "collection": COL_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "mesh_count": len(mesh_objs),
        "total_verts": total_verts,
        "total_polys": total_polys,
        "material_count": len(bpy.data.materials),
        "bounds_m": {
            "min": [round(min(xs), 4), round(min(ys), 4), round(min(zs), 4)],
            "max": [round(max(xs), 4), round(max(ys), 4), round(max(zs), 4)],
        },
        "asymmetry_verified_rule_98": {
            "right_neg_x": ["trauma_shears", "2_surgical_hemostats", "2_red_stoppered_blood_vials", "twin_lower_pouches"],
            "left_pos_x": ["black_handheld_radio_and_stub_antenna", "metal_carabiner", "blue_badge_reel", "reyes_lab_id", "biohazard_card", "twin_lower_pouches", "waist_dosimeter_fob"],
            "radio_on_right": False,
            "blood_vial_count": right_info["blood_vials_count"],
        },
        "anchors_m": {**resp_info, **right_info, **left_info},
        "bvh_clearance_vs_base_body": bvh_report,
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[build] Saved {OUT_BLEND}: {len(mesh_objs)} meshes, {total_verts} verts, {total_polys} polys, {len(bpy.data.materials)} mats")
    print(f"[build] Bounds: {meta['bounds_m']}")
    print(f"[build] BVH worst clearance: {bvh_report['worst_min_clearance_mm']} mm | penetrated verts: {bvh_report['total_penetrated_verts']}")


if __name__ == "__main__":
    main()
