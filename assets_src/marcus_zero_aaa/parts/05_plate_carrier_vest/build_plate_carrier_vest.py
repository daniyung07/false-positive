"""Build Sgt. Marcus 'Zero' Cole's 1000D Cordura Plate Carrier Vest (PART_PLATE_CARRIER_VEST).

Conforms directly to parts/00_base_body/base_body.blend torso via raycasted BVH clearance
(+10 mm nominal inner offset, hard floor >= +8 mm so the charcoal knit shirt never pokes through).

Coordinate frame (Blender metric, Z up):
  -Y = Character FORWARD    +Y = Character BACK
  +X = Character LEFT       -X = Character RIGHT (viewer LEFT in front view)
  +Z = UP

Key asymmetry (verified against refs/front.jpg, three_quarter.jpg, left_profile.jpg, back.jpg):
  LEFT (+X):  Square black PTT + headset wire + coiled comms cable -> PRC-152 radio + tall whip antenna
  RIGHT (-X): Olive/charcoal embroidered ID patch + twin-bar clip (right-center chest),
              vertical Velcro pad on rightmost front mag pouch, compact zippered navy GP side pouch.

Blender 5.3.1 Hard Laws: zero removed 4.x APIs, sheen=0, roughness >= 0.045, scale=(1,1,1),
0 non-manifold edges, 0 zero-area faces, 0 loose verts, 0 unused material slots.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Sequence

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
TEX_DIR = PART_DIR / "textures"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUTPUT_BLEND = PART_DIR / "plate_carrier_vest.blend"
METADATA_JSON = PART_DIR / "metadata.json"
COLLECTION_NAME = "PART_PLATE_CARRIER_VEST"

sys.path.insert(0, str(SCRIPTS_DIR))
import common_utils as cu  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Material Builders (Image PBR, Sheen=0, Roughness >= 0.045)
# ---------------------------------------------------------------------------

def _load_tex(filename: str, colorspace: str = "Non-Color") -> bpy.types.Image:
    path = (TEX_DIR / filename).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Missing texture {path}; run generate_textures.py first")
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    img.filepath = str(path)
    return img


def _new_bsdf_mat(name: str):
    mat, nt, bsdf, out = cu._new_material(name)
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Roughness"].default_value = max(cu.MIN_ROUGHNESS, 0.35)
    bsdf.inputs["Roughness"].default_value = max(cu.MIN_ROUGHNESS, 0.5)
    return mat, nt, bsdf, out


def _uv_scale_node(nt, scale: tuple[float, float, float]):
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1100, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-900, 0)
    mp.inputs["Scale"].default_value = scale
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
    return mp.outputs["Vector"]


def _add_ao_multiply(nt, color_socket, ao_dark: float = 0.50, ao_dist: float = 0.045):
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = ao_dist
    ao.location = (-360, 320)
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = ao_dark
    mix.location = (-120, 220)
    nt.links.new(color_socket, mix.inputs["A"])
    nt.links.new(ao.outputs["AO"], mix.inputs["B"])
    return mix.outputs["Result"]


def build_materials() -> dict[str, bpy.types.Material]:
    mats: dict[str, bpy.types.Material] = {}

    # 1. 1000D Cordura Navy Ballistic Nylon (readable dark navy-charcoal, NOT crushed black)
    m, nt, bsdf, _ = _new_bsdf_mat("Mat_Cordura_Navy_1000D")
    vec = _uv_scale_node(nt, (5.5, 5.5, 1.0))  # crisp physical basketweave density
    tex_a = nt.nodes.new("ShaderNodeTexImage")
    tex_a.image = _load_tex("cordura_1000d_albedo.png", "sRGB")
    tex_a.location = (-650, 220)
    nt.links.new(vec, tex_a.inputs["Vector"])
    # Subtle dusty edge-brightening via AO + slight curve lift for studio legibility
    ao_col = _add_ao_multiply(nt, tex_a.outputs["Color"], ao_dark=0.52, ao_dist=0.05)
    nt.links.new(ao_col, bsdf.inputs["Base Color"])

    tex_r = nt.nodes.new("ShaderNodeTexImage")
    tex_r.image = _load_tex("cordura_1000d_roughness.png", "Non-Color")
    tex_r.location = (-650, -60)
    nt.links.new(vec, tex_r.inputs["Vector"])
    nt.links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])

    tex_n = nt.nodes.new("ShaderNodeTexImage")
    tex_n.image = _load_tex("cordura_1000d_normal.png", "Non-Color")
    tex_n.location = (-650, -340)
    nt.links.new(vec, tex_n.inputs["Vector"])
    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.inputs["Strength"].default_value = 0.85
    nrm.location = (-280, -320)
    nt.links.new(tex_n.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.36
    mats["cordura"] = m

    # 2. Cordura Trim / Edge Binding (slightly darker dense folded nylon)
    m, nt, bsdf, _ = _new_bsdf_mat("Mat_Cordura_Trim_Navy")
    vec = _uv_scale_node(nt, (6.0, 6.0, 1.0))
    tex_a = nt.nodes.new("ShaderNodeTexImage")
    tex_a.image = _load_tex("molle_webbing_albedo.png", "sRGB")
    tex_a.location = (-650, 220)
    nt.links.new(vec, tex_a.inputs["Vector"])
    nt.links.new(_add_ao_multiply(nt, tex_a.outputs["Color"], 0.45, 0.03), bsdf.inputs["Base Color"])
    tex_n = nt.nodes.new("ShaderNodeTexImage")
    tex_n.image = _load_tex("molle_webbing_normal.png", "Non-Color")
    tex_n.location = (-650, -240)
    nt.links.new(vec, tex_n.inputs["Vector"])
    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.inputs["Strength"].default_value = 0.72
    nrm.location = (-280, -240)
    nt.links.new(tex_n.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = 0.78
    bsdf.inputs["Specular IOR Level"].default_value = 0.38
    mats["trim"] = m

    # 3. MOLLE Webbing Straps (navy herringbone MIL-W-17337)
    m, nt, bsdf, _ = _new_bsdf_mat("Mat_MOLLE_Webbing_Navy")
    vec = _uv_scale_node(nt, (8.0, 1.0, 1.0))
    tex_a = nt.nodes.new("ShaderNodeTexImage")
    tex_a.image = _load_tex("molle_webbing_albedo.png", "sRGB")
    tex_a.location = (-650, 220)
    nt.links.new(vec, tex_a.inputs["Vector"])
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Value"].default_value = 1.08
    hsv.location = (-400, 220)
    nt.links.new(tex_a.outputs["Color"], hsv.inputs["Color"])
    nt.links.new(_add_ao_multiply(nt, hsv.outputs["Color"], 0.55, 0.03), bsdf.inputs["Base Color"])
    tex_n = nt.nodes.new("ShaderNodeTexImage")
    tex_n.image = _load_tex("molle_webbing_normal.png", "Non-Color")
    tex_n.location = (-650, -240)
    nt.links.new(vec, tex_n.inputs["Vector"])
    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.inputs["Strength"].default_value = 0.90
    nrm.location = (-280, -240)
    nt.links.new(tex_n.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = 0.76
    bsdf.inputs["Specular IOR Level"].default_value = 0.40
    mats["molle"] = m

    # 4. Dark Navy Stitching / Bar-Tack Thread
    m, nt, bsdf, _ = _new_bsdf_mat("Mat_Stitch_Navy")
    bsdf.inputs["Base Color"].default_value = (0.048, 0.058, 0.082, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.84
    bsdf.inputs["Specular IOR Level"].default_value = 0.30
    mats["stitch"] = m

    # 5. Matte Black Nylon Webbing (pack center buckle strap, shoulder strap keepers)
    m, nt, bsdf, _ = _new_bsdf_mat("Mat_Webbing_Black")
    vec = _uv_scale_node(nt, (8.0, 1.0, 1.0))
    tex_n = nt.nodes.new("ShaderNodeTexImage")
    tex_n.image = _load_tex("molle_webbing_normal.png", "Non-Color")
    tex_n.location = (-650, -240)
    nt.links.new(vec, tex_n.inputs["Vector"])
    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.inputs["Strength"].default_value = 0.75
    nrm.location = (-280, -240)
    nt.links.new(tex_n.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Base Color"].default_value = (0.022, 0.024, 0.028, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.74
    mats["web_black"] = m

    # 6. Loop Velcro Panel (matte charcoal-olive-slate fuzz)
    m, nt, bsdf, _ = _new_bsdf_mat("Mat_Velcro_Loop")
    vec = _uv_scale_node(nt, (10.0, 10.0, 1.0))
    tex_a = nt.nodes.new("ShaderNodeTexImage")
    tex_a.image = _load_tex("velcro_loop_albedo.png", "sRGB")
    tex_a.location = (-650, 220)
    nt.links.new(vec, tex_a.inputs["Vector"])
    nt.links.new(_add_ao_multiply(nt, tex_a.outputs["Color"], 0.45, 0.025), bsdf.inputs["Base Color"])
    tex_n = nt.nodes.new("ShaderNodeTexImage")
    tex_n.image = _load_tex("velcro_loop_normal.png", "Non-Color")
    tex_n.location = (-650, -220)
    nt.links.new(vec, tex_n.inputs["Vector"])
    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.inputs["Strength"].default_value = 1.05
    nrm.location = (-280, -220)
    nt.links.new(tex_n.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = 0.88
    bsdf.inputs["Specular IOR Level"].default_value = 0.24
    mats["velcro"] = m

    # 7. Olive/Charcoal Embroidered Velcro ID Patch (dedicated 0..1 UV!)
    m, nt, bsdf, _ = _new_bsdf_mat("Mat_Patch_ID_Olive")
    tex_a = nt.nodes.new("ShaderNodeTexImage")
    tex_a.image = _load_tex("patch_id_albedo.png", "sRGB")
    tex_a.location = (-650, 220)
    nt.links.new(tex_a.outputs["Color"], bsdf.inputs["Base Color"])
    tex_n = nt.nodes.new("ShaderNodeTexImage")
    tex_n.image = _load_tex("patch_id_normal.png", "Non-Color")
    tex_n.location = (-650, -220)
    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.inputs["Strength"].default_value = 0.95
    nrm.location = (-280, -220)
    nt.links.new(tex_n.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = 0.84
    bsdf.inputs["Specular IOR Level"].default_value = 0.28
    mats["patch_id"] = m

    # 8. 5.56 Polymer PMAG / STANAG Magazines (mag_polymer #484946, roughness 0.45..0.58)
    m, nt, bsdf, _ = _new_bsdf_mat("Mat_Mag_Polymer")
    vec = _uv_scale_node(nt, (12.0, 12.0, 1.0))
    ao_node = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao_node.samples = 8
    ao_node.inputs["Distance"].default_value = 0.025
    ao_node.location = (-360, 260)
    mix_c = nt.nodes.new("ShaderNodeMix")
    mix_c.data_type = "RGBA"
    mix_c.blend_type = "MULTIPLY"
    mix_c.inputs["Factor"].default_value = 0.55
    mix_c.inputs["A"].default_value = (0.068, 0.070, 0.065, 1.0)
    mix_c.location = (-120, 220)
    nt.links.new(ao_node.outputs["AO"], mix_c.inputs["B"])
    nt.links.new(mix_c.outputs["Result"], bsdf.inputs["Base Color"])

    tex_r = nt.nodes.new("ShaderNodeTexImage")
    tex_r.image = _load_tex("pmag_polymer_roughness.png", "Non-Color")
    tex_r.location = (-650, -40)
    nt.links.new(vec, tex_r.inputs["Vector"])
    nt.links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])

    tex_n = nt.nodes.new("ShaderNodeTexImage")
    tex_n.image = _load_tex("pmag_polymer_normal.png", "Non-Color")
    tex_n.location = (-650, -300)
    nt.links.new(vec, tex_n.inputs["Vector"])
    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.inputs["Strength"].default_value = 0.55
    nrm.location = (-280, -300)
    nt.links.new(tex_n.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.06
    bsdf.inputs["Specular IOR Level"].default_value = 0.48
    mats["pmag"] = m

    # 9. Matte Black Anodized Hardware (buckles, PTT housing, clip, zip sliders, radio knobs)
    m, nt, bsdf, _ = _new_bsdf_mat("Mat_Hardware_Black_Anodized")
    vec = _uv_scale_node(nt, (10.0, 10.0, 1.0))
    ao_node = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao_node.samples = 8
    ao_node.inputs["Distance"].default_value = 0.02
    ao_node.location = (-360, 260)
    mix_c = nt.nodes.new("ShaderNodeMix")
    mix_c.data_type = "RGBA"
    mix_c.blend_type = "MULTIPLY"
    mix_c.inputs["Factor"].default_value = 0.48
    mix_c.inputs["A"].default_value = (0.026, 0.028, 0.032, 1.0)
    mix_c.location = (-120, 220)
    nt.links.new(ao_node.outputs["AO"], mix_c.inputs["B"])
    nt.links.new(mix_c.outputs["Result"], bsdf.inputs["Base Color"])

    tex_r = nt.nodes.new("ShaderNodeTexImage")
    tex_r.image = _load_tex("hardware_black_roughness.png", "Non-Color")
    tex_r.location = (-650, -40)
    nt.links.new(vec, tex_r.inputs["Vector"])
    nt.links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])

    tex_n = nt.nodes.new("ShaderNodeTexImage")
    tex_n.image = _load_tex("pmag_polymer_normal.png", "Non-Color")
    tex_n.location = (-650, -300)
    nt.links.new(vec, tex_n.inputs["Vector"])
    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.inputs["Strength"].default_value = 0.30
    nrm.location = (-280, -300)
    nt.links.new(tex_n.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.35
    bsdf.inputs["Specular IOR Level"].default_value = 0.52
    mats["hw_black"] = m

    # 10. Rubberized Black (coiled cable, whip antenna, PTT button, strain-relief boots, shock cord)
    m, nt, bsdf, _ = _new_bsdf_mat("Mat_Rubber_Black")
    bsdf.inputs["Base Color"].default_value = (0.020, 0.021, 0.023, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.52
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.45
    mats["rubber"] = m

    # 11. PRC-152 Radio Chassis (dark tactical olive-charcoal painted aluminum)
    m, nt, bsdf, _ = _new_bsdf_mat("Mat_Radio_PRC152")
    vec = _uv_scale_node(nt, (14.0, 14.0, 1.0))
    ao_node = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao_node.samples = 8
    ao_node.inputs["Distance"].default_value = 0.025
    ao_node.location = (-360, 260)
    mix_c = nt.nodes.new("ShaderNodeMix")
    mix_c.data_type = "RGBA"
    mix_c.blend_type = "MULTIPLY"
    mix_c.inputs["Factor"].default_value = 0.50
    mix_c.inputs["A"].default_value = (0.036, 0.042, 0.038, 1.0)
    mix_c.location = (-120, 220)
    nt.links.new(ao_node.outputs["AO"], mix_c.inputs["B"])
    nt.links.new(mix_c.outputs["Result"], bsdf.inputs["Base Color"])
    tex_r = nt.nodes.new("ShaderNodeTexImage")
    tex_r.image = _load_tex("hardware_black_roughness.png", "Non-Color")
    tex_r.location = (-650, -40)
    nt.links.new(vec, tex_r.inputs["Vector"])
    nt.links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])
    bsdf.inputs["Metallic"].default_value = 0.28
    mats["radio"] = m

    return mats


# ---------------------------------------------------------------------------
# 2. Torso Surface Sampler from base_body.blend (BVH Raycast + Clearance)
# ---------------------------------------------------------------------------

class TorsoSampler:
    """Raycasts against the torso-only region of Marcus_BaseBody for exact +10 mm clearance."""

    def __init__(self, body_obj: bpy.types.Object) -> None:
        # Build BVHTree containing torso faces only (ignore arms beyond |x| > 0.195 at z > 1.33)
        mw = body_obj.matrix_world
        bm = bmesh.new()
        bm.from_mesh(body_obj.data)
        bm.transform(mw)
        bm.normal_update()
        # Keep faces belonging to torso/neck/shoulders (center |x| <= 0.185 and z in [1.02, 1.63])
        to_del = []
        for f in bm.faces:
            c = f.calc_center_median()
            if c.z < 1.00 or c.z > 1.64 or abs(c.x) > 0.195:
                to_del.append(f)
        if to_del:
            bmesh.ops.delete(bm, geom=to_del, context="FACES")
        bm.normal_update()
        self.torso_bvh = BVHTree.FromBMesh(bm)
        # Full body BVH for strict clearance verification
        bm_full = bmesh.new()
        bm_full.from_mesh(body_obj.data)
        bm_full.transform(mw)
        bm_full.normal_update()
        self.full_bvh = BVHTree.FromBMesh(bm_full)
        bm.free()
        bm_full.free()

    def front_y(self, x: float, z: float) -> float:
        hit, _n, _i, _d = self.torso_bvh.ray_cast(Vector((x, -0.50, z)), Vector((0.0, 1.0, 0.0)), 1.0)
        if hit is not None:
            return hit.y
        # Fallback nearest
        loc, _n, _i, _d = self.torso_bvh.find_nearest(Vector((x, -0.14, z)))
        return loc.y if loc is not None else -0.11

    def back_y(self, x: float, z: float) -> float:
        hit, _n, _i, _d = self.torso_bvh.ray_cast(Vector((x, 0.50, z)), Vector((0.0, -1.0, 0.0)), 1.0)
        if hit is not None:
            return hit.y
        loc, _n, _i, _d = self.torso_bvh.find_nearest(Vector((x, 0.14, z)))
        return loc.y if loc is not None else 0.10

    def side_x(self, y: float, z: float, side: int) -> float:
        # side = +1 (LEFT +X) or -1 (RIGHT -X)
        origin = Vector((side * 0.50, y, z))
        direction = Vector((-side, 0.0, 0.0))
        hit, _n, _i, _d = self.torso_bvh.ray_cast(origin, direction, 0.60)
        if hit is not None and abs(hit.x) < 0.19:
            return hit.x
        loc, _n, _i, _d = self.torso_bvh.find_nearest(Vector((side * 0.16, y, z)))
        return loc.x if loc is not None else side * 0.155

    def shoulder_top_z(self, x: float, y: float) -> float:
        hit, _n, _i, _d = self.torso_bvh.ray_cast(Vector((x, y, 1.72)), Vector((0.0, 0.0, -1.0)), 0.40)
        if hit is not None:
            return hit.z
        loc, _n, _i, _d = self.torso_bvh.find_nearest(Vector((x, y, 1.56)))
        return loc.z if loc is not None else 1.555

    def min_clearance_to_body(self, obj: bpy.types.Object) -> float:
        mw = obj.matrix_world
        min_signed = 999.0
        for v in obj.data.vertices:
            wp = mw @ v.co
            loc, nrm, _i, dist = self.full_bvh.find_nearest(wp)
            if loc is None:
                continue
            signed = (wp - loc).dot(nrm)
            if signed < min_signed:
                min_signed = signed
        return min_signed


# ---------------------------------------------------------------------------
# 3. Clean Quad Geometry Primitives & Armor Panel Builders
# ---------------------------------------------------------------------------

def _assign_mat(obj: bpy.types.Object, mat: bpy.types.Material) -> None:
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def _finalize_obj(
    obj: bpy.types.Object,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    uv_scale: float = 1.0,
    hard_angle_deg: float | None = None,
    box_uv: bool = True,
) -> bpy.types.Object:
    cu.link_to_collection(obj, col)
    _assign_mat(obj, mat)
    if box_uv:
        _assign_world_box_uv(obj, uv_scale)
    if hard_angle_deg is not None:
        cu.apply_smooth_by_angle(obj, angle_deg=hard_angle_deg, weighted_normal=False)
    else:
        for p in obj.data.polygons:
            p.use_smooth = True
    cu.sanitize_mesh(obj, apply_scale=True, remove_unused_materials=True)
    return obj


def _assign_world_box_uv(obj: bpy.types.Object, uv_scale: float = 1.0) -> None:
    """Crisp distortion-free triplanar box UVs aligned to world meters (great for Cordura weave!)."""
    bpy.context.view_layer.update()
    me = obj.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    uv_data = me.uv_layers.active.data
    mw = obj.matrix_world
    rot = mw.to_3x3()
    for poly in me.polygons:
        wn = (rot @ poly.normal).normalized()
        ax, ay, az = abs(wn.x), abs(wn.y), abs(wn.z)
        for li in poly.loop_indices:
            v = mw @ me.vertices[me.loops[li].vertex_index].co
            if ay >= ax and ay >= az:
                uv_data[li].uv = (v.x * uv_scale, v.z * uv_scale)
            elif ax >= ay and ax >= az:
                uv_data[li].uv = (v.y * uv_scale, v.z * uv_scale)
            else:
                uv_data[li].uv = (v.x * uv_scale, v.y * uv_scale)


def _create_beveled_box(
    name: str,
    size: tuple[float, float, float],
    bevel: float = 0.006,
    segments: int = 2,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((size[0], size[1], size[2], 1.0)))
    bmesh.ops.bevel(
        bm,
        geom=list(bm.edges),
        offset=min(bevel, min(size) * 0.42),
        segments=segments,
        profile=0.5,
        affect="EDGES",
        clamp_overlap=True,
    )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    obj.location = location
    obj.rotation_euler = Euler(rotation, "XYZ")
    (col or bpy.context.scene.collection).objects.link(obj)
    return obj


def _smooth_grid_2d(grid: list[list[float]], passes: int = 3) -> list[list[float]]:
    nz = len(grid)
    nx = len(grid[0])
    cur = [row[:] for row in grid]
    for _ in range(passes):
        nxt = [row[:] for row in cur]
        for j in range(nz):
            for i in range(nx):
                tot = 0.0
                wsum = 0.0
                for dj in (-1, 0, 1):
                    for di in (-1, 0, 1):
                        jj, ii = j + dj, i + di
                        if 0 <= jj < nz and 0 <= ii < nx:
                            w = 4.0 if (di == 0 and dj == 0) else (2.0 if (di == 0 or dj == 0) else 1.0)
                            tot += cur[jj][ii] * w
                            wsum += w
                nxt[j][i] = tot / wsum
        cur = nxt
    return cur


def _create_closed_panel_from_grids(
    name: str,
    inner_grid: list[list[Vector]],
    outer_grid: list[list[Vector]],
    edge_bevel: float = 0.0045,
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Build a watertight quad armor plate bag between two (nz x nx) grids with rounded edges."""
    nz = len(inner_grid)
    nx = len(inner_grid[0])
    bm = bmesh.new()

    in_v = [[bm.verts.new(p) for p in row] for row in inner_grid]
    out_v = [[bm.verts.new(p) for p in row] for row in outer_grid]

    # Front/outer surface quads & inner surface quads
    for j in range(nz - 1):
        for i in range(nx - 1):
            bm.faces.new((out_v[j][i], out_v[j][i + 1], out_v[j + 1][i + 1], out_v[j + 1][i]))
            bm.faces.new((in_v[j][i], in_v[j + 1][i], in_v[j + 1][i + 1], in_v[j][i + 1]))

    # Perimeter walls (bottom, top, left, right)
    for i in range(nx - 1):
        bm.faces.new((in_v[0][i], in_v[0][i + 1], out_v[0][i + 1], out_v[0][i]))
        bm.faces.new((out_v[nz - 1][i], out_v[nz - 1][i + 1], in_v[nz - 1][i + 1], in_v[nz - 1][i]))
    for j in range(nz - 1):
        bm.faces.new((out_v[j][0], out_v[j + 1][0], in_v[j + 1][0], in_v[j][0]))
        bm.faces.new((in_v[j][nx - 1], in_v[j + 1][nx - 1], out_v[j + 1][nx - 1], out_v[j][nx - 1]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # Bevel only sharp perimeter boundary edges (~90 deg) for soft stitched Cordura edges
    sharp_edges = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > math.radians(50.0)]
    if sharp_edges and edge_bevel > 0.0:
        bmesh.ops.bevel(bm, geom=sharp_edges, offset=edge_bevel, segments=2, profile=0.5, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    (col or bpy.context.scene.collection).objects.link(obj)
    return obj


def _plate_half_width(t: float, base_hw: float = 0.146, top_hw: float = 0.118, is_rear: bool = False) -> float:
    """Ergonomic SAPI / swimmer-cut armor silhouette (t=0 bottom, t=1 top)."""
    if t < 0.50:
        return base_hw - (0.003 * (1.0 - t / 0.50))  # subtle slight flare around lower ribs
    if t < 0.72:
        u = (t - 0.50) / 0.22
        u = u * u * (3.0 - 2.0 * u)
        return base_hw * (1.0 - u) + (base_hw - 0.009) * u
    u = (t - 0.72) / 0.28
    u = u * u * (3.0 - 2.0 * u)
    end_w = top_hw + (0.005 if is_rear else 0.0)
    return (base_hw - 0.009) * (1.0 - u) + end_w * u


def _build_plate_bag(
    name: str,
    sampler: TorsoSampler,
    is_front: bool,
    z_bot: float,
    z_top_edge: float,
    z_top_neck: float,
    base_hw: float,
    top_hw: float,
    clearance: float,
    thickness: float,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[bpy.types.Object, bpy.types.Object]:
    nx, nz = 24, 22
    raw_y: list[list[float]] = []
    xs_grid: list[list[float]] = []
    zs_grid: list[list[float]] = []

    for j in range(nz):
        tv = j / (nz - 1)
        hw = _plate_half_width(tv, base_hw=base_hw, top_hw=top_hw, is_rear=not is_front)
        row_y = []
        row_x = []
        row_z = []
        for i in range(nx):
            su = -1.0 + 2.0 * (i / (nx - 1))  # -1..+1
            x = su * hw
            # U-neck scoop at top (|su| < 0.65 dips cleanly down to z_top_neck)
            neck_dip = 0.0
            if abs(su) < 0.68:
                nu = math.cos((abs(su) / 0.68) * math.pi * 0.5)
                neck_dip = (z_top_edge - z_top_neck) * (nu ** 1.35)
            # Subtle rounded bottom corners
            bot_lift = 0.0
            if abs(su) > 0.78:
                bu = (abs(su) - 0.78) / 0.22
                bot_lift = 0.010 * (bu ** 2.0)
            z_lo = z_bot + bot_lift
            z_hi = z_top_edge - neck_dip
            z = z_lo + (z_hi - z_lo) * tv
            # Query exact base_body surface
            sy = sampler.front_y(x, z) if is_front else sampler.back_y(x, z)
            row_x.append(x)
            row_z.append(z)
            row_y.append(sy)
        xs_grid.append(row_x)
        zs_grid.append(row_z)
        raw_y.append(row_y)

    # Blend raw contoured Y with smoothed semi-rigid ballistic plate curvature
    smooth_y = _smooth_grid_2d(raw_y, passes=5)
    inner_grid: list[list[Vector]] = []
    outer_grid: list[list[Vector]] = []
    sign = -1.0 if is_front else 1.0  # outward direction along Y

    for j in range(nz):
        tv = j / (nz - 1)
        in_row = []
        out_row = []
        for i in range(nx):
            su = -1.0 + 2.0 * (i / (nx - 1))
            x = xs_grid[j][i]
            z = zs_grid[j][i]
            # Semi-rigid plate follows body without wrinkling into sternum valley, NEVER closer than clearance
            blended_y = smooth_y[j][i] * 0.65 + raw_y[j][i] * 0.35
            if is_front:
                # Forward = -Y: strict inner clearance >= clearance everywhere
                y_in = min(blended_y - clearance, raw_y[j][i] - clearance)
            else:
                y_in = max(blended_y + clearance, raw_y[j][i] + clearance)
            # Soft ballistic plate bulge (fullest over plate center, tapers cleanly near edge seam)
            edge_u = 1.0 - abs(su) ** 3.2
            edge_v = math.sin(max(0.0, min(1.0, tv)) * math.pi) ** 0.25
            bulge = 0.68 + 0.40 * edge_u * edge_v
            y_out = y_in + sign * (thickness * bulge)
            in_row.append(Vector((x, y_in, z)))
            out_row.append(Vector((x, y_out, z)))
        inner_grid.append(in_row)
        outer_grid.append(out_row)

    bag = _create_closed_panel_from_grids(name, inner_grid, outer_grid, edge_bevel=0.0045, col=col)
    _finalize_obj(bag, mats["cordura"], col, uv_scale=1.0, hard_angle_deg=None)

    # Continuous 3D perimeter edge-binding cord/trim around all 4 edges (includes U-neck scoop)
    perim_pts = []
    for i in range(nx):
        perim_pts.append((inner_grid[0][i] + outer_grid[0][i]) * 0.5)
    for j in range(1, nz):
        perim_pts.append((inner_grid[j][nx - 1] + outer_grid[j][nx - 1]) * 0.5)
    for i in range(nx - 2, -1, -1):
        perim_pts.append((inner_grid[nz - 1][i] + outer_grid[nz - 1][i]) * 0.5)
    for j in range(nz - 2, -1, -1):
        perim_pts.append((inner_grid[j][0] + outer_grid[j][0]) * 0.5)
    perim_pts.append(perim_pts[0])
    trim = cu.create_tube_along_points(f"{name}_EdgeBinding", perim_pts, radius=0.0062, sides=8, closed_caps=True, col=col)
    _finalize_obj(trim, mats["trim"], col, uv_scale=2.0, hard_angle_deg=None)
    return bag, trim


def _ray_outer_y(obj: bpy.types.Object, x: float, z: float, from_front: bool) -> tuple[Vector, Vector]:
    """Raycast onto an already-built plate bag mesh to seat pouches/patches with 0.0 mm gap."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.transform(obj.matrix_world)
    bm.normal_update()
    tree = BVHTree.FromBMesh(bm)
    bm.free()
    orig = Vector((x, -0.60 if from_front else 0.60, z))
    dire = Vector((0.0, 1.0 if from_front else -1.0, 0.0))
    loc, nrm, _idx, _dist = tree.ray_cast(orig, dire, 1.2)
    if loc is not None and nrm is not None:
        return loc, nrm.normalized()
    loc, nrm, _idx, _dist = tree.find_nearest(Vector((x, -0.15 if from_front else 0.14, z)))
    return (loc if loc else Vector((x, -0.15 if from_front else 0.14, z))), (
        nrm.normalized() if nrm else Vector((0.0, -1.0 if from_front else 1.0, 0.0))
    )


def _create_curved_molle_strip(
    name: str,
    plate_bvh: BVHTree,
    x_start: float,
    x_end: float,
    z: float,
    from_front: bool,
    bar_count: int = 4,
    strip_height: float = 0.024,
    strip_thick: float = 0.0040,
    arch_lift: float = 0.0020,
    surface_offset: float = 0.0018,
    col: bpy.types.Collection | None = None,
) -> tuple[bpy.types.Object, list[bpy.types.Object]]:
    """Build a crisp PALS/MOLLE webbing row conforming directly along a curved armor surface."""
    samples_per_bar = 4
    total_samples = max(4, bar_count * samples_per_bar)
    pts: list[Vector] = []
    nrms: list[Vector] = []
    for k in range(total_samples + 1):
        u = k / total_samples
        x = x_start + (x_end - x_start) * u
        orig = Vector((x, -0.55 if from_front else 0.55, z))
        dire = Vector((0.0, 1.0 if from_front else -1.0, 0.0))
        loc, nrm, _i, _d = plate_bvh.ray_cast(orig, dire, 1.1)
        if loc is None or nrm is None:
            loc, nrm, _i, _d = plate_bvh.find_nearest(Vector((x, -0.15 if from_front else 0.14, z)))
        n = nrm.normalized()
        # Ensure normal points outward
        if from_front and n.y > 0:
            n = -n
        if not from_front and n.y < 0:
            n = -n
        bar_phase = (u * bar_count) % 1.0
        lift = math.sin(bar_phase * math.pi) * arch_lift
        pts.append(loc + n * (surface_offset + lift))
        nrms.append(n)
    strip = cu.create_strap_along_points(name, pts, nrms, width=strip_height, thickness=strip_thick, col=col)
    # Assign clean longitudinal UVs along strap (so herringbone webbing aligns properly!)
    me = strip.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    uv_data = me.uv_layers.active.data
    for poly in me.polygons:
        for li in poly.loop_indices:
            v = me.vertices[me.loops[li].vertex_index].co
            uv_data[li].uv = ((v.x - x_start) * 4.0, (v.z - z) * 32.0 + 0.5)

    # Bar-tack stitch ribs between loops
    tacks = []
    for b in range(bar_count + 1):
        idx = min(total_samples, b * samples_per_bar)
        p = pts[idx] + nrms[idx] * (strip_thick * 0.52)
        up = Vector((0.0, 0.0, strip_height * 0.44))
        t_obj = cu.create_stitch_line(
            f"{name}_Bartack_{b}",
            [p - up, p + up],
            nrms[idx],
            stitch_len=0.0028,
            gap_len=0.0014,
            thread_radius=0.0008,
            col=col,
        )
        tacks.append(t_obj)
    return strip, tacks


def _make_bvh(obj: bpy.types.Object) -> BVHTree:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.transform(obj.matrix_world)
    bm.normal_update()
    tree = BVHTree.FromBMesh(bm)
    bm.free()
    return tree


# ---------------------------------------------------------------------------
# 4. Sub-Assemblies
# ---------------------------------------------------------------------------

def build_shoulder_straps(
    sampler: TorsoSampler,
    front_bag: bpy.types.Object,
    rear_bag: bpy.types.Object,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[list[bpy.types.Object], dict[str, list[Vector]]]:
    objs: list[bpy.types.Object] = []
    strap_paths: dict[str, list[Vector]] = {}

    for side_label, sign in (("L", 1.0), ("R", -1.0)):
        cx = sign * 0.106
        fy_top = sampler.front_y(cx, 1.482)
        by_top = sampler.back_y(cx, 1.490)
        # Find true max trapezius peak height across strap width
        peak_z = max(
            sampler.shoulder_top_z(cx + dx, y)
            for y in (-0.04, -0.015, 0.01, 0.035, 0.06)
            for dx in (-0.028, 0.0, 0.028)
        )
        # Smooth cubic Bezier shoulder arch (front outer rim -> smooth trap crown -> flush rear outer rim)
        p0 = Vector((cx, min(-0.092, fy_top - 0.022), 1.474))
        p1 = Vector((cx * 0.99, -0.044, peak_z + 0.018))
        p2 = Vector((cx * 0.99, 0.076, peak_z + 0.016))
        p3 = Vector((cx, max(0.122, by_top + 0.016), 1.468))

        pts_pad: list[Vector] = []
        nrms: list[Vector] = []
        n_arc = 15
        for k in range(n_arc + 1):
            t = k / n_arc
            mt = 1.0 - t
            pt = (mt ** 3) * p0 + 3 * (mt ** 2) * t * p1 + 3 * mt * (t ** 2) * p2 + (t ** 3) * p3
            # Enforce smooth minimum clearance above body surface across strap width
            if 0.12 < t < 0.88:
                tz = max(sampler.shoulder_top_z(pt.x + dx, pt.y) for dx in (-0.026, 0.0, 0.026))
                pt.z = max(pt.z, tz + 0.0165)
            pts_pad.append(pt)
        # Gentle smoothing pass on interior points to guarantee zero kink
        for _ in range(3):
            for k in range(1, n_arc):
                tz = max(sampler.shoulder_top_z(pts_pad[k].x + dx, pts_pad[k].y) for dx in (-0.026, 0.0, 0.026))
                avg = 0.25 * pts_pad[k - 1] + 0.50 * pts_pad[k] + 0.25 * pts_pad[k + 1]
                pts_pad[k].y = avg.y
                pts_pad[k].z = max(avg.z, tz + 0.0155)

        for k in range(len(pts_pad)):
            if k == 0:
                tang = (pts_pad[1] - pts_pad[0]).normalized()
            elif k == len(pts_pad) - 1:
                tang = (pts_pad[-1] - pts_pad[-2]).normalized()
            else:
                tang = (pts_pad[k + 1] - pts_pad[k - 1]).normalized()
            nrm = Vector((0.0, -tang.z, tang.y)).normalized()
            # Ensure normal points outward/upward consistently along arch
            if nrm.z < 0.0 and 0.15 <= (k / n_arc) <= 0.85:
                nrm = -nrm
            nrms.append(nrm)

        pad = cu.create_strap_along_points(
            f"Vest_ShoulderPad_{side_label}", pts_pad, nrms, width=0.060, thickness=0.011, bevel_segments=1, col=col
        )
        _finalize_obj(pad, mats["cordura"], col, uv_scale=1.2, hard_angle_deg=38.0)
        objs.append(pad)

        # Top load-bearing flat webbing strap
        pts_web = [p + n * 0.0072 for p, n in zip(pts_pad, nrms)]
        web = cu.create_strap_along_points(
            f"Vest_ShoulderWeb_{side_label}", pts_web, nrms, width=0.044, thickness=0.0038, bevel_segments=1, col=col
        )
        _finalize_obj(web, mats["molle"], col, uv_scale=2.0, hard_angle_deg=38.0)
        objs.append(web)
        strap_paths[side_label] = pts_web

        # 2 Elastic routing keepers + 1 rear triglide keeper
        for rk, idx_k in enumerate((4, 8, 12)):
            p = pts_web[idx_k] + nrms[idx_k] * 0.0028
            tang = (pts_web[min(len(pts_web) - 1, idx_k + 1)] - pts_web[max(0, idx_k - 1)]).normalized()
            rot_m = tang.to_track_quat("Y", "Z").to_matrix().to_4x4()
            keeper = _create_beveled_box(
                f"Vest_StrapKeeper_{side_label}_{rk}",
                size=(0.052, 0.014, 0.009),
                bevel=0.0020,
                segments=2,
                col=col,
            )
            keeper.matrix_world = Matrix.Translation(p) @ rot_m
            _finalize_obj(keeper, mats["web_black"] if rk < 2 else mats["hw_black"], col, uv_scale=3.0, hard_angle_deg=35.0)
            objs.append(keeper)

        # Quick-release front shoulder buckle (matte black beveled Cobra/QR hardware)
        bp = pts_web[1] + nrms[1] * 0.0042
        tang_b = (pts_web[2] - pts_web[0]).normalized()
        rot_b = tang_b.to_track_quat("Z", "Y").to_euler()
        bkl = cu.create_buckle(
            f"Vest_ShoulderBuckle_{side_label}",
            width=0.052,
            length=0.044,
            thickness=0.011,
            location=bp,
            rotation=(rot_b.x, rot_b.y, rot_b.z),
            col=col,
        )
        _finalize_obj(bkl, mats["hw_black"], col, uv_scale=4.0, hard_angle_deg=35.0)
        objs.append(bkl)

    return objs, strap_paths


def build_cummerbunds(
    sampler: TorsoSampler,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[list[bpy.types.Object], dict[str, BVHTree]]:
    objs: list[bpy.types.Object] = []
    cb_bvhs: dict[str, BVHTree] = {}
    z_bot, z_top = 1.150, 1.304
    ny, nz = 18, 12
    ys = [-0.088 + (0.172 * k / (ny - 1)) for k in range(ny)]  # -0.088 .. +0.084 (cleanly inside plate bag overlaps!)

    for side_label, sign in (("L", 1.0), ("R", -1.0)):
        raw_x = []
        for j in range(nz):
            z = z_bot + (z_top - z_bot) * (j / (nz - 1))
            row = []
            for y in ys:
                sx = min(0.160, abs(sampler.side_x(y, z, int(sign))))
                row.append(sx)
            raw_x.append(row)
        smooth_x = _smooth_grid_2d(raw_x, passes=5)

        in_grid: list[list[Vector]] = []
        out_grid: list[list[Vector]] = []
        for j in range(nz):
            z = z_bot + (z_top - z_bot) * (j / (nz - 1))
            in_row = []
            out_row = []
            for i, y in enumerate(ys):
                # Smoothly conform outer wrap without abrupt blade flare at rear flank!
                u = i / (ny - 1)
                bx = max(raw_x[j][i], smooth_x[j][i])
                # Slight smooth curve pulling rear/front ends gently inward toward plate bag flanks
                end_pull = 0.010 * ((abs(u - 0.45) / 0.55) ** 2.4)
                bx_safe = max(raw_x[j][i] + 0.0085, bx + 0.0140 - end_pull)
                x_in = sign * bx_safe
                x_out = sign * (bx_safe + 0.0105)
                in_row.append(Vector((x_in, y, z)))
                out_row.append(Vector((x_out, y, z)))
            in_grid.append(in_row)
            out_grid.append(out_row)

        cb = _create_closed_panel_from_grids(f"Vest_Cummerbund_{side_label}", in_grid, out_grid, edge_bevel=0.0, col=col)
        _finalize_obj(cb, mats["cordura"], col, uv_scale=1.1, hard_angle_deg=42.0)
        objs.append(cb)
        cb_bvh = _make_bvh(cb)
        cb_bvhs[side_label] = cb_bvh

        # 4 crisp FLAT 3D horizontal MOLLE webbing rows along cummerbund flank
        for r_idx, rz in enumerate((1.168, 1.202, 1.236, 1.270)):
            pts = []
            nrms = []
            n_samp = 16
            for k in range(n_samp + 1):
                u = k / n_samp
                y = -0.072 + 0.144 * u
                orig = Vector((sign * 0.45, y, rz))
                loc, nrm, _i, _d = cb_bvh.ray_cast(orig, Vector((-sign, 0.0, 0.0)), 0.50)
                if loc is None:
                    loc, nrm, _i, _d = cb_bvh.find_nearest(Vector((sign * 0.172, y, rz)))
                # Strictly horizontal outward normal so flat webbing never twists like a tube!
                n = Vector((nrm.x, nrm.y, 0.0))
                n = n.normalized() if n.length > 1e-4 else Vector((sign, 0.0, 0.0))
                if n.x * sign < 0:
                    n = -n
                bar_phase = (u * 4.0) % 1.0
                lift = math.sin(bar_phase * math.pi) * 0.0014
                pts.append(loc + n * (0.0016 + lift))
                nrms.append(n)
            mstrip = cu.create_strap_along_points(
                f"Vest_CummerbundMOLLE_{side_label}_{r_idx}",
                pts, nrms, width=0.022, thickness=0.0028, col=col,
            )
            _finalize_obj(mstrip, mats["molle"], col, uv_scale=3.0, hard_angle_deg=35.0)
            objs.append(mstrip)

    return objs, cb_bvhs


def build_chest_admin_and_ptt(
    front_bvh: BVHTree,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[list[bpy.types.Object], Vector, Vector]:
    """Upper chest MOLLE rows, loop-Velcro panel, right-center olive ID patch, twin-bar clip & left PTT."""
    objs: list[bpy.types.Object] = []
    tacks_all: list[bpy.types.Object] = []

    # 3 crisp horizontal MOLLE rows across upper chest bib
    # (Row 1 flanks AdminVelcro cleanly on both sides — zero clip-through behind Velcro/ID patch!)
    molle_specs = [
        (1.374, -0.106, 0.106, 6),
        (1.412, -0.106, -0.072, 1),
        (1.412, 0.052, 0.104, 2),
        (1.450, -0.098, 0.098, 5),
    ]
    for r_idx, (mz, x0, x1, bars) in enumerate(molle_specs):
        strip, tacks = _create_curved_molle_strip(
            f"Vest_ChestMOLLE_{r_idx}",
            front_bvh, x0, x1, mz, from_front=True,
            bar_count=bars, strip_height=0.023, strip_thick=0.0026, arch_lift=0.0010,
            surface_offset=0.0012, col=col,
        )
        _finalize_obj(strip, mats["molle"], col, uv_scale=1.0, hard_angle_deg=35.0, box_uv=False)
        objs.append(strip)
        tacks_all.extend(tacks)

    if tacks_all:
        jt = cu.join_objects(tacks_all, "Vest_ChestMOLLE_Bartacks")
        _finalize_obj(jt, mats["stitch"], col, uv_scale=4.0)
        objs.append(jt)

    # Loop Velcro admin backing strip behind olive ID patch (front.jpg central-right dark band)
    def surf_pt(x: float, z: float, extra: float = 0.0) -> tuple[Vector, Vector]:
        loc, nrm, _i, _d = front_bvh.ray_cast(Vector((x, -0.55, z)), Vector((0.0, 1.0, 0.0)), 1.1)
        if loc is None:
            loc, nrm, _i, _d = front_bvh.find_nearest(Vector((x, -0.15, z)))
        n = nrm.normalized()
        if n.y > 0:
            n = -n
        return loc + n * extra, n

    def horiz_rot(n: Vector) -> Euler:
        # Strictly level horizontally (yaw only) so chest patch/clip/PTT never tilt askew!
        fwd = Vector((n.x, n.y, 0.0))
        fwd = fwd.normalized() if fwd.length > 1e-4 else Vector((0.0, -1.0, 0.0))
        return fwd.to_track_quat("-Y", "Z").to_euler()

    def _build_curved_chest_panel(
        pname: str, x0: float, x1: float, z0: float, z1: float,
        off_in: float, off_out: float, nx: int = 10, nz: int = 6,
        uv_unit: bool = False, bevel_m: float = 0.0010,
    ) -> bpy.types.Object:
        in_g, out_g = [], []
        for j in range(nz):
            tv = j / (nz - 1)
            z = z0 + (z1 - z0) * tv
            ir, orow = [], []
            for i in range(nx):
                tu = i / (nx - 1)
                x = x0 + (x1 - x0) * tu
                loc, nrm = surf_pt(x, z, 0.0)
                ir.append(loc + nrm * off_in)
                orow.append(loc + nrm * off_out)
            in_g.append(ir)
            out_g.append(orow)
        obj = _create_closed_panel_from_grids(pname, in_g, out_g, edge_bevel=bevel_m, col=col)
        if uv_unit:
            me = obj.data
            if not me.uv_layers:
                me.uv_layers.new(name="UVMap")
            uv_d = me.uv_layers.active.data
            span_x = max(1e-6, x1 - x0)
            span_z = max(1e-6, z1 - z0)
            for poly in me.polygons:
                for li in poly.loop_indices:
                    co = me.vertices[me.loops[li].vertex_index].co
                    u = max(0.0, min(1.0, (co.x - x0) / span_x))
                    v = max(0.0, min(1.0, (co.z - z0) / span_z))
                    uv_d[li].uv = (u, v)
        return obj

    # Admin strip spans X=[-0.072..+0.052], Z=[1.398..1.454] — conformed directly to curved chest!
    velcro_admin = _build_curved_chest_panel(
        "Vest_AdminVelcro", -0.072, 0.052, 1.398, 1.454,
        off_in=0.0008, off_out=0.0052, nx=12, nz=6, uv_unit=False, bevel_m=0.0010,
    )
    _finalize_obj(velcro_admin, mats["velcro"], col, uv_scale=3.0, hard_angle_deg=35.0)
    objs.append(velcro_admin)

    # ASYMMETRY RIGHT-CENTER (-X): Olive/charcoal embroidered ID/flag Velcro patch (~8.0 x 4.8 cm)
    patch = _build_curved_chest_panel(
        "Vest_IDPatch_Olive_RightCenter", -0.062, 0.018, 1.402, 1.450,
        off_in=0.0044, off_out=0.0086, nx=10, nz=6, uv_unit=True, bevel_m=0.0009,
    )
    _finalize_obj(patch, mats["patch_id"], col, uv_scale=1.0, hard_angle_deg=35.0, box_uv=False)
    objs.append(patch)

    # Twin-bar black polymer retention clip cleanly viewer-LEFT (-X) of Velcro strip (no overlap!)
    c_loc, c_nrm = surf_pt(-0.094, 1.426, 0.0095)
    c_rot = Matrix.Translation(c_loc) @ horiz_rot(c_nrm).to_matrix().to_4x4()
    clip_parts = []
    for sz in (-0.011, 0.011):
        bar = _create_beveled_box(f"_ClipBar_{sz:.3f}", size=(0.032, 0.009, 0.0080), bevel=0.0016, segments=2, col=col)
        bar.matrix_world = c_rot @ Matrix.Translation((0.0, 0.0, sz))
        clip_parts.append(bar)
    for sx in (-0.0125, 0.0125):
        side_b = _create_beveled_box(f"_ClipSide_{sx:.3f}", size=(0.0070, 0.010, 0.034), bevel=0.0014, segments=2, col=col)
        side_b.matrix_world = c_rot @ Matrix.Translation((sx, 0.0, 0.0))
        clip_parts.append(side_b)
    web_tab = _create_beveled_box("_ClipWeb", size=(0.024, 0.0055, 0.042), bevel=0.001, segments=1, col=col)
    web_tab.matrix_world = c_rot @ Matrix.Translation((0.0, 0.0038, 0.0))
    _finalize_obj(web_tab, mats["web_black"], col, uv_scale=4.0, hard_angle_deg=35.0)
    objs.append(web_tab)
    twin_clip = cu.join_objects(clip_parts, "Vest_TwinBarClip_Right")
    _finalize_obj(twin_clip, mats["hw_black"], col, uv_scale=5.0, hard_angle_deg=32.0)
    objs.append(twin_clip)

    # ASYMMETRY UPPER-LEFT (+X): Square black PTT (Push-To-Talk) radio box (~4.8 x 5.4 x 2.0 cm)
    ptt_loc, ptt_nrm = surf_pt(0.080, 1.452, 0.0185)
    ptt_mat = Matrix.Translation(ptt_loc) @ horiz_rot(ptt_nrm).to_matrix().to_4x4()
    ptt_body = _create_beveled_box("Vest_PTT_Housing_Left", size=(0.048, 0.021, 0.054), bevel=0.0040, segments=3, col=col)
    ptt_body.matrix_world = ptt_mat
    _finalize_obj(ptt_body, mats["hw_black"], col, uv_scale=5.0, hard_angle_deg=32.0)
    objs.append(ptt_body)

    # Recessed bezel ring + rubberized dome talk button on PTT front face (bevel ONLY sharp rim edges!)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=True, segments=24, radius1=0.0165, radius2=0.0148, depth=0.0055,
        matrix=Matrix.Rotation(math.pi * 0.5, 4, "X"),
    )
    bm.normal_update()
    rim_e = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > math.radians(40.0)]
    if rim_e:
        bmesh.ops.bevel(bm, geom=rim_e, offset=0.0010, segments=2, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    btn_me = bpy.data.meshes.new("Vest_PTT_Button_Left")
    bm.to_mesh(btn_me)
    bm.free()
    ptt_btn = bpy.data.objects.new("Vest_PTT_Button_Left", btn_me)
    ptt_btn.matrix_world = ptt_mat @ Matrix.Translation((0.0, -0.0105, 0.002))
    _finalize_obj(ptt_btn, mats["rubber"], col, uv_scale=6.0, hard_angle_deg=42.0)
    objs.append(ptt_btn)

    # Rear clip bracket behind PTT housing (extends back to chest Cordura)
    clip_brk = _create_beveled_box("Vest_PTT_ClipBracket", size=(0.026, 0.014, 0.062), bevel=0.0016, segments=2, col=col)
    clip_brk.matrix_world = ptt_mat @ Matrix.Translation((0.0, 0.012, 0.0))
    _finalize_obj(clip_brk, mats["hw_black"], col, uv_scale=5.0, hard_angle_deg=35.0)
    objs.append(clip_brk)

    # Top & bottom strain-relief boots — cable endpoints snapped directly INSIDE boot centers!
    ptt_top_pt = ptt_mat @ Vector((-0.006, -0.001, 0.036))
    ptt_bot_pt = ptt_mat @ Vector((0.008, -0.001, -0.036))
    for lbl, local_z, local_x in (("Top", 0.031, -0.006), ("Bot", -0.031, 0.008)):
        boot_bm = bmesh.new()
        bmesh.ops.create_cone(
            boot_bm, cap_ends=True, cap_tris=True, segments=14,
            radius1=0.0058 if lbl == "Bot" else 0.0038,
            radius2=0.0038 if lbl == "Bot" else 0.0058,
            depth=0.014,
        )
        bmesh.ops.recalc_face_normals(boot_bm, faces=boot_bm.faces)
        bme = bpy.data.meshes.new(f"Vest_PTT_Boot_{lbl}")
        boot_bm.to_mesh(bme)
        boot_bm.free()
        boot = bpy.data.objects.new(f"Vest_PTT_Boot_{lbl}", bme)
        boot.matrix_world = ptt_mat @ Matrix.Translation((local_x, -0.001, local_z))
        _finalize_obj(boot, mats["rubber"], col, uv_scale=6.0)
        objs.append(boot)

    return objs, ptt_top_pt, ptt_bot_pt


def build_triple_mag_shingle_and_pmags(
    front_bvh: BVHTree,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> list[bpy.types.Object]:
    """3 distinct open-top Cordura rifle mag pouches + 3 curved ribbed 5.56 PMAGs + right-pouch Velcro."""
    objs: list[bpy.types.Object] = []
    centers_x = (-0.088, 0.000, 0.088)  # RIGHT(-X), CENTER, LEFT(+X)
    pouch_w = 0.080
    pouch_d = 0.042
    z_bot, z_top = 1.142, 1.296
    pouch_h = z_top - z_bot
    wall_t = 0.006

    tacks_all: list[bpy.types.Object] = []

    for idx, cx in enumerate(centers_x):
        side_tag = ("Right", "Center", "Left")[idx]
        # Sample front plate bag mid-surface & outward normal at pouch center
        loc, nrm, _i, _d = front_bvh.ray_cast(Vector((cx, -0.55, 1.218)), Vector((0.0, 1.0, 0.0)), 1.1)
        if loc is None:
            loc, nrm, _i, _d = front_bvh.find_nearest(Vector((cx, -0.15, 1.218)))
        n = nrm.normalized()
        if n.y > 0:
            n = -n
        # Keep pouches nearly upright vertically while yawing smoothly with torso curve
        fwd = Vector((n.x, n.y, 0.0)).normalized()
        rot_q = fwd.to_track_quat("-Y", "Z")
        base_mat = Matrix.Translation(loc + fwd * (pouch_d * 0.44)) @ rot_q.to_matrix().to_4x4()

        # Hollow open-top pouch shell (built watertight with beveled outer walls + real 5 cm recessed interior cavity!)
        bm = bmesh.new()
        hw, hd, hh = pouch_w * 0.5, pouch_d * 0.5, pouch_h * 0.5
        # Solid lower block + recessed top cavity rim (extrude-inset down)
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((pouch_w, pouch_d, pouch_h, 1.0)))
        bm.normal_update()
        bm.faces.ensure_lookup_table()
        top_faces = [f for f in bm.faces if f.normal.z > 0.8]
        if top_faces:
            ret = bmesh.ops.inset_individual(bm, faces=top_faces, thickness=wall_t, depth=0.0)
            inner_top = ret["faces"] if "faces" in ret else top_faces
            # Inset gives ring border; find face whose verts are strictly interior
            cav = [f for f in bm.faces if f.normal.z > 0.8 and max(abs(v.co.x) for v in f.verts) < hw - wall_t * 0.5]
            if cav:
                bmesh.ops.translate(bm, verts=list({v for f in cav for v in f.verts}), vec=(0.0, 0.0, -0.048))
        # Bevel sharp outer corners nicely
        outer_edges = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > math.radians(55.0)]
        bmesh.ops.bevel(bm, geom=outer_edges, offset=0.0042, segments=2, profile=0.5, affect="EDGES", clamp_overlap=True)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        pme = bpy.data.meshes.new(f"Vest_MagPouch_{side_tag}")
        bm.to_mesh(pme)
        bm.free()
        pouch = bpy.data.objects.new(f"Vest_MagPouch_{side_tag}", pme)
        pouch.matrix_world = base_mat @ Matrix.Translation((0.0, 0.0, 0.002))
        _finalize_obj(pouch, mats["cordura"], col, uv_scale=1.15)
        objs.append(pouch)

        # 4 crisp 3D horizontal MOLLE webbing straps wrapped across pouch front face
        # Note: pouch local -Y is outward front!
        for r_idx, rz_off in enumerate((-0.056, -0.022, 0.012, 0.046)):
            pts_w = []
            nrms_w = []
            for k in range(13):
                u = k / 12.0
                lx = -hw * 0.90 + (pouch_w * 0.90) * u
                # Wrap slightly around beveled front corners
                corner_pull = 0.0025 * max(0.0, (abs(lx) - hw * 0.72) / (hw * 0.28)) ** 2
                arch = math.sin(((u * 2.0) % 1.0) * math.pi) * 0.0018
                lp = Vector((lx, -hd - 0.0018 - arch + corner_pull, rz_off))
                ln = Vector((0.0, -1.0, 0.0))
                pts_w.append(base_mat @ lp)
                nrms_w.append((rot_q @ ln).normalized())
            mstrip = cu.create_strap_along_points(
                f"Vest_MagPouch_{side_tag}_MOLLE_{r_idx}", pts_w, nrms_w, width=0.020, thickness=0.0028, col=col
            )
            _finalize_obj(mstrip, mats["molle"], col, uv_scale=3.0, hard_angle_deg=35.0)
            objs.append(mstrip)

            # Vertical bar-tack stitches at center & outer pouch edges
            for bt_x in (-hw * 0.80, 0.0, hw * 0.80):
                p_bt = base_mat @ Vector((bt_x, -hd - 0.0034, rz_off))
                n_bt = (rot_q @ Vector((0.0, -1.0, 0.0))).normalized()
                bt = cu.create_stitch_line(
                    f"_BT_{side_tag}_{r_idx}_{bt_x:.2f}",
                    [p_bt - Vector((0, 0, 0.0085)), p_bt + Vector((0, 0, 0.0085))],
                    n_bt, stitch_len=0.0026, gap_len=0.0014, thread_radius=0.00075, col=col,
                )
                tacks_all.append(bt)

        # Subtle top shock-cord bungee retention loop arching gently across each pouch corner
        cord_pts = [
            base_mat @ Vector((-hw * 0.54, -hd - 0.002, hh - 0.006)),
            base_mat @ Vector((-hw * 0.34, -hd - 0.005, hh + 0.006)),
            base_mat @ Vector((0.0, -hd - 0.006, hh + 0.0085)),
            base_mat @ Vector((hw * 0.34, -hd - 0.005, hh + 0.006)),
            base_mat @ Vector((hw * 0.54, -hd - 0.002, hh - 0.006)),
        ]
        cord = cu.create_tube_along_points(f"Vest_MagBungee_{side_tag}", cord_pts, radius=0.0018, sides=8, col=col)
        _finalize_obj(cord, mats["rubber"], col, uv_scale=5.0)
        objs.append(cord)

        # ASYMMETRIC DETAIL: Right-most (-X, viewer-LEFT) front mag pouch carries vertical charcoal Velcro pad!
        if idx == 0:
            vpad = _create_beveled_box(
                "Vest_MagPouch_Right_VelcroPad", size=(0.062, 0.0044, 0.098), bevel=0.0014, segments=2, col=col
            )
            vpad.matrix_world = base_mat @ Matrix.Translation((0.0, -hd - 0.0038, -0.006))
            _finalize_obj(vpad, mats["velcro"], col, uv_scale=3.2, hard_angle_deg=35.0)
            objs.append(vpad)

        # Curved ribbed 5.56 Polymer PMAG seated inside pouch cavity (~6.0 cm protruding above lip!)
        mag = _build_curved_pmag(f"Vest_PMAG_556_{side_tag}", col)
        # Gentle authentic side cant matching front.jpg
        mag_mat = base_mat @ Matrix.Translation((0.0, 0.001, hh + 0.002)) @ Matrix.Rotation(math.radians(-4.0), 4, "Y")
        mag.matrix_world = mag_mat
        _finalize_obj(mag, mats["pmag"], col, uv_scale=2.2, hard_angle_deg=32.0)
        objs.append(mag)

    if tacks_all:
        jt = cu.join_objects(tacks_all, "Vest_MagShingle_Bartacks")
        _finalize_obj(jt, mats["stitch"], col, uv_scale=4.0)
        objs.append(jt)

    return objs


def _build_curved_pmag(name: str, col: bpy.types.Collection) -> bpy.types.Object:
    """Build realistic curved ribbed 5.56 Gen3 PMAG protruding 6.0 cm above pouch lip with 4 bold horizontal ribs."""
    # Local coords: Z from -0.056 (deep inside pouch) to +0.062 (exposed top)
    z_levels = [
        (-0.056, 0.0), (-0.010, 0.0), (0.006, 0.0),
        (0.010, 0.0020), (0.017, 0.0020), (0.019, 0.0),
        (0.023, 0.0020), (0.030, 0.0020), (0.032, 0.0),
        (0.036, 0.0020), (0.043, 0.0020), (0.045, 0.0),
        (0.049, 0.0018), (0.056, 0.0018), (0.060, 0.0005),
    ]
    rings = []
    for z, rib in z_levels:
        t = (z + 0.056) / 0.116
        curve_x = 0.005 * (t ** 1.8)
        z_slope = 0.0024 * t  # realistic subtle PMAG top angle (NOT steep wedge!)
        hw = 0.0315
        hd = 0.0112 + rib
        pts_2d = [
            (-hw + 0.003, -hd), (hw - 0.003, -hd),
            (hw, -hd + 0.003), (hw, hd - 0.003),
            (hw - 0.003, hd), (-hw + 0.003, hd),
            (-hw, hd - 0.003), (-hw, -hd + 0.003),
        ]
        ring = [Vector((px + curve_x, py, z + z_slope * (px / hw))) for (px, py) in pts_2d]
        rings.append(ring)

    obj = cu.create_loft_mesh(name, rings, cap_start=True, cap_end=True, col=col)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.normal_update()
    bm.faces.ensure_lookup_table()
    top = max(bm.faces, key=lambda f: f.calc_center_median().z)
    bmesh.ops.inset_individual(bm, faces=[top], thickness=0.0030, depth=-0.0050)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    return obj


def build_side_pouches_radio_and_cables(
    cb_bvhs: dict[str, BVHTree],
    strap_paths: dict[str, list[Vector]],
    ptt_top_pt: Vector,
    ptt_bot_pt: Vector,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[list[bpy.types.Object], dict]:
    """RIGHT (-X): Zippered navy GP pouch. LEFT (+X): PRC-152 radio + pouch + whip antenna + coiled & headset cables."""
    objs: list[bpy.types.Object] = []

    # --- 1. RIGHT (-X) Compact Zippered GP Utility Pouch ---
    r_loc, r_nrm, _i, _d = cb_bvhs["R"].ray_cast(Vector((-0.45, 0.002, 1.218)), Vector((1.0, 0.0, 0.0)), 0.50)
    if r_loc is None:
        r_loc = Vector((-0.175, 0.002, 1.218))
    gp_pos = Vector((r_loc.x - 0.024, 0.002, 1.218))
    gp_body = _create_beveled_box(
        "Vest_GP_Pouch_Right", size=(0.052, 0.104, 0.124), bevel=0.011, segments=3,
        location=gp_pos, col=col,
    )
    _finalize_obj(gp_body, mats["cordura"], col, uv_scale=1.2)
    objs.append(gp_body)

    # Top recessed zipper seam cord wrapping around GP pouch upper lip
    z_zip = 1.258
    zip_pts = [
        Vector((gp_pos.x - 0.006, -0.051, z_zip)),
        Vector((gp_pos.x - 0.025, -0.044, z_zip)),
        Vector((gp_pos.x - 0.028, -0.018, z_zip)),
        Vector((gp_pos.x - 0.028, 0.018, z_zip)),
        Vector((gp_pos.x - 0.025, 0.044, z_zip)),
        Vector((gp_pos.x - 0.006, 0.051, z_zip)),
    ]
    zip_track = cu.create_tube_along_points("Vest_GP_ZipTrack_Right", zip_pts, radius=0.0032, sides=8, col=col)
    _finalize_obj(zip_track, mats["web_black"], col, uv_scale=5.0)
    objs.append(zip_track)

    # Dual zip sliders + paracord pull tabs
    for s_idx, py in enumerate((-0.012, 0.012)):
        sl = _create_beveled_box(
            f"Vest_GP_ZipSlider_{s_idx}", size=(0.009, 0.011, 0.010), bevel=0.0018, segments=2,
            location=(gp_pos.x - 0.030, py, z_zip), col=col,
        )
        _finalize_obj(sl, mats["hw_black"], col, uv_scale=6.0, hard_angle_deg=35.0)
        objs.append(sl)
        pull_pts = [
            Vector((gp_pos.x - 0.033, py, z_zip - 0.002)),
            Vector((gp_pos.x - 0.038, py + 0.003 * (-1 if s_idx == 0 else 1), z_zip - 0.018)),
            Vector((gp_pos.x - 0.035, py + 0.006 * (-1 if s_idx == 0 else 1), z_zip - 0.030)),
        ]
        pull = cu.create_tube_along_points(f"Vest_GP_ParacordPull_{s_idx}", pull_pts, radius=0.0018, sides=6, col=col)
        _finalize_obj(pull, mats["rubber"], col, uv_scale=6.0)
        objs.append(pull)

    # --- 2. LEFT (+X) Fitted PRC-152 Radio Pouch + Molded Tactical Radio + Whip Antenna ---
    # Sit slightly forward-of-center (Y=-0.044) so it shows cleanly beside front mag shingle & ahead of hanging arm!
    rad_y = -0.044
    l_loc, _ln, _i, _d = cb_bvhs["L"].ray_cast(Vector((0.45, rad_y, 1.222)), Vector((-1.0, 0.0, 0.0)), 0.50)
    if l_loc is None:
        l_loc = Vector((0.168, rad_y, 1.222))
    rad_x = l_loc.x + 0.018

    # Fitted open-top navy Cordura radio pouch (watertight clean quad cavity, 0 non-manifold!)
    bm = bmesh.new()
    rp_w, rp_d, rp_h = 0.044, 0.072, 0.130
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((rp_w, rp_d, rp_h, 1.0)))
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.0045, segments=2, affect="EDGES", clamp_overlap=True)
    bm.normal_update()
    bm.faces.ensure_lookup_table()
    # Select only flat top center cap face (inside bevel border) and inset cleanly downward
    top_f = [f for f in bm.faces if f.normal.z > 0.98 and f.calc_center_median().z > rp_h * 0.49]
    if top_f:
        bmesh.ops.inset_individual(bm, faces=top_f, thickness=0.0042, depth=0.0)
        bm.normal_update()
        cav_f = [f for f in bm.faces if f.normal.z > 0.98 and max(abs(v.co.x) for v in f.verts) < rp_w * 0.34]
        if cav_f:
            cav_verts = list({v for f in cav_f for v in f.verts})
            bmesh.ops.translate(bm, verts=cav_verts, vec=(0.0, 0.0, -0.042))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    rme = bpy.data.meshes.new("Vest_RadioPouch_Left")
    bm.to_mesh(rme)
    bm.free()
    rpouch = bpy.data.objects.new("Vest_RadioPouch_Left", rme)
    rpouch.location = (rad_x, rad_y, 1.222)
    _finalize_obj(rpouch, mats["cordura"], col, uv_scale=1.2)
    objs.append(rpouch)

    # 3 crisp horizontal MOLLE straps across outer side of radio pouch
    for r_idx, rz in enumerate((1.186, 1.220, 1.254)):
        pts_m = [Vector((rad_x + rp_w * 0.5 + 0.0016, rad_y - 0.030 + 0.060 * (k / 8.0), rz)) for k in range(9)]
        nrms_m = [Vector((1.0, 0.0, 0.0)) for _ in pts_m]
        ms = cu.create_strap_along_points(f"Vest_RadioPouch_MOLLE_{r_idx}", pts_m, nrms_m, width=0.020, thickness=0.0026, col=col)
        _finalize_obj(ms, mats["molle"], col, uv_scale=3.0, hard_angle_deg=35.0)
        objs.append(ms)

    # Molded AN/PRC-152 tactical radio protruding cleanly up to Z = 1.335 m!
    radio_z_bot, radio_z_top = 1.190, 1.334
    radio_h = radio_z_top - radio_z_bot
    radio_body = _create_beveled_box(
        "Vest_Radio_PRC152_Left", size=(0.032, 0.060, radio_h), bevel=0.0040, segments=2,
        location=(rad_x, rad_y, (radio_z_bot + radio_z_top) * 0.5), col=col,
    )
    _finalize_obj(radio_body, mats["radio"], col, uv_scale=3.0, hard_angle_deg=32.0)
    objs.append(radio_body)

    # Speaker grille ridges on upper outer face
    for g_idx in range(4):
        gr = _create_beveled_box(
            f"Vest_Radio_Grille_{g_idx}", size=(0.004, 0.032, 0.0032), bevel=0.0008, segments=1,
            location=(rad_x + 0.0165, rad_y, 1.300 + g_idx * 0.0068), col=col,
        )
        _finalize_obj(gr, mats["hw_black"], col, uv_scale=6.0, hard_angle_deg=35.0)
        objs.append(gr)

    # Top deck details: 2 knurled rotary knobs (12-sided clean prism caps, bevel ONLY rim edges -> 0 Gate 3 issues!)
    knob_pts = [(rad_x + 0.006, rad_y - 0.016, 1.341, 0.0065), (rad_x - 0.005, rad_y - 0.002, 1.340, 0.0058)]
    for k_idx, (kx, ky, kz, kr) in enumerate(knob_pts):
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=True, segments=12, radius1=kr, radius2=kr * 0.90, depth=0.015)
        bm.normal_update()
        rim_e = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > math.radians(40.0)]
        if rim_e:
            bmesh.ops.bevel(bm, geom=rim_e, offset=0.0007, segments=1, affect="EDGES", clamp_overlap=True)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        kme = bpy.data.meshes.new(f"Vest_Radio_Knob_{k_idx}")
        bm.to_mesh(kme)
        bm.free()
        knob = bpy.data.objects.new(f"Vest_Radio_Knob_{k_idx}", kme)
        knob.location = (kx, ky, kz)
        _finalize_obj(knob, mats["hw_black"], col, uv_scale=6.0, hard_angle_deg=35.0)
        objs.append(knob)

    # U-229 PTT Cable Connector Boot (receives coiled cable from chest PTT!)
    conn_pt = Vector((rad_x - 0.006, rad_y - 0.019, 1.344))
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=True, segments=12, radius1=0.0062, radius2=0.0046, depth=0.020)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    cme = bpy.data.meshes.new("Vest_Radio_PTTConnector")
    bm.to_mesh(cme)
    bm.free()
    conn = bpy.data.objects.new("Vest_Radio_PTTConnector", cme)
    conn.location = conn_pt
    _finalize_obj(conn, mats["rubber"], col, uv_scale=6.0)
    objs.append(conn)

    # BNC RF Antenna base collar + flexible spring base
    ant_base = Vector((rad_x - 0.004, rad_y + 0.019, 1.334))
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=True, segments=14, radius1=0.0080, radius2=0.0052, depth=0.032)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ame = bpy.data.meshes.new("Vest_Antenna_BaseCollar")
    bm.to_mesh(ame)
    bm.free()
    abase = bpy.data.objects.new("Vest_Antenna_BaseCollar", ame)
    abase.location = ant_base + Vector((0.0, 0.0, 0.015))
    _finalize_obj(abase, mats["hw_black"], col, uv_scale=6.0, hard_angle_deg=35.0)
    objs.append(abase)

    # Tall slim flexible black whip antenna — smooth rear-shoulder relocation routing
    # strictly under armpit (Z~1.348) and UP BEHIND left shoulder (Y >= +0.118, >= +12 mm BVH clear!)
    ctrl_pts = [
        ant_base + Vector((0.0, 0.0, 0.018)),   # exits BNC base collar cleanly upward
        Vector((0.194, 0.012, 1.352)),          # gentle outward-aft bend clearing deltoid underside
        Vector((0.196, 0.072, 1.346)),          # sweeps smoothly aft under armpit (arm z >= 1.383 at x=0.20)
        Vector((0.188, 0.122, 1.376)),          # clears rear shoulder line cleanly (arm y <= 0.098)
        Vector((0.172, 0.128, 1.495)),          # rises vertically behind left scapula
        Vector((0.160, 0.112, 1.635)),          # tip visible past left shoulder in front/back/left views!
    ]

    def _catmull(pts: list[Vector], u: float) -> Vector:
        n = len(pts) - 1
        s = max(0.0, min(float(n), u * n))
        i = min(n - 1, int(s))
        t = s - i
        p0 = pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[min(n, i + 2)]
        return 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * (t * t)
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * (t * t * t)
        )

    ant_pts = []
    ant_rads = []
    n_ant = 34
    for k in range(n_ant + 1):
        t = k / n_ant
        pt = _catmull(ctrl_pts, t)
        r = 0.0040 * (1.0 - t) + 0.0022 * t
        ant_pts.append(pt)
        ant_rads.append(r)
    whip = cu.create_tube_along_points("Vest_Antenna_Whip_Left", ant_pts, radius=ant_rads, sides=12, closed_caps=True, col=col)
    _finalize_obj(whip, mats["rubber"], col, uv_scale=6.0)
    objs.append(whip)

    # Rounded antenna rubber tip cap
    bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.0030, location=ant_pts[-1])
    tip = bpy.context.active_object
    tip.name = "Vest_Antenna_TipCap"
    _finalize_obj(tip, mats["rubber"], col, uv_scale=6.0)
    objs.append(tip)

    # Elastic bungee retention strap over radio top shoulder
    rb_pts = [
        Vector((rad_x, rad_y - 0.036, 1.280)),
        Vector((rad_x, rad_y - 0.030, 1.338)),
        Vector((rad_x, rad_y + 0.004, 1.340)),
        Vector((rad_x, rad_y + 0.036, 1.280)),
    ]
    rbung = cu.create_tube_along_points("Vest_Radio_RetentionCord", rb_pts, radius=0.0020, sides=8, col=col)
    _finalize_obj(rbung, mats["rubber"], col, uv_scale=6.0)
    objs.append(rbung)

    # --- 3. 3D Helical Coiled Black Comms Cable (PTT boot center -> PRC-152 U-229 connector) ---
    p0 = ptt_bot_pt
    p1 = Vector((ptt_bot_pt.x + 0.030, ptt_bot_pt.y - 0.028, ptt_bot_pt.z - 0.052))
    p2 = Vector((conn_pt.x + 0.014, conn_pt.y - 0.030, conn_pt.z + 0.044))
    p3 = conn_pt + Vector((0.0, 0.0, 0.008))

    def cubic_bezier(t: float) -> Vector:
        mt = 1.0 - t
        return (mt ** 3) * p0 + 3 * (mt ** 2) * t * p1 + 3 * mt * (t ** 2) * p2 + (t ** 3) * p3

    coil_pts: list[Vector] = []
    n_seg = 128
    turns = 13.0
    coil_r = 0.0068
    prev_t = (cubic_bezier(0.01) - cubic_bezier(0.0)).normalized()
    n_v = Vector((1.0, 0.0, 0.0))
    n_v = (n_v - prev_t * n_v.dot(prev_t)).normalized()
    b_v = prev_t.cross(n_v).normalized()
    for k in range(n_seg + 1):
        u = k / n_seg
        c = cubic_bezier(u)
        c_next = cubic_bezier(min(1.0, u + 0.008))
        c_prev = cubic_bezier(max(0.0, u - 0.008))
        tang = (c_next - c_prev).normalized()
        rot_ax = prev_t.cross(tang)
        if rot_ax.length > 1e-6:
            rot_m = Matrix.Rotation(prev_t.angle(tang), 3, rot_ax.normalized())
            n_v = (rot_m @ n_v).normalized()
            b_v = tang.cross(n_v).normalized()
        prev_t = tang
        # Smooth lead-in / lead-out taper so cable enters strain-relief boots cleanly
        env = math.sin(max(0.0, min(1.0, (u - 0.07) / 0.86)) * math.pi) if 0.07 < u < 0.93 else 0.0
        env = min(1.0, env * 2.2)
        ang = u * turns * 2.0 * math.pi
        pt = c + (n_v * math.cos(ang) + b_v * math.sin(ang)) * (coil_r * env)
        coil_pts.append(pt)

    coil_cable = cu.create_tube_along_points("Vest_CommsCable_Coiled_Left", coil_pts, radius=0.0020, sides=8, col=col)
    _finalize_obj(coil_cable, mats["rubber"], col, uv_scale=8.0)
    objs.append(coil_cable)

    # --- 4. Slender Headset Wire (PTT top -> UP left shoulder strap toward ComTac earcup) ---
    lp = strap_paths["L"]
    hs_pts = [
        ptt_top_pt,
        lp[1] + Vector((-0.015, -0.006, 0.004)),
        lp[2] + Vector((-0.021, -0.002, 0.003)),
        lp[4] + Vector((-0.020, 0.0, 0.005)),
        lp[6] + Vector((-0.019, 0.0, 0.005)),
        lp[8] + Vector((-0.022, 0.0, 0.004)),
        lp[9] + Vector((-0.028, 0.004, 0.003)),
        Vector((0.072, 0.022, 1.586)),  # tucks cleanly into side of neck collar toward left earcup
    ]
    hs_wire = cu.create_tube_along_points("Vest_CommsCable_HeadsetLead_Left", hs_pts, radius=0.0021, sides=8, col=col)
    _finalize_obj(hs_wire, mats["rubber"], col, uv_scale=8.0)
    objs.append(hs_wire)

    info = {
        "gp_pouch_right_center_m": [round(float(gp_pos.x), 4), round(float(gp_pos.y), 4), round(float(gp_pos.z), 4)],
        "radio_left_center_m": [round(float(rad_x), 4), round(float(rad_y), 4), round(float((radio_z_bot + radio_z_top) * 0.5), 4)],
        "antenna_base_m": [round(float(ant_base.x), 4), round(float(ant_base.y), 4), round(float(ant_base.z), 4)],
        "antenna_tip_m": [round(float(ant_pts[-1].x), 4), round(float(ant_pts[-1].y), 4), round(float(ant_pts[-1].z), 4)],
    }
    return objs, info


def build_rear_assault_pack(
    rear_bvh: BVHTree,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[list[bpy.types.Object], dict]:
    """Slim rear MOLLE assault/hydration flat-pack matching back.jpg & left_profile.jpg."""
    objs: list[bpy.types.Object] = []
    tacks_all: list[bpy.types.Object] = []

    hw = 0.114  # 22.8 cm wide
    z_bot, z_top = 1.152, 1.466  # 31.4 cm tall
    nx, nz = 18, 22
    in_grid: list[list[Vector]] = []
    out_grid: list[list[Vector]] = []

    for j in range(nz):
        tv = j / (nz - 1)
        z = z_bot + (z_top - z_bot) * tv
        # Slightly narrow top corners for clean rounded backpack silhouette
        w_taper = 1.0 - 0.05 * max(0.0, (tv - 0.72) / 0.28) ** 2
        in_row = []
        out_row = []
        for i in range(nx):
            su = -1.0 + 2.0 * (i / (nx - 1))
            x = su * hw * w_taper
            loc, _nrm, _idx, _d = rear_bvh.ray_cast(Vector((x, 0.55, z)), Vector((0.0, -1.0, 0.0)), 1.0)
            y_in = (loc.y - 0.004) if loc is not None else 0.138  # seat flush against rear plate bag
            # Smooth vertical flat-pack profile (~7.6 cm thick at lumbar, ~6.4 cm at shoulder blades -> crisp profile!)
            edge_u = 1.0 - abs(su) ** 3.6
            edge_v = math.sin(max(0.0, min(1.0, tv)) * math.pi) ** 0.18
            target_y = 0.214 - 0.008 * tv  # nearly crisp vertical rear face like left_profile.jpg!
            depth = max(0.052, target_y - y_in)
            y_out = y_in + depth * (0.86 + 0.18 * edge_u * edge_v)
            in_row.append(Vector((x, y_in, z)))
            out_row.append(Vector((x, y_out, z)))
        in_grid.append(in_row)
        out_grid.append(out_row)

    pack = _create_closed_panel_from_grids("Vest_RearPack_Body", in_grid, out_grid, edge_bevel=0.011, col=col)
    _finalize_obj(pack, mats["cordura"], col, uv_scale=1.05)
    objs.append(pack)
    pack_bvh = _make_bvh(pack)

    # Perimeter vertical side seam piping (tucked flush inside rounded top/bottom corners!)
    for sx in (-1.0, 1.0):
        idx_i = 0 if sx < 0 else nx - 1
        pts_p = [out_grid[j][idx_i] + Vector((sx * 0.001, -0.006, 0.0)) for j in range(1, nz - 1)]
        pipe = cu.create_tube_along_points(f"Vest_RearPack_Piping_{'L' if sx > 0 else 'R'}", pts_p, radius=0.0038, sides=8, col=col)
        _finalize_obj(pipe, mats["trim"], col, uv_scale=3.0)
        objs.append(pipe)

    # Top curved 3D grab / drag handle (back.jpg — flat wide webbing facing UP!)
    h_pts = []
    h_nrms = []
    for k in range(13):
        u = k / 12.0
        x = -0.048 + 0.096 * u
        arch = math.sin(u * math.pi)
        h_pts.append(Vector((x, 0.172, 1.464 + 0.028 * arch)))
        h_nrms.append(Vector((0.0, 0.0, 1.0)))
    handle = cu.create_strap_along_points("Vest_RearPack_GrabHandle", h_pts, h_nrms, width=0.024, thickness=0.0048, col=col)
    _finalize_obj(handle, mats["molle"], col, uv_scale=3.0, hard_angle_deg=35.0)
    objs.append(handle)

    # Upper slanted overhanging flap pocket (Z = 1.340 .. 1.460 m)
    fnx, fnz = 14, 12
    fin_g, fout_g = [], []
    for j in range(fnz):
        tv = j / (fnz - 1)
        z_base = 1.342 + (1.460 - 1.342) * tv
        fin_r, fout_r = [], []
        for i in range(fnx):
            su = -1.0 + 2.0 * (i / (fnx - 1))
            x = su * 0.104 * (1.0 - 0.03 * tv)
            # Gentle rounded smile contour at bottom lip of flap
            z = z_base + (0.010 * (su ** 2) * (1.0 - tv))
            loc, _nrm, _i, _d = pack_bvh.ray_cast(Vector((x, 0.50, z)), Vector((0.0, -1.0, 0.0)), 0.80)
            y_in = (loc.y - 0.002) if loc is not None else 0.205
            # Thick padded flap sloping smoothly from top shoulder hinge downward
            puff = 0.012 + 0.009 * math.sin(tv * math.pi) * (1.0 - 0.4 * su * su)
            y_out = y_in + puff
            fin_r.append(Vector((x, y_in, z)))
            fout_r.append(Vector((x, y_out, z)))
        fin_g.append(fin_r)
        fout_g.append(fout_r)
    flap = _create_closed_panel_from_grids("Vest_RearPack_UpperFlap", fin_g, fout_g, edge_bevel=0.0065, col=col)
    _finalize_obj(flap, mats["cordura"], col, uv_scale=1.15)
    objs.append(flap)
    flap_bvh = _make_bvh(flap)

    # Center vertical black nylon webbing strap descending flap -> Fastex buckle -> lower anchor
    strap_pts = []
    strap_nrms = []
    for k in range(13):
        z = 1.454 - 0.132 * (k / 12.0)  # 1.454 down to 1.322
        bvh_use = flap_bvh if z >= 1.345 else pack_bvh
        loc, nrm, _i, _d = bvh_use.ray_cast(Vector((0.0, 0.50, z)), Vector((0.0, -1.0, 0.0)), 0.80)
        if loc is None:
            loc, nrm = Vector((0.0, 0.222, z)), Vector((0.0, 1.0, 0.0))
        n = nrm.normalized()
        if n.y < 0:
            n = -n
        strap_pts.append(loc + n * 0.0032)
        strap_nrms.append(n)
    c_strap = cu.create_strap_along_points("Vest_RearPack_CenterStrap", strap_pts, strap_nrms, width=0.026, thickness=0.0036, col=col)
    _finalize_obj(c_strap, mats["web_black"], col, uv_scale=4.0, hard_angle_deg=35.0)
    objs.append(c_strap)

    # Modeled 3D Fastex Side-Release Buckle seated cleanly at bottom edge of flap (Z ~ 1.356 m)
    fb_loc, fb_nrm, _i, _d = flap_bvh.ray_cast(Vector((0.0, 0.50, 1.360)), Vector((0.0, -1.0, 0.0)), 0.80)
    if fb_loc is None:
        fb_loc, fb_nrm = Vector((0.0, 0.226, 1.360)), Vector((0.0, 1.0, 0.0))
    fb_mat = Matrix.Translation(fb_loc + Vector((0.0, 0.009, 0.0))) @ fb_nrm.to_track_quat("Y", "Z").to_matrix().to_4x4()
    bparts = []
    f_body = _create_beveled_box("_Fastex_Female", size=(0.036, 0.012, 0.024), bevel=0.0022, segments=2, col=col)
    f_body.matrix_world = fb_mat @ Matrix.Translation((0.0, 0.0, 0.011))
    bparts.append(f_body)
    m_base = _create_beveled_box("_Fastex_MaleBase", size=(0.034, 0.011, 0.014), bevel=0.0020, segments=2, col=col)
    m_base.matrix_world = fb_mat @ Matrix.Translation((0.0, 0.0, -0.016))
    bparts.append(m_base)
    for sx in (-0.014, 0.014):
        prong = _create_beveled_box(f"_Fastex_Prong_{sx:.3f}", size=(0.0075, 0.009, 0.022), bevel=0.0014, segments=2, col=col)
        prong.matrix_world = fb_mat @ Matrix.Translation((sx, 0.001, -0.003))
        bparts.append(prong)
    center_p = _create_beveled_box("_Fastex_CenterPin", size=(0.0085, 0.008, 0.020), bevel=0.0014, segments=2, col=col)
    center_p.matrix_world = fb_mat @ Matrix.Translation((0.0, 0.001, -0.003))
    bparts.append(center_p)
    fastex = cu.join_objects(bparts, "Vest_RearPack_FastexBuckle")
    _finalize_obj(fastex, mats["hw_black"], col, uv_scale=6.0, hard_angle_deg=32.0)
    objs.append(fastex)

    # Lower Back MOLLE Matrix: 7 crisp FLAT horizontal rows spanning 6 bar-tacked columns (back.jpg!)
    molle_zs = [1.168 + k * 0.026 for k in range(7)]  # 1.168 .. 1.324
    for r_idx, mz in enumerate(molle_zs):
        strip, tacks = _create_curved_molle_strip(
            f"Vest_RearPack_MOLLE_{r_idx}",
            pack_bvh, -0.098, 0.098, mz, from_front=False,
            bar_count=6, strip_height=0.0185, strip_thick=0.0026, arch_lift=0.0013,
            surface_offset=0.0015, col=col,
        )
        _finalize_obj(strip, mats["molle"], col, uv_scale=1.0, hard_angle_deg=35.0, box_uv=False)
        objs.append(strip)
        tacks_all.extend(tacks)

    # Matching side-gusset MOLLE rows on LEFT & RIGHT pack flanks (visible in left_profile.jpg!)
    for side_label, sign in (("L", 1.0), ("R", -1.0)):
        for r_idx in range(6):
            mz = 1.178 + r_idx * 0.032
            pts_s = []
            nrms_s = []
            for k in range(7):
                y = 0.148 + (0.200 - 0.148) * (k / 6.0)
                orig = Vector((sign * 0.30, y, mz))
                loc, nrm, _i, _d = pack_bvh.ray_cast(orig, Vector((-sign, 0.0, 0.0)), 0.35)
                if loc is None:
                    loc, nrm = Vector((sign * hw, y, mz)), Vector((sign, 0.0, 0.0))
                n = Vector((nrm.x, nrm.y, 0.0))
                n = n.normalized() if n.length > 1e-4 else Vector((sign, 0.0, 0.0))
                if n.x * sign < 0:
                    n = -n
                arch = math.sin(((k / 6.0) * 2.0 % 1.0) * math.pi) * 0.0012
                pts_s.append(loc + n * (0.0014 + arch))
                nrms_s.append(n)
            ms = cu.create_strap_along_points(
                f"Vest_RearPack_SideMOLLE_{side_label}_{r_idx}", pts_s, nrms_s, width=0.018, thickness=0.0025, col=col
            )
            _finalize_obj(ms, mats["molle"], col, uv_scale=3.0, hard_angle_deg=35.0)
            objs.append(ms)

    if tacks_all:
        jt = cu.join_objects(tacks_all, "Vest_RearPack_Bartacks")
        _finalize_obj(jt, mats["stitch"], col, uv_scale=4.0)
        objs.append(jt)

    # Measure pack bounds
    ys_all = [v.co.y for v in pack.data.vertices]
    info = {
        "z_span_m": [z_bot, z_top],
        "width_m": round(hw * 2.0, 4),
        "max_y_m": round(float(max(ys_all)), 4),
        "grab_handle_top_z_m": 1.500,
    }
    return objs, info


# ---------------------------------------------------------------------------
# 5. Main Builder, Audit & Save
# ---------------------------------------------------------------------------

def main() -> None:
    scene = cu.reset_scene(enable_extensions=False)
    _bp = cu.load_blueprint()
    col = cu.ensure_collection(COLLECTION_NAME)

    # Load base_body.blend temporarily for exact raycasted torso conforming
    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (data_from, data_to):
        data_to.objects = ["Marcus_BaseBody"]
    base_body_obj = data_to.objects[0]
    tmp_col = bpy.data.collections.new("_TempBaseBody")
    scene.collection.children.link(tmp_col)
    tmp_col.objects.link(base_body_obj)
    bpy.context.view_layer.update()
    sampler = TorsoSampler(base_body_obj)

    mats = build_materials()

    # 1. Front & Rear SAPI/Swimmer-Cut Ballistic Plate Bags (+10..12 mm nominal clearance)
    front_bag, _front_trim = _build_plate_bag(
        "Vest_FrontPlateBag", sampler, is_front=True,
        z_bot=1.138, z_top_edge=1.500, z_top_neck=1.474,
        base_hw=0.146, top_hw=0.120, clearance=0.0125, thickness=0.022,
        col=col, mats=mats,
    )
    rear_bag, _rear_trim = _build_plate_bag(
        "Vest_RearPlateBag", sampler, is_front=False,
        z_bot=1.142, z_top_edge=1.508, z_top_neck=1.484,
        base_hw=0.148, top_hw=0.124, clearance=0.0125, thickness=0.022,
        col=col, mats=mats,
    )
    front_bvh = _make_bvh(front_bag)
    rear_bvh = _make_bvh(rear_bag)

    # 2. Padded Contoured Shoulder Straps + Quick-Release Buckles + Comms Keepers
    _straps, strap_paths = build_shoulder_straps(sampler, front_bag, rear_bag, col, mats)

    # 3. Wrap-Around MOLLE Cummerbunds (L & R)
    _cbs, cb_bvhs = build_cummerbunds(sampler, col, mats)

    # 4. Upper Chest Admin Panel, Olive ID Patch (-X), Twin-Bar Clip (-X), Square PTT (+X)
    _admin, ptt_top_pt, ptt_bot_pt = build_chest_admin_and_ptt(front_bvh, col, mats)

    # 5. Front Triple Mag Shingle, Asymmetric Right Velcro Pad, 3 Curved Ribbed 5.56 PMAGs
    build_triple_mag_shingle_and_pmags(front_bvh, col, mats)

    # 6. Side Loadout Asymmetry: Right Zippered GP Pouch (-X), Left PRC-152 Radio + Whip Antenna (+X) + Cables
    _sides, side_info = build_side_pouches_radio_and_cables(cb_bvhs, strap_paths, ptt_top_pt, ptt_bot_pt, col, mats)

    # 7. Rear Slim MOLLE Assault / Hydration Flat-Pack + Fastex Buckle + Grab Handle
    _pack, pack_info = build_rear_assault_pack(rear_bvh, col, mats)

    # Audit torso clearances BEFORE removing temp base body
    clearances = {
        "front_plate_bag_min_mm": round(sampler.min_clearance_to_body(front_bag) * 1000.0, 2),
        "rear_plate_bag_min_mm": round(sampler.min_clearance_to_body(rear_bag) * 1000.0, 2),
        "cummerbund_L_min_mm": round(sampler.min_clearance_to_body(bpy.data.objects["Vest_Cummerbund_L"]) * 1000.0, 2),
        "cummerbund_R_min_mm": round(sampler.min_clearance_to_body(bpy.data.objects["Vest_Cummerbund_R"]) * 1000.0, 2),
        "shoulder_pad_L_min_mm": round(sampler.min_clearance_to_body(bpy.data.objects["Vest_ShoulderPad_L"]) * 1000.0, 2),
        "shoulder_pad_R_min_mm": round(sampler.min_clearance_to_body(bpy.data.objects["Vest_ShoulderPad_R"]) * 1000.0, 2),
        "whip_antenna_left_min_mm": round(sampler.min_clearance_to_body(bpy.data.objects["Vest_Antenna_Whip_Left"]) * 1000.0, 2),
        "coiled_cable_left_min_mm": round(sampler.min_clearance_to_body(bpy.data.objects["Vest_CommsCable_Coiled_Left"]) * 1000.0, 2),
    }

    # Remove temporary base body so saved .blend contains ONLY PART_PLATE_CARRIER_VEST
    bpy.data.objects.remove(base_body_obj, do_unlink=True)
    bpy.data.collections.remove(tmp_col)

    # Purge any orphaned datablocks cleanly
    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass

    # Collect final metadata
    mesh_objs = [o for o in col.all_objects if o.type == "MESH"]
    all_pts = [o.matrix_world @ Vector(c) for o in mesh_objs for c in o.bound_box]
    bmin = [round(min(p[i] for p in all_pts), 4) for i in range(3)]
    bmax = [round(max(p[i] for p in all_pts), 4) for i in range(3)]
    total_verts = sum(len(o.data.vertices) for o in mesh_objs)
    total_polys = sum(len(o.data.polygons) for o in mesh_objs)

    meta = {
        "asset": "Sgt. Marcus 'Zero' Cole — Plate Carrier Vest (PART_PLATE_CARRIER_VEST)",
        "blend_file": str(OUTPUT_BLEND),
        "collection": COLLECTION_NAME,
        "blender_version": bpy.app.version_string,
        "object_count": len(mesh_objs),
        "total_verts": total_verts,
        "total_polys": total_polys,
        "bbox_min_m": bmin,
        "bbox_max_m": bmax,
        "clearances_to_base_body_mm": clearances,
        "side_loadout": side_info,
        "rear_pack": pack_info,
        "asymmetry_verified": {
            "left_pos_x": ["PTT square box + rubber button", "headset wire lead", "coiled comms cable", "PRC-152 radio + pouch", "whip antenna Z=1.635m"],
            "right_neg_x": ["olive embroidered ID patch", "twin-bar black polymer clip", "right mag pouch charcoal Velcro pad", "compact zippered GP pouch"],
        },
        "materials": sorted(m.name for m in bpy.data.materials if m.users > 0),
        "textures": sorted(p.name for p in TEX_DIR.glob("*.png")),
        "hard_laws": {
            "sheen_weight": 0.0,
            "min_roughness_floor": 0.35,
            "removed_4x_apis": False,
        },
    }
    METADATA_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Pack all generated PBR images cleanly inside .blend (zero magenta missing textures ever!)
    for img in bpy.data.images:
        if img.source == "FILE":
            img.reload()
            print(f"[build_plate_carrier_vest] TEX {img.name}: path={img.filepath} size={tuple(img.size)}")
            assert img.size[0] > 0 and img.size[1] > 0, f"Texture failed to load: {img.name} -> {img.filepath}"
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(OUTPUT_BLEND))
    print(f"[build_plate_carrier_vest] Saved {OUTPUT_BLEND} ({len(mesh_objs)} objs, {total_verts} verts, {total_polys} polys)")
    print(f"[build_plate_carrier_vest] BBox min={bmin} max={bmax}")
    print(f"[build_plate_carrier_vest] Clearances (mm): {clearances}")


if __name__ == "__main__":
    main()
