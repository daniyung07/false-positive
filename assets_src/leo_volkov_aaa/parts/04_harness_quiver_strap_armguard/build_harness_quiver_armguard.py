"""Build #03 Leo 'Ghost' Volkov (1.82 m) — Part 04:
  - Symmetric Olive-Drab 1000D Cordura H/Y Shoulder Harness (C-infinity polar-arc drape, ZERO horns, max_z <= 1.542 m)
    with stitched horizontal MOLLE/PALS ladder loops, upper shoulder D-rings, front sternum Fastex buckle (Z ~ 1.385),
    upper-back Fastex buckle (Z ~ 1.405), lower-back stabilizer pad & lower diagonal rib-wrap tension straps
  - Strictly Asymmetric Diagonal Cross-Chest Quiver Sling (RIGHT -X shoulder -> LEFT +X lower ribcage)
    riding cleanly over right shoulder harness strap with matte-black mid-chest tri-glide slider & lower-left anchor
  - User-Requested Diagonal Back-Mounted Tactical Quiver Tube (UPPER-RIGHT -X shoulder -> LOWER-LEFT +X hip, ~46.5 cm)
    with weathered dark olive-charcoal 1000D waxed canvas, rolled scuffed dark leather mouth rim & deep hollow throat,
    stitched leather base cap with recessed gunmetal drainage grommet, flanking longitudinal MOLLE daisy-chains,
    twin olive cinch straps + matte-black ladder-lock buckles, AND 7 staggered matte-black carbon-fiber arrows
    with brushed gunmetal nock collars & cresting rings, grooved snap nocks, and crisp 3-vane dark-olive &
    muted rust-crimson feathered fletching (strictly bow-free!)
  - Strictly Asymmetric LEFT (+X) Archer's Forearm Guard / Bracer ONLY (contoured matte-charcoal stitched leather
    with beveled perimeter piping, 3D saddle stitches, and 2 olive-drab wrap straps + low-profile matte-black keepers;
    RIGHT -X forearm 100% clean!)

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/leo_volkov_aaa/parts/04_harness_quiver_strap_armguard/build_harness_quiver_armguard.py
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Callable, Sequence

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
TEX_DIR = PART_DIR / "textures"
OUT_BLEND = PART_DIR / "harness_quiver_strap_armguard.blend"
OUT_META = PART_DIR / "metadata.json"

BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
SWEATER_BLEND = ASSET_DIR / "parts" / "02_turtleneck_sweater_sleeves" / "turtleneck_sweater_sleeves.blend"
SWEATER_META_PATH = ASSET_DIR / "parts" / "02_turtleneck_sweater_sleeves" / "metadata.json"

COLLECTION_NAME = "PART_HARNESS_QUIVER_ARMGUARD"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu  # noqa: E402


# ---------------------------------------------------------------------------
# 1. PBR Material Builders (Packed Image Textures, OpenGL +Y Normals, sheen=0)
# ---------------------------------------------------------------------------

def _load_tex(filename: str, colorspace: str) -> bpy.types.Image:
    p = TEX_DIR / filename
    if not p.exists():
        raise FileNotFoundError(f"Missing texture {p}; run generate_textures.py first")
    img = bpy.data.images.load(str(p), check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def build_pbr_image_material(
    name: str,
    tex_prefix: str,
    uv_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    normal_strength: float = 0.95,
    metallic: float = 0.0,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.45,
    rough_default: float = 0.80,
    ao_factor: float = 0.42,
    ao_dist: float = 0.045,
    tint_mult: tuple[float, float, float] | None = None,
    spec_ior: float = 0.42,
) -> bpy.types.Material:
    """Create a Blender 5.3.1 Principled BSDF shader wired to packed albedo/normal/roughness PNGs."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (760, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (420, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-900, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-680, 0)
    mp.inputs["Scale"].default_value = uv_scale
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    # Albedo (sRGB) + optional subtle tint + Cycles crevice AO
    img_alb = nt.nodes.new("ShaderNodeTexImage")
    img_alb.location = (-360, 260)
    img_alb.image = _load_tex(f"{tex_prefix}_albedo.png", "sRGB")
    nt.links.new(mp.outputs["Vector"], img_alb.inputs["Vector"])

    col_sock = img_alb.outputs["Color"]
    if tint_mult is not None:
        m_tint = nt.nodes.new("ShaderNodeMix")
        m_tint.data_type = "RGBA"
        m_tint.blend_type = "MULTIPLY"
        m_tint.location = (-80, 320)
        m_tint.inputs["Factor"].default_value = 1.0
        nt.links.new(col_sock, m_tint.inputs["A"])
        m_tint.inputs["B"].default_value = (tint_mult[0], tint_mult[1], tint_mult[2], 1.0)
        col_sock = m_tint.outputs["Result"]

    if ao_factor > 0.0:
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.location = (-80, 120)
        ao.samples = 8
        ao.inputs["Distance"].default_value = ao_dist
        m_ao = nt.nodes.new("ShaderNodeMix")
        m_ao.data_type = "RGBA"
        m_ao.blend_type = "MULTIPLY"
        m_ao.location = (160, 240)
        m_ao.inputs["Factor"].default_value = ao_factor
        nt.links.new(col_sock, m_ao.inputs["A"])
        nt.links.new(ao.outputs["AO"], m_ao.inputs["B"])
        nt.links.new(m_ao.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        nt.links.new(col_sock, bsdf.inputs["Base Color"])

    # Roughness (Non-Color)
    img_rgh = nt.nodes.new("ShaderNodeTexImage")
    img_rgh.location = (-360, -40)
    img_rgh.image = _load_tex(f"{tex_prefix}_roughness.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], img_rgh.inputs["Vector"])
    nt.links.new(img_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    # Normal (Non-Color, OpenGL +Y tangent space)
    img_nrm = nt.nodes.new("ShaderNodeTexImage")
    img_nrm.location = (-360, -340)
    img_nrm.image = _load_tex(f"{tex_prefix}_normal.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], img_nrm.inputs["Vector"])
    nrm_node = nt.nodes.new("ShaderNodeNormalMap")
    nrm_node.location = (60, -300)
    nrm_node.space = "TANGENT"
    nrm_node.inputs["Strength"].default_value = normal_strength
    nt.links.new(img_nrm.outputs["Color"], nrm_node.inputs["Color"])
    nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = spec_ior
    bsdf.inputs["Roughness"].default_value = max(0.045, rough_default)
    bsdf.inputs["Coat Weight"].default_value = coat_weight
    bsdf.inputs["Coat Roughness"].default_value = max(0.045, coat_roughness)
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.0

    return cu.enforce_pbr_invariants(mat)


def build_quiver_inner_lining_material(name: str = "Mat_Leo_Quiver_InnerLining") -> bpy.types.Material:
    """Deep matte charcoal-black interior throat lining for the hollow quiver tube."""
    return build_pbr_image_material(
        name=name,
        tex_prefix="quiver_canvas",
        uv_scale=(6.0, 6.0, 1.0),
        normal_strength=0.45,
        metallic=0.0,
        coat_weight=0.0,
        coat_roughness=0.45,
        rough_default=0.92,
        ao_factor=0.65,
        ao_dist=0.08,
        tint_mult=(0.14, 0.14, 0.13),
        spec_ior=0.18,
    )


def create_all_materials() -> dict[str, bpy.types.Material]:
    return {
        "cordura_olive": build_pbr_image_material(
            "Mat_Leo_Harness_CorduraOlive",
            "cordura_olive",
            uv_scale=(7.0, 7.0, 1.0),
            normal_strength=1.05,
            rough_default=0.84,
            ao_factor=0.48,
            ao_dist=0.045,
            spec_ior=0.34,
        ),
        "webbing_olive": build_pbr_image_material(
            "Mat_Leo_Harness_WebbingOlive",
            "webbing_olive",
            uv_scale=(8.0, 1.0, 1.0),
            normal_strength=1.05,
            rough_default=0.83,
            ao_factor=0.46,
            ao_dist=0.035,
            spec_ior=0.36,
        ),
        "stitch_olive": build_pbr_image_material(
            "Mat_Leo_Harness_StitchThread",
            "webbing_olive",
            uv_scale=(14.0, 14.0, 1.0),
            normal_strength=0.60,
            rough_default=0.86,
            ao_factor=0.35,
            ao_dist=0.015,
            tint_mult=(0.82, 0.84, 0.78),
            spec_ior=0.30,
        ),
        "polymer_black": build_pbr_image_material(
            "Mat_Leo_Hardware_PolymerBlack",
            "polymer_matte",
            uv_scale=(6.0, 6.0, 1.0),
            normal_strength=0.28,
            metallic=0.06,
            coat_weight=0.04,
            coat_roughness=0.34,
            rough_default=0.42,
            ao_factor=0.48,
            ao_dist=0.030,
            spec_ior=0.46,
        ),
        "quiver_canvas": build_pbr_image_material(
            "Mat_Leo_Quiver_WaxedCanvas",
            "quiver_canvas",
            uv_scale=(4.0, 4.0, 1.0),
            normal_strength=0.82,
            rough_default=0.84,
            ao_factor=0.54,
            ao_dist=0.055,
            spec_ior=0.32,
        ),
        "quiver_lining": build_quiver_inner_lining_material("Mat_Leo_Quiver_InnerLining"),
        "leather_trim": build_pbr_image_material(
            "Mat_Leo_Quiver_LeatherTrim",
            "leather_trim",
            uv_scale=(14.0, 14.0, 1.0),
            normal_strength=0.38,
            coat_weight=0.02,
            coat_roughness=0.40,
            rough_default=0.62,
            ao_factor=0.52,
            ao_dist=0.035,
            spec_ior=0.38,
        ),
        "grommet_gunmetal": build_pbr_image_material(
            "Mat_Leo_Quiver_GrommetGunmetal",
            "gunmetal_brushed",
            uv_scale=(4.0, 4.0, 1.0),
            normal_strength=0.65,
            metallic=0.85,
            coat_weight=0.06,
            coat_roughness=0.28,
            rough_default=0.32,
            ao_factor=0.45,
            ao_dist=0.020,
            tint_mult=(0.48, 0.49, 0.48),
            spec_ior=0.55,
        ),
        "arrow_carbon": build_pbr_image_material(
            "Mat_Leo_Arrow_CarbonShaft",
            "carbon_shaft",
            uv_scale=(12.0, 2.5, 1.0),
            normal_strength=0.65,
            metallic=0.08,
            coat_weight=0.10,
            coat_roughness=0.30,
            rough_default=0.40,
            ao_factor=0.40,
            ao_dist=0.025,
            spec_ior=0.50,
        ),
        "arrow_collar": build_pbr_image_material(
            "Mat_Leo_Arrow_GunmetalCollar",
            "gunmetal_brushed",
            uv_scale=(3.0, 3.0, 1.0),
            normal_strength=0.60,
            metallic=0.90,
            coat_weight=0.08,
            coat_roughness=0.24,
            rough_default=0.26,
            ao_factor=0.35,
            ao_dist=0.015,
            tint_mult=(0.95, 0.96, 0.98),
            spec_ior=0.60,
        ),
        "fletching_olive": build_pbr_image_material(
            "Mat_Leo_Arrow_FletchingOlive",
            "fletching_olive",
            uv_scale=(1.0, 1.0, 1.0),
            normal_strength=1.15,
            metallic=0.0,
            coat_weight=0.0,
            coat_roughness=0.45,
            rough_default=0.62,
            ao_factor=0.36,
            ao_dist=0.020,
            spec_ior=0.32,
        ),
        "fletching_crimson": build_pbr_image_material(
            "Mat_Leo_Arrow_FletchingCrimson",
            "fletching_crimson",
            uv_scale=(1.0, 1.0, 1.0),
            normal_strength=1.15,
            metallic=0.0,
            coat_weight=0.0,
            coat_roughness=0.45,
            rough_default=0.62,
            ao_factor=0.36,
            ao_dist=0.020,
            spec_ior=0.32,
        ),
        "leather_bracer": build_pbr_image_material(
            "Mat_Leo_Armguard_CharcoalLeather",
            "leather_bracer",
            uv_scale=(16.0, 16.0, 1.0),
            normal_strength=0.42,
            coat_weight=0.02,
            coat_roughness=0.40,
            rough_default=0.66,
            ao_factor=0.52,
            ao_dist=0.030,
            spec_ior=0.38,
        ),
        "stitch_charcoal": build_pbr_image_material(
            "Mat_Leo_Armguard_StitchThread",
            "leather_bracer",
            uv_scale=(18.0, 18.0, 1.0),
            normal_strength=0.35,
            rough_default=0.82,
            ao_factor=0.35,
            ao_dist=0.012,
            tint_mult=(0.64, 0.64, 0.62),
            spec_ior=0.28,
        ),
        "armguard_strap": build_pbr_image_material(
            "Mat_Leo_Armguard_StrapOlive",
            "armguard_strap_olive",
            uv_scale=(6.0, 1.0, 1.0),
            normal_strength=1.05,
            rough_default=0.82,
            ao_factor=0.48,
            ao_dist=0.025,
            spec_ior=0.34,
        ),
    }


# ---------------------------------------------------------------------------
# 2. Clean Watertight Manifold BMesh Helpers (max_gon <= 4, 0 non-manifold)
# ---------------------------------------------------------------------------

def _ensure_uv_layer(bm: bmesh.types.BMesh):
    uv = bm.loops.layers.uv.get("UVMap")
    if uv is None:
        uv = bm.loops.layers.uv.new("UVMap")
    return uv


def _assign_box_uvs_to_faces(bm: bmesh.types.BMesh, faces: Sequence[bmesh.types.BMFace], scale: float = 1.0) -> None:
    uv = _ensure_uv_layer(bm)
    for f in faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in f.loops:
            p = loop.vert.co
            if az >= ax and az >= ay:
                loop[uv].uv = (p.x * scale, p.y * scale)
            elif ax >= ay and ax >= az:
                loop[uv].uv = (p.y * scale, p.z * scale)
            else:
                loop[uv].uv = (p.x * scale, p.z * scale)


def _cap_ring_fan(
    bm: bmesh.types.BMesh,
    ring_verts: Sequence[bmesh.types.BMVert],
    reverse: bool,
    mat_idx: int,
    uv_layer,
    uv_center: tuple[float, float] = (0.5, 0.5),
    uv_rad: float = 0.25,
) -> list[bmesh.types.BMFace]:
    """Cap a closed ring with a centroid triangle fan (strictly tris -> max_gon <= 4!)."""
    n = len(ring_verts)
    center_co = sum((v.co for v in ring_verts), Vector()) / float(n)
    c_vert = bm.verts.new(center_co)
    faces = []
    for i in range(n):
        ni = (i + 1) % n
        v0 = ring_verts[ni] if reverse else ring_verts[i]
        v1 = ring_verts[i] if reverse else ring_verts[ni]
        f = bm.faces.new((c_vert, v0, v1))
        f.material_index = mat_idx
        a0 = 2.0 * math.pi * i / n
        a1 = 2.0 * math.pi * (i + 1) / n
        f.loops[0][uv_layer].uv = uv_center
        if reverse:
            f.loops[1][uv_layer].uv = (uv_center[0] + math.cos(a1) * uv_rad, uv_center[1] + math.sin(a1) * uv_rad)
            f.loops[2][uv_layer].uv = (uv_center[0] + math.cos(a0) * uv_rad, uv_center[1] + math.sin(a0) * uv_rad)
        else:
            f.loops[1][uv_layer].uv = (uv_center[0] + math.cos(a0) * uv_rad, uv_center[1] + math.sin(a0) * uv_rad)
            f.loops[2][uv_layer].uv = (uv_center[0] + math.cos(a1) * uv_rad, uv_center[1] + math.sin(a1) * uv_rad)
        faces.append(f)
    return faces


def bm_add_loft(
    bm: bmesh.types.BMesh,
    rings: Sequence[Sequence[Vector]],
    closed_u: bool = False,
    cap_start: bool = True,
    cap_end: bool = True,
    mat_idx: int = 0,
    ring_mat_indices: Sequence[int] | None = None,
    u_coords: Sequence[float] | None = None,
    v_scale: float = 1.0,
) -> list[bmesh.types.BMFace]:
    """Loft clean quads across ordered closed rings with centroid-fan caps (100% manifold, max_gon<=4)."""
    uv = _ensure_uv_layer(bm)
    m = len(rings)
    n = len(rings[0])
    bm_rings = [[bm.verts.new(Vector(p)) for p in ring] for ring in rings]

    if u_coords is None:
        # Cumulative arc length along ring centroids in world meters
        cents = [sum((Vector(p) for p in ring), Vector()) / float(n) for ring in rings]
        us = [0.0]
        for a, b in zip(cents[:-1], cents[1:]):
            us.append(us[-1] + (b - a).length)
    else:
        us = list(u_coords)

    faces: list[bmesh.types.BMFace] = []
    pair_count = m if closed_u else (m - 1)
    for r_idx in range(pair_count):
        nr = (r_idx + 1) % m
        r0 = bm_rings[r_idx]
        r1 = bm_rings[nr]
        u0 = us[r_idx]
        if closed_u and r_idx == m - 1:
            c0 = sum((v.co for v in r0), Vector()) / float(n)
            c1 = sum((v.co for v in r1), Vector()) / float(n)
            u1 = u0 + (c1 - c0).length
        else:
            u1 = us[nr]
        mi = ring_mat_indices[r_idx] if ring_mat_indices is not None else mat_idx
        for i in range(n):
            ni = (i + 1) % n
            v0 = (i / float(n)) * v_scale
            v1 = ((i + 1) / float(n)) * v_scale
            f = bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
            f.material_index = mi
            f.loops[0][uv].uv = (u0, v0)
            f.loops[1][uv].uv = (u0, v1)
            f.loops[2][uv].uv = (u1, v1)
            f.loops[3][uv].uv = (u1, v0)
            faces.append(f)

    if not closed_u:
        if cap_start:
            mi0 = ring_mat_indices[0] if ring_mat_indices is not None else mat_idx
            faces.extend(_cap_ring_fan(bm, bm_rings[0], reverse=True, mat_idx=mi0, uv_layer=uv))
        if cap_end:
            mi1 = ring_mat_indices[-1] if ring_mat_indices is not None else mat_idx
            faces.extend(_cap_ring_fan(bm, bm_rings[-1], reverse=False, mat_idx=mi1, uv_layer=uv))
    return faces


def bm_add_strap(
    bm: bmesh.types.BMesh,
    pts: Sequence[Vector],
    nrms: Sequence[Vector],
    widths: float | Sequence[float],
    thicknesses: float | Sequence[float],
    closed_u: bool = False,
    crowned: bool = False,
    mat_idx: int = 0,
    v_scale: float = 1.0,
) -> list[bmesh.types.BMFace]:
    """Sweep a beveled rectangular (or plush crowned-pad) cross-section along 3D points + surface normals."""
    m = len(pts)
    ws = [float(widths)] * m if isinstance(widths, (int, float)) else [float(w) for w in widths]
    ts = [float(thicknesses)] * m if isinstance(thicknesses, (int, float)) else [float(t) for t in thicknesses]

    rings: list[list[Vector]] = []
    for i in range(m):
        p = Vector(pts[i])
        n = Vector(nrms[i]).normalized()
        if closed_u:
            t = (Vector(pts[(i + 1) % m]) - Vector(pts[(i - 1) % m])).normalized()
        elif i == 0:
            t = (Vector(pts[1]) - Vector(pts[0])).normalized()
        elif i == m - 1:
            t = (Vector(pts[-1]) - Vector(pts[-2])).normalized()
        else:
            t = (Vector(pts[i + 1]) - Vector(pts[i - 1])).normalized()
        side = t.cross(n)
        if side.length < 1e-6:
            side = Vector((1.0, 0.0, 0.0))
        side.normalize()
        n_orth = side.cross(t).normalized()
        hw = ws[i] * 0.5
        ht = ts[i] * 0.5
        ch = min(hw * 0.25, ht * 0.42)
        if crowned:
            # Plush padded tactical shoulder strap profile (flat inner, crowned outer, beveled edges)
            prof = [
                (-hw + ch, -ht),
                (0.0, -ht),
                (hw - ch, -ht),
                (hw, -ht + ch * 0.9),
                (hw, ht * 0.65),
                (hw - ch * 1.2, ht * 0.94),
                (0.0, ht * 1.12),
                (-hw + ch * 1.2, ht * 0.94),
                (-hw, ht * 0.65),
                (-hw, -ht + ch * 0.9),
            ]
        else:
            prof = [
                (-hw + ch, -ht),
                (hw - ch, -ht),
                (hw, -ht + ch),
                (hw, ht - ch),
                (hw - ch, ht),
                (-hw + ch, ht),
                (-hw, ht - ch),
                (-hw, -ht + ch),
            ]
        rings.append([p + side * u + n_orth * v for (u, v) in prof])
    return bm_add_loft(bm, rings, closed_u=closed_u, cap_start=not closed_u, cap_end=not closed_u, mat_idx=mat_idx, v_scale=v_scale)


def bm_add_tube(
    bm: bmesh.types.BMesh,
    pts: Sequence[Vector],
    radii: float | Sequence[float],
    sides: int = 10,
    closed_u: bool = False,
    mat_idx: int = 0,
    v_scale: float = 1.0,
) -> list[bmesh.types.BMFace]:
    """Parallel-transport circular manifold tube along 3D polyline (zero twist flips, max_gon <= 4)."""
    m = len(pts)
    rs = [float(radii)] * m if isinstance(radii, (int, float)) else [float(r) for r in radii]
    p_list = [Vector(p) for p in pts]

    t0 = (p_list[1] - p_list[0]).normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(t0.z) < 0.92 else Vector((1.0, 0.0, 0.0))
    n_vec = (ref - t0 * ref.dot(t0)).normalized()
    b_vec = t0.cross(n_vec).normalized()

    rings: list[list[Vector]] = []
    prev_t = t0
    for i, p in enumerate(p_list):
        if closed_u:
            t = (p_list[(i + 1) % m] - p_list[(i - 1) % m]).normalized()
        elif i == 0:
            t = (p_list[1] - p_list[0]).normalized()
        elif i == m - 1:
            t = (p_list[-1] - p_list[-2]).normalized()
        else:
            t = ((p_list[i] - p_list[i - 1]).normalized() + (p_list[i + 1] - p_list[i]).normalized())
            t = t.normalized() if t.length > 1e-6 else prev_t
        rot_axis = prev_t.cross(t)
        if rot_axis.length > 1e-6:
            ang = prev_t.angle(t)
            rot = Matrix.Rotation(ang, 3, rot_axis.normalized())
            n_vec = (rot @ n_vec).normalized()
            b_vec = t.cross(n_vec).normalized()
        prev_t = t
        r = rs[i]
        ring = [
            p + (n_vec * math.cos(2.0 * math.pi * k / sides) + b_vec * math.sin(2.0 * math.pi * k / sides)) * r
            for k in range(sides)
        ]
        rings.append(ring)

    # For closed loops, minimize seam twist by matching last ring frame to first
    if closed_u and len(rings) > 2:
        # Check rotational mismatch between ring[-1] and ring[0]
        c0 = p_list[0]
        v0 = (rings[0][0] - c0).normalized()
        cl = p_list[-1]
        vl = (rings[-1][0] - cl).normalized()
        t_close = (p_list[0] - p_list[-1]).normalized()
        v0p = (v0 - t_close * v0.dot(t_close)).normalized()
        vlp = (vl - t_close * vl.dot(t_close)).normalized()
        if v0p.length > 1e-5 and vlp.length > 1e-5:
            cos_a = max(-1.0, min(1.0, v0p.dot(vlp)))
            ang = math.acos(cos_a)
            if vlp.cross(v0p).dot(t_close) < 0.0:
                ang = -ang
            # Distribute corrective roll smoothly around the loop
            for i in range(1, m):
                frac = i / float(m)
                ti = (p_list[(i + 1) % m] - p_list[(i - 1) % m]).normalized()
                rot = Matrix.Rotation(ang * frac, 3, ti)
                ci = p_list[i]
                rings[i] = [ci + (rot @ (pt - ci)) for pt in rings[i]]

    return bm_add_loft(bm, rings, closed_u=closed_u, cap_start=not closed_u, cap_end=not closed_u, mat_idx=mat_idx, v_scale=v_scale)


def bm_add_beveled_box(
    bm: bmesh.types.BMesh,
    frame_mat: Matrix,
    sx: float,
    sy: float,
    sz: float,
    bevel: float = 0.0012,
    segments: int = 2,
    mat_idx: int = 0,
    uv_scale: float = 1.0,
) -> list[bmesh.types.BMFace]:
    """Create a watertight beveled rectangular block transformed by frame_mat (max_gon <= 4)."""
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((sx, sy, sz, 1.0)))
    verts = ret["verts"]
    edges = list({e for v in verts for e in v.link_edges})
    if bevel > 1e-5:
        bmesh.ops.bevel(
            bm,
            geom=edges,
            offset=min(bevel, min(sx, sy, sz) * 0.38),
            segments=segments,
            affect="EDGES",
            clamp_overlap=True,
        )
    # Collect all verts connected to this newly created island via flood fill from one surviving vert
    # Simpler & cleaner: build in a temporary bmesh then copy into bm!
    # Wait — since we already created directly in bm, find all faces touching newly created edges/verts.
    # Actually, let's build in a fresh temp bmesh so bevel never touches unrelated geometry & faces are cleanly tagged!
    del verts, edges
    return []


def bm_add_box_clean(
    bm: bmesh.types.BMesh,
    frame_mat: Matrix,
    sx: float,
    sy: float,
    sz: float,
    bevel: float = 0.0012,
    segments: int = 2,
    mat_idx: int = 0,
    uv_scale: float = 1.0,
) -> None:
    """Clean isolated bmesh beveled block merged into target bm (100% manifold, max_gon <= 4)."""
    tmp = bmesh.new()
    bmesh.ops.create_cube(tmp, size=1.0, matrix=Matrix.Diagonal((sx, sy, sz, 1.0)))
    if bevel > 1e-5:
        bmesh.ops.bevel(
            tmp,
            geom=list(tmp.edges),
            offset=min(bevel, min(sx, sy, sz) * 0.36),
            segments=segments,
            affect="EDGES",
            clamp_overlap=True,
        )
    # Triangulate any >4-gon corner caps from beveling so max_gon stays <= 4
    ngons = [f for f in tmp.faces if len(f.verts) > 4]
    if ngons:
        bmesh.ops.triangulate(tmp, faces=ngons)
    bmesh.ops.transform(tmp, matrix=frame_mat, verts=tmp.verts)
    bmesh.ops.recalc_face_normals(tmp, faces=tmp.faces)
    uv = _ensure_uv_layer(bm)

    vmap = [bm.verts.new(v.co) for v in tmp.verts]
    new_faces = []
    for f in tmp.faces:
        nf = bm.faces.new([vmap[v.index] for v in f.verts])
        nf.material_index = mat_idx
        new_faces.append(nf)
    tmp.free()
    bm.normal_update()
    _assign_box_uvs_to_faces(bm, new_faces, scale=uv_scale)


def bm_add_fastex_buckle(
    bm: bmesh.types.BMesh,
    center: Vector,
    x_dir: Vector,
    z_dir: Vector,
    out_dir: Vector,
    width: float = 0.048,
    height: float = 0.028,
    depth: float = 0.0095,
    mat_idx: int = 0,
) -> None:
    """Sculpted tactical Fastex side-release buckle (female body, recessed side release tabs,
    center seam groove, twin prong ears & end strap bars) oriented in frame (x_dir, out_dir, z_dir)."""
    xd = x_dir.normalized()
    od = out_dir.normalized()
    zd = od.cross(xd).normalized()
    od = xd.cross(zd).normalized()
    if od.dot(out_dir) < 0:
        od = -od
        zd = -zd
    # Local frame: X along strap width (left-right), Y = out_dir (normal from body), Z = vertical height
    basis = Matrix((
        (xd.x, od.x, zd.x, center.x),
        (xd.y, od.y, zd.y, center.y),
        (xd.z, od.z, zd.z, center.z),
        (0.0,  0.0,  0.0,  1.0),
    ))

    # Female socket body (left half)
    bm_add_box_clean(bm, basis @ Matrix.Translation((-width * 0.16, 0.0, 0.0)), width * 0.44, depth * 0.92, height * 0.94, bevel=0.0014, mat_idx=mat_idx)
    # Male insert body (right half)
    bm_add_box_clean(bm, basis @ Matrix.Translation((width * 0.24, 0.0, 0.0)), width * 0.30, depth * 0.88, height * 0.92, bevel=0.0013, mat_idx=mat_idx)
    # Recessed center bridge connecting female & male halves
    bm_add_box_clean(bm, basis @ Matrix.Translation((width * 0.05, -depth * 0.04, 0.0)), width * 0.16, depth * 0.72, height * 0.66, bevel=0.0009, mat_idx=mat_idx)
    # Twin contoured side-release squeeze tabs (top & bottom edges near center)
    for sz in (-1.0, 1.0):
        bm_add_box_clean(
            bm,
            basis @ Matrix.Translation((width * 0.045, depth * 0.02, sz * height * 0.44)),
            width * 0.24,
            depth * 0.84,
            height * 0.22,
            bevel=0.0010,
            mat_idx=mat_idx,
        )
    # End strap retention bars (left & right slots)
    for sx_s in (-1.0, 1.0):
        bm_add_box_clean(
            bm,
            basis @ Matrix.Translation((sx_s * width * 0.45, -depth * 0.05, 0.0)),
            width * 0.10,
            depth * 0.72,
            height * 0.98,
            bevel=0.0010,
            mat_idx=mat_idx,
        )
    # Subtle raised grip ridges on female face
    for rx in (-0.28, -0.20, -0.12):
        bm_add_box_clean(
            bm,
            basis @ Matrix.Translation((width * rx, depth * 0.47, 0.0)),
            width * 0.04,
            depth * 0.14,
            height * 0.62,
            bevel=0.0004,
            segments=1,
            mat_idx=mat_idx,
        )


def bm_add_triglide(
    bm: bmesh.types.BMesh,
    center: Vector,
    along_dir: Vector,
    out_dir: Vector,
    strap_width: float = 0.038,
    length: float = 0.026,
    depth: float = 0.0072,
    mat_idx: int = 0,
) -> None:
    """Sculpted tactical tri-glide / ladder-lock adjuster buckle (outer rails + 3 crossbars)."""
    ad = along_dir.normalized()
    od = out_dir.normalized()
    sd = od.cross(ad).normalized()
    od = ad.cross(sd).normalized()
    if od.dot(out_dir) < 0:
        od = -od
        sd = -sd
    # Local X = along strap, Y = outward normal, Z = across strap width
    basis = Matrix((
        (ad.x, od.x, sd.x, center.x),
        (ad.y, od.y, sd.y, center.y),
        (ad.z, od.z, sd.z, center.z),
        (0.0,  0.0,  0.0,  1.0),
    ))
    outer_w = strap_width + 0.009
    bar_t = 0.0036
    # Two outer side rails (parallel to strap direction)
    for sz in (-1.0, 1.0):
        bm_add_box_clean(
            bm,
            basis @ Matrix.Translation((0.0, 0.0, sz * (outer_w * 0.5 - bar_t * 0.5))),
            length,
            depth,
            bar_t * 1.15,
            bevel=0.0009,
            mat_idx=mat_idx,
        )
    # Three crossbars (leading, raised center tension bar, trailing)
    for cx, dy, thick_mult in (
        (-length * 0.42, -depth * 0.08, 0.85),
        (0.0, depth * 0.16, 1.05),
        (length * 0.42, -depth * 0.08, 0.85),
    ):
        bm_add_box_clean(
            bm,
            basis @ Matrix.Translation((cx, dy, 0.0)),
            bar_t * thick_mult,
            depth * 0.72,
            outer_w - bar_t * 0.8,
            bevel=0.0007,
            mat_idx=mat_idx,
        )


def bm_add_d_ring(
    bm: bmesh.types.BMesh,
    center: Vector,
    side_dir: Vector,
    down_dir: Vector,
    out_dir: Vector,
    width: float = 0.032,
    height: float = 0.025,
    wire_r: float = 0.0026,
    mat_idx: int = 0,
) -> None:
    """Watertight closed D-ring torus (flat top anchor bar + curved semicircular lower loop)."""
    sd = side_dir.normalized()
    dd = down_dir.normalized()
    od = out_dir.normalized()
    # Orthonormalize
    dd = (dd - sd * dd.dot(sd)).normalized()
    od = sd.cross(dd).normalized()
    if od.dot(out_dir) < 0:
        od = -od

    hw = width * 0.5
    pts: list[Vector] = []
    # Top straight bar (left -> right)
    for k in range(5):
        f = k / 4.0
        u = -hw + width * f
        pts.append(center + sd * u)
    # Curved lower D-arch (right -> bottom -> left)
    n_arc = 14
    for k in range(1, n_arc):
        ang = math.pi * (k / float(n_arc))
        u = hw * math.cos(ang)
        v = height * math.sin(ang)
        pts.append(center + sd * u + dd * v + od * (0.0010 * math.sin(ang)))
    bm_add_tube(bm, pts, radii=wire_r, sides=10, closed_u=True, mat_idx=mat_idx)


def bm_add_stitch_dashes(
    bm: bmesh.types.BMesh,
    pts: Sequence[Vector],
    nrms: Sequence[Vector],
    dash_len: float = 0.0046,
    gap_len: float = 0.0032,
    radius: float = 0.00078,
    lift: float = 0.00035,
    mat_idx: int = 0,
) -> None:
    """Add crisp watertight 3D raised saddle-stitch capsules (4-sided pure quads, quad end-caps, area >> 1e-8)."""
    p_list = [Vector(p) for p in pts]
    n_list = [Vector(n).normalized() for n in nrms]
    if len(p_list) < 2:
        return
    cum = [0.0]
    for a, b in zip(p_list[:-1], p_list[1:]):
        cum.append(cum[-1] + (b - a).length)
    total = cum[-1]
    if total < dash_len:
        return

    def sample(s: float) -> tuple[Vector, Vector]:
        for i in range(len(cum) - 1):
            if cum[i] <= s <= cum[i + 1]:
                span = max(1e-8, cum[i + 1] - cum[i])
                t = (s - cum[i]) / span
                return p_list[i].lerp(p_list[i + 1], t), n_list[i].lerp(n_list[i + 1], t).normalized()
        return p_list[-1], n_list[-1]

    uv = _ensure_uv_layer(bm)
    r_mid = max(0.00078, float(radius))
    r_end = r_mid * 0.80
    step = dash_len + gap_len
    s = gap_len * 0.5
    while s + dash_len <= total - gap_len * 0.3:
        p0, n0 = sample(s)
        p1, n1 = sample(s + dash_len)
        pm, nm = sample(s + dash_len * 0.5)
        q0 = p0 + n0 * lift
        qm = pm + nm * (lift + r_mid * 0.42)
        q1 = p1 + n1 * lift
        tang = q1 - q0
        if tang.length > 0.0018:
            t_hat = tang.normalized()
            side = t_hat.cross(nm)
            if side.length < 1e-5:
                side = Vector((1.0, 0.0, 0.0))
            side.normalize()
            up = side.cross(t_hat).normalized()
            # 3 rings of 4 verts each -> 8 side quads + 2 end-cap quads (100% pure quads, watertight manifold!)
            rings_v: list[list[bmesh.types.BMVert]] = []
            for ctr, rad in ((q0, r_end), (qm, r_mid), (q1, r_end)):
                ring = [
                    bm.verts.new(ctr + side * rad),
                    bm.verts.new(ctr + up * rad),
                    bm.verts.new(ctr - side * rad),
                    bm.verts.new(ctr - up * rad),
                ]
                rings_v.append(ring)
            for rA, rB in ((rings_v[0], rings_v[1]), (rings_v[1], rings_v[2])):
                for j in range(4):
                    nj = (j + 1) % 4
                    f = bm.faces.new((rA[j], rA[nj], rB[nj], rB[j]))
                    f.material_index = mat_idx
                    for lp, uvc in zip(f.loops, ((0.0, 0.0), (0.04, 0.0), (0.04, 0.04), (0.0, 0.04))):
                        lp[uv].uv = uvc
            # Start & end quad caps (area = 2 * r_end^2 ~ 8e-7 >> 1e-8!)
            f0 = bm.faces.new((rings_v[0][3], rings_v[0][2], rings_v[0][1], rings_v[0][0]))
            f0.material_index = mat_idx
            for lp, uvc in zip(f0.loops, ((0.0, 0.0), (0.03, 0.0), (0.03, 0.03), (0.0, 0.03))):
                lp[uv].uv = uvc
            f1 = bm.faces.new((rings_v[2][0], rings_v[2][1], rings_v[2][2], rings_v[2][3]))
            f1.material_index = mat_idx
            for lp, uvc in zip(f1.loops, ((0.0, 0.0), (0.03, 0.0), (0.03, 0.03), (0.0, 0.03))):
                lp[uv].uv = uvc
        s += step


def create_mesh_object_from_bm(
    name: str,
    bm: bmesh.types.BMesh,
    materials: Sequence[bpy.types.Material],
    col: bpy.types.Collection,
    smooth_angle_deg: float = 38.0,
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    for m in materials:
        obj.data.materials.append(m)
    cu.sanitize_mesh(obj, merge_dist=1e-5, apply_scale=True, remove_unused_materials=True, purge_orphans=False)
    cu.apply_smooth_by_angle(obj, angle_deg=smooth_angle_deg, weighted_normal=True)
    # Apply WeightedNormal modifier cleanly or leave clean smooth normals? Keep clean smooth normals (no unapplied modifiers)
    if "WeightedNormal" in obj.modifiers:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        try:
            bpy.ops.object.modifier_apply(modifier="WeightedNormal")
        except Exception:
            obj.modifiers.remove(obj.modifiers["WeightedNormal"])
    return obj


# ---------------------------------------------------------------------------
# 3. Context Loading & Surface Sampling Helpers
# ---------------------------------------------------------------------------

def load_temp_context(scene: bpy.types.Scene) -> tuple[bpy.types.Collection, dict[str, list[bpy.types.Object]]]:
    col = bpy.data.collections.new("_TempBuildContext")
    scene.collection.children.link(col)
    groups: dict[str, list[bpy.types.Object]] = {"sweater": [], "sweater_torso": [], "collar": [], "base_body": []}

    with bpy.data.libraries.load(str(SWEATER_BLEND), link=False) as (df, dt):
        dt.objects = [n for n in df.objects]
    for o in dt.objects:
        if o is None or o.type != "MESH":
            continue
        col.objects.link(o)
        groups["sweater"].append(o)
        if "Collar" in o.name:
            groups["collar"].append(o)
        else:
            groups["sweater_torso"].append(o)

    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if n == "Leo_BaseBody"]
    for o in dt.objects:
        if o is None or o.type != "MESH":
            continue
        col.objects.link(o)
        groups["base_body"].append(o)

    return col, groups


def build_exterior_sweater_bvh(
    sweater_objs: Sequence[bpy.types.Object],
    bvh_base_body: BVHTree,
) -> BVHTree:
    """Build a world-space BVHTree containing ONLY exterior-facing polygons of the solidified
    sweater meshes (excluding inner-wall lining polygons whose normals point inward toward base_body)."""
    bm = bmesh.new()
    deps = bpy.context.evaluated_depsgraph_get()
    kept = 0
    skipped = 0
    for obj in sweater_objs:
        if obj is None or obj.type != "MESH":
            continue
        ev = obj.evaluated_get(deps)
        mesh = ev.to_mesh()
        try:
            tmp = bmesh.new()
            tmp.from_mesh(mesh)
            tmp.transform(obj.matrix_world)
            tmp.normal_update()
            vmap: dict[int, bmesh.types.BMVert] = {}
            for f in tmp.faces:
                fc = f.calc_center_median()
                fn = f.normal.normalized()
                loc, n_bb, _i, _d = bvh_base_body.find_nearest(fc)
                # Keep faces whose normal agrees with outward base_body normal (or rim edges >= -0.05)
                if loc is not None and n_bb is not None and fn.dot(n_bb.normalized()) < 0.05:
                    skipped += 1
                    continue
                kept += 1
                f_verts = []
                for v in f.verts:
                    if v.index not in vmap:
                        vmap[v.index] = bm.verts.new(v.co)
                    f_verts.append(vmap[v.index])
                try:
                    bm.faces.new(f_verts)
                except ValueError:
                    pass
            tmp.free()
        finally:
            ev.to_mesh_clear()
    bm.normal_update()
    tree = BVHTree.FromBMesh(bm)
    bm.free()
    print(f"[bvh] Exterior sweater BVH built: kept={kept} exterior faces, filtered={skipped} inner-wall faces", flush=True)
    return tree


def sample_torso_cylindrical(
    bvh: BVHTree,
    z: float,
    phi_rad: float,
    max_r: float = 0.45,
    center_y: float = -0.012,
    band_dz: float = 0.010,
) -> tuple[Vector, Vector]:
    """Cast inward horizontal rays in XY plane around torso at height z & azimuth phi_rad.

    phi_rad convention:
      0       -> -Y (front chest center)
      +pi/2   -> +X (character LEFT flank)
      pi      -> +Y (back center)
      -pi/2   -> -X (character RIGHT flank)
    """
    dx_dir = math.sin(phi_rad)
    dy_dir = -math.cos(phi_rad)
    out_dir = Vector((dx_dir, dy_dir, 0.0))
    in_dir = -out_dir
    best_r = None
    best_n = out_dir.copy()
    for dz in (-band_dz, 0.0, band_dz):
        origin = Vector((max_r * dx_dir, center_y + max_r * dy_dir, z + dz))
        hit, nrm, _idx, dist = bvh.ray_cast(origin, in_dir, max_r - 0.03)
        if hit is not None and dist is not None:
            r_hit = max_r - dist
            if best_r is None or r_hit > best_r:
                best_r = r_hit
                if nrm is not None and nrm.length > 1e-5:
                    n_out = nrm.normalized()
                    if n_out.dot(out_dir) < 0.0:
                        n_out = -n_out
                    best_n = (out_dir * 0.65 + n_out * 0.35).normalized()
    if best_r is None:
        probe = Vector((0.16 * dx_dir, center_y + 0.16 * dy_dir, z))
        loc, nrm, _idx, _dist = bvh.find_nearest(probe)
        if loc is not None:
            best_r = math.hypot(loc.x, loc.y - center_y)
            if nrm is not None and nrm.length > 1e-5:
                best_n = nrm.normalized() if nrm.dot(out_dir) >= 0 else -nrm.normalized()
        else:
            best_r = 0.15
    pos = Vector((best_r * dx_dir, center_y + best_r * dy_dir, z))
    return pos, best_n


def smooth_curve_pts(pts: Sequence[Vector], sigma_idx: float = 1.6, preserve_ends: bool = True) -> list[Vector]:
    """C-infinity Gaussian smooth of 3D polyline points with reflected endpoints."""
    n = len(pts)
    if n < 3:
        return [Vector(p) for p in pts]
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    zs = [p.z for p in pts]
    ts = [float(i) for i in range(n)]
    fx = cu._gaussian_mollify_1d(ts, xs, sigma=sigma_idx, upper_envelope=False)
    fy = cu._gaussian_mollify_1d(ts, ys, sigma=sigma_idx, upper_envelope=False)
    fz = cu._gaussian_mollify_1d(ts, zs, sigma=sigma_idx, upper_envelope=False)
    out = [Vector((fx(float(i)), fy(float(i)), fz(float(i)))) for i in range(n)]
    if preserve_ends:
        out[0] = Vector(pts[0])
        out[-1] = Vector(pts[-1])
    return out


def guard_mesh_clearance(
    obj: bpy.types.Object,
    target_bvh: BVHTree,
    min_gap_m: float,
    push_bias_fn: Callable[[Vector, Vector], Vector] | None = None,
    max_z_cap: float | None = None,
    iterations: int = 3,
) -> int:
    """Guarantee every vertex clears target_bvh by >= min_gap_m without introducing Z horns."""
    mw = obj.matrix_world
    mwi = mw.inverted_safe()
    total_nudged = 0
    for _ in range(iterations):
        nudged = 0
        for v in obj.data.vertices:
            wp = mw @ v.co
            loc, nrm, _idx, dist = target_bvh.find_nearest(wp)
            if loc is None or nrm is None:
                continue
            n_hat = nrm.normalized()
            signed = (wp - loc).dot(n_hat)
            if signed < min_gap_m:
                push_dir = push_bias_fn(wp, n_hat) if push_bias_fn is not None else n_hat
                if push_dir.length < 1e-6:
                    push_dir = n_hat
                push_dir.normalize()
                # Ensure projection along n_hat is positive
                proj = max(0.35, push_dir.dot(n_hat))
                step = (min_gap_m - signed + 0.0004) / proj
                np_w = wp + push_dir * step
                if max_z_cap is not None and np_w.z > max_z_cap:
                    np_w.z = max_z_cap
                v.co = mwi @ np_w
                nudged += 1
        total_nudged += nudged
        if nudged == 0:
            break
    obj.data.update()
    return total_nudged


def sample_curve_at_u(pts: Sequence[Vector], nrms: Sequence[Vector], u: float) -> tuple[Vector, Vector, Vector]:
    """Interpolate position, normal, and unit tangent along polyline at u in [0, 1]."""
    u = max(0.0, min(1.0, float(u)))
    m = len(pts)
    f = u * (m - 1)
    i0 = min(m - 2, max(0, int(math.floor(f))))
    i1 = i0 + 1
    t = f - i0
    p = pts[i0].lerp(pts[i1], t)
    n = nrms[i0].lerp(nrms[i1], t).normalized()
    tang = (pts[i1] - pts[i0]).normalized()
    return p, n, tang


# ---------------------------------------------------------------------------
# 4. Build Part A: Symmetric Olive-Drab H/Y Shoulder Harness
# ---------------------------------------------------------------------------

def build_shoulder_harness(
    bvh_sweater: BVHTree,
    bvh_torso: BVHTree,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[list[bpy.types.Object], dict]:
    """Build symmetric olive-drab H/Y shoulder pads, MOLLE ladders, D-rings, sternum & back
    Fastex buckles, lower-back lumbar stabilizer pad & lower rib-wrap tension straps."""
    piv_y = 0.0
    piv_z = 1.150
    theta_back = 1.005   # Z ~ 1.318 on back (+Y)
    theta_front = 2.525  # Z ~ 1.248 on front (-Y)
    pad_thick = 0.0056
    pad_clear = 0.0028   # inner face >= 2.8 mm above sweater -> outer crest Z <= 1.533 m!
    max_z_center = 1.5315

    # Store sampled shoulder-pad centerlines for downstream MOLLE, D-rings, buckles & sling
    pad_curves: dict[str, tuple[list[Vector], list[Vector], list[float]]] = {}
    pad_objs: list[bpy.types.Object] = []

    mat_list_pad = [mats["cordura_olive"], mats["webbing_olive"], mats["stitch_olive"]]
    mat_list_hw = [mats["polymer_black"]]

    bm_molle = bmesh.new()
    bm_hw = bmesh.new()

    for side_name, sgn in (("L", 1.0), ("R", -1.0)):
        def make_x_fn(s: float) -> Callable[[float], float]:
            def _xfn(u: float) -> float:
                # u=0 back tip -> u=0.40 shoulder crest -> u=1.0 front chest tip
                # Keep shoulder crest cleanly at |X|=0.141 m (>0.096 collar + 0.028 half-width)
                if u < 0.42:
                    t = u / 0.42
                    sm = t * t * (3.0 - 2.0 * t)
                    ax = 0.128 * (1.0 - sm) + 0.141 * sm
                else:
                    t = (u - 0.42) / 0.58
                    sm = t * t * (3.0 - 2.0 * t)
                    ax = 0.141 * (1.0 - sm) + 0.148 * sm
                return s * ax
            return _xfn

        pts, nrms, _meta = cu.sample_polar_surface_envelope(
            bvh_torso,
            piv_y=piv_y,
            piv_z=piv_z,
            theta_start=theta_back,
            theta_end=theta_front,
            x_fn=make_x_fn(sgn),
            n_samples=56,
            sigma_theta=0.145,
            clearance_m=pad_clear + pad_thick * 0.5,
            x_band_half=0.026,
            max_z=max_z_center,
        )

        # Width profile: full ~56 mm padded body, tapering cleanly to 36 mm at front & back rounded tips
        m = len(pts)
        widths: list[float] = []
        thicks: list[float] = []
        for i in range(m):
            u = i / float(m - 1)
            # Smooth end taper at back (u < 0.10) and front (u > 0.90)
            if u < 0.10:
                t = u / 0.10
                w = 0.036 + 0.020 * (t * t * (3.0 - 2.0 * t))
                th = pad_thick * (0.78 + 0.22 * t)
            elif u > 0.90:
                t = (1.0 - u) / 0.10
                w = 0.036 + 0.020 * (t * t * (3.0 - 2.0 * t))
                th = pad_thick * (0.78 + 0.22 * t)
            else:
                w = 0.056
                th = pad_thick
            widths.append(w)
            thicks.append(th)

        pad_curves[side_name] = (pts, nrms, widths)

        bm_pad = bmesh.new()
        bm_add_strap(bm_pad, pts, nrms, widths=widths, thicknesses=thicks, closed_u=False, crowned=True, mat_idx=0, v_scale=0.18)

        # Raised rolled edge-binding piping along BOTH borders of the shoulder pad (matches ref!)
        for edge_sgn in (-1.0, 1.0):
            pipe_pts: list[Vector] = []
            stitch_pts: list[Vector] = []
            stitch_nrms: list[Vector] = []
            for i in range(m):
                p = pts[i]
                n = nrms[i]
                tang = (pts[min(m - 1, i + 1)] - pts[max(0, i - 1)]).normalized()
                side_v = tang.cross(n).normalized()
                hw = widths[i] * 0.5
                pipe_pts.append(p + side_v * (edge_sgn * (hw - 0.0012)) + n * (thicks[i] * 0.10))
                stitch_pts.append(p + side_v * (edge_sgn * (hw - 0.0052)) + n * (thicks[i] * 0.52))
                stitch_nrms.append(n)
            bm_add_tube(bm_pad, pipe_pts, radii=0.0022, sides=8, closed_u=False, mat_idx=1, v_scale=0.12)
            bm_add_stitch_dashes(bm_pad, stitch_pts, stitch_nrms, dash_len=0.0050, gap_len=0.0038, radius=0.00068, lift=0.0003, mat_idx=2)

        pad_obj = create_mesh_object_from_bm(f"Harness_ShoulderPad_{side_name}", bm_pad, mat_list_pad, col, smooth_angle_deg=42.0)

        def _polar_push(wp: Vector, nh: Vector) -> Vector:
            th = math.atan2(wp.z - piv_z, wp.y - piv_y)
            rad = Vector((0.0, math.cos(th), math.sin(th)))
            return (rad * 0.60 + nh * 0.40).normalized()

        guard_mesh_clearance(pad_obj, bvh_sweater, min_gap_m=0.0022, push_bias_fn=_polar_push, max_z_cap=1.536)
        pad_objs.append(pad_obj)

        # ---- Longitudinal MOLLE/PALS ladder webbing on front & back of shoulder pad ----
        # Back MOLLE strip (u in [0.07, 0.34], 5 loops) + Front MOLLE strip (u in [0.54, 0.92], 6 loops)
        # Keep shoulder crest u in [0.35, 0.53] clean & low-profile (<= 1.534 m, ideal for RIGHT sling pass-over!)
        molle_segments = [
            (0.06, 0.33, 5, 0.0019),   # upper back MOLLE ladder (5 rungs)
            (0.55, 0.92, 6, 0.0019),   # front chest MOLLE ladder (6 rungs)
        ]
        # On RIGHT (-X) front shoulder, diagonal sling sweeps across u ~ [0.50..0.70], keep right front
        # MOLLE slightly sleeker so sling clears cleanly above it!
        for u_a, u_b, n_loops, arch in molle_segments:
            local_arch = arch * (0.65 if (side_name == "R" and u_a > 0.45) else 1.0)
            n_sub = n_loops * 5
            m_pts: list[Vector] = []
            m_nrms: list[Vector] = []
            for k in range(n_sub + 1):
                f = k / float(n_sub)
                u = u_a + (u_b - u_a) * f
                p, n, _t = sample_curve_at_u(pts, nrms, u)
                phase = (f * n_loops) % 1.0
                lift = math.sin(phase * math.pi) * local_arch
                # Center strip sits cleanly on outer pad face
                m_pts.append(p + n * (pad_thick * 0.56 + 0.0012 + lift))
                m_nrms.append(n)
            bm_add_strap(bm_molle, m_pts, m_nrms, widths=0.028, thicknesses=0.0026, closed_u=False, mat_idx=0, v_scale=0.12)

            # Horizontal stitched MOLLE cross-rungs / bar-tacks between loops (classic tactical PALS grid!)
            for b_idx in range(n_loops + 1):
                u_bar = u_a + (u_b - u_a) * (b_idx / float(n_loops))
                p, n, tang = sample_curve_at_u(pts, nrms, u_bar)
                side_v = tang.cross(n).normalized()
                # Short horizontal stitched webbing bar spanning pad width (~42 mm)
                b_pts = [
                    p - side_v * 0.021 + n * (pad_thick * 0.58 + 0.0015),
                    p + n * (pad_thick * 0.62 + 0.0020),
                    p + side_v * 0.021 + n * (pad_thick * 0.58 + 0.0015),
                ]
                bm_add_strap(bm_molle, b_pts, [n, n, n], widths=0.0075, thicknesses=0.0022, closed_u=False, mat_idx=0, v_scale=0.08)

        # ---- Upper-Back & Upper-Front Shoulder D-Rings (matches leo_back_quiver_ref_1798646556117.jpg!) ----
        # Back D-ring on BOTH shoulders at u=0.255 (Z ~ 1.462 m, keeps shoulder_max_z <= 1.540 m!)
        p_bd, n_bd, t_bd = sample_curve_at_u(pts, nrms, 0.255)
        sd_bd = t_bd.cross(n_bd).normalized()
        # Downward along back is -t_bd (since u goes back->front)
        bm_add_d_ring(
            bm_hw,
            center=p_bd + n_bd * (pad_thick * 0.62 + 0.0038),
            side_dir=sd_bd,
            down_dir=-t_bd,
            out_dir=n_bd,
            width=0.032,
            height=0.024,
            wire_r=0.0026,
            mat_idx=0,
        )
        # Retaining webbing tab holding the back D-ring flat bar
        tab_pts = [
            p_bd + t_bd * 0.008 + n_bd * (pad_thick * 0.55 + 0.0015),
            p_bd + n_bd * (pad_thick * 0.62 + 0.0068),
            p_bd - t_bd * 0.006 + n_bd * (pad_thick * 0.55 + 0.0015),
        ]
        bm_add_strap(bm_molle, tab_pts, [n_bd, n_bd, n_bd], widths=0.020, thicknesses=0.0024, closed_u=False, mat_idx=0, v_scale=0.08)

        # Front upper shoulder D-ring on LEFT (+X) at u=0.58; on RIGHT (-X) omit or place slightly lateral-high
        # so the diagonal chest sling passes cleanly over right shoulder with zero collision!
        if side_name == "L":
            p_fd, n_fd, t_fd = sample_curve_at_u(pts, nrms, 0.58)
            sd_fd = t_fd.cross(n_fd).normalized()
            bm_add_d_ring(
                bm_hw,
                center=p_fd + n_fd * (pad_thick * 0.62 + 0.0036),
                side_dir=sd_fd,
                down_dir=t_fd,
                out_dir=n_fd,
                width=0.030,
                height=0.022,
                wire_r=0.0024,
                mat_idx=0,
            )
            ftab_pts = [
                p_fd - t_fd * 0.007 + n_fd * (pad_thick * 0.55 + 0.0015),
                p_fd + n_fd * (pad_thick * 0.62 + 0.0064),
                p_fd + t_fd * 0.007 + n_fd * (pad_thick * 0.55 + 0.0015),
            ]
            bm_add_strap(bm_molle, ftab_pts, [n_fd, n_fd, n_fd], widths=0.020, thicknesses=0.0024, closed_u=False, mat_idx=0, v_scale=0.08)

        # ---- Lower transition rectangular adjuster buckles at front & back pad terminations ----
        # Back pad lower transition buckle (u = 0.0, Z ~ 1.318)
        p_b0, n_b0, t_b0 = sample_curve_at_u(pts, nrms, 0.01)
        bm_add_triglide(
            bm_hw,
            center=p_b0 - t_b0 * 0.010 + n_b0 * 0.0025,
            along_dir=-t_b0,
            out_dir=n_b0,
            strap_width=0.030,
            length=0.022,
            depth=0.0068,
            mat_idx=0,
        )
        # Front pad lower transition buckle (u = 1.0, Z ~ 1.248)
        p_f0, n_f0, t_f0 = sample_curve_at_u(pts, nrms, 0.99)
        bm_add_triglide(
            bm_hw,
            center=p_f0 + t_f0 * 0.010 + n_f0 * 0.0025,
            along_dir=t_f0,
            out_dir=n_f0,
            strap_width=0.030,
            length=0.022,
            depth=0.0068,
            mat_idx=0,
        )

    # ---- Front Horizontal Sternum Strap + Center Fastex Buckle (Z ~ 1.385 m) ----
    bm_straps = bmesh.new()
    z_stern = 1.386
    stern_pts: list[Vector] = []
    stern_nrms: list[Vector] = []
    n_st = 25
    # Sample horizontal arc across chest from RIGHT (-X) pad to LEFT (+X) pad
    # Azimuth phi_rad=0 is -Y (front), +/-0.76 rad reaches X ~ +/-0.148
    for i in range(n_st):
        f = i / float(n_st - 1)
        # Directly sample by X across chest using inward +Y raycast for exact contour!
        x = -0.144 + 0.288 * f
        origin = Vector((x, -0.38, z_stern))
        hit, nrm, _idx, dist = bvh_torso.ray_cast(origin, Vector((0.0, 1.0, 0.0)), 0.36)
        if hit is not None:
            # Slight lift at outer ends where it joins the shoulder pads
            pad_lift = 0.0055 * (abs(x) / 0.144) ** 2.5
            p = hit + Vector((0.0, -(0.0048 + pad_lift), 0.0))
            n = nrm.normalized() if (nrm is not None and nrm.y < 0) else Vector((0.0, -1.0, 0.0))
            n = (Vector((0.0, -1.0, 0.0)) * 0.65 + n * 0.35).normalized()
        else:
            p = Vector((x, -0.130, z_stern))
            n = Vector((0.0, -1.0, 0.0))
        stern_pts.append(p)
        stern_nrms.append(n)
    stern_pts = smooth_curve_pts(stern_pts, sigma_idx=1.4, preserve_ends=False)
    bm_add_strap(bm_straps, stern_pts, stern_nrms, widths=0.023, thicknesses=0.0036, closed_u=False, mat_idx=0, v_scale=0.10)

    # Center front sternum Fastex buckle (X = 0.0, Z ~ 1.386 m)
    mid_st = stern_pts[n_st // 2]
    mid_st_n = stern_nrms[n_st // 2]
    bm_add_fastex_buckle(
        bm_hw,
        center=mid_st + mid_st_n * 0.0024,
        x_dir=Vector((1.0, 0.0, 0.0)),
        z_dir=Vector((0.0, 0.0, 1.0)),
        out_dir=mid_st_n,
        width=0.048,
        height=0.027,
        depth=0.0095,
        mat_idx=0,
    )

    # ---- Upper-Back Horizontal Bridge Strap + Center Fastex Buckle (Z ~ 1.406 m) ----
    z_back_br = 1.406
    bbr_pts: list[Vector] = []
    bbr_nrms: list[Vector] = []
    for i in range(n_st):
        f = i / float(n_st - 1)
        x = -0.130 + 0.260 * f
        origin = Vector((x, 0.38, z_back_br))
        hit, nrm, _idx, dist = bvh_torso.ray_cast(origin, Vector((0.0, -1.0, 0.0)), 0.36)
        if hit is not None:
            pad_lift = 0.0052 * (abs(x) / 0.130) ** 2.5
            p = hit + Vector((0.0, 0.0048 + pad_lift, 0.0))
            n = nrm.normalized() if (nrm is not None and nrm.y > 0) else Vector((0.0, 1.0, 0.0))
            n = (Vector((0.0, 1.0, 0.0)) * 0.65 + n * 0.35).normalized()
        else:
            p = Vector((x, 0.112, z_back_br))
            n = Vector((0.0, 1.0, 0.0))
        bbr_pts.append(p)
        bbr_nrms.append(n)
    bbr_pts = smooth_curve_pts(bbr_pts, sigma_idx=1.4, preserve_ends=False)
    bm_add_strap(bm_straps, bbr_pts, bbr_nrms, widths=0.025, thicknesses=0.0038, closed_u=False, mat_idx=0, v_scale=0.10)

    # Center upper-back Fastex buckle (X = 0.0, Z ~ 1.406 m — matches leo_back_quiver_ref 1:1!)
    mid_bb = bbr_pts[n_st // 2]
    mid_bb_n = bbr_nrms[n_st // 2]
    bm_add_fastex_buckle(
        bm_hw,
        center=mid_bb + mid_bb_n * 0.0024,
        x_dir=Vector((-1.0, 0.0, 0.0)),
        z_dir=Vector((0.0, 0.0, 1.0)),
        out_dir=mid_bb_n,
        width=0.050,
        height=0.029,
        depth=0.0100,
        mat_idx=0,
    )

    # ---- Lower-Back Lumbar Stabilizer Pad (contoured 2D manifold shell matching leo_back_quiver_ref!) ----
    bm_lumbar = bmesh.new()
    uv_lum = _ensure_uv_layer(bm_lumbar)
    z_lum = 1.178
    lum_x_half = 0.116
    lum_z_half = 0.036
    n_lx, n_lz = 24, 10
    lum_out_grid: list[list[bmesh.types.BMVert]] = []
    lum_in_grid: list[list[bmesh.types.BMVert]] = []

    # Sample smooth exterior back Y across full (x, z) domain
    lxs = [-lum_x_half + 2.0 * lum_x_half * (i / float(n_lx)) for i in range(n_lx + 1)]
    lzs = [z_lum - lum_z_half + 2.0 * lum_z_half * (j / float(n_lz)) for j in range(n_lz + 1)]
    raw_y = [[0.0] * (n_lz + 1) for _ in range(n_lx + 1)]
    for i, x in enumerate(lxs):
        for j, z in enumerate(lzs):
            hit, _nrm, _idx, _d = bvh_sweater.ray_cast(Vector((x, 0.36, z)), Vector((0.0, -1.0, 0.0)), 0.34)
            raw_y[i][j] = hit.y if hit is not None else 0.090
    # Smooth upper-envelope in X then Z so lumbar pad hugs back cleanly with 0 face penetrations!
    sm_y = [[0.0] * (n_lz + 1) for _ in range(n_lx + 1)]
    for j in range(n_lz + 1):
        fn_x = cu._gaussian_mollify_1d(lxs, [raw_y[i][j] for i in range(n_lx + 1)], sigma=0.022, upper_envelope=True)
        for i in range(n_lx + 1):
            sm_y[i][j] = fn_x(lxs[i])
    sm_y2 = [[0.0] * (n_lz + 1) for _ in range(n_lx + 1)]
    for i in range(n_lx + 1):
        fn_z = cu._gaussian_mollify_1d(lzs, [sm_y[i][j] for j in range(n_lz + 1)], sigma=0.015, upper_envelope=True)
        for j in range(n_lz + 1):
            sm_y2[i][j] = fn_z(lzs[j])

    for i in range(n_lx + 1):
        u = -1.0 + 2.0 * (i / float(n_lx))
        o_row: list[bmesh.types.BMVert] = []
        i_row: list[bmesh.types.BMVert] = []
        for j in range(n_lz + 1):
            v = -1.0 + 2.0 * (j / float(n_lz))
            # Superellipse-rounded pad corners (power 4.0)
            r_sq = max(abs(u), abs(v))
            if r_sq < 1e-6:
                su, sv = 0.0, 0.0
            else:
                norm_p = (abs(u) ** 4.0 + abs(v) ** 4.0) ** 0.25
                sc = r_sq / max(1e-6, norm_p)
                su, sv = u * sc, v * sc
            x = su * lum_x_half
            z = z_lum + sv * lum_z_half
            # Bilinear interpolate smooth exterior back Y
            fx = (x + lum_x_half) / (2.0 * lum_x_half) * n_lx
            fz = (z - (z_lum - lum_z_half)) / (2.0 * lum_z_half) * n_lz
            ix = min(n_lx - 1, max(0, int(math.floor(fx))))
            iz = min(n_lz - 1, max(0, int(math.floor(fz))))
            tx, tz = max(0.0, min(1.0, fx - ix)), max(0.0, min(1.0, fz - iz))
            y_surf = (
                (sm_y2[ix][iz] * (1 - tx) + sm_y2[ix + 1][iz] * tx) * (1 - tz)
                + (sm_y2[ix][iz + 1] * (1 - tx) + sm_y2[ix + 1][iz + 1] * tx) * tz
            )
            edge_d = max(0.0, 1.0 - r_sq)
            bev = min(1.0, edge_d / 0.14)
            bev_s = bev * bev * (3.0 - 2.0 * bev)
            y_in = y_surf + 0.0034
            y_out = y_in + 0.0018 + 0.0044 * bev_s
            o_row.append(bm_lumbar.verts.new(Vector((x, y_out, z))))
            i_row.append(bm_lumbar.verts.new(Vector((x, y_in, z))))
        lum_out_grid.append(o_row)
        lum_in_grid.append(i_row)

    for i in range(n_lx):
        for j in range(n_lz):
            u0, u1 = i / float(n_lx) * 0.24, (i + 1) / float(n_lx) * 0.24
            v0, v1 = j / float(n_lz) * 0.08, (j + 1) / float(n_lz) * 0.08
            fo = bm_lumbar.faces.new((lum_out_grid[i][j], lum_out_grid[i + 1][j], lum_out_grid[i + 1][j + 1], lum_out_grid[i][j + 1]))
            fo.material_index = 0
            for lp, uv_c in zip(fo.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                lp[uv_lum].uv = uv_c
            fi = bm_lumbar.faces.new((lum_in_grid[i][j], lum_in_grid[i][j + 1], lum_in_grid[i + 1][j + 1], lum_in_grid[i + 1][j]))
            fi.material_index = 0
            for lp, uv_c in zip(fi.loops, ((u0, v0), (u0, v1), (u1, v1), (u1, v0))):
                lp[uv_lum].uv = uv_c
    # Perimeter rim quads closing lumbar pad solid (100% manifold!)
    for i in range(n_lx):
        for (a, b, c, d) in (
            (lum_out_grid[i][0], lum_in_grid[i][0], lum_in_grid[i + 1][0], lum_out_grid[i + 1][0]),
            (lum_out_grid[i + 1][n_lz], lum_in_grid[i + 1][n_lz], lum_in_grid[i][n_lz], lum_out_grid[i][n_lz]),
        ):
            fr = bm_lumbar.faces.new((a, b, c, d))
            fr.material_index = 1
            for lp, uv_c in zip(fr.loops, ((0.0, 0.0), (0.02, 0.0), (0.02, 0.02), (0.0, 0.02))):
                lp[uv_lum].uv = uv_c
    for j in range(n_lz):
        for (a, b, c, d) in (
            (lum_out_grid[0][j + 1], lum_in_grid[0][j + 1], lum_in_grid[0][j], lum_out_grid[0][j]),
            (lum_out_grid[n_lx][j], lum_in_grid[n_lx][j], lum_in_grid[n_lx][j + 1], lum_out_grid[n_lx][j + 1]),
        ):
            fr = bm_lumbar.faces.new((a, b, c, d))
            fr.material_index = 1
            for lp, uv_c in zip(fr.loops, ((0.0, 0.0), (0.02, 0.0), (0.02, 0.02), (0.0, 0.02))):
                lp[uv_lum].uv = uv_c

    lumbar_obj = create_mesh_object_from_bm("Harness_BackLumbarPad", bm_lumbar, [mats["cordura_olive"], mats["webbing_olive"]], col, smooth_angle_deg=42.0)
    guard_mesh_clearance(lumbar_obj, bvh_sweater, min_gap_m=0.0028)

    # ---- Vertical Rear Suspension Straps (rear pad tips -> lumbar pad) & Lower Diagonal Rib-Wrap Straps ----
    for side_name, sgn in (("L", 1.0), ("R", -1.0)):
        pts_p, nrms_p, _ = pad_curves[side_name]
        # 1) Rear vertical suspension strap: u=0.0 (Z~1.318, |X|~0.128) down to lumbar pad (Z~1.178, |X|~0.102)
        v_pts: list[Vector] = []
        v_nrms: list[Vector] = []
        n_v = 18
        p_top_ref = pts_p[0]
        for k in range(n_v):
            f = k / float(n_v - 1)
            z = p_top_ref.z * (1.0 - f) + z_lum * f
            x = sgn * (0.128 * (1.0 - f) + 0.102 * f)
            origin = Vector((x, 0.36, z))
            hit, nrm, _idx, dist = bvh_torso.ray_cast(origin, Vector((0.0, -1.0, 0.0)), 0.34)
            if hit is not None:
                # Slight smooth elevation at lumbar join & pad buckle join
                end_lift = 0.0022 * (math.exp(-((f / 0.18) ** 2)) + math.exp(-(((1.0 - f) / 0.18) ** 2)))
                p = hit + Vector((0.0, 0.0052 + end_lift, 0.0))
                n = nrm.normalized() if (nrm is not None and nrm.y > 0) else Vector((0.0, 1.0, 0.0))
                n = (Vector((0.0, 1.0, 0.0)) * 0.65 + n * 0.35).normalized()
            else:
                p = Vector((x, 0.102, z))
                n = Vector((0.0, 1.0, 0.0))
            v_pts.append(p)
            v_nrms.append(n)
        v_pts = smooth_curve_pts(v_pts, sigma_idx=1.3, preserve_ends=False)
        bm_add_strap(bm_straps, v_pts, v_nrms, widths=0.027, thicknesses=0.0036, closed_u=False, mat_idx=0, v_scale=0.10)

        # 2) Lower diagonal rib-wrap tension strap: from front shoulder pad tip (Z~1.248, front-lateral)
        #    sweeping cleanly around lower ribcage under the arm (Z~1.178) into lumbar pad side & rear pad!
        #    Azimuth phi_rad: front pad is at phi = sgn * 0.85 rad -> flank sgn * pi/2 -> back lumbar sgn * 2.48 rad
        rib_pts: list[Vector] = []
        rib_nrms: list[Vector] = []
        n_rib = 34
        phi_start = sgn * 0.84
        phi_end = sgn * 2.42
        z_front_tip = pts_p[-1].z
        for k in range(n_rib):
            f = k / float(n_rib - 1)
            phi = phi_start + (phi_end - phi_start) * f
            # Smooth drop from front tip (1.248) down to lower-rib waist belt height (1.178)
            sm = f * f * (3.0 - 2.0 * f)
            z = z_front_tip * (1.0 - sm) + z_lum * sm
            p_surf, n_surf = sample_torso_cylindrical(bvh_torso, z=z, phi_rad=phi, band_dz=0.012)
            rib_pts.append(p_surf + n_surf * 0.0052)
            rib_nrms.append(n_surf)
        rib_pts = smooth_curve_pts(rib_pts, sigma_idx=1.5, preserve_ends=False)
        bm_add_strap(bm_straps, rib_pts, rib_nrms, widths=0.027, thicknesses=0.0036, closed_u=False, mat_idx=0, v_scale=0.10)

        # Flank ladder-lock adjuster buckle on lower rib-wrap strap (visible in leo_back_quiver_ref right side & profile!)
        p_fb, n_fb, t_fb = sample_curve_at_u(rib_pts, rib_nrms, 0.68)
        bm_add_triglide(
            bm_hw,
            center=p_fb + n_fb * 0.0018,
            along_dir=t_fb,
            out_dir=n_fb,
            strap_width=0.028,
            length=0.024,
            depth=0.0068,
            mat_idx=0,
        )

        # 3) Upper-flank Y-brace diagonal strap (matches back.jpg rear V-straps angling from rear shoulder tip
        #    outward to the flank rib-wrap junction!)
        yb_pts: list[Vector] = []
        yb_nrms: list[Vector] = []
        n_yb = 20
        phi_yb_start = sgn * 2.26  # rear pad bottom
        phi_yb_end = sgn * 1.48    # side flank meeting lower rib strap
        for k in range(n_yb):
            f = k / float(n_yb - 1)
            phi = phi_yb_start + (phi_yb_end - phi_yb_start) * f
            z = p_top_ref.z * (1.0 - f) + (z_lum + 0.016) * f
            p_surf, n_surf = sample_torso_cylindrical(bvh_torso, z=z, phi_rad=phi, band_dz=0.012)
            yb_pts.append(p_surf + n_surf * 0.0056)
            yb_nrms.append(n_surf)
        yb_pts = smooth_curve_pts(yb_pts, sigma_idx=1.3, preserve_ends=False)
        bm_add_strap(bm_straps, yb_pts, yb_nrms, widths=0.025, thicknesses=0.0034, closed_u=False, mat_idx=0, v_scale=0.10)

    molle_obj = create_mesh_object_from_bm("Harness_MOLLE_Webbing", bm_molle, [mats["webbing_olive"]], col, smooth_angle_deg=35.0)
    guard_mesh_clearance(molle_obj, bvh_sweater, min_gap_m=0.0035, max_z_cap=1.536)

    straps_obj = create_mesh_object_from_bm("Harness_Straps_Bridges", bm_straps, [mats["webbing_olive"]], col, smooth_angle_deg=38.0)
    guard_mesh_clearance(straps_obj, bvh_sweater, min_gap_m=0.0028)

    hw_obj = create_mesh_object_from_bm("Harness_Hardware_Buckles", bm_hw, mat_list_hw, col, smooth_angle_deg=32.0)
    guard_mesh_clearance(hw_obj, bvh_sweater, min_gap_m=0.0025)

    all_harness = pad_objs + [lumbar_obj, molle_obj, straps_obj, hw_obj]
    harness_info = {
        "pad_curves": pad_curves,
        "z_stern": z_stern,
        "z_back_br": z_back_br,
        "z_lum": z_lum,
        "sternum_buckle_center": [round(c, 5) for c in (mid_st + mid_st_n * 0.0024)],
        "back_buckle_center": [round(c, 5) for c in (mid_bb + mid_bb_n * 0.0024)],
    }
    return all_harness, harness_info


# ---------------------------------------------------------------------------
# 5. Build Part B: Strictly Asymmetric Diagonal Cross-Chest Quiver Sling
#    (RIGHT -X shoulder -> across sternum -> LEFT +X lower ribcage -> rear quiver base)
# ---------------------------------------------------------------------------

def build_diagonal_chest_sling(
    bvh_sweater: BVHTree,
    bvh_sweater_and_harness: BVHTree,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[list[bpy.types.Object], dict]:
    """Construct the strictly asymmetric RIGHT (-X) shoulder -> LEFT (+X) lower ribcage sling
    as ONE continuous razor-straight taut diagonal line across the front chest (zero elbow kink!)."""
    piv_y = 0.0
    piv_z = 1.150
    sling_thick = 0.0038
    sling_clear = 0.0024

    # Phase 1: Smooth C-infinity drape over RIGHT (-X) shoulder crest ONLY (upper-right back -> upper-right clavicle)
    # theta_rear = 1.24 (~Z=1.42 on back) -> theta_clav = 1.96 (~Z=1.478 on upper-right front clavicle)
    def _crest_x(u: float) -> float:
        return -0.124 * (1.0 - u) + (-0.138) * u

    pts_crest, nrms_crest, _meta = cu.sample_polar_surface_envelope(
        bvh_sweater_and_harness,
        piv_y=piv_y,
        piv_z=piv_z,
        theta_start=1.24,
        theta_end=1.96,
        x_fn=_crest_x,
        n_samples=18,
        sigma_theta=0.14,
        clearance_m=sling_clear + sling_thick * 0.5,
        x_band_half=0.020,
        max_z=1.5372,
    )

    # Phase 2: RAZOR-STRAIGHT taut diagonal across front chest from p_clav (-0.138, y, ~1.478)
    #          linearly down-left cleanly below center sternum Fastex buckle to LEFT (+X) lower ribcage (Z ~ 1.148)
    p_clav = pts_crest[-1]
    phi_start = math.atan2(p_clav.x, -(p_clav.y - (-0.012)))
    phi_flank = 1.34  # left outer ribcage flank (+X)
    z_start = p_clav.z
    z_flank = 1.146

    pts_diag: list[Vector] = []
    nrms_diag: list[Vector] = []
    n_diag = 38
    for k in range(1, n_diag):
        f = k / float(n_diag - 1)
        phi = phi_start + (phi_flank - phi_start) * f
        z = z_start + (z_flank - z_start) * f
        p_surf, n_surf = sample_torso_cylindrical(bvh_sweater_and_harness, z=z, phi_rad=phi, band_dz=0.014)
        pts_diag.append(p_surf + n_surf * (sling_clear + sling_thick * 0.5 + 0.0014))
        nrms_diag.append(n_surf)

    # Phase 3: Smooth continuation around LEFT (+X) lower flank behind to lower-left back (quiver base anchor)
    phi_back = 2.38
    z_back = 1.120
    pts_wrap: list[Vector] = []
    nrms_wrap: list[Vector] = []
    n_wrap = 18
    for k in range(1, n_wrap):
        f = k / float(n_wrap - 1)
        phi = phi_flank + (phi_back - phi_flank) * f
        z = z_flank + (z_back - z_flank) * math.sin(f * math.pi * 0.5)
        p_surf, n_surf = sample_torso_cylindrical(bvh_sweater_and_harness, z=z, phi_rad=phi, band_dz=0.014)
        pts_wrap.append(p_surf + n_surf * (sling_clear + sling_thick * 0.5 + 0.0014))
        nrms_wrap.append(n_surf)

    all_pts = smooth_curve_pts(pts_crest + pts_diag + pts_wrap, sigma_idx=1.8, preserve_ends=False)
    # Gaussian-smooth normals continuously across the crest->diagonal join (eliminates 1-ring collarbone twist pinch!)
    all_nrms = [n.normalized() for n in smooth_curve_pts(nrms_crest + nrms_diag + nrms_wrap, sigma_idx=2.6, preserve_ends=False)]

    # Lift centerline cleanly across FULL strap width [-0.022, 0, +0.022] above exterior sweater BEFORE sweeping!
    for idx_p in range(len(all_pts)):
        p = all_pts[idx_p]
        n = all_nrms[idx_p]
        if p.z < 1.490:
            tang = (all_pts[min(len(all_pts) - 1, idx_p + 1)] - all_pts[max(0, idx_p - 1)]).normalized()
            sv = tang.cross(n)
            sv = sv.normalized() if sv.length > 1e-5 else Vector((1.0, 0.0, 0.0))
            worst_deficit = 0.0
            for lat in (-0.022, -0.011, 0.0, 0.011, 0.022):
                probe = p + sv * lat
                loc, nrm, _i, _d = bvh_sweater.find_nearest(probe)
                if loc is not None and nrm is not None:
                    sd = (probe - loc).dot(nrm.normalized())
                    deficit = 0.0068 - sd
                    if deficit > worst_deficit:
                        worst_deficit = deficit
            if worst_deficit > 0.0:
                all_pts[idx_p] = p + n * worst_deficit
    all_pts = smooth_curve_pts(all_pts, sigma_idx=1.1, preserve_ends=False)

    # Smoothly cap centerline Z strictly <= 1.5372 m BEFORE sweeping geometry (zero face squashing!)
    for p in all_pts:
        if p.z > 1.5372:
            p.z = 1.5372

    m = len(all_pts)
    # Find index where diagonal crosses mid-chest (X ~ +0.010, Y < -0.05) for tri-glide & taper
    best_idx = int(m * 0.50)
    best_dx = 99.0
    for k in range(int(m * 0.25), int(m * 0.78)):
        if all_pts[k].y < -0.05:
            d = abs(all_pts[k].x - 0.008)
            if d < best_dx:
                best_dx = d
                best_idx = k
    best_u = best_idx / float(m - 1)

    widths: list[float] = []
    thicks: list[float] = []
    for i in range(m):
        u = i / float(m - 1)
        if u < best_u - 0.03:
            widths.append(0.044)
            thicks.append(0.0038)
        elif u < best_u + 0.05:
            t = (u - (best_u - 0.03)) / 0.08
            sm = t * t * (3.0 - 2.0 * t)
            widths.append(0.044 * (1.0 - sm) + 0.036 * sm)
            thicks.append(0.0038 * (1.0 - sm) + 0.0034 * sm)
        else:
            widths.append(0.036)
            thicks.append(0.0034)

    bm_sling = bmesh.new()
    bm_add_strap(bm_sling, all_pts, all_nrms, widths=widths, thicknesses=thicks, closed_u=False, crowned=False, mat_idx=0, v_scale=0.14)

    # Stitched cross-rungs along the upper front diagonal padded stretch (below shoulder crest down to tri-glide!)
    u_rung_a = 0.24
    u_rung_b = max(u_rung_a + 0.14, best_u - 0.05)
    for r_idx in range(5):
        ur = u_rung_a + (u_rung_b - u_rung_a) * (r_idx / 4.0)
        p, n, tang = sample_curve_at_u(all_pts, all_nrms, ur)
        side_v = tang.cross(n).normalized()
        r_pts = [
            p - side_v * 0.019 + n * 0.0024,
            p + n * 0.0032,
            p + side_v * 0.019 + n * 0.0024,
        ]
        bm_add_strap(bm_sling, r_pts, [n, n, n], widths=0.0085, thicknesses=0.0022, closed_u=False, mat_idx=0, v_scale=0.08)

    # Subtle stitched edge lines along upper front diagonal sling (strictly below shoulder crest!)
    i_st_a = int(m * 0.24)
    i_st_b = max(i_st_a + 4, best_idx - 2)
    for es in (-1.0, 1.0):
        sp: list[Vector] = []
        sn: list[Vector] = []
        for i in range(i_st_a, i_st_b):
            p = all_pts[i]
            n = all_nrms[i]
            tang = (all_pts[min(m - 1, i + 1)] - all_pts[max(0, i - 1)]).normalized()
            sv = tang.cross(n).normalized()
            sp.append(p + sv * (es * (widths[i] * 0.5 - 0.0038)) + n * (thicks[i] * 0.52))
            sn.append(n)
        bm_add_stitch_dashes(bm_sling, sp, sn, dash_len=0.0048, gap_len=0.0036, radius=0.00078, lift=0.00032, mat_idx=1)

    sling_obj = create_mesh_object_from_bm("Sling_Diagonal_Chest", bm_sling, [mats["webbing_olive"], mats["stitch_olive"]], col, smooth_angle_deg=38.0)

    def _sling_push(wp: Vector, nh: Vector) -> Vector:
        if wp.z > 1.505:
            out_xy = Vector((nh.x, nh.y, 0.0))
            if out_xy.length > 0.2:
                return out_xy.normalized()
        return nh

    guard_mesh_clearance(sling_obj, bvh_sweater, min_gap_m=0.0022, push_bias_fn=_sling_push, max_z_cap=None)

    # ---- Matte-Black Tri-Glide Adjuster Slider + Keeper at Mid-Chest + Left Flank Anchor ----
    bm_shw = bmesh.new()
    p_tg, n_tg, t_tg = sample_curve_at_u(all_pts, all_nrms, best_u)
    bm_add_triglide(
        bm_shw,
        center=p_tg + n_tg * 0.0044,
        along_dir=t_tg,
        out_dir=n_tg,
        strap_width=0.038,
        length=0.028,
        depth=0.0074,
        mat_idx=0,
    )
    p_kp, n_kp, t_kp = sample_curve_at_u(all_pts, all_nrms, min(0.95, best_u + 0.055))
    bm_add_triglide(
        bm_shw,
        center=p_kp + n_kp * 0.0038,
        along_dir=t_kp,
        out_dir=n_kp,
        strap_width=0.037,
        length=0.013,
        depth=0.0066,
        mat_idx=0,
    )
    p_lf, n_lf, t_lf = sample_curve_at_u(all_pts, all_nrms, 0.78)
    bm_add_triglide(
        bm_shw,
        center=p_lf + n_lf * 0.0042,
        along_dir=t_lf,
        out_dir=n_lf,
        strap_width=0.037,
        length=0.025,
        depth=0.0070,
        mat_idx=0,
    )

    shw_obj = create_mesh_object_from_bm("Sling_Hardware_TriGlide", bm_shw, [mats["polymer_black"]], col, smooth_angle_deg=32.0)
    guard_mesh_clearance(shw_obj, bvh_sweater, min_gap_m=0.0038)

    return [sling_obj, shw_obj], {
        "triglide_center": [round(c, 5) for c in (p_tg + n_tg * 0.0044)],
        "left_flank_anchor": [round(c, 5) for c in (p_lf + n_lf * 0.0042)],
        "sling_back_start": [round(c, 5) for c in all_pts[0]],
        "sling_back_end": [round(c, 5) for c in all_pts[-1]],
    }


# ---------------------------------------------------------------------------
# 6. Build Part C: Diagonal Back-Mounted Tactical Quiver Tube + 7 Carbon Arrows
#    (Locked 1:1 to leo_back_quiver_ref_1798646556117.jpg)
# ---------------------------------------------------------------------------

def _fit_quiver_back_plane(
    bvh_back: BVHTree,
    base_xz: tuple[float, float],
    mouth_xz: tuple[float, float],
    rx_base: float,
    ry_base: float,
    rx_mouth: float,
    ry_mouth: float,
    min_gap_m: float = 0.0038,
) -> tuple[Vector, Vector, float]:
    """Compute exact snugly-seated (base_pos, mouth_pos) along the back so the oval quiver
    tube sits flush against the rear H-harness with >= min_gap_m clearance and ZERO floating gap."""
    x0, z0 = base_xz
    x1, z1 = mouth_xz
    dx, dz = x1 - x0, z1 - z0
    seg_len = math.hypot(dx, dz)
    # In-plane perpendicular vector (across quiver width) in XZ plane
    wx, wz = -dz / seg_len, dx / seg_len

    # Sample max +Y of rear sweater+harness across quiver's full footprint for s in [0, 1]
    samples_s: list[float] = []
    req_y: list[float] = []
    n_s = 40
    for i in range(n_s):
        f = i / float(n_s - 1)
        cx = x0 + dx * f
        cz = z0 + dz * f
        # Exact local radial profile (rolled mouth rim at f>0.90, base cap at f<0.11, sleek canvas body in between)
        dr = 0.0038 if f > 0.90 else (0.0022 if f < 0.11 else 0.0010)
        rx = rx_base * (1.0 - f) + rx_mouth * f + dr
        ry = ry_base * (1.0 - f) + ry_mouth * f + dr
        y_max_need = -1.0
        for lat_f in (-0.92, -0.60, -0.25, 0.0, 0.25, 0.60, 0.92):
            px = cx + wx * (rx * lat_f)
            pz = cz + wz * (rx * lat_f)
            local_depth = ry * math.sqrt(max(0.05, 1.0 - (lat_f * 0.92) ** 2))
            hit, _nrm, _idx, _dist = bvh_back.ray_cast(Vector((px, 0.42, pz)), Vector((0.0, -1.0, 0.0)), 0.42)
            if hit is not None:
                need = hit.y + local_depth + min_gap_m
                if need > y_max_need:
                    y_max_need = need
        if y_max_need > 0.0:
            samples_s.append(f)
            req_y.append(y_max_need)

    # Fit tightest upper-envelope straight line following natural upper-to-lower back slope (zero floating gap!)
    best_cost = 1e9
    best_y0, best_y1 = 0.135, 0.165
    for k in range(161):
        slope = -0.010 + 0.075 * (k / 160.0)
        b = max(ry_val - slope * f for f, ry_val in zip(samples_s, req_y))
        avg_gap = sum((b + slope * f) - ry_val for f, ry_val in zip(samples_s, req_y)) / len(samples_s)
        if avg_gap < best_cost:
            best_cost = avg_gap
            best_y0 = b
            best_y1 = b + slope

    base_pos = Vector((x0, best_y0, z0))
    mouth_pos = Vector((x1, best_y1, z1))
    return base_pos, mouth_pos, (mouth_pos - base_pos).length


def build_quiver_and_arrows(
    bvh_sweater: BVHTree,
    bvh_base_body: BVHTree,
    bvh_back_context: BVHTree,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[list[bpy.types.Object], dict]:
    """Build the diagonal back-mounted tactical quiver tube, rolled leather mouth collar,
    base cap w/ recessed gunmetal drainage grommet, flanking MOLLE daisy-chains, twin
    olive cinch straps + ladder-lock buckles, and 7 staggered carbon-fiber arrows."""
    # Exact placement locked to leo_back_quiver_ref_1798646556117.jpg:
    # Mouth: UPPER-RIGHT (-X) behind right shoulder blade, cleanly right of center upper-back Fastex buckle!
    # Base:  LOWER-LEFT (+X) at lower-left back/hip!
    rx_base, ry_base = 0.044, 0.031
    rx_mouth, ry_mouth = 0.054, 0.036
    base_pos, mouth_pos, q_len = _fit_quiver_back_plane(
        bvh_back_context,
        base_xz=(0.128, 1.036),
        mouth_xz=(-0.118, 1.430),
        rx_base=rx_base,
        ry_base=ry_base,
        rx_mouth=rx_mouth,
        ry_mouth=ry_mouth,
        min_gap_m=0.0036,
    )

    # Local orthonormal quiver frame:
    #   u_ax = along tube (base -> mouth)
    #   n_ax = outward back normal (~+Y)
    #   w_ax = lateral width across tube (parallel to back)
    u_ax = (mouth_pos - base_pos).normalized()
    w_ax = Vector((0.0, 1.0, 0.0)).cross(u_ax).normalized()
    n_ax = u_ax.cross(w_ax).normalized()
    if n_ax.y < 0.0:
        n_ax = -n_ax
        w_ax = -w_ax

    def q_pt(s: float, w: float, n: float) -> Vector:
        return base_pos + u_ax * s + w_ax * w + n_ax * n

    def q_radii(s: float) -> tuple[float, float]:
        f = max(0.0, min(1.0, s / q_len))
        rx = rx_base * (1.0 - f) + rx_mouth * f
        ry = ry_base * (1.0 - f) + ry_mouth * f
        return rx, ry

    # ---- 1. Main Watertight Hollow Quiver Tube + Rolled Leather Mouth Rim + Leather Base Cap ----
    # Materials for Quiver_Tube_Body:
    #   0: quiver_canvas, 1: leather_trim, 2: quiver_lining, 3: grommet_gunmetal, 4: stitch_olive
    q_mats = [
        mats["quiver_canvas"],
        mats["leather_trim"],
        mats["quiver_lining"],
        mats["grommet_gunmetal"],
        mats["stitch_olive"],
    ]
    bm_q = bmesh.new()

    s_cap_end = 0.042
    s_mouth_start = q_len - 0.034
    s_cinch_lo = q_len * 0.225
    s_cinch_hi = q_len * 0.720
    n_seg = 40  # smooth oval cross-section

    stations: list[tuple[float, float, int, float]] = [
        # Base cap bottom dome/bevel (leather_trim = 1)
        (0.000, -0.0080, 1, 2.15),
        (0.004, -0.0020, 1, 2.20),
        (0.010,  0.0016, 1, 2.20),
        (0.036,  0.0020, 1, 2.20),
        (s_cap_end - 0.002, 0.0018, 1, 2.18),
        (s_cap_end, 0.0000, 0, 2.15),
    ]
    n_body = 26
    for k in range(1, n_body):
        f = k / float(n_body)
        s = s_cap_end + (s_mouth_start - s_cap_end) * f
        pinch = (
            -0.0014 * math.exp(-(((s - s_cinch_lo) / 0.018) ** 2))
            -0.0014 * math.exp(-(((s - s_cinch_hi) / 0.018) ** 2))
        )
        bulge = 0.0008 * math.sin(f * math.pi)
        stations.append((s, pinch + bulge, 0, 2.12))

    # Mouth leather collar + plump rolled top rim + deep recessed hollow interior throat (26 cm deep!)
    stations.extend([
        (s_mouth_start, 0.0000, 1, 2.12),
        (s_mouth_start + 0.0025, 0.0022, 1, 2.15),
        (q_len - 0.010, 0.0024, 1, 2.15),
        (q_len - 0.004, 0.0038, 1, 2.15),
        (q_len,         0.0022, 1, 2.15),
        (q_len + 0.0018, -0.0008, 1, 2.12),
        (q_len - 0.0015, -0.0042, 1, 2.10),
        (q_len - 0.014,  -0.0052, 2, 2.08),
        (q_len - 0.080,  -0.0058, 2, 2.06),
        (q_len - 0.175,  -0.0062, 2, 2.04),
        (q_len - 0.265,  -0.0065, 2, 2.02),
    ])

    q_rings: list[list[Vector]] = []
    q_u: list[float] = []
    q_ring_mats: list[int] = []
    cum_u = 0.0
    prev_s, prev_dr = stations[0][0], stations[0][1]
    for idx_st, (s, dr, mi, pwr) in enumerate(stations):
        if idx_st > 0:
            cum_u += math.hypot(s - prev_s, dr - prev_dr)
        prev_s, prev_dr = s, dr
        rx0, ry0 = q_radii(s)
        rx = max(0.012, rx0 + dr)
        ry = max(0.010, ry0 + dr)
        inv_p = 2.0 / pwr
        ring: list[Vector] = []
        for k in range(n_seg):
            ang = 2.0 * math.pi * (k / float(n_seg))
            ca, sa = math.cos(ang), math.sin(ang)
            w_val = math.copysign(abs(ca) ** inv_p, ca) * rx
            n_val = math.copysign(abs(sa) ** inv_p, sa) * ry
            ring.append(q_pt(s, w_val, n_val))
        q_rings.append(ring)
        q_u.append(cum_u)
        q_ring_mats.append(mi)

    bm_add_loft(
        bm_q,
        q_rings,
        closed_u=False,
        cap_start=True,
        cap_end=True,
        ring_mat_indices=q_ring_mats[:-1],
        u_coords=q_u,
        v_scale=0.30,
    )

    # Double rows of crisp 3D saddle stitching on leather mouth collar & leather base cap!
    for s_st in (s_cap_end - 0.005, s_cap_end - 0.010, s_mouth_start + 0.0055, s_mouth_start + 0.0105):
        rx0, ry0 = q_radii(s_st)
        rx, ry = rx0 + 0.0023, ry0 + 0.0023
        st_pts = []
        st_nrms = []
        for k in range(45):
            ang = 2.0 * math.pi * (k / 44.0)
            ca, sa = math.cos(ang), math.sin(ang)
            w_v = math.copysign(abs(ca) ** (2.0 / 2.18), ca) * rx
            n_v = math.copysign(abs(sa) ** (2.0 / 2.18), sa) * ry
            st_pts.append(q_pt(s_st, w_v, n_v))
            st_nrms.append((w_ax * (ca / rx) + n_ax * (sa / ry)).normalized())
        bm_add_stitch_dashes(bm_q, st_pts, st_nrms, dash_len=0.0044, gap_len=0.0032, radius=0.00062, lift=0.00028, mat_idx=4)

    # ---- Recessed Gunmetal Drainage Grommet on Base Cap (matches leo_back_quiver_ref bottom-left!) ----
    s_grom = 0.0195
    rx_g, ry_g = q_radii(s_grom)
    grom_center = q_pt(s_grom, -0.008, ry_g + 0.0016)
    grom_n = n_ax
    g_pts = []
    for k in range(20):
        ang = 2.0 * math.pi * (k / 20.0)
        g_pts.append(grom_center + (w_ax * math.cos(ang) + u_ax * math.sin(ang)) * 0.0056 + grom_n * 0.0012)
    bm_add_tube(bm_q, g_pts, radii=0.0017, sides=10, closed_u=True, mat_idx=3)
    bore_rings = []
    for dz_g, rad_g in ((-0.0010, 0.0042), (0.0006, 0.0042)):
        bore_rings.append([
            grom_center + (w_ax * math.cos(2.0 * math.pi * k / 16) + u_ax * math.sin(2.0 * math.pi * k / 16)) * rad_g + grom_n * dz_g
            for k in range(16)
        ])
    bm_add_loft(bm_q, bore_rings, closed_u=False, cap_start=True, cap_end=True, mat_idx=2)

    quiver_obj = create_mesh_object_from_bm("Quiver_Tube_Body", bm_q, q_mats, col, smooth_angle_deg=42.0)
    bvh_quiver = cu.build_bvh_from_object(quiver_obj, evaluated=True)

    # ---- 2. Flanking Longitudinal MOLLE Daisy-Chains + Twin Horizontal Olive Cinch Straps + Buckles ----
    bm_qc = bmesh.new()
    qc_mats = [mats["webbing_olive"], mats["polymer_black"]]

    s_molle_0 = s_cap_end + 0.010
    s_molle_1 = s_mouth_start - 0.010
    n_daisy = 8
    for flank_sgn in (-1.0, 1.0):
        ang_flank = math.pi * 0.5 - flank_sgn * 0.88
        ca, sa = math.cos(ang_flank), math.sin(ang_flank)
        d_pts: list[Vector] = []
        d_nrms: list[Vector] = []
        n_sub = n_daisy * 5
        for k in range(n_sub + 1):
            f = k / float(n_sub)
            s = s_molle_0 + (s_molle_1 - s_molle_0) * f
            rx0, ry0 = q_radii(s)
            w_v = math.copysign(abs(ca) ** (2.0 / 2.12), ca) * (rx0 + 0.0022)
            n_v = math.copysign(abs(sa) ** (2.0 / 2.12), sa) * (ry0 + 0.0022)
            n_out = (w_ax * (ca / rx0) + n_ax * (sa / ry0)).normalized()
            phase = (f * n_daisy) % 1.0
            arch = math.sin(phase * math.pi) * 0.0032
            d_pts.append(q_pt(s, w_v, n_v) + n_out * arch)
            d_nrms.append(n_out)
        bm_add_strap(bm_qc, d_pts, d_nrms, widths=0.016, thicknesses=0.0026, closed_u=False, mat_idx=0, v_scale=0.10)

        for b_i in range(n_daisy + 1):
            f = b_i / float(n_daisy)
            s = s_molle_0 + (s_molle_1 - s_molle_0) * f
            rx0, ry0 = q_radii(s)
            w_v = math.copysign(abs(ca) ** (2.0 / 2.12), ca) * (rx0 + 0.0026)
            n_v = math.copysign(abs(sa) ** (2.0 / 2.12), sa) * (ry0 + 0.0026)
            n_out = (w_ax * (ca / rx0) + n_ax * (sa / ry0)).normalized()
            side_t = u_ax.cross(n_out).normalized()
            bt = [q_pt(s, w_v, n_v) - side_t * 0.009, q_pt(s, w_v, n_v) + n_out * 0.0014, q_pt(s, w_v, n_v) + side_t * 0.009]
            bm_add_strap(bm_qc, bt, [n_out, n_out, n_out], widths=0.0042, thicknesses=0.0022, closed_u=False, mat_idx=0, v_scale=0.06)

    for s_c, buckle_w_off in ((s_cinch_lo, -0.002), (s_cinch_hi, 0.002)):
        rx0, ry0 = q_radii(s_c)
        c_pts: list[Vector] = []
        c_nrms: list[Vector] = []
        n_c = 44
        for k in range(n_c):
            ang = 2.0 * math.pi * (k / float(n_c))
            ca, sa = math.cos(ang), math.sin(ang)
            rad_clear = 0.0038 if sa >= 0.0 else 0.0020
            rx = rx0 + rad_clear
            ry = ry0 + rad_clear
            w_v = math.copysign(abs(ca) ** (2.0 / 2.14), ca) * rx
            n_v = math.copysign(abs(sa) ** (2.0 / 2.14), sa) * ry
            n_out = (w_ax * (ca / rx) + n_ax * (sa / ry)).normalized()
            c_pts.append(q_pt(s_c, w_v, n_v))
            c_nrms.append(n_out)
        bm_add_strap(bm_qc, c_pts, c_nrms, widths=0.025, thicknesses=0.0032, closed_u=True, mat_idx=0, v_scale=0.10)

        b_center = q_pt(s_c, buckle_w_off, ry0 + 0.0066)
        bm_add_triglide(
            bm_qc,
            center=b_center,
            along_dir=w_ax,
            out_dir=n_ax,
            strap_width=0.026,
            length=0.032,
            depth=0.0076,
            mat_idx=1,
        )

    # Compact flush rear lashing straps securing quiver cinch bands snugly against rear harness (no protruding stilts!)
    for s_c in (s_cinch_lo, s_cinch_hi):
        rx0, ry0 = q_radii(s_c)
        p_q_mid = q_pt(s_c, 0.0, -(ry0 + 0.0014))
        hit, _h_nrm, _idx, _dist = bvh_back_context.ray_cast(p_q_mid + Vector((0.0, 0.010, 0.0)), Vector((0.0, -1.0, 0.0)), 0.045)
        if hit is not None:
            p_anchor = hit + Vector((0.0, 0.0022, 0.0))
            gap = (p_q_mid - p_anchor).length
            if 0.0018 < gap < 0.032:
                # Curved flush mounting strap hugging along quiver width & seated onto harness
                p_l = q_pt(s_c, -rx0 * 0.42, -(ry0 + 0.0010))
                p_r = q_pt(s_c,  rx0 * 0.42, -(ry0 + 0.0010))
                l_pts = [p_l, p_anchor, p_r]
                bm_add_strap(bm_qc, l_pts, [-n_ax, -n_ax, -n_ax], widths=0.022, thicknesses=0.0030, closed_u=False, mat_idx=0, v_scale=0.08)

    q_cinch_obj = create_mesh_object_from_bm("Quiver_MOLLE_CinchStraps", bm_qc, qc_mats, col, smooth_angle_deg=35.0)
    guard_mesh_clearance(q_cinch_obj, bvh_sweater, min_gap_m=0.0024)

    # ---- 3. 7 Staggered Matte-Black Carbon-Fiber Arrows (0 Inter-Arrow Overlaps, 0 Rim Clips!) ----
    a_mats = [
        mats["arrow_carbon"],
        mats["arrow_collar"],
        mats["polymer_black"],
        mats["fletching_olive"],
        mats["fletching_crimson"],
    ]
    bm_arrows = bmesh.new()

    # Compact natural 2-row staggered fan inside the oval throat (inner_rx ~ 0.048, inner_ry ~ 0.032)
    # Each tuple: (mouth_w, mouth_n, splay_w, splay_n, protrude_m, pref_roll_deg, cock_idx)
    # Carefully fanned & height-staggered so all 7 arrows show crisp alternating olive + crimson 3-vane
    # fletchings with ZERO inter-arrow overlaps and ZERO quiver-rim clips!
    arrow_base_specs = [
        # Outer-back row (4 arrows: mouth dw=22.5mm, splay dsw=0.063 -> 15.9mm deep, 33.2mm at fletching!)
        (-0.0340,  0.0135, -0.095,  0.044, 0.238,  22.0, 0),  # Arrow 1 (inner-left highest, olive-prominent)
        (-0.0115,  0.0155, -0.032,  0.052, 0.220, 132.0, 0),  # Arrow 2 (crimson cock-vane prominent!)
        ( 0.0115,  0.0155,  0.032,  0.050, 0.204,  48.0, 0),  # Arrow 3 (olive + crimson peek)
        ( 0.0340,  0.0130,  0.095,  0.040, 0.186, 152.0, 0),  # Arrow 4 (outer-right crimson cock-vane!)
        # Inner-front row (3 arrows: mouth dn=28mm from back row -> 18.6mm deep, 42mm at fletching!)
        (-0.0230, -0.0135, -0.064, -0.044, 0.200,  78.0, 0),  # Arrow 5
        ( 0.0000, -0.0150,  0.000, -0.048, 0.182, 198.0, 0),  # Arrow 6 (crimson accent)
        ( 0.0230, -0.0135,  0.064, -0.044, 0.165, 308.0, 0),  # Arrow 7
    ]

    r_shaft = 0.00375  # 7.5 mm diameter carbon shaft

    def _build_single_arrow_bm(spec: tuple[float, float, float, float, float, float, int]) -> tuple[bmesh.types.BMesh, BVHTree]:
        mw, mn, sw, sn, prot, roll_deg, cock_idx = spec
        p_mouth = q_pt(q_len, mw, mn)
        a_dir = (u_ax + w_ax * sw + n_ax * sn).normalized()
        a_ref = w_ax - a_dir * w_ax.dot(a_dir)
        a_ref.normalize()
        a_bin = a_dir.cross(a_ref).normalized()
        rot_roll = math.radians(roll_deg)
        ax1 = (a_ref * math.cos(rot_roll) + a_bin * math.sin(rot_roll)).normalized()
        ax2 = a_dir.cross(ax1).normalized()

        bm_one = bmesh.new()

        def a_pt(t_along: float, r_x: float, r_y: float) -> Vector:
            return p_mouth + a_dir * t_along + ax1 * r_x + ax2 * r_y

        def add_cyl_section(t0: float, t1: float, r0: float, r1: float, sides: int, mi: int, cap0: bool = True, cap1: bool = True) -> None:
            rings = []
            for t_val, rv in ((t0, r0), (t1, r1)):
                rings.append([
                    a_pt(t_val, math.cos(2.0 * math.pi * k / sides) * rv, math.sin(2.0 * math.pi * k / sides) * rv)
                    for k in range(sides)
                ])
            bm_add_loft(bm_one, rings, closed_u=False, cap_start=cap0, cap_end=cap1, mat_idx=mi, v_scale=0.05)

        # Descend 10.5 cm cleanly inside dark hollow throat (well past sightline, 15+ mm shaft separation!)
        t_deep = -0.105
        t_fletch_end = prot - 0.022
        t_fletch_start = t_fletch_end - 0.066
        t_collar_lo = t_fletch_start - 0.0055
        t_collar_hi = prot - 0.014

        add_cyl_section(t_deep, t_collar_hi, r_shaft, r_shaft, sides=14, mi=0, cap0=True, cap1=True)

        # Lower brushed gunmetal cresting collar ring
        ring_lo_prof = [
            (t_collar_lo - 0.0006, r_shaft * 1.01),
            (t_collar_lo,          r_shaft * 1.11),
            (t_fletch_start - 0.0008, r_shaft * 1.11),
            (t_fletch_start,       r_shaft * 1.01),
        ]
        rings_lo = [
            [a_pt(tv, math.cos(2.0 * math.pi * k / 14) * rv, math.sin(2.0 * math.pi * k / 14) * rv) for k in range(14)]
            for tv, rv in ring_lo_prof
        ]
        bm_add_loft(bm_one, rings_lo, closed_u=False, cap_start=True, cap_end=True, mat_idx=1, v_scale=0.03)

        # Upper brushed gunmetal nock collar / bushing
        ring_hi_prof = [
            (t_collar_hi - 0.0068, r_shaft * 1.01),
            (t_collar_hi - 0.0060, r_shaft * 1.13),
            (t_collar_hi + 0.0012, r_shaft * 1.13),
            (t_collar_hi + 0.0020, r_shaft * 1.01),
        ]
        rings_hi = [
            [a_pt(tv, math.cos(2.0 * math.pi * k / 14) * rv, math.sin(2.0 * math.pi * k / 14) * rv) for k in range(14)]
            for tv, rv in ring_hi_prof
        ]
        bm_add_loft(bm_one, rings_hi, closed_u=False, cap_start=True, cap_end=True, mat_idx=1, v_scale=0.03)

        # Sculpted grooved matte-black snap nock (real U-slot bowstring notch!)
        t_nock_base = t_collar_hi + 0.0015
        t_slot_bot = t_nock_base + 0.0060
        t_nock_tip = t_slot_bot + 0.0068
        add_cyl_section(t_nock_base, t_slot_bot, r_shaft * 1.04, r_shaft * 1.08, sides=14, mi=2, cap0=True, cap1=True)

        for ear_sgn in (-1.0, 1.0):
            ear_pts = [
                a_pt(t_slot_bot - 0.0010, ear_sgn * 0.00255, 0.0),
                a_pt(t_slot_bot + 0.0032, ear_sgn * 0.00275, 0.0),
                a_pt(t_nock_tip,          ear_sgn * 0.00240, 0.0),
            ]
            ear_rings = []
            for p_e, rw_e, rt_e in (
                (ear_pts[0], 0.00135, 0.0032),
                (ear_pts[1], 0.00135, 0.0033),
                (ear_pts[2], 0.00105, 0.0025),
            ):
                ear_rings.append([
                    p_e + ax1 * (math.cos(2.0 * math.pi * k / 10) * rw_e) + ax2 * (math.sin(2.0 * math.pi * k / 10) * rt_e)
                    for k in range(10)
                ])
            bm_add_loft(bm_one, ear_rings, closed_u=False, cap_start=True, cap_end=True, mat_idx=2, v_scale=0.02)

        # 3 Crisp Sculpted Closed-Manifold Feather Fletching Vanes (120 deg radial spacing!)
        vane_len = t_fletch_end - t_fletch_start
        vane_max_h = 0.0088  # crisp tactical 8.8 mm feather height for zero inter-arrow collision!
        n_vu = 12
        uv_one = _ensure_uv_layer(bm_one)
        for v_i in range(3):
            vang = 2.0 * math.pi * (v_i / 3.0)
            v_rad = (ax1 * math.cos(vang) + ax2 * math.sin(vang)).normalized()
            v_tan = a_dir.cross(v_rad).normalized()
            v_mat = 4 if v_i == cock_idx else 3

            v_rings: list[list[Vector]] = []
            u_vals: list[float] = []
            for k in range(n_vu + 1):
                u = k / float(n_vu)
                t_along = t_fletch_start + vane_len * u
                if u < 0.26:
                    s_ramp = u / 0.26
                    h_frac = math.pow(s_ramp, 0.68) * 0.92
                elif u < 0.86:
                    s_mid = (u - 0.26) / 0.60
                    h_frac = 0.92 + 0.08 * math.sin(s_mid * math.pi * 0.85)
                else:
                    s_tail = (u - 0.86) / 0.14
                    h_frac = max(0.08, 0.96 * (1.0 - s_tail * s_tail))
                h = max(0.0010, vane_max_h * h_frac)
                curl = 0.00050 * (h_frac ** 1.6)
                tq, tm, te = 0.00036, 0.00022, 0.00012
                r0 = r_shaft - 0.00025
                rm = r0 + h * 0.52
                re = r0 + h
                base_c = p_mouth + a_dir * t_along
                ring = [
                    base_c + v_rad * r0 + v_tan * (-tq),
                    base_c + v_rad * rm + v_tan * (-tm + curl * 0.4),
                    base_c + v_rad * re + v_tan * (-te + curl),
                    base_c + v_rad * re + v_tan * (te + curl),
                    base_c + v_rad * rm + v_tan * (tm + curl * 0.4),
                    base_c + v_rad * r0 + v_tan * tq,
                ]
                v_rings.append(ring)
                u_vals.append(u)

            bm_vr = [[bm_one.verts.new(pt) for pt in ring] for ring in v_rings]
            v_ring_vs = [0.0, 0.52, 1.0, 1.0, 0.52, 0.0]
            for k in range(n_vu):
                rA, rB = bm_vr[k], bm_vr[k + 1]
                uA, uB = u_vals[k], u_vals[k + 1]
                for j in range(6):
                    nj = (j + 1) % 6
                    f = bm_one.faces.new((rA[j], rA[nj], rB[nj], rB[j]))
                    f.material_index = v_mat
                    f.loops[0][uv_one].uv = (uA, v_ring_vs[j])
                    f.loops[1][uv_one].uv = (uA, v_ring_vs[nj])
                    f.loops[2][uv_one].uv = (uB, v_ring_vs[nj])
                    f.loops[3][uv_one].uv = (uB, v_ring_vs[j])
            _cap_ring_fan(bm_one, bm_vr[0], reverse=True, mat_idx=v_mat, uv_layer=uv_one, uv_center=(0.02, 0.2), uv_rad=0.05)
            _cap_ring_fan(bm_one, bm_vr[-1], reverse=False, mat_idx=v_mat, uv_layer=uv_one, uv_center=(0.98, 0.2), uv_rad=0.05)

        bmesh.ops.recalc_face_normals(bm_one, faces=bm_one.faces)
        return bm_one, BVHTree.FromBMesh(bm_one)

    # Greedy exact zero-overlap roll + micro-splay selector for all 7 arrows!
    accepted_bvhs: list[BVHTree] = []
    uv_dst = _ensure_uv_layer(bm_arrows)
    quiver_rim_overlaps = 0

    for idx, base_spec in enumerate(arrow_base_specs):
        mw, mn, sw, sn, prot, pref_roll, cock_idx = base_spec
        best_bm = None
        best_bvh = None
        best_ov = 999999
        # Try preferred roll first, then search 12 roll offsets (every 10 deg) & subtle height/splay nudges if needed
        candidates = [(pref_roll + d_roll, 1.0, 0.0) for d_roll in (0, 15, -15, 30, -30, 45, -45, 60, -60, 75, 90, 105)]
        candidates += [(pref_roll + d_roll, 1.15, dp) for dp in (0.012, -0.012) for d_roll in (0, 30, 60, 90)]
        for r_try, splay_mult, dp in candidates:
            spec_try = (mw, mn, sw * splay_mult, sn * splay_mult, prot + dp, r_try, cock_idx)
            bm_c, bvh_c = _build_single_arrow_bm(spec_try)
            ov_q = len(bvh_c.overlap(bvh_quiver))
            ov_a = sum(len(bvh_c.overlap(prev)) for prev in accepted_bvhs)
            tot_ov = ov_q * 10 + ov_a
            if tot_ov < best_ov:
                if best_bm is not None:
                    best_bm.free()
                best_bm = bm_c
                best_bvh = bvh_c
                best_ov = tot_ov
                if tot_ov == 0:
                    break
            else:
                bm_c.free()

        assert best_bm is not None and best_bvh is not None
        quiver_rim_overlaps += len(best_bvh.overlap(bvh_quiver))
        accepted_bvhs.append(best_bvh)
        uv_src = _ensure_uv_layer(best_bm)
        vmap = [bm_arrows.verts.new(v.co) for v in best_bm.verts]
        for f in best_bm.faces:
            nf = bm_arrows.faces.new([vmap[v.index] for v in f.verts])
            nf.material_index = f.material_index
            for l_src, l_dst in zip(f.loops, nf.loops):
                l_dst[uv_dst].uv = l_src[uv_src].uv
        best_bm.free()

    arrows_obj = create_mesh_object_from_bm("Quiver_Arrows_7x", bm_arrows, a_mats, col, smooth_angle_deg=36.0)

    # Check exact pairwise inter-arrow overlaps!
    inter_arrow_overlaps = 0
    for i in range(len(accepted_bvhs)):
        for j in range(i + 1, len(accepted_bvhs)):
            ov = accepted_bvhs[i].overlap(accepted_bvhs[j])
            if ov:
                inter_arrow_overlaps += len(ov)

    # Compute min clearance of arrows vs head/neck/ear (base_body) and exterior sweater
    min_arrow_body_mm = 999.0
    min_arrow_sweater_mm = 999.0
    for v in arrows_obj.data.vertices:
        wp = arrows_obj.matrix_world @ v.co
        loc_b, nrm_b, _i, _d = bvh_base_body.find_nearest(wp)
        if loc_b is not None:
            sd = (wp - loc_b).dot(nrm_b.normalized()) * 1000.0
            if sd < min_arrow_body_mm:
                min_arrow_body_mm = sd
        loc_s, nrm_s, _i, _d = bvh_sweater.find_nearest(wp)
        if loc_s is not None:
            sd = (wp - loc_s).dot(nrm_s.normalized()) * 1000.0
            if sd < min_arrow_sweater_mm:
                min_arrow_sweater_mm = sd

    return [quiver_obj, q_cinch_obj, arrows_obj], {
        "quiver_base_pos_m": [round(c, 5) for c in base_pos],
        "quiver_mouth_pos_m": [round(c, 5) for c in mouth_pos],
        "quiver_length_m": round(q_len, 4),
        "arrow_count": len(arrow_base_specs),
        "inter_arrow_overlap_tri_pairs": inter_arrow_overlaps,
        "arrows_vs_quiver_rim_overlap_tri_pairs": quiver_rim_overlaps,
        "arrows_min_clearance_vs_base_body_mm": round(min_arrow_body_mm, 2),
        "arrows_min_clearance_vs_sweater_mm": round(min_arrow_sweater_mm, 2),
    }


# ---------------------------------------------------------------------------
# 7. Build Part D: Strictly Asymmetric LEFT (+X) Archer's Forearm Guard / Bracer
#    (RIGHT -X forearm MUST remain 100% bare!)
# ---------------------------------------------------------------------------

def build_left_armguard(
    bvh_sweater: BVHTree,
    sweater_meta: dict,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[list[bpy.types.Object], dict]:
    """Build contoured matte-charcoal stitched leather bracer + 2 olive wrap straps
    with low-profile matte-black keepers strictly on Character LEFT (+X) forearm ONLY."""
    prof = sweater_meta["left_forearm_sleeve_profile"]
    xs_prof = [float(s["x_m"]) for s in prof]
    cys_prof = [float(s["center_yz_m"][0]) for s in prof]
    czs_prof = [float(s["center_yz_m"][1]) for s in prof]

    def forearm_center(x: float) -> tuple[float, float]:
        if x <= xs_prof[0]:
            return cys_prof[0], czs_prof[0]
        if x >= xs_prof[-1]:
            return cys_prof[-1], czs_prof[-1]
        for i in range(len(xs_prof) - 1):
            if xs_prof[i] <= x <= xs_prof[i + 1]:
                t = (x - xs_prof[i]) / max(1e-8, xs_prof[i + 1] - xs_prof[i])
                return cys_prof[i] * (1.0 - t) + cys_prof[i + 1] * t, czs_prof[i] * (1.0 - t) + czs_prof[i + 1] * t
        return cys_prof[-1], czs_prof[-1]

    def sample_sleeve_r(x: float, phi: float) -> float:
        """Radial distance from left forearm centerline at (x, phi).
        phi=0 -> -Y (anterior/front), phi=+pi/2 -> +Z (dorsal/top), phi=pi -> +Y (posterior/back)."""
        cy, cz = forearm_center(x)
        dy = -math.cos(phi)
        dz = math.sin(phi)
        out_dir = Vector((0.0, dy, dz))
        in_dir = -out_dir
        max_r = 0.14
        best_r = None
        for dx in (-0.004, 0.0, 0.004):
            origin = Vector((x + dx, cy + max_r * dy, cz + max_r * dz))
            hit, _nrm, _idx, dist = bvh_sweater.ray_cast(origin, in_dir, max_r - 0.01)
            if hit is not None and dist is not None:
                rh = max_r - dist
                if best_r is None or rh > best_r:
                    best_r = rh
        if best_r is None:
            return 0.038
        return best_r

    # ---- 1. Two Olive-Drab Horizontal Wrap Straps (proximal X=0.606, distal X=0.698) + Keepers ----
    bm_st = bmesh.new()
    # Materials: 0 = armguard_strap, 1 = polymer_black
    st_mats = [mats["armguard_strap"], mats["polymer_black"]]

    strap_xs = (0.604, 0.692)
    strap_w = 0.0175
    strap_t = 0.0024
    strap_clear = 0.0020  # inner face >= 2.0 mm clear of ribbed sweater sleeve!

    for x_c in strap_xs:
        cy, cz = forearm_center(x_c)
        n_ang = 48
        raw_rs = []
        phis = [2.0 * math.pi * (k / float(n_ang)) for k in range(n_ang)]
        for phi in phis:
            # Sample max across strap width so edges never dip into sleeve ribs
            rm = max(sample_sleeve_r(x_c + dx, phi) for dx in (-strap_w * 0.45, 0.0, strap_w * 0.45))
            raw_rs.append(rm)
        # Smooth periodic upper-envelope around forearm circumference
        aug_p = [phis[k] - 2.0 * math.pi for k in range(n_ang - 6, n_ang)] + phis + [phis[k] + 2.0 * math.pi for k in range(6)]
        aug_r = raw_rs[n_ang - 6 :] + raw_rs + raw_rs[:6]
        r_fn = cu._gaussian_mollify_1d(aug_p, aug_r, sigma=0.22, upper_envelope=True)

        s_pts: list[Vector] = []
        s_nrms: list[Vector] = []
        for phi in phis:
            r_mid = r_fn(phi) + strap_clear + strap_t * 0.5
            dy, dz = -math.cos(phi), math.sin(phi)
            s_pts.append(Vector((x_c, cy + r_mid * dy, cz + r_mid * dz)))
            s_nrms.append(Vector((0.0, dy, dz)))
        bm_add_strap(bm_st, s_pts, s_nrms, widths=strap_w, thicknesses=strap_t, closed_u=True, mat_idx=0, v_scale=0.08)

        # Small low-profile matte-black rectangular keeper on the posterior-ventral wrap side (phi = -130 deg)
        phi_k = math.radians(-130.0)
        rk = r_fn(phi_k) + strap_clear + strap_t * 0.72
        dy_k, dz_k = -math.cos(phi_k), math.sin(phi_k)
        pk = Vector((x_c, cy + rk * dy_k, cz + rk * dz_k))
        nk = Vector((0.0, dy_k, dz_k))
        tk = Vector((0.0, dz_k, -dy_k))
        bm_add_triglide(
            bm_st,
            center=pk + nk * 0.0008,
            along_dir=tk,
            out_dir=nk,
            strap_width=strap_w + 0.001,
            length=0.015,
            depth=0.0048,
            mat_idx=1,
        )

    arm_straps_obj = create_mesh_object_from_bm("Armguard_Left_Straps", bm_st, st_mats, col, smooth_angle_deg=38.0)

    def _forearm_rad_push(wp: Vector, nh: Vector) -> Vector:
        cy, cz = forearm_center(wp.x)
        rad = Vector((0.0, wp.y - cy, wp.z - cz))
        if rad.length < 1e-5:
            return nh
        return (rad.normalized() * 0.75 + nh * 0.25).normalized()

    guard_mesh_clearance(arm_straps_obj, bvh_sweater, min_gap_m=0.0019, push_bias_fn=_forearm_rad_push)

    # ---- 2. Contoured Stitched Dark Charcoal Leather Bracer Shield (X in [0.568, 0.730]) ----
    bm_br = bmesh.new()
    br_mats = [mats["leather_bracer"], mats["stitch_charcoal"]]

    x_lo, x_hi = 0.568, 0.730
    phi_c = math.radians(60.0)  # centered over dorsal/top-anterior left forearm (matches 4/4 refs!)

    nu, nv = 34, 24

    def shield_coords(u: float, v: float) -> tuple[float, float, float]:
        """Map grid (u, v) in [-1, 1]^2 smoothly onto a rounded ergonomic tapered bracer shield."""
        r_sq = max(abs(u), abs(v))
        if r_sq < 1e-6:
            su, sv = 0.0, 0.0
        else:
            p = 4.5
            norm_p = (abs(u) ** p + abs(v) ** p) ** (1.0 / p)
            scale = r_sq / max(1e-6, norm_p)
            su, sv = u * scale, v * scale
        t_x = (su + 1.0) * 0.5
        x = x_lo + (x_hi - x_lo) * t_x
        half_ang = math.radians(82.0 * (1.0 - t_x) + 73.0 * t_x)
        phi = phi_c + sv * half_ang
        edge_d = max(0.0, 1.0 - r_sq)
        return x, phi, edge_d

    n_gx, n_gp = 22, 24
    g_xs = [x_lo + (x_hi - x_lo) * (i / float(n_gx - 1)) for i in range(n_gx)]
    g_ps = [phi_c + math.radians(-92.0 + 184.0 * (j / float(n_gp - 1))) for j in range(n_gp)]
    r_grid: list[list[float]] = []
    for xg in g_xs:
        row_raw = [sample_sleeve_r(xg, pg) for pg in g_ps]
        row_fn = cu._gaussian_mollify_1d(g_ps, row_raw, sigma=0.26, upper_envelope=True)
        r_grid.append([row_fn(pg) for pg in g_ps])
    r_smooth: list[list[float]] = [[0.0] * n_gp for _ in range(n_gx)]
    for j in range(n_gp):
        col_vals = [r_grid[i][j] for i in range(n_gx)]
        col_fn = cu._gaussian_mollify_1d(g_xs, col_vals, sigma=0.022, upper_envelope=True)
        for i in range(n_gx):
            r_smooth[i][j] = col_fn(g_xs[i])

    def eval_smooth_sleeve_r(x: float, phi: float) -> float:
        fx = (x - x_lo) / max(1e-6, x_hi - x_lo) * (n_gx - 1)
        fp = (phi - g_ps[0]) / max(1e-6, g_ps[-1] - g_ps[0]) * (n_gp - 1)
        ix = min(n_gx - 2, max(0, int(math.floor(fx))))
        ip = min(n_gp - 2, max(0, int(math.floor(fp))))
        tx = max(0.0, min(1.0, fx - ix))
        tp = max(0.0, min(1.0, fp - ip))
        r00 = r_smooth[ix][ip]
        r10 = r_smooth[ix + 1][ip]
        r01 = r_smooth[ix][ip + 1]
        r11 = r_smooth[ix + 1][ip + 1]
        return (r00 * (1 - tx) + r10 * tx) * (1 - tp) + (r01 * (1 - tx) + r11 * tx) * tp

    uv_br = _ensure_uv_layer(bm_br)
    outer_verts: list[list[bmesh.types.BMVert]] = []
    inner_verts: list[list[bmesh.types.BMVert]] = []

    for i in range(nu + 1):
        u = -1.0 + 2.0 * (i / float(nu))
        o_row: list[bmesh.types.BMVert] = []
        i_row: list[bmesh.types.BMVert] = []
        for j in range(nv + 1):
            v = -1.0 + 2.0 * (j / float(nv))
            x, phi, edge_d = shield_coords(u, v)
            cy, cz = forearm_center(x)
            dy, dz = -math.cos(phi), math.sin(phi)
            rs = eval_smooth_sleeve_r(x, phi)

            # Sleek tailored fit hugging over the 2 olive wrap straps (outer strap ~ rs + 4.4mm -> bracer inner rs + 4.6mm!)
            r_in = rs + 0.0046

            bevel_f = min(1.0, edge_d / 0.075)
            bevel_s = bevel_f * bevel_f * (3.0 - 2.0 * bevel_f)
            welt = 0.0012 * math.exp(-(((edge_d - 0.095) / 0.045) ** 2))
            channel = -0.0006 * math.exp(-(((edge_d - 0.165) / 0.028) ** 2))
            center_pad = 0.0012 * (1.0 / (1.0 + math.exp(-(edge_d - 0.22) * 16.0)))
            thick = 0.0012 + 0.0026 * bevel_s + welt + channel + center_pad

            r_out = r_in + thick
            o_row.append(bm_br.verts.new(Vector((x, cy + r_out * dy, cz + r_out * dz))))
            i_row.append(bm_br.verts.new(Vector((x, cy + r_in * dy, cz + r_in * dz))))
        outer_verts.append(o_row)
        inner_verts.append(i_row)

    for i in range(nu):
        for j in range(nv):
            u0, u1 = i / float(nu) * 0.18, (i + 1) / float(nu) * 0.18
            v0, v1 = j / float(nv) * 0.14, (j + 1) / float(nv) * 0.14
            fo = bm_br.faces.new((outer_verts[i][j], outer_verts[i + 1][j], outer_verts[i + 1][j + 1], outer_verts[i][j + 1]))
            fo.material_index = 0
            fo.loops[0][uv_br].uv = (u0, v0)
            fo.loops[1][uv_br].uv = (u1, v0)
            fo.loops[2][uv_br].uv = (u1, v1)
            fo.loops[3][uv_br].uv = (u0, v1)

            fi = bm_br.faces.new((inner_verts[i][j], inner_verts[i][j + 1], inner_verts[i + 1][j + 1], inner_verts[i + 1][j]))
            fi.material_index = 0
            fi.loops[0][uv_br].uv = (u0, v0)
            fi.loops[1][uv_br].uv = (u0, v1)
            fi.loops[2][uv_br].uv = (u1, v1)
            fi.loops[3][uv_br].uv = (u1, v0)

    def add_rim_quad(vo0, vo1, vi1, vi0, s0, s1):
        fr = bm_br.faces.new((vo0, vo1, vi1, vi0))
        fr.material_index = 0
        fr.loops[0][uv_br].uv = (s0, 0.0)
        fr.loops[1][uv_br].uv = (s1, 0.0)
        fr.loops[2][uv_br].uv = (s1, 0.02)
        fr.loops[3][uv_br].uv = (s0, 0.02)

    for i in range(nu):
        add_rim_quad(outer_verts[i][0], inner_verts[i][0], inner_verts[i + 1][0], outer_verts[i + 1][0], i * 0.01, (i + 1) * 0.01)
        add_rim_quad(outer_verts[i + 1][nv], inner_verts[i + 1][nv], inner_verts[i][nv], outer_verts[i][nv], i * 0.01, (i + 1) * 0.01)
    for j in range(nv):
        add_rim_quad(outer_verts[0][j + 1], inner_verts[0][j + 1], inner_verts[0][j], outer_verts[0][j], j * 0.01, (j + 1) * 0.01)
        add_rim_quad(outer_verts[nu][j], inner_verts[nu][j], inner_verts[nu][j + 1], outer_verts[nu][j + 1], j * 0.01, (j + 1) * 0.01)

    # Crisp 3D perimeter saddle-stitch loop running inside the raised welt channel!
    st_ring_pts: list[Vector] = []
    st_ring_nrms: list[Vector] = []
    n_perim = 72
    r_st_sq = 0.84
    for k in range(n_perim + 1):
        ang = 2.0 * math.pi * (k / float(n_perim))
        ca, sa = math.cos(ang), math.sin(ang)
        scale_sq = r_st_sq / max(abs(ca), abs(sa), 1e-6)
        u, v = ca * scale_sq, sa * scale_sq
        x, phi, edge_d = shield_coords(u, v)
        cy, cz = forearm_center(x)
        dy, dz = -math.cos(phi), math.sin(phi)
        rs = eval_smooth_sleeve_r(x, phi)
        r_surf = rs + 0.0046 + 0.0036
        st_ring_pts.append(Vector((x, cy + r_surf * dy, cz + r_surf * dz)))
        st_ring_nrms.append(Vector((0.0, dy, dz)))
    bm_add_stitch_dashes(bm_br, st_ring_pts, st_ring_nrms, dash_len=0.0044, gap_len=0.0030, radius=0.00078, lift=0.00030, mat_idx=1)

    bracer_obj = create_mesh_object_from_bm("Armguard_Left_Bracer", bm_br, br_mats, col, smooth_angle_deg=44.0)
    guard_mesh_clearance(bracer_obj, bvh_sweater, min_gap_m=0.0026, push_bias_fn=_forearm_rad_push)

    return [bracer_obj, arm_straps_obj], {
        "x_span_m": [x_lo, x_hi],
        "length_m": round(x_hi - x_lo, 4),
        "phi_center_deg": round(math.degrees(phi_c), 1),
        "strap_x_centers_m": list(strap_xs),
        "strictly_left_only": True,
    }


# ---------------------------------------------------------------------------
# 8. Comprehensive BVH Clearance, Topology, Material & Asymmetry Self-Audit
# ---------------------------------------------------------------------------

def audit_mesh_vs_bvh(obj: bpy.types.Object, target_bvh: BVHTree, face_grid: int = 5) -> dict:
    """Audit EVERY vertex AND 5x5 bilinear face samples against target_bvh."""
    mw = obj.matrix_world
    v_pens = 0
    v_min_mm = 999.0
    for v in obj.data.vertices:
        wp = mw @ v.co
        loc, nrm, _i, _d = target_bvh.find_nearest(wp)
        if loc is None or nrm is None:
            continue
        sd_mm = (wp - loc).dot(nrm.normalized()) * 1000.0
        if sd_mm < v_min_mm:
            v_min_mm = sd_mm
        if sd_mm < 0.0:
            v_pens += 1

    f_pens = 0
    f_min_mm = 999.0
    verts = obj.data.vertices
    # Sample 5x5 bilinear points across polygons (for large meshes stride cleanly if >6000 polys? No, keep fast: sample all polys!)
    steps = [k / float(face_grid - 1) for k in range(face_grid)]
    for poly in obj.data.polygons:
        v_ids = poly.vertices
        if len(v_ids) == 4:
            p00 = mw @ verts[v_ids[0]].co
            p10 = mw @ verts[v_ids[1]].co
            p11 = mw @ verts[v_ids[2]].co
            p01 = mw @ verts[v_ids[3]].co
            for su in steps:
                a = p00.lerp(p10, su)
                b = p01.lerp(p11, su)
                for sv in steps:
                    wp = a.lerp(b, sv)
                    loc, nrm, _i, _d = target_bvh.find_nearest(wp)
                    if loc is not None and nrm is not None:
                        sd_mm = (wp - loc).dot(nrm.normalized()) * 1000.0
                        if sd_mm < f_min_mm:
                            f_min_mm = sd_mm
                        if sd_mm < 0.0:
                            f_pens += 1
        elif len(v_ids) == 3:
            p0 = mw @ verts[v_ids[0]].co
            p1 = mw @ verts[v_ids[1]].co
            p2 = mw @ verts[v_ids[2]].co
            wp = (p0 + p1 + p2) / 3.0
            loc, nrm, _i, _d = target_bvh.find_nearest(wp)
            if loc is not None and nrm is not None:
                sd_mm = (wp - loc).dot(nrm.normalized()) * 1000.0
                if sd_mm < f_min_mm:
                    f_min_mm = sd_mm
                if sd_mm < 0.0:
                    f_pens += 1

    return {
        "vert_penetrations": v_pens,
        "vert_min_clearance_mm": round(v_min_mm, 3),
        "face_5x5_penetrations": f_pens,
        "face_5x5_min_clearance_mm": round(f_min_mm, 3),
    }


def audit_topology(obj: bpy.types.Object) -> dict:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    nm = sum(1 for e in bm.edges if not e.is_manifold)
    za = sum(1 for f in bm.faces if f.calc_area() <= 1e-8)
    lv = sum(1 for v in bm.verts if not v.link_edges)
    mg = max((len(f.verts) for f in bm.faces), default=0)
    bm.free()
    pts = [obj.matrix_world @ v.co for v in obj.data.vertices]
    return {
        "verts": len(obj.data.vertices),
        "polys": len(obj.data.polygons),
        "non_manifold_edges": nm,
        "zero_area_faces": za,
        "loose_verts": lv,
        "max_gon": mg,
        "scale": [round(float(s), 5) for s in obj.scale],
        "bbox_min_m": [round(min(p.x for p in pts), 5), round(min(p.y for p in pts), 5), round(min(p.z for p in pts), 5)],
        "bbox_max_m": [round(max(p.x for p in pts), 5), round(max(p.y for p in pts), 5), round(max(p.z for p in pts), 5)],
        "materials": [s.material.name for s in obj.material_slots if s.material],
    }


# ---------------------------------------------------------------------------
# 9. Main Entry
# ---------------------------------------------------------------------------

def main() -> None:
    scene = cu.reset_scene(enable_extensions=False)
    sweater_meta = json.loads(SWEATER_META_PATH.read_text(encoding="utf-8"))

    part_col = cu.ensure_collection(COLLECTION_NAME)
    ctx_col, ctx_groups = load_temp_context(scene)

    bvh_base_body = cu.build_bvh_from_objects(ctx_groups["base_body"], evaluated=True)
    bvh_sweater_full = cu.build_bvh_from_objects(ctx_groups["sweater"], evaluated=True)
    # Exterior-only sweater BVHs (filter out solidified inner-wall faces with inward normals!)
    bvh_sweater_outer = build_exterior_sweater_bvh(ctx_groups["sweater"], bvh_base_body)
    bvh_torso_outer = build_exterior_sweater_bvh(ctx_groups["sweater_torso"], bvh_base_body)

    mats = create_all_materials()

    # 1. Symmetric Olive-Drab H/Y Shoulder Harness
    harness_objs, harness_info = build_shoulder_harness(bvh_sweater_outer, bvh_torso_outer, mats, part_col)

    # Build combined BVH of sweater + harness so diagonal sling & back quiver sit cleanly over BOTH!
    bvh_sweater_and_harness = cu.build_bvh_from_objects(ctx_groups["sweater"] + harness_objs, evaluated=True)

    # 2. Strictly Asymmetric Diagonal Cross-Chest Quiver Sling (RIGHT -X -> LEFT +X)
    sling_objs, sling_info = build_diagonal_chest_sling(bvh_sweater_outer, bvh_sweater_and_harness, mats, part_col)

    # Build combined back BVH (sweater + harness + sling) so quiver sits snugly flush over all back straps!
    bvh_back_all = cu.build_bvh_from_objects(ctx_groups["sweater"] + harness_objs + sling_objs, evaluated=True)

    # 3. Diagonal Back-Mounted Tactical Quiver Tube + 7 Carbon Arrows
    quiver_objs, quiver_info = build_quiver_and_arrows(bvh_sweater_outer, bvh_base_body, bvh_back_all, mats, part_col)

    # 4. Strictly Asymmetric LEFT (+X) Archer's Forearm Guard / Bracer ONLY
    armguard_objs, armguard_info = build_left_armguard(bvh_sweater_outer, sweater_meta, mats, part_col)

    all_part_objs = harness_objs + sling_objs + quiver_objs + armguard_objs

    # Final hygiene sanitize on every mesh after all clearance guards (0 zero-area faces, scale=1)
    for obj in all_part_objs:
        cu.sanitize_mesh(obj, merge_dist=1e-5, apply_scale=True, remove_unused_materials=True, purge_orphans=False)

    # ---- Comprehensive Self-Audit BEFORE removing temporary context ----
    bvh_audit: dict[str, dict] = {}
    topo_audit: dict[str, dict] = {}
    total_v_pens_sw = 0
    total_f_pens_sw = 0
    total_tri_ov_sw = 0
    total_v_pens_bb = 0
    total_tri_ov_bb = 0

    for obj in all_part_objs:
        topo_audit[obj.name] = audit_topology(obj)
        bvh_obj = cu.build_bvh_from_object(obj, evaluated=True)
        ov_sw = len(bvh_obj.overlap(bvh_sweater_full))
        ov_bb = len(bvh_obj.overlap(bvh_base_body))
        sw_res = audit_mesh_vs_bvh(obj, bvh_sweater_outer, face_grid=5)
        sw_res["tri_overlaps_vs_full_sweater"] = ov_sw
        bb_res = audit_mesh_vs_bvh(obj, bvh_base_body, face_grid=3)
        bb_res["tri_overlaps_vs_base_body"] = ov_bb
        bvh_audit[obj.name] = {
            "vs_sweater": sw_res,
            "vs_base_body": bb_res,
        }
        total_v_pens_sw += sw_res["vert_penetrations"]
        total_f_pens_sw += sw_res["face_5x5_penetrations"]
        total_tri_ov_sw += ov_sw
        total_v_pens_bb += bb_res["vert_penetrations"]
        total_tri_ov_bb += ov_bb
        print(
            f"[audit] {obj.name:28s}: v={topo_audit[obj.name]['verts']:5d} p={topo_audit[obj.name]['polys']:5d} "
            f"nm={topo_audit[obj.name]['non_manifold_edges']} za={topo_audit[obj.name]['zero_area_faces']} mg={topo_audit[obj.name]['max_gon']} | "
            f"ov_sw={ov_sw} sw_vpen={sw_res['vert_penetrations']} sw_min={sw_res['vert_min_clearance_mm']:+6.2f}mm "
            f"sw_5x5pen={sw_res['face_5x5_penetrations']} | ov_bb={ov_bb} bb_vpen={bb_res['vert_penetrations']}",
            flush=True,
        )

    # Check quiver-to-harness+sling exact triangle overlaps + Euclidean clearance
    bvh_harness_sling = cu.build_bvh_from_objects(harness_objs + sling_objs, evaluated=True)
    bvh_quiver_body = cu.build_bvh_from_object(quiver_objs[0], evaluated=True)
    q_h_ov = len(bvh_quiver_body.overlap(bvh_harness_sling))
    q_h_min_euclid = min(bvh_harness_sling.find_nearest(quiver_objs[0].matrix_world @ v.co)[3] for v in quiver_objs[0].data.vertices) * 1000.0
    quiver_vs_harness = {
        "tri_overlaps_vs_harness_and_sling": q_h_ov,
        "min_euclidean_gap_mm": round(q_h_min_euclid, 3),
    }

    # Check shoulder strap max Z (HARD LAW <= 1.542 m!)
    shoulder_objs = [o for o in harness_objs + sling_objs]
    shoulder_max_z = max(topo_audit[o.name]["bbox_max_m"][2] for o in shoulder_objs)
    shoulder_outer_top_z = float(sweater_meta["shoulder_outer_top_z"])
    shoulder_delta_mm = (shoulder_max_z - shoulder_outer_top_z) * 1000.0

    # Strict asymmetry checks:
    # 1) ZERO vertices with X < 0 on any Armguard_* object
    # 2) ZERO vertices anywhere in right-arm sleeve zone (X < -0.24, Z < 1.54, Y < 0.10)
    armguard_right_verts = 0
    right_sleeve_zone_verts = 0
    for o in all_part_objs:
        is_armguard = o.name.startswith("Armguard_")
        for v in o.data.vertices:
            wp = o.matrix_world @ v.co
            if is_armguard and wp.x < 0.0:
                armguard_right_verts += 1
            if wp.x < -0.24 and wp.z < 1.54 and wp.y < 0.10:
                right_sleeve_zone_verts += 1

    # ---- Remove temporary build context & purge all orphans ----
    for o in list(ctx_col.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.collections.remove(ctx_col)
    for _ in range(3):
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    # ---- Audit remaining materials & pack all textures into .blend ----
    mat_audit = []
    for m in sorted(bpy.data.materials, key=lambda x: x.name):
        cu.enforce_pbr_invariants(m)
        bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        mat_audit.append({
            "name": m.name,
            "sheen_weight": round(float(bsdf.inputs["Sheen Weight"].default_value), 4) if bsdf else None,
            "roughness_default": round(float(bsdf.inputs["Roughness"].default_value), 4) if bsdf else None,
            "coat_roughness": round(float(bsdf.inputs["Coat Roughness"].default_value), 4) if bsdf else None,
            "metallic": round(float(bsdf.inputs["Metallic"].default_value), 4) if bsdf else None,
            "emission_sampling": getattr(m.cycles, "emission_sampling", "NONE"),
        })

    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    meta = {
        "part": "04_harness_quiver_strap_armguard",
        "collection": COLLECTION_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "shoulder_strap_max_z_m": round(shoulder_max_z, 5),
        "sweater_shoulder_outer_top_z_m": shoulder_outer_top_z,
        "shoulder_strap_above_top_mm": round(shoulder_delta_mm, 2),
        "shoulder_strap_horn_free_pass": bool(shoulder_max_z <= 1.542),
        "armguard_right_verts": armguard_right_verts,
        "right_sleeve_zone_verts": right_sleeve_zone_verts,
        "right_forearm_clean_pass": bool(armguard_right_verts == 0 and right_sleeve_zone_verts == 0),
        "harness_datums": {
            "sternum_buckle_center": harness_info["sternum_buckle_center"],
            "back_buckle_center": harness_info["back_buckle_center"],
        },
        "sling_datums": sling_info,
        "quiver_and_arrows_datums": quiver_info,
        "quiver_body_vs_harness_and_sling": quiver_vs_harness,
        "armguard_datums": armguard_info,
        "bvh_clearances_summary": {
            "total_tri_overlaps_vs_sweater": total_tri_ov_sw,
            "total_vert_penetrations_vs_sweater": total_v_pens_sw,
            "total_face_5x5_penetrations_vs_sweater": total_f_pens_sw,
            "total_tri_overlaps_vs_base_body": total_tri_ov_bb,
            "total_vert_penetrations_vs_base_body": total_v_pens_bb,
        },
        "per_object_bvh": bvh_audit,
        "mesh_stats": topo_audit,
        "materials_audit": mat_audit,
        "totals": {
            "objects": len(all_part_objs),
            "verts": sum(t["verts"] for t in topo_audit.values()),
            "polys": sum(t["polys"] for t in topo_audit.values()),
            "non_manifold_edges": sum(t["non_manifold_edges"] for t in topo_audit.values()),
            "zero_area_faces": sum(t["zero_area_faces"] for t in topo_audit.values()),
            "loose_verts": sum(t["loose_verts"] for t in topo_audit.values()),
            "max_gon": max(t["max_gon"] for t in topo_audit.values()),
        },
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"\n[DONE] Saved {OUT_BLEND} | objs={meta['totals']['objects']} verts={meta['totals']['verts']} "
        f"polys={meta['totals']['polys']} nm={meta['totals']['non_manifold_edges']} za={meta['totals']['zero_area_faces']} mg={meta['totals']['max_gon']} | "
        f"shoulder_max_z={shoulder_max_z:.5f}m (<=1.542: {meta['shoulder_strap_horn_free_pass']}) | "
        f"ov_sw={total_tri_ov_sw} sw_vpen={total_v_pens_sw} sw_5x5pen={total_f_pens_sw} | "
        f"ov_bb={total_tri_ov_bb} bb_vpen={total_v_pens_bb} | "
        f"q_vs_har_ov={q_h_ov} q_gap={q_h_min_euclid:.2f}mm | "
        f"inter_arrow_ov={quiver_info['inter_arrow_overlap_tri_pairs']} rim_ov={quiver_info['arrows_vs_quiver_rim_overlap_tri_pairs']} | "
        f"right_arm_clean={meta['right_forearm_clean_pass']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
