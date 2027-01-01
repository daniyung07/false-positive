#!/usr/bin/env python3
"""Build Character #02 Elena 'Sentry' Vance — Wave 2B Part 06 (06_kneepads_boots).

Collection: `PART_KNEEPADS_BOOTS` saved cleanly to `kneepads_boots.blend` (zero stray
lights/cameras/floors/armatures inside the part file; exact 53-bone Mixamo vertex groups
with `WORLD_BAD_LR == []`, rigid 1.0 Foot/ToeBase split on boot sole/vamp, smooth Leg/Foot
blend on upper 8-in cuff swallowing Part 02 ankle cuffs, and smooth Leg/UpLeg on kneepads).

Geometry & Craft:
  - 0.000000 mm L<->R mirror-symmetric X-ribbed matte-charcoal hardshell kneepads
    centered cleanly BETWEEN Part 02's upper & lower yellow knee arcs, mounted over
    padded Cordura backing cushions with 4 corner gunmetal rivets, 4 D-loop keepers,
    perimeter stitching, and twin parallel horizontal olive-drab (#4A503E) rear straps.
  - 0.000000 mm L<->R mirror-symmetric 8-inch weathered charcoal/olive-slate
    tactical combat boots (Z = 0.000000 .. ~0.215 m):
      * DEAD-FLAT ZERO-HEEL Vibram notched lug outsole (min_z = 0.000000 m, 0.0 mm drop)
      * Molded midsole + storm-welt stitch + subtle toe ridge
      * Hollow closed-wall Cordura shaft & ankle collar strictly clearing 00 bare foot
        AND 02 tapered ankle cuffs (Z=0.173..0.208 m) with 0 BVH penetrations
      * Weathered suede-leather toe cap, heel counter, padded collar, backstay strip,
        rear webbing pull loop, twin eyestays, gusseted tongue + top leather patch
      * 8 lace stations per boot (4 lower gunmetal eyelets + 4 upper speed-lace hooks)
      * True 3D braided crisscross laces + double-loop bow + hanging tails & metal aglets
      * Double-row physical waxed saddle stitches across all leather panels & storm welt

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/elena_vance_aaa/parts/06_kneepads_boots/build_kneepads_boots.py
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
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu  # noqa: E402

BASE_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
SUIT_BLEND = ASSET_DIR / "parts" / "02_cbrn_suit_jacket_pants" / "cbrn_suit_jacket_pants.blend"
TEX_DIR = PART_DIR / "textures"
OUT_BLEND = PART_DIR / "kneepads_boots.blend"
OUT_META = PART_DIR / "metadata.json"
OUT_QA = PART_DIR / "_self_qa_metrics.json"
COLLECTION_NAME = "PART_KNEEPADS_BOOTS"

MIN_ROUGH = 0.045
MIDLINE_HYSTERESIS_M = 0.025


# ---------------------------------------------------------------------------
# Boot Dimensional Constants (Local Boot Frame, meters)
# Filled dynamically from 00_base_body ELENA_RIG mixamorig:LeftFoot!
# Local +X = lateral outward, -X = medial inward, -Y = forward (toe), +Y = back (heel).
# ---------------------------------------------------------------------------

Y_TOE = -0.197
Y_HEEL = 0.068
OUTSOLE_BASE_Z = 0.0095
ARCH_PEAK_Z = 0.0138   # Shallow tread notch between flat heel & flat forefoot (0.0 mm heel drop!)
MIDSOLE_TOP_Z = 0.0338  # Strictly 2.2 mm below 00 bare sole Z=0.0360 m!
SHAFT_TOP_Z = 0.2140    # Swallows 02 ankle cuff (Z=0.174..0.208 m) neatly (~8.4 in)
COLLAR_TOP_Z = 0.2165
SHAFT_CX = 0.0055
SHAFT_CY = 0.0035


def _eval_profile(pts: Sequence[tuple[float, float]], t: float) -> float:
    if t <= pts[0][0]:
        return pts[0][1]
    if t >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        t0, v0 = pts[i]
        t1, v1 = pts[i + 1]
        if t0 <= t <= t1:
            u = (t - t0) / max(1e-8, t1 - t0)
            s = u * u * (3.0 - 2.0 * u)
            return v0 + (v1 - v0) * s
    return pts[-1][1]


def _catmull_vec(p0: Vector, p1: Vector, p2: Vector, p3: Vector, t: float) -> Vector:
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def sample_spline(ctrl: Sequence[Vector], total_samples: int) -> list[Vector]:
    pts = [Vector(p) for p in ctrl]
    n = len(pts)
    if n < 2:
        return pts
    out = []
    for i in range(total_samples):
        u = (i / (total_samples - 1)) * (n - 1)
        idx = min(n - 2, int(math.floor(u)))
        t = u - idx
        out.append(_catmull_vec(pts[max(0, idx - 1)], pts[idx], pts[idx + 1], pts[min(n - 1, idx + 2)], t))
    return out


def _circular_gaussian(arr: list[float], sigma: float, outward_floor: list[float] | None = None) -> list[float]:
    n = len(arr)
    rad = max(1, int(math.ceil(sigma * 3.0)))
    weights = [math.exp(-0.5 * (k / max(1e-6, sigma)) ** 2) for k in range(-rad, rad + 1)]
    ws = sum(weights)
    out = []
    for i in range(n):
        v = sum(arr[(i + k) % n] * weights[k + rad] for k in range(-rad, rad + 1)) / ws
        if outward_floor is not None:
            v = max(v, outward_floor[i])
        out.append(v)
    return out


def _linear_gaussian(arr: list[float], sigma: float, outward_floor: list[float] | None = None) -> list[float]:
    n = len(arr)
    rad = max(1, int(math.ceil(sigma * 3.0)))
    weights = [math.exp(-0.5 * (k / max(1e-6, sigma)) ** 2) for k in range(-rad, rad + 1)]
    out = []
    for i in range(n):
        acc = 0.0
        ws = 0.0
        for k in range(-rad, rad + 1):
            j = max(0, min(n - 1, i + k))
            w = weights[k + rad]
            acc += arr[j] * w
            ws += w
        v = acc / max(1e-8, ws)
        if outward_floor is not None:
            v = max(v, outward_floor[i])
        out.append(v)
    return out


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge0 > edge1:
        return 1.0 - _smoothstep(edge1, edge0, x)
    t = max(0.0, min(1.0, (x - edge0) / max(1e-8, edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# Reference Loading (Read-only Envelopes, Rig Bones)
# ---------------------------------------------------------------------------

def load_reference_data() -> dict:
    """Read 00_base_body and 02_cbrn_suit_jacket_pants into pure Python / BVH envelopes."""
    bpy.ops.wm.open_mainfile(filepath=str(BASE_BLEND))
    arm = bpy.data.objects["ELENA_RIG"]
    bones: dict[str, dict] = {}
    for b in arm.data.bones:
        if b.use_deform:
            bones[b.name] = {
                "head": (arm.matrix_world @ b.head_local).copy(),
                "tail": (arm.matrix_world @ b.tail_local).copy(),
                "length": float(b.length),
            }

    lf = bones["mixamorig:LeftFoot"]
    lt = bones["mixamorig:LeftToeBase"]
    yaw = math.atan2((lt["tail"] - lf["head"]).x, -(lt["tail"] - lf["head"]).y)
    m_boot_l = Matrix.Translation(Vector((lf["head"].x, lf["head"].y, 0.0))) @ Matrix.Rotation(yaw, 4, "Z")
    m_boot_l_inv = m_boot_l.inverted()

    body = bpy.data.objects["Elena_BaseBody"]
    base_verts_w = [(body.matrix_world @ v.co).copy() for v in body.data.vertices]
    base_polys = [tuple(p.vertices) for p in body.data.polygons]
    base_bvh = BVHTree.FromPolygons(base_verts_w, base_polys)
    l_foot_local = [m_boot_l_inv @ p for p in base_verts_w if p.x > 0.02 and p.z < 0.25]

    bpy.ops.wm.open_mainfile(filepath=str(SUIT_BLEND))
    suit_meshes: dict[str, tuple[list[Vector], list[tuple[int, ...]]]] = {}
    all_suit_verts_w: list[Vector] = []
    all_suit_polys: list[tuple[int, ...]] = []
    knee_suit_verts_w: list[Vector] = []
    knee_suit_polys: list[tuple[int, ...]] = []
    l_cuff_local: list[Vector] = []

    knee_obj_prefixes = (
        "Elena_CBRN_Pants",
        "Elena_CBRN_KneePanel_L",
        "Elena_CBRN_YellowKneeArcUpper_L",
        "Elena_CBRN_YellowKneeArcLower_L",
    )
    cuff_objs_names = ("Elena_CBRN_Pants", "Elena_CBRN_AnkleCuff_L")
    yellow_upper_l_pts: list[Vector] = []
    yellow_lower_l_pts: list[Vector] = []

    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        vs = [(o.matrix_world @ v.co).copy() for v in o.data.vertices]
        ps = [tuple(p.vertices) for p in o.data.polygons]
        suit_meshes[o.name] = (vs, ps)
        off = len(all_suit_verts_w)
        all_suit_verts_w.extend(vs)
        all_suit_polys.extend([tuple(i + off for i in poly) for poly in ps])
        if o.name in knee_obj_prefixes:
            vmap_k: dict[int, int] = {}
            for idx, p in enumerate(vs):
                if p.x >= 0.015 and 0.42 <= p.z <= 0.68:
                    vmap_k[idx] = len(knee_suit_verts_w)
                    knee_suit_verts_w.append(p)
            for poly in ps:
                if all(i in vmap_k for i in poly):
                    knee_suit_polys.append(tuple(vmap_k[i] for i in poly))
        if o.name in cuff_objs_names:
            for p in vs:
                if p.x > 0.02 and 0.165 <= p.z <= 0.245:
                    l_cuff_local.append(m_boot_l_inv @ p)
        if o.name == "Elena_CBRN_YellowKneeArcUpper_L":
            yellow_upper_l_pts = vs
        elif o.name == "Elena_CBRN_YellowKneeArcLower_L":
            yellow_lower_l_pts = vs

    suit_bvh = BVHTree.FromPolygons(all_suit_verts_w, all_suit_polys)
    knee_suit_bvh = BVHTree.FromPolygons(knee_suit_verts_w, knee_suit_polys)

    # Also build BVH of LEFT cuff+pants in boot local frame for exact shaft radial containment!
    cuff_v_local: list[Vector] = []
    cuff_p_local: list[tuple[int, ...]] = []
    for name in cuff_objs_names:
        vs, ps = suit_meshes[name]
        vmap: dict[int, int] = {}
        for idx, p in enumerate(vs):
            if p.x > 0.02 and p.z <= 0.26:
                vmap[idx] = len(cuff_v_local)
                cuff_v_local.append(m_boot_l_inv @ p)
        for poly in ps:
            if all(i in vmap for i in poly):
                cuff_p_local.append(tuple(vmap[i] for i in poly))
    cuff_bvh_local = BVHTree.FromPolygons(cuff_v_local, cuff_p_local)

    return {
        "bones": bones,
        "all_deform_names": set(bones.keys()),
        "m_boot_l": m_boot_l,
        "m_boot_l_inv": m_boot_l_inv,
        "yaw_deg_l": math.degrees(yaw),
        "toe_split_y_local": (m_boot_l_inv @ lt["head"]).y,
        "base_bvh": base_bvh,
        "l_foot_local": l_foot_local,
        "suit_bvh": suit_bvh,
        "knee_suit_bvh": knee_suit_bvh,
        "cuff_bvh_local": cuff_bvh_local,
        "l_cuff_local": l_cuff_local,
        "yellow_upper_l_pts": yellow_upper_l_pts,
        "yellow_lower_l_pts": yellow_lower_l_pts,
    }


# ---------------------------------------------------------------------------
# PBR Material Builders (2K Packed Textures, OpenGL +Y, sheen=0, rough>=0.045)
# ---------------------------------------------------------------------------

def _load_packed(filename: str, colorspace: str) -> bpy.types.Image:
    path = TEX_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing 2K texture: {path}; run generate_textures.py first.")
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    try:
        img.pack()
    except RuntimeError:
        pass
    return img


def _build_tex_material(
    name: str,
    prefix: str,
    uv_scale: float = 1.0,
    sat_mult: float = 1.0,
    val_mult: float = 1.0,
    metallic: float = 0.0,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.42,
    normal_strength: float = 0.65,
    rough_lo: float = 0.40,
    rough_hi: float = 0.90,
    specular_ior: float = 0.44,
    wear_tint_srgb: tuple[float, float, float] | None = None,
    wear_fac: float = 0.0,
    ao_fac: float = 0.36,
    ao_dist: float = 0.032,
) -> bpy.types.Material:
    mat, nt, bsdf, _out = cu._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1160, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-960, 0)
    mp.inputs["Scale"].default_value = (uv_scale, uv_scale, uv_scale)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    t_col = nt.nodes.new("ShaderNodeTexImage")
    t_col.location = (-700, 280)
    t_col.image = _load_packed(f"{prefix}_albedo.png", "sRGB")
    nt.links.new(mp.outputs["Vector"], t_col.inputs["Vector"])

    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.location = (-440, 280)
    hsv.inputs["Saturation"].default_value = sat_mult
    hsv.inputs["Value"].default_value = val_mult
    nt.links.new(t_col.outputs["Color"], hsv.inputs["Color"])
    col_out = hsv.outputs["Color"]

    if wear_tint_srgb is not None and wear_fac > 0.0:
        vcol = nt.nodes.new("ShaderNodeVertexColor")
        vcol.location = (-700, 560)
        vcol.layer_name = "boot_wear"
        mult_w = nt.nodes.new("ShaderNodeMath")
        mult_w.operation = "MULTIPLY"
        mult_w.location = (-440, 560)
        mult_w.inputs[1].default_value = wear_fac
        nt.links.new(vcol.outputs["Color"], mult_w.inputs[0])

        lin = tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in wear_tint_srgb)
        mix_w = nt.nodes.new("ShaderNodeMix")
        mix_w.data_type = "RGBA"
        mix_w.blend_type = "MIX"
        mix_w.location = (-260, 320)
        mix_w.inputs["B"].default_value = (*lin, 1.0)
        nt.links.new(mult_w.outputs["Value"], mix_w.inputs["Factor"])
        nt.links.new(col_out, mix_w.inputs["A"])
        col_out = mix_w.outputs["Result"]

    if ao_fac > 0.0:
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.location = (-260, 560)
        ao.samples = 4
        ao.inputs["Distance"].default_value = ao_dist
        mix_ao = nt.nodes.new("ShaderNodeMix")
        mix_ao.data_type = "RGBA"
        mix_ao.blend_type = "MULTIPLY"
        mix_ao.location = (-80, 280)
        mix_ao.inputs["Factor"].default_value = ao_fac
        nt.links.new(col_out, mix_ao.inputs["A"])
        nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
        col_out = mix_ao.outputs["Result"]
    nt.links.new(col_out, bsdf.inputs["Base Color"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.location = (-700, -20)
    t_rgh.image = _load_packed(f"{prefix}_roughness.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], t_rgh.inputs["Vector"])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (-360, -20)
    mr.clamp = True
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 1.0
    mr.inputs["To Min"].default_value = max(MIN_ROUGH, rough_lo)
    mr.inputs["To Max"].default_value = max(MIN_ROUGH, rough_hi)
    nt.links.new(t_rgh.outputs["Color"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.location = (-700, -320)
    t_nrm.image = _load_packed(f"{prefix}_normal.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], t_nrm.inputs["Vector"])

    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.location = (-360, -320)
    nm.space = "TANGENT"
    nm.inputs["Strength"].default_value = normal_strength
    nt.links.new(t_nrm.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = metallic
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular_ior
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.0
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = max(MIN_ROUGH, coat_roughness)
    return cu.enforce_pbr_invariants(mat)


def _build_solid_mat(
    name: str,
    srgb_hex: str,
    roughness: float,
    metallic: float = 0.0,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.35,
) -> bpy.types.Material:
    mat, _nt, bsdf, _out = cu._new_material(name)
    h = srgb_hex.lstrip("#")
    vals = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals)
    bsdf.inputs["Base Color"].default_value = (*lin, 1.0)
    bsdf.inputs["Roughness"].default_value = max(MIN_ROUGH, roughness)
    bsdf.inputs["Metallic"].default_value = metallic
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.0
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = max(MIN_ROUGH, coat_roughness)
    return cu.enforce_pbr_invariants(mat)


def create_materials() -> dict[str, bpy.types.Material]:
    return {
        # Weathered dark charcoal/olive-slate suede-leather + subtle dusty toe/welt wear (#595C54)
        "leather": _build_tex_material(
            "Mat_Elena_BootLeather", "boot_leather",
            uv_scale=1.0, sat_mult=1.06, val_mult=0.78,
            normal_strength=0.78, rough_lo=0.58, rough_hi=0.86,
            specular_ior=0.40, wear_tint_srgb=(0.35, 0.36, 0.32), wear_fac=0.38,
            ao_fac=0.42, ao_dist=0.028,
        ),
        "cordura": _build_tex_material(
            "Mat_Elena_BootCordura", "boot_cordura",
            uv_scale=1.0, sat_mult=1.04, val_mult=0.74,
            normal_strength=0.84, rough_lo=0.66, rough_hi=0.90,
            specular_ior=0.35, ao_fac=0.44, ao_dist=0.028,
        ),
        "cushion": _build_tex_material(
            "Mat_Elena_KneepadCushion", "boot_cordura",
            uv_scale=1.0, sat_mult=0.95, val_mult=0.62,
            normal_strength=0.76, rough_lo=0.68, rough_hi=0.90,
            specular_ior=0.34, ao_fac=0.48, ao_dist=0.032,
        ),
        "rubber": _build_tex_material(
            "Mat_Elena_BootSoleRubber", "boot_sole_rubber",
            uv_scale=1.0, sat_mult=1.0, val_mult=0.58,
            normal_strength=0.68, rough_lo=0.62, rough_hi=0.90,
            specular_ior=0.42, wear_tint_srgb=(0.30, 0.31, 0.28), wear_fac=0.22,
            ao_fac=0.46, ao_dist=0.024,
        ),
        "lace": _build_tex_material(
            "Mat_Elena_BootLace", "boot_lace_webbing",
            uv_scale=1.0, sat_mult=1.0, val_mult=0.76,
            normal_strength=0.84, rough_lo=0.68, rough_hi=0.90,
            specular_ior=0.34, ao_fac=0.34, ao_dist=0.018,
        ),
        "shell": _build_tex_material(
            "Mat_Elena_KneepadShell", "kneepad_shell",
            uv_scale=1.0, sat_mult=0.96, val_mult=0.72,
            coat_weight=0.07, coat_roughness=0.40,
            normal_strength=0.64, rough_lo=0.42, rough_hi=0.66,
            specular_ior=0.50, wear_tint_srgb=(0.31, 0.32, 0.30), wear_fac=0.36,
            ao_fac=0.48, ao_dist=0.024,
        ),
        "strap": _build_tex_material(
            "Mat_Elena_StrapOlive", "strap_olive_webbing",
            uv_scale=1.0, sat_mult=1.10, val_mult=0.92,
            normal_strength=0.80, rough_lo=0.68, rough_hi=0.90,
            specular_ior=0.36, ao_fac=0.38, ao_dist=0.024,
        ),
        "gunmetal": _build_solid_mat(
            "Mat_Elena_HardwareGunmetal", "#464C50", roughness=0.30, metallic=0.90,
            coat_weight=0.06, coat_roughness=0.26,
        ),
        "stitch": _build_solid_mat(
            "Mat_Elena_StitchThread", "#585C4F", roughness=0.80, metallic=0.0,
        ),
    }


# ---------------------------------------------------------------------------
# Generic Clean Quad Mesh Helpers (UV, Vertex Wear, Thick Closed Panels)
# ---------------------------------------------------------------------------

def assign_box_uv(obj: bpy.types.Object, meters_per_tile: float = 0.16) -> None:
    me = obj.data
    uv_layer = me.uv_layers.active or me.uv_layers.new(name="UVMap")
    uv_layer.name = "UVMap"
    inv_t = 1.0 / max(1e-5, meters_per_tile)
    for poly in me.polygons:
        n = poly.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            if az >= ax and az >= ay:
                uv_layer.data[li].uv = (co.x * inv_t, co.y * inv_t)
            elif ax >= ay:
                uv_layer.data[li].uv = (co.y * inv_t, co.z * inv_t)
            else:
                uv_layer.data[li].uv = (co.x * inv_t, co.z * inv_t)


def set_wear_attribute(obj: bpy.types.Object, wear_fn: Callable[[Vector], float]) -> None:
    me = obj.data
    if "boot_wear" in me.color_attributes:
        me.color_attributes.remove(me.color_attributes["boot_wear"])
    attr = me.color_attributes.new(name="boot_wear", type="FLOAT_COLOR", domain="POINT")
    for i, v in enumerate(me.vertices):
        w = max(0.0, min(1.0, float(wear_fn(v.co))))
        attr.data[i].color = (w, w, w, 1.0)


def _poke_ngon_caps(bm: bmesh.types.BMesh) -> None:
    ngons = [f for f in bm.faces if len(f.verts) > 4]
    if ngons:
        bmesh.ops.poke(bm, faces=ngons)


def build_uv_tube(
    name: str,
    points: Sequence[Vector],
    radius: float | Sequence[float],
    sides: int = 10,
    u_scale: float = 1.0,
    v_scale: float = 28.0,
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    pts = [Vector(p) for p in points]
    n_p = len(pts)
    radii = [radius] * n_p if isinstance(radius, (int, float)) else list(radius)
    bm = bmesh.new()
    rings: list[list[bmesh.types.BMVert]] = []
    arc_len = [0.0]
    for i in range(1, n_p):
        arc_len.append(arc_len[-1] + (pts[i] - pts[i - 1]).length)

    prev_n: Vector | None = None
    for i, p in enumerate(pts):
        if i == 0:
            tang = (pts[1] - pts[0]).normalized()
        elif i == n_p - 1:
            tang = (pts[-1] - pts[-2]).normalized()
        else:
            tang = (pts[i + 1] - pts[i - 1]).normalized()
        if prev_n is None:
            ref = Vector((0.0, 0.0, 1.0)) if abs(tang.z) < 0.90 else Vector((1.0, 0.0, 0.0))
            n1 = tang.cross(ref).normalized()
        else:
            proj = prev_n - tang * prev_n.dot(tang)
            n1 = proj.normalized() if proj.length > 1e-6 else tang.cross(Vector((0.0, 0.0, 1.0))).normalized()
        n2 = tang.cross(n1).normalized()
        prev_n = n1
        r = radii[i]
        ring = []
        for k in range(sides):
            a = 2.0 * math.pi * k / sides
            ring.append(bm.verts.new(p + (n1 * math.cos(a) + n2 * math.sin(a)) * r))
        rings.append(ring)

    uv_layer = bm.loops.layers.uv.new("UVMap")
    for i in range(n_p - 1):
        v0 = arc_len[i] * v_scale
        v1 = arc_len[i + 1] * v_scale
        for k in range(sides):
            nk = (k + 1) % sides
            f = bm.faces.new((rings[i][k], rings[i][nk], rings[i + 1][nk], rings[i + 1][k]))
            u0 = (k / sides) * u_scale
            u1 = ((k + 1) / sides) * u_scale
            f.loops[0][uv_layer].uv = (u0, v0)
            f.loops[1][uv_layer].uv = (u1, v0)
            f.loops[2][uv_layer].uv = (u1, v1)
            f.loops[3][uv_layer].uv = (u0, v1)

    f_start = bm.faces.new(list(reversed(rings[0])))
    f_end = bm.faces.new(rings[-1])
    if len(f_start.verts) > 4:
        bmesh.ops.poke(bm, faces=[f_start, f_end])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    if col is not None:
        col.objects.link(obj)
    return obj


def build_thick_grid_shell(
    name: str,
    inner_grid: list[list[Vector]],
    thick_fn: Callable[[int, int, int, int], float],
    out_dir_grid: list[list[Vector]] | None = None,
    closed_u: bool = False,
    cap_bottom: bool = True,
    cap_top: bool = True,
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Build a watertight manifold closed shell extruded strictly OUTWARD from inner_grid.

    This guarantees the inner surface matches exact BVH clearance tables while outer
    relief/thickness grows outward away from the base body and suit.
    """
    nr = len(inner_grid)
    nc = len(inner_grid[0])
    bm = bmesh.new()

    in_v: list[list[bmesh.types.BMVert]] = []
    out_v: list[list[bmesh.types.BMVert]] = []

    for r in range(nr):
        row_in = []
        row_out = []
        for c in range(nc):
            p = inner_grid[r][c]
            if out_dir_grid is not None:
                n = out_dir_grid[r][c].normalized()
            else:
                pa = inner_grid[r][(c + 1) % nc] if closed_u else inner_grid[r][min(nc - 1, c + 1)]
                pb = inner_grid[r][(c - 1) % nc] if closed_u else inner_grid[r][max(0, c - 1)]
                pc = inner_grid[min(nr - 1, r + 1)][c]
                pd = inner_grid[max(0, r - 1)][c]
                tu = pa - pb
                tv = pc - pd
                n = tu.cross(tv)
                if n.length < 1e-8:
                    n = Vector((p.x, p.y, 0.0))
                n.normalize()
            t = float(thick_fn(r, c, nr, nc))
            row_in.append(bm.verts.new(p))
            row_out.append(bm.verts.new(p + n * t))
        in_v.append(row_in)
        out_v.append(row_out)

    c_limit = nc if closed_u else nc - 1
    for r in range(nr - 1):
        for c in range(c_limit):
            cn = (c + 1) % nc
            bm.faces.new((out_v[r][c], out_v[r][cn], out_v[r + 1][cn], out_v[r + 1][c]))
            bm.faces.new((in_v[r][cn], in_v[r][c], in_v[r + 1][c], in_v[r + 1][cn]))

    if cap_bottom:
        for c in range(c_limit):
            cn = (c + 1) % nc
            bm.faces.new((in_v[0][c], in_v[0][cn], out_v[0][cn], out_v[0][c]))
    if cap_top:
        for c in range(c_limit):
            cn = (c + 1) % nc
            bm.faces.new((out_v[nr - 1][c], out_v[nr - 1][cn], in_v[nr - 1][cn], in_v[nr - 1][c]))
    if not closed_u:
        for r in range(nr - 1):
            bm.faces.new((in_v[r][0], out_v[r][0], out_v[r + 1][0], in_v[r + 1][0]))
            bm.faces.new((out_v[r][nc - 1], in_v[r][nc - 1], in_v[r + 1][nc - 1], out_v[r + 1][nc - 1]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    if col is not None:
        col.objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# Boot Footplan & Measured Cuff-Swallowing Envelope (Left Local Frame)
# ---------------------------------------------------------------------------

# Anatomical female combat last sized directly from 00 bare foot local bounds:
#   min_y=-0.1738, max_y=+0.0403, x=[-0.0347, +0.0531], bare_sole_z=0.0360 m
_LAT_MULT_PTS = [
    (-0.197, 0.0410),
    (-0.170, 0.0562),
    (-0.145, 0.0622),
    (-0.115, 0.0642),
    (-0.085, 0.0625),
    (-0.055, 0.0568),
    (-0.025, 0.0495),
    (0.005, 0.0472),
    (0.036, 0.0448),
    (0.068, 0.0380),
]

_MED_MULT_PTS = [
    (-0.197, 0.0370),
    (-0.170, 0.0478),
    (-0.145, 0.0508),
    (-0.115, 0.0498),
    (-0.085, 0.0465),
    (-0.055, 0.0380),
    (-0.025, 0.0320),
    (0.005, 0.0318),
    (0.036, 0.0312),
    (0.068, 0.0320),
]


def _superellipse_unit(ang: float, p_front: float = 2.40, p_back: float = 2.15) -> tuple[float, float]:
    ca, sa = math.cos(ang), math.sin(ang)
    w_front = 0.5 * (1.0 - math.tanh(sa * 4.0))
    p = p_back * (1.0 - w_front) + p_front * w_front
    denom = (abs(ca) ** p + abs(sa) ** p) ** (1.0 / p)
    return ca / max(1e-6, denom), sa / max(1e-6, denom)


def footplan_xy(
    ang: float,
    y_min: float = Y_TOE,
    y_max: float = Y_HEEL,
    extra_r: float = 0.0,
    sole_flare: float = 0.0,
) -> tuple[float, float]:
    ux, uy = _superellipse_unit(ang, p_front=2.40, p_back=2.15)
    cy = 0.5 * (y_min + y_max)
    ry = 0.5 * (y_max - y_min)
    y = cy + uy * ry
    lat_w = _eval_profile(_LAT_MULT_PTS, y)
    med_w = _eval_profile(_MED_MULT_PTS, y)
    if sole_flare > 0.0:
        arch_dip = 1.0 - 0.34 * math.exp(-((y + 0.024) / 0.034) ** 2)
        lat_w += sole_flare * arch_dip
        med_w += sole_flare * arch_dip * 0.92
    lat_w += extra_r
    med_w += extra_r
    cx = 0.5 * (lat_w - med_w) * (1.0 - 0.30 * (uy * uy))
    hw = 0.5 * (lat_w + med_w)
    x = cx + ux * hw
    if extra_r > 0.0:
        y += uy * extra_r * 0.32
    return x, y


def footplan_ring(
    n_verts: int = 72,
    y_min: float = Y_TOE,
    y_max: float = Y_HEEL,
    extra_r: float = 0.0,
    sole_flare: float = 0.0,
    z_fn: Callable[[float, float, float], float] | float = 0.0,
) -> list[Vector]:
    pts = []
    for i in range(n_verts):
        ang = (2.0 * math.pi * i) / n_verts
        x, y = footplan_xy(ang, y_min=y_min, y_max=y_max, extra_r=extra_r, sole_flare=sole_flare)
        z = z_fn(x, y, ang) if callable(z_fn) else float(z_fn)
        pts.append(Vector((x, y, z)))
    return pts


def _footplan_x_bounds_at_y(y: float, sole_flare: float = 0.0045) -> tuple[float, float]:
    y_min, y_max = Y_TOE - 0.003, Y_HEEL + 0.003
    cy = 0.5 * (y_min + y_max)
    ry = 0.5 * (y_max - y_min)
    yc = max(y_min + 0.001, min(y_max - 0.001, y))
    uy = (yc - cy) / ry
    w_front = 0.5 * (1.0 - math.tanh(uy * 4.0))
    p = 2.15 * (1.0 - w_front) + 2.40 * w_front
    ux_max = max(0.0, 1.0 - min(0.9999, abs(uy) ** p)) ** (1.0 / p)
    lat_w = _eval_profile(_LAT_MULT_PTS, yc)
    med_w = _eval_profile(_MED_MULT_PTS, yc)
    arch_dip = 1.0 - 0.34 * math.exp(-((yc + 0.024) / 0.034) ** 2)
    lat_w += sole_flare * arch_dip
    med_w += sole_flare * arch_dip * 0.92
    cx = 0.5 * (lat_w - med_w) * (1.0 - 0.30 * (uy * uy))
    hw = 0.5 * (lat_w + med_w)
    return cx - ux_max * hw, cx + ux_max * hw


def _clamp_poly_inside_outsole(poly_xy: Sequence[tuple[float, float]], margin_m: float = 0.0022) -> list[tuple[float, float]]:
    out = []
    for x, y in poly_xy:
        yc = max(Y_TOE - 0.003 + margin_m, min(Y_HEEL + 0.003 - margin_m, y))
        xmin, xmax = _footplan_x_bounds_at_y(yc)
        xc = max(xmin + margin_m, min(xmax - margin_m, x))
        out.append((xc, yc))
    return out


class BootLastEnvelope:
    """Unified combat boot parametric outer & inner rings guaranteed clear of 00 & 02."""

    def __init__(self, ref: dict) -> None:
        self.l_foot_local: list[Vector] = ref["l_foot_local"]
        self.l_cuff_local: list[Vector] = ref["l_cuff_local"]
        self.cuff_bvh_local: BVHTree = ref["cuff_bvh_local"]
        self.n_ang = 72
        self.z_levels = [
            0.030, 0.036, 0.044, 0.052, 0.059, 0.066, 0.072, 0.078, 0.085,
            0.092, 0.099, 0.106, 0.114, 0.122, 0.130, 0.138, 0.146, 0.154,
            0.162, 0.168, 0.172, 0.176, 0.180, 0.184, 0.188, 0.192, 0.196,
            0.200, 0.204, 0.208, 0.211, 0.214,
        ]
        self._upper_inner_cache: list[list[Vector]] = []
        self._upper_outer_cache: list[list[Vector]] = []
        self._build_envelope()

    @staticmethod
    def _base_y_front(z: float) -> float:
        pts = [
            (0.030, -0.1935),
            (0.042, -0.1975),
            (0.054, -0.1955),
            (0.064, -0.1910),
            (0.073, -0.1760),
            (0.082, -0.1380),
            (0.094, -0.1080),
            (0.108, -0.0820),
            (0.124, -0.0640),
            (0.142, -0.0550),
            (0.162, -0.0550),
            (0.182, -0.0580),
            (0.202, -0.0608),
            (0.216, -0.0605),
        ]
        return _eval_profile(pts, z)

    @staticmethod
    def _base_y_back(z: float) -> float:
        pts = [
            (0.030, 0.0630),
            (0.050, 0.0648),
            (0.076, 0.0615),
            (0.102, 0.0555),
            (0.128, 0.0510),
            (0.154, 0.0540),
            (0.176, 0.0608),
            (0.196, 0.0622),
            (0.216, 0.0625),
        ]
        return _eval_profile(pts, z)

    @staticmethod
    def _flex_crease(x: float, y: float, z: float, ca: float, sa: float) -> float:
        r = 0.0
        front_w = max(0.0, -sa) ** 0.72
        if -0.165 < y < -0.072 and z > 0.042 and sa < 0.25:
            yt = y - 0.18 * (x - 0.008)
            zf = max(0.0, min(1.0, (z - 0.042) / 0.012))
            for cy, amp, wid in ((-0.138, -0.0032, 0.0072), (-0.112, -0.0036, 0.0075), (-0.088, -0.0024, 0.0070)):
                d = (yt - cy) / wid
                r += (amp * math.exp(-d * d) + (-amp * 0.45) * math.exp(-((d - 1.25) ** 2))) * zf * (max(0.0, -sa) ** 0.5)
        if 0.098 < z < 0.165:
            env = math.sin(max(0.0, min(1.0, (z - 0.098) / 0.067)) * math.pi)
            za = z + 0.010 * (abs(ca) ** 1.15)
            f1 = math.exp(-((za - 0.118) / 0.0062) ** 2)
            f2 = math.exp(-((za - 0.138) / 0.0062) ** 2)
            r += -0.0028 * (f1 + 0.90 * f2) * env * (0.35 + 0.65 * front_w)
        return r

    def _build_envelope(self) -> None:
        # Keep exact superellipse combat-last XY on the forefoot/foot (NEVER polar-project
        # toe radius onto lateral/medial sides!) and smoothly blend into polar 02 ankle-cuff
        # containment strictly on the cylindrical shaft (z >= 0.146 m).
        n = self.n_ang
        nr = len(self.z_levels)
        base_rings: list[list[Vector]] = []
        raw_cuff_r: list[list[float]] = []

        for r, z in enumerate(self.z_levels):
            t_shaft = _smoothstep(0.072, 0.136, z)
            yf = self._base_y_front(z)
            yb = self._base_y_back(z)
            cy = 0.5 * (yf + yb)
            ry = 0.5 * (yb - yf)
            u_cuff = max(0.0, (z - 0.140) / 0.074)
            rx_shaft = 0.0440 + 0.0112 * (u_cuff ** 0.90)
            rx_shaft += 0.0038 * math.exp(-((z - 0.108) / 0.020) ** 2)

            b_ring: list[Vector] = []
            c_r = [0.0] * n
            for i in range(n):
                ang = (2.0 * math.pi * i) / n
                ca, sa = math.cos(ang), math.sin(ang)
                med_b = 0.5 * (1.0 - math.tanh(ca * 3.0))
                p_foot = 2.22 * (1.0 - med_b) + 2.52 * med_b
                ux, uy = _superellipse_unit(
                    ang,
                    p_front=p_foot * (1.0 - t_shaft) + 2.04 * t_shaft,
                    p_back=2.12 * (1.0 - t_shaft) + 2.02 * t_shaft,
                )
                y = cy + uy * ry
                ycl = max(Y_TOE + 0.002, min(Y_HEEL - 0.002, y))
                lat_w = _eval_profile(_LAT_MULT_PTS, ycl) - 0.0036
                med_w = _eval_profile(_MED_MULT_PTS, ycl) - 0.0036
                if 0.042 < z < 0.098 and sa < 0.0:
                    zt = (z - 0.042) / 0.056
                    lat_w *= max(0.84, 1.0 - 0.068 * (zt ** 0.85) * ((-sa) ** 0.85) * (1.0 + 0.45 * max(0.0, ca)))
                    med_w *= max(0.95, 1.0 - 0.012 * (zt ** 0.90) * ((-sa) ** 0.90))
                cx_f = 0.5 * (lat_w - med_w) * (1.0 - 0.30 * (uy * uy))
                rx_f = 0.5 * (lat_w + med_w)
                cx = cx_f * (1.0 - t_shaft) + SHAFT_CX * t_shaft
                rx = rx_f * (1.0 - t_shaft) + rx_shaft * t_shaft
                x_b = cx + ux * rx
                z_crown = 0.0
                if 0.048 < z < 0.104 and sa < -0.15:
                    z_env = math.sin(max(0.0, min(1.0, (z - 0.048) / 0.056)) * math.pi)
                    f_env = ((-sa - 0.15) / 0.85) ** 1.22
                    ax = max(0.0, 1.0 - ((x_b - 0.006) / 0.048) ** 2)
                    z_crown = 0.0046 * z_env * f_env * ax
                b_ring.append(Vector((x_b, y, z + z_crown)))
                c_r[i] = math.hypot(x_b - SHAFT_CX, y - SHAFT_CY)

            # Enforce strict polar radial clearance ONLY on the ankle/cuff shaft (z >= 0.160)!
            if z >= 0.160:
                for p in self.l_cuff_local:
                    if abs(p.z - z) <= 0.015:
                        ang_p = math.atan2(p.y - SHAFT_CY, p.x - SHAFT_CX) % (2.0 * math.pi)
                        r_req = math.hypot(p.x - SHAFT_CX, p.y - SHAFT_CY) + 0.0056
                        idx_f = (ang_p / (2.0 * math.pi)) * n
                        for dk in (-1, 0, 1):
                            ii = (int(round(idx_f)) + dk) % n
                            if r_req > c_r[ii]:
                                c_r[ii] = r_req
                origin = Vector((SHAFT_CX, SHAFT_CY, z))
                for i in range(n):
                    ang = (2.0 * math.pi * i) / n
                    dvec = Vector((math.cos(ang), math.sin(ang), 0.0))
                    hit_far, _hn, _hi, _hd = self.cuff_bvh_local.ray_cast(origin + dvec * 0.25, -dvec, 0.25)
                    if hit_far is not None:
                        r_bvh = math.hypot(hit_far.x - SHAFT_CX, hit_far.y - SHAFT_CY) + 0.0056
                        if r_bvh > c_r[i]:
                            c_r[i] = r_bvh
                # Smooth circumferentially with strict outward floor!
                c_r = _circular_gaussian(c_r, sigma=2.2, outward_floor=c_r)

            base_rings.append(b_ring)
            raw_cuff_r.append(c_r)

        # Smooth cuff radius vertically from z=0.118 up to top so zero horizontal step ridge forms!
        cuff_start_r = next(i for i, z in enumerate(self.z_levels) if z >= 0.118)
        for i in range(n):
            col = [raw_cuff_r[r][i] for r in range(cuff_start_r, nr)]
            col_sm = _linear_gaussian(col, sigma=3.2, outward_floor=col)
            for k, r in enumerate(range(cuff_start_r, nr)):
                raw_cuff_r[r][i] = max(col[k], col_sm[k])

        # Build clean inner & outer rings (superellipse forefoot + smooth polar cuff shaft!)
        for r, z in enumerate(self.z_levels):
            in_ring: list[Vector] = []
            out_ring: list[Vector] = []
            thick = 0.0036 if z >= 0.165 else 0.0040
            w_polar = _smoothstep(0.132, 0.166, z)
            for i in range(n):
                ang = (2.0 * math.pi * i) / n
                ca, sa = math.cos(ang), math.sin(ang)
                bp = base_rings[r][i]
                if w_polar > 0.0:
                    px_p = SHAFT_CX + ca * raw_cuff_r[r][i]
                    py_p = SHAFT_CY + sa * raw_cuff_r[r][i]
                    px = bp.x * (1.0 - w_polar) + px_p * w_polar
                    py = bp.y * (1.0 - w_polar) + py_p * w_polar
                else:
                    px, py = bp.x, bp.y
                # Local outward unit normal tangent to the superellipse ring (NOT radial from heel!)
                p_prev = base_rings[r][(i - 1) % n]
                p_next = base_rings[r][(i + 1) % n]
                tx, ty = p_next.x - p_prev.x, p_next.y - p_prev.y
                tl = math.hypot(tx, ty)
                nx, ny = (ty / tl, -tx / tl) if tl > 1e-6 else (ca, sa)
                if nx * (px - SHAFT_CX) + ny * (py - SHAFT_CY) < 0.0:
                    nx, ny = -nx, -ny
                if w_polar > 0.5:
                    nx = nx * (1.0 - w_polar) + ca * w_polar
                    ny = ny * (1.0 - w_polar) + sa * w_polar
                    nl = math.hypot(nx, ny)
                    nx, ny = nx / nl, ny / nl
                crease = max(-0.0014, self._flex_crease(px, py, z, ca, sa)) if z < 0.162 else 0.0
                in_ring.append(Vector((px, py, bp.z)))
                out_ring.append(Vector((px + nx * (thick + crease), py + ny * (thick + crease), bp.z)))
            self._upper_inner_cache.append(in_ring)
            self._upper_outer_cache.append(out_ring)

    def upper_inner_ring(self, z: float) -> list[Vector]:
        return self._interp_ring(self._upper_inner_cache, z)

    def upper_outer_ring(self, z: float, extra_r: float = 0.0) -> list[Vector]:
        ring = self._interp_ring(self._upper_outer_cache, z)
        if abs(extra_r) < 1e-8:
            return ring
        out = []
        n = len(ring)
        for i, p in enumerate(ring):
            d = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0))
            if d.length > 1e-6:
                d.normalize()
            else:
                ang = (2.0 * math.pi * i) / n
                d = Vector((math.cos(ang), math.sin(ang), 0.0))
            out.append(p + d * extra_r)
        return out

    def _interp_ring(self, cache: list[list[Vector]], z: float) -> list[Vector]:
        if z <= self.z_levels[0]:
            return [p.copy() for p in cache[0]]
        if z >= self.z_levels[-1]:
            return [p.copy() for p in cache[-1]]
        for r in range(len(self.z_levels) - 1):
            z0, z1 = self.z_levels[r], self.z_levels[r + 1]
            if z0 <= z <= z1:
                t = (z - z0) / max(1e-8, z1 - z0)
                return [cache[r][i].lerp(cache[r + 1][i], t) for i in range(self.n_ang)]
        return [p.copy() for p in cache[-1]]

    @staticmethod
    def sample_ring_at_angle(ring: Sequence[Vector], ang: float) -> Vector:
        n = len(ring)
        a = ang % (2.0 * math.pi)
        idx_f = (a / (2.0 * math.pi)) * n
        i0 = int(math.floor(idx_f)) % n
        i1 = (i0 + 1) % n
        t = idx_f - math.floor(idx_f)
        return ring[i0].lerp(ring[i1], t)


# ---------------------------------------------------------------------------
# Lug Geometry Helpers (DEAD-FLAT Z = 0.000000 m, ZERO Heel Drop!)
# ---------------------------------------------------------------------------

def _add_beveled_lug_prism(
    bm: bmesh.types.BMesh,
    poly_xy: Sequence[tuple[float, float]],
    z_bot: float,
    z_top: float,
    draft_inset: float = 0.0012,
    chamfer_z: float = 0.0009,
    chamfer_inset: float = 0.0007,
    clamp_inside: bool = True,
) -> None:
    pts = _clamp_poly_inside_outsole(poly_xy, 0.0018) if clamp_inside else list(poly_xy)
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)

    def _inset(inset_m: float) -> list[tuple[float, float]]:
        out = []
        for x, y in pts:
            dx, dy = x - cx, y - cy
            d = math.hypot(dx, dy)
            s = max(0.25, (d - inset_m) / max(1e-6, d))
            out.append((cx + dx * s, cy + dy * s))
        return out

    p_b0 = _inset(draft_inset + chamfer_inset)
    p_b1 = _inset(draft_inset)
    p_t = pts
    levels = [
        (p_b0, z_bot),
        (p_b1, z_bot + chamfer_z),
        (p_t, z_top),
    ]
    rings = [[bm.verts.new(Vector((x, y, z))) for x, y in lp] for lp, z in levels]
    m = len(pts)
    for r0, r1 in zip(rings[:-1], rings[1:]):
        for k in range(m):
            nk = (k + 1) % m
            bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
    fb = bm.faces.new(list(reversed(rings[0])))
    ft = bm.faces.new(rings[-1])
    if m > 4:
        bmesh.ops.poke(bm, faces=[fb, ft])


def _lug_quad(cx: float, cy: float, w: float, l: float, angle_rad: float = 0.0, taper: float = 0.88) -> list[tuple[float, float]]:
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    hw, hl = w * 0.5, l * 0.5
    raw = [(-hw, -hl), (hw, -hl), (hw * taper, hl), (-hw * taper, hl)]
    return [(cx + x * ca - y * sa, cy + x * sa + y * ca) for x, y in raw]


def _chevron_poly(cx: float, cy: float, half_w: float, depth: float, tip_dir: float = -1.0, thick: float = 0.0092) -> list[tuple[float, float]]:
    y_tip = cy + tip_dir * depth * 0.5
    y_wing = cy - tip_dir * depth * 0.5
    return [
        (cx - half_w, y_wing),
        (cx, y_tip),
        (cx + half_w, y_wing),
        (cx + half_w * 0.86, y_wing - tip_dir * thick),
        (cx, y_tip - tip_dir * thick),
        (cx - half_w * 0.86, y_wing - tip_dir * thick),
    ]


def _find_ang_for_y(side_sign: float, target_y: float) -> float:
    best_a, best_e = 0.0, 1e9
    steps = 160
    start_a = -0.5 * math.pi if side_sign > 0 else 0.5 * math.pi
    for k in range(steps + 1):
        a = start_a + (k / steps) * math.pi
        x, y = footplan_xy(a, y_min=Y_TOE - 0.003, y_max=Y_HEEL + 0.003, sole_flare=0.0046)
        if (side_sign > 0 and x < 0.008) or (side_sign < 0 and x > 0.008):
            continue
        err = abs(y - target_y)
        if err < best_e:
            best_e = err
            best_a = a
    return best_a


def _perimeter_lug_poly(ang: float, half_w: float, r_in: float, r_out: float, taper_out: float = 0.78, skew_rad: float = 0.0) -> list[tuple[float, float]]:
    px, py = footplan_xy(ang, y_min=Y_TOE - 0.003, y_max=Y_HEEL + 0.003, sole_flare=0.0046)
    pa = footplan_xy(ang + 0.04, y_min=Y_TOE - 0.003, y_max=Y_HEEL + 0.003, sole_flare=0.0046)
    pb = footplan_xy(ang - 0.04, y_min=Y_TOE - 0.003, y_max=Y_HEEL + 0.003, sole_flare=0.0046)
    tx, ty = pa[0] - pb[0], pa[1] - pb[1]
    tl = math.hypot(tx, ty)
    tx, ty = (tx / tl, ty / tl) if tl > 1e-6 else (1.0, 0.0)
    nx, ny = ty, -tx
    if nx * (px - 0.008) + ny * (py + 0.065) < 0.0:
        nx, ny = -nx, -ny
    if abs(skew_rad) > 1e-6:
        cs, ss = math.cos(skew_rad), math.sin(skew_rad)
        nx, ny = nx * cs - ny * ss, nx * ss + ny * cs
        tx, ty = tx * cs - ty * ss, tx * ss + ty * cs
    hw_in = half_w
    hw_out = half_w * taper_out
    return [
        (px - nx * r_in - tx * hw_in, py - ny * r_in - ty * hw_in),
        (px + nx * r_out - tx * hw_out, py + ny * r_out - ty * hw_out),
        (px + nx * r_out + tx * hw_out, py + ny * r_out + ty * hw_out),
        (px - nx * r_in + tx * hw_in, py - ny * r_in + ty * hw_in),
    ]


# ---------------------------------------------------------------------------
# Boot Builders (Left Local Frame)
# ---------------------------------------------------------------------------

def build_outsole(col: bpy.types.Collection, mat_rubber: bpy.types.Material) -> bpy.types.Object:
    def base_bot_z(x: float, y: float, ang: float) -> float:
        if y <= -0.052 or y >= 0.004:
            return OUTSOLE_BASE_Z
        u = (y + 0.052) / 0.056
        arch = math.sin(u * math.pi) ** 0.90
        return OUTSOLE_BASE_Z + (ARCH_PEAK_Z - OUTSOLE_BASE_Z) * arch

    def base_top_z(x: float, y: float, ang: float) -> float:
        bz = base_bot_z(x, y, ang)
        return max(bz + 0.0072, 0.0195)

    n = 72
    r0 = footplan_ring(n, y_min=Y_TOE - 0.0028, y_max=Y_HEEL + 0.0028, sole_flare=0.0044, z_fn=base_bot_z)
    r1 = footplan_ring(n, y_min=Y_TOE - 0.0038, y_max=Y_HEEL + 0.0038, sole_flare=0.0058, z_fn=lambda x, y, a: base_bot_z(x, y, a) + 0.0028)
    r2 = footplan_ring(n, y_min=Y_TOE - 0.0034, y_max=Y_HEEL + 0.0034, sole_flare=0.0068, z_fn=lambda x, y, a: base_top_z(x, y, a) - 0.0022)
    r3 = footplan_ring(n, y_min=Y_TOE - 0.0020, y_max=Y_HEEL + 0.0020, sole_flare=0.0058, z_fn=base_top_z)
    base_obj = cu.create_loft_mesh("Elena_Boot_Outsole_L", [r0, r1, r2, r3], cap_start=True, cap_end=True, col=col)

    bm = bmesh.new()
    bm.from_mesh(base_obj.data)
    _poke_ngon_caps(bm)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # 1. Forefoot perimeter notched Vibram lugs — ALL DEAD-FLAT Z = 0.000000 m!
    ff_stations = [
        (-0.162, 0.0060, 0.012, 0.0030, 0.08),
        (-0.142, 0.0066, 0.013, 0.0032, 0.05),
        (-0.122, 0.0068, 0.014, 0.0034, 0.02),
        (-0.102, 0.0068, 0.014, 0.0034, 0.00),
        (-0.082, 0.0066, 0.013, 0.0032, -0.04),
        (-0.062, 0.0062, 0.012, 0.0028, -0.07),
    ]
    for yt, hw, rin, rout, sk in ff_stations:
        for sgn in (1.0, -1.0):
            ang = _find_ang_for_y(sgn, yt)
            _add_beveled_lug_prism(
                bm, _perimeter_lug_poly(ang, hw, rin, rout, taper_out=0.76, skew_rad=sgn * sk),
                z_bot=0.0, z_top=0.0155, draft_inset=0.0013, chamfer_z=0.0009, chamfer_inset=0.0007, clamp_inside=False,
            )

    # Front wrap-around toe kicker teeth — ALL Z = 0.000000 m (dead-flat!)
    for d_deg, hw_t in ((-28.0, 0.0056), (-9.0, 0.0060), (9.0, 0.0060), (28.0, 0.0056)):
        ang_t = 1.5 * math.pi + math.radians(d_deg)
        _add_beveled_lug_prism(
            bm, _perimeter_lug_poly(ang_t, hw_t, 0.011, 0.0026, taper_out=0.74),
            z_bot=0.0, z_top=0.0156, draft_inset=0.0012, chamfer_z=0.0009, chamfer_inset=0.0007, clamp_inside=False,
        )

    # Forward-bite inner Vibram chevrons + diamond cleats — Z = 0.000000 m!
    for y, hw in [(-0.156, 0.020), (-0.132, 0.024), (-0.108, 0.024), (-0.084, 0.019)]:
        lat_w = _eval_profile(_LAT_MULT_PTS, y)
        med_w = _eval_profile(_MED_MULT_PTS, y)
        cx_l = 0.5 * (lat_w - med_w) * 0.85
        _add_beveled_lug_prism(
            bm, _chevron_poly(cx_l, y, hw, depth=0.0115, tip_dir=-1.0, thick=0.0092),
            z_bot=0.0, z_top=0.0124, draft_inset=0.0011, chamfer_z=0.0008, chamfer_inset=0.0007,
        )
    _add_beveled_lug_prism(bm, _lug_quad(0.006, -0.120, 0.010, 0.009, 0.785), z_bot=0.0, z_top=0.0122)
    _add_beveled_lug_prism(bm, _lug_quad(0.006, -0.096, 0.010, 0.009, 0.785), z_bot=0.0, z_top=0.0122)

    # Arch shank torsion ribs (recessed cleanly above ground, crisp profile)
    for ox in (-0.014, 0.0, 0.014):
        _add_beveled_lug_prism(
            bm, _lug_quad(0.006 + ox, -0.024, 0.0062, 0.036, 0.0, 0.92),
            z_bot=0.0105, z_top=0.0170, draft_inset=0.0009, chamfer_z=0.0006, chamfer_inset=0.0005, clamp_inside=False,
        )

    # Heel perimeter lug notches — DEAD-FLAT Z = 0.000000 m (0.0 mm heel-to-toe drop!)
    for yh, hw, rin, rout, sk in ((0.012, 0.0062, 0.011, 0.0030, 0.00), (0.034, 0.0062, 0.011, 0.0032, -0.04)):
        for sgn in (1.0, -1.0):
            ang = _find_ang_for_y(sgn, yh)
            _add_beveled_lug_prism(
                bm, _perimeter_lug_poly(ang, hw, rin, rout, taper_out=0.76, skew_rad=sgn * sk),
                z_bot=0.0, z_top=0.0155, draft_inset=0.0013, chamfer_z=0.0009, chamfer_inset=0.0007, clamp_inside=False,
            )
    for d_deg, hw_r, ro in ((-28.0, 0.0056, 0.0028), (0.0, 0.0068, 0.0026), (28.0, 0.0056, 0.0028)):
        ang_r = 0.5 * math.pi + math.radians(d_deg)
        _add_beveled_lug_prism(
            bm, _perimeter_lug_poly(ang_r, hw_r, 0.011, ro, taper_out=0.76),
            z_bot=0.0, z_top=0.0155, draft_inset=0.0013, chamfer_z=0.0009, chamfer_inset=0.0007, clamp_inside=False,
        )
    _add_beveled_lug_prism(bm, _chevron_poly(0.006, 0.018, 0.014, depth=0.0090, tip_dir=1.0, thick=0.0080), z_bot=0.0, z_top=0.0124)
    _add_beveled_lug_prism(bm, _chevron_poly(0.006, 0.038, 0.012, depth=0.0085, tip_dir=1.0, thick=0.0076), z_bot=0.0, z_top=0.0124)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(base_obj.data)
    bm.free()
    base_obj.data.materials.append(mat_rubber)
    assign_box_uv(base_obj, meters_per_tile=0.18)
    set_wear_attribute(base_obj, lambda p: 0.25 + 0.55 * _smoothstep(0.004, 0.020, p.z) * (0.4 + 0.6 * _smoothstep(-0.08, -0.19, p.y)))
    cu.apply_smooth_by_angle(base_obj, angle_deg=26.0, weighted_normal=False)
    return base_obj


def build_midsole(col: bpy.types.Collection, mat_rubber: bpy.types.Material) -> bpy.types.Object:
    n = 72

    def mid_bot_z(x: float, y: float, ang: float) -> float:
        if y <= -0.052 or y >= 0.004:
            return 0.0155
        u = (y + 0.052) / 0.056
        return 0.0155 + 0.0042 * (math.sin(u * math.pi) ** 0.90)

    def mid_top_z(x: float, y: float, ang: float) -> float:
        # Dead-flat welt deck strictly <= 0.0340 m (2.0 mm below 00 bare sole Z=0.0360 m!)
        return MIDSOLE_TOP_Z

    r0 = footplan_ring(n, y_min=Y_TOE - 0.0020, y_max=Y_HEEL + 0.0020, sole_flare=0.0056, z_fn=mid_bot_z)
    r1 = footplan_ring(n, y_min=Y_TOE - 0.0010, y_max=Y_HEEL + 0.0025, sole_flare=0.0072, z_fn=lambda x, y, a: mid_bot_z(x, y, a) + 0.36 * (mid_top_z(x, y, a) - mid_bot_z(x, y, a)))
    r2 = footplan_ring(n, y_min=Y_TOE - 0.0002, y_max=Y_HEEL + 0.0018, sole_flare=0.0062, z_fn=lambda x, y, a: mid_bot_z(x, y, a) + 0.72 * (mid_top_z(x, y, a) - mid_bot_z(x, y, a)))
    r3 = footplan_ring(n, y_min=Y_TOE + 0.0012, y_max=Y_HEEL + 0.0002, sole_flare=0.0040, z_fn=lambda x, y, a: mid_top_z(x, y, a) - 0.0008)
    r4 = footplan_ring(n, y_min=Y_TOE + 0.0042, y_max=Y_HEEL - 0.0028, sole_flare=0.0010, z_fn=mid_top_z)

    mid = cu.create_loft_mesh("Elena_Boot_Midsole_L", [r0, r1, r2, r3, r4], cap_start=True, cap_end=True, col=col)
    bm = bmesh.new()
    bm.from_mesh(mid.data)
    _poke_ngon_caps(bm)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mid.data)
    bm.free()
    mid.data.materials.append(mat_rubber)
    assign_box_uv(mid, meters_per_tile=0.18)
    set_wear_attribute(mid, lambda p: 0.45 + 0.45 * _smoothstep(-0.08, -0.19, p.y))
    cu.apply_smooth_by_angle(mid, angle_deg=34.0, weighted_normal=False)
    return mid


def build_upper_main(col: bpy.types.Collection, env: BootLastEnvelope, mat_cordura: bpy.types.Material) -> bpy.types.Object:
    n = env.n_ang
    in_grid: list[list[Vector]] = []
    out_dirs: list[list[Vector]] = []
    for z in env.z_levels:
        ring = env.upper_inner_ring(z)
        row_in = []
        row_d = []
        for i, p in enumerate(ring):
            ang = (2.0 * math.pi * i) / n
            back_w = max(0.0, math.sin(ang)) ** 2
            q = p.copy()
            if z > 0.196:
                q.z -= 0.0026 * back_w * ((z - 0.196) / 0.018)
            row_in.append(q)
            d = Vector((q.x - SHAFT_CX, q.y - SHAFT_CY, 0.0))
            row_d.append(d.normalized() if d.length > 1e-6 else Vector((math.cos(ang), math.sin(ang), 0.0)))
        in_grid.append(row_in)
        out_dirs.append(row_d)

    upper = build_thick_grid_shell(
        "Elena_Boot_Upper_L",
        in_grid,
        thick_fn=lambda r, c, nr, nc: 0.0036 if env.z_levels[r] >= 0.165 else 0.0040,
        out_dir_grid=out_dirs,
        closed_u=True,
        cap_bottom=True,
        cap_top=True,
        col=col,
    )
    upper.data.materials.append(mat_cordura)
    assign_box_uv(upper, meters_per_tile=0.14)
    cu.apply_smooth_by_angle(upper, angle_deg=44.0, weighted_normal=False)
    return upper


def build_toe_cap(col: bpy.types.Collection, env: BootLastEnvelope, mat_leather: bpy.types.Material) -> tuple[bpy.types.Object, list[list[Vector]]]:
    rows, cols = 16, 39
    grid: list[list[Vector]] = []
    dirs: list[list[Vector]] = []
    back_seam: list[tuple[float, Vector]] = []
    for r in range(rows):
        v = r / (rows - 1)
        row_pts, row_d = [], []
        for c in range(cols):
            u = c / (cols - 1)
            ang = 1.5 * math.pi + (u - 0.5) * math.radians(196.0)
            wing = math.cos((u - 0.5) * math.pi) ** 1.08
            z_lo = 0.0320
            z_hi = 0.044 + 0.042 * wing
            z = z_lo + v * (z_hi - z_lo)
            ring = env.upper_outer_ring(z, extra_r=0.0002)
            p = env.sample_ring_at_angle(ring, ang)
            row_pts.append(p)
            d = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0))
            row_d.append(d.normalized() if d.length > 1e-6 else Vector((math.cos(ang), math.sin(ang), 0.0)))
            if r == rows - 1:
                back_seam.append((u, p))
        grid.append(row_pts)
        dirs.append(row_d)

    toe = build_thick_grid_shell(
        "Elena_Boot_ToeCap_L",
        grid,
        thick_fn=lambda r, c, nr, nc: 0.0038 if (0 < r < nr - 1 and 0 < c < nc - 1) else 0.0020,
        out_dir_grid=dirs,
        closed_u=False,
        col=col,
    )
    toe.data.materials.append(mat_leather)
    assign_box_uv(toe, meters_per_tile=0.16)
    # Realistic scuffed dusty toe dome (#595C54 wear accent!)
    set_wear_attribute(toe, lambda p: 0.15 + 0.85 * _smoothstep(-0.08, -0.195, p.y) * (0.45 + 0.55 * _smoothstep(0.082, 0.036, p.z)))
    cu.apply_smooth_by_angle(toe, angle_deg=34.0, weighted_normal=False)

    s1, s2 = [], []
    for u, p in back_seam:
        if u < 0.20 or u > 0.80:
            continue
        out = Vector((p.x - SHAFT_CX, p.y + 0.11, 0.35)).normalized()
        s1.append(p + out * 0.0042 + Vector((0.0, 0.0016, -0.0014)))
        s2.append(p + out * 0.0042 + Vector((0.0, 0.0040, -0.0032)))
    return toe, [s1, s2]


def build_heel_counter(col: bpy.types.Collection, env: BootLastEnvelope, mat_leather: bpy.types.Material) -> tuple[bpy.types.Object, list[list[Vector]]]:
    rows, cols = 14, 45
    grid: list[list[Vector]] = []
    dirs: list[list[Vector]] = []
    upper_seam: list[Vector] = []
    for r in range(rows):
        v = r / (rows - 1)
        row_pts, row_d = [], []
        for c in range(cols):
            u = c / (cols - 1)
            ang = 0.5 * math.pi + (u - 0.5) * math.radians(228.0)
            heel_c = math.cos((u - 0.5) * math.pi) ** 1.28
            z_lo = 0.0320 + 0.0030 * heel_c
            z_hi = 0.050 + 0.052 * heel_c
            z = z_lo + v * (z_hi - z_lo)
            ring = env.upper_outer_ring(z, extra_r=0.0002)
            p = env.sample_ring_at_angle(ring, ang)
            row_pts.append(p)
            d = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0))
            row_d.append(d.normalized() if d.length > 1e-6 else Vector((math.cos(ang), math.sin(ang), 0.0)))
            if r == rows - 1:
                upper_seam.append(p)
        grid.append(row_pts)
        dirs.append(row_d)

    hc = build_thick_grid_shell(
        "Elena_Boot_HeelCounter_L",
        grid,
        thick_fn=lambda r, c, nr, nc: 0.0040 if (0 < r < nr - 1 and 0 < c < nc - 1) else 0.0022,
        out_dir_grid=dirs,
        closed_u=False,
        col=col,
    )
    hc.data.materials.append(mat_leather)
    assign_box_uv(hc, meters_per_tile=0.16)
    set_wear_attribute(hc, lambda p: 0.12 + 0.55 * _smoothstep(0.085, 0.034, p.z))
    cu.apply_smooth_by_angle(hc, angle_deg=34.0, weighted_normal=False)

    s1, s2 = [], []
    for p in upper_seam:
        out = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0)).normalized()
        s1.append(p + out * 0.0044 + Vector((0.0, 0.0, -0.0024)))
        s2.append(p + out * 0.0044 + Vector((0.0, 0.0, -0.0052)))
    return hc, [s1, s2]


def build_eyestays(col: bpy.types.Collection, env: BootLastEnvelope, mat_leather: bpy.types.Material) -> tuple[list[bpy.types.Object], list[dict], list[list[Vector]]]:
    objs = []
    stations: list[dict] = []
    stitches: list[list[Vector]] = []
    z_rows = [0.092 + (0.209 - 0.092) * (i / 18.0) for i in range(19)]
    col_fracs = [0.0, 0.12, 0.34, 0.52, 0.72, 0.90, 1.0]

    for sgn, sname in ((-1.0, "Med"), (1.0, "Lat")):
        grid, dirs = [], []
        outer_stitch: list[Vector] = []
        for ri, z in enumerate(z_rows):
            uz = ri / (len(z_rows) - 1)
            ang_in = 1.5 * math.pi + sgn * math.radians(17.5 + 1.5 * math.sin(uz * math.pi))
            ang_span = math.radians(22.5 - 3.5 * uz)
            ring = env.upper_outer_ring(z, extra_r=0.0005)
            row_pts, row_d = [], []
            for ci, f in enumerate(col_fracs):
                ang = ang_in + sgn * ang_span * f
                p = env.sample_ring_at_angle(ring, ang)
                d = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0)).normalized()
                row_pts.append(p)
                row_d.append(d)
                if ci == 5:
                    outer_stitch.append(p + d * 0.0046)
            grid.append(row_pts)
            dirs.append(row_d)
        es = build_thick_grid_shell(
            f"Elena_Boot_Eyestay_{sname}_L",
            grid,
            thick_fn=lambda r, c, nr, nc: 0.0044 if (0 < r < nr - 1 and 0 < c < nc - 1) else 0.0024,
            out_dir_grid=dirs,
            closed_u=False,
            col=col,
        )
        es.data.materials.append(mat_leather)
        assign_box_uv(es, meters_per_tile=0.14)
        set_wear_attribute(es, lambda p: 0.14 + 0.25 * _smoothstep(0.18, 0.095, p.z))
        cu.apply_smooth_by_angle(es, angle_deg=32.0, weighted_normal=False)
        objs.append(es)
        stitches.append(outer_stitch[1:-1])

    # 8 lace stations: 4 lower eyelets (0..3) + 4 upper speed-lace hooks (4..7)
    station_zs = [
        0.099, 0.114, 0.129, 0.144,   # 4 eyelets
        0.160, 0.176, 0.191, 0.205,   # 4 speed-lace hooks
    ]
    for idx, z in enumerate(station_zs):
        uz = max(0.0, min(1.0, (z - 0.092) / (0.209 - 0.092)))
        ring = env.upper_outer_ring(z, extra_r=0.0049)
        pair: dict = {"index": idx, "z": z, "is_hook": idx >= 4}
        for key, sgn in (("med", -1.0), ("lat", 1.0)):
            ang_in = 1.5 * math.pi + sgn * math.radians(17.5 + 1.5 * math.sin(uz * math.pi))
            ang_mid = ang_in + sgn * math.radians(8.6 - 0.8 * uz)
            p = env.sample_ring_at_angle(ring, ang_mid)
            pa = env.sample_ring_at_angle(ring, ang_mid + 0.04)
            pb = env.sample_ring_at_angle(ring, ang_mid - 0.04)
            t_ring = (pa - pb).normalized()
            n_out = t_ring.cross(Vector((0.0, 0.0, 1.0))).normalized()
            if n_out.dot(Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0))) < 0.0:
                n_out = -n_out
            if z < 0.145:
                n_out = (n_out + Vector((0.0, -0.32, 0.42))).normalized()
            pair[key] = {"pos": p, "normal": n_out}
        stations.append(pair)
    return objs, stations, stitches


def build_tongue(col: bpy.types.Collection, env: BootLastEnvelope, mat_cordura: bpy.types.Material, mat_leather: bpy.types.Material) -> tuple[bpy.types.Object, Callable[[float, float], Vector]]:
    z_rows = [0.090 + (0.217 - 0.090) * (i / 17.0) for i in range(18)]
    cols = 13
    grid, dirs = [], []
    for ri, z in enumerate(z_rows):
        uz = ri / (len(z_rows) - 1)
        ring = env.upper_outer_ring(min(z, SHAFT_TOP_Z), extra_r=0.0002)
        half_ang = math.radians(24.0 + 2.0 * uz)
        row_pts, row_d = [], []
        for ci in range(cols):
            f = (ci / (cols - 1)) * 2.0 - 1.0
            p = env.sample_ring_at_angle(ring, 1.5 * math.pi + f * half_ang)
            p_out = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0)).normalized()
            q = p + p_out * (0.0018 * math.cos(f * math.pi * 0.5))
            q.z = z + (0.0018 * math.cos(f * math.pi * 0.5) if z > 0.210 else 0.0)
            row_pts.append(q)
            row_d.append(p_out)
        grid.append(row_pts)
        dirs.append(row_d)

    tongue = build_thick_grid_shell(
        "Elena_Boot_Tongue_L",
        grid,
        thick_fn=lambda r, c, nr, nc: 0.0052 if r > nr - 3 else 0.0038,
        out_dir_grid=dirs,
        closed_u=False,
        col=col,
    )
    tongue.data.materials.append(mat_cordura)
    assign_box_uv(tongue, meters_per_tile=0.12)
    cu.apply_smooth_by_angle(tongue, angle_deg=48.0, weighted_normal=False)

    # Top matte leather patch sewn flush on tongue crest (zero text)
    pg, pd = [], []
    for z in (0.195, 0.202, 0.209, 0.2145):
        uz = (z - 0.090) / (0.217 - 0.090)
        half_ang = math.radians(24.0 + 2.0 * uz)
        ring = env.upper_outer_ring(min(z, SHAFT_TOP_Z), extra_r=0.0002)
        rp, rd = [], []
        for ci in range(7):
            fp = (ci / 6.0) * 2.0 - 1.0
            a_off = fp * math.radians(12.0)
            ft = a_off / max(1e-4, half_ang)
            p = env.sample_ring_at_angle(ring, 1.5 * math.pi + a_off)
            p_out = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0)).normalized()
            q = p + p_out * (0.0018 * math.cos(ft * math.pi * 0.5) + 0.0050)
            q.z = z + (0.0018 * math.cos(ft * math.pi * 0.5) if z > 0.210 else 0.0)
            rp.append(q)
            rd.append(p_out)
        pg.append(rp)
        pd.append(rd)
    patch = build_thick_grid_shell("Elena_Boot_TonguePatch_L", pg, thick_fn=lambda *a: 0.0018, out_dir_grid=pd, col=col)
    patch.data.materials.append(mat_leather)
    assign_box_uv(patch, meters_per_tile=0.10)
    set_wear_attribute(patch, lambda p: 0.10)
    cu.apply_smooth_by_angle(patch, angle_deg=38.0, weighted_normal=False)
    tongue = cu.join_objects([tongue, patch], "Elena_Boot_Tongue_L")

    def sample_tongue_front(z_val: float, f_lat: float) -> Vector:
        zc = max(0.090, min(0.216, z_val))
        uz = (zc - 0.090) / (0.217 - 0.090)
        ring = env.upper_outer_ring(min(zc, SHAFT_TOP_Z), extra_r=0.0002)
        ang = 1.5 * math.pi + f_lat * math.radians(17.5 + 1.5 * math.sin(uz * math.pi))
        p = env.sample_ring_at_angle(ring, ang)
        p_out = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0)).normalized()
        res = p + p_out * (0.0018 * math.cos(f_lat * math.pi * 0.5) + 0.0046)
        res.z = zc
        return res

    return tongue, sample_tongue_front


def build_ankle_collar(col: bpy.types.Collection, env: BootLastEnvelope, mat_leather: bpy.types.Material) -> tuple[bpy.types.Object, list[list[Vector]]]:
    z_rows = [0.194, 0.199, 0.204, 0.209, 0.2135, COLLAR_TOP_Z]
    cols = 41
    grid, dirs = [], []
    bot_stitch: list[Vector] = []
    for ri, z in enumerate(z_rows):
        uz = ri / (len(z_rows) - 1)
        ring = env.upper_outer_ring(min(z, SHAFT_TOP_Z), extra_r=0.0002)
        row_pts, row_d = [], []
        for ci in range(cols):
            u = ci / (cols - 1)
            ang = 0.5 * math.pi + (u - 0.5) * math.radians(304.0)
            p = env.sample_ring_at_angle(ring, ang)
            out = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0)).normalized()
            back_w = max(0.0, math.sin(ang)) ** 2
            q = p.copy()
            q.z = z - 0.0026 * back_w * (uz ** 0.85)
            row_pts.append(q)
            row_d.append(out)
            if ri == 1:
                bot_stitch.append(q + out * 0.0048)
        grid.append(row_pts)
        dirs.append(row_d)

    collar = build_thick_grid_shell(
        "Elena_Boot_AnkleCollar_L",
        grid,
        thick_fn=lambda r, c, nr, nc: (0.0044 if r == nr - 1 else (0.0038 + 0.0014 * math.sin((r / (nr - 1)) * math.pi))),
        out_dir_grid=dirs,
        closed_u=False,
        col=col,
    )
    collar.data.materials.append(mat_leather)
    assign_box_uv(collar, meters_per_tile=0.14)
    set_wear_attribute(collar, lambda p: 0.10)
    cu.apply_smooth_by_angle(collar, angle_deg=42.0, weighted_normal=False)
    return collar, [bot_stitch]


def build_achilles_and_pull_loop(
    col: bpy.types.Collection,
    env: BootLastEnvelope,
    mat_leather: bpy.types.Material,
    mat_lace: bpy.types.Material,
) -> tuple[bpy.types.Object, bpy.types.Object, list[list[Vector]]]:
    z_rows = [0.098 + (0.200 - 0.098) * (i / 14.0) for i in range(15)]
    col_fracs = [-1.0, -0.80, -0.45, 0.0, 0.45, 0.80, 1.0]
    grid, dirs = [], []
    sl, sr = [], []
    for ri, z in enumerate(z_rows):
        uz = ri / (len(z_rows) - 1)
        ring = env.upper_outer_ring(z, extra_r=0.0002)
        half_ang = math.radians(15.0 - 2.6 * uz)
        row_pts, row_d = [], []
        for ci, f in enumerate(col_fracs):
            p = env.sample_ring_at_angle(ring, 0.5 * math.pi + f * half_ang)
            out = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0)).normalized()
            row_pts.append(p)
            row_d.append(out)
        grid.append(row_pts)
        dirs.append(row_d)
        sl.append(row_pts[1] + row_d[1] * 0.0040)
        sr.append(row_pts[-2] + row_d[-2] * 0.0040)

    ach = build_thick_grid_shell(
        "Elena_Boot_AchillesStrip_L",
        grid,
        thick_fn=lambda r, c, nr, nc: 0.0038 if (0 < r < nr - 1 and 0 < c < nc - 1) else 0.0020,
        out_dir_grid=dirs,
        closed_u=False,
        col=col,
    )
    ach.data.materials.append(mat_leather)
    assign_box_uv(ach, meters_per_tile=0.14)
    set_wear_attribute(ach, lambda p: 0.12)
    cu.apply_smooth_by_angle(ach, angle_deg=32.0, weighted_normal=False)

    # Dynamic rear pull loop anchored cleanly behind actual collar back Y!
    p_back = env.sample_ring_at_angle(env.upper_outer_ring(0.205, extra_r=0.0048), 0.5 * math.pi)
    by = p_back.y
    bx = p_back.x
    ctrl = [
        Vector((bx, by + 0.001, 0.197)),
        Vector((bx, by + 0.006, 0.206)),
        Vector((bx, by + 0.012, 0.217)),
        Vector((bx, by + 0.011, 0.226)),
        Vector((bx, by + 0.005, 0.228)),
        Vector((bx, by + 0.000, 0.221)),
        Vector((bx, by - 0.001, 0.209)),
        Vector((bx, by - 0.001, 0.199)),
    ]
    loop_pts = sample_spline(ctrl, 22)
    arch_c = Vector((bx, by + 0.003, 0.211))
    loop_nrms = [Vector((0.0, p.y - arch_c.y, p.z - arch_c.z)).normalized() for p in loop_pts]
    pull_loop = cu.create_strap_along_points(
        "Elena_Boot_HeelPullLoop_L", loop_pts, loop_nrms, width=0.013, thickness=0.0028, bevel_segments=1, col=col
    )
    pull_loop.data.materials.append(mat_lace)
    assign_box_uv(pull_loop, meters_per_tile=0.08)
    cu.apply_smooth_by_angle(pull_loop, angle_deg=55.0, weighted_normal=False)
    return ach, pull_loop, [sl, sr]


def _create_eyelet_bmesh(bm: bmesh.types.BMesh, pos: Vector, normal: Vector, r_out: float = 0.0038, r_in: float = 0.0019, height: float = 0.0019, segs: int = 12) -> None:
    n = normal.normalized()
    xf = Matrix.Translation(pos + n * 0.0001) @ n.to_track_quat("Z", "X").to_matrix().to_4x4()
    prof = [
        (r_out, -0.0006), (r_out, height * 0.55), (r_out * 0.86 + r_in * 0.14, height),
        (r_in * 0.85 + r_out * 0.15, height), (r_in, height * 0.55), (r_in, -0.0006),
    ]
    rings = [
        [bm.verts.new(xf @ Vector((rad * math.cos(2.0 * math.pi * k / segs), rad * math.sin(2.0 * math.pi * k / segs), z))) for rad, z in prof]
        for k in range(segs)
    ]
    np_len = len(prof)
    for k in range(segs):
        nk = (k + 1) % segs
        for pi in range(np_len):
            npi = (pi + 1) % np_len
            bm.faces.new((rings[k][pi], rings[nk][pi], rings[nk][npi], rings[k][npi]))


def _create_speed_hook_bmesh(bm: bmesh.types.BMesh, pos: Vector, normal: Vector, is_lat: bool) -> None:
    n = normal.normalized()
    up = Vector((0.0, 0.0, 1.0))
    right = up.cross(n).normalized()
    up_o = n.cross(right).normalized()
    xf = Matrix((
        (right.x, up_o.x, n.x, pos.x),
        (right.y, up_o.y, n.y, pos.y),
        (right.z, up_o.z, n.z, pos.z),
        (0.0, 0.0, 0.0, 1.0),
    ))
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=10,
        radius1=0.0038, radius2=0.0036, depth=0.0018,
        matrix=xf @ Matrix.Translation((0.0, 0.0, 0.0007)),
    )
    hs = -1.0 if is_lat else 1.0
    spine = [
        Vector((-hs * 0.0014, 0.0, 0.0012)),
        Vector((hs * 0.0005, 0.0, 0.0040)),
        Vector((hs * 0.0030, 0.0, 0.0054)),
        Vector((hs * 0.0050, 0.0, 0.0044)),
        Vector((hs * 0.0052, 0.0, 0.0022)),
    ]
    hw, ht = 0.0022, 0.0011
    rings = []
    for i, sp in enumerate(spine):
        t = (spine[min(len(spine) - 1, i + 1)] - spine[max(0, i - 1)]).normalized()
        nr = Vector((0.0, 1.0, 0.0)).cross(t).normalized()
        prof = [Vector((0, -hw, 0)) - nr * ht, Vector((0, hw, 0)) - nr * ht, Vector((0, hw, 0)) + nr * ht, Vector((0, -hw, 0)) + nr * ht]
        rings.append([bm.verts.new(xf @ (sp + pv)) for pv in prof])
    for r0, r1 in zip(rings[:-1], rings[1:]):
        for k in range(4):
            nk = (k + 1) % 4
            bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])


def build_eyelets_and_hooks(col: bpy.types.Collection, stations: list[dict], mat_metal: bpy.types.Material) -> bpy.types.Object:
    bm = bmesh.new()
    for st in stations:
        for key in ("med", "lat"):
            if st["is_hook"]:
                _create_speed_hook_bmesh(bm, st[key]["pos"], st[key]["normal"], is_lat=(key == "lat"))
            else:
                _create_eyelet_bmesh(bm, st[key]["pos"], st[key]["normal"])
    _poke_ngon_caps(bm)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("Elena_Boot_Hardware_L")
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new("Elena_Boot_Hardware_L", me)
    col.objects.link(obj)
    obj.data.materials.append(mat_metal)
    assign_box_uv(obj, meters_per_tile=0.05)
    cu.apply_smooth_by_angle(obj, angle_deg=44.0, weighted_normal=False)
    return obj


def _lace_span_points(
    p0: Vector, p1: Vector, z0: float, z1: float,
    sample_tongue: Callable[[float, float], Vector],
    over_bias_m: float = 0.0022, samples: int = 10,
) -> list[Vector]:
    pts = []
    for i in range(samples):
        u = i / (samples - 1)
        pl = p0.lerp(p1, u)
        if i == 0 or i == samples - 1:
            pts.append(pl)
            continue
        f_lat = -1.0 + 2.0 * u if p0.x < p1.x else 1.0 - 2.0 * u
        ts = sample_tongue(z0 * (1.0 - u) + z1 * u, f_lat)
        out_dir = Vector((ts.x - SHAFT_CX, ts.y - SHAFT_CY, 0.0)).normalized()
        pt = ts + out_dir * (0.0036 + over_bias_m * math.sin(u * math.pi))
        pt.z = pl.z
        pts.append(pl.lerp(pt, math.sin(u * math.pi) ** 0.55))
    return pts


def build_laces_and_aglets(
    col: bpy.types.Collection,
    stations: list[dict],
    sample_tongue: Callable[[float, float], Vector],
    mat_lace: bpy.types.Material,
    mat_metal: bpy.types.Material,
) -> tuple[bpy.types.Object, bpy.types.Object]:
    lace_r = 0.00192
    lace_objs: list[bpy.types.Object] = []

    def _entry(st: dict, key: str) -> Vector:
        return st[key]["pos"] + st[key]["normal"] * (0.0036 if st["is_hook"] else 0.0018)

    s0 = stations[0]
    lace_objs.append(build_uv_tube(
        "Elena_Boot_LaceBar_L",
        _lace_span_points(_entry(s0, "med"), _entry(s0, "lat"), s0["z"], s0["z"], sample_tongue, 0.0018),
        radius=lace_r, sides=8, u_scale=1.0, v_scale=28.0, col=col,
    ))
    for i in range(len(stations) - 1):
        sa, sb = stations[i], stations[i + 1]
        oa = 0.0030 if (i % 2 == 0) else 0.0002
        ob = 0.0002 if (i % 2 == 0) else 0.0030
        lace_objs.append(build_uv_tube(
            f"Elena_Boot_LaceXA_{i}_L",
            _lace_span_points(_entry(sa, "med"), _entry(sb, "lat"), sa["z"], sb["z"], sample_tongue, oa),
            radius=lace_r, sides=8, u_scale=1.0, v_scale=28.0, col=col,
        ))
        lace_objs.append(build_uv_tube(
            f"Elena_Boot_LaceXB_{i}_L",
            _lace_span_points(_entry(sa, "lat"), _entry(sb, "med"), sa["z"], sb["z"], sample_tongue, ob),
            radius=lace_r, sides=8, u_scale=1.0, v_scale=28.0, col=col,
        ))

    st = stations[-1]
    t_mid = sample_tongue(st["z"] + 0.001, 0.0)
    out_mid = Vector((t_mid.x - SHAFT_CX, t_mid.y - SHAFT_CY, 0.0)).normalized()
    side_mid = Vector((out_mid.y, -out_mid.x, 0.0)).normalized()
    knot_pos = t_mid + out_mid * 0.0068
    knot_pos.z = st["z"] + 0.0006

    for key in ("med", "lat"):
        pe = _entry(st, key)
        lace_objs.append(build_uv_tube(
            f"Elena_Boot_LaceTop_{key}_L", [pe, pe.lerp(knot_pos, 0.5) + out_mid * 0.0018, knot_pos],
            radius=lace_r, sides=8, u_scale=1.0, v_scale=28.0, col=col,
        ))

    for oz in (-0.0010, 0.0012):
        k_pts = [
            knot_pos
            + side_mid * (math.cos(2.0 * math.pi * k / 12.0) * 0.0038)
            + out_mid * (math.sin(2.0 * math.pi * k / 12.0) * 0.0032)
            + Vector((0.0, 0.0, oz + 0.0010 * math.sin(2.0 * math.pi * k / 12.0)))
            for k in range(13)
        ]
        lace_objs.append(build_uv_tube("Elena_Boot_LaceKnot_L", k_pts, radius=0.00195, sides=8, u_scale=1.0, v_scale=28.0, col=col))

    for sgn, lname in ((-1.0, "Med"), (1.0, "Lat")):
        loop_p = [
            knot_pos
            + side_mid * (sgn * (0.003 + 0.023 * math.sin((k / 16.0) * math.pi) ** 0.85))
            + out_mid * (0.0030 + 0.0046 * math.sin((k / 16.0) * math.pi) - 0.004 * (sgn * 0.023 * math.sin((k / 16.0) * math.pi)) ** 2 * 16.0)
            + Vector((0.0, 0.0, 0.0035 * math.sin((k / 16.0) * math.pi * 2.0) - 0.008 * math.sin((k / 16.0) * math.pi) ** 1.4))
            for k in range(17)
        ]
        lace_objs.append(build_uv_tube(f"Elena_Boot_LaceBow_{lname}_L", loop_p, radius=lace_r * 0.94, sides=8, u_scale=1.0, v_scale=28.0, col=col))

    aglet_objs = []
    for sgn, lname in ((-1.0, "Med"), (1.0, "Lat")):
        t_pts = [
            knot_pos
            + side_mid * (sgn * (0.004 + 0.014 * (k / 9.0) + 0.0035 * math.sin((k / 9.0) * math.pi)))
            + out_mid * (0.0056 + 0.0042 * math.sin((k / 9.0) * math.pi))
            + Vector((0.0, 0.0, -0.044 * (k / 9.0) - 0.004 * (k / 9.0) ** 2))
            for k in range(10)
        ]
        lace_objs.append(build_uv_tube(f"Elena_Boot_LaceTail_{lname}_L", t_pts[:-1], radius=lace_r * 0.90, sides=8, u_scale=1.0, v_scale=28.0, col=col))
        ad = (t_pts[-1] - t_pts[-2]).normalized()
        aglet_objs.append(build_uv_tube(
            f"Elena_Boot_Aglet_{lname}_L", [t_pts[-2] - ad * 0.002, t_pts[-1] + ad * 0.002],
            radius=[0.00205, 0.00180], sides=8, u_scale=1.0, v_scale=4.0, col=col,
        ))

    laces = cu.join_objects(lace_objs, "Elena_Boot_Laces_L")
    laces.data.materials.append(mat_lace)
    cu.apply_smooth_by_angle(laces, angle_deg=60.0, weighted_normal=False)

    aglets = cu.join_objects(aglet_objs, "Elena_Boot_Aglets_L")
    aglets.data.materials.append(mat_metal)
    cu.apply_smooth_by_angle(aglets, angle_deg=45.0, weighted_normal=False)
    return laces, aglets


def build_boot_stitches(col: bpy.types.Collection, stitch_paths: list[list[Vector]], mat_stitch: bpy.types.Material) -> bpy.types.Object:
    objs = []
    welt_pts = []
    for i in range(64):
        ang = (2.0 * math.pi * i) / 64
        x, y = footplan_xy(ang, y_min=Y_TOE + 0.001, y_max=Y_HEEL - 0.001, extra_r=0.0042)
        welt_pts.append(Vector((x, y, MIDSOLE_TOP_Z + 0.0002)))
    welt_pts.append(welt_pts[0])

    for i, path in enumerate(stitch_paths + [welt_pts]):
        if len(path) < 2:
            continue
        mp = sum(path, Vector()) / len(path)
        n = Vector((mp.x - SHAFT_CX, mp.y - SHAFT_CY, 0.14)).normalized()
        objs.append(cu.create_stitch_line(f"Elena_Boot_St_{i}_L", path, n, stitch_len=0.0042, gap_len=0.0024, thread_radius=0.00072, col=col))

    merged = cu.join_objects(objs, "Elena_Boot_Stitches_L")
    merged.data.materials.append(mat_stitch)
    assign_box_uv(merged, meters_per_tile=0.08)
    cu.apply_smooth_by_angle(merged, angle_deg=45.0, weighted_normal=False)
    return merged


# ---------------------------------------------------------------------------
# Kneepad Builders (World Space LEFT Side, Polar-Ray Snug vs 02 BVH!)
# Centered cleanly BETWEEN 02's Upper (front Z=0.6318, side 0.6006) &
# Lower (front Z=0.4549, side 0.4829) yellow knee arcs!
# ---------------------------------------------------------------------------

class LegKneePolarField:
    """Exact outward radial envelope raycast against 02's pants + knee panel + yellow arcs."""

    def __init__(self, ref: dict) -> None:
        self.bvh: BVHTree = ref["knee_suit_bvh"]
        self.b_upleg = ref["bones"]["mixamorig:LeftUpLeg"]
        self.b_leg = ref["bones"]["mixamorig:LeftLeg"]
        self.knee_z = self.b_leg["head"].z

    def axis_xy(self, z: float) -> tuple[float, float]:
        if z >= self.knee_z:
            a, b = self.b_leg["head"], self.b_upleg["head"]
            t = max(0.0, min(1.0, (z - a.z) / max(1e-6, b.z - a.z)))
            p = a.lerp(b, t)
        else:
            a, b = self.b_leg["tail"], self.b_leg["head"]
            t = max(0.0, min(1.0, (z - a.z) / max(1e-6, b.z - a.z)))
            p = a.lerp(b, t)
        return p.x, p.y

    def ray_r(self, ang_rad: float, z: float, min_pad: float = 0.0032) -> float:
        """ang_rad: 0 = front (-Y), +pi/2 = lateral (+X), pi = back (+Y), -pi/2 = medial (-X)."""
        cx, cy = self.axis_xy(z)
        dx = math.sin(ang_rad)
        dy = -math.cos(ang_rad)
        origin = Vector((cx + dx * 0.16, cy + dy * 0.16, z))
        hit, _hn, _hi, _hd = self.bvh.ray_cast(origin, Vector((-dx, -dy, 0.0)), 0.18)
        if hit is not None:
            return math.hypot(hit.x - cx, hit.y - cy) + min_pad
        return 0.068 + min_pad

    def point_and_dir(self, ang_rad: float, z: float, r: float) -> tuple[Vector, Vector]:
        cx, cy = self.axis_xy(z)
        dx, dy = math.sin(ang_rad), -math.cos(ang_rad)
        return Vector((cx + dx * r, cy + dy * r, z)), Vector((dx, dy, 0.0))


def _kneepad_cushion_z_bounds(u: float) -> tuple[float, float]:
    """u in [-1, 1] mapping ang in [-72, +72 deg]; cleanly clears BOTH yellow knee arcs!"""
    c = math.cos(u * math.pi * 0.5) ** 0.72
    z_lo = 0.495 - 0.021 * c   # Front 0.474 (+19 mm above lower arc 0.455), sides 0.495 (+12 mm above 0.483)
    z_hi = 0.594 + 0.020 * c   # Front 0.614 (-18 mm below upper arc 0.632), sides 0.594 (-7 mm below 0.601)
    return z_lo, z_hi


def _kneepad_shell_z_bounds(u: float) -> tuple[float, float]:
    """u in [-1, 1] mapping ang in [-52, +52 deg]."""
    c = math.cos(u * math.pi * 0.5) ** 0.80
    z_lo = 0.504 - 0.017 * c   # Front 0.487, sides 0.504
    z_hi = 0.584 + 0.017 * c   # Front 0.601, sides 0.584
    return z_lo, z_hi


def _x_shell_relief(u: float, v: float) -> float:
    """Crisp sculpted X-ribbed AltaFLEX/Crye matte-charcoal hardshell cap thickness profile (m)."""
    r_se = (abs(u) ** 2.8 + abs(v) ** 2.5) ** (1.0 / 2.65)
    ear = 0.0
    for eu, ev in ((-0.78, -0.72), (0.78, -0.72), (-0.78, 0.72), (0.78, 0.72)):
        ear = max(ear, math.exp(-((u - eu) ** 2 + (v - ev) ** 2) / 0.048))

    # Deep recessed inner matte quadrants so X-ribs cast unmistakable crisp studio shadows!
    base_t = 0.0028 + 0.0006 * max(0.0, 1.0 - r_se * 0.85)
    # Crisp raised beveled outer armor frame
    bezel = 0.0032 * math.exp(-((r_se - 0.84) / 0.105) ** 4)
    # Bold sharp-beveled diagonal X-ribs inside inner field
    inside_m = _smoothstep(0.92, 0.74, r_se)
    d1 = abs(u - v * 0.94)
    d2 = abs(u + v * 0.94)
    x_rib = 0.0038 * max(math.exp(-((d1 / 0.135) ** 4)), math.exp(-((d2 / 0.135) ** 4))) * inside_m
    # Crisp subtle central kneeling impact diamond/hex boss
    r_mid = max(abs(u) * 1.15, abs(v) * 0.95) * 0.65 + math.hypot(u * 1.15, v * 0.95) * 0.35
    boss = 0.0016 * _smoothstep(0.36, 0.16, r_mid)
    edge_bevel = 0.45 + 0.55 * _smoothstep(1.01, 0.86, max(abs(u), abs(v)))
    rivet_flat = 0.0020 * ear
    t = (base_t + bezel + x_rib + boss + rivet_flat) * edge_bevel
    return max(0.0024, t)


def build_kneepad_left(
    col: bpy.types.Collection,
    ref: dict,
    mats: dict[str, bpy.types.Material],
) -> tuple[list[bpy.types.Object], dict]:
    field = LegKneePolarField(ref)
    objs: list[bpy.types.Object] = []

    # ------------------------------------------------------------------
    # 1. Padded Ballistic Cordura Backing Cushion (-72..+72 deg)
    # ------------------------------------------------------------------
    c_rows, c_cols = 22, 37
    c_ang_max = math.radians(72.0)
    c_raw_r: list[list[float]] = []
    c_ang_list = [((c / (c_cols - 1)) * 2.0 - 1.0) * c_ang_max for c in range(c_cols)]
    c_z_grid: list[list[float]] = []

    for r in range(c_rows):
        v = r / (c_rows - 1)
        rr, rz = [], []
        for c, ang in enumerate(c_ang_list):
            u = (c / (c_cols - 1)) * 2.0 - 1.0
            zlo, zhi = _kneepad_cushion_z_bounds(u)
            z = zlo + v * (zhi - zlo)
            rr.append(field.ray_r(ang, z, min_pad=0.0042))
            rz.append(z)
        c_raw_r.append(rr)
        c_z_grid.append(rz)

    # Smooth cushion inner bed outward-only so it hugs knee panel cleanly without dips!
    c_sm_r = [_linear_gaussian(row, sigma=1.6, outward_floor=row) for row in c_raw_r]
    for c in range(c_cols):
        col_vals = [c_sm_r[r][c] for r in range(c_rows)]
        col_raw = [c_raw_r[r][c] for r in range(c_rows)]
        col_sm = _linear_gaussian(col_vals, sigma=1.3, outward_floor=col_raw)
        for r in range(c_rows):
            c_sm_r[r][c] = col_sm[r]

    c_in_grid, c_dir_grid = [], []
    for r in range(c_rows):
        rp, rd = [], []
        for c, ang in enumerate(c_ang_list):
            p, d = field.point_and_dir(ang, c_z_grid[r][c], c_sm_r[r][c])
            rp.append(p)
            rd.append(d)
        c_in_grid.append(rp)
        c_dir_grid.append(rd)

    def _cushion_thick(r: int, c: int, nr: int, nc: int) -> float:
        u = (c / (nc - 1)) * 2.0 - 1.0
        v = (r / (nr - 1)) * 2.0 - 1.0
        ed = _smoothstep(1.0, 0.72, max(abs(u), abs(v)))
        quilt = 0.0009 * max(0.0, math.cos(u * math.pi * 3.0)) * _smoothstep(0.95, 0.60, abs(v))
        return 0.0030 + 0.0052 * ed + quilt

    cushion = build_thick_grid_shell(
        "Elena_Kneepad_Cushion_L", c_in_grid, _cushion_thick, out_dir_grid=c_dir_grid, col=col
    )
    cushion.data.materials.append(mats["cushion"])
    assign_box_uv(cushion, meters_per_tile=0.14)
    cu.apply_smooth_by_angle(cushion, angle_deg=44.0, weighted_normal=False)
    objs.append(cushion)

    # Cushion perimeter waxed stitch row
    st_top = [c_in_grid[-2][c] + c_dir_grid[-2][c] * (_cushion_thick(c_rows - 2, c, c_rows, c_cols) + 0.0018) for c in range(2, c_cols - 2)]
    st_bot = [c_in_grid[1][c] + c_dir_grid[1][c] * (_cushion_thick(1, c, c_rows, c_cols) + 0.0018) for c in range(2, c_cols - 2)]
    st_objs = [
        cu.create_stitch_line("Elena_KP_StT_L", st_top, Vector((0, -1, 0.15)).normalized(), stitch_len=0.0048, gap_len=0.0026, thread_radius=0.00078, col=col),
        cu.create_stitch_line("Elena_KP_StB_L", st_bot, Vector((0, -1, -0.15)).normalized(), stitch_len=0.0048, gap_len=0.0026, thread_radius=0.00078, col=col),
    ]
    c_stitch = cu.join_objects(st_objs, "Elena_Kneepad_Stitch_L")
    c_stitch.data.materials.append(mats["stitch"])
    assign_box_uv(c_stitch, meters_per_tile=0.08)
    cu.apply_smooth_by_angle(c_stitch, angle_deg=45.0, weighted_normal=False)
    objs.append(c_stitch)

    # Helper to sample cushion OUTER surface at any (ang, z) within [-72, +72 deg]
    def _sample_cushion_outer(ang_rad: float, z: float) -> tuple[Vector, Vector]:
        u = max(-1.0, min(1.0, ang_rad / c_ang_max))
        cf = (u * 0.5 + 0.5) * (c_cols - 1)
        c0 = min(c_cols - 2, int(math.floor(cf)))
        tc = cf - c0
        zlo, zhi = _kneepad_cushion_z_bounds(u)
        v = max(0.0, min(1.0, (z - zlo) / max(1e-6, zhi - zlo)))
        rf = v * (c_rows - 1)
        r0 = min(c_rows - 2, int(math.floor(rf)))
        tr = rf - r0

        def _corner(ri: int, ci: int) -> Vector:
            t = _cushion_thick(ri, ci, c_rows, c_cols)
            return c_in_grid[ri][ci] + c_dir_grid[ri][ci] * t

        p0 = _corner(r0, c0).lerp(_corner(r0, c0 + 1), tc)
        p1 = _corner(r0 + 1, c0).lerp(_corner(r0 + 1, c0 + 1), tc)
        p = p0.lerp(p1, tr)
        d = Vector((math.sin(ang_rad), -math.cos(ang_rad), 0.0)).normalized()
        return p, d

    # ------------------------------------------------------------------
    # 2. Sculpted X-Ribbed Matte-Charcoal Hardshell Cap (-52..+52 deg)
    # ------------------------------------------------------------------
    s_rows, s_cols = 45, 45
    s_ang_max = math.radians(52.0)
    s_in_grid, s_dir_grid, s_th_grid = [], [], []
    for r in range(s_rows):
        v = (r / (s_rows - 1)) * 2.0 - 1.0
        rp, rd, rt = [], [], []
        for c in range(s_cols):
            u = (c / (s_cols - 1)) * 2.0 - 1.0
            # Graceful rounded-octagonal shell silhouette with subtle corner rivet ears!
            ear_ext = 0.0
            for eu, ev in ((-1.0, -0.78), (1.0, -0.78), (-1.0, 0.78), (1.0, 0.78)):
                ear_ext = max(ear_ext, math.exp(-((u - eu) ** 2 + (v - ev) ** 2) / 0.14))
            edge_pull = 1.0 - 0.14 * (v * v) + 0.07 * ear_ext
            ang = u * s_ang_max * edge_pull
            zlo, zhi = _kneepad_shell_z_bounds(u)
            zm = 0.5 * (zlo + zhi)
            zh = 0.5 * (zhi - zlo) * (1.0 - 0.12 * (u * u) + 0.05 * ear_ext)
            z = zm + v * zh
            p_c, d_c = _sample_cushion_outer(ang, z)
            # Seat shell flush directly ON cushion outer (+0.4 mm to avoid coplanar z-fight)
            rp.append(p_c + d_c * 0.0004)
            rd.append(d_c)
            rt.append(_x_shell_relief(u, v))
        s_in_grid.append(rp)
        s_dir_grid.append(rd)
        s_th_grid.append(rt)

    shell = build_thick_grid_shell(
        "Elena_Kneepad_Shell_L",
        s_in_grid,
        thick_fn=lambda r, c, nr, nc: s_th_grid[r][c],
        out_dir_grid=s_dir_grid,
        col=col,
    )
    shell.data.materials.append(mats["shell"])
    assign_box_uv(shell, meters_per_tile=0.14)
    # Concrete kneeling scuff wear on central boss & X-ribs!
    knee_c = field.axis_xy(0.544)
    set_wear_attribute(
        shell,
        lambda p: 0.10 + 0.85 * math.exp(-((p.z - 0.544) / 0.036) ** 2) * _smoothstep(-0.072, -0.105, p.y - knee_c[1] + (-0.01)),
    )
    cu.apply_smooth_by_angle(shell, angle_deg=38.0, weighted_normal=False)
    objs.append(shell)

    # ------------------------------------------------------------------
    # 3. 4 Corner Gunmetal Dome/Socket Rivets seated flush on Shell Ears!
    # ------------------------------------------------------------------
    riv_bm = bmesh.new()
    rivet_uvs = [(-0.78, -0.72), (0.78, -0.72), (-0.78, 0.72), (0.78, 0.72)]
    rivet_world_pos: list[list[float]] = []
    for ru, rv in rivet_uvs:
        c_idx = int(round((ru * 0.5 + 0.5) * (s_cols - 1)))
        r_idx = int(round((rv * 0.5 + 0.5) * (s_rows - 1)))
        p_surf = s_in_grid[r_idx][c_idx] + s_dir_grid[r_idx][c_idx] * s_th_grid[r_idx][c_idx]
        n = s_dir_grid[r_idx][c_idx].normalized()
        xf = Matrix.Translation(p_surf - n * 0.0005) @ n.to_track_quat("Z", "X").to_matrix().to_4x4()
        # Stepped domed washer + rivet cap (12-gon manifold closed lathe)
        prof = [
            (0.0052, 0.0), (0.0052, 0.0008), (0.0044, 0.0014),
            (0.0042, 0.0024), (0.0028, 0.0030), (0.0014, 0.0026), (0.0014, 0.0018),
        ]
        segs = 12
        rings = [
            [riv_bm.verts.new(xf @ Vector((rad * math.cos(2.0 * math.pi * k / segs), rad * math.sin(2.0 * math.pi * k / segs), zp))) for k in range(segs)]
            for rad, zp in prof
        ]
        for r0, r1 in zip(rings[:-1], rings[1:]):
            for k in range(segs):
                nk = (k + 1) % segs
                riv_bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
        fb = riv_bm.faces.new(list(reversed(rings[0])))
        ft = riv_bm.faces.new(rings[-1])
        bmesh.ops.poke(riv_bm, faces=[fb, ft])
        rivet_world_pos.append([round(x, 5) for x in p_surf])

    bmesh.ops.recalc_face_normals(riv_bm, faces=riv_bm.faces)
    riv_me = bpy.data.meshes.new("Elena_Kneepad_Rivets_L")
    riv_bm.to_mesh(riv_me)
    riv_bm.free()
    rivets = bpy.data.objects.new("Elena_Kneepad_Rivets_L", riv_me)
    col.objects.link(rivets)
    rivets.data.materials.append(mats["gunmetal"])
    assign_box_uv(rivets, meters_per_tile=0.05)
    cu.apply_smooth_by_angle(rivets, angle_deg=42.0, weighted_normal=False)
    objs.append(rivets)

    # ------------------------------------------------------------------
    # 4. Twin Parallel Horizontal Olive-Drab Rear Retention Straps +
    #    4 Wing D-Loop Keepers (strictly clear of yellow arcs & knee fold!)
    #    Upper Z=[0.562, 0.584], Lower Z=[0.506, 0.528]
    # ------------------------------------------------------------------
    strap_specs = [
        ("Upper", 0.562, 0.584),
        ("Lower", 0.506, 0.528),
    ]
    strap_objs: list[bpy.types.Object] = []
    loop_objs: list[bpy.types.Object] = []
    strap_z_audit: dict[str, list[float]] = {}

    for sname, z_lo, z_hi in strap_specs:
        z_mid = 0.5 * (z_lo + z_hi)
        strap_z_audit[sname] = [z_lo, z_hi]
        n_seg = 56
        n_v = 5
        angs = [math.radians(66.0) + (i / (n_seg - 1)) * math.radians(228.0) for i in range(n_seg)]
        raw_grid_r: list[list[float]] = []
        z_vals = [z_lo + (r / (n_v - 1)) * (z_hi - z_lo) for r in range(n_v)]

        for zv in z_vals:
            row_r = []
            for ang in angs:
                row_r.append(field.ray_r(ang, zv, min_pad=0.0034))
            raw_grid_r.append(row_r)
        sm_grid_r = [_linear_gaussian(row, sigma=1.8, outward_floor=row) for row in raw_grid_r]

        in_g, d_g = [], []
        for ri, zv in enumerate(z_vals):
            rp, rd = [], []
            for ci, ang in enumerate(angs):
                p, d = field.point_and_dir(ang, zv, sm_grid_r[ri][ci])
                rp.append(p)
                rd.append(d)
            in_g.append(rp)
            d_g.append(rd)

        st_obj = build_thick_grid_shell(
            f"Elena_Kneepad_Strap_{sname}_L",
            in_g,
            thick_fn=lambda r, c, nr, nc: 0.0034 if (0 < r < nr - 1) else 0.0026,
            out_dir_grid=d_g,
            col=col,
        )
        strap_objs.append(st_obj)

        # Low-profile flat stitched rear Velcro fold tab centered on back (matching refs/back.jpg!)
        tab_c0 = n_seg // 2 - 4
        tab_c1 = n_seg // 2 + 5
        tab_in, tab_d = [], []
        for ri in range(n_v):
            rp, rd = [], []
            for ci in range(tab_c0, tab_c1):
                rp.append(in_g[ri][ci] + d_g[ri][ci] * 0.0035)
                rd.append(d_g[ri][ci])
            tab_in.append(rp)
            tab_d.append(rd)
        tab_obj = build_thick_grid_shell(
            f"Elena_Kneepad_StrapTab_{sname}_L", tab_in, thick_fn=lambda *a: 0.0018, out_dir_grid=tab_d, col=col
        )
        strap_objs.append(tab_obj)

        # 2 gunmetal rectangular strap anchor loops mounted cleanly at cushion wings (+66 & -66 deg)!
        for w_ang, wname in ((math.radians(67.0), "Lat"), (math.radians(-67.0), "Med")):
            p_c, d_c = _sample_cushion_outer(w_ang, z_mid)
            tang = Vector((math.cos(w_ang), math.sin(w_ang), 0.0)).normalized()
            xf = Matrix((
                (tang.x, 0.0, d_c.x, p_c.x + d_c.x * 0.0012),
                (tang.y, 0.0, d_c.y, p_c.y + d_c.y * 0.0012),
                (0.0, 1.0, 0.0, z_mid),
                (0.0, 0.0, 0.0, 1.0),
            ))
            # Rectangular frame loop spanning strap height (22 mm + 6 mm frame!)
            bm_l = bmesh.new()
            hw_y = 0.0135
            hw_x = 0.0046
            bt = 0.0018
            for ox, oy, sx, sy, sz in [
                (-hw_x, 0.0, bt, hw_y * 2.0, bt * 1.4),
                (hw_x, 0.0, bt, hw_y * 2.0, bt * 1.4),
                (0.0, hw_y, hw_x * 2.0 + bt, bt, bt * 1.4),
                (0.0, -hw_y, hw_x * 2.0 + bt, bt, bt * 1.4),
            ]:
                bmesh.ops.create_cube(
                    bm_l, size=1.0,
                    matrix=xf @ Matrix.Translation((ox, oy, 0.0012)) @ Matrix.Diagonal((sx, sy, sz, 1.0)),
                )
            bmesh.ops.recalc_face_normals(bm_l, faces=bm_l.faces)
            lm = bpy.data.meshes.new(f"Elena_KP_Loop_{sname}_{wname}_L")
            bm_l.to_mesh(lm)
            bm_l.free()
            lo = bpy.data.objects.new(f"Elena_KP_Loop_{sname}_{wname}_L", lm)
            col.objects.link(lo)
            loop_objs.append(lo)

    straps = cu.join_objects(strap_objs, "Elena_Kneepad_Straps_L")
    straps.data.materials.append(mats["strap"])
    assign_box_uv(straps, meters_per_tile=0.10)
    cu.apply_smooth_by_angle(straps, angle_deg=44.0, weighted_normal=False)
    objs.append(straps)

    loops = cu.join_objects(loop_objs, "Elena_Kneepad_StrapLoops_L")
    loops.data.materials.append(mats["gunmetal"])
    assign_box_uv(loops, meters_per_tile=0.06)
    cu.apply_smooth_by_angle(loops, angle_deg=35.0, weighted_normal=False)
    objs.append(loops)

    # Measure clearance vs Part 02 yellow knee arcs!
    yu_min_z = min(p.z for p in ref["yellow_upper_l_pts"])
    yl_max_z = max(p.z for p in ref["yellow_lower_l_pts"])
    yu_front_z = min(p.z for p in ref["yellow_upper_l_pts"] if p.y < -0.07)
    yl_front_z = max(p.z for p in ref["yellow_lower_l_pts"] if p.y < -0.04)
    cush_front_zs = [p.z for p in (cushion.matrix_world @ v.co for v in cushion.data.vertices) if p.y < -0.045 and abs(p.x - field.axis_xy(p.z)[0]) < 0.03]
    kp_meta = {
        "cushion_front_z_span_m": [round(min(cush_front_zs), 5), round(max(cush_front_zs), 5)],
        "yellow_upper_front_min_z_m": round(yu_front_z, 5),
        "yellow_lower_front_max_z_m": round(yl_front_z, 5),
        "front_gap_to_upper_arc_mm": round((yu_front_z - max(cush_front_zs)) * 1000.0, 2),
        "front_gap_to_lower_arc_mm": round((min(cush_front_zs) - yl_front_z) * 1000.0, 2),
        "upper_strap_gap_below_yellow_arc_mm": round((yu_min_z - strap_z_audit["Upper"][1]) * 1000.0, 2),
        "lower_strap_gap_above_yellow_arc_mm": round((strap_z_audit["Lower"][0] - yl_max_z) * 1000.0, 2),
        "strap_z_bands_m": strap_z_audit,
        "rivets_left_m": rivet_world_pos,
    }
    return objs, kp_meta


# ---------------------------------------------------------------------------
# Weighting, Exact L->R Mirror, Hygiene & Strict BVH Auditing
# ---------------------------------------------------------------------------

def assign_boot_weights_left(obj: bpy.types.Object, m_boot_inv: Matrix, toe_split_y: float) -> None:
    """Strict 1.0 rigid Foot/ToeBase split on sole/midsole/toecap/heel/vamp (Z<=0.135);
    smooth Foot->Leg transition strictly above ankle (Z=0.135..0.216) for 8-in cuff bend.
    """
    me = obj.data
    vg_foot = obj.vertex_groups.get("mixamorig:LeftFoot") or obj.vertex_groups.new(name="mixamorig:LeftFoot")
    vg_toe = obj.vertex_groups.get("mixamorig:LeftToeBase") or obj.vertex_groups.new(name="mixamorig:LeftToeBase")
    vg_leg = obj.vertex_groups.get("mixamorig:LeftLeg") or obj.vertex_groups.new(name="mixamorig:LeftLeg")

    is_rigid_lower = any(k in obj.name for k in ("Outsole", "Midsole", "ToeCap", "HeelCounter"))
    for v in me.vertices:
        wp = obj.matrix_world @ v.co
        lp = m_boot_inv @ wp
        if lp.y < toe_split_y and lp.z <= 0.105:
            vg_toe.add([v.index], 1.0, "REPLACE")
        elif is_rigid_lower or lp.z <= 0.135:
            vg_foot.add([v.index], 1.0, "REPLACE")
        else:
            w_leg = 0.80 * _smoothstep(0.135, 0.214, lp.z)
            w_foot = 1.0 - w_leg
            if w_foot > 1e-4:
                vg_foot.add([v.index], w_foot, "REPLACE")
            if w_leg > 1e-4:
                vg_leg.add([v.index], w_leg, "REPLACE")


def assign_kneepad_weights_left(obj: bpy.types.Object, knee_z: float) -> None:
    """Smooth anatomical Leg/UpLeg blend around Knee_z=0.5547 m (stiffer on rigid shell/rivets)."""
    me = obj.data
    vg_leg = obj.vertex_groups.get("mixamorig:LeftLeg") or obj.vertex_groups.new(name="mixamorig:LeftLeg")
    vg_up = obj.vertex_groups.get("mixamorig:LeftUpLeg") or obj.vertex_groups.new(name="mixamorig:LeftUpLeg")
    is_shell = ("Shell" in obj.name) or ("Rivets" in obj.name)
    for v in me.vertices:
        wp = obj.matrix_world @ v.co
        if is_shell:
            w_up = 0.30 * _smoothstep(knee_z - 0.015, knee_z + 0.055, wp.z)
        else:
            w_up = _smoothstep(knee_z - 0.068, knee_z + 0.068, wp.z)
        w_leg = 1.0 - w_up
        if w_leg > 1e-4:
            vg_leg.add([v.index], w_leg, "REPLACE")
        if w_up > 1e-4:
            vg_up.add([v.index], w_up, "REPLACE")


def mirror_object_to_right(src: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    new_name = src.name[:-2] + "_R" if src.name.endswith("_L") else src.name + "_R"
    dst_me = src.data.copy()
    dst_me.name = new_name
    dst = bpy.data.objects.new(new_name, dst_me)
    col.objects.link(dst)
    dst.matrix_world = Matrix.Identity(4)

    bm = bmesh.new()
    bm.from_mesh(dst_me)
    for v in bm.verts:
        v.co.x = -v.co.x
    bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(dst_me)
    bm.free()
    dst_me.update()

    # Copy vertex groups swapping Left <-> Right cleanly!
    dst.vertex_groups.clear()
    idx_map: dict[int, bpy.types.VertexGroup] = {}
    for vg in src.vertex_groups:
        rn = vg.name.replace("Left", "Right") if "Left" in vg.name else vg.name.replace("Right", "Left")
        idx_map[vg.index] = dst.vertex_groups.new(name=rn)
    for v in src.data.vertices:
        for g in v.groups:
            if g.weight > 0.0:
                idx_map[g.group].add([v.index], float(g.weight), "REPLACE")

    ang = 26.0 if "Outsole" in new_name else 42.0
    cu.apply_smooth_by_angle(dst, angle_deg=ang, weighted_normal=False)
    return dst


def verify_mirror_symmetry(obj_l: bpy.types.Object, obj_r: bpy.types.Object) -> float:
    from mathutils.kdtree import KDTree
    v_r = [obj_r.matrix_world @ v.co for v in obj_r.data.vertices]
    kd = KDTree(len(v_r))
    for i, p in enumerate(v_r):
        kd.insert(p, i)
    kd.balance()
    max_err = 0.0
    for v in obj_l.data.vertices:
        p = obj_l.matrix_world @ v.co
        _co, _idx, d = kd.find(Vector((-p.x, p.y, p.z)))
        if d > max_err:
            max_err = d
    return max_err * 1000.0


def push_out_bvh_clearances(objs: list[bpy.types.Object], bvh: BVHTree, target_clr_m: float = 0.0012, min_z: float = 0.0) -> int:
    """Safety micro-relief push if any stray vertex/face sample dips near a reference BVH."""
    pushed = 0
    for o in objs:
        if any(k in o.name for k in ("Outsole", "Midsole")):
            continue
        bm = bmesh.new()
        bm.from_mesh(o.data)
        changed = False
        for v in bm.verts:
            if v.co.z < min_z:
                continue
            loc, nrm, _idx, dist = bvh.find_nearest(v.co)
            if loc is None:
                continue
            delta = v.co - loc
            signed = delta.dot(nrm)
            if signed < target_clr_m and dist < 0.014 and abs(nrm.z) < 0.72:
                v.co += nrm * (target_clr_m - signed)
                changed = True
                pushed += 1
        if changed:
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm.to_mesh(o.data)
            o.data.update()
        bm.free()
    return pushed


def bvh_penetration_audit(objs: list[bpy.types.Object], bvh: BVHTree, label: str, z_min: float = 0.030) -> dict:
    """Strict vertex AND 5x5 face barycentric interior penetration audit!"""
    pen_verts: dict[str, int] = {}
    pen_5x5: dict[str, int] = {}
    min_vert_mm = 999.0
    min_face_mm = 999.0

    overlap_pairs: dict[str, int] = {}
    bary_5x5 = [(i / 4.0, j / 4.0) for i in range(5) for j in range(5) if (i + j) <= 4]

    for o in objs:
        if any(k in o.name for k in ("Outsole", "Midsole")):
            continue
        pv, pf = 0, 0
        vs = [o.matrix_world @ v.co for v in o.data.vertices]
        ps = [tuple(p.vertices) for p in o.data.polygons]
        obj_bvh = BVHTree.FromPolygons(vs, ps)
        ov = obj_bvh.overlap(bvh)
        if ov:
            overlap_pairs[o.name] = len(ov)
        for p in vs:
            if p.z < z_min:
                continue
            loc, nrm, _idx, dist = bvh.find_nearest(p)
            if loc is None or dist > 0.040:
                continue
            signed = (p - loc).dot(nrm) * 1000.0
            if signed < min_vert_mm:
                min_vert_mm = signed
            if signed < -0.05:
                pv += 1
        for poly in o.data.polygons:
            idxs = poly.vertices
            if len(idxs) < 3:
                continue
            p0 = vs[idxs[0]]
            for k in range(1, len(idxs) - 1):
                p1, p2 = vs[idxs[k]], vs[idxs[k + 1]]
                if max(p0.z, p1.z, p2.z) < z_min:
                    continue
                for u, w in bary_5x5:
                    sp = p0 * (1.0 - u - w) + p1 * u + p2 * w
                    loc, nrm, _idx, dist = bvh.find_nearest(sp)
                    if loc is None or dist > 0.040:
                        continue
                    signed = (sp - loc).dot(nrm) * 1000.0
                    if signed < min_face_mm:
                        min_face_mm = signed
                        worst_5x5 = {"obj": o.name, "sp": [round(c, 4) for c in sp], "loc": [round(c, 4) for c in loc], "nrm": [round(c, 3) for c in nrm], "signed_mm": round(signed, 3)}
                    if signed < -0.05:
                        pf += 1
        if pv > 0:
            pen_verts[o.name] = pv
        if pf > 0:
            pen_5x5[o.name] = pf

    return {
        "target": label,
        "pen_verts_by_obj": pen_verts,
        "pen_5x5_by_obj": pen_5x5,
        "overlap_pairs_by_obj": overlap_pairs,
        "total_overlap_pairs": sum(overlap_pairs.values()),
        "total_pen_verts": sum(pen_verts.values()),
        "total_pen_5x5": sum(pen_5x5.values()),
        "min_vert_clr_mm": round(min_vert_mm, 3),
        "min_5x5_face_clr_mm": round(min_face_mm, 3),
        "worst_5x5_sample": locals().get("worst_5x5"),
    }


def weight_audit(objs: list[bpy.types.Object], all_deform_names: set[str]) -> dict:
    unweighted, over4, bad_sum, world_bad_lr = 0, 0, 0, []
    for o in objs:
        vg_names = {vg.index: vg.name for vg in o.vertex_groups}
        for v in o.data.vertices:
            wp = o.matrix_world @ v.co
            ws = [(vg_names[g.group], g.weight) for g in v.groups if g.weight > 1e-6]
            if not ws:
                unweighted += 1
                continue
            if len(ws) > 4:
                over4 += 1
            s = sum(w for _, w in ws)
            if abs(s - 1.0) > 1e-3:
                bad_sum += 1
            for gn, gw in ws:
                if gw > 0.05:
                    if gn.startswith("mixamorig:Left") and wp.x < -MIDLINE_HYSTERESIS_M:
                        world_bad_lr.append((o.name, v.index, gn, round(wp.x, 4)))
                    elif gn.startswith("mixamorig:Right") and wp.x > MIDLINE_HYSTERESIS_M:
                        world_bad_lr.append((o.name, v.index, gn, round(wp.x, 4)))
    return {
        "unweighted": unweighted,
        "over4": over4,
        "bad_sum": bad_sum,
        "world_bad_lr": world_bad_lr[:20],
        "world_bad_lr_count": len(world_bad_lr),
    }


def flat_sole_audit(outsole_l: bpy.types.Object, m_boot_inv: Matrix) -> dict:
    vs_l = [m_boot_inv @ (outsole_l.matrix_world @ v.co) for v in outsole_l.data.vertices]
    ff_z = [p.z for p in vs_l if p.y <= -0.052]
    hl_z = [p.z for p in vs_l if p.y >= 0.004]
    all_z = [p.z for p in vs_l]
    return {
        "min_z_m": round(min(all_z), 6),
        "forefoot_min_z_m": round(min(ff_z), 6),
        "heel_min_z_m": round(min(hl_z), 6),
        "heel_to_toe_drop_mm": round((min(hl_z) - min(ff_z)) * 1000.0, 4),
        "dead_flat_pass": abs(min(all_z)) < 1e-5 and abs(min(hl_z) - min(ff_z)) < 1e-5,
    }


def topology_and_hygiene_audit(objs: list[bpy.types.Object]) -> dict:
    bad_data, scale_bad, unused_slots = [], [], []
    tot_v = tot_p = tot_nm = tot_za = tot_lv = tot_ng = 0
    mesh_stats = {}
    for o in objs:
        if o.data.name != o.name:
            bad_data.append((o.name, o.data.name))
        if any(abs(s - 1.0) > 1e-5 for s in o.scale):
            scale_bad.append(o.name)
        used = {p.material_index for p in o.data.polygons}
        for i in range(len(o.material_slots)):
            if i not in used:
                unused_slots.append((o.name, i))
        bm = bmesh.new()
        bm.from_mesh(o.data)
        nm = sum(1 for e in bm.edges if not e.is_manifold)
        za = sum(1 for f in bm.faces if f.calc_area() <= 1e-9)
        lv = sum(1 for v in bm.verts if not v.link_edges)
        ng = sum(1 for f in bm.faces if len(f.verts) > 4)
        bm.free()
        tot_v += len(o.data.vertices)
        tot_p += len(o.data.polygons)
        tot_nm += nm
        tot_za += za
        tot_lv += lv
        tot_ng += ng
        mesh_stats[o.name] = {
            "verts": len(o.data.vertices),
            "polys": len(o.data.polygons),
            "nm": nm, "za": za, "lv": lv, "ngons": ng,
        }
    return {
        "mesh_count": len(objs),
        "total_verts": tot_v,
        "total_polys": tot_p,
        "total_nm": tot_nm,
        "total_za": tot_za,
        "total_lv": tot_lv,
        "total_ngons": tot_ng,
        "bad_data_names": bad_data,
        "scale_bad": scale_bad,
        "unused_material_slots": unused_slots,
        "meshes": mesh_stats,
    }


def materials_pbr_audit() -> dict:
    issues = []
    unpacked = [img.name for img in bpy.data.images if img.source == "FILE" and not img.packed_file]
    mats = []
    for m in bpy.data.materials:
        if not m.use_nodes:
            continue
        bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        sh = float(bsdf.inputs["Sheen Weight"].default_value) if "Sheen Weight" in bsdf.inputs else 0.0
        rg = float(bsdf.inputs["Roughness"].default_value)
        cr = float(bsdf.inputs["Coat Roughness"].default_value) if "Coat Roughness" in bsdf.inputs else 0.5
        if sh > 1e-5:
            issues.append(f"{m.name}: sheen={sh}")
        if rg < MIN_ROUGH and not bsdf.inputs["Roughness"].is_linked:
            issues.append(f"{m.name}: rough={rg}")
        if cr < MIN_ROUGH and not bsdf.inputs["Coat Roughness"].is_linked:
            issues.append(f"{m.name}: coat_rough={cr}")
        mats.append(m.name)
    return {"materials": sorted(mats), "mat_issues": issues, "unpacked_images": unpacked}


def main() -> None:
    print("[06_kneepads_boots] Loading 00_base_body & 02_cbrn_suit envelopes...")
    ref = load_reference_data()
    m_boot_l: Matrix = ref["m_boot_l"]
    m_boot_l_inv: Matrix = ref["m_boot_l_inv"]
    toe_split_y: float = ref["toe_split_y_local"]
    knee_z: float = ref["bones"]["mixamorig:LeftLeg"]["head"].z

    # Clean empty scene containing ONLY PART_KNEEPADS_BOOTS!
    cu.reset_scene()
    col = cu.ensure_collection(COLLECTION_NAME)
    mats = create_materials()

    # 1. Build LEFT Combat Boot (in local boot frame, then bake M_boot_l into mesh vertices!)
    env = BootLastEnvelope(ref)
    outsole_l = build_outsole(col, mats["rubber"])
    midsole_l = build_midsole(col, mats["rubber"])
    upper_l = build_upper_main(col, env, mats["cordura"])
    toecap_l, s_toe = build_toe_cap(col, env, mats["leather"])
    heel_l, s_heel = build_heel_counter(col, env, mats["leather"])
    eyestays_l, stations, s_eye = build_eyestays(col, env, mats["leather"])
    tongue_l, sample_tongue = build_tongue(col, env, mats["cordura"], mats["leather"])
    collar_l, s_col = build_ankle_collar(col, env, mats["leather"])
    ach_l, pull_l, s_ach = build_achilles_and_pull_loop(col, env, mats["leather"], mats["lace"])
    hw_l = build_eyelets_and_hooks(col, stations, mats["gunmetal"])
    laces_l, aglets_l = build_laces_and_aglets(col, stations, sample_tongue, mats["lace"], mats["gunmetal"])
    stitches_l = build_boot_stitches(col, s_toe + s_heel + s_eye + s_col + s_ach, mats["stitch"])

    boot_left = [
        outsole_l, midsole_l, upper_l, toecap_l, heel_l,
        *eyestays_l, tongue_l, collar_l, ach_l, pull_l,
        hw_l, laces_l, aglets_l, stitches_l,
    ]
    for o in boot_left:
        # Bake boot local -> world directly into mesh vertices so scale=1, rot=0, loc=0!
        o.data.transform(m_boot_l)
        o.data.update()
        o.matrix_world = Matrix.Identity(4)
        cu.sanitize_mesh(o, merge_dist=1e-6, apply_scale=True, remove_unused_materials=True, purge_orphans=False)
        bm_ng = bmesh.new()
        bm_ng.from_mesh(o.data)
        _poke_ngon_caps(bm_ng)
        bm_ng.to_mesh(o.data)
        bm_ng.free()
        o.data.update()
        o.data.name = o.name
        assign_boot_weights_left(o, m_boot_l_inv, toe_split_y)

    # 2. Build LEFT Kneepad (already in world space!)
    kp_left, kp_meta = build_kneepad_left(col, ref, mats)
    for o in kp_left:
        cu.sanitize_mesh(o, merge_dist=1e-7, apply_scale=True, remove_unused_materials=True, purge_orphans=False)
        bm_ng = bmesh.new()
        bm_ng.from_mesh(o.data)
        _poke_ngon_caps(bm_ng)
        bm_ng.to_mesh(o.data)
        bm_ng.free()
        o.data.update()
        o.data.name = o.name
        assign_kneepad_weights_left(o, knee_z)

    # Safety BVH relief check (in case any stitch/panel edge dipped <= 0.1 mm!)
    pushed_base = push_out_bvh_clearances(boot_left + kp_left, ref["base_bvh"], target_clr_m=0.0018, min_z=0.036)
    pushed_suit = push_out_bvh_clearances(boot_left + kp_left, ref["suit_bvh"], target_clr_m=0.0022, min_z=0.168)
    print(f"[06_kneepads_boots] Safety BVH micro-pushes: vs_base={pushed_base}, vs_suit={pushed_suit}")

    # Re-ensure zero floor drift on outsole after sanitize
    outsole_min_z = min((outsole_l.matrix_world @ v.co).z for v in outsole_l.data.vertices)
    if abs(outsole_min_z) > 1e-6:
        for v in outsole_l.data.vertices:
            v.co.z -= outsole_min_z
        outsole_l.data.update()

    # Re-run exact clean naming on Left objects
    left_all = boot_left + kp_left
    for o in left_all:
        o.data.name = o.name

    # 3. Exact Mirror L -> R (0.000000 mm symmetry!)
    right_all = [mirror_object_to_right(o, col) for o in left_all]
    max_mirror_err_mm = max(verify_mirror_symmetry(ol, or_) for ol, or_ in zip(left_all, right_all))
    all_objs = left_all + right_all

    # Purge unused orphan data blocks cleanly
    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass

    # Save blend file
    OUT_BLEND.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    print(f"[06_kneepads_boots] Saved {OUT_BLEND} ({len(all_objs)} meshes)")

    # Audits
    topo = topology_and_hygiene_audit(all_objs)
    mat_audit = materials_pbr_audit()
    sole_audit = flat_sole_audit(outsole_l, m_boot_l_inv)
    w_audit = weight_audit(all_objs, ref["all_deform_names"])
    bvh_base = bvh_penetration_audit(left_all, ref["base_bvh"], "00_base_body", z_min=0.030)
    bvh_suit = bvh_penetration_audit(left_all, ref["suit_bvh"], "02_cbrn_suit_jacket_pants", z_min=0.165)

    all_passed = (
        max_mirror_err_mm < 1e-3
        and sole_audit["dead_flat_pass"]
        and topo["total_nm"] == 0
        and topo["total_za"] == 0
        and topo["total_lv"] == 0
        and topo["total_ngons"] == 0
        and not topo["bad_data_names"]
        and not topo["scale_bad"]
        and not topo["unused_material_slots"]
        and not mat_audit["mat_issues"]
        and not mat_audit["unpacked_images"]
        and w_audit["unweighted"] == 0
        and w_audit["over4"] == 0
        and w_audit["bad_sum"] == 0
        and w_audit["world_bad_lr_count"] == 0
        and bvh_base["total_pen_verts"] == 0
        and bvh_base["total_pen_5x5"] == 0
        and bvh_suit["total_pen_verts"] == 0
        and bvh_suit["total_pen_5x5"] == 0
    )

    meta = {
        "part": "06_kneepads_boots",
        "collection": COLLECTION_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "boot_frame": {
            "ankle_world_l_m": [round(x, 5) for x in m_boot_l.translation],
            "yaw_deg_l": round(ref["yaw_deg_l"], 4),
            "toe_split_y_local_m": round(toe_split_y, 5),
            "shaft_top_z_m": SHAFT_TOP_Z,
            "collar_top_z_m": COLLAR_TOP_Z,
            "lace_stations": len(stations),
            "eyelets_per_boot": sum(1 for s in stations if not s["is_hook"]) * 2,
            "speed_hooks_per_boot": sum(1 for s in stations if s["is_hook"]) * 2,
        },
        "kneepad_arc_clearance": kp_meta,
        "flat_sole_audit": sole_audit,
        "mirror_symmetry_max_err_mm": round(max_mirror_err_mm, 6),
        "bvh_vs_00_base_body": bvh_base,
        "bvh_vs_02_cbrn_suit": bvh_suit,
        "weight_audit": w_audit,
        "materials_audit": mat_audit,
        "topology": {k: v for k, v in topo.items() if k != "meshes"},
        "all_passed": all_passed,
        "meshes": topo["meshes"],
    }
    OUT_META.write_text(json.dumps(meta, indent=2))
    OUT_QA.write_text(json.dumps({
        "all_passed": all_passed,
        "mirror_err_mm": meta["mirror_symmetry_max_err_mm"],
        "flat_sole": sole_audit,
        "pen_00_verts": bvh_base["total_pen_verts"],
        "pen_00_5x5": bvh_base["total_pen_5x5"],
        "pen_02_verts": bvh_suit["total_pen_verts"],
        "pen_02_5x5": bvh_suit["total_pen_5x5"],
        "world_bad_lr": w_audit["world_bad_lr_count"],
        "nm": topo["total_nm"], "za": topo["total_za"], "lv": topo["total_lv"], "ngons": topo["total_ngons"],
        "unpacked": mat_audit["unpacked_images"], "mat_issues": mat_audit["mat_issues"],
    }, indent=2))
    print(json.dumps({
        "all_passed": all_passed,
        "meshes": topo["mesh_count"], "verts": topo["total_verts"], "polys": topo["total_polys"],
        "nm": topo["total_nm"], "za": topo["total_za"], "lv": topo["total_lv"], "ngons": topo["total_ngons"],
        "mirror_mm": meta["mirror_symmetry_max_err_mm"],
        "sole": sole_audit,
        "kp_arcs": kp_meta,
        "bvh_00": (bvh_base["total_pen_verts"], bvh_base["total_pen_5x5"], bvh_base["min_vert_clr_mm"], bvh_base["min_5x5_face_clr_mm"]),
        "bvh_02": (bvh_suit["total_pen_verts"], bvh_suit["total_pen_5x5"], bvh_suit["min_vert_clr_mm"], bvh_suit["min_5x5_face_clr_mm"]),
        "w_bad_lr": w_audit["world_bad_lr_count"],
    }, indent=2))


if __name__ == "__main__":
    main()
