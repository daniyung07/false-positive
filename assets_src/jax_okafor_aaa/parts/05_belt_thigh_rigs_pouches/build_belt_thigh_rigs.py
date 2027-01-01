"""Build Part 05 — Heavy Matte-Charcoal Waist Duty Belt & Asymmetric Drop-Leg Thigh Rigs
for #05 Jax 'Rhino' Okafor (1.95 m helmeted / 1.925 m bare, weaponless horizontal T-pose).

Blender 5.3.1 coordinates:
  -Y = FORWARD, +Y = BACK, +Z = UP, +X = Character LEFT, -X = Character RIGHT.

Strict 4/4-view asymmetry contract (qa/README.md §3):
  - Waist duty belt (Z ~= 1.012-1.066 m): conformal over 02 waistband & 7 belt loops,
    thick padded Cordura liner + 2" herringbone webbing + 8 keepers + dead-center
    matte-black quick-release tactical buckle (X = 0.000000).
  - Character LEFT (+X, min_x > 0.0 ONLY):
      1 large boxy muted olive-drab (#474C41 / #3A3D36 family) demolition/utility pouch
      with wrap-over buckled flap, center Fastex buckle, front & rear side MOLLE rows,
      bottom gunmetal drain grommet, curved drop-leg backing panel, belt drop-hanger strap
      w/ quick-release buckle, and twin horizontal charcoal thigh straps w/ front Fastex
      buckles & rear tri-glide keepers.
  - Character RIGHT (-X, max_x < 0.0 ONLY):
      1 slim narrow matte-charcoal (#2A2B2A-#393A3A) vertical breaching/mag carrier
      (ZERO olive pouch on RIGHT!) with open-top rim, recessed polymer mag/charge insert,
      over-the-top retention strap & Fastex buckle, compact front/rear webbing ribs,
      bottom gunmetal drain grommet, slim backing panel, belt drop-hanger strap w/ buckle,
      and twin horizontal charcoal thigh straps w/ front Fastex buckles & rear keepers.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/jax_okafor_aaa/parts/05_belt_thigh_rigs_pouches/build_belt_thigh_rigs.py
"""

from __future__ import annotations

import json
import math
import os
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
UNIFORM_BLEND = ASSET_DIR / "parts" / "02_camo_bdu_uniform" / "camo_bdu_uniform.blend"
UNIFORM_META = ASSET_DIR / "parts" / "02_camo_bdu_uniform" / "metadata.json"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUT_BLEND = PART_DIR / "belt_thigh_rigs_pouches.blend"
OUT_META = PART_DIR / "metadata.json"

COLLECTION_NAME = "PART_BELT_THIGH_RIGS"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Material Builders (Packed PNG PBR, OpenGL +Y normals, sheen=0, rough>=0.045)
# ---------------------------------------------------------------------------

def _load_image_packed(path: Path, colorspace: str) -> bpy.types.Image:
    if not path.exists():
        raise FileNotFoundError(f"Missing texture PNG: {path}. Run generate_textures.py first.")
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    try:
        img.pack()
    except Exception:
        pass
    return img


def build_pbr_tex_material(
    name: str,
    prefix: str,
    world_tile_m: float,
    metallic: float = 0.0,
    specular_ior: float = 0.36,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.45,
    normal_strength: float = 1.0,
    ao_dark: float = 0.44,
    ao_dist: float = 0.055,
    scalar_rough_default: float = 0.80,
) -> bpy.types.Material:
    mat, nt, bsdf, _ = cu._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1080, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-880, 0)
    inv = 1.0 / max(1e-4, float(world_tile_m))
    mp.inputs["Scale"].default_value = (inv, inv, inv)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    img_alb = _load_image_packed(TEX_DIR / f"{prefix}_albedo.png", "sRGB")
    img_nrm = _load_image_packed(TEX_DIR / f"{prefix}_normal.png", "Non-Color")
    img_rgh = _load_image_packed(TEX_DIR / f"{prefix}_roughness.png", "Non-Color")

    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.image = img_alb
    t_alb.location = (-600, 260)
    nt.links.new(mp.outputs["Vector"], t_alb.inputs["Vector"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = ao_dist
    ao.location = (-560, 480)
    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = ao_dark
    mix_ao.location = (-250, 300)
    nt.links.new(t_alb.outputs["Color"], mix_ao.inputs["A"])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.image = img_rgh
    t_rgh.location = (-600, -40)
    nt.links.new(mp.outputs["Vector"], t_rgh.inputs["Vector"])
    bsdf.inputs["Roughness"].default_value = cu._clamp_rough(scalar_rough_default)
    nt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.image = img_nrm
    t_nrm.location = (-600, -340)
    nt.links.new(mp.outputs["Vector"], t_nrm.inputs["Vector"])
    nrm_node = nt.nodes.new("ShaderNodeNormalMap")
    nrm_node.space = "TANGENT"
    nrm_node.inputs["Strength"].default_value = normal_strength
    nrm_node.location = (-250, -300)
    nt.links.new(t_nrm.outputs["Color"], nrm_node.inputs["Color"])
    nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = float(metallic)
    bsdf.inputs["Specular IOR Level"].default_value = float(specular_ior)
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = float(coat_weight)
    bsdf.inputs["Coat Roughness"].default_value = cu._clamp_coat_rough(coat_roughness)
    return cu.enforce_pbr_invariants(mat)


# ---------------------------------------------------------------------------
# 2. Pure-Quad Manifold Mesh, UV & BVH Conformation Helpers
# ---------------------------------------------------------------------------

def assign_box_uv_meters(obj: bpy.types.Object, uv_scale: float = 1.0) -> None:
    """Assign clean metric triplanar box UVs in world meters so weave scale is exact on every face."""
    me = obj.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    uv_layer = me.uv_layers.active.data
    mw = obj.matrix_world
    nrm_mat = mw.to_3x3().inverted_safe().transposed()
    for poly in me.polygons:
        n = (nrm_mat @ poly.normal).normalized()
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for li in poly.loop_indices:
            p = mw @ me.vertices[me.loops[li].vertex_index].co
            if az >= ax and az >= ay:
                u, v = p.x, p.y
            elif ax >= ay:
                u, v = p.y, p.z
            else:
                u, v = p.x, p.z
            uv_layer[li].uv = (u * uv_scale, v * uv_scale)


def assign_mat_and_finish(
    obj: bpy.types.Object,
    mat: bpy.types.Material,
    angle_deg: float = 42.0,
    uv_scale: float = 1.0,
    bevel_width: float = 0.0,
    bevel_segments: int = 2,
) -> bpy.types.Object:
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

    if bevel_width > 0.0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel_width
        mod.segments = bevel_segments
        mod.limit_method = "ANGLE"
        mod.angle_limit = math.radians(38.0)
        mod.use_clamp_overlap = True
        bpy.ops.object.modifier_apply(modifier=mod.name)

    cu.sanitize_mesh(obj, merge_dist=1e-5, apply_scale=True, remove_unused_materials=False)
    assign_box_uv_meters(obj, uv_scale=uv_scale)
    cu.apply_smooth_by_angle(obj, angle_deg=angle_deg, weighted_normal=False)

    obj.data.materials.clear()
    obj.data.materials.append(mat)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return obj


def _periodic_gauss_smooth(vals: list[float], sigma: float = 1.4) -> list[float]:
    n = len(vals)
    rad = max(1, int(math.ceil(sigma * 2.5)))
    k = [math.exp(-0.5 * (i / sigma) ** 2) for i in range(-rad, rad + 1)]
    kt = sum(k)
    k = [w / kt for w in k]
    out = []
    for i in range(n):
        s = 0.0
        for j, w in enumerate(k, start=-rad):
            s += vals[(i + j) % n] * w
        out.append(s)
    return out


def _linear_gauss_smooth(vals: list[float], sigma: float = 1.3) -> list[float]:
    n = len(vals)
    rad = max(1, int(math.ceil(sigma * 2.5)))
    out = []
    for i in range(n):
        s = 0.0
        wt = 0.0
        for j in range(-rad, rad + 1):
            idx = max(0, min(n - 1, i + j))
            w = math.exp(-0.5 * (j / sigma) ** 2)
            s += vals[idx] * w
            wt += w
        out.append(s / wt)
    return out


def _build_closed_ribbon_ring(
    name: str,
    centers: Sequence[Vector],
    out_normals: Sequence[Vector],
    up_vecs: Sequence[Vector],
    profile_uv: Sequence[tuple[float, float]],
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Create a watertight closed manifold ring mesh sweeping a 2D (radial_out, up) profile."""
    bm = bmesh.new()
    m = len(centers)
    p = len(profile_uv)
    rings = []
    for i in range(m):
        c = centers[i]
        n = out_normals[i].normalized()
        u = up_vecs[i]
        u = (u - n * u.dot(n)).normalized()
        rings.append([bm.verts.new(c + n * ro + u * uz) for (ro, uz) in profile_uv])
    bm.verts.ensure_lookup_table()
    for i in range(m):
        r0 = rings[i]
        r1 = rings[(i + 1) % m]
        for j in range(p):
            jn = (j + 1) % p
            try:
                bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
            except ValueError:
                pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    col.objects.link(obj)
    return obj


def _build_open_strap_sweep(
    name: str,
    centers: Sequence[Vector],
    out_normals: Sequence[Vector],
    up_vecs: Sequence[Vector],
    profile_uv: Sequence[tuple[float, float]],
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Create a watertight capped manifold strap sweeping a 2D (radial_out, lateral) profile."""
    bm = bmesh.new()
    m = len(centers)
    p = len(profile_uv)
    rings = []
    for i in range(m):
        c = centers[i]
        n = out_normals[i].normalized()
        u = up_vecs[i]
        u = (u - n * u.dot(n)).normalized()
        rings.append([bm.verts.new(c + n * ro + u * uz) for (ro, uz) in profile_uv])
    for i in range(m - 1):
        r0 = rings[i]
        r1 = rings[i + 1]
        for j in range(p):
            jn = (j + 1) % p
            try:
                bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
            except ValueError:
                pass
    try:
        bm.faces.new(list(reversed(rings[0])))
    except ValueError:
        pass
    try:
        bm.faces.new(rings[-1])
    except ValueError:
        pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    col.objects.link(obj)
    return obj


def _selvedge_profile(width: float, thickness: float, bevel: float = 0.0009, edge_rib: float = 0.00055) -> list[tuple[float, float]]:
    """12-pt webbing cross-section: inner face at ro=0, outer face at ro=thickness w/ subtle raised selvedge."""
    hw = width * 0.5
    b = min(bevel, thickness * 0.35, width * 0.12)
    rib_w = min(width * 0.14, 0.0042)
    return [
        (0.0, -hw + b),
        (0.0, hw - b),
        (b, hw),
        (thickness - b, hw),
        (thickness + edge_rib, hw - b),
        (thickness + edge_rib, hw - rib_w),
        (thickness, hw - rib_w - b * 0.6),
        (thickness, -hw + rib_w + b * 0.6),
        (thickness + edge_rib, -hw + rib_w),
        (thickness + edge_rib, -hw + b),
        (thickness - b, -hw),
        (b, -hw),
    ]


def _append_box_to_bm(
    bm: bmesh.types.BMesh,
    center: Vector,
    size_xyz: tuple[float, float, float],
    rot: Matrix | None = None,
) -> None:
    sx, sy, sz = size_xyz
    xf = Matrix.Translation(center) @ (rot.to_4x4() if rot is not None else Matrix.Identity(4)) @ Matrix.Diagonal((sx, sy, sz, 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=xf)


def build_curved_fastex_buckle(
    name: str,
    frame_fn,  # theta -> (center_inner_vec, out_nrm, up_vec)
    theta_center: float,
    strap_width: float,
    buckle_len: float,
    buckle_thick: float,
    rad_offset: float,
    col: bpy.types.Collection,
    include_ears: bool = True,
    curved_axis_scale: float = 1.0,
) -> bpy.types.Object:
    """Build a solid manifold curved ITW/Fastex side-release buckle conforming around a strap curve.

    Local coordinates before mapping along `frame_fn`:
      u = arc angle offset mapped along tangent (length axis)
      w = vertical / width axis (across strap width)
      r = radial outward offset from inner strap datum
    """
    p0, n0, u0 = frame_fn(theta_center)
    dp = frame_fn(theta_center + 0.01)[0] - frame_fn(theta_center - 0.01)[0]
    ds_dth = max(0.05, dp.length / 0.02)

    bm = bmesh.new()

    def add_curved_slab(u0_m: float, u1_m: float, w0_m: float, w1_m: float, r0_m: float, r1_m: float, nu: int = 4) -> None:
        # Build watertight hexahedral curved strip of `nu` segments
        rings = []
        for i in range(nu + 1):
            uu = u0_m + (u1_m - u0_m) * (i / nu)
            th = theta_center + (uu / ds_dth) * curved_axis_scale
            pc, nc, uc = frame_fn(th)
            nc = nc.normalized()
            uc = (uc - nc * uc.dot(nc)).normalized()
            corners = [
                pc + nc * (rad_offset + r0_m) + uc * w0_m,
                pc + nc * (rad_offset + r0_m) + uc * w1_m,
                pc + nc * (rad_offset + r1_m) + uc * w1_m,
                pc + nc * (rad_offset + r1_m) + uc * w0_m,
            ]
            rings.append([bm.verts.new(c) for c in corners])
        for i in range(nu):
            a, b = rings[i], rings[i + 1]
            for j in range(4):
                jn = (j + 1) % 4
                bm.faces.new((a[j], b[j], b[jn], a[jn]))
        bm.faces.new((rings[0][3], rings[0][2], rings[0][1], rings[0][0]))
        bm.faces.new((rings[-1][0], rings[-1][1], rings[-1][2], rings[-1][3]))

    hl = buckle_len * 0.5
    hw = strap_width * 0.5 + 0.0045
    t_inner = -0.0005  # seated firmly over strap thickness without air gap
    t_outer = buckle_thick

    # 1. Left & right outer loop bars (webbing threads directly into these — zero gap!)
    bar_l = buckle_len * 0.14
    add_curved_slab(-hl, -hl + bar_l, -hw, hw, t_inner, t_outer * 0.90, nu=2)
    add_curved_slab(hl - bar_l, hl, -hw, hw, t_inner, t_outer * 0.90, nu=2)

    # 2. Inner flat continuous backing plate bridging female + male solidly
    add_curved_slab(-hl + bar_l * 0.6, hl - bar_l * 0.6, -hw * 0.90, hw * 0.90, t_inner, t_outer * 0.42, nu=4)

    # 3. Female housing side rails + arched front hood
    add_curved_slab(-hl + bar_l * 0.6, 0.0025, -hw, -hw + 0.0068, t_outer * 0.30, t_outer * 0.98, nu=3)
    add_curved_slab(-hl + bar_l * 0.6, 0.0025, hw - 0.0068, hw, t_outer * 0.30, t_outer * 0.98, nu=3)
    # Raised hood center cover on female half
    add_curved_slab(-hl + bar_l * 0.8, 0.0035, -hw * 0.72, hw * 0.72, t_outer * 0.42, t_outer * 1.06, nu=3)
    # Raised shoulder collar seam right where male meets female
    add_curved_slab(-0.0020, 0.0045, -hw * 0.88, hw * 0.88, t_outer * 0.42, t_outer * 1.10, nu=2)

    # 4. Male side: twin outer prong ears + center spine tongue engaging cleanly
    if include_ears:
        add_curved_slab(-0.0040, hl * 0.42, -hw - 0.0028, -hw + 0.0052, t_outer * 0.20, t_outer * 0.92, nu=2)
        add_curved_slab(-0.0040, hl * 0.42, hw - 0.0052, hw + 0.0028, t_outer * 0.20, t_outer * 0.92, nu=2)
        # Grip ribs on male side-release ears
        for ru in (-0.001, 0.006, 0.013):
            if ru < hl * 0.40:
                add_curved_slab(ru, ru + 0.0028, -hw - 0.0042, -hw - 0.0016, t_outer * 0.24, t_outer * 0.86, nu=1)
                add_curved_slab(ru, ru + 0.0028, hw + 0.0016, hw + 0.0042, t_outer * 0.24, t_outer * 0.86, nu=1)
    # Center stiffening tongue bar on male half
    add_curved_slab(0.0020, hl - bar_l * 0.6, -hw * 0.44, hw * 0.44, t_outer * 0.36, t_outer * 0.98, nu=3)
    # End raised clasp cap on male half
    add_curved_slab(hl * 0.56, hl - bar_l * 0.3, -hw * 0.96, hw * 0.96, t_outer * 0.32, t_outer * 0.96, nu=2)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    col.objects.link(obj)
    return obj


def build_curved_triglide(
    name: str,
    frame_fn,
    theta_center: float,
    strap_width: float,
    rad_offset: float,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Solid manifold curved matte-black rear tri-glide adjuster bar + elastic keeper loop."""
    dp = frame_fn(theta_center + 0.01)[0] - frame_fn(theta_center - 0.01)[0]
    ds_dth = max(0.05, dp.length / 0.02)
    bm = bmesh.new()

    def add_slab(u0_m: float, u1_m: float, w0_m: float, w1_m: float, r0_m: float, r1_m: float, nu: int = 2) -> None:
        rings = []
        for i in range(nu + 1):
            uu = u0_m + (u1_m - u0_m) * (i / nu)
            pc, nc, uc = frame_fn(theta_center + uu / ds_dth)
            nc = nc.normalized()
            uc = (uc - nc * uc.dot(nc)).normalized()
            rings.append([
                bm.verts.new(pc + nc * (rad_offset + r0_m) + uc * w0_m),
                bm.verts.new(pc + nc * (rad_offset + r0_m) + uc * w1_m),
                bm.verts.new(pc + nc * (rad_offset + r1_m) + uc * w1_m),
                bm.verts.new(pc + nc * (rad_offset + r1_m) + uc * w0_m),
            ])
        for i in range(nu):
            a, b = rings[i], rings[i + 1]
            for j in range(4):
                jn = (j + 1) % 4
                bm.faces.new((a[j], b[j], b[jn], a[jn]))
        bm.faces.new((rings[0][3], rings[0][2], rings[0][1], rings[0][0]))
        bm.faces.new((rings[-1][0], rings[-1][1], rings[-1][2], rings[-1][3]))

    hw = strap_width * 0.5 + 0.0040
    # Outer rectangular frame + center rib
    add_slab(-0.016, -0.011, -hw, hw, -0.0004, 0.0076, nu=1)
    add_slab(0.011, 0.016, -hw, hw, -0.0004, 0.0076, nu=1)
    add_slab(-0.0028, 0.0028, -hw * 0.96, hw * 0.96, 0.0028, 0.0080, nu=1)
    add_slab(-0.015, 0.015, -hw, -hw + 0.0048, -0.0004, 0.0076, nu=2)
    add_slab(-0.015, 0.015, hw - 0.0048, hw, -0.0004, 0.0076, nu=2)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    col.objects.link(obj)
    return obj


def build_drain_grommet(
    name: str,
    center: Vector,
    outer_r: float,
    inner_r: float,
    height: float,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Solid manifold flanged circular brass/gunmetal drain eyelet oriented downward (-Z)."""
    bm = bmesh.new()
    segs = 20
    # Torus-like flat flanged ring profile around axis Z
    prof = [
        (inner_r, -height * 0.5),
        (outer_r, -height * 0.45),
        (outer_r, height * 0.15),
        (outer_r * 0.80, height * 0.5),
        (inner_r, height * 0.5),
    ]
    rings = []
    for i in range(segs):
        a = 2.0 * math.pi * i / segs
        ca, sa = math.cos(a), math.sin(a)
        rings.append([bm.verts.new(center + Vector((ca * r, sa * r, z))) for (r, z) in prof])
    p = len(prof)
    for i in range(segs):
        r0 = rings[i]
        r1 = rings[(i + 1) % segs]
        for j in range(p):
            jn = (j + 1) % p
            bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    col.objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# 3. Radial Envelope Raycasting (Zero-Penetration Against 02 + 00)
# ---------------------------------------------------------------------------

def build_side_bvh(objs: Sequence[bpy.types.Object], side_sign: float, evaluated: bool = True) -> BVHTree:
    """Build BVHTree containing only faces on the given X side (prevents opposite-leg ray hijacking)."""
    deps = bpy.context.evaluated_depsgraph_get() if evaluated else None
    bm = bmesh.new()
    for obj in objs:
        if obj.type != "MESH":
            continue
        oe = obj.evaluated_get(deps) if deps is not None else obj
        me = oe.to_mesh()
        mw = obj.matrix_world
        vmap = {}
        for poly in me.polygons:
            cx = sum((mw @ me.vertices[vi].co).x for vi in poly.vertices) / len(poly.vertices)
            if side_sign > 0 and cx < -0.003:
                continue
            if side_sign < 0 and cx > 0.003:
                continue
            fverts = []
            for vi in poly.vertices:
                if vi not in vmap:
                    vmap[vi] = bm.verts.new(mw @ me.vertices[vi].co)
                fverts.append(vmap[vi])
            try:
                bm.faces.new(fverts)
            except ValueError:
                pass
        if deps is not None:
            oe.to_mesh_clear()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    return bvh


def _ray_max_radius(
    bvh_list: Sequence[BVHTree],
    origin_xy: tuple[float, float],
    theta: float,
    z_samples: Sequence[float],
    start_r: float = 0.34,
    max_inner_r: float = 0.01,
) -> float:
    dx, dy = math.cos(theta), math.sin(theta)
    ox, oy = origin_xy
    r_max = 0.0
    direction = Vector((-dx, -dy, 0.0))
    for z in z_samples:
        orig = Vector((ox + dx * start_r, oy + dy * start_r, z))
        for bvh in bvh_list:
            hit, _nrm, _idx, dist = bvh.ray_cast(orig, direction, start_r - max_inner_r)
            if hit is not None:
                r = start_r - dist
                if r > r_max:
                    r_max = r
    return r_max


def _enforce_obj_outside_bvh_radial(
    obj: bpy.types.Object,
    bvh_list: Sequence[BVHTree],
    center_xy_fn,  # z -> (cx, cy)
    min_clearance_m: float = 0.0022,
    inner_x_guard: tuple[float, float] | None = None,  # (side, min_abs_x)
    passes: int = 3,
    start_r: float = 0.34,
) -> None:
    """Push any vertex (or 5x5 face-sample violator) gently outward radially until zero BVH pen."""
    me = obj.data
    for _ in range(passes):
        moved = 0
        # 1) Check vertices via outward-to-inward ray from outside toward center
        for v in me.vertices:
            p = v.co
            cx, cy = center_xy_fn(p.z)
            dx, dy = p.x - cx, p.y - cy
            r = math.hypot(dx, dy)
            if r < 1e-5:
                continue
            ux, uy = dx / r, dy / r
            orig = Vector((cx + ux * start_r, cy + uy * start_r, p.z))
            dvec = Vector((-ux, -uy, 0.0))
            r_hit_max = -1.0
            for bvh in bvh_list:
                hit, _nrm, _idx, dist = bvh.ray_cast(orig, dvec, start_r - 0.01)
                if hit is not None:
                    rh = start_r - dist
                    if rh > r_hit_max:
                        r_hit_max = rh
            if r_hit_max > 0.0 and r < r_hit_max + min_clearance_m:
                nr = r_hit_max + min_clearance_m
                p.x = cx + ux * nr
                p.y = cy + uy * nr
                moved += 1
        # 2) Check 5x5 bilinear face samples on quads/tris
        for poly in me.polygons:
            if len(poly.vertices) < 3:
                continue
            vids = list(poly.vertices)
            p_arr = [me.vertices[i].co.copy() for i in vids]
            need = 0.0
            for iu in range(5):
                u = iu / 4.0
                for iv in range(5):
                    v = iv / 4.0
                    if len(p_arr) == 4:
                        q = (
                            p_arr[0] * ((1 - u) * (1 - v))
                            + p_arr[1] * (u * (1 - v))
                            + p_arr[2] * (u * v)
                            + p_arr[3] * ((1 - u) * v)
                        )
                    else:
                        a = u * (1 - v)
                        b = v
                        c = 1 - a - b
                        q = p_arr[0] * c + p_arr[1] * a + p_arr[2] * b
                    cx, cy = center_xy_fn(q.z)
                    dx, dy = q.x - cx, q.y - cy
                    r = math.hypot(dx, dy)
                    if r < 1e-5:
                        continue
                    ux, uy = dx / r, dy / r
                    orig = Vector((cx + ux * start_r, cy + uy * start_r, q.z))
                    dvec = Vector((-ux, -uy, 0.0))
                    r_hit_max = -1.0
                    for bvh in bvh_list:
                        hit, _nrm, _idx, dist = bvh.ray_cast(orig, dvec, start_r - 0.01)
                        if hit is not None:
                            rh = start_r - dist
                            if rh > r_hit_max:
                                r_hit_max = rh
                    if r_hit_max > 0.0 and r < r_hit_max + min_clearance_m:
                        delta = (r_hit_max + min_clearance_m) - r
                        if delta > need:
                            need = delta
            if need > 0.0:
                for vi in vids:
                    p = me.vertices[vi].co
                    cx, cy = center_xy_fn(p.z)
                    dx, dy = p.x - cx, p.y - cy
                    r = math.hypot(dx, dy)
                    if r > 1e-5:
                        p.x += (dx / r) * (need + 0.0005)
                        p.y += (dy / r) * (need + 0.0005)
                moved += 1
        if inner_x_guard is not None:
            side, min_ax = inner_x_guard
            for v in me.vertices:
                if side * v.co.x < min_ax:
                    v.co.x = side * min_ax
        if moved == 0:
            break
    me.update()


# ---------------------------------------------------------------------------
# 4. Waist Duty Belt Builder
# ---------------------------------------------------------------------------

def build_waist_duty_belt(
    col: bpy.types.Collection,
    bvh_targets: Sequence[BVHTree],
    mats: dict[str, bpy.types.Material],
) -> dict:
    n_ang = 96
    z_lo, z_hi = 1.012, 1.066  # 54 mm padded duty belt over 02 waistband/belt loops
    z_mid = 0.5 * (z_lo + z_hi)
    z_samples = [1.006, 1.014, 1.024, 1.036, 1.048, 1.060, 1.068, 1.072]

    origin_xy = (0.0, 0.0)
    raw_r = []
    for i in range(n_ang):
        th = 2.0 * math.pi * i / n_ang
        r = _ray_max_radius(bvh_targets, origin_xy, th, z_samples, start_r=0.45, max_inner_r=0.05)
        raw_r.append(max(0.12, r))

    # Taut smooth wrap: smooth, then max against raw_r so zero belt loop clips
    sm = _periodic_gauss_smooth(raw_r, sigma=1.9)
    # Also enforce symmetric L<->R radii!
    r_env = []
    for i in range(n_ang):
        # Mirror across X=0 => theta -> pi - theta => index (n_ang//2 - i) % n_ang
        im = (n_ang // 2 - i) % n_ang
        r_sym = max(raw_r[i], raw_r[im], sm[i], sm[im]) + 0.0028
        r_env.append(r_sym)

    def interp_env(theta: float) -> tuple[Vector, Vector, Vector]:
        t = (theta % (2.0 * math.pi)) / (2.0 * math.pi) * n_ang
        i0 = int(math.floor(t)) % n_ang
        i1 = (i0 + 1) % n_ang
        f = t - math.floor(t)
        r = r_env[i0] * (1.0 - f) + r_env[i1] * f
        c, s = math.cos(theta), math.sin(theta)
        # Tangent normal pointing outward along waist perimeter (not pure radial on oval!)
        dth = 0.02
        t_a = ((theta - dth) % (2.0 * math.pi)) / (2.0 * math.pi) * n_ang
        ia0 = int(math.floor(t_a)) % n_ang
        ia1 = (ia0 + 1) % n_ang
        fa = t_a - math.floor(t_a)
        ra = r_env[ia0] * (1.0 - fa) + r_env[ia1] * fa
        t_b = ((theta + dth) % (2.0 * math.pi)) / (2.0 * math.pi) * n_ang
        ib0 = int(math.floor(t_b)) % n_ang
        ib1 = (ib0 + 1) % n_ang
        fb = t_b - math.floor(t_b)
        rb = r_env[ib0] * (1.0 - fb) + r_env[ib1] * fb
        pa = Vector((math.cos(theta - dth) * ra, math.sin(theta - dth) * ra, z_mid))
        pb = Vector((math.cos(theta + dth) * rb, math.sin(theta + dth) * rb, z_mid))
        tang = (pb - pa).normalized()
        out_n = Vector((tang.y, -tang.x, 0.0)).normalized()
        if out_n.x * c + out_n.y * s < 0:
            out_n = -out_n
        return Vector((c * r, s * r, z_mid)), out_n, Vector((0.0, 0.0, 1.0))

    centers, normals, ups = [], [], []
    for i in range(n_ang):
        p, n, u = interp_env(2.0 * math.pi * i / n_ang)
        centers.append(p)
        normals.append(n)
        ups.append(u)

    # 1. Thick padded Cordura battle/duty belt liner (54 mm tall x 7.5 mm thick w/ rolled borders)
    pad_w = z_hi - z_lo
    pad_t = 0.0075
    pad_prof = _selvedge_profile(pad_w, pad_t, bevel=0.0022, edge_rib=0.0010)
    pad_obj = _build_closed_ribbon_ring("Jax_DutyBelt_Padding", centers, normals, ups, pad_prof, col)
    _enforce_obj_outside_bvh_radial(pad_obj, bvh_targets, lambda _z: origin_xy, min_clearance_m=0.0020)
    assign_mat_and_finish(pad_obj, mats["cordura_charcoal"], angle_deg=44.0, uv_scale=1.0)

    # 2. Outer 2-inch (42 mm) heavy herringbone webbing terminating cleanly inside center buckle
    th_front = -math.pi * 0.5  # -Y center
    # Leave small gap covered inside buckle housing (+-0.14 rad ~= +-22 mm around X=0)
    gap_half = 0.135
    web_pts, web_nrms, web_ups = [], [], []
    n_web = 90
    for i in range(n_web + 1):
        u = i / n_web
        th = (th_front + gap_half) + u * (2.0 * math.pi - 2.0 * gap_half)
        p, n, up = interp_env(th)
        web_pts.append(p + n * (pad_t - 0.0006))  # seated snugly flush onto padding outer face
        web_nrms.append(n)
        web_ups.append(up)
    web_prof = _selvedge_profile(0.042, 0.0046, bevel=0.0009, edge_rib=0.0006)
    web_obj = _build_open_strap_sweep("Jax_DutyBelt_Webbing", web_pts, web_nrms, web_ups, web_prof, col)
    assign_mat_and_finish(web_obj, mats["webbing_charcoal"], angle_deg=42.0, uv_scale=1.0)

    # 3. Dead-center matte-black tactical quick-release buckle (X = 0.000000)
    buckle_obj = build_curved_fastex_buckle(
        "Jax_DutyBelt_Buckle",
        interp_env,
        theta_center=th_front,
        strap_width=0.044,
        buckle_len=0.068,
        buckle_thick=0.0115,
        rad_offset=pad_t - 0.0008,
        col=col,
        include_ears=True,
    )
    assign_mat_and_finish(buckle_obj, mats["polymer_black"], angle_deg=36.0, uv_scale=1.0, bevel_width=0.0009, bevel_segments=2)

    # 4. 8 Stitched Keeper Rungs hugging the belt cleanly (skip front buckle & side hip hanger cuffs)
    keeper_deg = [-54.0, -28.0, 28.0, 56.0, 124.0, 152.0, 208.0, 234.0]
    keeper_bm = bmesh.new()
    for deg in keeper_deg:
        th = math.radians(deg)
        pc, nc, uc = interp_env(th)
        tang = uc.cross(nc).normalized()
        rot = Matrix((nc, tang, uc)).transposed()
        # Closed strap keeper loop spanning height of padding + webbing
        _append_box_to_bm(
            keeper_bm,
            pc + nc * (pad_t + 0.0040),
            (0.0046, 0.014, 0.056),
            rot=rot,
        )
        # Upper & lower snap fold tabs overlapping outer padding rim cleanly (zero waist-loop graze)
        tab_depth = pad_t + 0.0056
        for sz in (-0.0255, 0.0255):
            _append_box_to_bm(
                keeper_bm,
                pc + nc * (tab_depth * 0.5 + 0.0002) + uc * sz,
                (tab_depth, 0.014, 0.0055),
                rot=rot,
            )
    bmesh.ops.recalc_face_normals(keeper_bm, faces=keeper_bm.faces)
    kme = bpy.data.meshes.new("Jax_DutyBelt_Keepers")
    keeper_bm.to_mesh(kme)
    keeper_bm.free()
    keepers_obj = bpy.data.objects.new("Jax_DutyBelt_Keepers", kme)
    col.objects.link(keepers_obj)
    assign_mat_and_finish(keepers_obj, mats["webbing_charcoal"], angle_deg=38.0, uv_scale=1.0, bevel_width=0.0008, bevel_segments=1)

    # Compute exact belt front Y & Z stats for metadata / 04 clearance reporting
    b_ws = [buckle_obj.matrix_world @ v.co for v in buckle_obj.data.vertices]
    p_ws = [pad_obj.matrix_world @ v.co for v in pad_obj.data.vertices]
    return {
        "z_span_m": [round(min(p.z for p in p_ws), 5), round(max(p.z for p in p_ws), 5)],
        "x_span_m": [round(min(p.x for p in p_ws), 5), round(max(p.x for p in p_ws), 5)],
        "y_span_m": [round(min(p.y for p in p_ws), 5), round(max(p.y for p in p_ws), 5)],
        "buckle_front_min_y_m": round(min(p.y for p in b_ws), 5),
        "buckle_x_span_m": [round(min(p.x for p in b_ws), 5), round(max(p.x for p in b_ws), 5)],
        "env_fn": interp_env,
        "pad_thick_m": pad_t,
    }


# ---------------------------------------------------------------------------
# 5. Thigh Leg Frame + Conformal Straps + Hanger Strap Builder
# ---------------------------------------------------------------------------

def _make_leg_center_fn(slices: list[dict]):
    pts = sorted([(s["z_m"], s["leg_center_xy_m"][0], s["leg_center_xy_m"][1]) for s in slices], key=lambda t: t[0])

    def fn(z: float) -> tuple[float, float]:
        if z <= pts[0][0]:
            return pts[0][1], pts[0][2]
        if z >= pts[-1][0]:
            return pts[-1][1], pts[-1][2]
        for (z0, x0, y0), (z1, x1, y1) in zip(pts[:-1], pts[1:]):
            if z0 <= z <= z1:
                t = (z - z0) / max(1e-6, z1 - z0)
                return x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
        return pts[-1][1], pts[-1][2]

    return fn


def build_thigh_strap_and_hardware(
    prefix: str,
    side: float,  # +1.0 = LEFT (+X), -1.0 = RIGHT (-X)
    z_mid_center: float,
    tilt_outer_drop: float,
    strap_width: float,
    leg_center_fn,
    bvh_targets: Sequence[BVHTree],
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[list[bpy.types.Object], dict]:
    """Build 1 taut thigh strap encircling leg + front Fastex buckle + rear tri-glide keeper."""
    n_ang = 96
    raw_r = []
    # Subtle drop-leg slant: inner thigh slightly higher than outer thigh (matches refs/front & back)
    # cos(theta) = +1 at +X (outer for LEFT, inner for RIGHT)
    for i in range(n_ang):
        th = 2.0 * math.pi * i / n_ang
        zc = z_mid_center - tilt_outer_drop * side * math.cos(th)
        cx, cy = leg_center_fn(zc)
        zs = [zc + dz for dz in (-0.019, -0.012, -0.006, 0.0, 0.006, 0.012, 0.019)]
        r = _ray_max_radius(bvh_targets, (cx, cy), th, zs, start_r=0.30, max_inner_r=0.010)
        # Keep strictly on own side of X=0 midline (min |x| >= 0.0175 m => >= 35 mm gap between thighs!)
        dx = math.cos(th)
        if side * dx < 0.0:  # pointing toward midline; leave room for 4.6 mm strap thickness!
            r_lim = (side * cx - 0.0215) / max(1e-4, abs(dx))
            r = min(r, max(0.04, r_lim))
        raw_r.append(max(0.065, r))

    sm = _periodic_gauss_smooth(raw_r, sigma=1.6)
    r_env = [max(raw_r[i], sm[i]) + 0.0032 for i in range(n_ang)]

    def frame_fn(theta: float) -> tuple[Vector, Vector, Vector]:
        zc = z_mid_center - tilt_outer_drop * side * math.cos(theta)
        cx, cy = leg_center_fn(zc)
        t = (theta % (2.0 * math.pi)) / (2.0 * math.pi) * n_ang
        i0 = int(math.floor(t)) % n_ang
        i1 = (i0 + 1) % n_ang
        f = t - math.floor(t)
        r = r_env[i0] * (1.0 - f) + r_env[i1] * f
        c, s = math.cos(theta), math.sin(theta)
        p = Vector((cx + c * r, cy + s * r, zc))
        # Outward normal along perimeter
        dth = 0.025
        def _pt_only(tt: float) -> Vector:
            zz = z_mid_center - tilt_outer_drop * side * math.cos(tt)
            ccx, ccy = leg_center_fn(zz)
            tf = (tt % (2.0 * math.pi)) / (2.0 * math.pi) * n_ang
            j0 = int(math.floor(tf)) % n_ang
            j1 = (j0 + 1) % n_ang
            ff = tf - math.floor(tf)
            rr = r_env[j0] * (1.0 - ff) + r_env[j1] * ff
            return Vector((ccx + math.cos(tt) * rr, ccy + math.sin(tt) * rr, zz))
        tang = (_pt_only(theta + dth) - _pt_only(theta - dth)).normalized()
        up = Vector((0.0, 0.0, 1.0))
        out_n = tang.cross(up)
        if out_n.length < 1e-6:
            out_n = Vector((c, s, 0.0))
        out_n.normalize()
        if out_n.x * c + out_n.y * s < 0:
            out_n = -out_n
        up_orth = out_n.cross(tang).normalized()
        if up_orth.z < 0:
            up_orth = -up_orth
        return p, out_n, up_orth

    centers, normals, ups = [], [], []
    for i in range(n_ang):
        p, n, u = frame_fn(2.0 * math.pi * i / n_ang)
        centers.append(p)
        normals.append(n)
        ups.append(u)

    strap_thick = 0.0046
    prof = _selvedge_profile(strap_width, strap_thick, bevel=0.0009, edge_rib=0.00055)
    strap_obj = _build_closed_ribbon_ring(f"{prefix}_Strap", centers, normals, ups, prof, col)
    _enforce_obj_outside_bvh_radial(
        strap_obj, bvh_targets, leg_center_fn, min_clearance_m=0.0020, inner_x_guard=None, start_r=0.30
    )
    assign_mat_and_finish(strap_obj, mats["webbing_charcoal"], angle_deg=42.0, uv_scale=1.0)

    # Front-outer Fastex side-release buckle (~16 deg outward from -Y!)
    th_buckle = -math.pi * 0.5 + side * math.radians(16.0)
    buckle_obj = build_curved_fastex_buckle(
        f"{prefix}_Buckle",
        frame_fn,
        theta_center=th_buckle,
        strap_width=strap_width,
        buckle_len=0.056,
        buckle_thick=0.0108,
        rad_offset=-0.0002,
        col=col,
        include_ears=True,
    )
    assign_mat_and_finish(buckle_obj, mats["polymer_black"], angle_deg=36.0, uv_scale=1.0, bevel_width=0.0008, bevel_segments=2)

    # Rear outer tri-glide adjuster keeper (~22 deg outward from +Y)
    th_rear = math.pi * 0.5 - side * math.radians(22.0)
    keeper_obj = build_curved_triglide(
        f"{prefix}_RearKeeper",
        frame_fn,
        theta_center=th_rear,
        strap_width=strap_width,
        rad_offset=-0.0002,
        col=col,
    )
    assign_mat_and_finish(keeper_obj, mats["polymer_black"], angle_deg=36.0, uv_scale=1.0, bevel_width=0.0006, bevel_segments=1)

    ws = [strap_obj.matrix_world @ v.co for v in strap_obj.data.vertices]
    outer_p, outer_n, _ = frame_fn(0.0 if side > 0 else math.pi)
    stats = {
        "z_span_m": [round(min(p.z for p in ws), 5), round(max(p.z for p in ws), 5)],
        "x_span_m": [round(min(p.x for p in ws), 5), round(max(p.x for p in ws), 5)],
        "outer_x_m": round(outer_p.x, 5),
    }
    return [strap_obj, buckle_obj, keeper_obj], stats


def build_hanger_and_backpanel(
    prefix: str,
    side: float,
    panel_z_lo: float,
    panel_z_hi: float,
    panel_y_lo: float,
    panel_y_hi: float,
    belt_info: dict,
    leg_center_fn,
    bvh_targets: Sequence[BVHTree],
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[list[bpy.types.Object], float, float]:
    """Build closed belt-loop cuff + vertical drop-hanger strap + quick-release buckle + curved backing panel."""
    # 1. Sample outer X radius along hip/thigh centerline at y = 0.004 (plus +-0.022 width check)
    z_steps = 22
    z_bot = 0.805
    z_top = 1.012
    ys_check = [-0.014, 0.0, 0.014]
    raw_abs_x = []
    zs = []
    for i in range(z_steps + 1):
        z = z_bot + (z_top - z_bot) * (i / z_steps)
        zs.append(z)
        mx = 0.0
        for y in ys_check:
            orig = Vector((side * 0.50, y, z))
            dvec = Vector((-side, 0.0, 0.0))
            for bvh in bvh_targets:
                hit, _nrm, _idx, dist = bvh.ray_cast(orig, dvec, 0.45)
                if hit is not None:
                    ax = abs(hit.x)
                    if ax > mx:
                        mx = ax
        raw_abs_x.append(max(0.205, mx))

    # Top of hanger meets snug belt webbing curve smoothly (no boxy bracket ears!)
    th_hip = 0.0 if side > 0 else math.pi
    bp, bn, _ = belt_info["env_fn"](th_hip)
    belt_web_out = abs(bp.x) + belt_info["pad_thick_m"] + 0.0040
    raw_abs_x[-1] = max(raw_abs_x[-1], belt_web_out - 0.0010)

    sm_x = _linear_gauss_smooth(raw_abs_x, sigma=1.1)
    abs_x = [max(raw_abs_x[i], sm_x[i]) + 0.0028 for i in range(len(zs))]
    abs_x[0] = max(abs_x[0], abs_x[1])

    hanger_pts = [Vector((side * abs_x[i], 0.004, zs[i])) for i in range(len(zs))]
    # Compute smooth outward normals
    hanger_nrms = []
    for i in range(len(zs)):
        p0 = hanger_pts[max(0, i - 1)]
        p1 = hanger_pts[min(len(zs) - 1, i + 1)]
        t = (p1 - p0).normalized()
        n = Vector((side * abs(t.z), 0.0, -side * t.x)).normalized()
        if side * n.x < 0:
            n = -n
        hanger_nrms.append(n)
    hanger_ups = [Vector((0.0, 1.0, 0.0)) for _ in zs]

    h_prof = _selvedge_profile(0.044, 0.0044, bevel=0.0010, edge_rib=0.00045)
    hanger_obj = _build_open_strap_sweep(f"{prefix}_HangerStrap", hanger_pts, hanger_nrms, hanger_ups, h_prof, col)
    _enforce_obj_outside_bvh_radial(hanger_obj, bvh_targets, lambda _z: (0.0, 0.0), min_clearance_m=0.0020)
    assign_mat_and_finish(hanger_obj, mats["webbing_charcoal"], angle_deg=42.0, uv_scale=1.0)

    # 2. Snug closed wrap-around belt loop cuff enveloping duty belt cleanly at outer hip
    cuff_bm = bmesh.new()
    belt_ax_in = abs(bp.x) + 0.0004
    belt_ax_out = abs(bp.x) + belt_info["pad_thick_m"] + 0.0042
    cy_c = 0.004
    _append_box_to_bm(cuff_bm, Vector((side * (belt_ax_out + 0.0018), cy_c, 1.039)), (0.0036, 0.046, 0.058))
    _append_box_to_bm(cuff_bm, Vector((side * (belt_ax_in + 0.0009), cy_c, 1.039)), (0.0018, 0.046, 0.056))
    _append_box_to_bm(cuff_bm, Vector((side * 0.5 * (belt_ax_in + belt_ax_out + 0.0026), cy_c, 1.0672)), (belt_ax_out - belt_ax_in + 0.0036, 0.046, 0.0042))
    _append_box_to_bm(cuff_bm, Vector((side * 0.5 * (belt_ax_in + belt_ax_out + 0.0026), cy_c, 1.0108)), (belt_ax_out - belt_ax_in + 0.0036, 0.046, 0.0042))
    bmesh.ops.recalc_face_normals(cuff_bm, faces=cuff_bm.faces)
    cme = bpy.data.meshes.new(f"{prefix}_BeltCuff")
    cuff_bm.to_mesh(cme)
    cuff_bm.free()
    cuff_obj = bpy.data.objects.new(f"{prefix}_BeltCuff", cme)
    col.objects.link(cuff_obj)
    assign_mat_and_finish(cuff_obj, mats["webbing_charcoal"], angle_deg=38.0, uv_scale=1.0, bevel_width=0.0012, bevel_segments=2)

    # 3. Quick-release Fastex hanger swivel buckle mid-hip (Z ~= 0.912 m) matching thigh buckle DNA
    def hanger_frame_at_z(s_idx_float: float):
        z_target = 0.912 + s_idx_float
        u = max(0.0, min(1.0, (z_target - z_bot) / (z_top - z_bot))) * z_steps
        i0 = min(z_steps - 1, int(math.floor(u)))
        f = u - i0
        p = hanger_pts[i0].lerp(hanger_pts[i0 + 1], f)
        n = hanger_nrms[i0].lerp(hanger_nrms[i0 + 1], f).normalized()
        return p, n, Vector((0.0, 1.0, 0.0))

    b_bm = bmesh.new()
    p_mid, n_mid, _ = hanger_frame_at_z(0.0)
    near_ax = [abs(v.co.x) for v in hanger_obj.data.vertices if 0.885 <= v.co.z <= 0.940 and -0.025 <= v.co.y <= 0.032]
    strap_inner_ax = (min(near_ax) + 0.0004) if near_ax else (abs(p_mid.x) + 0.0004)
    for zy in (0.883, 0.912, 0.941):
        for yy in (-0.028, 0.0, 0.034):
            orig = Vector((side * 0.45, yy, zy))
            for bvh in bvh_targets:
                hit, _nrm, _idx, _d = bvh.ray_cast(orig, Vector((-side, 0.0, 0.0)), 0.40)
                if hit is not None:
                    strap_inner_ax = max(strap_inner_ax, abs(hit.x) + 0.0022)
    p_mid = Vector((side * strap_inner_ax, 0.004, 0.912))
    n_out = Vector((side, 0.0, 0.0))
    # Back bridge plate + upper female hood + lower male tongue + side ears & loop bars
    _append_box_to_bm(b_bm, p_mid + n_out * 0.0032, (0.0064, 0.048, 0.048))
    _append_box_to_bm(b_bm, p_mid + n_out * 0.0062 + Vector((0.0, 0.0, 0.011)), (0.0092, 0.052, 0.022))
    _append_box_to_bm(b_bm, p_mid + n_out * 0.0056 + Vector((0.0, 0.0, -0.012)), (0.0080, 0.024, 0.020))
    for sy in (-0.0265, 0.0265):
        _append_box_to_bm(b_bm, p_mid + n_out * 0.0054 + Vector((0.0, sy, -0.003)), (0.0080, 0.0082, 0.016))
        _append_box_to_bm(b_bm, p_mid + n_out * 0.0058 + Vector((0.0, sy * 1.13, -0.004)), (0.0072, 0.0032, 0.012))
    for sz in (-0.022, 0.023):
        _append_box_to_bm(b_bm, p_mid + n_out * 0.0054 + Vector((0.0, 0.0, sz)), (0.0108, 0.052, 0.0078))
    bmesh.ops.recalc_face_normals(b_bm, faces=b_bm.faces)
    hb_me = bpy.data.meshes.new(f"{prefix}_HangerBuckle")
    b_bm.to_mesh(hb_me)
    b_bm.free()
    hb_obj = bpy.data.objects.new(f"{prefix}_HangerBuckle", hb_me)
    col.objects.link(hb_obj)
    assign_mat_and_finish(hb_obj, mats["polymer_black"], angle_deg=36.0, uv_scale=1.0, bevel_width=0.0009, bevel_segments=2)

    # 4. Curved drop-leg backing harness panel hugging local outer thigh tightly (zero daylight gap!)
    ny = 14
    nz = 12
    panel_thick = 0.0048
    inner_grid = []
    outer_grid = []
    max_panel_outer_x = 0.0
    max_raw_y_x = 0.0
    surf_x = [[0.0] * (ny + 1) for _ in range(nz + 1)]
    for iz in range(nz + 1):
        z = panel_z_lo + (panel_z_hi - panel_z_lo) * (iz / nz)
        for iy in range(ny + 1):
            y = panel_y_lo + (panel_y_hi - panel_y_lo) * (iy / ny)
            orig = Vector((side * 0.48, y, z))
            dvec = Vector((-side, 0.0, 0.0))
            ax = 0.220
            for bvh in bvh_targets:
                hit, _nrm, _idx, dist = bvh.ray_cast(orig, dvec, 0.40)
                if hit is not None:
                    ax = max(ax, abs(hit.x))
            surf_x[iz][iy] = ax
            if ax > max_raw_y_x:
                max_raw_y_x = ax

    # Smooth row-by-row along Y then enforce >= raw_surf + 0.0046 so flanks hug pants naturally
    for iz in range(nz + 1):
        sm_row = _linear_gauss_smooth(surf_x[iz], sigma=1.1)
        z = panel_z_lo + (panel_z_hi - panel_z_lo) * (iz / nz)
        row_in, row_out = [], []
        for iy in range(ny + 1):
            v = iy / ny
            y = panel_y_lo + (panel_y_hi - panel_y_lo) * v
            ax_in = max(surf_x[iz][iy], sm_row[iy]) + 0.0052
            ax_out = ax_in + panel_thick
            if ax_out > max_panel_outer_x:
                max_panel_outer_x = ax_out
            row_in.append(Vector((side * ax_in, y, z)))
            row_out.append(Vector((side * ax_out, y, z)))
        inner_grid.append(row_in)
        outer_grid.append(row_out)

    # Loft watertight slab between inner_grid and outer_grid
    bm = bmesh.new()
    vi = [[bm.verts.new(p) for p in row] for row in inner_grid]
    vo = [[bm.verts.new(p) for p in row] for row in outer_grid]
    for iz in range(nz):
        for iy in range(ny):
            bm.faces.new((vo[iz][iy], vo[iz][iy + 1], vo[iz + 1][iy + 1], vo[iz + 1][iy]))
            bm.faces.new((vi[iz][iy], vi[iz + 1][iy], vi[iz + 1][iy + 1], vi[iz][iy + 1]))
    for iy in range(ny):
        bm.faces.new((vi[0][iy], vi[0][iy + 1], vo[0][iy + 1], vo[0][iy]))
        bm.faces.new((vo[nz][iy], vo[nz][iy + 1], vi[nz][iy + 1], vi[nz][iy]))
    for iz in range(nz):
        bm.faces.new((vi[iz][0], vo[iz][0], vo[iz + 1][0], vi[iz + 1][0]))
        bm.faces.new((vo[iz][ny], vi[iz][ny], vi[iz + 1][ny], vo[iz + 1][ny]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    pme = bpy.data.meshes.new(f"{prefix}_BackPanel")
    bm.to_mesh(pme)
    bm.free()
    panel_obj = bpy.data.objects.new(f"{prefix}_BackPanel", pme)
    col.objects.link(panel_obj)

    # Add 2 pairs of front/rear strap tunnel loops seated right at local flank X of BackPanel
    for tz in (0.674, 0.734):
        for iy_idx in (1, ny - 1):
            ty = panel_y_lo + (panel_y_hi - panel_y_lo) * (iy_idx / ny)
            iz_near = min(nz, max(0, int(round((tz - panel_z_lo) / (panel_z_hi - panel_z_lo) * nz))))
            local_ax = abs(outer_grid[iz_near][iy_idx].x) - 0.0020
            tbm = bmesh.new()
            _append_box_to_bm(tbm, Vector((side * local_ax, ty, tz)), (0.0068, 0.015, 0.042))
            bmesh.ops.recalc_face_normals(tbm, faces=tbm.faces)
            tme = bpy.data.meshes.new(f"_tmp_{prefix}_{tz:.3f}_{ty:.3f}")
            tbm.to_mesh(tme)
            tbm.free()
            tobj = bpy.data.objects.new(tme.name, tme)
            col.objects.link(tobj)
            panel_obj = cu.join_objects([panel_obj, tobj], f"{prefix}_BackPanel")

    _enforce_obj_outside_bvh_radial(panel_obj, bvh_targets, leg_center_fn, min_clearance_m=0.0026, start_r=0.34)
    assign_mat_and_finish(panel_obj, mats["cordura_charcoal"], angle_deg=44.0, uv_scale=1.0, bevel_width=0.0012, bevel_segments=1)

    return [hanger_obj, cuff_obj, hb_obj, panel_obj], max_raw_y_x + 0.0092, max_panel_outer_x


# ---------------------------------------------------------------------------
# 6. Character LEFT (+X): Boxy Olive-Drab Demolition/Utility Pouch
# ---------------------------------------------------------------------------

def build_soft_beveled_pouch_body(
    name: str,
    x_inner: float,
    x_outer: float,
    y_lo: float,
    y_hi: float,
    z_lo: float,
    z_hi: float,
    side: float,
    belly_bulge_x: float,
    belly_bulge_y: float,
    bottom_sag_flare: float,
    corner_r: float,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Build a soft-structured rounded Cordura pouch shell (pure-quad loft along X, solid manifold)."""
    nx, nu = 10, 28
    mid_y = 0.5 * (y_lo + y_hi)
    half_y = 0.5 * (y_hi - y_lo)
    mid_z = 0.5 * (z_lo + z_hi)
    half_z = 0.5 * (z_hi - z_lo)
    depth = abs(x_outer - x_inner)

    rings = []
    for ix in range(nx + 1):
        t = ix / nx  # 0 = inner wall seated on backpanel, 1 = outer face
        # Soft shoulder/edge rounding on both inner and outer ends
        end_profile = 1.0
        if t < 0.08:
            end_profile = 0.94 + 0.06 * math.sin((t / 0.08) * math.pi * 0.5)
        elif t > 0.86:
            tt = (t - 0.86) / 0.14
            end_profile = 0.91 + 0.09 * math.cos(tt * math.pi * 0.5)
        # Subtle mid-depth Cordura stuffiness
        puff = math.sin(t * math.pi) * belly_bulge_y
        cur_x = x_inner + side * depth * t
        ring = []
        for iu in range(nu):
            ang = 2.0 * math.pi * iu / nu
            ca, sa = math.cos(ang), math.sin(ang)
            # Superellipse n=4.2 gives crisp boxy silhouette with authentic soft corners
            exp = 2.0 / 4.2
            sy_s = math.copysign(abs(ca) ** exp, ca)
            sz_s = math.copysign(abs(sa) ** exp, sa)
            # Subtle bottom gravity sag flare
            sag = 1.0 + bottom_sag_flare * max(0.0, -sz_s)
            ry = (half_y * end_profile + puff) * sag
            rz = (half_z * end_profile + puff * 0.45)
            # Slight dome bulge across the outer face toward the middle of Y/Z
            dome = 0.0
            if t > 0.5:
                dt = (t - 0.5) / 0.5
                dome = belly_bulge_x * dt * (1.0 - 0.55 * (sy_s * sy_s + sz_s * sz_s))
            py = mid_y + sy_s * ry
            pz = mid_z + sz_s * rz
            px = cur_x + side * dome
            ring.append(Vector((px, py, pz)))
        rings.append(ring)

    obj = cu.create_loft_mesh(name, rings, cap_start=True, cap_end=True, col=col)
    # Triangulate? NO — keep quad caps nicely? Actually sanitize_mesh keeps nm=0, za=0, lv=0.
    # Let's avoid >12-gon end caps! Replace n-gon caps with clean pole fan? Even better:
    # Rebuild caps via grid poke / quad-friendly center inset!
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    big_faces = [f for f in bm.faces if len(f.verts) > 4]
    if big_faces:
        bmesh.ops.poke(bm, faces=big_faces)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    return obj


def build_left_olive_demolition_pouch(
    x_panel_outer: float,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[list[bpy.types.Object], dict]:
    """Build STRICTLY ONE large boxy muted olive-drab demolition pouch on Character LEFT (+X)."""
    side = 1.0
    x_in = x_panel_outer - 0.0025  # solid flush overlap into BackPanel (zero daylight gap!)
    x_out = x_panel_outer + 0.091  # ~94 mm deep boxy pouch
    y_lo, y_hi = -0.072, 0.082     # 154 mm wide in Y
    z_lo, z_hi = 0.656, 0.848      # 192 mm tall in Z
    y_mid = 0.5 * (y_lo + y_hi)

    # 1. Soft-structured boxy Cordura body
    body_obj = build_soft_beveled_pouch_body(
        "Jax_LeftRig_OlivePouchBody",
        x_inner=x_in,
        x_outer=x_out,
        y_lo=y_lo,
        y_hi=y_hi,
        z_lo=z_lo,
        z_hi=z_hi,
        side=side,
        belly_bulge_x=0.0075,
        belly_bulge_y=0.0045,
        bottom_sag_flare=0.065,
        corner_r=0.014,
        col=col,
    )
    assign_mat_and_finish(body_obj, mats["olive_cordura"], angle_deg=44.0, uv_scale=1.0)

    # 2. Full wrap-over soft-beveled olive Cordura flap (rear top spine -> dome top -> 56% outer face)
    flap_pts = [
        Vector((x_in + 0.001, y_mid, 0.818)),
        Vector((x_in + 0.004, y_mid, 0.838)),
        Vector((x_in + 0.018, y_mid, 0.849)),
        Vector((x_in + 0.050, y_mid, 0.852)),
        Vector((x_out - 0.014, y_mid, 0.850)),
        Vector((x_out + 0.000, y_mid, 0.841)),
        Vector((x_out + 0.005, y_mid, 0.823)),
        Vector((x_out + 0.007, y_mid, 0.794)),
        Vector((x_out + 0.006, y_mid, 0.766)),
        Vector((x_out + 0.004, y_mid, 0.742)),
    ]
    flap_nrms = []
    for i in range(len(flap_pts)):
        p0 = flap_pts[max(0, i - 1)]
        p1 = flap_pts[min(len(flap_pts) - 1, i + 1)]
        t = (p1 - p0).normalized()
        n = Vector((-t.z, 0.0, t.x)).normalized()
        if n.z < 0 and i < 4:
            n = -n
        if n.x < 0 and i >= 5:
            n = -n
        flap_nrms.append(n)
    flap_ups = [Vector((0.0, 1.0, 0.0)) for _ in flap_pts]

    # Build curved flap cross-section hugging pouch side shoulders tightly (zero hollow corner cave!)
    fw_half = 0.079
    ft = 0.0052
    flap_prof = [
        (-0.006, -fw_half),
        (-0.006, -fw_half + 0.005),
        (0.000, -fw_half + 0.007),
        (0.000, fw_half - 0.007),
        (-0.006, fw_half - 0.005),
        (-0.006, fw_half),
        (ft * 0.8, fw_half),
        (ft, fw_half - 0.010),
        (ft + 0.0020, 0.0),          # soft domed flap crown
        (ft, -fw_half + 0.010),
        (ft * 0.8, -fw_half),
    ]
    flap_obj = _build_open_strap_sweep("Jax_LeftRig_OlivePouchFlap", flap_pts, flap_nrms, flap_ups, flap_prof, col)
    assign_mat_and_finish(flap_obj, mats["olive_cordura"], angle_deg=44.0, uv_scale=1.0, bevel_width=0.0014, bevel_segments=1)

    # 3. Vertical center closure webbing strap running over top of flap -> buckle -> lower body face
    def center_strap_path(pts_list: list[Vector], nrms_list: list[Vector]):
        return pts_list, nrms_list

    # Upper flap strap segment (top spine down to buckle top at Z=0.766)
    s_up_pts = [
        Vector((x_in + 0.022, y_mid, 0.8540)),
        Vector((x_in + 0.050, y_mid, 0.8580)),
        Vector((x_out - 0.012, y_mid, 0.8560)),
        Vector((x_out + 0.005, y_mid, 0.8455)),
        Vector((x_out + 0.0110, y_mid, 0.825)),
        Vector((x_out + 0.0130, y_mid, 0.795)),
        Vector((x_out + 0.0120, y_mid, 0.764)),
    ]
    s_up_nrms = []
    for i in range(len(s_up_pts)):
        p0 = s_up_pts[max(0, i - 1)]
        p1 = s_up_pts[min(len(s_up_pts) - 1, i + 1)]
        t = (p1 - p0).normalized()
        n = Vector((-t.z, 0.0, t.x)).normalized()
        if n.z < 0 and i < 2:
            n = -n
        if n.x < 0 and i >= 3:
            n = -n
        s_up_nrms.append(n)
    s_up = _build_open_strap_sweep(
        "_tmp_l_sup", s_up_pts, s_up_nrms, [Vector((0.0, 1.0, 0.0))] * len(s_up_pts),
        _selvedge_profile(0.028, 0.0040, bevel=0.0007, edge_rib=0.0004), col,
    )
    # Lower pouch anchor strap segment (buckle bottom Z=0.720 -> lower belly Z=0.672)
    s_lo_pts = [
        Vector((x_out + 0.0085, y_mid, 0.724)),
        Vector((x_out + 0.0070, y_mid, 0.700)),
        Vector((x_out + 0.0042, y_mid, 0.674)),
    ]
    s_lo_nrms = [Vector((1.0, 0.0, 0.0)) for _ in s_lo_pts]
    s_lo = _build_open_strap_sweep(
        "_tmp_l_slo", s_lo_pts, s_lo_nrms, [Vector((0.0, 1.0, 0.0))] * len(s_lo_pts),
        _selvedge_profile(0.028, 0.0042, bevel=0.0007, edge_rib=0.0004), col,
    )
    fstrap_obj = cu.join_objects([s_up, s_lo], "Jax_LeftRig_OliveFlapStrap")
    assign_mat_and_finish(fstrap_obj, mats["olive_webbing"], angle_deg=42.0, uv_scale=1.0)

    # 4. Centered matte-black Fastex side-release buckle straddling flap lower rim (Z ~= 0.742 m)
    fb_bm = bmesh.new()
    bc = Vector((x_out + 0.0122, y_mid, 0.744))
    _append_box_to_bm(fb_bm, bc + Vector((-0.001, 0.0, 0.012)), (0.0118, 0.036, 0.028))   # female upper hood
    _append_box_to_bm(fb_bm, bc + Vector((-0.002, 0.0, -0.013)), (0.0102, 0.032, 0.022))  # male lower frame
    for sy in (-0.0185, 0.0185):
        _append_box_to_bm(fb_bm, bc + Vector((-0.0015, sy, -0.002)), (0.0095, 0.0068, 0.016))  # prong ears
    for sz in (-0.024, 0.025):
        _append_box_to_bm(fb_bm, bc + Vector((-0.0030, 0.0, sz)), (0.0130, 0.036, 0.0075))  # strap bars
    bmesh.ops.recalc_face_normals(fb_bm, faces=fb_bm.faces)
    fb_me = bpy.data.meshes.new("Jax_LeftRig_OliveFlapBuckle")
    fb_bm.to_mesh(fb_me)
    fb_bm.free()
    fb_obj = bpy.data.objects.new("Jax_LeftRig_OliveFlapBuckle", fb_me)
    col.objects.link(fb_obj)
    assign_mat_and_finish(fb_obj, mats["polymer_black"], angle_deg=36.0, uv_scale=1.0, bevel_width=0.0009, bevel_segments=2)

    # 5. Front (-Y) AND Rear (+Y) Side MOLLE Webbing Rows (3 rows each side matching refs/front & back!)
    molle_parts = []
    for side_y, yn, y_face in ((-1.0, Vector((0.0, -1.0, 0.0)), y_lo - 0.0022), (1.0, Vector((0.0, 1.0, 0.0)), y_hi + 0.0022)):
        for rz in (0.686, 0.728, 0.770):
            # 2 arched PALS bar-tack channels spanning the depth of the olive pouch side wall
            m_obj = cu.create_molle_strip(
                f"_tmp_om_{side_y}_{rz:.3f}",
                start=Vector((x_in + 0.008, y_face, rz)),
                end=Vector((x_out - 0.006, y_face, rz)),
                normal=yn,
                bar_count=2,
                strip_height=0.024,
                strip_thick=0.0040,
                arch_lift=0.0028,
                col=col,
            )
            molle_parts.append(m_obj)
    molle_obj = cu.join_objects(molle_parts, "Jax_LeftRig_OliveSideMOLLE")
    assign_mat_and_finish(molle_obj, mats["olive_webbing"], angle_deg=42.0, uv_scale=1.0)

    # 6. Gunmetal drain grommet centered on pouch bottom
    grom_obj = build_drain_grommet(
        "Jax_LeftRig_DrainGrommet",
        center=Vector((0.5 * (x_in + x_out), y_mid, z_lo - 0.0005)),
        outer_r=0.0085,
        inner_r=0.0045,
        height=0.0040,
        col=col,
    )
    assign_mat_and_finish(grom_obj, mats["gunmetal"], angle_deg=40.0, uv_scale=1.0)

    objs = [body_obj, flap_obj, fstrap_obj, fb_obj, molle_obj, grom_obj]
    all_ws = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
    stats = {
        "olive_pouch_min_x_m": round(min(p.x for p in all_ws), 5),
        "olive_pouch_max_x_m": round(max(p.x for p in all_ws), 5),
        "olive_pouch_y_span_m": [round(min(p.y for p in all_ws), 5), round(max(p.y for p in all_ws), 5)],
        "olive_pouch_z_span_m": [round(min(p.z for p in all_ws), 5), round(max(p.z for p in all_ws), 5)],
        "approx_size_cm": [
            round((max(p.z for p in all_ws) - min(p.z for p in all_ws)) * 100.0, 1),
            round((max(p.y for p in all_ws) - min(p.y for p in all_ws)) * 100.0, 1),
            round((max(p.x for p in all_ws) - min(p.x for p in all_ws)) * 100.0, 1),
        ],
    }
    return objs, stats


# ---------------------------------------------------------------------------
# 7. Character RIGHT (-X): Slim Matte-Charcoal Vertical Breaching/Mag Carrier
# ---------------------------------------------------------------------------

def build_right_slim_charcoal_carrier(
    x_panel_outer_abs: float,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[list[bpy.types.Object], dict]:
    """Build STRICTLY ONE slim narrow matte-charcoal vertical breaching/mag carrier on RIGHT (-X)."""
    side = -1.0
    x_in = -(x_panel_outer_abs - 0.0025)
    x_out = -(x_panel_outer_abs + 0.052)  # ~54 mm slim profile vs ~94 mm boxy olive pouch!
    y_lo, y_hi = -0.037, 0.045            # 82 mm narrow vertical carrier vs 154 mm olive pouch!
    z_lo, z_hi = 0.660, 0.844             # 184 mm tall vertical silhouette
    y_mid = 0.5 * (y_lo + y_hi)

    # 1. Slim vertical Cordura carrier housing
    body_obj = build_soft_beveled_pouch_body(
        "Jax_RightRig_SlimBody",
        x_inner=x_in,
        x_outer=x_out,
        y_lo=y_lo,
        y_hi=y_hi,
        z_lo=z_lo,
        z_hi=z_hi,
        side=side,
        belly_bulge_x=0.0030,
        belly_bulge_y=0.0022,
        bottom_sag_flare=0.025,
        corner_r=0.010,
        col=col,
    )
    assign_mat_and_finish(body_obj, mats["cordura_charcoal"], angle_deg=42.0, uv_scale=1.0)

    # 2. Inner polymer mag/breaching tool top insert peeking cleanly above rim (matches refs/back.jpg!)
    ins_bm = bmesh.new()
    ix_mid = 0.5 * (x_in + x_out) - 0.002
    _append_box_to_bm(ins_bm, Vector((ix_mid, y_mid, 0.848)), (0.036, 0.062, 0.048))
    # Subtle grip ridges on top sides
    for ry in (-0.018, 0.0, 0.018):
        _append_box_to_bm(ins_bm, Vector((ix_mid, y_mid + ry, 0.858)), (0.040, 0.006, 0.022))
    bmesh.ops.recalc_face_normals(ins_bm, faces=ins_bm.faces)
    ime = bpy.data.meshes.new("Jax_RightRig_SlimMagInsert")
    ins_bm.to_mesh(ime)
    ins_bm.free()
    ins_obj = bpy.data.objects.new("Jax_RightRig_SlimMagInsert", ime)
    col.objects.link(ins_obj)
    assign_mat_and_finish(ins_obj, mats["polymer_black"], angle_deg=36.0, uv_scale=1.0, bevel_width=0.0028, bevel_segments=2)

    # 3. Over-the-top arched retention webbing strap wrapping snugly over mag insert top
    f_pts = [
        Vector((x_in - 0.002, y_mid, 0.822)),
        Vector((x_in - 0.004, y_mid, 0.854)),
        Vector((x_in - 0.011, y_mid, 0.871)),
        Vector((ix_mid, y_mid, 0.8730)),
        Vector((x_out + 0.010, y_mid, 0.8705)),
        Vector((x_out - 0.002, y_mid, 0.854)),
        Vector((x_out - 0.005, y_mid, 0.824)),
        Vector((x_out - 0.006, y_mid, 0.785)),
        Vector((x_out - 0.004, y_mid, 0.700)),
    ]
    f_nrms = []
    for i in range(len(f_pts)):
        p0 = f_pts[max(0, i - 1)]
        p1 = f_pts[min(len(f_pts) - 1, i + 1)]
        t = (p1 - p0).normalized()
        n = Vector((-t.z, 0.0, t.x)).normalized()
        if n.z < 0 and i in (2, 3, 4):
            n = -n
        if n.x > 0 and i >= 6:
            n = -n
        f_nrms.append(n)
    flap_obj = _build_open_strap_sweep(
        "Jax_RightRig_SlimRetentionFlap", f_pts, f_nrms, [Vector((0.0, 1.0, 0.0))] * len(f_pts),
        _selvedge_profile(0.032, 0.0044, bevel=0.0008, edge_rib=0.00045), col,
    )
    assign_mat_and_finish(flap_obj, mats["webbing_charcoal"], angle_deg=42.0, uv_scale=1.0)

    # 4. Compact matte-black Fastex snap-buckle on outer (-X) face (Z ~= 0.768 m)
    rb_bm = bmesh.new()
    bc = Vector((x_out - 0.0085, y_mid, 0.768))
    _append_box_to_bm(rb_bm, bc + Vector((0.0005, 0.0, 0.011)), (0.0108, 0.038, 0.026))
    _append_box_to_bm(rb_bm, bc + Vector((0.0012, 0.0, -0.012)), (0.0094, 0.034, 0.020))
    for sy in (-0.0195, 0.0195):
        _append_box_to_bm(rb_bm, bc + Vector((0.0010, sy, -0.002)), (0.0088, 0.0062, 0.014))
    for sz in (-0.022, 0.023):
        _append_box_to_bm(rb_bm, bc + Vector((0.0022, 0.0, sz)), (0.0118, 0.038, 0.0068))
    bmesh.ops.recalc_face_normals(rb_bm, faces=rb_bm.faces)
    rb_me = bpy.data.meshes.new("Jax_RightRig_SlimFlapBuckle")
    rb_bm.to_mesh(rb_me)
    rb_bm.free()
    rb_obj = bpy.data.objects.new("Jax_RightRig_SlimFlapBuckle", rb_me)
    col.objects.link(rb_obj)
    assign_mat_and_finish(rb_obj, mats["polymer_black"], angle_deg=36.0, uv_scale=1.0, bevel_width=0.0008, bevel_segments=2)

    # 5. Front (-Y) AND Rear (+Y) compact matte-charcoal webbing retention bands (3 rows each side)
    molle_parts = []
    for side_y, yn, y_face in ((-1.0, Vector((0.0, -1.0, 0.0)), y_lo - 0.0018), (1.0, Vector((0.0, 1.0, 0.0)), y_hi + 0.0018)):
        for rz in (0.692, 0.736, 0.780):
            m_obj = cu.create_molle_strip(
                f"_tmp_rm_{side_y}_{rz:.3f}",
                start=Vector((x_in - 0.005, y_face, rz)),
                end=Vector((x_out + 0.004, y_face, rz)),
                normal=yn,
                bar_count=1,
                strip_height=0.020,
                strip_thick=0.0038,
                arch_lift=0.0024,
                col=col,
            )
            molle_parts.append(m_obj)
    molle_obj = cu.join_objects(molle_parts, "Jax_RightRig_SlimSideMOLLE")
    assign_mat_and_finish(molle_obj, mats["webbing_charcoal"], angle_deg=42.0, uv_scale=1.0)

    # 6. Gunmetal drain grommet centered at bottom
    grom_obj = build_drain_grommet(
        "Jax_RightRig_DrainGrommet",
        center=Vector((0.5 * (x_in + x_out), y_mid, z_lo - 0.0005)),
        outer_r=0.0072,
        inner_r=0.0038,
        height=0.0038,
        col=col,
    )
    assign_mat_and_finish(grom_obj, mats["gunmetal"], angle_deg=40.0, uv_scale=1.0)

    objs = [body_obj, ins_obj, flap_obj, rb_obj, molle_obj, grom_obj]
    all_ws = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
    stats = {
        "slim_carrier_min_x_m": round(min(p.x for p in all_ws), 5),
        "slim_carrier_max_x_m": round(max(p.x for p in all_ws), 5),
        "slim_carrier_y_span_m": [round(min(p.y for p in all_ws), 5), round(max(p.y for p in all_ws), 5)],
        "slim_carrier_z_span_m": [round(min(p.z for p in all_ws), 5), round(max(p.z for p in all_ws), 5)],
        "approx_size_cm": [
            round((max(p.z for p in all_ws) - min(p.z for p in all_ws)) * 100.0, 1),
            round((max(p.y for p in all_ws) - min(p.y for p in all_ws)) * 100.0, 1),
            round((max(p.x for p in all_ws) - min(p.x for p in all_ws)) * 100.0, 1),
        ],
    }
    return objs, stats


# ---------------------------------------------------------------------------
# 8. Strict BVH Clearance Audit (Vertex + 5x5 Bilinear Face Samples)
# ---------------------------------------------------------------------------

def audit_bvh_clearance(
    part_objs: Sequence[bpy.types.Object],
    target_bvh_fn,  # name -> (BVHTree, max_probe_r)
    center_fn_by_name,
) -> dict:
    """Measure vertex + 5x5 bilinear face-sample radial clearances vs per-side target BVH."""
    total_vpen = 0
    total_fpen = 0
    min_v_mm = 9999.0
    min_f_mm = 9999.0
    per_obj = {}

    for obj in part_objs:
        cfn = center_fn_by_name(obj.name)
        target_bvh, max_probe_r = target_bvh_fn(obj.name)
        me = obj.data
        vpen = 0
        fpen = 0
        ov_min = 9999.0
        of_min = 9999.0
        for v in me.vertices:
            p = obj.matrix_world @ v.co
            cx, cy = cfn(p.z)
            dx, dy = p.x - cx, p.y - cy
            r = math.hypot(dx, dy)
            if r < 1e-5:
                continue
            ux, uy = dx / r, dy / r
            orig = Vector((cx + ux * max_probe_r, cy + uy * max_probe_r, p.z))
            hit, _nrm, _idx, dist = target_bvh.ray_cast(orig, Vector((-ux, -uy, 0.0)), max_probe_r - 0.01)
            if hit is not None:
                clr_mm = (r - (max_probe_r - dist)) * 1000.0
                if clr_mm < ov_min:
                    ov_min = clr_mm
                if clr_mm < -0.05:
                    vpen += 1
        for poly in me.polygons:
            if len(poly.vertices) < 3:
                continue
            pts = [obj.matrix_world @ me.vertices[i].co for i in poly.vertices]
            for iu in range(5):
                u = iu / 4.0
                for iv in range(5):
                    vv = iv / 4.0
                    if len(pts) == 4:
                        q = (
                            pts[0] * ((1 - u) * (1 - vv))
                            + pts[1] * (u * (1 - vv))
                            + pts[2] * (u * vv)
                            + pts[3] * ((1 - u) * vv)
                        )
                    else:
                        a = u * (1 - vv)
                        b = vv
                        c = 1 - a - b
                        q = pts[0] * c + pts[1] * a + pts[2] * b
                    cx, cy = cfn(q.z)
                    dx, dy = q.x - cx, q.y - cy
                    r = math.hypot(dx, dy)
                    if r < 1e-5:
                        continue
                    ux, uy = dx / r, dy / r
                    orig = Vector((cx + ux * max_probe_r, cy + uy * max_probe_r, q.z))
                    hit, _nrm, _idx, dist = target_bvh.ray_cast(orig, Vector((-ux, -uy, 0.0)), max_probe_r - 0.01)
                    if hit is not None:
                        clr_mm = (r - (max_probe_r - dist)) * 1000.0
                        if clr_mm < of_min:
                            of_min = clr_mm
                        if clr_mm < -0.05:
                            fpen += 1
        total_vpen += vpen
        total_fpen += fpen
        if ov_min < min_v_mm:
            min_v_mm = ov_min
        if of_min < min_f_mm:
            min_f_mm = of_min
        per_obj[obj.name] = {
            "vert_pen": vpen,
            "face_5x5_pen": fpen,
            "min_vert_clr_mm": round(ov_min, 3) if ov_min < 9000 else None,
            "min_5x5_clr_mm": round(of_min, 3) if of_min < 9000 else None,
        }

    return {
        "total_vert_pen": total_vpen,
        "total_face_5x5_pen": total_fpen,
        "min_vert_clr_mm": round(min_v_mm, 3) if min_v_mm < 9000 else None,
        "min_5x5_clr_mm": round(min_f_mm, 3) if min_f_mm < 9000 else None,
        "per_object": per_obj,
    }


# ---------------------------------------------------------------------------
# 9. Main Pipeline
# ---------------------------------------------------------------------------

def append_ref_meshes(blend_path: Path, ref_col: bpy.types.Collection, keep_names: set[str] | None = None) -> list[bpy.types.Object]:
    out = []
    with bpy.data.libraries.load(str(blend_path), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if (keep_names is None or n in keep_names)]
    for o in dt.objects:
        if o is None or o.type != "MESH":
            continue
        ref_col.objects.link(o)
        out.append(o)
    return out


def main() -> None:
    cu.reset_scene(enable_extensions=False)
    m2 = json.loads(UNIFORM_META.read_text(encoding="utf-8"))
    crotch_z = float(m2["crotch_outer_z_m"])

    # Load read-only reference meshes into temporary _RefContext for exact BVH conformation
    ref_col = cu.ensure_collection("_RefContext")
    uniform_objs = append_ref_meshes(UNIFORM_BLEND, ref_col)
    base_objs = append_ref_meshes(BASE_BODY_BLEND, ref_col, keep_names={"Jax_BaseBody"})

    bvh_uniform = cu.build_bvh_from_objects(uniform_objs, evaluated=True)
    bvh_base = cu.build_bvh_from_objects(base_objs, evaluated=True)
    bvh_uniform_L = build_side_bvh(uniform_objs, +1.0, evaluated=True)
    bvh_uniform_R = build_side_bvh(uniform_objs, -1.0, evaluated=True)
    bvh_base_L = build_side_bvh(base_objs, +1.0, evaluated=True)
    bvh_base_R = build_side_bvh(base_objs, -1.0, evaluated=True)
    bvh_targets = [bvh_uniform, bvh_base]
    bvh_targets_L = [bvh_uniform_L, bvh_base_L]
    bvh_targets_R = [bvh_uniform_R, bvh_base_R]

    # Build packed PBR materials
    mats = {
        "olive_cordura": build_pbr_tex_material(
            "Mat_Jax_Olive_Cordura", "cordura_olive", world_tile_m=0.16,
            metallic=0.0, specular_ior=0.35, coat_weight=0.0, coat_roughness=0.45,
            normal_strength=1.05, ao_dark=0.48, ao_dist=0.055, scalar_rough_default=0.84,
        ),
        "olive_webbing": build_pbr_tex_material(
            "Mat_Jax_Olive_Webbing", "cordura_olive_webbing", world_tile_m=0.10,
            metallic=0.0, specular_ior=0.35, coat_weight=0.0, coat_roughness=0.45,
            normal_strength=1.00, ao_dark=0.45, ao_dist=0.04, scalar_rough_default=0.85,
        ),
        "cordura_charcoal": build_pbr_tex_material(
            "Mat_Jax_Belt_CorduraCharcoal", "cordura_charcoal", world_tile_m=0.16,
            metallic=0.0, specular_ior=0.36, coat_weight=0.0, coat_roughness=0.45,
            normal_strength=1.05, ao_dark=0.48, ao_dist=0.055, scalar_rough_default=0.82,
        ),
        "webbing_charcoal": build_pbr_tex_material(
            "Mat_Jax_Belt_WebbingCharcoal", "webbing_molle_charcoal", world_tile_m=0.12,
            metallic=0.0, specular_ior=0.34, coat_weight=0.0, coat_roughness=0.45,
            normal_strength=1.10, ao_dark=0.45, ao_dist=0.045, scalar_rough_default=0.86,
        ),
        "polymer_black": build_pbr_tex_material(
            "Mat_Jax_Belt_PolymerBlack", "polymer_buckle_black", world_tile_m=0.06,
            metallic=0.04, specular_ior=0.50, coat_weight=0.08, coat_roughness=0.34,
            normal_strength=0.85, ao_dark=0.42, ao_dist=0.03, scalar_rough_default=0.52,
        ),
        "gunmetal": build_pbr_tex_material(
            "Mat_Jax_Hardware_Gunmetal", "grommet_gunmetal", world_tile_m=0.04,
            metallic=0.86, specular_ior=0.55, coat_weight=0.0, coat_roughness=0.30,
            normal_strength=0.80, ao_dark=0.35, ao_dist=0.02, scalar_rough_default=0.36,
        ),
    }

    part_col = cu.ensure_collection(COLLECTION_NAME)
    leg_L_fn = _make_leg_center_fn(m2["suit_thigh_slices_L"])
    leg_R_fn = _make_leg_center_fn(m2["suit_thigh_slices_R"])

    # A. Heavy matte-charcoal tactical waist duty belt
    belt_info = build_waist_duty_belt(part_col, bvh_targets, mats)

    # B. Twin horizontal thigh straps & hangers (exact mirror L <-> R, strictly per-side BVH!)
    # Upper Z_center=0.740 (outer 0.734, inner 0.746; w=0.034 -> top 0.763 < crotch 0.77507 m!)
    # Lower Z_center=0.680 (outer 0.674, inner 0.686; w=0.034 -> bot 0.657 > knee cap 0.650 m!)
    l_up_objs, l_up_st = build_thigh_strap_and_hardware("Jax_LeftRig_ThighUpper", +1.0, 0.740, 0.006, 0.034, leg_L_fn, bvh_targets_L, part_col, mats)
    l_lo_objs, l_lo_st = build_thigh_strap_and_hardware("Jax_LeftRig_ThighLower", +1.0, 0.680, 0.006, 0.034, leg_L_fn, bvh_targets_L, part_col, mats)
    r_up_objs, r_up_st = build_thigh_strap_and_hardware("Jax_RightRig_ThighUpper", -1.0, 0.740, 0.006, 0.034, leg_R_fn, bvh_targets_R, part_col, mats)
    r_lo_objs, r_lo_st = build_thigh_strap_and_hardware("Jax_RightRig_ThighLower", -1.0, 0.680, 0.006, 0.034, leg_R_fn, bvh_targets_R, part_col, mats)

    # Hangers & curved backing panels (LEFT wider for boxy olive pouch, RIGHT narrower for slim carrier!)
    l_hang_objs, l_pin, l_pout = build_hanger_and_backpanel(
        "Jax_LeftRig", +1.0, 0.654, 0.846, -0.078, 0.088, belt_info, leg_L_fn, bvh_targets_L, part_col, mats
    )
    r_hang_objs, r_pin, r_pout = build_hanger_and_backpanel(
        "Jax_RightRig", -1.0, 0.654, 0.846, -0.052, 0.060, belt_info, leg_R_fn, bvh_targets_R, part_col, mats
    )

    # C. Asymmetric outer pouches (STRICT 4/4-view consensus!)
    l_pouch_objs, l_pouch_stats = build_left_olive_demolition_pouch(l_pout, part_col, mats)
    r_carrier_objs, r_carrier_stats = build_right_slim_charcoal_carrier(r_pout, part_col, mats)

    all_part_objs = [o for o in part_col.objects if o.type == "MESH"]

    # Center function & per-side BVH dispatcher for clearance audit
    def _cfn(name: str):
        if name.startswith("Jax_DutyBelt_"):
            return lambda _z: (0.0, 0.0)
        if name.startswith("Jax_LeftRig_Hanger") or name.startswith("Jax_LeftRig_BeltCuff"):
            return lambda z: (0.0, 0.0) if z > 0.87 else leg_L_fn(z)
        if name.startswith("Jax_RightRig_Hanger") or name.startswith("Jax_RightRig_BeltCuff"):
            return lambda z: (0.0, 0.0) if z > 0.87 else leg_R_fn(z)
        if name.startswith("Jax_LeftRig_"):
            return leg_L_fn
        return leg_R_fn

    def _u_bvh_fn(name: str):
        if name.startswith("Jax_DutyBelt_") or "BeltCuff" in name or "Hanger" in name:
            return bvh_uniform, 0.45
        if name.startswith("Jax_LeftRig_"):
            return bvh_uniform_L, 0.34
        return bvh_uniform_R, 0.34

    def _b_bvh_fn(name: str):
        if name.startswith("Jax_DutyBelt_") or "BeltCuff" in name or "Hanger" in name:
            return bvh_base, 0.45
        if name.startswith("Jax_LeftRig_"):
            return bvh_base_L, 0.34
        return bvh_base_R, 0.34

    audit_uniform = audit_bvh_clearance(all_part_objs, _u_bvh_fn, _cfn)
    audit_base = audit_bvh_clearance(all_part_objs, _b_bvh_fn, _cfn)

    # Remove temporary _RefContext completely & purge ALL orphan ref meshes/materials/images
    for o in list(ref_col.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.collections.remove(ref_col)
    for _ in range(4):
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    # Ensure ALL remaining images are packed
    bpy.ops.file.pack_all()

    # Collect mesh/material/asymmetry audit stats
    left_all_ws = [o.matrix_world @ v.co for o in all_part_objs if o.name.startswith("Jax_LeftRig_") for v in o.data.vertices]
    right_all_ws = [o.matrix_world @ v.co for o in all_part_objs if o.name.startswith("Jax_RightRig_") for v in o.data.vertices]

    mesh_stats = {}
    tot_v = tot_p = tot_nm = tot_za = tot_lv = tot_ng12 = 0
    for o in sorted(all_part_objs, key=lambda x: x.name):
        bm = bmesh.new()
        bm.from_mesh(o.data)
        nm = sum(1 for e in bm.edges if not e.is_manifold)
        za = sum(1 for f in bm.faces if f.calc_area() <= 1e-8)
        lv = sum(1 for v in bm.verts if not v.link_edges)
        ng12 = sum(1 for f in bm.faces if len(f.verts) > 12)
        nv = len(bm.verts)
        np_ = len(bm.faces)
        bm.free()
        tot_v += nv
        tot_p += np_
        tot_nm += nm
        tot_za += za
        tot_lv += lv
        tot_ng12 += ng12
        ws = [o.matrix_world @ v.co for v in o.data.vertices]
        mesh_stats[o.name] = {
            "verts": nv, "polys": np_,
            "nm": nm, "za": za, "lv": lv, "ngons_gt12": ng12,
            "scale": [round(s, 5) for s in o.scale],
            "materials": [m.name for m in o.data.materials if m],
            "x_span_m": [round(min(p.x for p in ws), 5), round(max(p.x for p in ws), 5)],
            "y_span_m": [round(min(p.y for p in ws), 5), round(max(p.y for p in ws), 5)],
            "z_span_m": [round(min(p.z for p in ws), 5), round(max(p.z for p in ws), 5)],
        }

    mat_audit = {}
    for m in sorted(bpy.data.materials, key=lambda x: x.name):
        if m.users == 0:
            continue
        bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        mat_audit[m.name] = {
            "sheen_weight": round(float(bsdf.inputs["Sheen Weight"].default_value), 4),
            "roughness_default": round(float(bsdf.inputs["Roughness"].default_value), 4),
            "coat_roughness": round(float(bsdf.inputs["Coat Roughness"].default_value), 4),
            "metallic": round(float(bsdf.inputs["Metallic"].default_value), 4),
            "emission_sampling": getattr(m.cycles, "emission_sampling", None),
        }

    unpacked = [img.name for img in bpy.data.images if img.source == "FILE" and img.packed_file is None]

    meta = {
        "part": "05_belt_thigh_rigs_pouches",
        "collection": COLLECTION_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "crotch_outer_z_m_ref": crotch_z,
        "belt": {k: v for k, v in belt_info.items() if k not in ("env_fn",)},
        "asymmetry_bounds": {
            "olive_pouch_min_x": l_pouch_stats["olive_pouch_min_x_m"],
            "olive_pouch_max_x": l_pouch_stats["olive_pouch_max_x_m"],
            "olive_pouch_y_span_m": l_pouch_stats["olive_pouch_y_span_m"],
            "olive_pouch_z_span_m": l_pouch_stats["olive_pouch_z_span_m"],
            "olive_pouch_size_cm_zyx": l_pouch_stats["approx_size_cm"],
            "slim_carrier_min_x": r_carrier_stats["slim_carrier_min_x_m"],
            "slim_carrier_max_x": r_carrier_stats["slim_carrier_max_x_m"],
            "slim_carrier_y_span_m": r_carrier_stats["slim_carrier_y_span_m"],
            "slim_carrier_z_span_m": r_carrier_stats["slim_carrier_z_span_m"],
            "slim_carrier_size_cm_zyx": r_carrier_stats["approx_size_cm"],
            "left_rig_min_x": round(min(p.x for p in left_all_ws), 5),
            "right_rig_max_x": round(max(p.x for p in right_all_ws), 5),
        },
        "thigh_straps": {
            "left_upper": l_up_st,
            "left_lower": l_lo_st,
            "right_upper": r_up_st,
            "right_lower": r_lo_st,
            "upper_below_crotch_mm": round((crotch_z - max(l_up_st["z_span_m"][1], r_up_st["z_span_m"][1])) * 1000.0, 2),
            "lower_above_knee_cap_0650_mm": round((min(l_lo_st["z_span_m"][0], r_lo_st["z_span_m"][0]) - 0.650) * 1000.0, 2),
        },
        "bvh_clearance_vs_02_uniform": audit_uniform,
        "bvh_clearance_vs_00_base_body": audit_base,
        "totals": {
            "objects": len(all_part_objs),
            "verts": tot_v,
            "polys": tot_p,
            "nm": tot_nm,
            "za": tot_za,
            "lv": tot_lv,
            "ngons_gt12": tot_ng12,
        },
        "materials_audit": mat_audit,
        "unpacked_images": unpacked,
        "mesh_stats": mesh_stats,
    }

    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    print(
        f"[build05] SAVED {OUT_BLEND} | objs={len(all_part_objs)} v={tot_v} p={tot_p} "
        f"nm={tot_nm} za={tot_za} lv={tot_lv} ng12={tot_ng12} unpacked={len(unpacked)}",
        flush=True,
    )
    print(
        f"[build05] ASYMMETRY: olive_min_x={meta['asymmetry_bounds']['olive_pouch_min_x']} "
        f"olive_size_cm={meta['asymmetry_bounds']['olive_pouch_size_cm_zyx']} | "
        f"slim_max_x={meta['asymmetry_bounds']['slim_carrier_max_x']} "
        f"slim_size_cm={meta['asymmetry_bounds']['slim_carrier_size_cm_zyx']}",
        flush=True,
    )
    print(
        f"[build05] BVH vs 02: vpen={audit_uniform['total_vert_pen']} fpen={audit_uniform['total_face_5x5_pen']} "
        f"min_v_mm={audit_uniform['min_vert_clr_mm']} min_f_mm={audit_uniform['min_5x5_clr_mm']}",
        flush=True,
    )
    print(
        f"[build05] BVH vs 00: vpen={audit_base['total_vert_pen']} fpen={audit_base['total_face_5x5_pen']} "
        f"min_v_mm={audit_base['min_vert_clr_mm']} min_f_mm={audit_base['min_5x5_clr_mm']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
