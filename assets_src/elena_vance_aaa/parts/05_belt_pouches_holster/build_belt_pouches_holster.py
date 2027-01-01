"""Build Wave 2B Part 05 — Olive/Charcoal Duty Belt, 4x 12ga Shotgun Shells, Asymmetric Pouches
& EMPTY Drop-Leg Subload Holster for #02 Elena 'Sentry' Vance (1.740 m, STRICTLY WEAPONLESS).

Blender 5.3.1 coordinates:
  -Y = FORWARD, +Y = BACK, +Z = UP, +X = Character LEFT, -X = Character RIGHT.

Strict 4/4-view asymmetry & weaponless contract:
  1. Single Wide Olive/Charcoal Duty Belt (`mixamorig:Hips` = 1.0):
     - Padded olive-drab Cordura liner (Z = [1.014, 1.074 m]) hugging Part 02 waistband,
       belt loops & waist button cleanly (0 vert / 0 5x5 face BVH pen).
     - Heavy ribbed olive-charcoal outer webbing (42 mm), centered matte-black Fastex
       side-release buckle at X=0, snug belt keepers, and rear dual-row gunmetal grommet
       eyelets (2x2) with dark recessed centers matching refs/back.jpg.
  2. Character RIGHT (-X, viewer LEFT in front view):
     - FRONT-RIGHT (-X): EXACTLY 4 vertical 12-gauge shotgun shells in a dark charcoal
       elastic 4-loop carrier on a curved Cordura backplate — gleaming BRASS rims/heads UP (+Z),
       crimson-red fluted polymer hulls exposed BELOW the elastic band!
     - BACK-RIGHT (-X): Compact centered snap-button lumbar flap pouch just right of center
       + outer-right hip utility pouch (refs/back.jpg).
     - RIGHT THIGH (-X, `mixamorig:RightUpLeg` = 1.0 rigid): EMPTY olive-drab vertical
       MOLLE drop-leg subload holster (real hollow double-walled open cavity, ZERO pistol!),
       curved top elastic retention bail loop, vertical buckled belt drop-hanger connecting
       flush to belt cuff (ZERO air gap!), and TWO parallel horizontal olive thigh straps
       with twin matte-black Fastex buckles across front of right thigh & rear tri-glides.
  3. Character LEFT (+X, viewer RIGHT in front view):
     - FRONT-LEFT (+X): 3 tall narrow olive-drab flap magazine pouches side-by-side wrapping
       front-left belt + subtle dark capped decon canister/strobe tucked behind mag cluster
       + wider rear-left hip utility pouch (refs/front.jpg, left_profile.jpg, back.jpg).
     - LEFT THIGH (+X): ZERO holster, ZERO thigh straps (completely clear for Part 02 cargo pockets!).

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/elena_vance_aaa/parts/05_belt_pouches_holster/build_belt_pouches_holster.py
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
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
TEX_DIR = PART_DIR / "textures"
SUIT_BLEND = ASSET_DIR / "parts" / "02_cbrn_suit_jacket_pants" / "cbrn_suit_jacket_pants.blend"
SUIT_META = ASSET_DIR / "parts" / "02_cbrn_suit_jacket_pants" / "metadata.json"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUT_BLEND = PART_DIR / "belt_pouches_holster.blend"
OUT_META = PART_DIR / "metadata.json"

COLLECTION_NAME = "PART_BELT_POUCHES_HOLSTER"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Packed PNG PBR Material Builders (OpenGL +Y normals, sheen=0, r>=0.045)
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
    ao_dist: float = 0.045,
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
# 2. Manifold Mesh, UV, Smooth & BVH Conformation Helpers
# ---------------------------------------------------------------------------

def assign_box_uv_meters(obj: bpy.types.Object, uv_scale: float = 1.0) -> None:
    """Metric triplanar box UV0 so weave/brush scale is uniform across every surface."""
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
    apply_custom_uv: bool = True,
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
        mod.angle_limit = math.radians(36.0)
        mod.use_clamp_overlap = True
        bpy.ops.object.modifier_apply(modifier=mod.name)

    cu.sanitize_mesh(obj, merge_dist=1e-5, apply_scale=True, remove_unused_materials=False)
    if apply_custom_uv:
        assign_box_uv_meters(obj, uv_scale=uv_scale)
    cu.apply_smooth_by_angle(obj, angle_deg=angle_deg, weighted_normal=False)

    obj.data.materials.clear()
    obj.data.materials.append(mat)
    obj.data.name = obj.name
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return obj


def _periodic_gauss_smooth(vals: list[float], sigma: float = 1.4) -> list[float]:
    n = len(vals)
    rad = max(1, int(math.ceil(sigma * 2.5)))
    k = [math.exp(-0.5 * (i / sigma) ** 2) for i in range(-rad, rad + 1)]
    kt = sum(k)
    k = [w / kt for w in k]
    return [sum(vals[(i + j) % n] * w for j, w in enumerate(k, start=-rad)) for i in range(n)]


def _linear_gauss_smooth(vals: list[float], sigma: float = 1.3) -> list[float]:
    n = len(vals)
    rad = max(1, int(math.ceil(sigma * 2.5)))
    out = []
    for i in range(n):
        s = wt = 0.0
        for j in range(-rad, rad + 1):
            idx = max(0, min(n - 1, i + j))
            w = math.exp(-0.5 * (j / sigma) ** 2)
            s += vals[idx] * w
            wt += w
        out.append(s / wt)
    return out


def _selvedge_profile(
    width: float, thickness: float, bevel: float = 0.0009, edge_rib: float = 0.00055
) -> list[tuple[float, float]]:
    hw = width * 0.5
    b = min(bevel, thickness * 0.35, width * 0.12)
    rib_w = min(width * 0.14, 0.0040)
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


def _build_closed_ribbon_ring(
    name: str,
    centers: Sequence[Vector],
    out_normals: Sequence[Vector],
    up_vecs: Sequence[Vector],
    profile_uv: Sequence[tuple[float, float]],
    col: bpy.types.Collection,
) -> bpy.types.Object:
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


def _append_box_to_bm(
    bm: bmesh.types.BMesh,
    center: Vector,
    size_xyz: tuple[float, float, float],
    rot: Matrix | None = None,
) -> None:
    sx, sy, sz = size_xyz
    xf = (
        Matrix.Translation(center)
        @ (rot.to_4x4() if rot is not None else Matrix.Identity(4))
        @ Matrix.Diagonal((sx, sy, sz, 1.0))
    )
    bmesh.ops.create_cube(bm, size=1.0, matrix=xf)


def _append_curved_slab(
    bm: bmesh.types.BMesh,
    frame_fn,
    theta_center: float,
    ds_dth: float,
    u0_m: float,
    u1_m: float,
    w0_m: float,
    w1_m: float,
    r0_m: float,
    r1_m: float,
    rad_offset: float,
    nu: int = 3,
) -> None:
    rings = []
    for i in range(nu + 1):
        uu = u0_m + (u1_m - u0_m) * (i / nu)
        th = theta_center + uu / ds_dth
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


def _frame_ds_dth(frame_fn, theta_center: float) -> float:
    dp = frame_fn(theta_center + 0.01)[0] - frame_fn(theta_center - 0.01)[0]
    return max(0.05, dp.length / 0.02)


def build_curved_fastex_buckle(
    name: str,
    frame_fn,
    theta_center: float,
    strap_width: float,
    buckle_len: float,
    buckle_thick: float,
    rad_offset: float,
    col: bpy.types.Collection,
    include_ears: bool = True,
) -> bpy.types.Object:
    """Solid manifold curved ITW/Fastex side-release buckle hugging a strap arc."""
    ds_dth = _frame_ds_dth(frame_fn, theta_center)
    bm = bmesh.new()
    hl = buckle_len * 0.5
    hw = strap_width * 0.5 + 0.0042
    t_in = -0.0004
    t_out = buckle_thick
    bar_l = buckle_len * 0.14

    def s(u0, u1, w0, w1, r0, r1, nu=2):
        _append_curved_slab(bm, frame_fn, theta_center, ds_dth, u0, u1, w0, w1, r0, r1, rad_offset, nu=nu)

    # Outer webbing loop bars
    s(-hl, -hl + bar_l, -hw, hw, t_in, t_out * 0.90, 2)
    s(hl - bar_l, hl, -hw, hw, t_in, t_out * 0.90, 2)
    # Continuous backing plate joining male/female solidly
    s(-hl + bar_l * 0.6, hl - bar_l * 0.6, -hw * 0.90, hw * 0.90, t_in, t_out * 0.42, 4)
    # Female rails + arched hood
    s(-hl + bar_l * 0.6, 0.0022, -hw, -hw + 0.0064, t_out * 0.30, t_out * 0.98, 3)
    s(-hl + bar_l * 0.6, 0.0022, hw - 0.0064, hw, t_out * 0.30, t_out * 0.98, 3)
    s(-hl + bar_l * 0.8, 0.0032, -hw * 0.72, hw * 0.72, t_out * 0.42, t_out * 1.06, 3)
    s(-0.0020, 0.0042, -hw * 0.88, hw * 0.88, t_out * 0.42, t_out * 1.10, 2)
    # Male prong ears + grip ribs
    if include_ears:
        s(-0.0038, hl * 0.42, -hw - 0.0026, -hw + 0.0050, t_out * 0.20, t_out * 0.92, 2)
        s(-0.0038, hl * 0.42, hw - 0.0050, hw + 0.0026, t_out * 0.20, t_out * 0.92, 2)
        for ru in (-0.001, 0.006, 0.012):
            if ru < hl * 0.40:
                s(ru, ru + 0.0026, -hw - 0.0039, -hw - 0.0014, t_out * 0.24, t_out * 0.86, 1)
                s(ru, ru + 0.0026, hw + 0.0014, hw + 0.0039, t_out * 0.24, t_out * 0.86, 1)
    # Center stiffening tongue & end cap
    s(0.0020, hl - bar_l * 0.6, -hw * 0.44, hw * 0.44, t_out * 0.36, t_out * 0.98, 3)
    s(hl * 0.56, hl - bar_l * 0.3, -hw * 0.96, hw * 0.96, t_out * 0.32, t_out * 0.96, 2)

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
    ds_dth = _frame_ds_dth(frame_fn, theta_center)
    bm = bmesh.new()
    hw = strap_width * 0.5 + 0.0036

    def s(u0, u1, w0, w1, r0, r1, nu=1):
        _append_curved_slab(bm, frame_fn, theta_center, ds_dth, u0, u1, w0, w1, r0, r1, rad_offset, nu=nu)

    s(-0.014, -0.0095, -hw, hw, -0.0004, 0.0072, 1)
    s(0.0095, 0.014, -hw, hw, -0.0004, 0.0072, 1)
    s(-0.0024, 0.0024, -hw * 0.96, hw * 0.96, 0.0026, 0.0076, 1)
    s(-0.013, 0.013, -hw, -hw + 0.0044, -0.0004, 0.0072, 2)
    s(-0.013, 0.013, hw - 0.0044, hw, -0.0004, 0.0072, 2)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    col.objects.link(obj)
    return obj


def build_side_bvh(objs: Sequence[bpy.types.Object], side_sign: float, evaluated: bool = True) -> BVHTree:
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
            fv = []
            for vi in poly.vertices:
                if vi not in vmap:
                    vmap[vi] = bm.verts.new(mw @ me.vertices[vi].co)
                fv.append(vmap[vi])
            try:
                bm.faces.new(fv)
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
    dvec = Vector((-dx, -dy, 0.0))
    for z in z_samples:
        orig = Vector((ox + dx * start_r, oy + dy * start_r, z))
        for bvh in bvh_list:
            hit, _nrm, _idx, dist = bvh.ray_cast(orig, dvec, start_r - max_inner_r)
            if hit is not None:
                r = start_r - dist
                if r > r_max:
                    r_max = r
    return r_max


def _enforce_obj_outside_bvh_radial(
    obj: bpy.types.Object,
    bvh_list: Sequence[BVHTree],
    center_xy_fn,
    min_clearance_m: float = 0.0020,
    passes: int = 4,
    start_r: float = 0.38,
) -> None:
    me = obj.data
    for _ in range(passes):
        moved = 0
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
            rh_max = -1.0
            for bvh in bvh_list:
                hit, _nrm, _idx, dist = bvh.ray_cast(orig, dvec, start_r - 0.01)
                if hit is not None:
                    rh_max = max(rh_max, start_r - dist)
            if rh_max > 0.0 and r < rh_max + min_clearance_m:
                nr = rh_max + min_clearance_m
                p.x = cx + ux * nr
                p.y = cy + uy * nr
                moved += 1
        for poly in me.polygons:
            if len(poly.vertices) < 3:
                continue
            vids = list(poly.vertices)
            pa = [me.vertices[i].co.copy() for i in vids]
            need = 0.0
            for iu in range(5):
                u = iu / 4.0
                for iv in range(5):
                    vv = iv / 4.0
                    if len(pa) == 4:
                        q = (
                            pa[0] * ((1 - u) * (1 - vv))
                            + pa[1] * (u * (1 - vv))
                            + pa[2] * (u * vv)
                            + pa[3] * ((1 - u) * vv)
                        )
                    else:
                        a = u * (1 - vv)
                        b = vv
                        c = 1 - a - b
                        q = pa[0] * c + pa[1] * a + pa[2] * b
                    cx, cy = center_xy_fn(q.z)
                    dx, dy = q.x - cx, q.y - cy
                    r = math.hypot(dx, dy)
                    if r < 1e-5:
                        continue
                    ux, uy = dx / r, dy / r
                    orig = Vector((cx + ux * start_r, cy + uy * start_r, q.z))
                    dvec = Vector((-ux, -uy, 0.0))
                    rh_max = -1.0
                    for bvh in bvh_list:
                        hit, _nrm, _idx, dist = bvh.ray_cast(orig, dvec, start_r - 0.01)
                        if hit is not None:
                            rh_max = max(rh_max, start_r - dist)
                    if rh_max > 0.0 and r < rh_max + min_clearance_m:
                        need = max(need, (rh_max + min_clearance_m) - r)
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
        if moved == 0:
            break
    me.update()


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


def _step_theta_by_arc(frame_fn, theta_start: float, arc_m: float, steps: int = 40) -> float:
    """Walk along waist perimeter by signed arc length `arc_m`."""
    th = theta_start
    dt = math.copysign(0.005, arc_m)
    goal = abs(arc_m)
    acc = 0.0
    p_prev = frame_fn(th)[0]
    for _ in range(steps * 40):
        th_next = th + dt
        p_next = frame_fn(th_next)[0]
        seg = (p_next - p_prev).length
        if acc + seg >= goal:
            frac = (goal - acc) / max(1e-8, seg)
            return th + dt * frac
        acc += seg
        th = th_next
        p_prev = p_next
    return th


def _step_theta_by_outer_dist(frame_fn, radial_out_m: float, theta_start: float, sign: float, target_dist_m: float) -> float:
    """Walk along waist in direction `sign` (+1/-1) until Euclidean distance at `radial_out_m` equals target_dist_m."""
    p0, n0, _ = frame_fn(theta_start)
    anchor = Vector((p0.x, p0.y, 0.0)) + n0 * radial_out_m
    th = theta_start
    dt = math.copysign(0.002, sign)
    for _ in range(1000):
        th_n = th + dt
        pn, nn, _ = frame_fn(th_n)
        pos = Vector((pn.x, pn.y, 0.0)) + nn * radial_out_m
        if (pos - anchor).length >= target_dist_m:
            return th_n
        th = th_n
    return th


# ---------------------------------------------------------------------------
# 3. Single Wide Olive/Charcoal Duty Belt + Rear 2x2 Gunmetal Grommets
# ---------------------------------------------------------------------------

def build_waist_duty_belt(
    col: bpy.types.Collection,
    bvh_targets: Sequence[BVHTree],
    mats: dict[str, bpy.types.Material],
) -> dict:
    n_ang = 96
    z_lo, z_hi = 1.014, 1.074  # 60 mm padded battle-belt liner hugging Part 02 waistband [1.018, 1.072]
    z_mid = 0.5 * (z_lo + z_hi)
    z_samples = [1.010, 1.016, 1.024, 1.036, 1.044, 1.052, 1.062, 1.070, 1.074]
    origin_xy = (0.0, 0.0)

    raw_r = []
    for i in range(n_ang):
        th = 2.0 * math.pi * i / n_ang
        r = _ray_max_radius(bvh_targets, origin_xy, th, z_samples, start_r=0.45, max_inner_r=0.05)
        raw_r.append(max(0.10, r))

    sm = _periodic_gauss_smooth(raw_r, sigma=1.8)
    r_env = []
    for i in range(n_ang):
        im = (n_ang // 2 - i) % n_ang
        r_env.append(max(raw_r[i], raw_r[im], sm[i], sm[im]) + 0.0026)

    def env_fn(theta: float) -> tuple[Vector, Vector, Vector]:
        t = (theta % (2.0 * math.pi)) / (2.0 * math.pi) * n_ang
        i0 = int(math.floor(t)) % n_ang
        i1 = (i0 + 1) % n_ang
        f = t - math.floor(t)
        r = r_env[i0] * (1.0 - f) + r_env[i1] * f
        c, s = math.cos(theta), math.sin(theta)
        dth = 0.02
        def _p(tt):
            tf = (tt % (2.0 * math.pi)) / (2.0 * math.pi) * n_ang
            j0 = int(math.floor(tf)) % n_ang
            j1 = (j0 + 1) % n_ang
            ff = tf - math.floor(tf)
            rr = r_env[j0] * (1.0 - ff) + r_env[j1] * ff
            return Vector((math.cos(tt) * rr, math.sin(tt) * rr, z_mid))
        tang = (_p(theta + dth) - _p(theta - dth)).normalized()
        out_n = Vector((tang.y, -tang.x, 0.0)).normalized()
        if out_n.x * c + out_n.y * s < 0:
            out_n = -out_n
        return Vector((c * r, s * r, z_mid)), out_n, Vector((0.0, 0.0, 1.0))

    centers, normals, ups = [], [], []
    for i in range(n_ang):
        p, n, u = env_fn(2.0 * math.pi * i / n_ang)
        centers.append(p)
        normals.append(n)
        ups.append(u)

    pad_t = 0.0068
    web_t = 0.0046
    pad_prof = _selvedge_profile(z_hi - z_lo, pad_t, bevel=0.0022, edge_rib=0.0010)
    pad_obj = _build_closed_ribbon_ring("Elena_DutyBelt_Padding", centers, normals, ups, pad_prof, col)
    _enforce_obj_outside_bvh_radial(pad_obj, bvh_targets, lambda _z: origin_xy, min_clearance_m=0.0020)
    assign_mat_and_finish(pad_obj, mats["cordura_olive"], angle_deg=44.0)

    # Outer 42 mm heavy olive-charcoal ribbed webbing ending cleanly inside centered front buckle
    th_front = -math.pi * 0.5
    gap_half = 0.145
    n_web = 90
    web_pts, web_nrms, web_ups = [], [], []
    for i in range(n_web + 1):
        u = i / n_web
        th = (th_front + gap_half) + u * (2.0 * math.pi - 2.0 * gap_half)
        p, n, up = env_fn(th)
        web_pts.append(p + n * (pad_t - 0.0005))
        web_nrms.append(n)
        web_ups.append(up)
    web_prof = _selvedge_profile(0.042, web_t, bevel=0.0009, edge_rib=0.0006)
    web_obj = _build_open_strap_sweep("Elena_DutyBelt_Webbing", web_pts, web_nrms, web_ups, web_prof, col)
    assign_mat_and_finish(web_obj, mats["webbing_olive"], angle_deg=42.0)

    # Centered matte-black Fastex side-release buckle at X = 0.000000
    buckle_obj = build_curved_fastex_buckle(
        "Elena_DutyBelt_Buckle",
        env_fn,
        theta_center=th_front,
        strap_width=0.044,
        buckle_len=0.066,
        buckle_thick=0.0115,
        rad_offset=pad_t - 0.0006,
        col=col,
        include_ears=True,
    )
    assign_mat_and_finish(buckle_obj, mats["polymer_black"], angle_deg=36.0, bevel_width=0.0008, bevel_segments=2)

    # Snug belt keepers visible matching refs/front.jpg & refs/back.jpg
    keeper_deg = [-110.0, -70.0, 56.0, 140.0]
    kbm = bmesh.new()
    for deg in keeper_deg:
        pc, nc, uc = env_fn(math.radians(deg))
        tang = uc.cross(nc).normalized()
        rot = Matrix((nc, tang, uc)).transposed()
        kw = 0.018 if abs(deg - 56.0) < 2.0 else 0.014
        _append_box_to_bm(kbm, pc + nc * (pad_t + web_t - 0.0004 + 0.0022), (0.0044, kw, 0.061), rot=rot)
        tab_d = pad_t + web_t + 0.0036
        for sz in (-0.0290, 0.0290):
            _append_box_to_bm(kbm, pc + nc * (tab_d * 0.5 + 0.0002) + uc * sz, (tab_d, kw, 0.0052), rot=rot)
    bmesh.ops.recalc_face_normals(kbm, faces=kbm.faces)
    kme = bpy.data.meshes.new("Elena_DutyBelt_Keepers")
    kbm.to_mesh(kme)
    kbm.free()
    keepers_obj = bpy.data.objects.new("Elena_DutyBelt_Keepers", kme)
    col.objects.link(keepers_obj)
    assign_mat_and_finish(keepers_obj, mats["webbing_olive"], angle_deg=38.0, bevel_width=0.0006, bevel_segments=1)

    # Rear dual-row metal grommet eyelets (2 rows x 2 columns = 4 flanged eyelets matching refs/back.jpg!)
    grom_deg_cols = [74.0, 96.0]  # viewer left (+X) & just left-of-lumbar-pouch on open rear belt
    grom_dz_rows = [-0.013, 0.013]  # Z = 1.031, 1.057 m
    gbm = bmesh.new()
    dbm = bmesh.new()  # dark recessed backing discs inside eyelet holes
    segs = 20
    outer_r = 0.0048
    inner_r = 0.0025
    gh = 0.0028
    ring_prof = [
        (inner_r, 0.0),
        (outer_r, 0.0),
        (outer_r, gh * 0.45),
        (outer_r * 0.78, gh),
        (inner_r, gh),
    ]
    grommet_centers = []
    for deg in grom_deg_cols:
        pc, nc, uc = env_fn(math.radians(deg))
        tang = uc.cross(nc).normalized()
        base_r = pad_t + web_t - 0.0005
        for dz in grom_dz_rows:
            gc = pc + nc * (base_r - 0.0004) + uc * dz
            grommet_centers.append([round(gc.x, 5), round(gc.y, 5), round(gc.z, 5)])
            rings = []
            for si in range(segs):
                a = 2.0 * math.pi * si / segs
                radial = tang * math.cos(a) + uc * math.sin(a)
                rings.append([gbm.verts.new(gc + radial * rr + nc * zz) for (rr, zz) in ring_prof])
            for si in range(segs):
                r0 = rings[si]
                r1 = rings[(si + 1) % segs]
                for j in range(len(ring_prof)):
                    jn = (j + 1) % len(ring_prof)
                    gbm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
            # Solid dark eyelet hole interior plug seated cleanly behind flange
            disc_f = [dbm.verts.new(gc + (tang * math.cos(2.0 * math.pi * si / 16) + uc * math.sin(2.0 * math.pi * si / 16)) * (inner_r + 0.0003) + nc * 0.0006) for si in range(16)]
            disc_b = [dbm.verts.new(gc + (tang * math.cos(2.0 * math.pi * si / 16) + uc * math.sin(2.0 * math.pi * si / 16)) * (inner_r + 0.0003) - nc * 0.0005) for si in range(16)]
            cf = dbm.verts.new(gc + nc * 0.0006)
            cb = dbm.verts.new(gc - nc * 0.0005)
            for si in range(16):
                sn = (si + 1) % 16
                dbm.faces.new((disc_b[si], disc_b[sn], disc_f[sn], disc_f[si]))
                dbm.faces.new((disc_f[si], disc_f[sn], cf))
                dbm.faces.new((disc_b[sn], disc_b[si], cb))

    bmesh.ops.recalc_face_normals(gbm, faces=gbm.faces)
    gme = bpy.data.meshes.new("Elena_DutyBelt_RearGrommets")
    gbm.to_mesh(gme)
    gbm.free()
    grom_obj = bpy.data.objects.new("Elena_DutyBelt_RearGrommets", gme)
    col.objects.link(grom_obj)
    assign_mat_and_finish(grom_obj, mats["gunmetal"], angle_deg=44.0)

    bmesh.ops.recalc_face_normals(dbm, faces=dbm.faces)
    dme = bpy.data.meshes.new("Elena_DutyBelt_RearGrommetRecess")
    dbm.to_mesh(dme)
    dbm.free()
    recess_obj = bpy.data.objects.new("Elena_DutyBelt_RearGrommetRecess", dme)
    col.objects.link(recess_obj)
    assign_mat_and_finish(recess_obj, mats["polymer_black"], angle_deg=44.0)

    p_ws = [pad_obj.matrix_world @ v.co for v in pad_obj.data.vertices]
    b_ws = [buckle_obj.matrix_world @ v.co for v in buckle_obj.data.vertices]
    return {
        "env_fn": env_fn,
        "z_mid": z_mid,
        "z_span_m": [round(min(p.z for p in p_ws), 5), round(max(p.z for p in p_ws), 5)],
        "x_span_m": [round(min(p.x for p in p_ws), 5), round(max(p.x for p in p_ws), 5)],
        "y_span_m": [round(min(p.y for p in p_ws), 5), round(max(p.y for p in p_ws), 5)],
        "buckle_x_span_m": [round(min(p.x for p in b_ws), 5), round(max(p.x for p in b_ws), 5)],
        "buckle_front_min_y_m": round(min(p.y for p in b_ws), 5),
        "pad_thick_m": pad_t,
        "web_thick_m": web_t,
        "belt_outer_offset_m": pad_t + web_t - 0.0005,
        "rear_grommet_count": len(grommet_centers),
        "rear_grommet_centers_m": grommet_centers,
        "hips_objects": [pad_obj, web_obj, buckle_obj, keepers_obj, grom_obj, recess_obj],
    }


# ---------------------------------------------------------------------------
# 4. Rounded Belt Pouch Builder (Mag, Lumbar Snap, Hip Utility)
# ---------------------------------------------------------------------------

def _append_rounded_rect_prism(
    bm: bmesh.types.BMesh,
    center: Vector,
    ax_n: Vector,  # radial out (depth D)
    ax_t: Vector,  # tangent (width W)
    ax_u: Vector,  # vertical up (height H)
    depth: float,
    width: float,
    height: float,
    taper_bot: float = 0.90,
    corner_r: float = 0.0045,
    nu: int = 2,
) -> None:
    """Create a watertight rounded-corner tactical pouch body."""
    rot = Matrix((ax_n, ax_t, ax_u)).transposed()
    # Build box with slight bottom taper & bevel via helper ops on temp bmesh
    tbm = bmesh.new()
    bmesh.ops.create_cube(tbm, size=1.0, matrix=Matrix.Diagonal((depth, width, height, 1.0)))
    bmesh.ops.subdivide_edges(tbm, edges=list(tbm.edges), cuts=1, use_grid_fill=True)
    for v in tbm.verts:
        tz = (v.co.z / max(1e-5, height)) + 0.5  # 0 bottom .. 1 top
        sc = taper_bot + (1.0 - taper_bot) * (tz ** 0.7)
        # Keep back flat against belt (-depth/2), softly bulge front face
        bulge = 1.0 + 0.09 * math.sin(math.pi * tz) * max(0.0, 1.0 - (2.0 * v.co.y / max(1e-5, width)) ** 2)
        if v.co.x > 0.0:
            v.co.x *= bulge
        v.co.y *= sc
    bmesh.ops.bevel(
        tbm,
        geom=list(tbm.edges),
        offset=corner_r,
        segments=nu,
        affect="EDGES",
        clamp_overlap=True,
    )
    bmesh.ops.transform(tbm, matrix=Matrix.Translation(center) @ rot.to_4x4(), verts=tbm.verts)
    # Copy into target bmesh
    vmap = {v: bm.verts.new(v.co) for v in tbm.verts}
    for f in tbm.faces:
        try:
            bm.faces.new([vmap[v] for v in f.verts])
        except ValueError:
            pass
    tbm.free()


def build_belt_pouch(
    prefix: str,
    belt_info: dict,
    theta_center: float,
    width: float,
    height: float,
    depth: float,
    z_center: float,
    flap_drop_frac: float,
    has_center_strap: bool,
    has_snap_button: bool,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[list[bpy.types.Object], dict]:
    env_fn = belt_info["env_fn"]
    pc, nc, uc = env_fn(theta_center)
    tang = uc.cross(nc).normalized()
    base_off = belt_info["belt_outer_offset_m"] - 0.0010
    p_center = Vector((pc.x, pc.y, z_center)) + nc * (base_off + depth * 0.5)

    # Main Cordura pouch body
    bm_body = bmesh.new()
    _append_rounded_rect_prism(
        bm_body, p_center, nc, tang, uc,
        depth=depth, width=width, height=height, taper_bot=0.90, corner_r=min(0.0046, width * 0.14), nu=2,
    )
    bmesh.ops.recalc_face_normals(bm_body, faces=bm_body.faces)
    me_body = bpy.data.meshes.new(f"{prefix}_Body")
    bm_body.to_mesh(me_body)
    bm_body.free()
    body_obj = bpy.data.objects.new(f"{prefix}_Body", me_body)
    col.objects.link(body_obj)
    assign_mat_and_finish(body_obj, mats["cordura_olive"], angle_deg=44.0)

    # Smoothly curved wrap-over top flap hugging top cap + upper front face cleanly
    flap_t = 0.0038
    flap_h = height * flap_drop_frac
    flap_w = width + 0.0024
    flap_top_z = z_center + height * 0.5 + 0.0018
    bm_flap = bmesh.new()
    front_ro = base_off + depth + 0.0022
    flap_pts = [
        (base_off - 0.0008, z_center + height * 0.44, Vector((0.0, 0.0, 1.0))),
        (base_off + depth * 0.40, flap_top_z + 0.0008, (nc * 0.12 + uc * 0.99).normalized()),
        (base_off + depth * 0.78, flap_top_z + 0.0002, (nc * 0.36 + uc * 0.93).normalized()),
        (base_off + depth * 0.96, flap_top_z - 0.0020, (nc * 0.68 + uc * 0.73).normalized()),
        (front_ro + 0.0006, flap_top_z - 0.0062, (nc * 0.92 + uc * 0.39).normalized()),
        (front_ro + 0.0010, z_center + height * 0.5 - 0.014, nc),
        (front_ro + 0.0012, z_center + height * 0.5 - flap_h * 0.55, nc),
        (front_ro + 0.0002, z_center + height * 0.5 - flap_h, nc),
    ]
    prof_w = flap_w * 0.5
    f_rings = []
    for k, (ro, zz, ln) in enumerate(flap_pts):
        pt = Vector((pc.x, pc.y, zz)) + nc * ro
        hw = prof_w * (0.93 if k == len(flap_pts) - 1 else (0.97 if k == len(flap_pts) - 2 else 1.0))
        f_rings.append([
            bm_flap.verts.new(pt - tang * hw),
            bm_flap.verts.new(pt + tang * hw),
            bm_flap.verts.new(pt + tang * hw + ln * flap_t),
            bm_flap.verts.new(pt - tang * hw + ln * flap_t),
        ])
    for k in range(len(f_rings) - 1):
        a, b = f_rings[k], f_rings[k + 1]
        for j in range(4):
            jn = (j + 1) % 4
            bm_flap.faces.new((a[j], b[j], b[jn], a[jn]))
    bm_flap.faces.new(list(reversed(f_rings[0])))
    bm_flap.faces.new(f_rings[-1])
    bmesh.ops.recalc_face_normals(bm_flap, faces=bm_flap.faces)
    me_flap = bpy.data.meshes.new(f"{prefix}_Flap")
    bm_flap.to_mesh(me_flap)
    bm_flap.free()
    flap_obj = bpy.data.objects.new(f"{prefix}_Flap", me_flap)
    col.objects.link(flap_obj)
    assign_mat_and_finish(flap_obj, mats["cordura_olive"], angle_deg=44.0, bevel_width=0.0012, bevel_segments=2)

    objs = [body_obj, flap_obj]

    if has_center_strap:
        bm_s = bmesh.new()
        sw = min(0.011, width * 0.30)
        sh = flap_h * 0.72
        sz = z_center + height * 0.5 - flap_h + sh * 0.34
        strap_ro = front_ro + flap_t + 0.0014
        sc = Vector((pc.x, pc.y, sz)) + nc * strap_ro
        rot = Matrix((nc, tang, uc)).transposed()
        _append_box_to_bm(bm_s, sc, (0.0022, sw, sh), rot=rot)
        # Sleek folded pull-tab right at lower tip of strap
        tc = Vector((pc.x, pc.y, sz - sh * 0.50)) + nc * (strap_ro + 0.0005)
        _append_box_to_bm(bm_s, tc, (0.0028, sw * 1.12, 0.0075), rot=rot)
        bmesh.ops.recalc_face_normals(bm_s, faces=bm_s.faces)
        me_s = bpy.data.meshes.new(f"{prefix}_Strap")
        bm_s.to_mesh(me_s)
        bm_s.free()
        s_obj = bpy.data.objects.new(f"{prefix}_Strap", me_s)
        col.objects.link(s_obj)
        assign_mat_and_finish(s_obj, mats["webbing_olive"], angle_deg=40.0, bevel_width=0.0005, bevel_segments=1)
        objs.append(s_obj)

    if has_snap_button:
        bm_sn = bmesh.new()
        snap_z = z_center + height * 0.5 - flap_h * 0.74
        sc = Vector((pc.x, pc.y, snap_z)) + nc * (front_ro + flap_t + 0.0006)
        segs = 18
        r_sn = 0.0046
        h_sn = 0.0024
        ring0 = [bm_sn.verts.new(sc + (tang * math.cos(2.0 * math.pi * i / segs) + uc * math.sin(2.0 * math.pi * i / segs)) * r_sn) for i in range(segs)]
        ring1 = [bm_sn.verts.new(sc + (tang * math.cos(2.0 * math.pi * i / segs) + uc * math.sin(2.0 * math.pi * i / segs)) * (r_sn * 0.85) + nc * (h_sn * 0.70)) for i in range(segs)]
        apex = bm_sn.verts.new(sc + nc * h_sn)
        base_c = bm_sn.verts.new(sc)
        for i in range(segs):
            inext = (i + 1) % segs
            bm_sn.faces.new((ring0[i], ring0[inext], ring1[inext], ring1[i]))
            bm_sn.faces.new((ring1[i], ring1[inext], apex))
            bm_sn.faces.new((ring0[inext], ring0[i], base_c))
        bmesh.ops.recalc_face_normals(bm_sn, faces=bm_sn.faces)
        me_sn = bpy.data.meshes.new(f"{prefix}_Snap")
        bm_sn.to_mesh(me_sn)
        bm_sn.free()
        sn_obj = bpy.data.objects.new(f"{prefix}_Snap", me_sn)
        col.objects.link(sn_obj)
        assign_mat_and_finish(sn_obj, mats["gunmetal"], angle_deg=48.0)
        objs.append(sn_obj)

    ws = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
    stats = {
        "x_span_m": [round(min(p.x for p in ws), 5), round(max(p.x for p in ws), 5)],
        "y_span_m": [round(min(p.y for p in ws), 5), round(max(p.y for p in ws), 5)],
        "z_span_m": [round(min(p.z for p in ws), 5), round(max(p.z for p in ws), 5)],
        "theta_deg": round(math.degrees(theta_center), 2),
    }
    return objs, stats


# ---------------------------------------------------------------------------
# 5. Front-Right (-X): EXACTLY 4 Vertical 12ga Shotgun Shells (Brass UP!)
# ---------------------------------------------------------------------------

def build_shotgun_shell_carrier(
    belt_info: dict,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[list[bpy.types.Object], dict]:
    env_fn = belt_info["env_fn"]
    base_off = belt_info["belt_outer_offset_m"] - 0.0004
    z_mid = belt_info["z_mid"]  # 1.044

    hull_r = 0.0091
    head_r = 0.00935
    rim_r = 0.01055
    shell_out_off = base_off + 0.0038 + hull_r  # seated snugly against Cordura backplate

    # Exact Euclidean outer-axis spacing so ALL 4 shells sit equidistant (~22.6 mm!) around the front-right waist curve
    th_first = math.radians(-121.0)
    shell_pitch_m = 0.0226
    shell_thetas = [th_first]
    for _ in range(3):
        shell_thetas.append(_step_theta_by_outer_dist(env_fn, shell_out_off, shell_thetas[-1], -1.0, shell_pitch_m))

    # 1. Curved Cordura backing sleeve trimmed flush to the 4-shell carrier span
    th_lo = shell_thetas[-1] - 0.072
    th_hi = shell_thetas[0] + 0.072
    nb = 22
    b_pts, b_nrms, b_ups = [], [], []
    for i in range(nb + 1):
        th = th_lo + (th_hi - th_lo) * (i / nb)
        p, n, u = env_fn(th)
        b_pts.append(p + n * (base_off - 0.0004))
        b_nrms.append(n)
        b_ups.append(u)
    back_obj = _build_open_strap_sweep(
        "Elena_Belt_ShellCarrier_Back",
        b_pts, b_nrms, b_ups,
        _selvedge_profile(0.056, 0.0040, bevel=0.0010, edge_rib=0.0004),
        col,
    )
    assign_mat_and_finish(back_obj, mats["cordura_olive"], angle_deg=42.0)

    def _tri_fan(bm, ring, cpos, rev=False):
        cv = bm.verts.new(cpos)
        n = len(ring)
        for i in range(n):
            inext = (i + 1) % n
            if rev:
                bm.faces.new((ring[inext], ring[i], cv))
            else:
                bm.faces.new((ring[i], ring[inext], cv))

    # 2. EXACTLY 4 vertical 12-gauge shells — BRASS HEADS/RIMS UP (+Z), CRIMSON HULLS BELOW!
    hull_bm = bmesh.new()
    brass_bm = bmesh.new()
    shell_centers_m = []

    z_hull_bot = 1.008   # exposed crimson lower hull: [1.008, 1.028] = 20 mm visible!
    z_hull_top = 1.061
    z_brass_bot = 1.060  # brass head overlaps 1 mm over hull crimp cleanly
    z_brass_top = 1.079  # gleaming brass visible above elastic [1.060, 1.079] = 19 mm!

    segs_hull = 24
    segs_brass = 24
    for idx, th in enumerate(shell_thetas):
        pc, nc, uc = env_fn(th)
        tang = uc.cross(nc).normalized()
        sc = Vector((pc.x, pc.y, 0.0)) + nc * shell_out_off
        shell_centers_m.append([round(sc.x, 5), round(sc.y, 5), round(z_mid, 5)])

        hull_prof = [
            (0.0015, z_hull_bot + 0.0016),
            (hull_r * 0.68, z_hull_bot + 0.0016),
            (hull_r * 0.78, z_hull_bot),
            (hull_r * 0.94, z_hull_bot + 0.0008),
            (hull_r, z_hull_bot + 0.0035),
            (hull_r, z_hull_top),
        ]
        hrings = []
        for si in range(segs_hull):
            a = 2.0 * math.pi * si / segs_hull
            flute_scale = 1.0 - 0.025 * (0.5 + 0.5 * math.cos(16.0 * a))
            dir_r = tang * math.cos(a) + nc * math.sin(a)
            hrings.append([
                hull_bm.verts.new(sc + dir_r * (rr * (flute_scale if k >= 3 else 1.0)) + uc * zz)
                for k, (rr, zz) in enumerate(hull_prof)
            ])
        for si in range(segs_hull):
            r0 = hrings[si]
            r1 = hrings[(si + 1) % segs_hull]
            for j in range(len(hull_prof) - 1):
                hull_bm.faces.new((r0[j], r1[j], r1[j + 1], r0[j + 1]))
        _tri_fan(hull_bm, [r[0] for r in hrings], sc + uc * (z_hull_bot + 0.0016), rev=True)
        _tri_fan(hull_bm, [r[-1] for r in hrings], sc + uc * z_hull_top, rev=False)

        brass_prof = [
            (head_r, z_brass_bot),
            (head_r, z_brass_top - 0.0038),
            (rim_r * 0.97, z_brass_top - 0.0030),
            (rim_r, z_brass_top - 0.0020),
            (rim_r, z_brass_top - 0.0006),
            (rim_r * 0.90, z_brass_top),
            (0.0034, z_brass_top),
            (0.0031, z_brass_top - 0.0012),
            (0.0022, z_brass_top - 0.0012),
            (0.0020, z_brass_top - 0.0003),
        ]
        brings = []
        for si in range(segs_brass):
            a = 2.0 * math.pi * si / segs_brass
            dir_r = tang * math.cos(a) + nc * math.sin(a)
            brings.append([brass_bm.verts.new(sc + dir_r * rr + uc * zz) for (rr, zz) in brass_prof])
        for si in range(segs_brass):
            r0 = brings[si]
            r1 = brings[(si + 1) % segs_brass]
            for j in range(len(brass_prof) - 1):
                brass_bm.faces.new((r0[j], r1[j], r1[j + 1], r0[j + 1]))
        _tri_fan(brass_bm, [r[0] for r in brings], sc + uc * z_brass_bot, rev=True)
        _tri_fan(brass_bm, [r[-1] for r in brings], sc + uc * (z_brass_top - 0.0003), rev=False)

    bmesh.ops.recalc_face_normals(hull_bm, faces=hull_bm.faces)
    hme = bpy.data.meshes.new("Elena_Belt_ShotgunShells_CrimsonHulls")
    hull_bm.to_mesh(hme)
    hull_bm.free()
    hull_obj = bpy.data.objects.new("Elena_Belt_ShotgunShells_CrimsonHulls", hme)
    col.objects.link(hull_obj)
    assign_mat_and_finish(hull_obj, mats["shell_crimson"], angle_deg=48.0)

    bmesh.ops.recalc_face_normals(brass_bm, faces=brass_bm.faces)
    bme = bpy.data.meshes.new("Elena_Belt_ShotgunShells_BrassHeads")
    brass_bm.to_mesh(bme)
    brass_bm.free()
    brass_obj = bpy.data.objects.new("Elena_Belt_ShotgunShells_BrassHeads", bme)
    col.objects.link(brass_obj)
    assign_mat_and_finish(brass_obj, mats["shell_brass"], angle_deg=40.0)

    # 3. Continuous undulating dark charcoal elastic 4-loop band — trimmed tight past shell 0 & shell 3!
    e_pts, e_nrms, e_ups = [], [], []
    n_el = 68
    th_sorted = sorted(shell_thetas)
    t_start = th_sorted[0] - 0.064
    t_end = th_sorted[-1] + 0.064
    shell_axes = [Vector((env_fn(sth)[0].x, env_fn(sth)[0].y, 0.0)) + env_fn(sth)[1] * shell_out_off for sth in th_sorted]
    for i in range(n_el + 1):
        th = t_start + (t_end - t_start) * (i / n_el)
        pc, nc, uc = env_fn(th)
        best_r = base_off + 0.0028
        for s_ax in shell_axes:
            d_tan = math.hypot(pc.x - s_ax.x, pc.y - s_ax.y)
            r_wrap = hull_r + 0.0010
            # measure perpendicular distance from ray through pc along nc to shell center s_ax
            rel = Vector((s_ax.x - pc.x, s_ax.y - pc.y, 0.0))
            proj_t = abs(rel.x * (-nc.y) + rel.y * nc.x)
            proj_n = rel.x * nc.x + rel.y * nc.y
            if proj_t < r_wrap and proj_n > 0.0:
                h_arc = math.sqrt(max(0.0, r_wrap * r_wrap - proj_t * proj_t))
                best_r = max(best_r, proj_n + h_arc - 0.0008)
        e_pts.append(pc + nc * best_r)
        e_nrms.append(nc)
        e_ups.append(uc)
    el_obj = _build_open_strap_sweep(
        "Elena_Belt_ShellCarrier_Elastic",
        e_pts, e_nrms, e_ups,
        _selvedge_profile(0.032, 0.0032, bevel=0.0007, edge_rib=0.00035),
        col,
    )
    assign_mat_and_finish(el_obj, mats["elastic_charcoal"], angle_deg=44.0)

    objs = [back_obj, el_obj, hull_obj, brass_obj]
    ws = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
    dists_mm = [
        round(math.hypot(shell_centers_m[i + 1][0] - shell_centers_m[i][0], shell_centers_m[i + 1][1] - shell_centers_m[i][1]) * 1000.0, 2)
        for i in range(3)
    ]
    stats = {
        "shell_count": 4,
        "brass_orientation": "UP (+Z)",
        "shell_pitch_mm": dists_mm,
        "shell_centers_m": shell_centers_m,
        "shell_thetas_deg": [round(math.degrees(t), 2) for t in shell_thetas],
        "hull_z_span_m": [z_hull_bot, z_hull_top],
        "brass_z_span_m": [z_brass_bot, z_brass_top],
        "elastic_z_span_m": [round(z_mid - 0.016, 4), round(z_mid + 0.016, 4)],
        "x_span_m": [round(min(p.x for p in ws), 5), round(max(p.x for p in ws), 5)],
        "y_span_m": [round(min(p.y for p in ws), 5), round(max(p.y for p in ws), 5)],
    }
    return objs, stats


# ---------------------------------------------------------------------------
# 6. Front-Left (+X): Subtle Dark Capped Decon Canister / Strobe
# ---------------------------------------------------------------------------

def build_left_decon_canister(
    belt_info: dict,
    theta_center: float,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[list[bpy.types.Object], dict]:
    env_fn = belt_info["env_fn"]
    pc, nc, uc = env_fn(theta_center)
    tang = uc.cross(nc).normalized()
    base_off = belt_info["belt_outer_offset_m"] - 0.0008
    r_body = 0.0132
    cc = Vector((pc.x, pc.y, 0.0)) + nc * (base_off + r_body + 0.0012)

    def _tri_fan(bm, ring, cpos, rev=False):
        cv = bm.verts.new(cpos)
        n = len(ring)
        for i in range(n):
            inext = (i + 1) % n
            if rev:
                bm.faces.new((ring[inext], ring[i], cv))
            else:
                bm.faces.new((ring[i], ring[inext], cv))

    # Cylindrical matte-dark decon canister body with rounded shoulder & bottom
    bm_b = bmesh.new()
    segs = 24
    prof = [
        (r_body * 0.80, 1.016),
        (r_body, 1.021),
        (r_body, 1.076),
        (r_body * 0.88, 1.084),
        (r_body * 0.66, 1.088),
    ]
    rings = []
    for si in range(segs):
        a = 2.0 * math.pi * si / segs
        d = tang * math.cos(a) + nc * math.sin(a)
        rings.append([bm_b.verts.new(cc + d * rr + uc * zz) for (rr, zz) in prof])
    for si in range(segs):
        r0 = rings[si]
        r1 = rings[(si + 1) % segs]
        for j in range(len(prof) - 1):
            bm_b.faces.new((r0[j], r1[j], r1[j + 1], r0[j + 1]))
    _tri_fan(bm_b, [r[0] for r in rings], cc + uc * 1.016, rev=True)
    _tri_fan(bm_b, [r[-1] for r in rings], cc + uc * 1.088, rev=False)
    bmesh.ops.recalc_face_normals(bm_b, faces=bm_b.faces)
    me_b = bpy.data.meshes.new("Elena_Belt_LeftDeconCanister_Body")
    bm_b.to_mesh(me_b)
    bm_b.free()
    body_obj = bpy.data.objects.new("Elena_Belt_LeftDeconCanister_Body", me_b)
    col.objects.link(body_obj)
    assign_mat_and_finish(body_obj, mats["decon_dark"], angle_deg=44.0)

    # Knurled flip/twist cap peeking cleanly behind mag 3 (shorter 1.102 m matching refs/front.jpg!)
    bm_c = bmesh.new()
    cprof = [
        (r_body * 0.72, 1.086),
        (r_body * 0.86, 1.088),
        (r_body * 0.86, 1.098),
        (r_body * 0.74, 1.102),
        (r_body * 0.42, 1.1025),
    ]
    crings = []
    for si in range(segs):
        a = 2.0 * math.pi * si / segs
        knurl = 1.0 - 0.04 * (0.5 + 0.5 * math.cos(12.0 * a))
        d = tang * math.cos(a) + nc * math.sin(a)
        crings.append([
            bm_c.verts.new(cc + d * (rr * (knurl if k in (1, 2) else 1.0)) + uc * zz)
            for k, (rr, zz) in enumerate(cprof)
        ])
    for si in range(segs):
        r0 = crings[si]
        r1 = crings[(si + 1) % segs]
        for j in range(len(cprof) - 1):
            bm_c.faces.new((r0[j], r1[j], r1[j + 1], r0[j + 1]))
    _tri_fan(bm_c, [r[0] for r in crings], cc + uc * 1.086, rev=True)
    _tri_fan(bm_c, [r[-1] for r in crings], cc + uc * 1.101, rev=False)
    bmesh.ops.recalc_face_normals(bm_c, faces=bm_c.faces)
    me_c = bpy.data.meshes.new("Elena_Belt_LeftDeconCanister_Cap")
    bm_c.to_mesh(me_c)
    bm_c.free()
    cap_obj = bpy.data.objects.new("Elena_Belt_LeftDeconCanister_Cap", me_c)
    col.objects.link(cap_obj)
    assign_mat_and_finish(cap_obj, mats["polymer_black"], angle_deg=42.0)

    # Snug olive elastic retention collar band tying canister flush onto duty belt webbing
    bm_k = bmesh.new()
    k_in = r_body - 0.0005
    k_out = r_body + 0.0028
    k_zlo, k_zhi = 1.030, 1.058
    k_prof = [(k_in, k_zlo), (k_out, k_zlo), (k_out, k_zhi), (k_in, k_zhi)]
    krings = []
    for si in range(20):
        a = 2.0 * math.pi * si / 20
        d = tang * math.cos(a) + nc * math.sin(a)
        krings.append([bm_k.verts.new(cc + d * rr + uc * zz) for (rr, zz) in k_prof])
    for si in range(20):
        r0, r1 = krings[si], krings[(si + 1) % 20]
        for j in range(4):
            jn = (j + 1) % 4
            bm_k.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
    bmesh.ops.recalc_face_normals(bm_k, faces=bm_k.faces)
    me_k = bpy.data.meshes.new("Elena_Belt_LeftDeconCanister_Collar")
    bm_k.to_mesh(me_k)
    bm_k.free()
    col_obj = bpy.data.objects.new("Elena_Belt_LeftDeconCanister_Collar", me_k)
    col.objects.link(col_obj)
    assign_mat_and_finish(col_obj, mats["elastic_charcoal"], angle_deg=42.0)

    ws = [o.matrix_world @ v.co for o in (body_obj, cap_obj, col_obj) for v in o.data.vertices]
    return [body_obj, cap_obj, col_obj], {
        "x_span_m": [round(min(p.x for p in ws), 5), round(max(p.x for p in ws), 5)],
        "y_span_m": [round(min(p.y for p in ws), 5), round(max(p.y for p in ws), 5)],
        "z_span_m": [round(min(p.z for p in ws), 5), round(max(p.z for p in ws), 5)],
    }


# ---------------------------------------------------------------------------
# 7. Character RIGHT (-X): EMPTY Vertical MOLLE Drop-Leg Holster & Twin Straps
# ---------------------------------------------------------------------------

def build_right_thigh_strap(
    prefix: str,
    z_mid_center: float,
    tilt_outer_lift: float,  # outer (-X) HIGHER, inner (+X side) LOWER!
    strap_width: float,
    leg_center_fn,
    bvh_targets_R: Sequence[BVHTree],
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[list[bpy.types.Object], dict]:
    side = -1.0  # strictly RIGHT (-X) thigh ONLY!
    n_ang = 96
    raw_r = []
    for i in range(n_ang):
        th = 2.0 * math.pi * i / n_ang
        # For RIGHT leg (side=-1), outer is cos(th)=-1 -> z += tilt_outer_lift * (-cos(th)) = +tilt_outer_lift * side * cos(th)
        zc = z_mid_center + tilt_outer_lift * side * math.cos(th)
        cx, cy = leg_center_fn(zc)
        zs = [zc + dz for dz in (-0.015, -0.008, 0.0, 0.008, 0.015)]
        r = _ray_max_radius(bvh_targets_R, (cx, cy), th, zs, start_r=0.30, max_inner_r=0.010)
        dx = math.cos(th)
        if dx > 0.0:  # pointing toward X=0 midline from RIGHT leg; keep max_x <= -0.017 m
            r_lim = (-cx - 0.0225) / max(1e-4, dx)
            r = min(r, max(0.04, r_lim))
        raw_r.append(max(0.060, r))

    sm = _periodic_gauss_smooth(raw_r, sigma=1.6)
    r_env = [max(raw_r[i], sm[i]) + 0.0028 for i in range(n_ang)]

    def frame_fn(theta: float) -> tuple[Vector, Vector, Vector]:
        zc = z_mid_center + tilt_outer_lift * side * math.cos(theta)
        cx, cy = leg_center_fn(zc)
        t = (theta % (2.0 * math.pi)) / (2.0 * math.pi) * n_ang
        i0 = int(math.floor(t)) % n_ang
        i1 = (i0 + 1) % n_ang
        f = t - math.floor(t)
        r = r_env[i0] * (1.0 - f) + r_env[i1] * f
        c, s = math.cos(theta), math.sin(theta)
        p = Vector((cx + c * r, cy + s * r, zc))
        dth = 0.025
        def _pt(tt: float) -> Vector:
            zz = z_mid_center + tilt_outer_lift * side * math.cos(tt)
            ccx, ccy = leg_center_fn(zz)
            tf = (tt % (2.0 * math.pi)) / (2.0 * math.pi) * n_ang
            j0 = int(math.floor(tf)) % n_ang
            j1 = (j0 + 1) % n_ang
            ff = tf - math.floor(tf)
            rr = r_env[j0] * (1.0 - ff) + r_env[j1] * ff
            return Vector((ccx + math.cos(tt) * rr, ccy + math.sin(tt) * rr, zz))
        tang = (_pt(theta + dth) - _pt(theta - dth)).normalized()
        up = Vector((0.0, 0.0, 1.0))
        out_n = tang.cross(up)
        out_n = Vector((c, s, 0.0)) if out_n.length < 1e-6 else out_n.normalized()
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

    strap_obj = _build_closed_ribbon_ring(
        f"{prefix}_Strap", centers, normals, ups,
        _selvedge_profile(strap_width, 0.0044, bevel=0.0009, edge_rib=0.0005),
        col,
    )
    _enforce_obj_outside_bvh_radial(strap_obj, bvh_targets_R, leg_center_fn, min_clearance_m=0.0020, start_r=0.30)
    assign_mat_and_finish(strap_obj, mats["webbing_olive"], angle_deg=42.0)

    # Front matte-black Fastex buckle across front of right thigh (refs/front.jpg!)
    th_buckle = -math.pi * 0.5 - math.radians(14.0)
    buckle_obj = build_curved_fastex_buckle(
        f"{prefix}_Buckle",
        frame_fn,
        theta_center=th_buckle,
        strap_width=strap_width,
        buckle_len=0.052,
        buckle_thick=0.0102,
        rad_offset=-0.0002,
        col=col,
        include_ears=True,
    )
    assign_mat_and_finish(buckle_obj, mats["polymer_black"], angle_deg=36.0, bevel_width=0.0007, bevel_segments=2)

    # Rear matte-black tri-glide adjuster keeper
    th_rear = math.pi * 0.5 + math.radians(24.0)
    keeper_obj = build_curved_triglide(
        f"{prefix}_RearKeeper",
        frame_fn,
        theta_center=th_rear,
        strap_width=strap_width,
        rad_offset=-0.0002,
        col=col,
    )
    assign_mat_and_finish(keeper_obj, mats["polymer_black"], angle_deg=36.0, bevel_width=0.0005, bevel_segments=1)

    ws = [strap_obj.matrix_world @ v.co for v in strap_obj.data.vertices]
    stats = {
        "z_span_m": [round(min(p.z for p in ws), 5), round(max(p.z for p in ws), 5)],
        "x_span_m": [round(min(p.x for p in ws), 5), round(max(p.x for p in ws), 5)],
        "inner_top_z_m": round((frame_fn(0.0)[0].z + strap_width * 0.5), 5),
        "outer_bot_z_m": round((frame_fn(math.pi)[0].z - strap_width * 0.5), 5),
    }
    return [strap_obj, buckle_obj, keeper_obj], stats


def build_right_empty_holster_rig(
    belt_info: dict,
    leg_R_fn,
    bvh_targets_R: Sequence[BVHTree],
    bvh_targets_all: Sequence[BVHTree],
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[list[bpy.types.Object], list[bpy.types.Object], dict]:
    """Returns (hips_objs, right_upleg_objs, stats)."""
    side = -1.0
    hip_y = -0.004

    # 1. Snug Belt Cuff on duty belt (`mixamorig:Hips` = 1.0) — single closed manifold loop (nm=0!)
    bp, bn, _ = belt_info["env_fn"](math.pi)  # outer right hip (-X)
    belt_in_ax = abs(bp.x) + 0.0005
    belt_out_ax = abs(bp.x) + belt_info["pad_thick_m"] + belt_info["web_thick_m"] - 0.0002
    c_t = 0.0034
    x_in_o = side * (belt_in_ax - 0.0002)
    x_in_i = side * (belt_in_ax + c_t * 0.6)
    x_out_i = side * (belt_out_ax + 0.0004)
    x_out_o = side * (belt_out_ax + c_t + 0.0004)
    cz_lo_o, cz_lo_i = 1.0110, 1.0148
    cz_hi_i, cz_hi_o = 1.0736, 1.0772
    hw_c = 0.022
    # 4-corner O-loop cross-section swept along Y from hip_y-hw_c to hip_y+hw_c with solid side walls
    outer_yz = [(x_in_o, cz_lo_o), (x_out_o, cz_lo_o), (x_out_o, cz_hi_o), (x_in_o, cz_hi_o)]
    inner_yz = [(x_in_i, cz_lo_i), (x_out_i, cz_lo_i), (x_out_i, cz_hi_i), (x_in_i, cz_hi_i)]
    cbm = bmesh.new()
    o0 = [cbm.verts.new(Vector((x, hip_y - hw_c, z))) for (x, z) in outer_yz]
    o1 = [cbm.verts.new(Vector((x, hip_y + hw_c, z))) for (x, z) in outer_yz]
    i0 = [cbm.verts.new(Vector((x, hip_y - hw_c, z))) for (x, z) in inner_yz]
    i1 = [cbm.verts.new(Vector((x, hip_y + hw_c, z))) for (x, z) in inner_yz]
    for j in range(4):
        jn = (j + 1) % 4
        cbm.faces.new((o0[j], o0[jn], o1[jn], o1[j]))
        cbm.faces.new((i0[j], i1[j], i1[jn], i0[jn]))
        cbm.faces.new((o0[j], i0[j], i0[jn], o0[jn]))
        cbm.faces.new((o1[j], o1[jn], i1[jn], i1[j]))
    bmesh.ops.recalc_face_normals(cbm, faces=cbm.faces)
    cme = bpy.data.meshes.new("Elena_RightHolster_BeltCuff")
    cbm.to_mesh(cme)
    cbm.free()
    cuff_obj = bpy.data.objects.new("Elena_RightHolster_BeltCuff", cme)
    col.objects.link(cuff_obj)
    assign_mat_and_finish(cuff_obj, mats["webbing_olive"], angle_deg=38.0, bevel_width=0.0007, bevel_segments=1)

    # 2. Tightly Contoured Vertical Drop-Hanger Strap hugging hip curve (ZERO daylight gap!)
    z_top = 1.0135  # meets BeltCuff bottom bar seamlessly
    z_bot = 0.8080  # overlaps cleanly into BackPanel top margin
    n_h = 26
    zs = [z_bot + (z_top - z_bot) * (i / n_h) for i in range(n_h + 1)]
    raw_ax = []
    for z in zs:
        mx = 0.0
        for yy in (hip_y - 0.015, hip_y, hip_y + 0.015):
            orig = Vector((side * 0.45, yy, z))
            for bvh in bvh_targets_all:
                hit, _nrm, _idx, dist = bvh.ray_cast(orig, Vector((-side, 0.0, 0.0)), 0.42)
                if hit is not None:
                    mx = max(mx, abs(hit.x))
        raw_ax.append(max(0.178, mx))
    sm_ax = _linear_gauss_smooth(raw_ax, sigma=0.8)
    ax_list = [max(raw_ax[i], sm_ax[i]) + 0.0024 for i in range(len(zs))]
    # Smoothly blend ONLY the very top 22 mm into the bottom outer face of BeltCuff
    for i, z in enumerate(zs):
        if z > 0.992:
            t_b = (z - 0.992) / (z_top - 0.992)
            t_s = t_b * t_b * (3.0 - 2.0 * t_b)
            target_x = belt_out_ax + 0.0004
            ax_list[i] = ax_list[i] * (1.0 - t_s) + max(ax_list[i], target_x) * t_s

    h_pts = [Vector((side * ax_list[i], hip_y, zs[i])) for i in range(len(zs))]
    h_nrms = []
    for i in range(len(zs)):
        p0 = h_pts[max(0, i - 1)]
        p1 = h_pts[min(len(zs) - 1, i + 1)]
        t = (p1 - p0).normalized()
        n = Vector((side * abs(t.z), 0.0, -side * t.x)).normalized()
        if side * n.x < 0:
            n = -n
        h_nrms.append(n)
    h_ups = [Vector((0.0, 1.0, 0.0)) for _ in zs]
    hanger_obj = _build_open_strap_sweep(
        "Elena_RightHolster_HangerStrap",
        h_pts, h_nrms, h_ups,
        _selvedge_profile(0.038, 0.0042, bevel=0.0009, edge_rib=0.0004),
        col,
    )
    _enforce_obj_outside_bvh_radial(hanger_obj, bvh_targets_all, lambda _z: (0.0, 0.0), min_clearance_m=0.0020)
    assign_mat_and_finish(hanger_obj, mats["webbing_olive"], angle_deg=42.0)

    # Compact molded matte-black hanger quick-release buckle at z ~ 0.916 m (matching refs/front & back!)
    bk_idx = min(range(len(zs)), key=lambda i: abs(zs[i] - 0.916))
    bp_h = h_pts[bk_idx]
    bn_h = h_nrms[bk_idx]
    bt_h = Vector((0.0, 1.0, 0.0))
    bu_h = bn_h.cross(bt_h).normalized()
    if bu_h.z < 0:
        bu_h = -bu_h
    bk_rot = Matrix((bn_h, bt_h, bu_h)).transposed()
    hbk_bm = bmesh.new()
    # Backing plate + female hood + outer side-release prong bars + loop keeper bars
    _append_box_to_bm(hbk_bm, bp_h + bn_h * 0.0038, (0.0044, 0.043, 0.044), rot=bk_rot)
    _append_box_to_bm(hbk_bm, bp_h + bn_h * 0.0066 + bu_h * 0.009, (0.0056, 0.044, 0.020), rot=bk_rot)
    _append_box_to_bm(hbk_bm, bp_h + bn_h * 0.0066 - bu_h * 0.017, (0.0052, 0.044, 0.008), rot=bk_rot)
    _append_box_to_bm(hbk_bm, bp_h + bn_h * 0.0068 - bu_h * 0.004, (0.0058, 0.015, 0.018), rot=bk_rot)
    for sy_e in (-0.021, 0.021):
        _append_box_to_bm(hbk_bm, bp_h + bn_h * 0.0058 + bt_h * sy_e - bu_h * 0.004, (0.0048, 0.0055, 0.016), rot=bk_rot)
    bmesh.ops.recalc_face_normals(hbk_bm, faces=hbk_bm.faces)
    hbk_me = bpy.data.meshes.new("Elena_RightHolster_HangerBuckle")
    hbk_bm.to_mesh(hbk_me)
    hbk_bm.free()
    hbk_obj = bpy.data.objects.new("Elena_RightHolster_HangerBuckle", hbk_me)
    col.objects.link(hbk_obj)
    assign_mat_and_finish(hbk_obj, mats["polymer_black"], angle_deg=36.0, bevel_width=0.0007, bevel_segments=2)

    # 3. Sleek Rounded-Trapezoid Drop-Leg Backing Platform (`BackPanel`) hugging outer right thigh (-X)
    pz_lo, pz_hi = 0.654, 0.822
    nz, ny = 14, 12
    panel_t = 0.0064
    grid_in = []
    grid_out = []
    for iz in range(nz + 1):
        vz = iz / nz
        z = pz_lo + (pz_hi - pz_lo) * vz
        # Rounded tactical holster shroud: tapers gracefully at top & bottom corners
        base_hw = 0.048 + 0.012 * (vz ** 0.72)
        if vz > 0.80:
            t_c = (vz - 0.80) / 0.20
            base_hw *= 1.0 - 0.24 * (t_c * t_c)
        elif vz < 0.16:
            t_c = (0.16 - vz) / 0.16
            base_hw *= 1.0 - 0.18 * (t_c * t_c)
        y_ctr = hip_y - 0.004 * (1.0 - vz)
        row_in = []
        row_out = []
        for iy in range(ny + 1):
            vy = iy / ny
            y = y_ctr + (vy - 0.5) * 2.0 * base_hw
            orig = Vector((side * 0.40, y, z))
            r_hit = 0.184
            for bvh in bvh_targets_R:
                hit, _nrm, _idx, dist = bvh.ray_cast(orig, Vector((-side, 0.0, 0.0)), 0.36)
                if hit is not None:
                    r_hit = max(r_hit, abs(hit.x))
            p_in = Vector((side * (r_hit + 0.0028), y, z))
            p_out = p_in + Vector((side * panel_t, 0.0, 0.0))
            row_in.append(p_in)
            row_out.append(p_out)
        grid_in.append(row_in)
        grid_out.append(row_out)

    pbm = bmesh.new()
    v_in = [[pbm.verts.new(p) for p in row] for row in grid_in]
    v_out = [[pbm.verts.new(p) for p in row] for row in grid_out]
    for iz in range(nz):
        for iy in range(ny):
            pbm.faces.new((v_out[iz][iy], v_out[iz][iy + 1], v_out[iz + 1][iy + 1], v_out[iz + 1][iy]))
            pbm.faces.new((v_in[iz][iy], v_in[iz + 1][iy], v_in[iz + 1][iy + 1], v_in[iz][iy + 1]))
    for iy in range(ny):
        pbm.faces.new((v_in[0][iy], v_in[0][iy + 1], v_out[0][iy + 1], v_out[0][iy]))
        pbm.faces.new((v_out[nz][iy], v_out[nz][iy + 1], v_in[nz][iy + 1], v_in[nz][iy]))
    for iz in range(nz):
        pbm.faces.new((v_out[iz][0], v_out[iz + 1][0], v_in[iz + 1][0], v_in[iz][0]))
        pbm.faces.new((v_in[iz][ny], v_in[iz + 1][ny], v_out[iz + 1][ny], v_out[iz][ny]))
    bmesh.ops.recalc_face_normals(pbm, faces=pbm.faces)
    pme = bpy.data.meshes.new("Elena_RightHolster_BackPanel")
    pbm.to_mesh(pme)
    pbm.free()
    panel_obj = bpy.data.objects.new("Elena_RightHolster_BackPanel", pme)
    col.objects.link(panel_obj)
    _enforce_obj_outside_bvh_radial(panel_obj, bvh_targets_R, leg_R_fn, min_clearance_m=0.0022, start_r=0.34)
    assign_mat_and_finish(panel_obj, mats["cordura_olive"], angle_deg=44.0, bevel_width=0.0014, bevel_segments=1)

    # Flush stitched webbing strap slot loops seated DIRECTLY onto BackPanel edges (ZERO floating tabs!)
    slbm = bmesh.new()
    for sz_c in (0.730, 0.684):
        iz_near = min(range(nz + 1), key=lambda k: abs(grid_out[k][0].z - sz_c))
        for iy_end in (0, ny):
            ep_out = grid_out[iz_near][iy_end]
            ep_in = grid_in[iz_near][iy_end]
            mid_p = 0.5 * (ep_out + ep_in)
            inward_y = 0.0065 if iy_end == 0 else -0.0065
            # Solid cuff overlapping panel face & rim flush so strap exits straight from loop!
            _append_box_to_bm(
                slbm,
                Vector((mid_p.x + side * 0.0018, mid_p.y + inward_y, sz_c)),
                (panel_t + 0.0044, 0.015, 0.030),
            )
    bmesh.ops.recalc_face_normals(slbm, faces=slbm.faces)
    slme = bpy.data.meshes.new("Elena_RightHolster_StrapSlots")
    slbm.to_mesh(slme)
    slbm.free()
    slots_obj = bpy.data.objects.new("Elena_RightHolster_StrapSlots", slme)
    col.objects.link(slots_obj)
    assign_mat_and_finish(slots_obj, mats["webbing_olive"], angle_deg=40.0, bevel_width=0.0006, bevel_segments=1)

    # 4. EMPTY Double-Walled Hollow Vertical MOLLE Holster Body (ZERO pistol/weapon!)
    # Find outer face X of BackPanel across holster zone [0.660, 0.802], y ∈ [-0.034, +0.018]
    hz_lo, hz_hi = 0.660, 0.802
    hy_mid = -0.008
    h_half_y = 0.025  # 50 mm front-to-back outer sheath
    h_depth_x = 0.031  # 31 mm outward thickness (hollow cavity 19 mm inside!)
    wall_t = 0.0055

    panel_out_x_max = max(abs(v.co.x) for v in panel_obj.data.vertices if hz_lo <= v.co.z <= hz_hi and abs(v.co.y - hy_mid) <= h_half_y + 0.01)
    hx_in = side * (panel_out_x_max - 0.0018)  # seated firmly onto BackPanel outer face
    hx_out = side * (panel_out_x_max + h_depth_x)
    hx_mid = 0.5 * (hx_in + hx_out)

    # Construct true hollow open-top rectangular-beveled sheath (double-walled manifold tube w/ closed bottom!)
    def _rect_loop(x0, x1, y0, y1, z):
        # 8-pt chamfered rounded rectangle loop in (x, y) around perimeter (CCW viewed from +Z)
        c = 0.0045
        lo_x, hi_x = min(x0, x1), max(x0, x1)
        return [
            Vector((lo_x + c, y0, z)), Vector((hi_x - c, y0, z)),
            Vector((hi_x, y0 + c, z)), Vector((hi_x, y1 - c, z)),
            Vector((hi_x - c, y1, z)), Vector((lo_x + c, y1, z)),
            Vector((lo_x, y1 - c, z)), Vector((lo_x, y0 + c, z)),
        ]

    # Outer & inner profiles from bottom floor up to open top lip (tapered very slightly narrower toward bottom)
    hbm = bmesh.new()
    outer_rings = []
    inner_rings = []
    z_levels = [hz_lo, hz_lo + 0.025, hz_lo + 0.075, hz_hi - 0.010, hz_hi]
    for z in z_levels:
        t = (z - hz_lo) / (hz_hi - hz_lo)
        yw = h_half_y * (0.86 + 0.14 * (t ** 0.7))
        dx_t = h_depth_x * (0.90 + 0.10 * t)
        ox0 = side * (panel_out_x_max - 0.0015)
        ox1 = side * (panel_out_x_max + dx_t)
        outer_rings.append([hbm.verts.new(p) for p in _rect_loop(ox0, ox1, hy_mid - yw, hy_mid + yw, z)])
        if z >= hz_lo + 0.009:
            ix0 = side * (panel_out_x_max - 0.0015 + wall_t)
            ix1 = side * (panel_out_x_max + dx_t - wall_t)
            iyw = max(0.010, yw - wall_t)
            inner_rings.append([hbm.verts.new(p) for p in _rect_loop(ix0, ix1, hy_mid - iyw, hy_mid + iyw, z)])
    # Also add cavity floor ring right above bottom wall
    ix0_f = side * (panel_out_x_max - 0.0015 + wall_t)
    ix1_f = side * (panel_out_x_max + h_depth_x * 0.90 - wall_t)
    iyw_f = max(0.009, h_half_y * 0.86 - wall_t)
    inner_rings.insert(0, [hbm.verts.new(p) for p in _rect_loop(ix0_f, ix1_f, hy_mid - iyw_f, hy_mid + iyw_f, hz_lo + 0.008)])

    np_ = 8
    for k in range(len(outer_rings) - 1):
        a, b = outer_rings[k], outer_rings[k + 1]
        for j in range(np_):
            jn = (j + 1) % np_
            hbm.faces.new((a[j], a[jn], b[jn], b[j]))
    for k in range(len(inner_rings) - 1):
        a, b = inner_rings[k], inner_rings[k + 1]
        for j in range(np_):
            jn = (j + 1) % np_
            hbm.faces.new((a[j], b[j], b[jn], a[jn]))
    # Top open mouth rim bridging outer_rings[-1] <-> inner_rings[-1]
    ot, it = outer_rings[-1], inner_rings[-1]
    for j in range(np_):
        jn = (j + 1) % np_
        hbm.faces.new((ot[j], ot[jn], it[jn], it[j]))
    # Close outer bottom & inner cavity floor
    hbm.faces.new(list(reversed(outer_rings[0])))
    hbm.faces.new(inner_rings[0])

    bmesh.ops.recalc_face_normals(hbm, faces=hbm.faces)
    hme = bpy.data.meshes.new("Elena_RightHolster_Body")
    hbm.to_mesh(hme)
    hbm.free()
    holster_obj = bpy.data.objects.new("Elena_RightHolster_Body", hme)
    col.objects.link(holster_obj)
    assign_mat_and_finish(holster_obj, mats["cordura_olive"], angle_deg=42.0, bevel_width=0.0008, bevel_segments=1)

    # Dark recessed interior floor/depth liner (guarantees unmistakably deep EMPTY mouth from every angle!)
    dbm = bmesh.new()
    _append_box_to_bm(dbm, Vector((hx_mid, hy_mid, hz_hi - 0.022)), (h_depth_x - wall_t * 2.1, h_half_y * 2.0 - wall_t * 2.1, 0.003))
    bmesh.ops.recalc_face_normals(dbm, faces=dbm.faces)
    dme = bpy.data.meshes.new("Elena_RightHolster_EmptyCavityShadow")
    dbm.to_mesh(dme)
    dbm.free()
    cav_obj = bpy.data.objects.new("Elena_RightHolster_EmptyCavityShadow", dme)
    col.objects.link(cav_obj)
    assign_mat_and_finish(cav_obj, mats["elastic_charcoal"], angle_deg=42.0)

    # 5. Outer Holster MOLLE Webbing Bands & Side Spine Strips
    mbm = bmesh.new()
    for mz in (0.712, 0.752):
        # Wrap band around front + outer + rear face of holster sheath
        _append_box_to_bm(mbm, Vector((hx_out + side * 0.0020, hy_mid, mz)), (0.0042, h_half_y * 2.0 + 0.004, 0.020))
        _append_box_to_bm(mbm, Vector((hx_mid, hy_mid - h_half_y - 0.0018, mz)), (h_depth_x + 0.004, 0.0040, 0.020))
        _append_box_to_bm(mbm, Vector((hx_mid, hy_mid + h_half_y + 0.0018, mz)), (h_depth_x + 0.004, 0.0040, 0.020))
    # Vertical outer PALS spine rib & side stiffener welt matching refs/back.jpg
    _append_box_to_bm(mbm, Vector((hx_out + side * 0.0032, hy_mid, 0.731)), (0.0048, 0.016, 0.092))
    # Molded pivot anchor tabs front & rear near top lip for curved bail loop
    for sy in (-1.0, 1.0):
        _append_box_to_bm(mbm, Vector((hx_mid, hy_mid + sy * (h_half_y + 0.0022), hz_hi - 0.009)), (0.013, 0.0065, 0.015))
    bmesh.ops.recalc_face_normals(mbm, faces=mbm.faces)
    mme = bpy.data.meshes.new("Elena_RightHolster_MOLLE")
    mbm.to_mesh(mme)
    mbm.free()
    molle_obj = bpy.data.objects.new("Elena_RightHolster_MOLLE", mme)
    col.objects.link(molle_obj)
    assign_mat_and_finish(molle_obj, mats["webbing_olive"], angle_deg=40.0, bevel_width=0.0006, bevel_segments=1)

    # 6. Curved Top Retention Bungee / Bail Loop arcing gracefully over EMPTY mouth (refs/front & back!)
    bail_pts = []
    n_arc = 20
    arch_rx = h_half_y + 0.003
    arch_rz = 0.042
    for i in range(n_arc + 1):
        a = math.pi * (i / n_arc)  # 0 (rear +Y) -> pi (front -Y)
        by = hy_mid + math.cos(a) * arch_rx
        bz = hz_hi - 0.006 + math.sin(a) * arch_rz
        # Slight outward cant so it reads cleanly in front & back views
        bx = hx_mid + side * 0.0015 * math.sin(a)
        bail_pts.append(Vector((bx, by, bz)))
    bail_obj = cu.create_tube_along_points(
        name="Elena_RightHolster_BailLoop",
        points=bail_pts,
        radius=0.0028,
        sides=12,
        closed_caps=True,
        col=col,
    )
    assign_mat_and_finish(bail_obj, mats["elastic_charcoal"], angle_deg=48.0)

    # 7. Small bottom gunmetal drain grommet
    gbm = bmesh.new()
    segs = 18
    gc = Vector((hx_mid, hy_mid, hz_lo - 0.0008))
    prof_g = [(0.0024, -0.0016), (0.0056, -0.0016), (0.0056, 0.0008), (0.0044, 0.0016), (0.0024, 0.0016)]
    grings = [[gbm.verts.new(gc + Vector((math.cos(2 * math.pi * s / segs) * rr, math.sin(2 * math.pi * s / segs) * rr, zz))) for (rr, zz) in prof_g] for s in range(segs)]
    for s in range(segs):
        r0, r1 = grings[s], grings[(s + 1) % segs]
        for j in range(len(prof_g)):
            jn = (j + 1) % len(prof_g)
            gbm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
    bmesh.ops.recalc_face_normals(gbm, faces=gbm.faces)
    gme = bpy.data.meshes.new("Elena_RightHolster_DrainGrommet")
    gbm.to_mesh(gme)
    gbm.free()
    grom_obj = bpy.data.objects.new("Elena_RightHolster_DrainGrommet", gme)
    col.objects.link(grom_obj)
    assign_mat_and_finish(grom_obj, mats["gunmetal"], angle_deg=42.0)

    # 8. TWO parallel horizontal olive thigh straps w/ twin front Fastex buckles (RIGHT -X thigh ONLY!)
    up_objs, up_st = build_right_thigh_strap(
        "Elena_RightHolster_ThighUpper",
        z_mid_center=0.720,
        tilt_outer_lift=0.010,
        strap_width=0.024,
        leg_center_fn=leg_R_fn,
        bvh_targets_R=bvh_targets_R,
        col=col,
        mats=mats,
    )
    lo_objs, lo_st = build_right_thigh_strap(
        "Elena_RightHolster_ThighLower",
        z_mid_center=0.674,
        tilt_outer_lift=0.010,
        strap_width=0.024,
        leg_center_fn=leg_R_fn,
        bvh_targets_R=bvh_targets_R,
        col=col,
        mats=mats,
    )

    right_upleg_objs = [hanger_obj, hbk_obj, panel_obj, slots_obj, holster_obj, cav_obj, molle_obj, bail_obj, grom_obj] + up_objs + lo_objs
    all_ws = [o.matrix_world @ v.co for o in right_upleg_objs for v in o.data.vertices]
    stats = {
        "holster_empty_weaponless": True,
        "holster_cavity_interior_depth_m": round(hz_hi - (hz_lo + 0.008), 4),
        "x_span_m": [round(min(p.x for p in all_ws), 5), round(max(p.x for p in all_ws), 5)],
        "y_span_m": [round(min(p.y for p in all_ws), 5), round(max(p.y for p in all_ws), 5)],
        "z_span_m": [round(min(p.z for p in all_ws), 5), round(max(p.z for p in all_ws), 5)],
        "thigh_upper": up_st,
        "thigh_lower": lo_st,
        "strap_gap_mm": round((up_st["outer_bot_z_m"] - (lo_st["outer_bot_z_m"] + 0.024)) * 1000.0, 2),
        "hanger_top_z_m": round(z_top, 5),
        "belt_cuff_bot_z_m": 1.0113,
    }
    return [cuff_obj], right_upleg_objs, stats


# ---------------------------------------------------------------------------
# 8. Weight Assignment & Audits (Hips on belt/pouches, RightUpLeg rigid on rig!)
# ---------------------------------------------------------------------------

def assign_rigid_bone_weight(obj: bpy.types.Object, bone_name: str) -> None:
    obj.vertex_groups.clear()
    vg = obj.vertex_groups.new(name=bone_name)
    idxs = [v.index for v in obj.data.vertices]
    vg.add(idxs, 1.0, "REPLACE")


def audit_weights(all_objs: Sequence[bpy.types.Object]) -> dict:
    over4 = 0
    bad_sum = 0
    unweighted = 0
    world_bad_lr = []
    per_obj = {}
    for o in all_objs:
        mw = o.matrix_world
        vgs = {g.index: g.name for g in o.vertex_groups}
        obj_bad_lr = 0
        bones_used = set()
        for v in o.data.vertices:
            ws = [(vgs[g.group], g.weight) for g in v.groups if g.weight > 1e-6]
            if not ws:
                unweighted += 1
                continue
            if len(ws) > 4:
                over4 += 1
            if abs(sum(w for _, w in ws) - 1.0) > 1e-3:
                bad_sum += 1
            p = mw @ v.co
            for bn, wt in ws:
                bones_used.add(bn)
                if wt > 0.05:
                    if ("Left" in bn or bn.endswith("_L")) and p.x < -0.025:
                        obj_bad_lr += 1
                        if len(world_bad_lr) < 20:
                            world_bad_lr.append({"obj": o.name, "bone": bn, "w": round(wt, 4), "x": round(p.x, 5)})
                    if ("Right" in bn or bn.endswith("_R")) and p.x > 0.025:
                        obj_bad_lr += 1
                        if len(world_bad_lr) < 20:
                            world_bad_lr.append({"obj": o.name, "bone": bn, "w": round(wt, 4), "x": round(p.x, 5)})
        per_obj[o.name] = {"bones": sorted(bones_used), "world_bad_lr": obj_bad_lr}
    return {
        "unweighted": unweighted,
        "over_4": over4,
        "bad_sum": bad_sum,
        "world_bad_lr": world_bad_lr,
        "world_bad_lr_count": len(world_bad_lr),
        "per_object": per_obj,
    }


def audit_bvh_clearance(
    part_objs: Sequence[bpy.types.Object],
    target_bvh_fn,
    center_fn_by_name,
) -> dict:
    total_vpen = 0
    total_fpen = 0
    min_v_mm = 9999.0
    min_f_mm = 9999.0
    per_obj = {}
    for obj in part_objs:
        cfn = center_fn_by_name(obj.name)
        target_bvh, max_probe_r = target_bvh_fn(obj.name)
        me = obj.data
        vpen = fpen = 0
        ov_min = of_min = 9999.0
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
                ov_min = min(ov_min, clr_mm)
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
                        of_min = min(of_min, clr_mm)
                        if clr_mm < -0.05:
                            fpen += 1
        total_vpen += vpen
        total_fpen += fpen
        min_v_mm = min(min_v_mm, ov_min)
        min_f_mm = min(min_f_mm, of_min)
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


# ---------------------------------------------------------------------------
# 9. Main Build & Verification Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    cu.reset_scene(enable_extensions=False)
    m2 = json.loads(SUIT_META.read_text(encoding="utf-8"))
    crotch_z = float(m2["crotch_outer_z_m"])

    ref_col = cu.ensure_collection("_RefContext")
    suit_objs = append_ref_meshes(SUIT_BLEND, ref_col)
    base_objs = append_ref_meshes(BASE_BODY_BLEND, ref_col, keep_names={"Elena_BaseBody"})

    bvh_suit = cu.build_bvh_from_objects(suit_objs, evaluated=True)
    bvh_base = cu.build_bvh_from_objects(base_objs, evaluated=True)
    bvh_suit_R = build_side_bvh(suit_objs, -1.0, evaluated=True)
    bvh_base_R = build_side_bvh(base_objs, -1.0, evaluated=True)
    bvh_targets = [bvh_suit, bvh_base]
    bvh_targets_R = [bvh_suit_R, bvh_base_R]

    mats = {
        "cordura_olive": build_pbr_tex_material(
            "Mat_Elena_Belt_CorduraOlive", "cordura_olive", world_tile_m=0.145,
            metallic=0.0, specular_ior=0.35, normal_strength=1.05, ao_dark=0.48, ao_dist=0.048, scalar_rough_default=0.83,
        ),
        "webbing_olive": build_pbr_tex_material(
            "Mat_Elena_Belt_WebbingOlive", "webbing_olive_duty", world_tile_m=0.115,
            metallic=0.0, specular_ior=0.34, normal_strength=1.10, ao_dark=0.45, ao_dist=0.040, scalar_rough_default=0.85,
        ),
        "elastic_charcoal": build_pbr_tex_material(
            "Mat_Elena_Belt_ElasticCharcoal", "elastic_charcoal", world_tile_m=0.075,
            metallic=0.0, specular_ior=0.32, normal_strength=1.05, ao_dark=0.46, ao_dist=0.032, scalar_rough_default=0.84,
        ),
        "shell_crimson": build_pbr_tex_material(
            "Mat_Elena_Shell_Crimson", "shell_crimson", world_tile_m=0.055,
            metallic=0.0, specular_ior=0.52, coat_weight=0.12, coat_roughness=0.28,
            normal_strength=0.90, ao_dark=0.35, ao_dist=0.025, scalar_rough_default=0.40,
        ),
        "shell_brass": build_pbr_tex_material(
            "Mat_Elena_Shell_Brass", "shell_brass", world_tile_m=0.045,
            metallic=0.92, specular_ior=0.60, normal_strength=0.85, ao_dark=0.30, ao_dist=0.020, scalar_rough_default=0.24,
        ),
        "polymer_black": build_pbr_tex_material(
            "Mat_Elena_Belt_PolymerBlack", "polymer_buckle_black", world_tile_m=0.060,
            metallic=0.04, specular_ior=0.50, coat_weight=0.08, coat_roughness=0.34,
            normal_strength=0.85, ao_dark=0.42, ao_dist=0.028, scalar_rough_default=0.50,
        ),
        "gunmetal": build_pbr_tex_material(
            "Mat_Elena_Hardware_Gunmetal", "grommet_gunmetal", world_tile_m=0.040,
            metallic=0.86, specular_ior=0.55, normal_strength=0.80, ao_dark=0.32, ao_dist=0.018, scalar_rough_default=0.34,
        ),
        "decon_dark": build_pbr_tex_material(
            "Mat_Elena_Belt_DeconDark", "decon_matte_dark", world_tile_m=0.060,
            metallic=0.18, specular_ior=0.48, normal_strength=0.85, ao_dark=0.40, ao_dist=0.025, scalar_rough_default=0.46,
        ),
    }

    part_col = cu.ensure_collection(COLLECTION_NAME)
    leg_R_fn = _make_leg_center_fn(m2["suit_thigh_slices_R"])

    # A. Single wide olive/charcoal duty belt + centered Fastex buckle + rear 2x2 gunmetal grommets
    belt_info = build_waist_duty_belt(part_col, bvh_targets, mats)
    hips_objs: list[bpy.types.Object] = list(belt_info["hips_objects"])

    # B. FRONT-RIGHT (-X): EXACTLY 4 vertical 12ga shotgun shells (brass UP, crimson hulls below elastic)
    shell_objs, shell_stats = build_shotgun_shell_carrier(belt_info, part_col, mats)
    hips_objs.extend(shell_objs)

    # C. BACK-RIGHT (-X): Compact lumbar snap-button flap pouch + outer-right hip utility pouch
    lumbar_objs, lumbar_stats = build_belt_pouch(
        "Elena_Belt_RearLumbarPouch", belt_info,
        theta_center=math.radians(116.0), width=0.046, height=0.072, depth=0.028,
        z_center=1.041, flap_drop_frac=0.56, has_center_strap=False, has_snap_button=True,
        col=part_col, mats=mats,
    )
    rhip_objs, rhip_stats = build_belt_pouch(
        "Elena_Belt_RightHipPouch", belt_info,
        theta_center=math.radians(156.0), width=0.052, height=0.080, depth=0.032,
        z_center=1.038, flap_drop_frac=0.58, has_center_strap=True, has_snap_button=False,
        col=part_col, mats=mats,
    )
    hips_objs.extend(lumbar_objs + rhip_objs)

    # D. FRONT-LEFT (+X): 3 tall narrow olive-drab flap mag pouches side-by-side (outer-radius Euclidean spaced!)
    env_fn = belt_info["env_fn"]
    mag_depth = 0.031
    mag_mid_off = belt_info["belt_outer_offset_m"] - 0.0010 + mag_depth * 0.5
    mag_th1 = math.radians(-58.0)
    mag_th2 = _step_theta_by_outer_dist(env_fn, mag_mid_off, mag_th1, +1.0, 0.0385)
    mag_th3 = _step_theta_by_outer_dist(env_fn, mag_mid_off, mag_th2, +1.0, 0.0385)
    mag_stats = []
    for mi, mth in enumerate((mag_th1, mag_th2, mag_th3), start=1):
        mobjs, mst = build_belt_pouch(
            f"Elena_Belt_LeftMagPouch_{mi}", belt_info,
            theta_center=mth, width=0.0335, height=0.095, depth=mag_depth,
            z_center=1.034, flap_drop_frac=0.60, has_center_strap=True, has_snap_button=False,
            col=part_col, mats=mats,
        )
        hips_objs.extend(mobjs)
        mag_stats.append(mst)

    # E. LEFT (+X): Subtle dark capped decon canister/strobe tucked snugly behind mag 3
    decon_off = belt_info["belt_outer_offset_m"] + 0.0145
    decon_th = _step_theta_by_outer_dist(env_fn, decon_off, mag_th3, +1.0, 0.0320)
    decon_objs, decon_stats = build_left_decon_canister(belt_info, decon_th, part_col, mats)
    hips_objs.extend(decon_objs)

    # F. LEFT (+X): Wider rear-left hip utility pouch closer behind decon (refs/left_profile.jpg, refs/back.jpg)
    lrear_th = math.radians(20.0)
    lrear_objs, lrear_stats = build_belt_pouch(
        "Elena_Belt_LeftRearPouch", belt_info,
        theta_center=lrear_th, width=0.058, height=0.088, depth=0.034,
        z_center=1.035, flap_drop_frac=0.60, has_center_strap=True, has_snap_button=False,
        col=part_col, mats=mats,
    )
    hips_objs.extend(lrear_objs)

    # G. RIGHT THIGH (-X): EMPTY olive-drab vertical MOLLE drop-leg holster + twin horizontal straps!
    #    (ZERO holster or thigh straps on LEFT +X thigh!)
    holster_cuff_objs, right_upleg_objs, holster_stats = build_right_empty_holster_rig(
        belt_info, leg_R_fn, bvh_targets_R, bvh_targets, part_col, mats
    )
    hips_objs.extend(holster_cuff_objs)

    # Enforce strict BVH radial clearance on all belt pouches/shells/decon against suit + body
    for o in hips_objs:
        if o.name.startswith("Elena_DutyBelt_Padding"):
            continue
        _enforce_obj_outside_bvh_radial(o, bvh_targets, lambda _z: (0.0, 0.0), min_clearance_m=0.0020, start_r=0.45)

    # Assign exact rigid weights
    for o in hips_objs:
        assign_rigid_bone_weight(o, "mixamorig:Hips")
    for o in right_upleg_objs:
        assign_rigid_bone_weight(o, "mixamorig:RightUpLeg")

    all_part_objs = hips_objs + right_upleg_objs

    # Final naming, scale=1, unused slots stripped
    for o in all_part_objs:
        o.data.name = o.name
        if o.material_slots:
            used = {p.material_index for p in o.data.polygons}
            for idx in range(len(o.material_slots) - 1, -1, -1):
                if idx not in used:
                    o.active_material_index = idx
                    bpy.ops.object.material_slot_remove()

    # Clearance audit vs 02 suit & 00 base body
    def _cfn(name: str):
        if name.startswith("Elena_RightHolster_") and "BeltCuff" not in name and "Hanger" not in name:
            return leg_R_fn
        if "Hanger" in name:
            return lambda z: (0.0, 0.0) if z > 0.86 else leg_R_fn(z)
        return lambda _z: (0.0, 0.0)

    def _s_bvh_fn(name: str):
        if name.startswith("Elena_RightHolster_") and "BeltCuff" not in name and "Hanger" not in name:
            return bvh_suit_R, 0.34
        return bvh_suit, 0.45

    def _b_bvh_fn(name: str):
        if name.startswith("Elena_RightHolster_") and "BeltCuff" not in name and "Hanger" not in name:
            return bvh_base_R, 0.34
        return bvh_base, 0.45

    audit_suit = audit_bvh_clearance(all_part_objs, _s_bvh_fn, _cfn)
    audit_base = audit_bvh_clearance(all_part_objs, _b_bvh_fn, _cfn)
    weight_audit = audit_weights(all_part_objs)

    # Check left thigh (+X, Z < 0.90) strictly empty!
    left_thigh_hits = [
        o.name for o in all_part_objs
        if any((o.matrix_world @ v.co).x > 0.01 and (o.matrix_world @ v.co).z < 0.90 for v in o.data.vertices)
    ]

    # Check disconnected component counts on shells
    def _count_components(obj_name: str) -> int:
        o = bpy.data.objects[obj_name]
        bm = bmesh.new()
        bm.from_mesh(o.data)
        seen = set()
        cc = 0
        for v in bm.verts:
            if v.index in seen:
                continue
            cc += 1
            st = [v]
            seen.add(v.index)
            while st:
                cur = st.pop()
                for e in cur.link_edges:
                    ov = e.other_vert(cur)
                    if ov.index not in seen:
                        seen.add(ov.index)
                        st.append(ov)
        bm.free()
        return cc

    shell_hull_comps = _count_components("Elena_Belt_ShotgunShells_CrimsonHulls")
    shell_brass_comps = _count_components("Elena_Belt_ShotgunShells_BrassHeads")

    # Remove _RefContext cleanly & purge orphans
    for o in list(ref_col.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.collections.remove(ref_col)
    for _ in range(4):
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    bpy.ops.file.pack_all()

    mesh_stats = {}
    tot_v = tot_p = tot_nm = tot_za = tot_lv = tot_ng12 = 0
    for o in sorted(all_part_objs, key=lambda x: x.name):
        bm = bmesh.new()
        bm.from_mesh(o.data)
        nm = sum(1 for e in bm.edges if not e.is_manifold)
        za = sum(1 for f in bm.faces if f.calc_area() <= 1e-8)
        lv = sum(1 for v in bm.verts if not v.link_edges)
        ng12 = sum(1 for f in bm.faces if len(f.verts) > 12)
        nv, np_ = len(bm.verts), len(bm.faces)
        bm.free()
        tot_v += nv; tot_p += np_; tot_nm += nm; tot_za += za; tot_lv += lv; tot_ng12 += ng12
        ws = [o.matrix_world @ v.co for v in o.data.vertices]
        mesh_stats[o.name] = {
            "verts": nv, "polys": np_, "nm": nm, "za": za, "lv": lv, "ngons_gt12": ng12,
            "data_name": o.data.name,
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
        "part": "05_belt_pouches_holster",
        "collection": COLLECTION_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "crotch_outer_z_m_ref": crotch_z,
        "upper_strap_below_crotch_mm": round((crotch_z - holster_stats["thigh_upper"]["z_span_m"][1]) * 1000.0, 2),
        "lower_strap_above_knee_arc_0638_mm": round((holster_stats["thigh_lower"]["z_span_m"][0] - 0.638) * 1000.0, 2),
        "belt": {k: v for k, v in belt_info.items() if k not in ("env_fn", "hips_objects")},
        "asymmetry_audit": {
            "weaponless": True,
            "left_thigh_objects_below_090": left_thigh_hits,
            "front_right_shell_count_hull_components": shell_hull_comps,
            "front_right_shell_count_brass_components": shell_brass_comps,
            "front_left_mag_pouch_count": len(mag_stats),
            "right_holster_empty_weaponless": True,
        },
        "shotgun_shells": shell_stats,
        "back_right_lumbar_pouch": lumbar_stats,
        "right_hip_pouch": rhip_stats,
        "left_mag_pouches": mag_stats,
        "left_decon_canister": decon_stats,
        "left_rear_pouch": lrear_stats,
        "right_empty_holster": holster_stats,
        "bvh_clearance_vs_02_suit": audit_suit,
        "bvh_clearance_vs_00_base_body": audit_base,
        "weight_audit": weight_audit,
        "totals": {
            "objects": len(all_part_objs),
            "verts": tot_v, "polys": tot_p,
            "nm": tot_nm, "za": tot_za, "lv": tot_lv, "ngons_gt12": tot_ng12,
        },
        "materials_audit": mat_audit,
        "unpacked_images": unpacked,
        "mesh_stats": mesh_stats,
    }

    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    print(
        f"[elena-belt] SAVED {OUT_BLEND} | objs={len(all_part_objs)} v={tot_v} p={tot_p} "
        f"nm={tot_nm} za={tot_za} lv={tot_lv} ng12={tot_ng12} unpacked={len(unpacked)}",
        flush=True,
    )
    print(
        f"[elena-belt] SHELLS: hull_comps={shell_hull_comps} brass_comps={shell_brass_comps} "
        f"mags={len(mag_stats)} left_thigh_hits={left_thigh_hits}",
        flush=True,
    )
    print(
        f"[elena-belt] STRAPS: upper_z={holster_stats['thigh_upper']['z_span_m']} "
        f"(below crotch={meta['upper_strap_below_crotch_mm']}mm) | "
        f"lower_z={holster_stats['thigh_lower']['z_span_m']} "
        f"(above knee_arc={meta['lower_strap_above_knee_arc_0638_mm']}mm)",
        flush=True,
    )
    print(
        f"[elena-belt] BVH vs 02: vpen={audit_suit['total_vert_pen']} fpen={audit_suit['total_face_5x5_pen']} "
        f"min_v={audit_suit['min_vert_clr_mm']} min_f={audit_suit['min_5x5_clr_mm']}",
        flush=True,
    )
    print(
        f"[elena-belt] BVH vs 00: vpen={audit_base['total_vert_pen']} fpen={audit_base['total_face_5x5_pen']} "
        f"min_v={audit_base['min_vert_clr_mm']} min_f={audit_base['min_5x5_clr_mm']}",
        flush=True,
    )
    print(
        f"[elena-belt] WEIGHTS: unw={weight_audit['unweighted']} over4={weight_audit['over_4']} "
        f"bad_sum={weight_audit['bad_sum']} world_bad_lr={weight_audit['world_bad_lr_count']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
