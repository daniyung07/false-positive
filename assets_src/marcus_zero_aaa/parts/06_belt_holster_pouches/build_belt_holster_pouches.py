"""Build 06_belt_holster_pouches (PART_BELT_HOLSTER_POUCHES) for Sgt. Marcus 'Zero' Cole.

Blender 5.3.1 Hard Laws honored strictly:
  - Cycles CPU + OIDN + AgX - Punchy (no removed 4.x APIs).
  - Isolated collection `PART_BELT_HOLSTER_POUCHES` (base_body read-only for BVH fitting & removed before save).
  - Zero unused material slots, zero stray objects, zero non-manifold edges, zero zero-area/loose verts,
    zero n-gons > 12, scale=(1,1,1), roughness >= 0.045 everywhere, zero 2D photo projections.
  - All textures packed into belt_holster_pouches.blend.
  - Exports metadata.json with exact belt/holster/strap radii & Z spans for 07_combat_pants_legs.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
TEX_DIR = PART_DIR / "textures"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUT_BLEND = PART_DIR / "belt_holster_pouches.blend"
OUT_META = PART_DIR / "metadata.json"

sys.path.insert(0, str(SCRIPTS_DIR))
import common_utils as cu  # noqa: E402

COLLECTION_NAME = "PART_BELT_HOLSTER_POUCHES"

# Interface contract (meters, Blender Z-up, -Y forward, +X Left, -X Right)
BELT_Z_BOT = 1.015
BELT_Z_TOP = 1.063
BELT_Z_MID = 0.5 * (BELT_Z_BOT + BELT_Z_TOP)  # 1.039
BELT_HEIGHT = BELT_Z_TOP - BELT_Z_BOT          # 0.048
BELT_THICK = 0.007
BELT_CLEAR_M = 0.0135  # +10..14 mm outside base_body waist/hips (accounts for glute slope)

STRAP_UPPER_Z = 0.818  # 0.8005..0.8355
STRAP_LOWER_Z = 0.736  # 0.7185..0.7535
STRAP_HEIGHT = 0.035
STRAP_THICK = 0.0046
STRAP_CLEAR_M = 0.0138  # +12..16 mm outside base_body right thigh

# ---------------------------------------------------------------------------
# Material builders (image-driven seamless procedural PBR, roughness >= 0.045)
# ---------------------------------------------------------------------------

def _load_img(filename: str, colorspace: str) -> bpy.types.Image:
    path = TEX_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing texture {path}; run generate_textures.py first")
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    try:
        img.pack()
    except Exception:
        pass
    return img


def make_pbr_tex_mat(
    name: str,
    prefix: str,
    uv_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    normal_strength: float = 0.85,
    metallic: float = 0.0,
    rough_min: float = 0.045,
    rough_max: float = 0.96,
    sheen: float = 0.0,
    coat: float = 0.0,
    coat_rough: float = 0.35,
    ao_dark: float = 0.42,
    ao_dist: float = 0.035,
    spec_ior: float = 0.42,
    tint_mult: tuple[float, float, float] | None = None,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (700, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (320, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-900, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-700, 0)
    mp.inputs["Scale"].default_value = uv_scale
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    # Albedo
    tex_a = nt.nodes.new("ShaderNodeTexImage")
    tex_a.location = (-400, 260)
    tex_a.image = _load_img(f"{prefix}_albedo.png", "sRGB")
    nt.links.new(mp.outputs["Vector"], tex_a.inputs["Vector"])

    color_out = tex_a.outputs["Color"]
    if tint_mult is not None:
        mt = nt.nodes.new("ShaderNodeMix")
        mt.data_type = "RGBA"
        mt.blend_type = "MULTIPLY"
        mt.location = (-130, 290)
        mt.inputs["Factor"].default_value = 1.0
        mt.inputs["B"].default_value = (tint_mult[0], tint_mult[1], tint_mult[2], 1.0)
        nt.links.new(color_out, mt.inputs["A"])
        color_out = mt.outputs["Result"]

    # Crevice AO darkening for crisp pouch/buckle contact shadows
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.location = (-180, 480)
    ao.samples = 8
    ao.inputs["Distance"].default_value = ao_dist
    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.location = (80, 260)
    mix_ao.inputs["Factor"].default_value = ao_dark
    nt.links.new(color_out, mix_ao.inputs["A"])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

    # Roughness (strictly clamped >= 0.045)
    tex_r = nt.nodes.new("ShaderNodeTexImage")
    tex_r.location = (-400, -30)
    tex_r.image = _load_img(f"{prefix}_roughness.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], tex_r.inputs["Vector"])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (20, -30)
    mr.clamp = True
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 1.0
    mr.inputs["To Min"].default_value = max(0.045, rough_min)
    mr.inputs["To Max"].default_value = max(0.045, rough_max)
    # Use direct image range when caller passes full 0..1 span
    if rough_min <= 0.05 and rough_max >= 0.95:
        clamp_n = nt.nodes.new("ShaderNodeClamp")
        clamp_n.location = (20, -30)
        clamp_n.inputs["Min"].default_value = 0.045
        clamp_n.inputs["Max"].default_value = 0.98
        nt.links.new(tex_r.outputs["Color"], clamp_n.inputs["Value"])
        nt.links.new(clamp_n.outputs["Result"], bsdf.inputs["Roughness"])
    else:
        nt.links.new(tex_r.outputs["Color"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    # Normal (OpenGL +Y)
    tex_n = nt.nodes.new("ShaderNodeTexImage")
    tex_n.location = (-400, -320)
    tex_n.image = _load_img(f"{prefix}_normal.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], tex_n.inputs["Vector"])
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.location = (40, -300)
    nmap.space = "TANGENT"
    nmap.inputs["Strength"].default_value = normal_strength
    nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = spec_ior
    bsdf.inputs["Sheen Weight"].default_value = sheen
    bsdf.inputs["Sheen Roughness"].default_value = 0.65
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Coat Roughness"].default_value = max(0.045, coat_rough)
    return mat


def make_simple_mat(
    name: str,
    srgb_hex: str,
    roughness: float,
    metallic: float = 0.0,
    coat: float = 0.0,
) -> bpy.types.Material:
    h = srgb_hex.lstrip("#")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals)
    mat = bpy.data.materials.new(name=name)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*lin, 1.0)
    bsdf.inputs["Roughness"].default_value = max(0.045, roughness)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Coat Roughness"].default_value = 0.32
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    return mat


# ---------------------------------------------------------------------------
# Base Body BVH sampler & smooth cross-section math
# ---------------------------------------------------------------------------

def load_base_body_bvh() -> tuple[BVHTree, list[Vector], list[bpy.types.Object]]:
    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if n == "Marcus_BaseBody"]
    body = dt.objects[0]
    bpy.context.scene.collection.objects.link(body)
    deps = bpy.context.evaluated_depsgraph_get()
    ev = body.evaluated_get(deps)
    mesh = ev.to_mesh()
    mw = body.matrix_world
    verts = [mw @ v.co for v in mesh.vertices]
    polys = [list(p.vertices) for p in mesh.polygons]
    bvh = BVHTree.FromPolygons(verts, polys)
    ev.to_mesh_clear()
    return bvh, verts, [body]


def smooth_circular(vals: list[float], passes: int = 3) -> list[float]:
    arr = list(vals)
    n = len(arr)
    for _ in range(passes):
        nxt = []
        for i in range(n):
            nxt.append(0.25 * arr[(i - 1) % n] + 0.5 * arr[i] + 0.25 * arr[(i + 1) % n])
        arr = nxt
    return arr


def _ray_ring_radii(
    bvh: BVHTree,
    cx: float,
    cy: float,
    z: float,
    n: int = 96,
    rmax: float = 0.32,
    fallback: float = 0.14,
) -> list[float]:
    rs = []
    for i in range(n):
        ang = 2.0 * math.pi * i / n
        dx, dy = math.cos(ang), math.sin(ang)
        orig = Vector((cx + dx * rmax, cy + dy * rmax, z))
        hit, _nrm, _idx, _dist = bvh.ray_cast(orig, Vector((-dx, -dy, 0.0)), rmax * 1.15)
        if hit is not None:
            r = math.hypot(hit.x - cx, hit.y - cy)
            rs.append(r if r > 0.03 else fallback)
        else:
            rs.append(fallback)
    return rs


def sample_waist_envelope(bvh: BVHTree, z_levels: list[float], n: int = 96) -> tuple[tuple[float, float], list[float]]:
    """Measure waist center + smoothed max-radius envelope across belt Z span."""
    all_pts = []
    for z in z_levels:
        r0 = _ray_ring_radii(bvh, 0.0, 0.0, z, n=36, rmax=0.35, fallback=0.14)
        for i, r in enumerate(r0):
            ang = 2.0 * math.pi * i / 36
            all_pts.append((math.cos(ang) * r, math.sin(ang) * r))
    cy = 0.5 * (min(p[1] for p in all_pts) + max(p[1] for p in all_pts))
    cx = 0.0  # enforce exact midline X = 0.000

    # Envelope = per-angle max across belt Z levels so stiff scuba belt never dips into hollows
    max_r = [0.0] * n
    for z in z_levels:
        rs = _ray_ring_radii(bvh, cx, cy, z, n=n, rmax=0.35, fallback=0.14)
        for i, r in enumerate(rs):
            if r > max_r[i]:
                max_r[i] = r

    # Subtle convex bridging for small navel/spine valleys (only fills inward dips <= 8 mm)
    smoothed = smooth_circular(max_r, passes=4)
    bridged = [max(max_r[i], smoothed[i] + 0.0005) for i in range(n)]
    bridged = smooth_circular(bridged, passes=2)
    # Keep Left (+X) / Right (-X) belt cleanly balanced on midline
    sym = [0.0] * n
    for i in range(n):
        ang = 2.0 * math.pi * i / n
        # Mirror across X=0: (cos a, sin a) -> (-cos a, sin a) == pi - a
        j = round(((math.pi - ang) % (2.0 * math.pi)) / (2.0 * math.pi) * n) % n
        sym[i] = max(bridged[i], bridged[j])
    sym = smooth_circular(sym, passes=2)
    return (cx, cy), sym


def sample_right_thigh_ring(
    bvh: BVHTree,
    verts: list[Vector],
    z: float,
    n: int = 72,
    extra_check_zs: tuple[float, ...] = (),
) -> tuple[tuple[float, float], list[float]]:
    """Measure RIGHT (-X) thigh cross-section while guarding against hitting the LEFT (+X) thigh."""
    tv = [v for v in verts if abs(v.z - z) < 0.018 and v.x < -0.003]
    cx = 0.5 * (min(v.x for v in tv) + max(v.x for v in tv))
    cy = 0.5 * (min(v.y for v in tv) + max(v.y for v in tv))

    # Tight vertex-filtered polar ring using ONLY right-thigh vertices (x < -0.003)
    # so upper swollen thigh never inflates the strap into a rear bow gap!
    zs = [z]
    bins = [[] for _ in range(n)]
    for zc in zs:
        slab = [v for v in verts if abs(v.z - zc) < 0.010 and v.x < -0.003]
        if len(slab) < 40:
            slab = [v for v in verts if abs(v.z - zc) < 0.016 and v.x < -0.003]
        for v in slab:
            ang = math.atan2(v.y - cy, v.x - cx) % (2.0 * math.pi)
            idx = int(ang / (2.0 * math.pi) * n) % n
            bins[idx].append(math.hypot(v.x - cx, v.y - cy))

    rs = []
    for i in range(n):
        if bins[i]:
            sb = sorted(bins[i])
            qidx = min(len(sb) - 1, int(len(sb) * 0.92))
            rs.append(sb[qidx])
        else:
            # Interpolate from nearest populated neighbors
            found = []
            for d in range(1, n // 2):
                if bins[(i - d) % n]:
                    found.append(max(bins[(i - d) % n]))
                if bins[(i + d) % n]:
                    found.append(max(bins[(i + d) % n]))
                if found:
                    break
            rs.append(sum(found) / len(found) if found else 0.085)

    # Smooth & gently bridge concavity so elastic strap lies taut
    sm = smooth_circular(rs, passes=3)
    out = [max(rs[i] * 0.995, sm[i]) for i in range(n)]
    out = smooth_circular(out, passes=2)
    # Hard inner-thigh cap so strap never crosses X = -0.004 into left leg
    for i in range(n):
        ang = 2.0 * math.pi * i / n
        if math.cos(ang) > 0:
            x_outer = cx + math.cos(ang) * (out[i] + STRAP_CLEAR_M + STRAP_THICK)
            if x_outer > -0.003:
                out[i] = min(out[i], max(0.055, (-0.003 - cx) / math.cos(ang) - (STRAP_CLEAR_M + STRAP_THICK)))
    return (cx, cy), out


def eval_curve(cx: float, cy: float, rs: list[float], theta: float) -> tuple[Vector, Vector, Vector]:
    """Return (pos_xy0, outward_normal_xy0, tangent_ccw_xy0) on sampled closed polar curve."""
    n = len(rs)
    u = (theta % (2.0 * math.pi)) / (2.0 * math.pi) * n
    i0 = int(math.floor(u)) % n
    i1 = (i0 + 1) % n
    frac = u - math.floor(u)
    r = rs[i0] * (1.0 - frac) + rs[i1] * frac

    eps = 0.006
    um = ((theta - eps) % (2.0 * math.pi)) / (2.0 * math.pi) * n
    up = ((theta + eps) % (2.0 * math.pi)) / (2.0 * math.pi) * n
    rm = rs[int(math.floor(um)) % n] * (1.0 - (um - math.floor(um))) + rs[(int(math.floor(um)) + 1) % n] * (um - math.floor(um))
    rp = rs[int(math.floor(up)) % n] * (1.0 - (up - math.floor(up))) + rs[(int(math.floor(up)) + 1) % n] * (up - math.floor(up))

    p = Vector((cx + math.cos(theta) * r, cy + math.sin(theta) * r, 0.0))
    pm = Vector((cx + math.cos(theta - eps) * rm, cy + math.sin(theta - eps) * rm, 0.0))
    pp = Vector((cx + math.cos(theta + eps) * rp, cy + math.sin(theta + eps) * rp, 0.0))
    t = (pp - pm).normalized()
    nrm = Vector((t.y, -t.x, 0.0)).normalized()
    if nrm.dot(Vector((math.cos(theta), math.sin(theta), 0.0))) < 0:
        nrm = -nrm
    return p, nrm, t


def arc_length_table(cx: float, cy: float, rs: list[float], n_steps: int = 256) -> tuple[list[float], float]:
    s = [0.0]
    p_prev = eval_curve(cx, cy, rs, 0.0)[0]
    for k in range(1, n_steps + 1):
        p = eval_curve(cx, cy, rs, 2.0 * math.pi * k / n_steps)[0]
        s.append(s[-1] + (p - p_prev).length)
        p_prev = p
    return s, s[-1]


def theta_offset_by_arc(cx: float, cy: float, rs: list[float], theta0: float, arc_m: float) -> float:
    """Step along polar curve by signed arc length arc_m (meters)."""
    step = 0.002 if arc_m >= 0 else -0.002
    target = abs(arc_m)
    acc = 0.0
    th = theta0
    p_prev = eval_curve(cx, cy, rs, th)[0]
    while acc < target:
        th_n = th + step
        p = eval_curve(cx, cy, rs, th_n)[0]
        ds = (p - p_prev).length
        if acc + ds >= target:
            frac = (target - acc) / max(1e-8, ds)
            return th + step * frac
        acc += ds
        th = th_n
        p_prev = p
    return th


# ---------------------------------------------------------------------------
# Clean quad UV mesh builders
# ---------------------------------------------------------------------------

def finalize_obj(
    obj: bpy.types.Object,
    col: bpy.types.Collection,
    mat: bpy.types.Material,
    smooth_deg: float = 38.0,
    weighted_normal: bool = True,
) -> bpy.types.Object:
    cu.link_to_collection(obj, col)
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    cu.sanitize_mesh(obj, merge_dist=2e-5, apply_scale=True, remove_unused_materials=True, purge_orphans=False)
    cu.apply_smooth_by_angle(obj, angle_deg=smooth_deg, weighted_normal=weighted_normal)
    return obj


def _make_mesh_from_rings_uv(
    name: str,
    rings: list[list[Vector]],
    u_coords: list[float],
    v_coords: list[float],
    closed_u: bool = False,
    cap_ends: bool = True,
) -> bpy.types.Object:
    """Build manifold quad mesh with clean strip UVs (rings[iu][iv])."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    nu = len(rings)
    nv = len(rings[0])
    v_grid = [[bm.verts.new(p) for p in ring] for ring in rings]

    u_limit = nu if closed_u else nu - 1
    for i in range(u_limit):
        ni = (i + 1) % nu
        u0 = u_coords[i]
        u1 = u_coords[ni] if not (closed_u and i == nu - 1) else u_coords[-1]
        for j in range(nv):
            nj = (j + 1) % nv
            f = bm.faces.new((v_grid[i][j], v_grid[ni][j], v_grid[ni][nj], v_grid[i][nj]))
            v0 = v_coords[j]
            v1 = v_coords[nj]
            uvs = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv

    if not closed_u and cap_ends:
        f0 = bm.faces.new(list(reversed(v_grid[0])))
        for loop in f0.loops:
            loop[uv_layer].uv = (0.5, 0.5)
        f1 = bm.faces.new(v_grid[-1])
        for loop in f1.loops:
            loop[uv_layer].uv = (0.5, 0.5)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return bpy.data.objects.new(name, mesh)


def _assign_box_uv(obj: bpy.types.Object, tex_scale: float = 12.0) -> None:
    """Fast distortion-free triplanar box projection UV in local meters * tex_scale."""
    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uv_data = mesh.uv_layers.active.data
    verts = mesh.vertices
    for poly in mesh.polygons:
        nx, ny, nz = abs(poly.normal.x), abs(poly.normal.y), abs(poly.normal.z)
        for li in poly.loop_indices:
            v = verts[mesh.loops[li].vertex_index].co
            if nz >= nx and nz >= ny:
                uv_data[li].uv = (v.x * tex_scale, v.y * tex_scale)
            elif nx >= ny:
                uv_data[li].uv = (v.y * tex_scale, v.z * tex_scale)
            else:
                uv_data[li].uv = (v.x * tex_scale, v.z * tex_scale)


def _create_rounded_box_bm(
    bm: bmesh.types.BMesh,
    sx: float,
    sy: float,
    sz: float,
    bevel: float,
    segs: int = 2,
    matrix: Matrix = Matrix.Identity(4),
) -> list[bmesh.types.BMVert]:
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((sx, sy, sz, 1.0)))
    verts = ret["verts"]
    edges = list({e for v in verts for e in v.link_edges})
    if bevel > 1e-5:
        bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=segs, affect="EDGES", clamp_overlap=True)
    # Transform all newly created verts attached via faces
    geom_verts = list({v for v in bm.verts if v in verts} | set(bm.verts)) if len(bm.verts) < 2000 else verts
    if matrix != Matrix.Identity(4):
        bmesh.ops.transform(bm, matrix=matrix, verts=geom_verts)
    return geom_verts


def _new_rounded_box(
    name: str,
    sx: float,
    sy: float,
    sz: float,
    bevel: float = 0.002,
    segs: int = 2,
    matrix: Matrix = Matrix.Identity(4),
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((sx, sy, sz, 1.0)))
    if bevel > 1e-5:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=segs, affect="EDGES", clamp_overlap=True)
    bmesh.ops.transform(bm, matrix=matrix, verts=bm.verts)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return bpy.data.objects.new(name, mesh)


# ---------------------------------------------------------------------------
# 1. Stiffened Tactical Duty Belt + Stitching Rails + Keeper Loops
# ---------------------------------------------------------------------------

def build_duty_belt(
    col: bpy.types.Collection,
    waist_c: tuple[float, float],
    waist_rs: list[float],
    mats: dict[str, bpy.types.Material],
) -> tuple[bpy.types.Object, float, float]:
    """Build 4.8 cm tall x 7 mm thick beveled duty belt opening cleanly behind Cobra buckle."""
    cx, cy = waist_c
    # Gap centered at front (-pi/2) where Cobra buckle bridges the ends
    theta_front = -0.5 * math.pi
    gap_half_arc = 0.024  # ends terminate cleanly onto Cobra buckle slide pins at +/-26.8 mm
    # Actually build continuous main belt from front+gap around back to front-gap
    th_start = theta_offset_by_arc(cx, cy, waist_rs, theta_front, +gap_half_arc)
    th_end = theta_offset_by_arc(cx, cy, waist_rs, theta_front, -gap_half_arc) + 2.0 * math.pi

    n_u = 104
    hz = BELT_HEIGHT * 0.5
    ch = 0.0018
    # 10-point chamfered cross section (local offset d_out, dz)
    prof = [
        (0.0, -hz + ch),
        (ch * 0.7, -hz),
        (BELT_THICK - ch, -hz),
        (BELT_THICK, -hz + ch),
        (BELT_THICK, -hz * 0.45),
        (BELT_THICK, hz * 0.45),
        (BELT_THICK, hz - ch),
        (BELT_THICK - ch, hz),
        (ch * 0.7, hz),
        (0.0, hz - ch),
    ]
    v_prof = [0.0, 0.04, 0.14, 0.22, 0.40, 0.60, 0.78, 0.86, 0.96, 1.0]

    rings = []
    u_coords = []
    arc_acc = 0.0
    p_prev = None
    for i in range(n_u):
        u = i / (n_u - 1)
        th = th_start + u * (th_end - th_start)
        p, nrm, _t = eval_curve(cx, cy, waist_rs, th)
        p_in = Vector((p.x, p.y, BELT_Z_MID)) + nrm * BELT_CLEAR_M
        if p_prev is not None:
            arc_acc += (p_in - p_prev).length
        p_prev = p_in
        u_coords.append(arc_acc * 12.0)  # ~12 tiles/m horizontal scuba webbing
        rings.append([p_in + nrm * d + Vector((0.0, 0.0, dz)) for (d, dz) in prof])

    belt_obj = _make_mesh_from_rings_uv("Belt_Duty_Main", rings, u_coords, v_prof, closed_u=False, cap_ends=True)
    finalize_obj(belt_obj, col, mats["belt"], smooth_deg=42.0)

    # Subtle outer fold-back doubled scuba layer on both ends entering Cobra buckle bars
    for side_sgn, label in ((1.0, "L"), (-1.0, "R")):
        th_a = theta_offset_by_arc(cx, cy, waist_rs, theta_front, side_sgn * 0.025)
        th_b = theta_offset_by_arc(cx, cy, waist_rs, theta_front, side_sgn * 0.095)
        if th_a > th_b:
            th_a, th_b = th_b, th_a
        f_rings = []
        f_u = []
        acc = 0.0
        pp = None
        for i in range(14):
            th = th_a + (i / 13.0) * (th_b - th_a)
            p, nrm, _ = eval_curve(cx, cy, waist_rs, th)
            pb = Vector((p.x, p.y, BELT_Z_MID)) + nrm * (BELT_CLEAR_M + BELT_THICK - 0.0005)
            if pp is not None:
                acc += (pb - pp).length
            pp = pb
            f_u.append(acc * 12.0)
            hz_f = BELT_HEIGHT * 0.44
            t_f = 0.0032
            fp = [
                (0.0, -hz_f + 0.001), (0.001, -hz_f), (t_f - 0.001, -hz_f),
                (t_f, -hz_f + 0.001), (t_f, hz_f - 0.001), (t_f - 0.001, hz_f),
                (0.001, hz_f), (0.0, hz_f - 0.001),
            ]
            f_rings.append([pb + nrm * d + Vector((0.0, 0.0, dz)) for (d, dz) in fp])
        fb = _make_mesh_from_rings_uv(f"Belt_WebbingFold_{label}", f_rings, f_u, [0, 0.05, 0.15, 0.25, 0.75, 0.85, 0.95, 1.0], False, True)
        finalize_obj(fb, col, mats["belt"], smooth_deg=42.0)

    # Dual continuous raised inner-belt stitching rails (top & bottom edges)
    stitch_objs = []
    for z_rail, lbl in ((BELT_Z_BOT + 0.0055, "Bot"), (BELT_Z_TOP - 0.0055, "Top")):
        pts = []
        nrms = []
        for i in range(92):
            th = th_start + 0.03 + (i / 91.0) * (th_end - th_start - 0.06)
            p, nrm, _ = eval_curve(cx, cy, waist_rs, th)
            pts.append(Vector((p.x, p.y, z_rail)) + nrm * (BELT_CLEAR_M + BELT_THICK + 0.0005))
            nrms.append(nrm)
        st = cu.create_stitch_line(
            f"Belt_StitchRail_{lbl}",
            pts,
            Vector((0.0, 0.0, 1.0)),  # overridden cleanly below via tangent-radial dash
            stitch_len=0.006,
            gap_len=0.004,
            thread_radius=0.0008,
            col=col,
        )
        # Re-build stitch capsules aligned outward radially so they never sink along curved sides
        bpy.data.objects.remove(st, do_unlink=True)
        bm = bmesh.new()
        cum = [0.0]
        for p0, p1 in zip(pts[:-1], pts[1:]):
            cum.append(cum[-1] + (p1 - p0).length)
        total = cum[-1]
        s_pos = 0.0
        while s_pos + 0.006 <= total:
            def _samp(sv):
                for idx in range(len(cum) - 1):
                    if cum[idx] <= sv <= cum[idx + 1]:
                        t = (sv - cum[idx]) / max(1e-8, cum[idx + 1] - cum[idx])
                        return pts[idx].lerp(pts[idx + 1], t), nrms[idx].lerp(nrms[idx + 1], t).normalized()
                return pts[-1], nrms[-1]
            pa, na = _samp(s_pos)
            pb, _nb = _samp(s_pos + 0.006)
            dv = pb - pa
            if dv.length > 1e-5:
                mid = (pa + pb) * 0.5 + na * 0.00025
                mat = Matrix.Translation(mid) @ dv.normalized().to_track_quat("Z", "X").to_matrix().to_4x4()
                bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=6, radius1=0.00075, radius2=0.00075, depth=dv.length, matrix=mat)
            s_pos += 0.010
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        m = bpy.data.meshes.new(f"Belt_StitchRail_{lbl}")
        bm.to_mesh(m)
        bm.free()
        st = bpy.data.objects.new(f"Belt_StitchRail_{lbl}", m)
        _assign_box_uv(st, 16.0)
        finalize_obj(st, col, mats["stitch"], smooth_deg=45.0, weighted_normal=False)
        stitch_objs.append(st)

    # 4 slim nylon belt keeper loops (2 framing Cobra buckle, 2 on back flank)
    keeper_thetas = [
        (theta_offset_by_arc(cx, cy, waist_rs, theta_front, +0.068), "Front_L"),
        (theta_offset_by_arc(cx, cy, waist_rs, theta_front, -0.068), "Front_R"),
        (math.radians(74.0), "Back_L"),
        (math.radians(106.0), "Back_R"),
    ]
    for th_k, klbl in keeper_thetas:
        w_arc = 0.016
        tha = theta_offset_by_arc(cx, cy, waist_rs, th_k, -w_arc * 0.5)
        thb = theta_offset_by_arc(cx, cy, waist_rs, th_k, +w_arc * 0.5)
        extra_t = 0.0035 if "Front" in klbl else 0.0006
        rings_k = []
        for i in range(6):
            th = tha + (i / 5.0) * (thb - tha)
            p, nrm, _ = eval_curve(cx, cy, waist_rs, th)
            p0 = Vector((p.x, p.y, BELT_Z_MID)) + nrm * (BELT_CLEAR_M - 0.0012)
            # Loop tightly outside doubled webbing fold at front
            d_o = BELT_THICK + extra_t + 0.0032
            hz_k = BELT_HEIGHT * 0.5 + 0.0035
            prof_k = [
                (0.0, -hz_k), (d_o, -hz_k),
                (d_o + 0.0012, -hz_k + 0.0018),
                (d_o + 0.0012, hz_k - 0.0018),
                (d_o, hz_k), (0.0, hz_k),
                (-0.0010, hz_k - 0.0015), (-0.0010, -hz_k + 0.0015),
            ]
            rings_k.append([p0 + nrm * d + Vector((0.0, 0.0, dz)) for (d, dz) in prof_k])
        ko = _make_mesh_from_rings_uv(f"Belt_Keeper_{klbl}", rings_k, [i * 0.2 for i in range(6)], [k / 8.0 for k in range(8)], False, True)
        finalize_obj(ko, col, mats["black_webbing"], smooth_deg=40.0)

    # Return outer belt radius reference at front & sides for metadata
    r_front = eval_curve(cx, cy, waist_rs, theta_front)[0]
    r_left = eval_curve(cx, cy, waist_rs, 0.0)[0]
    return belt_obj, abs(r_front.y - cy) + BELT_CLEAR_M + BELT_THICK, abs(r_left.x - cx) + BELT_CLEAR_M + BELT_THICK


# ---------------------------------------------------------------------------
# 2. Center-Front AustriAlpin Cobra Quick-Release Buckle
# ---------------------------------------------------------------------------

def build_cobra_buckle(
    col: bpy.types.Collection,
    waist_c: tuple[float, float],
    waist_rs: list[float],
    mats: dict[str, bpy.types.Material],
) -> dict:
    """Precision 45mm AustriAlpin Cobra Pro Style buckle centered at X=0.000, -Y front."""
    cx, cy = waist_c
    th = -0.5 * math.pi
    p, nrm, tang = eval_curve(cx, cy, waist_rs, th)
    # Local frame: +X = character left (viewer right in front view), +Y = OUTWARD (-world Y), +Z = UP
    x_ax = Vector((1.0, 0.0, 0.0))
    y_ax = Vector((nrm.x, nrm.y, 0.0)).normalized()  # points toward -Y (outward front)
    # Ensure right-handed frame (+Z up)
    z_ax = x_ax.cross(y_ax).normalized()
    if z_ax.z < 0:
        z_ax = -z_ax
        x_ax = -x_ax

    origin = Vector((0.0, p.y, BELT_Z_MID)) + y_ax * (BELT_CLEAR_M + BELT_THICK * 0.52)
    rot_m = Matrix((
        (x_ax.x, y_ax.x, z_ax.x, 0.0),
        (x_ax.y, y_ax.y, z_ax.y, 0.0),
        (x_ax.z, y_ax.z, z_ax.z, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    base_xf = Matrix.Translation(origin) @ rot_m

    parts = []
    # Main body: total ~72 mm wide x 56 mm tall x 11.5 mm thick (matches 45 mm tactical Cobra)
    # Left half (+X local = Female outer frame? Actually viewer-left = -X, make female outer on -X, male tongue +X)
    # Female body shell (split top/bottom/outer walls around recessed center slot)
    fem_specs = [
        ("Cobra_Female_Back", (-0.017, -0.0038, 0.0), (0.036, 0.0038, 0.056), 0.0014),
        ("Cobra_Female_TopRail", (-0.017, 0.0018, 0.0235), (0.036, 0.0076, 0.009), 0.0014),
        ("Cobra_Female_BotRail", (-0.017, 0.0018, -0.0235), (0.036, 0.0076, 0.009), 0.0014),
        ("Cobra_Female_OuterBar", (-0.0335, 0.0012, 0.0), (0.0065, 0.0085, 0.056), 0.0015),
        ("Cobra_Female_MidBridge", (-0.0135, 0.0022, 0.0), (0.012, 0.0074, 0.036), 0.0012),
        # Center recessed bridge bevel strip
        ("Cobra_Female_CenterBevel", (-0.0055, 0.0034, 0.0), (0.0075, 0.0046, 0.048), 0.0010),
        # Male body interlocking side (+X)
        ("Cobra_Male_Plate", (0.0145, 0.0012, 0.0), (0.028, 0.0092, 0.048), 0.0014),
        ("Cobra_Male_OuterBar", (0.0330, 0.0010, 0.0), (0.0065, 0.0082, 0.054), 0.0015),
        ("Cobra_Male_TopRail", (0.0185, 0.0010, 0.0225), (0.031, 0.0078, 0.009), 0.0013),
        ("Cobra_Male_BotRail", (0.0185, 0.0010, -0.0225), (0.031, 0.0078, 0.009), 0.0013),
        # Solid backing seal behind center parting seam (zero pinhole leak)
        ("Cobra_Center_BackSeal", (0.000, -0.0022, 0.0), (0.028, 0.0040, 0.048), 0.0010),
        # Recessed center crossbar + vertical split ridge detail
        ("Cobra_Center_Bridge", (0.0015, 0.0042, 0.0), (0.011, 0.0034, 0.024), 0.0009),
        ("Cobra_Slide_Pin_L", (0.0265, 0.0006, 0.0), (0.0042, 0.0062, 0.046), 0.0012),
        ("Cobra_Slide_Pin_R", (-0.0268, 0.0006, 0.0), (0.0042, 0.0062, 0.046), 0.0012),
    ]
    for nm, loc, sz, bv in fem_specs:
        o = _new_rounded_box(nm, sz[0], sz[1], sz[2], bevel=bv, segs=2, matrix=base_xf @ Matrix.Translation(loc))
        parts.append(o)

    # Twin top & bottom beveled side-release ears (with knurled grip grooves!)
    for zsgn, zlbl in ((1.0, "Top"), (-1.0, "Bot")):
        ear_xf = base_xf @ Matrix.Translation((-0.004, 0.0016, zsgn * 0.0322))
        ear = _new_rounded_box(f"Cobra_ReleaseEar_{zlbl}", 0.025, 0.0108, 0.0115, bevel=0.0018, segs=2, matrix=ear_xf)
        parts.append(ear)
        # 5 machined knurled grip ribs along outer face of each release ear
        for k in range(-2, 3):
            rib_xf = base_xf @ Matrix.Translation((-0.004 + k * 0.0042, 0.0072, zsgn * 0.0326))
            rib = _new_rounded_box(f"Cobra_EarKnurl_{zlbl}_{k+2}", 0.0018, 0.0016, 0.0082, bevel=0.0004, segs=1, matrix=rib_xf)
            parts.append(rib)

    # 2 machined circular rivet bosses on male/female bridge faces
    for rx, ry, rz, rlbl in ((-0.0135, 0.0058, 0.010, "R1"), (-0.0135, 0.0058, -0.010, "R2"), (0.0135, 0.0058, 0.0, "R3")):
        bm = bmesh.new()
        bmesh.ops.create_cone(
            bm, cap_ends=True, cap_tris=True, segments=12, radius1=0.0028, radius2=0.0024, depth=0.0022,
            matrix=base_xf @ Matrix.Translation((rx, ry, rz)) @ Matrix.Rotation(math.pi * 0.5, 4, "X"),
        )
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        m = bpy.data.meshes.new(f"Cobra_Rivet_{rlbl}")
        bm.to_mesh(m)
        bm.free()
        parts.append(bpy.data.objects.new(f"Cobra_Rivet_{rlbl}", m))

    for o in parts:
        _assign_box_uv(o, 18.0)
        finalize_obj(o, col, mats["cobra"], smooth_deg=34.0)

    # Join Cobra buckle metal pieces into one crisp hero object for clean outliner & zero seam drift
    cobra_obj = cu.join_objects(parts, "Belt_CobraBuckle_Front")
    finalize_obj(cobra_obj, col, mats["cobra"], smooth_deg=34.0)

    return {"center_m": [round(float(v), 4) for v in origin], "width_m": 0.072, "height_m": 0.076}


# ---------------------------------------------------------------------------
# 3. Curved Pouch Builder (Left 3-Cell Olive & Right Compact Navy)
# ---------------------------------------------------------------------------

def _build_curved_pouch_cell(
    name: str,
    waist_c: tuple[float, float],
    waist_rs: list[float],
    theta_center: float,
    width_arc: float,
    z_bot: float,
    z_top: float,
    depth: float,
    base_offset_out: float,
    col: bpy.types.Collection,
    mat_body: bpy.types.Material,
    mat_webbing: bpy.types.Material,
    mat_snap: bpy.types.Material,
    has_flap: bool = True,
    has_zipper: bool = False,
    snap_offset_z: float = -0.012,
    uv_scale: float = 10.0,
) -> dict:
    """Build one sculpted curved Cordura pouch cell with side bellows, overhanging top flap, and retention tab."""
    cx, cy = waist_c
    th_a = theta_offset_by_arc(cx, cy, waist_rs, theta_center, -width_arc * 0.5)
    th_b = theta_offset_by_arc(cx, cy, waist_rs, theta_center, +width_arc * 0.5)

    # Rounded box loft along Z with curved hip arc X(u) and gusset side pinch!
    nu = 12
    nv = 10
    z_h = z_top - z_bot

    bm = bmesh.new()
    uv_l = bm.loops.layers.uv.new("UVMap")

    # Helper mapping normalized (u in [0,1] across width, v in [0,1] across height, w in [0,1] inner->outer)
    def sample_pt(u: float, v: float, w: float) -> Vector:
        th = th_a + u * (th_b - th_a)
        p, nrm, _ = eval_curve(cx, cy, waist_rs, th)
        # Soft corner rounding along u and v
        du = abs(u - 0.5) * 2.0
        dv = abs(v - 0.5) * 2.0
        round_u = max(0.0, 1.0 - max(0.0, (du - 0.72) / 0.28) ** 2.2) ** 0.45
        round_v = max(0.0, 1.0 - max(0.0, (dv - 0.78) / 0.22) ** 2.2) ** 0.42
        # Subtle pouch pillow bulge on outer face + slight top taper
        pillow = 1.0 + 0.14 * (1.0 - du * du) * (1.0 - (dv * 0.85) ** 2)
        # Side bellows pleat indentation near outer mid-sides
        bellow = 1.0 - 0.11 * math.exp(-((w - 0.48) / 0.22) ** 2) * (du ** 3.2)
        eff_depth = depth * (0.28 + 0.72 * round_u * round_v) * pillow * bellow
        d_out = base_offset_out + (w * eff_depth)
        # Tuck bottom edge slightly inward so pouch hangs naturally
        d_out -= 0.002 * (1.0 - v) ** 2
        return Vector((p.x, p.y, z_bot + v * z_h)) + nrm * d_out

    # Build closed rounded tube perimeter around (u, w) lofted over v (with flat-beveled top & bottom caps)
    perim_params = []
    # Front outer face (u: 0->1, w=1)
    for k in range(nu):
        perim_params.append((k / (nu - 1), 1.0))
    # Right side (w: 1->0, u=1)
    for k in range(1, 5):
        perim_params.append((1.0, 1.0 - k / 4.0))
    # Back inner face (u: 1->0, w=0)
    for k in range(1, nu):
        perim_params.append((1.0 - k / (nu - 1), 0.0))
    # Left side (w: 0->1, u=0)
    for k in range(1, 4):
        perim_params.append((0.0, k / 4.0))

    rings = []
    for j in range(nv):
        v = j / (nv - 1)
        rings.append([bm.verts.new(sample_pt(u, v, w)) for (u, w) in perim_params])

    np_cnt = len(perim_params)
    for j in range(nv - 1):
        v0, v1 = j / (nv - 1), (j + 1) / (nv - 1)
        for i in range(np_cnt):
            ni = (i + 1) % np_cnt
            f = bm.faces.new((rings[j][i], rings[j][ni], rings[j + 1][ni], rings[j + 1][i]))
            u0 = i / np_cnt * 0.18 * uv_scale
            u1 = (i + 1) / np_cnt * 0.18 * uv_scale
            for loop, uv in zip(f.loops, ((u0, v0 * z_h * uv_scale), (u1, v0 * z_h * uv_scale), (u1, v1 * z_h * uv_scale), (u0, v1 * z_h * uv_scale))):
                loop[uv_l].uv = uv

    # Clean quad-grid caps for bottom & top (avoid high-valence n-gon > 12!)
    for ring_idx, flip in ((0, True), (nv - 1, False)):
        ctr_co = sum((v.co for v in rings[ring_idx]), Vector((0, 0, 0))) / len(rings[ring_idx])
        vc = bm.verts.new(ctr_co)
        for i in range(np_cnt):
            ni = (i + 1) % np_cnt
            verts_f = (rings[ring_idx][ni], rings[ring_idx][i], vc) if flip else (rings[ring_idx][i], rings[ring_idx][ni], vc)
            f = bm.faces.new(verts_f)
            for loop in f.loops:
                loop[uv_l].uv = (0.5, 0.5)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    body_obj = bpy.data.objects.new(name, mesh)
    finalize_obj(body_obj, col, mat_body, smooth_deg=44.0)

    # Fold-over beveled top flap with distinct proud lip overhang!
    if has_flap:
        bmf = bmesh.new()
        uvf = bmf.loops.layers.uv.new("UVMap")
        n_fu = 10
        n_fs = 10
        flap_t = 0.0042
        lip_drop = z_h * 0.43
        # Flap sweeps from rear top (w=0.05) up over crown and down front face (sleek overhang w=1.07)
        ctrl_pts = []
        for s_idx in range(n_fs):
            s = s_idx / (n_fs - 1)
            if s < 0.30:
                t = s / 0.30
                w_c = 0.04 + t * 0.86
                z_c = z_top - 0.002 + math.sin(t * math.pi * 0.5) * 0.0055
                n_loc = Vector((0.0, 0.0, 1.0))  # up along crown
            elif s < 0.48:
                t = (s - 0.30) / 0.18
                w_c = 0.90 + math.sin(t * math.pi * 0.5) * 0.18
                z_c = z_top + 0.0035 - t * 0.010
                n_loc = Vector((math.sin(t * math.pi * 0.5), 0.0, math.cos(t * math.pi * 0.5)))
            else:
                t = (s - 0.48) / 0.52
                w_c = 1.08 - 0.02 * t
                z_c = (z_top - 0.0065) - t * (lip_drop - 0.0065)
                n_loc = Vector((1.0, 0.0, 0.0))
            ctrl_pts.append((w_c, z_c, n_loc))

        outer_grid = []
        inner_grid = []
        for s_idx, (w_c, z_c, n_loc) in enumerate(ctrl_pts):
            row_o, row_i = [], []
            s = s_idx / (n_fs - 1)
            for ui in range(n_fu):
                u = ui / (n_fu - 1)
                # Subtle rounded bottom corners on overhanging flap tip
                corner_dip = 0.0045 * ((abs(u - 0.5) * 2.0) ** 3.0) * max(0.0, (s - 0.72) / 0.28)
                th = th_a + (0.015 + u * 0.97) * (th_b - th_a)
                p, nrm, _ = eval_curve(cx, cy, waist_rs, th)
                du = abs(u - 0.5) * 2.0
                pillow = 1.0 + 0.08 * (1.0 - du * du)
                pos_mid = Vector((p.x, p.y, z_c + corner_dip)) + nrm * (base_offset_out + w_c * depth * pillow)
                out_dir = (nrm * n_loc.x + Vector((0.0, 0.0, n_loc.z))).normalized()
                row_i.append(bmf.verts.new(pos_mid))
                row_o.append(bmf.verts.new(pos_mid + out_dir * flap_t))
            inner_grid.append(row_i)
            outer_grid.append(row_o)

        # Outer, inner, side edges, start/end edges with TRUE 4-corner smooth UVs (zero checkerboard!)
        u_sc = width_arc * uv_scale
        v_sc = 0.095 * uv_scale
        for s_idx in range(n_fs - 1):
            v0 = (s_idx / (n_fs - 1)) * v_sc
            v1 = ((s_idx + 1) / (n_fs - 1)) * v_sc
            for ui in range(n_fu - 1):
                u0 = (ui / (n_fu - 1)) * u_sc
                u1 = ((ui + 1) / (n_fu - 1)) * u_sc
                f_o = bmf.faces.new((outer_grid[s_idx][ui], outer_grid[s_idx][ui + 1], outer_grid[s_idx + 1][ui + 1], outer_grid[s_idx + 1][ui]))
                for loop, uv in zip(f_o.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                    loop[uvf].uv = uv
                f_i = bmf.faces.new((inner_grid[s_idx][ui + 1], inner_grid[s_idx][ui], inner_grid[s_idx + 1][ui], inner_grid[s_idx + 1][ui + 1]))
                for loop, uv in zip(f_i.loops, ((u1, v0), (u0, v0), (u0, v1), (u1, v1))):
                    loop[uvf].uv = uv
            # Side walls with proper strip UV
            fs0 = bmf.faces.new((inner_grid[s_idx][0], outer_grid[s_idx][0], outer_grid[s_idx + 1][0], inner_grid[s_idx + 1][0]))
            fs1 = bmf.faces.new((outer_grid[s_idx][-1], inner_grid[s_idx][-1], inner_grid[s_idx + 1][-1], outer_grid[s_idx + 1][-1]))
            for fs in (fs0, fs1):
                for loop, uv in zip(fs.loops, ((0.0, v0), (0.04, v0), (0.04, v1), (0.0, v1))):
                    loop[uvf].uv = uv
        # Front lip & rear hinge caps
        for ui in range(n_fu - 1):
            u0 = (ui / (n_fu - 1)) * u_sc
            u1 = ((ui + 1) / (n_fu - 1)) * u_sc
            fc0 = bmf.faces.new((outer_grid[0][ui], inner_grid[0][ui], inner_grid[0][ui + 1], outer_grid[0][ui + 1]))
            fc1 = bmf.faces.new((inner_grid[-1][ui], outer_grid[-1][ui], outer_grid[-1][ui + 1], inner_grid[-1][ui + 1]))
            for fc in (fc0, fc1):
                for loop, uv in zip(fc.loops, ((u0, 0.0), (u0, 0.04), (u1, 0.04), (u1, 0.0))):
                    loop[uvf].uv = uv

        bmesh.ops.recalc_face_normals(bmf, faces=bmf.faces)
        mf = bpy.data.meshes.new(f"{name}_Flap")
        bmf.to_mesh(mf)
        bmf.free()
        flap_obj = bpy.data.objects.new(f"{name}_Flap", mf)
        finalize_obj(flap_obj, col, mat_body, smooth_deg=42.0)

        # Matte-black vertical retention webbing loop / pull tab + round anodized snap button
        p_mid, n_mid, t_mid = eval_curve(cx, cy, waist_rs, theta_center)
        z_tip = z_top - lip_drop
        tab_pts = [
            Vector((p_mid.x, p_mid.y, z_tip + 0.020)) + n_mid * (base_offset_out + depth * 1.12 + flap_t + 0.0012),
            Vector((p_mid.x, p_mid.y, z_tip - 0.002)) + n_mid * (base_offset_out + depth * 1.11 + flap_t + 0.0015),
            Vector((p_mid.x, p_mid.y, z_tip - 0.015)) + n_mid * (base_offset_out + depth * 1.03 + 0.0012),
        ]
        tab = cu.create_strap_along_points(f"{name}_RetTab", tab_pts, [n_mid] * 3, width=0.015, thickness=0.0028, bevel_segments=1, col=col)
        _assign_box_uv(tab, 14.0)
        finalize_obj(tab, col, mat_webbing, smooth_deg=38.0)

        # Snap button seated on retention tab
        snap_pos = Vector((p_mid.x, p_mid.y, z_tip + 0.007)) + n_mid * (base_offset_out + depth * 1.13 + flap_t + 0.0032)
        bms = bmesh.new()
        bmesh.ops.create_cone(
            bms, cap_ends=True, cap_tris=True, segments=14, radius1=0.0044, radius2=0.0038, depth=0.0024,
            matrix=Matrix.Translation(snap_pos) @ n_mid.to_track_quat("Z", "X").to_matrix().to_4x4(),
        )
        bmesh.ops.recalc_face_normals(bms, faces=bms.faces)
        ms = bpy.data.meshes.new(f"{name}_Snap")
        bms.to_mesh(ms)
        bms.free()
        snap_o = bpy.data.objects.new(f"{name}_Snap", ms)
        _assign_box_uv(snap_o, 20.0)
        finalize_obj(snap_o, col, mat_snap, smooth_deg=34.0)

    if has_zipper:
        # Raised upper zipper track + dual matte-black slider pull cords
        z_zip = z_top - 0.018
        z_pts = []
        z_nrms = []
        for i in range(12):
            th = th_a + (0.04 + 0.92 * i / 11.0) * (th_b - th_a)
            p, nrm, _ = eval_curve(cx, cy, waist_rs, th)
            z_pts.append(Vector((p.x, p.y, z_zip)) + nrm * (base_offset_out + depth * 1.07))
            z_nrms.append(nrm)
        zip_rail = cu.create_strap_along_points(f"{name}_ZipTrack", z_pts, z_nrms, width=0.006, thickness=0.0032, col=col)
        _assign_box_uv(zip_rail, 18.0)
        finalize_obj(zip_rail, col, mat_webbing, smooth_deg=38.0)
        # Dual compact pulls slightly left of center
        for pi, pu in enumerate((0.36, 0.56)):
            th_p = th_a + pu * (th_b - th_a)
            pp, np_, _ = eval_curve(cx, cy, waist_rs, th_p)
            pull_loc = Vector((pp.x, pp.y, z_zip - 0.004)) + np_ * (base_offset_out + depth * 1.11)
            po = _new_rounded_box(f"{name}_ZipPull_{pi}", 0.007, 0.004, 0.015, bevel=0.001, segs=1, matrix=Matrix.Translation(pull_loc) @ np_.to_track_quat("Y", "Z").to_matrix().to_4x4())
            _assign_box_uv(po, 18.0)
            finalize_obj(po, col, mat_snap, smooth_deg=34.0)

    # Rear belt keeper strap connecting pouch back to duty belt
    p_b, n_b, _ = eval_curve(cx, cy, waist_rs, theta_center)
    k_pts = [
        Vector((p_b.x, p_b.y, BELT_Z_TOP + 0.004)) + n_b * (BELT_CLEAR_M + BELT_THICK + 0.002),
        Vector((p_b.x, p_b.y, BELT_Z_TOP + 0.005)) + n_b * (BELT_CLEAR_M + 0.001),
        Vector((p_b.x, p_b.y, BELT_Z_BOT - 0.004)) + n_b * (BELT_CLEAR_M + 0.001),
        Vector((p_b.x, p_b.y, BELT_Z_BOT - 0.005)) + n_b * (BELT_CLEAR_M + BELT_THICK + 0.002),
    ]
    kstrap = cu.create_strap_along_points(f"{name}_BeltKeeper", k_pts, [Vector((0, 0, 1)), -n_b, -n_b, Vector((0, 0, -1))], width=0.018, thickness=0.0028, col=col)
    _assign_box_uv(kstrap, 14.0)
    finalize_obj(kstrap, col, mat_webbing, smooth_deg=38.0)

    return {"theta_deg": round(math.degrees(theta_center), 1), "z_span": [z_bot, z_top]}


def build_left_olive_3cell_pouch(
    col: bpy.types.Collection,
    waist_c: tuple[float, float],
    waist_rs: list[float],
    mats: dict[str, bpy.types.Material],
) -> dict:
    """ASYMMETRY: 3 linked olive-drab Cordura pouches strictly on LEFT (+X) outer hip."""
    cx, cy = waist_c
    cell_w = 0.050
    cell_gap = 0.005
    step = cell_w + cell_gap
    cells = []
    for idx, off_arc in enumerate((-step, 0.0, +step)):
        th_c = theta_offset_by_arc(cx, cy, waist_rs, 0.0, off_arc)  # 0.0 = pure +X LEFT hip
        info = _build_curved_pouch_cell(
            name=f"Pouch_OliveLeft_Cell{idx+1}",
            waist_c=waist_c,
            waist_rs=waist_rs,
            theta_center=th_c,
            width_arc=cell_w,
            z_bot=0.960,
            z_top=1.072,
            depth=0.038,
            base_offset_out=BELT_CLEAR_M + BELT_THICK - 0.002,
            col=col,
            mat_body=mats["olive"],
            mat_webbing=mats["black_webbing"],
            mat_snap=mats["cobra"],
            has_flap=True,
            has_zipper=False,
            uv_scale=9.5,
        )
        cells.append(info)

    # Vertical divider stitch ribs connecting the 3 linked cells cleanly
    for d_idx, off_arc in enumerate((-step * 0.5, +step * 0.5)):
        th_d = theta_offset_by_arc(cx, cy, waist_rs, 0.0, off_arc)
        p, nrm, _ = eval_curve(cx, cy, waist_rs, th_d)
        pts = [
            Vector((p.x, p.y, 0.968)) + nrm * (BELT_CLEAR_M + BELT_THICK + 0.015),
            Vector((p.x, p.y, 1.064)) + nrm * (BELT_CLEAR_M + BELT_THICK + 0.015),
        ]
        rib = cu.create_strap_along_points(f"Pouch_OliveLeft_Divider_{d_idx+1}", pts, [nrm, nrm], width=0.009, thickness=0.016, col=col)
        _assign_box_uv(rib, 12.0)
        finalize_obj(rib, col, mats["olive"], smooth_deg=42.0)

    return {"side": "LEFT (+X)", "z_span": [0.960, 1.072], "cells": cells}


def build_right_navy_pouch(
    col: bpy.types.Collection,
    waist_c: tuple[float, float],
    waist_rs: list[float],
    mats: dict[str, bpy.types.Material],
) -> dict:
    """ASYMMETRY: Single compact dark-navy Cordura pouch on RIGHT (-X, +Y) rear-hip quadrant."""
    th_c = math.radians(145.0)  # +90 is back (+Y), 180 is outer right (-X); 145 is sleek right rear-hip quadrant!
    info = _build_curved_pouch_cell(
        name="Pouch_NavyRightRear",
        waist_c=waist_c,
        waist_rs=waist_rs,
        theta_center=th_c,
        width_arc=0.088,
        z_bot=0.970,
        z_top=1.066,
        depth=0.040,
        base_offset_out=BELT_CLEAR_M + BELT_THICK - 0.002,
        col=col,
        mat_body=mats["navy"],
        mat_webbing=mats["black_webbing"],
        mat_snap=mats["cobra"],
        has_flap=True,
        has_zipper=True,
        uv_scale=10.5,
    )
    return {"side": "RIGHT REAR-HIP (-X, +Y)", "z_span": [0.970, 1.068], "info": info}


# ---------------------------------------------------------------------------
# 4. RIGHT (-X) Thigh Drop-Leg Holster Rig + EMPTY Kydex Holster + 2 Straps
# ---------------------------------------------------------------------------

def _build_fastex_buckle(
    name: str,
    pos: Vector,
    out_nrm: Vector,
    strap_dir: Vector,
    col: bpy.types.Collection,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    """Beveled curved side-release Fastex buckle with recessed female housing & dual prongs."""
    x_ax = strap_dir.normalized()
    y_ax = out_nrm.normalized()
    z_ax = x_ax.cross(y_ax).normalized()
    y_ax = z_ax.cross(x_ax).normalized()
    xf = Matrix.Translation(pos) @ Matrix((
        (x_ax.x, y_ax.x, z_ax.x, 0.0),
        (x_ax.y, y_ax.y, z_ax.y, 0.0),
        (x_ax.z, y_ax.z, z_ax.z, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    pieces = [
        # Female outer body
        ("fb_f", (-0.011, 0.001, 0.0), (0.025, 0.010, 0.042), 0.0015),
        # Male shoulder & center guide bar
        ("fb_m", (0.015, 0.001, 0.0), (0.020, 0.0095, 0.041), 0.0014),
        # Side release pinch prongs sticking into notches
        ("fb_pt", (0.002, 0.0015, 0.018), (0.012, 0.0085, 0.007), 0.0012),
        ("fb_pb", (0.002, 0.0015, -0.018), (0.012, 0.0085, 0.007), 0.0012),
        # Raised center stiffening rib
        ("fb_rib", (-0.006, 0.0056, 0.0), (0.016, 0.0032, 0.024), 0.0008),
        # Ladder lock end bars
        ("fb_ll1", (-0.025, 0.0, 0.0), (0.005, 0.008, 0.042), 0.0010),
        ("fb_ll2", (0.025, 0.0, 0.0), (0.005, 0.008, 0.042), 0.0010),
    ]
    objs = []
    for sub, loc, sz, bv in pieces:
        o = _new_rounded_box(f"{name}_{sub}", sz[0], sz[1], sz[2], bevel=bv, segs=2, matrix=xf @ Matrix.Translation(loc))
        _assign_box_uv(o, 18.0)
        cu.link_to_collection(o, col)
        objs.append(o)
    joined = cu.join_objects(objs, name)
    finalize_obj(joined, col, mat, smooth_deg=36.0)
    return joined


def _build_hex_socket_bolt(
    name: str,
    pos: Vector,
    normal: Vector,
    radius: float,
    head_h: float,
    col: bpy.types.Collection,
    mat_bolt: bpy.types.Material,
    mat_washer: bpy.types.Material,
) -> None:
    """Crisp beveled hex socket tension screw + rubber EPDM finishing washer."""
    q = normal.normalized().to_track_quat("Z", "X").to_matrix().to_4x4()
    xf = Matrix.Translation(pos) @ q

    # Finishing washer
    bmw = bmesh.new()
    bmesh.ops.create_cone(bmw, cap_ends=True, cap_tris=True, segments=16, radius1=radius * 1.48, radius2=radius * 1.38, depth=0.0020, matrix=xf @ Matrix.Translation((0, 0, 0.0010)))
    bmesh.ops.recalc_face_normals(bmw, faces=bmw.faces)
    mw = bpy.data.meshes.new(f"{name}_Washer")
    bmw.to_mesh(mw)
    bmw.free()
    wo = bpy.data.objects.new(f"{name}_Washer", mw)
    _assign_box_uv(wo, 25.0)
    finalize_obj(wo, col, mat_washer, smooth_deg=38.0)

    # Hex socket cap head with recessed hexagonal cavity!
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=12, radius1=radius, radius2=radius * 0.94, depth=head_h, matrix=Matrix.Translation((0, 0, 0.0020 + head_h * 0.5)))
    # Indent top center face inward into a crisp hex socket
    top_faces = [f for f in bm.faces if f.normal.z > 0.9]
    if top_faces:
        res = bmesh.ops.inset_individual(bm, faces=top_faces, thickness=radius * 0.42, depth=-head_h * 0.48)
    bmesh.ops.transform(bm, matrix=xf, verts=bm.verts)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mh = bpy.data.meshes.new(name)
    bm.to_mesh(mh)
    bm.free()
    bo = bpy.data.objects.new(name, mh)
    _assign_box_uv(bo, 25.0)
    finalize_obj(bo, col, mat_bolt, smooth_deg=34.0)


def _build_empty_kydex_holster(
    col: bpy.types.Collection,
    shroud_center: Vector,
    out_nrm: Vector,
    fwd_dir: Vector,
    mats: dict[str, bpy.types.Material],
) -> dict:
    """Build true HOLLOW double-walled molded Kydex duty holster (WEAPONLESS / EMPTY!).

    Local frame:
      +X = fwd_dir (toward -Y world front, i.e., pistol barrel muzzle / accessory rail spine side!)
      +Y = out_nrm (outward -X world lateral)
      +Z = UP (+Z world)
    """
    # Right-handed basis for RIGHT (-X) thigh:
    #   local +X = REAR (+Y world), local -X = FRONT (-Y world, facing Fastex buckles!)
    #   local +Y = OUTWARD (-X world), local +Z = UP (+Z world)
    x_ax = -fwd_dir.normalized()
    y_ax = out_nrm.normalized()
    z_ax = x_ax.cross(y_ax).normalized()
    if z_ax.z < 0:
        z_ax = -z_ax
    y_ax = z_ax.cross(x_ax).normalized()

    # Subtle natural ~3.5° forward combat draw cant (top tilts slightly forward toward -X local)
    cant = Matrix.Rotation(math.radians(3.5), 4, "Y")
    xf = Matrix.Translation(shroud_center) @ Matrix((
        (x_ax.x, y_ax.x, z_ax.x, 0.0),
        (x_ax.y, y_ax.y, z_ax.y, 0.0),
        (x_ax.z, y_ax.z, z_ax.z, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )) @ cant

    # Holster vertical profile from muzzle bottom (-0.112) to top mouth lip (+0.056) -> ~16.8 cm tall
    z_levels = [-0.112, -0.095, -0.072, -0.044, -0.015, 0.012, 0.036, 0.056]
    # (rx_front, rx_rear, ry_out, ry_in, y_shift) — fuller tactical duty-pistol silhouette
    prof_specs = [
        (0.022, 0.020, 0.0165, 0.0150, 0.0),
        (0.026, 0.022, 0.0180, 0.0165, 0.0),
        (0.032, 0.025, 0.0195, 0.0175, 0.001),
        (0.044, 0.028, 0.0208, 0.0185, 0.002),
        (0.050, 0.030, 0.0220, 0.0190, 0.003),
        (0.050, 0.031, 0.0222, 0.0192, 0.003),
        (0.047, 0.031, 0.0222, 0.0192, 0.0025),
        (0.048, 0.032, 0.0235, 0.0200, 0.0025),
    ]

    wall = 0.0034  # genuine 3.4 mm Kydex thickness visible around EMPTY top mouth!
    n_seg = 24

    def contour_xy(ang: float, spec: tuple[float, float, float, float, float], shrink: float = 0.0) -> tuple[float, float]:
        rxf, rxr, ryo, ryi, ysh = spec
        ca, sa = math.cos(ang), math.sin(ang)
        rx = (rxf if ca >= 0 else rxr) - shrink
        ry = (ryo if sa >= 0 else ryi) - shrink
        rx = max(0.008, rx)
        ry = max(0.007, ry)
        # Mirror local X so wide front dust-cover/trigger-guard & sight channel face -X (world -Y FRONT!)
        px = -math.copysign(abs(ca) ** (2.0 / 3.2), ca) * rx
        py = math.copysign(abs(sa) ** (2.0 / 3.0), sa) * ry + ysh
        if sa > 0.25:
            py -= 0.0014 * math.exp(-((ca - 0.15) / 0.28) ** 2)
        if ca > 0.85:
            px -= 0.0032 * ((ca - 0.85) / 0.15) ** 1.4
        return px, py

    bm = bmesh.new()
    uv_l = bm.loops.layers.uv.new("UVMap")
    outer_rings = []
    inner_rings = []
    for zl, spec in zip(z_levels, prof_specs):
        r_out = []
        r_in = []
        for k in range(n_seg):
            ang = 2.0 * math.pi * k / n_seg
            ox, oy = contour_xy(ang, spec, shrink=0.0)
            ix, iy = contour_xy(ang, spec, shrink=wall)
            # Slight molded lip rounding at very top mouth rim
            r_out.append(bm.verts.new(xf @ Vector((ox, oy, zl))))
            r_in.append(bm.verts.new(xf @ Vector((ix, iy, zl))))
        outer_rings.append(r_out)
        inner_rings.append(r_in)

    # Outer shell + inner cavity walls (TRUE hollow weaponless holster!)
    nz = len(z_levels)
    for j in range(nz - 1):
        v0 = (z_levels[j] - z_levels[0]) * 8.0
        v1 = (z_levels[j + 1] - z_levels[0]) * 8.0
        for k in range(n_seg):
            nk = (k + 1) % n_seg
            u0 = k / n_seg * 1.4
            u1 = (k + 1) / n_seg * 1.4
            fo = bm.faces.new((outer_rings[j][k], outer_rings[j][nk], outer_rings[j + 1][nk], outer_rings[j + 1][k]))
            fi = bm.faces.new((inner_rings[j][nk], inner_rings[j][k], inner_rings[j + 1][k], inner_rings[j + 1][nk]))
            for f in (fo, fi):
                for loop, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                    loop[uv_l].uv = uv

    # Rolled beveled bridge connecting outer & inner rings at TOP mouth lip (visible EMPTY cavity!)
    mid_top_ring = []
    for k in range(n_seg):
        p_o = outer_rings[-1][k].co
        p_i = inner_rings[-1][k].co
        p_m = (p_o + p_i) * 0.5 + (xf.to_3x3() @ Vector((0, 0, 0.0022)))
        mid_top_ring.append(bm.verts.new(p_m))
    for k in range(n_seg):
        nk = (k + 1) % n_seg
        f1 = bm.faces.new((outer_rings[-1][k], outer_rings[-1][nk], mid_top_ring[nk], mid_top_ring[k]))
        f2 = bm.faces.new((mid_top_ring[k], mid_top_ring[nk], inner_rings[-1][nk], inner_rings[-1][k]))
        for f in (f1, f2):
            for loop in f.loops:
                loop[uv_l].uv = (k / n_seg, 1.0)

    # Bottom open muzzle rim cap (authentic open drain port!)
    for k in range(n_seg):
        nk = (k + 1) % n_seg
        f = bm.faces.new((inner_rings[0][k], inner_rings[0][nk], outer_rings[0][nk], outer_rings[0][k]))
        for loop in f.loops:
            loop[uv_l].uv = (k / n_seg, 0.0)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    m_hol = bpy.data.meshes.new("Holster_Kydex_Shell_R")
    bm.to_mesh(m_hol)
    bm.free()
    hol_obj = bpy.data.objects.new("Holster_Kydex_Shell_R", m_hol)
    finalize_obj(hol_obj, col, mats["kydex"], smooth_deg=42.0)

    # Molded Kydex pancake retention seam flange along FRONT (-X local == -Y world front!) edge
    flange = _new_rounded_box(
        "Holster_Kydex_Flange_R",
        0.022, 0.0078, 0.134, bevel=0.0020, segs=2,
        matrix=xf @ Matrix.Translation((-0.047, 0.001, -0.012)),
    )
    _assign_box_uv(flange, 12.0)
    finalize_obj(flange, col, mats["kydex"], smooth_deg=40.0)

    # Molded tapered horizontal retention stiffening ribs
    for r_idx, rz in enumerate((0.012, -0.020)):
        rib = _new_rounded_box(
            f"Holster_Kydex_MoldedRib_{r_idx}_R",
            0.056, 0.0046, 0.011, bevel=0.0022, segs=2,
            matrix=xf @ Matrix.Translation((-0.004, 0.0232, rz)),
        )
        _assign_box_uv(rib, 12.0)
        finalize_obj(rib, col, mats["kydex"], smooth_deg=42.0)

    # 4 modeled hex socket tension screws (2 front retention flange + 2 outer shroud mount bolts)
    bolt_locs = [
        ("Holster_HexBolt_RetTop_R", (-0.051, 0.0052, 0.026)),
        ("Holster_HexBolt_RetBot_R", (-0.051, 0.0052, -0.028)),
        ("Holster_HexBolt_MountTop_R", (0.002, 0.0252, 0.012)),
        ("Holster_HexBolt_MountBot_R", (0.002, 0.0252, -0.020)),
    ]
    for bnm, bl in bolt_locs:
        _build_hex_socket_bolt(
            bnm,
            xf @ Vector(bl),
            xf.to_3x3() @ Vector((0.0, 1.0, 0.0)),
            radius=0.0040,
            head_h=0.0034,
            col=col,
            mat_bolt=mats["cobra"],
            mat_washer=mats["polymer"],
        )

    return {"mouth_center_m": [round(float(v), 4) for v in (xf @ Vector((0.0, 0.0, 0.056)))], "hollow_empty": True}


def build_right_holster_rig(
    col: bpy.types.Collection,
    waist_c: tuple[float, float],
    waist_rs: list[float],
    bvh: BVHTree,
    body_verts: list[Vector],
    mats: dict[str, bpy.types.Material],
) -> dict:
    """ASYMMETRY: RIGHT (-X) thigh Kydex drop-leg holster + hanger + swivel + shroud + 2 elastic straps."""
    cx_w, cy_w = waist_c
    th_hanger = math.radians(182.0)  # outer right hip (-X), clear of navy pouch at 134°!

    # Sample right thigh rings at upper & lower strap levels
    tc_u, trs_u = sample_right_thigh_ring(bvh, body_verts, STRAP_UPPER_Z, n=72, extra_check_zs=(STRAP_UPPER_Z - 0.017, STRAP_UPPER_Z + 0.017))
    tc_l, trs_l = sample_right_thigh_ring(bvh, body_verts, STRAP_LOWER_Z, n=72, extra_check_zs=(STRAP_LOWER_Z - 0.017, STRAP_LOWER_Z + 0.017))

    # 1. Smooth surface-hugging vertical nylon belt drop-hanger loop (zero chevron kink!)
    p_belt, n_belt, _ = eval_curve(cx_w, cy_w, waist_rs, th_hanger)
    p_th_top, n_th_top, _ = eval_curve(tc_u[0], tc_u[1], trs_u, math.radians(184.0))
    hanger_pts = [
        Vector((p_belt.x, p_belt.y, BELT_Z_BOT - 0.002)) + n_belt * (BELT_CLEAR_M - 0.001),
        Vector((p_belt.x, p_belt.y, BELT_Z_TOP + 0.003)) + n_belt * (BELT_CLEAR_M + 0.001),
        Vector((p_belt.x, p_belt.y, BELT_Z_TOP + 0.0035)) + n_belt * (BELT_CLEAR_M + BELT_THICK + 0.0025),
        Vector((p_belt.x, p_belt.y, BELT_Z_MID)) + n_belt * (BELT_CLEAR_M + BELT_THICK + 0.0028),
        Vector((p_belt.x, p_belt.y, BELT_Z_BOT - 0.001)) + n_belt * (BELT_CLEAR_M + BELT_THICK + 0.0028),
    ]
    hanger_nrms = [-n_belt, Vector((0, 0, 1)), Vector((0, 0, 1)), n_belt, n_belt]
    # 10 smooth vertical hip points from Z=1.008 down to Z=0.838 (smooth taut strap, zero pinch!)
    y_belt = p_belt.y
    y_swiv = p_th_top.y
    x_top = (Vector((p_belt.x, p_belt.y, BELT_Z_BOT)) + n_belt * (BELT_CLEAR_M + BELT_THICK + 0.0028)).x
    x_bot = (Vector((p_th_top.x, p_th_top.y, 0.854)) + n_th_top * (STRAP_CLEAR_M + 0.003)).x
    raw_hip_pts = []
    raw_hip_nrms = []
    for k in range(10):
        tk = k / 9.0
        zk = 1.008 * (1.0 - tk) + 0.838 * tk
        yk = y_belt * (1.0 - tk) + y_swiv * tk
        # Taut straight line tangent between outer belt and swivel top, pushed OUT if hip swells wider
        x_taut = x_top * (1.0 - tk) + x_bot * tk
        hit, hnrm, _idx, _dist = bvh.ray_cast(Vector((-0.45, yk, zk)), Vector((1.0, 0.0, 0.0)), 0.40)
        if hit is not None:
            off_d = (BELT_CLEAR_M + BELT_THICK + 0.002) * (1.0 - tk) + (STRAP_CLEAR_M + 0.0028) * tk
            hx = min(x_taut, hit.x - off_d)
            hn = Vector((hnrm.x, hnrm.y, 0.0)).normalized() if math.hypot(hnrm.x, hnrm.y) > 0.2 else Vector((-1.0, 0.0, 0.0))
        else:
            hx = x_taut
            hn = n_belt.lerp(n_th_top, tk).normalized()
        raw_hip_pts.append(Vector((hx, yk, zk)))
        raw_hip_nrms.append(hn)
    for _ in range(5):
        sm_p = [raw_hip_pts[0]]
        for i in range(1, len(raw_hip_pts) - 1):
            p_avg = raw_hip_pts[i - 1] * 0.25 + raw_hip_pts[i] * 0.5 + raw_hip_pts[i + 1] * 0.25
            sm_p.append(Vector((p_avg.x, p_avg.y, raw_hip_pts[i].z)))
        sm_p.append(raw_hip_pts[-1])
        raw_hip_pts = sm_p
    hanger_pts.extend(raw_hip_pts)
    hanger_nrms.extend(raw_hip_nrms)
    hanger = cu.create_strap_along_points("Holster_BeltDropHanger_R", hanger_pts, hanger_nrms, width=0.044, thickness=0.0044, bevel_segments=1, col=col)
    _assign_box_uv(hanger, 12.0)
    finalize_obj(hanger, col, mats["black_webbing"], smooth_deg=38.0)

    # 2. Beveled polymer swivel / QLS receiver plate (Z=0.835..0.905) seated flush on drop strap bottom
    swivel_anchor = raw_hip_pts[-2]
    swivel_pos = Vector((swivel_anchor.x, swivel_anchor.y, 0.870)) + n_th_top * 0.0065
    fwd_dir = Vector((-n_th_top.y, n_th_top.x, 0.0)).normalized()
    if fwd_dir.y > 0:
        fwd_dir = -fwd_dir  # must point -Y forward!
    z_ax = fwd_dir.cross(n_th_top).normalized()
    if z_ax.z < 0:
        z_ax = -z_ax
    rot_sw = Matrix((
        (fwd_dir.x, n_th_top.x, z_ax.x, 0.0),
        (fwd_dir.y, n_th_top.y, z_ax.y, 0.0),
        (fwd_dir.z, n_th_top.z, z_ax.z, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    swivel_xf = Matrix.Translation(swivel_pos) @ rot_sw
    sw1 = _new_rounded_box("Holster_SwivelPlate_R", 0.056, 0.009, 0.068, bevel=0.0022, segs=2, matrix=swivel_xf)
    sw2 = _new_rounded_box("Holster_QLSFork_R", 0.044, 0.008, 0.054, bevel=0.0018, segs=2, matrix=swivel_xf @ Matrix.Translation((0.0, 0.006, -0.004)))
    for so in (sw1, sw2):
        _assign_box_uv(so, 16.0)
        cu.link_to_collection(so, col)
    swivel = cu.join_objects([sw1, sw2], "Holster_SwivelPlate_R")
    finalize_obj(swivel, col, mats["polymer"], smooth_deg=36.0)
    _build_hex_socket_bolt(
        "Holster_SwivelPivotBolt_R",
        swivel_xf @ Vector((0.0, 0.010, 0.002)),
        n_th_top,
        radius=0.0055,
        head_h=0.0038,
        col=col,
        mat_bolt=mats["cobra"],
        mat_washer=mats["polymer"],
    )

    # 3. Curved Leg Shroud Backing Plate (Z=0.716..0.858, hugs outer right thigh with TRUE 4-corner UVs!)
    th_s0 = math.radians(146.0)  # rear wing
    th_s1 = math.radians(222.0)  # front wing
    nu_s = 16
    nz_s = 10
    z_s0, z_s1 = 0.714, 0.854
    sh_t = 0.0055
    bm_sh = bmesh.new()
    uv_sh = bm_sh.loops.layers.uv.new("UVMap")
    in_g, out_g = [], []
    for j in range(nz_s):
        v = j / (nz_s - 1)
        z = z_s0 + v * (z_s1 - z_s0)
        t_z = max(0.0, min(1.0, (z - STRAP_LOWER_Z) / (STRAP_UPPER_Z - STRAP_LOWER_Z)))
        tc_x = tc_l[0] * (1.0 - t_z) + tc_u[0] * t_z
        tc_y = tc_l[1] * (1.0 - t_z) + tc_u[1] * t_z
        rs_mix = [rl * (1.0 - t_z) + ru * t_z for rl, ru in zip(trs_l, trs_u)]
        ri_row, ro_row = [], []
        for i in range(nu_s):
            u = i / (nu_s - 1)
            th = th_s0 + u * (th_s1 - th_s0)
            p, nrm, _ = eval_curve(tc_x, tc_y, rs_mix, th)
            flare = 1.0 - 0.14 * math.sin(v * math.pi)
            d_clear = STRAP_CLEAR_M + 0.0010 + (0.0015 if 0.25 < u < 0.75 else 0.0)
            pi = Vector((p.x, p.y, z)) + nrm * d_clear
            po = pi + nrm * (sh_t * flare)
            ri_row.append(bm_sh.verts.new(pi))
            ro_row.append(bm_sh.verts.new(po))
        in_g.append(ri_row)
        out_g.append(ro_row)
    for j in range(nz_s - 1):
        v0 = (j / (nz_s - 1)) * 1.4
        v1 = ((j + 1) / (nz_s - 1)) * 1.4
        for i in range(nu_s - 1):
            u0 = (i / (nu_s - 1)) * 1.6
            u1 = ((i + 1) / (nu_s - 1)) * 1.6
            fo = bm_sh.faces.new((out_g[j][i], out_g[j][i + 1], out_g[j + 1][i + 1], out_g[j + 1][i]))
            for loop, uv in zip(fo.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                loop[uv_sh].uv = uv
            fi = bm_sh.faces.new((in_g[j][i + 1], in_g[j][i], in_g[j + 1][i], in_g[j + 1][i + 1]))
            for loop, uv in zip(fi.loops, ((u1, v0), (u0, v0), (u0, v1), (u1, v1))):
                loop[uv_sh].uv = uv
        fs0 = bm_sh.faces.new((in_g[j][0], out_g[j][0], out_g[j + 1][0], in_g[j + 1][0]))
        fs1 = bm_sh.faces.new((out_g[j][-1], in_g[j][-1], in_g[j + 1][-1], out_g[j + 1][-1]))
        for fs in (fs0, fs1):
            for loop, uv in zip(fs.loops, ((0.0, v0), (0.06, v0), (0.06, v1), (0.0, v1))):
                loop[uv_sh].uv = uv
    for i in range(nu_s - 1):
        u0 = (i / (nu_s - 1)) * 1.6
        u1 = ((i + 1) / (nu_s - 1)) * 1.6
        fc0 = bm_sh.faces.new((out_g[0][i], in_g[0][i], in_g[0][i + 1], out_g[0][i + 1]))
        fc1 = bm_sh.faces.new((in_g[-1][i], out_g[-1][i], out_g[-1][i + 1], in_g[-1][i + 1]))
        for fc in (fc0, fc1):
            for loop, uv in zip(fc.loops, ((u0, 0.0), (u0, 0.06), (u1, 0.06), (u1, 0.0))):
                loop[uv_sh].uv = uv
    bmesh.ops.recalc_face_normals(bm_sh, faces=bm_sh.faces)
    m_sh = bpy.data.meshes.new("Holster_LegShroud_R")
    bm_sh.to_mesh(m_sh)
    bm_sh.free()
    shroud = bpy.data.objects.new("Holster_LegShroud_R", m_sh)
    finalize_obj(shroud, col, mats["polymer"], smooth_deg=40.0)

    # 4. Build Two Horizontal Black Elastic Leg Straps + Curved Side-Release Fastex Buckles
    strap_meta = []
    for s_name, z_s, tc_s, trs_s, buckle_deg in (
        ("Upper", STRAP_UPPER_Z, tc_u, trs_u, 232.0),
        ("Lower", STRAP_LOWER_Z, tc_l, trs_l, 228.0),
    ):
        n_loop = 72
        hz = STRAP_HEIGHT * 0.5
        ch = 0.0014
        prof = [
            (0.0, -hz + ch), (ch * 0.7, -hz), (STRAP_THICK - ch, -hz), (STRAP_THICK, -hz + ch),
            (STRAP_THICK, hz - ch), (STRAP_THICK - ch, hz), (ch * 0.7, hz), (0.0, hz - ch),
        ]
        rings_st = []
        u_st = []
        acc = 0.0
        pp = None
        for i in range(n_loop):
            th = 2.0 * math.pi * i / n_loop
            p, nrm, _ = eval_curve(tc_s[0], tc_s[1], trs_s, th)
            # Route cleanly over outside of shroud wings (146..222 deg) so strap threads smoothly without clipping!
            deg = math.degrees(th) % 360.0
            in_shroud = 148.0 <= deg <= 220.0
            # Subtle lift over shroud thickness in the wing-slot span; dips straight into outer shroud slots
            if in_shroud:
                edge_t = min((deg - 148.0) / 8.0, (220.0 - deg) / 8.0, 1.0)
                lift = 0.0052 * edge_t
            else:
                lift = 0.0
            # Subtle anatomic inner-thigh rise (+4 mm max) to keep upper strap clear of inner thigh gap
            cos_in = max(0.0, math.cos(th))
            dz_anat = 0.004 * cos_in
            p_base = Vector((p.x, p.y, z_s + dz_anat)) + nrm * (STRAP_CLEAR_M + lift)
            if pp is not None:
                acc += (p_base - pp).length
            pp = p_base
            u_st.append(acc * 8.0)
            rings_st.append([p_base + nrm * d + Vector((0.0, 0.0, dz)) for (d, dz) in prof])
        so = _make_mesh_from_rings_uv(f"Holster_LegStrap_{s_name}_R", rings_st, u_st, [0, 0.06, 0.16, 0.25, 0.75, 0.84, 0.94, 1.0], closed_u=True, cap_ends=False)
        finalize_obj(so, col, mats["elastic"], smooth_deg=44.0)

        # Curved side-release Fastex buckle on front-outer thigh!
        th_b = math.radians(buckle_deg)
        pb, nb, tb = eval_curve(tc_s[0], tc_s[1], trs_s, th_b)
        b_pos = Vector((pb.x, pb.y, z_s)) + nb * (STRAP_CLEAR_M + STRAP_THICK * 0.72)
        _build_fastex_buckle(f"Holster_FastexBuckle_{s_name}_R", b_pos, nb, tb, col, mats["polymer"])

        # Elastic excess-tail keeper loop right behind buckle toward inner thigh
        th_k = math.radians(buckle_deg + 16.0)
        pk, nk, tk = eval_curve(tc_s[0], tc_s[1], trs_s, th_k)
        k_pos = Vector((pk.x, pk.y, z_s)) + nk * (STRAP_CLEAR_M + STRAP_THICK * 0.55)
        q_k = tk.normalized().to_track_quat("X", "Z").to_matrix().to_4x4()
        ko = _new_rounded_box(f"Holster_StrapKeeper_{s_name}_R", 0.012, STRAP_THICK + 0.0055, STRAP_HEIGHT + 0.005, bevel=0.0012, segs=1, matrix=Matrix.Translation(k_pos) @ nk.to_track_quat("Y", "Z").to_matrix().to_4x4())
        _assign_box_uv(ko, 16.0)
        finalize_obj(ko, col, mats["black_webbing"], smooth_deg=38.0)

        # Record outer/inner strap radii for metadata.json (critical for 07_combat_pants_legs!)
        r_vals = [r for r in trs_s]
        strap_meta.append({
            "name": s_name,
            "z_center_m": z_s,
            "z_span_m": [round(z_s - hz, 4), round(z_s + hz, 4)],
            "thigh_center_xy_m": [round(tc_s[0], 4), round(tc_s[1], 4)],
            "inner_radius_min_max_m": [round(min(r_vals) + STRAP_CLEAR_M, 4), round(max(r_vals) + STRAP_CLEAR_M, 4)],
            "outer_radius_min_max_m": [round(min(r_vals) + STRAP_CLEAR_M + STRAP_THICK, 4), round(max(r_vals) + STRAP_CLEAR_M + STRAP_THICK, 4)],
            "body_clearance_mm": round(STRAP_CLEAR_M * 1000.0, 2),
        })

    # 5. Mount the weaponless EMPTY molded Kydex holster solidly onto the outer shroud plate
    t_mid = (0.790 - STRAP_LOWER_Z) / (STRAP_UPPER_Z - STRAP_LOWER_Z)
    tc_hx = tc_l[0] * (1.0 - t_mid) + tc_u[0] * t_mid
    tc_hy = tc_l[1] * (1.0 - t_mid) + tc_u[1] * t_mid
    rs_h = [rl * (1.0 - t_mid) + ru * t_mid for rl, ru in zip(trs_l, trs_u)]
    p_hol, n_hol, _ = eval_curve(tc_hx, tc_hy, rs_h, math.radians(184.0))
    hol_center = Vector((p_hol.x, p_hol.y, 0.788)) + n_hol * (STRAP_CLEAR_M + sh_t + 0.019)
    fwd_h = Vector((-n_hol.y, n_hol.x, 0.0)).normalized()
    if fwd_h.y > 0:
        fwd_h = -fwd_h
    hol_info = _build_empty_kydex_holster(col, hol_center, n_hol, fwd_h, mats)

    return {
        "side": "RIGHT (-X)",
        "holster": hol_info,
        "straps": strap_meta,
    }


# ---------------------------------------------------------------------------
# Strict Self-QA Audit
# ---------------------------------------------------------------------------

def audit_collection(col: bpy.types.Collection, bvh: BVHTree) -> dict:
    objs = [o for o in col.all_objects if o.type == "MESH"]
    total_verts = 0
    total_polys = 0
    non_manifold = 0
    zero_area = 0
    loose_verts = 0
    ngons_gt12 = 0
    unapplied_scale = 0
    unused_slots = 0
    rough_violations = 0
    left_thigh_hits = 0

    bmin = Vector((1e9, 1e9, 1e9))
    bmax = Vector((-1e9, -1e9, -1e9))
    min_bvh_clear_mm = 1e9
    belt_min_clear_mm = 1e9
    strap_min_clear_mm = 1e9

    deps = bpy.context.evaluated_depsgraph_get()
    for o in objs:
        s = o.scale
        if abs(s.x - 1.0) > 1e-4 or abs(s.y - 1.0) > 1e-4 or abs(s.z - 1.0) > 1e-4:
            unapplied_scale += 1
        used_idx = {p.material_index for p in o.data.polygons}
        for i, sl in enumerate(o.material_slots):
            if sl.material is None or i not in used_idx:
                unused_slots += 1
            else:
                bsdf = next((n for n in sl.material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                if bsdf:
                    rin = bsdf.inputs["Roughness"]
                    if not rin.is_linked and rin.default_value < 0.045:
                        rough_violations += 1
                    cr = bsdf.inputs["Coat Roughness"]
                    if not cr.is_linked and cr.default_value < 0.045:
                        rough_violations += 1

        bm = bmesh.new()
        bm.from_mesh(o.data)
        non_manifold += sum(1 for e in bm.edges if not e.is_manifold)
        zero_area += sum(1 for f in bm.faces if f.calc_area() <= 1e-8)
        loose_verts += sum(1 for v in bm.verts if not v.link_edges)
        ngons_gt12 += sum(1 for f in bm.faces if len(f.verts) > 12)
        total_verts += len(bm.verts)
        total_polys += len(bm.faces)
        bm.free()

        ev = o.evaluated_get(deps)
        mw = o.matrix_world
        for v in o.data.vertices:
            wp = mw @ v.co
            bmin.x, bmin.y, bmin.z = min(bmin.x, wp.x), min(bmin.y, wp.y), min(bmin.z, wp.z)
            bmax.x, bmax.y, bmax.z = max(bmax.x, wp.x), max(bmax.y, wp.y), max(bmax.z, wp.z)
            # Asymmetry check: NO objects below belt bottom (Z < 0.92) on LEFT thigh (X > 0.02)!
            if wp.z < 0.92 and wp.x > 0.02:
                left_thigh_hits += 1
            loc, nrm, _idx, _d = bvh.find_nearest(wp)
            if loc is not None and nrm is not None:
                signed_mm = (wp - loc).dot(nrm) * 1000.0
                if signed_mm < min_bvh_clear_mm:
                    min_bvh_clear_mm = signed_mm
                if o.name == "Belt_Duty_Main" and signed_mm < belt_min_clear_mm:
                    belt_min_clear_mm = signed_mm
                if o.name.startswith("Holster_LegStrap_") and signed_mm < strap_min_clear_mm:
                    strap_min_clear_mm = signed_mm

    passed = (
        non_manifold == 0
        and zero_area == 0
        and loose_verts == 0
        and ngons_gt12 == 0
        and unapplied_scale == 0
        and unused_slots == 0
        and rough_violations == 0
        and left_thigh_hits == 0
        and min_bvh_clear_mm > 0.0
    )
    return {
        "all_passed": passed,
        "object_count": len(objs),
        "total_verts": total_verts,
        "total_polys": total_polys,
        "non_manifold_edges": non_manifold,
        "zero_area_faces": zero_area,
        "loose_verts": loose_verts,
        "ngons_gt_12": ngons_gt12,
        "unapplied_scale": unapplied_scale,
        "unused_material_slots": unused_slots,
        "roughness_violations": rough_violations,
        "left_thigh_stray_verts": left_thigh_hits,
        "min_clearance_to_base_body_mm": round(min_bvh_clear_mm, 2),
        "belt_min_clearance_mm": round(belt_min_clear_mm, 2),
        "strap_min_clearance_mm": round(strap_min_clear_mm, 2),
        "bbox_min_m": [round(bmin.x, 4), round(bmin.y, 4), round(bmin.z, 4)],
        "bbox_max_m": [round(bmax.x, 4), round(bmax.y, 4), round(bmax.z, 4)],
    }


def main() -> None:
    cu.reset_scene(enable_extensions=False)
    col = cu.ensure_collection(COLLECTION_NAME)

    mats = {
        "belt": make_pbr_tex_mat(
            "Mat_Belt_CorduraWebbing", "cordura_belt",
            uv_scale=(1.0, 1.0, 1.0), normal_strength=0.65,
            rough_min=0.70, rough_max=0.84, sheen=0.04, ao_dark=0.45, spec_ior=0.35,
        ),
        "olive": make_pbr_tex_mat(
            "Mat_Pouch_OliveCordura", "olive_pouch",
            uv_scale=(1.0, 1.0, 1.0), normal_strength=0.78,
            rough_min=0.74, rough_max=0.88, sheen=0.06, ao_dark=0.52, spec_ior=0.32,
        ),
        "navy": make_pbr_tex_mat(
            "Mat_Pouch_NavyCordura", "navy_pouch",
            uv_scale=(1.0, 1.0, 1.0), normal_strength=0.76,
            rough_min=0.74, rough_max=0.88, sheen=0.05, ao_dark=0.50, spec_ior=0.34,
        ),
        "kydex": make_pbr_tex_mat(
            "Mat_Holster_KydexBlack", "kydex",
            uv_scale=(1.0, 1.0, 1.0), normal_strength=0.68,
            rough_min=0.36, rough_max=0.46, metallic=0.04, coat=0.11, coat_rough=0.28,
            ao_dark=0.52, spec_ior=0.46, tint_mult=(0.82, 0.82, 0.82),
        ),
        "elastic": make_pbr_tex_mat(
            "Mat_Holster_ElasticStrap", "elastic_strap",
            uv_scale=(1.0, 1.0, 1.0), normal_strength=0.72,
            rough_min=0.66, rough_max=0.86, sheen=0.05, ao_dark=0.44, spec_ior=0.34,
        ),
        "cobra": make_pbr_tex_mat(
            "Mat_Hardware_CobraAnodized", "anodized_black",
            uv_scale=(1.0, 1.0, 1.0), normal_strength=0.28,
            rough_min=0.30, rough_max=0.40, metallic=0.76, coat=0.08, coat_rough=0.25,
            ao_dark=0.38, spec_ior=0.58,
        ),
        "polymer": make_pbr_tex_mat(
            "Mat_Hardware_PolymerBlack", "hardware_polymer",
            uv_scale=(1.0, 1.0, 1.0), normal_strength=0.50,
            rough_min=0.44, rough_max=0.56, metallic=0.05, coat=0.06, coat_rough=0.34,
            ao_dark=0.48, spec_ior=0.44,
        ),
        "black_webbing": make_pbr_tex_mat(
            "Mat_Webbing_BlackNylon", "cordura_belt",
            uv_scale=(1.2, 1.2, 1.2), normal_strength=0.62,
            rough_min=0.72, rough_max=0.86, sheen=0.04, ao_dark=0.46, spec_ior=0.32,
            tint_mult=(0.72, 0.72, 0.72),
        ),
        "stitch": make_simple_mat("Mat_Belt_StitchThread", "#383D47", roughness=0.82, metallic=0.0),
    }

    bvh, body_verts, temp_objs = load_base_body_bvh()

    waist_c, waist_rs = sample_waist_envelope(bvh, [BELT_Z_BOT, 1.027, BELT_Z_MID, 1.051, BELT_Z_TOP], n=96)
    _belt, r_front_out, r_left_out = build_duty_belt(col, waist_c, waist_rs, mats)
    cobra_info = build_cobra_buckle(col, waist_c, waist_rs, mats)
    olive_info = build_left_olive_3cell_pouch(col, waist_c, waist_rs, mats)
    navy_info = build_right_navy_pouch(col, waist_c, waist_rs, mats)
    holster_info = build_right_holster_rig(col, waist_c, waist_rs, bvh, body_verts, mats)

    qa = audit_collection(col, bvh)

    # Remove temporary read-only base_body BEFORE saving isolated part .blend!
    for o in temp_objs:
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    # Save isolated .blend
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    # Build waist polar inner/outer radius table at 15-deg increments for 07_combat_pants_legs
    waist_table = []
    for deg in range(0, 360, 15):
        th = math.radians(deg)
        p, nrm, _ = eval_curve(waist_c[0], waist_c[1], waist_rs, th)
        r_body = math.hypot(p.x - waist_c[0], p.y - waist_c[1])
        waist_table.append({
            "deg": deg,
            "body_r_m": round(r_body, 4),
            "belt_inner_r_m": round(r_body + BELT_CLEAR_M, 4),
            "belt_outer_r_m": round(r_body + BELT_CLEAR_M + BELT_THICK, 4),
        })

    meta = {
        "part": "06_belt_holster_pouches",
        "collection": COLLECTION_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "coordinate_frame": {"forward": "-Y", "back": "+Y", "left": "+X", "right": "-X", "up": "+Z"},
        "duty_belt": {
            "z_span_m": [BELT_Z_BOT, BELT_Z_TOP],
            "height_m": BELT_HEIGHT,
            "thickness_m": BELT_THICK,
            "body_clearance_m": BELT_CLEAR_M,
            "waist_center_xy_m": [round(waist_c[0], 4), round(waist_c[1], 4)],
            "front_outer_y_dist_m": round(r_front_out, 4),
            "left_outer_x_dist_m": round(r_left_out, 4),
            "polar_radii_15deg": waist_table,
        },
        "cobra_buckle": cobra_info,
        "asymmetry": {
            "left_olive_3cell_pouch": olive_info,
            "right_navy_rear_pouch": navy_info,
            "right_kydex_holster_rig": holster_info,
            "left_thigh_straps_count": 0,
        },
        "qa": qa,
        "textures": sorted(p.name for p in TEX_DIR.glob("*.png")),
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(qa, indent=2))
    if not qa["all_passed"]:
        print("[ERROR] Self-QA failed! Check metrics above.")
        sys.exit(2)


if __name__ == "__main__":
    main()
