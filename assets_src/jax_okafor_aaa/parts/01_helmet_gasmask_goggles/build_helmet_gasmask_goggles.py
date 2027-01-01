#!/usr/bin/env python3
"""Build Character #05 Jax 'Rhino' Okafor — Part 01 (Pass 2 AAA): Helmet, Smoked Goggles, Gas Mask & Balaclava.

Produces inside assets_src/jax_okafor_aaa/parts/01_helmet_gasmask_goggles/:
  - helmet_gasmask_goggles.blend  (Collection: PART_HELMET_GASMASK_GOGGLES; zero stray objects/lights/cameras)
  - metadata.json                 (helmet_crown_z, canister_min_x, neck-skirt slices, BVH clearance, mesh/mat stats)

Pass 2 upgrades from Pass 1 visual & BVH review:
  1. Smooth glassy Ops-Core FAST ballistic shell dome (NO vertex-wise _push_outside_bvh cratering!) —
     sized parametrically to clear Jax_Balaclava by >= 4.5 mm naturally, exact crown Z = 1.9500 m.
  2. Anatomical contoured balaclava neck skirt terminating smoothly at Z = 1.592 m (curved cleanly to
     Jax_BaseBody neck/upper-trap slope via BVH — zero square bib flaps or shoulder clips!).
  3. Clean untwisted goggle nose arch (analytic outward edge vectors, zero zero-area faces!),
     flush under helmet brow lip, dark smoked polycarbonate lens (Alpha=0.72, Rough=0.048, Coat=1.0, sheen=0.0).
  4. Snug full-face gas mask hugging balaclava cheeks/jaw with nose peak tucked seamlessly into goggle
     nose cutout (zero beak gap!), and point-by-point surface-conformed VoiceEmitter / ChinExhaust /
     FilterCanister_L / PortCap_R bases (zero daylight slivers AND zero BVH penetrations!).
  5. Sleeker low-profile comms earcups tucked cleanly BELOW the wide elastic goggle strap; taut helmet-hugging
     strap without side flaring; refined rear Velcro layout (wide horizontal occipital band + small upper
     crown patch, zero clunky T-stem!).
  6. Darker authentic matte-black/dark-gunmetal ballistic palette matching refs/{front,three_quarter,left_profile,back}.jpg.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree


PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
TEX_DIR = PART_DIR / "textures"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUT_BLEND = PART_DIR / "helmet_gasmask_goggles.blend"
OUT_META = PART_DIR / "metadata.json"
COLLECTION_NAME = "PART_HELMET_GASMASK_GOGGLES"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils  # noqa: E402


TARGET_HELMET_CROWN_Z = 1.950
MIN_ROUGH = 0.045
MIN_COAT_ROUGH = 0.045


# ---------------------------------------------------------------------------
# 1. Math, Smoothing & BMesh Helpers
# ---------------------------------------------------------------------------

def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = _clamp((x - edge0) / max(1e-8, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _catmull_rom_eval(xs: Sequence[float], ys: Sequence[float], x: float) -> float:
    n = len(xs)
    if x <= xs[0]:
        return float(ys[0])
    if x >= xs[-1]:
        return float(ys[-1])
    idx = 0
    for i in range(n - 1):
        if xs[i] <= x <= xs[i + 1]:
            idx = i
            break
    x0 = xs[max(0, idx - 1)]
    x1 = xs[idx]
    x2 = xs[idx + 1]
    x3 = xs[min(n - 1, idx + 2)]
    y0 = ys[max(0, idx - 1)]
    y1 = ys[idx]
    y2 = ys[idx + 1]
    y3 = ys[min(n - 1, idx + 2)]
    t = (x - x1) / max(1e-8, x2 - x1)
    t2 = t * t
    t3 = t2 * t
    m1 = (y2 - y0) / max(1e-8, x2 - x0) * (x2 - x1)
    m2 = (y3 - y1) / max(1e-8, x3 - x1) * (x2 - x1)
    return (
        (2.0 * t3 - 3.0 * t2 + 1.0) * y1
        + (t3 - 2.0 * t2 + t) * m1
        + (-2.0 * t3 + 3.0 * t2) * y2
        + (t3 - t2) * m2
    )


def _gauss_smooth_periodic(vals: Sequence[float], sigma: float = 1.6) -> List[float]:
    n = len(vals)
    rad = max(1, int(math.ceil(sigma * 3.0)))
    out = [0.0] * n
    inv = 0.5 / max(1e-6, sigma * sigma)
    for i in range(n):
        acc = 0.0
        wsum = 0.0
        for d in range(-rad, rad + 1):
            w = math.exp(-d * d * inv)
            acc += vals[(i + d) % n] * w
            wsum += w
        out[i] = acc / wsum
    return out


def _gauss_smooth_grid_periodic_u(grid: List[List[float]], sig_u: float = 1.4, sig_v: float = 0.8) -> List[List[float]]:
    nv = len(grid)
    nu = len(grid[0])
    tmp = [_gauss_smooth_periodic(row, sigma=sig_u) for row in grid]
    rad_v = max(1, int(math.ceil(sig_v * 3.0)))
    inv_v = 0.5 / max(1e-6, sig_v * sig_v)
    out = [[0.0] * nu for _ in range(nv)]
    for iv in range(nv):
        for iu in range(nu):
            acc = 0.0
            wsum = 0.0
            for dv in range(-rad_v, rad_v + 1):
                jv = max(0, min(nv - 1, iv + dv))
                w = math.exp(-dv * dv * inv_v)
                acc += tmp[jv][iu] * w
                wsum += w
            out[iv][iu] = acc / wsum
    return out


def _add_uv_grid_loft(
    bm: bmesh.types.BMesh,
    uv_layer,
    rings: Sequence[Sequence[Vector]],
    closed_u: bool = True,
    cap_start: bool = False,
    cap_end: bool = False,
    mat_idx: int = 0,
    uv_scale_u: float = 1.0,
    uv_scale_v: float = 1.0,
) -> List[bmesh.types.BMFace]:
    nr = len(rings)
    nu = len(rings[0])
    bm_rings = [[bm.verts.new(Vector(p)) for p in r] for r in rings]
    vs = [0.0]
    for ir in range(1, nr):
        seg = sum((rings[ir][k] - rings[ir - 1][k]).length for k in range(nu)) / max(1, nu)
        vs.append(vs[-1] + seg * uv_scale_v)
    avg_circ = 0.0
    for ir in range(nr):
        step_n = nu if closed_u else nu - 1
        avg_circ += sum((rings[ir][(k + 1) % nu] - rings[ir][k]).length for k in range(step_n))
    avg_circ = max(0.01, (avg_circ / max(1, nr)) * uv_scale_u)

    faces_out: List[bmesh.types.BMFace] = []
    n_seg = nu if closed_u else nu - 1
    for ir in range(nr - 1):
        v0, v1 = vs[ir], vs[ir + 1]
        for iu in range(n_seg):
            iu1 = (iu + 1) % nu
            u0 = (iu / float(n_seg)) * avg_circ
            u1 = ((iu + 1) / float(n_seg)) * avg_circ
            try:
                f = bm.faces.new((bm_rings[ir][iu], bm_rings[ir][iu1], bm_rings[ir + 1][iu1], bm_rings[ir + 1][iu]))
                f.material_index = mat_idx
                f.smooth = True
                for lp, uv in zip(f.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                    lp[uv_layer].uv = uv
                faces_out.append(f)
            except ValueError:
                pass
    if cap_start and closed_u and nu >= 3:
        c_pt = sum((Vector(p) for p in rings[0]), Vector()) / float(nu)
        vc = bm.verts.new(c_pt)
        for iu in range(nu):
            iu1 = (iu + 1) % nu
            try:
                f = bm.faces.new((bm_rings[0][iu1], bm_rings[0][iu], vc))
                f.material_index = mat_idx
                f.smooth = False
                for lp in f.loops:
                    lp[uv_layer].uv = (0.5, 0.5)
                faces_out.append(f)
            except ValueError:
                pass
    if cap_end and closed_u and nu >= 3:
        c_pt = sum((Vector(p) for p in rings[-1]), Vector()) / float(nu)
        vc = bm.verts.new(c_pt)
        for iu in range(nu):
            iu1 = (iu + 1) % nu
            try:
                f = bm.faces.new((bm_rings[-1][iu], bm_rings[-1][iu1], vc))
                f.material_index = mat_idx
                f.smooth = False
                for lp in f.loops:
                    lp[uv_layer].uv = (0.5, 0.5)
                faces_out.append(f)
            except ValueError:
                pass
    return faces_out


def _build_conformed_lathe_into_bmesh(
    bm: bmesh.types.BMesh,
    uv_layer,
    profile_rz: Sequence[Tuple[float, float]],
    origin: Vector,
    axis: Vector,
    n_seg: int = 40,
    mat_idx: int = 0,
    uv_scale: float = 3.5,
    cap_start: bool = True,
    cap_end: bool = True,
    smooth: bool = True,
    conform_bvh: BVHTree | None = None,
    conform_offset: float = 0.00035,
    conform_depth: float = 0.014,
) -> None:
    """Revolve (r, z_local) around axis; optionally snap rear ring flush onto conform_bvh (+offset, zero sliver!)."""
    ax = axis.normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(ax.z) < 0.90 else Vector((1.0, 0.0, 0.0))
    tx = (ref - ax * ref.dot(ax)).normalized()
    ty = ax.cross(tx).normalized()
    rings: List[List[Vector]] = []
    # Precompute rear surface distance per azimuth if conform_bvh is given
    z_base_hits: List[float] = [0.0] * n_seg
    if conform_bvh is not None:
        r0 = profile_rz[0][0]
        for k in range(n_seg):
            ang = 2.0 * math.pi * k / n_seg
            rad_dir = tx * math.cos(ang) + ty * math.sin(ang)
            best_z = -999.0
            for rf in (0.45, 0.78, 1.0):
                probe = origin + rad_dir * (r0 * rf) + ax * 0.040
                hit, _n, _i, _d = conform_bvh.ray_cast(probe, -ax, 0.110)
                if hit is not None:
                    best_z = max(best_z, (hit - origin).dot(ax))
            z_base_hits[k] = (best_z + conform_offset) if best_z > -900.0 else conform_offset

    # Precompute convex-safe inner rings if conform_bvh & cap_start so flat base cap never dives inside curved mask!
    if conform_bvh is not None and cap_start and len(profile_rz) >= 2:
        p_c = origin + ax * 0.040
        hc, _nc, _ic, _dc = conform_bvh.ray_cast(p_c, -ax, 0.110)
        zc_hit = ((hc - origin).dot(ax) + conform_offset + 0.0008) if hc is not None else (conform_offset + 0.0008)
        mid_r = profile_rz[0][0] * 0.50
        inner_ring_mid: List[Vector] = []
        for k in range(n_seg):
            ang = 2.0 * math.pi * k / n_seg
            rad_dir = tx * math.cos(ang) + ty * math.sin(ang)
            hm, _nm, _im, _dm = conform_bvh.ray_cast(origin + rad_dir * mid_r + ax * 0.040, -ax, 0.110)
            zm = ((hm - origin).dot(ax) + conform_offset + 0.0008) if hm is not None else zc_hit
            zm = max(zm, z_base_hits[k] * 0.5 + zc_hit * 0.5)
            inner_ring_mid.append(origin + ax * zm + rad_dir * mid_r)
        center_ring: List[Vector] = [
            origin + ax * max(zc_hit, z_base_hits[k]) + (tx * math.cos(2.0 * math.pi * k / n_seg) + ty * math.sin(2.0 * math.pi * k / n_seg)) * 0.0025
            for k in range(n_seg)
        ]
        rings.append(center_ring)
        rings.append(inner_ring_mid)

    for idx, (r, zl) in enumerate(profile_rz):
        c = origin + ax * zl
        ring: List[Vector] = []
        for k in range(n_seg):
            ang = 2.0 * math.pi * k / n_seg
            rad_dir = tx * math.cos(ang) + ty * math.sin(ang)
            if conform_bvh is not None and zl < conform_depth:
                t = _clamp(zl / max(1e-5, conform_depth), 0.0, 1.0)
                zl_adj = z_base_hits[k] * (1.0 - t) + zl * t
                ring.append(origin + ax * zl_adj + rad_dir * r)
            else:
                ring.append(c + rad_dir * r)
        rings.append(ring)

    faces = _add_uv_grid_loft(
        bm, uv_layer, rings, closed_u=True, cap_start=cap_start, cap_end=cap_end,
        mat_idx=mat_idx, uv_scale_u=uv_scale, uv_scale_v=uv_scale,
    )
    for f in faces:
        f.smooth = smooth


def _add_beveled_box_into_bmesh(
    bm: bmesh.types.BMesh,
    uv_layer,
    matrix: Matrix,
    size_xyz: Tuple[float, float, float],
    bevel_offset: float = 0.0012,
    bevel_segs: int = 2,
    mat_idx: int = 0,
) -> None:
    tmp = bmesh.new()
    bmesh.ops.create_cube(tmp, size=1.0, matrix=Matrix.Diagonal((size_xyz[0], size_xyz[1], size_xyz[2], 1.0)))
    if bevel_offset > 1e-6:
        bmesh.ops.bevel(
            tmp, geom=list(tmp.edges), offset=bevel_offset, segments=bevel_segs,
            affect="EDGES", clamp_overlap=True,
        )
    bmesh.ops.transform(tmp, matrix=matrix, verts=tmp.verts)
    bmesh.ops.recalc_face_normals(tmp, faces=tmp.faces)
    vmap = [bm.verts.new(v.co) for v in tmp.verts]
    for f in tmp.faces:
        try:
            nf = bm.faces.new([vmap[v.index] for v in f.verts])
            nf.material_index = mat_idx
            nf.smooth = False
            n = f.normal
            ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
            for lp in nf.loops:
                p = lp.vert.co
                if az >= ax and az >= ay:
                    lp[uv_layer].uv = (p.x * 6.0, p.y * 6.0)
                elif ay >= ax:
                    lp[uv_layer].uv = (p.x * 6.0, p.z * 6.0)
                else:
                    lp[uv_layer].uv = (p.y * 6.0, p.z * 6.0)
        except ValueError:
            pass
    tmp.free()


def _finalize_mesh_obj(
    name: str,
    bm: bmesh.types.BMesh,
    col: bpy.types.Collection,
    materials: Sequence[bpy.types.Material],
    angle_deg: float = 42.0,
    weighted_normal: bool = False,
) -> bpy.types.Object:
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    loose = [v for v in bm.verts if not v.link_edges]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    zero_f = [f for f in bm.faces if f.calc_area() <= 1e-8]
    if zero_f:
        bmesh.ops.delete(bm, geom=zero_f, context="FACES")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    for m in materials:
        obj.data.materials.append(m)
    common_utils.apply_smooth_by_angle(obj, angle_deg=angle_deg, weighted_normal=weighted_normal)
    common_utils.sanitize_mesh(obj, merge_dist=1e-5, apply_scale=True, remove_unused_materials=True)
    return obj


def _assign_head_neck_weights(obj: bpy.types.Object, z_neck_full: float = 1.615, z_head_full: float = 1.695) -> None:
    vg_head = obj.vertex_groups.get("mixamorig:Head") or obj.vertex_groups.new(name="mixamorig:Head")
    vg_neck = obj.vertex_groups.get("mixamorig:Neck") or obj.vertex_groups.new(name="mixamorig:Neck")
    mw = obj.matrix_world
    for v in obj.data.vertices:
        z = (mw @ v.co).z
        wh = _smoothstep(z_neck_full, z_head_full, z)
        wn = 1.0 - wh
        if wh > 1e-4:
            vg_head.add([v.index], wh, "REPLACE")
        if wn > 1e-4:
            vg_neck.add([v.index], wn, "REPLACE")


def _assign_rigid_head_weight(obj: bpy.types.Object) -> None:
    vg = obj.vertex_groups.get("mixamorig:Head") or obj.vertex_groups.new(name="mixamorig:Head")
    vg.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")


def _re_sanitize(obj: bpy.types.Object) -> None:
    """Re-run sanitize_mesh after any BVH push so zero-area faces or duplicates never survive."""
    common_utils.sanitize_mesh(obj, merge_dist=1e-5, apply_scale=True, remove_unused_materials=True)


# ---------------------------------------------------------------------------
# 2. BVH Clearance & Penetration Audit (Vertex + 5x5 Bilinear Face Samples)
# ---------------------------------------------------------------------------

def _count_ray_hits(bvh: BVHTree, origin: Vector, direction: Vector, max_dist: float = 1.5) -> int:
    hits = 0
    cur = origin.copy()
    rem = max_dist
    eps = 1e-4
    for _ in range(24):
        loc, _nrm, _idx, dist = bvh.ray_cast(cur, direction, rem)
        if loc is None or dist is None:
            break
        hits += 1
        cur = loc + direction * eps
        rem -= (dist + eps)
        if rem <= 1e-4:
            break
    return hits


def _is_inside_closed_bvh(bvh: BVHTree, pt: Vector, dist_cap: float = 0.08) -> Tuple[bool, float]:
    """True inside-test via 3 orthogonal odd-even parity rays + nearest-face distance."""
    loc, nrm, _idx, dist = bvh.find_nearest(pt, dist_cap)
    if loc is None or nrm is None:
        return False, dist_cap
    # Majority vote of 3 non-coplanar rays (immune to concave ears/eye-sockets & inner-wall normal ambiguity!)
    dirs = (
        Vector((0.971, 0.173, 0.165)).normalized(),
        Vector((-0.241, 0.943, 0.229)).normalized(),
        Vector((0.188, -0.274, 0.943)).normalized(),
    )
    inside_votes = sum(1 for d in dirs if (_count_ray_hits(bvh, pt, d) % 2) == 1)
    is_in = inside_votes >= 2
    sd = -dist if is_in else dist
    return is_in, sd


def _audit_pair_clearance(
    src_obj: bpy.types.Object,
    tgt_bvh: BVHTree,
    max_dist: float = 0.045,
) -> Dict:
    mw = src_obj.matrix_world
    v_pen = 0
    f_pen = 0
    min_sd = 999.0
    worst_pt: List[float] | None = None

    for v in src_obj.data.vertices:
        wp = mw @ v.co
        inside, sd = _is_inside_closed_bvh(tgt_bvh, wp, max_dist)
        if sd < min_sd:
            min_sd = sd
            worst_pt = [round(wp.x, 4), round(wp.y, 4), round(wp.z, 4)]
        if inside and sd < -0.00015:
            v_pen += 1

    verts = src_obj.data.vertices
    n_f_samples = 0
    steps = (0.12, 0.31, 0.50, 0.69, 0.88)
    for poly in src_obj.data.polygons:
        vi = poly.vertices
        if len(vi) == 4:
            p0, p1, p2, p3 = (mw @ verts[k].co for k in vi)
            for u in steps:
                a = p0.lerp(p1, u)
                b = p3.lerp(p2, u)
                for w in steps:
                    pt = a.lerp(b, w)
                    n_f_samples += 1
                    inside, sd = _is_inside_closed_bvh(tgt_bvh, pt, max_dist)
                    if sd < min_sd:
                        min_sd = sd
                        worst_pt = [round(pt.x, 4), round(pt.y, 4), round(pt.z, 4)]
                    if inside and sd < -0.00015:
                        f_pen += 1
        elif len(vi) == 3:
            p0, p1, p2 = (mw @ verts[k].co for k in vi)
            for u in (0.18, 0.42, 0.66):
                for w in (0.18, 0.42, 0.66):
                    if u + w < 0.96:
                        pt = p0 * (1.0 - u - w) + p1 * u + p2 * w
                        n_f_samples += 1
                        inside, sd = _is_inside_closed_bvh(tgt_bvh, pt, max_dist)
                        if sd < min_sd:
                            min_sd = sd
                            worst_pt = [round(pt.x, 4), round(pt.y, 4), round(pt.z, 4)]
                        if inside and sd < -0.00015:
                            f_pen += 1

    return {
        "vert_penetrations": v_pen,
        "face_5x5_penetrations": f_pen,
        "face_samples_checked": n_f_samples,
        "min_signed_clearance_mm": round(min_sd * 1000.0, 3) if min_sd < 900.0 else None,
        "worst_point_m": worst_pt,
    }


def _push_outside_bvh_safe(
    obj: bpy.types.Object,
    tgt_bvh: BVHTree,
    req_m: float = 0.0010,
    max_probe: float = 0.030,
    iters: int = 2,
) -> int:
    mw = obj.matrix_world
    mwi = mw.inverted_safe()
    total = 0
    for _ in range(iters):
        moved = 0
        for v in obj.data.vertices:
            wp = mw @ v.co
            loc, nrm, _i, _d = tgt_bvh.find_nearest(wp, max_probe)
            if loc is None or nrm is None:
                continue
            nn = nrm.normalized()
            sd = (wp - loc).dot(nn)
            if sd < req_m:
                v.co = mwi @ (wp + nn * (req_m - sd + 0.00025))
                moved += 1
        total += moved
        if moved == 0:
            break
    if total:
        obj.data.update()
    return total


# ---------------------------------------------------------------------------
# 3. Packed PBR Materials (OpenGL +Y Normals, sheen=0.0, roughness>=0.045)
# ---------------------------------------------------------------------------

def _load_image_packed(path: Path, colorspace: str) -> bpy.types.Image:
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    try:
        img.pack()
    except Exception:
        pass
    return img


def _make_textured_pbr_mat(
    name: str,
    prefix: str,
    uv_scale: Tuple[float, float, float] = (2.2, 2.2, 1.0),
    metallic: float = 0.0,
    coat_weight: float = 0.0,
    coat_rough: float = 0.36,
    spec_ior: float = 0.45,
    normal_strength: float = 1.0,
    ao_dark: float = 0.48,
    ao_dist: float = 0.045,
    tint_mult: Tuple[float, float, float] | None = None,
) -> bpy.types.Material:
    mat, nt, bsdf, _ = common_utils._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1080, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-880, 0)
    mp.inputs["Scale"].default_value = uv_scale
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    tex_col = nt.nodes.new("ShaderNodeTexImage")
    tex_col.location = (-620, 260)
    tex_col.image = _load_image_packed(TEX_DIR / f"{prefix}_albedo.png", "sRGB")
    nt.links.new(mp.outputs["Vector"], tex_col.inputs["Vector"])

    col_out = tex_col.outputs["Color"]
    if tint_mult is not None:
        mx_t = nt.nodes.new("ShaderNodeMix")
        mx_t.data_type = "RGBA"
        mx_t.blend_type = "MULTIPLY"
        mx_t.location = (-360, 260)
        mx_t.inputs["Factor"].default_value = 1.0
        mx_t.inputs["B"].default_value = (*tint_mult, 1.0)
        nt.links.new(col_out, mx_t.inputs["A"])
        col_out = mx_t.outputs["Result"]

    if ao_dark > 0.01:
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 8
        ao.inputs["Distance"].default_value = ao_dist
        ao.location = (-360, 460)
        mx_ao = nt.nodes.new("ShaderNodeMix")
        mx_ao.data_type = "RGBA"
        mx_ao.blend_type = "MULTIPLY"
        mx_ao.location = (-120, 260)
        mx_ao.inputs["Factor"].default_value = ao_dark
        nt.links.new(col_out, mx_ao.inputs["A"])
        nt.links.new(ao.outputs["AO"], mx_ao.inputs["B"])
        col_out = mx_ao.outputs["Result"]
    nt.links.new(col_out, bsdf.inputs["Base Color"])

    tex_r = nt.nodes.new("ShaderNodeTexImage")
    tex_r.location = (-620, -40)
    tex_r.image = _load_image_packed(TEX_DIR / f"{prefix}_rough.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], tex_r.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (-260, -40)
    mr.clamp = True
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 1.0
    mr.inputs["To Min"].default_value = MIN_ROUGH
    mr.inputs["To Max"].default_value = 0.99
    nt.links.new(tex_r.outputs["Color"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    tex_n = nt.nodes.new("ShaderNodeTexImage")
    tex_n.location = (-620, -340)
    tex_n.image = _load_image_packed(TEX_DIR / f"{prefix}_normal.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], tex_n.inputs["Vector"])
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.space = "TANGENT"
    nm.inputs["Strength"].default_value = normal_strength
    nm.location = (-260, -340)
    nt.links.new(tex_n.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = spec_ior
    bsdf.inputs["Coat Weight"].default_value = coat_weight
    bsdf.inputs["Coat Roughness"].default_value = max(MIN_COAT_ROUGH, coat_rough)
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    return common_utils.enforce_pbr_invariants(mat)


def build_materials() -> Dict[str, bpy.types.Material]:
    mats: Dict[str, bpy.types.Material] = {}
    # Tuned linear tints for authentic matte-black/dark-gunmetal ballistic charcoal matching refs/*.jpg under AgX - Punchy
    mats["helmet_shell"] = _make_textured_pbr_mat(
        "Mat_Jax_HelmetShell", "helmet_polymer", uv_scale=(2.2, 2.2, 1.0),
        metallic=0.08, coat_weight=0.10, coat_rough=0.34, spec_ior=0.48, normal_strength=0.95, ao_dark=0.55,
        tint_mult=(0.48, 0.50, 0.53),
    )
    mats["helmet_edge_rubber"] = _make_textured_pbr_mat(
        "Mat_Jax_HelmetEdgeRubber", "gasmask_rubber", uv_scale=(3.2, 3.2, 1.0),
        metallic=0.0, coat_weight=0.05, coat_rough=0.40, spec_ior=0.40, normal_strength=0.80, ao_dark=0.58,
        tint_mult=(0.56, 0.58, 0.60),
    )
    mats["helmet_polymer"] = _make_textured_pbr_mat(
        "Mat_Jax_HelmetPolymer", "tpu_polymer", uv_scale=(3.0, 3.0, 1.0),
        metallic=0.10, coat_weight=0.10, coat_rough=0.32, spec_ior=0.50, normal_strength=0.90, ao_dark=0.56,
        tint_mult=(0.76, 0.78, 0.82),
    )
    mats["helmet_hardware"] = _make_textured_pbr_mat(
        "Mat_Jax_HelmetHardware", "tpu_polymer", uv_scale=(4.0, 4.0, 1.0),
        metallic=0.68, coat_weight=0.06, coat_rough=0.26, spec_ior=0.58, normal_strength=0.65, ao_dark=0.50,
        tint_mult=(0.68, 0.71, 0.76),
    )
    mats["velcro_loop"] = _make_textured_pbr_mat(
        "Mat_Jax_VelcroLoop", "velcro_loop", uv_scale=(4.8, 4.8, 1.0),
        metallic=0.0, coat_weight=0.0, coat_rough=0.45, spec_ior=0.22, normal_strength=1.25, ao_dark=0.58,
        tint_mult=(0.78, 0.80, 0.82),
    )
    mats["balaclava"] = _make_textured_pbr_mat(
        "Mat_Jax_BalaclavaKnit", "balaclava_knit", uv_scale=(4.0, 4.0, 1.0),
        metallic=0.0, coat_weight=0.0, coat_rough=0.45, spec_ior=0.26, normal_strength=1.15, ao_dark=0.60,
        tint_mult=(0.76, 0.78, 0.80),
    )
    mats["webbing_strap"] = _make_textured_pbr_mat(
        "Mat_Jax_WebbingStrap", "webbing_strap", uv_scale=(3.6, 3.6, 1.0),
        metallic=0.0, coat_weight=0.0, coat_rough=0.45, spec_ior=0.28, normal_strength=1.18, ao_dark=0.54,
        tint_mult=(0.82, 0.84, 0.86),
    )
    mats["goggle_tpu"] = _make_textured_pbr_mat(
        "Mat_Jax_GoggleTPU", "tpu_polymer", uv_scale=(3.5, 3.5, 1.0),
        metallic=0.05, coat_weight=0.10, coat_rough=0.30, spec_ior=0.48, normal_strength=0.90, ao_dark=0.58,
        tint_mult=(0.64, 0.66, 0.70),
    )
    mats["foam_seal"] = _make_textured_pbr_mat(
        "Mat_Jax_FoamSeal", "velcro_loop", uv_scale=(5.0, 5.0, 1.0),
        metallic=0.0, coat_weight=0.0, coat_rough=0.45, spec_ior=0.20, normal_strength=1.10, ao_dark=0.62,
        tint_mult=(0.55, 0.56, 0.58),
    )
    mats["gasmask_rubber"] = _make_textured_pbr_mat(
        "Mat_Jax_GasMaskRubber", "gasmask_rubber", uv_scale=(3.0, 3.0, 1.0),
        metallic=0.02, coat_weight=0.14, coat_rough=0.33, spec_ior=0.48, normal_strength=0.95, ao_dark=0.58,
        tint_mult=(0.72, 0.74, 0.78),
    )
    mats["gasmask_metal"] = _make_textured_pbr_mat(
        "Mat_Jax_GasMaskMetal", "tpu_polymer", uv_scale=(5.0, 5.0, 1.0),
        metallic=0.72, coat_weight=0.05, coat_rough=0.26, spec_ior=0.56, normal_strength=0.60, ao_dark=0.48,
        tint_mult=(0.48, 0.50, 0.55),
    )

    # Dark smoked ballistic polycarbonate shield lens (glTF-native Principled BSDF, zero milky haze!)
    lmat, _, lbsdf, _ = common_utils._new_material("Mat_Jax_GoggleLensSmoked")
    lbsdf.inputs["Base Color"].default_value = (0.032, 0.036, 0.042, 1.0)
    lbsdf.inputs["Alpha"].default_value = 0.66
    lbsdf.inputs["Roughness"].default_value = 0.048
    lbsdf.inputs["Metallic"].default_value = 0.0
    lbsdf.inputs["IOR"].default_value = 1.585
    lbsdf.inputs["Transmission Weight"].default_value = 0.0
    lbsdf.inputs["Specular IOR Level"].default_value = 0.90
    lbsdf.inputs["Coat Weight"].default_value = 1.0
    lbsdf.inputs["Coat Roughness"].default_value = 0.048
    lbsdf.inputs["Sheen Weight"].default_value = 0.0
    if hasattr(lmat, "blend_method"):
        lmat.blend_method = "BLEND"
    if hasattr(lmat, "surface_render_method"):
        lmat.surface_render_method = "BLENDED"
    mats["goggle_lens"] = common_utils.enforce_pbr_invariants(lmat)
    return mats


# ---------------------------------------------------------------------------
# 4. Parametric Anatomical Surface Samplers
# ---------------------------------------------------------------------------

def _balaclava_center_y(z: float) -> float:
    return _catmull_rom_eval(
        [1.595, 1.622, 1.650, 1.682, 1.740, 1.800, 1.860, 1.925],
        [0.004, -0.002, -0.010, -0.024, -0.038, -0.034, -0.032, -0.028],
        z,
    )


def _helmet_outer_rim_z(th_abs: float) -> float:
    """FAST XP High-Cut ballistic helmet rim height Z vs azimuth from front (-Y=0) to back (+Y=pi)."""
    ks = [0.0, 0.35, 0.72, 1.08, 1.48, 1.82, 2.15, 2.50, math.pi]
    zs = [1.849, 1.848, 1.841, 1.825, 1.819, 1.806, 1.766, 1.747, 1.745]
    return _catmull_rom_eval(ks, zs, _clamp(th_abs, 0.0, math.pi))


def _helmet_shell_outer_pt(theta: float, v: float) -> Vector:
    """Evaluate smooth glassy Ops-Core FAST ballistic shell (exact crown Z = 1.9500 m!)."""
    th_abs = abs(math.atan2(math.sin(theta), math.cos(theta)))
    st = math.sin(theta)
    ct = -math.cos(theta)  # -1 front (-Y), +1 back (+Y)
    z_rim = _helmet_outer_rim_z(th_abs)
    elev = v * (math.pi * 0.5)
    c_e = math.cos(elev)
    s_e = math.sin(elev)
    r_prof = c_e ** 0.72
    z_prof = s_e ** 0.90
    z = z_rim + (TARGET_HELMET_CROWN_Z - z_rim) * z_prof

    flare = (1.0 - _smoothstep(0.0, 0.30, v)) * (
        0.0040 * (1.0 - _smoothstep(0.0, 0.70, th_abs))
        + 0.0085 * _smoothstep(1.95, 2.70, th_abs)
    )
    rx = 0.1095 + flare
    ry_f = 0.1380 + flare
    ry_b = 0.1315 + flare
    ry = ry_f if ct < 0.0 else ry_b
    fullness = 1.0 + 0.045 * math.sin(v * math.pi)
    x = st * rx * r_prof * fullness
    y = -0.028 + ct * ry * r_prof * fullness
    return Vector((x, y, z))


def _helmet_ray_surface_pt(
    helmet_bvh: BVHTree,
    theta: float,
    z: float,
    offset_m: float = 0.00045,
) -> Tuple[Vector, Vector]:
    st = math.sin(theta)
    ct = -math.cos(theta)
    radial = Vector((st, ct, 0.0)).normalized()
    origin = Vector((0.0, -0.028, z)) + radial * 0.25
    hit, nrm, _i, _d = helmet_bvh.ray_cast(origin, -radial, 0.28)
    if hit is None or nrm is None:
        loc, fnrm, _i, _d = helmet_bvh.find_nearest(Vector((st * 0.108, -0.028 + ct * 0.132, z)))
        hit = loc if loc is not None else origin - radial * 0.14
        nrm = fnrm if fnrm is not None else radial
    nn = nrm.normalized()
    if nn.dot(radial) < 0.0:
        nn = -nn
    return hit + nn * offset_m, nn


# ---------------------------------------------------------------------------
# 5. Sub-Part Builders
# ---------------------------------------------------------------------------

def build_balaclava(
    base_bvh: BVHTree,
    col: bpy.types.Collection,
    mats: Dict[str, bpy.types.Material],
) -> Tuple[bpy.types.Object, List[Dict]]:
    """Build smooth contoured matte-black balaclava covering skull/ears/jaw/neck (saddle collar, zero shoulder spikes!)."""
    nu = 64
    nv = 26
    # Contoured tactical turtleneck saddle curve: Z=1.594 m front throat / back nape, lifting cleanly to Z=1.622 m over lateral traps!
    z_grid: List[List[float]] = []
    radii: List[List[float]] = []
    for iv in range(nv):
        tv = iv / float(nv - 1)
        z_row: List[float] = []
        r_row: List[float] = []
        for iu in range(nu):
            th = (2.0 * math.pi * iu) / nu  # 0=+X, pi/2=+Y back, 3pi/2=-Y fwd
            dx, dy = math.cos(th), math.sin(th)
            # Lift bottom hem smoothly over left/right trapezius ridge (prevents shoulder-arm ray spikes!)
            z_bot = 1.594 + 0.032 * (dx * dx) ** 1.3
            z_top = 1.920
            # Slightly denser rings near jaw/mask/neck
            z = z_bot + (z_top - z_bot) * tv
            cy = _balaclava_center_y(z)
            # Short ray starting strictly inside neck/head envelope (0.145 m max!) so shoulders/arms are NEVER hit!
            ray_len = 0.135 if z < 1.650 else 0.185
            ray_orig = Vector((dx * ray_len, cy + dy * ray_len, z))
            hit, _n, _i, dist = base_bvh.ray_cast(ray_orig, Vector((-dx, -dy, 0.0)), ray_len - 0.025)
            r = (ray_len - dist) if (hit is not None and dist is not None) else 0.080
            # Extra safety neck cylinder cap below 1.645 m so zero stray trap bump spikes outward
            if z < 1.645:
                r = min(r, 0.098 + 0.008 * abs(dy))
            if 1.745 <= z <= 1.835 and abs(dx) > 0.85:
                r = max(r, 0.090)
            z_row.append(z)
            r_row.append(r)
        z_grid.append(z_row)
        radii.append(r_row)

    sm_r = _gauss_smooth_grid_periodic_u(radii, sig_u=1.8, sig_v=0.80)
    wall = 0.0020
    inner_pts: List[List[Vector]] = []
    outer_pts: List[List[Vector]] = []
    for iv in range(nv):
        in_row: List[Vector] = []
        out_row: List[Vector] = []
        for iu in range(nu):
            th = (2.0 * math.pi * iu) / nu
            dx, dy = math.cos(th), math.sin(th)
            z = z_grid[iv][iu]
            cy = _balaclava_center_y(z)
            r_base = max(radii[iv][iu], sm_r[iv][iu])
            r_in = r_base + 0.0052
            if 1.645 <= z <= 1.745 and dy < -0.35:
                r_in += 0.0022 * _smoothstep(-0.35, -0.85, dy) * math.sin(((z - 1.645) / 0.100) * math.pi)
            r_out = r_in + wall
            in_row.append(Vector((dx * r_in, cy + dy * r_in, z)))
            out_row.append(Vector((dx * r_out, cy + dy * r_out, z)))
        inner_pts.append(in_row)
        outer_pts.append(out_row)

    apex_in = Vector((0.0, -0.028, 1.9278))
    apex_out = Vector((0.0, -0.028, 1.9278 + wall))

    def _is_eye_opening_quad(iv: int, iu: int) -> bool:
        zm = 0.25 * (z_grid[iv][iu] + z_grid[iv][(iu + 1) % nu] + z_grid[min(nv - 1, iv + 1)][iu] + z_grid[min(nv - 1, iv + 1)][(iu + 1) % nu])
        if zm < 1.787 or zm > 1.830:
            return False
        th_mid = (2.0 * math.pi * (iu + 0.5)) / nu
        x_approx = math.cos(th_mid) * 0.082
        if math.sin(th_mid) > -0.45:
            return False
        nx = abs(x_approx) / 0.062
        nz = abs(zm - 1.8085) / 0.0195
        return (nx ** 2.6 + nz ** 2.6) < 1.0

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    v_in = [[bm.verts.new(p) for p in row] for row in inner_pts]
    v_out = [[bm.verts.new(p) for p in row] for row in outer_pts]
    v_ain = bm.verts.new(apex_in)
    v_aout = bm.verts.new(apex_out)
    keep = [[not _is_eye_opening_quad(iv, iu) for iu in range(nu)] for iv in range(nv - 1)]

    for iv in range(nv - 1):
        for iu in range(nu):
            if not keep[iv][iu]:
                continue
            iu1 = (iu + 1) % nu
            u0, u1 = (iu / float(nu)) * 1.8, ((iu + 1) / float(nu)) * 1.8
            v0, v1 = z_grid[iv][iu] * 3.0, z_grid[iv + 1][iu] * 3.0
            fo = bm.faces.new((v_out[iv][iu], v_out[iv][iu1], v_out[iv + 1][iu1], v_out[iv + 1][iu]))
            fi = bm.faces.new((v_in[iv][iu1], v_in[iv][iu], v_in[iv + 1][iu], v_in[iv + 1][iu1]))
            fo.smooth = fi.smooth = True
            for lp, uv in zip(fo.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                lp[uv_layer].uv = uv
            for lp, uv in zip(fi.loops, [(u1, v0), (u0, v0), (u0, v1), (u1, v1)]):
                lp[uv_layer].uv = uv

    for iu in range(nu):
        iu1 = (iu + 1) % nu
        fo = bm.faces.new((v_out[nv - 1][iu], v_out[nv - 1][iu1], v_aout))
        fi = bm.faces.new((v_in[nv - 1][iu1], v_in[nv - 1][iu], v_ain))
        fo.smooth = fi.smooth = True
        for lp in fo.loops:
            lp[uv_layer].uv = (lp.vert.co.x * 4.0 + 0.5, lp.vert.co.y * 4.0 + 0.5)
        for lp in fi.loops:
            lp[uv_layer].uv = (lp.vert.co.x * 4.0 + 0.5, lp.vert.co.y * 4.0 + 0.5)
        fb = bm.faces.new((v_in[0][iu], v_in[0][iu1], v_out[0][iu1], v_out[0][iu]))
        fb.smooth = True
        for lp in fb.loops:
            lp[uv_layer].uv = (iu / float(nu), 0.0)

    for iv in range(nv - 1):
        for iu in range(nu):
            if not keep[iv][iu]:
                continue
            iu_prev = (iu - 1) % nu
            iu_next = (iu + 1) % nu
            if iv > 0 and not keep[iv - 1][iu]:
                bm.faces.new((v_in[iv][iu], v_out[iv][iu], v_out[iv][iu_next], v_in[iv][iu_next])).smooth = True
            if iv < nv - 2 and not keep[iv + 1][iu]:
                bm.faces.new((v_out[iv + 1][iu], v_in[iv + 1][iu], v_in[iv + 1][iu_next], v_out[iv + 1][iu_next])).smooth = True
            if not keep[iv][iu_prev]:
                bm.faces.new((v_out[iv][iu], v_in[iv][iu], v_in[iv + 1][iu], v_out[iv + 1][iu])).smooth = True
            if not keep[iv][iu_next]:
                bm.faces.new((v_in[iv][iu_next], v_out[iv][iu_next], v_out[iv + 1][iu_next], v_in[iv + 1][iu_next])).smooth = True

    unused = [v for v in bm.verts if not v.link_faces]
    if unused:
        bmesh.ops.delete(bm, geom=unused, context="VERTS")

    obj = _finalize_mesh_obj("Jax_Balaclava", bm, col, [mats["balaclava"]], angle_deg=55.0)
    _push_outside_bvh_safe(obj, base_bvh, req_m=0.0022, max_probe=0.030, iters=3)
    _re_sanitize(obj)
    _assign_head_neck_weights(obj, z_neck_full=1.615, z_head_full=1.690)

    mw = obj.matrix_world
    pts = [mw @ v.co for v in obj.data.vertices]
    neck_slices: List[Dict] = []
    for zt in (1.596, 1.610, 1.624, 1.640, 1.658):
        band = [p for p in pts if abs(p.z - zt) <= 0.008]
        if band:
            neck_slices.append({
                "z_m": round(zt, 4),
                "min_x": round(min(p.x for p in band), 4),
                "max_x": round(max(p.x for p in band), 4),
                "min_y_fwd": round(min(p.y for p in band), 4),
                "max_y_back": round(max(p.y for p in band), 4),
            })
    return obj, neck_slices


def build_helmet_shell_and_trim(
    col: bpy.types.Collection,
    mats: Dict[str, bpy.types.Material],
) -> Tuple[bpy.types.Object, bpy.types.Object]:
    """Build silky-smooth closed-manifold FAST ballistic shell (exact crown Z=1.9500 m) + continuous rolled edge trim."""
    nu = 72
    nv = 24
    wall = 0.0068

    outer_rings: List[List[Vector]] = []
    inner_rings: List[List[Vector]] = []
    core = Vector((0.0, -0.028, 1.812))
    for iv in range(nv - 1):
        v = iv / float(nv - 1)
        orow: List[Vector] = []
        irow: List[Vector] = []
        for iu in range(nu):
            th = (2.0 * math.pi * iu) / nu
            po = _helmet_shell_outer_pt(th, v)
            nd = (po - core).normalized()
            pi = po - nd * wall
            orow.append(po)
            irow.append(pi)
        outer_rings.append(orow)
        inner_rings.append(irow)

    nr = len(outer_rings)
    apex_out = Vector((0.0, -0.028, TARGET_HELMET_CROWN_Z))
    apex_in = Vector((0.0, -0.028, TARGET_HELMET_CROWN_Z - wall))

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    v_out = [[bm.verts.new(p) for p in r] for r in outer_rings]
    v_in = [[bm.verts.new(p) for p in r] for r in inner_rings]
    va_out = bm.verts.new(apex_out)
    va_in = bm.verts.new(apex_in)

    for ir in range(nr - 1):
        v0 = ir / float(nr)
        v1 = (ir + 1) / float(nr)
        for iu in range(nu):
            iu1 = (iu + 1) % nu
            u0 = (iu / float(nu)) * 2.0
            u1 = ((iu + 1) / float(nu)) * 2.0
            fo = bm.faces.new((v_out[ir][iu], v_out[ir][iu1], v_out[ir + 1][iu1], v_out[ir + 1][iu]))
            fi = bm.faces.new((v_in[ir][iu1], v_in[ir][iu], v_in[ir + 1][iu], v_in[ir + 1][iu1]))
            fo.smooth = fi.smooth = True
            for lp, uv in zip(fo.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                lp[uv_layer].uv = uv
            for lp, uv in zip(fi.loops, [(u1, v0), (u0, v0), (u0, v1), (u1, v1)]):
                lp[uv_layer].uv = uv

    for iu in range(nu):
        iu1 = (iu + 1) % nu
        fo = bm.faces.new((v_out[nr - 1][iu], v_out[nr - 1][iu1], va_out))
        fi = bm.faces.new((v_in[nr - 1][iu1], v_in[nr - 1][iu], va_in))
        fo.smooth = fi.smooth = True
        for lp in fo.loops:
            lp[uv_layer].uv = (lp.vert.co.x * 3.0 + 0.5, (lp.vert.co.y + 0.028) * 3.0 + 0.5)
        for lp in fi.loops:
            lp[uv_layer].uv = (lp.vert.co.x * 3.0 + 0.5, (lp.vert.co.y + 0.028) * 3.0 + 0.5)
        fb = bm.faces.new((v_in[0][iu], v_in[0][iu1], v_out[0][iu1], v_out[0][iu]))
        fb.smooth = True
        for lp in fb.loops:
            lp[uv_layer].uv = (iu / float(nu) * 2.0, 0.0)

    # NO vertex-wise _push_outside_bvh on Helmet_Shell -> silky-smooth ballistic dome!
    shell_obj = _finalize_mesh_obj("Jax_Helmet_Shell", bm, col, [mats["helmet_shell"]], angle_deg=60.0)
    _assign_rigid_head_weight(shell_obj)

    # Continuous rolled rubber U-channel edge trim positioned cleanly right beneath bottom rim (0 overlap!)
    trim_rings: List[List[Vector]] = []
    n_t = 72
    n_prof = 12
    for i in range(n_t):
        th = (2.0 * math.pi * i) / n_t
        p_rim = _helmet_shell_outer_pt(th, 0.0)
        p_next = _helmet_shell_outer_pt((2.0 * math.pi * (i + 1)) / n_t, 0.0)
        nd = (p_rim - core).normalized()
        out_h = Vector((nd.x, nd.y, 0.0)).normalized()
        tang = (p_next - p_rim).normalized()
        up_v = out_h.cross(tang).normalized()
        if up_v.z < 0:
            up_v = -up_v
        # Center of bead sits cleanly 5.2 mm below shell outer rim lip so top touches rim seamlessly w/ 0 penetration!
        p_center = p_rim - nd * (wall * 0.5) + Vector((0.0, 0.0, -0.0056))
        ring = [
            p_center + out_h * (math.cos(2.0 * math.pi * k / n_prof) * 0.0062)
                     + up_v * (math.sin(2.0 * math.pi * k / n_prof) * 0.0042)
            for k in range(n_prof)
        ]
        trim_rings.append(ring)

    bm_t = bmesh.new()
    uv_t = bm_t.loops.layers.uv.new("UVMap")
    v_tr = [[bm_t.verts.new(p) for p in r] for r in trim_rings]
    for i in range(n_t):
        ni = (i + 1) % n_t
        u0, u1 = (i / float(n_t)) * 3.0, ((i + 1) / float(n_t)) * 3.0
        for k in range(n_prof):
            nk = (k + 1) % n_prof
            v0, v1 = k / float(n_prof), (k + 1) / float(n_prof)
            f = bm_t.faces.new((v_tr[i][k], v_tr[ni][k], v_tr[ni][nk], v_tr[i][nk]))
            f.smooth = True
            for lp, uv in zip(f.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                lp[uv_t].uv = uv
    trim_obj = _finalize_mesh_obj("Jax_Helmet_EdgeTrim", bm_t, col, [mats["helmet_edge_rubber"]], angle_deg=55.0)
    shell_bvh = common_utils.build_bvh_from_object(shell_obj, evaluated=True)
    _push_outside_bvh_safe(trim_obj, shell_bvh, req_m=0.00025, max_probe=0.020, iters=2)
    _re_sanitize(trim_obj)
    _assign_rigid_head_weight(trim_obj)
    return shell_obj, trim_obj


def build_helmet_nvg_shroud(
    helmet_bvh: BVHTree,
    col: bpy.types.Collection,
    mats: Dict[str, bpy.types.Material],
) -> bpy.types.Object:
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    nu, nv = 12, 10
    z_lo, z_hi = 1.858, 1.918
    front_grid: List[List[Vector]] = []
    back_grid: List[List[Vector]] = []
    for iv in range(nv):
        tv = iv / float(nv - 1)
        z = z_lo + tv * (z_hi - z_lo)
        half_w = _catmull_rom_eval([0.0, 0.32, 0.72, 1.0], [0.021, 0.029, 0.026, 0.019], tv)
        fr: List[Vector] = []
        br: List[Vector] = []
        for iu in range(nu):
            tu = (iu / float(nu - 1)) * 2.0 - 1.0
            th = tu * (half_w / 0.125)
            pb, nrm = _helmet_ray_surface_pt(helmet_bvh, th, z, offset_m=0.00045)
            thick = 0.0046 + 0.0028 * (1.0 - abs(tu) * 0.7) * math.sin(tv * math.pi)
            br.append(pb)
            fr.append(pb + nrm * thick)
        back_grid.append(br)
        front_grid.append(fr)

    vf = [[bm.verts.new(p) for p in r] for r in front_grid]
    vb = [[bm.verts.new(p) for p in r] for r in back_grid]
    for iv in range(nv - 1):
        for iu in range(nu - 1):
            ff = bm.faces.new((vf[iv][iu], vf[iv][iu + 1], vf[iv + 1][iu + 1], vf[iv + 1][iu]))
            fb = bm.faces.new((vb[iv][iu + 1], vb[iv][iu], vb[iv + 1][iu], vb[iv + 1][iu + 1]))
            ff.smooth = fb.smooth = True
            for lp in ff.loops:
                lp[uv_layer].uv = (lp.vert.co.x * 12.0 + 0.5, lp.vert.co.z * 12.0)
            for lp in fb.loops:
                lp[uv_layer].uv = (lp.vert.co.x * 12.0 + 0.5, lp.vert.co.z * 12.0)
    for iu in range(nu - 1):
        bm.faces.new((vb[0][iu], vb[0][iu + 1], vf[0][iu + 1], vf[0][iu]))
        bm.faces.new((vf[nv - 1][iu], vf[nv - 1][iu + 1], vb[nv - 1][iu + 1], vb[nv - 1][iu]))
    for iv in range(nv - 1):
        bm.faces.new((vb[iv][0], vf[iv][0], vf[iv + 1][0], vb[iv + 1][0]))
        bm.faces.new((vf[iv][nu - 1], vb[iv][nu - 1], vb[iv + 1][nu - 1], vf[iv + 1][nu - 1]))

    pc, nc = _helmet_ray_surface_pt(helmet_bvh, 0.0, 1.888, offset_m=0.0082)
    up_v = (Vector((0.0, 0.0, 1.0)) - nc * nc.z).normalized()
    right_v = up_v.cross(nc).normalized()
    rot_m = Matrix((right_v, up_v, nc)).transposed().to_4x4()
    for sx in (-1.0, 1.0):
        _add_beveled_box_into_bmesh(
            bm, uv_layer, Matrix.Translation(pc + right_v * (sx * 0.0135) + nc * 0.0020) @ rot_m,
            (0.0075, 0.036, 0.0075), bevel_offset=0.0010, mat_idx=1,
        )
    for sz, sy, hh in ((1.0, 0.0165, 0.0085), (-1.0, -0.0165, 0.0075)):
        _add_beveled_box_into_bmesh(
            bm, uv_layer, Matrix.Translation(pc + up_v * sy + nc * (0.0024 if sz > 0 else 0.0018)) @ rot_m,
            (0.034, hh, 0.0078), bevel_offset=0.0010, mat_idx=1,
        )
    _add_beveled_box_into_bmesh(
        bm, uv_layer, Matrix.Translation(pc - nc * 0.0012) @ rot_m,
        (0.020, 0.024, 0.0032), bevel_offset=0.0005, mat_idx=0,
    )
    for (th_s, z_s) in ((0.0, 1.911), (-0.145, 1.867), (0.145, 1.867)):
        ps, ns = _helmet_ray_surface_pt(helmet_bvh, th_s, z_s, offset_m=0.0066)
        _build_conformed_lathe_into_bmesh(
            bm, uv_layer,
            [(0.0035, -0.0006), (0.0035, 0.0018), (0.0025, 0.0026), (0.0012, 0.0022)],
            origin=ps, axis=ns, n_seg=10, mat_idx=1, smooth=False,
        )

    obj = _finalize_mesh_obj(
        "Jax_Helmet_NVGShroud", bm, col, [mats["helmet_polymer"], mats["helmet_hardware"]], angle_deg=35.0,
    )
    _push_outside_bvh_safe(obj, helmet_bvh, req_m=0.0003, max_probe=0.025, iters=2)
    _re_sanitize(obj)
    _assign_rigid_head_weight(obj)
    return obj


def build_helmet_arc_rails(
    helmet_bvh: BVHTree,
    col: bpy.types.Collection,
    mats: Dict[str, bpy.types.Material],
) -> bpy.types.Object:
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for side in (1.0, -1.0):
        n_arc = 22
        th0, th1 = 0.72, 2.26
        prof_hz_thick = [
            (-0.0110, 0.0004), (0.0110, 0.0004),
            (0.0110, 0.0044), (0.0088, 0.0060),
            (-0.0088, 0.0060), (-0.0110, 0.0044),
        ]
        rings: List[List[Vector]] = []
        for i in range(n_arc):
            u = i / float(n_arc - 1)
            th = side * (th0 + u * (th1 - th0))
            z_base = _helmet_outer_rim_z(abs(th)) + 0.020 + 0.004 * math.sin(u * math.pi)
            p_base, nrm = _helmet_ray_surface_pt(helmet_bvh, th, z_base, offset_m=0.00035)
            up_v = (Vector((0.0, 0.0, 1.0)) - nrm * nrm.z).normalized()
            ring = [p_base + up_v * hz + nrm * off for (hz, off) in prof_hz_thick]
            if side < 0.0:
                ring = list(reversed(ring))
            rings.append(ring)
        _add_uv_grid_loft(bm, uv_layer, rings, closed_u=True, cap_start=True, cap_end=True, mat_idx=0, uv_scale_u=5.0, uv_scale_v=5.0)

        for k in range(7):
            u = 0.24 + (k / 6.0) * 0.42
            th = side * (th0 + u * (th1 - th0))
            z_base = _helmet_outer_rim_z(abs(th)) + 0.020 + 0.004 * math.sin(u * math.pi)
            p_tooth, nrm = _helmet_ray_surface_pt(helmet_bvh, th, z_base, offset_m=0.0072)
            up_v = (Vector((0.0, 0.0, 1.0)) - nrm * nrm.z).normalized()
            tang = up_v.cross(nrm).normalized()
            _add_beveled_box_into_bmesh(
                bm, uv_layer, Matrix.Translation(p_tooth) @ Matrix((tang, up_v, nrm)).transposed().to_4x4(),
                (0.0062, 0.014, 0.0032), bevel_offset=0.0006, mat_idx=0,
            )

        th_r = side * 2.16
        z_r = _helmet_outer_rim_z(abs(th_r)) + 0.023
        pr, nr = _helmet_ray_surface_pt(helmet_bvh, th_r, z_r, offset_m=0.0068)
        up_r = (Vector((0.0, 0.0, 1.0)) - nr * nr.z).normalized()
        tg_r = up_r.cross(nr).normalized()
        _add_beveled_box_into_bmesh(
            bm, uv_layer, Matrix.Translation(pr) @ Matrix((tg_r, up_r, nr)).transposed().to_4x4(),
            (0.017, 0.025, 0.0052), bevel_offset=0.0010, mat_idx=0,
        )

        for u_b in (0.10, 0.88):
            th_b = side * (th0 + u_b * (th1 - th0))
            z_b = _helmet_outer_rim_z(abs(th_b)) + 0.020 + 0.004 * math.sin(u_b * math.pi)
            pb, nb = _helmet_ray_surface_pt(helmet_bvh, th_b, z_b, offset_m=0.0062)
            _build_conformed_lathe_into_bmesh(
                bm, uv_layer,
                [(0.0033, -0.0004), (0.0033, 0.0016), (0.0022, 0.0023)],
                origin=pb, axis=nb, n_seg=10, mat_idx=1, smooth=False,
            )

    obj = _finalize_mesh_obj(
        "Jax_Helmet_ARCRails", bm, col, [mats["helmet_polymer"], mats["helmet_hardware"]], angle_deg=32.0,
    )
    _push_outside_bvh_safe(obj, helmet_bvh, req_m=0.00025, max_probe=0.025, iters=2)
    _re_sanitize(obj)
    _assign_rigid_head_weight(obj)
    return obj


def build_helmet_velcro_panels(
    helmet_bvh: BVHTree,
    col: bpy.types.Collection,
    mats: Dict[str, bpy.types.Material],
) -> bpy.types.Object:
    """Build flush matte loop Velcro panels matching refs (sides above ARC rails + wide rear band + subtle top crown pad)."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    def _add_patch(th_lo: float, th_hi: float, z_lo: float, z_hi: float, nu: int = 14, nv: int = 6, thick: float = 0.0016):
        fg: List[List[Vector]] = []
        bg: List[List[Vector]] = []
        for iv in range(nv):
            z = z_lo + (iv / float(nv - 1)) * (z_hi - z_lo)
            fr: List[Vector] = []
            br: List[Vector] = []
            for iu in range(nu):
                th = th_lo + (iu / float(nu - 1)) * (th_hi - th_lo)
                pb, nrm = _helmet_ray_surface_pt(helmet_bvh, th, z, offset_m=0.00045)
                br.append(pb)
                fr.append(pb + nrm * thick)
            bg.append(br)
            fg.append(fr)
        vf = [[bm.verts.new(p) for p in r] for r in fg]
        vb = [[bm.verts.new(p) for p in r] for r in bg]
        for iv in range(nv - 1):
            for iu in range(nu - 1):
                ff = bm.faces.new((vf[iv][iu], vf[iv][iu + 1], vf[iv + 1][iu + 1], vf[iv + 1][iu]))
                fb = bm.faces.new((vb[iv][iu + 1], vb[iv][iu], vb[iv + 1][iu], vb[iv + 1][iu + 1]))
                ff.smooth = fb.smooth = True
                for lp in ff.loops:
                    lp[uv_layer].uv = (lp.vert.co.x * 10.0 + lp.vert.co.y * 10.0, lp.vert.co.z * 10.0)
                for lp in fb.loops:
                    lp[uv_layer].uv = (lp.vert.co.x * 10.0 + lp.vert.co.y * 10.0, lp.vert.co.z * 10.0)
        for iu in range(nu - 1):
            bm.faces.new((vb[0][iu], vb[0][iu + 1], vf[0][iu + 1], vf[0][iu]))
            bm.faces.new((vf[nv - 1][iu], vf[nv - 1][iu + 1], vb[nv - 1][iu + 1], vb[nv - 1][iu]))
        for iv in range(nv - 1):
            bm.faces.new((vb[iv][0], vf[iv][0], vf[iv + 1][0], vb[iv + 1][0]))
            bm.faces.new((vf[iv][nu - 1], vb[iv][nu - 1], vb[iv + 1][nu - 1], vf[iv + 1][nu - 1]))

    # Bilateral side rectangular Velcro panels above ARC rails (left_profile.jpg)
    _add_patch(0.95, 1.98, 1.856, 1.894, nu=14, nv=6)
    _add_patch(-1.98, -0.95, 1.856, 1.894, nu=14, nv=6)

    # Wide rear horizontal occipital Velcro band across the back (back.jpg — clean rectangular band, NO T-stem!)
    _add_patch(2.34, 3.94, 1.790, 1.838, nu=24, nv=7, thick=0.0018)

    # Small upper-crown subtle rectangular patch (left_profile.jpg)
    _add_patch(2.86, 3.42, 1.902, 1.928, nu=10, nv=5, thick=0.0014)

    obj = _finalize_mesh_obj("Jax_Helmet_VelcroPanels", bm, col, [mats["velcro_loop"]], angle_deg=38.0)
    _push_outside_bvh_safe(obj, helmet_bvh, req_m=0.0003, max_probe=0.025, iters=2)
    _re_sanitize(obj)
    _assign_rigid_head_weight(obj)
    return obj


def build_earcups_and_harness(
    balaclava_bvh: BVHTree,
    helmet_bvh: BVHTree,
    col: bpy.types.Collection,
    mats: Dict[str, bpy.types.Material],
) -> Tuple[bpy.types.Object, bpy.types.Object]:
    """Build sleek low-profile comms earcups tucked cleanly BELOW the goggle strap + rear nape pad & chinstrap tabs."""
    bm_e = bmesh.new()
    uv_e = bm_e.loops.layers.uv.new("UVMap")

    for side in (1.0, -1.0):
        # Tucked neatly at Z=1.766 m strictly BELOW the elastic goggle strap (Z=1.805..1.835)!
        ear_orig = Vector((side * 0.0978, -0.020, 1.766))
        axis = Vector((side * 0.99, -0.07, -0.06)).normalized()
        _build_conformed_lathe_into_bmesh(
            bm_e, uv_e,
            [(0.022, 0.000), (0.0265, 0.003), (0.027, 0.0085), (0.024, 0.0115), (0.015, 0.0115)],
            origin=ear_orig, axis=axis, n_seg=28, mat_idx=1, uv_scale=4.0,
        )
        _build_conformed_lathe_into_bmesh(
            bm_e, uv_e,
            [(0.024, 0.012), (0.025, 0.017), (0.021, 0.024), (0.015, 0.0265), (0.005, 0.027)],
            origin=ear_orig, axis=axis, n_seg=28, mat_idx=0, uv_scale=4.0,
        )
        # Mounting bracket arm sweeping rear-up neatly into helmet ARC rail anchor
        p_cup = ear_orig + axis * 0.021 + Vector((0.0, 0.012, 0.018))
        p_rail, _nr = _helmet_ray_surface_pt(helmet_bvh, side * 2.02, 1.808, offset_m=0.0068)
        p_mid = p_cup.lerp(p_rail, 0.55) + Vector((side * 0.008, 0.006, 0.0))
        for pa, pb in ((p_cup, p_mid), (p_mid, p_rail)):
            dv = pb - pa
            qm = dv.normalized().to_track_quat("Y", "Z").to_matrix().to_4x4()
            _add_beveled_box_into_bmesh(bm_e, uv_e, Matrix.Translation((pa + pb) * 0.5) @ qm, (0.0038, dv.length + 0.003, 0.0058), bevel_offset=0.0007, mat_idx=0)

    ear_obj = _finalize_mesh_obj(
        "Jax_Helmet_Earcups", bm_e, col, [mats["helmet_polymer"], mats["foam_seal"]], angle_deg=42.0,
    )
    _assign_rigid_head_weight(ear_obj)

    bm_h = bmesh.new()
    uv_h = bm_h.loops.layers.uv.new("UVMap")
    n_pts = 18
    nape_pts: List[Vector] = []
    nape_nrms: List[Vector] = []
    for i in range(n_pts):
        u = i / float(n_pts - 1)
        th = 2.22 + u * (math.pi * 2.0 - 4.44)
        st, ct = math.sin(th), -math.cos(th)
        z = 1.724 + 0.008 * (1.0 - math.sin(u * math.pi))
        orig = Vector((st * 0.16, -0.025 + ct * 0.16, z))
        rad = Vector((st, ct, 0.0)).normalized()
        hit, _n, _i, _d = balaclava_bvh.ray_cast(orig, -rad, 0.14)
        p = (hit + rad * 0.0056) if hit is not None else Vector((st * 0.090, -0.025 + ct * 0.097, z))
        nape_pts.append(p)
        nape_nrms.append(rad)
    hw, ht = 0.012, 0.0034
    rings: List[List[Vector]] = []
    for i, (p, n) in enumerate(zip(nape_pts, nape_nrms)):
        t = (nape_pts[min(n_pts - 1, i + 1)] - nape_pts[max(0, i - 1)]).normalized()
        up_v = t.cross(n).normalized()
        if up_v.z < 0:
            up_v = -up_v
        rings.append([p + up_v * a + n * b for (a, b) in [(-hw, -ht), (hw, -ht), (hw, ht), (-hw, ht)]])
    _add_uv_grid_loft(bm_h, uv_h, rings, closed_u=True, cap_start=True, cap_end=True, mat_idx=0, uv_scale_u=5.0, uv_scale_v=5.0)

    # Chinstrap webbing tabs hugging jaw curve cleanly from ear arch forward under mask cheek
    for side in (1.0, -1.0):
        tab_pts = [
            Vector((side * 0.091, -0.038, 1.762)),
            Vector((side * 0.090, -0.056, 1.736)),
            Vector((side * 0.084, -0.072, 1.708)),
            Vector((side * 0.075, -0.088, 1.682)),
        ]
        tab_rings: List[List[Vector]] = []
        for i, pt in enumerate(tab_pts):
            loc, nrm, _i, _d = balaclava_bvh.find_nearest(pt, 0.04)
            p_adj = (loc + nrm.normalized() * 0.0052) if loc is not None else pt
            nn = nrm.normalized() if nrm is not None else Vector((side, -0.2, 0.0)).normalized()
            t = (tab_pts[min(3, i + 1)] - tab_pts[max(0, i - 1)]).normalized()
            w_dir = t.cross(nn).normalized()
            tab_rings.append([
                p_adj + w_dir * a + nn * b
                for (a, b) in [(-0.0078, -0.0018), (0.0078, -0.0018), (0.0078, 0.0018), (-0.0078, 0.0018)]
            ])
        _add_uv_grid_loft(bm_h, uv_h, tab_rings, closed_u=True, cap_start=True, cap_end=True, mat_idx=0, uv_scale_u=5.0, uv_scale_v=5.0)

    har_obj = _finalize_mesh_obj("Jax_Helmet_Harness", bm_h, col, [mats["webbing_strap"]], angle_deg=45.0)
    _assign_rigid_head_weight(har_obj)
    return ear_obj, har_obj


# ---------------------------------------------------------------------------
# 6. Smoked Ballistic Tactical Goggles + Taut Helmet-Hugging Strap
# ---------------------------------------------------------------------------

def _goggle_wrap_pt(theta: float, z: float, dr: float = 0.0) -> Tuple[Vector, Vector]:
    st, ct = math.sin(theta), math.cos(theta)
    rx = 0.0975
    ry = 0.0920
    cy = -0.0725
    tilt_y = -0.055 * (z - 1.805)
    x = rx * st
    y = cy - ry * ct + tilt_y
    n = Vector((st / rx, -ct / ry, 0.0)).normalized()
    return Vector((x, y, z)) + n * dr, n


def _goggle_top_z(th_abs: float) -> float:
    return _catmull_rom_eval([0.0, 0.28, 0.62, 0.94, 1.15], [1.835, 1.835, 1.831, 1.823, 1.816], th_abs)


def _goggle_bot_z(th_abs: float) -> float:
    # Smooth gentle inverted-U nose bridge arch (wider smooth curve prevents TPU frame pinching!)
    return _catmull_rom_eval(
        [0.0, 0.14, 0.30, 0.56, 0.88, 1.15],
        [1.800, 1.796, 1.781, 1.774, 1.779, 1.789],
        th_abs,
    )


def build_goggles(
    balaclava_bvh: BVHTree,
    helmet_bvh: BVHTree,
    earcups_bvh: BVHTree,
    col: bpy.types.Collection,
    mats: Dict[str, bpy.types.Material],
) -> Tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object]:
    """Build untwisted thick TPU goggle frame + foam seal, dark smoked polycarbonate shield lens, and taut strap."""
    th_max = 1.05
    nu = 44

    # Construct smooth closed perimeter with EXPLICIT outward unit edge normals (ZERO pinching/twisting at nose!)
    perim_pts: List[Tuple[float, float, Vector]] = []
    # Top edge (L->R, outward = +Z)
    for i in range(nu):
        u = i / float(nu - 1)
        th = -th_max + u * (2.0 * th_max)
        perim_pts.append((th, _goggle_top_z(abs(th)), Vector((0.0, 0.0, 1.0))))
    # Right side (top->bottom, outward = tangent-perp)
    for k in range(1, 5):
        f = k / 5.0
        zt, zb = _goggle_top_z(th_max), _goggle_bot_z(th_max)
        ang = math.pi * 0.5 - f * math.pi
        perim_pts.append((th_max + 0.025 * math.sin(f * math.pi), zt * (1.0 - f) + zb * f, Vector((math.cos(ang), 0.0, math.sin(ang)))))
    # Bottom edge (R->L, outward = analytic smoothed -Z tilted smoothly across nose slope!)
    for i in range(nu - 1, -1, -1):
        u = i / float(nu - 1)
        th = -th_max + u * (2.0 * th_max)
        dz_dth = (_goggle_bot_z(abs(th + 0.015)) - _goggle_bot_z(abs(th - 0.015))) / 0.030
        out_v = Vector((-dz_dth * 0.055, 0.0, -1.0)).normalized()
        perim_pts.append((th, _goggle_bot_z(abs(th)), out_v))
    # Left side (bottom->top)
    for k in range(1, 5):
        f = k / 5.0
        zt, zb = _goggle_top_z(th_max), _goggle_bot_z(th_max)
        ang = -math.pi * 0.5 - f * math.pi
        perim_pts.append((-th_max - 0.025 * math.sin(f * math.pi), zb * (1.0 - f) + zt * f, Vector((math.cos(ang), 0.0, math.sin(ang)))))

    np_loop = len(perim_pts)
    frame_rings: List[List[Vector]] = []
    foam_rings: List[List[Vector]] = []
    for i in range(np_loop):
        th, z, out_raw = perim_pts[i]
        p, nrm = _goggle_wrap_pt(th, z, dr=0.0)
        # Project analytic outward direction orthogonal to lens surface normal nrm
        out_edge = (out_raw - nrm * out_raw.dot(nrm))
        if out_edge.length < 1e-4:
            out_edge = Vector((0.0, 0.0, 1.0)) if z > 1.805 else Vector((0.0, 0.0, -1.0))
        out_edge.normalize()
        # Slightly slimmer profile at inner nose arch so TPU stays crisp & sleek
        nose_narrow = 1.0 - 0.35 * math.exp(-((th / 0.22) ** 2.0)) * (1.0 if z < 1.810 else 0.0)
        h_out = 0.0088 * nose_narrow
        prof_f = [
            (-0.0010, 0.0038), (h_out, 0.0050),
            (h_out + 0.0014, 0.0018), (h_out + 0.0010, -0.0102),
            (-0.0004, -0.0110), (-0.0014, -0.0030),
        ]
        frame_rings.append([p + out_edge * a + nrm * b for (a, b) in prof_f])

        p_rear = p - nrm * 0.0114
        loc_b, _nb, _i, _d = balaclava_bvh.find_nearest(p_rear - nrm * 0.014, 0.055)
        depth_back = 0.013
        if loc_b is not None:
            depth_back = _clamp((p_rear - loc_b).dot(nrm) - 0.0020, 0.005, 0.026)
        prof_s = [
            (0.0003, 0.0000), (h_out - 0.0005, 0.0000),
            (h_out - 0.0012, -depth_back), (0.0008, -depth_back),
        ]
        foam_rings.append([p_rear + out_edge * a + nrm * b for (a, b) in prof_s])

    bm_f = bmesh.new()
    uv_f = bm_f.loops.layers.uv.new("UVMap")
    for rings_src, mat_idx in ((frame_rings, 0), (foam_rings, 1)):
        m_p = len(rings_src[0])
        vv = [[bm_f.verts.new(p) for p in r] for r in rings_src]
        for i in range(np_loop):
            ni = (i + 1) % np_loop
            u0, u1 = (i / float(np_loop)) * 4.0, ((i + 1) / float(np_loop)) * 4.0
            for k in range(m_p):
                nk = (k + 1) % m_p
                v0, v1 = k / float(m_p), (k + 1) / float(m_p)
                f = bm_f.faces.new((vv[i][k], vv[ni][k], vv[ni][nk], vv[i][nk]))
                f.material_index = mat_idx
                f.smooth = True
                for lp, uv in zip(f.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                    lp[uv_f].uv = uv

    # Molded top/bottom bezel ventilation ribs
    for k in range(7):
        th_v = -0.78 + (k / 6.0) * 1.56
        pt_t, n_t = _goggle_wrap_pt(th_v, _goggle_top_z(abs(th_v)) + 0.0046, dr=-0.003)
        rot_t = Matrix((Vector((n_t.y, -n_t.x, 0.0)).normalized(), Vector((0.0, 0.0, 1.0)), n_t)).transposed().to_4x4()
        _add_beveled_box_into_bmesh(bm_f, uv_f, Matrix.Translation(pt_t) @ rot_t, (0.0085, 0.0038, 0.0062), bevel_offset=0.0005, mat_idx=0)
    for k in (-0.75, -0.52, 0.52, 0.75):
        pt_b, n_b = _goggle_wrap_pt(k, _goggle_bot_z(abs(k)) - 0.0044, dr=-0.003)
        rot_b = Matrix((Vector((n_b.y, -n_b.x, 0.0)).normalized(), Vector((0.0, 0.0, 1.0)), n_b)).transposed().to_4x4()
        _add_beveled_box_into_bmesh(bm_f, uv_f, Matrix.Translation(pt_b) @ rot_b, (0.0085, 0.0038, 0.0062), bevel_offset=0.0005, mat_idx=0)

    # Side strap outrigger buckle arms (tucked sleekly against temples so strap hugs helmet w/ zero wings!)
    for side in (1.0, -1.0):
        po, no = _goggle_wrap_pt(side * th_max, 1.813, dr=0.0005)
        up_o = Vector((0.0, 0.0, 1.0))
        tg_o = up_o.cross(no).normalized()
        _add_beveled_box_into_bmesh(
            bm_f, uv_f,
            Matrix.Translation(po + Vector((side * 0.0045, 0.008, 0.0))) @ Matrix((tg_o, up_o, no)).transposed().to_4x4(),
            (0.018, 0.030, 0.0078), bevel_offset=0.0012, mat_idx=0,
        )

    frame_obj = _finalize_mesh_obj(
        "Jax_Goggles_Frame", bm_f, col, [mats["goggle_tpu"], mats["foam_seal"]], angle_deg=38.0,
    )
    _assign_rigid_head_weight(frame_obj)

    # --- B. Dark Smoked Polycarbonate Ballistic Shield Lens ---
    l_nu, l_nv = 52, 16
    l_th = th_max - 0.016
    fg_l: List[List[Vector]] = []
    bg_l: List[List[Vector]] = []
    for iv in range(l_nv):
        tv = iv / float(l_nv - 1)
        fr: List[Vector] = []
        br: List[Vector] = []
        for iu in range(l_nu):
            tu = iu / float(l_nu - 1)
            th = -l_th + tu * (2.0 * l_th)
            zt = _goggle_top_z(abs(th)) - 0.0008
            zb = _goggle_bot_z(abs(th)) + 0.0008
            z = zb + tv * (zt - zb)
            bow = 0.0022 * math.sin(tv * math.pi)
            po, _ = _goggle_wrap_pt(th, z, dr=0.0034 + bow)
            pi, _ = _goggle_wrap_pt(th, z, dr=0.0014 + bow)
            fr.append(po)
            br.append(pi)
        fg_l.append(fr)
        bg_l.append(br)

    bm_l = bmesh.new()
    uv_l = bm_l.loops.layers.uv.new("UVMap")
    vf = [[bm_l.verts.new(p) for p in r] for r in fg_l]
    vb = [[bm_l.verts.new(p) for p in r] for r in bg_l]
    for iv in range(l_nv - 1):
        for iu in range(l_nu - 1):
            u0, u1 = iu / float(l_nu - 1), (iu + 1) / float(l_nu - 1)
            v0, v1 = iv / float(l_nv - 1), (iv + 1) / float(l_nv - 1)
            ff = bm_l.faces.new((vf[iv][iu], vf[iv][iu + 1], vf[iv + 1][iu + 1], vf[iv + 1][iu]))
            fb = bm_l.faces.new((vb[iv][iu + 1], vb[iv][iu], vb[iv + 1][iu], vb[iv + 1][iu + 1]))
            ff.smooth = fb.smooth = True
            for lp, uv in zip(ff.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                lp[uv_l].uv = uv
            for lp, uv in zip(fb.loops, [(u1, v0), (u0, v0), (u0, v1), (u1, v1)]):
                lp[uv_l].uv = uv
    for iu in range(l_nu - 1):
        bm_l.faces.new((vb[0][iu], vb[0][iu + 1], vf[0][iu + 1], vf[0][iu]))
        bm_l.faces.new((vf[l_nv - 1][iu], vf[l_nv - 1][iu + 1], vb[l_nv - 1][iu + 1], vb[l_nv - 1][iu]))
    for iv in range(l_nv - 1):
        bm_l.faces.new((vb[iv][0], vf[iv][0], vf[iv + 1][0], vb[iv + 1][0]))
        bm_l.faces.new((vf[iv][l_nu - 1], vb[iv][l_nu - 1], vb[iv + 1][l_nu - 1], vf[iv + 1][l_nu - 1]))

    lens_obj = _finalize_mesh_obj("Jax_Goggles_Lens", bm_l, col, [mats["goggle_lens"]], angle_deg=65.0)
    _assign_rigid_head_weight(lens_obj)

    # --- C. Taut Helmet-Hugging Elastic Goggle Strap (NO earcup target, NO winged stand-off!) ---
    arc_obj = bpy.data.objects.get("Jax_Helmet_ARCRails")
    vel_obj = bpy.data.objects.get("Jax_Helmet_VelcroPanels")
    strap_targets = [o for o in (bpy.data.objects.get("Jax_Helmet_Shell"), arc_obj, vel_obj) if o is not None]
    strap_bvh = common_utils.build_bvh_from_objects(strap_targets, evaluated=True)

    n_s = 72
    s_nrms: List[Vector] = []
    s_rad: List[float] = []
    s_zs: List[float] = []
    th_start = 1.05
    th_end = math.pi * 2.0 - 1.05
    for i in range(n_s):
        u = i / float(n_s - 1)
        th = th_start + u * (th_end - th_start)
        side_dist = abs(math.sin(u * math.pi))
        z = 1.816 - 0.015 * side_dist
        st, ct = math.sin(th), -math.cos(th)
        rad = Vector((st, ct, 0.0)).normalized()
        orig = Vector((0.0, -0.028, z)) + rad * 0.25
        hit, _n, _i, dist = strap_bvh.ray_cast(orig, -rad, 0.24)
        r_hit = (0.25 - dist) if (hit is not None and dist is not None) else 0.112
        # Sample strictly upper side of strap (never dive down onto earcups!)
        h_up, _nu, _iu, d_up = strap_bvh.ray_cast(Vector((0.0, -0.028, z + 0.008)) + rad * 0.25, -rad, 0.24)
        if h_up is not None and d_up is not None:
            r_hit = max(r_hit, 0.25 - d_up)
        s_rad.append(r_hit)
        s_nrms.append(rad)
        s_zs.append(z)

    sm_r_s = _gauss_smooth_periodic(s_rad, sigma=0.75)
    final_pts: List[Vector] = []
    for i in range(n_s):
        r_use = max(s_rad[i], sm_r_s[i]) + 0.0020
        final_pts.append(Vector((0.0, -0.028, s_zs[i])) + s_nrms[i] * r_use)
    pl_end, _ = _goggle_wrap_pt(th_max, 1.813, dr=0.0005)
    pr_end, _ = _goggle_wrap_pt(-th_max, 1.813, dr=0.0005)
    final_pts[0] = pl_end + Vector((0.0045, 0.016, 0.0))
    final_pts[-1] = pr_end + Vector((-0.0045, 0.016, 0.0))
    for k in range(1, 4):
        f = k / 4.0
        final_pts[k] = final_pts[0].lerp(final_pts[k], f)
        final_pts[-1 - k] = final_pts[-1].lerp(final_pts[-1 - k], f)

    hw_s, ht_s = 0.0135, 0.0018
    st_rings: List[List[Vector]] = []
    for i, (p, n) in enumerate(zip(final_pts, s_nrms)):
        t = (final_pts[min(n_s - 1, i + 1)] - final_pts[max(0, i - 1)]).normalized()
        up_v = t.cross(n).normalized()
        if up_v.z < 0:
            up_v = -up_v
        prof = [
            (-hw_s + 0.0008, -ht_s), (hw_s - 0.0008, -ht_s),
            (hw_s, -ht_s + 0.0007), (hw_s, ht_s - 0.0007),
            (hw_s - 0.0008, ht_s), (-hw_s + 0.0008, ht_s),
            (-hw_s, ht_s - 0.0007), (-hw_s, -ht_s + 0.0007),
        ]
        st_rings.append([p + up_v * a + n * b for (a, b) in prof])

    bm_s = bmesh.new()
    uv_s = bm_s.loops.layers.uv.new("UVMap")
    _add_uv_grid_loft(bm_s, uv_s, st_rings, closed_u=True, cap_start=True, cap_end=True, mat_idx=0, uv_scale_u=3.5, uv_scale_v=3.5)
    strap_obj = _finalize_mesh_obj("Jax_Goggles_Strap", bm_s, col, [mats["webbing_strap"]], angle_deg=45.0)
    _assign_rigid_head_weight(strap_obj)
    del earcups_bvh, helmet_bvh
    return frame_obj, lens_obj, strap_obj


# ---------------------------------------------------------------------------
# 7. Snug Full-Face Rubber Gas Mask + Point-Conformed Emitter + ASYMMETRIC Canister
# ---------------------------------------------------------------------------

def _gasmask_outer_pt(u: float, v: float) -> Vector:
    """Sculpted elastomeric facepiece hugging balaclava cheeks/jaw tightly with nose tucked into goggle arch."""
    au = abs(u)
    th = u * 1.15
    st, ct = math.sin(th), math.cos(th)

    # Nose bridge tucked smoothly INTO goggle bottom notch (zero beak gap!)
    z_top = _catmull_rom_eval([0.0, 0.20, 0.50, 0.85, 1.0], [1.792, 1.776, 1.764, 1.760, 1.755], au)
    z_bot = _catmull_rom_eval([0.0, 0.25, 0.58, 0.85, 1.0], [1.652, 1.655, 1.665, 1.680, 1.692], au)
    z = z_bot + v * (z_top - z_bot)

    rx = 0.0865 + 0.002 * (1.0 - v)
    ry = 0.0940
    cy = -0.070
    x_base = rx * st
    y_base = cy - ry * ct

    # Broad compact respirator snout dome (muscular EOD-9 seal!)
    muzzle_u = math.exp(-((au / 0.54) ** 2.4))
    muzzle_v = math.sin(math.pow(_clamp(v, 0.0, 1.0), 0.90) * math.pi)
    muzzle_fwd = 0.036 * muzzle_u * (0.35 + 0.65 * muzzle_v)

    # Soft tucked nose ridge sitting smoothly inside goggle notch (zero protruding peak!)
    nose_ridge = 0.006 * math.exp(-((au / 0.16) ** 2.0)) * _smoothstep(0.50, 0.90, v) * (1.0 - 0.65 * _smoothstep(0.86, 1.0, v))

    # Cheek mounting pad flares for Left canister & Right blank cap
    boss_u = math.exp(-(((au - 0.54) / 0.24) ** 2.0))
    boss_v = math.exp(-(((v - 0.44) / 0.34) ** 2.0))
    boss_push = 0.015 * boss_u * boss_v

    # Tuck chin lip and rear cheek wings tightly onto balaclava jaw/cheeks!
    chin_tuck = 0.030 * (1.0 - _smoothstep(0.0, 0.28, v)) * math.exp(-((au / 0.72) ** 2.0))
    wing_tuck = 0.020 * _smoothstep(0.65, 1.0, au)

    out_dir = Vector((st, -ct, 0.0)).normalized()
    p = Vector((x_base, y_base, z)) + out_dir * (muzzle_fwd + nose_ridge + boss_push - wing_tuck)
    p.y += chin_tuck * 0.70
    return p


def build_gasmask(
    base_bvh: BVHTree,
    balaclava_bvh: BVHTree,
    goggles_frame_bvh: BVHTree,
    goggles_lens_bvh: BVHTree,
    col: bpy.types.Collection,
    mats: Dict[str, bpy.types.Material],
) -> Tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object, bpy.types.Object]:
    # Pre-conform rear-hugging mask grid smoothly BEFORE building outer/inner walls (zero stair-steps!)
    nu, nv = 48, 26
    wall = 0.0048
    base_grid: List[List[Vector]] = []
    nrm_grid: List[List[Vector]] = []
    for iv in range(nv):
        v = iv / float(nv - 1)
        row_p: List[Vector] = []
        row_n: List[Vector] = []
        for iu in range(nu):
            u = (iu / float(nu - 1)) * 2.0 - 1.0
            po = _gasmask_outer_pt(u, v)
            out_n = Vector((po.x, po.y + 0.070, (po.z - 1.720) * 0.45)).normalized()
            # Ensure back/inner surface clears both base_bvh (+0.0068 m) and balaclava_bvh (+0.0014 m) smoothly
            for tgt, min_req in ((base_bvh, 0.0072), (balaclava_bvh, 0.0020)):
                hit_b, nb, _i, _d = tgt.find_nearest(po - out_n * wall, 0.035)
                if hit_b is not None and nb is not None:
                    sd = ((po - out_n * wall) - hit_b).dot(out_n)
                    if sd < min_req:
                        po = po + out_n * (min_req - sd)
            row_p.append(po)
            row_n.append(out_n)
        base_grid.append(row_p)
        nrm_grid.append(row_n)

    # 4 smooth 2D grid Laplacian passes on cheek wings & perimeter border -> buttery smooth continuous elastomeric rim!
    for _ in range(4):
        new_g = [[p.copy() for p in r] for r in base_grid]
        for iv in range(nv):
            v = iv / float(nv - 1)
            for iu in range(nu):
                u = (iu / float(nu - 1)) * 2.0 - 1.0
                # Stronger smoothing along cheek wings & border, lighter on central muzzle dome
                blend = 0.55 if (abs(u) > 0.58 or iv in (0, 1, nv - 2, nv - 1) or iu in (0, 1, nu - 2, nu - 1)) else 0.18
                acc = Vector()
                cnt = 0
                for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ni, nj = iv + di, iu + dj
                    if 0 <= ni < nv and 0 <= nj < nu:
                        acc += base_grid[ni][nj]
                        cnt += 1
                if cnt > 0:
                    new_g[iv][iu] = base_grid[iv][iu].lerp(acc / float(cnt), blend)
        base_grid = new_g

    fg: List[List[Vector]] = []
    bg: List[List[Vector]] = []
    for iv in range(nv):
        v = iv / float(nv - 1)
        fr: List[Vector] = []
        br: List[Vector] = []
        for iu in range(nu):
            u = (iu / float(nu - 1)) * 2.0 - 1.0
            po = base_grid[iv][iu]
            out_n = nrm_grid[iv][iu]
            edge_dist = min(abs(u + 1.0), abs(1.0 - u), v, 1.0 - v)
            # Continuous soft rounded elastomeric flange tapering down flush at perimeter edge!
            flange = 0.0028 * math.sin(_clamp(edge_dist / 0.16, 0.0, 1.0) * math.pi)
            taper = _smoothstep(0.0, 0.06, edge_dist)
            w_local = 0.0018 + (wall - 0.0018) * taper
            rib_u = math.exp(-(((abs(u) - 0.34) / 0.045) ** 2.0)) * _smoothstep(0.18, 0.35, v) * (1.0 - _smoothstep(0.75, 0.92, v))
            fr.append(po + out_n * (flange + rib_u * 0.0020))
            br.append(po - out_n * w_local)
        fg.append(fr)
        bg.append(br)

    bm_m = bmesh.new()
    uv_m = bm_m.loops.layers.uv.new("UVMap")
    vf = [[bm_m.verts.new(p) for p in r] for r in fg]
    vb = [[bm_m.verts.new(p) for p in r] for r in bg]
    for iv in range(nv - 1):
        for iu in range(nu - 1):
            u0, u1 = iu / float(nu - 1) * 2.0, (iu + 1) / float(nu - 1) * 2.0
            v0, v1 = iv / float(nv - 1) * 1.5, (iv + 1) / float(nv - 1) * 1.5
            ff = bm_m.faces.new((vf[iv][iu], vf[iv][iu + 1], vf[iv + 1][iu + 1], vf[iv + 1][iu]))
            fb = bm_m.faces.new((vb[iv][iu + 1], vb[iv][iu], vb[iv + 1][iu], vb[iv + 1][iu + 1]))
            ff.smooth = fb.smooth = True
            for lp, uv in zip(ff.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                lp[uv_m].uv = uv
            for lp, uv in zip(fb.loops, [(u1, v0), (u0, v0), (u0, v1), (u1, v1)]):
                lp[uv_m].uv = uv
    for iu in range(nu - 1):
        f1 = bm_m.faces.new((vb[0][iu], vb[0][iu + 1], vf[0][iu + 1], vf[0][iu]))
        f2 = bm_m.faces.new((vf[nv - 1][iu], vf[nv - 1][iu + 1], vb[nv - 1][iu + 1], vb[nv - 1][iu]))
        f1.smooth = f2.smooth = True
    for iv in range(nv - 1):
        f3 = bm_m.faces.new((vb[iv][0], vf[iv][0], vf[iv + 1][0], vb[iv + 1][0]))
        f4 = bm_m.faces.new((vf[iv][nu - 1], vb[iv][nu - 1], vb[iv + 1][nu - 1], vf[iv + 1][nu - 1]))
        f3.smooth = f4.smooth = True

    mask_obj = _finalize_mesh_obj("Jax_GasMask_Facepiece", bm_m, col, [mats["gasmask_rubber"]], angle_deg=60.0)
    _assign_rigid_head_weight(mask_obj)
    del goggles_frame_bvh, goggles_lens_bvh

    mask_bvh = common_utils.build_bvh_from_object(mask_obj, evaluated=True)

    # --- B. Central Voice Emitter (REAR SKIRT CONFORMED POINT-BY-POINT TO MASK BVH -> ZERO daylight sliver!) ---
    bm_v = bmesh.new()
    uv_v = bm_v.loops.layers.uv.new("UVMap")
    em_axis = Vector((0.0, -0.978, -0.208)).normalized()
    hit_em, _ne, _i, _d = mask_bvh.ray_cast(Vector((0.0, -0.32, 1.716)), -em_axis, 0.25)
    em_orig = (hit_em + em_axis * 0.0004) if hit_em is not None else Vector((0.0, -0.198, 1.716))
    _build_conformed_lathe_into_bmesh(
        bm_v, uv_v,
        [
            (0.0325, 0.000), (0.0365, 0.003), (0.0372, 0.0085), (0.0352, 0.0115),
            (0.0366, 0.0148), (0.0358, 0.020), (0.0332, 0.0225),
            (0.0272, 0.0225), (0.0265, 0.0120), (0.002, 0.0120),
        ],
        origin=em_orig, axis=em_axis, n_seg=44, mat_idx=0, uv_scale=4.0,
        conform_bvh=mask_bvh, conform_offset=0.0012, conform_depth=0.008,
    )
    _build_conformed_lathe_into_bmesh(
        bm_v, uv_v,
        [(0.0258, 0.0126), (0.0258, 0.0140), (0.004, 0.0140)],
        origin=em_orig, axis=em_axis, n_seg=32, mat_idx=1, smooth=False,
    )
    up_e = (Vector((0.0, 0.0, 1.0)) - em_axis * em_axis.z).normalized()
    right_e = up_e.cross(em_axis).normalized()
    rot_e = Matrix((right_e, up_e, em_axis)).transposed().to_4x4()
    r_inner = 0.0266
    for ix in range(-4, 5):
        ox = ix * 0.0056
        if abs(ox) >= r_inner - 0.002:
            continue
        bar_h = 2.0 * math.sqrt(max(0.0, r_inner * r_inner - ox * ox)) - 0.0012
        pos_b = em_orig + right_e * ox + em_axis * 0.0180
        _add_beveled_box_into_bmesh(bm_v, uv_v, Matrix.Translation(pos_b) @ rot_e, (0.0026, bar_h, 0.0068), bevel_offset=0.0005, mat_idx=0)
    for k in range(16):
        ang = (2.0 * math.pi * k) / 16.0
        d_rad = right_e * math.cos(ang) + up_e * math.sin(ang)
        p_rib = em_orig + d_rad * 0.0363 + em_axis * 0.0168
        t_rad = em_axis.cross(d_rad).normalized()
        _add_beveled_box_into_bmesh(bm_v, uv_v, Matrix.Translation(p_rib) @ Matrix((t_rad, em_axis, d_rad)).transposed().to_4x4(), (0.0032, 0.0082, 0.0028), bevel_offset=0.0004, mat_idx=0)

    # Lower chin exhaust port (conformed seat to mask!)
    ch_axis = Vector((0.0, -0.72, -0.69)).normalized()
    hit_ch, _nc, _i, _d = mask_bvh.ray_cast(Vector((0.0, -0.24, 1.638)) - ch_axis * 0.05, -ch_axis, 0.25)
    ch_orig = (hit_ch + ch_axis * 0.0004) if hit_ch is not None else Vector((0.0, -0.178, 1.668))
    _build_conformed_lathe_into_bmesh(
        bm_v, uv_v,
        [(0.0155, 0.000), (0.0175, 0.0045), (0.0165, 0.011), (0.0125, 0.014), (0.004, 0.014)],
        origin=ch_orig, axis=ch_axis, n_seg=24, mat_idx=0, uv_scale=4.0,
        conform_bvh=mask_bvh, conform_offset=0.00035, conform_depth=0.006,
    )

    emitter_obj = _finalize_mesh_obj(
        "Jax_GasMask_VoiceEmitter", bm_v, col, [mats["gasmask_rubber"], mats["gasmask_metal"]], angle_deg=32.0,
    )
    _push_outside_bvh_safe(emitter_obj, mask_bvh, req_m=0.00025, max_probe=0.025, iters=2)
    _re_sanitize(emitter_obj)
    _assign_rigid_head_weight(emitter_obj)

    # --- C. STRICT ASYMMETRY — Character LEFT (+X) Cheek: ONE Chunky Ribbed Filter Canister ---
    can_axis = Vector((0.72, -0.67, -0.18)).normalized()
    probe_l = Vector((0.062, -0.142, 1.714)) + can_axis * 0.16
    hit_l, _nl, _i, _d = mask_bvh.ray_cast(probe_l, -can_axis, 0.24)
    can_orig = (hit_l + can_axis * 0.00045) if hit_l is not None else Vector((0.060, -0.144, 1.714))
    can_prof = [
        (0.0230, 0.000),
        (0.0258, 0.004), (0.0258, 0.009), (0.0238, 0.012),
        (0.0280, 0.0155), (0.0395, 0.021), (0.0415, 0.024),
        (0.0432, 0.027), (0.0432, 0.030), (0.0405, 0.0325),
        (0.0432, 0.035), (0.0432, 0.038), (0.0405, 0.0405),
        (0.0432, 0.043), (0.0432, 0.046), (0.0405, 0.0485),
        (0.0432, 0.051), (0.0432, 0.054), (0.0405, 0.0565),
        (0.0430, 0.059), (0.0418, 0.0635), (0.0385, 0.0665),
        (0.0315, 0.0665), (0.0305, 0.0605),
        (0.0220, 0.0605), (0.0210, 0.0630), (0.0145, 0.0630), (0.004, 0.0630),
    ]
    bm_c = bmesh.new()
    uv_c = bm_c.loops.layers.uv.new("UVMap")
    _build_conformed_lathe_into_bmesh(
        bm_c, uv_c, can_prof, origin=can_orig, axis=can_axis, n_seg=48, mat_idx=0, uv_scale=3.8,
        conform_bvh=mask_bvh, conform_offset=0.0016, conform_depth=0.009,
    )
    up_c = (Vector((0.0, 0.0, 1.0)) - can_axis * can_axis.z).normalized()
    rg_c = up_c.cross(can_axis).normalized()
    for k in range(6):
        ang = (2.0 * math.pi * k) / 6.0
        dr = rg_c * math.cos(ang) + up_c * math.sin(ang)
        tr = can_axis.cross(dr).normalized()
        p_sp = can_orig + can_axis * 0.0620 + dr * 0.0225
        _add_beveled_box_into_bmesh(bm_c, uv_c, Matrix.Translation(p_sp) @ Matrix((dr, tr, can_axis)).transposed().to_4x4(), (0.016, 0.0038, 0.0032), bevel_offset=0.0005, mat_idx=1)

    can_obj = _finalize_mesh_obj(
        "Jax_GasMask_FilterCanister_L", bm_c, col, [mats["gasmask_rubber"], mats["gasmask_metal"]], angle_deg=36.0,
    )
    _assign_rigid_head_weight(can_obj)
    if min((can_obj.matrix_world @ v.co).x for v in can_obj.data.vertices) <= 0.0:
        raise RuntimeError("Filter canister crossed X=0!")

    # --- D. STRICT ASYMMETRY — Character RIGHT (-X) Cheek: Flush Circular Blank Valve/Port Cap ONLY ---
    cap_axis = Vector((-0.72, -0.67, -0.18)).normalized()
    probe_r = Vector((-0.062, -0.142, 1.714)) + cap_axis * 0.16
    hit_r, _nr, _i, _d = mask_bvh.ray_cast(probe_r, -cap_axis, 0.24)
    cap_orig = (hit_r + cap_axis * 0.00045) if hit_r is not None else Vector((-0.060, -0.144, 1.714))
    bm_r = bmesh.new()
    uv_r = bm_r.loops.layers.uv.new("UVMap")
    _build_conformed_lathe_into_bmesh(
        bm_r, uv_r,
        [(0.0235, 0.000), (0.0248, 0.003), (0.0242, 0.0085), (0.0212, 0.0110), (0.0155, 0.0110), (0.0145, 0.0088), (0.0040, 0.0088)],
        origin=cap_orig, axis=cap_axis, n_seg=36, mat_idx=0, uv_scale=4.0,
        conform_bvh=mask_bvh, conform_offset=0.0016, conform_depth=0.006,
    )
    _build_conformed_lathe_into_bmesh(
        bm_r, uv_r, [(0.0125, 0.0092), (0.0125, 0.0108), (0.004, 0.0108)],
        origin=cap_orig, axis=cap_axis, n_seg=24, mat_idx=1, smooth=False,
    )
    cap_obj = _finalize_mesh_obj(
        "Jax_GasMask_PortCap_R", bm_r, col, [mats["gasmask_rubber"], mats["gasmask_metal"]], angle_deg=35.0,
    )
    _assign_rigid_head_weight(cap_obj)
    if max((cap_obj.matrix_world @ v.co).x for v in cap_obj.data.vertices) >= 0.0:
        raise RuntimeError("Right port cap crossed X=0!")

    return mask_obj, emitter_obj, can_obj, cap_obj


# ---------------------------------------------------------------------------
# 8. Main Build + BVH Audit + Metadata Export
# ---------------------------------------------------------------------------

def _load_base_body_bvh() -> BVHTree:
    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (df, dt):
        dt.objects = ["Jax_BaseBody"] if "Jax_BaseBody" in df.objects else []
    if not dt.objects or dt.objects[0] is None:
        raise RuntimeError(f"Jax_BaseBody not found in {BASE_BODY_BLEND}")
    bb = dt.objects[0]
    bpy.context.scene.collection.objects.link(bb)
    bpy.context.view_layer.update()
    bvh = common_utils.build_bvh_from_object(bb, evaluated=True)
    mesh_data = bb.data
    bpy.data.objects.remove(bb, do_unlink=True)
    if mesh_data and mesh_data.users == 0:
        bpy.data.meshes.remove(mesh_data)
    return bvh


def main() -> None:
    common_utils.reset_scene(enable_extensions=False)
    col = common_utils.ensure_collection(COLLECTION_NAME)
    mats = build_materials()

    base_bvh = _load_base_body_bvh()

    balaclava_obj, neck_slices = build_balaclava(base_bvh, col, mats)
    balaclava_bvh = common_utils.build_bvh_from_object(balaclava_obj, evaluated=True)

    helmet_obj, trim_obj = build_helmet_shell_and_trim(col, mats)
    helmet_bvh = common_utils.build_bvh_from_object(helmet_obj, evaluated=True)

    nvg_obj = build_helmet_nvg_shroud(helmet_bvh, col, mats)
    arc_obj = build_helmet_arc_rails(helmet_bvh, col, mats)
    velcro_obj = build_helmet_velcro_panels(helmet_bvh, col, mats)
    ear_obj, har_obj = build_earcups_and_harness(balaclava_bvh, helmet_bvh, col, mats)
    ear_bvh = common_utils.build_bvh_from_object(ear_obj, evaluated=True)

    gframe_obj, glens_obj, gstrap_obj = build_goggles(balaclava_bvh, helmet_bvh, ear_bvh, col, mats)
    gframe_bvh = common_utils.build_bvh_from_object(gframe_obj, evaluated=True)
    glens_bvh = common_utils.build_bvh_from_object(glens_obj, evaluated=True)

    mask_obj, emitter_obj, can_obj, cap_obj = build_gasmask(base_bvh, balaclava_bvh, gframe_bvh, glens_bvh, col, mats)
    mask_bvh = common_utils.build_bvh_from_object(mask_obj, evaluated=True)

    part_objs = [o for o in col.objects if o.type == "MESH"]
    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    try:
        bpy.ops.file.pack_all()
    except Exception:
        pass

    bpy.context.view_layer.update()
    vs_bvh = {
        "base_body": base_bvh,
        "balaclava": balaclava_bvh,
        "helmet": helmet_bvh,
        "earcups": ear_bvh,
        "goggles_frame": gframe_bvh,
        "goggles_lens": glens_bvh,
        "gasmask_facepiece": mask_bvh,
    }
    bvh_checks: Dict[str, Dict] = {}
    for o in part_objs:
        bvh_checks[f"{o.name}__vs__Jax_BaseBody"] = _audit_pair_clearance(o, base_bvh)
    cross_pairs = [
        (helmet_obj, "balaclava"),
        (trim_obj, "helmet"),
        (nvg_obj, "helmet"),
        (arc_obj, "helmet"),
        (velcro_obj, "helmet"),
        (ear_obj, "balaclava"),
        (ear_obj, "helmet"),
        (har_obj, "balaclava"),
        (gframe_obj, "balaclava"),
        (gframe_obj, "helmet"),
        (gstrap_obj, "helmet"),
        (gstrap_obj, "earcups"),
        (gstrap_obj, "balaclava"),
        (mask_obj, "balaclava"),
        (mask_obj, "goggles_frame"),
        (mask_obj, "goggles_lens"),
        (emitter_obj, "gasmask_facepiece"),
        (can_obj, "gasmask_facepiece"),
        (cap_obj, "gasmask_facepiece"),
    ]
    for src, tgt_key in cross_pairs:
        bvh_checks[f"{src.name}__vs__{tgt_key}"] = _audit_pair_clearance(src, vs_bvh[tgt_key])

    helmet_crown_z = max((helmet_obj.matrix_world @ v.co).z for v in helmet_obj.data.vertices)
    can_xs = [(can_obj.matrix_world @ v.co).x for v in can_obj.data.vertices]
    cap_xs = [(cap_obj.matrix_world @ v.co).x for v in cap_obj.data.vertices]

    mesh_stats: Dict[str, Dict] = {}
    total_v = total_p = 0
    for o in part_objs:
        bm_chk = bmesh.new()
        bm_chk.from_mesh(o.data)
        nm = sum(1 for e in bm_chk.edges if not e.is_manifold)
        za = sum(1 for f in bm_chk.faces if f.calc_area() <= 1e-8)
        lv = sum(1 for v in bm_chk.verts if not v.link_edges)
        ng = sum(1 for f in bm_chk.faces if len(f.verts) > 12)
        bm_chk.free()
        nv_o, np_o = len(o.data.vertices), len(o.data.polygons)
        total_v += nv_o
        total_p += np_o
        mesh_stats[o.name] = {
            "verts": nv_o,
            "polys": np_o,
            "non_manifold_edges": nm,
            "zero_area_faces": za,
            "loose_verts": lv,
            "ngons_gt12": ng,
            "scale": [round(s, 5) for s in o.scale],
            "materials": [m.name for m in o.data.materials if m],
        }

    unpacked = [img.name for img in bpy.data.images if img.source == "FILE" and img.packed_file is None]
    mat_audit: Dict[str, Dict] = {}
    for m in bpy.data.materials:
        bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if m.node_tree else None
        if bsdf is None:
            continue
        mat_audit[m.name] = {
            "sheen": round(float(bsdf.inputs["Sheen Weight"].default_value), 4) if "Sheen Weight" in bsdf.inputs else 0.0,
            "roughness_default": round(float(bsdf.inputs["Roughness"].default_value), 4),
            "roughness_linked": bool(bsdf.inputs["Roughness"].is_linked),
            "coat_weight": round(float(bsdf.inputs["Coat Weight"].default_value), 4) if "Coat Weight" in bsdf.inputs else 0.0,
            "coat_roughness": round(float(bsdf.inputs["Coat Roughness"].default_value), 4) if "Coat Roughness" in bsdf.inputs else 0.0,
            "alpha": round(float(bsdf.inputs["Alpha"].default_value), 4) if "Alpha" in bsdf.inputs else 1.0,
            "transmission": round(float(bsdf.inputs["Transmission Weight"].default_value), 4) if "Transmission Weight" in bsdf.inputs else 0.0,
        }

    meta = {
        "part": "01_helmet_gasmask_goggles",
        "collection": COLLECTION_NAME,
        "blend_file": str(OUT_BLEND),
        "helmet_crown_z": round(helmet_crown_z, 5),
        "helmet_crown_target_range_m": [1.948, 1.953],
        "canister_min_x": round(min(can_xs), 5),
        "canister_max_x": round(max(can_xs), 5),
        "port_cap_right_min_x": round(min(cap_xs), 5),
        "port_cap_right_max_x": round(max(cap_xs), 5),
        "balaclava_neck_skirt_outer_slices_m": neck_slices,
        "totals": {
            "mesh_count": len(part_objs),
            "total_verts": total_v,
            "total_polys": total_p,
        },
        "unpacked_images": unpacked,
        "mesh_stats": mesh_stats,
        "material_audit": mat_audit,
        "bvh_clearance": bvh_checks,
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    bad_bvh = {k: v for k, v in bvh_checks.items() if v["vert_penetrations"] > 0 or v["face_5x5_penetrations"] > 0}
    bad_topo = {k: v for k, v in mesh_stats.items() if v["non_manifold_edges"] or v["zero_area_faces"] or v["loose_verts"] or v["ngons_gt12"]}
    print(f"[build_01] SAVED {OUT_BLEND} ({len(part_objs)} meshes, {total_v}v / {total_p}p)")
    print(f"[build_01] helmet_crown_z={helmet_crown_z:.5f} m | canister_min_x={min(can_xs):.5f} m | cap_max_x={max(cap_xs):.5f} m")
    print(f"[build_01] bad_topo={len(bad_topo)} | unpacked={len(unpacked)} | bad_bvh_pairs={len(bad_bvh)}")
    for k, v in bad_bvh.items():
        print(f"  [BVH HIT] {k}: v={v['vert_penetrations']} f5x5={v['face_5x5_penetrations']} min_mm={v['min_signed_clearance_mm']} worst={v['worst_point_m']}")
    for k, v in bad_topo.items():
        print(f"  [TOPO HIT] {k}: {v}")

    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))


if __name__ == "__main__":
    main()
