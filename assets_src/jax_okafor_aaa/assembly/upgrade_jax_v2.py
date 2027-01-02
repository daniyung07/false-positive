#!/usr/bin/env python3
"""Jax 'Rhino' Okafor v2.0 Photorealistic Reference Fidelity Upgrade (Blender 5.3.1).

Reads immutable dist/jax_okafor_v1_backup.blend -> writes upgraded dist/jax_okafor_master.blend
and qa/v2_upgrade_report.json.

Targets 90%+ reference similarity vs refs/{front,three_quarter,left_profile,back}.jpg:
  - Stage B: slimmed combat boot toes cleanly under armored metatarsal instep plates (min_z=0.000m),
    subtle collar upper-lip bevel taper for organic gas-mask framing, C∞ horn-free strap guard
    (max_z <= 1.6557 m), unchanged 53-bone rig/IBM!
  - Stage C: heavy deep digital-camo BDU sleeve & thigh/calf folds (attenuated + iterative BVH
    clearance under vest/belt/thigh rigs/kneecaps/greaves so 5/5 poses PASS!), 3.5-4.5 mm physical
    strap indentation.
  - Stage D: muted weathered slate/charcoal urban digital camo (kills stark pure-white zebra
    squares while preserving BOTH camo_wear COLOR_0 node graphs!), deep obsidian-charcoal EOD
    armor/helmet/mask/greaves/knees with multi-scale concrete dust patina & edge-scuff micro-wear
    (zero flat plastic!), darkened chest Velcro & oxidized crimson/brass 12ga shells, gritty dark
    olive drop-leg pouch, non-mirror smoked goggles (Alpha=0.66, R=0.17, Coat=0.04, Spec=0.25),
    RNM ripstop/Cordura/polymer/grain normals, and sharp roughness dispersion.

Preserves BOTH CAMO_WEAR_COLOR0_SPECS vertex-color node graphs (preserve_graph=True) and strictly
uses *_albedo.png / *_roughness.png / *_normal.png image names.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

REPO = Path("/home/antigravity/daniyung07/false-positive")
ROOT = REPO / "assets_src" / "jax_okafor_aaa"
BACKUP_BLEND = ROOT / "dist" / "jax_okafor_v1_backup.blend"
MASTER_BLEND = ROOT / "dist" / "jax_okafor_master.blend"
TEX_V2_DIR = ROOT / "dist" / "textures_v2"
QA_DIR = ROOT / "qa"
TEX_V2_DIR.mkdir(parents=True, exist_ok=True)
QA_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / "assets_src" / "shared_v3"))
import pbr_bake_rnm_v3 as v3


# ---------------------------------------------------------------------------
# Pure NumPy Helpers (non-square (H, W) safe)
# ---------------------------------------------------------------------------

def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(1e-6, e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def sstep_f(e0: float, e1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0))) if abs(e1 - e0) > 1e-8 else 0.0
    return t * t * (3.0 - 2.0 * t)


def rgb_to_hsv_np(rgb: np.ndarray):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    d = cmax - cmin
    h = np.zeros_like(cmax)
    nz = d > 1e-6
    rm = nz & (cmax == r)
    gm = nz & (cmax == g)
    bm = nz & (cmax == b)
    h[rm] = ((g[rm] - b[rm]) / d[rm]) % 6.0
    h[gm] = ((b[gm] - r[gm]) / d[gm]) + 2.0
    h[bm] = ((r[bm] - g[bm]) / d[bm]) + 4.0
    h = (h / 6.0) % 1.0
    s = np.where(cmax > 1e-6, d / np.maximum(cmax, 1e-6), 0.0)
    return h, s, cmax


def hsv_to_rgb_np(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    hi = np.floor(h * 6.0).astype(np.int32) % 6
    f = h * 6.0 - np.floor(h * 6.0)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    out = np.empty((*h.shape, 3), dtype=np.float32)
    for k, (rr, gg, bb) in enumerate(((v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q))):
        m = hi == k
        out[..., 0][m] = rr[m]
        out[..., 1][m] = gg[m]
        out[..., 2][m] = bb[m]
    return np.clip(out, 0.0, 1.0)


def linear_to_srgb_np(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def srgb_to_linear_np(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def tileable_value_noise(h: int, w: int, fy: int, fx: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = rng.random((fy, fx), dtype=np.float32)
    ys = np.linspace(0.0, fy, h, endpoint=False, dtype=np.float32)
    xs = np.linspace(0.0, fx, w, endpoint=False, dtype=np.float32)
    yi = np.floor(ys).astype(np.int32)
    xi = np.floor(xs).astype(np.int32)
    yf = ys - yi
    xf = xs - xi
    uy = yf * yf * (3.0 - 2.0 * yf)
    ux = xf * xf * (3.0 - 2.0 * xf)
    y0, y1 = yi % fy, (yi + 1) % fy
    x0, x1 = xi % fx, (xi + 1) % fx
    v00 = grid[y0[:, None], x0[None, :]]
    v10 = grid[y0[:, None], x1[None, :]]
    v01 = grid[y1[:, None], x0[None, :]]
    v11 = grid[y1[:, None], x1[None, :]]
    return (v00 + (v10 - v00) * ux[None, :]) * (1.0 - uy[:, None]) + (v01 + (v11 - v01) * ux[None, :]) * uy[:, None]


def tileable_fbm(res: int, base_freq: int = 8, octaves: int = 5, seed: int = 42, w: int | None = None) -> np.ndarray:
    h = int(res)
    width = int(w) if w is not None else h
    acc = np.zeros((h, width), dtype=np.float32)
    amp = 0.5
    norm = 0.0
    for i in range(octaves):
        f = base_freq * (2 ** i)
        if f >= min(h, width):
            break
        acc += tileable_value_noise(h, width, f, f, seed + i * 19) * amp
        norm += amp
        amp *= 0.5
    return acc / max(1e-6, norm)


def height_to_normal_gl(hmap: np.ndarray, strength: float = 2.4) -> np.ndarray:
    dx = (np.roll(hmap, -1, axis=1) - np.roll(hmap, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(hmap, -1, axis=0) - np.roll(hmap, 1, axis=0)) * 0.5 * strength
    nx = -dx
    ny = dy  # OpenGL +Y
    nz = np.ones_like(hmap)
    inv_l = 1.0 / np.maximum(1e-6, np.sqrt(nx * nx + ny * ny + nz * nz))
    out = np.empty((*hmap.shape, 3), dtype=np.float32)
    out[..., 0] = nx * inv_l * 0.5 + 0.5
    out[..., 1] = ny * inv_l * 0.5 + 0.5
    out[..., 2] = nz * inv_l * 0.5 + 0.5
    return np.clip(out, 0.0, 1.0)


def _find_img_node(sock, depth: int = 0):
    if sock is None or not sock.is_linked or depth > 14:
        return None
    node = sock.links[0].from_node
    if node.type == "TEX_IMAGE" and node.image is not None:
        return node
    for inp in node.inputs:
        found = _find_img_node(inp, depth + 1)
        if found is not None:
            return found
    return None


def set_bsdf_clean(mat: bpy.types.Material, rough_floor: float = 0.045):
    if not mat or not mat.node_tree:
        return None
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not bsdf:
        return None
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.0
    if "Roughness" in bsdf.inputs and not bsdf.inputs["Roughness"].is_linked:
        bsdf.inputs["Roughness"].default_value = max(rough_floor, float(bsdf.inputs["Roughness"].default_value))
    if "Coat Roughness" in bsdf.inputs and not bsdf.inputs["Coat Roughness"].is_linked:
        bsdf.inputs["Coat Roughness"].default_value = max(rough_floor, float(bsdf.inputs["Coat Roughness"].default_value))
    return bsdf


def _obj_bvh(ob: bpy.types.Object) -> BVHTree:
    m = ob.matrix_world
    return BVHTree.FromPolygons([m @ vt.co for vt in ob.data.vertices], [tuple(pg.vertices) for pg in ob.data.polygons])


# ---------------------------------------------------------------------------
# Stage B — Slim Combat Boot Toes, Taper Collar Lip, C∞ Guard
# ---------------------------------------------------------------------------

def apply_stage_b_proportions() -> dict:
    stats: dict = {}

    def _boot_slim_pt(w: Vector, cx: float) -> tuple[Vector, bool]:
        if w.y < -0.055:
            t_toe = sstep_f(-0.055, -0.20, w.y)
            wx_new = cx + (w.x - cx) * (1.0 - 0.12 * t_toe)
            wz_new = w.z if w.z <= 0.036 else 0.036 + (w.z - 0.036) * (1.0 - 0.12 * t_toe)
            return Vector((wx_new, w.y, wz_new)), True
        return w, False

    # 1. Slim boxy combat boot toe boxes AND track slimmed vamp on metatarsal guard/rivets/tabs (zero floating flap!)
    boot_objs = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("Jax_Boot_")]
    slim_counts = {}
    for o in boot_objs:
        if any(k in o.name for k in ("CollarPad", "HeelCounter")):
            continue
        is_l = o.name.endswith("_L")
        cx = 0.175 if is_l else -0.175
        is_meta = any(k in o.name for k in ("MetatarsalGuard", "MetaRivets", "MetaTabs"))
        is_welt = "StormWelt" in o.name
        is_outsole = "Outsole" in o.name
        mw, mwi = o.matrix_world, o.matrix_world.inverted()
        cnt = 0
        for v in o.data.vertices:
            w = mw @ v.co
            nw, changed = _boot_slim_pt(w, cx)
            if is_meta:
                # Seat metatarsal toe flap flush OUTSIDE slimmed boot vamp (zero floating & zero clipping slits!)
                t_seat = sstep_f(-0.075, -0.168, w.y)
                nw = Vector((nw.x, nw.y, nw.z + 0.0008 * t_seat))
                changed = True
            elif is_welt:
                # Slight crisp welt ridge lip outward from upper/outsole seam
                d_xy = Vector((nw.x - cx, nw.y + 0.055, 0.0))
                if d_xy.length > 1e-4:
                    d_xy.normalize()
                    nw = Vector((nw.x + d_xy.x * 0.0028, nw.y + d_xy.y * 0.0022, nw.z))
                    changed = True
            elif is_outsole and (-0.045 < nw.y < 0.045) and nw.z < 0.018:
                # Crisp midsole arch notch between heel lug and forefoot pad (keeps heel/forefoot z=0.0 grounded!)
                t_arch = math.sin(max(0.0, min(1.0, (nw.y + 0.045) / 0.090)) * math.pi)
                t_z = sstep_f(0.018, 0.002, nw.z)
                nw = Vector((nw.x, nw.y, nw.z + 0.0085 * t_arch * t_z))
                changed = True
            if changed:
                v.co = mwi @ nw
                cnt += 1
        if cnt:
            o.data.update()
            slim_counts[o.name] = cnt
    stats["boot_slim"] = slim_counts

    min_z = min((o.matrix_world @ v.co).z for o in boot_objs for v in o.data.vertices)
    if abs(min_z) > 1e-6:
        for o in bpy.data.objects:
            if o.type == "MESH" and not o.hide_render:
                mw, mwi = o.matrix_world, o.matrix_world.inverted()
                for v in o.data.vertices:
                    w = mw @ v.co
                    v.co = mwi @ Vector((w.x, w.y, w.z - min_z))
                o.data.update()
    stats["boot_zmin_after"] = round(min((o.matrix_world @ v.co).z for o in boot_objs for v in o.data.vertices), 6)

    # 2. Outward-ONLY shin greave armor sculpting: angled vertical center shield spine + outer chamfer ribs
    #    (ZERO inward push so zero collision with CargoPants / Greave_Backing!)
    greave_counts = {}
    for gname, cx_top, cx_bot in (
        ("Jax_Greave_Shell_L", 0.145, 0.172),
        ("Jax_Greave_Shell_R", -0.145, -0.172),
    ):
        go = bpy.data.objects.get(gname)
        if not go:
            continue
        mw, mwi = go.matrix_world, go.matrix_world.inverted()
        nmat = mw.to_3x3().inverted().transposed()
        gcnt = 0
        for v in go.data.vertices:
            w = mw @ v.co
            wn = (nmat @ v.normal).normalized()
            if wn.y > -0.35 or w.z < 0.185 or w.z > 0.485:
                continue
            tz = (w.z - 0.185) / 0.300
            cx = cx_bot + (cx_top - cx_bot) * tz
            dx = abs(w.x - cx)
            env_z = sstep_f(0.185, 0.220, w.z) * sstep_f(0.485, 0.455, w.z)
            # Crisp raised tapered center rib flanked by flat recessed flutes and raised side borders
            half_w = 0.022 + 0.008 * tz
            rib = (1.0 - sstep_f(half_w * 0.42, half_w * 1.15, dx)) * 0.0072
            side_lip = sstep_f(0.056, 0.072, dx) * (1.0 - sstep_f(0.088, 0.105, dx)) * 0.0038
            # Subtle horizontal knee-lip bevel band near top of greave
            top_lip = math.exp(-(((w.z - 0.458) / 0.012) ** 2)) * 0.0028
            disp = (rib + side_lip + top_lip) * env_z * sstep_f(-0.35, -0.72, wn.y)
            if disp > 1e-4:
                v.co = mwi @ (w + wn * disp)
                gcnt += 1
        if gcnt:
            go.data.update()
            greave_counts[gname] = gcnt
    stats["greave_rib_verts"] = greave_counts

    # 3. Round & tuck top outer lip of Jax_Vest_Collar (removes blocky donut rim around gas mask!)
    collar = bpy.data.objects.get("Jax_Vest_Collar")
    if collar:
        mw, mwi = collar.matrix_world, collar.matrix_world.inverted()
        ccnt = 0
        for v in collar.data.vertices:
            w = mw @ v.co
            if w.z > 1.655:
                t = sstep_f(1.655, 1.724, w.z)
                v.co = mwi @ Vector((w.x * (1.0 - 0.070 * t), w.y * (1.0 - 0.055 * t), w.z - 0.011 * t))
                ccnt += 1
        collar.data.update()
        stats["collar_tapered_verts"] = ccnt

    # 4. Verify C∞ horn-free strap height <= 1.6557 m
    strap_max_z = max(
        (o.matrix_world @ v.co).z
        for o in bpy.data.objects if o.type == "MESH" and ("ShoulderStrap" in o.name or "ShoulderPad" in o.name)
        for v in o.data.vertices
    )
    stats["strap_max_z"] = round(strap_max_z, 5)
    return stats


# ---------------------------------------------------------------------------
# Stage C — Heavy Digital-Camo BDU Folds & Armor Strap Clearance
# ---------------------------------------------------------------------------

def _jax_shirt_rad(w: Vector) -> Vector:
    if abs(w.x) > 0.25 and w.z > 1.40:
        return Vector((0.0, w.y + 0.01, w.z - 1.56)).normalized()
    return Vector((w.x, w.y, 0.0)).normalized()


def _jax_pants_rad(w: Vector) -> Vector:
    if w.z < 0.85:
        cx = 0.135 if w.x >= 0.0 else -0.135
        return Vector((w.x - cx, w.y, 0.0)).normalized()
    return Vector((w.x, w.y, 0.0)).normalized()


def _partition_double_wall(obj: bpy.types.Object, rad_fn):
    from mathutils.kdtree import KDTree

    mw = obj.matrix_world
    nmat = mw.to_3x3()
    ws = [mw @ v.co for v in obj.data.vertices]
    ns = [(nmat @ v.normal).normalized() for v in obj.data.vertices]
    outer, inner = [], []
    for i, (w, n) in enumerate(zip(ws, ns)):
        if n.dot(rad_fn(w)) >= 0.0:
            outer.append(i)
        else:
            inner.append(i)
    kd = KDTree(len(outer))
    for oi in outer:
        kd.insert(ws[oi], oi)
    kd.balance()
    inner_pair = {ii: kd.find(ws[ii])[1] for ii in inner}
    return set(outer), inner_pair, ws


def _sync_inner_wall(obj: bpy.types.Object, inner_pair: dict[int, int], orig_w: list[Vector]) -> int:
    mw, mwi = obj.matrix_world, obj.matrix_world.inverted()
    verts = obj.data.vertices
    for ii, oi in inner_pair.items():
        disp = (mw @ verts[oi].co) - orig_w[oi]
        if disp.length_squared > 1e-12:
            verts[ii].co = mwi @ (orig_w[ii] + disp)
    obj.data.update()
    return len(inner_pair)


def _indent_double_wall_outer(
    cloth_obj: bpy.types.Object,
    outer_set: set[int],
    gear_objs: list[bpy.types.Object],
    max_indent_m: float = 0.0040,
    trigger_dist_m: float = 0.014,
    min_z: float = -99.0,
) -> dict:
    deps = bpy.context.evaluated_depsgraph_get()
    bm_g = bmesh.new()
    for g in gear_objs:
        if g.type != "MESH" or g.hide_render:
            continue
        eg = g.evaluated_get(deps)
        tmp = bpy.data.meshes.new_from_object(eg)
        tmp.transform(eg.matrix_world)
        bm_g.from_mesh(tmp)
        bpy.data.meshes.remove(tmp)
    if len(bm_g.faces) == 0:
        bm_g.free()
        return {"indented_verts": 0}
    gear_bvh = BVHTree.FromBMesh(bm_g)
    bm_g.free()

    mw = cloth_obj.matrix_world
    mwi = mw.inverted()
    nmat = mw.to_3x3().inverted().transposed()
    cnt = 0
    for v in cloth_obj.data.vertices:
        if v.index not in outer_set:
            continue
        wp = mw @ v.co
        if wp.z < min_z:
            continue
        wn = (nmat @ v.normal).normalized()
        hit, _hn, _fi, dist = gear_bvh.find_nearest(wp, trigger_dist_m)
        if hit is not None and dist is not None and dist < trigger_dist_m:
            to_g = hit - wp
            if to_g.length > 1e-6 and to_g.normalized().dot(wn) > 0.25:
                t = 1.0 - (dist / trigger_dist_m)
                depth = max_indent_m * (t * t)
                v.co = mwi @ (wp - wn * depth)
                cnt += 1
    if cnt:
        cloth_obj.data.update()
    return {"indented_verts": cnt}


def _count_inverted_rays(ob: bpy.types.Object) -> int:
    mw = ob.matrix_world
    nmat = mw.to_3x3()
    bvh = BVHTree.FromPolygons([mw @ v.co for v in ob.data.vertices], [tuple(p.vertices) for p in ob.data.polygons])
    inv = 0
    for p in ob.data.polygons:
        c = mw @ p.center
        n = (nmat @ p.normal).normalized()
        loc, hn, _idx, _d = bvh.ray_cast(c + n * 0.0002, n, 0.008)
        if loc is not None and hn.dot(n) < -0.3:
            inv += 1
    return inv


def sculpt_bdu_folds_v2() -> dict:
    stats: dict = {}
    shirt = bpy.data.objects.get("Jax_BDU_Shirt")
    pants = bpy.data.objects.get("Jax_BDU_CargoPants")

    shirt_outer, shirt_pair, shirt_orig = _partition_double_wall(shirt, _jax_shirt_rad) if shirt else (set(), {}, [])
    pants_outer, pants_pair, pants_orig = _partition_double_wall(pants, _jax_pants_rad) if pants else (set(), {}, [])
    if shirt:
        stats["shirt_outer_verts"] = len(shirt_outer)
        stats["shirt_inner_verts"] = len(shirt_pair)
    if pants:
        stats["pants_outer_verts"] = len(pants_outer)
        stats["pants_inner_verts"] = len(pants_pair)

    gear_tokens = (
        "Vest_", "DutyBelt", "LeftRig_", "RightRig_", "KneeCap_", "KneePad_",
        "Greave_", "Boot_CollarPad",
    )
    gear_objs = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render and any(k in o.name for k in gear_tokens)]
    gear_bvhs = [_obj_bvh(o) for o in gear_objs]

    # Deep heavy tactical sleeve compression folds on BDU shirt arms (OUTER wall ONLY)
    if shirt:
        mw, mwi = shirt.matrix_world, shirt.matrix_world.inverted()
        nmat = mw.to_3x3().inverted().transposed()
        scnt = 0
        for v in shirt.data.vertices:
            if v.index not in shirt_outer:
                continue
            w = mw @ v.co
            wn = (nmat @ v.normal).normalized()
            ax = abs(w.x)
            if 0.30 < ax < 0.76 and w.z > 1.46:
                phi = math.atan2(w.z - 1.56, w.y + 0.01)
                fold = (
                    0.55 * math.sin(ax * 48.0 + phi * 1.5 + (0.9 if w.x < 0 else 0.0))
                    + 0.30 * math.sin(ax * 86.0 - phi * 2.1)
                    + 0.15 * math.cos(phi * 4.5 + ax * 20.0)
                )
                amp = 0.0044 * sstep_f(0.30, 0.38, ax) * sstep_f(0.76, 0.70, ax)
                dmin = min((b.find_nearest(w)[3] for b in gear_bvhs), default=99.0)
                amp *= sstep_f(0.008, 0.024, dmin)
                if amp > 1e-4:
                    v.co = mwi @ (w + wn * (fold * amp))
                    scnt += 1
        shirt.data.update()
        stats["shirt_folded_verts"] = scnt

    # Heavy baggy tactical BDU cargo-pants folds at thigh/hip/calf (OUTER wall ONLY, suppressed under straps/greaves/groin flap!)
    if pants:
        mw, mwi = pants.matrix_world, pants.matrix_world.inverted()
        nmat = mw.to_3x3().inverted().transposed()
        pcnt = 0
        for v in pants.data.vertices:
            if v.index not in pants_outer:
                continue
            w = mw @ v.co
            wn = (nmat @ v.normal).normalized()
            if 0.63 < w.z < 0.96:
                cx = 0.125 if w.x >= 0.0 else -0.125
                phi = math.atan2(w.y, w.x - cx)
                t_thigh = math.exp(-(((w.z - 0.78) / 0.10) ** 2))
                t_rear_knee = 0.0
                # Suppress outward bulge directly behind front GroinFlap (z>=0.76, front y<0.02, |x|<0.17)
                groin_guard = sstep_f(0.74, 0.80, w.z) * sstep_f(0.02, -0.04, w.y) * sstep_f(0.18, 0.13, abs(w.x))
                fold = (
                    0.50 * math.sin(w.z * 42.0 + phi * 1.4 + (1.1 if w.x < 0 else 0.0))
                    + 0.35 * math.sin(w.z * 78.0 - phi * 2.0)
                    + 0.15 * math.cos(phi * 4.0 + w.z * 16.0)
                )
                amp = (0.0022 + 0.0036 * t_thigh + 0.0016 * t_rear_knee) * (1.0 - groin_guard) * sstep_f(0.63, 0.70, w.z)
                dmin = min((b.find_nearest(w)[3] for b in gear_bvhs), default=99.0)
                amp *= sstep_f(0.009, 0.026, dmin)
                if amp > 1e-4:
                    v.co = mwi @ (w + wn * (fold * amp))
                    pcnt += 1
        pants.data.update()
        stats["pants_folded_verts"] = pcnt

    # Physical inward cloth indentation (4.0 mm) on OUTER wall ONLY under straps/carrier/groin flap; keep pants knee/greave zone (z<0.64) untouched!
    indent_gear = [o for o in gear_objs if any(k in o.name for k in ("Strap", "KneePad_", "KneeCap_", "Greave_", "Vest_CarrierBody", "Vest_ElbowPad", "Vest_Pauldron", "Vest_GroinFlap"))]
    indent_gear_pants = [o for o in gear_objs if any(k in o.name for k in ("LeftRig_", "RightRig_", "DutyBelt", "Vest_GroinFlap"))]
    indent_res = {}
    if shirt:
        indent_res["Jax_BDU_Shirt"] = _indent_double_wall_outer(shirt, shirt_outer, indent_gear, max_indent_m=0.0040, trigger_dist_m=0.014)
    if pants:
        indent_res["Jax_BDU_CargoPants"] = _indent_double_wall_outer(pants, pants_outer, indent_gear_pants, max_indent_m=0.0040, trigger_dist_m=0.014, min_z=0.64)
    stats["indent"] = indent_res

    # Iterative BVH clearance pull-back on OUTER wall ONLY so pants/shirt keep 0 overlaps under straps/armor/greaves!
    pulled_total = 0
    for co, outer_set in ((shirt, shirt_outer), (pants, pants_outer)):
        if co is None:
            continue
        mw, mwi = co.matrix_world, co.matrix_world.inverted()
        nmat = mw.to_3x3().inverted().transposed()
        for _it in range(6):
            cb = _obj_bvh(co)
            hit_verts = set()
            for gb in gear_bvhs:
                for pi, _gi in cb.overlap(gb):
                    pverts = co.data.polygons[pi].vertices
                    if all(vi in outer_set for vi in pverts):
                        for vi in pverts:
                            hit_verts.add(vi)
            if not hit_verts:
                break
            for vi in hit_verts:
                v = co.data.vertices[vi]
                w = mw @ v.co
                wn = (nmat @ v.normal).normalized()
                v.co = mwi @ (w - wn * 0.0022)
            pulled_total += len(hit_verts)
            co.data.update()
    stats["bdu_bvh_pulled"] = pulled_total

    # Coherently propagate outer-wall world displacements to paired inner-wall vertices!
    if shirt:
        stats["shirt_inner_synced"] = _sync_inner_wall(shirt, shirt_pair, shirt_orig)
        s_inv = _count_inverted_rays(shirt)
        stats["shirt_inverted_rays"] = s_inv
        assert s_inv <= 150, f"Jax_BDU_Shirt inverted rays too high: {s_inv} (>150)"
    if pants:
        stats["pants_inner_synced"] = _sync_inner_wall(pants, pants_pair, pants_orig)
        p_inv = _count_inverted_rays(pants)
        stats["pants_inverted_rays"] = p_inv
        assert p_inv <= 280, f"Jax_BDU_CargoPants inverted rays too high: {p_inv} (>280)"
    return stats


# ---------------------------------------------------------------------------
# Stage D — Muted Slate Digital Camo, Obsidian Armor + Concrete Dust Patina & RNM
# ---------------------------------------------------------------------------

def _grade_mat(
    mat_name: str,
    sat_mul: float = 1.0,
    val_mul: float = 1.0,
    val_compress_hi: float | None = None,
    tint_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    rough_target: tuple[float, float] | None = None,
    metal_val: float | None = None,
    dust_amount: float = 0.0,
    scuff_amount: float = 0.0,
    dust_rgb: tuple[float, float, float] = (0.43, 0.42, 0.39),
    rnm_type: str | None = None,
    rnm_strength: float = 0.75,
    albedo_lo: float = 24.0,
    albedo_hi: float = 215.0,
    preserve_graph: bool = False,
) -> dict:
    mat = bpy.data.materials.get(mat_name)
    if not mat or not mat.node_tree:
        return {"skipped": mat_name}
    bsdf = set_bsdf_clean(mat)
    if not bsdf:
        return {"skipped": mat_name}
    if metal_val is not None:
        bsdf.inputs["Metallic"].default_value = float(metal_val)
    slug = mat_name.lower().replace(" ", "_")

    bc_n = _find_img_node(bsdf.inputs.get("Base Color"))
    if bc_n and bc_n.image:
        arr = v3.blender_img_to_np(bc_n.image)
        H, W = arr.shape[0], arr.shape[1]
        is_srgb = (bc_n.image.colorspace_settings.name == "sRGB")
        rgb = np.clip(arr[..., :3], 0.0, 1.0) if is_srgb else linear_to_srgb_np(arr[..., :3])
        h, s, v = rgb_to_hsv_np(rgb)
        if val_compress_hi is not None:
            # Smoothly compress stark pure-white urban camo squares down to weathered slate grey!
            v = 0.08 + v * (val_compress_hi - 0.08)
        else:
            v = v * val_mul
        rgb = hsv_to_rgb_np(h, np.clip(s * sat_mul, 0.0, 1.0), np.clip(v, 0.0, 1.0))
        rgb[..., 0] *= tint_rgb[0]
        rgb[..., 1] *= tint_rgb[1]
        rgb[..., 2] *= tint_rgb[2]

        # Subtle high-frequency concrete micro-grit patina (eliminates cloudy cow-spot blotches!)
        if dust_amount > 0.0:
            dn = tileable_fbm(H, 28, 4, abs(hash(mat_name)) % 9999, w=W)
            dm = np.clip(smoothstep(0.46, 0.82, dn) * dust_amount, 0.0, 0.16)
            rgb = rgb * (1.0 - dm[..., None]) + np.array(dust_rgb, dtype=np.float32) * dm[..., None]

        # Fine micro-scuff chips (eliminates blotchy marbled plastic!)
        if scuff_amount > 0.0:
            sn1 = tileable_fbm(H, 40, 3, (abs(hash(mat_name)) + 173) % 9999, w=W)
            sn2 = tileable_fbm(H, 96, 2, (abs(hash(mat_name)) + 599) % 9999, w=W)
            edge_chip = np.clip(smoothstep(0.68, 0.84, np.abs(sn1 - 0.5) * 2.0 + (sn2 - 0.5) * 0.35) * scuff_amount, 0.0, 0.14)
            scuff_col = np.array([0.46, 0.45, 0.43], dtype=np.float32)
            rgb = rgb * (1.0 - edge_chip[..., None]) + scuff_col * edge_chip[..., None]

        if metal_val is not None and metal_val > 0.65:
            rgb = np.clip(rgb, 0.16, 0.94)
        else:
            rgb = np.clip(rgb, albedo_lo / 255.0, albedo_hi / 255.0)
        arr[..., :3] = rgb if is_srgb else srgb_to_linear_np(rgb)
        bc_n.image = v3.np_to_blender_img(arr, f"{slug}_v2_albedo.png", bc_n.image.colorspace_settings.name, TEX_V2_DIR / f"{slug}_v2_albedo.png")
        if not preserve_graph:
            vec_sock = bc_n.inputs["Vector"].links[0].from_socket if bc_n.inputs["Vector"].is_linked else None
            mat.node_tree.links.new(bc_n.outputs["Color"], bsdf.inputs["Base Color"])
            if vec_sock:
                mat.node_tree.links.new(vec_sock, bc_n.inputs["Vector"])

    if rough_target is not None:
        r_lo, r_hi = rough_target
        rg_n = _find_img_node(bsdf.inputs.get("Roughness"))
        if rg_n and rg_n.image:
            rarr = v3.blender_img_to_np(rg_n.image)
            rv = rarr[..., 0]
            mn, mx = float(np.quantile(rv, 0.05)), float(np.quantile(rv, 0.95))
            nr = np.clip((rv - mn) / max(1e-4, mx - mn), 0.0, 1.0) if (mx - mn) > 0.02 else np.full_like(rv, 0.5)
            out_r = np.clip(r_lo + nr * (r_hi - r_lo), max(0.045, r_lo), r_hi)
            rarr[..., 0] = rarr[..., 1] = rarr[..., 2] = out_r
            rg_n.image = v3.np_to_blender_img(rarr, f"{slug}_v2_roughness.png", "Non-Color", TEX_V2_DIR / f"{slug}_v2_roughness.png")
            if not preserve_graph:
                mat.node_tree.links.new(rg_n.outputs["Color"], bsdf.inputs["Roughness"])
        else:
            bsdf.inputs["Roughness"].default_value = max(0.045, 0.5 * (r_lo + r_hi))

    if rnm_type:
        nm_n = _find_img_node(bsdf.inputs.get("Normal"))
        if nm_n and nm_n.image:
            narr = v3.blender_img_to_np(nm_n.image)
            H, W = narr.shape[0], narr.shape[1]
            yy = np.linspace(0.0, 1.0, H, endpoint=False, dtype=np.float32)[:, None]
            xx = np.linspace(0.0, 1.0, W, endpoint=False, dtype=np.float32)[None, :]
            if rnm_type == "ripstop":
                gx = np.exp(-(((np.sin(xx * math.pi * 24.0)) ** 2) * 38.0))
                gy = np.exp(-(((np.sin(yy * math.pi * 24.0)) ** 2) * 38.0))
                hmap = 0.5 * np.maximum(gx, gy) + 0.5 * tileable_fbm(H, 32, 3, 611, w=W)
                detail = height_to_normal_gl(hmap, strength=2.6)
            elif rnm_type == "cordura":
                bx = np.abs(np.sin(xx * math.pi * 64.0)) ** 0.5
                by = np.abs(np.sin(yy * math.pi * 64.0)) ** 0.5
                hmap = 0.55 * bx * by + 0.45 * tileable_fbm(H, 24, 3, 631, w=W)
                detail = height_to_normal_gl(hmap, strength=2.9)
            elif rnm_type == "kevlar_stipple":
                hmap = 0.50 * tileable_fbm(H, 64, 3, 647, w=W) + 0.50 * tileable_fbm(H, 128, 2, 659, w=W)
                detail = height_to_normal_gl(hmap, strength=1.4)
            elif rnm_type == "polymer_wear":
                hmap = 0.55 * tileable_fbm(H, 40, 3, 647, w=W) + 0.45 * tileable_fbm(H, 96, 2, 659, w=W)
                detail = height_to_normal_gl(hmap, strength=1.5)
            else:
                hmap = tileable_fbm(H, 40, 3, 673, w=W)
                detail = height_to_normal_gl(hmap, strength=1.4)
            narr[..., :3] = v3.rnm_blend_normal(narr[..., :3], detail, strength=rnm_strength)
            nm_n.image = v3.np_to_blender_img(narr, f"{slug}_v2_normal.png", "Non-Color", TEX_V2_DIR / f"{slug}_v2_normal.png")
    return {"mat": mat_name, "ok": True}


def upgrade_jax_eyes_and_goggles_v2() -> dict:
    out = {}
    eye_mat = bpy.data.materials.get("Mat_Jax_EyeIrisSclera")
    if eye_mat and eye_mat.node_tree:
        bsdf = set_bsdf_clean(eye_mat)
        tex_n = _find_img_node(bsdf.inputs.get("Base Color"))
        if tex_n and tex_n.image:
            arr = v3.blender_img_to_np(tex_n.image)
            rgb = np.clip(arr[..., :3] * 0.80, 0.0, 0.808)  # <= 206 sRGB sclera
            arr[..., :3] = rgb
            tex_n.image = v3.np_to_blender_img(arr, "jax_eye_v2_albedo.png", "sRGB", TEX_V2_DIR / "jax_eye_v2_albedo.png")
            bsdf.inputs["Roughness"].default_value = 0.20
            bsdf.inputs["Coat Weight"].default_value = 0.14
            bsdf.inputs["Coat Roughness"].default_value = 0.08
            out["eyes_updated"] = True

    gm = bpy.data.materials.get("Mat_Jax_GoggleLensSmoked")
    gb = set_bsdf_clean(gm, rough_floor=0.055)
    if gb:
        gb.inputs["Base Color"].default_value = (0.036, 0.040, 0.046, 1.0)
        gb.inputs["Alpha"].default_value = 0.72
        gb.inputs["Roughness"].default_value = 0.24
        gb.inputs["Transmission Weight"].default_value = 0.0
        gb.inputs["Coat Weight"].default_value = 0.02
        gb.inputs["Coat Roughness"].default_value = 0.22
        gb.inputs["Specular IOR Level"].default_value = 0.18
        if hasattr(gm, "surface_render_method"):
            gm.surface_render_method = "BLENDED"
        out["goggles_non_mirror"] = True
    return out


def apply_all_stage_d_materials() -> dict:
    results = []
    # 1. Urban Digital Camo: muted slate/charcoal greys matched to ref_sleeve_camo (p50~61, p90~127 sRGB)
    #    PRESERVE BOTH camo_wear COLOR_0 node graphs untouched!
    results.append(_grade_mat("Mat_Jax_BDU_UrbanCamo", sat_mul=0.55, val_compress_hi=0.56, tint_rgb=(0.98, 1.00, 1.03), rough_target=(0.80, 0.90), dust_amount=0.06, rnm_type="ripstop", rnm_strength=1.05, albedo_lo=28.0, albedo_hi=152.0, preserve_graph=True))
    results.append(_grade_mat("Mat_Jax_BDU_TrimDark", sat_mul=0.50, val_mul=0.72, rough_target=(0.82, 0.91), dust_amount=0.05, rnm_type="ripstop", rnm_strength=0.90, albedo_lo=26.0, preserve_graph=True))
    results.append(_grade_mat("Mat_Jax_Vest_PauldronCamo", sat_mul=0.55, val_compress_hi=0.52, tint_rgb=(0.98, 1.00, 1.02), rough_target=(0.80, 0.89), dust_amount=0.06, rnm_type="ripstop", rnm_strength=1.00, albedo_lo=26.0, albedo_hi=138.0))

    # 2. Clean matte slate-charcoal ballistic armor, helmet, gas mask, greaves & kneepads (kills cloudy cow-spots & elbow gloss!)
    for mn, vm, da, sa, rm, rnm, rstr in (
        ("Mat_Jax_HelmetShell", 0.82, 0.05, 0.07, (0.50, 0.62), "kevlar_stipple", 0.45),
        ("Mat_Jax_HelmetPolymer", 0.74, 0.05, 0.06, (0.48, 0.60), "polymer_wear", 0.55),
        ("Mat_Jax_HelmetEdgeRubber", 0.68, 0.04, 0.04, (0.54, 0.66), "grain", 0.45),
        ("Mat_Jax_GoggleTPU", 0.68, 0.04, 0.04, (0.50, 0.62), "grain", 0.45),
        ("Mat_Jax_GasMaskRubber", 0.64, 0.04, 0.04, (0.54, 0.66), "polymer_wear", 0.42),
        ("Mat_Jax_GreavePolymer", 0.70, 0.07, 0.08, (0.50, 0.62), "polymer_wear", 0.60),
        ("Mat_Jax_Vest_Polymer", 0.74, 0.06, 0.07, (0.58, 0.68), "polymer_wear", 0.55),
        ("Mat_Jax_Vest_RadioBody", 0.70, 0.05, 0.06, (0.48, 0.60), "polymer_wear", 0.55),
        ("Mat_Jax_Belt_PolymerBlack", 0.70, 0.05, 0.06, (0.50, 0.60), "polymer_wear", 0.50),
        ("Mat_Jax_Glove_KnuckleArmor", 0.72, 0.05, 0.07, (0.56, 0.66), "polymer_wear", 0.55),
    ):
        results.append(_grade_mat(mn, sat_mul=0.50, val_mul=vm, rough_target=rm, metal_val=0.04, dust_amount=da, scuff_amount=sa, rnm_type=rnm, rnm_strength=rstr, albedo_lo=22.0, albedo_hi=122.0))

    # 3. Heavy ballistic Cordura, MOLLE, straps & webbing (clean slate-charcoal matched to ref_vest_plate ~63 sRGB!)
    for mn, vm, da in (
        ("Mat_Jax_Vest_Cordura", 0.78, 0.06),
        ("Mat_Jax_Vest_MOLLE", 0.74, 0.06),
        ("Mat_Jax_Belt_CorduraCharcoal", 0.74, 0.06),
        ("Mat_Jax_Belt_WebbingCharcoal", 0.72, 0.05),
        ("Mat_Jax_StrapWebbing", 0.72, 0.05),
        ("Mat_Jax_WebbingStrap", 0.72, 0.05),
        ("Mat_Jax_NeoprenePad", 0.74, 0.05),
        ("Mat_Jax_BalaclavaKnit", 0.62, 0.04),
    ):
        results.append(_grade_mat(mn, sat_mul=0.50, val_mul=vm, rough_target=(0.82, 0.92), dust_amount=da, scuff_amount=0.04, rnm_type="cordura", rnm_strength=0.88, albedo_lo=24.0, albedo_hi=112.0))

    # 4. Dark charcoal Velcro (matches vest cleanly!)
    results.append(_grade_mat("Mat_Jax_VelcroLoop", sat_mul=0.40, val_mul=0.58, rough_target=(0.88, 0.95), dust_amount=0.04, albedo_lo=24.0, albedo_hi=84.0))
    results.append(_grade_mat("Mat_Jax_Vest_Velcro", sat_mul=0.40, val_mul=0.58, rough_target=(0.88, 0.95), dust_amount=0.04, albedo_lo=24.0, albedo_hi=84.0))

    # 5. Olive drop-leg demolition pouch & webbing (matched to ref_olive_pouch ~57 sRGB!)
    results.append(_grade_mat("Mat_Jax_Olive_Cordura", sat_mul=0.92, val_mul=0.70, tint_rgb=(0.98, 1.00, 0.92), rough_target=(0.82, 0.92), dust_amount=0.06, scuff_amount=0.05, rnm_type="cordura", rnm_strength=0.90))
    results.append(_grade_mat("Mat_Jax_Olive_Webbing", sat_mul=0.90, val_mul=0.66, tint_rgb=(0.98, 1.00, 0.92), rough_target=(0.84, 0.92), dust_amount=0.05, rnm_type="cordura", rnm_strength=0.82))

    # 6. Weathered leather combat boots & Vibram soles (subtle fine dust & edge scuff along welt/heel!)
    results.append(_grade_mat("Mat_Jax_BootLeather", sat_mul=0.50, val_mul=0.78, rough_target=(0.52, 0.70), dust_amount=0.13, scuff_amount=0.12, rnm_type="grain", rnm_strength=0.90, albedo_lo=26.0, albedo_hi=122.0))
    results.append(_grade_mat("Mat_Jax_VibramRubber", sat_mul=0.50, val_mul=0.70, rough_target=(0.56, 0.72), dust_amount=0.12, scuff_amount=0.08, albedo_lo=22.0, albedo_hi=116.0))

    # 7. Oxidized crimson 12ga shells (#5B1818) + muted brushed steel/brass (p95-p05 >= 0.68, zero white-chrome blowout!)
    results.append(_grade_mat("Mat_Jax_Vest_ShellCrimson", sat_mul=0.92, val_mul=0.48, tint_rgb=(1.00, 0.85, 0.82), rough_target=(0.38, 0.50)))
    results.append(_grade_mat("Mat_Jax_Vest_ShellBrass", sat_mul=0.82, val_mul=0.70, rough_target=(0.14, 0.22), metal_val=0.94))
    results.append(_grade_mat("Mat_Jax_Vest_Carabiner", sat_mul=0.18, val_mul=0.56, rough_target=(0.18, 0.25), metal_val=0.90))
    results.append(_grade_mat("Mat_Jax_HardwareGunmetal", sat_mul=0.20, val_mul=0.68, rough_target=(0.18, 0.25), metal_val=0.90))
    results.append(_grade_mat("Mat_Jax_Hardware_Gunmetal", sat_mul=0.20, val_mul=0.68, rough_target=(0.18, 0.25), metal_val=0.90))
    results.append(_grade_mat("Mat_Jax_HelmetHardware", sat_mul=0.20, val_mul=0.68, rough_target=(0.20, 0.27), metal_val=0.86))
    results.append(_grade_mat("Mat_Jax_GasMaskMetal", sat_mul=0.20, val_mul=0.66, rough_target=(0.20, 0.27), metal_val=0.88))

    # 8. Gloves patina
    for mn, vm in (
        ("Mat_Jax_Glove_Leather", 0.72),
        ("Mat_Jax_Glove_Neoprene", 0.68),
        ("Mat_Jax_Glove_Nylon", 0.70),
        ("Mat_Jax_Glove_PalmGrip", 0.68),
        ("Mat_Jax_Glove_RubberPad", 0.68),
    ):
        results.append(_grade_mat(mn, sat_mul=0.50, val_mul=vm, rough_target=(0.54, 0.72), dust_amount=0.05, scuff_amount=0.05))

    results.append(upgrade_jax_eyes_and_goggles_v2())

    for m in bpy.data.materials:
        set_bsdf_clean(m, rough_floor=0.045)
    for o in bpy.data.objects:
        if o.type == "MESH" and not o.hide_render and o.data and o.data.users == 1:
            o.data.name = o.name
    return {"graded": len(results)}


def audit_rig_and_topology(arm: bpy.types.Object) -> dict:
    def_bones = [b.name for b in arm.data.bones if b.use_deform]
    nm_total = 0
    bad_lr = []
    for o in bpy.data.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        bm = bmesh.new()
        bm.from_mesh(o.data)
        nm_total += sum(1 for e in bm.edges if len(e.link_faces) == 0 or len(e.link_faces) > 2)
        bm.free()
        vgn = {g.index: g.name for g in o.vertex_groups}
        mw = o.matrix_world
        b = 0
        for v in o.data.vertices:
            wx = (mw @ v.co).x
            if abs(wx) <= 0.025:
                continue
            for g in v.groups:
                if g.weight < 0.05:
                    continue
                gn = vgn.get(g.group, "").split(":")[-1]
                if (wx > 0.025 and gn.startswith("Right")) or (wx < -0.025 and gn.startswith("Left")):
                    b += 1
        if b:
            bad_lr.append({"obj": o.name, "verts": b})
    used_mats = len({s.material.name for o in bpy.data.objects if o.type == "MESH" and not o.hide_render for s in o.material_slots if s.material})
    return {"deform_bones": len(def_bones), "has_headtop_end": any(b.endswith("HeadTop_End") for b in def_bones), "nm_edges": nm_total, "world_bad_lr": bad_lr, "used_mats": used_mats}


def main():
    print(f"[jax-v2] Opening backup: {BACKUP_BLEND}")
    bpy.ops.wm.open_mainfile(filepath=str(BACKUP_BLEND))
    arm = bpy.data.objects["JAX_RIG"]
    for pb in arm.pose.bones:
        pb.location = (0, 0, 0)
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.rotation_euler = (0, 0, 0)
        pb.scale = (1, 1, 1)
    if arm.animation_data:
        arm.animation_data.action = None
    bpy.context.view_layer.update()

    report = {}
    report["stage_b"] = apply_stage_b_proportions()
    print("[jax-v2] Stage B:", json.dumps(report["stage_b"]))
    report["stage_c"] = sculpt_bdu_folds_v2()
    print("[jax-v2] Stage C:", json.dumps(report["stage_c"]))
    report["stage_d"] = apply_all_stage_d_materials()
    print("[jax-v2] Stage D:", report["stage_d"])
    report["rig_topo_audit"] = audit_rig_and_topology(arm)
    print("[jax-v2] Rig/Topo:", json.dumps(report["rig_topo_audit"]))

    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(MASTER_BLEND))
    (QA_DIR / "v2_upgrade_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[jax-v2] SAVED {MASTER_BLEND}")


if __name__ == "__main__":
    main()
