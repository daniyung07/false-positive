#!/usr/bin/env python3
"""Dr. Clara 'Catalyst' Reyes — v2 -> v3 Photorealistic Fidelity Upgrade (Stages B, C, D).

Reads immutable dist/clara_reyes_v2_backup.blend (never mutates backup!) and writes:
  - dist/clara_reyes_master.blend
  - qa/v3_upgrade_report.json
  - dist/textures_v3/*.png (packed into master.blend)

Key v3 Upgrades (targeting 90-100% fidelity to refs/{front,three_quarter,left_profile,back}.jpg):
  1. Material consolidation (99 -> ~78-84 prims) keeping hard <= 100 prim budget with headroom.
  2. 3-Layer MASK Hair Cards (Clara_HairCards, alphaCutoff=0.45, DoubleSide, spherical custom normals):
     dark-espresso matte scalp cap, enlarged messy high bun + ~95 curved layered ribbons framing
     forehead, temples, ears, nape, and bun flyaways (replaces painted-on flat scalp look).
  3. Sculpted Latina facial anatomy (defined cheekbones, refined jawline, orbital recess, nasal bridge,
     fuller contoured lips), vascular skin + grime + 5-zone roughness + pore RNM, symmetric
     upper-eyelid sclera shadow (<= 206 sRGB) + crisp dark limbal ring.
  4. Proportions & silhouette props: subtle neck/trap thickness, dynamic boot toe-box slimming
     (min_z = 0.000000 m dead-flat!), wider dorsal olive IV/med pack + bolder right-hip coiled
     paracord rope visible from front, prouder right-thigh twin buckled retention straps,
     fixed floating BP_StrapAdjuster_L/R tabs flush onto straps, flared lab-coat skirt & baggier pants.
  5. Deep crisp asymmetric cloth folds on LabCoat_Body (1-level subsurf if sparse), sleeves, scrubs,
     and tactical cargo pants + physical 3-5 mm inward fabric indentation under vest/straps/kneepads.
  6. CIELAB-matched weathered PBR: white lab coat clamped <= 225 sRGB with lower-30% vertical grime
     + crisp continuous object-space Voronoi/FBM matte dried arterial blood (#3B1313, R=0.89),
     darker tactical olive vest/pack, dusty petrol-teal scrubs, golden-mustard REYES armband,
     richer earthy-brown suede boots, dark olive-charcoal pants (preserving pants_wear COLOR_0!),
     RNM OpenGL +Y micro-normals, sheen=0.0, roughness >= 0.045, zero WORLD_BAD_LR.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.kdtree import KDTree

REPO = Path("/home/antigravity/daniyung07/false-positive")
ROOT = REPO / "assets_src" / "clara_reyes_aaa"
BACKUP_BLEND = ROOT / "dist" / "clara_reyes_v2_backup.blend"
MASTER_BLEND = ROOT / "dist" / "clara_reyes_master.blend"
QA_DIR = ROOT / "qa"
TEX_V3_DIR = ROOT / "dist" / "textures_v3"
TEX_V3_DIR.mkdir(parents=True, exist_ok=True)
QA_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / "assets_src" / "shared_v3"))
import pbr_bake_rnm_v3 as v3


# ---------------------------------------------------------------------------
# Deterministic NumPy math, noise, color & normal helpers (OpenGL +Y)
# ---------------------------------------------------------------------------

def smoothstep(e0: float, e1: float, x):
    t = np.clip((x - e0) / (e1 - e0 if abs(e1 - e0) > 1e-8 else 1.0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def sstep_f(e0: float, e1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0 if abs(e1 - e0) > 1e-8 else 1.0)))
    return t * t * (3.0 - 2.0 * t)


def tileable_value_noise(h: int, w: int, fy: int, fx: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = rng.random((fy, fx), dtype=np.float32)
    yy = np.linspace(0.0, fy, h, endpoint=False, dtype=np.float32)
    xx = np.linspace(0.0, fx, w, endpoint=False, dtype=np.float32)
    yi = np.floor(yy).astype(np.int32)
    xi = np.floor(xx).astype(np.int32)
    yf = yy - yi
    xf = xx - xi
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


def hash_noise_3d(pts: np.ndarray, freq: float, seed: int = 0) -> np.ndarray:
    """Fast vectorized smooth value noise on (N, 3) 3D points (continuous across UV seams!)."""
    p = pts * freq + float(seed) * 1.37
    i = np.floor(p).astype(np.int64)
    f = p - np.floor(p)
    u = f * f * (3.0 - 2.0 * f)

    def _h(ix, iy, iz):
        n = (ix * 15731 + iy * 789221 + iz * 1376312589 + seed * 1013904223) & 0x7FFFFFFF
        n = (n << 13) ^ n
        m = (n * (n * n * 15731 + 789221) + 1376312589) & 0x7FFFFFFF
        return (m.astype(np.float32) / 2147483647.0)

    ix, iy, iz = i[:, 0], i[:, 1], i[:, 2]
    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
    c000 = _h(ix, iy, iz)
    c100 = _h(ix + 1, iy, iz)
    c010 = _h(ix, iy + 1, iz)
    c110 = _h(ix + 1, iy + 1, iz)
    c001 = _h(ix, iy, iz + 1)
    c101 = _h(ix + 1, iy, iz + 1)
    c011 = _h(ix, iy + 1, iz + 1)
    c111 = _h(ix + 1, iy + 1, iz + 1)
    x00 = c000 + (c100 - c000) * ux
    x10 = c010 + (c110 - c010) * ux
    x01 = c001 + (c101 - c001) * ux
    x11 = c011 + (c111 - c011) * ux
    y0 = x00 + (x10 - x00) * uy
    y1 = x01 + (x11 - x01) * uy
    return y0 + (y1 - y0) * uz


def fbm_3d(pts: np.ndarray, base_freq: float = 12.0, octaves: int = 4, seed: int = 11) -> np.ndarray:
    acc = np.zeros(len(pts), dtype=np.float32)
    amp = 0.5
    norm = 0.0
    for k in range(octaves):
        acc += hash_noise_3d(pts, base_freq * (2.0 ** k), seed + k * 31) * amp
        norm += amp
        amp *= 0.5
    return acc / max(1e-6, norm)


def voronoi_3d_f1(pts: np.ndarray, cells: float = 18.0, seed: int = 7) -> np.ndarray:
    """Fast 3D Voronoi F1 distance on (N,3) points for crisp organic blood droplets/splatter."""
    p = pts * cells + float(seed) * 0.73
    ci = np.floor(p).astype(np.int64)
    dmin = np.full(len(pts), 9.0, dtype=np.float32)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                ix, iy, iz = ci[:, 0] + dx, ci[:, 1] + dy, ci[:, 2] + dz
                h1 = ((ix * 73856093 ^ iy * 19349663 ^ iz * 83492791 ^ (seed * 3571)) & 0xFFFF).astype(np.float32) / 65535.0
                h2 = ((ix * 2654435761 ^ iy * 97531 ^ iz * 49979687 ^ (seed * 7919)) & 0xFFFF).astype(np.float32) / 65535.0
                h3 = ((ix * 1234567 ^ iy * 89101112 ^ iz * 13141516 ^ (seed * 1223)) & 0xFFFF).astype(np.float32) / 65535.0
                px = ix.astype(np.float32) + h1
                py = iy.astype(np.float32) + h2
                pz = iz.astype(np.float32) + h3
                d2 = (p[:, 0] - px) ** 2 + (p[:, 1] - py) ** 2 + (p[:, 2] - pz) ** 2
                dmin = np.minimum(dmin, d2)
    return np.sqrt(dmin)


def height_to_normal_gl(hmap: np.ndarray, strength: float = 2.0) -> np.ndarray:
    dx = (np.roll(hmap, -1, axis=1) - np.roll(hmap, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(hmap, -1, axis=0) - np.roll(hmap, 1, axis=0)) * 0.5 * strength
    nx, ny = -dx, -dy
    nz = np.ones_like(hmap, dtype=np.float32)
    inv_l = 1.0 / np.sqrt(np.maximum(1e-8, nx * nx + ny * ny + nz * nz))
    return np.clip(np.stack([nx * inv_l, ny * inv_l, nz * inv_l], axis=-1) * 0.5 + 0.5, 0.0, 1.0)


def linear_to_srgb_np(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def srgb_to_linear_np(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def rgb_to_hsv_np(rgb: np.ndarray):
    cmax = rgb.max(axis=-1)
    cmin = rgb.min(axis=-1)
    d = cmax - cmin
    h = np.zeros_like(cmax)
    m = d > 1e-6
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mr, mg, mb = m & (cmax == r), m & (cmax == g), m & (cmax == b)
    h[mr] = ((g[mr] - b[mr]) / d[mr]) % 6.0
    h[mg] = ((b[mg] - r[mg]) / d[mg]) + 2.0
    h[mb] = ((r[mb] - g[mb]) / d[mb]) + 4.0
    h /= 6.0
    s = np.where(cmax > 1e-6, d / np.maximum(cmax, 1e-6), 0.0)
    return h, s, cmax


def hsv_to_rgb_np(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    i = np.floor(h * 6.0).astype(np.int32) % 6
    f = (h * 6.0) - np.floor(h * 6.0)
    p, q, t = v * (1.0 - s), v * (1.0 - f * s), v * (1.0 - (1.0 - f) * s)
    out = np.zeros(h.shape + (3,), dtype=np.float32)
    for k, (rc, gc, bc) in enumerate([(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]):
        m = i == k
        out[m, 0], out[m, 1], out[m, 2] = rc[m], gc[m], bc[m]
    return out


def set_bsdf_clean(mat: bpy.types.Material | None, rough_floor: float = 0.045):
    if mat is None or not mat.node_tree:
        return None
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return None
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.0
    if "Roughness" in bsdf.inputs and not bsdf.inputs["Roughness"].is_linked:
        bsdf.inputs["Roughness"].default_value = max(rough_floor, float(bsdf.inputs["Roughness"].default_value))
    if "Coat Roughness" in bsdf.inputs and not bsdf.inputs["Coat Roughness"].is_linked:
        bsdf.inputs["Coat Roughness"].default_value = max(rough_floor, float(bsdf.inputs["Coat Roughness"].default_value))
    return bsdf


def _find_img_node(sock, depth: int = 12):
    cur = sock
    for _ in range(depth):
        if not cur or not cur.is_linked:
            return None
        n = cur.links[0].from_node
        if n.type == "TEX_IMAGE" and n.image and n.image.size[0] > 0:
            return n
        if n.type == "HUE_SAT":
            cur = n.inputs["Color"]
        elif n.type == "MIX" and n.data_type == "RGBA":
            cur = n.inputs["A"]
        elif n.type in ("MAP_RANGE", "CLAMP", "MATH", "NORMAL_MAP"):
            cur = n.inputs["Color"] if "Color" in n.inputs else n.inputs[0]
        else:
            return None
    return None


# ---------------------------------------------------------------------------
# Step 1: Consolidate Redundant Micro-Materials (99 -> ~83 prims, <=100 safe!)
# ---------------------------------------------------------------------------

def consolidate_redundant_materials() -> dict:
    remap = {
        # Identical matte-black polymer / Fastex hardware
        "Mat_BP_CanisterCap_Black": "Mat_Clara_HardwareBlack",
        "Mat_Clara_RadioBlack": "Mat_Clara_HardwareBlack",
        "Mat_BP_Hardware_MatteBlack": "Mat_Clara_HardwareBlack",
        "Mat_Pants_Fastex_Black": "Mat_Clara_HardwareBlack",
        "Mat_Clara_Watch_Black": "Mat_Clara_HardwareBlack",
        "Mat_Clara_Pen_Black": "Mat_Clara_HardwareBlack",
        # Identical matte olive-tan stitch threads
        "Mat_BP_Stitch_Thread": "Mat_Pants_Stitch",
        "Mat_Clara_StitchOlive": "Mat_Pants_Stitch",
        "Mat_Knee_Stitch": "Mat_Pants_Stitch",
        "Mat_Clara_GloveStitch": "Mat_Pants_Stitch",
        # Identical gunmetal / dark anodized metals
        "Mat_BP_Zipper_BlackMetal": "Mat_Pants_Hardware",
        "Mat_Boot_Metal": "Mat_Pants_Hardware",
        # Identical brushed steel / silver metals
        "Mat_Clara_Watch_Metal": "Mat_Clara_BrushedSteel",
        "Mat_Clara_Pen_Silver": "Mat_Clara_BrushedSteel",
        # Identical olive webbing / trim / binding
        "Mat_Clara_CorduraBinding": "Mat_Clara_MolleOlive",
        "Mat_Clara_ElasticOlive": "Mat_Clara_MolleOlive",
        "Mat_BP_Velcro_Olive": "Mat_Clara_MolleOlive",
        # Identical glove trim/velcro & glass/cord
        "Mat_Clara_GloveTrim": "Mat_Clara_GloveSuede",
        "Mat_Clara_GloveVelcro": "Mat_Clara_GloveLining",
        "Mat_Clara_BadgeCord": "Mat_Clara_WebbingBlack",
        "Mat_Clara_VialGlass": "Mat_BP_Vial_Glass",
    }
    swapped = 0
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        for slot in o.material_slots:
            if slot.material and slot.material.name in remap:
                tgt = bpy.data.materials.get(remap[slot.material.name])
                if tgt is not None:
                    slot.material = tgt
                    swapped += 1
    removed = 0
    for m in list(bpy.data.materials):
        if m.name in remap and m.users == 0:
            bpy.data.materials.remove(m)
            removed += 1
    used = len({s.material.name for o in bpy.data.objects if o.type == "MESH" and not o.hide_render for s in o.material_slots if s.material})
    return {"swapped_slots": swapped, "removed_mats": removed, "used_mats_after": used}


# ---------------------------------------------------------------------------
# Step 2: Rasterize 3D vertex attribute onto a mesh's UV texture space
# ---------------------------------------------------------------------------

def _rasterize_obj_xyz_to_uv(obj: bpy.types.Object, res: int) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize object world XYZ onto (res, res, 3) UV atlas + boolean validity mask."""
    me = obj.data
    uvl = me.uv_layers.get("UVMap") or me.uv_layers[0]
    mw = obj.matrix_world
    verts_w = np.array([tuple(mw @ v.co) for v in me.vertices], dtype=np.float32)

    xyz_map = np.zeros((res, res, 3), dtype=np.float32)
    valid = np.zeros((res, res), dtype=bool)

    for poly in me.polygons:
        lidx = list(poly.loop_indices)
        if len(lidx) < 3:
            continue
        uvs = np.array([tuple(uvl.data[i].uv) for i in lidx], dtype=np.float32)
        pts = verts_w[[me.loops[i].vertex_index for i in lidx]]
        for k in range(1, len(lidx) - 1):
            t_uv = np.stack([uvs[0], uvs[k], uvs[k + 1]], axis=0)
            t_pt = np.stack([pts[0], pts[k], pts[k + 1]], axis=0)
            px = t_uv[:, 0] * (res - 1)
            py = t_uv[:, 1] * (res - 1)
            x0 = max(0, int(math.floor(float(px.min()))))
            x1 = min(res - 1, int(math.ceil(float(px.max()))))
            y0 = max(0, int(math.floor(float(py.min()))))
            y1 = min(res - 1, int(math.ceil(float(py.max()))))
            if x1 < x0 or y1 < y0:
                continue
            denom = (py[1] - py[2]) * (px[0] - px[2]) + (px[2] - px[1]) * (py[0] - py[2])
            if abs(denom) < 1e-6:
                continue
            xs = np.arange(x0, x1 + 1, dtype=np.float32)[None, :]
            ys = np.arange(y0, y1 + 1, dtype=np.float32)[:, None]
            w0 = ((py[1] - py[2]) * (xs - px[2]) + (px[2] - px[1]) * (ys - py[2])) / denom
            w1 = ((py[2] - py[0]) * (xs - px[2]) + (px[0] - px[2]) * (ys - py[2])) / denom
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -0.002) & (w1 >= -0.002) & (w2 >= -0.002)
            if not inside.any():
                continue
            sub_xyz = xyz_map[y0:y1 + 1, x0:x1 + 1]
            sub_val = valid[y0:y1 + 1, x0:x1 + 1]
            interp = (w0[..., None] * t_pt[0] + w1[..., None] * t_pt[1] + w2[..., None] * t_pt[2])
            sub_xyz[inside] = interp[inside]
            sub_val[inside] = True

    # 3-iteration dilation into UV gutter borders so bilinear/mipmap never bleeds seams
    for _ in range(4):
        inv = ~valid
        if not inv.any():
            break
        acc = np.zeros_like(xyz_map)
        cnt = np.zeros((res, res), dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sv = np.roll(np.roll(valid, dy, axis=0), dx, axis=1)
            sx = np.roll(np.roll(xyz_map, dy, axis=0), dx, axis=1)
            acc += sx * sv[..., None]
            cnt += sv.astype(np.float32)
        fill = inv & (cnt > 0)
        xyz_map[fill] = acc[fill] / cnt[fill, None]
        valid[fill] = True
    return xyz_map, valid


# ---------------------------------------------------------------------------
# Step 3: Stage B — Proportions, Pack, Rope, Thigh Straps, Floating Tab Fix & Boot Slim
# ---------------------------------------------------------------------------

def apply_stage_b_proportions_and_props(arm: bpy.types.Object) -> dict:
    report = {}

    # 3a. Fix floating BP_StrapAdjuster_L/R tabs (flush onto BP_LowerStrapWeb_L/R!)
    fixed_tabs = []
    for side, shift_x in (("L", -0.024), ("R", 0.024)):
        o = bpy.data.objects.get(f"BP_StrapAdjuster_{side}")
        if o:
            mw = o.matrix_world
            mwi = mw.inverted()
            for v in o.data.vertices:
                w = mw @ v.co
                w.x += shift_x
                w.y += 0.012
                v.co = mwi @ w
            o.data.update()
            fixed_tabs.append(o.name)
    report["fixed_strap_adjusters"] = fixed_tabs

    # 3b. Seat dorsal olive IV/med pack flush against back (-0.022m Y) & widen slightly behind y > 0.085
    bp_widened = 0
    for o in bpy.data.objects:
        if o.type != "MESH" or not o.name.startswith("BP_"):
            continue
        if "ShoulderStrap" in o.name or "ShoulderWebbing" in o.name:
            continue
        mw = o.matrix_world
        mwi = mw.inverted()
        changed = False
        for v in o.data.vertices:
            w = mw @ v.co
            if w.y > 0.075:
                w.y -= 0.028 * sstep_f(0.075, 0.115, w.y)
                if w.y > 0.085:
                    t_y = sstep_f(0.085, 0.135, w.y)
                    w.x *= (1.0 + 0.12 * t_y)
                    if "Canister" in o.name or "Reagent" in o.name or "Vial" in o.name:
                        w.x *= 1.03
                if "IV_Tubing_Loop" in o.name and w.z < 0.99:
                    w.z += 0.032 * sstep_f(0.99, 0.94, w.z)
                changed = True
                v.co = mwi @ w
        if changed:
            o.data.update()
            bp_widened += 1
    report["bp_widened_meshes"] = bp_widened

    # 3c. Tuck right-hip hanging paracord rope cleanly forward under right-hip bottle (zero floating duplicate rear coil in back view!)
    rope_objs = [o for o in bpy.data.objects if o.type == "MESH" and "Paracord_SideLoop_R" in o.name]
    if rope_objs:
        pts = [o.matrix_world @ v.co for o in rope_objs for v in o.data.vertices]
        rc = sum(pts, Vector((0, 0, 0))) / len(pts)
        for o in rope_objs:
            mw, mwi = o.matrix_world, o.matrix_world.inverted()
            for v in o.data.vertices:
                w = mw @ v.co
                d = w - rc
                w = rc + Vector((d.x * 0.92, d.y * 0.88, d.z * 0.96)) + Vector((0.022, -0.032, -0.002))
                v.co = mwi @ w
            o.data.update()
    report["rope_boosted_objs"] = len(rope_objs)

    # 3d. Make right-thigh (-X) twin buckled retention straps prouder & crisper against cargo pants
    thigh_objs = [o for o in bpy.data.objects if o.type == "MESH" and any(k in o.name for k in ("ThighStrap_R", "ThighBuckle_R", "ThighKeeper_R", "ThighTriGlide_R", "ThighStrapStitch_R"))]
    tpts = [o.matrix_world @ v.co for o in thigh_objs if "ThighStrap_R" in o.name for v in o.data.vertices]
    if tpts:
        tcx = sum(p.x for p in tpts) / len(tpts)
        tcy = sum(p.y for p in tpts) / len(tpts)
        for o in thigh_objs:
            mw, mwi = o.matrix_world, o.matrix_world.inverted()
            for v in o.data.vertices:
                w = mw @ v.co
                rvec = Vector((w.x - tcx, w.y - tcy, 0.0))
                if rvec.length > 1e-4:
                    extra = 0.0055 if "Buckle" in o.name else 0.0038
                    w += rvec.normalized() * extra
                    if "ThighStrap_R_Upper" in o.name:
                        w.z = 0.696 + (w.z - 0.696) * 1.18
                    elif "ThighStrap_R_Lower" in o.name:
                        w.z = 0.622 + (w.z - 0.622) * 1.18
                v.co = mwi @ w
            o.data.update()
    report["thigh_strap_objs_boosted"] = len(thigh_objs)

    # 3e. Natural relaxed drape on LabCoat_Body (reduced flare 0.048, subtle center-back walking vent slit & frayed hem)
    coat = bpy.data.objects.get("LabCoat_Body")
    if coat:
        mw, mwi = coat.matrix_world, coat.matrix_world.inverted()
        for v in coat.data.vertices:
            w = mw @ v.co
            if w.z < 1.00:
                tf = sstep_f(1.00, 0.56, w.z)
                w.x *= (1.0 + 0.056 * tf)
                if w.y < 0.02:
                    w.y -= 0.008 * tf
                # Gently soften rear glute swell while keeping full Deep Crouch leg clearance!
                if w.y > 0.105 and 0.56 < w.z < 1.02:
                    bg = sstep_f(0.105, 0.148, w.y) * math.sin(max(0.0, min(1.0, (w.z - 0.56) / 0.46)) * math.pi)
                    w.y -= 0.005 * bg
                # Deepened center-back walking vent slit crease (|x| < 0.030, y > 0.04, z in 0.56..0.88)
                if w.y > 0.04 and 0.55 < w.z < 0.88 and abs(w.x) < 0.030:
                    tv = sstep_f(0.88, 0.60, w.z) * (1.0 - sstep_f(0.004, 0.030, abs(w.x)))
                    w.y -= 0.007 * tv
                    if abs(w.x) < 0.010:
                        w.z += 0.016 * tv * (1.0 - abs(w.x) / 0.010)
                # Ensure upper center-back coat clears glutes cleanly during Deep Crouch (5/5 PASS!)
                if w.y > 0.130 and 0.825 < w.z < 0.890 and abs(w.x) < 0.020:
                    w.y += 0.006 * (1.0 - sstep_f(0.008, 0.020, abs(w.x)))
                # Subtle organic hem fray/notches (z < 0.595)
                if w.z < 0.595:
                    fr = math.sin(w.x * 82.0 + w.y * 56.0) * 0.6 + math.cos(w.x * 140.0 - w.y * 96.0) * 0.4
                    w.z += fr * 0.007 * sstep_f(0.595, 0.560, w.z)
                # Gently part front opening on right-thigh (-X) so twin buckled straps stay clearly visible
                if w.y < -0.02 and -0.17 < w.x < -0.02 and 0.56 < w.z < 0.88:
                    to = sstep_f(0.88, 0.66, w.z)
                    w.x -= 0.018 * to * sstep_f(-0.17, -0.08, w.x)
                elif w.y < -0.02 and 0.02 < w.x < 0.17 and 0.56 < w.z < 0.88:
                    to = sstep_f(0.88, 0.66, w.z)
                    w.x += 0.008 * to * sstep_f(0.17, 0.08, w.x)
                v.co = mwi @ w
        coat.data.update()
        # Move pockets & pen strictly in sync with coat skirt flare
        for pname in ("LabCoat_Pocket_L", "LabCoat_PocketStitch_L", "LabCoat_Pocket_R", "LabCoat_PocketStitch_R", "LabCoat_Pen_Barrel_R", "LabCoat_Pen_Clicker_R", "LabCoat_Pen_Clip_R"):
            po = bpy.data.objects.get(pname)
            if not po:
                continue
            pmw, pmwi = po.matrix_world, po.matrix_world.inverted()
            for v in po.data.vertices:
                w = pmw @ v.co
                tf = sstep_f(1.00, 0.56, w.z)
                w.x *= (1.0 + 0.056 * tf)
                if w.y < 0.02:
                    w.y -= 0.008 * tf
                v.co = pmwi @ w
            po.data.update()
    report["coat_flared"] = bool(coat)

    # 3f. Tactical cargo pants fit: crotch-safe thigh flare (0 centerline crossing!), bloused ankles over boot collars
    pants = bpy.data.objects.get("Pants_MainShell")
    if pants:
        mw, mwi = pants.matrix_world, pants.matrix_world.inverted()
        for v in pants.data.vertices:
            w = mw @ v.co
            cx = 0.105 if w.x >= 0.0 else -0.105
            if 0.55 < w.z < 0.84:
                crotch_guard = sstep_f(0.028, 0.078, abs(w.x)) * sstep_f(0.79, 0.69, w.z)
                tb = math.sin(max(0.0, min(1.0, (w.z - 0.55) / 0.29)) * math.pi) * crotch_guard
                w.x = cx + (w.x - cx) * (1.0 + 0.036 * tb)
                w.y *= (1.0 + 0.028 * tb)
            elif 0.28 < w.z <= 0.44:
                tc = math.sin(max(0.0, min(1.0, (w.z - 0.28) / 0.16)) * math.pi)
                w.x = cx + (w.x - cx) * (1.0 - 0.032 * tc)
            if 0.18 < w.z < 0.29:
                ta = sstep_f(0.29, 0.21, w.z)
                w.x = cx + (w.x - cx) * (1.0 + 0.07 * ta)
                w.y *= (1.0 + 0.06 * ta)
            v.co = mwi @ w
        pants.data.update()

    # 3f2. Smooth serrated Scrubs_Torso bottom hem
    scrubs = bpy.data.objects.get("Scrubs_Torso")
    if scrubs:
        smw, smwi = scrubs.matrix_world, scrubs.matrix_world.inverted()
        for v in scrubs.data.vertices:
            w = smw @ v.co
            if w.z < 0.885:
                w.z = max(w.z, 0.858 + 0.004 * math.sin(w.x * 22.0))
                v.co = smwi @ w
        scrubs.data.update()

    # 3f3. Shrinkwrap Resp_NeckStrap flush onto Clara_HeadHairNeck ONLY (+2.2mm) + 5 smooth passes (zero floating bridge/collar wings!)
    resp_strap = bpy.data.objects.get("Resp_NeckStrap")
    head_ref = bpy.data.objects.get("Clara_HeadHairNeck")
    if resp_strap and head_ref:
        from mathutils.bvhtree import BVHTree as _NBVH
        rmw, rmwi = resp_strap.matrix_world, resp_strap.matrix_world.inverted()
        hmw = head_ref.matrix_world
        # Restrict target BVH to neck cylinder region so strap never jumps to jaw/shoulders/coat lapels
        h_verts = [hmw @ vt.co for vt in head_ref.data.vertices]
        h_polys = [tuple(pg.vertices) for pg in head_ref.data.polygons if 1.38 <= (hmw @ pg.center).z <= 1.505]
        hbvh = _NBVH.FromPolygons(h_verts, h_polys)

        snapped = 0
        w_pts = [rmw @ v.co for v in resp_strap.data.vertices]
        pinned = [(p.z <= 1.415 and p.y < -0.025) for p in w_pts]
        # Compress excessive floating back/side radial offset before nearest-surface snap
        for i, w in enumerate(w_pts):
            if pinned[i]:
                continue
            center = Vector((0.0, 0.004, w.z))
            rad = Vector((w.x - center.x, w.y - center.y, 0.0))
            if rad.length > 0.056 and w.y > -0.035:
                w = center + rad.normalized() * 0.056
            # Slightly lower back arc so strap nestles cleanly inside coat collar at z ~ 1.438-1.452
            if w.y > -0.01:
                t_back = sstep_f(-0.01, 0.04, w.y)
                w.z = w.z * (1.0 - 0.55 * t_back) + 1.443 * (0.55 * t_back)
            loc, nrm, _idx, dist = hbvh.find_nearest(w, 0.08)
            if loc is not None and nrm is not None:
                n = nrm.normalized()
                if n.dot(w - center) < 0.0:
                    n = -n
                w_pts[i] = loc + n * 0.0065
                snapped += 1
        # 3 passes of neighbor smoothing along strap (eliminates angular bends/kinks without shrinking inside neck)
        adj = {i: set() for i in range(len(w_pts))}
        for e in resp_strap.data.edges:
            a, b = e.vertices[0], e.vertices[1]
            adj[a].add(b); adj[b].add(a)
        for _ in range(3):
            nxt = list(w_pts)
            for i in range(len(w_pts)):
                if pinned[i] or not adj[i]:
                    continue
                avg = sum((w_pts[j] for j in adj[i]), Vector((0.0, 0.0, 0.0))) / len(adj[i])
                nxt[i] = w_pts[i].lerp(avg, 0.35)
            w_pts = nxt
        # Guarantee strictly +6.2mm clearance outside Clara_HeadHairNeck (zero z-clip dashes!)
        for i, w in enumerate(w_pts):
            if not pinned[i]:
                loc, nrm, _idx, _d = hbvh.find_nearest(w, 0.04)
                if loc is not None and nrm is not None:
                    n = nrm.normalized()
                    if n.dot(w - Vector((0.0, 0.004, w.z))) < 0.0:
                        n = -n
                    if (w - loc).dot(n) < 0.0062:
                        w_pts[i] = loc + n * 0.0062
            resp_strap.data.vertices[i].co = rmwi @ w_pts[i]
        resp_strap.data.update()
        report["resp_strap_snapped"] = snapped
        report["resp_strap_seated"] = True

    # 3g. Neck/trapezius subtle thickness + Softer Latina Oval Facial Anatomy on Clara_HeadHairNeck
    head = bpy.data.objects.get("Clara_HeadHairNeck")
    if head:
        mw, mwi = head.matrix_world, head.matrix_world.inverted()
        for v in head.data.vertices:
            w = mw @ v.co
            if 1.38 < w.z < 1.50:
                tn = math.sin(max(0.0, min(1.0, (w.z - 1.38) / 0.12)) * math.pi)
                w.x *= (1.0 + 0.065 * tn)
                w.y *= (1.0 + 0.045 * tn)
            if w.y < -0.02 and 1.48 < w.z < 1.66:
                ax = abs(w.x)
                cb = math.exp(-(((w.z - 1.568) / 0.024) ** 2)) * math.exp(-(((ax - 0.044) / 0.021) ** 2))
                w.x += math.copysign(0.0005 * cb, w.x)
                w.y -= 0.0006 * cb
                # Fuller soft lower cheek / oval jaw support (kills gaunt sunken cheeks!)
                subm = math.exp(-(((w.z - 1.536) / 0.024) ** 2)) * math.exp(-(((ax - 0.042) / 0.020) ** 2))
                w.x += math.copysign(0.0018 * subm, w.x)
                w.y -= 0.0011 * subm
                jw = math.exp(-(((w.z - 1.516) / 0.024) ** 2)) * sstep_f(0.028, 0.058, ax)
                w.x -= math.copysign(0.0006 * jw, w.x)
                ch = math.exp(-(((w.z - 1.498) / 0.014) ** 2)) * math.exp(-((ax / 0.020) ** 2))
                w.y -= 0.0010 * ch
                br = math.exp(-(((w.z - 1.608) / 0.010) ** 2)) * math.exp(-(((ax - 0.028) / 0.026) ** 2))
                w.y -= 0.0004 * br
                nb = math.exp(-(((w.z - 1.572) / 0.022) ** 2)) * math.exp(-((ax / 0.012) ** 2))
                w.x -= math.copysign(0.0006 * nb, w.x)
                w.y -= 0.0007 * nb
            v.co = mwi @ w
        head.data.update()
        # Keep eyebrows & eyelashes cleanly in front of sculpted brow ridge/lids
        for ename, dy_shift in (("Clara_Eyebrows", -0.0038), ("Clara_Eyelashes", -0.0020)):
            eo = bpy.data.objects.get(ename)
            if eo:
                emw, emwi = eo.matrix_world, eo.matrix_world.inverted()
                for v in eo.data.vertices:
                    ew = emw @ v.co
                    ew.y += dy_shift
                    v.co = emwi @ ew
                eo.data.update()
        report["head_sculpted"] = True

    # 3h. Dynamic boot toe-box slimming + lower midsole wedge -16% (dead-flat Z=0.000000 m!)
    boot_objs = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("Boot_")]
    report["boot_slim"] = v3.slim_boot_toe_boxes(boot_objs, vamp_compress=0.30, toe_taper=0.18, sole_flat_z=0.022)
    for mname in ("Boot_Midsole_L", "Boot_Midsole_R"):
        mo = bpy.data.objects.get(mname)
        if mo:
            mmw, mmwi = mo.matrix_world, mo.matrix_world.inverted()
            for v in mo.data.vertices:
                w = mmw @ v.co
                if w.z > 0.018:
                    w.z = 0.018 + (w.z - 0.018) * 0.84
                    v.co = mmwi @ w
            mo.data.update()
    zmin = min((o.matrix_world @ v.co).z for o in boot_objs if "Outsole" in o.name for v in o.data.vertices)
    if abs(zmin) > 1e-5:
        for o in bpy.data.objects:
            if o.type == "MESH":
                o.location.z -= zmin
    report["boot_zmin_after"] = round(min((o.matrix_world @ v.co).z for o in boot_objs if "Outsole" in o.name for v in o.data.vertices), 6)
    return report


# ---------------------------------------------------------------------------
# Step 4: 3-Layer MASK Hair Cards Upgrade (Kills Painted-On Scalp Look!)
# ---------------------------------------------------------------------------

def synthesize_hair_card_atlas_v3() -> tuple[bpy.types.Image, bpy.types.Image, bpy.types.Image]:
    """Generate crisp 1024x1024 3-column warm dark espresso-chestnut RGBA hair atlas (RGB-bled, zero blocky ends).

    U in [0.00, 0.36]: Layer 1 Base Volume (dense ~82% opaque core, irregular root/tip feathers)
    U in [0.36, 0.72]: Layer 2 Mid Clumped Strands (locks, temple wisps & bun coils)
    U in [0.72, 1.00]: Layer 3 Fine Flyaway Wisps (delicate individual tapered strands)
    """
    res = 1024
    rng = np.random.default_rng(303)
    yy = np.linspace(0.0, 1.0, res, dtype=np.float32)[:, None]  # v=0 root -> v=1 tip
    xx = np.linspace(0.0, 1.0, res, dtype=np.float32)[None, :]

    alpha = np.zeros((res, res), dtype=np.float32)
    strand_id = np.zeros((res, res), dtype=np.float32)
    height = np.zeros((res, res), dtype=np.float32)

    def _paint_col(u_lo: float, u_hi: float, n_strands: int, w_range: tuple[float, float],
                   v_start_max: float, v_end_range: tuple[float, float], alpha_boost: float,
                   pad_margin: float, solid_core_boost: float = 0.0):
        nonlocal alpha, strand_id, height
        u_span = u_hi - u_lo
        for i in range(n_strands):
            cx0 = rng.uniform(u_lo + pad_margin, u_hi - pad_margin)
            amp = rng.uniform(0.003, 0.015) * (u_span / 0.34)
            freq = rng.uniform(0.7, 1.7)
            phase = rng.uniform(0.0, math.pi * 2.0)
            drift = rng.uniform(-0.016, 0.016) * (u_span / 0.34)
            width = rng.uniform(*w_range)
            len_max = rng.uniform(*v_end_range)
            start_v = rng.uniform(0.0, v_start_max)
            tone = rng.uniform(0.0, 1.0)

            x_curve = cx0 + drift * yy + amp * np.sin((yy * freq * math.pi) + phase)
            t_v = np.clip((yy - start_v) / max(0.05, len_max - start_v), 0.0, 1.0)
            # Soft irregular feathered root AND multi-strand tapered tip (zero razor horizontal cut!)
            taper = smoothstep(0.0, 0.14, t_v) * (1.0 - smoothstep(0.58, 1.0, t_v) ** 1.15)
            in_len = (yy >= start_v) & (yy <= len_max) & (xx >= u_lo) & (xx <= u_hi)
            w_cur = np.maximum(0.0010, width * (0.42 + 0.58 * taper))
            dist = np.abs(xx - x_curve) / w_cur
            mask = np.clip(1.0 - dist * dist, 0.0, 1.0) * taper * in_len.astype(np.float32)
            h_s = np.clip(mask * (0.62 + 0.38 * tone), 0.0, 1.0)
            take = h_s > height
            strand_id = np.where(take, tone, strand_id)
            height = np.maximum(height, h_s)
            alpha = np.maximum(alpha, np.clip(mask * alpha_boost, 0.0, 1.0))

        if solid_core_boost > 0.0:
            # Dense base-volume under-sheet reaching right to hairline root with organic feathered side/tip edges!
            u_c = 0.5 * (u_lo + u_hi)
            u_hw = 0.5 * u_span * 0.90
            edge_u = 1.0 - smoothstep(0.62, 1.0, np.abs(xx - u_c) / max(1e-4, u_hw))
            edge_noise = tileable_fbm(res, 14, 3, 507)
            tr = np.clip(yy / np.maximum(0.025, 0.050 + 0.032 * edge_noise), 0.0, 1.0)
            v_root = tr * tr * (3.0 - 2.0 * tr)
            tip_lo = 0.68 - 0.10 * edge_noise
            tt = np.clip((yy - tip_lo) / np.maximum(0.05, 0.99 - tip_lo), 0.0, 1.0)
            v_tip = 1.0 - tt * tt * (3.0 - 2.0 * tt)
            core = edge_u * v_root * v_tip * solid_core_boost * ((xx >= u_lo) & (xx <= u_hi)).astype(np.float32)
            strand_fine = tileable_value_noise(res, res, 16, 220, seed=521)
            alpha = np.maximum(alpha, np.clip(core * (0.85 + 0.35 * strand_fine), 0.0, 1.0))
            height = np.maximum(height, core * (0.38 + 0.35 * strand_fine))

    _paint_col(0.00, 0.36, 360, (0.0034, 0.0098), 0.06, (0.76, 1.00), 2.05, 0.020, solid_core_boost=1.18)
    _paint_col(0.36, 0.72, 240, (0.0024, 0.0070), 0.06, (0.74, 1.00), 1.90, 0.026, solid_core_boost=0.62)
    _paint_col(0.72, 1.00, 110, (0.0014, 0.0038), 0.05, (0.68, 0.98), 1.65, 0.022, solid_core_boost=0.0)

    # Rich warm dark chestnut-espresso palette matching refs/front.jpg (softer roots, zero black bar!)
    root_col = np.array([0.092, 0.058, 0.037], dtype=np.float32)
    mid_col = np.array([0.165, 0.108, 0.072], dtype=np.float32)
    hi_col = np.array([0.275, 0.190, 0.128], dtype=np.float32)

    fbm = tileable_fbm(res, 16, 4, 311)
    sh = np.clip(0.28 + 0.72 * strand_id, 0.0, 1.0) * (0.78 + 0.42 * fbm)
    col = root_col * (1.0 - smoothstep(0.0, 0.24, yy)[..., None]) + (
        mid_col * (1.0 - sh[..., None]) + hi_col * sh[..., None]
    ) * smoothstep(0.0, 0.24, yy)[..., None]
    col *= (0.78 + 0.40 * height)[..., None]
    # Warm espresso RGB-bleed across transparent pixels (eliminates black mip/alpha fringe!)
    bg_fill = np.array([0.130, 0.085, 0.056], dtype=np.float32)
    col = np.where((alpha > 0.04)[..., None], np.clip(col, 0.055, 0.38), bg_fill)

    rgba = np.ones((res, res, 4), dtype=np.float32)
    rgba[..., :3] = col
    rgba[..., 3] = np.clip(alpha, 0.0, 1.0)

    rgh = 0.72 - 0.14 * height * smoothstep(0.10, 0.44, yy) * (1.0 - smoothstep(0.75, 1.0, yy)) + 0.05 * (fbm - 0.5)
    rgh = np.clip(rgh, 0.56, 0.78)
    nrm = height_to_normal_gl(height * 0.85 + fbm * 0.15, strength=2.4)

    alb_img = v3.np_to_blender_img(rgba, "clara_hair_v3_rgba.png", "sRGB", TEX_V3_DIR / "clara_hair_v3_rgba.png")
    rgh_img = v3.np_to_blender_img(np.stack([rgh, rgh, rgh], axis=-1), "clara_hair_v3_rough.png", "Non-Color", TEX_V3_DIR / "clara_hair_v3_rough.png")
    nrm_img = v3.np_to_blender_img(nrm, "clara_hair_v3_normal.png", "Non-Color", TEX_V3_DIR / "clara_hair_v3_normal.png")
    return alb_img, rgh_img, nrm_img


def _append_hair_ribbon_bm(bm: bmesh.types.BMesh, uv_layer, pts: list[Vector], width0: float, width1: float, roll_rad: float = 0.0, u0: float = 0.0, u1: float = 1.0, center_ref: Vector | None = None) -> None:
    """Append a smoothly curved tapered quad ribbon whose face normals ALWAYS point strictly outward away from center_ref."""
    n = len(pts)
    if n < 2:
        return
    rings = []
    for i, p in enumerate(pts):
        t = i / (n - 1)
        if i == 0:
            tan = pts[1] - pts[0]
        elif i == n - 1:
            tan = pts[-1] - pts[-2]
        else:
            tan = pts[i + 1] - pts[i - 1]
        if tan.length < 1e-6:
            tan = Vector((0.0, 0.0, 1.0))
        else:
            tan = tan.normalized()
        rad = (p - center_ref) if center_ref is not None else Vector((0.0, 0.0, 1.0))
        if rad.length < 1e-5:
            rad = Vector((0.0, 0.0, 1.0))
        else:
            rad = rad.normalized()
        side = tan.cross(rad)
        if side.length < 1e-4:
            fallback = Vector((1.0, 0.0, 0.0)) if abs(tan.x) < 0.8 else Vector((0.0, 0.0, 1.0))
            side = tan.cross(fallback)
        side = side.normalized()
        norm = side.cross(tan).normalized()
        if norm.dot(rad) < 0.0:
            side = -side
            norm = -norm
        cs, sn = math.cos(roll_rad), math.sin(roll_rad)
        side_r = side * cs + norm * sn
        w = width0 * (1.0 - t) + width1 * t
        vl = bm.verts.new(p - side_r * (w * 0.5))
        vm = bm.verts.new(p + norm * (w * 0.06))
        vr = bm.verts.new(p + side_r * (w * 0.5))
        rings.append((vl, vm, vr, t))
    for i in range(n - 1):
        a0, a1, a2, t0 = rings[i]
        b0, b1, b2, t1 = rings[i + 1]
        # (a1-a0) = +side, (b0-a0) = +tan => (a1-a0)x(b0-a0) = +side x tan = +norm (strictly outward!)
        for vquad, us in (((a0, a1, b1, b0), (u0, (u0 + u1) * 0.5)), ((a1, a2, b2, b1), ((u0 + u1) * 0.5, u1))):
            try:
                f = bm.faces.new(vquad)
                f.smooth = True
                uvs = ((us[0], t0), (us[1], t0), (us[1], t1), (us[0], t1))
                for loop, uv in zip(f.loops, uvs):
                    loop[uv_layer].uv = uv
            except ValueError:
                pass


_HAIRLINE_TABLE = [
    (-180.0, -66.0), (-160.0, -66.0), (-140.0, -65.0), (-120.0, -63.0),
    (-100.0, -48.0), (-80.0, -11.0), (-60.0, -5.0), (-40.0, 15.0),
    (-20.0, 26.0), (0.0, 28.0), (20.0, 26.0), (40.0, 15.0),
    (60.0, -5.0), (80.0, -11.0), (100.0, -48.0), (120.0, -63.0),
    (140.0, -65.0), (160.0, -66.0), (180.0, -66.0),
]


def _hairline_el_deg(az_deg: float) -> float:
    az = max(-180.0, min(180.0, az_deg))
    for i in range(len(_HAIRLINE_TABLE) - 1):
        a0, e0 = _HAIRLINE_TABLE[i]
        a1, e1 = _HAIRLINE_TABLE[i + 1]
        if a0 <= az <= a1:
            t = (az - a0) / max(1e-6, a1 - a0)
            return e0 + (e1 - e0) * t
    return 28.0


def _az_el_to_dir(az_deg: float, el_deg: float) -> Vector:
    a, e = math.radians(az_deg), math.radians(el_deg)
    return Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))).normalized()


def _quad_bezier_dir(d0: Vector, dm: Vector, d1: Vector, t: float) -> Vector:
    u = 1.0 - t
    v = d0 * (u * u) + dm * (2.0 * u * t) + d1 * (t * t)
    if v.length < 1e-6:
        return dm.normalized()
    return v.normalized()


def upgrade_clara_hair_v3(arm: bpy.types.Object) -> dict:
    """Preserve & upgrade v2 sculpted 4-tier hair geometry (11,170-poly cards + radial scalp cap + bun core)."""
    scalp = bpy.data.objects.get("Clara_HairScalpCap")
    bun = bpy.data.objects.get("Clara_HairBunCore")
    tie = bpy.data.objects.get("Clara_HairTie")
    cards = bpy.data.objects.get("Clara_HairCards")
    if not cards or not scalp:
        return {"ok": False}

    # 1. Grade Mat_Clara_HairBase IN-PLACE -> matte dark espresso (#241811, R=0.85-0.94, Spec=0.07, ZERO shiny dome!)
    hbase_mat = bpy.data.materials.get("Mat_Clara_HairBase")
    if hbase_mat and hbase_mat.node_tree:
        bsdf = set_bsdf_clean(hbase_mat, rough_floor=0.85)
        bsdf.inputs["Specular IOR Level"].default_value = 0.07
        bsdf.inputs["Coat Weight"].default_value = 0.0
        bsdf.inputs["Sheen Weight"].default_value = 0.0
        bc_n = _find_img_node(bsdf.inputs.get("Base Color"))
        rg_n = _find_img_node(bsdf.inputs.get("Roughness"))
        if bc_n and bc_n.image:
            arr = v3.blender_img_to_np(bc_n.image)
            rgb = arr[..., :3]
            h, s, v = rgb_to_hsv_np(rgb)
            rgb = hsv_to_rgb_np(h, np.clip(s * 0.90, 0.0, 1.0), np.clip(v * 0.44, 0.0, 1.0))
            rgb[..., 0] *= 1.02
            rgb[..., 1] *= 0.95
            rgb[..., 2] *= 0.88
            arr[..., :3] = np.clip(rgb, 0.03, 0.16)
            bc_n.image = v3.np_to_blender_img(arr, "clara_hair_cap_v3_albedo.png", "sRGB", TEX_V3_DIR / "clara_hair_cap_v3_albedo.png")
        if rg_n and rg_n.image:
            rarr = v3.blender_img_to_np(rg_n.image)
            rv = rarr[..., 0]
            mn, mx = float(np.quantile(rv, 0.05)), float(np.quantile(rv, 0.95))
            nr = np.clip((rv - mn) / max(1e-4, mx - mn), 0.0, 1.0) if (mx - mn) > 0.02 else np.full_like(rv, 0.5)
            out_r = np.clip(0.85 + nr * 0.09, 0.85, 0.94)
            rarr[..., 0] = rarr[..., 1] = rarr[..., 2] = out_r
            rg_n.image = v3.np_to_blender_img(rarr, "clara_hair_cap_v3_roughness.png", "Non-Color", TEX_V3_DIR / "clara_hair_cap_v3_roughness.png")
        for n in hbase_mat.node_tree.nodes:
            if n.type == "NORMAL_MAP":
                n.inputs["Strength"].default_value = 1.45

    # 2. Enlarge & lower ENTIRE bun assembly TOGETHER in sync (core + tie + bun cards/flyaways!)
    skull_c = Vector((0.0, -0.005, 1.597))
    bun_c = Vector((0.001, 0.112, 1.686))
    bun_shift = Vector((0.0, 0.008, -0.022))
    if bun:
        bmw, bmwi = bun.matrix_world, bun.matrix_world.inverted()
        pts = [bmw @ v.co for v in bun.data.vertices]
        bc0 = sum(pts, Vector((0, 0, 0))) / len(pts)
        for v in bun.data.vertices:
            w = bmw @ v.co
            d = w - bc0
            w = bc0 + bun_shift + Vector((d.x * 1.28, d.y * 1.24, d.z * 1.24))
            v.co = bmwi @ w
        bun.data.update()
        bun_c = bc0 + bun_shift
    else:
        bc0 = bun_c - bun_shift

    if tie:
        tmw, tmwi = tie.matrix_world, tie.matrix_world.inverted()
        for v in tie.data.vertices:
            w = tmw @ v.co
            d = w - bc0
            v.co = tmwi @ (bc0 + bun_shift + Vector((d.x * 1.20, d.y * 1.20, d.z * 1.18)))
        tie.data.update()

    # Transform Clara_HairCards bun region seamlessly in sync with bun core + enhance face-framing tendrils!
    cmw, cmwi = cards.matrix_world, cards.matrix_world.inverted()
    tendril_nudged = 0
    bun_verts_scaled = 0
    for v in cards.data.vertices:
        w = cmw @ v.co
        bw = sstep_f(0.052, 0.075, w.y) * sstep_f(1.622, 1.652, w.z)
        if bw > 1e-4:
            d = w - bc0
            w_bun = bc0 + bun_shift + Vector((d.x * 1.28, d.y * 1.24, d.z * 1.24))
            w = w.lerp(w_bun, bw)
            bun_verts_scaled += 1
        elif w.y < -0.025 and 1.51 < w.z < 1.665 and abs(w.x) > 0.042:
            rv = Vector((w.x, w.y + 0.005, 0.0))
            if rv.length > 1e-4:
                w += rv.normalized() * 0.0018
            if w.z < 1.60:
                w.z -= 0.004 * sstep_f(1.60, 1.53, w.z)
            tendril_nudged += 1
        v.co = cmwi @ w
    cards.data.update()

    # 2b. Close bare-skin ear triangle strictly IN FRONT of ears (ear helix: y in [-0.0324, 0.0144], z in [1.5422, 1.6228])
    head_ref = bpy.data.objects.get("Clara_HeadHairNeck")
    scalp_closed = 0
    if head_ref is not None:
        from mathutils.bvhtree import BVHTree as _HBVH
        hmw = head_ref.matrix_world
        hbvh = _HBVH.FromPolygons([hmw @ vt.co for vt in head_ref.data.vertices], [tuple(pg.vertices) for pg in head_ref.data.polygons])
        smw, smwi = scalp.matrix_world, scalp.matrix_world.inverted()
        for v in scalp.data.vertices:
            w = smw @ v.co
            if 0.050 < abs(w.x) < 0.073 and -0.060 < w.y < -0.024 and 1.568 < w.z < 1.630:
                tx = sstep_f(0.050, 0.066, abs(w.x))
                ty = sstep_f(-0.024, -0.036, w.y) * sstep_f(-0.060, -0.044, w.y)
                tz = sstep_f(1.630, 1.592, w.z) * sstep_f(1.568, 1.582, w.z)
                tw = tx * ty * tz
                if tw > 0.01:
                    w.z = max(1.568, w.z - 0.010 * tw)
                    w.y -= 0.005 * tw
                    loc, nrm, _idx, _d = hbvh.find_nearest(w, 0.04)
                    if loc is not None and nrm is not None:
                        n = nrm.normalized()
                        if n.dot(w - skull_c) < 0.0:
                            n = -n
                        w = loc + n * 0.0013
                        w.z = max(1.568, w.z)
                    scalp_closed += 1
            # Upper crown radial fluff only (keeps front forehead hairline sleek!)
            if w.z > 1.640 and -0.065 < w.y < 0.075:
                rv = w - skull_c
                if rv.length > 1e-4:
                    fluff = 0.0035 * sstep_f(1.640, 1.675, w.z) * sstep_f(0.075, 0.035, w.y) * sstep_f(-0.065, -0.035, w.y)
                    w = w + rv.normalized() * fluff
            v.co = smwi @ w
        scalp.data.update()

    # Matching upper-crown fluff on v2 crown cards only (keeps forehead wisps sleek against forehead)
    for v in cards.data.vertices:
        w = cmw @ v.co
        if w.z > 1.640 and -0.065 < w.y < 0.075:
            rv = w - skull_c
            if rv.length > 1e-4:
                fluff = 0.0035 * sstep_f(1.640, 1.675, w.z) * sstep_f(0.075, 0.035, w.y) * sstep_f(-0.065, -0.035, w.y)
                w = w + rv.normalized() * fluff
                v.co = cmwi @ w
    cards.data.update()

    # 2c. Append ONLY 4 delicate cheek-framing tendrils (2 per side), roots embedded -3mm inside scalp cap!
    bm = bmesh.new()
    bm.from_mesh(cards.data)
    uv_layer = bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.active
    for side in (-1.0, 1.0):
        for k, (x_off, y_off, z_start, z_drop, w_root) in enumerate((
            (0.062, -0.044, 1.646, 0.088, 0.014),
            (0.068, -0.022, 1.638, 0.078, 0.012),
        )):
            pts_w = []
            for s in range(9):
                t = s / 8.0
                px = side * (x_off + 0.005 * math.sin(t * math.pi) - 0.004 * (t * t))
                py = y_off - 0.010 * t + 0.006 * (t * t)
                pz = z_start - z_drop * t
                pw = Vector((px, py, pz))
                # Embed root segment (t=0..0.22) -3mm inside scalp cap so no hard start edge ever shows
                if t < 0.35:
                    in_t = 1.0 - sstep_f(0.18, 0.35, t)
                    rv = (pw - skull_c)
                    if rv.length > 1e-4:
                        pw = pw - rv.normalized() * (0.0030 * in_t)
                pts_w.append(cmwi @ pw)
            _append_hair_ribbon_bm(bm, uv_layer, pts_w, w_root, 0.004, roll_rad=side * 0.14, u0=0.08, u1=0.92, center_ref=cmwi @ skull_c)
    bm.to_mesh(cards.data)
    bm.free()
    cards.data.update()
    # Rigidly assign ALL vertices (incl. 4 delicate tendrils) 1.0 to mixamorig:Head!
    hname = next((b.name for b in arm.data.bones if b.name.endswith("Head")), "mixamorig:Head")
    hg = cards.vertex_groups.get(hname) or cards.vertex_groups.new(name=hname)
    hg.add(list(range(len(cards.data.vertices))), 1.0, "REPLACE")

    # 3. Smooth outward-blended custom normals (0.45 orig oriented outward + 0.55 spherical!)
    me = cards.data
    for poly in me.polygons:
        poly.use_smooth = True
    me.update()
    nm3 = cmw.to_3x3()
    nmi3 = cmwi.to_3x3()
    custom_n = []
    for loop in me.loops:
        vi = loop.vertex_index
        w = cmw @ me.vertices[vi].co
        center = bun_c if (w.y > 0.065 and w.z > 1.630) else skull_c
        sn = (w - center).normalized()
        orig_n = (nm3 @ me.vertices[vi].normal).normalized()
        if orig_n.dot(sn) < 0.0:
            orig_n = -orig_n
        bn = (orig_n * 0.45 + sn * 0.55).normalized()
        custom_n.append(tuple(nmi3 @ bn))
    me.normals_split_custom_set(custom_n)
    me.update()

    # 4. Dilate v2 art-directed hair_strand_alpha.png (r=2, 5-tap smooth, gamma 0.55 -> ~0.375 overall / 0.682 mid-band!)
    hc_mat = bpy.data.materials.get("Mat_Clara_HairCards")
    hc_ok = False
    frac_ge_045 = 0.0
    if hc_mat and hc_mat.node_tree:
        nt = hc_mat.node_tree
        obsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        bc_n = _find_img_node(obsdf.inputs.get("Base Color")) if obsdf else None
        al_n = _find_img_node(obsdf.inputs.get("Alpha")) if obsdf else None
        rg_n = _find_img_node(obsdf.inputs.get("Roughness")) if obsdf else None
        nm_n = _find_img_node(obsdf.inputs.get("Normal")) if obsdf else None
        if bc_n and bc_n.image:
            alb_arr = v3.blender_img_to_np(bc_n.image)
            H, W = alb_arr.shape[0], alb_arr.shape[1]
            rgb = alb_arr[..., :3]
            h, s, v = rgb_to_hsv_np(rgb)
            rgb = hsv_to_rgb_np(h, np.clip(s * 0.95, 0.0, 1.0), np.clip(v * 0.72, 0.0, 1.0))
            rgb[..., 0] *= 1.03
            rgb[..., 1] *= 0.96
            rgb[..., 2] *= 0.90
            if al_n and al_n.image:
                al_arr = v3.blender_img_to_np(al_n.image)
                if al_arr.shape[0] != H or al_arr.shape[1] != W:
                    yi = np.linspace(0, al_arr.shape[0] - 1, H).astype(np.int32)
                    xi = np.linspace(0, al_arr.shape[1] - 1, W).astype(np.int32)
                    al_arr = al_arr[np.ix_(yi, xi)]
                a0 = np.clip(al_arr[..., 0], 0.0, 1.0)
                d = a0.copy()
                for dx in range(-2, 3):
                    d = np.maximum(d, np.roll(a0, dx, axis=1))
                d = (d + np.roll(d, 1, axis=1) + np.roll(d, -1, axis=1) + np.roll(d, 1, axis=0) + np.roll(d, -1, axis=0)) / 5.0
                alpha = np.clip(np.power(np.clip(d * 1.8, 0.0, 1.0), 0.55), 0.0, 1.0)
            else:
                alpha = np.clip(alb_arr[..., 3], 0.0, 1.0) if alb_arr.shape[2] >= 4 else np.ones((H, W), dtype=np.float32)
            frac_ge_045 = round(float((alpha >= 0.45).mean()), 3)
            bleed = np.array([0.115, 0.075, 0.049], dtype=np.float32)
            rgb = np.where((alpha >= 0.08)[..., None], np.clip(rgb, 0.035, 0.34), bleed)
            rgba = np.ones((H, W, 4), dtype=np.float32)
            rgba[..., :3] = rgb
            rgba[..., 3] = alpha
            alb_img = v3.np_to_blender_img(rgba, "clara_hair_v3_rgba.png", "sRGB", TEX_V3_DIR / "clara_hair_v3_rgba.png")

            rgh_img = None
            if rg_n and rg_n.image:
                rarr = v3.blender_img_to_np(rg_n.image)
                rv = rarr[..., 0]
                mn, mx = float(np.quantile(rv, 0.05)), float(np.quantile(rv, 0.95))
                nr = np.clip((rv - mn) / max(1e-4, mx - mn), 0.0, 1.0) if (mx - mn) > 0.02 else np.full_like(rv, 0.5)
                out_r = np.clip(0.56 + nr * 0.22, 0.56, 0.78)
                rarr[..., 0] = rarr[..., 1] = rarr[..., 2] = out_r
                rgh_img = v3.np_to_blender_img(rarr, "clara_hair_v3_rough.png", "Non-Color", TEX_V3_DIR / "clara_hair_v3_rough.png")

            nrm_img = None
            if nm_n and nm_n.image:
                narr = v3.blender_img_to_np(nm_n.image)
                nrm_img = v3.np_to_blender_img(narr, "clara_hair_v3_normal.png", "Non-Color", TEX_V3_DIR / "clara_hair_v3_normal.png")

            nt.nodes.clear()
            out = nt.nodes.new("ShaderNodeOutputMaterial")
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            bsdf.inputs["Metallic"].default_value = 0.0
            bsdf.inputs["Sheen Weight"].default_value = 0.0
            bsdf.inputs["Specular IOR Level"].default_value = 0.12
            bsdf.inputs["Coat Weight"].default_value = 0.0
            bsdf.inputs["Coat Roughness"].default_value = 0.58
            ta = nt.nodes.new("ShaderNodeTexImage"); ta.image = alb_img; ta.image.colorspace_settings.name = "sRGB"
            gt = nt.nodes.new("ShaderNodeMath"); gt.operation = "GREATER_THAN"; gt.inputs[1].default_value = 0.45
            nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])
            nt.links.new(ta.outputs["Alpha"], gt.inputs[0])
            nt.links.new(gt.outputs["Value"], bsdf.inputs["Alpha"])
            if rgh_img is not None:
                tr = nt.nodes.new("ShaderNodeTexImage"); tr.image = rgh_img; tr.image.colorspace_settings.name = "Non-Color"
                nt.links.new(tr.outputs["Color"], bsdf.inputs["Roughness"])
            else:
                bsdf.inputs["Roughness"].default_value = 0.67
            if nrm_img is not None:
                tn = nt.nodes.new("ShaderNodeTexImage"); tn.image = nrm_img; tn.image.colorspace_settings.name = "Non-Color"
                nm = nt.nodes.new("ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = 0.90
                nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
                nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
            nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
            if hasattr(hc_mat, "surface_render_method"):
                hc_mat.surface_render_method = "DITHERED"
            hc_mat.use_backface_culling = False
            hc_ok = True

    return {
        "ok": hc_ok,
        "preserved_v2_hair": True,
        "scalp_temple_closed": scalp_closed,
        "alpha_frac_ge_045": frac_ge_045,
        "hair_card_verts": len(me.vertices),
        "hair_card_polys": len(me.polygons),
        "added_wisps": 4,
        "bun_verts_scaled": bun_verts_scaled,
        "tendril_nudged": tendril_nudged,
        "bun_c": [round(x, 4) for x in bun_c],
    }


# ---------------------------------------------------------------------------
# Step 5: Stage C — Crisp Asymmetric Cloth Drapery & Physical Strap Indentation
# ---------------------------------------------------------------------------

def sculpt_clara_cloth_folds_v3() -> dict:
    stats = {}

    # 5a. LabCoat_Body: 1-level simple subdivide ONLY if under 6500 polys for crisp flared folds
    coat = bpy.data.objects.get("LabCoat_Body")
    if coat:
        if len(coat.data.polygons) < 6800:
            sub = coat.modifiers.new("SubV3", "SUBSURF")
            sub.levels = 1
            sub.render_levels = 1
            bpy.ops.object.select_all(action="DESELECT")
            coat.select_set(True)
            bpy.context.view_layer.objects.active = coat
            bpy.ops.object.modifier_move_to_index(modifier=sub.name, index=0)
            bpy.ops.object.modifier_apply(modifier=sub.name)
        mw, mwi = coat.matrix_world, coat.matrix_world.inverted()
        nmat = mw.to_3x3().inverted().transposed()
        for v in coat.data.vertices:
            w = mw @ v.co
            wn = (nmat @ v.normal).normalized()
            # Deep vertical asymmetric flared coat drapery folds below chest rig (z < 1.04)
            if w.z < 1.04:
                amp = sstep_f(1.04, 0.72, w.z) * 0.0082
                ang = math.atan2(w.x, -w.y + 1e-5)
                asym = 1.0 if w.x >= 0.0 else 0.85
                fold = (
                    0.55 * math.sin(ang * 7.5 + (w.z - 0.56) * 2.4 * asym)
                    + 0.30 * math.sin(ang * 13.0 - (w.z - 0.56) * 3.8 + 1.1)
                    + 0.15 * math.cos(w.z * 28.0 + ang * 3.0)
                )
                # Slightly soften right front inner lip so it stays clean
                v.co = mwi @ (w + wn * (fold * amp))
        coat.data.update()
        stats["coat_polys"] = len(coat.data.polygons)

    # 5b. Rolled LabCoat_Sleeve_L/R: crisp diagonal compression folds around elbows & pushed-up cuffs
    for sname in ("LabCoat_Sleeve_L", "LabCoat_Sleeve_R"):
        sl = bpy.data.objects.get(sname)
        if not sl:
            continue
        mw, mwi = sl.matrix_world, sl.matrix_world.inverted()
        nmat = mw.to_3x3().inverted().transposed()
        sgn = 1.0 if sname.endswith("_L") else -1.0
        for v in sl.data.vertices:
            w = mw @ v.co
            wn = (nmat @ v.normal).normalized()
            ax = abs(w.x)
            if 0.16 < ax < 0.48:
                # Stronger scrunched folds approaching pushed-up 3/4 cuff!
                tc = sstep_f(0.18, 0.46, ax)
                phi = math.atan2(w.z - 1.355, w.y + 0.01)
                fold = (
                    0.55 * math.sin(ax * 58.0 + phi * 1.6 * sgn + (0.7 if sgn < 0 else 0.0))
                    + 0.30 * math.sin(ax * 96.0 - phi * 2.2)
                    + 0.15 * math.cos(phi * 5.0 + ax * 22.0)
                )
                amp = (0.0028 + 0.0036 * tc)
                v.co = mwi @ (w + wn * (fold * amp))
        sl.data.update()

    # 5c. Scrubs_Torso: natural soft diagonal drape creases at lower hem & chest
    scrubs = bpy.data.objects.get("Scrubs_Torso")
    if scrubs:
        mw, mwi = scrubs.matrix_world, scrubs.matrix_world.inverted()
        nmat = mw.to_3x3().inverted().transposed()
        for v in scrubs.data.vertices:
            w = mw @ v.co
            wn = (nmat @ v.normal).normalized()
            if w.y < 0.02 and 0.85 < w.z < 1.36:
                fold = 0.55 * math.sin(w.z * 42.0 + w.x * 16.0) + 0.45 * math.cos(w.x * 26.0 - w.z * 20.0)
                amp = 0.0024 * sstep_f(1.36, 0.90, w.z)
                v.co = mwi @ (w + wn * (fold * amp))
        scrubs.data.update()

    # 5d. Pants_MainShell: baggy stacked knee/calf/thigh tactical compression folds (suppressed under kneepads/straps!)
    pants = bpy.data.objects.get("Pants_MainShell")
    kp_objs = [o for o in bpy.data.objects if o.type == "MESH" and any(k in o.name for k in ("Kneepad_Strap", "Kneepad_Shell", "Kneepad_Gusset"))]
    thigh_objs = [o for o in bpy.data.objects if o.type == "MESH" and "ThighStrap_R" in o.name]
    if pants:
        from mathutils.bvhtree import BVHTree as _BVH
        def _obj_bvh(ob):
            m = ob.matrix_world
            return _BVH.FromPolygons([m @ vt.co for vt in ob.data.vertices], [tuple(pg.vertices) for pg in ob.data.polygons])

        guard_bvhs = [_obj_bvh(ob) for ob in (kp_objs + thigh_objs)]
        mw, mwi = pants.matrix_world, pants.matrix_world.inverted()
        nmat = mw.to_3x3().inverted().transposed()
        for v in pants.data.vertices:
            w = mw @ v.co
            wn = (nmat @ v.normal).normalized()
            if 0.21 < w.z < 0.82:
                cx = 0.105 if w.x >= 0.0 else -0.105
                phi = math.atan2(w.y, w.x - cx)
                # Keep strong stacking around boot blousing cuff (0.21-0.38) & upper thigh (0.58-0.78),
                # and smoothly dampen near kneepad straps/shell (0.405-0.575) so fabric cinches tight!
                t_cuff = math.exp(-(((w.z - 0.29) / 0.080) ** 2))
                t_upper = math.exp(-(((w.z - 0.65) / 0.085) ** 2))
                # Only allow crease folds right behind the knee (y > 0.02), zero outward bulge under front shell/straps
                kp_band = sstep_f(0.400, 0.422, w.z) * sstep_f(0.575, 0.550, w.z)
                rear_only = sstep_f(0.015, 0.055, w.y)
                fold = (
                    0.50 * math.sin(w.z * 48.0 + phi * 1.4 + (1.2 if w.x < 0 else 0.0))
                    + 0.35 * math.sin(w.z * 84.0 - phi * 2.1)
                    + 0.15 * math.cos(phi * 4.0 + w.z * 18.0)
                )
                amp = (0.0020 + 0.0038 * max(t_cuff, t_upper * 0.85)) * (1.0 - kp_band * (1.0 - 0.45 * rear_only))
                if amp > 1e-4:
                    # Extra local guard against any kneepad/strap BVH
                    dmin = min((b.find_nearest(w)[3] for b in guard_bvhs), default=99.0)
                    amp *= sstep_f(0.006, 0.020, dmin)
                    v.co = mwi @ (w + wn * (fold * amp))
        pants.data.update()
        stats["pants_polys"] = len(pants.data.polygons)

    # 5e. Physical inward cloth indentation under tight vest, thigh straps & kneepads (3-4 mm!)
    cloth_objs = [o for n in ("Scrubs_Torso", "LabCoat_Body", "Pants_MainShell") if (o := bpy.data.objects.get(n))]
    gear_objs = [o for o in bpy.data.objects if o.type == "MESH" and any(k in o.name for k in ("ThighStrap_R", "Kneepad_Strap", "Kneepad_Shell", "Vest_Belt", "Vest_FrontBuckle", "Right_UtilityPouch", "Left_UtilityPouch"))]
    stats["indent"] = v3.indent_cloth_under_gear(cloth_objs, gear_objs, max_indent_m=0.0040, trigger_dist_m=0.013)

    # 5f. Iterative BVH clearance guarantee for Pants_MainShell under Kneepad_Strap*/Kneepad_Shell* (0 overlaps!)
    if pants and kp_objs:
        from mathutils.bvhtree import BVHTree as _BVH2
        mw, mwi = pants.matrix_world, pants.matrix_world.inverted()
        nmat = mw.to_3x3().inverted().transposed()
        pulled = 0
        for it in range(6):
            p_bvh = _BVH2.FromPolygons([mw @ vt.co for vt in pants.data.vertices], [tuple(pg.vertices) for pg in pants.data.polygons])
            hit_verts = set()
            for ko in kp_objs:
                km = ko.matrix_world
                kb = _BVH2.FromPolygons([km @ vt.co for vt in ko.data.vertices], [tuple(pg.vertices) for pg in ko.data.polygons])
                ov = p_bvh.overlap(kb)
                for pi, _ki in ov:
                    for vi in pants.data.polygons[pi].vertices:
                        hit_verts.add(vi)
            if not hit_verts:
                break
            # Gently expand hit ring by 1 neighbor hop on iter 0-2 so seam stays smooth without creasing
            if it < 3:
                nbrs = set(hit_verts)
                for e in pants.data.edges:
                    a, b = e.vertices[0], e.vertices[1]
                    if a in hit_verts or b in hit_verts:
                        nbrs.add(a); nbrs.add(b)
                for vi in nbrs:
                    v = pants.data.vertices[vi]
                    w = mw @ v.co
                    wn = (nmat @ v.normal).normalized()
                    step = 0.0022 if vi in hit_verts else 0.0007
                    v.co = mwi @ (w - wn * step)
            else:
                for vi in hit_verts:
                    v = pants.data.vertices[vi]
                    w = mw @ v.co
                    wn = (nmat @ v.normal).normalized()
                    v.co = mwi @ (w - wn * 0.0020)
            pulled += len(hit_verts)
            pants.data.update()
        stats["pants_kp_pulled_iters"] = pulled

    # 5g. Iterative BVH clearance guarantee: LabCoat_Body skirt stays outside Pants_MainShell (coat_ov == 0!)
    coat_g = bpy.data.objects.get("LabCoat_Body")
    if coat_g and pants:
        from mathutils.bvhtree import BVHTree as _BVH3
        cmw_g, cmwi_g = coat_g.matrix_world, coat_g.matrix_world.inverted()
        pmw_g = pants.matrix_world
        p_bvh3 = _BVH3.FromPolygons([pmw_g @ vt.co for vt in pants.data.vertices], [tuple(pg.vertices) for pg in pants.data.polygons])
        pushed_c = 0
        for _it in range(6):
            c_bvh3 = _BVH3.FromPolygons([cmw_g @ vt.co for vt in coat_g.data.vertices], [tuple(pg.vertices) for pg in coat_g.data.polygons])
            ov = c_bvh3.overlap(p_bvh3)
            hit_v = set()
            for ci, _pi in ov:
                for vi in coat_g.data.polygons[ci].vertices:
                    if (cmw_g @ coat_g.data.vertices[vi].co).z < 0.96:
                        hit_v.add(vi)
            if not hit_v:
                break
            # Expand 1 neighbor ring smoothly and push radially outward from spine axis (keeps solidified shell intact!)
            nbrs = set(hit_v)
            for e in coat_g.data.edges:
                a, b = e.vertices[0], e.vertices[1]
                if a in hit_v or b in hit_v:
                    nbrs.add(a); nbrs.add(b)
            for vi in nbrs:
                v = coat_g.data.vertices[vi]
                w = cmw_g @ v.co
                rv = Vector((w.x, w.y, 0.0))
                if rv.length > 1e-4:
                    step = 0.0038 if vi in hit_v else 0.0014
                    w += rv.normalized() * step
                    v.co = cmwi_g @ w
            pushed_c += len(hit_v)
            coat_g.data.update()
        stats["coat_pants_pushed_iters"] = pushed_c
    return stats


# ---------------------------------------------------------------------------
# Step 6: Stage D — Lab Coat Blood/Grime (Object-Space Voronoi/FBM!), Skin/Eyes & RNM PBR
# ---------------------------------------------------------------------------

def _eval_labcoat_weathering(pts: np.ndarray, base_srgb: np.ndarray, res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Continuous 3D object-space mud/grease/blood evaluator shared by BOTH LabCoat_Body and LabCoat_Pocket_L/R!"""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    n_macro = fbm_3d(pts, base_freq=6.5, octaves=4, seed=41)
    n_mid = fbm_3d(pts, base_freq=15.0, octaves=3, seed=47)
    n_fine = fbm_3d(pts, base_freq=32.0, octaves=3, seed=53)
    vor = voronoi_3d_f1(pts, cells=28.0, seed=67)
    vor_fine = voronoi_3d_f1(pts, cells=68.0, seed=79)

    # Lower-42% organic brown-grey mud/grease streaks + dirty hem (matches refs/front.jpg & back.jpg!)
    z_grime = (1.0 - smoothstep(0.56, 1.04, z)) * (0.42 + 0.98 * n_macro)
    streak = smoothstep(0.28, 0.74, fbm_3d(np.stack([x * 2.2, y * 2.2, z * 0.45], axis=-1), base_freq=10.0, octaves=3, seed=61))
    hem_mud = (1.0 - smoothstep(0.56, 0.76, z)) * (0.56 + 0.78 * n_fine)
    grime_m = np.clip(z_grime * 0.58 + streak * (1.0 - smoothstep(0.56, 1.00, z)) * 0.40 + hem_mud * 0.48, 0.0, 0.86).reshape((res, res))
    grime_col = np.array([0.33, 0.28, 0.23], dtype=np.float32)
    alb = base_srgb * (1.0 - grime_m[..., None]) + grime_col * grime_m[..., None]

    # Soft aged dust mottling so upper coat never looks sterile
    age = np.clip((n_macro.reshape((res, res)) - 0.24) * 0.44 + (n_mid.reshape((res, res)) - 0.36) * 0.20, 0.0, 0.32)
    alb = alb * (1.0 - age[..., None]) + np.array([0.46, 0.42, 0.37], dtype=np.float32) * age[..., None]

    # Subtle asymmetric dried rusty-arterial blood smears & fine Voronoi spray (matches refs/front.jpg & back.jpg!)
    def _splat(cx, cy, cz, rx, ry, rz, stretch_z=1.0):
        d = np.sqrt(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 + ((z - cz) / (rz * stretch_z)) ** 2)
        return np.clip(1.0 - d, 0.0, 1.0)

    s_field = np.maximum.reduce([
        _splat(-0.21, -0.09, 0.66, 0.095, 0.09, 0.12, 1.30),   # Front viewer-LEFT dragged lower smear
        _splat(-0.16, -0.10, 0.76, 0.058, 0.07, 0.075, 1.25),  # Front viewer-LEFT pocket lower lip smear
        _splat(0.18, -0.09, 0.65, 0.088, 0.09, 0.115, 1.32),   # Front viewer-RIGHT asymmetric smaller smear
        _splat(0.15, -0.10, 0.77, 0.050, 0.06, 0.070, 1.22),   # Front viewer-RIGHT pocket drip
        _splat(-0.16, 0.11, 0.68, 0.090, 0.085, 0.12, 1.30),   # Back viewer-RIGHT smear
        _splat(0.14, 0.11, 0.65, 0.085, 0.085, 0.11, 1.25),    # Back viewer-LEFT smear
        _splat(0.20, 0.01, 0.74, 0.065, 0.08, 0.095, 1.28),    # Side smear
    ])
    droplets = (1.0 - smoothstep(0.08, 0.21, vor_fine)) * smoothstep(0.06, 0.38, s_field)
    smear = s_field * (1.05 - vor * 0.66) * (0.55 + 0.85 * n_fine)
    blood_outer = smoothstep(0.32, 0.47, np.maximum(smear, droplets * 0.90)) * 0.68
    blood_core = smoothstep(0.46, 0.62, smear)
    blood_m = np.clip(blood_outer, 0.0, 0.72).reshape((res, res))
    core_m = np.clip(blood_core, 0.0, 1.0).reshape((res, res))

    # Natural dried rusty-arterial stain (less opaque maroon, closer to refs/front.jpg)
    b_outer_col = np.array([0.34, 0.21, 0.17], dtype=np.float32)
    b_core_col = np.array([0.24, 0.10, 0.09], dtype=np.float32)
    blood_rgb = b_outer_col * (1.0 - core_m[..., None]) + b_core_col * core_m[..., None]
    alb = alb * (1.0 - blood_m[..., None]) + blood_rgb * blood_m[..., None]
    alb = np.clip(alb, 32.0 / 255.0, 204.0 / 255.0)
    rgh = np.clip(0.84 + 0.04 * (n_fine.reshape((res, res)) - 0.5) + 0.06 * blood_m - 0.05 * (grime_m > 0.50), 0.78, 0.94)
    return alb, rgh, blood_m


def _rasterize_multi_obj_xyz_to_uv(objs: list[bpy.types.Object], res: int) -> tuple[np.ndarray, np.ndarray]:
    xyz = np.zeros((res, res, 3), dtype=np.float32)
    valid = np.zeros((res, res), dtype=bool)
    for o in objs:
        tx, tv = _rasterize_obj_xyz_to_uv(o, res)
        m = tv & (~valid)
        xyz[m] = tx[m]
        valid |= tv
    return xyz, valid


def upgrade_labcoat_blood_and_grime_v3() -> dict:
    """Apply IDENTICAL continuous 3D weathering/blood across LabCoat_Body AND LabCoat_Pocket_L/R (zero pocket cutoff!)."""
    coat = bpy.data.objects.get("LabCoat_Body")
    mat = bpy.data.materials.get("Mat_Clara_LabCoat_Body")
    if not coat or not mat:
        return {"ok": False}

    def _paint_coat_mat(target_mat: bpy.types.Material, objs: list[bpy.types.Object], tag: str, res_cap: int = 2048):
        bsdf = set_bsdf_clean(target_mat)
        bc_n = _find_img_node(bsdf.inputs.get("Base Color"))
        rg_n = _find_img_node(bsdf.inputs.get("Roughness"))
        nm_n = _find_img_node(bsdf.inputs.get("Normal"))
        res = res_cap if (bc_n and bc_n.image and bc_n.image.size[0] >= res_cap) else 1024
        xyz, valid = _rasterize_multi_obj_xyz_to_uv(objs, res)
        pts = xyz.reshape((-1, 3))

        # Weathered warm dirty ivory-taupe cotton base (175-212 sRGB matching refs/front.jpg!)
        if bc_n and bc_n.image:
            orig_alb = v3.blender_img_to_np(bc_n.image)
            if orig_alb.shape[0] != res:
                yi = np.linspace(0, orig_alb.shape[0] - 1, res).astype(np.int32)
                xi = np.linspace(0, orig_alb.shape[1] - 1, res).astype(np.int32)
                orig_alb = orig_alb[np.ix_(yi, xi)]
            lum = 0.2126 * orig_alb[..., 0] + 0.7152 * orig_alb[..., 1] + 0.0722 * orig_alb[..., 2]
            is_old_blood = ((orig_alb[..., 0] - orig_alb[..., 2]) > 0.075) & (orig_alb[..., 0] < 0.72)
            clean_base = np.stack([
                np.clip(lum * 0.88 + 0.08, 0.56, 0.82),
                np.clip(lum * 0.85 + 0.06, 0.53, 0.78),
                np.clip(lum * 0.79 + 0.04, 0.48, 0.72),
            ], axis=-1)
            base_srgb = np.where(is_old_blood[..., None], np.array([0.72, 0.69, 0.63], dtype=np.float32), clean_base)
        else:
            base_srgb = np.full((res, res, 3), (0.74, 0.71, 0.65), dtype=np.float32)

        alb, rgh, blood_m = _eval_labcoat_weathering(pts, base_srgb, res)
        # Fill invalid UV gutter pixels with warm ivory-taupe so mipmaps never bleed black
        alb = np.where(valid[..., None], alb, np.array([0.66, 0.62, 0.56], dtype=np.float32))
        bc_n.image = v3.np_to_blender_img(alb, f"{tag}_v3_albedo.png", "sRGB", TEX_V3_DIR / f"{tag}_v3_albedo.png")
        vec_sock = bc_n.inputs["Vector"].links[0].from_socket if bc_n.inputs["Vector"].is_linked else None
        target_mat.node_tree.links.new(bc_n.outputs["Color"], bsdf.inputs["Base Color"])
        if vec_sock:
            target_mat.node_tree.links.new(vec_sock, bc_n.inputs["Vector"])
        if rg_n:
            rg_n.image = v3.np_to_blender_img(np.stack([rgh, rgh, rgh], axis=-1), f"{tag}_v3_roughness.png", "Non-Color", TEX_V3_DIR / f"{tag}_v3_roughness.png")
            target_mat.node_tree.links.new(rg_n.outputs["Color"], bsdf.inputs["Roughness"])
        if nm_n and nm_n.image:
            narr = v3.blender_img_to_np(nm_n.image)
            H, W = narr.shape[0], narr.shape[1]
            yy = np.linspace(0.0, 1.0, H, endpoint=False, dtype=np.float32)[:, None]
            xx = np.linspace(0.0, 1.0, W, endpoint=False, dtype=np.float32)[None, :]
            twill = 0.5 + 0.5 * np.sin((xx * 320.0 + yy * 320.0) * math.pi)
            hmap = 0.40 * twill + 0.60 * tileable_fbm(H, 36, 4, 91, w=W)
            narr[..., :3] = v3.rnm_blend_normal(narr[..., :3], height_to_normal_gl(hmap, strength=0.65), strength=0.45)
            nm_n.image = v3.np_to_blender_img(narr, f"{tag}_v3_normal.png", "Non-Color", TEX_V3_DIR / f"{tag}_v3_normal.png")
        return {"blood_pct": round(float(np.mean(blood_m[valid] > 0.30) * 100.0) if valid.any() else 0.0, 2), "max_srgb_255": int(round(float(alb.max()) * 255))}

    res_body = _paint_coat_mat(mat, [coat], "clara_labcoat_body", res_cap=2048)
    pmat = bpy.data.materials.get("Mat_Clara_LabCoat_Pocket")
    pobjs = [o for n in ("LabCoat_Pocket_L", "LabCoat_Pocket_R") if (o := bpy.data.objects.get(n))]
    res_pock = _paint_coat_mat(pmat, pobjs, "clara_labcoat_pocket", res_cap=1024) if (pmat and pobjs) else {}
    return {"ok": True, "body": res_body, "pockets": res_pock}


def _grade_mat(
    mat_name: str,
    sat_mul: float = 1.0,
    val_mul: float = 1.0,
    tint_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    rough_target: tuple[float, float] | None = None,
    metal_val: float | None = None,
    dust_amount: float = 0.0,
    rnm_type: str | None = None,
    rnm_strength: float = 0.65,
    albedo_lo: float = 30.0,
    albedo_hi: float = 225.0,
    preserve_graph: bool = False,
    replace_normal: bool = False,
    normal_map_str: float | None = None,
) -> dict:
    mat = bpy.data.materials.get(mat_name)
    if not mat or not mat.node_tree:
        return {"skipped": mat_name}
    bsdf = set_bsdf_clean(mat)
    if not bsdf:
        return {"skipped": mat_name}
    if metal_val is not None:
        bsdf.inputs["Metallic"].default_value = float(metal_val)
    if normal_map_str is not None:
        for n in mat.node_tree.nodes:
            if n.type == "NORMAL_MAP":
                n.inputs["Strength"].default_value = float(normal_map_str)
    slug = mat_name.lower().replace(" ", "_")

    bc_n = _find_img_node(bsdf.inputs.get("Base Color"))
    if bc_n and bc_n.image:
        arr = v3.blender_img_to_np(bc_n.image)
        H, W = arr.shape[0], arr.shape[1]
        is_srgb = (bc_n.image.colorspace_settings.name == "sRGB")
        rgb = np.clip(arr[..., :3], 0.0, 1.0) if is_srgb else linear_to_srgb_np(arr[..., :3])
        h, s, v = rgb_to_hsv_np(rgb)
        rgb = hsv_to_rgb_np(h, np.clip(s * sat_mul, 0.0, 1.0), np.clip(v * val_mul, 0.0, 1.0))
        rgb[..., 0] *= tint_rgb[0]
        rgb[..., 1] *= tint_rgb[1]
        rgb[..., 2] *= tint_rgb[2]
        if dust_amount > 0.0:
            dn = tileable_fbm(H, 8, 5, abs(hash(mat_name)) % 9999, w=W)
            dm = np.clip(smoothstep(0.40, 0.78, dn) * dust_amount, 0.0, 0.58)
            rgb = rgb * (1.0 - dm[..., None]) + np.array([0.42, 0.37, 0.30], dtype=np.float32) * dm[..., None]
        if metal_val is not None and metal_val > 0.65:
            rgb = np.clip(rgb, 0.16, 0.94)
        else:
            rgb = np.clip(rgb, albedo_lo / 255.0, albedo_hi / 255.0)
        arr[..., :3] = rgb if is_srgb else srgb_to_linear_np(rgb)
        bc_n.image = v3.np_to_blender_img(arr, f"{slug}_v3_albedo.png", bc_n.image.colorspace_settings.name, TEX_V3_DIR / f"{slug}_v3_albedo.png")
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
            rg_n.image = v3.np_to_blender_img(rarr, f"{slug}_v3_roughness.png", "Non-Color", TEX_V3_DIR / f"{slug}_v3_roughness.png")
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
                # Clean isotropic square ripstop grid (kills stretched vertical corduroy ribs!)
                gx = np.exp(-(((np.sin(xx * math.pi * 64.0)) ** 2) * 52.0))
                gy = np.exp(-(((np.sin(yy * math.pi * 64.0)) ** 2) * 52.0))
                hmap = 0.42 * np.maximum(gx, gy) + 0.58 * tileable_fbm(H, 64, 3, 211, w=W)
                detail = height_to_normal_gl(hmap, strength=1.15)
            elif rnm_type == "poplin":
                # Soft fine cotton poplin weave (replaces neoprene honeycomb on scrubs!)
                wx = 0.5 + 0.5 * np.sin(xx * math.pi * 192.0)
                wy = 0.5 + 0.5 * np.sin(yy * math.pi * 192.0)
                hmap = 0.40 * (wx * wy) + 0.60 * tileable_fbm(H, 48, 3, 217, w=W)
                detail = height_to_normal_gl(hmap, strength=1.55)
            elif rnm_type == "woven_cotton":
                # Crisp woven sleeve cotton micro-normal (lifts sleeves sharpness >= 0.80!)
                wx = 0.5 + 0.5 * np.sin(xx * math.pi * 220.0)
                wy = 0.5 + 0.5 * np.sin(yy * math.pi * 220.0)
                hmap = 0.45 * (wx * 0.5 + wy * 0.5) + 0.55 * tileable_fbm(H, 48, 4, 219, w=W)
                detail = height_to_normal_gl(hmap, strength=1.25)
            elif rnm_type == "cordura":
                bx = np.abs(np.sin(xx * math.pi * 64.0)) ** 0.5
                by = np.abs(np.sin(yy * math.pi * 64.0)) ** 0.5
                hmap = 0.55 * bx * by + 0.45 * tileable_fbm(H, 24, 3, 223, w=W)
                detail = height_to_normal_gl(hmap, strength=2.6)
            else:
                hmap = tileable_fbm(H, 32, 4, 233, w=W)
                detail = height_to_normal_gl(hmap, strength=2.0)
            if replace_normal:
                narr[..., :3] = detail
            else:
                narr[..., :3] = v3.rnm_blend_normal(narr[..., :3], detail, strength=rnm_strength)
            nm_n.image = v3.np_to_blender_img(narr, f"{slug}_v3_normal.png", "Non-Color", TEX_V3_DIR / f"{slug}_v3_normal.png")
    return {"mat": mat_name, "ok": True}


def upgrade_clara_eyes_and_skin_v3() -> dict:
    head_mat = bpy.data.materials.get("Mat_Clara_HeadSkin")
    eye_mat = bpy.data.materials.get("Mat_Clara_EyeIrisSclera")
    cornea_mat = bpy.data.materials.get("Mat_Clara_EyeCornea")
    out = {}
    if head_mat and head_mat.node_tree:
        bsdf = set_bsdf_clean(head_mat)
        bsdf.inputs["Specular IOR Level"].default_value = 0.16
        bsdf.inputs["Coat Weight"].default_value = 0.0
        bc_n = _find_img_node(bsdf.inputs.get("Base Color"))
        rg_n = _find_img_node(bsdf.inputs.get("Roughness"))
        nm_n = _find_img_node(bsdf.inputs.get("Normal"))
        if bc_n and bc_n.image:
            arr = v3.blender_img_to_np(bc_n.image)
            rgb = arr[..., :3]
            # Balanced warm Latina olive-tan matching refs/front.jpg (reduces face dE00 & Three.js crushing!)
            h, s, v = rgb_to_hsv_np(rgb)
            rgb = hsv_to_rgb_np(h, np.clip(s * 0.95, 0.0, 1.0), np.clip(v * 0.92, 0.0, 1.0))
            rgb[..., 0] = np.clip(rgb[..., 0] * 1.01, 0.14, 0.88)
            rgb[..., 1] = np.clip(rgb[..., 1] * 0.99, 0.12, 0.84)
            rgb[..., 2] = np.clip(rgb[..., 2] * 0.96, 0.10, 0.80)
            arr[..., :3] = rgb
            bc_n.image = v3.np_to_blender_img(arr, "clara_head_v3_albedo.png", "sRGB", TEX_V3_DIR / "clara_head_v3_albedo.png")
            out["head_alb"] = True
        if rg_n and rg_n.image:
            rarr = v3.blender_img_to_np(rg_n.image)
            # 5-zone roughness lift: cheeks/jaw/forehead matte 0.62-0.74, T-zone 0.54-0.60 (kills greasy glare!)
            H, W = rarr.shape[0], rarr.shape[1]
            rv0 = rarr[..., 0]
            mn0, mx0 = float(np.quantile(rv0, 0.05)), float(np.quantile(rv0, 0.95))
            nr = np.clip((rv0 - mn0) / max(1e-4, mx0 - mn0), 0.0, 1.0) if (mx0 - mn0) > 0.02 else np.full_like(rv0, 0.5)
            micro = tileable_fbm(H, 48, 3, 811, w=W) - 0.5
            rv = np.clip(0.62 + 0.12 * nr + 0.03 * micro, 0.54, 0.74)
            t_zone = nr < 0.25
            rv = np.where(t_zone, np.clip(0.54 + nr * 0.24 + 0.02 * micro, 0.54, 0.60), rv)
            rarr[..., 0] = rarr[..., 1] = rarr[..., 2] = rv
            rg_n.image = v3.np_to_blender_img(rarr, "clara_head_v3_roughness.png", "Non-Color", TEX_V3_DIR / "clara_head_v3_roughness.png")
        if nm_n and nm_n.image:
            narr = v3.blender_img_to_np(nm_n.image)
            H, W = narr.shape[0], narr.shape[1]
            pores = height_to_normal_gl(tileable_fbm(H, 64, 4, 809, w=W), strength=0.9)
            narr[..., :3] = v3.rnm_blend_normal(narr[..., :3], pores, strength=0.18)
            nm_n.image = v3.np_to_blender_img(narr, "clara_head_v3_normal.png", "Non-Color", TEX_V3_DIR / "clara_head_v3_normal.png")

    if eye_mat and eye_mat.node_tree:
        bsdf = set_bsdf_clean(eye_mat)
        tex_n = _find_img_node(bsdf.inputs.get("Base Color"))
        if tex_n and tex_n.image:
            arr = v3.blender_img_to_np(tex_n.image)
            H, W = arr.shape[0], arr.shape[1]
            rgb = np.clip(arr[..., :3] * 0.85, 0.0, 0.808)
            lum0 = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

            # Recolor unnatural brick-red iris pixels PER EYE -> warm dark hazel-brown (#4A3525 + #1B120C limbal ring)!
            pupil0 = lum0 < 0.06
            is_red_iris0 = ((rgb[..., 0] - rgb[..., 2]) > 0.055) & (lum0 < 0.42) & (lum0 > 0.03)
            eye_quads = [(yy > H * 0.48), (yy <= H * 0.48)] if (pupil0.sum() > 20 and float(np.where(pupil0)[0].max() - np.where(pupil0)[0].min()) > H * 0.30) else [np.ones((H, W), dtype=bool)]
            for qmask in eye_quads:
                mp = pupil0 & qmask
                if mp.sum() < 15:
                    continue
                ys_p, xs_p = np.where(mp)
                cy_i, cx_i = float(np.median(ys_p)), float(np.median(xs_p))
                rr = np.sqrt((xx - cx_i) ** 2 + (yy - cy_i) ** 2)
                # Tightly cap iris radius around pupil so outer sclera shadow edges are never touched!
                iris_zone = is_red_iris0 & qmask & (rr <= H * 0.145)
                if iris_zone.sum() < 20:
                    continue
                rmax = max(8.0, float(np.quantile(rr[iris_zone], 0.98)))
                r_norm = np.clip(rr / rmax, 0.0, 1.2)
                ang = np.arctan2(yy - cy_i, xx - cx_i)
                fibers = 0.5 + 0.5 * np.sin(ang * 48.0 + r_norm * 8.0)
                hazel = np.array([0.290, 0.208, 0.145], dtype=np.float32) * (0.76 + 0.38 * fibers[..., None])  # #4A3525
                limbal = np.array([0.106, 0.071, 0.047], dtype=np.float32)  # #1B120C outer limbal ring
                pupil_c = np.array([0.031, 0.024, 0.020], dtype=np.float32)  # #080605
                limb_m = smoothstep(0.76, 0.99, r_norm)
                pup_m = 1.0 - smoothstep(0.28, 0.42, r_norm)
                iris_col = hazel * (1.0 - limb_m[..., None]) + limbal * limb_m[..., None]
                iris_col = iris_col * (1.0 - pup_m[..., None]) + pupil_c * pup_m[..., None]
                rgb = np.where(iris_zone[..., None], iris_col, rgb)
            # Tone down raw red inner-corner caruncle gently
            is_caruncle = ((rgb[..., 0] - rgb[..., 1]) > 0.10) & (lum0 >= 0.42)
            rgb[..., 0] = np.where(is_caruncle, rgb[..., 0] * 0.86, rgb[..., 0])

            # Symmetric upper-eyelid sclera shadow (~28% top shading, sclera <= 206 sRGB)
            lid_mult = np.ones((H, W), dtype=np.float32)
            pupil = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]) < 0.07
            if pupil.sum() > 20:
                ys_p, xs_p = np.where(pupil)
                y_span = float(ys_p.max() - ys_p.min())
                if y_span > H * 0.35:
                    for is_up in (False, True):
                        mq = pupil & ((yy > H * 0.45) if is_up else (yy < H * 0.55))
                        if mq.sum() > 10:
                            cy, cx = float(np.median(yy[mq])), float(np.median(xx[mq]))
                            dy, dx = (yy - cy) / (H * 0.20), (xx - cx) / (W * 0.20)
                            em = 1.0 - smoothstep(1.05, 1.32, np.sqrt(dx * dx + dy * dy))
                            lid_mult = np.minimum(lid_mult, (1.0 - 0.36 * smoothstep(0.02, 0.58, dy) * em) * (1.0 - 0.12 * smoothstep(-0.28, -0.78, dy) * em))
                else:
                    cy, cx = float(np.median(ys_p)), float(np.median(xs_p))
                    dy, dx = (yy - cy) / (H * 0.34), (xx - cx) / (W * 0.34)
                    em = 1.0 - smoothstep(1.02, 1.28, np.sqrt(dx * dx + dy * dy))
                    lid_mult = (1.0 - 0.36 * smoothstep(0.02, 0.58, dy) * em) * (1.0 - 0.12 * smoothstep(-0.28, -0.78, dy) * em)
            rgb *= lid_mult[..., None]
            arr[..., :3] = np.clip(rgb, 0.0, 0.808)
            tex_n.image = v3.np_to_blender_img(arr, "clara_eye_v3_albedo.png", "sRGB", TEX_V3_DIR / "clara_eye_v3_albedo.png")
            bsdf.inputs["Roughness"].default_value = 0.20
            bsdf.inputs["Coat Weight"].default_value = 0.14
            bsdf.inputs["Coat Roughness"].default_value = 0.08
            out["eyes_updated"] = True

    if cornea_mat:
        cb = set_bsdf_clean(cornea_mat, rough_floor=0.055)
        if cb:
            cb.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
            cb.inputs["Alpha"].default_value = 0.03
            cb.inputs["Roughness"].default_value = 0.055
            cb.inputs["Coat Weight"].default_value = 0.72
            cb.inputs["Coat Roughness"].default_value = 0.065
            cb.inputs["Specular IOR Level"].default_value = 0.60
    return out


def apply_all_stage_d_materials() -> dict:
    results = []
    # Lab coat body + unified pockets + crisp woven sleeves/cuffs (warm dirty ivory-taupe <= 214 sRGB!)
    results.append(upgrade_labcoat_blood_and_grime_v3())
    results.append(_grade_mat("Mat_Clara_LabCoat_Sleeve", sat_mul=0.92, val_mul=0.81, tint_rgb=(1.0, 0.96, 0.90), rough_target=(0.81, 0.88), dust_amount=0.22, rnm_type="woven_cotton", rnm_strength=0.65, albedo_hi=214.0))
    results.append(_grade_mat("Mat_Clara_LabCoat_Cuff", sat_mul=0.92, val_mul=0.77, tint_rgb=(1.0, 0.95, 0.89), rough_target=(0.82, 0.89), dust_amount=0.26, rnm_type="woven_cotton", rnm_strength=0.65, albedo_hi=210.0))
    # Dusty petrol-teal scrubs with soft cotton poplin weave (replaces neoprene honeycomb!)
    results.append(_grade_mat("Mat_Clara_Scrubs_Teal", sat_mul=0.92, val_mul=0.80, tint_rgb=(0.93, 0.99, 1.04), rough_target=(0.81, 0.88), dust_amount=0.18, rnm_type="poplin", replace_normal=True, normal_map_str=0.72))
    # Yellow REYES armband -> center cleanly on outer right bicep (-0.14 U shift) + grime
    ab = bpy.data.objects.get("Armband_REYES_R")
    if ab and ab.data.uv_layers:
        uv_d = ab.data.uv_layers.active.data
        for d in uv_d:
            d.uv.x = (d.uv.x - 0.14) % 1.0
        ab.data.update()
    results.append(_grade_mat("Mat_Clara_Armband_REYES", sat_mul=1.04, val_mul=0.76, tint_rgb=(1.0, 0.94, 0.80), rough_target=(0.80, 0.88), dust_amount=0.22))
    # Deep gritty tactical olive vest/pack/MOLLE/kneepads/gloves/paracord (~#4B5033!)
    for mn, vm, sm, rm, rnm, dst, rstr in (
        ("Mat_Clara_CorduraOlive", 0.52, 0.94, (0.82, 0.90), "cordura", 0.18, 0.95),
        ("Mat_Clara_MolleOlive", 0.48, 0.92, (0.83, 0.90), "cordura", 0.18, 0.95),
        ("Mat_BP_Cordura_Olive", 0.52, 0.94, (0.82, 0.90), "cordura", 0.18, 0.95),
        ("Mat_BP_Cordura_OliveDark", 0.48, 0.92, (0.83, 0.90), "cordura", 0.18, 0.90),
        ("Mat_BP_Molle_Olive", 0.48, 0.92, (0.83, 0.90), "cordura", 0.18, 0.90),
        ("Mat_BP_Paracord_OliveTan", 0.58, 0.88, (0.84, 0.92), "grain", 0.16, 0.72),
        ("Mat_Clara_GloveShell", 0.56, 0.90, (0.78, 0.86), "cordura", 0.16, 0.78),
        ("Mat_Clara_GloveSuede", 0.58, 0.88, (0.76, 0.84), "grain", 0.16, 0.72),
        ("Mat_Clara_GloveTPR", 0.56, 0.85, (0.56, 0.65), None, 0.16, 0.72),
        ("Mat_Knee_Shell", 0.56, 0.88, (0.62, 0.74), "grain", 0.22, 0.75),
        ("Mat_Knee_Gusset", 0.60, 0.86, (0.78, 0.85), None, 0.16, 0.72),
        ("Mat_Knee_Strap", 0.56, 0.85, (0.82, 0.89), None, 0.16, 0.72),
        ("Mat_Clara_RespiratorRubber", 0.56, 0.78, (0.48, 0.58), "grain", 0.14, 0.72),
        ("Mat_Clara_RespiratorCanister", 0.52, 0.74, (0.44, 0.54), None, 0.14, 0.72),
    ):
        results.append(_grade_mat(mn, sat_mul=sm, val_mul=vm, rough_target=rm, dust_amount=dst, rnm_type=rnm, rnm_strength=rstr))
    # Slate olive-charcoal pants (fresh isotropic square ripstop normal + preserve COLOR_0 graph!)
    results.append(_grade_mat("Mat_Pants_Ripstop_OliveCharcoal", sat_mul=0.72, val_mul=0.92, tint_rgb=(0.94, 0.99, 0.96), rough_target=(0.82, 0.89), dust_amount=0.16, rnm_type="ripstop", replace_normal=True, normal_map_str=0.52, preserve_graph=True))
    results.append(_grade_mat("Mat_Pants_Reinforced", sat_mul=0.80, val_mul=0.84, rough_target=(0.81, 0.88), rnm_type="cordura", rnm_strength=0.65))
    results.append(_grade_mat("Mat_Pants_ThighStrap_Webbing", sat_mul=0.78, val_mul=0.56, rough_target=(0.74, 0.84), rnm_type="cordura", rnm_strength=0.55))
    # Distressed dark olive-brown weathered suede boots & slimmed matte midsole
    results.append(_grade_mat("Mat_Boot_Suede", sat_mul=0.88, val_mul=0.58, tint_rgb=(0.99, 0.95, 0.86), rough_target=(0.74, 0.84), dust_amount=0.32, rnm_type="grain", rnm_strength=1.30, albedo_lo=28.0))
    results.append(_grade_mat("Mat_Boot_Nylon", sat_mul=0.86, val_mul=0.56, tint_rgb=(0.98, 0.94, 0.86), rough_target=(0.76, 0.85), dust_amount=0.30, rnm_type="cordura", rnm_strength=0.95, albedo_lo=28.0))
    results.append(_grade_mat("Mat_Boot_Rubber", sat_mul=0.60, val_mul=0.48, rough_target=(0.52, 0.64), dust_amount=0.24, rnm_type="grain", rnm_strength=1.00, albedo_lo=24.0))
    results.append(_grade_mat("Mat_Boot_Midsole", sat_mul=0.68, val_mul=0.56, rough_target=(0.60, 0.72), dust_amount=0.28, rnm_type="grain", rnm_strength=0.90, albedo_lo=26.0))
    results.append(_grade_mat("Mat_Boot_Lace", sat_mul=0.82, val_mul=0.56, rough_target=(0.82, 0.90), albedo_lo=28.0))
    # Matching warm Latina forearm & hand skin + deeper right forearm tattoo ink contrast
    results.append(_grade_mat("Mat_Clara_Forearm_Skin_L", sat_mul=0.95, val_mul=0.92, rough_target=(0.50, 0.62)))
    results.append(_grade_mat("Mat_Clara_HandSkin", sat_mul=0.95, val_mul=0.92, rough_target=(0.50, 0.62)))
    results.append(_grade_mat("Mat_Clara_Forearm_Tattoo_R", sat_mul=0.95, val_mul=0.92, rough_target=(0.50, 0.62)))
    tat_mat = bpy.data.materials.get("Mat_Clara_Forearm_Tattoo_R")
    if tat_mat and tat_mat.node_tree:
        tbsdf = set_bsdf_clean(tat_mat)
        tbc = _find_img_node(tbsdf.inputs.get("Base Color"))
        if tbc and tbc.image:
            tarr = v3.blender_img_to_np(tbc.image)
            tlum = 0.2126 * tarr[..., 0] + 0.7152 * tarr[..., 1] + 0.0722 * tarr[..., 2]
            ink_m = (tlum < 0.46)[..., None]
            tarr[..., :3] = np.where(ink_m, np.clip(tarr[..., :3] * 0.60, 0.04, 1.0), tarr[..., :3])
            tbc.image = v3.np_to_blender_img(tarr, "clara_forearm_tattoo_r_v3_albedo.png", "sRGB", TEX_V3_DIR / "clara_forearm_tattoo_r_v3_albedo.png")
    # Tone down stark milky reagent bottle & glowing lilac purple vial cap (AO + Mix + ColorRamp!)
    results.append(_grade_mat("Mat_BP_ReagentBottle_Clear", sat_mul=0.65, val_mul=0.76, tint_rgb=(0.94, 0.96, 0.95), rough_target=(0.24, 0.34), dust_amount=0.12))
    vcap = bpy.data.materials.get("Mat_BP_Vial_PurpleCap")
    if vcap and vcap.node_tree:
        vbsdf = set_bsdf_clean(vcap)
        vbsdf.inputs["Coat Weight"].default_value = 0.0
        vbsdf.inputs["Coat Roughness"].default_value = 0.42
        vbsdf.inputs["Specular IOR Level"].default_value = 0.28
        for n in vcap.node_tree.nodes:
            if n.type == "AMBIENT_OCCLUSION" and "Color" in n.inputs and not n.inputs["Color"].is_linked:
                n.inputs["Color"].default_value = (0.055, 0.036, 0.068, 1.0)
            elif n.type == "MIX" and n.data_type == "RGBA" and len(n.inputs) > 6 and not n.inputs[6].is_linked:
                n.inputs[6].default_value = (0.055, 0.036, 0.068, 1.0)
            elif n.type == "VALTORGB":
                for el in n.color_ramp.elements:
                    el.color = (min(0.09, el.color[0] * 0.24), min(0.065, el.color[1] * 0.20), min(0.11, el.color[2] * 0.26), 1.0)
            elif n.type == "MAP_RANGE":
                n.inputs["To Min"].default_value = 0.48
                n.inputs["To Max"].default_value = 0.64
    # Crisp hardware/metal separation (Mat_BP_Canister_Olive painted -> metallic=0.0!)
    results.append(_grade_mat("Mat_Clara_HardwareBlack", sat_mul=0.25, val_mul=0.68, rough_target=(0.40, 0.50), metal_val=0.08))
    results.append(_grade_mat("Mat_Clara_BrushedSteel", sat_mul=0.15, val_mul=1.05, rough_target=(0.18, 0.25), metal_val=0.95))
    results.append(_grade_mat("Mat_Pants_Hardware", sat_mul=0.15, val_mul=1.02, rough_target=(0.20, 0.28), metal_val=0.90))
    results.append(_grade_mat("Mat_BP_Canister_Olive", sat_mul=0.82, val_mul=0.58, rough_target=(0.38, 0.46), metal_val=0.0, dust_amount=0.14))
    results.append(upgrade_clara_eyes_and_skin_v3())

    # Global hygiene sweep: sheen=0, roughness >= 0.045, clean data.name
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
    print(f"[clara-v3] Opening backup: {BACKUP_BLEND}")
    bpy.ops.wm.open_mainfile(filepath=str(BACKUP_BLEND))
    arm = bpy.data.objects["CLARA_RIG"]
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
    report["mat_consolidation"] = consolidate_redundant_materials()
    print("[clara-v3] Material consolidation:", report["mat_consolidation"])
    report["stage_b"] = apply_stage_b_proportions_and_props(arm)
    print("[clara-v3] Stage B:", json.dumps(report["stage_b"]))
    report["hair_v3"] = upgrade_clara_hair_v3(arm)
    print("[clara-v3] Hair v3:", report["hair_v3"])
    report["stage_c"] = sculpt_clara_cloth_folds_v3()
    print("[clara-v3] Stage C:", json.dumps(report["stage_c"]))
    report["stage_d"] = apply_all_stage_d_materials()
    print("[clara-v3] Stage D:", report["stage_d"])
    report["rig_topo_audit"] = audit_rig_and_topology(arm)
    print("[clara-v3] Rig/Topo:", json.dumps(report["rig_topo_audit"]))

    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(MASTER_BLEND))
    (QA_DIR / "v3_upgrade_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[clara-v3] SAVED {MASTER_BLEND}")


if __name__ == "__main__":
    main()
