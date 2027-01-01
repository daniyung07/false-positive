#!/usr/bin/env python3
"""Sgt. Marcus 'Zero' Cole — v4.1 -> v5.0 Photorealistic Fidelity Upgrade (Stages B, C, D).

Reads dist/marcus_zero_v41_backup.blend (never mutates backup!), applies:
  Stage B: Thick neck/traps, broadened chest/deltoids/vest/waist & fuller straight cargo legs
           via a single C1 spatial field (zero skin pokes, zero bone moves, exact 53 deform bones),
           centered boot toe-box slimming (Z=0.000000 m dead-flat outsole),
           tighter helmet/goggle brow framing, deepened MOLLE groove relief,
           3 ribbed PMAGs + floorplates + thicker shock cords, taller/thicker radio whip antenna,
           twin angled dark-olive left-hip mag pouch with vertical black straps/flaps,
           8-layer overlapping frayed gauze forearm bandage.
  Stage C: Analytic directional compression folds on sleeves/cuffs/torso/cargo trousers,
           physical 3-5 mm inward fabric indentation under vest/belt/holster/kneepads/straps.
           (Assembled 96-spp Contact AO on UV_AO/TEXCOORD_1 is baked in bake_and_export_v5.py
            right after mesh consolidation so every merged mesh shares 100% consistent UV_AO!)
  Stage D: Vertex-guided 2048px face/neck texture upgrade (cool 5-o'clock beard/stubble fade,
           furrowed brow & nasolabial crease shadow, vascular nose/cheek/ear warmth, 5-zone roughness,
           pore/follicle RNM normal), UV-projected upper-eyelid sclera shadow (<=208 sRGB) + limbal ring,
           dark smoked anti-glare goggle lens, weathered dusty slate-blue ripstop + heather grey knit
           + darker charcoal-navy plate carrier + matte dried arterial blood (#3B1313, R=0.89) on gauze
           + concrete dust scuffing on knees/shins/boots + offline Quaternion RNM micro-normals +
           zoned ORM dispersion (std >= 0.18, p95-p05 >= 0.65) + dielectric albedo clamp [30, 240] sRGB.

Saves dist/marcus_zero_master.blend and writes qa/v5_upgrade_report.json.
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
ROOT = REPO / "assets_src" / "marcus_zero_aaa"
BACKUP_BLEND = ROOT / "dist" / "marcus_zero_v41_backup.blend"
MASTER_BLEND = ROOT / "dist" / "marcus_zero_master.blend"
QA_DIR = ROOT / "qa"
TEX_V5_DIR = ROOT / "dist" / "textures_v5"
TEX_V5_DIR.mkdir(parents=True, exist_ok=True)
QA_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / "assets_src" / "shared_v3"))
import pbr_bake_rnm_v3 as v3


# ---------------------------------------------------------------------------
# Color / Noise helpers (pure NumPy, deterministic seeds, OpenGL +Y normals)
# ---------------------------------------------------------------------------

def smoothstep(e0: float, e1: float, x):
    t = np.clip((x - e0) / (e1 - e0 if abs(e1 - e0) > 1e-8 else 1.0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def sstep_f(e0: float, e1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0 if abs(e1 - e0) > 1e-8 else 1.0)))
    return t * t * (3.0 - 2.0 * t)


def tileable_value_noise(h: int, w: int, freq_y: int, freq_x: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = rng.random((freq_y, freq_x), dtype=np.float32)
    yy = np.linspace(0.0, freq_y, h, endpoint=False, dtype=np.float32)
    xx = np.linspace(0.0, freq_x, w, endpoint=False, dtype=np.float32)
    yi = np.floor(yy).astype(np.int32)
    xi = np.floor(xx).astype(np.int32)
    yf = yy - yi
    xf = xx - xi
    uy = yf * yf * (3.0 - 2.0 * yf)
    ux = xf * xf * (3.0 - 2.0 * xf)
    y0 = yi % freq_y
    y1 = (yi + 1) % freq_y
    x0 = xi % freq_x
    x1 = (xi + 1) % freq_x
    v00 = grid[y0[:, None], x0[None, :]]
    v10 = grid[y0[:, None], x1[None, :]]
    v01 = grid[y1[:, None], x0[None, :]]
    v11 = grid[y1[:, None], x1[None, :]]
    a = v00 + (v10 - v00) * ux[None, :]
    b = v01 + (v11 - v01) * ux[None, :]
    return a + (b - a) * uy[:, None]


def tileable_fbm(res: int, base_freq: int = 8, octaves: int = 5, seed: int = 42) -> np.ndarray:
    acc = np.zeros((res, res), dtype=np.float32)
    amp = 0.5
    norm = 0.0
    for i in range(octaves):
        f = base_freq * (2 ** i)
        if f >= res:
            break
        acc += tileable_value_noise(res, res, f, f, seed + i * 17) * amp
        norm += amp
        amp *= 0.5
    return acc / max(1e-6, norm)


def tileable_voronoi_f1(res: int, cells: int = 10, seed: int = 99) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts = rng.random((cells, cells, 2), dtype=np.float32)
    yy = np.linspace(0.0, cells, res, endpoint=False, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, cells, res, endpoint=False, dtype=np.float32)[None, :]
    cy = np.floor(yy).astype(np.int32)
    cx = np.floor(xx).astype(np.int32)
    dmin = np.full((res, res), 1e9, dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            ny = (cy + dy) % cells
            nx = (cx + dx) % cells
            py = cy + dy + pts[ny, nx, 0]
            px = cx + dx + pts[ny, nx, 1]
            d = (yy - py) ** 2 + (xx - px) ** 2
            dmin = np.minimum(dmin, d)
    return np.clip(np.sqrt(dmin), 0.0, 1.5)


def height_to_normal_gl(hmap: np.ndarray, strength: float = 2.0) -> np.ndarray:
    """Convert periodic heightfield [0,1] into OpenGL +Y tangent-space normal [0,1] RGB."""
    dx = (np.roll(hmap, -1, axis=1) - np.roll(hmap, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(hmap, -1, axis=0) - np.roll(hmap, 1, axis=0)) * 0.5 * strength
    # In Blender image pixels row 0 = bottom (v=0), row increases upward (+Y)!
    nx = -dx
    ny = -dy
    nz = np.ones_like(hmap, dtype=np.float32)
    inv_l = 1.0 / np.sqrt(np.maximum(1e-8, nx * nx + ny * ny + nz * nz))
    rgb = np.stack([nx * inv_l, ny * inv_l, nz * inv_l], axis=-1)
    return np.clip(rgb * 0.5 + 0.5, 0.0, 1.0)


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
    mask = d > 1e-6
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mr = mask & (cmax == r)
    mg = mask & (cmax == g)
    mb = mask & (cmax == b)
    h[mr] = ((g[mr] - b[mr]) / d[mr]) % 6.0
    h[mg] = ((b[mg] - r[mg]) / d[mg]) + 2.0
    h[mb] = ((r[mb] - g[mb]) / d[mb]) + 4.0
    h /= 6.0
    s = np.where(cmax > 1e-6, d / np.maximum(cmax, 1e-6), 0.0)
    return h, s, cmax


def hsv_to_rgb_np(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    i = np.floor(h * 6.0).astype(np.int32) % 6
    f = (h * 6.0) - np.floor(h * 6.0)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    out = np.zeros(h.shape + (3,), dtype=np.float32)
    for k, (rc, gc, bc) in enumerate([(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]):
        m = i == k
        out[m, 0] = rc[m]
        out[m, 1] = gc[m]
        out[m, 2] = bc[m]
    return out


def set_bsdf_clean_invariants(mat: bpy.types.Material, rough_floor: float = 0.045) -> bpy.types.Node | None:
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


def _copy_weights_nearest(src_obj: bpy.types.Object, dst_obj: bpy.types.Object, max_influences: int = 4) -> None:
    """Transfer normalized skin weights from src_obj to dst_obj via KDTree (<= 4 influences/vert)."""
    kd = KDTree(len(src_obj.data.vertices))
    mw_s = src_obj.matrix_world
    for i, v in enumerate(src_obj.data.vertices):
        kd.insert(mw_s @ v.co, i)
    kd.balance()

    src_names = {g.index: g.name for g in src_obj.vertex_groups}
    dst_groups = {}
    for gname in src_names.values():
        g = dst_obj.vertex_groups.get(gname) or dst_obj.vertex_groups.new(name=gname)
        dst_groups[gname] = g

    mw_d = dst_obj.matrix_world
    for v in dst_obj.data.vertices:
        wp = mw_d @ v.co
        hits = kd.find_n(wp, 3)
        acc: dict[str, float] = {}
        wsum = 0.0
        for _co, idx, dist in hits:
            inv_d = 1.0 / max(dist, 0.002)
            wsum += inv_d
            for g in src_obj.data.vertices[idx].groups:
                gn = src_names.get(g.group)
                if gn and g.weight > 1e-4:
                    acc[gn] = acc.get(gn, 0.0) + g.weight * inv_d
        if not acc:
            continue
        top = sorted(acc.items(), key=lambda kv: -kv[1])[:max_influences]
        tot = sum(w for _, w in top)
        for gn, w in top:
            dst_groups[gn].add([v.index], w / tot, "REPLACE")


def _ensure_rig_modifier(obj: bpy.types.Object, arm: bpy.types.Object) -> None:
    obj.parent = arm
    obj.matrix_parent_inverse = arm.matrix_world.inverted()
    mod = next((m for m in obj.modifiers if m.type == "ARMATURE"), None)
    if mod is None:
        mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm
    mod.use_deform_preserve_volume = True


def _set_rigid_bone_weight(obj: bpy.types.Object, bone_name: str) -> None:
    obj.vertex_groups.clear()
    g = obj.vertex_groups.new(name=bone_name)
    g.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")


def _assign_box_uv(me: bpy.types.Mesh, mw: Matrix, tile_m: float = 0.22) -> None:
    uvl = me.uv_layers.get("UVMap") or me.uv_layers.new(name="UVMap")
    m3 = mw.to_3x3()
    inv_s = 1.0 / max(tile_m, 1e-4)
    for poly in me.polygons:
        n = m3 @ poly.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for li in poly.loop_indices:
            p = mw @ me.vertices[me.loops[li].vertex_index].co
            if az >= ax and az >= ay:
                uvl.data[li].uv = (p.x * inv_s, p.y * inv_s)
            elif ax >= ay:
                uvl.data[li].uv = (p.y * inv_s, p.z * inv_s)
            else:
                uvl.data[li].uv = (p.x * inv_s, p.z * inv_s)


def _remove_obj(obj: bpy.types.Object | None) -> None:
    if obj is None:
        return
    data = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    if data and data.users == 0 and isinstance(data, bpy.types.Mesh):
        bpy.data.meshes.remove(data)


# ---------------------------------------------------------------------------
# STAGE B1: Coherent C1 Spatial Proportion Upgrade (Zero Bone Edits!)
# ---------------------------------------------------------------------------

def apply_coherent_proportions(meshes: list[bpy.types.Object]) -> dict:
    """Thicken neck/traps, broaden chest/shoulders/waist/vest, fill cargo thighs/calves.

    Uses ONE continuous world-space C1 vector field across body + attached gear so straps,
    vest, pockets, holster, belt, radio, and kneepads stay 100% locked with zero pokes!
    """
    skip_exact = {
        "Marcus_Eyes", "Marcus_Eyebrows", "Marcus_Eyelashes", "Marcus_Teeth", "Marcus_Tongue",
        "Marcus_Glove_L", "Marcus_Glove_R", "Bandage_Gauze_L",
    }
    skip_prefixes = ("Helmet_", "Goggles_", "ComTac_", "BoomMic_", "Chinstrap_", "Nape_", "Boot_")
    # Note: Antenna and Patch stay attached via the exact same spatial field!
    modified = {}
    for o in meshes:
        if o.name in skip_exact or o.name.startswith(skip_prefixes):
            continue
        mw = o.matrix_world
        mwi = mw.inverted()
        is_head = (o.name == "Marcus_HeadFaceNeck")
        cnt = 0
        for v in o.data.vertices:
            w = mw @ v.co
            dx = dy = dz = 0.0
            ax = abs(w.x)

            # 1) Neck & upper trapezius thickening (z in [1.545, 1.655], exclude jaw/chin y < -0.068)
            if 1.545 < w.z < 1.655 and ax < 0.14 and w.y > -0.072:
                tz = sstep_f(1.545, 1.592, w.z) * (1.0 - sstep_f(1.618, 1.655, w.z))
                ty = sstep_f(-0.072, -0.042, w.y)
                tx = sstep_f(0.0, 0.032, ax) * (1.0 - sstep_f(0.095, 0.14, ax))
                if is_head:
                    dx += math.copysign(0.0085 * tz * ty * tx, w.x)
                    dy += 0.0040 * tz * ty * sstep_f(-0.04, 0.03, w.y)
                elif "Collar" in o.name or "ZipTape" in o.name:
                    dx += math.copysign(0.0078 * tz * ty * tx, w.x)
                    dy += 0.0035 * tz * ty * sstep_f(-0.04, 0.03, w.y)
                else:
                    dx += math.copysign(0.0065 * tz * ty * tx, w.x)

            # 2) Broaden chest, shoulders, deltoids, plate carrier, & remove pinched hourglass waist
            if 0.94 < w.z < 1.62 and ax < 0.42:
                # Upper chest/vest/waist band: smooth lateral push peaking across ribcage & vest
                t_up = sstep_f(0.94, 1.07, w.z)
                t_dn = 1.0 - sstep_f(1.54, 1.62, w.z)
                # Stronger across chest/deltoid (z=1.30..1.52) and gentle fill across waist (z=1.08..1.28)
                chest_boost = 0.0145 + 0.0065 * sstep_f(1.22, 1.44, w.z)
                # Smoothly keep centerline pinned (x=0 -> dx=0), ramp fully by |x|=0.11m, taper off down forearm >0.30
                rad_x = sstep_f(0.0, 0.115, ax) * (1.0 - sstep_f(0.28, 0.42, ax))
                # Slight forward-back volume on torso/vest too (+4mm chest thickness)
                dx += math.copysign(chest_boost * t_up * t_dn * rad_x, w.x)
                y_env = sstep_f(1.06, 1.24, w.z) * (1.0 - sstep_f(1.51, 1.59, w.z)) * (1.0 - sstep_f(0.18, 0.30, ax))
                dy += math.copysign(0.0045 * y_env * sstep_f(0.0, 0.06, abs(w.y)), w.y)
                # Fuller deltoid/bicep vertical sleeve mass (preserve arm bone centerline z=1.518)
                if 0.14 < ax < 0.44 and 1.40 < w.z < 1.60:
                    arm_t = sstep_f(0.14, 0.22, ax) * (1.0 - sstep_f(0.36, 0.44, ax))
                    dz_rel = w.z - 1.518
                    dz += dz_rel * 0.14 * arm_t

            # 3) Fuller straight-cut cargo thighs & bloused calves (keeps crotch clear & boot collar locked at z=0.225!)
            if 0.225 < w.z < 0.96 and not is_head:
                # Separate leg axis centerlines smoothly
                if ax > 0.020:
                    cx = math.copysign(0.148 + 0.032 * (1.0 - sstep_f(0.24, 0.72, w.z)), w.x)
                    t_z = sstep_f(0.225, 0.31, w.z) * (1.0 - sstep_f(0.88, 0.96, w.z))
                    # Peak fuller thigh (z=0.68..0.82) & cargo bloused calf (z=0.30..0.44)
                    thigh_w = 0.0115 * sstep_f(0.55, 0.72, w.z) * (1.0 - sstep_f(0.86, 0.96, w.z))
                    calf_w = 0.0085 * sstep_f(0.23, 0.33, w.z) * (1.0 - sstep_f(0.45, 0.56, w.z))
                    knee_w = 0.0060 * sstep_f(0.44, 0.52, w.z) * (1.0 - sstep_f(0.58, 0.66, w.z))
                    mag = (thigh_w + calf_w + knee_w) * t_z
                    # Protect crotch inner gap (|x| < 0.055) from expanding inward
                    rx = w.x - cx
                    inner_guard = sstep_f(0.020, 0.068, ax) if rx * w.x < 0 else 1.0
                    # Slightly widen outer thigh profile matching ref's stocky tactical silhouette
                    lat_dir = math.copysign(1.0, rx) if abs(rx) > 0.004 else 0.0
                    dx += lat_dir * mag * inner_guard * sstep_f(0.0, 0.045, abs(rx))
                    dy += (w.y * 0.045) * t_z * inner_guard

            if abs(dx) > 1e-6 or abs(dy) > 1e-6 or abs(dz) > 1e-6:
                v.co = mwi @ Vector((w.x + dx, w.y + dy, w.z + dz))
                cnt += 1
        if cnt:
            o.data.update()
            modified[o.name] = cnt

    # Slightly pull top mandarin collar lip neatly toward thickened neck (eliminates neck gap)
    collar = bpy.data.objects.get("Shirt_Mandarin_Collar")
    if collar:
        mw = collar.matrix_world
        mwi = mw.inverted()
        for v in collar.data.vertices:
            w = mw @ v.co
            if w.z > 1.565 and w.y > -0.065:
                t = sstep_f(1.565, 1.613, w.z)
                w.x *= (1.0 - 0.06 * t)
                w.y = w.y * (1.0 - 0.04 * t)
                v.co = mwi @ w
        collar.data.update()

    return {"modified_objects": len(modified), "collar_fitted": collar is not None}


def slim_marcus_boots_centered(meshes: list[bpy.types.Object]) -> dict:
    """Slim bulbous boot toe caps symmetrically around each boot's actual X centerline (+-0.185 m).

    Keeps Boot_Outsole_* lowest vertices strictly pinned at Z = 0.000000 m!
    """
    modified = []
    boot_objs = [o for o in meshes if o.name.startswith("Boot_")]
    # Compute exact X centerlines from outsoles
    cx_map = {}
    for side in ("L", "R"):
        out_o = bpy.data.objects.get(f"Boot_Outsole_{side}")
        if out_o:
            xs = [(out_o.matrix_world @ v.co).x for v in out_o.data.vertices]
            cx_map[side] = 0.5 * (min(xs) + max(xs))
        else:
            cx_map[side] = 0.186 if side == "L" else -0.186

    for o in boot_objs:
        if any(k in o.name for k in ("Outsole", "Midsole")):
            continue
        side = "L" if o.name.endswith("_L") else ("R" if o.name.endswith("_R") else None)
        if not side:
            continue
        cx = cx_map[side]
        mw = o.matrix_world
        mwi = mw.inverted()
        cnt = 0
        for v in o.data.vertices:
            w = mw @ v.co
            moved_v = False
            if w.y < -0.035 and 0.028 < w.z < 0.135:
                t_y = sstep_f(-0.035, -0.185, w.y)
                t_z = math.sin(max(0.0, min(1.0, (w.z - 0.028) / 0.072)) * math.pi * 0.88)
                w.z -= 0.0140 * t_y * t_z
                w.x = cx + (w.x - cx) * (1.0 - 0.130 * (t_y ** 1.2))
                moved_v = True
            if -0.055 < w.y < 0.035 and 0.025 < w.z < 0.095:
                t_arch = math.sin(max(0.0, min(1.0, (w.y + 0.055) / 0.090)) * math.pi)
                w.x = cx + (w.x - cx) * (1.0 - 0.055 * t_arch)
                moved_v = True
            if moved_v:
                v.co = mwi @ w
                cnt += 1
        if cnt:
            o.data.update()
            modified.append({"name": o.name, "verts": cnt})

    # Verify/enforce Outsole dead-flat Z=0.000000 m
    min_z = 1e9
    for side in ("L", "R"):
        out_o = bpy.data.objects.get(f"Boot_Outsole_{side}")
        if out_o:
            mw = out_o.matrix_world
            mwi = mw.inverted()
            mz = min((mw @ v.co).z for v in out_o.data.vertices)
            min_z = min(min_z, mz)
            if abs(mz) > 1e-5:
                for v in out_o.data.vertices:
                    w = mw @ v.co
                    w.z -= mz
                    v.co = mwi @ w
                out_o.data.update()
    return {"cx_map": cx_map, "modified": modified, "outsole_min_z": round(min_z, 6)}


def tighten_helmet_goggle_framing() -> dict:
    """Lower helmet/goggles/headset assembly slightly so front rim hugs closer over brow matching ref."""
    brows = bpy.data.objects.get("Marcus_Eyebrows")
    brow_max_z = max((brows.matrix_world @ v.co).z for v in brows.data.vertices) if brows else 1.758
    rim = bpy.data.objects.get("Helmet_Rim_Trim")
    front_rim_z = 1.78
    if rim:
        pts = [(rim.matrix_world @ v.co).z for v in rim.data.vertices if (rim.matrix_world @ v.co).y < -0.14]
        if pts:
            front_rim_z = min(pts)
    drop = min(0.012, max(0.0, front_rim_z - (brow_max_z + 0.006)))
    if drop <= 0.001:
        drop = 0.006  # gentle snug seating
    prefixes = ("Helmet_", "Goggles_", "ComTac_", "BoomMic_", "Chinstrap_", "Nape_")
    shifted = 0
    for o in bpy.data.objects:
        if o.type == "MESH" and o.name.startswith(prefixes):
            mw = o.matrix_world
            mwi = mw.inverted()
            for v in o.data.vertices:
                w = mw @ v.co
                w.z -= drop
                v.co = mwi @ w
            o.data.update()
            shifted += 1
    return {"brow_max_z": round(brow_max_z, 4), "front_rim_z_before": round(front_rim_z, 4), "dropped_m": round(drop, 4), "shifted_objs": shifted}


# ---------------------------------------------------------------------------
# STAGE B4: Prop Upgrades (MOLLE relief, 3 Ribbed PMAGs, Whip Antenna,
#           Twin Dark-Olive Hip Pouch, Layered Frayed Gauze Bandage)
# ---------------------------------------------------------------------------

def upgrade_molle_and_pouch_relief() -> dict:
    """Deepen horizontal MOLLE shadow relief on vest pouches & darken flat right velcro slab."""
    pushed = 0
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        if o.name.startswith(("Vest_FrontPlateBag_MOLLE", "Vest_MagPouch_")) and "VelcroPad" not in o.name:
            if "MOLLE" in o.name or "Bartack" in o.name:
                mw = o.matrix_world
                mwi = mw.inverted()
                for v in o.data.vertices:
                    w = mw @ v.co
                    if w.y < -0.12:
                        w.y -= 0.0024
                        v.co = mwi @ w
                o.data.update()
                pushed += 1
        elif o.name.startswith("Vest_RearPack_MOLLE_"):
            mw = o.matrix_world
            mwi = mw.inverted()
            for v in o.data.vertices:
                w = mw @ v.co
                w.y += 0.0022
                v.co = mwi @ w
            o.data.update()
            pushed += 1

    # Thicken bungee shock cords slightly (4mm read)
    for cname in ("Vest_MagBungee_Left", "Vest_MagBungee_Center", "Vest_MagBungee_Right"):
        o = bpy.data.objects.get(cname)
        if o:
            mw = o.matrix_world
            mwi = mw.inverted()
            ctr = sum((mw @ v.co for v in o.data.vertices), Vector()) / len(o.data.vertices)
            for v in o.data.vertices:
                w = mw @ v.co
                rel = w - ctr
                w = ctr + Vector((rel.x * 1.0, rel.y * 1.35, rel.z * 1.45))
                v.co = mwi @ w
            o.data.update()

    # Slim Vest_MagPouch_Right_VelcroPad so it looks like a sleek inset loop patch, not a protruding slab
    vp = bpy.data.objects.get("Vest_MagPouch_Right_VelcroPad")
    if vp:
        mw = vp.matrix_world
        mwi = mw.inverted()
        for v in vp.data.vertices:
            w = mw @ v.co
            w.y += 0.0018
            v.co = mwi @ w
        vp.data.update()
    return {"molle_pushed": pushed}


def upgrade_front_pmags(arm: bpy.types.Object) -> dict:
    """Replace flat 124-vert PMAG bricks with detailed ribbed 5.56 PMAGs + flared baseplate/floorplate lips."""
    mat_mag = bpy.data.materials.get("Mat_Mag_Polymer")
    rebuilt = []
    for slot_name in ("Left", "Center", "Right"):
        old = bpy.data.objects.get(f"Vest_PMAG_556_{slot_name}")
        if old is None:
            continue
        # Capture bounds & remove old object FIRST so new name has no .001 suffix!
        mw = old.matrix_world
        pts = [mw @ v.co for v in old.data.vertices]
        cx = 0.5 * (min(p.x for p in pts) + max(p.x for p in pts))
        cy = 0.5 * (min(p.y for p in pts) + max(p.y for p in pts))
        z0 = min(p.z for p in pts)
        z1 = max(p.z for p in pts) + 0.006  # crisp protruding silhouette above pouch lip
        w = max(0.056, (max(p.x for p in pts) - min(p.x for p in pts)) * 0.94)
        d = max(0.022, min(0.028, (max(p.y for p in pts) - min(p.y for p in pts)) * 0.92))
        _remove_obj(old)

        yaw = math.radians(10.0 if slot_name == "Left" else (-10.0 if slot_name == "Right" else 0.0))
        tilt_x = math.radians(3.5)

        bm = bmesh.new()
        hw, hd = w * 0.5, d * 0.5
        # Clean rounded beveled core magazine body
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(w, d, z1 - z0), verts=bm.verts)
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.0022, segments=2, affect="EDGES", clamp_overlap=True)
        bmesh.ops.translate(bm, verts=bm.verts, vec=(0.0, 0.0, 0.5 * (z0 + z1)))

        def _append_box(center: tuple, size: tuple, bev: float = 0.0012):
            sub = bmesh.new()
            bmesh.ops.create_cube(sub, size=1.0)
            bmesh.ops.scale(sub, vec=size, verts=sub.verts)
            bmesh.ops.bevel(sub, geom=list(sub.edges), offset=bev, segments=1, affect="EDGES", clamp_overlap=True)
            bmesh.ops.translate(sub, vec=center, verts=sub.verts)
            vmap = {v.index: bm.verts.new(v.co) for v in sub.verts}
            for f in sub.faces:
                bm.faces.new([vmap[v.index] for v in f.verts])
            sub.free()

        # Flared PMAG polymer floorplate lip at top (z1)
        _append_box((0.0, 0.0, z1 - 0.0055), (w + 0.0052, d + 0.0044, 0.011), 0.0016)
        # 5 crisp horizontal reinforcement ribs wrapping front & side faces (authentic Gen M3 read, ZERO checkerboard!)
        for ir in range(5):
            rz = z0 + (z1 - z0) * (0.28 + ir * 0.125)
            _append_box((0.0, -hd - 0.0004, rz), (w * 0.92, 0.0030, 0.0052), 0.0008)
        # 2 crisp subtle vertical edge spine rails flanking the front recess
        for sx in (-hw * 0.84, hw * 0.84):
            _append_box((sx, -hd - 0.0003, 0.5 * (z0 + z1)), (0.0062, 0.0028, (z1 - z0) * 0.86), 0.0008)

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mid_z = 0.5 * (z0 + z1)
        rot_m = Euler((tilt_x, 0.0, yaw), "XYZ").to_matrix().to_4x4()
        bmesh.ops.translate(bm, verts=bm.verts, vec=(0.0, 0.0, -mid_z))
        bmesh.ops.transform(bm, verts=bm.verts, matrix=rot_m)
        bmesh.ops.translate(bm, verts=bm.verts, vec=(cx, cy, mid_z))

        me = bpy.data.meshes.new(f"Vest_PMAG_556_{slot_name}")
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = True
        _assign_box_uv(me, Matrix.Identity(4), tile_m=0.14)
        obj = bpy.data.objects.new(f"Vest_PMAG_556_{slot_name}", me)
        obj.data.name = obj.name
        if mat_mag:
            obj.data.materials.append(mat_mag)
        bpy.context.scene.collection.objects.link(obj)
        _set_rigid_bone_weight(obj, "mixamorig:Spine2")
        _ensure_rig_modifier(obj, arm)
        rebuilt.append(obj.name)
    return {"rebuilt_pmags": rebuilt}


def upgrade_radio_whip_antenna() -> dict:
    """Thicken and extend Vest_Antenna_Whip_Left so it reads cleanly above Marcus's left shoulder."""
    whip = bpy.data.objects.get("Vest_Antenna_Whip_Left")
    cap = bpy.data.objects.get("Vest_Antenna_TipCap")
    if not whip:
        return {"ok": False}
    mw = whip.matrix_world
    mwi = mw.inverted()
    zs = [(mw @ v.co).z for v in whip.data.vertices]
    z0, z1 = min(zs), max(zs)
    # Group vertices into Z bins to estimate centerline and thicken radially 1.85x + stretch +0.065m up
    pts_all = [mw @ v.co for v in whip.data.vertices]
    base_pts = [p for p in pts_all if p.z < z0 + 0.03]
    top_pts = [p for p in pts_all if p.z > z1 - 0.03]
    base_c = sum(base_pts, Vector()) / max(1, len(base_pts))
    top_c = sum(top_pts, Vector()) / max(1, len(top_pts))
    ext_z = 0.058
    top_target_x = base_c.x - 0.012
    for v in whip.data.vertices:
        w = mw @ v.co
        tz = max(0.0, min(1.0, (w.z - z0) / max(1e-4, z1 - z0)))
        # Pure smooth C-infinity linear interpolation between base & top (ZERO bin kink!)
        cx_orig = base_c.x + (top_c.x - base_c.x) * tz
        cy_orig = base_c.y + (top_c.y - base_c.y) * tz
        cx_new = base_c.x + (top_target_x - base_c.x) * tz
        scale_r = 2.0 - 0.35 * tz
        w.x = cx_new + (w.x - cx_orig) * scale_r
        w.y = cy_orig + (w.y - cy_orig) * scale_r
        w.z = w.z + ext_z * tz
        v.co = mwi @ w
    whip.data.update()
    if cap:
        mw_c = cap.matrix_world
        mwi_c = mw_c.inverted()
        c_pts = [mw_c @ v.co for v in cap.data.vertices]
        cc = sum(c_pts, Vector()) / len(c_pts)
        for v in cap.data.vertices:
            w = mw_c @ v.co
            w = Vector((top_target_x, cc.y, cc.z + ext_z)) + (w - cc) * 1.35
            v.co = mwi_c @ w
        cap.data.update()
    return {"ok": True, "new_z_max": round(z1 + ext_z, 4)}


def rebuild_twin_olive_hip_pouch(arm: bpy.types.Object) -> dict:
    """Replace 3-cell side-lined bright olive pouch with twin dark-olive mag pouch angled fwd on left hip."""
    old_objs = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("Pouch_OliveLeft_")]
    for o in old_objs:
        _remove_obj(o)

    mat_olive = bpy.data.materials.get("Mat_Pouch_OliveCordura")
    mat_web = bpy.data.materials.get("Mat_Webbing_BlackNylon") or bpy.data.materials.get("Mat_Webbing_Black")
    mat_hw = bpy.data.materials.get("Mat_Hardware_CobraAnodized") or bpy.data.materials.get("Mat_Hardware_Black_Anodized")

    # Anchor cleanly at left hip belt (updated post-broadening chest/waist!)
    belt = bpy.data.objects.get("Belt_Main") or bpy.data.objects.get("Pants_Waistband")
    anchor_x = 0.195
    if belt:
        pts = [(belt.matrix_world @ v.co) for v in belt.data.vertices if (belt.matrix_world @ v.co).x > 0.12 and abs((belt.matrix_world @ v.co).y) < 0.08]
        if pts:
            anchor_x = max(p.x for p in pts) + 0.004
    anchor = Vector((anchor_x, -0.025, 1.008))
    yaw = math.radians(-50.0)  # angled forward-left so BOTH twin cells read unmistakably from Front & 3/4!
    tilt_y = math.radians(-5.0)
    rot_m = Euler((0.0, tilt_y, yaw), "XYZ").to_matrix().to_4x4()

    def _add_beveled_box(name: str, bm_target: bmesh.types.BMesh, center: tuple, size: tuple, bevel_w: float = 0.0045):
        sub = bmesh.new()
        bmesh.ops.create_cube(sub, size=1.0)
        bmesh.ops.scale(sub, vec=size, verts=sub.verts)
        bmesh.ops.bevel(sub, geom=list(sub.edges), offset=bevel_w, segments=2, affect="EDGES", clamp_overlap=True)
        bmesh.ops.translate(sub, vec=center, verts=sub.verts)
        # copy into target
        vmap = {}
        for v in sub.verts:
            vmap[v.index] = bm_target.verts.new(v.co)
        for f in sub.faces:
            bm_target.faces.new([vmap[v.index] for v in f.verts])
        sub.free()

    bm_olive = bmesh.new()
    bm_web = bmesh.new()
    bm_hw = bmesh.new()

    # Twin cells (local X = outward from hip, local Y = along belt front-to-back)
    for dy_cell in (-0.026, 0.026):
        # Main rounded mag cell body (4.6cm wide x 3.2cm thick x 11.4cm tall)
        _add_beveled_box("cell", bm_olive, (0.017, dy_cell, -0.006), (0.034, 0.045, 0.114), 0.006)
        # Folded overlapping top flap
        _add_beveled_box("flap", bm_olive, (0.019, dy_cell, 0.031), (0.038, 0.048, 0.056), 0.006)
        # Vertical black webbing strap running over flap down front face
        _add_beveled_box("vstrap", bm_web, (0.039, dy_cell, 0.004), (0.005, 0.017, 0.096), 0.0015)
        # Belt keeper loop behind cell
        _add_beveled_box("keeper", bm_web, (-0.005, dy_cell, 0.024), (0.010, 0.020, 0.068), 0.002)
        # Metal/polymer snap button near bottom of flap
        _add_beveled_box("snap", bm_hw, (0.043, dy_cell, -0.004), (0.005, 0.010, 0.010), 0.0018)
        # Small top tension lip buckle
        _add_beveled_box("buck", bm_hw, (0.039, dy_cell, 0.052), (0.006, 0.019, 0.009), 0.0015)

    # Rear backing plate bridging twin cells cleanly
    _add_beveled_box("back", bm_olive, (0.002, 0.0, 0.005), (0.008, 0.096, 0.104), 0.002)

    created = []
    for name, bm, mat in (
        ("Pouch_OliveLeft_TwinBody", bm_olive, mat_olive),
        ("Pouch_OliveLeft_TwinStraps", bm_web, mat_web),
        ("Pouch_OliveLeft_TwinHardware", bm_hw, mat_hw),
    ):
        bmesh.ops.transform(bm, verts=bm.verts, matrix=rot_m)
        bmesh.ops.translate(bm, verts=bm.verts, vec=anchor)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = True
        _assign_box_uv(me, Matrix.Identity(4), tile_m=0.16)
        obj = bpy.data.objects.new(name, me)
        obj.data.name = name
        if mat:
            obj.data.materials.append(mat)
        bpy.context.scene.collection.objects.link(obj)
        _set_rigid_bone_weight(obj, "mixamorig:Hips")
        _ensure_rig_modifier(obj, arm)
        created.append(name)

    return {"removed_old": len(old_objs), "created": created, "anchor": [round(c, 4) for c in anchor]}


def rebuild_layered_frayed_bandage(arm: bpy.types.Object) -> dict:
    """Replace smooth painted cylinder Bandage_Gauze_L with 8 overlapping frayed layered cloth wraps."""
    old = bpy.data.objects.get("Bandage_Gauze_L")
    fore = bpy.data.objects.get("Forearm_Bare_L")
    mat_gauze = bpy.data.materials.get("Mat_Bandage_BloodiedGauze")
    if not fore:
        return {"ok": False}

    # Measure bare forearm radius profile along world X in [0.625, 0.742]
    mw_f = fore.matrix_world
    f_pts = [mw_f @ v.co for v in fore.data.vertices]
    x_min, x_max = 0.625, 0.742

    def _forearm_slice(x: float) -> tuple[Vector, float, float]:
        slab = [p for p in f_pts if abs(p.x - x) < 0.013]
        if len(slab) < 8:
            slab = [p for p in f_pts if abs(p.x - x) < 0.025]
        cy = sum(p.y for p in slab) / len(slab)
        cz = sum(p.z for p in slab) / len(slab)
        ry = max(abs(p.y - cy) for p in slab)
        rz = max(abs(p.z - cz) for p in slab)
        return Vector((x, cy, cz)), ry, rz

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    rng = np.random.default_rng(77)

    n_strips = 7
    n_circ = 56
    n_width = 5
    for si in range(n_strips):
        t_s = si / (n_strips - 1)
        x_ctr = x_min + 0.011 + t_s * (x_max - x_min - 0.022)
        strip_w = float(0.027 + rng.uniform(-0.001, 0.002))
        tilt = float(0.0045 if si % 2 == 0 else -0.0035)  # natural alternating helical pitch
        # Crisp subtle 0.7-1.1mm staggered overlap steps (real shadows without pie-crust ridges!)
        base_rad_pad = 0.0016 + (si % 2) * 0.0009 + (0.0006 if si in (2, 3, 4) else 0.0)
        thick = 0.00095
        phase_fray = float(rng.uniform(0.0, math.pi * 2.0))

        outer_rings, inner_rings = [], []
        for iw in range(n_width):
            tw = iw / (n_width - 1)
            o_ring, i_ring = [], []
            for ic in range(n_circ):
                ang = (ic / n_circ) * math.pi * 2.0
                edge_f = 1.0 if (iw == 0 or iw == n_width - 1) else 0.20
                fray = edge_f * (0.00038 * math.sin(ang * 7.0 + phase_fray) + 0.00022 * math.cos(ang * 13.0 - si))
                x_pos = x_ctr + (tw - 0.5) * strip_w + math.sin(ang + si * 0.75) * tilt + fray
                c, ry, rz = _forearm_slice(x_pos)
                crinkle = 0.00028 * math.sin(ang * 5.0 + tw * 2.5 + si * 1.1) + 0.00018 * math.cos(ang * 11.0 + si)
                slope = 0.00085 * tw if si % 2 == 0 else 0.00085 * (1.0 - tw)
                r_out_y = ry + base_rad_pad + slope + thick + crinkle
                r_out_z = rz + base_rad_pad + slope + thick + crinkle
                r_in_y = r_out_y - thick
                r_in_z = r_out_z - thick
                o_ring.append(bm.verts.new((x_pos, c.y + math.cos(ang) * r_out_y, c.z + math.sin(ang) * r_out_z)))
                i_ring.append(bm.verts.new((x_pos, c.y + math.cos(ang) * r_in_y, c.z + math.sin(ang) * r_in_z)))
            outer_rings.append(o_ring)
            inner_rings.append(i_ring)

        def _vx(vtx):
            return max(0.0, min(1.0, (vtx.co.x - x_min) / max(1e-4, x_max - x_min)))

        for iw in range(n_width - 1):
            for ic in range(n_circ):
                jn = (ic + 1) % n_circ
                vs_o = (outer_rings[iw][ic], outer_rings[iw + 1][ic], outer_rings[iw + 1][jn], outer_rings[iw][jn])
                f_out = bm.faces.new(vs_o)
                u0 = ic / n_circ
                u1 = (ic + 1) / n_circ
                for lp, u_c, vv in zip(f_out.loops, (u0, u0, u1, u1), vs_o):
                    lp[uv_layer].uv = (u_c, _vx(vv))
                vs_i = (inner_rings[iw][jn], inner_rings[iw + 1][jn], inner_rings[iw + 1][ic], inner_rings[iw][ic])
                f_in = bm.faces.new(vs_i)
                for lp, u_c, vv in zip(f_in.loops, (u1, u1, u0, u0), vs_i):
                    lp[uv_layer].uv = (u_c, _vx(vv))

        for ic in range(n_circ):
            jn = (ic + 1) % n_circ
            vs_l = (inner_rings[0][ic], outer_rings[0][ic], outer_rings[0][jn], inner_rings[0][jn])
            f_l = bm.faces.new(vs_l)
            vs_r = (outer_rings[-1][ic], inner_rings[-1][ic], inner_rings[-1][jn], outer_rings[-1][jn])
            f_r = bm.faces.new(vs_r)
            for lp, vv in zip(f_l.loops, vs_l):
                lp[uv_layer].uv = (ic / n_circ, _vx(vv))
            for lp, vv in zip(f_r.loops, vs_r):
                lp[uv_layer].uv = (ic / n_circ, _vx(vv))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _remove_obj(old)
    me = bpy.data.meshes.new("Bandage_Gauze_L")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    obj = bpy.data.objects.new("Bandage_Gauze_L", me)
    obj.data.name = "Bandage_Gauze_L"
    if mat_gauze:
        obj.data.materials.append(mat_gauze)
    bpy.context.scene.collection.objects.link(obj)
    _copy_weights_nearest(fore, obj, max_influences=4)
    _ensure_rig_modifier(obj, arm)
    return {"ok": True, "verts": len(me.vertices), "faces": len(me.polygons), "strips": n_strips}


# ---------------------------------------------------------------------------
# STAGE C: Analytic Directional Cloth Folds & Physical Strap Indentation
# ---------------------------------------------------------------------------

def sculpt_directional_cloth_folds() -> dict:
    """Break vacuum-sealed wetsuit cloth with realistic directional compression folds (zero blobby noise!)."""
    stats = {}

    # 1) Rolled combat shirt sleeves (L & R) — outward-biased folds + clean cuff/armpit clearance!
    for side in ("L", "R"):
        s = bpy.data.objects.get(f"Shirt_Sleeve_{side}")
        if s:
            mw = s.matrix_world
            mwi = mw.inverted()
            sgn = 1.0 if side == "L" else -1.0
            for v in s.data.vertices:
                w = mw @ v.co
                ax = abs(w.x)
                ry, rz = w.y, w.z - 1.518
                rl = math.hypot(ry, rz)
                if ax < 0.25 and w.z < 1.48 and rl > 0.015:
                    pit_flare = 0.0038 * (1.0 - sstep_f(0.18, 0.25, ax))
                    w.y += (ry / rl) * pit_flare
                    w.z += (rz / rl) * pit_flare
                if 0.20 < ax < 0.53 and rl > 0.015:
                    ang = math.atan2(rz, ry)
                    t_cuff = sstep_f(0.39, 0.51, ax) * (1.0 - sstep_f(0.51, 0.535, ax))
                    t_pit = sstep_f(0.20, 0.27, ax) * (1.0 - sstep_f(0.32, 0.38, ax))
                    f1 = math.sin(ax * 68.0 + math.sin(ang * 2.0 + sgn) * 1.45)
                    f2 = math.sin(ax * 132.0 - math.cos(ang * 3.0) * 1.1)
                    f3 = math.sin(ax * 42.0 + ang * 1.0 * sgn)
                    amp = (0.0028 + 0.0030 * t_cuff + 0.0022 * t_pit) * sstep_f(0.20, 0.25, ax) * (1.0 - sstep_f(0.50, 0.535, ax))
                    raw = amp * (0.58 * f1 + 0.26 * f2 + 0.16 * f3)
                    disp = max(-0.0008, raw) + 0.0012 * sstep_f(0.20, 0.25, ax)
                    w.y += (ry / rl) * disp
                    w.z += (rz / rl) * disp
                v.co = mwi @ w
            s.data.update()
            stats[s.name] = len(s.data.vertices)

        # Gentle flush wrist cuff roll with +2.0mm clearance (ZERO sawtooth clipping into forearm skin!)
        cuff = bpy.data.objects.get(f"Shirt_Cuff_Roll_{side}")
        if cuff:
            mw = cuff.matrix_world
            mwi = mw.inverted()
            xs = [(mw @ v.co).x for v in cuff.data.vertices]
            x_outer = max(xs) if side == "L" else min(xs)
            x_inner = min(xs) if side == "L" else max(xs)
            for v in cuff.data.vertices:
                w = mw @ v.co
                ang = math.atan2(w.z - 1.518, w.y)
                ry, rz = w.y, w.z - 1.518
                rl = math.hypot(ry, rz)
                if rl > 0.02:
                    t_distal = sstep_f(abs(x_inner), abs(x_outer), abs(w.x))
                    hug = 0.0020 - 0.0015 * t_distal
                    d = hug + 0.0008 * (0.65 * math.sin(ang * 7.0 + w.x * 75.0) + 0.35 * math.cos(ang * 13.0 - w.x * 110.0))
                    w.y += (ry / rl) * d
                    w.z += (rz / rl) * d
                    v.co = mwi @ w
            cuff.data.update()

    # Relax sharp fold pinch on left edge of Shirt_Mandarin_Collar
    collar = bpy.data.objects.get("Shirt_Mandarin_Collar")
    if collar:
        mw = collar.matrix_world
        mwi = mw.inverted()
        for v in collar.data.vertices:
            w = mw @ v.co
            if w.z > 1.575 and w.y < -0.025 and w.x > 0.015:
                w.z -= 0.004 * sstep_f(1.575, 1.610, w.z)
                v.co = mwi @ w
        collar.data.update()

    # 2) Heather grey knit torso side/waist compression folds + tuck bottom hem cleanly INSIDE pants waistband!
    torso = bpy.data.objects.get("Shirt_Knit_Torso")
    if torso:
        mw = torso.matrix_world
        mwi = mw.inverted()
        for v in torso.data.vertices:
            w = mw @ v.co
            rl = math.hypot(w.x, w.y)
            if 1.05 < w.z < 1.19 and rl > 0.05:
                ang = math.atan2(w.y, w.x)
                env = sstep_f(1.05, 1.09, w.z) * (1.0 - sstep_f(1.14, 1.19, w.z))
                f = 0.6 * math.sin(w.z * 96.0 + math.sin(ang * 3.0) * 1.2) + 0.4 * math.sin(w.z * 165.0 + ang * 2.0)
                d = 0.0026 * env * f
                w.x += (w.x / rl) * d
                w.y += (w.y / rl) * d
            if w.z < 1.052 and rl > 0.05:
                tuck = sstep_f(1.052, 1.022, w.z)
                w.x *= (1.0 - 0.045 * tuck)
                w.y *= (1.0 - 0.050 * tuck)
            v.co = mwi @ w
        torso.data.update()
        stats[torso.name] = len(torso.data.vertices)

    # 3) Cargo pants: cat-whisker hip folds, mid-thigh pleats, behind-knee bunching & calf blousing!
    pants = bpy.data.objects.get("Pants_MainShell")
    if pants:
        mw = pants.matrix_world
        mwi = mw.inverted()
        for v in pants.data.vertices:
            w = mw @ v.co
            ax = abs(w.x)
            sgn = 1.0 if w.x >= 0 else -1.0
            cx = sgn * (0.155 if w.z > 0.65 else 0.175)
            rx, ry = w.x - cx, w.y
            rl = math.hypot(rx, ry)
            if rl < 0.025:
                continue
            ang = math.atan2(ry, rx)
            disp = 0.0
            # (a) Hip / crotch diagonal cat-whisker folds (z in 0.72..0.96)
            if 0.72 < w.z < 0.96:
                env = sstep_f(0.72, 0.78, w.z) * (1.0 - sstep_f(0.90, 0.96, w.z))
                # Slant downward away from crotch centerline
                whisker = math.sin((w.z - ax * 0.68) * 78.0 + math.sin(ang * 2.0) * 0.9)
                whisker2 = math.sin((w.z + ax * 0.42) * 124.0 + ang)
                disp += 0.0044 * env * (0.68 * whisker + 0.32 * whisker2)
            # (b) Mid-thigh relaxed cargo drape creases (z in 0.57..0.75)
            if 0.57 < w.z < 0.75:
                env = sstep_f(0.57, 0.63, w.z) * (1.0 - sstep_f(0.69, 0.75, w.z))
                d1 = math.sin(w.z * 62.0 + math.cos(ang * 2.0) * 1.4)
                d2 = math.sin(ang * 4.0 + w.z * 26.0)
                disp += 0.0038 * env * (0.65 * d1 + 0.35 * d2)
            # (c) Behind-knee & side-knee accordion bunching (z in 0.45..0.62, skip front under kneepad shell!)
            if 0.45 < w.z < 0.62 and (w.y > -0.01 or abs(rx) > 0.055):
                env = sstep_f(0.45, 0.50, w.z) * (1.0 - sstep_f(0.57, 0.62, w.z)) * sstep_f(-0.01, 0.04, w.y)
                disp += 0.0048 * env * math.sin(w.z * 112.0 + math.sin(ang * 3.0) * 0.8)
            # (d) Lower calf blousing / stacked boot-top folds (z in 0.21..0.46)
            if 0.21 < w.z < 0.46:
                env = sstep_f(0.21, 0.27, w.z) * (1.0 - sstep_f(0.40, 0.46, w.z))
                blouse = math.sin(w.z * 84.0 + math.sin(ang * 2.0 + sgn * 0.7) * 1.65)
                blouse2 = math.sin(w.z * 145.0 - ang * 2.0)
                disp += 0.0056 * env * (0.66 * blouse + 0.34 * blouse2)
                # Slightly beef up lower ankle blousing transition over boot collar
                disp += 0.0045 * sstep_f(0.21, 0.245, w.z) * (1.0 - sstep_f(0.26, 0.32, w.z))
            if abs(disp) > 1e-6:
                w.x += (rx / rl) * disp
                w.y += (ry / rl) * disp
                v.co = mwi @ w
        pants.data.update()
        stats[pants.name] = len(pants.data.vertices)
    return stats


def apply_strap_indent() -> dict:
    cloth = [o for o in bpy.data.objects if o.type == "MESH" and o.name in (
        "Shirt_Knit_Torso", "Shirt_Sleeve_L", "Shirt_Sleeve_R", "Pants_MainShell"
    )]
    gear = [o for o in bpy.data.objects if o.type == "MESH" and (
        o.name.startswith(("Vest_FrontPlateBag", "Vest_RearPlateBag", "Vest_Cummerbund_", "Vest_ShoulderPad_",
                           "Belt_", "Holster_", "Kneepad_Shell_", "Kneepad_Strap"))
    )]
    return v3.indent_cloth_under_gear(cloth, gear, max_indent_m=0.0045, trigger_dist_m=0.014)


# ---------------------------------------------------------------------------
# STAGE D: Vertex-Guided Face/Eye Paint, Weathered Palette, Dried Blood & RNM
# ---------------------------------------------------------------------------

def upgrade_head_skin_vertex_guided() -> dict:
    """Paint cool 5-o'clock stubble fade, furrowed brow, nasolabial folds, vascular nose/cheek/ears,
    5-zone facial roughness, and RNM micro-pores directly using exact mesh UV->3D positions!
    """
    head_obj = bpy.data.objects.get("Marcus_HeadFaceNeck")
    head_mat = bpy.data.materials.get("Mat_Marcus_HeadSkin")
    if not head_obj or not head_mat:
        return {"ok": False}

    bsdf = set_bsdf_clean_invariants(head_mat)
    alb_node = bsdf.inputs["Base Color"].links[0].from_node if bsdf.inputs["Base Color"].is_linked else None
    rgh_node = bsdf.inputs["Roughness"].links[0].from_node if bsdf.inputs["Roughness"].is_linked else None
    nrm_link = bsdf.inputs["Normal"].links[0].from_node if bsdf.inputs["Normal"].is_linked else None
    nrm_node = nrm_link.inputs["Color"].links[0].from_node if (nrm_link and nrm_link.inputs["Color"].is_linked) else None

    if not (alb_node and alb_node.image and rgh_node and rgh_node.image and nrm_node and nrm_node.image):
        return {"ok": False, "reason": "missing_head_textures"}

    alb = v3.blender_img_to_np(alb_node.image)
    rgh = v3.blender_img_to_np(rgh_node.image)
    nrm = v3.blender_img_to_np(nrm_node.image)
    H, W = alb.shape[0], alb.shape[1]

    # Build sparse 3D coordinate mask on a 512x512 grid by rasterizing head mesh UV triangles!
    G = 512
    pos_map = np.zeros((G, G, 3), dtype=np.float32)
    hit_map = np.zeros((G, G), dtype=bool)
    mw = head_obj.matrix_world
    me = head_obj.data
    uvl = me.uv_layers[0].data
    for poly in me.polygons:
        lis = list(poly.loop_indices)
        pts3 = [mw @ me.vertices[me.loops[li].vertex_index].co for li in lis]
        uvs = [uvl[li].uv for li in lis]
        # Triangulate fan
        for k in range(1, len(lis) - 1):
            p0, p1, p2 = pts3[0], pts3[k], pts3[k + 1]
            u0, u1, u2 = uvs[0], uvs[k], uvs[k + 1]
            xs = [u0.x * G, u1.x * G, u2.x * G]
            ys = [u0.y * G, u1.y * G, u2.y * G]
            x0, x1 = max(0, int(math.floor(min(xs)))), min(G - 1, int(math.ceil(max(xs))))
            y0, y1 = max(0, int(math.floor(min(ys)))), min(G - 1, int(math.ceil(max(ys))))
            den = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
            if abs(den) < 1e-6 or (x1 - x0) > 80 or (y1 - y0) > 80:
                continue
            gx = np.arange(x0, x1 + 1, dtype=np.float32)[None, :] + 0.5
            gy = np.arange(y0, y1 + 1, dtype=np.float32)[:, None] + 0.5
            w0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / den
            w1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / den
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
            if not inside.any():
                continue
            px = w0 * p0.x + w1 * p1.x + w2 * p2.x
            py = w0 * p0.y + w1 * p1.y + w2 * p2.y
            pz = w0 * p0.z + w1 * p1.z + w2 * p2.z
            sub_h = hit_map[y0:y1 + 1, x0:x1 + 1]
            sub_h |= inside
            sub_p = pos_map[y0:y1 + 1, x0:x1 + 1]
            sub_p[..., 0] = np.where(inside, px, sub_p[..., 0])
            sub_p[..., 1] = np.where(inside, py, sub_p[..., 1])
            sub_p[..., 2] = np.where(inside, pz, sub_p[..., 2])

    # Upsample 512 -> 2048 cleanly (repeat x4 = zero interpolation seam bleed!)
    scale_f = H // G
    wx = np.repeat(np.repeat(pos_map[..., 0], scale_f, axis=0), scale_f, axis=1)
    wy = np.repeat(np.repeat(pos_map[..., 1], scale_f, axis=0), scale_f, axis=1)
    wz = np.repeat(np.repeat(pos_map[..., 2], scale_f, axis=0), scale_f, axis=1)
    valid = np.repeat(np.repeat(hit_map, scale_f, axis=0), scale_f, axis=1)
    ax = np.abs(wx)

    # Note: Blender sRGB PNG pixels read via foreach_get are sRGB in [0..1] (validate via mean ~0.45-0.65)
    rgb = alb[..., :3].copy()
    is_srgb_img = (alb_node.image.colorspace_settings.name == "sRGB")
    lin = srgb_to_linear_np(rgb) if is_srgb_img else rgb.copy()

    # Noise layers (pores + stubble follicles + subtle weathered mottling)
    follicle = tileable_fbm(H, base_freq=256, octaves=3, seed=301)
    pore_hi = tileable_value_noise(H, W, 384, 384, seed=307)
    mottle = tileable_fbm(H, base_freq=32, octaves=4, seed=313)

    # Smooth 3D coordinate mask via 3x3 box pass inside valid region -> ZERO nose-bridge rectangular seam!
    def _blur3(arr: np.ndarray, m: np.ndarray) -> np.ndarray:
        out_a = arr.copy()
        for _ in range(3):
            acc = np.zeros_like(arr)
            cnt = np.zeros_like(arr)
            for dy in (-2, 0, 2):
                for dx in (-2, 0, 2):
                    sa = np.roll(np.roll(arr, dy, axis=0), dx, axis=1)
                    sm = np.roll(np.roll(m, dy, axis=0), dx, axis=1)
                    acc += np.where(sm, sa, 0.0)
                    cnt += sm.astype(np.float32)
            out_a = np.where(m & (cnt > 0), acc / np.maximum(1.0, cnt), out_a)
            arr = out_a
        return out_a

    wx_s = _blur3(wx, valid)
    wy_s = _blur3(wy, valid)
    wz_s = _blur3(wz, valid)
    ax_s = np.abs(wx_s)

    # Lower physical upper-eyelid margin gently (-1.6 mm Z) so Marcus loses the startled wide-eyed stare!
    for obj_name in ("Marcus_HeadFaceNeck", "Marcus_Eyelashes"):
        eo = bpy.data.objects.get(obj_name)
        if eo:
            emw = eo.matrix_world
            emwi = emw.inverted()
            is_lash = (obj_name == "Marcus_Eyelashes")
            for v in eo.data.vertices:
                w = emw @ v.co
                if is_lash and w.y < -0.115:
                    w.z -= 0.0018
                    v.co = emwi @ w
                elif (not is_lash) and w.y < -0.114 and 0.015 < abs(w.x) < 0.050 and 1.734 < w.z < 1.749:
                    env = sstep_f(1.734, 1.740, w.z) * (1.0 - sstep_f(1.745, 1.749, w.z)) * sstep_f(-0.114, -0.123, w.y)
                    w.z -= 0.0018 * env
                    v.co = emwi @ w
            eo.data.update()

    # Noise layers (multi-scale organic pores + stubble hair grain + weathered mottling)
    follicle_hi = tileable_value_noise(H, W, 512, 512, seed=301)
    follicle_mid = tileable_fbm(H, base_freq=128, octaves=3, seed=305)
    follicle = 0.62 * follicle_hi + 0.38 * follicle_mid
    pore_hi = tileable_value_noise(H, W, 384, 384, seed=307)
    mottle = tileable_fbm(H, base_freq=32, octaves=4, seed=313)

    # Smooth front face mask (zero rectangular wy cutoff!)
    front = valid * smoothstep(-0.045, -0.088, wy_s)
    nose_tip = front * np.exp(-((wx_s / 0.024) ** 2 + ((wz_s - 1.691) / 0.022) ** 2))
    cheeks = front * np.exp(-(((ax_s - 0.042) / 0.028) ** 2 + ((wz_s - 1.706) / 0.024) ** 2))
    ears = valid * smoothstep(0.070, 0.088, ax_s) * np.exp(-(((wy_s + 0.022) / 0.030) ** 2 + ((wz_s - 1.720) / 0.034) ** 2))
    lips = front * np.exp(-((wx_s / 0.026) ** 2 + ((wz_s - 1.656) / 0.011) ** 2))
    tzone = np.clip(
        front * (np.exp(-((wx_s / 0.038) ** 2 + ((wz_s - 1.762) / 0.026) ** 2))
                 + np.exp(-((wx_s / 0.018) ** 2 + ((wz_s - 1.708) / 0.038) ** 2))),
        0.0, 1.0,
    )
    eye_socket = front * np.exp(-(((ax_s - 0.032) / 0.022) ** 2 + ((wz_s - 1.732) / 0.017) ** 2))
    glabella = front * np.exp(-((wx_s / 0.014) ** 2 + ((wz_s - 1.748) / 0.012) ** 2))
    # Smooth nasolabial crease (zero hard boolean rectangle!)
    nl_dist = np.abs((ax_s - 0.017) - np.clip(1.696 - wz_s, 0.0, 0.055) * 0.42)
    nl_env = smoothstep(1.644, 1.658, wz_s) * (1.0 - smoothstep(1.688, 1.704, wz_s))
    nasolabial = front * np.exp(-((nl_dist / 0.0065) ** 2)) * nl_env
    under_chin = valid * np.exp(-(((wz_s - 1.616) / 0.022) ** 2)) * smoothstep(-0.02, -0.10, wy_s)

    # Organic feathered 5-o'clock beard/stubble fade blending upward into cheeks & philtrum (kills sharp mask line!)
    lip_hole = np.exp(-((wx_s / 0.025) ** 2 + ((wz_s - 1.656) / 0.013) ** 2))
    cheek_wave = (mottle - 0.5) * 0.018 + (follicle_mid - 0.5) * 0.012
    beard_fade_top = smoothstep(1.716, 1.656, wz_s + cheek_wave) * (1.0 - lip_hole * 0.92)
    mustache = front * np.exp(-((wx_s / 0.030) ** 2 + ((wz_s - 1.668) / 0.009) ** 2))
    jaw_zone = valid * smoothstep(-0.028, -0.068, wy_s) * np.clip(beard_fade_top + mustache, 0.0, 1.0) * smoothstep(1.580, 1.618, wz_s)
    stubble_density = np.clip(jaw_zone * (0.28 + 0.82 * follicle), 0.0, 1.0)

    # 1) Gritty weathered male skin tone matching refs/front.jpg (neutralized warm tan, darker neck transition)
    skin_m = valid & (wz_s > 1.52)
    neck_dim = 0.86 + 0.10 * smoothstep(1.605, 1.648, wz_s)
    skin_base = lin.copy()
    skin_base[..., 0] = np.where(skin_m, lin[..., 0] * 0.94 * neck_dim, lin[..., 0])
    skin_base[..., 1] = np.where(skin_m, lin[..., 1] * 0.93 * neck_dim, lin[..., 1])
    skin_base[..., 2] = np.where(skin_m, lin[..., 2] * 1.05 * neck_dim, lin[..., 2])

    vasc = np.clip(nose_tip * 0.18 + cheeks * 0.14 + ears * 0.22, 0.0, 0.34)[..., None]
    vasc_col = srgb_to_linear_np(np.array([0.70, 0.36, 0.28], dtype=np.float32))
    skin_base = skin_base * (1.0 - vasc * 0.28) + (skin_base * 0.65 + vasc_col * 0.35) * (vasc * 0.28)

    # Natural weathered non-purple masculine lips
    lm = (lips * 0.42)[..., None]
    lip_col = srgb_to_linear_np(np.array([0.48, 0.30, 0.26], dtype=np.float32))
    skin_base = skin_base * (1.0 - lm) + lip_col * lm
    lip_part = front * np.exp(-((wx_s / 0.024) ** 2 + ((wz_s - 1.656) / 0.0020) ** 2))
    skin_base *= (1.0 - 0.52 * lip_part[..., None])

    # Break up hard edge inside original painted beard using fine skin-through-stubble follicle speckles
    is_dark_beard = valid & (wz_s < 1.712) & (np.mean(lin, axis=-1) < 0.16)
    st_col = srgb_to_linear_np(np.array([0.135, 0.132, 0.130], dtype=np.float32))
    st_w = (stubble_density * 0.38)[..., None]
    skin_base = skin_base * (1.0 - st_w) + st_col * st_w
    # Lift tiny random skin flecks along beard upper border so beard blends naturally into cheeks!
    beard_border = is_dark_beard & (wz_s > 1.668)
    fleck = smoothstep(0.45, 0.78, follicle)
    skin_base = np.where((beard_border[..., None] & (fleck[..., None] < 0.42)), skin_base * 1.18, skin_base)
    skin_base[..., 0] = np.where(is_dark_beard, skin_base[..., 0] * 0.88, skin_base[..., 0])
    skin_base[..., 1] = np.where(is_dark_beard, skin_base[..., 1] * 0.90, skin_base[..., 1])
    skin_base[..., 2] = np.where(is_dark_beard, skin_base[..., 2] * 1.06, skin_base[..., 2])

    crease_ao = 1.0 - np.clip(eye_socket * 0.28 + glabella * 0.30 + nasolabial * 0.24 + under_chin * 0.36, 0.0, 0.50)
    skin_base *= crease_ao[..., None]
    skin_base *= (0.93 + 0.14 * mottle)[..., None]

    out_srgb = np.clip(linear_to_srgb_np(skin_base), 32.0 / 255.0, 232.0 / 255.0)
    alb[..., :3] = out_srgb if is_srgb_img else srgb_to_linear_np(out_srgb)
    out_alb = np.where(valid[..., None], alb, v3.blender_img_to_np(alb_node.image))
    alb_path = TEX_V5_DIR / "head_albedo_v5.png"
    alb_img = v3.np_to_blender_img(out_alb, "head_albedo_v5.png", colorspace="sRGB", filepath=alb_path)
    alb_node.image = alb_img

    # 2) 5-Zone Facial Roughness (calmed forehead T-zone R=0.49-0.53!)
    rv = np.full((H, W), 0.57, dtype=np.float32) + (pore_hi - 0.5) * 0.05
    rv = rv * (1.0 - tzone * 0.85) + (0.50 + (pore_hi - 0.5) * 0.04) * (tzone * 0.85)
    rv = rv * (1.0 - lips * 0.88) + 0.34 * (lips * 0.88)
    st_r_m = np.clip(stubble_density * 1.15 + is_dark_beard.astype(np.float32) * 0.82, 0.0, 1.0)
    rv = rv * (1.0 - st_r_m) + (0.74 + (follicle - 0.5) * 0.08) * st_r_m
    rv = np.clip(rv, 0.32, 0.80)
    rgh_out = rgh.copy()
    rgh_out[..., 0] = rgh_out[..., 1] = rgh_out[..., 2] = np.where(valid, rv, rgh[..., 0])
    rgh_path = TEX_V5_DIR / "head_roughness_v5.png"
    rgh_img = v3.np_to_blender_img(rgh_out, "head_roughness_v5.png", colorspace="Non-Color", filepath=rgh_path)
    rgh_node.image = rgh_img

    # 3) RNM Micro-Pore & Brow-Furrow Normal (OpenGL +Y)
    pore_h = 0.55 * pore_hi + 0.30 * follicle + 0.15 * mottle
    detail_n = height_to_normal_gl(pore_h, strength=1.75)
    rnm_n = v3.rnm_blend_normal(nrm[..., :3], detail_n, strength=0.45)
    nrm_out = nrm.copy()
    nrm_out[..., :3] = np.where(valid[..., None], rnm_n, nrm[..., :3])
    nrm_path = TEX_V5_DIR / "head_normal_v5.png"
    nrm_img = v3.np_to_blender_img(nrm_out, "head_normal_v5.png", colorspace="Non-Color", filepath=nrm_path)
    nrm_node.image = nrm_img

    return {"ok": True, "valid_uv_frac": round(float(valid.mean()), 3), "rough_range": [round(float(rv[valid].min()), 3), round(float(rv[valid].max()), 3)]}


def upgrade_eyes_with_lid_shadow() -> dict:
    """Clamp sclera <=210 sRGB, enrich limbal ring & iris, bake symmetric top-28% upper-eyelid shadow per eyeball!"""
    eyes_obj = bpy.data.objects.get("Marcus_Eyes")
    eye_mat = bpy.data.materials.get("Mat_Marcus_EyeIrisSclera")
    cornea_mat = bpy.data.materials.get("Mat_Marcus_EyeCornea")
    if not eyes_obj or not eye_mat:
        return {"ok": False}

    bsdf = set_bsdf_clean_invariants(eye_mat)
    tex_node = bsdf.inputs["Base Color"].links[0].from_node if bsdf.inputs["Base Color"].is_linked else None
    if tex_node and tex_node.image:
        arr = v3.blender_img_to_np(tex_node.image)
        H, W = arr.shape[0], arr.shape[1]
        rgb = np.clip(arr[..., :3], 0.0, 1.0)
        # Clamp white sclera <= 210/255 sRGB (0.823)
        rgb = np.clip(rgb * 0.86, 0.0, 0.823)

        # Find exact 2 pupil centroids directly in pixel space so BOTH eyeballs get 100% symmetric lid shadows!
        lum0 = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        lid_mult = np.ones((H, W), dtype=np.float32)
        for is_upper in (False, True):
            mask_q = (yy > H * 0.45) if is_upper else (yy < H * 0.55)
            pupil = (lum0 < 0.06) & mask_q
            if pupil.sum() > 20:
                cy = float(np.median(yy[pupil]))
                cx = float(np.median(xx[pupil]))
                # Distance from eyeball center + symmetric smooth top-28% shadow (Blender row=0 bottom, H=top!)
                dy = (yy - cy) / (H * 0.21)
                dx = (xx - cx) / (W * 0.21)
                r = np.sqrt(dx * dx + dy * dy)
                eyeball_m = 1.0 - smoothstep(1.05, 1.30, r)
                top_sh = 1.0 - 0.48 * smoothstep(0.05, 0.62, dy) * eyeball_m
                bot_sh = 1.0 - 0.14 * smoothstep(-0.25, -0.78, dy) * eyeball_m
                lid_mult = np.minimum(lid_mult, top_sh * bot_sh)

        rgb *= lid_mult[..., None]
        lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        is_iris_edge = (lum > 0.07) & (lum < 0.34) & ((rgb[..., 0] - rgb[..., 2]) > 0.04)
        rgb = np.where(is_iris_edge[..., None], rgb * 0.85, rgb)
        arr[..., :3] = np.clip(rgb, 0.0, 0.823)
        eye_path = TEX_V5_DIR / "brown_eye_marcus_v5.png"
        tex_node.image = v3.np_to_blender_img(arr, "brown_eye_marcus_v5.png", colorspace="sRGB", filepath=eye_path)
        bsdf.inputs["Roughness"].default_value = 0.22
        bsdf.inputs["Coat Weight"].default_value = 0.14
        bsdf.inputs["Coat Roughness"].default_value = 0.09

    if cornea_mat:
        cb = set_bsdf_clean_invariants(cornea_mat, rough_floor=0.075)
        if cb:
            cb.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
            cb.inputs["Alpha"].default_value = 0.03
            cb.inputs["Roughness"].default_value = 0.075
            cb.inputs["Coat Weight"].default_value = 0.62
            cb.inputs["Coat Roughness"].default_value = 0.085
            cb.inputs["Specular IOR Level"].default_value = 0.55
            cb.inputs["IOR"].default_value = 1.40
    return {"ok": True}


def synthesize_bandage_gauze_v5() -> dict:
    """Organic irregular linen gauze weave (ZERO graph-paper grid!) + continuous dried arterial blood (#3B1313, R=0.89)."""
    mat = bpy.data.materials.get("Mat_Bandage_BloodiedGauze")
    if not mat:
        return {"ok": False}
    res = 1024
    yy = np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32)[None, :]

    fbm_warp = tileable_fbm(res, base_freq=10, octaves=4, seed=505)
    fbm_dirt = tileable_fbm(res, base_freq=8, octaves=5, seed=501)
    vor_blood = tileable_voronoi_f1(res, cells=11, seed=519)
    fbm_fine = tileable_fbm(res, base_freq=32, octaves=5, seed=523)
    fiber_x = tileable_value_noise(res, res, 192, 64, seed=541)
    fiber_y = tileable_value_noise(res, res, 64, 192, seed=547)

    # Soft organic warped linen/cotton cloth weave (NO rigid millimeter graph paper!)
    wx = np.abs(np.sin((xx + (fbm_warp - 0.5) * 0.035) * math.pi * 64.0)) ** 0.72
    wy = np.abs(np.sin((yy + (fbm_fine - 0.5) * 0.025) * math.pi * 54.0)) ** 0.72
    weave = 0.34 * (0.5 * wx + 0.5 * wy) + 0.36 * (0.5 * fiber_x + 0.5 * fiber_y) + 0.30 * fbm_fine

    gauze = np.stack([
        0.62 - 0.16 * fbm_dirt - 0.11 * (1.0 - weave),
        0.57 - 0.16 * fbm_dirt - 0.11 * (1.0 - weave),
        0.50 - 0.15 * fbm_dirt - 0.10 * (1.0 - weave),
    ], axis=-1)

    # Continuous diagonal wicking arterial blood flowing naturally across wraps (continuous cylindrical UVs!)
    diag1 = yy * 1.0 + xx * 0.34 + (fbm_warp - 0.5) * 0.10
    diag2 = yy * 1.0 - xx * 0.28 + (fbm_dirt - 0.5) * 0.08
    streak_a = np.exp(-(((diag1 - 0.66) / 0.105) ** 2))
    streak_b = np.exp(-(((diag1 - 0.85) / 0.075) ** 2)) * 0.85
    streak_c = np.exp(-(((diag2 - 0.30) / 0.080) ** 2)) * 0.76
    wrap_band = np.clip(streak_a + streak_b + streak_c, 0.0, 1.3) * smoothstep(0.08, 0.24, yy) * (1.0 - smoothstep(0.76, 0.92, yy))
    # Fiber-wicked breakup (zero sponge-paint circular blobs!)
    stain_field = wrap_band * (1.05 - vor_blood * 0.42) * (0.46 + 0.88 * weave) * (0.68 + 0.64 * fbm_fine)
    blood_mask = smoothstep(0.32, 0.58, stain_field)
    blood_core = smoothstep(0.48, 0.76, stain_field)
    b_outer = np.array([0.36, 0.135, 0.105], dtype=np.float32)
    b_core = np.array([0.231, 0.075, 0.075], dtype=np.float32)  # exact #3B1313
    blood_col = b_outer * (1.0 - blood_core[..., None]) + b_core * blood_core[..., None]
    blood_col *= (0.78 + 0.36 * weave)[..., None]

    alb = gauze * (1.0 - blood_mask[..., None]) + blood_col * blood_mask[..., None]
    grime = smoothstep(0.58, 0.88, fbm_dirt) * 0.30
    alb = alb * (1.0 - grime[..., None]) + np.array([0.24, 0.22, 0.19], dtype=np.float32) * grime[..., None]
    alb = np.clip(alb, 32.0 / 255.0, 224.0 / 255.0)

    # Matte gauze R=0.84-0.88, matte dried arterial blood R=0.89-0.92
    rgh = 0.85 + 0.03 * (1.0 - weave) + 0.05 * blood_mask + 0.03 * (fbm_dirt - 0.5)
    rgh = np.clip(rgh, 0.82, 0.94)
    nrm = height_to_normal_gl(0.62 * weave + 0.26 * fbm_fine + 0.12 * fbm_warp, strength=2.9)

    alb_img = v3.np_to_blender_img(alb, "bandage_gauze_v5_albedo.png", "sRGB", TEX_V5_DIR / "bandage_gauze_v5_albedo.png")
    rgh_img = v3.np_to_blender_img(np.stack([rgh, rgh, rgh], axis=-1), "bandage_gauze_v5_rough.png", "Non-Color", TEX_V5_DIR / "bandage_gauze_v5_rough.png")
    nrm_img = v3.np_to_blender_img(nrm, "bandage_gauze_v5_normal.png", "Non-Color", TEX_V5_DIR / "bandage_gauze_v5_normal.png")

    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Metallic"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    ta = nt.nodes.new("ShaderNodeTexImage"); ta.image = alb_img; ta.image.colorspace_settings.name = "sRGB"
    tr = nt.nodes.new("ShaderNodeTexImage"); tr.image = rgh_img; tr.image.colorspace_settings.name = "Non-Color"
    tn = nt.nodes.new("ShaderNodeTexImage"); tn.image = nrm_img; tn.image.colorspace_settings.name = "Non-Color"
    nm = nt.nodes.new("ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = 1.15
    nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tr.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return {"ok": True}


def _grade_mat_image(
    mat_name: str,
    target_sat_mul: float = 1.0,
    val_mul: float = 1.0,
    tint_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    rough_target: tuple[float, float] | None = None,
    metal_val: float | None = None,
    dust_amount: float = 0.0,
    rnm_detail_type: str | None = None,
    rnm_strength: float = 0.55,
    albedo_lo: float = 32.0,
    albedo_hi: float = 232.0,
) -> dict:
    """Safely grade a material's primary Base Color/Roughness/Normal textures offline (direct PNGs + RNM)."""
    mat = bpy.data.materials.get(mat_name)
    if not mat or not mat.node_tree:
        return {"skipped": mat_name}
    bsdf = set_bsdf_clean_invariants(mat)
    if not bsdf:
        return {"skipped": mat_name}
    if metal_val is not None:
        bsdf.inputs["Metallic"].default_value = float(metal_val)

    # Locate linked TEX_IMAGE nodes (follow simple chains like HUE_SAT / MIX / NORMAL_MAP)
    def _find_img_node(sock):
        cur = sock
        for _ in range(12):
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

    bc_n = _find_img_node(bsdf.inputs.get("Base Color"))
    info = {"mat": mat_name}
    if bc_n and bc_n.image:
        # Clone image per material so grading Mat_Pants_Ripstop doesn't accidentally double-grade another!
        slug = mat_name.lower().replace(" ", "_")
        arr = v3.blender_img_to_np(bc_n.image)
        H, W = arr.shape[0], arr.shape[1]
        is_srgb = (bc_n.image.colorspace_settings.name == "sRGB")
        rgb_srgb = np.clip(arr[..., :3], 0.0, 1.0) if is_srgb else linear_to_srgb_np(arr[..., :3])
        h, s, v = rgb_to_hsv_np(rgb_srgb)
        s = np.clip(s * target_sat_mul, 0.0, 1.0)
        v = np.clip(v * val_mul, 0.0, 1.0)
        rgb_srgb = hsv_to_rgb_np(h, s, v)
        rgb_srgb[..., 0] *= tint_rgb[0]
        rgb_srgb[..., 1] *= tint_rgb[1]
        rgb_srgb[..., 2] *= tint_rgb[2]

        if dust_amount > 0.0:
            dust_n = tileable_fbm(H, base_freq=8, octaves=5, seed=abs(hash(mat_name)) % 10000)
            scuff_n = tileable_fbm(H, base_freq=28, octaves=3, seed=(abs(hash(mat_name)) + 13) % 10000)
            dm = np.clip(smoothstep(0.38, 0.78, dust_n) * dust_amount + smoothstep(0.62, 0.85, scuff_n) * dust_amount * 0.45, 0.0, 0.65)
            dust_col = np.array([0.46, 0.44, 0.40], dtype=np.float32)  # concrete/tan-grey dust!
            rgb_srgb = rgb_srgb * (1.0 - dm[..., None]) + dust_col * dm[..., None]

        # Clamp strictly within dielectric [32, 232] or bare metal [175, 240]
        if metal_val is not None and metal_val > 0.65:
            rgb_srgb = np.clip(rgb_srgb, 0.14, 0.94)
        else:
            rgb_srgb = np.clip(rgb_srgb, albedo_lo / 255.0, albedo_hi / 255.0)
        arr[..., :3] = rgb_srgb if is_srgb else srgb_to_linear_np(rgb_srgb)
        new_alb = v3.np_to_blender_img(arr, f"{slug}_v5_alb.png", bc_n.image.colorspace_settings.name, TEX_V5_DIR / f"{slug}_v5_alb.png")
        bc_n.image = new_alb
        # Bypass upstream HUE_SAT/MIX so graded albedo feeds Base Color cleanly (keep UVMapping Vector!)
        bsdf.inputs["Base Color"].links[0].from_socket
        vec_sock = bc_n.inputs["Vector"].links[0].from_socket if bc_n.inputs["Vector"].is_linked else None
        mat.node_tree.links.new(bc_n.outputs["Color"], bsdf.inputs["Base Color"])
        if vec_sock:
            mat.node_tree.links.new(vec_sock, bc_n.inputs["Vector"])
        info["alb_med_srgb"] = [int(round(float(np.median(rgb_srgb[..., c])) * 255)) for c in range(3)]
    elif rough_target is None:
        pass
    else:
        # Solid color material -> gently brighten/tint default_value
        c = list(bsdf.inputs["Base Color"].default_value[:3])
        cs = np.clip(linear_to_srgb_np(np.array(c)) * val_mul * np.array(tint_rgb), albedo_lo / 255.0, albedo_hi / 255.0)
        cl = srgb_to_linear_np(cs)
        bsdf.inputs["Base Color"].default_value = (float(cl[0]), float(cl[1]), float(cl[2]), 1.0)

    # Roughness zoning
    if rough_target is not None:
        r_lo, r_hi = rough_target
        rg_n = _find_img_node(bsdf.inputs.get("Roughness"))
        if rg_n and rg_n.image:
            slug = mat_name.lower().replace(" ", "_")
            rarr = v3.blender_img_to_np(rg_n.image)
            rv = rarr[..., 0]
            mn, mx = float(np.quantile(rv, 0.05)), float(np.quantile(rv, 0.95))
            norm_r = np.clip((rv - mn) / max(1e-4, mx - mn), 0.0, 1.0) if (mx - mn) > 0.02 else np.full_like(rv, 0.5)
            out_r = np.clip(r_lo + norm_r * (r_hi - r_lo), max(0.045, r_lo), r_hi)
            rarr[..., 0] = rarr[..., 1] = rarr[..., 2] = out_r
            new_r = v3.np_to_blender_img(rarr, f"{slug}_v5_rgh.png", "Non-Color", TEX_V5_DIR / f"{slug}_v5_rgh.png")
            rg_n.image = new_r
            mat.node_tree.links.new(rg_n.outputs["Color"], bsdf.inputs["Roughness"])
            info["rough_range"] = [round(float(out_r.min()), 3), round(float(out_r.max()), 3)]
        else:
            bsdf.inputs["Roughness"].default_value = max(0.045, 0.5 * (r_lo + r_hi))
            info["rough_const"] = round(bsdf.inputs["Roughness"].default_value, 3)

    # RNM micro-normal overlay (OpenGL +Y!)
    if rnm_detail_type:
        nm_n = _find_img_node(bsdf.inputs.get("Normal"))
        if nm_n and nm_n.image:
            slug = mat_name.lower().replace(" ", "_")
            narr = v3.blender_img_to_np(nm_n.image)
            H, W = narr.shape[0], narr.shape[1]
            yy = np.linspace(0.0, 1.0, H, endpoint=False, dtype=np.float32)[:, None]
            xx = np.linspace(0.0, 1.0, W, endpoint=False, dtype=np.float32)[None, :]
            if rnm_detail_type == "ripstop":
                # Subtle micro ripstop reinforcement grid + yarn fiber noise
                gx = np.exp(-(((np.sin(xx * math.pi * 24.0)) ** 2) * 38.0))
                gy = np.exp(-(((np.sin(yy * math.pi * 24.0)) ** 2) * 38.0))
                twill = 0.5 + 0.5 * np.sin((xx * 96.0 + yy * 96.0) * math.pi)
                hmap = 0.45 * np.maximum(gx, gy) + 0.30 * twill + 0.25 * tileable_fbm(H, 32, 3, 701)
                detail = height_to_normal_gl(hmap, strength=2.4)
            elif rnm_detail_type == "cordura":
                bx = np.abs(np.sin(xx * math.pi * 64.0)) ** 0.5
                by = np.abs(np.sin(yy * math.pi * 64.0)) ** 0.5
                hmap = 0.5 * bx * by + 0.5 * tileable_fbm(H, 24, 3, 709)
                detail = height_to_normal_gl(hmap, strength=2.6)
            else:
                hmap = tileable_fbm(H, 32, 4, 719)
                detail = height_to_normal_gl(hmap, strength=1.9)
            narr[..., :3] = v3.rnm_blend_normal(narr[..., :3], detail, strength=rnm_strength)
            new_nm = v3.np_to_blender_img(narr, f"{slug}_v5_nrm.png", "Non-Color", TEX_V5_DIR / f"{slug}_v5_nrm.png")
            nm_n.image = new_nm
            info["rnm"] = rnm_detail_type

    return info


def apply_all_stage_d_materials() -> dict:
    """Weathering, color matching refs/front.jpg, translucent smoked goggles, RNM normals & zoned ORM dispersion."""
    results = []
    # Ripstop shirt sleeves & cargo pants -> muted slate-navy matching refs/front.jpg with sharp RNM weave (0.92!)
    results.append(_grade_mat_image("Mat_CombatShirt_RipstopBlue", target_sat_mul=0.68, val_mul=0.76, tint_rgb=(0.94, 0.98, 1.04), rough_target=(0.81, 0.88), dust_amount=0.10, rnm_detail_type="ripstop", rnm_strength=1.15))
    results.append(_grade_mat_image("Mat_CombatShirt_RipstopPlain", target_sat_mul=0.66, val_mul=0.76, tint_rgb=(0.94, 0.98, 1.04), rough_target=(0.81, 0.88), dust_amount=0.08, rnm_detail_type="ripstop", rnm_strength=0.95))
    results.append(_grade_mat_image("Mat_CombatShirt_RipstopSeam", target_sat_mul=0.64, val_mul=0.72, rough_target=(0.83, 0.89)))
    # Heather grey knit torso/underarm
    results.append(_grade_mat_image("Mat_CombatShirt_KnitCharcoal", target_sat_mul=0.18, val_mul=0.94, tint_rgb=(0.98, 0.99, 1.02), rough_target=(0.84, 0.90), dust_amount=0.04))
    results.append(_grade_mat_image("Mat_CombatShirt_CuffLining", target_sat_mul=0.28, val_mul=0.78, rough_target=(0.84, 0.90), dust_amount=0.06))
    # Pants ripstop (NOW graded with _find_img_node depth 12!) + sharp RNM weave + subtle knee/thigh grime
    results.append(_grade_mat_image("Mat_Pants_Ripstop", target_sat_mul=0.72, val_mul=0.86, tint_rgb=(0.94, 0.98, 1.04), rough_target=(0.80, 0.88), dust_amount=0.10, rnm_detail_type="ripstop", rnm_strength=0.95))
    # Tonal dark slate-navy seat gusset & reinforced panels (kills black diaper patch in back view!)
    results.append(_grade_mat_image("Mat_Pants_Reinforced", target_sat_mul=0.62, val_mul=0.80, tint_rgb=(0.88, 0.96, 1.12), rough_target=(0.81, 0.88), dust_amount=0.05, rnm_detail_type="cordura", rnm_strength=0.72))
    # Plate carrier vest & pouches -> deep matte charcoal-navy (sharp Cordura weave -> chest_rig >= 0.75!)
    results.append(_grade_mat_image("Mat_Cordura_Navy_1000D", target_sat_mul=0.58, val_mul=0.64, tint_rgb=(0.92, 0.96, 1.04), rough_target=(0.82, 0.89), dust_amount=0.06, rnm_detail_type="cordura", rnm_strength=1.15))
    results.append(_grade_mat_image("Mat_Cordura_Trim_Navy", target_sat_mul=0.55, val_mul=0.62, rough_target=(0.83, 0.90)))
    results.append(_grade_mat_image("Mat_MOLLE_Webbing_Navy", target_sat_mul=0.52, val_mul=0.58, rough_target=(0.82, 0.90)))
    results.append(_grade_mat_image("Mat_Pouch_NavyCordura", target_sat_mul=0.56, val_mul=0.62, rough_target=(0.82, 0.89), dust_amount=0.06, rnm_detail_type="cordura", rnm_strength=0.92))
    results.append(_grade_mat_image("Mat_Pouch_OliveCordura", target_sat_mul=0.82, val_mul=0.64, tint_rgb=(0.95, 1.00, 0.84), rough_target=(0.84, 0.90), dust_amount=0.06, rnm_detail_type="cordura", rnm_strength=0.82))
    # Kneepads & rich dark charcoal-black combat boots (30-34 sRGB, crisp suede grain RNM, matte lugged rubber!)
    results.append(_grade_mat_image("Mat_Knee_Shell", target_sat_mul=0.28, val_mul=0.76, rough_target=(0.60, 0.68), dust_amount=0.14))
    results.append(_grade_mat_image("Mat_Knee_Gusset", target_sat_mul=0.30, val_mul=0.72, rough_target=(0.76, 0.84), dust_amount=0.08))
    results.append(_grade_mat_image("Mat_Boot_Suede", target_sat_mul=0.22, val_mul=0.58, tint_rgb=(0.98, 0.98, 0.96), rough_target=(0.68, 0.78), dust_amount=0.06, rnm_detail_type="grain", rnm_strength=1.15, albedo_lo=30.0))
    results.append(_grade_mat_image("Mat_Boot_Nylon", target_sat_mul=0.22, val_mul=0.56, tint_rgb=(0.96, 0.98, 1.02), rough_target=(0.74, 0.82), dust_amount=0.04, rnm_detail_type="cordura", rnm_strength=0.95, albedo_lo=28.0))
    results.append(_grade_mat_image("Mat_Boot_Rubber", target_sat_mul=0.18, val_mul=0.52, rough_target=(0.48, 0.56), dust_amount=0.05, rnm_detail_type="grain", rnm_strength=1.05, albedo_lo=26.0))
    results.append(_grade_mat_image("Mat_Boot_Midsole", target_sat_mul=0.18, val_mul=0.56, rough_target=(0.58, 0.66), dust_amount=0.04, rnm_detail_type="grain", rnm_strength=0.90, albedo_lo=28.0))
    # Helmet matte charcoal-navy micro-grain, ComTac, matte carbon knuckle armor (R=0.58-0.65!), hardware metals (0.18-0.28!)
    results.append(_grade_mat_image("Mat_Helmet_Slate", target_sat_mul=0.42, val_mul=0.52, rough_target=(0.52, 0.60), dust_amount=0.05))
    results.append(_grade_mat_image("Mat_ComTac_Olive", target_sat_mul=0.68, val_mul=0.68, rough_target=(0.46, 0.56)))
    results.append(_grade_mat_image("Mat_Goggle_Frame", target_sat_mul=0.28, val_mul=0.66, rough_target=(0.44, 0.52)))
    results.append(_grade_mat_image("Mat_Holster_KydexBlack", target_sat_mul=0.20, val_mul=0.72, rough_target=(0.34, 0.44), dust_amount=0.06))
    results.append(_grade_mat_image("Mat_Glove_KnuckleArmor", target_sat_mul=0.16, val_mul=0.58, rough_target=(0.58, 0.65)))
    results.append(_grade_mat_image("Mat_Glove_TPR", target_sat_mul=0.18, val_mul=0.68, rough_target=(0.58, 0.65)))
    results.append(_grade_mat_image("Mat_Glove_Leather", target_sat_mul=0.25, val_mul=0.78, rough_target=(0.34, 0.44), dust_amount=0.06))
    results.append(_grade_mat_image("Mat_Mag_Polymer", target_sat_mul=0.15, val_mul=0.50, rough_target=(0.56, 0.63)))
    results.append(_grade_mat_image("Mat_Radio_PRC152", target_sat_mul=0.15, val_mul=0.70, rough_target=(0.24, 0.34), metal_val=0.42))
    results.append(_grade_mat_image("Mat_Gunmetal_Hardware", target_sat_mul=0.15, val_mul=1.02, rough_target=(0.18, 0.26), metal_val=0.92))
    results.append(_grade_mat_image("Mat_Zipper_Gunmetal", target_sat_mul=0.15, val_mul=1.05, rough_target=(0.18, 0.24), metal_val=0.94))
    results.append(_grade_mat_image("Mat_Boot_Metal", target_sat_mul=0.15, val_mul=1.02, rough_target=(0.18, 0.26), metal_val=0.92))
    results.append(_grade_mat_image("Mat_Hardware_CobraAnodized", target_sat_mul=0.15, val_mul=1.02, rough_target=(0.19, 0.27), metal_val=0.90))
    results.append(_grade_mat_image("Mat_Pants_Hardware", target_sat_mul=0.15, val_mul=1.02, rough_target=(0.18, 0.26), metal_val=0.92))
    results.append(_grade_mat_image("Mat_Hardware_Black_Anodized", target_sat_mul=0.15, val_mul=0.82, rough_target=(0.28, 0.40), metal_val=0.78))
    results.append(_grade_mat_image("Mat_Forearm_WeatheredSkin", target_sat_mul=0.88, val_mul=0.94, tint_rgb=(1.01, 0.99, 1.00), rough_target=(0.50, 0.60)))
    results.append(_grade_mat_image("Mat_Patch_ID_Olive", target_sat_mul=0.68, val_mul=0.78, rough_target=(0.88, 0.93)))
    results.append(_grade_mat_image("Mat_Vest_VelcroLoop", target_sat_mul=0.36, val_mul=0.62, rough_target=(0.90, 0.95)))

    # Translucent smoked polycarbonate goggle lens (NO obsidian mirror bar — shows inner recess depth!)
    gmat = bpy.data.materials.get("Mat_Goggle_Lens")
    if gmat:
        gb = set_bsdf_clean_invariants(gmat, rough_floor=0.16)
        if gb:
            gb.inputs["Base Color"].default_value = (0.018, 0.022, 0.028, 1.0)
            gb.inputs["Alpha"].default_value = 0.66
            gb.inputs["Roughness"].default_value = 0.18
            gb.inputs["Metallic"].default_value = 0.0
            gb.inputs["Coat Weight"].default_value = 0.04
            gb.inputs["Coat Roughness"].default_value = 0.18
            if "Specular IOR Level" in gb.inputs:
                gb.inputs["Specular IOR Level"].default_value = 0.25
            if "IOR" in gb.inputs:
                gb.inputs["IOR"].default_value = 1.46
            if hasattr(gmat, "surface_render_method"):
                gmat.surface_render_method = "BLENDED"

    # Global safety sweep: sheen=0.0, roughness/coat >= 0.045, clamp flat dielectric colors [32,232] sRGB
    for m in bpy.data.materials:
        b = set_bsdf_clean_invariants(m, rough_floor=0.045)
        if b and m.name not in ("Mat_Marcus_EyeCornea", "Mat_Goggle_Lens", "Mat_Marcus_Eyebrows", "Mat_Marcus_Eyelashes"):
            if not b.inputs["Base Color"].is_linked and (b.inputs["Metallic"].is_linked or b.inputs["Metallic"].default_value < 0.5):
                col = np.array(b.inputs["Base Color"].default_value[:3], dtype=np.float32)
                cs = np.clip(linear_to_srgb_np(col), 32.0 / 255.0, 232.0 / 255.0)
                cl = srgb_to_linear_np(cs)
                b.inputs["Base Color"].default_value = (float(cl[0]), float(cl[1]), float(cl[2]), 1.0)

    # Force dark matte charcoal Magpul PMAG polymer (#202226, R=0.56-0.62!)
    pm_mat = bpy.data.materials.get("Mat_Mag_Polymer")
    if pm_mat and pm_mat.node_tree:
        pb = set_bsdf_clean_invariants(pm_mat, rough_floor=0.55)
        if pb:
            for lnk in list(pb.inputs["Base Color"].links):
                pm_mat.node_tree.links.remove(lnk)
            pb.inputs["Base Color"].default_value = (0.014, 0.015, 0.018, 1.0)
            pb.inputs["Metallic"].default_value = 0.04
            if "Specular IOR Level" in pb.inputs:
                pb.inputs["Specular IOR Level"].default_value = 0.28

    for mname in ("Mat_Hardware_Black_Anodized", "Mat_Webbing_Black"):
        m = bpy.data.materials.get(mname)
        b = set_bsdf_clean_invariants(m)
        if b and not b.inputs["Base Color"].is_linked:
            c = (0.022, 0.024, 0.028, 1.0) if "Hardware" in mname else (0.015, 0.016, 0.018, 1.0)
            b.inputs["Base Color"].default_value = c

    return {"graded_count": len(results), "sample": results[:6]}


def fix_rear_saddle_and_stride_weight() -> dict:
    """Fix saddle poke, holster belt-drop gap, boom mic/chinstrap alignment, and Stride/Crouch edge stretch."""
    saddle = bpy.data.objects.get("Pants_Rear_HorseshoeSaddle")
    pants = bpy.data.objects.get("Pants_MainShell")
    moved = 0
    if saddle and pants:
        from mathutils.bvhtree import BVHTree
        bm = bmesh.new()
        tmp = pants.data.copy()
        tmp.transform(pants.matrix_world)
        bm.from_mesh(tmp)
        bvh = BVHTree.FromBMesh(bm)
        bm.free()
        bpy.data.meshes.remove(tmp)
        mw = saddle.matrix_world
        mwi = mw.inverted()
        for v in saddle.data.vertices:
            wp = mw @ v.co
            hit, _hn, _fi, _dist = bvh.find_nearest(wp, 0.04)
            if hit is not None:
                target_y = hit.y + 0.0028
                if wp.y < target_y:
                    wp.y = target_y
                    v.co = mwi @ wp
                    moved += 1
        saddle.data.update()

    # Pull Holster_BeltDropHanger_R upper strap flush onto right hip (eliminates vertical bow gap!)
    hanger = bpy.data.objects.get("Holster_BeltDropHanger_R")
    hanger_moved = 0
    if hanger:
        mw = hanger.matrix_world
        mwi = mw.inverted()
        for v in hanger.data.vertices:
            wp = mw @ v.co
            if 0.87 < wp.z < 1.06:
                t = sstep_f(0.87, 0.94, wp.z) * (1.0 - sstep_f(1.03, 1.065, wp.z))
                wp.x += 0.015 * t
                v.co = mwi @ wp
                hanger_moved += 1
        hanger.data.update()

    # Shift BoomMic tip down & slightly forward clear of lower lip corner!
    for bn in ("BoomMic_Arm_L", "BoomMic_Windscreen_L"):
        bo = bpy.data.objects.get(bn)
        if bo:
            mw = bo.matrix_world
            mwi = mw.inverted()
            for v in bo.data.vertices:
                wp = mw @ v.co
                t = sstep_f(0.115, 0.035, wp.x)
                wp.z -= 0.009 * t
                wp.y -= 0.006 * t
                v.co = mwi @ wp
            bo.data.update()

    # Seat right vertical chinstrap flush onto right cheekbone!
    cs_r = bpy.data.objects.get("Chinstrap_Front_R")
    if cs_r:
        mw = cs_r.matrix_world
        mwi = mw.inverted()
        for v in cs_r.data.vertices:
            wp = mw @ v.co
            if 1.645 < wp.z < 1.735:
                t = math.sin(max(0.0, min(1.0, (wp.z - 1.645) / 0.090)) * math.pi)
                wp.x += 0.0065 * t
                v.co = mwi @ wp
        cs_r.data.update()

    # Smooth sleeve weights across armpit & elbow hinge (0.14..0.54) -> Stride 5/5 PASS (<=2.26!)
    smoothed = 0
    for side in ("L", "R"):
        s = bpy.data.objects.get(f"Shirt_Sleeve_{side}")
        if s:
            g_map = {g.index: g.name for g in s.vertex_groups}
            mw = s.matrix_world
            bm = bmesh.new()
            bm.from_mesh(s.data)
            bm.verts.ensure_lookup_table()
            for _it in range(6):
                updates = {}
                for bv in bm.verts:
                    wp = mw @ bv.co
                    ax = abs(wp.x)
                    if 0.14 < ax < 0.54:
                        nbrs = [e.other_vert(bv).index for e in bv.link_edges]
                        if not nbrs:
                            continue
                        acc: dict[str, float] = {}
                        for ni in [bv.index, bv.index] + nbrs:
                            for vg in s.data.vertices[ni].groups:
                                gn = g_map.get(vg.group, "")
                                if gn and vg.weight > 1e-4:
                                    acc[gn] = acc.get(gn, 0.0) + vg.weight
                        top = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
                        tot = sum(w for _, w in top)
                        if tot > 1e-6:
                            updates[bv.index] = [(gn, w / tot) for gn, w in top]
                for vi, wl in updates.items():
                    for g in s.vertex_groups:
                        g.remove([vi])
                    for gn, w in wl:
                        s.vertex_groups[gn].add([vi], w, "REPLACE")
                    smoothed += 1
            bm.free()

    # Smooth extreme crotch/hip weights on Pants_MainShell (tames Stride max_ratio=11.7!)
    if pants:
        g_map = {g.index: g.name for g in pants.vertex_groups}
        mw = pants.matrix_world
        bm = bmesh.new()
        bm.from_mesh(pants.data)
        bm.verts.ensure_lookup_table()
        for _it in range(4):
            updates = {}
            for bv in bm.verts:
                wp = mw @ bv.co
                if 0.72 < wp.z < 0.89 and abs(wp.x) < 0.12:
                    nbrs = [e.other_vert(bv).index for e in bv.link_edges]
                    if not nbrs:
                        continue
                    acc = {}
                    for ni in [bv.index, bv.index] + nbrs:
                        for vg in pants.data.vertices[ni].groups:
                            gn = g_map.get(vg.group, "")
                            if gn and vg.weight > 1e-4:
                                acc[gn] = acc.get(gn, 0.0) + vg.weight
                    top = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
                    tot = sum(w for _, w in top)
                    if tot > 1e-6:
                        updates[bv.index] = [(gn, w / tot) for gn, w in top]
            for vi, wl in updates.items():
                for g in pants.vertex_groups:
                    g.remove([vi])
                for gn, w in wl:
                    pants.vertex_groups[gn].add([vi], w, "REPLACE")
        bm.free()

    return {"saddle_moved": moved, "hanger_moved": hanger_moved, "sleeve_weight_iters_verts": smoothed}


# ---------------------------------------------------------------------------
# Topology & Rig Integrity Verification
# ---------------------------------------------------------------------------

def check_rig_and_topology(arm: bpy.types.Object, meshes: list[bpy.types.Object]) -> dict:
    nm_total = 0
    bad_names = []
    min_z = 1e9
    max_z = -1e9
    bad_lr = []
    for o in meshes:
        if "cushion" in o.name.lower() or "cushion" in o.data.name.lower():
            bad_names.append(o.name)
        mw = o.matrix_world
        for v in o.data.vertices:
            wz = (mw @ v.co).z
            min_z = min(min_z, wz)
            max_z = max(max_z, wz)
        bm = bmesh.new()
        bm.from_mesh(o.data)
        nm = sum(1 for e in bm.edges if len(e.link_faces) > 2)
        nm_total += nm
        bm.free()
        # Check cross-midline LR vertex weights outside central band (|x| > 0.028m)
        gnames = {g.index: g.name for g in o.vertex_groups}
        for v in o.data.vertices:
            wx = (mw @ v.co).x
            if abs(wx) > 0.030:
                for g in v.groups:
                    gn = gnames.get(g.group, "")
                    if g.weight > 0.15:
                        if wx > 0.030 and "Right" in gn and ("Leg" in gn or "Foot" in gn or "Arm" in gn or "Hand" in gn):
                            bad_lr.append((o.name, v.index, round(wx, 3), gn, round(g.weight, 2)))
                        elif wx < -0.030 and "Left" in gn and ("Leg" in gn or "Foot" in gn or "Arm" in gn or "Hand" in gn):
                            bad_lr.append((o.name, v.index, round(wx, 3), gn, round(g.weight, 2)))
    def_bones = [b.name for b in arm.data.bones if b.use_deform]
    return {
        "deform_bones": len(def_bones),
        "has_headtop_end": any(b.endswith("HeadTop_End") for b in def_bones),
        "non_manifold_gt2": nm_total,
        "bad_names": bad_names,
        "min_z": round(min_z, 6),
        "max_z": round(max_z, 4),
        "world_bad_lr_count": len(bad_lr),
        "world_bad_lr_sample": bad_lr[:8],
    }


def main():
    print(f"[v5] Opening immutable backup: {BACKUP_BLEND}")
    bpy.ops.wm.open_mainfile(filepath=str(BACKUP_BLEND))
    arm = bpy.data.objects["MARCUS_RIG"]

    # Ensure pure Pose 00 before geometry edits
    for pb in arm.pose.bones:
        pb.location = (0, 0, 0)
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.rotation_euler = (0, 0, 0)
        pb.scale = (1, 1, 1)
    if arm.animation_data:
        arm.animation_data.action = None
    bpy.context.view_layer.update()

    # Enforce object data.name == object.name (no stale "cushion" names!)
    for o in bpy.data.objects:
        if o.type == "MESH" and not o.hide_render:
            if o.data.users == 1 and o.data.name != o.name:
                o.data.name = o.name

    meshes_before = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    report = {}

    print("[v5] Stage B1: Coherent neck/traps/chest/waist/cargo-leg proportions...")
    report["proportions"] = apply_coherent_proportions(meshes_before)

    print("[v5] Stage B2: Centered boot toe-box slimming (Z=0.000 m dead-flat)...")
    report["boots"] = slim_marcus_boots_centered(meshes_before)

    print("[v5] Stage B3: Tighter helmet & goggle brow framing...")
    report["helmet_framing"] = tighten_helmet_goggle_framing()

    print("[v5] Stage B4: MOLLE relief, ribbed PMAGs, whip antenna, twin olive hip pouch, 8-layer gauze...")
    report["molle_relief"] = upgrade_molle_and_pouch_relief()
    report["pmags"] = upgrade_front_pmags(arm)
    report["antenna"] = upgrade_radio_whip_antenna()
    report["hip_pouch"] = rebuild_twin_olive_hip_pouch(arm)
    report["bandage"] = rebuild_layered_frayed_bandage(arm)

    print("[v5] Stage C1: Analytic directional cloth folds...")
    report["cloth_folds"] = sculpt_directional_cloth_folds()

    print("[v5] Stage C2: Physical 3-5 mm strap/belt/holster/vest fabric indentation...")
    report["strap_indent"] = apply_strap_indent()

    print("[v5] Stage C3: Snap rear horseshoe saddle outside pants + smooth Stride armpit weights...")
    report["saddle_and_stride"] = fix_rear_saddle_and_stride_weight()

    print("[v5] Stage D1: Vertex-guided face/neck skin + eye upper-lid shadow + cornea...")
    report["head_skin"] = upgrade_head_skin_vertex_guided()
    report["eyes"] = upgrade_eyes_with_lid_shadow()

    print("[v5] Stage D2: High-freq woven gauze + matte dried arterial blood (#3B1313)...")
    report["gauze_tex"] = synthesize_bandage_gauze_v5()

    print("[v5] Stage D3: Weathered palette, concrete dust scuffing, RNM normals, dark smoked goggles, zoned ORM...")
    report["materials"] = apply_all_stage_d_materials()

    meshes_after = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    report["pbr_dispersion"] = v3.audit_hero_pbr_dispersion(meshes_after)
    report["rig_and_topo"] = check_rig_and_topology(arm, meshes_after)

    # Save master blend cleanly (keep v4.1 backup untouched!)
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(MASTER_BLEND))
    out_json = QA_DIR / "v5_upgrade_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print("[v5] SAVED", MASTER_BLEND)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
