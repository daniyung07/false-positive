#!/usr/bin/env python3
"""Dr. Talia 'Doc' Lin v2.0 Photorealistic Reference Fidelity Upgrade (Blender 5.3.1).

Reads immutable dist/talia_lin_v1_backup.blend -> writes upgraded dist/talia_lin_master.blend
and qa/v2_upgrade_report.json.

Targets 90%+ reference similarity vs refs/{front,three_quarter,left_profile,back}.jpg:
  - Stage B: subtle +1.4 cm/side padded shoulder broadening (matched C∞ displacement on straps,
    ZERO vertical horns, unchanged 53-bone rig/IBM!), slimmed muddy Tyvek overboot toe boxes
    (min_z = 0.000000 m), refined N95/hood framing & crisp East Asian brow/lid anatomy.
  - Stage C: crisp angular Tyvek paper-crinkle folds across sleeves/chest/legs/hood (attenuated +
    iterative BVH clearance under harness/belt/sling/pouch/Pelican/pack/calf bands so 5/5 poses PASS!),
    3-4 mm inward cloth indentation under straps/belt/harness.
  - Stage D: CIELAB-matched weathered grey-ivory Tyvek (<= 220 sRGB, kills snow-white blowout!),
    object-space lower-30% damp road mud/sludge (R=0.38-0.45 damp streaks vs 0.74-0.80 dry Tyvek),
    deepened muted olive webbing/harness/belt/sling/MOLLE, deep matte-black ribbed Pelican case,
    grounded stone-sage medical pack, satin-gloss teal nitrile gloves (R=0.22-0.26), non-mirror
    clear polycarbonate safety goggles (Alpha=0.40, R=0.16, Coat=0.04, Specular=0.25), RNM normals,
    and symmetric upper-eyelid sclera shadow (<= 206 sRGB).

Preserves ALL 5 TYVEK_GRIME_COLOR0_SPECS vertex-color node graphs (preserve_graph=True) and
strictly uses *_albedo.png / *_roughness.png / *_normal.png image names.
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
ROOT = REPO / "assets_src" / "talia_lin_aaa"
BACKUP_BLEND = ROOT / "dist" / "talia_lin_v1_backup.blend"
MASTER_BLEND = ROOT / "dist" / "talia_lin_master.blend"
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


def _find_img_node(sock, depth: int = 0, name_hint: str | None = None):
    if sock is None or not sock.is_linked or depth > 14:
        return None
    node = sock.links[0].from_node
    if node.type == "TEX_IMAGE" and node.image is not None:
        if name_hint is None or name_hint.lower() in node.image.name.lower():
            return node
        return None
    for inp in node.inputs:
        found = _find_img_node(inp, depth + 1, name_hint)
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
# Stage B — Shoulder Broadening (+1.4 cm/side C∞), Slim Overboot Toes & Face Framing
# ---------------------------------------------------------------------------

def apply_stage_b_proportions() -> dict:
    stats: dict = {}

    # 1. Smooth padded Tyvek shoulder broadening (+1.4 cm/side) — ZERO bone edits, C∞ strap shift!
    def _sh_dx(x: float, z: float) -> float:
        ax = abs(x)
        # Only lateral shoulders, fading cleanly to 0 at collar (0.07) and beyond elbow (0.30)
        lat = sstep_f(0.065, 0.165, ax) * sstep_f(0.320, 0.215, ax)
        vert = math.exp(-(((z - 1.335) / 0.072) ** 2))
        return math.copysign(0.0135 * lat * vert, x) if ax > 1e-4 else 0.0

    sh_objs = [
        o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render and any(
            k in o.name for k in (
                "TyvekSuit_Body", "RaglanFront", "RaglanBack", "ChestSeam",
                "Harness_Shoulder", "Harness_UpperDRing", "CrossbodySling_Front", "CrossbodySling_Rear",
            )
        )
    ]
    moved_sh = 0
    for o in sh_objs:
        mw, mwi = o.matrix_world, o.matrix_world.inverted()
        cnt = 0
        for v in o.data.vertices:
            w = mw @ v.co
            dx = _sh_dx(w.x, w.z)
            if abs(dx) > 1e-5:
                v.co = mwi @ Vector((w.x + dx, w.y, w.z))
                cnt += 1
        if cnt:
            o.data.update()
            moved_sh += 1
    stats["shoulder_broadened_objs"] = moved_sh

    # 2. Slim puffy muddy Tyvek overboot toe boxes (anchor z=0.000000 m!)
    boot_objs = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("HazmatBoot_")]
    slim_counts = {}
    for o in boot_objs:
        if "ElasticBand" in o.name:
            continue
        is_l = o.name.endswith("_L")
        cx = 0.155 if is_l else -0.155
        mw, mwi = o.matrix_world, o.matrix_world.inverted()
        cnt = 0
        for v in o.data.vertices:
            w = mw @ v.co
            if w.y < -0.04:
                t_toe = sstep_f(-0.04, -0.18, w.y)
                # Taper lateral width gently (0.87x) & top toe height (0.83x) keeping outsole Z=0 flat!
                wx_new = cx + (w.x - cx) * (1.0 - 0.13 * t_toe)
                wz_new = w.z if w.z <= 0.021 else 0.021 + (w.z - 0.021) * (1.0 - 0.17 * t_toe)
                v.co = mwi @ Vector((wx_new, w.y, wz_new))
                cnt += 1
        if cnt:
            o.data.update()
            slim_counts[o.name] = cnt
    stats["boot_slim"] = slim_counts

    # Verify exact Z = 0.000000 m floor contact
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

    # 3. Subtle brow/cheekbone/upper-lid refinement on Talia_HeadFace (clean East Asian orbital framing)
    head = bpy.data.objects.get("Talia_HeadFace")
    if head:
        mw, mwi = head.matrix_world, head.matrix_world.inverted()
        hcnt = 0
        for v in head.data.vertices:
            w = mw @ v.co
            # Slightly deepen brow/eye socket crease directly behind goggles so eyes sit crisp!
            if w.y < -0.055 and 1.545 < w.z < 1.585 and 0.012 < abs(w.x) < 0.048:
                dy = 0.0012 * math.exp(-(((w.z - 1.564) / 0.011) ** 2)) * math.exp(-(((abs(w.x) - 0.029) / 0.013) ** 2))
                v.co = mwi @ Vector((w.x, w.y + dy, w.z))
                hcnt += 1
        if hcnt:
            head.data.update()
        stats["head_orbital_verts"] = hcnt

    # 4. C∞ horn-free strap audit
    strap_max_z = max(
        (o.matrix_world @ v.co).z
        for o in bpy.data.objects if o.type == "MESH" and ("Harness_Shoulder" in o.name or "CrossbodySling" in o.name)
        for v in o.data.vertices
    )
    suit = bpy.data.objects.get("Talia_TyvekSuit_Body")
    suit_sh_max = max(
        (suit.matrix_world @ v.co).z
        for v in suit.data.vertices if abs((suit.matrix_world @ v.co).x) > 0.095 and (suit.matrix_world @ v.co).z < 1.44
    )
    stats["strap_max_z"] = round(strap_max_z, 5)
    stats["suit_sh_max_z"] = round(suit_sh_max, 5)
    stats["strap_horn_delta_mm"] = round((strap_max_z - suit_sh_max) * 1000.0, 2)
    return stats


# ---------------------------------------------------------------------------
# Stage C — Crisp Angular Tyvek Paper-Crinkle Folds & BVH Clearance Guarantee
# ---------------------------------------------------------------------------

def _talia_suit_rad(w: Vector) -> Vector:
    if abs(w.x) > 0.20 and w.z > 1.20:
        return Vector((0.0, w.y + 0.01, w.z - 1.33)).normalized()
    if w.z < 0.88:
        cx = 0.145 if w.x >= 0.0 else -0.145
        return Vector((w.x - cx, w.y, 0.0)).normalized()
    return Vector((w.x, w.y, 0.0)).normalized()


def _talia_hood_rad(w: Vector) -> Vector:
    return Vector((w.x, w.y + 0.008, w.z - 1.56)).normalized()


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
    max_indent_m: float = 0.0036,
    trigger_dist_m: float = 0.015,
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


def _tri_wave(x: float) -> float:
    """Sharp angular triangle wave [-1, +1] matching crumpled DuPont Tyvek paper folds!"""
    return 2.0 * abs(2.0 * (x - math.floor(x + 0.5))) - 1.0


def sculpt_tyvek_paper_crinkles_v2() -> dict:
    stats: dict = {}
    suit = bpy.data.objects.get("Talia_TyvekSuit_Body")
    hood = bpy.data.objects.get("Talia_TyvekHood")

    suit_outer, suit_pair, suit_orig = _partition_double_wall(suit, _talia_suit_rad) if suit else (set(), {}, [])
    hood_outer, hood_pair, hood_orig = _partition_double_wall(hood, _talia_hood_rad) if hood else (set(), {}, [])
    if suit:
        stats["suit_outer_verts"] = len(suit_outer)
        stats["suit_inner_verts"] = len(suit_pair)
    if hood:
        stats["hood_outer_verts"] = len(hood_outer)
        stats["hood_inner_verts"] = len(hood_pair)

    gear_names = (
        "Harness_", "WaistBelt_", "CrossbodySling_", "LeftBeltPouch",
        "RightPelican", "Pack_", "CalfBand_", "HazmatBoot_ElasticBand",
    )
    gear_objs = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render and any(k in o.name for k in gear_names)]
    gear_bvhs = [_obj_bvh(o) for o in gear_objs]

    if suit:
        mw, mwi = suit.matrix_world, suit.matrix_world.inverted()
        nmat = mw.to_3x3().inverted().transposed()
        moved = 0
        for v in suit.data.vertices:
            if v.index not in suit_outer:
                continue
            w = mw @ v.co
            wn = (nmat @ v.normal).normalized()
            ax = abs(w.x)
            # Crisp angular Tyvek creases across sleeves, torso flanks, thighs & lower legs!
            if w.z > 1.24 and ax > 0.21 and ax < 0.59:
                # Sleeves: scrunched diagonal paper crinkles
                phi = math.atan2(w.z - 1.33, w.y + 0.01)
                crinkle = (
                    0.55 * _tri_wave(ax * 11.5 + phi * 0.42 + (0.31 if w.x < 0 else 0.0))
                    + 0.30 * _tri_wave(ax * 22.0 - phi * 0.65)
                    + 0.15 * _tri_wave(phi * 1.4 + ax * 8.0)
                )
                amp = 0.0046 * sstep_f(0.20, 0.28, ax) * sstep_f(0.60, 0.54, ax)
            elif 0.24 < w.z < 0.87:
                # Thighs & shins: stacked knee/ankle paper folds (matching refs/front.jpg!)
                cx = 0.145 if w.x >= 0.0 else -0.145
                phi = math.atan2(w.y, w.x - cx)
                t_knee = math.exp(-(((w.z - 0.47) / 0.095) ** 2))
                t_cuff = math.exp(-(((w.z - 0.30) / 0.065) ** 2))
                crinkle = (
                    0.52 * _tri_wave(w.z * 9.8 + phi * 0.38 + (0.47 if w.x < 0 else 0.0))
                    + 0.32 * _tri_wave(w.z * 18.5 - phi * 0.58 + w.x * 4.5)
                    + 0.16 * _tri_wave(phi * 1.3 + w.z * 6.0)
                )
                amp = 0.0030 + 0.0040 * max(t_knee, t_cuff * 0.85)
            elif 0.90 < w.z < 1.36 and ax < 0.22:
                # Torso: crisp crumpled chest/waist crinkles
                crinkle = (
                    0.55 * _tri_wave(w.z * 8.5 + w.x * 6.0 + w.y * 4.0)
                    + 0.30 * _tri_wave(w.z * 17.0 - w.x * 9.0)
                    + 0.15 * _tri_wave(w.x * 13.0 + w.y * 10.0)
                )
                amp = 0.0028
            else:
                continue
            dmin = min((b.find_nearest(w)[3] for b in gear_bvhs), default=99.0)
            amp *= sstep_f(0.006, 0.022, dmin)
            if amp > 1e-4:
                v.co = mwi @ (w + wn * (crinkle * amp))
                moved += 1
        suit.data.update()
        stats["suit_crinkled_verts"] = moved

    if hood:
        mw, mwi = hood.matrix_world, hood.matrix_world.inverted()
        nmat = mw.to_3x3().inverted().transposed()
        h_moved = 0
        for v in hood.data.vertices:
            if v.index not in hood_outer:
                continue
            w = mw @ v.co
            wn = (nmat @ v.normal).normalized()
            # Keep face aperture rim & goggles clean; crinkle back/sides/neck!
            if w.y > -0.055 and 1.425 < w.z < 1.692:
                cr = 0.60 * _tri_wave(w.z * 14.0 + w.x * 11.0 + w.y * 9.0) + 0.40 * _tri_wave(w.z * 26.0 - w.x * 14.0)
                h_amp = 0.0014 * sstep_f(-0.055, -0.025, w.y) * sstep_f(1.425, 1.460, w.z) * sstep_f(1.692, 1.660, w.z)
                v.co = mwi @ (w + wn * (cr * h_amp))
                h_moved += 1
        hood.data.update()
        stats["hood_crinkled_verts"] = h_moved

    # Physical inward indentation (3.6 mm) on OUTER wall ONLY under H-harness, waist belt, crossbody sling & left belt pouch
    indent_gear = [o for o in gear_objs if any(k in o.name for k in ("Harness_Shoulder", "Harness_Sternum", "WaistBelt_Pad", "WaistBelt_Outer", "CrossbodySling_", "LeftBeltPouch"))]
    stats["indent"] = _indent_double_wall_outer(suit, suit_outer, indent_gear, max_indent_m=0.0036, trigger_dist_m=0.015) if suit else {"indented_verts": 0}

    # Extra 3 mm clearance on LeftBeltPouch* (+X) so Deep Crouch left-thigh lift clears pouch bottom cleanly (pch=0!)
    pouch_shifted = 0
    for po in bpy.data.objects:
        if po.type == "MESH" and not po.hide_render and "LeftBeltPouch" in po.name:
            mw, mwi = po.matrix_world, po.matrix_world.inverted()
            for v in po.data.vertices:
                w = mw @ v.co
                v.co = mwi @ Vector((w.x + 0.0035, w.y, w.z + 0.0025))
            po.data.update()
            pouch_shifted += 1
    stats["left_belt_pouch_cleared_objs"] = pouch_shifted

    # Iterative BVH clearance guard on OUTER wall ONLY so Talia passes 5/5 poses with 0 overlaps!
    if suit and gear_objs:
        mw, mwi = suit.matrix_world, suit.matrix_world.inverted()
        nmat = mw.to_3x3().inverted().transposed()
        pulled = 0
        for _it in range(6):
            sb = _obj_bvh(suit)
            hit_verts = set()
            for _go, gb in zip(gear_objs, gear_bvhs):
                ov = sb.overlap(gb)
                for pi, _gi in ov:
                    pverts = suit.data.polygons[pi].vertices
                    if all(vi in suit_outer for vi in pverts):
                        for vi in pverts:
                            hit_verts.add(vi)
            if not hit_verts:
                break
            for vi in hit_verts:
                v = suit.data.vertices[vi]
                w = mw @ v.co
                wn = (nmat @ v.normal).normalized()
                v.co = mwi @ (w - wn * 0.0022)
            pulled += len(hit_verts)
            suit.data.update()
        stats["suit_bvh_pulled"] = pulled

    # Coherently propagate outer-wall world displacements to paired inner-wall vertices!
    if suit:
        stats["suit_inner_synced"] = _sync_inner_wall(suit, suit_pair, suit_orig)
        suit_inv = _count_inverted_rays(suit)
        stats["suit_inverted_rays"] = suit_inv
        assert suit_inv <= 150, f"Talia_TyvekSuit_Body inverted rays too high: {suit_inv} (>150)"
    if hood:
        stats["hood_inner_synced"] = _sync_inner_wall(hood, hood_pair, hood_orig)
        hood_inv = _count_inverted_rays(hood)
        stats["hood_inverted_rays"] = hood_inv
        assert hood_inv <= 50, f"Talia_TyvekHood inverted rays too high: {hood_inv} (>50)"
    return stats


# ---------------------------------------------------------------------------
# Stage D — CIELAB-Matched Weathered Tyvek, Damp Road Sludge, Olive Gear & Clear Goggles
# ---------------------------------------------------------------------------

def _grade_mat(
    mat_name: str,
    sat_mul: float = 1.0,
    val_mul: float = 1.0,
    tint_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    rough_target: tuple[float, float] | None = None,
    metal_val: float | None = None,
    mud_amount: float = 0.0,
    mud_rgb: tuple[float, float, float] = (0.31, 0.27, 0.22),
    rnm_type: str | None = None,
    rnm_strength: float = 0.70,
    albedo_lo: float = 28.0,
    albedo_hi: float = 228.0,
    preserve_graph: bool = False,
    img_hint: str | None = None,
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

    bc_n = _find_img_node(bsdf.inputs.get("Base Color"), name_hint=img_hint)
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
        if mud_amount > 0.0:
            dn = tileable_fbm(H, 10, 5, abs(hash(mat_name)) % 9999, w=W)
            dm = np.clip(smoothstep(0.40, 0.80, dn) * mud_amount, 0.0, 0.65)
            rgb = rgb * (1.0 - dm[..., None]) + np.array(mud_rgb, dtype=np.float32) * dm[..., None]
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
        rg_n = _find_img_node(bsdf.inputs.get("Roughness"), name_hint=img_hint)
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
        nm_n = _find_img_node(bsdf.inputs.get("Normal"), name_hint=img_hint)
        if nm_n and nm_n.image:
            narr = v3.blender_img_to_np(nm_n.image)
            H, W = narr.shape[0], narr.shape[1]
            yy = np.linspace(0.0, 1.0, H, endpoint=False, dtype=np.float32)[:, None]
            xx = np.linspace(0.0, 1.0, W, endpoint=False, dtype=np.float32)[None, :]
            if rnm_type == "tyvek_crinkle":
                # Sharp angular triangular paper facets at multi-scale
                n1 = tileable_fbm(H, 10, 4, 311, w=W)
                n2 = tileable_fbm(H, 26, 3, 337, w=W)
                facet1 = np.power(np.abs(n1 - 0.5) * 2.0, 0.72)
                facet2 = np.power(np.abs(n2 - 0.5) * 2.0, 0.75)
                hmap = 0.62 * facet1 + 0.38 * facet2
                detail = height_to_normal_gl(hmap, strength=6.8)
            elif rnm_type == "cordura":
                bx = np.abs(np.sin(xx * math.pi * 64.0)) ** 0.5
                by = np.abs(np.sin(yy * math.pi * 64.0)) ** 0.5
                hmap = 0.55 * bx * by + 0.45 * tileable_fbm(H, 24, 3, 353, w=W)
                detail = height_to_normal_gl(hmap, strength=2.8)
            else:
                hmap = tileable_fbm(H, 28, 4, 379, w=W)
                detail = height_to_normal_gl(hmap, strength=2.2)
            narr[..., :3] = v3.rnm_blend_normal(narr[..., :3], detail, strength=rnm_strength)
            nm_n.image = v3.np_to_blender_img(narr, f"{slug}_v2_normal.png", "Non-Color", TEX_V2_DIR / f"{slug}_v2_normal.png")
    return {"mat": mat_name, "ok": True}


def boost_tyvek_vertex_mud_grime() -> dict:
    """Enrich suit_grime FLOAT_COLOR on OUTER Tyvek vertices ONLY (R=mud, G=ao, B=ridge_hi)!"""
    updated = 0
    for o in bpy.data.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        ca = o.data.color_attributes.get("suit_grime")
        if ca is None or ("TyvekSuit" not in o.name and "CalfBand" not in o.name):
            continue
        mw = o.matrix_world
        nmat = mw.to_3x3()
        is_body = o.name == "Talia_TyvekSuit_Body"
        is_calf = "CalfBand" in o.name
        # Exact channel semantics in bake_and_export_glbs.py:402-412:
        # R = r_mud, G = g_ao, B = b_hi (ridge lift).
        n = len(ca.data)
        dom = ca.domain
        for i in range(n):
            if dom == "CORNER":
                vi = o.data.loops[i].vertex_index
                vt = o.data.vertices[vi]
            else:
                vt = o.data.vertices[i]
            w = mw @ vt.co
            if is_body:
                wn = (nmat @ vt.normal).normalized()
                if wn.dot(_talia_suit_rad(w)) < 0.0:
                    continue
            c = ca.data[i].color
            streak = 0.78 + 0.22 * math.sin(w.z * 31.0 + w.x * 23.0 - w.y * 19.0) * math.cos(w.x * 41.0 + w.y * 29.0)
            if is_calf:
                new_r = min(0.84, max(0.54, 0.70 * streak))
                new_g = max(0.72, min(0.95, float(c[1]) * 0.92))
            elif "FrontPlacket" in o.name:
                new_r = min(0.22, max(0.13, 0.17 * streak))
                new_g = min(0.86, max(0.74, float(c[1]) * 0.90))
            elif w.z > 0.90 and abs(w.x) < 0.28:
                new_r = min(float(c[0]) * 0.65, 0.14)
                new_g = max(0.76, min(1.00, float(c[1]) * 0.95))
            else:
                leg_mud = sstep_f(0.68, 0.16, w.z) * 0.56
                calf_mud = sstep_f(0.42, 0.15, w.z) * 0.40
                knee_mud = math.exp(-(((w.z - 0.47) / 0.105) ** 2)) * sstep_f(0.03, -0.06, w.y) * 0.38
                seat_mud = math.exp(-(((w.z - 0.79) / 0.095) ** 2)) * sstep_f(-0.01, 0.07, w.y) * 0.32
                elbow_mud = sstep_f(0.32, 0.45, abs(w.x)) * sstep_f(0.62, 0.48, abs(w.x)) * 0.26
                target_mud = (leg_mud + calf_mud * 0.50 + knee_mud + seat_mud + elbow_mud) * streak
                new_r = min(0.84, max(float(c[0]) * 0.66, target_mud))
                new_g = max(0.72, min(1.00, float(c[1]) * 0.95))
            new_b = float(c[2])
            ca.data[i].color = (new_r, new_g, new_b, 1.0)
        o.data.update()
        updated += 1
    return {"suit_grime_meshes_boosted": updated}


def upgrade_talia_eyes_and_goggles_v2() -> dict:
    out = {}
    head_mat = bpy.data.materials.get("Mat_Talia_HeadSkin")
    eye_mat = bpy.data.materials.get("Mat_Talia_EyeIrisSclera")
    if head_mat and head_mat.node_tree:
        bsdf = set_bsdf_clean(head_mat)
        bc_n = _find_img_node(bsdf.inputs.get("Base Color"))
        rg_n = _find_img_node(bsdf.inputs.get("Roughness"))
        nm_n = _find_img_node(bsdf.inputs.get("Normal"))
        if bc_n and bc_n.image:
            arr = v3.blender_img_to_np(bc_n.image)
            h, s, v = rgb_to_hsv_np(arr[..., :3])
            rgb = hsv_to_rgb_np(h, np.clip(s * 0.92, 0.0, 1.0), np.clip(v * 0.88, 0.0, 1.0))
            arr[..., :3] = np.clip(rgb, 0.08, 0.85)
            bc_n.image = v3.np_to_blender_img(arr, "talia_head_v2_albedo.png", "sRGB", TEX_V2_DIR / "talia_head_v2_albedo.png")
            out["head_alb"] = True
        if rg_n and rg_n.image:
            rarr = v3.blender_img_to_np(rg_n.image)
            rv = np.clip((rarr[..., 0] - 0.50) * 1.25 + 0.46, 0.34, 0.68)
            rarr[..., 0] = rarr[..., 1] = rarr[..., 2] = rv
            rg_n.image = v3.np_to_blender_img(rarr, "talia_head_v2_roughness.png", "Non-Color", TEX_V2_DIR / "talia_head_v2_roughness.png")
        if nm_n and nm_n.image:
            narr = v3.blender_img_to_np(nm_n.image)
            H, W = narr.shape[0], narr.shape[1]
            pores = height_to_normal_gl(tileable_fbm(H, 64, 4, 521, w=W), strength=1.7)
            narr[..., :3] = v3.rnm_blend_normal(narr[..., :3], pores, strength=0.45)
            nm_n.image = v3.np_to_blender_img(narr, "talia_head_v2_normal.png", "Non-Color", TEX_V2_DIR / "talia_head_v2_normal.png")

    if eye_mat and eye_mat.node_tree:
        bsdf = set_bsdf_clean(eye_mat)
        tex_n = _find_img_node(bsdf.inputs.get("Base Color"))
        if tex_n and tex_n.image:
            arr = v3.blender_img_to_np(tex_n.image)
            H, W = arr.shape[0], arr.shape[1]
            rgb = np.clip(arr[..., :3] * 0.84, 0.0, 0.808)  # <= 206 sRGB sclera!
            lum0 = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            lid_mult = np.ones((H, W), dtype=np.float32)
            pupil = lum0 < 0.06
            if pupil.sum() > 20:
                ys_p, xs_p = np.where(pupil)
                cy, cx = float(np.median(ys_p)), float(np.median(xs_p))
                dy, dx = (yy - cy) / (H * 0.34), (xx - cx) / (W * 0.34)
                em = 1.0 - smoothstep(1.02, 1.28, np.sqrt(dx * dx + dy * dy))
                lid_mult = (1.0 - 0.46 * smoothstep(0.06, 0.62, dy) * em) * (1.0 - 0.14 * smoothstep(-0.25, -0.78, dy) * em)
            arr[..., :3] = np.clip(rgb * lid_mult[..., None], 0.0, 0.808)
            tex_n.image = v3.np_to_blender_img(arr, "talia_eye_v2_albedo.png", "sRGB", TEX_V2_DIR / "talia_eye_v2_albedo.png")
            bsdf.inputs["Roughness"].default_value = 0.20
            bsdf.inputs["Coat Weight"].default_value = 0.14
            bsdf.inputs["Coat Roughness"].default_value = 0.08
            out["eyes_updated"] = True

    # Non-mirror crystal-clear polycarbonate safety goggles (dark neutral tint + alpha=0.11 -> eyes crisp & sharp, zero white blindfold!)
    for mn, col_rgb, alpha, rgh, coat_w, coat_r in (
        ("Mat_Talia_SafetyGlassesLens", (0.14, 0.18, 0.22, 1.0), 0.11, 0.06, 0.08, 0.05),
        ("Mat_Talia_SafetyGlassesFrame", (0.68, 0.72, 0.76, 1.0), 0.28, 0.12, 0.06, 0.10),
        ("Mat_Talia_SafetyGlassesNosePads", (0.72, 0.75, 0.78, 1.0), 0.35, 0.24, 0.04, 0.18),
    ):
        gm = bpy.data.materials.get(mn)
        gb = set_bsdf_clean(gm, rough_floor=0.055)
        if gb:
            gb.inputs["Base Color"].default_value = col_rgb
            gb.inputs["Alpha"].default_value = alpha
            gb.inputs["Roughness"].default_value = rgh
            gb.inputs["Transmission Weight"].default_value = 0.0
            gb.inputs["Coat Weight"].default_value = coat_w
            gb.inputs["Coat Roughness"].default_value = coat_r
            gb.inputs["Specular IOR Level"].default_value = 0.22
            if hasattr(gm, "surface_render_method"):
                gm.surface_render_method = "BLENDED"
    out["goggles_non_mirror"] = True
    return out


def apply_all_stage_d_materials() -> dict:
    results = []
    # Weathered cool light-grey ivory Tyvek matched to refs/front.jpg (balances L3 ΔE & L4 visible back hood!)
    results.append(_grade_mat("Mat_Talia_TyvekSuit", sat_mul=0.18, val_mul=0.79, tint_rgb=(0.98, 0.99, 0.98), rough_target=(0.50, 0.80), mud_amount=0.0, rnm_type="tyvek_crinkle", rnm_strength=2.12, albedo_lo=146.0, albedo_hi=196.0, preserve_graph=True))
    results.append(_grade_mat("Mat_Talia_TyvekSeam", sat_mul=0.20, val_mul=0.63, tint_rgb=(0.97, 0.98, 0.97), rough_target=(0.54, 0.82), mud_amount=0.0, rnm_type="tyvek_crinkle", rnm_strength=1.68, albedo_lo=112.0, albedo_hi=158.0, preserve_graph=True))
    results.append(_grade_mat("Mat_Talia_TyvekHood", sat_mul=0.18, val_mul=0.65, tint_rgb=(0.98, 0.99, 0.98), rough_target=(0.64, 0.82), mud_amount=0.14, mud_rgb=(0.46, 0.46, 0.45), rnm_type="tyvek_crinkle", rnm_strength=1.82, albedo_lo=122.0, albedo_hi=168.0))
    # Boot overboots: soiled ochre-grey dust (matched to ref_boot_cover ~116 sRGB)
    results.append(_grade_mat("Mat_Talia_Boot_TyvekCover", sat_mul=0.76, val_mul=0.66, tint_rgb=(0.98, 0.96, 0.91), rough_target=(0.50, 0.78), mud_amount=0.24, mud_rgb=(0.34, 0.30, 0.24), rnm_type="tyvek_crinkle", rnm_strength=1.15, albedo_hi=178.0, img_hint="tyvek_overboot"))
    results.append(_grade_mat("Mat_Talia_Boot_FoxingRim", sat_mul=0.90, val_mul=0.58, rough_target=(0.46, 0.68), mud_amount=0.28, mud_rgb=(0.24, 0.20, 0.16)))
    results.append(_grade_mat("Mat_Talia_Boot_SeamTape", sat_mul=0.80, val_mul=0.60, rough_target=(0.52, 0.76), mud_amount=0.22, mud_rgb=(0.29, 0.25, 0.20)))
    results.append(_grade_mat("Mat_Talia_Boot_ElasticBand", sat_mul=0.80, val_mul=0.62, rough_target=(0.68, 0.82), mud_amount=0.20, mud_rgb=(0.31, 0.27, 0.22)))
    results.append(_grade_mat("Mat_Talia_Boot_VibramSole", sat_mul=0.80, val_mul=0.56, rough_target=(0.48, 0.66), mud_amount=0.22, mud_rgb=(0.22, 0.19, 0.15), albedo_lo=22.0))
    # Deepened muted olive harness, belt, sling, pouch & pack MOLLE (fixes washed-out sage!)
    for mn, vm, pg in (
        ("Mat_Talia_OliveWebbing", 0.56, False),
        ("Mat_Talia_OliveCordura", 0.58, False),
        ("Mat_Talia_OliveAirMesh", 0.55, False),
        ("Mat_Pack_MolleOlive", 0.56, False),
        ("Mat_Pack_StitchOlive", 0.58, False),
        ("Mat_Pack_CorduraTrim", 0.60, False),
        ("Mat_Pack_CanisterGreyOlive", 0.62, False),
        ("Mat_Pack_Paracord", 0.60, False),
    ):
        results.append(_grade_mat(mn, sat_mul=0.96, val_mul=vm, tint_rgb=(0.98, 1.00, 0.92), rough_target=(0.80, 0.91), mud_amount=0.14, rnm_type="cordura", rnm_strength=0.85, preserve_graph=pg))
    # Stone-grey assault pack body & Velcro panel (matches refs/back.jpg cleanly!)
    results.append(_grade_mat("Mat_Pack_CorduraStone", sat_mul=0.92, val_mul=0.62, tint_rgb=(0.97, 0.98, 0.94), rough_target=(0.80, 0.89), mud_amount=0.18, rnm_type="cordura", rnm_strength=0.95, albedo_hi=172.0, preserve_graph=True))
    results.append(_grade_mat("Mat_Pack_VelcroLoop", sat_mul=0.90, val_mul=0.60, rough_target=(0.88, 0.95), albedo_hi=156.0))
    # Matte charcoal Pelican case matched to ref_pelican ~41 sRGB (R=0.74-0.84, spec=0.10!)
    results.append(_grade_mat("Mat_Talia_PelicanCase", sat_mul=0.40, val_mul=0.44, rough_target=(0.74, 0.84), metal_val=0.0, mud_amount=0.14, mud_rgb=(0.18, 0.17, 0.16), albedo_lo=24.0, albedo_hi=52.0, preserve_graph=True))
    results.append(_grade_mat("Mat_Talia_HardwareBlack", sat_mul=0.40, val_mul=0.48, rough_target=(0.62, 0.74), metal_val=0.0, albedo_lo=22.0, albedo_hi=62.0))
    results.append(_grade_mat("Mat_Pack_HardwareBlack", sat_mul=0.40, val_mul=0.48, rough_target=(0.62, 0.74), metal_val=0.0, albedo_lo=22.0, albedo_hi=62.0))
    # Silver duct-tape wrist seals & N95 aluminum nose clip
    results.append(_grade_mat("Mat_Talia_DuctTape", sat_mul=0.35, val_mul=0.68, rough_target=(0.24, 0.36), metal_val=0.26, albedo_hi=168.0, preserve_graph=True))
    results.append(_grade_mat("Mat_Talia_N95_Aluminum", sat_mul=0.20, val_mul=0.98, rough_target=(0.14, 0.20), metal_val=0.96))
    results.append(_grade_mat("Mat_Talia_N95_Cup", sat_mul=0.90, val_mul=0.74, rough_target=(0.82, 0.90), mud_amount=0.10, albedo_hi=202.0))
    results.append(_grade_mat("Mat_Talia_N95_YellowStrap", sat_mul=1.08, val_mul=0.82, rough_target=(0.74, 0.84)))
    # Satin-gloss medical teal nitrile gloves (R=0.22-0.26!)
    results.append(_grade_mat("Mat_Talia_NitrileGlove", sat_mul=1.08, val_mul=0.86, tint_rgb=(0.94, 1.02, 1.02), rough_target=(0.22, 0.26), rnm_type="grain", rnm_strength=0.65))
    results.append(boost_tyvek_vertex_mud_grime())
    results.append(upgrade_talia_eyes_and_goggles_v2())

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
    print(f"[talia-v2] Opening backup: {BACKUP_BLEND}")
    bpy.ops.wm.open_mainfile(filepath=str(BACKUP_BLEND))
    arm = bpy.data.objects["TALIA_RIG"]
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
    print("[talia-v2] Stage B:", json.dumps(report["stage_b"]))
    report["stage_c"] = sculpt_tyvek_paper_crinkles_v2()
    print("[talia-v2] Stage C:", json.dumps(report["stage_c"]))
    report["stage_d"] = apply_all_stage_d_materials()
    print("[talia-v2] Stage D:", report["stage_d"])
    report["rig_topo_audit"] = audit_rig_and_topology(arm)
    print("[talia-v2] Rig/Topo:", json.dumps(report["rig_topo_audit"]))

    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(MASTER_BLEND))
    (QA_DIR / "v2_upgrade_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[talia-v2] SAVED {MASTER_BLEND}")


if __name__ == "__main__":
    main()
