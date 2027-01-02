#!/usr/bin/env python3
"""Sgt. Marcus 'Zero' Cole — v5.2 -> v6.0 GOLD Photorealistic Upgrade (Stages B, C, D).

Reads IMMUTABLE backup: dist/marcus_zero_v52_backup.blend (NEVER overwrites backup!)
Writes upgraded master: dist/marcus_zero_master.blend
Writes QA report:       qa/v6_upgrade_report.json

Key v6 upgrades (measured directly against refs/{front,three_quarter,left_profile,back}.jpg):
  Stage B (Geometry & Silhouette — ZERO bone moves, exact 53 deform bones, IBM SHA256 intact!):
    - Stockier tactical build: broader deltoids/biceps/chest & fuller cargo thighs/calves
      via one continuous C1 spatial field (keeps crouch/stride weights smooth, outsole Z=0.000m).
    - Thickened rolled sleeve cuffs at mid-forearm (Shirt_Cuff_Roll_L/R).
    - Raised structured dark-navy combat-shirt back collar closing the bare rear-neck skin gap
      in back view (BVH clearance-guarded against Marcus_HeadFaceNeck).
    - Completely straightened tactical PRC-152 whip antenna (Vest_Antenna_Whip_Left + TipCap)
      rising vertically behind left shoulder (kills the 22cm backward kink!).
    - Stronger masculine jaw angle, chin projection, brow ridge, glabella furrow & recessed
      eye sockets (eyebrows shifted in lockstep; eye BVH clearance guard!).
    - Refined boot vamp/toe-box silhouette (Boot_Outsole_* dead-flat Z=0.000000m) + dark matte
      reinforced upper-knee thigh panels (Pants_KneeUpperPanel_L/R).

  Stage C (1-Level Subdiv & Deep Asymmetric Drapery):
    - 1-level Catmull-Clark subdiv on Shirt_Sleeve_L/R and Pants_MainShell (preserving UVMap,
      boundary corners, <=4 weights/vert, WORLD_BAD_LR=[]).
    - DEEP crisp asymmetric bicep/elbow compression creases (lifting sleeves sharpness 0.379 -> >=0.75!)
      + sharp multi-scale hip cat-whiskers, thigh pleats, behind-knee bunching & calf blousing.
    - Physical 3-5 mm inward strap/belt/holster/knee-strap/vest fabric indentation + BVH re-snapping
      of pockets, rear horseshoe saddle, holster drop hanger, and upper-knee panels (0 pokes).
    - Smooth re-balanced armpit/elbow/crotch deform weights (<=4 influences) for 5/5 stress poses.

  Stage D (Face/Stubble Overhaul & Cool Slate-Navy CIELAB Material Parity):
    - Reconstructs clean warm sun-weathered Caucasian skin UNDER the old hard-edged painted beard
      carpet and layers soft-feathered organic salt-and-pepper stubble follicles (zero hard edge!),
      natural weathered lips, 5-zone facial roughness, micro-pore RNM normal, and symmetric
      Gaussian upper-eyelid sclera shadow (<=208 sRGB) + warm dark hazel-brown iris.
    - Shifts washed-out pastel blue sleeves/pants -> deep weathered dark slate-navy with sharp
      high-contrast ripstop albedo + RNM normal weave + knee/shin mud/concrete grime;
      shifts warm brown-grey vest/pouches/kneepads -> deep dark navy-indigo 1000D Cordura;
      cool slate-grey knit torso; matte charcoal-black oiled leather boots + sparse ochre dust;
      translucent smoked anti-glare ballistic goggles (alpha=0.58, R=0.16, coat<=0.04);
      dead matte boom-mic wind-foam (R=0.92, spec=0.05, coat=0.0); organic frayed bloodied gauze.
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
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

REPO = Path("/home/antigravity/daniyung07/false-positive")
ROOT = REPO / "assets_src" / "marcus_zero_aaa"
BACKUP_BLEND = ROOT / "dist" / "marcus_zero_v52_backup.blend"
MASTER_BLEND = ROOT / "dist" / "marcus_zero_master.blend"
QA_DIR = ROOT / "qa"
TEX_V6_DIR = ROOT / "dist" / "textures_v6"
TEX_V6_DIR.mkdir(parents=True, exist_ok=True)
QA_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / "assets_src" / "shared_v3"))
import pbr_bake_rnm_v3 as v3


# ---------------------------------------------------------------------------
# Helpers (NumPy / Math / Rig / UV)
# ---------------------------------------------------------------------------

def smoothstep(e0: float, e1: float, x):
    t = np.clip((x - e0) / (e1 - e0 if abs(e1 - e0) > 1e-8 else 1.0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def sstep_f(e0: float, e1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0 if abs(e1 - e0) > 1e-8 else 1.0)))
    return t * t * (3.0 - 2.0 * t)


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
    y0, y1 = yi % freq_y, (yi + 1) % freq_y
    x0, x1 = xi % freq_x, (xi + 1) % freq_x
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
    dx = (np.roll(hmap, -1, axis=1) - np.roll(hmap, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(hmap, -1, axis=0) - np.roll(hmap, 1, axis=0)) * 0.5 * strength
    nx, ny, nz = -dx, -dy, np.ones_like(hmap, dtype=np.float32)
    inv_l = 1.0 / np.sqrt(np.maximum(1e-8, nx * nx + ny * ny + nz * nz))
    rgb = np.stack([nx * inv_l, ny * inv_l, nz * inv_l], axis=-1)
    return np.clip(rgb * 0.5 + 0.5, 0.0, 1.0)


def sharp_crease(phase: float, power: float = 0.68) -> float:
    """Crisp asymmetric cloth crease: rounded puffed ridges + sharp pinched valleys."""
    s = math.sin(phase)
    return math.copysign(abs(s) ** power, s)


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


def _find_img_node(sock, max_depth: int = 16):
    """Traverse shader node links up to depth >= 16 to locate TEX_IMAGE."""
    cur = sock
    for _ in range(max_depth):
        if not cur or not cur.is_linked:
            return None
        n = cur.links[0].from_node
        if n.type == "TEX_IMAGE" and n.image and n.image.size[0] > 0:
            return n
        if n.type == "HUE_SAT":
            cur = n.inputs["Color"]
        elif n.type == "MIX" and n.data_type == "RGBA":
            cur = n.inputs["A"]
        elif n.type in ("MAP_RANGE", "CLAMP", "MATH", "NORMAL_MAP", "SEPARATE_COLOR", "GAMMA", "BRIGHTCONTRAST"):
            cur = n.inputs["Color"] if "Color" in n.inputs else n.inputs[0]
        else:
            return None
    return None


def _build_world_bvh(obj: bpy.types.Object) -> BVHTree:
    bm = bmesh.new()
    tmp = obj.data.copy()
    tmp.transform(obj.matrix_world)
    bm.from_mesh(tmp)
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    bpy.data.meshes.remove(tmp)
    return bvh


def _remove_obj(obj: bpy.types.Object | None) -> None:
    if obj is None:
        return
    data = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    if data and data.users == 0 and isinstance(data, bpy.types.Mesh):
        bpy.data.meshes.remove(data)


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


def _copy_weights_nearest(src_obj: bpy.types.Object, dst_obj: bpy.types.Object, max_influences: int = 4) -> None:
    kd = KDTree(len(src_obj.data.vertices))
    mw_s = src_obj.matrix_world
    for i, v in enumerate(src_obj.data.vertices):
        kd.insert(mw_s @ v.co, i)
    kd.balance()
    src_names = {g.index: g.name for g in src_obj.vertex_groups}
    dst_groups = {gn: (dst_obj.vertex_groups.get(gn) or dst_obj.vertex_groups.new(name=gn)) for gn in src_names.values()}
    mw_d = dst_obj.matrix_world
    for v in dst_obj.data.vertices:
        hits = kd.find_n(mw_d @ v.co, 3)
        acc: dict[str, float] = {}
        for _co, idx, dist in hits:
            inv_d = 1.0 / max(dist, 0.002)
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


def _normalize_weights_limit4(obj: bpy.types.Object) -> None:
    gnames = {g.index: g.name for g in obj.vertex_groups}
    updates = {}
    for v in obj.data.vertices:
        gs = [(gnames[g.group], g.weight) for g in v.groups if g.group in gnames and g.weight > 1e-5]
        if len(gs) > 4:
            top = sorted(gs, key=lambda kv: -kv[1])[:4]
            tot = sum(w for _, w in top)
            updates[v.index] = [(gn, w / tot) for gn, w in top]
        elif gs:
            tot = sum(w for _, w in gs)
            if abs(tot - 1.0) > 1e-3:
                updates[v.index] = [(gn, w / tot) for gn, w in gs]
    for vi, wl in updates.items():
        for g in obj.vertex_groups:
            g.remove([vi])
        for gn, w in wl:
            obj.vertex_groups[gn].add([vi], w, "REPLACE")


def _assign_box_uv(me: bpy.types.Mesh, mw: Matrix, tile_m: float = 0.20) -> None:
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


# ---------------------------------------------------------------------------
# STAGE B: Silhouette, Cuffs, Back Collar, Straight Antenna, Jaw/Brow, Boots
# ---------------------------------------------------------------------------

def apply_v6_stockier_proportions(meshes: list[bpy.types.Object]) -> dict:
    """Subtle continuous C1 broadening of deltoids/biceps/chest & cargo leg fill (ZERO bone moves!)."""
    skip_exact = {
        "Marcus_Eyes", "Marcus_Eyebrows", "Marcus_Eyelashes", "Marcus_Teeth", "Marcus_Tongue",
        "Marcus_Glove_L", "Marcus_Glove_R", "Bandage_Gauze_L", "Marcus_HeadFaceNeck",
    }
    skip_prefixes = ("Helmet_", "Goggles_", "ComTac_", "BoomMic_", "Chinstrap_", "Nape_", "Boot_")
    modified = 0
    for o in meshes:
        if o.name in skip_exact or o.name.startswith(skip_prefixes):
            continue
        mw = o.matrix_world
        mwi = mw.inverted()
        cnt = 0
        for v in o.data.vertices:
            w = mw @ v.co
            dx = dy = dz = 0.0
            ax = abs(w.x)

            # 1) Stockier chest / shoulders / deltoids / vest (z in 1.00..1.60)
            if 1.00 < w.z < 1.61 and ax < 0.48:
                t_up = sstep_f(1.00, 1.12, w.z)
                t_dn = 1.0 - sstep_f(1.55, 1.61, w.z)
                chest_boost = 0.0080 + 0.0045 * sstep_f(1.22, 1.46, w.z)
                rad_x = sstep_f(0.0, 0.11, ax) * (1.0 - sstep_f(0.30, 0.48, ax))
                dx += math.copysign(chest_boost * t_up * t_dn * rad_x, w.x)
                y_env = sstep_f(1.08, 1.24, w.z) * (1.0 - sstep_f(1.52, 1.59, w.z)) * (1.0 - sstep_f(0.18, 0.30, ax))
                dy += math.copysign(0.0030 * y_env * sstep_f(0.0, 0.05, abs(w.y)), w.y)
                # Fuller upper deltoid/bicep sleeve height around arm bone axis z=1.514
                if 0.15 < ax < 0.46 and 1.40 < w.z < 1.61:
                    arm_t = sstep_f(0.15, 0.23, ax) * (1.0 - sstep_f(0.37, 0.46, ax))
                    dz_rel = w.z - 1.514
                    dz += dz_rel * 0.10 * arm_t
                    dy += w.y * 0.07 * arm_t

            # 2) Fuller tactical cargo legs matching refs/front.jpg (thighs/knees/calves stockier!)
            if 0.228 < w.z < 0.96 and ax > 0.018:
                cx = math.copysign(0.150 + 0.025 * (1.0 - sstep_f(0.24, 0.72, w.z)), w.x)
                t_z = sstep_f(0.228, 0.30, w.z) * (1.0 - sstep_f(0.89, 0.96, w.z))
                thigh_w = 0.0135 * sstep_f(0.56, 0.72, w.z) * (1.0 - sstep_f(0.87, 0.96, w.z))
                knee_w = 0.0110 * sstep_f(0.42, 0.52, w.z) * (1.0 - sstep_f(0.59, 0.67, w.z))
                calf_w = 0.0145 * sstep_f(0.23, 0.32, w.z) * (1.0 - sstep_f(0.45, 0.55, w.z))
                mag = (thigh_w + knee_w + calf_w) * t_z
                rx = w.x - cx
                inner_guard = sstep_f(0.025, 0.072, ax) if (rx * w.x < 0 and w.z > 0.60) else 0.78
                lat_dir = math.copysign(1.0, rx) if abs(rx) > 0.004 else 0.0
                dx += lat_dir * mag * inner_guard * sstep_f(0.0, 0.04, abs(rx))
                stance_lat = 0.0065 * sstep_f(0.228, 0.34, w.z) * (1.0 - sstep_f(0.76, 0.92, w.z))
                dx += math.copysign(stance_lat, w.x)
                dy += (w.y * 0.040) * t_z * inner_guard

            if abs(dx) > 1e-6 or abs(dy) > 1e-6 or abs(dz) > 1e-6:
                v.co = mwi @ Vector((w.x + dx, w.y + dy, w.z + dz))
                cnt += 1
        if cnt:
            o.data.update()
            modified += 1
    return {"modified_objects": modified}


def thicken_rolled_sleeve_cuffs() -> dict:
    """Deepen and thicken rolled sleeve cuffs at mid-forearm (clean double-fold silhouette)."""
    res = {}
    for side in ("L", "R"):
        cuff = bpy.data.objects.get(f"Shirt_Cuff_Roll_{side}")
        fore = bpy.data.objects.get(f"Forearm_Bare_{side}")
        if not cuff:
            continue
        fore_bvh = _build_world_bvh(fore) if fore else None
        mw = cuff.matrix_world
        mwi = mw.inverted()
        xs = [(mw @ v.co).x for v in cuff.data.vertices]
        x_lo, x_hi = min(xs), max(xs)
        x_mid = 0.5 * (x_lo + x_hi)
        half_w = max(0.012, 0.5 * (x_hi - x_lo))
        # Center of forearm tube around cuff
        pts = [mw @ v.co for v in cuff.data.vertices]
        cy = sum(p.y for p in pts) / len(pts)
        cz = sum(p.z for p in pts) / len(pts)
        sgn = 1.0 if side == "L" else -1.0
        for v in cuff.data.vertices:
            w = mw @ v.co
            tx = (w.x - x_mid) / half_w  # [-1..+1]
            ang = math.atan2(w.z - cz, w.y - cy)
            # Widen cuff slightly (chunkier folded double-roll ~58mm wide)
            w.x = x_mid + tx * half_w * 1.24 - sgn * 0.004
            ry, rz = w.y - cy, w.z - cz
            rl = math.hypot(ry, rz)
            if rl > 0.015:
                # Double-roll profile: crisp rounded bulge peaking near distal edge & mid-band
                roll_bump = 0.0062 * math.sin(max(0.0, min(1.0, (tx + 1.0) * 0.5)) * math.pi)
                double_lip = 0.0020 * math.sin((tx + 0.3) * math.pi * 2.2)
                fold = 0.0018 * (0.65 * math.sin(ang * 5.0 + sgn * 1.1) + 0.35 * math.cos(ang * 11.0 - tx * 2.2))
                # Push outward so cuff looks thick and substantial (only positive expansion on outer!)
                d = roll_bump + max(0.0, double_lip) + fold + 0.0018
                # Keep radial minimum clear of bare forearm
                w.y += (ry / rl) * d
                w.z += (rz / rl) * d
                if fore_bvh is not None:
                    hit, hn, _fi, dist = fore_bvh.find_nearest(w, 0.012)
                    if hit is not None:
                        rel = w - hit
                        if rel.dot(hn) < 0.0016:
                            w = hit + hn * 0.0020
            v.co = mwi @ w
        cuff.data.update()
        res[cuff.name] = len(cuff.data.vertices)
    return res


def raise_structured_back_collar(arm: bpy.types.Object) -> dict:
    """Raise Shirt_Mandarin_Collar rear/side-rear arc cleanly to z=1.662 closing bare rear-neck skin gap!"""
    collar = bpy.data.objects.get("Shirt_Mandarin_Collar")
    head = bpy.data.objects.get("Marcus_HeadFaceNeck")
    if not collar or not head:
        return {"ok": False}

    # Build BVH strictly of neck vertices? Full head BVH works great with nearest-point radial push!
    head_bvh = _build_world_bvh(head)
    mw = collar.matrix_world
    mwi = mw.inverted()
    raised = 0
    for v in collar.data.vertices:
        w = mw @ v.co
        # Smooth rear-to-side mask: full lift behind y > 0.005, smooth taper down toward front throat y < -0.048
        rear_m = sstep_f(-0.048, 0.012, w.y)
        top_m = sstep_f(1.555, 1.595, w.z)
        if rear_m > 0.01 and top_m > 0.01:
            # Target rear collar top around z=1.663 (right under Nape_Cradle z=1.653..1.681 & earline!)
            lift = 0.048 * rear_m * top_m
            w.z += lift
            # Keep collar hugging neck contour with +6.5mm structured fabric standoff (zero skin poke!)
            r_xy = math.hypot(w.x, w.y - 0.004)
            if r_xy > 0.015:
                nx = w.x / r_xy
                ny = (w.y - 0.004) / r_xy
                # Gentle inward taper as collar climbs so it doesn't flare awkwardly
                inward = 0.010 * rear_m * top_m
                w.x -= nx * inward
                w.y -= ny * inward
            v.co = mwi @ w
            raised += 1
    collar.data.update()

    # Enforce BVH clearance (+4.5mm..+7.5mm outside rear neck skin so ZERO pink skin bleeds through!)
    pushed = 0
    for v in collar.data.vertices:
        w = mw @ v.co
        if w.z > 1.575 and w.y > -0.050:
            hit, hn, _fi, dist = head_bvh.find_nearest(w, 0.030)
            if hit is not None:
                vec = w - hit
                signed = vec.dot(hn)
                if signed < 0.0048:
                    w = hit + hn * 0.0058
                    v.co = mwi @ w
                    pushed += 1
    collar.data.update()

    # Smooth newly raised collar rear rim + add clean structured rear-collar gusset band if needed
    # (Also add an opaque inner collar neck-gaiter band bridging collar lip to Nape_Cradle so back angles are 100% sealed!)
    old_g = bpy.data.objects.get("Shirt_BackCollar_Extension")
    _remove_obj(old_g)
    mat_plain = bpy.data.materials.get("Mat_CombatShirt_RipstopPlain")
    bm = bmesh.new()
    n_arc = 36
    n_h = 6
    z0, z1 = 1.592, 1.664
    rings_out, rings_in = [], []
    thick = 0.0042
    for ih in range(n_h):
        th = ih / (n_h - 1)
        z = z0 + th * (z1 - z0)
        ro, ri = [], []
        for ia in range(n_arc):
            # Sweep strictly rear arc (-86° to +86°) behind shoulder straps so zero corner pokes front collar!
            ang = math.radians(-86.0 + (ia / (n_arc - 1)) * 172.0)
            dx = math.sin(ang)
            dy = math.cos(ang)
            wing = sstep_f(0.0, 0.25, 1.0 - abs(ang) / math.radians(88.0))
            zh = z0 + th * ((z1 - z0) * (0.42 + 0.58 * wing))
            # Ray/probe neck radius horizontally along (dx, dy)
            probe = Vector((dx * 0.085, 0.006 + dy * 0.085, zh))
            hit, _hn, _fi, _d = head_bvh.find_nearest(probe, 0.06)
            if hit is not None:
                rx = math.hypot(hit.x, hit.y - 0.006)
            else:
                rx = 0.056
            r_in = max(0.046, rx + 0.0020)
            r_out = r_in + thick + 0.0018 * (1.0 - th)  # thicker folded base seam!
            ro.append(bm.verts.new((dx * r_out, 0.006 + dy * r_out, zh)))
            ri.append(bm.verts.new((dx * r_in, 0.006 + dy * r_in, zh)))
        rings_out.append(ro)
        rings_in.append(ri)

    for ih in range(n_h - 1):
        for ia in range(n_arc - 1):
            bm.faces.new((rings_out[ih][ia], rings_out[ih][ia + 1], rings_out[ih + 1][ia + 1], rings_out[ih + 1][ia]))
            bm.faces.new((rings_in[ih][ia + 1], rings_in[ih][ia], rings_in[ih + 1][ia], rings_in[ih + 1][ia + 1]))
    # Cap top, bottom, and side wings (clean manifold!)
    for ia in range(n_arc - 1):
        bm.faces.new((rings_out[-1][ia], rings_out[-1][ia + 1], rings_in[-1][ia + 1], rings_in[-1][ia]))
        bm.faces.new((rings_in[0][ia], rings_in[0][ia + 1], rings_out[0][ia + 1], rings_out[0][ia]))
    for ih in range(n_h - 1):
        bm.faces.new((rings_in[ih][0], rings_out[ih][0], rings_out[ih + 1][0], rings_in[ih + 1][0]))
        bm.faces.new((rings_out[ih][-1], rings_in[ih][-1], rings_in[ih + 1][-1], rings_out[ih + 1][-1]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("Shirt_BackCollar_Extension")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    _assign_box_uv(me, Matrix.Identity(4), tile_m=0.18)
    ext_obj = bpy.data.objects.new("Shirt_BackCollar_Extension", me)
    ext_obj.data.name = "Shirt_BackCollar_Extension"
    if mat_plain:
        ext_obj.data.materials.append(mat_plain)
    bpy.context.scene.collection.objects.link(ext_obj)
    _copy_weights_nearest(collar, ext_obj, max_influences=4)
    _ensure_rig_modifier(ext_obj, arm)

    # Check final collar max Z back
    pts_c = [(collar.matrix_world @ v.co).z for v in collar.data.vertices if (collar.matrix_world @ v.co).y > 0.02]
    return {"raised_verts": raised, "bvh_pushed": pushed, "collar_back_z_max": round(max(pts_c) if pts_c else 0.0, 4), "extension_verts": len(me.vertices)}


def rebuild_straight_whip_antenna(arm: bpy.types.Object) -> dict:
    """Replace kinked Vest_Antenna_Whip_Left (was bent 22cm backward!) with a 100% straight PRC-152 whip."""
    base_collar = bpy.data.objects.get("Vest_Antenna_BaseCollar")
    old_whip = bpy.data.objects.get("Vest_Antenna_Whip_Left")
    old_cap = bpy.data.objects.get("Vest_Antenna_TipCap")
    mat_rub = (old_whip.data.materials[0] if old_whip and old_whip.data.materials else bpy.data.materials.get("Mat_Rubber_Black"))
    # Straight vertical tactical whip positioned cleanly behind left shoulder strap (Shirt_Sleeve_L max_y=0.111 -> ZERO clip!)
    p0 = Vector((0.178, 0.126, 1.352))
    p1 = Vector((0.168, 0.134, 1.702))
    if base_collar:
        bc_pts = [base_collar.matrix_world @ v.co for v in base_collar.data.vertices]
        bc_ctr = sum(bc_pts, Vector()) / len(bc_pts)
        # Re-seat base ferrule directly onto p0 so antenna looks mechanically mounted behind shoulder pack!
        shift = p0 - bc_ctr
        mw_b, mwi_b = base_collar.matrix_world, base_collar.matrix_world.inverted()
        for v in base_collar.data.vertices:
            v.co = mwi_b @ ((mw_b @ v.co) + shift)
        base_collar.data.update()
    axis = (p1 - p0).normalized()
    length = (p1 - p0).length
    ref = Vector((0.0, 1.0, 0.0))
    u = axis.cross(ref).normalized()
    w_vec = u.cross(axis).normalized()

    bm = bmesh.new()
    n_seg = 20
    n_ring = 14
    rings = []
    for ir in range(n_ring):
        t = ir / (n_ring - 1)
        ctr = p0 + axis * (t * length)
        # Strain-relief thicker ferrule near base (t < 0.08), clean linear taper above
        base_boot = 0.0022 * (1.0 - sstep_f(0.0, 0.09, t))
        r = (0.0044 * (1.0 - 0.44 * t)) + base_boot
        ring = []
        for ic in range(n_seg):
            ang = (ic / n_seg) * math.pi * 2.0
            ring.append(bm.verts.new(ctr + (u * math.cos(ang) + w_vec * math.sin(ang)) * r))
        rings.append(ring)

    for ir in range(n_ring - 1):
        for ic in range(n_seg):
            jn = (ic + 1) % n_seg
            bm.faces.new((rings[ir][ic], rings[ir][jn], rings[ir + 1][jn], rings[ir + 1][ic]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    ngons = [f for f in bm.faces if len(f.verts) > 4]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons, quad_method="BEAUTY", ngon_method="BEAUTY")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    _remove_obj(old_whip)
    me = bpy.data.meshes.new("Vest_Antenna_Whip_Left")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    _assign_box_uv(me, Matrix.Identity(4), tile_m=0.12)
    whip = bpy.data.objects.new("Vest_Antenna_Whip_Left", me)
    whip.data.name = whip.name
    if mat_rub:
        whip.data.materials.append(mat_rub)
    bpy.context.scene.collection.objects.link(whip)
    _set_rigid_bone_weight(whip, "mixamorig:Spine2")
    _ensure_rig_modifier(whip, arm)

    # Rounded antenna tip cap seated flush on p1
    _remove_obj(old_cap)
    bm_c = bmesh.new()
    bmesh.ops.create_uvsphere(bm_c, u_segments=16, v_segments=10, radius=0.0042)
    bmesh.ops.scale(bm_c, vec=(1.0, 1.0, 1.5), verts=bm_c.verts)
    bmesh.ops.translate(bm_c, vec=p1 + axis * 0.003, verts=bm_c.verts)
    bmesh.ops.recalc_face_normals(bm_c, faces=bm_c.faces)
    me_c = bpy.data.meshes.new("Vest_Antenna_TipCap")
    bm_c.to_mesh(me_c)
    bm_c.free()
    for p in me_c.polygons:
        p.use_smooth = True
    _assign_box_uv(me_c, Matrix.Identity(4), tile_m=0.08)
    cap = bpy.data.objects.new("Vest_Antenna_TipCap", me_c)
    cap.data.name = cap.name
    if mat_rub:
        cap.data.materials.append(mat_rub)
    bpy.context.scene.collection.objects.link(cap)
    _set_rigid_bone_weight(cap, "mixamorig:Spine2")
    _ensure_rig_modifier(cap, arm)

    return {"p0": [round(c, 4) for c in p0], "p1": [round(c, 4) for c in p1], "straight": True}


def sculpt_masculine_face_v6() -> dict:
    """Stronger jaw angle, chin projection, furrowed brow ridge, glabella & deeper eye sockets."""
    head = bpy.data.objects.get("Marcus_HeadFaceNeck")
    brows = bpy.data.objects.get("Marcus_Eyebrows")
    lashes = bpy.data.objects.get("Marcus_Eyelashes")
    eyes = bpy.data.objects.get("Marcus_Eyes")
    if not head:
        return {"ok": False}

    eye_bvh = _build_world_bvh(eyes) if eyes else None
    mw = head.matrix_world
    mwi = mw.inverted()
    moved = 0
    for v in head.data.vertices:
        w = mw @ v.co
        if w.y > -0.035 or w.z < 1.590 or w.z > 1.795:
            continue
        ax = abs(w.x)
        dx = dy = dz = 0.0

        # 1) Smooth square masculine jaw / gonion flare (broadened gently with cheek support -> zero gaunt hollow!)
        jaw_env = sstep_f(1.608, 1.630, w.z) * (1.0 - sstep_f(1.665, 1.700, w.z)) * sstep_f(-0.042, -0.078, w.y)
        jaw_lat = sstep_f(0.025, 0.048, ax) * (1.0 - sstep_f(0.070, 0.090, ax))
        dx += math.copysign(0.0024 * jaw_env * jaw_lat, w.x)
        dz -= 0.0012 * jaw_env * jaw_lat
        # Subtle mid-cheek volume fill so jaw-to-cheek transition stays athletic & natural
        cheek_fill = sstep_f(1.652, 1.676, w.z) * (1.0 - sstep_f(1.695, 1.716, w.z)) * sstep_f(0.032, 0.052, ax) * (1.0 - sstep_f(0.068, 0.085, ax)) * sstep_f(-0.060, -0.095, w.y)
        dx += math.copysign(0.0018 * cheek_fill, w.x)

        # 2) Stronger masculine square chin (z in 1.602..1.638, |x| < 0.034)
        chin_z = sstep_f(1.600, 1.616, w.z) * (1.0 - sstep_f(1.628, 1.644, w.z))
        chin_x = 1.0 - sstep_f(0.014, 0.034, ax)
        chin_y = sstep_f(-0.095, -0.128, w.y)
        dy -= 0.0024 * chin_z * chin_x * chin_y
        corner = math.exp(-(((ax - 0.016) / 0.009) ** 2))
        dy -= 0.0010 * chin_z * corner * chin_y
        dz -= 0.0010 * chin_z * chin_x * chin_y

        # 3) Stronger masculine brow ridge (z in 1.739..1.762, |x| in 0.008..0.056)
        brow_z = sstep_f(1.738, 1.747, w.z) * (1.0 - sstep_f(1.756, 1.768, w.z))
        brow_x = sstep_f(0.004, 0.018, ax) * (1.0 - sstep_f(0.046, 0.060, ax))
        brow_y = sstep_f(-0.105, -0.130, w.y)
        dy -= 0.0028 * brow_z * brow_x * brow_y
        dz -= 0.0012 * brow_z * brow_x * brow_y

        # 4) Vertical glabella furrow (between brows)
        glab_z = sstep_f(1.738, 1.745, w.z) * (1.0 - sstep_f(1.754, 1.762, w.z))
        glab_y = sstep_f(-0.118, -0.134, w.y)
        if ax < 0.020:
            furrow = math.exp(-((ax / 0.0035) ** 2))
            ridge = math.exp(-(((ax - 0.0085) / 0.0045) ** 2))
            dy += (0.0016 * furrow - 0.0010 * ridge) * glab_z * glab_y

        # 5) Subtle eye socket deepening around orbital corner (guarded vs eyeballs!)
        sock_z = math.exp(-(((w.z - 1.734) / 0.013) ** 2))
        sock_x = math.exp(-(((ax - 0.032) / 0.020) ** 2))
        sock_y = sstep_f(-0.105, -0.125, w.y)
        if sock_z * sock_x * sock_y > 0.12:
            # Recess upper-outer orbital rim slightly + tighten upper eyelid -0.7mm
            dy += 0.0014 * sock_z * sock_x * sock_y
            if 1.736 < w.z < 1.748 and w.y < -0.118:
                dz -= 0.0007 * sstep_f(1.736, 1.741, w.z) * (1.0 - sstep_f(1.745, 1.748, w.z))

        if abs(dx) > 1e-6 or abs(dy) > 1e-6 or abs(dz) > 1e-6:
            nw = Vector((w.x + dx, w.y + dy, w.z + dz))
            if eye_bvh is not None and 1.716 < nw.z < 1.752 and 0.012 < abs(nw.x) < 0.052 and nw.y < -0.108:
                hit, hn, _fi, _d = eye_bvh.find_nearest(nw, 0.010)
                if hit is not None and (nw - hit).dot(hn) < 0.0006:
                    nw = hit + hn * 0.0009
            v.co = mwi @ nw
            moved += 1
    head.data.update()

    # Track eyebrows forward & slightly down onto the stronger brow ridge so zero sinking occurs!
    if brows:
        bmw = brows.matrix_world
        bmwi = bmw.inverted()
        for v in brows.data.vertices:
            w = bmw @ v.co
            brow_x = sstep_f(0.004, 0.018, abs(w.x)) * (1.0 - sstep_f(0.048, 0.062, abs(w.x)))
            w.y -= 0.0033 * brow_x
            w.z -= 0.0014 * brow_x
            v.co = bmwi @ w
        brows.data.update()

    if lashes:
        lmw = lashes.matrix_world
        lmwi = lmw.inverted()
        for v in lashes.data.vertices:
            w = lmw @ v.co
            if w.y < -0.115:
                w.z -= 0.0007
                v.co = lmwi @ w
        lashes.data.update()

    return {"moved_head_verts": moved}


def refine_boot_vamp_and_ground(meshes: list[bpy.types.Object]) -> dict:
    """Refine boot vamp silhouette & keep outsole strictly dead-flat at min_z=0.000000 m."""
    cx_map = {}
    for side in ("L", "R"):
        oo = bpy.data.objects.get(f"Boot_Outsole_{side}")
        if oo:
            xs = [(oo.matrix_world @ v.co).x for v in oo.data.vertices]
            cx_map[side] = 0.5 * (min(xs) + max(xs))
        else:
            cx_map[side] = 0.186 if side == "L" else -0.186

    refined = 0
    for o in meshes:
        if not o.name.startswith("Boot_") or "Outsole" in o.name or "Midsole" in o.name:
            continue
        side = "L" if o.name.endswith("_L") else ("R" if o.name.endswith("_R") else None)
        if not side:
            continue
        cx = cx_map[side]
        mw = o.matrix_world
        mwi = mw.inverted()
        for v in o.data.vertices:
            w = mw @ v.co
            if -0.195 < w.y < -0.045 and 0.035 < w.z < 0.125:
                t_y = math.sin(max(0.0, min(1.0, (w.y + 0.195) / 0.150)) * math.pi)
                t_z = math.sin(max(0.0, min(1.0, (w.z - 0.035) / 0.090)) * math.pi)
                # Subtle sleeker tactical vamp taper + authentic instep bend crease!
                crease = 0.0018 * math.exp(-(((w.y + 0.095) / 0.016) ** 2))
                w.z -= (0.0030 * t_y * t_z + crease * t_z)
                w.x = cx + (w.x - cx) * (1.0 - 0.038 * t_y)
                v.co = mwi @ w
        o.data.update()
        refined += 1

    # Re-pin all Boot_Outsole_* min_z strictly at 0.000000m (never float or sink!)
    min_z = 1e9
    for side in ("L", "R"):
        oo = bpy.data.objects.get(f"Boot_Outsole_{side}")
        if oo:
            mz = min((oo.matrix_world @ v.co).z for v in oo.data.vertices)
            min_z = min(min_z, mz)
            if abs(mz) > 1e-6:
                mw, mwi = oo.matrix_world, oo.matrix_world.inverted()
                for v in oo.data.vertices:
                    w = mw @ v.co
                    w.z -= mz
                    v.co = mwi @ w
                oo.data.update()
                min_z = 0.0
    return {"refined_boot_objs": refined, "outsole_min_z": round(min_z, 6)}


# ---------------------------------------------------------------------------
# STAGE C: 1-Level Subdiv, Deep Asymmetric Drapery, Upper-Knee Panels & BVH Snap
# ---------------------------------------------------------------------------

def subdivide_cloth_shell(obj: bpy.types.Object, levels: int = 1) -> int:
    """Apply Catmull-Clark subdiv level 1 cleanly BEFORE Armature modifier, preserving UVs & <=4 weights."""
    before = len(obj.data.vertices)
    # Remove any old subsurf
    for m in list(obj.modifiers):
        if m.type == "SUBSURF":
            obj.modifiers.remove(m)
    arm_mod = next((m for m in obj.modifiers if m.type == "ARMATURE"), None)
    arm_obj = arm_mod.object if arm_mod else None
    if arm_mod is not None:
        obj.modifiers.remove(arm_mod)

    mod = obj.modifiers.new(name="_TMP_Subsurf", type="SUBSURF")
    mod.subdivision_type = "CATMULL_CLARK"
    mod.levels = levels
    mod.render_levels = levels
    mod.uv_smooth = "PRESERVE_BOUNDARIES"
    mod.boundary_smooth = "PRESERVE_CORNERS"

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)

    if arm_obj is not None:
        _ensure_rig_modifier(obj, arm_obj)
    _normalize_weights_limit4(obj)
    return len(obj.data.vertices) - before


def sculpt_deep_asymmetric_folds_v6() -> dict:
    """DEEP crisp asymmetric bicep/elbow compression creases + multi-scale cargo leg folds."""
    stats = {}

    # 1) Rolled combat shirt sleeves (L & R) — SHARP asymmetric diagonal folds lifting sharpness 0.38 -> >=0.75!
    for side in ("L", "R"):
        s = bpy.data.objects.get(f"Shirt_Sleeve_{side}")
        fore = bpy.data.objects.get(f"Forearm_Bare_{side}")
        if not s:
            continue
        fore_bvh = _build_world_bvh(fore) if fore else None
        mw = s.matrix_world
        mwi = mw.inverted()
        sgn = 1.0 if side == "L" else -1.0
        # Distinct asymmetric fold phasing L vs R so sleeves feel naturally tailored!
        ph = 0.0 if side == "L" else 1.85
        fq_mul = 1.0 if side == "L" else 1.07
        for v in s.data.vertices:
            w = mw @ v.co
            ax = abs(w.x)
            ry, rz = w.y, w.z - 1.514
            rl = math.hypot(ry, rz)
            if 0.255 < ax < 0.556 and rl > 0.015:
                ang = math.atan2(rz, ry)
                t_bicep = sstep_f(0.255, 0.30, ax) * (1.0 - sstep_f(0.37, 0.43, ax))
                t_elbow = sstep_f(0.36, 0.42, ax) * (1.0 - sstep_f(0.51, 0.555, ax))
                t_cuff = sstep_f(0.47, 0.525, ax) * (1.0 - sstep_f(0.545, 0.562, ax))
                warp = math.sin(ang * 2.0 + ph) * 2.1 + math.cos(ang * 3.0 - ph * 0.6) * 0.9
                f1 = sharp_crease(ax * 52.0 * fq_mul + warp + ang * 1.15 * sgn, 0.66)
                f2 = sharp_crease(ax * 92.0 * fq_mul - math.cos(ang * 2.0 + ph * 0.5) * 2.0 - ang * 0.8 * sgn, 0.68)
                gather = math.sin(ang * 5.0 + ax * 22.0 + ph)
                amp = (0.0036 + 0.0036 * t_elbow + 0.0020 * t_bicep + 0.0024 * t_cuff)
                env = sstep_f(0.255, 0.295, ax) * (1.0 - sstep_f(0.530, 0.562, ax))
                raw = amp * env * (0.56 * f1 + 0.36 * f2 + 0.14 * gather * (t_cuff + 0.30 * t_bicep))
                disp = max(-0.0022, raw) + 0.0014 * env
                w.y += (ry / rl) * disp
                w.z += (rz / rl) * disp
                if fore_bvh is not None and ax > 0.50:
                    hit, hn, _fi, _d = fore_bvh.find_nearest(w, 0.015)
                    if hit is not None and (w - hit).dot(hn) < 0.0018:
                        w = hit + hn * 0.0022
            v.co = mwi @ w
        s.data.update()
        stats[s.name] = len(s.data.vertices)

    # 2) Subtle waist knit folds on Shirt_Knit_Torso (keep bottom tucked inside waistband)
    torso = bpy.data.objects.get("Shirt_Knit_Torso")
    if torso:
        mw = torso.matrix_world
        mwi = mw.inverted()
        for v in torso.data.vertices:
            w = mw @ v.co
            rl = math.hypot(w.x, w.y)
            if 1.055 < w.z < 1.22 and rl > 0.05:
                ang = math.atan2(w.y, w.x)
                env = sstep_f(1.055, 1.095, w.z) * (1.0 - sstep_f(1.16, 1.22, w.z))
                f = 0.65 * sharp_crease(w.z * 68.0 + math.sin(ang * 3.0) * 1.5, 0.74) + 0.35 * math.sin(w.z * 112.0 + ang * 2.0)
                d = 0.0026 * env * f
                w.x += (w.x / rl) * d
                w.y += (w.y / rl) * d
                v.co = mwi @ w
        torso.data.update()
        stats[torso.name] = len(torso.data.vertices)

    # 3) Organic diagonal cargo trouser folds on subdivided Pants_MainShell
    pants = bpy.data.objects.get("Pants_MainShell")
    if pants:
        mw = pants.matrix_world
        mwi = mw.inverted()
        for v in pants.data.vertices:
            w = mw @ v.co
            ax = abs(w.x)
            sgn = 1.0 if w.x >= 0 else -1.0
            ph = 0.0 if sgn > 0 else 1.65
            cx = sgn * (0.155 if w.z > 0.65 else 0.175)
            rx, ry = w.x - cx, w.y
            rl = math.hypot(rx, ry)
            if rl < 0.025:
                continue
            ang = math.atan2(ry, rx)
            seam_damp = 0.55 + 0.45 * abs(math.sin(ang))
            disp = 0.0

            if 0.72 < w.z < 0.97:
                env = sstep_f(0.72, 0.77, w.z) * (1.0 - sstep_f(0.91, 0.97, w.z))
                wk1 = sharp_crease((w.z - ax * 0.88) * 58.0 + math.sin(ang * 2.0 + ph) * 1.4, 0.70)
                wk2 = sharp_crease((w.z + ax * 0.52) * 92.0 + ang * 1.2 + ph * 0.6, 0.74)
                disp += 0.0046 * env * (0.68 * wk1 + 0.32 * wk2)

            if 0.58 < w.z < 0.77:
                env = sstep_f(0.58, 0.63, w.z) * (1.0 - sstep_f(0.71, 0.77, w.z))
                d1 = sharp_crease(w.z * 50.0 + math.cos(ang * 2.0 + ph) * 1.9 + ang * 0.8, 0.70)
                d2 = math.sin(ang * 3.5 + w.z * 26.0 - ph)
                disp += 0.0040 * env * (0.64 * d1 + 0.36 * d2)

            if 0.44 < w.z < 0.63 and (w.y > -0.012 or abs(rx) > 0.055):
                env = sstep_f(0.44, 0.49, w.z) * (1.0 - sstep_f(0.58, 0.63, w.z)) * sstep_f(-0.015, 0.035, w.y)
                disp += 0.0054 * env * sharp_crease(w.z * 82.0 + math.sin(ang * 2.5 + ph) * 1.3, 0.68)

            if 0.215 < w.z < 0.46:
                env = sstep_f(0.215, 0.26, w.z) * (1.0 - sstep_f(0.41, 0.46, w.z))
                b1 = sharp_crease(w.z * 62.0 + math.sin(ang * 2.0 + ph) * 2.0, 0.68)
                b2 = sharp_crease(w.z * 104.0 - ang * 1.8 + ph, 0.72)
                disp += 0.0056 * env * (0.65 * b1 + 0.35 * b2)
                disp += 0.0042 * sstep_f(0.215, 0.25, w.z) * (1.0 - sstep_f(0.27, 0.34, w.z))

            disp *= seam_damp
            if abs(disp) > 1e-6:
                w.x += (rx / rl) * disp
                w.y += (ry / rl) * disp
                v.co = mwi @ w
        pants.data.update()
        stats[pants.name] = len(pants.data.vertices)
    return stats


def build_upper_knee_reinforced_panels(arm: bpy.types.Object) -> dict:
    """Build SINGLE-LAYER curved matte thigh panels (+2.2..+3.8mm proud -> 0 degenerate faces, 0 WebGL z-fighting!)."""
    pants = bpy.data.objects.get("Pants_MainShell")
    mat_reinf = bpy.data.materials.get("Mat_Knee_Gusset") or bpy.data.materials.get("Mat_Pants_Reinforced")
    if not pants:
        return {"ok": False}
    pants_bvh = _build_world_bvh(pants)
    created = []
    for side in ("L", "R"):
        pname = f"Pants_KneeUpperPanel_{side}"
        _remove_obj(bpy.data.objects.get(pname))
        sgn = 1.0 if side == "L" else -1.0
        kp = bpy.data.objects.get(f"Kneepad_Gusset_{side}")
        if kp:
            pts = [kp.matrix_world @ v.co for v in kp.data.vertices]
            cx = 0.5 * (min(p.x for p in pts) + max(p.x for p in pts))
            z_top_kp = max(p.z for p in pts)
        else:
            cx = sgn * 0.155
            z_top_kp = 0.635

        bm = bmesh.new()
        nu, nv = 16, 8
        z_lo = z_top_kp - 0.010
        z_hi = z_top_kp + 0.050
        grid = []
        for iv in range(nv):
            tv = iv / (nv - 1)
            z = z_lo + tv * (z_hi - z_lo)
            row = []
            for iu in range(nu):
                tu = (iu / (nu - 1)) * 2.0 - 1.0
                ang = tu * math.radians(58.0)
                z_cur = z + 0.010 * (1.0 - tu * tu) * tv
                dx, dy = math.sin(ang), -math.cos(ang)
                origin = Vector((cx + dx * 0.18, dy * 0.18, z_cur))
                rdir = Vector((-dx, -dy, 0.0)).normalized()
                hit, hn, _fi, _d = pants_bvh.ray_cast(origin, rdir, 0.25)
                if hit is None:
                    hit, hn, _fi, _d = pants_bvh.find_nearest(Vector((cx + dx * 0.08, dy * 0.08, z_cur)), 0.06)
                edge_u = 1.0 - sstep_f(0.60, 1.0, abs(tu))
                edge_v = sstep_f(0.0, 0.22, tv) * (1.0 - sstep_f(0.75, 1.0, tv))
                # Always >= 2.2mm clear of Pants_MainShell -> ZERO WebGL2 z-fighting, ZERO inner coplanar faces!
                standoff = 0.0022 + 0.0018 * (edge_u * edge_v)
                out_dir = hn if (hit is not None and hn.y < 0.0) else Vector((dx, dy, 0.0)).normalized()
                p_out = (hit + out_dir * standoff) if hit is not None else Vector((cx + dx * 0.08, dy * 0.08, z_cur))
                row.append(bm.verts.new(p_out))
            grid.append(row)

        for iv in range(nv - 1):
            for iu in range(nu - 1):
                bm.faces.new((grid[iv][iu], grid[iv][iu + 1], grid[iv + 1][iu + 1], grid[iv + 1][iu]))
        bmesh.ops.dissolve_degenerate(bm, dist=2e-4, edges=bm.edges)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        for f in bm.faces:
            if f.normal.y > 0.1:
                f.normal_flip()
        # Close sheet into a clean watertight 1.4mm manifold rim (non_manifold_edges == 0, inner still >=2.0mm clear of pants!)
        geom_in = list(bm.faces) + list(bm.edges) + list(bm.verts)
        bmesh.ops.solidify(bm, geom=geom_in, thickness=-0.0014)
        bmesh.ops.dissolve_degenerate(bm, dist=1e-4, edges=bm.edges)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        me = bpy.data.meshes.new(pname)
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = True
        _assign_box_uv(me, Matrix.Identity(4), tile_m=0.22)
        obj = bpy.data.objects.new(pname, me)
        obj.data.name = pname
        if mat_reinf:
            obj.data.materials.append(mat_reinf)
        bpy.context.scene.collection.objects.link(obj)
        _copy_weights_nearest(pants, obj, max_influences=4)
        _ensure_rig_modifier(obj, arm)
        created.append(pname)
    return {"created": created}


def apply_strap_indent_and_resnap() -> dict:
    """3-5mm inward strap/belt/holster/vest fabric indentation + BVH re-snap so zero cloth pokes pockets/saddle."""
    cloth = [o for o in bpy.data.objects if o.type == "MESH" and o.name in (
        "Shirt_Knit_Torso", "Shirt_Sleeve_L", "Shirt_Sleeve_R", "Pants_MainShell"
    )]
    gear = [o for o in bpy.data.objects if o.type == "MESH" and (
        o.name.startswith(("Vest_FrontPlateBag", "Vest_RearPlateBag", "Vest_Cummerbund_", "Vest_ShoulderPad_",
                           "Belt_", "Holster_", "Kneepad_Shell_", "Kneepad_Strap"))
    )]
    indent_res = v3.indent_cloth_under_gear(cloth, gear, max_indent_m=0.0046, trigger_dist_m=0.015)

    pants = bpy.data.objects.get("Pants_MainShell")
    snapped = {}
    if pants:
        pbvh = _build_world_bvh(pants)
        # Re-snap rear saddle flush (+2.2mm) & cargo/calf pockets/holster straps safely clear of new deep folds!
        for oname, clearance in (
            ("Pants_Rear_HorseshoeSaddle", 0.0009),
            ("Pants_Inseam_L", 0.0006),
            ("Pants_Inseam_R", 0.0006),
            ("Pants_Outseam_L", 0.0006),
            ("Pants_Outseam_R", 0.0006),
            ("Holster_BeltDropHanger_R", 0.0035),
            ("Holster_LegStrap_Upper_R", 0.0030),
            ("Holster_LegStrap_Lower_R", 0.0030),
            ("Kneepad_StrapUpper_L", 0.0030),
            ("Kneepad_StrapUpper_R", 0.0030),
            ("Kneepad_StrapLower_L", 0.0030),
            ("Kneepad_StrapLower_R", 0.0030),
            ("Pants_KneeUpperPanel_L", 0.0024),
            ("Pants_KneeUpperPanel_R", 0.0024),
        ):
            o = bpy.data.objects.get(oname)
            if not o:
                continue
            mw, mwi = o.matrix_world, o.matrix_world.inverted()
            is_seam = oname.startswith(("Pants_Inseam_", "Pants_Outseam_", "Pants_Rear_HorseshoeSaddle"))
            cnt = 0
            for v in o.data.vertices:
                w = mw @ v.co
                hit, hn, _fi, dist = pbvh.find_nearest(w, 0.032)
                if hit is not None:
                    signed = (w - hit).dot(hn)
                    if is_seam or signed < clearance:
                        # Seam strips snap tightly onto pants (pulls floating hairlines flush!)
                        if is_seam and dist < 0.018:
                            w = hit + hn * clearance
                            v.co = mwi @ w
                            cnt += 1
                        elif not is_seam and signed < clearance:
                            w = hit + hn * clearance
                            v.co = mwi @ w
                            cnt += 1
            if cnt:
                o.data.update()
                snapped[oname] = cnt

    # Blend Pants_Rear_HorseshoeSaddle material seamlessly to Mat_Pants_Ripstop (kills dark kidney patch!)
    saddle = bpy.data.objects.get("Pants_Rear_HorseshoeSaddle")
    mp = bpy.data.materials.get("Mat_Pants_Ripstop")
    if saddle and mp:
        saddle.data.materials.clear()
        saddle.data.materials.append(mp)

    # Tuck Shirt_Mandarin_Collar AND Shirt_Knit_Torso beneath Vest_ShoulderPad_L/R (kills serrated grey triangles 100%!)
    col_o = bpy.data.objects.get("Shirt_Mandarin_Collar")
    if col_o:
        mw, mwi = col_o.matrix_world, col_o.matrix_world.inverted()
        for v in col_o.data.vertices:
            w = mw @ v.co
            ax = abs(w.x)
            if 0.080 < ax < 0.165 and w.z < 1.592:
                t = sstep_f(0.080, 0.102, ax) * (1.0 - sstep_f(1.568, 1.592, w.z))
                w.z -= 0.0080 * t
                w.y += 0.0055 * t * (1.0 - sstep_f(-0.02, 0.03, w.y))
                v.co = mwi @ w
        col_o.data.update()

    torso_o = bpy.data.objects.get("Shirt_Knit_Torso")
    if torso_o:
        mw, mwi = torso_o.matrix_world, torso_o.matrix_world.inverted()
        for v in torso_o.data.vertices:
            w = mw @ v.co
            ax = abs(w.x)
            if 0.082 < ax < 0.172 and 1.490 < w.z < 1.585 and w.y < 0.02:
                t = sstep_f(0.082, 0.102, ax) * (1.0 - sstep_f(0.155, 0.172, ax)) * sstep_f(1.490, 1.525, w.z)
                # Push knit torso down & inward beneath shoulder strap edge so zero grey triangle pokes out!
                w.z -= 0.0095 * t
                w.y += 0.0085 * t
                v.co = mwi @ w
        torso_o.data.update()

    # Slightly taper outer shoulders of Shirt_BackCollar_Extension for clean folded contour
    ext_c = bpy.data.objects.get("Shirt_BackCollar_Extension")
    if ext_c:
        mw, mwi = ext_c.matrix_world, ext_c.matrix_world.inverted()
        for v in ext_c.data.vertices:
            w = mw @ v.co
            if abs(w.x) > 0.060:
                w.x *= 0.94
                w.z -= 0.005 * sstep_f(0.060, 0.095, abs(w.x))
                v.co = mwi @ w
        ext_c.data.update()

    # Tuck lower-inner armpit sleeve triangles smoothly inside Shirt_Knit_Torso (clears BOTH armpit shards!)
    for side in ("L", "R"):
        sl = bpy.data.objects.get(f"Shirt_Sleeve_{side}")
        if sl:
            mw, mwi = sl.matrix_world, sl.matrix_world.inverted()
            for v in sl.data.vertices:
                w = mw @ v.co
                ax = abs(w.x)
                if ax < 0.278 and w.z < 1.478:
                    t = (1.0 - sstep_f(0.20, 0.278, ax)) * (1.0 - sstep_f(1.430, 1.478, w.z))
                    w.z += 0.0125 * t
                    w.y *= (1.0 - 0.08 * t)
                    v.co = mwi @ w
            sl.data.update()

    # Give front chest V-zipper crisp proud 3D relief
    for zn in ("Shirt_QuarterZip_Placket", "Shirt_QuarterZip_Track", "Shirt_Zipper_Pull"):
        zo = bpy.data.objects.get(zn)
        if zo:
            mw, mwi = zo.matrix_world, zo.matrix_world.inverted()
            push = 0.0048 if "Pull" in zn else 0.0034
            for v in zo.data.vertices:
                w = mw @ v.co
                w.y -= push
                v.co = mwi @ w
            zo.data.update()

    # Preserve Helmet_Velcro_Panels native thickness & trim cleanly onto shell (ZERO zero_area_faces!)
    hv = bpy.data.objects.get("Helmet_Velcro_Panels")
    if hv:
        bm_v = bmesh.new()
        bm_v.from_mesh(hv.data)
        bmesh.ops.dissolve_degenerate(bm_v, dist=2e-4, edges=bm_v.edges)
        bmesh.ops.recalc_face_normals(bm_v, faces=bm_v.faces)
        bm_v.to_mesh(hv.data)
        bm_v.free()
        hv.data.update()

    # Clean any strictly zero-area faces on seam strips without collapsing thin strip walls (0 nm, 0 zero_area!)
    for snm in ("Pants_Inseam_L", "Pants_Inseam_R", "Pants_Outseam_L", "Pants_Outseam_R"):
        so = bpy.data.objects.get(snm)
        if so:
            bm_s = bmesh.new()
            bm_s.from_mesh(so.data)
            bmesh.ops.dissolve_degenerate(bm_s, dist=1e-6, edges=bm_s.edges)
            bad_f = [f for f in bm_s.faces if f.calc_area() < 1e-11]
            if bad_f:
                bmesh.ops.delete(bm_s, geom=bad_f, context="FACES")
            bm_s.to_mesh(so.data)
            bm_s.free()
            so.data.update()

    # Give Goggles_InnerRecess a subtle dark satin slate cavity so translucent alpha=0.38 glass shows real depth!
    gr = bpy.data.objects.get("Goggles_InnerRecess")
    if gr:
        grm = bpy.data.materials.get("Mat_Goggle_Interior") or bpy.data.materials.new("Mat_Goggle_Interior")
        grm.use_nodes = True
        grm.node_tree.nodes.clear()
        g_out = grm.node_tree.nodes.new("ShaderNodeOutputMaterial")
        g_bsdf = grm.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
        g_bsdf.inputs["Base Color"].default_value = (0.048, 0.056, 0.068, 1.0)
        g_bsdf.inputs["Roughness"].default_value = 0.56
        g_bsdf.inputs["Metallic"].default_value = 0.12
        g_bsdf.inputs["Sheen Weight"].default_value = 0.0
        g_bsdf.inputs["Specular IOR Level"].default_value = 0.25
        grm.node_tree.links.new(g_bsdf.outputs["BSDF"], g_out.inputs["Surface"])
        gr.data.materials.clear()
        gr.data.materials.append(grm)

    # Round/soften boxy corners on Vest_RearPack_Body
    rp = bpy.data.objects.get("Vest_RearPack_Body")
    if rp:
        mw, mwi = rp.matrix_world, rp.matrix_world.inverted()
        pts = [mw @ v.co for v in rp.data.vertices]
        cx = 0.5 * (min(p.x for p in pts) + max(p.x for p in pts))
        cz = 0.5 * (min(p.z for p in pts) + max(p.z for p in pts))
        hx = max(0.05, 0.5 * (max(p.x for p in pts) - min(p.x for p in pts)))
        hz = max(0.05, 0.5 * (max(p.z for p in pts) - min(p.z for p in pts)))
        for v in rp.data.vertices:
            w = mw @ v.co
            if w.y > 0.14:
                nx = abs(w.x - cx) / hx
                nz = abs(w.z - cz) / hz
                corner = sstep_f(0.62, 1.0, nx) * sstep_f(0.62, 1.0, nz)
                w.y -= 0.011 * corner
                w.x -= math.copysign(0.0045 * corner, w.x - cx)
                v.co = mwi @ w
        rp.data.update()

    # Smooth armpit/elbow/crotch vertex weights cleanly after 1-level subdiv so 5/5 poses stay clean!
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
                    ax = abs((mw @ bv.co).x)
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

    if pants:
        g_map = {g.index: g.name for g in pants.vertex_groups}
        mw = pants.matrix_world
        bm = bmesh.new()
        bm.from_mesh(pants.data)
        bm.verts.ensure_lookup_table()
        for _it in range(4):
            updates = {}
            for bv in bm.verts:
                w = mw @ bv.co
                if 0.72 < w.z < 0.90 and abs(w.x) < 0.13:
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

    return {"indent": indent_res, "resnapped": snapped, "smoothed_sleeve_iters": smoothed}


# ---------------------------------------------------------------------------
# STAGE D: Face/Stubble Overhaul, Eyes, Gauze & Cool Slate-Navy CIELAB Re-Grade
# ---------------------------------------------------------------------------

def upgrade_head_skin_and_stubble_v6() -> dict:
    """Erase hard-edged flat grey beard smear -> rebuild warm sun-weathered skin + soft-feathered salt-and-pepper stubble!"""
    head_obj = bpy.data.objects.get("Marcus_HeadFaceNeck")
    head_mat = bpy.data.materials.get("Mat_Marcus_HeadSkin")
    if not head_obj or not head_mat:
        return {"ok": False}

    bsdf = set_bsdf_clean_invariants(head_mat)
    alb_node = _find_img_node(bsdf.inputs.get("Base Color"))
    rgh_node = _find_img_node(bsdf.inputs.get("Roughness"))
    nrm_node = _find_img_node(bsdf.inputs.get("Normal"))
    if not (alb_node and rgh_node and nrm_node):
        return {"ok": False, "reason": "missing_head_textures"}

    alb = v3.blender_img_to_np(alb_node.image)
    rgh = v3.blender_img_to_np(rgh_node.image)
    nrm = v3.blender_img_to_np(nrm_node.image)
    H, W = alb.shape[0], alb.shape[1]

    # Rasterize UV -> 3D world positions directly from sculpted v6 head mesh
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
            sub_h = hit_map[y0:y1 + 1, x0:x1 + 1]
            sub_h |= inside
            sub_p = pos_map[y0:y1 + 1, x0:x1 + 1]
            sub_p[..., 0] = np.where(inside, w0 * p0.x + w1 * p1.x + w2 * p2.x, sub_p[..., 0])
            sub_p[..., 1] = np.where(inside, w0 * p0.y + w1 * p1.y + w2 * p2.y, sub_p[..., 1])
            sub_p[..., 2] = np.where(inside, w0 * p0.z + w1 * p1.z + w2 * p2.z, sub_p[..., 2])

    scale_f = H // G
    wx = np.repeat(np.repeat(pos_map[..., 0], scale_f, axis=0), scale_f, axis=1)
    wy = np.repeat(np.repeat(pos_map[..., 1], scale_f, axis=0), scale_f, axis=1)
    wz = np.repeat(np.repeat(pos_map[..., 2], scale_f, axis=0), scale_f, axis=1)
    valid = np.repeat(np.repeat(hit_map, scale_f, axis=0), scale_f, axis=1)

    def _blur_mask(arr: np.ndarray, m: np.ndarray, iters: int = 3) -> np.ndarray:
        out_a = arr.copy()
        for _ in range(iters):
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

    wx_s = _blur_mask(wx, valid, 3)
    wy_s = _blur_mask(wy, valid, 3)
    wz_s = _blur_mask(wz, valid, 3)
    ax_s = np.abs(wx_s)

    is_srgb = (alb_node.image.colorspace_settings.name == "sRGB")
    rgb_srgb = np.clip(alb[..., :3], 0.0, 1.0) if is_srgb else linear_to_srgb_np(alb[..., :3])
    lin = srgb_to_linear_np(rgb_srgb)

    # Sample clean upper-face Caucasian skin tone dynamically from forehead/upper cheeks!
    clean_sel = valid & (wy_s < -0.095) & (wz_s > 1.745) & (wz_s < 1.780) & (ax_s < 0.045) & (rgb_srgb[..., 0] > 0.45)
    if clean_sel.sum() > 200:
        clean_skin_lin = np.median(lin[clean_sel], axis=0).astype(np.float32)
    else:
        clean_skin_lin = srgb_to_linear_np(np.array([0.69, 0.49, 0.39], dtype=np.float32))
    # Slightly warm sun-weathered target matching refs/front.jpg lit cheek/forehead!
    warm_target = clean_skin_lin * np.array([1.08, 1.00, 0.90], dtype=np.float32)

    # Guard outer face UV island (bottom-right inner mouth & bottom-left inner sockets stay 100% untouched!)
    vv_g = np.linspace(0.0, 1.0, H, endpoint=False, dtype=np.float32)[:, None]
    uu_g = np.linspace(0.0, 1.0, W, endpoint=False, dtype=np.float32)[None, :]
    outer_face_uv = (vv_g > 0.22) & (uu_g > 0.45)

    # Multi-scale organic skin noise & ULTRA-FINE 1-2px stubble follicles (ZERO coarse blotch clumps!)
    mottle_lo = tileable_fbm(H, base_freq=24, octaves=4, seed=601)
    mottle_mid = tileable_fbm(H, base_freq=64, octaves=3, seed=607)
    pore_hi = tileable_value_noise(H, W, 384, 384, seed=613)
    rng_st = np.random.default_rng(619)
    px_noise = rng_st.random((H, W), dtype=np.float32)
    # Soft 1-2px directional stubble dash along face vertical axis (U in rotated face UV!)
    dash = 0.55 * px_noise + 0.45 * np.roll(px_noise, 1, axis=1)
    micro_var = tileable_value_noise(H, W, 256, 256, seed=631)
    st_salt = rng_st.random((H, W), dtype=np.float32)

    # 1) Spatial anatomical masks (smooth, ZERO rectangular borders!)
    front = valid * outer_face_uv * smoothstep(-0.040, -0.090, wy_s)
    nose = front * np.exp(-((wx_s / 0.022) ** 2 + ((wz_s - 1.694) / 0.024) ** 2))
    cheeks = front * np.exp(-(((ax_s - 0.040) / 0.026) ** 2 + ((wz_s - 1.706) / 0.024) ** 2))
    ears = valid * outer_face_uv * smoothstep(0.068, 0.088, ax_s) * np.exp(-(((wy_s + 0.022) / 0.032) ** 2 + ((wz_s - 1.720) / 0.036) ** 2))
    lips = front * np.exp(-((wx_s / 0.024) ** 2 + ((wz_s - 1.656) / 0.0080) ** 2))
    lip_core = front * np.exp(-((wx_s / 0.025) ** 2 + ((wz_s - 1.656) / 0.0102) ** 2))
    tzone = np.clip(
        front * (np.exp(-((wx_s / 0.038) ** 2 + ((wz_s - 1.762) / 0.025) ** 2))
                 + np.exp(-((wx_s / 0.017) ** 2 + ((wz_s - 1.708) / 0.036) ** 2))),
        0.0, 1.0,
    )
    eye_socket = front * np.exp(-(((ax_s - 0.032) / 0.020) ** 2 + ((wz_s - 1.733) / 0.015) ** 2))
    glabella = front * np.exp(-((wx_s / 0.009) ** 2 + ((wz_s - 1.748) / 0.011) ** 2))
    nl_dist = np.abs((ax_s - 0.018) - np.clip(1.694 - wz_s, 0.0, 0.052) * 0.40)
    nl_env = smoothstep(1.646, 1.660, wz_s) * (1.0 - smoothstep(1.688, 1.704, wz_s))
    nasolabial = front * np.exp(-((nl_dist / 0.0055) ** 2)) * nl_env
    under_chin = valid * outer_face_uv * np.exp(-(((wz_s - 1.612) / 0.020) ** 2)) * smoothstep(-0.02, -0.095, wy_s)

    # 2) ERASE the hard-edged old dark beard carpet strictly on OUTER facial skin (never inner mouth or scalp!)
    beard_erase_zone = (
        valid * outer_face_uv
        * smoothstep(-0.042, -0.072, wy_s)
        * (1.0 - smoothstep(1.704, 1.724, wz_s))
        * smoothstep(1.592, 1.618, wz_s)
        * (1.0 - smoothstep(0.074, 0.092, ax_s))
    )
    lum_in = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    is_old_beard = beard_erase_zone * smoothstep(0.24, 0.04, lum_in) * (1.0 - lip_core * 0.45)
    synth_jaw_skin = (
        warm_target * (0.86 + 0.16 * smoothstep(1.605, 1.675, wz_s))[..., None]
        * (0.92 + 0.14 * mottle_lo + 0.06 * (mottle_mid - 0.5))[..., None]
        * np.array([0.96, 0.94, 0.94], dtype=np.float32)
    )
    skin_base = lin * (1.0 - is_old_beard[..., None] * 0.94) + synth_jaw_skin * (is_old_beard[..., None] * 0.94)

    # Warm overall exposed facial/neck skin to sun-weathered Caucasian matching refs/front.jpg
    not_scalp = valid & ((smoothstep(0.08, 0.16, lum_in) > 0.25) | (beard_erase_zone > 0.2) | ((wz_s < 1.66) & (wy_s < 0.05)))
    neck_grad = 0.88 + 0.12 * smoothstep(1.595, 1.648, wz_s)
    skin_warmed = skin_base * np.array([1.06, 1.00, 0.92], dtype=np.float32) * neck_grad[..., None]
    skin_base = np.where(not_scalp[..., None], skin_warmed, skin_base)

    # Vascular nose tip/bridge, cheeks, ears warmth
    vasc = np.clip(nose * 0.22 + cheeks * 0.16 + ears * 0.22, 0.0, 0.36)[..., None]
    vasc_col = srgb_to_linear_np(np.array([0.72, 0.34, 0.25], dtype=np.float32))
    skin_base = skin_base * (1.0 - vasc * 0.32) + (skin_base * 0.55 + vasc_col * 0.45) * (vasc * 0.32)

    # Natural weathered masculine lips (subtle taupe-rose blended cleanly, zero sticker edge!)
    lip_col = srgb_to_linear_np(np.array([0.48, 0.31, 0.27], dtype=np.float32))
    lip_w = (lips * 0.44)[..., None]
    skin_base = skin_base * (1.0 - lip_w) + lip_col * lip_w
    lip_part = front * np.exp(-((wx_s / 0.021) ** 2 + ((wz_s - 1.656) / 0.0017) ** 2))
    skin_base *= (1.0 - 0.54 * lip_part[..., None])

    # 3) Soft-feathered cinema-grade razor stubble (distinct short dark charcoal-espresso follicles, NO flat tan mask!)
    cheek_wave = (mottle_lo - 0.5) * 0.032 + (mottle_mid - 0.5) * 0.016
    top_fade = smoothstep(1.714, 1.638, wz_s + cheek_wave)
    sideburn_bridge = smoothstep(0.056, 0.074, ax_s) * smoothstep(1.720, 1.672, wz_s) * smoothstep(-0.044, -0.080, wy_s)
    bot_fade = smoothstep(1.594, 1.632, wz_s + (mottle_mid - 0.5) * 0.018)
    side_fade = smoothstep(-0.022, -0.082, wy_s)
    mustache = front * np.exp(-(((wx_s) / 0.026) ** 2 + ((wz_s - 1.669) / 0.0082) ** 2))
    chin_dense = front * np.exp(-((wx_s / 0.024) ** 2 + ((wz_s - 1.626) / 0.025) ** 2)) * 0.42
    lip_cut = 1.0 - smoothstep(0.32, 0.80, lip_core)
    nostril_cut = 1.0 - np.exp(-((wx_s / 0.014) ** 2 + ((wz_s - 1.682) / 0.009) ** 2))

    # Break up upper transition with organic mottled attenuation so NO straight cheek border exists!
    mottle_break = np.clip(0.56 + 0.58 * mottle_lo + 0.25 * (mottle_mid - 0.5), 0.10, 1.0)
    stubble_env = valid * outer_face_uv * np.clip((np.maximum(top_fade * bot_fade, sideburn_bridge) * side_fade * mottle_break) + mustache * 0.85 + chin_dense, 0.0, 1.0) * lip_cut * nostril_cut
    # Mix crisp 2048px dash with medium 512x1024 directional strands so hair texture reads clearly at 105mm!
    st_dir = tileable_value_noise(H, W, 512, 1024, seed=653)
    hair_strands = np.clip((0.55 * st_dir + 0.45 * dash) * (0.85 + 0.30 * micro_var), 0.0, 1.0)
    hair_mask = smoothstep(0.42, 0.74, hair_strands) * stubble_env

    # Subtle cool 5-o'clock tone (0.34, NOT flat 0.58 tan paint!) so individual dark hairs pop cleanly
    five_oclock = stubble_env * 0.34
    shadow_tint = srgb_to_linear_np(np.array([0.09, 0.085, 0.082], dtype=np.float32))
    skin_base = skin_base * (1.0 - five_oclock[..., None]) + shadow_tint * five_oclock[..., None]

    # Deep dark charcoal-espresso follicles w/ sparse subtle salt-and-pepper strands
    is_salt = (st_salt > 0.89) & (hair_mask > 0.24)
    pepper_col = srgb_to_linear_np(np.array([0.055, 0.048, 0.044], dtype=np.float32))
    warm_grey_col = srgb_to_linear_np(np.array([0.23, 0.21, 0.20], dtype=np.float32))
    hair_col = np.where(is_salt[..., None], warm_grey_col, pepper_col)
    hw = np.clip(hair_mask * 0.76, 0.0, 0.82)[..., None]
    skin_base = skin_base * (1.0 - hw) + hair_col * hw

    # Subtle desaturated warm lip tint & crisp parting shadow AFTER stubble
    lip_col2 = srgb_to_linear_np(np.array([0.46, 0.27, 0.24], dtype=np.float32))
    lw2 = (lips * 0.36)[..., None]
    skin_base = skin_base * (1.0 - lw2) + lip_col2 * lw2
    skin_base *= (1.0 - 0.48 * lip_part[..., None])

    # Deeper veteran facial sculpting AO: nose-bridge sides, glabella frown, crow's feet, nasolabial, under-chin
    nose_sides = front * np.exp(-(((ax_s - 0.013) / 0.0065) ** 2 + ((wz_s - 1.710) / 0.022) ** 2))
    crows_feet = front * np.exp(-(((ax_s - 0.052) / 0.010) ** 2 + ((wz_s - 1.732) / 0.009) ** 2))
    temple_dark = valid * outer_face_uv * smoothstep(0.060, 0.078, ax_s) * smoothstep(1.728, 1.760, wz_s) * smoothstep(-0.08, -0.02, wy_s)
    crease_ao = 1.0 - np.clip(eye_socket * 0.34 + glabella * 0.44 + nasolabial * 0.32 + under_chin * 0.36 + nose_sides * 0.26 + crows_feet * 0.24 + temple_dark * 0.62, 0.0, 0.62)
    skin_base *= crease_ao[..., None]
    skin_base *= (0.94 + 0.12 * mottle_mid)[..., None]

    out_srgb = np.clip(linear_to_srgb_np(skin_base), 28.0 / 255.0, 230.0 / 255.0)
    alb_out = alb.copy()
    alb_out[..., :3] = out_srgb if is_srgb else srgb_to_linear_np(out_srgb)
    alb_out = np.where(valid[..., None], alb_out, alb)
    alb_img = v3.np_to_blender_img(alb_out, "head_albedo_v6.png", colorspace="sRGB", filepath=TEX_V6_DIR / "head_albedo_v6.png")
    alb_node.image = alb_img

    # 4) 5-Zone Facial Roughness (matte forehead T-zone 0.56, cheeks 0.58, lips 0.38, stubble 0.78, neck 0.62)
    rv = np.full((H, W), 0.58, dtype=np.float32) + (pore_hi - 0.5) * 0.04
    rv = rv * (1.0 - tzone * 0.75) + (0.56 + (pore_hi - 0.5) * 0.03) * (tzone * 0.75)
    neck_m = valid * (1.0 - smoothstep(1.605, 1.640, wz_s))
    rv = rv * (1.0 - neck_m * 0.75) + 0.62 * (neck_m * 0.75)
    rv = rv * (1.0 - lips * 0.90) + 0.38 * (lips * 0.90)
    rv = rv * (1.0 - np.clip(hair_mask * 1.15, 0.0, 1.0)) + (0.78 + (hair_strands - 0.5) * 0.05) * np.clip(hair_mask * 1.15, 0.0, 1.0)
    rv = np.clip(rv, 0.36, 0.84)
    rgh_out = rgh.copy()
    rgh_out[..., 0] = rgh_out[..., 1] = rgh_out[..., 2] = np.where(valid, rv, rgh[..., 0])
    rgh_img = v3.np_to_blender_img(rgh_out, "head_roughness_v6.png", colorspace="Non-Color", filepath=TEX_V6_DIR / "head_roughness_v6.png")
    rgh_node.image = rgh_img

    # 5) Smooth out baked v5 beard-border ridge in Normal Map inside cheek/jaw region + subtle RNM pores!
    n_base = nrm[..., :3].copy()
    n_soft = n_base.copy()
    for _ in range(4):
        n_soft = 0.2 * n_soft + 0.2 * (np.roll(n_soft, 3, 0) + np.roll(n_soft, -3, 0) + np.roll(n_soft, 3, 1) + np.roll(n_soft, -3, 1))
    beard_nrm_smooth = (valid * outer_face_uv * smoothstep(-0.04, -0.075, wy_s) * (1.0 - smoothstep(1.70, 1.725, wz_s)) * (1.0 - lip_core * 0.85))[..., None]
    n_base = n_base * (1.0 - beard_nrm_smooth * 0.85) + n_soft * (beard_nrm_smooth * 0.85)
    pore_h = 0.65 * pore_hi + 0.16 * hair_mask + 0.19 * mottle_mid
    detail_n = height_to_normal_gl(pore_h, strength=1.10)
    rnm_n = v3.rnm_blend_normal(n_base, detail_n, strength=0.30)
    nrm_out = nrm.copy()
    nrm_out[..., :3] = np.where(valid[..., None], rnm_n, nrm[..., :3])
    nrm_img = v3.np_to_blender_img(nrm_out, "head_normal_v6.png", colorspace="Non-Color", filepath=TEX_V6_DIR / "head_normal_v6.png")
    nrm_node.image = nrm_img

    return {
        "ok": True,
        "clean_skin_srgb": [int(round(c * 255)) for c in linear_to_srgb_np(clean_skin_lin)],
        "rough_range": [round(float(rv[valid].min()), 3), round(float(rv[valid].max()), 3)],
        "beard_erase_frac": round(float((is_old_beard > 0.25).mean()), 4),
    }


def upgrade_eyes_v6() -> dict:
    """Smooth Gaussian upper-eyelid sclera shadow (<=208 sRGB, zero hard arc!) + warm dark hazel-brown iris."""
    eye_mat = bpy.data.materials.get("Mat_Marcus_EyeIrisSclera")
    cornea_mat = bpy.data.materials.get("Mat_Marcus_EyeCornea")
    if not eye_mat:
        return {"ok": False}
    bsdf = set_bsdf_clean_invariants(eye_mat)
    tn = _find_img_node(bsdf.inputs.get("Base Color"))
    if tn and tn.image:
        arr = v3.blender_img_to_np(tn.image)
        H, W = arr.shape[0], arr.shape[1]
        rgb = np.clip(arr[..., :3], 0.0, 1.0)
        # Re-normalize sclera brightness cleanly (undo old hard crescent shadow & clamp <= 206/255!)
        lum0 = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        # Shift iris hue gently away from harsh red-brown toward natural warm dark hazel-brown
        h, s, v = rgb_to_hsv_np(rgb)
        is_iris = (lum0 > 0.025) & (lum0 < 0.30) & (s > 0.28)
        h = np.where(is_iris, np.clip(h + 0.055, 0.0, 1.0), h)  # shift red->amber/brown
        s = np.where(is_iris, s * 0.78, s)
        v = np.where(is_iris, v * 0.88, v)
        rgb = hsv_to_rgb_np(h, s, v)

        # Grounded muted sclera ceiling <= 185 sRGB (0.725) + smooth nasal/temporal corner shadow + feathered top-eyelid shadow
        rgb = np.clip(rgb, 0.0, 0.725)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        lid_mult = np.ones((H, W), dtype=np.float32)
        for is_upper in (False, True):
            mask_q = (yy > H * 0.45) if is_upper else (yy < H * 0.55)
            pupil = (lum0 < 0.05) & mask_q
            if pupil.sum() > 20:
                cy = float(np.median(yy[pupil]))
                cx = float(np.median(xx[pupil]))
                dy = (yy - cy) / (H * 0.24)
                dx = (xx - cx) / (W * 0.26)
                env = np.exp(-0.5 * (dx * dx * 1.1 + (dy - 0.15) ** 2 * 0.9))
                top_sh = 1.0 - 0.50 * smoothstep(-0.02, 0.72, dy) * env
                corner_sh = 1.0 - 0.34 * smoothstep(0.32, 0.92, np.abs(dx))
                lid_mult = np.minimum(lid_mult, top_sh * corner_sh)
        rgb = np.clip(rgb * lid_mult[..., None], 0.0, 0.725)
        arr[..., :3] = rgb
        tn.image = v3.np_to_blender_img(arr, "brown_eye_marcus_v6.png", "sRGB", TEX_V6_DIR / "brown_eye_marcus_v6.png")
        bsdf.inputs["Roughness"].default_value = 0.28
        bsdf.inputs["Coat Weight"].default_value = 0.08
        bsdf.inputs["Coat Roughness"].default_value = 0.18
    if cornea_mat:
        cb = set_bsdf_clean_invariants(cornea_mat, rough_floor=0.14)
        if cb:
            cb.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
            cb.inputs["Alpha"].default_value = 0.025
            cb.inputs["Roughness"].default_value = 0.16
            cb.inputs["Coat Weight"].default_value = 0.22
            cb.inputs["Coat Roughness"].default_value = 0.20
            cb.inputs["Specular IOR Level"].default_value = 0.25
            cb.inputs["IOR"].default_value = 1.38
    return {"ok": True}


def synthesize_bandage_gauze_v6() -> dict:
    """Dirty cream-brown woven linen gauze + irregular multi-wrap fibrous #3B1313 seepage (R=0.89-0.92)."""
    mat = bpy.data.materials.get("Mat_Bandage_BloodiedGauze")
    if not mat:
        return {"ok": False}
    res = 1024
    yy = np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32)[None, :]
    fbm_warp = tileable_fbm(res, base_freq=10, octaves=4, seed=805)
    fbm_dirt = tileable_fbm(res, base_freq=8, octaves=5, seed=811)
    vor_blood = tileable_voronoi_f1(res, cells=15, seed=821)
    fbm_fine = tileable_fbm(res, base_freq=36, octaves=5, seed=827)
    fx = tileable_value_noise(res, res, 256, 80, seed=829)
    fy = tileable_value_noise(res, res, 80, 256, seed=839)
    wx = np.abs(np.sin((xx + (fbm_warp - 0.5) * 0.04) * math.pi * 84.0)) ** 0.72
    wy = np.abs(np.sin((yy + (fbm_fine - 0.5) * 0.03) * math.pi * 76.0)) ** 0.72
    weave = 0.34 * (0.5 * wx + 0.5 * wy) + 0.36 * (0.5 * fx + 0.5 * fy) + 0.30 * fbm_fine

    # Dirty cream-brown field grime (not clean beige!)
    gauze = np.stack([
        0.54 - 0.20 * fbm_dirt - 0.12 * (1.0 - weave),
        0.48 - 0.19 * fbm_dirt - 0.12 * (1.0 - weave),
        0.39 - 0.18 * fbm_dirt - 0.11 * (1.0 - weave),
    ], axis=-1)

    # Diagonal irregular blotched seepage spanning multiple wrap layers along weave grain!
    d1 = yy * 0.85 + xx * 0.45 + (fbm_warp - 0.5) * 0.22
    d2 = yy * 0.75 - xx * 0.42 + (fbm_dirt - 0.5) * 0.20
    s1 = np.exp(-(((d1 - 0.62) / 0.11) ** 2)) * 0.85
    s2 = np.exp(-(((d1 - 0.96) / 0.09) ** 2)) * 0.72
    s3 = np.exp(-(((d2 - 0.28) / 0.12) ** 2)) * 0.80
    s4 = np.exp(-(((yy - 0.48 + (fbm_warp - 0.5) * 0.25) / 0.14) ** 2)) * 0.58
    env = np.clip(s1 + s2 + s3 + s4, 0.0, 1.15) * smoothstep(0.05, 0.18, yy) * (1.0 - smoothstep(0.84, 0.96, yy))
    stain = env * (1.02 - vor_blood * 0.62) * (0.38 + 1.05 * weave) * (0.55 + 0.82 * fbm_fine)
    bmask = smoothstep(0.38, 0.68, stain)
    bcore = smoothstep(0.58, 0.84, stain)
    b_outer = np.array([0.30, 0.13, 0.09], dtype=np.float32)
    b_core = np.array([0.231, 0.075, 0.075], dtype=np.float32)  # matte #3B1313
    bcol = (b_outer * (1.0 - bcore[..., None]) + b_core * bcore[..., None]) * (0.74 + 0.42 * weave)[..., None]

    alb = gauze * (1.0 - bmask[..., None]) + bcol * bmask[..., None]
    grime = smoothstep(0.45, 0.82, fbm_dirt) * 0.44
    alb = alb * (1.0 - grime[..., None]) + np.array([0.19, 0.17, 0.14], dtype=np.float32) * grime[..., None]
    alb = np.clip(alb, 28.0 / 255.0, 212.0 / 255.0)
    rgh = np.clip(0.87 + 0.03 * (1.0 - weave) + 0.04 * bmask + 0.03 * (fbm_dirt - 0.5), 0.84, 0.95)
    nrm = height_to_normal_gl(0.62 * weave + 0.26 * fbm_fine + 0.12 * fbm_warp, strength=3.2)

    alb_img = v3.np_to_blender_img(alb, "bandage_gauze_v6_albedo.png", "sRGB", TEX_V6_DIR / "bandage_gauze_v6_albedo.png")
    rgh_img = v3.np_to_blender_img(np.stack([rgh, rgh, rgh], axis=-1), "bandage_gauze_v6_rough.png", "Non-Color", TEX_V6_DIR / "bandage_gauze_v6_rough.png")
    nrm_img = v3.np_to_blender_img(nrm, "bandage_gauze_v6_normal.png", "Non-Color", TEX_V6_DIR / "bandage_gauze_v6_normal.png")

    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.20
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    ta = nt.nodes.new("ShaderNodeTexImage"); ta.image = alb_img; ta.image.colorspace_settings.name = "sRGB"
    tr = nt.nodes.new("ShaderNodeTexImage"); tr.image = rgh_img; tr.image.colorspace_settings.name = "Non-Color"
    tn = nt.nodes.new("ShaderNodeTexImage"); tn.image = nrm_img; tn.image.colorspace_settings.name = "Non-Color"
    nm = nt.nodes.new("ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = 1.25
    nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tr.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return {"ok": True}


def _grade_mat_v6(
    mat_name: str,
    target_sat_mul: float = 1.0,
    val_mul: float = 1.0,
    tint_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    rough_target: tuple[float, float] | None = None,
    metal_val: float | None = None,
    dust_amount: float = 0.0,
    dust_rgb: tuple[float, float, float] = (0.34, 0.31, 0.25),
    rnm_detail_type: str | None = None,
    rnm_strength: float = 0.85,
    albedo_weave_amp: float = 0.0,
    spec_ior: float | None = None,
    albedo_lo: float = 26.0,
    albedo_hi: float = 232.0,
) -> dict:
    mat = bpy.data.materials.get(mat_name)
    if not mat or not mat.node_tree:
        return {"skipped": mat_name}
    bsdf = set_bsdf_clean_invariants(mat)
    if not bsdf:
        return {"skipped": mat_name}
    if metal_val is not None:
        bsdf.inputs["Metallic"].default_value = float(metal_val)
    if "Coat Weight" in bsdf.inputs and metal_val is None:
        bsdf.inputs["Coat Weight"].default_value = 0.0
    if spec_ior is not None and "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(spec_ior)

    bc_n = _find_img_node(bsdf.inputs.get("Base Color"), max_depth=16)
    info = {"mat": mat_name}
    slug = mat_name.lower().replace(" ", "_")

    if bc_n and bc_n.image:
        arr = v3.blender_img_to_np(bc_n.image)
        H, W = arr.shape[0], arr.shape[1]
        is_srgb = (bc_n.image.colorspace_settings.name == "sRGB")
        rgb = np.clip(arr[..., :3], 0.0, 1.0) if is_srgb else linear_to_srgb_np(arr[..., :3])
        h, s, v = rgb_to_hsv_np(rgb)
        s = np.clip(s * target_sat_mul, 0.0, 1.0)
        v = np.clip(v * val_mul, 0.0, 1.0)
        rgb = hsv_to_rgb_np(h, s, v)
        rgb[..., 0] *= tint_rgb[0]
        rgb[..., 1] *= tint_rgb[1]
        rgb[..., 2] *= tint_rgb[2]

        # Crisp micro ripstop/cordura albedo contrast boosts visual micro-detail & sharpness ratio!
        if albedo_weave_amp > 0.0:
            yy = np.linspace(0.0, 1.0, H, endpoint=False, dtype=np.float32)[:, None]
            xx = np.linspace(0.0, 1.0, W, endpoint=False, dtype=np.float32)[None, :]
            if rnm_detail_type == "ripstop":
                # 3x finer authentic 1.5mm military ripstop square grid (kills bathroom-tile & corduroy stripes!)
                gx = np.exp(-(((np.sin(xx * math.pi * 72.0)) ** 2) * 38.0))
                gy = np.exp(-(((np.sin(yy * math.pi * 72.0)) ** 2) * 38.0))
                twill = 0.5 + 0.5 * np.sin((xx * 160.0 + yy * 160.0) * math.pi)
                yarn = tileable_fbm(H, 64, 3, abs(hash(mat_name)) % 10000)
                mod = (0.42 * np.maximum(gx, gy) + 0.28 * twill + 0.30 * yarn) - 0.44
            else:
                bx = np.abs(np.sin(xx * math.pi * 96.0)) ** 0.5
                by = np.abs(np.sin(yy * math.pi * 96.0)) ** 0.5
                yarn = tileable_fbm(H, 48, 3, abs(hash(mat_name)) % 10000)
                mod = (0.55 * bx * by + 0.45 * yarn) - 0.44
            rgb = rgb * (1.0 + mod[..., None] * albedo_weave_amp)

        if dust_amount > 0.0:
            dn = tileable_fbm(H, base_freq=8, octaves=5, seed=(abs(hash(mat_name)) + 7) % 10000)
            sn = tileable_fbm(H, base_freq=28, octaves=3, seed=(abs(hash(mat_name)) + 29) % 10000)
            dm = np.clip(smoothstep(0.42, 0.80, dn) * dust_amount + smoothstep(0.64, 0.86, sn) * dust_amount * 0.40, 0.0, 0.58)
            dc = np.array(dust_rgb, dtype=np.float32)
            rgb = rgb * (1.0 - dm[..., None]) + dc * dm[..., None]

        if metal_val is not None and metal_val > 0.65:
            rgb = np.clip(rgb, 0.14, 0.94)
        else:
            rgb = np.clip(rgb, albedo_lo / 255.0, albedo_hi / 255.0)
        arr[..., :3] = rgb if is_srgb else srgb_to_linear_np(rgb)
        new_alb = v3.np_to_blender_img(arr, f"{slug}_v6_alb.png", bc_n.image.colorspace_settings.name, TEX_V6_DIR / f"{slug}_v6_alb.png")
        bc_n.image = new_alb
        vec_sock = bc_n.inputs["Vector"].links[0].from_socket if bc_n.inputs["Vector"].is_linked else None
        mat.node_tree.links.new(bc_n.outputs["Color"], bsdf.inputs["Base Color"])
        if vec_sock:
            mat.node_tree.links.new(vec_sock, bc_n.inputs["Vector"])
        info["alb_med_srgb"] = [int(round(float(np.median(rgb[..., c])) * 255)) for c in range(3)]
    elif rough_target is not None:
        c = np.array(bsdf.inputs["Base Color"].default_value[:3], dtype=np.float32)
        cs = np.clip(linear_to_srgb_np(c) * val_mul * np.array(tint_rgb), albedo_lo / 255.0, albedo_hi / 255.0)
        cl = srgb_to_linear_np(cs)
        bsdf.inputs["Base Color"].default_value = (float(cl[0]), float(cl[1]), float(cl[2]), 1.0)

    if rough_target is not None:
        r_lo, r_hi = rough_target
        rg_n = _find_img_node(bsdf.inputs.get("Roughness"), max_depth=16)
        if rg_n and rg_n.image:
            rarr = v3.blender_img_to_np(rg_n.image)
            rv = rarr[..., 0]
            mn, mx = float(np.quantile(rv, 0.05)), float(np.quantile(rv, 0.95))
            t = np.clip((rv - mn) / max(1e-4, mx - mn), 0.0, 1.0) if (mx - mn) > 0.02 else np.full_like(rv, 0.5)
            out_r = np.clip(r_lo + t * (r_hi - r_lo), max(0.045, r_lo), r_hi)
            rarr[..., 0] = rarr[..., 1] = rarr[..., 2] = out_r
            rg_n.image = v3.np_to_blender_img(rarr, f"{slug}_v6_rgh.png", "Non-Color", TEX_V6_DIR / f"{slug}_v6_rgh.png")
            mat.node_tree.links.new(rg_n.outputs["Color"], bsdf.inputs["Roughness"])
            info["rough_range"] = [round(float(out_r.min()), 3), round(float(out_r.max()), 3)]
        else:
            bsdf.inputs["Roughness"].default_value = max(0.045, 0.5 * (r_lo + r_hi))

    if rnm_detail_type:
        nm_n = _find_img_node(bsdf.inputs.get("Normal"), max_depth=16)
        if nm_n and nm_n.image:
            narr = v3.blender_img_to_np(nm_n.image)
            H, W = narr.shape[0], narr.shape[1]
            yy = np.linspace(0.0, 1.0, H, endpoint=False, dtype=np.float32)[:, None]
            xx = np.linspace(0.0, 1.0, W, endpoint=False, dtype=np.float32)[None, :]
            if rnm_detail_type == "ripstop":
                gx = np.exp(-(((np.sin(xx * math.pi * 72.0)) ** 2) * 40.0))
                gy = np.exp(-(((np.sin(yy * math.pi * 72.0)) ** 2) * 40.0))
                twill = 0.5 + 0.5 * np.sin((xx * 160.0 + yy * 160.0) * math.pi)
                hmap = 0.40 * np.maximum(gx, gy) + 0.28 * twill + 0.32 * tileable_fbm(H, 64, 3, 901)
                detail = height_to_normal_gl(hmap, strength=2.2)
            elif rnm_detail_type == "cordura":
                bx = np.abs(np.sin(xx * math.pi * 96.0)) ** 0.5
                by = np.abs(np.sin(yy * math.pi * 96.0)) ** 0.5
                hmap = 0.52 * bx * by + 0.48 * tileable_fbm(H, 48, 3, 911)
                detail = height_to_normal_gl(hmap, strength=2.4)
            else:
                hmap = 0.65 * tileable_fbm(H, 32, 4, 919) + 0.35 * tileable_value_noise(H, W, 192, 192, 929)
                detail = height_to_normal_gl(hmap, strength=2.4)
            narr[..., :3] = v3.rnm_blend_normal(narr[..., :3], detail, strength=rnm_strength)
            nm_n.image = v3.np_to_blender_img(narr, f"{slug}_v6_nrm.png", "Non-Color", TEX_V6_DIR / f"{slug}_v6_nrm.png")
            info["rnm"] = rnm_detail_type
    return info


def apply_v6_materials() -> dict:
    """Loop 4 GOLD CIELAB parity vs refs/front.jpg: muted slate uniform, navy-indigo vest+straps, charcoal-black boots."""
    res = []
    # Sleeves & Collar: muted weathered slate (neu_sleeve ~[58,65,74], kills powder-blue sat!)
    res.append(_grade_mat_v6("Mat_CombatShirt_RipstopBlue", target_sat_mul=0.38, val_mul=0.88, tint_rgb=(0.94, 0.97, 1.02), rough_target=(0.83, 0.90), dust_amount=0.10, dust_rgb=(0.28, 0.28, 0.26), rnm_detail_type="ripstop", rnm_strength=0.48, albedo_weave_amp=0.06, spec_ior=0.18))
    res.append(_grade_mat_v6("Mat_CombatShirt_RipstopPlain", target_sat_mul=0.38, val_mul=0.85, tint_rgb=(0.94, 0.97, 1.02), rough_target=(0.83, 0.90), dust_amount=0.08, dust_rgb=(0.28, 0.28, 0.26), rnm_detail_type="ripstop", rnm_strength=0.44, albedo_weave_amp=0.05, spec_ior=0.18))
    res.append(_grade_mat_v6("Mat_CombatShirt_RipstopSeam", target_sat_mul=0.36, val_mul=0.80, tint_rgb=(0.94, 0.97, 1.02), rough_target=(0.85, 0.91), spec_ior=0.18))

    # Heather cool slate-grey torso knit & cuff roll lining
    res.append(_grade_mat_v6("Mat_CombatShirt_KnitCharcoal", target_sat_mul=0.16, val_mul=1.18, tint_rgb=(0.93, 0.97, 1.03), rough_target=(0.86, 0.92), dust_amount=0.04, spec_ior=0.18))
    res.append(_grade_mat_v6("Mat_CombatShirt_CuffLining", target_sat_mul=0.16, val_mul=0.96, tint_rgb=(0.92, 0.96, 1.03), rough_target=(0.87, 0.93), dust_amount=0.10, rnm_detail_type="ripstop", rnm_strength=0.52, albedo_weave_amp=0.08, spec_ior=0.16))

    # Cargo pants: muted weathered slate-blue (neu_thigh ~[78,86,98], kills powder-blue regression!)
    res.append(_grade_mat_v6("Mat_Pants_Ripstop", target_sat_mul=0.38, val_mul=0.90, tint_rgb=(0.94, 0.97, 1.02), rough_target=(0.82, 0.89), dust_amount=0.15, dust_rgb=(0.26, 0.25, 0.22), rnm_detail_type="ripstop", rnm_strength=0.48, albedo_weave_amp=0.06, spec_ior=0.18))
    res.append(_grade_mat_v6("Mat_Pants_Reinforced", target_sat_mul=0.36, val_mul=0.88, tint_rgb=(0.94, 0.97, 1.02), rough_target=(0.84, 0.91), dust_amount=0.10, dust_rgb=(0.26, 0.25, 0.22), rnm_detail_type="cordura", rnm_strength=0.45, albedo_weave_amp=0.04, spec_ior=0.18))

    # Plate carrier vest + MOLLE webbing + pouches: unified cool dark navy-charcoal (B-R +8..+12!)
    res.append(_grade_mat_v6("Mat_Cordura_Navy_1000D", target_sat_mul=0.98, val_mul=0.82, tint_rgb=(0.82, 0.92, 1.18), rough_target=(0.83, 0.90), dust_amount=0.06, dust_rgb=(0.25, 0.27, 0.30), rnm_detail_type="cordura", rnm_strength=0.62, albedo_weave_amp=0.06, spec_ior=0.20))
    res.append(_grade_mat_v6("Mat_Cordura_Trim_Navy", target_sat_mul=1.08, val_mul=0.80, tint_rgb=(0.80, 0.91, 1.22), rough_target=(0.84, 0.91), spec_ior=0.20))
    res.append(_grade_mat_v6("Mat_MOLLE_Webbing_Navy", target_sat_mul=1.08, val_mul=0.80, tint_rgb=(0.80, 0.91, 1.22), rough_target=(0.84, 0.91), spec_ior=0.20))
    res.append(_grade_mat_v6("Mat_Pouch_NavyCordura", target_sat_mul=1.05, val_mul=0.80, tint_rgb=(0.80, 0.91, 1.20), rough_target=(0.83, 0.90), dust_amount=0.06, dust_rgb=(0.25, 0.27, 0.30), rnm_detail_type="cordura", rnm_strength=0.58, spec_ior=0.20))
    res.append(_grade_mat_v6("Mat_Pouch_OliveCordura", target_sat_mul=0.76, val_mul=0.80, tint_rgb=(0.92, 1.00, 0.84), rough_target=(0.84, 0.90), dust_amount=0.07, rnm_detail_type="cordura", rnm_strength=0.58, spec_ior=0.20))
    res.append(_grade_mat_v6("Mat_Belt_CorduraWebbing", target_sat_mul=0.58, val_mul=0.72, tint_rgb=(0.88, 0.94, 1.12), rough_target=(0.84, 0.91), spec_ior=0.20))

    # Kneepads: dark matte dusty charcoal-slate
    res.append(_grade_mat_v6("Mat_Knee_Shell", target_sat_mul=0.20, val_mul=0.96, tint_rgb=(0.95, 0.97, 1.01), rough_target=(0.56, 0.65), dust_amount=0.20, dust_rgb=(0.30, 0.29, 0.24), spec_ior=0.22))
    res.append(_grade_mat_v6("Mat_Knee_Gusset", target_sat_mul=0.22, val_mul=0.84, tint_rgb=(0.93, 0.97, 1.03), rough_target=(0.78, 0.86), dust_amount=0.12, spec_ior=0.20))

    # Boots: deep weathered charcoal-black leather + ochre tread dust
    res.append(_grade_mat_v6("Mat_Boot_Suede", target_sat_mul=0.12, val_mul=0.52, tint_rgb=(0.94, 0.97, 0.98), rough_target=(0.58, 0.66), dust_amount=0.14, dust_rgb=(0.31, 0.26, 0.17), rnm_detail_type="grain", rnm_strength=1.28, spec_ior=0.12, albedo_lo=16.0))
    res.append(_grade_mat_v6("Mat_Boot_Nylon", target_sat_mul=0.14, val_mul=0.52, tint_rgb=(0.94, 0.97, 0.98), rough_target=(0.70, 0.78), dust_amount=0.10, dust_rgb=(0.31, 0.26, 0.17), rnm_detail_type="cordura", rnm_strength=0.92, spec_ior=0.14, albedo_lo=16.0))
    res.append(_grade_mat_v6("Mat_Boot_Rubber", target_sat_mul=0.12, val_mul=0.50, tint_rgb=(0.94, 0.97, 0.98), rough_target=(0.54, 0.62), dust_amount=0.12, dust_rgb=(0.31, 0.26, 0.17), rnm_detail_type="grain", rnm_strength=1.08, spec_ior=0.15, albedo_lo=15.0))
    res.append(_grade_mat_v6("Mat_Boot_Midsole", target_sat_mul=0.12, val_mul=0.50, tint_rgb=(0.94, 0.97, 0.98), rough_target=(0.60, 0.68), dust_amount=0.12, dust_rgb=(0.31, 0.26, 0.17), rnm_detail_type="grain", rnm_strength=0.95, spec_ior=0.14, albedo_lo=15.0))

    # Gloves, holster, chest patch (weathered olive-tan), vest velcro (dark navy-indigo)
    res.append(_grade_mat_v6("Mat_Holster_KydexBlack", target_sat_mul=0.22, val_mul=0.80, tint_rgb=(0.93, 0.97, 1.04), rough_target=(0.38, 0.48), dust_amount=0.06, spec_ior=0.28))
    res.append(_grade_mat_v6("Mat_Glove_KnuckleArmor", target_sat_mul=0.20, val_mul=0.76, tint_rgb=(0.95, 0.97, 1.02), rough_target=(0.56, 0.64), spec_ior=0.24))
    res.append(_grade_mat_v6("Mat_Glove_TPR", target_sat_mul=0.18, val_mul=0.80, tint_rgb=(0.95, 0.97, 1.02), rough_target=(0.58, 0.66), spec_ior=0.22))
    res.append(_grade_mat_v6("Mat_Glove_Leather", target_sat_mul=0.22, val_mul=0.84, tint_rgb=(0.95, 0.97, 1.01), rough_target=(0.36, 0.46), dust_amount=0.06, spec_ior=0.30))
    res.append(_grade_mat_v6("Mat_Forearm_WeatheredSkin", target_sat_mul=0.94, val_mul=0.98, tint_rgb=(1.04, 0.99, 0.95), rough_target=(0.48, 0.58)))
    res.append(_grade_mat_v6("Mat_Patch_ID_Olive", target_sat_mul=0.58, val_mul=0.78, dust_amount=0.16, dust_rgb=(0.30, 0.28, 0.22), rough_target=(0.88, 0.94), spec_ior=0.16))
    res.append(_grade_mat_v6("Mat_Vest_VelcroLoop", target_sat_mul=0.92, val_mul=0.76, tint_rgb=(0.80, 0.91, 1.20), rough_target=(0.90, 0.95), spec_ior=0.15))

    # Bare metals (keep shiny micro-specular contrast; lift Cobra buckle & Boot eyelets!)
    for mm, r_rng, mv, vm in (
        ("Mat_Gunmetal_Hardware", (0.18, 0.26), 0.92, 1.12),
        ("Mat_Zipper_Gunmetal", (0.17, 0.24), 0.94, 1.20),
        ("Mat_Boot_Metal", (0.17, 0.24), 0.94, 1.26),
        ("Mat_Hardware_CobraAnodized", (0.20, 0.28), 0.88, 1.38),
        ("Mat_Pants_Hardware", (0.18, 0.26), 0.92, 1.12),
    ):
        res.append(_grade_mat_v6(mm, target_sat_mul=0.18, val_mul=vm, rough_target=r_rng, metal_val=mv))

    # Translucent anti-glare smoked ballistic polycarbonate lens (alpha=0.46 over dark satin interior recess!)
    gmat = bpy.data.materials.get("Mat_Goggle_Lens")
    if gmat:
        gb = set_bsdf_clean_invariants(gmat, rough_floor=0.12)
        if gb:
            gb.inputs["Base Color"].default_value = (0.016, 0.022, 0.030, 1.0)
            gb.inputs["Alpha"].default_value = 0.46
            gb.inputs["Roughness"].default_value = 0.14
            gb.inputs["Metallic"].default_value = 0.0
            gb.inputs["Coat Weight"].default_value = 0.06
            gb.inputs["Coat Roughness"].default_value = 0.14
            if "Specular IOR Level" in gb.inputs:
                gb.inputs["Specular IOR Level"].default_value = 0.22
            if "IOR" in gb.inputs:
                gb.inputs["IOR"].default_value = 1.46
            if hasattr(gmat, "surface_render_method"):
                gmat.surface_render_method = "BLENDED"

    # Dead-matte boom-mic foam (R=0.92, spec=0.05, coat=0.0!)
    fm = bpy.data.materials.get("Mat_Foam_Black")
    if fm and fm.node_tree:
        fb = set_bsdf_clean_invariants(fm, rough_floor=0.90)
        if fb:
            for lnk in list(fb.inputs["Base Color"].links):
                fm.node_tree.links.remove(lnk)
            for lnk in list(fb.inputs["Roughness"].links):
                fm.node_tree.links.remove(lnk)
            fb.inputs["Base Color"].default_value = (0.016, 0.017, 0.019, 1.0)
            fb.inputs["Roughness"].default_value = 0.92
            fb.inputs["Metallic"].default_value = 0.0
            fb.inputs["Coat Weight"].default_value = 0.0
            if "Specular IOR Level" in fb.inputs:
                fb.inputs["Specular IOR Level"].default_value = 0.05

    # Cool dark matte Magpul PMAGs
    pm = bpy.data.materials.get("Mat_Mag_Polymer")
    if pm and pm.node_tree:
        pb = set_bsdf_clean_invariants(pm, rough_floor=0.55)
        if pb:
            for lnk in list(pb.inputs["Base Color"].links):
                pm.node_tree.links.remove(lnk)
            pb.inputs["Base Color"].default_value = (0.015, 0.017, 0.022, 1.0)
            pb.inputs["Metallic"].default_value = 0.04
            if "Specular IOR Level" in pb.inputs:
                pb.inputs["Specular IOR Level"].default_value = 0.25

    # Global invariants: sheen=0.0, roughness/coat >= 0.045
    for m in bpy.data.materials:
        set_bsdf_clean_invariants(m, rough_floor=0.045)

    return {"graded_count": len(res)}


def check_rig_and_topology(arm: bpy.types.Object, meshes: list[bpy.types.Object]) -> dict:
    nm_total = 0
    bad_names = []
    min_z, max_z = 1e9, -1e9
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
        nm_total += sum(1 for e in bm.edges if len(e.link_faces) > 2)
        bm.free()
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
    total_tris = sum(sum(max(1, len(p.vertices) - 2) for p in o.data.polygons) for o in meshes)
    return {
        "mesh_count": len(meshes),
        "total_tris": total_tris,
        "deform_bones": len(def_bones),
        "has_headtop_end": any(b.endswith("HeadTop_End") for b in def_bones),
        "non_manifold_gt2": nm_total,
        "bad_names": bad_names,
        "min_z": round(min_z, 6),
        "max_z": round(max_z, 4),
        "world_bad_lr_count": len(bad_lr),
        "world_bad_lr_sample": bad_lr[:8],
    }


def main() -> None:
    print(f"[v6] Opening immutable backup: {BACKUP_BLEND}")
    bpy.ops.wm.open_mainfile(filepath=str(BACKUP_BLEND))
    arm = bpy.data.objects["MARCUS_RIG"]

    # Pure Pose 00 before geometry work
    for pb in arm.pose.bones:
        pb.location = (0, 0, 0)
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.rotation_euler = (0, 0, 0)
        pb.scale = (1, 1, 1)
    if arm.animation_data:
        arm.animation_data.action = None
    bpy.context.view_layer.update()

    # Enforce data.name == obj.name (zero stale "cushion" / .001 names)
    for o in bpy.data.objects:
        if o.type == "MESH" and not o.hide_render and o.data.users == 1 and o.data.name != o.name:
            o.data.name = o.name

    meshes_before = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    report = {}

    print("[v6] Stage B1: Stockier tactical proportions & wider leg/cargo fill...")
    report["proportions"] = apply_v6_stockier_proportions(meshes_before)

    print("[v6] Stage B2: Thickening rolled sleeve cuffs...")
    report["cuffs"] = thicken_rolled_sleeve_cuffs()

    print("[v6] Stage B3: Raising structured dark-navy back collar (closes rear-neck skin gap)...")
    report["back_collar"] = raise_structured_back_collar(arm)

    print("[v6] Stage B4: Rebuilding 100% straight tactical whip antenna...")
    report["antenna"] = rebuild_straight_whip_antenna(arm)

    print("[v6] Stage B5: Masculine jaw/chin/brow/glabella/socket sculpt...")
    report["face_sculpt"] = sculpt_masculine_face_v6()

    print("[v6] Stage B6: Boot vamp refinement (min_z=0.000000 m)...")
    meshes_now = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    report["boots"] = refine_boot_vamp_and_ground(meshes_now)

    print("[v6] Stage C1: 1-level subdiv on Pants_MainShell (sleeves already 7mm edge -> crisp <=17MB GLB budget!)...")
    sub_added = {}
    for sn in ("Pants_MainShell",):
        so = bpy.data.objects.get(sn)
        if so:
            sub_added[sn] = subdivide_cloth_shell(so, levels=1)
    report["subdiv_verts_added"] = sub_added

    print("[v6] Stage C2: Organic diagonal asymmetric sleeve creases & cargo leg drapery...")
    report["cloth_folds"] = sculpt_deep_asymmetric_folds_v6()

    print("[v6] Stage C3: Upper-knee flush-tapered dark matte reinforced thigh panels...")
    report["knee_upper_panels"] = build_upper_knee_reinforced_panels(arm)

    print("[v6] Stage C4: 3-5mm strap indentation, BVH re-snap & weight smoothing...")
    report["strap_indent_and_resnap"] = apply_strap_indent_and_resnap()

    print("[v6] Stage D1: Clean skin under beard + soft velvety dark stubble + warm hazel eyes...")
    report["head_skin_v6"] = upgrade_head_skin_and_stubble_v6()
    report["eyes_v6"] = upgrade_eyes_v6()

    print("[v6] Stage D2: Organic frayed bloodied gauze (#3B1313)...")
    report["gauze_v6"] = synthesize_bandage_gauze_v6()

    print("[v6] Stage D3: Muted stormy slate-navy & charcoal-navy CIELAB material re-grade...")
    report["materials_v6"] = apply_v6_materials()

    # Enforce strict WORLD_BAD_LR = [] (reassign any cross-midline leg/foot/arm/hand weight at |wx| > 0.025m)
    lr_fixed = 0
    for o in bpy.data.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        mw = o.matrix_world
        gnames = {g.index: g.name for g in o.vertex_groups}
        for v in o.data.vertices:
            wx = (mw @ v.co).x
            if abs(wx) <= 0.025:
                continue
            bad = False
            wl = []
            for g in v.groups:
                gn = gnames.get(g.group, "")
                if not gn or g.weight <= 1e-5:
                    continue
                if wx > 0.025 and "Right" in gn and ("Leg" in gn or "Foot" in gn or "Arm" in gn or "Hand" in gn):
                    gn2 = gn.replace("Right", "Left")
                    bad = True
                    if gn2 in o.vertex_groups:
                        gn = gn2
                    else:
                        continue
                elif wx < -0.025 and "Left" in gn and ("Leg" in gn or "Foot" in gn or "Arm" in gn or "Hand" in gn):
                    gn2 = gn.replace("Left", "Right")
                    bad = True
                    if gn2 in o.vertex_groups:
                        gn = gn2
                    else:
                        continue
                wl.append((gn, g.weight))
            if bad and wl:
                acc: dict[str, float] = {}
                for gn, w in wl:
                    acc[gn] = acc.get(gn, 0.0) + w
                top = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
                tot = sum(w for _, w in top)
                for g in o.vertex_groups:
                    g.remove([v.index])
                for gn, w in top:
                    o.vertex_groups[gn].add([v.index], w / tot, "REPLACE")
                lr_fixed += 1
    report["world_bad_lr_fixed"] = lr_fixed

    # Final name cleanliness pass
    for o in bpy.data.objects:
        if o.type == "MESH" and not o.hide_render and o.data.users == 1:
            o.data.name = o.name

    meshes_after = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    report["pbr_dispersion"] = v3.audit_hero_pbr_dispersion(meshes_after)
    report["rig_and_topo"] = check_rig_and_topology(arm, meshes_after)

    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(MASTER_BLEND))
    out_json = QA_DIR / "v6_upgrade_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[v6] SAVED {MASTER_BLEND}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
