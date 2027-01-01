#!/usr/bin/env python3
"""Seven-Gate Quantitative Character Fidelity QA Runner (v3.0 — CHAR-01..CHAR-14).

Runs via Blender's bundled Python (has numpy!) OR pure python3 if numpy is installed:
  /home/antigravity/tools/blender5/5.3/python/bin/python3.13 assets_src/shared_v3/fidelity_qa_v3.py \
      --hero marcus_zero_aaa --legacy marcus_swat.glb \
      --render-front assets_src/marcus_zero_aaa/renders/v3_ortho_front.png \
      --render-neutral assets_src/marcus_zero_aaa/renders/v3_neutral_front_90mm.png \
      --threejs-front assets_src/marcus_zero_aaa/renders/render_13_threejs_neutral_front.png \
      --out assets_src/marcus_zero_aaa/qa/v3_scorecard.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np


def _load_rgba_u8(path: Path) -> np.ndarray:
    """Load PNG/JPG/WebP via local PIL or system python3 PIL pipe (zero cv2/ffprobe dependency!)."""
    import subprocess
    try:
        from PIL import Image
        im = Image.open(path).convert("RGBA")
        return np.asarray(im, dtype=np.uint8)
    except Exception:
        pass
    code = (
        "import sys, struct; from PIL import Image; "
        "im=Image.open(sys.argv[1]).convert('RGBA'); "
        "sys.stdout.buffer.write(struct.pack('<II', im.width, im.height)); "
        "sys.stdout.buffer.write(im.tobytes())"
    )
    raw = subprocess.run(["python3", "-c", code, str(path)], capture_output=True, check=True).stdout
    w, h = struct.unpack("<II", raw[:8])
    return np.frombuffer(raw[8:], dtype=np.uint8).reshape((h, w, 4)).copy()


def _resize_nn(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    ys = (np.linspace(0, arr.shape[0] - 1, out_h)).astype(np.int32)
    xs = (np.linspace(0, arr.shape[1] - 1, out_w)).astype(np.int32)
    return arr[ys[:, None], xs[None, :]]


def _segment_ref_mask(rgb: np.ndarray) -> np.ndarray:
    """Segment character on studio wall-to-floor gradients using per-row edge background model."""
    f = rgb.astype(np.float32) / 255.0
    h, w, _ = f.shape
    ew = max(12, int(w * 0.045))
    # Estimate smooth per-row neutral background from left/right outer strips (handles floor gradient!)
    edges = np.concatenate([f[:, :ew, :], f[:, -ew:, :]], axis=1)
    row_bg = np.median(edges, axis=1)  # (H, 3)
    # Smooth vertically with box filter to ignore tiny shadow bumps
    k = 15
    pad_bg = np.pad(row_bg, ((k // 2, k // 2), (0, 0)), mode="edge")
    cs = np.cumsum(np.vstack([np.zeros((1, 3), dtype=np.float32), pad_bg]), axis=0)
    row_bg = (cs[k:] - cs[:-k]) / float(k)

    diff = f - row_bg[:, None, :]
    dist = np.linalg.norm(diff, axis=-1)
    lum = 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
    bgl = 0.2126 * row_bg[:, 0:1] + 0.7152 * row_bg[:, 1:2] + 0.0722 * row_bg[:, 2:3]
    sat = np.max(f, axis=-1) - np.min(f, axis=-1)

    m = (dist > 0.055) | (np.abs(lum - bgl) > 0.048) | (sat > 0.055)
    # Suppress achromatic studio floor (both darker cast shadows AND brighter center spotlight pools!)
    # Boots have dark values (<0.14), higher color sat, or strong local gradient (laces/treads/edges).
    gx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
    gy = np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
    grad = gx + gy
    ys = np.arange(h)[:, None]
    xs = np.arange(w)[None, :]
    is_floor_shadow = (ys > int(h * 0.66)) & (lum < bgl - 0.01) & (lum > bgl - 0.14) & (sat < 0.045)
    is_boot_zone = (ys > int(h * 0.78)) & (xs > int(w * 0.30)) & (xs < int(w * 0.70))
    # Smooth neutral floor (spotlight pool) is rejected only when ultra-smooth & brighter than 0.15
    is_floor_pool = (ys > int(h * 0.72)) & (sat < 0.042) & (lum > 0.15) & (lum < 0.55) & (grad < 0.016)
    m &= ~(is_floor_shadow & ~is_boot_zone)
    m &= ~(is_floor_pool & ~((ys < int(h * 0.88)) & (xs > int(w * 0.34)) & (xs < int(w * 0.66))))
    # Also suppress stray bottom margin strip below boot soles (rows > 94.5% where center boots are finished)
    m[int(h * 0.945):, :] &= ~((sat[int(h * 0.945):, :] < 0.05) & (lum[int(h * 0.945):, :] > 0.12))
    m[:6, :] = False; m[-6:, :] = False; m[:, :6] = False; m[:, -6:] = False

    # Keep central-connected hero body (drop isolated wall specks / far edge shadow islands)
    try:
        visited = np.zeros_like(m)
        # Fast flood fill via iterative dilation from a downsampled seed grid (4x faster)
        ds = 4
        md = m[::ds, ::ds]
        dh, dw = md.shape
        seed = np.zeros_like(md)
        seed[dh // 2, dw // 2] = md[dh // 2, dw // 2]
        if not seed.any():
            cy0, cy1 = dh // 4, (3 * dh) // 4
            cx0, cx1 = dw // 4, (3 * dw) // 4
            seed[cy0:cy1, cx0:cx1] = md[cy0:cy1, cx0:cx1]
        for _ in range(max(dh, dw)):
            nxt = seed.copy()
            nxt[1:, :] |= seed[:-1, :]
            nxt[:-1, :] |= seed[1:, :]
            nxt[:, 1:] |= seed[:, :-1]
            nxt[:, :-1] |= seed[:, 1:]
            nxt &= md
            if np.array_equal(nxt, seed):
                break
            seed = nxt
        up = np.repeat(np.repeat(seed, ds, axis=0), ds, axis=1)[:h, :w]
        # Dilate up 1 step so fine fingertips stay included
        keep = up.copy()
        for d in (1, 2, 3, 4):
            keep[d:, :] |= up[:-d, :]; keep[:-d, :] |= up[d:, :]
            keep[:, d:] |= up[:, :-d]; keep[:, :-d] |= up[:, d:]
        if keep.sum() > 2000:
            m &= keep
    except Exception:
        pass
    return m


def _segment_render_mask(rgba: np.ndarray) -> np.ndarray:
    if np.min(rgba[..., 3]) < 245:
        return rgba[..., 3] > 28
    return _segment_ref_mask(rgba[..., :3])


def _crop_and_norm_mask(mask: np.ndarray, size: int = 512) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return np.zeros((size, size), dtype=bool), (0, 0, size, size)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    h, w = y1 - y0, x1 - x0
    side = max(h, w)
    pad = int(side * 0.04)
    side += pad * 2
    canvas = np.zeros((side, side), dtype=bool)
    oy = (side - h) // 2
    ox = (side - w) // 2
    canvas[oy:oy + h, ox:ox + w] = mask[y0:y1, x0:x1]
    out = _resize_nn(canvas.astype(np.uint8), size, size) > 0
    return out, (x0, y0, x1, y1)


def _crop_rgb_to_box(rgb: np.ndarray, mask: np.ndarray, size: int = 512) -> np.ndarray:
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return _resize_nn(rgb, size, size)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    h, w = y1 - y0, x1 - x0
    side = max(h, w)
    pad = int(side * 0.04)
    side += pad * 2
    canvas = np.zeros((side, side, 3), dtype=np.uint8)
    oy = (side - h) // 2
    ox = (side - w) // 2
    canvas[oy:oy + h, ox:ox + w] = rgb[y0:y1, x0:x1]
    return _resize_nn(canvas, size, size)


def _boundary_band(mask: np.ndarray, radius: int = 8) -> np.ndarray:
    """Fast morphological inner boundary band via shifted OR/AND (Cheng et al. 2021)."""
    eroded = mask.copy()
    for d in (1, 2, radius // 2, radius):
        eroded &= np.roll(mask, d, 0) & np.roll(mask, -d, 0) & np.roll(mask, d, 1) & np.roll(mask, -d, 1)
    return mask & (~eroded)


def _srgb_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    s = rgb_u8.astype(np.float32) / 255.0
    lin = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    # D65 XYZ
    X = lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375
    Y = lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750
    Z = lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041
    X /= 0.95047; Z /= 1.08883
    def f(t):
        return np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16.0 / 116.0)
    fx, fy, fz = f(X), f(Y), f(Z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([L, a, b], axis=-1)


def _ciede2000_mean(lab1: np.ndarray, lab2: np.ndarray) -> float:
    """Vectorized CIEDE2000 ΔE*00 on paired Lab pixels (N, 3)."""
    L1, a1, b1 = lab1[:, 0], lab1[:, 1], lab1[:, 2]
    L2, a2, b2 = lab2[:, 0], lab2[:, 1], lab2[:, 2]
    C1 = np.sqrt(a1 * a1 + b1 * b1)
    C2 = np.sqrt(a2 * a2 + b2 * b2)
    Cb = 0.5 * (C1 + C2)
    G = 0.5 * (1.0 - np.sqrt((Cb ** 7) / (Cb ** 7 + 25.0 ** 7)))
    a1p, a2p = a1 * (1.0 + G), a2 * (1.0 + G)
    C1p = np.sqrt(a1p * a1p + b1 * b1)
    C2p = np.sqrt(a2p * a2p + b2 * b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    dLp = L2 - L1
    dCp = C2p - C1p
    dh = h2p - h1p
    dhp = np.where((C1p * C2p) == 0, 0.0, np.where(np.abs(dh) <= 180.0, dh, np.where(dh > 180.0, dh - 360.0, dh + 360.0)))
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp * 0.5))
    Lbp = 0.5 * (L1 + L2)
    Cbp = 0.5 * (C1p + C2p)
    hsum = h1p + h2p
    hbp = np.where((C1p * C2p) == 0, hsum, np.where(np.abs(dh) <= 180.0, 0.5 * hsum, np.where(hsum < 360.0, 0.5 * (hsum + 360.0), 0.5 * (hsum - 360.0))))
    T = (1.0 - 0.17 * np.cos(np.radians(hbp - 30.0)) + 0.24 * np.cos(np.radians(2.0 * hbp))
         + 0.32 * np.cos(np.radians(3.0 * hbp + 6.0)) - 0.20 * np.cos(np.radians(4.0 * hbp - 63.0)))
    dth = 30.0 * np.exp(-(((hbp - 275.0) / 25.0) ** 2))
    RC = 2.0 * np.sqrt((Cbp ** 7) / (Cbp ** 7 + 25.0 ** 7))
    SL = 1.0 + (0.015 * (Lbp - 50.0) ** 2) / np.sqrt(20.0 + (Lbp - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cbp
    SH = 1.0 + 0.015 * Cbp * T
    RT = -np.sin(np.radians(2.0 * dth)) * RC
    dE = np.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH))
    return float(np.mean(dE))


def _luma(rgb_u8: np.ndarray) -> np.ndarray:
    f = rgb_u8.astype(np.float32) / 255.0
    return 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]


def _ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    # Global + 8x8 windowed SSIM average (fast pure numpy)
    H, W = a.shape
    bs = 16
    vals = []
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    for y in range(0, H - bs + 1, bs):
        for x in range(0, W - bs + 1, bs):
            pa, pb = a[y:y + bs, x:x + bs], b[y:y + bs, x:x + bs]
            ma, mb = pa.mean(), pb.mean()
            va, vb = pa.var(), pb.var()
            cov = ((pa - ma) * (pb - mb)).mean()
            vals.append(((2 * ma * mb + C1) * (2 * cov + C2)) / ((ma ** 2 + mb ** 2 + C1) * (va + vb + C2)))
    return float(np.mean(vals)) if vals else 0.0


def _modified_laplacian(gray: np.ndarray) -> float:
    dx = np.abs(2.0 * gray[1:-1, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:])
    dy = np.abs(2.0 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1])
    return float(np.mean(dx + dy))


def _edge_cosine(a: np.ndarray, b: np.ndarray) -> float:
    gx1, gy1 = np.gradient(a)
    gx2, gy2 = np.gradient(b)
    m1 = np.sqrt(gx1 * gx1 + gy1 * gy1).ravel()
    m2 = np.sqrt(gx2 * gx2 + gy2 * gy2).ravel()
    den = float(np.linalg.norm(m1) * np.linalg.norm(m2))
    return float(np.dot(m1, m2) / den) if den > 1e-8 else 0.0


def _inspect_glb_binary(glb_path: Path, legacy_path: Path | None) -> dict:
    with open(glb_path, "rb") as f:
        magic, ver, length = struct.unpack("<4sII", f.read(12))
        clen, ctype = struct.unpack("<I4s", f.read(8))
        j = json.loads(f.read(clen))
    nodes = j.get("nodes", [])
    skins = j.get("skins", [])
    mats = j.get("materials", [])
    meshes = j.get("meshes", [])
    prims = sum(len(m.get("primitives", [])) for m in meshes)
    joints = [nodes[i].get("name", "") for i in skins[0]["joints"]] if skins else []
    has_headtop = any("HeadTop_End" in n for n in joints)
    occ_mats = [m.get("name", "") for m in mats if m.get("occlusionTexture") is not None]
    occ_tc_hist: dict[str, int] = {}
    for m in mats:
        ot = m.get("occlusionTexture")
        if ot is not None:
            k = str(ot.get("texCoord", 0))
            occ_tc_hist[k] = occ_tc_hist.get(k, 0) + 1
    seen_mat_names: set[str] = set()
    dup_mat_names: list[str] = []
    import re as _re
    for m in mats:
        mn = m.get("name", "")
        if mn in seen_mat_names or _re.search(r"\.\d{3}$", mn):
            dup_mat_names.append(mn)
        seen_mat_names.add(mn)
    mr_mats = [m.get("name", "") for m in mats if m.get("pbrMetallicRoughness", {}).get("metallicRoughnessTexture") is not None]
    sheen_mats = [m.get("name", "") for m in mats if "KHR_materials_sheen" in (m.get("extensions") or {})]
    legacy_match = None
    if legacy_path and legacy_path.is_file():
        with open(legacy_path, "rb") as f:
            f.read(12)
            lclen, _ = struct.unpack("<I4s", f.read(8))
            lj = json.loads(f.read(lclen))
        lnodes = lj.get("nodes", [])
        ljoints = [lnodes[i].get("name", "") for i in lj["skins"][0]["joints"]] if lj.get("skins") else []
        legacy_match = (joints == ljoints)
    bad_nodes = [n.get("name", "") for n in nodes if any(t in n.get("name", "").lower() for t in ("_tmp", "cushion", "ctrl_"))]
    bad_meshes = [m.get("name", "") for m in meshes if any(t in m.get("name", "").lower() for t in ("_tmp", "cushion"))]
    return {
        "glb_path": str(glb_path),
        "bytes": glb_path.stat().st_size,
        "mb": round(glb_path.stat().st_size / (1024 * 1024), 2),
        "sha256": hashlib.sha256(glb_path.read_bytes()).hexdigest(),
        "skins": len(skins),
        "joint_count": len(joints),
        "has_headtop_end": has_headtop,
        "matches_legacy_53": legacy_match,
        "meshes": len(meshes),
        "primitives": prims,
        "materials": len(mats),
        "occlusion_texture_mats": len(occ_mats),
        "occlusion_texcoords": occ_tc_hist,
        "duplicate_material_names": dup_mat_names,
        "metallic_roughness_texture_mats": len(mr_mats),
        "sheen_materials": sheen_mats,
        "bad_nodes": bad_nodes,
        "bad_meshes": bad_meshes,
        "extensions_required": j.get("extensionsRequired", []),
        "extensions_used": j.get("extensionsUsed", []),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hero-dir", required=True)
    ap.add_argument("--runtime-glb", required=True)
    ap.add_argument("--legacy-glb", default=None)
    ap.add_argument("--render-front", required=True)
    ap.add_argument("--render-neutral", default=None)
    ap.add_argument("--render-beauty", default=None)
    ap.add_argument("--threejs-front", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    hdir = Path(args.hero_dir)
    ref_front = _load_rgba_u8(hdir / "refs" / "front.jpg")[..., :3]
    rnd_front = _load_rgba_u8(Path(args.render_front))

    ref_m = _segment_ref_mask(ref_front)
    rnd_m = _segment_render_mask(rnd_front)

    rm512, _ = _crop_and_norm_mask(ref_m, 512)
    gm512, _ = _crop_and_norm_mask(rnd_m, 512)
    inter = int(np.sum(rm512 & gm512))
    union = int(np.sum(rm512 | gm512))
    mask_iou = inter / max(1, union)

    # Regional silhouette IoUs (body core excludes outstretched arms x < 160 or x > 352)
    def _reg_iou(sy: slice, sx: slice, clear_core: bool = False) -> float:
        a = rm512[sy, sx].copy()
        b = gm512[sy, sx].copy()
        if clear_core:
            a[:, 160:352] = False
            b[:, 160:352] = False
        return float(np.sum(a & b) / max(1, int(np.sum(a | b))))

    body_core_iou = _reg_iou(slice(0, 512), slice(160, 352))
    head_helmet_iou = _reg_iou(slice(16, 112), slice(180, 332))
    torso_vest_iou = _reg_iou(slice(112, 260), slice(165, 347))
    legs_boots_iou = _reg_iou(slice(260, 496), slice(155, 357))
    arms_only_iou = _reg_iou(slice(80, 190), slice(0, 512), clear_core=True)

    rb = _boundary_band(rm512, radius=10)
    gb = _boundary_band(gm512, radius=10)
    b_iou = int(np.sum(rb & gb)) / max(1, int(np.sum(rb | gb)))

    # Perceptual / Sharpness / Color on normalized 512x512 foreground crops
    r_rgb = _crop_rgb_to_box(ref_front, ref_m, 512)
    g_rgb = _crop_rgb_to_box(rnd_front[..., :3], rnd_m, 512)
    r_gray, g_gray = _luma(r_rgb), _luma(g_rgb)

    ssim_fg = _ssim_gray(r_gray, g_gray)
    edge_cos = _edge_cosine(r_gray, g_gray)

    # Beauty crop (falls back to --render-neutral, then --render-front)
    beauty_path = None
    if args.render_beauty and Path(args.render_beauty).is_file():
        beauty_path = Path(args.render_beauty)
    elif args.render_neutral and Path(args.render_neutral).is_file():
        beauty_path = Path(args.render_neutral)
    if beauty_path is not None:
        bf = _load_rgba_u8(beauty_path)
        bm = _segment_render_mask(bf)
        b_rgb = _crop_rgb_to_box(bf[..., :3], bm, 512)
    else:
        b_rgb = g_rgb

    # 32-bin foreground RGB histogram cosine similarity
    fg_r = r_rgb[rm512]
    fg_g = b_rgb[gm512]
    hist_sims = []
    if len(fg_r) > 0 and len(fg_g) > 0:
        for c in range(3):
            h1, _ = np.histogram(fg_r[:, c], bins=32, range=(0, 256), density=True)
            h2, _ = np.histogram(fg_g[:, c], bins=32, range=(0, 256), density=True)
            hist_sims.append(float(np.dot(h1, h2) / (np.linalg.norm(h1) * np.linalg.norm(h2) + 1e-8)))
    fg_color_hist_cosine = float(np.mean(hist_sims)) if hist_sims else 0.0

    b_gray = _luma(b_rgb)
    body_core_ssim_90mm = _ssim_gray(r_gray[:, 160:352], b_gray[:, 160:352])
    body_core_edge_cos_90mm = _edge_cosine(r_gray[:, 160:352], b_gray[:, 160:352])

    # 4 crop Modified Laplacian sharpness ratios (face, chest, left/right sleeves, legs)
    crops = {
        "face": (slice(16, 108), slice(200, 312)),
        "chest_rig": (slice(108, 224), slice(180, 332)),
        "sleeves": (slice(100, 175), slice(60, 190)),
        "legs": (slice(245, 450), slice(165, 345)),
    }
    sharp = {}
    for cname, (sy, sx) in crops.items():
        sr = _modified_laplacian(r_gray[sy, sx])
        sg = _modified_laplacian(g_gray[sy, sx])
        sharp[cname] = round(sg / max(1e-6, sr), 3)

    # Per-zone CIEDE2000 ΔE*00 (use neutral render if provided!)
    cmp_rgb = g_rgb
    if args.render_neutral and Path(args.render_neutral).is_file():
        nf = _load_rgba_u8(Path(args.render_neutral))
        nm = _segment_render_mask(nf)
        cmp_rgb = _crop_rgb_to_box(nf[..., :3], nm, 512)
    r_lab = _srgb_to_lab(r_rgb)
    c_lab = _srgb_to_lab(cmp_rgb)
    zone_de = {}
    for cname, (sy, sx) in crops.items():
        fg_sel = rm512[sy, sx]
        if int(fg_sel.sum()) < 20:
            continue
        # Compare median zone color ΔE*00 (robust against tiny pose differences)
        m1 = np.median(r_lab[sy, sx][fg_sel], axis=0, keepdims=True)
        m2 = np.median(c_lab[sy, sx][fg_sel], axis=0, keepdims=True)
        zone_de[cname] = round(_ciede2000_mean(m1, m2), 2)

    # Gate 6: Binary GLB inspection
    g6 = _inspect_glb_binary(Path(args.runtime_glb), Path(args.legacy_glb) if args.legacy_glb else None)

    # Gate 7: Three.js NeutralToneMapping vs Blender Khronos PBR Neutral parity
    g7 = None
    if args.threejs_front and Path(args.threejs_front).is_file() and args.render_neutral and Path(args.render_neutral).is_file():
        tf = _load_rgba_u8(Path(args.threejs_front))[..., :3]
        nf = _load_rgba_u8(Path(args.render_neutral))[..., :3]
        if tf.shape != nf.shape:
            tf = _resize_nn(tf, nf.shape[0], nf.shape[1])
        tg, ng = _luma(tf), _luma(nf)
        t_ssim = _ssim_gray(ng, tg)
        # Pixel ΔE*00 sampled on central hero strip
        c1 = _srgb_to_lab(nf[80:-40:4, 220:-220:4]).reshape(-1, 3)
        c2 = _srgb_to_lab(tf[80:-40:4, 220:-220:4]).reshape(-1, 3)
        g7 = {
            "threejs_image": str(args.threejs_front),
            "blender_neutral_image": str(args.render_neutral),
            "ssim_vs_blender_neutral": round(t_ssim, 4),
            "delta_e2000_center": round(_ciede2000_mean(c1, c2), 2),
        }

    # Weighted composite summary (body-core silhouette 30% + color palette 25% + micro-sharpness 25% + Three.js parity 20%)
    sharp_clamped = float(np.mean([min(1.0, max(0.0, v)) for v in sharp.values()])) if sharp else 0.0
    parity_ssim = float(g7["ssim_vs_blender_neutral"]) if g7 else float(body_core_ssim_90mm)
    composite_body_fidelity_pct = (
        0.30 * body_core_iou
        + 0.25 * fg_color_hist_cosine
        + 0.25 * sharp_clamped
        + 0.20 * parity_ssim
    ) * 100.0

    report = {
        "hero_dir": str(hdir),
        "gate1_silhouette": {
            "mask_iou": round(mask_iou, 4),
            "boundary_iou": round(b_iou, 4),
            "body_core_iou": round(body_core_iou, 4),
            "head_helmet_iou": round(head_helmet_iou, 4),
            "torso_vest_iou": round(torso_vest_iou, 4),
            "legs_boots_iou": round(legs_boots_iou, 4),
            "arms_only_iou": round(arms_only_iou, 4),
            "target_mask_iou": 0.90,
            "target_boundary_iou": 0.72,
            "target_body_core_iou": 0.80,
        },
        "gate2_3_perceptual": {
            "fg_ssim": round(ssim_fg, 4),
            "edge_cosine": round(edge_cos, 4),
            "face_edge_cosine": round(_edge_cosine(r_gray[16:108, 200:312], g_gray[16:108, 200:312]), 4),
            "fg_color_hist_cosine": round(fg_color_hist_cosine, 4),
            "body_core_ssim_90mm": round(body_core_ssim_90mm, 4),
            "body_core_edge_cos_90mm": round(body_core_edge_cos_90mm, 4),
            "beauty_source": str(beauty_path) if beauty_path else str(args.render_front),
        },
        "gate4_micro_sharpness_ratio": sharp,
        "gate5_zone_delta_e2000": zone_de,
        "gate6_glb": g6,
        "gate7_threejs_parity": g7,
        "composite_body_fidelity_pct": round(composite_body_fidelity_pct, 1),
        "composite_formula": "30% body_core_iou + 25% fg_color_hist_cosine + 25% mean_clamped_sharpness + 20% threejs_parity_ssim",
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
