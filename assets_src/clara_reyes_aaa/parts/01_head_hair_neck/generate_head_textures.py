"""Vectorized NumPy 2K PBR skin, subtle grime/blood smudge, scalp hair base, eye, feathered brow/lash & 1K hair-strand card generator.

Runs inside Blender 5.3.1's bundled Python 3.13 (NumPy 2.3.4, zero PIL dependency).
Paints head/neck skin strictly in 3D world coordinates rasterized onto the repacked UV layout —
zero 2D photo projection onto curved 3D geometry, zero UV seam breaks!
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Tuple

import bpy
import numpy as np


def _save_rgba_png(arr: np.ndarray, path: Path, colorspace: str = "sRGB") -> Path:
    """Save float32 RGBA array shape (H, W, 4) in [0,1], row 0 = TOP (v=1), via Blender Image API."""
    h, w, c = arr.shape
    assert c == 4, f"Expected RGBA, got {arr.shape}"
    flipped = np.flipud(np.clip(arr, 0.0, 1.0)).astype(np.float32)
    img = bpy.data.images.new(name=f"_tmp_{path.stem}", width=w, height=h, alpha=True, float_buffer=False)
    try:
        img.colorspace_settings.name = colorspace
        img.pixels.foreach_set(flipped.ravel())
        img.filepath_raw = str(path)
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)
    return path


def _load_image_topdown(path: Path) -> np.ndarray:
    """Load an image via Blender as float32 RGBA (H, W, 4) raw values, row 0 = TOP (v=1)."""
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = img.size[0], img.size[1]
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        arr = buf.reshape((h, w, 4))
        return np.flipud(arr).copy()
    finally:
        bpy.data.images.remove(img)


def _sample_bilinear(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w, _ = tex.shape
    fx = np.clip(u, 0.0, 1.0) * (w - 1)
    fy = np.clip(1.0 - v, 0.0, 1.0) * (h - 1)
    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (fx - x0)[..., None]
    wy = (fy - y0)[..., None]
    c00 = tex[y0, x0]
    c10 = tex[y0, x1]
    c01 = tex[y1, x0]
    c11 = tex[y1, x1]
    return (c00 * (1.0 - wx) + c10 * wx) * (1.0 - wy) + (c01 * (1.0 - wx) + c11 * wx) * wy


def _hash3(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int = 0) -> np.ndarray:
    n = (
        ix.astype(np.int64) * 374761393
        + iy.astype(np.int64) * 668265263
        + iz.astype(np.int64) * 2147483647
        + seed * 1442695041
    )
    n = (n ^ (n >> 13)) * 1274126177
    n = n ^ (n >> 16)
    return ((n & 0x7FFFFFFF).astype(np.float32)) / float(0x7FFFFFFF)


def _value_noise_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray, freq: float, seed: int = 0) -> np.ndarray:
    px = x * freq
    py = y * freq
    pz = z * freq
    ix = np.floor(px).astype(np.int32)
    iy = np.floor(py).astype(np.int32)
    iz = np.floor(pz).astype(np.int32)
    fx = px - ix
    fy = py - iy
    fz = pz - iz
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    uz = fz * fz * (3.0 - 2.0 * fz)

    c000 = _hash3(ix, iy, iz, seed)
    c100 = _hash3(ix + 1, iy, iz, seed)
    c010 = _hash3(ix, iy + 1, iz, seed)
    c110 = _hash3(ix + 1, iy + 1, iz, seed)
    c001 = _hash3(ix, iy, iz + 1, seed)
    c101 = _hash3(ix + 1, iy, iz + 1, seed)
    c011 = _hash3(ix, iy + 1, iz + 1, seed)
    c111 = _hash3(ix + 1, iy + 1, iz + 1, seed)

    x00 = c000 + (c100 - c000) * ux
    x10 = c010 + (c110 - c010) * ux
    x01 = c001 + (c101 - c001) * ux
    x11 = c011 + (c111 - c011) * ux
    xy0 = x00 + (x10 - x00) * uy
    xy1 = x01 + (x11 - x01) * uy
    return xy0 + (xy1 - xy0) * uz


def _fbm3(x: np.ndarray, y: np.ndarray, z: np.ndarray, base_freq: float, octaves: int = 3, seed: int = 1) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float32)
    amp = 0.5
    norm = 0.0
    freq = base_freq
    for i in range(octaves):
        out += amp * _value_noise_3d(x, y, z, freq, seed=seed + i * 31)
        norm += amp
        amp *= 0.5
        freq *= 2.07
    return out / norm


def _smoothstep(edge0: float | np.ndarray, edge1: float | np.ndarray, x: np.ndarray) -> np.ndarray:
    denom = np.maximum(np.abs(edge1 - edge0), 1e-6)
    t = np.clip((x - edge0) / np.where(edge1 >= edge0, denom, -denom), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _dilate_rgba(img: np.ndarray, mask: np.ndarray, iterations: int = 12) -> np.ndarray:
    out = img.copy()
    valid = mask.copy()
    for _ in range(iterations):
        pad_v = np.pad(valid.astype(np.float32), 1, mode="constant", constant_values=0.0)
        pad_c = np.pad(out * valid[..., None], ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)
        n_sum = pad_v[:-2, 1:-1] + pad_v[2:, 1:-1] + pad_v[1:-1, :-2] + pad_v[1:-1, 2:]
        c_sum = pad_c[:-2, 1:-1] + pad_c[2:, 1:-1] + pad_c[1:-1, :-2] + pad_c[1:-1, 2:]
        fill = (~valid) & (n_sum > 0.0)
        if not np.any(fill):
            break
        out[fill] = c_sum[fill] / n_sum[fill][..., None]
        valid[fill] = True
    return out


def _hex_srgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def _draw_smooth_stroke(
    canvas: np.ndarray,
    pts_x: np.ndarray,
    pts_y: np.ndarray,
    radii: np.ndarray,
    col: np.ndarray,
    alpha_arr: np.ndarray,
    height_canvas: np.ndarray | None = None,
    height_val: float = 0.0,
) -> None:
    """Rasterize a smooth continuous tapered polyline using exact capsule segment SDF (zero beads/dots!)."""
    h, w, _ = canvas.shape
    pad = float(radii.max()) + 1.5
    x0 = max(2, int(math.floor(float(pts_x.min()) - pad)))
    x1 = min(w - 3, int(math.ceil(float(pts_x.max()) + pad)))
    y0 = max(2, int(math.floor(float(pts_y.min()) - pad)))
    y1 = min(h - 3, int(math.ceil(float(pts_y.max()) + pad)))
    if x1 <= x0 or y1 <= y0:
        return
    gx = np.arange(x0, x1 + 1, dtype=np.float32)[None, :]
    gy = np.arange(y0, y1 + 1, dtype=np.float32)[:, None]

    best_a = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.float32)
    best_h = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.float32) if height_canvas is not None else None
    for k in range(len(pts_x) - 1):
        ax, ay = float(pts_x[k]), float(pts_y[k])
        bx, by = float(pts_x[k + 1]), float(pts_y[k + 1])
        vx, vy = bx - ax, by - ay
        vlen2 = vx * vx + vy * vy
        if vlen2 < 1e-6:
            continue
        t = np.clip(((gx - ax) * vx + (gy - ay) * vy) / vlen2, 0.0, 1.0)
        dx = gx - (ax + t * vx)
        dy = gy - (ay + t * vy)
        dist = np.sqrt(dx * dx + dy * dy)
        r = float(radii[k]) * (1.0 - t) + float(radii[k + 1]) * t
        al = float(alpha_arr[k]) * (1.0 - t) + float(alpha_arr[k + 1]) * t
        cov = np.clip((r + 0.65 - dist) / 1.3, 0.0, 1.0) * al
        best_a = np.maximum(best_a, cov)
        if best_h is not None:
            prof = np.sqrt(np.clip(1.0 - (dist / np.maximum(r + 0.4, 0.5)) ** 2, 0.0, 1.0)) * cov
            best_h = np.maximum(best_h, prof * height_val)

    dst_a = canvas[y0 : y1 + 1, x0 : x1 + 1, 3]
    out_a = best_a + dst_a * (1.0 - best_a)
    safe = np.maximum(out_a, 1e-6)
    for ch in range(3):
        dst_c = canvas[y0 : y1 + 1, x0 : x1 + 1, ch]
        canvas[y0 : y1 + 1, x0 : x1 + 1, ch] = (float(col[ch]) * best_a + dst_c * dst_a * (1.0 - best_a)) / safe
    canvas[y0 : y1 + 1, x0 : x1 + 1, 3] = out_a
    if height_canvas is not None and best_h is not None:
        sub_h = height_canvas[y0 : y1 + 1, x0 : x1 + 1]
        height_canvas[y0 : y1 + 1, x0 : x1 + 1] = np.maximum(sub_h, best_h)


def _height_to_opengl_normal(height_img: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Convert scalar heightfield (row 0 = top / v=1) into OpenGL +Y tangent-space normal RGBA in [0,1]."""
    dh_du = np.gradient(height_img, axis=1)
    dh_dv = -np.gradient(height_img, axis=0)
    tnx = -dh_du * strength
    tny = -dh_dv * strength
    tnz = np.ones_like(tnx)
    tlen = np.sqrt(tnx * tnx + tny * tny + tnz * tnz) + 1e-8
    tnx /= tlen
    tny /= tlen
    tnz /= tlen
    out = np.empty((*height_img.shape, 4), dtype=np.float32)
    out[..., 0] = np.clip(0.5 + 0.5 * tnx, 0.0, 1.0)
    out[..., 1] = np.clip(0.5 + 0.5 * tny, 0.0, 1.0)
    out[..., 2] = np.clip(0.5 + 0.5 * tnz, 0.0, 1.0)
    out[..., 3] = 1.0
    return out


def _generate_hair_strand_maps(out_dir: Path, size: int = 1024, hair_hex: str = "#45362C") -> Dict[str, object]:
    """Generate crisp 1K PBR dark-chestnut hair card maps (albedo RGBA RGB-bled, alpha, OpenGL +Y normal, roughness).

    Convention: V=0 (bottom) = ROOT anchored on scalp/bun, V=1 (top) = wispy tapered TIP.
    """
    rng = np.random.default_rng(9107)
    base_col = _hex_srgb(hair_hex)  # #45362C ~ (0.271, 0.212, 0.173)
    # Rich luminous dark-chestnut palette (prevents stacked card self-shadowing from crushing bun to black!)
    root_dark = base_col * np.array([0.48, 0.45, 0.42], dtype=np.float32)
    mid_chest = base_col * np.array([0.84, 0.74, 0.65], dtype=np.float32)
    warm_bronze = base_col * np.array([1.18, 0.98, 0.80], dtype=np.float32)
    highlight_tip = base_col * np.array([1.38, 1.16, 0.94], dtype=np.float32)

    canvas = np.zeros((size, size, 4), dtype=np.float32)
    hfield = np.zeros((size, size), dtype=np.float32)
    rfield = np.full((size, size), 0.58, dtype=np.float32)

    # Build 5 organic airy sub-clumps with clean transparent gaps all the way from root->tip (ZERO solid rectangular block!)
    clump_centers = [0.18, 0.34, 0.50, 0.66, 0.82]
    for ci, uc in enumerate(clump_centers):
        # Soft narrow clump core (~24 thin strands)
        n_c = 58
        c_drift = float(rng.uniform(-0.04, 0.04))
        c_wave_ph = float(rng.uniform(0.0, math.pi * 2.0))
        c_max_v = float(rng.uniform(0.68, 0.96)) * (0.78 if ci in (0, 4) else 1.0)
        for j in range(n_c):
            u0 = uc + float(rng.normal(0.0, 0.036))
            u0 = max(0.06, min(0.94, u0))
            is_fly = rng.random() < 0.25
            len_v = float(rng.uniform(0.50, c_max_v)) if not is_fly else float(rng.uniform(0.72, 0.97))
            drift = c_drift + (float(rng.uniform(-0.055, 0.055)) if is_fly else float(rng.uniform(-0.022, 0.022)))
            wave_amp = float(rng.uniform(0.005, 0.018)) if is_fly else float(rng.uniform(0.002, 0.009))
            wave_freq = float(rng.uniform(1.0, 2.2))
            ts = np.linspace(0.0, 1.0, 16, dtype=np.float32)
            us = np.clip(u0 + drift * (ts ** 1.35) + wave_amp * np.sin(ts * math.pi * wave_freq + c_wave_ph), 0.02, 0.98)
            vs = ts * len_v
            pxs = us * (size - 1)
            pys = (1.0 - vs) * (size - 1)

            thick = float(rng.uniform(0.9, 1.9)) if is_fly else float(rng.uniform(1.3, 2.5))
            radii = thick * (1.0 - 0.86 * (ts ** 1.15))
            # Soft root AND tip fade per individual hair strand
            root_f = _smoothstep(0.0, 0.14, ts)
            tip_f = 1.0 - np.power(np.clip((ts - 0.42) / 0.58, 0.0, 1.0), 1.25)
            alpha_base = float(rng.uniform(0.68, 0.95)) if not is_fly else float(rng.uniform(0.52, 0.82))
            alphas = alpha_base * root_f * tip_f

            pick = rng.random()
            if pick < 0.34:
                col = root_dark * float(rng.uniform(0.86, 1.22))
                r_val = float(rng.uniform(0.54, 0.66))
            elif pick < 0.78:
                col = mid_chest * float(rng.uniform(0.84, 1.16))
                r_val = float(rng.uniform(0.48, 0.60))
            elif pick < 0.93:
                col = warm_bronze * float(rng.uniform(0.86, 1.12))
                r_val = float(rng.uniform(0.45, 0.55))
            else:
                col = highlight_tip * float(rng.uniform(0.88, 1.08))
                r_val = float(rng.uniform(0.44, 0.52))

            _draw_smooth_stroke(canvas, pxs, pys, radii, np.clip(col, 0.02, 0.72), alphas, hfield, float(rng.uniform(0.55, 0.92)))

            pad = int(math.ceil(thick)) + 1
            for k in range(0, len(pxs), 2):
                cx, cy = int(round(float(pxs[k]))), int(round(float(pys[k])))
                rfield[max(0, cy - pad) : min(size, cy + pad + 1), max(0, cx - pad) : min(size, cx + pad + 1)] = (
                    0.65 * rfield[max(0, cy - pad) : min(size, cy + pad + 1), max(0, cx - pad) : min(size, cx + pad + 1)]
                    + 0.35 * r_val
                )

    v_grid = np.linspace(1.0, 0.0, size, dtype=np.float32)[:, None]
    root_ao = 0.74 + 0.26 * _smoothstep(0.0, 0.22, v_grid)
    shaft_glow = 1.0 + 0.14 * np.exp(-((v_grid - 0.50) / 0.24) ** 2)
    canvas[..., :3] = np.clip(canvas[..., :3] * root_ao[..., None] * shaft_glow[..., None], 0.0, 1.0)

    alpha_raw = canvas[..., 3].copy()
    u_g1 = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v_g1 = np.linspace(1.0, 0.0, size, dtype=np.float32)[:, None]
    root_soft = _smoothstep(0.02, 0.27, v_g1)
    tip_soft = _smoothstep(0.99, 0.68, v_g1)
    side_soft = _smoothstep(0.03, 0.17, u_g1) * _smoothstep(0.97, 0.83, u_g1)
    alpha_raw = np.clip(alpha_raw * root_soft * tip_soft * side_soft, 0.0, 1.0)
    alpha_raw[:5, :] = 0.0
    alpha_raw[-5:, :] = 0.0
    alpha_raw[:, :5] = 0.0
    alpha_raw[:, -5:] = 0.0
    opaque_mask = alpha_raw > 0.06

    alb_bled = _dilate_rgba(np.dstack([canvas[..., :3], np.ones((size, size), dtype=np.float32)]), opaque_mask, iterations=18)
    alb_out = np.dstack([np.clip(alb_bled[..., :3], 0.02, 0.72), np.clip(alpha_raw, 0.0, 1.0)])
    alb_path = _save_rgba_png(alb_out, out_dir / "hair_strand_albedo.png", colorspace="sRGB")

    alpha_rgb = np.clip(alpha_raw, 0.0, 1.0)
    alpha_out = np.dstack([alpha_rgb, alpha_rgb, alpha_rgb, np.ones((size, size), dtype=np.float32)])
    alpha_path = _save_rgba_png(alpha_out, out_dir / "hair_strand_alpha.png", colorspace="Non-Color")

    u_grid = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    bundle_h = 0.16 * np.sin(u_grid * math.pi * 12.0) + 0.09 * np.cos(u_grid * math.pi * 27.0 + v_grid * 1.2)
    h_tot = hfield * 0.90 + bundle_h * (alpha_raw > 0.05)
    nrm_out = _height_to_opengl_normal(h_tot, strength=1.55)
    nrm_out = _dilate_rgba(nrm_out, opaque_mask, iterations=10)
    nrm_out[..., 3] = 1.0
    nrm_path = _save_rgba_png(nrm_out, out_dir / "hair_strand_normal.png", colorspace="Non-Color")

    r_tip = np.clip(rfield + 0.12 + 0.08 * _smoothstep(0.75, 1.0, v_grid) + 0.05 * (1.0 - _smoothstep(0.0, 0.20, v_grid)), 0.58, 0.78)
    r_out = np.dstack([r_tip, r_tip, r_tip, np.ones((size, size), dtype=np.float32)])
    r_out = _dilate_rgba(r_out, opaque_mask, iterations=10)
    r_out[..., 3] = 1.0
    r_path = _save_rgba_png(r_out, out_dir / "hair_strand_roughness.png", colorspace="Non-Color")

    # Seamless rich dark-chestnut matte scalp & inner bun core texture (zero gelled plastic sheen!)
    cap_canvas = np.zeros((size, size, 4), dtype=np.float32)
    cap_canvas[..., :3] = root_dark * 1.12
    cap_canvas[..., 3] = 1.0
    cap_h = np.zeros((size, size), dtype=np.float32)
    cap_rng = np.random.default_rng(3319)
    for _ in range(1800):
        u0 = float(cap_rng.uniform(0.0, 1.0))
        drift = float(cap_rng.uniform(-0.018, 0.018))
        amp = float(cap_rng.uniform(0.001, 0.005))
        ph = float(cap_rng.uniform(0.0, math.pi * 2.0))
        ts = np.linspace(0.0, 1.0, 12, dtype=np.float32)
        us = (u0 + drift * ts + amp * np.sin(ts * math.pi * 2.0 + ph)) % 1.0
        vs = ts
        pxs = us * (size - 1)
        pys = (1.0 - vs) * (size - 1)
        radii = float(cap_rng.uniform(1.2, 2.8)) * np.ones_like(ts)
        alphas = float(cap_rng.uniform(0.35, 0.72)) * np.ones_like(ts)
        pk = cap_rng.random()
        if pk < 0.36:
            col = root_dark * float(cap_rng.uniform(0.88, 1.18))
        elif pk < 0.84:
            col = mid_chest * float(cap_rng.uniform(0.82, 1.14))
        else:
            col = warm_bronze * float(cap_rng.uniform(0.84, 1.06))
        _draw_smooth_stroke(cap_canvas, pxs, pys, radii, np.clip(col, 0.02, 0.65), alphas, cap_h, float(cap_rng.uniform(0.45, 0.85)))

    cap_root_ao = 0.78 + 0.22 * _smoothstep(0.0, 0.18, v_grid)
    cap_mid = 1.0 + 0.08 * np.exp(-((v_grid - 0.54) / 0.28) ** 2)
    cap_canvas[..., :3] = np.clip(cap_canvas[..., :3] * cap_root_ao[..., None] * cap_mid[..., None], 0.02, 0.65)
    cap_canvas[..., 3] = 1.0
    cap_alb_path = _save_rgba_png(cap_canvas, out_dir / "hair_cap_albedo.png", colorspace="sRGB")

    cap_nrm = _height_to_opengl_normal(cap_h * 0.90 + 0.12 * np.sin(u_grid * math.pi * 24.0), strength=1.55)
    cap_nrm_path = _save_rgba_png(cap_nrm, out_dir / "hair_cap_normal.png", colorspace="Non-Color")

    cap_r_vals = np.clip(0.74 + 0.10 * (1.0 - np.clip(cap_h, 0.0, 1.0)) + 0.04 * (1.0 - _smoothstep(0.0, 0.16, v_grid)), 0.72, 0.86)
    cap_r_out = np.dstack([cap_r_vals, cap_r_vals, cap_r_vals, np.ones((size, size), dtype=np.float32)])
    cap_r_path = _save_rgba_png(cap_r_out, out_dir / "hair_cap_roughness.png", colorspace="Non-Color")

    n_act = nrm_out[opaque_mask, :3] * 255.0
    return {
        "hair_strand_albedo": str(alb_path),
        "hair_strand_alpha": str(alpha_path),
        "hair_strand_normal": str(nrm_path),
        "hair_strand_roughness": str(r_path),
        "hair_cap_albedo": str(cap_alb_path),
        "hair_cap_normal": str(cap_nrm_path),
        "hair_cap_roughness": str(cap_r_path),
        "hair_strand_normal_mean_rgb": [round(float(n_act[:, i].mean()), 1) for i in range(3)],
        "hair_strand_normal_std_rgb": [round(float(n_act[:, i].std()), 2) for i in range(3)],
        "hair_strand_opaque_pct": round(100.0 * float(opaque_mask.sum()) / float(size * size), 1),
    }


def _generate_eyebrow_texture(path: Path, width: int = 1024, height: int = 512) -> Path:
    """Paint ~820 feathered dark espresso-brown female brow hairs with visible skin micro-gaps (zero marker bar!)."""
    rng = np.random.default_rng(6421)
    canvas = np.zeros((height, width, 4), dtype=np.float32)

    n_hairs = 1180
    for _ in range(n_hairs):
        u0 = float(rng.beta(1.55, 2.00)) * 0.90 + 0.03
        if u0 > 0.74 and rng.random() > (1.0 - (u0 - 0.74) / 0.24) * 0.86:
            continue
        if u0 < 0.11 and rng.random() > (u0 / 0.11) * 0.76 + 0.24:
            continue

        # Expressive confident feminine arch matching Clara refs/front.jpg
        arch_v = (
            0.43
            + 0.145 * math.sin(min(1.0, u0 / 0.90) * math.pi * 0.82)
            - 0.020 * (1.0 - min(1.0, u0 / 0.20))
            - 0.145 * max(0.0, u0 - 0.58) ** 1.20 * 1.85
        )
        in_env = 0.82 + 0.28 * min(1.0, u0 / 0.20)
        out_env = max(0.24, 1.0 - 0.76 * (max(0.0, u0 - 0.36) / 0.60) ** 1.15)
        half_b = 0.315 * in_env * out_env

        is_stray = rng.random() < 0.08
        spread_sigma = half_b * (0.60 if is_stray else 0.42)
        v0 = arch_v + float(np.clip(rng.normal(0.0, spread_sigma), -half_b * (1.15 if is_stray else 0.96), half_b * (1.15 if is_stray else 0.96)))

        t_inner = max(0.0, min(1.0, (0.24 - u0) / 0.22))
        t_outer = max(0.0, min(1.0, (u0 - 0.52) / 0.40))
        rel_v = (v0 - arch_v) / max(half_b, 0.04)
        ang_inner = rng.uniform(0.90, 1.28)
        ang_mid = -0.32 * rel_v + rng.uniform(0.08, 0.26)
        ang_out = -0.22 * rel_v - rng.uniform(0.20, 0.44)
        ang = t_inner * ang_inner + (1.0 - t_inner) * ((1.0 - t_outer) * ang_mid + t_outer * ang_out)
        ang += rng.uniform(-0.08, 0.08)

        length = rng.uniform(0.072, 0.132) * (0.85 + 0.22 * (1.0 - u0 * 0.52))
        curv = rng.uniform(-0.20, 0.12)
        thick_root = rng.uniform(1.65, 3.15) * (0.76 if is_stray else 1.0)

        pick = rng.random()
        if pick < 0.30:
            col = np.array([0.21, 0.155, 0.115], dtype=np.float32) * rng.uniform(0.88, 1.22)
        else:
            col = np.array([0.095, 0.068, 0.052], dtype=np.float32) * rng.uniform(0.88, 1.32)

        h_alpha = rng.uniform(0.80, 0.98) * (0.74 + 0.26 * min(1.0, u0 / 0.14))
        if is_stray:
            h_alpha *= rng.uniform(0.56, 0.80)

        ts = np.linspace(0.0, 1.0, 8, dtype=np.float32)
        us = np.clip(u0 + math.cos(ang) * length * ts, 0.015, 0.962)
        vs = np.clip(v0 + math.sin(ang) * length * ts * 1.48 + curv * (ts * ts) * 0.046, 0.03, 0.97)
        pxs = us * (width - 1)
        pys = (1.0 - vs) * (height - 1)
        tail_f = np.clip((0.960 - us) / 0.06, 0.0, 1.0)
        radii = thick_root * (1.0 - 0.82 * (ts ** 1.2)) * (0.52 + 0.48 * np.minimum(1.0, ts * 5.0))
        alphas = h_alpha * (1.0 - 0.52 * (ts ** 1.4)) * (0.48 + 0.52 * np.minimum(1.0, ts * 5.5)) * tail_f
        _draw_smooth_stroke(canvas, pxs, pys, radii, col, alphas)

    alpha_raw = canvas[..., 3].copy()
    alpha_raw[:4, :] = 0.0
    alpha_raw[-4:, :] = 0.0
    alpha_raw[:, :4] = 0.0
    alpha_raw[:, -4:] = 0.0
    bled = _dilate_rgba(np.dstack([canvas[..., :3], np.ones((height, width), dtype=np.float32)]), alpha_raw > 0.06, iterations=8)
    out = np.dstack([np.clip(bled[..., :3], 0.02, 0.90), alpha_raw])
    return _save_rgba_png(out, path, colorspace="sRGB")


def _generate_eyelash_texture(path: Path, width: int = 1024, height: int = 256) -> Path:
    """Paint silky feathered natural female upper lash-line hairs (graceful outer sweep, zero plastic bar)."""
    rng = np.random.default_rng(5113)
    canvas = np.zeros((height, width, 4), dtype=np.float32)
    u_arr = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    v_arr = np.linspace(1.0, 0.0, height, dtype=np.float32)[:, None]
    root_env = np.exp(-((v_arr - 0.12) / 0.068) ** 2) * _smoothstep(0.04, 0.16, u_arr) * _smoothstep(0.96, 0.84, u_arr)
    canvas[..., 0] = 0.065
    canvas[..., 1] = 0.046
    canvas[..., 2] = 0.036
    canvas[..., 3] = np.clip(root_env * 0.78, 0.0, 1.0)

    n_lashes = 96
    for _ in range(n_lashes):
        u0 = rng.uniform(0.06, 0.94)
        v0 = rng.uniform(0.06, 0.13)
        ang = 1.54 - 0.42 * (u0 - 0.32) + rng.uniform(-0.12, 0.12)
        length = rng.uniform(0.38, 0.70) * (0.68 + 0.44 * u0)
        curv = rng.uniform(0.05, 0.16)
        thick_root = rng.uniform(1.8, 3.0)
        col = np.array([0.058, 0.042, 0.033], dtype=np.float32) * rng.uniform(0.75, 1.25)

        ts = np.linspace(0.0, 1.0, 6, dtype=np.float32)
        us = np.clip(u0 + math.cos(ang) * length * ts * 0.30, 0.015, 0.985)
        vs = np.clip(v0 + math.sin(ang) * length * ts - curv * (ts * ts) * 0.12, 0.03, 0.97)
        pxs = us * (width - 1)
        pys = (1.0 - vs) * (height - 1)
        radii = thick_root * (1.0 - 0.88 * (ts ** 1.15))
        alphas = 0.90 * (1.0 - 0.40 * (ts ** 1.5))
        _draw_smooth_stroke(canvas, pxs, pys, radii, col, alphas)

    alpha_raw = canvas[..., 3].copy()
    alpha_raw[:4, :] = 0.0
    alpha_raw[-4:, :] = 0.0
    alpha_raw[:, :4] = 0.0
    alpha_raw[:, -4:] = 0.0
    bled = _dilate_rgba(np.dstack([canvas[..., :3], np.ones((height, width), dtype=np.float32)]), alpha_raw > 0.06, iterations=8)
    out = np.dstack([np.clip(bled[..., :3], 0.02, 0.80), alpha_raw])
    return _save_rgba_png(out, path, colorspace="sRGB")


def generate_all_head_textures(
    out_dir: Path,
    uv_pos: np.ndarray,
    uv_nrm: np.ndarray,
    uv_hm08: np.ndarray,
    uv_mask: np.ndarray,
    mpfb_skin_path: Path,
    mpfb_eye_path: Path,
    landmarks: Dict[str, Tuple[float, float, float]],
    skin_hex: str = "#C39176",
    hair_hex: str = "#45362C",
    blood_hex: str = "#654D40",
) -> Dict[str, object]:
    """Generate all PBR PNG textures for 01_head_hair_neck and return QA stats."""
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = uv_mask.shape
    ys_idx, xs_idx = np.nonzero(uv_mask)

    px = uv_pos[ys_idx, xs_idx, 0].astype(np.float32)
    py = uv_pos[ys_idx, xs_idx, 1].astype(np.float32)
    pz = uv_pos[ys_idx, xs_idx, 2].astype(np.float32)
    ax = np.abs(px)
    nx = uv_nrm[ys_idx, xs_idx, 0].astype(np.float32)
    nz = uv_nrm[ys_idx, xs_idx, 2].astype(np.float32)
    u0 = uv_hm08[ys_idx, xs_idx, 0].astype(np.float32)
    v0 = uv_hm08[ys_idx, xs_idx, 1].astype(np.float32)

    nose_y, nose_z = landmarks.get("nose_tip", (0.0, -0.132, 1.553))[1:]
    eye_x = abs(landmarks.get("eye_L", (0.0308, -0.090, 1.586))[0])
    eye_z = landmarks.get("eye_L", (0.0308, -0.090, 1.586))[2]
    mouth_z = landmarks.get("mouth_mid", (0.0, -0.118, 1.520))[2]
    subnasale_z = landmarks.get("subnasale", (0.0, -0.121, 1.540))[2]
    brow_z = landmarks.get("brow_L", (0.029, -0.115, 1.604))[2]
    ear_cy = 0.5 * (landmarks["ear_L_min"][1] + landmarks["ear_L_max"][1])
    ear_cz = 0.5 * (landmarks["ear_L_min"][2] + landmarks["ear_L_max"][2])

    # Identify inner mouth bag & inner eye socket mucosa islands strictly inside front face
    is_mouth_interior = (u0 > 0.68) & (v0 < 0.185) & (py < -0.020)
    is_eye_socket_pink = (u0 < 0.22) & (v0 < 0.56) & (py < -0.030)
    is_internal_mucosa = is_mouth_interior | is_eye_socket_pink
    outer_skin_only = (~is_internal_mucosa).astype(np.float32)

    # 1. Sample MakeHuman CC0 female diffuse texture on original hm08 UVs
    mh_tex = _load_image_topdown(mpfb_skin_path)
    base_rgb = _sample_bilinear(mh_tex, u0, v0)[:, :3].astype(np.float32)

    # Warm Latina/Mediterranean olive-peach skin calibration matching #C39176 (under AgX - Punchy!)
    target_srgb = _hex_srgb(skin_hex)
    # Slightly richer grounded midtone so studio key light doesn't wash skin pale
    target_mid = target_srgb * np.array([0.86, 0.83, 0.78], dtype=np.float32)
    cheek_sel = (ax > 0.022) & (ax < 0.056) & (pz > eye_z - 0.048) & (pz < eye_z - 0.012) & (py < -0.068) & (~is_internal_mucosa)
    cur_med = np.median(base_rgb[cheek_sel], axis=0) if np.any(cheek_sel) else np.array([0.78, 0.61, 0.51], dtype=np.float32)
    ratio = np.clip(target_mid / np.maximum(cur_med, 0.12), 0.54, 1.18)
    skin_rgb = np.clip(base_rgb * ratio[None, :], 0.0, 1.0)

    # Multi-scale 3D skin noises (pores, mottling, freckles, combed scalp strands)
    n_macro = _fbm3(px, py, pz, 30.0, octaves=3, seed=17)
    n_med = _fbm3(px, py, pz, 96.0, octaves=3, seed=53)
    n_fine = _value_noise_3d(px, py, pz, 360.0, seed=109)
    n_pebble = _value_noise_3d(px, py, pz, 690.0, seed=167)
    n_pore = _value_noise_3d(px, py, pz, 1320.0, seed=223)

    front_mask = _smoothstep(-0.008, -0.065, py) * outer_skin_only
    mottle = (n_macro - 0.5) * 0.115 + (n_med - 0.5) * 0.072 + (n_fine - 0.5) * 0.036 + (n_pore - 0.5) * 0.022
    skin_rgb = skin_rgb * (1.0 + mottle[..., None] * outer_skin_only[..., None])

    # Subtle sunlit warmth across forehead, nose bridge, upper cheeks & neck V
    sun_zone = (
        np.exp(-((pz - (brow_z + 0.024)) / 0.030) ** 2) * front_mask * _smoothstep(0.078, 0.015, ax) * 0.58
        + np.exp(-((ax - 0.040) / 0.024) ** 2 - ((pz - (eye_z - 0.025)) / 0.016) ** 2) * front_mask * 0.55
        + np.exp(-(ax / 0.020) ** 2 - ((pz - (nose_z + 0.012)) / 0.026) ** 2) * front_mask * 0.45
    )
    sun_zone = np.clip(sun_zone, 0.0, 1.0)
    warm_tan = np.array([0.56, 0.37, 0.25], dtype=np.float32)
    skin_rgb = skin_rgb * (1.0 - 0.20 * sun_zone[..., None]) + warm_tan * (0.20 * sun_zone[..., None])

    # Delicate natural warm-brown freckles across nose bridge & upper cheekbones
    freck_zone = (
        np.exp(-(ax / 0.036) ** 2 - ((pz - (eye_z - 0.020)) / 0.018) ** 2)
        * front_mask * _smoothstep(nose_z - 0.008, nose_z + 0.010, pz)
    )
    freck_noise = _value_noise_3d(px * 1.1, py * 1.1, pz * 1.1, 1080.0, seed=311)
    freck_w = _smoothstep(0.76, 0.90, freck_noise) * freck_zone * 0.24
    skin_rgb *= (1.0 - freck_w[..., None] * np.array([0.32, 0.44, 0.50], dtype=np.float32))

    # Restrained natural capillary blush on upper cheeks, nose tip/wings, ears
    nose_red = np.exp(-(ax / 0.019) ** 2 - ((pz - (nose_z + 0.002)) / 0.016) ** 2) * _smoothstep(-0.095, -0.125, py) * outer_skin_only
    cheek_red = np.exp(-((ax - 0.038) / 0.020) ** 2 - ((pz - (eye_z - 0.024)) / 0.016) ** 2) * _smoothstep(-0.065, -0.098, py) * outer_skin_only * 0.38
    ear_red = _smoothstep(0.066, 0.082, ax) * np.exp(-((pz - ear_cz) / 0.030) ** 2) * outer_skin_only * 0.36
    red_w = np.clip((nose_red * 0.26 + cheek_red + ear_red) * (0.8 + 0.4 * n_med), 0.0, 0.48)
    cap_col = np.array([0.62, 0.28, 0.22], dtype=np.float32)
    skin_rgb = skin_rgb * (1.0 - 0.22 * red_w[..., None]) + cap_col * (0.22 * red_w[..., None])

    # Subtle orbital fatigue & upper-lid crease depth (expressive survivor doctor — NOT dark raccoon eyes!)
    undereye_d = np.sqrt(((ax - eye_x) / 0.021) ** 2 + ((pz - (eye_z - 0.0115)) / 0.0082) ** 2)
    undereye = np.exp(-undereye_d ** 2) * _smoothstep(-0.075, -0.098, py) * outer_skin_only
    upper_socket = np.exp(-(((ax - (eye_x - 0.002)) / 0.024) ** 2 + ((pz - (eye_z + 0.0095)) / 0.0082) ** 2)) * _smoothstep(-0.080, -0.100, py) * outer_skin_only
    inner_canthus = np.exp(-((ax - (eye_x - 0.016)) / 0.0075) ** 2 - ((pz - (eye_z + 0.002)) / 0.0075) ** 2) * _smoothstep(-0.082, -0.100, py) * outer_skin_only
    orbit_dark = np.clip(undereye * 0.56 + upper_socket * 0.68 + inner_canthus * 0.48, 0.0, 0.78)
    orbit_col = np.array([0.28, 0.17, 0.15], dtype=np.float32)
    skin_rgb = skin_rgb * (1.0 - 0.34 * orbit_dark[..., None]) + orbit_col * (0.34 * orbit_dark[..., None])

    # Soft subtle upper lash-root eyeliner depth along immediate lid margin so eyes pop cleanly
    lash_root = np.exp(-((pz - (eye_z + 0.0044)) / 0.0018) ** 2 - ((ax - eye_x) / 0.014) ** 2) * _smoothstep(-0.085, -0.100, py) * outer_skin_only
    skin_rgb *= (1.0 - lash_root * 0.42)[..., None]

    # Very light brow follicle shadow directly beneath Clara's arched eyebrow cards
    brow_tu = np.clip((ax - 0.0105) / 0.0445, 0.0, 1.0)
    brow_zc = (
        (eye_z + 0.0148)
        + 0.0052 * np.sin(np.clip(brow_tu / 0.90, 0.0, 1.0) * math.pi * 0.80)
        - 0.0008 * (1.0 - _smoothstep(0.0, 0.22, brow_tu))
        - 0.0046 * np.power(np.maximum(0.0, brow_tu - 0.58), 1.22) * 1.95
    )
    brow_half_h = 0.0028 * (0.78 + 0.24 * _smoothstep(0.0, 0.22, brow_tu)) * (1.0 - 0.62 * _smoothstep(0.42, 1.0, brow_tu))
    brow_root_m = (
        np.exp(-((pz - brow_zc) / np.maximum(brow_half_h, 0.0014)) ** 2)
        * _smoothstep(0.010, 0.016, ax)
        * _smoothstep(0.056, 0.040, ax)
        * _smoothstep(-0.084, -0.104, py)
        * outer_skin_only
    )
    skin_rgb = skin_rgb * (1.0 - brow_root_m[..., None] * 0.14) + np.array([0.19, 0.13, 0.10], dtype=np.float32) * (brow_root_m[..., None] * 0.14)

    # Nostril cavity AO & subnasale shadow
    nostril_occ = np.exp(-((ax - 0.0086) / 0.0048) ** 2 - ((pz - (nose_z - 0.010)) / 0.0040) ** 2) * _smoothstep(-0.108, -0.125, py) * _smoothstep(-0.15, -0.82, nz) * outer_skin_only
    subnose_occ = np.exp(-(ax / 0.017) ** 2 - ((pz - (subnasale_z + 0.0025)) / 0.0055) ** 2) * _smoothstep(-0.104, -0.123, py) * outer_skin_only * 0.42
    skin_rgb *= (1.0 - np.clip(nostril_occ * 0.80 + subnose_occ * 0.28, 0.0, 0.82))[..., None]

    # Soft feminine nasolabial crease & sculpted cheekbone hollow shadow
    nl_warp = (n_macro - 0.5) * 0.0022
    nl_x_curve = 0.0175 + np.clip((subnasale_z - pz) / 0.038, 0.0, 1.0) * 0.019 + nl_warp
    nl_mask = np.exp(-((ax - nl_x_curve) / 0.0042) ** 2) * _smoothstep(subnasale_z + 0.006, subnasale_z - 0.004, pz) * _smoothstep(mouth_z - 0.020, mouth_z - 0.004, pz) * _smoothstep(-0.080, -0.108, py) * outer_skin_only
    skin_rgb *= (1.0 - nl_mask * 0.18)[..., None]

    hollow_ao = np.exp(-((ax - 0.046) / 0.014) ** 2 - ((pz - (mouth_z + 0.022)) / 0.016) ** 2) * _smoothstep(-0.045, -0.082, py) * outer_skin_only
    skin_rgb *= (1.0 - hollow_ao * 0.13)[..., None]

    # Natural soft-full muted rose-terracotta lips (crisp cupid's bow, fuller lower lip — matching refs/front.jpg!)
    lip_hw = 0.0245
    lip_x_fall = _smoothstep(lip_hw + 0.0025, lip_hw - 0.0042, ax)
    cupid = 0.0014 * np.cos(np.clip(ax / 0.010, 0.0, 1.0) * math.pi) * _smoothstep(0.012, 0.002, ax)
    lip_up_env = np.exp(-((pz - (mouth_z + 0.0038 + cupid * 0.5)) / 0.0032) ** 2)
    lip_lo_env = np.exp(-((pz - (mouth_z - 0.0042)) / 0.0038) ** 2)
    lip_mask = np.clip((lip_up_env * 0.90 + lip_lo_env * 1.0) * lip_x_fall * _smoothstep(-0.102, -0.114, py) * outer_skin_only, 0.0, 1.0)
    lip_col = np.array([0.55, 0.30, 0.27], dtype=np.float32) * (0.94 + 0.10 * n_fine[..., None])
    skin_rgb = skin_rgb * (1.0 - lip_mask[..., None] * 0.62) + lip_col * (lip_mask[..., None] * 0.62)
    mouth_seam = np.exp(-((pz - (mouth_z + 0.0001)) / 0.0013) ** 2) * _smoothstep(lip_hw + 0.0005, lip_hw - 0.004, ax) * _smoothstep(-0.102, -0.114, py) * outer_skin_only
    skin_rgb *= (1.0 - mouth_seam * 0.28)[..., None]

    # Subtle ear concha AO
    ear_inner = _smoothstep(0.064, 0.077, ax) * np.exp(-((pz - ear_cz) / 0.020) ** 2 - ((py - ear_cy) / 0.011) ** 2) * _smoothstep(0.28, -0.35, np.abs(nx)) * outer_skin_only
    skin_rgb *= (1.0 - ear_inner * 0.38)[..., None]

    # SUBTLE ASYMMETRIC RIGHT-CHEEK (-X, viewer LEFT in Front!) DIRT & DRIED-BLOOD SMUDGE (refs/front.jpg, three_quarter.jpg!)
    blood_rgb = np.array([0.46, 0.21, 0.16], dtype=np.float32)  # dried rust-crimson blood (warm, zero grey bruise!)
    grime_rgb = np.array([0.33, 0.24, 0.18], dtype=np.float32)  # warm dusty earth grime
    is_right_side = _smoothstep(0.005, -0.020, px)
    # Diagonal smeared streak across outer-mid right cheekbone matching front.jpg & three_quarter.jpg
    u_sm = (px - (-0.048)) * 0.84 + (pz - (eye_z - 0.032)) * 0.54
    v_sm = -(px - (-0.048)) * 0.54 + (pz - (eye_z - 0.032)) * 0.84
    sm_streak = np.exp(-(u_sm / 0.017) ** 2 - (v_sm / 0.0075) ** 2)
    sm_trail = np.exp(-(((px - (-0.039)) / 0.013) ** 2 + ((pz - (eye_z - 0.042)) / 0.0065) ** 2))
    sm_temple = np.exp(-(((px - (-0.058)) / 0.010) ** 2 + ((pz - (eye_z + 0.008)) / 0.010) ** 2)) * 0.45
    sm_noise = _fbm3(px * 1.4, py * 1.4, pz * 1.4, 240.0, octaves=3, seed=821)
    sm_fine = _value_noise_3d(px, py, pz, 760.0, seed=853)
    sm_mask_r = (
        np.clip((sm_streak * 0.90 + sm_trail * 0.48 + sm_temple * 0.45) * (0.45 + 0.92 * sm_noise), 0.0, 1.0)
        * is_right_side
        * _smoothstep(-0.044, -0.084, py)
        * outer_skin_only
    )
    # Faint tiny dust trace on left cheek/temple so face stays grounded without mirroring smudge!
    left_dust = (
        np.exp(-(((px - 0.048) / 0.018) ** 2 + ((pz - (eye_z - 0.032)) / 0.014) ** 2))
        * _smoothstep(0.01, 0.03, px)
        * _smoothstep(-0.055, -0.090, py)
        * sm_noise * 0.10 * outer_skin_only
    )
    blood_core = _smoothstep(0.26, 0.66, sm_mask_r) * (0.50 + 0.50 * _smoothstep(0.32, 0.68, sm_fine))
    sm_col = grime_rgb * (1.0 - blood_core[..., None]) + blood_rgb * blood_core[..., None]
    skin_rgb = skin_rgb * (1.0 - sm_mask_r[..., None] * 0.64) + sm_col * (sm_mask_r[..., None] * 0.64)
    skin_rgb = skin_rgb * (1.0 - left_dust[..., None]) + grime_rgb * left_dust[..., None]

    # Subtle grime/fatigue along lower neck & sternocleidomastoid hollows
    neck_dust = _smoothstep(1.48, 1.38, pz) * _fbm3(px, py, pz, 48.0, octaves=2, seed=907) * 0.12 * outer_skin_only
    skin_rgb = skin_rgb * (1.0 - neck_dust[..., None]) + grime_rgb * neck_dust[..., None]

    # 2. Rooted Dark Chestnut Scalp Undercoat (strictly ABOVE 3D cap rim — ZERO buzzcut band behind ears/nape!)
    head_cy = -0.006
    rel_y = py - head_cy
    theta = np.arctan2(ax, -rel_y)
    k_th = np.array([0.00, 0.35, 0.68, 0.95, 1.18, 1.42, 1.68, 1.96, 2.28, 2.68, 3.1416], dtype=np.float32)
    k_hz = np.array([1.656, 1.662, 1.646, 1.622, 1.608, 1.608, 1.596, 1.564, 1.536, 1.524, 1.520], dtype=np.float32)
    z_hl = np.interp(theta, k_th, k_hz).astype(np.float32)
    fade_w = 0.008 + 0.006 * _smoothstep(1.90, 2.95, theta)
    hair_m = _smoothstep(z_hl - fade_w * 0.25, z_hl + fade_w * 0.75, pz)
    ear_dist = np.sqrt(((py - ear_cy) / 0.017) ** 2 + ((pz - ear_cz) / 0.029) ** 2)
    ear_ex = _smoothstep(0.0725, 0.0785, ax) * _smoothstep(1.04, 0.78, ear_dist)
    hair_m = np.clip(hair_m * (1.0 - ear_ex) * outer_skin_only, 0.0, 1.0)
    hair_density = hair_m
    strand_n = 0.55 * _value_noise_3d(px * 2.2, py * 0.75, pz * 1.15, 720.0, seed=511) + 0.45 * _value_noise_3d(px * 1.4, py * 1.4, pz * 0.6, 1380.0, seed=547)
    strand_tex = _smoothstep(0.26, 0.78, strand_n)
    hair_base = _hex_srgb(hair_hex)
    scalp_col = hair_base * (0.64 + 0.20 * strand_tex[..., None])
    skin_rgb = skin_rgb * (1.0 - hair_density[..., None] * 0.90) + scalp_col * (hair_density[..., None] * 0.90)

    # Under-chin & jawline occlusion shading
    under_chin_ao = _smoothstep(0.20, -0.78, nz) * _smoothstep(1.498, 1.462, pz) * _smoothstep(-0.025, -0.095, py) * 0.32 * outer_skin_only
    skin_rgb *= (1.0 - under_chin_ao)[..., None]

    # Save 2K head_albedo.png with edge dilation
    albedo = np.zeros((h, w, 4), dtype=np.float32)
    albedo[..., :3] = target_mid * 0.78
    albedo[..., 3] = 1.0
    albedo[ys_idx, xs_idx, :3] = np.clip(skin_rgb, 0.0, 1.0)
    albedo = _dilate_rgba(albedo, uv_mask, iterations=12)
    albedo[..., 3] = 1.0
    albedo_path = _save_rgba_png(albedo, out_dir / "head_albedo.png", colorspace="sRGB")

    # 3. Roughness Map (2048x2048 Non-Color — bare skin matte-to-satin 0.40..0.62, scalp hair 0.56..0.72)
    t_zone = (
        np.exp(-(ax / 0.021) ** 2 - ((pz - (nose_z + 0.016)) / 0.032) ** 2) * front_mask * 0.85
        + np.exp(-(ax / 0.044) ** 2 - ((pz - (brow_z + 0.022)) / 0.020) ** 2) * front_mask * 0.62
        + np.exp(-((ax - 0.038) / 0.018) ** 2 - ((pz - (eye_z - 0.020)) / 0.012) ** 2) * front_mask * 0.46
    )
    t_zone = np.clip(t_zone, 0.0, 1.0)
    pore_r_noise = (n_pore - 0.5) * 0.052 + (n_pebble - 0.5) * 0.036 + (n_med - 0.5) * 0.030
    bare_r = np.clip(0.565 - 0.125 * t_zone - 0.075 * lip_mask + 0.065 * sm_mask_r + pore_r_noise, 0.40, 0.62)
    hair_r = np.clip(0.58 + 0.12 * (1.0 - strand_tex), 0.54, 0.72)
    r_val = np.clip(bare_r * (1.0 - hair_density) + hair_r * hair_density, 0.40, 0.72)
    rough = np.full((h, w, 4), 0.55, dtype=np.float32)
    rough[..., 3] = 1.0
    rough[ys_idx, xs_idx, 0] = r_val
    rough[ys_idx, xs_idx, 1] = r_val
    rough[ys_idx, xs_idx, 2] = r_val
    rough = _dilate_rgba(rough, uv_mask, iterations=12)
    rough[..., 3] = 1.0
    rough_path = _save_rgba_png(rough, out_dir / "head_roughness.png", colorspace="Non-Color")

    # 4. Balanced Photographic OpenGL +Y Normal Map (target std ~10-14, zero waxy, zero stucco!)
    neck_damp = 0.25 + 0.75 * _smoothstep(1.44, 1.52, pz)
    pore_zone = _smoothstep(0.088, 0.016, ax) * front_mask * (1.0 - lip_mask * 0.85) * (1.0 - hair_density * 0.85)
    pore_h = ((n_pore - 0.5) * 0.36 + (n_pebble - 0.5) * 0.18 + (n_fine - 0.5) * 0.12) * neck_damp
    pore_pits = -np.power(np.clip(0.58 - n_pore, 0.0, 1.0), 1.65) * (0.28 + 0.36 * nose_red + 0.28 * pore_zone) * neck_damp

    fh_lines = np.zeros_like(pz)
    fh_warp = (n_macro - 0.5) * 0.0036
    for z_off, amp in ((0.018, 0.16), (0.030, 0.18)):
        z_curve = brow_z + z_off - 0.004 * (ax / 0.052) ** 2 + fh_warp
        breakup = np.clip(0.28 + 0.80 * n_med, 0.10, 1.0)
        fh_lines -= amp * breakup * np.exp(-((pz - z_curve) / 0.0020) ** 2) * _smoothstep(0.055, 0.015, ax) * _smoothstep(-0.080, -0.105, py) * outer_skin_only

    dx_eye = ax - (eye_x + 0.019)
    dz_eye = pz - eye_z
    cf_env = np.exp(-((dx_eye - 0.007) / 0.011) ** 2 - (dz_eye / 0.011) ** 2) * _smoothstep(-0.068, -0.092, py) * outer_skin_only
    cf_angle = np.arctan2(dz_eye, np.maximum(dx_eye, 1e-4))
    cf_lines = -0.26 * cf_env * np.power(np.clip(np.cos(cf_angle * 6.0 + (n_med - 0.5) * 0.7), 0.0, 1.0), 3.6) * _smoothstep(-0.001, 0.004, dx_eye)

    nl_h = -0.46 * nl_mask
    lip_lines = -0.24 * lip_mask * np.power(np.clip(np.sin(px * 960.0 + n_med * 3.0), 0.0, 1.0), 3.0)
    tt_curve = eye_z - 0.0128 + 0.0030 * ((ax - eye_x) / 0.018) ** 2 + (n_med - 0.5) * 0.001
    teartrough = -0.28 * np.exp(-((pz - tt_curve) / 0.0022) ** 2) * np.exp(-((ax - (eye_x - 0.001)) / 0.017) ** 2) * _smoothstep(-0.080, -0.098, py) * _smoothstep(eye_z - 0.004, eye_z - 0.008, pz) * outer_skin_only
    scalp_h = hair_density * (strand_tex - 0.35) * 0.52
    grime_h = sm_mask_r * (sm_fine - 0.5) * 0.24

    height_1d = (pore_h * 0.54 + pore_pits * 0.48 + fh_lines + cf_lines + nl_h + lip_lines + teartrough + scalp_h + grime_h) * outer_skin_only
    height_img = np.zeros((h, w), dtype=np.float32)
    height_img[ys_idx, xs_idx] = height_1d
    h_dil = _dilate_rgba(np.repeat(height_img[..., None], 4, axis=-1), uv_mask, iterations=4)[..., 0]
    nrm_full = _height_to_opengl_normal(h_dil, strength=1.65)

    normal_rgba = np.zeros((h, w, 4), dtype=np.float32)
    normal_rgba[..., 0] = 0.5
    normal_rgba[..., 1] = 0.5
    normal_rgba[..., 2] = 1.0
    normal_rgba[..., 3] = 1.0
    normal_rgba[ys_idx, xs_idx, :3] = nrm_full[ys_idx, xs_idx, :3]
    normal_rgba = _dilate_rgba(normal_rgba, uv_mask, iterations=8)
    normal_rgba[..., 3] = 1.0
    normal_path = _save_rgba_png(normal_rgba, out_dir / "head_normal.png", colorspace="Non-Color")

    # 5. Crisp 1024x1024 Warm Hazel-Brown Eye Texture (packed brown_eye.png)
    eye_src = _load_image_topdown(mpfb_eye_path)
    eye_rgb = eye_src[..., :3].copy()
    eye_a = eye_src[..., 3].copy()
    eh, ew, _ = eye_rgb.shape
    ey, ex = np.mgrid[0:eh, 0:ew].astype(np.float32)
    eu = ex / (ew - 1)
    ev = 1.0 - ey / (eh - 1)
    d1 = np.sqrt((eu - 0.29) ** 2 + (ev - 0.30) ** 2)
    d2 = np.sqrt((eu - 0.70) ** 2 + (ev - 0.70) ** 2)
    d_eye = np.minimum(d1, d2)
    iris_w = _smoothstep(0.038, 0.052, d_eye) * _smoothstep(0.122, 0.104, d_eye)
    limbal = np.exp(-((d_eye - 0.112) / 0.011) ** 2)
    sclera_w = _smoothstep(0.122, 0.148, d_eye) * _smoothstep(0.295, 0.235, d_eye)
    # Crisp natural white sclera + rich warm hazel-chestnut iris + defined limbal ring + subtle top lid AO
    eye_rgb = eye_rgb * (1.0 - sclera_w[..., None] * np.array([0.02, 0.04, 0.05], dtype=np.float32))
    eye_rgb = eye_rgb * (1.0 - iris_w[..., None] * np.array([0.04, 0.10, 0.22], dtype=np.float32))
    eye_rgb = eye_rgb * (1.0 - limbal[..., None] * 0.42)
    top_ao1 = np.clip((ev - 0.338) / 0.12, 0.0, 1.0) * _smoothstep(0.28, 0.10, d1)
    top_ao2 = np.clip((ev - 0.738) / 0.12, 0.0, 1.0) * _smoothstep(0.28, 0.10, d2)
    eye_rgb *= (1.0 - np.maximum(top_ao1, top_ao2)[..., None] * 0.28)
    eye_out = np.dstack([np.clip(eye_rgb, 0.0, 1.0), eye_a])
    eye_path = _save_rgba_png(eye_out, out_dir / "brown_eye.png", colorspace="sRGB")

    # 6. Feathered Eyebrow & Upper Lash Cards
    eb_path = _generate_eyebrow_texture(out_dir / "eyebrow_clara.png")
    el_path = _generate_eyelash_texture(out_dir / "eyelash_clara.png")

    # 7. Multi-Tone Dark Chestnut Hair Strand & Scalp Cap Maps (1K)
    hair_info = _generate_hair_strand_maps(out_dir, size=1024, hair_hex=hair_hex)

    n_active = normal_rgba[ys_idx, xs_idx, :3] * 255.0
    r_active = rough[ys_idx, xs_idx, 0]
    info = {
        "albedo": str(albedo_path),
        "normal": str(normal_path),
        "roughness": str(rough_path),
        "eye": str(eye_path),
        "eyebrow": str(eb_path),
        "eyelash": str(el_path),
        "normal_mean_rgb": [round(float(n_active[:, i].mean()), 1) for i in range(3)],
        "normal_std_rgb": [round(float(n_active[:, i].std()), 2) for i in range(3)],
        "normal_b_min": round(float(n_active[:, 2].min()), 1),
        "roughness_min_max_mean": [round(float(r_active.min()), 4), round(float(r_active.max()), 4), round(float(r_active.mean()), 4)],
        "active_uv_pixels": int(len(xs_idx)),
        "uv_fill_pct": round(100.0 * float(len(xs_idx)) / float(h * w), 1),
    }
    info.update(hair_info)
    return info
