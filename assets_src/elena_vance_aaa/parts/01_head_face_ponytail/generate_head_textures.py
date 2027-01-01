"""Vectorized NumPy 2K PBR skin, cool slate-blue eye, feathered brow/lash & 2K dark-chestnut hair-card texture generator.

Runs inside Blender 5.3.1's bundled Python 3.13 (NumPy, zero PIL dependency).
Paints head/neck skin strictly in 3D world coordinates rasterized onto the repacked hm08 UV layout —
zero 2D photo projection onto curved 3D geometry, zero UV seam breaks, zero plastic sheen!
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


def _rgb_to_hsv_vec(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    h = np.zeros_like(cmax)
    nz = delta > 1e-6
    rm = nz & (cmax == r)
    gm = nz & (cmax == g) & (~rm)
    bm = nz & (~rm) & (~gm)
    h[rm] = ((g[rm] - b[rm]) / delta[rm]) % 6.0
    h[gm] = ((b[gm] - r[gm]) / delta[gm]) + 2.0
    h[bm] = ((r[bm] - g[bm]) / delta[bm]) + 4.0
    h /= 6.0
    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    return h, s, cmax


def _hsv_to_rgb_vec(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    h6 = (h % 1.0) * 6.0
    i = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    out = np.empty((*h.shape, 3), dtype=np.float32)
    for idx, (rv, gv, bv) in enumerate(((v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q))):
        m = i == idx
        out[m, 0] = rv[m]
        out[m, 1] = gv[m]
        out[m, 2] = bv[m]
    return np.clip(out, 0.0, 1.0)


def _generate_hair_strand_maps(
    out_dir: Path,
    size: int = 2048,
    hair_dark_hex: str = "#3A261B",
    hair_light_hex: str = "#563A29",
) -> Dict[str, object]:
    """Generate 2K PBR dark chestnut-brown anisotropic hair card & cap maps.

    Convention: V=0 (bottom) = ROOT anchored on scalp/hairband, V=1 (top) = wispy tapered TIP.
    Zero solid rectangular edges; RGB-bled margins; OpenGL +Y normal; roughness >= 0.46; sheen=0.0.
    """
    rng = np.random.default_rng(4219)
    dark_col = _hex_srgb(hair_dark_hex)    # #2E2018
    light_col = _hex_srgb(hair_light_hex)  # #463125
    # Cool neutral dark-chestnut palette matching refs/back.jpg & left_profile.jpg (zero reddish copper cast!)
    root_dark = dark_col * np.array([0.82, 0.82, 0.82], dtype=np.float32)
    mid_chest = 0.52 * dark_col + 0.48 * light_col
    warm_chest = light_col * np.array([1.08, 1.07, 1.06], dtype=np.float32)
    auburn_hi = light_col * np.array([1.22, 1.20, 1.18], dtype=np.float32)

    canvas = np.zeros((size, size, 4), dtype=np.float32)
    hfield = np.zeros((size, size), dtype=np.float32)
    rfield = np.full((size, size), 0.56, dtype=np.float32)

    # 7 lush overlapping silky sub-clumps (denser than Clara's messy wisps for Elena's sleek combat ponytail!)
    clump_centers = [0.16, 0.27, 0.39, 0.50, 0.61, 0.73, 0.84]
    scale_px = size / 1024.0
    for ci, uc in enumerate(clump_centers):
        edge_clump = ci in (0, 6)
        n_c = 66 if not edge_clump else 48
        c_drift = float(rng.uniform(-0.028, 0.028))
        c_wave_ph = float(rng.uniform(0.0, math.pi * 2.0))
        c_max_v = float(rng.uniform(0.76, 0.97)) * (0.80 if edge_clump else 1.0)
        for _ in range(n_c):
            u0 = uc + float(rng.normal(0.0, 0.032))
            u0 = max(0.05, min(0.95, u0))
            is_fly = rng.random() < 0.18
            len_v = float(rng.uniform(0.60, c_max_v)) if not is_fly else float(rng.uniform(0.74, 0.98))
            drift = c_drift + (float(rng.uniform(-0.042, 0.042)) if is_fly else float(rng.uniform(-0.016, 0.016)))
            wave_amp = float(rng.uniform(0.004, 0.014)) if is_fly else float(rng.uniform(0.002, 0.007))
            wave_freq = float(rng.uniform(0.85, 1.85))
            ts = np.linspace(0.0, 1.0, 18, dtype=np.float32)
            us = np.clip(u0 + drift * (ts ** 1.35) + wave_amp * np.sin(ts * math.pi * wave_freq + c_wave_ph), 0.02, 0.98)
            vs = ts * len_v
            pxs = us * (size - 1)
            pys = (1.0 - vs) * (size - 1)

            thick = (float(rng.uniform(0.9, 1.7)) if is_fly else float(rng.uniform(1.4, 2.6))) * scale_px
            radii = thick * (1.0 - 0.84 * (ts ** 1.22))
            root_f = _smoothstep(0.0, 0.10, ts)
            tip_f = 1.0 - np.power(np.clip((ts - 0.48) / 0.52, 0.0, 1.0), 1.32)
            alpha_base = float(rng.uniform(0.74, 0.96)) if not is_fly else float(rng.uniform(0.55, 0.85))
            alphas = alpha_base * root_f * tip_f

            pick = rng.random()
            if pick < 0.28:
                col = root_dark * float(rng.uniform(0.88, 1.18))
                r_val = float(rng.uniform(0.52, 0.62))
            elif pick < 0.72:
                col = mid_chest * float(rng.uniform(0.88, 1.16))
                r_val = float(rng.uniform(0.46, 0.56))
            elif pick < 0.92:
                col = warm_chest * float(rng.uniform(0.90, 1.10))
                r_val = float(rng.uniform(0.44, 0.52))
            else:
                col = auburn_hi * float(rng.uniform(0.90, 1.08))
                r_val = float(rng.uniform(0.44, 0.50))

            _draw_smooth_stroke(canvas, pxs, pys, radii, np.clip(col, 0.02, 0.76), alphas, hfield, float(rng.uniform(0.58, 0.94)))

            pad = int(math.ceil(thick)) + 1
            for k in range(0, len(pxs), 2):
                cx, cy = int(round(float(pxs[k]))), int(round(float(pys[k])))
                y_sl = slice(max(0, cy - pad), min(size, cy + pad + 1))
                x_sl = slice(max(0, cx - pad), min(size, cx + pad + 1))
                rfield[y_sl, x_sl] = 0.62 * rfield[y_sl, x_sl] + 0.38 * r_val

    v_grid = np.linspace(1.0, 0.0, size, dtype=np.float32)[:, None]
    u_grid = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    # Subtle natural root AO + soft mid-shaft anisotropic chestnut sheen band
    root_ao = 0.76 + 0.24 * _smoothstep(0.0, 0.18, v_grid)
    shaft_glow = 1.0 + 0.18 * np.exp(-((v_grid - 0.46) / 0.22) ** 2)
    canvas[..., :3] = np.clip(canvas[..., :3] * root_ao[..., None] * shaft_glow[..., None], 0.0, 1.0)

    alpha_raw = canvas[..., 3].copy()
    root_soft = _smoothstep(0.015, 0.16, v_grid)
    tip_soft = _smoothstep(0.99, 0.70, v_grid)
    side_soft = _smoothstep(0.025, 0.15, u_grid) * _smoothstep(0.975, 0.85, u_grid)
    alpha_raw = np.clip(alpha_raw * root_soft * tip_soft * side_soft, 0.0, 1.0)
    alpha_raw[:6, :] = 0.0
    alpha_raw[-6:, :] = 0.0
    alpha_raw[:, :6] = 0.0
    alpha_raw[:, -6:] = 0.0
    opaque_mask = alpha_raw > 0.06

    alb_bled = _dilate_rgba(np.dstack([canvas[..., :3], np.ones((size, size), dtype=np.float32)]), opaque_mask, iterations=18)
    alb_out = np.dstack([np.clip(alb_bled[..., :3], 0.02, 0.76), np.clip(alpha_raw, 0.0, 1.0)])
    alb_path = _save_rgba_png(alb_out, out_dir / "hair_strand_albedo.png", colorspace="sRGB")

    alpha_out = np.dstack([alpha_raw, alpha_raw, alpha_raw, np.ones((size, size), dtype=np.float32)])
    alpha_path = _save_rgba_png(alpha_out, out_dir / "hair_strand_alpha.png", colorspace="Non-Color")

    bundle_h = 0.18 * np.sin(u_grid * math.pi * 16.0) + 0.10 * np.cos(u_grid * math.pi * 34.0 + v_grid * 1.1)
    h_tot = hfield * 0.90 + bundle_h * (alpha_raw > 0.05)
    nrm_out = _height_to_opengl_normal(h_tot, strength=1.75)
    nrm_out = _dilate_rgba(nrm_out, opaque_mask, iterations=12)
    nrm_out[..., 3] = 1.0
    nrm_path = _save_rgba_png(nrm_out, out_dir / "hair_strand_normal.png", colorspace="Non-Color")

    # Anisotropic roughness variation: sleeker satin mid-shaft (0.48..0.56), softer roots/tips (0.64..0.74)
    r_tip = np.clip(
        rfield + 0.06 + 0.10 * _smoothstep(0.72, 1.0, v_grid) + 0.06 * (1.0 - _smoothstep(0.0, 0.18, v_grid)),
        0.46, 0.76,
    )
    r_out = np.dstack([r_tip, r_tip, r_tip, np.ones((size, size), dtype=np.float32)])
    r_out = _dilate_rgba(r_out, opaque_mask, iterations=12)
    r_out[..., 3] = 1.0
    r_path = _save_rgba_png(r_out, out_dir / "hair_strand_roughness.png", colorspace="Non-Color")

    # Seamless 2K dark-chestnut sleek combed-back scalp cap & inner ponytail core texture (zero wrap streaks, zero plastic!)
    cap_canvas = np.zeros((size, size, 4), dtype=np.float32)
    cap_canvas[..., :3] = root_dark * 1.14
    cap_canvas[..., 3] = 1.0
    cap_h = np.zeros((size, size), dtype=np.float32)
    cap_rng = np.random.default_rng(7713)
    for _ in range(1800):
        u0 = float(cap_rng.uniform(0.0, 1.0))
        drift = float(cap_rng.uniform(-0.012, 0.012))
        amp = float(cap_rng.uniform(0.0008, 0.0034))
        ph = float(cap_rng.uniform(0.0, math.pi * 2.0))
        ts = np.linspace(0.0, 1.0, 14, dtype=np.float32)
        us_raw = u0 + drift * ts + amp * np.sin(ts * math.pi * 2.0 + ph)
        vs = ts
        pys = (1.0 - vs) * (size - 1)
        radii = (float(cap_rng.uniform(1.3, 2.9)) * scale_px) * np.ones_like(ts)
        alphas = float(cap_rng.uniform(0.45, 0.80)) * np.ones_like(ts)
        pk = cap_rng.random()
        if pk < 0.30:
            col = root_dark * float(cap_rng.uniform(0.90, 1.18))
        elif pk < 0.78:
            col = mid_chest * float(cap_rng.uniform(0.86, 1.14))
        else:
            col = warm_chest * float(cap_rng.uniform(0.88, 1.08))
        col_c = np.clip(col, 0.02, 0.70)
        hv = float(cap_rng.uniform(0.48, 0.88))
        # Draw seamlessly across U=0/1 boundary WITHOUT modulo wrap jumps or duplicate interior draws!
        shifts = [0.0]
        if us_raw.max() > 0.995:
            shifts.append(-1.0)
        elif us_raw.min() < 0.005:
            shifts.append(1.0)
        for u_shift in shifts:
            us_shifted = us_raw + u_shift
            if us_shifted.max() < 0.0 or us_shifted.min() > 1.0:
                continue
            pxs = np.clip(us_shifted, 0.0, 1.0) * (size - 1)
            _draw_smooth_stroke(cap_canvas, pxs, pys, radii, col_c, alphas, cap_h, hv)

    # Smooth natural sheen variation across scalp crown (slightly darker roots near v=0 and tucked tie near v=1)
    cap_root_ao = 0.80 + 0.20 * _smoothstep(0.0, 0.16, v_grid)
    cap_tie_ao = 0.84 + 0.16 * _smoothstep(1.0, 0.82, v_grid)
    cap_mid = 1.0 + 0.14 * np.exp(-((v_grid - 0.50) / 0.26) ** 2)
    cap_canvas[..., :3] = np.clip(cap_canvas[..., :3] * cap_root_ao[..., None] * cap_tie_ao[..., None] * cap_mid[..., None], 0.02, 0.72)
    cap_canvas[..., 3] = 1.0
    cap_alb_path = _save_rgba_png(cap_canvas, out_dir / "hair_cap_albedo.png", colorspace="sRGB")

    cap_nrm = _height_to_opengl_normal(cap_h * 0.90 + 0.14 * np.sin(u_grid * math.pi * 32.0), strength=1.75)
    cap_nrm_path = _save_rgba_png(cap_nrm, out_dir / "hair_cap_normal.png", colorspace="Non-Color")

    cap_r_vals = np.clip(
        0.58 + 0.14 * (1.0 - np.clip(cap_h, 0.0, 1.0)) + 0.06 * (1.0 - _smoothstep(0.0, 0.15, v_grid)),
        0.52, 0.76,
    )
    cap_r_out = np.dstack([cap_r_vals, cap_r_vals, cap_r_vals, np.ones((size, size), dtype=np.float32)])
    cap_r_path = _save_rgba_png(cap_r_out, out_dir / "hair_cap_roughness.png", colorspace="Non-Color")

    n_act = nrm_out[opaque_mask, :3] * 255.0
    c_act = cap_nrm[..., :3] * 255.0
    return {
        "hair_strand_size": size,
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
        "hair_cap_normal_mean_rgb": [round(float(c_act[..., i].mean()), 1) for i in range(3)],
        "hair_cap_normal_std_rgb": [round(float(c_act[..., i].std()), 2) for i in range(3)],
    }


def _generate_eyebrow_texture(path: Path, width: int = 1024, height: int = 512, brow_hex: str = "#3D2A1F") -> Path:
    """Paint ~1,220 feathered dark-brown arched female brow hairs matching Elena refs/front.jpg (zero marker bar!)."""
    rng = np.random.default_rng(8231)
    canvas = np.zeros((height, width, 4), dtype=np.float32)
    base = _hex_srgb(brow_hex)  # #3D2A1F

    n_hairs = 1260
    for _ in range(n_hairs):
        u0 = float(rng.beta(1.50, 2.05)) * 0.90 + 0.03
        if u0 > 0.72 and rng.random() > (1.0 - (u0 - 0.72) / 0.26) * 0.88:
            continue
        if u0 < 0.11 and rng.random() > (u0 / 0.11) * 0.76 + 0.24:
            continue

        # Clean confident athletic arch matching Elena refs/front.jpg (stronger tail taper, crisp gentle peak at u~0.60)
        arch_v = (
            0.44
            + 0.135 * math.sin(min(1.0, u0 / 0.92) * math.pi * 0.84)
            - 0.015 * (1.0 - min(1.0, u0 / 0.18))
            - 0.155 * max(0.0, u0 - 0.60) ** 1.22 * 1.90
        )
        in_env = 0.82 + 0.26 * min(1.0, u0 / 0.18)
        out_env = max(0.22, 1.0 - 0.78 * (max(0.0, u0 - 0.34) / 0.62) ** 1.15)
        half_b = 0.300 * in_env * out_env

        is_stray = rng.random() < 0.07
        spread_sigma = half_b * (0.58 if is_stray else 0.40)
        v0 = arch_v + float(np.clip(rng.normal(0.0, spread_sigma), -half_b * (1.12 if is_stray else 0.94), half_b * (1.12 if is_stray else 0.94)))

        t_inner = max(0.0, min(1.0, (0.22 - u0) / 0.20))
        t_outer = max(0.0, min(1.0, (u0 - 0.54) / 0.38))
        rel_v = (v0 - arch_v) / max(half_b, 0.04)
        ang_inner = rng.uniform(0.92, 1.30)
        ang_mid = -0.30 * rel_v + rng.uniform(0.06, 0.24)
        ang_out = -0.22 * rel_v - rng.uniform(0.22, 0.46)
        ang = t_inner * ang_inner + (1.0 - t_inner) * ((1.0 - t_outer) * ang_mid + t_outer * ang_out)
        ang += rng.uniform(-0.07, 0.07)

        length = rng.uniform(0.072, 0.130) * (0.86 + 0.20 * (1.0 - u0 * 0.50))
        curv = rng.uniform(-0.18, 0.10)
        thick_root = rng.uniform(1.60, 3.05) * (0.75 if is_stray else 1.0)

        pick = rng.random()
        if pick < 0.32:
            col = base * float(rng.uniform(0.96, 1.24))
        else:
            col = base * float(rng.uniform(0.55, 0.88))

        h_alpha = rng.uniform(0.82, 0.98) * (0.76 + 0.24 * min(1.0, u0 / 0.14))
        if is_stray:
            h_alpha *= rng.uniform(0.54, 0.78)

        ts = np.linspace(0.0, 1.0, 8, dtype=np.float32)
        us = np.clip(u0 + math.cos(ang) * length * ts, 0.015, 0.962)
        vs = np.clip(v0 + math.sin(ang) * length * ts * 1.48 + curv * (ts * ts) * 0.044, 0.03, 0.97)
        pxs = us * (width - 1)
        pys = (1.0 - vs) * (height - 1)
        tail_f = np.clip((0.960 - us) / 0.06, 0.0, 1.0)
        radii = thick_root * (1.0 - 0.82 * (ts ** 1.2)) * (0.52 + 0.48 * np.minimum(1.0, ts * 5.0))
        alphas = h_alpha * (1.0 - 0.50 * (ts ** 1.4)) * (0.48 + 0.52 * np.minimum(1.0, ts * 5.5)) * tail_f
        _draw_smooth_stroke(canvas, pxs, pys, radii, np.clip(col, 0.02, 0.90), alphas)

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
    rng = np.random.default_rng(6127)
    canvas = np.zeros((height, width, 4), dtype=np.float32)
    u_arr = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    v_arr = np.linspace(1.0, 0.0, height, dtype=np.float32)[:, None]
    root_env = np.exp(-((v_arr - 0.12) / 0.066) ** 2) * _smoothstep(0.04, 0.16, u_arr) * _smoothstep(0.96, 0.84, u_arr)
    canvas[..., 0] = 0.072
    canvas[..., 1] = 0.050
    canvas[..., 2] = 0.038
    canvas[..., 3] = np.clip(root_env * 0.82, 0.0, 1.0)

    n_lashes = 106
    for _ in range(n_lashes):
        u0 = rng.uniform(0.05, 0.94)
        v0 = rng.uniform(0.06, 0.13)
        ang = 1.54 - 0.44 * (u0 - 0.30) + rng.uniform(-0.12, 0.12)
        length = rng.uniform(0.40, 0.72) * (0.68 + 0.46 * u0)
        curv = rng.uniform(0.05, 0.16)
        thick_root = rng.uniform(1.8, 3.1)
        col = np.array([0.062, 0.044, 0.034], dtype=np.float32) * rng.uniform(0.76, 1.24)

        ts = np.linspace(0.0, 1.0, 6, dtype=np.float32)
        us = np.clip(u0 + math.cos(ang) * length * ts * 0.30, 0.015, 0.985)
        vs = np.clip(v0 + math.sin(ang) * length * ts - curv * (ts * ts) * 0.12, 0.03, 0.97)
        pxs = us * (width - 1)
        pys = (1.0 - vs) * (height - 1)
        radii = thick_root * (1.0 - 0.88 * (ts ** 1.15))
        alphas = 0.92 * (1.0 - 0.38 * (ts ** 1.5))
        _draw_smooth_stroke(canvas, pxs, pys, radii, col, alphas)

    alpha_raw = canvas[..., 3].copy()
    alpha_raw[:4, :] = 0.0
    alpha_raw[-4:, :] = 0.0
    alpha_raw[:, :4] = 0.0
    alpha_raw[:, -4:] = 0.0
    bled = _dilate_rgba(np.dstack([canvas[..., :3], np.ones((height, width), dtype=np.float32)]), alpha_raw > 0.06, iterations=8)
    out = np.dstack([np.clip(bled[..., :3], 0.02, 0.80), alpha_raw])
    return _save_rgba_png(out, path, colorspace="sRGB")


def _generate_slate_blue_eye(mpfb_eye_path: Path, out_path: Path) -> Path:
    """Desaturate MPFB blue_eye.png to cool slate-blue/blue-grey (#6E8594) with crisp dark limbal ring (#2A3640)."""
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

    pupil_w = _smoothstep(0.044, 0.032, d_eye)
    iris_w = _smoothstep(0.036, 0.052, d_eye) * _smoothstep(0.122, 0.102, d_eye)
    limbal = np.exp(-((d_eye - 0.111) / 0.0115) ** 2)
    sclera_w = _smoothstep(0.122, 0.148, d_eye) * _smoothstep(0.295, 0.235, d_eye)

    # HSV shift to cool desaturated slate-blue/blue-grey matching refs/front.jpg (#6E8594 iris, #2A3640 limbal ring)
    h, s, v = _rgb_to_hsv_vec(eye_rgb)
    iris_target = _hex_srgb("#6E8594")
    limbal_target = _hex_srgb("#2A3640")
    h_new = np.where(iris_w > 0.01, 0.562 + (h - 0.562) * 0.20, h)
    s_new = np.where(iris_w > 0.01, np.clip(s * 0.36 + 0.06, 0.0, 0.38), s)
    v_new = np.where(iris_w > 0.01, np.clip(v * 0.88 + 0.02, 0.0, 0.78), v)
    shifted = _hsv_to_rgb_vec(h_new, s_new, v_new)

    # Preserve MPFB radial iris fiber texture blended gently toward cool slate-blue (#6E8594)
    lum = 0.299 * eye_rgb[..., 0] + 0.587 * eye_rgb[..., 1] + 0.114 * eye_rgb[..., 2]
    fiber_mod = np.clip(lum / np.maximum(np.median(lum[iris_w > 0.5]) if np.any(iris_w > 0.5) else 0.45, 0.15), 0.45, 1.48)
    slate_iris = np.clip(iris_target[None, None, :] * fiber_mod[..., None] * 0.94, 0.04, 0.92)
    eye_rgb = shifted * (1.0 - iris_w[..., None] * 0.62) + slate_iris * (iris_w[..., None] * 0.62)

    # Clean natural white sclera (slight soft cool-warm neutralization)
    eye_rgb = eye_rgb * (1.0 - sclera_w[..., None] * np.array([0.02, 0.02, 0.01], dtype=np.float32))
    # Crisp dark slate limbal ring (#2A3640) framing the iris
    eye_rgb = eye_rgb * (1.0 - limbal[..., None] * 0.72) + limbal_target[None, None, :] * (limbal[..., None] * 0.72)
    # Deep crisp pupil core
    eye_rgb = eye_rgb * (1.0 - pupil_w[..., None] * 0.92) + np.array([0.02, 0.025, 0.03], dtype=np.float32) * (pupil_w[..., None] * 0.92)

    # Subtle upper-lid shadow AO across top arc of eye
    top_ao1 = np.clip((ev - 0.336) / 0.12, 0.0, 1.0) * _smoothstep(0.28, 0.10, d1)
    top_ao2 = np.clip((ev - 0.736) / 0.12, 0.0, 1.0) * _smoothstep(0.28, 0.10, d2)
    eye_rgb *= (1.0 - np.maximum(top_ao1, top_ao2)[..., None] * 0.30)

    eye_out = np.dstack([np.clip(eye_rgb, 0.0, 1.0), eye_a])
    return _save_rgba_png(eye_out, out_path, colorspace="sRGB")


def generate_all_head_textures(
    out_dir: Path,
    uv_pos: np.ndarray,
    uv_nrm: np.ndarray,
    uv_hm08: np.ndarray,
    uv_mask: np.ndarray,
    mpfb_skin_path: Path,
    mpfb_eye_path: Path,
    landmarks: Dict[str, Tuple[float, float, float]],
    hairline_fn,
    skin_hex: str = "#DFB7A1",
    lip_hex: str = "#B47972",
    brow_hex: str = "#3D2A1F",
    hair_dark_hex: str = "#3A261B",
    hair_light_hex: str = "#563A29",
) -> Dict[str, object]:
    """Generate all 2K PBR PNG textures for 01_head_face_ponytail and return QA stats."""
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

    nose_y, nose_z = landmarks["nose_tip"][1:]
    eye_x = abs(landmarks["eye_L"][0])
    eye_z = landmarks["eye_L"][2]
    mouth_z = landmarks["mouth_mid"][2]
    subnasale_z = landmarks["subnasale"][2]
    brow_z = landmarks["brow_L"][2]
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

    # Fair-to-light warm neutral-peach Caucasian skin (~28-32yo, clean healthy complexion matching refs/front.jpg!)
    target_srgb = _hex_srgb(skin_hex)
    target_mid = target_srgb * np.array([0.89, 0.86, 0.84], dtype=np.float32)
    cheek_sel = (ax > 0.020) & (ax < 0.056) & (pz > eye_z - 0.052) & (pz < eye_z - 0.012) & (py < -0.068) & (~is_internal_mucosa)
    cur_med = np.median(base_rgb[cheek_sel], axis=0) if np.any(cheek_sel) else np.array([0.78, 0.62, 0.54], dtype=np.float32)
    ratio = np.clip(target_mid / np.maximum(cur_med, 0.12), 0.64, 1.24)
    skin_rgb = np.clip(base_rgb * ratio[None, :], 0.0, 1.0)

    # Multi-scale 3D skin noises (fine pores, delicate mottling, scalp strands)
    n_macro = _fbm3(px, py, pz, 32.0, octaves=3, seed=29)
    n_med = _fbm3(px, py, pz, 102.0, octaves=3, seed=67)
    n_fine = _value_noise_3d(px, py, pz, 380.0, seed=131)
    n_pebble = _value_noise_3d(px, py, pz, 740.0, seed=191)
    n_pore = _value_noise_3d(px, py, pz, 1420.0, seed=251)

    front_mask = _smoothstep(-0.006, -0.065, py) * outer_skin_only
    mottle = (n_macro - 0.5) * 0.085 + (n_med - 0.5) * 0.055 + (n_fine - 0.5) * 0.028 + (n_pore - 0.5) * 0.018
    skin_rgb = skin_rgb * (1.0 + mottle[..., None] * outer_skin_only[..., None])

    # Soft subtle natural warmth on forehead, nose bridge & upper cheekbones
    sun_zone = (
        np.exp(-((pz - (brow_z + 0.025)) / 0.028) ** 2) * front_mask * _smoothstep(0.075, 0.015, ax) * 0.42
        + np.exp(-((ax - 0.039) / 0.024) ** 2 - ((pz - (eye_z - 0.026)) / 0.016) ** 2) * front_mask * 0.46
        + np.exp(-(ax / 0.019) ** 2 - ((pz - (nose_z + 0.014)) / 0.026) ** 2) * front_mask * 0.34
    )
    sun_zone = np.clip(sun_zone, 0.0, 1.0)
    warm_peach = np.array([0.72, 0.50, 0.40], dtype=np.float32)
    skin_rgb = skin_rgb * (1.0 - 0.14 * sun_zone[..., None]) + warm_peach * (0.14 * sun_zone[..., None])

    # Restrained natural capillary blush on upper cheeks, nose tip & ears (healthy lifelike fair Caucasian skin)
    nose_red = np.exp(-(ax / 0.018) ** 2 - ((pz - (nose_z + 0.002)) / 0.016) ** 2) * _smoothstep(-0.098, -0.128, py) * outer_skin_only
    cheek_red = np.exp(-((ax - 0.037) / 0.021) ** 2 - ((pz - (eye_z - 0.025)) / 0.016) ** 2) * _smoothstep(-0.064, -0.098, py) * outer_skin_only * 0.46
    ear_red = _smoothstep(0.064, 0.080, ax) * np.exp(-((pz - ear_cz) / 0.030) ** 2) * outer_skin_only * 0.38
    red_w = np.clip((nose_red * 0.22 + cheek_red + ear_red) * (0.82 + 0.36 * n_med), 0.0, 0.46)
    cap_col = np.array([0.70, 0.36, 0.32], dtype=np.float32)
    skin_rgb = skin_rgb * (1.0 - 0.20 * red_w[..., None]) + cap_col * (0.20 * red_w[..., None])

    # Delicate natural orbital socket depth & crisp subtle lash-root definition (focused calm gaze!)
    undereye_d = np.sqrt(((ax - eye_x) / 0.020) ** 2 + ((pz - (eye_z - 0.0108)) / 0.0076) ** 2)
    undereye = np.exp(-undereye_d ** 2) * _smoothstep(-0.078, -0.100, py) * outer_skin_only
    upper_socket = np.exp(-(((ax - (eye_x - 0.002)) / 0.023) ** 2 + ((pz - (eye_z + 0.0094)) / 0.0078) ** 2)) * _smoothstep(-0.082, -0.102, py) * outer_skin_only
    inner_canthus = np.exp(-((ax - (eye_x - 0.015)) / 0.0072) ** 2 - ((pz - (eye_z + 0.0018)) / 0.0072) ** 2) * _smoothstep(-0.084, -0.102, py) * outer_skin_only
    orbit_dark = np.clip(undereye * 0.42 + upper_socket * 0.62 + inner_canthus * 0.42, 0.0, 0.72)
    orbit_col = np.array([0.38, 0.25, 0.22], dtype=np.float32)
    skin_rgb = skin_rgb * (1.0 - 0.28 * orbit_dark[..., None]) + orbit_col * (0.28 * orbit_dark[..., None])

    # Subtle upper lash-root & outer lower lid margin depth so slate-blue eyes frame sharply
    lash_root = np.exp(-((pz - (eye_z + 0.0046)) / 0.0017) ** 2 - ((ax - eye_x) / 0.0135) ** 2) * _smoothstep(-0.088, -0.104, py) * outer_skin_only
    lower_margin = np.exp(-((pz - (eye_z - 0.0054)) / 0.0016) ** 2 - ((ax - (eye_x + 0.002)) / 0.0115) ** 2) * _smoothstep(-0.088, -0.104, py) * outer_skin_only * 0.35
    skin_rgb *= (1.0 - np.clip(lash_root * 0.48 + lower_margin * 0.24, 0.0, 0.56))[..., None]

    # Very light brow follicle shadow directly beneath Elena's arched eyebrow cards
    brow_tu = np.clip((ax - 0.0098) / 0.0445, 0.0, 1.0)
    brow_zc = (
        (eye_z + 0.0156)
        + 0.0046 * np.sin(np.clip(brow_tu / 0.92, 0.0, 1.0) * math.pi * 0.84)
        - 0.0006 * (1.0 - _smoothstep(0.0, 0.18, brow_tu))
        - 0.0048 * np.power(np.maximum(0.0, brow_tu - 0.60), 1.22) * 1.90
    )
    brow_half_h = 0.0028 * (0.80 + 0.24 * _smoothstep(0.0, 0.18, brow_tu)) * (1.0 - 0.64 * _smoothstep(0.40, 1.0, brow_tu))
    brow_root_m = (
        np.exp(-((pz - brow_zc) / np.maximum(brow_half_h, 0.0014)) ** 2)
        * _smoothstep(0.009, 0.015, ax)
        * _smoothstep(0.056, 0.040, ax)
        * _smoothstep(-0.086, -0.106, py)
        * outer_skin_only
    )
    brow_rgb = _hex_srgb(brow_hex)
    skin_rgb = skin_rgb * (1.0 - brow_root_m[..., None] * 0.16) + brow_rgb[None, :] * (brow_root_m[..., None] * 0.16)

    # Nostril cavity AO & subnasale shadow
    nostril_occ = np.exp(-((ax - 0.0084) / 0.0046) ** 2 - ((pz - (nose_z - 0.008)) / 0.0038) ** 2) * _smoothstep(-0.110, -0.128, py) * _smoothstep(-0.15, -0.82, nz) * outer_skin_only
    subnose_occ = np.exp(-(ax / 0.016) ** 2 - ((pz - (subnasale_z + 0.0020)) / 0.0052) ** 2) * _smoothstep(-0.108, -0.126, py) * outer_skin_only * 0.36
    skin_rgb *= (1.0 - np.clip(nostril_occ * 0.78 + subnose_occ * 0.26, 0.0, 0.80))[..., None]

    # Soft feminine nasolabial crease & sculpted cheekbone hollow shadow
    nl_warp = (n_macro - 0.5) * 0.0018
    nl_x_curve = 0.0170 + np.clip((subnasale_z - pz) / 0.036, 0.0, 1.0) * 0.018 + nl_warp
    nl_mask = np.exp(-((ax - nl_x_curve) / 0.0040) ** 2) * _smoothstep(subnasale_z + 0.005, subnasale_z - 0.004, pz) * _smoothstep(mouth_z - 0.018, mouth_z - 0.003, pz) * _smoothstep(-0.084, -0.110, py) * outer_skin_only
    skin_rgb *= (1.0 - nl_mask * 0.14)[..., None]

    hollow_ao = np.exp(-((ax - 0.045) / 0.014) ** 2 - ((pz - (mouth_z + 0.022)) / 0.016) ** 2) * _smoothstep(-0.046, -0.084, py) * outer_skin_only
    skin_rgb *= (1.0 - hollow_ao * 0.15)[..., None]

    # Natural rose-neutral lips (#B47972) with crisp cupid's bow & balanced fullness matching refs/front.jpg!
    lip_hw = 0.0235
    lip_x_fall = _smoothstep(lip_hw + 0.0024, lip_hw - 0.0040, ax)
    cupid = 0.0014 * np.cos(np.clip(ax / 0.0095, 0.0, 1.0) * math.pi) * _smoothstep(0.0115, 0.002, ax)
    lip_up_env = np.exp(-((pz - (mouth_z + 0.0038 + cupid * 0.5)) / 0.0031) ** 2)
    lip_lo_env = np.exp(-((pz - (mouth_z - 0.0040)) / 0.0037) ** 2)
    lip_mask = np.clip((lip_up_env * 0.90 + lip_lo_env * 1.0) * lip_x_fall * _smoothstep(-0.106, -0.118, py) * outer_skin_only, 0.0, 1.0)
    lip_col = _hex_srgb(lip_hex)[None, :] * np.array([[0.90, 0.88, 0.88]], dtype=np.float32) * (0.94 + 0.10 * n_fine[..., None])
    skin_rgb = skin_rgb * (1.0 - lip_mask[..., None] * 0.68) + lip_col * (lip_mask[..., None] * 0.68)
    mouth_seam = np.exp(-((pz - (mouth_z + 0.0001)) / 0.0012) ** 2) * _smoothstep(lip_hw + 0.0005, lip_hw - 0.0038, ax) * _smoothstep(-0.106, -0.118, py) * outer_skin_only
    skin_rgb *= (1.0 - mouth_seam * 0.30)[..., None]

    # Subtle ear concha AO
    ear_inner = _smoothstep(0.064, 0.077, ax) * np.exp(-((pz - ear_cz) / 0.020) ** 2 - ((py - ear_cy) / 0.011) ** 2) * _smoothstep(0.28, -0.35, np.abs(nx)) * outer_skin_only
    skin_rgb *= (1.0 - ear_inner * 0.36)[..., None]

    # 2. Clean smooth feathered neutral dark-chestnut root undercoat (ZERO coarse speckled buzz-cut noise!)
    head_cy = -0.012
    rel_y = py - head_cy
    theta = np.arctan2(ax, -rel_y)
    z_hl = np.array([hairline_fn(float(t)) for t in theta], dtype=np.float32)
    # Tight soft 8 mm root blend tucked cleanly right under the 96-seg HairScalpCap edge
    fade_w = 0.008 + 0.004 * _smoothstep(1.90, 3.00, theta)
    hair_m = _smoothstep(z_hl - fade_w * 0.25, z_hl + fade_w * 0.75, pz)
    ear_dist = np.sqrt(((py - ear_cy) / 0.018) ** 2 + ((pz - ear_cz) / 0.032) ** 2)
    ear_ex = _smoothstep(0.066, 0.072, ax) * _smoothstep(1.06, 0.80, ear_dist)
    hair_density = np.clip(hair_m * (1.0 - ear_ex) * outer_skin_only, 0.0, 1.0)
    # Subtle fine combed fiber variation (high-frequency smooth tone, zero blotchy stipple)
    strand_n = _value_noise_3d(px * 4.5, py * 0.8, pz * 1.4, 960.0, seed=521)
    strand_tex = 0.68 + 0.32 * _smoothstep(0.25, 0.75, strand_n)
    hair_root_col = _hex_srgb(hair_dark_hex) * (0.90 + 0.16 * strand_tex[..., None])
    root_alpha = np.clip(hair_density * 0.90, 0.0, 1.0)
    skin_rgb = skin_rgb * (1.0 - root_alpha[..., None]) + hair_root_col * root_alpha[..., None]

    # Under-chin & jawline occlusion shading
    under_chin_ao = _smoothstep(0.20, -0.78, nz) * _smoothstep(1.545, 1.505, pz) * _smoothstep(-0.025, -0.095, py) * 0.30 * outer_skin_only
    skin_rgb *= (1.0 - under_chin_ao)[..., None]

    # Save 2K head_albedo.png with edge dilation
    albedo = np.zeros((h, w, 4), dtype=np.float32)
    albedo[..., :3] = target_mid * 0.80
    albedo[..., 3] = 1.0
    albedo[ys_idx, xs_idx, :3] = np.clip(skin_rgb, 0.0, 1.0)
    albedo = _dilate_rgba(albedo, uv_mask, iterations=12)
    albedo[..., 3] = 1.0
    albedo_path = _save_rgba_png(albedo, out_dir / "head_albedo.png", colorspace="sRGB")

    # 3. 2K Roughness Map (Non-Color — bare skin matte-to-satin 0.42..0.64, scalp hair 0.56..0.74)
    t_zone = (
        np.exp(-(ax / 0.020) ** 2 - ((pz - (nose_z + 0.016)) / 0.030) ** 2) * front_mask * 0.80
        + np.exp(-(ax / 0.044) ** 2 - ((pz - (brow_z + 0.022)) / 0.020) ** 2) * front_mask * 0.56
        + np.exp(-((ax - 0.038) / 0.018) ** 2 - ((pz - (eye_z - 0.020)) / 0.012) ** 2) * front_mask * 0.42
    )
    t_zone = np.clip(t_zone, 0.0, 1.0)
    pore_r_noise = (n_pore - 0.5) * 0.048 + (n_pebble - 0.5) * 0.032 + (n_med - 0.5) * 0.026
    bare_r = np.clip(0.575 - 0.115 * t_zone - 0.085 * lip_mask + pore_r_noise, 0.42, 0.64)
    hair_r = np.clip(0.58 + 0.14 * (1.0 - strand_tex), 0.54, 0.74)
    r_val = np.clip(bare_r * (1.0 - root_alpha) + hair_r * root_alpha, 0.42, 0.74)
    rough = np.full((h, w, 4), 0.56, dtype=np.float32)
    rough[..., 3] = 1.0
    rough[ys_idx, xs_idx, 0] = r_val
    rough[ys_idx, xs_idx, 1] = r_val
    rough[ys_idx, xs_idx, 2] = r_val
    rough = _dilate_rgba(rough, uv_mask, iterations=12)
    rough[..., 3] = 1.0
    rough_path = _save_rgba_png(rough, out_dir / "head_roughness.png", colorspace="Non-Color")

    # 4. Balanced Photographic 2K OpenGL +Y Normal Map (target std ~9-12, natural ~28-32yo skin!)
    neck_damp = 0.25 + 0.75 * _smoothstep(1.48, 1.56, pz)
    pore_zone = _smoothstep(0.086, 0.016, ax) * front_mask * (1.0 - lip_mask * 0.85) * (1.0 - root_alpha * 0.85)
    pore_h = ((n_pore - 0.5) * 0.34 + (n_pebble - 0.5) * 0.16 + (n_fine - 0.5) * 0.10) * neck_damp
    pore_pits = -np.power(np.clip(0.58 - n_pore, 0.0, 1.0), 1.68) * (0.24 + 0.32 * nose_red + 0.24 * pore_zone) * neck_damp

    fh_lines = np.zeros_like(pz)
    fh_warp = (n_macro - 0.5) * 0.0030
    for z_off, amp in ((0.020, 0.09), (0.032, 0.10)):
        z_curve = brow_z + z_off - 0.004 * (ax / 0.052) ** 2 + fh_warp
        breakup = np.clip(0.30 + 0.75 * n_med, 0.10, 1.0)
        fh_lines -= amp * breakup * np.exp(-((pz - z_curve) / 0.0020) ** 2) * _smoothstep(0.052, 0.015, ax) * _smoothstep(-0.084, -0.108, py) * outer_skin_only

    dx_eye = ax - (eye_x + 0.018)
    dz_eye = pz - eye_z
    cf_env = np.exp(-((dx_eye - 0.007) / 0.010) ** 2 - (dz_eye / 0.010) ** 2) * _smoothstep(-0.070, -0.094, py) * outer_skin_only
    cf_angle = np.arctan2(dz_eye, np.maximum(dx_eye, 1e-4))
    cf_lines = -0.14 * cf_env * np.power(np.clip(np.cos(cf_angle * 6.0 + (n_med - 0.5) * 0.7), 0.0, 1.0), 3.6) * _smoothstep(-0.001, 0.004, dx_eye)

    nl_h = -0.34 * nl_mask
    lip_lines = -0.22 * lip_mask * np.power(np.clip(np.sin(px * 980.0 + n_med * 3.0), 0.0, 1.0), 3.0)
    tt_curve = eye_z - 0.0124 + 0.0028 * ((ax - eye_x) / 0.017) ** 2 + (n_med - 0.5) * 0.0008
    teartrough = -0.20 * np.exp(-((pz - tt_curve) / 0.0021) ** 2) * np.exp(-((ax - (eye_x - 0.001)) / 0.016) ** 2) * _smoothstep(-0.084, -0.102, py) * _smoothstep(eye_z - 0.004, eye_z - 0.008, pz) * outer_skin_only
    scalp_h = root_alpha * (strand_tex - 0.35) * 0.56

    height_1d = (pore_h * 0.52 + pore_pits * 0.46 + fh_lines + cf_lines + nl_h + lip_lines + teartrough + scalp_h) * outer_skin_only
    height_img = np.zeros((h, w), dtype=np.float32)
    height_img[ys_idx, xs_idx] = height_1d
    h_dil = _dilate_rgba(np.repeat(height_img[..., None], 4, axis=-1), uv_mask, iterations=4)[..., 0]
    nrm_full = _height_to_opengl_normal(h_dil, strength=1.55)

    normal_rgba = np.zeros((h, w, 4), dtype=np.float32)
    normal_rgba[..., 0] = 0.5
    normal_rgba[..., 1] = 0.5
    normal_rgba[..., 2] = 1.0
    normal_rgba[..., 3] = 1.0
    normal_rgba[ys_idx, xs_idx, :3] = nrm_full[ys_idx, xs_idx, :3]
    normal_rgba = _dilate_rgba(normal_rgba, uv_mask, iterations=8)
    normal_rgba[..., 3] = 1.0
    normal_path = _save_rgba_png(normal_rgba, out_dir / "head_normal.png", colorspace="Non-Color")

    # 5. Cool Slate-Blue Eye Texture (1024x1024 sRGB, #6E8594 + #2A3640 limbal ring)
    eye_path = _generate_slate_blue_eye(mpfb_eye_path, out_dir / "blue_eye.png")

    # 6. Feathered Eyebrow & Upper Lash Cards
    eb_path = _generate_eyebrow_texture(out_dir / "eyebrow_elena.png", brow_hex=brow_hex)
    el_path = _generate_eyelash_texture(out_dir / "eyelash_elena.png")

    # 7. Multi-Tone Dark Chestnut-Brown 2K Hair Strand & Scalp Cap Maps
    hair_info = _generate_hair_strand_maps(
        out_dir, size=2048, hair_dark_hex=hair_dark_hex, hair_light_hex=hair_light_hex,
    )

    n_active = normal_rgba[ys_idx, xs_idx, :3] * 255.0
    r_active = rough[ys_idx, xs_idx, 0]
    info = {
        "skin_tex_size": h,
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
