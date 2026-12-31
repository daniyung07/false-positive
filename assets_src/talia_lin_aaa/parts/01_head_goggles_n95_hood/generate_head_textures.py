"""Vectorized NumPy 2K/1K PBR texture generator for 01_head_goggles_n95_hood (#04 Dr. Talia 'Doc' Lin).

Runs inside Blender 5.3.1 bundled Python 3.13 (NumPy, zero PIL dependency).
Generates and saves all packed PBR maps:
  1. East Asian Female 2K Skin (`head_albedo.png`, `head_normal.png` OpenGL +Y, `head_roughness.png` [0.42..0.66])
  2. Rich Dark-Brown East Asian Eye (`brown_eye_talia.png`, 1024x1024 RGBA)
  3. Feathered Dark East Asian Eyebrows (`eyebrow_talia.png`, 1024x512 RGBA) & Eyelashes (`eyelash_talia.png`, 1024x256 RGBA)
  4. Dark Black-Brown Bangs / Wisps (`hair_bangs_albedo.png` RGBA, `hair_bangs_normal.png` OpenGL +Y, `hair_bangs_roughness.png` [0.68..0.84])
  5. Molded White 3M N95 Nonwoven Cup (`n95_cup_albedo.png`, `n95_cup_normal.png` OpenGL +Y, `n95_cup_roughness.png` [0.78..0.92])
  6. Yellow Braided Elastic N95 Straps (`n95_strap_albedo.png`, `n95_strap_normal.png` OpenGL +Y)
  7. Weathered Crinkled Off-White Tyvek Hood (`tyvek_hood_albedo.png`, `tyvek_hood_normal.png` OpenGL +Y, `tyvek_hood_roughness.png` [0.58..0.84])

All normal maps strictly follow OpenGL +Y tangent space (mean_B > 210, mean_R/G ~ 127.5).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Tuple

import bpy
import numpy as np


# ---------------------------------------------------------------------------
# Low-level Image I/O & Vectorized 2D/3D Noise Primitives
# ---------------------------------------------------------------------------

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
    """Load an image via Blender as float32 RGBA (H, W, 4), row 0 = TOP (v=1)."""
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
    return (
        (tex[y0, x0] * (1.0 - wx) + tex[y0, x1] * wx) * (1.0 - wy)
        + (tex[y1, x0] * (1.0 - wx) + tex[y1, x1] * wx) * wy
    )


def _hex_srgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def _smoothstep(edge0: float | np.ndarray, edge1: float | np.ndarray, x: np.ndarray) -> np.ndarray:
    denom = np.maximum(np.abs(edge1 - edge0), 1e-6)
    t = np.clip((x - edge0) / np.where(edge1 >= edge0, denom, -denom), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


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


def _hash2(ix: np.ndarray, iy: np.ndarray, seed: int = 0) -> np.ndarray:
    n = ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + seed * 1442695041
    n = (n ^ (n >> 13)) * 1274126177
    n = n ^ (n >> 16)
    return ((n & 0x7FFFFFFF).astype(np.float32)) / float(0x7FFFFFFF)


def _value_noise_2d(u: np.ndarray, v: np.ndarray, freq_u: float, freq_v: float, seed: int = 0, tile_u: int = 0) -> np.ndarray:
    pu = u * freq_u
    pv = v * freq_v
    iu = np.floor(pu).astype(np.int32)
    iv = np.floor(pv).astype(np.int32)
    fu = pu - iu
    fv = pv - iv
    su = fu * fu * (3.0 - 2.0 * fu)
    sv = fv * fv * (3.0 - 2.0 * fv)
    iu1 = iu + 1
    if tile_u > 0:
        iu = np.mod(iu, tile_u)
        iu1 = np.mod(iu1, tile_u)
    c00 = _hash2(iu, iv, seed)
    c10 = _hash2(iu1, iv, seed)
    c01 = _hash2(iu, iv + 1, seed)
    c11 = _hash2(iu1, iv + 1, seed)
    x0 = c00 + (c10 - c00) * su
    x1 = c01 + (c11 - c01) * su
    return x0 + (x1 - x0) * sv


def _voronoi_crinkle_2d(
    u: np.ndarray,
    v: np.ndarray,
    freq_u: int,
    freq_v: int,
    seed: int = 11,
    tile_u: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (edge_dist_f2_minus_f1, cell_slope) for crisp angular DuPont Tyvek papery facets."""
    pu = u * float(freq_u)
    pv = v * float(freq_v)
    iu = np.floor(pu).astype(np.int32)
    iv = np.floor(pv).astype(np.int32)
    fu = pu - iu
    fv = pv - iv

    d1 = np.full_like(pu, 10.0, dtype=np.float32)
    d2 = np.full_like(pu, 10.0, dtype=np.float32)
    best_h = np.zeros_like(pu, dtype=np.float32)

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cu = iu + dx
            cv = iv + dy
            cu_h = np.mod(cu, freq_u) if tile_u else cu
            rx = _hash2(cu_h, cv, seed)
            ry = _hash2(cu_h, cv, seed + 97)
            rh = _hash2(cu_h, cv, seed + 211)
            du = (float(dx) + rx) - fu
            dv = (float(dy) + ry) - fv
            dist = np.sqrt(du * du + dv * dv)
            closer1 = dist < d1
            d2 = np.where(closer1, d1, np.minimum(d2, dist))
            d1 = np.where(closer1, dist, d1)
            best_h = np.where(closer1, rh, best_h)

    edge = np.clip(d2 - d1, 0.0, 1.0)
    return edge, best_h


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


def _box_blur_2d(img: np.ndarray, radius: int = 1, passes: int = 1) -> np.ndarray:
    out = img.astype(np.float32).copy()
    for _ in range(passes):
        p = np.pad(out, ((0, 0), (radius, radius)), mode="edge")
        acc = np.zeros_like(out)
        for k in range(-radius, radius + 1):
            acc += p[:, radius + k : radius + k + out.shape[1]]
        out = acc / float(2 * radius + 1)
        p = np.pad(out, ((radius, radius), (0, 0)), mode="edge")
        acc = np.zeros_like(out)
        for k in range(-radius, radius + 1):
            acc += p[radius + k : radius + k + out.shape[0], :]
        out = acc / float(2 * radius + 1)
    return out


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


# ---------------------------------------------------------------------------
# 1. Eyebrow, Eyelash, Hair Bangs & Dark-Brown Eye Textures
# ---------------------------------------------------------------------------

def _generate_eyebrow_texture(path: Path, width: int = 1024, height: int = 512) -> Path:
    """Paint ~1250 feathered dark black-brown East Asian female brow hairs with soft natural arch."""
    rng = np.random.default_rng(7129)
    canvas = np.zeros((height, width, 4), dtype=np.float32)

    n_hairs = 1280
    for _ in range(n_hairs):
        u0 = float(rng.beta(1.50, 1.85)) * 0.90 + 0.03
        if u0 > 0.78 and rng.random() > (1.0 - (u0 - 0.78) / 0.20) * 0.85:
            continue
        if u0 < 0.10 and rng.random() > (u0 / 0.10) * 0.72 + 0.28:
            continue

        # Soft fuller straight-to-gently-arched East Asian female eyebrow matching refs/front.jpg
        arch_v = (
            0.47
            + 0.095 * math.sin(min(1.0, u0 / 0.92) * math.pi * 0.86)
            - 0.010 * (1.0 - min(1.0, u0 / 0.18))
            - 0.115 * max(0.0, u0 - 0.64) ** 1.18 * 1.90
        )
        in_env = 0.92 + 0.18 * min(1.0, u0 / 0.16)
        out_env = max(0.28, 1.0 - 0.72 * (max(0.0, u0 - 0.44) / 0.54) ** 1.15)
        half_b = 0.340 * in_env * out_env

        is_stray = rng.random() < 0.07
        spread_sigma = half_b * (0.54 if is_stray else 0.42)
        v0 = arch_v + float(np.clip(rng.normal(0.0, spread_sigma), -half_b * 1.06, half_b * 1.06))

        t_inner = max(0.0, min(1.0, (0.22 - u0) / 0.20))
        t_outer = max(0.0, min(1.0, (u0 - 0.56) / 0.38))
        rel_v = (v0 - arch_v) / max(half_b, 0.04)
        ang_inner = rng.uniform(0.82, 1.16)
        ang_mid = -0.26 * rel_v + rng.uniform(0.04, 0.20)
        ang_out = -0.20 * rel_v - rng.uniform(0.18, 0.36)
        ang = t_inner * ang_inner + (1.0 - t_inner) * ((1.0 - t_outer) * ang_mid + t_outer * ang_out)
        ang += rng.uniform(-0.07, 0.07)

        length = rng.uniform(0.078, 0.136) * (0.88 + 0.18 * (1.0 - u0 * 0.46))
        curv = rng.uniform(-0.16, 0.10)
        thick_root = rng.uniform(1.85, 3.30) * (0.76 if is_stray else 1.0)

        pick = rng.random()
        if pick < 0.24:
            col = np.array([0.125, 0.092, 0.070], dtype=np.float32) * rng.uniform(0.88, 1.16)
        else:
            col = np.array([0.058, 0.042, 0.032], dtype=np.float32) * rng.uniform(0.85, 1.24)

        h_alpha = rng.uniform(0.84, 0.98) * (0.74 + 0.26 * min(1.0, u0 / 0.14))
        if is_stray:
            h_alpha *= rng.uniform(0.48, 0.74)

        ts = np.linspace(0.0, 1.0, 8, dtype=np.float32)
        us = np.clip(u0 + math.cos(ang) * length * ts, 0.015, 0.962)
        vs = np.clip(v0 + math.sin(ang) * length * ts * 1.44 + curv * (ts * ts) * 0.042, 0.03, 0.97)
        pxs = us * (width - 1)
        pys = (1.0 - vs) * (height - 1)
        tail_f = np.clip((0.960 - us) / 0.06, 0.0, 1.0)
        radii = thick_root * (1.0 - 0.80 * (ts ** 1.2)) * (0.52 + 0.48 * np.minimum(1.0, ts * 5.0))
        alphas = h_alpha * (1.0 - 0.48 * (ts ** 1.4)) * (0.50 + 0.50 * np.minimum(1.0, ts * 5.5)) * tail_f
        _draw_smooth_stroke(canvas, pxs, pys, radii, col, alphas)

    alpha_raw = canvas[..., 3].copy()
    alpha_raw[:4, :] = 0.0
    alpha_raw[-4:, :] = 0.0
    alpha_raw[:, :4] = 0.0
    alpha_raw[:, -4:] = 0.0
    bled = _dilate_rgba(np.dstack([canvas[..., :3], np.ones((height, width), dtype=np.float32)]), alpha_raw > 0.06, iterations=8)
    out = np.dstack([np.clip(bled[..., :3], 0.02, 0.80), alpha_raw])
    return _save_rgba_png(out, path, colorspace="sRGB")


def _generate_eyelash_texture(path: Path, width: int = 1024, height: int = 256) -> Path:
    """Paint delicate natural East Asian dark black-brown upper lash-line hairs."""
    rng = np.random.default_rng(7213)
    canvas = np.zeros((height, width, 4), dtype=np.float32)
    u_arr = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    v_arr = np.linspace(1.0, 0.0, height, dtype=np.float32)[:, None]
    root_env = np.exp(-((v_arr - 0.11) / 0.065) ** 2) * _smoothstep(0.04, 0.16, u_arr) * _smoothstep(0.96, 0.84, u_arr)
    canvas[..., 0] = 0.045
    canvas[..., 1] = 0.034
    canvas[..., 2] = 0.026
    canvas[..., 3] = np.clip(root_env * 0.86, 0.0, 1.0)

    n_lashes = 96
    for _ in range(n_lashes):
        u0 = rng.uniform(0.06, 0.94)
        v0 = rng.uniform(0.06, 0.12)
        ang = 1.54 - 0.38 * (u0 - 0.32) + rng.uniform(-0.11, 0.11)
        length = rng.uniform(0.38, 0.68) * (0.72 + 0.36 * u0)
        curv = rng.uniform(0.04, 0.14)
        thick_root = rng.uniform(1.6, 2.8)
        col = np.array([0.044, 0.032, 0.025], dtype=np.float32) * rng.uniform(0.75, 1.25)

        ts = np.linspace(0.0, 1.0, 6, dtype=np.float32)
        us = np.clip(u0 + math.cos(ang) * length * ts * 0.28, 0.015, 0.985)
        vs = np.clip(v0 + math.sin(ang) * length * ts - curv * (ts * ts) * 0.10, 0.03, 0.97)
        pxs = us * (width - 1)
        pys = (1.0 - vs) * (height - 1)
        radii = thick_root * (1.0 - 0.88 * (ts ** 1.15))
        alphas = 0.92 * (1.0 - 0.40 * (ts ** 1.5))
        _draw_smooth_stroke(canvas, pxs, pys, radii, col, alphas)

    alpha_raw = canvas[..., 3].copy()
    alpha_raw[:4, :] = 0.0
    alpha_raw[-4:, :] = 0.0
    alpha_raw[:, :4] = 0.0
    alpha_raw[:, -4:] = 0.0
    bled = _dilate_rgba(np.dstack([canvas[..., :3], np.ones((height, width), dtype=np.float32)]), alpha_raw > 0.06, iterations=8)
    out = np.dstack([np.clip(bled[..., :3], 0.02, 0.70), alpha_raw])
    return _save_rgba_png(out, path, colorspace="sRGB")


def _generate_hair_bangs_maps(out_dir: Path, size: int = 1024, hair_hex: str = "#1B130D") -> Dict[str, object]:
    """Generate 1K matte dark black-brown hair wisp/bang cards (albedo RGBA, OpenGL +Y normal, roughness >= 0.68).

    UV convention: U runs along curved hairline sweep (0=parted center-top, 1=temple tuck),
    V runs across fringe height (0=upper root tucked inside hood, 1=soft wispy feathered forehead edge).
    """
    rng = np.random.default_rng(7349)
    base_col = _hex_srgb(hair_hex)  # #1B130D
    root_dark = base_col * np.array([0.74, 0.70, 0.66], dtype=np.float32)
    mid_col = base_col * np.array([1.15, 1.05, 0.96], dtype=np.float32)
    warm_hi = base_col * np.array([1.50, 1.34, 1.18], dtype=np.float32)

    canvas = np.zeros((size, size, 4), dtype=np.float32)
    hfield = np.zeros((size, size), dtype=np.float32)
    rfield = np.full((size, size), 0.76, dtype=np.float32)

    # Silky fine side-swept East Asian hairline strands: dense under hood edge (v=0..0.42), airy wispy tips (v=0.45..0.90)
    n_strands = 320
    for _ in range(n_strands):
        is_wisp = rng.random() < 0.34
        v0 = float(rng.beta(1.15, 2.8)) * 0.56 + 0.04 if not is_wisp else float(rng.uniform(0.36, 0.84))
        u_start = float(rng.uniform(0.03, 0.25)) if not is_wisp else float(rng.uniform(0.10, 0.45))
        u_end = float(rng.uniform(0.75, 0.97))
        v_drift = float(rng.uniform(-0.04, 0.12)) if is_wisp else float(rng.uniform(-0.03, 0.06))
        wave_amp = float(rng.uniform(0.003, 0.012))
        wave_ph = float(rng.uniform(0.0, math.pi * 2.0))
        ts = np.linspace(0.0, 1.0, 18, dtype=np.float32)
        us = u_start + (u_end - u_start) * ts
        vs = np.clip(v0 + v_drift * (ts ** 1.2) + wave_amp * np.sin(ts * math.pi * 1.4 + wave_ph), 0.03, 0.96)
        pxs = us * (size - 1)
        pys = (1.0 - vs) * (size - 1)

        thick = float(rng.uniform(0.85, 1.75)) if is_wisp else float(rng.uniform(1.35, 2.45))
        radii = thick * (0.48 + 0.52 * np.sin(ts * math.pi))
        end_fade = _smoothstep(0.0, 0.16, ts) * _smoothstep(1.0, 0.78, ts)
        low_fade = _smoothstep(0.88, 0.46, vs) if not is_wisp else _smoothstep(0.96, 0.62, vs)
        alpha_base = float(rng.uniform(0.72, 0.92)) if not is_wisp else float(rng.uniform(0.38, 0.68))
        alphas = alpha_base * end_fade * low_fade

        pick = rng.random()
        if pick < 0.44:
            col = root_dark * float(rng.uniform(0.86, 1.18))
            r_val = float(rng.uniform(0.72, 0.82))
        elif pick < 0.86:
            col = mid_col * float(rng.uniform(0.86, 1.14))
            r_val = float(rng.uniform(0.70, 0.79))
        else:
            col = warm_hi * float(rng.uniform(0.86, 1.10))
            r_val = float(rng.uniform(0.69, 0.76))

        _draw_smooth_stroke(canvas, pxs, pys, radii, np.clip(col, 0.02, 0.32), alphas, hfield, float(rng.uniform(0.55, 0.90)))
        pad = int(math.ceil(thick)) + 1
        for k in range(0, len(pxs), 3):
            cx, cy = int(round(float(pxs[k]))), int(round(float(pys[k])))
            rfield[max(0, cy - pad) : min(size, cy + pad + 1), max(0, cx - pad) : min(size, cx + pad + 1)] = (
                0.65 * rfield[max(0, cy - pad) : min(size, cy + pad + 1), max(0, cx - pad) : min(size, cx + pad + 1)]
                + 0.35 * r_val
            )

    u_grid = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v_grid = np.linspace(1.0, 0.0, size, dtype=np.float32)[:, None]

    alpha_raw = canvas[..., 3].copy()
    edge_soft = _smoothstep(0.02, 0.16, u_grid) * _smoothstep(0.98, 0.84, u_grid) * _smoothstep(0.02, 0.08, v_grid) * _smoothstep(0.97, 0.70, v_grid)
    alpha_raw = np.clip(alpha_raw * edge_soft, 0.0, 1.0)
    alpha_raw[:4, :] = 0.0
    alpha_raw[-4:, :] = 0.0
    alpha_raw[:, :4] = 0.0
    alpha_raw[:, -4:] = 0.0
    opaque_mask = alpha_raw > 0.06

    alb_bled = _dilate_rgba(np.dstack([canvas[..., :3], np.ones((size, size), dtype=np.float32)]), opaque_mask, iterations=18)
    alb_out = np.dstack([np.clip(alb_bled[..., :3], 0.02, 0.32), np.clip(alpha_raw, 0.0, 1.0)])
    alb_path = _save_rgba_png(alb_out, out_dir / "hair_bangs_albedo.png", colorspace="sRGB")

    bundle_h = 0.14 * np.sin(v_grid * math.pi * 18.0) + 0.07 * np.cos(v_grid * math.pi * 35.0)
    h_tot = hfield * 0.90 + bundle_h * (alpha_raw > 0.05)
    nrm_out = _height_to_opengl_normal(h_tot, strength=1.40)
    nrm_out = _dilate_rgba(nrm_out, opaque_mask, iterations=10)
    nrm_out[..., 3] = 1.0
    nrm_path = _save_rgba_png(nrm_out, out_dir / "hair_bangs_normal.png", colorspace="Non-Color")

    r_tip = np.clip(rfield + 0.04 * _smoothstep(0.65, 1.0, v_grid), 0.70, 0.84)
    r_out = np.dstack([r_tip, r_tip, r_tip, np.ones((size, size), dtype=np.float32)])
    r_out = _dilate_rgba(r_out, opaque_mask, iterations=10)
    r_out[..., 3] = 1.0
    r_path = _save_rgba_png(r_out, out_dir / "hair_bangs_roughness.png", colorspace="Non-Color")

    n_act = nrm_out[opaque_mask, :3] * 255.0
    return {
        "hair_bangs_albedo": str(alb_path),
        "hair_bangs_normal": str(nrm_path),
        "hair_bangs_roughness": str(r_path),
        "hair_bangs_normal_mean_rgb": [round(float(n_act[:, i].mean()), 1) for i in range(3)],
        "hair_bangs_roughness_min_max": [round(float(r_tip.min()), 4), round(float(r_tip.max()), 4)],
    }


def _generate_eye_texture(mpfb_eye_path: Path, out_path: Path) -> Path:
    """Rich expressive East Asian dark-brown iris + clean white sclera + natural upper-lid AO."""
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

    iris_w = _smoothstep(0.036, 0.050, d_eye) * _smoothstep(0.124, 0.104, d_eye)
    limbal = np.exp(-((d_eye - 0.114) / 0.011) ** 2)
    sclera_w = _smoothstep(0.122, 0.148, d_eye) * _smoothstep(0.295, 0.235, d_eye)

    eye_rgb = eye_rgb * (1.0 - sclera_w[..., None] * np.array([0.01, 0.02, 0.03], dtype=np.float32))
    eye_rgb = eye_rgb * (1.0 - iris_w[..., None] * np.array([0.30, 0.42, 0.54], dtype=np.float32))
    eye_rgb = eye_rgb * (1.0 - limbal[..., None] * 0.55)
    top_ao1 = np.clip((ev - 0.340) / 0.12, 0.0, 1.0) * _smoothstep(0.28, 0.10, d1)
    top_ao2 = np.clip((ev - 0.740) / 0.12, 0.0, 1.0) * _smoothstep(0.28, 0.10, d2)
    eye_rgb *= (1.0 - np.maximum(top_ao1, top_ao2)[..., None] * 0.24)
    eye_out = np.dstack([np.clip(eye_rgb, 0.0, 1.0), eye_a])
    return _save_rgba_png(eye_out, out_path, colorspace="sRGB")


# ---------------------------------------------------------------------------
# 2. Molded White 3M N95 Nonwoven Cup & Yellow Elastic Straps PBR Textures
# ---------------------------------------------------------------------------

def _generate_n95_maps(out_dir: Path, size: int = 1024, n95_hex: str = "#DCDCD7", strap_hex: str = "#B1985D") -> Dict[str, object]:
    """Generate 1K melt-blown nonwoven N95 cup maps (albedo, OpenGL +Y normal, roughness [0.78..0.92]) + yellow strap maps.

    Cup UV convention: u = azimuth [0..1] around cup, v = radial [0=dome apex, 1=outer thermo-bonded perimeter rim].
    """
    u_g = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v_g = np.linspace(1.0, 0.0, size, dtype=np.float32)[:, None]

    base_rgb = _hex_srgb(n95_hex)  # #DCDCD7

    n_macro = _value_noise_2d(u_g, v_g, 10.0, 8.0, seed=301, tile_u=10)
    n_med = _value_noise_2d(u_g, v_g, 38.0, 32.0, seed=313, tile_u=38)
    n_felt1 = _value_noise_2d(u_g, v_g, 140.0, 120.0, seed=331, tile_u=140)
    n_felt2 = _value_noise_2d(u_g, v_g, 290.0, 260.0, seed=347, tile_u=290)

    rib1 = np.exp(-((v_g - 0.42) / 0.018) ** 2) * 0.45
    rib2 = np.exp(-((v_g - 0.66) / 0.018) ** 2) * 0.55
    rim_band = _smoothstep(0.84, 0.89, v_g)
    rim_groove = np.exp(-((v_g - 0.865) / 0.010) ** 2)
    dot_u = np.sin(u_g * math.pi * 2.0 * 96.0)
    dot_v = np.sin(v_g * math.pi * 2.0 * 44.0)
    weld_dots = np.clip(dot_u * dot_v, 0.0, 1.0) * rim_band * _smoothstep(0.985, 0.94, v_g)

    dust_col = np.array([0.74, 0.72, 0.68], dtype=np.float32)
    dust_w = np.clip(0.14 * (n_macro - 0.35) + 0.16 * rim_band + 0.12 * rim_groove, 0.0, 0.36)
    alb_rgb = base_rgb[None, None, :] * (0.97 + 0.06 * (n_med - 0.5) + 0.03 * (n_felt1 - 0.5))[..., None]
    alb_rgb = alb_rgb * (1.0 - dust_w[..., None]) + dust_col[None, None, :] * dust_w[..., None]
    alb_rgb *= (1.0 - 0.06 * rim_groove - 0.035 * (rib1 + rib2))[..., None]
    alb_out = np.dstack([np.clip(alb_rgb, 0.0, 1.0), np.ones((size, size), dtype=np.float32)])
    alb_path = _save_rgba_png(alb_out, out_dir / "n95_cup_albedo.png", colorspace="sRGB")

    h_cup = (
        (n_felt1 - 0.5) * 0.42
        + (n_felt2 - 0.5) * 0.28
        + (n_med - 0.5) * 0.18
        - 0.45 * rim_groove
        - 0.22 * (rib1 + rib2)
        - 0.40 * weld_dots
    )
    nrm_cup = _height_to_opengl_normal(h_cup, strength=1.85)
    nrm_path = _save_rgba_png(nrm_cup, out_dir / "n95_cup_normal.png", colorspace="Non-Color")

    r_cup = np.clip(0.855 + (n_felt1 - 0.5) * 0.08 + (n_macro - 0.5) * 0.05 - 0.04 * weld_dots, 0.785, 0.915)
    r_out = np.dstack([r_cup, r_cup, r_cup, np.ones((size, size), dtype=np.float32)])
    r_path = _save_rgba_png(r_out, out_dir / "n95_cup_roughness.png", colorspace="Non-Color")

    ss = 512
    su = np.linspace(0.0, 1.0, ss, dtype=np.float32)[None, :]
    sv = np.linspace(1.0, 0.0, ss, dtype=np.float32)[:, None]
    s_base = _hex_srgb(strap_hex)
    braid_x = np.sin(su * math.pi * 2.0 * 14.0)
    braid_y = np.sin(sv * math.pi * 2.0 * 64.0 + braid_x * 0.7)
    s_weave = 0.55 * braid_x + 0.45 * braid_y
    s_noise = _value_noise_2d(su, sv, 24.0, 48.0, seed=409, tile_u=24)
    s_alb = np.clip(s_base[None, None, :] * (0.92 + 0.14 * s_weave[..., None] * 0.5 + 0.08 * (s_noise[..., None] - 0.5)), 0.0, 1.0)
    s_alb_path = _save_rgba_png(np.dstack([s_alb, np.ones((ss, ss), dtype=np.float32)]), out_dir / "n95_strap_albedo.png", colorspace="sRGB")
    s_nrm = _height_to_opengl_normal(s_weave * 0.55 + (s_noise - 0.5) * 0.25, strength=1.45)
    s_nrm_path = _save_rgba_png(s_nrm, out_dir / "n95_strap_normal.png", colorspace="Non-Color")

    nc_255 = nrm_cup[..., :3] * 255.0
    ns_255 = s_nrm[..., :3] * 255.0
    return {
        "n95_cup_albedo": str(alb_path),
        "n95_cup_normal": str(nrm_path),
        "n95_cup_roughness": str(r_path),
        "n95_cup_normal_mean_rgb": [round(float(nc_255[..., i].mean()), 1) for i in range(3)],
        "n95_cup_normal_std_rgb": [round(float(nc_255[..., i].std()), 2) for i in range(3)],
        "n95_cup_roughness_min_max": [round(float(r_cup.min()), 4), round(float(r_cup.max()), 4)],
        "n95_strap_albedo": str(s_alb_path),
        "n95_strap_normal": str(s_nrm_path),
        "n95_strap_normal_mean_rgb": [round(float(ns_255[..., i].mean()), 1) for i in range(3)],
    }


# ---------------------------------------------------------------------------
# 3. Weathered Crinkled Off-White DuPont Tyvek® Hood 2K PBR Maps
# ---------------------------------------------------------------------------

def _generate_tyvek_hood_maps(
    out_dir: Path,
    size: int = 2048,
    tyvek_hex: str = "#C0C0BB",
    seam_hex: str = "#9A9B97",
    grime_hex: str = "#68645B",
    seam_phi_norm: float = 0.080,
) -> Dict[str, object]:
    """Generate 2K crinkled off-white DuPont Tyvek hood maps with crisp high-relief papery normal facets & clean twin seams.

    Uses properly pixel-scaled gradients (strength ~ 14.5 on broad/medium crumpled-paper ridges) so bright off-white
    Tyvek catches dramatic crisp papery folds purely from 3D + normal lighting (ZERO dark cobweb veins in albedo!).
    """
    u_g = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v_g = np.linspace(1.0, 0.0, size, dtype=np.float32)[:, None]

    base_rgb = _hex_srgb(tyvek_hex)  # #C0C0BB
    seam_rgb = _hex_srgb(seam_hex)   # #9A9B97
    grime_rgb = _hex_srgb(grime_hex) # #68645B

    # 1. Multi-angle domain-warped crumpled-paper Tyvek fold facets (100% tileable in U!)
    w_u = (_value_noise_2d(u_g, v_g, 6.0, 5.0, seed=503, tile_u=6) - 0.5) * 0.085
    w_v = (_value_noise_2d(u_g, v_g, 6.0, 5.0, seed=521, tile_u=6) - 0.5) * 0.085
    uw = np.mod(u_g + w_u, 1.0)
    vw = v_g + w_v

    # Broad angular paper-sheet folds (strong scale-compensated gradient for authentic refs/left_profile & back crinkles!)
    n_broad1 = _value_noise_2d(uw, vw, 9.0, 7.0, seed=541, tile_u=9)
    n_broad2 = _value_noise_2d(np.mod(uw + 0.37, 1.0), vw + 0.23, 15.0, 11.0, seed=563, tile_u=15)
    # Sharp V-creased folded paper ridges (1 - |2n - 1| -> flat paper facets meeting at crisp angular creases!)
    ridge_lg = 1.0 - np.abs(2.0 * n_broad1 - 1.0)
    ridge_md = 1.0 - np.abs(2.0 * n_broad2 - 1.0)

    # Secondary diagonal crumpled paper folds (adds natural side-cheek & occiput papery wrinkles!)
    w_u2 = (_value_noise_2d(u_g, v_g, 12.0, 10.0, seed=577, tile_u=12) - 0.5) * 0.045
    w_v2 = (_value_noise_2d(u_g, v_g, 12.0, 10.0, seed=593, tile_u=12) - 0.5) * 0.045
    uw2 = np.mod(u_g + w_u2, 1.0)
    vw2 = v_g + w_v2
    n_cr1 = _value_noise_2d(uw2, vw2, 24.0, 20.0, seed=607, tile_u=24)
    n_cr2 = _value_noise_2d(np.mod(uw2 + 0.19, 1.0), vw2 + 0.41, 44.0, 36.0, seed=619, tile_u=44)
    ridge_cr1 = 1.0 - np.abs(2.0 * n_cr1 - 1.0)
    ridge_cr2 = 1.0 - np.abs(2.0 * n_cr2 - 1.0)

    # Directional diagonal paper drape creases on side/back panels (matching left_profile.jpg & back.jpg!)
    diag_p = (u_g * 7.0 + v_g * 4.5 + (n_broad1 - 0.5) * 1.4) * math.pi * 2.0
    diag_p2 = (u_g * 5.0 - v_g * 6.0 + (n_broad2 - 0.5) * 1.6) * math.pi * 2.0
    diag_fold = (1.0 - np.abs(np.sin(diag_p))) * 0.6 + (1.0 - np.abs(np.sin(diag_p2))) * 0.4

    # Fine spunbond polyolefin fibrous paper micro-texture (zero Nyquist moire!)
    n_macro = _value_noise_2d(u_g, v_g, 10.0, 8.0, seed=631, tile_u=10)
    n_med = _value_noise_2d(u_g, v_g, 40.0, 32.0, seed=643, tile_u=40)
    n_fiber = _value_noise_2d(u_g, v_g, 148.0, 120.0, seed=659, tile_u=148)
    n_micro = _value_noise_2d(u_g, v_g, 280.0, 224.0, seed=673, tile_u=280)

    # 2. Fine radial elastic face-opening gathering pleats (36 crisp pleats along v=0..0.18!)
    gather_env = _smoothstep(0.22, 0.015, v_g) * _smoothstep(0.0, 0.018, v_g)
    g_phase = u_g * math.pi * 2.0 * 36.0 + (n_macro - 0.5) * 2.4 + (n_med - 0.5) * 0.65
    gather_wave = np.sin(g_phase) * 0.72 + np.sin(g_phase * 2.0 + 0.9) * 0.28
    gather_pleats = gather_wave * gather_env
    hem_stitch = np.exp(-((v_g - 0.036) / 0.0040) ** 2)

    # 3. Signature Twin Parallel Vertical Heat-Taped Seam Strips (back.jpg, front.jpg, three_quarter.jpg!)
    d_seam_l = np.abs(u_g - (0.5 + seam_phi_norm))
    d_seam_r = np.abs(u_g - (0.5 - seam_phi_norm))
    d_seam = np.minimum(d_seam_l, d_seam_r)
    seam_hw = 0.0112
    seam_band = _smoothstep(seam_hw + 0.0018, seam_hw - 0.0012, d_seam) * _smoothstep(0.018, 0.042, v_g)
    seam_edge_groove = np.exp(-((d_seam - seam_hw) / 0.0016) ** 2) * _smoothstep(0.018, 0.042, v_g)
    # Crisp horizontal pucker ripples along the twin heat-taped vertical seams (back.jpg!)
    seam_pucker = (
        np.sin(v_g * math.pi * 2.0 * 22.0 + n_macro * 3.6)
        * np.exp(-((d_seam - seam_hw) / 0.024) ** 2)
        * _smoothstep(0.06, 0.18, v_g)
    )

    # Crisp horizontal taped collar seam band near hood base (v ~ 0.945)
    collar_seam = _smoothstep(0.016, 0.006, np.abs(v_g - 0.945))
    collar_groove = np.exp(-((np.abs(v_g - 0.945) - 0.012) / 0.0022) ** 2)
    all_tape_mask = np.clip(np.maximum(seam_band, collar_seam * 0.85), 0.0, 1.0)

    neck_fold_env = _smoothstep(0.62, 0.78, v_g) * _smoothstep(0.95, 0.86, v_g)
    neck_folds = (1.0 - np.abs(np.sin(v_g * math.pi * 9.0 + (n_macro - 0.5) * 2.6))) * neck_fold_env

    # 4. CLEAN Bright Off-White Spunbond Albedo (ZERO spiderweb veins! Subtle light crease depth only!)
    clean_base = np.clip(base_rgb * 1.045, 0.0, 0.95)
    alb = clean_base[None, None, :] * (
        0.985
        + 0.036 * (n_macro - 0.5)
        + 0.020 * (n_med - 0.5)
        + 0.014 * (n_fiber - 0.5)
    )[..., None]

    # Cool-grey heat-taped seam strips (#9A9B97) cleanly blended onto twin vertical seams + collar seam!
    tape_col = seam_rgb[None, None, :] * (0.97 + 0.05 * (n_med - 0.5) + 0.025 * (n_fiber - 0.5))[..., None]
    alb = alb * (1.0 - all_tape_mask[..., None] * 0.78) + tape_col * (all_tape_mask[..., None] * 0.78)

    # Subtle natural cavity AO in radial face gathers & seam edges ONLY (clean crisp bright off-white paper!)
    crease_ao = np.clip(
        0.095 * np.clip(-gather_pleats, 0.0, 1.0)
        + 0.095 * seam_edge_groove
        + 0.065 * hem_stitch
        + 0.060 * collar_groove
        + 0.022 * (1.0 - ridge_lg) * _smoothstep(0.35, 0.92, v_g),
        0.0,
        0.20,
    )
    alb *= (1.0 - crease_ao)[..., None]

    # Subtle weathered field dust near lower collar folds
    grime_w = np.clip(_smoothstep(0.76, 0.97, v_g) * 0.12 * _smoothstep(0.38, 0.78, n_macro), 0.0, 0.14)
    alb = alb * (1.0 - grime_w[..., None]) + grime_rgb[None, None, :] * grime_w[..., None]
    alb_out = np.dstack([np.clip(alb, 0.0, 1.0), np.ones((size, size), dtype=np.float32)])
    alb_path = _save_rgba_png(alb_out, out_dir / "tyvek_hood_albedo.png", colorspace="sRGB")

    # 5. Crisp Realistic DuPont Tyvek® Crumpled-Paper OpenGL +Y Normal Map!
    # Balanced crisp paper-sheet facets (subtle broad folds + sharp fine paper crinkles, ZERO wavy wax blobs!)
    h_broad = _box_blur_2d(
        0.85 * ridge_lg + 0.70 * ridge_md + 0.42 * diag_fold * _smoothstep(0.22, 0.75, v_g) + 0.45 * neck_folds,
        radius=2,
        passes=1,
    )
    h_med_fine = _box_blur_2d(
        0.72 * ridge_cr1
        + 0.44 * ridge_cr2
        + 0.56 * gather_pleats
        - 0.36 * hem_stitch
        + 0.36 * seam_band
        - 0.46 * seam_edge_groove
        + 0.34 * seam_pucker
        + 0.24 * collar_seam
        - 0.26 * collar_groove
        + 0.14 * (n_fiber - 0.5)
        + 0.06 * (n_micro - 0.5),
        radius=1,
        passes=1,
    )
    dh_du = np.gradient(h_broad, axis=1) * 6.4 + np.gradient(h_med_fine, axis=1) * 4.8
    dh_dv = -np.gradient(h_broad, axis=0) * 6.4 - np.gradient(h_med_fine, axis=0) * 4.8
    tnx = -dh_du
    tny = -dh_dv
    tnz = np.ones_like(tnx)
    tlen = np.sqrt(tnx * tnx + tny * tny + tnz * tnz) + 1e-8
    tnx /= tlen
    tny /= tlen
    tnz /= tlen
    nrm_tyvek = np.empty((size, size, 4), dtype=np.float32)
    nrm_tyvek[..., 0] = np.clip(0.5 + 0.5 * tnx, 0.0, 1.0)
    nrm_tyvek[..., 1] = np.clip(0.5 + 0.5 * tny, 0.0, 1.0)
    nrm_tyvek[..., 2] = np.clip(0.5 + 0.5 * tnz, 0.0, 1.0)
    nrm_tyvek[..., 3] = 1.0
    nrm_path = _save_rgba_png(nrm_tyvek, out_dir / "tyvek_hood_normal.png", colorspace="Non-Color")

    # 6. Roughness Map strictly [0.58..0.84] (satin-matte papery spunbond Tyvek!)
    r_tyvek = np.clip(
        0.675
        + 0.065 * (1.0 - ridge_lg)
        + 0.045 * (1.0 - ridge_md)
        + 0.065 * all_tape_mask
        + 0.085 * grime_w
        + (n_med - 0.5) * 0.065
        + (n_fiber - 0.5) * 0.040,
        0.585,
        0.835,
    )
    r_out = np.dstack([r_tyvek, r_tyvek, r_tyvek, np.ones((size, size), dtype=np.float32)])
    r_path = _save_rgba_png(r_out, out_dir / "tyvek_hood_roughness.png", colorspace="Non-Color")

    nt_255 = nrm_tyvek[..., :3] * 255.0
    return {
        "tyvek_hood_albedo": str(alb_path),
        "tyvek_hood_normal": str(nrm_path),
        "tyvek_hood_roughness": str(r_path),
        "tyvek_hood_normal_mean_rgb": [round(float(nt_255[..., i].mean()), 1) for i in range(3)],
        "tyvek_hood_normal_std_rgb": [round(float(nt_255[..., i].std()), 2) for i in range(3)],
        "tyvek_hood_normal_b_min": round(float(nt_255[..., 2].min()), 1),
        "tyvek_hood_roughness_min_max": [round(float(r_tyvek.min()), 4), round(float(r_tyvek.max()), 4)],
    }


# ---------------------------------------------------------------------------
# 4. Master Texture Entry Point (Skin + Eye + Brows/Lashes + Hair + N95 + Tyvek)
# ---------------------------------------------------------------------------

def generate_all_talia_head_textures(
    out_dir: Path,
    uv_pos: np.ndarray,
    uv_nrm: np.ndarray,
    uv_hm08: np.ndarray,
    uv_mask: np.ndarray,
    mpfb_skin_path: Path,
    mpfb_eye_path: Path,
    landmarks: Dict[str, Tuple[float, float, float]],
    skin_hex: str = "#C0957C",
    hair_hex: str = "#1B130D",
    tyvek_hex: str = "#C0C0BB",
    seam_hex: str = "#9A9B97",
    grime_hex: str = "#68645B",
    n95_hex: str = "#DCDCD7",
    strap_hex: str = "#B1985D",
    seam_phi_norm: float = 0.080,
) -> Dict[str, object]:
    """Generate all 2K/1K PBR textures for 01_head_goggles_n95_hood and return comprehensive QA metrics."""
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

    nose_z = landmarks["nose_tip"][2]
    eye_x = abs(landmarks["eye_L"][0])
    eye_z = landmarks["eye_L"][2]
    mouth_z = landmarks["mouth_mid"][2]
    subnasale_z = landmarks["subnasale"][2]
    brow_z = landmarks["brow_L"][2]
    ear_cy = 0.5 * (landmarks["ear_L_min"][1] + landmarks["ear_L_max"][1])
    ear_cz = 0.5 * (landmarks["ear_L_min"][2] + landmarks["ear_L_max"][2])

    # Internal mouth & eye-socket mucosa islands (do not paint pores onto inner eye bag)
    is_mouth_interior = (u0 > 0.68) & (v0 < 0.185) & (py < -0.020)
    is_eye_socket_pink = (u0 < 0.22) & (v0 < 0.56) & (py < -0.030)
    is_internal_mucosa = is_mouth_interior | is_eye_socket_pink
    outer_skin_only = (~is_internal_mucosa).astype(np.float32)

    # 1. Sample MPFB CC0 young_asian_female diffuse texture on original hm08 UVs
    mh_tex = _load_image_topdown(mpfb_skin_path)
    base_rgb = _sample_bilinear(mh_tex, u0, v0)[:, :3].astype(np.float32)

    # Calibrate warm-fair East Asian female midtone to #C0957C under AgX - Punchy studio lighting
    target_srgb = _hex_srgb(skin_hex)  # #C0957C -> (0.753, 0.584, 0.486)
    target_mid = target_srgb * np.array([0.89, 0.87, 0.83], dtype=np.float32)
    forehead_sel = (ax < 0.042) & (pz > brow_z + 0.004) & (pz < brow_z + 0.036) & (py < -0.088) & (~is_internal_mucosa)
    cur_med = np.median(base_rgb[forehead_sel], axis=0) if np.any(forehead_sel) else np.array([0.78, 0.63, 0.54], dtype=np.float32)
    ratio = np.clip(target_mid / np.maximum(cur_med, 0.12), 0.56, 1.20)
    skin_rgb = np.clip(base_rgb * ratio[None, :], 0.0, 1.0)

    # Multi-scale 3D world-space skin pores & organic dermal micro-variation
    n_macro = _fbm3(px, py, pz, 32.0, octaves=3, seed=19)
    n_med = _fbm3(px, py, pz, 102.0, octaves=3, seed=59)
    n_fine = _value_noise_3d(px, py, pz, 380.0, seed=113)
    n_pebble = _value_noise_3d(px, py, pz, 720.0, seed=173)
    n_pore = _value_noise_3d(px, py, pz, 1380.0, seed=229)

    front_mask = _smoothstep(-0.010, -0.068, py) * outer_skin_only
    mottle = (n_macro - 0.5) * 0.078 + (n_med - 0.5) * 0.048 + (n_fine - 0.5) * 0.026 + (n_pore - 0.5) * 0.016
    skin_rgb = skin_rgb * (1.0 + mottle[..., None] * outer_skin_only[..., None])

    # Delicate natural warm-peach cheek & nasal-bridge tone (matching refs/front.jpg & three_quarter.jpg!)
    nose_warm = np.exp(-(ax / 0.018) ** 2 - ((pz - (nose_z + 0.012)) / 0.024) ** 2) * _smoothstep(-0.095, -0.118, py) * outer_skin_only
    cheek_blush = np.exp(-((ax - 0.038) / 0.022) ** 2 - ((pz - (eye_z - 0.019)) / 0.015) ** 2) * _smoothstep(-0.068, -0.098, py) * outer_skin_only * 0.34
    blush_w = np.clip((nose_warm * 0.16 + cheek_blush) * (0.85 + 0.3 * n_med), 0.0, 0.36)
    blush_col = np.array([0.66, 0.34, 0.27], dtype=np.float32)
    skin_rgb = skin_rgb * (1.0 - 0.18 * blush_w[..., None]) + blush_col * (0.18 * blush_w[..., None])

    # Refined East Asian orbital lid tone & gentle lash-line definition (expressive calm gaze, zero raccoon rings!)
    undereye_d = np.sqrt(((ax - eye_x) / 0.019) ** 2 + ((pz - (eye_z - 0.0105)) / 0.0075) ** 2)
    undereye = np.exp(-undereye_d ** 2) * _smoothstep(-0.078, -0.096, py) * outer_skin_only
    upper_crease = np.exp(-(((ax - (eye_x - 0.001)) / 0.020) ** 2 + ((pz - (eye_z + 0.0078)) / 0.0046) ** 2)) * _smoothstep(-0.082, -0.098, py) * outer_skin_only
    inner_canthus = np.exp(-((ax - (eye_x - 0.015)) / 0.0068) ** 2 - ((pz - (eye_z + 0.001)) / 0.0065) ** 2) * _smoothstep(-0.084, -0.099, py) * outer_skin_only
    orbit_dark = np.clip(undereye * 0.36 + upper_crease * 0.54 + inner_canthus * 0.38, 0.0, 0.65)
    orbit_col = np.array([0.33, 0.21, 0.17], dtype=np.float32)
    skin_rgb = skin_rgb * (1.0 - 0.28 * orbit_dark[..., None]) + orbit_col * (0.28 * orbit_dark[..., None])

    # Crisp subtle upper lash-root eyeliner margin so dark-brown eyes stand out clearly behind safety glasses
    lash_root = np.exp(-((pz - (eye_z + 0.0040)) / 0.0016) ** 2 - ((ax - eye_x) / 0.0135) ** 2) * _smoothstep(-0.086, -0.099, py) * outer_skin_only
    skin_rgb *= (1.0 - lash_root * 0.48)[..., None]

    # Subtle brow root shadow directly under feathered eyebrow cards
    brow_tu = np.clip((ax - 0.0105) / 0.0435, 0.0, 1.0)
    brow_zc = (
        (eye_z + 0.0170)
        + 0.0038 * np.sin(np.clip(brow_tu / 0.92, 0.0, 1.0) * math.pi * 0.85)
        - 0.0006 * (1.0 - _smoothstep(0.0, 0.20, brow_tu))
        - 0.0038 * np.power(np.maximum(0.0, brow_tu - 0.62), 1.18) * 1.90
    )
    brow_half_h = 0.0026 * (0.82 + 0.20 * _smoothstep(0.0, 0.20, brow_tu)) * (1.0 - 0.60 * _smoothstep(0.45, 1.0, brow_tu))
    brow_root_m = (
        np.exp(-((pz - brow_zc) / np.maximum(brow_half_h, 0.0013)) ** 2)
        * _smoothstep(0.010, 0.016, ax)
        * _smoothstep(0.056, 0.040, ax)
        * _smoothstep(-0.084, -0.104, py)
        * outer_skin_only
    )
    skin_rgb = skin_rgb * (1.0 - brow_root_m[..., None] * 0.14) + np.array([0.14, 0.10, 0.08], dtype=np.float32) * (brow_root_m[..., None] * 0.14)

    # Nostril cavity AO & natural lips (hidden under N95, kept anatomically clean for full completeness)
    nostril_occ = np.exp(-((ax - 0.0080) / 0.0044) ** 2 - ((pz - (nose_z - 0.008)) / 0.0038) ** 2) * _smoothstep(-0.106, -0.122, py) * _smoothstep(-0.15, -0.82, nz) * outer_skin_only
    subnose_occ = np.exp(-(ax / 0.016) ** 2 - ((pz - (subnasale_z + 0.002)) / 0.005) ** 2) * _smoothstep(-0.104, -0.122, py) * outer_skin_only * 0.35
    skin_rgb *= (1.0 - np.clip(nostril_occ * 0.78 + subnose_occ * 0.24, 0.0, 0.80))[..., None]

    lip_hw = 0.023
    lip_x_fall = _smoothstep(lip_hw + 0.0025, lip_hw - 0.004, ax)
    lip_mask = np.clip(
        (np.exp(-((pz - (mouth_z + 0.0032)) / 0.0030) ** 2) * 0.88 + np.exp(-((pz - (mouth_z - 0.0038)) / 0.0036) ** 2))
        * lip_x_fall * _smoothstep(-0.104, -0.115, py) * outer_skin_only,
        0.0, 1.0,
    )
    lip_col = np.array([0.56, 0.32, 0.28], dtype=np.float32)
    skin_rgb = skin_rgb * (1.0 - lip_mask[..., None] * 0.56) + lip_col * (lip_mask[..., None] * 0.56)

    # Dark black-brown rooted hairline on scalp (above forehead & temples so zero bald skin peeks inside hood!)
    head_cy = -0.012
    rel_y = py - head_cy
    theta = np.arctan2(ax, -rel_y)
    # Parted gently in center forehead (higher at center 1.622 m, curving smoothly down at temples ~1.588 m)
    k_th = np.array([0.00, 0.24, 0.52, 0.84, 1.15, 1.48, 1.85, 2.35, 3.1416], dtype=np.float32)
    k_hz = np.array([1.624, 1.622, 1.610, 1.592, 1.586, 1.586, 1.560, 1.518, 1.500], dtype=np.float32)
    z_hl = np.interp(theta, k_th, k_hz).astype(np.float32)
    fade_w = 0.007 + 0.005 * _smoothstep(1.80, 2.90, theta)
    hair_m = _smoothstep(z_hl - fade_w * 0.25, z_hl + fade_w * 0.75, pz)
    ear_dist = np.sqrt(((py - ear_cy) / 0.018) ** 2 + ((pz - ear_cz) / 0.030) ** 2)
    ear_ex = _smoothstep(0.072, 0.078, ax) * _smoothstep(1.04, 0.78, ear_dist)
    hair_density = np.clip(hair_m * (1.0 - ear_ex) * outer_skin_only, 0.0, 1.0)
    strand_n = 0.55 * _value_noise_3d(px * 2.4, py * 0.8, pz * 1.1, 760.0, seed=519) + 0.45 * _value_noise_3d(px * 1.4, py * 1.4, pz * 0.6, 1420.0, seed=557)
    strand_tex = _smoothstep(0.24, 0.78, strand_n)
    hair_base = _hex_srgb(hair_hex)
    scalp_col = hair_base * (0.76 + 0.26 * strand_tex[..., None])
    skin_rgb = skin_rgb * (1.0 - hair_density[..., None] * 0.92) + scalp_col * (hair_density[..., None] * 0.92)

    # Save 2K head_albedo.png
    albedo = np.zeros((h, w, 4), dtype=np.float32)
    albedo[..., :3] = target_mid * 0.80
    albedo[..., 3] = 1.0
    albedo[ys_idx, xs_idx, :3] = np.clip(skin_rgb, 0.0, 1.0)
    albedo = _dilate_rgba(albedo, uv_mask, iterations=12)
    albedo[..., 3] = 1.0
    albedo_path = _save_rgba_png(albedo, out_dir / "head_albedo.png", colorspace="sRGB")

    # 2. 2K Head Roughness Map strictly [0.42..0.66] per brief spec!
    t_zone = (
        np.exp(-(ax / 0.020) ** 2 - ((pz - (nose_z + 0.020)) / 0.032) ** 2) * front_mask * 0.82
        + np.exp(-(ax / 0.042) ** 2 - ((pz - (brow_z + 0.020)) / 0.020) ** 2) * front_mask * 0.60
        + np.exp(-((ax - 0.036) / 0.018) ** 2 - ((pz - (eye_z - 0.018)) / 0.012) ** 2) * front_mask * 0.44
    )
    t_zone = np.clip(t_zone, 0.0, 1.0)
    pore_r_noise = (n_pore - 0.5) * 0.046 + (n_pebble - 0.5) * 0.032 + (n_med - 0.5) * 0.026
    bare_r = np.clip(0.565 - 0.115 * t_zone - 0.055 * lip_mask + pore_r_noise, 0.425, 0.635)
    hair_r = np.clip(0.61 + 0.04 * (1.0 - strand_tex), 0.58, 0.655)
    r_val = np.clip(bare_r * (1.0 - hair_density) + hair_r * hair_density, 0.422, 0.658)
    rough = np.full((h, w, 4), 0.54, dtype=np.float32)
    rough[..., 3] = 1.0
    rough[ys_idx, xs_idx, 0] = r_val
    rough[ys_idx, xs_idx, 1] = r_val
    rough[ys_idx, xs_idx, 2] = r_val
    rough = _dilate_rgba(rough, uv_mask, iterations=12)
    rough[..., 3] = 1.0
    rough_path = _save_rgba_png(rough, out_dir / "head_roughness.png", colorspace="Non-Color")

    # 3. 2K Balanced Realistic East Asian Skin Pore OpenGL +Y Normal Map (young ~28yo refined pores)
    neck_damp = 0.25 + 0.75 * _smoothstep(1.43, 1.50, pz)
    pore_zone = _smoothstep(0.085, 0.015, ax) * front_mask * (1.0 - lip_mask * 0.85) * (1.0 - hair_density * 0.85)
    pore_h = ((n_pore - 0.5) * 0.34 + (n_pebble - 0.5) * 0.16 + (n_fine - 0.5) * 0.10) * neck_damp
    pore_pits = -np.power(np.clip(0.56 - n_pore, 0.0, 1.0), 1.65) * (0.24 + 0.30 * nose_warm + 0.24 * pore_zone) * neck_damp
    lid_crease_h = -0.34 * upper_crease
    scalp_h = hair_density * (strand_tex - 0.35) * 0.46

    height_1d = (pore_h * 0.52 + pore_pits * 0.44 + lid_crease_h + scalp_h) * outer_skin_only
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

    # 4. Generate Eye, Brows, Lashes, Hair Bangs, N95, and Tyvek Hood maps
    eye_path = _generate_eye_texture(mpfb_eye_path, out_dir / "brown_eye_talia.png")
    eb_path = _generate_eyebrow_texture(out_dir / "eyebrow_talia.png")
    el_path = _generate_eyelash_texture(out_dir / "eyelash_talia.png")
    bangs_info = _generate_hair_bangs_maps(out_dir, size=1024, hair_hex=hair_hex)
    n95_info = _generate_n95_maps(out_dir, size=1024, n95_hex=n95_hex, strap_hex=strap_hex)
    tyvek_info = _generate_tyvek_hood_maps(
        out_dir,
        size=2048,
        tyvek_hex=tyvek_hex,
        seam_hex=seam_hex,
        grime_hex=grime_hex,
        seam_phi_norm=seam_phi_norm,
    )

    n_active = normal_rgba[ys_idx, xs_idx, :3] * 255.0
    r_active = rough[ys_idx, xs_idx, 0]
    info: Dict[str, object] = {
        "head_albedo": str(albedo_path),
        "head_normal": str(normal_path),
        "head_roughness": str(rough_path),
        "eye": str(eye_path),
        "eyebrow": str(eb_path),
        "eyelash": str(el_path),
        "head_normal_mean_rgb": [round(float(n_active[:, i].mean()), 1) for i in range(3)],
        "head_normal_std_rgb": [round(float(n_active[:, i].std()), 2) for i in range(3)],
        "head_normal_b_min": round(float(n_active[:, 2].min()), 1),
        "head_roughness_min_max_mean": [round(float(r_active.min()), 4), round(float(r_active.max()), 4), round(float(r_active.mean()), 4)],
        "active_uv_pixels": int(len(xs_idx)),
        "uv_fill_pct": round(100.0 * float(len(xs_idx)) / float(h * w), 1),
    }
    info.update(bangs_info)
    info.update(n95_info)
    info.update(tyvek_info)
    return info
