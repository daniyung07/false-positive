#!/usr/bin/env python3
"""Generate seamless periodic procedural PBR textures for #03 Leo 'Ghost' Volkov combat boots.

Palette locked to assets_src/leo_volkov_aaa/blueprint.json & refs/{front,three_quarter,left_profile,back}.jpg:
  - boot_charcoal_olive_leather (#212221): matte full-grain dark charcoal-olive tumbled military leather
  - boot_dusty_toe_suede        (#5C564A): weathered warm-grey/ochre dusty buffed leather/suede for toe cap & heel
  - boot_tongue_liner           (#1B1C1A): dark charcoal-olive heavy ballistic weave / gusset tongue & pull-tab
  - boot_vibram_sole            (#2B2C26): vulcanized dark charcoal-olive Vibram lugged rubber w/ trail grit
  - boot_lace                   (#1E201D): dark charcoal-olive diamond-braided 550 paracord boot lace

All outputs: seamless periodic, OpenGL +Y tangent normals (mean_B in [215, 242], > 180),
roughness strictly >= 0.56 (matte tactical finish, zero plastic sheen). Pure NumPy + stdlib PNG writer.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "textures"


def _write_png(path: Path, arr: np.ndarray) -> None:
    """Write uint8 array (H, W) grayscale or (H, W, 3) RGB as PNG."""
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    if arr.ndim == 2:
        h, w = arr.shape
        color_type = 0
        raw = np.concatenate([np.zeros((h, 1), dtype=np.uint8), arr], axis=1).tobytes()
    elif arr.ndim == 3 and arr.shape[2] == 3:
        h, w, _ = arr.shape
        color_type = 2
        raw = np.concatenate([np.zeros((h, 1), dtype=np.uint8), arr.reshape(h, w * 3)], axis=1).tobytes()
    else:
        raise ValueError(f"Unsupported shape: {arr.shape}")

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    idat = zlib.compress(raw, level=6)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    path.write_bytes(png)


def periodic_value_noise(res: int, freq: int, rng: np.random.Generator) -> np.ndarray:
    grid = rng.random((freq, freq), dtype=np.float32)
    ys = (np.arange(res, dtype=np.float32) * freq) / res
    xs = (np.arange(res, dtype=np.float32) * freq) / res
    yi = np.floor(ys).astype(np.int32)
    xi = np.floor(xs).astype(np.int32)
    yf = ys - yi
    xf = xs - xi
    uy = yf * yf * yf * (yf * (yf * 6.0 - 15.0) + 10.0)
    ux = xf * xf * xf * (xf * (xf * 6.0 - 15.0) + 10.0)
    y0 = yi % freq
    y1 = (yi + 1) % freq
    x0 = xi % freq
    x1 = (xi + 1) % freq

    v00 = grid[np.ix_(y0, x0)]
    v10 = grid[np.ix_(y0, x1)]
    v01 = grid[np.ix_(y1, x0)]
    v11 = grid[np.ix_(y1, x1)]
    a = v00 * (1.0 - ux[None, :]) + v10 * ux[None, :]
    b = v01 * (1.0 - ux[None, :]) + v11 * ux[None, :]
    return a * (1.0 - uy[:, None]) + b * uy[:, None]


def periodic_fbm(res: int, base_freq: int, octaves: int, seed: int, persistence: float = 0.55) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acc = np.zeros((res, res), dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0
    freq = base_freq
    for _ in range(octaves):
        if freq > res:
            break
        acc += periodic_value_noise(res, freq, rng) * amp
        amp_sum += amp
        amp *= persistence
        freq *= 2
    return np.clip(acc / max(amp_sum, 1e-6), 0.0, 1.0)


def periodic_ridged_fbm(res: int, base_freq: int, octaves: int, seed: int, persistence: float = 0.56) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acc = np.zeros((res, res), dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0
    freq = base_freq
    for _ in range(octaves):
        if freq > res:
            break
        n = periodic_value_noise(res, freq, rng)
        r = 1.0 - np.abs(n * 2.0 - 1.0)
        acc += (r * r) * amp
        amp_sum += amp
        amp *= persistence
        freq *= 2
    return np.clip(acc / max(amp_sum, 1e-6), 0.0, 1.0)


def periodic_blur_x(arr: np.ndarray, radius: int) -> np.ndarray:
    out = np.zeros_like(arr, dtype=np.float32)
    k = 2 * radius + 1
    for dx in range(-radius, radius + 1):
        out += np.roll(arr, dx, axis=1)
    return out / k


def periodic_blur_diag(arr: np.ndarray, radius: int, dy_sign: int = 1) -> np.ndarray:
    out = np.zeros_like(arr, dtype=np.float32)
    k = 2 * radius + 1
    for d in range(-radius, radius + 1):
        out += np.roll(np.roll(arr, d, axis=1), d * dy_sign, axis=0)
    return out / k


def height_to_normal_gl(height: np.ndarray, strength: float) -> np.ndarray:
    """Convert periodic heightfield [0,1] to OpenGL (+Y up) tangent-space normal RGB uint8."""
    dh_dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    dh_dy = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) * 0.5 * strength
    nx = -dh_dx
    ny = -dh_dy
    nz = np.ones_like(height, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([
        (nx * inv_len * 0.5 + 0.5) * 255.0,
        (ny * inv_len * 0.5 + 0.5) * 255.0,
        (nz * inv_len * 0.5 + 0.5) * 255.0,
    ], axis=-1)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def _clamp_rgh_u8(r: np.ndarray, lo: float = 0.56, hi: float = 0.90) -> np.ndarray:
    return np.clip(
        np.round(np.clip(r, lo, hi) * 255.0),
        int(np.ceil(lo * 255.0)),
        int(np.floor(hi * 255.0)),
    ).astype(np.uint8)


def _stats(name: str, alb: np.ndarray, nrm: np.ndarray, rgh: np.ndarray) -> None:
    print(
        f"[{name}] alb_mean={alb.mean(axis=(0,1)).round(1)} "
        f"nrm_mean={nrm.mean(axis=(0,1)).round(1)} nrm_std={nrm.std(axis=(0,1)).round(1)} "
        f"rgh=[{rgh.min()/255:.3f}, {rgh.max()/255:.3f}] mean={rgh.mean()/255:.3f}"
    )


def gen_charcoal_olive_leather(res: int = 1024) -> None:
    """Matte dark charcoal-olive full-grain tumbled military combat leather (#212221 base)."""
    rng = np.random.default_rng(301)
    macro = periodic_fbm(res, 6, 3, seed=302, persistence=0.52)
    mid = periodic_fbm(res, 16, 3, seed=303, persistence=0.55)
    # Tumbled full-grain leather pebbles + micro-pores
    pebble = periodic_ridged_fbm(res, 52, 3, seed=304, persistence=0.60)
    pores = periodic_fbm(res, 136, 2, seed=305, persistence=0.64)
    # Subtle micro-creases in tumbled leather
    crease_n = periodic_ridged_fbm(res, 14, 3, seed=306, persistence=0.52)
    crease_trough = np.clip((crease_n - 0.68) * 3.2, 0.0, 1.0)

    # Light worn scuff streaks (burnished matte olive-grey)
    raw_sc = np.clip((rng.random((res, res), dtype=np.float32) - 0.945) * 18.0, 0.0, 1.0)
    scuff_streak = np.maximum(
        periodic_blur_x(raw_sc, 16),
        periodic_blur_diag(np.clip((rng.random((res, res), dtype=np.float32) - 0.955) * 20.0, 0.0, 1.0), 11, 1),
    )
    scuff_n = periodic_fbm(res, 12, 3, seed=307, persistence=0.58)
    scuff_mask = np.clip(np.clip((scuff_n - 0.64) * 2.0, 0.0, 1.0) * 0.34 + scuff_streak * 0.56, 0.0, 1.0)

    # Subtle warm-grey/ochre trail dust settled in grain valleys (#5C564A)
    dust_patch = periodic_fbm(res, 10, 3, seed=308, persistence=0.56)
    valley = np.clip(1.0 - pebble * 0.82, 0.0, 1.0) * 0.62 + crease_trough * 0.38
    dust = np.clip(valley * (0.35 + 0.65 * dust_patch) * 0.36, 0.0, 1.0)

    height = np.clip(
        0.12 * mid + 0.46 * pebble + 0.24 * pores + 0.10 * macro - 0.16 * crease_trough - 0.10 * scuff_streak,
        0.0,
        1.0,
    )

    # Dark charcoal-olive full-grain leather anchored at #212221 (33, 34, 33) w/ olive undertone
    c_dark = np.array([25.0, 27.0, 24.0], dtype=np.float32)
    c_mid = np.array([46.0, 48.0, 43.0], dtype=np.float32)
    c_scuff = np.array([68.0, 69.0, 61.0], dtype=np.float32)
    c_dust = np.array([104.0, 97.0, 84.0], dtype=np.float32)

    t_var = np.clip(0.28 * macro + 0.26 * mid + 0.32 * pebble + 0.14 * pores, 0.0, 1.0)[..., None]
    alb = c_dark * (1.0 - t_var) + c_mid * t_var
    alb = alb * (1.0 - crease_trough[..., None] * 0.22)
    alb = alb * (1.0 - scuff_mask[..., None] * 0.30) + c_scuff * (scuff_mask[..., None] * 0.30)
    alb = alb * (1.0 - dust[..., None] * 0.26) + c_dust * (dust[..., None] * 0.26)
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    nrm_u8 = height_to_normal_gl(height, strength=14.5)

    # Matte tumbled leather roughness [0.58, 0.84], mean ~0.70
    rgh = 0.68 + 0.10 * (1.0 - pebble) + 0.08 * dust - 0.10 * scuff_mask + 0.04 * (pores - 0.5)
    rgh_u8 = _clamp_rgh_u8(rgh, lo=0.58, hi=0.84)

    _write_png(OUT_DIR / "boot_leather_albedo.png", alb_u8)
    _write_png(OUT_DIR / "boot_leather_normal.png", nrm_u8)
    _write_png(OUT_DIR / "boot_leather_roughness.png", rgh_u8)
    _stats("boot_leather", alb_u8, nrm_u8, rgh_u8)


def gen_dusty_toe_suede(res: int = 1024) -> None:
    """Weathered charcoal-olive buffed suede/leather heavily dusted w/ warm-grey ochre (#5C564A)."""
    rng = np.random.default_rng(401)
    macro = periodic_fbm(res, 6, 3, seed=402, persistence=0.52)
    mid = periodic_fbm(res, 18, 3, seed=403, persistence=0.56)
    pebble = periodic_ridged_fbm(res, 64, 3, seed=404, persistence=0.62)
    pores = periodic_fbm(res, 144, 2, seed=405, persistence=0.66)
    fine = rng.random((res, res), dtype=np.float32)
    nap = np.clip(0.45 * periodic_blur_x(fine, 1) + 0.30 * periodic_blur_diag(fine, 2, 1) + 0.25 * pores, 0.0, 1.0)

    # Heavy field-recon scuffs and trail dust patches across toe cap & heel counter
    raw_sc = np.clip((rng.random((res, res), dtype=np.float32) - 0.93) * 14.0, 0.0, 1.0)
    scuff_streak = np.maximum(
        periodic_blur_x(raw_sc, 20),
        periodic_blur_diag(np.clip((rng.random((res, res), dtype=np.float32) - 0.94) * 16.0, 0.0, 1.0), 14, -1),
    )
    scuff_broad = periodic_fbm(res, 10, 3, seed=406, persistence=0.58)
    scuff_mask = np.clip(np.clip((scuff_broad - 0.52) * 1.9, 0.0, 1.0) * 0.45 + scuff_streak * 0.55, 0.0, 1.0)

    dust_cloud = periodic_fbm(res, 8, 3, seed=407, persistence=0.58)
    dust_speck = np.clip((rng.random((res, res), dtype=np.float32) - 0.46) * 1.9, 0.0, 1.0)
    dust = np.clip((0.55 * dust_cloud + 0.45 * dust_speck) * (0.58 + 0.42 * (1.0 - pebble * 0.65)), 0.0, 1.0)

    height = np.clip(0.10 * mid + 0.42 * pebble + 0.26 * pores + 0.22 * nap - 0.14 * scuff_streak, 0.0, 1.0)

    # Charcoal-olive suede base (#212221..#343531) blended with warm-grey/ochre trail dust (#5C564A)
    c_dark = np.array([29.0, 31.0, 27.0], dtype=np.float32)
    c_mid = np.array([56.0, 56.0, 49.0], dtype=np.float32)
    c_scuff = np.array([86.0, 82.0, 71.0], dtype=np.float32)
    c_dust = np.array([106.0, 99.0, 85.0], dtype=np.float32)  # Anchored around #5C564A (92,86,74)

    t_var = np.clip(0.28 * macro + 0.24 * mid + 0.28 * nap + 0.20 * pebble, 0.0, 1.0)[..., None]
    alb = c_dark * (1.0 - t_var) + c_mid * t_var
    alb = alb * (1.0 - scuff_mask[..., None] * 0.36) + c_scuff * (scuff_mask[..., None] * 0.36)
    alb = alb * (1.0 - dust[..., None] * 0.38) + c_dust * (dust[..., None] * 0.38)
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    nrm_u8 = height_to_normal_gl(height, strength=11.4)

    # Dusty weathered matte finish [0.68, 0.90], mean ~0.81
    rgh = 0.78 + 0.08 * dust + 0.06 * (1.0 - pebble) - 0.08 * scuff_mask + 0.03 * (pores - 0.5)
    rgh_u8 = _clamp_rgh_u8(rgh, lo=0.68, hi=0.90)

    _write_png(OUT_DIR / "boot_dusty_suede_albedo.png", alb_u8)
    _write_png(OUT_DIR / "boot_dusty_suede_normal.png", nrm_u8)
    _write_png(OUT_DIR / "boot_dusty_suede_roughness.png", rgh_u8)
    _stats("boot_dusty_suede", alb_u8, nrm_u8, rgh_u8)


def gen_tongue_ballistic(res: int = 1024) -> None:
    """Dark charcoal-olive heavy 1000D ballistic Cordura weave for gusseted tongue & pull-tab."""
    rng = np.random.default_rng(501)
    cells = 72
    u = (np.arange(res, dtype=np.float32) * cells) / res
    v = (np.arange(res, dtype=np.float32) * cells) / res
    uu, vv = np.meshgrid(u, v)

    iu = np.floor(uu).astype(np.int32)
    iv = np.floor(vv).astype(np.int32)
    fu = uu - iu
    fv = vv - iv

    is_warp_top = ((iu // 2 + iv // 2) % 2) == 0
    warp_arch = np.sin(fu * np.pi)
    weft_arch = np.sin(fv * np.pi)
    warp_wave = 0.60 + 0.40 * np.cos(((vv % 4.0) - 2.0) * (np.pi / 2.0) + np.where(((iu // 2) % 2) == 0, 0.0, np.pi))
    weft_wave = 0.60 + 0.40 * np.cos(((uu % 4.0) - 2.0) * (np.pi / 2.0) + np.where(((iv // 2) % 2) == 0, 0.0, np.pi))
    h_warp = (warp_arch ** 0.60) * warp_wave * (0.86 + 0.14 * np.sin(fu * np.pi * 6.0))
    h_weft = (weft_arch ** 0.60) * weft_wave * (0.86 + 0.14 * np.sin(fv * np.pi * 6.0))
    weave_h = np.clip(np.where(is_warp_top, h_warp * 0.94 + h_weft * 0.16, h_weft * 0.94 + h_warp * 0.16), 0.0, 1.0)

    macro = periodic_fbm(res, 6, 3, seed=502, persistence=0.50)
    grit = periodic_fbm(res, 28, 2, seed=503, persistence=0.55)
    dust_spec = np.clip((rng.random((res, res), dtype=np.float32) - 0.56) * 2.2, 0.0, 1.0)
    dust = np.clip(dust_spec * (1.0 - weave_h * 0.72) * (0.45 + 0.55 * macro) * 0.65, 0.0, 1.0)
    height = np.clip(weave_h * 0.86 + grit * 0.14, 0.0, 1.0)

    c_trough = np.array([19.0, 20.0, 18.0], dtype=np.float32)
    c_crown = np.array([42.0, 44.0, 39.0], dtype=np.float32)
    c_dust = np.array([92.0, 86.0, 74.0], dtype=np.float32)

    alb = c_trough * (1.0 - weave_h[..., None]) + c_crown * weave_h[..., None]
    alb *= (0.90 + 0.18 * macro[..., None])
    alb = alb * (1.0 - dust[..., None] * 0.22) + c_dust * (dust[..., None] * 0.22)
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    nrm_u8 = height_to_normal_gl(height, strength=7.8)

    rgh = 0.84 - 0.14 * weave_h + 0.04 * dust + 0.03 * (macro - 0.5)
    rgh_u8 = _clamp_rgh_u8(rgh, lo=0.66, hi=0.88)

    _write_png(OUT_DIR / "boot_tongue_albedo.png", alb_u8)
    _write_png(OUT_DIR / "boot_tongue_normal.png", nrm_u8)
    _write_png(OUT_DIR / "boot_tongue_roughness.png", rgh_u8)
    _stats("boot_tongue", alb_u8, nrm_u8, rgh_u8)


def gen_vibram_rubber(res: int = 1024) -> None:
    """Vulcanized dark charcoal-olive Vibram lug rubber (#2B2C26) with dry trail grit."""
    rng = np.random.default_rng(601)
    macro = periodic_fbm(res, 6, 3, seed=602, persistence=0.48)
    pebble = periodic_ridged_fbm(res, 48, 3, seed=603, persistence=0.60)
    stipple = rng.random((res, res), dtype=np.float32)
    raw_sc = np.clip((rng.random((res, res), dtype=np.float32) - 0.90) * 10.0, 0.0, 1.0)
    scuff_line = np.maximum(periodic_blur_x(raw_sc, 14), periodic_blur_diag(raw_sc, 8, -1))
    fine_dirt = np.clip((rng.random((res, res), dtype=np.float32) - 0.44) * 1.9, 0.0, 1.0) * (1.0 - pebble * 0.72)
    dirt_m = periodic_fbm(res, 14, 3, seed=604, persistence=0.58)
    dust = np.clip(fine_dirt * (0.42 + 0.58 * dirt_m) * 0.78, 0.0, 1.0)

    height = np.clip(0.14 * macro + 0.48 * pebble + 0.34 * stipple - 0.20 * scuff_line, 0.0, 1.0)

    # Dark charcoal-olive vulcanized Vibram rubber anchored at #2B2C26 (43, 44, 38)
    c_dark = np.array([28.0, 29.0, 25.0], dtype=np.float32)
    c_mid = np.array([50.0, 51.0, 44.0], dtype=np.float32)
    c_scuff = np.array([68.0, 69.0, 60.0], dtype=np.float32)
    c_dust = np.array([102.0, 95.0, 82.0], dtype=np.float32)

    t = np.clip(0.26 * macro + 0.44 * pebble + 0.30 * stipple, 0.0, 1.0)[..., None]
    alb = c_dark * (1.0 - t) + c_mid * t
    alb = alb * (1.0 - dust[..., None] * 0.36) + c_dust * (dust[..., None] * 0.36)
    alb = alb * (1.0 - scuff_line[..., None] * 0.24) + c_scuff * (scuff_line[..., None] * 0.24)
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    nrm_u8 = height_to_normal_gl(height, strength=9.8)

    rgh = 0.76 + 0.08 * (1.0 - pebble) + 0.08 * dust - 0.12 * scuff_line + 0.03 * (stipple - 0.5)
    rgh_u8 = _clamp_rgh_u8(rgh, lo=0.60, hi=0.88)

    _write_png(OUT_DIR / "boot_rubber_albedo.png", alb_u8)
    _write_png(OUT_DIR / "boot_rubber_normal.png", nrm_u8)
    _write_png(OUT_DIR / "boot_rubber_roughness.png", rgh_u8)
    _stats("boot_rubber", alb_u8, nrm_u8, rgh_u8)


def gen_braided_lace(res: int = 512) -> None:
    """Dark charcoal-olive diamond-braided 550 paracord boot lace."""
    rng = np.random.default_rng(701)
    u = np.arange(res, dtype=np.float32) / res
    v = np.arange(res, dtype=np.float32) / res
    uu, vv = np.meshgrid(u, v)

    freq = 16.0
    d1 = np.abs(np.sin((uu * freq + vv * freq) * np.pi))
    d2 = np.abs(np.sin((uu * freq - vv * freq) * np.pi))
    cell = (np.floor((uu + vv) * freq).astype(np.int32) + np.floor((uu - vv) * freq).astype(np.int32)) % 2
    strand = np.where(cell == 0, d1 * 0.92 + d2 * 0.25, d2 * 0.92 + d1 * 0.25)
    fiber = 0.85 + 0.15 * rng.random((res, res), dtype=np.float32)
    height = np.clip(strand * fiber, 0.0, 1.0)

    dust = periodic_fbm(res, 10, 3, seed=702, persistence=0.58)
    c_lo = np.array([20.0, 21.0, 19.0], dtype=np.float32)
    c_hi = np.array([58.0, 60.0, 53.0], dtype=np.float32)
    alb = c_lo * (1.0 - height[..., None]) + c_hi * height[..., None]
    alb *= (0.88 + 0.24 * dust[..., None])
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    nrm_u8 = height_to_normal_gl(height, strength=8.0)

    rgh = 0.78 + 0.08 * (1.0 - height) + 0.04 * (dust - 0.5)
    rgh_u8 = _clamp_rgh_u8(rgh, lo=0.68, hi=0.88)

    _write_png(OUT_DIR / "boot_lace_albedo.png", alb_u8)
    _write_png(OUT_DIR / "boot_lace_normal.png", nrm_u8)
    _write_png(OUT_DIR / "boot_lace_roughness.png", rgh_u8)
    _stats("boot_lace", alb_u8, nrm_u8, rgh_u8)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gen_charcoal_olive_leather(1024)
    gen_dusty_toe_suede(1024)
    gen_tongue_ballistic(1024)
    gen_vibram_rubber(1024)
    gen_braided_lace(512)
    print(f"Generated all 15 Leo combat boot PBR textures in {OUT_DIR}")


if __name__ == "__main__":
    main()
