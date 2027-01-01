#!/usr/bin/env python3
"""Generate seamless periodic 2K (2048x2048) procedural PBR textures for
Character #02 Elena 'Sentry' Vance — Wave 2B Part 06 (06_kneepads_boots).

Visually locked to refs/{front,three_quarter,left_profile,back}.jpg (NOT blueprint's
near-black auto-sample):
  - boot_leather:        weathered charcoal/olive-slate suede-leather (#383C36-#4A4E47,
                         scuffs & valley dust up to #595C54)
  - boot_cordura:        matching weathered charcoal/olive-slate 1000D Cordura basketweave
                         (#363A35-#464A43) for boot quarters, tongue & kneepad cushion
  - boot_sole_rubber:    dark matte vulcanized Vibram rubber (#202220-#2C2E2B) w/ dust grit
  - boot_lace_webbing:   tightly diamond-braided tactical round cord (#343832-#444841)
  - kneepad_shell:       matte-charcoal glass-filled nylon hardshell (#2A2D2C-#363937)
                         w/ fine molded stipple & concrete scuff wear (#494C48)
  - strap_olive_webbing: matte olive-drab MIL-W-17337 herringbone webbing (#4A503E-#585F4A)

All outputs: 2048x2048 seamless periodic PNGs, OpenGL (+Y up) tangent-space normals
(mean_B in (180, 245)), roughness strictly >= 0.045 (no plastic glare).
"""

from __future__ import annotations

import json
import struct
import time
import zlib
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "textures"
STATS_PATH = Path(__file__).resolve().parent / "_texture_generation_stats.json"
RES = 2048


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
    idat = zlib.compress(raw, level=5)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    path.write_bytes(png)


def _periodic_value_noise(res: int, freq: int, rng: np.random.Generator) -> np.ndarray:
    grid = rng.random((freq, freq), dtype=np.float32)
    coords = (np.arange(res, dtype=np.float32) * freq) / res
    ci = np.floor(coords).astype(np.int32)
    cf = coords - ci
    u = cf * cf * cf * (cf * (cf * 6.0 - 15.0) + 10.0)
    i0 = ci % freq
    i1 = (ci + 1) % freq
    g00 = grid[np.ix_(i0, i0)]
    g10 = grid[np.ix_(i0, i1)]
    g01 = grid[np.ix_(i1, i0)]
    g11 = grid[np.ix_(i1, i1)]
    a = g00 * (1.0 - u[None, :]) + g10 * u[None, :]
    b = g01 * (1.0 - u[None, :]) + g11 * u[None, :]
    return a * (1.0 - u[:, None]) + b * u[:, None]


def periodic_fbm(res: int, base_freq: int, octaves: int, seed: int, persistence: float = 0.55) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acc = np.zeros((res, res), dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0
    freq = base_freq
    for _ in range(octaves):
        if freq > res:
            break
        acc += _periodic_value_noise(res, freq, rng) * amp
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
        n = _periodic_value_noise(res, freq, rng)
        r = 1.0 - np.abs(n * 2.0 - 1.0)
        acc += (r * r) * amp
        amp_sum += amp
        amp *= persistence
        freq *= 2
    return np.clip(acc / max(amp_sum, 1e-6), 0.0, 1.0)


def periodic_blur_box_x(arr: np.ndarray, radius: int) -> np.ndarray:
    k = 2 * radius + 1
    out = np.zeros_like(arr, dtype=np.float32)
    for dx in range(-radius, radius + 1):
        out += np.roll(arr, dx, axis=1)
    return out / k


def periodic_blur_diag(arr: np.ndarray, radius: int, dy_sign: int = 1) -> np.ndarray:
    k = 2 * radius + 1
    out = np.zeros_like(arr, dtype=np.float32)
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


def _clamp_rgh_u8(r: np.ndarray, lo: float, hi: float) -> np.ndarray:
    lo = max(0.045, lo)
    return np.clip(np.round(np.clip(r, lo, hi) * 255.0), int(np.ceil(lo * 255.0)), int(np.floor(hi * 255.0))).astype(np.uint8)


def _save_set(prefix: str, alb: np.ndarray, nrm: np.ndarray, rgh: np.ndarray, res: int) -> dict:
    p_alb = OUT_DIR / f"{prefix}_albedo.png"
    p_nrm = OUT_DIR / f"{prefix}_normal.png"
    p_rgh = OUT_DIR / f"{prefix}_roughness.png"
    _write_png(p_alb, alb)
    _write_png(p_nrm, nrm)
    _write_png(p_rgh, rgh)

    alb_m = alb.mean(axis=(0, 1))
    nrm_m = nrm.mean(axis=(0, 1))
    nrm_s = nrm.std(axis=(0, 1))
    mean_hex = "#{:02X}{:02X}{:02X}".format(int(round(alb_m[0])), int(round(alb_m[1])), int(round(alb_m[2])))
    rec = {
        "prefix": prefix,
        "resolution": [res, res],
        "albedo": {"file": p_alb.name, "colorspace": "sRGB", "mean_rgb": [round(float(x), 2) for x in alb_m], "mean_hex": mean_hex, "size_bytes": p_alb.stat().st_size},
        "normal": {"file": p_nrm.name, "colorspace": "Non-Color", "convention": "OpenGL +Y", "mean_rgb": [round(float(x), 2) for x in nrm_m], "std_rgb": [round(float(x), 2) for x in nrm_s], "size_bytes": p_nrm.stat().st_size},
        "roughness": {"file": p_rgh.name, "colorspace": "Non-Color", "min": round(float(rgh.min() / 255.0), 4), "max": round(float(rgh.max() / 255.0), 4), "mean": round(float(rgh.mean() / 255.0), 4), "size_bytes": p_rgh.stat().st_size},
        "nan_or_inf": bool(np.isnan(alb).any() or np.isnan(nrm).any() or np.isnan(rgh).any()),
    }
    print(
        f"[{prefix}] {res}x{res} alb={mean_hex} ({rec['albedo']['mean_rgb']}) "
        f"nrm_mean={rec['normal']['mean_rgb']} nrm_std={rec['normal']['std_rgb']} "
        f"rgh=[{rec['roughness']['min']:.3f}, {rec['roughness']['max']:.3f}] mean={rec['roughness']['mean']:.3f}"
    )
    return rec


def gen_boot_leather(res: int = RES) -> dict:
    """Weathered charcoal/olive-slate full-grain suede-leather (#383C36-#4A4E47, scuffs #595C54)."""
    rng = np.random.default_rng(2601)
    macro = periodic_fbm(res, 6, 3, seed=2602, persistence=0.52)
    mid = periodic_fbm(res, 18, 3, seed=2603, persistence=0.56)
    pebble = periodic_ridged_fbm(res, 72, 3, seed=2604, persistence=0.60)
    pores = periodic_fbm(res, 192, 2, seed=2605, persistence=0.65)
    fine = rng.random((res, res), dtype=np.float32)
    nap_x = periodic_blur_box_x(fine, 2)
    nap_d = periodic_blur_diag(rng.random((res, res), dtype=np.float32), 2, 1)
    fiber_nap = np.clip(0.42 * fine + 0.30 * nap_x + 0.28 * nap_d, 0.0, 1.0)

    # Broad burnished/brushed tonal shifts
    brushed = periodic_blur_box_x(periodic_fbm(res, 12, 3, seed=2606, persistence=0.54), 5)

    # Directional scuff streaks from rubble/concrete
    sc_noise = periodic_fbm(res, 14, 3, seed=2607, persistence=0.58)
    raw_sc = np.clip((rng.random((res, res), dtype=np.float32) - 0.968) * 32.0, 0.0, 1.0)
    raw_sc2 = np.clip((rng.random((res, res), dtype=np.float32) - 0.974) * 38.0, 0.0, 1.0)
    scuff_streak = np.maximum(
        periodic_blur_box_x(raw_sc, 24),
        periodic_blur_diag(raw_sc2, 16, 1),
    )
    scuff_mask = np.clip(np.clip((sc_noise - 0.60) * 2.0, 0.0, 1.0) * 0.42 + scuff_streak * 0.62, 0.0, 1.0)

    # Dusty matte settling in pebbled leather valleys
    dust_patch = periodic_fbm(res, 8, 3, seed=2608, persistence=0.58)
    valley = np.clip(1.0 - pebble * 0.85, 0.0, 1.0) * 0.60 + (1.0 - pores) * 0.32
    dust = np.clip(valley * (0.35 + 0.65 * dust_patch) * 0.52, 0.0, 1.0)

    height = np.clip(0.08 * mid + 0.44 * pebble + 0.28 * pores + 0.20 * fiber_nap - 0.14 * scuff_streak, 0.0, 1.0)

    # Target weathered charcoal/olive-slate suede-leather matching refs/front.jpg & left_profile.jpg
    c_dark = np.array([56.0, 60.0, 54.0], dtype=np.float32)    # #383C36
    c_mid = np.array([76.0, 80.0, 72.0], dtype=np.float32)     # #4C5048
    c_scuff = np.array([96.0, 99.0, 90.0], dtype=np.float32)   # #60635A
    c_dust = np.array([104.0, 106.0, 96.0], dtype=np.float32)  # #686A60

    t_var = np.clip(0.24 * macro + 0.20 * mid + 0.24 * fiber_nap + 0.16 * pebble + 0.16 * brushed, 0.0, 1.0)[..., None]
    alb = c_dark * (1.0 - t_var) + c_mid * t_var
    alb = alb * (1.0 - scuff_mask[..., None] * 0.36) + c_scuff * (scuff_mask[..., None] * 0.36)
    alb = alb * (1.0 - dust[..., None] * 0.24) + c_dust * (dust[..., None] * 0.24)
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    nrm_u8 = height_to_normal_gl(height, strength=13.5)
    rgh = 0.72 + 0.10 * (1.0 - pebble) + 0.06 * dust - 0.15 * scuff_mask + 0.04 * (pores - 0.5)
    rgh_u8 = _clamp_rgh_u8(rgh, 0.56, 0.86)
    return _save_set("boot_leather", alb_u8, nrm_u8, rgh_u8, res)


def gen_boot_cordura(res: int = RES) -> dict:
    """Weathered charcoal/olive-slate 1000D Cordura basketweave (#363A35-#464A43)."""
    cells = 96
    coords = (np.arange(res, dtype=np.float32) * cells) / res
    iu = np.floor(coords).astype(np.int32)
    fu = coords - iu
    uu_i, vv_i = np.meshgrid(iu, iu)
    fu_g, fv_g = np.meshgrid(fu, fu)

    is_warp_top = ((uu_i // 2 + vv_i // 2) % 2) == 0
    warp_arch = np.sin(fu_g * np.pi)
    weft_arch = np.sin(fv_g * np.pi)
    warp_wave = 0.62 + 0.38 * np.cos(((vv_i % 4) - 1.5) * (np.pi / 2.0) + np.where(((uu_i // 2) % 2) == 0, 0.0, np.pi))
    weft_wave = 0.62 + 0.38 * np.cos(((uu_i % 4) - 1.5) * (np.pi / 2.0) + np.where(((vv_i // 2) % 2) == 0, 0.0, np.pi))
    warp_fib = 0.84 + 0.16 * np.sin(fu_g * np.pi * 6.0)
    weft_fib = 0.84 + 0.16 * np.sin(fv_g * np.pi * 6.0)

    h_warp = (warp_arch ** 0.58) * warp_wave * warp_fib
    h_weft = (weft_arch ** 0.58) * weft_wave * weft_fib
    weave = np.where(is_warp_top, h_warp, h_weft).astype(np.float32)

    macro = periodic_fbm(res, 8, 3, seed=2702, persistence=0.55)
    dust_p = periodic_fbm(res, 14, 3, seed=2703, persistence=0.58)
    rng = np.random.default_rng(2701)
    micro = rng.random((res, res), dtype=np.float32) * 0.08
    crevice = np.clip(1.0 - weave, 0.0, 1.0)
    dust = np.clip(crevice * dust_p * 0.48, 0.0, 1.0)

    height = np.clip(weave * 0.84 + macro * 0.08 + micro, 0.0, 1.0)

    c_crev = np.array([42.0, 46.0, 41.0], dtype=np.float32)    # #2A2E29
    c_mid = np.array([62.0, 66.0, 60.0], dtype=np.float32)     # #3E423C
    c_hi = np.array([76.0, 80.0, 72.0], dtype=np.float32)      # #4C5048
    c_dust = np.array([92.0, 95.0, 86.0], dtype=np.float32)    # #5C5F56

    t = np.clip(weave * 0.66 + macro * 0.34, 0.0, 1.0)[..., None]
    alb = c_crev * (1.0 - t) + c_mid * t
    top_hl = np.clip((weave - 0.72) * 3.0, 0.0, 1.0)[..., None] * 0.35
    alb = alb * (1.0 - top_hl) + c_hi * top_hl
    alb = alb * (1.0 - dust[..., None] * 0.25) + c_dust * (dust[..., None] * 0.25)
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    nrm_u8 = height_to_normal_gl(height, strength=14.0)
    rgh = 0.74 + 0.12 * crevice + 0.05 * dust - 0.05 * (weave - 0.5)
    rgh_u8 = _clamp_rgh_u8(rgh, 0.64, 0.90)
    return _save_set("boot_cordura", alb_u8, nrm_u8, rgh_u8, res)


def gen_boot_sole_rubber(res: int = RES) -> dict:
    """Dark matte vulcanized Vibram rubber (#202220-#2C2E2B) w/ concrete dust grit."""
    rng = np.random.default_rng(2801)
    macro = periodic_fbm(res, 8, 3, seed=2802, persistence=0.55)
    grit = periodic_ridged_fbm(res, 96, 3, seed=2803, persistence=0.62)
    pores = periodic_fbm(res, 192, 2, seed=2804, persistence=0.65)
    speck = rng.random((res, res), dtype=np.float32)

    dust_p = periodic_fbm(res, 10, 3, seed=2805, persistence=0.58)
    dust = np.clip((1.0 - grit * 0.75) * (0.30 + 0.70 * dust_p) * 0.44 + (speck > 0.985).astype(np.float32) * 0.32, 0.0, 1.0)
    height = np.clip(0.32 * grit + 0.34 * pores + 0.22 * speck + 0.12 * macro, 0.0, 1.0)

    c_dark = np.array([32.0, 34.0, 32.0], dtype=np.float32)    # #202220
    c_mid = np.array([46.0, 48.0, 44.0], dtype=np.float32)     # #2E302C
    c_dust = np.array([76.0, 78.0, 71.0], dtype=np.float32)    # #4C4E47

    t = np.clip(0.45 * macro + 0.30 * grit + 0.25 * pores, 0.0, 1.0)[..., None]
    alb = c_dark * (1.0 - t) + c_mid * t
    alb = alb * (1.0 - dust[..., None] * 0.42) + c_dust * (dust[..., None] * 0.42)
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    nrm_u8 = height_to_normal_gl(height, strength=10.5)
    rgh = 0.70 + 0.14 * dust + 0.07 * (1.0 - grit) - 0.06 * (macro - 0.5)
    rgh_u8 = _clamp_rgh_u8(rgh, 0.60, 0.90)
    return _save_set("boot_sole_rubber", alb_u8, nrm_u8, rgh_u8, res)


def gen_boot_lace_webbing(res: int = RES) -> dict:
    """Tightly braided round tactical boot lace (#343832-#444841)."""
    freq = 64.0
    t = (np.arange(res, dtype=np.float32) * freq) / res
    u, v = np.meshgrid(t, t)
    d1 = np.sin((u + v) * np.pi)
    d2 = np.sin((u - v) * np.pi)
    braid = np.maximum(np.abs(d1), np.abs(d2)) ** 0.72
    strand_fine = 0.85 + 0.15 * np.sin((u + v) * np.pi * 6.0)
    height = np.clip(braid * strand_fine * 0.86 + periodic_fbm(res, 16, 2, seed=2902) * 0.14, 0.0, 1.0)

    c_dark = np.array([42.0, 45.0, 40.0], dtype=np.float32)
    c_mid = np.array([62.0, 66.0, 58.0], dtype=np.float32)
    c_hi = np.array([76.0, 80.0, 71.0], dtype=np.float32)
    alb = c_dark * (1.0 - height[..., None]) + c_mid * height[..., None]
    hl = np.clip((height - 0.74) * 3.0, 0.0, 1.0)[..., None] * 0.35
    alb = alb * (1.0 - hl) + c_hi * hl
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    nrm_u8 = height_to_normal_gl(height, strength=13.0)
    rgh = 0.78 + 0.10 * (1.0 - braid)
    rgh_u8 = _clamp_rgh_u8(rgh, 0.68, 0.90)
    return _save_set("boot_lace_webbing", alb_u8, nrm_u8, rgh_u8, res)


def gen_kneepad_shell(res: int = RES) -> dict:
    """Matte-charcoal injection-molded hardshell polymer (#2A2D2C-#363937, scuffs #4B4E4A)."""
    rng = np.random.default_rng(3001)
    macro = periodic_fbm(res, 6, 3, seed=3002, persistence=0.52)
    stipple = periodic_ridged_fbm(res, 128, 3, seed=3003, persistence=0.62)
    micro = rng.random((res, res), dtype=np.float32)

    # Scratches & concrete scuffs from kneeling
    sc_base = periodic_fbm(res, 10, 3, seed=3004, persistence=0.56)
    s1 = periodic_blur_box_x(np.clip((rng.random((res, res), dtype=np.float32) - 0.976) * 42.0, 0.0, 1.0), 28)
    s2 = periodic_blur_diag(np.clip((rng.random((res, res), dtype=np.float32) - 0.980) * 48.0, 0.0, 1.0), 22, 1)
    s3 = periodic_blur_diag(np.clip((rng.random((res, res), dtype=np.float32) - 0.982) * 52.0, 0.0, 1.0), 18, -1)
    scratches = np.clip(np.maximum(np.maximum(s1, s2), s3) * 1.15, 0.0, 1.0)
    scuff = np.clip(np.clip((sc_base - 0.60) * 2.2, 0.0, 1.0) * 0.38 + scratches * 0.68, 0.0, 1.0)

    height = np.clip(0.46 * stipple + 0.34 * micro + 0.20 * macro - 0.30 * scratches, 0.0, 1.0)

    c_dark = np.array([40.0, 43.0, 42.0], dtype=np.float32)    # #282B2A
    c_mid = np.array([54.0, 58.0, 56.0], dtype=np.float32)     # #363A38
    c_scuff = np.array([82.0, 86.0, 82.0], dtype=np.float32)   # #525652

    t = np.clip(0.48 * macro + 0.32 * stipple + 0.20 * micro, 0.0, 1.0)[..., None]
    alb = c_dark * (1.0 - t) + c_mid * t
    alb = alb * (1.0 - scuff[..., None] * 0.52) + c_scuff * (scuff[..., None] * 0.52)
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    nrm_u8 = height_to_normal_gl(height, strength=8.2)
    # Matte molded polymer [0.42, 0.66], slightly duller in dust/stipple valleys, slightly smoother on scraped ridges
    rgh = 0.52 + 0.10 * (1.0 - stipple) + 0.05 * macro - 0.12 * scratches
    rgh_u8 = _clamp_rgh_u8(rgh, 0.40, 0.68)
    return _save_set("kneepad_shell", alb_u8, nrm_u8, rgh_u8, res)


def gen_strap_olive_webbing(res: int = RES) -> dict:
    """Matte olive-drab MIL-W-17337 herringbone/ribbed nylon webbing (#4A503E-#585F4A)."""
    # Heavy horizontal rib cords + fine vertical twill herringbone
    rib_freq = 48.0
    twill_freq = 192.0
    u_arr = np.arange(res, dtype=np.float32)
    u = (u_arr * twill_freq) / res
    v = (u_arr * rib_freq) / res
    uu, vv = np.meshgrid(u, v)

    ribs = 0.5 + 0.5 * np.sin(vv * 2.0 * np.pi)
    herring_dir = np.where(((np.floor(uu / 8.0).astype(np.int32)) % 2) == 0, 1.0, -1.0)
    twill = 0.5 + 0.5 * np.sin((uu + herring_dir * vv * 2.2) * np.pi)
    weave = np.clip(0.58 * (ribs ** 0.72) + 0.42 * (twill ** 0.85), 0.0, 1.0)

    macro = periodic_fbm(res, 8, 3, seed=3102, persistence=0.52)
    dust = np.clip((1.0 - weave) * periodic_fbm(res, 16, 2, seed=3103) * 0.40, 0.0, 1.0)
    height = np.clip(weave * 0.88 + macro * 0.12, 0.0, 1.0)

    c_dark = np.array([58.0, 64.0, 49.0], dtype=np.float32)    # #3A4031
    c_mid = np.array([82.0, 88.0, 68.0], dtype=np.float32)     # #525844
    c_hi = np.array([98.0, 105.0, 81.0], dtype=np.float32)     # #626951
    c_dust = np.array([112.0, 114.0, 96.0], dtype=np.float32)

    t = np.clip(0.68 * weave + 0.32 * macro, 0.0, 1.0)[..., None]
    alb = c_dark * (1.0 - t) + c_mid * t
    hl = np.clip((weave - 0.72) * 3.0, 0.0, 1.0)[..., None] * 0.32
    alb = alb * (1.0 - hl) + c_hi * hl
    alb = alb * (1.0 - dust[..., None] * 0.22) + c_dust * (dust[..., None] * 0.22)
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    nrm_u8 = height_to_normal_gl(height, strength=12.8)
    rgh = 0.76 + 0.12 * (1.0 - weave) + 0.04 * dust
    rgh_u8 = _clamp_rgh_u8(rgh, 0.66, 0.90)
    return _save_set("strap_olive_webbing", alb_u8, nrm_u8, rgh_u8, res)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = [
        gen_boot_leather(RES),
        gen_boot_cordura(RES),
        gen_boot_sole_rubber(RES),
        gen_boot_lace_webbing(RES),
        gen_kneepad_shell(RES),
        gen_strap_olive_webbing(RES),
    ]
    stats = {
        "part": "06_kneepads_boots",
        "resolution": [RES, RES],
        "normal_convention": "OpenGL +Y",
        "count_sets": len(records),
        "count_images": len(records) * 3,
        "elapsed_s": round(time.time() - t0, 2),
        "all_valid": all((not r["nan_or_inf"]) and (180.0 < r["normal"]["mean_rgb"][2] < 252.0) and (r["roughness"]["min"] >= 0.045) for r in records),
        "textures": records,
    }
    STATS_PATH.write_text(json.dumps(stats, indent=2))
    print(f"[generate_textures] Done {len(records)} 2K sets ({len(records)*3} PNGs) in {stats['elapsed_s']}s -> {STATS_PATH}")


if __name__ == "__main__":
    main()
