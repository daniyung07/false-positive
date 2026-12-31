#!/usr/bin/env python3
"""Generate seamless periodic procedural PBR textures for Dr. Clara Reyes combat boots.

Palette locked to blueprint.json swatch boot_brown_suede (#5D5042) & refs/*.jpg:
  - Earthy brown-taupe tumbled suede/nubuck (subtle lighter toe scuffs & valley dust)
  - Matching warm earthy brown-taupe 1000D ballistic Cordura quarter/tongue weave
  - Dark muddy-brown-charcoal vulcanized Vibram rubber outsole/midsole w/ concrete grit
  - Earthy brown-taupe diamond-braided boot lace

All outputs: seamless periodic, OpenGL +Y tangent normals (mean_B < 245, > 180),
roughness strictly clamped inside [0.56, 0.88]. Pure NumPy + stdlib PNG writer.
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


def _clamp_rgh_u8(r: np.ndarray, lo: float = 0.56, hi: float = 0.88) -> np.ndarray:
    return np.clip(np.round(np.clip(r, lo, hi) * 255.0), int(np.ceil(lo * 255.0)), int(np.floor(hi * 255.0))).astype(np.uint8)


def _stats(name: str, alb: np.ndarray, nrm: np.ndarray, rgh: np.ndarray) -> None:
    print(
        f"[{name}] alb_mean={alb.mean(axis=(0,1)).round(1)} "
        f"nrm_mean={nrm.mean(axis=(0,1)).round(1)} nrm_std={nrm.std(axis=(0,1)).round(1)} "
        f"rgh=[{rgh.min()/255:.3f}, {rgh.max()/255:.3f}] mean={rgh.mean()/255:.3f}"
    )


def gen_suede(res: int = 1024) -> None:
    """Earthy weathered brown-taupe tumbled suede/nubuck (~#5D5042 sRGB, zero marble veins)."""
    rng = np.random.default_rng(501)
    macro = periodic_fbm(res, 6, 3, seed=502, persistence=0.52)
    mid = periodic_fbm(res, 16, 3, seed=503, persistence=0.56)
    # Tumbled suede nap/pebble grain + dense micro-pores (authentic brushed leather fiber)
    pebble = periodic_ridged_fbm(res, 56, 3, seed=506, persistence=0.62)
    pores = periodic_fbm(res, 128, 2, seed=507, persistence=0.66)
    fine = rng.random((res, res), dtype=np.float32)
    nap_fine = periodic_blur_x(fine, 1) * 0.42 + fine * 0.58
    nap_diag = periodic_blur_diag(rng.random((res, res), dtype=np.float32), 2, 1)
    fiber_nap = np.clip(0.45 * nap_fine + 0.30 * nap_diag + 0.25 * pores, 0.0, 1.0)

    # Soft directional brushed suede patches (broad tonal blotches, NO linear marble veins!)
    nap_var = periodic_fbm(res, 20, 3, seed=511, persistence=0.54)
    brushed = periodic_blur_x(periodic_fbm(res, 10, 3, seed=512, persistence=0.55), 4)

    # Light directional scuff streaks (burnished earthy taupe)
    scuff_n = periodic_fbm(res, 12, 3, seed=504, persistence=0.58)
    raw_sc = np.clip((rng.random((res, res), dtype=np.float32) - 0.945) * 18.0, 0.0, 1.0)
    scuff_streak = np.maximum(
        periodic_blur_x(raw_sc, 18),
        periodic_blur_diag(np.clip((rng.random((res, res), dtype=np.float32) - 0.955) * 20.0, 0.0, 1.0), 12, 1),
    )
    scuff_mask = np.clip(
        np.clip((scuff_n - 0.62) * 2.1, 0.0, 1.0) * 0.40 + scuff_streak * 0.52,
        0.0,
        1.0,
    )

    # Subtle concrete/earth dust in grain valleys
    dust_patch = periodic_fbm(res, 8, 3, seed=510, persistence=0.58)
    dust_spec = np.clip((rng.random((res, res), dtype=np.float32) - 0.54) * 2.1, 0.0, 1.0)
    valley_mask = np.clip(1.0 - pebble * 0.80, 0.0, 1.0) * 0.58 + (1.0 - pores) * 0.30
    dust = np.clip(
        (0.45 * valley_mask + 0.55 * dust_spec * valley_mask) * (0.42 + 0.58 * dust_patch) * 0.56,
        0.0,
        1.0,
    )

    height = np.clip(
        0.10 * mid + 0.42 * pebble + 0.28 * pores + 0.20 * fiber_nap - 0.14 * scuff_streak,
        0.0,
        1.0,
    )

    # Rich earthy weathered brown-taupe suede anchored at #5D5042 (93, 80, 66)
    c_dark = np.array([72.0, 61.0, 49.0], dtype=np.float32)
    c_mid = np.array([116.0, 100.0, 82.0], dtype=np.float32)
    c_scuff = np.array([142.0, 125.0, 104.0], dtype=np.float32)
    c_dust = np.array([154.0, 140.0, 119.0], dtype=np.float32)

    t_var = np.clip(0.24 * macro + 0.22 * mid + 0.26 * fiber_nap + 0.16 * nap_var + 0.12 * brushed, 0.0, 1.0)[..., None]
    alb = c_dark * (1.0 - t_var) + c_mid * t_var
    alb = alb * (1.0 - scuff_mask[..., None] * 0.34) + c_scuff * (scuff_mask[..., None] * 0.34)
    alb = alb * (1.0 - dust[..., None] * 0.22) + c_dust * (dust[..., None] * 0.22)
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    # Crisp suede nap/pebble normal relief (targets mean_B ~ 226-238, strictly < 245!)
    nrm_u8 = height_to_normal_gl(height, strength=11.8)

    # Matte tumbled suede roughness [0.60, 0.88] (slightly smoother on burnished scuffs)
    rgh = (
        0.76
        + 0.09 * (1.0 - pebble)
        + 0.05 * dust
        - 0.15 * scuff_mask
        + 0.04 * (pores - 0.5)
    )
    rgh_u8 = _clamp_rgh_u8(rgh, lo=0.60, hi=0.88)

    _write_png(OUT_DIR / "boot_suede_albedo.png", alb_u8)
    _write_png(OUT_DIR / "boot_suede_normal.png", nrm_u8)
    _write_png(OUT_DIR / "boot_suede_roughness.png", rgh_u8)
    _stats("boot_suede", alb_u8, nrm_u8, rgh_u8)


def gen_nylon(res: int = 1024) -> None:
    """Cohesive earthy brown-taupe 1000D Cordura / heavy canvas weave (quarters & tongue)."""
    rng = np.random.default_rng(601)
    cells = 64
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

    warp_fib = 0.85 + 0.15 * np.sin(fu * np.pi * 6.0)
    weft_fib = 0.85 + 0.15 * np.sin(fv * np.pi * 6.0)

    h_warp = (warp_arch ** 0.60) * warp_wave * warp_fib
    h_weft = (weft_arch ** 0.60) * weft_wave * weft_fib
    weave_h = np.where(is_warp_top, h_warp * 0.94 + h_weft * 0.16, h_weft * 0.94 + h_warp * 0.16)
    weave_h = np.clip(weave_h, 0.0, 1.0)

    macro = periodic_fbm(res, 6, 3, seed=602, persistence=0.50)
    grit_n = periodic_fbm(res, 28, 2, seed=603, persistence=0.55)
    dust_spec = np.clip((rng.random((res, res), dtype=np.float32) - 0.56) * 2.2, 0.0, 1.0)
    dust = np.clip(dust_spec * (1.0 - weave_h * 0.70) * (0.45 + 0.55 * macro) * 0.75, 0.0, 1.0)
    height = np.clip(weave_h * 0.86 + grit_n * 0.14, 0.0, 1.0)

    # Warm brown-olive-taupe woven upper (harmonizes seamlessly with brown suede panels!)
    c_trough = np.array([44.0, 38.0, 31.0], dtype=np.float32)
    c_crown = np.array([86.0, 74.0, 59.0], dtype=np.float32)
    c_dust = np.array([130.0, 118.0, 99.0], dtype=np.float32)

    alb = c_trough * (1.0 - weave_h[..., None]) + c_crown * weave_h[..., None]
    alb *= (0.90 + 0.18 * macro[..., None])
    alb = alb * (1.0 - dust[..., None] * 0.24) + c_dust * (dust[..., None] * 0.24)
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    # Crisp weave normal relief (mean_B ~ 225-238, < 245!)
    nrm_u8 = height_to_normal_gl(height, strength=7.8)

    rgh = 0.84 - 0.18 * weave_h + 0.04 * dust + 0.03 * (macro - 0.5)
    rgh_u8 = _clamp_rgh_u8(rgh, lo=0.60, hi=0.88)

    _write_png(OUT_DIR / "boot_nylon_albedo.png", alb_u8)
    _write_png(OUT_DIR / "boot_nylon_normal.png", nrm_u8)
    _write_png(OUT_DIR / "boot_nylon_roughness.png", rgh_u8)
    _stats("boot_nylon", alb_u8, nrm_u8, rgh_u8)


def gen_rubber(res: int = 1024) -> None:
    """Dark earthy muddy-brown-charcoal vulcanized Vibram rubber with concrete/earth grit."""
    rng = np.random.default_rng(701)
    macro = periodic_fbm(res, 6, 3, seed=702, persistence=0.48)
    pebble = periodic_ridged_fbm(res, 48, 3, seed=703, persistence=0.60)
    stipple = rng.random((res, res), dtype=np.float32)
    raw_sc = np.clip((rng.random((res, res), dtype=np.float32) - 0.90) * 10.0, 0.0, 1.0)
    scuff_line = np.maximum(periodic_blur_x(raw_sc, 14), periodic_blur_diag(raw_sc, 8, -1))
    fine_dirt = np.clip((rng.random((res, res), dtype=np.float32) - 0.44) * 1.9, 0.0, 1.0) * (1.0 - pebble * 0.72)
    dirt_m = periodic_fbm(res, 14, 3, seed=704, persistence=0.58)
    dust = np.clip(fine_dirt * (0.40 + 0.60 * dirt_m) * 0.75, 0.0, 1.0)

    height = np.clip(0.14 * macro + 0.48 * pebble + 0.34 * stipple - 0.20 * scuff_line, 0.0, 1.0)

    # Dark earthy brown-charcoal rubber (matching refs/left_profile.jpg & front.jpg!)
    c_dark = np.array([28.0, 24.0, 20.0], dtype=np.float32)
    c_mid = np.array([56.0, 48.0, 39.0], dtype=np.float32)
    c_scuff = np.array([82.0, 71.0, 58.0], dtype=np.float32)
    c_dust = np.array([122.0, 108.0, 90.0], dtype=np.float32)

    t = np.clip(0.26 * macro + 0.44 * pebble + 0.30 * stipple, 0.0, 1.0)[..., None]
    alb = c_dark * (1.0 - t) + c_mid * t
    alb = alb * (1.0 - dust[..., None] * 0.40) + c_dust * (dust[..., None] * 0.40)
    alb = alb * (1.0 - scuff_line[..., None] * 0.26) + c_scuff * (scuff_line[..., None] * 0.26)
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    nrm_u8 = height_to_normal_gl(height, strength=9.8)

    rgh = 0.74 + 0.08 * (1.0 - pebble) + 0.09 * dust - 0.14 * scuff_line + 0.03 * (stipple - 0.5)
    rgh_u8 = _clamp_rgh_u8(rgh, lo=0.56, hi=0.88)

    _write_png(OUT_DIR / "boot_rubber_albedo.png", alb_u8)
    _write_png(OUT_DIR / "boot_rubber_normal.png", nrm_u8)
    _write_png(OUT_DIR / "boot_rubber_roughness.png", rgh_u8)
    _stats("boot_rubber", alb_u8, nrm_u8, rgh_u8)


def gen_lace(res: int = 512) -> None:
    """Earthy brown-taupe diamond-braided boot cord."""
    rng = np.random.default_rng(801)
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

    dust = periodic_fbm(res, 10, 3, seed=802, persistence=0.58)
    c_lo = np.array([34.0, 28.0, 22.0], dtype=np.float32)
    c_hi = np.array([88.0, 75.0, 58.0], dtype=np.float32)
    alb = c_lo * (1.0 - height[..., None]) + c_hi * height[..., None]
    alb *= (0.88 + 0.24 * dust[..., None])
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    nrm_u8 = height_to_normal_gl(height, strength=7.8)

    rgh = 0.76 + 0.09 * (1.0 - height) + 0.04 * (dust - 0.5)
    rgh_u8 = _clamp_rgh_u8(rgh, lo=0.68, hi=0.88)

    _write_png(OUT_DIR / "boot_lace_albedo.png", alb_u8)
    _write_png(OUT_DIR / "boot_lace_normal.png", nrm_u8)
    _write_png(OUT_DIR / "boot_lace_roughness.png", rgh_u8)
    _stats("boot_lace", alb_u8, nrm_u8, rgh_u8)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gen_suede(1024)
    gen_nylon(1024)
    gen_rubber(1024)
    gen_lace(512)
    print(f"Generated all 12 Clara boot PBR textures in {OUT_DIR}")


if __name__ == "__main__":
    main()
