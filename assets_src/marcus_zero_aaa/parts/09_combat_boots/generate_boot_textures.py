#!/usr/bin/env python3
"""Generate seamless periodic procedural PBR textures for Marcus Zero combat boots.

Outputs (all seamless, OpenGL +Y tangent normals, roughness >= 0.045):
  - boot_suede_{albedo,normal,roughness}.png (1024x1024)
  - boot_nylon_{albedo,normal,roughness}.png (1024x1024)
  - boot_rubber_{albedo,normal,roughness}.png (1024x1024)
  - boot_lace_{albedo,normal,roughness}.png (512x512)

Uses pure NumPy + stdlib zlib/struct PNG writer so it runs cleanly under
Blender 5.3.1's bundled Python without acquiring /tmp/blender.lock.
"""

from __future__ import annotations

import os
import struct
import zlib
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "textures"


# ---------------------------------------------------------------------------
# Minimal fast PNG writer (RGB 8-bit & L 8-bit)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Tileable periodic noise & normal conversion helpers
# ---------------------------------------------------------------------------

def periodic_value_noise(res: int, freq: int, rng: np.random.Generator) -> np.ndarray:
    """Smoothly interpolated 2D periodic value noise in [0, 1]."""
    grid = rng.random((freq, freq), dtype=np.float32)
    ys = (np.arange(res, dtype=np.float32) * freq) / res
    xs = (np.arange(res, dtype=np.float32) * freq) / res
    yi = np.floor(ys).astype(np.int32)
    xi = np.floor(xs).astype(np.int32)
    yf = ys - yi
    xf = xs - xi
    # Quintic smoothstep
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
    acc /= max(amp_sum, 1e-6)
    return np.clip(acc, 0.0, 1.0)


def periodic_ridged_fbm(res: int, base_freq: int, octaves: int, seed: int, persistence: float = 0.56) -> np.ndarray:
    """Ridged periodic turbulence for crisp tumbled leather pebbles and crease valleys."""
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
    acc /= max(amp_sum, 1e-6)
    return np.clip(acc, 0.0, 1.0)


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
    # Row 0 is top of image (V=1 in OpenGL/Blender), so +Y points toward decreasing row index.
    # dH/dx = (H(x+1) - H(x-1)) * 0.5 ; dH/dy = (H(row-1) - H(row+1)) * 0.5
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


def _stats(name: str, alb: np.ndarray, nrm: np.ndarray, rgh: np.ndarray) -> None:
    print(
        f"[{name}] alb_mean={alb.mean(axis=(0,1)).round(1)} "
        f"nrm_mean={nrm.mean(axis=(0,1)).round(1)} nrm_std={nrm.std(axis=(0,1)).round(1)} "
        f"rgh=[{rgh.min()/255:.3f}, {rgh.max()/255:.3f}] mean={rgh.mean()/255:.3f}"
    )


def _clamp_rgh_u8(r: np.ndarray, lo: float = 0.48, hi: float = 0.85) -> np.ndarray:
    return np.clip(np.round(np.clip(r, lo, hi) * 255.0), int(np.ceil(lo * 255.0)), int(np.floor(hi * 255.0))).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. Gritty Tactical Leather / Suede Nubuck (1024x1024)
# ---------------------------------------------------------------------------

def gen_suede(res: int = 1024) -> None:
    rng = np.random.default_rng(101)
    macro = periodic_fbm(res, 6, 3, seed=102, persistence=0.50)
    mid = periodic_fbm(res, 18, 3, seed=103, persistence=0.58)
    # Tumbled leather pebble cells (ridged) + micro pore grain + suede nap
    pebble = periodic_ridged_fbm(res, 44, 3, seed=106, persistence=0.60)
    pores = periodic_fbm(res, 112, 2, seed=107, persistence=0.65)
    fine = rng.random((res, res), dtype=np.float32)

    # Organic branching micro-crease veins (warped periodic sine networks)
    u = np.arange(res, dtype=np.float32) / res
    v = np.arange(res, dtype=np.float32) / res
    uu, vv = np.meshgrid(u, v)
    warp_a = periodic_fbm(res, 8, 3, seed=108, persistence=0.55)
    warp_b = periodic_fbm(res, 14, 3, seed=109, persistence=0.55)
    vein_1 = 1.0 - np.abs(np.sin((vv * 7.0 + uu * 2.0 + warp_a * 1.45) * np.pi))
    vein_2 = 1.0 - np.abs(np.sin((vv * 13.0 - uu * 4.0 + warp_b * 1.80) * np.pi))
    crease_groove = np.clip((vein_1 ** 8.0) * 0.72 + (vein_2 ** 10.0) * 0.48, 0.0, 1.0)

    # Directional scuffs & gritty scrapes (catching light smoothly on worn ridges)
    scuff_n = periodic_fbm(res, 12, 3, seed=104, persistence=0.60)
    raw_sc = np.clip((rng.random((res, res), dtype=np.float32) - 0.945) * 18.0, 0.0, 1.0)
    scuff_streak = np.maximum(
        periodic_blur_x(raw_sc, 14),
        periodic_blur_diag(np.clip((rng.random((res, res), dtype=np.float32) - 0.955) * 20.0, 0.0, 1.0), 11, 1),
    )
    scuff_mask = np.clip(
        np.clip((scuff_n - 0.60) * 2.4, 0.0, 1.0) * 0.55 + scuff_streak * 0.65,
        0.0,
        1.0,
    )

    # Realistic pale concrete grit settled in grain valleys and micro-crease troughs
    dust_patch = periodic_fbm(res, 10, 3, seed=110, persistence=0.58)
    dust_spec = np.clip((rng.random((res, res), dtype=np.float32) - 0.55) * 2.2, 0.0, 1.0)
    valley_mask = np.clip(1.0 - pebble * 0.85, 0.0, 1.0) * 0.65 + crease_groove * 0.85
    dust = np.clip(
        (0.42 * valley_mask + 0.58 * dust_spec * valley_mask) * (0.45 + 0.55 * dust_patch) * 0.72,
        0.0,
        1.0,
    )

    nap = periodic_blur_x(fine, 1) * 0.18 + pores * 0.30 + pebble * 0.52
    height = np.clip(
        0.16 * mid + 0.44 * pebble + 0.24 * pores + 0.08 * fine - 0.38 * crease_groove - 0.16 * scuff_streak,
        0.0,
        1.0,
    )

    # Gritty readable charcoal-black tactical leather/nubuck (not crushed #000000, not washed grey)
    c_dark = np.array([17.0, 18.0, 16.0], dtype=np.float32)
    c_mid = np.array([34.0, 35.0, 32.0], dtype=np.float32)
    c_scuff = np.array([58.0, 56.0, 50.0], dtype=np.float32)
    c_dust = np.array([86.0, 81.0, 72.0], dtype=np.float32)

    t_var = np.clip(0.24 * macro + 0.32 * mid + 0.44 * nap, 0.0, 1.0)[..., None]
    alb = c_dark * (1.0 - t_var) + c_mid * t_var
    # Darken deep micro-creases slightly for crisp relief
    alb *= (1.0 - 0.34 * crease_groove[..., None])
    alb = alb * (1.0 - scuff_mask[..., None] * 0.46) + c_scuff * (scuff_mask[..., None] * 0.46)
    alb = alb * (1.0 - dust[..., None] * 0.34) + c_dust * (dust[..., None] * 0.34)
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    # Strong tactile OpenGL +Y normal relief (targets mean_B ~ 222-234 vs flat 250.5!)
    nrm_u8 = height_to_normal_gl(height, strength=14.5)

    # Roughness strictly 0.49-0.83: matte nubuck grain, burnished scuffs, dusty valleys
    rgh = (
        0.65
        + 0.11 * (1.0 - pebble)
        + 0.08 * crease_groove
        + 0.08 * dust
        - 0.15 * scuff_mask
        + 0.04 * (pores - 0.5)
    )
    rgh_u8 = _clamp_rgh_u8(rgh, lo=0.49, hi=0.83)

    _write_png(OUT_DIR / "boot_suede_albedo.png", alb_u8)
    _write_png(OUT_DIR / "boot_suede_normal.png", nrm_u8)
    _write_png(OUT_DIR / "boot_suede_roughness.png", rgh_u8)
    _stats("boot_suede", alb_u8, nrm_u8, rgh_u8)


# ---------------------------------------------------------------------------
# 2. 1000D Cordura Ballistic Nylon Quarter Panels (1024x1024)
# ---------------------------------------------------------------------------

def gen_nylon(res: int = 1024) -> None:
    rng = np.random.default_rng(201)
    # Coarser 64-cell basketweave so 1000D yarn clearly reads on boot quarters without moire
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

    warp_fib = 0.86 + 0.14 * np.sin(fu * np.pi * 6.0)
    weft_fib = 0.86 + 0.14 * np.sin(fv * np.pi * 6.0)

    h_warp = (warp_arch ** 0.62) * warp_wave * warp_fib
    h_weft = (weft_arch ** 0.62) * weft_wave * weft_fib
    weave_h = np.where(is_warp_top, h_warp * 0.94 + h_weft * 0.16, h_weft * 0.94 + h_warp * 0.16)
    weave_h = np.clip(weave_h, 0.0, 1.0)

    macro = periodic_fbm(res, 6, 3, seed=202, persistence=0.50)
    grit_n = periodic_fbm(res, 24, 2, seed=203, persistence=0.55)
    dust_spec = np.clip((rng.random((res, res), dtype=np.float32) - 0.56) * 2.2, 0.0, 1.0)
    dust = np.clip(dust_spec * (1.0 - weave_h * 0.72) * (0.45 + 0.55 * macro) * 0.85, 0.0, 1.0)
    height = np.clip(weave_h * 0.88 + grit_n * 0.12, 0.0, 1.0)

    # Rich matte charcoal-black 1000D Cordura (readable contrast vs smooth/scuffed leather)
    c_trough = np.array([13.0, 15.0, 16.0], dtype=np.float32)
    c_crown = np.array([31.0, 34.0, 35.0], dtype=np.float32)
    c_dust = np.array([68.0, 65.0, 58.0], dtype=np.float32)

    alb = c_trough * (1.0 - weave_h[..., None]) + c_crown * weave_h[..., None]
    alb *= (0.90 + 0.18 * macro[..., None])
    alb = alb * (1.0 - dust[..., None] * 0.28) + c_dust * (dust[..., None] * 0.28)
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    nrm_u8 = height_to_normal_gl(height, strength=5.0)

    # Roughness strictly 0.56-0.83: slightly shinier ballistic nylon yarn crowns vs dusty matte troughs
    rgh = 0.78 - 0.18 * weave_h + 0.05 * dust + 0.03 * (macro - 0.5)
    rgh_u8 = _clamp_rgh_u8(rgh, lo=0.56, hi=0.83)

    _write_png(OUT_DIR / "boot_nylon_albedo.png", alb_u8)
    _write_png(OUT_DIR / "boot_nylon_normal.png", nrm_u8)
    _write_png(OUT_DIR / "boot_nylon_roughness.png", rgh_u8)
    _stats("boot_nylon", alb_u8, nrm_u8, rgh_u8)


# ---------------------------------------------------------------------------
# 3. Vulcanized Vibram Outsole & Midsole Rubber (1024x1024)
# ---------------------------------------------------------------------------

def gen_rubber(res: int = 1024) -> None:
    rng = np.random.default_rng(301)
    macro = periodic_fbm(res, 6, 3, seed=302, persistence=0.48)
    pebble = periodic_ridged_fbm(res, 48, 3, seed=303, persistence=0.60)
    stipple = rng.random((res, res), dtype=np.float32)
    raw_sc = np.clip((rng.random((res, res), dtype=np.float32) - 0.90) * 10.0, 0.0, 1.0)
    scuff_line = np.maximum(periodic_blur_x(raw_sc, 14), periodic_blur_diag(raw_sc, 8, -1))
    fine_dirt = np.clip((rng.random((res, res), dtype=np.float32) - 0.45) * 1.9, 0.0, 1.0) * (1.0 - pebble * 0.72)
    dirt_m = periodic_fbm(res, 14, 3, seed=304, persistence=0.58)
    dust = np.clip(fine_dirt * (0.40 + 0.60 * dirt_m) * 0.78, 0.0, 1.0)

    height = np.clip(0.14 * macro + 0.48 * pebble + 0.34 * stipple - 0.22 * scuff_line, 0.0, 1.0)

    # Gritty charcoal-black Vibram rubber with realistic concrete grit specks
    c_dark = np.array([15.0, 16.0, 14.0], dtype=np.float32)
    c_mid = np.array([31.0, 32.0, 29.0], dtype=np.float32)
    c_scuff = np.array([52.0, 51.0, 46.0], dtype=np.float32)
    c_dust = np.array([86.0, 80.0, 70.0], dtype=np.float32)

    t = np.clip(0.26 * macro + 0.44 * pebble + 0.30 * stipple, 0.0, 1.0)[..., None]
    alb = c_dark * (1.0 - t) + c_mid * t
    alb = alb * (1.0 - dust[..., None] * 0.44) + c_dust * (dust[..., None] * 0.44)
    alb = alb * (1.0 - scuff_line[..., None] * 0.28) + c_scuff * (scuff_line[..., None] * 0.28)
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    nrm_u8 = height_to_normal_gl(height, strength=9.2)

    # Roughness strictly 0.56-0.85: scuffed lug rubber slightly lower, dusty grit pits high
    rgh = 0.72 + 0.08 * (1.0 - pebble) + 0.09 * dust - 0.12 * scuff_line + 0.03 * (stipple - 0.5)
    rgh_u8 = _clamp_rgh_u8(rgh, lo=0.56, hi=0.85)

    _write_png(OUT_DIR / "boot_rubber_albedo.png", alb_u8)
    _write_png(OUT_DIR / "boot_rubber_normal.png", nrm_u8)
    _write_png(OUT_DIR / "boot_rubber_roughness.png", rgh_u8)
    _stats("boot_rubber", alb_u8, nrm_u8, rgh_u8)


# ---------------------------------------------------------------------------
# 4. Braided Cotton/Nylon Boot Lace (512x512)
# ---------------------------------------------------------------------------

def gen_lace(res: int = 512) -> None:
    rng = np.random.default_rng(401)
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

    dust = periodic_fbm(res, 10, 3, seed=402, persistence=0.58)
    c_lo = np.array([12.0, 13.0, 12.0], dtype=np.float32)
    c_hi = np.array([36.0, 37.0, 33.0], dtype=np.float32)
    alb = c_lo * (1.0 - height[..., None]) + c_hi * height[..., None]
    alb *= (0.88 + 0.26 * dust[..., None])
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    nrm_u8 = height_to_normal_gl(height, strength=7.2)

    rgh = 0.74 + 0.10 * (1.0 - height) + 0.04 * (dust - 0.5)
    rgh_u8 = _clamp_rgh_u8(rgh, lo=0.68, hi=0.85)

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
    print(f"Generated all 12 boot PBR textures in {OUT_DIR}")


if __name__ == "__main__":
    main()
