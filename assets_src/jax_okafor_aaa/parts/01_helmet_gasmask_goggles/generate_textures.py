#!/usr/bin/env python3
"""Procedural PBR texture generator for Jax 'Rhino' Okafor Part 01 (Helmet, Goggles, Gas Mask, Balaclava).

Generates crisp tileable sRGB Albedo, Roughness (non-color, clamped >= 0.045 / >= 12/255),
and OpenGL +Y tangent-space Normal maps (mean_B > 180.0, mean_R/G in [95, 165], real relief stddev)
inside assets_src/jax_okafor_aaa/parts/01_helmet_gasmask_goggles/textures/.
"""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path

import numpy as np


OUT_DIR = Path(__file__).resolve().parent / "textures"


def _write_png(path: Path, arr_u8: np.ndarray) -> None:
    """Write RGB (H,W,3) or L (H,W) uint8 numpy array to PNG via stdlib zlib."""
    if arr_u8.ndim == 2:
        h, w = arr_u8.shape
        color_type = 0
        raw = b"".join(b"\x00" + arr_u8[y].tobytes() for y in range(h))
    elif arr_u8.ndim == 3 and arr_u8.shape[2] == 3:
        h, w, _ = arr_u8.shape
        color_type = 2
        raw = b"".join(b"\x00" + arr_u8[y].tobytes() for y in range(h))
    else:
        raise ValueError(f"Unsupported PNG array shape: {arr_u8.shape}")

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, level=6)) + _chunk(b"IEND", b"")
    path.write_bytes(png)


def _hex_srgb(h: str) -> np.ndarray:
    s = h.lstrip("#")
    return np.array([int(s[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float32) / 255.0


def _tileable_fbm(res: int, octaves: list[tuple[int, float]], seed: int = 42) -> np.ndarray:
    """Periodic Fourier/bilinear value noise guaranteed seamlessly tileable on [0, res)."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((res, res), dtype=np.float32)
    weight_sum = 0.0
    yy, xx = np.meshgrid(np.arange(res, dtype=np.float32), np.arange(res, dtype=np.float32), indexing="ij")
    for freq, amp in octaves:
        grid = rng.standard_normal((freq, freq)).astype(np.float32)
        fx = (xx / res) * freq
        fy = (yy / res) * freq
        x0 = np.floor(fx).astype(np.int32) % freq
        y0 = np.floor(fy).astype(np.int32) % freq
        x1 = (x0 + 1) % freq
        y1 = (y0 + 1) % freq
        tx = fx - np.floor(fx)
        ty = fy - np.floor(fy)
        # Quintic smoothstep
        sx = tx * tx * tx * (tx * (tx * 6.0 - 15.0) + 10.0)
        sy = ty * ty * ty * (ty * (ty * 6.0 - 15.0) + 10.0)
        v00 = grid[y0, x0]
        v10 = grid[y0, x1]
        v01 = grid[y1, x0]
        v11 = grid[y1, x1]
        top = v00 * (1.0 - sx) + v10 * sx
        bot = v01 * (1.0 - sx) + v11 * sx
        val = top * (1.0 - sy) + bot * sy
        acc += val * amp
        weight_sum += amp
    acc /= max(1e-6, weight_sum)
    mn, mx = float(acc.min()), float(acc.max())
    return (acc - mn) / max(1e-6, mx - mn)


def _height_to_opengl_normal(height: np.ndarray, strength: float = 2.5) -> np.ndarray:
    """Convert periodic heightfield [0,1] into OpenGL +Y tangent-space normal RGB uint8 image.

    Note: In image coordinates, row 0 is top (V=1.0) and row increasing goes DOWN (V decreasing).
    Therefore dH/dV (OpenGL +Y up) = -dH/drow!
    """
    h = height.astype(np.float32)
    dh_dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    dh_drow = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * strength
    dh_dy = -dh_drow  # +Y UP in UV / OpenGL tangent space
    nx = -dh_dx
    ny = -dh_dy
    nz = np.ones_like(nx)
    ln = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    nx /= ln
    ny /= ln
    nz /= ln
    rgb = np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)
    return np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _save_rgb(arr01: np.ndarray, path: Path) -> None:
    img = np.clip(arr01 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    _write_png(path, img)


def _save_gray(arr01: np.ndarray, path: Path, min_byte: int = 12) -> None:
    img = np.clip(arr01 * 255.0 + 0.5, min_byte, 255).astype(np.uint8)
    _write_png(path, img)


def _save_normal(height: np.ndarray, strength: float, path: Path) -> None:
    nrm = _height_to_opengl_normal(height, strength=strength)
    _write_png(path, nrm)


def generate_helmet_shell() -> None:
    """Matte-black/dark-gunmetal ballistic helmet shell (#434649) with micro-pebble & subtle scuffs."""
    res = 1024
    base_col = _hex_srgb("#434649")
    scuff_col = _hex_srgb("#595E63")
    dust_col = _hex_srgb("#333537")

    macro = _tileable_fbm(res, [(6, 1.0), (14, 0.55), (32, 0.25)], seed=101)
    micro = _tileable_fbm(res, [(64, 0.5), (128, 0.9), (256, 0.8), (512, 0.35)], seed=102)
    scuff = _tileable_fbm(res, [(10, 0.8), (24, 0.7), (56, 0.5)], seed=103)
    # Directional scratch-like micro-streaks
    rng = np.random.default_rng(104)
    scratches = np.zeros((res, res), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(res), np.arange(res), indexing="ij")
    for _ in range(95):
        x0 = rng.uniform(0, res)
        y0 = rng.uniform(0, res)
        ang = rng.uniform(0, math.pi)
        length = rng.uniform(22, 115)
        w = rng.uniform(0.7, 1.7)
        ca, sa = math.cos(ang), math.sin(ang)
        dx = ((xx - x0 + res * 0.5) % res) - res * 0.5
        dy = ((yy - y0 + res * 0.5) % res) - res * 0.5
        u = dx * ca + dy * sa
        v = -dx * sa + dy * ca
        mask = (np.abs(u) <= length * 0.5) & (np.abs(v) <= w)
        if np.any(mask):
            fade = (1.0 - np.abs(u[mask]) / (length * 0.5)) * np.exp(-0.5 * (v[mask] / (w * 0.55)) ** 2)
            scratches[mask] = np.maximum(scratches[mask], fade * rng.uniform(0.35, 0.85))

    scuff_mask = np.clip((scuff - 0.62) * 3.0, 0.0, 1.0) * 0.42 + scratches * 0.55
    dust_mask = np.clip((macro - 0.55) * 1.9, 0.0, 1.0) * 0.25

    albedo = base_col[None, None, :] * (0.90 + 0.18 * macro[:, :, None])
    albedo = albedo * (1.0 - dust_mask[:, :, None]) + dust_col[None, None, :] * dust_mask[:, :, None]
    albedo = albedo * (1.0 - scuff_mask[:, :, None]) + scuff_col[None, None, :] * scuff_mask[:, :, None]
    albedo *= (0.95 + 0.10 * micro[:, :, None])

    height = 0.72 * micro + 0.28 * macro - 0.35 * scratches
    rough = 0.50 + 0.16 * (1.0 - scuff_mask) + 0.08 * macro - 0.12 * scratches
    rough = np.clip(rough, 0.28, 0.76)

    _save_rgb(albedo, OUT_DIR / "helmet_polymer_albedo.png")
    _save_gray(rough, OUT_DIR / "helmet_polymer_rough.png")
    _save_normal(height, strength=4.2, path=OUT_DIR / "helmet_polymer_normal.png")


def generate_velcro_loop() -> None:
    """Matte charcoal fuzzy loop Velcro panel texture."""
    res = 512
    base_col = _hex_srgb("#222427")
    hi_col = _hex_srgb("#33363A")

    yy, xx = np.meshgrid(np.arange(res, dtype=np.float32), np.arange(res, dtype=np.float32), indexing="ij")
    warp = 0.5 + 0.5 * np.sin((xx / res) * 2.0 * math.pi * 64.0)
    weft = 0.5 + 0.5 * np.sin((yy / res) * 2.0 * math.pi * 64.0)
    fuzz = _tileable_fbm(res, [(32, 0.4), (64, 0.7), (128, 1.0), (256, 0.8)], seed=201)
    tuft = _tileable_fbm(res, [(16, 0.8), (40, 0.9), (96, 0.6)], seed=202)
    height = 0.48 * fuzz + 0.28 * tuft + 0.14 * (warp * 0.6 + weft * 0.4) + 0.10 * np.maximum(warp, weft)

    albedo = base_col[None, None, :] * (0.82 + 0.36 * height[:, :, None]) + hi_col[None, None, :] * (0.18 * (tuft > 0.68)[:, :, None])
    rough = np.clip(0.86 + 0.10 * fuzz - 0.04 * warp, 0.80, 0.97)

    _save_rgb(albedo, OUT_DIR / "velcro_loop_albedo.png")
    _save_gray(rough, OUT_DIR / "velcro_loop_rough.png")
    _save_normal(height, strength=6.8, path=OUT_DIR / "velcro_loop_normal.png")


def generate_balaclava_knit() -> None:
    """Breathable matte-black tactical knit balaclava fabric (#1D1F22)."""
    res = 1024
    base_col = _hex_srgb("#1F2225")
    hi_col = _hex_srgb("#2B2F34")

    yy, xx = np.meshgrid(np.arange(res, dtype=np.float32), np.arange(res, dtype=np.float32), indexing="ij")
    u = xx / res
    v = yy / res
    rib = 0.5 + 0.5 * np.sin(u * 2.0 * math.pi * 128.0)
    course = 0.5 + 0.5 * np.sin(v * 2.0 * math.pi * 192.0 + np.sin(u * 2.0 * math.pi * 128.0) * 0.8)
    # Fine knit V-loop micro pattern
    vloop = 0.5 + 0.5 * np.cos((u * 128.0 + np.abs((v * 96.0) % 1.0 - 0.5) * 0.9) * 2.0 * math.pi)
    var = _tileable_fbm(res, [(8, 0.9), (20, 0.5), (64, 0.25)], seed=301)
    height = 0.35 * rib + 0.28 * course + 0.22 * vloop + 0.15 * var

    albedo = base_col[None, None, :] * (0.86 + 0.22 * var[:, :, None]) * (0.88 + 0.20 * rib[:, :, None])
    albedo += (hi_col - base_col)[None, None, :] * (0.35 * np.clip(vloop - 0.45, 0.0, 1.0)[:, :, None])
    rough = np.clip(0.84 + 0.09 * (1.0 - rib) + 0.04 * var, 0.78, 0.95)

    _save_rgb(albedo, OUT_DIR / "balaclava_knit_albedo.png")
    _save_gray(rough, OUT_DIR / "balaclava_knit_rough.png")
    _save_normal(height, strength=5.4, path=OUT_DIR / "balaclava_knit_normal.png")


def generate_webbing_strap() -> None:
    """Heavy matte-black elastic/nylon goggle strap & chinstrap webbing."""
    res = 512
    base_col = _hex_srgb("#1C1E21")
    hi_col = _hex_srgb("#2A2D31")

    yy, xx = np.meshgrid(np.arange(res, dtype=np.float32), np.arange(res, dtype=np.float32), indexing="ij")
    u = xx / res
    v = yy / res
    # Herringbone / ribbed tactical webbing
    chevron = 0.5 + 0.5 * np.sin((u * 48.0 + np.abs((v * 8.0) % 1.0 - 0.5) * 4.0) * 2.0 * math.pi)
    weft = 0.5 + 0.5 * np.sin(v * 2.0 * math.pi * 112.0)
    var = _tileable_fbm(res, [(8, 0.8), (24, 0.5), (64, 0.3)], seed=401)
    height = 0.45 * chevron + 0.35 * weft + 0.20 * var

    albedo = base_col[None, None, :] * (0.86 + 0.20 * var[:, :, None]) + (hi_col - base_col)[None, None, :] * (0.35 * chevron[:, :, None])
    rough = np.clip(0.76 + 0.14 * (1.0 - weft) + 0.05 * var, 0.68, 0.94)

    _save_rgb(albedo, OUT_DIR / "webbing_strap_albedo.png")
    _save_gray(rough, OUT_DIR / "webbing_strap_rough.png")
    _save_normal(height, strength=5.8, path=OUT_DIR / "webbing_strap_normal.png")


def generate_gasmask_rubber() -> None:
    """Vulcanized matte-black chlorobutyl elastomer gas-mask rubber (#26292E)."""
    res = 1024
    base_col = _hex_srgb("#26292E")
    wear_col = _hex_srgb("#373B42")

    macro = _tileable_fbm(res, [(6, 1.0), (16, 0.55), (36, 0.3)], seed=501)
    stipple = _tileable_fbm(res, [(96, 0.65), (192, 0.95), (384, 0.65)], seed=502)
    rub = _tileable_fbm(res, [(12, 0.7), (28, 0.6)], seed=503)
    wear_mask = np.clip((rub - 0.58) * 2.6, 0.0, 1.0) * 0.35

    albedo = base_col[None, None, :] * (0.88 + 0.22 * macro[:, :, None])
    albedo = albedo * (1.0 - wear_mask[:, :, None]) + wear_col[None, None, :] * wear_mask[:, :, None]
    albedo *= (0.96 + 0.08 * stipple[:, :, None])

    height = 0.70 * stipple + 0.30 * macro
    rough = np.clip(0.50 + 0.18 * (1.0 - wear_mask) + 0.08 * (1.0 - stipple), 0.34, 0.72)

    _save_rgb(albedo, OUT_DIR / "gasmask_rubber_albedo.png")
    _save_gray(rough, OUT_DIR / "gasmask_rubber_rough.png")
    _save_normal(height, strength=3.6, path=OUT_DIR / "gasmask_rubber_normal.png")


def generate_tpu_polymer() -> None:
    """Glass-filled matte-black molded TPU goggle frame / ARC rail polymer (#212428)."""
    res = 512
    base_col = _hex_srgb("#23262A")
    hi_col = _hex_srgb("#31353B")

    macro = _tileable_fbm(res, [(8, 0.8), (20, 0.45)], seed=601)
    grain = _tileable_fbm(res, [(64, 0.6), (128, 0.95), (256, 0.7)], seed=602)
    albedo = base_col[None, None, :] * (0.90 + 0.18 * macro[:, :, None]) + (hi_col - base_col)[None, None, :] * (0.28 * np.clip(macro - 0.52, 0.0, 1.0)[:, :, None])
    height = 0.78 * grain + 0.22 * macro
    rough = np.clip(0.42 + 0.16 * macro + 0.06 * (1.0 - grain), 0.30, 0.64)

    _save_rgb(albedo, OUT_DIR / "tpu_polymer_albedo.png")
    _save_gray(rough, OUT_DIR / "tpu_polymer_rough.png")
    _save_normal(height, strength=3.2, path=OUT_DIR / "tpu_polymer_normal.png")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generate_helmet_shell()
    generate_velcro_loop()
    generate_balaclava_knit()
    generate_webbing_strap()
    generate_gasmask_rubber()
    generate_tpu_polymer()
    files = sorted(OUT_DIR.glob("*.png"))
    print(f"[generate_textures] Wrote {len(files)} PNG textures to {OUT_DIR}")
    for p in files:
        print(f"  {p.name}: {p.stat().st_size} B")


if __name__ == "__main__":
    main()
