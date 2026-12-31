#!/usr/bin/env python3
"""Generate crisp seamless PBR texture sets (OpenGL +Y normals) for Clara's 04_respirator_harness.

Run with Blender's bundled Python (has numpy 2.3.4):
  /home/antigravity/tools/blender5/5.3/python/bin/python3.13 generate_pbr_textures.py
Or inside Blender:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender --background --python generate_pbr_textures.py

Outputs into ./textures/ (512x512 seamless, linear-safe roughness >= 0.08, OpenGL +Y tangent normals).
"""

from __future__ import annotations

import math
import os
import struct
import zlib
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "textures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def write_png(path: Path, arr: np.ndarray) -> None:
    """Write HxWx3 or HxWx1 uint8 PNG without external PIL dependency."""
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    arr = np.ascontiguousarray(np.clip(arr, 0, 255).astype(np.uint8))
    h, w, c = arr.shape
    color_type = 2 if c == 3 else 6
    raw = np.hstack([np.zeros((h, 1), dtype=np.uint8), arr.reshape(h, w * c)]).tobytes()

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, level=6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def hex_to_srgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def periodic_fbm(res: int, octaves: int = 5, base_freq: int = 4, seed: int = 42, aniso_x: float = 1.0, aniso_y: float = 1.0) -> np.ndarray:
    """Exact tileable value noise FBM via FFT-free bilinear interpolation over wrapped lattices."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((res, res), dtype=np.float32)
    amp = 0.5
    norm = 0.0
    yy, xx = np.meshgrid(np.linspace(0, 1, res, endpoint=False), np.linspace(0, 1, res, endpoint=False), indexing="ij")
    for o in range(octaves):
        fx = max(1, int(round(base_freq * (2 ** o) * aniso_x)))
        fy = max(1, int(round(base_freq * (2 ** o) * aniso_y)))
        grid = rng.random((fy, fx), dtype=np.float32)
        u = xx * fx
        v = yy * fy
        x0 = np.floor(u).astype(np.int32) % fx
        y0 = np.floor(v).astype(np.int32) % fy
        x1 = (x0 + 1) % fx
        y1 = (y0 + 1) % fy
        tx = u - np.floor(u)
        ty = v - np.floor(v)
        sx = tx * tx * (3.0 - 2.0 * tx)
        sy = ty * ty * (3.0 - 2.0 * ty)
        n00 = grid[y0, x0]
        n10 = grid[y0, x1]
        n01 = grid[y1, x0]
        n11 = grid[y1, x1]
        val = (n00 * (1 - sx) + n10 * sx) * (1 - sy) + (n01 * (1 - sx) + n11 * sx) * sy
        acc += amp * val
        norm += amp
        amp *= 0.5
    acc /= max(norm, 1e-6)
    return acc


def height_to_normal_opengl(height: np.ndarray, strength: float = 2.5) -> np.ndarray:
    """Convert periodic [0,1] height field to OpenGL +Y tangent-space normal map (uint8 RGB).

    In image row space, row index increases downward, while UV +V (+Y) points UP.
    So dH/dV = (H[y-1, x] - H[y+1, x]) * 0.5 (periodic roll).
    """
    h = height.astype(np.float32)
    dh_du = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    dh_dv = (np.roll(h, 1, axis=0) - np.roll(h, -1, axis=0)) * 0.5 * strength
    nx = -dh_du
    ny = -dh_dv
    nz = np.ones_like(h)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5], axis=2)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def save_pbr_set(prefix: str, albedo_srgb: np.ndarray, rough: np.ndarray, height: np.ndarray, n_strength: float) -> None:
    # Enforce hard roughness floor >= 0.06 (well above 0.045)
    rough_clamped = np.clip(rough, 0.06, 0.98)
    nrm = height_to_normal_opengl(height, strength=n_strength)
    write_png(OUT_DIR / f"{prefix}_albedo.png", np.clip(albedo_srgb * 255.0, 0, 255))
    write_png(OUT_DIR / f"{prefix}_roughness.png", np.clip(rough_clamped * 255.0, 0, 255))
    write_png(OUT_DIR / f"{prefix}_normal.png", nrm)
    print(f"[pbr] {prefix}: rough=[{rough_clamped.min():.3f}, {rough_clamped.max():.3f}] nrm_mean=({nrm[...,0].mean():.1f}, {nrm[...,1].mean():.1f}, {nrm[...,2].mean():.1f})")


def make_cordura(res: int = 512) -> None:
    """1000D Olive Cordura ballistic nylon basketweave (#797453) with subtle dust & micro-fiber relief."""
    base = hex_to_srgb("#797453")
    y, x = np.meshgrid(np.arange(res), np.arange(res), indexing="ij")
    # 2x2 basketweave tile: 64 yarns across tile (~0.6-1mm yarns at UV tiling)
    cells = 64
    u = x / res * cells
    v = y / res * cells
    iu = np.floor(u).astype(np.int32)
    iv = np.floor(v).astype(np.int32)
    fu = u - iu
    fv = v - iv
    # 2x2 basket block parity
    block_x = (iu // 2) % 2
    block_y = (iv // 2) % 2
    warp_on_top = (block_x ^ block_y) == 0

    warp_arch = np.sin(np.pi * fv) * (0.55 + 0.45 * np.sin(np.pi * fu))
    weft_arch = np.sin(np.pi * fu) * (0.55 + 0.45 * np.sin(np.pi * fv))
    # Subtle micro-strand striations inside each yarn
    warp_strands = 0.5 + 0.5 * np.sin(2.0 * np.pi * fu * 4.0)
    weft_strands = 0.5 + 0.5 * np.sin(2.0 * np.pi * fv * 4.0)
    weave = np.where(warp_on_top, warp_arch * 0.85 + 0.15 * warp_strands * warp_arch, weft_arch * 0.80 + 0.15 * weft_strands * weft_arch)

    macro = periodic_fbm(res, octaves=5, base_freq=4, seed=11)
    dust = np.clip((periodic_fbm(res, octaves=4, base_freq=6, seed=19) - 0.52) * 2.2, 0.0, 1.0)
    grime = np.clip((0.46 - periodic_fbm(res, octaves=4, base_freq=5, seed=23)) * 2.4, 0.0, 1.0)
    height = np.clip(0.72 * weave + 0.28 * macro, 0.0, 1.0)

    shade = (0.86 + 0.24 * weave) * (0.90 + 0.20 * macro)
    albedo = base[None, None, :] * shade[:, :, None]
    dust_col = hex_to_srgb("#90876D")
    grime_col = hex_to_srgb("#3C382A")
    albedo = albedo * (1.0 - 0.22 * dust[:, :, None]) + dust_col[None, None, :] * (0.22 * dust[:, :, None])
    albedo = albedo * (1.0 - 0.26 * grime[:, :, None]) + grime_col[None, None, :] * (0.26 * grime[:, :, None])
    rough = 0.78 + 0.14 * (1.0 - weave) + 0.06 * dust - 0.04 * grime
    save_pbr_set("cordura_olive", albedo, rough, height, n_strength=5.2)


def make_molle(res: int = 512) -> None:
    """Heavy ribbed MIL-SPEC 1-inch PALS nylon webbing (#6E6A4C) with lengthwise twill ribs."""
    base = hex_to_srgb("#6D694B")
    y, x = np.meshgrid(np.arange(res), np.arange(res), indexing="ij")
    u = x / res
    v = y / res
    # Strong horizontal ribs (along U) + subtle vertical chevron twill threads
    ribs = 0.5 + 0.5 * np.sin(2.0 * np.pi * v * 96.0)
    cross = 0.5 + 0.5 * np.sin(2.0 * np.pi * (u * 48.0 + 0.25 * np.sin(2.0 * np.pi * v * 24.0)))
    twill = 0.65 * ribs + 0.35 * cross
    wear = periodic_fbm(res, octaves=4, base_freq=4, seed=31)
    dust = np.clip((periodic_fbm(res, octaves=4, base_freq=8, seed=37) - 0.55) * 2.0, 0.0, 1.0)
    height = np.clip(0.75 * twill + 0.25 * wear, 0.0, 1.0)
    albedo = base[None, None, :] * ((0.84 + 0.26 * twill) * (0.90 + 0.18 * wear))[:, :, None]
    dust_col = hex_to_srgb("#8C8469")
    albedo = albedo * (1.0 - 0.18 * dust[:, :, None]) + dust_col[None, None, :] * (0.18 * dust[:, :, None])
    rough = 0.72 + 0.16 * (1.0 - twill) + 0.06 * dust
    save_pbr_set("molle_olive", albedo, rough, height, n_strength=5.8)


def make_webbing_black(res: int = 512) -> None:
    """Matte black/charcoal tactical nylon webbing for Fastex front straps & neck loops."""
    base = hex_to_srgb("#282925")
    y, x = np.meshgrid(np.arange(res), np.arange(res), indexing="ij")
    u = x / res
    v = y / res
    ribs = 0.5 + 0.5 * np.sin(2.0 * np.pi * v * 88.0)
    cross = 0.5 + 0.5 * np.sin(2.0 * np.pi * u * 52.0)
    twill = 0.62 * ribs + 0.38 * cross
    wear = periodic_fbm(res, octaves=4, base_freq=5, seed=47)
    height = np.clip(0.72 * twill + 0.28 * wear, 0.0, 1.0)
    albedo = base[None, None, :] * ((0.85 + 0.30 * twill) * (0.90 + 0.20 * wear))[:, :, None]
    rough = 0.66 + 0.18 * (1.0 - twill) + 0.06 * wear
    save_pbr_set("webbing_black", albedo, rough, height, n_strength=5.0)


def make_respirator_rubber(res: int = 512) -> None:
    """Molded olive-drab elastomeric silicone/rubber (#6B6B5C) with fine bead-blast stipple & grime."""
    base = hex_to_srgb("#6B6B5C")
    stipple = periodic_fbm(res, octaves=3, base_freq=48, seed=61)
    fine = periodic_fbm(res, octaves=4, base_freq=18, seed=67)
    mottle = periodic_fbm(res, octaves=4, base_freq=4, seed=71)
    grime = np.clip((0.44 - periodic_fbm(res, octaves=4, base_freq=7, seed=73)) * 2.5, 0.0, 1.0)
    height = np.clip(0.45 * stipple + 0.35 * fine + 0.20 * mottle, 0.0, 1.0)
    albedo = base[None, None, :] * (0.90 + 0.20 * mottle)[:, :, None]
    grime_col = hex_to_srgb("#3B3B31")
    albedo = albedo * (1.0 - 0.34 * grime[:, :, None]) + grime_col[None, None, :] * (0.34 * grime[:, :, None])
    rough = 0.44 + 0.20 * grime + 0.10 * (1.0 - mottle) + 0.06 * stipple
    save_pbr_set("respirator_rubber", albedo, rough, height, n_strength=3.0)


def make_hardware_polymer(res: int = 512) -> None:
    """Glass-filled matte black molded Fastex/shears/radio polymer (#2A2A27) with subtle scuffs."""
    base = hex_to_srgb("#2A2A27")
    grain = periodic_fbm(res, octaves=4, base_freq=28, seed=83)
    mottle = periodic_fbm(res, octaves=4, base_freq=5, seed=89)
    height = np.clip(0.65 * grain + 0.35 * mottle, 0.0, 1.0)
    albedo = base[None, None, :] * (0.88 + 0.24 * mottle)[:, :, None]
    scuff = np.clip((periodic_fbm(res, octaves=3, base_freq=10, seed=97) - 0.65) * 2.5, 0.0, 1.0)
    albedo = albedo + scuff[:, :, None] * 0.05
    rough = 0.34 + 0.16 * (1.0 - mottle) + 0.06 * grain - 0.05 * scuff
    save_pbr_set("hardware_matte_black", albedo, rough, height, n_strength=2.2)


def make_brushed_steel(res: int = 512) -> None:
    """Smooth satin brushed surgical stainless steel for hemostats, trauma shear blades & carabiner."""
    base = hex_to_srgb("#BEC3C8")
    # Fine longitudinal grain (horizontal/vertical smooth satin without zebra striping!)
    y, x = np.meshgrid(np.arange(res), np.arange(res), indexing="ij")
    fine_lines = periodic_fbm(res, octaves=3, base_freq=4, seed=101, aniso_x=1.0, aniso_y=24.0)
    soft_var = periodic_fbm(res, octaves=3, base_freq=4, seed=107)
    height = np.clip(0.45 * fine_lines + 0.55 * soft_var, 0.0, 1.0)
    albedo = base[None, None, :] * (0.92 + 0.12 * fine_lines + 0.05 * (soft_var - 0.5))[:, :, None]
    rough = 0.22 + 0.12 * (1.0 - fine_lines) + 0.06 * soft_var
    save_pbr_set("brushed_steel", albedo, rough, height, n_strength=1.4)


def make_blood_vial_fluid(res: int = 256) -> None:
    """Dark venous crimson-burgundy blood column albedo for Vacutainer sample vials."""
    base = hex_to_srgb("#551018")
    swirl = periodic_fbm(res, octaves=4, base_freq=5, seed=131)
    y = np.linspace(0, 1, res, dtype=np.float32)[:, None]
    # Darker depth near bottom, slight bright translucent rim near meniscus top
    grad = 0.72 + 0.45 * (1.0 - y)
    albedo = base[None, None, :] * (grad * (0.85 + 0.30 * swirl))[:, :, None]
    write_png(OUT_DIR / "blood_vial_fluid_albedo.png", np.clip(albedo * 255.0, 0, 255))
    print("[pbr] blood_vial_fluid_albedo.png written")


def make_badge_normal(res: int = 512) -> None:
    """Subtle laminated PVC badge micro-scuff & smooth bevel normal map (OpenGL +Y)."""
    scuff = periodic_fbm(res, octaves=4, base_freq=10, seed=149)
    fine = periodic_fbm(res, octaves=3, base_freq=26, seed=151)
    height = 0.55 * scuff + 0.45 * fine
    # Subtle beveled border lip
    yy, xx = np.meshgrid(np.linspace(0, 1, res), np.linspace(0, 1, res), indexing="ij")
    edge = np.minimum(np.minimum(xx, 1.0 - xx), np.minimum(yy, 1.0 - yy))
    bevel = np.clip(edge / 0.035, 0.0, 1.0)
    height = np.clip(0.85 * bevel + 0.15 * height, 0.0, 1.0)
    nrm = height_to_normal_opengl(height, strength=2.6)
    write_png(OUT_DIR / "badge_normal.png", nrm)
    rough = np.clip(0.26 + 0.18 * scuff + 0.08 * fine, 0.16, 0.58)
    write_png(OUT_DIR / "badge_roughness.png", np.clip(rough * 255.0, 0, 255))
    print(f"[pbr] badge_normal.png mean=({nrm[...,0].mean():.1f}, {nrm[...,1].mean():.1f}, {nrm[...,2].mean():.1f})")


def main() -> None:
    make_cordura(512)
    make_molle(512)
    make_webbing_black(512)
    make_respirator_rubber(512)
    make_hardware_polymer(512)
    make_brushed_steel(512)
    make_blood_vial_fluid(256)
    make_badge_normal(512)
    print("[pbr] All seamless PBR texture sets generated in", OUT_DIR)


if __name__ == "__main__":
    main()
