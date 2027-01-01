"""Generate seamless tileable 2K PBR texture sets for #02 Elena 'Sentry' Vance (1.740 m)
CBRN Tactical Suit (Fitted Charcoal-Black Jacket + Asymmetric Cargo Trousers + Weathered Yellow Piping).

Runs with Blender's bundled Python 3.13 (NumPy 2.x, pure stdlib PNG writer — zero Blender lock needed):
  /home/antigravity/tools/blender5/5.3/python/bin/python3.13 \
      assets_src/elena_vance_aaa/parts/02_cbrn_suit_jacket_pants/generate_textures.py

Texture sets written to textures/:
  1. cbrn_jacket_twill_{albedo,normal,roughness}.png (2048x2048, JACKET_TILE_M = 0.400 m):
     - Charcoal-black vulcanized/heavy-twill (#2B2E2F - #383B3B), subtle sheenless satin roughness [0.44, 0.56].
     - Crisp 2x2 diagonal tactical twill + micro-vulcanized grain + soft panel crease undulation (OpenGL +Y).
  2. cbrn_pants_twill_{albedo,normal,roughness}.png (2048x2048, PANTS_TILE_M = 0.420 m):
     - Matte charcoal heavy cargo twill (#2D3030 - #3B3D3D), roughness [0.58, 0.72].
     - Deeper woven cargo twill + reinforced thread texture + gentle cloth crease undulation (OpenGL +Y).
  3. cbrn_yellow_trim_{albedo,normal,roughness}.png (1024x1024, YELLOW_TILE_M = 0.180 m):
     - Weathered industrial hazard yellow (#B8923A / #9E7C2F), taped rubberized seam finish, roughness [0.48, 0.62].
  4. cbrn_trim_dark_{albedo,normal,roughness}.png (1024x1024, TRIM_TILE_M = 0.240 m):
     - Matte dark charcoal binding/placket/loop twill (#222526), roughness [0.62, 0.76].
  5. cbrn_zip_metal_{albedo,normal,roughness}.png (512x512):
     - Brushed gunmetal/blackened steel zipper hardware (#4A4E52), roughness [0.34, 0.44].
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path

import numpy as np

PART_DIR = Path(__file__).resolve().parent
OUT_DIR = PART_DIR / "textures"

JACKET_TILE_M = 0.400
PANTS_TILE_M = 0.420
YELLOW_TILE_M = 0.180
TRIM_TILE_M = 0.240

# Visually verified swatches from refs/{front,three_quarter,left_profile,back}.jpg (overrides bad blueprint auto-samples!)
HEX_JACKET_LO = "#2B2E2F"
HEX_JACKET_HI = "#383B3B"
HEX_PANTS_LO = "#2D3030"
HEX_PANTS_HI = "#3B3D3D"
HEX_YELLOW_HI = "#B8923A"
HEX_YELLOW_LO = "#9E7C2F"
HEX_TRIM_DARK = "#222526"
HEX_ZIP_METAL = "#4A4E52"


def _hex_to_rgb01(h: str) -> np.ndarray:
    s = h.lstrip("#")
    return np.array([int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def _write_png_rgb_u8(path: Path, arr_u8: np.ndarray) -> None:
    """Pure stdlib RGB uint8 PNG writer."""
    h, w, c = arr_u8.shape
    assert c == 3 and arr_u8.dtype == np.uint8
    raw = np.empty((h, w * 3 + 1), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = arr_u8.reshape(h, w * 3)
    comp = zlib.compress(raw.tobytes(), level=6)

    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", comp) + chunk(b"IEND", b"")
    path.write_bytes(png)


def _write_png_gray_u8(path: Path, arr_u8: np.ndarray) -> None:
    """RGB-replicated grayscale PNG writer for maximum Blender/glTF compatibility."""
    _write_png_rgb_u8(path, np.repeat(arr_u8[:, :, None], 3, axis=2))


def _periodic_value_noise(h: int, w: int, gy: int, gx: int, rng: np.random.Generator) -> np.ndarray:
    grid = rng.random((gy, gx), dtype=np.float32)
    ys = np.linspace(0.0, gy, h, endpoint=False, dtype=np.float32)
    xs = np.linspace(0.0, gx, w, endpoint=False, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32) % gy
    x0 = np.floor(xs).astype(np.int32) % gx
    y1 = (y0 + 1) % gy
    x1 = (x0 + 1) % gx
    fy = ys - np.floor(ys)
    fx = xs - np.floor(xs)
    wy = (fy * fy * (3.0 - 2.0 * fy))[:, None]
    wx = (fx * fx * (3.0 - 2.0 * fx))[None, :]
    top = grid[y0[:, None], x0[None, :]] * (1.0 - wx) + grid[y0[:, None], x1[None, :]] * wx
    bot = grid[y1[:, None], x0[None, :]] * (1.0 - wx) + grid[y1[:, None], x1[None, :]] * wx
    return top * (1.0 - wy) + bot * wy


def _periodic_fbm(h: int, w: int, octaves: list[tuple[int, int, float]], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), dtype=np.float32)
    tot = 0.0
    for gy, gx, wt in octaves:
        out += _periodic_value_noise(h, w, gy, gx, rng) * wt
        tot += wt
    return out / max(tot, 1e-6)


def _height_to_opengl_normal(height: np.ndarray, strength: float) -> np.ndarray:
    """Periodic heightfield -> OpenGL +Y tangent-space normal RGB uint8 (mean_B healthy > 200)."""
    dh_du = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * (0.5 * strength)
    dh_dv = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) * (0.5 * strength)
    nx = -dh_du
    ny = -dh_dv
    nz = np.ones_like(height, dtype=np.float32)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    rgb = np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1)
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def _normal_stats(nrm_u8: np.ndarray) -> dict:
    a = nrm_u8.astype(np.float32)
    return {
        "mean_R": round(float(a[:, :, 0].mean()), 3),
        "mean_G": round(float(a[:, :, 1].mean()), 3),
        "mean_B": round(float(a[:, :, 2].mean()), 3),
        "std_R": round(float(a[:, :, 0].std()), 3),
        "std_G": round(float(a[:, :, 1].std()), 3),
        "std_B": round(float(a[:, :, 2].std()), 3),
    }


def _build_twill_set(
    prefix: str,
    res: int,
    tile_m: float,
    hex_lo: str,
    hex_hi: str,
    rough_lo: float,
    rough_hi: float,
    twill_cycles: float,
    rip_cells: int,
    nrm_strength: float,
    seed: int,
    vulcanized_grain: float = 0.0,
) -> dict:
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = xx / res
    v = yy / res

    c_lo = _hex_to_rgb01(hex_lo)
    c_hi = _hex_to_rgb01(hex_hi)

    # 2x2 diagonal tactical twill weave (zero Nyquist aliasing at 2K: >= 6 px/cycle)
    twill_a = 0.5 + 0.5 * np.cos(2.0 * math.pi * (u * twill_cycles + v * twill_cycles))
    twill_b = 0.5 + 0.5 * np.cos(2.0 * math.pi * (u * twill_cycles * 0.5 - v * twill_cycles * 0.5))
    twill_h = 0.72 * twill_a + 0.28 * twill_b

    # Subtle periodic reinforcement grid (faint CBRN coated-weave check)
    pu = (u * rip_cells) % 1.0
    pv = (v * rip_cells) % 1.0
    du = np.minimum(pu, 1.0 - pu)
    dv = np.minimum(pv, 1.0 - pv)
    rip_u = np.exp(-((du / 0.068) ** 2)).astype(np.float32)
    rip_v = np.exp(-((dv / 0.068) ** 2)).astype(np.float32)
    rip_h = np.maximum(rip_u, rip_v)

    # Multi-scale mottling & vulcanized surface scuff breakup
    mottle = _periodic_fbm(res, res, [(6, 6, 0.45), (14, 14, 0.30), (32, 32, 0.25)], seed=seed)
    scuff = _periodic_fbm(res, res, [(10, 5, 0.50), (24, 12, 0.30), (64, 32, 0.20)], seed=seed + 11)
    slub_u = _periodic_fbm(res, res, [(8, 96, 0.6), (16, 192, 0.4)], seed=seed + 23)
    slub_v = _periodic_fbm(res, res, [(96, 8, 0.6), (192, 16, 0.4)], seed=seed + 37)
    slub = 0.5 * (slub_u + slub_v)
    crease_a = _periodic_fbm(res, res, [(4, 4, 0.55), (8, 8, 0.30), (16, 16, 0.15)], seed=seed + 53)
    crease_b = _periodic_fbm(res, res, [(6, 3, 0.50), (12, 6, 0.30), (24, 12, 0.20)], seed=seed + 71)
    crease_ridge = 1.0 - np.abs(2.0 * crease_b - 1.0)
    cloth_undul = 0.54 * crease_a + 0.46 * (crease_ridge ** 1.30)

    # Blend low..high charcoal tones organically (matches worn dusty sheen in refs!)
    tone_t = np.clip(0.45 * mottle + 0.35 * scuff + 0.20 * cloth_undul, 0.0, 1.0)
    albedo = c_lo[None, None, :] * (1.0 - tone_t[:, :, None]) + c_hi[None, None, :] * tone_t[:, :, None]
    micro_mod = (0.94 + 0.07 * twill_h) * (0.98 + 0.025 * rip_h) * (0.95 + 0.09 * slub) * (0.94 + 0.11 * cloth_undul)
    albedo = np.clip(albedo * micro_mod[:, :, None], 0.04, 0.72)

    if vulcanized_grain > 0.0:
        grain = _periodic_fbm(res, res, [(128, 128, 0.55), (256, 256, 0.45)], seed=seed + 97)
        height = 0.24 * twill_h + 0.10 * rip_h + 0.18 * vulcanized_grain * grain + 0.48 * cloth_undul
        rgh_base = 0.50 * (rough_lo + rough_hi)
        rgh = rgh_base + (rough_hi - rough_lo) * (0.50 - 0.38 * scuff - 0.26 * twill_h - 0.14 * rip_h + 0.22 * (grain - 0.5))
    else:
        height = 0.36 * twill_h + 0.05 * rip_h + 0.12 * slub + 0.47 * cloth_undul
        rgh_base = 0.52 * (rough_lo + rough_hi)
        rgh = rgh_base + (rough_hi - rough_lo) * (0.48 - 0.36 * scuff - 0.10 * rip_h - 0.22 * twill_h + 0.22 * (0.5 - slub))

    rgh = np.clip(rgh, rough_lo, rough_hi)
    nrm_u8 = _height_to_opengl_normal(height, strength=nrm_strength)
    alb_u8 = np.clip(np.round(albedo * 255.0), 0, 255).astype(np.uint8)
    rgh_u8 = np.clip(np.round(rgh * 255.0), 0, 255).astype(np.uint8)

    _write_png_rgb_u8(OUT_DIR / f"{prefix}_albedo.png", alb_u8)
    _write_png_rgb_u8(OUT_DIR / f"{prefix}_normal.png", nrm_u8)
    _write_png_gray_u8(OUT_DIR / f"{prefix}_roughness.png", rgh_u8)

    return {
        "resolution": [res, res],
        "world_tile_m": tile_m,
        "albedo_mean_srgb": [round(float(alb_u8[:, :, c].mean()), 2) for c in range(3)],
        "roughness_range": [round(float(rgh.min()), 4), round(float(rgh.max()), 4)],
        "normal_stats": _normal_stats(nrm_u8),
    }


def build_yellow_trim(res: int = 1024) -> dict:
    """Weathered industrial yellow taped/rubberized piping (#B8923A / #9E7C2F), roughness [0.48, 0.62]."""
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = xx / res
    v = yy / res

    c_hi = _hex_to_rgb01(HEX_YELLOW_HI)
    c_lo = _hex_to_rgb01(HEX_YELLOW_LO)

    weave = 0.5 + 0.5 * np.cos(2.0 * math.pi * (u * 128.0 + v * 128.0))
    rib_v = 0.5 + 0.5 * np.cos(2.0 * math.pi * (v * 96.0))
    scuff = _periodic_fbm(res, res, [(6, 6, 0.45), (16, 16, 0.35), (48, 48, 0.20)], seed=2101)
    grime = _periodic_fbm(res, res, [(8, 24, 0.50), (24, 64, 0.30), (64, 128, 0.20)], seed=2203)

    t = np.clip(0.55 * scuff + 0.45 * grime, 0.0, 1.0)
    albedo = c_lo[None, None, :] * (1.0 - t[:, :, None]) + c_hi[None, None, :] * t[:, :, None]
    # Subtle dusty charcoal grime flecks matching weathered yellow field-worn piping in refs
    grime_mask = np.clip((grime - 0.64) * 2.2, 0.0, 0.36)
    dirt = np.array([0.19, 0.17, 0.14], dtype=np.float32)
    albedo = albedo * (1.0 - grime_mask[:, :, None]) + dirt[None, None, :] * grime_mask[:, :, None]
    albedo *= (0.94 + 0.08 * weave + 0.04 * rib_v)[:, :, None]
    albedo = np.clip(albedo, 0.08, 0.88)

    height = 0.36 * weave + 0.26 * rib_v + 0.38 * scuff
    nrm_u8 = _height_to_opengl_normal(height, strength=2.6)
    rgh = np.clip(0.55 + 0.08 * grime_mask - 0.06 * (scuff - 0.5) - 0.03 * weave, 0.48, 0.62)

    alb_u8 = np.clip(np.round(albedo * 255.0), 0, 255).astype(np.uint8)
    rgh_u8 = np.clip(np.round(rgh * 255.0), 0, 255).astype(np.uint8)
    _write_png_rgb_u8(OUT_DIR / "cbrn_yellow_trim_albedo.png", alb_u8)
    _write_png_rgb_u8(OUT_DIR / "cbrn_yellow_trim_normal.png", nrm_u8)
    _write_png_gray_u8(OUT_DIR / "cbrn_yellow_trim_roughness.png", rgh_u8)

    return {
        "resolution": [res, res],
        "world_tile_m": YELLOW_TILE_M,
        "albedo_mean_srgb": [round(float(alb_u8[:, :, c].mean()), 2) for c in range(3)],
        "roughness_range": [round(float(rgh.min()), 4), round(float(rgh.max()), 4)],
        "normal_stats": _normal_stats(nrm_u8),
    }


def build_zip_metal(res: int = 512) -> dict:
    """Brushed blackened gunmetal steel zipper teeth/pull hardware (#4A4E52), roughness [0.34, 0.44]."""
    base = _hex_to_rgb01(HEX_ZIP_METAL)
    brush_u = _periodic_fbm(res, res, [(6, 96, 0.65), (12, 192, 0.35)], seed=3101)
    wear = _periodic_fbm(res, res, [(8, 8, 0.55), (24, 24, 0.45)], seed=3203)
    albedo = np.clip(base[None, None, :] * (0.86 + 0.22 * wear + 0.12 * brush_u)[:, :, None], 0.08, 0.68)
    height = 0.62 * brush_u + 0.38 * wear
    nrm_u8 = _height_to_opengl_normal(height, strength=1.8)
    rgh = np.clip(0.39 - 0.06 * wear + 0.04 * (brush_u - 0.5), 0.34, 0.44)

    alb_u8 = np.clip(np.round(albedo * 255.0), 0, 255).astype(np.uint8)
    rgh_u8 = np.clip(np.round(rgh * 255.0), 0, 255).astype(np.uint8)
    _write_png_rgb_u8(OUT_DIR / "cbrn_zip_metal_albedo.png", alb_u8)
    _write_png_rgb_u8(OUT_DIR / "cbrn_zip_metal_normal.png", nrm_u8)
    _write_png_gray_u8(OUT_DIR / "cbrn_zip_metal_roughness.png", rgh_u8)

    return {
        "resolution": [res, res],
        "albedo_mean_srgb": [round(float(alb_u8[:, :, c].mean()), 2) for c in range(3)],
        "roughness_range": [round(float(rgh.min()), 4), round(float(rgh.max()), 4)],
        "normal_stats": _normal_stats(nrm_u8),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = {
        "part": "02_cbrn_suit_jacket_pants",
        "cbrn_jacket_twill": _build_twill_set(
            "cbrn_jacket_twill", res=2048, tile_m=JACKET_TILE_M,
            hex_lo=HEX_JACKET_LO, hex_hi=HEX_JACKET_HI,
            rough_lo=0.52, rough_hi=0.62,
            twill_cycles=256.0, rip_cells=80, nrm_strength=3.0,
            seed=1101, vulcanized_grain=1.0,
        ),
        "cbrn_pants_twill": _build_twill_set(
            "cbrn_pants_twill", res=2048, tile_m=PANTS_TILE_M,
            hex_lo=HEX_PANTS_LO, hex_hi=HEX_PANTS_HI,
            rough_lo=0.58, rough_hi=0.72,
            twill_cycles=224.0, rip_cells=64, nrm_strength=3.4,
            seed=1409, vulcanized_grain=0.0,
        ),
        "cbrn_yellow_trim": build_yellow_trim(1024),
        "cbrn_trim_dark": _build_twill_set(
            "cbrn_trim_dark", res=1024, tile_m=TRIM_TILE_M,
            hex_lo="#1D2021", hex_hi=HEX_TRIM_DARK,
            rough_lo=0.62, rough_hi=0.76,
            twill_cycles=128.0, rip_cells=40, nrm_strength=3.2,
            seed=1707, vulcanized_grain=0.0,
        ),
        "cbrn_zip_metal": build_zip_metal(512),
    }
    stats_path = PART_DIR / "_texture_generation_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
