"""Generate seamless tileable PBR texture sets for #03 Leo 'Ghost' Volkov (1.82 m)
Tactical Duty Belt & Dark Charcoal-Slate 3.75 mm Micro-Ripstop Cargo Pants.

Runs with Blender's bundled Python 3.13 (numpy 2.x, pure stdlib PNG writer — zero lock needed):
  /home/antigravity/tools/blender5/5.3/python/bin/python3.13 \
      assets_src/leo_volkov_aaa/parts/05_tactical_belt_cargo_pants/generate_textures.py

Texture sets written to textures/:
  1. ripstop_pants_{albedo,normal,roughness}.png (1024x1024, 0.180 m world tile):
     48x48 cells / 0.180 m = exact 3.75 mm Crye-style 50/50 NyCo dark charcoal-slate micro-ripstop
     (#2D2D2C target), roughness strictly in [0.68, 0.89] (spec [0.66-0.90]), OpenGL +Y normal.
     Designed strictly for native tiled UV0 + FLOAT_COLOR `pants_wear` (ZERO Nyquist zebra moire!).
  2. ripstop_reinforced_{albedo,normal,roughness}.png (1024x1024, 0.180 m world tile):
     Slightly denser tonal dark charcoal-slate ripstop (#272726) for waistband, belt loops, welts & seams.
  3. belt_webbing_{albedo,normal,roughness}.png (512x512, 0.120 m world tile):
     45 mm heavy dark olive-charcoal MIL-SPEC nylon herringbone webbing (#2B2B28 target).
  4. belt_buckle_black_{albedo,normal,roughness}.png (512x512):
     Matte-black anodized/polymer tactical quick-release buckle (#161616 target), bead-blast micro-grain.
  5. stitch_thread_{albedo,normal,roughness}.png (512x512):
     Twisted 3-ply heavy bonded tactical charcoal-slate stitching thread.

Hard invariants:
  - OpenGL +Y tangent-space normal maps (mean_B > 210, mean_R/G ~ 128, rich real relief stddev).
  - Roughness >= 0.045 everywhere (pants ripstop strictly within [0.66, 0.90]).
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

WORLD_TILE_M = 0.180
RIPSTOP_CELLS = 48  # 0.180 m / 48 = 3.75 mm exact micro-ripstop pitch


def _write_png_rgb(path: Path, arr: np.ndarray) -> None:
    """Write HxWx3 or HxW float32 array in [0,1] (row 0 = top) to 8-bit PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if arr.ndim == 2:
        data = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        h, w = data.shape
        color_type = 0
        raw = b"".join(b"\x00" + data[y].tobytes() for y in range(h))
    else:
        data = np.clip(np.round(arr[:, :, :3] * 255.0), 0, 255).astype(np.uint8)
        h, w, _ = data.shape
        color_type = 2
        raw = b"".join(b"\x00" + data[y].tobytes() for y in range(h))

    def _chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, level=6))
        + _chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def _hex(s: str) -> np.ndarray:
    h = s.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def _tile_noise(h: int, w: int, freq_x: int, freq_y: int, seed: int) -> np.ndarray:
    """100% seamless periodic smoothstep value noise in [0,1]."""
    rng = np.random.default_rng(seed)
    grid = rng.random((freq_y, freq_x), dtype=np.float32)
    yy = np.linspace(0.0, freq_y, h, endpoint=False, dtype=np.float32)
    xx = np.linspace(0.0, freq_x, w, endpoint=False, dtype=np.float32)
    y0 = np.floor(yy).astype(np.int32) % freq_y
    x0 = np.floor(xx).astype(np.int32) % freq_x
    y1 = (y0 + 1) % freq_y
    x1 = (x0 + 1) % freq_x
    fy = yy - np.floor(yy)
    fx = xx - np.floor(xx)
    sy = fy * fy * (3.0 - 2.0 * fy)
    sx = fx * fx * (3.0 - 2.0 * fx)
    g00 = grid[y0[:, None], x0[None, :]]
    g10 = grid[y0[:, None], x1[None, :]]
    g01 = grid[y1[:, None], x0[None, :]]
    g11 = grid[y1[:, None], x1[None, :]]
    top = g00 + (g10 - g00) * sx[None, :]
    bot = g01 + (g11 - g01) * sx[None, :]
    return top + (bot - top) * sy[:, None]


def _fbm(h: int, w: int, base_f: int, octaves: int, seed: int) -> np.ndarray:
    out = np.zeros((h, w), dtype=np.float32)
    amp = 0.5
    tot = 0.0
    f = base_f
    for i in range(octaves):
        fx = min(w // 2, f)
        fy = min(h // 2, f)
        out += amp * _tile_noise(h, w, fx, fy, seed + i * 37)
        tot += amp
        amp *= 0.5
        f *= 2
    return out / max(1e-6, tot)


def _height_to_opengl_normal(height: np.ndarray, strength: float = 3.2) -> np.ndarray:
    """Convert seamless height [0,1] (row 0 = top) to OpenGL +Y tangent-space normal [0,1]."""
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    dy_gl = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) * 0.5 * strength
    nx = -dx
    ny = -dy_gl
    nz = np.ones_like(height, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack(
        [nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5],
        axis=-1,
    )
    return np.clip(rgb, 0.0, 1.0)


def _stats(name: str, albedo: np.ndarray, normal: np.ndarray, rough: np.ndarray) -> dict:
    a_u8 = np.clip(np.round(albedo * 255.0), 0, 255)
    n_u8 = np.clip(np.round(normal * 255.0), 0, 255)
    r_u8 = np.clip(np.round(rough * 255.0), 0, 255)
    res = {
        "name": name,
        "albedo_mean_rgb": [round(float(a_u8[:, :, c].mean()), 2) for c in range(3)],
        "albedo_std": round(float(a_u8.std()), 2),
        "normal_mean_rgb": [round(float(n_u8[:, :, c].mean()), 2) for c in range(3)],
        "normal_std_rgb": [round(float(n_u8[:, :, c].std()), 2) for c in range(3)],
        "roughness_range": [round(float(rough.min()), 4), round(float(rough.max()), 4)],
        "roughness_mean": round(float(rough.mean()), 4),
        "roughness_std_u8": round(float(r_u8.std()), 2),
        "opengl_plus_y_ok": bool(
            n_u8[:, :, 2].mean() > 205.0
            and 95.0 <= n_u8[:, :, 0].mean() <= 165.0
            and 95.0 <= n_u8[:, :, 1].mean() <= 165.0
            and n_u8[:, :, 0].std() > 2.5
        ),
    }
    print(
        f"[tex] {name}: albedo_mean={res['albedo_mean_rgb']} std={res['albedo_std']} | "
        f"norm_mean={res['normal_mean_rgb']} std={res['normal_std_rgb']} | "
        f"rough={res['roughness_range']} mean={res['roughness_mean']}"
    )
    return res


def _build_ripstop_set(
    prefix: str,
    base_hex: str,
    hi_hex: str,
    lo_hex: str,
    dust_hex: str,
    rough_base: float,
    dust_strength: float,
    rib_bright: float,
    normal_strength: float,
    seed: int,
) -> dict:
    """1024x1024 dark charcoal-slate 50/50 NyCo micro-ripstop: 48x48 cells / 0.180 m = 3.75 mm."""
    n = 1024
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)

    cells = float(RIPSTOP_CELLS)
    wob_x = (_fbm(n, n, 6, 3, seed + 11) - 0.5) * 0.0038
    wob_y = (_fbm(n, n, 6, 3, seed + 19) - 0.5) * 0.0038
    u = ((xx / n + wob_x) * cells) % 1.0
    v = ((yy / n + wob_y) * cells) % 1.0
    cell_i = np.floor((xx / n + wob_x) * cells)
    cell_j = np.floor((yy / n + wob_y) * cells)

    d_x = np.minimum(u, 1.0 - u)
    d_y = np.minimum(v, 1.0 - v)
    rib_x = np.exp(-((d_x / 0.048) ** 2))
    rib_y = np.exp(-((d_y / 0.048) ** 2))
    checker = (cell_i + cell_j) % 2.0
    cross_x = rib_x * (0.86 + 0.22 * checker)
    cross_y = rib_y * (0.86 + 0.22 * (1.0 - checker))
    grid = np.maximum(cross_x, cross_y)
    valley = (
        np.maximum(
            np.exp(-(((d_x - 0.072) / 0.032) ** 2)),
            np.exp(-(((d_y - 0.072) / 0.032) ** 2)),
        )
        * (1.0 - grid)
    )

    micro_f = 288.0
    m_x = 0.5 + 0.5 * np.sin((xx / n) * 2.0 * math.pi * micro_f)
    m_y = 0.5 + 0.5 * np.sin((yy / n) * 2.0 * math.pi * micro_f)
    parity = (np.floor(xx * (micro_f / n)) + np.floor(yy * (micro_f / n))) % 2.0
    weave = np.where(parity < 0.5, m_x * 0.78 + 0.22 * m_y, m_y * 0.78 + 0.22 * m_x)

    macro = _fbm(n, n, 2, 4, seed + 61)
    wash = _fbm(n, n, 4, 5, seed + 101)
    mid_mottle = _fbm(n, n, 7, 4, seed + 157)
    dust_n = _fbm(n, n, 12, 4, seed + 207)
    micro_grit = _tile_noise(n, n, 256, 256, seed + 271)
    slub_x = _tile_noise(n, n, 16, 192, seed + 313)
    slub_y = _tile_noise(n, n, 192, 16, seed + 409)
    slub = 0.5 * (slub_x + slub_y)

    height = np.clip(
        0.26 * weave + 0.48 * grid - 0.14 * valley + 0.13 * slub + 0.11 * dust_n + 0.08 * micro_grit,
        0.0,
        1.0,
    )
    normal = _height_to_opengl_normal(height, strength=normal_strength)

    base = _hex(base_hex)
    hi = _hex(hi_hex)
    lo = _hex(lo_hex)
    dust = _hex(dust_hex)

    t_wash = np.clip(0.32 * macro + 0.38 * wash + 0.30 * mid_mottle, 0.0, 1.0)
    t_wash = np.clip((t_wash - 0.5) * 1.45 + 0.5, 0.0, 1.0)
    albedo = lo[None, None, :] * (1.0 - t_wash[:, :, None]) + hi[None, None, :] * t_wash[:, :, None]
    albedo = albedo * 0.62 + base[None, None, :] * 0.38

    albedo *= 1.0 + rib_bright * grid[:, :, None] - 0.036 * valley[:, :, None]
    albedo += (weave[:, :, None] - 0.5) * 0.013 + (slub[:, :, None] - 0.5) * 0.016

    scuff_field = np.clip((0.55 * dust_n + 0.45 * mid_mottle - 0.48) * 2.15, 0.0, 1.0)
    dust_speck = np.clip((micro_grit - 0.62) * 1.85, 0.0, 1.0)
    dust_mask = np.clip((scuff_field * (0.72 + 0.52 * dust_speck)) * dust_strength, 0.0, 0.48)
    streak = _tile_noise(n, n, 24, 6, seed + 443)
    streak_mask = np.clip((streak - 0.62) * 1.45, 0.0, 1.0) * dust_strength * 0.30
    total_dust = np.clip(dust_mask + streak_mask, 0.0, 0.52)
    albedo = albedo * (1.0 - total_dust[:, :, None]) + dust[None, None, :] * total_dust[:, :, None]
    albedo = np.clip(albedo, 0.0, 1.0)

    # Strictly within spec [0.66..0.90] matte weathered NyCo ripstop roughness
    rough = np.clip(
        rough_base
        + (wash - 0.5) * 0.11
        - 0.055 * grid
        + 0.068 * total_dust
        + (slub - 0.5) * 0.045
        + (micro_grit - 0.5) * 0.030,
        0.68,
        0.89,
    )

    _write_png_rgb(OUT_DIR / f"{prefix}_albedo.png", albedo)
    _write_png_rgb(OUT_DIR / f"{prefix}_normal.png", normal)
    _write_png_rgb(OUT_DIR / f"{prefix}_roughness.png", rough)
    return _stats(prefix, albedo, normal, rough)


def _build_belt_webbing() -> dict:
    """512x512 heavy 45 mm dark olive-charcoal MIL-SPEC nylon herringbone belt webbing (#2B2B28)."""
    n = 512
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    u = xx / n  # along belt length
    v = yy / n  # across belt height (45 mm)

    # Tight crosswise nylon warp cords along U + 6-chevron herringbone twill across belt width V
    rib_u = 0.5 + 0.5 * np.sin(u * 2.0 * math.pi * 72.0)
    band_v = np.floor(v * 6.0) % 2.0
    sign_v = np.where(band_v < 0.5, 1.0, -1.0)
    chevron = 0.5 + 0.5 * np.sin(u * 2.0 * math.pi * 36.0 + sign_v * v * 2.0 * math.pi * 42.0)
    # Subtle woven selvage border cord along top & bottom edges of the 45 mm belt
    edge_d = np.minimum(v, 1.0 - v)
    selvage = np.exp(-(((edge_d - 0.055) / 0.022) ** 2))

    fine = _tile_noise(n, n, 128, 128, seed=611)
    wear = _fbm(n, n, 6, 4, seed=641)
    scuff = _fbm(n, n, 12, 3, seed=661)

    height = np.clip(0.42 * rib_u + 0.34 * chevron + 0.14 * selvage + 0.06 * fine + 0.04 * wear, 0.0, 1.0)
    normal = _height_to_opengl_normal(height, strength=4.3)

    # Calibrated to blueprint belt_webbing_dark_olive #2B2B28
    lo = _hex("#1C1D1A")
    base = _hex("#2B2B28")
    hi = _hex("#3B3C37")
    dust = _hex("#48463D")

    t = np.clip(0.46 * height + 0.34 * wear + 0.20 * scuff, 0.0, 1.0)
    albedo = lo[None, None, :] * (1.0 - t[:, :, None]) + hi[None, None, :] * t[:, :, None]
    albedo = albedo * 0.62 + base[None, None, :] * 0.38
    albedo *= 1.0 + 0.06 * selvage[:, :, None]
    dmask = np.clip((scuff - 0.62) * 0.85, 0.0, 0.14)
    albedo = np.clip(albedo * (1.0 - dmask[:, :, None]) + dust[None, None, :] * dmask[:, :, None], 0.0, 1.0)
    rough = np.clip(0.81 + (wear - 0.5) * 0.10 - 0.05 * rib_u + 0.05 * dmask, 0.70, 0.89)

    _write_png_rgb(OUT_DIR / "belt_webbing_albedo.png", albedo)
    _write_png_rgb(OUT_DIR / "belt_webbing_normal.png", normal)
    _write_png_rgb(OUT_DIR / "belt_webbing_roughness.png", rough)
    return _stats("belt_webbing", albedo, normal, rough)


def _build_buckle_black() -> dict:
    """512x512 matte-black anodized/polymer tactical quick-release buckle (#161616)."""
    n = 512
    pebble = _tile_noise(n, n, 192, 192, seed=911)
    fine = _tile_noise(n, n, 96, 96, seed=929)
    brush = _tile_noise(n, n, 16, 160, seed=937)
    scuff = _fbm(n, n, 8, 4, seed=947)

    height = np.clip(0.42 * pebble + 0.24 * fine + 0.20 * brush + 0.14 * scuff, 0.0, 1.0)
    normal = _height_to_opengl_normal(height, strength=2.6)

    # Calibrated to blueprint belt_buckle_matte_black #161616
    lo = _hex("#101110")
    base = _hex("#181918")
    hi = _hex("#272827")
    edge_wear = _hex("#353634")

    t = np.clip(0.50 * scuff + 0.25 * brush + 0.25 * pebble, 0.0, 1.0)
    albedo = lo[None, None, :] * (1.0 - t[:, :, None]) + hi[None, None, :] * t[:, :, None]
    albedo = albedo * 0.65 + base[None, None, :] * 0.35
    wmask = np.clip((scuff - 0.68) * 1.10, 0.0, 0.18)
    albedo = np.clip(albedo * (1.0 - wmask[:, :, None]) + edge_wear[None, None, :] * wmask[:, :, None], 0.0, 1.0)
    rough = np.clip(0.40 + (pebble - 0.5) * 0.10 + 0.08 * wmask - 0.05 * brush, 0.32, 0.56)

    _write_png_rgb(OUT_DIR / "belt_buckle_black_albedo.png", albedo)
    _write_png_rgb(OUT_DIR / "belt_buckle_black_normal.png", normal)
    _write_png_rgb(OUT_DIR / "belt_buckle_black_roughness.png", rough)
    return _stats("belt_buckle_black", albedo, normal, rough)


def _build_stitch_thread() -> dict:
    """512x512 seamless twisted 3-ply heavy bonded charcoal-slate tactical thread."""
    n = 512
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    phase = (yy / n) * 2.0 * math.pi * 24.0 + (xx / n) * 2.0 * math.pi * 3.0
    twist = 0.5 + 0.5 * np.sin(phase)
    fibers = _tile_noise(n, n, 64, 128, seed=701)
    wear = _fbm(n, n, 6, 3, seed=733)
    h = np.clip(0.66 * twist + 0.24 * fibers + 0.10 * wear, 0.0, 1.0)
    normal = _height_to_opengl_normal(h, strength=4.2)

    lo = _hex("#232423")
    hi = _hex("#4A4B47")
    albedo = np.clip(lo[None, None, :] * (1.0 - h[:, :, None]) + hi[None, None, :] * h[:, :, None], 0.0, 1.0)
    rough = np.clip(0.83 + (wear - 0.5) * 0.09 - 0.04 * twist, 0.74, 0.89)

    _write_png_rgb(OUT_DIR / "stitch_thread_albedo.png", albedo)
    _write_png_rgb(OUT_DIR / "stitch_thread_normal.png", normal)
    _write_png_rgb(OUT_DIR / "stitch_thread_roughness.png", rough)
    return _stats("stitch_thread", albedo, normal, rough)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "world_tile_m": WORLD_TILE_M,
        "ripstop_cells_per_tile": RIPSTOP_CELLS,
        "ripstop_cell_size_mm": round(WORLD_TILE_M * 1000.0 / RIPSTOP_CELLS, 2),
        "sets": [],
    }
    # Primary Leo dark charcoal-slate weathered 3.75 mm micro-ripstop (blueprint #2D2D2C + knee dust #31322E)
    report["sets"].append(
        _build_ripstop_set(
            prefix="ripstop_pants",
            base_hex="#2D2D2C",
            hi_hex="#3F403D",
            lo_hex="#1C1D1C",
            dust_hex="#46463F",
            rough_base=0.81,
            dust_strength=0.18,
            rib_bright=0.056,
            normal_strength=4.5,
            seed=303,
        )
    )
    # Tonal dark charcoal-slate reinforced ripstop for waistband, belt loops, welts & flat-felled seams
    report["sets"].append(
        _build_ripstop_set(
            prefix="ripstop_reinforced",
            base_hex="#262726",
            hi_hex="#363735",
            lo_hex="#181918",
            dust_hex="#3E3F39",
            rough_base=0.82,
            dust_strength=0.15,
            rib_bright=0.050,
            normal_strength=4.3,
            seed=509,
        )
    )
    report["sets"].append(_build_belt_webbing())
    report["sets"].append(_build_buckle_black())
    report["sets"].append(_build_stitch_thread())

    stats_path = PART_DIR / "_texture_generation_stats.json"
    stats_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[tex] Wrote texture stats -> {stats_path}")


if __name__ == "__main__":
    main()
