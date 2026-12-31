"""Generate seamless procedural PBR textures for Dr. Clara 'Catalyst' Reyes tactical pants.

Runs with Blender's bundled Python (numpy 2.x, pure stdlib PNG writer — zero lock needed):
  /home/antigravity/tools/blender5/5.3/python/bin/python3.13 generate_textures.py

All normal maps follow OpenGL (+Y up, green UP, blue Z-out, mean B > 220).
All roughness maps stay strictly >= 0.34 (>= 0.045 hard law).
Ripstop tile represents 0.18 m x 0.18 m world cloth with 48x48 cells -> 3.75 mm authentic
micro-ripstop grid tiled natively on UV0 (never baked into unique 2K UV -> zero Nyquist moire).
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "textures"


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
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, level=6)) + _chunk(b"IEND", b"")
    path.write_bytes(png)


def _hex(s: str) -> np.ndarray:
    h = s.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def _tile_noise(h: int, w: int, freq_x: int, freq_y: int, seed: int) -> np.ndarray:
    """Periodic smoothstep value noise in [0,1] (100% seamless wrap)."""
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


def _height_to_opengl_normal(height: np.ndarray, strength: float = 3.0) -> np.ndarray:
    """Convert seamless height [0,1] (row 0 = top) to OpenGL +Y tangent-space normal [0,1]."""
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    dy_gl = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) * 0.5 * strength
    nx = -dx
    ny = -dy_gl
    nz = np.ones_like(height)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5], axis=-1)
    return np.clip(rgb, 0.0, 1.0)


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
    """Authentic Crye-style 50/50 NyCo micro-ripstop: 48x48 cells per 0.18 m tile = 3.75 mm grid."""
    n = 1024
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)

    cells = 48.0
    wob_x = (_fbm(n, n, 6, 3, seed + 11) - 0.5) * 0.004
    wob_y = (_fbm(n, n, 6, 3, seed + 19) - 0.5) * 0.004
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
    valley = np.maximum(
        np.exp(-(((d_x - 0.072) / 0.032) ** 2)),
        np.exp(-(((d_y - 0.072) / 0.032) ** 2)),
    ) * (1.0 - grid)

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
        0.26 * weave + 0.46 * grid - 0.14 * valley + 0.14 * slub + 0.12 * dust_n + 0.08 * micro_grit,
        0.0,
        1.0,
    )
    normal = _height_to_opengl_normal(height, strength=normal_strength)

    base = _hex(base_hex)
    hi = _hex(hi_hex)
    lo = _hex(lo_hex)
    dust = _hex(dust_hex)

    t_wash = np.clip(0.32 * macro + 0.38 * wash + 0.30 * mid_mottle, 0.0, 1.0)
    t_wash = np.clip((t_wash - 0.5) * 1.48 + 0.5, 0.0, 1.0)
    albedo = lo[None, None, :] * (1.0 - t_wash[:, :, None]) + hi[None, None, :] * t_wash[:, :, None]
    albedo = albedo * 0.65 + base[None, None, :] * 0.35

    albedo *= 1.0 + rib_bright * grid[:, :, None] - 0.038 * valley[:, :, None]
    albedo += (weave[:, :, None] - 0.5) * 0.014 + (slub[:, :, None] - 0.5) * 0.018

    scuff_field = np.clip((0.55 * dust_n + 0.45 * mid_mottle - 0.46) * 2.25, 0.0, 1.0)
    dust_speck = np.clip((micro_grit - 0.60) * 1.9, 0.0, 1.0)
    dust_mask = np.clip((scuff_field * (0.72 + 0.55 * dust_speck)) * dust_strength, 0.0, 0.56)
    streak = _tile_noise(n, n, 24, 6, seed + 443)
    streak_mask = np.clip((streak - 0.60) * 1.5, 0.0, 1.0) * dust_strength * 0.34
    total_dust = np.clip(dust_mask + streak_mask, 0.0, 0.60)
    albedo = albedo * (1.0 - total_dust[:, :, None]) + dust[None, None, :] * total_dust[:, :, None]
    albedo = np.clip(albedo, 0.0, 1.0)

    # Strictly matte NyCo fabric roughness [0.78..0.95]
    rough = np.clip(
        rough_base + (wash - 0.5) * 0.10 - 0.042 * grid + 0.070 * total_dust + (slub - 0.5) * 0.05 + (micro_grit - 0.5) * 0.03,
        0.78,
        0.95,
    )

    _write_png_rgb(OUT_DIR / f"{prefix}_albedo.png", albedo)
    _write_png_rgb(OUT_DIR / f"{prefix}_normal.png", normal)
    _write_png_rgb(OUT_DIR / f"{prefix}_roughness.png", rough)
    return _stats(prefix, albedo, normal, rough)


def _build_webbing_strap() -> dict:
    """512x512 heavy dark olive-charcoal MIL-SPEC herringbone nylon webbing for right thigh straps."""
    n = 512
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)

    # Transverse warp ribs along X (cross-wise ridges when strap runs along U) + herringbone diagonal chevrons
    rib_u = 0.5 + 0.5 * np.sin((xx / n) * 2.0 * math.pi * 64.0)
    # 4-band subtle herringbone twill across strap width (V)
    band_v = np.floor((yy / n) * 8.0) % 2.0
    sign_v = np.where(band_v < 0.5, 1.0, -1.0)
    twill = 0.5 + 0.5 * np.sin((xx / n) * 2.0 * math.pi * 32.0 + sign_v * (yy / n) * 2.0 * math.pi * 48.0)
    fine = _tile_noise(n, n, 128, 128, seed=611)
    wear = _fbm(n, n, 6, 4, seed=641)
    scuff = _fbm(n, n, 12, 3, seed=661)

    height = np.clip(0.46 * rib_u + 0.34 * twill + 0.12 * fine + 0.08 * wear, 0.0, 1.0)
    normal = _height_to_opengl_normal(height, strength=4.2)

    lo = _hex("#161713")
    base = _hex("#25251F")
    hi = _hex("#36352D")
    dust = _hex("#483D30")

    t = np.clip(0.45 * height + 0.35 * wear + 0.20 * scuff, 0.0, 1.0)
    albedo = lo[None, None, :] * (1.0 - t[:, :, None]) + hi[None, None, :] * t[:, :, None]
    albedo = albedo * 0.62 + base[None, None, :] * 0.38
    dmask = np.clip((scuff - 0.60) * 0.90, 0.0, 0.16)
    albedo = np.clip(albedo * (1.0 - dmask[:, :, None]) + dust[None, None, :] * dmask[:, :, None], 0.0, 1.0)
    rough = np.clip(0.79 + (wear - 0.5) * 0.12 - 0.05 * rib_u + 0.06 * dmask, 0.68, 0.93)

    _write_png_rgb(OUT_DIR / "webbing_strap_olive_albedo.png", albedo)
    _write_png_rgb(OUT_DIR / "webbing_strap_olive_normal.png", normal)
    _write_png_rgb(OUT_DIR / "webbing_strap_olive_roughness.png", rough)
    return _stats("webbing_strap_olive", albedo, normal, rough)


def _build_fastex_polymer() -> dict:
    """512x512 matte glass-filled nylon Fastex side-release buckle polymer (subtle micro-pebble grain)."""
    n = 512
    pebble = _tile_noise(n, n, 192, 192, seed=911)
    fine = _tile_noise(n, n, 96, 96, seed=929)
    scuff = _fbm(n, n, 8, 4, seed=947)
    streak = _tile_noise(n, n, 48, 8, seed=971)

    height = np.clip(0.46 * pebble + 0.28 * fine + 0.16 * scuff + 0.10 * streak, 0.0, 1.0)
    normal = _height_to_opengl_normal(height, strength=2.6)

    lo = _hex("#121311")
    hi = _hex("#272925")
    dust = _hex("#3E362B")
    t = np.clip(0.55 * scuff + 0.25 * streak + 0.20 * pebble, 0.0, 1.0)
    albedo = lo[None, None, :] * (1.0 - t[:, :, None]) + hi[None, None, :] * t[:, :, None]
    dmask = np.clip((scuff - 0.66) * 0.95, 0.0, 0.15)
    albedo = np.clip(albedo * (1.0 - dmask[:, :, None]) + dust[None, None, :] * dmask[:, :, None], 0.0, 1.0)
    rough = np.clip(0.46 + (pebble - 0.5) * 0.12 + 0.12 * dmask - 0.05 * streak, 0.36, 0.66)

    _write_png_rgb(OUT_DIR / "fastex_buckle_black_albedo.png", albedo)
    _write_png_rgb(OUT_DIR / "fastex_buckle_black_normal.png", normal)
    _write_png_rgb(OUT_DIR / "fastex_buckle_black_roughness.png", rough)
    return _stats("fastex_buckle_black", albedo, normal, rough)


def _build_stitch_thread() -> dict:
    """512x512 seamless twisted 3-ply core-spun olive-charcoal tactical thread texture."""
    n = 512
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    phase = (yy / n) * 2.0 * math.pi * 24.0 + (xx / n) * 2.0 * math.pi * 3.0
    twist = 0.5 + 0.5 * np.sin(phase)
    fibers = _tile_noise(n, n, 64, 128, seed=701)
    wear = _fbm(n, n, 6, 3, seed=733)
    h = np.clip(0.66 * twist + 0.24 * fibers + 0.10 * wear, 0.0, 1.0)
    normal = _height_to_opengl_normal(h, strength=4.2)

    lo = _hex("#23241F")
    hi = _hex("#545348")
    albedo = np.clip(lo[None, None, :] * (1.0 - h[:, :, None]) + hi[None, None, :] * h[:, :, None], 0.0, 1.0)
    rough = np.clip(0.84 + (wear - 0.5) * 0.10 - 0.05 * twist, 0.78, 0.92)

    _write_png_rgb(OUT_DIR / "stitch_thread_albedo.png", albedo)
    _write_png_rgb(OUT_DIR / "stitch_thread_normal.png", normal)
    _write_png_rgb(OUT_DIR / "stitch_thread_roughness.png", rough)
    return _stats("stitch_thread", albedo, normal, rough)


def _build_hardware() -> dict:
    """512x512 matte blackened brass/anodized snap & tri-glide hardware."""
    n = 512
    brush = _tile_noise(n, n, 12, 160, seed=811)
    micro = _fbm(n, n, 16, 4, seed=829)
    wear = _fbm(n, n, 6, 4, seed=853)
    h = np.clip(0.45 * brush + 0.35 * micro + 0.20 * wear, 0.0, 1.0)
    normal = _height_to_opengl_normal(h, strength=2.6)

    lo = _hex("#1C1D1A")
    hi = _hex("#43443D")
    t = np.clip(0.55 * wear + 0.45 * brush, 0.0, 1.0)
    albedo = np.clip(lo[None, None, :] * (1.0 - t[:, :, None]) + hi[None, None, :] * t[:, :, None], 0.0, 1.0)
    rough = np.clip(0.42 + (micro - 0.5) * 0.14 - 0.08 * wear, 0.34, 0.56)

    _write_png_rgb(OUT_DIR / "pants_hardware_albedo.png", albedo)
    _write_png_rgb(OUT_DIR / "pants_hardware_normal.png", normal)
    _write_png_rgb(OUT_DIR / "pants_hardware_roughness.png", rough)
    return _stats("pants_hardware", albedo, normal, rough)


def _stats(name: str, albedo: np.ndarray, normal: np.ndarray, rough: np.ndarray) -> dict:
    n_u8 = np.clip(np.round(normal * 255.0), 0, 255)
    r_u8 = np.clip(np.round(rough * 255.0), 0, 255)
    a_u8 = np.clip(np.round(albedo * 255.0), 0, 255)
    res = {
        "name": name,
        "albedo_mean_rgb": [round(float(a_u8[:, :, c].mean()), 2) for c in range(3)],
        "albedo_std": round(float(a_u8.std()), 2),
        "normal_mean_rgb": [round(float(n_u8[:, :, c].mean()), 2) for c in range(3)],
        "normal_std_rgb": [round(float(n_u8[:, :, c].std()), 2) for c in range(3)],
        "roughness_range": [round(float(rough.min()), 4), round(float(rough.max()), 4)],
        "roughness_mean": round(float(rough.mean()), 4),
        "roughness_std_u8": round(float(r_u8.std()), 2),
        "opengl_plus_y_ok": bool(n_u8[:, :, 2].mean() > 210.0 and n_u8[:, :, 0].std() > 1.5),
    }
    print(
        f"[tex] {name}: albedo_mean={res['albedo_mean_rgb']} std={res['albedo_std']} | "
        f"norm_mean={res['normal_mean_rgb']} std={res['normal_std_rgb']} | "
        f"rough={res['roughness_range']} mean={res['roughness_mean']}"
    )
    return res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "world_tile_m": 0.18,
        "ripstop_cells_per_tile": 48,
        "ripstop_cell_size_mm": 3.75,
        "sets": [],
    }
    # Primary weathered dark olive-charcoal 3.75mm micro-ripstop (blueprint #33332F)
    report["sets"].append(
        _build_ripstop_set(
            prefix="ripstop_pants",
            base_hex="#2E2F2A",
            hi_hex="#46463D",
            lo_hex="#181916",
            dust_hex="#524637",
            rough_base=0.86,
            dust_strength=0.22,
            rib_bright=0.052,
            normal_strength=4.4,
            seed=202,
        )
    )
    # Slightly darker reinforced olive-charcoal seat / waistband / belt loops / outseams (subtle tonal shift, NOT dark sticker!)
    report["sets"].append(
        _build_ripstop_set(
            prefix="ripstop_reinforced",
            base_hex="#282925",
            hi_hex="#3C3D36",
            lo_hex="#161714",
            dust_hex="#4B4032",
            rough_base=0.87,
            dust_strength=0.20,
            rib_bright=0.048,
            normal_strength=4.3,
            seed=505,
        )
    )
    report["sets"].append(_build_webbing_strap())
    report["sets"].append(_build_fastex_polymer())
    report["sets"].append(_build_stitch_thread())
    report["sets"].append(_build_hardware())

    qa_path = Path(__file__).resolve().parent / "_self_qa_textures.json"
    qa_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[tex] wrote QA report -> {qa_path}")


if __name__ == "__main__":
    main()
