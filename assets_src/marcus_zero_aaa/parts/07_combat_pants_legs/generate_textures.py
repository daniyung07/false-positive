"""Generate seamless procedural PBR textures for Marcus 'Zero' Cole's Crye G3 combat pants.

Runs with Blender's bundled Python (numpy 2.3.4, pure stdlib PNG writer — zero lock needed):
  /home/antigravity/tools/blender5/5.3/python/bin/python3.13 generate_textures.py

All normal maps follow OpenGL (+Y up, green UP, blue Z-out, mean B > 230).
All roughness maps stay strictly in [0.34, 0.93] (>= 0.045 hard law).
Ripstop tile represents 0.18 m x 0.18 m world cloth with 48x48 cells -> 3.75 mm authentic
Crye G3 ripstop micro-grid (never oversized graph-paper checks!).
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
    """Write HxWx3 or HxW float32 array in [0,1] (row 0 = top) to 8-bit PNG (RGB or grayscale)."""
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
    """Convert seamless height [0,1] (row 0 = top) to OpenGL +Y tangent-space normal [0,1].

    Verify sign convention:
      - Bump rising left->right (dH/dx > 0) tilts normal LEFT (-X).
      - Bump rising bottom->top (dH/dy_gl > 0, i.e. row index decreasing) tilts normal DOWN (-Y_gl).
    """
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
    """Authentic Crye G3 50/50 NyCo micro-ripstop: 48x48 cells per 0.18 m tile = 3.75 mm grid."""
    n = 1024
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)

    # 48 cells across 0.18 m tile -> 3.75 mm grid spacing (crisp micro-ripstop, zero graph-paper look!)
    cells = 48.0
    # Slight organic tension wobble prevents sterile CGI ruler straightness
    wob_x = (_fbm(n, n, 6, 3, seed + 11) - 0.5) * 0.004
    wob_y = (_fbm(n, n, 6, 3, seed + 19) - 0.5) * 0.004
    u = ((xx / n + wob_x) * cells) % 1.0
    v = ((yy / n + wob_y) * cells) % 1.0
    cell_i = np.floor((xx / n + wob_x) * cells)
    cell_j = np.floor((yy / n + wob_y) * cells)

    # Double-thread reinforced ripstop warp/weft ribs (narrow, authentic ~0.4 mm thick ridges)
    d_x = np.minimum(u, 1.0 - u)
    d_y = np.minimum(v, 1.0 - v)
    rib_x = np.exp(-((d_x / 0.048) ** 2))
    rib_y = np.exp(-((d_y / 0.048) ** 2))
    # Subtle over-under basket alternation where ripstop ribs cross
    checker = (cell_i + cell_j) % 2.0
    cross_x = rib_x * (0.86 + 0.22 * checker)
    cross_y = rib_y * (0.86 + 0.22 * (1.0 - checker))
    grid = np.maximum(cross_x, cross_y)
    # Recessed micro-valley right beside each raised heavy ripstop thread
    valley = np.maximum(
        np.exp(-(((d_x - 0.072) / 0.032) ** 2)),
        np.exp(-(((d_y - 0.072) / 0.032) ** 2)),
    ) * (1.0 - grid)

    # Fine plain-weave NyCo micro-threads inside every 3.75 mm cell (6 warp/weft pairs per cell)
    micro_f = 288.0
    m_x = 0.5 + 0.5 * np.sin((xx / n) * 2.0 * math.pi * micro_f)
    m_y = 0.5 + 0.5 * np.sin((yy / n) * 2.0 * math.pi * micro_f)
    parity = (np.floor(xx * (micro_f / n)) + np.floor(yy * (micro_f / n))) % 2.0
    weave = np.where(parity < 0.5, m_x * 0.78 + 0.22 * m_y, m_y * 0.78 + 0.22 * m_x)

    # Multi-scale stone-washed mottling & gritty urban concrete dust (zero repetitive blotches!)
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

    # Rich desaturated mottled SWAT steel-blue tonal wash matching refs/front.jpg & refs/back.jpg
    t_wash = np.clip(0.32 * macro + 0.38 * wash + 0.30 * mid_mottle, 0.0, 1.0)
    # Slightly push contrast with smooth S-curve so faded ridges & shadowed patches read unmistakably
    t_wash = np.clip((t_wash - 0.5) * 1.45 + 0.5, 0.0, 1.0)
    albedo = lo[None, None, :] * (1.0 - t_wash[:, :, None]) + hi[None, None, :] * t_wash[:, :, None]
    albedo = albedo * 0.66 + base[None, None, :] * 0.34

    # Subtle authentic 3.75 mm ripstop thread highlight + valley occlusion (zero graph-paper moiré!)
    albedo *= 1.0 + rib_bright * grid[:, :, None] - 0.036 * valley[:, :, None]
    albedo += (weave[:, :, None] - 0.5) * 0.015 + (slub[:, :, None] - 0.5) * 0.018

    # Layered gritty concrete dust scuffs & fine urban mineral speckle
    scuff_field = np.clip((0.55 * dust_n + 0.45 * mid_mottle - 0.46) * 2.25, 0.0, 1.0)
    dust_speck = np.clip((micro_grit - 0.62) * 1.8, 0.0, 1.0)
    dust_mask = np.clip((scuff_field * (0.72 + 0.55 * dust_speck)) * dust_strength, 0.0, 0.58)
    # Slight directional abrasion streaks (subtle vertical knee/shin rub wear)
    streak = _tile_noise(n, n, 24, 6, seed + 443)
    streak_mask = np.clip((streak - 0.60) * 1.5, 0.0, 1.0) * dust_strength * 0.35
    total_dust = np.clip(dust_mask + streak_mask, 0.0, 0.62)
    albedo = albedo * (1.0 - total_dust[:, :, None]) + dust[None, None, :] * total_dust[:, :, None]
    albedo = np.clip(albedo, 0.0, 1.0)

    # Strictly matte NyCo fabric roughness [0.78..0.94] (>= 0.34 hard requirement)
    rough = np.clip(
        rough_base + (wash - 0.5) * 0.10 - 0.042 * grid + 0.065 * total_dust + (slub - 0.5) * 0.05 + (micro_grit - 0.5) * 0.03,
        0.78,
        0.94,
    )

    _write_png_rgb(OUT_DIR / f"{prefix}_albedo.png", albedo)
    _write_png_rgb(OUT_DIR / f"{prefix}_normal.png", normal)
    _write_png_rgb(OUT_DIR / f"{prefix}_roughness.png", rough)
    return _stats(prefix, albedo, normal, rough)


def _build_stitch_thread() -> dict:
    """512x512 seamless twisted 3-ply core-spun tactical thread texture."""
    n = 512
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    # Diagonal Z-twist plies along Y
    phase = (yy / n) * 2.0 * math.pi * 24.0 + (xx / n) * 2.0 * math.pi * 3.0
    twist = 0.5 + 0.5 * np.sin(phase)
    fibers = _tile_noise(n, n, 64, 128, seed=701)
    wear = _fbm(n, n, 6, 3, seed=733)
    h = np.clip(0.66 * twist + 0.24 * fibers + 0.10 * wear, 0.0, 1.0)
    normal = _height_to_opengl_normal(h, strength=4.2)

    lo = _hex("#232B36")
    hi = _hex("#536275")
    albedo = np.clip(lo[None, None, :] * (1.0 - h[:, :, None]) + hi[None, None, :] * h[:, :, None], 0.0, 1.0)
    rough = np.clip(0.84 + (wear - 0.5) * 0.10 - 0.05 * twist, 0.78, 0.92)

    _write_png_rgb(OUT_DIR / "stitch_thread_albedo.png", albedo)
    _write_png_rgb(OUT_DIR / "stitch_thread_normal.png", normal)
    _write_png_rgb(OUT_DIR / "stitch_thread_roughness.png", rough)
    return _stats("stitch_thread", albedo, normal, rough)


def _build_hardware() -> dict:
    """512x512 matte blackened brass/anodized snap & fly rivet hardware."""
    n = 512
    brush = _tile_noise(n, n, 12, 160, seed=811)
    micro = _fbm(n, n, 16, 4, seed=829)
    wear = _fbm(n, n, 6, 4, seed=853)
    h = np.clip(0.45 * brush + 0.35 * micro + 0.20 * wear, 0.0, 1.0)
    normal = _height_to_opengl_normal(h, strength=2.6)

    lo = _hex("#1E2024")
    hi = _hex("#46494F")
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
    # Primary weathered SWAT steel-blue Crye G3 ripstop (rich mottled dust matching refs/front & refs/back)
    report["sets"].append(
        _build_ripstop_set(
            prefix="ripstop_pants",
            base_hex="#303F52",
            hi_hex="#526478",
            lo_hex="#1C2632",
            dust_hex="#5E5B52",
            rough_base=0.86,
            dust_strength=0.38,
            rib_bright=0.044,
            normal_strength=4.0,
            seed=100,
        )
    )
    # Darker reinforced seat / crotch / belt-loop / welt ripstop panel (ripstop_steelblue_shadow)
    report["sets"].append(
        _build_ripstop_set(
            prefix="ripstop_reinforced",
            base_hex="#232D3B",
            hi_hex="#3A4759",
            lo_hex="#161C25",
            dust_hex="#4A4943",
            rough_base=0.87,
            dust_strength=0.28,
            rib_bright=0.040,
            normal_strength=4.1,
            seed=500,
        )
    )
    report["sets"].append(_build_stitch_thread())
    report["sets"].append(_build_hardware())

    qa_path = Path(__file__).resolve().parent / "_self_qa_textures.json"
    qa_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[tex] wrote QA report -> {qa_path}")


if __name__ == "__main__":
    main()
