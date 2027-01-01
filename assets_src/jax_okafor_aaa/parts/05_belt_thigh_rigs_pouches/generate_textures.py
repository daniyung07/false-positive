"""Generate seamless tileable PBR texture sets for #05 Jax 'Rhino' Okafor (1.95 m)
Part 05 — Heavy Matte-Charcoal Waist Duty Belt & Asymmetric Drop-Leg Thigh Rigs.

Runs with Blender's bundled Python 3.13 (NumPy 2.x, pure stdlib PNG writer — zero Blender lock):
  /home/antigravity/tools/blender5/5.3/python/bin/python3.13 \
      assets_src/jax_okafor_aaa/parts/05_belt_thigh_rigs_pouches/generate_textures.py

Texture sets written to textures/ (all OpenGL +Y normals, mean_B > 200, roughness >= 0.045):
  1. cordura_olive_{albedo,normal,roughness}.png (1024x1024, WORLD_TILE_M = 0.160 m)
     - 1000D basket-weave Cordura nylon in muted field olive-drab matching refs/front & left_profile
       (blueprint thigh_pouch_olive #3A3D36 -> slightly lifted mid-weave #43473E so AgX Punchy keeps
        unmistakable muted olive separation from charcoal straps & grey digital camo!).
     - Roughness [0.78, 0.91].
  2. cordura_olive_webbing_{albedo,normal,roughness}.png (512x512, WORLD_TILE_M = 0.100 m)
     - Heavy olive-drab PALS/MOLLE mil-spec twill webbing for side MOLLE loops & flap strap on LEFT pouch.
     - Roughness [0.80, 0.92].
  3. cordura_charcoal_{albedo,normal,roughness}.png (1024x1024, WORLD_TILE_M = 0.160 m)
     - 1000D matte charcoal Cordura matching blueprint vest_ballistic_charcoal #393A3A.
     - Roughness [0.76, 0.89].
  4. webbing_molle_charcoal_{albedo,normal,roughness}.png (1024x1024, WORLD_TILE_M = 0.120 m)
     - Heavy matte-charcoal herringbone/ribbed mil-spec nylon belt/strap/MOLLE webbing
       matching blueprint molle_charcoal #2A2B2A.
     - Roughness [0.80, 0.92].
  5. polymer_buckle_black_{albedo,normal,roughness}.png (512x512, WORLD_TILE_M = 0.060 m)
     - Glass-filled matte-black injection-molded ITW/Fastex polymer (#1E2022) with EDM micro-stipple
       & subtle molded edge sheen variation. Roughness [0.44, 0.60].
  6. grommet_gunmetal_{albedo,normal,roughness}.png (256x256, WORLD_TILE_M = 0.040 m)
     - Dark brushed gunmetal steel drain grommets / keeper hardware (#4A4E50). Roughness [0.30, 0.44].
"""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import numpy as np

PART_DIR = Path(__file__).resolve().parent
OUT_DIR = PART_DIR / "textures"


def _hex_to_rgb01(h: str) -> np.ndarray:
    s = h.lstrip("#")
    return np.array([int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def _write_png_rgb_u8(path: Path, arr_u8: np.ndarray) -> None:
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
    rgb = np.repeat(arr_u8[:, :, None], 3, axis=2)
    _write_png_rgb_u8(path, rgb)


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
    v00 = grid[y0[:, None], x0[None, :]]
    v10 = grid[y0[:, None], x1[None, :]]
    v01 = grid[y1[:, None], x0[None, :]]
    v11 = grid[y1[:, None], x1[None, :]]
    return (v00 * (1.0 - wx) + v10 * wx) * (1.0 - wy) + (v01 * (1.0 - wx) + v11 * wx) * wy


def _periodic_fbm(h: int, w: int, octaves: list[tuple[int, int, float]], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), dtype=np.float32)
    tot = 0.0
    for gy, gx, wt in octaves:
        out += _periodic_value_noise(h, w, gy, gx, rng) * wt
        tot += wt
    return out / max(tot, 1e-6)


def _height_to_opengl_normal(height: np.ndarray, strength: float) -> np.ndarray:
    """Periodic central-difference height -> OpenGL +Y tangent-space normal map uint8."""
    dhdx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    # Row 0 is top of image (V=1 in Blender); downward row increase is -V, so dH/dV = -(next_row - prev_row)/2
    dhdy = -(np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * strength
    nx = -dhdx
    ny = -dhdy
    nz = np.ones_like(height)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    rgb = np.stack([(nx * inv_len) * 0.5 + 0.5, (ny * inv_len) * 0.5 + 0.5, (nz * inv_len) * 0.5 + 0.5], axis=2)
    return np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _cordura_height(size: int, weave_cells: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build authentic 1000D Cordura basket-weave height + fiber highlight + wear."""
    y = np.linspace(0.0, 2.0 * np.pi * weave_cells, size, endpoint=False, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 2.0 * np.pi * weave_cells, size, endpoint=False, dtype=np.float32)[None, :]

    # 2x2 plain/basket alternation typical of 1000D Cordura nylon
    ix = np.floor(np.linspace(0.0, weave_cells, size, endpoint=False)).astype(np.int32)[None, :]
    iy = np.floor(np.linspace(0.0, weave_cells, size, endpoint=False)).astype(np.int32)[:, None]
    parity = ((ix + iy) & 1).astype(np.float32)

    warp = np.clip(np.sin(x * 0.5) ** 2, 0.0, 1.0) * (0.55 + 0.45 * np.sin(y) ** 2)
    weft = np.clip(np.sin(y * 0.5) ** 2, 0.0, 1.0) * (0.55 + 0.45 * np.sin(x) ** 2)

    # Multi-ply fine yarn filaments along dominant thread axis
    warp_ply = 0.5 + 0.5 * np.sin(x * 2.0)
    weft_ply = 0.5 + 0.5 * np.sin(y * 2.0)
    weave_h = parity * (warp * 0.84 + warp_ply * 0.16) + (1.0 - parity) * (weft * 0.84 + weft_ply * 0.16)

    # Gentle cloth undulation + abrasion wear
    macro = _periodic_fbm(size, size, [(4, 4, 0.50), (8, 8, 0.30), (16, 16, 0.20)], seed=seed)
    micro = _periodic_fbm(size, size, [(48, 48, 0.60), (96, 96, 0.40)], seed=seed + 17)
    dust = _periodic_fbm(size, size, [(6, 6, 0.45), (14, 14, 0.35), (32, 32, 0.20)], seed=seed + 53)

    height = weave_h * 0.62 + macro * 0.24 + micro * 0.14
    return height.astype(np.float32), weave_h.astype(np.float32), dust.astype(np.float32)


def _webbing_height(size: int, ribs_x: int, ribs_y: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heavy mil-spec herringbone/twill nylon webbing with crisp diagonal ribs + warp cords."""
    yy = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[None, :]

    # Alternating herringbone chevrons across bands along X
    band = (np.floor(xx * 8.0).astype(np.int32) & 1) * 2.0 - 1.0
    twill = 0.5 + 0.5 * np.sin(2.0 * np.pi * (ribs_y * yy + band * ribs_x * xx * 0.5))
    warp_cord = 0.5 + 0.5 * np.sin(2.0 * np.pi * (ribs_x * 2.0 * xx))
    # Subtle lengthwise selvedge texture
    selvedge = 0.5 + 0.5 * np.cos(2.0 * np.pi * (ribs_y * 0.25 * yy))

    weave = twill * 0.62 + warp_cord * 0.28 + selvedge * 0.10
    macro = _periodic_fbm(size, size, [(4, 4, 0.55), (12, 12, 0.30), (24, 24, 0.15)], seed=seed)
    dust = _periodic_fbm(size, size, [(8, 8, 0.50), (20, 20, 0.30), (48, 48, 0.20)], seed=seed + 31)
    height = weave * 0.72 + macro * 0.28
    return height.astype(np.float32), weave.astype(np.float32), dust.astype(np.float32)


def _stats(name: str, nrm: np.ndarray, rgh: np.ndarray, alb: np.ndarray) -> dict:
    return {
        "set": name,
        "shape": list(nrm.shape[:2]),
        "normal_mean_rgb": [round(float(nrm[:, :, c].mean()), 2) for c in range(3)],
        "normal_std_rgb": [round(float(nrm[:, :, c].std()), 2) for c in range(3)],
        "roughness_range": [round(float(rgh.min() / 255.0), 4), round(float(rgh.max() / 255.0), 4)],
        "albedo_mean_rgb": [round(float(alb[:, :, c].mean()), 1) for c in range(3)],
    }


def save_cordura_set(
    prefix: str,
    size: int,
    base_hex: str,
    valley_hex: str,
    dust_hex: str,
    weave_cells: int,
    normal_strength: float,
    r_lo: float,
    r_hi: float,
    seed: int,
) -> dict:
    h, weave_h, dust = _cordura_height(size, weave_cells=weave_cells, seed=seed)
    c_base = _hex_to_rgb01(base_hex)
    c_val = _hex_to_rgb01(valley_hex)
    c_dust = _hex_to_rgb01(dust_hex)

    # Color modulation from weave relief + subtle field dust / abrasion
    t_weave = np.clip(weave_h, 0.0, 1.0)[:, :, None]
    col = c_val * (1.0 - t_weave) + c_base * t_weave
    col *= (0.91 + 0.16 * h[:, :, None])
    dust_m = np.clip((dust - 0.44) * 1.45, 0.0, 0.24)[:, :, None]
    col = col * (1.0 - dust_m) + c_dust * dust_m

    alb = np.clip(col * 255.0 + 0.5, 0, 255).astype(np.uint8)
    nrm = _height_to_opengl_normal(h, strength=normal_strength)
    rgh_f = np.clip(r_lo + (r_hi - r_lo) * (0.45 * (1.0 - weave_h) + 0.55 * dust), 0.055, 0.96)
    rgh = np.clip(rgh_f * 255.0 + 0.5, 0, 255).astype(np.uint8)

    _write_png_rgb_u8(OUT_DIR / f"{prefix}_albedo.png", alb)
    _write_png_rgb_u8(OUT_DIR / f"{prefix}_normal.png", nrm)
    _write_png_gray_u8(OUT_DIR / f"{prefix}_roughness.png", rgh)
    return _stats(prefix, nrm, rgh, alb)


def save_webbing_set(
    prefix: str,
    size: int,
    base_hex: str,
    valley_hex: str,
    dust_hex: str,
    ribs_x: int,
    ribs_y: int,
    normal_strength: float,
    r_lo: float,
    r_hi: float,
    seed: int,
) -> dict:
    h, weave, dust = _webbing_height(size, ribs_x=ribs_x, ribs_y=ribs_y, seed=seed)
    c_base = _hex_to_rgb01(base_hex)
    c_val = _hex_to_rgb01(valley_hex)
    c_dust = _hex_to_rgb01(dust_hex)

    t_w = np.clip(weave, 0.0, 1.0)[:, :, None]
    col = c_val * (1.0 - t_w) + c_base * t_w
    dust_m = np.clip((dust - 0.50) * 1.25, 0.0, 0.18)[:, :, None]
    col = col * (1.0 - dust_m) + c_dust * dust_m

    alb = np.clip(col * 255.0 + 0.5, 0, 255).astype(np.uint8)
    nrm = _height_to_opengl_normal(h, strength=normal_strength)
    rgh_f = np.clip(r_lo + (r_hi - r_lo) * (0.50 * (1.0 - weave) + 0.50 * dust), 0.055, 0.96)
    rgh = np.clip(rgh_f * 255.0 + 0.5, 0, 255).astype(np.uint8)

    _write_png_rgb_u8(OUT_DIR / f"{prefix}_albedo.png", alb)
    _write_png_rgb_u8(OUT_DIR / f"{prefix}_normal.png", nrm)
    _write_png_gray_u8(OUT_DIR / f"{prefix}_roughness.png", rgh)
    return _stats(prefix, nrm, rgh, alb)


def save_polymer_set(prefix: str, size: int, base_hex: str, scuff_hex: str, seed: int) -> dict:
    stipple = _periodic_fbm(size, size, [(32, 32, 0.25), (64, 64, 0.40), (128, 128, 0.35)], seed=seed)
    scuff = _periodic_fbm(size, size, [(6, 6, 0.50), (16, 16, 0.35), (40, 40, 0.15)], seed=seed + 29)
    h = stipple * 0.72 + scuff * 0.28

    c_base = _hex_to_rgb01(base_hex)
    c_scuff = _hex_to_rgb01(scuff_hex)
    m = np.clip((scuff - 0.52) * 1.35, 0.0, 0.30)[:, :, None]
    col = c_base * (0.94 + 0.14 * stipple[:, :, None])
    col = col * (1.0 - m) + c_scuff * m

    alb = np.clip(col * 255.0 + 0.5, 0, 255).astype(np.uint8)
    nrm = _height_to_opengl_normal(h, strength=1.9)
    rgh_f = np.clip(0.45 + 0.14 * (0.6 * stipple + 0.4 * (1.0 - scuff)), 0.06, 0.85)
    rgh = np.clip(rgh_f * 255.0 + 0.5, 0, 255).astype(np.uint8)

    _write_png_rgb_u8(OUT_DIR / f"{prefix}_albedo.png", alb)
    _write_png_rgb_u8(OUT_DIR / f"{prefix}_normal.png", nrm)
    _write_png_gray_u8(OUT_DIR / f"{prefix}_roughness.png", rgh)
    return _stats(prefix, nrm, rgh, alb)


def save_gunmetal_set(prefix: str, size: int, base_hex: str, seed: int) -> dict:
    # Brushed horizontal metal streaks
    streak = _periodic_fbm(size, size, [(48, 4, 0.50), (96, 8, 0.35), (16, 16, 0.15)], seed=seed)
    c_base = _hex_to_rgb01(base_hex)
    col = c_base * (0.86 + 0.28 * streak[:, :, None])
    alb = np.clip(col * 255.0 + 0.5, 0, 255).astype(np.uint8)
    nrm = _height_to_opengl_normal(streak, strength=1.4)
    rgh_f = np.clip(0.30 + 0.14 * (1.0 - streak), 0.12, 0.65)
    rgh = np.clip(rgh_f * 255.0 + 0.5, 0, 255).astype(np.uint8)

    _write_png_rgb_u8(OUT_DIR / f"{prefix}_albedo.png", alb)
    _write_png_rgb_u8(OUT_DIR / f"{prefix}_normal.png", nrm)
    _write_png_gray_u8(OUT_DIR / f"{prefix}_roughness.png", rgh)
    return _stats(prefix, nrm, rgh, alb)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = [
        # Muted field olive-drab 1000D Cordura matching refs/front.jpg & refs/left_profile.jpg
        save_cordura_set(
            "cordura_olive", 1024,
            base_hex="#474C41", valley_hex="#2F332B", dust_hex="#595B50",
            weave_cells=96, normal_strength=2.9, r_lo=0.78, r_hi=0.91, seed=501,
        ),
        # Olive-drab PALS/MOLLE webbing for LEFT demolition pouch side rows & center flap strap
        save_cordura_set(
            "cordura_olive_webbing", 512,
            base_hex="#40453B", valley_hex="#292D26", dust_hex="#52544A",
            weave_cells=48, normal_strength=2.6, r_lo=0.80, r_hi=0.92, seed=509,
        ),
        # Matte charcoal 1000D Cordura matching blueprint vest_ballistic_charcoal #393A3A
        save_cordura_set(
            "cordura_charcoal", 1024,
            base_hex="#393A3A", valley_hex="#252627", dust_hex="#4E4F4D",
            weave_cells=96, normal_strength=2.9, r_lo=0.76, r_hi=0.89, seed=521,
        ),
        # Heavy matte-charcoal herringbone/twill nylon webbing matching molle_charcoal #2A2B2A
        save_webbing_set(
            "webbing_molle_charcoal", 1024,
            base_hex="#2E3030", valley_hex="#1D1E1F", dust_hex="#434443",
            ribs_x=48, ribs_y=64, normal_strength=3.2, r_lo=0.80, r_hi=0.92, seed=541,
        ),
        # Glass-filled matte-black Fastex/ITW polymer buckles & tri-glides
        save_polymer_set(
            "polymer_buckle_black", 512,
            base_hex="#1E2023", scuff_hex="#36393D", seed=563,
        ),
        # Brushed dark gunmetal steel drain grommets / retention eyelets
        save_gunmetal_set(
            "grommet_gunmetal", 256,
            base_hex="#4F5457", seed=587,
        ),
    ]
    stats_path = PART_DIR / "_texture_generation_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    for s in stats:
        print(f"[tex] {s['set']}: nrm_mean={s['normal_mean_rgb']} std={s['normal_std_rgb']} rgh={s['roughness_range']} alb={s['albedo_mean_rgb']}")


if __name__ == "__main__":
    main()
