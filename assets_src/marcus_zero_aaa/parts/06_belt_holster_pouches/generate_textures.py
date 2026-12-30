"""Generate seamless procedural PBR texture maps for 06_belt_holster_pouches.

All textures are authored procedurally with periodic/tileable math (zero 2D photo projection).
Normal maps use OpenGL +Y tangent-space convention:
  R = (+dx + 1) * 0.5, G = (+dy + 1) * 0.5 (where +y is UP in UV/image bottom-to-top,
  i.e. flipped relative to numpy row index!), B = +dz mapped to [128..255].
All roughness maps stay strictly >= 0.045 (in fact >= 0.28 for anodized aluminum).
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path

import numpy as np


OUT_DIR = Path(__file__).resolve().parent / "textures"


def _hex_to_srgb_arr(hex_str: str) -> np.ndarray:
    h = hex_str.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def _tileable_fbm(res: int, freqs: list[tuple[int, int, float]], seed: int = 42) -> np.ndarray:
    """Fast periodic value-noise FBM in [0, 1] with exact wrap-around tiling."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((res, res), dtype=np.float32)
    w_sum = 0.0
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, res, endpoint=False), np.linspace(0.0, 1.0, res, endpoint=False), indexing="ij")
    for fx, fy, amp in freqs:
        grid = rng.random((fy, fx), dtype=np.float32)
        gx = xx * fx
        gy = yy * fy
        x0 = np.floor(gx).astype(np.int32) % fx
        y0 = np.floor(gy).astype(np.int32) % fy
        x1 = (x0 + 1) % fx
        y1 = (y0 + 1) % fy
        tx = gx - np.floor(gx)
        ty = gy - np.floor(gy)
        sx = tx * tx * (3.0 - 2.0 * tx)
        sy = ty * ty * (3.0 - 2.0 * ty)
        n00 = grid[y0, x0]
        n10 = grid[y0, x1]
        n01 = grid[y1, x0]
        n11 = grid[y1, x1]
        nx0 = n00 * (1.0 - sx) + n10 * sx
        nx1 = n01 * (1.0 - sx) + n11 * sx
        acc += (nx0 * (1.0 - sy) + nx1 * sy) * amp
        w_sum += amp
    acc /= max(1e-6, w_sum)
    lo, hi = float(acc.min()), float(acc.max())
    return (acc - lo) / max(1e-6, hi - lo)


def _tileable_voronoi_pebble(res: int, cells: int = 64, seed: int = 7) -> np.ndarray:
    """Periodic cellular Voronoi ridge/pebble height in [0, 1] using fast grid lookup."""
    rng = np.random.default_rng(seed)
    pts_x = (np.arange(cells)[None, :] + rng.uniform(0.12, 0.88, (cells, cells))).astype(np.float32)
    pts_y = (np.arange(cells)[:, None] + rng.uniform(0.12, 0.88, (cells, cells))).astype(np.float32)

    gy = np.linspace(0.0, cells, res, endpoint=False, dtype=np.float32)
    gx = np.linspace(0.0, cells, res, endpoint=False, dtype=np.float32)
    yy, xx = np.meshgrid(gy, gx, indexing="ij")
    ci = np.floor(yy).astype(np.int32) % cells
    cj = np.floor(xx).astype(np.int32) % cells

    d1 = np.full((res, res), 1e9, dtype=np.float32)
    d2 = np.full((res, res), 1e9, dtype=np.float32)
    for dy in (-1, 0, 1):
        ni = (ci + dy) % cells
        for dx in (-1, 0, 1):
            nj = (cj + dx) % cells
            px = pts_x[ni, nj]
            py = pts_y[ni, nj]
            ddx = xx - px
            ddy = yy - py
            ddx -= np.round(ddx / cells) * cells
            ddy -= np.round(ddy / cells) * cells
            dist = np.sqrt(ddx * ddx + ddy * ddy)
            m1 = dist < d1
            d2 = np.where(m1, d1, np.minimum(d2, dist))
            d1 = np.where(m1, dist, d1)
    # Soft rounded haircell bumps: high inside cell, narrow valley at cell boundary
    pebble = np.clip((d2 - d1) * 1.45, 0.0, 1.0)
    pebble = np.sqrt(pebble)
    return pebble.astype(np.float32)


def _height_to_normal_gl(height: np.ndarray, strength: float = 2.0) -> np.ndarray:
    """Convert periodic heightfield [0..1] (row 0 = top) to OpenGL +Y normal uint8 RGB."""
    h = height.astype(np.float32)
    # Central difference with wrap-around
    dh_dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    # Row index increases downward, while OpenGL +Y points UP:
    # so dH/dY_up = (row_above - row_below) * 0.5 = (roll(+1, axis=0) - roll(-1, axis=0)) * 0.5
    dh_dy_up = (np.roll(h, 1, axis=0) - np.roll(h, -1, axis=0)) * 0.5 * strength
    nx = -dh_dx
    ny = -dh_dy_up
    nz = np.ones_like(h, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len
    rgb = np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)
    return np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _write_png(path: Path, arr_u8: np.ndarray, color_type: int) -> None:
    """Write uint8 array to PNG (color_type=2 for RGB, 0 for grayscale)."""
    h, w = arr_u8.shape[0], arr_u8.shape[1]
    rows = arr_u8.reshape(h, -1)
    raw = np.concatenate([np.zeros((h, 1), dtype=np.uint8), rows], axis=1).tobytes()

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, level=6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def _save_rgb(path: Path, arr_f32: np.ndarray) -> None:
    u8 = np.clip(arr_f32 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    _write_png(path, u8, 2)


def _save_gray(path: Path, arr_f32: np.ndarray) -> None:
    u8 = np.clip(arr_f32 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    _write_png(path, u8, 0)


def _save_u8_rgb(path: Path, arr_u8: np.ndarray) -> None:
    _write_png(path, arr_u8, 2)


def _cordura_basketweave_height(res: int, tiles: int = 128, seed: int = 101) -> np.ndarray:
    """2x2 ballistic nylon Cordura basketweave heightfield."""
    yy, xx = np.meshgrid(np.linspace(0.0, tiles, res, endpoint=False), np.linspace(0.0, tiles, res, endpoint=False), indexing="ij")
    u = xx * math.pi * 2.0
    v = yy * math.pi * 2.0
    # 2x2 basket parity
    cell_x = np.floor(xx * 0.5).astype(np.int32)
    cell_y = np.floor(yy * 0.5).astype(np.int32)
    parity = (cell_x + cell_y) & 1

    # Double-thread warp and weft rounded cord profiles
    warp_thread = 0.5 + 0.5 * np.cos(u * 1.0)
    weft_thread = 0.5 + 0.5 * np.cos(v * 1.0)
    warp_arch = 0.5 + 0.5 * np.cos(v * 0.5)
    weft_arch = 0.5 + 0.5 * np.cos(u * 0.5)

    h_warp = (0.35 + 0.65 * warp_thread ** 0.72) * (0.62 + 0.38 * warp_arch)
    h_weft = (0.35 + 0.65 * weft_thread ** 0.72) * (0.62 + 0.38 * weft_arch)
    weave = np.where(parity == 0, np.maximum(h_warp, h_weft * 0.42), np.maximum(h_weft, h_warp * 0.42))
    micro = _tileable_fbm(res, [(32, 32, 0.35), (64, 64, 0.35), (128, 128, 0.30)], seed=seed)
    return np.clip(weave * 0.84 + micro * 0.16, 0.0, 1.0).astype(np.float32)


def make_cordura_belt(res: int = 1024) -> dict:
    """Stiffened dark navy-charcoal (#252A33) ribbed tactical scuba webbing."""
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, res, endpoint=False), np.linspace(0.0, 1.0, res, endpoint=False), indexing="ij")
    # Heavy tactical webbing: tight horizontal warp ribs + diagonal twill cross-bind
    rib_y = 0.5 + 0.5 * np.sin(2.0 * math.pi * (yy * 112.0))
    warp_x = 0.5 + 0.5 * np.sin(2.0 * math.pi * (xx * 64.0 + 0.25 * np.sin(2.0 * math.pi * yy * 112.0)))
    twill = 0.5 + 0.5 * np.sin(2.0 * math.pi * (xx * 56.0 + yy * 112.0))
    fbm_low = _tileable_fbm(res, [(4, 4, 0.35), (8, 8, 0.30), (20, 20, 0.20), (48, 48, 0.15)], seed=11)
    fbm_hi = _tileable_fbm(res, [(96, 96, 0.55), (192, 192, 0.45)], seed=12)

    height = np.clip(0.48 * rib_y ** 0.78 + 0.24 * twill + 0.16 * warp_x + 0.12 * fbm_hi, 0.0, 1.0)
    base = _hex_to_srgb_arr("#272C36")  # subtle readable lift for AgX dark navy-charcoal
    dust = _hex_to_srgb_arr("#3B4048")
    dust_mask = np.clip((fbm_low - 0.52) * 0.65, 0.0, 0.28)
    shade = 0.80 + 0.28 * height + 0.08 * (fbm_low - 0.5)
    albedo = base[None, None, :] * shade[:, :, None] * (1.0 - dust_mask[:, :, None]) + dust[None, None, :] * dust_mask[:, :, None]
    rough = np.clip(0.70 + 0.14 * (1.0 - 0.55 * rib_y) + 0.05 * (fbm_low - 0.5), 0.70, 0.84)
    nrm = _height_to_normal_gl(height, strength=2.2)

    _save_rgb(OUT_DIR / "cordura_belt_albedo.png", albedo)
    _save_u8_rgb(OUT_DIR / "cordura_belt_normal.png", nrm)
    _save_gray(OUT_DIR / "cordura_belt_roughness.png", rough)
    return _stats("cordura_belt", albedo, nrm, rough)


def make_navy_pouch(res: int = 1024) -> dict:
    """Dark navy-charcoal (#28303D) 1000D Cordura basketweave for right compact hip pouch."""
    height = _cordura_basketweave_height(res, tiles=112, seed=21)
    fbm_low = _tileable_fbm(res, [(4, 4, 0.40), (10, 10, 0.35), (24, 24, 0.25)], seed=22)
    base = _hex_to_srgb_arr("#2B3342")
    dust = _hex_to_srgb_arr("#434A57")
    dust_mask = np.clip((fbm_low - 0.50) * 0.62, 0.0, 0.26)
    shade = 0.78 + 0.32 * height + 0.10 * (fbm_low - 0.5)
    albedo = base[None, None, :] * shade[:, :, None] * (1.0 - dust_mask[:, :, None]) + dust[None, None, :] * dust_mask[:, :, None]
    rough = np.clip(0.74 + 0.14 * (1.0 - 0.50 * height) + 0.04 * (fbm_low - 0.5), 0.74, 0.88)
    nrm = _height_to_normal_gl(height, strength=4.6)

    _save_rgb(OUT_DIR / "navy_pouch_albedo.png", albedo)
    _save_u8_rgb(OUT_DIR / "navy_pouch_normal.png", nrm)
    _save_gray(OUT_DIR / "navy_pouch_roughness.png", rough)
    return _stats("navy_pouch", albedo, nrm, rough)


def make_olive_pouch(res: int = 1024) -> dict:
    """Muted olive-drab / ranger green (#41433C) 1000D Cordura basketweave for left 3-cell pouch."""
    height = _cordura_basketweave_height(res, tiles=104, seed=31)
    fbm_low = _tileable_fbm(res, [(4, 4, 0.38), (12, 12, 0.34), (28, 28, 0.28)], seed=32)
    base = _hex_to_srgb_arr("#46493F")  # blueprint #41433C with subtle fiber lift
    dust = _hex_to_srgb_arr("#626255")
    dust_mask = np.clip((fbm_low - 0.48) * 0.65, 0.0, 0.30)
    shade = 0.76 + 0.34 * height + 0.12 * (fbm_low - 0.5)
    albedo = base[None, None, :] * shade[:, :, None] * (1.0 - dust_mask[:, :, None]) + dust[None, None, :] * dust_mask[:, :, None]
    rough = np.clip(0.74 + 0.14 * (1.0 - 0.48 * height) + 0.05 * (fbm_low - 0.5), 0.74, 0.88)
    nrm = _height_to_normal_gl(height, strength=5.0)

    _save_rgb(OUT_DIR / "olive_pouch_albedo.png", albedo)
    _save_u8_rgb(OUT_DIR / "olive_pouch_normal.png", nrm)
    _save_gray(OUT_DIR / "olive_pouch_roughness.png", rough)
    return _stats("olive_pouch", albedo, nrm, rough)


def make_kydex(res: int = 1024) -> dict:
    """Matte-black molded Kydex thermoformed pebble/haircell grain (#282927)."""
    peb1 = _tileable_voronoi_pebble(res, cells=88, seed=41)
    peb2 = _tileable_voronoi_pebble(res, cells=148, seed=42)
    fbm_low = _tileable_fbm(res, [(4, 4, 0.40), (10, 10, 0.35), (24, 24, 0.25)], seed=43)
    scuffs = _tileable_fbm(res, [(32, 4, 0.55), (64, 6, 0.45)], seed=44)
    scuff_mask = np.clip((scuffs - 0.72) * 3.0, 0.0, 1.0) * np.clip((fbm_low - 0.38) * 2.0, 0.0, 1.0)

    height = np.clip(0.62 * peb1 + 0.30 * peb2 + 0.08 * fbm_low - 0.08 * scuff_mask, 0.0, 1.0)
    base = _hex_to_srgb_arr("#2B2C2A")
    scuff_col = _hex_to_srgb_arr("#434541")
    shade = 0.86 + 0.20 * height + 0.08 * (fbm_low - 0.5)
    albedo = base[None, None, :] * shade[:, :, None]
    albedo = albedo * (1.0 - scuff_mask[:, :, None] * 0.45) + scuff_col[None, None, :] * (scuff_mask[:, :, None] * 0.45)
    rough = np.clip(0.36 + 0.10 * (1.0 - peb1) + 0.04 * (fbm_low - 0.5) - 0.03 * scuff_mask, 0.35, 0.48)
    nrm = _height_to_normal_gl(height, strength=3.4)

    _save_rgb(OUT_DIR / "kydex_albedo.png", albedo)
    _save_u8_rgb(OUT_DIR / "kydex_normal.png", nrm)
    _save_gray(OUT_DIR / "kydex_roughness.png", rough)
    return _stats("kydex", albedo, nrm, rough)


def make_elastic_strap(res: int = 1024) -> dict:
    """Heavy woven black elastic leg strap with subtle horizontal rib + dual silicone grip bands."""
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, res, endpoint=False), np.linspace(0.0, 1.0, res, endpoint=False), indexing="ij")
    # Pronounced elastic ribs running along strap length (X) stacked across width (Y)
    rib = 0.5 + 0.5 * np.sin(2.0 * math.pi * (yy * 38.0))
    knit = 0.5 + 0.5 * np.sin(2.0 * math.pi * (xx * 136.0 + 0.15 * rib))
    fbm_low = _tileable_fbm(res, [(6, 6, 0.45), (16, 16, 0.35), (40, 40, 0.20)], seed=51)

    # Dual subtle wavy matte-rubberized grip bead stripes at v=0.30 and v=0.70
    wave = 0.012 * np.sin(2.0 * math.pi * xx * 10.0)
    g1 = np.exp(-((yy - (0.30 + wave)) / 0.022) ** 2)
    g2 = np.exp(-((yy - (0.70 - wave)) / 0.022) ** 2)
    grip = np.clip(g1 + g2, 0.0, 1.0)

    height = np.clip(0.42 * rib ** 0.8 + 0.30 * knit + 0.12 * fbm_low + 0.32 * grip, 0.0, 1.0)
    base = _hex_to_srgb_arr("#272A2F")
    grip_col = _hex_to_srgb_arr("#363A40")
    shade = 0.80 + 0.28 * (0.6 * rib + 0.4 * knit) + 0.08 * (fbm_low - 0.5)
    albedo = base[None, None, :] * shade[:, :, None] * (1.0 - grip[:, :, None] * 0.65) + grip_col[None, None, :] * (grip[:, :, None] * 0.65)
    rough = np.clip(0.74 + 0.12 * (1.0 - rib) - 0.16 * grip + 0.04 * (fbm_low - 0.5), 0.56, 0.88)
    nrm = _height_to_normal_gl(height, strength=4.8)

    _save_rgb(OUT_DIR / "elastic_strap_albedo.png", albedo)
    _save_u8_rgb(OUT_DIR / "elastic_strap_normal.png", nrm)
    _save_gray(OUT_DIR / "elastic_strap_roughness.png", rough)
    return _stats("elastic_strap", albedo, nrm, rough)


def make_anodized_black(res: int = 512) -> dict:
    """Matte-black anodized 7075 aluminum for AustriAlpin Cobra buckle (#252624 lifted for readable speculars)."""
    brush = _tileable_fbm(res, [(8, 128, 0.55), (16, 256, 0.45)], seed=61)
    bead = _tileable_fbm(res, [(96, 96, 0.55), (192, 192, 0.45)], seed=62)
    wear = _tileable_fbm(res, [(4, 4, 0.50), (12, 12, 0.50)], seed=63)
    height = np.clip(0.45 * brush + 0.45 * bead + 0.10 * wear, 0.0, 1.0)

    base = _hex_to_srgb_arr("#242626")
    rub = _hex_to_srgb_arr("#3B3E3D")
    rub_m = np.clip((wear - 0.62) * 1.15, 0.0, 0.22)
    shade = 0.88 + 0.18 * height
    albedo = base[None, None, :] * shade[:, :, None] * (1.0 - rub_m[:, :, None]) + rub[None, None, :] * rub_m[:, :, None]
    rough = np.clip(0.30 + 0.10 * (1.0 - wear) + 0.04 * bead, 0.30, 0.42)
    nrm = _height_to_normal_gl(height, strength=1.5)

    _save_rgb(OUT_DIR / "anodized_black_albedo.png", albedo)
    _save_u8_rgb(OUT_DIR / "anodized_black_normal.png", nrm)
    _save_gray(OUT_DIR / "anodized_black_roughness.png", rough)
    return _stats("anodized_black", albedo, nrm, rough)


def make_hardware_polymer(res: int = 512) -> dict:
    """Matte bead-blasted Delrin/acetal polymer for Fastex buckles, shroud & swivel plate."""
    bead = _tileable_voronoi_pebble(res, cells=96, seed=71)
    fbm = _tileable_fbm(res, [(6, 6, 0.50), (18, 18, 0.50)], seed=72)
    height = np.clip(0.65 * bead + 0.35 * fbm, 0.0, 1.0)
    base = _hex_to_srgb_arr("#2D3035")
    albedo = base[None, None, :] * (0.88 + 0.20 * height)[:, :, None]
    rough = np.clip(0.44 + 0.12 * (1.0 - fbm) + 0.04 * (1.0 - bead), 0.43, 0.58)
    nrm = _height_to_normal_gl(height, strength=2.4)

    _save_rgb(OUT_DIR / "hardware_polymer_albedo.png", albedo)
    _save_u8_rgb(OUT_DIR / "hardware_polymer_normal.png", nrm)
    _save_gray(OUT_DIR / "hardware_polymer_roughness.png", rough)
    return _stats("hardware_polymer", albedo, nrm, rough)


def _stats(name: str, albedo: np.ndarray, nrm: np.ndarray, rough: np.ndarray) -> dict:
    nf = nrm.astype(np.float32)
    return {
        "name": name,
        "albedo_mean_srgb": [round(float(albedo[:, :, c].mean()), 4) for c in range(3)],
        "normal_mean_rgb": [round(float(nf[:, :, c].mean()), 2) for c in range(3)],
        "normal_std_rgb": [round(float(nf[:, :, c].std()), 2) for c in range(3)],
        "normal_b_min": int(nrm[:, :, 2].min()),
        "roughness_range": [round(float(rough.min()), 4), round(float(rough.max()), 4)],
        "roughness_mean": round(float(rough.mean()), 4),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = [
        make_cordura_belt(1024),
        make_navy_pouch(1024),
        make_olive_pouch(1024),
        make_kydex(1024),
        make_elastic_strap(1024),
        make_anodized_black(512),
        make_hardware_polymer(512),
    ]
    print(json.dumps(report, indent=2))
    (OUT_DIR / "_tex_stats.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
