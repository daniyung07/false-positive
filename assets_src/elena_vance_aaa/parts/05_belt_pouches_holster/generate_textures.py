"""Generate seamless tileable PBR texture sets for #02 Elena 'Sentry' Vance (1.740 m)
Wave 2B Part 05 — Olive/Charcoal Duty Belt, 4x 12ga Shells, Pouches & Empty Drop-Leg Holster.

Runs with Blender's bundled Python 3.13 (NumPy 2.x, pure stdlib PNG writer — zero Blender lock):
  /home/antigravity/tools/blender5/5.3/python/bin/python3.13 \
      assets_src/elena_vance_aaa/parts/05_belt_pouches_holster/generate_textures.py

Texture sets written to textures/ (all OpenGL +Y normals, mean_B > 200, roughness >= 0.045):
  1. cordura_olive_{albedo,normal,roughness}.png        (2048x2048, WORLD_TILE_M=0.145 m)
  2. webbing_olive_duty_{albedo,normal,roughness}.png   (1024x1024, WORLD_TILE_M=0.115 m)
  3. elastic_charcoal_{albedo,normal,roughness}.png     (1024x1024, WORLD_TILE_M=0.075 m)
  4. shell_crimson_{albedo,normal,roughness}.png        (1024x1024, WORLD_TILE_M=0.055 m)
  5. shell_brass_{albedo,normal,roughness}.png          (1024x1024, WORLD_TILE_M=0.045 m)
  6. polymer_buckle_black_{albedo,normal,roughness}.png (1024x1024, WORLD_TILE_M=0.060 m)
  7. grommet_gunmetal_{albedo,normal,roughness}.png     (512x512,   WORLD_TILE_M=0.040 m)
  8. decon_matte_dark_{albedo,normal,roughness}.png     (512x512,   WORLD_TILE_M=0.060 m)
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
    # Row 0 is top of image (V=1 in Blender); downward row increase is -V
    dhdy = -(np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * strength
    nx = -dhdx
    ny = -dhdy
    nz = np.ones_like(height)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    rgb = np.stack([(nx * inv_len) * 0.5 + 0.5, (ny * inv_len) * 0.5 + 0.5, (nz * inv_len) * 0.5 + 0.5], axis=2)
    return np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _stats(name: str, nrm: np.ndarray, rgh: np.ndarray, alb: np.ndarray) -> dict:
    return {
        "set": name,
        "shape": list(nrm.shape[:2]),
        "normal_mean_rgb": [round(float(nrm[:, :, c].mean()), 2) for c in range(3)],
        "normal_std_rgb": [round(float(nrm[:, :, c].std()), 2) for c in range(3)],
        "roughness_range": [round(float(rgh.min() / 255.0), 4), round(float(rgh.max() / 255.0), 4)],
        "albedo_mean_rgb": [round(float(alb[:, :, c].mean()), 1) for c in range(3)],
        "albedo_hex_mean": "#%02X%02X%02X" % tuple(int(round(float(alb[:, :, c].mean()))) for c in range(3)),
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
    y = np.linspace(0.0, 2.0 * np.pi * weave_cells, size, endpoint=False, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 2.0 * np.pi * weave_cells, size, endpoint=False, dtype=np.float32)[None, :]
    ix = np.floor(np.linspace(0.0, weave_cells, size, endpoint=False)).astype(np.int32)[None, :]
    iy = np.floor(np.linspace(0.0, weave_cells, size, endpoint=False)).astype(np.int32)[:, None]
    parity = ((ix + iy) & 1).astype(np.float32)

    warp = np.clip(np.sin(x * 0.5) ** 2, 0.0, 1.0) * (0.55 + 0.45 * np.sin(y) ** 2)
    weft = np.clip(np.sin(y * 0.5) ** 2, 0.0, 1.0) * (0.55 + 0.45 * np.sin(x) ** 2)
    warp_ply = 0.5 + 0.5 * np.sin(x * 2.0)
    weft_ply = 0.5 + 0.5 * np.sin(y * 2.0)
    weave_h = parity * (warp * 0.84 + warp_ply * 0.16) + (1.0 - parity) * (weft * 0.84 + weft_ply * 0.16)

    macro = _periodic_fbm(size, size, [(4, 4, 0.48), (8, 8, 0.30), (16, 16, 0.22)], seed=seed)
    micro = _periodic_fbm(size, size, [(48, 48, 0.60), (96, 96, 0.40)], seed=seed + 17)
    dust = _periodic_fbm(size, size, [(6, 6, 0.45), (14, 14, 0.35), (32, 32, 0.20)], seed=seed + 53)
    h = (weave_h * 0.62 + macro * 0.24 + micro * 0.14).astype(np.float32)

    c_base = _hex_to_rgb01(base_hex)
    c_val = _hex_to_rgb01(valley_hex)
    c_dust = _hex_to_rgb01(dust_hex)

    t_weave = np.clip(weave_h, 0.0, 1.0)[:, :, None]
    col = c_val * (1.0 - t_weave) + c_base * t_weave
    col *= (0.91 + 0.16 * h[:, :, None])
    dust_m = np.clip((dust - 0.46) * 1.35, 0.0, 0.22)[:, :, None]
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
    yy = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[None, :]
    band = (np.floor(xx * 8.0).astype(np.int32) & 1) * 2.0 - 1.0
    twill = 0.5 + 0.5 * np.sin(2.0 * np.pi * (ribs_y * yy + band * ribs_x * xx * 0.5))
    warp_cord = 0.5 + 0.5 * np.sin(2.0 * np.pi * (ribs_x * 2.0 * xx))
    selvedge = 0.5 + 0.5 * np.cos(2.0 * np.pi * (ribs_y * 0.25 * yy))
    weave = (twill * 0.62 + warp_cord * 0.28 + selvedge * 0.10).astype(np.float32)

    macro = _periodic_fbm(size, size, [(4, 4, 0.55), (12, 12, 0.30), (24, 24, 0.15)], seed=seed)
    dust = _periodic_fbm(size, size, [(8, 8, 0.50), (20, 20, 0.30), (48, 48, 0.20)], seed=seed + 31)
    h = (weave * 0.72 + macro * 0.28).astype(np.float32)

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


def save_elastic_set(prefix: str, size: int, seed: int) -> dict:
    """Knitted ribbed charcoal-black heavy elastic webbing for the 4-shell carrier & bail cord."""
    yy = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[None, :]
    v_rib = 0.5 + 0.5 * np.sin(2.0 * np.pi * 64.0 * xx)
    h_stitch = 0.5 + 0.5 * np.sin(2.0 * np.pi * 128.0 * yy + 0.8 * np.sin(2.0 * np.pi * 64.0 * xx))
    weave = (v_rib * 0.64 + h_stitch * 0.36).astype(np.float32)
    wear = _periodic_fbm(size, size, [(6, 6, 0.5), (16, 16, 0.3), (40, 40, 0.2)], seed=seed)
    h = (weave * 0.78 + wear * 0.22).astype(np.float32)

    c_base = _hex_to_rgb01("#202224")
    c_val = _hex_to_rgb01("#111214")
    c_dust = _hex_to_rgb01("#323538")
    t_w = np.clip(weave, 0.0, 1.0)[:, :, None]
    col = c_val * (1.0 - t_w) + c_base * t_w
    dm = np.clip((wear - 0.52) * 1.2, 0.0, 0.16)[:, :, None]
    col = col * (1.0 - dm) + c_dust * dm

    alb = np.clip(col * 255.0 + 0.5, 0, 255).astype(np.uint8)
    nrm = _height_to_opengl_normal(h, strength=2.9)
    rgh_f = np.clip(0.78 + 0.12 * (0.55 * (1.0 - weave) + 0.45 * wear), 0.06, 0.95)
    rgh = np.clip(rgh_f * 255.0 + 0.5, 0, 255).astype(np.uint8)

    _write_png_rgb_u8(OUT_DIR / f"{prefix}_albedo.png", alb)
    _write_png_rgb_u8(OUT_DIR / f"{prefix}_normal.png", nrm)
    _write_png_gray_u8(OUT_DIR / f"{prefix}_roughness.png", rgh)
    return _stats(prefix, nrm, rgh, alb)


def save_shell_crimson_set(prefix: str, size: int, seed: int) -> dict:
    """Crimson-red extruded fluted 12-gauge shotgun hull HDPE polymer (#7A1C1C-#962424)."""
    xx = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[None, :]
    flute = 0.5 + 0.5 * np.sin(2.0 * np.pi * 48.0 * xx)
    fine_ext = _periodic_fbm(size, size, [(4, 64, 0.45), (12, 128, 0.35), (24, 24, 0.20)], seed=seed)
    scuff = _periodic_fbm(size, size, [(8, 8, 0.45), (24, 24, 0.35), (64, 64, 0.20)], seed=seed + 19)
    h = (flute * 0.55 + fine_ext * 0.27 + scuff * 0.18).astype(np.float32)

    c_hi = _hex_to_rgb01("#9A2525")
    c_lo = _hex_to_rgb01("#721818")
    c_scuff = _hex_to_rgb01("#AB3A34")
    tf = np.clip(flute * 0.72 + fine_ext * 0.28, 0.0, 1.0)[:, :, None]
    col = c_lo * (1.0 - tf) + c_hi * tf
    sm = np.clip((scuff - 0.58) * 1.4, 0.0, 0.20)[:, :, None]
    col = col * (1.0 - sm) + c_scuff * sm

    alb = np.clip(col * 255.0 + 0.5, 0, 255).astype(np.uint8)
    nrm = _height_to_opengl_normal(h, strength=2.2)
    rgh_f = np.clip(0.32 + 0.16 * (0.45 * (1.0 - flute) + 0.55 * scuff), 0.06, 0.75)
    rgh = np.clip(rgh_f * 255.0 + 0.5, 0, 255).astype(np.uint8)

    _write_png_rgb_u8(OUT_DIR / f"{prefix}_albedo.png", alb)
    _write_png_rgb_u8(OUT_DIR / f"{prefix}_normal.png", nrm)
    _write_png_gray_u8(OUT_DIR / f"{prefix}_roughness.png", rgh)
    return _stats(prefix, nrm, rgh, alb)


def save_shell_brass_set(prefix: str, size: int, seed: int) -> dict:
    """Gleaming brushed/lightly-tarnished 12-gauge brass head (#C9A44C, metallic=0.92, r~0.24)."""
    brush = _periodic_fbm(size, size, [(96, 6, 0.52), (48, 12, 0.30), (16, 16, 0.18)], seed=seed)
    tarnish = _periodic_fbm(size, size, [(6, 6, 0.50), (16, 16, 0.35), (36, 36, 0.15)], seed=seed + 41)
    h = (brush * 0.76 + tarnish * 0.24).astype(np.float32)

    c_base = _hex_to_rgb01("#CFA94E")
    c_hi = _hex_to_rgb01("#DFBF69")
    c_pat = _hex_to_rgb01("#99772E")
    col = c_base * (1.0 - 0.35 * brush[:, :, None]) + c_hi * (0.35 * brush[:, :, None])
    pm = np.clip((tarnish - 0.54) * 1.4, 0.0, 0.34)[:, :, None]
    col = col * (1.0 - pm) + c_pat * pm

    alb = np.clip(col * 255.0 + 0.5, 0, 255).astype(np.uint8)
    nrm = _height_to_opengl_normal(h, strength=1.25)
    rgh_f = np.clip(0.18 + 0.12 * (0.45 * (1.0 - brush) + 0.55 * tarnish), 0.10, 0.52)
    rgh = np.clip(rgh_f * 255.0 + 0.5, 0, 255).astype(np.uint8)

    _write_png_rgb_u8(OUT_DIR / f"{prefix}_albedo.png", alb)
    _write_png_rgb_u8(OUT_DIR / f"{prefix}_normal.png", nrm)
    _write_png_gray_u8(OUT_DIR / f"{prefix}_roughness.png", rgh)
    return _stats(prefix, nrm, rgh, alb)


def save_polymer_set(prefix: str, size: int, base_hex: str, scuff_hex: str, r_lo: float, r_hi: float, seed: int) -> dict:
    stipple = _periodic_fbm(size, size, [(32, 32, 0.25), (64, 64, 0.40), (128, 128, 0.35)], seed=seed)
    scuff = _periodic_fbm(size, size, [(6, 6, 0.50), (16, 16, 0.35), (40, 40, 0.15)], seed=seed + 29)
    h = (stipple * 0.72 + scuff * 0.28).astype(np.float32)

    c_base = _hex_to_rgb01(base_hex)
    c_scuff = _hex_to_rgb01(scuff_hex)
    m = np.clip((scuff - 0.52) * 1.35, 0.0, 0.28)[:, :, None]
    col = c_base * (0.94 + 0.14 * stipple[:, :, None])
    col = col * (1.0 - m) + c_scuff * m

    alb = np.clip(col * 255.0 + 0.5, 0, 255).astype(np.uint8)
    nrm = _height_to_opengl_normal(h, strength=1.85)
    rgh_f = np.clip(r_lo + (r_hi - r_lo) * (0.6 * stipple + 0.4 * (1.0 - scuff)), 0.06, 0.85)
    rgh = np.clip(rgh_f * 255.0 + 0.5, 0, 255).astype(np.uint8)

    _write_png_rgb_u8(OUT_DIR / f"{prefix}_albedo.png", alb)
    _write_png_rgb_u8(OUT_DIR / f"{prefix}_normal.png", nrm)
    _write_png_gray_u8(OUT_DIR / f"{prefix}_roughness.png", rgh)
    return _stats(prefix, nrm, rgh, alb)


def save_gunmetal_set(prefix: str, size: int, base_hex: str, seed: int) -> dict:
    streak = _periodic_fbm(size, size, [(48, 4, 0.50), (96, 8, 0.35), (16, 16, 0.15)], seed=seed)
    c_base = _hex_to_rgb01(base_hex)
    col = c_base * (0.86 + 0.28 * streak[:, :, None])
    alb = np.clip(col * 255.0 + 0.5, 0, 255).astype(np.uint8)
    nrm = _height_to_opengl_normal(streak, strength=1.35)
    rgh_f = np.clip(0.27 + 0.14 * (1.0 - streak), 0.12, 0.65)
    rgh = np.clip(rgh_f * 255.0 + 0.5, 0, 255).astype(np.uint8)

    _write_png_rgb_u8(OUT_DIR / f"{prefix}_albedo.png", alb)
    _write_png_rgb_u8(OUT_DIR / f"{prefix}_normal.png", nrm)
    _write_png_gray_u8(OUT_DIR / f"{prefix}_roughness.png", rgh)
    return _stats(prefix, nrm, rgh, alb)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = [
        save_cordura_set(
            "cordura_olive", 2048,
            base_hex="#4C5240", valley_hex="#303529", dust_hex="#606351",
            weave_cells=192, normal_strength=2.9, r_lo=0.77, r_hi=0.90, seed=601,
        ),
        save_webbing_set(
            "webbing_olive_duty", 1024,
            base_hex="#3E4337", valley_hex="#252921", dust_hex="#54584B",
            ribs_x=48, ribs_y=64, normal_strength=3.2, r_lo=0.79, r_hi=0.91, seed=613,
        ),
        save_elastic_set("elastic_charcoal", 1024, seed=627),
        save_shell_crimson_set("shell_crimson", 1024, seed=641),
        save_shell_brass_set("shell_brass", 1024, seed=659),
        save_polymer_set(
            "polymer_buckle_black", 1024,
            base_hex="#1B1D20", scuff_hex="#323539", r_lo=0.44, r_hi=0.58, seed=673,
        ),
        save_gunmetal_set("grommet_gunmetal", 512, base_hex="#656861", seed=683),
        save_polymer_set(
            "decon_matte_dark", 512,
            base_hex="#25282A", scuff_hex="#3B3E41", r_lo=0.40, r_hi=0.54, seed=691,
        ),
    ]
    stats_path = PART_DIR / "_texture_generation_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    for s in stats:
        print(
            f"[tex] {s['set']} ({s['shape'][0]}px): nrm_mean={s['normal_mean_rgb']} "
            f"rgh={s['roughness_range']} alb={s['albedo_hex_mean']}"
        )


if __name__ == "__main__":
    main()
