"""Generate seamless PBR texture sets for Wave 2B Part 04 (04_harness_canisters)
of Character #02 Elena 'Sentry' Vance (1.740 m CBRN Tactical Engineer).

Runs with Blender's bundled Python 3.13 (NumPy 2.x, pure stdlib PNG writer — zero Blender lock):
  /home/antigravity/tools/blender5/5.3/python/bin/python3.13 \
      assets_src/elena_vance_aaa/parts/04_harness_canisters/generate_textures.py

Texture sets written to textures/ (all OpenGL +Y tangent-space normals, roughness >= 0.045):
  1. canister_steel_{albedo,normal,roughness}.png (2048x2048):
     - Brushed stainless pressurized steel (#8B9095 with subtle handling patina & wear).
     - Circumferential horizontal brush grooves + subtle vertical scuffs, roughness [0.28, 0.39] (mean ~0.33).
  2. canister_yellow_band_{albedo,normal,roughness}.png (1024x1024):
     - Weathered industrial hazard yellow (#A88534, matching refs/back.jpg & Part 02 piping).
     - Fine edge scuff chips revealing dark steel beneath, matte-satin enamel roughness [0.44, 0.58].
  3. harness_olive_cordura_{albedo,normal,roughness}.png (2048x2048):
     - Weathered olive-drab 1000D Cordura / nylon pack cloth (#4A503E).
     - Dense basketweave + subtle dirt/creases, matte roughness [0.74, 0.88].
  4. harness_olive_trim_{albedo,normal,roughness}.png (1024x1024):
     - Darker olive-drab ribbed MOLLE/webbing tape (#3B4031), tight strap ridges, roughness [0.72, 0.86].
  5. valve_dark_steel_{albedo,normal,roughness}.png (1024x1024):
     - Machined dark gunmetal/steel (#2C3032) with radial lathe grooves, roughness [0.30, 0.44].
  6. buckle_acetal_black_{albedo,normal,roughness}.png (512x512):
     - Matte-black acetal polymer (#1E1F1E) with micro-stippled mold grain, roughness [0.42, 0.54].
  7. hose_rubber_black_{albedo,normal,roughness}.png (512x512):
     - Reinforced matte-black rubber pressure hose (#191B1C) with faint diagonal braid, roughness [0.58, 0.72].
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
    dh_du = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * (0.5 * strength)
    dh_dv = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) * (0.5 * strength)
    nx = -dh_du
    ny = -dh_dv
    nz = np.ones_like(height, dtype=np.float32)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    rgb = np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1)
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def _stats(name: str, alb: np.ndarray, rgh: np.ndarray, nrm: np.ndarray) -> dict:
    na = nrm.astype(np.float32)
    return {
        "name": name,
        "resolution": [int(alb.shape[1]), int(alb.shape[0])],
        "albedo_mean_srgb": [round(float(alb[:, :, c].mean()), 2) for c in range(3)],
        "roughness_range": [round(float(rgh.min() / 255.0), 4), round(float(rgh.max() / 255.0), 4)],
        "roughness_mean": round(float(rgh.mean() / 255.0), 4),
        "normal_stats": {
            "mean_R": round(float(na[:, :, 0].mean()), 3),
            "mean_G": round(float(na[:, :, 1].mean()), 3),
            "mean_B": round(float(na[:, :, 2].mean()), 3),
            "std_R": round(float(na[:, :, 0].std()), 3),
            "std_G": round(float(na[:, :, 1].std()), 3),
            "std_B": round(float(na[:, :, 2].std()), 3),
        },
    }


def _save_set(prefix: str, alb_01: np.ndarray, rgh_01: np.ndarray, hgt: np.ndarray, nrm_strength: float) -> dict:
    alb_u8 = np.clip(np.round(alb_01 * 255.0), 0, 255).astype(np.uint8)
    rgh_u8 = np.clip(np.round(np.clip(rgh_01, 0.045, 1.0) * 255.0), 0, 255).astype(np.uint8)
    nrm_u8 = _height_to_opengl_normal(hgt, nrm_strength)
    _write_png_rgb_u8(OUT_DIR / f"{prefix}_albedo.png", alb_u8)
    _write_png_gray_u8(OUT_DIR / f"{prefix}_roughness.png", rgh_u8)
    _write_png_rgb_u8(OUT_DIR / f"{prefix}_normal.png", nrm_u8)
    return _stats(prefix, alb_u8, rgh_u8, nrm_u8)


def build_canister_steel(res: int = 2048) -> dict:
    # Anisotropic circumferential brush lines (high frequency in Y/Z, long streaks in X/around)
    brush_fine = _periodic_fbm(res, res, [(512, 8, 0.45), (256, 12, 0.30), (128, 16, 0.15), (64, 8, 0.10)], seed=401)
    brush_band = _periodic_fbm(res, res, [(96, 4, 0.55), (48, 4, 0.30), (24, 2, 0.15)], seed=402)
    patina = _periodic_fbm(res, res, [(6, 6, 0.35), (14, 14, 0.30), (32, 32, 0.20), (80, 80, 0.15)], seed=403)
    pitting = _periodic_fbm(res, res, [(128, 128, 0.50), (256, 256, 0.50)], seed=404)
    # Subtle vertical handling scratches (stretched vertically, sparse threshold)
    scratches_raw = _periodic_fbm(res, res, [(8, 256, 0.55), (16, 512, 0.45)], seed=405)
    scratches = np.clip((scratches_raw - 0.72) / 0.22, 0.0, 1.0)
    scuffs_raw = _periodic_fbm(res, res, [(24, 24, 0.40), (64, 64, 0.35), (180, 180, 0.25)], seed=406)
    grime = np.clip((patina - 0.46) * 2.1, 0.0, 1.0) * 0.65 + np.clip((scuffs_raw - 0.58) * 2.0, 0.0, 1.0) * 0.35

    c_hi = _hex_to_rgb01("#9A9FA3")
    c_mid = _hex_to_rgb01("#7E8387")
    c_grime = _hex_to_rgb01("#4D5150")
    c_scratch = _hex_to_rgb01("#B4B8BC")

    alb = c_mid[None, None, :] + (c_hi - c_mid)[None, None, :] * (0.45 * brush_band + 0.55 * brush_fine)[:, :, None]
    alb = alb * (1.0 - 0.46 * grime[:, :, None]) + c_grime[None, None, :] * (0.46 * grime[:, :, None])
    alb = alb * (1.0 - 0.35 * scratches[:, :, None]) + c_scratch[None, None, :] * (0.35 * scratches[:, :, None])
    # Subtle darker pit specks like weathered industrial tanks in refs/back.jpg
    pits = np.clip((pitting - 0.76) * 3.8, 0.0, 1.0)
    alb *= (1.0 - 0.28 * pits[:, :, None])

    # Roughness centered right in [0.28, 0.39] (mean ~0.33, matching brief 0.30-0.36)
    rgh = 0.295 + 0.055 * (1.0 - brush_fine) + 0.048 * grime - 0.030 * scratches + 0.025 * pits
    rgh = np.clip(rgh, 0.27, 0.42)

    hgt = 0.52 * brush_fine + 0.24 * brush_band - 0.22 * scratches - 0.18 * pits + 0.08 * patina
    return _save_set("canister_steel", alb, rgh, hgt, nrm_strength=1.45)


def build_canister_yellow_band(res: int = 1024) -> dict:
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    v = yy / res

    grain = _periodic_fbm(res, res, [(64, 64, 0.40), (160, 160, 0.35), (320, 320, 0.25)], seed=411)
    weath = _periodic_fbm(res, res, [(6, 10, 0.40), (18, 28, 0.35), (48, 72, 0.25)], seed=412)
    chips_raw = _periodic_fbm(res, res, [(20, 48, 0.40), (56, 128, 0.35), (140, 260, 0.25)], seed=413)
    # Stronger edge scuffing near v=0 and v=1 (band edges!)
    edge_dist = np.minimum(v, 1.0 - v)
    edge_mask = np.clip((0.14 - edge_dist) / 0.14, 0.0, 1.0)
    chips = np.clip((chips_raw + 0.18 * edge_mask - 0.72) / 0.14, 0.0, 1.0)

    c_yel_hi = _hex_to_rgb01("#BD983D")
    c_yel_mid = _hex_to_rgb01("#A88534")
    c_yel_lo = _hex_to_rgb01("#886B27")
    c_chip = _hex_to_rgb01("#5C6063")

    t = np.clip(0.55 * weath + 0.45 * grain, 0.0, 1.0)
    alb = c_yel_lo[None, None, :] * (1.0 - t[:, :, None]) + c_yel_hi[None, None, :] * t[:, :, None]
    # Anchor mean close to #A88534
    alb = 0.55 * alb + 0.45 * c_yel_mid[None, None, :]
    alb = alb * (1.0 - 0.22 * np.clip((weath - 0.52) * 2.2, 0.0, 1.0)[:, :, None])
    alb = alb * (1.0 - 0.75 * chips[:, :, None]) + c_chip[None, None, :] * (0.75 * chips[:, :, None])

    rgh = 0.45 + 0.10 * weath + 0.05 * grain - 0.11 * chips
    rgh = np.clip(rgh, 0.36, 0.60)
    hgt = 0.35 * grain + 0.15 * weath - 0.65 * chips
    return _save_set("canister_yellow_band", alb, rgh, hgt, nrm_strength=1.5)


def build_olive_cordura(res: int = 2048) -> dict:
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = xx / res
    v = yy / res

    # Crisp 1000D Cordura basketweave (256 cells -> 8 px/cell, zero Nyquist aliasing!)
    cells = 256.0
    wu = 0.5 + 0.5 * np.cos(2.0 * math.pi * u * cells)
    wv = 0.5 + 0.5 * np.cos(2.0 * math.pi * v * cells)
    checker = ((np.floor(u * cells) + np.floor(v * cells)) % 2.0)
    weave = np.where(checker > 0.5, wu * 0.78 + (1.0 - wv) * 0.22, wv * 0.78 + (1.0 - wu) * 0.22)
    macro = _periodic_fbm(res, res, [(6, 6, 0.35), (14, 14, 0.30), (36, 36, 0.20), (84, 84, 0.15)], seed=421)
    dust = np.clip((macro - 0.52) * 1.8, 0.0, 1.0)

    c_lo = _hex_to_rgb01("#3E4333")
    c_mid = _hex_to_rgb01("#4A503E")
    c_hi = _hex_to_rgb01("#59604B")
    c_dust = _hex_to_rgb01("#666858")

    t = np.clip(0.50 * weave + 0.50 * macro, 0.0, 1.0)
    alb = c_lo[None, None, :] * (1.0 - t[:, :, None]) + c_hi[None, None, :] * t[:, :, None]
    alb = 0.55 * alb + 0.45 * c_mid[None, None, :]
    alb = alb * (1.0 - 0.24 * dust[:, :, None]) + c_dust[None, None, :] * (0.24 * dust[:, :, None])

    rgh = 0.76 + 0.08 * (1.0 - weave) + 0.06 * dust
    rgh = np.clip(rgh, 0.72, 0.90)
    hgt = 0.78 * weave + 0.22 * macro
    return _save_set("harness_olive_cordura", alb, rgh, hgt, nrm_strength=2.2)


def build_olive_trim(res: int = 1024) -> dict:
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = xx / res
    v = yy / res

    # Tight directional ribbed 1-inch nylon webbing
    rib_u = 0.5 + 0.5 * np.cos(2.0 * math.pi * u * 128.0)
    rib_v = 0.5 + 0.5 * np.cos(2.0 * math.pi * (v * 64.0 + 0.35 * np.sin(2.0 * math.pi * u * 128.0)))
    weave = 0.68 * rib_u + 0.32 * rib_v
    macro = _periodic_fbm(res, res, [(6, 6, 0.40), (16, 16, 0.35), (48, 48, 0.25)], seed=431)

    c_lo = _hex_to_rgb01("#313629")
    c_mid = _hex_to_rgb01("#3B4031")
    c_hi = _hex_to_rgb01("#4B513F")
    alb = c_lo[None, None, :] * (1.0 - weave[:, :, None]) + c_hi[None, None, :] * weave[:, :, None]
    alb = 0.52 * alb + 0.48 * c_mid[None, None, :] + (macro[:, :, None] - 0.5) * 0.06

    rgh = np.clip(0.73 + 0.11 * (1.0 - weave) + 0.04 * macro, 0.70, 0.88)
    hgt = 0.82 * weave + 0.18 * macro
    return _save_set("harness_olive_trim", alb, rgh, hgt, nrm_strength=2.4)


def build_valve_dark_steel(res: int = 1024) -> dict:
    lathe = _periodic_fbm(res, res, [(256, 6, 0.55), (128, 8, 0.30), (64, 8, 0.15)], seed=441)
    wear = _periodic_fbm(res, res, [(12, 12, 0.40), (36, 36, 0.35), (96, 96, 0.25)], seed=442)
    c_lo = _hex_to_rgb01("#232628")
    c_mid = _hex_to_rgb01("#2C3032")
    c_hi = _hex_to_rgb01("#464B4F")
    alb = c_lo[None, None, :] * (1.0 - lathe[:, :, None]) + c_hi[None, None, :] * (0.60 * lathe + 0.40 * wear)[:, :, None]
    alb = 0.50 * alb + 0.50 * c_mid[None, None, :]

    rgh = np.clip(0.31 + 0.09 * (1.0 - lathe) + 0.06 * wear, 0.28, 0.46)
    hgt = 0.75 * lathe + 0.25 * wear
    return _save_set("valve_dark_steel", alb, rgh, hgt, nrm_strength=1.6)


def build_buckle_acetal(res: int = 512) -> dict:
    stipple = _periodic_fbm(res, res, [(64, 64, 0.45), (128, 128, 0.35), (256, 256, 0.20)], seed=451)
    rub = _periodic_fbm(res, res, [(8, 8, 0.50), (20, 20, 0.50)], seed=452)
    c_lo = _hex_to_rgb01("#161717")
    c_hi = _hex_to_rgb01("#292B2A")
    alb = c_lo[None, None, :] * (1.0 - rub[:, :, None]) + c_hi[None, None, :] * (0.65 * rub + 0.35 * stipple)[:, :, None]
    rgh = np.clip(0.42 + 0.11 * stipple - 0.04 * rub, 0.38, 0.56)
    hgt = 0.80 * stipple + 0.20 * rub
    return _save_set("buckle_acetal_black", alb, rgh, hgt, nrm_strength=1.2)


def build_hose_rubber(res: int = 512) -> dict:
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = xx / res
    v = yy / res
    braid_a = 0.5 + 0.5 * np.cos(2.0 * math.pi * (u * 32.0 + v * 32.0))
    braid_b = 0.5 + 0.5 * np.cos(2.0 * math.pi * (u * 32.0 - v * 32.0))
    braid = 0.5 * (braid_a + braid_b)
    grain = _periodic_fbm(res, res, [(32, 32, 0.45), (96, 96, 0.35), (180, 180, 0.20)], seed=461)

    c_lo = _hex_to_rgb01("#141516")
    c_hi = _hex_to_rgb01("#252728")
    alb = c_lo[None, None, :] * (1.0 - grain[:, :, None]) + c_hi[None, None, :] * (0.55 * grain + 0.45 * braid)[:, :, None]
    rgh = np.clip(0.58 + 0.12 * grain + 0.04 * (1.0 - braid), 0.54, 0.74)
    hgt = 0.55 * braid + 0.45 * grain
    return _save_set("hose_rubber_black", alb, rgh, hgt, nrm_strength=1.5)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = {
        "part": "04_harness_canisters",
        "textures": [
            build_canister_steel(2048),
            build_canister_yellow_band(1024),
            build_olive_cordura(2048),
            build_olive_trim(1024),
            build_valve_dark_steel(1024),
            build_buckle_acetal(512),
            build_hose_rubber(512),
        ],
    }
    stats_path = PART_DIR / "_texture_generation_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2) + "\n")
    print(f"[tex] Wrote {len(stats['textures'])} PBR texture sets to {OUT_DIR}")
    for t in stats["textures"]:
        print(
            f"  - {t['name']} {t['resolution']}: albedo={t['albedo_mean_srgb']} "
            f"rgh={t['roughness_mean']} ({t['roughness_range']}) "
            f"nrm_B={t['normal_stats']['mean_B']}"
        )


if __name__ == "__main__":
    main()
