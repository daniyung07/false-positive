#!/usr/bin/env python3
"""Generate seamless periodic procedural PBR textures for #04 Dr. Talia 'Doc' Lin hazmat boots.

Palette locked to assets_src/talia_lin_aaa/blueprint.json & refs/{front,three_quarter,left_profile,back}.jpg:
  - boot_cover_muddy_tyvek   (#A8A59C): crinkled soiled off-white spunbond DuPont Tyvek overboot cover
  - tyvek_suit_grime_mud     (#68645B -> #4E483C): heavy organic field mud splatters & rubbed-in grime
  - boot_vibram_sole_charcoal(#3C362B): rugged vulcanized charcoal-olive Vibram lug outsole w/ packed mud
  - elastic_ankle_band       (#8E8A80): gathered soiled elasticated ankle-top casing band

All outputs: seamless periodic, OpenGL +Y tangent normals (mean_B > 205, mean_R/G ~ 128),
roughness strictly in [0.68, 0.94] (authentic matte Tyvek / dried mud / vulcanized rubber, zero plastic sheen).
Pure NumPy + stdlib PNG writer.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "textures"


def _write_png(path: Path, arr: np.ndarray) -> None:
    """Write uint8 array (H, W) grayscale or (H, W, 3) RGB as PNG."""
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    if arr.ndim == 2:
        h, w = arr.shape
        color_type = 0
        raw = np.concatenate([np.zeros((h, 1), dtype=np.uint8), arr], axis=1).tobytes()
    elif arr.ndim == 3 and arr.shape[2] == 3:
        h, w, _ = arr.shape
        color_type = 2
        raw = np.concatenate([np.zeros((h, 1), dtype=np.uint8), arr.reshape(h, w * 3)], axis=1).tobytes()
    else:
        raise ValueError(f"Unsupported shape: {arr.shape}")

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    idat = zlib.compress(raw, level=6)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    path.write_bytes(png)


def periodic_value_noise(res: int, freq: int, rng: np.random.Generator) -> np.ndarray:
    grid = rng.random((freq, freq), dtype=np.float32)
    ys = (np.arange(res, dtype=np.float32) * freq) / res
    xs = (np.arange(res, dtype=np.float32) * freq) / res
    yi = np.floor(ys).astype(np.int32)
    xi = np.floor(xs).astype(np.int32)
    yf = ys - yi
    xf = xs - xi
    uy = yf * yf * yf * (yf * (yf * 6.0 - 15.0) + 10.0)
    ux = xf * xf * xf * (xf * (xf * 6.0 - 15.0) + 10.0)
    y0 = yi % freq
    y1 = (yi + 1) % freq
    x0 = xi % freq
    x1 = (xi + 1) % freq

    v00 = grid[np.ix_(y0, x0)]
    v10 = grid[np.ix_(y0, x1)]
    v01 = grid[np.ix_(y1, x0)]
    v11 = grid[np.ix_(y1, x1)]
    a = v00 * (1.0 - ux[None, :]) + v10 * ux[None, :]
    b = v01 * (1.0 - ux[None, :]) + v11 * ux[None, :]
    return a * (1.0 - uy[:, None]) + b * uy[:, None]


def periodic_fbm(res: int, base_freq: int, octaves: int, seed: int, persistence: float = 0.55) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acc = np.zeros((res, res), dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0
    freq = base_freq
    for _ in range(octaves):
        if freq > res:
            break
        acc += periodic_value_noise(res, freq, rng) * amp
        amp_sum += amp
        amp *= persistence
        freq *= 2
    return np.clip(acc / max(amp_sum, 1e-6), 0.0, 1.0)


def periodic_ridged_fbm(res: int, base_freq: int, octaves: int, seed: int, persistence: float = 0.56) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acc = np.zeros((res, res), dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0
    freq = base_freq
    for _ in range(octaves):
        if freq > res:
            break
        n = periodic_value_noise(res, freq, rng)
        r = 1.0 - np.abs(n * 2.0 - 1.0)
        acc += (r * r) * amp
        amp_sum += amp
        amp *= persistence
        freq *= 2
    return np.clip(acc / max(amp_sum, 1e-6), 0.0, 1.0)


def periodic_voronoi_crinkle(res: int, cells: int, seed: int, jitter: float = 0.84) -> tuple[np.ndarray, np.ndarray]:
    """Periodic 2D Voronoi returning (edge_dist [0..1], facet_tilt [0..1]) for papery Tyvek crinkles.

    edge_dist = (d2 - d1) captures sharp angular paper crease lines between polygonal facets;
    facet_tilt gives each cell a slight random tilt/height so facets catch raking studio light like Tyvek!
    """
    rng = np.random.default_rng(seed)
    px = rng.uniform(0.5 - 0.5 * jitter, 0.5 + 0.5 * jitter, (cells, cells)).astype(np.float32)
    py = rng.uniform(0.5 - 0.5 * jitter, 0.5 + 0.5 * jitter, (cells, cells)).astype(np.float32)
    # Random per-cell plane tilt and base elevation for faceted paper-sheet feel
    cell_h = rng.uniform(0.25, 0.85, (cells, cells)).astype(np.float32)
    cell_gx = rng.uniform(-0.35, 0.35, (cells, cells)).astype(np.float32)
    cell_gy = rng.uniform(-0.35, 0.35, (cells, cells)).astype(np.float32)

    u = (np.arange(res, dtype=np.float32) * cells) / res
    v = (np.arange(res, dtype=np.float32) * cells) / res
    uu, vv = np.meshgrid(u, v)
    iu = np.floor(uu).astype(np.int32)
    iv = np.floor(vv).astype(np.int32)
    fu = uu - iu
    fv = vv - iv

    d1 = np.full((res, res), 1e9, dtype=np.float32)
    d2 = np.full((res, res), 1e9, dtype=np.float32)
    best_h = np.zeros((res, res), dtype=np.float32)

    for dy in (-1, 0, 1):
        ny = (iv + dy) % cells
        for dx in (-1, 0, 1):
            nx = (iu + dx) % cells
            rx = (dx + px[ny, nx]) - fu
            ry = (dy + py[ny, nx]) - fv
            dist = np.sqrt(rx * rx + ry * ry + 1e-10)
            closer1 = dist < d1
            d2 = np.where(closer1, d1, np.minimum(d2, dist))
            h_cand = cell_h[ny, nx] + cell_gx[ny, nx] * rx + cell_gy[ny, nx] * ry
            best_h = np.where(closer1, h_cand, best_h)
            d1 = np.where(closer1, dist, d1)

    edge = np.clip((d2 - d1) * 1.45, 0.0, 1.0)
    # Soften facet boundary transition slightly so normal map has crisp paper folds without pixel aliasing
    facet_raw = np.clip(best_h, 0.0, 1.0)
    facet = 0.50 * facet_raw + 0.50 * np.sqrt(np.clip(edge, 0.0, 1.0))
    return edge, np.clip(facet, 0.0, 1.0)


def periodic_blur_box(arr: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return arr
    tmp = np.zeros_like(arr, dtype=np.float32)
    k = 2 * radius + 1
    for dx in range(-radius, radius + 1):
        tmp += np.roll(arr, dx, axis=1)
    tmp /= k
    out = np.zeros_like(arr, dtype=np.float32)
    for dy in range(-radius, radius + 1):
        out += np.roll(tmp, dy, axis=0)
    return out / k


def periodic_blur_x(arr: np.ndarray, radius: int) -> np.ndarray:
    out = np.zeros_like(arr, dtype=np.float32)
    k = 2 * radius + 1
    for dx in range(-radius, radius + 1):
        out += np.roll(arr, dx, axis=1)
    return out / k


def periodic_blur_diag(arr: np.ndarray, radius: int, dy_sign: int = 1) -> np.ndarray:
    out = np.zeros_like(arr, dtype=np.float32)
    k = 2 * radius + 1
    for d in range(-radius, radius + 1):
        out += np.roll(np.roll(arr, d, axis=1), d * dy_sign, axis=0)
    return out / k


def height_to_normal_gl(height: np.ndarray, strength: float) -> np.ndarray:
    """Convert periodic heightfield [0,1] to OpenGL (+Y up) tangent-space normal RGB uint8."""
    dh_dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    dh_dy = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) * 0.5 * strength
    nx = -dh_dx
    ny = -dh_dy
    nz = np.ones_like(height, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([
        (nx * inv_len * 0.5 + 0.5) * 255.0,
        (ny * inv_len * 0.5 + 0.5) * 255.0,
        (nz * inv_len * 0.5 + 0.5) * 255.0,
    ], axis=-1)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def _clamp_rgh_u8(r: np.ndarray, lo: float = 0.68, hi: float = 0.94) -> np.ndarray:
    return np.clip(
        np.round(np.clip(r, lo, hi) * 255.0),
        int(np.ceil(lo * 255.0)),
        int(np.floor(hi * 255.0)),
    ).astype(np.uint8)


def _stats(name: str, alb: np.ndarray, nrm: np.ndarray, rgh: np.ndarray) -> None:
    print(
        f"[{name}] alb_mean={alb.mean(axis=(0,1)).round(1)} "
        f"nrm_mean={nrm.mean(axis=(0,1)).round(1)} nrm_std={nrm.std(axis=(0,1)).round(1)} "
        f"rgh=[{rgh.min()/255:.3f}, {rgh.max()/255:.3f}] mean={rgh.mean()/255:.3f}"
    )


def _periodic_paper_crumple(res: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate authentic seamless crumpled DuPont Tyvek paper heightfield + crease mask.

    Uses domain-warped periodic intersecting straight-ish fold lines & tilted planar facets
    (real crumpled parchment/Tyvek geometry — ZERO cellular cobblestone Voronoi artifacts!).
    """
    rng = np.random.default_rng(seed)
    u = np.arange(res, dtype=np.float32) / res
    v = np.arange(res, dtype=np.float32) / res
    uu, vv = np.meshgrid(u, v)

    # Gentle organic domain warp so paper fold lines bend slightly over curved cloth
    wx = (periodic_fbm(res, 4, 3, seed=seed + 11, persistence=0.52) - 0.5) * 0.14
    wy = (periodic_fbm(res, 4, 3, seed=seed + 12, persistence=0.52) - 0.5) * 0.14
    u_w = uu + wx
    v_w = vv + wy

    # Superimpose periodic intersecting fold creases across 3 scales (macro, meso, micro paper creases)
    height = np.zeros((res, res), dtype=np.float32)
    creases = np.zeros((res, res), dtype=np.float32)

    # Wavevector pools (integer (kx, ky) guarantees exact periodic tiling!)
    pools = [
        # Macro crumpled sheet facets (long crisp folds across the boot cover)
        (14, [(2, 1), (1, 2), (3, -1), (2, -3), (1, -2), (3, 2), (4, -1), (1, 4), (3, -2), (2, 3), (4, 1), (1, -3)], 1.00, 0.24),
        # Meso crinkles (secondary paper crumple folds)
        (18, [(5, 2), (2, 6), (6, -3), (4, -5), (7, 1), (3, 7), (5, -4), (6, 4), (2, -7), (8, -2), (4, 7), (7, -5)], 0.58, 0.30),
        # Fine micro-crinkles (crisp spunbond sheet buckling)
        (16, [(11, 4), (5, 12), (13, -6), (9, -11), (14, 3), (7, 13), (12, -9), (15, 5), (6, -14), (10, 12)], 0.30, 0.36),
    ]

    for count, vecs, weight, sharp in pools:
        acc_h = np.zeros((res, res), dtype=np.float32)
        acc_c = np.zeros((res, res), dtype=np.float32)
        for idx in range(count):
            kx, ky = vecs[idx % len(vecs)]
            phase = rng.uniform(0.0, 2.0 * np.pi)
            # Localized envelope so individual folds start & stop organically instead of running infinitely!
            env_f = max(1, int(round(np.hypot(kx, ky) * 0.45)))
            env_k1 = max(1, min(6, env_f))
            env = 0.55 + 0.45 * np.sin(2.0 * np.pi * (env_k1 * uu - (env_k1 + 1) * vv) + rng.uniform(0.0, 2.0 * np.pi))
            arg = 2.0 * np.pi * (kx * u_w + ky * v_w) + phase
            s = np.sin(arg)
            # Triangle-like angular paper fold (smooth C-inf ridge via sqrt(s^2 + sharp^2))
            tri = 1.0 - np.sqrt(s * s + sharp * sharp) / np.sqrt(1.0 + sharp * sharp)
            # Random fold sign (some mountain folds, some valley creases)
            sgn = 1.0 if (idx % 2 == 0) else -1.0
            acc_h += sgn * (tri - 0.5) * env
            # Sharp crease pinch line right along fold peaks/troughs
            pinch = np.clip((tri - 0.72) * 3.6, 0.0, 1.0) ** 1.4
            acc_c += pinch * env

        acc_h /= max(1.0, np.sqrt(count))
        acc_c /= max(1.0, count * 0.24)
        height += acc_h * weight
        creases += acc_c * weight

    # Normalize to [0, 1]
    h_min, h_max = float(np.percentile(height, 1.0)), float(np.percentile(height, 99.0))
    height = np.clip((height - h_min) / max(1e-5, h_max - h_min), 0.0, 1.0)
    c_max = float(np.percentile(creases, 98.5))
    creases = np.clip(creases / max(1e-5, c_max), 0.0, 1.0)
    return height, creases


def gen_tyvek_overboot(res: int = 1024) -> None:
    """Crinkled soiled off-white spunbond DuPont Tyvek overboot fabric (#A8A59C base + subtle crease dirt).

    Features authentic crumpled-paper angular intersecting Tyvek folds (ZERO cobblestone Voronoi!),
    flash-spun nonwoven HDPE microfiber grain, and mottled field grime/soiling.
    """
    rng = np.random.default_rng(1001)

    paper_h, paper_crease = _periodic_paper_crumple(res, seed=1010)
    # Soften crease slightly (1 px) so normal relief is crisp papery Tyvek with zero pixel moire
    paper_h_s = periodic_blur_box(paper_h, 1)

    # Non-woven flash-spun Tyvek HDPE micro-fiber mat (multi-angle matted micro-fibers, NOT woven grid!)
    fib_a = periodic_blur_diag(rng.random((res, res), dtype=np.float32), 5, 1)
    fib_b = periodic_blur_diag(rng.random((res, res), dtype=np.float32), 5, -1)
    fib_c = periodic_blur_x(rng.random((res, res), dtype=np.float32), 6)
    fib_d = periodic_blur_x(rng.random((res, res), dtype=np.float32).T, 6).T
    spunbond_grain = np.clip(0.27 * fib_a + 0.27 * fib_b + 0.23 * fib_c + 0.23 * fib_d, 0.0, 1.0)
    micro_pores = periodic_fbm(res, 64, 3, seed=1006, persistence=0.62)

    height = np.clip(0.74 * paper_h_s + 0.16 * spunbond_grain + 0.10 * micro_pores, 0.0, 1.0)

    # Subtle natural soiled off-white Tyvek mottling + scattered field smudges anchored at #A8A59C (168,165,156)
    grime_cloud = periodic_fbm(res, 6, 4, seed=1007, persistence=0.58)
    grime_mid = periodic_fbm(res, 18, 3, seed=1008, persistence=0.62)
    splatter_raw = np.clip((rng.random((res, res), dtype=np.float32) - 0.945) * 18.0, 0.0, 1.0)
    splatter = np.clip(periodic_blur_box(splatter_raw, 2) * 2.4, 0.0, 1.0)

    mottle_dirt = np.clip((grime_cloud - 0.34) * 1.45, 0.0, 1.0) * (0.50 + 0.50 * grime_mid)
    crease_dirt = np.clip(paper_crease * (0.45 + 0.55 * grime_cloud), 0.0, 1.0)

    c_clean = np.array([212.0, 209.0, 200.0], dtype=np.float32)
    c_mid = np.array([178.0, 175.0, 166.0], dtype=np.float32)  # bright soiled Tyvek off-white (#A8A59C..#BDBAB0)
    c_grime = np.array([112.0, 107.0, 96.0], dtype=np.float32)
    c_mud = np.array([76.0, 70.0, 58.0], dtype=np.float32)

    ridge_t = np.clip(0.55 * paper_h_s + 0.30 * spunbond_grain + 0.15 * micro_pores, 0.0, 1.0)[..., None]
    alb = c_mid * (1.0 - ridge_t * 0.56) + c_clean * (ridge_t * 0.56)
    alb = alb * (1.0 - crease_dirt[..., None] * 0.28) + c_grime * (crease_dirt[..., None] * 0.28)
    alb = alb * (1.0 - mottle_dirt[..., None] * 0.32) + c_grime * (mottle_dirt[..., None] * 0.32)
    alb = alb * (1.0 - splatter[..., None] * 0.34) + c_mud * (splatter[..., None] * 0.34)
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    # Crisp papery Tyvek OpenGL +Y tangent normal map
    nrm_u8 = height_to_normal_gl(height, strength=17.5)

    # Authentic Tyvek roughness [0.68, 0.92]: matte HDPE facets (~0.71) -> dusty creases (~0.88)
    rgh = 0.72 + 0.09 * crease_dirt + 0.08 * mottle_dirt + 0.06 * splatter + 0.04 * (spunbond_grain - 0.5)
    rgh_u8 = _clamp_rgh_u8(rgh, lo=0.68, hi=0.92)

    _write_png(OUT_DIR / "tyvek_overboot_albedo.png", alb_u8)
    _write_png(OUT_DIR / "tyvek_overboot_normal.png", nrm_u8)
    _write_png(OUT_DIR / "tyvek_overboot_roughness.png", rgh_u8)
    _stats("tyvek_overboot", alb_u8, nrm_u8, rgh_u8)


def gen_tyvek_mud_grime(res: int = 1024) -> None:
    """Heavy organic rubbed-in field mud & dried earthy splatter texture (#68645B -> #463F34)."""
    rng = np.random.default_rng(1101)
    macro = periodic_fbm(res, 6, 4, seed=1102, persistence=0.60)
    clots = periodic_ridged_fbm(res, 22, 3, seed=1103, persistence=0.64)
    silt = periodic_fbm(res, 64, 3, seed=1104, persistence=0.65)
    grit = rng.random((res, res), dtype=np.float32)

    # Organic dried mud splatter droplets + rubbed directional earth smears
    raw_sp1 = np.clip((rng.random((res, res), dtype=np.float32) - 0.955) * 22.0, 0.0, 1.0)
    raw_sp2 = np.clip((rng.random((res, res), dtype=np.float32) - 0.986) * 70.0, 0.0, 1.0)
    splat = np.clip(periodic_blur_box(raw_sp1, 2) * 3.8 + periodic_blur_box(raw_sp2, 6) * 6.0, 0.0, 1.0)
    rub_streak = np.maximum(
        periodic_blur_x(np.clip((rng.random((res, res), dtype=np.float32) - 0.92) * 14.0, 0.0, 1.0), 18),
        periodic_blur_diag(np.clip((rng.random((res, res), dtype=np.float32) - 0.93) * 15.0, 0.0, 1.0), 14, 1),
    )

    height = np.clip(0.20 * macro + 0.34 * clots + 0.24 * silt + 0.12 * grit + 0.22 * splat, 0.0, 1.0)

    # Deep earthy field mud tones matching refs/front,3q,left_profile,back (#3E382D..#68645B)
    c_deep = np.array([56.0, 50.0, 40.0], dtype=np.float32)
    c_mid = np.array([90.0, 84.0, 72.0], dtype=np.float32)
    c_dry = np.array([122.0, 116.0, 104.0], dtype=np.float32)

    t_mud = np.clip(0.42 * macro + 0.30 * silt + 0.28 * clots, 0.0, 1.0)[..., None]
    alb = c_deep * (1.0 - t_mud) + c_dry * t_mud
    alb = alb * (1.0 - splat[..., None] * 0.58) + c_deep * (splat[..., None] * 0.58)
    alb = alb * (1.0 - rub_streak[..., None] * 0.36) + c_mid * (rub_streak[..., None] * 0.36)
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    nrm_u8 = height_to_normal_gl(height, strength=11.5)

    # Dry-matte mud roughness [0.78, 0.94]
    rgh = 0.85 + 0.06 * (1.0 - clots) + 0.04 * silt - 0.05 * splat + 0.03 * (grit - 0.5)
    rgh_u8 = _clamp_rgh_u8(rgh, lo=0.78, hi=0.94)

    _write_png(OUT_DIR / "tyvek_mud_grime_albedo.png", alb_u8)
    _write_png(OUT_DIR / "tyvek_mud_grime_normal.png", nrm_u8)
    _write_png(OUT_DIR / "tyvek_mud_grime_roughness.png", rgh_u8)
    _stats("tyvek_mud_grime", alb_u8, nrm_u8, rgh_u8)


def gen_vibram_rubber(res: int = 1024) -> None:
    """Vulcanized dark muddy charcoal-olive Vibram lug rubber (#3C362B) with packed field grit."""
    rng = np.random.default_rng(1201)
    macro = periodic_fbm(res, 6, 3, seed=1202, persistence=0.48)
    pebble = periodic_ridged_fbm(res, 46, 3, seed=1203, persistence=0.60)
    stipple = rng.random((res, res), dtype=np.float32)
    raw_sc = np.clip((rng.random((res, res), dtype=np.float32) - 0.90) * 10.0, 0.0, 1.0)
    scuff_line = np.maximum(periodic_blur_x(raw_sc, 14), periodic_blur_diag(raw_sc, 8, -1))
    fine_dirt = np.clip((rng.random((res, res), dtype=np.float32) - 0.40) * 1.9, 0.0, 1.0) * (1.0 - pebble * 0.70)
    dirt_m = periodic_fbm(res, 14, 3, seed=1204, persistence=0.58)
    mud_pack = np.clip(fine_dirt * (0.45 + 0.55 * dirt_m) * 0.90, 0.0, 1.0)

    height = np.clip(0.14 * macro + 0.48 * pebble + 0.34 * stipple - 0.18 * scuff_line, 0.0, 1.0)

    # Anchored at blueprint boot_vibram_sole_charcoal #3C362B (60, 54, 43) w/ muddy olive-grey grit
    c_dark = np.array([38.0, 35.0, 29.0], dtype=np.float32)
    c_mid = np.array([62.0, 57.0, 46.0], dtype=np.float32)
    c_scuff = np.array([82.0, 76.0, 64.0], dtype=np.float32)
    c_mud = np.array([110.0, 103.0, 89.0], dtype=np.float32)

    t = np.clip(0.26 * macro + 0.44 * pebble + 0.30 * stipple, 0.0, 1.0)[..., None]
    alb = c_dark * (1.0 - t) + c_mid * t
    alb = alb * (1.0 - mud_pack[..., None] * 0.42) + c_mud * (mud_pack[..., None] * 0.42)
    alb = alb * (1.0 - scuff_line[..., None] * 0.24) + c_scuff * (scuff_line[..., None] * 0.24)
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    nrm_u8 = height_to_normal_gl(height, strength=10.2)

    # Matte muddy Vibram rubber roughness [0.68, 0.90]
    rgh = 0.78 + 0.07 * (1.0 - pebble) + 0.07 * mud_pack - 0.08 * scuff_line + 0.03 * (stipple - 0.5)
    rgh_u8 = _clamp_rgh_u8(rgh, lo=0.68, hi=0.90)

    _write_png(OUT_DIR / "vibram_sole_albedo.png", alb_u8)
    _write_png(OUT_DIR / "vibram_sole_normal.png", nrm_u8)
    _write_png(OUT_DIR / "vibram_sole_roughness.png", rgh_u8)
    _stats("vibram_sole", alb_u8, nrm_u8, rgh_u8)


def gen_elastic_ankle_band(res: int = 512) -> None:
    """Slim flat taut soiled elastic/taped ankle binding band (matching refs/front,3q,left_profile,back!).

    Fine matte elastic webbing & subtle horizontal tension grain + mild organic fabric gathers
    (ZERO thick knitted vertical sweater-cuff ribs!).
    """
    rng = np.random.default_rng(1301)
    u = np.arange(res, dtype=np.float32) / res
    v = np.arange(res, dtype=np.float32) / res
    uu, vv = np.meshgrid(u, v)

    # Fine horizontal woven elastic webbing ridges + subtle organic tension puckers
    h_weave = 0.5 + 0.5 * np.sin(vv * 2.0 * np.pi * 48.0)
    v_micro = 0.5 + 0.5 * np.sin(uu * 2.0 * np.pi * 72.0)
    fine_web = 0.65 * h_weave + 0.35 * v_micro
    # Gentle non-uniform organic fabric tension creases (NOT regular vertical gear teeth!)
    crease_n = periodic_fbm(res, 10, 3, seed=1302, persistence=0.58)
    soft_pucker = 0.5 + 0.5 * np.sin(uu * 2.0 * np.pi * 9.0 + 2.6 * crease_n)
    grime = periodic_fbm(res, 8, 3, seed=1303, persistence=0.60)
    grain = periodic_fbm(res, 40, 2, seed=1304, persistence=0.62)

    height = np.clip(0.32 * fine_web + 0.30 * soft_pucker + 0.22 * crease_n + 0.16 * grain, 0.0, 1.0)

    # Muted soiled grey-olive/taupe elastic ankle band matching refs (#747168..#908D83)
    c_dark = np.array([98.0, 95.0, 86.0], dtype=np.float32)
    c_mid = np.array([134.0, 130.0, 121.0], dtype=np.float32)
    c_grime = np.array([82.0, 78.0, 69.0], dtype=np.float32)

    alb = c_dark * (1.0 - height[..., None]) + c_mid * height[..., None]
    gmask = np.clip((grime - 0.36) * 1.45, 0.0, 1.0)[..., None]
    alb = alb * (1.0 - gmask * 0.38) + c_grime * (gmask * 0.38)
    alb_u8 = np.clip(np.round(alb), 0, 255).astype(np.uint8)

    nrm_u8 = height_to_normal_gl(height, strength=7.2)

    rgh = 0.80 + 0.07 * (1.0 - height) + 0.05 * grime + 0.02 * (rng.random((res, res), dtype=np.float32) - 0.5)
    rgh_u8 = _clamp_rgh_u8(rgh, lo=0.74, hi=0.92)

    _write_png(OUT_DIR / "elastic_band_albedo.png", alb_u8)
    _write_png(OUT_DIR / "elastic_band_normal.png", nrm_u8)
    _write_png(OUT_DIR / "elastic_band_roughness.png", rgh_u8)
    _stats("elastic_band", alb_u8, nrm_u8, rgh_u8)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gen_tyvek_overboot(1024)
    gen_tyvek_mud_grime(1024)
    gen_vibram_rubber(1024)
    gen_elastic_ankle_band(512)
    print(f"Generated all 12 Talia hazmat boot PBR textures in {OUT_DIR}")


if __name__ == "__main__":
    main()
