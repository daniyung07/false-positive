"""Generate seamless tileable PBR texture sets for #04 Dr. Talia 'Doc' Lin's
One-Piece Weathered Off-White Crinkled DuPont Tyvek Biohazard Coverall & Silver Duct-Tape Wrist Seals.

Runs with Blender's bundled Python 3.13 (NumPy 2.x, pure stdlib PNG writer — zero lock needed):
  /home/antigravity/tools/blender5/5.3/python/bin/python3.13 generate_textures.py

Texture sets written to textures/:
  1. tyvek_suit_{albedo,normal,roughness}.png (2048x2048, 0.360 m world tile):
     Authentic DuPont Tyvek flash-spun polyolefin non-woven hazmat coverall (#C0C0BB target).
     Uses multi-scale periodic crumpled-paper folding (intersecting localized sharp V-crease fold
     lines across macro/meso/micro scales creating authentic elongated triangular & trapezoidal
     paper facets — ZERO leather/cobblestone Voronoi cells, ZERO regular grid moire, ZERO plastic!)
     blended with isotropic flash-spun polyolefin non-woven micro-fibers.
  2. tyvek_seam_{albedo,normal,roughness}.png (1024x1024, 0.240 m world tile):
     Tonal cool-grey heat-taped & double-stitched Tyvek structural seam / placket trim (#9A9B97..#B5B6B1)
     with papery crinkle continuity and subtle double-needle stitch dimple tracks.
  3. duct_tape_{albedo,normal,roughness}.png (1024x1024, 0.120 m world tile):
     Weathered silver-grey polyethylene-laminated cloth-scrim duct tape (#949594 target) with
     softly embossed woven scrim, sleek stretched circumferential/diagonal hand-wrapped tape
     wrinkles (ZERO cellular Voronoi web!), and metallic-satin roughness in [0.30, 0.44].

Hard invariants:
  - OpenGL +Y tangent-space normal maps (mean_B > 200, mean_R/G ~ 128, real multi-scale relief stddev).
  - Roughness strictly >= 0.045: Tyvek suit in [0.58, 0.84], Tyvek seam in [0.64, 0.86],
    Duct tape in [0.30, 0.44].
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

TYVEK_TILE_M = 0.360
SEAM_TILE_M = 0.240
TAPE_TILE_M = 0.120


# ---------------------------------------------------------------------------
# 1. Pure Stdlib PNG Writer & Periodic Seamless Paper-Fold Primitives
# ---------------------------------------------------------------------------

def _write_png(path: Path, arr: np.ndarray) -> None:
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
    """100% seamless periodic smoothstep value noise in [0, 1]."""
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


def _fbm(h: int, w: int, base_f: int, octaves: int, seed: int, persistence: float = 0.5) -> np.ndarray:
    out = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    tot = 0.0
    f = base_f
    for i in range(octaves):
        fx = min(w // 2, f)
        fy = min(h // 2, f)
        out += amp * _tile_noise(h, w, fx, fy, seed + i * 53)
        tot += amp
        amp *= persistence
        f *= 2
    return out / max(1e-6, tot)


def _box_blur_periodic(img: np.ndarray, radius: int = 1, passes: int = 1) -> np.ndarray:
    out = img.astype(np.float32, copy=True)
    if radius <= 0:
        return out
    k = 2 * radius + 1
    for _ in range(passes):
        acc = np.zeros_like(out)
        for d in range(-radius, radius + 1):
            acc += np.roll(out, d, axis=1)
        out = acc / float(k)
        acc = np.zeros_like(out)
        for d in range(-radius, radius + 1):
            acc += np.roll(out, d, axis=0)
        out = acc / float(k)
    return out


def _crumpled_paper_folds(
    n: int,
    specs: list[tuple[int, int, float, float, float]],
    seed: int,
    aniso_bias: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize authentic seamless crumpled-Tyvek / parchment paper creases via localized periodic fold lines.

    Each entry in `specs` is `(n_folds, k_max, weight, sharpness, mask_freq)`:
      - Picks integer wavevectors `(kx, ky)` on the periodic torus (exact 100% seamless tiling!).
      - Computes a sharp piecewise-linear paper-hinge crease (`1 - |sin(pi*phase)|^sharpness`,
        giving crisp straight/curved origami-style fold ridges & valleys separating flat tilted paper planes!).
      - Modulates each fold line with a broad low-frequency periodic localization patch so every crease
        terminates organically (like real crumpled Tyvek sheet folds, NEVER infinite stripes or honeycomb cells!).
    Returns `(height_field, crease_ao_mask)` both normalized nicely.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    u = xx / float(n)
    v = yy / float(n)

    # Smooth gentle warp fields so paper creases curve slightly under cloth tension
    w_u = (_fbm(n, n, 3, 3, seed + 7) - 0.5) * 0.065
    w_v = (_fbm(n, n, 3, 3, seed + 19) - 0.5) * 0.065
    uw = u + w_u
    vw = v + w_v

    height = np.zeros((n, n), dtype=np.float32)
    crease_ao = np.zeros((n, n), dtype=np.float32)
    w_tot = 0.0

    for s_idx, (n_folds, k_max, weight, sharpness, mask_freq) in enumerate(specs):
        sub_h = np.zeros((n, n), dtype=np.float32)
        sub_c = np.zeros((n, n), dtype=np.float32)
        sub_w = 0.0

        for fi in range(n_folds):
            # Sample varied orientations on the periodic torus
            for _try in range(20):
                if aniso_bias > 0.0:
                    # Stretched tape-like folds: prefer low kx (long along U) & higher ky (across V)
                    kx = int(rng.integers(-max(1, k_max // 3), max(2, k_max // 3) + 1))
                    ky = int(rng.integers(max(1, k_max // 3), k_max + 1)) * (1 if rng.random() > 0.5 else -1)
                else:
                    kx = int(rng.integers(-k_max, k_max + 1))
                    ky = int(rng.integers(-k_max, k_max + 1))
                k_mag = math.hypot(kx, ky)
                if k_mag >= max(1.0, k_max * 0.42) and k_mag <= k_max * 1.15:
                    break

            ph0 = float(rng.uniform(0.0, 1.0))
            sign_pol = 1.0 if (fi % 2 == 0) else -1.0

            # Periodic fold phase with mild per-fold organic warp
            phase = kx * uw + ky * vw + ph0
            # Sharp paper hinge wave: triangle/tent peak at sin=0, flat sloped plane away from crease!
            s_abs = np.abs(np.sin(math.pi * phase))
            # Piecewise-tilted paper ridge in [-1, +1] (crisp linear fold line!)
            tent = 1.0 - 2.0 * np.power(np.clip(s_abs, 1e-6, 1.0), sharpness)
            # Concentrated narrow crease-valley line for realistic paper-fold AO
            line_ao = np.exp(-np.power(s_abs / 0.14, 1.5))

            # Broad periodic localization window so each crease runs finite length then blends out naturally
            loc_n = _tile_noise(n, n, mask_freq, mask_freq, seed + 1000 * s_idx + 37 * fi + 5)
            # Smooth threshold into organic [0..1] active patch (~45% area per fold)
            loc_mask = np.clip((loc_n - 0.36) * 2.4, 0.0, 1.0)
            loc_mask = loc_mask * loc_mask * (3.0 - 2.0 * loc_mask)

            sub_h += sign_pol * tent * loc_mask
            # Only inward valleys contribute strong AO shadow; outward peaks contribute tiny crease shade
            ao_w = 1.0 if sign_pol < 0 else 0.35
            sub_c += ao_w * line_ao * loc_mask
            sub_w += 1.0

        inv_s = 1.0 / math.sqrt(max(1.0, sub_w))
        height += weight * (sub_h * inv_s)
        crease_ao += weight * (sub_c / max(1.0, sub_w * 0.36))
        w_tot += weight

    height /= max(1e-6, w_tot)
    crease_ao = np.clip(crease_ao / max(1e-6, w_tot), 0.0, 1.0)
    return height, crease_ao


def _spunbond_fibers(n: int, seed: int) -> np.ndarray:
    """Isotropic flash-spun polyolefin non-woven micro-fiber matting (ZERO regular grid)."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.int32)
    n1 = _tile_noise(n, n, 256, 48, seed + 11)
    n2 = _tile_noise(n, n, 48, 256, seed + 29)
    idx_dp = (yy + xx) % n
    idx_dm = (yy - xx) % n
    n3_b = _tile_noise(n, n, 192, 36, seed + 47)
    n4_b = _tile_noise(n, n, 36, 192, seed + 71)
    n3 = n3_b[idx_dp, idx_dm]
    n4 = n4_b[idx_dp, idx_dm]
    fine = _tile_noise(n, n, 384, 384, seed + 97)
    return np.clip(0.22 * n1 + 0.22 * n2 + 0.20 * n3 + 0.20 * n4 + 0.16 * fine, 0.0, 1.0)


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
        "resolution": [int(albedo.shape[1]), int(albedo.shape[0])],
        "albedo_mean_rgb": [round(float(a_u8[:, :, c].mean()), 2) for c in range(3)],
        "albedo_std": round(float(a_u8.std()), 2),
        "normal_mean_rgb": [round(float(n_u8[:, :, c].mean()), 2) for c in range(3)],
        "normal_std_rgb": [round(float(n_u8[:, :, c].std()), 2) for c in range(3)],
        "roughness_range": [round(float(rough.min()), 4), round(float(rough.max()), 4)],
        "roughness_mean": round(float(rough.mean()), 4),
        "roughness_std_u8": round(float(r_u8.std()), 2),
        "opengl_plus_y_ok": bool(
            n_u8[:, :, 2].mean() > 195.0
            and 95.0 <= n_u8[:, :, 0].mean() <= 165.0
            and 95.0 <= n_u8[:, :, 1].mean() <= 165.0
            and n_u8[:, :, 0].std() > 8.0
        ),
    }
    print(
        f"[tex] {name} ({res['resolution'][0]}px): albedo_mean={res['albedo_mean_rgb']} std={res['albedo_std']} | "
        f"norm_mean={res['normal_mean_rgb']} std={res['normal_std_rgb']} | "
        f"rough={res['roughness_range']} mean={res['roughness_mean']}"
    )
    return res


# ---------------------------------------------------------------------------
# 2. DuPont Tyvek Non-Woven Crinkled Suit PBR Set (2048x2048, 0.360 m tile)
# ---------------------------------------------------------------------------

def build_tyvek_suit_set(seed: int = 404) -> dict:
    """2048x2048 seamless papery crinkled DuPont Tyvek coverall (#C0C0BB = RGB [192,192,187] target)."""
    n = 2048

    # 3-scale intersecting localized crumpled-paper folds (long crisp linear/curved Tyvek creases!)
    #   Macro: 16 broad 60-150 mm intersecting folds
    #   Meso:  22 medium 25-60 mm papery compression crinkles
    #   Micro: 24 fine 10-24 mm crisp crumpled paper micro-veins
    specs = [
        (16, 4, 0.48, 0.72, 2),
        (22, 9, 0.36, 0.68, 4),
        (24, 18, 0.16, 0.66, 7),
    ]
    h_folds, c_ao = _crumpled_paper_folds(n, specs, seed=seed + 101)

    # Fine flash-spun polyolefin non-woven fiber grain + subtle paper-sheet cloudiness
    fibers = _spunbond_fibers(n, seed + 409)
    cloud = _fbm(n, n, 5, 4, seed + 503)

    # Normalize fold height & add subtle non-woven paper grain
    h_lo, h_hi = float(np.percentile(h_folds, 1.0)), float(np.percentile(h_folds, 99.0))
    h_norm = np.clip((h_folds - h_lo) / max(1e-5, h_hi - h_lo), 0.0, 1.0)
    height = 0.88 * h_norm + 0.075 * fibers + 0.045 * cloud
    height = _box_blur_periodic(height, radius=1, passes=1)
    lo2, hi2 = float(np.percentile(height, 1.0)), float(np.percentile(height, 99.0))
    height = np.clip((height - lo2) / max(1e-5, hi2 - lo2), 0.0, 1.0)

    # Crisp tactile OpenGL +Y normal map (reads unmistakably as crumpled DuPont Tyvek at 2048px!)
    normal = _height_to_opengl_normal(height, strength=24.0)

    # Calibrated DuPont Tyvek off-white albedo centered right on blueprint #C0C0BB ([192, 192, 187])
    col_hi = _hex("#D5D5D0")      # sunlit papery facet
    col_mid = _hex("#C5C5C0")     # core off-white Tyvek
    col_crease = _hex("#989993")  # sharp paper fold trough shadow
    col_dust = _hex("#B4B2AA")    # subtle dry field cloudiness

    albedo = col_mid[None, None, :] * (0.94 + 0.09 * cloud[:, :, None])
    facet_lift = np.clip((h_norm - 0.50) * 1.55, 0.0, 1.0)
    albedo = albedo * (1.0 - 0.34 * facet_lift[:, :, None]) + col_hi[None, None, :] * (0.34 * facet_lift[:, :, None])
    albedo = albedo * (1.0 - 0.50 * c_ao[:, :, None]) + col_crease[None, None, :] * (0.50 * c_ao[:, :, None])
    albedo *= (0.975 + 0.050 * fibers)[:, :, None]
    dust_patch = np.clip((cloud - 0.56) * 2.0, 0.0, 1.0) * 0.14
    albedo = albedo * (1.0 - dust_patch[:, :, None]) + col_dust[None, None, :] * dust_patch[:, :, None]
    albedo = np.clip(albedo, 0.0, 1.0)

    # Satin-matte Tyvek polyolefin roughness strictly in [0.58, 0.84]
    rough = (
        0.67
        - 0.075 * facet_lift
        + 0.145 * c_ao
        + 0.040 * (fibers - 0.5)
        + 0.035 * (cloud - 0.5)
    )
    rough = np.clip(rough, 0.58, 0.84).astype(np.float32)

    _write_png(OUT_DIR / "tyvek_suit_albedo.png", albedo)
    _write_png(OUT_DIR / "tyvek_suit_normal.png", normal)
    _write_png(OUT_DIR / "tyvek_suit_roughness.png", rough)
    return _stats("tyvek_suit", albedo, normal, rough)


# ---------------------------------------------------------------------------
# 3. Heat-Taped & Stitched Tyvek Structural Seam PBR Set (1024x1024, 0.240 m)
# ---------------------------------------------------------------------------

def build_tyvek_seam_set(seed: int = 505) -> dict:
    """1024x1024 seamless tonal cool-grey Tyvek seam / placket / calf-band material (#A6A7A2..#BCBDB8)."""
    n = 1024
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    u = xx / float(n)
    v = yy / float(n)

    specs = [
        (12, 4, 0.50, 0.72, 2),
        (16, 10, 0.35, 0.68, 4),
        (14, 18, 0.15, 0.66, 6),
    ]
    h_folds, c_ao = _crumpled_paper_folds(n, specs, seed=seed + 101)
    fibers = _spunbond_fibers(n, seed + 311)
    mottle = _fbm(n, n, 5, 4, seed + 401)

    # Crisp subtle double-needle stitch pucker tracks along U = 0.14 and U = 0.86
    edge_band = (
        np.exp(-(((u - 0.14) / 0.030) ** 2))
        + np.exp(-(((u - 0.86) / 0.030) ** 2))
    )
    stitch_dash = 0.5 + 0.5 * np.cos(2.0 * math.pi * v * 36.0)
    stitch_relief = edge_band * (0.35 + 0.65 * stitch_dash)

    h_lo, h_hi = float(np.percentile(h_folds, 1.0)), float(np.percentile(h_folds, 99.0))
    h_norm = np.clip((h_folds - h_lo) / max(1e-5, h_hi - h_lo), 0.0, 1.0)
    height = 0.82 * h_norm + 0.08 * fibers - 0.10 * stitch_relief
    height = _box_blur_periodic(height, 1, 1)
    lo2, hi2 = float(np.percentile(height, 1.0)), float(np.percentile(height, 99.0))
    height = np.clip((height - lo2) / max(1e-5, hi2 - lo2), 0.0, 1.0)
    normal = _height_to_opengl_normal(height, strength=14.0)

    col_body = _hex("#B2B3AE")
    col_seam = _hex("#949691")
    col_hi = _hex("#C0C1BC")

    albedo = col_body[None, None, :] * (0.94 + 0.10 * mottle[:, :, None])
    albedo = albedo * (1.0 - 0.34 * c_ao[:, :, None]) + col_seam[None, None, :] * (0.34 * c_ao[:, :, None])
    albedo = albedo * (1.0 - 0.30 * stitch_relief[:, :, None]) + col_seam[None, None, :] * (0.30 * stitch_relief[:, :, None])
    lift = np.clip((h_norm - 0.52) * 1.4, 0.0, 1.0)
    albedo = albedo * (1.0 - 0.22 * lift[:, :, None]) + col_hi[None, None, :] * (0.22 * lift[:, :, None])
    albedo *= (0.98 + 0.04 * fibers)[:, :, None]
    albedo = np.clip(albedo, 0.0, 1.0)

    rough = np.clip(0.71 + 0.09 * c_ao + 0.05 * stitch_relief + 0.04 * (mottle - 0.5), 0.64, 0.86).astype(np.float32)

    _write_png(OUT_DIR / "tyvek_seam_albedo.png", albedo)
    _write_png(OUT_DIR / "tyvek_seam_normal.png", normal)
    _write_png(OUT_DIR / "tyvek_seam_roughness.png", rough)
    return _stats("tyvek_seam", albedo, normal, rough)


# ---------------------------------------------------------------------------
# 4. Silver-Grey Cloth-Scrim Duct Tape PBR Set (1024x1024, 0.120 m tile)
# ---------------------------------------------------------------------------

def build_duct_tape_set(seed: int = 606) -> dict:
    """1024x1024 seamless crinkled silver-grey cloth-scrim duct tape (#949594 target).

    Uses anisotropic stretched wrap-direction tape wrinkles + softly embossed woven cloth scrim
    underneath metallic-satin polyethylene film (ZERO hexagonal Voronoi web!).
    """
    n = 1024
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    u = xx / float(n)  # circumferential around wrist
    v = yy / float(n)  # axial across tape width

    # Softly embossed woven cotton-scrim reinforcing mesh underneath polyethylene coat
    w_u = (_fbm(n, n, 4, 3, seed + 19) - 0.5) * 0.015
    w_v = (_fbm(n, n, 4, 3, seed + 37) - 0.5) * 0.015
    scrim_x = 0.5 + 0.5 * np.cos(2.0 * math.pi * (u + w_u) * 42.0)
    scrim_y = 0.5 + 0.5 * np.cos(2.0 * math.pi * (v + w_v) * 42.0)
    scrim = np.maximum(np.power(scrim_x, 1.8), np.power(scrim_y, 1.8))

    # Sleek stretched circumferential & slight diagonal hand-wrapped tape wrinkles!
    tape_specs = [
        (12, 5, 0.56, 0.74, 2),
        (16, 11, 0.30, 0.70, 4),
        (12, 18, 0.14, 0.68, 6),
    ]
    h_wrink, c_ao = _crumpled_paper_folds(n, tape_specs, seed=seed + 221, aniso_bias=1.0)
    mottle = _fbm(n, n, 5, 4, seed + 419)
    micro_grain = _tile_noise(n, n, 256, 256, seed + 521)

    h_lo, h_hi = float(np.percentile(h_wrink, 1.0)), float(np.percentile(h_wrink, 99.0))
    h_norm = np.clip((h_wrink - h_lo) / max(1e-5, h_hi - h_lo), 0.0, 1.0)

    height = 0.85 * h_norm + 0.075 * scrim + 0.04 * mottle + 0.035 * micro_grain
    height = _box_blur_periodic(height, 1, 1)
    lo2, hi2 = float(np.percentile(height, 1.0)), float(np.percentile(height, 99.0))
    height = np.clip((height - lo2) / max(1e-5, hi2 - lo2), 0.0, 1.0)
    normal = _height_to_opengl_normal(height, strength=12.5)

    # Calibrated silver-grey duct tape palette (blueprint #949594 = RGB [148, 149, 148])
    col_base = _hex("#969796")
    col_hi = _hex("#B6B8B7")
    col_dark = _hex("#727473")
    col_scrim = _hex("#8C8E8D")

    albedo = col_base[None, None, :] * (0.94 + 0.11 * mottle[:, :, None])
    albedo = albedo * (1.0 - 0.14 * scrim[:, :, None]) + col_scrim[None, None, :] * (0.14 * scrim[:, :, None])
    albedo = albedo * (1.0 - 0.28 * c_ao[:, :, None]) + col_dark[None, None, :] * (0.28 * c_ao[:, :, None])
    gleam = np.clip((h_norm - 0.50) * 1.5, 0.0, 1.0)
    albedo = albedo * (1.0 - 0.30 * gleam[:, :, None]) + col_hi[None, None, :] * (0.30 * gleam[:, :, None])
    albedo = np.clip(albedo, 0.0, 1.0)

    # Metallic-satin polyethylene tape roughness strictly in [0.30, 0.44]
    rough = (
        0.36
        - 0.050 * gleam
        + 0.065 * c_ao
        + 0.020 * scrim
        + 0.025 * (mottle - 0.5)
    )
    rough = np.clip(rough, 0.30, 0.44).astype(np.float32)

    _write_png(OUT_DIR / "duct_tape_albedo.png", albedo)
    _write_png(OUT_DIR / "duct_tape_normal.png", normal)
    _write_png(OUT_DIR / "duct_tape_roughness.png", rough)
    return _stats("duct_tape", albedo, normal, rough)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = {
        "tyvek_suit": build_tyvek_suit_set(),
        "tyvek_seam": build_tyvek_seam_set(),
        "duct_tape": build_duct_tape_set(),
    }
    stats_path = PART_DIR / "_texture_generation_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[tex] Wrote {stats_path}")


if __name__ == "__main__":
    main()
