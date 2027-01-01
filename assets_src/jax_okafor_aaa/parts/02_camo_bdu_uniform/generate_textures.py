"""Generate seamless tileable 2K PBR texture sets for #05 Jax 'Rhino' Okafor (1.95 m)
Urban Digital Camo Ripstop BDU Shirt & Loose Tactical Cargo Pants.

Runs with Blender's bundled Python 3.13 (NumPy 2.x, pure stdlib PNG writer — zero Blender lock needed):
  /home/antigravity/tools/blender5/5.3/python/bin/python3.13 \
      assets_src/jax_okafor_aaa/parts/02_camo_bdu_uniform/generate_textures.py

Texture sets written to textures/:
  1. urban_camo_ripstop_{albedo,normal,roughness}.png (2048x2048, WORLD_TILE_M = 0.440 m):
     - Crisp MARPAT/UCP-inspired 4-tone urban digital camo matching blueprint.json swatches:
         #141517 (camo_urban_charcoal, ~21%)
         #2D2F30 (camo_urban_dark,     ~33%)
         #565857 (camo_urban_mid,      ~29%)
         #8F918C (camo_urban_light,    ~17%)
     - Exact 64x64 snapped pixel grid (~6.875 mm min pixel, horizontally biased 2:1..3:1 digital runs)
       with subtle warp/weft yarn bleed so pixel edges read as printed woven ripstop cloth (ZERO blurry
       blobs, ZERO MS-Paint plastic edges, ZERO Nyquist moire!).
     - 96x96 periodic reinforced ripstop double-thread grid (~4.58 mm squares) + fine plain-weave
       warp/weft micro-relief + gentle multi-scale cloth crease normal undulation (OpenGL +Y, mean_B > 200).
     - Matte 50/50 NyCo cotton-nylon roughness strictly in [0.78, 0.92].
  2. camo_trim_dark_{albedo,normal,roughness}.png (1024x1024, TRIM_TILE_M = 0.240 m):
     - Matte charcoal-slate tactical nylon stitch/binding/reinforcement twill (#26282A), roughness [0.78, 0.92].
  3. bdu_button_matte_{albedo,normal,roughness}.png (512x512):
     - Matte dark slate melamine 4-hole BDU pocket button (#1F2123), roughness [0.46, 0.62].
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

WORLD_TILE_M = 0.440
TRIM_TILE_M = 0.240

# Verified blueprint.json sRGB swatches (0..1)
HEX_CHARCOAL = "#141517"
HEX_DARK = "#2D2F30"
HEX_MID = "#565857"
HEX_LIGHT = "#8F918C"
HEX_TRIM = "#26282A"
HEX_BUTTON = "#1F2123"


def _hex_to_rgb01(h: str) -> np.ndarray:
    s = h.lstrip("#")
    return np.array([int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def _write_png_rgb_u8(path: Path, arr_u8: np.ndarray) -> None:
    """Pure stdlib fast RGB PNG writer (zero external dependency)."""
    h, w, c = arr_u8.shape
    assert c == 3 and arr_u8.dtype == np.uint8
    raw = np.empty((h, w * 3 + 1), dtype=np.uint8)
    raw[:, 0] = 0  # filter type 0 (None)
    raw[:, 1:] = arr_u8.reshape(h, w * 3)
    comp = zlib.compress(raw.tobytes(), level=6)

    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", comp) + chunk(b"IEND", b"")
    path.write_bytes(png)


def _write_png_gray_u8(path: Path, arr_u8: np.ndarray) -> None:
    """Pure stdlib fast 8-bit RGB-replicated grayscale PNG writer for maximum Blender/glTF safety."""
    rgb = np.repeat(arr_u8[:, :, None], 3, axis=2)
    _write_png_rgb_u8(path, rgb)


def _periodic_value_noise(h: int, w: int, gy: int, gx: int, rng: np.random.Generator) -> np.ndarray:
    """Seamless periodic bilinear/cosine-interpolated value noise grid of shape (h, w) in [0, 1]."""
    grid = rng.random((gy, gx), dtype=np.float32)
    ys = np.linspace(0.0, gy, h, endpoint=False, dtype=np.float32)
    xs = np.linspace(0.0, gx, w, endpoint=False, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32) % gy
    x0 = np.floor(xs).astype(np.int32) % gx
    y1 = (y0 + 1) % gy
    x1 = (x0 + 1) % gx
    fy = ys - np.floor(ys)
    fx = xs - np.floor(xs)
    # Smoothstep weights
    wy = (fy * fy * (3.0 - 2.0 * fy))[:, None]
    wx = (fx * fx * (3.0 - 2.0 * fx))[None, :]
    v00 = grid[y0[:, None], x0[None, :]]
    v10 = grid[y0[:, None], x1[None, :]]
    v01 = grid[y1[:, None], x0[None, :]]
    v11 = grid[y1[:, None], x1[None, :]]
    top = v00 * (1.0 - wx) + v10 * wx
    bot = v01 * (1.0 - wx) + v11 * wx
    return top * (1.0 - wy) + bot * wy


def _periodic_fbm(
    h: int,
    w: int,
    octaves: list[tuple[int, int, float]],
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), dtype=np.float32)
    tot = 0.0
    for gy, gx, wt in octaves:
        out += _periodic_value_noise(h, w, gy, gx, rng) * wt
        tot += wt
    out /= max(tot, 1e-6)
    return out


def _height_to_opengl_normal(height: np.ndarray, strength: float) -> np.ndarray:
    """Convert periodic scalar heightfield to OpenGL +Y tangent-space normal RGB uint8.

    Note: row index increases downward (-V in UV space), so:
      dH/dU = roll(x, -1) - roll(x, +1)  (+X right)
      dH/dV = roll(y, +1) - roll(y, -1)  (+Y up in OpenGL!)
    """
    dh_du = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * (0.5 * strength)
    dh_dv = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) * (0.5 * strength)
    nx = -dh_du
    ny = -dh_dv
    nz = np.ones_like(height, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len
    rgb = np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def _periodic_box_blur(arr: np.ndarray, radius: int) -> np.ndarray:
    """Fast separable periodic blur via rolling sums (handles 2D or 3D arrays)."""
    if radius <= 0:
        return arr
    out = arr.astype(np.float32).copy()
    k = 2 * radius + 1
    acc = np.zeros_like(out)
    for d in range(-radius, radius + 1):
        acc += np.roll(out, d, axis=1)
    out = acc / k
    acc.fill(0.0)
    for d in range(-radius, radius + 1):
        acc += np.roll(out, d, axis=0)
    return acc / k


def _normal_stats(nrm_u8: np.ndarray) -> dict:
    arr = nrm_u8.astype(np.float32)
    return {
        "mean_R": round(float(arr[:, :, 0].mean()), 3),
        "mean_G": round(float(arr[:, :, 1].mean()), 3),
        "mean_B": round(float(arr[:, :, 2].mean()), 3),
        "std_R": round(float(arr[:, :, 0].std()), 3),
        "std_G": round(float(arr[:, :, 1].std()), 3),
        "std_B": round(float(arr[:, :, 2].std()), 3),
    }


def build_urban_camo_ripstop(res: int = 2048) -> dict:
    """Build crisp 2K seamless urban digital camo ripstop PBR maps (0.440 m tile)."""
    # 1. Build multi-scale tileable horizontal-biased MARPAT pixel pattern on 64x64 base grid
    #    (64x64 across 0.440 m = 6.875 mm min pixel, 32x32 texels/pixel at 2048px -> crisp zero-moire!).
    G = 64
    rng = np.random.default_rng(20260505)

    # Anisotropic periodic fields (more variation vertically than horizontally -> classic horizontal camo runs!)
    f_macro = _periodic_fbm(G, G, [(4, 3, 0.50), (8, 5, 0.32), (16, 10, 0.18)], seed=101)
    f_mid = _periodic_fbm(G, G, [(10, 6, 0.45), (20, 12, 0.35), (32, 18, 0.20)], seed=202)
    # Fine horizontal 2x1 and 1x1 digital dither runs along borders (breaks smooth blobs into pixel clusters!)
    f_speck = _periodic_fbm(G, G, [(32, 16, 0.55), (64, 32, 0.45)], seed=303)
    f_rand = rng.random((G, G), dtype=np.float32)
    # Average neighboring horizontal cell slightly to create crisp 2-pixel and 3-pixel horizontal blocks
    f_rand_h = 0.55 * f_rand + 0.45 * np.roll(f_rand, 1, axis=1)

    field = 0.38 * f_macro + 0.34 * f_mid + 0.16 * f_speck + 0.12 * f_rand_h

    # Quantile thresholds for exact balanced proportions matching refs/*.jpg:
    #   ~21% charcoal (#141517), ~33% dark (#2D2F30), ~29% mid (#565857), ~17% light (#8F918C)
    q1 = float(np.quantile(field, 0.21))
    q2 = float(np.quantile(field, 0.54))
    q3 = float(np.quantile(field, 0.83))

    cid = np.zeros((G, G), dtype=np.uint8)
    cid[field >= q1] = 1
    cid[field >= q2] = 2
    cid[field >= q3] = 3

    # Stamp a secondary crisp horizontal micro-cluster speckle layer (real MARPAT edge breakup!)
    # Small 1x1, 2x1, 3x1, 2x2 pixel chips scattered organically with periodic wrap
    n_chips = 380
    for _ in range(n_chips):
        cy = int(rng.integers(0, G))
        cx = int(rng.integers(0, G))
        pw = int(rng.choice([1, 2, 2, 3, 4], p=[0.22, 0.38, 0.22, 0.14, 0.04]))
        ph = int(rng.choice([1, 1, 2], p=[0.58, 0.26, 0.16]))
        val = int(rng.choice([0, 1, 2, 3], p=[0.22, 0.32, 0.28, 0.18]))
        for dy in range(ph):
            for dx in range(pw):
                cid[(cy + dy) % G, (cx + dx) % G] = val

    # Upsample 64x64 -> 2048x2048 nearest-neighbor (exact 32x32 texels per crisp digital pixel!)
    scale = res // G
    assert res % G == 0
    # Slight authentic fabric warp/weft edge wobble (+-1.5 texels) before lookup so edges look printed on woven cloth
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = xx / res
    v = yy / res

    jitter_y = _periodic_fbm(res, res, [(64, 64, 0.6), (128, 128, 0.4)], seed=404)
    jitter_x = _periodic_fbm(res, res, [(64, 64, 0.6), (128, 128, 0.4)], seed=505)
    # Periodic cell indices with +-1.8 texel dye-bleed edge wobble
    iy = np.floor(((yy + (jitter_y - 0.5) * 3.4) % res) / scale).astype(np.int32) % G
    ix = np.floor(((xx + (jitter_x - 0.5) * 3.4) % res) / scale).astype(np.int32) % G
    cid_hi = cid[iy, ix]

    # Map class IDs to verified blueprint.json swatches
    palette = np.stack([
        _hex_to_rgb01(HEX_CHARCOAL),
        _hex_to_rgb01(HEX_DARK),
        _hex_to_rgb01(HEX_MID),
        _hex_to_rgb01(HEX_LIGHT),
    ], axis=0)
    albedo = palette[cid_hi]

    # Subtle 1 px periodic blur simulates woven ink bleed across thread crossings (keeps digital edges razor-crisp!)
    albedo = 0.72 * albedo + 0.28 * _periodic_box_blur(albedo, radius=1)

    # 2. Periodic 96x96 Reinforced Ripstop Grid (~4.58 mm squares on 0.440 m tile — classic heavy 50/50 NyCo!)
    #    Zero aliasing in 2K (21.33 px/square); crisp double-thread reinforcement grid at closeup!
    RIP_CELLS = 96
    phase_u = (u * RIP_CELLS) % 1.0
    phase_v = (v * RIP_CELLS) % 1.0
    # Gaussian ridge centered at 0 / 1 boundary, width ~ 0.085 cell (~1.8 px radius -> ~3.6 px cord)
    dist_u = np.minimum(phase_u, 1.0 - phase_u)
    dist_v = np.minimum(phase_v, 1.0 - phase_v)
    cord_u = np.exp(-((dist_u / 0.072) ** 2)).astype(np.float32)
    cord_v = np.exp(-((dist_v / 0.072) ** 2)).astype(np.float32)
    # Alternate over-under crossing emphasis at intersections (authentic ripstop woven cross!)
    cu_idx = np.floor(u * RIP_CELLS).astype(np.int32)
    cv_idx = np.floor(v * RIP_CELLS).astype(np.int32)
    cross_parity = ((cu_idx + cv_idx) & 1).astype(np.float32)
    rip_height = np.maximum(
        cord_u * (0.90 + 0.16 * cross_parity),
        cord_v * (0.90 + 0.16 * (1.0 - cross_parity)),
    )

    # 3. Fine 1x1 plain-weave cotton-nylon yarn modulation (384 cycles = 5.33 px/cycle -> zero Nyquist aliasing!)
    WEAVE_CYCLES = 384
    w_u = 0.5 + 0.5 * np.cos(2.0 * math.pi * u * WEAVE_CYCLES)
    w_v = 0.5 + 0.5 * np.cos(2.0 * math.pi * v * WEAVE_CYCLES)
    # Checkerboard over-under yarn phase
    weave_height = 0.5 * (w_u * (1.0 - w_v) + w_v * (1.0 - w_u)) + 0.25 * (w_u * w_v)
    # Gentle slub variation across warp/weft yarns (authentic 50/50 NyCo cloth texture)
    slub_u = _periodic_fbm(res, res, [(6, 128, 0.6), (12, 256, 0.4)], seed=606)
    slub_v = _periodic_fbm(res, res, [(128, 6, 0.6), (256, 12, 0.4)], seed=707)
    slub = 0.5 * (slub_u + slub_v)

    # 4. Subtle multi-scale tileable cloth crease micro-folds (breaks flatness on large chest/thigh panels!)
    crease_a = _periodic_fbm(res, res, [(4, 4, 0.55), (8, 8, 0.30), (16, 16, 0.15)], seed=808)
    crease_b = _periodic_fbm(res, res, [(6, 3, 0.50), (12, 6, 0.30), (24, 12, 0.20)], seed=909)
    # Soft ridge creases (sharper valleys, broader flat cloth facets)
    crease_ridge = 1.0 - np.abs(2.0 * crease_b - 1.0)
    cloth_undul = 0.52 * crease_a + 0.48 * (crease_ridge ** 1.35)

    # Modulate albedo gently with ripstop cord lift (+5% subtle catch-light), yarn slub (+-4.5%), micro-crease AO
    dye_var = 0.94 + 0.11 * slub
    cord_lift = 1.0 + 0.055 * rip_height
    crease_ao = 0.93 + 0.12 * cloth_undul
    # Slight realistic pigment darkening in deep thread pits
    weave_ao = 0.96 + 0.06 * weave_height
    albedo *= (dye_var * cord_lift * crease_ao * weave_ao)[:, :, None]
    # Keep faint cool slate dye calibration without clipping blacks/lights
    albedo = np.clip(albedo, 0.025, 0.96)

    # Combined heightfield -> OpenGL +Y normal map (balanced crisp ripstop + gentle cloth crease relief!)
    height = 0.34 * rip_height + 0.12 * weave_height + 0.08 * slub + 0.46 * cloth_undul
    nrm_u8 = _height_to_opengl_normal(height, strength=3.6)

    # Matte cotton-nylon roughness strictly in [0.78, 0.92]
    # Raised ripstop nylon filaments slightly smoother (~0.79), recessed cotton pits rougher (~0.91)
    rgh = (
        0.905
        - 0.075 * rip_height
        - 0.025 * weave_height
        - 0.022 * (cid_hi.astype(np.float32) / 3.0)
        + 0.028 * (0.5 - slub)
        + 0.020 * (0.5 - cloth_undul)
    )
    rgh = np.clip(rgh, 0.78, 0.92)

    alb_u8 = np.clip(np.round(albedo * 255.0), 0, 255).astype(np.uint8)
    rgh_u8 = np.clip(np.round(rgh * 255.0), 0, 255).astype(np.uint8)

    _write_png_rgb_u8(OUT_DIR / "urban_camo_ripstop_albedo.png", alb_u8)
    _write_png_rgb_u8(OUT_DIR / "urban_camo_ripstop_normal.png", nrm_u8)
    _write_png_gray_u8(OUT_DIR / "urban_camo_ripstop_roughness.png", rgh_u8)

    props = {f"class_{k}": round(float((cid_hi == k).mean()), 4) for k in range(4)}
    return {
        "resolution": [res, res],
        "world_tile_m": WORLD_TILE_M,
        "camo_grid": [G, G],
        "min_pixel_mm": round(WORLD_TILE_M * 1000.0 / G, 3),
        "ripstop_grid_cells": RIP_CELLS,
        "ripstop_square_mm": round(WORLD_TILE_M * 1000.0 / RIP_CELLS, 3),
        "class_proportions": props,
        "albedo_mean_srgb": [round(float(alb_u8[:, :, c].mean()), 2) for c in range(3)],
        "roughness_range": [round(float(rgh.min()), 4), round(float(rgh.max()), 4)],
        "normal_stats": _normal_stats(nrm_u8),
    }


def build_camo_trim_dark(res: int = 1024) -> dict:
    """Build matte charcoal-slate heavy nylon webbing/stitch/binding twill (0.240 m tile)."""
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = xx / res
    v = yy / res

    base = _hex_to_rgb01(HEX_TRIM)
    # 2x2 diagonal tactical twill weave
    twill = 0.5 + 0.5 * np.cos(2.0 * math.pi * (u * 128.0 + v * 128.0))
    rib_v = 0.5 + 0.5 * np.cos(2.0 * math.pi * (v * 64.0))
    slub = _periodic_fbm(res, res, [(8, 64, 0.55), (16, 128, 0.45)], seed=1111)
    wear = _periodic_fbm(res, res, [(6, 6, 0.6), (16, 16, 0.4)], seed=1212)

    albedo = base[None, None, :] * (0.86 + 0.16 * twill + 0.10 * slub + 0.08 * wear)[:, :, None]
    albedo = np.clip(albedo, 0.04, 0.55)

    height = 0.50 * twill + 0.30 * rib_v + 0.20 * wear
    nrm_u8 = _height_to_opengl_normal(height, strength=3.4)
    rgh = np.clip(0.89 - 0.07 * twill - 0.03 * wear, 0.78, 0.92)

    alb_u8 = np.clip(np.round(albedo * 255.0), 0, 255).astype(np.uint8)
    rgh_u8 = np.clip(np.round(rgh * 255.0), 0, 255).astype(np.uint8)

    _write_png_rgb_u8(OUT_DIR / "camo_trim_dark_albedo.png", alb_u8)
    _write_png_rgb_u8(OUT_DIR / "camo_trim_dark_normal.png", nrm_u8)
    _write_png_gray_u8(OUT_DIR / "camo_trim_dark_roughness.png", rgh_u8)

    return {
        "resolution": [res, res],
        "world_tile_m": TRIM_TILE_M,
        "roughness_range": [round(float(rgh.min()), 4), round(float(rgh.max()), 4)],
        "normal_stats": _normal_stats(nrm_u8),
    }


def build_button_matte(res: int = 512) -> dict:
    """Build matte dark charcoal-slate melamine BDU pocket button PBR maps."""
    base = _hex_to_rgb01(HEX_BUTTON)
    grain = _periodic_fbm(res, res, [(16, 16, 0.4), (48, 48, 0.35), (96, 96, 0.25)], seed=1313)
    scuff = _periodic_fbm(res, res, [(6, 6, 0.65), (14, 14, 0.35)], seed=1414)
    albedo = np.clip(base[None, None, :] * (0.88 + 0.16 * scuff + 0.08 * grain)[:, :, None], 0.03, 0.40)
    height = 0.55 * grain + 0.45 * scuff
    nrm_u8 = _height_to_opengl_normal(height, strength=1.8)
    rgh = np.clip(0.58 - 0.09 * scuff + 0.04 * (grain - 0.5), 0.46, 0.64)

    alb_u8 = np.clip(np.round(albedo * 255.0), 0, 255).astype(np.uint8)
    rgh_u8 = np.clip(np.round(rgh * 255.0), 0, 255).astype(np.uint8)

    _write_png_rgb_u8(OUT_DIR / "bdu_button_matte_albedo.png", alb_u8)
    _write_png_rgb_u8(OUT_DIR / "bdu_button_matte_normal.png", nrm_u8)
    _write_png_gray_u8(OUT_DIR / "bdu_button_matte_roughness.png", rgh_u8)

    return {
        "resolution": [res, res],
        "roughness_range": [round(float(rgh.min()), 4), round(float(rgh.max()), 4)],
        "normal_stats": _normal_stats(nrm_u8),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = {
        "part": "02_camo_bdu_uniform",
        "urban_camo_ripstop": build_urban_camo_ripstop(2048),
        "camo_trim_dark": build_camo_trim_dark(1024),
        "bdu_button_matte": build_button_matte(512),
    }
    stats_path = PART_DIR / "_texture_generation_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
