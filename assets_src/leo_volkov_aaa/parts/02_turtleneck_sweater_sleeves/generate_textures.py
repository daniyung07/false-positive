"""Generate seamless tileable PBR texture sets for #03 Leo 'Ghost' Volkov's
Dark Charcoal Vertical Rib-Knit Tactical Turtleneck Sweater & Reinforced Elbow Patches.

Runs with Blender's bundled Python 3.13 (numpy 2.x, pure stdlib PNG writer — zero lock needed):
  /home/antigravity/tools/blender5/5.3/python/bin/python3.13 generate_textures.py

Texture sets written to textures/:
  1. rib_knit_{albedo,normal,roughness}.png (1024x1024, 0.180 m world tile):
     40 vertical wales per 0.180 m tile -> 4.50 mm authentic heavy military commando rib-knit
     with V-chevron knit stitches, recessed purl valleys, twisted yarn micro-ply, and organic wool slub.
     Designed strictly for native tiled UV0 (ZERO Nyquist zebra moire!).
  2. elbow_patch_{albedo,normal,roughness}.png (1024x1024, 0.120 m world tile):
     Heavy brushed matte dark-charcoal tonal twill-canvas reinforcement patch (#343434 target).

Hard invariants:
  - OpenGL +Y tangent-space normal maps (mean_B > 210, mean_R/G ~ 128, real micro-relief stddev).
  - Roughness strictly in [0.76, 0.92] (>= 0.045 hard law).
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

RIB_TILE_M = 0.180          # 40 vertical wales per 0.180 m -> 4.50 mm rib pitch
RIB_WALES_PER_TILE = 40
RIB_COURSES_PER_TILE = 76   # 2.37 mm vertical knit course pitch
PATCH_TILE_M = 0.120        # fine dense heavy twill reinforcement weave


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
        out += amp * _tile_noise(h, w, fx, fy, seed + i * 41)
        tot += amp
        amp *= 0.5
        f *= 2
    return out / max(1e-6, tot)


def _height_to_opengl_normal(height: np.ndarray, strength: float = 3.2) -> np.ndarray:
    """Convert seamless height [0,1] (row 0 = top) to OpenGL +Y tangent-space normal [0,1].

    In PNG image coords row 0 is top (V = 1), so +V (up) moves toward row - 1:
      dH/dU = (H[y, x+1] - H[y, x-1]) * 0.5
      dH/dV = (H[y-1, x] - H[y+1, x]) * 0.5   (OpenGL +Y up)
      N = normalize(-dH/dU * s, -dH/dV * s, 1)
    """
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
            n_u8[:, :, 2].mean() > 195.0
            and 95.0 <= n_u8[:, :, 0].mean() <= 165.0
            and 95.0 <= n_u8[:, :, 1].mean() <= 165.0
            and n_u8[:, :, 0].std() > 8.0
        ),
    }
    print(
        f"[tex] {name}: albedo_mean={res['albedo_mean_rgb']} std={res['albedo_std']} | "
        f"norm_mean={res['normal_mean_rgb']} std={res['normal_std_rgb']} | "
        f"rough={res['roughness_range']} mean={res['roughness_mean']}"
    )
    return res


def build_rib_knit_set(seed: int = 303) -> dict:
    """1024x1024 seamless heavy dark charcoal vertical rib-knit (40 wales / 0.18 m = 4.50 mm).

    Vertical ribs run along V (image Y) and repeat along U (image X).
    """
    n = 1024
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    u = xx / n
    v = yy / n

    # Subtle organic yarn-tension warp so ribs read as real knitted wool/cotton, not digital stripes
    wob_u = (_fbm(n, n, 4, 3, seed + 11) - 0.5) * 0.0022
    wob_v = (_fbm(n, n, 4, 3, seed + 23) - 0.5) * 0.0028

    u_w = (u + wob_u) * float(RIB_WALES_PER_TILE)
    v_w = (v + wob_v) * float(RIB_COURSES_PER_TILE)

    wale_id = np.floor(u_w) % float(RIB_WALES_PER_TILE)
    u_frac = u_w - np.floor(u_w)  # [0, 1) across one rib + valley period
    # Signed coordinate centered on raised rib crest: 0 at crest center, +/-1 at valley center
    s = (u_frac - 0.5) * 2.0

    # Raised rib (wale) profile: broad tactile rounded knit column separated by crisp recessed purl furrow
    # Using shaped cosine^1.35 so crests are fuller (~56% width) and valleys stay clean & well-defined
    cos_rib = 0.5 * (1.0 + np.cos(math.pi * s))
    rib_profile = np.power(np.clip(cos_rib, 0.0, 1.0), 1.28)

    # Authentic knitted V-chevron stitch loops along the raised wale!
    # Left & right legs of each knit V-loop angle upward from the center spine of the rib
    abs_s = np.abs(s)
    # Center stitch-spine cleft between left & right loop legs
    center_cleft = np.exp(-((abs_s / 0.13) ** 2)) * 0.18
    # Two plumped yarn legs peaking around |s| ~ 0.28
    leg_lobe = np.exp(-(((abs_s - 0.27) / 0.24) ** 2))
    # Interlocking V-chevron course wave along V
    # In PNG row-0=top (+V), shifting phase by +0.62*abs_s creates classic downward-pointing knit V loops
    chevron_phase = 2.0 * math.pi * (v_w + 0.58 * abs_s + 0.04 * np.sin(wale_id * 1.73))
    v_stitch = 0.5 + 0.5 * np.cos(chevron_phase)
    # Crisp stitch-loop rounding
    v_stitch_relief = np.power(np.clip(v_stitch, 0.0, 1.0), 0.85) * leg_lobe

    # Fine spun-yarn diagonal ply twist inside each yarn leg
    ply_sign = np.where(s >= 0.0, 1.0, -1.0)
    ply_phase = 2.0 * math.pi * (v_w * 3.0 + ply_sign * u_frac * 5.0)
    yarn_ply = (0.5 + 0.5 * np.sin(ply_phase)) * leg_lobe

    # Purl valley horizontal bump bars recessed between the raised vertical ribs
    valley_mask = np.clip(1.0 - rib_profile * 1.35, 0.0, 1.0)
    purl_bar = (0.5 + 0.5 * np.cos(2.0 * math.pi * (v_w + 0.5))) * valley_mask

    # Organic knitwear micro-variation (heathered yarn mottling, fiber fuzz, subtle per-wale tension)
    macro_mottle = _fbm(n, n, 3, 4, seed + 53)
    mid_mottle = _fbm(n, n, 8, 4, seed + 79)
    fine_fiber = _tile_noise(n, n, 256, 256, seed + 109)
    slub_v = _tile_noise(n, n, RIB_WALES_PER_TILE * 2, 16, seed + 131)
    wale_var = _tile_noise(n, n, RIB_WALES_PER_TILE, 4, seed + 157)

    # Combined height field [0..1]
    height = (
        0.58 * rib_profile
        - 0.12 * center_cleft * rib_profile
        + 0.21 * v_stitch_relief
        + 0.045 * yarn_ply
        + 0.08 * purl_bar
        + 0.055 * slub_v
        + 0.045 * fine_fiber
        + 0.03 * (mid_mottle - 0.5)
    )
    # Normalize robustly into [0.04, 0.96] for maximum tangent-normal fidelity
    h_lo, h_hi = float(np.percentile(height, 1.0)), float(np.percentile(height, 99.0))
    height = np.clip((height - h_lo) / max(1e-5, h_hi - h_lo), 0.0, 1.0)

    # Strong, tactile OpenGL +Y normal map so vertical 4.5 mm ribs read crisply at both full-body & macro range
    normal = _height_to_opengl_normal(height, strength=4.6)

    # Calibrated dark charcoal tactical rib-knit palette (blueprint #242523..#2E302F)
    # Slight neutral-charcoal/olive-graphite hue so AgX Punchy never turns cold blue or flat grey
    col_valley = _hex("#181917")   # deep recessed purl valley
    col_mid = _hex("#272927")      # core charcoal body
    col_crest = _hex("#363836")    # raised knit wale crest catching studio light
    col_heather = _hex("#3E403C")  # subtle spun wool heather fleck

    # Rib + stitch luminance modulation
    t_rib = np.clip(0.68 * rib_profile + 0.22 * v_stitch_relief + 0.10 * purl_bar, 0.0, 1.0)
    albedo = col_valley[None, None, :] * (1.0 - t_rib[:, :, None]) + col_crest[None, None, :] * t_rib[:, :, None]
    albedo = albedo * 0.72 + col_mid[None, None, :] * 0.28

    # Subtle heathered wool variation + per-wale knit tension + stitch-cleft micro-AO
    albedo *= 1.0 - 0.085 * center_cleft[:, :, None] * rib_profile[:, :, None]
    albedo *= 0.93 + 0.14 * (0.55 * macro_mottle + 0.45 * mid_mottle)[:, :, None]
    albedo *= 0.965 + 0.07 * wale_var[:, :, None]
    heather_mask = np.clip((fine_fiber - 0.64) * 2.2, 0.0, 1.0) * (0.4 + 0.6 * rib_profile) * 0.22
    albedo = albedo * (1.0 - heather_mask[:, :, None]) + col_heather[None, None, :] * heather_mask[:, :, None]
    albedo = np.clip(albedo, 0.0, 1.0)

    # Strictly matte heavy wool/cotton knit roughness in [0.78, 0.92]
    rough = (
        0.875
        - 0.068 * rib_profile
        - 0.025 * v_stitch_relief
        + 0.042 * valley_mask
        + (mid_mottle - 0.5) * 0.045
        + (fine_fiber - 0.5) * 0.030
    )
    rough = np.clip(rough, 0.78, 0.92)

    _write_png_rgb(OUT_DIR / "rib_knit_albedo.png", albedo)
    _write_png_rgb(OUT_DIR / "rib_knit_normal.png", normal)
    _write_png_rgb(OUT_DIR / "rib_knit_roughness.png", rough)
    return _stats("rib_knit", albedo, normal, rough)


def build_elbow_patch_set(seed: int = 607) -> dict:
    """1024x1024 seamless dark charcoal reinforced woven twill/canvas elbow patch (#343434 target).

    Smooth dense woven tonal reinforcement fabric contrasting authentically against the bold vertical rib-knit.
    """
    n = 1024
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    u = xx / n
    v = yy / n

    # Dense 2/1 diagonal tactical cotton-canvas twill (128 threads / 0.12 m tile -> ~0.94 mm fine weave)
    freq = 128.0
    twill_diag = 0.5 + 0.5 * np.sin(2.0 * math.pi * (u * freq + v * freq * 0.5))
    warp = 0.5 + 0.5 * np.sin(2.0 * math.pi * u * freq)
    weft = 0.5 + 0.5 * np.sin(2.0 * math.pi * v * freq)
    weave = 0.52 * twill_diag + 0.24 * warp + 0.24 * weft

    macro = _fbm(n, n, 3, 4, seed + 17)
    wear = _fbm(n, n, 7, 4, seed + 43)
    scuff = _fbm(n, n, 14, 3, seed + 71)
    fine = _tile_noise(n, n, 256, 256, seed + 97)
    slub = 0.5 * (_tile_noise(n, n, 24, 160, seed + 127) + _tile_noise(n, n, 160, 24, seed + 151))

    height = np.clip(
        0.48 * weave + 0.22 * slub + 0.14 * fine + 0.10 * wear + 0.06 * scuff,
        0.0,
        1.0,
    )
    normal = _height_to_opengl_normal(height, strength=2.9)

    # Blueprint swatch: sweater_elbow_patch_dark #343434 (tonal dark charcoal woven contrast)
    lo = _hex("#232423")
    base = _hex("#2F302F")
    hi = _hex("#3B3C3A")
    scuff_col = _hex("#464642")

    t = np.clip(0.42 * macro + 0.36 * wear + 0.22 * weave, 0.0, 1.0)
    albedo = lo[None, None, :] * (1.0 - t[:, :, None]) + hi[None, None, :] * t[:, :, None]
    albedo = albedo * 0.65 + base[None, None, :] * 0.35
    albedo += (weave[:, :, None] - 0.5) * 0.014 + (slub[:, :, None] - 0.5) * 0.012
    scuff_mask = np.clip((scuff - 0.58) * 1.8, 0.0, 1.0) * 0.18
    albedo = np.clip(
        albedo * (1.0 - scuff_mask[:, :, None]) + scuff_col[None, None, :] * scuff_mask[:, :, None],
        0.0,
        1.0,
    )

    # Slightly tighter/smoother matte canvas roughness [0.76, 0.89] (mean ~0.83 vs sweater ~0.86)
    rough = np.clip(
        0.825 + (wear - 0.5) * 0.08 - 0.03 * weave + 0.05 * scuff_mask + (fine - 0.5) * 0.03,
        0.76,
        0.89,
    )

    _write_png_rgb(OUT_DIR / "elbow_patch_albedo.png", albedo)
    _write_png_rgb(OUT_DIR / "elbow_patch_normal.png", normal)
    _write_png_rgb(OUT_DIR / "elbow_patch_roughness.png", rough)
    return _stats("elbow_patch", albedo, normal, rough)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "rib_tile_world_m": RIB_TILE_M,
        "rib_wales_per_tile": RIB_WALES_PER_TILE,
        "rib_pitch_mm": round(RIB_TILE_M * 1000.0 / RIB_WALES_PER_TILE, 2),
        "rib_courses_per_tile": RIB_COURSES_PER_TILE,
        "patch_tile_world_m": PATCH_TILE_M,
        "sets": [
            build_rib_knit_set(),
            build_elbow_patch_set(),
        ],
    }
    stats_path = PART_DIR / "_texture_generation_stats.json"
    stats_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[tex] Wrote {stats_path}")


if __name__ == "__main__":
    main()
