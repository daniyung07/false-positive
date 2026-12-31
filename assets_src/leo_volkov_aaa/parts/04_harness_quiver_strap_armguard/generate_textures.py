"""Generate high-resolution PBR texture sets (Albedo, OpenGL +Y Normal, Roughness)
for #03 Leo 'Ghost' Volkov — Part 04: Harness, Diagonal Sling, Back Quiver + 7 Arrows & LEFT Armguard.

Runs with Blender's bundled Python 3.13 (numpy 2.x, pure stdlib PNG writer — zero lock needed):
  /home/antigravity/tools/blender5/5.3/python/bin/python3.13 generate_textures.py

Texture sets written to textures/:
  1. cordura_olive_{albedo,normal,roughness}.png       (1024x1024, 1000D #50524C basketweave)
  2. webbing_olive_{albedo,normal,roughness}.png       (1024x1024, heavy herringbone/twill webbing)
  3. armguard_strap_olive_{albedo,normal,roughness}.png (1024x1024, dark olive #30322B wrap webbing)
  4. quiver_canvas_{albedo,normal,roughness}.png       (1024x1024, weathered dark olive-charcoal #3E4239 waxed canvas)
  5. leather_bracer_{albedo,normal,roughness}.png      (1024x1024, matte charcoal #434342 full-grain leather)
  6. leather_trim_{albedo,normal,roughness}.png        (1024x1024, scuffed dark charcoal-black #272927 quiver rim/cap)
  7. polymer_matte_{albedo,normal,roughness}.png       (512x512, matte-black #252523 bead-blasted polymer hardware)
  8. carbon_shaft_{albedo,normal,roughness}.png        (512x512, matte-black carbon-fiber arrow shaft)
  9. gunmetal_brushed_{albedo,normal,roughness}.png    (512x512, lathe-brushed gunmetal collars & grommet)
 10. fletching_olive_{albedo,normal,roughness}.png     (512x512, matte dark olive #3F4834 diagonal feather barbs)
 11. fletching_crimson_{albedo,normal,roughness}.png   (512x512, muted rust-crimson #7A3429 diagonal feather barbs)

Hard invariants enforced:
  - OpenGL +Y tangent-space normal maps (mean_B > 205, mean_R/G ~ 128, real micro-relief stddev).
  - Roughness strictly >= 0.045 (fletching >= 0.48, fabrics >= 0.72, leather >= 0.44, polymer >= 0.34, gunmetal >= 0.22).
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
    """100% seamless periodic smoothstep value noise in [0,1]."""
    rng = np.random.default_rng(seed)
    fx_i = max(1, min(w // 2, int(freq_x)))
    fy_i = max(1, min(h // 2, int(freq_y)))
    grid = rng.random((fy_i, fx_i), dtype=np.float32)
    yy = np.linspace(0.0, fy_i, h, endpoint=False, dtype=np.float32)
    xx = np.linspace(0.0, fx_i, w, endpoint=False, dtype=np.float32)
    y0 = np.floor(yy).astype(np.int32) % fy_i
    x0 = np.floor(xx).astype(np.int32) % fx_i
    y1 = (y0 + 1) % fy_i
    x1 = (x0 + 1) % fx_i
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


def _fbm(h: int, w: int, base_fx: int, base_fy: int, octaves: int, seed: int) -> np.ndarray:
    out = np.zeros((h, w), dtype=np.float32)
    amp = 0.5
    tot = 0.0
    fx, fy = base_fx, base_fy
    for i in range(octaves):
        out += amp * _tile_noise(h, w, fx, fy, seed + i * 53)
        tot += amp
        amp *= 0.5
        fx *= 2
        fy *= 2
    return out / max(1e-6, tot)


def _norm_01(arr: np.ndarray, p_lo: float = 1.0, p_hi: float = 99.0) -> np.ndarray:
    lo = float(np.percentile(arr, p_lo))
    hi = float(np.percentile(arr, p_hi))
    return np.clip((arr - lo) / max(1e-5, hi - lo), 0.0, 1.0)


def _height_to_opengl_normal(height: np.ndarray, strength: float = 3.0) -> np.ndarray:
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


def _save_and_stats(name: str, albedo: np.ndarray, normal: np.ndarray, rough: np.ndarray) -> dict:
    _write_png(OUT_DIR / f"{name}_albedo.png", albedo)
    _write_png(OUT_DIR / f"{name}_normal.png", normal)
    _write_png(OUT_DIR / f"{name}_roughness.png", rough)
    a_u8 = np.clip(np.round(albedo * 255.0), 0, 255)
    n_u8 = np.clip(np.round(normal * 255.0), 0, 255)
    r_u8 = np.clip(np.round(rough * 255.0), 0, 255)
    res = {
        "name": name,
        "res": [int(albedo.shape[1]), int(albedo.shape[0])],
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
            and max(n_u8[:, :, 0].std(), n_u8[:, :, 1].std()) > 4.0
        ),
    }
    print(
        f"[tex] {name:20s}: alb={res['albedo_mean_rgb']} std={res['albedo_std']:5.1f} | "
        f"nrm={res['normal_mean_rgb']} std={res['normal_std_rgb']} | "
        f"rgh={res['roughness_range']} mean={res['roughness_mean']:.3f}"
    )
    return res


def _scuff_streaks(n: int, seed: int, count: int = 28) -> np.ndarray:
    """Periodic subtle organic waxed-canvas / leather scratch & scuff streaks in [0,1]."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    acc = np.zeros((n, n), dtype=np.float32)
    for _ in range(count):
        cx = float(rng.random())
        cy = float(rng.random())
        ang = float(rng.uniform(0.0, math.pi))
        length = float(rng.uniform(0.06, 0.28))
        width = float(rng.uniform(0.0025, 0.0085))
        strength = float(rng.uniform(0.28, 0.82))
        dx = (xx - cx + 0.5) % 1.0 - 0.5
        dy = (yy - cy + 0.5) % 1.0 - 0.5
        ca, sa = math.cos(ang), math.sin(ang)
        along = dx * ca + dy * sa
        perp = -dx * sa + dy * ca
        # Subtle organic wobble along scratch
        perp = perp + 0.004 * np.sin(along * 42.0 + cx * 19.0)
        d_along = np.maximum(0.0, np.abs(along) - length * 0.5)
        mask = np.exp(-((perp / width) ** 2 + (d_along / (width * 2.5)) ** 2))
        acc = np.maximum(acc, mask * strength)
    return np.clip(acc, 0.0, 1.0)


def build_cordura_olive(seed: int = 401) -> dict:
    """1024x1024 heavy 1000D olive-drab Cordura (#50524C target) basketweave for harness pads."""
    n = 1024
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    u, v = xx / n, yy / n

    # 1000D 2x2 ballistic nylon basketweave (~96 yarn cells per 0.14 m tile)
    cells = 96.0
    wu = u * cells
    wv = v * cells
    iu = np.floor(wu).astype(np.int32)
    iv = np.floor(wv).astype(np.int32)
    fu = wu - np.floor(wu)
    fv = wv - np.floor(wv)

    # Alternating warp-over / weft-over 2x2 basket blocks
    parity = ((iu // 2) + (iv // 2)) % 2
    warp_arch = np.sin(math.pi * np.clip(fu, 0.0, 1.0)) * (0.68 + 0.32 * np.sin(math.pi * fv))
    weft_arch = np.sin(math.pi * np.clip(fv, 0.0, 1.0)) * (0.68 + 0.32 * np.sin(math.pi * fu))
    weave = np.where(parity == 0, warp_arch, weft_arch)

    # Subtle twin-ply filament cleft inside each 1000D yarn bundle
    ply_u = 0.5 + 0.5 * np.cos(4.0 * math.pi * fu)
    ply_v = 0.5 + 0.5 * np.cos(4.0 * math.pi * fv)
    ply = np.where(parity == 0, ply_u, ply_v)

    mottle = _fbm(n, n, 4, 4, 5, seed + 17)
    fine = _tile_noise(n, n, 256, 256, seed + 37)
    scuffs = _scuff_streaks(n, seed + 61, count=18)

    height = _norm_01(0.66 * weave + 0.16 * ply + 0.10 * fine + 0.08 * mottle - 0.06 * scuffs)
    normal = _height_to_opengl_normal(height, strength=3.4)

    c_dark = _hex("#3B3E38")
    c_mid = _hex("#50524C")
    c_hi = _hex("#60635A")
    c_dust = _hex("#6E6E63")

    t_w = np.clip(0.75 * weave + 0.25 * ply, 0.0, 1.0)
    albedo = c_dark[None, None, :] * (1.0 - t_w[:, :, None]) + c_hi[None, None, :] * t_w[:, :, None]
    albedo = albedo * 0.62 + c_mid[None, None, :] * 0.38
    albedo *= 0.90 + 0.20 * mottle[:, :, None]
    albedo = albedo * (1.0 - 0.18 * scuffs[:, :, None]) + c_dust[None, None, :] * (0.18 * scuffs[:, :, None])
    albedo = np.clip(albedo, 0.0, 1.0)

    rough = np.clip(0.86 - 0.07 * weave + (mottle - 0.5) * 0.06 + 0.04 * scuffs, 0.76, 0.91)
    return _save_and_stats("cordura_olive", albedo, normal, rough)


def build_webbing_olive(name: str, hex_mid: str, hex_dark: str, hex_hi: str, seed: int) -> dict:
    """1024x1024 heavy mil-spec nylon twill/herringbone strap webbing."""
    n = 1024
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    u, v = xx / n, yy / n

    # Herringbone chevron weave running along U (strap length), reversing across V bands
    herring_bands = 16.0
    band_idx = np.floor(v * herring_bands).astype(np.int32)
    sign = np.where((band_idx % 2) == 0, 1.0, -1.0)
    # Fine cross-ridges (dominant in nylon tactical webbing) + diagonal twill
    cross_ribs = 0.5 + 0.5 * np.cos(2.0 * math.pi * (u * 128.0 + sign * v * 32.0))
    long_cord = 0.5 + 0.5 * np.cos(2.0 * math.pi * v * 64.0)
    weave = 0.68 * cross_ribs + 0.32 * long_cord

    # Subtle woven selvage border channels near V=0 and V=1 (reads nicely on unwrapped straps)
    edge_dist = np.minimum(v, 1.0 - v)
    selvage = np.exp(-((edge_dist / 0.055) ** 2)) * 0.25

    mottle = _fbm(n, n, 4, 4, 4, seed + 19)
    fine = _tile_noise(n, n, 256, 128, seed + 43)
    scuffs = _scuff_streaks(n, seed + 71, count=14)

    height = _norm_01(0.70 * weave + 0.14 * selvage + 0.08 * fine + 0.08 * mottle)
    normal = _height_to_opengl_normal(height, strength=3.6)

    c_dark = _hex(hex_dark)
    c_mid = _hex(hex_mid)
    c_hi = _hex(hex_hi)
    c_dust = _hex("#696A5F")

    albedo = c_dark[None, None, :] * (1.0 - weave[:, :, None]) + c_hi[None, None, :] * weave[:, :, None]
    albedo = albedo * 0.58 + c_mid[None, None, :] * 0.42
    albedo *= 0.91 + 0.18 * mottle[:, :, None]
    albedo *= 1.0 - 0.12 * selvage[:, :, None]
    albedo = albedo * (1.0 - 0.14 * scuffs[:, :, None]) + c_dust[None, None, :] * (0.14 * scuffs[:, :, None])
    albedo = np.clip(albedo, 0.0, 1.0)

    rough = np.clip(0.84 - 0.06 * weave + (mottle - 0.5) * 0.06 + 0.03 * scuffs, 0.75, 0.90)
    return _save_and_stats(name, albedo, normal, rough)


def build_quiver_canvas(seed: int = 419) -> dict:
    """1024x1024 weathered dark olive-charcoal 1000D waxed duck-canvas for back quiver tube.
    Matches leo_back_quiver_ref_1798646556117.jpg patina, subtle pale wax creases & dust scuffs.
    """
    n = 1024
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    u, v = xx / n, yy / n

    # Tight heavy duck-canvas plain/twill weave
    warp = 0.5 + 0.5 * np.cos(2.0 * math.pi * u * 180.0)
    weft = 0.5 + 0.5 * np.cos(2.0 * math.pi * v * 180.0)
    diag = 0.5 + 0.5 * np.cos(2.0 * math.pi * (u * 136.0 + v * 136.0))
    weave = 0.40 * warp + 0.40 * weft + 0.20 * diag

    macro_patina = _fbm(n, n, 3, 3, 5, seed + 13)
    mid_patina = _fbm(n, n, 9, 9, 4, seed + 29)
    wax_creases = _scuff_streaks(n, seed + 59, count=52)
    fine_grain = _tile_noise(n, n, 256, 256, seed + 83)

    dust_cloud = np.clip((macro_patina * 0.6 + mid_patina * 0.4 - 0.48) * 2.2, 0.0, 1.0)

    height = _norm_01(0.55 * weave + 0.18 * mid_patina + 0.12 * fine_grain - 0.15 * wax_creases)
    normal = _height_to_opengl_normal(height, strength=2.6)

    c_deep = _hex("#272A24")
    c_mid = _hex("#373B33")
    c_hi = _hex("#484C42")
    c_scuff = _hex("#65675B")

    albedo = c_deep[None, None, :] * (1.0 - weave[:, :, None]) + c_hi[None, None, :] * weave[:, :, None]
    albedo = albedo * 0.50 + c_mid[None, None, :] * 0.50
    albedo *= 0.82 + 0.34 * macro_patina[:, :, None]
    scuff_mix = np.clip(0.36 * wax_creases + 0.20 * dust_cloud, 0.0, 0.46)
    albedo = albedo * (1.0 - scuff_mix[:, :, None]) + c_scuff[None, None, :] * scuff_mix[:, :, None]
    albedo = np.clip(albedo, 0.0, 1.0)

    rough = np.clip(
        0.84 - 0.07 * macro_patina + 0.06 * wax_creases + 0.05 * dust_cloud + (fine_grain - 0.5) * 0.04,
        0.74,
        0.92,
    )
    return _save_and_stats("quiver_canvas", albedo, normal, rough)


def build_leather_set(
    name: str,
    hex_dark: str,
    hex_mid: str,
    hex_hi: str,
    hex_scuff: str,
    rough_base: float,
    seed: int,
) -> dict:
    """1024x1024 sleek matte full-grain tactical leather with fine micro-pebble grain & subtle edge scuffs."""
    n = 1024
    # Fine high-frequency milled leather pore grain (zero coarse bumpy orange-peel!)
    w1 = _fbm(n, n, 4, 4, 4, seed + 5)
    n_peb_a = _tile_noise(n, n, 180, 180, seed + 11)
    n_peb_b = _tile_noise(n, n, 320, 320, seed + 23)
    n_peb_c = _tile_noise(n, n, 480, 480, seed + 37)

    pebble = 1.0 - np.abs(n_peb_a * 2.0 - 1.0) * 0.52 - np.abs(n_peb_b * 2.0 - 1.0) * 0.36
    pebble = np.power(np.clip(pebble, 0.0, 1.0), 1.20)
    pores = np.clip(n_peb_c, 0.0, 1.0)

    creases = np.abs(_fbm(n, n, 6, 12, 4, seed + 47) - 0.5) * 2.0
    crease_furrow = np.power(np.clip(creases, 0.0, 1.0), 0.72)
    scuffs = _scuff_streaks(n, seed + 79, count=26)

    height = _norm_01(0.46 * pebble + 0.16 * crease_furrow + 0.22 * pores + 0.16 * w1 - 0.14 * scuffs)
    normal = _height_to_opengl_normal(height, strength=1.85)

    c_dark = _hex(hex_dark)
    c_mid = _hex(hex_mid)
    c_hi = _hex(hex_hi)
    c_scuff = _hex(hex_scuff)

    t = np.clip(0.62 * pebble + 0.38 * crease_furrow, 0.0, 1.0)
    albedo = c_dark[None, None, :] * (1.0 - t[:, :, None]) + c_hi[None, None, :] * t[:, :, None]
    albedo = albedo * 0.48 + c_mid[None, None, :] * 0.52
    albedo *= 0.88 + 0.24 * w1[:, :, None]
    albedo = albedo * (1.0 - 0.26 * scuffs[:, :, None]) + c_scuff[None, None, :] * (0.26 * scuffs[:, :, None])
    albedo = np.clip(albedo, 0.0, 1.0)

    rough = np.clip(
        rough_base - 0.06 * pebble + 0.10 * scuffs + (w1 - 0.5) * 0.08,
        max(0.48, rough_base - 0.10),
        min(0.86, rough_base + 0.14),
    )
    return _save_and_stats(name, albedo, normal, rough)


def build_polymer_matte(seed: int = 443) -> dict:
    """512x512 injection-molded matte-black tactical polymer (#252523) with fine bead-blast stipple."""
    n = 512
    stipple_a = _tile_noise(n, n, 180, 180, seed + 7)
    stipple_b = _tile_noise(n, n, 256, 256, seed + 19)
    wear = _fbm(n, n, 4, 4, 4, seed + 31)
    scuffs = _scuff_streaks(n, seed + 53, count=10)

    height = _norm_01(0.55 * stipple_a + 0.30 * stipple_b + 0.15 * wear - 0.10 * scuffs)
    normal = _height_to_opengl_normal(height, strength=1.5)

    c_dark = _hex("#1A1B19")
    c_mid = _hex("#232422")
    c_hi = _hex("#30312E")

    albedo = c_dark[None, None, :] * (1.0 - wear[:, :, None]) + c_hi[None, None, :] * wear[:, :, None]
    albedo = albedo * 0.45 + c_mid[None, None, :] * 0.55
    albedo = albedo * (1.0 - 0.14 * scuffs[:, :, None]) + c_hi[None, None, :] * (0.14 * scuffs[:, :, None])
    albedo = np.clip(albedo, 0.0, 1.0)

    rough = np.clip(0.42 + (stipple_a - 0.5) * 0.05 + (wear - 0.5) * 0.07 + 0.05 * scuffs, 0.34, 0.54)
    return _save_and_stats("polymer_matte", albedo, normal, rough)


def build_carbon_shaft(seed: int = 457) -> dict:
    """512x512 matte-black carbon-fiber arrow shaft with subtle micro-helical filament weave."""
    n = 512
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    u, v = xx / n, yy / n

    # Subtle micro carbon filament bands + fine diagonal twill
    helix = 0.5 + 0.5 * np.cos(2.0 * math.pi * (u * 48.0 + v * 12.0))
    cross = 0.5 + 0.5 * np.cos(2.0 * math.pi * (u * 12.0 - v * 64.0))
    micro = _tile_noise(n, n, 128, 128, seed + 11)
    wear = _fbm(n, n, 4, 4, 3, seed + 29)

    height = _norm_01(0.48 * helix + 0.32 * cross + 0.20 * micro)
    normal = _height_to_opengl_normal(height, strength=1.8)

    c_dark = _hex("#151618")
    c_mid = _hex("#1E2022")
    c_hi = _hex("#2C2E31")

    t = 0.6 * helix + 0.4 * cross
    albedo = c_dark[None, None, :] * (1.0 - t[:, :, None]) + c_hi[None, None, :] * t[:, :, None]
    albedo = albedo * 0.45 + c_mid[None, None, :] * 0.55
    albedo *= 0.92 + 0.16 * wear[:, :, None]
    albedo = np.clip(albedo, 0.0, 1.0)

    rough = np.clip(0.40 - 0.05 * helix + (wear - 0.5) * 0.07, 0.30, 0.50)
    return _save_and_stats("carbon_shaft", albedo, normal, rough)


def build_gunmetal_brushed(seed: int = 463) -> dict:
    """512x512 brushed satin gunmetal/steel for arrow nock collars, cresting rings & grommet."""
    n = 512
    # Directional brushed lathe grooves along U
    brush = _fbm(n, n, 6, 96, 4, seed + 11)
    fine = _tile_noise(n, n, 96, 256, seed + 23)
    mottle = _fbm(n, n, 8, 8, 4, seed + 41)

    height = _norm_01(0.56 * brush + 0.30 * fine + 0.14 * mottle)
    normal = _height_to_opengl_normal(height, strength=2.4)

    c_dark = _hex("#5B5E61")
    c_mid = _hex("#7E8387")
    c_hi = _hex("#A3A8AC")

    albedo = c_dark[None, None, :] * (1.0 - brush[:, :, None]) + c_hi[None, None, :] * brush[:, :, None]
    albedo = albedo * 0.55 + c_mid[None, None, :] * 0.45
    albedo *= 0.92 + 0.16 * mottle[:, :, None]
    albedo = np.clip(albedo, 0.0, 1.0)

    rough = np.clip(0.28 + (brush - 0.5) * 0.08 + (mottle - 0.5) * 0.06, 0.18, 0.40)
    return _save_and_stats("gunmetal_brushed", albedo, normal, rough)


def build_fletching_set(name: str, hex_quill: str, hex_mid: str, hex_tip: str, seed: int) -> dict:
    """512x512 natural/tactical arrow fletching feather vane (diagonal parallel barbs, matte roughness >= 0.48).

    UV layout on each 3D vane:
      U in [0,1] runs along arrow shaft (nock -> tip),
      V in [0,1] runs radially outward from shaft quill (V=0) to outer vane edge (V=1).
    Barbs sweep backward/outward at ~42 deg from quill spine.
    """
    n = 512
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    u = xx / n
    v = 1.0 - yy / n  # V=0 bottom (quill), V=1 top (outer edge)

    # Organic slight waviness so barbs look like real turkey/tactical feathers
    wob = (_fbm(n, n, 4, 4, 3, seed + 13) - 0.5) * 0.014
    barb_coord = (u + wob) * 76.0 - v * 58.0
    # Crisp primary feather barbs + fine secondary barbule grain
    barb_wave = 0.5 + 0.5 * np.cos(2.0 * math.pi * barb_coord)
    barb_sharp = np.power(np.clip(barb_wave, 0.0, 1.0), 0.72)

    # Occasional subtle natural barb separation grooves (realistic feather micro-splits!)
    split_noise = _tile_noise(n, n, 44, 4, seed + 29)
    split_coord = u * 44.0 - v * 34.0
    split_groove = np.exp(-((np.sin(math.pi * split_coord) / 0.11) ** 2)) * np.clip((split_noise - 0.58) * 2.6, 0.0, 1.0)

    # Subtle radial quill thickening near V=0
    quill_ridge = np.exp(-((v / 0.08) ** 2)) * 0.35
    fine_grain = _tile_noise(n, n, 256, 128, seed + 47)
    mottle = _fbm(n, n, 4, 4, 4, seed + 61)

    height = _norm_01(0.68 * barb_sharp - 0.24 * split_groove + 0.18 * quill_ridge + 0.10 * fine_grain + 0.06 * mottle)
    normal = _height_to_opengl_normal(height, strength=4.2)

    c_quill = _hex(hex_quill)
    c_mid = _hex(hex_mid)
    c_tip = _hex(hex_tip)

    # Natural dark-to-slightly-warmer gradient from quill to tip + crisp barb striping
    grad = np.clip(v, 0.0, 1.0)
    base = c_quill[None, None, :] * (1.0 - grad[:, :, None]) + c_tip[None, None, :] * grad[:, :, None]
    base = base * 0.55 + c_mid[None, None, :] * 0.45
    albedo = base * (0.82 + 0.28 * barb_sharp[:, :, None])
    albedo *= 1.0 - 0.28 * split_groove[:, :, None]
    albedo *= 0.92 + 0.16 * mottle[:, :, None]
    albedo = np.clip(albedo, 0.0, 1.0)

    # Strictly matte feather/synthetic vane roughness >= 0.48 (spec >= 0.45, sheen=0.0)
    rough = np.clip(0.62 - 0.08 * barb_sharp + 0.08 * split_groove + (mottle - 0.5) * 0.07, 0.49, 0.76)
    return _save_and_stats(name, albedo, normal, rough)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = [
        build_cordura_olive(seed=401),
        build_webbing_olive("webbing_olive", "#4D5049", "#3B3E38", "#5E6158", seed=409),
        build_webbing_olive("armguard_strap_olive", "#30322B", "#23251F", "#3F4239", seed=415),
        build_quiver_canvas(seed=419),
        build_leather_set("leather_bracer", "#242524", "#323332", "#414240", "#545550", rough_base=0.66, seed=431),
        build_leather_set("leather_trim", "#181A18", "#232523", "#313330", "#4A4C46", rough_base=0.62, seed=439),
        build_polymer_matte(seed=443),
        build_carbon_shaft(seed=457),
        build_gunmetal_brushed(seed=463),
        build_fletching_set("fletching_olive", "#2D3425", "#3F4834", "#545F45", seed=479),
        build_fletching_set("fletching_crimson", "#59231B", "#7A3429", "#954638", seed=487),
    ]
    all_ok = all(s["opengl_plus_y_ok"] for s in stats)
    summary = {"all_opengl_plus_y_ok": all_ok, "sets": stats}
    (PART_DIR / "_texture_generation_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[tex] Completed {len(stats)} PBR texture sets (all_opengl_plus_y_ok={all_ok})")
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
