"""Generate crisp seamless procedural PBR textures for Marcus 'Zero' plate carrier vest.

Uses NumPy inside Blender's bundled Python + a raw zlib/struct PNG writer so Non-Color
normal and roughness maps are saved bit-exact with zero AgX/gamma distortion.
OpenGL +Y tangent-space normal maps (mean B > 180, verified against Gate 9).
"""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path

import numpy as np


OUT_DIR = Path(__file__).resolve().parent / "textures"


def _write_png_rgb(path: Path, arr_u8: np.ndarray) -> None:
    """Write an (H, W, 3) uint8 RGB array to PNG (top-to-bottom row order)."""
    h, w, c = arr_u8.shape
    assert c == 3 and arr_u8.dtype == np.uint8
    raw = np.concatenate([np.zeros((h, 1), dtype=np.uint8), arr_u8.reshape(h, w * 3)], axis=1).tobytes()

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, level=6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def _write_png_gray(path: Path, arr_u8: np.ndarray) -> None:
    """Write an (H, W) uint8 grayscale array to PNG."""
    h, w = arr_u8.shape
    assert arr_u8.dtype == np.uint8
    raw = np.concatenate([np.zeros((h, 1), dtype=np.uint8), arr_u8], axis=1).tobytes()

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, level=6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def _height_to_normal_opengl(height: np.ndarray, strength: float = 2.5) -> np.ndarray:
    """Convert periodic heightmap in [0,1] to OpenGL +Y tangent-space normal RGB uint8.

    In image rows (top=0, bottom=H-1): +V (OpenGL +Y) points UP (decreasing row index).
    So dH/dU = (H[r, c+1] - H[r, c-1]) * 0.5
       dH/dV = (H[r-1, c] - H[r+1, c]) * 0.5
    Normal = normalize(-dH/dU * strength, -dH/dV * strength, 1.0)
    """
    dh_du = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    dh_dv = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) * 0.5 * strength
    nx = -dh_du
    ny = -dh_dv
    nz = np.ones_like(height)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    rgb = np.stack([(nx * inv_len * 0.5 + 0.5), (ny * inv_len * 0.5 + 0.5), (nz * inv_len * 0.5 + 0.5)], axis=-1)
    return np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _tileable_fbm(res: int, octaves: int = 4, base_freq: int = 4, seed: int = 42) -> np.ndarray:
    """Generate smooth tileable 2D FBM noise in [0, 1] using FFT-filtered Gaussian noise."""
    rng = np.random.default_rng(seed)
    out = np.zeros((res, res), dtype=np.float32)
    amp = 0.5
    total = 0.0
    for o in range(octaves):
        freq = base_freq * (2 ** o)
        grid = rng.random((freq, freq), dtype=np.float32)
        # Smooth bicubic-like upsample via bilinear + wrapping
        coords = np.linspace(0, freq, res, endpoint=False, dtype=np.float32)
        ci = np.floor(coords).astype(np.int32)
        cf = coords - ci
        # Smoothstep
        cf = cf * cf * (3.0 - 2.0 * cf)
        ci1 = (ci + 1) % freq
        gx0 = grid[ci[:, None], ci[None, :]]
        gx1 = grid[ci[:, None], ci1[None, :]]
        gy0 = grid[ci1[:, None], ci[None, :]]
        gy1 = grid[ci1[:, None], ci1[None, :]]
        row0 = gx0 * (1.0 - cf[None, :]) + gx1 * cf[None, :]
        row1 = gy0 * (1.0 - cf[None, :]) + gy1 * cf[None, :]
        layer = row0 * (1.0 - cf[:, None]) + row1 * cf[:, None]
        out += layer * amp
        total += amp
        amp *= 0.52
    out /= max(1e-6, total)
    return np.clip(out, 0.0, 1.0)


def generate_cordura_1000d(res: int = 1024) -> None:
    """1000D ballistic Cordura heavy 2x2 basketweave nylon (readable dark navy-charcoal)."""
    cells = 128  # 128 yarn crossings per tile
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = (xx / res) * cells
    v = (yy / res) * cells
    iu = np.floor(u).astype(np.int32)
    iv = np.floor(v).astype(np.int32)
    fu = u - iu
    fv = v - iv

    # 2x2 basketweave parity
    warp_over = ((iu // 2 + iv // 2) % 2) == 0
    # Rounded yarn cross-sections
    profile_u = np.sin(np.pi * np.clip(fu, 0.0, 1.0)) ** 0.72
    profile_v = np.sin(np.pi * np.clip(fv, 0.0, 1.0)) ** 0.72

    # Subtle twist/over-under arch along yarn length
    arch_u = 0.70 + 0.30 * np.sin(np.pi * ((v * 0.5) % 1.0))
    arch_v = 0.70 + 0.30 * np.sin(np.pi * ((u * 0.5) % 1.0))

    h_warp = profile_u * arch_u
    h_weft = profile_v * arch_v
    height = np.where(warp_over, np.maximum(h_warp, h_weft * 0.35), np.maximum(h_weft, h_warp * 0.35))

    # Micro fiber roughness noise
    micro = _tileable_fbm(res, octaves=3, base_freq=64, seed=101)
    macro = _tileable_fbm(res, octaves=4, base_freq=6, seed=202)
    dust = _tileable_fbm(res, octaves=4, base_freq=10, seed=303)

    height = np.clip(height * 0.86 + micro * 0.14, 0.0, 1.0)

    # Color: blueprint cordura_navy #30343E (sRGB 48, 52, 62), slightly rich so yarn crowns read cleanly
    # Avoid crushing to pure black!
    base = np.array([45.0, 52.0, 68.0], dtype=np.float32)  # #2D3444
    crown = np.array([64.0, 74.0, 94.0], dtype=np.float32)  # #404A5E yarn specular ridge tint
    trough = np.array([26.0, 30.0, 40.0], dtype=np.float32)
    dust_col = np.array([72.0, 74.0, 78.0], dtype=np.float32)

    t_yarn = np.clip(height, 0.0, 1.0)[..., None]
    albedo = trough * (1.0 - t_yarn) + base * t_yarn
    # Slight highlight on top of warp/weft crowns + subtle thread hue variation (warp slightly bluer)
    albedo += (crown - base) * (np.clip((height - 0.62) / 0.38, 0.0, 1.0) ** 1.3)[..., None]
    warp_tint = np.where(warp_over, 1.0, -1.0)[..., None] * np.array([1.5, 2.0, 4.5], dtype=np.float32)
    albedo += warp_tint * 0.65
    # Subtle macro mottling + faint field dust wear
    albedo *= (0.86 + 0.28 * macro[..., None])
    dust_mask = np.clip((dust - 0.56) * 1.4, 0.0, 0.28)[..., None]
    albedo = albedo * (1.0 - dust_mask) + dust_col * dust_mask

    _write_png_rgb(OUT_DIR / "cordura_1000d_albedo.png", np.clip(albedo + 0.5, 0, 255).astype(np.uint8))

    # Normal: strong crisp weave relief (mean B stays ~225+)
    nrm = _height_to_normal_opengl(height, strength=3.4)
    _write_png_rgb(OUT_DIR / "cordura_1000d_normal.png", nrm)

    # Roughness: 0.72..0.88 strictly (>= 0.045), yarn crowns slightly smoother than crevices
    rough = 0.87 - 0.12 * height + 0.05 * (macro - 0.5) + 0.04 * (dust - 0.5)
    rough = np.clip(rough, 0.72, 0.88)
    _write_png_gray(OUT_DIR / "cordura_1000d_roughness.png", np.clip(rough * 255.0 + 0.5, 0, 255).astype(np.uint8))


def generate_molle_webbing(res: int = 512) -> None:
    """Heavy nylon MIL-W-17337 herringbone/grosgrain webbing normal + albedo."""
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = xx / res
    v = yy / res

    # Horizontal tight ribs + subtle diagonal herringbone chevron
    chev = np.abs(((v * 16.0) % 1.0) - 0.5) * 2.0
    rib = 0.5 + 0.5 * np.sin(2.0 * math.pi * (u * 96.0 + chev * 0.6))
    cross = 0.5 + 0.5 * np.sin(2.0 * math.pi * (v * 32.0))
    # Subtle raised border selvedge along top/bottom V edges
    edge = np.exp(-((v - 0.06) / 0.03) ** 2) + np.exp(-((v - 0.94) / 0.03) ** 2)
    fbm = _tileable_fbm(res, octaves=3, base_freq=12, seed=404)
    height = np.clip(0.55 * rib + 0.25 * cross + 0.18 * edge + 0.08 * fbm, 0.0, 1.0)

    base = np.array([38.0, 44.0, 58.0], dtype=np.float32)  # slightly darker crisp webbing navy
    hi = np.array([56.0, 64.0, 82.0], dtype=np.float32)
    albedo = base[None, None, :] * (0.86 + 0.24 * fbm[..., None]) + (hi - base) * (height[..., None] * 0.45)
    _write_png_rgb(OUT_DIR / "molle_webbing_albedo.png", np.clip(albedo + 0.5, 0, 255).astype(np.uint8))
    _write_png_rgb(OUT_DIR / "molle_webbing_normal.png", _height_to_normal_opengl(height, strength=3.0))


def generate_velcro_loop(res: int = 512) -> None:
    """Fuzzy matte loop-Velcro backing texture."""
    fbm1 = _tileable_fbm(res, octaves=4, base_freq=32, seed=505)
    fbm2 = _tileable_fbm(res, octaves=3, base_freq=96, seed=606)
    height = np.clip(0.52 * fbm1 + 0.48 * fbm2, 0.0, 1.0)
    # Dark muted charcoal-navy/olive-slate loop pile
    base = np.array([36.0, 39.0, 42.0], dtype=np.float32)
    albedo = base * (0.76 + 0.48 * height[..., None])
    _write_png_rgb(OUT_DIR / "velcro_loop_albedo.png", np.clip(albedo + 0.5, 0, 255).astype(np.uint8))
    _write_png_rgb(OUT_DIR / "velcro_loop_normal.png", _height_to_normal_opengl(height, strength=2.6))


def generate_id_patch(res: int = 512) -> None:
    """Weathered olive/charcoal rectangular Velcro ID/flag patch matching front.jpg."""
    # Aspect approx 8.0 x 4.6 cm mapped to UV [0..1]
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = xx / res
    v = yy / res  # v=0 top, v=1 bottom

    cloth = _tileable_fbm(res, octaves=4, base_freq=18, seed=707)
    wear = _tileable_fbm(res, octaves=4, base_freq=6, seed=808)
    weave = 0.5 + 0.25 * np.sin(2.0 * math.pi * u * 160.0) + 0.25 * np.sin(2.0 * math.pi * v * 96.0)

    # Muted olive-drab field (#4A4E41) matching blueprint + front.jpg
    bg = np.array([76.0, 80.0, 66.0], dtype=np.float32)
    thread_hi = np.array([102.0, 106.0, 88.0], dtype=np.float32)
    dark_thread = np.array([42.0, 44.0, 38.0], dtype=np.float32)

    # Merrowed outer stitch border
    dist_edge = np.minimum(np.minimum(u, 1.0 - u), np.minimum(v, 1.0 - v))
    border = (dist_edge < 0.065) & (dist_edge > 0.015)
    inner_line = (dist_edge < 0.095) & (dist_edge > 0.075)
    stitch_dash = np.sin(2.0 * math.pi * ((u + v) * 90.0)) > 0.0

    # Subdued organic tactical stripes & muted canton stars (matching understated front.jpg olive patch)
    in_flag = (u > 0.13) & (u < 0.87) & (v > 0.17) & (v < 0.83)
    stripe_idx = np.floor(((v - 0.17) / 0.66) * 7.0)
    is_light_stripe = in_flag & ((stripe_idx % 2) == 0)
    in_canton = (u > 0.13) & (u < 0.45) & (v > 0.17) & (v < 0.56)
    # Crisp subdued 5-point embroidered stars inside canton
    dot_grid = np.zeros_like(in_canton)
    for row in range(3):
        n_cols = 4 if row % 2 == 0 else 3
        cy = 0.245 + row * 0.115
        for col in range(n_cols):
            cx = (0.18 + col * 0.072) if n_cols == 4 else (0.216 + col * 0.072)
            dx = (u - cx) * 1.45
            dy = v - cy
            rr = np.sqrt(dx * dx + dy * dy)
            ang = np.arctan2(dy, dx) + math.pi * 0.5
            star_r = 0.017 + 0.010 * np.cos(5.0 * ang)
            dot_grid |= in_canton & (rr < star_r)

    albedo = bg[None, None, :] * (0.80 + 0.36 * cloth[..., None])
    albedo = np.where(is_light_stripe[..., None], thread_hi * (0.78 + 0.22 * weave[..., None]), albedo)
    albedo = np.where(in_canton[..., None], dark_thread * (0.94 + 0.22 * cloth[..., None]), albedo)
    albedo = np.where(dot_grid[..., None], thread_hi * (0.86 + 0.14 * weave[..., None]), albedo)
    # Slightly lighter dust fade + faint diagonal scuff across worn patch center
    scuff = np.clip(np.abs((u - 0.55) * 0.8 + (v - 0.50) * 0.5), 0.0, 1.0)
    dust_f = np.clip((wear - 0.34) * 0.9 + (1.0 - scuff) * 0.10, 0.0, 0.32)[..., None]
    albedo = albedo * (1.0 - dust_f) + np.array([104.0, 108.0, 92.0]) * dust_f
    albedo = np.where(border[..., None], dark_thread * 0.95 + (thread_hi - dark_thread) * 0.22 * stitch_dash[..., None], albedo)
    albedo = np.where(inner_line[..., None], dark_thread * 0.84, albedo)
    albedo = np.where((dist_edge <= 0.015)[..., None], dark_thread * 0.65, albedo)

    # Height for embroidery normal
    height = 0.35 + 0.20 * weave + 0.12 * cloth
    height = np.where(is_light_stripe, height + 0.16, height)
    height = np.where(dot_grid, height + 0.22, height)
    height = np.where(border, 0.82 + 0.12 * stitch_dash, height)
    height = np.where(dist_edge <= 0.015, 0.15, height)

    _write_png_rgb(OUT_DIR / "patch_id_albedo.png", np.clip(albedo + 0.5, 0, 255).astype(np.uint8))
    _write_png_rgb(OUT_DIR / "patch_id_normal.png", _height_to_normal_opengl(np.clip(height, 0.0, 1.0), strength=3.2))


def generate_pmag_and_hardware(res: int = 512) -> None:
    """Fine bead-blasted glass-reinforced polymer stipple normal + roughness."""
    rng = np.random.default_rng(909)
    fine = rng.random((res, res), dtype=np.float32)
    # Soft 3x3 average for realistic molded stipple grain
    blur = (
        fine
        + np.roll(fine, 1, 0) + np.roll(fine, -1, 0)
        + np.roll(fine, 1, 1) + np.roll(fine, -1, 1)
    ) / 5.0
    macro = _tileable_fbm(res, octaves=4, base_freq=8, seed=919)
    height = np.clip(0.65 * blur + 0.35 * macro, 0.0, 1.0)
    _write_png_rgb(OUT_DIR / "pmag_polymer_normal.png", _height_to_normal_opengl(height, strength=1.8))

    # Roughness for polymer mags: 0.45..0.58 strictly
    r_mag = np.clip(0.47 + 0.10 * macro + 0.03 * (blur - 0.5), 0.45, 0.58)
    _write_png_gray(OUT_DIR / "pmag_polymer_roughness.png", np.clip(r_mag * 255.0 + 0.5, 0, 255).astype(np.uint8))

    # Matte anodized hardware roughness: 0.35..0.48 strictly
    hw_macro = _tileable_fbm(res, octaves=4, base_freq=10, seed=929)
    r_hw = np.clip(0.37 + 0.10 * hw_macro + 0.02 * (blur - 0.5), 0.35, 0.48)
    _write_png_gray(OUT_DIR / "hardware_black_roughness.png", np.clip(r_hw * 255.0 + 0.5, 0, 255).astype(np.uint8))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generate_cordura_1000d(1024)
    generate_molle_webbing(512)
    generate_velcro_loop(512)
    generate_id_patch(512)
    generate_pmag_and_hardware(512)
    print(f"[generate_textures] Generated all textures in {OUT_DIR}")


if __name__ == "__main__":
    main()
