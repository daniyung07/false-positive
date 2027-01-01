"""Generate crisp 1024x1024 seamless PBR texture sets for Jax Okafor's
06_greaves_kneepads_boots (matte-charcoal EOD polymer #1F2325, oiled full-grain
matte-black combat boot leather #171B1F, rugged Vibram rubber, neoprene pads,
heavy nylon webbing, and matte dark-gunmetal hardware).

Run inside Blender 5.3.1 (uses Blender's bundled numpy + PNG saver):
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --factory-startup --python generate_textures.py

Outputs 18 PNGs under ./textures/ (OpenGL +Y tangent-space normals, mean_B > 180.0,
roughness strictly >= 0.048 >= 0.045 / 12/255):
  - jax_greave_polymer_{albedo,normal,roughness}.png
  - jax_boot_leather_{albedo,normal,roughness}.png
  - jax_vibram_rubber_{albedo,normal,roughness}.png
  - jax_neoprene_pad_{albedo,normal,roughness}.png
  - jax_strap_webbing_{albedo,normal,roughness}.png
  - jax_hardware_gunmetal_{albedo,normal,roughness}.png
"""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np


OUT_DIR = Path(__file__).resolve().parent / "textures"
SIZE = 1024
MIN_ROUGH = 0.048  # Strictly >= 0.045 (rounds safely >= 13/255 in 8-bit PNG)


# ---------------------------------------------------------------------------
# Periodic seamless noise & OpenGL +Y tangent-space normal helpers
# ---------------------------------------------------------------------------

def _hash2(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    n = (
        ix.astype(np.uint64) * np.uint64(374761393)
        + iy.astype(np.uint64) * np.uint64(668265263)
        + np.uint64(seed * 1442695041)
    )
    n = (n ^ (n >> np.uint64(13))) * np.uint64(1274126177)
    n = n ^ (n >> np.uint64(16))
    return (n & np.uint64(0xFFFFFF)).astype(np.float32) / float(0x1000000)


def tileable_value_noise(size: int, freq: int, seed: int) -> np.ndarray:
    coords = (np.arange(size, dtype=np.float32) / size) * freq
    i0 = np.floor(coords).astype(np.int64) % freq
    t = coords - np.floor(coords)
    u = t * t * (3.0 - 2.0 * t)

    gx0, gy0 = np.meshgrid(i0, i0, indexing="xy")
    gx1 = (gx0 + 1) % freq
    gy1 = (gy0 + 1) % freq
    ux, uy = np.meshgrid(u, u, indexing="xy")

    v00 = _hash2(gx0, gy0, seed)
    v10 = _hash2(gx1, gy0, seed)
    v01 = _hash2(gx0, gy1, seed)
    v11 = _hash2(gx1, gy1, seed)

    nx0 = v00 + (v10 - v00) * ux
    nx1 = v01 + (v11 - v01) * ux
    return nx0 + (nx1 - nx0) * uy


def tileable_fbm(size: int, base_freq: int = 8, octaves: int = 5, seed: int = 1) -> np.ndarray:
    out = np.zeros((size, size), dtype=np.float32)
    amp = 0.5
    norm = 0.0
    freq = base_freq
    for o in range(octaves):
        out += amp * tileable_value_noise(size, min(size // 2, freq), seed + o * 43)
        norm += amp
        amp *= 0.5
        freq *= 2
    return out / max(norm, 1e-6)


def tileable_worley_pebble(size: int, cells: int = 48, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fx = rng.uniform(0.14, 0.86, (cells, cells)).astype(np.float32)
    fy = rng.uniform(0.14, 0.86, (cells, cells)).astype(np.float32)

    px = (np.arange(size, dtype=np.float32) / size) * cells
    py = (np.arange(size, dtype=np.float32) / size) * cells
    gx, gy = np.meshgrid(px, py, indexing="xy")
    ix = np.floor(gx).astype(np.int64) % cells
    iy = np.floor(gy).astype(np.int64) % cells

    d1 = np.full((size, size), 10.0, dtype=np.float32)
    d2 = np.full((size, size), 10.0, dtype=np.float32)
    for oy in (-1, 0, 1):
        ny = (iy + oy) % cells
        for ox in (-1, 0, 1):
            nx = (ix + ox) % cells
            dx = (ix + ox + fx[ny, nx]) - gx
            dy = (iy + oy + fy[ny, nx]) - gy
            dist = np.sqrt(dx * dx + dy * dy)
            closer = dist < d1
            d2 = np.where(closer, d1, np.minimum(d2, dist))
            d1 = np.where(closer, dist, d1)
    edge = np.clip((d2 - d1) * 1.95, 0.0, 1.0)
    return np.sqrt(np.clip(edge, 0.0, 1.0))


def tileable_scratches(size: int, count: int = 55, seed: int = 33) -> np.ndarray:
    """Periodic thin micro-scuffs/abrasions for injection-molded polymer armor."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.linspace(0, 1, size, endpoint=False, dtype=np.float32),
        np.linspace(0, 1, size, endpoint=False, dtype=np.float32),
        indexing="ij",
    )
    out = np.zeros((size, size), dtype=np.float32)
    for _ in range(count):
        cx = rng.uniform(0.0, 1.0)
        cy = rng.uniform(0.0, 1.0)
        ang = rng.uniform(0.0, np.pi)
        length = rng.uniform(0.03, 0.14)
        width = rng.uniform(0.0009, 0.0024)
        strength = rng.uniform(0.28, 0.78)
        ca, sa = np.cos(ang), np.sin(ang)
        dx = ((xx - cx + 0.5) % 1.0) - 0.5
        dy = ((yy - cy + 0.5) % 1.0) - 0.5
        u = dx * ca + dy * sa
        v = -dx * sa + dy * ca
        mask_u = np.clip(1.0 - (np.abs(u) / (length * 0.5)) ** 4, 0.0, 1.0)
        mask_v = np.exp(-((v / width) ** 2))
        out = np.maximum(out, mask_u * mask_v * strength)
    return out


def height_to_normal_opengl(height: np.ndarray, strength: float = 4.0) -> np.ndarray:
    """Convert periodic heightfield [0,1] (row 0 = top / V=1) to OpenGL +Y tangent normal [0,1]."""
    h = height.astype(np.float32)
    dh_dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    # OpenGL +Y = V increasing = UP = row decreasing (row-1 - row+1)
    dh_dy = (np.roll(h, 1, axis=0) - np.roll(h, -1, axis=0)) * 0.5 * strength
    nx = -dh_dx
    ny = -dh_dy
    nz = np.ones_like(h, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack((nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5), axis=-1)
    return np.clip(rgb, 0.0, 1.0)


def save_png(arr: np.ndarray, path: Path, colorspace: str = "sRGB") -> None:
    h, w = arr.shape[:2]
    rgba = np.ones((h, w, 4), dtype=np.float32)
    if arr.ndim == 2:
        rgba[..., 0] = arr
        rgba[..., 1] = arr
        rgba[..., 2] = arr
    else:
        rgba[..., :3] = arr
    rgba_bl = np.flipud(np.clip(rgba, 0.0, 1.0))

    img = bpy.data.images.new(name=path.stem, width=w, height=h, alpha=False, float_buffer=False)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(rgba_bl.ravel())
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    stats = rgba[..., :3].mean(axis=(0, 1))
    std = rgba[..., :3].std(axis=(0, 1))
    print(f"[tex] {path.name:38s} cs={colorspace:9s} mean={stats.round(3)} std={std.round(3)}")


# ---------------------------------------------------------------------------
# 6 Texture Sets for Heavy EOD Knee Caps, Shin Greaves, Instep Guards & Boots
# ---------------------------------------------------------------------------

def gen_greave_polymer() -> None:
    """Heavy matte-charcoal EOD hard-shell ballistic polymer (#1F2325, stippled mold grain + dry dust/scuffs)."""
    stipple_fine = tileable_fbm(SIZE, base_freq=96, octaves=3, seed=11)
    stipple_med = tileable_worley_pebble(SIZE, cells=92, seed=29)
    fbm_macro = tileable_fbm(SIZE, base_freq=5, octaves=5, seed=107)
    fbm_dust = tileable_fbm(SIZE, base_freq=9, octaves=5, seed=131)
    scratches = tileable_scratches(SIZE, count=68, seed=149)

    # Molded matte polymer stipple with shallow recessed abrasion scratches
    height = 0.56 * stipple_fine + 0.34 * stipple_med + 0.10 * fbm_macro - 0.38 * scratches
    height = np.clip(height, 0.0, 1.0)

    # Blueprint greave_polymer_charcoal = #1F2325 -> sRGB (0.122, 0.137, 0.145)
    # Slightly lifted on exposed weathered patches for crisp AgX readability matching front.jpg/left_profile.jpg
    base = np.array([0.145, 0.156, 0.160], dtype=np.float32)
    mottle = 0.86 + 0.28 * fbm_macro + 0.12 * (stipple_med - 0.5)
    albedo = base[None, None, :] * mottle[..., None]

    # Dry urban concrete dust scuffs & faint light scratches
    dust_color = np.array([0.275, 0.270, 0.252], dtype=np.float32)
    dust_mask = np.clip((fbm_dust - 0.52) * 2.1, 0.0, 1.0) * 0.36
    albedo = albedo * (1.0 - dust_mask[..., None]) + dust_color[None, None, :] * dust_mask[..., None]

    scuff_color = np.array([0.295, 0.302, 0.305], dtype=np.float32)
    scuff_mask = np.clip(scratches * 0.72, 0.0, 0.52)
    albedo = albedo * (1.0 - scuff_mask[..., None]) + scuff_color[None, None, :] * scuff_mask[..., None]
    albedo = np.clip(albedo, 0.09, 0.34)

    # Matte injection-molded polymer (satin-matte shell, dusty areas rougher, scratches slightly glossier)
    rough = np.clip(
        0.54 + 0.16 * dust_mask + 0.10 * (fbm_macro - 0.5) - 0.10 * scuff_mask - 0.06 * (stipple_med - 0.5),
        0.38,
        0.78,
    )
    normal = height_to_normal_opengl(height, strength=4.8)

    save_png(albedo, OUT_DIR / "jax_greave_polymer_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "jax_greave_polymer_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "jax_greave_polymer_roughness.png", "Non-Color")


def gen_boot_leather() -> None:
    """Oiled full-grain matte-black military combat boot leather (#171B1F, pebble + flex creases + dry field dust)."""
    pebble_big = tileable_worley_pebble(SIZE, cells=56, seed=37)
    pebble_fine = tileable_worley_pebble(SIZE, cells=120, seed=83)
    fbm_wear = tileable_fbm(SIZE, base_freq=6, octaves=5, seed=211)
    warp_n = tileable_fbm(SIZE, base_freq=7, octaves=4, seed=223)
    fbm_dust = tileable_fbm(SIZE, base_freq=10, octaves=4, seed=241)
    scratches = tileable_scratches(SIZE, count=36, seed=257)

    yy, xx = np.meshgrid(
        np.linspace(0, 1, SIZE, endpoint=False, dtype=np.float32),
        np.linspace(0, 1, SIZE, endpoint=False, dtype=np.float32),
        indexing="ij",
    )
    creases = np.abs(np.sin((yy * 5.0 + warp_n * 1.8) * np.pi)) ** 0.40
    height = 0.48 * pebble_big + 0.24 * pebble_fine + 0.28 * creases - 0.22 * scratches
    height = np.clip(height, 0.0, 1.0)

    # Blueprint boot_leather_black = #171B1F -> sRGB (0.090, 0.106, 0.122)
    base = np.array([0.118, 0.128, 0.138], dtype=np.float32)
    wear = 0.84 + 0.30 * fbm_wear + 0.20 * (pebble_big - 0.5)
    albedo = base[None, None, :] * wear[..., None]

    # Dry grey-brown concrete dust settled subtly into leather pebble grain & creases
    dust_color = np.array([0.235, 0.228, 0.212], dtype=np.float32)
    dust_mask = np.clip((fbm_dust - 0.50) * 1.9, 0.0, 1.0) * (0.45 + 0.55 * (1.0 - creases)) * 0.42
    albedo = albedo * (1.0 - dust_mask[..., None]) + dust_color[None, None, :] * dust_mask[..., None]

    scuff_mask = np.clip(scratches * 0.45, 0.0, 0.32)
    albedo = np.clip(albedo + scuff_mask[..., None] * np.array([0.048, 0.046, 0.042], dtype=np.float32), 0.07, 0.30)

    rough = np.clip(
        0.52 - 0.10 * pebble_big + 0.20 * dust_mask + 0.07 * (1.0 - creases) + 0.06 * (fbm_wear - 0.5),
        0.38,
        0.74,
    )
    normal = height_to_normal_opengl(height, strength=6.0)

    save_png(albedo, OUT_DIR / "jax_boot_leather_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "jax_boot_leather_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "jax_boot_leather_roughness.png", "Non-Color")


def gen_vibram_rubber() -> None:
    """Rugged matte vulcanized Vibram combat boot rubber (micro-grit stipple + dried urban mud dust)."""
    grit_coarse = tileable_worley_pebble(SIZE, cells=86, seed=307)
    grit_fine = tileable_fbm(SIZE, base_freq=112, octaves=3, seed=313)
    fbm_macro = tileable_fbm(SIZE, base_freq=6, octaves=5, seed=331)
    fbm_dust = tileable_fbm(SIZE, base_freq=11, octaves=4, seed=347)

    height = 0.46 * grit_coarse + 0.44 * grit_fine + 0.10 * fbm_macro
    # Dark matte charcoal vulcanized rubber (#191B1C .. #292B29 dusted)
    base = np.array([0.112, 0.115, 0.116], dtype=np.float32)
    albedo = base[None, None, :] * (0.85 + 0.26 * fbm_macro)[..., None]

    dust_color = np.array([0.245, 0.236, 0.214], dtype=np.float32)
    dust_mask = np.clip((fbm_dust - 0.44) * 1.8, 0.0, 1.0) * 0.46
    albedo = albedo * (1.0 - dust_mask[..., None]) + dust_color[None, None, :] * dust_mask[..., None]
    albedo = np.clip(albedo, 0.08, 0.30)

    rough = np.clip(0.76 + 0.12 * dust_mask + 0.07 * (fbm_macro - 0.5) - 0.05 * grit_coarse, 0.64, 0.92)
    normal = height_to_normal_opengl(height, strength=6.4)

    save_png(albedo, OUT_DIR / "jax_vibram_rubber_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "jax_vibram_rubber_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "jax_vibram_rubber_roughness.png", "Non-Color")


def gen_neoprene_pad() -> None:
    """Dense ribbed closed-cell jersey neoprene backing pad & padded boot ankle collar."""
    yy, xx = np.meshgrid(
        np.linspace(0, 1, SIZE, endpoint=False, dtype=np.float32),
        np.linspace(0, 1, SIZE, endpoint=False, dtype=np.float32),
        indexing="ij",
    )
    pi2 = 2.0 * np.pi
    rib = 0.5 + 0.5 * np.sin(pi2 * xx * 96.0)
    knit = 0.5 + 0.5 * np.sin(pi2 * yy * 192.0 + 0.65 * np.sin(pi2 * xx * 96.0))
    fbm = tileable_fbm(SIZE, base_freq=7, octaves=4, seed=419)

    height = 0.48 * rib + 0.34 * knit + 0.18 * fbm
    base = np.array([0.130, 0.135, 0.138], dtype=np.float32)
    albedo = np.clip(base[None, None, :] * (0.86 + 0.20 * fbm + 0.12 * (rib - 0.5))[..., None], 0.08, 0.26)
    rough = np.clip(0.82 - 0.06 * rib + 0.08 * (fbm - 0.5), 0.72, 0.93)
    normal = height_to_normal_opengl(height, strength=5.2)

    save_png(albedo, OUT_DIR / "jax_neoprene_pad_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "jax_neoprene_pad_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "jax_neoprene_pad_roughness.png", "Non-Color")


def gen_strap_webbing() -> None:
    """Heavy ballistic nylon retention strap webbing (herringbone twill + selvedge ribs)."""
    yy, xx = np.meshgrid(
        np.linspace(0, 1, SIZE, endpoint=False, dtype=np.float32),
        np.linspace(0, 1, SIZE, endpoint=False, dtype=np.float32),
        indexing="ij",
    )
    pi2 = 2.0 * np.pi
    # Herringbone V-twill pattern oriented cleanly along U
    zig = np.abs(((yy * 16.0) % 1.0) - 0.5) * 2.0
    twill = 0.5 + 0.5 * np.sin(pi2 * (xx * 72.0 + zig * 4.0))
    cross = 0.5 + 0.5 * np.sin(pi2 * yy * 144.0)
    fbm = tileable_fbm(SIZE, base_freq=6, octaves=4, seed=521)

    height = 0.56 * twill + 0.30 * cross + 0.14 * fbm
    base = np.array([0.160, 0.165, 0.168], dtype=np.float32)
    albedo = np.clip(base[None, None, :] * (0.86 + 0.22 * fbm + 0.16 * (twill - 0.5))[..., None], 0.10, 0.30)
    rough = np.clip(0.84 - 0.08 * twill + 0.07 * (fbm - 0.5), 0.72, 0.94)
    normal = height_to_normal_opengl(height, strength=6.2)

    save_png(albedo, OUT_DIR / "jax_strap_webbing_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "jax_strap_webbing_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "jax_strap_webbing_roughness.png", "Non-Color")


def gen_hardware_gunmetal() -> None:
    """Matte anodized black / dark gunmetal Fastex buckles, lace eyelets & hex rivets."""
    yy, xx = np.meshgrid(
        np.linspace(0, 1, SIZE, endpoint=False, dtype=np.float32),
        np.linspace(0, 1, SIZE, endpoint=False, dtype=np.float32),
        indexing="ij",
    )
    del yy
    brush = tileable_fbm(SIZE, base_freq=64, octaves=3, seed=601)
    streak = 0.5 + 0.5 * np.sin(2.0 * np.pi * xx * 210.0 + brush * 1.4)
    fbm = tileable_fbm(SIZE, base_freq=8, octaves=4, seed=619)

    height = 0.45 * streak + 0.35 * brush + 0.20 * fbm
    base = np.array([0.185, 0.194, 0.200], dtype=np.float32)
    albedo = np.clip(base[None, None, :] * (0.86 + 0.24 * fbm + 0.10 * (streak - 0.5))[..., None], 0.11, 0.34)
    rough = np.clip(0.38 + 0.12 * (fbm - 0.5) - 0.06 * streak, 0.28, 0.54)
    normal = height_to_normal_opengl(height, strength=2.6)

    save_png(albedo, OUT_DIR / "jax_hardware_gunmetal_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "jax_hardware_gunmetal_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "jax_hardware_gunmetal_roughness.png", "Non-Color")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gen_greave_polymer()
    gen_boot_leather()
    gen_vibram_rubber()
    gen_neoprene_pad()
    gen_strap_webbing()
    gen_hardware_gunmetal()
    print(f"[tex] Done — wrote 18 crisp 1024x1024 PBR PNGs into {OUT_DIR}")


if __name__ == "__main__":
    main()
