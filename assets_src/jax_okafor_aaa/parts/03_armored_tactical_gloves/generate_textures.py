"""Generate crisp 1024x1024 seamless PBR texture sets for Jax Okafor's
03_armored_tactical_gloves (matte-black hard-knuckle breacher gloves, #2D2D2C).

Run inside Blender 5.3.1 (uses Blender's bundled numpy + PNG saver):
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --factory-startup --python generate_textures.py

Outputs 18 PNGs under ./textures/ (OpenGL +Y tangent-space normals, mean_B > 180.0,
roughness strictly >= 0.045 / 12/255, matte-black #2D2D2C palette):
  - jax_glove_nylon_{albedo,normal,roughness}.png          (matte ballistic ripstop nylon)
  - jax_glove_leather_{albedo,normal,roughness}.png        (pebbled Clarino synthetic leather)
  - jax_glove_palm_grip_{albedo,normal,roughness}.png      (reinforced suede + hex/diamond grip tread)
  - jax_glove_knuckle_armor_{albedo,normal,roughness}.png  (hard molded carbon-polymer armor, #2D2D2C)
  - jax_glove_rubber_pad_{albedo,normal,roughness}.png     (matte molded TPR finger bumpers & strap tab)
  - jax_glove_neoprene_{albedo,normal,roughness}.png       (dense ribbed jersey neoprene wrist cuff)
"""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np


OUT_DIR = Path(__file__).resolve().parent / "textures"
SIZE = 1024
MIN_ROUGH = 0.048  # Strictly >= 0.045 (12.24/255 -> rounds safely >= 13/255 in 8-bit PNG)


# ---------------------------------------------------------------------------
# Periodic seamless noise & tangent-space normal helpers (vectorized numpy)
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
        out += amp * tileable_value_noise(size, min(size // 2, freq), seed + o * 41)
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


def height_to_normal_opengl(height: np.ndarray, strength: float = 3.5) -> np.ndarray:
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
    print(f"[tex] {path.name:36s} cs={colorspace:9s} mean={stats.round(3)} std={std.round(3)}")


# ---------------------------------------------------------------------------
# 6 Tactical Breacher Glove Texture Sets (Palette centered on #2D2D2C)
# ---------------------------------------------------------------------------

def gen_nylon() -> None:
    """Heavy matte ballistic ripstop nylon shell (sRGB ~#2B2C2B, crisp ripstop weave)."""
    yy, xx = np.meshgrid(np.linspace(0, 1, SIZE, endpoint=False), np.linspace(0, 1, SIZE, endpoint=False), indexing="ij")
    pi2 = 2.0 * np.pi
    warp = 0.5 + 0.5 * np.sin(pi2 * xx * 160.0)
    weft = 0.5 + 0.5 * np.sin(pi2 * yy * 160.0)
    phase = (np.floor(xx * 160.0) + np.floor(yy * 160.0)) % 2
    basket = np.where(phase == 0, warp * 0.78 + weft * 0.22, weft * 0.78 + warp * 0.22)

    # Raised ripstop reinforcement grid (every 10 cells -> 16/tile)
    rx = np.exp(-(((np.abs((xx * 16.0) % 1.0 - 0.5) - 0.45) / 0.045) ** 2))
    ry = np.exp(-(((np.abs((yy * 16.0) % 1.0 - 0.5) - 0.45) / 0.045) ** 2))
    # Simpler sharp periodic lines at cell borders
    bx = np.clip(1.0 - np.abs(((xx * 16.0) % 1.0) - 0.0) * 14.0, 0.0, 1.0)
    bx = np.maximum(bx, np.clip(1.0 - np.abs(((xx * 16.0) % 1.0) - 1.0) * 14.0, 0.0, 1.0))
    by = np.clip(1.0 - np.abs(((yy * 16.0) % 1.0) - 0.0) * 14.0, 0.0, 1.0)
    by = np.maximum(by, np.clip(1.0 - np.abs(((yy * 16.0) % 1.0) - 1.0) * 14.0, 0.0, 1.0))
    ripstop = np.maximum(bx, by)
    del rx, ry

    fbm_macro = tileable_fbm(SIZE, base_freq=5, octaves=5, seed=101)
    fbm_micro = tileable_fbm(SIZE, base_freq=40, octaves=3, seed=203)

    height = basket * 0.44 + ripstop * 0.42 + fbm_micro * 0.14
    # Matte charcoal ballistic nylon (#262726 .. #343533 sRGB)
    base = np.array([0.168, 0.171, 0.166], dtype=np.float32)
    shade = 0.84 + 0.24 * fbm_macro + 0.18 * (height - 0.45)
    albedo = np.clip(base[None, None, :] * shade[..., None], 0.09, 0.30)

    # Subtle urban dust trapped lightly along ripstop recesses
    dust = np.clip((fbm_macro - 0.56) * 2.0, 0.0, 1.0) * (1.0 - basket) * 0.22
    albedo = np.clip(albedo + dust[..., None] * np.array([0.07, 0.068, 0.062], dtype=np.float32), 0.09, 0.34)

    rough = np.clip(0.79 - 0.08 * ripstop + 0.10 * (fbm_macro - 0.5) - 0.04 * basket, 0.68, 0.90)
    normal = height_to_normal_opengl(height, strength=5.0)

    save_png(albedo, OUT_DIR / "jax_glove_nylon_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "jax_glove_nylon_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "jax_glove_nylon_roughness.png", "Non-Color")


def gen_leather() -> None:
    """Heavy matte-black pebbled Clarino synthetic leather (subtle wear & creases)."""
    pebble_big = tileable_worley_pebble(SIZE, cells=52, seed=31)
    pebble_fine = tileable_worley_pebble(SIZE, cells=108, seed=79)
    fbm_wear = tileable_fbm(SIZE, base_freq=6, octaves=5, seed=409)
    yy, xx = np.meshgrid(np.linspace(0, 1, SIZE, endpoint=False), np.linspace(0, 1, SIZE, endpoint=False), indexing="ij")
    warp_n = tileable_fbm(SIZE, base_freq=7, octaves=4, seed=421)
    creases = np.abs(np.sin((xx * 6.0 + warp_n * 1.9) * np.pi)) ** 0.38

    height = pebble_big * 0.56 + pebble_fine * 0.26 + creases * 0.18
    # Grounded charcoal-black leather (~#252625 sRGB base -> lifted slightly for crisp AgX contour separation)
    base = np.array([0.148, 0.150, 0.146], dtype=np.float32)
    wear_hi = 0.80 + 0.34 * fbm_wear + 0.26 * (pebble_big - 0.48)
    albedo = np.clip(base[None, None, :] * wear_hi[..., None], 0.08, 0.29)

    scuff = np.clip((fbm_wear - 0.56) * 2.2, 0.0, 1.0) * pebble_big
    albedo[..., 0] = np.clip(albedo[..., 0] + scuff * 0.032, 0.0, 1.0)
    albedo[..., 1] = np.clip(albedo[..., 1] + scuff * 0.028, 0.0, 1.0)
    albedo[..., 2] = np.clip(albedo[..., 2] + scuff * 0.024, 0.0, 1.0)

    rough = np.clip(0.58 - 0.11 * pebble_big - 0.06 * scuff + 0.07 * (1.0 - creases) + 0.05 * (fbm_wear - 0.5), 0.44, 0.68)
    normal = height_to_normal_opengl(height, strength=5.6)

    save_png(albedo, OUT_DIR / "jax_glove_leather_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "jax_glove_leather_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "jax_glove_leather_roughness.png", "Non-Color")


def gen_palm_grip() -> None:
    """Reinforced tactical suede-leather palm with raised crisp diamond-silicone grip tread."""
    yy, xx = np.meshgrid(np.linspace(0, 1, SIZE, endpoint=False), np.linspace(0, 1, SIZE, endpoint=False), indexing="ij")
    pebble = tileable_worley_pebble(SIZE, cells=80, seed=97)
    fbm = tileable_fbm(SIZE, base_freq=5, octaves=5, seed=509)

    u = (xx + yy) * 40.0
    v = (xx - yy) * 40.0
    fu = np.abs((u - np.floor(u)) - 0.5) * 2.0
    fv = np.abs((v - np.floor(v)) - 0.5) * 2.0
    pad_d = np.maximum(fu, fv)
    diamond = np.clip((0.78 - pad_d) / 0.18, 0.0, 1.0)
    diamond = diamond * diamond * (3.0 - 2.0 * diamond)

    height = diamond * 0.76 + pebble * 0.20 + fbm * 0.04
    base = np.array([0.132, 0.135, 0.131], dtype=np.float32)
    dust_color = np.array([0.215, 0.208, 0.194], dtype=np.float32)
    dust_fac = (1.0 - diamond) * np.clip(fbm * 0.52, 0.0, 0.34)
    albedo = base[None, None, :] * (0.86 + 0.22 * fbm)[..., None] + 0.036 * diamond[..., None]
    albedo = albedo * (1.0 - dust_fac[..., None]) + dust_color[None, None, :] * dust_fac[..., None]
    albedo = np.clip(albedo, 0.08, 0.32)

    rough = np.clip(0.68 - 0.20 * diamond + 0.06 * (fbm - 0.5), 0.42, 0.76)
    normal = height_to_normal_opengl(height, strength=7.2)

    save_png(albedo, OUT_DIR / "jax_glove_palm_grip_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "jax_glove_palm_grip_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "jax_glove_palm_grip_roughness.png", "Non-Color")


def gen_knuckle_armor() -> None:
    """Hard molded matte carbon-polymer knuckle shell centered on blueprint #2D2D2C (sRGB 0.176,0.176,0.173)."""
    yy, xx = np.meshgrid(np.linspace(0, 1, SIZE, endpoint=False), np.linspace(0, 1, SIZE, endpoint=False), indexing="ij")
    tx = xx * 96.0
    ty = yy * 96.0
    cx = np.floor(tx).astype(np.int64)
    cy = np.floor(ty).astype(np.int64)
    fx = tx - cx
    fy = ty - cy
    twill = ((cx + cy) % 4) < 2
    strand = np.where(twill, np.sin(np.pi * fx), np.sin(np.pi * fy))
    strand = np.clip(strand, 0.0, 1.0) ** 0.55

    bead = tileable_fbm(SIZE, base_freq=64, octaves=3, seed=613)
    wear = tileable_fbm(SIZE, base_freq=6, octaves=5, seed=619)

    rng = np.random.default_rng(631)
    scratches = np.zeros((SIZE, SIZE), dtype=np.float32)
    for _ in range(110):
        px = rng.uniform(0, SIZE)
        py = rng.uniform(0, SIZE)
        ang = rng.uniform(0, np.pi)
        length = rng.uniform(16.0, 76.0)
        amp = rng.uniform(0.28, 0.90)
        steps = int(length * 1.5)
        ts = np.linspace(-0.5, 0.5, steps)
        xs = np.round(px + ts * length * np.cos(ang)).astype(np.int64) % SIZE
        ys = np.round(py + ts * length * np.sin(ang)).astype(np.int64) % SIZE
        fade = np.sin(np.linspace(0, np.pi, steps)).astype(np.float32) * amp
        np.maximum.at(scratches, (ys, xs), fade)
    scratches = scratches * (0.45 + 0.55 * wear)

    height = bead * 0.48 + strand * 0.44 - scratches * 0.34
    # Exact Jax blueprint glove_knuckle_black #2D2D2C = [0.1765, 0.1765, 0.1725] sRGB
    base = np.array([0.1765, 0.1765, 0.1725], dtype=np.float32)
    albedo = base[None, None, :] * (0.86 + 0.22 * strand + 0.18 * (wear - 0.5))[..., None]
    albedo += scratches[..., None] * 0.088
    albedo = np.clip(albedo, 0.10, 0.38)

    rough = np.clip(0.45 - 0.07 * strand + 0.07 * (wear - 0.5) + 0.09 * scratches, 0.34, 0.56)
    normal = height_to_normal_opengl(height, strength=4.2)

    save_png(albedo, OUT_DIR / "jax_glove_knuckle_armor_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "jax_glove_knuckle_armor_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "jax_glove_knuckle_armor_roughness.png", "Non-Color")


def gen_rubber_pad() -> None:
    """Matte molded rubberized TPR dorsal finger bumper pads & Velcro strap tab."""
    grain = tileable_fbm(SIZE, base_freq=76, octaves=4, seed=719)
    wear = tileable_fbm(SIZE, base_freq=8, octaves=4, seed=727)
    pebble = tileable_worley_pebble(SIZE, cells=92, seed=739)

    height = grain * 0.52 + pebble * 0.48
    base = np.array([0.162, 0.164, 0.160], dtype=np.float32)
    albedo = np.clip(base[None, None, :] * (0.84 + 0.26 * wear + 0.12 * (grain - 0.5))[..., None], 0.09, 0.30)
    rough = np.clip(0.62 + 0.10 * (wear - 0.5) - 0.05 * pebble, 0.50, 0.74)
    normal = height_to_normal_opengl(height, strength=4.4)

    save_png(albedo, OUT_DIR / "jax_glove_rubber_pad_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "jax_glove_rubber_pad_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "jax_glove_rubber_pad_roughness.png", "Non-Color")


def gen_neoprene() -> None:
    """Dense ribbed matte jersey neoprene wrist cuff."""
    yy, xx = np.meshgrid(np.linspace(0, 1, SIZE, endpoint=False), np.linspace(0, 1, SIZE, endpoint=False), indexing="ij")
    pi2 = 2.0 * np.pi
    rib = 0.5 + 0.5 * np.sin(pi2 * xx * 64.0)
    knit_x = 0.5 + 0.5 * np.sin(pi2 * xx * 256.0)
    knit_y = 0.5 + 0.5 * np.sin(pi2 * yy * 192.0)
    fbm = tileable_fbm(SIZE, base_freq=6, octaves=4, seed=821)

    height = rib * 0.52 + (knit_x * 0.5 + knit_y * 0.5) * 0.36 + fbm * 0.12
    base = np.array([0.145, 0.148, 0.144], dtype=np.float32)
    albedo = np.clip(base[None, None, :] * (0.84 + 0.24 * fbm + 0.16 * (rib - 0.5))[..., None], 0.08, 0.28)
    rough = np.clip(0.82 - 0.06 * rib + 0.08 * (fbm - 0.5), 0.72, 0.92)
    normal = height_to_normal_opengl(height, strength=4.6)

    save_png(albedo, OUT_DIR / "jax_glove_neoprene_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "jax_glove_neoprene_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "jax_glove_neoprene_roughness.png", "Non-Color")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gen_nylon()
    gen_leather()
    gen_palm_grip()
    gen_knuckle_armor()
    gen_rubber_pad()
    gen_neoprene()
    print(f"[tex] Done — generated 18 PBR textures in {OUT_DIR}")


if __name__ == "__main__":
    main()
