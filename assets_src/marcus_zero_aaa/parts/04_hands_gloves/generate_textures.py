"""Generate crisp 1024x1024 seamless PBR texture sets for 04_hands_gloves.

Run inside Blender 5.3.1 (uses Blender's bundled numpy 2.3.4 + image saver):
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --factory-startup --python generate_textures.py

Outputs under ./textures/ (OpenGL +Y tangent-space normals, roughness >= 0.045):
  - glove_fabric_{albedo,normal,roughness}.png     (TrekDry matte charcoal stretch fabric)
  - glove_leather_{albedo,normal,roughness}.png    (Fine pebble-grain synthetic Clarino leather)
  - glove_palm_grip_{albedo,normal,roughness}.png  (Suede/leather + micro-diamond grip tread)
  - glove_armor_{albedo,normal,roughness}.png      (Hard molded ballistic polymer / subtle twill)
  - glove_tpr_{albedo,normal,roughness}.png        (Matte rubberized TPR strap / finger pods)
  - glove_stitch_{albedo,normal,roughness}.png     (Twisted bonded nylon seam thread)
"""

from __future__ import annotations

import os
from pathlib import Path

import bpy
import numpy as np


OUT_DIR = Path(__file__).resolve().parent / "textures"
SIZE = 1024
MIN_ROUGH = 0.045


# ---------------------------------------------------------------------------
# Periodic seamless noise & math helpers (vectorized numpy)
# ---------------------------------------------------------------------------

def _hash2(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    n = (ix.astype(np.uint64) * np.uint64(374761393)
         + iy.astype(np.uint64) * np.uint64(668265263)
         + np.uint64(seed * 1442695041))
    n = (n ^ (n >> np.uint64(13))) * np.uint64(1274126177)
    n = n ^ (n >> np.uint64(16))
    return (n & np.uint64(0xFFFFFF)).astype(np.float32) / float(0x1000000)


def tileable_value_noise(size: int, freq: int, seed: int) -> np.ndarray:
    """Periodic smooth value noise in [0, 1] tiling seamlessly across [0, size)."""
    coords = (np.arange(size, dtype=np.float32) / size) * freq
    i0 = np.floor(coords).astype(np.int64) % freq
    i1 = (i0 + 1) % freq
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
        out += amp * tileable_value_noise(size, min(size // 2, freq), seed + o * 37)
        norm += amp
        amp *= 0.5
        freq *= 2
    return out / max(norm, 1e-6)


def tileable_worley_pebble(size: int, cells: int = 48, seed: int = 11) -> np.ndarray:
    """Periodic cell/pebble heightfield in [0, 1] for leather grain."""
    # Evaluate distance to jittered feature point in 3x3 periodic neighborhood
    rng = np.random.default_rng(seed)
    fx = rng.uniform(0.15, 0.85, (cells, cells)).astype(np.float32)
    fy = rng.uniform(0.15, 0.85, (cells, cells)).astype(np.float32)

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
            # Wrap correction unnecessary since ix+ox uses unwrapped cell coords relative to gx
            # Wait: at cell boundary ix=0, ox=-1 -> -1+fx - gx is right!
            dist = np.sqrt(dx * dx + dy * dy)
            closer = dist < d1
            d2 = np.where(closer, d1, np.minimum(d2, dist))
            d1 = np.where(closer, dist, d1)
    # Rounded pebble ridge (F2 - F1 domed smoothly)
    edge = np.clip((d2 - d1) * 1.9, 0.0, 1.0)
    pebble = np.sqrt(np.clip(edge, 0.0, 1.0))
    return pebble


def height_to_normal_opengl(height: np.ndarray, strength: float = 2.5) -> np.ndarray:
    """Convert periodic heightfield [0,1] (row 0 = top / V=1) to OpenGL +Y tangent normal [0,1]."""
    h = height.astype(np.float32)
    # Central difference with wrap-around for seamless tiling
    # X increases left->right (col+1 - col-1)
    dh_dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    # OpenGL +Y = V increasing = UP = row DECREASING (row-1 - row+1)
    dh_dy = (np.roll(h, 1, axis=0) - np.roll(h, -1, axis=0)) * 0.5 * strength

    nx = -dh_dx
    ny = -dh_dy
    nz = np.ones_like(h, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack((nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5), axis=-1)
    return np.clip(rgb, 0.0, 1.0)


def save_png(arr: np.ndarray, path: Path, colorspace: str = "sRGB") -> None:
    """Save HxWx3 or HxW float32 [0,1] numpy array (row 0 = top) to PNG via Blender image API."""
    h, w = arr.shape[:2]
    if arr.ndim == 2:
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[..., 0] = arr
        rgba[..., 1] = arr
        rgba[..., 2] = arr
    else:
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[..., :3] = arr
    # Blender image.pixels expects bottom-to-top rows! Flip vertically so row 0 lands at top (V=1).
    rgba_bl = np.flipud(np.clip(rgba, 0.0, 1.0))

    img = bpy.data.images.new(name=path.stem, width=w, height=h, alpha=False, float_buffer=False)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(rgba_bl.ravel())
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    print(f"[tex] wrote {path.name} ({w}x{h}, cs={colorspace}, mean={rgba[...,:3].mean(axis=(0,1)).round(3)})")


# ---------------------------------------------------------------------------
# Material texture generators
# ---------------------------------------------------------------------------

def gen_fabric() -> None:
    """TrekDry breathable tactical stretch fabric back (matte charcoal, lifted off pure black)."""
    yy, xx = np.meshgrid(np.linspace(0, 1, SIZE, endpoint=False), np.linspace(0, 1, SIZE, endpoint=False), indexing="ij")
    # Crisp micro-twill / ripstop-like knit grid (128 threads/tile + 16x16 subtle ripstop grid)
    pi2 = 2.0 * np.pi
    warp = 0.5 + 0.5 * np.sin(pi2 * xx * 192.0)
    weft = 0.5 + 0.5 * np.sin(pi2 * yy * 192.0)
    twill = 0.5 + 0.5 * np.sin(pi2 * (xx * 96.0 + yy * 96.0))
    phase = ((np.floor(xx * 192.0) + np.floor(yy * 192.0)) % 2)
    weave = np.where(phase == 0, warp * 0.8 + weft * 0.2, weft * 0.8 + warp * 0.2) * 0.65 + twill * 0.35

    # Subtle macro ripstop/mesh breathability dimples (64x64)
    mesh_x = np.abs(np.sin(pi2 * xx * 64.0))
    mesh_y = np.abs(np.sin(pi2 * yy * 64.0))
    mesh_dimple = np.clip(mesh_x * mesh_y, 0.0, 1.0) ** 0.55

    # Organic wear/heather variation
    fbm_macro = tileable_fbm(SIZE, base_freq=4, octaves=5, seed=101)
    fbm_micro = tileable_fbm(SIZE, base_freq=32, octaves=3, seed=202)

    height = weave * 0.42 + mesh_dimple * 0.44 + fbm_micro * 0.14
    # Charcoal-black lifted sRGB (#1B1E1C .. #292D2A) so contours/stitches read cleanly in studio AgX
    base = np.array([0.118, 0.128, 0.120], dtype=np.float32)  # ~#1E211F sRGB
    shade = 0.82 + 0.24 * fbm_macro + 0.18 * (height - 0.5)
    albedo = np.clip(base[None, None, :] * shade[..., None], 0.06, 0.26)

    rough = np.clip(0.74 + 0.08 * (1.0 - mesh_dimple) + 0.08 * (fbm_macro - 0.5) - 0.04 * weave, 0.65, 0.84)
    normal = height_to_normal_opengl(height, strength=4.2)

    save_png(albedo, OUT_DIR / "glove_fabric_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "glove_fabric_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "glove_fabric_roughness.png", "Non-Color")


def gen_leather() -> None:
    """Fine pebble-grain synthetic Clarino / tactical goat leather."""
    pebble_big = tileable_worley_pebble(SIZE, cells=54, seed=31)
    pebble_fine = tileable_worley_pebble(SIZE, cells=108, seed=73)
    fbm_wear = tileable_fbm(SIZE, base_freq=6, octaves=5, seed=404)
    # Subtle micro flex creases
    yy, xx = np.meshgrid(np.linspace(0, 1, SIZE, endpoint=False), np.linspace(0, 1, SIZE, endpoint=False), indexing="ij")
    crease_n = tileable_fbm(SIZE, base_freq=8, octaves=4, seed=415)
    creases = np.abs(np.sin((xx * 6.0 + crease_n * 1.8) * np.pi)) ** 0.35

    height = pebble_big * 0.58 + pebble_fine * 0.26 + creases * 0.16
    # Dark charcoal leather (#161817 .. #242725 sRGB) slightly warmer/richer than fabric
    base = np.array([0.105, 0.110, 0.106], dtype=np.float32)
    wear_hi = 0.78 + 0.34 * fbm_wear + 0.24 * (pebble_big - 0.5)
    albedo = np.clip(base[None, None, :] * wear_hi[..., None], 0.05, 0.24)
    # Faint warm brownish scuffing on raised grain peaks
    scuff = np.clip((fbm_wear - 0.58) * 2.2, 0.0, 1.0) * pebble_big
    albedo[..., 0] = np.clip(albedo[..., 0] + scuff * 0.025, 0.0, 1.0)
    albedo[..., 1] = np.clip(albedo[..., 1] + scuff * 0.020, 0.0, 1.0)
    albedo[..., 2] = np.clip(albedo[..., 2] + scuff * 0.015, 0.0, 1.0)

    # Roughness 0.52..0.68 (peaks slightly smoother than pore valleys)
    rough = np.clip(0.65 - 0.10 * pebble_big - 0.05 * scuff + 0.06 * (1.0 - creases) + 0.04 * (fbm_wear - 0.5), 0.50, 0.70)
    normal = height_to_normal_opengl(height, strength=4.8)

    save_png(albedo, OUT_DIR / "glove_leather_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "glove_leather_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "glove_leather_roughness.png", "Non-Color")


def gen_palm_grip() -> None:
    """Reinforced tactical suede/leather palm with raised micro-diamond silicone grip pattern."""
    yy, xx = np.meshgrid(np.linspace(0, 1, SIZE, endpoint=False), np.linspace(0, 1, SIZE, endpoint=False), indexing="ij")
    pebble = tileable_worley_pebble(SIZE, cells=80, seed=91)
    fbm = tileable_fbm(SIZE, base_freq=5, octaves=5, seed=505)

    # Crisp diagonal diamond grip ribs (44x44 diamonds)
    u = (xx + yy) * 44.0
    v = (xx - yy) * 44.0
    fu = np.abs((u - np.floor(u)) - 0.5) * 2.0
    fv = np.abs((v - np.floor(v)) - 0.5) * 2.0
    # Raised flat-topped diamond pads separated by crisp recessed channels
    pad_d = np.maximum(fu, fv)
    diamond = np.clip((0.80 - pad_d) / 0.18, 0.0, 1.0)
    diamond = diamond * diamond * (3.0 - 2.0 * diamond)

    height = diamond * 0.74 + pebble * 0.22 + fbm * 0.04
    base = np.array([0.095, 0.099, 0.096], dtype=np.float32)
    # Slight dusty grime settled into channels between grip diamonds
    dust_color = np.array([0.165, 0.158, 0.145], dtype=np.float32)
    dust_fac = (1.0 - diamond) * np.clip(fbm * 0.55, 0.0, 0.35)
    albedo = base[None, None, :] * (0.85 + 0.25 * fbm)[..., None] + 0.030 * diamond[..., None]
    albedo = albedo * (1.0 - dust_fac[..., None]) + dust_color[None, None, :] * dust_fac[..., None]
    albedo = np.clip(albedo, 0.05, 0.26)

    # Silicone diamond tops slightly tackier/lower roughness (~0.48), suede channels matte (~0.70)
    rough = np.clip(0.68 - 0.18 * diamond + 0.05 * (fbm - 0.5), 0.46, 0.74)
    normal = height_to_normal_opengl(height, strength=6.5)

    save_png(albedo, OUT_DIR / "glove_palm_grip_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "glove_palm_grip_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "glove_palm_grip_roughness.png", "Non-Color")


def gen_armor() -> None:
    """Hard molded matte polymer / subtle carbon-composite knuckle armor (#494A47 baseline)."""
    yy, xx = np.meshgrid(np.linspace(0, 1, SIZE, endpoint=False), np.linspace(0, 1, SIZE, endpoint=False), indexing="ij")
    pi2 = 2.0 * np.pi
    # Subtle 2x2 carbon twill + bead-blasted polymer grain
    tx = xx * 112.0
    ty = yy * 112.0
    cell_x = np.floor(tx).astype(np.int64)
    cell_y = np.floor(ty).astype(np.int64)
    fx = tx - cell_x
    fy = ty - cell_y
    twill = ((cell_x + cell_y) % 4) < 2
    strand = np.where(twill, np.sin(np.pi * fx), np.sin(np.pi * fy))
    strand = np.clip(strand, 0.0, 1.0) ** 0.55

    bead = tileable_fbm(SIZE, base_freq=64, octaves=3, seed=611)
    wear = tileable_fbm(SIZE, base_freq=6, octaves=5, seed=617)
    # Fine randomized tileable micro-scuffs/scratches (zero periodic stripes!)
    rng = np.random.default_rng(619)
    scratches = np.zeros((SIZE, SIZE), dtype=np.float32)
    for _ in range(95):
        cx = rng.uniform(0, SIZE)
        cy = rng.uniform(0, SIZE)
        ang = rng.uniform(0, np.pi)
        length = rng.uniform(14.0, 68.0)
        amp = rng.uniform(0.25, 0.85)
        steps = int(length * 1.5)
        ts = np.linspace(-0.5, 0.5, steps)
        xs = np.round(cx + ts * length * np.cos(ang)).astype(np.int64) % SIZE
        ys = np.round(cy + ts * length * np.sin(ang)).astype(np.int64) % SIZE
        fade = np.sin(np.linspace(0, np.pi, steps)).astype(np.float32) * amp
        np.maximum.at(scratches, (ys, xs), fade)
    scratches = scratches * (0.45 + 0.55 * wear)

    height = bead * 0.48 + strand * 0.44 - scratches * 0.28
    # Centered near blueprint.json knuckle_armor #494A47 (~0.286, 0.290, 0.278 sRGB)
    base = np.array([0.276, 0.280, 0.270], dtype=np.float32)
    albedo = base[None, None, :] * (0.86 + 0.17 * strand + 0.16 * (wear - 0.5))[..., None]
    albedo += scratches[..., None] * 0.085
    albedo = np.clip(albedo, 0.15, 0.48)

    # Hard polymer roughness 0.34..0.44 (scuffs slightly brighter/rougher)
    rough = np.clip(0.39 - 0.045 * strand + 0.055 * (wear - 0.5) + 0.07 * scratches, 0.33, 0.47)
    normal = height_to_normal_opengl(height, strength=3.0)

    save_png(albedo, OUT_DIR / "glove_armor_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "glove_armor_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "glove_armor_roughness.png", "Non-Color")


def gen_tpr() -> None:
    """Matte molded rubberized TPR wrist strap & finger armor pods."""
    grain = tileable_fbm(SIZE, base_freq=72, octaves=4, seed=711)
    wear = tileable_fbm(SIZE, base_freq=8, octaves=4, seed=727)
    pebble = tileable_worley_pebble(SIZE, cells=96, seed=733)

    height = grain * 0.55 + pebble * 0.45
    base = np.array([0.145, 0.150, 0.142], dtype=np.float32)  # ~#252624
    albedo = np.clip(base[None, None, :] * (0.84 + 0.26 * wear + 0.10 * (grain - 0.5))[..., None], 0.07, 0.28)
    rough = np.clip(0.62 + 0.09 * (wear - 0.5) - 0.04 * pebble, 0.52, 0.72)
    normal = height_to_normal_opengl(height, strength=3.2)

    save_png(albedo, OUT_DIR / "glove_tpr_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "glove_tpr_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "glove_tpr_roughness.png", "Non-Color")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gen_fabric()
    gen_leather()
    gen_palm_grip()
    gen_armor()
    gen_tpr()
    print(f"[tex] Done — generated 15 textures in {OUT_DIR}")


if __name__ == "__main__":
    main()
