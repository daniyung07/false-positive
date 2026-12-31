"""Generate 1024x1024 seamless PBR texture sets for Clara 03_hands_gloves.

Run inside Blender 5.3.1 (bundled numpy + PNG writer):
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --factory-startup --python generate_textures.py

Outputs under ./textures/ (OpenGL +Y tangent-space normals, roughness >= 0.045):
  - glove_fabric_{albedo,normal,roughness}.png   (Weathered olive-khaki tactical stretch weave)
  - glove_suede_{albedo,normal,roughness}.png    (Matte olive-brown reinforced suede palm/crotch)
  - glove_tpr_{albedo,normal,roughness}.png      (Dark olive molded TPR knuckle pad & wrist strap)
  - hand_skin_{albedo,normal,roughness}.png      (Warm Latina skin w/ fine pores & weathered grime)
"""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np


OUT_DIR = Path(__file__).resolve().parent / "textures"
SIZE = 1024
MIN_ROUGH = 0.045


# ---------------------------------------------------------------------------
# Periodic seamless noise helpers (vectorized numpy)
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


def tileable_worley_pebble(size: int, cells: int = 56, seed: int = 11) -> np.ndarray:
    """Periodic Worley cell dome heightfield in [0, 1] (seamless across tile borders)."""
    rng = np.random.default_rng(seed)
    fx = rng.uniform(0.16, 0.84, (cells, cells)).astype(np.float32)
    fy = rng.uniform(0.16, 0.84, (cells, cells)).astype(np.float32)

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
    edge = np.clip((d2 - d1) * 1.85, 0.0, 1.0)
    return np.sqrt(np.clip(edge, 0.0, 1.0))


def height_to_normal_opengl(height: np.ndarray, strength: float = 3.0) -> np.ndarray:
    """Convert periodic heightfield [0,1] (row 0 = top / V=1) to OpenGL +Y tangent normal [0,1]."""
    h = height.astype(np.float32)
    dh_dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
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
    print(f"[tex] wrote {path.name} ({w}x{h}, cs={colorspace}, mean={rgba[..., :3].mean(axis=(0, 1)).round(3)})")


# ---------------------------------------------------------------------------
# 4 Seamless PBR Texture Sets
# ---------------------------------------------------------------------------

def gen_glove_fabric() -> None:
    """Weathered olive-khaki breathable tactical stretch weave (near blueprint glove_olive #94816A)."""
    yy, xx = np.meshgrid(
        np.linspace(0, 1, SIZE, endpoint=False),
        np.linspace(0, 1, SIZE, endpoint=False),
        indexing="ij",
    )
    pi2 = 2.0 * np.pi
    warp = 0.5 + 0.5 * np.sin(pi2 * xx * 192.0)
    weft = 0.5 + 0.5 * np.sin(pi2 * yy * 192.0)
    twill = 0.5 + 0.5 * np.sin(pi2 * (xx * 96.0 + yy * 96.0))
    phase = (np.floor(xx * 192.0) + np.floor(yy * 192.0)) % 2
    weave = np.where(phase == 0, warp * 0.78 + weft * 0.22, weft * 0.78 + warp * 0.22) * 0.65 + twill * 0.35

    # Breathable tactical micro-mesh dimples
    mesh_x = np.abs(np.sin(pi2 * xx * 64.0))
    mesh_y = np.abs(np.sin(pi2 * yy * 64.0))
    dimple = np.clip(mesh_x * mesh_y, 0.0, 1.0) ** 0.58

    fbm_macro = tileable_fbm(SIZE, base_freq=5, octaves=5, seed=107)
    fbm_dirt = tileable_fbm(SIZE, base_freq=10, octaves=4, seed=131)
    fbm_micro = tileable_fbm(SIZE, base_freq=36, octaves=3, seed=173)

    height = weave * 0.42 + dimple * 0.42 + fbm_micro * 0.16
    # Blueprint glove_olive sRGB #94816A -> weathered midtone (#7F7059..#928168)
    base = np.array([0.525, 0.462, 0.368], dtype=np.float32)
    dirt_col = np.array([0.275, 0.242, 0.190], dtype=np.float32)
    shade = 0.84 + 0.20 * fbm_macro + 0.14 * (height - 0.5)
    albedo = base[None, None, :] * shade[..., None]
    grime = np.clip((fbm_dirt - 0.48) * 1.45, 0.0, 0.42)
    albedo = albedo * (1.0 - grime[..., None]) + dirt_col[None, None, :] * grime[..., None]
    albedo = np.clip(albedo, 0.16, 0.72)

    # Matte tactical knit roughness 0.72..0.90 (strictly >= 0.045)
    rough = np.clip(0.80 + 0.08 * (1.0 - dimple) + 0.07 * (fbm_macro - 0.5) - 0.04 * weave, 0.70, 0.92)
    normal = height_to_normal_opengl(height, strength=4.2)

    save_png(albedo, OUT_DIR / "glove_fabric_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "glove_fabric_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "glove_fabric_roughness.png", "Non-Color")


def gen_glove_suede() -> None:
    """Matte weathered olive-brown Clarino / micro-suede palm & thumb-crotch reinforcement."""
    yy, xx = np.meshgrid(
        np.linspace(0, 1, SIZE, endpoint=False),
        np.linspace(0, 1, SIZE, endpoint=False),
        indexing="ij",
    )
    nap_a = tileable_worley_pebble(SIZE, cells=96, seed=211)
    nap_b = tileable_fbm(SIZE, base_freq=48, octaves=4, seed=223)
    fbm_wear = tileable_fbm(SIZE, base_freq=6, octaves=5, seed=241)
    # Subtle micro palm flex creases (soft natural suede grain, NOT marble veins)
    crease_warp = tileable_fbm(SIZE, base_freq=7, octaves=3, seed=257)
    creases = np.abs(np.sin((xx * 3.5 + yy * 1.5 + crease_warp * 1.2) * np.pi)) ** 0.55

    # Tactile brushed micro-suede fiber grain
    height = nap_a * 0.42 + nap_b * 0.50 + creases * 0.08

    # Darker earthy olive-brown suede (#4A4335..#5E5442)
    base = np.array([0.345, 0.308, 0.244], dtype=np.float32)
    scuff_col = np.array([0.455, 0.408, 0.328], dtype=np.float32)
    albedo = base[None, None, :] * (0.88 + 0.18 * fbm_wear + 0.10 * (nap_b - 0.5))[..., None]
    scuff = np.clip((fbm_wear - 0.58) * 1.8, 0.0, 1.0)
    albedo = albedo * (1.0 - scuff[..., None] * 0.36) + scuff_col[None, None, :] * (scuff[..., None] * 0.36)
    crease_dark = (1.0 - creases) * 0.07
    albedo = albedo * (1.0 - crease_dark[..., None])
    albedo = np.clip(albedo, 0.12, 0.58)

    # True matte suede roughness 0.76..0.94 (sheen=0.0 enforced in shader!)
    rough = np.clip(0.85 - 0.06 * scuff + 0.04 * (1.0 - creases) + 0.05 * (fbm_wear - 0.5), 0.76, 0.94)
    normal = height_to_normal_opengl(height, strength=4.2)

    save_png(albedo, OUT_DIR / "glove_suede_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "glove_suede_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "glove_suede_roughness.png", "Non-Color")


def gen_glove_tpr() -> None:
    """Dark olive-drab molded matte rubberized TPR knuckle armor guard & wrist closure strap."""
    pebble = tileable_worley_pebble(SIZE, cells=72, seed=313)
    bead = tileable_fbm(SIZE, base_freq=64, octaves=3, seed=331)
    wear = tileable_fbm(SIZE, base_freq=6, octaves=5, seed=347)

    # Subtle randomized abrasion scuffs (zero periodic streaks)
    rng = np.random.default_rng(359)
    scratches = np.zeros((SIZE, SIZE), dtype=np.float32)
    for _ in range(80):
        cx = rng.uniform(0, SIZE)
        cy = rng.uniform(0, SIZE)
        ang = rng.uniform(0, np.pi)
        length = rng.uniform(12.0, 56.0)
        amp = rng.uniform(0.22, 0.75)
        steps = int(length * 1.5)
        ts = np.linspace(-0.5, 0.5, steps)
        xs = np.round(cx + ts * length * np.cos(ang)).astype(np.int64) % SIZE
        ys = np.round(cy + ts * length * np.sin(ang)).astype(np.int64) % SIZE
        fade = np.sin(np.linspace(0, np.pi, steps)).astype(np.float32) * amp
        np.maximum.at(scratches, (ys, xs), fade)
    scratches = scratches * (0.40 + 0.60 * wear)

    height = bead * 0.46 + pebble * 0.48 - scratches * 0.25

    # Dark olive molded polymer/rubber (#444032..#57513E) matching front/left_profile knuckle pad & strap
    base = np.array([0.275, 0.258, 0.205], dtype=np.float32)
    albedo = base[None, None, :] * (0.85 + 0.20 * wear + 0.10 * (pebble - 0.5))[..., None]
    albedo += scratches[..., None] * 0.062
    albedo = np.clip(albedo, 0.10, 0.48)

    # Satin-matte tactical rubberized polymer 0.48..0.68
    rough = np.clip(0.58 + 0.08 * (wear - 0.5) - 0.04 * pebble + 0.08 * scratches, 0.48, 0.72)
    normal = height_to_normal_opengl(height, strength=4.2)

    save_png(albedo, OUT_DIR / "glove_tpr_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "glove_tpr_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "glove_tpr_roughness.png", "Non-Color")


def gen_hand_skin() -> None:
    """Warm Latina/Mediterranean weathered hand/finger skin matching blueprint skin_warm #C39176."""
    yy, xx = np.meshgrid(
        np.linspace(0, 1, SIZE, endpoint=False),
        np.linspace(0, 1, SIZE, endpoint=False),
        indexing="ij",
    )
    # Fine anatomical dermal pores & micro-ridges (Worley + multi-octave FBM)
    pores = tileable_worley_pebble(SIZE, cells=92, seed=409)
    micro = tileable_fbm(SIZE, base_freq=32, octaves=4, seed=421)
    mottle = tileable_fbm(SIZE, base_freq=6, octaves=5, seed=433)
    red_var = tileable_fbm(SIZE, base_freq=9, octaves=4, seed=449)
    grime_n = tileable_fbm(SIZE, base_freq=10, octaves=4, seed=461)

    # Delicate horizontal finger-joint skin micro-creases
    warp = tileable_fbm(SIZE, base_freq=8, octaves=3, seed=479)
    creases = np.abs(np.sin((yy * 14.0 + warp * 0.55) * np.pi)) ** 0.30
    creases = 0.65 + 0.35 * creases

    # Balanced organic skin relief (not flat plastic, not rocky stucco!)
    height = (1.0 - pores) * 0.36 + micro * 0.42 + creases * 0.22

    # Blueprint skin_warm #C39176 = (0.765, 0.569, 0.463) sRGB
    base = np.array([0.755, 0.558, 0.452], dtype=np.float32)
    rosy = np.array([0.805, 0.545, 0.455], dtype=np.float32)
    grime_col = np.array([0.365, 0.295, 0.238], dtype=np.float32)

    albedo = base[None, None, :] * (0.90 + 0.16 * mottle)[..., None]
    r_fac = np.clip((red_var - 0.42) * 0.55, 0.0, 0.26)
    albedo = albedo * (1.0 - r_fac[..., None]) + rosy[None, None, :] * r_fac[..., None]
    # Subtle field grime/dust around creases & skin mottling
    g_fac = np.clip((grime_n - 0.60) * 0.90, 0.0, 0.20) + (1.0 - creases) * 0.18
    g_fac = np.clip(g_fac, 0.0, 0.26)
    albedo = albedo * (1.0 - g_fac[..., None]) + grime_col[None, None, :] * g_fac[..., None]
    albedo = np.clip(albedo, 0.22, 0.88)

    # Natural satin-matte skin roughness 0.42..0.60 (never oily chrome, never chalky clay!)
    rough = np.clip(0.49 + 0.10 * (mottle - 0.5) + 0.07 * g_fac - 0.04 * micro, 0.40, 0.62)
    normal = height_to_normal_opengl(height, strength=4.0)

    save_png(albedo, OUT_DIR / "hand_skin_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "hand_skin_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "hand_skin_roughness.png", "Non-Color")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gen_glove_fabric()
    gen_glove_suede()
    gen_glove_tpr()
    gen_hand_skin()
    print(f"[tex] Done — generated 12 textures in {OUT_DIR}")


if __name__ == "__main__":
    main()
