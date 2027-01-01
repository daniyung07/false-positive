"""Generate crisp 2K (2048x2048) seamless PBR texture sets for Elena 'Sentry' Vance
03_fingerless_gloves (matte charcoal-black perforated tactical leather + Cordura,
roughness 0.46-0.58 on glove surfaces, sheen=0.0, OpenGL +Y tangent-space normals).

Run inside Blender 5.3.1 (bundled numpy + PNG writer):
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --factory-startup --python generate_textures.py

Outputs 15 PNGs under ./textures/ (OpenGL +Y tangent-space normals, mean_B > 180,
roughness strictly >= 0.045):
  - elena_glove_leather_{albedo,normal,roughness}.png   (2048x2048 pebbled perforated charcoal leather)
  - elena_glove_cordura_{albedo,normal,roughness}.png   (2048x2048 matte charcoal 1000D woven Cordura)
  - elena_glove_knuckle_{albedo,normal,roughness}.png   (2048x2048 heavy pebbled padded knuckle leather)
  - elena_glove_palm_{albedo,normal,roughness}.png      (2048x2048 perforated micro-grip charcoal leather palm)
  - elena_hand_skin_{albedo,normal,roughness}.png       (1024x1024 fair warm Caucasian skin w/ fine pores)
"""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np


OUT_DIR = Path(__file__).resolve().parent / "textures"
SIZE_GLOVE = 2048
SIZE_SKIN = 1024
MIN_ROUGH = 0.048  # Safe margin above 0.045 (12/255)


# ---------------------------------------------------------------------------
# Periodic Seamless Noise & OpenGL +Y Normal Helpers (vectorized numpy)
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


def tileable_worley_pebble(size: int, cells: int = 64, seed: int = 11) -> np.ndarray:
    """Fast periodic Worley cell dome heightfield in [0, 1] (chunked for 2K RAM efficiency)."""
    rng = np.random.default_rng(seed)
    fx = rng.uniform(0.15, 0.85, (cells, cells)).astype(np.float32)
    fy = rng.uniform(0.15, 0.85, (cells, cells)).astype(np.float32)

    px = (np.arange(size, dtype=np.float32) / size) * cells
    out = np.empty((size, size), dtype=np.float32)
    chunk = 256
    for y0 in range(0, size, chunk):
        y1 = min(size, y0 + chunk)
        py = (np.arange(y0, y1, dtype=np.float32) / size) * cells
        gx, gy = np.meshgrid(px, py, indexing="xy")
        ix = np.floor(gx).astype(np.int64) % cells
        iy = np.floor(gy).astype(np.int64) % cells

        d1 = np.full(gx.shape, 10.0, dtype=np.float32)
        d2 = np.full(gx.shape, 10.0, dtype=np.float32)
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
        edge = np.clip((d2 - d1) * 1.92, 0.0, 1.0)
        out[y0:y1] = np.sqrt(np.clip(edge, 0.0, 1.0))
    return out


def staggered_perforation_mask(size: int, count: int = 44, radius: float = 0.145) -> np.ndarray:
    """Periodic hexagonal-staggered breathable leather perforation pits in [0,1] (1=pit)."""
    lin = np.linspace(0.0, float(count), size, endpoint=False, dtype=np.float32)
    yy, xx = np.meshgrid(lin, lin, indexing="ij")
    # Row A
    fx1 = (xx % 1.0) - 0.5
    fy1 = (yy % 1.0) - 0.5
    r1 = np.sqrt(fx1 * fx1 + fy1 * fy1)
    # Row B shifted by (0.5, 0.5)
    fx2 = ((xx + 0.5) % 1.0) - 0.5
    fy2 = ((yy + 0.5) % 1.0) - 0.5
    r2 = np.sqrt(fx2 * fx2 + fy2 * fy2)
    d = np.minimum(r1, r2)
    pit = np.clip((radius - d) / (radius * 0.42), 0.0, 1.0)
    return pit * pit * (3.0 - 2.0 * pit)


def height_to_normal_opengl(height: np.ndarray, strength: float = 3.8) -> np.ndarray:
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
    print(f"[tex] {path.name:40s} {w}x{h} cs={colorspace:9s} mean={stats.round(3)} std={std.round(3)}")


# ---------------------------------------------------------------------------
# 2K Tactical Charcoal Glove PBR Sets + 1K Caucasian Hand Skin
# ---------------------------------------------------------------------------

def gen_glove_leather() -> None:
    """2K matte charcoal-black pebbled perforated leather matching Elena left_profile.jpg."""
    s = SIZE_GLOVE
    peb_macro = tileable_worley_pebble(s, cells=76, seed=101)
    peb_micro = tileable_worley_pebble(s, cells=164, seed=137)
    fbm_wear = tileable_fbm(s, base_freq=7, octaves=5, seed=151)
    fbm_fine = tileable_fbm(s, base_freq=40, octaves=3, seed=173)
    perf = staggered_perforation_mask(s, count=46, radius=0.125)

    # Subtle micro-creases for broken-in leather realism
    yy, xx = np.meshgrid(
        np.linspace(0, 1, s, endpoint=False, dtype=np.float32),
        np.linspace(0, 1, s, endpoint=False, dtype=np.float32),
        indexing="ij",
    )
    warp = tileable_fbm(s, base_freq=8, octaves=3, seed=191)
    creases = np.abs(np.sin((xx * 5.0 + warp * 1.45) * np.pi)) ** 0.42

    height = peb_macro * 0.46 + peb_micro * 0.24 + creases * 0.14 + fbm_fine * 0.08 - perf * 0.62
    height = np.clip(height * 0.72 + 0.28, 0.0, 1.0)

    # Matte charcoal-black sRGB (~#2F302D..#40423D matching blueprint #42433E + refs!)
    base = np.array([0.205, 0.209, 0.198], dtype=np.float32)
    wear_hi = 0.80 + 0.30 * fbm_wear + 0.24 * (peb_macro - 0.48)
    albedo = base[None, None, :] * wear_hi[..., None]
    # Darken perforation pits cleanly for crisp close-up depth
    albedo *= (1.0 - perf * 0.62)[..., None]
    # Subtle dusty ridge scuffing
    scuff = np.clip((fbm_wear - 0.56) * 2.1, 0.0, 1.0) * peb_macro * (1.0 - perf)
    albedo += scuff[..., None] * np.array([0.045, 0.044, 0.039], dtype=np.float32)
    albedo = np.clip(albedo, 0.06, 0.36)

    # Strictly within 0.46..0.58 (matte tactical charcoal leather)
    rough = np.clip(0.525 - 0.045 * peb_macro - 0.025 * scuff + 0.045 * perf + 0.025 * (fbm_wear - 0.5), 0.46, 0.58)
    normal = height_to_normal_opengl(height, strength=6.2)

    save_png(albedo, OUT_DIR / "elena_glove_leather_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "elena_glove_leather_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "elena_glove_leather_roughness.png", "Non-Color")


def gen_glove_cordura() -> None:
    """2K matte charcoal-black 1000D woven Cordura / ballistic nylon for cuff & flex panels."""
    s = SIZE_GLOVE
    lin = np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32)
    yy, xx = np.meshgrid(lin, lin, indexing="ij")
    pi2 = 2.0 * np.pi
    warp = 0.5 + 0.5 * np.sin(pi2 * xx * 224.0)
    weft = 0.5 + 0.5 * np.sin(pi2 * yy * 224.0)
    phase = (np.floor(xx * 224.0) + np.floor(yy * 224.0)) % 2
    basket = np.where(phase == 0, warp * 0.78 + weft * 0.22, weft * 0.78 + warp * 0.22)

    # Subtle 1000D ripstop grid
    bx = np.clip(1.0 - np.abs((xx * 24.0) % 1.0) * 18.0, 0.0, 1.0)
    bx = np.maximum(bx, np.clip(1.0 - np.abs(((xx * 24.0) % 1.0) - 1.0) * 18.0, 0.0, 1.0))
    by = np.clip(1.0 - np.abs((yy * 24.0) % 1.0) * 18.0, 0.0, 1.0)
    by = np.maximum(by, np.clip(1.0 - np.abs(((yy * 24.0) % 1.0) - 1.0) * 18.0, 0.0, 1.0))
    rip = np.maximum(bx, by)

    fbm_macro = tileable_fbm(s, base_freq=6, octaves=5, seed=211)
    fbm_micro = tileable_fbm(s, base_freq=48, octaves=3, seed=233)
    height = basket * 0.48 + rip * 0.36 + fbm_micro * 0.16

    base = np.array([0.188, 0.192, 0.182], dtype=np.float32)
    shade = 0.85 + 0.22 * fbm_macro + 0.18 * (height - 0.46)
    albedo = base[None, None, :] * shade[..., None]
    dust = np.clip((fbm_macro - 0.56) * 1.9, 0.0, 1.0) * (1.0 - basket) * 0.18
    albedo += dust[..., None] * np.array([0.055, 0.054, 0.048], dtype=np.float32)
    albedo = np.clip(albedo, 0.08, 0.33)

    # Kept strictly inside 0.46..0.58 per Part 03 brief
    rough = np.clip(0.545 - 0.032 * rip + 0.035 * (fbm_macro - 0.5) - 0.018 * basket, 0.48, 0.58)
    normal = height_to_normal_opengl(height, strength=5.6)

    save_png(albedo, OUT_DIR / "elena_glove_cordura_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "elena_glove_cordura_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "elena_glove_cordura_roughness.png", "Non-Color")


def gen_glove_knuckle() -> None:
    """2K matte charcoal padded pebbled leather knuckle guard & dorsal U-pad (matching left_profile.jpg)."""
    s = SIZE_GLOVE
    peb_a = tileable_worley_pebble(s, cells=68, seed=307)
    peb_b = tileable_worley_pebble(s, cells=148, seed=331)
    wear = tileable_fbm(s, base_freq=7, octaves=5, seed=353)

    rng = np.random.default_rng(379)
    scuffs = np.zeros((s, s), dtype=np.float32)
    for _ in range(115):
        cx = rng.uniform(0, s)
        cy = rng.uniform(0, s)
        ang = rng.uniform(0, np.pi)
        length = rng.uniform(24.0, 108.0)
        amp = rng.uniform(0.20, 0.68)
        steps = int(length * 1.4)
        ts = np.linspace(-0.5, 0.5, steps)
        xs = np.round(cx + ts * length * np.cos(ang)).astype(np.int64) % s
        ys = np.round(cy + ts * length * np.sin(ang)).astype(np.int64) % s
        fade = np.sin(np.linspace(0, np.pi, steps)).astype(np.float32) * amp
        np.maximum.at(scuffs, (ys, xs), fade)
    scuffs *= (0.40 + 0.60 * wear)

    height = peb_a * 0.58 + peb_b * 0.30 + wear * 0.12 - scuffs * 0.22
    base = np.array([0.222, 0.226, 0.214], dtype=np.float32)
    albedo = base[None, None, :] * (0.84 + 0.24 * wear + 0.22 * (peb_a - 0.48))[..., None]
    albedo += scuffs[..., None] * np.array([0.052, 0.051, 0.047], dtype=np.float32)
    albedo = np.clip(albedo, 0.09, 0.39)

    rough = np.clip(0.505 - 0.036 * peb_a + 0.038 * (wear - 0.5) + 0.042 * scuffs, 0.46, 0.58)
    normal = height_to_normal_opengl(height, strength=5.8)

    save_png(albedo, OUT_DIR / "elena_glove_knuckle_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "elena_glove_knuckle_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "elena_glove_knuckle_roughness.png", "Non-Color")


def gen_glove_palm() -> None:
    """2K matte charcoal perforated micro-grip tactical leather palm overlay."""
    s = SIZE_GLOVE
    peb = tileable_worley_pebble(s, cells=96, seed=409)
    fbm = tileable_fbm(s, base_freq=8, octaves=4, seed=431)
    perf = staggered_perforation_mask(s, count=56, radius=0.155)

    lin = np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32)
    yy, xx = np.meshgrid(lin, lin, indexing="ij")
    warp = tileable_fbm(s, base_freq=7, octaves=3, seed=457)
    creases = np.abs(np.sin((xx * 4.0 + yy * 1.4 + warp * 1.2) * np.pi)) ** 0.52

    height = peb * 0.44 + creases * 0.14 + fbm * 0.08 - perf * 0.58
    height = np.clip(height * 0.72 + 0.28, 0.0, 1.0)

    base = np.array([0.172, 0.176, 0.168], dtype=np.float32)
    albedo = base[None, None, :] * (0.86 + 0.22 * fbm + 0.16 * (peb - 0.48))[..., None]
    albedo *= (1.0 - perf * 0.58)[..., None]
    albedo = np.clip(albedo, 0.055, 0.30)

    rough = np.clip(0.545 - 0.035 * peb + 0.032 * perf + 0.025 * (fbm - 0.5), 0.48, 0.58)
    normal = height_to_normal_opengl(height, strength=6.4)

    save_png(albedo, OUT_DIR / "elena_glove_palm_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "elena_glove_palm_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "elena_glove_palm_roughness.png", "Non-Color")


def gen_hand_skin() -> None:
    """1K fair-to-light warm Caucasian female hand/finger skin matching Elena Part 00 & refs."""
    s = SIZE_SKIN
    lin = np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32)
    yy, xx = np.meshgrid(lin, lin, indexing="ij")
    pores = tileable_worley_pebble(s, cells=96, seed=509)
    micro = tileable_fbm(s, base_freq=34, octaves=4, seed=521)
    mottle = tileable_fbm(s, base_freq=6, octaves=5, seed=541)
    rosy_n = tileable_fbm(s, base_freq=9, octaves=4, seed=557)
    grime_n = tileable_fbm(s, base_freq=10, octaves=4, seed=569)

    warp = tileable_fbm(s, base_freq=8, octaves=3, seed=587)
    creases = np.abs(np.sin((yy * 14.0 + warp * 0.52) * np.pi)) ** 0.30
    creases = 0.68 + 0.32 * creases
    height = (1.0 - pores) * 0.34 + micro * 0.42 + creases * 0.24

    # Fair warm Caucasian tone matching Elena left_profile.jpg & Part 00 base body
    base = np.array([0.742, 0.562, 0.456], dtype=np.float32)
    rosy = np.array([0.812, 0.558, 0.468], dtype=np.float32)
    grime = np.array([0.425, 0.345, 0.282], dtype=np.float32)

    albedo = base[None, None, :] * (0.91 + 0.14 * mottle)[..., None]
    r_fac = np.clip((rosy_n - 0.44) * 0.50, 0.0, 0.22)
    albedo = albedo * (1.0 - r_fac[..., None]) + rosy[None, None, :] * r_fac[..., None]
    g_fac = np.clip((grime_n - 0.64) * 0.72, 0.0, 0.14) + (1.0 - creases) * 0.12
    g_fac = np.clip(g_fac, 0.0, 0.18)
    albedo = albedo * (1.0 - g_fac[..., None]) + grime[None, None, :] * g_fac[..., None]
    albedo = np.clip(albedo, 0.28, 0.88)

    rough = np.clip(0.50 + 0.08 * (mottle - 0.5) + 0.06 * g_fac - 0.04 * micro, 0.42, 0.60)
    normal = height_to_normal_opengl(height, strength=3.6)

    save_png(albedo, OUT_DIR / "elena_hand_skin_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "elena_hand_skin_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "elena_hand_skin_roughness.png", "Non-Color")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gen_glove_leather()
    gen_glove_cordura()
    gen_glove_knuckle()
    gen_glove_palm()
    gen_hand_skin()
    print(f"[tex] Done — generated 15 PBR textures in {OUT_DIR}")


if __name__ == "__main__":
    main()
