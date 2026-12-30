"""Generate high-resolution procedural PBR textures for Marcus 'Zero' Cole's combat shirt & arms.

Runs inside Blender 5.3.1 Python (uses numpy 2.3.4 + bpy.data.images). All tangent-space normal
maps follow OpenGL (+Y up, mean blue > 180) and all roughness maps are clamped >= 0.045.

Textures written to ./textures/:
  - ripstop_{albedo,normal,roughness}.png   (1024x1024 seamless Crye G3 dusty steel-blue ripstop)
  - knit_{albedo,normal,roughness}.png      (1024x1024 seamless heathered charcoal-grey jersey rib-knit)
  - cuff_lining_albedo.png                  (1024x1024 seamless pale heathered grey rolled cuff lining)
  - velcro_loop_{albedo,normal,roughness}.png (512x512 seamless matte charcoal loop pile)
  - gauze_{albedo,normal,roughness}.png     (1024x1024 coherent wrap-space cotton gauze + dried crimson blood)
  - forearm_skin_{albedo,normal,roughness}.png (1024x1024 weathered skin + pores + hair + subtle veins)
  - patch_zero_normal.png                   (1024x1024 converted from gen_patch_art.py height map)
"""

from __future__ import annotations

import math
from pathlib import Path

import bpy
import numpy as np


OUT_DIR = Path(__file__).resolve().parent / "textures"


def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(rgb, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(rgb, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def _save_png(path: Path, arr: np.ndarray, colorspace: str = "Non-Color") -> None:
    """Save HxWx3 or HxW float32 array in [0,1] (row 0 = TOP) to 8-bit PNG via Blender."""
    if arr.ndim == 2:
        h, w = arr.shape
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[:, :, 0] = arr
        rgba[:, :, 1] = arr
        rgba[:, :, 2] = arr
    else:
        h, w, ch = arr.shape
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[:, :, :ch] = arr[:, :, :ch]
    rgba = np.clip(rgba, 0.0, 1.0)
    # Blender image pixels are bottom-to-top
    flipped = np.ascontiguousarray(rgba[::-1, :, :])
    # NOTE: bpy.data.images.pixels stores RAW numbers; for sRGB save we want PNG bytes to equal sRGB directly
    # Using image.save() on sRGB colorspace applies view transform only on save_render(), NOT image.save()!
    img = bpy.data.images.new(name=path.stem + "_tmp", width=w, height=h, alpha=False, float_buffer=False)
    img.colorspace_settings.name = colorspace
    if colorspace == "sRGB":
        # Blender expects linear float when assigning to float buffer? Actually pixels.foreach_set on 8-bit image
        # converts sRGB-flagged image pixels as-is on save(). Pass sRGB bytes directly via Non-Color raw write!
        pass
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(flipped.ravel())
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def _height_to_opengl_normal(height: np.ndarray, strength: float = 2.5, tile: bool = True) -> np.ndarray:
    """Convert normalized height [0,1] (row 0 = TOP, +V down in image space) to OpenGL +Y tangent normal."""
    if tile:
        dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
        # Row index increases downward, so image UP (+Y OpenGL) is decreasing row index
        dy = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) * 0.5 * strength
    else:
        dx = np.zeros_like(height)
        dy = np.zeros_like(height)
        dx[:, 1:-1] = (height[:, 2:] - height[:, :-2]) * 0.5 * strength
        dy[1:-1, :] = (height[:-2, :] - height[2:, :]) * 0.5 * strength
    nx = -dx
    ny = -dy
    nz = np.ones_like(height)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5], axis=-1)
    return np.clip(rgb, 0.0, 1.0)


def _tile_noise(h: int, w: int, freq_x: int, freq_y: int, seed: int) -> np.ndarray:
    """Smooth periodic value noise in [0,1] using bilinear upsampling (100% seamless tiling)."""
    rng = np.random.default_rng(seed)
    grid = rng.random((freq_y, freq_x), dtype=np.float32)
    yy = np.linspace(0, freq_y, h, endpoint=False, dtype=np.float32)
    xx = np.linspace(0, freq_x, w, endpoint=False, dtype=np.float32)
    y0 = np.floor(yy).astype(np.int32) % freq_y
    x0 = np.floor(xx).astype(np.int32) % freq_x
    y1 = (y0 + 1) % freq_y
    x1 = (x0 + 1) % freq_x
    fy = yy - np.floor(yy)
    fx = xx - np.floor(xx)
    # Smoothstep interpolation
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
        out += amp * _tile_noise(h, w, min(w // 2, f), min(h // 2, f), seed + i * 31)
        tot += amp
        amp *= 0.5
        f *= 2
    return out / max(1e-6, tot)


def _hex(s: str) -> np.ndarray:
    h = s.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def make_ripstop() -> None:
    n = 1024
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    # 32 ripstop cells across UV tile (with uv_scale=2.6 on sleeves -> ~3.4-3.9 mm matching 07 pants!)
    cells = 32.0
    wob_x = (_fbm(n, n, 6, 3, seed=111) - 0.5) * 0.004
    wob_y = (_fbm(n, n, 6, 3, seed=119) - 0.5) * 0.004
    px = ((xx / n + wob_x) * cells) % 1.0
    py = ((yy / n + wob_y) * cells) % 1.0
    cell_i = np.floor((xx / n + wob_x) * cells)
    cell_j = np.floor((yy / n + wob_y) * cells)

    d_x = np.minimum(px, 1.0 - px)
    d_y = np.minimum(py, 1.0 - py)
    rib_x = np.exp(-((d_x / 0.052) ** 2))
    rib_y = np.exp(-((d_y / 0.052) ** 2))
    checker = (cell_i + cell_j) % 2.0
    grid = np.maximum(rib_x * (0.88 + 0.20 * checker), rib_y * (0.88 + 0.20 * (1.0 - checker)))
    valley = np.maximum(
        np.exp(-(((d_x - 0.076) / 0.034) ** 2)),
        np.exp(-(((d_y - 0.076) / 0.034) ** 2)),
    ) * (1.0 - grid)

    # Fine plain-weave micro-threads inside every ripstop cell
    micro_f = 256.0
    m_x = 0.5 + 0.5 * np.sin((xx / n) * 2.0 * math.pi * micro_f)
    m_y = 0.5 + 0.5 * np.sin((yy / n) * 2.0 * math.pi * micro_f)
    parity = (np.floor(xx * (micro_f / n)) + np.floor(yy * (micro_f / n))) % 2.0
    weave = np.where(parity < 0.5, m_x * 0.78 + 0.22 * m_y, m_y * 0.78 + 0.22 * m_x)

    # Multi-scale organic stone-wash mottling & gritty urban concrete dust matching 07 pants!
    macro = _fbm(n, n, 2, 4, seed=91)
    wear = _fbm(n, n, 4, 5, seed=101)
    mid_m = _fbm(n, n, 7, 4, seed=163)
    fine_n = _fbm(n, n, 12, 4, seed=202)
    micro_grit = _tile_noise(n, n, 256, 256, seed=251)
    slub = 0.5 * (_tile_noise(n, n, 16, 192, seed=313) + _tile_noise(n, n, 192, 16, seed=317))

    height = np.clip(0.28 * weave + 0.46 * grid - 0.12 * valley + 0.14 * slub + 0.12 * fine_n + 0.08 * micro_grit, 0.0, 1.0)
    normal = _height_to_opengl_normal(height, strength=3.8, tile=True)

    # Harmonized desaturated dusty SWAT steel-blue matching 07_combat_pants_legs & refs/*.jpg
    base = _hex("#303F52")
    hi = _hex("#506276")
    lo = _hex("#1C2632")
    dust = _hex("#5E5B52")

    t_wash = np.clip(0.32 * macro + 0.38 * wear + 0.30 * mid_m, 0.0, 1.0)
    t_wash = np.clip((t_wash - 0.5) * 1.40 + 0.5, 0.0, 1.0)
    albedo = lo[None, None, :] * (1.0 - t_wash[:, :, None]) + hi[None, None, :] * t_wash[:, :, None]
    albedo = albedo * 0.64 + base[None, None, :] * 0.36
    albedo *= 1.0 + 0.046 * grid[:, :, None] - 0.032 * valley[:, :, None]
    albedo += (weave[:, :, None] - 0.5) * 0.015 + (slub[:, :, None] - 0.5) * 0.016

    scuff_f = np.clip((0.55 * fine_n + 0.45 * mid_m - 0.47) * 2.1, 0.0, 1.0)
    speck = np.clip((micro_grit - 0.60) * 1.7, 0.0, 1.0)
    dust_m = np.clip(scuff_f * (0.72 + 0.52 * speck) * 0.34, 0.0, 0.46)
    albedo = albedo * (1.0 - dust_m[:, :, None]) + dust[None, None, :] * dust_m[:, :, None]

    rough = np.clip(0.85 + (wear - 0.5) * 0.11 - 0.042 * grid + 0.06 * dust_m + (slub - 0.5) * 0.05, 0.77, 0.94)

    _save_png(OUT_DIR / "ripstop_albedo.png", np.clip(albedo, 0.0, 1.0))
    _save_png(OUT_DIR / "ripstop_normal.png", normal)
    _save_png(OUT_DIR / "ripstop_roughness.png", rough)
    print(f"[tex] ripstop mean normal B={normal[:,:,2].mean():.3f} rough=[{rough.min():.3f},{rough.max():.3f}]")


def make_cuff_lining() -> None:
    n = 1024
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    heather_l = _tile_noise(n, n, 128, 256, seed=303)
    heather_m = _fbm(n, n, 8, 4, seed=404)
    macro = _fbm(n, n, 3, 3, seed=505)
    dust_n = _fbm(n, n, 12, 4, seed=521)
    micro_g = _tile_noise(n, n, 256, 256, seed=541)

    # Weathered pale slate-grey reverse-side ripstop cuff lining matching refs/front.jpg & refs/back.jpg
    # (Subtle grime/dust breakup — never clean plastic donut grey!)
    c_base = _hex("#5B6066")
    c_hi = _hex("#72787F")
    c_lo = _hex("#3E4348")
    c_dust = _hex("#5F5B53")

    cells = 32.0
    px = (xx / n * cells) % 1.0
    py = (yy / n * cells) % 1.0
    grid = np.maximum(
        np.exp(-((np.minimum(px, 1.0 - px)) / 0.062) ** 2),
        np.exp(-((np.minimum(py, 1.0 - py)) / 0.062) ** 2),
    )
    # Fine reverse plain weave threads
    wf = 224.0
    weave = 0.5 + 0.5 * np.sin((xx / n) * 2.0 * math.pi * wf) * 0.5 + 0.5 * np.sin((yy / n) * 2.0 * math.pi * wf) * 0.5
    ct = np.clip(0.36 * heather_m + 0.30 * heather_l + 0.34 * macro, 0.0, 1.0)
    ct = np.clip((ct - 0.5) * 1.45 + 0.5, 0.0, 1.0)
    c_alb = c_lo[None, None, :] * (1.0 - ct[:, :, None]) + c_hi[None, None, :] * ct[:, :, None]
    c_alb = c_alb * 0.62 + c_base[None, None, :] * 0.38
    c_alb *= 0.975 + 0.042 * grid[:, :, None]
    c_alb += (weave[:, :, None] - 0.5) * 0.014

    grime_m = np.clip((dust_n - 0.44) * 1.65 * (0.65 + 0.45 * micro_g) * 0.42, 0.0, 0.45)
    c_alb = c_alb * (1.0 - grime_m[:, :, None]) + c_dust[None, None, :] * grime_m[:, :, None]
    _save_png(OUT_DIR / "cuff_lining_albedo.png", np.clip(c_alb, 0.0, 1.0))

    c_h = np.clip(0.36 * weave + 0.32 * grid + 0.18 * heather_l + 0.14 * dust_n, 0.0, 1.0)
    c_nrm = _height_to_opengl_normal(c_h, strength=4.2, tile=True)
    c_rgh = np.clip(0.87 + (macro - 0.5) * 0.09 - 0.03 * grid + 0.05 * grime_m, 0.80, 0.95)
    _save_png(OUT_DIR / "cuff_lining_normal.png", c_nrm)
    _save_png(OUT_DIR / "cuff_lining_roughness.png", c_rgh)
    print(f"[tex] cuff_lining written (mean N.B={c_nrm[:,:,2].mean():.3f} rough=[{c_rgh.min():.3f},{c_rgh.max():.3f}])")


def make_knit_and_cuff_lining() -> None:
    n = 1024
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)

    # Fine athletic jersey vertical rib-knit wales (V-chevron loops along Y)
    wales = 148.0
    courses = 220.0
    u = xx / n * wales * 2.0 * math.pi
    v = yy / n * courses * 2.0 * math.pi
    # Jersey loop chevron profile
    rib = 0.5 + 0.5 * np.sin(u + 0.35 * np.sin(v))
    course = 0.5 + 0.5 * np.sin(v + 0.45 * np.cos(u))
    loop = np.clip(0.62 * rib + 0.38 * course, 0.0, 1.0)

    # Authentic heathered dual-tone charcoal-grey yarn speckling
    heather_l = _tile_noise(n, n, 128, 256, seed=303)
    heather_m = _fbm(n, n, 8, 4, seed=404)
    macro = _fbm(n, n, 3, 3, seed=505)

    # Deep grounded charcoal-grey athletic knit matching refs/front.jpg & refs/back.jpg under AgX - Punchy
    dark_yarn = _hex("#2A2C2F")
    mid_yarn = _hex("#393C40")
    light_yarn = _hex("#4E5257")

    t = np.clip(0.55 * heather_l + 0.30 * heather_m + 0.15 * loop, 0.0, 1.0)
    albedo = np.where(
        t[:, :, None] < 0.55,
        dark_yarn[None, None, :] + (mid_yarn - dark_yarn)[None, None, :] * (t[:, :, None] / 0.55),
        mid_yarn[None, None, :] + (light_yarn - mid_yarn)[None, None, :] * ((t[:, :, None] - 0.55) / 0.45),
    )
    albedo *= 0.90 + 0.18 * macro[:, :, None]

    height = np.clip(0.72 * loop + 0.18 * heather_l + 0.10 * heather_m, 0.0, 1.0)
    normal = _height_to_opengl_normal(height, strength=3.2, tile=True)
    rough = np.clip(0.86 + (macro - 0.5) * 0.10 - 0.04 * loop + (heather_l - 0.5) * 0.05, 0.79, 0.95)

    _save_png(OUT_DIR / "knit_albedo.png", np.clip(albedo, 0.0, 1.0))
    _save_png(OUT_DIR / "knit_normal.png", normal)
    _save_png(OUT_DIR / "knit_roughness.png", rough)
    print(f"[tex] knit mean normal B={normal[:,:,2].mean():.3f} rough=[{rough.min():.3f},{rough.max():.3f}]")

    make_cuff_lining()


def make_velcro() -> None:
    n = 512
    # Fuzzy dark charcoal matte loop Velcro pile
    pile1 = _tile_noise(n, n, 128, 128, seed=601)
    pile2 = _tile_noise(n, n, 64, 64, seed=602)
    swirl = _fbm(n, n, 12, 3, seed=603)
    h = np.clip(0.55 * pile1 + 0.30 * pile2 + 0.15 * swirl, 0.0, 1.0)
    normal = _height_to_opengl_normal(h, strength=4.2, tile=True)
    base = _hex("#23262A")
    albedo = base[None, None, :] * (0.78 + 0.44 * h[:, :, None])
    rough = np.clip(0.92 + (swirl - 0.5) * 0.08, 0.87, 0.97)
    _save_png(OUT_DIR / "velcro_loop_albedo.png", np.clip(albedo, 0.0, 1.0))
    _save_png(OUT_DIR / "velcro_loop_normal.png", normal)
    _save_png(OUT_DIR / "velcro_loop_roughness.png", rough)
    print(f"[tex] velcro mean normal B={normal[:,:,2].mean():.3f}")


def make_gauze_and_blood() -> None:
    """Coherent wrap-space cotton gauze PBR texture with realistic bleeding dried crimson/rust stains.

    UV convention on Bandage_Gauze_L:
      U (x pixel): wraps circumferentially around arm:
        U=0.00 -> +X? No, angle theta around X-axis starting at:
        theta=0    (-Y FRONT, visible in front.jpg!) -> U=0.00 / 1.00
        theta=pi/2 (+Z DORSAL/OUTER when arm lowered, visible in left_profile.jpg!) -> U=0.25
        theta=pi   (+Y BACK, visible in back.jpg!) -> U=0.50
        theta=3pi/2 (-Z VOLAR/INNER underside) -> U=0.75
      V (y pixel, row 0 = TOP = distal glove cuff X=+0.748, row H-1 = BOT = proximal cuff X=+0.630):
        V=1.0 (top image) -> distal end right next to glove cuff
        V=0.0 (bot image) -> proximal end facing rolled sleeve cuff
    """
    n = 1024
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    u = xx / n  # 0..1 around arm circumference (seamless horizontally!)
    v = 1.0 - yy / n  # 0 (proximal) -> 1 (distal wrist/glove)

    # Loose open-weave medical cotton gauze fibers (visible warp/weft criss-cross!)
    warp_f = 180.0
    weft_f = 128.0
    wx = np.abs(np.sin(u * math.pi * warp_f + 0.25 * np.sin(v * 20.0 * math.pi)))
    wy = np.abs(np.sin(v * math.pi * weft_f + 0.25 * np.sin(u * 18.0 * math.pi)))
    thread_h = np.maximum(wx ** 2.2, wy ** 2.2)
    # Cross-weave tiny dark pores between threads
    pore = (1.0 - wx) * (1.0 - wy)

    grime = _fbm(n, n, 6, 5, seed=707)
    fine_g = _fbm(n, n, 24, 3, seed=708)

    # Wrap-edge dust darkening per turn (~11 turns along V)
    turns = 11.0
    turn_phase = (v * turns + u * 1.0) % 1.0
    edge_shadow = np.exp(-(turn_phase / 0.09) ** 2) * 0.22

    # Base dusty off-white cotton gauze (#B0A395 -> dirty #8D8175)
    g_clean = _hex("#C2B6A6")
    g_mid = _hex("#A39689")
    g_dirty = _hex("#766B5E")
    albedo = g_clean[None, None, :] * (1.0 - grime[:, :, None]) + g_mid[None, None, :] * grime[:, :, None]
    dirt_m = np.clip((fine_g - 0.50) * 0.9 + edge_shadow * 0.8 + pore * 0.35, 0.0, 0.65)
    albedo = albedo * (1.0 - dirt_m[:, :, None]) + g_dirty[None, None, :] * dirt_m[:, :, None]
    # Darken slightly toward wrist/glove edge and proximal rolled edge
    end_dirt = np.clip((0.14 - v) * 2.2, 0.0, 0.26) + np.clip((v - 0.88) * 2.5, 0.0, 0.32)
    albedo *= 1.0 - end_dirt[:, :, None] * 0.55

    # Helper for seamless circular Gaussian blotch in (u, v) wrap space
    def blotch(cu: float, cv: float, su: float, sv: float, amp: float, shear: float = 0.0) -> np.ndarray:
        du = ((u - cu + 0.5) % 1.0) - 0.5
        dv = v - cv
        du2 = du + dv * shear
        return amp * np.exp(-((du2 / su) ** 2 + (dv / sv) ** 2))

    # Realistic multi-region dried bloodstain matching front.jpg, left_profile.jpg, back.jpg:
    # Keep ~60-70% dusty off-white gauze visible with sharp diagonal soaked streaks & subtle organic splatter!
    bleed_warp = (grime - 0.5) * 0.28 + (fine_g - 0.5) * 0.24
    blood_raw = (
        # FRONT (-Y, u~0.0/1.0): angled crimson streak across middle-distal turns
        blotch(0.03, 0.56, 0.068, 0.19, 1.05, shear=0.42)
        + blotch(0.95, 0.44, 0.045, 0.13, 0.68, shear=-0.25)
        + blotch(0.09, 0.72, 0.036, 0.09, 0.55, shear=0.22)
        # DORSAL/OUTER (+Z, u~0.25, left_profile.jpg!): crisp diagonal rust/crimson band
        + blotch(0.24, 0.48, 0.062, 0.17, 1.08, shear=0.52)
        + blotch(0.31, 0.64, 0.040, 0.10, 0.64, shear=0.35)
        # BACK (+Y, u~0.50, back.jpg!): heavier soaked stain across proximal-middle turns
        + blotch(0.49, 0.36, 0.082, 0.21, 1.18, shear=-0.42)
        + blotch(0.41, 0.55, 0.048, 0.12, 0.74, shear=-0.28)
        # VOLAR/INNER (-Z, u~0.75): subtle seeped-through smears only
        + blotch(0.75, 0.46, 0.052, 0.14, 0.46, shear=0.22)
    )
    blood_f = np.clip(blood_raw * (0.76 + 0.42 * thread_h) + bleed_warp * 0.65, 0.0, 1.45)
    # Feather outer brown-rust halo vs dark coagulated dried crimson core
    halo = np.clip((blood_f - 0.24) / 0.36, 0.0, 1.0)
    core = np.clip((blood_f - 0.56) / 0.42, 0.0, 1.0)
    deep = np.clip((blood_f - 0.88) / 0.34, 0.0, 1.0)

    b_halo = _hex("#8C6A58")   # dried rust-brown serum halo
    b_mid = _hex("#76362A")    # dried crimson blood
    b_deep = _hex("#3B1411")   # dark coagulated blood core

    # Crisp irregular micro-splatter specks (small sharp droplets, no fuzzy polka dots!)
    rng = np.random.default_rng(709)
    splat = np.zeros((n, n), dtype=np.float32)
    for _ in range(110):
        su = rng.random()
        sv = rng.uniform(0.14, 0.86)
        rad = rng.uniform(0.0022, 0.0068)
        amp = rng.uniform(0.55, 1.05)
        splat += blotch(su, sv, rad, rad * rng.uniform(0.7, 1.6), amp, shear=rng.uniform(-0.4, 0.4))
    halo = np.clip(np.maximum(halo, splat * 0.85), 0.0, 1.0)
    core = np.clip(np.maximum(core, np.clip((splat - 0.42) * 2.1, 0.0, 1.0)), 0.0, 1.0)

    albedo = albedo * (1.0 - halo[:, :, None] * 0.78) + b_halo[None, None, :] * (halo[:, :, None] * 0.78)
    albedo = albedo * (1.0 - core[:, :, None] * 0.88) + b_mid[None, None, :] * (core[:, :, None] * 0.88)
    albedo = albedo * (1.0 - deep[:, :, None] * 0.84) + b_deep[None, None, :] * (deep[:, :, None] * 0.84)

    # Height: open-weave threads + slight stiffening over soaked blood crust
    height = np.clip(0.72 * thread_h + 0.14 * fine_g + 0.14 * (1.0 - edge_shadow) - 0.05 * core, 0.0, 1.0)
    normal = _height_to_opengl_normal(height, strength=3.8, tile=True)
    rough = np.clip(0.92 + (grime - 0.5) * 0.06 - 0.24 * core - 0.08 * halo, 0.56, 0.97)

    _save_png(OUT_DIR / "gauze_albedo.png", np.clip(albedo, 0.0, 1.0))
    _save_png(OUT_DIR / "gauze_normal.png", normal)
    _save_png(OUT_DIR / "gauze_roughness.png", rough)
    print(f"[tex] gauze mean normal B={normal[:,:,2].mean():.3f} rough=[{rough.min():.3f},{rough.max():.3f}]")


def make_forearm_skin() -> None:
    """Realistic weathered Caucasian/Mediterranean muscular forearm skin.

    Smooth organic sun mottling, soft subsurface capillary warmth, subtle dorsal/volar veins
    (periodic wrap without edge seams!), and fine anti-aliased skin pores & subtle hair shading.
    """
    n = 1024
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    u = xx / n
    v = 1.0 - yy / n

    ang = u * 2.0 * math.pi
    dorsal = 0.5 + 0.5 * np.sin(ang - 0.15)
    mottle = _fbm(n, n, 6, 5, seed=801)
    pores = _tile_noise(n, n, 384, 384, seed=802)
    micro = _fbm(n, n, 24, 4, seed=803)
    follicle = _fbm(n, n, 64, 3, seed=804)

    s_dorsal = _hex("#9D7459")   # weathered olive-tan sun-exposed outer forearm matching head v7
    s_volar = _hex("#B88F73")    # slightly paler warm olive inner forearm
    s_red = _hex("#945D4B")      # subtle warm capillary mottling
    s_grime = _hex("#53473C")    # tactile field dust/grime near wrist

    alb = s_volar[None, None, :] * (1.0 - dorsal[:, :, None]) + s_dorsal[None, None, :] * dorsal[:, :, None]
    red_m = np.clip((mottle - 0.48) * 0.70, 0.0, 0.28)
    alb = alb * (1.0 - red_m[:, :, None]) + s_red[None, None, :] * red_m[:, :, None]
    alb *= 0.92 + 0.16 * micro[:, :, None]

    # Soft seamless periodic blue-green veins (visible organic relief without hard edge jump)
    def soft_vein(cu: float, amp_w: float, freq: float, width: float, phase: float) -> np.ndarray:
        du = ((u - cu + amp_w * np.sin(v * freq * math.pi + phase) + (mottle - 0.5) * 0.03 + 0.5) % 1.0) - 0.5
        return np.exp(-(du / width) ** 2)

    veins = np.clip(
        0.65 * soft_vein(0.72, 0.025, 2.2, 0.014, 0.4)
        + 0.55 * soft_vein(0.26, 0.020, 2.8, 0.012, 1.8)
        + 0.45 * soft_vein(0.46, 0.018, 1.9, 0.011, 2.6),
        0.0, 1.0,
    ) * np.clip(v * 1.2 + 0.15, 0.2, 1.0)
    vein_col = _hex("#5D6B67")
    alb = alb * (1.0 - veins[:, :, None] * 0.16) + vein_col[None, None, :] * (veins[:, :, None] * 0.16)

    # Richer dorsal forearm hair micro-shading (smooth anisotropic noise, zero blocky dashes)
    hair_aniso = _tile_noise(n, n, 384, 96, seed=807)
    hair_shade = np.clip((hair_aniso - 0.52) * 0.65, 0.0, 0.24) * np.clip(dorsal * 1.25 - 0.10, 0.0, 1.0) * (0.55 + 0.45 * follicle)
    hair_col = _hex("#423124")
    alb = alb * (1.0 - hair_shade[:, :, None] * 0.78) + hair_col[None, None, :] * (hair_shade[:, :, None] * 0.78)

    # Noticeable light field dust/grime near wrist cuff and dorsal forearm
    dirt_m = np.clip((np.maximum(0.0, v - 0.60) * 0.50 + (micro - 0.54) * 0.42) * (0.5 + 0.5 * dorsal), 0.0, 0.26)
    alb = alb * (1.0 - dirt_m[:, :, None]) + s_grime[None, None, :] * dirt_m[:, :, None]

    # Rich multi-scale skin pore + follicle + vein height relief (target OpenGL +Y std ~10-15!)
    pore_hi = _tile_noise(n, n, 256, 256, seed=811)
    height = np.clip(
        0.50
        + 0.22 * (pores - 0.5)
        + 0.16 * (pore_hi - 0.5)
        + 0.18 * (micro - 0.5)
        + 0.14 * (follicle - 0.5)
        + 0.16 * veins
        - 0.10 * hair_shade,
        0.0, 1.0,
    )
    normal = _height_to_opengl_normal(height, strength=3.4, tile=True)
    rough = np.clip(0.50 + (mottle - 0.5) * 0.14 + (pore_hi - 0.5) * 0.08 + 0.10 * dirt_m + 0.06 * hair_shade - 0.03 * (1.0 - dorsal), 0.44, 0.70)

    _save_png(OUT_DIR / "forearm_skin_albedo.png", np.clip(alb, 0.0, 1.0))
    _save_png(OUT_DIR / "forearm_skin_normal.png", normal)
    _save_png(OUT_DIR / "forearm_skin_roughness.png", rough)
    print(f"[tex] forearm_skin normal B={normal[:,:,2].mean():.3f} std_rgb={normal.std(axis=(0,1))*255} rough=[{rough.min():.3f},{rough.max():.3f}]")


def convert_patch_normal() -> None:
    hp = OUT_DIR / "patch_zero_height.png"
    if not hp.exists():
        print(f"[tex] WARN: {hp} missing; run gen_patch_art.py first!")
        return
    img = bpy.data.images.load(str(hp))
    w, h = img.size
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    bpy.data.images.remove(img)
    gray = buf.reshape((h, w, 4))[::-1, :, 0]
    normal = _height_to_opengl_normal(gray, strength=6.0, tile=False)
    _save_png(OUT_DIR / "patch_zero_normal.png", normal)
    print(f"[tex] patch_zero_normal mean B={normal[:,:,2].mean():.3f}")


def main() -> None:
    import sys

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    only: set[str] | None = None
    if "--only" in sys.argv:
        idx = sys.argv.index("--only")
        if idx + 1 < len(sys.argv):
            only = {s.strip() for s in sys.argv[idx + 1].split(",") if s.strip()}

    if only is None or "ripstop" in only:
        make_ripstop()
    if only is None:
        make_knit_and_cuff_lining()
    elif "cuff" in only:
        make_cuff_lining()
    if only is None or "velcro" in only:
        make_velcro()
    if only is None or "gauze" in only:
        make_gauze_and_blood()
    if only is None or "skin" in only:
        make_forearm_skin()
    if only is None or "patch" in only:
        convert_patch_normal()
    print(f"[generate_textures] All requested textures written to {OUT_DIR} (only={only})")


if __name__ == "__main__":
    main()
