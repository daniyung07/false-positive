"""Vectorized NumPy 2K PBR texture generator for #03 Leo 'Ghost' Volkov (01_head_face_sunglasses).

Generates strictly 3D-world-space UV-mapped PBR maps inside Blender 5.3.1's bundled Python 3.13
(NumPy only, zero PIL dependency, zero 2D photo projection onto curved 3D geometry):
  - head_albedo.png (2K sRGB): Slavic athletic skin (#CFA58E), subtle 1-day jaw stubble shadow,
    realistic lip vermilion, 100% clean MPFB hair-tail removal on rear neck/scalp, and continuous
    high-skin-fade scalp undercoat (#332921).
  - head_normal.png (2K Non-Color, OpenGL +Y): Rich facial pores, micro-wrinkles, subtle 1-day
    follicle relief, and fade stubble texture (std ~11-14, mean_B > 220).
  - head_roughness.png (2K Non-Color): T-zone 0.40-0.47, cheeks 0.49-0.60, matte fade scalp 0.74-0.90.
  - buzz_cap_albedo.png (1K RGBA sRGB + feathered bristle alpha): Plush multi-tone dark-brown (#332921)
    cropped buzzcut with realistic individual light-catching hair fibers, dark root crevices, and
    organic alpha-feathered follicle transition along the entire hairline & fade border (ZERO hard step!).
  - buzz_cap_normal.png / buzz_cap_roughness.png (1K Non-Color): High-relief cropped hair micro-strand
    OpenGL +Y normal & strictly matte roughness (0.74-0.92 >= 0.68).
  - buzz_tuft_card.png (1024x512 RGBA): Fine color-matched short-hair silhouette micro-bristles.
  - frame_normal.png / frame_roughness.png (1K Non-Color): Fine matte ballistic nylon micro-grain.
  - eye_leo.png (from MPFB grey_eye.png): Cool Slavic steel-grey/hazel iris + realistic sclera + lid AO.
  - eyebrow_leo.png (1024x512 RGBA): ~880 tapered dark-brown brow hairs (pure transparent background).
  - eyelash_leo.png (1024x256 RGBA): Short natural masculine upper lash-line hairs.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Tuple

import bpy
import numpy as np


# ---------------------------------------------------------------------------
# Image I/O & Vectorized 3D Noise Helpers
# ---------------------------------------------------------------------------

def _save_rgba_png(arr: np.ndarray, path: Path, colorspace: str = "sRGB") -> Path:
    """Save float32 RGBA array shape (H, W, 4) in [0,1], row 0 = TOP (v=1), via Blender Image API."""
    h, w, c = arr.shape
    assert c == 4, f"Expected RGBA, got {arr.shape}"
    flipped = np.flipud(np.clip(arr, 0.0, 1.0)).astype(np.float32)
    img = bpy.data.images.new(name=f"_tmp_{path.stem}", width=w, height=h, alpha=True, float_buffer=False)
    try:
        img.colorspace_settings.name = colorspace
        img.pixels.foreach_set(flipped.ravel())
        img.filepath_raw = str(path)
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)
    return path


def _load_image_topdown(path: Path) -> np.ndarray:
    """Load an image via Blender as float32 RGBA (H, W, 4), row 0 = TOP (v=1)."""
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = img.size[0], img.size[1]
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        arr = buf.reshape((h, w, 4))
        return np.flipud(arr).copy()
    finally:
        bpy.data.images.remove(img)


def _sample_bilinear(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w, _ = tex.shape
    fx = np.clip(u, 0.0, 1.0) * (w - 1)
    fy = np.clip(1.0 - v, 0.0, 1.0) * (h - 1)
    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (fx - x0)[..., None]
    wy = (fy - y0)[..., None]
    return (
        (tex[y0, x0] * (1.0 - wx) + tex[y0, x1] * wx) * (1.0 - wy)
        + (tex[y1, x0] * (1.0 - wx) + tex[y1, x1] * wx) * wy
    )


def _hash3(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int = 0) -> np.ndarray:
    n = (
        ix.astype(np.int64) * 374761393
        + iy.astype(np.int64) * 668265263
        + iz.astype(np.int64) * 2147483647
        + seed * 1442695041
    )
    n = (n ^ (n >> 13)) * 1274126177
    n = n ^ (n >> 16)
    return ((n & 0x7FFFFFFF).astype(np.float32)) / float(0x7FFFFFFF)


def _value_noise_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray, freq: float, seed: int = 0) -> np.ndarray:
    px = x * freq
    py = y * freq
    pz = z * freq
    ix = np.floor(px).astype(np.int32)
    iy = np.floor(py).astype(np.int32)
    iz = np.floor(pz).astype(np.int32)
    fx = px - ix
    fy = py - iy
    fz = pz - iz
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    uz = fz * fz * (3.0 - 2.0 * fz)

    c000 = _hash3(ix, iy, iz, seed)
    c100 = _hash3(ix + 1, iy, iz, seed)
    c010 = _hash3(ix, iy + 1, iz, seed)
    c110 = _hash3(ix + 1, iy + 1, iz, seed)
    c001 = _hash3(ix, iy, iz + 1, seed)
    c101 = _hash3(ix + 1, iy, iz + 1, seed)
    c011 = _hash3(ix, iy + 1, iz + 1, seed)
    c111 = _hash3(ix + 1, iy + 1, iz + 1, seed)

    x00 = c000 + (c100 - c000) * ux
    x10 = c010 + (c110 - c010) * ux
    x01 = c001 + (c101 - c001) * ux
    x11 = c011 + (c111 - c011) * ux
    xy0 = x00 + (x10 - x00) * uy
    xy1 = x01 + (x11 - x01) * uy
    return xy0 + (xy1 - xy0) * uz


def _fbm3(x: np.ndarray, y: np.ndarray, z: np.ndarray, base_freq: float, octaves: int = 3, seed: int = 1) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float32)
    amp = 0.5
    norm = 0.0
    freq = base_freq
    for i in range(octaves):
        out += amp * _value_noise_3d(x, y, z, freq, seed=seed + i * 31)
        norm += amp
        amp *= 0.5
        freq *= 2.07
    return out / norm


def _smoothstep(edge0: float | np.ndarray, edge1: float | np.ndarray, x: np.ndarray) -> np.ndarray:
    denom = np.maximum(np.abs(edge1 - edge0), 1e-6)
    t = np.clip((x - edge0) / np.where(edge1 >= edge0, denom, -denom), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _dilate_rgba(img: np.ndarray, mask: np.ndarray, iterations: int = 10) -> np.ndarray:
    out = img.copy()
    valid = mask.copy()
    for _ in range(iterations):
        pad_v = np.pad(valid.astype(np.float32), 1, mode="constant", constant_values=0.0)
        pad_c = np.pad(out * valid[..., None], ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)
        n_sum = pad_v[:-2, 1:-1] + pad_v[2:, 1:-1] + pad_v[1:-1, :-2] + pad_v[1:-1, 2:]
        c_sum = pad_c[:-2, 1:-1] + pad_c[2:, 1:-1] + pad_c[1:-1, :-2] + pad_c[1:-1, 2:]
        fill = (~valid) & (n_sum > 0.0)
        if not np.any(fill):
            break
        out[fill] = c_sum[fill] / n_sum[fill][..., None]
        valid[fill] = True
    return out


def _hex_srgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def _draw_smooth_stroke(
    canvas: np.ndarray,
    pts_x: np.ndarray,
    pts_y: np.ndarray,
    radii: np.ndarray,
    col: np.ndarray,
    alpha_arr: np.ndarray,
) -> None:
    """Rasterize a smooth continuous tapered polyline using exact capsule segment SDF."""
    h, w, _ = canvas.shape
    pad = float(radii.max()) + 1.5
    x0 = max(2, int(math.floor(float(pts_x.min()) - pad)))
    x1 = min(w - 3, int(math.ceil(float(pts_x.max()) + pad)))
    y0 = max(2, int(math.floor(float(pts_y.min()) - pad)))
    y1 = min(h - 3, int(math.ceil(float(pts_y.max()) + pad)))
    if x1 <= x0 or y1 <= y0:
        return
    gx = np.arange(x0, x1 + 1, dtype=np.float32)[None, :]
    gy = np.arange(y0, y1 + 1, dtype=np.float32)[:, None]

    best_a = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.float32)
    for k in range(len(pts_x) - 1):
        ax, ay = float(pts_x[k]), float(pts_y[k])
        bx, by = float(pts_x[k + 1]), float(pts_y[k + 1])
        vx, vy = bx - ax, by - ay
        vlen2 = vx * vx + vy * vy
        if vlen2 < 1e-6:
            continue
        t = np.clip(((gx - ax) * vx + (gy - ay) * vy) / vlen2, 0.0, 1.0)
        dx = gx - (ax + t * vx)
        dy = gy - (ay + t * vy)
        dist = np.sqrt(dx * dx + dy * dy)
        r = float(radii[k]) * (1.0 - t) + float(radii[k + 1]) * t
        al = float(alpha_arr[k]) * (1.0 - t) + float(alpha_arr[k + 1]) * t
        cov = np.clip((r + 0.65 - dist) / 1.3, 0.0, 1.0) * al
        best_a = np.maximum(best_a, cov)

    dst_a = canvas[y0 : y1 + 1, x0 : x1 + 1, 3]
    out_a = best_a + dst_a * (1.0 - best_a)
    safe = np.maximum(out_a, 1e-6)
    for ch in range(3):
        dst_c = canvas[y0 : y1 + 1, x0 : x1 + 1, ch]
        canvas[y0 : y1 + 1, x0 : x1 + 1, ch] = (float(col[ch]) * best_a + dst_c * dst_a * (1.0 - best_a)) / safe
    canvas[y0 : y1 + 1, x0 : x1 + 1, 3] = out_a


# ---------------------------------------------------------------------------
# Shared Military High-Skin-Fade Buzzcut Profile (Head Undercoat + Feathered Cap!)
# ---------------------------------------------------------------------------

def eval_buzz_fade_profile(
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    outer_skin_only: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Leo's smooth military high-skin-fade density and plush top-crown mask in 3D world space.

    Matches all 4 refs:
      - front.jpg / three_quarter.jpg: crisp athletic slightly rounded hairline at Z ~ 1.766 m,
        clean high-skin fade tapering smoothly down temples above ears.
      - left_profile.jpg: plush dark-brown top (~1.755..1.830 m), long silky ~52 mm fade gradient
        down upper parietal/temple/occiput into clean bare skin above ear & nape.
      - back.jpg: rich cropped dark-brown upper crown fading smoothly across Z=1.735..1.645 m
        into bare skin across lower nape.
    """
    ax = np.abs(px)
    head_cy = -0.036
    rel_y = py - head_cy
    theta = np.arctan2(ax, -rel_y)  # 0=forehead, pi/2=temple/ear, pi=occiput back

    # Upper full-density buzzline (where cropped hair reaches full ~7-10 mm volume)
    k_th = np.array([0.00, 0.36, 0.72, 1.05, 1.38, 1.72, 2.08, 2.52, 3.1416], dtype=np.float32)
    k_z_full = np.array([1.768, 1.771, 1.774, 1.760, 1.756, 1.750, 1.738, 1.726, 1.720], dtype=np.float32)
    # Lower bare-skin fade border (long smooth ~55-70 mm barber high-skin fade on sides & back!)
    k_z_zero = np.array([1.761, 1.764, 1.763, 1.726, 1.704, 1.692, 1.672, 1.650, 1.642], dtype=np.float32)

    z_full = np.interp(theta, k_th, k_z_full).astype(np.float32)
    z_zero = np.interp(theta, k_th, k_z_zero).astype(np.float32)

    # Fine natural hairline micro-follicle breakup (organic feathering, zero straight ruler line!)
    n_edge = (
        (_value_noise_3d(px, py, pz, 240.0, seed=409) - 0.5) * 0.0032
        + (_value_noise_3d(px, py, pz, 760.0, seed=433) - 0.5) * 0.0016
    )
    pz_j = pz + n_edge

    t_fade = np.clip((pz_j - z_zero) / np.maximum(z_full - z_zero, 0.0060), 0.0, 1.0)
    # Smooth barber fade curve (concave high-fade on sides/back so transition into skin is buttery smooth!)
    side_back = _smoothstep(0.68, 1.25, theta)
    fade_gamma = 1.0 + 0.65 * side_back
    fade_curve = np.power(t_fade * t_fade * (3.0 - 2.0 * t_fade), fade_gamma)

    # Subtle faded upper-temple point in front of ear (fades softly into bare skin around Z ~ 1.705)
    sb_y = np.exp(-((py + 0.056) / 0.011) ** 2)
    sb_z = _smoothstep(1.695, 1.726, pz_j) * _smoothstep(1.762, 1.736, pz_j)
    sb_x = _smoothstep(0.058, 0.068, ax)
    temple_fade = sb_y * sb_z * sb_x * 0.36

    # Strict ear cartilage exclusion (keeps ear 100% clean bare skin!)
    ear_dist = np.sqrt(((py + 0.024) / 0.023) ** 2 + ((pz - 1.694) / 0.038) ** 2)
    ear_exclude = _smoothstep(0.0725, 0.0775, ax) * _smoothstep(1.06, 0.78, ear_dist)

    hair_density = np.clip(np.maximum(fade_curve, temple_fade) * (1.0 - ear_exclude) * outer_skin_only, 0.0, 1.0)
    # Broad buttery-smooth cap alpha ramp starting well above cap skirt (r=0..2 stays alpha=0.0!)
    # and reaching full opacity gradually over ~35 mm so there is ZERO horizontal band in back/side views!
    z_cap_start = z_zero + (z_full - z_zero) * (0.48 + 0.14 * side_back)
    z_cap_solid = z_full + 0.014 + 0.022 * side_back
    cap_alpha_env = _smoothstep(z_cap_start, z_cap_solid, pz_j) * (1.0 - ear_exclude) * outer_skin_only
    return hair_density, cap_alpha_env


def eval_buzz_hair_rgb(
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    hair_hex: str = "#332921",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute realistic high-grain matte dark-brown cropped buzzcut color, strand mask, and height in 3D space.

    Calibrated so individual short dark-brown (#332921 -> #524338) cropped hair tips catch subtle
    studio light against deep dark-umber (#17120E) root crevices — plush cropped hair, NEVER dark velvet clay!
    """
    hair_base = _hex_srgb(hair_hex)  # ~ (0.20, 0.16, 0.13) sRGB
    # Multi-scale granular cropped hair fiber & tuft clusters
    n_clump = _fbm3(px * 1.15, py * 0.95, pz * 1.15, 210.0, octaves=3, seed=503)
    n_tuft = _value_noise_3d(px * 1.80, py * 1.25 + pz * 0.35, pz * 1.65, 860.0, seed=521)
    n_strand_a = _value_noise_3d(px * 2.4, py * 1.4 + pz * 0.45, pz * 2.1, 1950.0, seed=547)
    n_strand_b = _value_noise_3d(px * 1.9 + 0.013, py * 2.1 - 0.009, pz * 1.7, 3200.0, seed=577)

    strand_sig = 0.42 * n_strand_a + 0.36 * n_strand_b + 0.22 * n_tuft
    bristle = _smoothstep(0.24, 0.78, strand_sig)

    # Rich granular tonal contrast: deep roots, true #332921 dark brown body, subtle warm-ash cropped hair tips!
    root_dark = hair_base * np.array([0.46, 0.43, 0.40], dtype=np.float32)
    mid_brown = hair_base * np.array([1.15, 1.10, 1.04], dtype=np.float32)
    warm_tip = hair_base * np.array([1.68, 1.56, 1.44], dtype=np.float32)

    t1 = np.clip(bristle * (0.68 + 0.48 * n_clump), 0.0, 1.0)[..., None]
    col = root_dark * (1.0 - t1) + mid_brown * t1
    tip_w = (_smoothstep(0.58, 0.90, strand_sig) * (0.48 + 0.52 * n_clump))[..., None]
    col = col * (1.0 - tip_w * 0.52) + warm_tip * (tip_w * 0.52)

    # Natural subtle top crown light catch vs slightly deeper occiput shadow
    crown_lift = 0.90 + 0.18 * _smoothstep(1.70, 1.825, pz)
    col = np.clip(col * crown_lift[..., None], 0.0, 1.0)

    height = (bristle - 0.45) * 0.85 + (n_tuft - 0.5) * 0.52 + (n_clump - 0.5) * 0.32
    return col.astype(np.float32), bristle.astype(np.float32), height.astype(np.float32)


# ---------------------------------------------------------------------------
# Main Texture Generators
# ---------------------------------------------------------------------------

def generate_all_head_textures(
    out_dir: Path,
    uv_pos: np.ndarray,
    uv_nrm: np.ndarray,
    uv_hm08: np.ndarray,
    uv_mask: np.ndarray,
    cap_uv_pos: np.ndarray,
    cap_uv_mask: np.ndarray,
    mpfb_skin_path: Path,
    mpfb_eye_path: Path,
    landmarks: Dict[str, Tuple[float, float, float]],
    face_skin_hex: str = "#CFA58E",
    hair_hex: str = "#332921",
) -> Dict[str, object]:
    """Generate all crisp PBR PNG textures for 01_head_face_sunglasses and return QA stats."""
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = uv_mask.shape
    ys_idx, xs_idx = np.nonzero(uv_mask)

    px = uv_pos[ys_idx, xs_idx, 0].astype(np.float32)
    py = uv_pos[ys_idx, xs_idx, 1].astype(np.float32)
    pz = uv_pos[ys_idx, xs_idx, 2].astype(np.float32)
    ax = np.abs(px)
    nx = uv_nrm[ys_idx, xs_idx, 0].astype(np.float32)
    nz = uv_nrm[ys_idx, xs_idx, 2].astype(np.float32)
    u0 = uv_hm08[ys_idx, xs_idx, 0].astype(np.float32)
    v0 = uv_hm08[ys_idx, xs_idx, 1].astype(np.float32)

    nose_z = landmarks.get("nose_tip", (0.0, -0.161, 1.658))[2]
    eye_x = abs(landmarks.get("eye_L", (0.0315, -0.1175, 1.703))[0])
    eye_z = landmarks.get("eye_L", (0.0315, -0.1175, 1.703))[2]
    mouth_z = landmarks.get("mouth_mid", (0.0, -0.138, 1.625))[2]
    subnasale_z = landmarks.get("subnasale", (0.0, -0.155, 1.650))[2]
    brow_z = landmarks.get("brow_L", (0.027, -0.141, 1.721))[2]

    # Identify internal mucosa strictly inside front face
    is_mouth_interior = (u0 > 0.68) & (v0 < 0.185) & (py < -0.025)
    is_eye_socket_pink = (u0 < 0.22) & (v0 < 0.56) & (py < -0.04)
    is_internal_mucosa = is_mouth_interior | is_eye_socket_pink
    outer_skin_only = (~is_internal_mucosa).astype(np.float32)

    # 1. Sample MakeHuman CC0 2K diffuse texture on original hm08 UVs & calibrate to Slavic #CFA58E
    mh_tex = _load_image_topdown(mpfb_skin_path)
    base_rgb = _sample_bilinear(mh_tex, u0, v0)[:, :3].astype(np.float32)

    target_srgb = _hex_srgb(face_skin_hex)
    target_mid = np.array([target_srgb[0] * 0.80, target_srgb[1] * 0.76, target_srgb[2] * 0.71], dtype=np.float32)
    cheek_sel = (ax > 0.024) & (ax < 0.056) & (pz > 1.645) & (pz < 1.685) & (py < -0.095) & (~is_internal_mucosa)
    cur_med = np.median(base_rgb[cheek_sel], axis=0) if np.any(cheek_sel) else np.array([0.76, 0.60, 0.52], dtype=np.float32)
    ratio = np.clip(target_mid / np.maximum(cur_med, 0.12), 0.62, 1.25)
    skin_rgb = np.clip(base_rgb * ratio[None, :], 0.0, 1.0)

    # COMPLETE scrub of ANY MakeHuman baked scalp/nape brown hair strip (incl. midline rear neck tail!)
    # Across the entire rear head/nape (py > -0.015) and upper skull (pz > 1.740), replace any dark
    # brownish baked MPFB hair strip cleanly with calibrated uniform Slavic skin tone!
    nape_ref_sel = (ax > 0.022) & (ax < 0.052) & (py > 0.020) & (pz > 1.560) & (pz < 1.625) & (~is_internal_mucosa)
    nape_skin_tone = np.median(skin_rgb[nape_ref_sel], axis=0) if np.any(nape_ref_sel) else (target_mid * np.array([0.95, 0.92, 0.89], dtype=np.float32))
    rear_or_top = np.clip(_smoothstep(-0.025, 0.012, py) + _smoothstep(1.735, 1.758, pz), 0.0, 1.0) * outer_skin_only
    # Exclude protruding ear pinna from rear scrub so ear skin/creases stay rich
    ear_dist_c = np.sqrt(((py + 0.024) / 0.023) ** 2 + ((pz - 1.694) / 0.038) ** 2)
    ear_keep = _smoothstep(0.0725, 0.0775, ax) * _smoothstep(1.06, 0.78, ear_dist_c)
    scrub_zone = rear_or_top * (1.0 - ear_keep)
    # Specifically detect and eliminate BOTH the vertical midline rear-neck stripe AND upper baked hair
    mh_luma = 0.299 * skin_rgb[..., 0] + 0.587 * skin_rgb[..., 1] + 0.114 * skin_rgb[..., 2]
    nape_luma = float(0.299 * nape_skin_tone[0] + 0.587 * nape_skin_tone[1] + 0.114 * nape_skin_tone[2])
    is_darker_mpfb = np.clip((nape_luma - 0.02 - mh_luma) / 0.10, 0.0, 1.0)
    mid_nape_strip = _smoothstep(0.026, 0.010, ax) * _smoothstep(0.015, 0.035, py) * _smoothstep(1.565, 1.600, pz)
    scrub_w = np.clip(np.maximum(is_darker_mpfb, mid_nape_strip * 0.95) * scrub_zone, 0.0, 1.0)
    skin_rgb = skin_rgb * (1.0 - scrub_w[..., None]) + nape_skin_tone[None, :] * scrub_w[..., None]

    # Multi-scale 3D skin mottling, capillary warmth, and realistic facial pores
    n_macro = _fbm3(px, py, pz, 28.0, octaves=3, seed=11)
    n_med = _fbm3(px, py, pz, 96.0, octaves=3, seed=47)
    n_fine = _value_noise_3d(px, py, pz, 380.0, seed=103)
    n_pebble = _value_noise_3d(px, py, pz, 740.0, seed=163)
    n_pore = _value_noise_3d(px, py, pz, 1340.0, seed=211)
    n_follicle = _value_noise_3d(px * 1.4, py * 1.4, pz * 1.2, 2450.0, seed=277)

    front_mask = _smoothstep(-0.015, -0.088, py) * outer_skin_only
    mottle = (n_macro - 0.5) * 0.11 + (n_med - 0.5) * 0.068 + (n_fine - 0.5) * 0.036 + (n_pore - 0.5) * 0.022
    skin_rgb = skin_rgb * (1.0 + mottle[..., None] * outer_skin_only[..., None])

    # Grounded athletic Slavic tone variation: slight outdoor tan across forehead, bridge & malar bones
    sun_zone = (
        np.exp(-((pz - (brow_z + 0.024)) / 0.030) ** 2) * front_mask * _smoothstep(0.080, 0.014, ax) * 0.52
        + np.exp(-((ax - 0.044) / 0.024) ** 2 - ((pz - (eye_z - 0.030)) / 0.018) ** 2) * front_mask * 0.48
        + np.exp(-(ax / 0.020) ** 2 - ((pz - (nose_z + 0.016)) / 0.026) ** 2) * front_mask * 0.38
        + _smoothstep(0.01, 0.055, py) * np.exp(-((pz - 1.62) / 0.055) ** 2) * outer_skin_only * 0.25
    )
    sun_zone = np.clip(sun_zone, 0.0, 1.0)
    skin_rgb = skin_rgb * (1.0 - 0.16 * sun_zone[..., None]) + np.array([0.55, 0.39, 0.29], dtype=np.float32) * (0.16 * sun_zone[..., None])

    # Natural capillary warmth on nose wings, cheeks, ears
    nose_red = np.exp(-(ax / 0.020) ** 2 - ((pz - (nose_z + 0.002)) / 0.016) ** 2) * _smoothstep(-0.118, -0.148, py) * outer_skin_only
    cheek_red = np.exp(-((ax - 0.043) / 0.022) ** 2 - ((pz - (eye_z - 0.030)) / 0.018) ** 2) * _smoothstep(-0.085, -0.120, py) * outer_skin_only * 0.26
    ear_red = _smoothstep(0.072, 0.088, ax) * np.exp(-((pz - 1.694) / 0.036) ** 2) * outer_skin_only * 0.38
    red_w = np.clip((nose_red * 0.24 + cheek_red + ear_red) * (0.8 + 0.4 * n_med), 0.0, 0.45)
    cap_col = np.array([0.56, 0.28, 0.22], dtype=np.float32)
    skin_rgb = skin_rgb * (1.0 - 0.19 * red_w[..., None]) + cap_col * (0.19 * red_w[..., None])

    # Natural orbital depth behind sunglasses
    undereye_d = np.sqrt(((ax - eye_x) / 0.022) ** 2 + ((pz - (eye_z - 0.012)) / 0.009) ** 2)
    undereye = np.exp(-undereye_d ** 2) * _smoothstep(-0.102, -0.124, py) * outer_skin_only
    upper_socket = np.exp(-(((ax - (eye_x - 0.002)) / 0.025) ** 2 + ((pz - (eye_z + 0.0095)) / 0.009) ** 2)) * _smoothstep(-0.104, -0.126, py) * outer_skin_only
    orbit_dark = np.clip(undereye * 0.48 + upper_socket * 0.64, 0.0, 0.70)
    orbit_col = np.array([0.29, 0.20, 0.17], dtype=np.float32)
    skin_rgb = skin_rgb * (1.0 - 0.32 * orbit_dark[..., None]) + orbit_col * (0.32 * orbit_dark[..., None])

    # Subtle brow root shadow beneath feathered brow cards
    brow_tu = np.clip((ax - 0.0095) / 0.048, 0.0, 1.0)
    brow_zc = (
        (eye_z + 0.0145)
        + 0.0032 * np.sin(np.clip(brow_tu * 1.12, 0.0, 1.0) * math.pi * 0.80)
        - 0.0014 * (1.0 - _smoothstep(0.0, 0.24, brow_tu))
        - 0.0028 * np.power(np.maximum(0.0, brow_tu - 0.58), 1.25) * 2.0
    )
    brow_half_h = 0.0032 * (0.85 + 0.20 * _smoothstep(0.0, 0.26, brow_tu)) * (1.0 - 0.50 * _smoothstep(0.48, 1.0, brow_tu))
    brow_root_m = (
        np.exp(-((pz - brow_zc) / np.maximum(brow_half_h, 0.0015)) ** 2)
        * _smoothstep(0.009, 0.018, ax)
        * _smoothstep(0.056, 0.042, ax)
        * _smoothstep(-0.112, -0.132, py)
        * outer_skin_only
    )
    skin_rgb = skin_rgb * (1.0 - brow_root_m[..., None] * 0.12) + np.array([0.19, 0.14, 0.11], dtype=np.float32) * (brow_root_m[..., None] * 0.12)

    # Nostril cavity AO & subnasale shadow
    nostril_occ = np.exp(-((ax - 0.0098) / 0.0055) ** 2 - ((pz - (nose_z - 0.010)) / 0.0044) ** 2) * _smoothstep(-0.132, -0.152, py) * _smoothstep(-0.18, -0.82, nz) * outer_skin_only
    subnose_occ = np.exp(-(ax / 0.019) ** 2 - ((pz - (subnasale_z + 0.002)) / 0.0060) ** 2) * _smoothstep(-0.128, -0.148, py) * outer_skin_only * 0.40
    skin_rgb *= (1.0 - np.clip(nostril_occ * 0.80 + subnose_occ * 0.26, 0.0, 0.82))[..., None]

    # Subtle athletic Slavic nasolabial & sub-malar contour shadow
    nl_warp = (n_macro - 0.5) * 0.0022 + (n_med - 0.5) * 0.0008
    nl_x_curve = 0.019 + np.clip((subnasale_z - pz) / 0.042, 0.0, 1.0) * 0.020 + nl_warp
    nl_mask = np.exp(-((ax - nl_x_curve) / 0.0050) ** 2) * _smoothstep(subnasale_z + 0.005, subnasale_z - 0.004, pz) * _smoothstep(mouth_z - 0.018, mouth_z - 0.003, pz) * _smoothstep(-0.104, -0.130, py) * outer_skin_only
    skin_rgb *= (1.0 - nl_mask * 0.16)[..., None]

    hollow_ao = np.exp(-((ax - 0.046) / 0.016) ** 2 - ((pz - 1.636) / 0.018) ** 2) * _smoothstep(-0.062, -0.100, py) * outer_skin_only
    skin_rgb *= (1.0 - hollow_ao * 0.11)[..., None]

    # Realistic masculine lip vermilion (firm stoic mouth matching refs/front.jpg!)
    lip_hw = 0.0258
    lip_x_fall = _smoothstep(lip_hw + 0.0030, lip_hw - 0.0045, ax)
    lip_up_env = np.exp(-((pz - (mouth_z + 0.0028)) / 0.0028) ** 2)
    lip_lo_env = np.exp(-((pz - (mouth_z - 0.0032)) / 0.0028) ** 2)
    lip_mask = np.clip((lip_up_env * 0.88 + lip_lo_env * 0.96) * lip_x_fall * _smoothstep(-0.126, -0.138, py) * outer_skin_only, 0.0, 1.0)
    lip_col = np.array([0.48, 0.29, 0.25], dtype=np.float32) * (0.94 + 0.09 * n_fine[..., None])
    skin_rgb = skin_rgb * (1.0 - lip_mask[..., None] * 0.50) + lip_col * (lip_mask[..., None] * 0.50)
    mouth_seam = np.exp(-((pz - (mouth_z - 0.0002)) / 0.0014) ** 2) * _smoothstep(lip_hw + 0.0005, lip_hw - 0.004, ax) * _smoothstep(-0.126, -0.138, py) * outer_skin_only
    skin_rgb *= (1.0 - mouth_seam * 0.22)[..., None]

    # Ear inner concha occlusion
    ear_inner = _smoothstep(0.068, 0.082, ax) * np.exp(-((pz - 1.694) / 0.022) ** 2 - ((py + 0.024) / 0.013) ** 2) * _smoothstep(0.25, -0.35, np.abs(nx)) * outer_skin_only
    skin_rgb *= (1.0 - ear_inner * 0.36)[..., None]

    # 2. Clean-Shaven / Very Light 1-Day Slavic Beard Shadow
    cheek_prog = np.clip((-py - 0.036) / 0.090, 0.0, 1.0)
    cheek_top_z = 1.652 - 0.020 * cheek_prog + (n_macro - 0.5) * 0.006
    jaw_y_cut = -0.024 - np.clip(1.660 - pz, 0.0, 0.095) * 0.30 + (n_med - 0.5) * 0.006
    stubble_jaw = (
        _smoothstep(cheek_top_z + 0.016, cheek_top_z - 0.016, pz)
        * _smoothstep(jaw_y_cut + 0.016, jaw_y_cut - 0.018, py)
        * _smoothstep(1.568, 1.592, pz)
    )
    stubble_stache = (
        _smoothstep(subnasale_z + 0.003, subnasale_z - 0.002, pz)
        * _smoothstep(mouth_z + 0.0025, mouth_z + 0.0060, pz)
        * _smoothstep(0.042, 0.020, ax)
        * _smoothstep(-0.114, -0.132, py)
    )
    stubble_chin = (
        _smoothstep(mouth_z - 0.001, mouth_z - 0.006, pz)
        * _smoothstep(1.565, 1.588, pz)
        * _smoothstep(0.055, 0.022, ax)
        * _smoothstep(-0.075, -0.118, py)
    )
    stubble_mask = np.maximum.reduce([stubble_jaw * 0.72, stubble_stache * 0.85, stubble_chin * 0.90])
    stubble_mask = np.clip(stubble_mask * (1.0 - lip_mask * 0.92) * (1.0 - ear_keep) * outer_skin_only, 0.0, 1.0)

    shave_col = np.array([0.28, 0.22, 0.19], dtype=np.float32)
    foll_dot = _smoothstep(0.45, 0.85, n_follicle)
    shave_str = stubble_mask * (0.13 + 0.11 * foll_dot)
    skin_rgb = skin_rgb * (1.0 - shave_str[..., None]) + shave_col * (shave_str[..., None])

    # Under-chin / submental jaw occlusion shading
    under_chin_ao = _smoothstep(0.15, -0.75, nz) * _smoothstep(1.595, 1.562, pz) * _smoothstep(-0.055, -0.120, py) * 0.26 * outer_skin_only
    skin_rgb *= (1.0 - under_chin_ao)[..., None]

    # 3. Seamless High Skin-Fade Buzzcut Scalp Undercoat (3D world space -> ZERO UV seam!)
    hair_density, _cap_a = eval_buzz_fade_profile(px, py, pz, outer_skin_only)
    buzz_col, buzz_bristle, buzz_h = eval_buzz_hair_rgb(px, py, pz, hair_hex=hair_hex)

    # Granular barber fade follicle dots transitioning smoothly from bare skin -> light shadow -> dense dark buzz!
    fade_foll = _smoothstep(0.24, 0.82, 0.56 * n_follicle + 0.44 * _value_noise_3d(px, py, pz, 1950.0, seed=599))
    fade_tint = hair_density * (0.58 + 0.42 * fade_foll)
    scalp_skin_cool = skin_rgb * np.array([0.92, 0.90, 0.89], dtype=np.float32)
    skin_base_blend = skin_rgb * (1.0 - hair_density[..., None] * 0.35) + scalp_skin_cool * (hair_density[..., None] * 0.35)
    scalp_cov = np.clip(fade_tint * 0.96, 0.0, 0.96)
    skin_rgb = skin_base_blend * (1.0 - scalp_cov[..., None]) + buzz_col * (scalp_cov[..., None])

    # Save 2K head_albedo.png with edge dilation
    albedo = np.zeros((h, w, 4), dtype=np.float32)
    albedo[..., :3] = target_mid * 0.80
    albedo[..., 3] = 1.0
    albedo[ys_idx, xs_idx, :3] = np.clip(skin_rgb, 0.0, 1.0)
    albedo = _dilate_rgba(albedo, uv_mask, iterations=12)
    albedo[..., 3] = 1.0
    albedo_path = _save_rgba_png(albedo, out_dir / "head_albedo.png", colorspace="sRGB")

    # 4. 2K Head Roughness Map
    t_zone = (
        np.exp(-(ax / 0.022) ** 2 - ((pz - (nose_z + 0.020)) / 0.034) ** 2) * front_mask * 0.82
        + np.exp(-(ax / 0.048) ** 2 - ((pz - (brow_z + 0.024)) / 0.022) ** 2) * front_mask * 0.65
        + np.exp(-((ax - 0.042) / 0.020) ** 2 - ((pz - (eye_z - 0.026)) / 0.015) ** 2) * front_mask * 0.45
    )
    t_zone = np.clip(t_zone, 0.0, 1.0)
    pore_r_noise = (n_pore - 0.5) * 0.054 + (n_pebble - 0.5) * 0.036 + (n_med - 0.5) * 0.032
    bare_skin_r = np.clip(0.555 - 0.125 * t_zone - 0.075 * lip_mask + 0.065 * stubble_mask + pore_r_noise, 0.39, 0.64)
    fade_hair_r = np.clip(0.76 + 0.12 * (1.0 - buzz_bristle) + 0.03 * (n_fine - 0.5), 0.72, 0.92)
    r_val = bare_skin_r * (1.0 - hair_density) + fade_hair_r * hair_density
    r_val = np.clip(r_val, 0.39, 0.92)

    rough = np.full((h, w, 4), 0.54, dtype=np.float32)
    rough[..., 3] = 1.0
    rough[ys_idx, xs_idx, 0] = r_val
    rough[ys_idx, xs_idx, 1] = r_val
    rough[ys_idx, xs_idx, 2] = r_val
    rough = _dilate_rgba(rough, uv_mask, iterations=12)
    rough[..., 3] = 1.0
    rough_path = _save_rgba_png(rough, out_dir / "head_roughness.png", colorspace="Non-Color")

    # 5. 2K OpenGL +Y Tangent-Space Facial Pore & Micro-Wrinkle Normal Map (std ~11-14)
    neck_damp = 0.22 + 0.78 * _smoothstep(1.55, 1.64, pz)
    pore_zone = _smoothstep(0.088, 0.016, ax) * front_mask * (1.0 - lip_mask) * (1.0 - hair_density * 0.75)
    pore_h = ((n_pore - 0.5) * 0.34 + (n_pebble - 0.5) * 0.18 + (n_fine - 0.5) * 0.12) * neck_damp
    pore_pits = -np.power(np.clip(0.58 - n_pore, 0.0, 1.0), 1.62) * (0.34 + 0.44 * nose_red + 0.34 * pore_zone) * neck_damp

    fh_lines = np.zeros_like(pz)
    fh_warp = (n_macro - 0.5) * 0.0040 + (n_med - 0.5) * 0.0016
    for z_off, amp, freq_b in ((0.018, 0.25, 1.0), (0.029, 0.29, 1.15), (0.040, 0.17, 0.92)):
        z_curve = brow_z + z_off - 0.0045 * (ax / 0.056) ** 2 + fh_warp * freq_b
        breakup = np.clip(0.30 + 0.85 * n_med * (0.65 + 0.5 * n_macro), 0.12, 1.0)
        fh_lines -= amp * breakup * np.exp(-((pz - z_curve) / 0.0020) ** 2) * _smoothstep(0.058, 0.016, ax) * _smoothstep(-0.106, -0.130, py) * outer_skin_only

    nl_h = -0.46 * nl_mask
    dx_eye = ax - (eye_x + 0.021)
    dz_eye = pz - eye_z
    cf_env = np.exp(-((dx_eye - 0.007) / 0.012) ** 2 - (dz_eye / 0.013) ** 2) * _smoothstep(-0.088, -0.114, py) * outer_skin_only
    cf_angle = np.arctan2(dz_eye, np.maximum(dx_eye, 1e-4))
    cf_lines = -0.26 * cf_env * np.power(np.clip(np.cos(cf_angle * 6.0 + (n_med - 0.5) * 0.8), 0.0, 1.0), 3.4) * _smoothstep(-0.001, 0.004, dx_eye)
    lip_lines = -0.24 * lip_mask * np.power(np.clip(np.sin(px * 960.0 + n_med * 3.5), 0.0, 1.0), 3.0)

    stubble_h = stubble_mask * (foll_dot - 0.35) * 0.22
    fade_h = hair_density * (buzz_h * 0.72 + (fade_foll - 0.45) * 0.40)

    height_1d = (pore_h * 0.44 + pore_pits * 0.46 + fh_lines + nl_h + cf_lines + lip_lines + stubble_h + fade_h) * outer_skin_only
    height_img = np.zeros((h, w), dtype=np.float32)
    height_img[ys_idx, xs_idx] = height_1d
    h_dil = _dilate_rgba(np.repeat(height_img[..., None], 4, axis=-1), uv_mask, iterations=4)[..., 0]

    dh_du = np.gradient(h_dil, axis=1)
    dh_dv = -np.gradient(h_dil, axis=0)
    strength = 1.36
    tnx = -dh_du * strength
    tny = -dh_dv * strength
    tnz = np.ones_like(tnx)
    tlen = np.sqrt(tnx * tnx + tny * tny + tnz * tnz) + 1e-8
    tnx /= tlen
    tny /= tlen
    tnz /= tlen

    normal_rgba = np.zeros((h, w, 4), dtype=np.float32)
    normal_rgba[..., 0] = 0.5
    normal_rgba[..., 1] = 0.5
    normal_rgba[..., 2] = 1.0
    normal_rgba[..., 3] = 1.0
    normal_rgba[ys_idx, xs_idx, 0] = np.clip(0.5 + 0.5 * tnx[ys_idx, xs_idx], 0.0, 1.0)
    normal_rgba[ys_idx, xs_idx, 1] = np.clip(0.5 + 0.5 * tny[ys_idx, xs_idx], 0.0, 1.0)
    normal_rgba[ys_idx, xs_idx, 2] = np.clip(0.5 + 0.5 * tnz[ys_idx, xs_idx], 0.0, 1.0)
    normal_rgba = _dilate_rgba(normal_rgba, uv_mask, iterations=8)
    normal_rgba[..., 3] = 1.0
    normal_path = _save_rgba_png(normal_rgba, out_dir / "head_normal.png", colorspace="Non-Color")

    # 6. Dedicated 3D-Space Alpha-Feathered Plush Buzz-Cap PBR Maps (ZERO scalloped step!)
    cap_info = _generate_buzz_cap_textures(out_dir, cap_uv_pos, cap_uv_mask, hair_hex)

    # 7. Color-Matched Ultra-Fine Buzz Silhouette Bristle Card Texture
    tuft_path = _generate_buzz_tuft_card_texture(out_dir / "buzz_tuft_card.png", hair_hex=hair_hex)

    # 8. Matte Ballistic Nylon Sunglasses Frame Grain Maps
    frame_info = _generate_frame_grain_textures(out_dir)

    # 9. Refined Slavic Steel-Grey/Hazel Eye Texture
    eye_path = _generate_leo_eye_texture(mpfb_eye_path, out_dir / "eye_leo.png")

    # 10. Organic Feathered Dark-Brown Eyebrows & Upper Eyelashes
    eb_path = _generate_eyebrow_texture(out_dir / "eyebrow_leo.png", hair_hex=hair_hex)
    el_path = _generate_eyelash_texture(out_dir / "eyelash_leo.png")

    n_active = normal_rgba[ys_idx, xs_idx, :3] * 255.0
    r_active = rough[ys_idx, xs_idx, 0]
    return {
        "albedo": str(albedo_path),
        "normal": str(normal_path),
        "roughness": str(rough_path),
        "buzz_cap_albedo": cap_info["albedo"],
        "buzz_cap_normal": cap_info["normal"],
        "buzz_cap_roughness": cap_info["roughness"],
        "buzz_cap_normal_mean_rgb": cap_info["normal_mean_rgb"],
        "buzz_cap_normal_std_rgb": cap_info["normal_std_rgb"],
        "buzz_cap_roughness_min_max": cap_info["roughness_min_max"],
        "buzz_tuft_card": str(tuft_path),
        "frame_normal": frame_info["normal"],
        "frame_roughness": frame_info["roughness"],
        "frame_normal_mean_rgb": frame_info["normal_mean_rgb"],
        "eye": str(eye_path),
        "eyebrow": str(eb_path),
        "eyelash": str(el_path),
        "normal_mean_rgb": [round(float(n_active[:, i].mean()), 1) for i in range(3)],
        "normal_std_rgb": [round(float(n_active[:, i].std()), 2) for i in range(3)],
        "normal_b_min": round(float(n_active[:, 2].min()), 1),
        "roughness_min_max_mean": [
            round(float(r_active.min()), 4),
            round(float(r_active.max()), 4),
            round(float(r_active.mean()), 4),
        ],
        "active_uv_pixels": int(len(xs_idx)),
        "uv_fill_pct": round(100.0 * float(len(xs_idx)) / float(h * w), 1),
    }


def _generate_buzz_cap_textures(
    out_dir: Path,
    cap_uv_pos: np.ndarray,
    cap_uv_mask: np.ndarray,
    hair_hex: str,
) -> Dict[str, object]:
    """Generate 1K 3D-space RGBA plush buzzcut maps with feathered bristle alpha along perimeter (ZERO step!)."""
    h, w = cap_uv_mask.shape
    ys, xs = np.nonzero(cap_uv_mask)
    px = cap_uv_pos[ys, xs, 0].astype(np.float32)
    py = cap_uv_pos[ys, xs, 1].astype(np.float32)
    pz = cap_uv_pos[ys, xs, 2].astype(np.float32)

    ones = np.ones_like(px, dtype=np.float32)
    _hair_d, cap_alpha_env = eval_buzz_fade_profile(px, py, pz, ones)
    buzz_col, buzz_bristle, buzz_h = eval_buzz_hair_rgb(px, py, pz, hair_hex=hair_hex)

    # High-frequency individual cropped-hair bristle & root crevice detail
    n_micro_a = _value_noise_3d(px * 2.6, py * 1.6 + pz * 0.5, pz * 2.4, 1800.0, seed=811)
    n_micro_b = _value_noise_3d(px * 2.1 - 0.011, py * 2.4 + 0.007, pz * 2.0, 3100.0, seed=827)
    n_clump = _fbm3(px, py, pz, 260.0, octaves=3, seed=853)
    bristle_extra = _smoothstep(0.20, 0.80, 0.55 * n_micro_a + 0.45 * n_micro_b)

    # Crisp dark-brown/warm-tip bristle granularity so top hair looks fuzzy & plush under AgX - Punchy!
    tuft_mod = 0.72 + 0.48 * bristle_extra * (0.65 + 0.35 * n_clump)
    col = np.clip(buzz_col * tuft_mod[..., None], 0.0, 1.0)

    # Feathered bristle alpha along the perimeter fade zone (smooth barber fade -> 1.0 solid top!)
    # Modulate gently so alpha ramps monotonically without blocky patches!
    bristle_alpha_noise = 0.55 * bristle_extra + 0.45 * buzz_bristle
    alpha_val = np.clip(cap_alpha_env * (0.72 + 0.42 * bristle_alpha_noise), 0.0, 1.0)
    alpha_val = np.where(cap_alpha_env > 0.94, 1.0, alpha_val)
    # Strictly force alpha=0.0 when cap_alpha_env is negligible near lower skirt
    alpha_val = np.where(cap_alpha_env < 0.02, 0.0, alpha_val)

    # Keep RGB dilated cleanly across UV edge so bilinear filtering never bleeds black halos;
    # keep Alpha strictly 0.0 outside the cap island (including UV=(0.005,0.005) for transparent inner backing!)
    albedo_rgb = np.zeros((h, w, 4), dtype=np.float32)
    albedo_rgb[..., :3] = _hex_srgb(hair_hex) * 0.95
    albedo_rgb[..., 3] = 1.0
    albedo_rgb[ys, xs, :3] = col
    albedo_rgb = _dilate_rgba(albedo_rgb, cap_uv_mask, iterations=10)

    alpha_map = np.zeros((h, w), dtype=np.float32)
    alpha_map[ys, xs] = alpha_val
    # Force transparent corner pixel (u<0.03, v<0.03 -> bottom-left -> rows h-32:, cols :32) strictly 0.0!
    alpha_map[-32:, :32] = 0.0
    alpha_map[:16, :] = 0.0
    alpha_map[-16:, :] = 0.0
    alpha_map[:, :16] = 0.0
    alpha_map[:, -16:] = 0.0
    albedo_rgb[..., 3] = alpha_map
    alb_path = _save_rgba_png(albedo_rgb, out_dir / "buzz_cap_albedo.png", colorspace="sRGB")

    # Strictly matte natural hair roughness (0.74..0.92 >= 0.68!)
    r_val = np.clip(0.76 + 0.14 * (1.0 - bristle_extra) + 0.04 * (n_clump - 0.5), 0.74, 0.92)
    rough = np.full((h, w, 4), 0.84, dtype=np.float32)
    rough[..., 3] = 1.0
    rough[ys, xs, 0] = r_val
    rough[ys, xs, 1] = r_val
    rough[ys, xs, 2] = r_val
    rough = _dilate_rgba(rough, cap_uv_mask, iterations=10)
    rough[..., 3] = 1.0
    rgh_path = _save_rgba_png(rough, out_dir / "buzz_cap_roughness.png", colorspace="Non-Color")

    # High-relief OpenGL +Y tangent-space cropped-hair micro-strand normal map, feathered by cap_alpha_env!
    nrm_env = 0.25 + 0.75 * cap_alpha_env
    h_1d = (buzz_h * 0.62 + (bristle_extra - 0.45) * 0.80 + (n_clump - 0.5) * 0.30) * nrm_env
    h_img = np.zeros((h, w), dtype=np.float32)
    h_img[ys, xs] = h_1d
    h_dil = _dilate_rgba(np.repeat(h_img[..., None], 4, axis=-1), cap_uv_mask, iterations=4)[..., 0]
    dh_du = np.gradient(h_dil, axis=1)
    dh_dv = -np.gradient(h_dil, axis=0)
    strength = 1.30
    tnx = -dh_du * strength
    tny = -dh_dv * strength
    tnz = np.ones_like(tnx)
    tlen = np.sqrt(tnx * tnx + tny * tny + tnz * tnz) + 1e-8
    tnx /= tlen
    tny /= tlen
    tnz /= tlen

    nrm = np.zeros((h, w, 4), dtype=np.float32)
    nrm[..., 0] = 0.5
    nrm[..., 1] = 0.5
    nrm[..., 2] = 1.0
    nrm[..., 3] = 1.0
    nrm[ys, xs, 0] = np.clip(0.5 + 0.5 * tnx[ys, xs], 0.0, 1.0)
    nrm[ys, xs, 1] = np.clip(0.5 + 0.5 * tny[ys, xs], 0.0, 1.0)
    nrm[ys, xs, 2] = np.clip(0.5 + 0.5 * tnz[ys, xs], 0.0, 1.0)
    nrm = _dilate_rgba(nrm, cap_uv_mask, iterations=8)
    nrm[..., 3] = 1.0
    nrm_path = _save_rgba_png(nrm, out_dir / "buzz_cap_normal.png", colorspace="Non-Color")

    na = nrm[ys, xs, :3] * 255.0
    return {
        "albedo": str(alb_path),
        "normal": str(nrm_path),
        "roughness": str(rgh_path),
        "normal_mean_rgb": [round(float(na[:, i].mean()), 1) for i in range(3)],
        "normal_std_rgb": [round(float(na[:, i].std()), 2) for i in range(3)],
        "roughness_min_max": [round(float(r_val.min()), 4), round(float(r_val.max()), 4)],
    }


def _generate_buzz_tuft_card_texture(
    path: Path,
    hair_hex: str = "#332921",
    width: int = 1024,
    height: int = 512,
) -> Path:
    """Paint ~820 ultra-fine color-matched short-hair silhouette micro-bristles (zero blocky brown fringe!)."""
    rng = np.random.default_rng(6129)
    canvas = np.zeros((height, width, 4), dtype=np.float32)
    base_col = _hex_srgb(hair_hex)

    # Exact tonal match to buzz_cap_albedo (fine wispy individual strands, tapered to sub-pixel tips!)
    for _ in range(820):
        u0 = float(rng.beta(2.1, 2.1)) * 0.86 + 0.07
        edge_fade = min(1.0, min(u0 - 0.05, 0.95 - u0) / 0.16)
        v0 = rng.uniform(0.02, 0.28)

        ang = math.pi * 0.5 + (u0 - 0.5) * 0.28 + rng.uniform(-0.36, 0.36)
        length = rng.uniform(0.28, 0.68) * (0.62 + 0.48 * edge_fade)
        curv = rng.uniform(-0.16, 0.16)
        thick_root = rng.uniform(1.1, 2.3)

        pick = rng.random()
        if pick < 0.22:
            col = base_col * np.array([1.28, 1.20, 1.12], dtype=np.float32) * rng.uniform(0.86, 1.10)
        elif pick < 0.56:
            col = base_col * np.array([0.85, 0.82, 0.78], dtype=np.float32) * rng.uniform(0.82, 1.12)
        else:
            col = base_col * np.array([0.52, 0.49, 0.46], dtype=np.float32) * rng.uniform(0.85, 1.14)
        col = np.clip(col, 0.0, 1.0)

        # Restrained wispy alpha so tufts add fuzzy micro-texture without casting hard dark card stripes!
        h_alpha = rng.uniform(0.42, 0.76) * (0.38 + 0.62 * edge_fade)
        ts = np.linspace(0.0, 1.0, 7, dtype=np.float32)
        us = np.clip(u0 + math.cos(ang) * length * ts * 0.24 + curv * (ts * ts) * 0.035, 0.015, 0.985)
        vs = np.clip(v0 + math.sin(ang) * length * ts, 0.015, 0.955)
        pxs = us * (width - 1)
        pys = (1.0 - vs) * (height - 1)
        radii = thick_root * (1.0 - 0.88 * (ts ** 1.12)) * (0.48 + 0.52 * np.minimum(1.0, ts * 4.5))
        alphas = h_alpha * (1.0 - 0.76 * (ts ** 1.35)) * (0.32 + 0.68 * np.minimum(1.0, ts * 4.0))
        _draw_smooth_stroke(canvas, pxs, pys, radii, col, alphas)

    canvas[:6, :, 3] = 0.0
    canvas[-6:, :, 3] = 0.0
    canvas[:, :6, 3] = 0.0
    canvas[:, -6:, 3] = 0.0
    return _save_rgba_png(canvas, path, colorspace="sRGB")


def _generate_frame_grain_textures(out_dir: Path, size: int = 1024) -> Dict[str, object]:
    """Generate seamless matte ballistic nylon micro-bead normal (OpenGL +Y) & roughness [0.42..0.52] maps."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    th = xx * (2.0 * math.pi)
    ph = yy * (2.0 * math.pi)
    tx = np.cos(th)
    ty = np.sin(th)
    tz = np.cos(ph) + 0.5 * np.sin(ph)

    n_bead = _value_noise_3d(tx, ty, tz, 42.0, seed=911)
    n_micro = _value_noise_3d(tx + 1.7, ty - 0.9, tz + 0.4, 96.0, seed=941)
    n_mottle = _fbm3(tx, ty, tz, 8.0, octaves=3, seed=977)

    r_val = np.clip(0.468 + (n_mottle - 0.5) * 0.068 + (n_bead - 0.5) * 0.032, 0.42, 0.52)
    rough = np.ones((size, size, 4), dtype=np.float32)
    rough[..., 0] = r_val
    rough[..., 1] = r_val
    rough[..., 2] = r_val
    rgh_path = _save_rgba_png(rough, out_dir / "frame_roughness.png", colorspace="Non-Color")

    h_img = (n_bead - 0.5) * 0.55 + (n_micro - 0.5) * 0.45
    dh_du = np.gradient(h_img, axis=1)
    dh_dv = -np.gradient(h_img, axis=0)
    strength = 0.55
    tnx = -dh_du * strength
    tny = -dh_dv * strength
    tnz = np.ones_like(tnx)
    tlen = np.sqrt(tnx * tnx + tny * tny + tnz * tnz) + 1e-8
    tnx /= tlen
    tny /= tlen
    tnz /= tlen

    nrm = np.ones((size, size, 4), dtype=np.float32)
    nrm[..., 0] = np.clip(0.5 + 0.5 * tnx, 0.0, 1.0)
    nrm[..., 1] = np.clip(0.5 + 0.5 * tny, 0.0, 1.0)
    nrm[..., 2] = np.clip(0.5 + 0.5 * tnz, 0.0, 1.0)
    nrm_path = _save_rgba_png(nrm, out_dir / "frame_normal.png", colorspace="Non-Color")

    na = nrm[..., :3] * 255.0
    return {
        "normal": str(nrm_path),
        "roughness": str(rgh_path),
        "normal_mean_rgb": [round(float(na[..., i].mean()), 1) for i in range(3)],
    }


def _generate_leo_eye_texture(mpfb_eye_path: Path, out_path: Path) -> Path:
    """Refine MPFB grey_eye.png into realistic cool Slavic steel-grey-hazel iris + warm sclera + lid AO."""
    eye_src = _load_image_topdown(mpfb_eye_path)
    eye_rgb = eye_src[..., :3].copy()
    eye_a = eye_src[..., 3].copy()
    eh, ew, _ = eye_rgb.shape
    ey, ex = np.mgrid[0:eh, 0:ew].astype(np.float32)
    eu = ex / (ew - 1)
    ev = 1.0 - ey / (eh - 1)
    d1 = np.sqrt((eu - 0.29) ** 2 + (ev - 0.30) ** 2)
    d2 = np.sqrt((eu - 0.70) ** 2 + (ev - 0.70) ** 2)
    d_eye = np.minimum(d1, d2)

    iris_w = _smoothstep(0.038, 0.052, d_eye) * _smoothstep(0.122, 0.104, d_eye)
    limbal = np.exp(-((d_eye - 0.112) / 0.011) ** 2)
    sclera_w = _smoothstep(0.120, 0.145, d_eye) * _smoothstep(0.295, 0.235, d_eye)

    eye_rgb = eye_rgb * (1.0 - sclera_w[..., None] * np.array([0.04, 0.05, 0.06], dtype=np.float32))
    eye_rgb = eye_rgb * (1.0 - iris_w[..., None] * np.array([0.16, 0.12, 0.10], dtype=np.float32))
    eye_rgb = eye_rgb * (1.0 - limbal[..., None] * 0.48)
    top_ao1 = np.clip((ev - 0.335) / 0.12, 0.0, 1.0) * _smoothstep(0.28, 0.10, d1)
    top_ao2 = np.clip((ev - 0.735) / 0.12, 0.0, 1.0) * _smoothstep(0.28, 0.10, d2)
    eye_rgb *= (1.0 - np.maximum(top_ao1, top_ao2)[..., None] * 0.32)
    return _save_rgba_png(np.dstack([np.clip(eye_rgb, 0.0, 1.0), eye_a]), out_path, colorspace="sRGB")


def _generate_eyebrow_texture(path: Path, hair_hex: str = "#332921", width: int = 1024, height: int = 512) -> Path:
    """Paint ~880 organic tapered dark-brown Slavic masculine eyebrow hairs (pure transparent background)."""
    rng = np.random.default_rng(5117)
    canvas = np.zeros((height, width, 4), dtype=np.float32)
    base_col = _hex_srgb(hair_hex)

    for _ in range(880):
        u0 = float(rng.beta(1.75, 2.15)) * 0.90 + 0.02
        if u0 > 0.72 and rng.random() > (1.0 - (u0 - 0.72) / 0.24) * 0.88:
            continue
        if u0 < 0.11 and rng.random() > (u0 / 0.11) * 0.78 + 0.22:
            continue

        arch_v = (
            0.46
            + 0.082 * math.sin(min(1.0, u0 / 0.94) * math.pi * 0.88)
            - 0.026 * (1.0 - min(1.0, u0 / 0.20))
            - 0.105 * max(0.0, u0 - 0.60) ** 1.25 * 1.85
        )
        in_env = 0.76 + 0.32 * min(1.0, u0 / 0.22)
        out_env = max(0.24, 1.0 - 0.76 * (max(0.0, u0 - 0.38) / 0.58) ** 1.15)
        half_b = 0.275 * in_env * out_env

        is_stray = rng.random() < 0.08
        spread_sigma = half_b * (0.64 if is_stray else 0.41)
        v0 = arch_v + float(np.clip(rng.normal(0.0, spread_sigma), -half_b * (1.22 if is_stray else 0.98), half_b * (1.22 if is_stray else 0.98)))

        t_inner = max(0.0, min(1.0, (0.26 - u0) / 0.24))
        t_outer = max(0.0, min(1.0, (u0 - 0.50) / 0.42))
        rel_v = (v0 - arch_v) / max(half_b, 0.04)
        ang_inner = rng.uniform(0.84, 1.26)
        ang_mid = -0.30 * rel_v + rng.uniform(0.04, 0.26)
        ang_out = -0.22 * rel_v - rng.uniform(0.18, 0.42)
        ang = t_inner * ang_inner + (1.0 - t_inner) * ((1.0 - t_outer) * ang_mid + t_outer * ang_out)
        ang += rng.uniform(-0.10, 0.10)

        length = rng.uniform(0.072, 0.132) * (0.82 + 0.26 * (1.0 - u0 * 0.58))
        curv = rng.uniform(-0.22, 0.12)
        thick_root = rng.uniform(1.25, 2.45) * (0.80 if is_stray else 1.0)

        if rng.random() < 0.30:
            col = base_col * np.array([1.15, 1.05, 0.96], dtype=np.float32) * rng.uniform(0.86, 1.18)
        else:
            col = base_col * np.array([0.64, 0.60, 0.56], dtype=np.float32) * rng.uniform(0.86, 1.32)
        col = np.clip(col, 0.0, 1.0)

        h_alpha = rng.uniform(0.76, 0.95) * (0.76 + 0.24 * min(1.0, u0 / 0.14))
        if is_stray:
            h_alpha *= rng.uniform(0.58, 0.80)

        ts = np.linspace(0.0, 1.0, 8, dtype=np.float32)
        us = np.clip(u0 + math.cos(ang) * length * ts, 0.014, 0.972)
        vs = np.clip(v0 + math.sin(ang) * length * ts * 1.44 + curv * (ts * ts) * 0.048, 0.03, 0.97)
        pxs = us * (width - 1)
        pys = (1.0 - vs) * (height - 1)
        radii = thick_root * (1.0 - 0.82 * (ts ** 1.22)) * (0.52 + 0.48 * np.minimum(1.0, ts * 5.0))
        alphas = h_alpha * (1.0 - 0.58 * (ts ** 1.45)) * (0.45 + 0.55 * np.minimum(1.0, ts * 5.5))
        _draw_smooth_stroke(canvas, pxs, pys, radii, col, alphas)

    canvas[:4, :, 3] = 0.0
    canvas[-4:, :, 3] = 0.0
    canvas[:, :4, 3] = 0.0
    canvas[:, -4:, 3] = 0.0
    return _save_rgba_png(canvas, path, colorspace="sRGB")


def _generate_eyelash_texture(path: Path, width: int = 1024, height: int = 256) -> Path:
    """Paint subtle natural short masculine upper lash-line hairs."""
    rng = np.random.default_rng(7919)
    canvas = np.zeros((height, width, 4), dtype=np.float32)
    u_arr = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    v_arr = np.linspace(1.0, 0.0, height, dtype=np.float32)[:, None]
    root_env = np.exp(-((v_arr - 0.13) / 0.075) ** 2) * _smoothstep(0.04, 0.16, u_arr) * _smoothstep(0.96, 0.84, u_arr)
    canvas[..., 0] = 0.065
    canvas[..., 1] = 0.050
    canvas[..., 2] = 0.040
    canvas[..., 3] = np.clip(root_env * 0.68, 0.0, 1.0)

    for _ in range(72):
        u0 = rng.uniform(0.07, 0.93)
        v0 = rng.uniform(0.07, 0.14)
        ang = 1.50 - 0.34 * (u0 - 0.35) + rng.uniform(-0.14, 0.14)
        length = rng.uniform(0.28, 0.56) * (0.72 + 0.34 * u0)
        curv = rng.uniform(0.04, 0.12)
        thick_root = rng.uniform(1.8, 3.0)
        col = np.array([0.062, 0.048, 0.038], dtype=np.float32) * rng.uniform(0.78, 1.22)

        ts = np.linspace(0.0, 1.0, 6, dtype=np.float32)
        us = np.clip(u0 + math.cos(ang) * length * ts * 0.28, 0.015, 0.985)
        vs = np.clip(v0 + math.sin(ang) * length * ts - curv * (ts * ts) * 0.10, 0.03, 0.97)
        pxs = us * (width - 1)
        pys = (1.0 - vs) * (height - 1)
        radii = thick_root * (1.0 - 0.86 * (ts ** 1.15))
        alphas = 0.85 * (1.0 - 0.40 * (ts ** 1.5))
        _draw_smooth_stroke(canvas, pxs, pys, radii, col, alphas)

    canvas[:4, :, 3] = 0.0
    canvas[-4:, :, 3] = 0.0
    canvas[:, :4, 3] = 0.0
    canvas[:, -4:, 3] = 0.0
    return _save_rgba_png(canvas, path, colorspace="sRGB")
