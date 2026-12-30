"""Vectorized NumPy 2K PBR skin, beard stubble, nape hair, normal, roughness & hair-card texture generator.

Runs inside Blender 5.3.1's bundled Python 3.13 (NumPy 2.3.4 available, zero PIL dependency).
Paints strictly in 3D world coordinates rasterized onto the exact head/neck UV layout —
zero 2D photo projection onto curved 3D geometry, zero UV seam breaks across neck/head!
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Tuple

import bpy
import numpy as np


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
    """Load an image via Blender as float32 RGBA (H, W, 4) raw values, row 0 = TOP (v=1)."""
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
    c00 = tex[y0, x0]
    c10 = tex[y0, x1]
    c01 = tex[y1, x0]
    c11 = tex[y1, x1]
    return (c00 * (1.0 - wx) + c10 * wx) * (1.0 - wy) + (c01 * (1.0 - wx) + c11 * wx) * wy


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
    """Rasterize a smooth continuous tapered polyline using exact capsule segment SDF (zero beads/dots!)."""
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

    # Minimum soft alpha over polyline segments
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


def generate_all_head_textures(
    out_dir: Path,
    uv_pos: np.ndarray,
    uv_nrm: np.ndarray,
    uv_hm08: np.ndarray,
    uv_mask: np.ndarray,
    mpfb_skin_path: Path,
    mpfb_eye_path: Path,
    landmarks: Dict[str, Tuple[float, float, float]],
    face_skin_hex: str = "#DFB5A0",
) -> Dict[str, object]:
    """Generate all 6 crisp PBR PNG textures for 01_head_face_neck and return stats."""
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = uv_mask.shape
    ys_idx, xs_idx = np.nonzero(uv_mask)

    px = uv_pos[ys_idx, xs_idx, 0].astype(np.float32)
    py = uv_pos[ys_idx, xs_idx, 1].astype(np.float32)
    pz = uv_pos[ys_idx, xs_idx, 2].astype(np.float32)
    ax = np.abs(px)
    nx = uv_nrm[ys_idx, xs_idx, 0].astype(np.float32)
    ny = uv_nrm[ys_idx, xs_idx, 1].astype(np.float32)
    nz = uv_nrm[ys_idx, xs_idx, 2].astype(np.float32)
    u0 = uv_hm08[ys_idx, xs_idx, 0].astype(np.float32)
    v0 = uv_hm08[ys_idx, xs_idx, 1].astype(np.float32)

    nose_y, nose_z = landmarks.get("nose_tip", (0.0, -0.159, 1.689))[1:]
    eye_x = abs(landmarks.get("eye_L", (0.03225, -0.117, 1.734))[0])
    eye_y, eye_z = landmarks.get("eye_L", (0.03225, -0.117, 1.734))[1:]
    mouth_z = landmarks.get("mouth_mid", (0.0, -0.136, 1.648))[2]
    chin_z = landmarks.get("chin_front", (0.0, -0.138, 1.624))[2]
    subnasale_z = landmarks.get("subnasale", (0.0, -0.143, 1.669))[2]
    brow_z = landmarks.get("brow_L", (0.030, -0.139, 1.752))[2]

    # Identify inner mouth bag / inner socket islands STRICTLY inside front face (never hit back scalp seam!)
    is_mouth_interior = (u0 > 0.68) & (v0 < 0.185) & (py < -0.025)
    is_eye_socket_pink = (u0 < 0.22) & (v0 < 0.56) & (py < -0.04)
    is_internal_mucosa = is_mouth_interior | is_eye_socket_pink
    outer_skin_only = (~is_internal_mucosa).astype(np.float32)

    # 1. Sample MakeHuman CC0 2K diffuse texture on original hm08 UVs
    mh_tex = _load_image_topdown(mpfb_skin_path)
    base_rgb = _sample_bilinear(mh_tex, u0, v0)[:, :3].astype(np.float32)

    # Deep sun-weathered olive-tan veteran skin calibration (matches refs/front.jpg — zero pale peach CG!)
    target_srgb = _hex_srgb(face_skin_hex)
    target_mid = np.array([target_srgb[0] * 0.73, target_srgb[1] * 0.68, target_srgb[2] * 0.56], dtype=np.float32)
    cheek_sel = (ax > 0.025) & (ax < 0.058) & (pz > 1.685) & (pz < 1.720) & (py < -0.09) & (~is_internal_mucosa)
    cur_med = np.median(base_rgb[cheek_sel], axis=0) if np.any(cheek_sel) else np.array([0.74, 0.58, 0.49], dtype=np.float32)
    ratio = np.clip(target_mid / np.maximum(cur_med, 0.12), 0.56, 1.22)
    skin_rgb = np.clip(base_rgb * ratio[None, :], 0.0, 1.0)

    # Clean out MakeHuman's existing reddish-brown buzz scalp paint slightly over forehead/temples/nape
    mh_scalp_region = (u0 > 0.64) & (v0 > 0.18) & ((py > -0.045) | (pz > 1.780))
    mh_clean = _smoothstep(0.05, 0.25, np.where(mh_scalp_region, 1.0, 0.0).astype(np.float32))
    skin_mid_fill = target_mid * np.array([0.94, 0.91, 0.87], dtype=np.float32)
    mh_hair_luma = 0.299 * skin_rgb[..., 0] + 0.587 * skin_rgb[..., 1] + 0.114 * skin_rgb[..., 2]
    is_mh_brown_hair = np.clip((0.52 - mh_hair_luma) / 0.18, 0.0, 1.0) * mh_clean * outer_skin_only
    skin_rgb = skin_rgb * (1.0 - is_mh_brown_hair[..., None] * 0.72) + skin_mid_fill * (is_mh_brown_hair[..., None] * 0.72)

    # Multi-scale 3D skin weathering / age mottling / pores + directional 5-7 day beard fiber noises
    n_macro = _fbm3(px, py, pz, 28.0, octaves=3, seed=11)
    n_med = _fbm3(px, py, pz, 92.0, octaves=3, seed=47)
    n_fine = _value_noise_3d(px, py, pz, 360.0, seed=103)
    n_pebble = _value_noise_3d(px, py, pz, 680.0, seed=163)
    n_pore = _value_noise_3d(px, py, pz, 1280.0, seed=211)
    n_follicle = _value_noise_3d(px * 1.4, py * 1.4, pz * 1.15, 2400.0, seed=277)

    # Flow-aligned stretched noise for coarse 5-7 day directional beard hair strands (NOT round sand dots!)
    flow_z = pz * 0.42 + py * 0.10
    n_beard_a = _value_noise_3d(px * 1.95, py * 1.75, flow_z, 1950.0, seed=317)
    n_beard_b = _value_noise_3d(px * 1.35 + 0.017, py * 1.35 - 0.011, pz * 0.56, 2650.0, seed=353)
    n_beard_coarse = _value_noise_3d(px * 2.1, py * 2.1, pz * 0.48, 1450.0, seed=389)

    front_mask = _smoothstep(-0.012, -0.082, py) * outer_skin_only
    mottle = (n_macro - 0.5) * 0.145 + (n_med - 0.5) * 0.088 + (n_fine - 0.5) * 0.044 + (n_pore - 0.5) * 0.028
    skin_rgb = skin_rgb * (1.0 + mottle[..., None] * outer_skin_only[..., None])

    # Subtle weathered olive-amber sun mottling across forehead/brow/cheekbones/nose/nape
    sun_zone = (
        np.exp(-((pz - (brow_z + 0.026)) / 0.032) ** 2) * front_mask * _smoothstep(0.084, 0.016, ax) * 0.65
        + np.exp(-((ax - 0.046) / 0.025) ** 2 - ((pz - (eye_z - 0.030)) / 0.017) ** 2) * front_mask * 0.60
        + np.exp(-(ax / 0.022) ** 2 - ((pz - (nose_z + 0.014)) / 0.028) ** 2) * front_mask * 0.45
        + _smoothstep(0.02, 0.06, py) * np.exp(-((pz - 1.59) / 0.048) ** 2) * outer_skin_only * 0.42
    )
    sun_zone = np.clip(sun_zone, 0.0, 1.0)
    skin_rgb = skin_rgb * (1.0 - 0.30 * sun_zone[..., None]) + np.array([0.46, 0.31, 0.20], dtype=np.float32) * (0.30 * sun_zone[..., None])

    # Subtle olive-bronze age blotches / sun-spot grit on forehead & cheekbones
    grit_spot = _smoothstep(0.68, 0.88, _fbm3(px, py, pz, 165.0, octaves=2, seed=71)) * front_mask * (0.35 + 0.65 * sun_zone)
    skin_rgb *= (1.0 - grit_spot * 0.09)[..., None]

    # Restrained capillary warmth on nose wings, upper cheeks, ears (weathered veteran tone)
    nose_red = np.exp(-(ax / 0.022) ** 2 - ((pz - (nose_z + 0.002)) / 0.018) ** 2) * _smoothstep(-0.115, -0.145, py) * outer_skin_only
    cheek_red = np.exp(-((ax - 0.044) / 0.022) ** 2 - ((pz - (eye_z - 0.028)) / 0.018) ** 2) * _smoothstep(-0.08, -0.118, py) * outer_skin_only * 0.34
    ear_red = _smoothstep(0.072, 0.086, ax) * np.exp(-((pz - 1.714) / 0.034) ** 2) * outer_skin_only * 0.42
    red_w = np.clip((nose_red * 0.28 + cheek_red + ear_red) * (0.8 + 0.4 * n_med), 0.0, 0.52)
    cap_col = np.array([0.50, 0.23, 0.17], dtype=np.float32)
    skin_rgb = skin_rgb * (1.0 - 0.24 * red_w[..., None]) + cap_col * (0.24 * red_w[..., None])

    # Deeper orbital brow shadow & weathered under-eye veteran fatigue shading
    undereye_d = np.sqrt(((ax - eye_x) / 0.023) ** 2 + ((pz - (eye_z - 0.0125)) / 0.0095) ** 2)
    undereye = np.exp(-undereye_d ** 2) * _smoothstep(-0.098, -0.120, py) * outer_skin_only
    upper_socket = np.exp(-(((ax - (eye_x - 0.002)) / 0.027) ** 2 + ((pz - (eye_z + 0.010)) / 0.0095) ** 2)) * _smoothstep(-0.102, -0.124, py) * outer_skin_only
    inner_canthus_occ = np.exp(-((ax - (eye_x - 0.018)) / 0.009) ** 2 - ((pz - (eye_z + 0.002)) / 0.009) ** 2) * _smoothstep(-0.108, -0.126, py) * outer_skin_only
    orbit_dark = np.clip(undereye * 0.72 + upper_socket * 0.88 + inner_canthus_occ * 0.55, 0.0, 0.90)
    orbit_col = np.array([0.21, 0.14, 0.12], dtype=np.float32)
    skin_rgb = skin_rgb * (1.0 - 0.46 * orbit_dark[..., None]) + orbit_col * (0.46 * orbit_dark[..., None])

    # Very subtle organic brow follicle shadow aligned to lowered furrowed brow curve (lets skin micro-gaps shine!)
    brow_tu = np.clip((ax - 0.0095) / 0.0495, 0.0, 1.0)
    brow_zc = (
        (eye_z + 0.0120)
        + 0.0032 * np.sin(np.clip(brow_tu * 1.12, 0.0, 1.0) * math.pi * 0.80)
        - 0.0018 * (1.0 - _smoothstep(0.0, 0.24, brow_tu))
        - 0.0032 * np.power(np.maximum(0.0, brow_tu - 0.56), 1.25) * 2.2
    )
    brow_half_h = 0.0034 * (0.84 + 0.22 * _smoothstep(0.0, 0.26, brow_tu)) * (1.0 - 0.52 * _smoothstep(0.46, 1.0, brow_tu))
    brow_root_m = (
        np.exp(-((pz - brow_zc) / np.maximum(brow_half_h, 0.0016)) ** 2)
        * _smoothstep(0.009, 0.018, ax)
        * _smoothstep(0.056, 0.042, ax)
        * _smoothstep(-0.108, -0.128, py)
        * outer_skin_only
    )
    brow_root_col = np.array([0.16, 0.12, 0.095], dtype=np.float32)
    skin_rgb = skin_rgb * (1.0 - brow_root_m[..., None] * 0.12) + brow_root_col * (brow_root_m[..., None] * 0.12)

    # Nostril cavity darkening & subnasale shadow
    nostril_occ = np.exp(-((ax - 0.0102) / 0.0058) ** 2 - ((pz - (nose_z - 0.012)) / 0.0046) ** 2) * _smoothstep(-0.128, -0.148, py) * _smoothstep(-0.2, -0.85, nz) * outer_skin_only
    subnose_occ = np.exp(-(ax / 0.021) ** 2 - ((pz - (subnasale_z + 0.003)) / 0.0065) ** 2) * _smoothstep(-0.124, -0.145, py) * outer_skin_only * 0.48
    skin_rgb *= (1.0 - np.clip(nostril_occ * 0.82 + subnose_occ * 0.32, 0.0, 0.84))[..., None]

    # Deeper weathered nasolabial crease curving organically from nostril wings past mouth corners
    nl_warp = (n_macro - 0.5) * 0.0028 + (n_med - 0.5) * 0.0010
    nl_x_curve = 0.020 + np.clip((subnasale_z - pz) / 0.044, 0.0, 1.0) * 0.022 + nl_warp
    nl_mask = np.exp(-((ax - nl_x_curve) / 0.0048) ** 2) * _smoothstep(subnasale_z + 0.007, subnasale_z - 0.004, pz) * _smoothstep(mouth_z - 0.024, mouth_z - 0.005, pz) * _smoothstep(-0.098, -0.126, py) * outer_skin_only
    skin_rgb *= (1.0 - nl_mask * 0.34)[..., None]

    # Subtle sub-malar hollow cheek contour shadow (reinforces sculpted veteran cheekbones!)
    hollow_ao = np.exp(-((ax - 0.047) / 0.016) ** 2 - ((pz - 1.665) / 0.018) ** 2) * _smoothstep(-0.060, -0.098, py) * outer_skin_only
    skin_rgb *= (1.0 - hollow_ao * 0.16)[..., None]

    # Clean weathered masculine lip vermilion tightened cleanly onto lip ridge (ZERO wide bare under-lip strip!)
    lip_hw = 0.0250
    lip_x_fall = _smoothstep(lip_hw + 0.0028, lip_hw - 0.0045, ax)
    lip_up_env = np.exp(-((pz - (mouth_z + 0.0026)) / 0.0026) ** 2)
    lip_lo_env = np.exp(-((pz - (mouth_z - 0.0026)) / 0.0024) ** 2)
    lip_mask = np.clip((lip_up_env * 0.85 + lip_lo_env * 0.94) * lip_x_fall * _smoothstep(-0.119, -0.130, py) * outer_skin_only, 0.0, 1.0)
    lip_col = np.array([0.41, 0.24, 0.20], dtype=np.float32) * (0.93 + 0.10 * n_fine[..., None])
    skin_rgb = skin_rgb * (1.0 - lip_mask[..., None] * 0.56) + lip_col * (lip_mask[..., None] * 0.56)
    mouth_seam = np.exp(-((pz - (mouth_z + 0.0002)) / 0.0014) ** 2) * _smoothstep(lip_hw + 0.0005, lip_hw - 0.004, ax) * _smoothstep(-0.119, -0.130, py) * outer_skin_only
    skin_rgb *= (1.0 - mouth_seam * 0.24)[..., None]

    # Ear inner concha AO + soft organic glabella frown shadow (NO sharp painted marker lines!)
    ear_inner = _smoothstep(0.068, 0.080, ax) * np.exp(-((pz - 1.712) / 0.020) ** 2 - ((py + 0.017) / 0.011) ** 2) * _smoothstep(0.25, -0.35, np.abs(nx)) * outer_skin_only
    skin_rgb *= (1.0 - ear_inner * 0.40)[..., None]
    glab_warp = (n_med - 0.5) * 0.0024
    glab_11 = np.exp(-((ax - (0.0072 + glab_warp)) / 0.0044) ** 2 - ((pz - (eye_z + 0.017)) / 0.011) ** 2) * _smoothstep(-0.118, -0.133, py) * (0.65 + 0.45 * n_macro) * outer_skin_only
    glab_soft = np.exp(-(ax / 0.013) ** 2 - ((pz - (eye_z + 0.016)) / 0.012) ** 2) * _smoothstep(-0.118, -0.133, py) * outer_skin_only
    skin_rgb *= (1.0 - np.clip(glab_11 * 0.14 + glab_soft * 0.11, 0.0, 0.24))[..., None]

    # 2. Smooth Continuous Military Hairline Hugging Ear Tightly (NO bright bald halo behind ear!)
    head_cy = -0.025
    rel_y = py - head_cy
    theta = np.arctan2(ax, -rel_y)
    k_th = np.array([0.00, 0.42, 0.85, 1.25, 1.56, 1.88, 2.28, 3.1416], dtype=np.float32)
    k_hz = np.array([1.790, 1.798, 1.768, 1.720, 1.722, 1.676, 1.644, 1.630], dtype=np.float32)
    z_hairline = np.interp(theta, k_th, k_hz).astype(np.float32)

    fade_width = 0.012 + 0.026 * _smoothstep(1.92, 2.95, theta)
    hair_mask = _smoothstep(z_hairline - fade_width * 0.45, z_hairline + fade_width * 0.72, pz)

    # Crisp veteran sideburn tab in front of ear tragus bridging seamlessly into cheek beard
    sb_y = np.exp(-((py + 0.041) / 0.0095) ** 2)
    sb_z = _smoothstep(1.680, 1.702, pz) * _smoothstep(1.750, 1.724, pz)
    sb_x = _smoothstep(0.056, 0.068, ax)
    sideburn = sb_y * sb_z * sb_x * 0.96
    hair_mask = np.maximum(hair_mask, sideburn)

    # Tight ear pinna exclusion strictly on protruding cartilage (eliminates both bleed AND rear bald halo!)
    ear_dist = np.sqrt(((py + 0.0175) / 0.0175) ** 2 + ((pz - 1.714) / 0.0295) ** 2)
    ear_exclude = _smoothstep(0.0725, 0.0785, ax) * _smoothstep(1.03, 0.78, ear_dist)
    hair_mask = np.clip(hair_mask * (1.0 - ear_exclude) * outer_skin_only, 0.0, 1.0)

    h_edge_n = (_value_noise_3d(px, py, pz, 280.0, seed=409) - 0.5) * 0.22 + (_value_noise_3d(px, py, pz, 820.0, seed=433) - 0.5) * 0.14
    hair_density = np.clip(hair_mask + h_edge_n * np.clip(4.0 * hair_mask * (1.0 - hair_mask), 0.0, 1.0), 0.0, 1.0)
    nape_fade = np.where(theta > 2.0, _smoothstep(1.624, 1.688, pz), 1.0)
    hair_density = hair_density * (0.32 + 0.68 * nape_fade)

    buzz_fine = 0.58 * _value_noise_3d(px * 1.4, py * 1.4, pz * 0.85, 2250.0, seed=503) + 0.42 * _value_noise_3d(px, py, pz * 1.3, 3300.0, seed=521)
    buzz_strand = _smoothstep(0.28, 0.74, buzz_fine)
    salt_hair = _smoothstep(0.88, 0.96, _value_noise_3d(px, py, pz, 2100.0, seed=547))
    hair_dark_col = np.array([0.056, 0.042, 0.035], dtype=np.float32)
    hair_grey_col = np.array([0.46, 0.44, 0.41], dtype=np.float32)
    hair_col = hair_dark_col * (1.0 - salt_hair[..., None] * 0.58) + hair_grey_col * (salt_hair[..., None] * 0.58)
    scalp_cov = hair_density * (0.76 + 0.24 * buzz_strand)
    skin_rgb = skin_rgb * (1.0 - scalp_cov[..., None] * 0.94) + hair_col * (scalp_cov[..., None] * 0.94)

    # 3. Natural Unshaven 5-7 Day Salt-and-Pepper Beard + Full Connected Mustache + Soul Patch (ZERO razor sharpie line!)
    cheek_prog = np.clip((-py - 0.030) / 0.088, 0.0, 1.0)
    cheek_warp = (n_macro - 0.5) * 0.0085 + (n_med - 0.5) * 0.0055
    # Curves softly from sideburn across mid-cheek down to corner of mustache (follows cheekbone plane organically!)
    cheek_top_z = 1.694 - 0.025 * (cheek_prog ** 0.92) + 0.006 * np.sin(cheek_prog * math.pi) + cheek_warp
    # Wide rugged feathered taper (~24mm organic transition) so whiskers thin naturally into bare cheek skin!
    beard_cheek = _smoothstep(cheek_top_z + 0.014, cheek_top_z - 0.014, pz) * _smoothstep(-0.014, -0.040, py)
    # Soft curved gonial jaw rear edge (eliminates sharp diagonal corner behind jaw!)
    jaw_line_y = -0.016 - np.clip(1.692 - pz, 0.0, 0.095) * 0.30 + (n_med - 0.5) * 0.006
    beard_cheek = beard_cheek * _smoothstep(jaw_line_y + 0.014, jaw_line_y - 0.018, py)

    # Full dense mustache reaching cleanly close beneath nose & sweeping down around mouth corners
    mustache = (
        _smoothstep(subnasale_z + 0.0055, subnasale_z - 0.0010, pz)
        * _smoothstep(mouth_z + 0.0022, mouth_z + 0.0058, pz)
        * _smoothstep(0.046, 0.024, ax)
        * _smoothstep(-0.105, -0.123, py)
    )
    mustache *= (1.0 - 0.14 * np.exp(-(ax / 0.0042) ** 2) * _smoothstep(subnasale_z - 0.004, subnasale_z + 0.003, pz))
    # Thick organic horseshoe wings hugging outer mouth corners straight into chin beard
    mouth_wing = np.exp(-((ax - 0.0290) / 0.0155) ** 2 - ((pz - (mouth_z - 0.0008)) / 0.0195) ** 2) * _smoothstep(-0.100, -0.122, py)

    # Clean tapered jawline/upper-throat fade (zero hard ruler cut under chin!)
    neck_cut_z = 1.606 + 0.020 * _smoothstep(0.014, 0.056, ax) + (n_med - 0.5) * 0.005
    throat_keep = _smoothstep(neck_cut_z - 0.011, neck_cut_z + 0.015, pz)
    chin_box = _smoothstep(mouth_z - 0.0012, mouth_z - 0.0058, pz) * throat_keep * _smoothstep(0.062, 0.028, ax) * _smoothstep(-0.066, -0.110, py)
    # Soft small natural flank dips beside soul patch (connects chin hair smoothly right up near lower lip!)
    bare_corner = np.exp(-((ax - 0.0152) / 0.0068) ** 2 - ((pz - (mouth_z - 0.0062)) / 0.0038) ** 2) * _smoothstep(-0.120, -0.132, py)
    soul_patch = np.exp(-(ax / 0.0124) ** 2 - ((pz - (mouth_z - 0.0056)) / 0.0086) ** 2) * _smoothstep(mouth_z - 0.0016, mouth_z - 0.0038, pz) * _smoothstep(-0.114, -0.129, py)

    beard_raw = np.maximum.reduce([beard_cheek * 0.96, mustache * 1.24, mouth_wing * 1.16, chin_box * 1.20, soul_patch * 1.26])
    beard_raw = beard_raw * throat_keep * (1.0 - bare_corner * 0.24)

    nose_excl = np.exp(-(ax / 0.021) ** 2 - ((pz - (nose_z + 0.007)) / 0.024) ** 2) * _smoothstep(-0.126, -0.145, py)
    eye_excl = _smoothstep(1.698, 1.714, pz)
    beard_mask = beard_raw * (1.0 - lip_mask * 0.90) * (1.0 - nose_excl) * (1.0 - eye_excl) * (1.0 - ear_exclude) * outer_skin_only
    beard_mask = np.clip(beard_mask, 0.0, 1.0)
    # Strong organic edge breakup + stray stubble follicles fading gently past cheek border!
    b_edge_n = (_value_noise_3d(px, py, pz, 210.0, seed=607) - 0.5) * 0.34 + (_value_noise_3d(px, py, pz, 760.0, seed=631) - 0.5) * 0.20
    beard_mask = np.clip(beard_mask + b_edge_n * np.clip(4.0 * beard_mask * (1.0 - beard_mask), 0.0, 1.0), 0.0, 1.0)
    beard_core_boost = np.clip(beard_mask * (0.94 + 0.16 * np.maximum(mustache, np.maximum(soul_patch, mouth_wing))), 0.0, 1.0)

    # Balanced 5-7 day follicle shadow undercoat (lets warm weathered skin peek subtly beneath whiskers!)
    shadow_col = np.array([0.115, 0.088, 0.070], dtype=np.float32)
    shadow_str = beard_core_boost * (0.58 + 0.14 * n_med)
    skin_rgb = skin_rgb * (1.0 - shadow_str[..., None] * 0.74) + shadow_col * (shadow_str[..., None] * 0.74)

    # Crisp directional coarse whiskers with ~13% unmistakable veteran salt-and-pepper grey flecks!
    whisk_strand = _smoothstep(0.32, 0.75, 0.45 * n_beard_a + 0.35 * n_beard_b + 0.20 * n_beard_coarse)
    whisk_root = _smoothstep(0.42, 0.84, n_follicle)
    whisk_tex = np.clip(whisk_strand * 0.86 + whisk_root * 0.28, 0.0, 1.0)
    # Sparse stray whiskers gently dotting the feathered upper cheek edge
    edge_band = np.clip(4.0 * beard_mask * (1.0 - beard_mask), 0.0, 1.0)
    stray_keep = _smoothstep(0.55, 0.82, n_beard_b)
    whisk_eff = np.clip(beard_core_boost * whisk_tex + edge_band * stray_keep * 0.30, 0.0, 1.0)

    sp_zone = 0.09 + 0.11 * np.exp(-((pz - (chin_z + 0.012)) / 0.036) ** 2) * _smoothstep(0.002, 0.044, ax)
    salt_seed = _value_noise_3d(px * 1.65, py * 1.65, pz * 0.62, 2280.0, seed=769)
    salt_thr = 0.885 - sp_zone * 0.45
    salt_w = _smoothstep(salt_thr, salt_thr + 0.042, salt_seed) * _smoothstep(0.28, 0.66, whisk_strand)
    whisk_dark = np.array([0.072, 0.054, 0.044], dtype=np.float32)
    whisk_mid = np.array([0.165, 0.125, 0.100], dtype=np.float32)
    whisk_base = whisk_dark * (1.0 - n_beard_coarse[..., None] * 0.48) + whisk_mid * (n_beard_coarse[..., None] * 0.48)
    whisk_grey = np.array([0.62, 0.60, 0.56], dtype=np.float32)
    whisk_col = whisk_base * (1.0 - salt_w[..., None] * 0.86) + whisk_grey * (salt_w[..., None] * 0.86)
    w_alpha = np.clip(whisk_eff * 0.88, 0.0, 0.92)
    skin_rgb = skin_rgb * (1.0 - w_alpha[..., None]) + whisk_col * w_alpha[..., None]

    # Deep under-chin & jawline occlusion shading
    under_chin_ao = _smoothstep(0.18, -0.78, nz) * _smoothstep(1.624, 1.592, pz) * _smoothstep(-0.058, -0.118, py) * 0.34 * outer_skin_only
    skin_rgb *= (1.0 - under_chin_ao)[..., None]

    # Save 2K head_albedo.png with edge dilation
    albedo = np.zeros((h, w, 4), dtype=np.float32)
    albedo[..., :3] = target_mid * 0.72
    albedo[..., 3] = 1.0
    albedo[ys_idx, xs_idx, :3] = np.clip(skin_rgb, 0.0, 1.0)
    albedo = _dilate_rgba(albedo, uv_mask, iterations=12)
    albedo[..., 3] = 1.0
    albedo_path = _save_rgba_png(albedo, out_dir / "head_albedo.png", colorspace="sRGB")

    # 4. Roughness Map (2048x2048 Non-Color — T-zone-to-cheek 0.38..0.64, dense matte beard 0.78..0.92!)
    t_zone = (
        np.exp(-(ax / 0.024) ** 2 - ((pz - (nose_z + 0.020)) / 0.036) ** 2) * front_mask * 0.82
        + np.exp(-(ax / 0.050) ** 2 - ((pz - (brow_z + 0.024)) / 0.022) ** 2) * front_mask * 0.65
        + np.exp(-((ax - 0.044) / 0.020) ** 2 - ((pz - (eye_z - 0.022)) / 0.014) ** 2) * front_mask * 0.45
    )
    t_zone = np.clip(t_zone, 0.0, 1.0)
    pore_r_noise = (n_pore - 0.5) * 0.058 + (n_pebble - 0.5) * 0.040 + (n_med - 0.5) * 0.036
    bare_skin_r = np.clip(0.570 - 0.145 * t_zone - 0.080 * lip_mask + pore_r_noise, 0.37, 0.64)
    # Beard core explicitly 0.78..0.92 with crisp per-follicle dry/coarse variance!
    beard_r = np.clip(0.79 + 0.12 * whisk_tex + 0.04 * (n_follicle - 0.5) - 0.03 * salt_w, 0.78, 0.92)
    hair_r = np.clip(0.81 + 0.09 * buzz_strand + 0.03 * (n_fine - 0.5), 0.80, 0.90)
    r_val = bare_skin_r * (1.0 - beard_mask) + beard_r * beard_mask
    r_val = r_val * (1.0 - hair_density) + hair_r * hair_density
    r_val = np.clip(r_val, 0.37, 0.92)
    rough = np.full((h, w, 4), 0.56, dtype=np.float32)
    rough[..., 3] = 1.0
    rough[ys_idx, xs_idx, 0] = r_val
    rough[ys_idx, xs_idx, 1] = r_val
    rough[ys_idx, xs_idx, 2] = r_val
    rough = _dilate_rgba(rough, uv_mask, iterations=12)
    rough[..., 3] = 1.0
    rough_path = _save_rgba_png(rough, out_dir / "head_roughness.png", colorspace="Non-Color")

    # 5. Balanced Photographic OpenGL +Y Tangent-Space Normal Map (~std 13-14: crisp pores after OIDN, zero stucco!)
    neck_damp = 0.18 + 0.82 * _smoothstep(1.58, 1.67, pz)
    pore_zone = _smoothstep(0.090, 0.018, ax) * front_mask * (1.0 - lip_mask) * (1.0 - hair_density * 0.80)
    pore_h = ((n_pore - 0.5) * 0.34 + (n_pebble - 0.5) * 0.16 + (n_fine - 0.5) * 0.12) * neck_damp
    pore_pits = -np.power(np.clip(0.58 - n_pore, 0.0, 1.0), 1.65) * (0.34 + 0.42 * nose_red + 0.32 * pore_zone) * neck_damp

    # Organic broken-up forehead creases (4 gently warped subtle lines — zero ruler lines!)
    fh_lines = np.zeros_like(pz)
    fh_warp = (n_macro - 0.5) * 0.0044 + (n_med - 0.5) * 0.0018
    for z_off, amp, freq_b in ((0.017, 0.54, 1.0), (0.027, 0.62, 1.15), (0.038, 0.44, 0.92), (0.048, 0.24, 1.28)):
        z_curve = brow_z + z_off - 0.005 * (ax / 0.056) ** 2 + fh_warp * freq_b
        breakup = np.clip(0.32 + 0.90 * n_med * (0.65 + 0.5 * n_macro), 0.12, 1.05)
        fh_lines -= amp * breakup * np.exp(-((pz - z_curve) / 0.0022) ** 2) * _smoothstep(0.062, 0.016, ax) * _smoothstep(-0.104, -0.128, py) * outer_skin_only

    # Organic warped glabella frown creases between inner brows
    glab_h = -0.52 * glab_11 - 0.18 * glab_soft

    # Natural radiating crow's feet at outer eye corners
    dx_eye = ax - (eye_x + 0.021)
    dz_eye = pz - eye_z
    cf_env = np.exp(-((dx_eye - 0.008) / 0.013) ** 2 - (dz_eye / 0.014) ** 2) * _smoothstep(-0.086, -0.112, py) * outer_skin_only
    cf_angle = np.arctan2(dz_eye, np.maximum(dx_eye, 1e-4))
    cf_lines = -0.72 * cf_env * np.power(np.clip(np.cos(cf_angle * 6.2 + (n_med - 0.5) * 0.85), 0.0, 1.0), 3.4) * _smoothstep(-0.001, 0.004, dx_eye)

    # Deeper nasolabial crease relief + subtle marionette drop from mouth corners
    nl_h = -1.04 * nl_mask
    mario_x = 0.028 + np.clip((mouth_z - 0.002 - pz) / 0.026, 0.0, 1.0) * 0.006 + (n_med - 0.5) * 0.0014
    mario_h = -0.34 * np.exp(-((ax - mario_x) / 0.0040) ** 2) * _smoothstep(mouth_z + 0.001, mouth_z - 0.004, pz) * _smoothstep(mouth_z - 0.026, mouth_z - 0.012, pz) * _smoothstep(-0.112, -0.126, py) * outer_skin_only

    # Subtle weathered vertical lip creases
    lip_lines = -0.22 * lip_mask * np.power(np.clip(np.sin(px * 920.0 + n_med * 3.5), 0.0, 1.0), 3.0)

    # Crisp per-follicle directional coarse beard & buzz scalp relief
    whisk_h = beard_core_boost * ((whisk_tex - 0.28) * 0.90 + (n_follicle - 0.5) * 0.36) + hair_density * (buzz_strand - 0.30) * 0.42

    # Weathered lower-lid crease & tear trough
    tt_curve = eye_z - 0.0148 + 0.0034 * ((ax - eye_x) / 0.020) ** 2 + (n_med - 0.5) * 0.0012
    teartrough = -0.54 * np.exp(-((pz - tt_curve) / 0.0024) ** 2) * np.exp(-((ax - (eye_x - 0.002)) / 0.019) ** 2) * _smoothstep(-0.106, -0.124, py) * _smoothstep(eye_z - 0.004, eye_z - 0.009, pz) * outer_skin_only

    height_1d = (pore_h * 0.40 + pore_pits * 0.44 + fh_lines + glab_h + cf_lines + nl_h + mario_h + lip_lines + whisk_h + teartrough) * outer_skin_only
    height_img = np.zeros((h, w), dtype=np.float32)
    height_img[ys_idx, xs_idx] = height_1d
    h_dil = _dilate_rgba(np.repeat(height_img[..., None], 4, axis=-1), uv_mask, iterations=4)[..., 0]

    # OpenGL +Y tangent-space normal derivation (R=+X right, G=+Y up, B=+Z out)
    dh_du = np.gradient(h_dil, axis=1)
    dh_dv = -np.gradient(h_dil, axis=0)
    strength = 1.32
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

    # 6. Refined Eye Texture (brown_eye_marcus.png — rich vivid espresso-amber iris, natural sclera!)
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
    # Grounded warm realistic off-white sclera + vivid deep espresso-amber brown iris
    eye_rgb = eye_rgb * (1.0 - sclera_w[..., None] * np.array([0.04, 0.06, 0.08], dtype=np.float32))
    eye_rgb = eye_rgb * (1.0 - iris_w[..., None] * np.array([0.14, 0.22, 0.38], dtype=np.float32))
    eye_rgb = eye_rgb * (1.0 - limbal[..., None] * 0.45)
    top_ao1 = np.clip((ev - 0.335) / 0.12, 0.0, 1.0) * _smoothstep(0.28, 0.10, d1)
    top_ao2 = np.clip((ev - 0.735) / 0.12, 0.0, 1.0) * _smoothstep(0.28, 0.10, d2)
    eye_rgb *= (1.0 - np.maximum(top_ao1, top_ao2)[..., None] * 0.34)
    eye_out = np.dstack([np.clip(eye_rgb, 0.0, 1.0), eye_a])
    eye_path = _save_rgba_png(eye_out, out_dir / "brown_eye_marcus.png", colorspace="sRGB")

    # 7. Organic Feathered Brown-Charcoal Eyebrows & Upper Eyelashes
    eb_path = _generate_eyebrow_texture(out_dir / "eyebrow_marcus.png")
    el_path = _generate_eyelash_texture(out_dir / "eyelash_marcus.png")

    n_active = normal_rgba[ys_idx, xs_idx, :3] * 255.0
    r_active = rough[ys_idx, xs_idx, 0]
    return {
        "albedo": str(albedo_path),
        "normal": str(normal_path),
        "roughness": str(rough_path),
        "eye": str(eye_path),
        "eyebrow": str(eb_path),
        "eyelash": str(el_path),
        "normal_mean_rgb": [round(float(n_active[:, i].mean()), 1) for i in range(3)],
        "normal_std_rgb": [round(float(n_active[:, i].std()), 2) for i in range(3)],
        "normal_b_min": round(float(n_active[:, 2].min()), 1),
        "roughness_min_max_mean": [round(float(r_active.min()), 4), round(float(r_active.max()), 4), round(float(r_active.mean()), 4)],
        "active_uv_pixels": int(len(xs_idx)),
        "uv_fill_pct": round(100.0 * float(len(xs_idx)) / float(h * w), 1),
    }


def _generate_eyebrow_texture(path: Path, width: int = 1024, height: int = 512) -> Path:
    """Paint ~940 rich dark brown-charcoal tapered eyebrow hairs with visible skin micro-gaps (zero boxy black bar!)."""
    rng = np.random.default_rng(4289)
    canvas = np.zeros((height, width, 4), dtype=np.float32)

    # ZERO solid background smudge — pure transparent alpha=0.0 so real skin pores & SSS show through gaps!
    n_hairs = 940
    for _ in range(n_hairs):
        # Concentrate density organically inside inner-mid body; feather sparsely at inner head (u<0.14) and tail (u>0.64)
        u0 = float(rng.beta(1.75, 2.20)) * 0.90 + 0.02
        if u0 > 0.72 and rng.random() > (1.0 - (u0 - 0.72) / 0.24) * 0.88:
            continue
        if u0 < 0.11 and rng.random() > (u0 / 0.11) * 0.78 + 0.22:
            continue

        # Organic gentle masculine arch centerline matching brow card geometry
        arch_v = (
            0.46
            + 0.088 * math.sin(min(1.0, u0 / 0.94) * math.pi * 0.88)
            - 0.032 * (1.0 - min(1.0, u0 / 0.20))
            - 0.112 * max(0.0, u0 - 0.60) ** 1.25 * 1.9
        )
        # Organic tapered height profile (fuller inner-mid, rounded feathered head, wispy narrow tail)
        in_env = 0.74 + 0.34 * min(1.0, u0 / 0.22)
        out_env = max(0.24, 1.0 - 0.76 * (max(0.0, u0 - 0.36) / 0.60) ** 1.15)
        half_b = 0.285 * in_env * out_env

        # Natural center-weighted spread with occasional stray hairs outside core boundary
        is_stray = rng.random() < 0.09
        spread_sigma = half_b * (0.66 if is_stray else 0.42)
        v0 = arch_v + float(np.clip(rng.normal(0.0, spread_sigma), -half_b * (1.25 if is_stray else 1.00), half_b * (1.25 if is_stray else 1.00)))

        # Varied multi-angle hair flow:
        # inner head fans upward-outward (+48°..+75°), mid body sweeps slightly upward (+8°..+22°), tail dips (-10°..-26°)
        t_inner = max(0.0, min(1.0, (0.26 - u0) / 0.24))
        t_outer = max(0.0, min(1.0, (u0 - 0.50) / 0.42))
        rel_v = (v0 - arch_v) / max(half_b, 0.04)
        ang_inner = rng.uniform(0.84, 1.28)
        ang_mid = -0.32 * rel_v + rng.uniform(0.04, 0.28)
        ang_out = -0.22 * rel_v - rng.uniform(0.18, 0.44)
        ang = t_inner * ang_inner + (1.0 - t_inner) * ((1.0 - t_outer) * ang_mid + t_outer * ang_out)
        ang += rng.uniform(-0.10, 0.10)

        length = rng.uniform(0.072, 0.138) * (0.82 + 0.26 * (1.0 - u0 * 0.60))
        if is_stray:
            length *= rng.uniform(0.76, 1.06)

        curv = rng.uniform(-0.24, 0.14)
        thick_root = rng.uniform(1.25, 2.65) * (0.80 if is_stray else 1.0)

        # Rich dark brown-charcoal (#1a1410) + warm mid-brown + subtle veteran grey strays (NOT pitch #000000!)
        pick = rng.random()
        if pick < 0.10:
            # Veteran silver-grey / salt stray hair
            col = np.array([0.42, 0.40, 0.37], dtype=np.float32) * rng.uniform(0.88, 1.20)
        elif pick < 0.32:
            # Warm mid-brown hair (adds fiber richness under light so brows never crush to flat black!)
            col = np.array([0.23, 0.165, 0.125], dtype=np.float32) * rng.uniform(0.85, 1.24)
        else:
            # Primary dark brown-charcoal (#1a1410 .. #281e17)
            col = np.array([0.098, 0.074, 0.058], dtype=np.float32) * rng.uniform(0.92, 1.42)

        h_alpha = rng.uniform(0.80, 0.98) * (0.76 + 0.24 * min(1.0, u0 / 0.14))
        if is_stray:
            h_alpha *= rng.uniform(0.62, 0.85)

        ts = np.linspace(0.0, 1.0, 8, dtype=np.float32)
        us = np.clip(u0 + math.cos(ang) * length * ts, 0.014, 0.972)
        vs = np.clip(v0 + math.sin(ang) * length * ts * 1.46 + curv * (ts * ts) * 0.052, 0.03, 0.97)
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
    """Paint silky smooth tapered natural masculine upper lash-line hairs (zero dots/beads)."""
    rng = np.random.default_rng(7723)
    canvas = np.zeros((height, width, 4), dtype=np.float32)
    u_arr = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    v_arr = np.linspace(1.0, 0.0, height, dtype=np.float32)[:, None]
    root_env = np.exp(-((v_arr - 0.13) / 0.075) ** 2) * _smoothstep(0.04, 0.16, u_arr) * _smoothstep(0.96, 0.84, u_arr)
    canvas[..., 0] = 0.055
    canvas[..., 1] = 0.040
    canvas[..., 2] = 0.032
    canvas[..., 3] = np.clip(root_env * 0.72, 0.0, 1.0)

    n_lashes = 76
    for _ in range(n_lashes):
        u0 = rng.uniform(0.07, 0.93)
        v0 = rng.uniform(0.07, 0.14)
        ang = 1.50 - 0.36 * (u0 - 0.35) + rng.uniform(-0.14, 0.14)
        length = rng.uniform(0.32, 0.62) * (0.72 + 0.36 * u0)
        curv = rng.uniform(0.04, 0.14)
        thick_root = rng.uniform(2.0, 3.3)
        col = np.array([0.052, 0.038, 0.030], dtype=np.float32) * rng.uniform(0.75, 1.25)

        ts = np.linspace(0.0, 1.0, 6, dtype=np.float32)
        us = np.clip(u0 + math.cos(ang) * length * ts * 0.30, 0.015, 0.985)
        vs = np.clip(v0 + math.sin(ang) * length * ts - curv * (ts * ts) * 0.12, 0.03, 0.97)
        pxs = us * (width - 1)
        pys = (1.0 - vs) * (height - 1)
        radii = thick_root * (1.0 - 0.86 * (ts ** 1.15))
        alphas = 0.88 * (1.0 - 0.38 * (ts ** 1.5))
        _draw_smooth_stroke(canvas, pxs, pys, radii, col, alphas)

    canvas[:4, :, 3] = 0.0
    canvas[-4:, :, 3] = 0.0
    canvas[:, :4, 3] = 0.0
    canvas[:, -4:, 3] = 0.0
    return _save_rgba_png(canvas, path, colorspace="sRGB")
