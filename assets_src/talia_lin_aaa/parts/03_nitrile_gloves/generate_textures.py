"""Generate 2K anatomically UV-mapped PBR medical teal/turquoise nitrile exam glove textures
for #04 Dr. Talia 'Doc' Lin (03_nitrile_gloves).

Runs inside Blender 5.3.1 (bundled numpy + native PNG writer):
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --factory-startup --python generate_textures.py -- \
      --uv-cache /tmp/talia_gloves_uv_cache.npz

Outputs under ./textures/ (OpenGL +Y tangent-space normals, satin-matte roughness [0.34, 0.48]):
  - nitrile_glove_albedo.png    (2048x2048 sRGB, medical teal #4B9B9F + knuckle stretch lightening + light dust)
  - nitrile_glove_normal.png    (2048x2048 Non-Color, OpenGL +Y: micro-grain, fingertip grip stipple, tension folds)
  - nitrile_glove_roughness.png (2048x2048 Non-Color, strictly in [0.34, 0.48], satin-matte nitrile)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "textures"
TEX_SIZE = 2048
RASTER_SIZE = 1024


# ---------------------------------------------------------------------------
# 1. Fast Vectorized Noise, Worley Grip Stipple & OpenGL +Y Normal Helpers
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


def value_noise(size: int, freq: int, seed: int) -> np.ndarray:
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


def fbm(size: int, base_freq: int = 8, octaves: int = 5, seed: int = 1) -> np.ndarray:
    out = np.zeros((size, size), dtype=np.float32)
    amp = 0.5
    norm = 0.0
    freq = base_freq
    for o in range(octaves):
        out += amp * value_noise(size, min(size // 2, freq), seed + o * 43)
        norm += amp
        amp *= 0.5
        freq *= 2
    return out / max(norm, 1e-6)


def worley_stipple(size: int, cells: int = 420, seed: int = 31) -> np.ndarray:
    """Micro-textured fingertip nitrile grip stipple domes in [0, 1]."""
    rng = np.random.default_rng(seed)
    fx = rng.uniform(0.18, 0.82, (cells, cells)).astype(np.float32)
    fy = rng.uniform(0.18, 0.82, (cells, cells)).astype(np.float32)

    px = (np.arange(size, dtype=np.float32) / size) * cells
    py = (np.arange(size, dtype=np.float32) / size) * cells
    gx, gy = np.meshgrid(px, py, indexing="xy")
    ix = np.floor(gx).astype(np.int64) % cells
    iy = np.floor(gy).astype(np.int64) % cells

    d1 = np.full((size, size), 10.0, dtype=np.float32)
    for oy in (-1, 0, 1):
        ny = (iy + oy) % cells
        for ox in (-1, 0, 1):
            nx = (ix + ox) % cells
            dx = (ix + ox + fx[ny, nx]) - gx
            dy = (iy + oy + fy[ny, nx]) - gy
            dist = np.sqrt(dx * dx + dy * dy)
            d1 = np.minimum(d1, dist)

    # Raised rounded micro-grip pebble beads (peak at cell center, soft valley around)
    dome = np.exp(-((d1 / 0.34) ** 2))
    return dome.astype(np.float32)


def smoothstep(a: float | np.ndarray, b: float | np.ndarray, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / np.maximum(1e-8, b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def height_to_normal_opengl(height: np.ndarray, strength: float = 8.0) -> np.ndarray:
    """Convert heightfield (row 0 = top / V=1) to OpenGL +Y tangent-space normal map [0,1]."""
    h = height.astype(np.float32)
    dh_du = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    dh_dv = (np.roll(h, 1, axis=0) - np.roll(h, -1, axis=0)) * 0.5 * strength
    nx = -dh_du
    ny = -dh_dv
    nz = np.ones_like(h, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack((nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5), axis=-1)
    return np.clip(rgb, 0.0, 1.0)


def dilate_uv_margins(img: np.ndarray, mask: np.ndarray, iters: int = 28) -> np.ndarray:
    """Iteratively bleed valid UV island pixels outward so mipmaps never sample black seams."""
    out = img.copy()
    valid = mask.copy()
    is_rgb = out.ndim == 3
    for _ in range(iters):
        if valid.all():
            break
        acc = np.zeros_like(out, dtype=np.float32)
        cnt = np.zeros(valid.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            w = 1.0 if (dy == 0 or dx == 0) else 0.707
            sv = np.roll(np.roll(valid, dy, axis=0), dx, axis=1)
            si = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            if is_rgb:
                acc += si * (sv[..., None] * w)
            else:
                acc += si * (sv * w)
            cnt += sv * w
        fill = (~valid) & (cnt > 0.0)
        if not fill.any():
            break
        if is_rgb:
            out[fill] = acc[fill] / cnt[fill, None]
        else:
            out[fill] = acc[fill] / cnt[fill]
        valid[fill] = True
    return out


def save_png(arr: np.ndarray, path: Path, colorspace: str = "sRGB") -> None:
    """Save HxWx3 or HxW float32 [0,1] numpy array (row 0 = top) to PNG via Blender image API."""
    h, w = arr.shape[:2]
    clipped = np.clip(arr, 0.0, 1.0).astype(np.float32)
    rgba = np.ones((h, w, 4), dtype=np.float32)
    if clipped.ndim == 2:
        rgba[..., 0] = clipped
        rgba[..., 1] = clipped
        rgba[..., 2] = clipped
        stat_str = f"mean={clipped.mean():.3f} (min={clipped.min():.3f}, max={clipped.max():.3f})"
    else:
        rgba[..., :3] = clipped
        m = clipped.reshape(-1, 3).mean(axis=0) * 255.0
        s = clipped.reshape(-1, 3).std(axis=0) * 255.0
        stat_str = f"RGB mean=[{m[0]:.1f},{m[1]:.1f},{m[2]:.1f}] std=[{s[0]:.1f},{s[1]:.1f},{s[2]:.1f}]"

    rgba_bl = np.flipud(rgba)
    img = bpy.data.images.new(name=path.stem, width=w, height=h, alpha=False, float_buffer=False)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(rgba_bl.ravel())
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    print(f"[tex] wrote {path.name} ({w}x{h}, cs={colorspace}) {stat_str}")


# ---------------------------------------------------------------------------
# 2. Vectorized UV-to-3D G-Buffer Rasterizer
# ---------------------------------------------------------------------------

def rasterize_uv_gbuffer(tri_uv: np.ndarray, tri_pos: np.ndarray, tri_nrm: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos_map = np.zeros((size, size, 3), dtype=np.float32)
    nrm_map = np.zeros((size, size, 3), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)

    u = tri_uv[:, :, 0] * (size - 1)
    v = (1.0 - tri_uv[:, :, 1]) * (size - 1)

    for idx in range(len(tri_uv)):
        u0, u1, u2 = float(u[idx, 0]), float(u[idx, 1]), float(u[idx, 2])
        v0, v1, v2 = float(v[idx, 0]), float(v[idx, 1]), float(v[idx, 2])
        x_min = max(0, int(np.floor(min(u0, u1, u2))))
        x_max = min(size - 1, int(np.ceil(max(u0, u1, u2))))
        y_min = max(0, int(np.floor(min(v0, v1, v2))))
        y_max = min(size - 1, int(np.ceil(max(v0, v1, v2))))
        if x_max < x_min or y_max < y_min:
            continue

        denom = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2)
        if abs(denom) < 1e-8:
            continue
        inv_d = 1.0 / denom

        xs = np.arange(x_min, x_max + 1, dtype=np.float32) + 0.5
        ys = np.arange(y_min, y_max + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys, indexing="xy")

        w0 = ((v1 - v2) * (gx - u2) + (u2 - u1) * (gy - v2)) * inv_d
        w1 = ((v2 - v0) * (gx - u2) + (u0 - u2) * (gy - v2)) * inv_d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -0.015) & (w1 >= -0.015) & (w2 >= -0.015)
        if not inside.any():
            continue

        ys_i, xs_i = np.nonzero(inside)
        r_idx = y_min + ys_i
        c_idx = x_min + xs_i
        b0 = np.clip(w0[ys_i, xs_i], 0.0, 1.0)
        b1 = np.clip(w1[ys_i, xs_i], 0.0, 1.0)
        b2 = np.clip(w2[ys_i, xs_i], 0.0, 1.0)
        bs = np.maximum(b0 + b1 + b2, 1e-6)
        b0 /= bs
        b1 /= bs
        b2 /= bs

        p = tri_pos[idx]
        n = tri_nrm[idx]
        pos_map[r_idx, c_idx] = b0[:, None] * p[0] + b1[:, None] * p[1] + b2[:, None] * p[2]
        nv = b0[:, None] * n[0] + b1[:, None] * n[1] + b2[:, None] * n[2]
        nv /= np.maximum(np.linalg.norm(nv, axis=-1, keepdims=True), 1e-6)
        nrm_map[r_idx, c_idx] = nv
        mask[r_idx, c_idx] = True

    return pos_map, nrm_map, mask


def _polyline_dist_map_xy(px: np.ndarray, py: np.ndarray, pts: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
    best_d = np.full(px.shape, 999.0, dtype=np.float32)
    best_u = np.zeros(px.shape, dtype=np.float32)
    n_seg = max(1, len(pts) - 1)
    for i in range(n_seg):
        ax, ay = float(pts[i][0]), float(pts[i][1])
        bx, by = float(pts[i + 1][0]), float(pts[i + 1][1])
        abx, aby = bx - ax, by - ay
        l2 = abx * abx + aby * aby
        if l2 < 1e-12:
            continue
        t = np.clip(((px - ax) * abx + (py - ay) * aby) / l2, 0.0, 1.0)
        dx = px - (ax + t * abx)
        dy = py - (ay + t * aby)
        d = np.sqrt(dx * dx + dy * dy)
        better = d < best_d
        best_d = np.where(better, d, best_d)
        best_u = np.where(better, (i + t) / n_seg, best_u)
    return best_d, best_u


def _upsample_2x_bilinear(arr_lo: np.ndarray) -> np.ndarray:
    h, w = arr_lo.shape[:2]
    y_coords = (np.arange(h * 2, dtype=np.float32) + 0.5) * 0.5 - 0.5
    x_coords = (np.arange(w * 2, dtype=np.float32) + 0.5) * 0.5 - 0.5
    y0 = np.clip(np.floor(y_coords).astype(np.int64), 0, h - 1)
    x0 = np.clip(np.floor(x_coords).astype(np.int64), 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    wy = np.clip(y_coords - y0, 0.0, 1.0)
    wx = np.clip(x_coords - x0, 0.0, 1.0)
    if arr_lo.ndim == 3:
        wy = wy[:, None, None]
        wx = wx[None, :, None]
    else:
        wy = wy[:, None]
        wx = wx[None, :]
    top = arr_lo[y0][:, x0] * (1.0 - wx) + arr_lo[y0][:, x1] * wx
    bot = arr_lo[y1][:, x0] * (1.0 - wx) + arr_lo[y1][:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. 2K Medical Teal Nitrile Exam Glove PBR Synthesis (#4B9B9F)
# ---------------------------------------------------------------------------

def gen_nitrile_glove_2k(uv_cache_path: Path) -> None:
    print(f"[tex] Loading UV surface cache from {uv_cache_path}...")
    z = np.load(str(uv_cache_path), allow_pickle=False)
    tri_uv = z["tri_uv"]
    tri_pos = z["tri_pos"]
    tri_nrm = z["tri_nrm"]
    lm = json.loads(str(z["landmarks_json"]))

    print(f"[tex] Rasterizing {len(tri_uv)} UV triangles to {RASTER_SIZE}x{RASTER_SIZE} G-buffer...")
    pos_lo, nrm_lo, mask_lo = rasterize_uv_gbuffer(tri_uv, tri_pos, tri_nrm, RASTER_SIZE)
    pos_lo = dilate_uv_margins(pos_lo, mask_lo, iters=18)
    nrm_lo = dilate_uv_margins(nrm_lo, mask_lo, iters=18)

    pos = _upsample_2x_bilinear(pos_lo)
    nrm = _upsample_2x_bilinear(nrm_lo)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    mask_2k = np.repeat(np.repeat(mask_lo, 2, axis=0), 2, axis=1)

    px, py, pz = pos[..., 0], pos[..., 1], pos[..., 2]
    nx, ny, nz = nrm[..., 0], nrm[..., 1], nrm[..., 2]

    dorsal = smoothstep(-0.15, 0.35, nz)
    palmar = smoothstep(-0.15, 0.35, -nz)

    print("[tex] Synthesizing 2K medical teal nitrile micro-grain, frosted fingertip grip & organic tension folds...")
    # Authentic medical exam glove micro-grain & fine frosted fingertip grip stipple (NO coarse lizard bumps, NO flat airbrushing!)
    grip_stipple = worley_stipple(TEX_SIZE, cells=620, seed=313)
    ultra_tooth = value_noise(TEX_SIZE, 512, seed=317)
    fine_grain = fbm(TEX_SIZE, base_freq=220, octaves=4, seed=331)
    micro_polymer = fbm(TEX_SIZE, base_freq=84, octaves=4, seed=347)
    mottle_macro = fbm(TEX_SIZE, base_freq=6, octaves=5, seed=359)
    dust_n = fbm(TEX_SIZE, base_freq=14, octaves=4, seed=373)
    warp_lo = fbm(TEX_SIZE, base_freq=9, octaves=4, seed=389)
    warp_mid = fbm(TEX_SIZE, base_freq=22, octaves=3, seed=401)
    fold_break = fbm(TEX_SIZE, base_freq=11, octaves=4, seed=419)
    fold_break2 = fbm(TEX_SIZE, base_freq=17, octaves=3, seed=431)

    # --- Anatomical Nitrile Feature Masks ---
    knuckle_stretch = np.zeros((TEX_SIZE, TEX_SIZE), dtype=np.float32)
    tendon_stretch = np.zeros((TEX_SIZE, TEX_SIZE), dtype=np.float32)
    fingertip_grip = np.zeros((TEX_SIZE, TEX_SIZE), dtype=np.float32)
    wrinkle_ridge = np.zeros((TEX_SIZE, TEX_SIZE), dtype=np.float32)
    wrinkle_groove = np.zeros((TEX_SIZE, TEX_SIZE), dtype=np.float32)

    # 1. Fine micro-textured frosted fingertip grip pads (distal phalanx palmar pads & tip wrap on all 5 digits)
    for fn, ft in lm["fingertip_pads"].items():
        fh = np.array(ft["head"], dtype=np.float32)
        ff = np.array(ft["fwd"], dtype=np.float32)
        fs = np.array(ft["side"], dtype=np.float32)
        fu = np.array(ft["up"], dtype=np.float32)
        flen = float(ft["length"])
        rel_x = px - fh[0]
        rel_y = py - fh[1]
        rel_z = pz - fh[2]
        along = (rel_x * ff[0] + rel_y * ff[1] + rel_z * ff[2]) / max(flen, 1e-5)
        lat = rel_x * fs[0] + rel_y * fs[1] + rel_z * fs[2]
        nd = nx * fu[0] + ny * fu[1] + nz * fu[2]
        along_m = smoothstep(0.14, 0.42, along) * (1.0 - smoothstep(1.18, 1.38, along))
        rad_m = np.exp(-((lat / 0.0118) ** 2))
        pad_side = np.maximum(smoothstep(-0.10, 0.50, -nd), smoothstep(0.70, 0.98, along) * 0.60)
        fingertip_grip = np.maximum(fingertip_grip, along_m * rad_m * pad_side)

    # 2. Dorsal MCP knuckles (subtle pale-teal stretch lightening + delicate organic micro-folds)
    for fn, mc in lm["mcp_crowns"].items():
        dx = px - float(mc[0])
        dy = py - float(mc[1])
        r2 = (dx / 0.0110) ** 2 + (dy / 0.0090) ** 2
        g = np.exp(-r2) * dorsal
        knuckle_stretch = np.maximum(knuckle_stretch, g * 0.92)
        dx_a = dx + 0.14 * (dy * dy) / 0.010 + (warp_mid - 0.5) * 0.0018
        f1 = np.exp(-(((dx_a - 0.0028) / 0.0012) ** 2))
        f2 = np.exp(-(((dx_a + 0.0026) / 0.0013) ** 2))
        wrinkle_groove = np.maximum(wrinkle_groove, np.maximum(f1, f2) * np.exp(-r2 * 1.35) * dorsal * 0.46 * (0.45 + 0.55 * fold_break))

    # 3. Dorsal extensor tendons (subtle taut stretch lightening over stretched rubber)
    for fn, poly in lm["extensor_tendons"].items():
        dt, ut = _polyline_dist_map_xy(px, py, poly)
        env = smoothstep(0.0, 0.15, ut) * (1.0 - smoothstep(0.85, 1.0, ut))
        tendon_stretch = np.maximum(tendon_stretch, np.exp(-((dt / 0.0044) ** 2)) * env * dorsal)

    # 4. PIP / DIP finger joint creases + subtle stretch lightening on dorsal knuckles
    for j in lm["pip_dip_joints"]:
        jp = np.array(j["pos"], dtype=np.float32)
        jf = np.array(j["fwd"], dtype=np.float32)
        js = np.array(j["side"], dtype=np.float32)
        ju = np.array(j["up"], dtype=np.float32)
        rel_x = px - jp[0]
        rel_y = py - jp[1]
        rel_z = pz - jp[2]
        along = rel_x * jf[0] + rel_y * jf[1] + rel_z * jf[2]
        lat = rel_x * js[0] + rel_y * js[1] + rel_z * js[2]
        nd = nx * ju[0] + ny * ju[1] + nz * ju[2]

        knuckle_stretch = np.maximum(
            knuckle_stretch,
            np.exp(-((along / 0.0072) ** 2 + (lat / 0.0084) ** 2)) * smoothstep(0.20, 0.78, nd) * 0.68,
        )
        if not (j["finger"] == "Thumb" and j["kind"] == "MCP"):
            d_env = np.exp(-((along / 0.0052) ** 2 + (lat / 0.0072) ** 2)) * smoothstep(0.32, 0.80, nd)
            along_a = along + (warp_mid - 0.5) * 0.0011
            w1 = np.exp(-(((along_a - 0.0018) / 0.00085) ** 2))
            w2 = np.exp(-(((along_a + 0.0018) / 0.00085) ** 2))
            wrinkle_groove = np.maximum(wrinkle_groove, np.maximum(w1, w2) * d_env * 0.62)
            wrinkle_ridge = np.maximum(wrinkle_ridge, np.exp(-((along_a / 0.0010) ** 2)) * d_env * 0.38)

        p_env = np.exp(-((along / 0.0046) ** 2 + (lat / 0.0075) ** 2)) * smoothstep(0.24, 0.78, -nd)
        along_w = along + (warp_mid - 0.5) * 0.0011
        c1 = np.exp(-(((along_w - 0.0012) / 0.00085) ** 2))
        c2 = np.exp(-(((along_w + 0.0012) / 0.00085) ** 2))
        wrinkle_groove = np.maximum(wrinkle_groove, np.maximum(c1, c2 * 0.75) * p_env * 0.72)

    # 5. Organic multi-scale stretched-nitrile tension wrinkles (matching talia_nitrile_glove_macro_ref!)
    # Richly domain-warped anisotropic thin-rubber folds varying naturally in width, spacing & fade!
    # 5a. Dorsal thumb-index web & outer dorsum fine diagonal stretched-nitrile folds
    web_env = np.exp(-(((px - 0.706) / 0.042) ** 2 + ((py + 0.016) / 0.036) ** 2)) * dorsal
    dors_u = (px - 0.712) * 0.70 + (py + 0.018) * 0.71
    dors_v = -(px - 0.712) * 0.71 + (py + 0.018) * 0.70
    w_dors_1 = dors_v * 145.0 + (warp_lo - 0.5) * 6.5 + (warp_mid - 0.5) * 2.4 + np.sin(dors_u * 55.0) * 1.1
    w_dors_2 = (dors_v * 0.85 + dors_u * 0.52) * 190.0 + (warp_lo - 0.5) * 5.2 + (warp_mid - 0.5) * 2.8
    dors_f1 = np.sin(w_dors_1) * smoothstep(0.26, 0.72, fold_break)
    dors_f2 = np.sin(w_dors_2) * smoothstep(0.38, 0.78, fold_break2) * 0.55
    dors_comb = np.clip(dors_f1 + dors_f2, -1.0, 1.0)
    wrinkle_ridge = np.maximum(wrinkle_ridge, np.clip(dors_comb, 0.0, 1.0) ** 1.45 * web_env * 0.68)
    wrinkle_groove = np.maximum(wrinkle_groove, np.clip(-dors_comb, 0.0, 1.0) ** 1.45 * web_env * 0.62)

    # 5b. Palmar hollow diagonal stretched-nitrile pull folds (classic exam-glove palmar tension creases!)
    palm_env = np.exp(-(((px - 0.710) / 0.046) ** 2 + ((py - 0.004) / 0.042) ** 2)) * palmar
    p_u = (px - 0.710) * 0.62 + (py - 0.004) * 0.78
    p_v = -(px - 0.710) * 0.78 + (py - 0.004) * 0.62
    w_palm_1 = p_v * 155.0 + (warp_lo - 0.5) * 6.8 + (warp_mid - 0.5) * 2.5 + np.sin(p_u * 48.0) * 1.2
    w_palm_2 = (p_v * 0.80 - p_u * 0.60) * 210.0 + (warp_lo - 0.5) * 5.8 + (warp_mid - 0.5) * 2.6
    palm_f1 = np.sin(w_palm_1) * smoothstep(0.24, 0.70, fold_break)
    palm_f2 = np.sin(w_palm_2) * smoothstep(0.36, 0.76, fold_break2) * 0.52
    palm_comb = np.clip(palm_f1 + palm_f2, -1.0, 1.0)
    wrinkle_ridge = np.maximum(wrinkle_ridge, np.clip(palm_comb, 0.0, 1.0) ** 1.40 * palm_env * 0.74)
    wrinkle_groove = np.maximum(wrinkle_groove, np.clip(-palm_comb, 0.0, 1.0) ** 1.40 * palm_env * 0.78)

    # Soft organic anatomical thenar & distal MCP crease accents blended naturally into palm tension field
    for cname in ("thenar_arc", "distal_mcp_line"):
        cpoly = lm["palmar_tension_folds"][cname]
        dc, uc = _polyline_dist_map_xy(px, py, cpoly)
        dc_w = np.maximum(0.0, dc + (warp_lo - 0.5) * 0.0032 + (warp_mid - 0.5) * 0.0012)
        env = smoothstep(0.0, 0.16, uc) * (1.0 - smoothstep(0.84, 1.0, uc)) * (0.50 + 0.50 * fold_break)
        wrinkle_groove = np.maximum(wrinkle_groove, np.exp(-((dc_w / 0.0018) ** 2)) * env * palmar * 0.56)

    # 5c. Organic asymmetric wrist-flexion nitrile micro-gathers (ZERO periodic accordion bands!)
    wr_h = lm["wrist_head"]
    cuff_neck_x = float(lm["cuff_neck_x"])
    bead_x = float(lm["bead_x"])
    ang_w = np.arctan2(pz - float(wr_h[2]), py - float(wr_h[1]))
    w_env = smoothstep(0.619, 0.626, px) * (1.0 - smoothstep(0.654, 0.672, px))
    # Strongly warped non-periodic oblique thin-latex gathers clustered naturally near the wrist & cuff!
    w_coord_1 = (px - 0.620) * 195.0 + np.sin(ang_w * 2.0 + 0.7) * 3.2 + (warp_lo - 0.5) * 9.5 + (warp_mid - 0.5) * 3.4
    w_coord_2 = (px - 0.620) * 130.0 - np.cos(ang_w * 3.0 - 0.4) * 2.8 + (warp_lo - 0.5) * 8.0
    w_patch = smoothstep(0.28, 0.70, fold_break) * (0.35 + 0.65 * np.abs(np.cos(ang_w - 0.35)))
    w_field = (np.sin(w_coord_1) * 0.68 + np.sin(w_coord_2) * 0.45) * w_patch * w_env
    wrinkle_ridge = np.maximum(wrinkle_ridge, np.clip(w_field, 0.0, 1.0) ** 1.50 * 0.62)
    wrinkle_groove = np.maximum(wrinkle_groove, np.clip(-w_field, 0.0, 1.0) ** 1.50 * 0.64)

    # Crisp rolled beaded cuff tuck groove right at cuff_neck_x + stretch highlight along bead crest
    bead_tuck = np.exp(-(((px - (cuff_neck_x - 0.0002)) / 0.00055) ** 2))
    bead_crest = np.exp(-(((px - (bead_x + 0.0007)) / 0.00110) ** 2))
    wrinkle_groove = np.maximum(wrinkle_groove, bead_tuck * 0.78)
    knuckle_stretch = np.maximum(knuckle_stretch, bead_crest * 0.48)

    # --- Combine Heightfield for OpenGL +Y Tangent Normal ---
    # Tactile chlorinated nitrile micro-pebble + delicate frosted fingertip grip + crisp thin stretched folds!
    base_micro = ultra_tooth * 0.34 + fine_grain * 0.40 + micro_polymer * 0.26
    stipple_bump = ((grip_stipple - 0.45) * 0.68 + (ultra_tooth - 0.5) * 0.32) * fingertip_grip * 0.165
    height = (
        0.54
        + 0.155 * (base_micro - 0.5)
        + stipple_bump
        + wrinkle_ridge * 0.24
        - wrinkle_groove * 0.28
    )
    height = np.clip(height, 0.0, 1.0)

    # --- 2K Albedo (Rich Clinical Medical Teal/Turquoise calibrated to refs/*.jpg under AgX - Punchy!) ---
    base_teal = np.array([0.118, 0.478, 0.518], dtype=np.float32)       # rich vibrant medical nitrile teal
    stretch_teal = np.array([0.232, 0.608, 0.642], dtype=np.float32)    # pale aqua stretched nitrile over knuckles/bead
    crease_teal = np.array([0.048, 0.282, 0.322], dtype=np.float32)     # deep clinical teal in folds/creases
    grip_teal = np.array([0.098, 0.440, 0.480], dtype=np.float32)       # subtly deeper matte frosted fingertip grip
    dust_col = np.array([0.425, 0.432, 0.398], dtype=np.float32)        # subtle dusty field-medic patina

    shade = 0.94 + 0.12 * mottle_macro + 0.030 * (micro_polymer - 0.5)
    albedo = base_teal[None, None, :] * shade[..., None]

    # Subtle pale-teal stretch lightening over MCP/PIP knuckles, tendons, tension ridges & rolled bead crest
    stretch_f = np.clip(knuckle_stretch * 0.28 + tendon_stretch * 0.15 + wrinkle_ridge * 0.18, 0.0, 0.36)
    albedo = albedo * (1.0 - stretch_f[..., None]) + stretch_teal[None, None, :] * stretch_f[..., None]

    # Subtle frosted matte fingertip grip tone
    grip_f = np.clip(fingertip_grip * (0.14 + 0.10 * (1.0 - grip_stipple)), 0.0, 0.22)
    albedo = albedo * (1.0 - grip_f[..., None]) + grip_teal[None, None, :] * grip_f[..., None]

    # Soft tension-wrinkle & bead-tuck crease shading
    cr_f = np.clip(wrinkle_groove * 0.34, 0.0, 0.38)
    albedo = albedo * (1.0 - cr_f[..., None]) + crease_teal[None, None, :] * cr_f[..., None]

    # Light field-medic dust patina (softly settled in palmar folds & fingertips — keeps teal vibrant!)
    dust_mask = (
        np.clip((dust_n - 0.55) * 0.40, 0.0, 0.085) * (0.35 + 0.65 * palmar)
        + wrinkle_groove * 0.045 * (0.4 + 0.6 * dust_n)
        + fingertip_grip * np.clip((dust_n - 0.53) * 0.30, 0.0, 0.065)
    )
    dust_mask = np.clip(dust_mask, 0.0, 0.10)
    albedo = albedo * (1.0 - dust_mask[..., None]) + dust_col[None, None, :] * dust_mask[..., None]
    albedo = np.clip(albedo, 0.04, 0.82)

    # --- 2K Roughness (Strictly clamped inside [0.34, 0.48], satin-matte mean ~0.428 — NOT wet balloon!) ---
    rough = (
        0.426
        + 0.028 * (mottle_macro - 0.5)
        - 0.046 * knuckle_stretch
        - 0.022 * tendon_stretch
        - 0.018 * wrinkle_ridge
        + 0.044 * fingertip_grip
        + 0.016 * (1.0 - grip_stipple) * fingertip_grip
        + 0.036 * wrinkle_groove
        + 0.055 * dust_mask * 3.0
        + 0.018 * (fine_grain - 0.5)
    )
    rough = np.clip(rough, 0.34, 0.48).astype(np.float32)

    # Dilate albedo, height, and roughness smoothly across UV island borders BEFORE normal computation
    albedo = dilate_uv_margins(albedo, mask_2k, iters=28)
    height = dilate_uv_margins(height, mask_2k, iters=28)
    rough = dilate_uv_margins(rough, mask_2k, iters=28)

    # Crisp photorealistic OpenGL +Y tangent-space normal map (mean_B ~= 253, std ~= 9-13 — real nitrile tactile relief!)
    normal = height_to_normal_opengl(height, strength=11.5)

    save_png(albedo, OUT_DIR / "nitrile_glove_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "nitrile_glove_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "nitrile_glove_roughness.png", "Non-Color")


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--uv-cache", default="/tmp/talia_gloves_uv_cache.npz", help="Path to UV surface cache NPZ")
    args = ap.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gen_nitrile_glove_2k(Path(args.uv_cache))
    print(f"[tex] Done — generated 3 2K medical teal nitrile PBR textures in {OUT_DIR}")


if __name__ == "__main__":
    main()
