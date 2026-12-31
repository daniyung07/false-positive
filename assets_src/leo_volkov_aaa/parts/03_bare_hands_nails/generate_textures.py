"""Generate 2K anatomically UV-mapped PBR hand skin textures + 1K fingernail keratin textures
for #03 Leo 'Ghost' Volkov (03_bare_hands_nails).

Runs inside Blender 5.3.1 (bundled numpy + native PNG writer):
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --factory-startup --python generate_textures.py -- \
      --uv-cache /tmp/leo_hands_uv_cache.npz

Outputs under ./textures/ (OpenGL +Y tangent-space normals, roughness strictly within spec):
  - hand_skin_albedo.png       (2048x2048 sRGB, calibrated to blueprint skin_hands #B17F68)
  - hand_skin_normal.png       (2048x2048 Non-Color, OpenGL +Y: pores, knuckle wrinkles, palm creases)
  - hand_skin_roughness.png    (2048x2048 Non-Color, strictly in [0.42, 0.65])
  - nail_keratin_albedo.png    (1024x1024 sRGB, pale arched lunula + warm nail bed + trimmed free edge)
  - nail_keratin_normal.png    (1024x1024 Non-Color, OpenGL +Y: fine longitudinal keratin striations)
  - nail_keratin_roughness.png (1024x1024 Non-Color, strictly in [0.24, 0.32])
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "textures"
SKIN_SIZE = 2048
RASTER_SIZE = 1024
NAIL_SIZE = 1024


# ---------------------------------------------------------------------------
# 1. Fast Vectorized Noise & Normal Helpers (OpenGL +Y)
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


def worley_skin_cells(size: int, cells: int = 220, seed: int = 17) -> tuple[np.ndarray, np.ndarray]:
    """Return (cell_edge_grooves [0..1], pore_pits [0..1]) modeling dorsal polygonal micro-skin."""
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

    # Polygonal skin micro-furrows (0 at furrow, 1 on cell plateau)
    edge_plateau = np.clip((d2 - d1) * 3.8, 0.0, 1.0) ** 0.55
    # Subtle hair-follicle / dermal pore dimple at cell vertices (near d1 -> 0)
    pore_pit = np.exp(-((d1 / 0.16) ** 2))
    return edge_plateau.astype(np.float32), pore_pit.astype(np.float32)


def smoothstep(a: float | np.ndarray, b: float | np.ndarray, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / np.maximum(1e-8, b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def height_to_normal_opengl(height: np.ndarray, strength: float = 3.5) -> np.ndarray:
    """Convert heightfield (row 0 = top / V=1) to OpenGL +Y tangent-space normal map [0,1]."""
    h = height.astype(np.float32)
    # Central differences: +X right (+U), +Y up (+V = decreasing row index)
    dh_du = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    dh_dv = (np.roll(h, 1, axis=0) - np.roll(h, -1, axis=0)) * 0.5 * strength
    nx = -dh_du
    ny = -dh_dv
    nz = np.ones_like(h, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack((nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5), axis=-1)
    return np.clip(rgb, 0.0, 1.0)


def dilate_uv_margins(img: np.ndarray, mask: np.ndarray, iters: int = 28) -> np.ndarray:
    """Iteratively bleed valid UV island border pixels outward so mipmaps never sample black edges."""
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

    # Blender image buffer has row 0 = bottom (V=0), so flipud from image-top row 0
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
# 2. Vectorized UV-to-3D G-Buffer Rasterizer (Barycentric Triangle Interpolation)
# ---------------------------------------------------------------------------

def rasterize_uv_gbuffer(tri_uv: np.ndarray, tri_pos: np.ndarray, tri_nrm: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize UV triangle mesh into (pos_map HxWx3, nrm_map HxWx3, valid_mask HxW)."""
    pos_map = np.zeros((size, size, 3), dtype=np.float32)
    nrm_map = np.zeros((size, size, 3), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)

    # UV -> pixel coordinates (row 0 = top / V = 1.0, row size-1 = bottom / V = 0.0)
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
    """Compute min 2D XY distance & normalized arc parameter u in [0,1] from every pixel to a polyline."""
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


# ---------------------------------------------------------------------------
# 3. 2K Anatomically-Exact Bare Hand Skin PBR Synthesis (#B17F68)
# ---------------------------------------------------------------------------

def gen_hand_skin_2k(uv_cache_path: Path) -> None:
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

    # Pure vectorized numpy 2x bilinear upsampling (1024 -> 2048)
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

    pos = _upsample_2x_bilinear(pos_lo)
    nrm = _upsample_2x_bilinear(nrm_lo)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    mask_2k = np.repeat(np.repeat(mask_lo, 2, axis=0), 2, axis=1)

    px, py, pz = pos[..., 0], pos[..., 1], pos[..., 2]
    nx, ny, nz = nrm[..., 0], nrm[..., 1], nrm[..., 2]

    # Dorsal vs Palmar anatomical weights
    dorsal = smoothstep(-0.15, 0.35, nz)
    palmar = smoothstep(-0.15, 0.35, -nz)

    print("[tex] Synthesizing 2K silky human dermal pores, transverse knuckle folds & natural palm creases...")
    cell_plateau, pore_pit = worley_skin_cells(SKIN_SIZE, cells=480, seed=409)
    micro_f = fbm(SKIN_SIZE, base_freq=96, octaves=4, seed=421)
    fine_grain = fbm(SKIN_SIZE, base_freq=160, octaves=3, seed=427)
    mottle_macro = fbm(SKIN_SIZE, base_freq=7, octaves=5, seed=433)
    capillary_n = fbm(SKIN_SIZE, base_freq=14, octaves=4, seed=449)
    dust_n = fbm(SKIN_SIZE, base_freq=16, octaves=4, seed=461)
    warp_n = fbm(SKIN_SIZE, base_freq=14, octaves=3, seed=479)
    fine_warp = fbm(SKIN_SIZE, base_freq=32, octaves=3, seed=491)

    # Silky fine human dermal micro-skin (isotropic fine pores + subtle micro-cells, ZERO coarse pebble/stripes!)
    dorsal_micro = cell_plateau * 0.30 + micro_f * 0.42 + fine_grain * 0.28 - pore_pit * 0.14
    # Smooth fine palmar skin grain (ZERO periodic sine stripes!)
    palmar_micro = micro_f * 0.50 + fine_grain * 0.38 + cell_plateau * 0.12

    # Sweet-spot micro-skin height amplitude: fine human pores (std ~12-15), zero coarse leather!
    height = 0.58 + 0.22 * (
        dorsal * dorsal_micro + palmar * palmar_micro + (1.0 - dorsal - palmar) * (0.5 * dorsal_micro + 0.5 * palmar_micro) - 0.5
    )

    # --- Anatomical Feature Masks (exact 3D landmarks!) ---
    knuckle_red = np.zeros((SKIN_SIZE, SKIN_SIZE), dtype=np.float32)
    knuckle_wrinkle_groove = np.zeros((SKIN_SIZE, SKIN_SIZE), dtype=np.float32)
    tendon_ridge = np.zeros((SKIN_SIZE, SKIN_SIZE), dtype=np.float32)
    vein_mask = np.zeros((SKIN_SIZE, SKIN_SIZE), dtype=np.float32)
    crease_groove = np.zeros((SKIN_SIZE, SKIN_SIZE), dtype=np.float32)
    callus_mask = np.zeros((SKIN_SIZE, SKIN_SIZE), dtype=np.float32)
    periungual_warm = np.zeros((SKIN_SIZE, SKIN_SIZE), dtype=np.float32)

    # 1. MCP knuckles (warm ruddy crowns + gentle natural transverse skin folds)
    for fn, mc in lm["mcp_crowns"].items():
        dx = px - float(mc[0])
        dy = py - float(mc[1])
        r2 = (dx / 0.0115) ** 2 + (dy / 0.0098) ** 2
        g = np.exp(-r2) * dorsal
        knuckle_red = np.maximum(knuckle_red, g * 0.88)
        # Subtle gently curved transverse knuckle folds across MCP crown
        dx_arch = dx + 0.18 * (dy * dy) / 0.010 + (fine_warp - 0.5) * 0.0005
        f1 = np.exp(-(((dx_arch - 0.0022) / 0.00085) ** 2))
        f2 = np.exp(-(((dx_arch + 0.0000) / 0.00090) ** 2))
        f3 = np.exp(-(((dx_arch + 0.0024) / 0.00085) ** 2))
        knuckle_wrinkle_groove = np.maximum(
            knuckle_wrinkle_groove, np.maximum(np.maximum(f1 * 0.75, f2), f3 * 0.75) * np.exp(-r2 * 1.55) * dorsal * 0.52
        )

    # 2. PIP / DIP / Thumb IP joints (natural arched TRANSVERSE dorsal folds, ZERO circular bullseye spirals!)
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

        # Natural slightly arched transverse dorsal knuckle folds (3 clean folds on PIP/IP, 2 on DIP; skip Thumb MCP spiral!)
        if not (j["finger"] == "Thumb" and j["kind"] == "MCP"):
            d_env = np.exp(-((along / 0.0052) ** 2 + (lat / 0.0068) ** 2)) * smoothstep(0.42, 0.82, nd)
            # Gentle physiological arch curving subtly distally at center
            along_a = along - 0.0014 * (1.0 - np.clip((lat / 0.0075) ** 2, 0.0, 1.0)) + (fine_warp - 0.5) * 0.00045
            w_c = np.exp(-((along_a / 0.00070) ** 2))
            w_p = np.exp(-(((along_a + 0.0022) / 0.00068) ** 2)) * 0.82
            w_d = np.exp(-(((along_a - 0.0022) / 0.00068) ** 2)) * 0.78
            folds = np.maximum(w_c, np.maximum(w_p, w_d))
            knuckle_wrinkle_groove = np.maximum(knuckle_wrinkle_groove, folds * d_env * 0.85)
        knuckle_red = np.maximum(knuckle_red, np.exp(-((along / 0.0078) ** 2 + (lat / 0.0092) ** 2)) * smoothstep(0.15, 0.72, nd) * 0.72)

        # Palmar natural transverse double-line joint flexion crease
        p_env = np.exp(-((along / 0.0042) ** 2 + (lat / 0.0078) ** 2)) * smoothstep(0.28, 0.76, -nd)
        along_w = along + (fine_warp - 0.5) * 0.00045
        c1 = np.exp(-(((along_w - 0.0011) / 0.00070) ** 2))
        c2 = np.exp(-(((along_w + 0.0011) / 0.00070) ** 2))
        crease_groove = np.maximum(crease_groove, np.maximum(c1, c2 * 0.75) * p_env * 0.78)

    # 3. Dorsal extensor tendons (subtle warm tendon crest highlight)
    for fn, poly in lm["extensor_tendons"].items():
        dt, ut = _polyline_dist_map_xy(px, py, poly)
        env = smoothstep(0.0, 0.14, ut) * (1.0 - smoothstep(0.88, 1.0, ut))
        tendon_ridge = np.maximum(tendon_ridge, np.exp(-((dt / 0.0042) ** 2)) * env * dorsal)

    # 4. Subtle dorsal veins (athletic 30yo male subdermal hint)
    for vpoly in lm["dorsal_veins"]:
        dv, uv = _polyline_dist_map_xy(px, py, vpoly)
        env = smoothstep(0.0, 0.16, uv) * (1.0 - smoothstep(0.84, 1.0, uv))
        vein_mask = np.maximum(vein_mask, np.exp(-((dv / 0.0026) ** 2)) * env * dorsal)

    # 5. Clean anatomical palmar flexion creases (life / head / heart / wrist lines — ZERO periodic palm stripes!)
    for cname, cpoly in lm["palmar_creases"].items():
        dc, uc = _polyline_dist_map_xy(px, py, cpoly)
        dc_w = np.maximum(0.0, dc + (warp_n - 0.5) * 0.0014 + (fine_warp - 0.5) * 0.0006)
        env = smoothstep(0.0, 0.14, uc) * (1.0 - smoothstep(0.86, 1.0, uc))
        sig = 0.00115 if "wrist" not in cname else 0.00095
        strength = 0.88 if "wrist" not in cname else 0.48
        mod = 0.80 + 0.20 * fine_warp
        crease_groove = np.maximum(crease_groove, np.exp(-((dc_w / sig) ** 2)) * env * palmar * strength * mod)

    # 6. Fingertip warmth, periungual redness & recon archer draw/grip calluses
    for fn, ft in lm["fingertips"].items():
        fh = np.array(ft["head"], dtype=np.float32)
        ftail = np.array(ft["tail"], dtype=np.float32)
        ff = np.array(ft["fwd"], dtype=np.float32)
        fu = np.array(ft["up"], dtype=np.float32)
        d_tip = np.sqrt((px - ftail[0]) ** 2 + (py - ftail[1]) ** 2 + (pz - ftail[2]) ** 2)
        periungual_warm = np.maximum(periungual_warm, np.exp(-((d_tip / 0.0155) ** 2)))
        if fn in ("Index", "Middle", "Ring"):
            mid_pad = fh + ff * (ft["length"] * 0.62) - fu * 0.005
            d_pad = np.sqrt((px - mid_pad[0]) ** 2 + (py - mid_pad[1]) ** 2 + (pz - mid_pad[2]) ** 2)
            callus_mask = np.maximum(callus_mask, np.exp(-((d_pad / 0.0095) ** 2)) * palmar * 0.65)

    # Distal palmar MCP archery grip calluses (right below Index/Middle/Ring MCP pads)
    for cy_callus in (-0.028, -0.006, 0.014):
        c_r2 = ((px - 0.858) / 0.0095) ** 2 + ((py - cy_callus) / 0.0085) ** 2
        callus_mask = np.maximum(callus_mask, np.exp(-c_r2) * palmar * 0.80)
    th_cal = np.exp(-(((px - 0.832) / 0.013) ** 2 + ((py + 0.036) / 0.010) ** 2)) * palmar * 0.52
    callus_mask = np.maximum(callus_mask, th_cal)

    # Apply anatomical grooves & subtle vein relief cleanly to heightfield
    height = (
        height
        - knuckle_wrinkle_groove * 0.28
        - crease_groove * 0.36
        + tendon_ridge * 0.12
        + vein_mask * 0.09
        + callus_mask * 0.04
    )
    height = np.clip(height, 0.0, 1.0)

    # --- 2K Albedo (Calibrated to render right at Leo's weathered #B17F68 under AgX - Punchy!) ---
    base_dorsal = np.array([0.632, 0.436, 0.348], dtype=np.float32)   # rich weathered athletic Slavic bronze-tan
    base_palmar = np.array([0.692, 0.502, 0.420], dtype=np.float32)   # warmer slightly paler palm
    ruddy_col = np.array([0.672, 0.376, 0.304], dtype=np.float32)     # warm knuckle / fingertip capillary blush
    tendon_hi = np.array([0.688, 0.498, 0.408], dtype=np.float32)     # subtle taut skin highlight over tendons
    vein_col = np.array([0.365, 0.420, 0.395], dtype=np.float32)      # restrained subdermal dorsal vein undertone
    crease_col = np.array([0.425, 0.280, 0.222], dtype=np.float32)    # natural warm dermal crease shadow
    callus_col = np.array([0.695, 0.535, 0.398], dtype=np.float32)    # authentic yellowish-tan archer callus
    dust_col = np.array([0.415, 0.356, 0.292], dtype=np.float32)      # restrained field-recon trail dust patina

    # Smooth dorsal <-> palmar base tone blend + rich organic skin mottling
    palm_f = smoothstep(-0.30, 0.40, -nz)
    albedo = base_dorsal[None, None, :] * (1.0 - palm_f[..., None]) + base_palmar[None, None, :] * palm_f[..., None]

    # Rich organic mottled dermal tone variation (+/- 8%) + fine capillary texture
    shade = 0.915 + 0.17 * mottle_macro + 0.040 * (micro_f - 0.5)
    albedo = albedo * shade[..., None]

    cap_f = np.clip((capillary_n - 0.42) * 0.42, 0.0, 0.19)
    albedo = albedo * (1.0 - cap_f[..., None]) + ruddy_col[None, None, :] * cap_f[..., None]

    # Knuckle warmth + periungual fingertip capillary blush
    warm_f = np.clip(knuckle_red * 0.40 + periungual_warm * 0.26, 0.0, 0.46)
    albedo = albedo * (1.0 - warm_f[..., None]) + ruddy_col[None, None, :] * warm_f[..., None]

    # Subtle dorsal extensor tendon highlights
    t_f = np.clip(tendon_ridge * 0.24, 0.0, 0.24)
    albedo = albedo * (1.0 - t_f[..., None]) + tendon_hi[None, None, :] * t_f[..., None]

    # Subdermal dorsal veins (11% max — realistic athletic male depth!)
    v_f = np.clip(vein_mask * 0.11, 0.0, 0.11)
    albedo = albedo * (1.0 - v_f[..., None]) + vein_col[None, None, :] * v_f[..., None]

    # Authentic archer palm & fingertip calluses
    cal_f = np.clip(callus_mask * 0.36, 0.0, 0.36)
    albedo = albedo * (1.0 - cal_f[..., None]) + callus_col[None, None, :] * cal_f[..., None]

    # Natural crease shading (reinforcing crisp normal map + 3D sculpt!)
    cr_f = np.clip(crease_groove * 0.24 + knuckle_wrinkle_groove * 0.16, 0.0, 0.30)
    albedo = albedo * (1.0 - cr_f[..., None]) + crease_col[None, None, :] * cr_f[..., None]

    # Realistic field-recon trail dust patina (softly settled in palm creases, knuckles & fingertips)
    dust_patina = (
        np.clip((dust_n - 0.54) * 0.70, 0.0, 0.17) * (0.40 + 0.60 * palmar)
        + crease_groove * 0.08
        + knuckle_wrinkle_groove * 0.05
        + periungual_warm * np.clip((dust_n - 0.50) * 0.46, 0.0, 0.11)
    )
    dust_patina = np.clip(dust_patina, 0.0, 0.21)
    albedo = albedo * (1.0 - dust_patina[..., None]) + dust_col[None, None, :] * dust_patina[..., None]

    # Subtle pore micro-occlusion on dorsal skin
    albedo *= (1.0 - pore_pit * dorsal * 0.032)[..., None]
    albedo = np.clip(albedo, 0.16, 0.85)

    # --- 2K Roughness (Strictly clamped inside [0.42, 0.65] per brief!) ---
    rough = (
        0.51
        + 0.07 * (mottle_macro - 0.5)
        - 0.055 * knuckle_red
        - 0.035 * tendon_ridge
        - 0.035 * periungual_warm
        + 0.085 * callus_mask
        + 0.095 * dust_patina * 2.8
        + 0.060 * crease_groove
        + 0.040 * knuckle_wrinkle_groove
        - 0.025 * (micro_f - 0.5)
    )
    rough = np.clip(rough, 0.42, 0.65).astype(np.float32)

    # Dilate albedo, height, and roughness smoothly across UV island borders BEFORE normal computation
    albedo = dilate_uv_margins(albedo, mask_2k, iters=28)
    height = dilate_uv_margins(height, mask_2k, iters=28)
    rough = dilate_uv_margins(rough, mask_2k, iters=28)

    # Balanced silky photorealistic OpenGL +Y normal map (mean_B ~= 253, std ~= 11-15 — zero flat skin, zero stucco!)
    normal = height_to_normal_opengl(height, strength=9.5)

    save_png(albedo, OUT_DIR / "hand_skin_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "hand_skin_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "hand_skin_roughness.png", "Non-Color")


# ---------------------------------------------------------------------------
# 4. 1K Parametric UV-Mapped Masculine Keratin Fingernails
# ---------------------------------------------------------------------------

def gen_nail_keratin_1k() -> None:
    """Parametric [0,1]x[0,1] nail plate textures (u=width, v=0 cuticle -> v=1 free edge)."""
    v_lin = np.linspace(1.0, 0.0, NAIL_SIZE, dtype=np.float32)
    u_lin = np.linspace(0.0, 1.0, NAIL_SIZE, dtype=np.float32)
    uu, vv = np.meshgrid(u_lin, v_lin, indexing="xy")

    u_c = (uu - 0.5) * 2.0  # -1..+1 across width
    micro = fbm(NAIL_SIZE, base_freq=24, octaves=4, seed=701)
    fine_var = fbm(NAIL_SIZE, base_freq=10, octaves=3, seed=719)

    # Fine longitudinal keratin growth striations running along V (cuticle -> tip)
    ridge_1d = fbm(NAIL_SIZE, base_freq=64, octaves=3, seed=733)[0:1, :]
    ridge_2d = value_noise(NAIL_SIZE, 96, seed=743)
    striations = ridge_1d * 0.65 + ridge_2d * 0.35

    # 1. Subtle natural crescent lunula at proximal nail base (v in [0.02..0.22], arched with u_c)
    lunula_arch = 0.21 - 0.13 * (u_c * u_c)
    lunula_mask = (1.0 - smoothstep(lunula_arch - 0.075, lunula_arch + 0.060, vv)) * smoothstep(0.0, 0.06, vv)

    # 2. Clean short masculine trimmed pale ivory free edge (v in [0.87..1.0], curved smile line)
    smile_line = 0.875 + 0.040 * (u_c * u_c)
    free_edge_mask = smoothstep(smile_line - 0.040, smile_line + 0.028, vv)

    # 3. Subtle lateral nail fold / cuticle periungual warmth & shadow
    side_shadow = smoothstep(0.72, 1.0, np.abs(u_c))
    cuticle_shadow = 1.0 - smoothstep(0.0, 0.12, vv)

    # Warm natural masculine keratin palette harmonizing closely with Leo's weathered #B17F68 skin!
    nail_bed_col = np.array([0.655, 0.462, 0.392], dtype=np.float32)    # natural translucent pink-tan bed
    lunula_col = np.array([0.790, 0.695, 0.625], dtype=np.float32)      # soft natural pale half-moon (not chalk white!)
    free_edge_col = np.array([0.785, 0.725, 0.648], dtype=np.float32)   # natural weathered warm-ivory free edge
    tip_patina = np.array([0.560, 0.485, 0.415], dtype=np.float32)      # faint field wear along trimmed rim
    fold_col = np.array([0.485, 0.325, 0.270], dtype=np.float32)        # subtle lateral sulcus grounding

    albedo = nail_bed_col[None, None, :] * (0.93 + 0.12 * fine_var + 0.05 * (striations - 0.5))[..., None]
    albedo = albedo * (1.0 - lunula_mask[..., None] * 0.46) + lunula_col[None, None, :] * (lunula_mask[..., None] * 0.46)
    albedo = albedo * (1.0 - free_edge_mask[..., None] * 0.76) + free_edge_col[None, None, :] * (free_edge_mask[..., None] * 0.76)

    # Faint realistic field wear along the outermost free rim
    edge_wear = smoothstep(0.93, 1.0, vv) * (0.28 + 0.55 * fine_var)
    albedo = albedo * (1.0 - edge_wear[..., None] * 0.38) + tip_patina[None, None, :] * (edge_wear[..., None] * 0.38)

    # Subtle sulcus darkening near lateral & cuticle rims so nails seat organically into nail folds
    sulcus = np.clip(side_shadow * 0.38 + cuticle_shadow * 0.30, 0.0, 0.45)
    albedo = albedo * (1.0 - sulcus[..., None]) + fold_col[None, None, :] * sulcus[..., None]
    albedo = np.clip(albedo, 0.22, 0.86)

    # Keratin heightfield -> subtle longitudinal ridges (OpenGL +Y normal)
    height = striations * 0.68 + micro * 0.32 - cuticle_shadow * 0.20
    normal = height_to_normal_opengl(height, strength=3.2)

    # Roughness strictly in [0.24, 0.32] per brief spec (satin natural male keratin!)
    rough = (
        0.268
        + 0.025 * (micro - 0.5)
        + 0.026 * free_edge_mask
        + 0.028 * cuticle_shadow
        + 0.016 * side_shadow
        - 0.014 * (striations - 0.5)
    )
    rough = np.clip(rough, 0.24, 0.32).astype(np.float32)

    save_png(albedo, OUT_DIR / "nail_keratin_albedo.png", "sRGB")
    save_png(normal, OUT_DIR / "nail_keratin_normal.png", "Non-Color")
    save_png(rough, OUT_DIR / "nail_keratin_roughness.png", "Non-Color")


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--uv-cache", default="/tmp/leo_hands_uv_cache.npz", help="Path to UV surface cache NPZ")
    args = ap.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gen_hand_skin_2k(Path(args.uv_cache))
    gen_nail_keratin_1k()
    print(f"[tex] Done — generated 6 PBR textures (2K skin + 1K keratin nails) in {OUT_DIR}")


if __name__ == "__main__":
    main()
