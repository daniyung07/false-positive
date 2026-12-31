"""Generate PBR textures (albedo, OpenGL +Y normal, roughness >= 0.047) for Clara Reyes 02_scrubs_labcoat_arms.

Run via Blender 5.3.1 bundled python (has numpy 2.3.4):
  /home/antigravity/tools/blender5/blender --background --python generate_textures.py

Reads optional 2D masks from textures/{reyes_stencil_mask,tattoo_right_ink}.png
(produced by `python3 gen_graphic_art.py`).
"""

from __future__ import annotations

import math
from pathlib import Path

import bpy
import numpy as np

PART_DIR = Path(__file__).resolve().parent
TEX_DIR = PART_DIR / "textures"
TEX_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Fast deterministic numpy helpers
# ---------------------------------------------------------------------------

def _hash2(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    h = (ix.astype(np.uint64) * np.uint64(374761393)
         + iy.astype(np.uint64) * np.uint64(668265263)
         + np.uint64(seed * 1442695041))
    h = (h ^ (h >> np.uint64(13))) * np.uint64(1274126177)
    h = h ^ (h >> np.uint64(16))
    return (h & np.uint64(0xFFFFFF)).astype(np.float32) / float(0x1000000)


def value_noise_tileable(h: int, w: int, fy: int, fx: int, seed: int = 0) -> np.ndarray:
    """Periodic 2D smoothstep value noise in [0, 1]."""
    ys = np.linspace(0.0, fy, h, endpoint=False, dtype=np.float32)
    xs = np.linspace(0.0, fx, w, endpoint=False, dtype=np.float32)
    iy = np.floor(ys).astype(np.int64)
    ix = np.floor(xs).astype(np.int64)
    ty = ys - iy
    tx = xs - ix
    sy = ty * ty * (3.0 - 2.0 * ty)
    sx = tx * tx * (3.0 - 2.0 * tx)
    iy0 = (iy % fy)[:, None]
    iy1 = ((iy + 1) % fy)[:, None]
    ix0 = (ix % fx)[None, :]
    ix1 = ((ix + 1) % fx)[None, :]
    v00 = _hash2(ix0, iy0, seed)
    v10 = _hash2(ix1, iy0, seed)
    v01 = _hash2(ix0, iy1, seed)
    v11 = _hash2(ix1, iy1, seed)
    a = v00 + (v10 - v00) * sx[None, :]
    b = v01 + (v11 - v01) * sx[None, :]
    return a + (b - a) * sy[:, None]


def fbm_tileable(h: int, w: int, base_fy: int, base_fx: int, octaves: int = 4, seed: int = 1) -> np.ndarray:
    out = np.zeros((h, w), dtype=np.float32)
    amp = 0.5
    norm = 0.0
    for k in range(octaves):
        mul = 2 ** k
        out += amp * value_noise_tileable(h, w, base_fy * mul, base_fx * mul, seed + k * 37)
        norm += amp
        amp *= 0.5
    return out / max(1e-6, norm)


def twill_height(h: int, w: int, freq: int = 192, warp_amp: float = 0.25) -> np.ndarray:
    """Realistic 2x2 diagonal cotton/poly twill micro-weave heightfield in [0, 1]."""
    ys = np.arange(h, dtype=np.float32)[:, None] / float(h)
    xs = np.arange(w, dtype=np.float32)[None, :] / float(w)
    warp = 0.5 + 0.5 * np.sin(2.0 * math.pi * (xs * freq))
    weft = 0.5 + 0.5 * np.sin(2.0 * math.pi * (ys * freq))
    diag = 0.5 + 0.5 * np.sin(2.0 * math.pi * ((xs + ys) * (freq * 0.5)))
    diag2 = 0.5 + 0.5 * np.cos(2.0 * math.pi * ((xs * freq) - (ys * freq * 0.5)))
    weave = 0.42 * diag + 0.24 * warp + 0.20 * weft + 0.14 * diag2
    micro = value_noise_tileable(h, w, min(256, freq), min(256, freq), seed=91)
    return np.clip(weave * (1.0 - warp_amp) + micro * warp_amp, 0.0, 1.0)


def height_to_normal_gl(height: np.ndarray, strength: float = 2.0, wrap_x: bool = True, wrap_y: bool = True) -> np.ndarray:
    """Convert [0,1] heightmap (row 0 = top / v=1) to OpenGL +Y tangent-space RGB normal [0,1]."""
    if wrap_x:
        dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    else:
        dx = np.zeros_like(height)
        dx[:, 1:-1] = (height[:, 2:] - height[:, :-2]) * 0.5 * strength
        dx[:, 0] = (height[:, 1] - height[:, 0]) * strength
        dx[:, -1] = (height[:, -1] - height[:, -2]) * strength

    # Row 0 is top (v=1), so +V is moving UP (row index decreasing)
    if wrap_y:
        dy = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) * 0.5 * strength
    else:
        dy = np.zeros_like(height)
        dy[1:-1, :] = (height[:-2, :] - height[2:, :]) * 0.5 * strength
        dy[0, :] = (height[0, :] - height[1, :]) * strength
        dy[-1, :] = (height[-2, :] - height[-1, :]) * strength

    nx = -dx
    ny = -dy
    nz = np.ones_like(height)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([(nx * inv_len) * 0.5 + 0.5, (ny * inv_len) * 0.5 + 0.5, (nz * inv_len) * 0.5 + 0.5], axis=-1)
    return np.clip(rgb, 0.0, 1.0)


def _save_png(path: Path, arr: np.ndarray, is_srgb: bool = True) -> None:
    """Write float32 [0,1] array (row 0 = TOP of image!) to PNG via bpy.data.images (row 0 = BOTTOM)."""
    h, w = arr.shape[:2]
    if arr.ndim == 2:
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[:, :, 0] = arr
        rgba[:, :, 1] = arr
        rgba[:, :, 2] = arr
    elif arr.shape[2] == 3:
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[:, :, :3] = arr
    else:
        rgba = arr.astype(np.float32)
    # Flip vertically because Blender image pixels start at bottom-left
    flipped = np.ascontiguousarray(rgba[::-1, :, :])
    img = bpy.data.images.new(name=path.stem, width=w, height=h, alpha=False, float_buffer=False)
    img.colorspace_settings.name = "sRGB" if is_srgb else "Non-Color"
    img.pixels.foreach_set(flipped.ravel())
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    print(f"[generate_textures] Wrote {path.name} ({w}x{h}, {'sRGB' if is_srgb else 'Non-Color'})")


def _load_gray_mask(path: Path, h: int, w: int) -> np.ndarray:
    """Load PNG mask to float32 [0,1] (row 0 = TOP of image!)."""
    if not path.exists():
        print(f"[generate_textures] WARN: missing mask {path}, using zeros")
        return np.zeros((h, w), dtype=np.float32)
    img = bpy.data.images.load(str(path), check_existing=False)
    img.colorspace_settings.name = "Non-Color"
    buf = np.empty(img.size[0] * img.size[1] * img.channels, dtype=np.float32)
    img.pixels.foreach_get(buf)
    ih, iw, ch = img.size[1], img.size[0], img.channels
    arr = buf.reshape((ih, iw, ch))[:, :, 0][::-1, :]  # flip so row 0 = TOP
    bpy.data.images.remove(img)
    if (ih, iw) != (h, w):
        ys = np.clip((np.linspace(0, ih - 1, h)).astype(np.int32), 0, ih - 1)
        xs = np.clip((np.linspace(0, iw - 1, w)).astype(np.int32), 0, iw - 1)
        return arr[ys[:, None], xs[None, :]].astype(np.float32)
    return arr.astype(np.float32)


def _hex_srgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def _gauss_blob(uu: np.ndarray, vv: np.ndarray, cu: float, cv: float, su: float, sv: float, wrap_u: bool = False) -> np.ndarray:
    du = uu - cu
    if wrap_u:
        du = ((du + 0.5) % 1.0) - 0.5
    dv = vv - cv
    return np.exp(-0.5 * ((du / su) ** 2 + (dv / sv) ** 2)).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Weathered Teal V-Neck Scrubs (1024x1024)
# ---------------------------------------------------------------------------

def gen_scrubs_teal() -> None:
    s = 1024
    yy = np.linspace(1.0, 0.0, s, dtype=np.float32)[:, None]  # v=1 top, v=0 bottom hem
    xx = np.linspace(0.0, 1.0, s, dtype=np.float32)[None, :]
    uu = np.broadcast_to(xx, (s, s))
    vv = np.broadcast_to(yy, (s, s))

    base = _hex_srgb("#365157")  # blueprint scrubs_teal
    tw = twill_height(s, s, freq=180, warp_amp=0.22)
    m_grime = fbm_tileable(s, s, 6, 6, octaves=5, seed=11)
    m_fine = fbm_tileable(s, s, 24, 24, octaves=3, seed=29)

    # Color modulation (weathered cotton twill)
    alb = base[None, None, :] * (0.86 + 0.24 * m_grime[:, :, None] + 0.06 * (tw[:, :, None] - 0.5))

    # Sweat / grime darkening near lower hem (v < 0.26) and neckline edge
    hem_mud = np.clip((0.28 - vv) / 0.28, 0.0, 1.0) ** 1.6 * (0.35 + 0.65 * m_grime)
    dirt_col = np.array([0.11, 0.10, 0.085], dtype=np.float32)
    alb = alb * (1.0 - 0.50 * hem_mud[:, :, None]) + dirt_col * (0.50 * hem_mud[:, :, None])

    # Dried blood/mud smudge on center-front lower scrub hem (matching refs/front.jpg!)
    # Scrub UV puts front center at u=0.50, lower hem v=0.0..0.28
    smudge = (
        0.85 * _gauss_blob(uu, vv, 0.48, 0.10, 0.09, 0.11, wrap_u=True)
        + 0.60 * _gauss_blob(uu, vv, 0.57, 0.05, 0.07, 0.06, wrap_u=True)
    ) * np.clip((m_fine - 0.30) * 2.1, 0.0, 1.0)
    blood_dark = np.array([0.16, 0.085, 0.070], dtype=np.float32)
    alb = alb * (1.0 - 0.65 * smudge[:, :, None]) + blood_dark * (0.65 * smudge[:, :, None])

    # Fray edge darkening at bottom 2.5%
    fray = np.clip((0.025 - vv) / 0.025, 0.0, 1.0) * (0.55 + 0.45 * m_fine)
    alb *= (1.0 - 0.38 * fray[:, :, None])

    rough = np.clip(0.84 + 0.09 * m_grime - 0.14 * smudge + 0.04 * (0.5 - tw), 0.72, 0.96)
    hmap = np.clip(0.65 * tw + 0.35 * m_fine, 0.0, 1.0)
    nrm = height_to_normal_gl(hmap, strength=2.6)

    _save_png(TEX_DIR / "scrubs_teal_albedo.png", np.clip(alb, 0.0, 1.0), is_srgb=True)
    _save_png(TEX_DIR / "scrubs_teal_roughness.png", rough, is_srgb=False)
    _save_png(TEX_DIR / "scrubs_teal_normal.png", nrm, is_srgb=False)


# ---------------------------------------------------------------------------
# 2. Blood-Stained Frayed White Lab Coat Body Atlas (2048x2048)
# ---------------------------------------------------------------------------

def _splatter_field(
    uu: np.ndarray,
    vv: np.ndarray,
    m_hi: np.ndarray,
    m_med: np.ndarray,
    centers: list[tuple[float, float, float, float, float]],
    warp_u: np.ndarray | None = None,
    warp_v: np.ndarray | None = None,
) -> np.ndarray:
    """Domain-warped irregular dried-blood smear + frayed edge splatter field (zero round blobs!)."""
    acc = np.zeros_like(uu)
    wu = (m_med - 0.5) * 0.085 + (m_hi - 0.5) * 0.040 if warp_u is None else warp_u
    wv = (m_med - 0.5) * 0.115 + (m_hi - 0.5) * 0.055 if warp_v is None else warp_v
    uw = uu + wu
    vw = vv + wv
    for cu, cv, su, sv, amp in centers:
        g = _gauss_blob(uw, vw, cu, cv, su, sv, wrap_u=True)
        # Organic streaky breakup using multi-frequency interference
        breakup = np.clip((m_med * 0.55 + m_hi * 0.45) * 1.65 - 0.32, 0.0, 1.0)
        edge = np.clip((g * breakup - 0.14) * 2.8, 0.0, 1.0) ** 1.15
        acc = np.maximum(acc, edge * amp)
    return np.clip(acc, 0.0, 1.0)


def gen_labcoat_body() -> None:
    """2048x2048 coat shell atlas:
      u=0.0 RIGHT front edge (-X,-Y) -> u=0.25 RIGHT flank (-X) -> u=0.50 BACK center vent (+Y)
      -> u=0.75 LEFT flank (+X) -> u=1.0 LEFT front edge (+X,-Y)
      v=0.0 ragged bottom hem (Z=0.56) -> v=1.0 collar/shoulders (Z=1.44).
    """
    s = 2048
    yy = np.linspace(1.0, 0.0, s, dtype=np.float32)[:, None]  # v=1 top, v=0 bottom
    xx = np.linspace(0.0, 1.0, s, dtype=np.float32)[None, :]
    uu = np.broadcast_to(xx, (s, s))
    vv = np.broadcast_to(yy, (s, s))

    base = _hex_srgb("#D0CDC4")  # blueprint labcoat_white_weathered
    blood_rust = _hex_srgb("#654D40")  # blueprint labcoat_blood_rust
    blood_crimson = np.array([0.31, 0.095, 0.075], dtype=np.float32)  # oxidized dried rust-crimson variance
    blood_clot = np.array([0.16, 0.048, 0.040], dtype=np.float32)     # deep coagulated streaks
    mud_col = np.array([0.36, 0.315, 0.27], dtype=np.float32)
    soot_col = np.array([0.25, 0.24, 0.22], dtype=np.float32)

    tw = twill_height(s, s, freq=320, warp_amp=0.20)
    m_big = fbm_tileable(s, s, 4, 4, octaves=4, seed=101)
    m_med = fbm_tileable(s, s, 10, 10, octaves=5, seed=203)
    m_hi = fbm_tileable(s, s, 28, 28, octaves=4, seed=307)
    m_micro = fbm_tileable(s, s, 64, 64, octaves=3, seed=359)
    # Domain-warp channels for streaky vertical drag marks (no oval symmetry!)
    m_warp_u = (fbm_tileable(s, s, 7, 14, octaves=4, seed=389) - 0.5) * 0.11 + (m_hi - 0.5) * 0.035
    m_warp_v = (fbm_tileable(s, s, 14, 7, octaves=4, seed=397) - 0.5) * 0.13 + (m_hi - 0.5) * 0.055

    # Soiled off-white cotton base (subtle warm yellowing & fabric mottling, stays clearly OFF-WHITE!)
    alb = base[None, None, :] * (0.87 + 0.16 * m_big[:, :, None] + 0.07 * (m_med[:, :, None] - 0.5) + 0.04 * (tw[:, :, None] - 0.5))

    # Rising subtle road-grime gradient along bottom 30% + fine vertical drag streaks (keeps coat readable off-white!)
    hem_mud = np.clip((0.30 - vv) / 0.30, 0.0, 1.0) ** 1.65 * (0.18 + 0.85 * m_med)
    streak_n = value_noise_tileable(s, s, 5, 36, seed=411)
    streak_n2 = value_noise_tileable(s, s, 11, 72, seed=431)
    streaks = (
        np.clip((0.48 - vv) / 0.48, 0.0, 1.0) ** 1.9
        * np.clip((streak_n * 0.65 + streak_n2 * 0.35 - 0.46) * 2.4, 0.0, 1.0)
        * 0.46
    )
    grime = np.clip(hem_mud * 0.44 + streaks * 0.46 + np.clip((m_big - 0.60) * 0.55, 0.0, 0.18), 0.0, 0.68)
    alb = alb * (1.0 - grime[:, :, None] * 0.56) + mud_col * (grime[:, :, None] * 0.56)

    # Upper shoulder/lapel grime & soot scuffs
    upper_wear = np.clip((vv - 0.72) / 0.28, 0.0, 1.0) * np.clip((m_med - 0.38) * 1.4, 0.0, 0.42)
    alb = alb * (1.0 - upper_wear[:, :, None] * 0.38) + soot_col * (upper_wear[:, :, None] * 0.38)

    # Dried rust-crimson blood smears & splatters (domain-warped, irregular wispy streaks, NO boxy vertical stripes!)
    blood_outer = _splatter_field(
        uu, vv, m_hi, m_med,
        [
            (0.09, 0.12, 0.045, 0.085, 0.76),  # front right lower skirt
            (0.18, 0.19, 0.038, 0.075, 0.58),  # front right thigh drag
            (0.88, 0.12, 0.062, 0.115, 0.88),  # front left skirt smear (refs/front.jpg!)
            (0.79, 0.22, 0.040, 0.085, 0.58),  # front left outer flank wipe
            (0.40, 0.14, 0.068, 0.125, 0.86),  # back right heavy smear (refs/back.jpg!)
            (0.35, 0.26, 0.034, 0.072, 0.62),  # back right tear stain
            (0.58, 0.10, 0.052, 0.092, 0.72),  # back left hem splatter
            (0.66, 0.19, 0.036, 0.062, 0.50),  # back left flank streak
            (0.16, 0.40, 0.028, 0.048, 0.40),  # right hip pocket rim smudge
            (0.27, 0.77, 0.026, 0.042, 0.34),  # right shoulder scuff
            (0.73, 0.79, 0.028, 0.042, 0.36),  # left shoulder scuff
        ],
        warp_u=m_warp_u * 1.45,
        warp_v=m_warp_v * 1.35,
    )
    # Fine crisp splatter droplets radiating organically in lower skirt + right pocket zone
    sp_n1 = value_noise_tileable(s, s, 96, 96, seed=521)
    sp_n2 = value_noise_tileable(s, s, 192, 192, seed=547)
    drop_zone = np.clip((0.46 - vv) / 0.46, 0.0, 1.0) * (0.25 + 0.75 * m_big)
    drop_zone = np.maximum(drop_zone, _gauss_blob(uu, vv, 0.17, 0.38, 0.08, 0.11, wrap_u=True) * 0.6)
    drops = np.clip(((sp_n1 * 0.55 + sp_n2 * 0.45) - 0.76) * 14.0, 0.0, 1.0) * drop_zone
    # Sharp directional blood smear scratches (diagonal)
    diag_n = value_noise_tileable(s, s, 18, 84, seed=577)
    diag_mask = np.clip((0.36 - vv) / 0.36, 0.0, 1.0) * np.clip((diag_n - 0.69) * 5.0, 0.0, 1.0) * np.clip((m_med - 0.42) * 2.2, 0.0, 1.0)

    blood_mask = np.clip(np.maximum.reduce([blood_outer, drops * 0.85, diag_mask * 0.68]), 0.0, 1.0)
    blood_mid = np.clip((blood_mask - 0.30) * 1.9, 0.0, 1.0) * np.clip(0.35 + 0.9 * m_micro, 0.0, 1.0)
    blood_core = np.clip((blood_mask - 0.62) * 2.5, 0.0, 1.0) * np.clip(0.45 + 0.8 * m_hi, 0.0, 1.0)

    alb = alb * (1.0 - blood_mask[:, :, None] * 0.58) + blood_rust[None, None, :] * (blood_mask[:, :, None] * 0.58)
    alb = alb * (1.0 - blood_mid[:, :, None] * 0.54) + blood_crimson[None, None, :] * (blood_mid[:, :, None] * 0.54)
    alb = alb * (1.0 - blood_core[:, :, None] * 0.58) + blood_clot[None, None, :] * (blood_core[:, :, None] * 0.58)

    # Dark frayed/wet hem band right at v=0..0.028 + crisp rear vent shadow along u=0.50 (v < 0.38)
    fray = np.clip((0.028 - vv) / 0.028, 0.0, 1.0) * (0.45 + 0.55 * m_micro)
    vent_ao = np.exp(-0.5 * ((uu - 0.50) / 0.006) ** 2) * np.clip((0.39 - vv) / 0.04, 0.0, 1.0)
    alb *= (1.0 - 0.34 * fray[:, :, None]) * (1.0 - 0.28 * vent_ao[:, :, None])

    # Matte cotton roughness (0.84..0.95), dried coagulated blood slightly smoother (0.62..0.74)
    rough = np.clip(0.88 + 0.06 * m_med - 0.22 * blood_core - 0.08 * blood_mask + 0.03 * (0.5 - tw), 0.62, 0.96)
    hmap = np.clip(0.70 * tw + 0.20 * m_hi + 0.10 * (1.0 - fray), 0.0, 1.0)
    nrm = height_to_normal_gl(hmap, strength=2.4)

    _save_png(TEX_DIR / "labcoat_body_albedo.png", np.clip(alb, 0.0, 1.0), is_srgb=True)
    _save_png(TEX_DIR / "labcoat_body_roughness.png", rough, is_srgb=False)
    _save_png(TEX_DIR / "labcoat_body_normal.png", nrm, is_srgb=False)


def gen_labcoat_pocket_and_lapel() -> None:
    """1024x1024 matching soiled off-white twill for pockets & notched lapels."""
    s = 1024
    yy = np.linspace(1.0, 0.0, s, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, s, dtype=np.float32)[None, :]
    uu = np.broadcast_to(xx, (s, s))
    vv = np.broadcast_to(yy, (s, s))

    base = _hex_srgb("#D0CDC4")
    mud = np.array([0.36, 0.315, 0.27], dtype=np.float32)
    rust = _hex_srgb("#654D40")
    clot = np.array([0.22, 0.10, 0.08], dtype=np.float32)
    tw = twill_height(s, s, freq=180, warp_amp=0.22)
    m_big = fbm_tileable(s, s, 4, 4, octaves=4, seed=599)
    m_med = fbm_tileable(s, s, 10, 10, octaves=5, seed=601)
    m_hi = fbm_tileable(s, s, 28, 28, octaves=4, seed=613)
    wu = (fbm_tileable(s, s, 6, 12, octaves=4, seed=617) - 0.5) * 0.16
    wv = (fbm_tileable(s, s, 12, 6, octaves=4, seed=619) - 0.5) * 0.18

    alb = base[None, None, :] * (0.87 + 0.17 * m_big[:, :, None] + 0.06 * (m_med[:, :, None] - 0.5) + 0.04 * (tw[:, :, None] - 0.5))
    grime = np.clip((0.40 - vv) / 0.40, 0.0, 1.0) ** 1.3 * (0.25 + 0.85 * m_med) * 0.48
    # Top pocket rim handling smudge
    rim_wear = np.exp(-((vv - 0.94) / 0.06) ** 2) * (0.25 + 0.75 * m_big) * 0.32
    alb = alb * (1.0 - (grime + rim_wear)[:, :, None] * 0.65) + mud * ((grime + rim_wear)[:, :, None] * 0.65)

    # Organic streaky blood wipe + fine specks (zero round blobs!)
    streak = _splatter_field(uu, vv, m_hi, m_med, [(0.26, 0.32, 0.10, 0.16, 0.55), (0.76, 0.22, 0.08, 0.12, 0.42)], wu, wv)
    sp = np.clip((value_noise_tileable(s, s, 96, 96, seed=631) - 0.82) * 14.0, 0.0, 1.0) * (0.2 + 0.8 * m_big) * np.clip((0.65 - vv) / 0.65, 0.0, 1.0)
    blood = np.clip(np.maximum(streak * 0.82, sp * 0.68), 0.0, 1.0)
    core = np.clip((blood - 0.50) * 2.2, 0.0, 1.0)
    alb = alb * (1.0 - blood[:, :, None] * 0.58) + rust * (blood[:, :, None] * 0.58)
    alb = alb * (1.0 - core[:, :, None] * 0.52) + clot * (core[:, :, None] * 0.52)

    rough = np.clip(0.88 + 0.06 * m_med - 0.18 * blood, 0.66, 0.96)
    hmap = np.clip(0.68 * tw + 0.32 * m_hi, 0.0, 1.0)
    nrm = height_to_normal_gl(hmap, strength=2.5)

    _save_png(TEX_DIR / "labcoat_pocket_albedo.png", np.clip(alb, 0.0, 1.0), is_srgb=True)
    _save_png(TEX_DIR / "labcoat_pocket_roughness.png", rough, is_srgb=False)
    _save_png(TEX_DIR / "labcoat_pocket_normal.png", nrm, is_srgb=False)


def gen_labcoat_sleeve_and_cuff() -> None:
    """Sleeve 1024x1024 (v=0 shoulder -> v=1 rolled cuff) + Cuff 1024x512 reverse-weave."""
    s = 1024
    yy = np.linspace(1.0, 0.0, s, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, s, dtype=np.float32)[None, :]
    uu = np.broadcast_to(xx, (s, s))
    vv = np.broadcast_to(yy, (s, s))

    base = _hex_srgb("#D0CDC4")
    mud = np.array([0.36, 0.315, 0.27], dtype=np.float32)
    rust = _hex_srgb("#654D40")
    clot = np.array([0.22, 0.10, 0.08], dtype=np.float32)

    tw = twill_height(s, s, freq=184, warp_amp=0.22)
    m_big = fbm_tileable(s, s, 5, 5, octaves=4, seed=701)
    m_med = fbm_tileable(s, s, 12, 12, octaves=4, seed=709)
    m_hi = fbm_tileable(s, s, 32, 32, octaves=3, seed=719)
    wu = (fbm_tileable(s, s, 7, 14, octaves=4, seed=727) - 0.5) * 0.18
    wv = (fbm_tileable(s, s, 14, 7, octaves=4, seed=729) - 0.5) * 0.18

    alb = base[None, None, :] * (0.87 + 0.16 * m_big[:, :, None] + 0.06 * (m_med[:, :, None] - 0.5) + 0.04 * (tw[:, :, None] - 0.5))
    # Subtle fold soil concentrated near elbow/cuff (v > 0.58) & upper shoulder scuff (v < 0.26)
    soil = np.clip((vv - 0.52) / 0.48, 0.0, 1.0) ** 1.4 * (0.20 + 0.80 * m_med) * 0.42
    sh_scuff = np.clip((0.28 - vv) / 0.28, 0.0, 1.0) * np.clip((m_med - 0.40) * 1.6, 0.0, 0.46) * 0.36
    alb = alb * (1.0 - (soil + sh_scuff)[:, :, None]) + mud * (soil + sh_scuff)[:, :, None]

    # Wispy streaky dried rust smears + fine droplets (zero circular stamps!)
    bl_w = _splatter_field(
        uu, vv, m_hi, m_med,
        [
            (0.28, 0.84, 0.075, 0.11, 0.68),
            (0.74, 0.78, 0.065, 0.09, 0.50),
            (0.20, 0.17, 0.068, 0.08, 0.48),
        ],
        wu, wv,
    )
    sp = np.clip((value_noise_tileable(s, s, 112, 112, seed=739) - 0.80) * 14.0, 0.0, 1.0) * np.clip((vv - 0.45) / 0.55, 0.0, 1.0) * (0.25 + 0.75 * m_big)
    bl = np.clip(np.maximum(bl_w * 0.85, sp * 0.78), 0.0, 1.0)
    core = np.clip((bl - 0.48) * 2.2, 0.0, 1.0)
    alb = alb * (1.0 - bl[:, :, None] * 0.62) + rust * (bl[:, :, None] * 0.62)
    alb = alb * (1.0 - core[:, :, None] * 0.52) + clot * (core[:, :, None] * 0.52)

    rough = np.clip(0.87 + 0.06 * m_big - 0.18 * core, 0.64, 0.96)
    hmap = np.clip(0.68 * tw + 0.32 * m_hi, 0.0, 1.0)
    nrm = height_to_normal_gl(hmap, strength=2.4)

    _save_png(TEX_DIR / "labcoat_sleeve_albedo.png", np.clip(alb, 0.0, 1.0), is_srgb=True)
    _save_png(TEX_DIR / "labcoat_sleeve_roughness.png", rough, is_srgb=False)
    _save_png(TEX_DIR / "labcoat_sleeve_normal.png", nrm, is_srgb=False)

    # Cuff reverse-weave lining (1024x512)
    ch, cw = 512, 1024
    cyy = np.linspace(1.0, 0.0, ch, dtype=np.float32)[:, None]
    cxx = np.linspace(0.0, 1.0, cw, dtype=np.float32)[None, :]
    cuu = np.broadcast_to(cxx, (ch, cw))
    cvv = np.broadcast_to(cyy, (ch, cw))

    tw_c = twill_height(ch, cw, freq=160, warp_amp=0.25)
    mc = fbm_tileable(ch, cw, 6, 12, octaves=5, seed=733)
    mch = fbm_tileable(ch, cw, 16, 32, octaves=3, seed=743)
    cuff_base = _hex_srgb("#C6C1B6")  # slightly yellower/dirtier reverse lining
    calb = cuff_base[None, None, :] * (0.86 + 0.18 * mc[:, :, None] + 0.05 * (tw_c[:, :, None] - 0.5))
    edge_dirt = (np.exp(-((cvv - 0.22) / 0.14) ** 2) + np.exp(-((cvv - 0.78) / 0.14) ** 2)) * 0.34 * (0.35 + 0.65 * mch)
    calb = calb * (1.0 - edge_dirt[:, :, None]) + mud * edge_dirt[:, :, None]
    cwu = (fbm_tileable(ch, cw, 6, 12, octaves=3, seed=751) - 0.5) * 0.16
    cwv = (fbm_tileable(ch, cw, 10, 18, octaves=3, seed=757) - 0.5) * 0.24
    cbl = _splatter_field(cuu, cvv, mch, mc, [(0.30, 0.52, 0.075, 0.18, 0.52), (0.76, 0.36, 0.065, 0.16, 0.44)], cwu, cwv)
    csp = np.clip((value_noise_tileable(ch, cw, 48, 96, seed=761) - 0.80) * 14.0, 0.0, 1.0) * (0.25 + 0.75 * mc)
    cbl_all = np.clip(np.maximum(cbl * 0.82, csp * 0.62), 0.0, 1.0)
    calb = calb * (1.0 - cbl_all[:, :, None] * 0.56) + rust * (cbl_all[:, :, None] * 0.56)

    crough = np.clip(0.88 + 0.06 * mc - 0.15 * cbl_all, 0.70, 0.96)
    chmap = np.clip(0.68 * tw_c + 0.32 * mch, 0.0, 1.0)
    cnrm = height_to_normal_gl(chmap, strength=2.6)

    _save_png(TEX_DIR / "labcoat_cuff_albedo.png", np.clip(calb, 0.0, 1.0), is_srgb=True)
    _save_png(TEX_DIR / "labcoat_cuff_roughness.png", crough, is_srgb=False)
    _save_png(TEX_DIR / "labcoat_cuff_normal.png", cnrm, is_srgb=False)


# ---------------------------------------------------------------------------
# 3. Yellow 'REYES' Armband (1024x512, RIGHT -X Sleeve ONLY)
# ---------------------------------------------------------------------------

def gen_armband_yellow() -> None:
    h, w = 512, 1024
    yy = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None]  # v=1 proximal/shoulder, v=0 distal/elbow
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]  # u=0.25 -> +Z outer face
    uu = np.broadcast_to(xx, (h, w))
    vv = np.broadcast_to(yy, (h, w))

    base = _hex_srgb("#CBB75C")  # blueprint armband_yellow
    ink_col = np.array([0.075, 0.072, 0.068], dtype=np.float32)
    dirt_col = np.array([0.26, 0.22, 0.15], dtype=np.float32)

    tw = twill_height(h, w, freq=140, warp_amp=0.18)
    m = fbm_tileable(h, w, 6, 12, octaves=4, seed=809)
    mask = _load_gray_mask(TEX_DIR / "reyes_stencil_mask.png", h, w)

    alb = base[None, None, :] * (0.86 + 0.22 * m[:, :, None] + 0.05 * (tw[:, :, None] - 0.5))

    # Top and bottom folded hem stitch grooves (v=0.08 and v=0.92)
    hem_line = (
        np.exp(-((vv - 0.085) / 0.011) ** 2)
        + np.exp(-((vv - 0.915) / 0.011) ** 2)
    )
    dash = (np.sin(2.0 * math.pi * uu * 72.0) > 0.0).astype(np.float32)
    stitch = hem_line * dash
    alb = alb * (1.0 - 0.28 * hem_line[:, :, None]) + np.array([0.82, 0.76, 0.45], dtype=np.float32) * (0.28 * stitch[:, :, None])

    # Velcro overlap seam darkening on underside (u=0.75)
    velcro = np.exp(-0.5 * ((uu - 0.75) / 0.025) ** 2)
    alb *= (1.0 - 0.22 * velcro[:, :, None])

    # Grime / faded dirt edges + subtle speckling
    edge_grime = (np.clip((0.18 - vv) / 0.18, 0.0, 1.0) + np.clip((vv - 0.82) / 0.18, 0.0, 1.0)) * (0.35 + 0.65 * m) * 0.45
    alb = alb * (1.0 - edge_grime[:, :, None]) + dirt_col * edge_grime[:, :, None]

    # Screen-printed distressed black REYES lettering (slight fabric texture bleeds through!)
    ink_f = mask * (0.86 + 0.14 * tw)
    alb = alb * (1.0 - ink_f[:, :, None] * 0.93) + ink_col * (ink_f[:, :, None] * 0.93)

    rough = np.clip(0.79 + 0.09 * m - 0.12 * mask, 0.64, 0.94)
    hmap = np.clip(0.70 * tw + 0.18 * m - 0.22 * hem_line + 0.14 * stitch + 0.08 * mask, 0.0, 1.0)
    nrm = height_to_normal_gl(hmap, strength=2.6)

    _save_png(TEX_DIR / "armband_yellow_albedo.png", np.clip(alb, 0.0, 1.0), is_srgb=True)
    _save_png(TEX_DIR / "armband_yellow_roughness.png", rough, is_srgb=False)
    _save_png(TEX_DIR / "armband_yellow_normal.png", nrm, is_srgb=False)


# ---------------------------------------------------------------------------
# 4. Bare Forearm Skin + RIGHT (-X) Tattoos ONLY (1024x1024)
# ---------------------------------------------------------------------------

def gen_forearm_skins() -> None:
    s = 1024
    yy = np.linspace(1.0, 0.0, s, dtype=np.float32)[:, None]  # v=1 distal wrist, v=0 proximal elbow
    xx = np.linspace(0.0, 1.0, s, dtype=np.float32)[None, :]
    uu = np.broadcast_to(xx, (s, s))
    vv = np.broadcast_to(yy, (s, s))

    skin_base = _hex_srgb("#C39176")  # blueprint skin_warm
    m_tone = fbm_tileable(s, s, 8, 8, octaves=4, seed=907)
    m_pore1 = value_noise_tileable(s, s, 128, 128, seed=919)
    m_pore2 = value_noise_tileable(s, s, 256, 256, seed=937)
    m_vein = fbm_tileable(s, s, 6, 10, octaves=3, seed=953)

    # Subtle subsurface warm-olive skin tone mottling + faint dorsum/ventral tone variation
    dorsal = 0.5 + 0.5 * np.sin(2.0 * math.pi * uu)  # +Z top slightly tanner/warmer
    alb_base = skin_base[None, None, :] * (0.90 + 0.16 * m_tone[:, :, None] + 0.04 * (dorsal[:, :, None] - 0.5))
    # Faint warm redness near elbow/wrist & tiny cool undertone in inner forearm
    inner_cool = np.clip(1.0 - dorsal, 0.0, 1.0) * 0.06
    alb_base[:, :, 0] *= (1.0 - inner_cool * 0.7)
    alb_base[:, :, 2] *= (1.0 + inner_cool * 0.8)

    # Light survival grime smudges & subtle dirt near wrist cuff
    grime = np.clip((m_vein - 0.52) * 1.4, 0.0, 0.35) * (0.4 + 0.6 * np.clip((vv - 0.3) / 0.7, 0.0, 1.0))
    dirt_col = np.array([0.28, 0.23, 0.19], dtype=np.float32)
    alb_clean = alb_base * (1.0 - grime[:, :, None] * 0.55) + dirt_col * (grime[:, :, None] * 0.55)

    # Dual-scale skin pores + subtle forearm crease heightmap (OpenGL +Y normal)
    crease = 0.5 + 0.5 * np.sin(2.0 * math.pi * (vv * 22.0 + 0.4 * m_tone))
    h_skin = np.clip(0.45 * m_pore1 + 0.35 * m_pore2 + 0.12 * m_tone + 0.08 * crease, 0.0, 1.0)
    nrm_skin = height_to_normal_gl(h_skin, strength=1.9)
    rough_skin = np.clip(0.46 + 0.12 * (m_tone - 0.5) + 0.08 * grime + 0.04 * (0.5 - m_pore1), 0.36, 0.66)

    # --- LEFT (+X) Forearm: BARE skin, subtle healed scrape, ZERO TATTOOS ---
    alb_left = alb_clean.copy()
    scrape = _gauss_blob(uu, vv, 0.30, 0.42, 0.045, 0.010, wrap_u=True) * np.clip(m_vein * 1.4, 0.0, 1.0)
    scrape_col = np.array([0.42, 0.21, 0.17], dtype=np.float32)
    alb_left = alb_left * (1.0 - 0.38 * scrape[:, :, None]) + scrape_col * (0.38 * scrape[:, :, None])
    _save_png(TEX_DIR / "forearm_skin_left_albedo.png", np.clip(alb_left, 0.0, 1.0), is_srgb=True)
    _save_png(TEX_DIR / "forearm_skin_left_roughness.png", rough_skin, is_srgb=False)
    _save_png(TEX_DIR / "forearm_skin_left_normal.png", nrm_skin, is_srgb=False)

    # --- RIGHT (-X) Forearm: TATTOOED skin (sub-dermal dark blue-charcoal faded ink) ---
    ink_mask = _load_gray_mask(TEX_DIR / "tattoo_right_ink.png", s, s)
    # Real healed tattoo ink sits under epidermis: warm-muted olive-charcoal blended smoothly through skin pores
    ink_rgb = np.array([0.165, 0.175, 0.172], dtype=np.float32)
    ink_f = np.clip(ink_mask * (0.76 + 0.24 * m_tone) * (0.90 + 0.10 * m_pore2), 0.0, 0.85)
    alb_right = alb_clean * (1.0 - ink_f[:, :, None] * 0.64) + ink_rgb[None, None, :] * (ink_f[:, :, None] * 0.64)
    # Subtle smooth smudge near cuff on right forearm (no blocky noise!)
    cuff_speck = _gauss_blob(uu, vv, 0.58, 0.24, 0.055, 0.045, wrap_u=True) * np.clip((m_tone - 0.44) * 2.2, 0.0, 1.0)
    alb_right = alb_right * (1.0 - 0.28 * cuff_speck[:, :, None]) + np.array([0.28, 0.14, 0.11], dtype=np.float32) * (0.28 * cuff_speck[:, :, None])
    rough_right = np.clip(rough_skin + 0.03 * ink_f, 0.38, 0.68)

    _save_png(TEX_DIR / "forearm_tattoo_right_albedo.png", np.clip(alb_right, 0.0, 1.0), is_srgb=True)
    _save_png(TEX_DIR / "forearm_tattoo_right_roughness.png", rough_right, is_srgb=False)
    _save_png(TEX_DIR / "forearm_tattoo_right_normal.png", nrm_skin, is_srgb=False)


def main() -> None:
    gen_scrubs_teal()
    gen_labcoat_body()
    gen_labcoat_pocket_and_lapel()
    gen_labcoat_sleeve_and_cuff()
    gen_armband_yellow()
    gen_forearm_skins()
    print("[generate_textures] All Wave 2A textures generated successfully.")


if __name__ == "__main__":
    main()
