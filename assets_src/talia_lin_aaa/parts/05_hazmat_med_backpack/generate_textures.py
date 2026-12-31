"""Generate seamless tileable procedural PBR texture sets for 05_hazmat_med_backpack inside Blender 5.3.1 (numpy).

Palette locked to blueprint.json & refs/{back,left_profile}.jpg:
  - cordura_stone_grey_{albedo,roughness,normal}.png   (1024x1024, #B4B4AD warm stone-grey 1000D Cordura)
  - cordura_stone_trim_{albedo,roughness,normal}.png   (512x512,   #96948B piping/binding/elastic cuff)
  - molle_olive_{albedo,roughness,normal}.png          (512x512,   #5E5A4F MIL-W-17337 herringbone webbing)
  - velcro_loop_stone_{albedo,roughness,normal}.png    (512x512,   #8E887B fuzzy matte loop-pile Velcro)
  - zipper_track_{albedo,roughness,normal}.png         (512x512,   #2F2E2A interlocking coil zipper + tape)
  - paracord_olive_{albedo,roughness,normal}.png       (512x512,   #535046 550 paracord diamond braid)
  - hardware_matte_black_{albedo,roughness,normal}.png (512x512,   #21211C molded acetal Fastex polymer)
  - canister_grey_olive_{albedo,roughness,normal}.png  (512x512,   #5B5952 matte HDPE decon canister)

All tangent-space normals strictly OpenGL +Y (mean_B > 180, mean_R/G in [95, 165]).
All roughness maps clamped well above 0.045 linear floor (byte >= 72).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import bpy
import numpy as np


TEX_DIR = Path(__file__).resolve().parent / "textures"
STATS_PATH = Path(__file__).resolve().parent / "_texture_generation_stats.json"
TEX_DIR.mkdir(parents=True, exist_ok=True)


def _save_png(arr_hwc: np.ndarray, filename: str, is_srgb: bool = False) -> Path:
    h, w, c = arr_hwc.shape
    assert c in (3, 4)
    if c == 3:
        rgba = np.concatenate([arr_hwc, np.ones((h, w, 1), dtype=np.float32)], axis=-1)
    else:
        rgba = arr_hwc.astype(np.float32)
    rgba_flip = np.flipud(np.clip(rgba, 0.0, 1.0)).astype(np.float32)
    name = f"_tmp_pack_tex_{filename}"
    old = bpy.data.images.get(name)
    if old is not None:
        bpy.data.images.remove(old)
    img = bpy.data.images.new(name=name, width=w, height=h, alpha=False, float_buffer=False)
    img.colorspace_settings.name = "sRGB" if is_srgb else "Non-Color"
    img.pixels.foreach_set(rgba_flip.ravel())
    out_path = TEX_DIR / filename
    img.filepath_raw = str(out_path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    return out_path


def _height_to_normal_gl(height: np.ndarray, strength: float = 3.5) -> np.ndarray:
    """Periodic heightfield -> OpenGL +Y tangent-space normal map in [0, 1]."""
    h = height.astype(np.float32)
    dhdx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    dhdy = (np.roll(h, 1, axis=0) - np.roll(h, -1, axis=0)) * 0.5 * strength  # OpenGL +Y up
    nx = -dhdx
    ny = -dhdy
    nz = np.ones_like(h)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len
    return np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)


def _tileable_fbm(res: int, seed: int, octaves: list[tuple[int, float]]) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros((res, res), dtype=np.float32)
    amp_sum = 0.0
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    for freq, amp in octaves:
        grid = rng.random((freq, freq), dtype=np.float32)
        gy = yy * (freq / res)
        gx = xx * (freq / res)
        y0 = np.floor(gy).astype(np.int32) % freq
        x0 = np.floor(gx).astype(np.int32) % freq
        y1 = (y0 + 1) % freq
        x1 = (x0 + 1) % freq
        fy = gy - np.floor(gy)
        fx = gx - np.floor(gx)
        sy = fy * fy * (3.0 - 2.0 * fy)
        sx = fx * fx * (3.0 - 2.0 * fx)
        v0 = grid[y0, x0] * (1.0 - sx) + grid[y0, x1] * sx
        v1 = grid[y1, x0] * (1.0 - sx) + grid[y1, x1] * sx
        out += (v0 * (1.0 - sy) + v1 * sy) * amp
        amp_sum += amp
    return out / max(amp_sum, 1e-6)


def _hex_srgb(h: str) -> np.ndarray:
    s = h.lstrip("#")
    return np.array([int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def _clamp_rough_map(r: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(r, max(0.06, lo), min(0.985, hi))[..., None].repeat(3, axis=-1)


def _record(stats: dict, key: str, nrm: np.ndarray, rough: np.ndarray) -> None:
    n255 = nrm * 255.0
    stats[key] = {
        "normal_mean_rgb": [round(float(n255[..., i].mean()), 2) for i in range(3)],
        "normal_std_rgb": [round(float(n255[..., i].std()), 2) for i in range(3)],
        "roughness_min": round(float(rough[..., 0].min()), 4),
        "roughness_max": round(float(rough[..., 0].max()), 4),
    }


def make_cordura_stone_grey(stats: dict, res: int = 1024) -> None:
    """Warm light stone-grey / sage 1000D Cordura ballistic basketweave (#B4B4AD)."""
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = xx / res
    v = yy / res

    # 2x2 ballistic basketweave (~96 yarns across 1024px -> ~10.6px/yarn, clean crisp relief w/ zero moire)
    n_warp = 96.0
    n_weft = 96.0
    cu = (u * n_warp) % 2.0
    cv = (v * n_weft) % 2.0
    in_a = (cu < 1.0) ^ (cv < 1.0)
    fx = (u * n_warp) % 1.0
    fy = (v * n_weft) % 1.0

    warp_h = (np.sin(fx * math.pi) ** 0.72) * (0.76 + 0.24 * np.cos(fy * math.pi))
    weft_h = (np.sin(fy * math.pi) ** 0.72) * (0.76 + 0.24 * np.cos(fx * math.pi))
    warp_ply = 1.0 - 0.16 * np.exp(-((fx - 0.5) * 12.0) ** 2)
    weft_ply = 1.0 - 0.16 * np.exp(-((fy - 0.5) * 12.0) ** 2)
    weave = np.where(in_a, warp_h * warp_ply, weft_h * weft_ply)

    fbm_lo = _tileable_fbm(res, 101, [(4, 0.44), (8, 0.28), (16, 0.16), (32, 0.12)])
    fbm_mid = _tileable_fbm(res, 103, [(48, 0.52), (96, 0.48)])
    # Subtle soft-pack fabric tension / crease ripple
    crease = 0.5 + 0.5 * np.sin((u * 4.0 + v * 2.0 + fbm_lo * 0.65) * 2.0 * math.pi)
    height = np.clip(weave * 0.70 + fbm_mid * 0.14 + fbm_lo * 0.10 + crease * 0.06, 0.0, 1.0)

    base = _hex_srgb("#B4B4AD")
    dirt = _hex_srgb("#78756C")
    hi = _hex_srgb("#C9C7C0")
    ao = 0.78 + 0.26 * weave
    mottle = np.clip((fbm_lo - 0.48) * 1.5, -0.5, 0.5)
    col = base[None, None, :] * ao[..., None]
    dirt_w = np.clip(-mottle * 0.52 + (1.0 - weave) * 0.14, 0.0, 0.44)[..., None]
    hi_w = np.clip(mottle * 0.36 + (crease - 0.5) * 0.12, 0.0, 0.24)[..., None]
    col = col * (1.0 - dirt_w) + dirt[None, None, :] * dirt_w
    col = col * (1.0 - hi_w) + hi[None, None, :] * hi_w
    col *= (0.95 + 0.10 * fbm_mid)[..., None]

    rough = _clamp_rough_map(0.76 + (1.0 - weave) * 0.13 + (fbm_lo - 0.5) * 0.10 + (fbm_mid - 0.5) * 0.05, 0.70, 0.95)
    nrm = _height_to_normal_gl(height, strength=4.6)

    _save_png(col, "cordura_stone_grey_albedo.png", is_srgb=True)
    _save_png(rough, "cordura_stone_grey_roughness.png", is_srgb=False)
    _save_png(nrm, "cordura_stone_grey_normal.png", is_srgb=False)
    _record(stats, "cordura_stone_grey", nrm, rough)


def make_cordura_stone_trim(stats: dict, res: int = 512) -> None:
    """Slightly darker muted stone-grey Cordura binding / seam piping / elastic band (#96948B)."""
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = xx / res
    v = yy / res
    rib = 0.5 + 0.5 * np.sin(v * 2.0 * math.pi * 64.0)
    cross = 0.5 + 0.5 * np.sin(u * 2.0 * math.pi * 32.0)
    fbm = _tileable_fbm(res, 113, [(6, 0.40), (18, 0.35), (48, 0.25)])
    height = np.clip(rib * 0.54 + cross * 0.22 + fbm * 0.24, 0.0, 1.0)

    base = _hex_srgb("#949288")
    dark = _hex_srgb("#66645C")
    col = base[None, None, :] * (0.82 + 0.22 * height)[..., None]
    dw = np.clip((0.50 - fbm) * 0.72, 0.0, 0.38)[..., None]
    col = col * (1.0 - dw) + dark[None, None, :] * dw

    rough = _clamp_rough_map(0.78 + (1.0 - height) * 0.12 + (fbm - 0.5) * 0.08, 0.70, 0.95)
    nrm = _height_to_normal_gl(height, strength=4.2)

    _save_png(col, "cordura_stone_trim_albedo.png", is_srgb=True)
    _save_png(rough, "cordura_stone_trim_roughness.png", is_srgb=False)
    _save_png(nrm, "cordura_stone_trim_normal.png", is_srgb=False)
    _record(stats, "cordura_stone_trim", nrm, rough)


def make_molle_olive(stats: dict, res: int = 512) -> None:
    """Muted olive-drab MIL-W-17337 herringbone/ribbed nylon webbing (#5E5A4F)."""
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = xx / res
    v = yy / res

    rib = 0.5 + 0.5 * np.sin((v * 44.0 + 0.32 * np.sin(u * 2.0 * math.pi * 16.0)) * 2.0 * math.pi)
    herring = 0.5 + 0.5 * np.sin((u * 88.0 + np.abs((v * 8.0) % 2.0 - 1.0) * 5.0) * 2.0 * math.pi)
    edge = np.exp(-((np.minimum(v, 1.0 - v)) * 20.0) ** 2)
    fbm = _tileable_fbm(res, 127, [(8, 0.42), (24, 0.34), (64, 0.24)])
    height = np.clip(rib * 0.48 + herring * 0.30 + edge * 0.14 + fbm * 0.12, 0.0, 1.0)

    base = _hex_srgb("#5E5A4F")
    dark = _hex_srgb("#3C3A31")
    dust = _hex_srgb("#787366")
    col = base[None, None, :] * (0.80 + 0.26 * height)[..., None]
    dw = np.clip((0.50 - fbm) * 0.85, 0.0, 0.40)[..., None]
    uw = np.clip((fbm - 0.62) * 0.65, 0.0, 0.22)[..., None]
    col = col * (1.0 - dw) + dark[None, None, :] * dw
    col = col * (1.0 - uw) + dust[None, None, :] * uw

    rough = _clamp_rough_map(0.73 + (1.0 - height) * 0.15 + (fbm - 0.5) * 0.09, 0.66, 0.94)
    nrm = _height_to_normal_gl(height, strength=5.0)

    _save_png(col, "molle_olive_albedo.png", is_srgb=True)
    _save_png(rough, "molle_olive_roughness.png", is_srgb=False)
    _save_png(nrm, "molle_olive_normal.png", is_srgb=False)
    _record(stats, "molle_olive", nrm, rough)


def make_velcro_loop_stone(stats: dict, res: int = 512) -> None:
    """Fuzzy matte loop-pile Velcro patch panel (#8E887B matching refs/back.jpg)."""
    fbm_lo = _tileable_fbm(res, 131, [(8, 0.40), (24, 0.35), (64, 0.25)])
    rng = np.random.default_rng(137)
    pile = rng.random((res, res), dtype=np.float32)
    # Soft loop tufts + fine isotropic micro-fuzzy texture
    for _ in range(2):
        pile = (
            pile * 2.0
            + np.roll(pile, 1, 0)
            + np.roll(pile, -1, 0)
            + np.roll(pile, 1, 1)
            + np.roll(pile, -1, 1)
        ) / 6.0
    # Faint horizontal nap bias common in tactical hook-and-loop loop panels
    yy, _ = np.mgrid[0:res, 0:res].astype(np.float32)
    nap = 0.5 + 0.5 * np.sin((yy / res) * 2.0 * math.pi * 72.0)
    height = np.clip(pile * 0.64 + fbm_lo * 0.24 + nap * 0.12, 0.0, 1.0)

    base = _hex_srgb("#8E887B")
    col = base[None, None, :] * (0.76 + 0.34 * height)[..., None]
    rough = _clamp_rough_map(0.90 + (1.0 - height) * 0.07, 0.85, 0.98)
    nrm = _height_to_normal_gl(height, strength=6.2)

    _save_png(col, "velcro_loop_stone_albedo.png", is_srgb=True)
    _save_png(rough, "velcro_loop_stone_roughness.png", is_srgb=False)
    _save_png(nrm, "velcro_loop_stone_normal.png", is_srgb=False)
    _record(stats, "velcro_loop_stone", nrm, rough)


def make_zipper_track(stats: dict, res: int = 512) -> None:
    """Interlocking tactical molded zipper coil along U flanked by matte charcoal tape."""
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = xx / res  # along zipper length
    v = yy / res  # across zipper width (0.5 = center teeth)

    dv = np.abs(v - 0.5)
    teeth_mask = np.clip(1.0 - np.maximum(0.0, dv - 0.16) / 0.05, 0.0, 1.0)
    # Alternating left/right interlocking coil teeth
    side_shift = np.where(v < 0.5, 0.0, 0.5)
    tooth_u = (u * 40.0 + side_shift) % 1.0
    tooth_shape = (np.sin(tooth_u * math.pi) ** 0.6) * (1.0 - 0.25 * np.exp(-((dv) * 30.0) ** 2))
    teeth_h = teeth_mask * (0.28 + 0.72 * tooth_shape)

    # Woven fabric zipper tape border
    tape_rib = 0.5 + 0.5 * np.sin(u * 2.0 * math.pi * 64.0)
    tape_h = (1.0 - teeth_mask) * (0.18 + 0.14 * tape_rib)
    fbm = _tileable_fbm(res, 149, [(12, 0.5), (36, 0.5)])
    height = np.clip(teeth_h + tape_h + fbm * 0.06, 0.0, 1.0)

    tape_col = _hex_srgb("#3B3A35")
    tooth_col = _hex_srgb("#1E1E1A")
    tm = teeth_mask[..., None]
    col = tape_col[None, None, :] * (1.0 - tm) + tooth_col[None, None, :] * tm
    col *= (0.82 + 0.28 * height)[..., None]

    rough = _clamp_rough_map((1.0 - teeth_mask) * 0.78 + teeth_mask * 0.36 + (fbm - 0.5) * 0.08, 0.30, 0.90)
    nrm = _height_to_normal_gl(height, strength=7.0)

    _save_png(col, "zipper_track_albedo.png", is_srgb=True)
    _save_png(rough, "zipper_track_roughness.png", is_srgb=False)
    _save_png(nrm, "zipper_track_normal.png", is_srgb=False)
    _record(stats, "zipper_track", nrm, rough)


def make_paracord_olive(stats: dict, res: int = 512) -> None:
    """550 paracord olive-charcoal helical diamond braid (#535046)."""
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = xx / res
    v = yy / res
    d1 = np.abs(np.sin((u * 16.0 + v * 10.0) * math.pi))
    d2 = np.abs(np.sin((u * 16.0 - v * 10.0) * math.pi))
    phase = np.sin((u * 16.0 + v * 10.0) * math.pi) * np.sin((u * 16.0 - v * 10.0) * math.pi)
    braid = np.where(phase > 0.0, d1 ** 0.55, d2 ** 0.55)
    fiber = 0.5 + 0.5 * np.sin((u * 128.0 + v * 72.0) * math.pi)
    fbm = _tileable_fbm(res, 157, [(8, 0.45), (24, 0.35), (64, 0.20)])
    height = np.clip(braid * 0.72 + fiber * 0.14 + fbm * 0.14, 0.0, 1.0)

    base = _hex_srgb("#545147")
    crevice = _hex_srgb("#2E2C26")
    col = base[None, None, :] * (0.74 + 0.34 * braid)[..., None]
    cw = np.clip((0.55 - braid) * 1.15, 0.0, 0.65)[..., None]
    col = col * (1.0 - cw) + crevice[None, None, :] * cw

    rough = _clamp_rough_map(0.78 + (1.0 - braid) * 0.15 + (fbm - 0.5) * 0.08, 0.72, 0.96)
    nrm = _height_to_normal_gl(height, strength=6.2)

    _save_png(col, "paracord_olive_albedo.png", is_srgb=True)
    _save_png(rough, "paracord_olive_roughness.png", is_srgb=False)
    _save_png(nrm, "paracord_olive_normal.png", is_srgb=False)
    _record(stats, "paracord_olive", nrm, rough)


def make_hardware_matte_black(stats: dict, res: int = 512) -> None:
    """Injection-molded acetal Fastex buckle / keeper micro-stipple (#21211C)."""
    fbm_lo = _tileable_fbm(res, 163, [(6, 0.45), (18, 0.35), (48, 0.20)])
    rng = np.random.default_rng(167)
    stipple = rng.random((res, res), dtype=np.float32)
    for _ in range(2):
        stipple = (
            stipple * 2.0
            + np.roll(stipple, 1, 0)
            + np.roll(stipple, -1, 0)
            + np.roll(stipple, 1, 1)
            + np.roll(stipple, -1, 1)
        ) / 6.0
    height = np.clip(stipple * 0.66 + fbm_lo * 0.34, 0.0, 1.0)

    base = _hex_srgb("#21211C")
    scuff = _hex_srgb("#3C3B34")
    sw = np.clip((fbm_lo - 0.58) * 1.45, 0.0, 0.42)[..., None]
    col = base[None, None, :] * (1.0 - sw) + scuff[None, None, :] * sw
    col *= (0.90 + 0.16 * height)[..., None]

    rough = _clamp_rough_map(0.38 + (1.0 - fbm_lo) * 0.14 + (stipple - 0.5) * 0.08, 0.30, 0.60)
    nrm = _height_to_normal_gl(height, strength=3.8)

    _save_png(col, "hardware_matte_black_albedo.png", is_srgb=True)
    _save_png(rough, "hardware_matte_black_roughness.png", is_srgb=False)
    _save_png(nrm, "hardware_matte_black_normal.png", is_srgb=False)
    _record(stats, "hardware_matte_black", nrm, rough)


def make_canister_grey_olive(stats: dict, res: int = 512) -> None:
    """Matte grey-olive HDPE decon/water canister (#5B5952) w/ mold micro-rings & holster wear scuffs."""
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = xx / res
    v = yy / res
    fbm_lo = _tileable_fbm(res, 173, [(6, 0.45), (16, 0.35), (48, 0.20)])
    # Subtle horizontal mold rings + vertical pocket-insertion rub wear
    rings = 0.5 + 0.5 * np.sin(v * 2.0 * math.pi * 120.0)
    v_scuff = _tileable_fbm(res, 179, [(32, 0.5), (64, 0.5)])
    # Stretch scuffs subtly vertically
    v_scuff_s = (v_scuff + np.roll(v_scuff, 2, axis=0) + np.roll(v_scuff, -2, axis=0)) / 3.0
    rng = np.random.default_rng(181)
    grain = rng.random((res, res), dtype=np.float32)
    grain = (grain * 2.0 + np.roll(grain, 1, 0) + np.roll(grain, -1, 0) + np.roll(grain, 1, 1) + np.roll(grain, -1, 1)) / 6.0
    # Subtle embossed horizontal capacity ticks band on canister side
    tick_band = np.exp(-((np.sin(v * math.pi * 10.0))) ** 2 * 140.0) * ((u > 0.42) & (u < 0.58)).astype(np.float32)
    height = np.clip(grain * 0.46 + rings * 0.16 + fbm_lo * 0.24 + v_scuff_s * 0.08 + tick_band * 0.18, 0.0, 1.0)

    base = _hex_srgb("#5B5952")
    scuff = _hex_srgb("#737167")
    dark = _hex_srgb("#3E3D37")
    sw = np.clip((fbm_lo - 0.60) * 1.65 + (v_scuff_s - 0.66) * 1.1, 0.0, 0.36)[..., None]
    dw = np.clip((0.40 - fbm_lo) * 0.9, 0.0, 0.28)[..., None]
    col = base[None, None, :] * (0.94 + 0.12 * height)[..., None]
    col = col * (1.0 - sw) + scuff[None, None, :] * sw
    col = col * (1.0 - dw) + dark[None, None, :] * dw

    rough = _clamp_rough_map(0.46 + (0.5 - fbm_lo) * 0.14 + (grain - 0.5) * 0.08, 0.36, 0.68)
    nrm = _height_to_normal_gl(height, strength=3.6)

    _save_png(col, "canister_grey_olive_albedo.png", is_srgb=True)
    _save_png(rough, "canister_grey_olive_roughness.png", is_srgb=False)
    _save_png(nrm, "canister_grey_olive_normal.png", is_srgb=False)
    _record(stats, "canister_grey_olive", nrm, rough)


def main() -> None:
    stats: dict = {}
    make_cordura_stone_grey(stats, 1024)
    make_cordura_stone_trim(stats, 512)
    make_molle_olive(stats, 512)
    make_velcro_loop_stone(stats, 512)
    make_zipper_track(stats, 512)
    make_paracord_olive(stats, 512)
    make_hardware_matte_black(stats, 512)
    make_canister_grey_olive(stats, 512)
    STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[textures] DONE — 8 PBR sets saved to {TEX_DIR}")
    for k, v in stats.items():
        print(f"  {k:22s}: nrm_mean={v['normal_mean_rgb']} std={v['normal_std_rgb']} rough=[{v['roughness_min']}, {v['roughness_max']}]")


if __name__ == "__main__":
    main()
