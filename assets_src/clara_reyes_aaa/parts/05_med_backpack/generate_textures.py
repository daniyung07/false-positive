"""Generate seamless tileable procedural PBR texture sets for 05_med_backpack inside Blender 5.3.1 (numpy).

Outputs (OpenGL +Y tangent-space normals, roughness >= 0.045 [byte >= 14], sRGB albedos):
  - cordura_olive_{albedo,roughness,normal}.png      (1024x1024, 1000D ballistic basketweave)
  - molle_olive_{albedo,roughness,normal}.png        (512x512, MIL-W-17337 herringbone/ribbed webbing)
  - velcro_olive_{albedo,roughness,normal}.png       (512x512, fuzzy loop pile Velcro strip)
  - paracord_braid_{albedo,roughness,normal}.png     (512x512, 550 paracord helical diamond braid)
  - hardware_matte_black_{albedo,roughness,normal}.png (512x512, molded acetal bead-blast polymer)
  - reagent_bottle_{albedo,roughness,normal}.png     (512x512, frost HDPE + faint graduation ticks)
  - canister_olive_{albedo,roughness,normal}.png     (512x512, powder-coated olive metal thermos)
  - iv_label_{roughness,normal}.png                  (512x512, paired w/ PIL iv_label_albedo.png)
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import bpy


TEX_DIR = Path(__file__).resolve().parent / "textures"
TEX_DIR.mkdir(parents=True, exist_ok=True)


def _save_png(arr_hwc: np.ndarray, filename: str, is_srgb: bool = False) -> Path:
    """Save HxWx3 float [0,1] array top-to-bottom as an 8-bit PNG via Blender image API."""
    h, w, c = arr_hwc.shape
    assert c in (3, 4)
    if c == 3:
        rgba = np.concatenate([arr_hwc, np.ones((h, w, 1), dtype=np.float32)], axis=-1)
    else:
        rgba = arr_hwc.astype(np.float32)
    # Blender stores rows bottom-to-top; flip vertically for standard top-to-bottom PNG files
    rgba_flip = np.flipud(np.clip(rgba, 0.0, 1.0)).astype(np.float32)
    name = f"_tmp_tex_{filename}"
    old = bpy.data.images.get(name)
    if old is not None:
        bpy.data.images.remove(old)
    img = bpy.data.images.new(name=name, width=w, height=h, alpha=False, float_buffer=False)
    img.colorspace_settings.name = "sRGB" if is_srgb else "Non-Color"
    img.pixels.foreach_set(rgba_flip.ravel())
    out_path = TEX_DIR / filename
    img.filepath_raw = str(out_path)
    img.file_format = "PNG"
    # Save directly without scene color-management distortion by using save()
    img.save()
    bpy.data.images.remove(img)
    return out_path


def _height_to_normal_gl(height: np.ndarray, strength: float = 3.0) -> np.ndarray:
    """Seamless periodic heightfield -> OpenGL +Y tangent-space normal map in [0,1].

    Row 0 = top (+V -> +Y). Moving down a row = -Y, so dH/dY = -(roll(-1) - roll(+1)) * 0.5.
    """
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
    """Fast FFT/sinusoid-free periodic value-noise fBM guaranteed 100% seamless."""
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
        # Smoothstep
        sy = fy * fy * (3.0 - 2.0 * fy)
        sx = fx * fx * (3.0 - 2.0 * fx)
        v00 = grid[y0, x0]
        v10 = grid[y0, x1]
        v01 = grid[y1, x0]
        v11 = grid[y1, x1]
        v0 = v00 * (1.0 - sx) + v10 * sx
        v1 = v01 * (1.0 - sx) + v11 * sx
        out += (v0 * (1.0 - sy) + v1 * sy) * amp
        amp_sum += amp
    out /= max(amp_sum, 1e-6)
    return out


def _hex_srgb(h: str) -> np.ndarray:
    s = h.lstrip("#")
    return np.array([int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def _clamp_rough_map(r: np.ndarray, lo: float = 0.06, hi: float = 0.98) -> np.ndarray:
    return np.clip(r, max(0.055, lo), min(0.99, hi))[..., None].repeat(3, axis=-1)


def make_cordura_olive(res: int = 1024) -> None:
    """1000D ballistic Cordura basketweave around #797453 with realistic grime/scuff variation."""
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = xx / res
    v = yy / res
    # Tileable 128 threads across 1024px (~8px per yarn = crisp tactile 1000D at 0.25m tile)
    n_warp = 128.0
    n_weft = 128.0
    cu = (u * n_warp) % 2.0
    cv = (v * n_weft) % 2.0
    in_a = (cu < 1.0) ^ (cv < 1.0)  # basketweave alternation
    fx = (u * n_warp) % 1.0
    fy = (v * n_weft) % 1.0
    # Rounded yarn cross-section + micro-filament twist
    warp_h = np.sin(fx * math.pi) ** 0.75 * (0.78 + 0.22 * np.cos(fy * math.pi))
    weft_h = np.sin(fy * math.pi) ** 0.75 * (0.78 + 0.22 * np.cos(fx * math.pi))
    # Slight fine double-ply crease down yarn center
    warp_ply = 1.0 - 0.14 * np.exp(-((fx - 0.5) * 14.0) ** 2)
    weft_ply = 1.0 - 0.14 * np.exp(-((fy - 0.5) * 14.0) ** 2)
    weave = np.where(in_a, warp_h * warp_ply, weft_h * weft_ply)

    fbm_lo = _tileable_fbm(res, 11, [(4, 0.45), (8, 0.30), (16, 0.15), (32, 0.10)])
    fbm_hi = _tileable_fbm(res, 17, [(64, 0.55), (128, 0.45)])
    height = np.clip(weave * 0.76 + fbm_hi * 0.14 + fbm_lo * 0.10, 0.0, 1.0)

    base = _hex_srgb("#797453")
    dirt = _hex_srgb("#4A4634")
    dust = _hex_srgb("#948D6D")
    # Albedo combines weave AO in interstices + subtle grime/dust mottling
    ao = 0.74 + 0.30 * weave
    mottle = np.clip((fbm_lo - 0.48) * 1.6, -0.5, 0.5)
    col = base[None, None, :] * ao[..., None]
    dirt_w = np.clip(-mottle * 0.65 + (1.0 - weave) * 0.18, 0.0, 0.6)[..., None]
    dust_w = np.clip(mottle * 0.45, 0.0, 0.32)[..., None]
    col = col * (1.0 - dirt_w) + dirt[None, None, :] * dirt_w
    col = col * (1.0 - dust_w) + dust[None, None, :] * dust_w
    col *= (0.94 + 0.12 * fbm_hi)[..., None]

    rough = 0.76 + (1.0 - weave) * 0.14 + (fbm_lo - 0.5) * 0.12 + (fbm_hi - 0.5) * 0.05
    nrm = _height_to_normal_gl(height, strength=4.2)

    _save_png(col, "cordura_olive_albedo.png", is_srgb=True)
    _save_png(_clamp_rough_map(rough, 0.68, 0.96), "cordura_olive_roughness.png", is_srgb=False)
    _save_png(nrm, "cordura_olive_normal.png", is_srgb=False)
    print("[textures] cordura_olive_* generated")


def make_molle_olive(res: int = 512) -> None:
    """1-inch MIL-W-17337 olive-drab herringbone/ribbed nylon webbing."""
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = xx / res
    v = yy / res
    # Strong horizontal twill ribs running across strap width (U=along, V=across)
    rib = 0.5 + 0.5 * np.sin((v * 48.0 + 0.35 * np.sin(u * 2.0 * math.pi * 16.0)) * 2.0 * math.pi)
    herring = 0.5 + 0.5 * np.sin((u * 96.0 + np.abs((v * 8.0) % 2.0 - 1.0) * 6.0) * 2.0 * math.pi)
    # Selvedge edge binding ribs near v=0 and v=1
    edge = np.exp(-((np.minimum(v, 1.0 - v)) * 22.0) ** 2)
    fbm = _tileable_fbm(res, 23, [(8, 0.4), (24, 0.35), (64, 0.25)])
    height = np.clip(rib * 0.48 + herring * 0.32 + edge * 0.14 + fbm * 0.12, 0.0, 1.0)

    base = _hex_srgb("#6C6748")
    dark = _hex_srgb("#4A4630")
    col = base[None, None, :] * (0.80 + 0.24 * height)[..., None]
    wear_w = np.clip((0.52 - fbm) * 0.9, 0.0, 0.42)[..., None]
    col = col * (1.0 - wear_w) + dark[None, None, :] * wear_w
    rough = 0.70 + (1.0 - height) * 0.16 + (fbm - 0.5) * 0.10
    nrm = _height_to_normal_gl(height, strength=4.8)

    _save_png(col, "molle_olive_albedo.png", is_srgb=True)
    _save_png(_clamp_rough_map(rough, 0.62, 0.94), "molle_olive_roughness.png", is_srgb=False)
    _save_png(nrm, "molle_olive_normal.png", is_srgb=False)
    print("[textures] molle_olive_* generated")


def make_velcro_olive(res: int = 512) -> None:
    """Fuzzy matte loop-pile Velcro panel strip."""
    fbm_lo = _tileable_fbm(res, 31, [(8, 0.4), (24, 0.35), (64, 0.25)])
    rng = np.random.default_rng(37)
    pile = rng.random((res, res), dtype=np.float32)
    # Softly blur pile with 4-neighbor average twice for looped felt character
    for _ in range(2):
        pile = (pile * 2.0 + np.roll(pile, 1, 0) + np.roll(pile, -1, 0) + np.roll(pile, 1, 1) + np.roll(pile, -1, 1)) / 6.0
    height = np.clip(pile * 0.72 + fbm_lo * 0.28, 0.0, 1.0)
    base = _hex_srgb("#5F5B41")
    col = base[None, None, :] * (0.76 + 0.34 * height)[..., None]
    rough = 0.88 + (1.0 - height) * 0.08
    nrm = _height_to_normal_gl(height, strength=6.0)
    _save_png(col, "velcro_olive_albedo.png", is_srgb=True)
    _save_png(_clamp_rough_map(rough, 0.84, 0.98), "velcro_olive_roughness.png", is_srgb=False)
    _save_png(nrm, "velcro_olive_normal.png", is_srgb=False)
    print("[textures] velcro_olive_* generated")


def make_paracord_braid(res: int = 512) -> None:
    """550 paracord olive-tan helical diamond-braid sheath (#95896B)."""
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = xx / res  # along rope length
    v = yy / res  # around rope circumference
    d1 = np.abs(np.sin((u * 18.0 + v * 10.0) * math.pi))
    d2 = np.abs(np.sin((u * 18.0 - v * 10.0) * math.pi))
    # Interlace diamonds with slight directional dominance
    phase = np.sin((u * 18.0 + v * 10.0) * math.pi) * np.sin((u * 18.0 - v * 10.0) * math.pi)
    braid = np.where(phase > 0.0, d1 ** 0.55, d2 ** 0.55)
    # Fine fiber striations
    fiber = 0.5 + 0.5 * np.sin((u * 144.0 + v * 80.0) * math.pi)
    fbm = _tileable_fbm(res, 41, [(6, 0.45), (16, 0.35), (48, 0.20)])
    height = np.clip(braid * 0.72 + fiber * 0.14 + fbm * 0.14, 0.0, 1.0)

    base = _hex_srgb("#95896B")
    crevice = _hex_srgb("#59513E")
    col = base[None, None, :] * (0.72 + 0.36 * braid)[..., None]
    cr_w = np.clip((0.55 - braid) * 1.15 + (0.45 - fbm) * 0.45, 0.0, 0.65)[..., None]
    col = col * (1.0 - cr_w) + crevice[None, None, :] * cr_w
    rough = 0.78 + (1.0 - braid) * 0.16 + (fbm - 0.5) * 0.08
    nrm = _height_to_normal_gl(height, strength=6.2)

    _save_png(col, "paracord_braid_albedo.png", is_srgb=True)
    _save_png(_clamp_rough_map(rough, 0.72, 0.96), "paracord_braid_roughness.png", is_srgb=False)
    _save_png(nrm, "paracord_braid_normal.png", is_srgb=False)
    print("[textures] paracord_braid_* generated")


def make_hardware_matte_black(res: int = 512) -> None:
    """Acetal Fastex buckle / anodized polymer hardware micro-stipple (#373930)."""
    fbm_lo = _tileable_fbm(res, 53, [(6, 0.45), (18, 0.35), (48, 0.20)])
    rng = np.random.default_rng(59)
    stipple = rng.random((res, res), dtype=np.float32)
    stipple = (stipple * 2.0 + np.roll(stipple, 1, 0) + np.roll(stipple, -1, 0) + np.roll(stipple, 1, 1) + np.roll(stipple, -1, 1)) / 6.0
    height = np.clip(stipple * 0.68 + fbm_lo * 0.32, 0.0, 1.0)
    base = _hex_srgb("#373930")
    scuff = _hex_srgb("#505248")
    sw = np.clip((fbm_lo - 0.58) * 1.4, 0.0, 0.45)[..., None]
    col = base[None, None, :] * (1.0 - sw) + scuff[None, None, :] * sw
    col *= (0.90 + 0.16 * height)[..., None]
    rough = 0.36 + (1.0 - fbm_lo) * 0.16 + (stipple - 0.5) * 0.08
    nrm = _height_to_normal_gl(height, strength=3.4)
    _save_png(col, "hardware_matte_black_albedo.png", is_srgb=True)
    _save_png(_clamp_rough_map(rough, 0.28, 0.62), "hardware_matte_black_roughness.png", is_srgb=False)
    _save_png(nrm, "hardware_matte_black_normal.png", is_srgb=False)
    print("[textures] hardware_matte_black_* generated")


def make_reagent_bottle(res: int = 512) -> None:
    """Translucent frost lab-grade HDPE reagent bottle w/ faint embossed horizontal gradations."""
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    v = yy / res
    u = xx / res
    fbm = _tileable_fbm(res, 67, [(8, 0.5), (24, 0.3), (64, 0.2)])
    # Faint molded mL ticks along vertical band
    tick_zone = (u > 0.38) & (u < 0.62)
    tick_lines = np.zeros_like(v)
    for k in range(1, 7):
        pos = 0.16 + k * 0.11
        band = np.exp(-((v - pos) * 160.0) ** 2)
        if k % 2 == 0:
            tick_lines = np.maximum(tick_lines, band * tick_zone.astype(np.float32))
        else:
            short_zone = (u > 0.44) & (u < 0.56)
            tick_lines = np.maximum(tick_lines, band * short_zone.astype(np.float32) * 0.75)

    height = np.clip(fbm * 0.35 + tick_lines * 0.65, 0.0, 1.0)
    base = _hex_srgb("#AEBABB")
    tick_col = _hex_srgb("#DCE4E2")
    tw = (tick_lines * 0.55)[..., None]
    col = base[None, None, :] * (0.94 + 0.10 * fbm)[..., None] * (1.0 - tw) + tick_col[None, None, :] * tw
    rough = 0.18 + (fbm - 0.5) * 0.08 + tick_lines * 0.12
    nrm = _height_to_normal_gl(height, strength=3.0)

    _save_png(col, "reagent_bottle_albedo.png", is_srgb=True)
    _save_png(_clamp_rough_map(rough, 0.12, 0.40), "reagent_bottle_roughness.png", is_srgb=False)
    _save_png(nrm, "reagent_bottle_normal.png", is_srgb=False)
    print("[textures] reagent_bottle_* generated")


def make_canister_olive(res: int = 512) -> None:
    """Matte olive-drab powder-coated metal canister/thermos with fine vertical scuff wear."""
    fbm_lo = _tileable_fbm(res, 73, [(6, 0.45), (16, 0.35), (48, 0.20)])
    # Horizontal brushed-metal lathe micro-grooves + subtle powdercoat stipple
    yy, _ = np.mgrid[0:res, 0:res].astype(np.float32)
    brushed = 0.5 + 0.5 * np.sin((yy / res) * 2.0 * math.pi * 160.0)
    rng = np.random.default_rng(79)
    coat = rng.random((res, res), dtype=np.float32)
    coat = (coat + np.roll(coat, 1, 1) + np.roll(coat, -1, 1)) / 3.0
    height = np.clip(coat * 0.55 + brushed * 0.20 + fbm_lo * 0.25, 0.0, 1.0)

    base = _hex_srgb("#5F6249")
    scuff = _hex_srgb("#787A65")
    sw = np.clip((fbm_lo - 0.62) * 1.8, 0.0, 0.42)[..., None]
    col = base[None, None, :] * (0.90 + 0.14 * fbm_lo)[..., None] * (1.0 - sw) + scuff[None, None, :] * sw
    rough = 0.44 + (0.5 - fbm_lo) * 0.16 + (coat - 0.5) * 0.08
    nrm = _height_to_normal_gl(height, strength=3.0)

    _save_png(col, "canister_olive_albedo.png", is_srgb=True)
    _save_png(_clamp_rough_map(rough, 0.30, 0.68), "canister_olive_roughness.png", is_srgb=False)
    _save_png(nrm, "canister_olive_normal.png", is_srgb=False)
    print("[textures] canister_olive_* generated")


def make_iv_label_maps(res: int = 512) -> None:
    """Pair subtle printed-vinyl roughness & micro-relief normal map with PIL iv_label_albedo.png."""
    fbm = _tileable_fbm(res, 89, [(8, 0.45), (24, 0.35), (64, 0.20)])
    rng = np.random.default_rng(97)
    grain = rng.random((res, res), dtype=np.float32)
    grain = (grain + np.roll(grain, 1, 0) + np.roll(grain, -1, 0) + np.roll(grain, 1, 1) + np.roll(grain, -1, 1)) / 5.0
    height = np.clip(grain * 0.52 + fbm * 0.48, 0.0, 1.0)
    rough = 0.32 + (fbm - 0.5) * 0.14 + (grain - 0.5) * 0.06
    nrm = _height_to_normal_gl(height, strength=2.6)
    _save_png(_clamp_rough_map(rough, 0.22, 0.52), "iv_label_roughness.png", is_srgb=False)
    _save_png(nrm, "iv_label_normal.png", is_srgb=False)
    print("[textures] iv_label_{roughness,normal}.png generated")


def main() -> None:
    make_cordura_olive(1024)
    make_molle_olive(512)
    make_velcro_olive(512)
    make_paracord_braid(512)
    make_hardware_matte_black(512)
    make_reagent_bottle(512)
    make_canister_olive(512)
    make_iv_label_maps(512)
    print(f"[textures] DONE — all PBR maps saved to {TEX_DIR}")


if __name__ == "__main__":
    main()
