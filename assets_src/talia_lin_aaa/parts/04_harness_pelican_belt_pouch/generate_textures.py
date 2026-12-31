"""Generate seamless tileable PBR texture sets for #04 Dr. Talia 'Doc' Lin's
04_harness_pelican_belt_pouch (Muted Olive H-Harness, Waist Belt, Left Belt Pouch,
Crossbody Sling, Matte-Black Hardware & Right-Hip Ribbed Pelican Biocontainment Case).

Runs with Blender's bundled Python 3.13 (NumPy 2.x, pure stdlib PNG writer — zero lock needed):
  /home/antigravity/tools/blender5/5.3/python/bin/python3.13 generate_textures.py

Texture sets written to textures/:
  1. olive_cordura_{albedo,normal,roughness}.png (1024x1024, 0.24 m tile)
     1000D Cordura 2x2 basket-weave nylon (#6A685B target) with yarn micro-twist,
     subtle field dust mottling, and matte roughness [0.78, 0.92].
  2. olive_webbing_{albedo,normal,roughness}.png (1024x1024, 0.16 m tile)
     Mil-spec woven nylon webbing (#6A685B slightly richer rib contrast) with fine
     transverse ribs + subtle herringbone twill weave, roughness [0.76, 0.90].
  3. olive_airmesh_{albedo,normal,roughness}.png (512x512, 0.10 m tile)
     Darker padded 3D spacer air-mesh lining (#4D4C43) for inside faces of shoulder
     pads & hip-belt wings, roughness [0.78, 0.92].
  4. pelican_polymer_{albedo,normal,roughness}.png (1024x1024, 0.28 m tile)
     Injection-molded matte-black polypropylene (#282727) with bead-blasted Mold-Tech
     stipple grain, directional light micro-scuffs (#373839), subtle dust variation,
     and roughness [0.38, 0.64].
  5. hardware_matte_black_{albedo,normal,roughness}.png (512x512, 0.10 m tile)
     Matte-black molded glass-filled acetal polymer (#21211C) for Fastex buckles,
     tri-glide adjuster, D-rings, latches & valve, roughness [0.32, 0.48].

All normal maps strictly follow OpenGL +Y tangent-space conventions (mean_B > 180,
mean_R/G in [95, 165], crisp real-world relief stddev). All roughness >= 0.045.
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path

import numpy as np

PART_DIR = Path(__file__).resolve().parent
OUT_DIR = PART_DIR / "textures"


# ---------------------------------------------------------------------------
# Helpers: pure-stdlib PNG writer + seamless periodic noise & height->normal
# ---------------------------------------------------------------------------

def _write_png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if arr.ndim == 2:
        data = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        h, w = data.shape
        color_type = 0
        raw = b"".join(b"\x00" + data[y].tobytes() for y in range(h))
    else:
        data = np.clip(np.round(arr[:, :, :3] * 255.0), 0, 255).astype(np.uint8)
        h, w, _ = data.shape
        color_type = 2
        raw = b"".join(b"\x00" + data[y].tobytes() for y in range(h))

    def _chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, level=6))
        + _chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def _hex(s: str) -> np.ndarray:
    h = s.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def _tile_noise(h: int, w: int, freq_x: int, freq_y: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = rng.random((freq_y, freq_x), dtype=np.float32)
    yy = np.linspace(0.0, freq_y, h, endpoint=False, dtype=np.float32)
    xx = np.linspace(0.0, freq_x, w, endpoint=False, dtype=np.float32)
    y0 = np.floor(yy).astype(np.int32) % freq_y
    x0 = np.floor(xx).astype(np.int32) % freq_x
    y1 = (y0 + 1) % freq_y
    x1 = (x0 + 1) % freq_x
    fy = yy - np.floor(yy)
    fx = xx - np.floor(xx)
    sy = fy * fy * (3.0 - 2.0 * fy)
    sx = fx * fx * (3.0 - 2.0 * fx)
    g00 = grid[y0[:, None], x0[None, :]]
    g10 = grid[y0[:, None], x1[None, :]]
    g01 = grid[y1[:, None], x0[None, :]]
    g11 = grid[y1[:, None], x1[None, :]]
    top = g00 + (g10 - g00) * sx[None, :]
    bot = g01 + (g11 - g01) * sx[None, :]
    return top + (bot - top) * sy[:, None]


def _fbm(
    h: int,
    w: int,
    base_fx: int,
    base_fy: int | None = None,
    octaves: int = 5,
    seed: int = 1,
    persistence: float = 0.52,
) -> np.ndarray:
    if base_fy is None:
        base_fy = base_fx
    out = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    tot = 0.0
    fx, fy = base_fx, base_fy
    for i in range(octaves):
        out += amp * _tile_noise(h, w, max(1, min(w // 2, fx)), max(1, min(h // 2, fy)), seed + i * 71)
        tot += amp
        amp *= persistence
        fx *= 2
        fy *= 2
    return out / max(1e-6, tot)


def _height_to_normal_opengl(height: np.ndarray, strength: float) -> np.ndarray:
    """OpenGL +Y tangent-space normal map from periodic heightfield (row 0 = top -> -dy is +Y)."""
    # Using np.roll guarantees seamless periodic wrap across all 4 edges.
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    # In image coords row increases downward (V decreases); OpenGL +Y points UP (row decreases).
    dy_up = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) * 0.5 * strength
    nx = -dx
    ny = -dy_up
    nz = np.ones_like(height)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    nrm = np.stack([nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5], axis=-1)
    return np.clip(nrm, 0.0, 1.0).astype(np.float32)


def _normal_stats(nrm: np.ndarray) -> dict:
    u8 = np.clip(np.round(nrm * 255.0), 0, 255)
    return {
        "mean_rgb": [round(float(u8[:, :, c].mean()), 2) for c in range(3)],
        "std_rgb": [round(float(u8[:, :, c].std()), 2) for c in range(3)],
    }


def _rough_stats(r: np.ndarray) -> dict:
    return {
        "min": round(float(r.min()), 4),
        "max": round(float(r.max()), 4),
        "mean": round(float(r.mean()), 4),
    }


# ---------------------------------------------------------------------------
# 1. 1000D Olive-Drab Cordura Basket-Weave (1024x1024, 0.24 m tile)
# ---------------------------------------------------------------------------

def generate_olive_cordura() -> dict:
    n = 1024
    base = _hex("#6A685B")
    dust = _hex("#858071")
    deep = _hex("#4A483E")

    u = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)[:, None]

    # 80x80 basket yarns over 0.24 m tile -> 3.0 mm yarn pitch (~12.8 px/yarn, crisp & moire-free)
    ny = 80
    # Paired 2x2 basket weave phase
    ux = u * ny
    vy = v * ny
    ix = np.floor(ux).astype(np.int32)
    iy = np.floor(vy).astype(np.int32)
    fx = ux - ix
    fy = vy - iy

    # 2x2 checkerboard decides warp-over-weft vs weft-over-warp
    warp_over = (((ix // 2) + (iy // 2)) & 1) == 0
    # Individual rounded yarn cross-sections
    prof_x = np.sin(np.clip(fx, 0.0, 1.0) * math.pi) ** 0.72
    prof_y = np.sin(np.clip(fy, 0.0, 1.0) * math.pi) ** 0.72
    # Gentle arch where yarn rides over crossing pair
    arch_x = np.sin(np.clip(((iy % 2) + fy) * 0.5, 0.0, 1.0) * math.pi)
    arch_y = np.sin(np.clip(((ix % 2) + fx) * 0.5, 0.0, 1.0) * math.pi)

    h_warp = prof_x * (0.58 + 0.42 * arch_x)
    h_weft = prof_y * (0.58 + 0.42 * arch_y)
    weave_h = np.where(warp_over, np.maximum(h_warp, h_weft * 0.48), np.maximum(h_weft, h_warp * 0.48))

    # Yarn filament twist micro-grain & subtle macro fabric undulation
    twist = _fbm(n, n, 64, 64, octaves=3, seed=101, persistence=0.55)
    macro_mottle = _fbm(n, n, 6, 6, octaves=4, seed=107, persistence=0.55)
    dust_mask = np.clip((_fbm(n, n, 10, 10, octaves=4, seed=113, persistence=0.6) - 0.52) * 2.4, 0.0, 1.0)
    cloth_wave = _fbm(n, n, 4, 4, octaves=3, seed=127, persistence=0.5)

    height = weave_h * 0.76 + twist * 0.14 + cloth_wave * 0.10
    nrm = _height_to_normal_opengl(height, strength=5.6)

    # Tonal albedo: darker inside weave valleys, warmer dusty highlight on yarn crowns
    ao = np.clip(0.68 + 0.38 * weave_h, 0.0, 1.12)
    albedo = base[None, None, :] * ao[:, :, None]
    albedo = albedo * (0.91 + 0.18 * macro_mottle[:, :, None])
    albedo = albedo * (1.0 - 0.24 * (1.0 - weave_h)[:, :, None]) + deep[None, None, :] * (0.24 * (1.0 - weave_h)[:, :, None])
    albedo = albedo * (1.0 - 0.26 * dust_mask[:, :, None]) + dust[None, None, :] * (0.26 * dust_mask[:, :, None])
    # Subtle per-yarn tonal variance
    yarn_var = _tile_noise(n, n, 40, 40, seed=131)
    albedo *= (0.95 + 0.10 * yarn_var[:, :, None])
    albedo = np.clip(albedo, 0.0, 1.0)

    # Matte Cordura roughness [0.78, 0.92]
    rough = 0.80 + 0.09 * (1.0 - weave_h) + 0.04 * dust_mask + 0.02 * (twist - 0.5)
    rough = np.clip(rough, 0.78, 0.92)

    _write_png(OUT_DIR / "olive_cordura_albedo.png", albedo)
    _write_png(OUT_DIR / "olive_cordura_normal.png", nrm)
    _write_png(OUT_DIR / "olive_cordura_roughness.png", rough)
    return {"normal": _normal_stats(nrm), "roughness": _rough_stats(rough), "tile_m": 0.24, "size": n}


# ---------------------------------------------------------------------------
# 2. Mil-Spec Olive-Drab Ribbed / Herringbone Nylon Webbing (1024x1024, 0.16 m)
# ---------------------------------------------------------------------------

def generate_olive_webbing() -> dict:
    n = 1024
    base = _hex("#676557")
    hi = _hex("#7B7867")
    lo = _hex("#48463B")

    u = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)[:, None]

    # Lengthwise warp ribs (U) + dense fine transverse weft ribs (V) + subtle chevron twill
    trans_ribs = 0.5 + 0.5 * np.cos(2.0 * math.pi * v * 96.0)
    warp_ribs = 0.5 + 0.5 * np.cos(2.0 * math.pi * u * 32.0)
    # 4-panel subtle herringbone chevron across U
    chevron_phase = np.abs(((u * 8.0) % 2.0) - 1.0)
    twill = 0.5 + 0.5 * np.cos(2.0 * math.pi * (v * 64.0 + chevron_phase * 2.0))

    micro = _fbm(n, n, 48, 48, octaves=3, seed=211, persistence=0.55)
    wear = _fbm(n, n, 6, 6, octaves=4, seed=223, persistence=0.55)
    dust = np.clip((_fbm(n, n, 12, 8, octaves=4, seed=229, persistence=0.6) - 0.54) * 2.2, 0.0, 1.0)

    # Fine transverse rib ridge dominant (classic mil-spec seatbelt/MOLLE strap look)
    height = (trans_ribs ** 0.72) * 0.46 + (warp_ribs ** 0.85) * 0.24 + (twill ** 0.9) * 0.18 + micro * 0.12
    nrm = _height_to_normal_opengl(height, strength=6.4)

    albedo = lo[None, None, :] * (1.0 - height[:, :, None]) + hi[None, None, :] * height[:, :, None]
    albedo = albedo * 0.52 + base[None, None, :] * 0.48
    albedo *= (0.90 + 0.20 * wear[:, :, None])
    albedo = albedo * (1.0 - 0.18 * dust[:, :, None]) + _hex("#827D6E")[None, None, :] * (0.18 * dust[:, :, None])
    albedo = np.clip(albedo, 0.0, 1.0)

    # Slightly satin-matte nylon webbing roughness [0.74, 0.89]
    rough = 0.76 + 0.11 * (1.0 - trans_ribs) + 0.04 * dust + 0.02 * (micro - 0.5)
    rough = np.clip(rough, 0.74, 0.89)

    _write_png(OUT_DIR / "olive_webbing_albedo.png", albedo)
    _write_png(OUT_DIR / "olive_webbing_normal.png", nrm)
    _write_png(OUT_DIR / "olive_webbing_roughness.png", rough)
    return {"normal": _normal_stats(nrm), "roughness": _rough_stats(rough), "tile_m": 0.16, "size": n}


# ---------------------------------------------------------------------------
# 3. 3D Spacer Air-Mesh Inner Padding (512x512, 0.10 m tile)
# ---------------------------------------------------------------------------

def generate_olive_airmesh() -> dict:
    n = 512
    top_col = _hex("#504E44")
    hole_col = _hex("#23221D")

    u = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)[:, None]

    # Hex-staggered honeycomb dimple mesh (32 cells across 0.10 m -> ~3.1 mm cells)
    nx, ny = 32.0, 28.0
    row = np.floor(v * ny)
    fx = (u * nx + 0.5 * (row % 2.0)) % 1.0 - 0.5
    fy = (v * ny) % 1.0 - 0.5
    dist = np.sqrt(fx * fx * 1.1 + fy * fy * 0.95)
    # Recessed elliptical holes with raised knitted lattice bridges
    hole = np.clip((0.36 - dist) / 0.12, 0.0, 1.0)
    hole = hole * hole * (3.0 - 2.0 * hole)
    knit = _fbm(n, n, 48, 48, octaves=3, seed=307, persistence=0.55)

    height = (1.0 - hole) * 0.85 + knit * 0.15
    nrm = _height_to_normal_opengl(height, strength=7.2)

    albedo = hole_col[None, None, :] * hole[:, :, None] + top_col[None, None, :] * (1.0 - hole[:, :, None])
    albedo *= (0.92 + 0.16 * knit[:, :, None])
    albedo = np.clip(albedo, 0.0, 1.0)

    rough = np.clip(0.80 + 0.12 * hole + 0.03 * (knit - 0.5), 0.78, 0.93)

    _write_png(OUT_DIR / "olive_airmesh_albedo.png", albedo)
    _write_png(OUT_DIR / "olive_airmesh_normal.png", nrm)
    _write_png(OUT_DIR / "olive_airmesh_roughness.png", rough)
    return {"normal": _normal_stats(nrm), "roughness": _rough_stats(rough), "tile_m": 0.10, "size": n}


# ---------------------------------------------------------------------------
# 4. Pelican Hard-Shell Polypropylene w/ Stipple & Micro-Scuffs (1024x1024, 0.28 m)
# ---------------------------------------------------------------------------

def generate_pelican_polymer() -> dict:
    n = 1024
    base = _hex("#282727")
    scuff = _hex("#3E3F40")
    dust = _hex("#4A4842")

    rng = np.random.default_rng(409)
    # Multi-scale Mold-Tech polypropylene stipple grain (zero Voronoi web!)
    stipple_hi = _tile_noise(n, n, 384, 384, seed=401)
    stipple_mid = _tile_noise(n, n, 192, 192, seed=405)
    stipple_lo = _fbm(n, n, 16, 16, octaves=4, seed=419, persistence=0.55)
    macro = _fbm(n, n, 5, 5, octaves=4, seed=421, persistence=0.55)

    # Subtle periodic directional linear abrasion micro-scratches (matching worn field Pelican)
    scratches = np.zeros((n, n), dtype=np.float32)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    for _ in range(44):
        cx, cy = float(rng.random()), float(rng.random())
        ang = float(rng.uniform(0.0, math.pi))
        length = float(rng.uniform(0.05, 0.22))
        width = float(rng.uniform(0.0011, 0.0028))
        amp = float(rng.uniform(0.18, 0.55))
        dx = ((xx - cx + 0.5) % 1.0) - 0.5
        dy = ((yy - cy + 0.5) % 1.0) - 0.5
        ca, sa = math.cos(ang), math.sin(ang)
        along = dx * ca + dy * sa
        across = -dx * sa + dy * ca
        taper = np.clip(1.0 - np.abs(along) / (length * 0.5), 0.0, 1.0)
        line = np.exp(-0.5 * (across / width) ** 2) * (taper ** 0.6)
        scratches = np.maximum(scratches, line * amp)

    # Broad patch scuffs (light rubbed polypropylene)
    broad_scuff = np.clip((_fbm(n, n, 8, 8, octaves=4, seed=433, persistence=0.65) - 0.56) * 2.8, 0.0, 1.0)
    dust_speck = np.clip((_fbm(n, n, 14, 14, octaves=4, seed=443, persistence=0.62) - 0.62) * 3.0, 0.0, 1.0)

    # Height combines fine bead-blast stipple + faint scratched grooves
    height = (
        0.46 * stipple_hi
        + 0.30 * stipple_mid
        + 0.14 * stipple_lo
        + 0.10 * macro
        - 0.32 * scratches
    )
    nrm = _height_to_normal_opengl(height, strength=3.4)

    albedo = base[None, None, :] * (0.86 + 0.28 * macro[:, :, None])
    # Slightly highlight fine stipple crests so dark polymer reads richly under AgX
    albedo += (stipple_mid[:, :, None] - 0.5) * 0.025
    # Abrasion scuffs & scratches lighten toward #373839-#3E3F40
    scuff_fac = np.clip(broad_scuff * 0.42 + scratches * 0.72, 0.0, 0.85)
    albedo = albedo * (1.0 - scuff_fac[:, :, None]) + scuff[None, None, :] * scuff_fac[:, :, None]
    albedo = albedo * (1.0 - 0.24 * dust_speck[:, :, None]) + dust[None, None, :] * (0.24 * dust_speck[:, :, None])
    albedo = np.clip(albedo, 0.0, 1.0)

    # Satin-matte polypropylene [0.38, 0.64]; scratches & scuffs read slightly chalkier/rougher
    rough = 0.42 + 0.08 * macro + 0.06 * (1.0 - stipple_hi) + 0.12 * scuff_fac + 0.08 * dust_speck
    rough = np.clip(rough, 0.38, 0.64)

    _write_png(OUT_DIR / "pelican_polymer_albedo.png", albedo)
    _write_png(OUT_DIR / "pelican_polymer_normal.png", nrm)
    _write_png(OUT_DIR / "pelican_polymer_roughness.png", rough)
    return {"normal": _normal_stats(nrm), "roughness": _rough_stats(rough), "tile_m": 0.28, "size": n}


# ---------------------------------------------------------------------------
# 5. Matte-Black Tactical Hardware / Buckles / Latches (512x512, 0.10 m tile)
# ---------------------------------------------------------------------------

def generate_hardware_matte_black() -> dict:
    n = 512
    base = _hex("#21211C")
    rub = _hex("#34342E")

    g_hi = _tile_noise(n, n, 224, 224, seed=503)
    g_mid = _tile_noise(n, n, 96, 96, seed=509)
    mottle = _fbm(n, n, 8, 8, octaves=4, seed=521, persistence=0.58)
    wear = np.clip((mottle - 0.56) * 2.5, 0.0, 1.0)

    height = 0.50 * g_hi + 0.32 * g_mid + 0.18 * mottle
    nrm = _height_to_normal_opengl(height, strength=3.0)

    albedo = base[None, None, :] * (0.88 + 0.24 * mottle[:, :, None])
    albedo = albedo * (1.0 - 0.35 * wear[:, :, None]) + rub[None, None, :] * (0.35 * wear[:, :, None])
    albedo = np.clip(albedo, 0.0, 1.0)

    # Molded acetal/Delrin hardware roughness [0.32, 0.48]
    rough = np.clip(0.35 + 0.09 * (1.0 - g_hi) + 0.05 * (mottle - 0.5) + 0.04 * wear, 0.32, 0.48)

    _write_png(OUT_DIR / "hardware_matte_black_albedo.png", albedo)
    _write_png(OUT_DIR / "hardware_matte_black_normal.png", nrm)
    _write_png(OUT_DIR / "hardware_matte_black_roughness.png", rough)
    return {"normal": _normal_stats(nrm), "roughness": _rough_stats(rough), "tile_m": 0.10, "size": n}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = {
        "olive_cordura": generate_olive_cordura(),
        "olive_webbing": generate_olive_webbing(),
        "olive_airmesh": generate_olive_airmesh(),
        "pelican_polymer": generate_pelican_polymer(),
        "hardware_matte_black": generate_hardware_matte_black(),
    }
    stats_path = PART_DIR / "_texture_generation_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
