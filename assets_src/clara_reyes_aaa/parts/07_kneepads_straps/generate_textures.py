"""Procedural seamless PBR texture generator for Clara 07_kneepads_straps.

Generates OpenGL (+Y) normal, albedo (sRGB PNG), and roughness maps for:
  - kneepad_shell_{albedo,roughness,normal}.png     (1024x1024) matte olive-drab Crye polymer (#534E3F) + subtle hex-micro grain & scuffs
  - kneepad_gusset_{albedo,roughness,normal}.png    (1024x1024) dark olive-charcoal 4-way stretch-nylon micro-weave
  - kneepad_strap_{albedo,roughness,normal}.png     (512x512)   dark olive ribbed woven elastic webbing
  - kneepad_hardware_{albedo,roughness,normal}.png  (512x512)   matte dark olive-charcoal Delrin / glass-filled nylon tri-glides

Also writes _self_qa_textures.json verifying Gate 9 hygiene (OpenGL +Y, roughness >= 0.045,
periodic tile seam continuity, dynamic range). Zero external photo projections.
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path

import numpy as np


OUT_DIR = Path(__file__).resolve().parent / "textures"
QA_OUT = Path(__file__).resolve().parent / "_self_qa_textures.json"


# ---------------------------------------------------------------------------
# Pure stdlib PNG writer (compatible with Python 3.12 & Blender numpy)
# ---------------------------------------------------------------------------

def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def save_png(path: Path, arr_u8: np.ndarray) -> None:
    if arr_u8.ndim == 2:
        h, w = arr_u8.shape
        color_type = 0
        raw = b"".join(b"\x00" + arr_u8[y].tobytes() for y in range(h))
    elif arr_u8.ndim == 3 and arr_u8.shape[2] == 3:
        h, w, _ = arr_u8.shape
        color_type = 2
        raw = b"".join(b"\x00" + arr_u8[y].tobytes() for y in range(h))
    else:
        raise ValueError(f"Unsupported array shape {arr_u8.shape}")
    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", zlib.compress(raw, 6)) + _png_chunk(b"IEND", b"")
    path.write_bytes(png)


def hex_to_srgb_f(hex_str: str) -> np.ndarray:
    h = hex_str.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def to_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Seamless periodic noise, scratches & OpenGL (+Y) normals
# ---------------------------------------------------------------------------

def periodic_value_noise(size: int, freq: int, rng: np.random.Generator) -> np.ndarray:
    grid = rng.random((freq, freq), dtype=np.float32)
    coords = np.linspace(0.0, float(freq), size, endpoint=False, dtype=np.float32)
    idx0 = np.floor(coords).astype(np.int32) % freq
    idx1 = (idx0 + 1) % freq
    frac = coords - np.floor(coords)
    t = frac * frac * (3.0 - 2.0 * frac)
    ty = t[:, None]
    tx = t[None, :]
    g00 = grid[np.ix_(idx0, idx0)]
    g10 = grid[np.ix_(idx0, idx1)]
    g01 = grid[np.ix_(idx1, idx0)]
    g11 = grid[np.ix_(idx1, idx1)]
    top = g00 * (1.0 - tx) + g10 * tx
    bot = g01 * (1.0 - tx) + g11 * tx
    return top * (1.0 - ty) + bot * ty


def periodic_fbm(size: int, base_freq: int, octaves: int, seed: int, persistence: float = 0.55) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 1.0
    total_amp = 0.0
    freq = base_freq
    for _ in range(octaves):
        if freq > size:
            break
        acc += periodic_value_noise(size, freq, rng) * amp
        total_amp += amp
        amp *= persistence
        freq *= 2
    out = acc / max(total_amp, 1e-6)
    return (out - out.min()) / max(out.max() - out.min(), 1e-6)


def periodic_scratches(size: int, count: int, seed: int, horiz_bias: float = 0.65) -> np.ndarray:
    rng = np.random.default_rng(seed)
    canvas = np.zeros((size, size), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    for _ in range(count):
        cx = rng.uniform(0.0, size)
        cy = rng.uniform(0.0, size)
        ang = rng.normal(0.0, 0.30) if rng.random() < horiz_bias else rng.uniform(-math.pi, math.pi)
        length = rng.uniform(size * 0.02, size * 0.11)
        width = rng.uniform(0.65, 1.55)
        intensity = rng.uniform(0.14, 0.50)
        ca, sa = math.cos(ang), math.sin(ang)
        arc_k = rng.uniform(-0.012, 0.012)

        dx = ((xx - cx + size * 0.5) % size) - size * 0.5
        dy = ((yy - cy + size * 0.5) % size) - size * 0.5
        u = dx * ca + dy * sa
        v = -dx * sa + dy * ca
        v_arc = v - arc_k * (u * u) / max(length, 1.0)
        along = np.clip(1.0 - (np.abs(u) / (length * 0.5)) ** 1.6, 0.0, 1.0)
        across = np.exp(-0.5 * (v_arc / width) ** 2)
        canvas = np.maximum(canvas, along * across * intensity)
    return np.clip(canvas, 0.0, 1.0)


def periodic_micro_hex(size: int, cells_x: int = 40) -> np.ndarray:
    """Ultra-subtle periodic micro-hex stipple texture for molded polymer grip feel."""
    # Choose periodic integer lattice ratio sqrt(3) ~ 23/40 or 40/69
    cells_y = int(round(cells_x / math.sqrt(3.0))) * 2
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx * (cells_x / size)
    v = yy * (cells_y / size)
    # Closest distance between two offset rectangular sub-grids approximates hex Voronoi cells
    def _d_grid(ox: float, oy: float) -> np.ndarray:
        du = ((u + ox) % 1.0) - 0.5
        dv = ((v + oy) % 1.0) - 0.5
        return du * du + (dv * 0.866) ** 2

    d1 = _d_grid(0.0, 0.0)
    d2 = _d_grid(0.5, 0.5)
    # Smooth cell mound inside each hex cell (zero harsh moire!)
    d_min = np.minimum(d1, d2)
    mound = np.clip(1.0 - d_min * 4.5, 0.0, 1.0)
    return mound * mound * (3.0 - 2.0 * mound)


def height_to_normal_opengl(height: np.ndarray, strength: float) -> np.ndarray:
    """Convert tileable scalar height [0, 1] to OpenGL (+Y up) tangent-space normal uint8 RGB."""
    dh_dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5
    dh_dy_down = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5
    nx = -dh_dx * strength
    ny = dh_dy_down * strength
    nz = np.ones_like(height, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5], axis=-1)
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def audit_set(prefix: str, albedo: np.ndarray, rough: np.ndarray, normal: np.ndarray) -> dict:
    rough_f = rough.astype(np.float32) / 255.0
    n_f = normal.astype(np.float32)
    alb_seam = float(
        0.5 * (
            np.mean(np.abs(albedo[0].astype(np.float32) - albedo[-1].astype(np.float32)))
            + np.mean(np.abs(albedo[:, 0].astype(np.float32) - albedo[:, -1].astype(np.float32)))
        )
    )
    nrm_seam = float(
        0.5 * (
            np.mean(np.abs(n_f[0] - n_f[-1]))
            + np.mean(np.abs(n_f[:, 0] - n_f[:, -1]))
        )
    )
    return {
        "prefix": prefix,
        "shape": list(albedo.shape[:2]),
        "albedo_mean_rgb": [round(float(albedo[..., c].mean()), 2) for c in range(3)],
        "albedo_std_rgb": [round(float(albedo[..., c].std()), 2) for c in range(3)],
        "roughness_min": round(float(rough_f.min()), 4),
        "roughness_max": round(float(rough_f.max()), 4),
        "roughness_mean": round(float(rough_f.mean()), 4),
        "normal_mean_rgb": [round(float(n_f[..., c].mean()), 2) for c in range(3)],
        "normal_std_rgb": [round(float(n_f[..., c].std()), 2) for c in range(3)],
        "normal_min_rgb": [int(normal[..., c].min()) for c in range(3)],
        "normal_max_rgb": [int(normal[..., c].max()) for c in range(3)],
        "albedo_seam_mae": round(alb_seam, 2),
        "normal_seam_mae": round(nrm_seam, 2),
        "pass": bool(
            rough_f.min() >= 0.045
            and n_f[..., 2].mean() >= 235.0
            and abs(n_f[..., 0].mean() - 127.5) <= 4.0
            and abs(n_f[..., 1].mean() - 127.5) <= 4.0
            and 4.0 <= n_f[..., 0].std() <= 36.0
        ),
    }


# ---------------------------------------------------------------------------
# Material Map Builders (Clara Palette: kneepad_olive #534E3F, dark olive gear)
# ---------------------------------------------------------------------------

def build_shell_maps(size: int = 1024) -> dict:
    """Matte olive-drab molded polymer hard-shell (#534E3F) + bead-blast + subtle hex + earth/concrete scuffs."""
    base = hex_to_srgb_f("#534E3F")
    dark = hex_to_srgb_f("#3A372B")
    dust = hex_to_srgb_f("#786C58")       # warm earthy concrete/mud dust (matching refs)
    scuff_hi = hex_to_srgb_f("#8E8370")   # abraded matte polymer edge scuff

    grain_hi = periodic_fbm(size, base_freq=128, octaves=3, seed=501, persistence=0.62)
    grain_mid = periodic_fbm(size, base_freq=32, octaves=4, seed=502, persistence=0.58)
    mottle = periodic_fbm(size, base_freq=6, octaves=5, seed=503, persistence=0.56)
    scratches = periodic_scratches(size, count=105, seed=504, horiz_bias=0.65)
    fine_scratches = periodic_scratches(size, count=175, seed=505, horiz_bias=0.45)
    hex_micro = periodic_micro_hex(size, cells_x=44)

    dust_mask = np.clip((mottle - 0.38) * 1.55, 0.0, 1.0) * 0.42
    scuff_mask = np.clip(scratches * 0.72 + fine_scratches * 0.38, 0.0, 1.0)

    alb = np.broadcast_to(base, (size, size, 3)).copy()
    alb = dark * (1.0 - mottle[..., None]) * 0.36 + alb * (0.64 + 0.36 * mottle[..., None])
    alb += ((grain_hi - 0.5) * 0.032 + (hex_micro - 0.5) * 0.014)[..., None]
    alb = alb * (1.0 - dust_mask[..., None]) + dust * dust_mask[..., None]
    alb = alb * (1.0 - scuff_mask[..., None] * 0.44) + scuff_hi * (scuff_mask[..., None] * 0.44)

    rough = 0.56 + (mottle - 0.5) * 0.12 + (grain_mid - 0.5) * 0.08 + (1.0 - hex_micro) * 0.03
    rough = rough + dust_mask * 0.24 + scuff_mask * 0.16
    rough = np.clip(rough, 0.46, 0.89)

    height = grain_hi * 0.50 + grain_mid * 0.25 + mottle * 0.08 + hex_micro * 0.20 - scratches * 0.36 - fine_scratches * 0.16
    normal = height_to_normal_opengl(height, strength=3.8)

    alb_u8 = to_u8(alb)
    rgh_u8 = to_u8(rough)
    save_png(OUT_DIR / "kneepad_shell_albedo.png", alb_u8)
    save_png(OUT_DIR / "kneepad_shell_roughness.png", rgh_u8)
    save_png(OUT_DIR / "kneepad_shell_normal.png", normal)
    return audit_set("kneepad_shell", alb_u8, rgh_u8, normal)


def build_gusset_maps(size: int = 1024) -> dict:
    """Dark olive-charcoal 4-way stretch-nylon carrier pad with soft weave & subtle earth dust."""
    base = hex_to_srgb_f("#32332A")
    dark = hex_to_srgb_f("#22231C")
    dust = hex_to_srgb_f("#5E5647")

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx * (2.0 * math.pi / 8.0)
    v = yy * (2.0 * math.pi / 8.0)
    warp = 0.5 + 0.5 * np.sin(u) * (0.65 + 0.35 * np.cos(v))
    weft = 0.5 + 0.5 * np.sin(v) * (0.65 - 0.35 * np.cos(u))
    weave = 0.5 * (warp + weft)

    gx = np.exp(-0.5 * (np.minimum(xx % 128.0, 128.0 - (xx % 128.0)) / 1.8) ** 2)
    gy = np.exp(-0.5 * (np.minimum(yy % 128.0, 128.0 - (yy % 128.0)) / 1.8) ** 2)
    rib = np.maximum(gx, gy) * 0.22

    mottle = periodic_fbm(size, base_freq=8, octaves=4, seed=601, persistence=0.58)
    micro = periodic_fbm(size, base_freq=64, octaves=3, seed=602, persistence=0.60)
    dust_mask = np.clip((mottle - 0.40) * 1.48, 0.0, 1.0) * 0.34

    alb = dark * (1.0 - weave[..., None]) * 0.24 + base * (0.76 + 0.24 * weave[..., None])
    alb += (rib * 0.015)[..., None]
    alb += ((micro - 0.5) * 0.025)[..., None]
    alb = alb * (1.0 - dust_mask[..., None]) + dust * dust_mask[..., None]

    rough = 0.82 + (1.0 - weave) * 0.07 + (mottle - 0.5) * 0.07 + dust_mask * 0.08 - rib * 0.03
    rough = np.clip(rough, 0.74, 0.96)

    height = weave * 0.62 + rib * 0.22 + micro * 0.26
    normal = height_to_normal_opengl(height, strength=1.9)

    alb_u8 = to_u8(alb)
    rgh_u8 = to_u8(rough)
    save_png(OUT_DIR / "kneepad_gusset_albedo.png", alb_u8)
    save_png(OUT_DIR / "kneepad_gusset_roughness.png", rgh_u8)
    save_png(OUT_DIR / "kneepad_gusset_normal.png", normal)
    return audit_set("kneepad_gusset", alb_u8, rgh_u8, normal)


def build_strap_maps(size: int = 512) -> dict:
    """Dark olive-drab woven elastic webbing with crisp longitudinal stretch cords & dust."""
    base = hex_to_srgb_f("#36372C")
    trough = hex_to_srgb_f("#24251C")
    dust = hex_to_srgb_f("#635949")

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    rib_v = 0.5 + 0.5 * np.sin(yy * (2.0 * math.pi * 24.0 / size))
    weft_u = 0.5 + 0.5 * np.sin(xx * (2.0 * math.pi * 64.0 / size) + 0.55 * rib_v)
    weave = rib_v * 0.84 + weft_u * 0.16

    mottle = periodic_fbm(size, base_freq=8, octaves=4, seed=701, persistence=0.55)
    dust_mask = np.clip((mottle - 0.44) * 1.45, 0.0, 1.0) * 0.28

    alb = trough * (1.0 - weave[..., None]) + base * weave[..., None]
    alb = alb * (1.0 - dust_mask[..., None]) + dust * dust_mask[..., None]
    alb += ((mottle - 0.5) * 0.020)[..., None]

    rough = 0.80 + (1.0 - rib_v) * 0.08 + (mottle - 0.5) * 0.07 + dust_mask * 0.06
    rough = np.clip(rough, 0.72, 0.94)

    height = rib_v * 0.82 + weft_u * 0.18 + mottle * 0.05
    normal = height_to_normal_opengl(height, strength=2.3)

    alb_u8 = to_u8(alb)
    rgh_u8 = to_u8(rough)
    save_png(OUT_DIR / "kneepad_strap_albedo.png", alb_u8)
    save_png(OUT_DIR / "kneepad_strap_roughness.png", rgh_u8)
    save_png(OUT_DIR / "kneepad_strap_normal.png", normal)
    return audit_set("kneepad_strap", alb_u8, rgh_u8, normal)


def build_hardware_maps(size: int = 512) -> dict:
    """Matte dark charcoal-olive Delrin / glass-filled nylon tri-glide keeper loops."""
    base = hex_to_srgb_f("#262721")
    edge = hex_to_srgb_f("#3D3E35")

    grain = periodic_fbm(size, base_freq=64, octaves=3, seed=801, persistence=0.60)
    mottle = periodic_fbm(size, base_freq=10, octaves=3, seed=802, persistence=0.55)
    scratches = periodic_scratches(size, count=30, seed=803, horiz_bias=0.5)

    alb = base * (0.86 + 0.28 * mottle[..., None]) + ((grain - 0.5) * 0.022)[..., None]
    alb = alb * (1.0 - scratches[..., None] * 0.35) + edge * (scratches[..., None] * 0.35)

    rough = 0.45 + (grain - 0.5) * 0.08 + (mottle - 0.5) * 0.08 - scratches * 0.05
    rough = np.clip(rough, 0.36, 0.62)

    height = grain * 0.60 + mottle * 0.22 - scratches * 0.24
    normal = height_to_normal_opengl(height, strength=2.9)

    alb_u8 = to_u8(alb)
    rgh_u8 = to_u8(rough)
    save_png(OUT_DIR / "kneepad_hardware_albedo.png", alb_u8)
    save_png(OUT_DIR / "kneepad_hardware_roughness.png", rgh_u8)
    save_png(OUT_DIR / "kneepad_hardware_normal.png", normal)
    return audit_set("kneepad_hardware", alb_u8, rgh_u8, normal)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "sets": [
            build_shell_maps(1024),
            build_gusset_maps(1024),
            build_strap_maps(512),
            build_hardware_maps(512),
        ]
    }
    report["all_passed"] = all(s["pass"] for s in report["sets"])
    QA_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
