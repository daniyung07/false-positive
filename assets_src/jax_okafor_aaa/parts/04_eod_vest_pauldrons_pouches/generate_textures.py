"""Generate seamless tileable PBR texture sets for #05 Jax 'Rhino' Okafor (1.95 m)
04_eod_vest_pauldrons_pouches (EOD-9 ballistic vest, collar, MOLLE, pouches, comms,
shotgun shells, gunmetal carabiner, urban-camo deltoid pauldrons, elbow pads).

Runs with Blender's bundled Python 3.13 (NumPy 2.x, pure stdlib PNG writer — no lock needed):
  /home/antigravity/tools/blender5/5.3/python/bin/python3.13 \
      assets_src/jax_okafor_aaa/parts/04_eod_vest_pauldrons_pouches/generate_textures.py

Texture sets written to textures/ (all OpenGL +Y tangent-space normals, mean_B > 200,
roughness strictly >= 0.045 linear [>= 12/255]):
  1. cordura_1000d_{albedo,normal,roughness}.png       (1024x1024, #393A3A, rough 0.74-0.90)
  2. molle_webbing_{albedo,normal,roughness}.png       (1024x1024, #2A2B2A, rough 0.78-0.92)
  3. velcro_loop_{albedo,normal,roughness}.png         (512x512,   #232526, rough 0.88-0.96)
  4. pauldron_camo_ripstop_{albedo,normal,roughness}.png (1024x1024, 4-tone urban camo)
  5. armor_polymer_{albedo,normal,roughness}.png       (1024x1024, #242628, rough 0.42-0.60)
  6. gunmetal_brushed_{albedo,normal,roughness}.png    (512x512,   #696E6F, rough 0.24-0.40)
  7. shell_crimson_{albedo,normal,roughness}.png       (512x512,   #543D3C, rough 0.30-0.46)
  8. shell_brass_{albedo,normal,roughness}.png         (512x512,   #98856D, rough 0.18-0.34)
"""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import numpy as np

PART_DIR = Path(__file__).resolve().parent
OUT_DIR = PART_DIR / "textures"


def _hex_to_rgb01(h: str) -> np.ndarray:
    s = h.lstrip("#")
    return np.array([int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def _write_png_rgb_u8(path: Path, arr_u8: np.ndarray) -> None:
    h, w, c = arr_u8.shape
    assert c == 3 and arr_u8.dtype == np.uint8
    raw = np.empty((h, w * 3 + 1), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = arr_u8.reshape(h, w * 3)
    comp = zlib.compress(raw.tobytes(), level=6)

    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", comp) + chunk(b"IEND", b""))


def _write_png_gray_u8(path: Path, arr_u8: np.ndarray) -> None:
    arr_u8 = np.clip(arr_u8, 16, 250).astype(np.uint8)  # hard >= 0.062 roughness safety
    _write_png_rgb_u8(path, np.repeat(arr_u8[:, :, None], 3, axis=2))


def _periodic_value_noise(h: int, w: int, gy: int, gx: int, rng: np.random.Generator) -> np.ndarray:
    grid = rng.random((gy, gx), dtype=np.float32)
    ys = np.linspace(0.0, gy, h, endpoint=False, dtype=np.float32)
    xs = np.linspace(0.0, gx, w, endpoint=False, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32) % gy
    x0 = np.floor(xs).astype(np.int32) % gx
    y1 = (y0 + 1) % gy
    x1 = (x0 + 1) % gx
    fy = ys - np.floor(ys)
    fx = xs - np.floor(xs)
    wy = (fy * fy * (3.0 - 2.0 * fy))[:, None]
    wx = (fx * fx * (3.0 - 2.0 * fx))[None, :]
    top = grid[y0[:, None], x0[None, :]] * (1.0 - wx) + grid[y0[:, None], x1[None, :]] * wx
    bot = grid[y1[:, None], x0[None, :]] * (1.0 - wx) + grid[y1[:, None], x1[None, :]] * wx
    return top * (1.0 - wy) + bot * wy


def _periodic_fbm(h: int, w: int, octaves: list[tuple[int, int, float]], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), dtype=np.float32)
    tot = 0.0
    for gy, gx, wt in octaves:
        out += _periodic_value_noise(h, w, gy, gx, rng) * wt
        tot += wt
    return out / max(tot, 1e-6)


def _periodic_box_blur(arr: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return arr
    out = arr.astype(np.float32).copy()
    k = 2 * radius + 1
    acc = np.zeros_like(out)
    for d in range(-radius, radius + 1):
        acc += np.roll(out, d, axis=1)
    out = acc / k
    acc.fill(0.0)
    for d in range(-radius, radius + 1):
        acc += np.roll(out, d, axis=0)
    return acc / k


def _height_to_opengl_normal(height: np.ndarray, strength: float) -> np.ndarray:
    dh_du = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * (0.5 * strength)
    dh_dv = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) * (0.5 * strength)
    nx = -dh_du
    ny = -dh_dv
    nz = np.ones_like(height, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    rgb = np.stack([(nx * inv_len) * 0.5 + 0.5, (ny * inv_len) * 0.5 + 0.5, (nz * inv_len) * 0.5 + 0.5], axis=-1)
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def _stats(name: str, nrm_u8: np.ndarray, rough_u8: np.ndarray) -> dict:
    a = nrm_u8.astype(np.float32)
    r = rough_u8.astype(np.float32) / 255.0
    return {
        "set": name,
        "mean_R": round(float(a[:, :, 0].mean()), 2),
        "mean_G": round(float(a[:, :, 1].mean()), 2),
        "mean_B": round(float(a[:, :, 2].mean()), 2),
        "std_R": round(float(a[:, :, 0].std()), 2),
        "std_G": round(float(a[:, :, 1].std()), 2),
        "rough_min": round(float(r.min()), 4),
        "rough_max": round(float(r.max()), 4),
    }


def _save_set(prefix: str, albedo_01: np.ndarray, height: np.ndarray, normal_strength: float, rough_01: np.ndarray) -> dict:
    alb_u8 = np.clip(np.round(albedo_01 * 255.0), 0, 255).astype(np.uint8)
    nrm_u8 = _height_to_opengl_normal(height, normal_strength)
    rgh_u8 = np.clip(np.round(np.maximum(0.063, rough_01) * 255.0), 16, 250).astype(np.uint8)
    _write_png_rgb_u8(OUT_DIR / f"{prefix}_albedo.png", alb_u8)
    _write_png_rgb_u8(OUT_DIR / f"{prefix}_normal.png", nrm_u8)
    _write_png_gray_u8(OUT_DIR / f"{prefix}_roughness.png", rgh_u8)
    return _stats(prefix, nrm_u8, rgh_u8)


def build_cordura_1000d(res: int = 1024) -> dict:
    """Heavy 1000D ballistic nylon basketweave (#393A3A) with subtle concrete dust & wear."""
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u, v = xx / res, yy / res
    cells = 96.0  # ~2.5 mm basketweave pitch across 0.24 m tile
    pu, pv = u * cells, v * cells
    iu = np.floor(pu).astype(np.int32)
    iv = np.floor(pv).astype(np.int32)
    fu = (pu % 1.0) - 0.5
    fv = (pv % 1.0) - 0.5
    parity = ((iu + iv) & 1).astype(np.float32)

    warp = np.cos(fu * np.pi) * (0.55 + 0.45 * np.cos(fv * 2.0 * np.pi))
    weft = np.cos(fv * np.pi) * (0.55 + 0.45 * np.cos(fu * 2.0 * np.pi))
    weave = np.where(parity > 0.5, warp, weft)
    weave = np.clip(0.5 + 0.5 * weave, 0.0, 1.0)

    # Secondary sub-yarn twist + gentle cloth crease macro
    sub_twist = np.sin((pu + pv) * 4.0 * np.pi) * 0.08
    macro = _periodic_fbm(res, res, [(6, 6, 0.45), (14, 14, 0.35), (32, 32, 0.20)], seed=401)
    dust = _periodic_fbm(res, res, [(8, 8, 0.40), (24, 24, 0.35), (64, 64, 0.25)], seed=402)
    height = np.clip(0.62 * weave + sub_twist + 0.28 * macro, 0.0, 1.0)

    base = _hex_to_rgb01("#393A3A")
    dust_col = np.array([0.33, 0.33, 0.32], dtype=np.float32)
    albedo = base[None, None, :] * (0.82 + 0.32 * weave[:, :, None]) * (0.90 + 0.20 * macro[:, :, None])
    dust_mask = np.clip((dust - 0.62) * 1.4, 0.0, 0.22)[:, :, None]
    albedo = albedo * (1.0 - dust_mask) + dust_col[None, None, :] * dust_mask

    rough = 0.78 + 0.10 * (1.0 - weave) + 0.04 * (macro - 0.5)
    return _save_set("cordura_1000d", albedo, height, normal_strength=2.6, rough_01=rough)


def build_molle_webbing(res: int = 1024) -> dict:
    """Mil-spec 1-inch nylon PALS/MOLLE webbing (#2A2B2A) with crisp herringbone/twill cords."""
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u, v = xx / res, yy / res
    # Horizontal warp ribs along U, fine twill chevron weave along V
    rib_v = 0.5 + 0.5 * np.sin(v * 2.0 * np.pi * 64.0)
    herring = np.where(((np.floor(v * 16.0).astype(np.int32)) & 1) == 0, u + v * 0.5, u - v * 0.5)
    twill = 0.5 + 0.5 * np.sin(herring * 2.0 * np.pi * 128.0)
    # Selvedge thicker border lines running along periodic strip divisions
    selvedge_p = np.minimum((v * 8.0) % 1.0, 1.0 - ((v * 8.0) % 1.0))
    selvedge = np.exp(-((selvedge_p / 0.055) ** 2)).astype(np.float32)

    macro = _periodic_fbm(res, res, [(6, 6, 0.5), (18, 18, 0.3), (48, 48, 0.2)], seed=409)
    height = np.clip(0.45 * rib_v + 0.32 * twill + 0.16 * selvedge + 0.14 * macro, 0.0, 1.0)

    base = _hex_to_rgb01("#2A2B2A")
    albedo = base[None, None, :] * (0.84 + 0.28 * height[:, :, None]) * (0.93 + 0.14 * macro[:, :, None])
    rough = 0.80 + 0.10 * (1.0 - twill) + 0.04 * macro
    return _save_set("molle_webbing", albedo, height, normal_strength=2.9, rough_01=rough)


def build_velcro_loop(res: int = 512) -> dict:
    """Deep matte charcoal loop-pile Velcro panel (#242627) with isotropic fiber tuft noise."""
    fuzz_hi = _periodic_fbm(res, res, [(64, 64, 0.40), (128, 128, 0.35), (256, 256, 0.25)], seed=415)
    fuzz_lo = _periodic_fbm(res, res, [(12, 12, 0.55), (32, 32, 0.45)], seed=416)
    height = np.clip(0.66 * fuzz_hi + 0.34 * fuzz_lo, 0.0, 1.0)
    base = _hex_to_rgb01("#232526")
    albedo = base[None, None, :] * (0.76 + 0.44 * height[:, :, None])
    rough = 0.89 + 0.07 * (1.0 - fuzz_hi)
    return _save_set("velcro_loop", albedo, height, normal_strength=3.4, rough_01=rough)


def build_pauldron_camo_ripstop(res: int = 1024) -> dict:
    """4-tone urban digital camo ripstop matching 02_camo_bdu_uniform swatches for deltoid pauldrons."""
    G = 64
    rng = np.random.default_rng(20260404)
    f_macro = _periodic_fbm(G, G, [(4, 3, 0.50), (8, 5, 0.32), (16, 10, 0.18)], seed=511)
    f_mid = _periodic_fbm(G, G, [(10, 6, 0.45), (20, 12, 0.35), (32, 18, 0.20)], seed=512)
    f_speck = _periodic_fbm(G, G, [(32, 16, 0.55), (64, 32, 0.45)], seed=513)
    f_rand = rng.random((G, G), dtype=np.float32)
    f_rand_h = 0.55 * f_rand + 0.45 * np.roll(f_rand, 1, axis=1)
    field = 0.38 * f_macro + 0.34 * f_mid + 0.16 * f_speck + 0.12 * f_rand_h

    cid = np.zeros((G, G), dtype=np.uint8)
    cid[field >= float(np.quantile(field, 0.24))] = 1
    cid[field >= float(np.quantile(field, 0.58))] = 2
    cid[field >= float(np.quantile(field, 0.86))] = 3

    for _ in range(300):
        cy = int(rng.integers(0, G))
        cx = int(rng.integers(0, G))
        pw = int(rng.choice([1, 2, 2, 3], p=[0.24, 0.40, 0.22, 0.14]))
        ph = int(rng.choice([1, 1, 2], p=[0.60, 0.25, 0.15]))
        val = int(rng.choice([0, 1, 2, 3], p=[0.25, 0.33, 0.27, 0.15]))
        for dy in range(ph):
            for dx in range(pw):
                cid[(cy + dy) % G, (cx + dx) % G] = val

    scale = res // G
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u, v = xx / res, yy / res
    jy = _periodic_fbm(res, res, [(64, 64, 0.6), (128, 128, 0.4)], seed=514)
    jx = _periodic_fbm(res, res, [(64, 64, 0.6), (128, 128, 0.4)], seed=515)
    iy = np.floor(((yy + (jy - 0.5) * 2.2) % res) / scale).astype(np.int32) % G
    ix = np.floor(((xx + (jx - 0.5) * 2.2) % res) / scale).astype(np.int32) % G

    palette = np.stack([
        _hex_to_rgb01("#141517"),
        _hex_to_rgb01("#2D2F30"),
        _hex_to_rgb01("#565857"),
        _hex_to_rgb01("#8F918C"),
    ], axis=0)
    albedo = palette[cid[iy, ix]]
    albedo = 0.74 * albedo + 0.26 * _periodic_box_blur(albedo, radius=1)
    albedo *= 0.88  # slightly darker weathered finish matching ballistic shoulder pad shading

    RIP_CELLS = 64
    pu = (u * RIP_CELLS) % 1.0
    pv = (v * RIP_CELLS) % 1.0
    du = np.minimum(pu, 1.0 - pu)
    dv = np.minimum(pv, 1.0 - pv)
    cord = np.maximum(np.exp(-((du / 0.068) ** 2)), np.exp(-((dv / 0.068) ** 2))).astype(np.float32)
    weave = _periodic_fbm(res, res, [(128, 128, 0.5), (256, 256, 0.5)], seed=516)
    height = np.clip(0.55 * cord + 0.30 * weave + 0.15 * jy, 0.0, 1.0)
    albedo *= (0.94 + 0.12 * cord[:, :, None])
    rough = 0.79 + 0.09 * (1.0 - cord) + 0.04 * (weave - 0.5)
    return _save_set("pauldron_camo_ripstop", albedo, height, normal_strength=2.2, rough_01=rough)


def build_armor_polymer(res: int = 1024) -> dict:
    """Injection-molded matte-black polymer shell with bead-blast stipple & light edge scuffs."""
    stipple = _periodic_fbm(res, res, [(96, 96, 0.42), (192, 192, 0.34), (320, 320, 0.24)], seed=421)
    macro = _periodic_fbm(res, res, [(8, 8, 0.50), (20, 20, 0.32), (48, 48, 0.18)], seed=422)
    scuff = _periodic_fbm(res, res, [(14, 42, 0.55), (36, 96, 0.45)], seed=423)
    scuff_m = np.clip((scuff - 0.66) * 2.2, 0.0, 0.38)
    height = np.clip(0.68 * stipple + 0.22 * macro - 0.12 * scuff_m, 0.0, 1.0)

    base = _hex_to_rgb01("#27292C")
    scuff_col = _hex_to_rgb01("#4B4F53")
    albedo = base[None, None, :] * (0.88 + 0.22 * macro[:, :, None])
    albedo = albedo * (1.0 - scuff_m[:, :, None] * 0.55) + scuff_col[None, None, :] * (scuff_m[:, :, None] * 0.55)
    rough = 0.46 + 0.12 * stipple - 0.08 * scuff_m
    return _save_set("armor_polymer", albedo, height, normal_strength=1.8, rough_01=rough)


def build_gunmetal_brushed(res: int = 512) -> dict:
    """Brushed forged gunmetal steel (#696E6F) for D-ring carabiner."""
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    streak = _periodic_fbm(res, res, [(128, 8, 0.55), (256, 16, 0.45)], seed=431)
    wear = _periodic_fbm(res, res, [(8, 8, 0.55), (24, 24, 0.45)], seed=432)
    height = np.clip(0.65 * streak + 0.35 * wear, 0.0, 1.0)
    base = _hex_to_rgb01("#696E6F")
    albedo = base[None, None, :] * (0.86 + 0.26 * height[:, :, None])
    rough = 0.25 + 0.13 * (1.0 - streak) + 0.04 * (wear - 0.5)
    return _save_set("gunmetal_brushed", albedo, height, normal_strength=1.6, rough_01=rough)


def build_shell_crimson(res: int = 512) -> dict:
    """Dark crimson/oxblood ribbed 12ga shotgun polymer hull (#543D3C)."""
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = xx / res
    flutes = 0.5 + 0.5 * np.sin(u * 2.0 * np.pi * 40.0)
    micro = _periodic_fbm(res, res, [(16, 16, 0.5), (48, 48, 0.5)], seed=441)
    height = np.clip(0.70 * flutes + 0.30 * micro, 0.0, 1.0)
    base = _hex_to_rgb01("#613938")  # slight rich oxblood lift matching front.jpg under AgX
    albedo = base[None, None, :] * (0.80 + 0.34 * flutes[:, :, None]) * (0.92 + 0.16 * micro[:, :, None])
    rough = 0.32 + 0.12 * (1.0 - flutes) + 0.04 * micro
    return _save_set("shell_crimson", albedo, height, normal_strength=2.2, rough_01=rough)


def build_shell_brass(res: int = 512) -> dict:
    """Turned brass shotgun shell headstamp (#98856D) with subtle lathe grooves & tarnish."""
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    v = yy / res
    lathe = 0.5 + 0.5 * np.sin(v * 2.0 * np.pi * 96.0)
    patina = _periodic_fbm(res, res, [(10, 10, 0.50), (28, 28, 0.30), (64, 64, 0.20)], seed=451)
    height = np.clip(0.55 * lathe + 0.45 * patina, 0.0, 1.0)
    base = _hex_to_rgb01("#A7916B")  # rich brushed metallic brass matching refs under AgX
    albedo = base[None, None, :] * (0.82 + 0.28 * patina[:, :, None])
    rough = 0.19 + 0.14 * (1.0 - patina) + 0.04 * lathe
    return _save_set("shell_brass", albedo, height, normal_strength=1.4, rough_01=rough)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = [
        build_cordura_1000d(1024),
        build_molle_webbing(1024),
        build_velcro_loop(512),
        build_pauldron_camo_ripstop(1024),
        build_armor_polymer(1024),
        build_gunmetal_brushed(512),
        build_shell_crimson(512),
        build_shell_brass(512),
    ]
    stats_path = PART_DIR / "_texture_generation_stats.json"
    stats_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for r in report:
        print(
            f"[tex] {r['set']:22s} mean_B={r['mean_B']:6.2f} "
            f"mean_R={r['mean_R']:6.2f} mean_G={r['mean_G']:6.2f} "
            f"std_R={r['std_R']:5.2f} rough=[{r['rough_min']:.3f},{r['rough_max']:.3f}]"
        )


if __name__ == "__main__":
    main()
