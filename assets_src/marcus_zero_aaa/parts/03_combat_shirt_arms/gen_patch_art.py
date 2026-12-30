"""Generate crisp 1024x1024 embroidered Fireteam Zero tactical morale patch (albedo, height, roughness).

Low-visibility dark olive-charcoal palette matching refs/left_profile.jpg, with merrowed stitched
perimeter, clean tactical wolf/skull crest, beveled feathered wings, and crisp 'ZERO' header.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

OUT_DIR = Path(__file__).resolve().parent / "textures"
SIZE = 1024


def shield_polygon(cx: float, cy: float, w: float, h: float, inset: float = 0.0) -> list[tuple[float, float]]:
    hw = w * 0.5 - inset
    hh = h * 0.5 - inset
    return [
        (cx - hw * 0.86, cy - hh * 0.88),
        (cx - hw * 0.40, cy - hh * 0.96),
        (cx, cy - hh * 0.98),
        (cx + hw * 0.40, cy - hh * 0.96),
        (cx + hw * 0.86, cy - hh * 0.88),
        (cx + hw * 0.97, cy - hh * 0.68),
        (cx + hw * 0.94, cy + hh * 0.08),
        (cx + hw * 0.78, cy + hh * 0.40),
        (cx + hw * 0.48, cy + hh * 0.70),
        (cx, cy + hh * 0.98),
        (cx - hw * 0.48, cy + hh * 0.70),
        (cx - hw * 0.78, cy + hh * 0.40),
        (cx - hw * 0.94, cy + hh * 0.08),
        (cx - hw * 0.97, cy - hh * 0.68),
    ]


def smooth_curve(pts: list[tuple[float, float]], iters: int = 2) -> list[tuple[float, float]]:
    cur = list(pts)
    for _ in range(iters):
        nxt = []
        n = len(cur)
        for i in range(n):
            p0 = cur[i]
            p1 = cur[(i + 1) % n]
            nxt.append((0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]))
            nxt.append((0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]))
        cur = nxt
    return cur


def draw_merrowed_border(draw_c, draw_h, pts, color_base, color_hi, h_val=238, width=36, step=8):
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        dx, dy = x1 - x0, y1 - y0
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-4:
            continue
        nx, ny = dy / seg_len, -dx / seg_len
        count = max(2, int(seg_len / step))
        for k in range(count):
            t = k / count
            px, py = x0 + dx * t, y0 + dy * t
            a = (px - nx * (width * 0.52), py - ny * (width * 0.52))
            b = (px + nx * (width * 0.52), py + ny * (width * 0.52))
            c = color_hi if (k % 2 == 0) else color_base
            draw_c.line([a, b], fill=c, width=6)
            draw_h.line([a, b], fill=h_val if (k % 2 == 0) else h_val - 48, width=6)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    cx, cy = SIZE * 0.5, SIZE * 0.5

    albedo = Image.new("RGB", (SIZE, SIZE), (34, 37, 33))
    height = Image.new("L", (SIZE, SIZE), 40)
    rough = Image.new("L", (SIZE, SIZE), 232)

    da = ImageDraw.Draw(albedo)
    dh = ImageDraw.Draw(height)
    dr = ImageDraw.Draw(rough)

    # Diagonal cordura twill backing
    for i in range(-SIZE, SIZE * 2, 5):
        v = 32 + ((i // 5) % 2) * 7
        da.line([(i, 0), (i - SIZE, SIZE)], fill=(v, v + 3, v), width=2)
        dh.line([(i, 0), (i - SIZE, SIZE)], fill=34 + ((i // 5) % 2) * 14, width=2)

    outer_pts = shield_polygon(cx, cy, 900, 940, inset=0)
    inner_pts = shield_polygon(cx, cy, 900, 940, inset=56)
    panel_pts = shield_polygon(cx, cy, 900, 940, inset=74)

    da.polygon(outer_pts, fill=(44, 48, 42))
    dh.polygon(outer_pts, fill=92)
    da.polygon(panel_pts, fill=(36, 40, 35))
    dh.polygon(panel_pts, fill=58)

    # Satin weave inside patch field
    bg_mask = Image.new("L", (SIZE, SIZE), 0)
    ImageDraw.Draw(bg_mask).polygon(panel_pts, fill=255)
    stripe = Image.new("RGB", (SIZE, SIZE), (36, 40, 35))
    stripe_h = Image.new("L", (SIZE, SIZE), 58)
    ds = ImageDraw.Draw(stripe)
    dsh = ImageDraw.Draw(stripe_h)
    for y in range(-SIZE, SIZE * 2, 5):
        j = rng.randint(-4, 4)
        ds.line([(0, y), (SIZE, y + int(SIZE * 0.24))], fill=(38 + j, 42 + j, 36 + j), width=2)
        dsh.line([(0, y), (SIZE, y + int(SIZE * 0.24))], fill=60 + j * 3, width=2)
    albedo.paste(stripe, (0, 0), bg_mask)
    height.paste(stripe_h, (0, 0), bg_mask)

    # Inner double stitched tactical frame line
    da.line(inner_pts + [inner_pts[0]], fill=(108, 114, 98), width=10)
    dh.line(inner_pts + [inner_pts[0]], fill=185, width=10)

    # Create crest layer so satin stitch overlay stays strictly inside embroidered threads
    emblem_mask = Image.new("L", (SIZE, SIZE), 0)
    de = ImageDraw.Draw(emblem_mask)

    # Stylized swept tactical wings (tapered organic blades, NOT flat rectangles!)
    for side in (-1, 1):
        wings = [
            [(cx + side * 68, cy - 60), (cx + side * 290, cy - 172), (cx + side * 320, cy - 142),
             (cx + side * 224, cy - 78), (cx + side * 126, cy - 22)],
            [(cx + side * 98, cy - 4), (cx + side * 282, cy - 62), (cx + side * 260, cy - 18),
             (cx + side * 176, cy + 20), (cx + side * 110, cy + 32)],
            [(cx + side * 100, cy + 52), (cx + side * 224, cy + 22), (cx + side * 194, cy + 68),
             (cx + side * 118, cy + 92)],
        ]
        for idx, wp in enumerate(wings):
            shade = (118 - idx * 8, 124 - idx * 8, 107 - idx * 7)
            de.polygon(wp, fill=245)
            da.polygon(wp, fill=shade)
            dh.polygon(wp, fill=192 - idx * 12)
            # Highlight upper feather edge
            da.line([wp[0], wp[1]], fill=(144, 150, 132), width=5)
            dh.line([wp[0], wp[1]], fill=222, width=5)
            da.line(wp + [wp[0]], fill=(44, 48, 41), width=4)

    # Crossed tactical lower chevron & blades
    chev1 = [
        (cx - 188, cy + 168), (cx, cy + 286), (cx + 188, cy + 168),
        (cx + 162, cy + 132), (cx, cy + 236), (cx - 162, cy + 132),
    ]
    chev2 = [
        (cx - 122, cy + 246), (cx, cy + 328), (cx + 122, cy + 246),
        (cx + 102, cy + 216), (cx, cy + 288), (cx - 102, cy + 216),
    ]
    for cp in (chev1, chev2):
        de.polygon(cp, fill=255)
        da.polygon(cp, fill=(122, 128, 110))
        dh.polygon(cp, fill=202)
        da.line(cp + [cp[0]], fill=(46, 50, 44), width=4)

    # Organic smoothed tactical skull cranium + zygomatic cheekbones + mandible
    cranium_raw = [
        (cx - 98, cy - 88), (cx - 94, cy - 148), (cx - 62, cy - 186), (cx, cy - 196),
        (cx + 62, cy - 186), (cx + 94, cy - 148), (cx + 98, cy - 88),
        (cx + 114, cy - 26), (cx + 104, cy + 26), (cx + 76, cy + 56),
        (cx + 66, cy + 116), (cx + 46, cy + 160), (cx, cy + 168),
        (cx - 46, cy + 160), (cx - 66, cy + 116), (cx - 76, cy + 56),
        (cx - 104, cy + 26), (cx - 114, cy - 26),
    ]
    cranium = smooth_curve(cranium_raw, iters=2)
    de.polygon(cranium, fill=255)
    da.polygon(cranium, fill=(136, 142, 124))
    dh.polygon(cranium, fill=216)

    # Forehead & cheekbone tonal shading
    brow = smooth_curve([
        (cx - 88, cy - 66), (cx - 38, cy - 52), (cx, cy - 36),
        (cx + 38, cy - 52), (cx + 88, cy - 66), (cx + 76, cy - 112),
        (cx, cy - 92), (cx - 76, cy - 112),
    ], iters=1)
    da.polygon(brow, fill=(154, 160, 142))
    dh.polygon(brow, fill=236)

    # Subtle cheekbone bevel highlight
    for side in (-1, 1):
        cheek = [
            (cx + side * 66, cy + 32), (cx + side * 102, cy + 4),
            (cx + side * 98, cy + 26), (cx + side * 66, cy + 50),
        ]
        da.polygon(cheek, fill=(150, 156, 138))
        dh.polygon(cheek, fill=232)

    # Aggressive recessed eye sockets
    for side in (-1, 1):
        eye = [
            (cx + side * 16, cy - 28), (cx + side * 74, cy - 50),
            (cx + side * 86, cy - 16), (cx + side * 66, cy + 18),
            (cx + side * 20, cy + 8),
        ]
        da.polygon(eye, fill=(28, 31, 27))
        dh.polygon(eye, fill=44)
        de.polygon(eye, fill=0)

    # Nasal cavity
    nose = [(cx, cy + 18), (cx + 22, cy + 72), (cx + 6, cy + 66), (cx, cy + 52), (cx - 6, cy + 66), (cx - 22, cy + 72)]
    da.polygon(nose, fill=(28, 31, 27))
    dh.polygon(nose, fill=44)
    de.polygon(nose, fill=0)

    # Jaw suture & teeth notches
    for tx in (-38, -23, -8, 8, 23, 38):
        da.rectangle([cx + tx - 4, cy + 98, cx + tx + 4, cy + 148], fill=(32, 35, 30))
        dh.rectangle([cx + tx - 4, cy + 98, cx + tx + 4, cy + 148], fill=52)
        de.rectangle([cx + tx - 4, cy + 98, cx + tx + 4, cy + 148], fill=0)
    da.line([(cx - 48, cy + 123), (cx + 48, cy + 123)], fill=(38, 42, 36), width=3)

    # Embroidered diagonal satin-stitch micro-texture strictly on emblem
    sat_h = Image.new("L", (SIZE, SIZE), 210)
    dsh2 = ImageDraw.Draw(sat_h)
    for x in range(80, SIZE - 80, 4):
        j = rng.randint(-18, 18)
        dsh2.line([(x, 80), (x + 22, SIZE - 80)], fill=max(120, min(255, 208 + j)), width=2)
    height = Image.composite(Image.blend(height, sat_h, 0.36), height, emblem_mask)

    # Subtle bright top badge panel + crisp 'ZERO' embroidery (drawn AFTER crest so never covered!)
    bar_rect = [cx - 124, cy - 336, cx + 124, cy - 266]
    da.rectangle(bar_rect, fill=(44, 48, 41), outline=(128, 134, 116), width=6)
    dh.rectangle(bar_rect, fill=104, outline=208, width=6)
    lw = 10
    ly0, ly1 = cy - 320, cy - 282
    ym = 0.5 * (ly0 + ly1)
    let_c = (162, 168, 148)
    # Z
    da.line([(cx - 90, ly0), (cx - 56, ly0), (cx - 90, ly1), (cx - 56, ly1)], fill=let_c, width=lw, joint="curve")
    dh.line([(cx - 90, ly0), (cx - 56, ly0), (cx - 90, ly1), (cx - 56, ly1)], fill=242, width=lw, joint="curve")
    # E
    da.line([(cx - 32, ly0), (cx - 32, ly1)], fill=let_c, width=lw)
    dh.line([(cx - 32, ly0), (cx - 32, ly1)], fill=242, width=lw)
    for yy in (ly0, ym, ly1):
        da.line([(cx - 32, yy), (cx - 4, yy)], fill=let_c, width=lw)
        dh.line([(cx - 32, yy), (cx - 4, yy)], fill=242, width=lw)
    # R
    da.line([(cx + 18, ly1), (cx + 18, ly0), (cx + 46, ly0), (cx + 46, ym), (cx + 18, ym)], fill=let_c, width=lw, joint="curve")
    da.line([(cx + 30, ym), (cx + 48, ly1)], fill=let_c, width=lw)
    dh.line([(cx + 18, ly1), (cx + 18, ly0), (cx + 46, ly0), (cx + 46, ym), (cx + 18, ym)], fill=242, width=lw, joint="curve")
    dh.line([(cx + 30, ym), (cx + 48, ly1)], fill=242, width=lw)
    # O with slash
    da.ellipse([cx + 66, ly0, cx + 98, ly1], outline=let_c, width=lw)
    dh.ellipse([cx + 66, ly0, cx + 98, ly1], outline=242, width=lw)
    da.line([(cx + 68, ly1 - 2), (cx + 96, ly0 + 2)], fill=let_c, width=6)

    # Thick stitched merrowed outer border
    draw_merrowed_border(da, dh, outer_pts, color_base=(58, 62, 54), color_hi=(86, 92, 80), h_val=242, width=42, step=7)

    # Subtle fabric grime speckling
    for _ in range(1600):
        px, py = rng.randint(0, SIZE - 1), rng.randint(0, SIZE - 1)
        rr = rng.randint(1, 2)
        c0 = albedo.getpixel((px, py))
        d = rng.randint(-12, 10)
        da.ellipse([px - rr, py - rr, px + rr, py + rr], fill=tuple(max(0, min(255, v + d)) for v in c0))

    # Roughness: matte twill 0.90 (230), satin stitch slightly lower 0.76 (194)
    dr.polygon(panel_pts, fill=232)
    rough = Image.composite(Image.new("L", (SIZE, SIZE), 194), rough, emblem_mask)
    rough = rough.filter(ImageFilter.GaussianBlur(radius=0.8))
    height = height.filter(ImageFilter.GaussianBlur(radius=0.8))

    albedo.save(OUT_DIR / "patch_zero_albedo.png")
    height.save(OUT_DIR / "patch_zero_height.png")
    rough.save(OUT_DIR / "patch_zero_roughness.png")
    print(f"[gen_patch_art] Upgraded patch_zero_{{albedo,height,roughness}}.png")


if __name__ == "__main__":
    main()
