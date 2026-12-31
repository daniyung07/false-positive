#!/usr/bin/env python3
"""Generate crisp 2D graphic textures for Clara's left-chest ID badge, yellow Biohazard card,
and left-waist olive dosimeter fob using system Python3 + PIL 13.

Run:
  python3 generate_badges.py
"""

from __future__ import annotations

import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

PART_DIR = Path(__file__).resolve().parent
REFS_DIR = PART_DIR.parent.parent / "refs"
OUT_DIR = PART_DIR / "textures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def add_subtle_weathering(img: Image.Image, grime_strength: float = 0.14, seed: int = 7) -> Image.Image:
    """Add faint realistic edge dirt/scuffing without hurting text legibility."""
    rng = random.Random(seed)
    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    # Soft corner darkening / fingerprints
    for _ in range(90):
        cx = rng.uniform(0, w)
        cy = rng.uniform(0, h)
        r = rng.uniform(12, 65)
        edge_bias = 1.0 - min(cx, w - cx, cy, h - cy) / (min(w, h) * 0.5)
        alpha = int(255 * grime_strength * (0.25 + 0.75 * max(0.0, edge_bias)) * rng.uniform(0.3, 1.0))
        col = (rng.randint(58, 82), rng.randint(50, 70), rng.randint(36, 52), alpha)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col)
    # Micro surface scratches
    for _ in range(36):
        x0 = rng.uniform(0, w)
        y0 = rng.uniform(0, h)
        ang = rng.uniform(0, math.pi * 2)
        ln = rng.uniform(10, 48)
        draw.line((x0, y0, x0 + math.cos(ang) * ln, y0 + math.sin(ang) * ln), fill=(215, 212, 200, int(35 * grime_strength * 4)), width=1)
    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=4.0))
    out = Image.alpha_composite(img.convert("RGBA"), overlay)
    return out.convert("RGB")


def make_lab_id_badge() -> None:
    """512x512 laminated vertical REYES BSL-4 Lab ID card (front occupies full UV [0,1])."""
    w, h = 512, 512
    # Off-white weathered PVC card stock
    img = Image.new("RGB", (w, h), (218, 222, 224))
    draw = ImageDraw.Draw(img)

    # Outer subtle dark border & inner inset card frame
    draw.rectangle((4, 4, w - 5, h - 5), outline=(140, 146, 150), width=4)

    # Lanyard punch slot at top center
    draw.rounded_rectangle((w // 2 - 46, 16, w // 2 + 46, 40), radius=12, fill=(44, 46, 48), outline=(110, 114, 118), width=3)

    # Navy-blue BSL-4 header band (#244076 inspired)
    draw.rectangle((18, 52, w - 18, 134), fill=(36, 64, 118))
    draw.rectangle((18, 128, w - 18, 138), fill=(195, 164, 72))  # amber accent rule
    draw.text((w // 2, 74), "BIOCONTAINMENT LAB", fill=(235, 240, 246), font=font(FONT_BOLD, 28), anchor="mm")
    draw.text((w // 2, 108), "BSL-4  •  FIRETEAM ZERO", fill=(208, 222, 244), font=font(FONT_MONO, 20), anchor="mm")

    # Left portrait box with cropped Clara face from refs/front.jpg
    px0, py0, px1, py1 = 30, 158, 212, 378
    draw.rectangle((px0 - 3, py0 - 3, px1 + 3, py1 + 3), fill=(90, 96, 102))
    front_ref = REFS_DIR / "front.jpg"
    if front_ref.exists():
        ref_im = Image.open(front_ref).convert("RGB")
        rw, rh = ref_im.size
        # Head/face crop slightly above neck-hung respirator tip (clean pre-outbreak ID photo feel)
        crop = ref_im.crop((int(rw * 0.448), int(rh * 0.058), int(rw * 0.552), int(rh * 0.194)))
        crop = ImageEnhance.Contrast(crop).enhance(1.06)
        crop = ImageEnhance.Color(crop).enhance(0.92)
        crop = crop.resize((px1 - px0, py1 - py0), Image.Resampling.LANCZOS)
        # Mild cool photo backdrop tint blend
        img.paste(crop, (px0, py0))
    else:
        draw.rectangle((px0, py0, px1, py1), fill=(116, 128, 138))
        draw.ellipse((px0 + 48, py0 + 36, px1 - 48, py0 + 130), fill=(168, 132, 108))
        draw.pieslice((px0 + 20, py0 + 134, px1 - 20, py1 + 40), 180, 360, fill=(54, 81, 87))
    draw.rectangle((px0, py0, px1, py1), outline=(42, 52, 62), width=3)

    # Right text block
    rx = 232
    draw.text((rx, 174), "REYES", fill=(22, 28, 36), font=font(FONT_BOLD, 56), anchor="lm")
    draw.text((rx, 218), "DR. CLARA", fill=(46, 56, 68), font=font(FONT_BOLD, 28), anchor="lm")
    draw.line((rx, 240, w - 30, 240), fill=(130, 138, 146), width=2)
    draw.text((rx, 266), "ROLE: VIROLOGIST", fill=(44, 52, 60), font=font(FONT_REG, 19), anchor="lm")
    draw.text((rx, 294), "CALLSIGN: CATALYST", fill=(44, 52, 60), font=font(FONT_REG, 19), anchor="lm")
    draw.text((rx, 322), "ID: #06-CR-BSL4", fill=(54, 62, 70), font=font(FONT_MONO, 19), anchor="lm")

    # Clearance pill badge
    draw.rounded_rectangle((rx, 342, w - 32, 378), radius=6, fill=(130, 42, 42))
    draw.text(((rx + w - 32) // 2, 360), "CLEARANCE: LEVEL 4", fill=(244, 240, 232), font=font(FONT_BOLD, 18), anchor="mm")

    # Bottom barcode + footer strip
    draw.line((28, 396, w - 28, 396), fill=(150, 156, 162), width=2)
    rng = random.Random(2026)
    bx = 42
    while bx < w - 42:
        bw = rng.choice([2, 3, 4, 6, 8])
        if bx + bw > w - 42:
            break
        if rng.random() > 0.34:
            draw.rectangle((bx, 412, bx + bw, 468), fill=(26, 28, 32))
        bx += bw + rng.choice([2, 3, 5])
    draw.text((w // 2, 486), "06-4419-BSL4-REYES  •  AUTHORIZED PERSONNEL", fill=(52, 58, 66), font=font(FONT_MONO, 15), anchor="mm")

    img = add_subtle_weathering(img, grime_strength=0.14, seed=17)
    out = OUT_DIR / "badge_id_albedo.png"
    img.save(out, "PNG")
    print(f"[badges] Saved {out} ({img.size})")


def draw_biohazard_trefoil(draw: ImageDraw.ImageDraw, cx: float, cy: float, scale: float, fg=(24, 24, 21), bg=(195, 164, 72)) -> None:
    """Render exact ISO 7010 / OSHA biohazard trefoil via smooth supersampled analytic geometry.

    Uses the official 1966 Dow Chemical / CDC construction (normalized by A=1 -> outer span ~36):
      - 3 outer circles: center dist 15, radius 21  (angles -90°, +30°, +150° from center)
      - 3 inner cutouts: center dist 21, radius 15  (carving sharp crescent horns)
      - 1 connecting inner ring: outer radius 17.5, inner radius 13.0 (bridging the 3 lobes smoothly)
      - 1 central hole: radius 6.0
      - 3 radial slit gaps: width 4.0 pointing along -90°, +30°, +150° out to radius 14.0
    """
    img = draw._image
    w, h = img.size
    u = scale / 34.0
    half = int(math.ceil(40.0 * u))
    x0 = max(0, int(cx - half))
    y0 = max(0, int(cy - half))
    x1 = min(w, int(cx + half))
    y1 = min(h, int(cy + half))
    centers_o = [(math.cos(math.radians(-90 + 120 * k)) * 15.0, math.sin(math.radians(-90 + 120 * k)) * 15.0) for k in range(3)]
    centers_i = [(math.cos(math.radians(-90 + 120 * k)) * 21.0, math.sin(math.radians(-90 + 120 * k)) * 21.0) for k in range(3)]
    dirs = [(math.cos(math.radians(-90 + 120 * k)), math.sin(math.radians(-90 + 120 * k))) for k in range(3)]
    px = img.load()
    r_out2 = 21.0 * 21.0
    r_in2 = 15.0 * 15.0
    ring_o = 17.5
    ring_i = 13.0
    hole_r2 = 6.0 * 6.0
    slit_hw = 2.0

    for py in range(y0, y1):
        dy = (py - cy) / u
        for pxx in range(x0, x1):
            dx = (pxx - cx) / u
            d2 = dx * dx + dy * dy
            if d2 > 38.0 * 38.0:
                continue
            # Inside any outer circle?
            in_outer = any((dx - ox) ** 2 + (dy - oy) ** 2 <= r_out2 for ox, oy in centers_o)
            # Inside any inner eccentric cutout?
            in_cutout = any((dx - ix) ** 2 + (dy - iy) ** 2 <= r_in2 for ix, iy in centers_i)
            # Inside connecting inner ring?
            d = math.sqrt(d2)
            in_ring = (ring_i <= d <= ring_o) and (not in_cutout)
            # Crescent lobes (outer minus inner cutout) OR connecting bridge ring
            filled = (in_outer and not in_cutout) or in_ring
            if filled:
                # Carve central aperture
                if d2 <= hole_r2:
                    filled = False
                else:
                    # Carve 3 narrow radial slits along -90, 30, 150 up to inner lobe base (proj < 13.5)
                    for ux, uy in dirs:
                        proj = dx * ux + dy * uy
                        if 0.0 <= proj <= 13.8:
                            perp = abs(-dx * uy + dy * ux)
                            if perp <= slit_hw:
                                filled = False
                                break
            if filled:
                px[pxx, py] = fg


def make_biohazard_badge() -> None:
    """512x512 laminated yellow Biohazard warning card (#C3A448) w/ crisp black trefoil."""
    w, h = 512, 512
    # Supersample 2x for razor-sharp trefoil arcs
    sw, sh = w * 2, h * 2
    bg_col = (195, 164, 72)
    fg_col = (24, 24, 21)
    img = Image.new("RGB", (sw, sh), bg_col)
    draw = ImageDraw.Draw(img)

    # Thick safety border
    draw.rectangle((16, 16, sw - 17, sh - 17), outline=fg_col, width=18)
    # Top punch hole
    draw.rounded_rectangle((sw // 2 - 70, 38, sw // 2 + 70, 80), radius=20, fill=(46, 46, 42), outline=fg_col, width=8)
    # Black BIOHAZARD header bar
    draw.rectangle((42, 102, sw - 42, 224), fill=fg_col)
    draw.text((sw // 2, 163), "BIOHAZARD", fill=bg_col, font=font(FONT_BOLD, 106), anchor="mm")

    # Crisp vector trefoil centered in middle zone
    draw_biohazard_trefoil(draw, sw * 0.5, sh * 0.515, scale=215.0, fg=fg_col, bg=bg_col)

    # Bottom caution typography
    draw.rectangle((42, 796, sw - 42, 810), fill=fg_col)
    draw.text((sw // 2, 858), "INFECTIOUS AGENT  •  BSL-4", fill=fg_col, font=font(FONT_BOLD, 48), anchor="mm")
    draw.text((sw // 2, 918), "AUTHORIZED PPE REQUIRED", fill=fg_col, font=font(FONT_MONO, 36), anchor="mm")
    draw.text((sw // 2, 962), "DO NOT REMOVE TAG", fill=fg_col, font=font(FONT_BOLD, 28), anchor="mm")

    img = img.resize((w, h), Image.Resampling.LANCZOS)
    img = add_subtle_weathering(img, grime_strength=0.16, seed=31)
    out = OUT_DIR / "badge_biohazard_albedo.png"
    img.save(out, "PNG")
    print(f"[badges] Saved {out} ({img.size})")


def make_dosimeter_face() -> None:
    """256x256 olive radiation dosimeter / keycard fob faceplate."""
    w, h = 256, 256
    olive = (94, 92, 68)
    img = Image.new("RGB", (w, h), olive)
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle((12, 12, w - 12, h - 12), radius=18, outline=(52, 52, 38), width=6)
    # Recessed dark LCD screen near upper half
    draw.rounded_rectangle((32, 38, w - 32, 108), radius=8, fill=(28, 34, 30), outline=(42, 44, 36), width=4)
    draw.text((w // 2, 68), "0.14 mSv", fill=(120, 146, 114), font=font(FONT_MONO, 28), anchor="mm")
    draw.text((w // 2, 94), "RAD • OK", fill=(94, 118, 92), font=font(FONT_MONO, 13), anchor="mm")

    # Small yellow/black hazard micro-bar
    for i in range(6):
        x0 = 36 + i * 31
        col = (195, 164, 72) if i % 2 == 0 else (28, 28, 24)
        draw.rectangle((x0, 124, x0 + 31, 138), fill=col)

    # Molded grip buttons / vents
    for cx in (72, 128, 184):
        draw.ellipse((cx - 16, 164, cx + 16, 196), fill=(62, 62, 48), outline=(40, 40, 32), width=3)
    draw.text((w // 2, 224), "DOSIMETER • CR-06", fill=(182, 178, 152), font=font(FONT_MONO, 14), anchor="mm")

    img = add_subtle_weathering(img, grime_strength=0.14, seed=43)
    out = OUT_DIR / "dosimeter_albedo.png"
    img.save(out, "PNG")
    print(f"[badges] Saved {out} ({img.size})")


def make_vial_label() -> None:
    """256x256 white blood-sample Vacutainer paper specimen label strip."""
    w, h = 256, 256
    img = Image.new("RGB", (w, h), (222, 218, 208))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, w, 34), fill=(118, 63, 68))
    draw.text((w // 2, 17), "BSL-4 SPECIMEN", fill=(238, 232, 226), font=font(FONT_BOLD, 20), anchor="mm")
    for y in (68, 108, 148):
        draw.line((18, y, w - 18, y), fill=(120, 120, 118), width=2)
    draw.text((22, 52), "ID: CR-06  VOL: 5mL", fill=(32, 32, 30), font=font(FONT_MONO, 16), anchor="lm")
    draw.text((22, 92), "SAMPLE: WHOLE BLOOD", fill=(40, 40, 36), font=font(FONT_MONO, 15), anchor="lm")
    draw.text((22, 132), "TECH: DR. C. REYES", fill=(40, 40, 36), font=font(FONT_MONO, 15), anchor="lm")
    rng = random.Random(9)
    bx = 28
    while bx < w - 28:
        bw = rng.choice([2, 3, 5])
        if rng.random() > 0.35:
            draw.rectangle((bx, 170, bx + bw, 224), fill=(26, 26, 24))
        bx += bw + rng.choice([2, 4])
    draw.text((w // 2, 238), "WHO-4490-CR", fill=(40, 40, 38), font=font(FONT_MONO, 14), anchor="mm")
    img = add_subtle_weathering(img, grime_strength=0.10, seed=55)
    out = OUT_DIR / "vial_label_albedo.png"
    img.save(out, "PNG")
    print(f"[badges] Saved {out} ({img.size})")


def main() -> None:
    make_lab_id_badge()
    make_biohazard_badge()
    make_dosimeter_face()
    make_vial_label()


if __name__ == "__main__":
    main()
