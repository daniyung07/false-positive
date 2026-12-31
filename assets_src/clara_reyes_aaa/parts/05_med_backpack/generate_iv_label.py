#!/usr/bin/env python3
"""Generate crisp 512x512 medical 0.9% NaCl / 500 mL saline IV bag label texture."""

from pathlib import Path
import random
from PIL import Image, ImageDraw, ImageFont, ImageFilter

OUT_DIR = Path(__file__).resolve().parent / "textures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def main() -> None:
    w, h = 512, 512
    # Slightly weathered off-white/cream translucent PVC hospital label stock
    img = Image.new("RGBA", (w, h), (222, 224, 214, 255))
    draw = ImageDraw.Draw(img)

    # Subtle grime / handling mottling via deterministic noise ellipses
    rng = random.Random(20261230)
    stain = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(stain)
    for _ in range(180):
        cx = rng.randint(0, w)
        cy = rng.randint(0, h)
        rx = rng.randint(14, 64)
        ry = rng.randint(12, 52)
        alpha = rng.randint(4, 15)
        col = rng.choice([(135, 130, 108, alpha), (162, 158, 138, alpha), (108, 106, 88, alpha)])
        sdraw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=col)
    stain = stain.filter(ImageFilter.GaussianBlur(radius=14))
    img = Image.alpha_composite(img, stain)
    draw = ImageDraw.Draw(img)

    # Border frame (medical slate-blue/charcoal thin rule)
    pad = 24
    slate = (38, 56, 78, 255)
    dark = (26, 30, 32, 255)
    muted = (68, 76, 80, 255)
    accent = (42, 86, 134, 255)
    draw.rectangle((pad, pad, w - pad, h - pad), outline=slate, width=4)

    # Top header banner
    draw.rectangle((pad + 4, pad + 4, w - pad - 4, pad + 62), fill=accent)

    f_hdr = ImageFont.truetype(FONT_BOLD, 30)
    f_big = ImageFont.truetype(FONT_BOLD, 66)
    f_med = ImageFont.truetype(FONT_BOLD, 28)
    f_sub = ImageFont.truetype(FONT_REG, 22)
    f_sm = ImageFont.truetype(FONT_MONO, 19)
    f_xs = ImageFont.truetype(FONT_REG, 16)

    draw.text((w // 2, pad + 33), "SALINE SOLUTION · USP", fill=(238, 240, 236, 255), font=f_hdr, anchor="mm")

    # Main 0.9% NaCl headline
    draw.text((w // 2, 148), "0.9% NaCl", fill=dark, font=f_big, anchor="mm")
    draw.text((w // 2, 204), "Sodium Chloride Injection", fill=slate, font=f_med, anchor="mm")
    draw.line((48, 228, w - 48, 228), fill=slate, width=2)

    # Volume block on left, graduation scale on right
    draw.rectangle((48, 248, 290, 336), outline=slate, width=3, fill=(214, 220, 214, 255))
    draw.text((169, 284), "500 mL", fill=dark, font=ImageFont.truetype(FONT_BOLD, 50), anchor="mm")
    draw.text((169, 320), "SINGLE-DOSE · IV USE", fill=muted, font=f_xs, anchor="mm")

    # Sterile / Nonpyrogenic clinical specs
    draw.text((48, 356), "STERILE · NONPYROGENIC", fill=dark, font=ImageFont.truetype(FONT_BOLD, 19))
    draw.text((48, 382), "Each 100 mL contains: NaCl 0.9 g", fill=muted, font=f_xs)
    draw.text((48, 404), "pH 5.0 (4.5–7.0) · 308 mOsmol/L", fill=muted, font=f_xs)
    draw.text((48, 426), "Store at 20°–25°C  ·  Rx ONLY", fill=muted, font=f_xs)

    # Graduation ticks on right edge (inverted down = remaining volume)
    tx_right = w - 46
    draw.line((tx_right - 14, 244, tx_right - 14, 434), fill=slate, width=3)
    for idx, ml in enumerate([500, 400, 300, 200, 100]):
        yy = 252 + idx * 44
        draw.line((tx_right - 34, yy, tx_right - 8, yy), fill=slate, width=3)
        if idx < 4:
            draw.line((tx_right - 24, yy + 22, tx_right - 14, yy + 22), fill=slate, width=2)
        draw.text((tx_right - 40, yy), str(ml), fill=dark, font=f_sm, anchor="rm")

    # Bottom lot/exp + barcode strip
    draw.line((48, 448, w - 48, 448), fill=slate, width=2)
    draw.text((48, 466), "LOT 26K418  EXP 2028-09", fill=dark, font=f_sm, anchor="lm")

    # Crisp barcode on bottom right
    bx = 328
    while bx < w - 48:
        bw = rng.choice([2, 3, 5])
        if bx + bw > w - 48:
            break
        draw.rectangle((bx, 454, bx + bw, 480), fill=dark)
        bx += bw + rng.choice([2, 3, 4])

    # Slight edge scuff / vignette so it blends naturally with weathered olive gear
    edge = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    edraw = ImageDraw.Draw(edge)
    edraw.rectangle((0, 0, w - 1, h - 1), outline=(92, 88, 72, 90), width=16)
    edge = edge.filter(ImageFilter.GaussianBlur(radius=10))
    img = Image.alpha_composite(img, edge)

    out_path = OUT_DIR / "iv_label_albedo.png"
    img.convert("RGB").save(out_path, "PNG")
    print(f"[generate_iv_label] Saved {out_path} ({w}x{h})")


if __name__ == "__main__":
    main()
