"""Generate crisp 2D graphic overlays/masks via system python3 + PIL for Clara Reyes Wave 2A.

Outputs inside textures/:
  - reyes_stencil_mask.png      (1024x512, grayscale mask of distressed black 'REYES' stencil + borders)
  - tattoo_right_ink.png        (1024x1024, grayscale ink density mask for RIGHT -X bare forearm ONLY)
  - watch_dial_albedo.png       (512x512, sRGB matte-black tactical chronograph dial)
  - watch_dial_roughness.png    (512x512, grayscale roughness >= 12/255)
"""

from __future__ import annotations

import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT_DIR = Path(__file__).resolve().parent / "textures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _find_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont:
    for p in candidates:
        fp = Path(p)
        if fp.exists():
            return ImageFont.truetype(str(fp), size=size)
    return ImageFont.load_default()


def build_reyes_stencil_mask() -> None:
    """1024x512 armband graphic mask: 'REYES' centered at u=0.25 (+Z outer lateral face when lowered)."""
    w, h = 1024, 512
    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)

    # Top and bottom stitched hem line grooves (subtle darker lines in mask? kept separate in alpha)
    font = _find_font(
        [
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        ],
        size=168,
    )

    # Render tight condensed 'REYES' onto temporary layer, stretch taller/narrower like tactical armband stencil
    tmp = Image.new("L", (720, 260), 0)
    td = ImageDraw.Draw(tmp)
    text = "REYES"
    # Manual tight tracking
    x_cursor = 24
    letter_spacing = -2
    for ch in text:
        bbox = td.textbbox((0, 0), ch, font=font)
        cw = bbox[2] - bbox[0]
        td.text((x_cursor - bbox[0], 34 - bbox[1]), ch, fill=242, font=font)
        x_cursor += cw + letter_spacing

    # Add subtle stencil bridge cuts on R and E vertical stems? Keep clean heavy military stencil like left_profile.jpg
    crop = tmp.crop((0, 0, x_cursor + 20, 240))
    # Condense horizontally slightly and scale height to fill armband mid-band (~56% height)
    target_w = 340
    target_h = 250
    resized = crop.resize((target_w, target_h), Image.Resampling.LANCZOS)

    # Center at u = 0.25 (px = 256) so theta=pi/2 (+Z T-pose top / lowered outer face) holds 'Y' dead center
    cx = int(w * 0.25)
    cy = int(h * 0.50)
    img.paste(resized, (cx - target_w // 2, cy - target_h // 2))

    # Subtle distressing speckles (wear/cracks in screen-printed ink)
    rng = random.Random(42)
    px = img.load()
    for _ in range(18000):
        rx = rng.randrange(max(0, cx - target_w // 2 - 4), min(w, cx + target_w // 2 + 4))
        ry = rng.randrange(max(0, cy - target_h // 2 - 4), min(h, cy + target_h // 2 + 4))
        v = px[rx, ry]
        if v > 40:
            if rng.random() < 0.08:
                px[rx, ry] = int(v * rng.uniform(0.18, 0.55))

    # Tiny secondary printed serial mark on front-bottom/underside? Keep authentic clean like ref
    small_font = _find_font(
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        ],
        size=28,
    )
    draw.text((int(w * 0.56), int(h * 0.44)), "MED-06", fill=145, font=small_font)

    img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
    out_path = OUT_DIR / "reyes_stencil_mask.png"
    img.save(out_path)
    print(f"[gen_graphic_art] Wrote {out_path}")


def _draw_leaf(draw: ImageDraw.ImageDraw, cx: float, cy: float, ang: float, length: float, width: float, ink: int) -> None:
    pts = []
    steps = 10
    ca, sa = math.cos(ang), math.sin(ang)
    nx, ny = -sa, ca
    for i in range(steps + 1):
        t = i / steps
        w_t = math.sin(t * math.pi) * width * (1.0 - 0.25 * t)
        pts.append((cx + ca * (t * length) + nx * w_t, cy + sa * (t * length) + ny * w_t))
    for i in range(steps, -1, -1):
        t = i / steps
        w_t = math.sin(t * math.pi) * width * (1.0 - 0.25 * t)
        pts.append((cx + ca * (t * length) - nx * w_t, cy + sa * (t * length) - ny * w_t))
    draw.polygon(pts, fill=ink)
    # Central vein cutout
    draw.line((cx, cy, cx + ca * length * 0.85, cy + sa * length * 0.85), fill=int(ink * 0.35), width=2)


def build_tattoo_right_ink() -> None:
    """1024x1024 tileable-U forearm tattoo ink mask (v=0 proximal cuff -> v=1 distal wrist/glove).

    Matches refs/front.jpg, refs/three_quarter.jpg, refs/back.jpg:
      - Bold matte-faded dark armband stripes wrapping around forearm & wrist
      - Geometric fine-line band + subtle olive/fern botanical sprigs & stippled dotwork
    """
    w, h = 1024, 1024
    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)
    rng = random.Random(108)

    # Note: image row 0 is v=1.0 (distal wrist at glove |X|≈0.685); row 1023 is v=0.0 (proximal inside cuff |X|≈0.505)
    # Visible bare arm runs |X|=0.526..0.685 -> v ≈ 0.11..0.96 -> y ≈ 40..910 px

    # 1. Distal wrist double dark band (near glove cuff, y ~ 115..195)
    draw.rectangle((0, 118, w, 152), fill=195)
    draw.rectangle((0, 166, w, 180), fill=165)
    draw.rectangle((0, 192, w, 198), fill=135)

    # 2. Geometric triangle/chevron wrap band (y ~ 225..310)
    step = 64
    for x0 in range(0, w, step):
        draw.polygon([(x0, 300), (x0 + step // 2, 224), (x0 + step, 300)], outline=170, width=4)
        draw.polygon([(x0 + 14, 294), (x0 + step // 2, 246), (x0 + step - 14, 294)], fill=85)
        draw.ellipse((x0 + step // 2 - 5, 210, x0 + step // 2 + 5, 220), fill=150)

    # 3. Bold mid-forearm signature band (clearly visible in front/back/3q!) (y ~ 365..438)
    draw.rectangle((0, 355, w, 365), fill=150)
    draw.rectangle((0, 378, w, 434), fill=215)
    draw.rectangle((0, 448, w, 458), fill=145)
    # Negative-space dashed geometric slash inside thick band
    for x0 in range(0, w, 96):
        draw.line((x0 + 18, 434, x0 + 54, 378), fill=42, width=7)
        draw.line((x0 + 62, 434, x0 + 78, 404), fill=58, width=4)

    # 4. Botanical fine-line fern / olive branches & subtle DNA/molecular virologist motif (y ~ 480..790)
    for stem_x, direction in [(150, 1), (420, -1), (690, 1), (930, -1)]:
        pts = []
        for k in range(18):
            t = k / 17.0
            sx = stem_x + math.sin(t * 4.2 + direction) * 26.0 * direction
            sy = 780 - t * 300
            pts.append((sx % w, sy))
            if 0.12 < t < 0.94 and k % 2 == 0:
                ang_l = -math.pi * 0.5 + (0.65 if direction > 0 else -0.65)
                ang_r = -math.pi * 0.5 - (0.65 if direction > 0 else -0.65)
                ln = 36.0 * (1.0 - 0.35 * t)
                _draw_leaf(draw, sx, sy, ang_l, ln, 9.5, 165)
                _draw_leaf(draw, sx, sy, ang_r, ln * 0.9, 8.5, 145)
        for i in range(len(pts) - 1):
            if abs(pts[i][0] - pts[i + 1][0]) < 120:
                draw.line((pts[i], pts[i + 1]), fill=185, width=4)

    # Faint double-helix accent on dorsal face (around x=256 and x=768)
    for hx in (280, 560, 820):
        for k in range(44):
            t = k / 43.0
            yy = 760 - t * 260
            dx = math.sin(t * math.pi * 4.0) * 18.0
            x1 = (hx + dx) % w
            x2 = (hx - dx) % w
            draw.ellipse((x1 - 2, yy - 2, x1 + 2, yy + 2), fill=155)
            draw.ellipse((x2 - 2, yy - 2, x2 + 2, yy + 2), fill=135)
            if k % 4 == 0:
                draw.line((x1, yy, x2, yy), fill=110, width=2)

    # 5. Proximal elbow band near rolled coat cuff (y ~ 795..885)
    draw.rectangle((0, 795, w, 825), fill=190)
    draw.rectangle((0, 839, w, 849), fill=145)
    for x0 in range(0, w, 32):
        draw.line((x0, 855, x0 + 16, 875), fill=135, width=3)
        draw.line((x0 + 16, 875, x0 + 32, 855), fill=135, width=3)

    # Fine stipple shading / aged ink fade variation + gentle organic breakup along bands
    for _ in range(28000):
        rx = rng.randrange(w)
        ry = rng.randrange(110, 895)
        if rng.random() < 0.25:
            val = rng.randrange(18, 72)
            cur = img.getpixel((rx, ry))
            if cur == 0 and (310 < ry < 355 or 465 < ry < 785):
                img.putpixel((rx, ry), int(val * 0.40))
        else:
            cur = img.getpixel((rx, ry))
            if cur > 10:
                img.putpixel((rx, ry), int(cur * rng.uniform(0.45, 0.95)))

    # Softly wrap fade right near cuff/wrist edges so zero hard seam
    px = img.load()
    for y in range(h):
        fade = 1.0
        if y < 105:
            fade = max(0.0, (y - 50) / 55.0)
        elif y > 895:
            fade = max(0.0, (945 - y) / 50.0)
        if fade < 1.0:
            for x in range(w):
                px[x, y] = int(px[x, y] * fade)

    img = img.filter(ImageFilter.GaussianBlur(radius=1.8))
    out_path = OUT_DIR / "tattoo_right_ink.png"
    img.save(out_path)
    print(f"[gen_graphic_art] Wrote {out_path}")


def build_watch_dial() -> None:
    """512x512 matte-black tactical chronograph watch face."""
    s = 512
    cx, cy = s // 2, s // 2
    img = Image.new("RGB", (s, s), (22, 24, 26))
    rough = Image.new("L", (s, s), 135)
    draw = ImageDraw.Draw(img)
    rdraw = ImageDraw.Draw(rough)

    # Recessed outer chapter ring
    draw.ellipse((14, 14, s - 14, s - 14), fill=(18, 20, 22), outline=(48, 52, 56), width=6)
    draw.ellipse((46, 46, s - 46, s - 46), fill=(24, 26, 29), outline=(40, 44, 48), width=3)
    draw.ellipse((118, 118, s - 118, s - 118), fill=(20, 22, 25), outline=(36, 40, 44), width=2)

    # Subtle radial brushed variation
    rng = random.Random(7)
    for k in range(180):
        ang = k * (2.0 * math.pi / 180.0)
        shade = 19 + int(4 * math.sin(ang * 2.0 + 0.6)) + rng.randint(-1, 1)
        x1 = cx + math.cos(ang) * 204
        y1 = cy + math.sin(ang) * 204
        draw.line((cx, cy, x1, y1), fill=(shade, shade + 1, shade + 2), width=3)

    # Sub-dials (chronograph style)
    for sx, sy, sr in [(cx, cy + 72, 46), (cx - 76, cy - 12, 36)]:
        draw.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=(15, 17, 19), outline=(58, 62, 66), width=2)
        for m in range(12):
            a = m * math.pi / 6.0
            p0 = (sx + math.cos(a) * (sr - 9), sy + math.sin(a) * (sr - 9))
            p1 = (sx + math.cos(a) * (sr - 3), sy + math.sin(a) * (sr - 3))
            draw.line((p0, p1), fill=(125, 132, 128), width=2)
        draw.line((sx, sy, sx + sr * 0.55, sy - sr * 0.35), fill=(168, 174, 165), width=2)

    # 60 minute ticks + 12 bold lume hour markers
    for m in range(60):
        a = m * (2.0 * math.pi / 60.0) - math.pi * 0.5
        is_hr = (m % 5 == 0)
        is_q = (m % 15 == 0)
        r_out = 218
        r_in = 194 if is_q else (200 if is_hr else 208)
        w_t = 10 if is_q else (7 if is_hr else 2)
        col = (182, 198, 172) if is_hr else (98, 104, 106)
        draw.line(
            (cx + math.cos(a) * r_in, cy + math.sin(a) * r_in, cx + math.cos(a) * r_out, cy + math.sin(a) * r_out),
            fill=col,
            width=w_t,
        )
        if is_hr:
            rdraw.line(
                (cx + math.cos(a) * r_in, cy + math.sin(a) * r_in, cx + math.cos(a) * r_out, cy + math.sin(a) * r_out),
                fill=105,
                width=w_t,
            )

    # 12 o'clock triangle marker
    draw.polygon([(cx, 66), (cx - 14, 90), (cx + 14, 90)], fill=(192, 206, 180))

    # Date window at 3 o'clock
    draw.rectangle((cx + 76, cy - 16, cx + 120, cy + 16), fill=(14, 15, 16), outline=(72, 76, 80), width=2)
    font = _find_font(["/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"], size=20)
    draw.text((cx + 84, cy - 11), "14", fill=(185, 188, 182), font=font)

    # Tiny brand/waterproof text
    tfont = _find_font(["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"], size=16)
    draw.text((cx - 32, cy - 78), "TACT-06", fill=(120, 126, 124), font=tfont)
    sfont = _find_font(["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"], size=12)
    draw.text((cx - 28, cy + 132), "200M WR", fill=(96, 102, 100), font=sfont)

    # Center dial hub + subtle metallic shadow under hands (3D hands sit slightly above!)
    draw.ellipse((cx - 10, cy - 10, cx + 10, cy + 10), fill=(95, 98, 102))

    img.save(OUT_DIR / "watch_dial_albedo.png")
    rough.save(OUT_DIR / "watch_dial_roughness.png")
    print(f"[gen_graphic_art] Wrote {OUT_DIR / 'watch_dial_albedo.png'}")


if __name__ == "__main__":
    build_reyes_stencil_mask()
    build_tattoo_right_ink()
    build_watch_dial()
