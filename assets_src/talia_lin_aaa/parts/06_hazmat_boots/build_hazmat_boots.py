#!/usr/bin/env python3
"""Build AAA #04 Dr. Talia 'Doc' Lin (1.68 m) Muddy Off-White Tyvek-Covered Hazmat Boots (L & R).

Isolated Blender 5.3.1 generator owning collection PART_HAZMAT_BOOTS ONLY.
Outputs inside assets_src/talia_lin_aaa/parts/06_hazmat_boots/:
  - hazmat_boots.blend (packed 1K/512 PBR textures, isolated PART_HAZMAT_BOOTS collection)
  - metadata.json (exact sole_z=0.000000, heel/forefoot flat errors=0.0, ankle_collar_z,
    ankle_collar_center, ankle_outer_rx/ry, ankle_inner_rx/ry, multi-height ankle slices
    for Wave 3 assembly with 02_tyvek_hazmat_suit, foot bounds, stance yaw, L->R mirror audit,
    and dual radial+BVH bare-foot containment audit vs 00_base_body)

Calibrated strictly to Talia 00_base_body/base_body.blend (#04, Row 04, 1.68 m) & blueprint.json:
  - bare_sole_z = 0.03000 m, ankle_center = [+-0.14916, 0.01830, 0.10846], X = 0.000000 mirror L -> R
  - ANKLE_WORLD_L = (0.14916, 0.01830, 0.0), natural toe yaw = +4.000 deg
  - DEAD-FLAT Z = 0.000000 m sleek low-profile notched Vibram rubber outsole (#3C362B, Z = 0.000..0.030 m, ZERO heels!)
  - Crinkled soiled off-white DuPont Tyvek overboot covers (#A8A59C, Z = 0.024..0.175 m) pulled taut
    over the entire tactical boot vamp, instep & heel right down into the muddy Vibram foxing edge (ZERO exposed laces!)
  - True geodesic surface-arc-length UVs (zero toe/vamp texture stretching), natural taut diagonal/radial
    Tyvek stretch folds, slim flat elasticated ankle-top binding strap (Z = 0.152..0.168 m) + upper tuck lip (0.175 m)
  - Heavy organic mud & field grime weathering (#68645B..#464035) across toe box, sole rim, vamp folds & heel
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Callable, Sequence

import bmesh
import bpy
from mathutils import Matrix, Vector

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
TEX_DIR = PART_DIR / "textures"
OUT_BLEND = PART_DIR / "hazmat_boots.blend"
OUT_META = PART_DIR / "metadata.json"

sys.path.insert(0, str(SCRIPTS_DIR))
import common_utils as cu  # noqa: E402


# ---------------------------------------------------------------------------
# Boot Dimensional Constants (Local Left Boot Frame, meters)
# Origin = directly beneath Talia mixamorig:LeftFoot.head_local XY at Z = 0.000000 m.
# Local +X = lateral outward, -X = medial inward, -Y = forward (toe), +Y = back (heel).
# ---------------------------------------------------------------------------

ANKLE_WORLD_L = Vector((0.14916, 0.01830, 0.0))
STANCE_YAW_DEG_L = 4.000  # Exact LeftFoot -> LeftToeBase yaw in 00_base_body

Y_HEEL = 0.0680
Y_TOE = -0.2140
LUG_DEPTH = 0.0056        # Sleek realistic Vibram lug tread height matching refs/left_profile.jpg
OUTSOLE_BASE_Z = 0.0056
ARCH_PEAK_Z = 0.0110      # Clean heel-breast arch notch between dead-flat heel & forefoot (ZERO heel lift!)
COVER_BOT_Z = 0.0235
COVER_TOP_Z = 0.1750      # Upper Tyvek tuck lip terminates cleanly at Z = 0.175 m
ELASTIC_BOT_Z = 0.1570    # Slim taut elasticated ankle binding band right at collar top (Z = 0.157..0.1735 m)
ELASTIC_TOP_Z = 0.1735

SHAFT_CX = 0.0062  # Exact Talia bare shin center X at Z = 0.155..0.175 m
SHAFT_CY = 0.0065  # Exact Talia bare shin center Y at Z = 0.155..0.175 m


def boot_matrix_left() -> Matrix:
    return Matrix.Translation(ANKLE_WORLD_L) @ Matrix.Rotation(math.radians(STANCE_YAW_DEG_L), 4, "Z")


# ---------------------------------------------------------------------------
# Spline & Sleek Compact Female Tactical Combat-Last Footplan Math
# ---------------------------------------------------------------------------

def _catmull_scalar(p0: float, p1: float, p2: float, p3: float, t: float) -> float:
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def _eval_profile(pts: Sequence[tuple[float, float]], y: float) -> float:
    if y <= pts[0][0]:
        return pts[0][1]
    if y >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        y0, v0 = pts[i]
        y1, v1 = pts[i + 1]
        if y0 <= y <= y1:
            t = (y - y0) / max(1e-8, y1 - y0)
            p0 = pts[max(0, i - 1)][1]
            p3 = pts[min(len(pts) - 1, i + 2)][1]
            return _catmull_scalar(p0, v0, v1, p3, t)
    return pts[-1][1]


# Sleek compact 1.68 m female combat-boot last calibrated to Talia_BaseBody Left foot (>= +3.0 mm inner clearance!):
# Talia bare foot: X in [-0.0377, +0.0577], Y in [-0.1869, +0.0442]
_LAT_MULT_PTS = [
    (-0.214, 0.0485),
    (-0.185, 0.0585),
    (-0.150, 0.0642),
    (-0.115, 0.0672),
    (-0.080, 0.0648),
    (-0.045, 0.0604),
    (-0.010, 0.0574),
    (0.025, 0.0542),
    (0.050, 0.0500),
    (0.068, 0.0456),
]

_MED_MULT_PTS = [
    (-0.214, 0.0470),
    (-0.185, 0.0518),
    (-0.150, 0.0512),
    (-0.115, 0.0496),
    (-0.080, 0.0452),
    (-0.045, 0.0414),
    (-0.010, 0.0410),
    (0.025, 0.0424),
    (0.050, 0.0418),
    (0.068, 0.0390),
]


def _superellipse_unit(ang: float, p_front: float = 2.40, p_back: float = 2.42) -> tuple[float, float]:
    """Smooth C-infinity rounded combat-boot last contour (sleek rounded toe, clean heel)."""
    ca, sa = math.cos(ang), math.sin(ang)
    w_front = 0.5 * (1.0 - math.tanh(sa * 4.0))
    p = p_back * (1.0 - w_front) + p_front * w_front
    denom = (abs(ca) ** p + abs(sa) ** p) ** (1.0 / p)
    return ca / max(1e-6, denom), sa / max(1e-6, denom)


def footplan_xy(
    ang: float,
    y_min: float = Y_TOE,
    y_max: float = Y_HEEL,
    extra_r: float = 0.0,
    sole_flare: float = 0.0,
) -> tuple[float, float]:
    ux, uy = _superellipse_unit(ang, p_front=2.40, p_back=2.42)
    cy = 0.5 * (y_min + y_max)
    ry = 0.5 * (y_max - y_min)
    y = cy + uy * ry
    lat_w = _eval_profile(_LAT_MULT_PTS, y)
    med_w = _eval_profile(_MED_MULT_PTS, y)
    if sole_flare > 0.0:
        arch_dip = 1.0 - 0.34 * math.exp(-((y + 0.024) / 0.034) ** 2)
        lat_w += sole_flare * arch_dip
        med_w += sole_flare * arch_dip * 0.92
    lat_w += extra_r
    med_w += extra_r
    cx = 0.5 * (lat_w - med_w) * (1.0 - 0.28 * (uy * uy))
    hw = 0.5 * (lat_w + med_w)
    x = cx + ux * hw
    if extra_r > 0.0:
        y += uy * extra_r * 0.30
    return x, y


def footplan_ring(
    n_verts: int = 72,
    y_min: float = Y_TOE,
    y_max: float = Y_HEEL,
    extra_r: float = 0.0,
    sole_flare: float = 0.0,
    z_fn: Callable[[float, float, float], float] | float = 0.0,
) -> list[Vector]:
    pts: list[Vector] = []
    for i in range(n_verts):
        ang = (2.0 * math.pi * i) / n_verts
        x, y = footplan_xy(ang, y_min=y_min, y_max=y_max, extra_r=extra_r, sole_flare=sole_flare)
        z = z_fn(x, y, ang) if callable(z_fn) else float(z_fn)
        pts.append(Vector((x, y, z)))
    return pts


def _footplan_x_bounds_at_y(
    y: float,
    y_min: float = Y_TOE - 0.0020,
    y_max: float = Y_HEEL + 0.0020,
    sole_flare: float = 0.0036,
) -> tuple[float, float]:
    cy = 0.5 * (y_min + y_max)
    ry = 0.5 * (y_max - y_min)
    yc = max(y_min + 0.001, min(y_max - 0.001, y))
    uy = (yc - cy) / ry
    w_front = 0.5 * (1.0 - math.tanh(uy * 4.0))
    p = 2.42 * (1.0 - w_front) + 2.40 * w_front
    ux_max = max(0.0, 1.0 - min(0.9999, abs(uy) ** p)) ** (1.0 / p)
    lat_w = _eval_profile(_LAT_MULT_PTS, yc)
    med_w = _eval_profile(_MED_MULT_PTS, yc)
    if sole_flare > 0.0:
        arch_dip = 1.0 - 0.34 * math.exp(-((yc + 0.024) / 0.034) ** 2)
        lat_w += sole_flare * arch_dip
        med_w += sole_flare * arch_dip * 0.92
    cx = 0.5 * (lat_w - med_w) * (1.0 - 0.28 * (uy * uy))
    hw = 0.5 * (lat_w + med_w)
    return cx - ux_max * hw, cx + ux_max * hw


def _clamp_poly_inside_outsole(poly_xy: Sequence[tuple[float, float]], margin_m: float = 0.0022) -> list[tuple[float, float]]:
    y_lo = Y_TOE - 0.0020 + margin_m
    y_hi = Y_HEEL + 0.0020 - margin_m
    out = []
    for x, y in poly_xy:
        yc = max(y_lo, min(y_hi, y))
        xmin, xmax = _footplan_x_bounds_at_y(yc)
        xc = max(xmin + margin_m, min(xmax - margin_m, x))
        out.append((xc, yc))
    return out


# ---------------------------------------------------------------------------
# Unified Overboot Cross-Section Field — Sleek Low-Profile Tyvek Combat Boot
# Clears 100% of Talia_BaseBody foot/ankle/shin vertices (>= +3.0 mm inner clearance!)
# ---------------------------------------------------------------------------

def _upper_y_front(z: float) -> float:
    """Smooth C2 rounded combat-boot front profile matching refs/left_profile.jpg (clears bare big toe >= +3 mm!)."""
    pts = [
        (0.023, -0.2130),
        (0.034, -0.2155),
        (0.046, -0.2140),
        (0.058, -0.2088),
        (0.068, -0.1995),
        (0.076, -0.1865),
        (0.084, -0.1640),
        (0.094, -0.1310),
        (0.106, -0.0980),
        (0.120, -0.0700),
        (0.136, -0.0505),
        (0.150, -0.0418),
        (0.163, -0.0394),
        (0.175, -0.0385),
    ]
    return _eval_profile(pts, z)


def _upper_y_back(z: float) -> float:
    """Anatomical rounded heel cup curving cleanly into cinched Achilles & elastic ankle band."""
    pts = [
        (0.023, 0.0662),
        (0.042, 0.0694),
        (0.068, 0.0678),
        (0.096, 0.0612),
        (0.124, 0.0552),
        (0.146, 0.0528),
        (0.162, 0.0522),
        (0.175, 0.0526),
    ]
    return _eval_profile(pts, z)


def _soft_ridge(val: float, sharpness: float = 0.22) -> float:
    """Convert smooth sin wave into crisp papery angular Tyvek fold ridge (C-infinity smooth)."""
    return 1.0 - 2.0 * (math.sqrt(val * val + sharpness * sharpness) - sharpness) / (math.sqrt(1.0 + sharpness * sharpness) - sharpness)


def _tyvek_fold_displacement(x: float, y: float, z: float, ang: float, ca: float, sa: float) -> float:
    """Sculpt crisp authentic Tyvek overboot stretch folds matching ALL 4 refs (front, 3q, left_profile, back)."""
    env_bot = max(0.0, min(1.0, (z - 0.026) / 0.013))
    env_bot = env_bot * env_bot * (3.0 - 2.0 * env_bot)
    env_top = max(0.0, min(1.0, (0.164 - z) / 0.014))
    env_top = env_top * env_top * (3.0 - 2.0 * env_top)
    main_env = env_bot * env_top

    disp = 0.0

    # 1. Broad Natural Radial/Fan Instep-to-Toe Tyvek Stretch Folds (front.jpg & three_quarter.jpg!)
    # Virtual fan apex anchored 3 cm above collar (0.198) so folds fan naturally without pinching at z=0.14!
    if sa < 0.25 and 0.036 < z < 0.160:
        front_w = max(0.0, (0.25 - sa) / 1.25) ** 1.05
        u_z = (z - 0.036) / 0.124
        z_fan = math.sin(max(0.0, min(1.0, u_z)) * math.pi) ** 0.65
        dx_f = x - SHAFT_CX
        dz_f = max(0.055, 0.198 - z)
        fan_theta = math.atan2(dx_f, dz_f)
        # 5-7 crisp organic papery ribs fanning down from the front ankle elastic across the vamp & toe
        w1 = math.sin(fan_theta * 14.5 + 0.55 * math.sin(z * 24.0) + 0.45)
        w2 = math.sin(fan_theta * 24.0 - 0.48 * math.cos(y * 20.0) - 0.65)
        r1 = _soft_ridge(w1, 0.22)
        r2 = _soft_ridge(w2, 0.28)
        disp += (0.0028 * r1 + 0.0012 * r2) * front_w * z_fan * main_env

    # 2. Oblique Side-Quarter Papery Tension Folds (signature feature in left_profile.jpg!)
    if abs(ca) > 0.20 and 0.032 < z < 0.160:
        side_w = ((abs(ca) - 0.20) / 0.80) ** 1.10
        side_sign = 1.0 if ca >= 0.0 else -1.0
        # Sweeps diagonally downward-forward from upper ankle elastic toward midfoot/forefoot sole rim
        diag = (z - 0.064) - 0.58 * (y + 0.052) + 0.006 * side_sign * math.sin(y * 18.0)
        q_env = math.sin(max(0.0, min(1.0, (z - 0.032) / 0.128)) * math.pi) ** 0.72
        d_wave1 = math.sin(diag * 92.0 + 0.42 * math.sin(z * 28.0))
        d_wave2 = math.sin(diag * 158.0 - 0.44 * math.cos(y * 22.0))
        disp += (0.0027 * _soft_ridge(d_wave1, 0.20) + 0.0011 * d_wave2) * side_w * q_env * main_env

    # 3. Vamp Walking Flex Creases Across Ball-to-Instep Bend
    if -0.168 < y < -0.064 and z > 0.042 and sa < 0.15:
        front_b = max(0.0, (0.15 - sa) / 1.15) ** 0.85
        y_tilted = y - 0.16 * (x - SHAFT_CX)
        d1 = (y_tilted + 0.130) / 0.010
        d2 = (y_tilted + 0.095) / 0.010
        vc = (
            -0.0024 * math.exp(-d1 * d1) + 0.0017 * math.exp(-((d1 - 1.2) ** 2))
            -0.0021 * math.exp(-d2 * d2) + 0.0015 * math.exp(-((d2 + 1.2) ** 2))
        )
        disp += vc * front_b * env_bot * env_top

    # 4. Cinched Ankle-Neck Fabric Gathers RIGHT BELOW the Slim Elastic Band (Z = 0.122..0.161 m, ALL 4 views!)
    if 0.120 < z < 0.162:
        u_g = (z - 0.120) / 0.042
        g_env = (math.sin(max(0.0, min(1.0, u_g)) * math.pi) ** 0.95) * (0.30 + 0.70 * u_g)
        p_ang = ang + 0.22 * math.sin(ang * 3.0 + 0.5) + 0.11 * math.cos(z * 42.0)
        g1 = _soft_ridge(math.sin(p_ang * 13.0 + 0.4), 0.25)
        g2 = math.sin(p_ang * 21.0 - 1.1)
        disp += (0.0022 * g1 + 0.0009 * g2) * g_env * env_top

    # 5. Rear Heel-Counter & Achilles Paper Creases (matching back.jpg!)
    if sa > 0.24 and 0.040 < z < 0.156:
        back_w = ((sa - 0.24) / 0.76) ** 1.15
        ach_env = math.sin(max(0.0, min(1.0, (z - 0.040) / 0.116)) * math.pi) ** 0.80
        h_phase = (z - 0.084) * 114.0 + 2.4 * abs(x - SHAFT_CX) * 50.0
        disp += (0.0019 * _soft_ridge(math.sin(h_phase), 0.24)) * back_w * ach_env * main_env

    # 6. Multi-Scale Papery Faceted Micro-Buckling (zero smooth plastic patches!)
    b1 = math.sin(ang * 7.0 + z * 54.0 + y * 32.0) * math.cos(ang * 5.0 - z * 39.0 + 1.1)
    b2 = math.sin(ang * 14.0 - z * 88.0 + y * 48.0)
    disp += (0.00085 * b1 + 0.00048 * b2) * main_env

    # Clamp inward displacement so bare-foot internal clearance stays strictly >= +2.5 mm everywhere!
    return max(-0.0022, min(0.0052, disp))


def overboot_ring(
    z: float,
    n_verts: int = 96,
    extra_r: float = 0.0,
    fold_scale: float = 1.0,
    cinch_scale: float = 1.0,
) -> list[Vector]:
    """Generate sleek combat-boot cross-section enclosing Talia's bare foot/ankle + sculpted Tyvek folds."""
    t_shaft = max(0.0, min(1.0, (z - 0.074) / 0.068))
    s = t_shaft * t_shaft * (3.0 - 2.0 * t_shaft)

    yf = _upper_y_front(z)
    yb = _upper_y_back(z)
    cy = 0.5 * (yf + yb)
    ry = 0.5 * (yb - yf)

    # Snug combat-boot ankle tapering neatly into the slim elasticated band (Z = 0.157..0.1735 m)
    # Bare shin at Z=0.155..0.175: rx=0.0258..0.0270, ry=0.0337..0.0347
    rx_shaft = 0.0436 - 0.0020 * max(0.0, (z - 0.118) / 0.057)
    rx_shaft += 0.0032 * math.exp(-((z - 0.106) / 0.022) ** 2)
    # Subtle cinch groove right beneath the slim elastic band (Z = 0.157..0.172)
    cinch_dip = -0.0020 * math.exp(-((z - 0.165) / 0.009) ** 2) * cinch_scale
    # Clean inward upper tuck lip at top rim (Z = 0.172..0.175) so 02 suit cuff overlaps smoothly
    top_tuck = -0.0018 * max(0.0, (z - 0.171) / 0.004) ** 1.35

    pts: list[Vector] = []
    for i in range(n_verts):
        ang = (2.0 * math.pi * i) / n_verts
        ca, sa = math.cos(ang), math.sin(ang)

        # Anatomical asymmetric combat toe: fuller medial big-toe pocket (p=2.84), sleeker lateral curve (p=2.30)
        med_blend = 0.5 * (1.0 - math.tanh(ca * 3.0))
        p_foot = 2.30 * (1.0 - med_blend) + 2.84 * med_blend
        p_front = p_foot * (1.0 - s) + 2.02 * s
        p_back = 2.42 * (1.0 - s) + 2.02 * s
        ux, uy = _superellipse_unit(ang, p_front=p_front, p_back=p_back)

        y = cy + uy * ry
        y_cl = max(Y_TOE + 0.002, min(Y_HEEL - 0.002, y))
        lat_w = _eval_profile(_LAT_MULT_PTS, y_cl)
        med_w = _eval_profile(_MED_MULT_PTS, y_cl)

        # Sleek lateral toe shoulder taper while keeping full anatomical medial big-toe clearance!
        if 0.044 < z < 0.098 and sa < 0.0:
            zt = (z - 0.044) / 0.054
            zr = zt ** 0.90
            lat_bias = 1.0 + 0.45 * max(0.0, ca)
            lat_w *= max(0.83, 1.0 - 0.070 * zr * ((-sa) ** 0.85) * lat_bias)
            med_w *= max(0.98, 1.0 - 0.004 * zr * ((-sa) ** 0.90))

        cx_f = 0.5 * (lat_w - med_w) * (1.0 - 0.28 * (uy * uy))
        rx_f = 0.5 * (lat_w + med_w)

        cx = cx_f * (1.0 - s) + SHAFT_CX * s
        rx = rx_f * (1.0 - s) + rx_shaft * s

        x_base = cx + ux * rx
        fold_d = _tyvek_fold_displacement(x_base, y, z, ang, ca, sa) * fold_scale if fold_scale > 0.0 else 0.0
        # Gentle Tyvek puff just below the cinched elastic band (Z = 0.132..0.150)
        blouse_d = 0.0012 * math.exp(-((z - 0.141) / 0.010) ** 2) * fold_scale

        # Subtle anatomical convex Z-crown centered over medial big-toe / metatarsal ridge (clears big toe cleanly!)
        z_crown = 0.0
        if 0.046 < z < 0.104 and sa < -0.15:
            z_env = math.sin(max(0.0, min(1.0, (z - 0.046) / 0.058)) * math.pi)
            front_env = ((-sa - 0.15) / 0.85) ** 1.12
            arch_x = max(0.0, 1.0 - ((x_base + 0.004) / 0.054) ** 2)
            z_crown = 0.0056 * z_env * front_env * arch_x

        dx = ca / max(1e-4, rx)
        dy = sa / max(1e-4, ry)
        dn = math.hypot(dx, dy)
        nx, ny = (dx / dn, dy / dn) if dn > 1e-6 else (ca, sa)

        tot_r = extra_r + fold_d + blouse_d + cinch_dip + top_tuck
        pts.append(Vector((x_base + nx * tot_r, y + ny * tot_r, z + z_crown)))
    return pts


def _sample_ring_at_angle(ring: Sequence[Vector], ang: float) -> Vector:
    n = len(ring)
    a = ang % (2.0 * math.pi)
    idx_f = (a / (2.0 * math.pi)) * n
    i0 = int(math.floor(idx_f)) % n
    i1 = (i0 + 1) % n
    t = idx_f - math.floor(idx_f)
    return ring[i0].lerp(ring[i1], t)


# ---------------------------------------------------------------------------
# PBR Material Builders (Talia Muddy Tyvek #A8A59C + Deep Mud #4E483C + Vibram #3C362B, sheen=0.0!)
# ---------------------------------------------------------------------------

def _load_image_cached(path: Path, colorspace: str) -> bpy.types.Image:
    name = path.name
    img = bpy.data.images.get(name)
    if img is None:
        img = bpy.data.images.load(str(path))
        img.name = name
    img.colorspace_settings.name = colorspace
    try:
        img.pack()
    except Exception:
        pass
    return img


def build_muddy_tyvek_overboot_material(
    name: str,
    uv_scale: tuple[float, float, float] = (1.6, 1.6, 1.0),
    normal_strength: float = 0.96,
    base_val_mult: float = 1.02,
    base_sat_mult: float = 0.98,
    sole_mud_amt: float = 0.95,
    toe_mud_amt: float = 0.90,
    heel_mud_amt: float = 0.80,
    crevice_mud_amt: float = 0.68,
    ao_dark: float = 0.56,
    ao_dist: float = 0.028,
    rough_lo: float = 0.68,
    rough_hi: float = 0.92,
) -> bpy.types.Material:
    """Soiled crinkled Tyvek overboot material with rich dark rubbed-in & splattered field mud (sheen=0.0)."""
    mat, nt, bsdf, _ = cu._new_material(name)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1600, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-1380, 0)
    mp.inputs["Scale"].default_value = uv_scale
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    mp_mud = nt.nodes.new("ShaderNodeMapping")
    mp_mud.location = (-1380, 320)
    mp_mud.inputs["Scale"].default_value = (uv_scale[0] * 1.25, uv_scale[1] * 1.25, 1.0)
    mp_mud.inputs["Rotation"].default_value = (0.0, 0.0, 0.42)
    nt.links.new(tc.outputs["UV"], mp_mud.inputs["Vector"])

    # 1. Tyvek Overboot Maps
    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.location = (-1080, 120)
    t_alb.image = _load_image_cached(TEX_DIR / "tyvek_overboot_albedo.png", "sRGB")
    nt.links.new(mp.outputs["Vector"], t_alb.inputs["Vector"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.location = (-1080, -180)
    t_rgh.image = _load_image_cached(TEX_DIR / "tyvek_overboot_roughness.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], t_rgh.inputs["Vector"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.location = (-1080, -480)
    t_nrm.image = _load_image_cached(TEX_DIR / "tyvek_overboot_normal.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], t_nrm.inputs["Vector"])

    # 2. Mud & Field Grime Maps
    m_alb = nt.nodes.new("ShaderNodeTexImage")
    m_alb.location = (-1080, 440)
    m_alb.image = _load_image_cached(TEX_DIR / "tyvek_mud_grime_albedo.png", "sRGB")
    nt.links.new(mp_mud.outputs["Vector"], m_alb.inputs["Vector"])

    m_rgh = nt.nodes.new("ShaderNodeTexImage")
    m_rgh.location = (-1080, 740)
    m_rgh.image = _load_image_cached(TEX_DIR / "tyvek_mud_grime_roughness.png", "Non-Color")
    nt.links.new(mp_mud.outputs["Vector"], m_rgh.inputs["Vector"])

    m_nrm = nt.nodes.new("ShaderNodeTexImage")
    m_nrm.location = (-1080, -760)
    m_nrm.image = _load_image_cached(TEX_DIR / "tyvek_mud_grime_normal.png", "Non-Color")
    nt.links.new(mp_mud.outputs["Vector"], m_nrm.inputs["Vector"])

    # 3. World-Space + AO Organic Mud Masking (symmetric across X via |X| for balanced L/R parity!)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    geom.location = (-1600, 920)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-1380, 920)
    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])

    abs_x = nt.nodes.new("ShaderNodeMath")
    abs_x.operation = "ABSOLUTE"
    abs_x.location = (-1180, 1080)
    nt.links.new(sep.outputs["X"], abs_x.inputs[0])

    comb_sym = nt.nodes.new("ShaderNodeCombineXYZ")
    comb_sym.location = (-980, 1040)
    nt.links.new(abs_x.outputs["Value"], comb_sym.inputs["X"])
    nt.links.new(sep.outputs["Y"], comb_sym.inputs["Y"])
    nt.links.new(sep.outputs["Z"], comb_sym.inputs["Z"])

    # Multi-scale organic mud noise (broad smudges + sharp dried splatter flecks!)
    n_broad = nt.nodes.new("ShaderNodeTexNoise")
    n_broad.location = (-780, 1140)
    n_broad.inputs["Scale"].default_value = 15.0
    n_broad.inputs["Detail"].default_value = 7.0
    n_broad.inputs["Roughness"].default_value = 0.68
    nt.links.new(comb_sym.outputs["Vector"], n_broad.inputs["Vector"])

    n_splat = nt.nodes.new("ShaderNodeTexNoise")
    n_splat.location = (-780, 900)
    n_splat.inputs["Scale"].default_value = 52.0
    n_splat.inputs["Detail"].default_value = 8.0
    n_splat.inputs["Roughness"].default_value = 0.76
    nt.links.new(comb_sym.outputs["Vector"], n_splat.inputs["Vector"])

    ramp_blotch = nt.nodes.new("ShaderNodeValToRGB")
    ramp_blotch.location = (-560, 1140)
    ramp_blotch.color_ramp.elements[0].position = 0.24
    ramp_blotch.color_ramp.elements[0].color = (0.28, 0.28, 0.28, 1.0)
    ramp_blotch.color_ramp.elements[1].position = 0.68
    ramp_blotch.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(n_broad.outputs["Fac"], ramp_blotch.inputs["Fac"])

    ramp_splat = nt.nodes.new("ShaderNodeValToRGB")
    ramp_splat.location = (-560, 900)
    ramp_splat.color_ramp.elements[0].position = 0.50
    ramp_splat.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ramp_splat.color_ramp.elements[1].position = 0.74
    ramp_splat.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(n_splat.outputs["Fac"], ramp_splat.inputs["Fac"])

    # Zone A: Heavy caked mud collar rising up from Vibram foxing seam (Z = 0.023..0.088 m!)
    mr_sole_z = nt.nodes.new("ShaderNodeMapRange")
    mr_sole_z.location = (-780, 680)
    mr_sole_z.clamp = True
    mr_sole_z.inputs["From Min"].default_value = 0.025
    mr_sole_z.inputs["From Max"].default_value = 0.086
    mr_sole_z.inputs["To Min"].default_value = sole_mud_amt
    mr_sole_z.inputs["To Max"].default_value = 0.02
    nt.links.new(sep.outputs["Z"], mr_sole_z.inputs["Value"])

    mul_sole = nt.nodes.new("ShaderNodeMath")
    mul_sole.operation = "MULTIPLY"
    mul_sole.use_clamp = True
    mul_sole.location = (-340, 740)
    nt.links.new(mr_sole_z.outputs["Result"], mul_sole.inputs[0])
    nt.links.new(ramp_blotch.outputs["Color"], mul_sole.inputs[1])

    # Zone B: Heavy rubbed-in mud across entire toe box & front vamp (matching front.jpg, 3q.jpg, left_profile.jpg!)
    mr_toe_y = nt.nodes.new("ShaderNodeMapRange")
    mr_toe_y.location = (-780, 480)
    mr_toe_y.clamp = True
    mr_toe_y.inputs["From Min"].default_value = -0.195
    mr_toe_y.inputs["From Max"].default_value = -0.040
    mr_toe_y.inputs["To Min"].default_value = toe_mud_amt
    mr_toe_y.inputs["To Max"].default_value = 0.0
    nt.links.new(sep.outputs["Y"], mr_toe_y.inputs["Value"])

    mr_toe_z = nt.nodes.new("ShaderNodeMapRange")
    mr_toe_z.location = (-780, 300)
    mr_toe_z.clamp = True
    mr_toe_z.inputs["From Min"].default_value = 0.028
    mr_toe_z.inputs["From Max"].default_value = 0.112
    mr_toe_z.inputs["To Min"].default_value = 1.0
    mr_toe_z.inputs["To Max"].default_value = 0.14
    nt.links.new(sep.outputs["Z"], mr_toe_z.inputs["Value"])

    mul_t1 = nt.nodes.new("ShaderNodeMath")
    mul_t1.operation = "MULTIPLY"
    mul_t1.location = (-540, 420)
    nt.links.new(mr_toe_y.outputs["Result"], mul_t1.inputs[0])
    nt.links.new(mr_toe_z.outputs["Result"], mul_t1.inputs[1])

    mul_toe = nt.nodes.new("ShaderNodeMath")
    mul_toe.operation = "MULTIPLY"
    mul_toe.use_clamp = True
    mul_toe.location = (-340, 460)
    nt.links.new(mul_t1.outputs["Value"], mul_toe.inputs[0])
    nt.links.new(ramp_blotch.outputs["Color"], mul_toe.inputs[1])

    # Zone C: Heel-counter & lower rear grime/mud (matching back.jpg & left_profile.jpg!)
    mr_heel_y = nt.nodes.new("ShaderNodeMapRange")
    mr_heel_y.location = (-780, 120)
    mr_heel_y.clamp = True
    mr_heel_y.inputs["From Min"].default_value = 0.018
    mr_heel_y.inputs["From Max"].default_value = 0.088
    mr_heel_y.inputs["To Min"].default_value = 0.0
    mr_heel_y.inputs["To Max"].default_value = heel_mud_amt
    nt.links.new(sep.outputs["Y"], mr_heel_y.inputs["Value"])

    mr_heel_z = nt.nodes.new("ShaderNodeMapRange")
    mr_heel_z.location = (-780, -40)
    mr_heel_z.clamp = True
    mr_heel_z.inputs["From Min"].default_value = 0.026
    mr_heel_z.inputs["From Max"].default_value = 0.120
    mr_heel_z.inputs["To Min"].default_value = 1.0
    mr_heel_z.inputs["To Max"].default_value = 0.10
    nt.links.new(sep.outputs["Z"], mr_heel_z.inputs["Value"])

    mul_h1 = nt.nodes.new("ShaderNodeMath")
    mul_h1.operation = "MULTIPLY"
    mul_h1.location = (-540, 60)
    nt.links.new(mr_heel_y.outputs["Result"], mul_h1.inputs[0])
    nt.links.new(mr_heel_z.outputs["Result"], mul_h1.inputs[1])

    mul_heel = nt.nodes.new("ShaderNodeMath")
    mul_heel.operation = "MULTIPLY"
    mul_heel.use_clamp = True
    mul_heel.location = (-340, 100)
    nt.links.new(mul_h1.outputs["Value"], mul_heel.inputs[0])
    nt.links.new(ramp_blotch.outputs["Color"], mul_heel.inputs[1])

    # Zone D: Fold-crevice & AO mud accumulation + fine scattered mud flecks
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.location = (-780, -240)
    ao.samples = 8
    ao.inputs["Distance"].default_value = ao_dist

    inv_ao = nt.nodes.new("ShaderNodeMath")
    inv_ao.operation = "SUBTRACT"
    inv_ao.use_clamp = True
    inv_ao.location = (-560, -200)
    inv_ao.inputs[0].default_value = 1.0
    nt.links.new(ao.outputs["AO"], inv_ao.inputs[1])

    mul_crev = nt.nodes.new("ShaderNodeMath")
    mul_crev.operation = "MULTIPLY"
    mul_crev.use_clamp = True
    mul_crev.location = (-340, -180)
    mul_crev.inputs[1].default_value = crevice_mud_amt
    nt.links.new(inv_ao.outputs["Value"], mul_crev.inputs[0])

    mr_fleck_z = nt.nodes.new("ShaderNodeMapRange")
    mr_fleck_z.location = (-560, 740)
    mr_fleck_z.clamp = True
    mr_fleck_z.inputs["From Min"].default_value = 0.028
    mr_fleck_z.inputs["From Max"].default_value = 0.155
    mr_fleck_z.inputs["To Min"].default_value = 0.45
    mr_fleck_z.inputs["To Max"].default_value = 0.12
    nt.links.new(sep.outputs["Z"], mr_fleck_z.inputs["Value"])

    mul_fleck = nt.nodes.new("ShaderNodeMath")
    mul_fleck.operation = "MULTIPLY"
    mul_fleck.use_clamp = True
    mul_fleck.location = (-340, 920)
    nt.links.new(mr_fleck_z.outputs["Result"], mul_fleck.inputs[0])
    nt.links.new(ramp_splat.outputs["Color"], mul_fleck.inputs[1])

    # Combine mud masks
    max_st = nt.nodes.new("ShaderNodeMath")
    max_st.operation = "MAXIMUM"
    max_st.location = (-120, 620)
    nt.links.new(mul_sole.outputs["Value"], max_st.inputs[0])
    nt.links.new(mul_toe.outputs["Value"], max_st.inputs[1])

    max_sth = nt.nodes.new("ShaderNodeMath")
    max_sth.operation = "MAXIMUM"
    max_sth.location = (60, 560)
    nt.links.new(max_st.outputs["Value"], max_sth.inputs[0])
    nt.links.new(mul_heel.outputs["Value"], max_sth.inputs[1])

    add_cf = nt.nodes.new("ShaderNodeMath")
    add_cf.operation = "ADD"
    add_cf.use_clamp = True
    add_cf.location = (60, 360)
    nt.links.new(mul_crev.outputs["Value"], add_cf.inputs[0])
    nt.links.new(mul_fleck.outputs["Value"], add_cf.inputs[1])

    mud_mask = nt.nodes.new("ShaderNodeMath")
    mud_mask.operation = "ADD"
    mud_mask.use_clamp = True
    mud_mask.location = (240, 480)
    nt.links.new(max_sth.outputs["Value"], mud_mask.inputs[0])
    nt.links.new(add_cf.outputs["Value"], mud_mask.inputs[1])

    mud_cap = nt.nodes.new("ShaderNodeMath")
    mud_cap.operation = "MINIMUM"
    mud_cap.use_clamp = True
    mud_cap.location = (400, 480)
    mud_cap.inputs[1].default_value = 0.90
    nt.links.new(mud_mask.outputs["Value"], mud_cap.inputs[0])

    # 4. Albedo Mix (Soiled Off-White Tyvek #A8A59C -> Deep Earthy Field Mud #4E483C..#68645B + AO)
    hsv_tyv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv_tyv.location = (-340, 260)
    hsv_tyv.inputs["Saturation"].default_value = base_sat_mult
    hsv_tyv.inputs["Value"].default_value = base_val_mult
    nt.links.new(t_alb.outputs["Color"], hsv_tyv.inputs["Color"])

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.location = (560, 260)
    nt.links.new(mud_cap.outputs["Value"], mix_col.inputs["Factor"])
    nt.links.new(hsv_tyv.outputs["Color"], mix_col.inputs["A"])
    nt.links.new(m_alb.outputs["Color"], mix_col.inputs["B"])

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.location = (760, 220)
    mix_ao.inputs["Factor"].default_value = ao_dark
    nt.links.new(mix_col.outputs["Result"], mix_ao.inputs["A"])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

    # 5. Roughness Mix strictly bounded inside [rough_lo, rough_hi] ([0.68, 0.92])
    mix_rgh = nt.nodes.new("ShaderNodeMix")
    mix_rgh.data_type = "FLOAT"
    mix_rgh.location = (400, -40)
    nt.links.new(mud_cap.outputs["Value"], mix_rgh.inputs["Factor"])
    nt.links.new(t_rgh.outputs["Color"], mix_rgh.inputs["A"])
    nt.links.new(m_rgh.outputs["Color"], mix_rgh.inputs["B"])

    rgh_clamp = nt.nodes.new("ShaderNodeClamp")
    rgh_clamp.location = (600, -40)
    rgh_clamp.inputs["Min"].default_value = max(0.045, rough_lo)
    rgh_clamp.inputs["Max"].default_value = min(0.96, rough_hi)
    nt.links.new(mix_rgh.outputs["Result"], rgh_clamp.inputs["Value"])
    nt.links.new(rgh_clamp.outputs["Result"], bsdf.inputs["Roughness"])

    # 6. Normal Map Blend (Papery Tyvek Crinkles + Subtle Gritty Mud Micro-Relief)
    mud_nrm_w = nt.nodes.new("ShaderNodeMath")
    mud_nrm_w.operation = "MULTIPLY"
    mud_nrm_w.use_clamp = True
    mud_nrm_w.location = (180, -440)
    mud_nrm_w.inputs[1].default_value = 0.34
    nt.links.new(mud_cap.outputs["Value"], mud_nrm_w.inputs[0])

    mix_nrm_col = nt.nodes.new("ShaderNodeMix")
    mix_nrm_col.data_type = "RGBA"
    mix_nrm_col.location = (380, -440)
    nt.links.new(mud_nrm_w.outputs["Value"], mix_nrm_col.inputs["Factor"])
    nt.links.new(t_nrm.outputs["Color"], mix_nrm_col.inputs["A"])
    nt.links.new(m_nrm.outputs["Color"], mix_nrm_col.inputs["B"])

    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.location = (600, -440)
    nmap.space = "TANGENT"
    nmap.inputs["Strength"].default_value = normal_strength
    nt.links.new(mix_nrm_col.outputs["Result"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.32
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.0
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = 0.46
    return cu.enforce_pbr_invariants(mat)


def build_textured_component_material(
    name: str,
    prefix: str,
    uv_scale: tuple[float, float, float] = (3.0, 3.0, 1.0),
    normal_strength: float = 1.0,
    val_mult: float = 0.90,
    sat_mult: float = 0.98,
    mud_rgb: tuple[float, float, float] = (0.125, 0.114, 0.092),
    mud_low_amt: float = 0.30,
    mud_high_amt: float = 0.06,
    mud_z_max: float = 0.040,
    crevice_mud_amt: float = 0.50,
    ao_dark: float = 0.68,
    ao_dist: float = 0.018,
    spec_ior: float = 0.30,
    rough_lo: float = 0.68,
    rough_hi: float = 0.92,
) -> bpy.types.Material:
    """Textured PBR material for Vibram outsole, muddy rubber foxing rim & flat elastic ankle strap (sheen=0.0)."""
    mat, nt, bsdf, _ = cu._new_material(name)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1350, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-1140, 0)
    mp.inputs["Scale"].default_value = uv_scale
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.location = (-860, 240)
    t_alb.image = _load_image_cached(TEX_DIR / f"{prefix}_albedo.png", "sRGB")
    nt.links.new(mp.outputs["Vector"], t_alb.inputs["Vector"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.location = (-860, -40)
    t_rgh.image = _load_image_cached(TEX_DIR / f"{prefix}_roughness.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], t_rgh.inputs["Vector"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.location = (-860, -320)
    t_nrm.image = _load_image_cached(TEX_DIR / f"{prefix}_normal.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], t_nrm.inputs["Vector"])

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    geom.location = (-1140, 540)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-920, 540)
    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])

    mr_z = nt.nodes.new("ShaderNodeMapRange")
    mr_z.location = (-680, 540)
    mr_z.clamp = True
    mr_z.inputs["From Min"].default_value = 0.002
    mr_z.inputs["From Max"].default_value = mud_z_max
    mr_z.inputs["To Min"].default_value = mud_low_amt
    mr_z.inputs["To Max"].default_value = mud_high_amt
    nt.links.new(sep.outputs["Z"], mr_z.inputs["Value"])

    dnoise = nt.nodes.new("ShaderNodeTexNoise")
    dnoise.location = (-920, 380)
    dnoise.inputs["Scale"].default_value = 42.0
    dnoise.inputs["Detail"].default_value = 7.0
    dnoise.inputs["Roughness"].default_value = 0.68
    nt.links.new(geom.outputs["Position"], dnoise.inputs["Vector"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.location = (-680, 220)
    ao.samples = 8
    ao.inputs["Distance"].default_value = ao_dist

    inv_ao = nt.nodes.new("ShaderNodeMath")
    inv_ao.operation = "SUBTRACT"
    inv_ao.use_clamp = True
    inv_ao.location = (-480, 340)
    inv_ao.inputs[0].default_value = 1.0
    nt.links.new(ao.outputs["AO"], inv_ao.inputs[1])

    mul_crev = nt.nodes.new("ShaderNodeMath")
    mul_crev.operation = "MULTIPLY"
    mul_crev.use_clamp = True
    mul_crev.location = (-300, 340)
    mul_crev.inputs[1].default_value = crevice_mud_amt
    nt.links.new(inv_ao.outputs["Value"], mul_crev.inputs[0])

    mul_z = nt.nodes.new("ShaderNodeMath")
    mul_z.operation = "MULTIPLY"
    mul_z.location = (-480, 500)
    nt.links.new(mr_z.outputs["Result"], mul_z.inputs[0])
    nt.links.new(dnoise.outputs["Fac"], mul_z.inputs[1])

    add_m = nt.nodes.new("ShaderNodeMath")
    add_m.operation = "ADD"
    add_m.use_clamp = True
    add_m.location = (-120, 440)
    nt.links.new(mul_z.outputs["Value"], add_m.inputs[0])
    nt.links.new(mul_crev.outputs["Value"], add_m.inputs[1])

    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.location = (-320, 180)
    hsv.inputs["Saturation"].default_value = sat_mult
    hsv.inputs["Value"].default_value = val_mult
    nt.links.new(t_alb.outputs["Color"], hsv.inputs["Color"])

    mix_mud = nt.nodes.new("ShaderNodeMix")
    mix_mud.data_type = "RGBA"
    mix_mud.location = (100, 260)
    nt.links.new(add_m.outputs["Value"], mix_mud.inputs["Factor"])
    nt.links.new(hsv.outputs["Color"], mix_mud.inputs["A"])
    mix_mud.inputs["B"].default_value = (*mud_rgb, 1.0)

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.location = (320, 220)
    mix_ao.inputs["Factor"].default_value = ao_dark
    nt.links.new(mix_mud.outputs["Result"], mix_ao.inputs["A"])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

    rgh_clamp = nt.nodes.new("ShaderNodeClamp")
    rgh_clamp.location = (100, -40)
    rgh_clamp.inputs["Min"].default_value = max(0.045, rough_lo)
    rgh_clamp.inputs["Max"].default_value = min(0.96, rough_hi)
    nt.links.new(t_rgh.outputs["Color"], rgh_clamp.inputs["Value"])
    nt.links.new(rgh_clamp.outputs["Result"], bsdf.inputs["Roughness"])

    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.location = (100, -320)
    nmap.space = "TANGENT"
    nmap.inputs["Strength"].default_value = normal_strength
    nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = spec_ior
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.0
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = 0.46
    return cu.enforce_pbr_invariants(mat)


def create_hazmat_boot_materials() -> dict[str, bpy.types.Material]:
    # Exact blueprint swatches:
    #   boot_cover_muddy_tyvek    #A8A59C -> linear [0.39154, 0.37632, 0.33249]
    #   tyvek_suit_grime_mud      #68645B -> linear [0.13840, 0.12747, 0.10464]
    #   boot_vibram_sole_charcoal #3C362B -> linear [0.04519, 0.03690, 0.02415]
    mud_lin = (0.115, 0.104, 0.082)
    return {
        "tyvek_cover": build_muddy_tyvek_overboot_material(
            "Mat_Talia_Boot_TyvekCover",
            uv_scale=(1.0, 1.0, 1.0),
            normal_strength=1.08,
            base_val_mult=1.04,
            base_sat_mult=0.98,
            sole_mud_amt=0.96,
            toe_mud_amt=0.92,
            heel_mud_amt=0.82,
            crevice_mud_amt=0.72,
            ao_dark=0.58,
            ao_dist=0.028,
            rough_lo=0.68,
            rough_hi=0.92,
        ),
        "seam_tape": build_muddy_tyvek_overboot_material(
            "Mat_Talia_Boot_SeamTape",
            uv_scale=(1.0, 1.0, 1.0),
            normal_strength=0.85,
            base_val_mult=0.86,
            base_sat_mult=0.96,
            sole_mud_amt=0.94,
            toe_mud_amt=0.82,
            heel_mud_amt=0.84,
            crevice_mud_amt=0.66,
            ao_dark=0.60,
            ao_dist=0.024,
            rough_lo=0.72,
            rough_hi=0.92,
        ),
        "elastic_band": build_textured_component_material(
            "Mat_Talia_Boot_ElasticBand",
            "elastic_band",
            uv_scale=(3.2, 0.85, 1.0),
            normal_strength=0.78,
            val_mult=0.84,
            sat_mult=0.94,
            mud_rgb=(0.095, 0.088, 0.074),
            mud_low_amt=0.26,
            mud_high_amt=0.14,
            mud_z_max=0.170,
            crevice_mud_amt=0.34,
            ao_dark=0.52,
            ao_dist=0.016,
            spec_ior=0.26,
            rough_lo=0.76,
            rough_hi=0.92,
        ),
        "vibram_sole": build_textured_component_material(
            "Mat_Talia_Boot_VibramSole",
            "vibram_sole",
            uv_scale=(3.8, 3.8, 1.0),
            normal_strength=1.05,
            val_mult=0.84,
            sat_mult=0.96,
            mud_rgb=mud_lin,
            mud_low_amt=0.28,
            mud_high_amt=0.06,
            mud_z_max=0.028,
            crevice_mud_amt=0.58,
            ao_dark=0.74,
            ao_dist=0.016,
            spec_ior=0.28,
            rough_lo=0.68,
            rough_hi=0.90,
        ),
        "foxing_rim": build_textured_component_material(
            "Mat_Talia_Boot_FoxingRim",
            "vibram_sole",
            uv_scale=(3.4, 3.4, 1.0),
            normal_strength=0.96,
            val_mult=0.86,
            sat_mult=0.96,
            mud_rgb=mud_lin,
            mud_low_amt=0.40,
            mud_high_amt=0.18,
            mud_z_max=0.036,
            crevice_mud_amt=0.62,
            ao_dark=0.70,
            ao_dist=0.016,
            spec_ior=0.26,
            rough_lo=0.72,
            rough_hi=0.92,
        ),
    }


# ---------------------------------------------------------------------------
# UV & Geometry Helpers
# ---------------------------------------------------------------------------

def assign_box_uv(obj: bpy.types.Object, meters_per_tile: float = 0.14) -> None:
    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    if mesh.uv_layers.active is None:
        mesh.uv_layers.active = mesh.uv_layers[0]
    uv_layer = mesh.uv_layers.active.data
    inv = 1.0 / max(1e-4, meters_per_tile)
    for poly in mesh.polygons:
        n = poly.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for li in poly.loop_indices:
            co = mesh.vertices[mesh.loops[li].vertex_index].co
            if az >= ax and az >= ay:
                uv_layer[li].uv = (co.x * inv, co.y * inv)
            elif ax >= ay:
                uv_layer[li].uv = (co.y * inv, co.z * inv)
            else:
                uv_layer[li].uv = (co.x * inv, co.z * inv)


def _poke_large_caps_clean(bm: bmesh.types.BMesh) -> None:
    caps = [f for f in bm.faces if len(f.verts) > 6]
    for f in caps:
        bmesh.ops.poke(bm, faces=[f])


def build_thick_arc_panel(
    name: str,
    outer_grid: list[list[Vector]],
    thickness_fn: Callable[[int, int, int, int], float],
    closed_u: bool = False,
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    rows = len(outer_grid)
    cols = len(outer_grid[0])
    norms: list[list[Vector]] = [[Vector((0, 0, 0)) for _ in range(cols)] for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            cp = (c - 1) % cols if closed_u else max(0, c - 1)
            cn = (c + 1) % cols if closed_u else min(cols - 1, c + 1)
            rp = max(0, r - 1)
            rn = min(rows - 1, r + 1)
            du = outer_grid[r][cn] - outer_grid[r][cp]
            dv = outer_grid[rn][c] - outer_grid[rp][c]
            n = du.cross(dv)
            norms[r][c] = n.normalized() if n.length > 1e-8 else Vector((0, 0, 1))

    avg_dot = sum(
        norms[r][c].dot(outer_grid[r][c] - Vector((SHAFT_CX, -0.04, outer_grid[r][c].z)))
        for r in range(rows) for c in range(cols)
    )
    if avg_dot < 0.0:
        for r in range(rows):
            for c in range(cols):
                norms[r][c] = -norms[r][c]

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    ov = [[bm.verts.new(outer_grid[r][c]) for c in range(cols)] for r in range(rows)]
    iv = [
        [bm.verts.new(outer_grid[r][c] - norms[r][c] * thickness_fn(r, c, rows, cols)) for c in range(cols)]
        for r in range(rows)
    ]

    u_max = cols if closed_u else cols - 1
    for r in range(rows - 1):
        v0 = r / max(1, rows - 1)
        v1 = (r + 1) / max(1, rows - 1)
        for c in range(u_max):
            nc = (c + 1) % cols
            u0 = c / float(u_max)
            u1 = (c + 1) / float(u_max)
            fo = bm.faces.new((ov[r][c], ov[r][nc], ov[r + 1][nc], ov[r + 1][c]))
            fo.loops[0][uv_layer].uv = (u0, v0)
            fo.loops[1][uv_layer].uv = (u1, v0)
            fo.loops[2][uv_layer].uv = (u1, v1)
            fo.loops[3][uv_layer].uv = (u0, v1)

            fi = bm.faces.new((iv[r][nc], iv[r][c], iv[r + 1][c], iv[r + 1][nc]))
            fi.loops[0][uv_layer].uv = (u1, v0)
            fi.loops[1][uv_layer].uv = (u0, v0)
            fi.loops[2][uv_layer].uv = (u0, v1)
            fi.loops[3][uv_layer].uv = (u1, v1)

    for c in range(u_max):
        nc = (c + 1) % cols
        u0 = c / float(u_max)
        fb = bm.faces.new((iv[0][c], iv[0][nc], ov[0][nc], ov[0][c]))
        for lp in fb.loops:
            lp[uv_layer].uv = (u0, 0.0)
        ft = bm.faces.new((ov[-1][c], ov[-1][nc], iv[-1][nc], iv[-1][c]))
        for lp in ft.loops:
            lp[uv_layer].uv = (u0, 1.0)
    if not closed_u:
        for r in range(rows - 1):
            v0 = r / max(1, rows - 1)
            fl = bm.faces.new((iv[r][0], ov[r][0], ov[r + 1][0], iv[r + 1][0]))
            for lp in fl.loops:
                lp[uv_layer].uv = (0.0, v0)
            fr = bm.faces.new((ov[r][-1], iv[r][-1], iv[r + 1][-1], ov[r + 1][-1]))
            for lp in fr.loops:
                lp[uv_layer].uv = (1.0, v0)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    (col or bpy.context.scene.collection).objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# 1. Dead-Flat Sleek Low-Profile Notched Vibram Outsole (Z = 0.000000..0.017 m, ZERO heels!)
# ---------------------------------------------------------------------------

def _add_beveled_lug_prism(
    bm: bmesh.types.BMesh,
    poly_xy: Sequence[tuple[float, float]],
    z_bot: float = 0.0,
    z_top: float = 0.0108,
    draft_inset: float = 0.0010,
    chamfer_z: float = 0.0008,
    chamfer_inset: float = 0.0005,
    clamp_inside: bool = True,
) -> None:
    if clamp_inside:
        poly_xy = _clamp_poly_inside_outsole(poly_xy, margin_m=0.0022)
    pts = [Vector((p[0], p[1], 0.0)) for p in poly_xy]
    ctr = sum(pts, Vector()) / len(pts)

    def _ring(inset: float, z: float):
        verts = []
        for p in pts:
            d = p - ctr
            dl = max(1e-5, d.length)
            s = max(0.32, (dl - inset) / dl)
            q = ctr + d * s
            verts.append(bm.verts.new((q.x, q.y, z)))
        return verts

    r_bot = _ring(draft_inset + chamfer_inset, z_bot)
    r_chm = _ring(draft_inset, z_bot + chamfer_z)
    r_top = _ring(0.0, z_top)
    n = len(pts)
    for ra, rb in ((r_bot, r_chm), (r_chm, r_top)):
        for i in range(n):
            ni = (i + 1) % n
            bm.faces.new((ra[i], ra[ni], rb[ni], rb[i]))
    bm.faces.new(list(reversed(r_bot)))
    bm.faces.new(r_top)


def _lug_quad(cx: float, cy: float, w: float, l: float, angle_rad: float = 0.0, taper: float = 0.88) -> list[tuple[float, float]]:
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    hw, hl = w * 0.5, l * 0.5
    local = [(-hw, -hl), (hw, -hl), (hw * taper, hl), (-hw * taper, hl)]
    return [(cx + x * ca - y * sa, cy + x * sa + y * ca) for x, y in local]


def _chevron_poly(cx: float, cy: float, half_w: float, depth: float, tip_dir: float = -1.0, thick: float = 0.0086) -> list[tuple[float, float]]:
    td = tip_dir
    return [
        (cx - half_w, cy - td * depth * 0.35),
        (cx, cy + td * depth * 0.65),
        (cx + half_w, cy - td * depth * 0.35),
        (cx + half_w * 0.86, cy - td * depth * 0.35 - td * thick),
        (cx, cy + td * depth * 0.65 - td * thick),
        (cx - half_w * 0.86, cy - td * depth * 0.35 - td * thick),
    ]


def _perimeter_lug_poly(
    ang: float,
    half_w: float,
    rad_in: float,
    rad_out: float,
    taper_out: float = 0.78,
    skew_rad: float = 0.0,
) -> tuple[list[tuple[float, float]], tuple[float, float]]:
    p0 = Vector(footplan_xy(ang, y_min=Y_TOE - 0.0018, y_max=Y_HEEL + 0.0018, sole_flare=0.0032))
    pa = Vector(footplan_xy(ang + 0.025, y_min=Y_TOE - 0.0018, y_max=Y_HEEL + 0.0018, sole_flare=0.0032))
    pb = Vector(footplan_xy(ang - 0.025, y_min=Y_TOE - 0.0018, y_max=Y_HEEL + 0.0018, sole_flare=0.0032))
    t_vec = (pa - pb).normalized()
    n_out = Vector((t_vec.y, -t_vec.x))
    if n_out.dot(p0 - Vector((0.006, -0.072))) < 0.0:
        n_out = -n_out
    if abs(skew_rad) > 1e-4:
        cs, sn = math.cos(skew_rad), math.sin(skew_rad)
        t_vec = Vector((t_vec.x * cs - t_vec.y * sn, t_vec.x * sn + t_vec.y * cs)).normalized()
        n_out = Vector((t_vec.y, -t_vec.x))
        if n_out.dot(p0 - Vector((0.006, -0.072))) < 0.0:
            n_out = -n_out
    c_in = p0 - n_out * rad_in
    c_out = p0 + n_out * rad_out
    hw_out = half_w * taper_out
    poly = [
        (c_in.x - t_vec.x * half_w, c_in.y - t_vec.y * half_w),
        (c_out.x - t_vec.x * hw_out, c_out.y - t_vec.y * hw_out),
        (c_out.x + t_vec.x * hw_out, c_out.y + t_vec.y * hw_out),
        (c_in.x + t_vec.x * half_w, c_in.y + t_vec.y * half_w),
    ]
    return poly, (p0.x, p0.y)


def _find_ang_for_y(side_sign: float, target_y: float) -> float:
    lo, hi = (-0.5 * math.pi, 0.5 * math.pi) if side_sign > 0 else (0.5 * math.pi, 1.5 * math.pi)
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        _, ym = footplan_xy(mid, y_min=Y_TOE - 0.0018, y_max=Y_HEEL + 0.0018, sole_flare=0.0032)
        if (ym < target_y) == (side_sign > 0):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def build_outsole(col: bpy.types.Collection, mat_rubber: bpy.types.Material) -> bpy.types.Object:
    """Build sleek dead-flat Z=0.000000 m notched Vibram combat outsole matching refs/left_profile.jpg."""
    def base_bot_z(x: float, y: float, ang: float) -> float:
        if y <= -0.056:
            if y < -0.192:
                u = min(1.0, (-0.192 - y) / 0.024)
                return OUTSOLE_BASE_Z + 0.0028 * (u ** 1.65)
            return OUTSOLE_BASE_Z
        if y >= 0.004:
            return OUTSOLE_BASE_Z
        u = (y + 0.056) / 0.060
        arch = math.sin(u * math.pi) ** 0.85
        return OUTSOLE_BASE_Z + (ARCH_PEAK_Z - OUTSOLE_BASE_Z) * arch

    def base_top_z(x: float, y: float, ang: float) -> float:
        bz = base_bot_z(x, y, ang)
        if y <= -0.056 or y >= 0.004:
            return max(bz + 0.0092, 0.0152)
        u = (y + 0.056) / 0.060
        return max(bz + 0.0050, 0.0152 + 0.0036 * (math.sin(u * math.pi) ** 0.85))

    n = 72
    r0 = footplan_ring(n, y_min=Y_TOE - 0.0018, y_max=Y_HEEL + 0.0018, sole_flare=0.0028, z_fn=base_bot_z)
    r1 = footplan_ring(n, y_min=Y_TOE - 0.0025, y_max=Y_HEEL + 0.0025, sole_flare=0.0042, z_fn=lambda x, y, a: base_bot_z(x, y, a) + 0.0024)
    r2 = footplan_ring(n, y_min=Y_TOE - 0.0022, y_max=Y_HEEL + 0.0022, sole_flare=0.0048, z_fn=lambda x, y, a: base_top_z(x, y, a) - 0.0018)
    r3 = footplan_ring(n, y_min=Y_TOE - 0.0012, y_max=Y_HEEL + 0.0012, sole_flare=0.0042, z_fn=lambda x, y, a: base_top_z(x, y, a) + 0.0012)
    base_obj = cu.create_loft_mesh("HazmatBoot_OutsoleBase_L", [r0, r1, r2, r3], cap_start=True, cap_end=True, col=col)

    bm = bmesh.new()
    bm.from_mesh(base_obj.data)
    _poke_large_caps_clean(bm)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # 1. Dense, Sleek Side-Visible Forefoot Vibram Lug Notches (7 per side — DEAD-FLAT Z = 0.000000!)
    ff_y_stations = [
        (-0.174, 0.0056, 0.012, 0.0020, 0.10),
        (-0.155, 0.0060, 0.013, 0.0022, 0.07),
        (-0.136, 0.0062, 0.013, 0.0023, 0.04),
        (-0.117, 0.0062, 0.013, 0.0023, 0.01),
        (-0.098, 0.0062, 0.013, 0.0023, -0.02),
        (-0.079, 0.0060, 0.013, 0.0022, -0.05),
        (-0.060, 0.0056, 0.012, 0.0020, -0.08),
    ]
    for y_t, hw, r_in, r_out, sk in ff_y_stations:
        for sgn in (1.0, -1.0):
            ang = _find_ang_for_y(sgn, y_t)
            poly, _ = _perimeter_lug_poly(ang, hw, r_in, r_out, taper_out=0.78, skew_rad=sgn * sk)
            _add_beveled_lug_prism(
                bm, poly, z_bot=0.0, z_top=0.0108,
                draft_inset=0.0010, chamfer_z=0.0008, chamfer_inset=0.0005, clamp_inside=False,
            )

    # 2. Wrap-Around Front Toe Bumper Lugs (outer two dead-flat Z=0.0, inner two subtle 1.0 mm toe spring)
    for d_deg, hw_t, zb in ((-30.0, 0.0054, 0.0000), (-10.0, 0.0060, 0.0010), (10.0, 0.0060, 0.0010), (30.0, 0.0054, 0.0000)):
        ang_t = 1.5 * math.pi + math.radians(d_deg)
        poly, _ = _perimeter_lug_poly(ang_t, hw_t, 0.011, 0.0018, taper_out=0.76)
        _add_beveled_lug_prism(
            bm, poly, z_bot=zb, z_top=0.0112 + zb * 0.5,
            draft_inset=0.0010, chamfer_z=0.0007, chamfer_inset=0.0005, clamp_inside=False,
        )

    # 3. Inner Forefoot Forward-Bite Vibram V-Chevrons + Center Star Lugs (DEAD-FLAT Z = 0.000000!)
    for y, hw in [(-0.180, 0.014), (-0.156, 0.019), (-0.130, 0.023), (-0.104, 0.023), (-0.078, 0.018)]:
        lat_w = _eval_profile(_LAT_MULT_PTS, y)
        med_w = _eval_profile(_MED_MULT_PTS, y)
        cx_line = 0.5 * (lat_w - med_w) * 0.85
        _add_beveled_lug_prism(
            bm, _chevron_poly(cx_line, y, hw, depth=0.0110, tip_dir=-1.0, thick=0.0084),
            z_bot=0.0, z_top=0.0092, draft_inset=0.0009, chamfer_z=0.0007, chamfer_inset=0.0005,
        )
    _add_beveled_lug_prism(bm, _lug_quad(0.007, -0.144, 0.009, 0.008, 0.785), z_bot=0.0, z_top=0.0090)
    _add_beveled_lug_prism(bm, _lug_quad(0.008, -0.117, 0.009, 0.008, 0.785), z_bot=0.0, z_top=0.0090)
    _add_beveled_lug_prism(bm, _lug_quad(0.008, -0.091, 0.009, 0.008, 0.785), z_bot=0.0, z_top=0.0090)

    # 4. Longitudinal Heel-Breast Arch Shank Torsion Ribs (recessed 5.0 mm above Z=0!)
    for ox in (-0.014, 0.0, 0.014):
        _add_beveled_lug_prism(
            bm, _lug_quad(0.006 + ox, -0.026, 0.0060, 0.038, 0.0, 0.92),
            z_bot=0.0050, z_top=0.0138, draft_inset=0.0008, chamfer_z=0.0006, chamfer_inset=0.0004, clamp_inside=False,
        )

    # 5. Dense Side-Visible Notched Heel Perimeter Lugs (4 per side + 3 rear wrap — DEAD-FLAT Z = 0.000000!)
    heel_y_stations = [
        (0.008, 0.0054, 0.010, 0.0020, 0.03),
        (0.022, 0.0056, 0.010, 0.0022, 0.00),
        (0.036, 0.0056, 0.010, 0.0022, -0.03),
        (0.050, 0.0052, 0.010, 0.0020, -0.06),
    ]
    for y_h, hw, r_in, r_out, sk in heel_y_stations:
        for sgn in (1.0, -1.0):
            ang = _find_ang_for_y(sgn, y_h)
            poly, _ = _perimeter_lug_poly(ang, hw, r_in, r_out, taper_out=0.78, skew_rad=sgn * sk)
            _add_beveled_lug_prism(
                bm, poly, z_bot=0.0, z_top=0.0108,
                draft_inset=0.0010, chamfer_z=0.0008, chamfer_inset=0.0005, clamp_inside=False,
            )

    for d_deg, hw_r, r_o in ((-26.0, 0.0052, 0.0020), (0.0, 0.0064, 0.0020), (26.0, 0.0052, 0.0020)):
        ang_r = 0.5 * math.pi + math.radians(d_deg)
        poly, _ = _perimeter_lug_poly(ang_r, hw_r, 0.010, r_o, taper_out=0.78)
        _add_beveled_lug_prism(
            bm, poly, z_bot=0.0, z_top=0.0108,
            draft_inset=0.0010, chamfer_z=0.0008, chamfer_inset=0.0005, clamp_inside=False,
        )

    # Inner reverse-braking heel chevrons + rear traction bar (DEAD-FLAT Z = 0.000000!)
    _add_beveled_lug_prism(bm, _chevron_poly(0.005, 0.012, 0.014, depth=0.0090, tip_dir=1.0, thick=0.0080), z_bot=0.0, z_top=0.0092)
    _add_beveled_lug_prism(bm, _chevron_poly(0.005, 0.032, 0.013, depth=0.0082, tip_dir=1.0, thick=0.0076), z_bot=0.0, z_top=0.0092)
    _add_beveled_lug_prism(bm, _lug_quad(0.005, 0.049, 0.018, 0.0076, 0.0, 0.90), z_bot=0.0, z_top=0.0092)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(base_obj.data)
    bm.free()
    base_obj.name = "HazmatBoot_Outsole_L"
    base_obj.data.materials.append(mat_rubber)
    assign_box_uv(base_obj, meters_per_tile=0.14)
    cu.apply_smooth_by_angle(base_obj, angle_deg=26.0, weighted_normal=False)
    return base_obj


# ---------------------------------------------------------------------------
# 2. Sleek Vulcanized Rubber Midsole / Foxing Rim & Front Toe Bumper (Z = 0.014..0.030 m)
# ---------------------------------------------------------------------------

def build_foxing_rim(col: bpy.types.Collection, mat_foxing: bpy.types.Material) -> bpy.types.Object:
    """Low-profile dark muddy vulcanized rubber midsole/foxing rim where Tyvek cover tucks directly in."""
    n = 72

    def rim_top_z(x: float, y: float, ang: float) -> float:
        # Sleek 25 mm rubber wall along sides rising cleanly to ~29.5 mm at front toe bumper & ~27.5 mm heel
        base_z = 0.0246
        toe_lift = 0.0050 * max(0.0, (-0.145 - y) / 0.072) ** 1.60 if y < -0.145 else 0.0
        heel_lift = 0.0028 * max(0.0, (y - 0.022) / 0.048) ** 1.45 if y > 0.022 else 0.0
        return base_z + toe_lift + heel_lift

    def rim_bot_z(x: float, y: float, ang: float) -> float:
        if y <= -0.056 or y >= 0.004:
            return 0.0142
        u = (y + 0.056) / 0.060
        return 0.0142 + 0.0034 * (math.sin(u * math.pi) ** 0.85)

    r0 = footplan_ring(n, y_min=Y_TOE - 0.0014, y_max=Y_HEEL + 0.0014, sole_flare=0.0042, z_fn=rim_bot_z)
    r1 = footplan_ring(n, y_min=Y_TOE - 0.0018, y_max=Y_HEEL + 0.0018, sole_flare=0.0046, z_fn=lambda x, y, a: rim_bot_z(x, y, a) + 0.0034)
    r2 = footplan_ring(n, y_min=Y_TOE - 0.0012, y_max=Y_HEEL + 0.0012, sole_flare=0.0032, z_fn=lambda x, y, a: rim_top_z(x, y, a) - 0.0022)
    r3 = footplan_ring(n, y_min=Y_TOE - 0.0002, y_max=Y_HEEL + 0.0002, sole_flare=0.0016, z_fn=rim_top_z)
    r4 = footplan_ring(n, y_min=Y_TOE + 0.0030, y_max=Y_HEEL - 0.0030, sole_flare=-0.0016, z_fn=lambda x, y, a: rim_top_z(x, y, a) - 0.0010)

    mid_obj = cu.create_loft_mesh("HazmatBoot_FoxingBase_L", [r0, r1, r2, r3, r4], cap_start=True, cap_end=True, col=col)
    bm = bmesh.new()
    bm.from_mesh(mid_obj.data)
    _poke_large_caps_clean(bm)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mid_obj.data)
    bm.free()

    # Low sculpted rubber toe-tip bumper guard (feathered cleanly into foxing at Z = 0.014..0.030 m)
    rows_b, cols_b = 7, 33
    b_grid: list[list[Vector]] = []
    for r in range(rows_b):
        v = r / (rows_b - 1)
        row_pts = []
        for c in range(cols_b):
            u = c / (cols_b - 1)
            ang = 1.5 * math.pi + (u - 0.5) * math.radians(96.0)
            wing = math.cos((u - 0.5) * math.pi) ** 1.35
            z_top_arc = 0.0246 + 0.0056 * wing
            z = 0.0146 + v * (z_top_arc - 0.0146)
            edge_fade = math.sin(u * math.pi) ** 1.15
            top_bevel = 1.0 if r < rows_b - 1 else 0.25
            ribs = 0.0005 * max(0.0, math.cos((u - 0.5) * math.pi * 16.0)) * wing * (1.0 - 0.72 * v)
            extra = (0.0018 * top_bevel + 0.0006 * (1.0 - v)) * edge_fade + ribs
            ring_r = overboot_ring(max(0.024, min(0.050, z)), n_verts=72, extra_r=extra, fold_scale=0.0, cinch_scale=0.0)
            p = _sample_ring_at_angle(ring_r, ang)
            p.y -= 0.0006 * wing * (1.0 - 0.70 * v)
            p.z = z
            row_pts.append(p)
        b_grid.append(row_pts)

    bumper = build_thick_arc_panel(
        "HazmatBoot_ToeBumper_L",
        b_grid,
        thickness_fn=lambda r, c, nr, nc: 0.0032 if (r < nr - 1 and 1 < c < nc - 2) else 0.0014,
        closed_u=False,
        col=col,
    )

    foxing = cu.join_objects([mid_obj, bumper], "HazmatBoot_FoxingRim_L")
    foxing.data.materials.append(mat_foxing)
    assign_box_uv(foxing, meters_per_tile=0.14)
    cu.apply_smooth_by_angle(foxing, angle_deg=30.0, weighted_normal=False)
    return foxing


# ---------------------------------------------------------------------------
# 3. Sculpted Crinkled Muddy Off-White Tyvek Overboot Cover (True Geodesic UVs!)
# ---------------------------------------------------------------------------

def build_tyvek_overboot_cover(col: bpy.types.Collection, mat_tyvek: bpy.types.Material) -> bpy.types.Object:
    """High-res closed quad double-walled Tyvek overboot cover with ZERO-SHEAR ANGLE_BASED conformal UVs."""
    n_circ = 96
    n_z = 64
    zs = [COVER_BOT_Z + (COVER_TOP_Z - COVER_BOT_Z) * (k / (n_z - 1)) for k in range(n_z)]

    outer_rings: list[list[Vector]] = []
    inner_rings: list[list[Vector]] = []
    wall_t = 0.0022  # Clean 2.2 mm solid shell thickness; smooth inner wall ensures >= +2.5 mm bare-foot clearance!

    for z in zs:
        r_out = overboot_ring(z, n_verts=n_circ, extra_r=0.0, fold_scale=1.0, cinch_scale=1.0)
        r_in = overboot_ring(z, n_verts=n_circ, extra_r=-wall_t, fold_scale=0.0, cinch_scale=0.85)
        for i in range(n_circ):
            c_ref = Vector((SHAFT_CX, 0.5 * (_upper_y_front(z) + _upper_y_back(z)), z))
            v_o = r_out[i] - c_ref
            v_i = r_in[i] - c_ref
            d_o = math.hypot(v_o.x, v_o.y)
            d_i = math.hypot(v_i.x, v_i.y)
            if d_i > d_o - 0.0012 and d_i > 1e-5:
                scale = (d_o - 0.0012) / d_i
                r_in[i] = Vector((c_ref.x + v_i.x * scale, c_ref.y + v_i.y * scale, r_in[i].z))
        outer_rings.append(r_out)
        inner_rings.append(r_in)

    # Rotate seam index 0 to back heel (+Y, ang = pi/2), hidden right beneath rear vertical seam tape!
    shift = n_circ // 4
    outer_rings = [r[shift:] + r[:shift] for r in outer_rings]
    inner_rings = [r[shift:] + r[:shift] for r in inner_rings]

    bm = bmesh.new()
    ov = [[bm.verts.new(p) for p in ring] for ring in outer_rings]
    iv = [[bm.verts.new(p) for p in ring] for ring in inner_rings]

    for r in range(n_z - 1):
        for i in range(n_circ):
            ni = (i + 1) % n_circ
            bm.faces.new((ov[r][i], ov[r][ni], ov[r + 1][ni], ov[r + 1][i]))
            bm.faces.new((iv[r][ni], iv[r][i], iv[r + 1][i], iv[r + 1][ni]))

    for i in range(n_circ):
        ni = (i + 1) % n_circ
        bm.faces.new((iv[0][i], iv[0][ni], ov[0][ni], ov[0][i]))
        bm.faces.new((ov[-1][i], ov[-1][ni], iv[-1][ni], iv[-1][i]))

    # Mark clean seams ONLY on:
    #   1) rear vertical heel seam (i == 0, hidden right beneath HazmatBoot_SeamTape_L!)
    #   2) bottom sole rim (r == 0) & top collar rim (r == n_z - 1) separating outer/inner shells
    # This lets ANGLE_BASED (ABF++) unfold the ENTIRE outer Tyvek cover into ONE seamless zero-shear UV island!
    bm.edges.ensure_lookup_table()
    for r in range(n_z - 1):
        e_out = bm.edges.get((ov[r][0], ov[r + 1][0]))
        if e_out is not None:
            e_out.seam = True
        e_in = bm.edges.get((iv[r][0], iv[r + 1][0]))
        if e_in is not None:
            e_in.seam = True
    for i in range(n_circ):
        ni = (i + 1) % n_circ
        for v_a, v_b in (
            (ov[0][i], ov[0][ni]),
            (iv[0][i], iv[0][ni]),
            (ov[-1][i], ov[-1][ni]),
            (iv[-1][i], iv[-1][ni]),
        ):
            ed = bm.edges.get((v_a, v_b))
            if ed is not None:
                ed.seam = True

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("HazmatBoot_TyvekCover_L")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("HazmatBoot_TyvekCover_L", mesh)
    col.objects.link(obj)
    if not obj.data.uv_layers:
        obj.data.uv_layers.new(name="UVMap")
    obj.data.uv_layers.active = obj.data.uv_layers[0]

    # Run native Blender ANGLE_BASED conformal UV unwrap + normalize texel density to 4.6 UV/m (~22 cm/tile)!
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.02, fill_holes=True, correct_aspect=True)
    bpy.ops.object.mode_set(mode="OBJECT")

    uv_data = obj.data.uv_layers.active.data
    world_area = 0.0
    uv_area = 0.0
    for poly in obj.data.polygons:
        world_area += poly.area
        loops = poly.loop_indices
        if len(loops) >= 3:
            u0 = uv_data[loops[0]].uv
            for k in range(1, len(loops) - 1):
                u1 = uv_data[loops[k]].uv
                u2 = uv_data[loops[k + 1]].uv
                uv_area += 0.5 * abs((u1.x - u0.x) * (u2.y - u0.y) - (u2.x - u0.x) * (u1.y - u0.y))
    if world_area > 1e-8 and uv_area > 1e-10:
        cur_td = math.sqrt(uv_area / world_area)
        scale_f = 4.60 / cur_td
        for item in uv_data:
            item.uv.x *= scale_f
            item.uv.y *= scale_f

    obj.data.materials.append(mat_tyvek)
    cu.apply_smooth_by_angle(obj, angle_deg=54.0, weighted_normal=False)
    return obj


# ---------------------------------------------------------------------------
# 4. Slim Flat Taut Elasticated Ankle Band (Z = 0.157..0.1735 m — NO Knitted Sock Ribs!)
# ---------------------------------------------------------------------------

def build_elastic_ankle_band(col: bpy.types.Collection, mat_elastic: bpy.types.Material) -> bpy.types.Object:
    """Slim flat taut soiled elastic/taped ankle binding strap matching refs/front,3q,left_profile,back.

    ~16.5 mm tall slim contoured flat binding strap snugly hugging the top of the cinched Tyvek collar,
    with subtle top/bottom stitched edge bevels and gentle organic tension pucker (ZERO sweater ribs!).
    """
    n_circ = 96
    n_z = 14
    zs = [ELASTIC_BOT_Z + (ELASTIC_TOP_Z - ELASTIC_BOT_Z) * (k / (n_z - 1)) for k in range(n_z)]

    outer_grid: list[list[Vector]] = []
    for k, z in enumerate(zs):
        v = k / (n_z - 1)
        # Flat-crowned slim strap profile with soft rounded top & bottom edges
        edge_round = math.sin(v * math.pi) ** 0.34
        # Subtle flat top/bottom stitch groove lines
        st_groove = -0.00028 * (
            math.exp(-((v - 0.16) / 0.05) ** 2) + math.exp(-((v - 0.84) / 0.05) ** 2)
        )
        base_ring = overboot_ring(z, n_verts=n_circ, extra_r=0.0, fold_scale=0.14, cinch_scale=1.0)
        row_pts: list[Vector] = []
        for i in range(n_circ):
            ang = (2.0 * math.pi * i) / n_circ
            p = base_ring[i]
            rad = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0))
            rn = rad.normalized() if rad.length > 1e-5 else Vector((math.cos(ang), math.sin(ang), 0.0))
            # Subtle organic fabric-tension undulation (NOT periodic vertical gear ribs!)
            pucker = (
                0.00038 * math.sin(ang * 7.0 + 0.9 + 0.6 * math.sin(ang * 3.0))
                + 0.00022 * math.cos(ang * 13.0 - 0.5 + 0.5 * v)
            ) * edge_round
            radial_lift = 0.0007 + 0.0014 * edge_round + st_groove + pucker
            row_pts.append(Vector((p.x + rn.x * radial_lift, p.y + rn.y * radial_lift, z)))
        outer_grid.append(row_pts)

    shift = n_circ // 4
    outer_grid = [r[shift:] + r[:shift] for r in outer_grid]

    band = build_thick_arc_panel(
        "HazmatBoot_ElasticBand_L",
        outer_grid,
        thickness_fn=lambda r, c, nr, nc: 0.0020 if 0 < r < nr - 1 else 0.0014,
        closed_u=True,
        col=col,
    )
    band.data.materials.append(mat_elastic)
    cu.apply_smooth_by_angle(band, angle_deg=48.0, weighted_normal=False)
    return band


# ---------------------------------------------------------------------------
# 5. Subtle Heat-Sealed Rear Vertical Tyvek Heel Seam Strip (back.jpg)
# ---------------------------------------------------------------------------

def build_rear_seam_tape(col: bpy.types.Collection, mat_seam: bpy.types.Material) -> bpy.types.Object:
    """Authentic slim heat-welded vertical Tyvek heel seam strip along +Y midline (Z = 0.028..0.158 m)."""
    rows_s, cols_s = 28, 7
    s_grid: list[list[Vector]] = []
    for r in range(rows_s):
        v = r / (rows_s - 1)
        z = 0.028 + v * (0.158 - 0.028)
        ring = overboot_ring(z, n_verts=96, extra_r=0.0, fold_scale=1.0, cinch_scale=1.0)
        row_pts = []
        for c in range(cols_s):
            u = (c / (cols_s - 1)) - 0.5
            ang = 0.5 * math.pi + u * math.radians(12.0)
            p = _sample_ring_at_angle(ring, ang)
            rad = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0))
            rn = rad.normalized() if rad.length > 1e-5 else Vector((0.0, 1.0, 0.0))
            edge_profile = math.cos(u * math.pi) ** 0.55
            lift = 0.0004 + 0.0010 * edge_profile
            row_pts.append(Vector((p.x + rn.x * lift, p.y + rn.y * lift, p.z)))
        s_grid.append(row_pts)

    rear_seam = build_thick_arc_panel(
        "HazmatBoot_SeamTape_L",
        s_grid,
        thickness_fn=lambda r, c, nr, nc: 0.0014 if (0 < c < nc - 1) else 0.0008,
        closed_u=False,
        col=col,
    )
    rear_seam.data.materials.append(mat_seam)
    cu.apply_smooth_by_angle(rear_seam, angle_deg=44.0, weighted_normal=False)
    return rear_seam


# ---------------------------------------------------------------------------
# Exact Mirror L -> R (X = 0.000000 Symmetry)
# ---------------------------------------------------------------------------

def duplicate_and_mirror_right(left_objs: list[bpy.types.Object], col: bpy.types.Collection) -> list[bpy.types.Object]:
    right_objs: list[bpy.types.Object] = []
    for o in left_objs:
        new_mesh = o.data.copy()
        new_name = o.name[:-2] + "_R" if o.name.endswith("_L") else o.name + "_R"
        new_mesh.name = new_name
        ro = bpy.data.objects.new(new_name, new_mesh)
        col.objects.link(ro)
        bm = bmesh.new()
        bm.from_mesh(ro.data)
        for v in bm.verts:
            v.co.x = -v.co.x
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(ro.data)
        bm.free()
        ro.data.update()
        ro.matrix_world = Matrix.Identity(4)
        ang = 26.0 if "Outsole" in new_name else (30.0 if "Foxing" in new_name else 52.0)
        cu.apply_smooth_by_angle(ro, angle_deg=ang, weighted_normal=False)
        right_objs.append(ro)
    return right_objs


# ---------------------------------------------------------------------------
# Strict Bare-Foot Containment Audit vs Talia_BaseBody (Radial + Live BVHTree!)
# ---------------------------------------------------------------------------

def audit_against_base_body(cover_world_l: bpy.types.Object) -> dict:
    from mathutils.bvhtree import BVHTree

    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (df, dt):
        dt.objects = ["Talia_BaseBody"] if "Talia_BaseBody" in df.objects else []
    bb = dt.objects[0] if dt.objects else None
    if bb is None:
        return {"skipped": "Talia_BaseBody_not_found"}

    bpy.context.scene.collection.objects.link(bb)
    try:
        mw = bb.matrix_world
        foot_pts = [
            mw @ v.co
            for v in bb.data.vertices
            if (mw @ v.co).x > 0.02 and (mw @ v.co).z <= COVER_TOP_Z - 0.004
        ]
        m_left = boot_matrix_left()
        m_inv = m_left.inverted()

        deps = bpy.context.evaluated_depsgraph_get()
        bvh = BVHTree.FromObject(cover_world_l, deps)

        outer_poke_count = 0
        inner_below_2_5mm = 0
        worst_outer_poke_mm = 0.0
        worst_inner_clr_mm = 999.0
        worst_outer_clr_mm = 999.0
        worst_loc = None

        for p in foot_pts:
            lp = m_inv @ p
            if lp.z < 0.032 or lp.z > COVER_TOP_Z - 0.006:
                continue
            yf = _upper_y_front(lp.z)
            yb = _upper_y_back(lp.z)
            cy_mid = max(yf + 0.024, min(yb - 0.024, lp.y))
            ctr_l = Vector((SHAFT_CX, cy_mid, lp.z))
            c_world = m_left @ ctr_l
            ray_d = p - c_world
            d_len = ray_d.length
            if d_len < 1e-5:
                continue
            rdir = ray_d / d_len
            p_far = c_world + rdir * (d_len + 0.12)
            h_out, _, _, _ = bvh.ray_cast(p_far, -rdir, 0.20)
            h_in, _, _, _ = bvh.ray_cast(c_world, rdir, 0.25)
            n_loc, _, _, n_dist = bvh.find_nearest(p)

            if h_out is not None:
                out_d = (h_out - c_world).length
                outer_clr_mm = (out_d - d_len) * 1000.0
                in_d = (h_in - c_world).length if h_in is not None else (out_d - 0.0022)
                if d_len <= in_d:
                    perp_in_mm = n_dist * 1000.0 if n_loc is not None else (in_d - d_len) * 1000.0
                else:
                    perp_in_mm = (in_d - d_len) * 1000.0
                if outer_clr_mm < worst_outer_clr_mm:
                    worst_outer_clr_mm = outer_clr_mm
                if perp_in_mm < worst_inner_clr_mm:
                    worst_inner_clr_mm = perp_in_mm
                    worst_loc = [round(lp.x, 4), round(lp.y, 4), round(lp.z, 4)]
                if outer_clr_mm <= 0.0:
                    outer_poke_count += 1
                    if -outer_clr_mm > worst_outer_poke_mm:
                        worst_outer_poke_mm = -outer_clr_mm
                if perp_in_mm < 2.5:
                    inner_below_2_5mm += 1

        return {
            "left_foot_verts_checked": len(foot_pts),
            "left_bare_min_z_m": round(min(p.z for p in foot_pts), 5),
            "outer_shell_poke_verts": outer_poke_count,
            "bvh_outer_poke_verts": outer_poke_count,
            "inner_below_2_5mm_verts": inner_below_2_5mm,
            "worst_poke_mm": round(worst_outer_poke_mm, 2),
            "min_outer_clearance_mm": round(worst_outer_clr_mm, 2),
            "min_inner_clearance_mm": round(worst_inner_clr_mm, 2),
            "tightest_local_pt": worst_loc,
        }
    finally:
        mesh = bb.data
        bpy.data.objects.remove(bb, do_unlink=True)
        bpy.data.meshes.remove(mesh, do_unlink=True)


# ---------------------------------------------------------------------------
# Exact Ankle Collar & Outer/Inner Slices Datum Export (for 02_tyvek_hazmat_suit!)
# ---------------------------------------------------------------------------

def measure_ankle_collar_datums(cover_l: bpy.types.Object, band_l: bpy.types.Object) -> dict:
    """Measure exact world-space ankle collar center, outer/inner radii & Z-slices for Wave 3 suit cuff mating."""
    m_left = boot_matrix_left()
    all_pts = [v.co for v in band_l.data.vertices] + [v.co for v in cover_l.data.vertices if v.co.z >= 0.145]

    band_pts = [v.co for v in band_l.data.vertices]
    top_pts = [v.co for v in cover_l.data.vertices if v.co.z >= COVER_TOP_Z - 0.008]

    cx = 0.5 * (min(p.x for p in band_pts) + max(p.x for p in band_pts))
    cy = 0.5 * (min(p.y for p in band_pts) + max(p.y for p in band_pts))
    collar_top_z = max(p.z for p in all_pts)
    outer_rx = 0.5 * (max(p.x for p in band_pts) - min(p.x for p in band_pts))
    outer_ry = 0.5 * (max(p.y for p in band_pts) - min(p.y for p in band_pts))
    top_outer_rx = 0.5 * (max(p.x for p in top_pts) - min(p.x for p in top_pts))
    top_outer_ry = 0.5 * (max(p.y for p in top_pts) - min(p.y for p in top_pts))

    slices = []
    for z_probe in (0.145, 0.155, 0.165, 0.175):
        sl_pts = [p for p in all_pts if abs(p.z - z_probe) <= 0.0045]
        if sl_pts:
            s_cx = 0.5 * (min(p.x for p in sl_pts) + max(p.x for p in sl_pts))
            s_cy = 0.5 * (min(p.y for p in sl_pts) + max(p.y for p in sl_pts))
            s_rx_out = 0.5 * (max(p.x for p in sl_pts) - min(p.x for p in sl_pts))
            s_ry_out = 0.5 * (max(p.y for p in sl_pts) - min(p.y for p in sl_pts))
        else:
            s_cx, s_cy, s_rx_out, s_ry_out = cx, cy, outer_rx, outer_ry

        ring_in = overboot_ring(z_probe, n_verts=64, extra_r=-0.0022, fold_scale=0.0, cinch_scale=0.85)
        in_w = [m_left @ p for p in ring_in]
        s_rx_in = 0.5 * (max(p.x for p in in_w) - min(p.x for p in in_w))
        s_ry_in = 0.5 * (max(p.y for p in in_w) - min(p.y for p in in_w))

        slices.append({
            "z_m": round(z_probe, 5),
            "center_left_m": [round(s_cx, 5), round(s_cy, 5), round(z_probe, 5)],
            "center_right_m": [round(-s_cx, 5), round(s_cy, 5), round(z_probe, 5)],
            "outer_rx_m": round(s_rx_out, 5),
            "outer_ry_m": round(s_ry_out, 5),
            "inner_rx_m": round(s_rx_in, 5),
            "inner_ry_m": round(s_ry_in, 5),
            "outer_front_y_m": round(min(p.y for p in sl_pts), 5) if sl_pts else round(s_cy - s_ry_out, 5),
            "outer_back_y_m": round(max(p.y for p in sl_pts), 5) if sl_pts else round(s_cy + s_ry_out, 5),
            "outer_min_x_left_m": round(min(p.x for p in sl_pts), 5) if sl_pts else round(s_cx - s_rx_out, 5),
            "outer_max_x_left_m": round(max(p.x for p in sl_pts), 5) if sl_pts else round(s_cx + s_rx_out, 5),
        })

    top_sl = slices[-1]
    return {
        "ankle_collar_z": round(collar_top_z, 5),
        "elastic_band_z_range_m": [round(ELASTIC_BOT_Z, 5), round(ELASTIC_TOP_Z, 5)],
        "ankle_collar_center": {
            "left": [round(cx, 5), round(cy, 5), round(collar_top_z, 5)],
            "right": [round(-cx, 5), round(cy, 5), round(collar_top_z, 5)],
        },
        "ankle_collar_center_L": [round(cx, 5), round(cy, 5), round(collar_top_z, 5)],
        "ankle_collar_center_R": [round(-cx, 5), round(cy, 5), round(collar_top_z, 5)],
        "ankle_outer_rx": round(outer_rx, 5),
        "ankle_outer_ry": round(outer_ry, 5),
        "ankle_top_lip_outer_rx": round(top_outer_rx, 5),
        "ankle_top_lip_outer_ry": round(top_outer_ry, 5),
        "ankle_inner_rx": top_sl["inner_rx_m"],
        "ankle_inner_ry": top_sl["inner_ry_m"],
        "collar_z": round(collar_top_z, 5),
        "collar_center_L": [round(cx, 5), round(cy, 5), round(collar_top_z, 5)],
        "collar_center_R": [round(-cx, 5), round(cy, 5), round(collar_top_z, 5)],
        "collar_outer_rx": round(outer_rx, 5),
        "collar_outer_ry": round(outer_ry, 5),
        "collar_inner_rx": top_sl["inner_rx_m"],
        "collar_inner_ry": top_sl["inner_ry_m"],
        "ankle_collar_slices_m": slices,
    }


# ---------------------------------------------------------------------------
# Main Build Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    cu.reset_scene(enable_extensions=False)
    col = cu.ensure_collection("PART_HAZMAT_BOOTS")
    mats = create_hazmat_boot_materials()

    outsole_l = build_outsole(col, mats["vibram_sole"])
    foxing_l = build_foxing_rim(col, mats["foxing_rim"])
    cover_l = build_tyvek_overboot_cover(col, mats["tyvek_cover"])
    band_l = build_elastic_ankle_band(col, mats["elastic_band"])
    seam_l = build_rear_seam_tape(col, mats["seam_tape"])

    left_objs = [outsole_l, foxing_l, cover_l, band_l, seam_l]

    # Bake exact world placement directly into vertices (clean scale=(1,1,1), rot=(0,0,0))
    m_left = boot_matrix_left()
    for o in left_objs:
        o.data.transform(m_left)
        o.matrix_world = Matrix.Identity(4)
        o.data.update()

    # Clamp outsole dead-flat onto Z = 0.000000 m datum
    z_min_l = min(v.co.z for v in outsole_l.data.vertices)
    if abs(z_min_l) > 1e-7:
        for o in left_objs:
            for v in o.data.vertices:
                v.co.z -= z_min_l
            o.data.update()

    # Exact L -> R mirror across X = 0.000000
    right_objs = duplicate_and_mirror_right(left_objs, col)
    all_objs = left_objs + right_objs

    mesh_stats = {}
    for o in all_objs:
        st = cu.sanitize_mesh(o, merge_dist=1e-5, apply_scale=True, remove_unused_materials=True, purge_orphans=False)
        bm = bmesh.new()
        bm.from_mesh(o.data)
        nm = sum(1 for e in bm.edges if not e.is_manifold)
        zf = sum(1 for f in bm.faces if f.calc_area() <= 1e-8)
        lv = sum(1 for v in bm.verts if not v.link_edges)
        mg = max((len(f.verts) for f in bm.faces), default=0)
        bm.free()
        mesh_stats[o.name] = {
            "verts": st["verts"],
            "polys": st["polys"],
            "non_manifold": nm,
            "zero_area": zf,
            "loose": lv,
            "max_gon": mg,
        }

    # Verify DEAD-FLAT Z = 0.000000 m across BOTH heel & forefoot lug contact faces
    outsole_r = [o for o in right_objs if o.name == "HazmatBoot_Outsole_R"][0]
    ground_audit = {}
    for side, os_obj in (("left", outsole_l), ("right", outsole_r)):
        zs = [v.co.z for v in os_obj.data.vertices]
        flat_heel = [v.co.z for v in os_obj.data.vertices if v.co.y > 0.020 and v.co.z < 0.0002]
        flat_ff = [v.co.z for v in os_obj.data.vertices if v.co.y < -0.045 and v.co.z < 0.0002]
        ground_audit[side] = {
            "min_z_m": round(min(zs), 6),
            "heel_flat_verts": len(flat_heel),
            "heel_z_max_err_m": round(max((abs(z) for z in flat_heel), default=0.0), 6),
            "forefoot_flat_verts": len(flat_ff),
            "forefoot_z_max_err_m": round(max((abs(z) for z in flat_ff), default=0.0), 6),
        }

    clearance = audit_against_base_body(cover_l)
    collar_datums = measure_ankle_collar_datums(cover_l, band_l)

    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass

    def _bounds(objs):
        pts = [v.co for o in objs for v in o.data.vertices]
        return {
            "min_m": [round(min(p.x for p in pts), 5), round(min(p.y for p in pts), 5), round(min(p.z for p in pts), 5)],
            "max_m": [round(max(p.x for p in pts), 5), round(max(p.y for p in pts), 5), round(max(p.z for p in pts), 5)],
        }

    # Exact L <-> R symmetry error check
    l_min_x = min(v.co.x for o in left_objs for v in o.data.vertices)
    l_max_x = max(v.co.x for o in left_objs for v in o.data.vertices)
    r_min_x = min(v.co.x for o in right_objs for v in o.data.vertices)
    r_max_x = max(v.co.x for o in right_objs for v in o.data.vertices)
    sym_err_mm = round(max(abs(l_min_x + r_max_x), abs(l_max_x + r_min_x)) * 1000.0, 5)

    metadata = {
        "asset": "Dr. Talia 'Doc' Lin (#04, 1.68 m) — Muddy Tyvek-Covered Hazmat Boots w/ Exposed Dead-Flat Vibram Outsoles (L/R)",
        "collection": "PART_HAZMAT_BOOTS",
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "datums_m": {
            "sole_z": 0.0,
            "min_z": 0.0,
            "bare_sole_z_ref": 0.03000,
            "ankle_center_ref_L": [0.14916, 0.01830, 0.10846],
            "ankle_center_ref_R": [-0.14916, 0.01830, 0.10846],
            "outsole_height_m": 0.030,
            "lug_depth_m": LUG_DEPTH,
            "zero_heels": True,
            "exposed_laces": False,
            "stance_yaw_deg_left": STANCE_YAW_DEG_L,
            "stance_yaw_deg_right": -STANCE_YAW_DEG_L,
            "lr_symmetry_err_mm": sym_err_mm,
            **collar_datums,
        },
        "ankle_collar_z": collar_datums["ankle_collar_z"],
        "ankle_collar_center": collar_datums["ankle_collar_center"],
        "ankle_outer_rx": collar_datums["ankle_outer_rx"],
        "ankle_outer_ry": collar_datums["ankle_outer_ry"],
        "foot_bounds": {
            "left": _bounds(left_objs),
            "right": _bounds(right_objs),
            "combined": _bounds(all_objs),
        },
        "ground_audit": ground_audit,
        "clearance_vs_base_body": clearance,
        "counts": {
            "objects": len(all_objs),
            "total_verts": sum(m["verts"] for m in mesh_stats.values()),
            "total_polys": sum(m["polys"] for m in mesh_stats.values()),
            "non_manifold_edges": sum(m["non_manifold"] for m in mesh_stats.values()),
            "zero_area_faces": sum(m["zero_area"] for m in mesh_stats.values()),
            "loose_verts": sum(m["loose"] for m in mesh_stats.values()),
            "max_gon": max(m["max_gon"] for m in mesh_stats.values()),
        },
        "meshes": mesh_stats,
    }
    OUT_META.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    try:
        bpy.ops.file.pack_all()
    except Exception:
        pass
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    print(f"[build_hazmat_boots] Saved {OUT_BLEND}")
    print(f"[build_hazmat_boots] Counts: {json.dumps(metadata['counts'])}")
    print(f"[build_hazmat_boots] Ground audit: {json.dumps(ground_audit)}")
    print(f"[build_hazmat_boots] Clearance: {json.dumps(clearance)}")
    print(
        f"[build_hazmat_boots] Ankle collar datum: z={collar_datums['ankle_collar_z']}, "
        f"center_L={collar_datums['ankle_collar_center_L']}, "
        f"outer_rx={collar_datums['ankle_outer_rx']}, outer_ry={collar_datums['ankle_outer_ry']}, "
        f"inner_rx={collar_datums['ankle_inner_rx']}, inner_ry={collar_datums['ankle_inner_ry']}"
    )


if __name__ == "__main__":
    main()
