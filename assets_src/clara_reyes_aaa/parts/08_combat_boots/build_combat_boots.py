#!/usr/bin/env python3
"""Build AAA Dr. Clara 'Catalyst' Reyes 8-Inch Flat Earthy Brown Suede Combat Boots (L & R).

Isolated Blender 5.3.1 generator owning collection PART_COMBAT_BOOTS ONLY.
Outputs:
  - combat_boots.blend (packed procedural PBR textures, isolated collection)
  - metadata.json (exact sole_z=0.0, collar_z, collar_center_L, collar_inner_rx/ry,
    foot bounds, stance yaw, ground audit & BVH bare-foot containment audit)

Calibrated strictly to Clara 00_base_body/base_body.blend (#102, Row 06):
  - bare_sole_z = 0.030 m, ankle_z = 0.10862 m, X = 0.000000 m mirrored L -> R
  - ANKLE_WORLD_L = (0.14923, 0.01841, 0.0), natural toe yaw = +4.000 deg
  - DEAD-FLAT Z = 0.000000 m outsole heel & forefoot contact faces (ZERO heels, ZERO wedges!)
  - Sleek lowered female tactical vamp, MTP forefoot walking creases, ankle flex folds,
    cinched Achilles S-curve hourglass shaft, flattened integrated padded collar top (Z=0.218 m)
  - 8 pairs dark matte gunmetal hardware (5 eyelets + 3 upper speed-hooks),
    3D braided brown-taupe criss-cross laces + double-loop bow + hanging aglets below collar rim
  - Earthy brown/taupe weathered suede (#5D5042) & dusty muddy-brown Vibram lugs, sheen=0.0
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
OUT_BLEND = PART_DIR / "combat_boots.blend"
OUT_META = PART_DIR / "metadata.json"

sys.path.insert(0, str(SCRIPTS_DIR))
import common_utils as cu  # noqa: E402


# ---------------------------------------------------------------------------
# Boot Dimensional Constants (Local Boot Frame, meters)
# Origin = directly beneath Clara mixamorig:LeftFoot.head_local XY at Z = 0.
# Local +X = lateral outward, -X = medial inward, -Y = forward (toe), +Y = back (heel).
# ---------------------------------------------------------------------------

ANKLE_WORLD_L = Vector((0.14923, 0.01841, 0.0))
STANCE_YAW_DEG_L = 4.000  # Exact LeftFoot -> LeftToeBase natural yaw in 00_base_body

Y_HEEL = 0.064
Y_TOE = -0.210
LUG_DEPTH = 0.0095
OUTSOLE_BASE_Z = 0.0095
ARCH_PEAK_Z = 0.0155  # Subtle tread notch between flat heel & flat forefoot (ZERO heel lift!)
COLLAR_TOP_Z = 0.218  # Flattened integrated padded collar top (target 0.215-0.222 m)
SHAFT_CX = 0.007      # Matches Clara bare ankle/calf center (+0.006..+0.007)
SHAFT_CY = 0.008      # Matches Clara bare ankle/calf center (+0.005..+0.012)


def boot_matrix_left() -> Matrix:
    return Matrix.Translation(ANKLE_WORLD_L) @ Matrix.Rotation(math.radians(STANCE_YAW_DEG_L), 4, "Z")


# ---------------------------------------------------------------------------
# Spline & Smooth Female Combat-Last Footplan Math (Zero Cusps!)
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


def _catmull_vec(p0: Vector, p1: Vector, p2: Vector, p3: Vector, t: float) -> Vector:
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def sample_spline(ctrl: Sequence[Vector], total_samples: int) -> list[Vector]:
    pts = [Vector(p) for p in ctrl]
    n = len(pts)
    if n < 2:
        return pts
    out = []
    for i in range(total_samples):
        u = (i / (total_samples - 1)) * (n - 1)
        idx = min(n - 2, int(math.floor(u)))
        t = u - idx
        p0 = pts[max(0, idx - 1)]
        p1 = pts[idx]
        p2 = pts[idx + 1]
        p3 = pts[min(n - 1, idx + 2)]
        out.append(_catmull_vec(p0, p1, p2, p3, t))
    return out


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


# Positive full half-width envelopes calibrated to Clara_BaseBody Left foot (+6-9 mm leather clearance):
#   ball Y=-0.115: bare [-0.0376, +0.0565] -> boot [-0.0445, +0.0645]
#   ball Y=-0.095: bare [-0.0334, +0.0571] -> boot [-0.0425, +0.0635]
#   toe  Y=-0.175: bare [-0.0341, +0.0380] -> boot [-0.0455, +0.0540]
#   heel Y=+0.045: bare [+0.0018, +0.0263] -> boot [-0.0325, +0.0420]
_LAT_MULT_PTS = [
    (-0.210, 0.0480),
    (-0.180, 0.0555),
    (-0.145, 0.0620),
    (-0.110, 0.0648),
    (-0.075, 0.0625),
    (-0.035, 0.0568),
    (0.005, 0.0548),
    (0.040, 0.0508),
    (0.064, 0.0462),
]

_MED_MULT_PTS = [
    (-0.210, 0.0455),
    (-0.180, 0.0488),
    (-0.145, 0.0472),
    (-0.110, 0.0462),
    (-0.075, 0.0425),
    (-0.035, 0.0365),
    (0.005, 0.0358),
    (0.040, 0.0350),
    (0.064, 0.0338),
]


def _superellipse_unit(ang: float, p_front: float = 2.45, p_back: float = 2.15) -> tuple[float, float]:
    """Smooth C-infinity rounded unit contour (sleek feminine almond toe, rounded heel, zero cusps)."""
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
    ux, uy = _superellipse_unit(ang, p_front=2.45, p_back=2.15)
    cy = 0.5 * (y_min + y_max)
    ry = 0.5 * (y_max - y_min)
    y = cy + uy * ry
    lat_w = _eval_profile(_LAT_MULT_PTS, y)
    med_w = _eval_profile(_MED_MULT_PTS, y)
    if sole_flare > 0.0:
        arch_dip = 1.0 - 0.36 * math.exp(-((y + 0.025) / 0.034) ** 2)
        lat_w += sole_flare * arch_dip
        med_w += sole_flare * arch_dip * 0.92
    lat_w += extra_r
    med_w += extra_r
    cx = 0.5 * (lat_w - med_w) * (1.0 - 0.32 * (uy * uy))
    hw = 0.5 * (lat_w + med_w)
    x = cx + ux * hw
    if extra_r > 0.0:
        y += uy * extra_r * 0.32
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
    y_min: float = Y_TOE - 0.003,
    y_max: float = Y_HEEL + 0.003,
    sole_flare: float = 0.0042,
) -> tuple[float, float]:
    cy = 0.5 * (y_min + y_max)
    ry = 0.5 * (y_max - y_min)
    yc = max(y_min + 0.001, min(y_max - 0.001, y))
    uy = (yc - cy) / ry
    w_front = 0.5 * (1.0 - math.tanh(uy * 4.0))
    p = 2.15 * (1.0 - w_front) + 2.45 * w_front
    ux_max = max(0.0, 1.0 - min(0.9999, abs(uy) ** p)) ** (1.0 / p)
    lat_w = _eval_profile(_LAT_MULT_PTS, yc)
    med_w = _eval_profile(_MED_MULT_PTS, yc)
    if sole_flare > 0.0:
        arch_dip = 1.0 - 0.36 * math.exp(-((yc + 0.025) / 0.034) ** 2)
        lat_w += sole_flare * arch_dip
        med_w += sole_flare * arch_dip * 0.92
    cx = 0.5 * (lat_w - med_w) * (1.0 - 0.32 * (uy * uy))
    hw = 0.5 * (lat_w + med_w)
    return cx - ux_max * hw, cx + ux_max * hw


def _clamp_poly_inside_outsole(poly_xy: Sequence[tuple[float, float]], margin_m: float = 0.0024) -> list[tuple[float, float]]:
    y_lo = Y_TOE - 0.003 + margin_m
    y_hi = Y_HEEL + 0.003 - margin_m
    out = []
    for x, y in poly_xy:
        yc = max(y_lo, min(y_hi, y))
        xmin, xmax = _footplan_x_bounds_at_y(yc)
        xc = max(xmin + margin_m, min(xmax - margin_m, x))
        out.append((xc, yc))
    return out


# ---------------------------------------------------------------------------
# Unified Boot Cross-Section Parametric Field — Sleek Lowered Tactical Vamp
# Clears every Clara bare foot/ankle vertex:
#   Z=0.052: y=[-0.1875, +0.0422]  Z=0.062: y=[-0.1877, +0.0427]
#   Z=0.072: y=[-0.1860, +0.0427]  Z=0.082: y=[-0.1142, +0.0410]
#   Z=0.092: y=[-0.0978, +0.0402]  Z=0.102: y=[-0.0732, +0.0384]
#   Z=0.115: y=[-0.0506, +0.0386]  Z=0.130: y=[-0.0358, +0.0386]
#   Z=0.160: y=[-0.0285, +0.0394]  Z=0.190: y=[-0.0254, +0.0443]
#   Z=0.215: y=[-0.0269, +0.0513]  x=[-0.0258, +0.0392]
# ---------------------------------------------------------------------------

def _upper_y_front(z: float) -> float:
    # Sleek lowered rounded toe dome sloping gracefully into concave instep (refs/left_profile.jpg!)
    pts = [
        (0.026, -0.2055),
        (0.038, -0.2085),
        (0.049, -0.2065),
        (0.059, -0.2025),
        (0.068, -0.1975),
        (0.076, -0.1840),
        (0.084, -0.1460),
        (0.094, -0.1120),
        (0.107, -0.0840),
        (0.122, -0.0600),
        (0.138, -0.0468),
        (0.158, -0.0398),
        (0.180, -0.0365),
        (0.202, -0.0350),
        (0.220, -0.0345),
    ]
    return _eval_profile(pts, z)


def _upper_y_back(z: float) -> float:
    # Pronounced cinched Achilles S-curve hourglass shaft (refs/left_profile.jpg & back.jpg!)
    pts = [
        (0.026, 0.0605),
        (0.048, 0.0622),
        (0.074, 0.0590),
        (0.100, 0.0518),
        (0.128, 0.0462),
        (0.158, 0.0482),
        (0.188, 0.0548),
        (0.220, 0.0608),
    ]
    return _eval_profile(pts, z)


def _flex_crease_offset(x: float, y: float, z: float, ca: float, sa: float) -> float:
    """Authentic MTP forefoot walking creases, ankle flex folds & subtle Achilles compression."""
    r_rip = 0.0
    front_w = max(0.0, -sa) ** 0.68

    # 1. Prominent MTP forefoot walking creases (diagonal ~14 deg along natural toe-hinge axis!)
    if -0.175 < y < -0.068 and z > 0.040 and sa < 0.28:
        y_tilted = y - 0.22 * (x - 0.008)
        z_fade = max(0.0, min(1.0, (z - 0.041) / 0.013))
        d1 = (y_tilted + 0.146) / 0.0066
        d2 = (y_tilted + 0.119) / 0.0072
        d3 = (y_tilted + 0.093) / 0.0068
        c1 = -0.0052 * math.exp(-d1 * d1) + 0.0028 * math.exp(-((d1 - 1.24) ** 2)) + 0.0020 * math.exp(-((d1 + 1.24) ** 2))
        c2 = -0.0056 * math.exp(-d2 * d2) + 0.0030 * math.exp(-((d2 - 1.22) ** 2)) + 0.0021 * math.exp(-((d2 + 1.22) ** 2))
        c3 = -0.0040 * math.exp(-d3 * d3) + 0.0021 * math.exp(-((d3 - 1.24) ** 2))
        wrap_w = max(0.0, -sa) ** 0.44
        r_rip += (c1 + c2 + c3) * z_fade * wrap_w

    # 2. Lower ankle accordion flex folds (fade to 0 cleanly by Z=0.184 to preserve collar rim!)
    if 0.094 < z < 0.184:
        env = math.sin(max(0.0, min(1.0, (z - 0.094) / 0.090)) * math.pi)
        z_arc = z + 0.011 * (abs(ca) ** 1.15)
        f1 = math.exp(-((z_arc - 0.116) / 0.0056) ** 2)
        f2 = math.exp(-((z_arc - 0.136) / 0.0058) ** 2)
        f3 = math.exp(-((z_arc - 0.156) / 0.0056) ** 2)
        r1 = math.exp(-((z_arc - 0.126) / 0.0050) ** 2)
        r2 = math.exp(-((z_arc - 0.146) / 0.0050) ** 2)
        fold = (-0.0048 * (f1 + 0.96 * f2 + 0.72 * f3) + 0.0029 * (r1 + 0.90 * r2))
        r_rip += fold * env * (0.40 + 0.60 * front_w)

    # 3. Broad subtle quarter tension ripples above heel counter
    if 0.092 < z < 0.170 and abs(ca) > 0.38:
        side_w = ((abs(ca) - 0.38) / 0.62) ** 1.25
        diag = (z - 0.120) + 0.25 * (y - 0.006)
        q_env = math.exp(-((z - 0.130) / 0.028) ** 2) * math.exp(-((y - 0.004) / 0.056) ** 2)
        r_rip += (-0.0020 * math.sin(diag * 145.0)) * side_w * q_env

    # 4. Rear Achilles compression ripples just above heel counter
    if 0.104 < z < 0.158 and sa > 0.25:
        ach_env = math.exp(-((z - 0.130) / 0.019) ** 2)
        r_rip += (-0.0022 * math.sin((z - 0.106) * 205.0)) * (sa ** 1.20) * ach_env

    return r_rip


def upper_outer_ring(z: float, n_verts: int = 64, extra_r: float = 0.0, crease_scale: float = 1.0) -> list[Vector]:
    """Generate smooth cross-section enclosing 100% of Clara bare foot + sleek almond toe + flex creases."""
    t_shaft = max(0.0, min(1.0, (z - 0.072) / 0.064))
    s = t_shaft * t_shaft * (3.0 - 2.0 * t_shaft)

    yf = _upper_y_front(z)
    yb = _upper_y_back(z)
    cy = 0.5 * (yf + yb)
    ry = 0.5 * (yb - yf)

    # Cinched feminine Achilles shaft flaring cleanly to cuff (bare Z=0.215 x=[-0.0258, +0.0392])
    u_calf = max(0.0, (z - 0.145) / 0.073)
    rx_shaft = 0.0358 + 0.0068 * (u_calf ** 1.15)
    rx_shaft += 0.0040 * math.exp(-((z - 0.108) / 0.020) ** 2)  # Subtle malleolus ankle room

    pts: list[Vector] = []
    for i in range(n_verts):
        ang = (2.0 * math.pi * i) / n_verts
        ca, sa = math.cos(ang), math.sin(ang)
        # Sleek asymmetrical anatomical female last: rounded lateral pinky (2.22), roomier big toe (2.56)
        med_blend = 0.5 * (1.0 - math.tanh(ca * 3.0))
        p_foot = 2.22 * (1.0 - med_blend) + 2.56 * med_blend
        p_front = p_foot * (1.0 - s) + 2.04 * s
        p_back = 2.12 * (1.0 - s) + 2.02 * s
        ux, uy = _superellipse_unit(ang, p_front=p_front, p_back=p_back)

        y = cy + uy * ry
        y_cl = max(Y_TOE + 0.002, min(Y_HEEL - 0.002, y))
        lat_w = _eval_profile(_LAT_MULT_PTS, y_cl)
        med_w = _eval_profile(_MED_MULT_PTS, y_cl)
        # Graceful rounded dome taper across upper toe box (zero cliff sidewall!)
        if 0.042 < z < 0.098 and sa < 0.0:
            zt = (z - 0.042) / 0.056
            zr = zt ** 0.85
            lat_bias = 1.0 + 0.55 * max(0.0, ca)
            lat_w *= max(0.80, 1.0 - 0.088 * zr * ((-sa) ** 0.85) * lat_bias)
            med_w *= max(0.94, 1.0 - 0.014 * zr * ((-sa) ** 0.90))
        cx_f = 0.5 * (lat_w - med_w) * (1.0 - 0.32 * (uy * uy))
        rx_f = 0.5 * (lat_w + med_w)

        cx = cx_f * (1.0 - s) + SHAFT_CX * s
        rx = rx_f * (1.0 - s) + rx_shaft * s

        x_base = cx + ux * rx
        r_rip = _flex_crease_offset(x_base, y, z, ca, sa) * crease_scale if z < 0.186 else 0.0

        # Smooth convex Z-crown across vamp/toe roof for sleek organic silhouette
        z_crown = 0.0
        if 0.048 < z < 0.104 and sa < -0.15:
            z_env = math.sin(max(0.0, min(1.0, (z - 0.048) / 0.056)) * math.pi)
            front_env = ((-sa - 0.15) / 0.85) ** 1.22
            x_center_shift = x_base - 0.006
            arch_x = max(0.0, 1.0 - (x_center_shift / 0.048) ** 2)
            z_crown = 0.0056 * z_env * front_env * arch_x

        dx = ca / max(1e-4, rx)
        dy = sa / max(1e-4, ry)
        dn = math.hypot(dx, dy)
        nx, ny = (dx / dn, dy / dn) if dn > 1e-6 else (ca, sa)
        pts.append(Vector((x_base + nx * (extra_r + r_rip), y + ny * (extra_r + r_rip), z + z_crown)))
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
# PBR Material Builders (Earthy Brown-Taupe Suede #5D5042, sheen = 0.0!)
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


def build_textured_boot_material(
    name: str,
    prefix: str,
    uv_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    normal_strength: float = 1.0,
    dust_rgb: tuple[float, float, float] = (0.145, 0.120, 0.090),
    dust_low_amt: float = 0.28,
    dust_high_amt: float = 0.03,
    crevice_dust_amt: float = 0.34,
    ao_dark: float = 0.62,
    ao_dist: float = 0.018,
    metallic: float = 0.0,
    spec_ior: float = 0.42,
    rough_floor: float = 0.56,
    rough_bias: float = 0.0,
    toe_scuff_amt: float = 0.0,
) -> bpy.types.Material:
    mat, nt, bsdf, _ = cu._new_material(name)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1400, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-1180, 0)
    mp.inputs["Scale"].default_value = uv_scale
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.location = (-880, 260)
    t_alb.image = _load_image_cached(TEX_DIR / f"{prefix}_albedo.png", "sRGB")
    nt.links.new(mp.outputs["Vector"], t_alb.inputs["Vector"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.location = (-880, -40)
    t_rgh.image = _load_image_cached(TEX_DIR / f"{prefix}_roughness.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], t_rgh.inputs["Vector"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.location = (-880, -340)
    t_nrm.image = _load_image_cached(TEX_DIR / f"{prefix}_normal.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], t_nrm.inputs["Vector"])

    # Earthy mud/concrete dust localized strictly in lower welt, sole crevices & lug notches
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    geom.location = (-1180, 560)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-960, 560)
    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])

    mr_z = nt.nodes.new("ShaderNodeMapRange")
    mr_z.location = (-740, 560)
    mr_z.inputs["From Min"].default_value = 0.002
    mr_z.inputs["From Max"].default_value = 0.088
    mr_z.inputs["To Min"].default_value = dust_low_amt
    mr_z.inputs["To Max"].default_value = dust_high_amt
    mr_z.clamp = True
    nt.links.new(sep.outputs["Z"], mr_z.inputs["Value"])

    dnoise = nt.nodes.new("ShaderNodeTexNoise")
    dnoise.location = (-960, 380)
    dnoise.inputs["Scale"].default_value = 46.0
    dnoise.inputs["Detail"].default_value = 7.0
    dnoise.inputs["Roughness"].default_value = 0.66
    nt.links.new(geom.outputs["Position"], dnoise.inputs["Vector"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.location = (-740, 200)
    ao.samples = 8
    ao.inputs["Distance"].default_value = ao_dist

    inv_ao = nt.nodes.new("ShaderNodeMath")
    inv_ao.operation = "SUBTRACT"
    inv_ao.use_clamp = True
    inv_ao.location = (-540, 340)
    inv_ao.inputs[0].default_value = 1.0
    nt.links.new(ao.outputs["AO"], inv_ao.inputs[1])

    mul_crev = nt.nodes.new("ShaderNodeMath")
    mul_crev.operation = "MULTIPLY"
    mul_crev.use_clamp = True
    mul_crev.location = (-380, 340)
    mul_crev.inputs[1].default_value = crevice_dust_amt
    nt.links.new(inv_ao.outputs["Value"], mul_crev.inputs[0])

    mul_d = nt.nodes.new("ShaderNodeMath")
    mul_d.operation = "MULTIPLY"
    mul_d.location = (-520, 500)
    nt.links.new(mr_z.outputs["Result"], mul_d.inputs[0])
    nt.links.new(dnoise.outputs["Fac"], mul_d.inputs[1])

    add_d = nt.nodes.new("ShaderNodeMath")
    add_d.operation = "ADD"
    add_d.use_clamp = True
    add_d.location = (-220, 460)
    nt.links.new(mul_d.outputs["Value"], add_d.inputs[0])
    nt.links.new(mul_crev.outputs["Value"], add_d.inputs[1])

    mr_crev_z = nt.nodes.new("ShaderNodeMapRange")
    mr_crev_z.location = (-380, 580)
    mr_crev_z.inputs["From Min"].default_value = 0.008
    mr_crev_z.inputs["From Max"].default_value = 0.105
    mr_crev_z.inputs["To Min"].default_value = 1.0
    mr_crev_z.inputs["To Max"].default_value = 0.14
    mr_crev_z.clamp = True
    nt.links.new(sep.outputs["Z"], mr_crev_z.inputs["Value"])

    mul_d_final = nt.nodes.new("ShaderNodeMath")
    mul_d_final.operation = "MULTIPLY"
    mul_d_final.use_clamp = True
    mul_d_final.location = (-60, 480)
    nt.links.new(add_d.outputs["Value"], mul_d_final.inputs[0])
    nt.links.new(mr_crev_z.outputs["Result"], mul_d_final.inputs[1])

    mix_dust = nt.nodes.new("ShaderNodeMix")
    mix_dust.data_type = "RGBA"
    mix_dust.location = (90, 280)
    nt.links.new(mul_d_final.outputs["Value"], mix_dust.inputs["Factor"])
    nt.links.new(t_alb.outputs["Color"], mix_dust.inputs["A"])
    mix_dust.inputs["B"].default_value = (*dust_rgb, 1.0)

    alb_out = mix_dust.outputs["Result"]

    # Light dusty taupe scuffing strictly on front toe crown (matching refs/front.jpg!)
    if toe_scuff_amt > 0.0:
        mr_y = nt.nodes.new("ShaderNodeMapRange")
        mr_y.location = (-520, 740)
        mr_y.inputs["From Min"].default_value = -0.175
        mr_y.inputs["From Max"].default_value = -0.095
        mr_y.inputs["To Min"].default_value = toe_scuff_amt
        mr_y.inputs["To Max"].default_value = 0.0
        mr_y.clamp = True
        nt.links.new(sep.outputs["Y"], mr_y.inputs["Value"])

        mr_tz = nt.nodes.new("ShaderNodeMapRange")
        mr_tz.location = (-520, 900)
        mr_tz.inputs["From Min"].default_value = 0.052
        mr_tz.inputs["From Max"].default_value = 0.088
        mr_tz.inputs["To Min"].default_value = 0.0
        mr_tz.inputs["To Max"].default_value = 1.0
        mr_tz.clamp = True
        nt.links.new(sep.outputs["Z"], mr_tz.inputs["Value"])

        mul_t1 = nt.nodes.new("ShaderNodeMath")
        mul_t1.operation = "MULTIPLY"
        mul_t1.location = (-280, 780)
        nt.links.new(mr_y.outputs["Result"], mul_t1.inputs[0])
        nt.links.new(mr_tz.outputs["Result"], mul_t1.inputs[1])

        mul_t2 = nt.nodes.new("ShaderNodeMath")
        mul_t2.operation = "MULTIPLY"
        mul_t2.use_clamp = True
        mul_t2.location = (-100, 740)
        nt.links.new(mul_t1.outputs["Value"], mul_t2.inputs[0])
        nt.links.new(dnoise.outputs["Fac"], mul_t2.inputs[1])

        mix_scuff = nt.nodes.new("ShaderNodeMix")
        mix_scuff.data_type = "RGBA"
        mix_scuff.location = (180, 420)
        nt.links.new(mul_t2.outputs["Value"], mix_scuff.inputs["Factor"])
        nt.links.new(alb_out, mix_scuff.inputs["A"])
        mix_scuff.inputs["B"].default_value = (0.135, 0.106, 0.078, 1.0)
        alb_out = mix_scuff.outputs["Result"]

    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.location = (240, 260)
    hsv.inputs["Saturation"].default_value = 0.94
    hsv.inputs["Value"].default_value = 0.66 if prefix == "boot_suede" else (0.78 if prefix == "boot_nylon" else (0.64 if prefix == "boot_rubber" else 0.72))
    nt.links.new(alb_out, hsv.inputs["Color"])

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.location = (340, 240)
    mix_ao.inputs["Factor"].default_value = ao_dark
    nt.links.new(hsv.outputs["Color"], mix_ao.inputs["A"])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

    rgh_add = nt.nodes.new("ShaderNodeMath")
    rgh_add.operation = "ADD"
    rgh_add.use_clamp = True
    rgh_add.location = (-300, -40)
    rgh_add.inputs[1].default_value = rough_bias
    nt.links.new(t_rgh.outputs["Color"], rgh_add.inputs[0])

    rgh_max = nt.nodes.new("ShaderNodeMath")
    rgh_max.operation = "MAXIMUM"
    rgh_max.use_clamp = True
    rgh_max.location = (-100, -40)
    rgh_max.inputs[1].default_value = max(0.045, rough_floor)
    nt.links.new(rgh_add.outputs["Value"], rgh_max.inputs[0])
    nt.links.new(rgh_max.outputs["Value"], bsdf.inputs["Roughness"])

    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.location = (-180, -320)
    nmap.space = "TANGENT"
    nmap.inputs["Strength"].default_value = normal_strength
    nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = spec_ior
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = max(0.045, bsdf.inputs["Coat Roughness"].default_value)
    return cu.enforce_pbr_invariants(mat)


def create_boot_materials() -> dict[str, bpy.types.Material]:
    return {
        "suede": build_textured_boot_material(
            "Mat_Boot_Suede", "boot_suede",
            uv_scale=(4.2, 4.2, 1.0), normal_strength=0.98,
            dust_rgb=(0.088, 0.072, 0.056), dust_low_amt=0.30, dust_high_amt=0.02,
            crevice_dust_amt=0.34, ao_dark=0.72, ao_dist=0.020, spec_ior=0.34,
            rough_floor=0.62, rough_bias=0.0, toe_scuff_amt=0.14,
        ),
        "nylon": build_textured_boot_material(
            "Mat_Boot_Nylon", "boot_nylon",
            uv_scale=(3.2, 3.2, 1.0), normal_strength=1.18,
            dust_rgb=(0.082, 0.068, 0.052), dust_low_amt=0.20, dust_high_amt=0.02,
            crevice_dust_amt=0.24, ao_dark=0.72, ao_dist=0.020, spec_ior=0.34,
            rough_floor=0.62, rough_bias=0.0,
        ),
        "rubber": build_textured_boot_material(
            "Mat_Boot_Rubber", "boot_rubber",
            uv_scale=(3.8, 3.8, 1.0), normal_strength=1.02,
            dust_rgb=(0.085, 0.070, 0.054), dust_low_amt=0.40, dust_high_amt=0.04,
            crevice_dust_amt=0.52, ao_dark=0.80, ao_dist=0.018, spec_ior=0.34,
            rough_floor=0.56, rough_bias=0.0,
        ),
        "midsole": build_textured_boot_material(
            "Mat_Boot_Midsole", "boot_rubber",
            uv_scale=(3.2, 3.2, 1.0), normal_strength=0.90,
            dust_rgb=(0.082, 0.068, 0.052), dust_low_amt=0.30, dust_high_amt=0.03,
            crevice_dust_amt=0.44, ao_dark=0.76, ao_dist=0.018, spec_ior=0.32,
            rough_floor=0.58, rough_bias=0.0,
        ),
        "lace": build_textured_boot_material(
            "Mat_Boot_Lace", "boot_lace",
            uv_scale=(1.0, 1.0, 1.0), normal_strength=1.32,
            dust_rgb=(0.075, 0.062, 0.048), dust_low_amt=0.06, dust_high_amt=0.02,
            crevice_dust_amt=0.14, ao_dark=0.68, ao_dist=0.016, spec_ior=0.30,
            rough_floor=0.68, rough_bias=0.0,
        ),
        "metal": cu.build_gunmetal_material(
            "Mat_Boot_Metal",
            base_rgb=(0.036, 0.035, 0.034),
            roughness=0.38,
            metallic=0.86,
        ),
        "stitch": cu.build_polymer_material(
            "Mat_Boot_Stitch",
            base_rgb=(0.068, 0.053, 0.039),
            roughness=0.84,
            metallic=0.0,
            coat=0.0,
            grain_scale=280.0,
            bump_strength=0.12,
        ),
    }


# ---------------------------------------------------------------------------
# UV & Solid Shell Helpers
# ---------------------------------------------------------------------------

def assign_box_uv(obj: bpy.types.Object, meters_per_tile: float = 0.16) -> None:
    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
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


def build_uv_tube(
    name: str,
    points: Sequence[Vector],
    radius: float | Sequence[float],
    sides: int = 10,
    u_scale: float = 1.0,
    v_scale: float = 1.0,
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    pts = [Vector(p) for p in points]
    radii = [float(radius)] * len(pts) if isinstance(radius, (int, float)) else [float(r) for r in radius]
    t0 = (pts[1] - pts[0]).normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(t0.z) < 0.92 else Vector((1.0, 0.0, 0.0))
    n_vec = (ref - t0 * ref.dot(t0)).normalized()
    b_vec = t0.cross(n_vec).normalized()

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    bm_rings = []
    cum_s = [0.0]
    for p0, p1 in zip(pts[:-1], pts[1:]):
        cum_s.append(cum_s[-1] + (p1 - p0).length)

    prev_t = t0
    for i, p in enumerate(pts):
        if i == 0:
            t = (pts[1] - pts[0]).normalized()
        elif i == len(pts) - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            tv = (pts[i] - pts[i - 1]).normalized() + (pts[i + 1] - pts[i]).normalized()
            t = tv.normalized() if tv.length > 1e-6 else prev_t
        rot_axis = prev_t.cross(t)
        if rot_axis.length > 1e-6:
            rot = Matrix.Rotation(prev_t.angle(t), 3, rot_axis.normalized())
            n_vec = (rot @ n_vec).normalized()
            b_vec = t.cross(n_vec).normalized()
        prev_t = t
        r = radii[i]
        bm_rings.append([
            bm.verts.new(p + (n_vec * math.cos(2.0 * math.pi * k / sides) + b_vec * math.sin(2.0 * math.pi * k / sides)) * r)
            for k in range(sides)
        ])

    for i in range(len(bm_rings) - 1):
        r0, r1 = bm_rings[i], bm_rings[i + 1]
        v0, v1 = cum_s[i] * v_scale, cum_s[i + 1] * v_scale
        for k in range(sides):
            nk = (k + 1) % sides
            f = bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
            u0, u1 = (k / sides) * u_scale, ((k + 1) / sides) * u_scale
            f.loops[0][uv_layer].uv = (u0, v0)
            f.loops[1][uv_layer].uv = (u1, v0)
            f.loops[2][uv_layer].uv = (u1, v1)
            f.loops[3][uv_layer].uv = (u0, v1)

    for lp in bm.faces.new(list(reversed(bm_rings[0]))).loops:
        lp[uv_layer].uv = (0.5, 0.5)
    for lp in bm.faces.new(bm_rings[-1]).loops:
        lp[uv_layer].uv = (0.5, 0.5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    (col or bpy.context.scene.collection).objects.link(obj)
    return obj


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
        norms[r][c].dot(outer_grid[r][c] - Vector((SHAFT_CX, -0.02, outer_grid[r][c].z)))
        for r in range(rows) for c in range(cols)
    )
    if avg_dot < 0.0:
        for r in range(rows):
            for c in range(cols):
                norms[r][c] = -norms[r][c]

    bm = bmesh.new()
    ov = [[bm.verts.new(outer_grid[r][c]) for c in range(cols)] for r in range(rows)]
    iv = [
        [bm.verts.new(outer_grid[r][c] - norms[r][c] * thickness_fn(r, c, rows, cols)) for c in range(cols)]
        for r in range(rows)
    ]

    u_max = cols if closed_u else cols - 1
    for r in range(rows - 1):
        for c in range(u_max):
            nc = (c + 1) % cols
            bm.faces.new((ov[r][c], ov[r][nc], ov[r + 1][nc], ov[r + 1][c]))
            bm.faces.new((iv[r][nc], iv[r][c], iv[r + 1][c], iv[r + 1][nc]))
    for c in range(u_max):
        nc = (c + 1) % cols
        bm.faces.new((iv[0][c], iv[0][nc], ov[0][nc], ov[0][c]))
        bm.faces.new((ov[-1][c], ov[-1][nc], iv[-1][nc], iv[-1][c]))
    if not closed_u:
        for r in range(rows - 1):
            bm.faces.new((iv[r][0], ov[r][0], ov[r + 1][0], iv[r + 1][0]))
            bm.faces.new((ov[r][-1], iv[r][-1], iv[r + 1][-1], ov[r + 1][-1]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    (col or bpy.context.scene.collection).objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# 1. Dead-Flat Rugged Vibram Lugged Outsole (Z = 0.000000 m, ZERO heels!)
# ---------------------------------------------------------------------------

def _add_beveled_lug_prism(
    bm: bmesh.types.BMesh,
    poly_xy: Sequence[tuple[float, float]],
    z_bot: float = 0.0,
    z_top: float = 0.0150,
    draft_inset: float = 0.0011,
    chamfer_z: float = 0.0010,
    chamfer_inset: float = 0.0007,
    clamp_inside: bool = True,
) -> None:
    if clamp_inside:
        poly_xy = _clamp_poly_inside_outsole(poly_xy, margin_m=0.0024)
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


def _chevron_poly(cx: float, cy: float, half_w: float, depth: float, tip_dir: float = -1.0, thick: float = 0.0095) -> list[tuple[float, float]]:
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
    p0 = Vector(footplan_xy(ang, y_min=Y_TOE - 0.0025, y_max=Y_HEEL + 0.0025, sole_flare=0.0040))
    pa = Vector(footplan_xy(ang + 0.025, y_min=Y_TOE - 0.0025, y_max=Y_HEEL + 0.0025, sole_flare=0.0040))
    pb = Vector(footplan_xy(ang - 0.025, y_min=Y_TOE - 0.0025, y_max=Y_HEEL + 0.0025, sole_flare=0.0040))
    t_vec = (pa - pb).normalized()
    n_out = Vector((t_vec.y, -t_vec.x))
    if n_out.dot(p0 - Vector((0.006, -0.070))) < 0.0:
        n_out = -n_out
    if abs(skew_rad) > 1e-4:
        cs, sn = math.cos(skew_rad), math.sin(skew_rad)
        t_vec = Vector((t_vec.x * cs - t_vec.y * sn, t_vec.x * sn + t_vec.y * cs)).normalized()
        n_out = Vector((t_vec.y, -t_vec.x))
        if n_out.dot(p0 - Vector((0.006, -0.070))) < 0.0:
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
        _, ym = footplan_xy(mid, y_min=Y_TOE - 0.0025, y_max=Y_HEEL + 0.0025, sole_flare=0.0040)
        if (ym < target_y) == (side_sign > 0):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _poke_large_caps_clean(bm: bmesh.types.BMesh) -> None:
    """Inset then poke large horizontal cap ngons so underside shading stays flat & crease-free."""
    caps = [f for f in bm.faces if len(f.verts) > 6]
    if not caps:
        return
    # Keep bottom/top faces crisp by setting flat normals cleanly after poke
    for f in caps:
        bmesh.ops.poke(bm, faces=[f])


def build_outsole(col: bpy.types.Collection, mat_rubber: bpy.types.Material) -> bpy.types.Object:
    def base_bot_z(x: float, y: float, ang: float) -> float:
        # Forefoot flat plate + slight tip toe-spring only past y<-0.192; subtle arch groove; flat heel!
        if y <= -0.056:
            if y < -0.190:
                u = min(1.0, (-0.190 - y) / 0.023)
                return OUTSOLE_BASE_Z + 0.0042 * (u ** 1.70)
            return OUTSOLE_BASE_Z
        if y >= 0.006:
            return OUTSOLE_BASE_Z
        u = (y + 0.056) / 0.062
        arch = math.sin(u * math.pi) ** 0.90
        return OUTSOLE_BASE_Z + (ARCH_PEAK_Z - OUTSOLE_BASE_Z) * arch

    def base_top_z(x: float, y: float, ang: float) -> float:
        bz = base_bot_z(x, y, ang)
        if y <= -0.056 or y >= 0.006:
            return max(bz + 0.0085, 0.0185)
        u = (y + 0.056) / 0.062
        return max(bz + 0.0045, 0.0185 + 0.0045 * (math.sin(u * math.pi) ** 0.90))

    n = 72
    r0 = footplan_ring(n, y_min=Y_TOE - 0.0025, y_max=Y_HEEL + 0.0025, sole_flare=0.0036, z_fn=base_bot_z)
    r1 = footplan_ring(n, y_min=Y_TOE - 0.0035, y_max=Y_HEEL + 0.0035, sole_flare=0.0050, z_fn=lambda x, y, a: base_bot_z(x, y, a) + 0.0028)
    r2 = footplan_ring(n, y_min=Y_TOE - 0.0032, y_max=Y_HEEL + 0.0032, sole_flare=0.0064, z_fn=lambda x, y, a: base_top_z(x, y, a) - 0.0024)
    r3 = footplan_ring(n, y_min=Y_TOE - 0.0018, y_max=Y_HEEL + 0.0018, sole_flare=0.0056, z_fn=lambda x, y, a: base_top_z(x, y, a) + 0.0014)
    base_obj = cu.create_loft_mesh("Boot_OutsoleBase_L", [r0, r1, r2, r3], cap_start=True, cap_end=True, col=col)

    bm = bmesh.new()
    bm.from_mesh(base_obj.data)
    _poke_large_caps_clean(bm)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # 1. Prominent Rugged Forefoot Perimeter Lug Notches (Z=0.000000..0.0154 m, ZERO overlap!)
    ff_y_stations = [
        (-0.168, 0.0062, 0.013, 0.0028, 0.10),
        (-0.148, 0.0068, 0.014, 0.0032, 0.07),
        (-0.128, 0.0070, 0.015, 0.0034, 0.03),
        (-0.108, 0.0070, 0.015, 0.0034, 0.00),
        (-0.088, 0.0068, 0.014, 0.0032, -0.04),
        (-0.068, 0.0064, 0.013, 0.0028, -0.08),
    ]
    for y_t, hw, r_in, r_out, sk in ff_y_stations:
        for sgn in (1.0, -1.0):
            ang = _find_ang_for_y(sgn, y_t)
            poly, _ = _perimeter_lug_poly(ang, hw, r_in, r_out, taper_out=0.76, skew_rad=sgn * sk)
            _add_beveled_lug_prism(
                bm, poly, z_bot=0.0, z_top=0.0154,
                draft_inset=0.0014, chamfer_z=0.0010, chamfer_inset=0.0007, clamp_inside=False,
            )

    # 2. Front Wrap-Around Toe Kicker Teeth (cleanly spaced clear of lateral -0.168 lugs!)
    for d_deg, hw_t, zb in ((-30.0, 0.0056, 0.0000), (-10.0, 0.0062, 0.0018), (10.0, 0.0062, 0.0018), (30.0, 0.0056, 0.0000)):
        ang_t = 1.5 * math.pi + math.radians(d_deg)
        poly, _ = _perimeter_lug_poly(ang_t, hw_t, 0.012, 0.0022, taper_out=0.74)
        _add_beveled_lug_prism(
            bm, poly, z_bot=zb, z_top=0.0156 + zb * 0.5,
            draft_inset=0.0013, chamfer_z=0.0009, chamfer_inset=0.0007, clamp_inside=False,
        )

    # 3. Inner Forefoot Bold Forward-Bite Vibram V-Chevrons (DEAD-FLAT Z=0.000000!)
    for y, hw in [(-0.160, 0.020), (-0.135, 0.024), (-0.110, 0.024), (-0.085, 0.019)]:
        lat_w = _eval_profile(_LAT_MULT_PTS, y)
        med_w = _eval_profile(_MED_MULT_PTS, y)
        cx_line = 0.5 * (lat_w - med_w) * 0.85
        _add_beveled_lug_prism(
            bm, _chevron_poly(cx_line, y, hw, depth=0.0120, tip_dir=-1.0, thick=0.0095),
            z_bot=0.0, z_top=0.0122, draft_inset=0.0011, chamfer_z=0.0009, chamfer_inset=0.0007,
        )
    _add_beveled_lug_prism(bm, _lug_quad(0.007, -0.123, 0.010, 0.009, 0.785), z_bot=0.0, z_top=0.0120)
    _add_beveled_lug_prism(bm, _lug_quad(0.007, -0.098, 0.010, 0.009, 0.785), z_bot=0.0, z_top=0.0120)

    # 4. Longitudinal Arch Shank Torsion Ribs (crisp recessed grip bridge matching flat tread break!)
    for ox in (-0.014, 0.0, 0.014):
        _add_beveled_lug_prism(
            bm, _lug_quad(0.007 + ox, -0.025, 0.0062, 0.036, 0.0, 0.92),
            z_bot=0.0115, z_top=0.0172, draft_inset=0.0009, chamfer_z=0.0006, chamfer_inset=0.0005, clamp_inside=False,
        )

    # 5. Prominent Rugged Heel Perimeter Lug Notches (DEAD-FLAT Z=0.000000..0.0154 m, ZERO overlap!)
    heel_y_stations = [
        (0.012, 0.0062, 0.011, 0.0028, 0.00),
        (0.032, 0.0062, 0.011, 0.0030, -0.04),
    ]
    for y_h, hw, r_in, r_out, sk in heel_y_stations:
        for sgn in (1.0, -1.0):
            ang = _find_ang_for_y(sgn, y_h)
            poly, _ = _perimeter_lug_poly(ang, hw, r_in, r_out, taper_out=0.76, skew_rad=sgn * sk)
            _add_beveled_lug_prism(
                bm, poly, z_bot=0.0, z_top=0.0154,
                draft_inset=0.0014, chamfer_z=0.0010, chamfer_inset=0.0007, clamp_inside=False,
            )

    for d_deg, hw_r, r_o in ((-28.0, 0.0054, 0.0026), (0.0, 0.0068, 0.0024), (28.0, 0.0054, 0.0026)):
        ang_r = 0.5 * math.pi + math.radians(d_deg)
        poly, _ = _perimeter_lug_poly(ang_r, hw_r, 0.011, r_o, taper_out=0.76)
        _add_beveled_lug_prism(
            bm, poly, z_bot=0.0, z_top=0.0154,
            draft_inset=0.0014, chamfer_z=0.0010, chamfer_inset=0.0007, clamp_inside=False,
        )

    # Inner reverse-braking heel chevrons (DEAD-FLAT Z=0.000000!)
    _add_beveled_lug_prism(bm, _chevron_poly(0.006, 0.018, 0.013, depth=0.0090, tip_dir=1.0, thick=0.0082), z_bot=0.0, z_top=0.0122)
    _add_beveled_lug_prism(bm, _chevron_poly(0.006, 0.036, 0.011, depth=0.0085, tip_dir=1.0, thick=0.0078), z_bot=0.0, z_top=0.0122)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(base_obj.data)
    bm.free()
    base_obj.name = "Boot_Outsole_L"

    # 6. Sleek Low Feathered Rubber Toe Bumper (matches subtle front edge in refs/left_profile.jpg)
    rows_b, cols_b = 8, 33
    b_grid: list[list[Vector]] = []
    for r in range(rows_b):
        v = r / (rows_b - 1)
        row_pts = []
        for c in range(cols_b):
            u = c / (cols_b - 1)
            ang = 1.5 * math.pi + (u - 0.5) * math.radians(128.0)
            wing = math.cos((u - 0.5) * math.pi) ** 1.35
            z_top_arc = 0.019 + 0.015 * wing
            z = 0.0145 + v * (z_top_arc - 0.0145)
            edge_fade = math.sin(u * math.pi) ** 1.15
            top_bevel = 1.0 if r < rows_b - 1 else 0.25
            ribs = 0.0010 * max(0.0, math.cos((u - 0.5) * math.pi * 20.0)) * wing * (1.0 - 0.72 * v)
            extra = (0.0030 * top_bevel + 0.0012 * (1.0 - v)) * edge_fade + ribs
            ring_r = upper_outer_ring(max(0.028, min(0.080, z)), n_verts=64, extra_r=extra, crease_scale=0.3)
            p = _sample_ring_at_angle(ring_r, ang)
            p.y -= 0.0012 * wing * (1.0 - 0.72 * v)
            p.z = z
            row_pts.append(p)
        b_grid.append(row_pts)

    bumper = build_thick_arc_panel(
        "Boot_ToeBumper_L",
        b_grid,
        thickness_fn=lambda r, c, nr, nc: 0.0040 if (r < nr - 1 and 1 < c < nc - 2) else 0.0018,
        closed_u=False,
        col=col,
    )
    outsole = cu.join_objects([base_obj, bumper], "Boot_Outsole_L")
    outsole.data.materials.append(mat_rubber)
    assign_box_uv(outsole, meters_per_tile=0.16)
    cu.apply_smooth_by_angle(outsole, angle_deg=26.0, weighted_normal=False)
    return outsole


# ---------------------------------------------------------------------------
# 2. Dead-Flat Tactical Midsole & Welt Band (ZERO wedge / ZERO high heel!)
# ---------------------------------------------------------------------------

def build_midsole(col: bpy.types.Collection, mat_midsole: bpy.types.Material) -> bpy.types.Object:
    n = 72

    def mid_bot_z(x: float, y: float, ang: float) -> float:
        if y <= -0.056:
            rock = 0.0042 * min(1.0, (-0.190 - y) / 0.023) ** 1.70 if y < -0.190 else 0.0
            return 0.0155 + rock
        if y >= 0.006:
            return 0.0155
        u = (y + 0.056) / 0.062
        return 0.0155 + 0.0045 * (math.sin(u * math.pi) ** 0.90)

    def mid_top_z(x: float, y: float, ang: float) -> float:
        # Visually DEAD-FLAT welt line (~0.030-0.032 m matching Clara bare_sole_z=0.030 m!)
        if y >= 0.006:
            u = min(1.0, (y - 0.006) / 0.058)
            return 0.0305 + 0.0020 * (u * u * (3.0 - 2.0 * u))
        if y >= -0.056:
            u = (y + 0.056) / 0.062
            return 0.0300 + 0.0005 * u
        rock = 0.0030 * min(1.0, (-0.184 - y) / 0.028) ** 1.55 if y < -0.184 else 0.0
        return 0.0300 + rock

    r0 = footplan_ring(n, y_min=Y_TOE - 0.0018, y_max=Y_HEEL + 0.0018, sole_flare=0.0052, z_fn=mid_bot_z)
    r1 = footplan_ring(n, y_min=Y_TOE - 0.0010, y_max=Y_HEEL + 0.0024, sole_flare=0.0068, z_fn=lambda x, y, a: mid_bot_z(x, y, a) + 0.36 * (mid_top_z(x, y, a) - mid_bot_z(x, y, a)))
    r2 = footplan_ring(n, y_min=Y_TOE - 0.0002, y_max=Y_HEEL + 0.0018, sole_flare=0.0058, z_fn=lambda x, y, a: mid_bot_z(x, y, a) + 0.72 * (mid_top_z(x, y, a) - mid_bot_z(x, y, a)))
    r3 = footplan_ring(n, y_min=Y_TOE + 0.0008, y_max=Y_HEEL + 0.0002, sole_flare=0.0038, z_fn=lambda x, y, a: mid_top_z(x, y, a) - 0.0004)
    r4 = footplan_ring(n, y_min=Y_TOE + 0.0035, y_max=Y_HEEL - 0.0025, sole_flare=0.0008, z_fn=lambda x, y, a: mid_top_z(x, y, a) + 0.0012)

    mid = cu.create_loft_mesh("Boot_Midsole_L", [r0, r1, r2, r3, r4], cap_start=True, cap_end=True, col=col)
    bm = bmesh.new()
    bm.from_mesh(mid.data)
    _poke_large_caps_clean(bm)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mid.data)
    bm.free()
    mid.data.materials.append(mat_midsole)
    assign_box_uv(mid, meters_per_tile=0.16)
    cu.apply_smooth_by_angle(mid, angle_deg=36.0, weighted_normal=False)
    return mid


# ---------------------------------------------------------------------------
# 3. Main Watertight Boot Upper (Earthy Brown-Taupe 1000D Cordura Quarters)
# ---------------------------------------------------------------------------

def build_upper_main(col: bpy.types.Collection, mat_nylon: bpy.types.Material) -> bpy.types.Object:
    z_levels = [
        0.027, 0.034, 0.042, 0.050, 0.057, 0.063, 0.068, 0.073, 0.078,
        0.084, 0.090, 0.097, 0.104, 0.111, 0.118, 0.125, 0.132, 0.139,
        0.146, 0.153, 0.160, 0.167, 0.175, 0.183, 0.191, 0.199,
        0.206, 0.212,
    ]
    n = 64
    grid: list[list[Vector]] = []
    for z in z_levels:
        ring = upper_outer_ring(z, n_verts=n, extra_r=0.0, crease_scale=1.05)
        for i, p in enumerate(ring):
            if z > 0.195:
                ang = (2.0 * math.pi * i) / n
                back_w = max(0.0, math.sin(ang)) ** 2
                p.z -= 0.0028 * back_w * ((z - 0.195) / 0.017)
        grid.append(ring)

    upper = build_thick_arc_panel(
        "Boot_Upper_Main_L",
        grid,
        thickness_fn=lambda r, c, nr, nc: 0.0038 if r >= 13 else 0.0042,
        closed_u=True,
        col=col,
    )
    upper.data.materials.append(mat_nylon)
    assign_box_uv(upper, meters_per_tile=0.13)
    cu.apply_smooth_by_angle(upper, angle_deg=44.0, weighted_normal=False)
    return upper


# ---------------------------------------------------------------------------
# 4. Sleek Beveled Weathered Brown Suede Toe Cap & Creased Low Mudguard
# ---------------------------------------------------------------------------

def build_toe_cap(col: bpy.types.Collection, mat_suede: bpy.types.Material) -> tuple[bpy.types.Object, list[list[Vector]]]:
    rows, cols = 18, 41
    grid: list[list[Vector]] = []
    back_seam_pts: list[tuple[float, Vector]] = []

    for r in range(rows):
        v = r / (rows - 1)
        row_pts = []
        for c in range(cols):
            u = c / (cols - 1)
            ang = 1.5 * math.pi + (u - 0.5) * math.radians(196.0)
            wing = math.cos((u - 0.5) * math.pi) ** 1.08
            z_lo = 0.0295
            z_hi = 0.041 + 0.044 * wing
            z = z_lo + v * (z_hi - z_lo)
            top_bevel = 1.0 if r < rows - 1 else 0.28
            side_bevel = 1.0 if (0 < c < cols - 1) else 0.28
            extra = 0.0034 * min(top_bevel, side_bevel)
            # Rich MTP forefoot walking creases on outer suede leather!
            ring = upper_outer_ring(z, n_verts=64, extra_r=extra, crease_scale=1.65)
            p = _sample_ring_at_angle(ring, ang)
            row_pts.append(p)
            if r == rows - 1:
                back_seam_pts.append((u, p))
        grid.append(row_pts)

    toe = build_thick_arc_panel(
        "Boot_Suede_ToeCap_L",
        grid,
        thickness_fn=lambda r, c, nr, nc: 0.0044 if (0 < r < nr - 1 and 0 < c < nc - 1) else 0.0024,
        closed_u=False,
        col=col,
    )
    toe.data.materials.append(mat_suede)
    assign_box_uv(toe, meters_per_tile=0.14)
    cu.apply_smooth_by_angle(toe, angle_deg=34.0, weighted_normal=False)

    s1, s2 = [], []
    for u, p in back_seam_pts:
        if u < 0.22 or u > 0.78:
            continue
        out = Vector((p.x - SHAFT_CX, p.y + 0.12, 0.36)).normalized()
        s1.append(p + out * 0.0018 + Vector((0.0, 0.0016, -0.0014)))
        s2.append(p + out * 0.0018 + Vector((0.0, 0.0040, -0.0034)))
    return toe, [s1, s2]


# ---------------------------------------------------------------------------
# 5. Sweeping Beveled Brown Suede Heel Counter & Low Quarter Band
# ---------------------------------------------------------------------------

def build_heel_counter(col: bpy.types.Collection, mat_suede: bpy.types.Material) -> tuple[bpy.types.Object, list[list[Vector]]]:
    rows, cols = 16, 49
    grid: list[list[Vector]] = []
    upper_seam: list[Vector] = []

    for r in range(rows):
        v = r / (rows - 1)
        row_pts = []
        for c in range(cols):
            u = c / (cols - 1)
            ang = 0.5 * math.pi + (u - 0.5) * math.radians(232.0)
            heel_center = math.cos((u - 0.5) * math.pi) ** 1.30
            z_lo = 0.0295 + 0.0055 * heel_center
            z_hi = 0.048 + 0.056 * heel_center
            z = z_lo + v * (z_hi - z_lo)
            top_bevel = 1.0 if r < rows - 1 else 0.30
            side_bevel = 1.0 if (0 < c < cols - 1) else 0.30
            extra = 0.0038 * min(top_bevel, side_bevel)
            ring = upper_outer_ring(z, n_verts=64, extra_r=extra, crease_scale=1.10)
            p = _sample_ring_at_angle(ring, ang)
            row_pts.append(p)
            if r == rows - 1:
                upper_seam.append(p)
        grid.append(row_pts)

    hc = build_thick_arc_panel(
        "Boot_Suede_HeelCounter_L",
        grid,
        thickness_fn=lambda r, c, nr, nc: 0.0046 if (0 < r < nr - 1 and 0 < c < nc - 1) else 0.0026,
        closed_u=False,
        col=col,
    )
    hc.data.materials.append(mat_suede)
    assign_box_uv(hc, meters_per_tile=0.14)
    cu.apply_smooth_by_angle(hc, angle_deg=34.0, weighted_normal=False)

    s1, s2 = [], []
    for p in upper_seam:
        out = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0)).normalized()
        s1.append(p + out * 0.0017 + Vector((0.0, 0.0, -0.0026)))
        s2.append(p + out * 0.0017 + Vector((0.0, 0.0, -0.0054)))
    return hc, [s1, s2]


# ---------------------------------------------------------------------------
# 6. Raised Double-Layer Brown Suede Eyestay Flaps + 8 Hardware Stations
#    (EXACT brief spec: 8 pairs = 5 lower gunmetal eyelets + 3 upper speed-hooks!)
# ---------------------------------------------------------------------------

def build_eyestays(col: bpy.types.Collection, mat_suede: bpy.types.Material) -> tuple[list[bpy.types.Object], list[dict], list[list[Vector]]]:
    objs = []
    stations: list[dict] = []
    stitches: list[list[Vector]] = []

    z_rows = [0.090 + (0.208 - 0.090) * (i / 18.0) for i in range(19)]
    col_fracs = [0.0, 0.09, 0.30, 0.50, 0.70, 0.91, 1.0]
    for sgn, sname in ((-1.0, "Med"), (1.0, "Lat")):
        grid: list[list[Vector]] = []
        outer_stitch: list[Vector] = []
        for ri, z in enumerate(z_rows):
            u_z = ri / (len(z_rows) - 1)
            ang_inner = 1.5 * math.pi + sgn * math.radians(17.5 + 1.5 * math.sin(u_z * math.pi))
            ang_span = math.radians(24.5 - 3.5 * u_z)
            scallop = 0.0026 * math.exp(-((z - 0.142) / 0.015) ** 2)
            ring = upper_outer_ring(z, n_verts=64, extra_r=0.0050)
            row_pts = []
            for ci, f in enumerate(col_fracs):
                ang = ang_inner + sgn * (ang_span * f + scallop * f)
                p = _sample_ring_at_angle(ring, ang)
                if ci in (0, 6) or ri == 0:
                    out = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0)).normalized()
                    p = p - out * 0.0022
                row_pts.append(p)
                if ci == 5:
                    outer_stitch.append(p)
            grid.append(row_pts)
        es = build_thick_arc_panel(
            f"Boot_Eyestay_{sname}_L", grid,
            thickness_fn=lambda r, c, nr, nc: 0.0056 if (0 < r < nr - 1 and 0 < c < nc - 1) else 0.0030,
            closed_u=False, col=col,
        )
        es.data.materials.append(mat_suede)
        assign_box_uv(es, meters_per_tile=0.13)
        cu.apply_smooth_by_angle(es, angle_deg=30.0, weighted_normal=False)
        objs.append(es)
        stitches.append([p + Vector((sgn * 0.0014, -0.0008, 0.0)) for p in outer_stitch[1:-1]])

    # EXACTLY 8 PAIRS: 5 lower eyelets (0..4) + 3 upper speed-hooks (5..7)
    station_zs = [
        0.0970, 0.1100, 0.1235, 0.1370, 0.1510,  # 5 lower eyelets
        0.1680, 0.1855, 0.2025,                  # 3 upper speed-hooks
    ]
    for idx, z in enumerate(station_zs):
        u_z = max(0.0, min(1.0, (z - 0.090) / (0.208 - 0.090)))
        ring = upper_outer_ring(z, n_verts=64, extra_r=0.0050)
        pair = {"index": idx, "z": z, "is_hook": idx >= 5}
        for key, sgn in (("med", -1.0), ("lat", 1.0)):
            ang_inner = 1.5 * math.pi + sgn * math.radians(17.5 + 1.5 * math.sin(u_z * math.pi))
            ang_mid = ang_inner + sgn * math.radians(9.2 - 1.0 * u_z)
            p = _sample_ring_at_angle(ring, ang_mid)
            pa = _sample_ring_at_angle(ring, ang_mid + 0.04)
            pb = _sample_ring_at_angle(ring, ang_mid - 0.04)
            t_ring = (pa - pb).normalized()
            n_out = t_ring.cross(Vector((0.0, 0.0, 1.0))).normalized()
            if n_out.dot(Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0))) < 0.0:
                n_out = -n_out
            if z < 0.145:
                n_out = (n_out + Vector((0.0, -0.32, 0.42))).normalized()
            pair[key] = {"pos": p, "normal": n_out}
        stations.append(pair)
    return objs, stations, stitches


# ---------------------------------------------------------------------------
# 7. Padded Gusseted Tongue (Flush inside Collar Rim, Zero Protrusion!)
# ---------------------------------------------------------------------------

def build_tongue(col: bpy.types.Collection, mat_nylon: bpy.types.Material, mat_suede: bpy.types.Material) -> tuple[bpy.types.Object, Callable[[float, float], Vector]]:
    z_rows = [0.088 + (0.217 - 0.088) * (i / 17.0) for i in range(18)]
    cols = 13
    grid: list[list[Vector]] = []
    for ri, z in enumerate(z_rows):
        u_z = ri / (len(z_rows) - 1)
        ring = upper_outer_ring(min(z, 0.213), n_verts=64, extra_r=0.0016)
        half_ang = math.radians(24.5 + 2.5 * u_z)
        row_pts = []
        for ci in range(cols):
            f = (ci / (cols - 1)) * 2.0 - 1.0
            ang = 1.5 * math.pi + f * half_ang
            p = _sample_ring_at_angle(ring, ang)
            p_out = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0)).normalized()
            p += p_out * (0.0030 * math.cos(f * math.pi * 0.5))
            p.z = z + (0.0020 * math.cos(f * math.pi * 0.5) if z > 0.210 else 0.0)
            row_pts.append(p)
        grid.append(row_pts)

    tongue = build_thick_arc_panel(
        "Boot_Tongue_L", grid,
        thickness_fn=lambda r, c, nr, nc: 0.0066 if r > nr - 3 else 0.0048,
        closed_u=False, col=col,
    )
    tongue.data.materials.append(mat_nylon)
    assign_box_uv(tongue, meters_per_tile=0.11)
    cu.apply_smooth_by_angle(tongue, angle_deg=48.0, weighted_normal=False)

    pg: list[list[Vector]] = []
    for z in (0.194, 0.201, 0.208, 0.214):
        u_z = (z - 0.088) / (0.217 - 0.088)
        half_ang = math.radians(24.5 + 2.5 * u_z)
        ring = upper_outer_ring(min(z, 0.213), n_verts=64, extra_r=0.0016)
        rp = []
        for ci in range(7):
            f_patch = (ci / 6.0) * 2.0 - 1.0
            ang_off = f_patch * math.radians(12.5)
            f_tongue = ang_off / max(1e-4, half_ang)
            p = _sample_ring_at_angle(ring, 1.5 * math.pi + ang_off)
            p_out = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0)).normalized()
            # Seat cleanly flush ON TOP of curved tongue surface (+2.2 mm, zero nylon poke-through!)
            p += p_out * (0.0030 * math.cos(f_tongue * math.pi * 0.5) + 0.0022)
            p.z = z + (0.0020 * math.cos(f_tongue * math.pi * 0.5) if z > 0.210 else 0.0)
            rp.append(p)
        pg.append(rp)
    patch = build_thick_arc_panel("Boot_TonguePatch_L", pg, thickness_fn=lambda *a: 0.0020, closed_u=False, col=col)
    patch.data.materials.append(mat_suede)
    assign_box_uv(patch, meters_per_tile=0.10)
    cu.apply_smooth_by_angle(patch, angle_deg=38.0, weighted_normal=False)
    tongue = cu.join_objects([tongue, patch], "Boot_Tongue_L")

    def sample_tongue_front(z_val: float, f_lat: float) -> Vector:
        zc = max(0.088, min(0.216, z_val))
        u_z = (zc - 0.088) / (0.217 - 0.088)
        ring = upper_outer_ring(min(zc, 0.213), n_verts=64, extra_r=0.0024)
        ang = 1.5 * math.pi + f_lat * math.radians(17.5 + 1.5 * math.sin(u_z * math.pi))
        p = _sample_ring_at_angle(ring, ang)
        p_out = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0)).normalized()
        res = p + p_out * (0.0033 * math.cos(f_lat * math.pi * 0.5))
        res.z = zc
        return res

    return tongue, sample_tongue_front


# ---------------------------------------------------------------------------
# 8. Flattened Integrated Padded Brown Suede Collar (Z = 0.218 m, NO donut!)
# ---------------------------------------------------------------------------

def build_ankle_collar(col: bpy.types.Collection, mat_suede: bpy.types.Material) -> tuple[bpy.types.Object, list[list[Vector]]]:
    """Slim flattened integrated padded collar cuff (Z=0.218 m exact!)."""
    z_rows = [0.197, 0.202, 0.207, 0.212, 0.2155, COLLAR_TOP_Z]
    cols = 41
    grid: list[list[Vector]] = []
    bot_stitch: list[Vector] = []
    for ri, z in enumerate(z_rows):
        u_z = ri / (len(z_rows) - 1)
        # Flattened integrated band: minimal subtle 1.8 mm cushion puff (zero umbrella rim!)
        roll = 0.0010 + 0.0016 * math.sin(u_z * math.pi)
        ring = upper_outer_ring(min(z, 0.213), n_verts=64, extra_r=roll)
        row_pts = []
        for ci in range(cols):
            u = ci / (cols - 1)
            ang = 0.5 * math.pi + (u - 0.5) * math.radians(304.0)
            p = _sample_ring_at_angle(ring, ang)
            back_w = max(0.0, math.sin(ang)) ** 2
            p.z = z - 0.0028 * back_w * (u_z ** 0.8)
            row_pts.append(p)
            if ri == 1:
                out = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0)).normalized()
                bot_stitch.append(p + out * 0.0010)
        grid.append(row_pts)

    collar = build_thick_arc_panel(
        "Boot_AnkleCollar_L",
        grid,
        thickness_fn=lambda r, c, nr, nc: 0.0058 if r == nr - 1 else 0.0050,
        closed_u=False,
        col=col,
    )
    collar.data.materials.append(mat_suede)
    assign_box_uv(collar, meters_per_tile=0.12)
    cu.apply_smooth_by_angle(collar, angle_deg=42.0, weighted_normal=False)
    return collar, [bot_stitch]


# ---------------------------------------------------------------------------
# 9. Proud Beveled Achilles Reinforcement Strip & Silky Rear Pull Loop
# ---------------------------------------------------------------------------

def build_achilles_and_pull_loop(
    col: bpy.types.Collection,
    mat_suede: bpy.types.Material,
    mat_nylon: bpy.types.Material,
) -> tuple[bpy.types.Object, bpy.types.Object, list[list[Vector]]]:
    z_rows = [0.096 + (0.203 - 0.096) * (i / 14.0) for i in range(15)]
    col_fracs = [-1.0, -0.82, -0.45, 0.0, 0.45, 0.82, 1.0]
    grid: list[list[Vector]] = []
    sl, sr = [], []
    for ri, z in enumerate(z_rows):
        u_z = ri / (len(z_rows) - 1)
        ring = upper_outer_ring(z, n_verts=64, extra_r=0.0042)
        half_ang = math.radians(15.0 - 2.6 * u_z)
        row_pts = []
        for ci, f in enumerate(col_fracs):
            p = _sample_ring_at_angle(ring, 0.5 * math.pi + f * half_ang)
            if ci in (0, 6) or ri == 0:
                p -= Vector((0.0, 0.0020, 0.0))
            row_pts.append(p)
        grid.append(row_pts)
        sl.append(row_pts[1] + Vector((-0.0002, 0.0002, 0.0)))
        sr.append(row_pts[-2] + Vector((0.0002, 0.0002, 0.0)))

    ach = build_thick_arc_panel(
        "Boot_AchillesStrip_L", grid,
        thickness_fn=lambda r, c, nr, nc: 0.0052 if (0 < r < nr - 1 and 0 < c < nc - 1) else 0.0028,
        closed_u=False, col=col,
    )
    ach.data.materials.append(mat_suede)
    assign_box_uv(ach, meters_per_tile=0.13)
    cu.apply_smooth_by_angle(ach, angle_deg=30.0, weighted_normal=False)

    ctrl = [
        Vector((SHAFT_CX, 0.056, 0.197)),
        Vector((SHAFT_CX, 0.063, 0.207)),
        Vector((SHAFT_CX, 0.070, 0.218)),
        Vector((SHAFT_CX, 0.068, 0.226)),
        Vector((SHAFT_CX, 0.062, 0.228)),
        Vector((SHAFT_CX, 0.056, 0.222)),
        Vector((SHAFT_CX, 0.054, 0.210)),
        Vector((SHAFT_CX, 0.052, 0.199)),
    ]
    loop_pts = sample_spline(ctrl, 24)
    arch_c = Vector((SHAFT_CX, 0.062, 0.212))
    loop_nrms = [Vector((0.0, p.y - arch_c.y, p.z - arch_c.z)).normalized() for p in loop_pts]
    pull_loop = cu.create_strap_along_points(
        "Boot_HeelPullLoop_L", loop_pts, loop_nrms, width=0.013, thickness=0.0028, bevel_segments=1, col=col
    )
    pull_loop.data.materials.append(mat_nylon)
    assign_box_uv(pull_loop, meters_per_tile=0.08)
    cu.apply_smooth_by_angle(pull_loop, angle_deg=55.0, weighted_normal=False)
    return ach, pull_loop, [sl, sr]


# ---------------------------------------------------------------------------
# 10. Modeled Dark Gunmetal Eyelets (5 pairs) & Speed-Hooks (3 pairs) = 8 pairs
# ---------------------------------------------------------------------------

def _create_eyelet_bmesh(
    bm: bmesh.types.BMesh,
    pos: Vector,
    normal: Vector,
    r_out: float = 0.0038,
    r_in: float = 0.0019,
    height: float = 0.0019,
    segs: int = 12,
) -> None:
    n = normal.normalized()
    xf = Matrix.Translation(pos + n * 0.0002) @ n.to_track_quat("Z", "X").to_matrix().to_4x4()
    prof = [
        (r_out, -0.0006),
        (r_out, height * 0.55),
        (r_out * 0.86 + r_in * 0.14, height),
        (r_in * 0.85 + r_out * 0.15, height),
        (r_in, height * 0.55),
        (r_in, -0.0006),
    ]
    rings = [
        [bm.verts.new(xf @ Vector((rad * math.cos(2.0 * math.pi * k / segs), rad * math.sin(2.0 * math.pi * k / segs), z))) for rad, z in prof]
        for k in range(segs)
    ]
    np_len = len(prof)
    for k in range(segs):
        nk = (k + 1) % segs
        for pi in range(np_len):
            npi = (pi + 1) % np_len
            bm.faces.new((rings[k][pi], rings[nk][pi], rings[nk][npi], rings[k][npi]))


def _create_speed_hook_bmesh(bm: bmesh.types.BMesh, pos: Vector, normal: Vector, is_lat: bool) -> None:
    n = normal.normalized()
    up = Vector((0.0, 0.0, 1.0))
    right = up.cross(n).normalized()
    up_o = n.cross(right).normalized()
    xf = Matrix((
        (right.x, up_o.x, n.x, pos.x),
        (right.y, up_o.y, n.y, pos.y),
        (right.z, up_o.z, n.z, pos.z),
        (0.0, 0.0, 0.0, 1.0),
    ))
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=10,
        radius1=0.0039, radius2=0.0037, depth=0.0019,
        matrix=xf @ Matrix.Translation((0.0, 0.0, 0.0008)),
    )
    hs = -1.0 if is_lat else 1.0
    spine = [
        Vector((-hs * 0.0014, 0.0, 0.0012)),
        Vector((hs * 0.0005, 0.0, 0.0040)),
        Vector((hs * 0.0030, 0.0, 0.0054)),
        Vector((hs * 0.0050, 0.0, 0.0044)),
        Vector((hs * 0.0052, 0.0, 0.0022)),
    ]
    hw, ht = 0.0023, 0.0011
    rings = []
    for i, sp in enumerate(spine):
        t = ((spine[min(len(spine) - 1, i + 1)] - spine[max(0, i - 1)])).normalized()
        nr = Vector((0.0, 1.0, 0.0)).cross(t).normalized()
        prof = [Vector((0, -hw, 0)) - nr * ht, Vector((0, hw, 0)) - nr * ht, Vector((0, hw, 0)) + nr * ht, Vector((0, -hw, 0)) + nr * ht]
        rings.append([bm.verts.new(xf @ (sp + pv)) for pv in prof])
    for r0, r1 in zip(rings[:-1], rings[1:]):
        for k in range(4):
            nk = (k + 1) % 4
            bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])


def build_eyelets_and_hooks(col: bpy.types.Collection, stations: list[dict], mat_metal: bpy.types.Material) -> bpy.types.Object:
    bm = bmesh.new()
    for st in stations:
        for key in ("med", "lat"):
            if st["is_hook"]:
                _create_speed_hook_bmesh(bm, st[key]["pos"], st[key]["normal"], is_lat=(key == "lat"))
            else:
                _create_eyelet_bmesh(bm, st[key]["pos"], st[key]["normal"])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Boot_Hardware_L")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Boot_Hardware_L", mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat_metal)
    assign_box_uv(obj, meters_per_tile=0.05)
    cu.apply_smooth_by_angle(obj, angle_deg=44.0, weighted_normal=False)
    return obj


# ---------------------------------------------------------------------------
# 11. True 3D Braided Brown-Taupe Laces + Double-Loop Bow + Hanging Aglets
# ---------------------------------------------------------------------------

def _lace_span_points(
    p0: Vector, p1: Vector, z0: float, z1: float,
    sample_tongue: Callable[[float, float], Vector],
    over_bias_m: float = 0.0022, samples: int = 10,
) -> list[Vector]:
    pts: list[Vector] = []
    for i in range(samples):
        u = i / (samples - 1)
        p_lin = p0.lerp(p1, u)
        if i == 0 or i == samples - 1:
            pts.append(p_lin)
            continue
        f_lat = -1.0 + 2.0 * u if p0.x < p1.x else 1.0 - 2.0 * u
        t_surf = sample_tongue(z0 * (1.0 - u) + z1 * u, f_lat)
        out_dir = Vector((t_surf.x - SHAFT_CX, t_surf.y - SHAFT_CY, 0.0)).normalized()
        pt = t_surf + out_dir * (0.0036 + over_bias_m * math.sin(u * math.pi))
        pt.z = p_lin.z
        pts.append(p_lin.lerp(pt, math.sin(u * math.pi) ** 0.55))
    return pts


def build_laces_and_aglets(
    col: bpy.types.Collection,
    stations: list[dict],
    sample_tongue: Callable[[float, float], Vector],
    mat_lace: bpy.types.Material,
    mat_metal: bpy.types.Material,
) -> tuple[bpy.types.Object, bpy.types.Object]:
    lace_r = 0.00190
    lace_objs: list[bpy.types.Object] = []

    def _entry_pt(st: dict, key: str) -> Vector:
        off = 0.0035 if st["is_hook"] else 0.0018
        return st[key]["pos"] + st[key]["normal"] * off

    s0 = stations[0]
    lace_objs.append(build_uv_tube(
        "Boot_LaceBar_L",
        _lace_span_points(_entry_pt(s0, "med"), _entry_pt(s0, "lat"), s0["z"], s0["z"], sample_tongue, 0.0018),
        radius=lace_r, sides=10, u_scale=1.0, v_scale=28.0, col=col,
    ))
    for i in range(len(stations) - 1):
        sa, sb = stations[i], stations[i + 1]
        over_a = 0.0030 if (i % 2 == 0) else 0.0002
        over_b = 0.0002 if (i % 2 == 0) else 0.0030
        lace_objs.append(build_uv_tube(
            f"Boot_LaceXA_{i}_L",
            _lace_span_points(_entry_pt(sa, "med"), _entry_pt(sb, "lat"), sa["z"], sb["z"], sample_tongue, over_a),
            radius=lace_r, sides=10, u_scale=1.0, v_scale=28.0, col=col,
        ))
        lace_objs.append(build_uv_tube(
            f"Boot_LaceXB_{i}_L",
            _lace_span_points(_entry_pt(sa, "lat"), _entry_pt(sb, "med"), sa["z"], sb["z"], sample_tongue, over_b),
            radius=lace_r, sides=10, u_scale=1.0, v_scale=28.0, col=col,
        ))

    st = stations[-1]
    t_mid = sample_tongue(st["z"] + 0.001, 0.0)
    out_mid = Vector((t_mid.x - SHAFT_CX, t_mid.y - SHAFT_CY, 0.0)).normalized()
    side_mid = Vector((out_mid.y, -out_mid.x, 0.0)).normalized()
    knot_pos = t_mid + out_mid * 0.0064
    knot_pos.z = st["z"] + 0.0005  # Tucked cleanly below collar rim Z=0.218!

    for key in ("med", "lat"):
        pe = _entry_pt(st, key)
        lace_objs.append(build_uv_tube(
            f"Boot_LaceTop_{key}_L", [pe, pe.lerp(knot_pos, 0.5) + out_mid * 0.0018, knot_pos],
            radius=lace_r, sides=10, u_scale=1.0, v_scale=28.0, col=col,
        ))

    for off_z in (-0.0010, 0.0012):
        k_pts = [
            knot_pos + side_mid * (math.cos(2.0 * math.pi * k / 12.0) * 0.0038)
                     + out_mid * (math.sin(2.0 * math.pi * k / 12.0) * 0.0032)
                     + Vector((0.0, 0.0, off_z + 0.0010 * math.sin(2.0 * math.pi * k / 12.0)))
            for k in range(13)
        ]
        lace_objs.append(build_uv_tube("Boot_LaceKnot_L", k_pts, radius=0.00195, sides=8, u_scale=1.0, v_scale=28.0, col=col))

    for sgn, lname in ((-1.0, "Med"), (1.0, "Lat")):
        loop_p = [
            knot_pos
            + side_mid * (sgn * (0.003 + 0.023 * math.sin((k / 16.0) * math.pi) ** 0.85))
            + out_mid * (0.0030 + 0.0046 * math.sin((k / 16.0) * math.pi) - 0.004 * (sgn * 0.023 * math.sin((k / 16.0) * math.pi)) ** 2 * 16.0)
            + Vector((0.0, 0.0, 0.0035 * math.sin((k / 16.0) * math.pi * 2.0) - 0.008 * math.sin((k / 16.0) * math.pi) ** 1.4))
            for k in range(17)
        ]
        lace_objs.append(build_uv_tube(f"Boot_LaceBow_{lname}_L", loop_p, radius=lace_r * 0.94, sides=10, u_scale=1.0, v_scale=28.0, col=col))

    aglet_objs = []
    for sgn, lname in ((-1.0, "Med"), (1.0, "Lat")):
        tail_pts = [
            knot_pos
            + side_mid * (sgn * (0.004 + 0.014 * (k / 9.0) + 0.0035 * math.sin((k / 9.0) * math.pi)))
            + out_mid * (0.0054 + 0.0042 * math.sin((k / 9.0) * math.pi))
            + Vector((0.0, 0.0, -0.045 * (k / 9.0) - 0.004 * (k / 9.0) ** 2))
            for k in range(10)
        ]
        lace_objs.append(build_uv_tube(f"Boot_LaceTail_{lname}_L", tail_pts[:-1], radius=lace_r * 0.90, sides=8, u_scale=1.0, v_scale=28.0, col=col))
        ag_dir = (tail_pts[-1] - tail_pts[-2]).normalized()
        aglet_objs.append(build_uv_tube(
            f"Boot_Aglet_{lname}_L", [tail_pts[-2] - ag_dir * 0.002, tail_pts[-1] + ag_dir * 0.002],
            radius=[0.00200, 0.00180], sides=8, u_scale=1.0, v_scale=4.0, col=col,
        ))

    laces = cu.join_objects(lace_objs, "Boot_Laces_L")
    laces.data.materials.append(mat_lace)
    cu.apply_smooth_by_angle(laces, angle_deg=60.0, weighted_normal=False)

    aglets = cu.join_objects(aglet_objs, "Boot_Aglets_L")
    aglets.data.materials.append(mat_metal)
    cu.apply_smooth_by_angle(aglets, angle_deg=45.0, weighted_normal=False)
    return laces, aglets


# ---------------------------------------------------------------------------
# 12. Continuous Raised Double Saddle-Stitch Lines + Dead-Flat Welt Ring
# ---------------------------------------------------------------------------

def build_stitches(col: bpy.types.Collection, stitch_paths: list[list[Vector]], mat_stitch: bpy.types.Material) -> bpy.types.Object:
    objs = []
    welt_pts = []
    for i in range(64):
        ang = (2.0 * math.pi * i) / 64
        x, y = footplan_xy(ang, y_min=Y_TOE + 0.001, y_max=Y_HEEL - 0.001, extra_r=0.0030)
        if y >= 0.006:
            u = min(1.0, (y - 0.006) / 0.058)
            z = 0.0320 + 0.0020 * (u * u * (3.0 - 2.0 * u))
        elif y >= -0.056:
            u = (y + 0.056) / 0.062
            z = 0.0316 + 0.0004 * u
        else:
            rock = 0.0030 * min(1.0, (-0.184 - y) / 0.028) ** 1.55 if y < -0.184 else 0.0
            z = 0.0316 + rock
        welt_pts.append(Vector((x, y, z)))
    welt_pts.append(welt_pts[0])

    for i, path in enumerate(stitch_paths + [welt_pts]):
        if len(path) < 2:
            continue
        mid_p = sum(path, Vector()) / len(path)
        n = Vector((mid_p.x - SHAFT_CX, mid_p.y - SHAFT_CY, 0.14)).normalized()
        objs.append(cu.create_stitch_line(f"Boot_St_{i}_L", path, n, stitch_len=0.0042, gap_len=0.0025, thread_radius=0.00072, col=col))

    merged = cu.join_objects(objs, "Boot_Stitches_L")
    merged.data.materials.append(mat_stitch)
    assign_box_uv(merged, meters_per_tile=0.08)
    cu.apply_smooth_by_angle(merged, angle_deg=45.0, weighted_normal=False)
    return merged


# ---------------------------------------------------------------------------
# Exact Mirror L -> R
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
        ang = 26.0 if new_name.startswith("Boot_Outsole") else 42.0
        cu.apply_smooth_by_angle(ro, angle_deg=ang, weighted_normal=False)
        right_objs.append(ro)
    return right_objs


# ---------------------------------------------------------------------------
# Strict Bare-Foot Containment Audit (Radial Slice + Live BVHTree Check!)
# ---------------------------------------------------------------------------

def audit_against_base_body(upper_world_l: bpy.types.Object | None = None) -> dict:
    from mathutils.bvhtree import BVHTree

    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (df, dt):
        dt.objects = ["Clara_BaseBody"] if "Clara_BaseBody" in df.objects else []
    bb = dt.objects[0] if dt.objects else None
    if bb is None:
        return {"skipped": "Clara_BaseBody_not_found"}

    bpy.context.scene.collection.objects.link(bb)
    try:
        mw = bb.matrix_world
        foot_pts = [mw @ v.co for v in bb.data.vertices if (mw @ v.co).x > 0.02 and (mw @ v.co).z < 0.214]
        m_inv = boot_matrix_left().inverted()
        poke_count = 0
        worst_poke_mm = 0.0
        worst_loc = None
        min_clearance_mm = 999.0

        bvh_poke_count = 0
        bvh_worst_mm = 0.0
        bvh_worst_loc = None
        deps = bpy.context.evaluated_depsgraph_get()
        bvh = BVHTree.FromObject(upper_world_l, deps) if upper_world_l is not None else None

        for p in foot_pts:
            lp = m_inv @ p
            if lp.z < 0.030 or lp.z > 0.211:
                continue
            yf = _upper_y_front(lp.z)
            yb = _upper_y_back(lp.z)
            cy = 0.5 * (yf + yb)
            ring = upper_outer_ring(lp.z, n_verts=64, extra_r=0.0)
            ang = math.atan2(lp.y - cy, lp.x - SHAFT_CX)
            p_out = _sample_ring_at_angle(ring, ang)
            ctr = Vector((SHAFT_CX, cy, lp.z))
            r_foot = (Vector((lp.x, lp.y, lp.z)) - ctr).length
            r_boot = (p_out - ctr).length
            clr_mm = (r_boot - r_foot) * 1000.0
            if clr_mm < min_clearance_mm:
                min_clearance_mm = clr_mm
            if r_foot > r_boot - 0.0015:
                poke_count += 1
                diff = (r_foot - r_boot) * 1000.0
                if diff > worst_poke_mm:
                    worst_poke_mm = diff
                    worst_loc = [round(lp.x, 4), round(lp.y, 4), round(lp.z, 4)]

            if bvh is not None and lp.z >= 0.044:
                c_world = boot_matrix_left() @ ctr
                ray_d = p - c_world
                d_len = ray_d.length
                if d_len > 1e-5:
                    p_far = c_world + (ray_d / d_len) * (d_len + 0.08)
                    h2_loc, _h2_nrm, _h2_idx, _h2_dist = bvh.ray_cast(p_far, -(ray_d / d_len), 0.14)
                    if h2_loc is not None:
                        outer_dist = (h2_loc - c_world).length
                        if d_len > outer_dist - 0.0010:
                            bvh_poke_count += 1
                            bdiff = (d_len - outer_dist) * 1000.0
                            if bdiff > bvh_worst_mm:
                                bvh_worst_mm = bdiff
                                bvh_worst_loc = [round(lp.x, 4), round(lp.y, 4), round(lp.z, 4)]

        return {
            "left_foot_verts_checked": len(foot_pts),
            "left_bare_min_z_m": round(min(p.z for p in foot_pts), 5),
            "outer_shell_poke_verts": poke_count,
            "worst_poke_mm": round(worst_poke_mm, 2),
            "worst_local_pt": worst_loc,
            "min_radial_clearance_mm": round(min_clearance_mm, 2),
            "bvh_outer_poke_verts": bvh_poke_count,
            "bvh_worst_poke_mm": round(bvh_worst_mm, 2),
            "bvh_worst_local_pt": bvh_worst_loc,
        }
    finally:
        mesh = bb.data
        bpy.data.objects.remove(bb, do_unlink=True)
        bpy.data.meshes.remove(mesh, do_unlink=True)


# ---------------------------------------------------------------------------
# Main Build Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    cu.reset_scene(enable_extensions=False)
    col = cu.ensure_collection("PART_COMBAT_BOOTS")
    mats = create_boot_materials()

    outsole_l = build_outsole(col, mats["rubber"])
    midsole_l = build_midsole(col, mats["midsole"])
    upper_l = build_upper_main(col, mats["nylon"])
    toecap_l, s_toe = build_toe_cap(col, mats["suede"])
    heel_l, s_heel = build_heel_counter(col, mats["suede"])
    eyestays_l, stations, s_eye = build_eyestays(col, mats["suede"])
    tongue_l, sample_tongue = build_tongue(col, mats["nylon"], mats["suede"])
    collar_l, s_col = build_ankle_collar(col, mats["suede"])
    ach_l, pull_loop_l, s_ach = build_achilles_and_pull_loop(col, mats["suede"], mats["nylon"])
    hardware_l = build_eyelets_and_hooks(col, stations, mats["metal"])
    laces_l, aglets_l = build_laces_and_aglets(col, stations, sample_tongue, mats["lace"], mats["metal"])
    stitches_l = build_stitches(col, s_toe + s_heel + s_eye + s_ach + s_col, mats["stitch"])

    left_objs = [
        outsole_l, midsole_l, upper_l, toecap_l, heel_l,
        *eyestays_l, tongue_l, collar_l, ach_l, pull_loop_l,
        hardware_l, laces_l, aglets_l, stitches_l,
    ]

    # Bake exact world placement directly into verts (clean scale=(1,1,1), rot=(0,0,0))
    m_left = boot_matrix_left()
    for o in left_objs:
        o.data.transform(m_left)
        o.matrix_world = Matrix.Identity(4)
        o.data.update()

    # Clamp outsole dead-flat onto Z = 0.000000 m datum
    z_min_l = min(v.co.z for v in outsole_l.data.vertices)
    if abs(z_min_l) > 1e-6:
        for o in left_objs:
            for v in o.data.vertices:
                v.co.z -= z_min_l
            o.data.update()

    # Mirror L -> R cleanly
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
            "verts": st["verts"], "polys": st["polys"],
            "non_manifold": nm, "zero_area": zf, "loose": lv, "max_gon": mg,
        }

    # Verify DEAD-FLAT Z = 0.000000 m across BOTH heel & forefoot lug contact faces
    outsole_r = [o for o in right_objs if o.name == "Boot_Outsole_R"][0]
    ground_audit = {}
    for side, os_obj in (("left", outsole_l), ("right", outsole_r)):
        zs = [v.co.z for v in os_obj.data.vertices]
        flat_heel = [v.co.z for v in os_obj.data.vertices if v.co.y > 0.02 and v.co.z < 0.0002]
        flat_ff = [v.co.z for v in os_obj.data.vertices if v.co.y < -0.04 and v.co.z < 0.0002]
        ground_audit[side] = {
            "min_z_m": round(min(zs), 6),
            "heel_flat_verts": len(flat_heel),
            "heel_z_max_err_m": round(max((abs(z) for z in flat_heel), default=0.0), 6),
            "forefoot_flat_verts": len(flat_ff),
            "forefoot_z_max_err_m": round(max((abs(z) for z in flat_ff), default=0.0), 6),
        }

    clearance = audit_against_base_body(upper_l)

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

    collar_l_pts = [v.co for v in collar_l.data.vertices if v.co.z > 0.205]
    collar_cx = 0.5 * (min(p.x for p in collar_l_pts) + max(p.x for p in collar_l_pts))
    collar_cy = 0.5 * (min(p.y for p in collar_l_pts) + max(p.y for p in collar_l_pts))
    collar_top = max(p.z for p in collar_l_pts)
    outer_rx = 0.5 * (max(p.x for p in collar_l_pts) - min(p.x for p in collar_l_pts))
    outer_ry = 0.5 * (max(p.y for p in collar_l_pts) - min(p.y for p in collar_l_pts))
    collar_inner_rx = outer_rx - 0.0068
    collar_inner_ry = outer_ry - 0.0072

    # Verify aglets stay cleanly below collar rim
    aglet_max_z = max(v.co.z for v in aglets_l.data.vertices)
    lace_max_z = max(v.co.z for v in laces_l.data.vertices)

    metadata = {
        "asset": "Dr. Clara 'Catalyst' Reyes — 8-Inch Flat Earthy Brown Suede Combat Boots (L/R)",
        "collection": "PART_COMBAT_BOOTS",
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "datums_m": {
            "sole_z": 0.0,
            "bare_sole_z_ref": 0.030,
            "ankle_z_ref": 0.10862,
            "heel_stack_m": 0.0325,
            "ball_stack_m": 0.0300,
            "lug_depth_m": LUG_DEPTH,
            "collar_z": round(collar_top, 5),
            "pull_loop_apex_z": round(max(v.co.z for v in pull_loop_l.data.vertices), 5),
            "collar_center_L": [round(collar_cx, 5), round(collar_cy, 5), round(collar_top, 5)],
            "collar_center_R": [round(-collar_cx, 5), round(collar_cy, 5), round(collar_top, 5)],
            "collar_outer_rx": round(outer_rx, 5),
            "collar_outer_ry": round(outer_ry, 5),
            "collar_inner_rx": round(collar_inner_rx, 5),
            "collar_inner_ry": round(collar_inner_ry, 5),
            "collar_center_left_m": [round(collar_cx, 5), round(collar_cy, 5), round(collar_top, 5)],
            "collar_center_right_m": [round(-collar_cx, 5), round(collar_cy, 5), round(collar_top, 5)],
            "collar_outer_radius_x_m": round(outer_rx, 5),
            "collar_outer_radius_y_m": round(outer_ry, 5),
            "collar_inner_radius_x_m": round(collar_inner_rx, 5),
            "collar_inner_radius_y_m": round(collar_inner_ry, 5),
            "stance_yaw_deg_left": STANCE_YAW_DEG_L,
            "stance_yaw_deg_right": -STANCE_YAW_DEG_L,
        },
        "lacing_spec": {
            "lower_eyelet_pairs": 5,
            "upper_speed_hook_pairs": 3,
            "total_station_pairs": 8,
            "lace_diameter_mm": 3.8,
            "lace_max_z_m": round(lace_max_z, 5),
            "aglet_max_z_m": round(aglet_max_z, 5),
            "tucked_below_collar_rim": aglet_max_z < collar_top and lace_max_z < collar_top,
            "knot_style": "double_loop_bow_with_metal_aglets",
        },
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
    print(f"[build_combat_boots] Saved {OUT_BLEND}")
    print(f"[build_combat_boots] Counts: {json.dumps(metadata['counts'])}")
    print(f"[build_combat_boots] Ground audit: {json.dumps(ground_audit)}")
    print(f"[build_combat_boots] Clearance: {json.dumps(clearance)}")
    print(f"[build_combat_boots] Lacing: {json.dumps(metadata['lacing_spec'])}")
    print(f"[build_combat_boots] Datums: {json.dumps(metadata['datums_m'])}")


if __name__ == "__main__":
    main()
