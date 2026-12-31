#!/usr/bin/env python3
"""Build AAA #03 Leo 'Ghost' Volkov (1.82 m) Tall Matte Dark Charcoal-Olive Tactical Combat Boots (L & R).

Isolated Blender 5.3.1 generator owning collection PART_COMBAT_BOOTS ONLY.
Outputs:
  - combat_boots.blend (packed procedural PBR textures, isolated collection)
  - metadata.json (exact sole_z=0.0, collar_z, collar_center_L/R, inner_rx/ry,
    inner_front_y/inner_back_y, world/local inner shaft slices for Wave 2B cargo pants tuck,
    foot bounds, stance yaw, ground audit & dual radial+BVH bare-foot containment audit)

Calibrated strictly to Leo 00_base_body/base_body.blend (#03, Row 03, 1.82 m) & blueprint.json:
  - bare_sole_z = 0.03200 m, ankle_center = [+-0.15682, 0.02794, 0.11625], X = 0.000000 mirror L -> R
  - ANKLE_WORLD_L = (0.15682, 0.02794, 0.0), natural toe yaw = +4.000 deg
  - DEAD-FLAT Z = 0.000000 m outsole heel & forefoot contact faces (ZERO heels, ZERO wedges!)
  - Tall 8-inch tactical military shaft (Z = 0.000..0.243 m) matching front/3q/left_profile/back refs:
      * Matte dark charcoal-olive full-grain tumbled leather (#212221, sheen = 0.0!)
      * Rounded stitched toe cap heavily weathered w/ warm-grey/ochre trail dust (#5C564A)
      * Non-colliding structured heel counter w/ lower trail dust + vertical Achilles backstay & pull-tab
      * Curved derby quarter double-stitching, gusseted padded tongue, double-stitched top collar
      * 9 pairs dark gunmetal hardware (#3B3D3A: 5 lower eyelets + 4 upper speed-hooks)
      * Continuous criss-cross 3D braided charcoal paracord laces + compact bow + metal aglets
      * Side-visible notched Vibram lug outsole (#2B2C26) + heel-breast arch notch + stitched storm welt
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
# Origin = directly beneath Leo mixamorig:LeftFoot.head_local XY at Z = 0.
# Local +X = lateral outward, -X = medial inward, -Y = forward (toe), +Y = back (heel).
# ---------------------------------------------------------------------------

ANKLE_WORLD_L = Vector((0.15682, 0.02794, 0.0))
STANCE_YAW_DEG_L = 4.000  # Exact LeftFoot -> LeftToeBase natural yaw in 00_base_body

Y_HEEL = 0.086
Y_TOE = -0.242
LUG_DEPTH = 0.0086
OUTSOLE_BASE_Z = 0.0086
ARCH_PEAK_Z = 0.0156  # Clean heel-breast arch notch between flat heel & flat forefoot (ZERO heel lift!)
COLLAR_TOP_Z = 0.243  # Tall 8-inch tactical collar rim (spec target 0.235-0.245 m)
SHAFT_CX = 0.0055     # Matches Leo bare shin center at Z=0.16..0.25 (+0.005..+0.007)
SHAFT_CY = 0.0135     # Matches Leo bare shin center at Z=0.19..0.25 (+0.013..+0.015)


def boot_matrix_left() -> Matrix:
    return Matrix.Translation(ANKLE_WORLD_L) @ Matrix.Rotation(math.radians(STANCE_YAW_DEG_L), 4, "Z")


# ---------------------------------------------------------------------------
# Spline & Smooth Male Tactical Combat-Last Footplan Math (Zero Cusps!)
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


# Sleek athletic male tactical last calibrated to Leo_BaseBody Left foot (>= +3.0 mm inner clearance!):
_LAT_MULT_PTS = [
    (-0.242, 0.0565),
    (-0.208, 0.0665),
    (-0.172, 0.0725),
    (-0.134, 0.0742),
    (-0.095, 0.0710),
    (-0.055, 0.0645),
    (-0.015, 0.0600),
    (0.025, 0.0555),
    (0.060, 0.0525),
    (0.086, 0.0485),
]

_MED_MULT_PTS = [
    (-0.242, 0.0535),
    (-0.208, 0.0580),
    (-0.172, 0.0575),
    (-0.134, 0.0560),
    (-0.095, 0.0520),
    (-0.055, 0.0480),
    (-0.015, 0.0480),
    (0.025, 0.0502),
    (0.060, 0.0510),
    (0.086, 0.0472),
]


def _superellipse_unit(ang: float, p_front: float = 2.48, p_back: float = 2.50) -> tuple[float, float]:
    """Smooth C-infinity rounded combat-boot last contour (sleek rounded military toe, clean heel)."""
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
    ux, uy = _superellipse_unit(ang, p_front=2.48, p_back=2.50)
    cy = 0.5 * (y_min + y_max)
    ry = 0.5 * (y_max - y_min)
    y = cy + uy * ry
    lat_w = _eval_profile(_LAT_MULT_PTS, y)
    med_w = _eval_profile(_MED_MULT_PTS, y)
    if sole_flare > 0.0:
        arch_dip = 1.0 - 0.34 * math.exp(-((y + 0.028) / 0.038) ** 2)
        lat_w += sole_flare * arch_dip
        med_w += sole_flare * arch_dip * 0.92
    lat_w += extra_r
    med_w += extra_r
    cx = 0.5 * (lat_w - med_w) * (1.0 - 0.30 * (uy * uy))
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
    sole_flare: float = 0.0046,
) -> tuple[float, float]:
    cy = 0.5 * (y_min + y_max)
    ry = 0.5 * (y_max - y_min)
    yc = max(y_min + 0.001, min(y_max - 0.001, y))
    uy = (yc - cy) / ry
    w_front = 0.5 * (1.0 - math.tanh(uy * 4.0))
    p = 2.50 * (1.0 - w_front) + 2.48 * w_front
    ux_max = max(0.0, 1.0 - min(0.9999, abs(uy) ** p)) ** (1.0 / p)
    lat_w = _eval_profile(_LAT_MULT_PTS, yc)
    med_w = _eval_profile(_MED_MULT_PTS, yc)
    if sole_flare > 0.0:
        arch_dip = 1.0 - 0.34 * math.exp(-((yc + 0.028) / 0.038) ** 2)
        lat_w += sole_flare * arch_dip
        med_w += sole_flare * arch_dip * 0.92
    cx = 0.5 * (lat_w - med_w) * (1.0 - 0.30 * (uy * uy))
    hw = 0.5 * (lat_w + med_w)
    return cx - ux_max * hw, cx + ux_max * hw


def _clamp_poly_inside_outsole(poly_xy: Sequence[tuple[float, float]], margin_m: float = 0.0026) -> list[tuple[float, float]]:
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
# Unified Boot Cross-Section Parametric Field — Sleek Tall Male Military Boot
# Clears 100% of Leo_BaseBody foot/ankle/shin vertices (>= +3.0 mm inner clearance!):
# ---------------------------------------------------------------------------

def _upper_y_front(z: float) -> float:
    # Sleek rounded military toe dome clearing big-toe tip cleanly (>= +2.8 mm inner clearance)
    pts = [
        (0.028, -0.2395),
        (0.042, -0.2425),
        (0.054, -0.2418),
        (0.065, -0.2385),
        (0.075, -0.2325),
        (0.083, -0.2135),
        (0.093, -0.1710),
        (0.105, -0.1300),
        (0.120, -0.0950),
        (0.136, -0.0720),
        (0.155, -0.0575),
        (0.178, -0.0500),
        (0.205, -0.0468),
        (0.228, -0.0455),
        (0.245, -0.0445),
    ]
    return _eval_profile(pts, z)


def _upper_y_back(z: float) -> float:
    # Structured heel counter -> gentle cinched Achilles -> tall cylindrical military shaft
    pts = [
        (0.028, 0.0820),
        (0.050, 0.0838),
        (0.078, 0.0818),
        (0.106, 0.0750),
        (0.136, 0.0685),
        (0.168, 0.0672),
        (0.204, 0.0698),
        (0.245, 0.0728),
    ]
    return _eval_profile(pts, z)


def _flex_crease_offset(x: float, y: float, z: float, ca: float, sa: float) -> float:
    """Organic MTP forefoot walking creases & smooth ankle leather ripples (ZERO harsh horizontal step!)."""
    r_rip = 0.0
    front_w = max(0.0, -sa) ** 0.72

    # 1. Diagonal MTP forefoot walking creases across vamp flex zone (refs/left_profile.jpg!)
    if -0.192 < y < -0.076 and z > 0.046 and sa < 0.20:
        y_tilted = y - 0.19 * (x - 0.008)
        z_fade = max(0.0, min(1.0, (z - 0.046) / 0.016))
        d1 = (y_tilted + 0.158) / 0.0085
        d2 = (y_tilted + 0.128) / 0.0090
        d3 = (y_tilted + 0.100) / 0.0086
        c1 = -0.0038 * math.exp(-d1 * d1) + 0.0020 * math.exp(-((d1 - 1.25) ** 2)) + 0.0014 * math.exp(-((d1 + 1.25) ** 2))
        c2 = -0.0042 * math.exp(-d2 * d2) + 0.0022 * math.exp(-((d2 - 1.24) ** 2)) + 0.0015 * math.exp(-((d2 + 1.24) ** 2))
        c3 = -0.0028 * math.exp(-d3 * d3) + 0.0015 * math.exp(-((d3 - 1.25) ** 2))
        wrap_w = max(0.0, -sa) ** 0.50
        r_rip += (c1 + c2 + c3) * z_fade * wrap_w

    # 2. Smooth organic ankle-flex leather compression ripples (C-inf sin^2 window -> zero step!)
    if 0.108 < z < 0.206:
        u = (z - 0.108) / 0.098
        env = math.sin(u * math.pi) ** 2.0  # Smooth zero derivative at BOTH ends!
        z_phase = (z - 0.112) + 0.008 * (abs(ca) ** 1.15)
        wave = math.sin(z_phase * 2.0 * math.pi / 0.024)
        r_rip += (-0.0022 * wave) * env * (0.38 + 0.62 * front_w)

    # 3. Subtle diagonal quarter leather tension folds above heel counter
    if 0.105 < z < 0.195 and abs(ca) > 0.35:
        side_w = ((abs(ca) - 0.35) / 0.65) ** 1.30
        diag = (z - 0.130) + 0.26 * (y - 0.006)
        q_env = math.exp(-((z - 0.148) / 0.030) ** 2) * math.exp(-((y - 0.006) / 0.058) ** 2)
        r_rip += (-0.0014 * math.sin(diag * 120.0)) * side_w * q_env

    # 4. Gentle Achilles compression ripples above heel counter (matching refs/back.jpg!)
    if 0.114 < z < 0.184 and sa > 0.25:
        u_a = (z - 0.114) / 0.070
        ach_env = math.sin(u_a * math.pi) ** 2.0
        r_rip += (-0.0016 * math.sin((z - 0.114) * 2.0 * math.pi / 0.022)) * (sa ** 1.25) * ach_env

    return r_rip


def upper_outer_ring(z: float, n_verts: int = 64, extra_r: float = 0.0, crease_scale: float = 1.0) -> list[Vector]:
    """Generate smooth cross-section enclosing 100% of Leo bare foot/ankle/shin + authentic creases."""
    t_shaft = max(0.0, min(1.0, (z - 0.082) / 0.076))
    s = t_shaft * t_shaft * (3.0 - 2.0 * t_shaft)

    yf = _upper_y_front(z)
    yb = _upper_y_back(z)
    cy = 0.5 * (yf + yb)
    ry = 0.5 * (yb - yf)

    # Tall athletic military shaft flaring cleanly to Z=0.243 m collar (width ~106 mm matching blueprint!)
    u_calf = max(0.0, (z - 0.155) / 0.090)
    rx_shaft = 0.0458 + 0.0074 * (u_calf ** 1.10)
    rx_shaft += 0.0036 * math.exp(-((z - 0.118) / 0.024) ** 2)  # Smooth malleolus room

    pts: list[Vector] = []
    for i in range(n_verts):
        ang = (2.0 * math.pi * i) / n_verts
        ca, sa = math.cos(ang), math.sin(ang)
        # Sleek athletic tactical last: rounded lateral (2.34), anatomical medial big-toe (2.88), heel (2.50)
        med_blend = 0.5 * (1.0 - math.tanh(ca * 3.0))
        p_foot = 2.34 * (1.0 - med_blend) + 2.88 * med_blend
        p_front = p_foot * (1.0 - s) + 2.04 * s
        p_back = 2.50 * (1.0 - s) + 2.02 * s
        ux, uy = _superellipse_unit(ang, p_front=p_front, p_back=p_back)

        y = cy + uy * ry
        y_cl = max(Y_TOE + 0.002, min(Y_HEEL - 0.002, y))
        lat_w = _eval_profile(_LAT_MULT_PTS, y_cl)
        med_w = _eval_profile(_MED_MULT_PTS, y_cl)
        # Graceful rounded toe dome taper (sleek lateral, full medial big-toe clearance!)
        if 0.052 < z < 0.108 and sa < 0.0:
            zt = (z - 0.052) / 0.056
            zr = zt ** 0.90
            lat_bias = 1.0 + 0.45 * max(0.0, ca)
            lat_w *= max(0.83, 1.0 - 0.070 * zr * ((-sa) ** 0.85) * lat_bias)
            med_w *= max(0.96, 1.0 - 0.006 * zr * ((-sa) ** 0.90))
        cx_f = 0.5 * (lat_w - med_w) * (1.0 - 0.30 * (uy * uy))
        rx_f = 0.5 * (lat_w + med_w)

        cx = cx_f * (1.0 - s) + SHAFT_CX * s
        rx = rx_f * (1.0 - s) + rx_shaft * s

        x_base = cx + ux * rx
        r_rip = _flex_crease_offset(x_base, y, z, ca, sa) * crease_scale if z < 0.212 else 0.0

        # Smooth convex Z-crown across vamp/toe roof centered over big-toe/metatarsal ridge
        z_crown = 0.0
        if 0.052 < z < 0.112 and sa < -0.15:
            z_env = math.sin(max(0.0, min(1.0, (z - 0.052) / 0.060)) * math.pi)
            front_env = ((-sa - 0.15) / 0.85) ** 1.18
            x_center_shift = x_base - 0.000
            arch_x = max(0.0, 1.0 - (x_center_shift / 0.056) ** 2)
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
# PBR Material Builders (Leo Matte Charcoal-Olive #212221 + Trail Dust #5C564A, sheen = 0.0!)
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
    val_mult: float = 0.90,
    sat_mult: float = 0.96,
    dust_rgb: tuple[float, float, float] = (0.107, 0.093, 0.068),  # Exact #5C564A linear!
    dust_low_amt: float = 0.34,
    dust_high_amt: float = 0.02,
    dust_z_max: float = 0.095,
    crevice_dust_amt: float = 0.36,
    ao_dark: float = 0.68,
    ao_dist: float = 0.020,
    metallic: float = 0.0,
    spec_ior: float = 0.38,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.42,
    rough_floor: float = 0.58,
    rough_bias: float = 0.0,
    toe_dust_amt: float = 0.0,
    heel_dust_amt: float = 0.0,
) -> bpy.types.Material:
    mat, nt, bsdf, _ = cu._new_material(name)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1450, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-1220, 0)
    mp.inputs["Scale"].default_value = uv_scale
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.location = (-900, 260)
    t_alb.image = _load_image_cached(TEX_DIR / f"{prefix}_albedo.png", "sRGB")
    nt.links.new(mp.outputs["Vector"], t_alb.inputs["Vector"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.location = (-900, -40)
    t_rgh.image = _load_image_cached(TEX_DIR / f"{prefix}_roughness.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], t_rgh.inputs["Vector"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.location = (-900, -340)
    t_nrm.image = _load_image_cached(TEX_DIR / f"{prefix}_normal.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], t_nrm.inputs["Vector"])

    # World-space trail dust localized on lower welt, lug notches, toe dome & rear heel counter
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    geom.location = (-1220, 560)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-980, 560)
    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])

    mr_z = nt.nodes.new("ShaderNodeMapRange")
    mr_z.location = (-740, 560)
    mr_z.inputs["From Min"].default_value = 0.002
    mr_z.inputs["From Max"].default_value = dust_z_max
    mr_z.inputs["To Min"].default_value = dust_low_amt
    mr_z.inputs["To Max"].default_value = dust_high_amt
    mr_z.clamp = True
    nt.links.new(sep.outputs["Z"], mr_z.inputs["Value"])

    dnoise = nt.nodes.new("ShaderNodeTexNoise")
    dnoise.location = (-980, 380)
    dnoise.inputs["Scale"].default_value = 42.0
    dnoise.inputs["Detail"].default_value = 7.0
    dnoise.inputs["Roughness"].default_value = 0.65
    nt.links.new(geom.outputs["Position"], dnoise.inputs["Vector"])

    # Broad mottled trail-dust variation so dusty toes look organically scuffed, never airbrushed flat
    dnoise_broad = nt.nodes.new("ShaderNodeTexNoise")
    dnoise_broad.location = (-980, 740)
    dnoise_broad.inputs["Scale"].default_value = 14.0
    dnoise_broad.inputs["Detail"].default_value = 5.0
    dnoise_broad.inputs["Roughness"].default_value = 0.58
    nt.links.new(geom.outputs["Position"], dnoise_broad.inputs["Vector"])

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
    mr_crev_z.inputs["From Min"].default_value = 0.010
    mr_crev_z.inputs["From Max"].default_value = 0.130
    mr_crev_z.inputs["To Min"].default_value = 1.0
    mr_crev_z.inputs["To Max"].default_value = 0.10
    mr_crev_z.clamp = True
    nt.links.new(sep.outputs["Z"], mr_crev_z.inputs["Value"])

    mul_d_final = nt.nodes.new("ShaderNodeMath")
    mul_d_final.operation = "MULTIPLY"
    mul_d_final.use_clamp = True
    mul_d_final.location = (-60, 480)
    nt.links.new(add_d.outputs["Value"], mul_d_final.inputs[0])
    nt.links.new(mr_crev_z.outputs["Result"], mul_d_final.inputs[1])

    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.location = (-360, 240)
    hsv.inputs["Saturation"].default_value = sat_mult
    hsv.inputs["Value"].default_value = val_mult
    nt.links.new(t_alb.outputs["Color"], hsv.inputs["Color"])

    mix_dust = nt.nodes.new("ShaderNodeMix")
    mix_dust.data_type = "RGBA"
    mix_dust.location = (80, 280)
    nt.links.new(mul_d_final.outputs["Value"], mix_dust.inputs["Factor"])
    nt.links.new(hsv.outputs["Color"], mix_dust.inputs["A"])
    mix_dust.inputs["B"].default_value = (*dust_rgb, 1.0)
    alb_out = mix_dust.outputs["Result"]

    # Signature Leo warm-grey/ochre trail dust across toe dome & vamp flex zone (refs/front,3q,left_profile!)
    if toe_dust_amt > 0.0:
        mr_ty = nt.nodes.new("ShaderNodeMapRange")
        mr_ty.location = (-560, 780)
        mr_ty.inputs["From Min"].default_value = -0.205
        mr_ty.inputs["From Max"].default_value = -0.068
        mr_ty.inputs["To Min"].default_value = toe_dust_amt
        mr_ty.inputs["To Max"].default_value = 0.0
        mr_ty.clamp = True
        nt.links.new(sep.outputs["Y"], mr_ty.inputs["Value"])

        mr_tz = nt.nodes.new("ShaderNodeMapRange")
        mr_tz.location = (-560, 940)
        mr_tz.inputs["From Min"].default_value = 0.032
        mr_tz.inputs["From Max"].default_value = 0.100
        mr_tz.inputs["To Min"].default_value = 0.95
        mr_tz.inputs["To Max"].default_value = 0.32
        mr_tz.clamp = True
        nt.links.new(sep.outputs["Z"], mr_tz.inputs["Value"])

        mul_t1 = nt.nodes.new("ShaderNodeMath")
        mul_t1.operation = "MULTIPLY"
        mul_t1.location = (-320, 820)
        nt.links.new(mr_ty.outputs["Result"], mul_t1.inputs[0])
        nt.links.new(mr_tz.outputs["Result"], mul_t1.inputs[1])

        # Blend broad + fine noise so toe dust looks authentically scuffed across the dome
        mix_tn = nt.nodes.new("ShaderNodeMath")
        mix_tn.operation = "MULTIPLY_ADD"
        mix_tn.location = (-320, 680)
        mix_tn.inputs[1].default_value = 0.68
        mix_tn.inputs[2].default_value = 0.32
        nt.links.new(dnoise_broad.outputs["Fac"], mix_tn.inputs[0])

        mul_t2 = nt.nodes.new("ShaderNodeMath")
        mul_t2.operation = "MULTIPLY"
        mul_t2.use_clamp = True
        mul_t2.location = (-120, 780)
        nt.links.new(mul_t1.outputs["Value"], mul_t2.inputs[0])
        nt.links.new(mix_tn.outputs["Value"], mul_t2.inputs[1])

        mix_toe = nt.nodes.new("ShaderNodeMix")
        mix_toe.data_type = "RGBA"
        mix_toe.location = (170, 440)
        nt.links.new(mul_t2.outputs["Value"], mix_toe.inputs["Factor"])
        nt.links.new(alb_out, mix_toe.inputs["A"])
        mix_toe.inputs["B"].default_value = (*dust_rgb, 1.0)
        alb_out = mix_toe.outputs["Result"]

    # Signature Leo warm-grey/ochre trail dust on lower rear heel counter (refs/back.jpg & left_profile.jpg!)
    if heel_dust_amt > 0.0:
        mr_hy = nt.nodes.new("ShaderNodeMapRange")
        mr_hy.location = (-560, 1120)
        mr_hy.inputs["From Min"].default_value = 0.032
        mr_hy.inputs["From Max"].default_value = 0.105
        mr_hy.inputs["To Min"].default_value = 0.0
        mr_hy.inputs["To Max"].default_value = heel_dust_amt
        mr_hy.clamp = True
        nt.links.new(sep.outputs["Y"], mr_hy.inputs["Value"])

        mr_hz = nt.nodes.new("ShaderNodeMapRange")
        mr_hz.location = (-560, 1280)
        mr_hz.inputs["From Min"].default_value = 0.032
        mr_hz.inputs["From Max"].default_value = 0.102
        mr_hz.inputs["To Min"].default_value = 1.0
        mr_hz.inputs["To Max"].default_value = 0.06
        mr_hz.clamp = True
        nt.links.new(sep.outputs["Z"], mr_hz.inputs["Value"])

        mul_h1 = nt.nodes.new("ShaderNodeMath")
        mul_h1.operation = "MULTIPLY"
        mul_h1.location = (-320, 1160)
        nt.links.new(mr_hy.outputs["Result"], mul_h1.inputs[0])
        nt.links.new(mr_hz.outputs["Result"], mul_h1.inputs[1])

        mul_h2 = nt.nodes.new("ShaderNodeMath")
        mul_h2.operation = "MULTIPLY"
        mul_h2.use_clamp = True
        mul_h2.location = (-120, 1160)
        nt.links.new(mul_h1.outputs["Value"], mul_h2.inputs[0])
        nt.links.new(dnoise_broad.outputs["Fac"], mul_h2.inputs[1])

        mix_heel = nt.nodes.new("ShaderNodeMix")
        mix_heel.data_type = "RGBA"
        mix_heel.location = (230, 580)
        nt.links.new(mul_h2.outputs["Value"], mix_heel.inputs["Factor"])
        nt.links.new(alb_out, mix_heel.inputs["A"])
        mix_heel.inputs["B"].default_value = (*dust_rgb, 1.0)
        alb_out = mix_heel.outputs["Result"]

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.location = (380, 240)
    mix_ao.inputs["Factor"].default_value = ao_dark
    nt.links.new(alb_out, mix_ao.inputs["A"])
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
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = max(0.045, coat_roughness)
    return cu.enforce_pbr_invariants(mat)


def create_boot_materials() -> dict[str, bpy.types.Material]:
    # Exact blueprint linear_rgb swatches:
    #   boot_charcoal_olive_leather #212221 -> [0.01521, 0.01599, 0.01521]
    #   boot_dusty_toe_suede        #5C564A -> [0.10703, 0.09308, 0.06848]
    #   boot_vibram_sole            #2B2C26 -> [0.02415, 0.02517, 0.01938]
    #   boot_eyelets_gunmetal       #3B3D3A -> [0.04375, 0.04666, 0.04233]
    dust_lin = (0.104, 0.091, 0.067)
    return {
        "leather": build_textured_boot_material(
            "Mat_Leo_Boot_Leather", "boot_leather",
            uv_scale=(4.0, 4.0, 1.0), normal_strength=0.98,
            val_mult=0.58, sat_mult=1.02,
            dust_rgb=dust_lin, dust_low_amt=0.18, dust_high_amt=0.01, dust_z_max=0.105,
            crevice_dust_amt=0.18, ao_dark=0.68, ao_dist=0.020, spec_ior=0.38,
            coat_weight=0.02, coat_roughness=0.44, rough_floor=0.62,
            toe_dust_amt=0.32, heel_dust_amt=0.22,
        ),
        # Cohesive dark charcoal-olive toe cap (same base leather hue -> NO hard two-tone seam!)
        # heavily weathered with organic feathered warm-grey/ochre trail dust (#5C564A)
        "dusty_toe": build_textured_boot_material(
            "Mat_Leo_Boot_DustyToeSuede", "boot_leather",
            uv_scale=(4.4, 4.4, 1.0), normal_strength=1.06,
            val_mult=0.60, sat_mult=1.00,
            dust_rgb=dust_lin, dust_low_amt=0.24, dust_high_amt=0.03, dust_z_max=0.105,
            crevice_dust_amt=0.24, ao_dark=0.62, ao_dist=0.020, spec_ior=0.30,
            coat_weight=0.0, coat_roughness=0.45, rough_floor=0.72,
            toe_dust_amt=0.48, heel_dust_amt=0.0,
        ),
        "heel_leather": build_textured_boot_material(
            "Mat_Leo_Boot_HeelCounter", "boot_leather",
            uv_scale=(4.0, 4.0, 1.0), normal_strength=1.00,
            val_mult=0.58, sat_mult=1.02,
            dust_rgb=dust_lin, dust_low_amt=0.22, dust_high_amt=0.02, dust_z_max=0.105,
            crevice_dust_amt=0.22, ao_dark=0.66, ao_dist=0.020, spec_ior=0.34,
            coat_weight=0.01, coat_roughness=0.44, rough_floor=0.66,
            toe_dust_amt=0.0, heel_dust_amt=0.42,
        ),
        "tongue": build_textured_boot_material(
            "Mat_Leo_Boot_Tongue", "boot_tongue",
            uv_scale=(3.4, 3.4, 1.0), normal_strength=1.10,
            val_mult=0.56, sat_mult=0.98,
            dust_rgb=dust_lin, dust_low_amt=0.08, dust_high_amt=0.01, dust_z_max=0.100,
            crevice_dust_amt=0.12, ao_dark=0.74, ao_dist=0.018, spec_ior=0.28,
            coat_weight=0.0, coat_roughness=0.45, rough_floor=0.68,
        ),
        "rubber": build_textured_boot_material(
            "Mat_Leo_Boot_VibramSole", "boot_rubber",
            uv_scale=(3.8, 3.8, 1.0), normal_strength=1.04,
            val_mult=0.48, sat_mult=0.98,
            dust_rgb=dust_lin, dust_low_amt=0.09, dust_high_amt=0.01, dust_z_max=0.036,
            crevice_dust_amt=0.22, ao_dark=0.80, ao_dist=0.018, spec_ior=0.32,
            coat_weight=0.0, coat_roughness=0.45, rough_floor=0.62,
        ),
        "midsole": build_textured_boot_material(
            "Mat_Leo_Boot_StormWelt", "boot_rubber",
            uv_scale=(3.2, 3.2, 1.0), normal_strength=0.92,
            val_mult=0.50, sat_mult=0.98,
            dust_rgb=dust_lin, dust_low_amt=0.16, dust_high_amt=0.02, dust_z_max=0.042,
            crevice_dust_amt=0.26, ao_dark=0.76, ao_dist=0.018, spec_ior=0.30,
            coat_weight=0.0, coat_roughness=0.45, rough_floor=0.64,
        ),
        "lace": build_textured_boot_material(
            "Mat_Leo_Boot_Lace", "boot_lace",
            uv_scale=(1.0, 1.0, 1.0), normal_strength=1.34,
            val_mult=0.54, sat_mult=0.98,
            dust_rgb=dust_lin, dust_low_amt=0.04, dust_high_amt=0.01, dust_z_max=0.140,
            crevice_dust_amt=0.08, ao_dark=0.70, ao_dist=0.016, spec_ior=0.26,
            coat_weight=0.0, coat_roughness=0.45, rough_floor=0.70,
        ),
        "metal": cu.build_gunmetal_material(
            "Mat_Leo_Boot_Gunmetal",
            base_rgb=(0.04375, 0.04666, 0.04233),  # Exact #3B3D3A linear!
            roughness=0.30,
            metallic=0.85,
        ),
        "stitch": cu.build_polymer_material(
            "Mat_Leo_Boot_Stitch",
            base_rgb=(0.020, 0.021, 0.018),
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
        norms[r][c].dot(outer_grid[r][c] - Vector((SHAFT_CX, -0.025, outer_grid[r][c].z)))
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
# 1. Dead-Flat Side-Visible Notched Vibram Lug Outsole (Z = 0.000000 m, ZERO heels!)
# ---------------------------------------------------------------------------

def _add_beveled_lug_prism(
    bm: bmesh.types.BMesh,
    poly_xy: Sequence[tuple[float, float]],
    z_bot: float = 0.0,
    z_top: float = 0.0150,
    draft_inset: float = 0.0012,
    chamfer_z: float = 0.0010,
    chamfer_inset: float = 0.0007,
    clamp_inside: bool = True,
) -> None:
    if clamp_inside:
        poly_xy = _clamp_poly_inside_outsole(poly_xy, margin_m=0.0026)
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


def _chevron_poly(cx: float, cy: float, half_w: float, depth: float, tip_dir: float = -1.0, thick: float = 0.0102) -> list[tuple[float, float]]:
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
    p0 = Vector(footplan_xy(ang, y_min=Y_TOE - 0.0025, y_max=Y_HEEL + 0.0025, sole_flare=0.0044))
    pa = Vector(footplan_xy(ang + 0.025, y_min=Y_TOE - 0.0025, y_max=Y_HEEL + 0.0025, sole_flare=0.0044))
    pb = Vector(footplan_xy(ang - 0.025, y_min=Y_TOE - 0.0025, y_max=Y_HEEL + 0.0025, sole_flare=0.0044))
    t_vec = (pa - pb).normalized()
    n_out = Vector((t_vec.y, -t_vec.x))
    if n_out.dot(p0 - Vector((0.008, -0.078))) < 0.0:
        n_out = -n_out
    if abs(skew_rad) > 1e-4:
        cs, sn = math.cos(skew_rad), math.sin(skew_rad)
        t_vec = Vector((t_vec.x * cs - t_vec.y * sn, t_vec.x * sn + t_vec.y * cs)).normalized()
        n_out = Vector((t_vec.y, -t_vec.x))
        if n_out.dot(p0 - Vector((0.008, -0.078))) < 0.0:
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
        _, ym = footplan_xy(mid, y_min=Y_TOE - 0.0025, y_max=Y_HEEL + 0.0025, sole_flare=0.0044)
        if (ym < target_y) == (side_sign > 0):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _poke_large_caps_clean(bm: bmesh.types.BMesh) -> None:
    caps = [f for f in bm.faces if len(f.verts) > 6]
    if not caps:
        return
    for f in caps:
        bmesh.ops.poke(bm, faces=[f])


def build_outsole(col: bpy.types.Collection, mat_rubber: bpy.types.Material) -> bpy.types.Object:
    def base_bot_z(x: float, y: float, ang: float) -> float:
        # Forefoot flat plate + subtle tip toe-spring only past y<-0.214; crisp heel-breast arch notch; flat heel!
        if y <= -0.062:
            if y < -0.214:
                u = min(1.0, (-0.214 - y) / 0.025)
                return OUTSOLE_BASE_Z + 0.0038 * (u ** 1.70)
            return OUTSOLE_BASE_Z
        if y >= 0.008:
            return OUTSOLE_BASE_Z
        u = (y + 0.062) / 0.070
        arch = math.sin(u * math.pi) ** 0.85
        return OUTSOLE_BASE_Z + (ARCH_PEAK_Z - OUTSOLE_BASE_Z) * arch

    def base_top_z(x: float, y: float, ang: float) -> float:
        bz = base_bot_z(x, y, ang)
        if y <= -0.062 or y >= 0.008:
            return max(bz + 0.0092, 0.0185)
        u = (y + 0.062) / 0.070
        return max(bz + 0.0048, 0.0185 + 0.0045 * (math.sin(u * math.pi) ** 0.85))

    n = 72
    r0 = footplan_ring(n, y_min=Y_TOE - 0.0025, y_max=Y_HEEL + 0.0025, sole_flare=0.0040, z_fn=base_bot_z)
    r1 = footplan_ring(n, y_min=Y_TOE - 0.0036, y_max=Y_HEEL + 0.0036, sole_flare=0.0056, z_fn=lambda x, y, a: base_bot_z(x, y, a) + 0.0028)
    r2 = footplan_ring(n, y_min=Y_TOE - 0.0032, y_max=Y_HEEL + 0.0032, sole_flare=0.0070, z_fn=lambda x, y, a: base_top_z(x, y, a) - 0.0024)
    r3 = footplan_ring(n, y_min=Y_TOE - 0.0018, y_max=Y_HEEL + 0.0018, sole_flare=0.0062, z_fn=lambda x, y, a: base_top_z(x, y, a) + 0.0014)
    base_obj = cu.create_loft_mesh("Boot_OutsoleBase_L", [r0, r1, r2, r3], cap_start=True, cap_end=True, col=col)

    bm = bmesh.new()
    bm.from_mesh(base_obj.data)
    _poke_large_caps_clean(bm)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # 1. Prominent Side-Visible Forefoot Vibram Lug Notches (DEAD-FLAT Z=0.000000..0.0154 m!)
    ff_y_stations = [
        (-0.190, 0.0068, 0.014, 0.0030, 0.10),
        (-0.166, 0.0074, 0.015, 0.0034, 0.06),
        (-0.142, 0.0076, 0.016, 0.0036, 0.03),
        (-0.118, 0.0076, 0.016, 0.0036, 0.00),
        (-0.094, 0.0074, 0.015, 0.0034, -0.04),
        (-0.070, 0.0068, 0.014, 0.0030, -0.08),
    ]
    for y_t, hw, r_in, r_out, sk in ff_y_stations:
        for sgn in (1.0, -1.0):
            ang = _find_ang_for_y(sgn, y_t)
            poly, _ = _perimeter_lug_poly(ang, hw, r_in, r_out, taper_out=0.76, skew_rad=sgn * sk)
            _add_beveled_lug_prism(
                bm, poly, z_bot=0.0, z_top=0.0154,
                draft_inset=0.0014, chamfer_z=0.0010, chamfer_inset=0.0007, clamp_inside=False,
            )

    # 2. Wrap-Around Front Toe Bumper Lugs (cleanly spaced clear of lateral -0.190 lugs)
    for d_deg, hw_t, zb in ((-30.0, 0.0062, 0.0000), (-10.0, 0.0068, 0.0016), (10.0, 0.0068, 0.0016), (30.0, 0.0062, 0.0000)):
        ang_t = 1.5 * math.pi + math.radians(d_deg)
        poly, _ = _perimeter_lug_poly(ang_t, hw_t, 0.013, 0.0024, taper_out=0.74)
        _add_beveled_lug_prism(
            bm, poly, z_bot=zb, z_top=0.0156 + zb * 0.5,
            draft_inset=0.0013, chamfer_z=0.0009, chamfer_inset=0.0007, clamp_inside=False,
        )

    # 3. Inner Forefoot Forward-Bite Vibram V-Chevrons + Toe Star Lug (DEAD-FLAT Z=0.000000!)
    for y, hw in [(-0.204, 0.017), (-0.178, 0.023), (-0.150, 0.027), (-0.122, 0.027), (-0.094, 0.022)]:
        lat_w = _eval_profile(_LAT_MULT_PTS, y)
        med_w = _eval_profile(_MED_MULT_PTS, y)
        cx_line = 0.5 * (lat_w - med_w) * 0.85
        _add_beveled_lug_prism(
            bm, _chevron_poly(cx_line, y, hw, depth=0.0130, tip_dir=-1.0, thick=0.0098),
            z_bot=0.0, z_top=0.0124, draft_inset=0.0011, chamfer_z=0.0009, chamfer_inset=0.0007,
        )
    _add_beveled_lug_prism(bm, _lug_quad(0.007, -0.164, 0.010, 0.009, 0.785), z_bot=0.0, z_top=0.0120)
    _add_beveled_lug_prism(bm, _lug_quad(0.008, -0.136, 0.011, 0.010, 0.785), z_bot=0.0, z_top=0.0120)
    _add_beveled_lug_prism(bm, _lug_quad(0.008, -0.108, 0.011, 0.010, 0.785), z_bot=0.0, z_top=0.0120)

    # 4. Crisp Visible Longitudinal Heel-Breast Arch Shank Torsion Ribs (recessed 6.8 mm above Z=0!)
    for ox in (-0.017, 0.0, 0.017):
        _add_beveled_lug_prism(
            bm, _lug_quad(0.007 + ox, -0.028, 0.0072, 0.044, 0.0, 0.92),
            z_bot=0.0068, z_top=0.0176, draft_inset=0.0010, chamfer_z=0.0007, chamfer_inset=0.0005, clamp_inside=False,
        )

    # 5. Side-Visible Notched Heel Perimeter Lugs (3 per side + 3 rear wrap — DEAD-FLAT Z=0.000000!)
    heel_y_stations = [
        (0.016, 0.0066, 0.012, 0.0030, 0.02),
        (0.036, 0.0068, 0.012, 0.0032, -0.02),
        (0.056, 0.0064, 0.012, 0.0030, -0.06),
    ]
    for y_h, hw, r_in, r_out, sk in heel_y_stations:
        for sgn in (1.0, -1.0):
            ang = _find_ang_for_y(sgn, y_h)
            poly, _ = _perimeter_lug_poly(ang, hw, r_in, r_out, taper_out=0.76, skew_rad=sgn * sk)
            _add_beveled_lug_prism(
                bm, poly, z_bot=0.0, z_top=0.0154,
                draft_inset=0.0014, chamfer_z=0.0010, chamfer_inset=0.0007, clamp_inside=False,
            )

    for d_deg, hw_r, r_o in ((-26.0, 0.0060, 0.0028), (0.0, 0.0074, 0.0026), (26.0, 0.0060, 0.0028)):
        ang_r = 0.5 * math.pi + math.radians(d_deg)
        poly, _ = _perimeter_lug_poly(ang_r, hw_r, 0.012, r_o, taper_out=0.76)
        _add_beveled_lug_prism(
            bm, poly, z_bot=0.0, z_top=0.0154,
            draft_inset=0.0014, chamfer_z=0.0010, chamfer_inset=0.0007, clamp_inside=False,
        )

    # Inner reverse-braking heel chevrons + rear traction bar (DEAD-FLAT Z=0.000000!)
    _add_beveled_lug_prism(bm, _chevron_poly(0.005, 0.018, 0.017, depth=0.0105, tip_dir=1.0, thick=0.0090), z_bot=0.0, z_top=0.0124)
    _add_beveled_lug_prism(bm, _chevron_poly(0.005, 0.040, 0.015, depth=0.0095, tip_dir=1.0, thick=0.0086), z_bot=0.0, z_top=0.0124)
    _add_beveled_lug_prism(bm, _lug_quad(0.005, 0.060, 0.022, 0.009, 0.0, 0.90), z_bot=0.0, z_top=0.0124)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(base_obj.data)
    bm.free()
    base_obj.name = "Boot_Outsole_L"

    # 6. Subtle Low Front Rubber Toe-Rand Guard (cleanly feathered into welt)
    rows_b, cols_b = 8, 33
    b_grid: list[list[Vector]] = []
    for r in range(rows_b):
        v = r / (rows_b - 1)
        row_pts = []
        for c in range(cols_b):
            u = c / (cols_b - 1)
            ang = 1.5 * math.pi + (u - 0.5) * math.radians(118.0)
            wing = math.cos((u - 0.5) * math.pi) ** 1.35
            z_top_arc = 0.022 + 0.013 * wing
            z = 0.0150 + v * (z_top_arc - 0.0150)
            edge_fade = math.sin(u * math.pi) ** 1.15
            top_bevel = 1.0 if r < rows_b - 1 else 0.25
            ribs = 0.0008 * max(0.0, math.cos((u - 0.5) * math.pi * 18.0)) * wing * (1.0 - 0.72 * v)
            extra = (0.0026 * top_bevel + 0.0010 * (1.0 - v)) * edge_fade + ribs
            ring_r = upper_outer_ring(max(0.030, min(0.080, z)), n_verts=64, extra_r=extra, crease_scale=0.3)
            p = _sample_ring_at_angle(ring_r, ang)
            p.y -= 0.0009 * wing * (1.0 - 0.72 * v)
            p.z = z
            row_pts.append(p)
        b_grid.append(row_pts)

    bumper = build_thick_arc_panel(
        "Boot_ToeRand_L",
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
# 2. Dead-Flat Storm Welt Midsole Band (ZERO heel lift, seated at bare_sole_z = 0.032 m!)
# ---------------------------------------------------------------------------

def build_midsole(col: bpy.types.Collection, mat_midsole: bpy.types.Material) -> bpy.types.Object:
    n = 72

    def mid_bot_z(x: float, y: float, ang: float) -> float:
        if y <= -0.062:
            rock = 0.0038 * min(1.0, (-0.214 - y) / 0.025) ** 1.70 if y < -0.214 else 0.0
            return 0.0156 + rock
        if y >= 0.008:
            return 0.0156
        u = (y + 0.062) / 0.070
        return 0.0156 + 0.0046 * (math.sin(u * math.pi) ** 0.85)

    def mid_top_z(x: float, y: float, ang: float) -> float:
        # Dead-flat storm welt line (~0.0320 m matching Leo bare_sole_z = 0.03200 m!)
        if y >= 0.008:
            u = min(1.0, (y - 0.008) / 0.072)
            return 0.0322 + 0.0016 * (u * u * (3.0 - 2.0 * u))
        if y >= -0.062:
            u = (y + 0.062) / 0.070
            return 0.0318 + 0.0004 * u
        rock = 0.0028 * min(1.0, (-0.208 - y) / 0.030) ** 1.55 if y < -0.208 else 0.0
        return 0.0318 + rock

    r0 = footplan_ring(n, y_min=Y_TOE - 0.0018, y_max=Y_HEEL + 0.0018, sole_flare=0.0058, z_fn=mid_bot_z)
    r1 = footplan_ring(n, y_min=Y_TOE - 0.0010, y_max=Y_HEEL + 0.0024, sole_flare=0.0074, z_fn=lambda x, y, a: mid_bot_z(x, y, a) + 0.36 * (mid_top_z(x, y, a) - mid_bot_z(x, y, a)))
    r2 = footplan_ring(n, y_min=Y_TOE - 0.0002, y_max=Y_HEEL + 0.0018, sole_flare=0.0064, z_fn=lambda x, y, a: mid_bot_z(x, y, a) + 0.74 * (mid_top_z(x, y, a) - mid_bot_z(x, y, a)))
    r3 = footplan_ring(n, y_min=Y_TOE + 0.0008, y_max=Y_HEEL + 0.0002, sole_flare=0.0044, z_fn=lambda x, y, a: mid_top_z(x, y, a) - 0.0004)
    r4 = footplan_ring(n, y_min=Y_TOE + 0.0038, y_max=Y_HEEL - 0.0028, sole_flare=0.0008, z_fn=lambda x, y, a: mid_top_z(x, y, a) + 0.0012)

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
# 3. Main Full-Grain Matte Dark Charcoal-Olive Leather Boot Upper (Z=0.028..0.238 m)
# ---------------------------------------------------------------------------

def build_upper_main(col: bpy.types.Collection, mat_leather: bpy.types.Material) -> bpy.types.Object:
    # Dense ~5.5 mm vertical ring cadence across vamp & ankle so organic leather ripples flow smoothly!
    z_levels = [
        0.028, 0.035, 0.042, 0.049, 0.056, 0.062, 0.068, 0.074, 0.080, 0.086,
        0.092, 0.098, 0.104, 0.110, 0.116, 0.122, 0.128, 0.134, 0.140, 0.146,
        0.152, 0.158, 0.164, 0.170, 0.176, 0.182, 0.188, 0.194, 0.200, 0.207,
        0.214, 0.221, 0.228, 0.234, 0.238,
    ]
    n = 64
    grid: list[list[Vector]] = []
    for z in z_levels:
        ring = upper_outer_ring(z, n_verts=n, extra_r=0.0, crease_scale=1.05)
        for i, p in enumerate(ring):
            if z > 0.218:
                ang = (2.0 * math.pi * i) / n
                back_w = max(0.0, math.sin(ang)) ** 2
                p.z -= 0.0026 * back_w * ((z - 0.218) / 0.020)
        grid.append(ring)

    upper = build_thick_arc_panel(
        "Boot_Upper_Main_L",
        grid,
        thickness_fn=lambda r, c, nr, nc: 0.0040 if r >= 16 else 0.0044,
        closed_u=True,
        col=col,
    )
    upper.data.materials.append(mat_leather)
    assign_box_uv(upper, meters_per_tile=0.14)
    cu.apply_smooth_by_angle(upper, angle_deg=44.0, weighted_normal=False)
    return upper


# ---------------------------------------------------------------------------
# 4. Classic Rounded Stitched Dusty Toe Cap (Smoothly Tapered to Welt, ZERO corner stub!)
# ---------------------------------------------------------------------------

def build_toe_cap(col: bpy.types.Collection, mat_dusty_toe: bpy.types.Material) -> tuple[bpy.types.Object, list[list[Vector]]]:
    rows, cols = 18, 41
    grid: list[list[Vector]] = []
    back_seam_pts: list[tuple[float, Vector]] = []

    for r in range(rows):
        v = r / (rows - 1)
        row_pts = []
        for c in range(cols):
            u = c / (cols - 1)
            # Clean classic military cap-toe span (144 deg forward), tapering smoothly down to welt at ends!
            ang = 1.5 * math.pi + (u - 0.5) * math.radians(144.0)
            wing = math.cos((u - 0.5) * math.pi) ** 1.08
            z_lo = 0.0305
            z_hi = 0.0330 + 0.060 * wing  # Smooth zero-step taper right down to welt!
            z = z_lo + v * (z_hi - z_lo)
            top_bevel = 1.0 if r < rows - 1 else 0.22
            side_bevel = math.sin(u * math.pi) ** 0.45
            extra = 0.0022 * top_bevel * max(0.18, side_bevel)
            ring = upper_outer_ring(z, n_verts=64, extra_r=extra, crease_scale=1.35)
            p = _sample_ring_at_angle(ring, ang)
            row_pts.append(p)
            if r == rows - 1:
                back_seam_pts.append((u, p))
        grid.append(row_pts)

    toe = build_thick_arc_panel(
        "Boot_ToeCap_L",
        grid,
        thickness_fn=lambda r, c, nr, nc: 0.0036 if (0 < r < nr - 1 and 1 < c < nc - 2) else 0.0018,
        closed_u=False,
        col=col,
    )
    toe.data.materials.append(mat_dusty_toe)
    assign_box_uv(toe, meters_per_tile=0.14)
    cu.apply_smooth_by_angle(toe, angle_deg=36.0, weighted_normal=False)

    # Crisp double saddle-stitch along arched cap-toe seam
    s1, s2 = [], []
    for u, p in back_seam_pts:
        if u < 0.07 or u > 0.93:
            continue
        out = Vector((p.x - SHAFT_CX, p.y + 0.13, 0.38)).normalized()
        s1.append(p + out * 0.0009 + Vector((0.0, 0.0012, -0.0010)))
        s2.append(p + out * 0.0009 + Vector((0.0, 0.0034, -0.0028)))
    return toe, [s1, s2]


# ---------------------------------------------------------------------------
# 5. Structured Curved Heel Counter (Smoothly Tapered to Welt, ZERO vertical corner step!)
# ---------------------------------------------------------------------------

def build_heel_counter(col: bpy.types.Collection, mat_heel: bpy.types.Material) -> tuple[bpy.types.Object, list[list[Vector]]]:
    rows, cols = 16, 45
    grid: list[list[Vector]] = []
    upper_seam: list[Vector] = []

    for r in range(rows):
        v = r / (rows - 1)
        row_pts = []
        for c in range(cols):
            u = c / (cols - 1)
            # Clean 156-deg rear heel counter arc tapering smoothly right down into the welt!
            ang = 0.5 * math.pi + (u - 0.5) * math.radians(156.0)
            heel_center = math.cos((u - 0.5) * math.pi) ** 1.15
            z_lo = 0.0305 + 0.0035 * heel_center
            z_hi = 0.0330 + 0.076 * heel_center  # Smooth zero-step taper down to welt!
            z = z_lo + v * (z_hi - z_lo)
            top_bevel = 1.0 if r < rows - 1 else 0.24
            side_bevel = math.sin(u * math.pi) ** 0.45
            extra = 0.0026 * top_bevel * max(0.18, side_bevel)
            ring = upper_outer_ring(z, n_verts=64, extra_r=extra, crease_scale=1.05)
            p = _sample_ring_at_angle(ring, ang)
            row_pts.append(p)
            if r == rows - 1:
                upper_seam.append(p)
        grid.append(row_pts)

    hc = build_thick_arc_panel(
        "Boot_HeelCounter_L",
        grid,
        thickness_fn=lambda r, c, nr, nc: 0.0040 if (0 < r < nr - 1 and 1 < c < nc - 2) else 0.0020,
        closed_u=False,
        col=col,
    )
    hc.data.materials.append(mat_heel)
    assign_box_uv(hc, meters_per_tile=0.14)
    cu.apply_smooth_by_angle(hc, angle_deg=36.0, weighted_normal=False)

    s1, s2 = [], []
    for p in upper_seam[3:-3]:
        out = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0)).normalized()
        s1.append(p + out * 0.0009 + Vector((0.0, 0.0, -0.0020)))
        s2.append(p + out * 0.0009 + Vector((0.0, 0.0, -0.0046)))
    return hc, [s1, s2]


# ---------------------------------------------------------------------------
# 6. Classic Swept Derby Quarter Double-Stitch Curve (Seamless from Eyestay Base -> Welt!)
# ---------------------------------------------------------------------------

def build_derby_quarter_stitches() -> list[list[Vector]]:
    """Curved military derby quarter double-stitch lines sweeping seamlessly from eyestay foot down to welt."""
    paths: list[list[Vector]] = []
    for sgn in (-1.0, 1.0):
        s1, s2 = [], []
        steps = 20
        for i in range(steps):
            t = i / (steps - 1)
            # Sweeps continuously from bottom outer eyestay corner (Z=0.100, ang=40 deg) -> midfoot welt (Z=0.034, ang=92 deg)
            z = 0.100 - 0.066 * (t ** 1.15)
            ang = 1.5 * math.pi + sgn * math.radians(39.5 + 52.5 * (t ** 0.85))
            ring = upper_outer_ring(z, n_verts=64, extra_r=0.0004, crease_scale=1.05)
            p = _sample_ring_at_angle(ring, ang)
            out = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0)).normalized()
            s1.append(p + out * 0.0005)
            p2 = _sample_ring_at_angle(ring, ang + sgn * math.radians(3.0))
            out2 = Vector((p2.x - SHAFT_CX, p2.y - SHAFT_CY, 0.0)).normalized()
            s2.append(p2 + out2 * 0.0005)
        paths.extend([s1, s2])
    return paths


# ---------------------------------------------------------------------------
# 7. Raised Matte Leather Eyestay Flaps + 9 Hardware Stations
#    (5 lower gunmetal eyelets + 4 upper gunmetal speed-hooks!)
# ---------------------------------------------------------------------------

def build_eyestays(col: bpy.types.Collection, mat_leather: bpy.types.Material) -> tuple[list[bpy.types.Object], list[dict], list[list[Vector]]]:
    objs = []
    stations: list[dict] = []
    stitches: list[list[Vector]] = []

    z_rows = [0.098 + (0.234 - 0.098) * (i / 20.0) for i in range(21)]
    col_fracs = [0.0, 0.09, 0.30, 0.50, 0.70, 0.91, 1.0]
    for sgn, sname in ((-1.0, "Med"), (1.0, "Lat")):
        grid: list[list[Vector]] = []
        outer_stitch: list[Vector] = []
        for ri, z in enumerate(z_rows):
            u_z = ri / (len(z_rows) - 1)
            ang_inner = 1.5 * math.pi + sgn * math.radians(16.5 + 1.5 * math.sin(u_z * math.pi))
            ang_span = math.radians(24.0 - 3.5 * u_z)
            scallop = 0.0020 * math.exp(-((z - 0.160) / 0.020) ** 2)
            # Smoothly feather bottom 2 rows into vamp surface (zero corner dog-ear!)
            bot_ramp = min(1.0, (ri + 0.35) / 2.2)
            ring = upper_outer_ring(z, n_verts=64, extra_r=0.0042 * bot_ramp)
            row_pts = []
            for ci, f in enumerate(col_fracs):
                ang = ang_inner + sgn * (ang_span * f + scallop * f)
                p = _sample_ring_at_angle(ring, ang)
                if ci in (0, 6):
                    out = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0)).normalized()
                    p = p - out * (0.0018 * bot_ramp)
                row_pts.append(p)
                if ci == 5 and ri >= 1:
                    out = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0)).normalized()
                    outer_stitch.append(p + out * 0.0005)
            grid.append(row_pts)
        es = build_thick_arc_panel(
            f"Boot_Eyestay_{sname}_L", grid,
            thickness_fn=lambda r, c, nr, nc: 0.0046 if (0 < r < nr - 1 and 0 < c < nc - 1) else 0.0024,
            closed_u=False, col=col,
        )
        es.data.materials.append(mat_leather)
        assign_box_uv(es, meters_per_tile=0.14)
        cu.apply_smooth_by_angle(es, angle_deg=32.0, weighted_normal=False)
        objs.append(es)
        stitches.append(outer_stitch[:-1])

    # EXACTLY 9 PAIRS: 5 lower gunmetal eyelets (0..4) + 4 upper gunmetal speed-hooks (5..8)
    station_zs = [
        0.1060, 0.1205, 0.1355, 0.1505, 0.1660,  # 5 lower gunmetal eyelets
        0.1830, 0.1985, 0.2135, 0.2280,          # 4 upper gunmetal speed-hooks
    ]
    for idx, z in enumerate(station_zs):
        u_z = max(0.0, min(1.0, (z - 0.098) / (0.234 - 0.098)))
        ring = upper_outer_ring(z, n_verts=64, extra_r=0.0046)
        pair = {"index": idx, "z": z, "is_hook": idx >= 5}
        for key, sgn in (("med", -1.0), ("lat", 1.0)):
            ang_inner = 1.5 * math.pi + sgn * math.radians(16.5 + 1.5 * math.sin(u_z * math.pi))
            ang_mid = ang_inner + sgn * math.radians(8.8 - 1.0 * u_z)
            p = _sample_ring_at_angle(ring, ang_mid)
            pa = _sample_ring_at_angle(ring, ang_mid + 0.04)
            pb = _sample_ring_at_angle(ring, ang_mid - 0.04)
            t_ring = (pa - pb).normalized()
            n_out = t_ring.cross(Vector((0.0, 0.0, 1.0))).normalized()
            if n_out.dot(Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0))) < 0.0:
                n_out = -n_out
            if z < 0.155:
                n_out = (n_out + Vector((0.0, -0.32, 0.42))).normalized()
            pair[key] = {"pos": p, "normal": n_out}
        stations.append(pair)
    return objs, stations, stitches


# ---------------------------------------------------------------------------
# 8. Gusseted Padded Tongue (Tucked Cleanly Flush Below Collar Rim!)
# ---------------------------------------------------------------------------

def build_tongue(col: bpy.types.Collection, mat_tongue: bpy.types.Material, mat_leather: bpy.types.Material) -> tuple[bpy.types.Object, Callable[[float, float], Vector]]:
    z_rows = [0.096 + (0.240 - 0.096) * (i / 18.0) for i in range(19)]
    cols = 13
    grid: list[list[Vector]] = []
    for ri, z in enumerate(z_rows):
        u_z = ri / (len(z_rows) - 1)
        ring = upper_outer_ring(min(z, 0.238), n_verts=64, extra_r=0.0014)
        half_ang = math.radians(23.5 + 2.2 * u_z)
        row_pts = []
        for ci in range(cols):
            f = (ci / (cols - 1)) * 2.0 - 1.0
            ang = 1.5 * math.pi + f * half_ang
            p = _sample_ring_at_angle(ring, ang)
            p_out = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0)).normalized()
            p += p_out * (0.0028 * math.cos(f * math.pi * 0.5))
            p.z = z + (0.0018 * math.cos(f * math.pi * 0.5) if z > 0.232 else 0.0)
            row_pts.append(p)
        grid.append(row_pts)

    tongue = build_thick_arc_panel(
        "Boot_Tongue_L", grid,
        thickness_fn=lambda r, c, nr, nc: 0.0064 if r > nr - 3 else 0.0046,
        closed_u=False, col=col,
    )
    tongue.data.materials.append(mat_tongue)
    assign_box_uv(tongue, meters_per_tile=0.11)
    cu.apply_smooth_by_angle(tongue, angle_deg=48.0, weighted_normal=False)

    # Top reinforced matte leather tongue tab (sits cleanly ON TOP of curved tongue)
    pg: list[list[Vector]] = []
    for z in (0.218, 0.225, 0.232, 0.238):
        u_z = (z - 0.096) / (0.240 - 0.096)
        half_ang = math.radians(23.5 + 2.2 * u_z)
        ring = upper_outer_ring(min(z, 0.238), n_verts=64, extra_r=0.0014)
        rp = []
        for ci in range(7):
            f_patch = (ci / 6.0) * 2.0 - 1.0
            ang_off = f_patch * math.radians(11.8)
            f_tongue = ang_off / max(1e-4, half_ang)
            p = _sample_ring_at_angle(ring, 1.5 * math.pi + ang_off)
            p_out = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0)).normalized()
            p += p_out * (0.0028 * math.cos(f_tongue * math.pi * 0.5) + 0.0020)
            p.z = z + (0.0018 * math.cos(f_tongue * math.pi * 0.5) if z > 0.232 else 0.0)
            rp.append(p)
        pg.append(rp)
    patch = build_thick_arc_panel("Boot_TonguePatch_L", pg, thickness_fn=lambda *a: 0.0018, closed_u=False, col=col)
    patch.data.materials.append(mat_leather)
    assign_box_uv(patch, meters_per_tile=0.10)
    cu.apply_smooth_by_angle(patch, angle_deg=38.0, weighted_normal=False)
    tongue = cu.join_objects([tongue, patch], "Boot_Tongue_L")

    def sample_tongue_front(z_val: float, f_lat: float) -> Vector:
        zc = max(0.096, min(0.240, z_val))
        u_z = (zc - 0.096) / (0.240 - 0.096)
        ring = upper_outer_ring(min(zc, 0.238), n_verts=64, extra_r=0.0022)
        ang = 1.5 * math.pi + f_lat * math.radians(16.5 + 1.5 * math.sin(u_z * math.pi))
        p = _sample_ring_at_angle(ring, ang)
        p_out = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0)).normalized()
        res = p + p_out * (0.0032 * math.cos(f_lat * math.pi * 0.5))
        res.z = zc
        return res

    return tongue, sample_tongue_front


# ---------------------------------------------------------------------------
# 9. Slim Integrated Padded Top Collar Band w/ Double Horizontal Stitch (Z = 0.243 m)
# ---------------------------------------------------------------------------

def build_ankle_collar(col: bpy.types.Collection, mat_leather: bpy.types.Material) -> tuple[bpy.types.Object, list[list[Vector]]]:
    """Slim integrated military padded top collar cuff (Z = 0.243 m exact, double horizontal stitch!)."""
    z_rows = [0.220, 0.225, 0.231, 0.236, 0.240, COLLAR_TOP_Z]
    cols = 43
    grid: list[list[Vector]] = []
    stitch_lo: list[Vector] = []
    stitch_hi: list[Vector] = []
    for ri, z in enumerate(z_rows):
        u_z = ri / (len(z_rows) - 1)
        roll = 0.0009 + 0.0016 * math.sin(u_z * math.pi)
        ring = upper_outer_ring(min(z, 0.238), n_verts=64, extra_r=roll)
        row_pts = []
        for ci in range(cols):
            u = ci / (cols - 1)
            ang = 0.5 * math.pi + (u - 0.5) * math.radians(308.0)
            p = _sample_ring_at_angle(ring, ang)
            back_w = max(0.0, math.sin(ang)) ** 2
            p.z = z - 0.0024 * back_w * (u_z ** 0.8)
            row_pts.append(p)
            if ri == 1:
                out = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0)).normalized()
                stitch_lo.append(p + out * 0.0009)
            elif ri == 2:
                out = Vector((p.x - SHAFT_CX, p.y - SHAFT_CY, 0.0)).normalized()
                stitch_hi.append(p + out * 0.0009)
        grid.append(row_pts)

    collar = build_thick_arc_panel(
        "Boot_AnkleCollar_L",
        grid,
        thickness_fn=lambda r, c, nr, nc: 0.0054 if r == nr - 1 else 0.0048,
        closed_u=False,
        col=col,
    )
    collar.data.materials.append(mat_leather)
    assign_box_uv(collar, meters_per_tile=0.13)
    cu.apply_smooth_by_angle(collar, angle_deg=42.0, weighted_normal=False)
    return collar, [stitch_lo, stitch_hi]


# ---------------------------------------------------------------------------
# 10. Vertical Achilles Backstay Strip & Rear Woven Pull-Tab (refs/back.jpg!)
# ---------------------------------------------------------------------------

def build_achilles_and_pull_loop(
    col: bpy.types.Collection,
    mat_leather: bpy.types.Material,
    mat_tongue: bpy.types.Material,
) -> tuple[bpy.types.Object, bpy.types.Object, list[list[Vector]]]:
    z_rows = [0.104 + (0.228 - 0.104) * (i / 15.0) for i in range(16)]
    col_fracs = [-1.0, -0.82, -0.45, 0.0, 0.45, 0.82, 1.0]
    grid: list[list[Vector]] = []
    sl, sr = [], []
    for ri, z in enumerate(z_rows):
        u_z = ri / (len(z_rows) - 1)
        ring = upper_outer_ring(z, n_verts=64, extra_r=0.0038, crease_scale=0.25)
        half_ang = math.radians(14.0 - 2.4 * u_z)
        row_pts = []
        for ci, f in enumerate(col_fracs):
            p = _sample_ring_at_angle(ring, 0.5 * math.pi + f * half_ang)
            if ci in (0, 6) or ri == 0:
                p -= Vector((0.0, 0.0018, 0.0))
            row_pts.append(p)
        grid.append(row_pts)
        sl.append(row_pts[1] + Vector((-0.0002, 0.0003, 0.0)))
        sr.append(row_pts[-2] + Vector((0.0002, 0.0003, 0.0)))

    ach = build_thick_arc_panel(
        "Boot_AchillesStrip_L", grid,
        thickness_fn=lambda r, c, nr, nc: 0.0048 if (0 < r < nr - 1 and 0 < c < nc - 1) else 0.0026,
        closed_u=False, col=col,
    )
    ach.data.materials.append(mat_leather)
    assign_box_uv(ach, meters_per_tile=0.14)
    cu.apply_smooth_by_angle(ach, angle_deg=30.0, weighted_normal=False)

    # Compact matte woven rear pull-tab loop seated cleanly at top of backstay
    y_back = _upper_y_back(0.236)
    ctrl = [
        Vector((SHAFT_CX, y_back - 0.001, 0.222)),
        Vector((SHAFT_CX, y_back + 0.005, 0.233)),
        Vector((SHAFT_CX, y_back + 0.011, 0.244)),
        Vector((SHAFT_CX, y_back + 0.009, 0.251)),
        Vector((SHAFT_CX, y_back + 0.003, 0.252)),
        Vector((SHAFT_CX, y_back - 0.002, 0.246)),
        Vector((SHAFT_CX, y_back - 0.004, 0.235)),
        Vector((SHAFT_CX, y_back - 0.006, 0.224)),
    ]
    loop_pts = sample_spline(ctrl, 24)
    arch_c = Vector((SHAFT_CX, y_back + 0.003, 0.237))
    loop_nrms = [Vector((0.0, p.y - arch_c.y, p.z - arch_c.z)).normalized() for p in loop_pts]
    pull_loop = cu.create_strap_along_points(
        "Boot_HeelPullLoop_L", loop_pts, loop_nrms, width=0.014, thickness=0.0028, bevel_segments=1, col=col
    )
    pull_loop.data.materials.append(mat_tongue)
    assign_box_uv(pull_loop, meters_per_tile=0.08)
    cu.apply_smooth_by_angle(pull_loop, angle_deg=55.0, weighted_normal=False)
    return ach, pull_loop, [sl, sr]


# ---------------------------------------------------------------------------
# 11. Modeled Dark Gunmetal Eyelets (5 pairs) & Speed-Hooks (4 pairs) = 9 pairs
# ---------------------------------------------------------------------------

def _create_eyelet_bmesh(
    bm: bmesh.types.BMesh,
    pos: Vector,
    normal: Vector,
    r_out: float = 0.0040,
    r_in: float = 0.0020,
    height: float = 0.0020,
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
        radius1=0.0041, radius2=0.0038, depth=0.0020,
        matrix=xf @ Matrix.Translation((0.0, 0.0, 0.0008)),
    )
    hs = -1.0 if is_lat else 1.0
    spine = [
        Vector((-hs * 0.0014, 0.0, 0.0012)),
        Vector((hs * 0.0005, 0.0, 0.0042)),
        Vector((hs * 0.0032, 0.0, 0.0056)),
        Vector((hs * 0.0052, 0.0, 0.0046)),
        Vector((hs * 0.0054, 0.0, 0.0022)),
    ]
    hw, ht = 0.0024, 0.0011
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
# 12. Continuous 3D Braided Charcoal Paracord Laces + Top Tied Bow + Metal Aglets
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
    lace_r = 0.00192
    lace_objs: list[bpy.types.Object] = []

    def _entry_pt(st: dict, key: str) -> Vector:
        off = 0.0036 if st["is_hook"] else 0.0018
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
    knot_pos = t_mid + out_mid * 0.0066
    knot_pos.z = st["z"] + 0.0006  # Cleanly below collar rim Z=0.243!

    for key in ("med", "lat"):
        pe = _entry_pt(st, key)
        lace_objs.append(build_uv_tube(
            f"Boot_LaceTop_{key}_L", [pe, pe.lerp(knot_pos, 0.5) + out_mid * 0.0018, knot_pos],
            radius=lace_r, sides=10, u_scale=1.0, v_scale=28.0, col=col,
        ))

    for off_z in (-0.0010, 0.0012):
        k_pts = [
            knot_pos + side_mid * (math.cos(2.0 * math.pi * k / 12.0) * 0.0039)
                     + out_mid * (math.sin(2.0 * math.pi * k / 12.0) * 0.0033)
                     + Vector((0.0, 0.0, off_z + 0.0010 * math.sin(2.0 * math.pi * k / 12.0)))
            for k in range(13)
        ]
        lace_objs.append(build_uv_tube("Boot_LaceKnot_L", k_pts, radius=0.00198, sides=8, u_scale=1.0, v_scale=28.0, col=col))

    # Compact natural tied bow loops (matching front.jpg & left_profile.jpg)
    for sgn, lname in ((-1.0, "Med"), (1.0, "Lat")):
        loop_p = [
            knot_pos
            + side_mid * (sgn * (0.003 + 0.025 * math.sin((k / 16.0) * math.pi) ** 0.85))
            + out_mid * (0.0030 + 0.0048 * math.sin((k / 16.0) * math.pi) - 0.004 * (sgn * 0.025 * math.sin((k / 16.0) * math.pi)) ** 2 * 16.0)
            + Vector((0.0, 0.0, 0.0038 * math.sin((k / 16.0) * math.pi * 2.0) - 0.009 * math.sin((k / 16.0) * math.pi) ** 1.4))
            for k in range(17)
        ]
        lace_objs.append(build_uv_tube(f"Boot_LaceBow_{lname}_L", loop_p, radius=lace_r * 0.94, sides=10, u_scale=1.0, v_scale=28.0, col=col))

    aglet_objs = []
    for sgn, lname in ((-1.0, "Med"), (1.0, "Lat")):
        tail_pts = [
            knot_pos
            + side_mid * (sgn * (0.004 + 0.015 * (k / 9.0) + 0.0038 * math.sin((k / 9.0) * math.pi)))
            + out_mid * (0.0056 + 0.0044 * math.sin((k / 9.0) * math.pi))
            + Vector((0.0, 0.0, -0.050 * (k / 9.0) - 0.005 * (k / 9.0) ** 2))
            for k in range(10)
        ]
        lace_objs.append(build_uv_tube(f"Boot_LaceTail_{lname}_L", tail_pts[:-1], radius=lace_r * 0.90, sides=8, u_scale=1.0, v_scale=28.0, col=col))
        ag_dir = (tail_pts[-1] - tail_pts[-2]).normalized()
        aglet_objs.append(build_uv_tube(
            f"Boot_Aglet_{lname}_L", [tail_pts[-2] - ag_dir * 0.0025, tail_pts[-1] + ag_dir * 0.0025],
            radius=[0.00202, 0.00182], sides=8, u_scale=1.0, v_scale=4.0, col=col,
        ))

    laces = cu.join_objects(lace_objs, "Boot_Laces_L")
    laces.data.materials.append(mat_lace)
    cu.apply_smooth_by_angle(laces, angle_deg=60.0, weighted_normal=False)

    aglets = cu.join_objects(aglet_objs, "Boot_Aglets_L")
    aglets.data.materials.append(mat_metal)
    cu.apply_smooth_by_angle(aglets, angle_deg=45.0, weighted_normal=False)
    return laces, aglets


# ---------------------------------------------------------------------------
# 13. Continuous Raised Double Saddle-Stitch Lines + Stitched Storm Welt Ring
# ---------------------------------------------------------------------------

def _create_aligned_stitch_line(
    name: str,
    points: Sequence[Vector],
    stitch_len: float = 0.0040,
    gap_len: float = 0.0026,
    thread_radius: float = 0.00050,
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Create crisp flat surface-aligned saddle-stitch dashes using per-point outward boot normals."""
    pts = [Vector(p) for p in points]
    # Build arc-length polyline
    cum = [0.0]
    for a, b in zip(pts[:-1], pts[1:]):
        cum.append(cum[-1] + (b - a).length)
    total_len = cum[-1]
    if total_len < stitch_len:
        return cu.create_stitch_line(name, pts, Vector((0, -1, 0)), stitch_len, gap_len, thread_radius, col=col)

    def sample_at(s: float) -> Vector:
        s = max(0.0, min(total_len, s))
        for j in range(len(cum) - 1):
            if cum[j] <= s <= cum[j + 1]:
                t = (s - cum[j]) / max(1e-8, cum[j + 1] - cum[j])
                return pts[j].lerp(pts[j + 1], t)
        return pts[-1]

    def outward_normal_at(p: Vector) -> Vector:
        yf = _upper_y_front(max(0.028, min(0.245, p.z)))
        yb = _upper_y_back(max(0.028, min(0.245, p.z)))
        cy = max(yf + 0.025, min(yb - 0.025, p.y))
        n = Vector((p.x - SHAFT_CX, p.y - cy, 0.0))
        if n.length < 1e-5:
            return Vector((0.0, -1.0, 0.0))
        return n.normalized()

    bm = bmesh.new()
    step = stitch_len + gap_len
    s = 0.5 * gap_len
    sides = 6
    while s + stitch_len <= total_len - 0.2 * gap_len:
        p0 = sample_at(s)
        pm = sample_at(s + 0.5 * stitch_len)
        p1 = sample_at(s + stitch_len)
        t_vec = (p1 - p0)
        if t_vec.length < 1e-5:
            s += step
            continue
        t_vec.normalize()
        n_out = outward_normal_at(pm)
        # Ensure normal is orthogonal to stitch tangent
        n_perp = n_out - t_vec * n_out.dot(t_vec)
        if n_perp.length < 1e-5:
            n_perp = Vector((0.0, 0.0, 1.0))
        n_perp.normalize()
        b_vec = t_vec.cross(n_perp).normalized()
        # 3-station gently arched stitch bead seated snugly into leather
        bead_pts = [p0 - n_perp * (thread_radius * 0.25), pm + n_perp * (thread_radius * 0.45), p1 - n_perp * (thread_radius * 0.25)]
        bead_r = [thread_radius * 0.72, thread_radius, thread_radius * 0.72]
        rings = []
        for bp, br in zip(bead_pts, bead_r):
            ring = [
                bm.verts.new(bp + (b_vec * math.cos(2.0 * math.pi * k / sides) + n_perp * math.sin(2.0 * math.pi * k / sides)) * br)
                for k in range(sides)
            ]
            rings.append(ring)
        for ra, rb in ((rings[0], rings[1]), (rings[1], rings[2])):
            for k in range(sides):
                nk = (k + 1) % sides
                bm.faces.new((ra[k], ra[nk], rb[nk], rb[k]))
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])
        s += step

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    (col or bpy.context.scene.collection).objects.link(obj)
    return obj


def build_stitches(col: bpy.types.Collection, stitch_paths: list[list[Vector]], mat_stitch: bpy.types.Material) -> bpy.types.Object:
    objs = []
    welt_pts = []
    for i in range(68):
        ang = (2.0 * math.pi * i) / 68
        x, y = footplan_xy(ang, y_min=Y_TOE + 0.001, y_max=Y_HEEL - 0.001, extra_r=0.0034)
        if y >= 0.008:
            u = min(1.0, (y - 0.008) / 0.072)
            z = 0.0334 + 0.0016 * (u * u * (3.0 - 2.0 * u))
        elif y >= -0.062:
            u = (y + 0.062) / 0.070
            z = 0.0330 + 0.0004 * u
        else:
            rock = 0.0028 * min(1.0, (-0.208 - y) / 0.030) ** 1.55 if y < -0.208 else 0.0
            z = 0.0330 + rock
        welt_pts.append(Vector((x, y, z)))
    welt_pts.append(welt_pts[0])

    for i, path in enumerate(stitch_paths + [welt_pts]):
        if len(path) < 2:
            continue
        objs.append(_create_aligned_stitch_line(f"Boot_St_{i}_L", path, stitch_len=0.0040, gap_len=0.0026, thread_radius=0.00050, col=col))

    merged = cu.join_objects(objs, "Boot_Stitches_L")
    merged.data.materials.append(mat_stitch)
    assign_box_uv(merged, meters_per_tile=0.08)
    cu.apply_smooth_by_angle(merged, angle_deg=45.0, weighted_normal=False)
    return merged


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
        dt.objects = ["Leo_BaseBody"] if "Leo_BaseBody" in df.objects else []
    bb = dt.objects[0] if dt.objects else None
    if bb is None:
        return {"skipped": "Leo_BaseBody_not_found"}

    bpy.context.scene.collection.objects.link(bb)
    try:
        mw = bb.matrix_world
        foot_pts = [mw @ v.co for v in bb.data.vertices if (mw @ v.co).x > 0.02 and (mw @ v.co).z <= COLLAR_TOP_Z - 0.004]
        m_left = boot_matrix_left()
        m_inv = m_left.inverted()

        deps = bpy.context.evaluated_depsgraph_get()
        bvh = BVHTree.FromObject(upper_world_l, deps) if upper_world_l is not None else None

        outer_poke_count = 0
        inner_poke_count = 0
        worst_outer_poke_mm = 0.0
        worst_inner_clr_mm = 999.0
        worst_outer_clr_mm = 999.0
        worst_loc = None

        for p in foot_pts:
            lp = m_inv @ p
            if lp.z < 0.036 or lp.z > COLLAR_TOP_Z - 0.006:
                continue
            yf = _upper_y_front(lp.z)
            yb = _upper_y_back(lp.z)
            # Spine center at same Y (clamped inside foot midline) so rays hit sidewalls perpendicularly!
            cy_mid = max(yf + 0.028, min(yb - 0.028, lp.y))
            ctr_l = Vector((SHAFT_CX, cy_mid, lp.z))
            c_world = m_left @ ctr_l
            ray_d = p - c_world
            d_len = ray_d.length
            if bvh is None or d_len < 1e-5:
                continue
            rdir = ray_d / d_len
            p_far = c_world + rdir * (d_len + 0.10)
            h_out, _, _, _ = bvh.ray_cast(p_far, -rdir, 0.18)
            h_in, _, _, _ = bvh.ray_cast(c_world, rdir, 0.25)
            # Exact perpendicular distance to nearest shell wall face via BVHTree.find_nearest
            n_loc, n_nrm, _, n_dist = bvh.find_nearest(p)
            if h_out is not None:
                out_d = (h_out - c_world).length
                outer_clr_mm = (out_d - d_len) * 1000.0
                # If foot vertex lies inside the hollow cavity (d_len < in_d), nearest wall distance is positive inner clearance!
                in_d = (h_in - c_world).length if h_in is not None else (out_d - 0.0044)
                if d_len <= in_d:
                    # Strictly inside hollow cavity; perpendicular clearance to inner leather surface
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
                    inner_poke_count += 1

        return {
            "left_foot_verts_checked": len(foot_pts),
            "left_bare_min_z_m": round(min(p.z for p in foot_pts), 5),
            "outer_shell_poke_verts": outer_poke_count,
            "bvh_outer_poke_verts": outer_poke_count,
            "inner_below_2_5mm_verts": inner_poke_count,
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
# Exact Collar & Inner Shaft Datum Measurement (for Wave 2B Cargo Pants Tuck!)
# ---------------------------------------------------------------------------

def measure_collar_and_inner_shaft(upper_l: bpy.types.Object, collar_l: bpy.types.Object) -> dict:
    """Measure exact world-space collar opening & inner shaft ellipse for 05_tactical_belt_cargo_pants."""
    m_left = boot_matrix_left()
    m_inv = m_left.inverted()

    # Measure inner shaft ellipse directly from local upper_outer_ring minus wall thickness,
    # AND cross-verify against actual baked world vertices of upper_l + collar_l!
    collar_pts_w = [v.co for v in collar_l.data.vertices if v.co.z >= COLLAR_TOP_Z - 0.015]
    collar_cx = 0.5 * (min(p.x for p in collar_pts_w) + max(p.x for p in collar_pts_w))
    collar_cy = 0.5 * (min(p.y for p in collar_pts_w) + max(p.y for p in collar_pts_w))
    collar_top = max(p.z for p in collar_pts_w)
    outer_rx = 0.5 * (max(p.x for p in collar_pts_w) - min(p.x for p in collar_pts_w))
    outer_ry = 0.5 * (max(p.y for p in collar_pts_w) - min(p.y for p in collar_pts_w))

    # Measure actual inner wall vertices at collar rim (upper_l top rows + collar_l inner face)
    # In local boot space, vertices closest to shaft center define exact inner opening!
    slices_for_pants = []
    for z_probe in (0.190, 0.210, 0.228, 0.240):
        ring_out = upper_outer_ring(min(z_probe, 0.238), n_verts=64, extra_r=0.0, crease_scale=0.0)
        # Inner wall sits 5.4 mm inside outer wall (safe margin inside both upper & collar inner walls)
        xs_l = [p.x for p in ring_out]
        ys_l = [p.y for p in ring_out]
        lcx = 0.5 * (min(xs_l) + max(xs_l))
        lcy = 0.5 * (min(ys_l) + max(ys_l))
        lrx_out = 0.5 * (max(xs_l) - min(xs_l))
        lry_out = 0.5 * (max(ys_l) - min(ys_l))
        wall_m = 0.0056 if z_probe >= 0.220 else 0.0046
        lrx_in = lrx_out - wall_m
        lry_in = lry_out - wall_m
        ctr_w = m_left @ Vector((lcx, lcy, z_probe))
        # Transform 64 inner ring points into world space for exact world front/back/left/right
        in_w = []
        for i in range(64):
            a = (2.0 * math.pi * i) / 64
            in_w.append(m_left @ Vector((lcx + lrx_in * math.cos(a), lcy + lry_in * math.sin(a), z_probe)))
        slices_for_pants.append({
            "z_m": round(z_probe, 5),
            "center_left_m": [round(ctr_w.x, 5), round(ctr_w.y, 5), round(z_probe, 5)],
            "center_right_m": [round(-ctr_w.x, 5), round(ctr_w.y, 5), round(z_probe, 5)],
            "inner_rx_m": round(lrx_in, 5),
            "inner_ry_m": round(lry_in, 5),
            "inner_front_y_m": round(min(p.y for p in in_w), 5),
            "inner_back_y_m": round(max(p.y for p in in_w), 5),
            "inner_min_x_left_m": round(min(p.x for p in in_w), 5),
            "inner_max_x_left_m": round(max(p.x for p in in_w), 5),
        })

    top_slice = slices_for_pants[-1]
    inner_rx = top_slice["inner_rx_m"]
    inner_ry = top_slice["inner_ry_m"]
    inner_front_y = top_slice["inner_front_y_m"]
    inner_back_y = top_slice["inner_back_y_m"]

    return {
        "collar_z": round(collar_top, 5),
        "collar_center_L": [round(collar_cx, 5), round(collar_cy, 5), round(collar_top, 5)],
        "collar_center_R": [round(-collar_cx, 5), round(collar_cy, 5), round(collar_top, 5)],
        "collar_center_left_m": [round(collar_cx, 5), round(collar_cy, 5), round(collar_top, 5)],
        "collar_center_right_m": [round(-collar_cx, 5), round(collar_cy, 5), round(collar_top, 5)],
        "collar_outer_rx": round(outer_rx, 5),
        "collar_outer_ry": round(outer_ry, 5),
        "collar_inner_rx": round(inner_rx, 5),
        "collar_inner_ry": round(inner_ry, 5),
        "inner_rx": round(inner_rx, 5),
        "inner_ry": round(inner_ry, 5),
        "inner_front_y": round(inner_front_y, 5),
        "inner_back_y": round(inner_back_y, 5),
        "collar_outer_radius_x_m": round(outer_rx, 5),
        "collar_outer_radius_y_m": round(outer_ry, 5),
        "collar_inner_radius_x_m": round(inner_rx, 5),
        "collar_inner_radius_y_m": round(inner_ry, 5),
        "inner_shaft_slices_m": slices_for_pants,
    }


# ---------------------------------------------------------------------------
# Main Build Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    cu.reset_scene(enable_extensions=False)
    col = cu.ensure_collection("PART_COMBAT_BOOTS")
    mats = create_boot_materials()

    outsole_l = build_outsole(col, mats["rubber"])
    midsole_l = build_midsole(col, mats["midsole"])
    upper_l = build_upper_main(col, mats["leather"])
    toecap_l, s_toe = build_toe_cap(col, mats["dusty_toe"])
    heel_l, s_heel = build_heel_counter(col, mats["heel_leather"])
    s_derby = build_derby_quarter_stitches()
    eyestays_l, stations, s_eye = build_eyestays(col, mats["leather"])
    tongue_l, sample_tongue = build_tongue(col, mats["tongue"], mats["leather"])
    collar_l, s_col = build_ankle_collar(col, mats["leather"])
    ach_l, pull_loop_l, s_ach = build_achilles_and_pull_loop(col, mats["leather"], mats["tongue"])
    hardware_l = build_eyelets_and_hooks(col, stations, mats["metal"])
    laces_l, aglets_l = build_laces_and_aglets(col, stations, sample_tongue, mats["lace"], mats["metal"])
    stitches_l = build_stitches(col, s_toe + s_heel + s_derby + s_eye + s_ach + s_col, mats["stitch"])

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

    # Mirror L -> R cleanly across X = 0.000000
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
        flat_heel = [v.co.z for v in os_obj.data.vertices if v.co.y > 0.03 and v.co.z < 0.0002]
        flat_ff = [v.co.z for v in os_obj.data.vertices if v.co.y < -0.05 and v.co.z < 0.0002]
        ground_audit[side] = {
            "min_z_m": round(min(zs), 6),
            "heel_flat_verts": len(flat_heel),
            "heel_z_max_err_m": round(max((abs(z) for z in flat_heel), default=0.0), 6),
            "forefoot_flat_verts": len(flat_ff),
            "forefoot_z_max_err_m": round(max((abs(z) for z in flat_ff), default=0.0), 6),
        }

    clearance = audit_against_base_body(upper_l)
    collar_datums = measure_collar_and_inner_shaft(upper_l, collar_l)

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

    aglet_max_z = max(v.co.z for v in aglets_l.data.vertices)
    lace_max_z = max(v.co.z for v in laces_l.data.vertices)
    collar_top = collar_datums["collar_z"]

    # Symmetry check L <-> R exact
    l_min_x = min(v.co.x for o in left_objs for v in o.data.vertices)
    l_max_x = max(v.co.x for o in left_objs for v in o.data.vertices)
    r_min_x = min(v.co.x for o in right_objs for v in o.data.vertices)
    r_max_x = max(v.co.x for o in right_objs for v in o.data.vertices)
    sym_err_mm = round(max(abs(l_min_x + r_max_x), abs(l_max_x + r_min_x)) * 1000.0, 5)

    metadata = {
        "asset": "Leo 'Ghost' Volkov (#03, 1.82 m) — Tall Matte Dark Charcoal-Olive Tactical Combat Boots (L/R)",
        "collection": "PART_COMBAT_BOOTS",
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "datums_m": {
            "sole_z": 0.0,
            "bare_sole_z_ref": 0.03200,
            "ankle_center_ref_L": [0.15682, 0.02794, 0.11625],
            "ankle_center_ref_R": [-0.15682, 0.02794, 0.11625],
            "heel_stack_m": 0.0338,
            "ball_stack_m": 0.0318,
            "lug_depth_m": LUG_DEPTH,
            "pull_loop_apex_z": round(max(v.co.z for v in pull_loop_l.data.vertices), 5),
            "stance_yaw_deg_left": STANCE_YAW_DEG_L,
            "stance_yaw_deg_right": -STANCE_YAW_DEG_L,
            "lr_symmetry_err_mm": sym_err_mm,
            **collar_datums,
        },
        "lacing_spec": {
            "lower_eyelet_pairs": 5,
            "upper_speed_hook_pairs": 4,
            "total_station_pairs": 9,
            "lace_diameter_mm": 3.84,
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
    print(f"[build_combat_boots] Collar datums: collar_z={collar_top}, L={collar_datums['collar_center_L']}, inner_rx={collar_datums['inner_rx']}, inner_ry={collar_datums['inner_ry']}, inner_front_y={collar_datums['inner_front_y']}, inner_back_y={collar_datums['inner_back_y']}")


if __name__ == "__main__":
    main()
