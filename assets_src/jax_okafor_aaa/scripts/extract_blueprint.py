"""Extract authoritative blueprint.json for #05 Jax 'Rhino' Okafor (1.95 m helmeted).

Reads:
  - public/assets/models/jax_eod.glb (read-only: 53 Mixamo joints incl. HeadTop_End, bounds)
  - docs/pose_bone_specs/00_Master_Rig_Standards_Foot_Hand_6Heroes.md row 05 (canonical spec)
  - assets_src/jax_okafor_aaa/refs/{front,left_profile,back}.jpg (silhouettes + 17 PBR swatches)

Writes:
  - assets_src/jax_okafor_aaa/blueprint.json
  - Diagnostic silhouette + swatch overlay PNGs into --debug-dir for visual verification.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/jax_okafor_aaa/scripts/extract_blueprint.py -- \
      [--debug-dir /tmp/jax_blueprint_debug]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
ASSET_DIR = SCRIPT_DIR.parent
REPO_ROOT = ASSET_DIR.parent.parent
REFS_DIR = ASSET_DIR / "refs"
GLB_PATH = REPO_ROOT / "public" / "assets" / "models" / "jax_eod.glb"
OUT_JSON = ASSET_DIR / "blueprint.json"

# Canonical #05 Jax "Rhino" Okafor (1.950 m helmeted / 1.925 m bare crown / 0.036 m bare sole)
# specs from docs/pose_bone_specs/00_Master_Rig_Standards_Foot_Hand_6Heroes.md row 05
SPEC_CANONICAL = {
    "source_doc": "docs/pose_bone_specs/00_Master_Rig_Standards_Foot_Hand_6Heroes.md",
    "row": "05",
    "build_class": "Male Heavy EOD-9 Breacher",
    "height_helmeted_crown_z_m": 1.950,
    "height_bare_crown_z_m": 1.925,
    "bare_sole_z_m": 0.036,
    "landmarks_z_m": {
        "Crown_helmeted": 1.950,
        "Crown_bare": 1.925,
        "Neck": 1.638,
        "Shoulder": 1.537,
        "Hips_live": 1.045,
        "Hips_sheet": 0.998,
        "Knee_live": 0.558,
        "Knee_sheet": 0.515,
        "Ankle": 0.136,
        "Bare_sole": 0.036,
        "Floor": 0.000,
    },
    "half_widths_x_m": {
        "Hip_joint": 0.114,
        "Shoulder_joint": 0.216,
        "Shoulder_outer": 0.300,
    },
    "segment_lengths_m": {
        "UpperArm": 0.302,
        "ForeArm": 0.304,
        "Wrist_to_Palm": 0.106,
        "Max_Arm_Reach": 0.606,
        "Safe_Arm_Reach_R": 0.555,
        "Safe_Arm_Reach_L": 0.575,
        "Thigh": 0.455,
        "Shin": 0.427,
        "Max_Leg_Reach": 0.882,
        "Safe_Leg_Reach": 0.858,
    },
    "pre_bend_local_euler_xyz_deg": {
        "LeftForeArm": [0.0, 0.0, 38.0],
        "RightForeArm": [0.0, 0.0, -38.0],
        "LeftLeg": [-22.0, 0.0, 0.0],
        "RightLeg": [-22.0, 0.0, 0.0],
    },
    "pole_angles_deg": {
        "LeftLeg": 90.0,
        "RightLeg": 90.0,
        "LeftForeArm": 0.0,
        "RightForeArm": 180.0,
    },
    "boot_sole_rigid_max_z_m": 0.0864,  # 0.082 * SZ (1.054)
    "arm_scale_vs_legacy_cast": 1.0225,
    "retarget_scale_vs_marcus": [1.100, 1.060, 1.054],
}

ASYMMETRY_RULES = {
    "coordinate_frame": {
        "forward": "-Y",
        "backward": "+Y",
        "up": "+Z",
        "character_left": "+X (viewer RIGHT in front view, viewer LEFT in back view, facing camera in left_profile)",
        "character_right": "-X (viewer LEFT in front view, viewer RIGHT in back view)",
    },
    "view_consistency_note": (
        "front.jpg, three_quarter.jpg, left_profile.jpg, and back.jpg are 100% consistent on asymmetry: "
        "Character LEFT (+X) carries the SINGLE circular ribbed gas-mask filter canister on the left cheek, "
        "shoulder radio handset + whip antenna + coiled black cord routing over the left shoulder onto the upper back, "
        "secondary upper-left chest PTT switch, tall left-flank cummerbund radio/pouch, and 1 large boxy olive-drab "
        "demolition thigh pouch with twin buckled thigh straps. Character RIGHT (-X) has a flush capped gas-mask "
        "port (NO canister), brushed gunmetal D-ring carabiner clipped to the right shoulder strap, compact matte-"
        "charcoal right-flank side pouch, and 1 slim narrow matte-charcoal vertical drop-leg carrier with twin "
        "buckled thigh straps. Note: in front.jpg arms angle downward slightly (~12-15 deg) relative to horizontal "
        "Mixamo T-pose; in left_profile.jpg Jax faces viewer-LEFT (-Y) with his LEFT arm (+X) hanging down beside "
        "the torso."
    ),
    "character_left_pos_x": [
        "STRICTLY ONE chunky circular ribbed gas-mask filter canister on Character LEFT (+X) cheek",
        "shoulder tactical radio handset + whip antenna + coiled black cord routing over LEFT (+X) shoulder onto upper-left back MOLLE",
        "secondary upper-left chest PTT switch hanging below radio handset",
        "tall left-flank cummerbund radio/pouch",
        "1 large boxy olive-drab Cordura demolition thigh pouch with twin buckled thigh straps on outer LEFT (+X) thigh",
    ],
    "character_right_neg_x": [
        "flush capped gas-mask inhalation port on Character RIGHT (-X) cheek (NO filter canister)",
        "brushed gunmetal/steel D-ring carabiner clipped to upper RIGHT (-X) shoulder strap",
        "compact matte-charcoal side pouch on RIGHT (-X) flank of cummerbund",
        "1 slim narrow matte-charcoal vertical drop-leg carrier with twin buckled thigh straps on outer RIGHT (-X) thigh",
    ],
    "central_symmetric": [
        "matte-black FAST/EOD ballistic helmet shell with NVG shroud, side ARC rails, rear occipital Velcro band, and bilateral earcup comms pods",
        "smoked tinted ballistic goggles with elastic strap wrapping around helmet shell",
        "heavy matte-charcoal ballistic neck collar around gas-mask base",
        "center-front 6-round 12ga elastic shotgun shell strip (dark crimson/oxblood hulls, metallic brass rims UP)",
        "3 front double mag pouches across lower chest plate carrier",
        "contoured matte-charcoal MOLLE ballistic groin protector flap",
        "rear drag handle loop under collar, wide rear Velcro ID panel, 5 MOLLE rows, and 2 wide lower-back demolition/utility pouches with Fastex buckles",
        "symmetric digital urban-camo combat shirt sleeves & pants, dark charcoal deltoid pauldrons with loop Velcro patches, and matte-black posterior elbow pads with twin arm straps",
        "bilateral heavy matte-charcoal knee caps + full-length ribbed shin greaves + twin rear retention straps/buckles + armored metatarsal instep plates",
        "dead-flat zero-heel matte-black leather & Vibram-lug military combat boots resting flush at Z=0.000000 m (bare sole at Z=0.036 m)",
        "STRICTLY WEAPONLESS matte-black hard-knuckle tactical gloves on BOTH hands (full 15/15 Mixamo finger articulation L->R)",
    ],
}

# Material color swatch sampling spec (17 distinct Jax materials).
# Normalized image coords use TOP-LEFT origin (0,0) -> BOTTOM-RIGHT (1,1).
# All PBR defaults enforce sheen_weight = 0.0, roughness >= 0.045, coat_roughness >= 0.045.
MATERIAL_SWATCH_SPECS = {
    "camo_urban_dark": {
        "view": "front",
        "cx": 0.418, "cy": 0.525, "half_px": 4, "mode": "median",
        "roughness": 0.86, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Digital urban camo dark slate-grey pixel block (front right thigh BDU ripstop)",
    },
    "camo_urban_mid": {
        "view": "front",
        "cx": 0.553, "cy": 0.525, "half_px": 4, "mode": "median",
        "roughness": 0.86, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Digital urban camo mid slate-grey pixel block (front left thigh BDU ripstop)",
    },
    "camo_urban_light": {
        "view": "front",
        "cx": 0.581, "cy": 0.635, "half_px": 4, "mode": "median",
        "roughness": 0.85, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Digital urban camo light cool-grey pixel block (front left thigh above knee pad)",
    },
    "camo_urban_charcoal": {
        "view": "front",
        "cx": 0.454, "cy": 0.527, "half_px": 3, "mode": "darkest_q35",
        "roughness": 0.88, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.46,
        "desc": "Digital urban camo deepest charcoal/near-black pixel block (inner right thigh BDU)",
    },
    "vest_ballistic_charcoal": {
        "view": "front",
        "cx": 0.488, "cy": 0.373, "half_px": 6, "mode": "median",
        "roughness": 0.82, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Heavy 1000D matte-charcoal ballistic vest plate carrier / center double mag pouch flap",
    },
    "molle_charcoal": {
        "view": "front",
        "cx": 0.488, "cy": 0.463, "half_px": 4, "mode": "median",
        "roughness": 0.86, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Matte-charcoal PALS/MOLLE webbing bar stitched across groin protector & carrier",
    },
    "helmet_matte_black": {
        "view": "front",
        "cx": 0.494, "cy": 0.055, "half_px": 6, "mode": "median",
        "roughness": 0.52, "metallic": 0.05, "sheen": 0.0, "sss": 0.0, "coat": 0.06, "coat_roughness": 0.38,
        "desc": "Matte-black ballistic FAST/EOD-9 helmet shell dome with subtle field scuff variation",
    },
    "goggle_lens_smoked": {
        "view": "front",
        "cx": 0.471, "cy": 0.119, "half_px": 5, "mode": "median",
        "roughness": 0.065, "metallic": 0.08, "sheen": 0.0, "sss": 0.0, "coat": 0.90, "coat_roughness": 0.055,
        "desc": "Dark smoked tinted polycarbonate ballistic goggle lens",
    },
    "gasmask_rubber_black": {
        "view": "front",
        "cx": 0.527, "cy": 0.174, "half_px": 4, "mode": "darkest_q35",
        "roughness": 0.58, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.10, "coat_roughness": 0.36,
        "desc": "Matte-black vulcanized elastomer respirator gas-mask facepiece & left filter canister",
    },
    "shotgun_shell_crimson": {
        "view": "front",
        "cx": 0.483, "cy": 0.284, "half_px": 3, "mode": "chroma_red",
        "roughness": 0.38, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.22, "coat_roughness": 0.24,
        "desc": "Dark crimson/oxblood 12ga shotgun shell polymer hull peeking below elastic retention band",
    },
    "shotgun_shell_brass": {
        "view": "front",
        "cx": 0.484, "cy": 0.260, "half_px": 3, "mode": "chroma_gold",
        "roughness": 0.24, "metallic": 0.92, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.20,
        "desc": "Metallic brass rims facing UP on the 6-round center-chest 12ga shell holder",
    },
    "carabiner_gunmetal": {
        "view": "front",
        "cx": 0.425, "cy": 0.221, "half_px": 2, "mode": "brightest_q75",
        "roughness": 0.30, "metallic": 0.88, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.24,
        "desc": "Brushed gunmetal/steel D-ring carabiner clipped to Character RIGHT (-X) shoulder strap",
    },
    "radio_body_black": {
        "view": "left_profile",
        "cx": 0.482, "cy": 0.205, "half_px": 4, "mode": "median",
        "roughness": 0.48, "metallic": 0.06, "sheen": 0.0, "sss": 0.0, "coat": 0.08, "coat_roughness": 0.34,
        "desc": "Matte-black tactical shoulder radio handset body & PTT switch on Character LEFT (+X)",
    },
    "thigh_pouch_olive": {
        "view": "front",
        "cx": 0.635, "cy": 0.580, "half_px": 7, "mode": "median",
        "roughness": 0.84, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Olive-drab 1000D Cordura boxy demolition thigh pouch on Character LEFT (+X) ONLY",
    },
    "greave_polymer_charcoal": {
        "view": "front",
        "cx": 0.415, "cy": 0.820, "half_px": 6, "mode": "median",
        "roughness": 0.48, "metallic": 0.05, "sheen": 0.0, "sss": 0.0, "coat": 0.08, "coat_roughness": 0.34,
        "desc": "Heavy injection-molded matte-charcoal ribbed shin greave & knee cap armor",
    },
    "boot_leather_black": {
        "view": "front",
        "cx": 0.574, "cy": 0.926, "half_px": 5, "mode": "darkest_q35",
        "roughness": 0.62, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.06, "coat_roughness": 0.38,
        "desc": "Matte-black full-grain leather military combat boot upper above flat Vibram lug sole",
    },
    "glove_knuckle_black": {
        "view": "left_profile",
        "cx": 0.502, "cy": 0.514, "half_px": 5, "mode": "darkest_q35",
        "roughness": 0.46, "metallic": 0.06, "sheen": 0.0, "sss": 0.0, "coat": 0.14, "coat_roughness": 0.28,
        "desc": "Matte-black molded hard-knuckle armor plate & tactical glove leather",
    },
}


def srgb_to_linear_channel(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def rgb_to_hex(rgb01: list[float]) -> str:
    r, g, b = (int(round(max(0.0, min(1.0, x)) * 255.0)) for x in rgb01)
    return f"#{r:02X}{g:02X}{b:02X}"


def load_image_topdown_rgb(path: Path) -> np.ndarray:
    """Load RGB image as float32 [0..1] array with shape (H, W, 3), row 0 = TOP.

    Verified empirically in Blender 5.3.1: image.pixels holds raw sRGB byte/255 values
    for JPEG files loaded with default 'sRGB' colorspace.
    """
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = img.size
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        arr = buf.reshape((h, w, 4))[:, :, :3]
        return np.flipud(arr).copy()
    finally:
        bpy.data.images.remove(img)


def save_debug_rgb(arr: np.ndarray, out_path: Path) -> None:
    h, w, _ = arr.shape
    img = bpy.data.images.new(out_path.stem, width=w, height=h, alpha=False)
    try:
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[:, :, :3] = np.clip(np.flipud(arr), 0.0, 1.0)
        img.pixels.foreach_set(rgba.ravel())
        img.filepath_raw = str(out_path)
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)


def _box_blur_2d(img: np.ndarray, radius: int) -> np.ndarray:
    """Fast separable box blur using cumulative sums (zero scipy dependency)."""
    r = int(radius)
    if r <= 0:
        return img.copy()
    pad_y = np.pad(img, ((r, r), (0, 0)), mode="edge")
    csy = np.cumsum(pad_y, axis=0, dtype=np.float64)
    csy = np.vstack([np.zeros((1, img.shape[1]), dtype=np.float64), csy])
    by = (csy[2 * r + 1 :] - csy[: -(2 * r + 1)]) / float(2 * r + 1)

    pad_x = np.pad(by, ((0, 0), (r, r)), mode="edge")
    csx = np.cumsum(pad_x, axis=1, dtype=np.float64)
    csx = np.hstack([np.zeros((img.shape[0], 1), dtype=np.float64), csx])
    bx = (csx[:, 2 * r + 1 :] - csx[:, : -(2 * r + 1)]) / float(2 * r + 1)
    return bx.astype(np.float32)


def segment_silhouette(arr: np.ndarray, is_profile: bool = False) -> tuple[np.ndarray, int, int, float]:
    """Segment dark charcoal / digital urban camo EOD operator cleanly from dark grey studio backdrop.

    Immune to smooth studio wall spotlight vignettes and soft floor contact shadows by combining:
      1. Vignette-invariant high-frequency energy & Sobel gradient (camo blocks, armor seams, lug soles),
      2. Signed positive AND negative luminance delta vs fitted radial studio backdrop (catches dark matte-black
         helmet, gas mask, vest, greaves & boots darker than the lit wall as well as light camo blocks brighter),
      3. Subtle chroma delta (olive-drab thigh pouch, brass shells, crimson hulls),
      4. Exterior border flood-fill to seal dark matte-black armor interiors while keeping leg gap cleanly background.
    Returns (mask_bool_H_W, y_top, y_bot, center_x).
    """
    from collections import deque

    h, w, _ = arr.shape
    lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    chroma = np.max(arr, axis=2) - np.min(arr, axis=2)

    blur9 = _box_blur_2d(lum, 4)
    hf = _box_blur_2d(np.abs(lum - blur9), 2)
    gy = np.zeros_like(lum)
    gx = np.zeros_like(lum)
    gy[1:-1, :] = np.abs(lum[2:, :] - lum[:-2, :]) * 0.5
    gx[:, 1:-1] = np.abs(lum[:, 2:] - lum[:, :-2]) * 0.5
    grad = np.hypot(gx, gy)

    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    xn = (xx - w * 0.5) / (w * 0.5)
    yn = yy / float(h)

    top_prof = np.median(lum[6:26, :], axis=0)
    edge_top = 0.5 * (float(np.median(top_prof[8:28])) + float(np.median(top_prof[w - 28 : w - 8])))
    center_top = float(np.median(top_prof[w // 2 - 60 : w // 2 + 60]))
    spot_amp = max(0.0, center_top - edge_top)

    bg_l = np.median(lum[:, 8:28], axis=1)[:, None]
    bg_r = np.median(lum[:, w - 28 : w - 8], axis=1)[:, None]
    t_x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    bg_lin = bg_l * (1.0 - t_x) + bg_r * t_x
    spot_shape = np.exp(-((xn / 0.65) ** 2))
    bg_est = bg_lin + spot_amp * spot_shape * np.clip(1.0 - yn, 0.25, 1.0)
    lum_diff = lum - bg_est

    in_floor = yy >= 0.72 * h
    in_arm_band = (yy >= 0.16 * h) & (yy <= 0.36 * h)
    # Wall region: smooth grey studio wall has |lum_diff| < 0.025 and near-zero hf/grad;
    # Jax dark armor, urban camo blocks, olive pouch & brass shells trigger sharply.
    fg_wall = (
        (lum_diff > 0.055)
        | (lum_diff < -0.075)
        | (chroma > 0.065)
        | (hf > np.where(in_arm_band, 0.0068, 0.0088))
        | (grad > 0.0138)
        | ((np.abs(lum_diff) > 0.040) & (grad > 0.0075))
    )
    # Floor region (y >= 0.72*h): reject smooth lit floor gradient and soft cast shadow;
    # capture ribbed greaves & flat combat boots via crisp hf/grad + dark sole contact edges.
    boot_half_frac = 0.145 if is_profile else 0.175
    near_boots = np.abs(xx - w * 0.5) <= w * boot_half_frac
    in_sole_band = yy >= 0.91 * h
    fg_floor = near_boots & (
        (hf > 0.0135)
        | (grad > 0.0205)
        | (lum_diff > 0.095)
        | ((lum_diff < -0.205) & (grad > 0.0095))
        | (in_sole_band & ((hf > 0.0125) | (grad > 0.0190)))
    )
    mask = np.where(in_floor, fg_floor, fg_wall)
    mask[:24, :] = False
    mask[h - 14 :, :] = False
    mask[:, :18] = False
    mask[:, w - 18 :] = False

    def dilate3(m: np.ndarray) -> np.ndarray:
        out = m.copy()
        out[1:, :] |= m[:-1, :]
        out[:-1, :] |= m[1:, :]
        out[:, 1:] |= m[:, :-1]
        out[:, :-1] |= m[:, 1:]
        return out

    def erode3(m: np.ndarray) -> np.ndarray:
        out = m.copy()
        out[1:, :] &= m[:-1, :]
        out[:-1, :] &= m[1:, :]
        out[:, 1:] &= m[:, :-1]
        out[:, :-1] &= m[:, 1:]
        return out

    mask = dilate3(dilate3(dilate3(mask)))
    mask = erode3(erode3(erode3(mask)))
    mask = dilate3(erode3(mask))

    mh, mw = h // 2, w // 2
    small = mask[::2, ::2]
    visited = np.zeros((mh, mw), dtype=bool)
    best_comp = []
    for sy in range(mh):
        row = small[sy]
        if not np.any(row):
            continue
        for sx in np.where(row & (~visited[sy]))[0]:
            sx = int(sx)
            q = deque([(sy, sx)])
            visited[sy, sx] = True
            comp = [(sy, sx)]
            while q:
                cy, cx = q.popleft()
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < mh and 0 <= nx < mw and small[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
                        comp.append((ny, nx))
            if len(comp) > len(best_comp):
                best_comp = comp

    keep_small = np.zeros((mh, mw), dtype=bool)
    if best_comp:
        ys_c, xs_c = zip(*best_comp)
        keep_small[list(ys_c), list(xs_c)] = True

    ext = np.zeros((mh, mw), dtype=bool)
    q_ext = deque()
    for sx in range(mw):
        for sy in (0, mh - 1):
            if not keep_small[sy, sx] and not ext[sy, sx]:
                ext[sy, sx] = True
                q_ext.append((sy, sx))
    for sy in range(mh):
        for sx in (0, mw - 1):
            if not keep_small[sy, sx] and not ext[sy, sx]:
                ext[sy, sx] = True
                q_ext.append((sy, sx))
    while q_ext:
        cy, cx = q_ext.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < mh and 0 <= nx < mw and (not keep_small[ny, nx]) and (not ext[ny, nx]):
                ext[ny, nx] = True
                q_ext.append((ny, nx))

    filled_small = ~ext
    keep_full = np.repeat(np.repeat(filled_small, 2, axis=0), 2, axis=1)
    mask = erode3(dilate3(keep_full))

    final_rows = np.where(np.sum(mask, axis=1) >= 8)[0]
    y_top = int(final_rows[0])
    y_bot = int(final_rows[-1])
    head_band = mask[int(y_top + 0.02 * (y_bot - y_top)) : int(y_top + 0.11 * (y_bot - y_top)), :]
    xs_head = np.where(head_band)[1]
    center_x = float(np.median(xs_head)) if len(xs_head) else w * 0.5
    return mask, y_top, y_bot, center_x


def extract_glb_skeleton() -> dict:
    """Import jax_eod.glb (read-only) and extract exact Mixamo joint coordinates and mesh bounds."""
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(GLB_PATH))

    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if not arms:
        raise RuntimeError(f"No armature found in {GLB_PATH}")
    arm = arms[0]

    bones = {}
    hierarchy = []
    for b in arm.data.bones:
        h = arm.matrix_world @ b.head_local
        t = arm.matrix_world @ b.tail_local
        short = b.name.split(":")[-1]
        parent_name = b.parent.name if b.parent else None
        bones[b.name] = {
            "short_name": short,
            "parent": parent_name,
            "head_m": [round(h.x, 5), round(h.y, 5), round(h.z, 5)],
            "tail_m": [round(t.x, 5), round(t.y, 5), round(t.z, 5)],
            "length_m": round((t - h).length, 5),
            "use_deform": bool(b.use_deform),
        }
        hierarchy.append(b.name)

    mesh_bounds = {}
    overall_max_z = 0.0
    overall_min_z = 99.0
    for o in bpy.data.objects:
        if o.type != "MESH" or o.name.lower().startswith("icosphere"):
            continue
        pts = [o.matrix_world @ v.co for v in o.data.vertices]
        if not pts:
            continue
        z0 = min(p.z for p in pts)
        z1 = max(p.z for p in pts)
        overall_min_z = min(overall_min_z, z0)
        overall_max_z = max(overall_max_z, z1)
        mesh_bounds[o.name] = {
            "verts": len(o.data.vertices),
            "polys": len(o.data.polygons),
            "x_range_m": [round(min(p.x for p in pts), 4), round(max(p.x for p in pts), 4)],
            "y_range_m": [round(min(p.y for p in pts), 4), round(max(p.y for p in pts), 4)],
            "z_range_m": [round(z0, 4), round(z1, 4)],
        }

    def bpos(suffix: str, use_tail: bool = False):
        for _k, v in bones.items():
            if v["short_name"] == suffix:
                return v["tail_m"] if use_tail else v["head_m"]
        return None

    def dist(a, b) -> float:
        return round(math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))), 5)

    summary = {
        "source_glb": "public/assets/models/jax_eod.glb",
        "armature_name": arm.name,
        "joint_count": len(bones),
        "joint_order": hierarchy,
        "bones": bones,
        "meshes": mesh_bounds,
        "overall_mesh_min_z_m": round(overall_min_z, 5),
        "overall_mesh_max_z_m": round(overall_max_z, 5),
        "measured_landmarks": {
            "Hips_z": bpos("Hips")[2],
            "Hip_half_x": round(abs(bpos("LeftUpLeg")[0]), 5),
            "LeftUpLeg_z": bpos("LeftUpLeg")[2],
            "Knee_z": bpos("LeftLeg")[2],
            "Ankle_z": bpos("LeftFoot")[2],
            "ToeBase_z": bpos("LeftToeBase")[2],
            "Neck_z": bpos("Neck")[2],
            "Head_z": bpos("Head")[2],
            "HeadTop_End_z": bpos("HeadTop_End")[2] if bpos("HeadTop_End") else None,
            "HeadTop_End_tail_z": bpos("HeadTop_End", use_tail=True)[2] if bpos("HeadTop_End", use_tail=True) else None,
            "Shoulder_arm_z": bpos("LeftArm")[2],
            "Shoulder_arm_half_x": round(abs(bpos("LeftArm")[0]), 5),
            "Wrist_half_x": round(abs(bpos("LeftHand")[0]), 5),
            "UpperArm_len": dist(bpos("LeftArm"), bpos("LeftForeArm")),
            "ForeArm_len": dist(bpos("LeftForeArm"), bpos("LeftHand")),
            "Wrist_to_Middle1_len": dist(bpos("LeftHand"), bpos("LeftHandMiddle1")),
            "Thigh_len": dist(bpos("LeftUpLeg"), bpos("LeftLeg")),
            "Shin_len": dist(bpos("LeftLeg"), bpos("LeftFoot")),
        },
    }
    return summary


def sample_swatch(arr: np.ndarray, spec: dict) -> dict:
    h, w, _ = arr.shape
    cx = int(round(spec["cx"] * w))
    cy = int(round(spec["cy"] * h))
    hp = int(spec["half_px"])
    x0, x1 = max(0, cx - hp), min(w, cx + hp + 1)
    y0, y1 = max(0, cy - hp), min(h, cy + hp + 1)
    patch = arr[y0:y1, x0:x1, :].reshape((-1, 3))
    lum = 0.2126 * patch[:, 0] + 0.7152 * patch[:, 1] + 0.0722 * patch[:, 2]
    mode = spec["mode"]

    if mode == "median":
        rgb = np.median(patch, axis=0)
    elif mode == "darkest_q25":
        thr = np.quantile(lum, 0.30)
        sel = patch[lum <= thr]
        rgb = np.median(sel, axis=0) if len(sel) else np.median(patch, axis=0)
    elif mode == "darkest_q35":
        thr = np.quantile(lum, 0.35)
        sel = patch[lum <= thr]
        rgb = np.median(sel, axis=0) if len(sel) else np.median(patch, axis=0)
    elif mode == "brightest_q75":
        thr = np.quantile(lum, 0.65)
        sel = patch[lum >= thr]
        rgb = np.median(sel, axis=0) if len(sel) else np.median(patch, axis=0)
    elif mode == "chroma_red":
        red_ex = patch[:, 0] - 0.5 * (patch[:, 1] + patch[:, 2])
        r_thr = np.quantile(red_ex, 0.50)
        l_thr = np.quantile(lum, 0.65)
        sel = patch[(red_ex >= r_thr) & (lum <= l_thr)]
        rgb = np.median(sel, axis=0) if len(sel) else np.median(patch[red_ex >= r_thr], axis=0)
    elif mode == "chroma_gold":
        gold = 0.5 * (patch[:, 0] + patch[:, 1]) - patch[:, 2]
        g_thr = np.quantile(gold, 0.55)
        sel = patch[gold >= g_thr]
        rgb = np.median(sel, axis=0) if len(sel) else np.median(patch, axis=0)
    else:
        rgb = np.median(patch, axis=0)

    std = np.std(patch, axis=0)
    srgb = [round(float(x), 4) for x in rgb]
    linear = [round(srgb_to_linear_channel(x), 5) for x in srgb]
    return {
        "srgb_hex": rgb_to_hex(srgb),
        "srgb_rgb": srgb,
        "linear_rgb": linear,
        "patch_std_srgb": [round(float(x), 4) for x in std],
        "sample_source": {
            "view": spec["view"],
            "pixel_box": [x0, y0, x1, y1],
            "norm_center": [spec["cx"], spec["cy"]],
            "mode": mode,
        },
        "pbr": {
            "roughness": max(0.045, float(spec["roughness"])),
            "metallic": float(spec["metallic"]),
            "sheen_weight": 0.0,
            "subsurface_weight": float(spec["sss"]),
            "coat_weight": float(spec["coat"]),
            "coat_roughness": max(0.045, float(spec.get("coat_roughness", 0.35))),
        },
        "description": spec["desc"],
    }


def extract_silhouettes_and_swatches(debug_dir: Path | None = None) -> tuple[dict, dict]:
    views = {}
    masks = {}
    calibs = {}
    # Outer silhouette top in all 3 ortho refs is the ballistic EOD-9 helmet crown (1.950 m over 1.925 m bare crown)
    helmeted_crown_z = SPEC_CANONICAL["height_helmeted_crown_z_m"]

    for vname, fname, is_profile in [
        ("front", "front.jpg", False),
        ("left_profile", "left_profile.jpg", True),
        ("back", "back.jpg", False),
    ]:
        arr = load_image_topdown_rgb(REFS_DIR / fname)
        mask, y_top, y_bot, cx = segment_silhouette(arr, is_profile=is_profile)
        h_px = max(1, y_bot - y_top)
        views[vname] = arr
        masks[vname] = mask
        calibs[vname] = {
            "image_size_px": [int(arr.shape[1]), int(arr.shape[0])],
            "y_top_px": y_top,
            "y_bot_px": y_bot,
            "height_px": h_px,
            "center_x_px": round(cx, 2),
            "px_per_meter": round(h_px / helmeted_crown_z, 3),
        }

    def row_spans(mask: np.ndarray, calib: dict, z_m: float, half_band_px: int = 3, x_clip_m: float | None = None):
        y_c = int(round(calib["y_bot_px"] - z_m * calib["px_per_meter"]))
        if y_c < 0 or y_c >= mask.shape[0]:
            return None
        y0 = max(0, y_c - half_band_px)
        y1 = min(mask.shape[0], y_c + half_band_px + 1)
        band = mask[y0:y1, :]
        cx = calib["center_x_px"]
        if x_clip_m is not None:
            half_w_px = x_clip_m * calib["px_per_meter"]
            cols = np.arange(mask.shape[1])
            keep = np.abs(cols - cx) <= half_w_px
            band = band & keep[None, :]
        xs = np.where(np.any(band, axis=0))[0]
        if len(xs) == 0:
            return None
        ppm = calib["px_per_meter"]
        return {
            "width_m": round(float(xs[-1] - xs[0]) / ppm, 4),
            "min_m": round(float(xs[0] - cx) / ppm, 4),
            "max_m": round(float(xs[-1] - cx) / ppm, 4),
        }

    def z_zone_note(z: float) -> str:
        if z < 0.05:
            return "flat notched Vibram lug outsole (Z=0.000 m; bare sole Z=0.036 m)"
        if z < 0.16:
            return "matte-black leather combat boot upper & armored metatarsal instep plate"
        if z < 0.44:
            return "full-length ribbed matte-charcoal shin greave + twin rear calf straps"
        if z < 0.64:
            return "heavy matte-charcoal molded knee cap armor & rear retention straps"
        if z < 0.96:
            return "digital urban camo thighs; LEFT (+X) boxy olive demolition pouch / RIGHT (-X) slim charcoal carrier"
        if z < 1.12:
            return "ballistic waist belt, contoured MOLLE groin flap & hips"
        if z < 1.38:
            return "ballistic carrier lower chest, 3 front double mag pouches, side pouches & 2 lower-back utility pouches"
        if z < 1.56:
            return "upper chest 6-shell 12ga strip, RIGHT carabiner, LEFT radio handset/PTT, deltoid pauldrons & T-pose arms/gloves"
        if z < 1.66:
            return "thick matte-charcoal ballistic neck collar & rear drag handle"
        if z < 1.84:
            return "gas mask w/ SINGLE LEFT (+X) filter canister, smoked goggles, earcup comms & lower helmet"
        if z <= 1.955:
            return "matte-black FAST/EOD-9 helmet dome crown (1.950 m helmeted over 1.925 m bare crown)"
        return "above helmeted crown (1.96 m ceiling check)"

    # 5 cm vertical increments Z = 0.00..1.95 m plus exact 1.925 m bare crown & 1.96 m ceiling
    zs = [round(i * 0.05, 2) for i in range(40)]  # 0.00 .. 1.95
    for extra in (1.925, 1.96):
        if extra not in zs:
            zs.append(extra)
    zs = sorted(zs)

    slices = []
    for z in zs:
        in_tpose_arm_band = 1.24 <= z <= 1.58
        in_thigh_pouch_band = 0.68 <= z <= 1.02
        clip_m = 0.30 if in_tpose_arm_band else (0.24 if in_thigh_pouch_band else None)
        f_full = row_spans(masks["front"], calibs["front"], z, x_clip_m=None)
        f_body = row_spans(masks["front"], calibs["front"], z, x_clip_m=clip_m)
        b_full = row_spans(masks["back"], calibs["back"], z, x_clip_m=None)
        b_body = row_spans(masks["back"], calibs["back"], z, x_clip_m=clip_m)
        lp = row_spans(masks["left_profile"], calibs["left_profile"], z, x_clip_m=None)

        extra_note = ""
        if 0.72 <= z <= 1.52:
            extra_note += " (left_profile arm hangs down beside torso)"
        if 0.68 <= z <= 0.98:
            extra_note += " (LEFT +X olive demolition pouch & RIGHT -X slim charcoal carrier extend beyond thigh)"

        slices.append({
            "z_m": z,
            "front_width_m": f_body["width_m"] if f_body else 0.0,
            "front_full_span_m": f_full["width_m"] if f_full else 0.0,
            "front_full_min_x_m": f_full["min_m"] if f_full else 0.0,
            "front_full_max_x_m": f_full["max_m"] if f_full else 0.0,
            "back_width_m": b_body["width_m"] if b_body else 0.0,
            "back_full_span_m": b_full["width_m"] if b_full else 0.0,
            "left_profile_depth_m": lp["width_m"] if lp else 0.0,
            "profile_front_neg_y_m": lp["min_m"] if lp else 0.0,
            "profile_back_pos_y_m": lp["max_m"] if lp else 0.0,
            "note": z_zone_note(z) + extra_note,
        })

    # Arm taper R(x) along extended T-pose arms in front view (Z = 1.24..1.58 m)
    f_mask = masks["front"]
    f_cal = calibs["front"]
    ppm = f_cal["px_per_meter"]
    cx = f_cal["center_x_px"]
    y_arm_top = int(round(f_cal["y_bot_px"] - 1.58 * ppm))
    y_arm_bot = int(round(f_cal["y_bot_px"] - 1.24 * ppm))
    arm_taper = []
    for x_abs in [0.22, 0.28, 0.34, 0.40, 0.48, 0.56, 0.64, 0.72, 0.80, 0.88]:
        entry = {"x_abs_m": round(x_abs, 2)}
        for side_key, sign in [("left_pos_x_sleeve", +1.0), ("right_neg_x_sleeve", -1.0)]:
            px_x = int(round(cx + sign * x_abs * ppm))
            if 0 <= px_x < f_mask.shape[1]:
                ys = np.where(f_mask[max(0, y_arm_top) : min(f_mask.shape[0], y_arm_bot), px_x])[0]
                if len(ys) >= 2:
                    y0_px = max(0, y_arm_top) + int(ys[0])
                    y1_px = max(0, y_arm_top) + int(ys[-1])
                    thick = (y1_px - y0_px) / ppm
                    z_mid = (f_cal["y_bot_px"] - 0.5 * (y0_px + y1_px)) / ppm
                    entry[side_key] = {
                        "diameter_z_m": round(thick, 4),
                        "radius_z_m": round(thick * 0.5, 4),
                        "z_center_m": round(z_mid, 4),
                    }
        arm_taper.append(entry)

    # Leg single-column widths & inner gap (Z = 0.05..0.76 m, clipped to inner +-0.25 m to exclude thigh pouches)
    leg_profile = []
    clip_px = int(round(0.25 * ppm))
    for z in [0.05, 0.12, 0.20, 0.30, 0.40, 0.50, 0.56, 0.64, 0.72]:
        y_px = int(round(f_cal["y_bot_px"] - z * ppm))
        row = f_mask[max(0, y_px - 2) : min(f_mask.shape[0], y_px + 3), :]
        rsum = np.any(row, axis=0)
        cxi = int(round(cx))
        r_lo = max(0, cxi - clip_px)
        l_hi = min(f_mask.shape[1], cxi + clip_px)
        r_xs = np.where(rsum[r_lo:cxi])[0] + r_lo
        l_xs = np.where(rsum[cxi:l_hi])[0] + cxi
        if len(r_xs) and len(l_xs):
            gap_m = max(0.0, (int(l_xs[0]) - int(r_xs[-1])) / ppm)
            leg_profile.append({
                "z_m": z,
                "right_leg_width_m": round((int(r_xs[-1]) - int(r_xs[0])) / ppm, 4),
                "left_leg_width_m": round((int(l_xs[-1]) - int(l_xs[0])) / ppm, 4),
                "inner_gap_m": round(gap_m, 4),
            })

    materials = {}
    for mname, spec in MATERIAL_SWATCH_SPECS.items():
        materials[mname] = sample_swatch(views[spec["view"]], spec)

    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        for vname in ["front", "left_profile", "back"]:
            dbg = views[vname].copy()
            m = masks[vname]
            edge = m & (
                (~np.roll(m, 1, axis=0))
                | (~np.roll(m, -1, axis=0))
                | (~np.roll(m, 1, axis=1))
                | (~np.roll(m, -1, axis=1))
            )
            dbg[edge] = np.array([0.1, 0.95, 0.25], dtype=np.float32)
            yt, yb = calibs[vname]["y_top_px"], calibs[vname]["y_bot_px"]
            dbg[max(0, yt - 1) : yt + 2, :] = np.array([1.0, 0.85, 0.1], dtype=np.float32)
            dbg[max(0, yb - 1) : yb + 2, :] = np.array([1.0, 0.35, 0.1], dtype=np.float32)
            for _mname, mat in materials.items():
                src = mat["sample_source"]
                if src["view"] != vname:
                    continue
                x0, y0, x1, y1 = src["pixel_box"]
                col = np.array([1.0, 0.12, 0.12], dtype=np.float32)
                dbg[y0 : min(dbg.shape[0], y0 + 2), x0:x1] = col
                dbg[max(0, y1 - 2) : y1, x0:x1] = col
                dbg[y0:y1, x0 : min(dbg.shape[1], x0 + 2)] = col
                dbg[y0:y1, max(0, x1 - 2) : x1] = col
            save_debug_rgb(dbg, debug_dir / f"debug_{vname}.png")

    silhouette_data = {
        "calibration": calibs,
        "height_reference_m": helmeted_crown_z,
        "bare_head_crown_z_m": SPEC_CANONICAL["height_bare_crown_z_m"],
        "helmeted_crown_z_m": helmeted_crown_z,
        "notes": (
            "front.jpg and back.jpg are strict weaponless T-pose orthographics calibrated to helmeted_crown_z_m=1.950 m "
            "(~2.5 cm EOD-9/FAST helmet shell loft over canonical bare_head_crown_z_m=1.925 m; bare sole Z=0.036 m). "
            "front_width_m clips extended arms (Z=1.24..1.58 m) and outer thigh pouches (Z=0.68..1.02 m) to report pure "
            "torso/hip width; front_full_span_m retains full unclipped extent. left_profile.jpg shows Jax's LEFT profile "
            "facing viewer-LEFT (-Y) with his LEFT arm (+X) hanging beside the torso."
        ),
        "vertical_slices_5cm": slices,
        "arm_taper": arm_taper,
        "leg_profile": leg_profile,
    }
    return silhouette_data, materials


def build_reconciliation(glb_meas: dict, spec: dict, joint_count: int, mesh_max_z: float) -> dict:
    sl = spec["landmarks_z_m"]
    seg = spec["segment_lengths_m"]
    hw = spec["half_widths_x_m"]
    return {
        "glb_joint_count_vs_mpfb_mixamo": {
            "glb_joints": joint_count,
            "mpfb_builtin_mixamo_joints": 52,
            "difference": (
                "jax_eod.glb includes mixamorig:HeadTop_End (53rd leaf bone) when joint_count==53; "
                "base_body must retain all 53 deform bones including HeadTop_End after MPFB Mixamo rig import."
            ),
        },
        "height_warning": (
            f"jax_eod.glb overall mesh height is {mesh_max_z:.4f} m (legacy Mixamo EOD body, "
            f"{mesh_max_z - sl['Crown_helmeted']:+.4f} m vs canonical Row 05 helmeted 1.950 m). "
            "Author new AAA base body + rig strictly to canonical Row 05 metric targets!"
        ),
        "deltas_glb_minus_spec_m": {
            "Mesh_max_z_vs_helmeted_crown": round(mesh_max_z - sl["Crown_helmeted"], 4),
            "Mesh_max_z_vs_bare_crown": round(mesh_max_z - sl["Crown_bare"], 4),
            "Hips_z_vs_live": round(glb_meas["Hips_z"] - sl["Hips_live"], 4),
            "Hips_z_vs_sheet": round(glb_meas["Hips_z"] - sl["Hips_sheet"], 4),
            "Hip_half_x": round(glb_meas["Hip_half_x"] - hw["Hip_joint"], 4),
            "Knee_z_vs_live": round(glb_meas["Knee_z"] - sl["Knee_live"], 4),
            "Knee_z_vs_sheet": round(glb_meas["Knee_z"] - sl["Knee_sheet"], 4),
            "Ankle_z": round(glb_meas["Ankle_z"] - sl["Ankle"], 4),
            "Neck_z": round(glb_meas["Neck_z"] - sl["Neck"], 4),
            "HeadTop_End_z_vs_bare_crown": (
                round(glb_meas["HeadTop_End_z"] - sl["Crown_bare"], 4)
                if glb_meas.get("HeadTop_End_z") is not None
                else None
            ),
            "HeadTop_End_tail_z_vs_bare_crown": (
                round(glb_meas["HeadTop_End_tail_z"] - sl["Crown_bare"], 4)
                if glb_meas.get("HeadTop_End_tail_z") is not None
                else None
            ),
            "HeadTop_End_z_vs_helmeted_crown": (
                round(glb_meas["HeadTop_End_z"] - sl["Crown_helmeted"], 4)
                if glb_meas.get("HeadTop_End_z") is not None
                else None
            ),
            "Shoulder_arm_z": round(glb_meas["Shoulder_arm_z"] - sl["Shoulder"], 4),
            "Shoulder_arm_half_x": round(glb_meas["Shoulder_arm_half_x"] - hw["Shoulder_joint"], 4),
            "UpperArm_len": round(glb_meas["UpperArm_len"] - seg["UpperArm"], 4),
            "ForeArm_len": round(glb_meas["ForeArm_len"] - seg["ForeArm"], 4),
            "Wrist_to_Middle1_vs_Palm": round(glb_meas["Wrist_to_Middle1_len"] - seg["Wrist_to_Palm"], 4),
            "Thigh_len": round(glb_meas["Thigh_len"] - seg["Thigh"], 4),
            "Shin_len": round(glb_meas["Shin_len"] - seg["Shin"], 4),
        },
        "canonical_decision": (
            "Author the new AAA base body + Mixamo rig to canonical 00_Master_Rig_Standards row 05 "
            "metric targets (helmeted crown Z=1.950 m, bare crown Z=1.925 m, bare sole Z=0.036 m, "
            "Neck Z=1.638 m, Shoulder Z=1.537 +/-0.216 m [outer 0.300 m], Hips Z=1.045 +/-0.114 m [sheet 0.998 m], "
            "Knee Z=0.558 m [sheet 0.515 m], Ankle Z=0.136 m, UpperArm=0.302 m, ForeArm=0.304 m, "
            "Thigh=0.455 m, Shin=0.427 m, Wrist->Palm=0.106 m) while retaining all 53 Mixamo deform bones "
            "(including mixamorig:HeadTop_End) for drop-in Three.js compatibility."
        ),
    }


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug-dir", type=str, default=None)
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    debug_dir = Path(args.debug_dir) if args.debug_dir else None

    glb_skel = extract_glb_skeleton()
    silhouette, materials = extract_silhouettes_and_swatches(debug_dir=debug_dir)
    reconciliation = build_reconciliation(
        glb_skel["measured_landmarks"],
        SPEC_CANONICAL,
        glb_skel["joint_count"],
        glb_skel["overall_mesh_max_z_m"],
    )

    blueprint = {
        "meta": {
            "character": "Jax 'Rhino' Okafor",
            "roster_id": "05",
            "callsign": "RHINO",
            "asset_id": "jax_okafor_aaa",
            "version": "1.0.0",
            "units": "meters",
            "helmeted_crown_height_m": 1.950,
            "bare_crown_height_m": 1.925,
            "bare_sole_z_m": 0.036,
            "blender_version_target": "5.3.1",
            "gltf_toolchain_node_modules": "assets_src/marcus_zero_aaa/tools/node_modules",
            "references": {
                "sheet_4view": "assets_src/jax_okafor_aaa/refs/sheet_4view.jpg",
                "front": "assets_src/jax_okafor_aaa/refs/front.jpg",
                "left_profile": "assets_src/jax_okafor_aaa/refs/left_profile.jpg",
                "back": "assets_src/jax_okafor_aaa/refs/back.jpg",
                "three_quarter": "assets_src/jax_okafor_aaa/refs/three_quarter.jpg",
            },
            "color_space_note": (
                "Empirically verified in Blender 5.3.1: image.pixels holds raw sRGB byte/255 values for JPEG "
                "loads; both srgb_rgb/srgb_hex and accurately converted linear_rgb are provided. "
                "Use linear_rgb for Blender Principled BSDF Base Color inputs and keep sheen_weight=0.0, "
                "roughness>=0.045, coat_roughness>=0.045."
            ),
        },
        "asymmetry_rules": ASYMMETRY_RULES,
        "landmarks": {
            "spec_canonical": SPEC_CANONICAL,
            "glb_measured": glb_skel,
            "reconciliation": reconciliation,
        },
        "silhouette": silhouette,
        "materials": materials,
    }

    OUT_JSON.write_text(json.dumps(blueprint, indent=2) + "\n", encoding="utf-8")
    print(f"[extract_blueprint] Wrote {OUT_JSON} ({OUT_JSON.stat().st_size} bytes)")
    print(
        f"[extract_blueprint] GLB joints: {glb_skel['joint_count']}, "
        f"mesh_max_z: {glb_skel['overall_mesh_max_z_m']}, "
        f"slices: {len(silhouette['vertical_slices_5cm'])}, swatches: {len(materials)}"
    )
    ml = glb_skel["measured_landmarks"]
    print(f"[extract_blueprint] GLB measured: {json.dumps(ml)}")
    print(f"[extract_blueprint] Deltas GLB-Spec: {json.dumps(reconciliation['deltas_glb_minus_spec_m'])}")
    for k, v in silhouette["calibration"].items():
        print(
            f"  calib {k:14s}: y=[{v['y_top_px']}..{v['y_bot_px']}] "
            f"h={v['height_px']}px cx={v['center_x_px']} ppm={v['px_per_meter']}"
        )
    for k, m in materials.items():
        print(
            f"  swatch {k:30s}: {m['srgb_hex']} lin={m['linear_rgb']} "
            f"std={m['patch_std_srgb']} rough={m['pbr']['roughness']}"
        )


if __name__ == "__main__":
    main()
