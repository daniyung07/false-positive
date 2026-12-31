"""Extract authoritative blueprint.json for #04 Dr. Talia 'Doc' Lin (1.68 m).

Reads:
  - public/assets/models/talia_hazmat.glb (read-only: 53 Mixamo joints incl. HeadTop_End, bounds)
  - docs/pose_bone_specs/00_Master_Rig_Standards_Foot_Hand_6Heroes.md row 04 (canonical spec)
  - assets_src/talia_lin_aaa/refs/{front,left_profile,back}.jpg (silhouettes + 19 PBR swatches)

Writes:
  - assets_src/talia_lin_aaa/blueprint.json
  - Diagnostic silhouette + swatch overlay PNGs into --debug-dir for visual verification.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/talia_lin_aaa/scripts/extract_blueprint.py -- \
      [--debug-dir /tmp/talia_blueprint_debug]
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
GLB_PATH = REPO_ROOT / "public" / "assets" / "models" / "talia_hazmat.glb"
OUT_JSON = ASSET_DIR / "blueprint.json"

# Canonical #04 Dr. Talia "Doc" Lin (1.680 m bare / ~1.700 m hooded crown) specs from
# docs/pose_bone_specs/00_Master_Rig_Standards_Foot_Hand_6Heroes.md row 04
SPEC_CANONICAL = {
    "source_doc": "docs/pose_bone_specs/00_Master_Rig_Standards_Foot_Hand_6Heroes.md",
    "row": "04",
    "build_class": "Female Compact Hazmat Medic",
    "height_bare_crown_z_m": 1.680,
    "height_hooded_crown_z_m": 1.700,
    "landmarks_z_m": {
        "Crown_bare": 1.680,
        "Crown_hooded": 1.700,
        "Neck": 1.411,
        "Shoulder": 1.331,
        "Hips_live": 0.906,
        "Hips_sheet": 0.850,
        "Knee_live": 0.483,
        "Knee_sheet": 0.433,
        "Ankle": 0.108,
        "Floor": 0.000,
    },
    "half_widths_x_m": {
        "Hip_joint": 0.088,
        "Shoulder_joint": 0.166,
        "Shoulder_outer": 0.202,
    },
    "segment_lengths_m": {
        "UpperArm": 0.254,
        "ForeArm": 0.244,
        "Wrist_to_Palm": 0.086,
        "Max_Arm_Reach": 0.498,
        "Safe_Arm_Reach_R": 0.465,
        "Safe_Arm_Reach_L": 0.478,
        "Thigh": 0.388,
        "Shin": 0.368,
        "Max_Leg_Reach": 0.756,
        "Safe_Leg_Reach": 0.735,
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
    "boot_sole_rigid_max_z_m": 0.0745,  # 0.082 * SZ (0.908)
    "arm_scale": 0.9745,
    "retarget_scale_vs_marcus": [0.890, 0.890, 0.908],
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
        "front.jpg, three_quarter.jpg, and back.jpg are 100% consistent on asymmetry: "
        "the single matte-black hard-shell Pelican medical case hangs on Character RIGHT (-X) outer hip/thigh, "
        "suspended by an olive-drab diagonal crossbody strap running from Character LEFT shoulder (+X) down across "
        "the front chest to Character RIGHT hip (-X). A single olive-drab MOLLE hip pouch sits on Character LEFT (+X) "
        "waist belt. In left_profile.jpg Talia faces viewer-LEFT (-Y) with her LEFT arm (+X, silver duct-tape wrist "
        "seal + teal nitrile glove) hanging straight down beside the olive left hip pouch; the Pelican case from "
        "her opposite (-X) side peeks slightly forward/aft of the thigh in the 2D profile sheet and must NOT be "
        "duplicated onto Character LEFT (+X)."
    ),
    "character_left_pos_x": [
        "single olive-drab MOLLE hip pouch mounted on the waist belt at Character LEFT (+X) hip ONLY",
        "upper shoulder anchor of the olive-drab diagonal crossbody Pelican strap at Character LEFT (+X) shoulder",
    ],
    "character_right_neg_x": [
        "heavy ribbed matte-black hard-shell Pelican medical case hanging at Character RIGHT (-X) outer hip/thigh ONLY",
        "lower carabiner/D-ring clip of the diagonal crossbody strap attaching to the Pelican case top handle at Character RIGHT (-X)",
    ],
    "central_symmetric": [
        "compact ~28-30yo East Asian female field medic likeness (1.680 m bare crown, ~1.700 m hooded crown), calm focused gaze",
        "dark black-brown hair tucked inside Tyvek hood with subtle dark fringe strands peeking across upper forehead/temples",
        "clear polycarbonate laboratory safety spectacles with thin clear rims resting over eyes & nose bridge",
        "molded white N95 particulate respirator mask with centered front circular exhalation valve and yellow elastic head straps",
        "full-body crinkled off-white Tyvek biohazard hazmat coverall with integrated fitted hood (twin rear hood taped seams), front vertical storm-flap zipper placket, horizontal chest seam, rear vertical center taped seam, elasticated shin cuffs, and weathered lower-limb mud/grime",
        "matte silver-grey cloth duct tape wraps sealing BOTH Tyvek wrist cuffs above the gloves",
        "snug medical teal/turquoise nitrile gloves on BOTH hands (full 15/15 Mixamo finger articulation L->R)",
        "olive-drab tactical backpack shoulder harness (draped via C-infinity polar-arc helper, zero shoulder horns) with horizontal sternum strap + matte-black Fastex buckle, and olive-drab waist belt + centered matte-black Fastex buckle",
        "compact stone-grey Cordura medical backpack mounted flush on upper-mid back (Z ~ 0.96..1.38 m) with top grab handle, upper zippered pocket + Velcro loop patch, lower pouch with olive-drab MOLLE webbing & 2 matte-black Fastex buckles, and dual side pockets each holding a grey-olive cylindrical decon/water canister bottle",
        "muddy weathered Tyvek hazmat boot covers secured by elastic ankle bands over flat combat boots with thick notched charcoal Vibram lug soles dead-flat at Z=0.000000 m (zero heels)",
    ],
}

# Material color swatch sampling spec (19 distinct Talia materials).
# Normalized image coords use TOP-LEFT origin (0,0) -> BOTTOM-RIGHT (1,1).
# All PBR defaults enforce sheen_weight = 0.0, roughness >= 0.045, coat_roughness >= 0.045.
MATERIAL_SWATCH_SPECS = {
    "skin_east_asian_face": {
        "view": "front",
        "cx": 0.502, "cy": 0.097, "half_px": 5, "mode": "median",
        "roughness": 0.44, "metallic": 0.0, "sheen": 0.0, "sss": 0.36, "coat": 0.06, "coat_roughness": 0.36,
        "desc": "East Asian female facial skin (clean lit central forehead midtone above brows)",
    },
    "hair_dark_black_brown": {
        "view": "front",
        "cx": 0.525, "cy": 0.099, "half_px": 3, "mode": "darkest_q35",
        "roughness": 0.52, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.14, "coat_roughness": 0.34,
        "desc": "Dark black-brown hair fringe peeking beneath upper Tyvek hood opening",
    },
    "tyvek_suit_offwhite": {
        "view": "front",
        "cx": 0.545, "cy": 0.320, "half_px": 8, "mode": "median",
        "roughness": 0.70, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.04, "coat_roughness": 0.46,
        "desc": "Crinkled off-white spunbond Tyvek biohazard hazmat coverall suit",
    },
    "tyvek_suit_grime_mud": {
        "view": "front",
        "cx": 0.422, "cy": 0.720, "half_px": 6, "mode": "darkest_q35",
        "roughness": 0.88, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.48,
        "desc": "Weathered earthy grey-brown mud & field grime concentrated on lower thighs, knees & shins",
    },
    "tyvek_seam_shadow": {
        "view": "back",
        "cx": 0.502, "cy": 0.500, "half_px": 3, "mode": "darkest_q35",
        "roughness": 0.76, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.02, "coat_roughness": 0.46,
        "desc": "Muted cool-grey heat-taped Tyvek vertical seam strips and fold crease shadows",
    },
    "n95_mask_white": {
        "view": "front",
        "cx": 0.517, "cy": 0.150, "half_px": 5, "mode": "median",
        "roughness": 0.82, "metallic": 0.0, "sheen": 0.0, "sss": 0.05, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Bright matte-white molded non-woven N95 particulate respirator cup & exhalation valve body",
    },
    "n95_strap_yellow": {
        "view": "left_profile",
        "cx": 0.470, "cy": 0.138, "half_px": 3, "mode": "chroma_yellow",
        "roughness": 0.76, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Warm mustard-yellow braided elastic N95 respirator head/ear retention straps",
    },
    "safety_glasses_clear": {
        "view": "left_profile",
        "cx": 0.445, "cy": 0.114, "half_px": 2, "mode": "brightest_q75",
        "roughness": 0.055, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.85, "coat_roughness": 0.050,
        "desc": "Clear transparent polycarbonate laboratory safety spectacles lens & clear frame",
    },
    "duct_tape_silver_grey": {
        "view": "left_profile",
        "cx": 0.515, "cy": 0.478, "half_px": 5, "mode": "median",
        "roughness": 0.34, "metallic": 0.22, "sheen": 0.0, "sss": 0.0, "coat": 0.22, "coat_roughness": 0.26,
        "desc": "Matte silver-grey cloth-scrim duct tape wrapping and sealing both Tyvek wrist cuffs",
    },
    "nitrile_glove_teal": {
        "view": "left_profile",
        "cx": 0.504, "cy": 0.526, "half_px": 6, "mode": "median",
        "roughness": 0.40, "metallic": 0.0, "sheen": 0.0, "sss": 0.08, "coat": 0.14, "coat_roughness": 0.30,
        "desc": "Snug medical teal/turquoise nitrile examination gloves (both hands, 15-bone articulated)",
    },
    "harness_olive_drab": {
        "view": "front",
        "cx": 0.490, "cy": 0.305, "half_px": 4, "mode": "median",
        "roughness": 0.84, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "1000D tactical olive-drab nylon webbing for backpack shoulder straps, crossbody sling, belt & left hip pouch",
    },
    "harness_buckle_matte_black": {
        "view": "front",
        "cx": 0.468, "cy": 0.342, "half_px": 3, "mode": "darkest_q25",
        "roughness": 0.40, "metallic": 0.08, "sheen": 0.0, "sss": 0.0, "coat": 0.08, "coat_roughness": 0.30,
        "desc": "Matte-black molded polymer Fastex quick-release buckles, triglide sliders & strap clasps",
    },
    "pelican_case_black": {
        "view": "front",
        "cx": 0.376, "cy": 0.535, "half_px": 8, "mode": "darkest_q35",
        "roughness": 0.46, "metallic": 0.04, "sheen": 0.0, "sss": 0.0, "coat": 0.10, "coat_roughness": 0.32,
        "desc": "Heavy ribbed matte-black injection-molded polypropylene Pelican medical hard case (Character RIGHT -X ONLY)",
    },
    "pelican_scuff_charcoal": {
        "view": "front",
        "cx": 0.354, "cy": 0.495, "half_px": 5, "mode": "brightest_q80",
        "roughness": 0.62, "metallic": 0.02, "sheen": 0.0, "sss": 0.0, "coat": 0.04, "coat_roughness": 0.40,
        "desc": "Dusty matte-charcoal abrasion scuffs & edge highlights along Pelican case ribs and corners",
    },
    "backpack_stone_grey": {
        "view": "back",
        "cx": 0.460, "cy": 0.320, "half_px": 5, "mode": "median",
        "roughness": 0.85, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Warm stone-grey 1000D Cordura fabric body of compact tactical field-medic backpack",
    },
    "backpack_molle_olive": {
        "view": "back",
        "cx": 0.481, "cy": 0.380, "half_px": 4, "mode": "median",
        "roughness": 0.84, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Olive-drab vertical & horizontal PALS/MOLLE webbing rows and side compression straps on medical backpack",
    },
    "backpack_canister_grey_olive": {
        "view": "left_profile",
        "cx": 0.606, "cy": 0.322, "half_px": 5, "mode": "median",
        "roughness": 0.50, "metallic": 0.08, "sheen": 0.0, "sss": 0.0, "coat": 0.10, "coat_roughness": 0.32,
        "desc": "Matte grey-olive HDPE cylindrical decon/water bottle canisters stowed in both backpack side pockets",
    },
    "boot_cover_muddy_tyvek": {
        "view": "left_profile",
        "cx": 0.482, "cy": 0.942, "half_px": 7, "mode": "median",
        "roughness": 0.86, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.46,
        "desc": "Heavily mud-splattered & scuffed off-white Tyvek protective hazmat boot covers with ankle elastic",
    },
    "boot_vibram_sole_charcoal": {
        "view": "left_profile",
        "cx": 0.485, "cy": 0.969, "half_px": 3, "mode": "darkest_q35",
        "roughness": 0.78, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Flat thick notched charcoal vulcanized rubber Vibram lug combat boot outsoles (dead-flat at Z=0.000 m)",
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
    """Segment bright off-white Tyvek operator + dark Pelican case cleanly from dark charcoal backdrop.

    Immune to smooth studio wall spotlight vignettes and soft floor contact shadows by combining:
      1. Vignette-invariant high-frequency energy & Sobel gradient (captures dark Pelican edges & sole treads),
      2. Bright positive luminance delta vs fitted radial studio backdrop (Tyvek suit, hood, backpack, boot covers),
      3. Chroma delta (teal nitrile gloves, warm East Asian face, olive harness),
      4. Exterior border flood-fill to seal dark Pelican interior while keeping open leg gap cleanly background.
    Returns (mask_bool_H_W, y_top, y_bot, center_x).
    """
    from collections import deque

    h, w, _ = arr.shape
    lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    chroma = np.max(arr, axis=2) - np.min(arr, axis=2)

    # 1. Vignette-invariant high-frequency energy & Sobel gradient
    blur9 = _box_blur_2d(lum, 4)
    hf = _box_blur_2d(np.abs(lum - blur9), 2)
    gy = np.zeros_like(lum)
    gx = np.zeros_like(lum)
    gy[1:-1, :] = np.abs(lum[2:, :] - lum[:-2, :]) * 0.5
    gx[:, 1:-1] = np.abs(lum[:, 2:] - lum[:, :-2]) * 0.5
    grad = np.hypot(gx, gy)

    # 2. Smooth 2D studio vignette model fitted on guaranteed background strips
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
    spot_shape = np.exp(-((xn / 0.62) ** 2))
    floor_spot = np.clip((yn - 0.68) * 0.30, 0.0, 0.09) * np.exp(-((xn / 0.85) ** 2))
    bg_est = bg_lin + spot_amp * 1.18 * spot_shape * np.clip(1.2 - yn, 0.3, 1.0) + floor_spot
    lum_diff = lum - bg_est

    in_floor = yy >= 0.72 * h
    in_arm_band = (yy >= 0.17 * h) & (yy <= 0.33 * h)
    # Wall region: bright Tyvek/skin/pack + high-chroma teal gloves + Pelican edge gradient/texture
    fg_wall = (
        (lum_diff > 0.055)
        | (chroma > 0.032)
        | (hf > np.where(in_arm_band, 0.0070, 0.0095))
        | (grad > 0.0155)
        | ((lum_diff < -0.035) & (grad > 0.0055))
    )
    # Floor region (y >= 0.72*h): bright Tyvek shins/boot covers + crisp Vibram sole edge,
    # rejecting smooth illuminated floor gradient, horizon seam wisps, and soft cast shadows
    boot_half_frac = 0.135 if is_profile else 0.175
    near_boots = np.abs(xx - w * 0.5) <= w * boot_half_frac
    in_sole_band = yy >= 0.92 * h
    fg_floor = near_boots & (
        (lum_diff > 0.080)
        | (hf > 0.0180)
        | (grad > 0.0290)
        | (in_sole_band & ((hf > 0.0135) | (grad > 0.0210)))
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

    # Close thin seams along dark Pelican case edges (3px radius) then prune noise specks
    mask = dilate3(dilate3(dilate3(mask)))
    mask = erode3(erode3(erode3(mask)))
    mask = dilate3(erode3(mask))

    # Keep ONLY the largest connected component via half-res BFS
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

    # Fill enclosed dark interior holes (matte-black Pelican panel, dark buckles) via exterior border BFS
    # while leaving the open corridor between Talia's legs cleanly background!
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
    head_band = mask[int(y_top + 0.03 * (y_bot - y_top)) : int(y_top + 0.11 * (y_bot - y_top)), :]
    xs_head = np.where(head_band)[1]
    center_x = float(np.median(xs_head)) if len(xs_head) else w * 0.5
    return mask, y_top, y_bot, center_x


def extract_glb_skeleton() -> dict:
    """Import talia_hazmat.glb (read-only) and extract exact Mixamo joint coordinates and mesh bounds."""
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
    for o in bpy.data.objects:
        if o.type != "MESH" or o.name.lower().startswith("icosphere"):
            continue
        pts = [o.matrix_world @ v.co for v in o.data.vertices]
        if not pts:
            continue
        mesh_bounds[o.name] = {
            "verts": len(o.data.vertices),
            "polys": len(o.data.polygons),
            "x_range_m": [round(min(p.x for p in pts), 4), round(max(p.x for p in pts), 4)],
            "y_range_m": [round(min(p.y for p in pts), 4), round(max(p.y for p in pts), 4)],
            "z_range_m": [round(min(p.z for p in pts), 4), round(max(p.z for p in pts), 4)],
        }

    def bpos(suffix: str, use_tail: bool = False):
        for _k, v in bones.items():
            if v["short_name"] == suffix:
                return v["tail_m"] if use_tail else v["head_m"]
        return None

    def dist(a, b) -> float:
        return round(math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))), 5)

    summary = {
        "source_glb": "public/assets/models/talia_hazmat.glb",
        "armature_name": arm.name,
        "joint_count": len(bones),
        "joint_order": hierarchy,
        "bones": bones,
        "meshes": mesh_bounds,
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
    elif mode == "brightest_q80":
        thr = np.quantile(lum, 0.78)
        sel = patch[lum >= thr]
        rgb = np.median(sel, axis=0) if len(sel) else np.median(patch, axis=0)
    elif mode == "chroma_yellow":
        yel = 0.5 * (patch[:, 0] + patch[:, 1]) - patch[:, 2]
        thr = np.quantile(yel, 0.70)
        sel = patch[yel >= thr]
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
    # Outer silhouette top in all 3 ortho refs is the fitted Tyvek hood crown (~1.700 m over 1.680 m bare crown)
    hooded_crown_z = SPEC_CANONICAL["height_hooded_crown_z_m"]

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
            "px_per_meter": round(h_px / hooded_crown_z, 3),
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
            return "flat notched charcoal Vibram lug outsole (Z=0.000 m)"
        if z < 0.16:
            return "muddy Tyvek hazmat boot cover vamp & elastic ankle cuff"
        if z < 0.34:
            return "bloused lower Tyvek shin cuff & elastic calf gather"
        if z < 0.56:
            return "Tyvek knees & lower thighs with field grime/mud weathering"
        if z < 0.90:
            return "Tyvek upper thighs / pelvis; black Pelican medical case hangs on Character RIGHT (-X)"
        if z < 1.00:
            return "olive tactical waist belt, centered matte-black buckle & LEFT (+X) hip pouch"
        if z < 1.20:
            return "Tyvek waist/mid-torso, diagonal crossbody strap & lower stone-grey medical backpack (+Y)"
        if z < 1.40:
            return "chest, olive shoulder harness + sternum buckle, T-pose arms/duct-tape wrists/teal gloves & upper backpack (+Y)"
        if z < 1.48:
            return "Tyvek hooded neck collar & N95 chin rim"
        if z < 1.66:
            return "fitted Tyvek hood framing East Asian face, clear safety glasses, white N95 mask & yellow straps"
        if z <= 1.705:
            return "fitted Tyvek hood crown (~1.700 m over 1.680 m bare head crown)"
        return "above hooded crown (1.72 m ceiling check)"

    # Build 5 cm vertical increments Z = 0.00..1.72 m plus exact 1.68 m bare crown & 1.70 m hooded crown
    zs = [round(i * 0.05, 2) for i in range(35)]  # 0.00 .. 1.70
    for extra in (1.68, 1.72):
        if extra not in zs:
            zs.append(extra)
    zs = sorted(zs)

    slices = []
    for z in zs:
        in_tpose_arm_band = 1.18 <= z <= 1.42
        in_pelican_band = 0.60 <= z <= 0.95
        clip_m = 0.25 if in_tpose_arm_band else (0.22 if in_pelican_band else None)
        f_full = row_spans(masks["front"], calibs["front"], z, x_clip_m=None)
        f_body = row_spans(masks["front"], calibs["front"], z, x_clip_m=clip_m)
        b_full = row_spans(masks["back"], calibs["back"], z, x_clip_m=None)
        b_body = row_spans(masks["back"], calibs["back"], z, x_clip_m=clip_m)
        lp = row_spans(masks["left_profile"], calibs["left_profile"], z, x_clip_m=None)

        extra_note = ""
        if 0.68 <= z <= 1.38:
            extra_note += " (left_profile arm hangs beside torso; backpack projects +Y at Z=0.96..1.38 m)"
        if 0.60 <= z <= 0.95:
            extra_note += " (Pelican case extends -X on Character RIGHT)"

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

    # Arm taper R(x) along extended T-pose arms in front view (Z = 1.18..1.42 m)
    f_mask = masks["front"]
    f_cal = calibs["front"]
    ppm = f_cal["px_per_meter"]
    cx = f_cal["center_x_px"]
    y_arm_top = int(round(f_cal["y_bot_px"] - 1.42 * ppm))
    y_arm_bot = int(round(f_cal["y_bot_px"] - 1.18 * ppm))
    arm_taper = []
    for x_abs in [0.18, 0.24, 0.30, 0.36, 0.42, 0.48, 0.54, 0.60, 0.66, 0.72, 0.78]:
        entry = {"x_abs_m": round(x_abs, 2)}
        for side_key, sign in [("left_pos_x_tyvek_sleeve", +1.0), ("right_neg_x_tyvek_sleeve", -1.0)]:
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

    # Leg single-column widths & inner gap (Z = 0.05..0.72 m, clipped to inner +-0.22 m to ignore Pelican case)
    leg_profile = []
    clip_px = int(round(0.22 * ppm))
    for z in [0.05, 0.10, 0.16, 0.22, 0.30, 0.38, 0.46, 0.52, 0.60, 0.68]:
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
        "height_reference_m": hooded_crown_z,
        "bare_head_crown_z_m": SPEC_CANONICAL["height_bare_crown_z_m"],
        "hooded_crown_z_m": hooded_crown_z,
        "notes": (
            "front.jpg and back.jpg are strict weaponless T-pose orthographics calibrated to hooded_crown_z_m=1.700 m "
            "(~2.0 cm Tyvek hood loft over canonical bare_head_crown_z_m=1.680 m). "
            "front_width_m clips extended T-pose arms (Z=1.18..1.42 m) and the hanging Character RIGHT (-X) Pelican "
            "case (Z=0.60..0.95 m) to report pure suit/torso width; front_full_span_m retains full unclipped extent. "
            "left_profile.jpg shows Talia's LEFT profile facing viewer-LEFT (-Y) with her LEFT arm (+X) hanging beside "
            "the torso, stone-grey medical backpack protruding +Y (Z=0.96..1.38 m), and opposite-side Pelican case peeking "
            "slightly fore/aft of the thigh (Z=0.60..0.92 m)."
        ),
        "vertical_slices_5cm": slices,
        "arm_taper": arm_taper,
        "leg_profile": leg_profile,
    }
    return silhouette_data, materials


def build_reconciliation(glb_meas: dict, spec: dict, joint_count: int) -> dict:
    sl = spec["landmarks_z_m"]
    seg = spec["segment_lengths_m"]
    hw = spec["half_widths_x_m"]
    return {
        "glb_joint_count_vs_mpfb_mixamo": {
            "glb_joints": joint_count,
            "mpfb_builtin_mixamo_joints": 52,
            "difference": (
                "talia_hazmat.glb includes mixamorig:HeadTop_End (53rd leaf bone) if joint_count==53; "
                "base_body must retain all 53 deform bones including HeadTop_End after MPFB Mixamo rig import."
            ),
        },
        "deltas_glb_minus_spec_m": {
            "Hips_z": round(glb_meas["Hips_z"] - sl["Hips_live"], 4),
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
            "HeadTop_End_z_vs_hooded_crown": (
                round(glb_meas["HeadTop_End_z"] - sl["Crown_hooded"], 4)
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
            "Author the new AAA base body + Mixamo rig to canonical 00_Master_Rig_Standards row 04 "
            "metric targets (bare crown Z=1.680 m, hooded crown Z~1.700 m, Neck Z=1.411 m, "
            "Shoulder Z=1.331 +/-0.166 m [outer 0.202 m], Hips Z=0.906 +/-0.088 m [sheet 0.850 m], "
            "Knee Z=0.483 m [sheet 0.433 m], Ankle Z=0.108 m, UpperArm=0.254 m, ForeArm=0.244 m, "
            "Thigh=0.388 m, Shin=0.368 m, Wrist->Palm=0.086 m) while retaining all 53 Mixamo bones "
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
    reconciliation = build_reconciliation(glb_skel["measured_landmarks"], SPEC_CANONICAL, glb_skel["joint_count"])

    blueprint = {
        "meta": {
            "character": "Dr. Talia 'Doc' Lin",
            "roster_id": "04",
            "callsign": "DOC",
            "asset_id": "talia_lin_aaa",
            "version": "1.0.0",
            "units": "meters",
            "bare_crown_height_m": 1.680,
            "hooded_crown_height_m": 1.700,
            "blender_version_target": "5.3.1",
            "gltf_toolchain_node_modules": "assets_src/marcus_zero_aaa/tools/node_modules",
            "references": {
                "sheet_4view": "assets_src/talia_lin_aaa/refs/sheet_4view.jpg",
                "front": "assets_src/talia_lin_aaa/refs/front.jpg",
                "left_profile": "assets_src/talia_lin_aaa/refs/left_profile.jpg",
                "back": "assets_src/talia_lin_aaa/refs/back.jpg",
                "three_quarter": "assets_src/talia_lin_aaa/refs/three_quarter.jpg",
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
