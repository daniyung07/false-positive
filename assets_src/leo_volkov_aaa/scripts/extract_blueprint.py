"""Extract authoritative blueprint.json for #03 Leo 'Ghost' Volkov (1.82 m).

Reads:
  - public/assets/models/leo_scout.glb (read-only: 53 Mixamo joints incl. HeadTop_End, bounds)
  - docs/pose_bone_specs/00_Master_Rig_Standards_Foot_Hand_6Heroes.md row 03 (canonical spec)
  - assets_src/leo_volkov_aaa/refs/{front,left_profile,back}.jpg (silhouettes + 19 PBR swatches)

Writes:
  - assets_src/leo_volkov_aaa/blueprint.json
  - Optionally diagnostic silhouette + swatch overlay PNGs into --debug-dir for visual verification.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/leo_volkov_aaa/scripts/extract_blueprint.py -- \
      [--debug-dir /tmp/leo_blueprint_debug]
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
GLB_PATH = REPO_ROOT / "public" / "assets" / "models" / "leo_scout.glb"
OUT_JSON = ASSET_DIR / "blueprint.json"

# Canonical #03 Leo "Ghost" Volkov (1.820 m) specs from
# docs/pose_bone_specs/00_Master_Rig_Standards_Foot_Hand_6Heroes.md row 03
SPEC_CANONICAL = {
    "source_doc": "docs/pose_bone_specs/00_Master_Rig_Standards_Foot_Hand_6Heroes.md",
    "row": "03",
    "build_class": "Male Lean Recon Archer",
    "height_bare_crown_z_m": 1.820,
    "height_buzz_crown_z_m": 1.820,
    "landmarks_z_m": {
        "Crown_bare": 1.820,
        "Neck": 1.551,
        "Shoulder": 1.460,
        "Hips_live": 0.965,
        "Hips_sheet": 0.937,
        "Knee_live": 0.520,
        "Knee_sheet": 0.488,
        "Ankle": 0.118,
        "Floor": 0.000,
    },
    "half_widths_x_m": {
        "Hip_joint": 0.096,
        "Shoulder_joint": 0.185,
        "Shoulder_outer": 0.237,
    },
    "segment_lengths_m": {
        "UpperArm": 0.284,
        "ForeArm": 0.278,
        "Wrist_to_Palm": 0.092,
        "Max_Arm_Reach": 0.562,
        "Safe_Arm_Reach_R": 0.520,
        "Safe_Arm_Reach_L": 0.538,
        "Thigh": 0.426,
        "Shin": 0.398,
        "Max_Leg_Reach": 0.824,
        "Safe_Leg_Reach": 0.800,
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
    "boot_sole_rigid_max_z_m": 0.0793,  # 0.082 * SZ (0.967)
    "arm_scale": 0.9972,
    "retarget_scale_vs_marcus": [0.985, 0.985, 0.967],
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
        "All 4 views (front.jpg, three_quarter.jpg, left_profile.jpg, back.jpg) are 100% consistent "
        "on asymmetry: archer's forearm bracer/armguard is on Character LEFT (+X) ONLY, and the "
        "diagonal cross-chest quiver sling strap runs from Character RIGHT shoulder (-X) diagonally "
        "down across the front chest to Character LEFT lower ribcage/flank (+X). In left_profile.jpg "
        "Leo faces viewer-LEFT (-Y) with his LEFT arm (+X) hanging straight down displaying the bracer."
    ),
    "character_left_pos_x": [
        "structured dark charcoal stitched leather archer's bracer / forearm armguard on LEFT forearm (+X) ONLY",
        "2 olive-drab retention straps securing the armguard around the left sweater sleeve",
        "lower anchor & adjustment buckle of the diagonal cross-chest quiver sling strap at left lower flank (+X)",
    ],
    "character_right_neg_x": [
        "plain charcoal rib-knit sweater sleeve on RIGHT forearm (-X) — NO armguard",
        "upper shoulder anchor of the diagonal cross-chest quiver sling strap on right shoulder strap (-X)",
    ],
    "central_symmetric": [
        "lean athletic ~30yo Slavic male recon archer likeness, neutral stoic expression, subtle jawline stubble",
        "short dark-brown military buzzcut / tight side fade (~1.820 m crown)",
        "wrap-around matte-black ballistic tactical sunglasses with dark smoke-black lenses (temples hook over ears)",
        "fitted dark charcoal vertical rib-knit turtleneck tactical sweater with darker smooth tonal elbow patches",
        "olive-drab MOLLE Y-harness with padded shoulder straps (draped via C-infinity polar-arc helper, zero horns), front sternum horizontal strap + matte-black Fastex buckle, upper-back horizontal strap + matte-black Fastex buckle, and lower side flank straps (NO backpack)",
        "bare sculpted male hands (NO gloves, 15/15 Mixamo finger articulation L->R)",
        "dark olive-charcoal tactical webbing waist belt with centered matte-black quick-release buckle",
        "dark charcoal ripstop tactical cargo pants with bellowed thigh cargo pockets, rear flap pockets, curved reinforced seat gusset, and articulated fabric knee panels with weathered knee dust patina (NO hard plastic external kneepads)",
        "tall 8-inch lace-up dark charcoal-olive combat boots with gunmetal speed-lace hooks/eyelets, weathered dusty suede toe caps, and thick flat notched Vibram lug soles dead-flat at Z=0.000000 m",
    ],
}

# Material color swatch sampling spec (19 distinct Leo materials).
# Normalized image coords use TOP-LEFT origin (0,0) -> BOTTOM-RIGHT (1,1).
# All PBR defaults enforce sheen_weight = 0.0, roughness >= 0.045, coat_roughness >= 0.045.
MATERIAL_SWATCH_SPECS = {
    "skin_slavic_face": {
        "view": "front",
        "cx": 0.520, "cy": 0.130, "half_px": 5, "mode": "median",
        "roughness": 0.46, "metallic": 0.0, "sheen": 0.0, "sss": 0.35, "coat": 0.06, "coat_roughness": 0.38,
        "desc": "Slavic male weathered facial skin (clean lit left cheek midtone)",
    },
    "skin_hands": {
        "view": "left_profile",
        "cx": 0.506, "cy": 0.520, "half_px": 6, "mode": "median",
        "roughness": 0.50, "metallic": 0.0, "sheen": 0.0, "sss": 0.32, "coat": 0.05, "coat_roughness": 0.40,
        "desc": "Bare tactical archer hands (dorsal left hand in left_profile)",
    },
    "hair_dark_brown_buzz": {
        "view": "back",
        "cx": 0.506, "cy": 0.072, "half_px": 7, "mode": "median",
        "roughness": 0.62, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.08, "coat_roughness": 0.40,
        "desc": "Short dark-brown military buzzcut crown hair (lit rear crown)",
    },
    "sunglasses_frame_matte_black": {
        "view": "left_profile",
        "cx": 0.474, "cy": 0.101, "half_px": 2, "mode": "darkest_q35",
        "roughness": 0.38, "metallic": 0.04, "sheen": 0.0, "sss": 0.0, "coat": 0.14, "coat_roughness": 0.28,
        "desc": "Matte-black ballistic polymer wrap-around sunglasses temple/frame",
    },
    "sunglasses_lens_smoke_black": {
        "view": "front",
        "cx": 0.521, "cy": 0.106, "half_px": 4, "mode": "darkest_q35",
        "roughness": 0.065, "metallic": 0.08, "sheen": 0.0, "sss": 0.0, "coat": 0.92, "coat_roughness": 0.055,
        "desc": "Dark smoke-black polarized wrap-around ballistic sunglasses lens",
    },
    "sweater_charcoal_rib_knit": {
        "view": "front",
        "cx": 0.550, "cy": 0.305, "half_px": 10, "mode": "median",
        "roughness": 0.90, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Dark charcoal vertical rib-knit fitted tactical turtleneck sweater",
    },
    "sweater_elbow_patch_dark": {
        "view": "left_profile",
        "cx": 0.575, "cy": 0.358, "half_px": 4, "mode": "darkest_q35",
        "roughness": 0.84, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Dark smooth woven tonal reinforcement elbow patch on sweater sleeves",
    },
    "harness_olive_drab_webbing": {
        "view": "front",
        "cx": 0.572, "cy": 0.218, "half_px": 5, "mode": "median",
        "roughness": 0.84, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "1000D olive-drab MOLLE webbing Y-harness & diagonal quiver sling strap",
    },
    "harness_buckle_matte_black": {
        "view": "front",
        "cx": 0.514, "cy": 0.245, "half_px": 4, "mode": "darkest_q25",
        "roughness": 0.42, "metallic": 0.08, "sheen": 0.0, "sss": 0.0, "coat": 0.08, "coat_roughness": 0.30,
        "desc": "Matte-black molded polymer Fastex quick-release harness sternum/back/slider buckles",
    },
    "armguard_charcoal_leather": {
        "view": "left_profile",
        "cx": 0.538, "cy": 0.432, "half_px": 6, "mode": "median",
        "roughness": 0.56, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.06, "coat_roughness": 0.34,
        "desc": "Contoured stitched dark charcoal leather archer's forearm bracer (Character LEFT +X ONLY)",
    },
    "armguard_strap_olive": {
        "view": "left_profile",
        "cx": 0.563, "cy": 0.413, "half_px": 3, "mode": "median",
        "roughness": 0.82, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Olive-drab retention straps wrapping the left forearm bracer",
    },
    "belt_webbing_dark_olive": {
        "view": "front",
        "cx": 0.538, "cy": 0.455, "half_px": 4, "mode": "median",
        "roughness": 0.84, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Dark olive-charcoal heavy nylon tactical waist belt webbing",
    },
    "belt_buckle_matte_black": {
        "view": "front",
        "cx": 0.502, "cy": 0.457, "half_px": 4, "mode": "darkest_q35",
        "roughness": 0.38, "metallic": 0.16, "sheen": 0.0, "sss": 0.0, "coat": 0.10, "coat_roughness": 0.28,
        "desc": "Matte-black tactical quick-release waist belt buckle",
    },
    "pants_charcoal_ripstop": {
        "view": "front",
        "cx": 0.552, "cy": 0.535, "half_px": 10, "mode": "median",
        "roughness": 0.87, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Dark charcoal 3.75 mm micro-ripstop tactical cargo pants fabric",
    },
    "pants_knee_dust_patina": {
        "view": "front",
        "cx": 0.435, "cy": 0.704, "half_px": 5, "mode": "brightest_q80",
        "roughness": 0.92, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Weathered grey-taupe knee dust & scuff patina on articulated pant knee panels",
    },
    "boot_charcoal_olive_leather": {
        "view": "left_profile",
        "cx": 0.542, "cy": 0.906, "half_px": 6, "mode": "median",
        "roughness": 0.68, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.04, "coat_roughness": 0.40,
        "desc": "Tall 8-inch dark charcoal-olive combat boot shaft & quarter leather",
    },
    "boot_dusty_toe_suede": {
        "view": "left_profile",
        "cx": 0.446, "cy": 0.946, "half_px": 6, "mode": "median",
        "roughness": 0.84, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Scuffed dusty-olive/taupe suede combat boot toe cap & lower vamp",
    },
    "boot_vibram_sole": {
        "view": "left_profile",
        "cx": 0.460, "cy": 0.967, "half_px": 3, "mode": "median",
        "roughness": 0.76, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Vulcanized dark rubber flat notched Vibram lug combat boot outsole",
    },
    "boot_eyelets_gunmetal": {
        "view": "left_profile",
        "cx": 0.522, "cy": 0.883, "half_px": 2, "mode": "brightest_q80",
        "roughness": 0.30, "metallic": 0.85, "sheen": 0.0, "sss": 0.0, "coat": 0.08, "coat_roughness": 0.28,
        "desc": "Anodized gunmetal speed-lace hooks & eyelets along combat boot lace column",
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
    """Segment dark-clothed operator cleanly from a radial-vignette dark charcoal studio backdrop.

    Immune to smooth studio wall spotlight vignettes by combining:
      1. High-frequency local texture/edge energy |lum - box_blur_9(lum)| + Sobel gradient,
      2. Warm/olive chroma delta (skin, harness webbing, dusty boot suede),
      3. Per-row smooth radial-vignette background fit for bright skin / deep black sole contact,
      4. Exterior border flood-fill to seal dark charcoal interior shadows while keeping leg gap open.
    Returns (mask_bool_H_W, y_top, y_bot, center_x).
    """
    from collections import deque

    h, w, _ = arr.shape
    lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    chroma = np.max(arr, axis=2) - np.min(arr, axis=2)

    # 1. Vignette-invariant high-frequency energy & gradient
    blur9 = _box_blur_2d(lum, 4)
    hf = _box_blur_2d(np.abs(lum - blur9), 2)
    gy = np.zeros_like(lum)
    gx = np.zeros_like(lum)
    gy[1:-1, :] = np.abs(lum[2:, :] - lum[:-2, :]) * 0.5
    gx[:, 1:-1] = np.abs(lum[:, 2:] - lum[:, :-2]) * 0.5
    grad = np.hypot(gx, gy)

    # 2. Smooth 2D studio vignette model fitted on guaranteed background columns
    #    (left/right margins + top strip above head y=6..28)
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    xn = (xx - w * 0.5) / (w * 0.5)
    yn = yy / float(h)

    # Estimate symmetric radial spotlight amplitude per wall row from top strip y=6..26
    top_prof = np.median(lum[6:26, :], axis=0)
    edge_top = 0.5 * (float(np.median(top_prof[8:28])) + float(np.median(top_prof[w - 28 : w - 8])))
    center_top = float(np.median(top_prof[w // 2 - 60 : w // 2 + 60]))
    spot_amp = max(0.0, center_top - edge_top)

    bg_l = np.median(lum[:, 8:28], axis=1)[:, None]
    bg_r = np.median(lum[:, w - 28 : w - 8], axis=1)[:, None]
    t_x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    bg_lin = bg_l * (1.0 - t_x) + bg_r * t_x
    spot_shape = np.exp(-((xn / 0.62) ** 2))
    # Wall vignette smoothly transitions into brighter central studio floor
    floor_spot = np.clip((yn - 0.68) * 0.30, 0.0, 0.09) * np.exp(-((xn / 0.85) ** 2))
    bg_est = bg_lin + spot_amp * 1.18 * spot_shape * np.clip(1.2 - yn, 0.3, 1.0) + floor_spot
    lum_diff = lum - bg_est

    in_floor = yy >= 0.69 * h
    in_arm_band = (yy >= 0.16 * h) & (yy <= 0.32 * h)
    # Wall region: texture energy + gradient + chroma + large brightness delta vs vignette model
    fg_wall = (
        (hf > np.where(in_arm_band, 0.0070, 0.0090))
        | (grad > 0.0150)
        | (chroma > 0.025)
        | (lum_diff > 0.062)
        | ((lum_diff < -0.042) & (grad > 0.006))
    )
    # Floor region (below studio horizon y>=0.69*h): restrict horizontally around leg/boot stance
    # and reject smooth illuminated floor sheen + soft cast shadows beneath boot soles
    boot_half_frac = 0.132 if is_profile else 0.170
    near_boots = np.abs(xx - w * 0.5) <= w * boot_half_frac
    fg_floor = near_boots & (
        (hf > 0.0145)
        | (grad > 0.0230)
        | ((chroma > 0.030) & (hf > 0.0095))
    )
    mask = np.where(in_floor, fg_floor, fg_wall)
    mask[:28, :] = False
    mask[h - 14 :, :] = False
    mask[:, :20] = False
    mask[:, w - 20 :] = False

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

    # Close thin seams along dark edges (3px radius) then remove isolated noise specks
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

    # Fill enclosed dark interior holes (sunglasses lenses, deep fabric folds) via exterior border BFS
    # while leaving the open bottom corridor between Leo's legs cleanly background!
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
    # Trim 1px morphological expansion on exterior boundary while preserving interior fill
    mask = keep_full & (mask | (~erode3(keep_full) == False))
    mask = erode3(dilate3(keep_full))

    final_rows = np.where(np.sum(mask, axis=1) >= 8)[0]
    y_top = int(final_rows[0])
    y_bot = int(final_rows[-1])
    head_band = mask[int(y_top + 0.03 * (y_bot - y_top)) : int(y_top + 0.11 * (y_bot - y_top)), :]
    xs_head = np.where(head_band)[1]
    center_x = float(np.median(xs_head)) if len(xs_head) else w * 0.5
    return mask, y_top, y_bot, center_x


def extract_glb_skeleton() -> dict:
    """Import leo_scout.glb (read-only) and extract exact Mixamo joint coordinates and mesh bounds."""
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

    def bpos(suffix: str):
        for _k, v in bones.items():
            if v["short_name"] == suffix:
                return v["head_m"]
        return None

    def dist(a, b) -> float:
        return round(math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))), 5)

    summary = {
        "source_glb": "public/assets/models/leo_scout.glb",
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
    crown_z = SPEC_CANONICAL["height_bare_crown_z_m"]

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
            "px_per_meter": round(h_px / crown_z, 3),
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
            return "flat notched Vibram boot outsole (Z=0.000 m)"
        if z < 0.28:
            return "8-inch charcoal-olive leather boot shaft & speed-lace column"
        if z < 0.44:
            return "lower shin / bloused charcoal ripstop cargo pant cuff"
        if z < 0.60:
            return "articulated fabric knee panel with weathered dust patina"
        if z < 0.90:
            return "thighs / bellowed side cargo pockets / reinforced seat gusset"
        if z < 1.04:
            return "pelvis / tactical dark-olive webbing waist belt & matte-black buckle"
        if z < 1.28:
            return "fitted charcoal rib-knit sweater waist & diagonal quiver sling lower ribcage"
        if z < 1.52:
            return "chest / olive MOLLE Y-harness / sternum buckle / shoulders / T-pose arms"
        if z < 1.60:
            return "fitted rib-knit turtleneck collar & neck"
        if z < 1.78:
            return "head / Slavic jaw / wrap-around ballistic sunglasses"
        if z <= 1.825:
            return "short dark-brown buzzcut crown (1.820 m)"
        return "above crown (1.85 m ceiling check)"

    # Build 5 cm vertical increments Z = 0.00..1.85 m plus exact 1.82 m crown
    zs = [round(i * 0.05, 2) for i in range(38)]
    if 1.82 not in zs:
        zs = sorted(zs + [1.82])
    slices = []
    for z in zs:
        in_tpose_arm_band = 1.28 <= z <= 1.54
        f_full = row_spans(masks["front"], calibs["front"], z, x_clip_m=None)
        f_body = row_spans(masks["front"], calibs["front"], z, x_clip_m=0.28 if in_tpose_arm_band else None)
        b_full = row_spans(masks["back"], calibs["back"], z, x_clip_m=None)
        b_body = row_spans(masks["back"], calibs["back"], z, x_clip_m=0.28 if in_tpose_arm_band else None)
        lp = row_spans(masks["left_profile"], calibs["left_profile"], z, x_clip_m=None)

        slices.append({
            "z_m": z,
            "front_width_m": f_body["width_m"] if f_body else 0.0,
            "front_full_span_m": f_full["width_m"] if f_full else 0.0,
            "back_width_m": b_body["width_m"] if b_body else 0.0,
            "back_full_span_m": b_full["width_m"] if b_full else 0.0,
            "left_profile_depth_m": lp["width_m"] if lp else 0.0,
            "profile_front_neg_y_m": lp["min_m"] if lp else 0.0,
            "profile_back_pos_y_m": lp["max_m"] if lp else 0.0,
            "note": z_zone_note(z) + (" (left_profile arm + bracer hangs beside torso)" if 0.84 <= z <= 1.48 else ""),
        })

    # Arm taper R(x) along extended T-pose arms in front view (Z = 1.28..1.54 m)
    f_mask = masks["front"]
    f_cal = calibs["front"]
    ppm = f_cal["px_per_meter"]
    cx = f_cal["center_x_px"]
    y_arm_top = int(round(f_cal["y_bot_px"] - 1.54 * ppm))
    y_arm_bot = int(round(f_cal["y_bot_px"] - 1.28 * ppm))
    arm_taper = []
    for x_abs in [0.22, 0.28, 0.34, 0.40, 0.46, 0.52, 0.58, 0.64, 0.70, 0.76, 0.82, 0.88]:
        entry = {"x_abs_m": round(x_abs, 2)}
        for side_key, sign in [("left_pos_x_armguard", +1.0), ("right_neg_x_plain_sleeve", -1.0)]:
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

    # Leg single-column widths & inner gap (Z = 0.05..0.80 m)
    leg_profile = []
    for z in [0.05, 0.10, 0.16, 0.22, 0.30, 0.38, 0.46, 0.52, 0.60, 0.68, 0.76]:
        y_px = int(round(f_cal["y_bot_px"] - z * ppm))
        row = f_mask[max(0, y_px - 2) : min(f_mask.shape[0], y_px + 3), :]
        rsum = np.any(row, axis=0)
        cxi = int(round(cx))
        r_xs = np.where(rsum[:cxi])[0]
        l_xs = np.where(rsum[cxi:])[0] + cxi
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
                col = np.array([1.0, 0.15, 0.15], dtype=np.float32)
                dbg[y0 : min(dbg.shape[0], y0 + 2), x0:x1] = col
                dbg[max(0, y1 - 2) : y1, x0:x1] = col
                dbg[y0:y1, x0 : min(dbg.shape[1], x0 + 2)] = col
                dbg[y0:y1, max(0, x1 - 2) : x1] = col
            save_debug_rgb(dbg, debug_dir / f"debug_{vname}.png")

    silhouette_data = {
        "calibration": calibs,
        "height_reference_m": crown_z,
        "bare_head_crown_z_m": SPEC_CANONICAL["height_bare_crown_z_m"],
        "notes": (
            "front.jpg and back.jpg are strict weaponless T-pose orthographics. "
            "left_profile.jpg shows Leo's LEFT profile facing viewer-LEFT (-Y) with his LEFT arm "
            "(+X, wearing the charcoal leather armguard) hanging beside the torso (Z=0.84..1.48 m)."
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
                "leo_scout.glb includes mixamorig:HeadTop_End (53rd leaf bone) if joint_count==53; "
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
            "HeadTop_End_z_vs_crown": (
                round(glb_meas["HeadTop_End_z"] - sl["Crown_bare"], 4)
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
            "Author the new AAA base body + Mixamo rig to canonical 00_Master_Rig_Standards row 03 "
            "metric targets (bare/buzz crown Z=1.820 m, Neck Z=1.551 m, Shoulder Z=1.460 +/-0.185 m "
            "[outer 0.237 m], Hips Z=0.965 +/-0.096 m [sheet 0.937 m], Knee Z=0.520 m [sheet 0.488 m], "
            "Ankle Z=0.118 m, UpperArm=0.284 m, ForeArm=0.278 m, Thigh=0.426 m, Shin=0.398 m, "
            "Wrist->Palm=0.092 m) while retaining all 53 Mixamo bones (including mixamorig:HeadTop_End) "
            "for drop-in Three.js compatibility."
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
            "character": "Leo 'Ghost' Volkov",
            "roster_id": "03",
            "callsign": "GHOST",
            "asset_id": "leo_volkov_aaa",
            "version": "1.0.0",
            "units": "meters",
            "bare_crown_height_m": 1.820,
            "blender_version_target": "5.3.1",
            "gltf_toolchain_node_modules": "assets_src/marcus_zero_aaa/tools/node_modules",
            "references": {
                "sheet_4view": "assets_src/leo_volkov_aaa/refs/sheet_4view.jpg",
                "front": "assets_src/leo_volkov_aaa/refs/front.jpg",
                "left_profile": "assets_src/leo_volkov_aaa/refs/left_profile.jpg",
                "back": "assets_src/leo_volkov_aaa/refs/back.jpg",
                "three_quarter": "assets_src/leo_volkov_aaa/refs/three_quarter.jpg",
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
    print(f"[extract_blueprint] GLB joints: {glb_skel['joint_count']}, slices: {len(silhouette['vertical_slices_5cm'])}, swatches: {len(materials)}")
    ml = glb_skel["measured_landmarks"]
    print(f"[extract_blueprint] GLB measured: {json.dumps(ml)}")
    print(f"[extract_blueprint] Deltas GLB-Spec: {json.dumps(reconciliation['deltas_glb_minus_spec_m'])}")
    for k, v in silhouette["calibration"].items():
        print(f"  calib {k:14s}: y=[{v['y_top_px']}..{v['y_bot_px']}] h={v['height_px']}px cx={v['center_x_px']} ppm={v['px_per_meter']}")
    for k, m in materials.items():
        print(f"  swatch {k:30s}: {m['srgb_hex']} lin={m['linear_rgb']} std={m['patch_std_srgb']} rough={m['pbr']['roughness']}")


if __name__ == "__main__":
    main()
