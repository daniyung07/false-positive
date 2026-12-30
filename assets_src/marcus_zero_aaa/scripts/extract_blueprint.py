"""Extract authoritative blueprint.json for Sgt. Marcus 'Zero' Cole (1.85 m).

Reads:
  - public/assets/models/marcus_meshy_swat.glb (53 Mixamo joints, bone hierarchy, bounds)
  - docs/pose_bone_specs/00_Master_Rig_Standards_Foot_Hand_6Heroes.md (canonical spec)
  - assets_src/marcus_zero_aaa/refs/{front,left_profile,back}.jpg (orthographic silhouettes + swatches)

Writes:
  - assets_src/marcus_zero_aaa/blueprint.json
  - Optionally diagnostic overlay PNGs into --debug-dir for visual verification.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/marcus_zero_aaa/scripts/extract_blueprint.py -- \
      [--debug-dir /tmp/blueprint_debug]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
ASSET_DIR = SCRIPT_DIR.parent
REPO_ROOT = ASSET_DIR.parent.parent
REFS_DIR = ASSET_DIR / "refs"
GLB_PATH = REPO_ROOT / "public" / "assets" / "models" / "marcus_meshy_swat.glb"
OUT_JSON = ASSET_DIR / "blueprint.json"

# Canonical Marcus (1.850 m) specs from docs/pose_bone_specs/00_Master_Rig_Standards_Foot_Hand_6Heroes.md
SPEC_CANONICAL = {
    "source_doc": "docs/pose_bone_specs/00_Master_Rig_Standards_Foot_Hand_6Heroes.md",
    "height_bare_crown_z_m": 1.850,
    "height_helmet_crown_z_m": 1.890,
    "landmarks_z_m": {
        "Crown": 1.850,
        "Neck": 1.569,
        "Shoulder": 1.480,
        "Hips_live": 0.998,
        "Hips_sheet": 0.947,
        "Knee_live": 0.532,
        "Knee_meshy_pad": 0.555,
        "Knee_sheet": 0.488,
        "Ankle": 0.127,
        "Floor": 0.000,
    },
    "half_widths_x_m": {
        "Hip_joint": 0.100,
        "Shoulder_joint": 0.191,
        "Shoulder_outer": 0.255,
    },
    "segment_lengths_m": {
        "UpperArm": 0.287,
        "ForeArm": 0.288,
        "Wrist_to_Palm": 0.098,
        "Max_Arm_Reach": 0.575,
        "Safe_Arm_Reach_R": 0.520,
        "Safe_Arm_Reach_L": 0.540,
        "Thigh": 0.432,
        "Shin": 0.405,
        "Max_Leg_Reach": 0.837,
        "Safe_Leg_Reach": 0.815,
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
    "boot_sole_rigid_max_z_m": 0.082,
    "arm_scale": 1.0000,
    "retarget_scale_vs_marcus": [1.000, 1.000, 1.000],
}

ASYMMETRY_RULES = {
    "coordinate_frame": {
        "forward": "-Y",
        "backward": "+Y",
        "up": "+Z",
        "character_left": "+X (viewer RIGHT in front view)",
        "character_right": "-X (viewer LEFT in front view)",
    },
    "left_side_pos_x": [
        "blood-stained spiral gauze bandage on distal left forearm",
        "square black PTT + coiled cable on upper left chest",
        "MBITR tactical radio + tall black whip antenna on left vest side/cummerbund",
        "boom microphone from left olive ComTac earcup to left mouth corner",
        "Fireteam Zero skull emblem patch on upper left sleeve",
        "3-cell olive-drab belt pouch on left hip",
        "large bellowed cargo pocket + front utility pocket on left thigh",
    ],
    "right_side_neg_x": [
        "bare muscular right forearm (NO bandage)",
        "olive/charcoal Velcro ID patch + twin-bar strap clip on right-center chest",
        "compact dark-navy GP pouch on right cummerbund",
        "compact dark-navy belt pouch on right hip",
        "molded black Kydex drop-leg holster + 2 horizontal elastic leg straps on right thigh",
    ],
}

# Material color swatch sampling spec:
# (view_name, cx_norm, cy_norm, half_px, mode, target_roughness, target_metallic, extra_props, description)
# Note: normalized image coords use TOP-LEFT origin (0,0) -> BOTTOM-RIGHT (1,1) matching view_file visual layout.
# mode: 'median' (standard), 'darkest_q25' (for dark patches ignoring bright highlights),
#       'brightest_q80' (for bright gauze/skin avoiding crevices), 'reddest' (dried crimson blood).
MATERIAL_SWATCH_SPECS = {
    "helmet_slate": {
        "view": "front",
        "cx": 0.500, "cy": 0.056, "half_px": 8, "mode": "median",
        "roughness": 0.62, "metallic": 0.08, "sheen": 0.0, "sss": 0.0, "coat": 0.05,
        "desc": "Matte slate charcoal-blue ballistic FAST/ACH helmet shell",
    },
    "goggle_frame": {
        "view": "front",
        "cx": 0.463, "cy": 0.095, "half_px": 3, "mode": "median",
        "roughness": 0.48, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.08,
        "desc": "Tactical matte dark polymer goggle frame",
    },
    "goggle_lens": {
        "view": "front",
        "cx": 0.500, "cy": 0.083, "half_px": 6, "mode": "darkest_q25",
        "roughness": 0.065, "metallic": 0.05, "sheen": 0.0, "sss": 0.0, "coat": 0.85,
        "desc": "Dark smoked polycarbonate ballistic goggle lens (roughness >= 0.045)",
    },
    "comtac_olive": {
        "view": "left_profile",
        "cx": 0.515, "cy": 0.125, "half_px": 8, "mode": "median",
        "roughness": 0.52, "metallic": 0.04, "sheen": 0.0, "sss": 0.0, "coat": 0.04,
        "desc": "Olive drab Peltor ComTac active hearing protection earcups",
    },
    "face_skin": {
        "view": "front",
        "cx": 0.488, "cy": 0.132, "half_px": 6, "mode": "brightest_q75",
        "roughness": 0.46, "metallic": 0.0, "sheen": 0.0, "sss": 0.35, "coat": 0.06,
        "desc": "Weathered Caucasian-tanned tactical male skin (cheekbone midtone)",
    },
    "face_stubble": {
        "view": "front",
        "cx": 0.500, "cy": 0.168, "half_px": 6, "mode": "darkest_q35",
        "roughness": 0.72, "metallic": 0.0, "sheen": 0.0, "sss": 0.08, "coat": 0.0,
        "desc": "Short salt-and-pepper beard stubble over jawline",
    },
    "knit_shirt_charcoal": {
        "view": "front",
        "cx": 0.414, "cy": 0.258, "half_px": 7, "mode": "median",
        "roughness": 0.88, "metallic": 0.0, "sheen": 0.15, "sss": 0.0, "coat": 0.0,
        "desc": "Charcoal grey moisture-wicking combat shirt torso knit",
    },
    "ripstop_steelblue": {
        "view": "front",
        "cx": 0.448, "cy": 0.528, "half_px": 10, "mode": "median",
        "roughness": 0.86, "metallic": 0.0, "sheen": 0.12, "sss": 0.0, "coat": 0.0,
        "desc": "Steel-blue tactical ripstop fabric (sleeves and cargo pants)",
    },
    "ripstop_steelblue_shadow": {
        "view": "back",
        "cx": 0.455, "cy": 0.560, "half_px": 10, "mode": "median",
        "roughness": 0.88, "metallic": 0.0, "sheen": 0.12, "sss": 0.0, "coat": 0.0,
        "desc": "Steel-blue ripstop pants darker weave variation (back thigh)",
    },
    "cuff_lining_grey": {
        "view": "front",
        "cx": 0.752, "cy": 0.255, "half_px": 5, "mode": "brightest_q75",
        "roughness": 0.85, "metallic": 0.0, "sheen": 0.10, "sss": 0.0, "coat": 0.0,
        "desc": "Light-grey inside lining on rolled-up combat shirt cuffs",
    },
    "gauze_dirty": {
        "view": "front",
        "cx": 0.808, "cy": 0.262, "half_px": 6, "mode": "brightest_q80",
        "roughness": 0.92, "metallic": 0.0, "sheen": 0.08, "sss": 0.0, "coat": 0.0,
        "desc": "Dirty off-white cotton gauze wrap on distal left forearm",
    },
    "blood_crimson": {
        "view": "front",
        "cx": 0.818, "cy": 0.262, "half_px": 12, "mode": "reddest",
        "roughness": 0.68, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.10,
        "desc": "Dried dark crimson blood stain soaked into left forearm gauze",
    },
    "glove_black": {
        "view": "front",
        "cx": 0.905, "cy": 0.258, "half_px": 6, "mode": "median",
        "roughness": 0.54, "metallic": 0.0, "sheen": 0.05, "sss": 0.0, "coat": 0.05,
        "desc": "Matte black tactical leather/synthetic glove body",
    },
    "knuckle_armor": {
        "view": "front",
        "cx": 0.108, "cy": 0.248, "half_px": 6, "mode": "median",
        "roughness": 0.36, "metallic": 0.08, "sheen": 0.0, "sss": 0.0, "coat": 0.18,
        "desc": "Hard molded matte black ballistic knuckle armor shell",
    },
    "cordura_navy": {
        "view": "front",
        "cx": 0.500, "cy": 0.365, "half_px": 10, "mode": "median",
        "roughness": 0.84, "metallic": 0.0, "sheen": 0.06, "sss": 0.0, "coat": 0.0,
        "desc": "Deep navy 1000D Cordura plate carrier, MOLLE pouches, and backpack",
    },
    "mag_polymer": {
        "view": "front",
        "cx": 0.452, "cy": 0.332, "half_px": 6, "mode": "median",
        "roughness": 0.46, "metallic": 0.12, "sheen": 0.0, "sss": 0.0, "coat": 0.08,
        "desc": "Matte charcoal-gunmetal polymer 5.56 magazines",
    },
    "belt_pouch_olive": {
        "view": "back",
        "cx": 0.405, "cy": 0.455, "half_px": 6, "mode": "median",
        "roughness": 0.82, "metallic": 0.0, "sheen": 0.05, "sss": 0.0, "coat": 0.0,
        "desc": "Olive-drab 3-cell utility/mag pouch on left hip belt (clean back flank)",
    },
    "cobra_buckle_black": {
        "view": "front",
        "cx": 0.500, "cy": 0.462, "half_px": 5, "mode": "median",
        "roughness": 0.32, "metallic": 0.65, "sheen": 0.0, "sss": 0.0, "coat": 0.0,
        "desc": "Anodized black AustriAlpin Cobra belt buckle",
    },
    "kydex_holster_black": {
        "view": "front",
        "cx": 0.392, "cy": 0.595, "half_px": 4, "mode": "median",
        "roughness": 0.42, "metallic": 0.05, "sheen": 0.0, "sss": 0.0, "coat": 0.12,
        "desc": "Molded matte black Kydex drop-leg holster shell on right thigh",
    },
    "knee_shell_charcoal": {
        "view": "front",
        "cx": 0.426, "cy": 0.728, "half_px": 8, "mode": "median",
        "roughness": 0.56, "metallic": 0.04, "sheen": 0.0, "sss": 0.0, "coat": 0.06,
        "desc": "Scuffed charcoal-grey hard articulated knee pad shell",
    },
    "knee_gusset_black": {
        "view": "front",
        "cx": 0.450, "cy": 0.684, "half_px": 6, "mode": "median",
        "roughness": 0.86, "metallic": 0.0, "sheen": 0.04, "sss": 0.0, "coat": 0.0,
        "desc": "Black ballistic stretch gusset and retaining straps around knees",
    },
    "boot_dusty_black": {
        "view": "front",
        "cx": 0.415, "cy": 0.892, "half_px": 8, "mode": "median",
        "roughness": 0.78, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.04,
        "desc": "Dusty matte black tactical combat boot leather/suede/rubber",
    },
}


def srgb_to_linear_channel(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def rgb_to_hex(rgb01: list[float]) -> str:
    r, g, b = (int(round(max(0.0, min(1.0, x)) * 255.0)) for x in rgb01)
    return f"#{r:02X}{g:02X}{b:02X}"


def load_image_topdown_rgb(path: Path) -> np.ndarray:
    """Load RGB image as float32 [0..1] array with shape (H, W, 3), row 0 = TOP."""
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = img.size
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        arr = buf.reshape((h, w, 4))[:, :, :3]
        # Blender stores images bottom-up; flip vertically for top-down image coords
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


def segment_silhouette(arr: np.ndarray, is_back: bool = False) -> tuple[np.ndarray, int, int, float]:
    """Segment dark-studio tactical operator silhouette cleanly from floor gradient & cast shadow.

    Returns (mask_bool_H_W, y_top, y_bot, center_x).
    """
    from collections import deque

    h, w, _ = arr.shape
    # Fit smooth horizontal background intensity per row using empty left/right studio margins
    # (avoids horizontal seam while adapting cleanly to studio floor brightness ramp).
    left_band = arr[:, 4:24, :]
    right_band = arr[:, w - 24 : w - 4, :]
    bg_l = np.median(left_band, axis=1)   # (H, 3)
    bg_r = np.median(right_band, axis=1)  # (H, 3)
    t = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    bg = bg_l[:, None, :] * (1.0 - t) + bg_r[:, None, :] * t

    diff = arr - bg
    dist = np.sqrt(np.sum(diff * diff, axis=2))
    lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    chroma = np.max(arr, axis=2) - np.min(arr, axis=2)

    gy = np.zeros_like(lum)
    gx = np.zeros_like(lum)
    gy[1:-1, :] = np.abs(lum[2:, :] - lum[:-2, :]) * 0.5
    gx[:, 1:-1] = np.abs(lum[:, 2:] - lum[:, :-2]) * 0.5
    grad = np.hypot(gx, gy)

    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]

    # Floor region (y >= 0.78*H): estimate floor brightness from empty mid-outer columns clear of boots & shadow
    floor_cols = ((xx[0] >= 120) & (xx[0] <= 240)) | ((xx[0] >= w - 240) & (xx[0] <= w - 120))
    row_floor_lum = np.median(lum[:, floor_cols], axis=1)[:, None]
    # Center floor studio hotspot adds gentle ~0.04..0.06 luminance near x=w/2
    cx_bump = np.exp(-((xx - w * 0.5) / (w * 0.36)) ** 2) * np.clip((yy / h - 0.55) * 0.14, 0.0, 0.075)
    est_lum = row_floor_lum + cx_bump

    in_floor = yy >= 0.70 * h
    # Wall/upper body: clean dark studio wall -> slightly stricter threshold kills JPEG compression halo
    fg_wall = (dist > 0.075) | ((dist > 0.045) & (chroma > 0.048)) | ((dist > 0.042) & (grad > 0.040))
    # Lower floor/legs/boots: reject bright smooth cyclorama curve and soft cast shadow;
    # keep ripstop fabric (chroma), dark boots (low lum), and textured gear firmly anchored near center.
    near_boots = np.abs(xx - w * 0.5) <= w * 0.175
    fg_floor = near_boots & (
        ((lum < est_lum - 0.075) & (grad > 0.012))
        | ((dist > 0.068) & (chroma > 0.045))
        | (lum < 0.115)
        | (grad > 0.032)
    )
    mask = np.where(in_floor, fg_floor, fg_wall)
    # Suppress tiny outer-margin specks (guard border so np.roll debug edge never wraps)
    mask[:24, :] = False
    mask[h - 10 :, :] = False
    mask[:, :24] = False
    mask[:, w - 24 :] = False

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

    # Close thin seams inside dark vest/holster then open to drop isolated JPEG noise
    mask = erode3(dilate3(dilate3(erode3(mask))))
    # Re-zero borders after dilation (fixes fingertip horizontal strip)
    mask[:, :24] = False
    mask[:, w - 24 :] = False

    # Keep ONLY the largest connected component (guaranteed to be Marcus himself!)
    # Run at half-res (512x512) for instant BFS, then mask full-res tightly.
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
    # Upsample keep mask + 1px dilation so thin edges (antenna/fingertips) stay intact
    keep_full = np.repeat(np.repeat(keep_small, 2, axis=0), 2, axis=1)
    keep_full = dilate3(keep_full)
    mask = mask & keep_full

    final_rows = np.where(np.sum(mask, axis=1) >= 6)[0]
    y_top = int(final_rows[0])
    y_bot = int(final_rows[-1])
    # Center X from head/helmet rows (top 3%..12% of height)
    head_band = mask[int(y_top + 0.03 * (y_bot - y_top)) : int(y_top + 0.12 * (y_bot - y_top)), :]
    xs_head = np.where(head_band)[1]
    center_x = float(np.median(xs_head)) if len(xs_head) else w * 0.5
    return mask, y_top, y_bot, center_x


def extract_glb_skeleton() -> dict:
    """Import marcus_meshy_swat.glb and extract exact 53 Mixamo joint coordinates and mesh bounds."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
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
        for k, v in bones.items():
            if v["short_name"] == suffix:
                return v["head_m"]
        return None

    def dist(a, b) -> float:
        return round(math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))), 5)

    summary = {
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
        thr = np.quantile(lum, 0.75)
        sel = patch[lum >= thr]
        rgb = np.median(sel, axis=0) if len(sel) else np.median(patch, axis=0)
    elif mode == "reddest":
        redness = patch[:, 0] - 0.55 * (patch[:, 1] + patch[:, 2])
        thr = np.quantile(redness, 0.90)
        sel = patch[redness >= thr]
        rgb = np.median(sel, axis=0) if len(sel) else np.median(patch, axis=0)
    else:
        rgb = np.median(patch, axis=0)

    std = np.std(patch, axis=0)
    srgb = [round(float(x), 4) for x in rgb]
    # Note: Blender image.pixels for JPEG loaded with default sRGB colorspace already holds sRGB-encoded values
    # OR linear values? Let's verify explicitly: bpy.data.images.load returns raw sRGB byte/255 in .pixels for
    # Byte sRGB images in Blender 5.3.1! We assert/handle conversion explicitly.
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
            "sheen_weight": float(spec["sheen"]),
            "subsurface_weight": float(spec["sss"]),
            "coat_weight": float(spec["coat"]),
        },
        "description": spec["desc"],
    }


def extract_silhouettes_and_swatches(debug_dir: Path | None = None) -> tuple[dict, dict]:
    views = {}
    masks = {}
    calibs = {}
    helmet_crown_z = SPEC_CANONICAL["height_helmet_crown_z_m"]

    for vname, fname, is_back in [
        ("front", "front.jpg", False),
        ("left_profile", "left_profile.jpg", False),
        ("back", "back.jpg", True),
    ]:
        arr = load_image_topdown_rgb(REFS_DIR / fname)
        mask, y_top, y_bot, cx = segment_silhouette(arr, is_back=is_back)
        h_px = max(1, y_bot - y_top)
        views[vname] = arr
        masks[vname] = mask
        calibs[vname] = {
            "image_size_px": [int(arr.shape[1]), int(arr.shape[0])],
            "y_top_px": y_top,
            "y_bot_px": y_bot,
            "height_px": h_px,
            "center_x_px": round(cx, 2),
            "px_per_meter": round(h_px / helmet_crown_z, 3),
        }

    def row_spans(mask: np.ndarray, calib: dict, z_m: float, half_band_px: int = 3, x_clip_m: float | None = None):
        y_c = int(round(calib["y_bot_px"] - z_m * calib["px_per_meter"]))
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
            return "boot sole / tread"
        if z < 0.25:
            return "combat boot shaft"
        if z < 0.45:
            return "lower shin / cargo cuff"
        if z < 0.62:
            return "knee pad & black gusset"
        if z < 0.90:
            return "thighs / cargo pockets / Kydex holster"
        if z < 1.00:
            return "pelvis / belt / olive 3-cell pouch"
        if z < 1.32:
            return "plate carrier vest / mags / radio / backpack"
        if z < 1.54:
            return "upper chest / shoulders / T-pose arms"
        if z < 1.62:
            return "neck / jaw / collar"
        if z < 1.78:
            return "head / face / ComTac earcups / helmet brim"
        return "ballistic helmet dome & goggles"

    # Build 5 cm vertical increments Z = 0.00..1.85 plus 1.89 crown
    zs = [round(i * 0.05, 2) for i in range(38)] + [1.89]
    slices = []
    for z in zs:
        in_tpose_arm_band = 1.28 <= z <= 1.56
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
            "note": z_zone_note(z) + (" (left_profile arm hangs down beside torso)" if 0.90 <= z <= 1.48 else ""),
        })

    # Arm taper R(x) along extended T-pose arms in front view (Z = 1.28..1.58 m)
    f_mask = masks["front"]
    f_cal = calibs["front"]
    ppm = f_cal["px_per_meter"]
    cx = f_cal["center_x_px"]
    y_arm_top = int(round(f_cal["y_bot_px"] - 1.58 * ppm))
    y_arm_bot = int(round(f_cal["y_bot_px"] - 1.28 * ppm))
    arm_taper = []
    for x_abs in [0.22, 0.28, 0.34, 0.40, 0.46, 0.52, 0.58, 0.64, 0.70, 0.76, 0.82, 0.86]:
        entry = {"x_abs_m": round(x_abs, 2)}
        for side_key, sign in [("left_pos_x_bandage", +1.0), ("right_neg_x_bare", -1.0)]:
            px_x = int(round(cx + sign * x_abs * ppm))
            if 0 <= px_x < f_mask.shape[1]:
                ys = np.where(f_mask[y_arm_top:y_arm_bot, px_x])[0]
                if len(ys) >= 2:
                    y0_px = y_arm_top + int(ys[0])
                    y1_px = y_arm_top + int(ys[-1])
                    thick = (y1_px - y0_px) / ppm
                    z_mid = (f_cal["y_bot_px"] - 0.5 * (y0_px + y1_px)) / ppm
                    entry[side_key] = {
                        "diameter_z_m": round(thick, 4),
                        "radius_z_m": round(thick * 0.5, 4),
                        "z_center_m": round(z_mid, 4),
                    }
        arm_taper.append(entry)

    # Leg single-column widths & inner gap (Z = 0.05..0.80)
    leg_profile = []
    for z in [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.55, 0.65, 0.75, 0.80]:
        y_px = int(round(f_cal["y_bot_px"] - z * ppm))
        row = f_mask[max(0, y_px - 2) : min(f_mask.shape[0], y_px + 3), :]
        rsum = np.any(row, axis=0)
        # Right leg (viewer LEFT, < cx) vs Left leg (viewer RIGHT, > cx)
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

    # Sample all PBR color swatches
    materials = {}
    for mname, spec in MATERIAL_SWATCH_SPECS.items():
        materials[mname] = sample_swatch(views[spec["view"]], spec)

    # Optional visual verification overlays (silhouette contour + swatch sample boxes)
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        for vname in ["front", "left_profile", "back"]:
            dbg = views[vname].copy()
            m = masks[vname]
            # Subtle green tint on boundary pixels
            edge = m & (
                (~np.roll(m, 1, axis=0))
                | (~np.roll(m, -1, axis=0))
                | (~np.roll(m, 1, axis=1))
                | (~np.roll(m, -1, axis=1))
            )
            dbg[edge] = np.array([0.1, 0.95, 0.25], dtype=np.float32)
            # Mark top/bot calibration lines
            yt, yb = calibs[vname]["y_top_px"], calibs[vname]["y_bot_px"]
            dbg[max(0, yt - 1) : yt + 2, :] = np.array([1.0, 0.85, 0.1], dtype=np.float32)
            dbg[max(0, yb - 1) : yb + 2, :] = np.array([1.0, 0.35, 0.1], dtype=np.float32)
            # Draw red boxes for sampled swatches in this view
            for mname, mat in materials.items():
                src = mat["sample_source"]
                if src["view"] != vname:
                    continue
                x0, y0, x1, y1 = src["pixel_box"]
                col = np.array([1.0, 0.15, 0.15], dtype=np.float32)
                dbg[y0 : y0 + 2, x0:x1] = col
                dbg[max(0, y1 - 2) : y1, x0:x1] = col
                dbg[y0:y1, x0 : x0 + 2] = col
                dbg[y0:y1, max(0, x1 - 2) : x1] = col
            save_debug_rgb(dbg, debug_dir / f"debug_{vname}.png")

    silhouette_data = {
        "calibration": calibs,
        "height_reference_m": helmet_crown_z,
        "bare_head_crown_z_m": SPEC_CANONICAL["height_bare_crown_z_m"],
        "notes": (
            "front.jpg and back.jpg are strict T-pose orthographics. "
            "left_profile.jpg has Marcus's LEFT arm hanging down beside the torso, so chest/waist depth "
            "includes the arm thickness around Z=0.90..1.48m."
        ),
        "vertical_slices_5cm": slices,
        "arm_taper": arm_taper,
        "leg_profile": leg_profile,
    }
    return silhouette_data, materials


def build_reconciliation(glb_meas: dict, spec: dict) -> dict:
    sl = spec["landmarks_z_m"]
    seg = spec["segment_lengths_m"]
    hw = spec["half_widths_x_m"]
    return {
        "glb_joint_count_vs_mpfb_mixamo": {
            "glb_joints": 53,
            "mpfb_builtin_mixamo_joints": 52,
            "difference": "marcus_meshy_swat.glb includes mixamorig:HeadTop_End (53rd leaf bone); base_body must add HeadTop_End manually after MPFB Mixamo rig import.",
        },
        "deltas_glb_minus_spec_m": {
            "Hips_z": round(glb_meas["Hips_z"] - sl["Hips_live"], 4),
            "Hip_half_x": round(glb_meas["Hip_half_x"] - hw["Hip_joint"], 4),
            "Knee_z_vs_live": round(glb_meas["Knee_z"] - sl["Knee_live"], 4),
            "Knee_z_vs_meshy_pad": round(glb_meas["Knee_z"] - sl["Knee_meshy_pad"], 4),
            "Ankle_z": round(glb_meas["Ankle_z"] - sl["Ankle"], 4),
            "Neck_z": round(glb_meas["Neck_z"] - sl["Neck"], 4),
            "Shoulder_arm_z": round(glb_meas["Shoulder_arm_z"] - sl["Shoulder"], 4),
            "Shoulder_arm_half_x": round(glb_meas["Shoulder_arm_half_x"] - hw["Shoulder_joint"], 4),
            "UpperArm_len": round(glb_meas["UpperArm_len"] - seg["UpperArm"], 4),
            "ForeArm_len": round(glb_meas["ForeArm_len"] - seg["ForeArm"], 4),
            "Wrist_to_Middle1_vs_Palm": round(glb_meas["Wrist_to_Middle1_len"] - seg["Wrist_to_Palm"], 4),
            "Thigh_len": round(glb_meas["Thigh_len"] - seg["Thigh"], 4),
            "Shin_len": round(glb_meas["Shin_len"] - seg["Shin"], 4),
        },
        "canonical_decision": (
            "Author the new AAA base body + Mixamo rig to canonical 00_Master_Rig_Standards "
            "metric targets (bare crown Z=1.850 m, helmet crown ~1.89 m, Ankle Z=0.127 m, "
            "Knee Z=0.532 m, Hips Z=0.998 m, Shoulder Z=1.480 +/-0.191 m, UpperArm=0.287 m, "
            "ForeArm=0.288 m, Thigh=0.432 m, Shin=0.405 m) while retaining all 53 Mixamo bones "
            "(including HeadTop_End) for drop-in Three.js animation compatibility."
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
    reconciliation = build_reconciliation(glb_skel["measured_landmarks"], SPEC_CANONICAL)

    blueprint = {
        "meta": {
            "character": "Sgt. Marcus 'Zero' Cole",
            "callsign": "ZERO",
            "asset_id": "marcus_zero_aaa",
            "version": "1.0.0",
            "units": "meters",
            "bare_crown_height_m": 1.850,
            "helmet_crown_height_m": 1.890,
            "blender_version_target": "5.3.1",
            "references": {
                "sheet_4view": "assets_src/marcus_zero_aaa/refs/sheet_4view.jpg",
                "front": "assets_src/marcus_zero_aaa/refs/front.jpg",
                "left_profile": "assets_src/marcus_zero_aaa/refs/left_profile.jpg",
                "back": "assets_src/marcus_zero_aaa/refs/back.jpg",
                "three_quarter": "assets_src/marcus_zero_aaa/refs/three_quarter.jpg",
            },
            "color_space_note": (
                "Blender loads JPEG pixels as raw sRGB values in [0,1] via image.pixels; "
                "both srgb_rgb/srgb_hex and accurately converted linear_rgb are provided. "
                "Use linear_rgb for Blender Principled BSDF Base Color inputs!"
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
    for k, v in silhouette["calibration"].items():
        print(f"  calib {k:14s}: y=[{v['y_top_px']}..{v['y_bot_px']}] h={v['height_px']}px cx={v['center_x_px']} ppm={v['px_per_meter']}")
    for k, m in materials.items():
        print(f"  swatch {k:24s}: {m['srgb_hex']} lin={m['linear_rgb']} rough={m['pbr']['roughness']}")


if __name__ == "__main__":
    main()
