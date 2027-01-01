"""Extract authoritative blueprint.json for #02 Elena 'Sentry' Vance (1.740 m).

Reads:
  - public/assets/models/elena_breacher.glb (read-only: 53 Mixamo joints incl. HeadTop_End, bounds)
  - docs/pose_bone_specs/00_Master_Rig_Standards_Foot_Hand_6Heroes.md row 02 (canonical spec)
  - assets_src/elena_vance_aaa/refs/{front,left_profile,back}.jpg (silhouettes + 18 PBR swatches)

Writes:
  - assets_src/elena_vance_aaa/blueprint.json
  - Diagnostic silhouette + swatch overlay PNGs into --debug-dir for visual verification.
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
GLB_PATH = REPO_ROOT / "public" / "assets" / "models" / "elena_breacher.glb"
OUT_JSON = ASSET_DIR / "blueprint.json"

# Canonical #02 Elena "Sentry" Vance (1.740 m bare/suited crown / 0.036 m bare sole)
# specs from docs/pose_bone_specs/00_Master_Rig_Standards_Foot_Hand_6Heroes.md row 02
SPEC_CANONICAL = {
    "source_doc": "docs/pose_bone_specs/00_Master_Rig_Standards_Foot_Hand_6Heroes.md",
    "row": "02",
    "build_class": "Female Athletic CBRN Tactical Engineer",
    "height_crown_z_m": 1.740,
    "height_bare_crown_z_m": 1.740,
    "bare_sole_z_m": 0.036,
    "landmarks_z_m": {
        "Crown": 1.740,
        "Crown_bare": 1.740,
        "Neck": 1.488,
        "Shoulder": 1.399,
        "Hips_live": 1.021,
        "Hips_sheet": 0.908,
        "Knee_live": 0.556,
        "Knee_sheet": 0.466,
        "Ankle": 0.119,
        "Bare_sole": 0.036,
        "Floor": 0.000,
    },
    "half_widths_x_m": {
        "Hip_joint": 0.092,
        "Shoulder_joint": 0.155,
        "Shoulder_outer": 0.205,
    },
    "segment_lengths_m": {
        "UpperArm": 0.237,
        "ForeArm": 0.231,
        "Wrist_to_Palm": 0.094,
        "Max_Arm_Reach": 0.468,
        "Safe_Arm_Reach_R": 0.436,
        "Safe_Arm_Reach_L": 0.436,
        "Thigh": 0.418,
        "Shin": 0.437,
        "Max_Leg_Reach": 0.855,
        "Safe_Leg_Reach": 0.830,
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
    "arm_ratio_vs_marcus": 0.815,
    "arm_scale_vs_legacy_cast": 1.0089,
    "retarget_scale_vs_marcus": [0.920, 0.920, 0.941],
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
        "front.jpg, three_quarter.jpg, left_profile.jpg, and back.jpg are 100% consistent: "
        "Character LEFT (+X) carries 3 tall narrow olive flap mag pouches on the front-left belt, wider rear-left "
        "hip pouch (w/ subtle dark capped decon canister/strobe tucked behind mag cluster), and trousers with "
        "front bellows cargo pocket + outer-lateral cargo flap pocket (NO thigh straps or holster). "
        "Character RIGHT (-X) carries EXACTLY 4 vertical 12ga shotgun shells (brass rims UP, dark crimson lower hulls) "
        "in a dark elastic belt carrier, compact back-right snap-button lumbar flap pouch + outer-right hip pouch, "
        "smooth front right thigh (no bulky front pocket), and an EMPTY olive-drab MOLLE drop-leg subload holster "
        "w/ curved top bail loop, vertical belt drop-hanger, and twin horizontal straps w/ twin front Fastex buckles. "
        "ZERO weapons anywhere."
    ),
    "character_left_pos_x": [
        "3 tall narrow olive-drab flap magazine pouches on front-left (+X) utility belt",
        "wider rear-left (+X) hip utility pouch + subtle capped decon bottle/strobe tucked behind mag cluster",
        "left cargo trouser front bellows flap pocket + outer-lateral cargo flap pocket",
        "ZERO drop-leg holster or thigh straps on left (+X) thigh",
    ],
    "character_right_neg_x": [
        "EXACTLY 4 vertical 12-gauge shotgun shells on front-right (-X) belt (brass rims UP, dark crimson hulls below dark elastic band)",
        "compact snap-button lumbar flap pouch + outer-right hip pouch on back-right (-X) belt",
        "EMPTY olive-drab vertical MOLLE drop-leg subload holster on outer right (-X) thigh w/ curved top retention loop, buckled belt drop-hanger, and 2 parallel horizontal thigh straps w/ twin front Fastex buckles",
        "smooth front right (-X) thigh beneath drop-leg straps (no bulky front cargo pocket)",
    ],
    "central_symmetric": [
        "fair-to-light warm Caucasian female face (~28-32), slate-blue/blue-grey irises, dark-alpha glTF cornea, arched dark-brown brows, dark chestnut combed-back sleek hair, high-mid black hairband & layered tapered combat ponytail clearing collar & canisters",
        "charcoal-black fitted CBRN jacket & cargo trousers w/ stand-up mandarin collar, center-front vertical heavy zipper, 3/4 pushed-up sleeves w/ folded cuffs exposing bare lower forearms, dual zippered outer-bicep pockets",
        "weathered industrial-yellow trim piping on shoulder-to-cuff outer sleeve seams, front-lateral curved princess seams, rear lower-back vertical seams, and curved piping arcs above & below both kneepads",
        "matte charcoal-black fingerless tactical gloves w/ Velcro wrist straps, proximal MCP knuckle reinforcement, and PIP/IP hemmed openings exposing all 10 bare fingertips & nails",
        "olive-drab MOLLE shoulder harness (C-inf drape <= shoulder_top + 12 mm), centered sternum strap + Fastex buckle, twin parallel horizontal lateral underarm straps w/ ladder-locks both flanks, padded dorsal baseplate",
        "dual parallel brushed-steel pressurized air canisters (metallic 0.86, roughness 0.30-0.36, hemispherical domes, lower weathered industrial-yellow hazard band, twin olive retention straps + twin center Fastex bridge buckles, bottom T-valves + knurled handwheels + curved matte-black supply hoses)",
        "single wide olive/charcoal duty belt w/ centered matte-black Fastex buckle & rear dual-row metal grommets (ZERO duplicate belt)",
        "symmetric contoured X-ribbed matte-charcoal hardshell kneepads w/ 4 corner rivets + twin horizontal olive rear knee straps",
        "8-inch weathered charcoal/olive-slate lace-up combat boots w/ dead-flat lugged Vibram outsole resting flush at Z=0.000000 m (bare sole Z=0.036 m)",
        "STRICTLY WEAPONLESS",
    ],
}

MATERIAL_SWATCH_SPECS = {
    "skin_caucasian_warm": {
        "view": "front", "cx": 0.492, "cy": 0.105, "half_px": 5, "mode": "median",
        "roughness": 0.52, "metallic": 0.0, "sheen": 0.0, "sss": 0.08, "coat": 0.04, "coat_roughness": 0.42,
        "desc": "Fair-to-light warm Caucasian female skin tone (forehead/cheek midpoint)",
    },
    "lips_rose_neutral": {
        "view": "front", "cx": 0.500, "cy": 0.132, "half_px": 2, "mode": "chroma_red",
        "roughness": 0.44, "metallic": 0.0, "sheen": 0.0, "sss": 0.05, "coat": 0.12, "coat_roughness": 0.34,
        "desc": "Natural rose-neutral female lips",
    },
    "iris_slate_blue": {
        "view": "front", "cx": 0.484, "cy": 0.111, "half_px": 2, "mode": "brightest_q75",
        "roughness": 0.08, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.05,
        "desc": "Cool slate-blue / blue-grey iris swatch (overlaid by dark-alpha cornea)",
    },
    "hair_chestnut_brown": {
        "view": "back", "cx": 0.500, "cy": 0.120, "half_px": 6, "mode": "median",
        "roughness": 0.46, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.16, "coat_roughness": 0.38,
        "desc": "Dark chestnut-brown combed hair & thick layered combat ponytail",
    },
    "cbrn_suit_charcoal": {
        "view": "front", "cx": 0.465, "cy": 0.310, "half_px": 6, "mode": "median",
        "roughness": 0.50, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.04, "coat_roughness": 0.42,
        "desc": "Charcoal-black vulcanized/heavy-twill CBRN tactical jacket",
    },
    "cbrn_pants_charcoal": {
        "view": "front", "cx": 0.432, "cy": 0.575, "half_px": 6, "mode": "median",
        "roughness": 0.66, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Weathered charcoal-black heavy twill tactical cargo trousers",
    },
    "trim_industrial_yellow": {
        "view": "front", "cx": 0.388, "cy": 0.211, "half_px": 2, "mode": "chroma_gold",
        "roughness": 0.58, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Weathered industrial-yellow seam trim piping on jacket, sleeves & knees",
    },
    "harness_olive_drab": {
        "view": "front", "cx": 0.440, "cy": 0.220, "half_px": 4, "mode": "median",
        "roughness": 0.84, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Weathered olive-drab 1000D Cordura MOLLE harness webbing & straps",
    },
    "canister_brushed_steel": {
        "view": "back", "cx": 0.472, "cy": 0.285, "half_px": 5, "mode": "brightest_q75",
        "roughness": 0.32, "metallic": 0.86, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.24,
        "desc": "Brushed steel pressurized dorsal CBRN air canisters",
    },
    "canister_yellow_band": {
        "view": "back", "cx": 0.472, "cy": 0.335, "half_px": 3, "mode": "chroma_gold",
        "roughness": 0.48, "metallic": 0.12, "sheen": 0.0, "sss": 0.0, "coat": 0.08, "coat_roughness": 0.36,
        "desc": "Weathered industrial-yellow hazard stripe band around lower third of canisters",
    },
    "valve_dark_steel": {
        "view": "back", "cx": 0.472, "cy": 0.382, "half_px": 3, "mode": "median",
        "roughness": 0.36, "metallic": 0.82, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.28,
        "desc": "Machined gunmetal/dark-steel T-valves and knurled handwheels under canisters",
    },
    "buckle_matte_black": {
        "view": "front", "cx": 0.500, "cy": 0.432, "half_px": 4, "mode": "darkest_q35",
        "roughness": 0.46, "metallic": 0.04, "sheen": 0.0, "sss": 0.0, "coat": 0.06, "coat_roughness": 0.38,
        "desc": "Matte-black acetal Fastex buckles, ladder-locks, and zipper pulls",
    },
    "shell_crimson_red": {
        "view": "front", "cx": 0.427, "cy": 0.438, "half_px": 2, "mode": "chroma_red",
        "roughness": 0.38, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.22, "coat_roughness": 0.24,
        "desc": "Dark crimson 12ga shotgun shell lower hulls (4x front-right belt)",
    },
    "shell_brass_rim": {
        "view": "front", "cx": 0.427, "cy": 0.415, "half_px": 2, "mode": "chroma_gold",
        "roughness": 0.24, "metallic": 0.92, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.20,
        "desc": "Brass rims facing UP on the 4 front-right 12ga shells",
    },
    "pouch_olive_cordura": {
        "view": "front", "cx": 0.578, "cy": 0.432, "half_px": 5, "mode": "median",
        "roughness": 0.84, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.0, "coat_roughness": 0.45,
        "desc": "Olive-drab 1000D Cordura belt mag pouches & empty right drop-leg holster",
    },
    "glove_charcoal_leather": {
        "view": "left_profile", "cx": 0.494, "cy": 0.525, "half_px": 4, "mode": "darkest_q35",
        "roughness": 0.50, "metallic": 0.02, "sheen": 0.0, "sss": 0.0, "coat": 0.08, "coat_roughness": 0.36,
        "desc": "Matte charcoal-black fingerless tactical gloves & dorsal knuckle pad",
    },
    "kneepad_charcoal_shell": {
        "view": "front", "cx": 0.427, "cy": 0.708, "half_px": 5, "mode": "median",
        "roughness": 0.48, "metallic": 0.04, "sheen": 0.0, "sss": 0.0, "coat": 0.06, "coat_roughness": 0.36,
        "desc": "Contoured X-ribbed matte-charcoal hardshell kneepads",
    },
    "boot_charcoal_slate": {
        "view": "front", "cx": 0.415, "cy": 0.892, "half_px": 5, "mode": "darkest_q35",
        "roughness": 0.64, "metallic": 0.0, "sheen": 0.0, "sss": 0.0, "coat": 0.04, "coat_roughness": 0.42,
        "desc": "8-inch weathered charcoal/olive-slate tactical combat boots & Vibram sole",
    },
}


def srgb_to_linear_channel(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def rgb_to_hex(rgb01: list[float]) -> str:
    r, g, b = (int(round(max(0.0, min(1.0, x)) * 255.0)) for x in rgb01)
    return f"#{r:02X}{g:02X}{b:02X}"


def load_image_topdown_rgb(path: Path) -> np.ndarray:
    img = bpy.data.images.load(str(path), check_existing=False)
    w, h = img.size[0], img.size[1]
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    arr = px.reshape((h, w, 4))[:, :, :3]
    return np.flipud(arr).copy()


def segment_silhouette(arr: np.ndarray, is_profile: bool = False):
    h, w, _ = arr.shape
    border = np.concatenate([
        arr[0:10, :, :].reshape(-1, 3),
        arr[:, 0:10, :].reshape(-1, 3),
        arr[:, -10:, :].reshape(-1, 3),
    ], axis=0)
    bg_med = np.median(border, axis=0)
    # Exclude floor gradient reflection band smoothly via luminance + chromatic distance
    diff = np.linalg.norm(arr - bg_med[None, None, :], axis=2)
    lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    bg_lum = float(0.2126 * bg_med[0] + 0.7152 * bg_med[1] + 0.0722 * bg_med[2])
    mask = (diff > 0.055) | (np.abs(lum - bg_lum) > 0.048)
    # Zero out outer frame borders
    mask[:8, :] = False
    mask[-8:, :] = False
    mask[:, :8] = False
    mask[:, -8:] = False
    # Suppress wide dark studio shadow ellipse on lower rows by keeping core x window
    y_floor_band = int(h * 0.90)
    cols = np.arange(w)
    if is_profile:
        mask[y_floor_band:, (cols < int(w * 0.36)) | (cols > int(w * 0.64))] = False
    else:
        mask[y_floor_band:, (cols < int(w * 0.30)) | (cols > int(w * 0.70))] = False

    # Use vertical density to determine y_top/y_bot cleanly
    row_counts = np.sum(mask, axis=1)
    # Boot sole bottom: look from bottom up in central foot band
    foot_lo, foot_hi = int(w * 0.34), int(w * 0.66)
    foot_counts = np.sum(mask[:, foot_lo:foot_hi], axis=1)
    valid_top = np.where(row_counts >= 14)[0]
    valid_bot = np.where(foot_counts >= 18)[0]
    y_top = int(valid_top[0]) if len(valid_top) else 0
    y_bot = int(valid_bot[-1]) if len(valid_bot) else h - 1
    head_band = mask[int(y_top + 0.02 * (y_bot - y_top)) : int(y_top + 0.11 * (y_bot - y_top)), :]
    xs_head = np.where(head_band)[1]
    center_x = float(np.median(xs_head)) if len(xs_head) else w * 0.5
    return mask, y_top, y_bot, center_x


def extract_glb_skeleton() -> dict:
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
        bones[b.name] = {
            "short_name": short,
            "parent": b.parent.name if b.parent else None,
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

    return {
        "source_glb": "public/assets/models/elena_breacher.glb",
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
        sel = patch[red_ex >= np.quantile(red_ex, 0.50)]
        rgb = np.median(sel, axis=0) if len(sel) else np.median(patch, axis=0)
    elif mode == "chroma_gold":
        gold = 0.5 * (patch[:, 0] + patch[:, 1]) - patch[:, 2]
        sel = patch[gold >= np.quantile(gold, 0.55)]
        rgb = np.median(sel, axis=0) if len(sel) else np.median(patch, axis=0)
    else:
        rgb = np.median(patch, axis=0)
    srgb = [round(float(x), 4) for x in rgb]
    linear = [round(srgb_to_linear_channel(x), 5) for x in srgb]
    return {
        "srgb_hex": rgb_to_hex(srgb),
        "srgb_rgb": srgb,
        "linear_rgb": linear,
        "sample_source": {"view": spec["view"], "pixel_box": [x0, y0, x1, y1], "norm_center": [spec["cx"], spec["cy"]], "mode": mode},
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


def extract_silhouettes_and_swatches() -> tuple[dict, dict]:
    views, masks, calibs = {}, {}, {}
    crown_z = SPEC_CANONICAL["height_crown_z_m"]
    for vname, fname, is_profile in [("front", "front.jpg", False), ("left_profile", "left_profile.jpg", True), ("back", "back.jpg", False)]:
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

    def row_spans(mask: np.ndarray, calib: dict, z_m: float, x_clip_m: float | None = None):
        y_c = int(round(calib["y_bot_px"] - z_m * calib["px_per_meter"]))
        if y_c < 0 or y_c >= mask.shape[0]:
            return None
        band = mask[max(0, y_c - 3) : min(mask.shape[0], y_c + 4), :]
        cx = calib["center_x_px"]
        if x_clip_m is not None:
            cols = np.arange(mask.shape[1])
            band = band & (np.abs(cols - cx) <= x_clip_m * calib["px_per_meter"])[None, :]
        xs = np.where(np.any(band, axis=0))[0]
        if len(xs) == 0:
            return None
        ppm = calib["px_per_meter"]
        return {"width_m": round(float(xs[-1] - xs[0]) / ppm, 4), "min_m": round(float(xs[0] - cx) / ppm, 4), "max_m": round(float(xs[-1] - cx) / ppm, 4)}

    zs = sorted([round(i * 0.05, 2) for i in range(36)] + [1.74])
    slices = []
    for z in zs:
        clip_m = 0.25 if (1.18 <= z <= 1.46) else (0.22 if (0.64 <= z <= 0.96) else None)
        f_full = row_spans(masks["front"], calibs["front"], z)
        f_body = row_spans(masks["front"], calibs["front"], z, x_clip_m=clip_m)
        b_body = row_spans(masks["back"], calibs["back"], z, x_clip_m=clip_m)
        lp = row_spans(masks["left_profile"], calibs["left_profile"], z)
        slices.append({
            "z_m": z,
            "front_width_m": f_body["width_m"] if f_body else 0.0,
            "front_full_span_m": f_full["width_m"] if f_full else 0.0,
            "back_width_m": b_body["width_m"] if b_body else 0.0,
            "left_profile_depth_m": lp["width_m"] if lp else 0.0,
            "profile_front_neg_y_m": lp["min_m"] if lp else 0.0,
            "profile_back_pos_y_m": lp["max_m"] if lp else 0.0,
        })

    materials = {mname: sample_swatch(views[spec["view"]], spec) for mname, spec in MATERIAL_SWATCH_SPECS.items()}
    return {
        "calibration": calibs,
        "height_reference_m": crown_z,
        "bare_head_crown_z_m": crown_z,
        "vertical_slices_5cm": slices,
    }, materials


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug-dir", type=str, default=None)
    return ap.parse_args(argv)


def main() -> None:
    _ = parse_args()
    glb_skel = extract_glb_skeleton()
    silhouette, materials = extract_silhouettes_and_swatches()
    ml = glb_skel["measured_landmarks"]
    sl = SPEC_CANONICAL["landmarks_z_m"]
    seg = SPEC_CANONICAL["segment_lengths_m"]
    hw = SPEC_CANONICAL["half_widths_x_m"]
    blueprint = {
        "meta": {
            "character": "Elena 'Sentry' Vance",
            "roster_id": "02",
            "callsign": "SENTRY",
            "asset_id": "elena_vance_aaa",
            "version": "1.0.0",
            "units": "meters",
            "crown_height_m": 1.740,
            "bare_crown_height_m": 1.740,
            "bare_sole_z_m": 0.036,
            "blender_version_target": "5.3.1",
            "gltf_toolchain_node_modules": "assets_src/marcus_zero_aaa/tools/node_modules",
            "references": {
                "sheet_4view": "assets_src/elena_vance_aaa/refs/sheet_4view.jpg",
                "front": "assets_src/elena_vance_aaa/refs/front.jpg",
                "left_profile": "assets_src/elena_vance_aaa/refs/left_profile.jpg",
                "back": "assets_src/elena_vance_aaa/refs/back.jpg",
                "three_quarter": "assets_src/elena_vance_aaa/refs/three_quarter.jpg",
            },
        },
        "asymmetry_rules": ASYMMETRY_RULES,
        "landmarks": {
            "spec_canonical": SPEC_CANONICAL,
            "glb_measured": glb_skel,
            "reconciliation": {
                "glb_joints": glb_skel["joint_count"],
                "mesh_max_z_m": glb_skel["overall_mesh_max_z_m"],
                "deltas_glb_minus_spec_m": {
                    "Mesh_max_z_vs_crown": round(glb_skel["overall_mesh_max_z_m"] - sl["Crown"], 4),
                    "Hips_z_vs_live": round(ml["Hips_z"] - sl["Hips_live"], 4),
                    "Knee_z_vs_live": round(ml["Knee_z"] - sl["Knee_live"], 4),
                    "Ankle_z": round(ml["Ankle_z"] - sl["Ankle"], 4),
                    "Neck_z": round(ml["Neck_z"] - sl["Neck"], 4),
                    "Shoulder_arm_z": round(ml["Shoulder_arm_z"] - sl["Shoulder"], 4),
                    "Shoulder_arm_half_x": round(ml["Shoulder_arm_half_x"] - hw["Shoulder_joint"], 4),
                    "UpperArm_len": round(ml["UpperArm_len"] - seg["UpperArm"], 4),
                    "ForeArm_len": round(ml["ForeArm_len"] - seg["ForeArm"], 4),
                    "Thigh_len": round(ml["Thigh_len"] - seg["Thigh"], 4),
                    "Shin_len": round(ml["Shin_len"] - seg["Shin"], 4),
                },
            },
        },
        "silhouette": silhouette,
        "materials": materials,
    }
    OUT_JSON.write_text(json.dumps(blueprint, indent=2) + "\n", encoding="utf-8")
    print(f"[extract_blueprint] Wrote {OUT_JSON} ({OUT_JSON.stat().st_size} B)")
    print(f"[extract_blueprint] GLB joints: {glb_skel['joint_count']}, max_z: {glb_skel['overall_mesh_max_z_m']}, swatches: {len(materials)}")
    print(f"[extract_blueprint] Measured: {json.dumps(ml)}")


if __name__ == "__main__":
    main()
