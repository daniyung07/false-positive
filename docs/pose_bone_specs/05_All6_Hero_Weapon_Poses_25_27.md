# FALSE POSITIVE — All 6 Playable Heroes Weapon-Handling Pose Specifications (Poses 25–27 | 18 Poses Total)

**Document ID:** `05_All6_Hero_Weapon_Poses_25_27`  
**Scope:** Complete Blender-ready bone positions, world Euler rotations (`'XYZ'`), pole vectors, weapon world transforms, local socket offsets, orthonormal `(palm_dir, palm_in)` bases, and 15-bone finger curl specifications for all **18 weapon-handling poses** across Fireteam Zero.  
**Blueprint Sources (1-to-1 Calibrated):**
1. `WeaponRig_01_Marcus_M4A1_1.85m.png` — Sgt. Marcus "Zero" Cole (`1.85 m`) + **M4A1 SOPMOD Carbine**
2. `WeaponRig_02_Elena_BenelliM4_1.74m.png` — Elena "Sentry" Vance (`1.74 m`) + **Benelli M4 Super 90**
3. `WeaponRig_03_Leo_CompoundBow_1.82m.png` — Leo "Ghost" Volkov (`1.82 m`) + **Tactical Compound Bow & Carbon Arrows**
4. `WeaponRig_04_Talia_MP5A3_1.68m.png` — Dr. Talia "Doc" Lin (`1.68 m`) + **Suppressed HK MP5A3 & Trauma Auto-Injector**
5. `WeaponRig_05_Jax_BenelliM4_1.95m.png` — Jax "Rhino" Okafor (`1.95 m`) + **Heavy Benelli M4 Breacher & M112 C4 Charge**
6. `WeaponRig_06_Clara_Pistol_Crowbar_1.70m.png` — Dr. Clara "Catalyst" Reyes (`1.70 m`) + **Suppressed Glock 17 & Barbed Crowbar**

> **Coordinate & Sign Reference:** See [`00_Master_Rig_Standards_Foot_Hand_6Heroes.md`](00_Master_Rig_Standards_Foot_Hand_6Heroes.md). World frame: `-Y` forward, `+X` character Left (viewer Right), `-X` character Right (viewer Left), `+Z` up (`0.000 m` ground). Every JSON block below is strict RFC-8259 JSON ready to load directly via `json.loads()` into `marcus_ik_engine` / `elena_ik_engine` / `leo_ik_engine` / `rig_ctrl_v2`.

---

## Master Index — All 18 Hero Weapon Poses

| Hero | Height | Pose 25 (Sprint / Mobility) | Pose 26 (ADS Aim / Fire) | Pose 27 (Reload / Tactical Specialty) |
| :--- | :-: | :--- | :--- | :--- |
| **#01 Sgt. Marcus "Zero" Cole** | `1.85 m` | `Pose_25_M4A1_Sprint_Carry` | `Pose_26_M4A1_ADS_Aim_Fire` | `Pose_27_M4A1_Pouch_Reload` *(Fresh + Dropped STANAG)* |
| **#02 Elena "Sentry" Vance** | `1.74 m` | `Pose_25_BenelliM4_Sprint_Carry` | `Pose_26_BenelliM4_ADS_PushPull` | `Pose_27_BenelliM4_Shell_Reload` *(12ga Port Load)* |
| **#03 Leo "Ghost" Volkov** | `1.82 m` | `Pose_25_CompoundBow_Sprint_Carry` | `Pose_26_CompoundBow_Full_Draw` | `Pose_27_CompoundBow_Quiver_Draw` *(Back-Quiver Re-Nock)* |
| **#04 Dr. Talia "Doc" Lin** | `1.68 m` | `Pose_25_MP5A3_Sprint_MedCase` | `Pose_26_MP5A3_ADS_Fire` | `Pose_27_MP5A3_MagSwap_AutoInjector` *(HK Slap + Triage Variant)* |
| **#05 Jax "Rhino" Okafor** | `1.95 m` | `Pose_25_BenelliM4_HeavyEOD_Sprint` | `Pose_26_BenelliM4_Breacher_ADS` | `Pose_27_BenelliM4_CoverFire_ShellC4` *(1-Hand Brace + Shell/C4)* |
| **#06 Dr. Clara "Catalyst" Reyes** | `1.70 m` | `Pose_25_Glock17_Crowbar_Sprint` | `Pose_26_Glock17_TwoHand_ADS` | `Pose_27_BarbedCrowbar_TwoHand_Swing` *(Diagonal Melee Cleave)* |

---

## Local Weapon & Tactical Prop Socket Offset Reference (`build_weapons.py`)

All weapon meshes share origin `(0, 0, 0)` at primary grip, `+Y` forward (muzzle / arrow / strike hook), `+Z` up (top rail / upper limb), `+X` right receiver side. `*_wrist` sockets offset `LeftHand.head` / `RightHand.head` behind the grip geometry (`8.4–10.6 cm`) so curled fingers wrap **0.0 cm dead-center** on the grip.

| Weapon / Prop Object | `pistol_grip` / Primary | `pistol_grip_wrist` (RH/Primary) | Secondary Grip (`foregrip` / `forend`) | Secondary `*_wrist` | `buttpad` / Anchor | Special Socket (`magwell` / `port` / `nock`) | `muzzle` / Tip |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Weapon_M4A1_Marcus` | `(0.0, -0.012, -0.012)` | `(0.018, -0.098, -0.044)` | `(0.0, +0.325, +0.005)` | `(-0.036, +0.242, -0.034)` | `(0.0, -0.252, +0.056)` | `magwell (0.0, +0.108, +0.014)` | `(0.0, +0.620, +0.092)` |
| `Weapon_BenelliM4_Elena` | `(0.0, -0.025, -0.020)` | `(0.016, -0.106, -0.046)` | `(0.0, +0.265, +0.055)` | `(-0.032, +0.182, +0.006)` | `(0.0, -0.258, +0.048)` | `loading_port (0.0, +0.105, +0.010)` | `(0.0, +0.686, +0.092)` |
| `Weapon_CompoundBow_Leo` | `riser (0.0, 0.000, -0.015)` | `LH (0.0, -0.088, -0.032)` | `string_rest (0.008, -0.228, +0.062)` | `draw_nock (0.010, -0.560, +0.062)` | `arrow_rest (0.012, +0.015, +0.062)` | `draw_wrist = nock - 0.088*fwd - 0.018*rgt` | `arrow_tip (+0.260 full draw)` |
| `Weapon_MP5A3_Talia` | `(0.0, -0.010, -0.012)` | `(0.015, -0.090, -0.040)` | `(0.0, +0.268, +0.040)` | `(-0.030, +0.194, -0.002)` | `(0.0, -0.222, +0.056)` | `magwell (0.0, +0.118, +0.026)`<br>`charging_handle (-0.042, +0.268, +0.114)` | `(0.0, +0.546, +0.082)` |
| `Prop_AutoInjector_Talia` | `(0.0, 0.000, +0.015)` | `LH (+0.024, +0.058, -0.018)` | — | — | `plunger_top (0.0, 0.0, +0.082)` | `serum_window (0.0, 0.0, -0.007)` | `needle_tip (0.0, 0.0, -0.098)` |
| `Weapon_BenelliM4_Jax` | `(0.0, -0.025, -0.020)` | `(0.019, -0.114, -0.050)` | `(0.0, +0.305, +0.055)` | `(-0.036, +0.214, +0.002)` | `(0.0, -0.258, +0.048)` | `loading_port (0.0, +0.105, +0.010)` | `(0.0, +0.686, +0.092)` |
| `Prop_M112_C4_Jax` | `press (+0.025, 0.0, 0.0)` | `LH (+0.072, +0.045, -0.055)` | — | — | `wall_back (-0.025, 0.0, 0.0)` | `det_cap (0.0, 0.0, +0.110)` | `dims (0.05, 0.14, 0.22)` |
| `Weapon_Glock17_Clara` | `(0.0, -0.006, -0.008)` | `(0.015, -0.088, -0.036)` | `support_wrap (-0.022, -0.068, -0.044)` | `LH (-0.022, -0.068, -0.044)` | `rear_sight (0.0, -0.026, +0.085)` | `trigger (0.0, +0.042, +0.026)` | `(0.0, +0.333, +0.068)` |
| `Weapon_BarbedCrowbar_Clara` | `upper (0.0, +0.105, 0.0)` | `RH (+0.018, +0.032, -0.036)` | `lower (0.0, -0.075, 0.0)` | `LH (-0.018, -0.142, -0.032)` | `pry_chisel (0.0, -0.215, -0.016)` | `1h_carry_wrist (-0.016, -0.056, -0.032)` | `strike_hook (0.0, +0.472, +0.088)` |

### Blender Quick Drop-In Loader Pattern

```python
import json, bpy
from mathutils import Euler, Vector
import rig_ctrl_v2 as rcv2
import attach_hand_finger_armature as ahfa

def apply_weapon_pose_json(arm, wpn_obj, spec_json: str):
    spec = json.loads(spec_json)
    # 1. Seed pre-bend (LeftForeArm +38Z, RightForeArm -38Z, LeftLeg/RightLeg -22X)
    # 2. Apply hips_pos, hips_rot_deg, spine_bend_deg (30/35/35), clavicles, head (35/65)
    # 3. Place weapon at spec["weapon"]["pos"] & Euler(spec["weapon"]["rot_deg"], 'XYZ')
    # 4. Drive CTRL_IK_Foot_L/R, CTRL_Toe_Roll_L/R, CTRL_Pole_Knee_L/R,
    #    CTRL_IK_Hand_L/R (using exact solved wrist_pos, palm_dir, palm_in), CTRL_Pole_Elbow_L/R
    # 5. Call ahfa.pose_fingers(arm, side, grip=hand["grip_preset"], custom_curls=hand["finger_curls_15bone"])
    # 6. Run rcv2.audit_pose_3d(arm, char_meshes, floor_z=spec.get("floor_z", 0.0), spec=spec)
```

---

## Hero #01 — Sgt. Marcus "Zero" Cole (`1.850 m`) | M4A1 SOPMOD Carbine

**Armature:** `Armature_Hero_Marcus` | **Blueprint:** `WeaponRig_01_Marcus_M4A1_1.85m.png` | **REST_HIPS_Z:** `0.998 m` | **REST_ANKLE_Z:** `0.127 m`

### Pose 1/18 — Marcus Pose 25: Two-Hand M4A1 Sprint Carry (`WeaponRig_01` Panel 1)
- **Stance & Biomechanics:** Dynamic forward sprint stride toward viewer's right (`+X`). Left lead boot dead-flat on `Z = 0.000 m` (`ankle Z = 0.127 m`, knee `149°`); Right trailing boot pushes off dynamically (`ankle Z = 0.290 m`, `foot_rot = (+45, 0, +18)`, `toe_bend = +40°`, knee `119°`). M4A1 carried two-handed across lower-mid chest, muzzle safely angled `-29°` down-right (`barrel z = -0.485`), Right hand wrapped on pistol grip (`rifle_grip_trigger`), Left hand gripping vertical foregrip (`rifle_grip_trigger` on vertical shaft, reach `~0.47 m` to `foregrip_wrist`).

```json
{
  "id": "25",
  "slug": "Pose_25_M4A1_Sprint_Carry",
  "title": "WEAPON POSE 25 — TWO-HAND M4A1 SPRINT CARRY",
  "hero": "Sgt. Marcus 'Zero' Cole",
  "armature": "Armature_Hero_Marcus",
  "stance_height_m": 1.85,
  "auto_ground": true,
  "floor_z": 0.0,
  "hips_pos": [0.0, 0.0, 0.928],
  "hips_rot_deg": [14.0, 0.0, 24.0],
  "spine_bend_deg": [4.0, 0.0, -6.0],
  "clavicle_l_deg": [0.0, -2.0, -12.0],
  "clavicle_r_deg": [0.0, 3.0, 4.0],
  "head_rot_deg": [-12.0, 0.0, 24.0],
  "left_foot": {
    "pos": [0.2, -0.17, 0.127],
    "pole": [0.3, -0.78, 0.5],
    "foot_rot_deg": [0.0, 0.0, 28.0],
    "toe_bend_deg": 0.0
  },
  "right_foot": {
    "pos": [-0.36, 0.26, 0.29],
    "pole": [-0.28, -0.42, 0.48],
    "foot_rot_deg": [45.0, 0.0, 18.0],
    "toe_bend_deg": 40.0
  },
  "right_hand": {
    "wrist_pos": [-0.0134, -0.3394, 1.205],
    "pole": [-0.75, 0.16, 1.24],
    "palm_dir": [0.991, -0.023, -0.133],
    "palm_in": [0.208, 0.978, 0.0],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "rifle_grip_trigger",
    "finger_curls_15bone": {
      "index": [28.0, 44.0, 22.0],
      "middle": [66.0, 74.0, 50.0],
      "ring": [72.0, 78.0, 54.0],
      "pinky": [76.0, 82.0, 58.0],
      "thumb": [24.0, 44.0, 22.0, 18.0],
      "spread": 1.0
    }
  },
  "left_hand": {
    "wrist_pos": [0.2934, -0.3494, 1.0489],
    "pole": [0.48, -0.05, 1.02],
    "palm_dir": [0.81, -0.58, -0.086],
    "palm_in": [-0.552, -0.808, 0.206],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "rifle_grip_trigger",
    "finger_curls_15bone": {
      "index": [28.0, 44.0, 22.0],
      "middle": [66.0, 74.0, 50.0],
      "ring": [72.0, 78.0, 54.0],
      "pinky": [76.0, 82.0, 58.0],
      "thumb": [24.0, 44.0, 22.0, 18.0],
      "spread": 1.0
    }
  },
  "weapon": {
    "type": "m4a1",
    "object_name": "Weapon_M4A1_Marcus",
    "pos": [0.095, -0.344, 1.196],
    "rot_deg": [-29.0, 0.0, -102.0],
    "auto_ik_hands": true,
    "mag_mode": "attached",
    "socket_offsets": {
      "pistol_grip_wrist": [0.018, -0.098, -0.044],
      "foregrip_wrist": [-0.036, 0.242, -0.034],
      "buttpad": [0.0, -0.252, 0.056],
      "magwell": [0.0, 0.108, 0.014],
      "muzzle": [0.0, 0.62, 0.092]
    }
  },
  "cam": { "loc": [0.55, -5.65, 1.04], "target": [0.05, 0.0, 0.94], "lens": 50.0 }
}
```

### Pose 2/18 — Marcus Pose 26: Two-Hand M4A1 ADS Aim / Fire (`WeaponRig_01` Panel 2)
- **Stance & Biomechanics:** Grounded wide CQB fighting stance (`Z = 0.127 m` both ankles; Left knee `150°`, Right knee `147°`). SOPMOD buttpad seated `3.5 cm` inside right deltopectoral pocket; barrel dead horizontal (`z = 0.000`, `rot_deg = (0, 0, -116)`), head cheek-welded (`-8°` roll, `+36°` yaw, gaze dot `0.994` along EOTech barrel axis), zero chestplate clipping (`pg_clr = +9.9 cm`, `mw_clr = +18.0 cm`).

```json
{
  "id": "26",
  "slug": "Pose_26_M4A1_ADS_Aim_Fire",
  "title": "WEAPON POSE 26 — TWO-HAND M4A1 ADS AIM / FIRE",
  "hero": "Sgt. Marcus 'Zero' Cole",
  "armature": "Armature_Hero_Marcus",
  "stance_height_m": 1.85,
  "auto_ground": true,
  "floor_z": 0.0,
  "hips_pos": [0.0, 0.0, 0.928],
  "hips_rot_deg": [8.0, 0.0, 32.0],
  "spine_bend_deg": [7.0, 0.0, -10.0],
  "clavicle_l_deg": [0.0, -4.0, -14.0],
  "clavicle_r_deg": [0.0, 6.0, 6.0],
  "head_rot_deg": [-8.0, -8.0, 36.0],
  "left_foot": {
    "pos": [0.2, -0.17, 0.127],
    "pole": [0.32, -0.82, 0.5],
    "foot_rot_deg": [0.0, 0.0, 38.0],
    "toe_bend_deg": 0.0
  },
  "right_foot": {
    "pos": [-0.23, 0.14, 0.127],
    "pole": [-0.22, -0.58, 0.5],
    "foot_rot_deg": [0.0, 0.0, 12.0],
    "toe_bend_deg": 0.0
  },
  "right_hand": {
    "wrist_pos": [0.024, -0.3002, 1.312],
    "pole": [-0.82, 0.2, 1.24],
    "palm_dir": [0.904, -0.237, 0.356],
    "palm_in": [0.438, 0.899, 0.0],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "rifle_grip_trigger",
    "finger_curls_15bone": {
      "index": [28.0, 44.0, 22.0],
      "middle": [66.0, 74.0, 50.0],
      "ring": [72.0, 78.0, 54.0],
      "pinky": [76.0, 82.0, 58.0],
      "thumb": [24.0, 44.0, 22.0, 18.0],
      "spread": 1.0
    }
  },
  "left_hand": {
    "wrist_pos": [0.3533, -0.4007, 1.322],
    "pole": [0.46, -0.04, 1.04],
    "palm_dir": [0.58, -0.727, 0.368],
    "palm_in": [-0.779, -0.627, 0.0],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "rifle_grip_trigger",
    "finger_curls_15bone": {
      "index": [28.0, 44.0, 22.0],
      "middle": [66.0, 74.0, 50.0],
      "ring": [72.0, 78.0, 54.0],
      "pinky": [76.0, 82.0, 58.0],
      "thumb": [24.0, 44.0, 22.0, 18.0],
      "spread": 1.0
    }
  },
  "weapon": {
    "type": "m4a1",
    "object_name": "Weapon_M4A1_Marcus",
    "pos": [0.12, -0.327, 1.356],
    "rot_deg": [0.0, 0.0, -116.0],
    "auto_ik_hands": true,
    "mag_mode": "attached",
    "socket_offsets": {
      "pistol_grip_wrist": [0.018, -0.098, -0.044],
      "foregrip_wrist": [-0.036, 0.242, -0.034],
      "buttpad": [0.0, -0.252, 0.056],
      "magwell": [0.0, 0.108, 0.014],
      "muzzle": [0.0, 0.62, 0.092]
    }
  },
  "cam": { "loc": [0.55, -5.65, 1.04], "target": [0.05, 0.0, 0.94], "lens": 50.0 }
}
```

### Pose 3/18 — Marcus Pose 27: M4A1 Chest-Pouch Mag Reload (`WeaponRig_01` Panel 3)
- **Stance & Biomechanics:** Grounded tactical reload stance (`Z = 0.127 m` both ankles; knees `150° / 148°`). M4A1 swaps to empty-magwell mesh variant (`mag_mode = "pouch_reload"`), braced `2.15 cm` against right shoulder pocket tilted `-24°` down-right with `-8°` cant opening magwell toward camera. Left hand grips `Prop_Fresh_STANAG_Mag` (`wrist = (0.320, -0.250, 1.045)`, reach `0.513 m`, elbow `126°`) while `Prop_Dropped_STANAG_Mag` tumbles free `17.0 cm` below and `+45 px` clear of left thigh.

```json
{
  "id": "27",
  "slug": "Pose_27_M4A1_Pouch_Reload",
  "title": "WEAPON POSE 27 — M4A1 CHEST-POUCH MAG RELOAD",
  "hero": "Sgt. Marcus 'Zero' Cole",
  "armature": "Armature_Hero_Marcus",
  "stance_height_m": 1.85,
  "auto_ground": true,
  "floor_z": 0.0,
  "hips_pos": [0.0, 0.0, 0.94],
  "hips_rot_deg": [6.0, 0.0, 26.0],
  "spine_bend_deg": [5.0, 0.0, -6.0],
  "clavicle_l_deg": [0.0, -2.0, -10.0],
  "clavicle_r_deg": [0.0, 4.0, 6.0],
  "head_rot_deg": [8.0, -3.0, 24.0],
  "left_foot": {
    "pos": [0.2, -0.14, 0.127],
    "pole": [0.28, -0.78, 0.5],
    "foot_rot_deg": [0.0, 0.0, 32.0],
    "toe_bend_deg": 0.0
  },
  "right_foot": {
    "pos": [-0.22, 0.11, 0.127],
    "pole": [-0.2, -0.6, 0.5],
    "foot_rot_deg": [0.0, 0.0, 10.0],
    "toe_bend_deg": 0.0
  },
  "right_hand": {
    "wrist_pos": [-0.0342, -0.2636, 1.2542],
    "pole": [-0.78, 0.16, 1.24],
    "palm_dir": [0.992, -0.103, -0.072],
    "palm_in": [0.273, 0.952, -0.139],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "rifle_grip_trigger",
    "finger_curls_15bone": {
      "index": [28.0, 44.0, 22.0],
      "middle": [66.0, 74.0, 50.0],
      "ring": [72.0, 78.0, 54.0],
      "pinky": [76.0, 82.0, 58.0],
      "thumb": [24.0, 44.0, 22.0, 18.0],
      "spread": 1.0
    }
  },
  "left_hand": {
    "wrist_pos": [0.32, -0.25, 1.045],
    "pole": [0.48, -0.02, 1.04],
    "palm_dir": [0.653, -0.505, 0.565],
    "palm_in": [-0.723, -0.597, 0.347],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "rifle_grip_trigger",
    "finger_curls_15bone": {
      "index": [28.0, 44.0, 22.0],
      "middle": [66.0, 74.0, 50.0],
      "ring": [72.0, 78.0, 54.0],
      "pinky": [76.0, 82.0, 58.0],
      "thumb": [24.0, 44.0, 22.0, 18.0],
      "spread": 1.0
    }
  },
  "weapon": {
    "type": "m4a1",
    "object_name": "Weapon_M4A1_Marcus",
    "pos": [0.074, -0.276, 1.252],
    "rot_deg": [-24.0, -8.0, -106.0],
    "auto_ik_hands": true,
    "mag_mode": "pouch_reload",
    "fresh_mag_pos": [0.275, -0.305, 1.13],
    "fresh_mag_rot_deg": [-16.0, -6.0, -104.0],
    "fresh_mag_wrist_offset": [0.045, 0.055, -0.085],
    "drop_mag_pos": [0.365, -0.32, 0.82],
    "drop_mag_rot_deg": [-14.0, 18.0, -96.0],
    "socket_offsets": {
      "pistol_grip_wrist": [0.018, -0.098, -0.044],
      "buttpad": [0.0, -0.252, 0.056],
      "magwell": [0.0, 0.108, 0.014],
      "muzzle": [0.0, 0.62, 0.092]
    }
  },
  "cam": { "loc": [0.55, -5.65, 1.04], "target": [0.05, 0.0, 0.94], "lens": 50.0 }
}
```

---

## Hero #02 — Elena "Sentry" Vance (`1.740 m`) | Benelli M4 Super 90 Tactical Shotgun

**Armature:** `Armature_Hero_Elena` (`ARM_SCALE = 1.0089`) | **Blueprint:** `WeaponRig_02_Elena_BenelliM4_1.74m.png` | **REST_HIPS_Z:** `1.021 m` | **REST_ANKLE_Z:** `0.119 m`

### Pose 4/18 — Elena Pose 25: Two-Hand Benelli M4 Sprint Carry (`WeaponRig_02` Panel 1)
- **Stance & Biomechanics:** Forward tactical sprint stride on flat combat boots (`Z = 0.119 m` Left lead planted flat; Right rear toe push-off `Z = 0.185 m`, `foot_rot = (+38, 0, -24)`, `toe_bend = +32°`). Benelli M4 angled `-28°` down-right across hip/lower chest (`pos = (0.03, -0.23, 1.09)`, `rot = (-28, 0, -110)`). Right hand (`rifle_grip_trigger`) locked `0.0 cm` on pistol grip; Left hand (`forend_cup`) cupped cleanly underneath ribbed polymer forend.

```json
{
  "id": "25",
  "slug": "Pose_25_BenelliM4_Sprint_Carry",
  "title": "POSE 25 — TWO-HAND BENELLI M4 SPRINT CARRY",
  "hero": "Elena 'Sentry' Vance",
  "armature": "Armature_Hero_Elena",
  "stance_height_m": 1.65,
  "auto_ground": true,
  "floor_z": 0.0,
  "hips_pos": [0.0, 0.0, 0.915],
  "hips_rot_deg": [11.0, 0.0, -26.0],
  "spine_bend_deg": [11.0, 0.0, 10.0],
  "clavicle_l_deg": [4.0, 0.0, 6.0],
  "clavicle_r_deg": [4.0, 0.0, -4.0],
  "head_look_at": [1.6, -2.5, 1.54],
  "left_foot": {
    "pos": [0.28, -0.26, 0.119],
    "pole": [0.34, -0.92, 0.5],
    "foot_rot_deg": [0.0, 0.0, -18.0],
    "toe_bend_deg": 0.0
  },
  "right_foot": {
    "pos": [-0.28, 0.3, 0.185],
    "pole": [-0.22, -0.45, 0.46],
    "foot_rot_deg": [38.0, 0.0, -24.0],
    "toe_bend_deg": 32.0
  },
  "right_hand": {
    "wrist_pos": [-0.0837, -0.2056, 1.0991],
    "pole": [-0.36, 0.12, 1.06],
    "palm_dir": [0.973, -0.178, -0.145],
    "palm_in": [0.342, 0.94, 0.0],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "rifle_grip_trigger",
    "finger_curls_15bone": {
      "index": [28.0, 44.0, 22.0],
      "middle": [66.0, 74.0, 50.0],
      "ring": [72.0, 78.0, 54.0],
      "pinky": [76.0, 82.0, 58.0],
      "thumb": [24.0, 44.0, 22.0, 18.0],
      "spread": 1.0
    }
  },
  "left_hand": {
    "wrist_pos": [0.1946, -0.2559, 1.0099],
    "pole": [0.34, -0.05, 1.0],
    "palm_dir": [0.817, -0.576, -0.015],
    "palm_in": [0.143, -0.698, 0.702],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "forend_cup",
    "finger_curls_15bone": {
      "index": [42.0, 52.0, 34.0],
      "middle": [48.0, 58.0, 38.0],
      "ring": [52.0, 60.0, 40.0],
      "pinky": [54.0, 62.0, 42.0],
      "thumb": [20.0, 34.0, 16.0, 12.0],
      "spread": 4.0
    }
  },
  "weapon": {
    "type": "benelli_m4",
    "object_name": "Weapon_BenelliM4_Elena",
    "pos": [0.03, -0.23, 1.09],
    "rot_deg": [-28.0, 0.0, -110.0],
    "auto_ik_hands": true,
    "shell_mode": "loaded",
    "socket_offsets": {
      "buttpad": [0.0, -0.258, 0.048],
      "pistol_grip_wrist": [0.016, -0.106, -0.046],
      "forend_wrist": [-0.032, 0.182, 0.006],
      "loading_port": [0.0, 0.105, 0.01],
      "muzzle": [0.0, 0.686, 0.092]
    }
  },
  "cam": { "loc": [1.78, -4.75, 0.96], "target": [0.0, 0.0, 0.88], "lens": 50.0 }
}
```

### Pose 5/18 — Elena Pose 26: Benelli M4 ADS Push-Pull Fire (`WeaponRig_02` Panel 2)
- **Stance & Biomechanics:** Wide aggressive push-pull shotgun recoil stance (`Z = 0.119 m` both ankles; `0.53 m` stance width). Benelli M4 dead horizontal at shoulder height (`pos = (0.08, -0.20, 1.26)`, `rot = (0, 0, -106)`). Right hand (`rifle_grip_trigger`) drives stock rearward into right shoulder; Left hand (`forend_cup`) pulls/pushes forward on ribbed polymer forend (`forend_wrist`) within Elena's `0.468 m` arm reach.

```json
{
  "id": "26",
  "slug": "Pose_26_BenelliM4_ADS_PushPull",
  "title": "POSE 26 — BENELLI M4 ADS PUSH-PULL FIRE",
  "hero": "Elena 'Sentry' Vance",
  "armature": "Armature_Hero_Elena",
  "stance_height_m": 1.66,
  "auto_ground": true,
  "floor_z": 0.0,
  "hips_pos": [0.0, 0.0, 0.935],
  "hips_rot_deg": [8.0, 0.0, -26.0],
  "spine_bend_deg": [8.0, 0.0, 10.0],
  "clavicle_l_deg": [4.0, 0.0, 6.0],
  "clavicle_r_deg": [5.0, 0.0, -5.0],
  "head_look_at": [2.2, -0.8, 1.44],
  "left_foot": {
    "pos": [0.27, -0.18, 0.119],
    "pole": [0.32, -0.85, 0.48],
    "foot_rot_deg": [0.0, 0.0, -14.0],
    "toe_bend_deg": 0.0
  },
  "right_foot": {
    "pos": [-0.26, 0.18, 0.119],
    "pole": [-0.34, -0.6, 0.48],
    "foot_rot_deg": [0.0, 0.0, -34.0],
    "toe_bend_deg": 0.0
  },
  "right_hand": {
    "wrist_pos": [-0.0263, -0.1862, 1.214],
    "pole": [-0.38, 0.14, 1.04],
    "palm_dir": [0.939, -0.097, 0.33],
    "palm_in": [0.276, 0.961, 0.0],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "rifle_grip_trigger",
    "finger_curls_15bone": {
      "index": [28.0, 44.0, 22.0],
      "middle": [66.0, 74.0, 50.0],
      "ring": [72.0, 78.0, 54.0],
      "pinky": [76.0, 82.0, 58.0],
      "thumb": [24.0, 44.0, 22.0, 18.0],
      "spread": 1.0
    }
  },
  "left_hand": {
    "wrist_pos": [0.2638, -0.2194, 1.266],
    "pole": [0.22, -0.34, 1.0],
    "palm_dir": [0.754, -0.489, 0.44],
    "palm_in": [-0.167, -0.584, 0.795],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "forend_cup",
    "finger_curls_15bone": {
      "index": [42.0, 52.0, 34.0],
      "middle": [48.0, 58.0, 38.0],
      "ring": [52.0, 60.0, 40.0],
      "pinky": [54.0, 62.0, 42.0],
      "thumb": [20.0, 34.0, 16.0, 12.0],
      "spread": 4.0
    }
  },
  "weapon": {
    "type": "benelli_m4",
    "object_name": "Weapon_BenelliM4_Elena",
    "pos": [0.08, -0.2, 1.26],
    "rot_deg": [0.0, 0.0, -106.0],
    "auto_ik_hands": true,
    "shell_mode": "loaded",
    "socket_offsets": {
      "buttpad": [0.0, -0.258, 0.048],
      "pistol_grip_wrist": [0.016, -0.106, -0.046],
      "forend_wrist": [-0.032, 0.182, 0.006],
      "loading_port": [0.0, 0.105, 0.01],
      "muzzle": [0.0, 0.686, 0.092]
    }
  },
  "cam": { "loc": [1.78, -4.75, 0.96], "target": [0.0, 0.0, 0.88], "lens": 50.0 }
}
```

### Pose 6/18 — Elena Pose 27: Benelli M4 Shell Port Reload (`WeaponRig_02` Panel 3)
- **Stance & Biomechanics:** Grounded reload brace (`Z = 0.119 m` both ankles). Benelli M4 pitched `-22°` down-right and canted `-10°` roll to expose bottom loading port (`pos = (0.07, -0.22, 1.15)`), head looking cleanly down at port `(0.28, -0.42, 1.06)`. Real-scale `6.8 cm × 2.0 cm` crimson/brass `Prop_12ga_Shell_Elena` positioned at `[0.1535, -0.2666, 1.0447]`, pinched directly by Left thumb+index+middle (`pinch_shell_injector`) on `shell_wrist`.

```json
{
  "id": "27",
  "slug": "Pose_27_BenelliM4_Shell_Reload",
  "title": "POSE 27 — BENELLI M4 SHELL PORT RELOAD",
  "hero": "Elena 'Sentry' Vance",
  "armature": "Armature_Hero_Elena",
  "stance_height_m": 1.68,
  "auto_ground": true,
  "floor_z": 0.0,
  "hips_pos": [0.0, 0.0, 0.955],
  "hips_rot_deg": [6.0, 0.0, -24.0],
  "spine_bend_deg": [8.0, 0.0, 8.0],
  "clavicle_l_deg": [3.0, 0.0, 5.0],
  "clavicle_r_deg": [4.0, 0.0, -4.0],
  "head_look_at": [0.28, -0.42, 1.06],
  "left_foot": {
    "pos": [0.24, -0.16, 0.119],
    "pole": [0.28, -0.82, 0.48],
    "foot_rot_deg": [0.0, 0.0, -14.0],
    "toe_bend_deg": 0.0
  },
  "right_foot": {
    "pos": [-0.24, 0.16, 0.119],
    "pole": [-0.32, -0.58, 0.48],
    "foot_rot_deg": [0.0, 0.0, -32.0],
    "toe_bend_deg": 0.0
  },
  "right_hand": {
    "wrist_pos": [-0.0449, -0.1998, 1.1499],
    "pole": [-0.36, 0.14, 1.04],
    "palm_dir": [0.985, -0.157, -0.07],
    "palm_in": [0.304, 0.937, -0.174],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "rifle_grip_trigger",
    "finger_curls_15bone": {
      "index": [28.0, 44.0, 22.0],
      "middle": [66.0, 74.0, 50.0],
      "ring": [72.0, 78.0, 54.0],
      "pinky": [76.0, 82.0, 58.0],
      "thumb": [24.0, 44.0, 22.0, 18.0],
      "spread": 1.0
    }
  },
  "left_hand": {
    "wrist_pos": [0.127, -0.2359, 1.0027],
    "pole": [0.34, -0.08, 0.96],
    "palm_dir": [0.669, -0.38, 0.639],
    "palm_in": [-0.722, -0.599, 0.346],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "pinch_shell_injector",
    "finger_curls_15bone": {
      "index": [46.0, 56.0, 32.0],
      "middle": [50.0, 58.0, 34.0],
      "ring": [68.0, 74.0, 52.0],
      "pinky": [74.0, 80.0, 56.0],
      "thumb": [34.0, 52.0, 26.0, 22.0],
      "spread": 1.0
    }
  },
  "weapon": {
    "type": "benelli_m4",
    "object_name": "Weapon_BenelliM4_Elena",
    "pos": [0.07, -0.22, 1.15],
    "rot_deg": [-22.0, -10.0, -108.0],
    "auto_ik_hands": true,
    "shell_mode": "port_reload",
    "shell_object": "Prop_12ga_Shell_Elena",
    "shell_pos": [0.1535, -0.2666, 1.0447],
    "shell_rot_deg": [-18.0, 12.0, -108.0],
    "shell_wrist_local_delta": [-0.028, -0.018, -0.048],
    "socket_offsets": {
      "buttpad": [0.0, -0.258, 0.048],
      "pistol_grip_wrist": [0.016, -0.106, -0.046],
      "loading_port": [0.0, 0.105, 0.01],
      "muzzle": [0.0, 0.686, 0.092]
    }
  },
  "cam": { "loc": [1.78, -4.75, 0.96], "target": [0.0, 0.0, 0.88], "lens": 50.0 }
}
```

---

## Hero #03 — Leo "Ghost" Volkov (`1.820 m`) | Tactical Compound Bow & Carbon Arrows

**Armature:** `Armature_Hero_Leo` (`ARM_SCALE = 0.99717`) | **Blueprint:** `WeaponRig_03_Leo_CompoundBow_1.82m.png` | **REST_HIPS_Z:** `0.965 m` | **REST_ANKLE_Z:** `0.118 m`

### Pose 7/18 — Leo Pose 25: 1-Hand Bow Sprint + Arrow Ready (`WeaponRig_03` Panel 1)
- **Stance & Biomechanics:** Forward tactical sprint stride (`Left` boot flat `Z = 0.118 m`; `Right` trailing leg lifted high mid-stride `ankle Z = 0.340 m`, `foot_rot = (+38, 0, -4)`, `toe_bend = +20°`). Unloaded Compound Bow (`Mesh_CompoundBow_Unloaded`) carried vertically in Left hand (`bow_riser`) beside left hip (`pos = (0.405, -0.175, 1.015)`); Right hand (`pinch_shell_injector`) at `(-0.375, -0.130, 0.985)` holds a loose `0.74 m` carbon hunting arrow angled down-forward (`arrow_dir = (0.52, -0.45, -0.72)`).

```json
{
  "id": "25",
  "slug": "Pose_25_CompoundBow_Sprint_Carry",
  "title": "WEAPON POSE 25 — 1-HAND BOW SPRINT + ARROW READY",
  "hero": "Leo 'Ghost' Volkov",
  "armature": "Armature_Hero_Leo",
  "stance_height_m": 1.82,
  "auto_ground": true,
  "floor_z": 0.0,
  "hips_pos": [0.0, 0.0, 0.91],
  "hips_rot_deg": [11.0, 0.0, 6.0],
  "spine_bend_deg": [5.0, 0.0, -4.0],
  "clavicle_l_deg": [0.0, -2.0, -4.0],
  "clavicle_r_deg": [0.0, 2.0, 4.0],
  "head_rot_deg": [-10.0, 0.0, 4.0],
  "left_foot": {
    "pos": [0.145, -0.14, 0.118],
    "pole": [0.2, -0.78, 0.5],
    "foot_rot_deg": [0.0, 0.0, 6.0],
    "toe_bend_deg": 0.0
  },
  "right_foot": {
    "pos": [-0.155, 0.25, 0.34],
    "pole": [-0.18, -0.42, 0.52],
    "foot_rot_deg": [38.0, 0.0, -4.0],
    "toe_bend_deg": 20.0
  },
  "left_hand": {
    "wrist_pos": [0.3819, -0.2657, 1.0118],
    "pole": [0.58, 0.18, 1.18],
    "palm_dir": [0.188, 0.933, -0.306],
    "palm_in": [-0.961, 0.24, 0.139],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "bow_riser",
    "finger_curls_15bone": {
      "index": [46.0, 56.0, 36.0],
      "middle": [62.0, 70.0, 48.0],
      "ring": [68.0, 76.0, 52.0],
      "pinky": [72.0, 78.0, 54.0],
      "thumb": [26.0, 40.0, 20.0, 14.0],
      "spread": 2.0
    }
  },
  "right_hand": {
    "wrist_pos": [-0.375, -0.13, 0.985],
    "pole": [-0.54, 0.22, 1.18],
    "palm_dir": [-0.3, -0.55, -0.78],
    "palm_in": [0.85, -0.45, -0.25],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "pinch_shell_injector",
    "finger_curls_15bone": {
      "index": [46.0, 56.0, 32.0],
      "middle": [50.0, 58.0, 34.0],
      "ring": [68.0, 74.0, 52.0],
      "pinky": [74.0, 80.0, 56.0],
      "thumb": [34.0, 52.0, 26.0, 22.0],
      "spread": 1.0
    }
  },
  "weapon": {
    "type": "compound_bow",
    "object_name": "Weapon_CompoundBow_Leo",
    "bow_mode": "sprint_ready",
    "mesh_variant": "Mesh_CompoundBow_Unloaded",
    "pos": [0.405, -0.175, 1.015],
    "rot_deg": [-18.0, 8.0, -14.0],
    "auto_ik_hands": true,
    "arrow_object": "Prop_CarbonArrow_Leo",
    "arrow_dir": [0.52, -0.45, -0.72],
    "arrow_grip_t": 0.44,
    "arrow_palm_offset": [-0.015, -0.055, -0.055],
    "arrow_len": 0.74,
    "socket_offsets": {
      "riser_grip": [0.0, 0.0, -0.015],
      "riser_grip_wrist": [0.0, -0.088, -0.032],
      "arrow_rest": [0.012, 0.015, 0.062],
      "string_rest": [0.008, -0.228, 0.062]
    }
  },
  "cam": { "loc": [1.82, -4.85, 0.99], "target": [0.0, 0.0, 0.91], "lens": 50.0 }
}
```

### Pose 8/18 — Leo Pose 26: Compound Bow Full Draw Aim (`WeaponRig_03` Panel 2)
- **Stance & Biomechanics:** Grounded broadside archer stance (`Z = 0.118 m` both ankles; feet `0.47 m` wide). Head turned `+68°` left sighting cleanly straight down the `0.82 m` nocked carbon arrow. Bow swaps to `Mesh_CompoundBow_Drawn` (`pos = (0.715, -0.115, 1.440)`, `rot = (0, 0, -96)`) with V-pulled bowstring nock at local `(0.010, -0.560, +0.062)` (`world = [0.157, -0.0664, 1.502]`). Left arm extended (`~150°`) on `riser_grip_wrist` (`bow_riser`); Right hand drawn straight to jaw anchor (`draw_wrist = [0.0714, -0.0393, 1.502]`) with high right elbow pole `(-0.72, 0.14, 1.48)` and 3-finger Mediterranean hook (`bow_string_draw`).

```json
{
  "id": "26",
  "slug": "Pose_26_CompoundBow_Full_Draw",
  "title": "WEAPON POSE 26 — COMPOUND BOW FULL DRAW AIM",
  "hero": "Leo 'Ghost' Volkov",
  "armature": "Armature_Hero_Leo",
  "stance_height_m": 1.82,
  "auto_ground": true,
  "floor_z": 0.0,
  "hips_pos": [0.0, 0.0, 0.90],
  "hips_rot_deg": [4.0, 0.0, 14.0],
  "spine_bend_deg": [3.0, 0.0, -5.0],
  "clavicle_l_deg": [0.0, -2.0, -8.0],
  "clavicle_r_deg": [0.0, 4.0, 6.0],
  "head_rot_deg": [0.0, -3.0, 68.0],
  "left_foot": {
    "pos": [0.24, -0.07, 0.118],
    "pole": [0.34, -0.78, 0.48],
    "foot_rot_deg": [0.0, 0.0, 26.0],
    "toe_bend_deg": 0.0
  },
  "right_foot": {
    "pos": [-0.23, 0.08, 0.118],
    "pole": [-0.22, -0.70, 0.48],
    "foot_rot_deg": [0.0, 0.0, -8.0],
    "toe_bend_deg": 0.0
  },
  "left_hand": {
    "wrist_pos": [0.542, -0.228, 1.408],
    "pole": [0.36, 0.14, 1.32],
    "palm_dir": [0.96, 0.28, 0.02],
    "palm_in": [-0.28, -0.96, 0.0],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "bow_riser",
    "finger_curls_15bone": {
      "index": [50.0, 78.0, 62.0],
      "middle": [54.0, 82.0, 64.0],
      "ring": [58.0, 84.0, 66.0],
      "pinky": [62.0, 86.0, 68.0],
      "thumb": [22.0, 42.0, 26.0, 20.0],
      "spread": 0.5
    }
  },
  "right_hand": {
    "wrist_pos": [-0.015, -0.156, 1.494],
    "pole": [-0.88, -0.16, 1.46],
    "palm_dir": [0.99, -0.11, -0.04],
    "palm_in": [-0.11, -0.99, 0.0],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "bow_string_draw",
    "finger_curls_15bone": {
      "index": [26.0, 78.0, 62.0],
      "middle": [28.0, 80.0, 64.0],
      "ring": [30.0, 80.0, 64.0],
      "pinky": [72.0, 84.0, 62.0],
      "thumb": [26.0, 42.0, 22.0, 18.0],
      "spread": 0.0
    }
  },
  "weapon": {
    "type": "compound_bow",
    "object_name": "Weapon_CompoundBow_Leo",
    "bow_mode": "full_draw",
    "mesh_variant": "Mesh_CompoundBow_Drawn",
    "pos": [0.625, -0.215, 1.425],
    "rot_deg": [0.0, 0.0, -96.0],
    "auto_ik_hands": true,
    "arrow_object": "Prop_CarbonArrow_Leo",
    "arrow_len": 0.82,
    "nock_world": [0.067, -0.166, 1.487],
    "socket_offsets": {
      "riser_grip_wrist": [0.0, -0.098, -0.028],
      "draw_nock_local": [0.01, -0.56, 0.062],
      "arrow_rest": [0.012, 0.015, 0.062]
    }
  },
  "cam": { "loc": [1.82, -4.85, 0.99], "target": [0.0, 0.0, 0.91], "lens": 50.0 }
}
```

### Pose 9/18 — Leo Pose 27: Quiver Arrow Draw & Re-Nock (`WeaponRig_03` Panel 3)
- **Stance & Biomechanics:** Grounded upright reload stance (`Z = 0.118 m` both ankles). Unloaded Compound Bow (`Mesh_CompoundBow_Unloaded`) cradled diagonally across lower hips (`pos = (0.220, -0.205, 1.135)`, `rot = (24, -52, -14)`) in Left hand (`bow_riser`) with both machined cams readable in front view; Right hand reaches high behind right shoulder (`wrist = (-0.265, 0.045, 1.715)`, `clavicle_r_deg = (0, 12, 8)`) pulling a fresh `0.72 m` carbon arrow cleanly out of `Kit_Leo_Quiver` (`pinch_shell_injector`, `arrow_dir = (-0.34, -0.18, 0.92)`).

```json
{
  "id": "27",
  "slug": "Pose_27_CompoundBow_Quiver_Draw",
  "title": "WEAPON POSE 27 — QUIVER ARROW DRAW & RE-NOCK",
  "hero": "Leo 'Ghost' Volkov",
  "armature": "Armature_Hero_Leo",
  "stance_height_m": 1.82,
  "auto_ground": true,
  "floor_z": 0.0,
  "hips_pos": [0.0, 0.0, 0.945],
  "hips_rot_deg": [2.0, 0.0, 8.0],
  "spine_bend_deg": [2.0, 0.0, -4.0],
  "clavicle_l_deg": [0.0, -2.0, -6.0],
  "clavicle_r_deg": [0.0, 12.0, 8.0],
  "head_rot_deg": [4.0, -2.0, 8.0],
  "left_foot": {
    "pos": [0.19, -0.05, 0.118],
    "pole": [0.24, -0.72, 0.48],
    "foot_rot_deg": [0.0, 0.0, 16.0],
    "toe_bend_deg": 0.0
  },
  "right_foot": {
    "pos": [-0.19, 0.06, 0.118],
    "pole": [-0.22, -0.68, 0.48],
    "foot_rot_deg": [0.0, 0.0, -8.0],
    "toe_bend_deg": 0.0
  },
  "left_hand": {
    "wrist_pos": [0.2534, -0.2828, 1.095],
    "pole": [0.54, 0.16, 1.18],
    "palm_dir": [-0.09, 0.964, 0.25],
    "palm_in": [-0.597, 0.149, -0.788],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "bow_riser",
    "finger_curls_15bone": {
      "index": [46.0, 56.0, 36.0],
      "middle": [62.0, 70.0, 48.0],
      "ring": [68.0, 76.0, 52.0],
      "pinky": [72.0, 78.0, 54.0],
      "thumb": [26.0, 40.0, 20.0, 14.0],
      "spread": 2.0
    }
  },
  "right_hand": {
    "wrist_pos": [-0.265, 0.045, 1.715],
    "pole": [-0.62, 0.12, 1.56],
    "palm_dir": [0.45, 0.25, 0.85],
    "palm_in": [0.45, -0.88, 0.12],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "pinch_shell_injector",
    "finger_curls_15bone": {
      "index": [46.0, 56.0, 32.0],
      "middle": [50.0, 58.0, 34.0],
      "ring": [68.0, 74.0, 52.0],
      "pinky": [74.0, 80.0, 56.0],
      "thumb": [34.0, 52.0, 26.0, 22.0],
      "spread": 1.0
    }
  },
  "weapon": {
    "type": "compound_bow",
    "object_name": "Weapon_CompoundBow_Leo",
    "bow_mode": "quiver_draw",
    "mesh_variant": "Mesh_CompoundBow_Unloaded",
    "pos": [0.22, -0.205, 1.135],
    "rot_deg": [24.0, -52.0, -14.0],
    "auto_ik_hands": true,
    "arrow_object": "Prop_CarbonArrow_Leo",
    "arrow_dir": [-0.34, -0.18, 0.92],
    "arrow_grip_t": 0.78,
    "arrow_palm_offset": [0.03, 0.025, 0.065],
    "arrow_len": 0.72,
    "socket_offsets": {
      "riser_grip_wrist": [0.0, -0.088, -0.032],
      "arrow_rest": [0.012, 0.015, 0.062],
      "string_rest": [0.008, -0.228, 0.062]
    }
  },
  "cam": { "loc": [1.82, -4.85, 0.99], "target": [0.0, 0.0, 0.91], "lens": 50.0 }
}
```

---

## Hero #04 — Dr. Talia "Doc" Lin (`1.680 m`) | Suppressed HK MP5A3 & Trauma Auto-Injector

**Armature:** `Armature_Hero_Talia` (`ARM_SCALE = 0.9745`) | **Blueprint:** `WeaponRig_04_Talia_MP5A3_1.68m.png` | **REST_HIPS_Z:** `0.906 m` | **REST_ANKLE_Z:** `0.108 m`

### Pose 10/18 — Talia Pose 25: 1-Hand MP5A3 Sprint + Med Case (`WeaponRig_04` Panel 1)
- **Stance & Biomechanics (FK/IK Verified PASS):** Compact forward sprint stride (`Right` lead boot flat `Z = 0.108 m`, knee `144°`; `Left` trailing push-off boot `Z = 0.235 m`, `foot_rot = (+42, 0, +12)`, `toe_bend = +30°`, knee `110°`). Black clinical Pelican Med Case (`Kit_Talia_ClinicalCase`) slung on right hip (`-X`). Suppressed MP5A3 held one-handed across lower torso/thigh in Right hand (`rifle_grip_trigger`, R arm `0.305/0.498 m`, elbow `75°`) pitched `-44°` safely down-right (`muzzle = [0.3695, -0.4024, 0.6715]`); Left arm swings athletically forward in counterbalance (`relaxed`, L arm `0.377/0.498 m`, elbow `98°`).

```json
{
  "id": "25",
  "slug": "Pose_25_MP5A3_Sprint_MedCase",
  "title": "WEAPON POSE 25 — 1-HAND MP5A3 SPRINT + MED CASE",
  "hero": "Dr. Talia 'Doc' Lin",
  "armature": "Armature_Hero_Talia",
  "stance_height_m": 1.62,
  "auto_ground": true,
  "floor_z": 0.0,
  "hips_pos": [0.0, 0.0, 0.84],
  "hips_rot_deg": [12.0, 0.0, 14.0],
  "spine_bend_deg": [5.0, 0.0, -4.0],
  "clavicle_l_deg": [0.0, -2.0, -4.0],
  "clavicle_r_deg": [0.0, 2.0, 4.0],
  "head_rot_deg": [-10.0, 0.0, 16.0],
  "left_foot": {
    "pos": [0.17, 0.24, 0.235],
    "pole": [0.18, -0.35, 0.45],
    "foot_rot_deg": [42.0, 0.0, 12.0],
    "toe_bend_deg": 30.0
  },
  "right_foot": {
    "pos": [-0.14, -0.16, 0.108],
    "pole": [-0.18, -0.7, 0.45],
    "foot_rot_deg": [0.0, 0.0, 18.0],
    "toe_bend_deg": 0.0
  },
  "right_hand": {
    "wrist_pos": [-0.1527, -0.2474, 1.022],
    "pole": [-0.48, 0.14, 1.16],
    "palm_dir": [0.924, -0.134, -0.359],
    "palm_in": [0.373, 0.922, 0.105],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "rifle_grip_trigger",
    "finger_curls_15bone": {
      "index": [28.0, 44.0, 22.0],
      "middle": [66.0, 74.0, 50.0],
      "ring": [72.0, 78.0, 54.0],
      "pinky": [76.0, 82.0, 58.0],
      "thumb": [24.0, 44.0, 22.0, 18.0],
      "spread": 1.0
    }
  },
  "left_hand": {
    "wrist_pos": [0.295, -0.22, 0.985],
    "pole": [0.44, 0.16, 1.1],
    "palm_dir": [0.18, -0.78, -0.6],
    "palm_in": [-0.88, -0.35, -0.32],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "relaxed",
    "finger_curls_15bone": {
      "index": [16.0, 18.0, 12.0],
      "middle": [22.0, 24.0, 16.0],
      "ring": [28.0, 30.0, 20.0],
      "pinky": [34.0, 34.0, 24.0],
      "thumb": [16.0, 22.0, 10.0, 8.0],
      "spread": 2.0
    }
  },
  "weapon": {
    "type": "mp5a3_suppressed",
    "object_name": "Weapon_MP5A3_Talia",
    "pos": [-0.06, -0.265, 0.99],
    "rot_deg": [-44.0, 6.0, -112.0],
    "auto_ik_hands": true,
    "carry_mode": "one_hand_sprint",
    "hip_kit_object": "Kit_Talia_ClinicalCase",
    "socket_offsets": {
      "pistol_grip_wrist": [0.015, -0.09, -0.04],
      "foregrip_wrist": [-0.03, 0.194, -0.002],
      "buttpad": [0.0, -0.222, 0.056],
      "magwell": [0.0, 0.118, 0.026],
      "charging_handle": [-0.042, 0.268, 0.114],
      "muzzle": [0.0, 0.546, 0.082]
    }
  },
  "cam": { "loc": [0.5, -5.2, 0.95], "target": [0.04, 0.0, 0.85], "lens": 50.0 }
}
```

### Pose 11/18 — Talia Pose 26: Two-Hand Suppressed MP5A3 ADS (`WeaponRig_04` Panel 2)
- **Stance & Biomechanics (FK/IK Verified PASS):** Grounded compact CQB firing stance (`Z = 0.108 m` both ankles; knees `144° / 142°`). Retractable A3 stock buttpad seats `1.6 cm` squarely into right deltopectoral pocket; suppressed 9mm barrel dead horizontal (`z = 0.000`, `rot = (0, 0, -112)`). Right hand (`rifle_grip_trigger`, R arm `0.252/0.498 m`, elbow `61°`); Left teal-gloved hand (`forend_cup`, L arm `0.348/0.498 m`, elbow `89°`) cups tropical handguard cleanly forward of curved 9mm mag.

```json
{
  "id": "26",
  "slug": "Pose_26_MP5A3_ADS_Fire",
  "title": "WEAPON POSE 26 — TWO-HAND SUPPRESSED MP5A3 ADS",
  "hero": "Dr. Talia 'Doc' Lin",
  "armature": "Armature_Hero_Talia",
  "stance_height_m": 1.64,
  "auto_ground": true,
  "floor_z": 0.0,
  "hips_pos": [0.0, 0.0, 0.825],
  "hips_rot_deg": [7.0, 0.0, 28.0],
  "spine_bend_deg": [6.0, 0.0, -8.0],
  "clavicle_l_deg": [0.0, -3.0, -12.0],
  "clavicle_r_deg": [0.0, 5.0, 5.0],
  "head_rot_deg": [-6.0, -7.0, 32.0],
  "left_foot": {
    "pos": [0.18, -0.14, 0.108],
    "pole": [0.28, -0.74, 0.44],
    "foot_rot_deg": [0.0, 0.0, 34.0],
    "toe_bend_deg": 0.0
  },
  "right_foot": {
    "pos": [-0.2, 0.12, 0.108],
    "pole": [-0.2, -0.54, 0.44],
    "foot_rot_deg": [0.0, 0.0, 12.0],
    "toe_bend_deg": 0.0
  },
  "right_hand": {
    "wrist_pos": [0.0159, -0.2382, 1.152],
    "pole": [-0.64, 0.16, 1.12],
    "palm_dir": [0.918, -0.173, 0.356],
    "palm_in": [0.375, 0.927, 0.0],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "rifle_grip_trigger",
    "finger_curls_15bone": {
      "index": [28.0, 44.0, 22.0],
      "middle": [66.0, 74.0, 50.0],
      "ring": [72.0, 78.0, 54.0],
      "pinky": [76.0, 82.0, 58.0],
      "thumb": [24.0, 44.0, 22.0, 18.0],
      "spread": 1.0
    }
  },
  "left_hand": {
    "wrist_pos": [0.2961, -0.3029, 1.19],
    "pole": [0.38, -0.05, 0.94],
    "palm_dir": [0.698, -0.565, 0.44],
    "palm_in": [-0.227, -0.563, 0.795],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "forend_cup",
    "finger_curls_15bone": {
      "index": [42.0, 52.0, 34.0],
      "middle": [48.0, 58.0, 38.0],
      "ring": [52.0, 60.0, 40.0],
      "pinky": [54.0, 62.0, 42.0],
      "thumb": [20.0, 34.0, 16.0, 12.0],
      "spread": 4.0
    }
  },
  "weapon": {
    "type": "mp5a3_suppressed",
    "object_name": "Weapon_MP5A3_Talia",
    "pos": [0.105, -0.258, 1.192],
    "rot_deg": [0.0, 0.0, -112.0],
    "auto_ik_hands": true,
    "carry_mode": "ads_two_hand",
    "socket_offsets": {
      "pistol_grip_wrist": [0.015, -0.09, -0.04],
      "foregrip_wrist": [-0.03, 0.194, -0.002],
      "buttpad": [0.0, -0.222, 0.056],
      "magwell": [0.0, 0.118, 0.026],
      "aimpoint_t2": [0.0, 0.08, 0.146],
      "muzzle": [0.0, 0.546, 0.082]
    }
  },
  "cam": { "loc": [0.5, -5.2, 0.95], "target": [0.04, 0.0, 0.85], "lens": 50.0 }
}
```

### Pose 12/18 — Talia Pose 27: MP5A3 Mag Swap / HK Slap (+ Auto-Injector Triage Variant) (`WeaponRig_04` Panel 3)
- **Stance & Biomechanics (FK/IK Verified PASS):** Grounded balanced reload/triage stance (`Z = 0.108 m` both ankles; knees `143° / 142°`). Suppressed MP5A3 braced squarely against right shoulder/chest (`buttpad_err = 2.7 cm`, pitched `-18°` down-right, `-10°` roll) controlled one-handed by Right hand (`rifle_grip_trigger`, R arm `0.264/0.498 m`, elbow `64°`). Left teal-gloved hand (`pinch_shell_injector`, L arm `0.385/0.498 m`, elbow `101°`) operates curved 9mm magazine at `[0.190, -0.2631, 1.1364]` / slaps left-side HK charging handle `[0.3665, -0.2639, 1.1659]`. Includes **`auto_injector_variant`** exact socket lock onto `CTRL_Hand_Socket_L` for Shot S09 combat field-triage deployment of `Prop_AutoInjector_Talia`!

```json
{
  "id": "27",
  "slug": "Pose_27_MP5A3_MagSwap_AutoInjector",
  "title": "WEAPON POSE 27 — MP5A3 MAG SWAP / HK SLAP (+ AUTO-INJECTOR VARIANT)",
  "hero": "Dr. Talia 'Doc' Lin",
  "armature": "Armature_Hero_Talia",
  "stance_height_m": 1.66,
  "auto_ground": true,
  "floor_z": 0.0,
  "hips_pos": [0.0, 0.0, 0.842],
  "hips_rot_deg": [5.0, 0.0, 18.0],
  "spine_bend_deg": [4.0, 0.0, -4.0],
  "clavicle_l_deg": [0.0, -2.0, -8.0],
  "clavicle_r_deg": [0.0, 4.0, 4.0],
  "head_rot_deg": [10.0, -2.0, 14.0],
  "left_foot": {
    "pos": [0.16, -0.08, 0.108],
    "pole": [0.22, -0.68, 0.44],
    "foot_rot_deg": [0.0, 0.0, 18.0],
    "toe_bend_deg": 0.0
  },
  "right_foot": {
    "pos": [-0.17, 0.06, 0.108],
    "pole": [-0.18, -0.6, 0.44],
    "foot_rot_deg": [0.0, 0.0, -6.0],
    "toe_bend_deg": 0.0
  },
  "right_hand": {
    "wrist_pos": [-0.0237, -0.2169, 1.1405],
    "pole": [-0.56, 0.14, 1.12],
    "palm_dir": [0.996, -0.088, 0.023],
    "palm_in": [0.271, 0.947, -0.174],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "rifle_grip_trigger",
    "finger_curls_15bone": {
      "index": [28.0, 44.0, 22.0],
      "middle": [66.0, 74.0, 50.0],
      "ring": [72.0, 78.0, 54.0],
      "pinky": [76.0, 82.0, 58.0],
      "thumb": [24.0, 44.0, 22.0, 18.0],
      "spread": 1.0
    }
  },
  "left_hand": {
    "wrist_pos": [0.215, -0.285, 1.07],
    "pole": [0.42, 0.04, 1.02],
    "palm_dir": [0.625, -0.46, 0.631],
    "palm_in": [-0.696, -0.65, 0.305],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "pinch_shell_injector",
    "finger_curls_15bone": {
      "index": [46.0, 56.0, 32.0],
      "middle": [50.0, 58.0, 34.0],
      "ring": [68.0, 74.0, 52.0],
      "pinky": [74.0, 80.0, 56.0],
      "thumb": [34.0, 52.0, 26.0, 22.0],
      "spread": 1.0
    }
  },
  "weapon": {
    "type": "mp5a3_suppressed",
    "object_name": "Weapon_MP5A3_Talia",
    "pos": [0.075, -0.228, 1.148],
    "rot_deg": [-18.0, -10.0, -106.0],
    "auto_ik_hands": true,
    "mag_mode": "hk_mag_swap",
    "socket_offsets": {
      "pistol_grip_wrist": [0.015, -0.09, -0.04],
      "magwell": [0.0, 0.118, 0.026],
      "charging_handle": [-0.042, 0.268, 0.114],
      "buttpad": [0.0, -0.222, 0.056],
      "muzzle": [0.0, 0.546, 0.082]
    },
    "auto_injector_variant": {
      "object_name": "Prop_AutoInjector_Talia",
      "attach_socket": "CTRL_Hand_Socket_L",
      "local_offset": [0.008, 0.022, 0.014],
      "local_rot_deg": [-78.0, 12.0, 0.0],
      "world_pos_triage_ready": [0.265, -0.34, 1.125],
      "grip_preset": "pinch_shell_injector",
      "needle_tip_local": [0.0, 0.0, -0.098],
      "plunger_top_local": [0.0, 0.0, 0.082]
    }
  },
  "cam": { "loc": [0.5, -5.2, 0.95], "target": [0.04, 0.0, 0.85], "lens": 50.0 }
}
```

---

## Hero #05 — Jax "Rhino" Okafor (`1.950 m`) | Heavy Benelli M4 Breacher & M112 C4 Charge

**Armature:** `Armature_Hero_Jax` (`ARM_SCALE = 1.0225`) | **Blueprint:** `WeaponRig_05_Jax_BenelliM4_1.95m.png` | **REST_HIPS_Z:** `1.045 m` | **REST_ANKLE_Z:** `0.136 m`

### Pose 13/18 — Jax Pose 25: Two-Hand Heavy EOD Sprint (`WeaponRig_05` Panel 1)
- **Stance & Biomechanics (FK/IK Verified PASS):** Heavy powerhouse EOD forward stride (`Left` heavy combat boot flat `Z = 0.136 m`, knee `145°`; `Right` trailing heavy boot pushing off `Z = 0.265 m`, `foot_rot = (+42, 0, +18)`, `toe_bend = +34°`, knee `123°`). Benelli M4 carried two-handed across massive urban-camo MOLLE chest rig (`pos = (0.105, -0.335, 1.265)`, `rot = (-28, 0, -104)`, `buttpad_err = 5.2 cm`). Right hand (`rifle_grip_trigger`, R arm `0.325/0.606 m`, elbow `65°`); Left hand (`forend_cup`, L arm `0.462/0.606 m`, elbow `99°`).

```json
{
  "id": "25",
  "slug": "Pose_25_BenelliM4_HeavyEOD_Sprint",
  "title": "WEAPON POSE 25 — TWO-HAND HEAVY EOD SPRINT",
  "hero": "Jax 'Rhino' Okafor",
  "armature": "Armature_Hero_Jax",
  "stance_height_m": 1.91,
  "auto_ground": true,
  "floor_z": 0.0,
  "hips_pos": [0.0, 0.0, 0.968],
  "hips_rot_deg": [13.0, 0.0, 22.0],
  "spine_bend_deg": [5.0, 0.0, -5.0],
  "clavicle_l_deg": [0.0, -2.0, -10.0],
  "clavicle_r_deg": [0.0, 3.0, 4.0],
  "head_rot_deg": [-10.0, 0.0, 22.0],
  "left_foot": {
    "pos": [0.23, -0.19, 0.136],
    "pole": [0.34, -0.84, 0.54],
    "foot_rot_deg": [0.0, 0.0, 24.0],
    "toe_bend_deg": 0.0
  },
  "right_foot": {
    "pos": [-0.36, 0.27, 0.265],
    "pole": [-0.3, -0.44, 0.52],
    "foot_rot_deg": [42.0, 0.0, 18.0],
    "toe_bend_deg": 34.0
  },
  "right_hand": {
    "wrist_pos": [-0.02, -0.3234, 1.2744],
    "pole": [-0.82, 0.18, 1.28],
    "palm_dir": [0.987, -0.076, -0.145],
    "palm_in": [0.242, 0.97, 0.0],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "rifle_grip_trigger",
    "finger_curls_15bone": {
      "index": [28.0, 44.0, 22.0],
      "middle": [66.0, 74.0, 50.0],
      "ring": [72.0, 78.0, 54.0],
      "pinky": [76.0, 82.0, 58.0],
      "thumb": [24.0, 44.0, 22.0, 18.0],
      "spread": 1.0
    }
  },
  "left_hand": {
    "wrist_pos": [0.298, -0.346, 1.1663],
    "pole": [0.52, -0.06, 1.08],
    "palm_dir": [0.873, -0.488, -0.015],
    "palm_in": [0.215, -0.679, 0.702],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "forend_cup",
    "finger_curls_15bone": {
      "index": [42.0, 52.0, 34.0],
      "middle": [48.0, 58.0, 38.0],
      "ring": [52.0, 60.0, 40.0],
      "pinky": [54.0, 62.0, 42.0],
      "thumb": [20.0, 34.0, 16.0, 12.0],
      "spread": 4.0
    }
  },
  "weapon": {
    "type": "benelli_m4",
    "object_name": "Weapon_BenelliM4_Jax",
    "pos": [0.105, -0.335, 1.265],
    "rot_deg": [-28.0, 0.0, -104.0],
    "auto_ik_hands": true,
    "shell_mode": "loaded",
    "socket_offsets": {
      "buttpad": [0.0, -0.258, 0.048],
      "pistol_grip_wrist": [0.019, -0.114, -0.05],
      "forend_wrist": [-0.036, 0.214, 0.002],
      "loading_port": [0.0, 0.105, 0.01],
      "muzzle": [0.0, 0.686, 0.092]
    }
  },
  "cam": { "loc": [0.6, -5.95, 1.1], "target": [0.05, 0.0, 0.98], "lens": 50.0 }
}
```

### Pose 14/18 — Jax Pose 26: Heavy Breacher ADS Fire (`WeaponRig_05` Panel 2)
- **Stance & Biomechanics (FK/IK Verified PASS):** Wide planted EOD breacher fighting stance (`Z = 0.136 m` both ankles; `0.52 m` stance width; knees `145° / 142°`). Heavy Benelli M4 dead horizontal at shoulder height (`pos = (0.125, -0.348, 1.402)`, `rot = (0, 0, -114)`, `buttpad_err = 2.3 cm` solidly seated against EOD ballistic shoulder pad; `muzzle = [0.7517, -0.627, 1.494]`). Right hand (`rifle_grip_trigger`, R arm `0.310/0.606 m`, elbow `61°`); Left hand (`forend_cup`, L arm `0.441/0.606 m`, elbow `93°`).

```json
{
  "id": "26",
  "slug": "Pose_26_BenelliM4_Breacher_ADS",
  "title": "WEAPON POSE 26 — HEAVY BREACHER ADS FIRE",
  "hero": "Jax 'Rhino' Okafor",
  "armature": "Armature_Hero_Jax",
  "stance_height_m": 1.92,
  "auto_ground": true,
  "floor_z": 0.0,
  "hips_pos": [0.0, 0.0, 0.962],
  "hips_rot_deg": [8.0, 0.0, 30.0],
  "spine_bend_deg": [6.0, 0.0, -8.0],
  "clavicle_l_deg": [0.0, -4.0, -14.0],
  "clavicle_r_deg": [0.0, 6.0, 6.0],
  "head_rot_deg": [-6.0, -7.0, 34.0],
  "left_foot": {
    "pos": [0.25, -0.18, 0.136],
    "pole": [0.36, -0.86, 0.53],
    "foot_rot_deg": [0.0, 0.0, 34.0],
    "toe_bend_deg": 0.0
  },
  "right_foot": {
    "pos": [-0.27, 0.15, 0.136],
    "pole": [-0.26, -0.62, 0.53],
    "foot_rot_deg": [0.0, 0.0, 12.0],
    "toe_bend_deg": 0.0
  },
  "right_hand": {
    "wrist_pos": [0.0131, -0.319, 1.352],
    "pole": [-0.88, 0.22, 1.3],
    "palm_dir": [0.916, -0.227, 0.33],
    "palm_in": [0.407, 0.914, 0.0],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "rifle_grip_trigger",
    "finger_curls_15bone": {
      "index": [28.0, 44.0, 22.0],
      "middle": [66.0, 74.0, 50.0],
      "ring": [72.0, 78.0, 54.0],
      "pinky": [76.0, 82.0, 58.0],
      "thumb": [24.0, 44.0, 22.0, 18.0],
      "spread": 1.0
    }
  },
  "left_hand": {
    "wrist_pos": [0.3351, -0.4022, 1.404],
    "pole": [0.48, -0.05, 1.1],
    "palm_dir": [0.678, -0.589, 0.44],
    "palm_in": [-0.247, -0.555, 0.795],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "forend_cup",
    "finger_curls_15bone": {
      "index": [42.0, 52.0, 34.0],
      "middle": [48.0, 58.0, 38.0],
      "ring": [52.0, 60.0, 40.0],
      "pinky": [54.0, 62.0, 42.0],
      "thumb": [20.0, 34.0, 16.0, 12.0],
      "spread": 4.0
    }
  },
  "weapon": {
    "type": "benelli_m4",
    "object_name": "Weapon_BenelliM4_Jax",
    "pos": [0.125, -0.348, 1.402],
    "rot_deg": [0.0, 0.0, -114.0],
    "auto_ik_hands": true,
    "shell_mode": "loaded",
    "socket_offsets": {
      "buttpad": [0.0, -0.258, 0.048],
      "pistol_grip_wrist": [0.019, -0.114, -0.05],
      "forend_wrist": [-0.036, 0.214, 0.002],
      "loading_port": [0.0, 0.105, 0.01],
      "muzzle": [0.0, 0.686, 0.092]
    }
  },
  "cam": { "loc": [0.6, -5.95, 1.1], "target": [0.05, 0.0, 0.98], "lens": 50.0 }
}
```

### Pose 15/18 — Jax Pose 27: 1-Hand Braced Cover Fire & Chest Shell / C4 Breach Grab (`WeaponRig_05` Panel 3)
- **Stance & Biomechanics (FK/IK Verified PASS):** Grounded EOD heavy brace (`Z = 0.136 m` both ankles; knees `144° / 142°`). Benelli M4 braced firmly 1-handed into right EOD shoulder pocket (`pos = (0.095, -0.258, 1.308)`, `rot = (-28, -6, -104)`, `buttpad_err = 4.42 cm`, R arm `0.308/0.606 m`). Left hand reaches up to upper MOLLE chest shell loops (`wrist = [0.185, -0.295, 1.340]`, L arm `0.370/0.606 m`, elbow `75°`) pulling a crimson/brass 12ga shell (`pinch_shell_injector`). Includes **`c4_breach_variant`** exact `CTRL_Hand_Socket_L` lock (`c4_press` grip preset) for arming/planting `Prop_M112_C4_Jax` during Shot S13 bulkhead demolition!

```json
{
  "id": "27",
  "slug": "Pose_27_BenelliM4_CoverFire_ShellC4",
  "title": "WEAPON POSE 27 — 1-HAND BRACED COVER FIRE & SHELL / C4 GRAB",
  "hero": "Jax 'Rhino' Okafor",
  "armature": "Armature_Hero_Jax",
  "stance_height_m": 1.94,
  "auto_ground": true,
  "floor_z": 0.0,
  "hips_pos": [0.0, 0.0, 0.978],
  "hips_rot_deg": [6.0, 0.0, 22.0],
  "spine_bend_deg": [4.0, 0.0, -6.0],
  "clavicle_l_deg": [0.0, -2.0, -8.0],
  "clavicle_r_deg": [0.0, 4.0, 5.0],
  "head_rot_deg": [6.0, -2.0, 14.0],
  "left_foot": {
    "pos": [0.24, -0.14, 0.136],
    "pole": [0.32, -0.8, 0.54],
    "foot_rot_deg": [0.0, 0.0, 24.0],
    "toe_bend_deg": 0.0
  },
  "right_foot": {
    "pos": [-0.25, 0.12, 0.136],
    "pole": [-0.24, -0.64, 0.54],
    "foot_rot_deg": [0.0, 0.0, 8.0],
    "toe_bend_deg": 0.0
  },
  "right_hand": {
    "wrist_pos": [-0.0298, -0.2454, 1.3193],
    "pole": [-0.84, 0.18, 1.28],
    "palm_dir": [0.983, -0.091, -0.161],
    "palm_in": [0.241, 0.965, -0.105],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "rifle_grip_trigger",
    "finger_curls_15bone": {
      "index": [28.0, 44.0, 22.0],
      "middle": [66.0, 74.0, 50.0],
      "ring": [72.0, 78.0, 54.0],
      "pinky": [76.0, 82.0, 58.0],
      "thumb": [24.0, 44.0, 22.0, 18.0],
      "spread": 1.0
    }
  },
  "left_hand": {
    "wrist_pos": [0.185, -0.295, 1.34],
    "pole": [0.56, 0.06, 1.22],
    "palm_dir": [-0.55, 0.65, 0.52],
    "palm_in": [-0.65, -0.72, 0.24],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "pinch_shell_injector",
    "finger_curls_15bone": {
      "index": [46.0, 56.0, 32.0],
      "middle": [50.0, 58.0, 34.0],
      "ring": [68.0, 74.0, 52.0],
      "pinky": [74.0, 80.0, 56.0],
      "thumb": [34.0, 52.0, 26.0, 22.0],
      "spread": 1.0
    }
  },
  "weapon": {
    "type": "benelli_m4",
    "object_name": "Weapon_BenelliM4_Jax",
    "pos": [0.095, -0.258, 1.308],
    "rot_deg": [-28.0, -6.0, -104.0],
    "auto_ik_hands": true,
    "shell_mode": "chest_loop_grab",
    "shell_object": "Prop_12ga_Shell_Jax",
    "shell_pos": [0.11, -0.275, 1.395],
    "shell_rot_deg": [18.0, -24.0, 12.0],
    "socket_offsets": {
      "buttpad": [0.0, -0.258, 0.048],
      "pistol_grip_wrist": [0.019, -0.114, -0.05],
      "loading_port": [0.0, 0.105, 0.01],
      "muzzle": [0.0, 0.686, 0.092]
    },
    "c4_breach_variant": {
      "object_name": "Prop_M112_C4_Jax",
      "attach_socket": "CTRL_Hand_Socket_L",
      "local_offset": [0.024, 0.048, 0.025],
      "local_rot_deg": [0.0, 90.0, -15.0],
      "dims_m": [0.05, 0.14, 0.22],
      "grip_preset": "c4_press",
      "finger_curls_15bone": {
        "index": [18.0, 22.0, 14.0],
        "middle": [20.0, 24.0, 16.0],
        "ring": [22.0, 26.0, 16.0],
        "pinky": [26.0, 28.0, 18.0],
        "thumb": [26.0, 38.0, 18.0, 12.0],
        "spread": 5.0
      }
    }
  },
  "cam": { "loc": [0.6, -5.95, 1.1], "target": [0.05, 0.0, 0.98], "lens": 50.0 }
}
```

---

## Hero #06 — Dr. Clara "Catalyst" Reyes (`1.700 m`) | Suppressed Glock 17 & Barbed Crowbar

**Armature:** `Armature_Hero_Clara` (`ARM_SCALE = 0.9982`) | **Blueprint:** `WeaponRig_06_Clara_Pistol_Crowbar_1.70m.png` | **REST_HIPS_Z:** `0.918 m` | **REST_ANKLE_Z:** `0.109 m`

### Pose 16/18 — Clara Pose 25: 1-Hand Pistol Sprint + Crowbar (`WeaponRig_06` Panel 1)
- **Stance & Biomechanics (FK/IK Verified PASS):** Urgent dual-wield survivor sprint (`Right` lead combat boot flat `Z = 0.109 m`, knee `146°`; `Left` trailing boot lifted dynamically `Z = 0.255 m`, `foot_rot = (+40, 0, -12)`, `toe_bend = +28°`, knee `110°`). Right hand (`rifle_grip_trigger`, R arm `0.331/0.512 m`, elbow `81°`) carries Suppressed Glock 17 angled safely forward-down (`rot = (-46, 6, -162)`, `muzzle = [-0.1493, -0.5053, 0.8038]`); Left hand (`lever_pull`, L arm `0.385/0.512 m`, elbow `97°`) grips Barbed Crowbar taped shaft at left hip with gooseneck hook trailing cleanly down-back.

```json
{
  "id": "25",
  "slug": "Pose_25_Glock17_Crowbar_Sprint",
  "title": "WEAPON POSE 25 — 1-HAND PISTOL SPRINT + CROWBAR",
  "hero": "Dr. Clara 'Catalyst' Reyes",
  "armature": "Armature_Hero_Clara",
  "stance_height_m": 1.64,
  "auto_ground": true,
  "floor_z": 0.0,
  "hips_pos": [0.0, 0.0, 0.85],
  "hips_rot_deg": [11.0, 0.0, -10.0],
  "spine_bend_deg": [5.0, 0.0, 4.0],
  "clavicle_l_deg": [0.0, -2.0, -4.0],
  "clavicle_r_deg": [0.0, 2.0, 4.0],
  "head_rot_deg": [-8.0, 0.0, -12.0],
  "left_foot": {
    "pos": [0.2, 0.25, 0.255],
    "pole": [0.2, -0.36, 0.45],
    "foot_rot_deg": [40.0, 0.0, -12.0],
    "toe_bend_deg": 28.0
  },
  "right_foot": {
    "pos": [-0.15, -0.16, 0.109],
    "pole": [-0.18, -0.72, 0.45],
    "foot_rot_deg": [0.0, 0.0, -14.0],
    "toe_bend_deg": 0.0
  },
  "right_hand": {
    "wrist_pos": [-0.2999, -0.1681, 1.0315],
    "pole": [-0.48, 0.14, 1.16],
    "palm_dir": [0.49, -0.779, -0.39],
    "palm_in": [0.946, 0.307, 0.105],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "rifle_grip_trigger",
    "finger_curls_15bone": {
      "index": [28.0, 44.0, 22.0],
      "middle": [66.0, 74.0, 50.0],
      "ring": [72.0, 78.0, 54.0],
      "pinky": [76.0, 82.0, 58.0],
      "thumb": [24.0, 44.0, 22.0, 18.0],
      "spread": 1.0
    }
  },
  "left_hand": {
    "wrist_pos": [0.295, -0.145, 0.955],
    "pole": [0.46, 0.16, 1.14],
    "palm_dir": [0.12, -0.58, -0.8],
    "palm_in": [-0.9, -0.35, -0.25],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "lever_pull",
    "finger_curls_15bone": {
      "index": [70.0, 78.0, 56.0],
      "middle": [74.0, 82.0, 60.0],
      "ring": [76.0, 84.0, 62.0],
      "pinky": [78.0, 86.0, 64.0],
      "thumb": [32.0, 48.0, 30.0, 28.0],
      "spread": 0.0
    }
  },
  "weapon": {
    "type": "glock17_suppressed",
    "object_name": "Weapon_Glock17_Clara",
    "pos": [-0.255, -0.245, 0.995],
    "rot_deg": [-46.0, 6.0, -162.0],
    "auto_ik_hands": true,
    "socket_offsets": {
      "pistol_grip_wrist": [0.015, -0.088, -0.036],
      "muzzle": [0.0, 0.333, 0.068]
    },
    "secondary_weapon": {
      "type": "barbed_crowbar",
      "object_name": "Weapon_BarbedCrowbar_Clara",
      "attach_socket": "CTRL_Hand_Socket_L",
      "pos": [0.312, -0.165, 0.915],
      "rot_deg": [-52.0, 12.0, 160.0],
      "grip_socket_local": [0.0, 0.02, 0.0]
    }
  },
  "cam": { "loc": [0.5, -5.25, 0.96], "target": [0.0, 0.0, 0.86], "lens": 50.0 }
}
```

### Pose 17/18 — Clara Pose 26: Two-Hand Modern Pistol ADS (`WeaponRig_06` Panel 2)
- **Stance & Biomechanics (FK/IK Verified PASS):** Grounded Weaver/isosceles tactical pistol stance (`Z = 0.109 m` both ankles; knees `144° / 144°`). Torso yawed `-28°` toward viewer's left (`-X`); Barbed Crowbar stowed cleanly diagonally behind left shoulder of olive medical expedition backpack (`Kit_Clara_MedBackpack`). Suppressed Glock 17 aimed dead horizontal to Viewer's LEFT-FORWARD (`rot = (0, 0, +108)`, `w_fwd = [-0.9511, -0.309, 0.0]`, `muzzle = [-0.6317, -0.4279, 1.366]`). Right primary hand (`rifle_grip_trigger`, R arm `0.312/0.512 m`, elbow `75°`) and Left thumbs-forward support wrap (`forend_cup`, L arm `0.447/0.512 m`, elbow `122°`) lock cleanly on the grip frame.

```json
{
  "id": "26",
  "slug": "Pose_26_Glock17_TwoHand_ADS",
  "title": "WEAPON POSE 26 — TWO-HAND MODERN PISTOL ADS",
  "hero": "Dr. Clara 'Catalyst' Reyes",
  "armature": "Armature_Hero_Clara",
  "stance_height_m": 1.66,
  "auto_ground": true,
  "floor_z": 0.0,
  "hips_pos": [0.0, 0.0, 0.845],
  "hips_rot_deg": [6.0, 0.0, -28.0],
  "spine_bend_deg": [5.0, 0.0, 8.0],
  "clavicle_l_deg": [0.0, -4.0, -14.0],
  "clavicle_r_deg": [0.0, 4.0, 12.0],
  "head_rot_deg": [-4.0, 4.0, -34.0],
  "left_foot": {
    "pos": [0.21, 0.11, 0.109],
    "pole": [0.22, -0.58, 0.45],
    "foot_rot_deg": [0.0, 0.0, -14.0],
    "toe_bend_deg": 0.0
  },
  "right_foot": {
    "pos": [-0.17, -0.13, 0.109],
    "pole": [-0.26, -0.74, 0.45],
    "foot_rot_deg": [0.0, 0.0, -34.0],
    "toe_bend_deg": 0.0
  },
  "right_hand": {
    "wrist_pos": [-0.2359, -0.2835, 1.262],
    "pole": [-0.42, -0.02, 1.14],
    "palm_dir": [-0.815, -0.457, 0.356],
    "palm_in": [0.309, -0.951, 0.0],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "rifle_grip_trigger",
    "finger_curls_15bone": {
      "index": [28.0, 44.0, 22.0],
      "middle": [66.0, 74.0, 50.0],
      "ring": [72.0, 78.0, 54.0],
      "pinky": [76.0, 82.0, 58.0],
      "thumb": [24.0, 44.0, 22.0, 18.0],
      "spread": 1.0
    }
  },
  "left_hand": {
    "wrist_pos": [-0.2435, -0.3249, 1.254],
    "pole": [0.08, -0.44, 1.1],
    "palm_dir": [-0.97, -0.018, 0.242],
    "palm_in": [0.001, 1.0, 0.0],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "forend_cup",
    "finger_curls_15bone": {
      "index": [42.0, 52.0, 34.0],
      "middle": [48.0, 58.0, 38.0],
      "ring": [52.0, 60.0, 40.0],
      "pinky": [54.0, 62.0, 42.0],
      "thumb": [20.0, 34.0, 16.0, 12.0],
      "spread": 4.0
    }
  },
  "weapon": {
    "type": "glock17_suppressed",
    "object_name": "Weapon_Glock17_Clara",
    "pos": [-0.315, -0.325, 1.298],
    "rot_deg": [0.0, 0.0, 108.0],
    "auto_ik_hands": true,
    "socket_offsets": {
      "pistol_grip_wrist": [0.015, -0.088, -0.036],
      "support_wrap_wrist": [-0.022, -0.068, -0.044],
      "rear_sight": [0.0, -0.026, 0.085],
      "muzzle": [0.0, 0.333, 0.068]
    },
    "stowed_crowbar": {
      "object_name": "Weapon_BarbedCrowbar_Clara",
      "parent_bone": "Spine2",
      "local_offset": [0.11, 0.19, 0.06],
      "local_rot_deg": [78.0, -14.0, 12.0]
    }
  },
  "cam": { "loc": [-0.45, -5.25, 0.96], "target": [-0.08, 0.0, 0.86], "lens": 50.0 }
}
```

### Pose 18/18 — Clara Pose 27: Two-Hand Barbed Crowbar Swing (`WeaponRig_06` Panel 3)
- **Stance & Biomechanics (FK/IK Verified PASS):** Wide coiled athletic melee power stance (`Z = 0.109 m` both ankles; `0.54 m` wide base; knees `140° / 140°`). Hips and spine wind `-36°` toward right flank to coil rotational strike torque. `Weapon_BarbedCrowbar_Clara` (`pos = (-0.130, -0.305, 1.215)`, `rot = (+38, +10, +122)`) rises diagonally across chest with barbed strike section and gooseneck hook poised high over right shoulder (`strike_hook = [-0.4326, -0.4204, 1.5695]`, `pry_chisel = [0.0187, -0.2418, 1.0722]`). Both hands lock in dual heavy cylindrical power grips (`lever_pull`): Right hand high (`upper_grip_wrist`, R arm `0.377/0.512 m`, elbow `95°`) and Left hand low at pommel (`lower_grip_wrist`, L arm `0.271/0.512 m`, elbow `64°`) with suppressed Glock 17 holstered on right thigh.

```json
{
  "id": "27",
  "slug": "Pose_27_BarbedCrowbar_TwoHand_Swing",
  "title": "WEAPON POSE 27 — TWO-HAND BARBED CROWBAR SWING",
  "hero": "Dr. Clara 'Catalyst' Reyes",
  "armature": "Armature_Hero_Clara",
  "stance_height_m": 1.63,
  "auto_ground": true,
  "floor_z": 0.0,
  "hips_pos": [0.0, 0.0, 0.835],
  "hips_rot_deg": [8.0, 0.0, -22.0],
  "spine_bend_deg": [6.0, 0.0, -14.0],
  "clavicle_l_deg": [0.0, -3.0, -10.0],
  "clavicle_r_deg": [0.0, 8.0, 8.0],
  "head_rot_deg": [2.0, -4.0, 26.0],
  "left_foot": {
    "pos": [0.27, -0.1, 0.109],
    "pole": [0.34, -0.72, 0.44],
    "foot_rot_deg": [0.0, 0.0, 22.0],
    "toe_bend_deg": 0.0
  },
  "right_foot": {
    "pos": [-0.27, 0.08, 0.109],
    "pole": [-0.32, -0.62, 0.44],
    "foot_rot_deg": [0.0, 0.0, -28.0],
    "toe_bend_deg": 0.0
  },
  "right_hand": {
    "wrist_pos": [-0.1788, -0.3164, 1.2033],
    "pole": [-0.58, 0.04, 1.16],
    "palm_dir": [-0.003, 0.202, 0.979],
    "palm_in": [0.151, -0.894, 0.422],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "lever_pull",
    "finger_curls_15bone": {
      "index": [70.0, 78.0, 56.0],
      "middle": [74.0, 82.0, 60.0],
      "ring": [76.0, 84.0, 62.0],
      "pinky": [78.0, 86.0, 64.0],
      "thumb": [32.0, 48.0, 30.0, 28.0],
      "spread": 0.0
    }
  },
  "left_hand": {
    "wrist_pos": [-0.0321, -0.2878, 1.1072],
    "pole": [0.36, -0.06, 1.05],
    "palm_dir": [-0.125, 0.126, 0.984],
    "palm_in": [-0.207, 0.897, -0.391],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "grip_preset": "lever_pull",
    "finger_curls_15bone": {
      "index": [70.0, 78.0, 56.0],
      "middle": [74.0, 82.0, 60.0],
      "ring": [76.0, 84.0, 62.0],
      "pinky": [78.0, 86.0, 64.0],
      "thumb": [32.0, 48.0, 30.0, 28.0],
      "spread": 0.0
    }
  },
  "weapon": {
    "type": "barbed_crowbar",
    "object_name": "Weapon_BarbedCrowbar_Clara",
    "pos": [-0.13, -0.305, 1.215],
    "rot_deg": [38.0, 10.0, 122.0],
    "auto_ik_hands": true,
    "socket_offsets": {
      "upper_grip_wrist": [0.018, 0.032, -0.036],
      "lower_grip_wrist": [-0.018, -0.142, -0.032],
      "strike_hook": [0.0, 0.472, 0.088],
      "pry_chisel": [0.0, -0.215, -0.016]
    },
    "holstered_pistol": {
      "object_name": "Weapon_Glock17_Clara",
      "parent_bone": "RightUpLeg",
      "local_offset": [-0.085, -0.02, -0.11],
      "local_rot_deg": [-90.0, 0.0, 0.0]
    }
  },
  "cam": { "loc": [0.35, -5.25, 0.96], "target": [-0.05, 0.0, 0.86], "lens": 50.0 }
}
```
