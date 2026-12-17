# FALSE POSITIVE — Signature Action Poses 13–18: Armature & Bone Engineering Specification

> **Document ID:** `03_FP_Signature_Poses_13_18`  
> **Scope:** World-Space IK, Control-Bone Transforms, Context Props, 15-Bone Finger Articulation, and Anti-Collision Invariants for Signature Action Poses **13–18**  
> **Calibrated Reference Armature:** `Armature_Hero_Marcus` (Sgt. Marcus "Zero" Cole, `1.850 m` standing crown, 54-bone Mixamo deform skeleton + 12 non-deforming `CTRL_*` rig bones)  
> **Verified Blender Source:** `marcus_poses_13_18.py`, `marcus_ik_engine.py`, `rig_ctrl_v2.py`, `attach_foot_armature.py`, `attach_hand_finger_armature.py`

---

## 0. Global Coordinate System, Armature Constants & Control-Bone Conventions

### 0.1 World-Space Coordinate Frame (Blender 5.3.1, Meters)

| Axis | Direction (Rest Stance) | Anatomical / Viewport Meaning |
| :--- | :--- | :--- |
| **`-Y`** | Forward | Character facing direction (toward studio front camera) |
| **`+Y`** | Backward | Behind character (toward metric ruler backdrop at `Y = +0.95 m`) |
| **`-X`** | Character Right | Marcus's anatomical **Right** / Viewer's **Left** |
| **`+X`** | Character Left | Marcus's anatomical **Left** / Viewer's **Right** |
| **`+Z`** | Up | Vertical height (`Z = 0.000 m` = ground plane; `1.850 m` = standing crown) |

### 0.2 Calibrated `Armature_Hero_Marcus` (1.850 m) Rest Constants

| Constant | Value (m) | Notes |
| :--- | :---: | :--- |
| `REST_HIPS_Z` | `0.998` | Rest `Hips` head height in world space |
| `REST_ANKLE_Z` | `0.127` | Flat combat boot sole flush on `Z = 0.000 m` puts `LeftFoot`/`RightFoot` head at `Z = 0.127 m` |
| `THIGH` (`UpLeg`) / `SHIN` (`Leg`) | `0.432` / `0.405` | Max safe 2-bone leg reach `LEG_MAX_SAFE = 0.815 m` (total `0.837 m`) |
| `UARM` (`Arm`) / `FARM` (`ForeArm`) | `0.287` / `0.288` | Max safe 2-bone arm reach `ARM_MAX_SAFE = 0.540 m` (total `0.575 m`) |
| Spine FK Chain | `0.635` total | `Hips→Spine: 0.105`, `Spine→Spine1: 0.130`, `Spine1→Spine2: 0.145`, `Spine2→Neck: 0.155`, `Neck→Head: 0.100`; `Head→Crown: +0.217 m` |
| Hip / Shoulder Sockets | `(±0.105, 0.000, -0.034)` / `(±0.190, +0.020, +0.115)` | Hip sockets relative to `Hips`; Shoulder sockets relative to `Spine2.head` + clavicle rotation |
| Spine Bend Weight Split | `30%` / `35%` / `35%` | Sequential world-space Euler XYZ delta across `Spine` (`0.30`), `Spine1` (`0.35`), `Spine2` (`0.35`) |

### 0.3 Mandatory Pre-Bend Seeds & `CTRL_*` Constraint Topology (`rig_ctrl_v2.py`)

Before Blender evaluates 2-bone IK constraints, anatomical pre-bend seeds MUST be written in Pose Mode to break Mixamo's colinear 180° T-pose singularity:

| Bone Suffix | Pre-Bend Local Euler XYZ (deg) | IK Constraint Target | Pole Target | `pole_angle` (`rig_ctrl_v2.py`) | `COPY_ROTATION` (WORLD→WORLD, REPLACE) |
| :--- | :---: | :--- | :--- | :---: | :--- |
| `LeftLeg` | `(-22.0, 0.0, 0.0)` | `CTRL_IK_Foot_L` | `CTRL_Pole_Knee_L` | `+90.0°` | `LeftFoot ← CTRL_IK_Foot_L`, `LeftToeBase ← CTRL_Toe_Roll_L` |
| `RightLeg` | `(-22.0, 0.0, 0.0)` | `CTRL_IK_Foot_R` | `CTRL_Pole_Knee_R` | `+90.0°` | `RightFoot ← CTRL_IK_Foot_R`, `RightToeBase ← CTRL_Toe_Roll_R` |
| `LeftForeArm` | `(0.0, 0.0, +38.0)` | `CTRL_IK_Hand_L` | `CTRL_Pole_Elbow_L` | `0.0°` | `LeftHand ← CTRL_IK_Hand_L` |
| `RightForeArm` | `(0.0, 0.0, -38.0)` | `CTRL_IK_Hand_R` | `CTRL_Pole_Elbow_R` | `+180.0°` | `RightHand ← CTRL_IK_Hand_R` |

### 0.4 Permanently Locked Axis & Sign Laws

1. **Foot & Toe Roll (`CTRL_IK_Foot_L/R`, `CTRL_Toe_Roll_L/R`):**
   - `foot_rot_deg = (pitch, roll, yaw)` applied in world XYZ over the rest flat boot: `+pitch` tips toe down / lifts heel up (plantarflexion); `-pitch` lifts toe up (heel plant); `+yaw` rotates toe toward `+X` (viewer right); `-yaw` rotates toe toward `-X` (viewer left).
   - `CTRL_Toe_Roll_L/R` is parented to `CTRL_IK_Foot_L/R` at the ball of the foot (`ToeBase` rest axes) and rotates around its **OWN local `+X` ball-hinge axis** (`+toe_bend_deg` = anatomical toe-up dorsiflexion). Because the hinge is foot-local, setting `toe_bend_deg == foot_pitch_deg` keeps the entire forefoot dead-flat on `Z = 0.000 m` at **any** foot yaw angle without sideways ankle twist.
2. **Hand World Orientation (`CTRL_IK_Hand_L/R`):**
   - Constructed via Gram–Schmidt orthonormal basis `compute_hand_basis(palm_dir, palm_in)`:
     - **`+Y_bone`** = `normalize(palm_dir)` (wrist → middle fingertip direction)
     - **`+Z_bone`** = `normalize(palm_in - (palm_in · Y) Y)` (vector pointing out of the palm / inward finger-curl direction)
     - **`+X_bone`** = `normalize(Y × Z)` (right-handed completion; `-X` points toward thumb on `LeftHand`, `+X` on `RightHand`)
3. **15-Bone Finger Axis & Mirroring Laws (`attach_hand_finger_armature.py`):**
   - `sign = +1.0` for `Left`, `-1.0` for `Right`.
   - `Index` / `Middle` / `Ring` / `Pinky` phalanges `1–3`: local **`+X`** curls inward toward palm (`+Z_hand`); proximal phalanx `1` adds local **`Z` splay** `spread * spread_map[finger] * sign` (`Index: +1.00`, `Middle: +0.25`, `Ring: -0.45`, `Pinky: -1.15`).
   - `Thumb1–3`: local **`+X`** curls palmward; **`Thumb1`** local `Y = +14.0° * sign` and **`Z = -t_oz * sign`** (**`-Z` on Left / `+Z` on Right** drives inward thumb opposition across the palm); **`Thumb2`** `Z = -0.35 * t_p * sign`; **`Thumb3`** `Z = -0.25 * t_d * sign`.
4. **3D Collision Audit Gate (`rig_ctrl_v2.audit_pose_3d`):**
   - Boot floor threshold: `boot_z_min >= floor_z - 0.008 m`
   - Hand floor threshold: `hand_z_min >= floor_z - 0.008 m`
   - Arm-to-Leg 3D capsule clearance (Poses 13–18): `arm_leg_min_m >= 0.088 m` (`8.8 cm`)
   - Limb/Body-to-Prop OBB penetration: `<= 0.012 m` (`1.2 cm`) on `Hips`, `Spine2`, `Head`, `L/R Knee`, `L/R ShinMid`, `L/R Elbow`.

### 0.5 15-Bone Finger Preset Reference (`rig_ctrl_v2.grip_alias` → `HAND_GRIP_PRESETS`)

| Pose Spec `grip` Key | Resolved `HAND_GRIP_PRESETS` Name | Index `(1,2,3)` X° | Middle `(1,2,3)` X° | Ring `(1,2,3)` X° | Pinky `(1,2,3)` X° | Thumb `(cx, oz, p, d)`° | Spread° | Specialized Preset Equivalent |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `"open"` / `"flat_push"` | `open_flat` | `(-4, -2, -2)` | `(-4, -2, -2)` | `(-4, -2, -2)` | `(-4, -2, -2)` | `(4, 12, 0, 0)` | `6.0` | `open_flat` |
| `"fist"` | `fist` | `(82, 88, 68)` | `(86, 92, 72)` | `(88, 94, 74)` | `(90, 96, 76)` | `(36, 46, 34, 42)` | `0.0` | `drag_collar_grab` / `bow_riser` / `lever_pull` |
| `"grip"` | `rifle_grip_trigger` | `(28, 44, 22)` | `(66, 74, 50)` | `(72, 78, 54)` | `(76, 82, 58)` | `(24, 44, 22, 18)` | `1.0` | `rifle_grip_trigger` |
| `"bow_draw"` | `bow_string_draw` | `(24, 74, 58)` | `(26, 76, 60)` | `(28, 76, 60)` | `(64, 78, 56)` | `(22, 36, 18, 14)` | `0.0` | `bow_string_draw` |
| `"pinch"` | `pinch_shell_injector` | `(46, 56, 32)` | `(50, 58, 34)` | `(68, 74, 52)` | `(74, 80, 56)` | `(34, 52, 26, 22)` | `1.0` | `c4_press` (alternative splayed press) |
| `"cup"` | `forend_cup` | `(42, 52, 34)` | `(48, 58, 38)` | `(52, 60, 40)` | `(54, 62, 42)` | `(20, 34, 16, 12)` | `4.0` | `c4_press` (alternative splayed press) |

---

## 1. Pose 13 — Wounded Squadmate Drag & Cover

| Field | Specification |
| :--- | :--- |
| **Pose ID / Slug** | `13` / `Pose_13_Squadmate_Drag_Cover` |
| **Title** | `POSE 13 — WOUNDED SQUADMATE DRAG & COVER` |
| **Reference Image** | `Pose_13_Squadmate_Drag_Cover_BoneRig.png` |
| **Reference Blueprint Height** | `1.52 m` stance (on `1.95 m` base EOD Breacher Jax reference sheet) |
| **Calibrated Stance Height (Marcus 1.85 m)** | `1.48 m` target (`1.468 m` FK predicted crown Z) |
| **Ground / Surface Floor Z** | `0.000 m` (`auto_ground: true`) |
| **Studio Camera** | `loc: [0.70, -4.60, 0.85]`, `target: [0.00, -0.05, 0.72]`, `lens: 50.0 mm` |

**Visual Blueprint Notes (from `Pose_13_Squadmate_Drag_Cover_BoneRig.png`):** Wide braced tactical power-haul crouch facing forward-right (`-Y / -X`). Pelvis drops low (`Z = 0.620 m`) over wide-planted flat combat boots. Rescuer's **Left arm (`+X`, viewer right)** reaches down-outward to claw-grip the wounded squadmate's upper-back plate-carrier drag strap flush below the slumped helmet while the squadmate sits grounded to the rescuer's left (`+X`), completely clear of the rescuer's left leg. Rescuer's **Right arm (`-X`, viewer left)** extends forward-right at chest height in a ready-cover pistol/weapon-grip hold.

### 1.1 Context Prop Specification — `drag_teammate`

> **X-Clearance Shift Note:** `marcus_ik_engine.py` (`_spawn_context_prop`, line 388) enforces a default clearance shift of **`x_shift = +0.18 m`, `y_shift = -0.04 m`** (shared with `leo_ik_engine.py`) to guarantee wide leg/helmet separation across all cast builds. `marcus_poses_13_18.py` (line 44) passes `"x_shift": 0.14, "y_shift": -0.04` to pull the harness `0.00 cm` flush onto Marcus's left palm while maintaining `>= 19.2 cm` thigh/knee clearance. Both exact world placements are tabulated below.

| Prop Sub-Mesh | Primitive & Dimensions (m) | Rotation Euler XYZ (deg) | World XYZ (`x_shift = +0.18 m` Default) | World XYZ (`x_shift = +0.14 m` Marcus Spec) | Material (`Mat_Prop_Dummy`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `Prop_Wounded_Torso` | Box `(0.32, 0.24, 0.46)` | `(0.0, -34.0, 10.0)` | `(0.420, -0.260, 0.460)` | `(0.380, -0.260, 0.460)` | RGB `(0.24, 0.28, 0.34)`, Rough `0.75`, Met `0.05` |
| `Prop_Wounded_Head` | Cylinder `r=0.110, h=0.200` | `(0.0, 0.0, 0.0)` | `(0.300, -0.260, 0.740)` | `(0.260, -0.260, 0.740)` | Same (`Z ∈ [0.640, 0.840]`) |
| `Prop_Wounded_Pelvis` | Box `(0.32, 0.22, 0.22)` | `(0.0, 0.0, 0.0)` | `(0.620, -0.260, 0.200)` | `(0.580, -0.260, 0.200)` | Same (bottom at `Z = 0.090 m`) |
| `Prop_Wounded_LegL` | Cylinder `r=0.080, h=0.560` | `(0.0, 82.0, 5.0)` | `(0.900, -0.180, 0.110)` | `(0.860, -0.180, 0.110)` | Same (dragged along `Z = 0.000 m`) |
| `Prop_Wounded_LegR` | Cylinder `r=0.080, h=0.560` | `(0.0, 84.0, -8.0)` | `(0.920, -0.340, 0.100)` | `(0.880, -0.340, 0.100)` | Same (dragged along `Z = 0.000 m`) |

### 1.2 Full Bone Transform Table — Pose 13

| Bone / Controller | World Location XYZ (m) | Rotation Euler XYZ (deg) | Pole Vector XYZ (m) | Foot/Toe Roll or Hand Vectors (`palm_dir` / `palm_in`) | Solved Joint / Notes |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `Hips` | `(-0.150, -0.100, 0.620)` | `(8.00, -2.00, -12.00)` | — | — | HipL `(-0.045, -0.117, 0.590)`, HipR `(-0.251, -0.074, 0.583)` |
| `Spine` (30%) | `(-0.157, -0.114, 0.724)` | Δ`(-0.90, 0.60, -0.60)` / W`(6.99, -1.60, -12.56)` | — | `spine_bend_deg = (-3.0, 2.0, -2.0)` | Sequential world delta |
| `Spine1` (35%) | `(-0.164, -0.128, 0.853)` | Δ`(-1.05, 0.70, -0.70)` / W`(5.82, -1.14, -13.23)` | — | — | Sequential world delta |
| `Spine2` (35%) | `(-0.170, -0.142, 0.997)` | Δ`(-1.05, 0.70, -0.70)` / W`(4.63, -0.70, -13.90)` | — | — | Chest forward-braced (`+4.6°` pitch) |
| `Neck` / `Head` | `(-0.175, -0.154, 1.152)` / `(-0.178, -0.161, 1.251)` | W`(0.00, 0.00, -19.30)` | — | `head_look_at = (-1.350, -3.500, 1.250)` | Predicted Crown `Z = 1.468 m` |
| `LeftShoulder` | `(0.011, -0.177, 1.071)` (socket) | Δ`(0.00, 14.00, 0.00)` | — | Clavicle drop/reach toward squadmate | Reaches down-outward to drag strap |
| `RightShoulder` | `(-0.353, -0.086, 1.124)` (socket) | Δ`(0.00, 4.00, 0.00)` | — | Slight elevation for cover hold | Ready-cover shoulder line |
| `CTRL_IK_Foot_L` | `(-0.030, -0.050, 0.127)` | `(0.00, 0.00, 12.00)` | `(-0.020, -0.780, 0.560)` (`CTRL_Pole_Knee_L`) | Flat sole on `Z = 0.000 m`; `CTRL_Toe_Roll_L = 0.0°` | KneeL `(-0.022, -0.423, 0.285)`, d=`0.468 m`, bend=`112.1°` |
| `CTRL_IK_Foot_R` | `(-0.500, -0.220, 0.127)` | `(0.00, 0.00, -26.00)` | `(-0.640, -0.860, 0.480)` (`CTRL_Pole_Knee_R`) | Flat sole on `Z = 0.000 m`; `CTRL_Toe_Roll_R = 0.0°` | KneeR `(-0.457, -0.435, 0.467)`, d=`0.540 m`, bend=`99.8°` |
| `CTRL_Toe_Roll_L` | Ball of `LeftFoot` | Local `(0.00, 0.00, 0.00)` | — | `toe_bend_deg = 0.0°` | Flat combat boot sole |
| `CTRL_Toe_Roll_R` | Ball of `RightFoot` | Local `(0.00, 0.00, 0.00)` | — | `toe_bend_deg = 0.0°` | Flat combat boot sole |
| `CTRL_IK_Hand_L` | `(0.145, -0.245, 0.645)` | Basis `(-154.49, -32.91, 53.32)` / `hand_rot_deg=(0,0,0)` | `(0.160, 0.240, 0.880)` (`CTRL_Pole_Elbow_L`) | `palm_dir=(0.86, -0.35, -0.36)`, `palm_in=(0.15, 0.55, -0.82)` | ElbowL `(0.117, -0.038, 0.843)`, d=`0.452 m`, bend=`76.4°` |
| `CTRL_IK_Hand_R` | `(-0.540, -0.340, 0.960)` | Basis `(149.22, -76.38, 2.99)` / `hand_rot_deg=(0,0,0)` | `(-0.680, 0.340, 0.740)` (`CTRL_Pole_Elbow_R`) | `palm_dir=(-0.45, -0.88, 0.12)`, `palm_in=(0.85, -0.45, -0.20)` | ElbowR `(-0.550, -0.055, 0.918)`, d=`0.356 m`, bend=`103.5°` |

### 1.3 15-Bone Finger Presets — Pose 13

| Hand | Spec `grip` → Preset | Index `(1,2,3)` Local XYZ° | Middle `(1,2,3)` Local XYZ° | Ring `(1,2,3)` Local XYZ° | Pinky `(1,2,3)` Local XYZ° | Thumb `(1,2,3)` Local XYZ° |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Left** | `"fist"` → `fist` *(alt: `drag_collar_grab`)* | `(82,0,0)` / `(88,0,0)` / `(68,0,0)` | `(86,0,0)` / `(92,0,0)` / `(72,0,0)` | `(88,0,0)` / `(94,0,0)` / `(74,0,0)` | `(90,0,0)` / `(96,0,0)` / `(76,0,0)` | `(36,14,-46)` / `(34,0,-11.9)` / `(42,0,-10.5)` |
| **Right** | `"grip"` → `rifle_grip_trigger` | `(28,0,-1.0)` / `(44,0,0)` / `(22,0,0)` | `(66,0,-0.25)` / `(74,0,0)` / `(50,0,0)` | `(72,0,0.45)` / `(78,0,0)` / `(54,0,0)` | `(76,0,1.15)` / `(82,0,0)` / `(58,0,0)` | `(24,-14,44)` / `(22,0,7.7)` / `(18,0,4.5)` |

### 1.4 Anti-Collision & Grounding Rules — Pose 13

- **Zero Dummy-Through-Leg Clip:** Shifting `Hips` to `X = -0.150 m`, planting `LeftFoot` at `X = -0.030 m`, and offsetting `drag_teammate` by `x_shift = +0.18 m` (engine default) or `+0.14 m` (Marcus spec) guarantees massive separation between Marcus's left leg and `Prop_Wounded_Torso`:
  - At `x_shift = +0.18 m`: Left Thigh Mid clearance = **`22.5 cm`**, Left Knee clearance = **`32.2 cm`**, Left Shin Mid clearance = **`34.3 cm`**, Left Wrist → Teammate Head radial clearance = **`4.6 cm`**.
  - At `x_shift = +0.14 m`: Left Thigh Mid clearance = **`19.2 cm`**, Left Knee clearance = **`29.0 cm`**, Left Shin Mid clearance = **`31.0 cm`**, Left Palm (`(0.200, -0.255, 0.606)`) → Teammate Torso harness = **`0.00 cm`** flush.
- **Gravity-Sag Teammate Posture:** Wounded squadmate pelvis (`Z = 0.200 m`) and legs (`Z = 0.10–0.11 m`) stay grounded flush on `Z = 0.000 m`; upper torso reclines `-34°` pitch under gravity sag (never a rigid horizontal floating board).
- **Grounded Flat Combat Boots:** Both ankles sit at `Z = 0.127 m` with `(0°, 0°)` pitch/roll (`z_min = 0.000 m`, boot separation `0.500 m >= 0.18 m`, knee separation `0.471 m >= 0.16 m`).

### 1.5 Machine-Readable JSON — Pose 13

```json
{
  "id": "13",
  "slug": "Pose_13_Squadmate_Drag_Cover",
  "title": "POSE 13 — WOUNDED SQUADMATE DRAG & COVER",
  "reference_image": "Pose_13_Squadmate_Drag_Cover_BoneRig.png",
  "reference_stance_height_m": 1.52,
  "reference_base_height_m": 1.95,
  "stance_height_m": 1.48,
  "predicted_crown_z_m": 1.468,
  "floor_z": 0.0,
  "auto_ground": true,
  "hips_pos": [-0.15, -0.1, 0.62],
  "hips_rot_deg": [8.0, -2.0, -12.0],
  "spine_bend_deg": [-3.0, 2.0, -2.0],
  "clavicle_l_deg": [0.0, 14.0, 0.0],
  "clavicle_r_deg": [0.0, 4.0, 0.0],
  "head_look_at": [-1.35, -3.5, 1.25],
  "head_solved_euler_deg": [0.0, 0.0, -19.3],
  "left_foot": {
    "ctrl_bone": "CTRL_IK_Foot_L",
    "pos": [-0.03, -0.05, 0.127],
    "pole": [-0.02, -0.78, 0.56],
    "foot_rot_deg": [0.0, 0.0, 12.0],
    "toe_ctrl_bone": "CTRL_Toe_Roll_L",
    "toe_bend_deg": 0.0,
    "solved_knee_pos": [-0.022, -0.423, 0.285],
    "reach_m": 0.468,
    "bend_deg": 112.1
  },
  "right_foot": {
    "ctrl_bone": "CTRL_IK_Foot_R",
    "pos": [-0.5, -0.22, 0.127],
    "pole": [-0.64, -0.86, 0.48],
    "foot_rot_deg": [0.0, 0.0, -26.0],
    "toe_ctrl_bone": "CTRL_Toe_Roll_R",
    "toe_bend_deg": 0.0,
    "solved_knee_pos": [-0.457, -0.435, 0.467],
    "reach_m": 0.54,
    "bend_deg": 99.8
  },
  "left_hand": {
    "ctrl_bone": "CTRL_IK_Hand_L",
    "pos": [0.145, -0.245, 0.645],
    "pole": [0.16, 0.24, 0.88],
    "grip": "fist",
    "finger_preset_resolved": "fist",
    "finger_preset_alt": "drag_collar_grab",
    "palm_dir": [0.86, -0.35, -0.36],
    "palm_in": [0.15, 0.55, -0.82],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_basis_euler_deg": [-154.49, -32.91, 53.32],
    "solved_elbow_pos": [0.117, -0.038, 0.843],
    "reach_m": 0.452,
    "bend_deg": 76.4
  },
  "right_hand": {
    "ctrl_bone": "CTRL_IK_Hand_R",
    "pos": [-0.54, -0.34, 0.96],
    "pole": [-0.68, 0.34, 0.74],
    "grip": "grip",
    "finger_preset_resolved": "rifle_grip_trigger",
    "palm_dir": [-0.45, -0.88, 0.12],
    "palm_in": [0.85, -0.45, -0.2],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_basis_euler_deg": [149.22, -76.38, 2.99],
    "solved_elbow_pos": [-0.55, -0.055, 0.918],
    "reach_m": 0.356,
    "bend_deg": 103.5
  },
  "prop": {
    "type": "drag_teammate",
    "engine_default_x_shift_m": 0.18,
    "marcus_spec_x_shift_m": 0.14,
    "y_shift_m": -0.04,
    "primitives_at_0_18_shift": [
      {"name": "Prop_Wounded_Torso", "shape": "box", "dims": [0.32, 0.24, 0.46], "pos": [0.42, -0.26, 0.46], "rot_deg": [0.0, -34.0, 10.0]},
      {"name": "Prop_Wounded_Head", "shape": "cylinder", "radius": 0.11, "height": 0.2, "pos": [0.3, -0.26, 0.74], "rot_deg": [0.0, 0.0, 0.0]},
      {"name": "Prop_Wounded_Pelvis", "shape": "box", "dims": [0.32, 0.22, 0.22], "pos": [0.62, -0.26, 0.2], "rot_deg": [0.0, 0.0, 0.0]},
      {"name": "Prop_Wounded_LegL", "shape": "cylinder", "radius": 0.08, "height": 0.56, "pos": [0.9, -0.18, 0.11], "rot_deg": [0.0, 82.0, 5.0]},
      {"name": "Prop_Wounded_LegR", "shape": "cylinder", "radius": 0.08, "height": 0.56, "pos": [0.92, -0.34, 0.1], "rot_deg": [0.0, 84.0, -8.0]}
    ]
  },
  "weapon": null,
  "cam": {"loc": [0.7, -4.6, 0.85], "target": [0.0, -0.05, 0.72], "lens": 50.0}
}
```

---

## 2. Pose 14 — Ballistic Knockdown & Floor Scramble

| Field | Specification |
| :--- | :--- |
| **Pose ID / Slug** | `14` / `Pose_14_Knockdown_Recovery` |
| **Title** | `POSE 14 — BALLISTIC KNOCKDOWN & FLOOR SCRAMBLE` |
| **Reference Image** | `Pose_14_Knockdown_Recovery_BoneRig.png` |
| **Reference Blueprint Height** | `0.92 m` stance (on `1.85 m` base Sgt. Marcus reference sheet) |
| **Calibrated Stance Height (Marcus 1.85 m)** | `0.94 m` target (`0.911 m` FK predicted crown Z) |
| **Ground / Surface Floor Z** | `0.000 m` (`auto_ground: true`) |
| **Studio Camera** | `loc: [0.70, -4.60, 0.85]`, `target: [0.00, -0.05, 0.72]`, `lens: 50.0 mm` |

**Visual Blueprint Notes (from `Pose_14_Knockdown_Recovery_BoneRig.png`):** Seated backward knockdown on `Z = 0.000 m` ground plane with hips grounded low (`Z = 0.210 m`), pelvis and torso pitched sharply back (`-38.0°` cumulative pitch: `-24°` hips + `-14°` spine) and leaned onto the left bracing arm (`+28.0°` cumulative roll). **Left arm (`+X`)** posts straight behind the left hip with the open left palm planted **dead-flat on `Z = 0.000 m`** (`palm_in = (0, 0, -1)`). **Right arm (`-X`)** raises defensively forward-upward (`Z = 0.680 m`) with an open warding hand. **Right leg (`-X`)** bends high (`KneeR Z = 0.468 m`) with heel planted (`-18°` pitch), while **Left leg (`+X`)** splays lower (`KneeL Z = 0.313 m`) with heel grounded (`-8°` pitch).

### 2.1 Context Prop Specification

- **Prop:** `None` (unarmed grounded floor-brace stance directly on `Z = 0.000 m`).

### 2.2 Full Bone Transform Table — Pose 14

| Bone / Controller | World Location XYZ (m) | Rotation Euler XYZ (deg) | Pole Vector XYZ (m) | Foot/Toe Roll or Hand Vectors (`palm_dir` / `palm_in`) | Solved Joint / Notes |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `Hips` | `(0.000, 0.100, 0.210)` | `(-24.00, 16.00, -14.00)` | — | — | HipL `(0.086, 0.064, 0.151)`, HipR `(-0.110, 0.113, 0.209)` |
| `Spine` (30%) | `(0.036, 0.135, 0.302)` | Δ`(-4.20, 3.60, 1.80)` / W`(-29.21, 18.42, -13.61)` | — | `spine_bend_deg = (-14.0, 12.0, 6.0)` | Heavy backward ballistic lean |
| `Spine1` (35%) | `(0.086, 0.188, 0.410)` | Δ`(-4.90, 4.20, 2.10)` / W`(-35.37, 21.25, -13.42)` | — | — | Cumulative pitch `-38°` (sum of Euler X) |
| `Spine2` (35%) | `(0.147, 0.260, 0.520)` | Δ`(-4.90, 4.20, 2.10)` / W`(-41.65, 24.09, -13.57)` | — | — | Weight shifted onto left bracing shoulder |
| `Neck` / `Head` | `(0.217, 0.349, 0.626)` / `(0.262, 0.406, 0.694)` | W`(-4.20, 0.00, -19.20)` | — | `head_look_at = (-1.100, -3.500, 1.000)` | Predicted Crown `Z = 0.911 m` (matches `0.92 m` ref) |
| `LeftShoulder` | `(0.334, 0.301, 0.461)` (socket) | Δ`(0.00, 18.00, 0.00)` | — | Weight-bearing shoulder elevation | Aligned directly over posted left hand |
| `RightShoulder` | `(0.038, 0.383, 0.681)` (socket) | Δ`(0.00, 6.00, 0.00)` | — | Raised defensive shoulder | Clear of ribcage/thigh |
| `CTRL_IK_Foot_L` | `(-0.120, -0.520, 0.136)` | `(-8.00, 0.00, -24.00)` | `(0.240, -0.360, 0.360)` (`CTRL_Pole_Knee_L`) | Heel planted on `Z = 0.000 m` (toe up `-8°`); `CTRL_Toe_Roll_L = 0.0°` | KneeL `(0.187, -0.324, 0.313)`, d=`0.620 m`, bend=`84.5°` |
| `CTRL_IK_Foot_R` | `(-0.500, -0.320, 0.142)` | `(-18.00, 0.00, -32.00)` | `(-0.580, -0.520, 0.980)` (`CTRL_Pole_Knee_R`) | Heel dug into `Z = 0.000 m` (toe up `-18°`); `CTRL_Toe_Roll_R = 0.0°` | KneeR `(-0.321, -0.160, 0.468)`, d=`0.587 m`, bend=`91.0°` |
| `CTRL_Toe_Roll_L` | Ball of `LeftFoot` | Local `(0.00, 0.00, 0.00)` | — | `toe_bend_deg = 0.0°` | Rigid combat boot toe box |
| `CTRL_Toe_Roll_R` | Ball of `RightFoot` | Local `(0.00, 0.00, 0.00)` | — | `toe_bend_deg = 0.0°` | Rigid combat boot toe box |
| `CTRL_IK_Hand_L` | `(0.330, 0.360, 0.068)` | Basis `(180.00, 0.00, 146.47)` / `hand_rot_deg=(0,0,0)` | `(0.540, 0.720, 0.360)` (`CTRL_Pole_Elbow_L`) | `palm_dir=(0.55, 0.83, 0.00)`, `palm_in=(0.00, 0.00, -1.00)` | ElbowL `(0.428, 0.513, 0.291)`, d=`0.397 m`, bend=`92.7°` |
| `CTRL_IK_Hand_R` | `(-0.330, 0.140, 0.680)` | Basis `(114.36, -7.92, -37.53)` / `hand_rot_deg=(0,0,0)` | `(-0.600, 0.440, 0.420)` (`CTRL_Pole_Elbow_R`) | `palm_dir=(-0.35, -0.25, 0.90)`, `palm_in=(-0.55, -0.78, -0.28)` | ElbowR `(-0.231, 0.391, 0.580)`, d=`0.440 m`, bend=`80.0°` |

### 2.3 15-Bone Finger Presets — Pose 14

| Hand | Spec `grip` → Preset | Index `(1,2,3)` Local XYZ° | Middle `(1,2,3)` Local XYZ° | Ring `(1,2,3)` Local XYZ° | Pinky `(1,2,3)` Local XYZ° | Thumb `(1,2,3)` Local XYZ° |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Left** | `"flat_push"` → `open_flat` | `(-4,0,6.0)` / `(-2,0,0)` / `(-2,0,0)` | `(-4,0,1.5)` / `(-2,0,0)` / `(-2,0,0)` | `(-4,0,-2.7)` / `(-2,0,0)` / `(-2,0,0)` | `(-4,0,-6.9)` / `(-2,0,0)` / `(-2,0,0)` | `(4,14,-12)` / `(0,0,0)` / `(0,0,0)` |
| **Right** | `"open"` → `open_flat` | `(-4,0,-6.0)` / `(-2,0,0)` / `(-2,0,0)` | `(-4,0,-1.5)` / `(-2,0,0)` / `(-2,0,0)` | `(-4,0,2.7)` / `(-2,0,0)` / `(-2,0,0)` | `(-4,0,6.9)` / `(-2,0,0)` / `(-2,0,0)` | `(4,-14,12)` / `(0,0,0)` / `(0,0,0)` |

### 2.4 Anti-Collision & Grounding Rules — Pose 14

- **Dead-Flat Floor-Brace Left Palm (Zero Sub-Floor Clip):** `CTRL_IK_Hand_L` is placed at `Z = 0.068 m` (upgraded from early `0.040 m` drafts) with `palm_dir = (0.55, 0.83, 0.0)` strictly horizontal (`z = 0`) and `palm_in = (0.0, 0.0, -1.0)` straight down. With `open_flat` (`-4° / -2° / -2°` extension + `6°` splay), the wrist pad and all 5 fingers sit flush on `Z = 0.000 m` without clipping beneath the floor plane (`hand_z_min >= -0.008 m`).
- **Heel-Planted Boot Geometry:** Raising `RightFoot` ankle to `Z = 0.142 m` at `-18°` pitch and `LeftFoot` ankle to `Z = 0.136 m` at `-8°` pitch puts both boot heels cleanly at `z_min = 0.000 m` without driving the heel lug underground.
- **Pelvis & Crotch Skinning Guard:** Because `Hips Z = 0.210 m` is close to the floor with wide-splayed thighs (`KneeL`/`KneeR` separation `0.556 m`), centerline crotch vertices (`|X| < 0.055 m`) MUST be weighted to `Hips` (per Dual Quaternion crotch-spike rule) so no groin vertices spike below `Z = 0.000 m`.

### 2.5 Machine-Readable JSON — Pose 14

```json
{
  "id": "14",
  "slug": "Pose_14_Knockdown_Recovery",
  "title": "POSE 14 — BALLISTIC KNOCKDOWN & FLOOR SCRAMBLE",
  "reference_image": "Pose_14_Knockdown_Recovery_BoneRig.png",
  "reference_stance_height_m": 0.92,
  "reference_base_height_m": 1.85,
  "stance_height_m": 0.94,
  "predicted_crown_z_m": 0.911,
  "floor_z": 0.0,
  "auto_ground": true,
  "hips_pos": [0.0, 0.1, 0.21],
  "hips_rot_deg": [-24.0, 16.0, -14.0],
  "spine_bend_deg": [-14.0, 12.0, 6.0],
  "clavicle_l_deg": [0.0, 18.0, 0.0],
  "clavicle_r_deg": [0.0, 6.0, 0.0],
  "head_look_at": [-1.1, -3.5, 1.0],
  "head_solved_euler_deg": [-4.2, 0.0, -19.2],
  "left_foot": {
    "ctrl_bone": "CTRL_IK_Foot_L",
    "pos": [-0.12, -0.52, 0.136],
    "pole": [0.24, -0.36, 0.36],
    "foot_rot_deg": [-8.0, 0.0, -24.0],
    "toe_ctrl_bone": "CTRL_Toe_Roll_L",
    "toe_bend_deg": 0.0,
    "solved_knee_pos": [0.187, -0.324, 0.313],
    "reach_m": 0.62,
    "bend_deg": 84.5
  },
  "right_foot": {
    "ctrl_bone": "CTRL_IK_Foot_R",
    "pos": [-0.5, -0.32, 0.142],
    "pole": [-0.58, -0.52, 0.98],
    "foot_rot_deg": [-18.0, 0.0, -32.0],
    "toe_ctrl_bone": "CTRL_Toe_Roll_R",
    "toe_bend_deg": 0.0,
    "solved_knee_pos": [-0.321, -0.16, 0.468],
    "reach_m": 0.587,
    "bend_deg": 91.0
  },
  "left_hand": {
    "ctrl_bone": "CTRL_IK_Hand_L",
    "pos": [0.33, 0.36, 0.068],
    "pole": [0.54, 0.72, 0.36],
    "grip": "flat_push",
    "finger_preset_resolved": "open_flat",
    "palm_dir": [0.55, 0.83, 0.0],
    "palm_in": [0.0, 0.0, -1.0],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_basis_euler_deg": [180.0, 0.0, 146.47],
    "solved_elbow_pos": [0.428, 0.513, 0.291],
    "reach_m": 0.397,
    "bend_deg": 92.7
  },
  "right_hand": {
    "ctrl_bone": "CTRL_IK_Hand_R",
    "pos": [-0.33, 0.14, 0.68],
    "pole": [-0.6, 0.44, 0.42],
    "grip": "open",
    "finger_preset_resolved": "open_flat",
    "palm_dir": [-0.35, -0.25, 0.9],
    "palm_in": [-0.55, -0.78, -0.28],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_basis_euler_deg": [114.36, -7.92, -37.53],
    "solved_elbow_pos": [-0.231, 0.391, 0.58],
    "reach_m": 0.44,
    "bend_deg": 80.0
  },
  "prop": null,
  "weapon": null,
  "cam": {"loc": [0.7, -4.6, 0.85], "target": [0.0, -0.05, 0.72], "lens": 50.0}
}
```

---

## 3. Pose 15 — Rafter Overwatch Bow Full Draw

| Field | Specification |
| :--- | :--- |
| **Pose ID / Slug** | `15` / `Pose_15_Rafter_Bow_FullDraw` |
| **Title** | `POSE 15 — RAFTER OVERWATCH BOW FULL DRAW` |
| **Reference Image** | `Pose_15_Rafter_Bow_FullDraw_BoneRig.png` |
| **Reference Blueprint Height** | `1.32 m` crouch height on beam (`1.62 m` world crown above `Z = 0.30 m` beam top) |
| **Calibrated Stance Height (Marcus 1.85 m)** | `1.64 m` target (`1.660 m` FK predicted crown Z; `1.360 m` above beam top) |
| **Ground / Surface Floor Z** | `0.300 m` (steel I-beam top flange; `auto_ground: true`) |
| **Studio Camera** | `loc: [0.55, -5.65, 1.04]`, `target: [0.00, 0.00, 0.95]`, `lens: 50.0 mm` |

**Visual Blueprint Notes (from `Pose_15_Rafter_Bow_FullDraw_BoneRig.png`):** Deep wide tactical archer squat perched squarely atop a horizontal steel I-beam (`Z_top = 0.300 m`). Both flat combat boots plant cleanly centered on the top flange (`Y = +0.020 m`, zero heel/toe overhang in side profile) with deep bilateral knee flexion (`107.6°` L / `122.8°` R). Head turns hard left (`+86.6°` yaw) sighting down the bowstring plane toward `+X`. **Left bow arm (`+X`)** extends cleanly out to `(0.675, -0.070, 1.340)` with an upright vertical bow-riser fist (`thumb UP +Z`, fingers wrapping toward `-Y`). **Right draw arm (`-X`)** pulls back with a high elbow (`Z = 1.418 m`) anchoring the right hand directly at the right jawline/cheek (`(-0.190, -0.180, 1.370)`) in a 3-finger Mediterranean draw (`bow_string_draw`, palm facing cheek `+Y`).

### 3.1 Context Prop Specification — Steel `ibeam` (`z_top = 0.300 m`)

| Prop Sub-Mesh | Primitive & Dimensions (m) | World Location XYZ (m) | Rotation Euler XYZ (deg) | Surface / Flange Bounds (m) | Material (`Mat_Prop_Steel`) |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `Prop_IBeam_Top` | Box `(1.80, 0.34, 0.05)` | `(0.000, 0.000, 0.275)` | `(0.0, 0.0, 0.0)` | `X ∈ [-0.90, +0.90]`, `Y ∈ [-0.17, +0.17]`, **`Z_top = 0.300`** | RGB `(0.22, 0.25, 0.30)`, Rough `0.40`, Met `0.80` |
| `Prop_IBeam_Web` | Box `(1.80, 0.06, 0.25)` | `(0.000, 0.000, 0.150)` | `(0.0, 0.0, 0.0)` | `Z ∈ [0.025, 0.275]` | Same |
| `Prop_IBeam_Bot` | Box `(1.80, 0.34, 0.05)` | `(0.000, 0.000, 0.025)` | `(0.0, 0.0, 0.0)` | Bottom flush on `Z = 0.000 m` | Same |

### 3.2 Full Bone Transform Table — Pose 15

| Bone / Controller | World Location XYZ (m) | Rotation Euler XYZ (deg) | Pole Vector XYZ (m) | Foot/Toe Roll or Hand Vectors (`palm_dir` / `palm_in`) | Solved Joint / Notes |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `Hips` | `(0.000, 0.060, 0.820)` | `(10.00, 0.00, 4.00)` | — | — | HipL `(0.104, 0.073, 0.787)`, HipR `(-0.105, 0.059, 0.787)` |
| `Spine` (30%) | `(0.001, 0.042, 0.923)` | Δ`(0.60, 0.00, 1.20)` / W`(10.60, -0.04, 5.20)` | — | `spine_bend_deg = (2.0, 0.0, 4.0)` | Upright archer core stability |
| `Spine1` (35%) | `(0.003, 0.018, 1.051)` | Δ`(0.70, 0.00, 1.40)` / W`(11.30, -0.11, 6.60)` | — | — | Sequential world delta |
| `Spine2` (35%) | `(0.006, -0.010, 1.193)` | Δ`(0.70, 0.00, 1.40)` / W`(11.99, -0.19, 8.00)` | — | — | Shoulders square along `+X/-X` draw axis |
| `Neck` / `Head` | `(0.010, -0.042, 1.345)` / `(0.013, -0.063, 1.443)` | W`(0.00, 0.00, 86.60)` | — | `head_look_at = (4.000, -0.300, 1.440)` | Predicted Crown `Z = 1.660 m` (`1.360 m` above beam) |
| `LeftShoulder` | `(0.195, 0.012, 1.311)` (socket) | Δ`(0.00, 0.00, 0.00)` | — | Neutral bow-arm shoulder lock | Level bow-arm line (`Z ≈ 1.31–1.34 m`) |
| `RightShoulder` | `(-0.181, -0.041, 1.323)` (socket) | Δ`(0.00, 4.00, 0.00)` | — | Slight back-tension elevation | Draws right elbow high-back |
| `CTRL_IK_Foot_L` | `(0.440, 0.020, 0.427)` | `(0.00, 0.00, 48.00)` | `(0.480, -0.540, 0.760)` (`CTRL_Pole_Knee_L`) | Flat sole on beam `Z = 0.300 m`; `CTRL_Toe_Roll_L = 0.0°` | KneeL `(0.365, -0.262, 0.707)`, d=`0.495 m`, bend=`107.6°` |
| `CTRL_IK_Foot_R` | `(-0.280, 0.020, 0.427)` | `(0.00, 0.00, -24.00)` | `(-0.540, -0.580, 0.660)` (`CTRL_Pole_Knee_R`) | Flat sole on beam `Z = 0.300 m`; `CTRL_Toe_Roll_R = 0.0°` | KneeR `(-0.351, -0.282, 0.687)`, d=`0.402 m`, bend=`122.8°` |
| `CTRL_Toe_Roll_L` | Ball of `LeftFoot` | Local `(0.00, 0.00, 0.00)` | — | `toe_bend_deg = 0.0°` | 100% flat combat boot contact on flange |
| `CTRL_Toe_Roll_R` | Ball of `RightFoot` | Local `(0.00, 0.00, 0.00)` | — | `toe_bend_deg = 0.0°` | 100% flat combat boot contact on flange |
| `CTRL_IK_Hand_L` | `(0.675, -0.070, 1.340)` | Basis `(90.00, 85.39, -18.80)` / `hand_rot_deg=(0,0,0)` | `(0.440, 0.420, 1.280)` (`CTRL_Pole_Elbow_L`) | `palm_dir=(0.94, -0.32, 0.08)`, `palm_in=(-0.32, -0.94, 0.00)` | ElbowL `(0.461, 0.120, 1.311)`, d=`0.488 m`, bend=`63.8°` |
| `CTRL_IK_Hand_R` | `(-0.190, -0.180, 1.370)` | Basis `(90.00, -87.70, 157.56)` / `hand_rot_deg=(0,0,0)` | `(-0.580, 0.180, 1.380)` (`CTRL_Pole_Elbow_R`) | `palm_dir=(0.92, -0.38, 0.04)`, `palm_in=(0.38, 0.92, 0.00)` | ElbowR `(-0.451, -0.067, 1.418)`, d=`0.147 m`, bend=`150.4°` |

### 3.3 15-Bone Finger Presets — Pose 15

| Hand | Spec `grip` → Preset | Index `(1,2,3)` Local XYZ° | Middle `(1,2,3)` Local XYZ° | Ring `(1,2,3)` Local XYZ° | Pinky `(1,2,3)` Local XYZ° | Thumb `(1,2,3)` Local XYZ° |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Left** | `"fist"` → `fist` *(alt: `bow_riser`)* | `(82,0,0)` / `(88,0,0)` / `(68,0,0)` | `(86,0,0)` / `(92,0,0)` / `(72,0,0)` | `(88,0,0)` / `(94,0,0)` / `(74,0,0)` | `(90,0,0)` / `(96,0,0)` / `(76,0,0)` | `(36,14,-46)` / `(34,0,-11.9)` / `(42,0,-10.5)` |
| **Right** | `"bow_draw"` → `bow_string_draw` | `(24,0,0)` / `(74,0,0)` / `(58,0,0)` | `(26,0,0)` / `(76,0,0)` / `(60,0,0)` | `(28,0,0)` / `(76,0,0)` / `(60,0,0)` | `(64,0,0)` / `(78,0,0)` / `(56,0,0)` | `(22,-14,36)` / `(18,0,6.3)` / `(14,0,3.5)` |

### 3.4 Anti-Collision & Grounding Rules — Pose 15

- **Flat Combat Boots Squarely Planted on I-Beam (`Z_top = 0.300 m`):** Both ankles lock at `Z = 0.300 + 0.127 = 0.427 m` with `(0.0°, 0.0°)` pitch/roll (`z_min = 0.300 m` exact), and sit strictly inside the flange envelope (`X_L = +0.44 m`, `X_R = -0.28 m` within `[-0.72, +0.72]`; `Y = +0.02 m` well inside `[-0.17, +0.17]`) — zero stiletto tilt, zero beam edge overhang.
- **Vertical Bow-Riser Fist (`LeftHand`):** `palm_dir = (0.94, -0.32, 0.08)` and `palm_in = (-0.32, -0.94, 0.0)` orient `CTRL_IK_Hand_L` with `-X_hand ≈ (0, 0, +0.997)` (thumb pointing straight **UP `+Z`**) and fingers wrapping cleanly around the vertical bow riser toward `-Y` — eliminates limp horizontal wrist twist.
- **Cheek/Jaw Draw Anchor & Colinear Draw-Force Axis (`RightHand`):** `CTRL_IK_Hand_R` sits at `(-0.190, -0.180, 1.370)` with `palm_in = (0.38, 0.92, 0.0)` facing cleanly toward the right cheek (`+Y`), while `ElbowR (-0.451, -0.067, 1.418) → JawAnchor (-0.190, -0.180, 1.370) → BowHand (+0.675, -0.070, 1.340)` forms a true straight biomechanical archery force vector (`d_R = 0.147 m >= 0.12 m` minimum collapse guard).

### 3.5 Machine-Readable JSON — Pose 15

```json
{
  "id": "15",
  "slug": "Pose_15_Rafter_Bow_FullDraw",
  "title": "POSE 15 — RAFTER OVERWATCH BOW FULL DRAW",
  "reference_image": "Pose_15_Rafter_Bow_FullDraw_BoneRig.png",
  "reference_stance_height_m": 1.62,
  "reference_crouch_above_beam_m": 1.32,
  "stance_height_m": 1.64,
  "predicted_crown_z_m": 1.66,
  "floor_z": 0.3,
  "auto_ground": true,
  "hips_pos": [0.0, 0.06, 0.82],
  "hips_rot_deg": [10.0, 0.0, 4.0],
  "spine_bend_deg": [2.0, 0.0, 4.0],
  "clavicle_l_deg": [0.0, 0.0, 0.0],
  "clavicle_r_deg": [0.0, 4.0, 0.0],
  "head_look_at": [4.0, -0.3, 1.44],
  "head_solved_euler_deg": [0.0, 0.0, 86.6],
  "left_foot": {
    "ctrl_bone": "CTRL_IK_Foot_L",
    "pos": [0.44, 0.02, 0.427],
    "pole": [0.48, -0.54, 0.76],
    "foot_rot_deg": [0.0, 0.0, 48.0],
    "toe_ctrl_bone": "CTRL_Toe_Roll_L",
    "toe_bend_deg": 0.0,
    "solved_knee_pos": [0.365, -0.262, 0.707],
    "reach_m": 0.495,
    "bend_deg": 107.6
  },
  "right_foot": {
    "ctrl_bone": "CTRL_IK_Foot_R",
    "pos": [-0.28, 0.02, 0.427],
    "pole": [-0.54, -0.58, 0.66],
    "foot_rot_deg": [0.0, 0.0, -24.0],
    "toe_ctrl_bone": "CTRL_Toe_Roll_R",
    "toe_bend_deg": 0.0,
    "solved_knee_pos": [-0.351, -0.282, 0.687],
    "reach_m": 0.402,
    "bend_deg": 122.8
  },
  "left_hand": {
    "ctrl_bone": "CTRL_IK_Hand_L",
    "pos": [0.675, -0.07, 1.34],
    "pole": [0.44, 0.42, 1.28],
    "grip": "fist",
    "finger_preset_resolved": "fist",
    "finger_preset_alt": "bow_riser",
    "palm_dir": [0.94, -0.32, 0.08],
    "palm_in": [-0.32, -0.94, 0.0],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_basis_euler_deg": [90.0, 85.39, -18.8],
    "solved_elbow_pos": [0.461, 0.12, 1.311],
    "reach_m": 0.488,
    "bend_deg": 63.8
  },
  "right_hand": {
    "ctrl_bone": "CTRL_IK_Hand_R",
    "pos": [-0.19, -0.18, 1.37],
    "pole": [-0.58, 0.18, 1.38],
    "grip": "bow_draw",
    "finger_preset_resolved": "bow_string_draw",
    "palm_dir": [0.92, -0.38, 0.04],
    "palm_in": [0.38, 0.92, 0.0],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_basis_euler_deg": [90.0, -87.7, 157.56],
    "solved_elbow_pos": [-0.451, -0.067, 1.418],
    "reach_m": 0.147,
    "bend_deg": 150.4
  },
  "prop": {
    "type": "ibeam",
    "z_top": 0.3,
    "primitives": [
      {"name": "Prop_IBeam_Top", "shape": "box", "dims": [1.8, 0.34, 0.05], "pos": [0.0, 0.0, 0.275], "rot_deg": [0.0, 0.0, 0.0]},
      {"name": "Prop_IBeam_Web", "shape": "box", "dims": [1.8, 0.06, 0.25], "pos": [0.0, 0.0, 0.15], "rot_deg": [0.0, 0.0, 0.0]},
      {"name": "Prop_IBeam_Bot", "shape": "box", "dims": [1.8, 0.34, 0.05], "pos": [0.0, 0.0, 0.025], "rot_deg": [0.0, 0.0, 0.0]}
    ]
  },
  "weapon": null,
  "cam": {"loc": [0.55, -5.65, 1.04], "target": [0.0, 0.0, 0.95], "lens": 50.0}
}
```

---

## 4. Pose 16 — C4 Breach Charge Wall-Plant

| Field | Specification |
| :--- | :--- |
| **Pose ID / Slug** | `16` / `Pose_16_C4_Wall_Plant` |
| **Title** | `POSE 16 — C4 BREACH CHARGE WALL-PLANT` |
| **Reference Image** | `Pose_16_C4_Wall_Plant_BoneRig.png` |
| **Reference Blueprint Height** | `1.18 m` stance (on `1.74 m` base CBRN Specialist Elena reference sheet) |
| **Calibrated Stance Height (Marcus 1.85 m)** | `1.22 m` target (`1.266 m` FK predicted crown Z) |
| **Ground / Surface Floor Z** | `0.000 m` (`auto_ground: true`) |
| **Studio Camera** | `loc: [0.70, -4.60, 0.85]`, `target: [0.00, -0.05, 0.72]`, `lens: 50.0 mm` |

**Visual Blueprint Notes (from `Pose_16_C4_Wall_Plant_BoneRig.png`):** Low one-knee tactical breach kneel facing sharply toward the concrete wall on viewer's left (`-X`, `hips_rot_deg = (26°, 0°, -72°)`). Front/Right leg (`orange`) plants flat-footed with near-vertical shin cleanly clear of the wall; Rear/Left leg (`blue`) kneels down (`KneeL Z = 0.102 m`) with the rear boot yawed `-74°`, heel raised `+42°`, and toes bent flat against `Z = 0.000 m`. Both arms reach forward (`-X`) to arm and seat the C4 brick mounted at `Z = 0.850 m`: **Right hand (upper)** pinches the detonator onto the upper C4 face (`Z = 0.895 m`), while **Left hand (lower)** cups/stabilizes the lower edge (`Z = 0.795 m`).

### 4.1 Context Prop Specification — `wall_c4` (`wall_x = -0.520`, `c4_y = -0.120`, `c4_z = 0.850`)

| Prop Sub-Mesh | Primitive & Dimensions (m) | World Location XYZ (m) | Rotation Euler XYZ (deg) | Key Contact Plane / Bounds (m) | Material |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `Prop_BreachWall` | Box `(0.28, 0.85, 1.70)` | `(-0.660, -0.120, 0.850)` | `(0.0, 0.0, 0.0)` | Front wall face at **`X = -0.520`**, `Z ∈ [0.000, 1.700]` | `Mat_Prop_Cover` RGB `(0.28, 0.34, 0.42)`, Rough `0.55`, Met `0.15` |
| `Prop_C4_Brick` | Box `(0.05, 0.14, 0.22)` | `(-0.495, -0.120, 0.850)` | `(0.0, 0.0, 0.0)` | `X ∈ [-0.520, -0.470]` (**outer face `X = -0.470`**), `Y ∈ [-0.190, -0.050]`, `Z ∈ [0.740, 0.960]` | `Mat_Prop_C4` RGB `(0.58, 0.56, 0.46)`, Rough `0.80`, Met `0.05` |

### 4.2 Full Bone Transform Table — Pose 16

| Bone / Controller | World Location XYZ (m) | Rotation Euler XYZ (deg) | Pole Vector XYZ (m) | Foot/Toe Roll or Hand Vectors (`palm_dir` / `palm_in`) | Solved Joint / Notes |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `Hips` | `(0.160, -0.060, 0.550)` | `(26.00, 0.00, -72.00)` | — | — | HipL `(0.207, -0.155, 0.519)`, HipR `(0.142, 0.044, 0.519)` |
| `Spine` (30%) | `(0.116, -0.074, 0.644)` | Δ`(1.80, -5.40, -1.20)` / W`(31.69, 0.04, -73.11)` | — | `spine_bend_deg = (6.0, -18.0, -4.0)` | Forward-left lean toward breach wall |
| `Spine1` (35%) | `(0.051, -0.094, 0.755)` | Δ`(2.10, -6.30, -1.40)` / W`(38.33, 0.21, -74.38)` | — | — | Sequential world delta |
| `Spine2` (35%) | `(-0.036, -0.119, 0.869)` | Δ`(2.10, -6.30, -1.40)` / W`(44.96, 0.52, -75.63)` | — | — | Chest angled cleanly toward C4 brick |
| `Neck` / `Head` | `(-0.141, -0.147, 0.978)` / `(-0.210, -0.165, 1.049)` | W`(31.10, 0.00, -98.30)` | — | `head_look_at = (-0.520, -0.120, 0.860)` | Predicted Crown `Z = 1.266 m`; Visor `17.5 cm` clear of wall |
| `LeftShoulder` | `(-0.053, -0.320, 0.963)` (socket) | Δ`(0.00, 0.00, 0.00)` | — | Neutral clavicle | Lower stabilizing arm line |
| `RightShoulder` | `(-0.148, 0.048, 0.966)` (socket) | Δ`(0.00, 0.00, 0.00)` | — | Neutral clavicle | Upper arming hand line |
| `CTRL_IK_Foot_L` | `(0.670, -0.180, 0.214)` | **`(42.00, 0.00, -74.00)`** | `(-0.290, -0.320, -0.100)` (`CTRL_Pole_Knee_L`) | **Rear kneeling boot: `+42°` heel lift at `-74°` yaw** | KneeL `(0.285, -0.233, 0.102)`, d=`0.556 m`, bend=`96.9°` |
| `CTRL_IK_Foot_R` | `(-0.160, 0.030, 0.127)` | `(0.00, 0.00, -72.00)` | `(-0.510, -0.180, 0.520)` (`CTRL_Pole_Knee_R`) | Front lunging flat boot on `Z = 0.000 m`; `CTRL_Toe_Roll_R = 0.0°` | KneeR `(-0.268, -0.092, 0.498)`, d=`0.495 m`, bend=`107.5°` |
| **`CTRL_Toe_Roll_L`** | **Ball of `LeftFoot`** | **Local `(+42.00, 0.00, 0.00)`** | — | **`toe_bend_deg = +42.0°` around foot-local `+X` ball hinge!** | **Cancels `+42°` pitch at `-74°` yaw → `delta_Z = 0.00 cm` flat toes!** |
| `CTRL_Toe_Roll_R` | Ball of `RightFoot` | Local `(0.00, 0.00, 0.00)` | — | `toe_bend_deg = 0.0°` | Flat combat boot sole |
| `CTRL_IK_Hand_L` | `(-0.435, -0.170, 0.795)` | Basis `(137.06, 19.26, -87.91)` / `hand_rot_deg=(0,0,0)` | `(0.140, -0.460, 0.540)` (`CTRL_Pole_Elbow_L`) | `palm_dir=(-0.72, -0.25, 0.64)`, `palm_in=(-0.68, 0.22, -0.70)` | ElbowL `(-0.188, -0.291, 0.711)`, d=`0.443 m`, bend=`79.2°` |
| `CTRL_IK_Hand_R` | `(-0.435, -0.080, 0.895)` | Basis `(144.88, -16.82, -88.86)` / `hand_rot_deg=(0,0,0)` | `(-0.010, 0.360, 0.620)` (`CTRL_Pole_Elbow_R`) | `palm_dir=(-0.82, 0.15, 0.55)`, `palm_in=(-0.56, -0.25, -0.79)` | ElbowR `(-0.298, 0.112, 0.730)`, d=`0.322 m`, bend=`111.8°` |

> **CRITICAL CALLOUT — Pose 16 Yawed `-74°` Ball-Hinge Toe Roll (`CTRL_Toe_Roll_L`):**  
> Legacy world-space Euler toe rotations (`Euler((-42°, 0, 0), 'XYZ')`) rotated around **world `X`** instead of the yawed boot's ball axis, twisting a `-74°`-yawed kneeling boot violently sideways into the floor. With `CTRL_Toe_Roll_L` parented to `CTRL_IK_Foot_L` and aligned to `LeftToeBase` rest axes (`+X` perpendicular across the metatarsal ball), rotating `CTRL_Toe_Roll_L` by **`+42.0°` around local `+X`** cancels the `+42.0°` heel-raise pitch purely along the `-74°`-yawed foot plane (`ball_w = (0.673, -0.179, 0.046)` → `toe_tip_w = (0.601, -0.200, 0.046)`, **`delta_Z = 0.00 cm`**), keeping the entire toe box dead-flat on `Z = 0.000 m`.

### 4.3 15-Bone Finger Presets — Pose 16

| Hand | Spec `grip` → Preset | Index `(1,2,3)` Local XYZ° | Middle `(1,2,3)` Local XYZ° | Ring `(1,2,3)` Local XYZ° | Pinky `(1,2,3)` Local XYZ° | Thumb `(1,2,3)` Local XYZ° |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Left** | `"cup"` → `forend_cup` *(alt: `c4_press`)* | `(42,0,4.0)` / `(52,0,0)` / `(34,0,0)` | `(48,0,1.0)` / `(58,0,0)` / `(38,0,0)` | `(52,0,-1.8)` / `(60,0,0)` / `(40,0,0)` | `(54,0,-4.6)` / `(62,0,0)` / `(42,0,0)` | `(20,14,-34)` / `(16,0,-5.6)` / `(12,0,-3.0)` |
| **Right** | `"pinch"` → `pinch_shell_injector` *(alt: `c4_press`)* | `(46,0,-1.0)` / `(56,0,0)` / `(32,0,0)` | `(50,0,-0.25)` / `(58,0,0)` / `(34,0,0)` | `(68,0,0.45)` / `(74,0,0)` / `(52,0,0)` | `(74,0,1.15)` / `(80,0,0)` / `(56,0,0)` | `(34,-14,52)` / `(26,0,9.1)` / `(22,0,5.5)` |

### 4.4 Anti-Collision & Grounding Rules — Pose 16

- **Natural C4 Cupping & Detonator-Pinching Press (NO Stiff Vertical Paddle):** Both wrists back off `3.5 cm` from the C4 outer face (`X = -0.435 m` vs C4 face `X = -0.470 m`) and angle naturally upward-inward (`palm_dir Z = +0.64 / +0.55`, `palm_in X = -0.68 / -0.56`). Solved palm/finger pads sit **`0.00 cm`** flush on the C4 brick (`L_cup palm = (-0.485, -0.181, 0.820)`, `R_pinch palm = (-0.489, -0.075, 0.914)`) with zero wrist penetration into the concrete wall (`X = -0.520 m`).
- **Wall Clearance for Head & Front Knee:** Front `RightKnee` stays at `X = -0.268 m` (`25.2 cm` clear of breach wall `X = -0.520 m`), and helmet visor clears the wall by **`17.5 cm`** (`Head.x - 0.135 - (-0.520) = +0.175 m`).
- **Rear Kneeling Knee & Boot Grounding:** Rear `LeftKnee` hovers cleanly at `Z = 0.102 m` (kneepad clearance above `Z = 0.000 m`, zero floor clip), while `CTRL_Toe_Roll_L = +42.0°` keeps the yawed rear forefoot flush on `Z = 0.000 m` (`z_min = -0.004 m`, within `0.008 m` gate).

### 4.5 Machine-Readable JSON — Pose 16

```json
{
  "id": "16",
  "slug": "Pose_16_C4_Wall_Plant",
  "title": "POSE 16 — C4 BREACH CHARGE WALL-PLANT",
  "reference_image": "Pose_16_C4_Wall_Plant_BoneRig.png",
  "reference_stance_height_m": 1.18,
  "reference_base_height_m": 1.74,
  "stance_height_m": 1.22,
  "predicted_crown_z_m": 1.266,
  "floor_z": 0.0,
  "auto_ground": true,
  "hips_pos": [0.16, -0.06, 0.55],
  "hips_rot_deg": [26.0, 0.0, -72.0],
  "spine_bend_deg": [6.0, -18.0, -4.0],
  "clavicle_l_deg": [0.0, 0.0, 0.0],
  "clavicle_r_deg": [0.0, 0.0, 0.0],
  "head_look_at": [-0.52, -0.12, 0.86],
  "head_solved_euler_deg": [31.1, 0.0, -98.3],
  "left_foot": {
    "ctrl_bone": "CTRL_IK_Foot_L",
    "pos": [0.67, -0.18, 0.214],
    "pole": [-0.29, -0.32, -0.1],
    "foot_rot_deg": [42.0, 0.0, -74.0],
    "toe_ctrl_bone": "CTRL_Toe_Roll_L",
    "toe_bend_axis": "local_+X",
    "toe_bend_deg": 42.0,
    "solved_knee_pos": [0.285, -0.233, 0.102],
    "reach_m": 0.556,
    "bend_deg": 96.9
  },
  "right_foot": {
    "ctrl_bone": "CTRL_IK_Foot_R",
    "pos": [-0.16, 0.03, 0.127],
    "pole": [-0.51, -0.18, 0.52],
    "foot_rot_deg": [0.0, 0.0, -72.0],
    "toe_ctrl_bone": "CTRL_Toe_Roll_R",
    "toe_bend_deg": 0.0,
    "solved_knee_pos": [-0.268, -0.092, 0.498],
    "reach_m": 0.495,
    "bend_deg": 107.5
  },
  "left_hand": {
    "ctrl_bone": "CTRL_IK_Hand_L",
    "pos": [-0.435, -0.17, 0.795],
    "pole": [0.14, -0.46, 0.54],
    "grip": "cup",
    "finger_preset_resolved": "forend_cup",
    "finger_preset_alt": "c4_press",
    "palm_dir": [-0.72, -0.25, 0.64],
    "palm_in": [-0.68, 0.22, -0.7],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_basis_euler_deg": [137.06, 19.26, -87.91],
    "solved_elbow_pos": [-0.188, -0.291, 0.711],
    "reach_m": 0.443,
    "bend_deg": 79.2
  },
  "right_hand": {
    "ctrl_bone": "CTRL_IK_Hand_R",
    "pos": [-0.435, -0.08, 0.895],
    "pole": [-0.01, 0.36, 0.62],
    "grip": "pinch",
    "finger_preset_resolved": "pinch_shell_injector",
    "finger_preset_alt": "c4_press",
    "palm_dir": [-0.82, 0.15, 0.55],
    "palm_in": [-0.56, -0.25, -0.79],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_basis_euler_deg": [144.88, -16.82, -88.86],
    "solved_elbow_pos": [-0.298, 0.112, 0.73],
    "reach_m": 0.322,
    "bend_deg": 111.8
  },
  "prop": {
    "type": "wall_c4",
    "wall_x": -0.52,
    "c4_y": -0.12,
    "c4_z": 0.85,
    "primitives": [
      {"name": "Prop_BreachWall", "shape": "box", "dims": [0.28, 0.85, 1.7], "pos": [-0.66, -0.12, 0.85], "rot_deg": [0.0, 0.0, 0.0]},
      {"name": "Prop_C4_Brick", "shape": "box", "dims": [0.05, 0.14, 0.22], "pos": [-0.495, -0.12, 0.85], "rot_deg": [0.0, 0.0, 0.0]}
    ]
  },
  "weapon": null,
  "cam": {"loc": [0.7, -4.6, 0.85], "target": [0.0, -0.05, 0.72], "lens": 50.0}
}
```

---

## 5. Pose 17 — Heavy Bulkhead Lever Pull

| Field | Specification |
| :--- | :--- |
| **Pose ID / Slug** | `17` / `Pose_17_Bulkhead_Lever_Pull` |
| **Title** | `POSE 17 — HEAVY BULKHEAD LEVER PULL` |
| **Reference Image** | `Pose_17_Bulkhead_Lever_Pull_BoneRig.png` |
| **Reference Blueprint Height** | `1.76 m` stance (on `1.85 m` base Sgt. Marcus reference sheet) |
| **Calibrated Stance Height (Marcus 1.85 m)** | `1.76 m` target (`1.731 m` FK predicted crown Z) |
| **Ground / Surface Floor Z** | `0.000 m` (`auto_ground: true`) |
| **Studio Camera** | `loc: [0.55, -5.65, 1.04]`, `target: [0.00, 0.00, 0.95]`, `lens: 50.0 mm` |

**Visual Blueprint Notes (from `Pose_17_Bulkhead_Lever_Pull_BoneRig.png`):** Tall wide-braced standing leverage stance anchored on two flat combat boots (`RightFoot` forward-right `(-0.18, -0.14)`, `LeftFoot` trailing anchor `(+0.37, +0.12)`). Hips and spine lean back and away from the bulkhead (`-9°` combined pitch, `+10°` roll, `-30°` yaw) to generate downward pull torque. **Right arm (`-X`)** extends up-outward to wrap a closed power-fist cleanly over the cylindrical red cast-iron bulkhead lever (`Z = 1.320 m`), while **Left arm (`+X`)** pulls tight across the chest/sternum (`(0.13, -0.25, 1.22)`) in a counter-braced closed fist. Head turns sharply right (`-77.0°` yaw) focused directly on the lever switchbox.

### 5.1 Context Prop Specification — `wall_lever` (`wall_x = -0.580`, `lever_y = -0.080`, `lever_z = 1.280`)

| Prop Sub-Mesh | Primitive & Dimensions (m) | World Location XYZ (m) | Rotation Euler XYZ (deg) | Geometry / Axis Span (m) | Material |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `Prop_BulkheadWall` | Box `(0.28, 0.85, 2.10)` | `(-0.720, -0.080, 1.050)` | `(0.0, 0.0, 0.0)` | Front wall face at **`X = -0.580`**, `Z ∈ [0.000, 2.100]` | `Mat_Prop_Cover` RGB `(0.28, 0.34, 0.42)` |
| `Prop_LeverBox` | Box `(0.08, 0.20, 0.34)` | `(-0.550, -0.080, 1.340)` | `(0.0, 0.0, 0.0)` | `X ∈ [-0.590, -0.510]`, `Z ∈ [1.170, 1.510]` | `Mat_Prop_Steel` RGB `(0.22, 0.25, 0.30)` |
| `Prop_LeverHandle` | Cylinder `r=0.020, h=0.260` | `(-0.440, -0.080, 1.280)` | `(0.0, 62.0, 0.0)` | Axis segment `p0=(-0.555, -0.080, 1.219)` → `p1=(-0.325, -0.080, 1.341)` | `Mat_Prop_RedLever` RGB `(0.72, 0.12, 0.10)`, Rough `0.38`, Met `0.45` |

### 5.2 Full Bone Transform Table — Pose 17

| Bone / Controller | World Location XYZ (m) | Rotation Euler XYZ (deg) | Pole Vector XYZ (m) | Foot/Toe Roll or Hand Vectors (`palm_dir` / `palm_in`) | Solved Joint / Notes |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `Hips` | `(0.090, 0.040, 0.890)` | `(-4.00, 5.00, -22.00)` | — | — | HipL `(0.183, 0.000, 0.847)`, HipR `(-0.011, 0.078, 0.865)` |
| `Spine` (30%) | `(0.101, 0.043, 0.994)` | Δ`(-1.50, 1.50, -2.40)` / W`(-5.96, 5.83, -24.57)` | — | `spine_bend_deg = (-5.0, 5.0, -8.0)` | Pull-leverage torso counter-lean |
| `Spine1` (35%) | `(0.119, 0.050, 1.123)` | Δ`(-1.75, 1.75, -2.80)` / W`(-8.30, 6.69, -27.59)` | — | — | Sequential world delta |
| `Spine2` (35%) | `(0.143, 0.061, 1.265)` | Δ`(-1.75, 1.75, -2.80)` / W`(-10.68, 7.42, -30.66)` | — | — | Chest opens slightly toward bulkhead |
| `Neck` / `Head` | `(0.175, 0.076, 1.417)` / `(0.195, 0.085, 1.514)` | W`(16.30, 0.00, -77.00)` | — | `head_look_at = (-0.520, -0.080, 1.300)` | Predicted Crown `Z = 1.731 m` |
| `LeftShoulder` | `(0.338, -0.007, 1.349)` (socket) | Δ`(0.00, 0.00, 0.00)` | — | Neutral balance shoulder | Counter-brace arm |
| `RightShoulder` | `(0.013, 0.185, 1.387)` (socket) | Δ`(0.00, -4.00, 0.00)` | — | Clavicle depressed for downward haul | Drives lever-pull load path |
| `CTRL_IK_Foot_L` | `(0.370, 0.120, 0.127)` | `(0.00, 0.00, 16.00)` | `(0.400, -0.580, 0.500)` (`CTRL_Pole_Knee_L`) | Flat sole on `Z = 0.000 m`; `CTRL_Toe_Roll_L = 0.0°` | KneeL `(0.321, -0.114, 0.454)`, d=`0.754 m`, bend=`51.6°` |
| `CTRL_IK_Foot_R` | `(-0.180, -0.140, 0.127)` | `(0.00, 0.00, -28.00)` | `(-0.400, -0.740, 0.500)` (`CTRL_Pole_Knee_R`) | Flat sole on `Z = 0.000 m`; `CTRL_Toe_Roll_R = 0.0°` | KneeR `(-0.147, -0.158, 0.530)`, d=`0.788 m`, bend=`39.3°` |
| `CTRL_Toe_Roll_L` | Ball of `LeftFoot` | Local `(0.00, 0.00, 0.00)` | — | `toe_bend_deg = 0.0°` | Flat combat boot sole |
| `CTRL_Toe_Roll_R` | Ball of `RightFoot` | Local `(0.00, 0.00, 0.00)` | — | `toe_bend_deg = 0.0°` | Flat combat boot sole |
| `CTRL_IK_Hand_L` | `(0.130, -0.250, 1.220)` | Basis `(149.15, 56.92, -77.92)` / `hand_rot_deg=(0,0,0)` | `(0.640, 0.160, 1.140)` (`CTRL_Pole_Elbow_L`) | `palm_dir=(-0.75, -0.60, 0.28)`, `palm_in=(-0.45, 0.72, -0.52)` | ElbowL `(0.349, -0.120, 1.086)`, d=`0.345 m`, bend=`106.2°` |
| `CTRL_IK_Hand_R` | `(-0.370, -0.048, 1.320)` | Basis `(146.66, 23.76, -92.75)` / `hand_rot_deg=(0,0,0)` | `(-0.300, 0.240, 0.920)` (`CTRL_Pole_Elbow_R`) | `palm_dir=(-0.84, -0.18, 0.50)`, `palm_in=(0.42, 0.35, -0.84)` | ElbowR `(-0.199, 0.148, 1.197)`, d=`0.453 m`, bend=`75.9°` |

### 5.3 15-Bone Finger Presets — Pose 17

| Hand | Spec `grip` → Preset | Index `(1,2,3)` Local XYZ° | Middle `(1,2,3)` Local XYZ° | Ring `(1,2,3)` Local XYZ° | Pinky `(1,2,3)` Local XYZ° | Thumb `(1,2,3)` Local XYZ° |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Left** | `"fist"` → `fist` | `(82,0,0)` / `(88,0,0)` / `(68,0,0)` | `(86,0,0)` / `(92,0,0)` / `(72,0,0)` | `(88,0,0)` / `(94,0,0)` / `(74,0,0)` | `(90,0,0)` / `(96,0,0)` / `(76,0,0)` | `(36,14,-46)` / `(34,0,-11.9)` / `(42,0,-10.5)` |
| **Right** | `"fist"` → `fist` *(alt: `lever_pull`)* | `(82,0,0)` / `(88,0,0)` / `(68,0,0)` | `(86,0,0)` / `(92,0,0)` / `(72,0,0)` | `(88,0,0)` / `(94,0,0)` / `(74,0,0)` | `(90,0,0)` / `(96,0,0)` / `(76,0,0)` | `(36,-14,46)` / `(34,0,11.9)` / `(42,0,10.5)` |

### 5.4 Anti-Collision & Grounding Rules — Pose 17

- **Closed Lever-Pull Fist Wrap (Zero Spatula Thumb / Bar-Through-Palm Clip):** `CTRL_IK_Hand_R` seats at `(-0.370, -0.048, 1.320)` (`1.2 cm` outside the `r = 0.020 m` bar surface at `X = -0.370`, `Z = 1.317 m`), orienting `+Y_hand = (-0.845, -0.181, +0.503)` up over the top of the bar and `+Z_hand = (-0.533, +0.363, -0.765)` curling downward around the handle cylinder while `RightHandThumb1` opposes inward at **`+46° Z`** (`Thumb2 +11.9° Z`, `Thumb3 +10.5° Z`) — sealing all 5 digits cleanly around the cast-iron bar.
- **Bulkhead & Switchbox Clearance:** `RightElbow` (`X = -0.199 m`) and `RightFoot` (`X = -0.180 m`) maintain `>= 38 cm` clearance from `Prop_BulkheadWall` (`X = -0.580 m`) and `>= 31 cm` from `Prop_LeverBox` (`X_max = -0.510 m`).
- **Counter-Brace Chest Clearance:** `LeftHand` (`(0.130, -0.250, 1.220)`) sits cleanly forward of the plate-carrier chest (`Spine2 Y = +0.061 m` → `~31 cm` forward offset), preventing forearm-through-vest penetration.
- **Planted Dual-Boot Grounding:** Both boots stay dead-flat on `Z = 0.000 m` (`z_min = 0.000 m`), wide staggered stance (`boot_sep = 0.608 m`, `knee_sep = 0.476 m`).

### 5.5 Machine-Readable JSON — Pose 17

```json
{
  "id": "17",
  "slug": "Pose_17_Bulkhead_Lever_Pull",
  "title": "POSE 17 — HEAVY BULKHEAD LEVER PULL",
  "reference_image": "Pose_17_Bulkhead_Lever_Pull_BoneRig.png",
  "reference_stance_height_m": 1.76,
  "reference_base_height_m": 1.85,
  "stance_height_m": 1.76,
  "predicted_crown_z_m": 1.731,
  "floor_z": 0.0,
  "auto_ground": true,
  "hips_pos": [0.09, 0.04, 0.89],
  "hips_rot_deg": [-4.0, 5.0, -22.0],
  "spine_bend_deg": [-5.0, 5.0, -8.0],
  "clavicle_l_deg": [0.0, 0.0, 0.0],
  "clavicle_r_deg": [0.0, -4.0, 0.0],
  "head_look_at": [-0.52, -0.08, 1.3],
  "head_solved_euler_deg": [16.3, 0.0, -77.0],
  "left_foot": {
    "ctrl_bone": "CTRL_IK_Foot_L",
    "pos": [0.37, 0.12, 0.127],
    "pole": [0.4, -0.58, 0.5],
    "foot_rot_deg": [0.0, 0.0, 16.0],
    "toe_ctrl_bone": "CTRL_Toe_Roll_L",
    "toe_bend_deg": 0.0,
    "solved_knee_pos": [0.321, -0.114, 0.454],
    "reach_m": 0.754,
    "bend_deg": 51.6
  },
  "right_foot": {
    "ctrl_bone": "CTRL_IK_Foot_R",
    "pos": [-0.18, -0.14, 0.127],
    "pole": [-0.4, -0.74, 0.5],
    "foot_rot_deg": [0.0, 0.0, -28.0],
    "toe_ctrl_bone": "CTRL_Toe_Roll_R",
    "toe_bend_deg": 0.0,
    "solved_knee_pos": [-0.147, -0.158, 0.53],
    "reach_m": 0.788,
    "bend_deg": 39.3
  },
  "left_hand": {
    "ctrl_bone": "CTRL_IK_Hand_L",
    "pos": [0.13, -0.25, 1.22],
    "pole": [0.64, 0.16, 1.14],
    "grip": "fist",
    "finger_preset_resolved": "fist",
    "palm_dir": [-0.75, -0.6, 0.28],
    "palm_in": [-0.45, 0.72, -0.52],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_basis_euler_deg": [149.15, 56.92, -77.92],
    "solved_elbow_pos": [0.349, -0.12, 1.086],
    "reach_m": 0.345,
    "bend_deg": 106.2
  },
  "right_hand": {
    "ctrl_bone": "CTRL_IK_Hand_R",
    "pos": [-0.37, -0.048, 1.32],
    "pole": [-0.3, 0.24, 0.92],
    "grip": "fist",
    "finger_preset_resolved": "fist",
    "finger_preset_alt": "lever_pull",
    "palm_dir": [-0.84, -0.18, 0.5],
    "palm_in": [0.42, 0.35, -0.84],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_basis_euler_deg": [146.66, 23.76, -92.75],
    "solved_elbow_pos": [-0.199, 0.148, 1.197],
    "reach_m": 0.453,
    "bend_deg": 75.9
  },
  "prop": {
    "type": "wall_lever",
    "wall_x": -0.58,
    "lever_y": -0.08,
    "lever_z": 1.28,
    "primitives": [
      {"name": "Prop_BulkheadWall", "shape": "box", "dims": [0.28, 0.85, 2.1], "pos": [-0.72, -0.08, 1.05], "rot_deg": [0.0, 0.0, 0.0]},
      {"name": "Prop_LeverBox", "shape": "box", "dims": [0.08, 0.2, 0.34], "pos": [-0.55, -0.08, 1.34], "rot_deg": [0.0, 0.0, 0.0]},
      {"name": "Prop_LeverHandle", "shape": "cylinder", "radius": 0.02, "height": 0.26, "pos": [-0.44, -0.08, 1.28], "rot_deg": [0.0, 62.0, 0.0], "axis_p0": [-0.555, -0.08, 1.219], "axis_p1": [-0.325, -0.08, 1.341]}
    ]
  },
  "weapon": null,
  "cam": {"loc": [0.55, -5.65, 1.04], "target": [0.0, 0.0, 0.95], "lens": 50.0}
}
```

---

## 6. Pose 18 — Bio-Scanner Ambush Recoil

| Field | Specification |
| :--- | :--- |
| **Pose ID / Slug** | `18` / `Pose_18_BioScanner_Recoil` |
| **Title** | `POSE 18 — BIO-SCANNER AMBUSH RECOIL` |
| **Reference Image** | `Pose_18_BioScanner_Recoil_BoneRig.png` |
| **Reference Blueprint Height** | `1.60 m` stance (on `1.68 m` base Field Medic Talia reference sheet) |
| **Calibrated Stance Height (Marcus 1.85 m)** | `1.74 m` target (`1.736 m` FK predicted crown Z) |
| **Ground / Surface Floor Z** | `0.000 m` (`auto_ground: true`) |
| **Studio Camera** | `loc: [0.55, -5.65, 1.04]`, `target: [0.00, 0.00, 0.95]`, `lens: 50.0 mm` |

**Visual Blueprint Notes (from `Pose_18_BioScanner_Recoil_BoneRig.png`):** Startled defensive ambush flinch facing straight forward (`-Y`, `head_look_at = (0.0, -4.0, 1.54)`). Weight shifts back onto staggered flat-footed boots (`RightFoot` stepped back `Y = +0.200 m`, `LeftFoot` forward `Y = -0.220 m`), pelvis and torso pitch cleanly backward (`-10.0°` combined recoil pitch: `-4°` hips + `-6°` spine) with subtle defensive shoulder shrug (`±5°` clavicle roll). Both arms flare defensively in front of the torso with **crisp splayed open palms facing forward toward the threat (`-Y`)**: **Left hand (high lateral ward)** at `(0.380, -0.260, 1.380)` and **Right hand (lower sternum guard)** at `(-0.150, -0.280, 1.220)`.

### 6.1 Context Prop Specification

- **Prop:** `None` (unarmed startled ambush recoil on `Z = 0.000 m`; optional satchel/bio-scanner stays off-hand on hip strap per character gear).

### 6.2 Full Bone Transform Table — Pose 18

| Bone / Controller | World Location XYZ (m) | Rotation Euler XYZ (deg) | Pole Vector XYZ (m) | Foot/Toe Roll or Hand Vectors (`palm_dir` / `palm_in`) | Solved Joint / Notes |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `Hips` | `(0.000, 0.060, 0.890)` | `(-4.00, 0.00, -10.00)` | — | — | HipL `(0.103, 0.039, 0.856)`, HipR `(-0.104, 0.076, 0.856)` |
| `Spine` (30%) | `(0.001, 0.067, 0.995)` | Δ`(-1.80, 0.60, 1.80)` / W`(-5.88, 0.28, -8.20)` | — | `spine_bend_deg = (-6.0, 2.0, 6.0)` | Exact `-10.0°` recoil lean |
| `Spine1` (35%) | `(0.004, 0.080, 1.124)` | Δ`(-2.10, 0.70, 2.10)` / W`(-8.06, 0.67, -6.10)` | — | — | Sequential world delta |
| `Spine2` (35%) | `(0.008, 0.100, 1.268)` | Δ`(-2.10, 0.70, 2.10)` / W`(-10.22, 1.14, -4.02)` | — | — | Upper chest recoils back to `Y = +0.100 m` |
| `Neck` / `Head` | `(0.013, 0.128, 1.420)` / `(0.016, 0.145, 1.519)` | W`(-0.30, 0.00, -0.20)` | — | `head_look_at = (0.000, -4.000, 1.540)` | Predicted Crown `Z = 1.736 m` (within `0.4 cm` of `1.74 m`) |
| `LeftShoulder` | `(0.202, 0.127, 1.390)` (socket) | Δ`(0.00, -5.00, 0.00)` | — | Startled defensive shrug | Supports raised left ward hand |
| `RightShoulder` | `(-0.176, 0.153, 1.398)` (socket) | Δ`(0.00, 5.00, 0.00)` | — | Startled defensive shrug | Supports lower sternum guard hand |
| `CTRL_IK_Foot_L` | `(0.200, -0.220, 0.127)` | `(0.00, 0.00, 18.00)` | `(0.280, -0.780, 0.500)` (`CTRL_Pole_Knee_L`) | Flat sole on `Z = 0.000 m`; `CTRL_Toe_Roll_L = 0.0°` | KneeL `(0.176, -0.236, 0.531)`, d=`0.780 m`, bend=`42.6°` |
| `CTRL_IK_Foot_R` | `(-0.220, 0.200, 0.127)` | `(0.00, 0.00, -14.00)` | `(-0.300, -0.580, 0.500)` (`CTRL_Pole_Knee_R`) | Flat sole on `Z = 0.000 m`; `CTRL_Toe_Roll_R = 0.0°` | KneeR `(-0.204, -0.041, 0.452)`, d=`0.749 m`, bend=`53.2°` |
| `CTRL_Toe_Roll_L` | Ball of `LeftFoot` | Local `(0.00, 0.00, 0.00)` | — | `toe_bend_deg = 0.0°` | Flat combat boot sole |
| `CTRL_Toe_Roll_R` | Ball of `RightFoot` | Local `(0.00, 0.00, 0.00)` | — | `toe_bend_deg = 0.0°` | Flat combat boot sole |
| `CTRL_IK_Hand_L` | `(0.380, -0.260, 1.380)` | Basis `(101.58, 9.00, -8.76)` / `hand_rot_deg=(0,0,0)` | `(0.620, 0.280, 0.960)` (`CTRL_Pole_Elbow_L`) | `palm_dir=(0.12, -0.22, 0.96)`, `palm_in=(-0.18, -0.96, -0.20)` | ElbowL `(0.415, -0.005, 1.251)`, d=`0.426 m`, bend=`84.4°` |
| `CTRL_IK_Hand_R` | `(-0.150, -0.280, 1.220)` | Basis `(120.48, 7.03, 17.31)` / `hand_rot_deg=(0,0,0)` | `(-0.580, 0.260, 0.920)` (`CTRL_Pole_Elbow_R`) | `palm_dir=(0.25, -0.45, 0.85)`, `palm_in=(0.22, -0.88, -0.42)` | ElbowR `(-0.270, -0.020, 1.189)`, d=`0.469 m`, bend=`70.7°` |

### 6.3 15-Bone Finger Presets — Pose 18

| Hand | Spec `grip` → Preset | Index `(1,2,3)` Local XYZ° | Middle `(1,2,3)` Local XYZ° | Ring `(1,2,3)` Local XYZ° | Pinky `(1,2,3)` Local XYZ° | Thumb `(1,2,3)` Local XYZ° |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Left** | `"open"` → `open_flat` | `(-4,0,6.0)` / `(-2,0,0)` / `(-2,0,0)` | `(-4,0,1.5)` / `(-2,0,0)` / `(-2,0,0)` | `(-4,0,-2.7)` / `(-2,0,0)` / `(-2,0,0)` | `(-4,0,-6.9)` / `(-2,0,0)` / `(-2,0,0)` | `(4,14,-12)` / `(0,0,0)` / `(0,0,0)` |
| **Right** | `"open"` → `open_flat` | `(-4,0,-6.0)` / `(-2,0,0)` / `(-2,0,0)` | `(-4,0,-1.5)` / `(-2,0,0)` / `(-2,0,0)` | `(-4,0,2.7)` / `(-2,0,0)` / `(-2,0,0)` | `(-4,0,6.9)` / `(-2,0,0)` / `(-2,0,0)` | `(4,-14,12)` / `(0,0,0)` / `(0,0,0)` |

### 6.4 Anti-Collision & Grounding Rules — Pose 18

- **Crisp Raised Open Palms Facing Threat (`-Y`):** Both `CTRL_IK_Hand_L` (`palm_in = (-0.18, -0.96, -0.20)`) and `CTRL_IK_Hand_R` (`palm_in = (0.22, -0.88, -0.42)`) lock palms cleanly outward toward `-Y` with fingers extended upright (`palm_dir Z = +0.96 / +0.85`) and `open_flat` `6.0°` finger splay — eliminates inward-curled lobster claws or backwards-twisted wrists.
- **Zero Chest/Forearm Clipping:** Both wrists sit `>= 36 cm` forward of the recoiled upper chest (`Spine2 Y = +0.100 m` vs `Hand Y = -0.260 / -0.280 m`), while both elbow poles stay cleanly back-outward (`Y = +0.28 / +0.26`, `X = +0.62 / -0.58`) — never pointing toward the camera lens (`-Y`).
- **Exact Recoil Lean & Flat Boots:** Combined torso recoil pitch equals `-10.0°` (`-4°` hips + `-6°` spine); both combat boots sit dead-flat on `Z = 0.000 m` (`z_min = 0.000 m`, `boot_sep = 0.594 m`, `knee_sep = 0.434 m`).

### 6.5 Machine-Readable JSON — Pose 18

```json
{
  "id": "18",
  "slug": "Pose_18_BioScanner_Recoil",
  "title": "POSE 18 — BIO-SCANNER AMBUSH RECOIL",
  "reference_image": "Pose_18_BioScanner_Recoil_BoneRig.png",
  "reference_stance_height_m": 1.6,
  "reference_base_height_m": 1.68,
  "stance_height_m": 1.74,
  "predicted_crown_z_m": 1.736,
  "floor_z": 0.0,
  "auto_ground": true,
  "hips_pos": [0.0, 0.06, 0.89],
  "hips_rot_deg": [-4.0, 0.0, -10.0],
  "spine_bend_deg": [-6.0, 2.0, 6.0],
  "clavicle_l_deg": [0.0, -5.0, 0.0],
  "clavicle_r_deg": [0.0, 5.0, 0.0],
  "head_look_at": [0.0, -4.0, 1.54],
  "head_solved_euler_deg": [-0.3, 0.0, -0.2],
  "left_foot": {
    "ctrl_bone": "CTRL_IK_Foot_L",
    "pos": [0.2, -0.22, 0.127],
    "pole": [0.28, -0.78, 0.5],
    "foot_rot_deg": [0.0, 0.0, 18.0],
    "toe_ctrl_bone": "CTRL_Toe_Roll_L",
    "toe_bend_deg": 0.0,
    "solved_knee_pos": [0.176, -0.236, 0.531],
    "reach_m": 0.78,
    "bend_deg": 42.6
  },
  "right_foot": {
    "ctrl_bone": "CTRL_IK_Foot_R",
    "pos": [-0.22, 0.2, 0.127],
    "pole": [-0.3, -0.58, 0.5],
    "foot_rot_deg": [0.0, 0.0, -14.0],
    "toe_ctrl_bone": "CTRL_Toe_Roll_R",
    "toe_bend_deg": 0.0,
    "solved_knee_pos": [-0.204, -0.041, 0.452],
    "reach_m": 0.749,
    "bend_deg": 53.2
  },
  "left_hand": {
    "ctrl_bone": "CTRL_IK_Hand_L",
    "pos": [0.38, -0.26, 1.38],
    "pole": [0.62, 0.28, 0.96],
    "grip": "open",
    "finger_preset_resolved": "open_flat",
    "palm_dir": [0.12, -0.22, 0.96],
    "palm_in": [-0.18, -0.96, -0.2],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_basis_euler_deg": [101.58, 9.0, -8.76],
    "solved_elbow_pos": [0.415, -0.005, 1.251],
    "reach_m": 0.426,
    "bend_deg": 84.4
  },
  "right_hand": {
    "ctrl_bone": "CTRL_IK_Hand_R",
    "pos": [-0.15, -0.28, 1.22],
    "pole": [-0.58, 0.26, 0.92],
    "grip": "open",
    "finger_preset_resolved": "open_flat",
    "palm_dir": [0.25, -0.45, 0.85],
    "palm_in": [0.22, -0.88, -0.42],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_basis_euler_deg": [120.48, 7.03, 17.31],
    "solved_elbow_pos": [-0.27, -0.02, 1.189],
    "reach_m": 0.469,
    "bend_deg": 70.7
  },
  "prop": null,
  "weapon": null,
  "cam": {"loc": [0.55, -5.65, 1.04], "target": [0.0, 0.0, 0.95], "lens": 50.0}
}
```
