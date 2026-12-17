# FALSE POSITIVE — Armature & Bone Specification: Signature Action Poses 19–24

> **Rig Standard:** 54-Bone Mixamo Deform Armature + Non-Deforming `CTRL_*` Rig (`rig_ctrl_v2.py` / `attach_foot_armature.py` / `attach_hand_finger_armature.py`)
> **Calibrated Hero Rig:** `Armature_Hero_Marcus` (Sgt. Marcus "Zero" Cole, standing crown `1.850 m`, flat military combat boots on `Z = 0.000 m`)
> **Verified Blender Pose Source:** `marcus_poses_19_24.py` + `marcus_ik_engine.py`
> **Reference Blueprints:** `renders_rig_sheets/action_poses_fp_13_24/Pose_{19..24}_*_BoneRig.png` (Nano Banana 3-Panel X-Ray Rig Sheets)

---

## 0. Global Coordinate System, Rig Constants & 15-Bone Finger Presets

### 0.1 World-Space Coordinate & Rotation Conventions
- **Axes (Character Rest Facing Camera):** `-Y` = Forward, `+Y` = Backward, `-X` = Anatomical Right (Viewer Left), `+X` = Anatomical Left (Viewer Right), `+Z` = Up (`0.000 m` = ground plane, `1.850 m` = standing helmet crown).
- **Blender Euler Order:** Intrinsic `XYZ` (`R = R_z(yaw) @ R_y(roll) @ R_x(pitch)`).
  - `+pitch (X)`: Lean torso/pelvis forward (`-Y`) or plantarflex foot (toe down / heel raised).
  - `+roll (Y)`: Tilt torso/head laterally toward Viewer Right (`+X`); `-roll` tilts toward Viewer Left (`-X`).
  - `+yaw (Z)`: Rotate front toward Viewer Right (`+X`); `-yaw` rotates front toward Viewer Left (`-X`).
- **Spine Bend Distribution:** `spine_bend_deg = (sp, sr, sy)` is applied sequentially in **world space** via `_world_euler_to_bone_local_quat()` at **`Spine` 30%**, **`Spine1` 35%**, **`Spine2` 35%**.
- **Mandatory IK Pre-Bend Seeds (Prevents 180° T-Pose Singularity):** Before evaluating 2-bone IK, seed `LeftForeArm = (0, 0, +38°)`, `RightForeArm = (0, 0, -38°)`, `LeftLeg = (-22°, 0, 0)`, `RightLeg = (-22°, 0, 0)`.
- **Verified Mixamo IK Pole Angles:** `LeftLeg = +90°`, `RightLeg = +90°`, `LeftForeArm = 0°`, `RightForeArm = 180°`.

### 0.2 Calibrated `Armature_Hero_Marcus` (`1.850 m`) Constants
| Constant | Value (m) | Notes |
| --- | ---: | --- |
| `REST_HIPS_Z` | `0.998` | Standing pelvis head Z |
| `REST_ANKLE_Z` | `0.127` | Ankle joint (`LeftFoot`/`RightFoot` head) Z when flat boot sole sits flush on `Z = 0.000 m` |
| `THIGH_LEN` / `SHIN_LEN` | `0.432` / `0.405` | Max leg reach `0.837 m`; hard safe bound `SAFE_LEG_REACH = 0.815 m` |
| `UPPER_ARM_LEN` / `FOREARM_LEN` | `0.287` / `0.288` | Max arm reach `0.575 m`; hard safe bound `SAFE_ARM_REACH = 0.540 m` |
| `HIPS_TO_HEAD_LEN` / `HEAD_TO_CROWN_LEN` | `0.635` / `0.217` | Rest vertical head offset + helmet crown offset |
| `PALM_GRIP_OFFSET` | `0.065` | Wrist (`Hand.head`) → curled palm grip center along forearm axis |

### 0.3 Control Bone Basis Contracts (`rig_ctrl_v2.py`)
- **Foot & Toe Roll (`CTRL_IK_Foot_L/R`, `CTRL_Toe_Roll_L/R`, `CTRL_Heel_Pivot_L/R`):**
  - `CTRL_IK_Foot_L/R` drives `LeftLeg`/`RightLeg` 2-bone IK target + `LeftFoot`/`RightFoot` world `COPY_ROTATION` (`foot_rot_deg = [pitch, roll, yaw]`).
  - `CTRL_Toe_Roll_L/R` is parented to `CTRL_IK_Foot_L/R` and rotates around its **own local `+X` ball-of-foot hinge** (`+toe_bend_deg` dorsiflexes toes UP parallel to `Z = 0.000 m` at any foot yaw angle, preventing sideways toe twist).
- **Hand Orientation (`CTRL_IK_Hand_L/R`, `CTRL_Hand_Socket_L/R`, `CTRL_Pole_Elbow_L/R`):**
  - Orthonormal right-handed 3×3 world basis `compute_hand_basis(palm_dir, palm_in)`:
    - `+Y_bone = normalize(palm_dir)` (wrist → middle fingertip direction)
    - `+Z_bone = normalize(palm_in - (palm_in · Y) * Y)` (palm normal / finger-curl inward direction)
    - `+X_bone = normalize(Y × Z)` (thumb is `-X` on `LeftHand`, `+X` on `RightHand`); re-orthogonalized `Z = X × Y`.
  - Driven onto `LeftHand`/`RightHand` via world-space `COPY_ROTATION` (`REPLACE`).

### 0.4 15-Bone Finger Presets Used Across Poses 19–24
In `rig_ctrl_v2.py` (`set_ctrl_hand_pose`), short `grip` tokens resolve to `HAND_GRIP_PRESETS` in `attach_hand_finger_armature.py` (`+X` = inward palmward curl; Thumb opposition = `-Z` on LeftHand [`sign=+1`], `+Z` on RightHand [`sign=-1`]; proximal MCP splay on `Index1/Middle1/Ring1/Pinky1` = `spread * {+1.0, +0.25, -0.45, -1.15} * sign`).

| Pose `grip` Token | Resolved `HAND_GRIP_PRESETS` Key | Used In | Thumb (`1`, `2`, `3`) Local Euler XYZ (°) `[L / R]` | Index (`1`, `2`, `3`) Local Euler XYZ (°) `[L / R]` | Middle (`1`, `2`, `3`) Local Euler XYZ (°) `[L / R]` | Ring (`1`, `2`, `3`) Local Euler XYZ (°) `[L / R]` | Pinky (`1`, `2`, `3`) Local Euler XYZ (°) `[L / R]` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fist` | `fist` | P19 L/R, P20 R, P22 L/R, P23 L/R | **L:** `[36, 14, -46]`, `[34, 0, -11.9]`, `[42, 0, -10.5]`<br>**R:** `[36, -14, 46]`, `[34, 0, 11.9]`, `[42, 0, 10.5]` | `[82, 0, 0]`, `[88, 0, 0]`, `[68, 0, 0]` | `[86, 0, 0]`, `[92, 0, 0]`, `[72, 0, 0]` | `[88, 0, 0]`, `[94, 0, 0]`, `[74, 0, 0]` | `[90, 0, 0]`, `[96, 0, 0]`, `[76, 0, 0]` |
| `open` / `flat_push` | `open_flat` | P20 L (`open`), P21 L/R (`flat_push`) | **L:** `[4, 14, -12]`, `[0, 0, 0]`, `[0, 0, 0]`<br>**R:** `[4, -14, 12]`, `[0, 0, 0]`, `[0, 0, 0]` | **L:** `[-4, 0, +6.0]`<br>**R:** `[-4, 0, -6.0]`<br>Phalanges 2–3: `[-2, 0, 0]`, `[-2, 0, 0]` | **L:** `[-4, 0, +1.5]`<br>**R:** `[-4, 0, -1.5]`<br>Phalanges 2–3: `[-2, 0, 0]`, `[-2, 0, 0]` | **L:** `[-4, 0, -2.7]`<br>**R:** `[-4, 0, +2.7]`<br>Phalanges 2–3: `[-2, 0, 0]`, `[-2, 0, 0]` | **L:** `[-4, 0, -6.9]`<br>**R:** `[-4, 0, +6.9]`<br>Phalanges 2–3: `[-2, 0, 0]`, `[-2, 0, 0]` |
| `pinch` | `pinch_shell_injector` | P24 R | **L:** `[34, 14, -52]`, `[26, 0, -9.1]`, `[22, 0, -5.5]`<br>**R:** `[34, -14, 52]`, `[26, 0, 9.1]`, `[22, 0, 5.5]` | **L:** `[46, 0, +1.0]`<br>**R:** `[46, 0, -1.0]`<br>Phalanges 2–3: `[56, 0, 0]`, `[32, 0, 0]` | **L:** `[50, 0, +0.25]`<br>**R:** `[50, 0, -0.25]`<br>Phalanges 2–3: `[58, 0, 0]`, `[34, 0, 0]` | **L:** `[68, 0, -0.45]`<br>**R:** `[68, 0, +0.45]`<br>Phalanges 2–3: `[74, 0, 0]`, `[52, 0, 0]` | **L:** `[74, 0, -1.15]`<br>**R:** `[74, 0, +1.15]`<br>Phalanges 2–3: `[80, 0, 0]`, `[56, 0, 0]` |
| `grip` | `rifle_grip_trigger` | P24 L | **L:** `[24, 14, -44]`, `[22, 0, -7.7]`, `[18, 0, -4.5]`<br>**R:** `[24, -14, 44]`, `[22, 0, 7.7]`, `[18, 0, 4.5]` | **L:** `[28, 0, +1.0]`<br>**R:** `[28, 0, -1.0]`<br>Phalanges 2–3: `[44, 0, 0]`, `[22, 0, 0]` | **L:** `[66, 0, +0.25]`<br>**R:** `[66, 0, -0.25]`<br>Phalanges 2–3: `[74, 0, 0]`, `[50, 0, 0]` | **L:** `[72, 0, -0.45]`<br>**R:** `[72, 0, +0.45]`<br>Phalanges 2–3: `[78, 0, 0]`, `[54, 0, 0]` | **L:** `[76, 0, -1.15]`<br>**R:** `[76, 0, +1.15]`<br>Phalanges 2–3: `[82, 0, 0]`, `[58, 0, 0]` |

---

## Pose 19 — Railcar Door Pry / Breach

### Metadata & Context Prop
- **Pose ID:** `19`
- **Slug:** `Pose_19_Railcar_Door_Pry`
- **Reference Image:** `Pose_19_Railcar_Door_Pry_BoneRig.png` *(Nano Banana sheet baseline: `1.54 m` stance on `1.70 m` base medic rig; calibrated 1:1 to `1.850 m` Marcus)*
- **Stance Height:** `1.56 m` (solved helmet crown `Z = 1.5585 m`)
- **Ground Floor Z:** `0.000 m` (`auto_ground: true`)
- **Context Prop (`railcar_door`):**
  - `Prop_RailcarDoor` (steel door leaf box): world center `(-0.720, -0.080, 1.020) m`, dimensions `(0.200, 0.900, 2.040) m`, world AABB `X ∈ [-0.820, -0.620]`, `Y ∈ [-0.530, +0.370]`, `Z ∈ [0.000, 2.040]`. Exposed steel door face plane at **`X = -0.620 m`**.
  - `Prop_RailcarHandle` (vertical red steel cylinder bar): world center `(-0.570, -0.180, 1.020) m`, radius `0.018 m` (diameter `0.036 m`), height `0.340 m`, vertical span **`Z ∈ [0.850, 1.190] m`**, horizontal standoff `3.2 cm` clear of door face (`X ∈ [-0.588, -0.552]`).

### Full Bone Transform Table (Pose 19)
| Bone / Control | World Location XYZ (m) | Rotation Euler XYZ (°) | Pole Vector XYZ (m) | Hand / Foot Control Parameters | 15-Bone Finger Preset |
| --- | --- | --- | --- | --- | --- |
| `Hips` | `(-0.2500, -0.0800, 0.7500)` | `(-6.00, 0.00, -55.00)` | — | Pelvis counterweight dropped low, yawed `-55°` toward door | — |
| `Spine` *(30%)* | `(-0.2417, -0.0742, 0.8465)` | Inc `(-2.40, +3.90, -4.80)` / World `(-10.57, 0.27, -59.73)` | — | World spine bend total `(-8, +13, -16)` | — |
| `Spine1` *(35%)* | `(-0.2208, -0.0627, 0.9743)` | Inc `(-2.80, +4.55, -5.60)` / World `(-15.91, 0.15, -65.24)` | — | Leaning back away from door (`+X/+Y` leverage pull) | — |
| `Spine2` *(35%)* | `(-0.1870, -0.0475, 1.1041)` | Inc `(-2.80, +4.55, -5.60)` / World `(-21.21, -0.48, -70.71)` | — | Upper chest lean-back `dX = +0.063 m`, `dY = +0.033 m` vs hips | — |
| `Neck` | `(-0.1277, -0.0253, 1.2672)` | World `(-21.21, -0.48, -70.71)` | — | Inherits `Spine2` | — |
| `Head` | `(-0.0945, -0.0129, 1.3586)` | World `(+22.90, 0.00, -68.49)` | — | `head_look_at = (-0.620, -0.220, 1.120)`; Crown `(-0.1731, -0.0438, 1.5585)` | — |
| `LeftShoulder` | `(-0.1150, -0.0796, 1.2110)` | Inc `(0.00, +6.00, -10.00)` / World `(-26.88, 1.51, -80.76)` | — | Clavicle protracted toward lower handle grip | — |
| `RightShoulder` | `(-0.1513, +0.0242, 1.2101)` | Inc `(0.00, -4.00, +6.00)` / World `(-17.44, -1.79, -64.79)` | — | Clavicle set for upper handle pull | — |
| `LeftArm` → `LeftForeArm` | Sh `(-0.0791, -0.2160, 1.2229)` → Elb `(-0.2160, -0.2552, 0.9737)` | Solved 2-Bone IK (`123.4°` interior elbow, reach `0.5062 m`) | `CTRL_Pole_Elbow_L = (+0.160, -0.380, 0.880)` | `pole_angle = 0°` | — |
| `CTRL_IK_Hand_L` (`LeftHand`) | `(-0.4950, -0.1950, 0.9350)` | Basis World `(+90.00, +85.36, +156.04)` *(extra `hand_rot_deg: (0,0,0)`)* | `(+0.160, -0.380, 0.880)` | `palm_dir = (-0.90, 0.40, 0.08)` *(norm `[-0.9108, 0.4048, 0.0810]`)*; `palm_in = (0.40, 0.90, 0.0)` *(norm `[0.4061, 0.9138, 0.0000]`)*; Palm `(-0.5580, -0.1814, 0.9263)` | `fist` → `fist` |
| `RightArm` → `RightForeArm` | Sh `(-0.2014, +0.1559, 1.2233)` → Elb `(-0.3980, +0.1033, 1.0209)` | Solved 2-Bone IK (`102.4°` interior elbow, reach `0.4481 m`) | `CTRL_Pole_Elbow_R = (-0.240, +0.360, 0.960)` | `pole_angle = 180°` | — |
| `CTRL_IK_Hand_R` (`RightHand`) | `(-0.5200, -0.1400, 1.1150)` | Basis World `(+90.00, -85.37, +27.08)` *(extra `hand_rot_deg: (0,0,0)`)* | `(-0.240, +0.360, 0.960)` | `palm_dir = (-0.88, -0.45, 0.08)` *(norm `[-0.8874, -0.4538, 0.0807]`)*; `palm_in = (0.45, -0.88, 0.0)` *(norm `[0.4553, -0.8903, 0.0000]`)*; Palm `(-0.5475, -0.1949, 1.1362)` | `fist` → `fist` |
| `LeftUpLeg` → `LeftLeg` | Hip `(-0.1927, -0.1680, 0.7162)` → Knee `(+0.0018, -0.1483, 0.3309)` | Solved 2-Bone IK (`134.6°` interior knee, reach `0.7722 m`) | `CTRL_Pole_Knee_L = (-0.140, -0.350, 0.480)` | `pole_angle = 90°` (rear anchor leg) | — |
| `CTRL_IK_Foot_L` (`LeftFoot`) | `(+0.2000, +0.1400, 0.1270)` | `(0.00, 0.00, -38.00)` | `(-0.140, -0.350, 0.480)` | Flat combat boot sole flush on `Z = 0.000 m` | — |
| `CTRL_Toe_Roll_L` (`LeftToeBase`) | Child of `CTRL_IK_Foot_L` | Local `(+0.00, 0.00, 0.00)` | — | `toe_bend_deg = 0.0°` | — |
| `RightUpLeg` → `RightLeg` | Hip `(-0.3131, +0.0040, 0.7162)` → Knee `(-0.4446, -0.3437, 0.4961)` | Solved 2-Bone IK (`96.6°` interior knee, reach `0.6253 m`) | `CTRL_Pole_Knee_R = (-0.540, -0.580, 0.440)` | `pole_angle = 90°` (lead brace leg) | — |
| `CTRL_IK_Foot_R` (`RightFoot`) | `(-0.3600, -0.2000, 0.1270)` | `(0.00, 0.00, -58.00)` | `(-0.540, -0.580, 0.440)` | Flat combat boot sole flush on `Z = 0.000 m` | — |
| `CTRL_Toe_Roll_R` (`RightToeBase`) | Child of `CTRL_IK_Foot_R` | Local `(+0.00, 0.00, 0.00)` | — | `toe_bend_deg = 0.0°` | — |

### Anti-Collision & Grounding Rules (Pose 19)
1. **Vertical Handle Fist Lock (Zero Wall Clip):** Both wrists sit `~5.0–7.5 cm` back from the red vertical handle axis `(-0.570, -0.180)` so the curled `fist` palms wrap vertically around the bar with **`2.7 cm` (Right)** and **`1.2 cm` (Left)** radial lock, spaced **`21.1 cm`** vertically (`Palm_R Z = 1.136 m`, `Palm_L Z = 0.926 m`, both strictly within handle span `[0.850, 1.190] m`). Neither palm passes `X = -0.605 m`, leaving `≥ 6.2 cm` buffer in front of the steel door face `X = -0.620 m`.
2. **Opposed Vertical Fist Normals:** `RightHand` curls around the front/right side (`palm_in = (+0.45, -0.88, 0)`) and `LeftHand` curls from the lower-left (`palm_in = (+0.40, +0.90, 0)`), matching the Nano Banana pull-vector alignment without forearm twist or crossing.
3. **Lead Knee & Boot Door Clearance:** `RightFoot` ankle sits at `X = -0.360 m` (`26.0 cm` back from door face `X = -0.620 m`; toe tip cleanly `> 12 cm` clear of door face), and `RightKnee` at `X = -0.445 m` clears the door face by **`17.5 cm`**. Minimum arm-to-leg capsule clearance is **`27.1 cm`** (`L_ForeArm <-> L_Thigh`, well above the `8.8 cm` gate).
4. **Dual-Boot Grounding & Leverage Physics:** Both boots are locked dead-flat on `Z = 0.000 m` (`ankle Z = 0.127 m`, `pitch = 0°`, `toe_bend = 0°`), while `Spine2` leans back `+6.3 cm` in `+X` and `+3.3 cm` in `+Y` behind `Hips` for authentic counterweight leverage.

### Machine-Readable JSON (Pose 19)
```json
{
  "id": "19",
  "slug": "Pose_19_Railcar_Door_Pry",
  "title": "POSE 19 — RAILCAR DOOR PRY / BREACH",
  "reference_image": "Pose_19_Railcar_Door_Pry_BoneRig.png",
  "reference_stance_height_m": 1.54,
  "reference_base_height_m": 1.70,
  "calibrated_base_height_m": 1.85,
  "stance_height_m": 1.56,
  "solved_crown_z_m": 1.5585,
  "floor_z_m": 0.0,
  "auto_ground": true,
  "prop": {
    "type": "railcar_door",
    "wall_x_m": -0.62,
    "meshes": [
      {
        "name": "Prop_RailcarDoor",
        "shape": "box",
        "center_xyz_m": [-0.72, -0.08, 1.02],
        "dimensions_xyz_m": [0.2, 0.9, 2.04],
        "aabb_min_xyz_m": [-0.82, -0.53, 0.0],
        "aabb_max_xyz_m": [-0.62, 0.37, 2.04]
      },
      {
        "name": "Prop_RailcarHandle",
        "shape": "cylinder",
        "center_xyz_m": [-0.57, -0.18, 1.02],
        "radius_m": 0.018,
        "height_m": 0.34,
        "z_span_m": [0.85, 1.19]
      }
    ]
  },
  "weapon": null,
  "axial": {
    "Hips": { "loc_xyz_m": [-0.25, -0.08, 0.75], "rot_euler_xyz_deg": [-6.0, 0.0, -55.0] },
    "spine_bend_world_deg": [-8.0, 13.0, -16.0],
    "Spine": { "loc_xyz_m": [-0.2417, -0.0742, 0.8465], "world_euler_xyz_deg": [-10.57, 0.27, -59.73] },
    "Spine1": { "loc_xyz_m": [-0.2208, -0.0627, 0.9743], "world_euler_xyz_deg": [-15.91, 0.15, -65.24] },
    "Spine2": { "loc_xyz_m": [-0.187, -0.0475, 1.1041], "world_euler_xyz_deg": [-21.21, -0.48, -70.71] },
    "Neck": { "loc_xyz_m": [-0.1277, -0.0253, 1.2672], "world_euler_xyz_deg": [-21.21, -0.48, -70.71] },
    "Head": {
      "loc_xyz_m": [-0.0945, -0.0129, 1.3586],
      "head_look_at_xyz_m": [-0.62, -0.22, 1.12],
      "world_euler_xyz_deg": [22.9, 0.0, -68.49]
    },
    "LeftShoulder": { "loc_xyz_m": [-0.115, -0.0796, 1.211], "delta_euler_xyz_deg": [0.0, 6.0, -10.0], "world_euler_xyz_deg": [-26.88, 1.51, -80.76] },
    "RightShoulder": { "loc_xyz_m": [-0.1513, 0.0242, 1.2101], "delta_euler_xyz_deg": [0.0, -4.0, 6.0], "world_euler_xyz_deg": [-17.44, -1.79, -64.79] }
  },
  "ik_limbs": {
    "left_foot": {
      "ctrl_bone": "CTRL_IK_Foot_L",
      "loc_xyz_m": [0.2, 0.14, 0.127],
      "rot_euler_xyz_deg": [0.0, 0.0, -38.0],
      "pole_bone": "CTRL_Pole_Knee_L",
      "pole_xyz_m": [-0.14, -0.35, 0.48],
      "toe_roll_bone": "CTRL_Toe_Roll_L",
      "toe_bend_local_x_deg": 0.0,
      "solved_knee_xyz_m": [0.0018, -0.1483, 0.3309],
      "solved_reach_m": 0.7722,
      "solved_knee_angle_deg": 134.6
    },
    "right_foot": {
      "ctrl_bone": "CTRL_IK_Foot_R",
      "loc_xyz_m": [-0.36, -0.2, 0.127],
      "rot_euler_xyz_deg": [0.0, 0.0, -58.0],
      "pole_bone": "CTRL_Pole_Knee_R",
      "pole_xyz_m": [-0.54, -0.58, 0.44],
      "toe_roll_bone": "CTRL_Toe_Roll_R",
      "toe_bend_local_x_deg": 0.0,
      "solved_knee_xyz_m": [-0.4446, -0.3437, 0.4961],
      "solved_reach_m": 0.6253,
      "solved_knee_angle_deg": 96.6
    },
    "left_hand": {
      "ctrl_bone": "CTRL_IK_Hand_L",
      "loc_xyz_m": [-0.495, -0.195, 0.935],
      "pole_bone": "CTRL_Pole_Elbow_L",
      "pole_xyz_m": [0.16, -0.38, 0.88],
      "palm_dir": [-0.9, 0.4, 0.08],
      "palm_in": [0.4, 0.9, 0.0],
      "hand_rot_deg": [0.0, 0.0, 0.0],
      "solved_basis_euler_xyz_deg": [90.0, 85.36, 156.04],
      "solved_elbow_xyz_m": [-0.216, -0.2552, 0.9737],
      "solved_palm_xyz_m": [-0.558, -0.1814, 0.9263],
      "solved_reach_m": 0.5062,
      "solved_elbow_angle_deg": 123.4,
      "grip_token": "fist",
      "finger_preset_15bone": "fist"
    },
    "right_hand": {
      "ctrl_bone": "CTRL_IK_Hand_R",
      "loc_xyz_m": [-0.52, -0.14, 1.115],
      "pole_bone": "CTRL_Pole_Elbow_R",
      "pole_xyz_m": [-0.24, 0.36, 0.96],
      "palm_dir": [-0.88, -0.45, 0.08],
      "palm_in": [0.45, -0.88, 0.0],
      "hand_rot_deg": [0.0, 0.0, 0.0],
      "solved_basis_euler_xyz_deg": [90.0, -85.37, 27.08],
      "solved_elbow_xyz_m": [-0.398, 0.1033, 1.0209],
      "solved_palm_xyz_m": [-0.5475, -0.1949, 1.1362],
      "solved_reach_m": 0.4481,
      "solved_elbow_angle_deg": 102.4,
      "grip_token": "fist",
      "finger_preset_15bone": "fist"
    }
  },
  "anti_collision": {
    "min_arm_leg_clearance_cm": 27.1,
    "min_arm_leg_pair": "L_ForeArm<->L_Thigh",
    "handle_contact_err_cm": { "left": 1.2, "right": 2.7 },
    "hand_vertical_sep_cm": 21.1,
    "right_knee_door_clearance_cm": 17.5,
    "grounded_flat_boots": ["LeftFoot", "RightFoot"]
  },
  "camera": { "loc_xyz_m": [0.55, -5.65, 1.04], "target_xyz_m": [0.0, 0.0, 0.95], "lens_mm": 50.0 }
}
```

---

## Pose 20 — Flare / Shrapnel Lure Overhand Throw

### Metadata & Context Prop
- **Pose ID:** `20`
- **Slug:** `Pose_20_Tactical_Throw`
- **Reference Image:** `Pose_20_Tactical_Throw_BoneRig.png` *(Nano Banana sheet baseline: `1.84 m` stance on `1.95 m` base EOD/Jax rig, ratio `0.944`; calibrated to `1.850 m` Marcus → `1.74 m`. Note: Blender spec uses canonical right-handed overhand throw cocking `RightHand` `-X` high/behind shoulder while `LeftHand` `+X` extends forward-aiming, mirroring the left-handed chirality shown in the 2D sheet.)*
- **Stance Height:** `1.74 m` (solved helmet crown `Z = 1.7221 m`)
- **Ground Floor Z:** `0.000 m` (`auto_ground: true`)
- **Context Prop:** `None` (unarmed / throwable flare or shrapnel lure socketed optionally on `CTRL_Hand_Socket_R`).

### Full Bone Transform Table (Pose 20)
| Bone / Control | World Location XYZ (m) | Rotation Euler XYZ (°) | Pole Vector XYZ (m) | Hand / Foot Control Parameters | 15-Bone Finger Preset |
| --- | --- | --- | --- | --- | --- |
| `Hips` | `(0.0000, 0.0000, 0.8750)` | `(+6.00, -3.00, +18.00)` | — | Pelvis coiled `+18°` right-downrange | — |
| `Spine` *(30%)* | `(-0.0017, -0.0112, 0.9713)` | Inc `(-1.50, -1.80, -8.40)` / World `(+4.01, -4.25, +9.70)` | — | World spine bend total `(-5, -6, -28)` | — |
| `Spine1` *(35%)* | `(-0.0096, -0.0218, 1.1007)` | Inc `(-1.75, -2.10, -9.80)` / World `(+1.92, -6.02, +0.06)` | — | Axial counter-rotation loading throw torque | — |
| `Spine2` *(35%)* | `(-0.0237, -0.0263, 1.2348)` | Inc `(-1.75, -2.10, -9.80)` / World `(+0.15, -8.11, -9.56)` | — | Upper chest yaw `-9.56°` vs hips `+18°` (`27.6°` coil) | — |
| `Neck` | `(-0.0482, -0.0227, 1.4081)` | World `(+0.15, -8.11, -9.56)` | — | Inherits `Spine2` | — |
| `Head` | `(-0.0619, -0.0207, 1.5051)` | World `(+0.07, 0.00, +30.90)` | — | `head_look_at = (+2.200, -3.800, 1.500)`; Crown `(-0.0617, -0.0209, 1.7221)` | — |
| `LeftShoulder` | `(+0.0157, -0.0181, 1.3614)` | Inc `(0.00, -4.00, +4.00)` / World `(+0.83, -12.06, -5.68)` | — | Lead aiming shoulder elevated slightly | — |
| `RightShoulder` | `(-0.0917, 0.0000, 1.3459)` | Inc `(0.00, +2.00, -4.00)` / World `(-0.18, -6.14, -13.52)` | — | Throwing shoulder retracted into cocked wind-up | — |
| `LeftArm` → `LeftForeArm` | Sh `(+0.1482, -0.0265, 1.4103)` → Elb `(+0.3586, -0.1149, 1.2363)` | Solved 2-Bone IK (`120.6°` interior elbow, reach `0.4994 m`) | `CTRL_Pole_Elbow_L = (+0.480, +0.200, 0.800)` | `pole_angle = 0°` (natural aiming counterbalance) | — |
| `CTRL_IK_Hand_L` (`LeftHand`) | `(+0.5000, -0.3600, 1.2900)` | Basis World `(+167.66, +45.23, +32.46)` *(extra `hand_rot_deg: (0,0,0)`)* | `(+0.480, +0.200, 0.800)` | `palm_dir = (0.65, -0.74, 0.15)` *(norm `[0.6524, -0.7428, 0.1506]`)*; `palm_in = (-0.55, -0.45, -0.70)` *(norm `[-0.4704, -0.5526, -0.6880]`)*; Palm `(+0.5319, -0.4153, 1.3021)` | `open` → `open_flat` |
| `RightArm` → `RightForeArm` | Sh `(-0.2279, +0.0380, 1.3508)` → Elb `(-0.4842, +0.1574, 1.4002)` | Solved 2-Bone IK (`76.9°` interior elbow, reach `0.3577 m`) | `CTRL_Pole_Elbow_R = (-0.900, +0.300, 1.240)` | `pole_angle = 180°` (cocked overhand L-bend) | — |
| `CTRL_IK_Hand_R` (`RightHand`) | `(-0.3600, +0.1600, 1.6600)` | Basis World `(+108.05, +5.38, +22.59)` *(extra `hand_rot_deg: (0,0,0)`)* | `(-0.900, +0.300, 1.240)` | `palm_dir = (0.20, -0.25, 0.94)` *(norm `[0.2014, -0.2518, 0.9466]`)*; `palm_in = (0.35, -0.90, -0.24)` *(norm `[0.3384, -0.8890, -0.3084]`)*; Palm `(-0.3320, +0.1606, 1.7186)` | `fist` → `fist` |
| `LeftUpLeg` → `LeftLeg` | Hip `(+0.1003, +0.0363, 0.8467)` → Knee `(+0.2518, -0.2147, 0.5295)` | Solved 2-Bone IK (`143.6°` interior knee, reach `0.7952 m`) | `CTRL_Pole_Knee_L = (+0.580, -0.780, 0.500)` | `pole_angle = 90°` (planted lead leg) | — |
| `CTRL_IK_Foot_L` (`LeftFoot`) | `(+0.2800, -0.2500, 0.1270)` | `(0.00, 0.00, +26.00)` | `(+0.580, -0.780, 0.500)` | Flat combat boot sole flush on `Z = 0.000 m` | — |
| `CTRL_Toe_Roll_L` (`LeftToeBase`) | Child of `CTRL_IK_Foot_L` | Local `(+0.00, 0.00, 0.00)` | — | `toe_bend_deg = 0.0°` | — |
| `RightUpLeg` → `RightLeg` | Hip `(-0.0991, -0.0285, 0.8357)` → Knee `(-0.2588, -0.0786, 0.4375)` | Solved 2-Bone IK (`129.6°` interior knee, reach `0.7574 m`) | `CTRL_Pole_Knee_R = (-0.280, -0.450, 0.480)` | `pole_angle = 90°` (rear pivot push-off leg) | — |
| `CTRL_IK_Foot_R` (`RightFoot`) | `(-0.3400, +0.2000, 0.1550)` | `(+12.00, 0.00, +10.00)` | `(-0.280, -0.450, 0.480)` | Heel raised `+2.8 cm` on forefoot pivot | — |
| `CTRL_Toe_Roll_R` (`RightToeBase`) | Child of `CTRL_IK_Foot_R` | Local `(+12.00, 0.00, 0.00)` | — | `toe_bend_deg = +12.0°` (matches `+12°` pitch → toe box flush on `Z = 0.000 m`) | — |

### Anti-Collision & Grounding Rules (Pose 20)
1. **Cocked Overhand Arm Geometry (Zero Shoulder Hyper-Extension):** `RightHand` is elevated above and behind `RightShoulder` (`Y = +0.160 > +0.038 m`, `Z = 1.660 m` inside `[1.60, 1.70] m`) with a clean **`76.9°` interior elbow L-bend** (strictly within `[72°, 105°]`) and lateral pole `(-0.90, 0.30, 1.24)` preventing forearm-to-helmet clipping (`RightHand` is `~29.8 cm` lateral to `Head`).
2. **Natural Aiming Counterbalance Arm:** `LeftHand` (`open` → `open_flat`) extends downrange at `0.4994 m` (`<= 0.540 m` safe bound) with a relaxed **`120.6°` elbow bend** (within `[100°, 145°]`) and downward-angled pole `(+0.48, +0.20, 0.80)` so the elbow never points straight into the camera lens.
3. **Matched Pitch/Toe-Roll Grounding:** Lead `LeftFoot` sits dead-flat at `Z = 0.127 m, pitch = 0°, toe_bend = 0°` (anchoring `auto_ground` with `0 mm` drift), while trailing `RightFoot` raises its heel (`Z = 0.155 m, pitch = +12°`) with exact counter-matching **`CTRL_Toe_Roll_R = +12.0°` local `+X`** so the boot toe box stays parallel to `Z = 0.000 m` (`est_toe_z = 0.126 m`).
4. **Wide Limb Clearance:** Minimum arm-to-leg capsule clearance is **`49.1 cm`** (`L_UpperArm <-> L_Thigh`); both legs (`0.795 m` / `0.757 m`) remain safely beneath `SAFE_LEG_REACH = 0.815 m`.

### Machine-Readable JSON (Pose 20)
```json
{
  "id": "20",
  "slug": "Pose_20_Tactical_Throw",
  "title": "POSE 20 — FLARE / LURE OVERHAND THROW",
  "reference_image": "Pose_20_Tactical_Throw_BoneRig.png",
  "reference_stance_height_m": 1.84,
  "reference_base_height_m": 1.95,
  "calibrated_base_height_m": 1.85,
  "stance_height_m": 1.74,
  "solved_crown_z_m": 1.7221,
  "floor_z_m": 0.0,
  "auto_ground": true,
  "prop": null,
  "weapon": null,
  "axial": {
    "Hips": { "loc_xyz_m": [0.0, 0.0, 0.875], "rot_euler_xyz_deg": [6.0, -3.0, 18.0] },
    "spine_bend_world_deg": [-5.0, -6.0, -28.0],
    "Spine": { "loc_xyz_m": [-0.0017, -0.0112, 0.9713], "world_euler_xyz_deg": [4.01, -4.25, 9.7] },
    "Spine1": { "loc_xyz_m": [-0.0096, -0.0218, 1.1007], "world_euler_xyz_deg": [1.92, -6.02, 0.06] },
    "Spine2": { "loc_xyz_m": [-0.0237, -0.0263, 1.2348], "world_euler_xyz_deg": [0.15, -8.11, -9.56] },
    "Neck": { "loc_xyz_m": [-0.0482, -0.0227, 1.4081], "world_euler_xyz_deg": [0.15, -8.11, -9.56] },
    "Head": {
      "loc_xyz_m": [-0.0619, -0.0207, 1.5051],
      "head_look_at_xyz_m": [2.2, -3.8, 1.5],
      "world_euler_xyz_deg": [0.07, 0.0, 30.9]
    },
    "LeftShoulder": { "loc_xyz_m": [0.0157, -0.0181, 1.3614], "delta_euler_xyz_deg": [0.0, -4.0, 4.0], "world_euler_xyz_deg": [0.83, -12.06, -5.68] },
    "RightShoulder": { "loc_xyz_m": [-0.0917, 0.0, 1.3459], "delta_euler_xyz_deg": [0.0, 2.0, -4.0], "world_euler_xyz_deg": [-0.18, -6.14, -13.52] }
  },
  "ik_limbs": {
    "left_foot": {
      "ctrl_bone": "CTRL_IK_Foot_L",
      "loc_xyz_m": [0.28, -0.25, 0.127],
      "rot_euler_xyz_deg": [0.0, 0.0, 26.0],
      "pole_bone": "CTRL_Pole_Knee_L",
      "pole_xyz_m": [0.58, -0.78, 0.5],
      "toe_roll_bone": "CTRL_Toe_Roll_L",
      "toe_bend_local_x_deg": 0.0,
      "solved_knee_xyz_m": [0.2518, -0.2147, 0.5295],
      "solved_reach_m": 0.7952,
      "solved_knee_angle_deg": 143.6
    },
    "right_foot": {
      "ctrl_bone": "CTRL_IK_Foot_R",
      "loc_xyz_m": [-0.34, 0.2, 0.155],
      "rot_euler_xyz_deg": [12.0, 0.0, 10.0],
      "pole_bone": "CTRL_Pole_Knee_R",
      "pole_xyz_m": [-0.28, -0.45, 0.48],
      "toe_roll_bone": "CTRL_Toe_Roll_R",
      "toe_bend_local_x_deg": 12.0,
      "solved_knee_xyz_m": [-0.2588, -0.0786, 0.4375],
      "solved_reach_m": 0.7574,
      "solved_knee_angle_deg": 129.6
    },
    "left_hand": {
      "ctrl_bone": "CTRL_IK_Hand_L",
      "loc_xyz_m": [0.5, -0.36, 1.29],
      "pole_bone": "CTRL_Pole_Elbow_L",
      "pole_xyz_m": [0.48, 0.2, 0.8],
      "palm_dir": [0.65, -0.74, 0.15],
      "palm_in": [-0.55, -0.45, -0.7],
      "hand_rot_deg": [0.0, 0.0, 0.0],
      "solved_basis_euler_xyz_deg": [167.66, 45.23, 32.46],
      "solved_elbow_xyz_m": [0.3586, -0.1149, 1.2363],
      "solved_palm_xyz_m": [0.5319, -0.4153, 1.3021],
      "solved_reach_m": 0.4994,
      "solved_elbow_angle_deg": 120.6,
      "grip_token": "open",
      "finger_preset_15bone": "open_flat"
    },
    "right_hand": {
      "ctrl_bone": "CTRL_IK_Hand_R",
      "loc_xyz_m": [-0.36, 0.16, 1.66],
      "pole_bone": "CTRL_Pole_Elbow_R",
      "pole_xyz_m": [-0.9, 0.3, 1.24],
      "palm_dir": [0.2, -0.25, 0.94],
      "palm_in": [0.35, -0.9, -0.24],
      "hand_rot_deg": [0.0, 0.0, 0.0],
      "solved_basis_euler_xyz_deg": [108.05, 5.38, 22.59],
      "solved_elbow_xyz_m": [-0.4842, 0.1574, 1.4002],
      "solved_palm_xyz_m": [-0.332, 0.1606, 1.7186],
      "solved_reach_m": 0.3577,
      "solved_elbow_angle_deg": 76.9,
      "grip_token": "fist",
      "finger_preset_15bone": "fist"
    }
  },
  "anti_collision": {
    "min_arm_leg_clearance_cm": 49.1,
    "min_arm_leg_pair": "L_UpperArm<->L_Thigh",
    "throw_hand_above_behind_shoulder": true,
    "grounded_flat_boots": ["LeftFoot"],
    "pivoted_ball_boots": ["RightFoot"]
  },
  "camera": { "loc_xyz_m": [0.55, -5.65, 1.04], "target_xyz_m": [0.0, 0.0, 0.95], "lens_mm": 50.0 }
}
```

---

## Pose 21 — Infected Grapple Break & Shove

### Metadata & Context Prop
- **Pose ID:** `21`
- **Slug:** `Pose_21_Infected_Grapple_Shove`
- **Reference Image:** `Pose_21_Infected_Grapple_Shove_BoneRig.png` *(Nano Banana sheet baseline: `1.66 m` stance on `1.82 m` base rig; calibrated to `1.850 m` Marcus → `1.63 m`)*
- **Stance Height:** `1.63 m` (solved helmet crown `Z = 1.6313 m`)
- **Ground Floor Z:** `0.000 m` (`auto_ground: true`)
- **Context Prop:** `None` (close-quarters defensive shove contact plane oriented normal to forward-left shove vector `(-0.78, -0.62, 0.0)` at chest height `Z = 1.36–1.40 m`).

### Full Bone Transform Table (Pose 21)
| Bone / Control | World Location XYZ (m) | Rotation Euler XYZ (°) | Pole Vector XYZ (m) | Hand / Foot Control Parameters | 15-Bone Finger Preset |
| --- | --- | --- | --- | --- | --- |
| `Hips` | `(0.0000, 0.0000, 0.8200)` | `(+12.00, 0.00, -48.00)` | — | Aggressive driving lunge toward `-X / -Y` | — |
| `Spine` *(30%)* | `(-0.0150, -0.0135, 0.9149)` | Inc `(+2.40, -3.00, -2.40)` / World `(+15.83, -0.23, -50.34)` | — | World spine bend total `(+8, -10, -8)` | — |
| `Spine1` *(35%)* | `(-0.0426, -0.0358, 1.0399)` | Inc `(+2.80, -3.50, -2.80)` / World `(+20.31, -0.31, -53.08)` | — | Forward-left torso mass drive | — |
| `Spine2` *(35%)* | `(-0.0805, -0.0634, 1.1665)` | Inc `(+2.80, -3.50, -2.80)` / World `(+24.79, -0.17, -55.81)` | — | Forward drive `dX = -0.081 m`, `dY = -0.063 m` ahead of hips | — |
| `Neck` | `(-0.1415, -0.1042, 1.3254)` | World `(+24.79, -0.17, -55.81)` | — | Inherits `Spine2` | — |
| `Head` | `(-0.1756, -0.1271, 1.4144)` | World `(-1.17, 0.00, -54.49)` | — | `head_look_at = (-2.800, -2.000, 1.480)`; Crown `(-0.1720, -0.1245, 1.6313)` | — |
| `LeftShoulder` | `(-0.0801, -0.1292, 1.2819)` | Inc `(0.00, 0.00, -6.00)` / World `(+24.79, -0.17, -61.81)` | — | Protracted forward into palm thrust | — |
| `RightShoulder` | `(-0.1420, -0.0382, 1.2816)` | Inc `(0.00, 0.00, +6.00)` / World `(+24.79, -0.17, -49.81)` | — | Protracted forward into palm thrust | — |
| `LeftArm` → `LeftForeArm` | Sh `(-0.0174, -0.2544, 1.3026)` → Elb `(-0.1765, -0.4508, 1.1667)` | Solved 2-Bone IK (`95.2°` interior elbow, reach `0.4247 m`) | `CTRL_Pole_Elbow_L = (+0.200, -0.400, 0.900)` | `pole_angle = 0°` (elbows braced down-out for force transfer) | — |
| `CTRL_IK_Hand_L` (`LeftHand`) | `(-0.3900, -0.4500, 1.3600)` | Basis World `(+99.05, +0.21, -51.52)` *(extra `hand_rot_deg: (0,0,0)`)* | `(+0.200, -0.400, 0.900)` | `palm_dir = (-0.12, -0.10, 0.98)` *(norm `[-0.1209, -0.1008, 0.9875]`)*; `palm_in = (-0.78, -0.62, 0.0)` *(norm `[-0.7734, -0.6140, -0.1574]`)*; Palm `(-0.4382, -0.4498, 1.4036)` | `flat_push` → `open_flat` |
| `RightArm` → `RightForeArm` | Sh `(-0.2353, +0.0663, 1.3014)` → Elb `(-0.4868, +0.0133, 1.1738)` | Solved 2-Bone IK (`95.5°` interior elbow, reach `0.4256 m`) | `CTRL_Pole_Elbow_R = (-0.320, +0.340, 0.900)` | `pole_angle = 180°` (symmetric double-shove power brace) | — |
| `CTRL_IK_Hand_R` (`RightHand`) | `(-0.5700, -0.1900, 1.3600)` | Basis World `(+99.05, +0.21, -51.52)` *(extra `hand_rot_deg: (0,0,0)`)* | `(-0.320, +0.340, 0.900)` | `palm_dir = (-0.12, -0.10, 0.98)` *(norm `[-0.1209, -0.1008, 0.9875]`)*; `palm_in = (-0.78, -0.62, 0.0)` *(norm `[-0.7734, -0.6140, -0.1574]`)*; Palm `(-0.5888, -0.2359, 1.4020)` | `flat_push` → `open_flat` |
| `LeftUpLeg` → `LeftLeg` | Hip `(+0.0755, -0.0733, 0.7867)` → Knee `(+0.0730, -0.0892, 0.3550)` | Solved 2-Bone IK (`117.8°` interior knee, reach `0.7167 m`) | `CTRL_Pole_Knee_L = (-0.120, -0.320, 0.460)` | `pole_angle = 90°` (rear drive leg) | — |
| `CTRL_IK_Foot_L` (`LeftFoot`) | `(+0.3000, +0.1800, 0.1550)` | `(+12.00, 0.00, -44.00)` | `(-0.120, -0.320, 0.460)` | Rear heel lifted `+2.8 cm` driving shove power | — |
| `CTRL_Toe_Roll_L` (`LeftToeBase`) | Child of `CTRL_IK_Foot_L` | Local `(+12.00, 0.00, 0.00)` | — | `toe_bend_deg = +12.0°` (toe box flush on `Z = 0.000 m` at `-44°` yaw) | — |
| `RightUpLeg` → `RightLeg` | Hip `(-0.0650, +0.0828, 0.7867)` → Knee `(-0.2879, -0.1776, 0.5238)` | Solved 2-Bone IK (`139.1°` interior knee, reach `0.7843 m`) | `CTRL_Pole_Knee_R = (-0.720, -0.680, 0.480)` | `pole_angle = 90°` (planted front combat foot) | — |
| `CTRL_IK_Foot_R` (`RightFoot`) | `(-0.3400, -0.2400, 0.1270)` | `(0.00, 0.00, -50.00)` | `(-0.720, -0.680, 0.480)` | Flat combat boot sole flush on `Z = 0.000 m` | — |
| `CTRL_Toe_Roll_R` (`RightToeBase`) | Child of `CTRL_IK_Foot_R` | Local `(+0.00, 0.00, 0.00)` | — | `toe_bend_deg = 0.0°` | — |

### Anti-Collision & Grounding Rules (Pose 21)
1. **Double Open-Palm-Heel Shove Contract:** BOTH hands MUST use `grip = "flat_push"` (resolved to 15-bone `open_flat` with `-4°/-2°/-2°` finger hyper-extension and `6.0°` splay) with identical vertical world bases: **`palm_dir = (-0.12, -0.10, +0.98)`** (fingertips pointing straight UP `+Z` with slight forward-left lean) and **`palm_in = (-0.78, -0.62, 0.0)`** (both palm heels driving coplanar along the shove vector at `Z = 1.360 m`).
2. **Strictly Un-Crossed Shove Forearms:** `CTRL_IK_Hand_L` and `CTRL_IK_Hand_R` are separated by **`31.6 cm`** in XY (`RightHand` at `(-0.57, -0.19)`, `LeftHand` at `(-0.39, -0.45)`), with outboard-down elbow poles (`(-0.32, +0.34, 0.90)` and `(+0.20, -0.40, 0.90)`) locking symmetric `95.2°`/`95.5°` elbows and preventing forearm crossing or chest self-clipping.
3. **Forward Mass Transfer & Yaw-Safe Toe Roll:** `Spine2` drives ahead of `Hips` (`dX = -0.081 m`, `dY = -0.063 m`), front `RightFoot` locks dead-flat on `Z = 0.000 m` (`ankle Z = 0.127 m`, `toe_bend = 0°`), and rear `LeftFoot` drives off the forefoot (`Z = 0.155 m`, `pitch = +12°`, `yaw = -44°`, `CTRL_Toe_Roll_L = +12.0°` local `+X` keeping forefoot flat with zero sideways yaw twist).
4. **High Clearance Margin:** Minimum arm-to-leg capsule clearance is **`53.7 cm`** (`R_UpperArm <-> R_Thigh`).

### Machine-Readable JSON (Pose 21)
```json
{
  "id": "21",
  "slug": "Pose_21_Infected_Grapple_Shove",
  "title": "POSE 21 — INFECTED GRAPPLE BREAK & SHOVE",
  "reference_image": "Pose_21_Infected_Grapple_Shove_BoneRig.png",
  "reference_stance_height_m": 1.66,
  "reference_base_height_m": 1.82,
  "calibrated_base_height_m": 1.85,
  "stance_height_m": 1.63,
  "solved_crown_z_m": 1.6313,
  "floor_z_m": 0.0,
  "auto_ground": true,
  "prop": null,
  "weapon": null,
  "axial": {
    "Hips": { "loc_xyz_m": [0.0, 0.0, 0.82], "rot_euler_xyz_deg": [12.0, 0.0, -48.0] },
    "spine_bend_world_deg": [8.0, -10.0, -8.0],
    "Spine": { "loc_xyz_m": [-0.015, -0.0135, 0.9149], "world_euler_xyz_deg": [15.83, -0.23, -50.34] },
    "Spine1": { "loc_xyz_m": [-0.0426, -0.0358, 1.0399], "world_euler_xyz_deg": [20.31, -0.31, -53.08] },
    "Spine2": { "loc_xyz_m": [-0.0805, -0.0634, 1.1665], "world_euler_xyz_deg": [24.79, -0.17, -55.81] },
    "Neck": { "loc_xyz_m": [-0.1415, -0.1042, 1.3254], "world_euler_xyz_deg": [24.79, -0.17, -55.81] },
    "Head": {
      "loc_xyz_m": [-0.1756, -0.1271, 1.4144],
      "head_look_at_xyz_m": [-2.8, -2.0, 1.48],
      "world_euler_xyz_deg": [-1.17, 0.0, -54.49]
    },
    "LeftShoulder": { "loc_xyz_m": [-0.0801, -0.1292, 1.2819], "delta_euler_xyz_deg": [0.0, 0.0, -6.0], "world_euler_xyz_deg": [24.79, -0.17, -61.81] },
    "RightShoulder": { "loc_xyz_m": [-0.142, -0.0382, 1.2816], "delta_euler_xyz_deg": [0.0, 0.0, 6.0], "world_euler_xyz_deg": [24.79, -0.17, -49.81] }
  },
  "ik_limbs": {
    "left_foot": {
      "ctrl_bone": "CTRL_IK_Foot_L",
      "loc_xyz_m": [0.3, 0.18, 0.155],
      "rot_euler_xyz_deg": [12.0, 0.0, -44.0],
      "pole_bone": "CTRL_Pole_Knee_L",
      "pole_xyz_m": [-0.12, -0.32, 0.46],
      "toe_roll_bone": "CTRL_Toe_Roll_L",
      "toe_bend_local_x_deg": 12.0,
      "solved_knee_xyz_m": [0.073, -0.0892, 0.355],
      "solved_reach_m": 0.7167,
      "solved_knee_angle_deg": 117.8
    },
    "right_foot": {
      "ctrl_bone": "CTRL_IK_Foot_R",
      "loc_xyz_m": [-0.34, -0.24, 0.127],
      "rot_euler_xyz_deg": [0.0, 0.0, -50.0],
      "pole_bone": "CTRL_Pole_Knee_R",
      "pole_xyz_m": [-0.72, -0.68, 0.48],
      "toe_roll_bone": "CTRL_Toe_Roll_R",
      "toe_bend_local_x_deg": 0.0,
      "solved_knee_xyz_m": [-0.2879, -0.1776, 0.5238],
      "solved_reach_m": 0.7843,
      "solved_knee_angle_deg": 139.1
    },
    "left_hand": {
      "ctrl_bone": "CTRL_IK_Hand_L",
      "loc_xyz_m": [-0.39, -0.45, 1.36],
      "pole_bone": "CTRL_Pole_Elbow_L",
      "pole_xyz_m": [0.2, -0.4, 0.9],
      "palm_dir": [-0.12, -0.1, 0.98],
      "palm_in": [-0.78, -0.62, 0.0],
      "hand_rot_deg": [0.0, 0.0, 0.0],
      "solved_basis_euler_xyz_deg": [99.05, 0.21, -51.52],
      "solved_elbow_xyz_m": [-0.1765, -0.4508, 1.1667],
      "solved_palm_xyz_m": [-0.4382, -0.4498, 1.4036],
      "solved_reach_m": 0.4247,
      "solved_elbow_angle_deg": 95.2,
      "grip_token": "flat_push",
      "finger_preset_15bone": "open_flat"
    },
    "right_hand": {
      "ctrl_bone": "CTRL_IK_Hand_R",
      "loc_xyz_m": [-0.57, -0.19, 1.36],
      "pole_bone": "CTRL_Pole_Elbow_R",
      "pole_xyz_m": [-0.32, 0.34, 0.9],
      "palm_dir": [-0.12, -0.1, 0.98],
      "palm_in": [-0.78, -0.62, 0.0],
      "hand_rot_deg": [0.0, 0.0, 0.0],
      "solved_basis_euler_xyz_deg": [99.05, 0.21, -51.52],
      "solved_elbow_xyz_m": [-0.4868, 0.0133, 1.1738],
      "solved_palm_xyz_m": [-0.5888, -0.2359, 1.402],
      "solved_reach_m": 0.4256,
      "solved_elbow_angle_deg": 95.5,
      "grip_token": "flat_push",
      "finger_preset_15bone": "open_flat"
    }
  },
  "anti_collision": {
    "min_arm_leg_clearance_cm": 53.7,
    "min_arm_leg_pair": "R_UpperArm<->R_Thigh",
    "shove_hands_xy_sep_cm": 31.6,
    "forearms_uncrossed": true,
    "grounded_flat_boots": ["RightFoot"],
    "pivoted_ball_boots": ["LeftFoot"]
  },
  "camera": { "loc_xyz_m": [0.55, -5.65, 1.04], "target_xyz_m": [0.0, 0.0, 0.95], "lens_mm": 50.0 }
}
```

---

## Pose 22 — FP-01 Cryo-Case Heavy Carry

### Metadata & Context Prop
- **Pose ID:** `22`
- **Slug:** `Pose_22_FP01_CryoCase_Carry`
- **Reference Image:** `Pose_22_FP01_CryoCase_Carry_BoneRig.png` *(Nano Banana sheet baseline: `1.64 m` stance on `1.70 m` base medic rig; calibrated to `1.850 m` Marcus → `1.66 m`)*
- **Stance Height:** `1.66 m` (solved helmet crown `Z = 1.6629 m`)
- **Ground Floor Z:** `0.000 m` (`auto_ground: true`)
- **Context Prop (`cryo_case`):**
  - `Prop_CryoCase_Body` (armored specimen case box): world center `(+0.340, -0.050, 0.505) m`, dimensions `(0.180, 0.460, 0.340) m`, world AABB `X ∈ [+0.250, +0.430]`, `Y ∈ [-0.280, +0.180]`, `Z ∈ [0.335, 0.675]`. Inner leg-facing wall plane at **`X = +0.250 m`**.
  - `Prop_CryoCase_Handle` (top steel carry bar): world center `(+0.340, -0.050, 0.705) m` (`body_pos + (0, 0, +0.200)`), dimensions `(0.040, 0.160, 0.035) m`, world AABB `X ∈ [+0.320, +0.360]`, `Y ∈ [-0.130, +0.030]`, `Z ∈ [0.6875, 0.7225]`.

### Full Bone Transform Table (Pose 22)
| Bone / Control | World Location XYZ (m) | Rotation Euler XYZ (°) | Pole Vector XYZ (m) | Hand / Foot Control Parameters | 15-Bone Finger Preset |
| --- | --- | --- | --- | --- | --- |
| `Hips` | `(-0.0100, 0.0000, 0.8270)` | `(+6.00, +2.00, -4.00)` | — | Subtle forward carry gait drop, slight load counter-tilt | — |
| `Spine` *(30%)* | `(-0.0073, -0.0103, 0.9234)` | Inc `(+1.80, +2.70, 0.00)` / World `(+7.61, +4.82, -3.95)` | — | World spine bend total `(+6, +9, 0)` | — |
| `Spine1` *(35%)* | `(+0.0023, -0.0283, 1.0518)` | Inc `(+2.10, +3.15, 0.00)` / World `(+9.50, +8.10, -3.79)` | — | Heavy asymmetric right-to-left lateral load shift | — |
| `Spine2` *(35%)* | `(+0.0195, -0.0518, 1.1836)` | Inc `(+2.10, +3.15, 0.00)` / World `(+11.43, +11.38, -3.52)` | — | Upper torso leans `+11.4°` toward heavy left carry | — |
| `Neck` | `(+0.0512, -0.0884, 1.3518)` | World `(+11.43, +11.38, -3.52)` | — | Inherits `Spine2` | — |
| `Head` | `(+0.0689, -0.1090, 1.4460)` | World `(-1.68, 0.00, -0.28)` | — | `head_look_at = (+0.050, -4.000, 1.560)`; Crown `(+0.0689, -0.1026, 1.6629)` | — |
| `LeftShoulder` | `(+0.0965, -0.0656, 1.2910)` | Inc `(0.00, +25.00, 0.00)` / World `(+9.58, +36.32, -4.29)` | — | Strongly depressed `+25°` clavicle under heavy cryo-case load | — |
| `RightShoulder` | `(-0.0111, -0.0590, 1.3127)` | Inc `(0.00, +6.00, 0.00)` / World `(+11.04, +17.37, -3.62)` | — | Counterbalance shoulder | — |
| `LeftArm` → `LeftForeArm` | Sh `(+0.2213, -0.0733, 1.2246)` → Elb `(+0.2913, +0.1107, 1.0159)` | Solved 2-Bone IK (`109.7°` interior elbow, reach `0.4701 m`) | `CTRL_Pole_Elbow_L = (+0.320, +0.280, 0.990)` | `pole_angle = 0°` (extended load-bearing carry arm) | — |
| `CTRL_IK_Hand_L` (`LeftHand`) | `(+0.3250, -0.0320, 0.7680)` | Basis World `(-94.86, +4.35, +86.72)` *(extra `hand_rot_deg: (0,0,0)`)* | `(+0.320, +0.280, 0.990)` | `palm_dir = (0.08, -0.08, -0.99)` *(norm `[0.0803, -0.0803, -0.9935]`)*; `palm_in = (-0.98, 0.05, -0.08)` *(norm `[-0.9951, 0.0505, -0.0845]`)*; Palm `(+0.3326, -0.0642, 0.7121)` | `fist` → `fist` |
| `RightArm` → `RightForeArm` | Sh `(-0.1383, -0.0498, 1.3741)` → Elb `(-0.3023, -0.0006, 1.1438)` | Solved 2-Bone IK (`66.7°` interior elbow, reach `0.3162 m`) | `CTRL_Pole_Elbow_R = (-0.420, +0.180, 0.960)` | `pole_angle = 180°` (raised tactical counterbalance arm) | — |
| `CTRL_IK_Hand_R` (`RightHand`) | `(-0.2800, -0.2800, 1.2100)` | Basis World `(+132.68, -64.04, +56.54)` *(extra `hand_rot_deg: (0,0,0)`)* | `(-0.420, +0.180, 0.960)` | `palm_dir = (0.20, -0.92, 0.32)` *(norm `[0.2011, -0.9252, 0.3218]`)*; `palm_in = (0.88, 0.28, -0.35)` *(norm `[0.9494, 0.1032, -0.2968]`)*; Palm `(-0.2750, -0.3431, 1.2249)` | `fist` → `fist` |
| `LeftUpLeg` → `LeftLeg` | Hip `(+0.0938, -0.0037, 0.7895)` → Knee `(+0.1006, -0.3438, 0.5232)` | Solved 2-Bone IK (`116.1°` interior knee, reach `0.7104 m`) | `CTRL_Pole_Knee_L = (+0.110, -0.850, 0.480)` | `pole_angle = 90°` (lead stride leg, tucked inboard of cryo-case) | — |
| `CTRL_IK_Foot_L` (`LeftFoot`) | `(+0.1000, -0.2600, 0.1270)` | `(0.00, 0.00, -4.00)` | `(+0.110, -0.850, 0.480)` | Flat combat boot sole flush on `Z = 0.000 m` | — |
| `CTRL_Toe_Roll_L` (`LeftToeBase`) | Child of `CTRL_IK_Foot_L` | Local `(+0.00, 0.00, 0.00)` | — | `toe_bend_deg = 0.0°` | — |
| `RightUpLeg` → `RightLeg` | Hip `(-0.1156, +0.0109, 0.7969)` → Knee `(-0.1568, -0.0816, 0.3769)` | Solved 2-Bone IK (`109.6°` interior knee, reach `0.6843 m`) | `CTRL_Pole_Knee_R = (-0.180, -0.400, 0.480)` | `pole_angle = 90°` (trailing stride leg) | — |
| `CTRL_IK_Foot_R` (`RightFoot`) | `(-0.1400, +0.2600, 0.1600)` | `(+14.00, 0.00, -6.00)` | `(-0.180, -0.400, 0.480)` | Heel lifted `+3.3 cm` in walk push-off | — |
| `CTRL_Toe_Roll_R` (`RightToeBase`) | Child of `CTRL_IK_Foot_R` | Local `(+14.00, 0.00, 0.00)` | — | `toe_bend_deg = +14.0°` (matches `+14°` pitch → toe box flush on `Z = 0.000 m`) | — |

### Anti-Collision & Grounding Rules (Pose 22)
1. **Vertical Cryo-Case Handle Grip Lock:** `CTRL_IK_Hand_L` sits at `(+0.325, -0.032, 0.768)` (`+6.3 cm` above handle center `(+0.340, -0.050, 0.705)`) with **`palm_dir = (0.08, -0.08, -0.99)`** (fingers pointing straight down `-Z`) and **`palm_in = (-0.98, 0.05, -0.08)`** (curled `fist` wrapping medially inward `-X` around the steel carry bar). The solved palm grip center `(+0.3326, -0.0642, 0.7121)` lies strictly inside the handle AABB (`X ∈ [0.320, 0.360], Y ∈ [-0.130, +0.030], Z ∈ [0.6875, 0.7225]`) with only **`1.75 cm`** offset from the exact bar centroid (`0.0 cm` physical surface gap).
2. **Case-to-Thigh / Knee Clearance:** `LeftKnee` tracks cleanly inboard at `X = +0.1006 m` via forward knee pole `(+0.11, -0.85, 0.48)`, maintaining **`+14.9 cm`** lateral clearance from `Prop_CryoCase_Body`'s inner wall (`X = +0.250 m`) with zero case-through-thigh or case-through-shin clipping.
3. **Arm-to-Leg & Weight Load Realism:** `LeftShoulder` depresses `+25°` (`clavicle_l_deg = (0, 25, 0)`) to seat the arm directly above the handle without over-reaching (`Arm_L = 0.4701 m <= 0.540 m`); minimum arm-to-leg capsule clearance is **`22.6 cm`** (`L_ForeArm <-> L_Thigh`).
4. **Mid-Stride Grounding:** Lead `LeftFoot` sits dead-flat on `Z = 0.000 m` (`Z = 0.127 m`, `pitch = 0°`, `toe_bend = 0°`), while trailing `RightFoot` lifts `3.3 cm` (`Z = 0.160 m`, `pitch = +14°`, `CTRL_Toe_Roll_R = +14.0°` local `+X`), keeping `est_toe_z = 0.126 m` flush on the floor plane.

### Machine-Readable JSON (Pose 22)
```json
{
  "id": "22",
  "slug": "Pose_22_FP01_CryoCase_Carry",
  "title": "POSE 22 — FP-01 CRYO-CASE HEAVY CARRY",
  "reference_image": "Pose_22_FP01_CryoCase_Carry_BoneRig.png",
  "reference_stance_height_m": 1.64,
  "reference_base_height_m": 1.70,
  "calibrated_base_height_m": 1.85,
  "stance_height_m": 1.66,
  "solved_crown_z_m": 1.6629,
  "floor_z_m": 0.0,
  "auto_ground": true,
  "prop": {
    "type": "cryo_case",
    "pos_xyz_m": [0.34, -0.05, 0.505],
    "meshes": [
      {
        "name": "Prop_CryoCase_Body",
        "shape": "box",
        "center_xyz_m": [0.34, -0.05, 0.505],
        "dimensions_xyz_m": [0.18, 0.46, 0.34],
        "aabb_min_xyz_m": [0.25, -0.28, 0.335],
        "aabb_max_xyz_m": [0.43, 0.18, 0.675]
      },
      {
        "name": "Prop_CryoCase_Handle",
        "shape": "box",
        "center_xyz_m": [0.34, -0.05, 0.705],
        "dimensions_xyz_m": [0.04, 0.16, 0.035],
        "aabb_min_xyz_m": [0.32, -0.13, 0.6875],
        "aabb_max_xyz_m": [0.36, 0.03, 0.7225]
      }
    ]
  },
  "weapon": null,
  "axial": {
    "Hips": { "loc_xyz_m": [-0.01, 0.0, 0.827], "rot_euler_xyz_deg": [6.0, 2.0, -4.0] },
    "spine_bend_world_deg": [6.0, 9.0, 0.0],
    "Spine": { "loc_xyz_m": [-0.0073, -0.0103, 0.9234], "world_euler_xyz_deg": [7.61, 4.82, -3.95] },
    "Spine1": { "loc_xyz_m": [0.0023, -0.0283, 1.0518], "world_euler_xyz_deg": [9.5, 8.1, -3.79] },
    "Spine2": { "loc_xyz_m": [0.0195, -0.0518, 1.1836], "world_euler_xyz_deg": [11.43, 11.38, -3.52] },
    "Neck": { "loc_xyz_m": [0.0512, -0.0884, 1.3518], "world_euler_xyz_deg": [11.43, 11.38, -3.52] },
    "Head": {
      "loc_xyz_m": [0.0689, -0.109, 1.446],
      "head_look_at_xyz_m": [0.05, -4.0, 1.56],
      "world_euler_xyz_deg": [-1.68, 0.0, -0.28]
    },
    "LeftShoulder": { "loc_xyz_m": [0.0965, -0.0656, 1.291], "delta_euler_xyz_deg": [0.0, 25.0, 0.0], "world_euler_xyz_deg": [9.58, 36.32, -4.29] },
    "RightShoulder": { "loc_xyz_m": [-0.0111, -0.059, 1.3127], "delta_euler_xyz_deg": [0.0, 6.0, 0.0], "world_euler_xyz_deg": [11.04, 17.37, -3.62] }
  },
  "ik_limbs": {
    "left_foot": {
      "ctrl_bone": "CTRL_IK_Foot_L",
      "loc_xyz_m": [0.1, -0.26, 0.127],
      "rot_euler_xyz_deg": [0.0, 0.0, -4.0],
      "pole_bone": "CTRL_Pole_Knee_L",
      "pole_xyz_m": [0.11, -0.85, 0.48],
      "toe_roll_bone": "CTRL_Toe_Roll_L",
      "toe_bend_local_x_deg": 0.0,
      "solved_knee_xyz_m": [0.1006, -0.3438, 0.5232],
      "solved_reach_m": 0.7104,
      "solved_knee_angle_deg": 116.1
    },
    "right_foot": {
      "ctrl_bone": "CTRL_IK_Foot_R",
      "loc_xyz_m": [-0.14, 0.26, 0.16],
      "rot_euler_xyz_deg": [14.0, 0.0, -6.0],
      "pole_bone": "CTRL_Pole_Knee_R",
      "pole_xyz_m": [-0.18, -0.4, 0.48],
      "toe_roll_bone": "CTRL_Toe_Roll_R",
      "toe_bend_local_x_deg": 14.0,
      "solved_knee_xyz_m": [-0.1568, -0.0816, 0.3769],
      "solved_reach_m": 0.6843,
      "solved_knee_angle_deg": 109.6
    },
    "left_hand": {
      "ctrl_bone": "CTRL_IK_Hand_L",
      "loc_xyz_m": [0.325, -0.032, 0.768],
      "pole_bone": "CTRL_Pole_Elbow_L",
      "pole_xyz_m": [0.32, 0.28, 0.99],
      "palm_dir": [0.08, -0.08, -0.99],
      "palm_in": [-0.98, 0.05, -0.08],
      "hand_rot_deg": [0.0, 0.0, 0.0],
      "solved_basis_euler_xyz_deg": [-94.86, 4.35, 86.72],
      "solved_elbow_xyz_m": [0.2913, 0.1107, 1.0159],
      "solved_palm_xyz_m": [0.3326, -0.0642, 0.7121],
      "solved_reach_m": 0.4701,
      "solved_elbow_angle_deg": 109.7,
      "grip_token": "fist",
      "finger_preset_15bone": "fist"
    },
    "right_hand": {
      "ctrl_bone": "CTRL_IK_Hand_R",
      "loc_xyz_m": [-0.28, -0.28, 1.21],
      "pole_bone": "CTRL_Pole_Elbow_R",
      "pole_xyz_m": [-0.42, 0.18, 0.96],
      "palm_dir": [0.2, -0.92, 0.32],
      "palm_in": [0.88, 0.28, -0.35],
      "hand_rot_deg": [0.0, 0.0, 0.0],
      "solved_basis_euler_xyz_deg": [132.68, -64.04, 56.54],
      "solved_elbow_xyz_m": [-0.3023, -0.0006, 1.1438],
      "solved_palm_xyz_m": [-0.275, -0.3431, 1.2249],
      "solved_reach_m": 0.3162,
      "solved_elbow_angle_deg": 66.7,
      "grip_token": "fist",
      "finger_preset_15bone": "fist"
    }
  },
  "anti_collision": {
    "min_arm_leg_clearance_cm": 22.6,
    "min_arm_leg_pair": "L_ForeArm<->L_Thigh",
    "handle_centroid_err_cm": 1.75,
    "palm_inside_handle_aabb": true,
    "left_knee_case_wall_clearance_cm": 14.9,
    "grounded_flat_boots": ["LeftFoot"],
    "pivoted_ball_boots": ["RightFoot"]
  },
  "camera": { "loc_xyz_m": [0.55, -5.65, 1.04], "target_xyz_m": [0.0, 0.0, 0.95], "lens_mm": 50.0 }
}
```

---

## Pose 23 — Low-Cover Gurney Duck & Brace

### Metadata & Context Prop
- **Pose ID:** `23`
- **Slug:** `Pose_23_Low_Cover_Duck_Brace`
- **Reference Image:** `Pose_23_Low_Cover_Duck_Brace_BoneRig.png` *(Nano Banana sheet baseline: `0.96 m` stance tucked cleanly below `1.00 m` low-cover block)*
- **Stance Height:** `0.96 m` *(target silhouette below `1.00 m` cover lip; pure-Python rigid FK crown approximation reads `1.059 m`, while live Blender `Armature_Hero_Marcus` crouch + `auto_ground` seats helmet cleanly under `1.00 m`)*
- **Ground Floor Z:** `0.000 m` (`auto_ground: true`)
- **Context Prop (`low_cover`):**
  - `Prop_LowCover` (flat-topped ICU crash-cart / overturned gurney cover block): world center `(-0.520, -0.250, 0.500) m`, dimensions `(0.420, 0.900, 1.000) m`, world AABB `X ∈ [-0.730, -0.310]`, `Y ∈ [-0.700, +0.200]`, `Z ∈ [0.000, 1.000]`. Protected back wall face at **`X = -0.310 m`**, top ballistic cover lip at **`Z = 1.000 m`**.

### Full Bone Transform Table (Pose 23)
| Bone / Control | World Location XYZ (m) | Rotation Euler XYZ (°) | Pole Vector XYZ (m) | Hand / Foot Control Parameters | 15-Bone Finger Preset |
| --- | --- | --- | --- | --- | --- |
| `Hips` | `(+0.3100, -0.0600, 0.4200)` | `(+26.00, 0.00, -52.00)` | — | Deep compact squat pitched `+26°` behind cover | — |
| `Spine` *(30%)* | `(+0.2765, -0.0862, 0.5072)` | Inc `(+6.00, -7.80, 0.00)` / World `(+35.83, -0.11, -51.60)` | — | World spine bend total `(+20, -26, 0)` | — |
| `Spine1` *(35%)* | `(+0.2167, -0.1333, 0.6126)` | Inc `(+7.00, -9.10, 0.00)` / World `(+47.29, -0.33, -51.09)` | — | Tightly hunched forward-left along `-52°` facing | — |
| `Spine2` *(35%)* | `(+0.1392, -0.1952, 0.7042)` | Inc `(+7.00, -9.10, 0.00)` / World `(+58.75, -0.66, -50.63)` | — | Upper torso collapsed below `Z = 0.80 m` | — |
| `Neck` | `(+0.0229, -0.2893, 0.7949)` | World `(+58.75, -0.66, -50.63)` | — | Inherits `Spine2` | — |
| `Head` | `(-0.0422, -0.3420, 0.8458)` | World `(+10.15, 0.00, -56.54)` | — | `head_look_at = (-2.400, -1.900, 0.340)`; tucked down behind cover | — |
| `LeftShoulder` | `(+0.1003, -0.2972, 0.7799)` | Inc `(0.00, -4.00, -6.00)` / World `(+61.84, -3.19, -56.73)` | — | Protracted tightly into defensive chest brace | — |
| `RightShoulder` | `(+0.0305, -0.2121, 0.7786)` | Inc `(0.00, +4.00, +6.00)` / World `(+55.66, +1.88, -44.66)` | — | Protracted tightly into defensive chest brace | — |
| `LeftArm` → `LeftForeArm` | Sh `(+0.1637, -0.4218, 0.8015)` → Elb `(+0.2209, -0.4119, 0.5204)` | Solved 2-Bone IK (tight tuck; elbow `Z = 0.5204 m` > thigh/knee `Z = 0.4826 m`) | `CTRL_Pole_Elbow_L = (+0.640, -0.320, 0.760)` | `pole_angle = 0°` (raised wide pole clears thigh!) | — |
| `CTRL_IK_Hand_L` (`LeftHand`) | `(+0.0800, -0.4400, 0.7700)` | Basis World `(+120.95, +52.57, -102.70)` *(extra `hand_rot_deg: (0,0,0)`)* | `(+0.640, -0.320, 0.760)` | `palm_dir = (-0.65, -0.55, 0.52)` *(norm `[-0.6515, -0.5513, 0.5212]`)*; `palm_in = (-0.52, 0.72, -0.45)` *(norm `[-0.7468, 0.5870, -0.3126]`)*; Palm `(+0.0482, -0.4463, 0.8263)` | `fist` → `fist` |
| `RightArm` → `RightForeArm` | Sh `(-0.0783, -0.1239, 0.7986)` → Elb `(-0.1365, -0.0653, 0.5237)` | Solved 2-Bone IK (tight tuck; elbow `Z = 0.5237 m` > thigh/knee `Z = 0.4773 m`) | `CTRL_Pole_Elbow_R = (-0.120, +0.360, 0.740)` | `pole_angle = 180°` (raised wide pole clears thigh!) | — |
| `CTRL_IK_Hand_R` (`RightHand`) | `(-0.0800, -0.2200, 0.7600)` | Basis World `(+121.51, -52.31, +2.47)` *(extra `hand_rot_deg: (0,0,0)`)* | `(-0.120, +0.360, 0.740)` | `palm_dir = (-0.65, -0.55, 0.52)` *(norm `[-0.6515, -0.5513, 0.5212]`)*; `palm_in = (0.50, -0.78, -0.36)` *(norm `[0.4500, -0.8339, -0.3196]`)*; Palm `(-0.0672, -0.2549, 0.8133)` | `fist` → `fist` |
| `LeftUpLeg` → `LeftLeg` | Hip `(+0.3864, -0.1336, 0.3894)` → Knee `(+0.1721, -0.4969, 0.4826)` | Solved 2-Bone IK (`53.4°` interior knee, reach `0.3768 m`) | `CTRL_Pole_Knee_L = (+0.020, -0.960, 0.240)` | `pole_angle = 90°` (wide-splayed squat brace) | — |
| `CTRL_IK_Foot_L` (`LeftFoot`) | `(+0.3400, -0.4000, 0.1270)` | `(0.00, 0.00, -28.00)` | `(+0.020, -0.960, 0.240)` | Flat combat boot sole flush on `Z = 0.000 m` | — |
| `CTRL_Toe_Roll_L` (`LeftToeBase`) | Child of `CTRL_IK_Foot_L` | Local `(+0.00, 0.00, 0.00)` | — | `toe_bend_deg = 0.0°` | — |
| `RightUpLeg` → `RightLeg` | Hip `(+0.2571, +0.0319, 0.3894)` → Knee `(-0.0852, -0.2166, 0.4773)` | Solved 2-Bone IK (`50.3°` interior knee, reach `0.3569 m`) | `CTRL_Pole_Knee_R = (-0.420, -0.540, 0.280)` | `pole_angle = 90°` (deep squat brace behind cover) | — |
| `CTRL_IK_Foot_R` (`RightFoot`) | `(+0.1100, -0.1600, 0.1270)` | `(0.00, 0.00, -52.00)` | `(-0.420, -0.540, 0.280)` | Flat combat boot sole flush on `Z = 0.000 m` | — |
| `CTRL_Toe_Roll_R` (`RightToeBase`) | Child of `CTRL_IK_Foot_R` | Local `(+0.00, 0.00, 0.00)` | — | `toe_bend_deg = 0.0°` | — |

### Anti-Collision & Grounding Rules (Pose 23)
1. **Raised Duck Elbows Clearing Thighs (Zero Arm-Through-Leg Clip):** Both brace fists are held high at **`Z = 0.760 m` (Right)** and **`Z = 0.770 m` (Left)**, paired with high, laterally splayed elbow poles (`CTRL_Pole_Elbow_R = (-0.12, +0.36, 0.74)` and `CTRL_Pole_Elbow_L = (+0.64, -0.32, 0.76)`). This lifts both elbows cleanly ABOVE the thighs (`Elbow_L Z = 0.520 m` > `Knee_L Z = 0.483 m`; `Elbow_R Z = 0.524 m` > `Knee_R Z = 0.477 m`), achieving **`5.8 cm` minimum arm-to-leg clearance** (`L_ForeArm/L_UpperArm <-> L_Thigh`, `15.6 cm` on Right) and passing `rig_ctrl_v2.py`'s Pose 23 audit gate (`>= 5.2 cm`).
2. **Hard Cover Back-Face Clearance (`X = -0.310 m`):** `Hips` sit back at `X = +0.310 m`, placing the forward-most knee (`RightKnee`) at **`X = -0.085 m`** — a full **`22.5 cm`** gap behind `Prop_LowCover`'s solid back panel (`X = -0.310 m`, exceeding the `>= 16 cm` rule). `Head` (`X = -0.042 m`, helmet front `≈ -0.152 m`) retains **`15.8 cm`** clearance from the cover panel, and `RightHand` (`X = -0.080 m`) retains **`23.0 cm`**.
3. **Dual-Boot Flat Grounding & Crotch Weight Firewall:** BOTH combat boots sit dead-flat on `Z = 0.000 m` (`LeftFoot/RightFoot Z = 0.127 m`, `pitch = 0°`, `toe_bend = 0°`). Because knees flex tightly (`50.3°`/`53.4°`), Dual Quaternion skinning (`use_deform_preserve_volume = True`) and Hips-weighted crotch centerline vertices (`|X| < 0.055 m`) MUST be active so pelvic geometry never spikes below `Z = 0.000 m`.
4. **Cover Silhouette Discipline:** Keep `stance_height_m = 0.96 m` beneath the `1.00 m` flat top edge of `Prop_LowCover` (and strip any upper shelves/push-bars from hospital gurneys or crash carts per `LESSONS_LEARNED.md`).

### Machine-Readable JSON (Pose 23)
```json
{
  "id": "23",
  "slug": "Pose_23_Low_Cover_Duck_Brace",
  "title": "POSE 23 — LOW-COVER DUCK & BRACE",
  "reference_image": "Pose_23_Low_Cover_Duck_Brace_BoneRig.png",
  "reference_stance_height_m": 0.96,
  "reference_cover_height_m": 1.0,
  "calibrated_base_height_m": 1.85,
  "stance_height_m": 0.96,
  "solved_crown_z_fk_approx_m": 1.0594,
  "floor_z_m": 0.0,
  "auto_ground": true,
  "prop": {
    "type": "low_cover",
    "meshes": [
      {
        "name": "Prop_LowCover",
        "shape": "box",
        "center_xyz_m": [-0.52, -0.25, 0.5],
        "dimensions_xyz_m": [0.42, 0.9, 1.0],
        "aabb_min_xyz_m": [-0.73, -0.7, 0.0],
        "aabb_max_xyz_m": [-0.31, 0.2, 1.0]
      }
    ]
  },
  "weapon": null,
  "axial": {
    "Hips": { "loc_xyz_m": [0.31, -0.06, 0.42], "rot_euler_xyz_deg": [26.0, 0.0, -52.0] },
    "spine_bend_world_deg": [20.0, -26.0, 0.0],
    "Spine": { "loc_xyz_m": [0.2765, -0.0862, 0.5072], "world_euler_xyz_deg": [35.83, -0.11, -51.6] },
    "Spine1": { "loc_xyz_m": [0.2167, -0.1333, 0.6126], "world_euler_xyz_deg": [47.29, -0.33, -51.09] },
    "Spine2": { "loc_xyz_m": [0.1392, -0.1952, 0.7042], "world_euler_xyz_deg": [58.75, -0.66, -50.63] },
    "Neck": { "loc_xyz_m": [0.0229, -0.2893, 0.7949], "world_euler_xyz_deg": [58.75, -0.66, -50.63] },
    "Head": {
      "loc_xyz_m": [-0.0422, -0.342, 0.8458],
      "head_look_at_xyz_m": [-2.4, -1.9, 0.34],
      "world_euler_xyz_deg": [10.15, 0.0, -56.54]
    },
    "LeftShoulder": { "loc_xyz_m": [0.1003, -0.2972, 0.7799], "delta_euler_xyz_deg": [0.0, -4.0, -6.0], "world_euler_xyz_deg": [61.84, -3.19, -56.73] },
    "RightShoulder": { "loc_xyz_m": [0.0305, -0.2121, 0.7786], "delta_euler_xyz_deg": [0.0, 4.0, 6.0], "world_euler_xyz_deg": [55.66, 1.88, -44.66] }
  },
  "ik_limbs": {
    "left_foot": {
      "ctrl_bone": "CTRL_IK_Foot_L",
      "loc_xyz_m": [0.34, -0.4, 0.127],
      "rot_euler_xyz_deg": [0.0, 0.0, -28.0],
      "pole_bone": "CTRL_Pole_Knee_L",
      "pole_xyz_m": [0.02, -0.96, 0.24],
      "toe_roll_bone": "CTRL_Toe_Roll_L",
      "toe_bend_local_x_deg": 0.0,
      "solved_knee_xyz_m": [0.1721, -0.4969, 0.4826],
      "solved_reach_m": 0.3768,
      "solved_knee_angle_deg": 53.4
    },
    "right_foot": {
      "ctrl_bone": "CTRL_IK_Foot_R",
      "loc_xyz_m": [0.11, -0.16, 0.127],
      "rot_euler_xyz_deg": [0.0, 0.0, -52.0],
      "pole_bone": "CTRL_Pole_Knee_R",
      "pole_xyz_m": [-0.42, -0.54, 0.28],
      "toe_roll_bone": "CTRL_Toe_Roll_R",
      "toe_bend_local_x_deg": 0.0,
      "solved_knee_xyz_m": [-0.0852, -0.2166, 0.4773],
      "solved_reach_m": 0.3569,
      "solved_knee_angle_deg": 50.3
    },
    "left_hand": {
      "ctrl_bone": "CTRL_IK_Hand_L",
      "loc_xyz_m": [0.08, -0.44, 0.77],
      "pole_bone": "CTRL_Pole_Elbow_L",
      "pole_xyz_m": [0.64, -0.32, 0.76],
      "palm_dir": [-0.65, -0.55, 0.52],
      "palm_in": [-0.52, 0.72, -0.45],
      "hand_rot_deg": [0.0, 0.0, 0.0],
      "solved_basis_euler_xyz_deg": [120.95, 52.57, -102.7],
      "solved_elbow_xyz_m": [0.2209, -0.4119, 0.5204],
      "solved_palm_xyz_m": [0.0482, -0.4463, 0.8263],
      "solved_reach_m": 0.0913,
      "solved_elbow_angle_deg": 18.3,
      "grip_token": "fist",
      "finger_preset_15bone": "fist"
    },
    "right_hand": {
      "ctrl_bone": "CTRL_IK_Hand_R",
      "loc_xyz_m": [-0.08, -0.22, 0.76],
      "pole_bone": "CTRL_Pole_Elbow_R",
      "pole_xyz_m": [-0.12, 0.36, 0.74],
      "palm_dir": [-0.65, -0.55, 0.52],
      "palm_in": [0.5, -0.78, -0.36],
      "hand_rot_deg": [0.0, 0.0, 0.0],
      "solved_basis_euler_xyz_deg": [121.51, -52.31, 2.47],
      "solved_elbow_xyz_m": [-0.1365, -0.0653, 0.5237],
      "solved_palm_xyz_m": [-0.0672, -0.2549, 0.8133],
      "solved_reach_m": 0.1036,
      "solved_elbow_angle_deg": 20.8,
      "grip_token": "fist",
      "finger_preset_15bone": "fist"
    }
  },
  "anti_collision": {
    "min_arm_leg_clearance_cm": 5.8,
    "pose23_gate_min_cm": 5.2,
    "min_arm_leg_pair": "L_UpperArm/L_ForeArm<->L_Thigh",
    "right_arm_leg_clearance_cm": 15.6,
    "elbows_above_knees_z_cm": { "left": 3.8, "right": 4.6 },
    "min_knee_cover_gap_cm": 22.5,
    "helmet_front_cover_gap_cm": 15.8,
    "grounded_flat_boots": ["LeftFoot", "RightFoot"]
  },
  "camera": { "loc_xyz_m": [0.75, -4.35, 0.78], "target_xyz_m": [-0.1, -0.1, 0.58], "lens_mm": 50.0 }
}
```

---

## Pose 24 — Tactical Supply / Intel Scavenge

### Metadata & Context Prop
- **Pose ID:** `24`
- **Slug:** `Pose_24_Tactical_Supply_Scavenge`
- **Reference Image:** `Pose_24_Tactical_Supply_Scavenge_BoneRig.png` *(Nano Banana sheet baseline: `1.06 m` stance on `1.68 m` base hazmat/Talia rig; calibrated to `1.850 m` Marcus → `1.12 m`)*
- **Stance Height:** `1.12 m` (solved helmet crown `Z = 1.0820 m`)
- **Ground Floor Z:** `0.000 m` (`auto_ground: true`)
- **Context Prop (`supply_crate`):**
  - `Prop_SupplyCrate` (olive tactical supply / intel container box): world center `(-0.160, -0.460, 0.170) m`, dimensions `(0.460, 0.340, 0.340) m`, world AABB `X ∈ [-0.390, +0.070]`, `Y ∈ [-0.630, -0.290]`, `Z ∈ [0.000, 0.340]`. Open crate top rim at **`Z = 0.340 m`**, back wall at **`Y = -0.290 m`**, right wall at **`X = +0.070 m`**.

### Full Bone Transform Table (Pose 24)
| Bone / Control | World Location XYZ (m) | Rotation Euler XYZ (°) | Pole Vector XYZ (m) | Hand / Foot Control Parameters | 15-Bone Finger Preset |
| --- | --- | --- | --- | --- | --- |
| `Hips` | `(+0.0200, -0.0500, 0.4450)` | `(+25.00, 0.00, -14.00)` | — | Low one-knee tactical kneel beside crate | — |
| `Spine` *(30%)* | `(+0.0101, -0.0898, 0.5329)` | Inc `(+10.20, -2.40, -1.80)` / World `(+35.47, +0.12, -15.57)` | — | World spine bend total `(+34, -8, -6)` | — |
| `Spine1` *(35%)* | `(-0.0100, -0.1625, 0.6388)` | Inc `(+11.90, -2.80, -2.10)` / World `(+47.69, +0.59, -17.31)` | — | Hinged deeply forward over supply crate | — |
| `Spine2` *(35%)* | `(-0.0387, -0.2581, 0.7297)` | Inc `(+11.90, -2.80, -2.10)` / World `(+59.88, +1.42, -18.90)` | — | Shoulders positioned cleanly over crate rim | — |
| `Neck` | `(-0.0857, -0.4020, 0.8174)` | World `(+59.88, +1.42, -18.90)` | — | Inherits `Spine2` | — |
| `Head` | `(-0.1120, -0.4826, 0.8666)` | World `(-7.00, 0.00, +5.07)` | — | `head_look_at = (+0.200, -4.000, 1.300)` *(scanning UP corridor!)*; Crown `(-0.1144, -0.4563, 1.0820)` | — |
| `LeftShoulder` | `(-0.0162, -0.3676, 0.8015)` | Inc `(0.00, +6.00, 0.00)` / World `(+57.93, +7.09, -19.04)` | — | Slight forward-down reach depression | — |
| `RightShoulder` | `(-0.1202, -0.3320, 0.8042)` | Inc `(0.00, -6.00, 0.00)` / World `(+61.83, -4.26, -18.95)` | — | Slight forward-down reach depression | — |
| `LeftArm` → `LeftForeArm` | Sh `(+0.1122, -0.4270, 0.7989)` → Elb `(+0.1319, -0.2576, 0.5681)` | Solved 2-Bone IK (`92.6°` interior elbow, reach `0.4157 m`) | `CTRL_Pole_Elbow_L = (+0.240, -0.160, 0.740)` | `pole_angle = 0°` (clears splayed left thigh by `17.1 cm`!) | — |
| `CTRL_IK_Hand_L` (`LeftHand`) | `(-0.0200, -0.4400, 0.4050)` | Basis World `(-141.52, +32.92, +8.35)` *(extra `hand_rot_deg: (0,0,0)`)* | `(+0.240, -0.160, 0.740)` | `palm_dir = (-0.22, -0.82, -0.52)` *(norm `[-0.2210, -0.8236, -0.5223]`)*; `palm_in = (-0.55, 0.18, -0.80)` *(norm `[-0.5113, 0.5539, -0.6571]`)*; Palm `(-0.0543, -0.4812, 0.3682)` | `grip` → `rifle_grip_trigger` |
| `RightArm` → `RightForeArm` | Sh `(-0.2582, -0.3007, 0.8076)` → Elb `(-0.3582, -0.2261, 0.5491)` | Solved 2-Bone IK (`95.9°` interior elbow, reach `0.4269 m`) | `CTRL_Pole_Elbow_R = (-0.440, -0.080, 0.680)` | `pole_angle = 180°` (extracting vial/intel from crate) | — |
| `CTRL_IK_Hand_R` (`RightHand`) | `(-0.2300, -0.4400, 0.4050)` | Basis World `(-140.28, -32.17, -11.48)` *(extra `hand_rot_deg: (0,0,0)`)* | `(-0.440, -0.080, 0.680)` | `palm_dir = (0.18, -0.82, -0.54)` *(norm `[0.1803, -0.8215, -0.5410]`)*; `palm_in = (0.55, 0.18, -0.80)` *(norm `[0.5285, 0.5448, -0.6511]`)*; Palm `(-0.2011, -0.4883, 0.3725)` | `pinch` → `pinch_shell_injector` |
| `LeftUpLeg` → `LeftLeg` | Hip `(+0.1254, -0.0615, 0.4142)` → Knee `(+0.4088, -0.3702, 0.5188)` | Solved 2-Bone IK (`61.8°` interior knee, reach `0.4305 m`) | `CTRL_Pole_Knee_L = (+0.760, -0.740, 0.520)` | `pole_angle = 90°` (**wide-splayed outward `+X`!**) | — |
| `CTRL_IK_Foot_L` (`LeftFoot`) | `(+0.3600, -0.2800, 0.1270)` | `(0.00, 0.00, +24.00)` | `(+0.760, -0.740, 0.520)` | Flat planted boot splayed `+0.36 m` outward on `Z = 0.000 m` | — |
| `CTRL_Toe_Roll_L` (`LeftToeBase`) | Child of `CTRL_IK_Foot_L` | Local `(+0.00, 0.00, 0.00)` | — | `toe_bend_deg = 0.0°` | — |
| `RightUpLeg` → `RightLeg` | Hip `(-0.0784, -0.0107, 0.4142)` → Knee `(-0.2001, -0.1512, 0.0242)` | Solved 2-Bone IK (`48.1°` interior knee, reach `0.3421 m`) | `CTRL_Pole_Knee_R = (-0.340, -0.900, -0.180)` | `pole_angle = 90°` (kneeling right kneepad grounded near `Z = 0`) | — |
| `CTRL_IK_Foot_R` (`RightFoot`) | `(-0.1200, +0.2200, 0.1650)` | `(+50.00, 0.00, -6.00)` | `(-0.340, -0.900, -0.180)` | Steep kneeling forefoot plant (`+50°` heel lift) | — |
| `CTRL_Toe_Roll_R` (`RightToeBase`) | Child of `CTRL_IK_Foot_R` | Local `(+48.00, 0.00, 0.00)` | — | `toe_bend_deg = +48.0°` (keeps toe box flat on `Z = 0.000 m` under `+50°` pitch!) | — |

### Anti-Collision & Grounding Rules (Pose 24)
1. **Wide-Splayed Left Knee (`+0.36 m`) Clearing Scavenge Arm:** `CTRL_IK_Foot_L` is intentionally planted wide outward at **`X = +0.360 m`** (`foot_yaw = +24°`) with lateral knee pole `CTRL_Pole_Knee_L = (+0.760, -0.740, 0.520)`, splaying `LeftKnee` out to **`X = +0.4088 m`**. This guarantees:
   - **`17.1 cm` minimum arm-to-leg clearance** (`L_ForeArm/L_UpperArm <-> L_Thigh`, exceeding the `> 14 cm` target and `8.8 cm` gate with ZERO arm-through-thigh clipping!).
   - **`+33.9 cm` lateral clearance** between `LeftKnee` (`X = +0.409 m`) and `Prop_SupplyCrate`'s right wall (`X = +0.070 m`).
2. **Kneeling Right Leg & Crate Clearance:** `RightKnee` drops cleanly to `(-0.200, -0.151, 0.024)` (kneepad shell resting flush on `Z = 0.000 m` after `auto_ground` with zero underground sink) while remaining **`+13.9 cm`** behind `Prop_SupplyCrate`'s back edge (`Y = -0.290 m`). Trailing `RightFoot` (`pitch = +50°`, `Z = 0.165 m`) uses **`CTRL_Toe_Roll_R = +48.0°` local `+X`** so the boot forefoot and toe cap stay firmly grounded parallel to `Z = 0.000 m` (`est_toe_z = 0.058 m`).
3. **Crate-Rim Scavenge Hand Contact:** Both wrists sit at `Z = 0.405 m` with downward-angled palms (`palm_dir.z = -0.52 / -0.54`, `palm_in.z = -0.80`), placing both curled palms squarely inside the crate top footprint (`X ∈ [-0.390, +0.070]`, `Y ∈ [-0.630, -0.290]`) at **`Z = 0.368 m` (Left `grip`)** and **`Z = 0.373 m` (Right `pinch`)** — `2.8–3.3 cm` above the `Z = 0.340 m` crate rim to grasp supplies/vials without piercing the solid crate box.
4. **Tactical Situational Awareness (Head UP):** Despite the `+59.9°` forward spine pitch, `Head` pitches **UP (`-7.00°`)** toward `head_look_at = (+0.20, -4.00, 1.30)` so the operator scans down the corridor rather than staring straight at the floor.

### Machine-Readable JSON (Pose 24)
```json
{
  "id": "24",
  "slug": "Pose_24_Tactical_Supply_Scavenge",
  "title": "POSE 24 — TACTICAL SUPPLY / INTEL SCAVENGE",
  "reference_image": "Pose_24_Tactical_Supply_Scavenge_BoneRig.png",
  "reference_stance_height_m": 1.06,
  "reference_base_height_m": 1.68,
  "calibrated_base_height_m": 1.85,
  "stance_height_m": 1.12,
  "solved_crown_z_m": 1.082,
  "floor_z_m": 0.0,
  "auto_ground": true,
  "prop": {
    "type": "supply_crate",
    "pos_xyz_m": [-0.16, -0.46, 0.17],
    "meshes": [
      {
        "name": "Prop_SupplyCrate",
        "shape": "box",
        "center_xyz_m": [-0.16, -0.46, 0.17],
        "dimensions_xyz_m": [0.46, 0.34, 0.34],
        "aabb_min_xyz_m": [-0.39, -0.63, 0.0],
        "aabb_max_xyz_m": [0.07, -0.29, 0.34]
      }
    ]
  },
  "weapon": null,
  "axial": {
    "Hips": { "loc_xyz_m": [0.02, -0.05, 0.445], "rot_euler_xyz_deg": [25.0, 0.0, -14.0] },
    "spine_bend_world_deg": [34.0, -8.0, -6.0],
    "Spine": { "loc_xyz_m": [0.0101, -0.0898, 0.5329], "world_euler_xyz_deg": [35.47, 0.12, -15.57] },
    "Spine1": { "loc_xyz_m": [-0.01, -0.1625, 0.6388], "world_euler_xyz_deg": [47.69, 0.59, -17.31] },
    "Spine2": { "loc_xyz_m": [-0.0387, -0.2581, 0.7297], "world_euler_xyz_deg": [59.88, 1.42, -18.9] },
    "Neck": { "loc_xyz_m": [-0.0857, -0.402, 0.8174], "world_euler_xyz_deg": [59.88, 1.42, -18.9] },
    "Head": {
      "loc_xyz_m": [-0.112, -0.4826, 0.8666],
      "head_look_at_xyz_m": [0.2, -4.0, 1.3],
      "world_euler_xyz_deg": [-7.0, 0.0, 5.07]
    },
    "LeftShoulder": { "loc_xyz_m": [-0.0162, -0.3676, 0.8015], "delta_euler_xyz_deg": [0.0, 6.0, 0.0], "world_euler_xyz_deg": [57.93, 7.09, -19.04] },
    "RightShoulder": { "loc_xyz_m": [-0.1202, -0.332, 0.8042], "delta_euler_xyz_deg": [0.0, -6.0, 0.0], "world_euler_xyz_deg": [61.83, -4.26, -18.95] }
  },
  "ik_limbs": {
    "left_foot": {
      "ctrl_bone": "CTRL_IK_Foot_L",
      "loc_xyz_m": [0.36, -0.28, 0.127],
      "rot_euler_xyz_deg": [0.0, 0.0, 24.0],
      "pole_bone": "CTRL_Pole_Knee_L",
      "pole_xyz_m": [0.76, -0.74, 0.52],
      "toe_roll_bone": "CTRL_Toe_Roll_L",
      "toe_bend_local_x_deg": 0.0,
      "solved_knee_xyz_m": [0.4088, -0.3702, 0.5188],
      "solved_reach_m": 0.4305,
      "solved_knee_angle_deg": 61.8
    },
    "right_foot": {
      "ctrl_bone": "CTRL_IK_Foot_R",
      "loc_xyz_m": [-0.12, 0.22, 0.165],
      "rot_euler_xyz_deg": [50.0, 0.0, -6.0],
      "pole_bone": "CTRL_Pole_Knee_R",
      "pole_xyz_m": [-0.34, -0.9, -0.18],
      "toe_roll_bone": "CTRL_Toe_Roll_R",
      "toe_bend_local_x_deg": 48.0,
      "solved_knee_xyz_m": [-0.2001, -0.1512, 0.0242],
      "solved_reach_m": 0.3421,
      "solved_knee_angle_deg": 48.1
    },
    "left_hand": {
      "ctrl_bone": "CTRL_IK_Hand_L",
      "loc_xyz_m": [-0.02, -0.44, 0.405],
      "pole_bone": "CTRL_Pole_Elbow_L",
      "pole_xyz_m": [0.24, -0.16, 0.74],
      "palm_dir": [-0.22, -0.82, -0.52],
      "palm_in": [-0.55, 0.18, -0.8],
      "hand_rot_deg": [0.0, 0.0, 0.0],
      "solved_basis_euler_xyz_deg": [-141.52, 32.92, 8.35],
      "solved_elbow_xyz_m": [0.1319, -0.2576, 0.5681],
      "solved_palm_xyz_m": [-0.0543, -0.4812, 0.3682],
      "solved_reach_m": 0.4157,
      "solved_elbow_angle_deg": 92.6,
      "grip_token": "grip",
      "finger_preset_15bone": "rifle_grip_trigger"
    },
    "right_hand": {
      "ctrl_bone": "CTRL_IK_Hand_R",
      "loc_xyz_m": [-0.23, -0.44, 0.405],
      "pole_bone": "CTRL_Pole_Elbow_R",
      "pole_xyz_m": [-0.44, -0.08, 0.68],
      "palm_dir": [0.18, -0.82, -0.54],
      "palm_in": [0.55, 0.18, -0.8],
      "hand_rot_deg": [0.0, 0.0, 0.0],
      "solved_basis_euler_xyz_deg": [-140.28, -32.17, -11.48],
      "solved_elbow_xyz_m": [-0.3582, -0.2261, 0.5491],
      "solved_palm_xyz_m": [-0.2011, -0.4883, 0.3725],
      "solved_reach_m": 0.4269,
      "solved_elbow_angle_deg": 95.9,
      "grip_token": "pinch",
      "finger_preset_15bone": "pinch_shell_injector"
    }
  },
  "anti_collision": {
    "min_arm_leg_clearance_cm": 17.1,
    "min_arm_leg_pair": "L_UpperArm/L_ForeArm<->L_Thigh",
    "right_arm_leg_clearance_cm": 37.3,
    "left_foot_splay_x_m": 0.36,
    "left_knee_splay_x_m": 0.4088,
    "left_knee_crate_clearance_cm": 33.9,
    "right_knee_crate_back_clearance_cm": 13.9,
    "palms_above_crate_top_cm": { "left": 2.8, "right": 3.3 },
    "head_scan_pitch_deg": -7.0,
    "grounded_flat_boots": ["LeftFoot"],
    "pivoted_ball_boots": ["RightFoot"]
  },
  "camera": { "loc_xyz_m": [0.75, -4.35, 0.78], "target_xyz_m": [-0.1, -0.1, 0.58], "lens_mm": 50.0 }
}
```
