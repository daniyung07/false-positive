# FALSE POSITIVE — Core Action Poses 01–06 Armature & Bone Specification

> **Canonical Reference Standard** for the 54-bone Mixamo Deform Armature + 14-bone Non-Deforming Control Rig (`CTRL_Foot_Rig` + `CTRL_Hand_Rig` = **68 total bones**).
> Calibrated 1-to-1 against the Nano Banana 54-Bone Octahedral Reference Sheets (`Pose_01`–`Pose_06`) and verified against `marcus_poses_01_06.py`, `marcus_ik_engine.py`, `rig_ctrl_v2.py`, `attach_foot_armature.py`, and `attach_hand_finger_armature.py` (`0` reach violations, `0` sub-floor clips, `0` arm-to-leg capsule collisions).

---

## 0. Global Coordinate System, Skeleton Constants & Retargeting Laws

### 0.1 Facing & World Coordinate Convention

All canonical pose tables and `canonical_spec` JSON blocks use the locked **FALSE POSITIVE World Basis**:

| Axis | Direction | Meaning (Character Facing Forward) |
| :--- | :--- | :--- |
| **`-Y`** | Forward | Character facing direction / toward studio front camera |
| **`+Y`** | Backward | Behind character / toward studio metric backdrop |
| **`+X`** | Anatomical **LEFT** | Character's left side (viewer's **RIGHT** in front view) — **Blue** bones on rig sheets |
| **`-X`** | Anatomical **RIGHT** | Character's right side (viewer's **LEFT** in front view) — **Orange** bones on rig sheets |
| **`+Z`** | Up | Vertical world height (`0.000 m` = ground floor plane, `1.850 m` = canonical standing crown) |
| **Euler Order** | `XYZ` (intrinsic/extrinsic Blender `Euler((x, y, z), "XYZ")`) | Matrix composition `R_z(z) @ R_y(y) @ R_x(x)`. For facing `-Y`: `+X` pitch leans forward / tips toes down (plantarflex); `-X` pitch reclines backward / lifts toes up (dorsiflex); `+Z` yaw turns counter-clockwise (toward `+X`/viewer right); `-Z` yaw turns clockwise (toward `-X`/viewer left). |

> **Blueprint 3/4 Orientation Note:** On the Nano Banana reference sheets, Poses `02`–`06` are rotated clockwise around `+Z` (`heading_deg < 0`) so the Left Panel reads cleanly in 3/4 view against the flat metric grid (`0.0°`, `-24.0°`, `-34.0°`, `-40.0°`, `-28.0°`, `-58.0°`). Both **Canonical (`-Y` Forward)** and **Blueprint 3/4 Oriented** transforms are provided in every pose's JSON block.

### 0.2 Canonical `1.850 m` Base Skeleton Constants (`Armature_Hero_Marcus`)

| Constant | Value (m) | Anatomical Meaning / Solver Gate |
| :--- | :---: | :--- |
| `BASE_HEIGHT` | `1.850` | Standing helmet crown Z (`Hips` `0.998` + Spine-to-Head `0.635` + Crown `0.217`) |
| `GROUND_FLOOR_Z` | `0.000` | Flat combat boot sole plane (zero stiletto heels on any operator) |
| `REST_HIPS_Z` | `0.998` | Standing pelvis (`Hips.head`) height |
| `REST_ANKLE_Z` | `0.127` | Standing flat-boot ankle (`LeftFoot`/`RightFoot.head`) height |
| `HIP_OFFSET_L / R` | `(±0.100, 0.000, -0.034)` | Hip socket (`UpLeg.head`) offset from `Hips.head` in rest |
| `THIGH_LEN` | `0.432` | `UpLeg` segment length (`Hip` → `Knee`) |
| `SHIN_LEN` | `0.405` | `Leg` segment length (`Knee` → `Ankle`) |
| `MAX_LEG_REACH` | `0.837` | `THIGH_LEN + SHIN_LEN` (100% straight lock limit) |
| `SAFE_LEG_REACH` / `HARD_LEG_REACH` | `0.815` / `0.830` | Soft bend ceiling (`97.4%`) / hard sanity-check ceiling (`99.2%`) |
| `UPPER_ARM_LEN` | `0.287` | `Arm` segment length (`Shoulder` → `Elbow`) |
| `FOREARM_LEN` | `0.288` | `ForeArm` segment length (`Elbow` → `Wrist`) |
| `MAX_ARM_REACH` | `0.575` | `UPPER_ARM_LEN + FOREARM_LEN` (100% straight lock limit) |
| `SAFE_ARM_REACH` / `HARD_ARM_REACH` | `0.540` / `0.560` | Soft bend ceiling (`93.9%`) / hard sanity-check ceiling (`97.4%`) |
| `SPINE_SEG_HIPS_TO_SPINE` | `(0.000, 0.000, 0.105)` | `Hips` → `Spine` (receives **30%** of `spine_bend_deg`) |
| `SPINE_SEG_SPINE_TO_S1` | `(0.000, 0.000, 0.135)` | `Spine` → `Spine1` (receives **35%** of `spine_bend_deg`) |
| `SPINE_SEG_S1_TO_S2` | `(0.000, 0.000, 0.145)` | `Spine1` → `Spine2` (receives **35%** of `spine_bend_deg`) |
| `SPINE_SEG_S2_TO_NECK` | `(0.000, 0.000, 0.150)` | `Spine2` → `Neck` (receives **35%** of explicit `head_rot_deg`) |
| `SPINE_SEG_NECK_TO_HEAD` | `(0.000, 0.000, 0.100)` | `Neck` → `Head` (receives **65%** of explicit `head_rot_deg`, or `head_look_at`) |
| `HEAD_TO_CROWN` | `(0.000, 0.000, 0.217)` | `Head.head` → top of helmet/skull crown |
| `SHOULDER_FROM_S2_L / R` | `(±0.191, +0.057, +0.115)` | Glenohumeral shoulder socket (`Arm.head`) from `Spine2.head` (`+0.500 m` above `Hips` at rest) |
| `BOOT_BALL_LOCAL` | `(0.000, -0.130, -0.095)` | Forefoot ball pivot relative to ankle (`+0.032 m` sole rubber thickness to `Z=0`) |
| `BOOT_HEEL_LOCAL` | `(0.000, +0.055, -0.127)` | Rear heel sole contact point relative to ankle (`Z=0.000 m` when flat) |

### 0.3 Universal Character Height-Scaling Law (Any Character Height `H`)

Every canonical `1.850 m` pose scales cleanly to any squad member or enemy rig without re-authoring:

```text
H_SCALE   = H_char / 1.850                 # Vertical Z scale (e.g. Elena 1.740 -> 0.9405; Leo 1.820 -> 0.9838; Jax 1.950 -> 1.0541; Talia 1.680 -> 0.9081)
XY_SCALE  = H_SCALE (or 0.92 for slender female frame)
ARM_RATIO = char_max_arm_reach / 0.575     # Scale hand offsets relative to shoulder socket (e.g. Elena 0.468/0.575 = 0.814)
```

1. **Euler Rotations & Grip Presets:** Copy `hips_rot_deg`, `spine_bend_deg`, `head_rot_deg`, `foot_rot_deg`, `toe_bend_deg`, `palm_dir`, `palm_in`, and `grip` **1:1 unmodified** (angles and unit vectors are scale-invariant).
2. **Hips & Limb Poles:** Scale `(X, Y)` by `XY_SCALE` and `Z` relative to `floor_z` by `H_SCALE` (or proportional `char_rest_hips_z * (hips_z / 0.998)` for standing poses `hips_z > 0.72 m`).
3. **Flat Grounded Feet:** Whenever `|foot.pos.z - (floor_z + 0.127)| < 0.015 m`, snap `foot.pos.z = floor_z + char_rest_ankle_z` (e.g., `0.119 m` Elena, `0.118 m` Leo, `0.127 m` Marcus) so boots sit dead-flush on `Z = 0.000 m`.
4. **Floor-Bracing Hands:** Whenever `hand.pos.z <= floor_z + 0.140 m` (Pose `04` Left Hand, Pose `06` Left & Right Hands), clamp `hand.pos.z = max(floor_z + 0.055, hand.pos.z * 0.95)` and enable `auto_ground: true` so palms rest flush ON TOP of the floor with `0.0 cm` penetration.
5. **Verified Reference Cast Ratios:**
   - **Marcus ("Zero"):** `1.850 m` (`H_SCALE = 1.000`, `REST_ANKLE_Z = 0.127 m`, `MAX_ARM = 0.575 m`) — *Canonical Base*
   - **Jax:** `1.950 m` (`H_SCALE = 1.054`, `XY_SCALE = 1.054`) — *Featured on Pose 02 Sheet (`1.88 m` stance)*
   - **Leo ("Ghost"):** `1.820 m` (`XY_SCALE = 0.985`, `SZ = 0.967`, `REST_ANKLE_Z = 0.118 m`) — *Featured on Pose 03 (`1.68 m`) & Pose 06 (`0.88 m`) Sheets*
   - **Elena ("Sentry"):** `1.740 m` (`H_SCALE = 0.9405`, `XY_SCALE = 0.920`, `ARM_RATIO = 0.815`, `REST_ANKLE_Z = 0.119 m`) — *Featured on Pose 04 Sheet (`1.02 m` stance)*
   - **Talia:** `1.680 m` (`H_SCALE = 0.908`, `XY_SCALE = 0.900`) — *Featured on Pose 05 Sheet (`1.08 m` stance)*

### 0.4 Control Rig (`CTRL_*`), Mandatory IK Pre-Bend Seed & Axis Laws

| Control Bone | Parent | Target Deform Bone | Constraint / Axis Law |
| :--- | :--- | :--- | :--- |
| `CTRL_IK_Foot_L / R` | `None` (World) | `LeftLeg`/`RightLeg` (2-bone IK) + `LeftFoot`/`RightFoot` (`COPY_ROTATION` WORLD) | World XYZ ankle target + `(pitch, roll, yaw)` delta over rest flat foot. `pole_angle = +90.0°` on both legs (`chain_count=2`, `use_tail=True`, `iterations=140`). |
| `CTRL_Heel_Pivot_L / R` | `CTRL_IK_Foot_L / R` | Reference pivot | Anchored at rear sole heel on `Z = 0.000 m` (`-0.28 * foot_len` behind ankle along foot forward XY). |
| `CTRL_Toe_Roll_L / R` | `CTRL_IK_Foot_L / R` | `LeftToeBase`/`RightToeBase` (`COPY_ROTATION` WORLD) | **Local `+X` hinge:** `+toe_bend_deg` bends toes **UP** parallel to `Z = 0.000 m` at **any** foot yaw angle without sideways twist. |
| `CTRL_Pole_Knee_L / R` | `None` (World) | `LeftLeg`/`RightLeg` IK Pole | World XYZ knee direction vector (`>= 0.20 m` perpendicular to hip-ankle chord). |
| `CTRL_IK_Hand_L / R` | `None` (World) | `LeftForeArm`/`RightForeArm` (2-bone IK) + `LeftHand`/`RightHand` (`COPY_ROTATION` WORLD) | Exact orthonormal Mixamo Hand basis: **`+Y = palm_dir`** (wrist → fingertips), **`+Z = palm_in`** (palm normal / finger curl direction), **`+X = Y × Z`** (`-X` thumb on Left, `+X` thumb on Right). In `rig_ctrl_v2`: `LeftForeArm pole_angle = 0.0°`, `RightForeArm pole_angle = 180.0°`. |
| `CTRL_Hand_Socket_L / R` | `LeftHand`/`RightHand` | Child-Of prop/weapon lock | Placed inside palm pocket (`0.5 * (Hand.head + HandMiddle1.head) + 0.28 * hand_len * palm_in`, approx `+0.055 m` along `palm_dir`, `+0.025 m` along `palm_in`). |
| `CTRL_Pole_Elbow_L / R` | `None` (World) | `LeftForeArm`/`RightForeArm` IK Pole | World XYZ elbow direction vector (`>= 0.20 m` perpendicular to shoulder-wrist chord). |

**Mandatory Pre-Bend Seed (BEFORE every IK evaluation):** Mixamo T-pose arms are `100.000%` colinear (`180.0°`). Always seed pose-mode rotations before depsgraph IK evaluation to eliminate straight-arm IK singularities:
- `LeftForeArm`: `(0.0°, 0.0°, +38.0°)` | `RightForeArm`: `(0.0°, 0.0°, -38.0°)`
- `LeftLeg`: `(-22.0°, 0.0°, 0.0°)` | `RightLeg`: `(-22.0°, 0.0°, 0.0°)`

### 0.5 Verified 11-Preset 15-Bone Finger Articulation Library (`attach_hand_finger_armature.py`)

All 15 finger phalanges per hand (`Thumb1–3`, `Index1–3`, `Middle1–3`, `Ring1–3`, `Pinky1–3`) follow the locked Mixamo local axis sign law (`sign = +1.0` for **Left**, `sign = -1.0` for **Right**):
- **Index / Middle / Ring / Pinky (`1`, `2`, `3`):** Local **`+X`** (`+deg`) curls inward toward palm (`+Z`); `seg 1` adds splay on local `Z = spread * spread_map[finger] * sign` where `spread_map = {Index: +1.0, Middle: +0.25, Ring: -0.45, Pinky: -1.15}`.
- **Thumb (`1`, `2`, `3`) — Inward Opposition Law:** Local **`+X`** curls toward palm, while **`-Z` on LeftHand (`-deg * +1`) and `+Z` on RightHand (`-deg * -1`)** opposes the thumb **INWARD** across the palm:
  - `Thumb1`: `(t_cx, +14.0° * sign, -t_oz * sign)`
  - `Thumb2`: `(t_p, 0.0°, -0.35 * t_p * sign)`
  - `Thumb3`: `(t_d, 0.0°, -0.25 * t_d * sign)`

| # | Canonical Preset (`HAND_GRIP_PRESETS`) | `rig_ctrl_v2` Alias(es) | Index `(1,2,3°)` | Middle `(1,2,3°)` | Ring `(1,2,3°)` | Pinky `(1,2,3°)` | Thumb `(cx, oz, p, d°)` | Spread (`°`) |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `open_flat` | `open`, `flat_push` | `(-4, -2, -2)` | `(-4, -2, -2)` | `(-4, -2, -2)` | `(-4, -2, -2)` | `(4, 12, 0, 0)` | `6.0` |
| 2 | `relaxed` | `relaxed` | `(16, 18, 12)` | `(22, 24, 16)` | `(28, 30, 20)` | `(34, 34, 24)` | `(16, 22, 10, 8)` | `2.0` |
| 3 | `fist` | `fist` | `(82, 88, 68)` | `(86, 92, 72)` | `(88, 94, 74)` | `(90, 96, 76)` | `(36, 46, 34, 42)` | `0.0` |
| 4 | `rifle_grip_trigger` | `grip` | `(28, 44, 22)` | `(66, 74, 50)` | `(72, 78, 54)` | `(76, 82, 58)` | `(24, 44, 22, 18)` | `1.0` |
| 5 | `forend_cup` | `cup` | `(42, 52, 34)` | `(48, 58, 38)` | `(52, 60, 40)` | `(54, 62, 42)` | `(20, 34, 16, 12)` | `4.0` |
| 6 | `bow_riser` | `bow_riser` | `(46, 56, 36)` | `(62, 70, 48)` | `(68, 76, 52)` | `(72, 78, 54)` | `(26, 40, 20, 14)` | `2.0` |
| 7 | `bow_string_draw` | `bow_draw` | `(24, 74, 58)` | `(26, 76, 60)` | `(28, 76, 60)` | `(64, 78, 56)` | `(22, 36, 18, 14)` | `0.0` |
| 8 | `pinch_shell_injector` | `pinch` | `(46, 56, 32)` | `(50, 58, 34)` | `(68, 74, 52)` | `(74, 80, 56)` | `(34, 52, 26, 22)` | `1.0` |
| 9 | `c4_press` | `c4_press` | `(18, 22, 14)` | `(20, 24, 16)` | `(22, 26, 16)` | `(26, 28, 18)` | `(26, 38, 18, 12)` | `5.0` |
| 10 | `lever_pull` | `lever_pull` | `(70, 78, 56)` | `(74, 82, 60)` | `(76, 84, 62)` | `(78, 86, 64)` | `(32, 48, 30, 28)` | `0.0` |
| 11 | `drag_collar_grab` | `drag_collar_grab` | `(74, 82, 64)` | `(78, 86, 66)` | `(80, 88, 68)` | `(82, 90, 70)` | `(34, 46, 32, 34)` | `0.0` |

### 0.6 Shared Zero-Render 3D Audit Gate (`verify_all_poses` + `audit_pose_3d`)

Every pose in this document passes all 7 automated mathematical invariants:
1. **Reach Ceiling:** `d_leg <= 0.815 m` (safe) / `0.830 m` (hard); `d_arm <= 0.540 m` (safe) / `0.560 m` (hard).
2. **Joint Flexion Floor:** Knee & Elbow interior angles `>= 35.0°` (prevents hyper-crushed mesh fold).
3. **Floor Clearance:** `boot_z_min >= floor_z - 0.008 m`, `hand_z_min >= floor_z - 0.008 m`, `knee_z >= 0.080 m` (kneepad clearance), `crown_z >= 0.050 m`.
4. **Helmet Clearance:** `dist(hand_wrist, head_center) >= 0.180 m`.
5. **Pole Non-Collinearity:** Perpendicular distance from each pole target to limb root→target chord `>= 0.200 m`.
6. **3D Arm-to-Leg Capsule Clearance:** Minimum 3D segment distance across all 16 `(ArmSeg, LegSeg)` pairs `>= 8.8 cm` (standard poses `01–05`) and `>= 5.2 cm` (tight tuck Pose `06`).
7. **Prop OBB Penetration:** `<= 1.2 cm` (`0` clips; Poses `01–06` are unarmed/propless `prop: null, weapon: null`).

---

## 1. Action Pose 01 — Tactical Idle

- **Pose ID:** `01`
- **Slug:** `Pose_01_Tactical_Idle`
- **Reference Image:** `Pose_01_Tactical_Idle_BoneRig.png` (Hero shown: Marcus, `1.85 m` base, `1.82 m` stance)
- **Canonical Stance Height (`1.850 m` Base):** `1.820 m` (FK analytical `estTop = 1.819 m`, `crownZ = 1.819 m`)
- **Ground Floor Z:** `0.000 m` (`auto_ground: true`)
- **Facing / Coordinate Convention:** `-Y = Forward, +X = Left, -X = Right, +Z = Up`; Blueprint 3/4 Heading = `0.0°` (square-on forward alert stance; Canonical and Blueprint specs are identical).
- **Character Height Scaling Note:** Scale `hips_pos`, feet/hands, and poles by `H / 1.850` (`XY_SCALE` laterally, `ARM_RATIO` on hand offsets relative to shoulders) and lock both flat ankles to `char_rest_ankle_z` (e.g., `0.119 m` Elena, `0.118 m` Leo).

### Visual Rig Reference Summary
Upright, balanced combat-ready idle with helmet crown grazing the `1.82 m` metric bar. Both flat combat boots are planted shoulder-width on `Z = 0.000 m` with slight staggered readiness (Right foot `5.5 cm` ahead of origin, Left foot `3.5 cm` behind, mild external toe turnout). Knees remain athletically unlocked (`~152.5°` interior angle, `~27.5°` soft flexion) rather than hyper-extended. Elbows flare outward at chest height (`Z ≈ 1.23–1.24 m`) while both wrists lift forward in front of the MOLLE chest rig (`Z = 1.245–1.280 m`) ready to receive a primary weapon or transition cleanly into guard/run.

### Full Bone Transform Table (Canonical `-Y` Forward, `1.850 m` Base)

| Bone / Control | World Loc XYZ (m) | World Rot Euler XYZ (deg) | Pole Vector XYZ (m) | Segment Len / IK Reach & Angle | Control Mapping & Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Hips` | `(0.0000, 0.0000, 0.9700)` | `(3.00, 0.00, -4.00)` | — | Drop `-0.028 m` from rest | Root pelvis; subtle `-4°` fighting stance yaw |
| `Spine` | `(-0.0004, -0.0055, 1.0749)` | `(4.20, 0.08, -2.80)` | — | `0.105 m` from `Hips` | Receives 30% of `spine_bend_deg=(4,0,4)` |
| `Spine1` | `(-0.0007, -0.0154, 1.2095)` | `(5.60, 0.15, -1.40)` | — | `0.135 m` from `Spine` | Receives 35% of `spine_bend_deg` |
| `Spine2` | `(-0.0006, -0.0295, 1.3538)` | `(7.00, 0.19, 0.01)` | — | `0.145 m` from `Spine1` | Upper chest squared forward (`+7.0°` pitch, `0.0°` yaw) |
| `Neck` | `(-0.0001, -0.0478, 1.5027)` | `(7.00, 0.19, 0.01)` | — | `0.150 m` from `Spine2` | Inherits `Spine2` orientation (`head_look_at` mode) |
| `Head` | `(0.0002, -0.0599, 1.6019)` | `(-0.75, 0.00, 0.00)` | — | `0.100 m` from `Neck` | `head_look_at=(0.000, -4.500, 1.660)`; crown `(0.0002, -0.0571, 1.8189)` |
| `LeftShoulder` | `(0.0447, -0.0137, 1.4715)` | `(7.00, 0.19, 0.01)` | — | Clavicle `0.149 m` | Neutral clavicle (`(0,0,0)` delta) |
| `RightShoulder` | `(-0.0453, -0.0137, 1.4717)` | `(7.00, 0.19, 0.01)` | — | Clavicle `0.149 m` | Neutral clavicle (`(0,0,0)` delta) |
| `LeftUpLeg` | `(0.0999, -0.0052, 0.9360)` | IK Driven | — | `THIGH_LEN = 0.432 m` | Hip socket (`+X` anatomical Left) |
| `LeftLeg` (Knee) | `(0.1477, -0.0835, 0.5139)` | IK Driven | `CTRL_Pole_Knee_L`: `(0.2400, -0.7500, 0.5200)` | `SHIN_LEN = 0.405 m`; Reach `0.8127 m` (`97.1%`); **Knee `152.3°`** | Soft unlocked knee (`+0.514 m` Z) |
| `CTRL_IK_Foot_L` (`LeftFoot`) | `(0.1650, 0.0350, 0.1270)` | `(0.00, 0.00, 14.00)` | — | Flat boot `boot_z = 0.0000 m` | Dead-flat planted left combat boot, `+14°` outward turnout |
| `CTRL_Heel_Pivot_L` | `(0.1517, 0.0884, 0.0000)` | `(0.00, 0.00, 14.00)` | — | Child of `CTRL_IK_Foot_L` | Rear heel flush on `Z = 0.000 m` |
| `CTRL_Toe_Roll_L` (`LeftToeBase`) | `(0.1964, -0.0911, 0.0320)` | Local `+X = 0.0°` | — | `toe_bend_deg = 0.0°` | Flat sole contact across ball & toe box |
| `RightUpLeg` | `(-0.0996, 0.0088, 0.9360)` | IK Driven | — | `THIGH_LEN = 0.432 m` | Hip socket (`-X` anatomical Right) |
| `RightLeg` (Knee) | `(-0.1402, -0.1217, 0.5262)` | IK Driven | `CTRL_Pole_Knee_R`: `(-0.2300, -0.8200, 0.5200)` | `SHIN_LEN = 0.405 m`; Reach `0.8134 m` (`97.2%`); **Knee `152.7°`** | Slightly forward lead stance knee (`+0.526 m` Z) |
| `CTRL_IK_Foot_R` (`RightFoot`) | `(-0.1550, -0.0550, 0.1270)` | `(0.00, 0.00, -12.00)` | — | Flat boot `boot_z = 0.0000 m` | Dead-flat planted right combat boot, `-12°` outward turnout |
| `CTRL_Heel_Pivot_R` | `(-0.1436, -0.0012, 0.0000)` | `(0.00, 0.00, -12.00)` | — | Child of `CTRL_IK_Foot_R` | Rear heel flush on `Z = 0.000 m` |
| `CTRL_Toe_Roll_R` (`RightToeBase`) | `(-0.1820, -0.1822, 0.0320)` | Local `+X = 0.0°` | — | `toe_bend_deg = 0.0°` | Flat sole contact across ball & toe box |
| `LeftArm` | `(0.1908, 0.0131, 1.4743)` | IK Driven | — | `UPPER_ARM_LEN = 0.287 m` | Left shoulder socket |
| `LeftForeArm` (Elbow) | `(0.3111, -0.1036, 1.2413)` | IK Driven | `CTRL_Pole_Elbow_L`: `(0.5000, 0.1800, 1.1800)` | `FOREARM_LEN = 0.288 m`; Reach `0.4380 m` (`76.2%`); **Elbow `99.2°`** | Flared lateral guard elbow |
| `CTRL_IK_Hand_L` (`LeftHand`) | `(0.1800, -0.3600, 1.2450)` | `(178.3, 65.0, -28.7)` | — | Forearm-auto basis | `palm_dir=(-0.455, -0.890, 0.013)`, `palm_in=(-0.810, 0.408, -0.422)` |
| `CTRL_Hand_Socket_L` | `(0.1347, -0.3988, 1.2352)` | Inherits `LeftHand` | — | Palm grip center | Clear `33 cm` forward of chest rig |
| `RightArm` | `(-0.1912, 0.0130, 1.4755)` | IK Driven | — | `UPPER_ARM_LEN = 0.287 m` | Right shoulder socket |
| `RightForeArm` (Elbow) | `(-0.3063, -0.0895, 1.2334)` | IK Driven | `CTRL_Pole_Elbow_R`: `(-0.5000, 0.1800, 1.1800)` | `FOREARM_LEN = 0.288 m`; Reach `0.3896 m` (`67.8%`); **Elbow `85.3°`** | Tight combat-guard elbow bend |
| `CTRL_IK_Hand_R` (`RightHand`) | `(-0.1400, -0.3200, 1.2800)` | `(162.8, -56.9, 50.4)` | — | Forearm-auto basis | `palm_dir=(0.577, -0.800, 0.162)`, `palm_in=(0.739, 0.428, -0.521)` |
| `CTRL_Hand_Socket_R` | `(-0.0898, -0.3533, 1.2759)` | Inherits `RightHand` | — | Primary gold wrist ring | Elevated slightly above left hand at sternum ready height |

### 15-Bone Finger Preset (`Left` & `Right`: alias `"grip"` → `rifle_grip_trigger`)

| Finger | Left `1` (deg XYZ) | Left `2` (deg XYZ) | Left `3` (deg XYZ) | Right `1` (deg XYZ) | Right `2` (deg XYZ) | Right `3` (deg XYZ) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Thumb`** | `(24.0, +14.0, -44.0)` | `(22.0, 0.0, -7.7)` | `(18.0, 0.0, -4.5)` | `(24.0, -14.0, +44.0)` | `(22.0, 0.0, +7.7)` | `(18.0, 0.0, +4.5)` |
| **`Index`** | `(28.0, 0.0, +1.00)` | `(44.0, 0.0, 0.0)` | `(22.0, 0.0, 0.0)` | `(28.0, 0.0, -1.00)` | `(44.0, 0.0, 0.0)` | `(22.0, 0.0, 0.0)` |
| **`Middle`** | `(66.0, 0.0, +0.25)` | `(74.0, 0.0, 0.0)` | `(50.0, 0.0, 0.0)` | `(66.0, 0.0, -0.25)` | `(74.0, 0.0, 0.0)` | `(50.0, 0.0, 0.0)` |
| **`Ring`** | `(72.0, 0.0, -0.45)` | `(78.0, 0.0, 0.0)` | `(54.0, 0.0, 0.0)` | `(72.0, 0.0, +0.45)` | `(78.0, 0.0, 0.0)` | `(54.0, 0.0, 0.0)` |
| **`Pinky`** | `(76.0, 0.0, -1.15)` | `(82.0, 0.0, 0.0)` | `(58.0, 0.0, 0.0)` | `(76.0, 0.0, +1.15)` | `(82.0, 0.0, 0.0)` | `(58.0, 0.0, 0.0)` |

### Biomechanical & Anti-Collision Invariants
- **No Locked Knees:** Both legs sit at `0.813 m` (`97.1–97.2%` of `0.837 m` max reach, `<= 0.815 m` safe ceiling), guaranteeing visible `~27.5°` athletic knee bend (`152.3° / 152.7°` interior) and natural weight distribution.
- **No Chest-Rig Clipping:** Both wrists sit forward at `Y = -0.320 m / -0.360 m` (clear of MOLLE chest pouches at `Y ≈ -0.16 m`) with `85.3°` (Right) and `99.2°` (Left) crisp elbow bends (zero T-pose IK lock).
- **Clearances:** `boot_z = 0.000 m / 0.000 m`, `arm_leg_min = 37.5 cm` (`R_UpperArm <-> R_Thigh`, well above `8.8 cm` gate), `hand_to_head = (0.500 m, 0.437 m)` (`>= 0.180 m`).

### Machine-Readable JSON Specification (Pose 01)

```json
{
  "meta": {
    "id": "01",
    "slug": "Pose_01_Tactical_Idle",
    "title": "ACTION POSE 01 — TACTICAL IDLE",
    "reference_image": "Pose_01_Tactical_Idle_BoneRig.png",
    "reference_sheet_hero": "Marcus (1.85m base, 1.82m stance)",
    "canonical_base_height_m": 1.85,
    "stance_height_m": 1.82,
    "ground_floor_z_m": 0.0,
    "coordinate_convention": "-Y=Forward, +X=Left, -X=Right, +Z=Up, Euler=XYZ",
    "blueprint_heading_deg": 0.0
  },
  "canonical_spec": {
    "id": "01",
    "slug": "Pose_01_Tactical_Idle",
    "title": "ACTION POSE 01 — TACTICAL IDLE",
    "stance_height_m": 1.82,
    "hips_pos": [0.0, 0.0, 0.97],
    "hips_rot_deg": [3.0, 0.0, -4.0],
    "spine_bend_deg": [4.0, 0.0, 4.0],
    "head_look_at": [0.0, -4.5, 1.66],
    "left_foot": {
      "pos": [0.165, 0.035, 0.127],
      "pole": [0.24, -0.75, 0.52],
      "foot_rot_deg": [0.0, 0.0, 14.0],
      "toe_bend_deg": 0.0
    },
    "right_foot": {
      "pos": [-0.155, -0.055, 0.127],
      "pole": [-0.23, -0.82, 0.52],
      "foot_rot_deg": [0.0, 0.0, -12.0],
      "toe_bend_deg": 0.0
    },
    "left_hand": {
      "pos": [0.18, -0.36, 1.245],
      "pole": [0.5, 0.18, 1.18],
      "grip": "grip",
      "hand_rot_deg": [0.0, 0.0, 0.0]
    },
    "right_hand": {
      "pos": [-0.14, -0.32, 1.28],
      "pole": [-0.5, 0.18, 1.18],
      "grip": "grip",
      "hand_rot_deg": [0.0, 0.0, 0.0]
    },
    "prop": null,
    "weapon": null,
    "auto_ground": true,
    "cam": { "loc": [0.65, -5.65, 1.02], "target": [0.0, 0.0, 0.94], "lens": 50.0 }
  },
  "blueprint_34_oriented_spec": {
    "heading_deg": 0.0,
    "identical_to_canonical": true
  },
  "ctrl_bones_canonical": {
    "CTRL_IK_Foot_L": { "loc": [0.165, 0.035, 0.127], "rot_deg": [0.0, 0.0, 14.0] },
    "CTRL_Toe_Roll_L": { "local_x_deg": 0.0, "ball_world": [0.1964, -0.0911, 0.032] },
    "CTRL_Heel_Pivot_L": { "heel_world": [0.1517, 0.0884, 0.0] },
    "CTRL_Pole_Knee_L": { "loc": [0.24, -0.75, 0.52] },
    "CTRL_IK_Foot_R": { "loc": [-0.155, -0.055, 0.127], "rot_deg": [0.0, 0.0, -12.0] },
    "CTRL_Toe_Roll_R": { "local_x_deg": 0.0, "ball_world": [-0.182, -0.1822, 0.032] },
    "CTRL_Heel_Pivot_R": { "heel_world": [-0.1436, -0.0012, 0.0] },
    "CTRL_Pole_Knee_R": { "loc": [-0.23, -0.82, 0.52] },
    "CTRL_IK_Hand_L": {
      "loc": [0.18, -0.36, 1.245],
      "orientation_mode": "forearm_auto",
      "palm_dir": [-0.455, -0.89, 0.013],
      "palm_in": [-0.81, 0.408, -0.422],
      "world_euler_xyz_deg": [178.3, 65.0, -28.7],
      "finger_preset_ahfa": "rifle_grip_trigger"
    },
    "CTRL_Hand_Socket_L": { "approx_world": [0.1347, -0.3988, 1.2352] },
    "CTRL_Pole_Elbow_L": { "loc": [0.5, 0.18, 1.18] },
    "CTRL_IK_Hand_R": {
      "loc": [-0.14, -0.32, 1.28],
      "orientation_mode": "forearm_auto",
      "palm_dir": [0.577, -0.8, 0.162],
      "palm_in": [0.739, 0.428, -0.521],
      "world_euler_xyz_deg": [162.8, -56.9, 50.4],
      "finger_preset_ahfa": "rifle_grip_trigger"
    },
    "CTRL_Hand_Socket_R": { "approx_world": [-0.0898, -0.3533, 1.2759] },
    "CTRL_Pole_Elbow_R": { "loc": [-0.5, 0.18, 1.18] }
  },
  "fk_verification": {
    "est_top_z_m": 1.8189,
    "crown_z_m": 1.8189,
    "leg_reach_m": { "L": 0.8127, "R": 0.8134 },
    "knee_interior_deg": { "L": 152.3, "R": 152.7 },
    "arm_reach_m": { "L": 0.438, "R": 0.3896 },
    "elbow_interior_deg": { "L": 99.2, "R": 85.3 },
    "boot_z_m": { "L": 0.0, "R": 0.0 },
    "arm_leg_min_cm": 37.5,
    "arm_leg_pair": "R_UpperArm<->R_Thigh",
    "hand_to_head_m": { "L": 0.5, "R": 0.437 }
  }
}
```

---

## 2. Action Pose 02 — Tactical Combat Run

- **Pose ID:** `02`
- **Slug:** `Pose_02_Tactical_Run`
- **Reference Image:** `Pose_02_Tactical_Run_BoneRig.png` (Hero shown: Jax, `1.95 m` base, `1.88 m` stance = `96.4%` of base height)
- **Canonical Stance Height (`1.850 m` Base):** `1.760 m` (FK analytical `estTop = 1.749 m`, `crownZ = 1.749 m` = `94.5%` of base height)
- **Ground Floor Z:** `0.000 m` (`auto_ground: true`)
- **Facing / Coordinate Convention:** `-Y = Forward, +X = Left, -X = Right, +Z = Up`; Blueprint 3/4 Heading = `-24.0°` (turned 24° clockwise toward viewer's Left / `-X`).
- **Character Height Scaling Note:** Scale canonical `1.850 m` values by `H / 1.850` (e.g., to match Jax `1.950 m` on the reference sheet, multiply positions by `1.054` → stance height `~1.855–1.88 m`).

### Visual Rig Reference Summary
Dynamic mid-stride combat run with clear athletic forward lean (`+19.0°` combined hips + spine pitch) and counter-rotating hip/chest equilibrium (`+8.0°` hips yaw vs `-12.0°` spine yaw) while the head remains level on target (`-0.77°` pitch). **Stride-Phase Parity Note:** The Nano Banana sheet illustrates the Left-lead / Right-push-off half-cycle on Jax; the verified `marcus_poses_01_06.py` spec uses the exact reciprocal **Right-lead / Left-push-off** half-cycle (Right boot planted dead-flat forward at `Y = -0.265 m`, Left boot driving off the ball behind at `Y = +0.400 m` with `+45.0°` ankle pitch and `+30.0°` `CTRL_Toe_Roll_L` dorsiflexion; Left fist pumped forward-up at chest `Z = 1.245 m`, Right fist driving back at hip `Z = 1.085 m`). Both halves of the run cycle are exact `X`-mirror duals.

### Full Bone Transform Table (Canonical `-Y` Forward, `1.850 m` Base)

| Bone / Control | World Loc XYZ (m) | World Rot Euler XYZ (deg) | Pole Vector XYZ (m) | Segment Len / IK Reach & Angle | Control Mapping & Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Hips` | `(0.0000, 0.0000, 0.9220)` | `(11.00, 0.00, 8.00)` | — | Drop `-0.076 m` from rest | Athletic forward stride pelvis drop & `+8°` counter-yaw |
| `Spine` | `(0.0028, -0.0198, 1.0251)` | `(13.38, -0.33, 4.39)` | — | `0.105 m` from `Hips` | 30% of `spine_bend_deg=(8,0,-12)` |
| `Spine1` | `(0.0044, -0.0510, 1.1564)` | `(16.17, -0.55, 0.17)` | — | `0.135 m` from `Spine` | 35% of `spine_bend_deg` |
| `Spine2` | `(0.0032, -0.0914, 1.2957)` | `(18.97, -0.56, -4.06)` | — | `0.145 m` from `Spine1` | Upper chest drives forward `+19.0°` w/ `-4.1°` counter-twist |
| `Neck` | `(-0.0016, -0.1400, 1.4375)` | `(18.97, -0.56, -4.06)` | — | `0.150 m` from `Spine2` | Inherits `Spine2` (`head_look_at` mode) |
| `Head` | `(-0.0048, -0.1723, 1.5321)` | `(-0.77, 0.00, 0.06)` | — | `0.100 m` from `Neck` | `head_look_at=(0.000, -4.500, 1.590)`; crown `(-0.0048, -0.1694, 1.7491)` |
| `LeftShoulder` | `(0.0463, -0.1035, 1.4146)` | `(18.97, -0.56, -4.06)` | — | Clavicle `0.149 m` | Neutral clavicle |
| `RightShoulder` | `(-0.0435, -0.0971, 1.4137)` | `(18.97, -0.56, -4.06)` | — | Clavicle `0.149 m` | Neutral clavicle |
| `LeftUpLeg` | `(0.0981, 0.0203, 0.8886)` | IK Driven | — | `THIGH_LEN = 0.432 m` | Rear push-off hip socket |
| `LeftLeg` (Knee) | `(0.1597, 0.0915, 0.4670)` | IK Driven | `CTRL_Pole_Knee_L`: `(0.2100, -0.5500, 0.5000)` | `SHIN_LEN = 0.405 m`; Reach `0.7857 m` (`93.9%`); **Knee `139.7°`** | Trailing propulsion leg |
| `CTRL_IK_Foot_L` (`LeftFoot`) | `(0.1750, 0.4000, 0.2050)` | `(45.00, 0.00, 8.00)` | — | Push-off `boot_z = +0.0139 m` | Heel raised (`+45°` plantarflex), weight driving off ball |
| `CTRL_Heel_Pivot_L` | `(0.1571, 0.5274, 0.1541)` | `(45.00, 0.00, 8.00)` | — | Child of `CTRL_IK_Foot_L` | Heel lifted `15.4 cm` above ground |
| `CTRL_Toe_Roll_L` (`LeftToeBase`) | `(0.1784, 0.3755, 0.0459)` | Local `+X = +30.0°` | — | `toe_bend_deg = +30.0°` | Toes dorsiflexed flat onto floor along foot's local ball hinge |
| `RightUpLeg` | `(-0.0999, -0.0075, 0.8886)` | IK Driven | — | `THIGH_LEN = 0.432 m` | Forward planted hip socket |
| `RightLeg` (Knee) | `(-0.1374, -0.2473, 0.5312)` | IK Driven | `CTRL_Pole_Knee_R`: `(-0.2100, -0.9800, 0.5100)` | `SHIN_LEN = 0.405 m`; Reach `0.8059 m` (`96.3%`); **Knee `148.6°`** | Lead shock-absorbing stance knee |
| `CTRL_IK_Foot_R` (`RightFoot`) | `(-0.1550, -0.2650, 0.1270)` | `(0.00, 0.00, -6.00)` | — | Flat boot `boot_z = 0.0000 m` | Lead boot planted dead-flat on `Z = 0.000 m` |
| `CTRL_Heel_Pivot_R` | `(-0.1493, -0.2103, 0.0000)` | `(0.00, 0.00, -6.00)` | — | Child of `CTRL_IK_Foot_R` | Rear heel flush on `Z = 0.000 m` |
| `CTRL_Toe_Roll_R` (`RightToeBase`) | `(-0.1686, -0.3943, 0.0320)` | Local `+X = 0.0°` | — | `toe_bend_deg = 0.0°` | Full flat sole contact |
| `LeftArm` | `(0.1937, -0.0884, 1.4248)` | IK Driven | — | `UPPER_ARM_LEN = 0.287 m` | Lead forward-pumping shoulder |
| `LeftForeArm` (Elbow) | `(0.2861, -0.1675, 1.1649)` | IK Driven | `CTRL_Pole_Elbow_L`: `(0.4800, 0.2400, 0.9600)` | `FOREARM_LEN = 0.288 m`; Reach `0.3817 m` (`66.4%`); **Elbow `83.2°`** | Tight athletic forward arm swing |
| `CTRL_IK_Hand_L` (`LeftHand`) | `(0.1850, -0.4250, 1.2450)` | `(147.5, 58.8, -50.0)` | — | Forearm-auto basis | `palm_dir=(-0.351, -0.894, 0.278)`, `palm_in=(-0.875, 0.208, -0.437)` |
| `CTRL_Hand_Socket_L` | `(0.1438, -0.4690, 1.2494)` | Inherits `LeftHand` | — | Forward chest-level fist | Clear forward of chest rig |
| `RightArm` | `(-0.1874, -0.0613, 1.4211)` | IK Driven | — | `UPPER_ARM_LEN = 0.287 m` | Rear back-swing shoulder |
| `RightForeArm` (Elbow) | `(-0.2886, 0.2014, 1.3656)` | IK Driven | `CTRL_Pole_Elbow_R`: `(-0.4200, 0.5800, 1.1800)` | `FOREARM_LEN = 0.288 m`; Reach `0.4080 m` (`71.0%`); **Elbow `90.4°`** | Elbow driven cleanly behind torso (`Y = +0.201 m`) |
| `CTRL_IK_Hand_R` (`RightHand`) | `(-0.2350, 0.1650, 1.0850)` | `(-79.1, -7.2, -91.2)` | — | Forearm-auto basis | `palm_dir=(0.186, -0.126, -0.974)`, `palm_in=(0.982, 0.004, 0.187)` |
| `CTRL_Hand_Socket_R` | `(-0.2002, 0.1581, 1.0361)` | Inherits `RightHand` | — | Rear waist-level fist | Clear behind right hip |

### 15-Bone Finger Preset (`Left` & `Right`: `"fist"` → `fist`)

| Finger | Left `1` (deg XYZ) | Left `2` (deg XYZ) | Left `3` (deg XYZ) | Right `1` (deg XYZ) | Right `2` (deg XYZ) | Right `3` (deg XYZ) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Thumb`** | `(36.0, +14.0, -46.0)` | `(34.0, 0.0, -11.9)` | `(42.0, 0.0, -10.5)` | `(36.0, -14.0, +46.0)` | `(34.0, 0.0, +11.9)` | `(42.0, 0.0, +10.5)` |
| **`Index`** | `(82.0, 0.0, 0.0)` | `(88.0, 0.0, 0.0)` | `(68.0, 0.0, 0.0)` | `(82.0, 0.0, 0.0)` | `(88.0, 0.0, 0.0)` | `(68.0, 0.0, 0.0)` |
| **`Middle`** | `(86.0, 0.0, 0.0)` | `(92.0, 0.0, 0.0)` | `(72.0, 0.0, 0.0)` | `(86.0, 0.0, 0.0)` | `(92.0, 0.0, 0.0)` | `(72.0, 0.0, 0.0)` |
| **`Ring`** | `(88.0, 0.0, 0.0)` | `(94.0, 0.0, 0.0)` | `(74.0, 0.0, 0.0)` | `(88.0, 0.0, 0.0)` | `(94.0, 0.0, 0.0)` | `(74.0, 0.0, 0.0)` |
| **`Pinky`** | `(90.0, 0.0, 0.0)` | `(96.0, 0.0, 0.0)` | `(76.0, 0.0, 0.0)` | `(90.0, 0.0, 0.0)` | `(96.0, 0.0, 0.0)` | `(76.0, 0.0, 0.0)` |

### Biomechanical & Anti-Collision Invariants
- **Grounded Contact Phase (Zero Airborne Flight Float):** Right boot sits dead-flat on `Z = 0.000 m` while trailing Left forefoot stays cleanly grounded (`est boot_z = +0.0139 m`, zero sub-floor penetration) with `+30.0°` local `+X` `CTRL_Toe_Roll_L` hinge preventing sideways toe distortion under `-16°` oriented foot yaw.
- **Reciprocal Arm-Leg Mechanics:** Opposite arm/leg drive (Right leg forward + Left arm forward; Left leg back + Right arm back) with crisp `83.2° / 90.4°` elbows prevents robotic straight-arm silhouette and rigid chestplate bulging on Meshy/Kevlar vests.
- **Clearances:** `arm_leg_min = 29.4 cm` (`R_ForeArm <-> R_Thigh`, `>= 8.8 cm`), `hand_to_head = (0.427 m, 0.606 m)` (`>= 0.180 m`), `knee_z = (0.467 m, 0.531 m)` (`>= 0.080 m`).

### Machine-Readable JSON Specification (Pose 02)

```json
{
  "meta": {
    "id": "02",
    "slug": "Pose_02_Tactical_Run",
    "title": "ACTION POSE 02 — TACTICAL RUN",
    "reference_image": "Pose_02_Tactical_Run_BoneRig.png",
    "reference_sheet_hero": "Jax (1.95m base, 1.88m stance; opposite stride-phase mirror)",
    "canonical_base_height_m": 1.85,
    "stance_height_m": 1.76,
    "ground_floor_z_m": 0.0,
    "coordinate_convention": "-Y=Forward, +X=Left, -X=Right, +Z=Up, Euler=XYZ",
    "blueprint_heading_deg": -24.0
  },
  "canonical_spec": {
    "id": "02",
    "slug": "Pose_02_Tactical_Run",
    "title": "ACTION POSE 02 — TACTICAL RUN",
    "stance_height_m": 1.76,
    "hips_pos": [0.0, 0.0, 0.922],
    "hips_rot_deg": [11.0, 0.0, 8.0],
    "spine_bend_deg": [8.0, 0.0, -12.0],
    "head_look_at": [0.0, -4.5, 1.59],
    "left_foot": {
      "pos": [0.175, 0.4, 0.205],
      "pole": [0.21, -0.55, 0.5],
      "foot_rot_deg": [45.0, 0.0, 8.0],
      "toe_bend_deg": 30.0
    },
    "right_foot": {
      "pos": [-0.155, -0.265, 0.127],
      "pole": [-0.21, -0.98, 0.51],
      "foot_rot_deg": [0.0, 0.0, -6.0],
      "toe_bend_deg": 0.0
    },
    "left_hand": {
      "pos": [0.185, -0.425, 1.245],
      "pole": [0.48, 0.24, 0.96],
      "grip": "fist",
      "hand_rot_deg": [0.0, 0.0, 0.0]
    },
    "right_hand": {
      "pos": [-0.235, 0.165, 1.085],
      "pole": [-0.42, 0.58, 1.18],
      "grip": "fist",
      "hand_rot_deg": [0.0, 0.0, 0.0]
    },
    "prop": null,
    "weapon": null,
    "auto_ground": true,
    "cam": { "loc": [0.85, -5.55, 1.0], "target": [0.0, 0.0, 0.92], "lens": 50.0 }
  },
  "blueprint_34_oriented_spec": {
    "heading_deg": -24.0,
    "hips_pos": [0.0, 0.0, 0.922],
    "hips_rot_deg": [11.0, 0.0, -16.0],
    "spine_bend_deg": [7.31, -3.25, -12.07],
    "head_look_at": [-1.8303, -4.111, 1.59],
    "left_foot": {
      "pos": [0.3226, 0.2942, 0.205],
      "pole": [-0.0319, -0.5879, 0.5],
      "foot_rot_deg": [45.0, 0.0, -16.0],
      "toe_bend_deg": 30.0
    },
    "right_foot": {
      "pos": [-0.2494, -0.179, 0.127],
      "pole": [-0.5904, -0.8099, 0.51],
      "foot_rot_deg": [0.0, 0.0, -30.0],
      "toe_bend_deg": 0.0
    },
    "left_hand": {
      "pos": [-0.0039, -0.4635, 1.245],
      "pole": [0.5361, 0.024, 0.96],
      "grip": "fist",
      "hand_rot_deg": [0.0, 0.0, 0.0]
    },
    "right_hand": {
      "pos": [-0.1476, 0.2463, 1.085],
      "pole": [-0.1478, 0.7007, 1.18],
      "grip": "fist",
      "hand_rot_deg": [0.0, 0.0, 0.0]
    }
  },
  "ctrl_bones_canonical": {
    "CTRL_IK_Foot_L": { "loc": [0.175, 0.4, 0.205], "rot_deg": [45.0, 0.0, 8.0] },
    "CTRL_Toe_Roll_L": { "local_x_deg": 30.0, "ball_world": [0.1784, 0.3755, 0.0459] },
    "CTRL_Heel_Pivot_L": { "heel_world": [0.1571, 0.5274, 0.1541] },
    "CTRL_Pole_Knee_L": { "loc": [0.21, -0.55, 0.5] },
    "CTRL_IK_Foot_R": { "loc": [-0.155, -0.265, 0.127], "rot_deg": [0.0, 0.0, -6.0] },
    "CTRL_Toe_Roll_R": { "local_x_deg": 0.0, "ball_world": [-0.1686, -0.3943, 0.032] },
    "CTRL_Heel_Pivot_R": { "heel_world": [-0.1493, -0.2103, 0.0] },
    "CTRL_Pole_Knee_R": { "loc": [-0.21, -0.98, 0.51] },
    "CTRL_IK_Hand_L": {
      "loc": [0.185, -0.425, 1.245],
      "orientation_mode": "forearm_auto",
      "palm_dir": [-0.351, -0.894, 0.278],
      "palm_in": [-0.875, 0.208, -0.437],
      "world_euler_xyz_deg": [147.5, 58.8, -50.0],
      "finger_preset_ahfa": "fist"
    },
    "CTRL_Hand_Socket_L": { "approx_world": [0.1438, -0.469, 1.2494] },
    "CTRL_Pole_Elbow_L": { "loc": [0.48, 0.24, 0.96] },
    "CTRL_IK_Hand_R": {
      "loc": [-0.235, 0.165, 1.085],
      "orientation_mode": "forearm_auto",
      "palm_dir": [0.186, -0.126, -0.974],
      "palm_in": [0.982, 0.004, 0.187],
      "world_euler_xyz_deg": [-79.1, -7.2, -91.2],
      "finger_preset_ahfa": "fist"
    },
    "CTRL_Hand_Socket_R": { "approx_world": [-0.2002, 0.1581, 1.0361] },
    "CTRL_Pole_Elbow_R": { "loc": [-0.42, 0.58, 1.18] }
  },
  "fk_verification": {
    "est_top_z_m": 1.7491,
    "crown_z_m": 1.7491,
    "leg_reach_m": { "L": 0.7857, "R": 0.8059 },
    "knee_interior_deg": { "L": 139.7, "R": 148.6 },
    "arm_reach_m": { "L": 0.3817, "R": 0.408 },
    "elbow_interior_deg": { "L": 83.2, "R": 90.4 },
    "boot_z_m": { "L": 0.0139, "R": 0.0 },
    "arm_leg_min_cm": 29.4,
    "arm_leg_pair": "R_ForeArm<->R_Thigh",
    "hand_to_head_m": { "L": 0.427, "R": 0.606 }
  }
}
```

---

## 3. Action Pose 03 — Tactical Sprint

- **Pose ID:** `03`
- **Slug:** `Pose_03_Tactical_Sprint`
- **Reference Image:** `Pose_03_Tactical_Sprint_BoneRig.png` (Hero shown: Leo, `1.82 m` base, `1.68 m` stance)
- **Canonical Stance Height (`1.850 m` Base):** `1.680 m` (FK analytical `estTop = 1.678 m`, `crownZ = 1.678 m`)
- **Ground Floor Z:** `0.000 m` (`auto_ground: true`)
- **Facing / Coordinate Convention:** `-Y = Forward, +X = Left, -X = Right, +Z = Up`; Blueprint 3/4 Heading = `-34.0°` (angled 34° clockwise toward viewer's Left / `-X`).
- **Character Height Scaling Note:** Scale `hips_pos`, feet/hands, and poles by `H / 1.850` (for Leo `1.820 m`: `XY = 0.985`, `SZ = 0.967` yields `~1.65–1.68 m` sprint peak). Keep `RightFoot` rear forefoot contact above `Z = 0.000 m`.

### Visual Rig Reference Summary
Explosive high-velocity tactical sprint matching the Nano Banana Left/Right polarity 1-to-1. The pelvis drops to `Z = 0.892 m` with aggressive `+31.9°` cumulative forward torso pitch (`+16°` hips + `+16°` spine) and counter-twist (`-10°` hips yaw vs `+14°` spine yaw) while the head stays locked forward (`-1.2°` pitch). The **Left (Blue) knee drives high forward** (`Z = 0.689 m`, `99.7°` knee bend, airborne dorsiflexed boot at `boot_z = +0.160 m`), while the **Right (Orange) leg extends powerfully backward** (`Y = +0.455 m`, `+48.0°` ankle plantarflex + `+24.0°` `CTRL_Toe_Roll_R` push-off). Both arms pump hard in tight sprint flexion: **Right (Orange) fist driven high toward chin/shoulder** (`Z = 1.320 m`, sharp `58.4°` elbow bend) and **Left (Blue) fist whipped behind the hip** (`Y = +0.175 m`, elbow raised high-back `Z = 1.408 m`, `88.5°` bend).

### Full Bone Transform Table (Canonical `-Y` Forward, `1.850 m` Base)

| Bone / Control | World Loc XYZ (m) | World Rot Euler XYZ (deg) | Pole Vector XYZ (m) | Segment Len / IK Reach & Angle | Control Mapping & Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Hips` | `(0.0000, 0.0000, 0.8920)` | `(16.00, 0.00, -10.00)` | — | Drop `-0.106 m` from rest | Deep sprint drive pelvis |
| `Spine` | `(-0.0050, -0.0285, 0.9929)` | `(20.73, 0.83, -5.77)` | — | `0.105 m` from `Hips` | 30% of `spine_bend_deg=(16,0,14)` |
| `Spine1` | `(-0.0080, -0.0762, 1.1192)` | `(26.30, 1.39, -0.76)` | — | `0.135 m` from `Spine` | 35% of `spine_bend_deg` |
| `Spine2` | `(-0.0057, -0.1405, 1.2491)` | `(31.90, 1.46, 4.28)` | — | `0.145 m` from `Spine1` | Aggressive `+31.9°` forward sprint lean |
| `Neck` | `(0.0035, -0.2193, 1.3764)` | `(31.90, 1.46, 4.28)` | — | `0.150 m` from `Spine2` | Inherits `Spine2` (`head_look_at` mode) |
| `Head` | `(0.0096, -0.2719, 1.4613)` | `(-1.20, 0.00, -0.13)` | — | `0.100 m` from `Neck` | `head_look_at=(0.000, -4.500, 1.550)`; crown `(0.0096, -0.2673, 1.6783)` |
| `LeftShoulder` | `(0.0447, -0.1721, 1.3614)` | `(31.90, 1.46, 4.28)` | — | Clavicle `0.149 m` | Neutral clavicle |
| `RightShoulder` | `(-0.0450, -0.1789, 1.3637)` | `(31.90, 1.46, 4.28)` | — | Clavicle `0.149 m` | Neutral clavicle |
| `LeftUpLeg` | `(0.1001, -0.0081, 0.8593)` | IK Driven | — | `THIGH_LEN = 0.432 m` | High-knee drive hip socket |
| `LeftLeg` (Knee) | `(0.1187, -0.4046, 0.6888)` | IK Driven | `CTRL_Pole_Knee_L`: `(0.1500, -1.0800, 0.6800)` | `SHIN_LEN = 0.405 m`; Reach `0.6402 m` (`76.5%`); **Knee `99.7°`** | Explosive forward knee drive (`Z = 0.689 m`) |
| `CTRL_IK_Foot_L` (`LeftFoot`) | `(0.1150, -0.3100, 0.2950)` | `(-10.00, 0.00, 2.00)` | — | Airborne `boot_z = +0.1604 m` | Dorsiflexed (`-10°`) airborne lead boot |
| `CTRL_Heel_Pivot_L` | `(0.1139, -0.2779, 0.1604)` | `(-10.00, 0.00, 2.00)` | — | Child of `CTRL_IK_Foot_L` | `16.0 cm` airborne clearance |
| `CTRL_Toe_Roll_L` (`LeftToeBase`) | `(0.1200, -0.4544, 0.2240)` | Local `+X = 0.0°` | — | `toe_bend_deg = 0.0°` | Stiff neutral airborne toe box |
| `RightUpLeg` | `(-0.0969, 0.0266, 0.8593)` | IK Driven | — | `THIGH_LEN = 0.432 m` | Rear sprint propulsion hip socket |
| `RightLeg` (Knee) | `(-0.1260, 0.1311, 0.4412)` | IK Driven | `CTRL_Pole_Knee_R`: `(-0.1500, -0.4500, 0.6200)` | `SHIN_LEN = 0.405 m`; Reach `0.7885 m` (`94.2%`); **Knee `140.8°`** | Extended rear drive leg |
| `CTRL_IK_Foot_R` (`RightFoot`) | `(-0.1250, 0.4550, 0.1980)` | `(48.00, 0.00, -4.00)` | — | Push-off `boot_z = +0.0058 m` | High heel push-off (`+48°` plantarflex) |
| `CTRL_Heel_Pivot_R` | `(-0.1158, 0.5859, 0.1539)` | `(48.00, 0.00, -4.00)` | — | Child of `CTRL_IK_Foot_R` | Heel lifted `15.4 cm` |
| `CTRL_Toe_Roll_R` (`RightToeBase`) | `(-0.1261, 0.4387, 0.0378)` | Local `+X = +24.0°` | — | `toe_bend_deg = +24.0°` | Ball-of-foot push-off toe hinge parallel to `Z = 0` |
| `LeftArm` | `(0.1889, -0.1384, 1.3720)` | IK Driven | — | `UPPER_ARM_LEN = 0.287 m` | Rear back-drive shoulder |
| `LeftForeArm` (Elbow) | `(0.2642, 0.1362, 1.4083)` | IK Driven | `CTRL_Pole_Elbow_L`: `(0.4400, 0.7600, 1.5200)` | `FOREARM_LEN = 0.288 m`; Reach `0.4011 m` (`69.8%`); **Elbow `88.5°`** | High-back sprint elbow drive (`Z = 1.408 m`) |
| `CTRL_IK_Hand_L` (`LeftHand`) | `(0.2300, 0.1750, 1.1250)` | `(-84.3, -8.6, 97.6)` | — | Forearm-auto basis | `palm_dir=(-0.119, 0.135, -0.984)`, `palm_in=(-0.984, -0.147, 0.099)` |
| `CTRL_Hand_Socket_L` | `(0.1989, 0.1787, 1.0734)` | Inherits `LeftHand` | — | Trailing clenched fist | Cleanly behind left hip |
| `RightArm` | `(-0.1919, -0.1669, 1.3817)` | IK Driven | — | `UPPER_ARM_LEN = 0.287 m` | Forward high-pump shoulder |
| `RightForeArm` (Elbow) | `(-0.2429, -0.2522, 1.1125)` | IK Driven | `CTRL_Pole_Elbow_R`: `(-0.3800, 0.1800, 0.7200)` | `FOREARM_LEN = 0.288 m`; Reach `0.2805 m` (`48.8%`); **Elbow `58.4°`** | Elbow pulled low-back (`Z = 1.113 m`) preventing straight-arm wing |
| `CTRL_IK_Hand_R` (`RightHand`) | `(-0.1750, -0.4400, 1.3200)` | `(113.8, -38.0, 74.3)` | — | Forearm-auto basis | `palm_dir=(0.236, -0.652, 0.721)`, `palm_in=(0.948, -0.009, -0.318)` |
| `CTRL_Hand_Socket_R` | `(-0.1383, -0.4761, 1.3517)` | Inherits `RightHand` | — | Primary forward fist | Pumped up near right jaw/shoulder (`0.287 m` clear of helmet) |

### 15-Bone Finger Preset (`Left` & `Right`: `"fist"` → `fist`)

| Finger | Left `1` (deg XYZ) | Left `2` (deg XYZ) | Left `3` (deg XYZ) | Right `1` (deg XYZ) | Right `2` (deg XYZ) | Right `3` (deg XYZ) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Thumb`** | `(36.0, +14.0, -46.0)` | `(34.0, 0.0, -11.9)` | `(42.0, 0.0, -10.5)` | `(36.0, -14.0, +46.0)` | `(34.0, 0.0, +11.9)` | `(42.0, 0.0, +10.5)` |
| **`Index`** | `(82.0, 0.0, 0.0)` | `(88.0, 0.0, 0.0)` | `(68.0, 0.0, 0.0)` | `(82.0, 0.0, 0.0)` | `(88.0, 0.0, 0.0)` | `(68.0, 0.0, 0.0)` |
| **`Middle`** | `(86.0, 0.0, 0.0)` | `(92.0, 0.0, 0.0)` | `(72.0, 0.0, 0.0)` | `(86.0, 0.0, 0.0)` | `(92.0, 0.0, 0.0)` | `(72.0, 0.0, 0.0)` |
| **`Ring`** | `(88.0, 0.0, 0.0)` | `(94.0, 0.0, 0.0)` | `(74.0, 0.0, 0.0)` | `(88.0, 0.0, 0.0)` | `(94.0, 0.0, 0.0)` | `(74.0, 0.0, 0.0)` |
| **`Pinky`** | `(90.0, 0.0, 0.0)` | `(96.0, 0.0, 0.0)` | `(76.0, 0.0, 0.0)` | `(90.0, 0.0, 0.0)` | `(96.0, 0.0, 0.0)` | `(76.0, 0.0, 0.0)` |

### Biomechanical & Anti-Collision Invariants
- **Anti-Chestplate-Bulge & Elbow-Flex Invariant:** Pulling `CTRL_Pole_Elbow_R` down-back `(-0.380, 0.180, 0.720)` yields a crisp `58.4°` forward sprint elbow bend with zero stiff sideways arm fling and zero upper-right ballistic plate deformation when rigid-gear skinning firewall (`0.000` Arm weight on chestplate straps) is applied.
- **Planted Propulsion Anchor:** Even during an explosive sprint peak (`LeftFoot` airborne `+16.0 cm`), `RightFoot` maintains solid forefoot contact (`est boot_z = +0.0058 m`) with `+24.0°` `CTRL_Toe_Roll_R` dorsiflexion so the character never floats like a mid-air flight frame.
- **Clearances:** `arm_leg_min = 34.8 cm` (`L_ForeArm <-> L_Thigh`, `>= 8.8 cm`), `hand_to_head = (0.601 m, 0.287 m)` (`>= 0.180 m`), `knee_z = (0.689 m, 0.441 m)`.

### Machine-Readable JSON Specification (Pose 03)

```json
{
  "meta": {
    "id": "03",
    "slug": "Pose_03_Tactical_Sprint",
    "title": "ACTION POSE 03 — TACTICAL SPRINT",
    "reference_image": "Pose_03_Tactical_Sprint_BoneRig.png",
    "reference_sheet_hero": "Leo (1.82m base, 1.68m stance)",
    "canonical_base_height_m": 1.85,
    "stance_height_m": 1.68,
    "ground_floor_z_m": 0.0,
    "coordinate_convention": "-Y=Forward, +X=Left, -X=Right, +Z=Up, Euler=XYZ",
    "blueprint_heading_deg": -34.0
  },
  "canonical_spec": {
    "id": "03",
    "slug": "Pose_03_Tactical_Sprint",
    "title": "ACTION POSE 03 — TACTICAL SPRINT",
    "stance_height_m": 1.68,
    "hips_pos": [0.0, 0.0, 0.892],
    "hips_rot_deg": [16.0, 0.0, -10.0],
    "spine_bend_deg": [16.0, 0.0, 14.0],
    "head_look_at": [0.0, -4.5, 1.55],
    "left_foot": {
      "pos": [0.115, -0.31, 0.295],
      "pole": [0.15, -1.08, 0.68],
      "foot_rot_deg": [-10.0, 0.0, 2.0],
      "toe_bend_deg": 0.0
    },
    "right_foot": {
      "pos": [-0.125, 0.455, 0.198],
      "pole": [-0.15, -0.45, 0.62],
      "foot_rot_deg": [48.0, 0.0, -4.0],
      "toe_bend_deg": 24.0
    },
    "left_hand": {
      "pos": [0.23, 0.175, 1.125],
      "pole": [0.44, 0.76, 1.52],
      "grip": "fist",
      "hand_rot_deg": [0.0, 0.0, 0.0]
    },
    "right_hand": {
      "pos": [-0.175, -0.44, 1.32],
      "pole": [-0.38, 0.18, 0.72],
      "grip": "fist",
      "hand_rot_deg": [0.0, 0.0, 0.0]
    },
    "prop": null,
    "weapon": null,
    "auto_ground": true,
    "cam": { "loc": [0.8, -5.55, 0.98], "target": [0.0, 0.0, 0.88], "lens": 50.0 }
  },
  "blueprint_34_oriented_spec": {
    "heading_deg": -34.0,
    "hips_pos": [0.0, 0.0, 0.892],
    "hips_rot_deg": [16.0, 0.0, -44.0],
    "spine_bend_deg": [13.28, -8.94, 13.64],
    "head_look_at": [-2.5164, -3.7307, 1.55],
    "left_foot": {
      "pos": [-0.078, -0.3213, 0.295],
      "pole": [-0.4796, -0.9792, 0.68],
      "foot_rot_deg": [-10.0, 0.0, -32.0],
      "toe_bend_deg": 0.0
    },
    "right_foot": {
      "pos": [0.1508, 0.4471, 0.198],
      "pole": [-0.376, -0.2892, 0.62],
      "foot_rot_deg": [48.0, 0.0, -38.0],
      "toe_bend_deg": 24.0
    },
    "left_hand": {
      "pos": [0.2885, 0.0165, 1.125],
      "pole": [0.7898, 0.384, 1.52],
      "grip": "fist",
      "hand_rot_deg": [0.0, 0.0, 0.0]
    },
    "right_hand": {
      "pos": [-0.3911, -0.2669, 1.32],
      "pole": [-0.2144, 0.3617, 0.72],
      "grip": "fist",
      "hand_rot_deg": [0.0, 0.0, 0.0]
    }
  },
  "ctrl_bones_canonical": {
    "CTRL_IK_Foot_L": { "loc": [0.115, -0.31, 0.295], "rot_deg": [-10.0, 0.0, 2.0] },
    "CTRL_Toe_Roll_L": { "local_x_deg": 0.0, "ball_world": [0.12, -0.4544, 0.224] },
    "CTRL_Heel_Pivot_L": { "heel_world": [0.1139, -0.2779, 0.1604] },
    "CTRL_Pole_Knee_L": { "loc": [0.15, -1.08, 0.68] },
    "CTRL_IK_Foot_R": { "loc": [-0.125, 0.455, 0.198], "rot_deg": [48.0, 0.0, -4.0] },
    "CTRL_Toe_Roll_R": { "local_x_deg": 24.0, "ball_world": [-0.1261, 0.4387, 0.0378] },
    "CTRL_Heel_Pivot_R": { "heel_world": [-0.1158, 0.5859, 0.1539] },
    "CTRL_Pole_Knee_R": { "loc": [-0.15, -0.45, 0.62] },
    "CTRL_IK_Hand_L": {
      "loc": [0.23, 0.175, 1.125],
      "orientation_mode": "forearm_auto",
      "palm_dir": [-0.119, 0.135, -0.984],
      "palm_in": [-0.984, -0.147, 0.099],
      "world_euler_xyz_deg": [-84.3, -8.6, 97.6],
      "finger_preset_ahfa": "fist"
    },
    "CTRL_Hand_Socket_L": { "approx_world": [0.1989, 0.1787, 1.0734] },
    "CTRL_Pole_Elbow_L": { "loc": [0.44, 0.76, 1.52] },
    "CTRL_IK_Hand_R": {
      "loc": [-0.175, -0.44, 1.32],
      "orientation_mode": "forearm_auto",
      "palm_dir": [0.236, -0.652, 0.721],
      "palm_in": [0.948, -0.009, -0.318],
      "world_euler_xyz_deg": [113.8, -38.0, 74.3],
      "finger_preset_ahfa": "fist"
    },
    "CTRL_Hand_Socket_R": { "approx_world": [-0.1383, -0.4761, 1.3517] },
    "CTRL_Pole_Elbow_R": { "loc": [-0.38, 0.18, 0.72] }
  },
  "fk_verification": {
    "est_top_z_m": 1.6783,
    "crown_z_m": 1.6783,
    "leg_reach_m": { "L": 0.6402, "R": 0.7885 },
    "knee_interior_deg": { "L": 99.7, "R": 140.8 },
    "arm_reach_m": { "L": 0.4011, "R": 0.2805 },
    "elbow_interior_deg": { "L": 88.5, "R": 58.4 },
    "boot_z_m": { "L": 0.1604, "R": 0.0058 },
    "arm_leg_min_cm": 34.8,
    "arm_leg_pair": "L_ForeArm<->L_Thigh",
    "hand_to_head_m": { "L": 0.601, "R": 0.287 }
  }
}
```

---

## 4. Action Pose 04 — Combat Slide

- **Pose ID:** `04`
- **Slug:** `Pose_04_Combat_Slide`
- **Reference Image:** `Pose_04_Combat_Slide_BoneRig.png` (Hero shown: Elena, `1.74 m` base, `1.02 m` stance)
- **Canonical Stance Height (`1.850 m` Base):** `0.980 m` target (FK analytical `estTop = 1.000 m`, `crownZ = 1.000 m`)
- **Ground Floor Z:** `0.000 m` (`auto_ground: true`)
- **Facing / Coordinate Convention:** `-Y = Forward, +X = Left, -X = Right, +Z = Up`; Blueprint 3/4 Heading = `-40.0°` (angled 40° clockwise toward viewer's Left / `-X`).
- **Character Height Scaling Note:** Because `hips_pos.z = 0.245 m <= 0.72 m`, scale `hips_pos.z` by `H_SCALE` and keep the rear bracing `LeftHand` clamped `>= 0.055 m` (`0.1235 m` on Elena) so the flat open palm remains `0.0 cm` flush ON TOP of `Z = 0.000 m` without sinking underground.

### Visual Rig Reference Summary
True tactical / baseball **figure-4 combat slide** with low reclined pelvis (`Z = 0.245 m`), `-34.0°` cumulative torso recline (`-24°` hips + `-10°` spine), and `+12.7°` lateral roll shifting slide friction onto the right hip/thigh. **Lead Left (Blue) leg** extends cleanly forward along `-Y` (`Y = -0.775 m`) with unlocked shock-absorbing knee flex (`136.8°`) and `-22.0°` dorsiflexed heel-skim boot (`boot_z = 0.000 m`). **Trailing Right (Orange) leg** folds cleanly **FORWARD & UNDER** the extended left thigh (`knee_r` pointing out-front `-X/-Y`, sharp `47.6°` flexion, outer boot rolled `-68.0°` parallel along floor — eliminating the broken-wing backward shin twist!). **Left bracing palm** plants dead-flat on the ground behind the left hip (`palm_in = (0, 0, -1)`, `open_flat`), while **Right balance hand** holds forward chest-level guard (`Z = 0.680 m`, `fist`).

### Full Bone Transform Table (Canonical `-Y` Forward, `1.850 m` Base)

| Bone / Control | World Loc XYZ (m) | World Rot Euler XYZ (deg) | Pole Vector XYZ (m) | Segment Len / IK Reach & Angle | Control Mapping & Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Hips` | `(0.0000, 0.0000, 0.2450)` | `(-24.00, 9.00, 8.00)` | — | Slide height `0.245 m` | Low reclined pelvis rolled `+9°` onto outer hip |
| `Spine` | `(0.0089, 0.0444, 0.3397)` | `(-26.89, 10.30, 4.54)` | — | `0.105 m` from `Hips` | 30% of `spine_bend_deg=(-10,3,-10)` |
| `Spine1` | `(0.0255, 0.1070, 0.4582)` | `(-30.37, 11.60, 0.41)` | — | `0.135 m` from `Spine` | 35% of `spine_bend_deg` |
| `Spine2` | `(0.0502, 0.1804, 0.5808)` | `(-33.95, 12.66, -3.81)` | — | `0.145 m` from `Spine1` | Reclined chest (`-34.0°` pitch) counter-squared forward |
| `Neck` | `(0.0829, 0.2622, 0.7022)` | `(-33.95, 12.66, -3.81)` | — | `0.150 m` from `Spine2` | Inherits `Spine2` (`head_look_at` mode) |
| `Head` | `(0.1048, 0.3167, 0.7831)` | `(0.04, 0.00, -1.25)` | — | `0.100 m` from `Neck` | `head_look_at=(0.000, -4.500, 0.780)`; crown `(0.1048, 0.3166, 1.0001)` |
| `LeftShoulder` | `(0.1171, 0.2653, 0.6476)` | `(-33.95, 12.66, -3.81)` | — | Clavicle `0.149 m` | Lower left bracing shoulder |
| `RightShoulder` | `(0.0295, 0.2711, 0.6673)` | `(-33.95, 12.66, -3.81)` | — | Clavicle `0.149 m` | Elevated right guard shoulder |
| `LeftUpLeg` | `(0.0949, -0.0006, 0.1987)` | IK Driven | — | `THIGH_LEN = 0.432 m` | Extended lead slide hip |
| `LeftLeg` (Knee) | `(0.1360, -0.4132, 0.3199)` | IK Driven | `CTRL_Pole_Knee_L`: `(0.2000, -0.5200, 0.9200)` | `SHIN_LEN = 0.405 m`; Reach `0.7784 m` (`93.0%`); **Knee `136.8°`** | Extended lead leg, knee slightly flexed up (`Z = 0.320 m`) |
| `CTRL_IK_Foot_L` (`LeftFoot`) | `(0.1450, -0.7750, 0.1380)` | `(-22.00, 0.00, 8.00)` | — | Heel skim `boot_z = -0.0004 m` | Dorsiflexed `-22°` heel-skim lead boot |
| `CTRL_Heel_Pivot_L` | `(0.1445, -0.7716, -0.0004)` | `(-22.00, 0.00, 8.00)` | — | Child of `CTRL_IK_Foot_L` | Heel skimming `Z = 0.000 m` |
| `CTRL_Toe_Roll_L` (`LeftToeBase`) | `(0.1667, -0.9296, 0.0986)` | Local `+X = 0.0°` | — | `toe_bend_deg = 0.0°` | Toes lifted `9.9 cm` clear of floor |
| `RightUpLeg` | `(-0.1007, -0.0281, 0.2300)` | IK Driven | — | `THIGH_LEN = 0.432 m` | Figure-4 tucked hip |
| `RightLeg` (Knee) | `(-0.4453, -0.2884, 0.2186)` | IK Driven | `CTRL_Pole_Knee_R`: `(-0.8800, -0.5200, 0.2400)` | `SHIN_LEN = 0.405 m`; Reach `0.3384 m` (`40.4%`); **Knee `47.6°`** | True baseball-slide knee pointing out-front `-X/-Y` |
| `CTRL_IK_Foot_R` (`RightFoot`) | `(-0.0600, -0.3400, 0.1050)` | `(8.00, -68.00, 38.00)` | — | Tucked `boot_z = +0.0310 m` | Folded parallel under left mid-thigh, outer edge on floor |
| `CTRL_Heel_Pivot_R` | `(-0.0181, -0.2157, 0.0608)` | `(8.00, -68.00, 38.00)` | — | Child of `CTRL_IK_Foot_R` | Tucked cleanly under left thigh (`Z = 0.061 m`) |
| `CTRL_Toe_Roll_R` (`RightToeBase`) | `(0.0931, -0.3670, 0.0630)` | Local `+X = 0.0°` | — | `toe_bend_deg = 0.0°` | Rolled laterally `-68°` parallel to floor |
| `LeftArm` | `(0.2574, 0.2784, 0.6009)` | IK Driven | — | `UPPER_ARM_LEN = 0.287 m` | Rear floor-brace shoulder |
| `LeftForeArm` (Elbow) | `(0.4037, 0.3352, 0.3606)` | IK Driven | `CTRL_Pole_Elbow_L`: `(0.6200, 0.5000, 0.4400)` | `FOREARM_LEN = 0.288 m`; Reach `0.4767 m` (`82.9%`); **Elbow `112.0°`** | Shock-absorbing bent bracing elbow |
| `CTRL_IK_Hand_L` (`LeftHand`) | `(0.2850, 0.2100, 0.1300)` | `(180.0, 0.0, 155.2)` | — | **Explicit** floor palm | `palm_dir=(0.420, 0.907, 0.000)`, `palm_in=(0.000, 0.000, -1.000)` |
| `CTRL_Hand_Socket_L` | `(0.3081, 0.2599, 0.1050)` | Inherits `LeftHand` | — | Flat floor contact palm | Splayed fingers press straight down (`-Z`) onto `Z = 0` |
| `RightArm` | `(-0.1145, 0.3032, 0.6846)` | IK Driven | — | `UPPER_ARM_LEN = 0.287 m` | Forward balance/guard shoulder |
| `RightForeArm` (Elbow) | `(-0.2429, 0.0518, 0.6328)` | IK Driven | `CTRL_Pole_Elbow_R`: `(-0.5600, 0.2200, 0.4800)` | `FOREARM_LEN = 0.288 m`; Reach `0.5251 m` (`91.3%`); **Elbow `131.9°`** | Clean forward balance elbow |
| `CTRL_IK_Hand_R` (`RightHand`) | `(-0.1600, -0.2200, 0.6800)` | `(138.8, -70.4, 51.4)` | — | **Explicit** combat guard | `palm_dir=(0.201, -0.954, 0.221)`, `palm_in=(0.957, 0.143, -0.252)` |
| `CTRL_Hand_Socket_R` | `(-0.1250, -0.2689, 0.6858)` | Inherits `RightHand` | — | Forward balance fist | Held high & clear of knees/helmet |

### 15-Bone Finger Preset (`Left`: `"flat_push"` → `open_flat` | `Right`: `"fist"` → `fist`)

| Finger | Left `1` (`open_flat`) | Left `2` (`open_flat`) | Left `3` (`open_flat`) | Right `1` (`fist`) | Right `2` (`fist`) | Right `3` (`fist`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Thumb`** | `(4.0, +14.0, -12.0)` | `(0.0, 0.0, 0.0)` | `(0.0, 0.0, 0.0)` | `(36.0, -14.0, +46.0)` | `(34.0, 0.0, +11.9)` | `(42.0, 0.0, +10.5)` |
| **`Index`** | `(-4.0, 0.0, +6.00)` | `(-2.0, 0.0, 0.0)` | `(-2.0, 0.0, 0.0)` | `(82.0, 0.0, 0.0)` | `(88.0, 0.0, 0.0)` | `(68.0, 0.0, 0.0)` |
| **`Middle`** | `(-4.0, 0.0, +1.50)` | `(-2.0, 0.0, 0.0)` | `(-2.0, 0.0, 0.0)` | `(86.0, 0.0, 0.0)` | `(92.0, 0.0, 0.0)` | `(72.0, 0.0, 0.0)` |
| **`Ring`** | `(-4.0, 0.0, -2.70)` | `(-2.0, 0.0, 0.0)` | `(-2.0, 0.0, 0.0)` | `(88.0, 0.0, 0.0)` | `(94.0, 0.0, 0.0)` | `(74.0, 0.0, 0.0)` |
| **`Pinky`** | `(-4.0, 0.0, -6.90)` | `(-2.0, 0.0, 0.0)` | `(-2.0, 0.0, 0.0)` | `(90.0, 0.0, 0.0)` | `(96.0, 0.0, 0.0)` | `(76.0, 0.0, 0.0)` |

### Biomechanical & Anti-Collision Invariants
- **True Figure-4 Baseball Slide (Zero Broken-Wing Backward Leg):** Setting `right_foot.pole = (-0.880, -0.520, 0.240)` and `right_foot.pos = (-0.060, -0.340, 0.105)` with `foot_rot_deg = (8.0, -68.0, 38.0)` forces the right knee forward-out (`-0.445, -0.288, 0.219`) and tucks the boot neatly beneath the extended left thigh (`47.6°` flexion `>= 35°` floor, `knee_r.z = 0.219 m >= 0.080 m`), completely preventing unnatural backward-twisted knees.
- **Dead-Flat Floor Bracing Palm:** `left_hand` uses explicit `palm_in = (0.0, 0.0, -1.0)` and `palm_dir = (0.420, 0.907, 0.000)` with `open_flat` splayed fingers (`spread = 6.0°`, slight `-4°/-2°` hyper-extension) and `pos.z = 0.130 m` (`0.0 cm` reach error on both Marcus `1.85 m` and Elena `1.74 m`, zero underground finger clipping).
- **Crotch Dual-Quaternion Skinning Guard:** Because both thighs diverge sharply in figure-4 abduction, dual-thigh centerline crotch vertices (`|X| < 0.055 m`) MUST be re-weighted to `Hips` (per `.agents/LESSONS_LEARNED.md`) so Dual Quaternion skinning never spikes downward through `Z = 0`.
- **Clearances:** `arm_leg_min = 29.2 cm` (`L_ForeArm <-> L_Thigh`, `>= 8.8 cm`), `hand_to_head = (0.686 m, 0.607 m)`, `boot_z = (-0.0004 m, +0.0310 m)` (both within `>= -0.008 m` gate).

### Machine-Readable JSON Specification (Pose 04)

```json
{
  "meta": {
    "id": "04",
    "slug": "Pose_04_Combat_Slide",
    "title": "ACTION POSE 04 — COMBAT SLIDE",
    "reference_image": "Pose_04_Combat_Slide_BoneRig.png",
    "reference_sheet_hero": "Elena (1.74m base, 1.02m stance)",
    "canonical_base_height_m": 1.85,
    "stance_height_m": 0.98,
    "ground_floor_z_m": 0.0,
    "coordinate_convention": "-Y=Forward, +X=Left, -X=Right, +Z=Up, Euler=XYZ",
    "blueprint_heading_deg": -40.0
  },
  "canonical_spec": {
    "id": "04",
    "slug": "Pose_04_Combat_Slide",
    "title": "ACTION POSE 04 — COMBAT SLIDE",
    "stance_height_m": 0.98,
    "hips_pos": [0.0, 0.0, 0.245],
    "hips_rot_deg": [-24.0, 9.0, 8.0],
    "spine_bend_deg": [-10.0, 3.0, -10.0],
    "head_look_at": [0.0, -4.5, 0.78],
    "left_foot": {
      "pos": [0.145, -0.775, 0.138],
      "pole": [0.2, -0.52, 0.92],
      "foot_rot_deg": [-22.0, 0.0, 8.0],
      "toe_bend_deg": 0.0
    },
    "right_foot": {
      "pos": [-0.06, -0.34, 0.105],
      "pole": [-0.88, -0.52, 0.24],
      "foot_rot_deg": [8.0, -68.0, 38.0],
      "toe_bend_deg": 0.0
    },
    "left_hand": {
      "pos": [0.285, 0.21, 0.13],
      "pole": [0.62, 0.5, 0.44],
      "grip": "flat_push",
      "palm_dir": [0.42, 0.907, 0.0],
      "palm_in": [0.0, 0.0, -1.0],
      "hand_rot_deg": [0.0, 0.0, 0.0]
    },
    "right_hand": {
      "pos": [-0.16, -0.22, 0.68],
      "pole": [-0.56, 0.22, 0.48],
      "grip": "fist",
      "palm_dir": [0.2, -0.95, 0.22],
      "palm_in": [0.85, 0.22, -0.25],
      "hand_rot_deg": [0.0, 0.0, 0.0]
    },
    "prop": null,
    "weapon": null,
    "auto_ground": true,
    "cam": { "loc": [1.15, -4.4, 0.72], "target": [-0.05, 0.0, 0.52], "lens": 50.0 }
  },
  "blueprint_34_oriented_spec": {
    "heading_deg": -40.0,
    "hips_pos": [0.0, 0.0, 0.245],
    "hips_rot_deg": [-24.0, 9.0, -32.0],
    "spine_bend_deg": [-5.74, 8.72, -10.06],
    "head_look_at": [-2.8925, -3.4472, 0.78],
    "left_foot": {
      "pos": [-0.3871, -0.6869, 0.138],
      "pole": [-0.181, -0.5269, 0.92],
      "foot_rot_deg": [-22.0, 0.0, -32.0],
      "toe_bend_deg": 0.0
    },
    "right_foot": {
      "pos": [-0.2645, -0.2219, 0.105],
      "pole": [-1.0084, 0.1673, 0.24],
      "foot_rot_deg": [8.0, -68.0, -2.0],
      "toe_bend_deg": 0.0
    },
    "left_hand": {
      "pos": [0.3533, -0.0223, 0.13],
      "pole": [0.7963, -0.0155, 0.44],
      "grip": "flat_push",
      "palm_dir": [0.9047, 0.4248, 0.0],
      "palm_in": [0.0, 0.0, -1.0],
      "hand_rot_deg": [0.0, 0.0, 0.0]
    },
    "right_hand": {
      "pos": [-0.264, -0.0657, 0.68],
      "pole": [-0.2876, 0.5285, 0.48],
      "grip": "fist",
      "palm_dir": [-0.4574, -0.8563, 0.22],
      "palm_in": [0.7926, -0.3778, -0.25],
      "hand_rot_deg": [0.0, 0.0, 0.0]
    }
  },
  "ctrl_bones_canonical": {
    "CTRL_IK_Foot_L": { "loc": [0.145, -0.775, 0.138], "rot_deg": [-22.0, 0.0, 8.0] },
    "CTRL_Toe_Roll_L": { "local_x_deg": 0.0, "ball_world": [0.1667, -0.9296, 0.0986] },
    "CTRL_Heel_Pivot_L": { "heel_world": [0.1445, -0.7716, -0.0004] },
    "CTRL_Pole_Knee_L": { "loc": [0.2, -0.52, 0.92] },
    "CTRL_IK_Foot_R": { "loc": [-0.06, -0.34, 0.105], "rot_deg": [8.0, -68.0, 38.0] },
    "CTRL_Toe_Roll_R": { "local_x_deg": 0.0, "ball_world": [0.0931, -0.367, 0.063] },
    "CTRL_Heel_Pivot_R": { "heel_world": [-0.0181, -0.2157, 0.0608] },
    "CTRL_Pole_Knee_R": { "loc": [-0.88, -0.52, 0.24] },
    "CTRL_IK_Hand_L": {
      "loc": [0.285, 0.21, 0.13],
      "orientation_mode": "explicit",
      "palm_dir": [0.42, 0.907, 0.0],
      "palm_in": [0.0, 0.0, -1.0],
      "world_euler_xyz_deg": [180.0, 0.0, 155.2],
      "finger_preset_ahfa": "open_flat"
    },
    "CTRL_Hand_Socket_L": { "approx_world": [0.3081, 0.2599, 0.105] },
    "CTRL_Pole_Elbow_L": { "loc": [0.62, 0.5, 0.44] },
    "CTRL_IK_Hand_R": {
      "loc": [-0.16, -0.22, 0.68],
      "orientation_mode": "explicit",
      "palm_dir": [0.201, -0.954, 0.221],
      "palm_in": [0.957, 0.143, -0.252],
      "world_euler_xyz_deg": [138.8, -70.4, 51.4],
      "finger_preset_ahfa": "fist"
    },
    "CTRL_Hand_Socket_R": { "approx_world": [-0.125, -0.2689, 0.6858] },
    "CTRL_Pole_Elbow_R": { "loc": [-0.56, 0.22, 0.48] }
  },
  "fk_verification": {
    "est_top_z_m": 1.0001,
    "crown_z_m": 1.0001,
    "leg_reach_m": { "L": 0.7784, "R": 0.3384 },
    "knee_interior_deg": { "L": 136.8, "R": 47.6 },
    "arm_reach_m": { "L": 0.4767, "R": 0.5251 },
    "elbow_interior_deg": { "L": 112.0, "R": 131.9 },
    "boot_z_m": { "L": -0.0004, "R": 0.031 },
    "arm_leg_min_cm": 29.2,
    "arm_leg_pair": "L_ForeArm<->L_Thigh",
    "hand_to_head_m": { "L": 0.686, "R": 0.607 }
  }
}
```

---

## 5. Action Pose 05 — Tactical Crouch

- **Pose ID:** `05`
- **Slug:** `Pose_05_Tactical_Crouch`
- **Reference Image:** `Pose_05_Tactical_Crouch_BoneRig.png` (Hero shown: Talia, `1.68 m` base, `1.08 m` stance)
- **Canonical Stance Height (`1.850 m` Base):** `1.120 m` (FK analytical `estTop = 1.124 m`, `crownZ = 1.124 m`)
- **Ground Floor Z:** `0.000 m` (`auto_ground: true`)
- **Facing / Coordinate Convention:** `-Y = Forward, +X = Left, -X = Right, +Z = Up`; Blueprint 3/4 Heading = `-28.0°` (angled 28° clockwise toward viewer's Left / `-X`).
- **Character Height Scaling Note:** Scale `hips_pos` (`Z = 0.470 m <= 0.72 m`) and rear knee/foot Z by `H / 1.850`; lock flat `RightFoot` to `char_rest_ankle_z` (`0.119 m` Elena, `0.118 m` Leo). Keep `LeftToeBase` local `+X = +42.0°` unmodified regardless of height or yaw!

### Visual Rig Reference Summary
Compact stealth low crouch / combat hover-kneel matching Talia's 3-panel blueprint geometry. Pelvis drops cleanly to `Z = 0.470 m` with `+53.9°` cumulative forward crouch pitch (`+34°` hips + `+20°` spine) and balanced counter-yaw (`+10°` / `-10°`), while `head_look_at` keeps the sightline dead-level forward (`-0.47°` pitch, crown at `1.124 m`). **Lead Right (Orange) leg** plants flat forward (`Y = -0.430 m`, `81.3°` knee bend, `knee_r.z = 0.528 m`, `boot_z = 0.000 m`, `-14°` outward turnout). **Trailing Left (Blue) leg** drops into a poised hover-kneel (`knee_l.z = 0.225 m` hovering cleanly clear of floor, `46.9°` tight flexion) supported on the forefoot with `+45.0°` ankle pitch and **`+42.0°` `CTRL_Toe_Roll_L`** dorsiflexion. **Both hands** lift cleanly off the ground into compact chest-front combat guard (`Z = 0.790 m / 0.845 m`, elbows tucked tight at ribs `Z = 0.649 m / 0.687 m`, `grip = "grip"` → `rifle_grip_trigger`) — zero downward superhero floor reach.

### Full Bone Transform Table (Canonical `-Y` Forward, `1.850 m` Base)

| Bone / Control | World Loc XYZ (m) | World Rot Euler XYZ (deg) | Pole Vector XYZ (m) | Segment Len / IK Reach & Angle | Control Mapping & Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Hips` | `(0.0000, 0.0000, 0.4700)` | `(34.00, 0.00, 10.00)` | — | Low crouch drop `-0.528 m` | Compact stealth center of gravity |
| `Spine` | `(0.0102, -0.0578, 0.5570)` | `(39.91, -1.04, 6.95)` | — | `0.105 m` from `Hips` | 30% of `spine_bend_deg=(20,0,-10)` |
| `Spine1` | `(0.0188, -0.1440, 0.6606)` | `(46.86, -1.88, 3.27)` | — | `0.135 m` from `Spine` | 35% of `spine_bend_deg` |
| `Spine2` | `(0.0216, -0.2498, 0.7597)` | `(53.86, -2.26, -0.48)` | — | `0.145 m` from `Spine1` | Forward stealth crouch chest (`+53.9°` pitch, `~0°` yaw) |
| `Neck` | `(0.0171, -0.3709, 0.8481)` | `(53.86, -2.26, -0.48)` | — | `0.150 m` from `Spine2` | Inherits `Spine2` (`head_look_at` mode) |
| `Head` | `(0.0141, -0.4517, 0.9070)` | `(-0.47, 0.00, -0.20)` | — | `0.100 m` from `Neck` | `head_look_at=(0.000, -4.500, 0.940)`; crown `(0.0141, -0.4499, 1.1240)` |
| `LeftShoulder` | `(0.0623, -0.3254, 0.8534)` | `(53.86, -2.26, -0.48)` | — | Clavicle `0.149 m` | Neutral clavicle |
| `RightShoulder` | `(-0.0276, -0.3246, 0.8499)` | `(53.86, -2.26, -0.48)` | — | Clavicle `0.149 m` | Neutral clavicle |
| `LeftUpLeg` | `(0.0952, 0.0361, 0.4418)` | IK Driven | — | `THIGH_LEN = 0.432 m` | Rear hover-kneel hip socket |
| `LeftLeg` (Knee) | `(0.4415, -0.1046, 0.2253)` | IK Driven | `CTRL_Pole_Knee_L`: `(0.5800, -0.6800, 0.5000)` | `SHIN_LEN = 0.405 m`; Reach `0.3338 m` (`39.9%`); **Knee `46.9°`** | Hovering rear knee (`22.5 cm` Z, zero floor clip) |
| `CTRL_IK_Foot_L` (`LeftFoot`) | `(0.2150, 0.2300, 0.1980)` | `(45.00, 0.00, 8.00)` | — | Toe-loaded `boot_z = +0.0069 m` | Heel raised `+45°` plantarflex, loaded on forefoot |
| `CTRL_Heel_Pivot_L` | `(0.1971, 0.3574, 0.1471)` | `(45.00, 0.00, 8.00)` | — | Child of `CTRL_IK_Foot_L` | Heel lifted `14.7 cm` above ground |
| `CTRL_Toe_Roll_L` (`LeftToeBase`) | `(0.2184, 0.2055, 0.0389)` | Local `+X = +42.0°` | — | **`toe_bend_deg = +42.0°`** | Full kneeling toe-roll hinge parallel to `Z = 0` at any yaw |
| `RightUpLeg` | `(-0.1018, 0.0014, 0.4418)` | IK Driven | — | `THIGH_LEN = 0.432 m` | Forward planted hip socket |
| `RightLeg` (Knee) | `(-0.1610, -0.4178, 0.5282)` | IK Driven | `CTRL_Pole_Knee_R`: `(-0.3000, -1.1000, 0.3400)` | `SHIN_LEN = 0.405 m`; Reach `0.5459 m` (`65.2%`); **Knee `81.3°`** | Classic `~81°` combat crouch knee support |
| `CTRL_IK_Foot_R` (`RightFoot`) | `(-0.2150, -0.4300, 0.1270)` | `(0.00, 0.00, -14.00)` | — | Flat boot `boot_z = 0.0000 m` | Dead-flat planted right lead boot, `-14°` outward turnout |
| `CTRL_Heel_Pivot_R` | `(-0.2017, -0.3766, 0.0000)` | `(0.00, 0.00, -14.00)` | — | Child of `CTRL_IK_Foot_R` | Rear heel flush on `Z = 0.000 m` |
| `CTRL_Toe_Roll_R` (`RightToeBase`) | `(-0.2464, -0.5561, 0.0320)` | Local `+X = 0.0°` | — | `toe_bend_deg = 0.0°` | Full flat sole contact |
| `LeftArm` | `(0.2074, -0.3107, 0.8810)` | IK Driven | — | `UPPER_ARM_LEN = 0.287 m` | Crouched forward left shoulder |
| `LeftForeArm` (Elbow) | `(0.3034, -0.4494, 0.6488)` | IK Driven | `CTRL_Pole_Elbow_L`: `(0.5400, -0.0800, 0.5000)` | `FOREARM_LEN = 0.288 m`; Reach `0.3483 m` (`60.6%`); **Elbow `74.6°`** | Elbow tucked tight near ribs |
| `CTRL_IK_Hand_L` (`LeftHand`) | `(0.1400, -0.6400, 0.7900)` | `(140.4, 39.7, -68.5)` | — | Forearm-auto basis | `palm_dir=(-0.567, -0.662, 0.490)`, `palm_in=(-0.774, 0.224, -0.593)` |
| `CTRL_Hand_Socket_L` | `(0.0895, -0.6708, 0.8021)` | Inherits `LeftHand` | — | Forward combat chest guard | High & clear of thighs and ground |
| `RightArm` | `(-0.1742, -0.3074, 0.8659)` | IK Driven | — | `UPPER_ARM_LEN = 0.287 m` | Crouched forward right shoulder |
| `RightForeArm` (Elbow) | `(-0.3302, -0.4693, 0.6875)` | IK Driven | `CTRL_Pole_Elbow_R`: `(-0.5400, -0.1000, 0.5200)` | `FOREARM_LEN = 0.288 m`; Reach `0.3288 m` (`57.2%`); **Elbow `69.8°`** | Compact guard elbow clear of right knee |
| `CTRL_IK_Hand_R` (`RightHand`) | `(-0.1550, -0.6350, 0.8450)` | `(137.9, -35.3, 74.2)` | — | Forearm-auto basis | `palm_dir=(0.608, -0.575, 0.547)`, `palm_in=(0.762, 0.230, -0.605)` |
| `CTRL_Hand_Socket_R` | `(-0.1025, -0.6609, 0.8599)` | Inherits `RightHand` | — | Elevated right guard palm | Ready for weapon/pistol draw |

### 15-Bone Finger Preset (`Left` & `Right`: alias `"grip"` → `rifle_grip_trigger`)

| Finger | Left `1` (deg XYZ) | Left `2` (deg XYZ) | Left `3` (deg XYZ) | Right `1` (deg XYZ) | Right `2` (deg XYZ) | Right `3` (deg XYZ) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Thumb`** | `(24.0, +14.0, -44.0)` | `(22.0, 0.0, -7.7)` | `(18.0, 0.0, -4.5)` | `(24.0, -14.0, +44.0)` | `(22.0, 0.0, +7.7)` | `(18.0, 0.0, +4.5)` |
| **`Index`** | `(28.0, 0.0, +1.00)` | `(44.0, 0.0, 0.0)` | `(22.0, 0.0, 0.0)` | `(28.0, 0.0, -1.00)` | `(44.0, 0.0, 0.0)` | `(22.0, 0.0, 0.0)` |
| **`Middle`** | `(66.0, 0.0, +0.25)` | `(74.0, 0.0, 0.0)` | `(50.0, 0.0, 0.0)` | `(66.0, 0.0, -0.25)` | `(74.0, 0.0, 0.0)` | `(50.0, 0.0, 0.0)` |
| **`Ring`** | `(72.0, 0.0, -0.45)` | `(78.0, 0.0, 0.0)` | `(54.0, 0.0, 0.0)` | `(72.0, 0.0, +0.45)` | `(78.0, 0.0, 0.0)` | `(54.0, 0.0, 0.0)` |
| **`Pinky`** | `(76.0, 0.0, -1.15)` | `(82.0, 0.0, 0.0)` | `(58.0, 0.0, 0.0)` | `(76.0, 0.0, +1.15)` | `(82.0, 0.0, 0.0)` | `(58.0, 0.0, 0.0)` |

### Biomechanical & Anti-Collision Invariants
- **Kneeling Toe-Roll Law (`+42.0°` Local `+X`):** Pairing `CTRL_IK_Foot_L` pitch `+45.0°` with `CTRL_Toe_Roll_L` local `+X = +42.0°` bends the rear toe box cleanly parallel to `Z = 0.000 m` across ANY foot yaw (`+8.0°` canonical or `-20.0°` blueprint 3/4) — zero twisted sideways boot tip and zero sub-floor toe sinking (`est boot_z = +0.0069 m`).
- **Tactical Guard vs. Knee Clearance:** Lifting both wrists to `Z = 0.790 m / 0.845 m` with lateral elbow poles `(±0.540, -0.08/-0.10, 0.50/0.52)` keeps the forearms well above the forward crouched right thigh/knee (`arm_leg_min = 23.7 cm`, `R_UpperArm <-> R_Shin/R_Thigh`, `2.7×` above the `8.8 cm` collision gate).
- **Clearances:** `boot_z = (+0.0069 m, 0.0000 m)`, `knee_z = (0.225 m, 0.528 m)` (`>= 0.080 m`), `hand_to_head = (0.255 m, 0.257 m)` (`>= 0.180 m`).

### Machine-Readable JSON Specification (Pose 05)

```json
{
  "meta": {
    "id": "05",
    "slug": "Pose_05_Tactical_Crouch",
    "title": "ACTION POSE 05 — TACTICAL CROUCH",
    "reference_image": "Pose_05_Tactical_Crouch_BoneRig.png",
    "reference_sheet_hero": "Talia (1.68m base, 1.08m stance)",
    "canonical_base_height_m": 1.85,
    "stance_height_m": 1.12,
    "ground_floor_z_m": 0.0,
    "coordinate_convention": "-Y=Forward, +X=Left, -X=Right, +Z=Up, Euler=XYZ",
    "blueprint_heading_deg": -28.0
  },
  "canonical_spec": {
    "id": "05",
    "slug": "Pose_05_Tactical_Crouch",
    "title": "ACTION POSE 05 — TACTICAL CROUCH",
    "stance_height_m": 1.12,
    "hips_pos": [0.0, 0.0, 0.47],
    "hips_rot_deg": [34.0, 0.0, 10.0],
    "spine_bend_deg": [20.0, 0.0, -10.0],
    "head_look_at": [0.0, -4.5, 0.94],
    "left_foot": {
      "pos": [0.215, 0.23, 0.198],
      "pole": [0.58, -0.68, 0.5],
      "foot_rot_deg": [45.0, 0.0, 8.0],
      "toe_bend_deg": 42.0
    },
    "right_foot": {
      "pos": [-0.215, -0.43, 0.127],
      "pole": [-0.3, -1.1, 0.34],
      "foot_rot_deg": [0.0, 0.0, -14.0],
      "toe_bend_deg": 0.0
    },
    "left_hand": {
      "pos": [0.14, -0.64, 0.79],
      "pole": [0.54, -0.08, 0.5],
      "grip": "grip",
      "hand_rot_deg": [0.0, 0.0, 0.0]
    },
    "right_hand": {
      "pos": [-0.155, -0.635, 0.845],
      "pole": [-0.54, -0.1, 0.52],
      "grip": "grip",
      "hand_rot_deg": [0.0, 0.0, 0.0]
    },
    "prop": null,
    "weapon": null,
    "auto_ground": true,
    "cam": { "loc": [1.15, -4.4, 0.72], "target": [0.0, 0.0, 0.56], "lens": 50.0 }
  },
  "blueprint_34_oriented_spec": {
    "heading_deg": -28.0,
    "hips_pos": [0.0, 0.0, 0.47],
    "hips_rot_deg": [34.0, 0.0, -18.0],
    "spine_bend_deg": [17.68, -9.37, -10.51],
    "head_look_at": [-2.1126, -3.9733, 0.94],
    "left_foot": {
      "pos": [0.2978, 0.1021, 0.198],
      "pole": [0.1929, -0.8727, 0.5],
      "foot_rot_deg": [45.0, 0.0, -20.0],
      "toe_bend_deg": 42.0
    },
    "right_foot": {
      "pos": [-0.3917, -0.2787, 0.127],
      "pole": [-0.7813, -0.8304, 0.34],
      "foot_rot_deg": [0.0, 0.0, -42.0],
      "toe_bend_deg": 0.0
    },
    "left_hand": {
      "pos": [-0.1768, -0.6308, 0.79],
      "pole": [0.4392, -0.3242, 0.5],
      "grip": "grip",
      "hand_rot_deg": [0.0, 0.0, 0.0]
    },
    "right_hand": {
      "pos": [-0.435, -0.4879, 0.845],
      "pole": [-0.5237, 0.1652, 0.52],
      "grip": "grip",
      "hand_rot_deg": [0.0, 0.0, 0.0]
    }
  },
  "ctrl_bones_canonical": {
    "CTRL_IK_Foot_L": { "loc": [0.215, 0.23, 0.198], "rot_deg": [45.0, 0.0, 8.0] },
    "CTRL_Toe_Roll_L": { "local_x_deg": 42.0, "ball_world": [0.2184, 0.2055, 0.0389] },
    "CTRL_Heel_Pivot_L": { "heel_world": [0.1971, 0.3574, 0.1471] },
    "CTRL_Pole_Knee_L": { "loc": [0.58, -0.68, 0.5] },
    "CTRL_IK_Foot_R": { "loc": [-0.215, -0.43, 0.127], "rot_deg": [0.0, 0.0, -14.0] },
    "CTRL_Toe_Roll_R": { "local_x_deg": 0.0, "ball_world": [-0.2464, -0.5561, 0.032] },
    "CTRL_Heel_Pivot_R": { "heel_world": [-0.2017, -0.3766, 0.0] },
    "CTRL_Pole_Knee_R": { "loc": [-0.3, -1.1, 0.34] },
    "CTRL_IK_Hand_L": {
      "loc": [0.14, -0.64, 0.79],
      "orientation_mode": "forearm_auto",
      "palm_dir": [-0.567, -0.662, 0.49],
      "palm_in": [-0.774, 0.224, -0.593],
      "world_euler_xyz_deg": [140.4, 39.7, -68.5],
      "finger_preset_ahfa": "rifle_grip_trigger"
    },
    "CTRL_Hand_Socket_L": { "approx_world": [0.0895, -0.6708, 0.8021] },
    "CTRL_Pole_Elbow_L": { "loc": [0.54, -0.08, 0.5] },
    "CTRL_IK_Hand_R": {
      "loc": [-0.155, -0.635, 0.845],
      "orientation_mode": "forearm_auto",
      "palm_dir": [0.608, -0.575, 0.547],
      "palm_in": [0.762, 0.23, -0.605],
      "world_euler_xyz_deg": [137.9, -35.3, 74.2],
      "finger_preset_ahfa": "rifle_grip_trigger"
    },
    "CTRL_Hand_Socket_R": { "approx_world": [-0.1025, -0.6609, 0.8599] },
    "CTRL_Pole_Elbow_R": { "loc": [-0.54, -0.1, 0.52] }
  },
  "fk_verification": {
    "est_top_z_m": 1.124,
    "crown_z_m": 1.124,
    "leg_reach_m": { "L": 0.3338, "R": 0.5459 },
    "knee_interior_deg": { "L": 46.9, "R": 81.3 },
    "arm_reach_m": { "L": 0.3483, "R": 0.3288 },
    "elbow_interior_deg": { "L": 74.6, "R": 69.8 },
    "boot_z_m": { "L": 0.0069, "R": 0.0 },
    "arm_leg_min_cm": 23.7,
    "arm_leg_pair": "R_UpperArm<->R_Shin",
    "hand_to_head_m": { "L": 0.255, "R": 0.257 }
  }
}
```

---

## 6. Action Pose 06 — Evasive Dodge Roll

- **Pose ID:** `06`
- **Slug:** `Pose_06_Evasive_Dodge_Roll`
- **Reference Image:** `Pose_06_Evasive_Dodge_Roll_BoneRig.png` (Hero shown: Leo, `1.82 m` base, `0.88 m` peak arched-back height)
- **Canonical Stance Height (`1.850 m` Base):** `0.900 m` peak target (FK analytical arched-pelvis `estTop = 0.815 m`, tucked helmet `crownZ = 0.078 m`)
- **Ground Floor Z:** `0.000 m` (`auto_ground: true`)
- **Facing / Coordinate Convention:** `-Y = Forward, +X = Left, -X = Right, +Z = Up`; Blueprint 3/4 Heading = `-58.0°` (rotated 58° clockwise so the full C-curve tuck, inverted head, wide bracing arms, and tucked boots read clearly in 3/4 profile).
- **Character Height Scaling Note:** Scale `hips_pos` (`Z = 0.625 m <= 0.72 m`), feet, and poles by `H / 1.850`, and clamp BOTH ground-contact hand targets (`pos.z <= 0.14 m`) with `max(0.055, pz * 0.95)` so flat palms remain ON TOP of `Z = 0.000 m` while preserving lateral elbow flare (`|X_pole| >= 0.54 m`).

### Visual Rig Reference Summary
Compact mid-inversion tactical shoulder / parkour combat roll (`0.88–0.90 m` peak silhouette height over the arched pelvis/back). Pelvis elevates to `Z = 0.625 m` shifted aft (`Y = +0.180 m`) and rotates `+88.0°` forward with `-10.0°` roll, cascading through `+58.0°` spine flexion (`Spine2` pitch reaches `+147.4°`, creating the smooth inverted C-curve arc). Instead of `head_look_at`, explicit `head_rot_deg = (+28.0°, 0.0°, +22.0°)` tucks the chin tightly into the chest and turns the head `+22°` away from the rolling shoulder so the helmet crown clears the floor (`Z = +0.078 m`). Both legs tuck tightly behind/under the pelvis (`58.9° / 64.1°` knee angles, knees at `Z = 0.231 m / 0.204 m`, heels tucked high at `Z = 0.345 m / 0.250 m`). Both hands brace **wide outside the thighs** (`X = +0.240 m / -0.230 m`, `Z = 0.125 m / 0.115 m`, wide elbow poles `X = ±0.640 m`, `open_flat`, `palm_in = (0, 0, -1)`), keeping forearms completely clear of the tucked thighs!

### Full Bone Transform Table (Canonical `-Y` Forward, `1.850 m` Base)

| Bone / Control | World Loc XYZ (m) | World Rot Euler XYZ (deg) | Pole Vector XYZ (m) | Segment Len / IK Reach & Angle | Control Mapping & Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Hips` | `(0.0000, 0.1800, 0.6250)` | `(88.00, -10.00, 0.00)` | — | Peak arch `estTop = 0.815 m` | Inverted apex pelvis; `-10°` shoulder-roll bias |
| `Spine` | `(-0.0006, 0.0751, 0.6286)` | `(105.75, -11.34, -3.04)` | — | `0.105 m` from `Hips` | 30% of `spine_bend_deg=(58,-6,0)` |
| `Spine1` | `(-0.0003, -0.0551, 0.5927)` | `(126.57, -11.66, -6.85)` | — | `0.135 m` from `Spine` | 35% of `spine_bend_deg` |
| `Spine2` | `(0.0031, -0.1728, 0.5081)` | `(147.35, -10.63, -10.54)` | — | `0.145 m` from `Spine1` | Smooth inverted thoracic roll arc (`+147.4°`) |
| `Neck` | `(0.0112, -0.2566, 0.3839)` | `(157.09, -8.70, -4.48)` | — | `0.150 m` from `Spine2` | 35% of explicit `head_rot_deg=(28,0,22)` |
| `Head` | `(0.0221, -0.2965, 0.2929)` | `(175.37, -6.87, 7.33)` | — | `0.100 m` from `Neck` | 65% of `head_rot_deg`; crown `(0.0499, -0.3106, 0.0782)` clear of floor |
| `LeftShoulder` | `(0.0453, -0.2694, 0.4371)` | `(147.35, -10.63, -10.54)` | — | Clavicle `0.149 m` | Slightly higher outside shoulder |
| `RightShoulder` | `(-0.0417, -0.2532, 0.4205)` | `(147.35, -10.63, -10.54)` | — | Clavicle `0.149 m` | Leading roll-impact shoulder |
| `LeftUpLeg` | `(0.0987, 0.2140, 0.6412)` | IK Driven | — | `THIGH_LEN = 0.432 m` | Elevated left roll hip |
| `LeftLeg` (Knee) | `(0.1830, 0.1073, 0.2312)` | IK Driven | `CTRL_Pole_Knee_L`: `(0.1800, -0.5800, 0.2900)` | `SHIN_LEN = 0.405 m`; Reach `0.4122 m` (`49.2%`); **Knee `58.9°`** | Tightly tucked knee (`Z = 0.231 m`) |
| `CTRL_IK_Foot_L` (`LeftFoot`) | `(0.1550, 0.4950, 0.3450)` | `(68.00, 0.00, 4.00)` | — | Airborne `boot_z = +0.1569 m` | Tucked trailing momentum boot (`+68°` plantarflex) |
| `CTRL_Heel_Pivot_L` | `(0.1453, 0.6330, 0.3484)` | `(68.00, 0.00, 4.00)` | — | Child of `CTRL_IK_Foot_L` | Airborne trailing heel |
| `CTRL_Toe_Roll_L` (`LeftToeBase`) | `(0.1523, 0.5343, 0.1889)` | Local `+X = 0.0°` | — | `toe_bend_deg = 0.0°` | Streamlined tucked boot |
| `RightUpLeg` | `(-0.0983, 0.2140, 0.6065)` | IK Driven | — | `THIGH_LEN = 0.432 m` | Slightly lower right roll hip |
| `RightLeg` (Knee) | `(-0.1664, 0.0730, 0.2039)` | IK Driven | `CTRL_Pole_Knee_R`: `(-0.1800, -0.5800, 0.2100)` | `SHIN_LEN = 0.405 m`; Reach `0.4448 m` (`53.1%`); **Knee `64.1°`** | Tightly tucked lower knee (`Z = 0.204 m`) |
| `CTRL_IK_Foot_R` (`RightFoot`) | `(-0.1500, 0.4750, 0.2500)` | `(74.00, 0.00, -4.00)` | — | Airborne `boot_z = +0.0669 m` | Lower tucked momentum boot (`+74°` plantarflex) |
| `CTRL_Heel_Pivot_R` | `(-0.1404, 0.6119, 0.2679)` | `(74.00, 0.00, -4.00)` | — | Child of `CTRL_IK_Foot_R` | Airborne trailing heel |
| `CTRL_Toe_Roll_R` (`RightToeBase`) | `(-0.1461, 0.5304, 0.0989)` | Local `+X = 0.0°` | — | `toe_bend_deg = 0.0°` | Streamlined tucked boot (`6.7 cm` above floor) |
| `LeftArm` | `(0.1795, -0.3175, 0.4784)` | IK Driven | — | `UPPER_ARM_LEN = 0.287 m` | Left roll-brace shoulder |
| `LeftForeArm` (Elbow) | `(0.3601, -0.1326, 0.3537)` | IK Driven | `CTRL_Pole_Elbow_L`: `(0.6400, 0.1600, 0.5800)` | `FOREARM_LEN = 0.288 m`; Reach `0.3631 m` (`63.1%`); **Elbow `78.3°`** | Wide lateral elbow flare (`X = +0.360 m`) clearing left thigh |
| `CTRL_IK_Hand_L` (`LeftHand`) | `(0.2400, -0.2600, 0.1250)` | `(180.0, 0.0, 8.6)` | — | **Explicit** floor palm | `palm_dir=(0.150, -0.989, 0.000)`, `palm_in=(0.000, 0.000, -1.000)` |
| `CTRL_Hand_Socket_L` | `(0.2483, -0.3144, 0.1000)` | Inherits `LeftHand` | — | Flat floor brace palm | Wide-set left floor contact (`+24 cm` lateral) |
| `RightArm` | `(-0.1896, -0.2489, 0.4079)` | IK Driven | — | `UPPER_ARM_LEN = 0.287 m` | Right roll-brace shoulder |
| `RightForeArm` (Elbow) | `(-0.4010, -0.0961, 0.2882)` | IK Driven | `CTRL_Pole_Elbow_R`: `(-0.6400, 0.1200, 0.5400)` | `FOREARM_LEN = 0.288 m`; Reach `0.2957 m` (`51.4%`); **Elbow `61.9°`** | Wide lateral elbow flare (`X = -0.401 m`) clearing right thigh |
| `CTRL_IK_Hand_R` (`RightHand`) | `(-0.2300, -0.2500, 0.1150)` | `(180.0, 0.0, -8.6)` | — | **Explicit** floor palm | `palm_dir=(-0.150, -0.989, 0.000)`, `palm_in=(0.000, 0.000, -1.000)` |
| `CTRL_Hand_Socket_R` | `(-0.2383, -0.3044, 0.0900)` | Inherits `RightHand` | — | Flat floor brace palm | Wide-set right floor contact (`-23 cm` lateral) |

### 15-Bone Finger Preset (`Left` & `Right`: `"flat_push"` → `open_flat`)

| Finger | Left `1` (deg XYZ) | Left `2` (deg XYZ) | Left `3` (deg XYZ) | Right `1` (deg XYZ) | Right `2` (deg XYZ) | Right `3` (deg XYZ) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Thumb`** | `(4.0, +14.0, -12.0)` | `(0.0, 0.0, 0.0)` | `(0.0, 0.0, 0.0)` | `(4.0, -14.0, +12.0)` | `(0.0, 0.0, 0.0)` | `(0.0, 0.0, 0.0)` |
| **`Index`** | `(-4.0, 0.0, +6.00)` | `(-2.0, 0.0, 0.0)` | `(-2.0, 0.0, 0.0)` | `(-4.0, 0.0, -6.00)` | `(-2.0, 0.0, 0.0)` | `(-2.0, 0.0, 0.0)` |
| **`Middle`** | `(-4.0, 0.0, +1.50)` | `(-2.0, 0.0, 0.0)` | `(-2.0, 0.0, 0.0)` | `(-4.0, 0.0, -1.50)` | `(-2.0, 0.0, 0.0)` | `(-2.0, 0.0, 0.0)` |
| **`Ring`** | `(-4.0, 0.0, -2.70)` | `(-2.0, 0.0, 0.0)` | `(-2.0, 0.0, 0.0)` | `(-4.0, 0.0, +2.70)` | `(-2.0, 0.0, 0.0)` | `(-2.0, 0.0, 0.0)` |
| **`Pinky`** | `(-4.0, 0.0, -6.90)` | `(-2.0, 0.0, 0.0)` | `(-2.0, 0.0, 0.0)` | `(-4.0, 0.0, +6.90)` | `(-2.0, 0.0, 0.0)` | `(-2.0, 0.0, 0.0)` |

### Biomechanical & Anti-Collision Invariants
- **Wide Roll Arms Clearing Tucked Thighs:** Placing `left_hand`/`right_hand` laterally wide (`X = +0.240 m / -0.230 m`, `Y = -0.260 m / -0.250 m`) with aggressive lateral elbow poles (`X = ±0.640 m`) frames both elbows outside the tucked thighs (`elbow_l.x = +0.360 m` vs `knee_l.x = +0.183 m`; `elbow_r.x = -0.401 m` vs `knee_r.x = -0.166 m`). Actual 3D arm-to-leg capsule clearance is **`28.4 cm`** (`R_ForeArm <-> R_Thigh`), exceeding both the Pose `06` tight-tuck gate (`5.2 cm`) and standard gate (`8.8 cm`) by more than `3×`!
- **Chin-Tucked Helmet Safety (Zero Neck/Floor Crush):** Explicit `head_rot_deg = (+28.0°, 0.0°, +22.0°)` turns the head away from the rolling right shoulder and holds `crownZ = +0.0782 m` (`>= 0.050 m` floor clearance gate) while `hand_to_head = (0.278 m, 0.312 m)` (`>= 0.180 m`).
- **Dual Flat Floor-Brace Palms:** Both hands lock `palm_in = (0.0, 0.0, -1.0)` straight into the ground with forward-splayed `palm_dir = (±0.150, -0.988, 0.000)` and `open_flat` fingers, ensuring realistic load distribution on `Z = 0.000 m` with zero underground wrist dip.

### Machine-Readable JSON Specification (Pose 06)

```json
{
  "meta": {
    "id": "06",
    "slug": "Pose_06_Evasive_Dodge_Roll",
    "title": "ACTION POSE 06 — EVASIVE DODGE ROLL",
    "reference_image": "Pose_06_Evasive_Dodge_Roll_BoneRig.png",
    "reference_sheet_hero": "Leo (1.82m base, 0.88m peak arched-back height)",
    "canonical_base_height_m": 1.85,
    "stance_height_m": 0.9,
    "ground_floor_z_m": 0.0,
    "coordinate_convention": "-Y=Forward, +X=Left, -X=Right, +Z=Up, Euler=XYZ",
    "blueprint_heading_deg": -58.0
  },
  "canonical_spec": {
    "id": "06",
    "slug": "Pose_06_Evasive_Dodge_Roll",
    "title": "ACTION POSE 06 — EVASIVE DODGE ROLL",
    "stance_height_m": 0.9,
    "hips_pos": [0.0, 0.18, 0.625],
    "hips_rot_deg": [88.0, -10.0, 0.0],
    "spine_bend_deg": [58.0, -6.0, 0.0],
    "head_rot_deg": [28.0, 0.0, 22.0],
    "left_foot": {
      "pos": [0.155, 0.495, 0.345],
      "pole": [0.18, -0.58, 0.29],
      "foot_rot_deg": [68.0, 0.0, 4.0],
      "toe_bend_deg": 0.0
    },
    "right_foot": {
      "pos": [-0.15, 0.475, 0.25],
      "pole": [-0.18, -0.58, 0.21],
      "foot_rot_deg": [74.0, 0.0, -4.0],
      "toe_bend_deg": 0.0
    },
    "left_hand": {
      "pos": [0.24, -0.26, 0.125],
      "pole": [0.64, 0.16, 0.58],
      "grip": "flat_push",
      "palm_dir": [0.15, -0.988, 0.0],
      "palm_in": [0.0, 0.0, -1.0],
      "hand_rot_deg": [0.0, 0.0, 0.0]
    },
    "right_hand": {
      "pos": [-0.23, -0.25, 0.115],
      "pole": [-0.64, 0.12, 0.54],
      "grip": "flat_push",
      "palm_dir": [-0.15, -0.988, 0.0],
      "palm_in": [0.0, 0.0, -1.0],
      "hand_rot_deg": [0.0, 0.0, 0.0]
    },
    "prop": null,
    "weapon": null,
    "auto_ground": true,
    "cam": { "loc": [1.15, -4.4, 0.65], "target": [-0.05, 0.0, 0.42], "lens": 50.0 }
  },
  "blueprint_34_oriented_spec": {
    "heading_deg": -58.0,
    "hips_pos": [0.1526, 0.0954, 0.625],
    "hips_rot_deg": [88.0, -10.0, -58.0],
    "spine_bend_deg": [26.43, -52.19, -3.18],
    "head_rot_deg": [15.21, -23.63, 19.94],
    "left_foot": {
      "pos": [0.5019, 0.1309, 0.345],
      "pole": [-0.3965, -0.46, 0.29],
      "foot_rot_deg": [68.0, 0.0, -54.0],
      "toe_bend_deg": 0.0
    },
    "right_foot": {
      "pos": [0.3233, 0.3789, 0.25],
      "pole": [-0.5873, -0.1547, 0.21],
      "foot_rot_deg": [74.0, 0.0, -62.0],
      "toe_bend_deg": 0.0
    },
    "left_hand": {
      "pos": [-0.0933, -0.3413, 0.125],
      "pole": [0.4748, -0.458, 0.58],
      "grip": "flat_push",
      "palm_dir": [-0.7584, -0.6508, 0.0],
      "palm_in": [0.0, 0.0, -1.0],
      "hand_rot_deg": [0.0, 0.0, 0.0]
    },
    "right_hand": {
      "pos": [-0.3339, 0.0626, 0.115],
      "pole": [-0.2374, 0.6063, 0.54],
      "grip": "flat_push",
      "palm_dir": [-0.9174, -0.3964, 0.0],
      "palm_in": [0.0, 0.0, -1.0],
      "hand_rot_deg": [0.0, 0.0, 0.0]
    }
  },
  "ctrl_bones_canonical": {
    "CTRL_IK_Foot_L": { "loc": [0.155, 0.495, 0.345], "rot_deg": [68.0, 0.0, 4.0] },
    "CTRL_Toe_Roll_L": { "local_x_deg": 0.0, "ball_world": [0.1523, 0.5343, 0.1889] },
    "CTRL_Heel_Pivot_L": { "heel_world": [0.1453, 0.633, 0.3484] },
    "CTRL_Pole_Knee_L": { "loc": [0.18, -0.58, 0.29] },
    "CTRL_IK_Foot_R": { "loc": [-0.15, 0.475, 0.25], "rot_deg": [74.0, 0.0, -4.0] },
    "CTRL_Toe_Roll_R": { "local_x_deg": 0.0, "ball_world": [-0.1461, 0.5304, 0.0989] },
    "CTRL_Heel_Pivot_R": { "heel_world": [-0.1404, 0.6119, 0.2679] },
    "CTRL_Pole_Knee_R": { "loc": [-0.18, -0.58, 0.21] },
    "CTRL_IK_Hand_L": {
      "loc": [0.24, -0.26, 0.125],
      "orientation_mode": "explicit",
      "palm_dir": [0.15, -0.989, 0.0],
      "palm_in": [0.0, 0.0, -1.0],
      "world_euler_xyz_deg": [180.0, 0.0, 8.6],
      "finger_preset_ahfa": "open_flat"
    },
    "CTRL_Hand_Socket_L": { "approx_world": [0.2483, -0.3144, 0.1] },
    "CTRL_Pole_Elbow_L": { "loc": [0.64, 0.16, 0.58] },
    "CTRL_IK_Hand_R": {
      "loc": [-0.23, -0.25, 0.115],
      "orientation_mode": "explicit",
      "palm_dir": [-0.15, -0.989, 0.0],
      "palm_in": [0.0, 0.0, -1.0],
      "world_euler_xyz_deg": [180.0, 0.0, -8.6],
      "finger_preset_ahfa": "open_flat"
    },
    "CTRL_Hand_Socket_R": { "approx_world": [-0.2383, -0.3044, 0.09] },
    "CTRL_Pole_Elbow_R": { "loc": [-0.64, 0.12, 0.54] }
  },
  "fk_verification": {
    "est_top_z_m": 0.815,
    "crown_z_m": 0.0782,
    "leg_reach_m": { "L": 0.4122, "R": 0.4448 },
    "knee_interior_deg": { "L": 58.9, "R": 64.1 },
    "arm_reach_m": { "L": 0.3631, "R": 0.2957 },
    "elbow_interior_deg": { "L": 78.3, "R": 61.9 },
    "boot_z_m": { "L": 0.1569, "R": 0.0669 },
    "arm_leg_min_cm": 28.4,
    "arm_leg_pair": "R_ForeArm<->R_Thigh",
    "hand_to_head_m": { "L": 0.278, "R": 0.312 }
  }
}
```

---

## 7. Quick-Reference Comparison Matrix & Copy-Paste Blender Loader

### 7.1 Poses 01–06 Verification Summary (`1.850 m` Canonical Base)

| ID | Slug | Sheet Hero / Height | Canonical Stance (`estTop`) | Hips Z (m) | Heading (`3/4`) | Knee Angle `(L / R)` | Elbow Angle `(L / R)` | Toe Roll `(L / R)` | Finger Preset `(L / R)` | Min Arm-Leg Clearance |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **01** | `Pose_01_Tactical_Idle` | Marcus `1.82 / 1.85 m` | `1.82 m` (`1.819 m`) | `0.970` | `0.0°` | `152.3° / 152.7°` | `99.2° / 85.3°` | `0° / 0°` | `rifle_grip_trigger` / `rifle_grip_trigger` | `37.5 cm` (PASS) |
| **02** | `Pose_02_Tactical_Run` | Jax `1.88 / 1.95 m` | `1.76 m` (`1.749 m`) | `0.922` | `-24.0°` | `139.7° / 148.6°` | `83.2° / 90.4°` | `+30° / 0°` | `fist` / `fist` | `29.4 cm` (PASS) |
| **03** | `Pose_03_Tactical_Sprint` | Leo `1.68 / 1.82 m` | `1.68 m` (`1.678 m`) | `0.892` | `-34.0°` | `99.7° / 140.8°` | `88.5° / 58.4°` | `0° / +24°` | `fist` / `fist` | `34.8 cm` (PASS) |
| **04** | `Pose_04_Combat_Slide` | Elena `1.02 / 1.74 m` | `0.98 m` (`1.000 m`) | `0.245` | `-40.0°` | `136.8° / 47.6°` | `112.0° / 131.9°` | `0° / 0°` | `open_flat` / `fist` | `29.2 cm` (PASS) |
| **05** | `Pose_05_Tactical_Crouch` | Talia `1.08 / 1.68 m` | `1.12 m` (`1.124 m`) | `0.470` | `-28.0°` | `46.9° / 81.3°` | `74.6° / 69.8°` | `+42° / 0°` | `rifle_grip_trigger` / `rifle_grip_trigger` | `23.7 cm` (PASS) |
| **06** | `Pose_06_Evasive_Dodge_Roll` | Leo `0.88 / 1.82 m` | `0.90 m` (`0.815 m`) | `0.625` | `-58.0°` | `58.9° / 64.1°` | `78.3° / 61.9°` | `0° / 0°` | `open_flat` / `open_flat` | `28.4 cm` (PASS) |

### 7.2 Drop-In Blender Python Usage Pattern

Any `canonical_spec` JSON block above can be pasted directly into a Blender 5.3.1 script using the shared `attach_foot_armature.py` + `attach_hand_finger_armature.py` + `rig_ctrl_v2.py` pipeline:

```python
import json
import attach_foot_armature as afa
import attach_hand_finger_armature as ahfa
import rig_ctrl_v2 as rcv2
import marcus_ik_engine as engine

# 1. One-time rig attachment on any Mixamo-compatible character armature
arm = engine.get_armature()
if not rcv2.has_ctrl_bones(arm):
    afa.attach_foot_armature(arm)
    ahfa.attach_hand_armature(arm)
rcv2.attach_ctrl_constraints(arm)

# 2. Load any pose JSON block from this document and apply directly
pose_doc = json.loads(POSE_JSON_STRING)
diag = engine.apply_pose(pose_doc["canonical_spec"])
assert not diag["audit_issues"], f"3D audit failed: {diag['audit_issues']}"
```
