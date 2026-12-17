# FALSE POSITIVE — Core Action Poses 07–12: Armature & Bone Specification

> **Document Scope:** Complete, directly copy-pasteable 3D world-space armature, bone transform, IK pole, foot/toe-roll, wrist orientation, 15-bone finger articulation, context prop, anti-collision, and machine-readable JSON specification for **Action Poses 07–12**.
>
> **Canonical Verified Sources:**
> - Nano Banana 54-Bone Blueprints: `renders_rig_sheets/action_poses_12/Pose_{07..12}_*_BoneRig.png`
> - Canonical Marcus (`1.850 m`) Spec: `scripts/marcus_poses/marcus_poses_07_12.py`
> - Verified Elena (`1.740 m`) Retarget & Bespoke Overrides: `scripts/elena_poses/elena_all_27_poses.py`
> - Shared Control Bone & 3D Anti-Collision Engine: `scripts/rig_ctrl_v2.py`, `scripts/attach_foot_armature.py`, `scripts/attach_hand_finger_armature.py`

---

## 1. Global Coordinate System, Rig Basis & Invariants

### 1.1 World Coordinate System & Sign Conventions

| Axis / Angle | Direction / Positive Sign Meaning | Rest Reference |
|---|---|---|
| **`-Y`** | **Forward** (toward front studio camera) | Character faces `-Y` in T-pose / A-pose rest |
| **`+Y`** | **Backward** (toward studio backdrop at `Y = +0.950 m`) | All joints must keep `Y <= +0.880 m` |
| **`-X`** | Character's **Anatomical RIGHT** (viewer's left) | Right limbs sit in `-X` in rest |
| **`+X`** | Character's **Anatomical LEFT** (viewer's right) | Left limbs sit in `+X` in rest |
| **`+Z`** | **Up** (`Z = 0.000 m` = ground plane) | Standing crown: Marcus `1.850 m`, Elena `1.740 m` |
| **Euler `+X` (Pitch)** | Leans pelvis/torso/head forward toward `-Y` / ground; tips foot toe **DOWN** (plantarflexion / heel raise) | `+84°..+88°` = belly-flat prone |
| **Euler `+Y` (Roll)** | Tilts pelvis/torso/head toward viewer's **RIGHT (`+X`)** | `-Y` tilts toward viewer's LEFT (`-X`) |
| **Euler `+Z` (Yaw)** | Turns front face/toes toward viewer's **RIGHT (`+X`)** | `-Z` turns toward viewer's LEFT (`-X`) |

### 1.2 Calibrated Skeleton Constants (Marcus Canonical vs. Elena Retarget)

| Constant | Sgt. Marcus "Zero" Cole (`Armature_Hero_Marcus`, `1.850 m`) | Elena "Sentry" Vance (`Armature_Hero_Elena`, `1.740 m`) |
|---|---|---|
| **Height Scale Ratio (`H_SCALE`)** | `1.0000` | `0.94054` (`1.740 / 1.850`), `XY_SCALE = 0.92` |
| **Rest Hips Z (`REST_HIPS_Z`)** | `0.998 m` | `1.021 m` |
| **Rest Flat-Boot Ankle Z (`REST_ANKLE_Z`)** | `0.127 m` | `0.119 m` |
| **Thigh / Shin Lengths** | `0.432 m` / `0.405 m` (sum `0.837 m`) | `0.418 m` / `0.437 m` (sum `0.855 m`) |
| **Mechanical Leg Reach Envelope** | `[0.220 m, 0.815 m]` | `[0.220 m, 0.830 m]` (`auto_clamp_legs = true`) |
| **Upper Arm / Forearm Lengths** | `0.287 m` / `0.288 m` (sum `0.575 m`) | `0.237 m` / `0.231 m` (sum `0.468 m`) |
| **Mechanical Arm Reach Envelope** | `[0.180 m, 0.540 m]` | `[0.180 m, 0.436 m]` (`auto_clamp_arms = true`) |
| **Hips → Head / Head → Crown** | `0.635 m` / `0.217 m` | `arm_ratio = 0.815` relative to shoulder center |
| **Spine FK Distribution** | `Spine: 30%`, `Spine1: 35%`, `Spine2: 35%` | Identical (`30% / 35% / 35%`) |
| **Neck / Head Explicit Euler Split** | `Neck: 35%`, `Head: 65%` (when `head_rot_deg` is set) | Identical (`35% / 65%`) |

### 1.3 Non-Deforming Control Bone Hierarchy & Pre-Bend Seeds

Every character armature MUST have the cycle-free control bones attached via `attach_foot_armature.py` + `attach_hand_finger_armature.py` and driven via `rig_ctrl_v2.py`:

| Control Bone | Parent | Driven Deform Bone(s) & Constraint | Exact Axis / Pole Law |
|---|---|---|---|
| **`CTRL_IK_Foot_L` / `_R`** | `None` (World) | `LeftLeg`/`RightLeg` (`IK`, `chain_count=2`, `pole_angle=+90°`) + `LeftFoot`/`RightFoot` (`COPY_ROTATION`, `WORLD` → `WORLD`, `REPLACE`) | Location = world ankle XYZ; World Euler `(pitch, roll, yaw)` applied to rest flat foot |
| **`CTRL_Heel_Pivot_L` / `_R`** | `CTRL_IK_Foot_L/R` | Reference heel contact pivot at `Z = 0.000 m` | Anchored `-0.28 * foot_len` aft of ankle at floor `Z = 0` |
| **`CTRL_Toe_Roll_L` / `_R`** | `CTRL_IK_Foot_L/R` | `LeftToeBase`/`RightToeBase` (`COPY_ROTATION`, `WORLD` → `WORLD`, `REPLACE`) | **Local `+X` hinge (`+deg` = toes bend UP / dorsiflexion)** parallel to `Z = 0.000 m` at ANY foot yaw |
| **`CTRL_Pole_Knee_L` / `_R`** | `None` (World) | Pole target for `LeftLeg`/`RightLeg` IK (`pole_angle = +90°`) | World XYZ point strictly in front of / outward from knee bend plane (`lever >= 0.08 m`) |
| **`CTRL_IK_Hand_L` / `_R`** | `None` (World) | `LeftForeArm`/`RightForeArm` (`IK`, `chain_count=2`, `pole_angle = 0° L / 180° R` in `rig_ctrl_v2`) + `LeftHand`/`RightHand` (`COPY_ROTATION`, `WORLD` → `WORLD`, `REPLACE`) | World orthonormal basis: **`+Y_bone = palm_dir`**, **`+Z_bone = palm_in`** (palm normal / curl direction), **`+X_bone = Y × Z`** |
| **`CTRL_Hand_Socket_L` / `_R`** | `LeftHand`/`RightHand` | Child palm pocket socket for `CHILD_OF` held weapons/props | Centered between wrist & `HandMiddle1` offset `+0.28 * hand_len` along `+Z_bone` (`palm_in`) |
| **`CTRL_Pole_Elbow_L` / `_R`** | `None` (World) | Pole target for `LeftForeArm`/`RightForeArm` IK | World XYZ point angled naturally down/out/back (`lever >= 0.08 m`; never straight at camera `-Y`) |

> **Mandatory Anti-Singularity Pre-Bend Seed (applied BEFORE every IK evaluation):**
> - `LeftForeArm`: local Euler `(0.0°, 0.0°, +38.0°)`
> - `RightForeArm`: local Euler `(0.0°, 0.0°, -38.0°)`
> - `LeftLeg` & `RightLeg`: local Euler `(-22.0°, 0.0°, 0.0°)`
>
> Prevents Blender's 2-bone IK solver from locking ramrod-straight at `180.0°` on colinear Mixamo T-pose arms.

### 1.4 15-Bone Finger Articulation Presets (Used in Poses 07–12)

Exact per-phalanx local Euler XYZ degrees from `attach_hand_finger_armature.py` (`HAND_GRIP_PRESETS`) and `rig_ctrl_v2.py` (`grip_alias`).
- **Fingers (`Index`, `Middle`, `Ring`, `Pinky` segments `1, 2, 3`):** local **`+X` curls inward toward palm (`+Z`)**; segment `1` adds Z-splay `spread * spread_map[finger] * sign` (`sign = +1` Left, `-1` Right; `spread_map = {Index: +1.0, Middle: +0.25, Ring: -0.45, Pinky: -1.15}`).
- **Thumb (`Thumb1`, `Thumb2`, `Thumb3`):** local **`+X` curls inward**; **`Thumb1 = (t_cx, +14°*sign, -t_oz*sign)`**, **`Thumb2 = (t_p, 0°, -0.35*t_p*sign)`**, **`Thumb3 = (t_d, 0°, -0.25*t_d*sign)`** — permanently locked **`-Z` on LeftHand / `+Z` on RightHand** so thumbs oppose INWARD across the palm.

| Spec `grip` Key | Canonical Preset (`HAND_GRIP_PRESETS`) | Index `(1, 2, 3)` X° | Middle `(1, 2, 3)` X° | Ring `(1, 2, 3)` X° | Pinky `(1, 2, 3)` X° | Thumb `(cx, oz, p, d)`° | Spread° | Used In |
|---|---|---|---|---|---|---|---|---|
| `flat_push` | `open_flat` | `(-4, -2, -2)` | `(-4, -2, -2)` | `(-4, -2, -2)` | `(-4, -2, -2)` | `(4, 12, 0, 0)` | `6.0°` | Pose 07 (L), Pose 12 (L/R) |
| `fist` | `fist` | `(82, 88, 68)` | `(86, 92, 72)` | `(88, 94, 74)` | `(90, 96, 76)` | `(36, 46, 34, 42)` | `0.0°` | Pose 07 (R), Pose 09 (L/R) |
| `grip` | `rifle_grip_trigger` | `(28, 44, 22)` | `(66, 74, 50)` | `(72, 78, 54)` | `(76, 82, 58)` | `(24, 44, 22, 18)` | `1.0°` | Pose 08 (L/R), Pose 10 (R) |
| `cup` | `forend_cup` | `(42, 52, 34)` | `(48, 58, 38)` | `(52, 60, 40)` | `(54, 62, 42)` | `(20, 34, 16, 12)` | `4.0°` | Pose 10 (L), Pose 11 (L) |
| `pinch` | `pinch_shell_injector` | `(46, 56, 32)` | `(50, 58, 34)` | `(68, 74, 52)` | `(74, 80, 56)` | `(34, 52, 26, 22)` | `1.0°` | Pose 11 (R) |

### 1.5 Universal 3D Anti-Collision Gate (`rig_ctrl_v2.audit_pose_3d`)

Every pose in Poses 07–12 MUST pass all four automated zero-render mesh & skeleton checks:
1. **Boot Floor Gate:** `boot_z_min >= floor_z - 0.008 m` (target `>= 0.000 m`, zero heel/toe sink; flat military combat boots only — zero stiletto heels).
2. **Hand Floor Gate:** `hand_z_min >= floor_z - 0.008 m` (target `>= 0.000 m`, flat palms strictly ON TOP of floor or barrier top).
3. **Arm-to-Leg 3D Capsule Clearance Gate:** Minimum segment-to-segment distance across `{L/R_UpperArm, L/R_ForeArm} × {L/R_Thigh, L/R_Shin}` **`>= 8.8 cm`** (`>= 14.0 cm` required on Pose 11 Kneeling Field Heal).
4. **Context-Prop OBB Gate:** Zero joint penetration `> 1.2 cm` inside any mesh in `Pose_Context_Props`.

---

## 2. Pose 07 — Barrier Vault / Mantle

### 2.1 Pose Metadata & Context Prop

| Field | Value (Marcus `1.850 m` Canonical) | Value (Elena `1.740 m` Bespoke Override) |
|---|---|---|
| **Pose ID** | `07` | `07` |
| **Slug** | `Pose_07_Barrier_Vault` | `Pose_07_Barrier_Vault` |
| **Title** | `ACTION POSE 07 — BARRIER VAULT / MANTLE` | `ACTION POSE 07 — BARRIER VAULT / MANTLE` |
| **Reference Blueprint PNG** | `Pose_07_Barrier_Vault_BoneRig.png` (Ref peak `1.55 m` over barrier) | `Pose_07_Barrier_Vault_BoneRig.png` |
| **Stance / Peak Height (m)** | `1.68 m` (FK crown `Z = 1.8065 m` mid-vault crest) | `1.58 m` |
| **Ground / Surface Floor Z (m)** | Ground `Z = 0.000 m`; Vault contact plane `Z = 1.000 m` | Ground `Z = 0.000 m`; Vault contact plane `Z = 0.960 m` |
| **`auto_ground`** | **`false`** (airborne speed-vault supported on barrier top!) | **`false`** |
| **Context Prop** | `Prop_VaultBarrier` (`type: "vault_barrier"`) | `Prop_VaultBarrier` (`type: "vault_barrier"`) |
| **Prop Center World XYZ (m)** | `(0.0000, 0.0000, 0.5000)` | `(0.0000, 0.0000, 0.4800)` |
| **Prop Dimensions `(W, D, H)` (m)** | `(1.350, 0.420, 1.000)` → AABB `X∈[-0.675,+0.675]`, `Y∈[-0.210,+0.210]`, `Z∈[0.000,+1.000]` | `(1.300, 0.400, 0.960)` → AABB `X∈[-0.650,+0.650]`, `Y∈[-0.200,+0.200]`, `Z∈[0.000,+0.960]` |
| **Weapon** | `None` (unarmed vault) | `None` |
| **Studio Camera** | `loc=(0.65, -5.85, 1.08)`, `target=(-0.04, 0.00, 1.04)`, `lens=50.0 mm` | Identical |

**Visual Blueprint Notes (`Pose_07_Barrier_Vault_BoneRig.png`):** Dynamic one-handed lateral speed-vault / mantle. Left support arm is posted vertically onto the barrier top with flat splayed fingers; torso pitches forward and rolls right over the posted left shoulder; right counterbalance arm flares high and outward to viewer's left (`-X`); both knees tuck high and sweep diagonally to viewer's left completely clearing the top plane of the barrier.

### 2.2 Full Bone Transform Table (Marcus `1.850 m` Canonical)

| Bone / Controller | World Location XYZ (m) | Rotation Euler XYZ (deg) | Pole Vector XYZ (m) | Foot/Toe Roll / Hand Basis & 15-Bone Finger Preset |
|---|---|---|---|---|
| **`Hips`** | `(-0.0800, +0.0200, +1.1750)` | `(+28.00, +18.00, +8.00)` | — | Airborne pelvis pitched forward & rolled over support arm |
| **`Spine`** (30% bend) | `(-0.0475, -0.0214, +1.2565)` | `(+6.60, +3.60, -2.40)` (delta) | — | Cumulative `spine_bend_deg = (+22.0, +12.0, -8.0)` |
| **`Spine1`** (35% bend) | `(-0.0004, -0.0911, +1.3556)` | `(+7.70, +4.20, -2.80)` (delta) | — | Smooth thoracic arch forward over barrier |
| **`Spine2`** (35% bend) | `(+0.0528, -0.1825, +1.4473)` | `(+7.70, +4.20, -2.80)` (delta) | — | Upper chest cleared ahead of barrier centerline |
| **`Neck` / `Head`** | `(+0.1179, -0.3108, +1.5379)` / `(+0.1555, -0.3847, +1.5901)` | `(+4.26, 0.00, -4.36)` (solved `head_look_at`) | — | `head_look_at = (-0.12, -4.00, +1.32)` (eyes locked downrange) |
| **`LeftShoulder` (Clavicle)** | `(+0.1393, -0.2566, +1.4959)` | `(0.00, +10.00, 0.00)` | — | Depressed/locked into barrier load-bearing column (`ShL = (+0.2468, -0.2379, +1.4165)`) |
| **`RightShoulder` (Clavicle)** | `(+0.0596, -0.2691, +1.5357)` | `(0.00, +6.00, 0.00)` | — | Counterbalance shoulder lift (`ShR = (-0.0532, -0.2878, +1.6075)`) |
| **`LeftForeArm` (Elbow_L)** | `(+0.3517, +0.0114, +1.3203)` | Solved 2-bone IK (`87.6°` bend) | `CTRL_Pole_Elbow_L: (+0.4800, +0.3400, +1.2800)` | Arm reach `0.398 m` (`73.7%` of `0.540 m` max) |
| **`RightForeArm` (Elbow_R)** | `(-0.2165, -0.0814, +1.4929)` | Solved 2-bone IK (`92.4°` bend) | `CTRL_Pole_Elbow_R: (-0.3600, +0.2200, +1.3600)` | Arm reach `0.415 m` (`76.9%` of `0.540 m` max) |
| **`CTRL_IK_Hand_L`** (`LeftHand`) | `(+0.3400, -0.1000, +1.0550)` | `(+180.00, 0.00, +14.45)` (from basis; `hand_rot_deg=(0,0,0)`) | `(+0.4800, +0.3400, +1.2800)` | `palm_dir=(0.25, -0.97, 0.00)`, **`palm_in=(0.00, 0.00, -1.00)`**; Grip: `flat_push` → **`open_flat`** |
| **`CTRL_IK_Hand_R`** (`RightHand`) | `(-0.4400, -0.2600, +1.4600)` | `(-166.38, -18.57, -55.75)` (from basis; `hand_rot_deg=(0,0,0)`) | `(-0.3600, +0.2200, +1.3600)` | `palm_dir=(-0.75, -0.60, -0.22)`, `palm_in=(0.20, -0.25, -0.95)`; Grip: **`fist`** |
| **`LeftLeg` (Knee_L)** | `(+0.0695, -0.3386, +1.2981)` | Solved 2-bone IK (`65.6°` tuck) | `CTRL_Pole_Knee_L: (-0.0600, -0.8200, +1.5000)` | Leg reach `0.454 m` (`55.7%` of `0.815 m` max); `HipL = (-0.0019, +0.0471, +1.1171)` |
| **`RightLeg` (Knee_R)** | `(-0.2681, -0.3616, +1.3544)` | Solved 2-bone IK (`67.7°` tuck) | `CTRL_Pole_Knee_R: (-0.4200, -0.7800, +1.5400)` | Leg reach `0.466 m` (`57.2%` of `0.815 m` max); `HipR = (-0.1809, +0.0219, +1.1758)` |
| **`CTRL_IK_Foot_L`** / **`CTRL_Toe_Roll_L`** | `(-0.3200, -0.2600, +1.2200)` | Foot: `(+28.00, +18.00, -24.00)` / Toe X: `0.0°` | `(-0.0600, -0.8200, +1.5000)` | Inner trailing boot tucked cleanly under right thigh (`sole Z >= 1.11 m`) |
| **`CTRL_IK_Foot_R`** / **`CTRL_Toe_Roll_R`** | `(-0.6000, -0.1800, +1.2100)` | Foot: `(+24.00, +16.00, -32.00)` / Toe X: `0.0°` | `(-0.4200, -0.7800, +1.5400)` | Outer lead boot swept diagonally left (`sole Z >= 1.10 m`) |

### 2.3 Verified Elena (`1.740 m`) Bespoke Barrier Override

- **Prop:** `Prop_VaultBarrier` lowered to `pos = (0.000, 0.000, 0.480)`, `size = (1.300, 0.400, 0.960)` → barrier top plane at **`Z = 0.960 m`**.
- **Hips:** `(-0.0736, +0.0184, +1.1720)`, same Euler `(+28.0, +18.0, +8.0)` & `spine_bend_deg = (+22.0, +12.0, -8.0)`.
- **Left Hand (`CTRL_IK_Hand_L`):** `pos = (+0.2611, -0.0739, +1.0050)` (`+4.5 cm` wrist thickness above `Z = 0.960 m` barrier top), `pole = (+0.3886, +0.2949, +1.2488)`, `grip = "flat_push"` (`open_flat`), `palm_dir = (0.25, -0.97, 0.0)`, `palm_in = (0.0, 0.0, -1.0)`.
- **Right Hand (`CTRL_IK_Hand_R`):** `pos = (-0.3594, -0.2042, +1.4076)`, `pole = (-0.2979, +0.1929, +1.3168)`, `grip = "fist"`.
- **Feet:** `LeftFoot = (-0.2944, -0.2392, +1.1475)` (`pole = (-0.0552, -0.7544, +1.4108)`), `RightFoot = (-0.5520, -0.1656, +1.1381)` (`pole = (-0.3864, -0.7176, +1.4484)`), `auto_ground = False`.

### 2.4 Explicit Anti-Collision & Grounding Rules (Pose 07)

1. **Flat Palm 0 cm Flush on Barrier Top:** `CTRL_IK_Hand_L` MUST lock **`palm_in = (0.0, 0.0, -1.0)`** with `grip = "flat_push"` (`open_flat` — fingers extended `-4°/-2°/-2°`, spread `6.0°`) and wrist height `Z = barrier_top_z + 0.055 m` (Marcus `1.055 m` atop `1.000 m`; Elena `1.005 m` atop `0.960 m`) so the flat gloved palm presses **0.0 cm flush ON TOP** of the concrete barrier with zero wrist collapse or fingers sinking into the barrier mesh.
2. **Disable `auto_ground`:** MUST set **`auto_ground = False`** — enabling `auto_ground` would drag the entire vaulting character down `1.10 m` to `Z = 0.000 m` straight through the solid barrier.
3. **Barrier Top Clearance (`>= 8 cm` boots, `>= 15 cm` knees):** Both boot lowest soles MUST stay `>= barrier_top_z + 0.080 m` (Marcus `>= 1.080 m`, actual `~1.10 m`) and both knees `>= barrier_top_z + 0.150 m` (`KneL = 1.298 m`, `KneR = 1.354 m`).
4. **Counterbalance Arm Clearance:** Right arm MUST stay lifted cleanly above the vaulting right shin (`Hand_R Z = 1.460 m` vs `KneR Z = 1.354 m`, verified 3D segment clearance **`17.0 cm`** `R_ForeArm <-> R_Shin` >> `8.8 cm` gate).

### 2.5 Machine-Readable JSON Block (Pose 07)

```json
{
  "id": "07",
  "slug": "Pose_07_Barrier_Vault",
  "title": "ACTION POSE 07 — BARRIER VAULT / MANTLE",
  "reference_image": "Pose_07_Barrier_Vault_BoneRig.png",
  "stance_height_m": 1.68,
  "floor_z": 0.0,
  "contact_surface_z": 1.0,
  "auto_ground": false,
  "hips_pos": [-0.08, 0.02, 1.175],
  "hips_rot_deg": [28.0, 18.0, 8.0],
  "spine_bend_deg": [22.0, 12.0, -8.0],
  "clavicle_l_deg": [0.0, 10.0, 0.0],
  "clavicle_r_deg": [0.0, 6.0, 0.0],
  "head_look_at": [-0.12, -4.0, 1.32],
  "head_rot_deg": null,
  "prop": {
    "type": "vault_barrier",
    "object_name": "Prop_VaultBarrier",
    "pos": [0.0, 0.0, 0.5],
    "size": [1.35, 0.42, 1.0]
  },
  "weapon": null,
  "left_foot": {
    "pos": [-0.32, -0.26, 1.22],
    "pole": [-0.06, -0.82, 1.5],
    "foot_rot_deg": [28.0, 18.0, -24.0],
    "toe_bend_deg": 0.0
  },
  "right_foot": {
    "pos": [-0.6, -0.18, 1.21],
    "pole": [-0.42, -0.78, 1.54],
    "foot_rot_deg": [24.0, 16.0, -32.0],
    "toe_bend_deg": 0.0
  },
  "left_hand": {
    "pos": [0.34, -0.1, 1.055],
    "pole": [0.48, 0.34, 1.28],
    "grip": "flat_push",
    "finger_preset_15bone": "open_flat",
    "palm_dir": [0.25, -0.97, 0.0],
    "palm_in": [0.0, 0.0, -1.0],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_world_euler_xyz_deg": [180.0, 0.0, 14.45]
  },
  "right_hand": {
    "pos": [-0.44, -0.26, 1.46],
    "pole": [-0.36, 0.22, 1.36],
    "grip": "fist",
    "finger_preset_15bone": "fist",
    "palm_dir": [-0.75, -0.6, -0.22],
    "palm_in": [0.2, -0.25, -0.95],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_world_euler_xyz_deg": [-166.38, -18.57, -55.75]
  },
  "cam": {
    "loc": [0.65, -5.85, 1.08],
    "target": [-0.04, 0.0, 1.04],
    "lens": 50.0
  },
  "elena_1_74m_spec": {
    "id": "07",
    "slug": "Pose_07_Barrier_Vault",
    "stance_height_m": 1.58,
    "floor_z": 0.0,
    "contact_surface_z": 0.96,
    "auto_ground": false,
    "auto_clamp_arms": true,
    "max_arm_reach": 0.436,
    "auto_clamp_legs": true,
    "max_leg_reach": 0.83,
    "hips_pos": [-0.0736, 0.0184, 1.172],
    "hips_rot_deg": [28.0, 18.0, 8.0],
    "spine_bend_deg": [22.0, 12.0, -8.0],
    "clavicle_l_deg": [0.0, 10.0, 0.0],
    "clavicle_r_deg": [0.0, 6.0, 0.0],
    "head_look_at": [-0.12, -4.0, 1.32],
    "prop": {
      "type": "vault_barrier",
      "pos": [0.0, 0.0, 0.48],
      "size": [1.3, 0.4, 0.96]
    },
    "left_foot": {
      "pos": [-0.2944, -0.2392, 1.1475],
      "pole": [-0.0552, -0.7544, 1.4108],
      "foot_rot_deg": [28.0, 18.0, -24.0],
      "toe_bend_deg": 0.0
    },
    "right_foot": {
      "pos": [-0.552, -0.1656, 1.1381],
      "pole": [-0.3864, -0.7176, 1.4484],
      "foot_rot_deg": [24.0, 16.0, -32.0],
      "toe_bend_deg": 0.0
    },
    "left_hand": {
      "pos": [0.2611, -0.0739, 1.005],
      "pole": [0.3886, 0.2949, 1.2488],
      "grip": "flat_push",
      "palm_dir": [0.25, -0.97, 0.0],
      "palm_in": [0.0, 0.0, -1.0],
      "hand_rot_deg": [0.0, 0.0, 0.0]
    },
    "right_hand": {
      "pos": [-0.3594, -0.2042, 1.4076],
      "pole": [-0.2979, 0.1929, 1.3168],
      "grip": "fist",
      "palm_dir": [-0.75, -0.6, -0.22],
      "palm_in": [0.2, -0.25, -0.95],
      "hand_rot_deg": [0.0, 0.0, 0.0]
    }
  },
  "anti_collision_gates": {
    "left_palm_flush_barrier_top": true,
    "min_sole_over_barrier_m": 0.08,
    "min_arm_leg_clearance_cm": 8.8,
    "verified_arm_leg_clearance_cm": 17.0
  }
}
```

---

## 3. Pose 08 — Cover Wall-Lean Peek

### 3.1 Pose Metadata & Context Prop

| Field | Value (Marcus `1.850 m` Canonical) | Value (Elena `1.740 m` Retarget) |
|---|---|---|
| **Pose ID** | `08` | `08` |
| **Slug** | `Pose_08_Cover_Wall_Lean` | `Pose_08_Cover_Wall_Lean` |
| **Title** | `ACTION POSE 08 — COVER WALL-LEAN PEEK` | `ACTION POSE 08 — COVER WALL-LEAN PEEK` |
| **Reference Blueprint PNG** | `Pose_08_Cover_Wall_Lean_BoneRig.png` (Ref height `1.85 m`, mirrored to lean right `+X` around left cover column) | `Pose_08_Cover_Wall_Lean_BoneRig.png` |
| **Stance Height (m)** | `1.74 m` (FK crown `Z = 1.6951 m`) | `1.637 m` |
| **Ground / Surface Floor Z (m)** | `0.000 m` | `0.000 m` |
| **`auto_ground`** | `true` | `true` |
| **Context Prop** | `Prop_CoverWall` (`type: "cover_wall_left"`) | `Prop_CoverWall` (`type: "cover_wall_left"`) |
| **Prop Center World XYZ (m)** | `(-0.6800, -0.0500, +1.0500)` | `(-0.5984, -0.0450, +0.9876)` |
| **Prop Dimensions `(W, D, H)` (m)** | `(0.450, 0.450, 2.100)` → inner right face at **`X = -0.455 m`**, AABB `X∈[-0.905,-0.455]`, `Y∈[-0.275,+0.175]`, `Z∈[0.000,+2.100]` | `(0.4275, 0.4275, 1.9751)` → inner right face at **`X = -0.3847 m`** |
| **Weapon** | `None` (unarmed tactical peek guard) | `None` |
| **Studio Camera** | `loc=(0.65, -5.65, 1.02)`, `target=(0.00, 0.00, 0.94)`, `lens=50.0 mm` | Identical |

**Visual Blueprint Notes (`Pose_08_Cover_Wall_Lean_BoneRig.png`):** Standing high-cover corner peek. Feet remain planted wide and solidly grounded behind cover while the thoracic spine rolls decisively laterally (`+20°` spine + `+8°` hips = `+28°` total roll) out past the vertical column edge so the head/eyes and tactical ready hands acquire downrange targets without exposing the lower body.

### 3.2 Full Bone Transform Table (Marcus `1.850 m` Canonical)

| Bone / Controller | World Location XYZ (m) | Rotation Euler XYZ (deg) | Pole Vector XYZ (m) | Foot/Toe Roll / Hand Basis & 15-Bone Finger Preset |
|---|---|---|---|---|
| **`Hips`** | `(-0.0400, +0.0400, +0.9100)` | `(+8.00, +8.00, +10.00)` | — | Shifted `+0.06 m` clear of cover pillar base; slight right lean |
| **`Spine`** (30% bend) | `(-0.0245, +0.0290, +1.0051)` | `(+3.00, +6.00, +2.40)` (delta) | — | Cumulative `spine_bend_deg = (+10.0, +20.0, +8.0)` |
| **`Spine1`** (35% bend) | `(+0.0103, +0.0091, +1.1288)` | `(+3.50, +7.00, +2.80)` (delta) | — | Progressive lateral torso peek around vertical corner |
| **`Spine2`** (35% bend) | `(+0.0649, -0.0178, +1.2549)` | `(+3.50, +7.00, +2.80)` (delta) | — | Upper chest cleared `+0.52 m` right of wall inner edge |
| **`Neck` / `Head`** | `(+0.1510, -0.0556, +1.3965)` / `(+0.2006, -0.0774, +1.4781)` | `(-1.06, 0.00, +3.23)` (solved `head_look_at`) | — | `head_look_at = (+0.45, -4.50, +1.56)` (upright level sightline; `Crown X = +0.2004 m`, `+24 cm` lean right of hips!) |
| **`LeftShoulder` / `RightShoulder`** | `(+0.1591, -0.0190, +1.3353)` / `(+0.0834, -0.0494, +1.3732)` | `(0.00, 0.00, 0.00)` / `(0.00, 0.00, 0.00)` | — | `ShL = (+0.2727, +0.0266, +1.2784)`, `ShR = (-0.0302, -0.0951, +1.4301)` |
| **`LeftForeArm` (Elbow_L)** | `(+0.4280, -0.1910, +1.1742)` | Solved 2-bone IK (`93.9°` bend) | `CTRL_Pole_Elbow_L: (+0.5800, -0.0800, +1.0200)` | Arm reach `0.420 m` (`77.8%` of `0.540 m` max) |
| **`RightForeArm` (Elbow_R)** | `(-0.1319, -0.1202, +1.1629)` | Solved 2-bone IK (`56.4°` tuck) | `CTRL_Pole_Elbow_R: (-0.2800, +0.1200, +1.0400)` | Arm reach `0.272 m` (`50.4%` of `0.540 m` max); elbow `+32.3 cm` clear of wall! |
| **`CTRL_IK_Hand_L`** (`LeftHand`) | `(+0.2900, -0.3900, +1.3300)` | `(+15.56, +58.28, -151.93)` (from basis) | `(+0.5800, -0.0800, +1.0200)` | `palm_dir=(0.25, -0.95, 0.14)`, `palm_in=(-0.82, -0.25, 0.52)`; Grip: `grip` → **`rifle_grip_trigger`** |
| **`CTRL_IK_Hand_R`** (`RightHand`) | `(+0.0100, -0.3300, +1.3000)` | `(+147.38, -74.86, +52.54)` (from basis) | `(-0.2800, +0.1200, +1.0400)` | `palm_dir=(0.35, -0.92, 0.14)`, `palm_in=(0.88, 0.35, -0.22)`; Grip: `grip` → **`rifle_grip_trigger`** |
| **`LeftLeg` (Knee_L)** | `(+0.1892, -0.1648, +0.5231)` | Solved 2-bone IK (`143.5°` athletic flex) | `CTRL_Pole_Knee_L: (+0.3800, -0.7800, +0.4800)` | Leg reach `0.795 m` (`97.5%` of `0.815 m` max); `HipL = (+0.0472, +0.0602, +0.8634)` |
| **`RightLeg` (Knee_R)** | `(-0.2052, -0.0676, +0.4739)` | Solved 2-bone IK (`136.2°` athletic flex) | `CTRL_Pole_Knee_R: (-0.2600, -0.5800, +0.4800)` | Leg reach `0.777 m` (`95.3%` of `0.815 m` max); `HipR = (-0.1381, +0.0275, +0.8899)` |
| **`CTRL_IK_Foot_L`** / **`CTRL_Toe_Roll_L`** | `(+0.2700, -0.1400, +0.1270)` | Foot: `(0.00, 0.00, +18.00)` / Toe X: `0.0°` | `(+0.3800, -0.7800, +0.4800)` | Peek-side flat combat boot wide forward bearing lean weight |
| **`CTRL_IK_Foot_R`** / **`CTRL_Toe_Roll_R`** | `(-0.2300, +0.1400, +0.1270)` | Foot: `(0.00, 0.00, -10.00)` / Toe X: `0.0°` | `(-0.2600, -0.5800, +0.4800)` | Cover-side flat combat boot `+22.5 cm` clear of wall inner edge |

### 3.3 Explicit Anti-Collision & Grounding Rules (Pose 08)

1. **Cover Wall Horizontal Clearance (`>= 14 cm` hard gate):** Every right-side joint (`Foot_R X = -0.230`, `Knee_R X = -0.205`, `Elbow_R X = -0.132`, `Sh_R X = -0.030`, `Hips X = -0.040`) MUST stay `>= +0.140 m` right of `Prop_CoverWall`'s inner face (`X = -0.455 m` Marcus / `-0.385 m` Elena) so tactical holsters, kneepads, and elbows NEVER clip the column.
2. **Uncrossed Forearm Peek Guard (`>= 28 cm` hand separation):** `LeftHand` (`X = +0.290 m`) sits strictly `+28.0 cm` right (`+X`) and `6.0 cm` forward (`-Y`) of `RightHand` (`X = +0.010 m`) — total 3D hand separation **`28.8 cm`** — eliminating forearm X-crossing.
3. **Flat Grounded Combat Boots:** Both boots lock `foot_rot_deg` pitch/roll at `(0°, 0°)` and `toe_bend_deg = 0.0°` flush on `Z = 0.000 m`.
4. **Decisive Peek Silhouette:** `Crown.x (+0.200 m)` MUST exceed `Hips.x (-0.040 m)` by `>= +0.14 m` (actual `+0.240 m`). Verified `ArmLegMin = 31.0 cm`.

### 3.4 Machine-Readable JSON Block (Pose 08)

```json
{
  "id": "08",
  "slug": "Pose_08_Cover_Wall_Lean",
  "title": "ACTION POSE 08 — COVER WALL-LEAN PEEK",
  "reference_image": "Pose_08_Cover_Wall_Lean_BoneRig.png",
  "stance_height_m": 1.74,
  "floor_z": 0.0,
  "auto_ground": true,
  "hips_pos": [-0.04, 0.04, 0.91],
  "hips_rot_deg": [8.0, 8.0, 10.0],
  "spine_bend_deg": [10.0, 20.0, 8.0],
  "clavicle_l_deg": [0.0, 0.0, 0.0],
  "clavicle_r_deg": [0.0, 0.0, 0.0],
  "head_look_at": [0.45, -4.5, 1.56],
  "head_rot_deg": null,
  "prop": {
    "type": "cover_wall_left",
    "object_name": "Prop_CoverWall",
    "pos": [-0.68, -0.05, 1.05],
    "size": [0.45, 0.45, 2.1]
  },
  "weapon": null,
  "left_foot": {
    "pos": [0.27, -0.14, 0.127],
    "pole": [0.38, -0.78, 0.48],
    "foot_rot_deg": [0.0, 0.0, 18.0],
    "toe_bend_deg": 0.0
  },
  "right_foot": {
    "pos": [-0.23, 0.14, 0.127],
    "pole": [-0.26, -0.58, 0.48],
    "foot_rot_deg": [0.0, 0.0, -10.0],
    "toe_bend_deg": 0.0
  },
  "left_hand": {
    "pos": [0.29, -0.39, 1.33],
    "pole": [0.58, -0.08, 1.02],
    "grip": "grip",
    "finger_preset_15bone": "rifle_grip_trigger",
    "palm_dir": [0.25, -0.95, 0.14],
    "palm_in": [-0.82, -0.25, 0.52],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_world_euler_xyz_deg": [15.56, 58.28, -151.93]
  },
  "right_hand": {
    "pos": [0.01, -0.33, 1.3],
    "pole": [-0.28, 0.12, 1.04],
    "grip": "grip",
    "finger_preset_15bone": "rifle_grip_trigger",
    "palm_dir": [0.35, -0.92, 0.14],
    "palm_in": [0.88, 0.35, -0.22],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_world_euler_xyz_deg": [147.38, -74.86, 52.54]
  },
  "cam": {
    "loc": [0.65, -5.65, 1.02],
    "target": [0.0, 0.0, 0.94],
    "lens": 50.0
  },
  "elena_1_74m_spec": {
    "id": "08",
    "slug": "Pose_08_Cover_Wall_Lean",
    "stance_height_m": 1.637,
    "floor_z": 0.0,
    "auto_ground": true,
    "auto_clamp_arms": true,
    "max_arm_reach": 0.436,
    "auto_clamp_legs": true,
    "max_leg_reach": 0.83,
    "hips_pos": [-0.0368, 0.0368, 0.9077],
    "hips_rot_deg": [8.0, 8.0, 10.0],
    "spine_bend_deg": [10.0, 20.0, 8.0],
    "head_look_at": [0.45, -4.5, 1.56],
    "prop": {
      "type": "cover_wall_left",
      "pos": [-0.5984, -0.045, 0.9876],
      "size": [0.4275, 0.4275, 1.9751]
    },
    "left_foot": {
      "pos": [0.2484, -0.1288, 0.119],
      "pole": [0.3496, -0.7176, 0.4515],
      "foot_rot_deg": [0.0, 0.0, 18.0],
      "toe_bend_deg": 0.0
    },
    "right_foot": {
      "pos": [-0.2116, 0.1288, 0.119],
      "pole": [-0.2392, -0.5336, 0.4515],
      "foot_rot_deg": [0.0, 0.0, -10.0],
      "toe_bend_deg": 0.0
    },
    "left_hand": {
      "pos": [0.2245, -0.3081, 1.2532],
      "pole": [0.4764, -0.0607, 0.9887],
      "grip": "grip",
      "palm_dir": [0.25, -0.95, 0.14],
      "palm_in": [-0.82, -0.25, 0.52],
      "hand_rot_deg": [0.0, 0.0, 0.0]
    },
    "right_hand": {
      "pos": [0.0116, -0.2592, 1.2288],
      "pole": [-0.2271, 0.1093, 1.0057],
      "grip": "grip",
      "palm_dir": [0.35, -0.92, 0.14],
      "palm_in": [0.88, 0.35, -0.22],
      "hand_rot_deg": [0.0, 0.0, 0.0]
    }
  },
  "anti_collision_gates": {
    "min_wall_inner_edge_clearance_m": 0.14,
    "verified_wall_clearance_foot_r_m": 0.225,
    "min_hand_separation_m": 0.28,
    "verified_hand_separation_m": 0.288,
    "verified_arm_leg_clearance_cm": 31.0
  }
}
```

---

## 4. Pose 09 — Light & Heavy CQB Melee (Overhead Smash Wind-Up)

### 4.1 Pose Metadata & Context Prop

| Field | Value (Marcus `1.850 m` Canonical) | Value (Elena `1.740 m` Retarget) |
|---|---|---|
| **Pose ID** | `09` | `09` |
| **Slug** | `Pose_09_Light_Heavy_Melee` | `Pose_09_Light_Heavy_Melee` |
| **Title** | `ACTION POSE 09 — HEAVY CQB MELEE OVERHEAD WIND-UP` | `ACTION POSE 09 — HEAVY CQB MELEE OVERHEAD WIND-UP` |
| **Reference Blueprint PNG** | `Pose_09_Light_Heavy_Melee_BoneRig.png` (Ref Clara `1.62 m`: Panels 1–2 = Heavy Overhead Smash Wind-Up; Panel 3 = Light Strike side profile) | `Pose_09_Light_Heavy_Melee_BoneRig.png` |
| **Stance Height (m)** | `1.75 m` (FK crown `Z = 1.7516 m`; overhead fists `Z = 1.870 m`) | `1.646 m` (overhead fists `Z = 1.6915 m`) |
| **Ground / Surface Floor Z (m)** | `0.000 m` | `0.000 m` |
| **`auto_ground`** | `true` | `true` |
| **Context Prop** | `None` | `None` |
| **Weapon** | `None` (unarmed heavy smash wind-up; compatible with two-hand axe/baton/stock smash) | `None` |
| **Studio Camera** | `loc=(0.65, -5.65, 1.06)`, `target=(0.00, 0.00, 1.00)`, `lens=50.0 mm` | Identical |

**Visual Blueprint Notes (`Pose_09_Light_Heavy_Melee_BoneRig.png`):**
- **Canonical Blender Action Pose (Panels 1 & 2 — Heavy Overhead Smash Wind-Up):** Wide power lunge base with left foot planted flat forward and rear right foot coiled on the ball of the boot (`+10°` heel raise + `+10°` toe-roll dorsiflexion); clavicles elevated `±14°`; both tight fists hoisted `~12 cm` above the helmet crown in a wide symmetric diamond frame (`0.534 m` elbow-to-elbow span) ready to drive downward.
- **Secondary Light Melee Reference (Panel 3 — Side Profile):** Same lower-body drive stance with `RightHand` extended straight forward along `-Y` at shoulder height (`~1.35 m` on `1.62 m` / `~1.52 m` on `1.85 m`) and `LeftHand` retracted to guard the chin.

### 4.2 Full Bone Transform Table (Marcus `1.850 m` Canonical)

| Bone / Controller | World Location XYZ (m) | Rotation Euler XYZ (deg) | Pole Vector XYZ (m) | Foot/Toe Roll / Hand Basis & 15-Bone Finger Preset |
|---|---|---|---|---|
| **`Hips`** | `(0.0000, +0.0200, +0.9000)` | `(+4.00, 0.00, -6.00)` | — | Centered athletic power-drive base |
| **`Spine`** (30% bend) | `(-0.0007, +0.0133, +0.9968)` | `(-1.20, 0.00, -0.60)` (delta) | — | Cumulative `spine_bend_deg = (-4.0, 0.0, -2.0)` (slight backward wind-up arch) |
| **`Spine1`** (35% bend) | `(-0.0017, +0.0070, +1.1266)` | `(-1.40, 0.00, -0.70)` (delta) | — | Chest opens slightly upward for overhead swing |
| **`Spine2`** (35% bend) | `(-0.0029, +0.0036, +1.2666)` | `(-1.40, 0.00, -0.70)` (delta) | — | Upper torso upright above hips |
| **`Neck` / `Head`** | `(-0.0042, +0.0037, +1.4366)` / `(-0.0050, +0.0038, +1.5346)` | `(+0.20, 0.00, +1.43)` (solved `head_look_at`) | — | `head_look_at = (+0.10, -4.20, +1.52)` (target lock straight ahead) |
| **`LeftShoulder` (Clavicle)** | `(+0.0422, +0.0074, +1.3819)` | `(0.00, -14.00, 0.00)` | — | Shrugged UP for overhead reach (`ShL = (+0.1716, -0.0114, +1.4153)`) |
| **`RightShoulder` (Clavicle)** | `(-0.0470, +0.0199, +1.3812)` | `(0.00, +14.00, 0.00)` | — | Shrugged UP symmetrically (`ShR = (-0.1769, +0.0386, +1.4125)`) |
| **`LeftForeArm` (Elbow_L)** | `(+0.2734, -0.0650, +1.6783)` | Solved 2-bone IK (`107.8°` diamond) | `CTRL_Pole_Elbow_L: (+0.6800, -0.1000, +1.6200)` | Arm reach `0.465 m` (`86.1%` of `0.540 m` max); `+22.3 cm` lateral flare |
| **`RightForeArm` (Elbow_R)** | `(-0.2607, -0.0440, +1.6743)` | Solved 2-bone IK (`115.0°` diamond) | `CTRL_Pole_Elbow_R: (-0.6800, -0.1000, +1.6200)` | Arm reach `0.485 m` (`89.8%` of `0.540 m` max); `0.534 m` total elbow span |
| **`CTRL_IK_Hand_L`** (`LeftHand`) | `(+0.0500, -0.0700, +1.8600)` | `(+121.53, +55.83, -74.76)` (from basis) | `(+0.6800, -0.1000, +1.6200)` | `palm_dir=(-0.32, -0.82, 0.48)`, `palm_in=(-0.86, 0.30, -0.35)`; Grip: **`fist`** |
| **`CTRL_IK_Hand_R`** (`RightHand`) | `(-0.0500, -0.0600, +1.8700)` | `(+121.53, -55.83, +74.76)` (from basis) | `(-0.6800, -0.1000, +1.6200)` | `palm_dir=(0.32, -0.82, 0.48)`, `palm_in=(0.86, 0.30, -0.35)`; Grip: **`fist`** |
| **`LeftLeg` (Knee_L)** | `(+0.2081, -0.2278, +0.5254)` | Solved 2-bone IK (`147.1°` flex) | `CTRL_Pole_Knee_L: (+0.3600, -0.8800, +0.5000)` | Leg reach `0.803 m` (`98.5%` of `0.815 m` max); `HipL = (+0.0947, +0.0124, +0.8661)` |
| **`RightLeg` (Knee_R)** | `(-0.2736, +0.0012, +0.4743)` | Solved 2-bone IK (`141.1°` drive) | `CTRL_Pole_Knee_R: (-0.4200, -0.4200, +0.4800)` | Leg reach `0.789 m` (`96.8%` of `0.815 m` max); `HipR = (-0.0942, +0.0323, +0.8661)` |
| **`CTRL_IK_Foot_L`** / **`CTRL_Toe_Roll_L`** | `(+0.2800, -0.2400, +0.1270)` | Foot: `(0.00, 0.00, +12.00)` / Toe X: `0.0°` | `(+0.3600, -0.8800, +0.5000)` | Lead flat combat boot planted 100% flush on `Z = 0.000 m` |
| **`CTRL_IK_Foot_R`** / **`CTRL_Toe_Roll_R`** | `(-0.3400, +0.2200, +0.1400)` | Foot: `(+10.00, 0.00, -26.00)` / **Toe X: `+10.0°`** | `(-0.4200, -0.4200, +0.4800)` | Rear drive boot: `+10°` heel lift compensated by `+10°` local `+X` `CTRL_Toe_Roll_R` so toe box stays flat on `Z = 0.000 m` at `-26°` yaw |

### 4.3 Explicit Anti-Collision & Grounding Rules (Pose 09)

1. **Flat Tactical Combat Boots + Matched Toe-Roll (Zero Stilettos!):** Every operator (including Elena and Clara) MUST wear **flat-soled military combat boots** flush on `Z = 0.000 m` (zero stiletto heels!). On the rear drive boot (`CTRL_IK_Foot_R`), the `+10.0°` heel-raise pitch MUST be paired 1-to-1 with **`CTRL_Toe_Roll_R` local `+X = +10.0°`** (`toe_bend_deg = 10.0`) so `RightToeBase` hinges strictly perpendicular to the `-26.0°`-yawed boot and keeps the entire forefoot flat on `Z = 0.000 m` with zero sub-floor toe clipping or sideways ankle twist.
2. **Overhead Fist & Diamond Frame Clearance:** Both fists MUST sit `>= +0.08 m` above the helmet crown (`Z = 1.86–1.87 m` vs `Crown Z = 1.752 m`), strictly slightly forward of forehead (`Y < 0.00 m`), uncrossed (`LeftHand.x = +0.05 > RightHand.x = -0.05`), with wide diamond elbows (`80°..125°` bend, lateral flare `>= 0.20 m`, elbow span `>= 0.50 m`; actual `0.534 m`).
3. **Arm-to-Leg Clearance:** Verified `ArmLegMin = 55.3 cm` (`R_UpperArm <-> R_Thigh`).

### 4.4 Machine-Readable JSON Block (Pose 09)

```json
{
  "id": "09",
  "slug": "Pose_09_Light_Heavy_Melee",
  "title": "ACTION POSE 09 — HEAVY CQB MELEE OVERHEAD WIND-UP",
  "reference_image": "Pose_09_Light_Heavy_Melee_BoneRig.png",
  "stance_height_m": 1.75,
  "floor_z": 0.0,
  "auto_ground": true,
  "hips_pos": [0.0, 0.02, 0.9],
  "hips_rot_deg": [4.0, 0.0, -6.0],
  "spine_bend_deg": [-4.0, 0.0, -2.0],
  "clavicle_l_deg": [0.0, -14.0, 0.0],
  "clavicle_r_deg": [0.0, 14.0, 0.0],
  "head_look_at": [0.1, -4.2, 1.52],
  "head_rot_deg": null,
  "prop": null,
  "weapon": null,
  "left_foot": {
    "pos": [0.28, -0.24, 0.127],
    "pole": [0.36, -0.88, 0.5],
    "foot_rot_deg": [0.0, 0.0, 12.0],
    "toe_bend_deg": 0.0
  },
  "right_foot": {
    "pos": [-0.34, 0.22, 0.14],
    "pole": [-0.42, -0.42, 0.48],
    "foot_rot_deg": [10.0, 0.0, -26.0],
    "toe_bend_deg": 10.0
  },
  "left_hand": {
    "pos": [0.05, -0.07, 1.86],
    "pole": [0.68, -0.1, 1.62],
    "grip": "fist",
    "finger_preset_15bone": "fist",
    "palm_dir": [-0.32, -0.82, 0.48],
    "palm_in": [-0.86, 0.3, -0.35],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_world_euler_xyz_deg": [121.53, 55.83, -74.76]
  },
  "right_hand": {
    "pos": [-0.05, -0.06, 1.87],
    "pole": [-0.68, -0.1, 1.62],
    "grip": "fist",
    "finger_preset_15bone": "fist",
    "palm_dir": [0.32, -0.82, 0.48],
    "palm_in": [0.86, 0.3, -0.35],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_world_euler_xyz_deg": [121.53, -55.83, 74.76]
  },
  "cam": {
    "loc": [0.65, -5.65, 1.06],
    "target": [0.0, 0.0, 1.0],
    "lens": 50.0
  },
  "elena_1_74m_spec": {
    "id": "09",
    "slug": "Pose_09_Light_Heavy_Melee",
    "stance_height_m": 1.646,
    "floor_z": 0.0,
    "auto_ground": true,
    "auto_clamp_arms": true,
    "max_arm_reach": 0.436,
    "auto_clamp_legs": true,
    "max_leg_reach": 0.83,
    "hips_pos": [0.0, 0.0184, 0.8977],
    "hips_rot_deg": [4.0, 0.0, -6.0],
    "spine_bend_deg": [-4.0, 0.0, -2.0],
    "clavicle_l_deg": [0.0, -14.0, 0.0],
    "clavicle_r_deg": [0.0, 14.0, 0.0],
    "head_look_at": [0.1, -4.2, 1.52],
    "prop": null,
    "left_foot": {
      "pos": [0.2576, -0.2208, 0.119],
      "pole": [0.3312, -0.8096, 0.4703],
      "foot_rot_deg": [0.0, 0.0, 12.0],
      "toe_bend_deg": 0.0
    },
    "right_foot": {
      "pos": [-0.3128, 0.2024, 0.119],
      "pole": [-0.3864, -0.3864, 0.4515],
      "foot_rot_deg": [10.0, 0.0, -26.0],
      "toe_bend_deg": 10.0
    },
    "left_hand": {
      "pos": [0.0331, -0.0494, 1.6834],
      "pole": [0.5643, -0.0791, 1.4972],
      "grip": "fist",
      "palm_dir": [-0.32, -0.82, 0.48],
      "palm_in": [-0.86, 0.3, -0.35],
      "hand_rot_deg": [0.0, 0.0, 0.0]
    },
    "right_hand": {
      "pos": [-0.0331, -0.0412, 1.6915],
      "pole": [-0.5643, -0.0791, 1.4972],
      "grip": "fist",
      "palm_dir": [0.32, -0.82, 0.48],
      "palm_in": [0.86, 0.3, -0.35],
      "hand_rot_deg": [0.0, 0.0, 0.0]
    }
  },
  "anti_collision_gates": {
    "flat_combat_boots_zero_stiletto": true,
    "rear_toe_roll_matches_pitch_deg": 10.0,
    "min_overhead_hand_above_crown_m": 0.08,
    "min_elbow_span_m": 0.5,
    "verified_elbow_span_m": 0.534,
    "verified_arm_leg_clearance_cm": 55.3
  }
}
```

---

## 5. Pose 10 — Combat ADS Aim / Fire / Reload Posture

### 5.1 Pose Metadata & Context Prop

| Field | Value (Marcus `1.850 m` Canonical) | Value (Elena `1.740 m` Retarget) |
|---|---|---|
| **Pose ID** | `10` | `10` |
| **Slug** | `Pose_10_ADS_Aim_Fire_Reload` | `Pose_10_ADS_Aim_Fire_Reload` |
| **Title** | `ACTION POSE 10 — COMBAT ADS AIM / FIRE POSTURE` | `ACTION POSE 10 — COMBAT ADS AIM / FIRE POSTURE` |
| **Reference Blueprint PNG** | `Pose_10_ADS_Aim_Fire_Reload_BoneRig.png` (Ref Marcus `1.78 m` athletic ADS stance) | `Pose_10_ADS_Aim_Fire_Reload_BoneRig.png` |
| **Stance Height (m)** | `1.77 m` (FK crown `Z = 1.7418 m`) | `1.665 m` |
| **Ground / Surface Floor Z (m)** | `0.000 m` | `0.000 m` |
| **`auto_ground`** | `true` | `true` |
| **Context Prop** | `None` | `None` |
| **Weapon** | `None` (canonical unarmed weapon-ready ADS posture; weaponized variants use Poses 25–27) | `None` |
| **Studio Camera** | `loc=(0.65, -5.65, 1.02)`, `target=(0.00, 0.00, 0.94)`, `lens=50.0 mm` | Identical |

**Visual Blueprint Notes (`Pose_10_ADS_Aim_Fire_Reload_BoneRig.png`):** Bladed two-handed tactical rifle ADS stance aimed diagonally toward viewer's right (`+X / -Y`). Pelvis yaws `+24°` + spine `+6°` (`+30°` total blade); forward left leg braces recoil while rear right leg anchors stability; right trigger hand (`rifle_grip_trigger`) tucks close to the right pectoral/shoulder pocket while left support hand (`forend_cup`) extends `38.7 cm` downrange along the imaginary boreline `(0.68, -0.70, 0.20)`.

### 5.2 Full Bone Transform Table (Marcus `1.850 m` Canonical)

| Bone / Controller | World Location XYZ (m) | Rotation Euler XYZ (deg) | Pole Vector XYZ (m) | Foot/Toe Roll / Hand Basis & 15-Bone Finger Preset |
|---|---|---|---|---|
| **`Hips`** | `(0.0000, 0.0000, +0.9050)` | `(+6.00, 0.00, +24.00)` | — | Bladed combat stance facing viewer-right (`+X/-Y`) |
| **`Spine`** (30% bend) | `(+0.0041, -0.0093, +1.0015)` | `(+3.00, 0.00, +1.80)` (delta) | — | Cumulative `spine_bend_deg = (+10.0, 0.0, +6.0)` (recoil-absorbing forward lean) |
| **`Spine1`** (35% bend) | `(+0.0103, -0.0282, +1.1299)` | `(+3.50, 0.00, +2.10)` (delta) | — | Smooth forward recoil management |
| **`Spine2`** (35% bend) | `(+0.0179, -0.0568, +1.2668)` | `(+3.50, 0.00, +2.10)` (delta) | — | Shoulder pocket squared toward sightline |
| **`Neck` / `Head`** | `(+0.0288, -0.1013, +1.4305)` / `(+0.0351, -0.1269, +1.5249)` | `(+1.39, 0.00, +50.16)` (solved `head_look_at`) | — | `head_look_at = (+2.40, -2.10, +1.45)` (cheek-weld sightline lock) |
| **`LeftShoulder` / `RightShoulder`** | `(+0.0593, -0.0564, +1.3835)` / `(-0.0186, -0.1008, +1.3767)` | `(0.00, 0.00, 0.00)` / `(0.00, 0.00, 0.00)` | — | `ShL = (+0.1763, +0.0103, +1.3938)`, `ShR = (-0.1356, -0.1674, +1.3664)` |
| **`LeftForeArm` (Elbow_L)** | `(+0.3553, -0.1490, +1.2359)` | Solved 2-bone IK (`96.1°` support bend) | `CTRL_Pole_Elbow_L: (+0.4200, -0.0600, +1.0400)` | Arm reach `0.428 m` (`79.3%` of `0.540 m` max; strictly `<= 0.530 m`) |
| **`RightForeArm` (Elbow_R)** | `(-0.2003, -0.3480, +1.1529)` | Solved 2-bone IK (`56.7°` tight chicken-wing tuck) | `CTRL_Pole_Elbow_R: (-0.5400, +0.0400, +0.9800)` | Arm reach `0.273 m` (`50.6%` of `0.540 m` max); elbow tucked down-out |
| **`CTRL_IK_Hand_L`** (`LeftHand`) | `(+0.3700, -0.3700, +1.4200)` | `(+14.78, +38.10, -126.58)` (from basis) | `(+0.4200, -0.0600, +1.0400)` | `palm_dir=(0.68, -0.70, 0.20)`, `palm_in=(-0.42, -0.45, 0.78)`; Grip: `cup` → **`forend_cup`** |
| **`CTRL_IK_Hand_R`** (`RightHand`) | `(-0.0100, -0.4100, +1.3600)` | `(+113.71, -77.33, +109.94)` (from basis) | `(-0.5400, +0.0400, +0.9800)` | `palm_dir=(0.68, -0.70, 0.20)`, `palm_in=(0.68, 0.72, -0.10)`; Grip: `grip` → **`rifle_grip_trigger`** |
| **`LeftLeg` (Knee_L)** | `(+0.1971, -0.2003, +0.5314)` | Solved 2-bone IK (`143.1°` brace) | `CTRL_Pole_Knee_L: (+0.4200, -0.7800, +0.5000)` | Leg reach `0.794 m` (`97.4%` of `0.815 m` max); `HipL = (+0.0853, +0.0419, +0.8712)` |
| **`RightLeg` (Knee_R)** | `(-0.1504, -0.0797, +0.4460)` | Solved 2-bone IK (`137.7°` anchor) | `CTRL_Pole_Knee_R: (-0.1000, -0.5800, +0.5000)` | Leg reach `0.781 m` (`95.8%` of `0.815 m` max); `HipR = (-0.0882, -0.0354, +0.8712)` |
| **`CTRL_IK_Foot_L`** / **`CTRL_Toe_Roll_L`** | `(+0.2200, -0.2000, +0.1270)` | Foot: `(0.00, 0.00, +26.00)` / Toe X: `0.0°` | `(+0.4200, -0.7800, +0.5000)` | Lead flat combat boot aligned with bladed `+26°` aim line |
| **`CTRL_IK_Foot_R`** / **`CTRL_Toe_Roll_R`** | `(-0.2200, +0.1600, +0.1270)` | Foot: `(0.00, 0.00, +12.00)` / Toe X: `0.0°` | `(-0.1000, -0.5800, +0.5000)` | Rear flat combat boot anchored solidly on `Z = 0.000 m` |

### 5.3 Explicit Anti-Collision & Grounding Rules (Pose 10)

1. **Co-Linear Boreline & Hand Separation (`[0.28, 0.48] m`):** Both hands share the exact aim axis `palm_dir = (0.68, -0.70, 0.20)`, with `LeftHand` extended `+38.0 cm` viewer-right (`+X`) of `RightHand` (3D hand separation = **`38.7 cm`**), ensuring zero wrist overlap and clean rifle/shotgun drop-in alignment (`pistol_grip_wrist` offset `~9.5 cm` aft of grip when weaponized).
2. **Elbow Pole Safety (Never Point Toward Camera `-Y`):** `CTRL_Pole_Elbow_R` stays down-back-out `(-0.54, +0.04, 0.98)` and `CTRL_Pole_Elbow_L` stays down-out `(+0.42, -0.06, 1.04)` so forearms never foreshorten into stumps or clip ballistic chestplate armor.
3. **100% Flat Grounded Boots:** Both `CTRL_IK_Foot_L/R` lock pitch/roll at `(0°, 0°)` and `CTRL_Toe_Roll_L/R = 0.0°` on `Z = 0.000 m`.
4. **Inward Thumb Opposition Lock:** `rifle_grip_trigger` (`Thumb1 oz = 44°`) on RightHand (`+Z`) and `forend_cup` (`Thumb1 oz = 34°`) on LeftHand (`-Z`) wrap thumbs inward across the imaginary receiver/foregrip rather than splaying outward. Verified `ArmLegMin = 43.5 cm`.

### 5.4 Machine-Readable JSON Block (Pose 10)

```json
{
  "id": "10",
  "slug": "Pose_10_ADS_Aim_Fire_Reload",
  "title": "ACTION POSE 10 — COMBAT ADS AIM / FIRE POSTURE",
  "reference_image": "Pose_10_ADS_Aim_Fire_Reload_BoneRig.png",
  "stance_height_m": 1.77,
  "floor_z": 0.0,
  "auto_ground": true,
  "hips_pos": [0.0, 0.0, 0.905],
  "hips_rot_deg": [6.0, 0.0, 24.0],
  "spine_bend_deg": [10.0, 0.0, 6.0],
  "clavicle_l_deg": [0.0, 0.0, 0.0],
  "clavicle_r_deg": [0.0, 0.0, 0.0],
  "head_look_at": [2.4, -2.1, 1.45],
  "head_rot_deg": null,
  "prop": null,
  "weapon": null,
  "left_foot": {
    "pos": [0.22, -0.2, 0.127],
    "pole": [0.42, -0.78, 0.5],
    "foot_rot_deg": [0.0, 0.0, 26.0],
    "toe_bend_deg": 0.0
  },
  "right_foot": {
    "pos": [-0.22, 0.16, 0.127],
    "pole": [-0.1, -0.58, 0.5],
    "foot_rot_deg": [0.0, 0.0, 12.0],
    "toe_bend_deg": 0.0
  },
  "left_hand": {
    "pos": [0.37, -0.37, 1.42],
    "pole": [0.42, -0.06, 1.04],
    "grip": "cup",
    "finger_preset_15bone": "forend_cup",
    "palm_dir": [0.68, -0.7, 0.2],
    "palm_in": [-0.42, -0.45, 0.78],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_world_euler_xyz_deg": [14.78, 38.1, -126.58]
  },
  "right_hand": {
    "pos": [-0.01, -0.41, 1.36],
    "pole": [-0.54, 0.04, 0.98],
    "grip": "grip",
    "finger_preset_15bone": "rifle_grip_trigger",
    "palm_dir": [0.68, -0.7, 0.2],
    "palm_in": [0.68, 0.72, -0.1],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_world_euler_xyz_deg": [113.71, -77.33, 109.94]
  },
  "cam": {
    "loc": [0.65, -5.65, 1.02],
    "target": [0.0, 0.0, 0.94],
    "lens": 50.0
  },
  "elena_1_74m_spec": {
    "id": "10",
    "slug": "Pose_10_ADS_Aim_Fire_Reload",
    "stance_height_m": 1.665,
    "floor_z": 0.0,
    "auto_ground": true,
    "auto_clamp_arms": true,
    "max_arm_reach": 0.436,
    "auto_clamp_legs": true,
    "max_leg_reach": 0.83,
    "hips_pos": [0.0, 0.0, 0.9027],
    "hips_rot_deg": [6.0, 0.0, 24.0],
    "spine_bend_deg": [10.0, 0.0, 6.0],
    "head_look_at": [2.4, -2.1, 1.45],
    "prop": null,
    "left_foot": {
      "pos": [0.2024, -0.184, 0.119],
      "pole": [0.3864, -0.7176, 0.4703],
      "foot_rot_deg": [0.0, 0.0, 26.0],
      "toe_bend_deg": 0.0
    },
    "right_foot": {
      "pos": [-0.2024, 0.1472, 0.119],
      "pole": [-0.092, -0.5336, 0.4703],
      "foot_rot_deg": [0.0, 0.0, 12.0],
      "toe_bend_deg": 0.0
    },
    "left_hand": {
      "pos": [0.2939, -0.296, 1.3257],
      "pole": [0.3432, -0.0465, 1.005],
      "grip": "cup",
      "palm_dir": [0.68, -0.7, 0.2],
      "palm_in": [-0.42, -0.45, 0.78],
      "hand_rot_deg": [0.0, 0.0, 0.0]
    },
    "right_hand": {
      "pos": [-0.0005, -0.3286, 1.2768],
      "pole": [-0.4453, 0.0385, 0.954],
      "grip": "grip",
      "palm_dir": [0.68, -0.7, 0.2],
      "palm_in": [0.68, 0.72, -0.1],
      "hand_rot_deg": [0.0, 0.0, 0.0]
    }
  },
  "anti_collision_gates": {
    "unarmed_weapon_null": true,
    "hand_separation_range_m": [0.28, 0.48],
    "verified_hand_separation_m": 0.387,
    "max_left_arm_reach_m": 0.53,
    "verified_left_arm_reach_m": 0.428,
    "verified_arm_leg_clearance_cm": 43.5
  }
}
```

---

## 6. Pose 11 — Kneeling Field Heal / Trauma Triage

### 6.1 Pose Metadata & Context Prop

| Field | Value (Marcus `1.850 m` Canonical) | Value (Elena `1.740 m` Retarget) |
|---|---|---|
| **Pose ID** | `11` | `11` |
| **Slug** | `Pose_11_Kneeling_Field_Heal` | `Pose_11_Kneeling_Field_Heal` |
| **Title** | `ACTION POSE 11 — KNEELING FIELD HEAL` | `ACTION POSE 11 — KNEELING FIELD HEAL` |
| **Reference Blueprint PNG** | `Pose_11_Kneeling_Field_Heal_BoneRig.png` (Ref Talia `1.12 m` kneeling / `1.68 m` base) | `Pose_11_Kneeling_Field_Heal_BoneRig.png` |
| **Stance Height (m)** | `1.08 m` (FK crown `Z = 1.0001 m` pre-autoground, `~1.04 m` grounded) | `1.016 m` |
| **Ground / Surface Floor Z (m)** | `0.000 m` | `0.000 m` |
| **`auto_ground`** | `true` (lifts right knee-pad shell flush onto `Z = 0.000 m`) | `true` |
| **Context Prop** | `Prop_MedCase` (`type: "med_kit"`) | `Prop_MedCase` (`type: "med_kit"`) |
| **Prop Center World XYZ (m)** | `(-0.0800, -0.4800, +0.0800)` | `(-0.0688, -0.4128, +0.0752)` |
| **Prop Dimensions `(W, D, H)` (m)** | `(0.380, 0.280, 0.160)` → AABB `X∈[-0.270,+0.110]`, `Y∈[-0.620,-0.340]`, `Z∈[0.000,+0.160]` | `(0.380, 0.280, 0.160)` |
| **Weapon** | `None` | `None` |
| **Studio Camera** | `loc=(0.85, -4.20, 0.78)`, `target=(0.00, -0.10, 0.58)`, `lens=50.0 mm` | Identical |

**Visual Blueprint Notes (`Pose_11_Kneeling_Field_Heal_BoneRig.png`):** Low combat-medic half-kneeling triage stance. Right knee drops onto the ground behind the trauma workspace with the right boot propped vertically on its dorsiflexed toe box (`+58°` pitch / `+56°` toe-roll); left leg splays widely outward (`X = +0.40 m`) so the torso leans sharply forward (`+54°` total pitch) and BOTH arms reach cleanly down *inside* the open stance over `Prop_MedCase` without touching the thighs.

### 6.2 Full Bone Transform Table (Marcus `1.850 m` Canonical)

| Bone / Controller | World Location XYZ (m) | Rotation Euler XYZ (deg) | Pole Vector XYZ (m) | Foot/Toe Roll / Hand Basis & 15-Bone Finger Preset |
|---|---|---|---|---|
| **`Hips`** | `(0.0000, -0.0400, +0.4750)` | `(+24.00, 0.00, -6.00)` | — | Low kneeling pelvis pitched forward toward med-kit |
| **`Spine`** (30% bend) | `(-0.0041, -0.0792, +0.5636)` | `(+9.00, 0.00, -1.20)` (delta) | — | Cumulative `spine_bend_deg = (+30.0, 0.0, -4.0)` |
| **`Spine1`** (35% bend) | `(-0.0111, -0.1496, +0.6727)` | `(+10.50, 0.00, -1.40)` (delta) | — | Deep medic hunch over trauma case |
| **`Spine2`** (35% bend) | `(-0.0210, -0.2453, +0.7744)` | `(+10.50, 0.00, -1.40)` (delta) | — | Shoulders positioned cleanly above med-kit workspace |
| **`Neck` / `Head`** | `(-0.0363, -0.3818, +0.8746)` / `(-0.0452, -0.4605, +0.9324)` | `(+71.81, 0.00, -16.24)` (solved `head_look_at`) | — | `head_look_at = (-0.08, -0.58, +0.18)` (eyes focused straight onto med-kit) |
| **`LeftShoulder` / `RightShoulder`** | `(+0.0144, -0.3390, +0.8473)` / `(-0.0743, -0.3248, +0.8531)` | `(0.00, 0.00, 0.00)` / `(0.00, 0.00, 0.00)` | — | `ShL = (+0.1474, -0.3603, +0.8387)`, `ShR = (-0.2073, -0.3035, +0.8618)` |
| **`LeftForeArm` (Elbow_L)** | `(+0.1949, -0.2682, +0.5710)` | Solved 2-bone IK (`98.2°` bend) | `CTRL_Pole_Elbow_L: (+0.2800, -0.1400, +0.7600)` | Arm reach `0.435 m` (`80.6%` of `0.540 m` max); strictly medial to splayed `KneL` (`X = +0.425 m`) |
| **`RightForeArm` (Elbow_R)** | `(-0.2982, -0.2590, +0.5932)` | Solved 2-bone IK (`103.8°` bend) | `CTRL_Pole_Elbow_R: (-0.4400, -0.0600, +0.7200)` | Arm reach `0.452 m` (`83.7%` of `0.540 m` max) |
| **`CTRL_IK_Hand_L`** (`LeftHand`) | `(+0.0600, -0.4800, +0.4300)` | `(-139.99, +35.68, +11.07)` (from basis) | `(+0.2800, -0.1400, +0.7600)` | `palm_dir=(-0.22, -0.82, -0.52)`, `palm_in=(-0.60, 0.15, -0.78)`; Grip: `cup` → **`forend_cup`** (stabilizing med-kit) |
| **`CTRL_IK_Hand_R`** (`RightHand`) | `(-0.1600, -0.4600, +0.4400)` | `(-139.99, -35.68, -11.07)` (from basis) | `(-0.4400, -0.0600, +0.7200)` | `palm_dir=(0.22, -0.82, -0.52)`, `palm_in=(0.60, 0.15, -0.78)`; Grip: `pinch` → **`pinch_shell_injector`** (auto-injector / gauze) |
| **`LeftLeg` (Knee_L)** | **`(+0.4253, -0.3019, +0.5306)`** | Solved 2-bone IK (`73.7°` flex) | **`CTRL_Pole_Knee_L: (+0.8200, -0.6200, +0.5600)`** | **WIDE-SPLAYED LEFT KNEE!** Leg reach `0.502 m` (`61.6%` max); `HipL = (+0.0959, -0.0362, +0.4439)` |
| **`RightLeg` (Knee_R)** | `(-0.2163, -0.0995, +0.0383)` | Solved 2-bone IK (`58.6°` kneel) | `CTRL_Pole_Knee_R: (-0.2200, -0.6800, +0.1200)` | Knee pad grounded cleanly behind `Prop_MedCase` (`Y = -0.10 m` vs case back `Y = -0.34 m`; `auto_ground` aligns pad bottom to `Z = 0.000 m`) |
| **`CTRL_IK_Foot_L`** / **`CTRL_Toe_Roll_L`** | **`(+0.4000, -0.2800, +0.1270)`** | Foot: `(0.00, 0.00, +32.00)` / Toe X: `0.0°` | `(+0.8200, -0.6200, +0.5600)` | Flat combat boot planted wide outward at **`X = +0.400 m`**, yawed `+32°` |
| **`CTRL_IK_Foot_R`** / **`CTRL_Toe_Roll_R`** | `(-0.1600, +0.2800, +0.1680)` | Foot: `(+58.00, 0.00, -6.00)` / **Toe X: `+56.0°`** | `(-0.2200, -0.6800, +0.1200)` | Rear kneeling boot vertical on ball; `+56.0°` local `+X` `CTRL_Toe_Roll_R` keeps toes dead-flat on `Z = 0.000 m` |

### 6.3 Explicit Anti-Collision & Grounding Rules (Pose 11)

1. **Wide-Splayed Left Knee (`X = +0.400 m`) — `> 14 cm` Arm-Through-Thigh Clearance:**
   - NEVER place `CTRL_IK_Foot_L` narrow (`X <= +0.22 m`) or aim `CTRL_Pole_Knee_L` straight forward — doing so drops `LeftUpLeg` straight through `LeftForeArm` (`0.6 cm` collision!).
   - Planting `CTRL_IK_Foot_L` at **`X = +0.400 m`** (`+0.368 m` Elena) with `foot_rot_deg = (0, 0, +32°)` and driving `CTRL_Pole_Knee_L` wide outward to **`(+0.820, -0.620, +0.560)`** swings `LeftLeg` knee out to **`X = +0.4253 m`**, opening a verified **`14.3 cm`** 3D capsule clearance (`L_UpperArm <-> L_Thigh` > `14.0 cm` target and >> `8.8 cm` `audit_pose_3d` gate) so BOTH arms work freely inside the legs over the med-kit!
2. **Rear Kneeling Boot Toe-Roll Lock (`+56.0°`):** `CTRL_IK_Foot_R` pitched `+58.0°` MUST pair with **`CTRL_Toe_Roll_R` local `+X = +56.0°`** so the rear boot toe box bends cleanly flat onto `Z = 0.000 m` instead of plunging `-6 cm` underground.
3. **Med-Kit OBB Clearance:** `Prop_MedCase` (`X∈[-0.27,+0.11]`, `Y∈[-0.62,-0.34]`, `Z∈[0.00,+0.16]`) sits cleanly in front of `Knee_R` (`Y = -0.100 m`, `24 cm` gap) and medial to `Foot_L` (`X = +0.400 m`, `29 cm` gap), with `LeftHand`/`RightHand` poised at `Z = 0.43–0.44 m` directly above the kit (`0` OBB penetration).

### 6.4 Machine-Readable JSON Block (Pose 11)

```json
{
  "id": "11",
  "slug": "Pose_11_Kneeling_Field_Heal",
  "title": "ACTION POSE 11 — KNEELING FIELD HEAL",
  "reference_image": "Pose_11_Kneeling_Field_Heal_BoneRig.png",
  "stance_height_m": 1.08,
  "floor_z": 0.0,
  "auto_ground": true,
  "hips_pos": [0.0, -0.04, 0.475],
  "hips_rot_deg": [24.0, 0.0, -6.0],
  "spine_bend_deg": [30.0, 0.0, -4.0],
  "clavicle_l_deg": [0.0, 0.0, 0.0],
  "clavicle_r_deg": [0.0, 0.0, 0.0],
  "head_look_at": [-0.08, -0.58, 0.18],
  "head_rot_deg": null,
  "prop": {
    "type": "med_kit",
    "object_name": "Prop_MedCase",
    "pos": [-0.08, -0.48, 0.08],
    "size": [0.38, 0.28, 0.16]
  },
  "weapon": null,
  "left_foot": {
    "pos": [0.4, -0.28, 0.127],
    "pole": [0.82, -0.62, 0.56],
    "foot_rot_deg": [0.0, 0.0, 32.0],
    "toe_bend_deg": 0.0
  },
  "right_foot": {
    "pos": [-0.16, 0.28, 0.168],
    "pole": [-0.22, -0.68, 0.12],
    "foot_rot_deg": [58.0, 0.0, -6.0],
    "toe_bend_deg": 56.0
  },
  "left_hand": {
    "pos": [0.06, -0.48, 0.43],
    "pole": [0.28, -0.14, 0.76],
    "grip": "cup",
    "finger_preset_15bone": "forend_cup",
    "palm_dir": [-0.22, -0.82, -0.52],
    "palm_in": [-0.6, 0.15, -0.78],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_world_euler_xyz_deg": [-139.99, 35.68, 11.07]
  },
  "right_hand": {
    "pos": [-0.16, -0.46, 0.44],
    "pole": [-0.44, -0.06, 0.72],
    "grip": "pinch",
    "finger_preset_15bone": "pinch_shell_injector",
    "palm_dir": [0.22, -0.82, -0.52],
    "palm_in": [0.6, 0.15, -0.78],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_world_euler_xyz_deg": [-139.99, -35.68, -11.07]
  },
  "cam": {
    "loc": [0.85, -4.2, 0.78],
    "target": [0.0, -0.1, 0.58],
    "lens": 50.0
  },
  "elena_1_74m_spec": {
    "id": "11",
    "slug": "Pose_11_Kneeling_Field_Heal",
    "stance_height_m": 1.016,
    "floor_z": 0.0,
    "auto_ground": true,
    "auto_clamp_arms": true,
    "max_arm_reach": 0.436,
    "auto_clamp_legs": true,
    "max_leg_reach": 0.83,
    "hips_pos": [0.0, -0.0368, 0.4468],
    "hips_rot_deg": [24.0, 0.0, -6.0],
    "spine_bend_deg": [30.0, 0.0, -4.0],
    "head_look_at": [-0.08, -0.58, 0.18],
    "prop": {
      "type": "med_kit",
      "pos": [-0.0688, -0.4128, 0.0752],
      "size": [0.38, 0.28, 0.16]
    },
    "left_foot": {
      "pos": [0.368, -0.2576, 0.119],
      "pole": [0.7544, -0.5704, 0.5267],
      "foot_rot_deg": [0.0, 0.0, 32.0],
      "toe_bend_deg": 0.0
    },
    "right_foot": {
      "pos": [-0.1472, 0.2576, 0.158],
      "pole": [-0.2024, -0.6256, 0.1129],
      "foot_rot_deg": [58.0, 0.0, -6.0],
      "toe_bend_deg": 56.0
    },
    "left_hand": {
      "pos": [0.0413, -0.3898, 0.4133],
      "pole": [0.2243, -0.1173, 0.6765],
      "grip": "cup",
      "palm_dir": [-0.22, -0.82, -0.52],
      "palm_in": [-0.6, 0.15, -0.78],
      "hand_rot_deg": [0.0, 0.0, 0.0]
    },
    "right_hand": {
      "pos": [-0.1228, -0.3735, 0.4215],
      "pole": [-0.3603, -0.0493, 0.6425],
      "grip": "pinch",
      "palm_dir": [0.22, -0.82, -0.52],
      "palm_in": [0.6, 0.15, -0.78],
      "hand_rot_deg": [0.0, 0.0, 0.0]
    }
  },
  "anti_collision_gates": {
    "wide_splayed_left_foot_x_m": 0.4,
    "wide_splayed_left_knee_x_m": 0.4253,
    "min_arm_thigh_clearance_cm": 14.0,
    "verified_arm_leg_clearance_cm": 14.3,
    "rear_toe_roll_deg": 56.0,
    "med_kit_obb_zero_clip": true
  }
}
```

---

## 7. Pose 12 — Belly-Flat Prone Crawl

### 7.1 Pose Metadata & Context Prop

| Field | Value (Marcus `1.850 m` Canonical) | Value (Elena `1.740 m` Bespoke Override) |
|---|---|---|
| **Pose ID** | `12` | `12` |
| **Slug** | `Pose_12_Prone_Crawl` | `Pose_12_Prone_Crawl` |
| **Title** | `ACTION POSE 12 — BELLY-FLAT PRONE CRAWL` | `ACTION POSE 12 — BELLY-FLAT PRONE CRAWL` |
| **Reference Blueprint PNG** | `Pose_12_Prone_Crawl_BoneRig.png` (Ref Clara `0.48 m` Rapier Prone clearance) | `Pose_12_Prone_Crawl_BoneRig.png` |
| **Stance / Prone Height (m)** | `0.48 m` (FK crown `Z = 0.3865 m <= 0.45 m`; `<= 0.52 m` w/ helmet antenna) | `0.49 m` (strictly `<= 0.50 m` Rapier prone envelope) |
| **Ground / Surface Floor Z (m)** | `0.000 m` | `0.000 m` |
| **`auto_ground`** | `true` | **`false`** (`floor_z = 0.0`; hand-calibrated exact above-floor pose!) |
| **Context Prop** | `None` | `None` |
| **Weapon** | `None` | `None` |
| **Studio Camera** | `loc=(1.60, -3.60, 0.52)`, `target=(0.00, 0.25, 0.28)`, `lens=50.0 mm` | Identical |

**Visual Blueprint Notes (`Pose_12_Prone_Crawl_BoneRig.png`):** Military belly-flat low-crawl strictly inside the `0.48 m` Rapier prone collider ceiling. Pelvis rests flat near `Z = 0.145–0.155 m` pitched `84°–88°` horizontal; thoracic spine counter-arches slightly (`-4°` Marcus / `-16°` Elena) with neck/head tilted up to scan downrange; elbows drop low and wide (`Z ≈ 0.08 m`); BOTH gloved palms press completely flat ON TOP of `Z = 0.000 m`; BOTH knees and combat boots splay laterally outward (`±90°` yaw, `∓76°..78°` roll) resting on their medial edges strictly ON TOP of `Z = 0.000 m`.

### 7.2 Full Bone Transform Table (Marcus `1.850 m` Canonical)

| Bone / Controller | World Location XYZ (m) | Rotation Euler XYZ (deg) | Pole Vector XYZ (m) | Foot/Toe Roll / Hand Basis & 15-Bone Finger Preset |
|---|---|---|---|---|
| **`Hips`** | `(0.0000, +0.1000, +0.1450)` | `(+88.00, 0.00, -4.00)` | — | Belly-flat horizontal prone pelvis |
| **`Spine`** (30% bend) | `(-0.0068, +0.0033, +0.1484)` | `(-1.20, 0.00, +1.20)` (delta) | — | Cumulative `spine_bend_deg = (-4.0, 0.0, +4.0)` (slight chest lift off floor) |
| **`Spine1`** (35% bend) | `(-0.0131, -0.1263, +0.1556)` | `(-1.40, 0.00, +1.40)` (delta) | — | Low horizontal ribcage clearance |
| **`Spine2`** (35% bend) | `(-0.0165, -0.2659, +0.1669)` | `(-1.40, 0.00, +1.40)` (delta) | — | Upper chest cleanly above `Z = 0.000 m` |
| **`Neck`** (35% explicit) | `(-0.0166, -0.4349, +0.1846)` | `(-15.40, 0.00, +1.40)` (delta) | — | Explicit `head_rot_deg = (-44.0, 0.0, +4.0)` |
| **`Head`** (65% explicit) | `(-0.0144, -0.5261, +0.2204)` | `(-28.60, 0.00, +2.60)` (delta) | — | Eyes scanning level forward; `Crown = (-0.0032, -0.6652, +0.3865)` |
| **`LeftShoulder` / `RightShoulder`** | `(+0.0284, -0.3792, +0.1890)` / `(-0.0616, -0.3792, +0.1887)` | `(0.00, 0.00, 0.00)` / `(0.00, 0.00, 0.00)` | — | `ShL = (+0.1634, -0.3792, +0.1894)`, `ShR = (-0.1966, -0.3792, +0.1882)` |
| **`LeftForeArm` (Elbow_L)** | `(+0.3706, -0.5480, +0.0849)` | Solved 2-bone IK (`67.2°` army crawl) | `CTRL_Pole_Elbow_L: (+0.8600, -0.3400, +0.1000)` | Arm reach `0.318 m` (`58.9%` max); elbow `Z = 0.085 m ∈ [0.04, 0.12] m` |
| **`RightForeArm` (Elbow_R)** | `(-0.3774, -0.5732, +0.0784)` | Solved 2-bone IK (`71.0°` army crawl) | `CTRL_Pole_Elbow_R: (-0.8600, -0.3800, +0.0900)` | Arm reach `0.334 m` (`61.9%` max); elbow `Z = 0.078 m ∈ [0.04, 0.12] m` |
| **`CTRL_IK_Hand_L`** (`LeftHand`) | `(+0.1100, -0.6700, +0.0720)` | `(+180.00, 0.00, -6.91)` (from basis) | `(+0.8600, -0.3400, +0.1000)` | `palm_dir=(-0.12, -0.99, 0.00)`, **`palm_in=(0.00, 0.00, -1.00)`**; Grip: `flat_push` → **`open_flat`** |
| **`CTRL_IK_Hand_R`** (`RightHand`) | `(-0.1100, -0.6800, +0.0720)` | `(+180.00, 0.00, +6.91)` (from basis) | `(-0.8600, -0.3800, +0.0900)` | `palm_dir=(0.12, -0.99, 0.00)`, **`palm_in=(0.00, 0.00, -1.00)`**; Grip: `flat_push` → **`open_flat`** |
| **`LeftLeg` (Knee_L)** | `(+0.4077, +0.4251, +0.1054)` | Solved 2-bone IK (`99.6°` crawl drive) | `CTRL_Pole_Knee_L: (+0.7400, +0.4400, +0.0800)` | Leg reach `0.639 m` (`78.4%` max); `HipL = (+0.0971, +0.1273, +0.1438)` |
| **`RightLeg` (Knee_R)** | `(-0.4919, +0.2999, +0.1035)` | Solved 2-bone IK (`69.6°` crawl drive) | `CTRL_Pole_Knee_R: (-0.8200, +0.2800, +0.0800)` | Leg reach `0.478 m` (`58.7%` max); `HipR = (-0.0924, +0.1405, +0.1438)` |
| **`CTRL_IK_Foot_L`** / **`CTRL_Toe_Roll_L`** | `(+0.1800, +0.7600, +0.1050)` | **Foot: `(+12.00, -76.00, +90.00)`** / Toe X: `0.0°` | `(+0.7400, +0.4400, +0.0800)` | Splayed laterally `+90°` yaw, `-76°` roll; medial boot edge strictly ABOVE `Z = 0.000 m` |
| **`CTRL_IK_Foot_R`** / **`CTRL_Toe_Roll_R`** | `(-0.2200, +0.6000, +0.1050)` | **Foot: `(+12.00, +76.00, -90.00)`** / Toe X: `0.0°` | `(-0.8200, +0.2800, +0.0800)` | Splayed laterally `-90°` yaw, `+76°` roll; medial boot edge strictly ABOVE `Z = 0.000 m` |

### 7.3 Verified Elena (`1.740 m`) Bespoke Prone Crawl Override

From `elena_all_27_poses.py` (lines 154–195), audited cleanly at `0` issues via `rig_ctrl_v2.audit_pose_3d`:
- **Stance Height / Grounding:** `stance_height_m = 0.49`, **`auto_ground = False`**, `floor_z = 0.0`.
- **Torso / Head:** `hips_pos = (0.000, +0.160, +0.155)`, `hips_rot_deg = (+84.0, 0.0, 0.0)`, `spine_bend_deg = (-16.0, 0.0, 0.0)`, `head_rot_deg = None`, `head_look_at = (0.0, -3.50, +0.36)`.
- **Flat Palms Strictly Above `Z = 0.000 m` (`hand_z_min >= +0.005 m`):**
  - `CTRL_IK_Hand_L`: `pos = (+0.160, -0.500, +0.082)`, `pole = (+0.480, -0.180, +0.140)`, `grip = "flat_push"` (`open_flat`), `palm_dir = (-0.10, -0.995, 0.0)`, `palm_in = (0.0, 0.0, -1.0)` (world Euler `(180.00°, 0.00°, -5.74°)`).
  - `CTRL_IK_Hand_R`: `pos = (-0.180, -0.340, +0.082)`, `pole = (-0.480, -0.060, +0.160)`, `grip = "flat_push"` (`open_flat`), `palm_dir = (+0.10, -0.995, 0.0)`, `palm_in = (0.0, 0.0, -1.0)` (world Euler `(180.00°, 0.00°, +5.74°)`).
- **Splayed Flat Combat Boots Strictly Above `Z = 0.000 m` (`boot_z_min >= 0.000 m`):**
  - `CTRL_IK_Foot_L`: `pos = (+0.180, +0.840, +0.072)`, `pole = (+0.580, +0.480, +0.070)`, `foot_rot_deg = (+10.0, -78.0, +90.0)`, `toe_bend_deg = 0.0`.
  - `CTRL_IK_Foot_R`: `pos = (-0.160, +0.920, +0.072)`, `pole = (-0.560, +0.540, +0.070)`, `foot_rot_deg = (+10.0, +78.0, -90.0)`, `toe_bend_deg = 0.0`.

### 7.4 Explicit Anti-Collision & Grounding Rules (Pose 12)

1. **Flat Palms Strictly ABOVE `Z = 0.000 m`:** BOTH `CTRL_IK_Hand_L/R` MUST lock **`palm_in = (0.0, 0.0, -1.0)`** with `grip = "flat_push"` (`open_flat`) and wrist height `Z = 0.072 m` (Marcus) / `0.082 m` (Elena), guaranteeing `hand_z_min >= +0.005 m` (zero hands/fingers submerged below the floor!).
2. **Splayed Combat Boots Strictly ABOVE `Z = 0.000 m`:** NEVER leave prone feet vertical (`foot_rot_deg = (0,0,0)`), which plunges the toes `-8 cm` underground! Roll/yaw boots laterally outward (`(+12, -76, +90)` L / `(+12, +76, -90)` R on Marcus; `(+10, -78, +90)` L / `(+10, +78, -90)` R on Elena) at ankle `Z = 0.105 m` (Marcus) / `0.072 m` (Elena) so calculated toe tip Z stays `>= +0.010 m` and `boot_z_min >= 0.000 m` (zero sub-floor penetration and zero phantom `auto_ground` floating lift!).
3. **Centerline Dual Quaternion (DQ) Crotch Weight Rule (MANDATORY FOR ALL CHARACTERS):**
   - Because all characters use **Dual Quaternion Skinning** (`ArmatureModifier.use_deform_preserve_volume = True`) to preserve joint volume, any mesh vertex near the pelvic midline (**`|X| < 0.055 m`**) that carries simultaneous opposing weights on **`LeftUpLeg > 0.08` AND `RightUpLeg > 0.08`** hits a DQ rotational cancellation singularity when the thighs splay horizontally outward in Pose 12 Prone Crawl (or deep squats), spiking the crotch mesh **`-18 cm` underground** (`Z < -0.15 m`) and ruining `auto_ground`!
   - **Fix Rule:** For every rigged character mesh, reassign ALL midline crotch vertices satisfying `abs(v.co.x) < 0.055` AND `w(LeftUpLeg) > 0.08` AND `w(RightUpLeg) > 0.08` to **`Hips = 1.000`** (`LeftUpLeg = 0.000`, `RightUpLeg = 0.000`), and NEVER smooth leg weights across the `X = 0` midline below the crotch.
4. **Rapier Prone Ceiling (`<= 0.52 m`) & Studio Backdrop Clearance (`Y <= +0.88 m`):** Marcus crown stays `Z = 0.3865 m <= 0.45 m`, elbows stay in `[0.04, 0.12] m`, knees in `[0.05, 0.14] m`, and `ArmLegMin = 51.3 cm`. (Note: Elena's extended prone `RightFoot Y = +0.920 m` stays `3 cm` clear of the `Y = +0.950 m` backdrop.)

### 7.5 Machine-Readable JSON Block (Pose 12)

```json
{
  "id": "12",
  "slug": "Pose_12_Prone_Crawl",
  "title": "ACTION POSE 12 — BELLY-FLAT PRONE CRAWL",
  "reference_image": "Pose_12_Prone_Crawl_BoneRig.png",
  "stance_height_m": 0.48,
  "floor_z": 0.0,
  "auto_ground": true,
  "hips_pos": [0.0, 0.1, 0.145],
  "hips_rot_deg": [88.0, 0.0, -4.0],
  "spine_bend_deg": [-4.0, 0.0, 4.0],
  "clavicle_l_deg": [0.0, 0.0, 0.0],
  "clavicle_r_deg": [0.0, 0.0, 0.0],
  "head_look_at": null,
  "head_rot_deg": [-44.0, 0.0, 4.0],
  "prop": null,
  "weapon": null,
  "left_foot": {
    "pos": [0.18, 0.76, 0.105],
    "pole": [0.74, 0.44, 0.08],
    "foot_rot_deg": [12.0, -76.0, 90.0],
    "toe_bend_deg": 0.0
  },
  "right_foot": {
    "pos": [-0.22, 0.6, 0.105],
    "pole": [-0.82, 0.28, 0.08],
    "foot_rot_deg": [12.0, 76.0, -90.0],
    "toe_bend_deg": 0.0
  },
  "left_hand": {
    "pos": [0.11, -0.67, 0.072],
    "pole": [0.86, -0.34, 0.1],
    "grip": "flat_push",
    "finger_preset_15bone": "open_flat",
    "palm_dir": [-0.12, -0.99, 0.0],
    "palm_in": [0.0, 0.0, -1.0],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_world_euler_xyz_deg": [180.0, 0.0, -6.91]
  },
  "right_hand": {
    "pos": [-0.11, -0.68, 0.072],
    "pole": [-0.86, -0.38, 0.09],
    "grip": "flat_push",
    "finger_preset_15bone": "open_flat",
    "palm_dir": [0.12, -0.99, 0.0],
    "palm_in": [0.0, 0.0, -1.0],
    "hand_rot_deg": [0.0, 0.0, 0.0],
    "solved_world_euler_xyz_deg": [180.0, 0.0, 6.91]
  },
  "cam": {
    "loc": [1.6, -3.6, 0.52],
    "target": [0.0, 0.25, 0.28],
    "lens": 50.0
  },
  "elena_1_74m_spec": {
    "id": "12",
    "slug": "Pose_12_Prone_Crawl",
    "stance_height_m": 0.49,
    "floor_z": 0.0,
    "auto_ground": false,
    "auto_clamp_arms": true,
    "max_arm_reach": 0.436,
    "auto_clamp_legs": true,
    "max_leg_reach": 0.83,
    "hips_pos": [0.0, 0.16, 0.155],
    "hips_rot_deg": [84.0, 0.0, 0.0],
    "spine_bend_deg": [-16.0, 0.0, 0.0],
    "head_rot_deg": null,
    "head_look_at": [0.0, -3.5, 0.36],
    "prop": null,
    "left_foot": {
      "pos": [0.18, 0.84, 0.072],
      "pole": [0.58, 0.48, 0.07],
      "foot_rot_deg": [10.0, -78.0, 90.0],
      "toe_bend_deg": 0.0
    },
    "right_foot": {
      "pos": [-0.16, 0.92, 0.072],
      "pole": [-0.56, 0.54, 0.07],
      "foot_rot_deg": [10.0, 78.0, -90.0],
      "toe_bend_deg": 0.0
    },
    "left_hand": {
      "pos": [0.16, -0.5, 0.082],
      "pole": [0.48, -0.18, 0.14],
      "grip": "flat_push",
      "palm_dir": [-0.1, -0.995, 0.0],
      "palm_in": [0.0, 0.0, -1.0],
      "hand_rot_deg": [0.0, 0.0, 0.0],
      "solved_world_euler_xyz_deg": [180.0, 0.0, -5.74]
    },
    "right_hand": {
      "pos": [-0.18, -0.34, 0.082],
      "pole": [-0.48, -0.06, 0.16],
      "grip": "flat_push",
      "palm_dir": [0.1, -0.995, 0.0],
      "palm_in": [0.0, 0.0, -1.0],
      "hand_rot_deg": [0.0, 0.0, 0.0],
      "solved_world_euler_xyz_deg": [180.0, 0.0, 5.74]
    }
  },
  "anti_collision_gates": {
    "palms_flat_above_floor_z_min_m": 0.0,
    "boots_splayed_above_floor_z_min_m": 0.0,
    "max_crown_z_m": 0.45,
    "dq_centerline_crotch_rule": {
      "abs_x_lt_m": 0.055,
      "dual_thigh_weight_gt": 0.08,
      "reassign_bone": "Hips",
      "reassign_weight": 1.0
    },
    "verified_arm_leg_clearance_cm": 51.3
  }
}
```

---

## 8. Quick-Load Blender Python Snippet

Any Blender pose script can parse and apply any of the 6 JSON blocks above directly:

```python
import json, re
from pathlib import Path

doc = Path("/home/antigravity/daniyung07/false-positive/docs/pose_bone_specs/02_Core_Action_Poses_07_12.md").read_text()
POSE_SPECS_07_12 = [json.loads(m) for m in re.findall(r"```json\n(.*?)\n```", doc, flags=re.S)]

# Marcus 1.850m: apply_pose(POSE_SPECS_07_12[idx])
# Elena  1.740m: apply_pose(POSE_SPECS_07_12[idx]["elena_1_74m_spec"])
```
