# FALSE POSITIVE — Master Rig Standards: Foot/Hand Control Bones, 15-Bone Finger Articulation & 6-Hero Proportion Spec

**Document ID:** `00_Master_Rig_Standards_Foot_Hand_6Heroes`  
**Scope:** Canonical Blender 5.3.1 / Three.js r186+ humanoid rig architecture for all 6 playable **Fireteam Zero** operators (`Marcus 1.85m`, `Elena 1.74m`, `Leo 1.82m`, `Talia 1.68m`, `Jax 1.95m`, `Clara 1.70m`).  
**Verified Against:**
- Live Character Rig Height Sheets: `01_Marcus_Zero_1.85m_RigPose.png` through `06_Clara_Catalyst_1.70m_RigPose.png`
- Verified Rigging & IK Engines: `attach_foot_armature.py`, `attach_hand_finger_armature.py`, `rig_ctrl_v2.py`, `marcus_ik_engine.py`, `elena_ik_engine.py`, `leo_ik_engine.py`, `build_and_render_15_rigs.py`

> **Golden Mapping Law:** Never invent or brute-force bone coordinates. Always read the Nano Banana orthographic blueprint / rig sheet first and map exact metric joint positions, world-space palm bases `(palm_dir, palm_in)`, and foot/toe hinges directly onto the 14 `CTRL_*` bones on pass 1.

---

## 1. World Coordinate System & Rotation Sign Conventions

Every character armature, weapon mesh, and pose JSON specification in **FALSE POSITIVE** uses a single unified right-handed metric Blender world frame (`1 BU = 1.000 m`), with all characters resting at `(0, 0, 0)` facing **toward `-Y`** (toward the studio front camera):

| Axis | Direction in World Space | Anatomical / Studio Meaning |
| :--- | :--- | :--- |
| **`-Y`** | Forward | Character gaze/chest forward (toward studio front camera) |
| **`+Y`** | Backward | Behind character (toward metric height backdrop wall at `Y = +0.98 m`) |
| **`+X`** | Character's **LEFT** | Viewer's **RIGHT** (Blue limb bones on orthographic rig sheets) |
| **`-X`** | Character's **RIGHT** | Viewer's **LEFT** (Orange limb bones on orthographic rig sheets) |
| **`+Z`** | Up | Ground plane = `Z = 0.000 m`; Helmet/Hair Crown = `Z = H` (`1.680 m – 1.950 m`) |

### 1.1 Blender `Euler('XYZ')` World Rotation Signs

All world-space Euler angles `(rx, ry, rz)` in pose specs evaluate strictly in intrinsic/extrinsic Blender `'XYZ'` matrix order:

$$R = R_z(\text{yaw}_z) \cdot R_y(\text{roll}_y) \cdot R_x(\text{pitch}_x)$$

- **Torso / Hips / Spine / Head (rest facing `-Y`):**
  - `+pitch (X)` leans forward toward `-Y` (bow/sprint lean); `-pitch (X)` leans backward toward `+Y`.
  - `+roll (Y)` tilts head/torso toward character's right (`-X`); `-roll (Y)` tilts toward character's left (`+X`, e.g., cheek weld `-8°` onto rifle stock).
  - `+yaw (Z)` rotates rest forward `(0, -1, 0)` to `(+\sin\theta, -\cos\theta, 0)` — turning chest toward **Viewer's RIGHT (`+X`)**:
    - `+90°` = facing pure `+X` (viewer's right)
    - `-90°` = facing pure `-X` (viewer's left)
    - **Sign-Flip Guard:** Always verify `dot(chest_forward, target_dir) > 0.35` before solving arm IK so arms never wrap behind the back.
- **Canonical Weapon Local Frame (`build_weapons.py`):**
  - `Origin (0, 0, 0)` = Primary grip center (`RightHand` palm for firearms/crowbar; `LeftHand` palm for Compound Bow; `LeftForeArm` brace for Riot Shield).
  - `+Y_local` = Muzzle / arrow flight / strike hook forward.
  - `+Z_local` = Top Picatinny rail / optic / upper bow limb up.
  - `+X_local` = Right receiver side / brass ejection port.
  - **Weapon Euler Signs:**
    - `pitch_x < 0` (e.g., `-29°`, `-24°`) pitches the barrel **DOWNWARD** (`z < 0`, muzzle-safe carry/reload).
    - `yaw_z ∈ [-118°, -102°]` aims `+Y_local` cleanly toward **Viewer's RIGHT-FORWARD (`+X, -Y`)** for crisp 3/4-to-profile weapon silhouettes with zero foreshortening.
    - `yaw_z ∈ [+104°, +118°]` aims `+Y_local` cleanly toward **Viewer's LEFT-FORWARD (`-X, -Y`)** (e.g., Clara two-hand suppressed Glock 17 ADS at `rz = +108°`).

### 1.2 Suffix-Safe Mixamo Bone Lookup (Blender + Three.js Invariant)

Because `GLTFLoader` strips `mixamorig:` colons (`mixamorigRightHand`) while Blender Mixamo exports retain them (`mixamorig:RightHand`) or drop prefixes (`RightHand`), **every script and runtime loader MUST match bones by suffix**:

```python
def find_bone_name(arm, suffix: str) -> str | None:
    for b in arm.data.bones:
        if b.name == suffix or b.name.endswith(f":{suffix}") or b.name.endswith(suffix):
            return b.name
    return None
```

*(Three.js runtime equivalent: `bone.name.endsWith('RightHand')`.)*

---

## 2. Exact Mixamo Bone Local Axis Signs & Anatomical Pre-Bend Seeds

These local axes are mathematically verified and identical across all 54-bone Mixamo rigs (`Marcus`, `Elena`, `Leo`, `Talia`, `Jax`, `Clara`). **Never re-discover them by trial and error.**

### 2.1 Foot, Ankle & Ball-of-Foot Toe-Roll Axes

| Bone | Local `+X` (Rest) | Local `+Y` (Rest) | Local `+Z` (Rest) | Verified Pose Rule |
| :--- | :--- | :--- | :--- | :--- |
| `LeftFoot` / `RightFoot` (`CTRL_IK_Foot_{L\|R}`) | World `(-1, 0, 0)` | Forward-down toward `ToeBase` | Up-forward | World Euler `(pitch, roll, yaw)` applied as `Euler(p,r,y,'XYZ') @ rest_w3`: **`+pitch`** tips toe DOWN / lifts heel (plantarflexion); **`-pitch`** lifts toe UP (heel plant); **`+yaw`** turns toe toward `+X`. |
| `LeftToeBase` / `RightToeBase` (`CTRL_Toe_Roll_{L\|R}`) | World `(-1, 0, 0)` (transverse ball hinge) | World `(0, -1, 0)` (forward along toes) | World `(0, 0, +1)` (straight up) | Rotate `CTRL_Toe_Roll_{L\|R}` strictly around **LOCAL `+X`** (`+deg`): right-hand rotation around `+X` lifts `+Y` toward `+Z` (**true anatomical toe-up dorsiflexion**). Because `CTRL_Toe_Roll` is a child of `CTRL_IK_Foot`, the toe box stays dead-flat parallel to `Z = 0.000 m` at **any foot yaw angle** with zero sideways twist! |

### 2.2 Hand & Wrist World Orthonormal Basis (`LeftHand`, `RightHand`, `CTRL_IK_Hand_{L|R}`)

On **BOTH** `LeftHand` and `RightHand`:
- **`+Y_bone`** = Finger tip direction (`palm_dir`, pointing from wrist joint out through middle fingertip).
- **`+Z_bone`** = Palm normal / inward finger-curl direction (`palm_in`, pointing straight OUT of the palm).
- **`+X_bone = Y × Z`** = Completes the right-handed basis (`-X_bone` points toward thumb on `LeftHand`; `+X_bone` points toward thumb on `RightHand`).

```python
# Exact orthonormal basis builder (rig_ctrl_v2.compute_hand_basis / attach_hand_finger_armature._basis_from_palm)
y_ax = Vector(palm_dir).normalized()
z_ax = Vector(palm_in) - y_ax * Vector(palm_in).dot(y_ax)
z_ax.normalize()
x_ax = y_ax.cross(z_ax).normalized()
z_ax = x_ax.cross(y_ax).normalized()  # exact right-handed det = +1
R_world = Matrix(((x_ax.x, y_ax.x, z_ax.x),
                  (x_ax.y, y_ax.y, z_ax.y),
                  (x_ax.z, y_ax.z, z_ax.z)))
```

- **Critical Wrist-to-Palm Offset Law:** Mixamo `LeftHand.head` / `RightHand.head` sits at the **wrist joint**, which is **`8.4 cm – 10.6 cm` behind the curled palm grip center** along `+Y_bone` (scaled by character height). Every weapon grip MUST target a `*_wrist` socket offset behind the grip geometry so curled palms and fingers wrap **0.0 cm dead-center** around pistol grips, foregrips, bow risers, magazines, shells, and crowbar shafts.

### 2.3 Exact 15-Bone Finger & Inward Thumb Opposition Axis Signs

Let `sign = +1.0` for **Left** hand (`LeftHand*`) and `sign = -1.0` for **Right** hand (`RightHand*`). All 15 phalanges (`Thumb1–3`, `Index1–3`, `Middle1–3`, `Ring1–3`, `Pinky1–3`) use local `Euler('XYZ') -> Quaternion`:

| Finger Group | Local X (Curl) | Local Y (Axial Twist) | Local Z (Splay / Opposition) | Exact Formula (`attach_hand_finger_armature.pose_fingers`) |
| :--- | :--- | :--- | :--- | :--- |
| **`Index1–3`, `Middle1–3`, `Ring1–3`, `Pinky1–3`** | **`+deg` = curl inward toward palm (`+Z`)**; `-deg` = extend back | `0.0°` | Proximal (`seg 1`) only: `spread * spread_map[fname] * sign` | `spread_map = {Index: +1.00, Middle: +0.25, Ring: -0.45, Pinky: -1.15}`<br>`seg 1: Euler((c1, 0, splay))`; `seg 2: Euler((c2, 0, 0))`; `seg 3: Euler((c3, 0, 0))` |
| **`Thumb1`** (Metacarpal) | **`+t_cx` = curl palmward** | **`+14.0° * sign`** (pronates thumb pad facing fingers) | **`-t_oz * sign`** (**`-Z` on Left / `+Z` on Right** = opposes thumb **INWARD** across palm!) | `Euler((+t_cx, +14.0 * sign, -t_oz * sign))` |
| **`Thumb2`** (Proximal) | **`+t_p` = flex inward** | `0.0°` | **`-0.35 * t_p * sign`** | `Euler((+t_p, 0.0, -0.35 * t_p * sign))` |
| **`Thumb3`** (Distal) | **`+t_d` = tip pinch** | `0.0°` | **`-0.25 * t_d * sign`** | `Euler((+t_d, 0.0, -0.25 * t_d * sign))` |

> **Anti-Regression Warning:** Reversing the Z sign on `Thumb1–3` (`+t_oz * sign`) pushes thumbs **outward** away from the palm (classic splayed-spatula defect). Always enforce **`-Z` Left / `+Z` Right** (`-t_oz * sign`).

### 2.4 Mandatory Anatomical Pre-Bend Seed & Chain Distribution Weights

Mixamo T-pose `LeftArm`/`LeftForeArm` and `RightArm`/`RightForeArm` are `100.000%` colinear (`0.000°` elbow bend). Resetting rotations to identity before Blender 2-bone IK locks arms ramrod-straight (`180.0°`, `18–22 cm` wrist overshoot). **ALWAYS apply this exact pre-bend seed immediately after pose reset and BEFORE updating IK constraints:**

| Deform Bone | Pre-Bend Local Euler `('XYZ', deg)` | Effect |
| :--- | :--- | :--- |
| `LeftForeArm` | `(0.0, 0.0, +38.0)` | Bends left forearm forward (`-Y`), guarantees `perp_dot = +1.000`, `err_l_cm = 0.00` |
| `RightForeArm` | `(0.0, 0.0, -38.0)` | Bends right forearm forward (`-Y`), guarantees `perp_dot = +1.000`, `err_r_cm = 0.00` |
| `LeftLeg` | `(-22.0, 0.0, 0.0)` | Bends left shin backward (`+Y`) so knee hinges cleanly forward (`-Y`) |
| `RightLeg` | `(-22.0, 0.0, 0.0)` | Bends right shin backward (`+Y`) so knee hinges cleanly forward (`-Y`) |

- **Spine Rotation Split:** `spine_bend_deg` distributes sequentially across `Spine (30%)` → `Spine1 (35%)` → `Spine2 (35%)`.
- **Head Rotation Split:** `head_rot_deg` distributes sequentially across `Neck (35%)` → `Head (65%)`.

---

## 3. All 14 `CTRL_*` Non-Deforming Control Bones Specification

Installed inside every operator's Armature via `attach_foot_armature.py` (8 bones in collection `CTRL_Foot_Rig`) + `attach_hand_finger_armature.py` (6 bones in collection `CTRL_Hand_Rig`), and bound cycle-free via **`rig_ctrl_v2.attach_ctrl_constraints(arm)`**. All 14 bones have `use_deform = False` so they never pollute vertex weights or glTF skin matrices.

| # | Control Bone Name | Collection | Parent (`use_connect`) | Edit-Mode Head | Edit-Mode Tail & Roll | Driven Deform Bone / Prop | Constraint & Parameters |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `CTRL_IK_Foot_L` | `CTRL_Foot_Rig` | `None` (world root) | `LeftFoot.head` (ankle) | `LeftFoot.tail`, `roll = LeftFoot.roll` | `LeftLeg` (IK) & `LeftFoot` (Rot) | `IK` on `LeftLeg`: `chain_count=2`, `use_tail=True`, `iterations=140`, **`pole_angle=+90°`** (pole: `CTRL_Pole_Knee_L`)<br>`COPY_ROTATION` on `LeftFoot`: `WORLD→WORLD`, `REPLACE` |
| 2 | `CTRL_IK_Foot_R` | `CTRL_Foot_Rig` | `None` (world root) | `RightFoot.head` (ankle) | `RightFoot.tail`, `roll = RightFoot.roll` | `RightLeg` (IK) & `RightFoot` (Rot) | `IK` on `RightLeg`: `chain_count=2`, `use_tail=True`, `iterations=140`, **`pole_angle=+90°`** (pole: `CTRL_Pole_Knee_R`)<br>`COPY_ROTATION` on `RightFoot`: `WORLD→WORLD`, `REPLACE` |
| 3 | `CTRL_Heel_Pivot_L` | `CTRL_Foot_Rig` | `CTRL_IK_Foot_L` (`False`) | `(foot.x, foot.y, floor_z) - fwd_xy * 0.28 * foot_len` | `head + fwd_xy * 0.45 * foot_len`, `roll = 0°` | Heel ground contact pivot (`Z=0`) | Reference/pivot child for heel-strike roll verification |
| 4 | `CTRL_Heel_Pivot_R` | `CTRL_Foot_Rig` | `CTRL_IK_Foot_R` (`False`) | `(foot.x, foot.y, floor_z) - fwd_xy * 0.28 * foot_len` | `head + fwd_xy * 0.45 * foot_len`, `roll = 0°` | Heel ground contact pivot (`Z=0`) | Reference/pivot child for heel-strike roll verification |
| 5 | `CTRL_Toe_Roll_L` | `CTRL_Foot_Rig` | `CTRL_IK_Foot_L` (`False`) | `LeftToeBase.head` (ball of foot) | `LeftToeBase.tail`, `roll = LeftToeBase.roll` | `LeftToeBase` | `COPY_ROTATION` on `LeftToeBase`: `WORLD→WORLD`, `REPLACE` (driven by local `+X` `toe_bend_deg`) |
| 6 | `CTRL_Toe_Roll_R` | `CTRL_Foot_Rig` | `CTRL_IK_Foot_R` (`False`) | `RightToeBase.head` (ball of foot) | `RightToeBase.tail`, `roll = RightToeBase.roll` | `RightToeBase` | `COPY_ROTATION` on `RightToeBase`: `WORLD→WORLD`, `REPLACE` (driven by local `+X` `toe_bend_deg`) |
| 7 | `CTRL_Pole_Knee_L` | `CTRL_Foot_Rig` | `None` (world root) | `LeftLeg.head + fwd_xy * 3.5 * foot_len` | `head + (0, 0, 0.5 * foot_len)`, `roll = 0°` | `LeftLeg` IK pole | `pole_subtarget` for `IK_LeftLeg` (`pole_angle = +90°`) |
| 8 | `CTRL_Pole_Knee_R` | `CTRL_Foot_Rig` | `None` (world root) | `RightLeg.head + fwd_xy * 3.5 * foot_len` | `head + (0, 0, 0.5 * foot_len)`, `roll = 0°` | `RightLeg` IK pole | `pole_subtarget` for `IK_RightLeg` (`pole_angle = +90°`) |
| 9 | `CTRL_IK_Hand_L` | `CTRL_Hand_Rig` | `None` (world root) | `LeftHand.head` (wrist) | `LeftHand.tail`, `roll = LeftHand.roll` | `LeftForeArm` (IK) & `LeftHand` (Rot) | `IK` on `LeftForeArm`: `chain_count=2`, `use_tail=True`, `iterations=140`, **`pole_angle=0°`** (pole: `CTRL_Pole_Elbow_L`)<br>`COPY_ROTATION` on `LeftHand`: `WORLD→WORLD`, `REPLACE` |
| 10 | `CTRL_IK_Hand_R` | `CTRL_Hand_Rig` | `None` (world root) | `RightHand.head` (wrist) | `RightHand.tail`, `roll = RightHand.roll` | `RightForeArm` (IK) & `RightHand` (Rot) | `IK` on `RightForeArm`: `chain_count=2`, `use_tail=True`, `iterations=140`, **`pole_angle=180°`** (pole: `CTRL_Pole_Elbow_R`)<br>`COPY_ROTATION` on `RightHand`: `WORLD→WORLD`, `REPLACE` |
| 11 | `CTRL_Hand_Socket_L` | `CTRL_Hand_Rig` | `LeftHand` (`False`) | `0.5*(LeftHand.head + LeftHandMiddle1.head) + palm_in * 0.28 * hand_len` | `head + palm_fwd * 0.55 * hand_len`, `roll = LeftHand.roll` | Held left-hand props/weapons | `CHILD_OF` (`inverse_matrix = Identity(4)`) via `attach_object_to_hand_socket(arm, "Left", obj)` |
| 12 | `CTRL_Hand_Socket_R` | `CTRL_Hand_Rig` | `RightHand` (`False`) | `0.5*(RightHand.head + RightHandMiddle1.head) + palm_in * 0.28 * hand_len` | `head + palm_fwd * 0.55 * hand_len`, `roll = RightHand.roll` | Held right-hand props/weapons | `CHILD_OF` (`inverse_matrix = Identity(4)`) via `attach_object_to_hand_socket(arm, "Right", obj)` |
| 13 | `CTRL_Pole_Elbow_L` | `CTRL_Hand_Rig` | `None` (world root) | `LeftForeArm.head + (0, +1.4 * fore_len, 0)` | `head + (0, 0, 0.25 * fore_len)`, `roll = 0°` | `LeftForeArm` IK pole | `pole_subtarget` for `IK_LeftForeArm` (`pole_angle = 0°`) |
| 14 | `CTRL_Pole_Elbow_R` | `CTRL_Hand_Rig` | `None` (world root) | `RightForeArm.head + (0, +1.4 * fore_len, 0)` | `head + (0, 0, 0.25 * fore_len)`, `roll = 0°` | `RightForeArm` IK pole | `pole_subtarget` for `IK_RightForeArm` (`pole_angle = 180°`) |

> **Important Pole-Angle Authority Note:** Always run `rig_ctrl_v2.attach_ctrl_constraints(arm)` after running `attach_foot_armature.py` and `attach_hand_finger_armature.py`. In Mixamo rest pose, `LeftArm` local `+X = (0, +1, 0)` (elbow back) requires **`pole_angle = 0°`** while `RightArm` local `-X = (0, +1, 0)` requires **`pole_angle = 180°`** (`rig_ctrl_v2.py` lines 87–90, verified across Marcus, Elena, and Leo). Note that `attach_hand_finger_armature.py` line 284 leaves `180°/0°` swapped if run standalone without `rig_ctrl_v2.attach_ctrl_constraints(arm)`.

---

## 4. All 11 Verified 15-Bone Finger Curl Presets (`HAND_GRIP_PRESETS`)

Every preset in `attach_hand_finger_armature.py` drives all 15 individual phalanx bones per hand. Format: `(proximal°, middle°, distal°)` local `+X` curl for `Index/Middle/Ring/Pinky`, and `(t_cx°, t_oz°, t_p°, t_d°)` for `Thumb` (`Thumb1` receives `(-t_oz * sign)` inward Z opposition).

| # | Preset Name | `rig_ctrl_v2` Alias | Index `(1,2,3)` | Middle `(1,2,3)` | Ring `(1,2,3)` | Pinky `(1,2,3)` | Thumb `(cx, oz, p, d)` | Spread | Tactical Use Case |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :-: | :--- |
| 1 | `open_flat` | `open`, `flat_push` | `(-4, -2, -2)` | `(-4, -2, -2)` | `(-4, -2, -2)` | `(-4, -2, -2)` | `(4, 12, 0, 0)` | `6.0°` | Vault barrier brace (Pose 07), prone palm plant (Pose 12), wall/door push |
| 2 | `relaxed` | `relaxed` | `(16, 18, 12)` | `(22, 24, 16)` | `(28, 30, 20)` | `(34, 34, 24)` | `(16, 22, 10, 8)` | `2.0°` | Neutral idle, sprint free counterweight hand, off-hand balance |
| 3 | `fist` | `fist` | `(82, 88, 68)` | `(86, 92, 72)` | `(88, 94, 74)` | `(90, 96, 76)` | `(36, 46, 34, 42)` | `0.0°` | Closed melee punch, defensive guard, tight brace |
| 4 | `rifle_grip_trigger` | `grip` | `(28, 44, 22)` | `(66, 74, 50)` | `(72, 78, 54)` | `(76, 82, 58)` | `(24, 44, 22, 18)` | `1.0°` | Primary firing hand on M4A1, Benelli M4, MP5A3, Glock 17 (index poised on trigger) & vertical foregrip/STANAG mag |
| 5 | `forend_cup` | `cup` | `(42, 52, 34)` | `(48, 58, 38)` | `(52, 60, 40)` | `(54, 62, 42)` | `(20, 34, 16, 12)` | `4.0°` | Support C-clamp / handguard cup under Benelli M4 ribbed forend, MP5A3 tropical handguard, Glock 17 two-hand wrap |
| 6 | `bow_riser` | `bow_riser` | `(46, 56, 36)` | `(62, 70, 48)` | `(68, 76, 52)` | `(72, 78, 54)` | `(26, 40, 20, 14)` | `2.0°` | Archer's low-torque vertical Compound Bow riser handle (Leo LeftHand Poses 25–27) |
| 7 | `bow_string_draw` | `bow_draw` | `(24, 74, 58)` | `(26, 76, 60)` | `(28, 76, 60)` | `(64, 78, 56)` | `(22, 36, 18, 14)` | `0.0°` | 3-finger Mediterranean bowstring hook (Index/Middle/Ring hooked on nock, Pinky tucked; Leo RightHand Pose 26) |
| 8 | `pinch_shell_injector` | `pinch` | `(46, 56, 32)` | `(50, 58, 34)` | `(68, 74, 52)` | `(74, 80, 56)` | `(34, 52, 26, 22)` | `1.0°` | Precision thumb+index+middle pinch for 12ga shell reload, carbon arrow shaft, FP-01 vial, Talia auto-injector, HK slap/mag |
| 9 | `c4_press` | `c4_press` | `(18, 22, 14)` | `(20, 24, 16)` | `(22, 26, 16)` | `(26, 28, 18)` | `(26, 38, 18, 12)` | `5.0°` | Firm splayed thumb+finger press planting M112 C4 demolition brick flush onto concrete bulkhead (Jax breach) |
| 10 | `lever_pull` | `lever_pull` | `(70, 78, 56)` | `(74, 82, 60)` | `(76, 84, 62)` | `(78, 86, 64)` | `(32, 48, 30, 28)` | `0.0°` | Heavy cylindrical power grip around morgue red override lever, railcar handle, and Clara's barbed crowbar shaft |
| 11 | `drag_collar_grab` | `drag_collar_grab` | `(74, 82, 64)` | `(78, 86, 66)` | `(80, 88, 68)` | `(82, 90, 70)` | `(34, 46, 32, 34)` | `0.0°` | Clawed heavy traction grab on wounded squadmate's ballistic plate-carrier drag strap (Pose 13 / Shot S06) |

---

## 5. Exact Body Proportions, Bone Lengths & Retargeting Scale Table (All 6 Playable Fireteam Zero Heroes)

Calibrated 1-to-1 from the 6 orthographic 54-bone Rig Height Sheets (`01_Marcus`–`06_Clara`), `build_and_render_15_rigs.py`, and the live measured Mixamo armatures (`marcus_ik_engine.py`, `elena_ik_engine.py`, `leo_ik_engine.py`). **Marcus (1.850 m)** is the canonical `1.000×` baseline for retargeting all 24 action poses (`01–24`).

### 5.1 Primary Vertical Landmarks & Retargeting Scale Factors `(SX, SY, SZ)`

| # | Operator & Armature | Build Class | Crown `Z` (m) | Neck `Z` (m) | Shoulder `Z` (m) | Hips `Z` Live / Sheet (m) | Knee `Z` Live / Sheet (m) | Ankle `Z` Flat Boot (m) | `ARM_SCALE` | Scale vs 1.85m `(SX, SY, SZ)` |
| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| **01** | **Sgt. Marcus "Zero" Cole**<br>`Armature_Hero_Marcus` | Male SWAT (`Canonical 1.0×`) | **1.850** | 1.569 | 1.480 | **0.998** / 0.947 | **0.532** *(0.555 Meshy pad)* / 0.488 | **0.127** | `1.0000` | **`(1.000, 1.000, 1.000)`** |
| **02** | **Elena "Sentry" Vance**<br>`Armature_Hero_Elena` | Female Athletic CBRN | **1.740** | 1.488 | 1.399 | **1.021** / 0.908 | **0.556** / 0.466 | **0.119** | `1.0089` | **`(0.920, 0.920, 0.941)`**<br>*(Arm vector ratio: `0.815`)* |
| **03** | **Leo "Ghost" Volkov**<br>`Armature_Hero_Leo` | Male Lean Recon Archer | **1.820** | 1.551 | 1.460 | **0.965** / 0.937 | **0.520** / 0.488 | **0.118** | `0.9972` | **`(0.985, 0.985, 0.967)`** |
| **04** | **Dr. Talia "Doc" Lin**<br>`Armature_Hero_Talia` | Female Compact Hazmat Medic | **1.680** | 1.411 | 1.331 | **0.906** / 0.850 | **0.483** / 0.433 | **0.108** | `0.9745`* | **`(0.890, 0.890, 0.908)`** |
| **05** | **Jax "Rhino" Okafor**<br>`Armature_Hero_Jax` | Male Heavy EOD-9 Breacher | **1.950** | 1.638 | 1.537 | **1.045** / 0.998 | **0.558** / 0.515 | **0.136** | `1.0225`* | **`(1.100, 1.060, 1.054)`** |
| **06** | **Dr. Clara "Catalyst" Reyes**<br>`Armature_Hero_Clara` | Female Compact Field Virologist | **1.700** | 1.442 | 1.357 | **0.918** / 0.876 | **0.489** / 0.449 | **0.109** | `0.9982`* | **`(0.900, 0.900, 0.919)`** |

*\*`ARM_SCALE` for Talia/Jax/Clara is computed directly from `target_height_m / legacy_cast_height_m` (`1.680/1.724`, `1.950/1.907`, `1.700/1.703`) to bring `cast_library.blend` actors to exact metric height.*

### 5.2 Exact Segment Lengths, Joint Half-Widths & Safe IK Reach Ceilings

| # | Operator | Hip Half-W `±X` (m) | Shoulder Joint `±X` (m) | Upper Arm (m) | Forearm (m) | Max Arm Reach (m) | Safe Arm `R / L` (m) | Thigh Len (m) | Shin Len (m) | Max Leg Reach (m) | Safe Leg Reach (m) | Wrist→Palm Center (cm) |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **01** | **Marcus (1.85m)** | 0.100 | 0.191 *(outer 0.255)* | 0.287 | 0.288 | **0.575** | 0.520 / 0.540 | 0.432 | 0.405 | **0.837** | 0.815 | `9.8 cm` |
| **02** | **Elena (1.74m)** | 0.092 | 0.155 *(outer 0.205)* | 0.237 | 0.231 | **0.468** | 0.436 / 0.436 | 0.418 | 0.437 | **0.855** | 0.830 | `9.4 cm` |
| **03** | **Leo (1.82m)** | 0.096 | 0.185 *(outer 0.237)* | 0.284 | 0.278 | **0.562** | 0.520 / 0.538 | 0.426 | 0.398 | **0.824** | 0.800 | `9.2 cm` |
| **04** | **Talia (1.68m)** | 0.088 | 0.166 *(outer 0.202)* | 0.254 | 0.244 | **0.498** | 0.465 / 0.478 | 0.388 | 0.368 | **0.756** | 0.735 | `8.6 cm` |
| **05** | **Jax (1.95m)** | 0.114 | 0.216 *(outer 0.300)* | 0.302 | 0.304 | **0.606** | 0.555 / 0.575 | 0.455 | 0.427 | **0.882** | 0.858 | `10.6 cm` |
| **06** | **Clara (1.70m)** | 0.090 | 0.164 *(outer 0.201)* | 0.260 | 0.252 | **0.512** | 0.478 / 0.492 | 0.397 | 0.372 | **0.769** | 0.748 | `8.6 cm` |

### 5.3 Action Pose (`01–24`) Retargeting Formula from Canonical `1.85 m` Marcus

When mapping any verified `1.85 m` action pose onto another operator:
1. **World Coordinates:** $(x', y', z') = (x \cdot SX,\; y \cdot SY,\; z_{\text{floor}} + (z - z_{\text{floor}}) \cdot SZ)$.
2. **Grounded Ankle Lock:** If $|z_{\text{foot}} - (z_{\text{floor}} + 0.127)| < 0.015\text{ m}$, replace $z'_{\text{foot}}$ directly with exact `z_floor + REST_ANKLE_Z` of the target operator (prevents floating/submerged soles).
3. **Arm-Length Ratio Scaling (Critical for Elena `0.468 m` vs Marcus `0.575 m`):** For characters whose arm length differs significantly from height scale (`arm_ratio = target_max_arm / 0.575`), scale hand targets relative to the shoulder joint (`target_sh + (marcus_hand - marcus_sh) * arm_ratio`) while pinning floor-contact hands (`z <= 0.14 m`, e.g., Pose 06 roll / Pose 12 prone / Pose 14 knockdown) to `z >= 0.055–0.086 m` with `palm_in = (0, 0, -1)`.
4. **Biomechanical Reach Clamp:** Clamp final `|hand - shoulder| <= safe_arm_reach` and `|ankle - hip| <= safe_leg_reach` so 2-bone IK never stretches straight or loses knee/elbow flexion.

---

## 6. Mandatory Pre-Render Checklist (Zero-Render Gate)

**NEVER launch a Blender batch or Cycles render until EVERY item below passes cleanly:**

### 6.1 Flat Tactical Military Combat Boots (Zero Stiletto Heels)
- [ ] Every playable operator (`Marcus`, `Elena`, `Leo`, `Talia`, `Jax`, `Clara`) wears **flat-soled military/tactical combat boots** resting flush on `Z = 0.000 m`. Zero high heels or stilettos on female operators (Elena/Talia/Clara).
- [ ] Boot sole region (`Z < 0.082 m * SZ`) is weighted **100% rigid** to `Foot` + `ToeBase` with a clean forward ball-of-foot hinge transition `t_toe = smoothstep(-y, 0.055, 0.105)` — zero rubber-hose sole warping.
- [ ] Ankle joint `Foot.head` matches calibrated `REST_ANKLE_Z` (`0.108 – 0.136 m`) and `CTRL_Toe_Roll_{L|R}` drives local `+X` dorsiflexion whenever heel lifts in stride/crouch.

### 6.2 Dual Quaternion Skinning & Pelvic/Gear Weight Firewall
- [ ] Armature modifier has **Dual Quaternion Skinning enabled** (`arm_mod.use_deform_preserve_volume = True`) for zero shoulder/elbow/hip volume collapse.
- [ ] **DQ Pelvic / Crotch Weight Firewall applied:** Any centerline vertex with `|X| < 0.055 m` and `Z > 0.72 * SZ` that carries dual-thigh bleed (`LeftUpLeg > 0.08` AND `RightUpLeg > 0.08`) MUST be re-weighted to `Hips` (`w_crotch = (1 - smoothstep(|x|, 0.025, 0.075)) * (1 - t_hip) * 0.65`) so Dual Quaternion interpolation **never spikes `-18 cm` underground** in prone crawl (Pose 12), deep squat (Pose 05), or slide (Pose 04).
- [ ] **Rigid Ballistic Gear Firewall:** `0.000` Arm/Shoulder weight on front/back ballistic chestplate, shoulder straps, and dorsal packs; `0.000` UpLeg weight on waist belts/MOLLE pouches/Pelican cases; `100%` rigid shaft weights on femurs/tibias/biceps/forearms.
- [ ] **No Unbound `CORRECTIVE_SMOOTH`:** Never attach an unbaked `CORRECTIVE_SMOOTH (rest_source='BIND')` modifier to decimated AI triangle meshes (causes inverted-triangle dark speckles at joint seams).

### 6.3 Automated 3D Collision & Sub-Floor Audit Gate (`rig_ctrl_v2.audit_pose_3d`)

Run the 3-second zero-render evaluated-depsgraph check on every pose and require **`audit_issues == []` (0 failures)**:

| Audit Metric | Exact Passing Threshold | Defect Caught |
| :--- | :--- | :--- |
| **`boot_z_min`** | `>= floor_z - 0.008 m` (`BOOT_SUBFLOOR` fail below `-8 mm`) | Submerged boots/heels/toes sinking into floor plane |
| **`hand_z_min`** | `>= floor_z - 0.008 m` (`HAND_SUBFLOOR` fail below `-8 mm`) | Prone/roll/knockdown wrists or fingers clipping underground |
| **`arm_leg_min_m`** | `>= 0.088 m` (`8.8 cm`) standard; `>= 0.052 m` (`5.2 cm`) for Pose 06 (Dodge Roll) & Pose 23 (Deep Duck) | Forearm/upper-arm phasing through thigh/shin capsules (`ARM_LEG_CLIP`) |
| **Prop OBB Penetration** | `<= 0.012 m` (`1.2 cm`) across all 9 audited joints (`Hips`, `Chest`, `Head`, `L/R Knee`, `L/R ShinMid`, `L/R Elbow`) | Character clipping into cover walls, vault barriers, wounded drag dummy, or crates (`PROP_CLIP`) |
| **2-Bone IK Solve Error** | `err_l_cm <= 0.5 cm`, `err_r_cm <= 0.5 cm`, `ferr_l_cm <= 0.5 cm`, `ferr_r_cm <= 0.5 cm` | Arm/leg reach overshoot or straight-line IK lock (`180°` elbow singularity) |
| **Elbow & Knee Flexion** | Elbows `55° – 155°`; Standing/ADS Knees `135° – 155°` (`< 175°` max) | Ramrod-straight robotic limbs or inverted knee/elbow joints |
| **Weapon Seating & Clearance** | Buttpad-to-pocket `<= 5.0 cm` (ADS/Reload); Chest clearance `pistol_grip >= +3.0 cm`, `magwell >= +8.0 cm`; `0.0 cm` palm-on-grip contact | Floating guns, buttstocks clipping into shoulders, magazines piercing chestplate |
| **2D Silhouette & Edge Margin** | Weapon profile span `>= 220 px` (long guns); 2D hand separation `>= 65 px`; `>= 6%` frame border margin on outermost limbs/weapons | Foreshortened/hidden weapons, tangled 2D silhouettes, cropped boots/muzzles |
