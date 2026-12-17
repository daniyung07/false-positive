# FALSE POSITIVE v2.0 — Master Armature, Pose Bone & Blender 5.3.1 Physics Reference

> **Single Source of Truth (Zero-Guesswork Direct-Mapping Pipeline)**  
> Before posing, rigging, or animating any character, weapon, prop, or cinema shot in Blender 5.3.1, look up the exact coordinates, bone lengths, local axis signs, 15-bone finger curl angles, foot/toe-roll angles, weapon socket offsets, and physics simulation parameters from these specifications. **Do not invent or re-derive bone coordinates from scratch.**

---

## 1. Document Index

| # | Document | Scope | JSON Pose Blocks |
|---|---|---|---|
| **00** | [`00_Master_Rig_Standards_Foot_Hand_6Heroes.md`](./00_Master_Rig_Standards_Foot_Hand_6Heroes.md) | World axes (`-Y` fwd, `+X` Left, `-X` Right, `+Z` up), verified Mixamo local bone signs (Foot/Toe-Roll `+X`, Hand `+Y`/`+Z`, Thumb `-Z` L / `+Z` R), all 14 `CTRL_*` bones, all 11 15-bone finger grip presets, exact 6-hero height/bone-length/reach/scaling table (`1.68 m`–`1.95 m`), Dual-Quaternion pelvic weight firewall, & `audit_pose_3d` gates. | Standards |
| **01** | [`01_Core_Action_Poses_01_06.md`](./01_Core_Action_Poses_01_06.md) | Core Action Poses **01–06**: Tactical Idle, Tactical Run, Tactical Sprint, Combat Slide (Figure-4), Tactical Crouch, Evasive Dodge Roll. | 6 (`01–06`) |
| **02** | [`02_Core_Action_Poses_07_12.md`](./02_Core_Action_Poses_07_12.md) | Core Action Poses **07–12**: Barrier Vault, Cover Wall Lean, Light/Heavy Melee, Unarmed ADS Aim/Fire/Reload, Kneeling Field Heal, Prone Crawl (with Elena bespoke overrides & DQ crotch firewall). | 6 (`07–12`) |
| **03** | [`03_FP_Signature_Poses_13_18.md`](./03_FP_Signature_Poses_13_18.md) | FALSE POSITIVE Signature Poses **13–18**: Tactical Med-Stim Injection, Downed Ally Drag (Jax dragging Marcus), C4 Wall Charge Plant, Emergency Lever Pull (Commander Vance), Bio-Scanner Alert Freeze, Overturned Gurney Breach Push. | 6 (`13–18`) |
| **04** | [`04_FP_Signature_Poses_19_24.md`](./04_FP_Signature_Poses_19_24.md) | FALSE POSITIVE Signature Poses **19–24**: Railcar Door Pry, Tactical Throw, Infected Grapple Shove, FP-01 Cryo-Case Carry, Low Cover Duck & Brace, Tactical Supply Scavenge. | 6 (`19–24`) |
| **05** | [`05_All6_Hero_Weapon_Poses_25_27.md`](./05_All6_Hero_Weapon_Poses_25_27.md) | All 6 Fireteam Zero Hero Weapon-Handling Poses **25–27** (**18 poses total**): Marcus (M4A1), Elena (Benelli M4), Leo (Compound Bow + Carbon Arrow), Talia (Suppressed MP5A3 + Auto-Injector), Jax (Heavy Benelli M4 + M112 C4), Clara (Suppressed Glock 17 + Barbed Crowbar). | 18 (`6 × 3`) |
| **06** | [`06_Blender_Physics_Gravity_Cloth_Collision_Spec.md`](./06_Blender_Physics_Gravity_Cloth_Collision_Spec.md) | Full Blender 5.3.1 Physics Architecture: `-9.81 m/s²` Gravity, `24 fps` / `240 Hz` Bullet Rigid Bodies, 15-Shot Opening Cinema Physics Matrix (`S01`–`S15`), 5 Cloth Presets + `Pin_Cloth` Rigid-Gear Firewall, UH-60M Rotor Downwash, Shattered Safety Glass & C4 Concrete Debris, Ejected 12ga/5.56/9mm Shells, & Deterministic Bake-to-Disk-Before-Cycles Protocol. | Physics Spec |

**Total Validated Machine-Readable Pose JSON Specs:** **42 blocks** (24 shared tactical poses + 18 hero-specific weapon poses), 100% programmatically verified against `marcus_poses_*.py`, `elena_all_27_poses.py`, `leo_all_27_poses.py`, `rig_ctrl_v2.py`, `attach_foot_armature.py`, and `attach_hand_finger_armature.py`.

---

## 2. Production Blender 5.3.1 Scripts (Scratch Cinema Toolchain)

All reusable rigging and physics modules live under the cinema scratch directory (`scratch/blender_cinema/scripts/`):

- **`rig_ctrl_v2.py`** — Master 14-bone `CTRL_*` rig builder, IK pole-angle authority, 15-bone finger posing, and zero-render 3D biomechanical validator (`audit_pose_3d`).
- **`attach_foot_armature.py`** — Standalone Foot/Ankle/Toe-Roll/Heel-Pivot armature builder & ground-plane `Z = 0.000 m` solver (`CTRL_IK_Foot_L/R`, `CTRL_Heel_Pivot_L/R`, `CTRL_Toe_Roll_L/R`, `CTRL_Pole_Knee_L/R`).
- **`attach_hand_finger_armature.py`** — Standalone Hand/Wrist/Palm-Socket/15-Bone Finger armature builder (`CTRL_IK_Hand_L/R`, `CTRL_Hand_Socket_L/R`, `CTRL_Pole_Elbow_L/R`, 11 tactical grip presets with verified inward thumb opposition).
- **`blender_physics_sim.py`** — Live Blender 5.3.1-verified physics simulation module (`setup_scene_physics`, `register_static_collider`, `add_character_body_collider`, `build_bone_collision_proxies`, `paint_pin_cloth_vertex_group`, `add_cloth_sim`, `add_uh60_rotor_downwash`, `spawn_rigid_body_debris_burst`, `spawn_ejected_shell_physics`, `bake_all_physics_caches`).

---

## 3. Quick Hero Scale & Weapon Lookup

| Hero | Callsign | Height | Scale `(SX, SY, SZ)` vs `1.85 m` | Signature Weapon(s) |
|---|---|---:|---|---|
| **Sgt. Marcus Cole** | Zero | `1.850 m` | `(1.000, 1.000, 1.000)` | M4A1 Carbine (2H Rifle) |
| **Elena Vance** | Sentry | `1.740 m` | `(0.920, 0.920, 0.941)` | Benelli M4 Shotgun (2H Breacher) |
| **Leo Volkov** | Ghost | `1.820 m` | `(0.985, 0.985, 0.967)` | Compound Bow + Carbon Arrows |
| **Dr. Talia Vance** | Stitch | `1.680 m` | `(0.890, 0.890, 0.908)` | Suppressed MP5A3 + Trauma Auto-Injector |
| **Jax ("Ironclad")** | Tank | `1.950 m` | `(1.100, 1.060, 1.054)` | Heavy Benelli M4 + M112 C4 Breaching Brick |
| **Clara Reyes** | Spark | `1.700 m` | `(0.900, 0.900, 0.919)` | Suppressed Glock 17 + Barbed Crowbar |

---

## 4. Non-Negotiable Axes & Simulation Invariants

1. **World Frame:** `-Y` = Forward (character facing), `+X` = Character Left (viewer right), `-X` = Character Right (viewer left), `+Z` = Up (`Z = 0.000 m` floor).
2. **Foot & Toe Roll:** `CTRL_Toe_Roll_L/R` local **`+X`** bends toes UP parallel to `Z = 0.000 m` at any foot yaw (`-180°..+180°`). Flat combat boots only.
3. **Hand & 15-Bone Fingers:** Hand `+Y` = `palm_dir`, `+Z` = `palm_in`, `+X = Y × Z`. Index/Middle/Ring/Pinky `1–3` curl inward on local **`+X`**. Thumb `1–3` curls on local **`+X`** and opposes inward across the palm on **`-Z` (Left) / `+Z` (Right)**.
4. **Modifier Order & Firewalls:** `ARMATURE -> CLOTH -> optional SOLIDIFY/SUBSURF`. Always apply the Dual Quaternion centerline crotch weight firewall (`|X| < 0.055 m` symmetric dual-thigh conflict → `Hips = 1.0`) and `Pin_Cloth = 1.0` on rigid helmets, plates, harnesses, pouches, and boots.
5. **Physics Bake Law:** Always run `setup_scene_physics(fps=24, substeps=10)` and `bake_all_physics_caches()` **before** Cycles rendering so Daylight and Night render passes share 100% deterministic frame-identical motion.
