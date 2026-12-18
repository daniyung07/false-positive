# Blender 5.3.1 → Three.js glTF 2.0 Rigging, Baking & Frame-Timing Reference

> Companion reference for [`SKILL.md`](../SKILL.md). Load when writing or debugging Blender 5.3.1 rigging, `Child Of` baking, NLA glTF export, or animation curve scripts.

---

## 1. Non-Destructive Multi-Action `Child Of` → GLB Baker (Blender 5.3.1)

*Why naive glTF export fails:* glTF 2.0 / Three.js ignores ALL Blender constraints (`IK`, `Child Of`, `Copy Rotation`, `Limit Location`). Exporting multi-action NLA strips without baking leaves only the active action aligned while every other clip drifts or snaps to rest. Conversely, clearing constraints (`clear_constraints=True`) breaks baking for all subsequent actions!

### Single-Armature vs. Dual-Armature Decision Rule
- **Single-Armature `weapon` Bone (Simplest for Three.js):** Add a deform `WeaponRoot` bone inside the character armature (parented to `RightHand` or `Hips/root`); constrain weapon to `WeaponRoot` in Blender; export ONE clip set; attach static weapon mesh to `WeaponRoot` in Three.js.
- **Dual-Armature Paired Baker (`TsitskiExport.py` pattern):** Use when weapons have animated `slide`/`bolt`/`mag` bones OR for 2-character/prop cinema locks (`Shield`, `Drag`, `Lever`). Name paired actions symmetrically: `Armature1 Armature2 ActionName` (e.g., `Arms M4A1 Reload` ↔ `M4A1 Arms Reload`).

### Exact 6-Step Non-Destructive Blender 5.3.1 Python Bake Protocol
1. **Pre-Export Hygiene:**
   - Apply `Scale = (1,1,1)` on armatures & meshes; set `use_deform = False` on all `CTRL_*` / `Pole_Target_*` bones; keep `use_deform = True` on deform bones + `WeaponRoot` + `camera`.
   - If linked from another `.blend`: `Library Override → Make → Selected & Content` → `Make Local`, strip `.001` suffixes.
   - **Fold non-identity `matrix_parent_inverse`:** `obj.matrix_basis = obj.matrix_parent_inverse @ obj.matrix_basis; obj.matrix_parent_inverse = Matrix.Identity(4)` before export.
2. **Blender 5.3.1 Slotted-Action F-Curve Helper:**
   Blender 4.4+/5.3 uses layered/slotted Actions (`action.layers[0].strips[0].channelbags`). Always access F-curves via a dual-compatible helper:
   ```python
   def iter_action_fcurves(action):
       if hasattr(action, "fcurves") and action.fcurves is not None:
           return list(action.fcurves)
       out = []
       for layer in getattr(action, "layers", ()):
           for strip in getattr(layer, "strips", ()):
               for bag in getattr(strip, "channelbags", ()):
                   out.extend(bag.fcurves)
       return out
   ```
3. **Snapshot & Per-Action Bake Loop (inside `try ... finally`):**
   - Serialize original F-curves + constraint influence keys for all participating actions.
   - For each paired `(arms_action, weapon_action)`:
     1. Assign BOTH paired actions to their respective armatures (including `ad.action_slot` in Blender 5.3).
     2. Set `scene.frame_start` / `scene.frame_end` to clip range; ensure `Child Of` influences are at authored values (`1.0` or keyed curves).
     3. Select the constrained armature, enter `POSE` mode, select deform bones, and run:
        ```python
        bpy.ops.nla.bake(
            frame_start=f0,
            frame_end=f1,
            step=1,
            only_selected=True,
            visual_keying=True,       # MANDATORY
            clear_constraints=False,  # CRITICAL: keep constraints intact for next clips!
            clear_parents=False,
            use_current_action=True,
            bake_types={'POSE'},
        )
        ```
     4. **Zero `Child Of` influence to `0.0`** on BOTH the live constraint slider AND any constraint influence F-curve inside the baked action (prevents double-transforms!). Verify playback matches 1:1 with target armature muted.
     5. Restore `influence = 1.0` before baking the next pair.
4. **Action Isolation & Quaternion Cleanup:**
   - Temporarily hollow out / unlink irrelevant actions that don't match the exported armature's bone set (prevents shared `root` bones from leaking weapon clips onto character exports).
   - Enforce quaternion hemisphere continuity (`dot(q_t, q_{t-1}) >= 0`) on every deform bone and exact cyclic loop closure (`frame N == frame 0`) on all cyclic loops.
   - Push each baked action onto its own named NLA track (`ad.action = None`, tracks unmuted).
5. **Lossless glTF 2.0 Export Call:**
   ```python
   bpy.ops.export_scene.gltf(
       filepath=out_glb,
       export_format='GLB',
       export_yup=True,
       use_selection=True,
       export_animations=True,
       export_animation_mode='NLA_TRACKS',
       export_frame_step=1,
       export_force_sampling=True,
       export_def_bones=True,
       export_optimize_animation_size=False,  # Zero grip-drift simplification!
       export_optimize_animation_keep_anim_armature=True,
   )
   ```
   Also export Timeline Markers (`scene.timeline_markers`) into a companion JSON manifest (`mag_out`, `mag_in`, `bolt_rack`, `footstep_l`, `footstep_r` normalized `0..1` times) for Three.js sectioned reloads & SFX triggers.
6. **Restore in `finally:`:** Restore original unbaked F-curves, constraints, names, visibility, and selections so the source `.blend` remains 100% non-destructive and editable.

---

## 2. David Stenfors / Infima Verified FPS Curve Timings (30 fps)

| Clip | Length | Exact Curve & Phase Structure |
|---|---:|---|
| **`GUN_idle`** | `60f` (`2.0s`) | `CYCLES (REPEAT)`. `gun_root.loc.z` breath (`f0 → f30 -17.6mm → f60`). `gun_root.rot.x` pitch breath **phase-offset `+15f` (`+90°` lag: `f15/f45/f75`)**. |
| **`GUN_walk`** | `24f` (`0.8s`) | `CYCLES (REPEAT)`. `loc.x` lateral sway `1×` freq (`f0/f12/f24`, `±12.4mm`); `loc.z` vertical bounce `2×` freq **`+2f` lag** (`f2/f8/f14/f20/f26`, `22mm` figure-8); `rot.x` pitch inertia `2×` freq (`f0/f6/f12/f18/f24`). |
| **`GUN_fire` + `FP_fire`** | `16f` / `8f` | Kickback `loc.y` (`f1→f3 -8.4cm`, overshoot `f7`, settle **`f13`**); climb `rot.x` (`f4 +18°`, dip `f7`, settle **`f14`**); roll settles **`f13`**, yaw **`f15`**, `loc.z` **`f16`**. `slide.loc.y`: 1f blowback (`f1→f2 -4.6cm`), hold `f2→f4`, snap `f4→f5`. `Index_Ctrl_R` trigger squeeze `f2→f3`, hold `f3→f5`, release `f5→f7`. `camera` pitch kicks `f1→f2`, counter `f5`, settles `f8`. |
| **`GUN_reload` + `FP_reload`** | `70f` / `56f` | `f0..9` cant gun + **trigger discipline** (`Index_Ctrl_R` straight off trigger `f3→f7`); `f9..17` mag pull (`mag.loc.y 0→0.15→0.45m`) + camera shake `f10→f17`; `f17..26` offscreen swap + `Upper_Arm_Ctrl_L`/`Pole_Target_L` dip; `f26..38` guide to lip (`f31→f33`), **3f tactile resistance pause (`f33→f36`)**, crisp 2f slap (`f36→f38`) + inverted `S Y -1` camera shake (`f37→f45`) + gun bump; `f46..70` staggered return (`f64/f68/f70`) + trigger finger return `f50→f56`. |

---

## 3. Finger-Rigging & Skinning Standards

- **CGDive 1-Bone Finger Curl (`Transformation` Constraint):** Add 1 control bone per finger (`CTRL_Index_L`, etc.), give phalanges `01/02/03` a `Transformation` constraint (`Local → Local`, `Extrapolate = ON`) mapping control Y-scale (or X-rotation) to proportional phalanx curl (`01: 65°`, `02: 85°`, `03: 60°`), while keeping metacarpal palm bones for subtle grip cupping and `.L`/`.R` naming for Pose Symmetry.
- **Mixamo Axis Signs (Locked Across All 6 Heroes):**
  - Blender world: `-Y` forward, `+X` Left, `-X` Right, `+Z` Up (`rot_z(+θ)` maps `(0,-1)` → `(+sin θ, -cos θ)`).
  - Three.js world (`+Z` forward, `+Y` up): Left = `(+cos ry, 0, -sin ry)`, Right = **`(-cos ry, 0, +sin ry)`**.
  - `CTRL_Toe_Roll` local `+X` bends toes UP (`Z=0` flat boots).
  - `Hand`: `+Y = palm_dir`, `+Z = palm_in`, `+X = Y × Z`.
  - Index/Middle/Ring/Pinky `1–3` curl inward on local **`+X`**.
  - Thumb `1–3` curls on local **`+X`** and opposes inward across palm on **`-Z` (Left) / `+Z` (Right)**.
- **Skinning & Motion Cleanup Hygiene (2026 Principles in Python):**
  - Cap vertex weights at **`<= 4` deform bones/vertex** (WebGL LBS hard limit) and normalize.
  - Enforce **cross-island seam weight matching** (armor plates/pouches/collars match adjacent torso vertices so plates never shear off chests; `0.0` arm weight on chestplate straps, `0.0` thigh weight on waist pouches).
  - Apply **stance-only foot locking** (zero planted-foot XZ drift) and apply smoothing filters **strictly inside swing ranges** (never blur clean planted contact keyframes).
