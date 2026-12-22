---
name: blender-fps-rig-anim-pipeline
description: End-to-end Blender 5.3.1 to Three.js glTF 2.0 character, hand, FPS arms, and articulated weapon rigging, animation craft, and non-destructive Child Of baking pipeline. Use whenever rigging heroes/weapons, authoring or rebaking locomotion/reload/fire/holster clips, or tuning WeaponGripSolver.ts and FPP viewmodels.
---

# Blender 5.3.1 → Three.js FPS Rigging & Animation Pipeline

> **Nano Banana First (Mandatory — User Rule 2026-12-22):** Before designing, modeling, re-texturing, lighting, scripting VFX/audio visuals, rigging, building UI screens, or expanding biomes/terrains, **ALWAYS call Nano Banana (`generate_image`) first** to produce a grounded visual reference image matching the target aesthetic. Use Nano Banana outputs strictly as (a) visual design/pose/layout references and (b) 2D film-matte backdrops for sky, flat facades, and far skylines — **NEVER** project 2D images onto curved 3D foreground meshes.

> Synthesizes FALSE POSITIVE's measured `docs/pose_bone_specs/` standards with proven production techniques from David Stenfors (25-part FPS Rigging), Infima Games (30-part FPS Pipeline), Sneaky Kitty / EnzedDev / Jayanam / bluetroublehh (Weapon Rigging), `@tsitski` (`TsitskiExport.py`), CG Cookie (10 FPS Tips), CGDive (Easy Hand Rig), Tosmo (FPS Arms), and PRY Studio.
> For exact Blender 5.3.1 baking code, Stenfors frame-timing tables, and Mixamo bone sign tables, read [`references/fps-rig-bake-checklist.md`](./references/fps-rig-bake-checklist.md).

---

## 1. Single Source of Truth (Zero Guesswork)

1. Always load measured character heights, arm/leg segment lengths (`Marcus 0.488m`, `Elena 0.468m`, `Leo 0.498m`, `Talia 0.480m`, `Jax 0.523m`, `Clara 0.472m`), and validated pose JSON specs from `docs/pose_bone_specs/README.md` (`00`–`06`).
2. Emit `public/assets/models/weapon_sockets.json` from the Blender baker **and consume it directly** in `AssetLoader.ts` / `WeaponGripSolver.ts` (or export an animated deform `WeaponRoot` bone in `anims_aaa_v2.glb`) so Blender and Three.js never diverge.
3. If any pose looks unnatural, clips, or floats: **NEVER blind-tweak Euler guesses** — regenerate that pose's bone reference with Nano Banana (`generate_image`) and map coordinates directly.

## 2. Articulated Hard-Surface Weapon Rigging (`With Empty Groups`)

- Keep each firearm as **1 single mesh object** (`1` DC in Three.js) with clean UV-mapped PBR (`OpenGL +Y` normals).
- Build a minimal deform bone hierarchy (`use_deform=True`):
  - `gun_root` (at primary grip pivot) → children (`Ctrl+P → Keep Offset`):
    - `slide` / `bolt` / `charging_handle` / `pump` with **`LIMIT_LOCATION` (`LOCAL` space)** locking realistic travel stops (e.g. `Y=[-0.046, 0.0]`, `X=Z=0`).
    - `mag` (aligned to magwell insertion axis) & `trigger`.
  - Non-deforming sockets (`use_deform=False` or exported marker empties): `SOCKET_Muzzle`, `SOCKET_AimPoint`, `SOCKET_LaserStart`, and TPP character sockets `Holster_Back` (rifles) / `Holster_Thigh` (pistols) with subtle spring jiggle.
- **Skinning Law:** Parent `Mesh → Armature → With Empty Groups` (**NEVER Automatic Weights!**). In Edit Mode, select each mechanical island (`L` / `Ctrl+L` with X-Ray) and `Assign` rigid `1.0` weight to its exact matching bone vertex group. Verify by moving `gun_root` in Pose Mode — zero orphaned vertices may stay behind.

## 3. Character, Hand & FPS Arms Rigging

### 3a. Step-by-Step Modular Character Pipeline (Naked Base Body → Rig → Layer → Materials)

**NEVER rig a fused/pre-clothed monolithic character mesh from scratch** — fused coats, pouches, collars, and armor obscure joint pivots and corrupt automatic skin weights. Always build characters in 5 strict stages:

1. **Stage 1 — Clean Unclothed Anatomical Base Body:** Generate or import a clean quad-topology unclothed human body matched to `docs/pose_bone_specs/` height and limb proportions (`mpfb` in Blender 5.3.1 for realistic anatomy + clean edge loops at shoulders, elbows, wrists, knuckles, hips, and knees). Keep `Z = 0.000 m` sole plane clean (accounting for boot sole thickness offset if boots are layered in Stage 3).
2. **Stage 2 — Effortless Rig Mapping & Deformation Gate (While Still Naked):** Place the Mixamo-compatible 53–65 bone armature directly inside the unobstructed anatomical pivots (`HeadTop_End` crown, shoulder ball, elbow pre-bend, all 15 finger phalanges, hip/knee/ankle). Bind with Dual Quaternion (`use_deform_preserve_volume=True`), enforce `<= 4` influences/vert + pelvic crotch firewall (`|X|<0.055m → Hips=1.0`), and verify in **Solid + X-Ray Viewport** (`Front`, `Ultra-Zoomed Fingers`, `Side`) plus a quick stride/crouch/ADS deformation test BEFORE adding any outfit piece.
3. **Stage 3 — Layer Rigid Gear & Hard-Surface Equipment (Zero Rubber Stretching):** Add boots, helmet/visor, tactical plate carrier, holsters, kneepads, radio, and pouches as modular meshes parented via **`With Empty Groups`** and rigid-weighted (`1.0`) to their exact driving bone (`Spine2`, `Head`, `LeftLeg`, `RightFoot`, etc.).
4. **Stage 4 — Layer Soft Clothing via NeDO (`nedo-blender-cloth`):** Use the already-rigged unclothed body (or a `~0.18` decimated armature-deformed proxy copy) as `nedo_obj.role = "COLLIDER"` + `pin_target_object`. Fit base layers first (shirt/pants), then outer garments (lab coat, CBRN jacket, hazmat suit) with `Pin Group` + `Self-Collision` + `Penetration-Free DAT` + `Joint Body DAT` (see `.agents/skills/nedo-blender-cloth/SKILL.md`). For **Three.js real-time GLBs**, freeze the settled NeDO fold mesh, transfer smooth skeletal weights from the verified naked base body via **`Data Transfer` (Nearest Face Interpolated → Vertex Groups)**, and **delete hidden inner body polygons** fully covered by opaque clothing (cuts `30–40%` triangles & guarantees zero skin poke-through!). For **Blender 5.3.1 Cinema**, keep live NeDO `Shape Keys` / `.pc2` Point Cache over the animated naked-body collider.
5. **Stage 5 — Modular PBR Materials & UHD Export:** Assign role-separated PBR materials (skin roughness/micro-detail, matte ballistic nylon, brushed metal buckles, ripstop cotton/PVC vinyl with OpenGL `+Y` normals & ORM), pack into minimal draw-call slots (`1–2` slots/hero), verify in Solid + X-Ray + EEVEE, and compress via `optimize-glb` (`<= 680 KB`, Meshopt + WebP + Quantization).

- **Topology & Skinning (Foreground 3D Quality):** Real anatomical anatomy (`mpfb` for new humanoids, never cylinder stick legs); quad deformation loops concentrated at wrist, MCP knuckles, and finger phalanges (Tosmo); conformal gloves with interior hidden skin faces deleted; high FPP UV texel density; Dual Quaternion (`use_deform_preserve_volume=True`), `<= 4` bone influences/vertex, cross-island seam weight consistency, and pelvic crotch weight firewall (`|X|<0.055m` dual-thigh → `Hips=1.0`).
- **Deform vs. Control Separation (Blender 5.3 Bone Collections):** Keep `use_deform=False` on all `CTRL_*` / `Hand_Ctrl_*` / `Pole_Target_*` bones; keep `use_deform=True` on Mixamo deform bones (including `HeadTop_End` crown leaf bone) plus optional `WeaponRoot` and `camera` (`root → camera` for runtime-weighted recoil/reload camera shakes).
- **IK Singularity Prevention:** Always give arms a slight rest elbow bend (`+11 mm` in edit mode OR seed `LeftForeArm +38° Z`, `RightForeArm -38° Z`, `Leg -22° X` before 2-bone IK). Attach `Hand_Ctrl_L/R` with `COPY_ROTATION (WORLD→WORLD, REPLACE)` on `Hand` to decouple wrist orientation from 2-bone IK.
- **1-Bone Finger Curl Rig:** Use either **CGDive's `Transformation` Constraint + `Extrapolate`** on 1 finger control bone (scaling/rotating curls phalanges 1→2→3 proportionally) OR **Stenfors's `COPY_ROTATION (LOCAL→LOCAL, ADD)` cascade** (`01→Ctrl`, `02→01`, `03→02`), verified with `object_grasp_solver.py` (`<= 0.4 mm` BVH grip contact).
- **Installed Blender 5.3.1 OSS Extensions (Zero Paid Bloat):** Use `mpfb`, `mixamo_rig`, `nk_auto_ik`, `dynamic_parent`, `bulletproof_retarget`, `corrective_shape_keys`, `skin_weights_copypaster`, `scene_retimer`, `zeeks_flow`, `kimodo_blender_bridge` (optional free OSS `B Onion Skin`). Never add paid-only N-panel bloat.
- **Mandatory Viewport Gate:** Inspect EVERY rigged hero GLB in Blender **Solid + X-Ray Octahedral Viewport** (`Front`, `Ultra-Zoomed Fingers`, `Side`) before shipping.

## 4. FPS & TPP Animation Craft Laws (Zero Robotic Motion)

1. **Pose Baselines:** Save `ref_pose` (T/bind) and `idle_pose` (single-frame weapon baseline) with Fake User enabled; duplicate `idle_pose` as Frame 0 of every new clip so all transitions share exact start/end parity.
2. **Zero Input Latency (CG Cookie):** Animate Frame 1 as the idle pose, and **start in-game playback of Fire / Reload / Melee / Equip clips on Frame 2** so actions react instantaneously on tap.
3. **Combat Corridor & Reticle Framing:** Keep center-screen sightlines clear during reloads, draws, and sprints; angle firearms/forearms to frame the crosshair; audit elbows/wrists at wide FOV (`>= 75°`) so off-camera limbs never pop into view.
4. **Overlapping Action & Phase Offsets (NEVER lock all axes to one sine wave!):**
   - **Idle (`60f`):** Vertical breath `loc.z` + **pitch breath `rot.x` offset by `+90°` (`+15f` quarter-cycle lag)**.
   - **Walk / Run (`24f`):** Lateral sway at `1×` stride freq + vertical bounce at `2×` freq with **`+2f` phase lag** (natural figure-8) + planted-foot stance lock (smooth curves ONLY during swing phase, never on planted contact frames!).
   - **Fire / Recoil (`16f`):** Fast 2-frame kickback + **staggered per-axis settles** (no two axes stop on the same frame: `loc.y` f13, `rot.x` f14, `rot.z` f15, `loc.z` f16), 1-frame `slide` blowback (`f1→f2`, hold `f2→f4`, snap `f4→f5`), and 1-frame index trigger squeeze (`f2→f3`).
   - **Reload (`70f`):** Dedicated **Trigger Discipline pass** (straighten right index finger cleanly off trigger onto receiver wall until settle), cant weapon toward camera, **3-frame tactile mag-lip resistance pause** before crisp 2-frame slap home, copy mag-out camera micro-shake and invert (`S Y -1`) on mag-slap, and stamp **Timeline Markers** (`mag_out`, `mag_in`, `bolt_rack`) exported to JSON for **Battlefield-style Sectioned / Checkpoint Reloads**!
   - **Holster & Equip:** Include unarmed/tucked sprint state (faster run speed) and `_Empty` locked-slide variants.
5. **2-Frame `Visual LocRot` Zero-Pop Hand-Off:** When toggling `Child Of` / `dynamic_parent` (`1→0` detach or `0→1` attach), key normal `LocRot` + old influence at frame `N-1`; at frame `N`, insert **`Visual LocRot` FIRST**, then toggle & key the new influence. Insert a 1-frame hold keyframe on finger bones before grip swaps so fingers don't drift early.
6. **Pre-Export Motion Polish & Automated `Motion Check` Gate (OSS Headless — Inspired by Marionette Workflow):**
   - **Motion Path Arc Check:** Inspect hips/head/hands/feet world paths (`Calculate Paths`) before baking; fix flattened/linear arcs and mistimed spacing instead of tuning raw Euler curves blindly.
   - **Range-Locked Foot Pinning:** For planted stance spans (`[f_start, f_end]`), lock feet in world XY/Z via temporary 2-bone IK + 2-frame `Visual LocRot` bake before smoothing or offsetting hips/spine.
   - **Selective Smoothing (`Reach` Falloff, Never Blur Accents):** Apply proportional neighbor-frame falloff (`Reach`) and F-curve smoothing strictly to swing/mocap jitter ranges — NEVER blur planted contact stops, 1-frame slide blowbacks, or 2-frame gunfire recoil kicks.
   - **Headless `Motion Check` Script Before GLB Export:** Scan every exported action for (a) foot slide (`ΔXY > 5 mm/frame` during planted contact), (b) foot float/sink outside floor tolerance, (c) single-frame bone rotation pops/jitter spikes, and report offending frame spans before shipping.
   - **Hand Pose Vocabulary:** Standardize the 7 named presets (`Relaxed, Grip, Fist, Point, Pinch, Spread, Flat`) between Blender pose libs and `WeaponGripSolver.ts`.
   - **Optional Laptop GUI Note (Paid, Do NOT Auto-Install in CI):** Our headless OSS stack remains paid-bloat-free (`mixamo_rig`, `nk_auto_ik`, `dynamic_parent`, `bulletproof_retarget`). On a personal desktop/laptop Blender 5.0+ GUI, **Animatica Marionette** (`$59` one-time, offline CPU, Mixamo-native, plain FK keys) is a compatible interactive alternative for fast manual posing/retiming. (Its free GPL companion `Choreographer` requires paid cloud/self-hosted generation.)


## 5. Runtime Three.js Integration (`WeaponGripSolver.ts` & `CameraController.ts`)

- **Do NOT blindly overwrite baked fingers:** Gate/blend `applyHandFingerPreset()` during `Fire_Recoil` and `Reload` clips (or modulate right `Index1–3` dynamically on fire/reload state) so trigger squeeze and trigger discipline read clearly.
- **`IdleOffsetOff` Suppression Curve:** Drive procedural idle/crouch viewmodel offsets by `(1 - actionOffsetSuppress)` so procedural math never fights authored Reload/Holster/Inspect animations.
- **Tactile Procedural Layers (0 extra DC):** Add **Procedural Wall Avoidance** (short BVH muzzle raycast pulls weapon smoothly back & tilts barrel up near walls), damped mouse/stick **Weapon Sway**, **Procedural Crouch/Jump/Landing** compression impulse, **near-zero FPP locomotion camera roll** (motion-sickness guard + user-scalable `0..1` camera-shake weight), and **single-pass inverse-FOV viewmodel scaling** so world FOV punches/ADS zoom never distort arms.
- **FPS Combat Timing & Aim Scaling (`fps-shooter` Invariants):**
  - **Scheduled Fire-Rate Clock:** Accumulate/carry remainder (`fireCooldown -= dt` clamped to `[-interval, ...]`) rather than resetting to `interval` per shot so 600–800 RPM full-auto fires accurately across 30/45/60/144 FPS.
  - **FOV-Proportional ADS Sensitivity:** Scale zoomed look speed by `tan(adsFov / 2) / tan(hipFov / 2)` so reticle travel per physical mouse/stick sweep stays consistent when zoomed.
  - **TPP Dual Raycast & Sectioned Reloads:** In TPP, raycast from camera to find aim target, then trace from muzzle to target so waist/wall cover blocks honestly; checkpoint reloads via Timeline Marker stages (`mag_out → mag_in → bolt_rack`) so swapping weapons mid-reload resumes at the last completed stage.
- **Export Hygiene:** Follow the exact Blender 5.3.1 non-destructive paired `Child Of` → GLB bake checklist in [`references/fps-rig-bake-checklist.md`](./references/fps-rig-bake-checklist.md) (`export_frame_step=1`, `simplify=0.0`, `export_def_bones=True`).
