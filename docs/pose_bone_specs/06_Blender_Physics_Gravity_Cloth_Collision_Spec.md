# FALSE POSITIVE — Blender 5.3.1 Physics, Gravity, Cloth, Rigid-Body & Collision Specification

> **Document:** `06_Blender_Physics_Gravity_Cloth_Collision_Spec.md`
> **Target Engine:** Blender 5.3.1 (Bullet Rigid Body + Angular Cloth Solver + Force Fields + Cycles 1080p @ 24 fps)
> **Companion Python Module:** `scratch/blender_cinema/scripts/blender_physics_sim.py`
> **Scope:** Complete 60.00-second Opening Cinema (`S01`–`S15`, 1,440 frames @ 24.00 fps)

---

## 1. Blender 5.3.1 Scene Physics Standards (Non-Negotiable Invariants)

Every opening-cinema `.blend` file (`exterior_prod.blend`, `interior_prod.blend`, and per-shot staging scripts `render_step*.py`) **MUST** initialize scene physics via `blender_physics_sim.setup_scene_physics(...)` using these exact physical parameters:

| Parameter | Blender 5.3.1 RNA Path | Locked Value | Engineering Rationale |
| :--- | :--- | :--- | :--- |
| **Unit System** | `scene.unit_settings.system` / `scale_length` | `'METRIC'` / `1.0` | 1 Blender Unit = 1.000 m; Mixamo rigs (`~1.72–1.85 m`), 12ga hulls (`64 mm`), and 5.56mm brass (`45 mm`) match real-world inertia. |
| **Gravity** | `scene.use_gravity` / `scene.gravity` | `True` / `(0.0, 0.0, -9.81)` | True Earth gravity along `-Z` matching the `Z = 0.000 m` Ward 5 tile floor and helipad deck. |
| **Timeline Rate** | `scene.render.fps` / `fps_base` | `24` / `1.0` | Native 24.00 fps CinemaScope pipeline (ZERO `minterpolate` frame synthesis). |
| **RBW Substeps / Frame** | `scene.rigidbody_world.substeps_per_frame` | `10` (`240 Hz` tick) | Prevents tiny 5.56mm casings, 12ga hulls, and 5 mm safety-glass shards from tunneling through the `Z = 0.000 m` shadow-catcher floor. |
| **RBW Solver Iterations** | `scene.rigidbody_world.solver_iterations` | `20` | Eliminates contact jitter in tightly packed concrete breach boulders (S13) and resting shell clusters (S06/S08/S12). |
| **Split Impulse** | `scene.rigidbody_world.use_split_impulse` | `True` | Separates penetration correction from rebound velocity so densely spawned fracture chunks never explode artificially before `trigger_frame`. |
| **Time Scale** | `scene.rigidbody_world.time_scale` | `1.0` | Exact real-time ballistic arcs synchronized to `opening_60s_audio_master_v3.wav`. |
| **Point Cache Window** | `rbw.point_cache.frame_start` .. `frame_end` | Shot `[1 .. N]` (`60–132f`) | Strictly matches the active shot timeline (plus optional `-12` pre-roll frames for mid-action cloth settle). |

### 1.1 Blender 5.3.1 API Compatibility Notes (Verified Against Blender 5.3 RNA)

1. **`rbo.kinematic` (NOT `rbo.animated`):** The UI checkbox labeled *"Animated"* on `RigidBodyObject` maps to `obj.rigid_body.kinematic` in Blender 5.3.1 RNA. Keyframe `kinematic = True` through `trigger_frame - 1`, then switch to `kinematic = False` on `trigger_frame` using `CONSTANT` interpolation.
2. **Slotted Actions (Blender 5.0+):** Direct `action.fcurves` access was deprecated/removed in favor of Slotted Action Channelbags. Always retrieve F-Curves via `bpy_extras.anim_utils.animdata_get_channelbag_for_assigned_slot(obj.animation_data)` before modifying keyframe interpolation (`CONSTANT` / `LINEAR` / `BEZIER`).
3. **Headless Modifier & Force-Field Creation:** Use pure RNA `obj.modifiers.new(name, 'CLOTH' | 'COLLISION')` and `obj.modifiers.move(from_idx, to_idx)` rather than viewport-dependent operators; wrap `bpy.ops.rigidbody.object_add` and `bpy.ops.object.forcefield_toggle` inside `bpy.context.temp_override(object=obj, active_object=obj, selected_objects=[obj])`.

### 1.2 Alignment with Cycles, 2.5D Matte/Holdout & Performance Rules

Every physics asset and collider MUST obey all logged constraints from `.agents/LESSONS_LEARNED.md`:

- **Shadow Catcher + Collision Floor:** `VFX_ShadowCatcher_Floor` (`is_shadow_catcher = True`, `Z = 0.000 m`) is registered via `register_static_collider(...)` as BOTH a `PASSIVE` Rigid Body (`friction=0.65`, `restitution=0.15`) AND a Cloth/Particle `COLLISION` plane (`thickness_outer=0.008 m`). Every tumbling shell, glass shard, concrete chunk, and cloth hem rebounds physically AND casts a grounded wet-tile contact shadow onto the 2.5D matte plate.
- **2.5D Projection Walls & Holdout Colliders:** Corridor-aligned analytical-projection proxy walls (`S02/S04/S05/S06/S08/S09/S11/S13`) and `ShaderNodeHoldout` foreground masks (S11 leaning morgue doors, S13 `MORGUE / LEVEL B1` concrete pillar) are registered as `PASSIVE` Rigid Body + `COLLISION` surfaces so debris deflects off visible architectural edges instead of phasing through matte pillars.
- **Zero Light Tree Thrashing:** Every generated physics material (concrete boulders, safety glass, 12ga red/brass hulls, 5.56mm brass casings, rebar) MUST set `mat.cycles.emission_sampling = "NONE"`.
- **Fast Thin Safety Glass (S04 / S08):** Shattered glass shards use `Mix(Transparent BSDF, Glossy BSDF, Fac=0.14)` + `obj.visible_shadow = False` (`transparent_max_bounces >= 6`), eliminating refractive caustic noise and preserving our 2.5–3× Cycles interior speedup.
- **Closed Solid Concrete Boulders (S13):** Concrete breach chunks use watertight, high-res flat-faceted dark-grey fractured masonry (`albedo 0.022–0.118`, `Roughness = 0.92`, `use_smooth = False`) sharing 4–6 instanced mesh datablocks — NEVER flat bright cream cut-face cardboard wedges or open photogrammetry shells.
- **Zero Floating Actors & Strict Faction Purity:** Heavy actors (`Zombie_Brute`) stay locked to planted-foot contact phases on `Z = 0.000 m` (never double-foot mid-air stride frames), and all hero/enemy poses pass the zero-render `audit_pose_3d` gate from `rig_ctrl_v2.py` (`0` sub-floor boots/hands, `0` arm-leg clips, `0` prop OBB clips) before baking cloth. Faction purity remains absolute: `S04/S07/S08/S10` = 100% Purge Corps; `S06/S11` = 100% Biological Infected; `S12` = 3-way combat only.

### 1.3 Installed Blender 5.3.1 Physics & Rigging Extensions Available

| Extension (`bl_ext.user_default.*`) | Role in FALSE POSITIVE Physics Pipeline |
| :--- | :--- |
| `cell_fracture` | Pre-fracturing custom glass panes (S04/S08) or concrete masonry slabs (S13) into watertight Voronoi convex cells before `ACTIVE` Rigid Body assignment. |
| `h_style_rbd_nodes` | Procedural Geometry-Nodes RBD fracture/constraint glue setups for complex secondary masonry breaks. |
| `clothdrop_reborn` | Rapid cloth settling/draping for floor garments, overturned bedsheets, and debris tarps. |
| `exea_jiggle` / `hair_bone_generator` | Fast spring-damper bone chains for secondary attachments (radio antennae, dogtags, pouches, Vance's fine hair fringe, Elena's optional hybrid ponytail root). |
| `camera_shakify` | Physically motivated aerodynamic rotor-wash buffeting (S01/S14), bullet impact jolt (S05), Brute heavy-stomp floor vibration (S11), and C4 shockwave camera trauma (S13). |
| `nk_auto_ik` + `dynamic_parent` + `rig_ctrl_v2.py` | Grounded foot-lock IK (`CTRL_IK_Foot_L/R`, `CTRL_Toe_Roll_L/R`), uncrossed shield/weapon hands (`CTRL_IK_Hand_L/R`), and `0.0 cm` hand-to-prop locks (Marcus vest drag S06, auto-injector S09, red morgue lever S10). |

---

## 2. Complete 15-Shot Physics Matrix (`S01`–`S15`, 60.00s / 1,440 Frames @ 24 fps)

| Shot | Timeline (Frames @ 24 fps) | Location / Faction Purity | Primary Rigid-Body & Ballistics | Cloth & Secondary Simulation | Force Fields (`WIND` / `TURBULENCE` / `FORCE`) | Static Colliders (`PASSIVE` + `COLLISION`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **S01** | `0.00–4.00s` (`96f`) | Exterior Helipad (UH-60M Hover) / Fireteam Crew | None (aircraft hover on `NurbsPath` `FOLLOW_PATH`; grounded boots on cabin deck). | Door Gunner & Crew Chief flight-suit hems (`tactical_cloth`) + M134 ammo belt / harness straps (`sling_strap`). | `add_uh60_rotor_downwash(strength=28.0, turb_strength=8.0)` under `UH60M_Root` rotor disc (`18–34 Hz` 4-blade pulse) + `camera_shakify` aero buffeting. | Helipad deck (`Z=0`), concrete barriers, UH-60 cabin floor (`PASSIVE kinematic`). |
| **S02** | `4.00–8.50s` (`108f`) | Ward 5 Corridor / 5 Heroes (No Combat) | None (1:1 Mixamo stride locked at `~1.45 m/s`, zero foot slide). | Talia Tyvek hood/hem (`tyvek_hazmat`), Elena ponytail (`hair_ponytail`) & CBRN tunic (`tactical_cloth`), Marcus/Jax/Leo weapon slings (`sling_strap`). | Gentle corridor HVAC draft (`WIND strength=0.8`, `noise=0.4`) so cloth never looks vacuum-dead. | `VFX_ShadowCatcher_Floor` (`Z=0`), Nurse Station desk/pillar proxy, bone `COLLISION` proxies on all 5 heroes. |
| **S03** | `8.50–12.50s` (`96f`) | Biometric Scanner + Lockdown CRT / Heroes | `Blast_Shutter_East` animated `PASSIVE` (`kinematic=True`) slamming shut at `8.86–9.06s` (`f9–f14`); ceiling dust flakes/plaster grains falling under `-9.81 m/s²`. | Subtle shock-ripple across Talia's Tyvek hood and Elena's ponytail at shutter slam impact (`f14–f24`). | Short shutter air-displacement `WIND` pulse (`strength=4.5` at `f13–f16`, decaying to `0.0` by `f22`). | `VFX_ShadowCatcher_Floor`, BioScanner archway, `Blast_Shutter_East` (`PASSIVE kinematic`). |
| **S04** | `12.50–16.50s` (`96f`) | Ward 5 Corridor / **100% Pure Purge Corps** | **Safety Glass Shatter (`12.52s`, `f2`):** `spawn_rigid_body_debris_burst(count=48, material_preset="glass", blast_strength=14.0, trigger_frame=2)` bouncing off nurse counter & floor.<br>**5.56mm Brass Casings:** `spawn_ejected_shell_physics(shell_type="556")` staggered across Purge rifle bursts (`f6–f88`), bouncing/clattering on wet tiles. | Dive-to-cover inertia on Elena's ponytail (`hair_ponytail`), Talia's Tyvek suit (`tyvek_hazmat`), and hero tactical slings (`sling_strap`). | Radial glass-breach `FORCE` impulse (`trigger_frame=2..4`) oriented outward from observation window toward corridor center. | `VFX_ShadowCatcher_Floor` (`friction=0.65`, `bounciness=0.18`), Nurse Station counter, hazard pillars, Purge Riot Shields (`PASSIVE kinematic`). |
| **S05** | `16.50–19.50s` (`72f`) | Cover Hall / Marcus Hit (Knockdown) | **Gravity Knockdown + Floor Friction:** Marcus plate-carrier bullet strike (`16.64s`, `f4`) -> spall/kevlar dust specks (`ACTIVE` micro-debris) + body drop under `-9.81 m/s²` onto wet tile (`friction=0.65`) with realistic heel/back slide deceleration; dropped M4A1 clatter/tether tension on sling. | Marcus tactical jacket hem/collar (`tactical_cloth`) + M4A1 two-point rifle sling (`sling_strap`) whipping across floor on impact (`quality=10`). | Micro directional impact `FORCE` puff at chestplate strike (`f4–f5`) + `camera_shakify` violent handheld whip jolt. | `VFX_ShadowCatcher_Floor` (`friction=0.65`), overturned steel gurney, corridor walls, Marcus direct body collider (`thickness_outer=0.012`). |
| **S06** | `19.50–23.50s` (`96f`) | Cover Hall / **100% Pure Biological Infected** | **Gravity Drag Physics:** Fallen Marcus pelvis sagged to floor (`Z≈0.14–0.22 m`), heels/boots dragging flush on `Z=0.000 m` under gravity & floor friction while Jax lifts only upper torso `25–35°` via `CTRL_IK_Hand_L` on Marcus's `Spine2` vest strap.<br>**12ga Shotgun Hulls:** `spawn_ejected_shell_physics(shell_type="12ga")` from Jax's Benelli M4 (`f18, f42, f68`) spinning right-upward and bouncing across wet tiles. | **Infected Cloth:** Shredded teal hospital gowns on Sprinters (`tattered_gown`) & torn Quarantine Police jackets on Shamblers (`tactical_cloth`); Jax's C4 satchel strap (`sling_strap`); dragged Marcus jacket folds (`tactical_cloth`). | Subtle corridor draft (`WIND strength=1.2`); muzzle-blast air micro-pulse near Jax's barrel. | `VFX_ShadowCatcher_Floor` (`friction=0.65`, `bounciness=0.15`), cover gurney, corridor walls, bone `COLLISION` proxies on Jax, Marcus & foreground Infected. |
| **S07** | `23.50–27.50s` (`96f`) | Overhead HVAC Truss / **100% Pure Purge Corps** | **Compound Arrow Ballistics (`24.62s`, `f27`):** Carbon broadhead arrow released from `Z=2.85 m` catwalk along calibrated gravity-drop trajectory (`-9.81 m/s²`, `v0 ≈ 76 m/s` scaled cleanly to target range) -> kinetic impact knockback on Purge Trooper helmet/vest + dislodged visor shard/spark debris (`ACTIVE`). | Leo's tactical hood/collar (`tactical_cloth`) + bow sling / quiver strap (`sling_strap`) responding to overhead HVAC airflow; bowstring release snap (`Draw` shape key `1.0 → 0.0`). | Overhead HVAC duct exhaust `WIND` (`strength=2.2`, `noise=0.9`) blowing across catwalk truss. | `Leo_Catwalk_Truss` (`Z=2.85 m`, `PASSIVE` + `COLLISION`), HVAC duct housing, corridor floor below, Leo direct body collider. |
| **S08** | `27.50–31.50s` (`96f`) | Nurse Station Glass Breach / **100% Pure Purge Corps** | **Glass Breach (`28.22s/28.56s`, `f18/f26`):** `spawn_rigid_body_debris_burst(count=42, material_preset="glass", blast_strength=16.0, trigger_frame=18)` through `Triage_Glass_Side`; shards deflecting off `PASSIVE` Purge Riot Shield.<br>**12ga + 5.56mm Shells:** 2 red/brass 12ga Benelli M4 hulls (`f20`, `f28`) + Purge 5.56mm brass casings tumbling onto wet tiles. | **Elena Hero Cloth (`quality=10`):** Ponytail (`hair_ponytail`) whipping cleanly through vault (`0.00–0.68s`) & recoil snap; charcoal CBRN tunic hem (`tactical_cloth`) + shotgun sling (`sling_strap`). | Breach directional `FORCE` blast (`trigger_frame=18..20`, `26..28`) pushing glass shards downrange away from Elena. | `VFX_ShadowCatcher_Floor`, Nurse Station counter (vault contact surface), `Purge_Shield` ballistic shield (`PASSIVE kinematic`), Elena direct body collider (`thickness_outer=0.012`). |
| **S09** | `31.50–37.00s` (`132f`) | Cover Hall (50mm Close-Up) / Heroes + Downrange Purge | **9mm / 5.56mm Brass Casings:** Ejected MP5A3 9mm casings (`shell_type="9mm"`) & Marcus M4A1 5.56mm casings (`shell_type="556"`) bouncing behind steel gurney cover; discarded auto-injector cap (`ACTIVE` micro rigid body dropping onto wet tile at `f68`). | **Hero Close-Up Cloth (`quality=10`):** Talia's weathered Tyvek hazmat suit hood, collar & sleeves (`tyvek_hazmat`, crisp paper-like folds, strict `Pin_Cloth` on shoulders/collar/wrists so RightHand syringe stays `0.0 cm` unobstructed); Marcus jacket collar (`tactical_cloth`). | Subtle combat draft (`WIND strength=1.0`, `noise=0.6`) so hood edges breathe organically in 50mm close-up. | `VFX_ShadowCatcher_Floor`, overturned steel gurney (`PASSIVE` + `COLLISION` between heroes & Purge), Talia direct body collider (`thickness_outer=0.010`, `friction=4.5`). |
| **S10** | `37.00–42.50s` (`132f`) | Morgue Lever Hallway / **100% Pure Purge Corps** | Mechanical red cast-iron override lever (`PASSIVE kinematic`, `dynamic_parent` locked `0.0 cm` to Vance's curled fingers) throwing downward with lock-latch micro-vibration; loose corridor floor gravel/plaster settling. | Commander Vance's matte-charcoal tactical command collar/hem (`tactical_cloth`) & rifle sling (`sling_strap`); fine strand-hair micro-settling (`exea_jiggle` / Hair Curves). | Slow corridor smoke drift (`WIND strength=0.7`, `TURBULENCE strength=0.4`). | `VFX_ShadowCatcher_Floor`, morgue concrete doorframe/wall, red lever housing box, Vance direct body collider. |
| **S11** | `42.50–46.50s` (`96f`) | Morgue Doors Burst / **100% Pure Biological Infected** | **Steel Doors Burst (`f1–f11`):** Heavy morgue doors (`PASSIVE kinematic` swinging `0→95°`) slamming doorstops and knocking loose floor rubble/steel trays (`ACTIVE` Rigid Bodies).<br>**Brute Heavy Footsteps:** Grounded `Zombie_Brute` footfalls (`Z=0.000 m` planted contact phases ONLY!) firing floor-shock micro-impulses that rattle nearby floor debris & trays. | **Infected Horde Cloth:** Shredded teal hospital gowns on surging Sprinters (`tattered_gown`), torn police uniforms on Shamblers (`tactical_cloth`), and torn cracked-kevlar straps on `Zombie_Brute` (`sling_strap`). | Door-burst outward `WIND` gust (`strength=12.0`, `f2–f10`); Brute footfall vertical micro-`FORCE` pulses (`f22, f48, f74`) + `camera_shakify` heavy stomp shake. | `VFX_ShadowCatcher_Floor`, `VFX_S11_Holdout` leaning morgue doors & jambs (`PASSIVE` + `COLLISION`), overturned gurney rail, bone `COLLISION` proxies on horde. |
| **S12** | `46.50–50.50s` (`96f`) | Full 3D Ward 5 Arena / **3-Way Crossfire ONLY** | **Multi-Caliber Brass Rain:** Simultaneous 12ga red/brass hulls (Elena/Jax) + 5.56mm brass casings (Marcus/Purge) ricocheting across 360° Ward 5 tiles.<br>**Brute Debris Knockback:** `Zombie_Brute` charge transferring `ACTIVE` Rigid-Body knockback to overturned gurney trays, IV stands, and loose Purge helmet/shield debris. | Full-cast Cloth sim (`quality=6–8` w/ bone-capsule colliders for thermal efficiency): Talia `tyvek_hazmat`, Elena `hair_ponytail` + `tactical_cloth`, Infected `tattered_gown`, hero & Purge `sling_strap`. | Combat turbulence (`TURBULENCE strength=1.5`) + Brute impact radial knockback `FORCE` (`strength=14.0`, 3-frame pulse). | Full 3D Ward 5 floor (`Z=0`), all 4 hazard pillars, Nurse Station counter, steel gurneys, bone `COLLISION` proxies on all active actors. |
| **S13** | `50.50–54.00s` (`84f`) | C4 Concrete Breach Wall / 5 Staggered Heroes | **C4 Wall Fracture (`trigger_frame=18`, `t_loc≈0.75s`):** `spawn_rigid_body_debris_burst(count=48, material_preset="concrete", blast_strength=24.0, trigger_frame=18)` solid dark-grey faceted masonry boulders + 14 bent rebar shrapnel rods (`ACTIVE` Rigid Bodies, `mass=1.8–3.2 kg`) arcing under `-9.81 m/s²` and bouncing/settling down stairwell tiles strictly clear of all 5 heroes. | All 5 heroes animated (zero frozen statues): Talia `tyvek_hazmat`, Elena `hair_ponytail` + `tactical_cloth`, Jax/Marcus/Leo `sling_strap` whipping sharply backward from blast overpressure wave (`f18–f34`). | **Dual Blast Fields:** Radial `FORCE` impulse (`strength=24.0` raw multiplier -> calibrated Bullet impulse at `f18–f20`, `0.0` at `f21`) + outward overpressure `WIND` gust (`strength=22.0` at `f18–f22`, decaying to `2.0` by `f36`) + `TURBULENCE` dust swirl (`strength=5.0`). | `VFX_ShadowCatcher_Floor`, stairwell steps proxy, `VFX_S13_Holdout_Pillar` (`MORGUE / LEVEL B1` concrete column), corridor walls, hero bone `COLLISION` proxies. |
| **S14** | `54.00–57.50s` (`84f`) | Exterior Helipad Breakout / 5 Heroes + UH-60M | Scattered small concrete breach rubble pebbles (`ACTIVE`, `mass=0.15–0.45 kg`) skittering across wet helipad deck under intense rotor wash; heroes sprinting at exact `3.68–3.85 m/s` grounded Mixamo `Human_Run` speed. | **Hero Rotor-Wash Showcase (`quality=10`):** Talia Tyvek hood/suit (`tyvek_hazmat`), Elena ponytail (`hair_ponytail`) & CBRN tunic (`tactical_cloth`), Leo/Marcus/Jax weapon slings (`sling_strap`) streaming violently aft-downward in helicopter wash. | `add_uh60_rotor_downwash(center_loc=UH60M_Rotor, strength=32.0, turb_strength=10.0, frame_start=1, frame_end=84)` — sustained 4-blade pulsed downwash + ground-effect vortex turbulence + `camera_shakify`. | Helipad wet deck (`Z=0`), `S14_Hospital_Breach_Portal` wall, `S14_Breach_Barrier_*` concrete jersey barriers, direct/capsule body colliders on all 5 heroes. |
| **S15** | `57.50–60.00s` (`60f`) | Exterior Storm Silhouette -> Title Card | None (hero silhouette & UH-60M ascent silhouette framed cleanly for `FALSE POSITIVE` metallic end title at `57.50–60.00s`). | Residual billowing on hero silhouettes/straps (`tactical_cloth`, `sling_strap`, `hair_ponytail`) & rain/mist drift. | `add_uh60_rotor_downwash(strength=24.0, turb_strength=7.0, frame_start=1, frame_end=60)` tapering softly as UH-60M climbs. | Helipad deck (`Z=0`), rooftop parapet wall. |

---

## 3. Character Cloth & Body Collision Architecture

### 3.1 The Modifier Stack Order Law (Mandatory — Zero Exceptions)

Blender evaluates modifiers top-to-bottom on every substep. Placing `CLOTH` above `ARMATURE` forces the cloth solver to simulate on the frozen T-pose mesh and then applies skeletal skinning *afterward*, causing catastrophic stretched vertices, floating capes, and broken collisions.

**Exact Required Modifier Stack Order on Every Cloth Garment Mesh:**

```text
1. ARMATURE           (use_deform_preserve_volume = True — Dual Quaternion skinning)
2. CORRECTIVE_SMOOTH  (ONLY if explicitly rest-bound; NEVER unbound on decimated Meshy meshes!)
3. CLOTH              (Evaluates AFTER skeleton posing; reads Pin_Cloth weights from posed vertices)
4. SOLIDIFY / SUBSURF (OPTIONAL visual thickness/smoothing AFTER cloth — NEVER before Cloth!)
```

**Exact Required Modifier Stack Order on Every Character Body Collider Mesh:**

```text
1. ARMATURE           (use_deform_preserve_volume = True)
2. COLLISION          (Evaluates world-space animated skin/armor surface AFTER Armature deform)
```

`blender_physics_sim.add_cloth_sim(...)` and `add_character_body_collider(...)` automatically enforce this exact order using `mesh_obj.modifiers.move(cur_idx, target_idx)`.

### 3.2 Two-Tier Character Collision Strategy (Direct Mesh vs. Bone-Parented Proxy Capsules)

Choose the collider tier based on camera proximity and actor count:

1. **Tier A — Direct Character Body Collider (`add_character_body_collider`)**
   - **Use in:** Hero close-ups and tight action beats (`S05` Marcus, `S07` Leo, `S08` Elena, `S09` Talia, `S10` Vance, `S14` foreground heroes).
   - **Settings:** `thickness_outer = 0.012 m` (`0.010 m` for tight 50mm S09 close-up), `thickness_inner = 0.005 m`, `cloth_friction = 5.0`, `damping = 0.15`, `use_culling = True`, `use_normal = True`.
   - **Why:** Matches exact ballistic plate-carrier bevels, shoulders, and collar geometry so cloth drapes without visible air gaps in 1:1 4K motion-strip crops.

2. **Tier B — Lightweight Bone-Parented Proxy Capsules (`build_bone_collision_proxies`)**
   - **Use in:** Multi-actor and horde shots (`S02`, `S06`, `S11`, `S12`, `S13`) where colliding cloth against five 35k-poly characters + 8 Infected would multiply bake times by `10×` and snag cloth vertices inside micro-MOLLE crevices.
   - **Construction:** Auto-generates smooth low-poly capsule/cylinder primitives (`~12–16` radial segments, `~160` tris total per character), parented directly via **`BONE` parenting** (`proxy.parent = arm_obj`, `proxy.parent_type = 'BONE'`, `proxy.parent_bone = resolved_bone_name`) using suffix-safe Mixamo lookup (ignoring non-deforming `CTRL_IK_*` / `CTRL_Pole_*` / `CTRL_Toe_Roll_*` / `CTRL_Heel_Pivot_*` / `CTRL_Hand_Socket_*` control bones from `rig_ctrl_v2.py`!).
   - **Visibility:** `proxy.hide_render = True`, `proxy.visible_camera = False`, `proxy.visible_shadow = False`, `proxy.display_type = 'WIRE'` — zero Cycles BVH or shadow impact!

| Mixamo Bone Suffix | Proxy Name (`COL_Proxy_<Actor>_<Bone>`) | Capsule Radius (m) | Role |
| :--- | :--- | :--- | :--- |
| `Hips` | `COL_Proxy_*_Hips` | `0.155` | Pelvis & belt-line tunic/gown collision |
| `Spine` / `Spine1` | `COL_Proxy_*_Spine` | `0.145` | Waist / lower ribcage |
| `Spine2` | `COL_Proxy_*_Chest` | `0.175` | Ballistic plate carrier / chest armor firewall |
| `Head` | `COL_Proxy_*_Head` | `0.115` | Skull/helmet collider for Talia's Tyvek hood & Elena's ponytail |
| `LeftArm` / `RightArm` | `COL_Proxy_*_Arm_L/R` | `0.062` | Upper arm / bicep sleeve collider |
| `LeftForeArm` / `RightForeArm` | `COL_Proxy_*_ForeArm_L/R` | `0.050` | Forearm sleeve / gauntlet collider |
| `LeftUpLeg` / `RightUpLeg` | `COL_Proxy_*_Thigh_L/R` | `0.088` | Thigh collider for long coat hems & hospital gowns |
| `LeftLeg` / `RightLeg` | `COL_Proxy_*_Shin_L/R` | `0.064` | Calf/boot collider for long gown strips |

### 3.3 `Pin_Cloth` Vertex Group Authoring & Rigid-Gear Firewalls

A garment without a properly painted `Pin_Cloth` vertex group will either fall straight off the character onto `Z = 0` under `-9.81 m/s²` gravity or snap violently when the character sprints at `3.8 m/s`.

**Mandatory Weight Zones (`Pin_Cloth` bound to `cloth.settings.vertex_group_mass`):**

1. **Rigid Lock Zone (`weight = 1.00`):**
   - Neck collar seam, shoulder yoke, chest/back ballistic plate carrier (strictly enforcing the `.agents/LESSONS_LEARNED.md` Rigid-Gear Firewall — Kevlar armor, shoulder straps, waist belts, and MOLLE pouches NEVER flutter!), sleeve cuffs/wrists (so hands & weapon grips stay `0.0 cm` accurate), ponytail elastic hairband root, and weapon sling metal D-ring attachment loops.
2. **Smooth Feather Transition (`weight = 0.70 → 0.35 → 0.12`, 2–3 edge loops):**
   - Prevents razor-sharp stiffness discontinuities that cause dark crease pinch artifacts or spring-solver explosions during high-acceleration turns (S08 vault, S13 C4 shockwave).
3. **Free-Simulating Hero Zones (`weight = 0.00`):**
   - Talia's Tyvek hood brim, rear hood drape, lower jacket hem, and loose upper-arm bellows.
   - Elena's ponytail hair length (from 3 cm below elastic band to tip) and lower CBRN tunic hem below the utility belt.
   - Infected Sprinters' shredded hospital gown hems/strips and Shamblers' torn unbuttoned jacket flaps.
   - Mid-span loops of rifle/shotgun/bow slings (`sling_strap`).

### 3.4 Calibrated Physical Cloth Presets (`CLOTH_PRESETS` in `blender_physics_sim.py`)

All presets use `bending_model = 'ANGULAR'` (Blender's physically accurate angular-bending cloth model), `use_collision = True`, and `use_self_collision = True`:

| Preset Key | Cast Usage | Vertex Mass (kg) | Air Damping | Tension / Comp / Shear / Bend Stiffness | Tension / Comp / Shear / Bend Damping | Pin Stiff | Obj Dist / Self Dist (m) | Self Friction | Quality / Coll Qual |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tactical_cloth` | Elena CBRN tunic, Marcus/Vance collars, Shambler torn uniforms, UH-60 crew suits | `0.38` | `1.2` | `28 / 28 / 18 / 1.2` | `6.0 / 6.0 / 5.0 / 0.8` | `1.0` | `0.010 / 0.008` | `5.0` | `8 / 4` |
| `tyvek_hazmat` | Talia's Tyvek 400 hazmat suit & hood (crisp, light paper-like fold memory) | `0.14` | `1.8` | `42 / 36 / 24 / 2.4` | `8.0 / 8.0 / 6.0 / 1.4` | `1.0` | `0.010 / 0.008` | `3.0` | `8–10 / 5` |
| `tattered_gown` | Infected Sprinters' shredded lightweight teal cotton hospital gowns | `0.16` | `1.4` | `12 / 10 / 8 / 0.25` | `4.0 / 4.0 / 3.5 / 0.4` | `1.0` | `0.009 / 0.007` | `4.0` | `8 / 4` |
| `hair_ponytail` | Elena's bound ponytail strand mesh (springy, high damping, zero jitter) | `0.22` | `1.6` | `45 / 35 / 20 / 3.2` | `10.0 / 10.0 / 8.0 / 2.5` | `1.5` | `0.010 / 0.006` | `2.5` | `8–10 / 5` |
| `sling_strap` | Heavy nylon M4A1 / Benelli M4 / MP5A3 / Compound Bow slings & C4 satchel strap | `0.48` | `0.9` | `75 / 60 / 40 / 4.5` | `12.0 / 12.0 / 10.0 / 2.2` | `2.0` | `0.010 / 0.008` | `6.0` | `8 / 4` |

### 3.5 Anti-Explosion & Stability Rules (Zero-Glitch Cloth Checklist)

1. **Minimum Rest-Frame Clearance:** On `frame_start`, cloth vertices MUST sit at least `distance_min + thickness_outer` (`≥ 2.0 cm`) outside the body collider mesh. Starting inside a collider traps vertices behind normals and explodes on Frame 2.
2. **Impulse Clamping:** Always set `collision_settings.impulse_clamp = 0.5–0.8` and `self_impulse_clamp = 0.5` so sudden bone snaps (e.g., S05 bullet knockdown or S08 vault kick) never inject infinite corrective impulse into a single vertex.
3. **12-Frame Pre-Roll for Mid-Action Starts:** For shots opening mid-sprint (`S14`) or mid-crouch (`S09`), set simulation cache `frame_start = -11` (12 frames before render Frame 1) ramping character velocity from rest to shot pose, while rendering `[1 .. N]`.
4. **Apply Non-Uniform Scale:** Ensure `obj.scale == (1.0, 1.0, 1.0)` on cloth and collider objects before baking; non-uniform scale distorts Bullet collision margins and cloth rest edge lengths.

---

## 4. Deterministic Bake-to-Disk-Before-Cycles Workflow

Rendering unbaked physics directly in Cycles (especially when jumping to contact frames like `t = 1.65s`, rendering motion strips at `t = 0.50s / 2.00s / 3.50s`, or splitting frame ranges across headless CPU/GPU jobs) causes **catastrophic non-deterministic glitches**: cloth snaps back to rest pose, rigid-body debris freezes mid-air, or shells teleport between frames.

### 4.1 Mandatory 7-Step Pre-Render Bake Protocol

```python
import bpy
import blender_physics_sim as phys

# 1. Configure locked scene physics standards (24 fps, -9.81 m/s^2, 10 substeps, 20 solver iters)
phys.setup_scene_physics(fps=24, frame_start=1, frame_end=96, substeps=10)

# 2. Register static colliders (shadow-catcher floor, walls, Holdout masks, cover gurneys)
phys.register_static_collider(bpy.data.objects["VFX_ShadowCatcher_Floor"], friction=0.65, bounciness=0.15)

# 3. Register character colliders (direct mesh OR lightweight bone capsules) & cloth garments
phys.add_character_body_collider(bpy.data.objects["Hero_Talia_Body"], thickness_outer=0.012, friction=5.0)
phys.add_cloth_sim(bpy.data.objects["Hero_Talia_Tyvek"], preset="tyvek_hazmat", pin_group="Pin_Cloth", quality=10)

# 4. Spawn shot-specific force fields, debris bursts, and ejected shells
#    (e.g., S13 C4 concrete burst / S08 glass shatter + 12ga shells / S14 UH-60 downwash)

# 5. SAVE .blend to disk FIRST — mandatory in Blender 5.3.1 so `use_disk_cache = True`
#    writes deterministic `.bphys` frames into `blendcache_<filename>/` next to the .blend!
bpy.ops.wm.save_as_mainfile(filepath="/path/to/shot_S13_baked.blend")

# 6. Free stale caches, synchronize all PointCache frame ranges, and bake EVERYTHING deterministically
status = phys.bake_all_physics_caches(frame_start=1, frame_end=84, use_disk_cache=True)
assert status["all_baked"], f"Physics bake incomplete: {status}"

# 7. Save the baked .blend (locking PointCache pointers + disk cache flags) BEFORE launching Cycles!
bpy.ops.wm.save_as_mainfile(filepath="/path/to/shot_S13_baked.blend")
```

### 4.2 Hard Verification Rules Before Launching Cycles

1. **Zero In-Loop Re-Simulation:** Per-frame render scripts (`render_step*.py` / `render_interior_shots.py` / `render_exterior_shots.py`) MUST load the pre-baked `.blend` + sidecar `blendcache_<name>/` folder and MUST NEVER invoke `ptcache.free_bake_all()` or `ptcache.bake_all()` inside the frame loop.
2. **Disk Cache Persistence:** Confirm `blendcache_<shot>/` contains one `.bphys` file per simulated frame per PointCache (`is_baked == True` on `scene.rigidbody_world.point_cache` and every `CLOTH` modifier).
3. **Random-Access Frame Check:** Verify jumping directly to `frame_start`, `contact_frame`, `frame_end`, and back to `contact_frame` produces byte-identical vertex positions (guaranteed once `use_disk_cache = True` and `is_baked == True`).
4. **Zero-Render NaN & Ground-Penetration Sanity Gate:** Run `rig_ctrl_v2.audit_pose_3d(...)` on hero rigs and confirm zero evaluated cloth vertices contain `NaN`/`Inf` or sink below `Z = -0.015 m` before committing a 1080p Cycles batch.
5. **Thermal / Dual-Pass Rule:** Remember the lighting-pass invariant from `.agents/LESSONS_LEARNED.md` — bake physics ONCE per shot `.blend`, then render both `DAY` and `NIGHT` passes off the **exact same baked physics cache** so day and night 1080p cuts match frame-for-frame with zero duplicate simulation cost!
