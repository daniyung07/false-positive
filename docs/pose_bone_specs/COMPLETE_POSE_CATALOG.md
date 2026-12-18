# FALSE POSITIVE — Complete Character Poses, Rigging & Weapon Grip Catalog

> **Synced Live Google Doc (33 Embedded Visual Plates):** [FALSE POSITIVE — Complete Character Poses, Rigging & Weapon Grip Bible](https://docs.google.com/document/d/1PPauQIAmMjTJc4Rz1nHYT0Sq6ZYEaP8IEn_22k_Opx0/edit)  
> **Google Drive Hub:** [FALSE POSITIVE Root](https://drive.google.com/drive/folders/1UeMfk2ri23ZlOTG-YOHAI6WpRFyzPRN7) · [Character Rig & Height Hub](https://drive.google.com/drive/folders/1ThbE6oLUPOSd9BskHud0ukBpcOaDR5bL) · [Bone & Physics Specs (00–06)](https://drive.google.com/drive/folders/1bTbamYHwB06wJE2tSdeexKZ_gH2oXHJe)  
> **Version:** 2.2 Production Standard (`2026-12-17`) · **Scope:** 6 Playable Heroes (Unified 52-Bone GLBs), 9 Live Weapons (`WeaponGripSolver.ts`), 18 Blender Weapon Poses, 27 Action/Signature/Combat Poses (`Pose 00–27`), and 32 Baked AAA Clips (`anims_aaa_v2.glb`).

---

## 1. All 6 Playable Heroes — Unified 52-Bone T-Pose Armatures & Proportions

All six playable Fireteam Zero GLBs share one unified **52-bone Mixamo hierarchy** (`unify_all6_hero_rigs.py`) with 30 fingertip-accurate finger bones snapped dead-center inside each character's sculpted mesh, flat-soled tactical combat boots on `Z = 0.000 m` (zero stiletto heels), unit `(1, 1, 1)` root scale, and `skins === 1`.

| Hero & Callsign | Unified GLB | Bones | Height (GLB) | Hips Z (GLB/Cin) | Shldr ±X (Out) | Arm U+F (Max m) | Leg T+S (Max m) | Ankle Z | Wrist→Palm | Signature Loadout |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| #01 Sgt. Marcus "Zero" Cole | marcus_meshy_swat.glb | 52 (30 fingers) | 1.85 m (1.852 m) | 0.967 / 0.998 | 0.191 (0.255) | 0.287 + 0.288 (0.575) | 0.432 + 0.405 (0.837) | 0.127 | 9.8 cm | M4A1 SOPMOD / Vector .45 |
| #02 Elena "Sentry" Vance | elena_breacher.glb | 52 (30 fingers) | 1.74 m (1.740 m) | 1.021 / 1.021 | 0.155 (0.205) | 0.237 + 0.231 (0.468) | 0.418 + 0.437 (0.855) | 0.119 | 9.4 cm | Benelli M4 Shotgun |
| #03 Leo "Ghost" Volkov | leo_scout.glb | 52 (30 fingers) | 1.82 m (1.820 m) | 0.976 / 0.965 | 0.185 (0.237) | 0.284 + 0.278 (0.562) | 0.426 + 0.398 (0.824) | 0.118 | 9.2 cm | Compound Bow + Arrows |
| #04 Dr. Talia "Doc" Lin | talia_hazmat.glb | 52 (30 fingers) | 1.68 m (1.680 m) | 0.909 / 0.906 | 0.166 (0.202) | 0.254 + 0.244 (0.498) | 0.388 + 0.368 (0.756) | 0.108 | 8.6 cm | Suppressed MP5A3 + Injector |
| #05 Jax "Rhino" Okafor | jax_eod.glb | 52 (30 fingers) | 1.88 m* (1.943 m) | 1.032 / 1.045 | 0.216 (0.300) | 0.302 + 0.304 (0.606) | 0.455 + 0.427 (0.882) | 0.136 | 10.6 cm | Heavy EOD Benelli M4 + C4 |
| #06 Dr. Clara "Catalyst" Reyes | clara_catalyst.glb | 52 (30 fingers) | 1.70 m (1.703 m) | 0.999 / 0.918 | 0.164 (0.201) | 0.260 + 0.252 (0.512) | 0.397 + 0.372 (0.769) | 0.109 | 8.6 cm | 9mm Pistol / Glock 17 + Crowbar |

*\*Jax Okafor's gameplay nominal stature is `1.88 m`; his EOD-9 helmet crown reaches `1.943 m` in `jax_eod.glb` (`1.950 m` on orthographic cinema rig sheets).*

### Universal Mixamo Local Axis & Pre-Bend Invariants
- **Suffix-Safe Lookup:** Always match bones by suffix (`name.endsWith('RightHand')`) because `GLTFLoader` strips `mixamorig:` colons.
- **Hand Orthonormal Basis (`LeftHand` & `RightHand`):** `+Y_hand` = `palmFwd` (wrist→knuckles), `+Z_hand` = `palmOut` / `palm_in` (palm normal), `+X_hand = Y × Z` (`-X` thumb side on LeftHand; `+X` thumb side on RightHand).
- **30-Bone Finger Axes:** `Index/Middle/Ring/Pinky 1–3` curl inward on local **`+X`** on BOTH hands. `Thumb1–3` curl palmward on local **`+X`** and oppose INWARD across the palm on **`-Z` (Left) / `+Z` (Right)**.
- **Foot & Toe Roll:** `CTRL_Toe_Roll_L/R` local **`+X`** bends toes UP parallel to `Z = 0.000 m` at any foot yaw (`-180°..+180°`).
- **Colinear IK Pre-Bend Seed:** `LeftForeArm +38° Z`, `RightForeArm -38° Z`, `LeftLeg/RightLeg -22° X` (prevents 180° elbow/knee singularity lock).
- **Real Viewport Audit Plates (Embedded in Google Doc Figures 1.1–1.8):** [Character Rig & Height Hub](https://drive.google.com/drive/folders/1ThbE6oLUPOSd9BskHud0ukBpcOaDR5bL)

---

## 2. All 6 Heroes — Weapon Poses & 30-Bone Finger Grip Sheets

Live Three.js weapon handling runs through closed-loop [`WeaponGripSolver.ts`](../../src/animation/WeaponGripSolver.ts):
- **Zero-Slip Palm Contact:** `wrist = grip - palmFwd * (palmLen * palmFwdRatio) - palmOut * palmThickness`
- **Live Shoulder-Pocket Buttpad Anchor:** Splits `readyFactor = isAiming ? 1.0 : max(0, 1 - sprintBlend * 0.85)` vs `adsFactor = isAiming ? 1.0 : 0.0`, seating the buttpad at `lerp(RightShoulder, MidShoulder, 0.22 + 0.14 * adsFactor)` and subtracting both `buttpadLocalZ` and `buttpadLocalY`.
- **Dynamic Compound Bow V-String:** 48-vertex watertight bowstring (`_vCamTop (0, 0.415, -0.088)`, `_vCamBot (0, -0.415, -0.088)`, `restNock (-0.015, 0.032, -0.115)` → full jaw draw `-0.56 m`) + sliding carbon arrow.

### 2.1 Live `WeaponGripSolver.ts` Local Coordinates & Telemetry (All 9 Weapons)

| Weapon | Hero | Mode | mainGripLocal (m) | auxGripLocal (m) | buttpad Z / Y (m) | Blade Yaw | Main Fingers | Aux Fingers | Live Audit (Pitch / Aux / DC) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M4A1 SOPMOD | Marcus | rifle_2h | [0.000, −0.052, −0.068] | [0.000, +0.024, +0.255] | −0.352 / +0.018 | −0.44 rad | rifle_main_right | forend_cup_left | 1.3° / 2.75 cm / 36 DC |
| Benelli M4 | Elena / Jax | rifle_2h | [0.000, −0.048, −0.082] | [0.000, +0.006, +0.260] | −0.388 / −0.025 | −0.46 rad | rifle_main_right | forend_cup_left | 1.2° / 2.27–4.68 cm / 38–49 DC |
| Compound Bow | Leo | bow_2h | [0.000, −0.020, +0.032] | [−0.015, +0.032, −0.115] | 0.000 / 0.000 | −1.00 rad | bow_riser_left | bow_string_draw_right | 4.4° / 3.56 cm / 51 DC |
| HK MP5A3 SMG | Talia | rifle_2h | [0.000, −0.042, −0.112] | [0.000, −0.038, +0.054] | −0.230 / +0.072 | −0.40 rad | rifle_main_right | foregrip_cclamp_left | 2.0° / 2.19 cm / 40 DC |
| Vector .45 SMG | Secondary | rifle_2h | [0.000, −0.050, −0.078] | [0.000, +0.020, +0.185] | −0.305 / +0.012 | −0.40 rad | rifle_main_right | forend_cup_left | Verified GLB spec |
| Remington 700 | Sniper | rifle_2h | [0.000, −0.022, −0.080] | [0.000, +0.006, +0.245] | −0.375 / −0.048 | −0.46 rad | rifle_main_right | forend_cup_left | Verified GLB spec |
| 9mm Tactical Pistol | Clara | pistol_2h | [0.000, −0.024, −0.018] | [+0.014, −0.028, −0.006] | −0.055 / 0.000 | −0.04 rad | pistol_main_right | pistol_thumbs_fwd_left | 7.6° / 2.98 cm / 40 DC |
| Suppressed Glock 17 | Clara (Sup) | pistol_2h | [0.000, −0.058, −0.012] | [+0.014, −0.062, +0.002] | −0.055 / 0.000 | −0.04 rad | pistol_main_right | pistol_thumbs_fwd_left | Verified GLB spec |
| Barbed Crowbar | Clara (Melee) | melee_1h | [0.000, +0.038, +0.160] | [0.000, 0.000, 0.000] | 0.000 / 0.000 | −0.18 rad | crowbar_fist_right | relaxed_open_left | 1H/2H melee ready |

### 2.2 Runtime 30-Bone Finger Curl Presets (Degrees)

| Preset ID | Index [1,2,3] | Middle [1,2,3] | Ring [1,2,3] | Pinky [1,2,3] | Thumb1 [X,Y,Z] & T2/T3 | Assigned Weapons & Tactical Usage |
| --- | --- | --- | --- | --- | --- | --- |
| rifle_main_right | [12, 12, 6]° | [64, 82, 54]° | [68, 84, 56]° | [70, 82, 54]° | [16, −12, +26]° \| 16° / 10° | M4A1, Benelli M4, MP5A3, Vector, R700 trigger hand |
| pistol_main_right | [8, 8, 4]° | [68, 84, 56]° | [72, 86, 56]° | [74, 84, 54]° | [10, −16, +20]° \| 8° / 4° | Clara high-tang pistol master grip + indexed finger |
| foregrip_cclamp_left | [56, 70, 46]° | [62, 76, 50]° | [64, 76, 50]° | [62, 72, 46]° | [12, +14, −18]° \| 12° / 6° | MP5A3 vertical foregrip & angled C-clamp support |
| forend_cup_left | [48, 60, 40]° | [52, 64, 42]° | [52, 64, 42]° | [48, 58, 38]° | [10, +12, −14]° \| 10° / 6° | M4A1, Benelli M4, Vector .45, R700 under-handguard cup |
| pistol_thumbs_fwd_left | [62, 76, 50]° | [66, 80, 54]° | [68, 80, 54]° | [66, 76, 50]° | [−4, +18, −8]° \| 4° / 2° | Clara 2H pistol thumbs-forward left knuckle wrap |
| bow_riser_left | [46, 60, 38]° | [52, 64, 42]° | [54, 66, 42]° | [52, 62, 40]° | [6, +8, −10]° \| 10° / 6° | Leo Compound Bow left riser grip (THUMB STRAIGHT UP +Y) |
| bow_string_draw_right | [44, 78, 58]° | [46, 80, 60]° | [48, 78, 58]° | [68, 76, 50]° | [24, −10, +34]° \| 26° / 14° | Leo 3-finger Mediterranean bowstring hook at jawline |
| bow_ready_right | [34, 48, 32]° | [38, 52, 34]° | [42, 54, 34]° | [46, 54, 34]° | [16, −8, +22]° \| 16° / 8° | Leo low-ready bow carry with fingers resting on nock |
| crowbar_fist_right | [72, 86, 58]° | [76, 88, 60]° | [78, 86, 58]° | [76, 84, 56]° | [26, −14, +40]° \| 30° / 16° | Clara barbed crowbar melee fist & frag grenade windup |
| relaxed_open_left | [22, 26, 16]° | [26, 30, 18]° | [30, 34, 20]° | [34, 38, 22]° | [10, +8, −10]° \| 10° / 6° | Holstered sprint runner hands, off-hand balance & release |

### 2.3 Blender 18-Pose Hero Weapon Matrix (Poses 25–27 | See [`05_All6_Hero_Weapon_Poses_25_27.md`](./05_All6_Hero_Weapon_Poses_25_27.md))

| Hero | Weapon | Pose 25 — Sprint / Mobility | Pose 26 — ADS Aim / Fire / Draw | Pose 27 — Reload / Tactical Specialty |
| --- | --- | --- | --- | --- |
| #01 Marcus (1.85 m) | M4A1 SOPMOD | Pose 25: 2H M4A1 Sprint Carry (muzzle −29° down-right, trailing toe +40°) | Pose 26: 2H M4A1 ADS Fire (horizontal 0°, cheek weld −8° roll, buttpad 3.5 cm) | Pose 27: Chest-Pouch Mag Reload (empty magwell, fresh STANAG + tumbling drop) |
| #02 Elena (1.74 m) | Benelli M4 | Pose 25: 2H Benelli M4 Sprint Carry (forend cup + trigger grip, toe +32°) | Pose 26: Benelli M4 Push-Pull ADS (squared recoil stance, flat boots 0.119 m) | Pose 27: 12ga Port Shell Reload (LH pinch_shell_injector into loading port) |
| #03 Leo (1.82 m) | Compound Bow | Pose 25: 1H Bow Sprint + Arrow Ready (LH riser thumb-up, RH pinches arrow) | Pose 26: Compound Bow Full Draw (28" jaw anchor, 3-finger Mediterranean hook) | Pose 27: Back-Quiver Arrow Draw & Re-Nock (RH over shoulder extracting arrow) |
| #04 Talia (1.68 m) | MP5A3 + Injector | Pose 25: 1H MP5A3 Sprint + Med Case (RH weapon safe, LH relaxed carry) | Pose 26: 2H Suppressed MP5A3 ADS (compact CQB weld, forend cup ahead of mag) | Pose 27: MP5A3 Mag Swap / HK Slap (+ Trauma Auto-Injector triage variant) |
| #05 Jax (1.95/1.88 m) | Heavy Benelli + C4 | Pose 25: 2H Heavy EOD Sprint (wide armored stride, trailing toe +34°) | Pose 26: Heavy Breacher ADS Fire (bulky EOD pauldron clearance, flat boots) | Pose 27: 1H Braced Cover Fire + Shell / M112 C4 Brick Wall-Plant Grab |
| #06 Clara (1.70 m) | Glock 17 + Crowbar | Pose 25: 1H Pistol Sprint + Crowbar (RH Glock 17, LH crowbar lever_pull) | Pose 26: 2H Modern Pistol ADS (thumbs-forward support wrap, yaw +108°) | Pose 27: 2H Barbed Crowbar Diagonal Melee Cleave (dual lever_pull power grip) |

---

## 3. Complete 27 Core Action, Signature Survival & Combat Poses (`Pose 00–27`)

Canonical specs live in [`01_Core_Action_Poses_01_06.md`](./01_Core_Action_Poses_01_06.md), [`02_Core_Action_Poses_07_12.md`](./02_Core_Action_Poses_07_12.md), [`03_FP_Signature_Poses_13_18.md`](./03_FP_Signature_Poses_13_18.md), [`04_FP_Signature_Poses_19_24.md`](./04_FP_Signature_Poses_19_24.md), and [`05_All6_Hero_Weapon_Poses_25_27.md`](./05_All6_Hero_Weapon_Poses_25_27.md) (42 validated JSON blocks total).

| ID | Pose Title | Category | Stance H | Hips Z | Hips Rot (XYZ) | Spine Bend | Toe Roll L/R | Hand Grips L/R | Key Biomechanical & Narrative Spec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 00 | Unified 52-Bone T-Pose | Bind / Ref | 1.850 m | 0.967 m | [0, 0, 0]° | [0, 0, 0]° | 0° / 0° | open_flat / open_flat | Zero-twist rest pose; origin (0,0,0), flat soles Z=0.000 m, open 30-bone palms |
| 01 | Tactical Idle | Core Loco | 1.82 m | 0.970 m | [+3, 0, −4]° | [+4, 0, +4]° | 0° / 0° | grip / grip | Alert ready stance; soft unlocked knees (148°), flat combat boots |
| 02 | Tactical Run | Core Loco | 1.79 m | 0.922 m | [+11, 0, +8]° | [+8, 0, −12]° | +30° / 0° | fist / fist | Forward combat jog; trailing left push-off (+30° toe roll), lead right strike |
| 03 | Tactical Sprint | Core Loco | 1.71 m | 0.892 m | [+16, 0, −10]° | [+16, 0, +14]° | 0° / +24° | fist / fist | Aggressive 32° combined forward drive; high knee lift (0.295 m), rapid counter-swing |
| 04 | Combat Slide (Figure-4) | Mobility | 1.08 m | 0.245 m | [−24, +9, +8]° | [−10, +3, −10]° | 0° / 0° | flat_push / fist | Low figure-4 evasive slide; left boot extended forward (−0.775 m), palm ground brace |
| 05 | Tactical Crouch | Stealth / Cover | 1.16 m (1.08 m live) | 0.470 m | [+34, 0, +10]° | [+20, 0, −10]° | +42° / 0° | grip / grip | Combat half-kneel crouch; trailing ball-of-foot +42° toe roll, Rapier 1.08 m capsule |
| 06 | Evasive Dodge Roll | Mobility | 0.77 m | 0.625 m | [+88, −10, 0]° | [+58, −6, 0]° | 0° / 0° | flat_push / flat_push | Tucked diagonal shoulder roll; chin tucked, hands braced on floor (Z ≥ 0.055 m) |
| 07 | Barrier Vault / Mantle | Traversal | 1.85 m (peak) | 1.175 m | [+28, +18, +8]° | [+22, +12, −8]° | 0° / 0° | flat_push / fist | Mid-mantle over 1.00 m barrier; left palm planted flat on top edge, legs tucked clear |
| 08 | Cover Wall-Lean Peek | Cover | 1.74 m | 0.910 m | [+8, +8, +10]° | [+10, +20, +8]° | 0° / 0° | grip / grip | Lateral torso lean (+20° roll) around hard cover edge; feet anchored safely behind cover |
| 09 | Heavy CQB Melee Wind-Up | Combat | 1.95 m | 0.900 m | [+4, 0, −6]° | [−4, 0, −2]° | 0° / +10° | fist / fist | Overhead two-hand heavy smash wind-up; weight loaded on rear right ball (+10° toe) |
| 10 | Combat ADS Aim / Fire | Combat | 1.78 m | 0.905 m | [+6, 0, +24]° | [+10, 0, +6]° | 0° / 0° | cup / grip | Bladed CQB shooting triangle; knees soft (145°), head aligned cleanly down sightline |
| 11 | Kneeling Field Heal | Survival | 1.10 m | 0.475 m | [+24, 0, −6]° | [+30, 0, −4]° | 0° / +56° | cup / pinch | Deep triage kneel over medkit/ally; right rear foot flexed +56° toe roll, pinch injector |
| 12 | Belly-Flat Prone Crawl | Stealth | 0.53 m (0.48 m live) | 0.145 m | [+88, 0, −4]° | [−4, 0, +4]° | 0° / 0° | flat_push / flat_push | Ultra-low 0.48 m crawl; DQ crotch firewall active, elbows & palms grounded ≥ 0.000 m |
| 13 | Squadmate Drag & Cover | FP Story | 1.51 m | 0.620 m | [+8, −2, −12]° | [−3, +2, −2]° | 0° / 0° | fist / grip | Low backward traction stance hauling downed teammate's vest strap while covering lane |
| 14 | Knockdown & Floor Scramble | FP Story | 0.96 m | 0.210 m | [−24, +16, −14]° | [−14, +12, +6]° | 0° / 0° | flat_push / open | Blast knockdown recovery; left hand braced behind hip, right defensive guard raised |
| 15 | Rafter Bow Full Draw | FP Story | 1.70 m (on beam) | 0.820 m | [+10, 0, +4]° | [+2, 0, +4]° | 0° / 0° | fist / bow_draw | Elevated I-beam overwatch crouch (feet Z=0.427 m); broadside bow full draw aimed down |
| 16 | C4 Breach Wall-Plant | FP Story | 1.28 m | 0.550 m | [+26, 0, −72]° | [+6, −18, −4]° | +42° / 0° | cup / pinch | Half-kneeling bulkhead demolition plant; both hands pressing M112 C4 flush to wall |
| 17 | Heavy Bulkhead Lever Pull | FP Story | 1.76 m | 0.890 m | [−4, +5, −22]° | [−5, +5, −8]° | 0° / 0° | fist / fist | Counterweight lean-back pulling Ward 5 / Cold Vault emergency lockdown override lever |
| 18 | Bio-Scanner Ambush Recoil | FP Story | 1.78 m | 0.890 m | [−4, 0, −10]° | [−6, +2, +6]° | 0° / 0° | open / open | Startled defensive flinch / step-back on false-positive scanner alarm or sudden ambush |
| 19 | Railcar Door Pry / Breach | FP Story | 1.56 m | 0.750 m | [−6, 0, −55]° | [−8, +13, −16]° | 0° / 0° | lever_pull / lever_pull | Sector 7 Car-07 breach; low braced torso leveraging barbed crowbar inside door seam |
| 20 | Flare / Grenade Throw | Combat | 1.72 m | 0.875 m | [+6, −3, +18]° | [−5, −6, −28]° | 0° / +12° | open / fist | Overhand tactical throw windup (Frag / Smoke / Flare); opposite arm aims trajectory |
| 21 | Infected Grapple Shove | Combat | 1.63 m | 0.820 m | [+12, 0, −48]° | [+8, −10, −8]° | +12° / 0° | flat_push / flat_push | Explosive dual-palm chest shove breaking infected grapple; rear foot driving forward |
| 22 | FP-01 Cryo-Case Carry | FP Story | 1.66 m | 0.827 m | [+6, +2, −4]° | [+6, +9, 0]° | 0° / +14° | grip / relaxed | Asymmetric weighted carry of FP-01 viral sample cryo-case with +9° spine counter-tilt |
| 23 | Low-Cover Duck & Brace | Cover | 1.06 m | 0.420 m | [+26, 0, −52]° | [+20, −26, 0]° | 0° / 0° | fist / grip | Deep <1.00 m gurney/barrier tuck under heavy Purge Corps rifle suppression fire |
| 24 | Tactical Supply Scavenge | Survival | 1.08 m | 0.445 m | [+25, 0, −14]° | [+34, −8, −6]° | 0° / +50° | open / pinch | Eyes-up kneeling loot/intel grab from military crate; rear right boot +50° toe flex |
| 25 | Weapon Sprint Carry (6×) | Weapon | 1.80 m | 0.928 m | [+14, 0, +24]° | [+4, 0, −6]° | 0° / +40° | hero-specific | Muzzle-safe high/low sprint carry across all 6 hero signature weapons (6 variants) |
| 26 | Weapon ADS Aim / Draw (6×) | Weapon | 1.81 m | 0.928 m | [+8, 0, +32]° | [+7, 0, −10]° | 0° / 0° | hero-specific | Precision ADS cheek-weld / 28" bow full draw / 2H pistol sight picture (6 variants) |
| 27 | Weapon Reload / Specialty (6×) | Weapon | 1.81 m | 0.940 m | [+6, 0, +26]° | [+5, 0, −6]° | 0° / 0° | hero-specific | Mag pouch reload, 12ga shell load, quiver draw, HK slap, C4 brace, 2H crowbar cleave |

### Automated Biomechanical Pre-Render Gate (`rig_ctrl_v2.audit_pose_3d`)
- `boot_z_min >= -8 mm`, `hand_z_min >= -8 mm` (zero submerged boots/hands)
- `arm_leg_min_m >= 8.8 cm` standard (`>= 5.2 cm` for Pose 06 Roll & Pose 23 Deep Duck)
- Prop OBB penetration `<= 1.2 cm`, 2-bone IK solve error `<= 0.5 cm`, elbows `55°–155°`, standing knees `135°–155°`

---

## 4. In-Game 32-Clip AAA Animation Library (`anims_aaa_v2.glb`) & Live Physics/IK Rules

All 32 clips live in `public/assets/anims/anims_aaa_v2.glb` (16 `*_rifle_2h` + 16 `*_bow_2h`, 57 channels each), supplemented by 18 infected/mutant fallback clips in `mixamo_anims_shared.glb`.

| Clip # | Clip Name (Rifle / Bow Pair) | Duration | Ch. | Layer Ownership | Loop Mode | Runtime Role & Blending Notes |
| --- | --- | --- | --- | --- | --- | --- |
| 01 / 17 | Idle_rifle_2h / Idle_bow_2h | 2.00 s | 57 | Lower + Upper | LoopRepeat | Breathing tactical ready idle; lower drives stance, upper overridden by WeaponGripSolver |
| 02 / 18 | Walk_rifle_2h / Walk_bow_2h | 1.00 s | 57 | Lower + Upper | LoopRepeat | Phase-synced tactical walk cycle (2 steps/cycle); blends smoothly with Idle/Run |
| 03 / 19 | Run_rifle_2h / Run_bow_2h | 0.73 s | 57 | Lower + Upper | LoopRepeat | Combat run stride; drives FootPhaseTracker plant weights & GroundFootIK |
| 04 / 20 | Sprint_Carry_rifle_2h / _bow_2h | 0.60 s | 57 | Lower + Upper | LoopRepeat | High-tempo muzzle-safe sprint; switches to relaxed runner arms when holstered |
| 05 / 21 | RunStop_L_rifle_2h / _bow_2h | 0.73 s | 57 | Lower One-Shot | LoopOnce | Left-foot braking plant (−14° lean-back, −15 cm hip drop, heel dig Z=0.000 m) |
| 06 / 22 | RunStop_R_rifle_2h / _bow_2h | 0.73 s | 57 | Lower One-Shot | LoopOnce | Right-foot mirrored deceleration brake eliminating abrupt run-to-idle ice-skating |
| 07 / 23 | Turn_L_rifle_2h / _bow_2h | 0.60 s | 57 | Lower One-Shot | LoopOnce | 90° in-place left foot pivot when camera yaw diverges from pelvis forward |
| 08 / 24 | Turn_R_rifle_2h / _bow_2h | 0.60 s | 57 | Lower One-Shot | LoopOnce | 90° in-place right foot pivot synced with closed-loop Spine2/Head look-at |
| 09 / 25 | Crouch_Idle_rifle_2h / _bow_2h | 1.80 s | 57 | Lower + Upper | LoopRepeat | Low combat kneel (hips 0.514 m, head 1.08 m); zero ghost Human_Idle dilution |
| 10 / 26 | Crouch_Walk_rifle_2h / _bow_2h | 1.07 s | 57 | Lower + Upper | LoopRepeat | Low stealth creep stride (hips 0.547 m) matching Rapier 1.08 m crouch capsule |
| 11 / 27 | ADS_Hold_rifle_2h / _bow_2h | 1.60 s | 57 | Upper Overlay | LoopRepeat | Stabilized upper-body sight weld / full bow draw layered cleanly over moving legs |
| 12 / 28 | Fire_Recoil_rifle_2h / _bow_2h | 0.40 s | 57 | Upper One-Shot | LoopOnce | Sharp shoulder recoil kick + rapid recovery without interrupting lower stride |
| 13 / 29 | Reload_rifle_2h / _bow_2h | 1.60 s | 57 | Upper One-Shot | LoopOnce | Full upper-body mag swap / re-nock while lower body continues walking/running |
| 14 / 30 | Vault_rifle_2h / _bow_2h | 0.93 s | 57 | Full-Body One-Shot | LoopOnce | Obstacle/railing vault clearing Sector 7 parapets & sloped ramp side rails |
| 15 / 31 | HitReact_rifle_2h / _bow_2h | 0.53 s | 57 | Upper One-Shot | LoopOnce | Additive upper torso stagger flinch preserving player movement responsiveness |
| 16 / 32 | Death_rifle_2h / _bow_2h | 1.20 s | 57 | Full-Body Clamp | LoopOnce | Terminal collapse clamped on final frame; cleanly cleared on revive() via resumeAll() |

### Key Live Runtime Systems
1. **`LayeredAnimController` (`src/animation/LayeredAnimController.ts`):** WeakMap-cached upper/lower split; suppresses competing `legacyActions` every frame to prevent ghost `Human_Idle` crouch dilution; self-healing `resumeAll()` + `!act.isRunning()` recovery on cutscene restore & revive.
2. **`WeaponGripSolver` (`src/animation/WeaponGripSolver.ts`):** Closed-loop `Spine2`/`Head` yaw alignment, `buttpadLocalZ/Y` shoulder-pocket seating, `readyFactor`/`adsFactor` blending, dynamic 48-vert bow V-string, and 30-bone T-pose-relative finger curling.
3. **`GroundFootIK` (`src/animation/TwoBoneIK.ts`):** O(1) terrain height & central-difference slope normal solver for 17.2° Sektor-9 ramps, pelvis drop compensation, and `0.994 * (L1 + L2)` soft reach clamping.
4. **Holster Back-Sling (`H`):** Smooth `0.35 s` `holsterBlend` ramp (`0.04..0.48` shoulder reach, `> 0.48` reparents `weaponSocket` onto `Spine2`), granting `+22%` speed and `-25%` stamina drain with relaxed runner fists.
5. **Overhand Grenade Throw (`G` Frag / `B` Smoke):** `0.42 s` C1-smooth smoothstep curve (`0.00..0.40` windup → `0.40..0.78` whip release opening fingers at `0.52` → `0.78..1.00` recovery), working armed or holstered.
6. **Rapier3D Dynamic Capsules (`src/engine/PhysicsWorld.ts`):** Standing `1.82 m` (`halfHeight 0.55`, `radius 0.36`, `offsetY 0.91`) → Crouch `1.08 m` (`halfHeight 0.18`, `radius 0.36`, `offsetY 0.54`) → Prone `0.48 m` (`halfHeight 0.02`, `radius 0.22`, `offsetY 0.24`), protected by overhead `canStandUp()` raycasts.
7. **Offline Blender 5.3.1 Physics (`06_Blender_Physics_Gravity_Cloth_Collision_Spec.md`):** `-9.81 m/s²`, `24 fps / 240 Hz` Bullet rigid bodies, `ARMATURE -> CLOTH` with `Pin_Cloth = 1.0` rigid-gear firewall, UH-60M rotor downwash, deterministic bake-to-disk before Cycles.

---

## 5. Embedded Visual Plates Index (All 33 Plates in Google Doc)

| # | Figure Caption in Google Doc | Staged Plate Filename |
| --- | --- | --- |
| 01 | Figure 1.1 — Fireteam Zero Orthographic Metric Height & 54-Bone Rig Comparison (1.68 m – 1.95 m) | p1_0_all6_metric_tpose_blueprint.png |
| 02 | Figure 1.2 — Unified 52-Bone Blender OpenGL Solid + X-Ray Viewport Audit (All 6 Playable GLBs) | p1_1_all6_unified52_viewport_audit.png |
| 03 | Figure 1.3 — Hero #01 Sgt. Marcus "Zero" Cole (1.85 m): Front T-Pose, 15-Bone Finger Zoom & Side Profile | p1_2_marcus_3view_viewport_rig.png |
| 04 | Figure 1.4 — Hero #02 Elena "Sentry" Vance (1.74 m): Front T-Pose, 15-Bone Finger Zoom & Side Profile | p1_3_elena_3view_viewport_rig.png |
| 05 | Figure 1.5 — Hero #03 Leo "Ghost" Volkov (1.82 m): Front T-Pose, 15-Bone Finger Zoom & Side Profile | p1_4_leo_3view_viewport_rig.png |
| 06 | Figure 1.6 — Hero #04 Dr. Talia "Doc" Lin (1.68 m): Front T-Pose, 15-Bone Finger Zoom & Side Profile | p1_5_talia_3view_viewport_rig.png |
| 07 | Figure 1.7 — Hero #05 Jax "Rhino" Okafor (1.88 m / 1.943 m EOD Crown): Front T-Pose, Finger Zoom & Side Profile | p1_6_jax_3view_viewport_rig.png |
| 08 | Figure 1.8 — Hero #06 Dr. Clara "Catalyst" Reyes (1.70 m): Front T-Pose, Re-Built Open Finger Rig & Side Profile | p1_7_clara_3view_viewport_rig.png |
| 09 | Figure 2.1 — All 6 Heroes Weapon-Handling 54-Bone Blueprints (Poses 25 Sprint, 26 ADS & 27 Reload — 18 Poses) | p2_0_all6_weapon_blueprints_18poses.png |
| 10 | Figure 2.2 — Live Three.js WebGPU/WebGL2 WeaponGripSolver Master Proof (All 6 Heroes Unified 52-Bone) | p2_1_all6_live_weapon_poses_master.png |
| 11 | Figure 2.3 — Marcus M4A1 SOPMOD 3-Panel Weapon Grip Proof (Full Pose \| Right Trigger Hand \| Left Forend Hand) | p2_2_marcus_m4a1_3panel.png |
| 12 | Figure 2.4 — Elena Benelli M4 Shotgun 3-Panel Weapon Grip Proof (Full Pose \| Right Trigger Hand \| Left Forend Cup) | p2_3_elena_benelli_3panel.png |
| 13 | Figure 2.5 — Leo Compound Bow 3-Panel Weapon Grip Proof (Full Draw \| Left Riser Thumb-Up \| Right Jawline Hook) | p2_4_leo_bow_3panel.png |
| 14 | Figure 2.6 — Talia HK MP5A3 SMG 3-Panel Weapon Grip Proof (Full Pose \| Right Trigger Hand \| Left Support Hand) | p2_5_talia_mp5a3_3panel.png |
| 15 | Figure 2.7 — Jax Heavy EOD Benelli M4 3-Panel Weapon Grip Proof (Full Pose \| Right Trigger Hand \| Left Forend Cup) | p2_6_jax_benelli_eod_3panel.png |
| 16 | Figure 2.8 — Clara 9mm Tactical Pistol 3-Panel Weapon Grip Proof (Full Pose \| Right Master Grip \| Left Thumbs-Forward) | p2_7_clara_pistol_3panel.png |
| 17 | Figure 2.9 — Blender Studio High-Resolution Weapon & Finger Macro Proofs (Leo Bow V5, Talia MP5A3 & Jax EOD) | p2_8_studio_weapon_macro_triptych.png |
| 18 | Figure 3.1 — Core Tactical Action Poses 01–12 Orthographic 54-Bone Rig Blueprints | p3_0a_core_action_01_12_blueprints.png |
| 19 | Figure 3.2 — FALSE POSITIVE Signature Story & Survival Poses 13–24 Orthographic 54-Bone Rig Blueprints | p3_0b_signature_13_24_blueprints.png |
| 20 | Figure 3.3 — Marcus 4K Dual-View Renders: Poses 01–06 (Idle, Run, Sprint, Combat Slide, Tactical Crouch & Dodge Roll) | p3_1_marcus_poses_01_06.png |
| 21 | Figure 3.4 — Marcus 4K Dual-View Renders: Poses 07–12 (Barrier Vault, Wall Lean, Heavy Melee, ADS, Field Heal & Prone) | p3_2_marcus_poses_07_12.png |
| 22 | Figure 3.5 — Marcus 4K Dual-View Renders: Poses 13–18 (Squadmate Drag, Knockdown, Rafter Bow, C4 Plant, Lever & Recoil) | p3_3_marcus_poses_13_18.png |
| 23 | Figure 3.6 — Marcus 4K Dual-View Renders: Poses 19–24 (Door Pry, Throw, Grapple Shove, Cryo-Case, Duck & Scavenge) | p3_4_marcus_poses_19_24.png |
| 24 | Figure 3.7 — Marcus 4K Dual-View Renders: Weapon Poses 25–27 (M4A1 Sprint Carry, ADS Aim/Fire & Chest-Pouch Reload) | p3_5_marcus_poses_25_27.png |
| 25 | Figure 3.8 — Cross-Hero Retargeting Proof: Elena (1.74 m) Dual-View Poses 01–09 (Arm Ratio 0.815×) | p3_6_elena_poses_01_09.png |
| 26 | Figure 3.9 — Cross-Hero Retargeting Proof: Elena (1.74 m) Dual-View Poses 10–18 (Including DQ Prone Firewall) | p3_7_elena_poses_10_18.png |
| 27 | Figure 3.10 — Cross-Hero Retargeting Proof: Elena (1.74 m) Dual-View Poses 19–27 (Including Benelli M4 Suite) | p3_8_elena_poses_19_27.png |
| 28 | Figure 3.11 — Cross-Hero Retargeting Proof: Leo (1.82 m) Dual-View Poses 19–27 (Including Compound Bow Suite) | p3_9_leo_poses_19_27.png |
| 29 | Figure 4.1 — In-Game 32-Clip AAA Animation Library Bake Proof (anims_aaa_v2.glb: 32/32 PASS) | p4_1_32clip_aaa_bake_proof.png |
| 30 | Figure 4.2 — Live Crouch Verification: Nano Banana Bone Reference vs. Live Three.js Marcus Crouch (1.82 m → 1.08 m) | p4_2_crouch_ref_vs_live.png |
| 31 | Figure 4.3 — Live Traversal & Stance Verification: Parapet Vault, Ramp Rail Vault, Solid Pole Block & Crouch Walk | p4_3_vault_crouch_pole_verification.png |
| 32 | Figure 4.4 — Live Three.js Combat & GroundFootIK Proof (TPS Rifle IK, Bow Draw, 17.2° Ramp Foot IK & FPP Reload) | p4_4_live_threejs_footik_tps_fpp.png |
| 33 | Figure 4.5 — Live Tactical Action Poses: Spine2 Back-Sling Holster (+22% Speed) & Overhand Frag Grenade Throw | p4_5_live_holster_grenade_2panel.png |

### Linked Google Drive Archives
- **Illustrated Google Doc (This Bible):** [https://docs.google.com/document/d/1PPauQIAmMjTJc4Rz1nHYT0Sq6ZYEaP8IEn_22k_Opx0/edit](https://docs.google.com/document/d/1PPauQIAmMjTJc4Rz1nHYT0Sq6ZYEaP8IEn_22k_Opx0/edit)
- **FALSE POSITIVE Project Root:** [https://drive.google.com/drive/folders/1UeMfk2ri23ZlOTG-YOHAI6WpRFyzPRN7](https://drive.google.com/drive/folders/1UeMfk2ri23ZlOTG-YOHAI6WpRFyzPRN7)
- **Character Rig & Height Hub:** [https://drive.google.com/drive/folders/1ThbE6oLUPOSd9BskHud0ukBpcOaDR5bL](https://drive.google.com/drive/folders/1ThbE6oLUPOSd9BskHud0ukBpcOaDR5bL)
- **Pose Bone & Physics Specs (00–06):** [https://drive.google.com/drive/folders/1bTbamYHwB06wJE2tSdeexKZ_gH2oXHJe](https://drive.google.com/drive/folders/1bTbamYHwB06wJE2tSdeexKZ_gH2oXHJe)
- **All 6 Hero Weapon-Handling Rigs:** [https://drive.google.com/drive/folders/1GaeerQs1ChY1hAaBaMIs-Vddr4hl58q0](https://drive.google.com/drive/folders/1GaeerQs1ChY1hAaBaMIs-Vddr4hl58q0)
- **12 Core Action Poses (01–12):** [https://drive.google.com/drive/folders/1BN-orHBIczcGw8Ghjx1GkkOAbsNVW5FS](https://drive.google.com/drive/folders/1BN-orHBIczcGw8Ghjx1GkkOAbsNVW5FS)
- **12 Signature Poses (13–24):** [https://drive.google.com/drive/folders/1Ud7xCtKYbygT9e1BJQw_z5D9j1iDlwaw](https://drive.google.com/drive/folders/1Ud7xCtKYbygT9e1BJQw_z5D9j1iDlwaw)
- **Marcus 27 Dual-View Poses:** [https://drive.google.com/drive/folders/1WUB1KNrQ5DohXqgNIITMbJqWh-CK3sDW](https://drive.google.com/drive/folders/1WUB1KNrQ5DohXqgNIITMbJqWh-CK3sDW)
- **Elena 27 Dual-View Poses:** [https://drive.google.com/drive/folders/14bEsPwX9ogjBByl93G2EGGhO72lffiix](https://drive.google.com/drive/folders/14bEsPwX9ogjBByl93G2EGGhO72lffiix)
- **Purge Corps Rig Sheets:** [https://drive.google.com/drive/folders/1iWI7aYLi47_z_uUThbIGq6tGqtkrpZHL](https://drive.google.com/drive/folders/1iWI7aYLi47_z_uUThbIGq6tGqtkrpZHL)
- **Biological Infected Rig Sheets:** [https://drive.google.com/drive/folders/176gb04p5v-ApuYenUxqxoR6OTspIxNcO](https://drive.google.com/drive/folders/176gb04p5v-ApuYenUxqxoR6OTspIxNcO)
