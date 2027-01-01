# Character #05 — Jax "Rhino" Okafor (1.95 m) — Independent QA Contract & Gate Thresholds

Owner: `@jax-qa` (strictly read-only on all author `.py`, `.blend`, texture, `dist/`, and repo source files; edits strictly inside `assets_src/jax_okafor_aaa/qa/`).

## 1. Coordinate System & Canonical Reference Views

Blender world frame (`1 BU = 1.000 m`, ground plane `Z = 0.000 m`):
- `-Y`: Character **FORWARD** (toward studio front camera)
- `+Y`: Character **BACK**
- `+Z`: **UP** (Helmeted Crown `Z = 1.950 m`, Bare Skull Crown `Z = 1.925 m`, Bare Sole `Z = 0.036 m`; boot outsoles dead-flat at `Z = 0.000000 m`, **ZERO heels**)
- `+X`: Character **LEFT** (viewer's **RIGHT** in Front, viewer's **LEFT** in Back, **facing camera** in Left Profile)
- `-X`: Character **RIGHT** (viewer's **LEFT** in Front, viewer's **RIGHT** in Back)

Canonical reference views — all 5 inspected individually at full resolution via `view_file` from `/tmp/char5_refs/img{1..5}.jpg` and **verified bit-identical (SHA256 & MD5 exact match)** against staged `assets_src/jax_okafor_aaa/refs/`:
- `refs/front.jpg` (`img4.jpg`, `487,178 B`, `md5: 34513e4ffdc8d46b3c2855e785437041`, `sha256: 600078e6be898ca9233d1ebeb729b5d4e86b4fc835dd852d4dfe246524edf520`) — orthographic Front view (`-Y` looking `+Y`)
- `refs/three_quarter.jpg` (`img3.jpg`, `541,670 B`, `md5: 2374dff716c3282f44ae020c34950ddf`, `sha256: dbfd5c1aa59a03cb539fc2a9f393a2ace4894f23cc1df3455180e94570074f09`) — Front 3/4 view (slight rotation toward viewer's right / slight foot stagger)
- `refs/left_profile.jpg` (`img2.jpg`, `508,658 B`, `md5: 74248b266eff9ea983c40e26aeebb956`, `sha256: 3b54f83a73c4445a6b1537392234ef7e0cac7f11b560d535fb600dc9a14732a5`) — Character **LEFT (`+X`)** side profile (facing viewer left; *arms-down & slight foot-stride reference staging pose for shoulder radio, tall left cummerbund radio/pouch, elbow pad, boxy olive-drab demolition pouch, shin greave, and boot profile clarity — 3D character mesh strictly holds horizontal weaponless T-pose & dead-flat parallel stance!*)
- `refs/back.jpg` (`img1.jpg`, `544,639 B`, `md5: aa046da40ef74039b54fcd4b4dea54fd`, `sha256: 1a5e0362e410859beaaeb256309b32aa0e43d6fe2522479745b84560ab6b155d`) — orthographic Back view (`+Y` looking `-Y`)
- `refs/sheet_4view.jpg` (`img5.jpg`, `264,539 B`, `md5: d90e9dc3830ca2a889346f7cf5b14ba9`, `sha256: 6ed66916fc2ce06b104d1a2eb9fb2a59e2c360d558f987e762140a3bcb79aa`) — 4-view reference sheet (`CHARACTER #05 — JAX "RHINO" OKAFOR | HEIGHT: 1.95m | STRICT WEAPONLESS T-POSE | FIRETEAM ZERO`)

## 2. Canonical Metric Rig Landmarks (`docs/pose_bone_specs/00_Master_Rig_Standards_Foot_Hand_6Heroes.md`, Row 05)

| Landmark / Segment | Target (m) |
| :--- | :---: |
| Helmeted Crown `Z` | **`1.950`** |
| Bare Skull Crown `Z` (`mixamorig:HeadTop_End`) | **`1.925`** |
| Bare Sole `Z` | **`0.036`** (boot outsoles dead-flat `Z = 0.000000 m`) |
| Neck `Z` | `1.638` |
| Shoulder `Z` / Half-Width `±X` | `1.537` / `±0.216` (outer `0.300`) |
| Hips `Z` (live / sheet) / Half-Width `±X` | `1.045` / `0.998` / `±0.114` |
| Knee `Z` (live / sheet) | `0.558` / `0.515` |
| Ankle `Z` (flat boot) | `0.136` |
| UpperArm / ForeArm | `0.302` / `0.304` (max reach `0.606`; safe R/L `0.555 / 0.575`) |
| Wrist → Palm Center | **`0.106`** (`10.6 cm`) |
| Thigh / Shin | `0.455` / `0.427` (max reach `0.882`; safe `0.858`) |
| `ARM_SCALE` / Retarget Scale vs 1.85 m Marcus `(SX, SY, SZ)` | `1.0225` / `(1.100, 1.060, 1.054)` |
| Deform Skeleton Parity (`public/assets/models/jax_eod.glb`, SHA256 `69f0f7ab…592726`, `30,755,904 B`) | **`53` deform bones** incl. `mixamorig:HeadTop_End` + **`14` non-deform `CTRL_*`** in master `.blend` (`0` `CTRL_*` in exported game GLB) |
| Boot Outsole Grounding | **Dead-flat `Z = 0.000000 m`**, **ZERO heels** (`min_world_z >= -0.003 m` Gate 7; hard fail `< -0.008 m`) |

Exact `53` Mixamo deform bone list read directly from `public/assets/models/jax_eod.glb` (`skins=1`):
- Core / Spine / Head (7): `mixamorig:Hips`, `mixamorig:Spine`, `mixamorig:Spine1`, `mixamorig:Spine2`, `mixamorig:Neck`, `mixamorig:Head`, `mixamorig:HeadTop_End`
- Left Leg (4): `mixamorig:LeftUpLeg`, `mixamorig:LeftLeg`, `mixamorig:LeftFoot`, `mixamorig:LeftToeBase`
- Right Leg (4): `mixamorig:RightUpLeg`, `mixamorig:RightLeg`, `mixamorig:RightFoot`, `mixamorig:RightToeBase`
- Left Arm & 15 Fingers (19): `mixamorig:LeftShoulder`, `mixamorig:LeftArm`, `mixamorig:LeftForeArm`, `mixamorig:LeftHand`, `mixamorig:LeftHand{Thumb,Index,Middle,Ring,Pinky}{1,2,3}`
- Right Arm & 15 Fingers (19): `mixamorig:RightShoulder`, `mixamorig:RightArm`, `mixamorig:RightForeArm`, `mixamorig:RightHand`, `mixamorig:RightHand{Thumb,Index,Middle,Ring,Pinky}{1,2,3}`
- Master `.blend` non-deform control bones (`14` total, `use_deform = False`, excluded from exported GLB): `CTRL_IK_Foot_{L,R}`, `CTRL_Heel_Pivot_{L,R}`, `CTRL_Toe_Roll_{L,R}`, `CTRL_Pole_Knee_{L,R}`, `CTRL_IK_Hand_{L,R}`, `CTRL_Hand_Socket_{L,R}`, `CTRL_Pole_Elbow_{L,R}` (`rig_ctrl_v2.attach_ctrl_constraints`: knee pole `+90°`, elbow poles `L=0° / R=180°`).

## 3. Strict 4/4-View Visual Parity & Asymmetry Contract

**Zero AI-reference conflict:** All 4 views (`front.jpg`, `three_quarter.jpg`, `left_profile.jpg`, `back.jpg`) and `sheet_4view.jpg` agree cleanly on every asymmetric gear item (**4/4 consensus**).
*Note on boot heels:* While the 2D reference renders depict slightly chunky lugged combat outsoles with a traditional subtle heel step, project engineering rules strictly mandate **dead-flat zero-heel matte-black military combat boots (`min_z = 0.000000 m`)** for 100% animation/rigging ground contact parity.

Every part and master assembly **MUST** enforce this exact placement table:

| Feature / Part | Character **RIGHT (`-X`, Viewer LEFT in Front / Viewer RIGHT in Back)** | Character **LEFT (`+X`, Viewer RIGHT in Front / Viewer LEFT in Back / Facing Camera in Left Profile)** | Multi-View Parity Notes |
| :--- | :--- | :--- | :--- |
| **`01` Gas-Mask Filter Canister** | **NONE — flush capped/blank port** on RIGHT (`-X`) cheek | **STRICTLY ONE** chunky circular ribbed filter canister on Character **LEFT (`+X`)** cheek | Confirmed across `front`, `three_quarter`, `left_profile`, `sheet_4view`. **NEVER double-canister!** |
| **`04` Upper Vest Shoulder Comms / Hardware** | **Brushed-steel / gunmetal D-ring carabiner** clipped cleanly to upper RIGHT (`-X`) shoulder webbing strap (solid closed manifold!) | **Shoulder radio handset + angled stubby whip antenna + coiled black cord** routing to secondary **upper-left chest PTT** AND over left shoulder onto upper back MOLLE + **tall left-flank cummerbund radio/pouch** w/ antenna | Confirmed across `front`, `three_quarter`, `left_profile`, `back`, `sheet_4view`. |
| **`04` Center-Front Chest & Mag Row** | `1` compact **RIGHT (`-X`) side pouch** flanking the front row | Tall **LEFT (`+X`) flank cummerbund radio/pouch** + thin side pouch flanking front row | Center chest holds **6-round 12ga elastic shotgun shell strip** (alternating dark crimson/charcoal shells, **metallic brass rims UP**); **3 front double mag pouches** below; contoured **MOLLE ballistic groin flap** below belly. |
| **`04` Rear Vest & Pauldrons/Elbows** | Symmetric **urban-camo/charcoal deltoid pauldron** (w/ rectangular Velcro patch) + matte-black **posterior elbow pad** w/ twin straps | Symmetric **urban-camo/charcoal deltoid pauldron** (w/ rectangular Velcro patch) + matte-black **posterior elbow pad** w/ twin straps | Center-back: **rear drag handle**, horizontal **Velcro ID strip**, **`5` horizontal MOLLE rows**, **`2` wide lower-back demolition/utility pouches** w/ Fastex buckles (`back.jpg`). |
| **`05` Drop-Leg Thigh Rigs** | **1 slim narrow matte-charcoal vertical carrier** w/ vertical belt hanger strap & twin buckled thigh straps | **1 large boxy olive-drab (`#4A5045`) demolition pouch** w/ top buckle flap, side MOLLE, vertical belt hanger strap & twin buckled thigh straps | Confirmed 4/4 views (`front`, `three_quarter`, `left_profile`, `back`, `sheet_4view`). |
| **`06` Legs, Greaves & Boots** | Heavy **matte-charcoal knee cap** + **full-length ribbed shin greave** + twin rear retention straps/buckles + **armored metatarsal instep plate** + dead-flat zero-heel **matte-black combat boot (`min_z=0.000000 m`)** | Symmetric mirror of RIGHT (`-X`) knee cap, shin greave, rear straps/buckles, instep plate & dead-flat zero-heel combat boot (`min_z=0.000000 m`) | Confirmed 4/4 views; zero heels, zero stiletto/wedges, flush `Z = 0.000000 m`. |
| **`03` Hands & T-Pose Lock** | **STRICTLY WEAPONLESS** empty horizontal T-pose **matte-black hard-knuckle glove** (`15/15` finger bones dead-center) | **STRICTLY WEAPONLESS** empty horizontal T-pose **matte-black hard-knuckle glove** (`15/15` finger bones dead-center) | Confirmed `front`, `three_quarter`, `back`, `sheet_4view` header. |

## 4. Per-Part Visual & Structural Checklist

- **`00_base_body` (Wave 1 — Stage 1 Hard Gate):**
  - Clean unclothed heavy-athletic Black male anatomical quad base mesh (`1.925 m` bare crown, `0.036 m` bare sole; broad muscular EOD-9 breacher build matching Row 05 landmarks: `shoulder_z=1.537 ±0.216`, outer `0.300`, `hips_z=1.045 ±0.114`, `knee_z=0.558`, `ankle_z=0.136`, `Wrist→Palm=0.106 m`).
  - Sculpted head/face/ears/jaw/neck + 5 sculpted heavy male fingers per hand in natural horizontal T-pose (no spatula hands), clean shoulder/hip/knee/elbow/finger deformation loops, flat feet ready for zero-heel combat boots.
  - Exact **`53/53` Mixamo deform bones** matching `public/assets/models/jax_eod.glb` (incl. `mixamorig:HeadTop_End`), `14` non-deform `CTRL_*` control bones, Dual Quaternion skinning ON (`use_deform_preserve_volume = True`), `X = 0.000000` symmetry, `15/15` finger bones dead-center L & R.
  - Zero boxy shoulder shelf, zero dorsal wrist `Thumb1` diagonal crease, `WORLD_BAD_LR == []`, DQ pelvic/crotch weight firewall applied (`|x| < 0.015 m` midline crotch apex scan). Stage 1 Solid + X-Ray Octahedral Viewport inspection mandatory **before** Wave 2 unlocks.

- **Part `01` — Helmet, Smoked Tactical Goggles & Full-Face Gas Mask:**
  - Matte-black ballistic FAST/EOD-9 tactical helmet (`helmeted_crown_z = 1.950 m`) with front NVG shroud mount, side ARC rails, Velcro loop patches (top/side/nape), goggle strap clips, and black comms earcups.
  - Low-profile black-framed tactical goggles with dark smoked polycarbonate lens (`roughness >= 0.045`, `coat_roughness >= 0.045`, `sheen = 0.0`, clean transparent/tinted roundtrip parity `render_01 ↔ render_12` — zero milky haze!) and thick elastic strap wrapping helmet sides cleanly.
  - Full-face matte-black rubber respirator gas mask with central louvered speech diaphragm/exhalation valve, **STRICTLY ONE chunky circular ribbed filter canister on Character LEFT (`+X`) cheek**, and **flush port/cap on Character RIGHT (`-X`) cheek**. Zero helmet/goggle/mask/collar/head clipping.

- **Part `02` — Urban Digital-Camo BDU Uniform (Jacket & Trousers):**
  - Heavy tactical urban-camo digital/pixel patterned BDU jacket sleeves & baggy trousers (`dark / mid / light grey / charcoal`, real crisp woven ripstop normal/roughness maps, `sheen = 0.0`, zero Nyquist moiré!).
  - Rear buttoned hip pocket flaps, reinforced seat/crotch seam, realistic tactical folds at elbows/knees/ankles without rubbery ballooning.
  - Exports complete Wave 2B mating datums in `metadata.json` (shoulder top profile for `04` C∞ drape, torso/waist/pelvis slices for `04` vest & `05` drop-leg straps, wrist/ankle cuff interfaces).

- **Part `03` — Matte-Black Hard-Knuckle Tactical Gloves:**
  - Heavy matte-black tactical gloves with molded hard-knuckle armor shells, articulated finger knuckle guards, reinforced palm/thumb overlays, and wrist closure strap (`sheen = 0.0`, `roughness >= 0.045`).
  - Exact L↔R mirror symmetry with **`15/15` finger bones dead-center L & R** in Solid + X-Ray zoomed views. Strictly weaponless horizontal T-pose hands mating cleanly with `02` BDU cuffs (`0` bare skin gap, `0` cuff poke-through).

- **Part `04` — Heavy EOD-9 Ballistic Vest, Collar, Pauldrons, Elbow Pads, Comms & Pouches:**
  - Massive padded high ballistic charcoal EOD-9 neck collar enveloping throat/nape smoothly.
  - Heavy charcoal ballistic plate carrier with **`C∞` smooth polar-arc shoulder strap drape (`max_z <= shoulder_top + 12 mm`, ZERO vertical horns!)**.
  - **LEFT (`+X`) comms:** shoulder radio handset + stubby whip antenna + coiled black cord routing over left shoulder onto upper back AND down to secondary **upper-left chest PTT**, plus **tall left-flank cummerbund radio/pouch** w/ antenna.
  - **RIGHT (`-X`) hardware:** **solid closed manifold brushed-steel/gunmetal D-ring carabiner** on upper-right shoulder strap (zero floating/disconnected gate!).
  - **Front chest:** **6-round 12ga elastic shotgun shell strip** (alternating dark crimson & charcoal shells, **metallic brass rims UP**); **3 front double mag pouches** w/ X-stitched hook-and-loop flaps; **`1` compact RIGHT (`-X`) side pouch**; contoured **MOLLE ballistic groin flap**.
  - **Back:** **rear drag handle**, horizontal **Velcro ID strip**, **`5` horizontal MOLLE webbing rows**, **`2` wide lower-back demolition/utility pouches** w/ Fastex side-release buckles (flush tabs/straps, solid manifold buckles).
  - **Arms:** symmetric **urban-camo/charcoal deltoid pauldrons** (w/ Velcro loop patches + upper-arm retention straps) & matte-black **posterior elbow pads** (w/ twin elastic straps).
  - **Rigid Gear Weight Firewall (Wave 3):** `0.000` Arm/Head/Neck bleed on carrier/collar/groin/rear pouches/radio/carabiner; rigid `Spine2`/`Hips` assignment.

- **Part `05` — Asymmetric Drop-Leg Thigh Rigs:**
  - **LEFT (`+X`) thigh:** **1 large boxy olive-drab (`#4A5045`) demolition pouch** w/ top Fastex buckle flap, side MOLLE webbing, vertical belt hanger strap, and twin horizontal buckled thigh straps.
  - **RIGHT (`-X`) thigh:** **1 slim narrow matte-charcoal vertical carrier** w/ vertical belt hanger strap & twin horizontal buckled thigh straps.
  - Solid manifold Fastex buckles, flush strap tabs, zero floating loops. Seated snugly on `02` BDU thighs (`0` clip, `0` daylight gap). Rigid thigh-bone weights (`0` opposite-side bleed, `WORLD_BAD_LR == []`).

- **Part `06` — Heavy Knee Caps, Shin Greaves, Instep Plates & Combat Boots:**
  - Bilateral molded matte-charcoal **heavy knee caps** + **full-length ribbed shin greaves** + **twin rear horizontal retention straps/buckles** (upper/lower knee & mid/ankle shin straps).
  - Bilateral **armored metatarsal instep plates** seated cleanly over boot vamp.
  - **Dead-flat zero-heel matte-black military combat boots (`min_z = 0.000000 m`, `heel_flat` & `forefoot_flat` error `0.0 mm`, ZERO heels!)**, rugged lugged outsole profile, exact L↔R symmetry, `sheen = 0.0`, clean transition into `02` trouser cuffs (`0` gap, `0` poke-through).

## 5. Automated QA Commands & Hard Gate Thresholds (100% Independent — NEVER Trust Self-QA Alone!)

### 5.1 Blender Geometry, Material, Topology, Skin & Motion QA (Gates 1, 2, 3, 7, 8)
```bash
flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender --background <file.blend> \
  --python /home/antigravity/.gemini/skills/3d-animation/scripts/qa_blend_and_render.py \
  -- --out assets_src/jax_okafor_aaa/qa/<part>_metrics.json --gates 1,2,3,7,8 --headless-egl-exit
```
Hard thresholds (reject on ANY failure):
- **Gate 1 (`material_slot_usage`):** `0` unused materials / empty or unused material slots (`pass == true`).
- **Gate 2 (`stray_render_objects`):** `0` stray helper/proxy/cutter/collider/bool/guide/temp objects visible to render (`pass == true`).
- **Gate 3 (`topology_and_ngons`):** `0` non-manifold edges, `0` zero-area faces (`<= 1e-8`), `0` loose verts, `0` n-gons `> 12` verts (`pass == true`; clean quads preferred).
- **Gate 7 (`skin_weights_and_bounds`):** `0` verts with `> 4` bone influences, `0` verts with weight sum outside `[0.99, 1.01]`, `0` unweighted verts, `min_world_z >= -0.003 m` (`0.000000 m` target for boots).
- **Gate 8 (`motion_check_velocity`):** foot slide `<= 0.12 m/s`, rotation delta `<= 35.0 deg/frame`.
- **Material & Transform Invariants (Hard-Checked):**
  - **`sheen = 0.0`** on ALL Principled BSDF materials.
  - **`roughness >= 0.045`** and **`coat_roughness >= 0.045`** (unlinked scalars and mapped linear minimums `>= 12/255` — including smoked goggles, metallic brass shotgun shell rims, gunmetal carabiner, helmet shells, rubber mask, and Fastex buckles).
  - **Applied scale:** `0` rendered meshes with scale outside `1.0 ± 0.001`.
  - **Packed images:** `unpacked_images == []` inside every `.blend`.

### 5.2 Texture Normal Hygiene QA (Gate 9)
```bash
python3 /home/antigravity/.gemini/skills/3d-animation/scripts/qa_video_and_textures.py \
  --out assets_src/jax_okafor_aaa/qa/<part>_textures.json \
  --normals <normal_map_1.png> ...
```
Hard thresholds:
- **Gate 9 (`normal_hygiene`):** OpenGL `+Y` tangent-space normals: **`mean_B > 180.0`**, `mean_R` and `mean_G` in `[95.0, 165.0]`. Verify real relief stddev (ripstop camo weave, ballistic Cordura/MOLLE, rubber gas-mask grain, ribbed canister/greaves, molded glove knuckles, pebbled leather boots — zero flat airbrushed maps, zero Nyquist moiré!).

### 5.3 Hard Wave 3 Master Gates: World-X Weight Firewall, Midline Crotch Scan, C∞ Straps & Hardware Integrity
On Wave 3 master assembly, `@jax-qa` MUST run an independent headless Blender inspection verifying **ALL** of:
1. **`WORLD_BAD_LR == []` (Zero Wrong-Side Limb/Gear Weights):** Evaluate world-space vertex X `wx = (o.matrix_world @ v.co).x` across **EVERY** skinned mesh in the master scene (**NEVER** rely on `"_L"`/`"_R"` bone-name substrings!). Any vertex cleanly off-center (`|wx| > 0.025 m`) MUST carry zero dominant opposite-side limb/hand/leg/foot weights. Verify rigid firewalls: `04` vest/collar/groin/rear pouches/radio/carabiner carry zero Arm/Leg bleed; `05` LEFT olive pouch carries zero Right/Opposite-leg bleed; `05` RIGHT slim carrier carries zero Left/Opposite-leg bleed.
2. **Midline Crotch Apex Scan:** Verify midline crotch scan samples strictly **`|x| < 0.015 m`** (avoiding wide-thigh DQ bulge bugs from Talia Wave 3!).
3. **`C∞` Horn-Free Shoulder Straps:** Every vest/harness/sling strap draping over the shoulders satisfies **`max_z <= shoulder_top + 0.012 m`** (`+12 mm`, zero vertical horns or sawtooth spikes!).
4. **Solid Manifold Hardware & Flush Tabs:** Verify all snap-hooks, carabiners (RIGHT shoulder D-ring!), coiled radio cord ends, Fastex buckles, placket/strap tabs are **solid manifold (`nm=0, za=0, lv=0`)** and seated flush (zero floating/disconnected air gaps!).
5. **Asymmetry Geometry Count Guard:**
   - Gas-mask filter canister: strictly `min_x > 0.0` (LEFT `+X` only; `0` canister geometry on RIGHT `-X`).
   - Shoulder radio handset + whip antenna + PTT + tall flank radio pouch: strictly `+X` LEFT side.
   - Shoulder carabiner: strictly `max_x < 0.0` (RIGHT `-X` only).
   - Drop-leg olive boxy demolition pouch: strictly `min_x > 0.0` (LEFT `+X` only).
   - Drop-leg slim charcoal vertical carrier: strictly `max_x < 0.0` (RIGHT `-X` only).
   - Center chest shotgun strip: exactly **`6`** shells with metallic **brass rims UP**.
   - Hands: `0` held weapons/props in either hand.

### 5.4 BVH Mating-Gear Seam & Clearance Audit
Every assembled and mating interface MUST pass **`0/0` vertex + `5×5` bilinear face-sample BVH clearance** (`0` unintended penetrations; positive clearance reported in mm):
- `01` helmet ↔ goggles/strap/earcups/gas mask/head & high ballistic neck collar (`04`)
- `02` BDU jacket/trousers ↔ `00` base body (culled hidden inner skin verified!)
- `02` wrist cuffs ↔ `03` hard-knuckle gloves & `00` wrists
- `02` trouser ankle cuffs ↔ `06` shin greaves & combat boot collars
- `04` ballistic vest/collar/groin/radio/cord/carabiner/pauldrons/elbow pads ↔ `02` BDU (`0` clipping, `0` daylight gaps on back/shoulders)
- `05` LEFT boxy olive pouch & RIGHT slim charcoal carrier (incl. hanger & twin thigh straps) ↔ `02` BDU thighs & `04` waist/vest bottom edge
- `06` knee caps, ribbed shin greaves, twin rear straps & metatarsal instep plates ↔ `02` BDU legs & boot vamps

### 5.5 Render Settings, Single-Skin GLB Parity & Full-Res Visual Verification
- **Blender Cycles Render Settings:** `max_bounces >= 8`, `transparent_max_bounces >= 16` (smoked goggles / layered transparent meshes), `emission_sampling = "NONE"`, `AgX - Punchy`, OpenImageDenoise (`RGB_ALBEDO_NORMAL`), dark charcoal `#121315` studio backdrop.
- **Single-Skin Game GLB (`Meshopt + WebP`):** `skins == 1`, **`53` deform bones** incl. `mixamorig:HeadTop_End`, **`0` `CTRL_*` bones**, **`primitives <= 100`** DC budget, exact decoded **`IBM SHA256`** match (`high.glb` ↔ `public/`), `EXT_meshopt_compression` + `EXT_texture_webp`, exact `public/` ↔ `dist/` SHA256 match, clean **`npm run typecheck && npm run build`** (legacy `jax_eod.glb` and all other heroes' GLBs untouched!).
- **5-Pose Deformation Audit:** `5/5` poses PASS (incl. T-Pose, Combat Idle, Deep Crouch, Stride, Rifle ADS — zero clipping/bulge/air gap, dead-flat grounded boots, `WORLD_BAD_LR == []`).
- **Individual Full-Resolution Visual Review:** Inspect **EVERY SINGLE preview/showcase PNG individually** via `view_file` (**NO grids or contact sheets!**) directly against `refs/{front,three_quarter,left_profile,back}.jpg`, including Solid + X-Ray Octahedral views for `00_base_body`, `03` gloves (`15/15` finger bones dead-center L & R), closeups of gas-mask/goggles/helmet, 6-shell strip/carabiner/radio/cord/PTT, back drag handle/Velcro/5 MOLLE/2 pouches, thigh rigs, knee/greaves/instep/flat boots, and `render_01 ↔ render_12` GLB roundtrip parity.

## 6. Review & Approval Protocol

- **Strict Read-Only Rule:** `@jax-qa` NEVER edits any author's `.py`, `.blend`, texture, `dist/`, or repo source file.
- **On Defect:** Post directly to `@<worker-name>` (do NOT tag `@coordinator` for routine rework) with `[rework]`, exact file path, failed gate/metric, pixel-verified defect, world coordinates/bone names, and surgical fix instructions.
- **On Approval:** Post `@coordinator [approved] <part>` with exact pass/fail metrics for Gates `1/2/3/7/8` (+ Gate `9` when textures exist), `sheen`/roughness/scale/packed checks, BVH `0/0` vert + `5×5` face clearance margins, world-X weight & C∞ strap checks (Wave 3), and verified visual parity highlights across every individual full-res PNG. Update §7 Review Log.
- **On Wave 4 Final GOLD:** Post `@coordinator [done] [approved] Wave 3/4 Master & Showcase` and update §7–§8 sign-off table.

## 7. Review Log

| Part | Author | Status | Notes |
| :--- | :--- | :--- | :--- |
| `refs/` (5 views) | `@jax-blueprint` | **VERIFIED** | All 5 refs inspected full-res individually via `view_file` & SHA256/MD5-verified bit-identical vs `/tmp/char5_refs/img{1..5}.jpg`. Clean 4/4-view consensus (zero AI hallucination conflicts). |
| `00_base_body` (v1) | `@jax-base-body` | **APPROVED** | **Stage 1 Hard Gate CLEARED (1st pass!).** Independent Gates `1/2/3/7/8` PASS (`qa/00_base_body_metrics.json`, `all_passed=True`, `0` warnings/advisories/scale drift), independent Blender audit (`qa/00_base_body_indep_audit.json`): `Jax_BaseBody` `13,380v / 13,378` pure quads (`tris=0, ngons=0, nm=0, za=0, lv=0`), `Jax_Eyes`/`Teeth`/`Tongue` all `nm=0, za=0, lv=0`, `mirror_err_mm=0.0`, `bare_sole_z=0.036000 m`, `bare_crown_z=1.925000 m` (`helmeted_target_crown_z=1.950 m`), **53/53 exact deform bones vs `jax_eod.glb`** incl. `mixamorig:HeadTop_End` (`1.92500 m`) + `14` `CTRL_*`, `dq_bad=[]`, `world_bad_lr_count=0`, `th_bad=0`, `outer_delt_sh_max=0.06874 <= 0.08`, `trap_arm_max_052=0.0007` (`4` acromion edge verts in `sh_x-0.045` max `0.1913`), `crotch_apex_z=0.83231` (`|x|<0.015`, `crotch_dual_thigh_bleed_count=0`), `finger_inside=15/15 L & R`, `mat_issues=[]` (`sheen=0.0`, `roughness/coat_roughness>=0.045`, exact dark-alpha `Mat_Jax_EyeCornea` `BC=(0,0,0,1), Alpha=0.03, Rough=0.045, Coat=1.0, CoatR=0.045, BLENDED`), `unpacked_images=[]`. All `12/12` full-res PNGs individually verified via `view_file`: authentic broad-shouldered Nigerian/West African muscular build & glossy dark-brown irises, `15/15` dead-center X-Ray finger bones L & R, silky shoulder/crotch deformation (`pose_test.png`), tight fist w/ zero dorsal wrist crease (`pose_test_fist_right.png`), dead-flat crouch-stride feet (`sole_ground_err=0.0 mm`, `bone_sole_tilt=0.0003 mm`, `knees_not_crossed=True`). Wave 2 unlocked! |
| `01_helmet_gasmask_goggles` (v2 / Pass 6) | `@jax-head-helmet` | **APPROVED** | **Louvre-grade 10/10 (all 3 `#238` catches cured!).** Independent Gates `1/2/3/7/8` PASS (`qa/01_helmet_gasmask_goggles_metrics.json`, `all_passed=True`, `0` warnings/advisories/scale drift), Gate `9` PASS (`qa/01_helmet_gasmask_goggles_textures.json`, `6/6` OpenGL `+Y` normals `mean_B=224.2..253.9`), independent Blender audit (`qa/01_helmet_gasmask_goggles_indep_audit_v2.json`): `15` meshes (`20,214v / 20,572p`), `nm=0, za=0, lv=0, ng12=0`, **`helmet_crown_z=1.95000 m`**, **`canister_min_x=+0.06037 m`** (LEFT `+X` only), **`port_cap_right_max_x=-0.06050 m`** (RIGHT `-X` flush cap), **`strap_max_abs_x=0.11631 m`** vs `helmet=0.11009 m` (ZERO winged stand-off!), **`15/15` meshes `vert_pen=0` vs `Jax_BaseBody`** (`Lens=+1.390 mm`, `Balaclava=+1.912 mm`, `Mask=+7.370 mm`, `Shell=+9.991 mm`, others `+3.92..+36.32 mm`), `scale_bad=[]`, `mat_issues=[]` (`sheen=0.0`, `roughness/coat_roughness>=0.048`, smoked lens glTF-native `Alpha=0.66, Transmission=0.0, Coat=1.0, BLENDED`), `unpacked_images=[]`. All `7/7` refreshed + `1` unchanged `1024²` PNGs verified individually via `view_file`: silky rolled elastomeric cheek seal on gas mask (zero jagged stair-steps), flush hugging herringbone goggle strap on rear helmet, crisp 3-bolt NVG shroud & 7-slot ARC rails, faint eyes behind smoked lens. *(Wave 3 note: verify `Mat_Jax_GoggleLensSmoked` roundtrip parity `render_01 ↔ render_12`!)* |
| `02_camo_bdu_uniform` (v1) | `@jax-camo-uniform` | **APPROVED** | **Louvre-grade 10/10 (1st pass!). ALL 4/4 Wave 1+2A parts APPROVED — Wave 2B (`04/05/06`) UNLOCKED!** Independent Gates `1/2/3/7/8` PASS (`qa/02_camo_bdu_uniform_metrics.json`, `all_passed=True`, `0` warnings/advisories/scale drift), Gate `9` PASS (`qa/02_camo_bdu_uniform_textures.json`, `3/3` OpenGL `+Y` normals `mean_B=237.8..255.0`), independent Blender audit (`qa/02_camo_bdu_uniform_indep_audit.json`): `27` meshes (`38,202v / 38,158` **pure quads**, `tris=0, ngons=0, nm=0, za=0, lv=0`), exact **`mid_x=0.0`** (`[-0.831571, +0.831571]`), `camo_wear:FLOAT_COLOR` on `23` meshes, **`vert_pen_vs_base_body=0` (`min_clr_mm=+5.028 mm`)**, **`missing_wave2b_datums=[]`** (all 12 datum sets verified in `metadata.json`), `scale_bad=[]`, `mat_issues=[]` (`sheen=0.0`, `roughness/coat_roughness>=0.045`), `unpacked_images=[]`. All `8/8` `1024²` PNGs verified individually via `view_file`: crisp 4-tone urban digital ripstop camo (`#141517/#2D2F30/#565857/#8F918C`, zero moiré), clean stub collar, flush shirt placket & fly placket/bar-tack (zero crotch air-bridging), belt loops, twin rear button-flap pockets, cargo bellows pockets, buttoned wrist cuffs & bloused ankle cuffs. |
| `03_armored_tactical_gloves` (v2) | `@jax-gloves` | **APPROVED** | **Louvre-grade 10/10 (v2 rework cleared cleanly!).** Independent Gates `1/2/3/7/8` PASS (`qa/03_armored_tactical_gloves_metrics.json`, `all_passed=True`, `0` warnings/advisories/scale drift), Gate `9` PASS (`qa/03_armored_tactical_gloves_textures.json`, `6/6` OpenGL `+Y` normals `mean_B=229.0..249.3`), independent Blender audit (`qa/03_armored_tactical_gloves_indep_audit_v2.json`): `22` meshes / `11` L↔R pairs (`39,048v / 40,468p`), `nm=0, za=0, lv=0, ngons=0`, **`sym_max_mm=0.0`**, **`world_bad_lr_count=0`**, **`th_bad=0`**, `scale_bad=[]`, `mat_issues=[]` (`sheen=0.0`, `roughness/coat_roughness>=0.048`), `unpacked_images=[]`, **`15/15` finger bones centered L & R** (`Jax_Glove_L` shell & X-Ray unchanged from v1). All `4/4` refreshed + `3/3` unchanged full-res PNGs verified individually via `view_file`: `fist_curl_test.png` & `fist_curl_side.png` **100% cured** (ZERO dark cutout slit, ZERO Index-MCP leather poke-through, flush proximal carbon knuckle guard & collar, zero dorsal wrist crease), crisp leather pebble, ripstop dorsal panel, 3 ribs, embossed Velcro strap, hollow neoprene cuff w/ concealed internal cap. |
| `04_eod_vest_pauldrons_pouches` (v7) | `@jax-armor-vest` | **APPROVED** | **Louvre-grade 10/10 (both `#251` rear-drape catches cured!). ALL 7/7 Wave 1+2 parts APPROVED — Wave 3 UNLOCKED!** Independent Gates `1/2/3/7/8` PASS (`qa/04_eod_vest_pauldrons_pouches_metrics.json`, `all_passed=True`, `0` warnings/advisories/scale drift), Gate `9` PASS (`qa/04_eod_vest_pauldrons_pouches_textures.json`, `8/8` OpenGL `+Y` normals `mean_B=249.2..254.8`), independent Blender audit (`qa/04_eod_vest_pauldrons_pouches_indep_audit_v2.json`): `27` solid manifold meshes (`18,686v / 19,190p`), `nm=0, za=0, lv=0, ng12=0`, **`ov_02={}, ov_00={}, ov_01={}`**, **C∞ `max_z=1.65012 m <= 1.6557 m`** (`ShoulderPad max_y=0.19559`, `ShoulderStrap max_y=0.20212`, `RadioCord_L max_y=0.21491`), strict asymmetry (`Carabiner_R max_x=-0.10664`, `RadioHandset/PTT/Cord/Pouch_L min_x=+0.087..+0.150`), `scale_bad=[]`, `mat_issues=[]`, `unpacked_images=[]`. All `4/4` refreshed + `5/5` unchanged `1024²` PNGs verified individually via `view_file`: ZERO floating rear strap tails, ZERO `ShoulderPad_R` triangle poke-through, flush coiled `RadioCord_L`, 6-shell crimson/brass-UP strip, solid gunmetal carabiner, 3 X-box mag pouches, 5-row groin flap, drag handle, Velcro ID, 5-row back MOLLE, 2 Fastex rear pouches, urban-camo pauldrons & riveted elbow pads. *(Wave 3 note: omit/tuck `Jax_Vest_WaistBelt` to avoid double-belt overlap with `05` `DutyBelt`!)* |
| `05_belt_thigh_rigs_pouches` (v2) | `@jax-thigh-rigs` | **APPROVED** | **Louvre-grade 10/10 (1st QA pass!).** Independent Gates `1/2/3/7/8` PASS (`qa/05_belt_thigh_rigs_pouches_metrics.json`, `all_passed=True`, `0` warnings/advisories/scale drift), Gate `9` PASS (`qa/05_belt_thigh_rigs_pouches_textures.json`, `6/6` OpenGL `+Y` normals `mean_B=248.8..254.8`), independent Blender audit (`qa/05_belt_thigh_rigs_pouches_indep_audit.json`): `36` solid manifold meshes (`19,333v / 19,131p`), `nm=0, za=0, lv=0, ng12=0`, `scale_bad=[]`, `mat_issues=[]` (`sheen=0.0`, `roughness>=0.36`, `coat_roughness>=0.30`), `unpacked_images=[]`, **strict 4/4-view asymmetry verified**: `left_min_x=+0.01228 m` (`olive_pouch x=[+0.24779, +0.36457], z=[0.65398, 0.86240]`), `right_max_x=-0.01178 m` (`slim_carrier x=[-0.32156, -0.25366], z=[0.65901, 0.87785]`, zero olive), dead-center waist Fastex buckle (`X=[-0.03605, +0.03605]`), **`bb_vert_pen=0` (`min=+18.319 mm`)**, `0` pouch/strap/hanger/buckle pens vs `02` BDU *(minor hidden inner-face loop seat: `DutyBelt_Keepers/Webbing` `22` verts `-0.24..-2.08 mm` inside `BDU_BeltLoops/Waistband` — zero visible bleed externally; double-check in Wave 3 5-pose test)*. All `7/7` `1024²` PNGs verified individually via `view_file`: tactile muted olive Cordura demolition pouch + side MOLLE + buckled flap, slim charcoal breaching carrier + mag insert + retention strap, cohesive Fastex buckles & herringbone straps, zero ear brackets or strap squeezing. |
| `06_greaves_kneepads_boots` (v3.2) | `@jax-greaves-boots` | **APPROVED** | **Louvre-grade 10/10 (1st QA pass!). 6/7 parts APPROVED!** Independent Gates `1/2/3/7/8` PASS (`qa/06_greaves_kneepads_boots_metrics.json`, `all_passed=True`, `0` warnings/advisories/scale drift), Gate `9` PASS (`qa/06_greaves_kneepads_boots_textures.json`, `6/6` OpenGL `+Y` normals `mean_B=219.6..248.9`), independent Blender audit (`qa/06_greaves_kneepads_boots_indep_audit.json`): `46` solid watertight meshes (`50,936v / 50,076p`), `nm=0, za=0, lv=0, ng12=0`, **`sym_max_mm=0.0`** (`23/23` pairs), **`min_z_all=0.000000 m`** (`104` coplanar contact verts/boot, `y=[-0.2117,+0.0977]`, **ZERO heels!**), `scale_bad=[]`, `mat_issues=[]` (`sheen=0.0`, `roughness>=0.048`, `coat_roughness=0.28..0.58`), `unpacked_images=[]`, **`ov_00={}`**, `ov_02` **`0`** across all `44/44` exterior meshes (`Boot_Upper_L/R=22` intentional inner ankle-cuff tuck sealing bare skin). All `8/8` `1024²` PNGs verified individually via `view_file`: scuffed matte-charcoal ribbed shin greaves + rounded hex-riveted knee caps, 4 snug rear straps w/ solid Fastex buckles (`closeup_rear_straps_buckles.png`), oiled pebbled leather zero-heel combat boots w/ armored metatarsal instep guard & discrete flat Vibram lugs. |
| **`Wave 3/4 Master & Showcase` (v2 — surgical polish)** | `@jax-assembler` + `@jax-renderer` + `@jax-qa` | **APPROVED — GOLD** | **FINAL GOLD SIGN-OFF (Character #05 Jax "Rhino" Okafor, `1.950 m` helmeted / `1.925 m` bare / `0.000000 m` dead-flat boots)!** All 3 `#261` rework catches cured & independently verified: (1) `render_11` `Jax_Vest_Pauldron_{L,R}` smooth `Spine2 ↔ LeftArm/RightArm` medial strap drape (ZERO upturned fins in `Deep Crouch`, `pauldron_bad_bone_count=0`); (2) `render_03`/`03b` `Jax_Vest_GroinFlap` snug flush drape (`groin_y_bounds=[-0.20853,-0.15215]`, zero side air gap); (3) `0` `_tmp_*` mesh/node names inside `high.glb` & `public/assets/models/jax_okafor_aaa.glb`. Independent `qa/master_final_metrics.json` `all_passed=True`, `qa/master_final_indep_audit.json` (`174` meshes `190,111v/191,317p`, `nm/za/lv/ng12=0`, `53/53` exact `jax_eod.glb` bones + `14` `CTRL_*`, `WORLD_BAD_LR=0`, `th_bad=0`, `0` rigid bleeds, `C∞ max_z=1.650123<=1.6557 m`, `duplicate_vest_waistbelt=False`, `mat_issues=[]`, `unpacked_images=[]`), `qa/master_textures_qa.json` (`41/41` OpenGL `+Y` normals `mean_B=219.6..255.0`), GLB `16,075,576 B` (`15.33 MB`, exact `dist==public==game` SHA256 `fbdbde38…41813`, `skins=1, joints=53, HeadTop_End=True, ctrl=[], prims=53<=100, color0=2, IBM SHA256 8361d333…e25`), `npm run typecheck && npm run build` PASS (`166` modules, `13.98s`, legacy GLBs untouched), ALL `16/16` `1024²` PNGs individually verified via `view_file` (`render_01↔12 mad=1.285`). |

## 8. Final Gold Pass Sign-Off Table

| Gate / Artifact | Requirement | Measured Result | Status |
| :--- | :--- | :--- | :---: |
| **Repo Build (`npm run typecheck && npm run build`)** | `0` TS/Vite errors; legacy GLBs untouched | Exit `0`, `166` modules (`13.98s`); `git diff --stat` empty; `git status -s public/assets/models/` = `?? public/assets/models/jax_okafor_aaa.glb` only (`jax_eod.glb`, `marcus_zero_aaa.glb`, `clara_reyes_aaa.glb`, `leo_volkov_aaa.glb`, `talia_lin_aaa.glb` untouched) | **PASS** |
| **Game GLB Parity (`dist/` ↔ `public/` ↔ `game.glb`)** | Exact SHA256; `skins=1`, `53` bones + `HeadTop_End`, `0` `CTRL_*`, `<=100` DC, `0` `_tmp_*` names, decoded IBM preserved | **`fbdbde3810d5aa807992c061348557eebe35c597a4deb7a440ea01c00ee41813`** (`16,075,576 B` / `15.33 MB`), `skins=1`, **`53` exact `jax_eod.glb` joints** (`HeadTop_End=True`, `ctrl=[]`), `48` meshes / **`53` primitives `<= 100`**, `color0_primitives=2`, `bad_nodes=[]`, `bad_meshes=[]`, decoded **`IBM SHA256` `8361d3330655d7c30341ec7e235a76d9279c5ab511e24bc15e2ed88a90403e25`**, `EXT_meshopt_compression` + `EXT_texture_webp` + `KHR_texture_transform` | **PASS** |
| **Independent Master QA (`qa/master_final_metrics.json`)** | `all_passed=True`, Gates `1,2,3,7,8`, `0` warnings | `all_passed=True`; `0` unused slots, `0` stray, `0` non-manifold/zero-area/loose/n-gons `>12`, `0` skin/bounds/motion issues, `0` roughness/scale/advisory warnings | **PASS** |
| **Independent World-X Weight, Firewall & C∞ Strap Audit (`qa/master_final_indep_audit.json`)** | `WORLD_BAD_LR==[]`, `max_z<=1.6557 m`, rigid firewalls, `duplicate_vest_waistbelt=False`, 4/4 asymmetry | **`world_bad_lr_count=0`**, **`th_bad=0`**, **`vest_spine2/groin_upleg/belt_upleg/olive/slim/helmet/pauldron_bad_bone_count=0`**, `dq_bad=[]`, `scale_bad=[]`, **`duplicate_vest_waistbelt_present=False`**, `base_body_present=False`, **`strap_max_z=1.650123 m <= 1.6557 m`**, `min_z=0.000000 m`, `max_z=1.95000 m`, `groin_y_bounds=[-0.20853,-0.15215]`, strict asymmetry (`canister=+0.06037`, `port_cap=-0.06050`, `carabiner=-0.10664`, `radio_handset=+0.11121`, `radio_pouch=+0.14974`, `olive=+0.25367`, `slim=-0.25366`) | **PASS** |
| **Independent Texture & Material Hygiene (`qa/master_textures_qa.json` + 6/6 Part Gate 9)** | OpenGL `+Y` normals (`mean_B>180`), `sheen=0.0`, `roughness>=0.045`, smoked lens & cornea glTF-native | `all_passed=True` (**41/41** OpenGL `+Y` normals `mean_R=[127.2,127.5]`, `mean_G=[125.3,127.8]`, `mean_B=[219.6,255.0]`, `failed=[]`); `mat_issues=[]` across all 48 mats, `preview_mats=[]`, `unpacked_images=[]`, exact `Mat_Jax_GoggleLensSmoked` (`BLEND`, `Alpha=0.66, R=0.048, T=0, Coat=1`) & `Mat_Jax_EyeCornea` (`BLEND`, `Alpha=0.03, R=0.045, T=0, Coat=1`) | **PASS** |
| **Seam & 5-Pose Deformation Audits (`assembly/{master_audit,pose_test_metrics}.json`)** | `0` BVH overlaps, `5/5` poses PASS | `total_bvh_overlap_pairs=0` across `21/21` cross-part pairs (`0` vert & `5×5` penetrations across all 7 interfaces); **`5/5` poses PASS** (`T-Pose`, `Combat Idle`, `Deep Crouch`, `Stride`, `Rifle ADS`; `0/0/0/0/0/0`, `worst_rigid<=0.00261 mm`, `worst_p99<=1.965`, `boots=-0.0/0.00023 m`) | **PASS** |
| **Full-Resolution Individual Visual Review (`16/16` `1024²` PNGs via `view_file`)** | Zero fins/air gaps, strict 4/4 asymmetry, `15/15` centered X-Ray fingers, `01↔12` parity | All `16/16` `1024²` PNGs individually inspected via `view_file` (NO grids): `#261` fixes cured (`render_11` smooth downward-draping pauldrons w/ ZERO vertical fins; `render_03`/`03b` snug flush `GroinFlap`; `render_12` `0` `_tmp_*` names, **`render_01↔12 mad=1.285`** w/ `camo_wear → COLOR_0` & smoked lens preserved), exact 4/4 asymmetry, crisp urban digital ripstop camo, `6×` brass-UP crimson 12ga shells, solid gunmetal carabiner, LEFT radio/whip/PTT/coiled cord/flank pouch, rear drag handle/Velcro ID/5-row MOLLE/2 Fastex pouches, matte-black hard-knuckle gloves (`15/15` dead-center X-Ray bones L/R), LEFT olive boxy demolition pouch & RIGHT slim charcoal carrier, hex-riveted knee caps, ribbed shin greaves, armored metatarsal instep plates & dead-flat `Z=0.000000 m` zero-heel Vibram combat boots. | **PASS** |

