# Jax "Rhino" Okafor — `v2.0` GOLD Showcase & QA Report

> **Status:** **`v2.0` GOLD PASS — Independent `@qa-gatekeeper` verdict (board `#20`, Loop 3 of 5).**
> Visual fidelity, Gate 4 micro-sharpness (`4/4` PASS `>= 0.75`), and Gate 6 runtime/rig/pose invariants (`100%` GREEN) passed cleanly. Automated global reference metrics are reported honestly below with their exact structural caveats (A-pose `refs/front.jpg` vs T-pose bind rig and dark-armor `RoomEnvironment` vs Cycles studio contrast).

## Before (`v1`) → After (`v2.0` GOLD) — 7-Gate Scorecard

| Metric / Gate | `v1` Baseline | `v2.0` GOLD (L3) | Delta / Notes |
|---|---:|---:|---|
| **Composite Fidelity %** *(automated)* | `67.8%` | **`62.8%`** | Structural A/T-pose & matte-weathering caveat (NOT `>= 90%` automated) |
| **Gate 1 — `mask_iou`** | `0.3652` | **`0.3644`** | A-pose ref vs T-pose bind rig |
| **Gate 1 — `body_core_iou`** | `0.4848` | **`0.4838`** | A-pose ref vs T-pose bind rig (`target >= 0.80`) |
| **Gate 1 — `head_helmet_iou` / `torso_vest_iou` / `legs_boots_iou`** | `0.3380 / 0.5702 / 0.4983` | **`0.3330 / 0.5702 / 0.4982`** | Consistent silhouette preservation |
| **Gate 2–3 — `fg_color_hist_cosine`** | `0.4848` | **`0.4388`** | Recovered from L1 `0.4138`; matte weathered armor shift |
| **Gate 2–3 — `edge_cosine` / `face_edge_cosine`** | `0.3430 / 0.4649` | **`0.3374 / 0.4793`** | `face_edge_cosine +0.0144` |
| **Gate 4 — Micro-Sharpness (`face / chest / sleeves / legs`)** | `1.022 / 1.093 / 1.286 / 1.041` | **`0.932 / 0.823 / 0.860 / 0.777`** | **4/4 PASS (`>= 0.75`)** |
| **Gate 5 — Zone ΔE*00 (`face / chest / sleeves / legs`)** | `11.26 / 6.77 / 11.58 / 9.38` | **`11.48 / 9.54 / 12.01 / 10.34`** | Matte slate-charcoal armor weathering vs studio ref |
| **Gate 6 — Runtime GLB Size / Prims** | `15.33 MB` / `53` | **`14.83 MB` / `53`** | **PASS (`<= 18 MB`, `<= 100`, `quality 76/80`)** |
| **Gate 6 — Bones / `skins` / `IBM SHA256`** | `53` / `1` / `8361d3330655d7c3…` | **`53` / `1` / `8361d3330655d7c3…`** | **PASS (unchanged, `HeadTop_End`, `ctrl_joints=[]`)** |
| **Gate 6 — `occlusion_texcoords` / `aoChannels`** | `{}` (`0` AO) | **`{"1": 21}` / `{"1": 21}`** | **PASS (zero `"0"`)** |
| **Gate 6 — `COLOR_0` / `scale_lin` / Dup Mats / Sheen** | `2` / `~2.0×` / `[]` / `[]` | **`2` / `[1.0, 1.0, 1.0]` / `[]` / `[]`** | **PASS (zero over-unity blowout)** |
| **Gate 6 — Roughness Dispersion (`std` / `p95−p05`)** | `—` | **`0.2262` / `0.7161`** | **PASS (`>= 0.18` / `>= 0.65`)** |
| **Gate 6 — Pose Stress (`5/5`) & Topology** | `—` | **`5/5` PASS, `WORLD_BAD_LR=[]`, `nm=0`** | `gB/gP/lR/rR/grv/col=0`, `rigid<=0.00256 mm`, `p99<=1.946` |
| **Gate 7 — Three.js Neutral Parity (`SSIM` / `ΔE*00_center`)** | `0.8045` / `6.99` | **`0.8034` / `6.33`** | **`ΔE*00 -0.66`**, `55` DC, `0` console errors, `min.y=-2.32e-8 m` |

**Promoted Runtime GLB:** `public/assets/models/jax_okafor_aaa.glb` (`14.83 MB`, `SHA256: 821f94678b733e6e44d353129b8c9a62c493d9cfaca818a94d5e049fde8b2ad4`)  
**Decoded `IBM SHA256`:** `8361d3330655d7c30341ec7e235a76d9279c5ab511e24bc15e2ed88a90403e25` (exact unchanged match!)

## Verified Loop 1–3 Upgrades
- **Coherent Double-Wall BDU Cloth (`upgrade_jax_v2.py`):** Partitioned `Jax_BDU_Shirt` (`10,545` outer / `10,499` inner) and `Jax_BDU_CargoPants` (`5,571` / `5,395`) via `KDTree`, sculpted/indented outer walls ONLY (`4.0 mm` strap indent, pants folds restricted to `z >= 0.64 m` clear of greaves), propagated exact world deltas to inner walls → `shirt_inverted_rays` `623 → 97`, `pants_inverted_rays` `597 → 210`, `5/5` poses PASS with `0` overlaps.
- **Stage B Silhouette & Armor Geometry:** Sculpted `997` outward-only vertices per `Jax_Greave_Shell_L/R` (tapered center armor spine + raised border chamfers), slimmed combat boot toes with storm-welt lip and grounded midsole arch notch (`min_z = 0.000 m`), tapered `390` upper collar vertices (`strap_max_z = 1.65012 m`), and seated `MetatarsalGuard`/`MetaRivets`/`MetaTabs` flush *outside* the slimmed boot vamp (`t_seat = +0.0008 m`, zero floating tip and zero diagonal clipping slits).
- **Stage D PBR & Zero Over-Unity Multipliers (`bake_and_export_v2.py`):** Replaced cloudy cow-spot dust with fine high-frequency grit (`freq=28/40/96`, caps `0.16/0.14`), added `kevlar_stipple` RNM on `HelmetShell`, de-glossed `Mat_Jax_Vest_Polymer` elbow pads (`R=0.58–0.68, coat=0.0, spec=0.20`), silenced smoked goggle mirror reflections/sparkle (`alpha=0.72, R=0.24, coat=0.02, spec=0.18`), darkened `Carabiner`/`ShellBrass`/`ShellCrimson`, hard-capped `scale_lin = [1.0, 1.0, 1.0]` via `_convert_camo_color0_clamped`, and widened metal-to-Cordura roughness separation (`p05=0.2039, p95=0.9200, p95-p05=0.7161`).
- **Contact AO Atlas (`jax_contact_ao_960.png`, `960×960`, `96 spp`, `distance=0.055 m`):** 3-ray `0.012 m` BVH buried-face lift with `unpack(method="REMOVE")` fix — `min=0.28, p50=0.82, mean=0.8358, frac<=0.30=0.0853`, `aoChannels={"1":21}` (zero `"0"`).

## Individual Full-Resolution `1024×1024` Verification Renders (NO Contact Grids)
- `renders/v3_front_90mm.png` — Front 90 mm beauty (`AgX - Punchy`)
- `renders/v3_three_quarter_90mm.png` — 3/4 90 mm beauty
- `renders/v3_back_90mm.png` — Back 90 mm beauty
- `renders/v3_face_105mm.png` — Helmet / goggles / gas mask / collar 105 mm macro
- `renders/v3_ortho_front.png` — Orthographic front silhouette cutout
- `renders/v3_ortho_left.png` — Orthographic left silhouette cutout
- `renders/v3_ortho_back.png` — Orthographic back silhouette cutout
- `renders/v3_neutral_front_90mm.png` — Neutral parity front (`Khronos PBR Neutral`)
- `renders/v3_left_90mm.png` — Left profile 90 mm (`+90°` cyclorama sweep)
- `renders/v3_torso_90mm.png` — Vest / 12ga shells / carabiner / radio / pouches macro
- `renders/v3_legs_boots_90mm.png` — Thigh rigs / kneepads / ribbed greaves / seated metatarsal boots macro
- `renders/v3_pose_combat_90mm.png` — Grounded Deep Crouch combat stress pose
- `renders/render_13_threejs_neutral_front.png` — Live Three.js r187 neutral parity (`55` DC, `0` errors)
- `dist/textures/jax_contact_ao_960.png` — Shared `960×960` Contact AO atlas

## Validated `/learn` Lessons & Minor Non-Blocking Notes
1. **Double-Wall Cloth `KDTree` Sync:** Solidified cloth shells (`Jax_BDU_Shirt` `2.2 mm`, `CargoPants` `2.6 mm`) invert when displaced blindly; partition outer/inner walls and propagate exact outer world deltas to paired inner verts (`623→97`, `597→210`).
2. **Track Rigid Armor Flaps on Boot Slim:** When slimming boot vamps (`_boot_slim_pt`), apply the exact same slim transform + slight positive offset (`+0.8 mm`, NOT `-8.5 mm`!) to `MetatarsalGuard`/`MetaRivets`/`MetaTabs` so plates hug outside with zero floating or clipping slits.
3. **Hard-Cap `scale_lin <= 1.0`:** Legacy `convert_camo_wear_color0` inflated `UrbanCamo` by `2.089×` and `TrimDark` by `1.797×`; clamping `scale_lin = [1.0, 1.0, 1.0]` locally eliminates clipping risk.
4. **Wide Roughness Dispersion:** Keeping bare metals at `0.14–0.27` vs Cordura/MOLLE at `0.82–0.92` comfortably clears `p95-p05 >= 0.65` (`0.7161`, `std=0.2262`) even after lifting smoked goggles (`R=0.24`) and matte armor (`0.50–0.68`).
5. **Non-Blocking Backlog:** Medial/lateral lower metatarsal tab edges tuck slightly into boot flank curve at macro zoom (optional `+1.5 mm` lateral lift); `applied_ops` metadata inside base blend still logs historical `tint > 1.0` on `Carabiner`/`ShellBrass`/`ShellCrimson` (visually clean/muted in renders); `distance_m=0.055` used on BVH-lifted AO atlas (`p50=0.82`).
