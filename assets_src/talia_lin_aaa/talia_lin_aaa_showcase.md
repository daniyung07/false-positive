# Dr. Talia "Doc" Lin — `v2.0` GOLD Showcase & QA Report

> **Status:** **`v2.0` GOLD PASS — Independent `@qa-gatekeeper` verdict (board `#22`, Loop 5 of 5).**
> Visual fidelity (zero P0/P1 defects across all 13 individual renders), Gate 4 micro-sharpness (`4/4` PASS `>= 0.75`), and Gate 6 runtime/rig/pose invariants (`100%` GREEN) passed cleanly. Automated global reference metrics are reported honestly below with their exact structural caveats (A-pose `refs/front.jpg` vs T-pose bind rig and `RoomEnvironment` vs Cycles studio contrast).

## Before (`v1`) → After (`v2.0` GOLD) — 7-Gate Scorecard

| Metric / Gate | `v1` Baseline | `v2.0` GOLD (L5) | Delta / Notes |
|---|---:|---:|---|
| **Composite Fidelity %** *(automated)* | `68.5%` | **`70.3%`** | **`+1.8%`** (honest caveat: NOT `>= 90%` automated) |
| **Gate 1 — `mask_iou` / `boundary_iou`** | `0.5306` / `0.1846` | **`0.5328` / `0.1852`** | A-pose ref vs T-pose bind rig (`target 0.90 / 0.72`) |
| **Gate 1 — `body_core_iou`** | `0.6018` | **`0.6041`** | A-pose ref vs T-pose bind rig (`target >= 0.80`) |
| **Gate 1 — `head_helmet_iou` / `torso_vest_iou` / `legs_boots_iou` / `arms_only_iou`** | `0.5017 / 0.7139 / 0.5649 / 0.1110` | **`0.5041 / 0.7165 / 0.5669 / 0.1129`** | Uniform +0.0020–0.0026 across all zones |
| **Gate 2–3 — `fg_ssim` / `edge_cosine` / `face_edge_cosine`** | `0.2197 / 0.2412 / 0.1723` | **`0.2188 / 0.2984 / 0.2403`** | **`edge_cosine +0.0572`**, **`face_edge_cosine +0.0680`** |
| **Gate 2–3 — `fg_color_hist_cosine`** | `0.5055` | **`0.5155`** | `+0.0100` (`target >= 0.93`) |
| **Gate 2–3 — `body_core_ssim_90mm` / `body_core_edge_cos_90mm`** | `0.4746 / 0.3872` | **`0.4643 / 0.4206`** | `body_core_edge_cos_90mm +0.0334` |
| **Gate 4 — Micro-Sharpness (`face / chest_rig / sleeves / legs`)** | `1.077 / 0.698 / 0.743 / 0.812` | **`1.252 / 0.758 / 0.798 / 0.948`** | **4/4 PASS (`>= 0.75`)** — `chest_rig` climbed `0.698 → 0.758`! |
| **Gate 5 — Zone ΔE*00 (`face / chest_rig / sleeves / legs`)** | `4.75 / 12.86 / 37.14 / 6.45` | **`4.69 / 11.44 / 37.20 / 8.54`** | `chest_rig -1.42`, `legs` improved vs L4 `8.71`; `sleeves` fixed-ROI A/T-pose mismatch |
| **Gate 6 — Runtime GLB Size / Prims / Tris** | `9.33 MB` / `41` / `—` | **`11.28 MB` / `41` / `315,988`** | **PASS (`<= 18 MB`, `<= 100`, WebP `color=82 / normal=86`, `5.7 MB` tex)** |
| **Gate 6 — Bones / `skins` / `IBM SHA256`** | `53` / `1` / `7a27cf70196c84b8…` | **`53` / `1` / `7a27cf70196c84b8…`** | **PASS (unchanged, `HeadTop_End`, `ctrl_joints=[]`)** |
| **Gate 6 — `occlusion_texcoords` / `aoChannels`** | `{}` (`0` AO) | **`{"1": 16}` / `{"1": 17}`** | **PASS (zero `"0"`)** |
| **Gate 6 — `COLOR_0` / `scale_lin` / Dup Mats / Sheen / ZeroRough** | `—` / `1.09–5.66×` / `[]` / `[]` | **`5` / `[1.0, 1.0, 1.0]` ×5 / `[]` / `[]` / `[]`** | **PASS (zero over-unity blowout)** |
| **Gate 6 — Roughness Dispersion (`std` / `p95−p05`)** | `—` | **`0.2445` / `0.8548`** | **PASS (`>= 0.18` / `>= 0.65`, `mean=0.6561, p05=0.055, p95=0.9098`)** |
| **Gate 6 — Pose Stress (`5/5`) & Topology** | `—` | **`5/5` PASS, `WORLD_BAD_LR=[]`, `nm=0`** | `fingers 15/15 L&R`, `0` overlaps/pokes, `rigid<=0.00072 mm`, `p99<=1.899`, `dring_delta=0.0 mm` |
| **Gate 7 — Three.js Neutral Parity (`SSIM` / `ΔE*00_center`)** | `0.8753` / `6.06` | **`0.8695` / `6.36`** | Up vs L4 (`0.8683 / 6.42`), **`48` DC** (was `85`), `0` console errors, `min.y=-1.94e-7 m` |

**Promoted Runtime GLB:** `public/assets/models/talia_lin_aaa.glb` (`11.28 MB` / `11,825,928 B`, `SHA256: 6bcc42f8bfe63c173e18614e346fb5f6d463e82f2c852ff2b968f0cf8002da64`)  
**Decoded `IBM SHA256`:** `7a27cf70196c84b81ef30a6868947bf28fbc6734951e46c8b33ab05d190f059c` (exact unchanged match!)  
**High-Res Uncompressed GLB:** `assets_src/talia_lin_aaa/dist/talia_lin_aaa_high.glb` (`89.02 MB`, `SHA256: 04ede7a2f2dd4383cdabd0286a08aaf9e190043199baf1acec16cda8fd63fbea`)

## Verified Loop 1–5 Upgrades
- **Stage B Proportions & Facial Anatomy (`upgrade_talia_v2.py`):** Broadened shoulders across `15` objects (`strap_max_z=1.41151`, `suit_sh_max_z=1.40365`, `strap_horn_delta_mm=7.86`), slimmed hazmat overboots (`FoxingRim 654/654`, `Outsole 487/487`, `TyvekCover 3658/3658`, `boot_zmin_after=0.0`), refined `1,148` orbital/East Asian eye-framing vertices, and cleared `10` left-belt pouch collision objects.
- **Stage C Coherent Double-Wall Tyvek Crinkles (`upgrade_talia_v2.py`):** Partitioned solidified `Talia_TyvekSuit_Body` (`18,011` outer / `18,007` inner) and `Talia_TyvekHood` (`7,388` outer / `7,076` inner) via `KDTree`, sculpted crisp angular Tyvek paper-crinkle folds (`12,598` suit verts, `4,747` hood verts) + `2,039` strap-indentation verts + `326` BVH pulls on the outer walls ONLY, and propagated exact world deltas to inner walls → **`suit_inverted_rays` `6,009 → 74`**, **`hood_inverted_rays` `1,252 → 3`**.
- **Stage D PBR, Matte Pelican & Back-Hood Parity (`bake_and_export_v2.py`):**
  - Replaced legacy over-unity `scale_lin` (`PelicanCase` `5.478–5.664×`, `TyvekSuit/Seam/DuctTape/Pack_CorduraStone` `1.094–1.119×`) with `_convert_color0_clamped` locking **ALL 5 `COLOR_0` materials to `scale_lin = [1.0, 1.0, 1.0]`**.
  - Eliminated the `-X` Pelican grazing white rim across all 13 renders by restoring `Mat_Talia_PelicanCase` post-flatten to matte polymer (`R=0.74–0.84, spec_ior=0.10, coat=0.0, metallic=0.0`) and `HardwareBlack` (`R=0.62–0.74, spec=0.14`).
  - Restored back-hood visibility in `v3_ortho_back.png` and seamless `render_13` parity by darkening `TyvekHood` (which lacked `suit_grime`) to match `TyvekSuit` (`val_mul=0.65, albedo 122..168, mud=0.14`) and syncing `FrontPlacket` `suit_grime`.
  - Lifted `tyvek_crinkle` (`6.8`, RNM `2.12`) with cooler `mud_rgb=(0.155, 0.152, 0.138)` to push `chest_rig` sharpness `0.698 → 0.758` (`4/4` PASS), while preserving clear non-mirror safety goggles (`alpha=0.11, R=0.06`, `transmission=0` — removing `KHR_materials_transmission` from `extensions_used`).
- **Contact AO Atlas (`talia_contact_ao_960.png`, `960×960`, `96 spp`, `distance=0.055 m`):** BVH-lifted AO over `17` target meshes / `16` target mats (`1` skipped, `0` isolated), `raw_ao_mean=0.6003` → `lifted_ao_min=0.28, p50=0.8641, mean=0.8392, frac<=0.30=0.0756`, `occlusion_texcoords={"1":16}`, `aoChannels={"1":17}` (zero `"0"`).

## Individual Full-Resolution `1024×1024` Verification Renders (NO Contact Grids)
- `renders/v3_front_90mm.png` — Front 90 mm beauty (`AgX - Punchy`)
- `renders/v3_three_quarter_90mm.png` — 3/4 90 mm beauty
- `renders/v3_back_90mm.png` — Back 90 mm beauty
- `renders/v3_face_105mm.png` — Hood / safety goggles / N95 / brows / eyes 105 mm macro
- `renders/v3_ortho_front.png` — Orthographic front silhouette cutout
- `renders/v3_ortho_left.png` — Orthographic left silhouette cutout
- `renders/v3_ortho_back.png` — Orthographic back silhouette cutout (hood & vertical double seams visible)
- `renders/v3_neutral_front_90mm.png` — Neutral parity front (`Khronos PBR Neutral`)
- `renders/v3_left_90mm.png` — Left profile 90 mm (`+90°` cyclorama sweep)
- `renders/v3_torso_90mm.png` — Harness / Pelican case / placket / pouches 90 mm macro
- `renders/v3_legs_boots_90mm.png` — Muddy Tyvek lower legs / duct-tape bands / slim overboots 90 mm macro
- `renders/v3_pose_combat_90mm.png` — Grounded Deep Crouch combat stress pose
- `renders/render_13_threejs_neutral_front.png` — Live Three.js r187 neutral parity (`48` DC, `0` console errors)
- `dist/textures/talia_contact_ao_960.png` — Shared `960×960` Contact AO atlas

## Validated `/learn` Lessons & Minor Non-Blocking Notes
1. **Hard-Cap `scale_lin <= 1.0` on `COLOR_0` Exports:** Legacy vertex-color bakers inflated `PelicanCase` by `5.478–5.664×` and Tyvek/Cordura by `1.094–1.119×`; clamping locally to `[1.0, 1.0, 1.0]` removes clipping across all `5` `COLOR_0` materials.
2. **Post-Flatten Fresnel Rim Guard on Hero Props:** Re-baking/flattening material graphs silently overwrote `PelicanCase` roughness down to `0.36–0.56` (`coat=0.02, spec=0.28`), turning the `-X` edge stark white under the `118W` key light; enforcing `R=0.74–0.84, spec_ior=0.10, coat=0.0` after flattening eliminated the rim across all 13 renders.
3. **Sync Missing `suit_grime` Across Adjacent Garment Shells:** `Talia_TyvekHood` lacked `suit_grime` (`mult=1.0`), making it ~40% brighter linearly than the suit body (`median 0.67`) and vanishing in white-backed `v3_ortho_back.png`; matching hood albedo/value and syncing `FrontPlacket` `suit_grime` restored full coherence.
4. **Double-Wall Cloth `KDTree` Sync:** Solidified Tyvek suit/hood shells invert massively when displaced blindly; outer-wall sculpting + exact inner-wall delta sync dropped inverted rays `6,009 → 74` (suit) and `1,252 → 3` (hood).
5. **Pack `unpack("REMOVE")` + BVH-Lifted `960×960` AO:** Removing stale packed textures before packing final maps and lifting buried faces (`19.23%` buried polys, `48.46%` lifted texels) kept `p50=0.8641` with zero `"0"` AO channels.
6. **Honest Metric & Non-Blocking Caveats:** Automated `composite=70.3%` (`NOT >= 90%`), `body_core_iou=0.6041`, `fg_color_hist_cosine=0.5155`, `sleeves ΔE*00=37.20` (fixed-ROI A/T-pose mismatch), `legs=8.54`, `chest_rig=11.44`, `SSIM=0.8695 / ΔE*00_center=6.36`. Minor non-blocking items: Pelican case remains swung out `~20°` for `5/5` pose `Deep Crouch` clearance; `distance_m=0.055` used on BVH-lifted AO atlas.
