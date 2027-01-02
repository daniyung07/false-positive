# Elena "Sentry" Vance v2 — Independent QA Report (Loop 4: **REWORK**)

**Verdict:** **REWORK** (NOT GOLD yet — visual blockers remain despite strong technical & Gate 7 gains).

## Before (v1 Baseline) -> Loop 4 Quantitative Summary

| Metric / Gate | Target | v1 Baseline | Loop 4 Actual | Status |
| :--- | :---: | :---: | :---: | :---: |
| Blender Gates 1,2,3,7,8 (`v3_master_metrics.json`) | `all_passed: true`, `0` issues | PASS | `all_passed: true`, `0` issues (`222` meshes) | PASS |
| Topology (`nm`, `nm_gt2`, `za`, `ngons>12`) | `0 / 0 / 0 / 0` | `0 / 0 / 0 / 0` | `0 / 0 / 0 / 0` (`ngon_total=1`) | PASS |
| `WORLD_BAD_LR` (`\|wx\|>0.025m`, `>=0.05` rule) | `0` | `0` | `0` (`43` midline `0.011–0.014` bleed @ `0.01`) | PASS |
| Naming (`data==obj`, no `cushion`/`.001`), `sheen`, `rough>=0.045` | clean | clean | `bad=[]`, `sheen=[]`, `low_rough=[]` | PASS |
| Skeleton (`deform_bones`, `HeadTop_End`, `min_z`) | `53`, `true`, `0.0` | `53`, `true`, `0.0` | `53`, `true`, `0.0` | PASS |
| L/R Asymmetry (L: 3 mag + 2 cargo; R: 4 shells + empty holster) | exact | exact | exact (`4` hull/`4` brass islands, `16` R holster objs, `0` L) | PASS |
| Ponytail–Canister Clearance | `>=15 mm` | `+32.8 mm` Z | `33.87 mm` 3D BVH (`17.36–32.75 mm` posed) | PASS |
| 5-Pose Stress Test (`pose_test_metrics.json`) | `5/5 PASS` | `5/5 PASS` | `5/5 PASS`, `0` overlaps, rigid `<=0.00124 mm`, `p99<=2.099` | PASS |
| Gate 6 Binary GLB (`mb <= 18.0`, `prims <= 100`, `skins=1`, `joints=53`) | PASS | `15.96 MB`, `54` | `16.63 MB`, `54` prims, `53` joints, `564,566` tris | PASS |
| Decoded `IBM SHA256` | `24e82869...4dd3` | exact | exact match (`3392 B`) | PASS |
| `occlusion_texcoords` / `aoChannels` | `{"1": ...}`, ZERO `"0"` | `{}` (`0`) | `{"1": 29}` GLB / `{"1": 31}` Three.js (`aoMapActive=31`) | PASS |
| `Mat_Elena_HairCards` `alphaMode` | `MASK` | — | `MASK`, `alphaCutoff=0.45`, `doubleSided=true` | PASS |
| `duplicate_material_names` / `console_errors` | `[]` / `[]` | `[]` / `[]` | `[]` / `[]` | PASS |
| GLB Post-Export `ORM_G` (`std >= 0.18`, `p95-p05 >= 0.65`) | `>=0.18` / `>=0.65` | — | `std=0.2096` (PASS) / **`p95-p05=0.6431` (`min=0.0`)** | **FAIL (marginal)** |
| Neutral BG `#2e2e30` (`46,46,48`) | flat `#2e2e30` | black (`0,0,0`) | corners `[46,46,48]`, `87.18%` bg match | PASS |
| Gate 7 Three.js Parity `SSIM` / `ΔE center` | `>=0.88` / `<=3.0` | `0.3312` / `10.46` | **`0.9341` / `2.02`** | PASS (stretch!) |
| Gate 5 Zone `ΔE2000` (face / chest / sleeves / legs) | face `<=4.5–6.0` | `14.43 / 1.10 / 10.50 / 8.81` | **`4.98 / 1.08 / 2.64 / 2.42`** | PASS |
| Gate 4 Micro-Sharpness (face / chest / sleeves / legs) | sleeves `>=0.75` | `1.536 / 0.945 / 0.267 / 1.052` | **`1.537 / 0.688 / 0.250 / 0.863`** | **FAIL** |
| Gate 1 `body_core_iou` / Composite Fidelity | `>=0.80` | `0.4445` / `54.8%` | `0.4505` / `70.2%` | Improved |

*Positive wins confirmed visually:* `elena_contact_ao_960.png` is zebra-stripe-free; canisters are realistic scuffed dark brushed gunmetal (no longer chrome!); shells are muted crimson + tarnished brass; olive harness is darker `#3B4236`; skin warmth is dramatically improved.

## Blocking Visual & Technical Defects (`13/13` Full-Res PNGs Inspected)

1. **[CRITICAL] Hair Scalp Cap Step, Ear Flaps, Hairline & Stub Ponytail** (`v3_face_105mm.png`, `v3_front_90mm.png`, `v3_ortho_left.png`, `v3_back_90mm.png`, `v3_closeup_back_canisters.png`):
   - Hard horizontal "leather swim-cap" step band sits right above the forehead hairline with vertical comb lines and a tiny pointed peak at top crown.
   - **Triangular dark hair "ear tabs/flaps" protrude sideways right above BOTH ears** in front, 3/4, and back renders.
   - Sharp painted-on forehead/temple edge with zero soft wispy temple/forehead `MASK` hair cards softening the transition to skin.
   - Jagged square-edged semi-transparent patch seam sits on the back of the head above the hair tie (`v3_closeup_back_canisters.png`).
   - Ponytail is still a **short, skinny stiff stub** (`pony_only_min_z=1.5611`, `33.87 mm` above canisters) instead of a full, thick, cascading shoulder-length tail descending near the top of the canisters (`16–22 mm` clearance) matching `refs/left_profile.jpg` & `refs/back.jpg`.

2. **[CRITICAL] CBRN Suit Smooth Wetsuit Read, Micro-Sharpness (`0.250`), Piping, Fly & Pockets** (`v3_closeup_chest_harness.png`, `v3_closeup_belt_shells_holster.png`, `v3_closeup_back_canisters.png`, `v3_closeup_legs_boots.png`):
   - `sleeves` micro-sharpness ratio regressed `0.267 -> 0.250` (target `>=0.75`); `chest_rig` dropped `0.945 -> 0.688`; `legs` dropped `1.052 -> 0.863`. Outward-only displacement without strong woven ripstop/canvas wrinkle normal relief makes chest, hips, thighs, and sleeves read like smooth rubber/neoprene rather than `refs/front.jpg`'s rugged creased tactical suit.
   - Add crisp high-frequency woven ripstop/canvas **normal + roughness + crease-cavity albedo** variation (`sleeves >= 0.75`) plus baked deep fold relief at elbows, armpits, waist, hips, seat, knees, and ankle cuffs (keeping double-wall CBRN strictly non-intersecting!).
   - **Piping:** Upper-arm yellow stripes look thick/lumpy with stair-step notches (`v3_closeup_back_canisters.png`, `v3_face_105mm.png`); torso side piping stops abruptly as a stub under the armpit (`v3_closeup_chest_harness.png`).
   - **Details:** Crotch fly looks like a floating rectangular tab (`v3_closeup_belt_shells_holster.png`) instead of a stitched vertical seam running from belt; back pockets read as sharply stepped dark flaps; left cargo pocket is too narrow/smooth vs ref's wide pleated bellows cargo pocket.
   - **Proportions:** Waist cinch is still over-pinched vs athletic tactical torso in ref; boot toe caps remain bulbous/chunky rounded domes with wide flared collars (slim toes flat & tighten ankle collar toward `refs/front.jpg` & `refs/left_profile.jpg`).

3. **[HIGH] Face Eye/Lid & Brow Refinement** (`v3_face_105mm.png`):
   - Great skin warmth improvement (`ΔE 14.43 -> 4.98`), but eyes look slightly wide-eyed/staring with bright pale-blue irises. Add softer darker blue-grey iris + natural almond upper-lid shadow to match calm focused expression in `refs/front.jpg`.

4. **[MEDIUM] GLB Embedded ORM Gutter & Dispersion Margin**:
   - Unique embedded WebP ORM check (37 textures): `std=0.2096` (PASS), `p95-p05=0.6431` (just below `>=0.65`).
   - `Mat_Elena_HandSkin` & `Mat_Elena_GloveShell` have `G=11/255 (0.043)` / `min=0.0` in UV gutter/edge pixels (`20.8%` and `13.6%` `<0.045`). Fill baked ORM gutters with neutral `0.55–0.75` roughness so mipmaps never leak glossy pixels onto skin/gloves and `p95-p05 >= 0.65`.
   - Note triangle count jumped `395,038 -> 564,566` (`+43%`); avoid further unnecessary subdivision.
