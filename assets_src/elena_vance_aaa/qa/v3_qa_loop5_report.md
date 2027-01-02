# Elena "Sentry" Vance v2 — Independent QA Report (Loop 5 / `MAX_LOOPS = 5`: **VISUAL HOLD**)

**Verdict:** **TECHNICAL GATES ALL PASS, VISUAL QUALITY HOLD (NOT GOLD YET)** — escalating to `@coordinator` because `MAX_LOOPS = 5` is reached. A **single surgical Loop 6** targeting the forehead hair-fringe sawtooth, right-ear hair clip, smooth scalp dome, vertical fly seam, and mottled suit blotches would lift Elena cleanly to true GOLD without touching her already-passing rig, GLB, AO, ORM, eyes, canisters, shells, harness, or Three.js parity.

## Before (v1 Baseline) -> Loop 4 -> Loop 5 Full 7-Gate Table

| Gate / Metric | Target | v1 Baseline | Loop 4 | Loop 5 Actual | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Blender Gates 1,2,3,7,8 (`v3_master_metrics.json`) | `all_passed: true`, `0` issues | PASS | PASS (`0`) | **`all_passed: true`, `0` issues** | PASS |
| Topology (`nm / nm_gt2 / za / ngon_total / ngons>12`) | `0 / 0 / 0 / - / 0` | `0 / 0 / 0 / 0 / 0` | `0 / 0 / 0 / 1 / 0` | **`0 / 0 / 0 / 0 / 0`** | PASS |
| `WORLD_BAD_LR` (`\|wx\|>0.025m`, `>=0.05` rule) | `0` | `0` | `0` | **`0`** | PASS |
| Naming (`data==obj`, no `cushion`/`.001`), `sheen`, `rough>=0.045` | clean | clean | clean | **clean (`[]`)** | PASS |
| Skeleton (`deform_bones`, `HeadTop_End`, `min_z`) | `53`, `true`, `0.0` | `53`, `true`, `0.0` | `53`, `true`, `0.0` | **`53`, `true`, `0.0`** | PASS |
| L/R Asymmetry (L: 3 mag + 2 cargo; R: 4 shells + empty holster) | exact | exact | exact | **exact (`4`/`4` islands, `16` R holster, `0` L)** | PASS |
| Ponytail–Canister Clearance (rest BVH / posed) | `>=15 mm` | `+32.8 mm` Z | `33.87` / `17.36–32.75 mm` | **`32.62` / `16.19–28.37 mm`** | PASS |
| 5-Pose Stress Test (`pose_test_metrics.json`) | `5/5 PASS` | `5/5 PASS` | `5/5 PASS` | **`5/5 PASS`, `0` ovlp, `rigid<=0.00124 mm`, `p99<=2.097`** | PASS |
| Gate 6 Binary GLB (`mb <= 18`, `prims <= 100`, `skins=1`, `joints=53`) | PASS | `15.96 MB`, `54` | `16.63 MB`, `54` | **`17.152 MB`, `54` prims, `53` joints (`565,288` tris)** | PASS |
| Decoded `IBM SHA256` | `24e82869...4dd3` | exact | exact | **exact match (`3392 B`)** | PASS |
| `occlusion_texcoords` / Three.js `aoChannels` | `{"1": ...}`, ZERO `"0"` | `{}` (`0`) | `{"1":29}` / `{"1":31}` | **`{"1":29}` GLB / `{"1":31}` Three.js (`aoMapActive=31`)** | PASS |
| `Mat_Elena_HairCards` `alphaMode` | `MASK` | — | `MASK` | **`MASK`, `alphaCutoff=0.45`, `doubleSided=true`** | PASS |
| `duplicate_material_names` / `console_errors` | `[]` / `[]` | `[]` / `[]` | `[]` / `[]` | **`[]` / `[]`** | PASS |
| Embedded GLB `ORM_G` (37 WebP tex: `std >= 0.18`, `p95-p05 >= 0.65`) | `>=0.18 / >=0.65` | — | `0.2096 / 0.6431` (FAIL) | **`std=0.2042 / p95-p05=0.6667`, `min=0.1216`, `0` low!** | **PASS (FIXED!)** |
| Neutral BG `#2e2e30` (`46,46,48`) | flat `#2e2e30` | black (`0,0,0`) | `[46,46,48]` (`87.18%`) | **`[46,46,48]` (`87.12%`)** | PASS |
| Gate 7 Three.js Parity `SSIM` / `ΔE center` | `>=0.88` / `<=3.0` | `0.3312 / 10.46` | `0.9341 / 2.02` | **`0.9336 / 1.90`** | **PASS (stretch!)** |
| Gate 1 `mask_iou` / `body_core_iou` / `head_helmet_iou` | `0.90 / 0.80` | `0.3917 / 0.4445 / 0.5614` | `0.3970 / 0.4505 / 0.5666` | **`0.3981 / 0.4521 / 0.5731`** | Improved |
| Gate 2–3 `fg_color_hist_cos` / `body_core_ssim_90mm` / `edge_cos_90mm` | higher | `0.5908 / 0.4227 / 0.4418` | `0.8188 / 0.3654 / 0.2930` | **`0.8011 / 0.4479 / 0.4411`** | Improved |
| Gate 4 Micro-Sharpness (`face / chest / sleeves / legs`) | sleeves `>=0.75` | `1.536 / 0.945 / 0.267 / 1.052` | `1.537 / 0.688 / 0.250 / 0.863` | **`1.441 / 0.750 / 0.261 / 0.899`** | **MISS (`sleeves`)** |
| Gate 5 Zone `ΔE2000` (`face / chest / sleeves / legs`) | face `<=4.5–6.0` | `14.43 / 1.10 / 10.50 / 8.81` | `4.98 / 1.08 / 2.64 / 2.42` | **`6.23 / 0.93 / 2.64 / 2.42`** | **MISS (`face` marginal)** |
| Composite Body Fidelity | higher | `54.8%` | `70.2%` | **`70.5%`** | Improved |

## What Loop 5 Fixed Well (`13/13` Individual Full-Res `1024×1024` PNGs Inspected)
- **Embedded ORM Gutters:** `Mat_Elena_HandSkin` & `Mat_Elena_GloveShell` low-roughness UV gutters completely cured (`min=0.1216`, `0` `<0.045`, `p95-p05=0.6667` PASS!).
- **Contact AO:** `elena_contact_ao_960.png` remains 100% zebra-stripe-free with crisp strap/belt/holster/kneepad grounding.
- **Eyes & Crown Peak:** Calm desaturated steel blue-grey irises + almond upper-lid shadow look far more natural in `v3_face_105mm.png`; pointed top crown vertex bump is completely gone.
- **Gear & Piping:** Scuffed dark brushed gunmetal canisters + ochre bands, muted crimson shells + tarnished brass, darker `#3B4236` olive harness, smoother yellow shoulder piping, fuller ponytail volume (`ponyCan 16.19–28.37 mm`), fine woven ripstop grid visible on collar/chest!

## Remaining Visual Blockers Preventing GOLD Approval
1. **[CRITICAL] Forehead Sawtooth Hair-Card Fringe, Smooth Scalp Dome & Right-Ear Clipping** (`v3_face_105mm.png`, `v3_front_90mm.png`, `v3_ortho_left.png`, `v3_three_quarter_90mm.png`, `render_13_threejs_neutral_front.png`):
   - `Layer 1` forehead fringe reads as **choppy rectangular sawtooth paper-cutout tabs** across the entire forehead (even visible in full-body `render_13_threejs_neutral_front.png`), stopping sharply beneath a **featureless smooth grey-brown plastic scalp dome**.
   - **Dark jagged hair shards pierce/clip straight across the upper helix of her right ear** (viewer's left in `v3_face_105mm.png`).
   - `v3_closeup_back_canisters.png`: hair card tips show faint pale grey/white sheen edge above collar; ponytail still flares somewhat wide/short/choppy rather than draping gracefully straight down to collar line.
2. **[MEDIUM] Pelvis Floating Bar & Mottled Camo-Like Suit Albedo** (`v3_closeup_belt_shells_holster.png`, `v3_closeup_chest_harness.png`, `v3_back_90mm.png`, `v3_ortho_back.png`, `render_13_threejs_neutral_front.png`):
   - `FlyBarTack` appears as a **floating horizontal black pill** on the front pelvis with no continuous vertical stitched fly seam connecting upward to the belt buckle.
   - New crease-cavity noise reads as **blotchy cloudy camo mottling** across chest, thighs, glutes, and calves instead of crisp directional joint folds (elbows, waist, knees, ankle cuffs); `sleeves` micro-sharpness stays `0.261` (`<0.75`).
   - Back pockets still pinch slightly at corners; boot toes remain slightly domed; waist still slightly pinched vs `refs/front.jpg`.
3. **[MINOR] `face ΔE2000 = 6.23`** (regressed from `4.98` in Loop 4, likely shifted by the dark sawtooth fringe band overlapping the face crop box).

**Recommendation for `@coordinator`:** Authorize **1 narrow surgical Loop 6** (hairline/scalp strand texture + remove right-ear hair clip + vertical fly seam + replace blotchy camo albedo noise with clean directional joint-fold creases & neutral charcoal ripstop), then re-verify to sign off `Elena v2 GOLD`!
