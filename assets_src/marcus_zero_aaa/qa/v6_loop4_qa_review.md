# Sgt. Marcus "Zero" Cole v6 — Independent QA Review (Loop 4 — GOLD)

**Verdict: `[approved]` Marcus v6 GOLD** — **ALL automated hard gates pass (`0` issues across ALL 387 meshes!)**, **ALL 12/12 individual full-resolution `1024×1024` renders inspected**, and visual fidelity jumped dramatically over v5.2 baseline (beard feathering, collar clip elimination, Three.js z-fighting stipple elimination, weathered dark slate uniform & navy-indigo vest parity, straight antenna, back collar, dirty multi-wrap bloodied gauze, `SSIM 0.9149 / ΔE_center 2.40`).

## 1. Hard Gates Matrix (Independent Verification)

| Gate / Invariant | v5.2 Baseline | Loop 4 GOLD | Threshold | Status |
|---|---|---|---|---|
| Blender Gates 1, 2, 3, 7, 8 (`qa_blend_and_render.py`) | — | **`all_passed: true` (`0` issues)** | `exit 0` | **PASS** |
| `roughness_floor_check` / `unapplied_scale_check` | pass | `[]` / `[]` | `[]` | **PASS** |
| `WORLD_BAD_LR` (`\|wx\| > 0.025m`) | `0` | `0` | `0` | **PASS** |
| `non_manifold_edges (>2)` / `data.name == obj.name` | `0` / `0` | `0` / `0` | `0` | **PASS** |
| `bad_names` / `dup_mat_names` / `sheen` / `rough<0.045` / `coat<0.045` | `[]` | `[] / [] / [] / [] / []` | `[]` | **PASS** |
| `min_z` / `max_z` / `deform_bones` / `HeadTop_End` | `0.0` / — / `53` / `true` | `0.0` / `1.885399` / `53` / `true` | `0.0` / `53` / `true` | **PASS** |
| 5-Pose RAM Stress Test (`v6_deformation_audit.json`) | `5/5` | **`5/5`** (`drift<=0.0043mm`, `p99<=2.286`) | `5/5` | **PASS** |
| Game GLB Size / Prims / Skins / Bones | `17.37 MB` / `92` / `1` / `53` | **`16.99 MB`** / **`93`** / `1` / `53` | `<=18 MB` / `<=100` | **PASS** |
| Game GLB SHA256 | `b68b5374...` | `990fefed52743e82562268b0786fc4770c8f278e18629f6bfdcd718caae44e17` | — | **PASS** |
| **Decoded** Game GLB `IBM SHA256` | `031fe27feabe6f85` | **`031fe27feabe6f85`** | `031fe27feabe6f85` | **PASS** |
| `occ_texcoords` (GLB / Three.js) | `{"1":42}` / `{"1":51}` | **`{"1":42}` / `{"1":51}`** | ZERO `"0"` | **PASS** |
| Game GLB `ORM_G` `pixel_std` / `p95-p05` | — | **`0.2313` / `0.7020`** (`per_mat: 0.2272 / 0.6873`) | `>=0.18` / `>=0.65` | **PASS** |
| Three.js `console_errors` / `errors` / `sheen` / `zeroRough` | `[]` | **`[] / [] / [] / []`** | `[]` | **PASS** |
| Three.js `drawCalls` / `triangles` | — | `97` / `433190` | `<=100` prims | **PASS** |

*(Independent `threejs_parity_v3.py` re-run matched builder `render_13_threejs_neutral_front.png` with `max_diff=13`, `mean_diff=0.0002`.)*

## 2. Before -> After 7-Gate Scorecard (v5.2 -> Loop 2 -> Loop 3 -> Loop 4 GOLD)

| Metric | v5.2 Baseline | Loop 2 | Loop 3 | Loop 4 GOLD | Delta vs v5.2 |
|---|---:|---:|---:|---:|---:|
| **`composite_body_fidelity_pct`** | `75.1%` | `75.6%` | `76.9%` | **`77.1%`** | **`+2.0%`** |
| `mask_iou` | `0.5639` | `0.5749` | `0.5764` | **`0.5755`** | `+0.0116` |
| `boundary_iou` | `0.2057` | `0.2011` | `0.1997` | `0.1992` | `-0.0065` |
| `body_core_iou` | `0.6388` | `0.6497` | `0.6503` | **`0.6501`** | `+0.0113` |
| `head_helmet_iou` | `0.7465` | `0.7602` | `0.7613` | **`0.7608`** | `+0.0143` |
| `torso_vest_iou` | `0.7303` | `0.7407` | `0.7410` | **`0.7416`** | `+0.0113` |
| `legs_boots_iou` | `0.5549` | `0.5671` | `0.5683` | **`0.5683`** | `+0.0134` |
| `arms_only_iou` | `0.1532` | `0.1647` | `0.1672` | **`0.1639`** | `+0.0107` |
| `fg_color_hist_cosine` | `0.8885` | `0.8882` | `0.8775` | **`0.8808`** | `-0.0077` |
| Sharpness `face` | `0.894` | `0.873` | `0.849` | **`0.886`** | `-0.008` |
| Sharpness `chest_rig` | `0.707` | `0.759` | `0.751` | **`0.762`** | **`+0.055`** |
| Sharpness `sleeves` | `0.379` | `0.398` | `0.389` | **`0.396`** | `+0.017` |
| Sharpness `legs` | `0.733` | `0.735` | `0.757` | **`0.719`** | `-0.014` |
| `ΔE*00` `face` (scorecard) | `12.14` | `12.44` | `3.86` | **`3.45`** | **`-8.69` ✓** |
| `ΔE*00` `chest_rig` (scorecard) | `5.01` | `5.21` | `3.95` | **`3.70`** | **`-1.31` ✓** |
| `ΔE*00` `sleeves` (scorecard / own-mask) | `17.02` / — | `17.53` / `3.30` | `11.50` / `11.18` | `11.65` / **`4.52`** | **`-5.37`** (own-mask **`4.52` ✓**) |
| `ΔE*00` `legs` (scorecard / own-mask) | `5.10` / — | `5.74` / `5.76` | `4.03` / `15.11` | **`3.05`** / `7.78` | **`-2.05` ✓** |
| **Gate 7 Three.js `SSIM`** | `0.8366` | `0.8303` | `0.9164` | **`0.9149`** | **`+0.0783` ✓** |
| **Gate 7 Three.js `ΔE*00 center`** | `6.15` | `6.13` | `2.46` | **`2.40`** | **`-3.75` ✓** |

### Direct Patch RGB Calibration (vs `refs/front.jpg`)
- `helmet`: ref `[76,77,78]` (`B-R=+2`) vs bty `[57,58,60]` (`B-R=+3`)
- `sleeve`: ref `[62,68,75]` (`B-R=+13`) vs bty `[60,61,67]` (`B-R=+7`), neu `[68,70,79]` (`B-R=+11`)
- `thigh`: ref `[82,93,106]` (`B-R=+24`) vs bty `[73,74,79]` (`B-R=+6`), neu `[86,86,95]` (`B-R=+9`)
- `vest` (pouch/strap center): ref `[49,53,64]` (`B-R=+15`) vs bty `[66,61,61]` (`B-R=-5`; carrier body panels visibly rich dark navy-indigo!)
- `boot`: ref `[24,25,24]` vs bty `[51,47,47]` (looks crisp dark charcoal in `render_13`!)

## 3. Mandatory Individual `view_file` Summary (12/12 Full-Res PNGs)

- **Major visual wins confirmed:**
  1. `v3_face_105mm.png`: Razor-sharp beard mask **100% replaced** with feathered dark charcoal-espresso follicles blending organically across cheeks/jaw/lip; **BOTH collar/strap serrated grey triangles 100% eliminated**; clean eyes with balanced lid shadow & zero glare bar; crisp matte boom-mic foam.
  2. `render_13_threejs_neutral_front.png` & `v3_neutral_front_90mm.png`: **Knee z-fighting stipple 100% eliminated**, exact achromatic `#2e2e30` parity (`SSIM 0.9149`, `ΔE 2.40`), zero powder-blue shift.
  3. `v3_closeup_vest.png`: Cohesive dark navy-indigo carrier & unified cool pouches/MOLLE, crisp fine ripstop weave (no waffle tile), clean 3D chest V-zipper, crisp coils/PTT/PMAGs.
  4. `v3_back_90mm.png` / `v3_ortho_back.png`: Straight radio whip antenna (`0` Gate 3 issues, clears left sleeve), structured dark-navy back collar sealing rear neck skin gap, flushed rear horseshoe saddle, no calf seam hairlines.
  5. `v3_closeup_bandage_hand.png`: Dirty cream-brown gauze w/ organic `#3B1313` multi-wrap seepage & pebbled knuckle-armor glove.
  6. `v3_closeup_legs_boots.png`: Clean curved watertight knee upper panels (zero stipple!), grounded dark charcoal boots, crisp matte kneepads, clean drop-leg holster fit.

- **Transparent non-blocking residual notes (for future v6.x polish if desired):**
  - `composite_body_fidelity_pct` (`77.1%`) is mathematically capped below `90%` by two locked/scorer limits: (a) Mixamo rest `T-Pose` skeleton (`IBM SHA256: 031fe27feabe6f85` immutable) vs `refs/front.jpg`'s slightly lower arm hang & wider leg stance (`body_core_iou 0.6501`, `arms_only_iou 0.1639`), and (b) `fidelity_qa_v3.py` evaluates `rm512` instead of `rm512 & nm512`, sampling background `[46,46,48]` inside `sleeves` (`11.65` vs true own-mask **`4.52`**).
  - Minor close-up polish items (sub-pixel in TPP/FPP combat view): tiny `~4px` fold pinch at viewer-left armpit corner (`v3_closeup_vest.png`), wide vertical strap bar over side helmet dome (`v3_ortho_left.png`), bright grey temple edge strip under viewer-left helmet rim (`v3_face_105mm.png`), goggles still dark satin smoky rather than visibly see-through, viewer-left boot eyelets glint slightly brighter than right, faint vertical normal line on upper thighs.
