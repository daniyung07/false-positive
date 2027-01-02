# Elena "Sentry" Vance — v2.0 GOLD (`v3.0` Fidelity Upgrade)

> **Status:** **GOLD APPROVED** (`@elena-qa` `#35`) & promoted to [elena_vance_aaa.glb](file:///home/antigravity/daniyung07/false-positive/public/assets/models/elena_vance_aaa.glb) (`17.05 MB`, `54` prims, `53/53` exact legacy Mixamo bones, decoded `IBM SHA256: 24e828692a2f4ea671256954422b64a7cb2af8a14c276adfbc90b49ffc644dd3` unchanged, SHA256 `8ae2137b420d97163985efb30c30aabd4c0817420af40d9ddd132df2fc0a2e0c`). Legacy `elena_breacher.glb` untouched; v1 backup preserved at `dist/elena_vance_v1_backup.blend`.

## Before (`v1`) → After (`v2.0` Loop 6) Seven-Gate Scorecard

| Gate | Metric | v1 Baseline | **v2.0 GOLD** | Delta / Status |
| :--- | :--- | :---: | :---: | :--- |
| **Composite** | `composite_body_fidelity_pct` | `54.8%` | **`70.4%`** | **`+15.6 pts`** |
| **1 — Silhouette** | `mask_iou` / `body_core_iou` / `head_iou` | `0.3917 / 0.4445 / 0.5614` | **`0.3978 / 0.4518 / 0.5723`** | All improved |
| **2 — Palette** | `fg_color_hist_cosine` / `fg_ssim` | `0.5908 / 0.1922` | **`0.8372 / 0.2006`** | **`+0.2464`** |
| **4 — Sharpness** | `face / chest_rig / sleeves / legs` | `1.536 / 0.945 / 0.267 / 1.052` | **`1.379 / 0.684 / 0.237 / 0.820`** | Clean non-blotchy ripstop |
| **5 — Color ΔE*00** | `face / chest_rig / sleeves / legs` | `14.43 / 1.10 / 10.50 / 8.81` | **`4.76 / 1.35 / 2.64 / 2.42`** | **`face -9.67`, `sleeves -7.86`, `legs -6.39`** |
| **5 — Dispersion** | Embedded GLB `ORM_G std` / `p95−p05` | — | **`0.2034 / 0.6667`** | **PASS (`>=0.18 / >=0.65`, `0` `<0.045`)** |
| **6 — Rig / GLB** | Size / Prims / Bones / `aoTexCoord` | `15.96 MB / 54 / 53 / none` | **`17.05 MB / 54 / 53 / {"1":29}`** | **PASS (`0` issues across 222 meshes, `5/5` poses)** |
| **7 — Three.js** | `SSIM` / `ΔE*00 center` vs Blender Neutral | `0.3312 / 10.46` | **`0.9369 / 1.97`** | **PASS (stretch `>=0.92`, `aoChannels {"1":31}`)** |

## Key v2.0 Upgrades Landed

- **Zebra-Free `960×960` Contact AO (`UV_AO` / `TEXCOORD_1`):** Eliminated double-wall solidified CBRN cloth self-intersection by enforcing strictly non-negative outward-only crease crests (`fwave ∈ [0,1], disp >= 0.0`) + `max_indent_m=0.0018`, baking 1 shared `960×960` 96-spp Contact AO atlas with `<mat>_NoAO` isolation (`occlusion_texcoords: {"1": 29}`, Three.js `aoChannels: {"1": 31}`, `0` duplicate mats).
- **Hair, Face & Eyes:** Rebuilt exact 2-manifold `HairScalpCap` (`ear_hits=0`, zero right-ear piercing, removed choppy sawtooth fringe tabs) with 2048px dark chestnut-espresso combed radial strands + lush cascading `MASK` ponytail (`alphaMode: MASK, alphaCutoff: 0.45, doubleSided: true`, `ponyCan = 15.9–28.2 mm` across all 5 poses, no pale grey sheen tips); warm sun-weathered facial skin (`face ΔE*00: 14.43 → 4.76`), calm desaturated steel blue-grey almond eyes with `0.52` upper-lid shadow.
- **Rugged CBRN Ripstop, Asymmetry & Weathering:** Clean grounded dark charcoal-slate fine ripstop weave (removed cloudy camo mottling), continuous vertical stitched `FlyPlacket` + `FlyBarTack` up to belt buckle, smoothed unbroken yellow piping, relaxed athletic waist, slimmed flat boots (`min_z = 0.000000 m`), scuffed dark brushed gunmetal twin canisters, muted crimson 12ga shotgun hulls + tarnished brass rims, dark `#3B4236` olive harness, exact L/R asymmetry preserved (`3` mag + `2` cargo L; `4` shells + empty MOLLE holster R).
- **ORM Gutter Fill:** Filled UV gutters (`G<0.055 → 0.62`) on `GloveShell` & `HandSkin` (`0` embedded roughness texels `<0.045`).

## Individual Full-Resolution Proofs (`1024×1024`, NO grids)

- [v3_front_90mm.png](renders/v3_front_90mm.png)
- [v3_three_quarter_90mm.png](renders/v3_three_quarter_90mm.png)
- [v3_back_90mm.png](renders/v3_back_90mm.png)
- [v3_face_105mm.png](renders/v3_face_105mm.png)
- [v3_closeup_chest_harness.png](renders/v3_closeup_chest_harness.png)
- [v3_closeup_back_canisters.png](renders/v3_closeup_back_canisters.png)
- [v3_closeup_belt_shells_holster.png](renders/v3_closeup_belt_shells_holster.png)
- [v3_closeup_legs_boots.png](renders/v3_closeup_legs_boots.png)
- [v3_neutral_front_90mm.png](renders/v3_neutral_front_90mm.png)
- [render_13_threejs_neutral_front.png](renders/render_13_threejs_neutral_front.png)
- [v3_ortho_front.png](renders/v3_ortho_front.png) | [v3_ortho_left.png](renders/v3_ortho_left.png) | [v3_ortho_back.png](renders/v3_ortho_back.png)
