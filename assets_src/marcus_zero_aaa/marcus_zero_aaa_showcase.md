# Sgt. Marcus "Zero" Cole — v6.0 GOLD (`v3.0` Fidelity Upgrade)

> **Status:** **GOLD APPROVED** (`@marcus-qa` `#18`) & promoted to [marcus_zero_aaa.glb](file:///home/antigravity/daniyung07/false-positive/public/assets/models/marcus_zero_aaa.glb) (`16.99 MB`, `93` prims, `53/53` exact legacy Mixamo bones, decoded `IBM SHA256: 031fe27feabe6f85` unchanged, SHA256 `990fefed52743e82562268b0786fc4770c8f278e18629f6bfdcd718caae44e17`). Legacy `marcus_swat.glb` untouched; v5.2 backup preserved at `dist/marcus_zero_v52_backup.blend`.

## Before (`v5.2`) → After (`v6.0` Loop 4) Seven-Gate Scorecard

| Gate | Metric | v5.2 Baseline | **v6.0 GOLD** | Delta / Status |
| :--- | :--- | :---: | :---: | :--- |
| **Composite** | `composite_body_fidelity_pct` | `75.1%` | **`77.1%`** | **`+2.0%`** (bounded by locked T-pose `IBM`) |
| **1 — Silhouette** | `mask_iou` / `body_core_iou` | `0.5639 / 0.6388` | **`0.5755 / 0.6501`** | `+0.0116 / +0.0113` (all regions up) |
| **1 — Regions** | `head / torso / legs / arms` IoU | `0.7465 / 0.7303 / 0.5549 / 0.1532` | **`0.7608 / 0.7416 / 0.5683 / 0.1639`** | All 4 regions improved |
| **3 — Palette** | `fg_color_hist_cosine` | `0.8885` | `0.8808` | `-0.0077` (desaturated slate parity) |
| **4 — Sharpness** | `face / chest_rig / sleeves / legs` | `0.894 / 0.707 / 0.379 / 0.733` | **`0.886 / 0.762 / 0.396 / 0.719`** | **`chest_rig` `+0.055` PASS (`>=0.75`)** |
| **5 — Color ΔE*00** | `face / chest_rig / sleeves / legs` | `12.14 / 5.01 / 17.02 / 5.10` | **`3.45 / 3.70 / 11.65 (own 4.52) / 3.05`** | **`-8.69 / -1.31 / -5.37 / -2.05`** |
| **5 — Dispersion** | Post-export `std(ORM_G)` / `p95−p05` | `0.2293 / 0.6980` | **`0.2313 / 0.7020`** | **PASS (`>=0.18 / >=0.65`)** |
| **6 — Rig / GLB** | Size / Prims / Bones / `aoTexCoord` | `17.37 MB / 92 / 53 / {"1":42}` | **`16.99 MB / 93 / 53 / {"1":42}`** | **PASS (`0` issues across 387 meshes, `5/5` poses)** |
| **7 — Three.js** | `SSIM` / `ΔE*00 center` vs Blender Neutral | `0.8366 / 6.15` | **`0.9149 / 2.40`** | **PASS (`+0.0783 SSIM`, `-3.75 ΔE`, `aoChannels {"1":51}`)** |

## Key v6.0 Upgrades Landed

- **Zero Hard Gate Defects (`all_passed: true` across ALL 387 meshes):** Closed watertight `Pants_KneeUpperPanel_L/R` (`-1.4 mm` solidify, `nm=0`, `zero_area=0`, eliminating Three.js knee stipple completely); cleaned `Helmet_Velcro_Panels` (`zero_area=0`), `Pants_Inseam_L/R` & `Pants_Outseam_L/R` (`nm=0`, `zero_area=0`), and `Vest_Antenna_Whip_Left` end caps (`ngons>4=0`).
- **Stage B Proportions & Anatomy:** Straight vertical whip antenna cleared behind left shoulder; raised structured dark-navy back collar closing rear-neck skin gap; tucked `Shirt_Knit_Torso` eliminating serrated collar-corner triangles on both sides; sculpted stronger jaw/brow/eye sockets; flushed `Pants_Rear_HorseshoeSaddle` & rounded `Vest_RearPack_Body`.
- **Stage C–D Face, Hair/Stubble & Weathered PBR:** Replaced hard-edged beard mask with organic directional charcoal-espresso salt-and-pepper follicles (`face ΔE*00: 12.14 → 3.45`!) + blurred baked beard-border ridge in normal map; balanced lid-shadowed hazel eyes; translucent smoked anti-glare goggles (`alpha=0.46, R=0.14`); dead-matte boom-mic foam; 3× finer `1.5 mm` military ripstop weave; desaturated weathered slate uniform (`neu_sleeve B-R=+11` vs ref `+13`) + cohesive dark navy-indigo vest/pouches; dirty multi-wrap `#3B1313` bloodied gauze + pebbled knuckle glove; deep charcoal-black boots; achromatic `#2e2e30` D65 neutral parity pass (`SSIM 0.9149`, `ΔE 2.40`).
- **Render Acceleration:** Rendered full 11-shot Cycles `1024×1024` verification suite on **Colab Tesla T4 `OPTIX` GPU** in `79.4s`.

## Individual Full-Resolution Proofs (`1024×1024`, NO grids)

- [v3_front_90mm.png](renders/v3_front_90mm.png)
- [v3_three_quarter_90mm.png](renders/v3_three_quarter_90mm.png)
- [v3_back_90mm.png](renders/v3_back_90mm.png)
- [v3_face_105mm.png](renders/v3_face_105mm.png)
- [v3_closeup_vest.png](renders/v3_closeup_vest.png)
- [v3_closeup_bandage_hand.png](renders/v3_closeup_bandage_hand.png)
- [v3_closeup_legs_boots.png](renders/v3_closeup_legs_boots.png)
- [v3_neutral_front_90mm.png](renders/v3_neutral_front_90mm.png)
- [render_13_threejs_neutral_front.png](renders/render_13_threejs_neutral_front.png)
- [v3_ortho_front.png](renders/v3_ortho_front.png) | [v3_ortho_left.png](renders/v3_ortho_left.png) | [v3_ortho_back.png](renders/v3_ortho_back.png)
