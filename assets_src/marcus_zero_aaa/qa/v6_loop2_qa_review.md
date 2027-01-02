# Sgt. Marcus "Zero" Cole v6 — Independent QA Review (Loop 2)

**Verdict: `[rework]`** — Hard Gate 3 topology FAILED (`3` objects), severe WebGL2 z-fighting stipple on `Pants_KneeUpperPanel_L/R`, and perceptual/visual fidelity is only `75.6%` (`+0.5%` vs v5.2 `75.1%`).

## 1. Automated Hard Gates Summary (Loop 2)

| Gate / Check | Baseline v5.2 | Loop 2 | Threshold | Status |
|---|---|---|---|---|
| Blender Gate 1 `material_slot_usage` | pass | `pass` (`[]`) | `pass` | PASS |
| Blender Gate 2 `stray_render_objects` | pass | `pass` (`[]`) | `pass` | PASS |
| Blender Gate 3 `topology_and_ngons` | — | **`FAIL` (3 objs)** | `0` issues | **FAIL** |
| Blender Gate 7 `skin_weights_and_bounds` | pass | `pass` (`[]`) | `pass` | PASS |
| Blender Gate 8 `motion_check_velocity` | pass | `pass` (`[]`) | `pass` | PASS |
| `WORLD_BAD_LR` (`\|wx\| > 0.025m`) | `0` | `0` | `0` | PASS |
| `non_manifold_edges (>2)` | `0` | `0` | `0` | PASS |
| `data.name == obj.name` / bad names | `0` | `0` / `[]` | `0` / `[]` | PASS |
| `sheen==0`, `rough>=0.045`, `coat>=0.045` | pass | `[] / [] / []` | `[]` | PASS |
| `min_z` / `deform_bones` / `HeadTop_End` | `0.0` / `53` / `true` | `0.0` / `53` / `true` | `0.0` / `53` / `true` | PASS |
| 5-Pose RAM Stress Test (`v6_deformation_audit.json`) | `5/5` | `5/5` (`drift<=0.0043mm`, `p99<=2.282`) | `5/5` | PASS |
| Game GLB Size / Prims / Skins / Bones | `17.37 MB` / `92` / `1` / `53` | `16.98 MB` / `92` / `1` / `53` | `<=18 MB` / `<=100` / `1` / `53` | PASS |
| Decoded Game GLB `IBM SHA256` | `031fe27feabe6f85` | `031fe27feabe6f85` | `031fe27feabe6f85` | PASS |
| `occlusion_texcoords` (GLB / Three.js) | `{"1":42}` / `{"1":51}` | `{"1":42}` / `{"1":51}` | ZERO `"0"` | PASS |
| `duplicate_material_names` / `sheen_materials` | `[]` / `[]` | `[]` / `[]` | `[]` / `[]` | PASS |
| Game GLB `ORM_G` std / `p95-p05` | — | `0.2327` / `0.7098` | `>=0.18` / `>=0.65` | PASS |
| Three.js `console_errors` / `zeroRough` | `[]` / `[]` | `[]` / `[]` | `[]` / `[]` | PASS |

*(Independent `threejs_parity_v3.py` re-run matched builder `render_13_threejs_neutral_front.png` with `mean_diff = 0.0001`.)*

### Hard Gate 3 Failure Details (`qa/v3_master_metrics.json`)
- `Pants_KneeUpperPanel_L`: `zero_area_faces: 10` (also coplanar z-fighting in Three.js!)
- `Pants_KneeUpperPanel_R`: `zero_area_faces: 3` (also coplanar z-fighting in Three.js!)
- `Vest_Antenna_Whip_Left`: `max_gon_verts: 20`, `ngons_over_limit: 2` (20-gon cylinder end caps)

## 2. 7-Gate Scorecard (v5.2 Baseline -> Loop 2)

| Metric | v5.2 Baseline | Loop 2 | Target | Status |
|---|---|---|---|---|
| `composite_body_fidelity_pct` | `75.1%` | `75.6%` | `>= 90%` (dramatic gain) | FAIL |
| `mask_iou` / `body_core_iou` | `0.5639` / `0.6388` | `0.5749` / `0.6497` | `body_core >= 0.78–0.80` | FAIL |
| `head_helmet_iou` | `0.7465` | `0.7602` | — | +0.014 |
| `torso_vest_iou` | `0.7303` | `0.7407` | — | +0.010 |
| `legs_boots_iou` | `0.5549` | `0.5671` | `>= 0.72` | FAIL |
| `arms_only_iou` | `0.1532` | `0.1647` | — | weak |
| `fg_color_hist_cosine` | `0.8885` | `0.8882` | `>= 0.93` | FAIL |
| `sharpness`: `face / chest / sleeves / legs` | `0.894 / 0.707 / 0.379 / 0.733` | `0.873 / 0.759 / 0.398 / 0.735` | `sleeves >= 0.75` | FAIL |
| `ΔE*00`: `face / chest / sleeves / legs` | `12.14 / 5.01 / 17.02 / 5.10` | `12.44 / 5.21 / 17.53 / 5.74` | `4.5 / 3.5 / 5.0 / 4.0` | FAIL |
| Gate 7 `SSIM` / `ΔE_center` | `0.8366` / `6.15` | `0.8303` / `6.13` | `SSIM >= 0.88` (stretch `0.92`) | FAIL |

### Diagnostic Root Cause of `v3_neutral_front_90mm` Crop Shift & Warm Tint
- `ref_front` foreground bbox: `(40, 44, 982, 987)`; `v3_ortho_front` alpha bbox: `(69, 79, 954, 962)`.
- `v3_neutral_front_90mm` segmented bbox: **`(6, 6, 930, 949)`** because the studio cyclorama top-left corner is `[20, 16, 20]` while bottom-left floor hits `[77, 70, 69]`! That pushed Marcus's sleeves down to `y=[135, 169]` vs ref `[102, 174]`, causing `fidelity_qa_v3.py` (which evaluates `rm512` rather than `rm512 & nm512`) to sample dark background `[33, 27, 30]` in `sleeves` (`inter_px=562/3785`, bogus `ΔE=17.53` vs own-mask `3.30`).
- **Real color cast:** `v3_neutral_front_90mm` background is warm reddish-grey (`[49, 43, 45]` corners, `[32, 27, 29]` mid-left), shifting `a*` to `+2.5..+3.4` across legs/chest/sleeves vs `refs/front.jpg` neutral cool-charcoal (`a* = -0.5..+0.1`).
- **Direct patch RGB vs `refs/front.jpg` (1024×1024):**
  - `helmet`: ref `[76, 77, 78]` vs bty `[57, 57, 63]` (slightly too dark)
  - `vest`: ref `[49, 53, 64]` (cool dark navy-indigo!) vs bty `[66, 61, 59]` (warm flat charcoal-brown!)
  - `thigh`: ref `[82, 93, 106]` (rich weathered slate-blue!) vs bty `[64, 68, 76]` (duller/flatter!)
  - `boot`: ref `[24, 25, 24]` (deep charcoal-black leather!) vs bty `[52, 48, 48]` (**2× too bright brown-grey!**)

## 3. Mandatory Individual `view_file` Defect List (12/12 Full-Res PNGs Inspected)

1. **`Vest_Antenna_Whip_Left` (Gate 3 FAIL):** Visually straight and clears left shoulder (`PASS` shape), but ends in 20-gon caps (`ngons_over_limit: 2`). Triangulate / poke / grid-fill both caps to `<= 4`-gons.
2. **`Pants_KneeUpperPanel_L/R` (Gate 3 FAIL + Severe Three.js Stipple):** `10` / `3` zero-area faces + nearly coplanar overlap with `Pants_MainShell` causing heavy black/grey pixelated checkerboard z-fighting across both upper knees in `render_13_threejs_neutral_front.png`. Rebuild cleanly with zero degenerate faces and offset **`+2.5–4.0 mm` outward** along vertex normals (or indent underlying pant verts `-3 mm` cleanly) with crisp stitched border.
3. **`v3_face_105mm.png` — Hard Beard Mask, Eyes, Lips, Nose, Collar Clip:**
   - **Hard-edged painted beard border** still cuts abruptly along both cheeks/jawline; warm tan/sandpaper color lacks dark charcoal/espresso salt-and-pepper follicle fade (needs soft alpha-feathered follicle micro-strands blending organically into cheeks, sideburns, and upper neck).
   - **Facial anatomy/expression:** Nose bridge too flat/broad; glabella frown, crow's feet, cheekbones, and nasolabial lines too soft; lips lack subtle desaturated vermilion/parting contrast (reads stylized/mannequin vs weathered 40-year-old veteran scowl in `refs/front.jpg`).
   - **Eye asymmetry & sclera glare:** Viewer-left eye shows bright white nasal wedge & misaligned gaze; viewer-right eye has harsh flat white horizontal highlight across upper iris/sclera (`face sclera L p95=111, R p95=28` in sample box — visually stark contrast!). Soften upper-eyelid ambient shadow across both eyes evenly, refine iris gaze convergence, remove rectangular headlight reflection on sclera.
   - **Collar wing interpenetration:** Sharp serrated grey triangles poke through at **BOTH** left and right collar/shoulder-strap junctions (prominent viewer-left near left strap in `v3_face_105mm.png` and `v3_closeup_vest.png`). Pull/tuck collar wing lower edge beneath straps cleanly (zero triangle poke).
   - **Helmet temple strip:** Bright flat grey vertical strip peeks out on viewer-left temple just under the helmet rim.
   - **Goggles:** Still opaque dark blue-slate plastic with blurry white softbox bar reflection — needs genuine translucent anti-glare smoked ballistic lens (`alpha ~0.55–0.62`, faint brow/gasket cavity depth visible behind lens, minimal specular hotspot!).
4. **`v3_closeup_vest.png` — Armpit Tearing, Giant Ripstop Grid, Vest Palette, Belt:**
   - **Armpit under-sleeve torn mesh shards:** Jagged serrated triangles jut out under **BOTH** left and right armpits where `Shirt_Sleeve_L/R` meets the knit torso side panel. Clean/smooth armpit seam loop & tuck inside torso panel!
   - **Oversized wavy ripstop normal:** Grid squares on shoulders/sleeves look huge (~4–6 mm bathroom-tile waffle pattern) and stretch awkwardly over deltoids. Scale ripstop micro-weave UV/normal frequency **3–4× finer** (`1–2 mm` weave) and soften bump so creases dominate over grid tiles!
   - **Vest/Pack/Patch color:** Shift plate carrier + pouches + rear pack from warm charcoal-grey `[66, 61, 59]` to **deep dark navy-indigo 1000D Cordura (`[44, 50, 62]` lit target)** matching `refs/front.jpg`, with subtle edge dust wear; weather chest flag patch (muted olive-tan grime); lighten belt buckle slightly from crushed `#020202` with subtle metallic chamfer wear; give chest V-zipper actual 3D seam/pull relief instead of a drawn black line.
5. **`v3_closeup_legs_boots.png` & `v3_front_90mm.png` — Sharpness, Vertical Stripes, Pants & Boots:**
   - **Vertical corduroy-like stripe artifact** on front thighs/pelvis (stretched normal/weave mapping). Remove/re-bake cleanly with fine uniform ripstop + diagonal tension folds.
   - **Sleeve & pant fold sharpness (`sleeves: 0.398`):** Upper arms look like smooth lumpy bubbles with soft ridges; lower calves look puffy marshmallow tubes. Sculpt **crisp asymmetric angled compression creases** (elbow pinch, forearm gather, thigh lap creases, knee side-drape, boot-top blousing folds) + **high-contrast AO crevice darkening** so `sleeves` sharpness jumps sharply toward `>= 0.75`!
   - **Pants silhouette (`legs_boots_iou: 0.567`):** Slightly widen thigh/cargo/calf volume (`ref` spans `18 px` wider at upper thigh `y=300`, `11 px` wider at lower calf `y=420` in `512px` normalized frame) while keeping bones 100% locked (`IBM SHA256: 031fe27feabe6f85`).
   - **Pants palette & grime:** Lift weathered slate-blue toward `refs/front.jpg` `[82, 93, 106]` midtones with deep dark navy crevices & mottled mud/dust weathering on lower shins and kneepads.
   - **Boots:** Deepen vamp/shaft/toe from bright flat brown-grey `[52, 48, 48]` to rich weathered **charcoal-black leather `[24, 25, 24]`** with oiled vamp creases, tongue gusset folds, eyelet metal parity on both boots, subtle welt seam relief, and ochre dust in lug treads.
6. **`v3_closeup_bandage_hand.png`:**
   - Glove geometry/knuckle leather looks great (`PASS`).
   - Bandage reads like chunky smooth clay strips with one rigid painted vertical red stripe. Layer thin frayed woven gauze overlap relief, grime/dust tint (dirty cream-brown, not clean beige), and irregular fibrous `#3B1313` arterial blood seepage spreading across multiple wrap layers along weave grain. Refine rolled sleeve cuff edge with crisp seam hem stitch & wrinkles (less rigid plastic pipe ring).
7. **`v3_back_90mm.png`, `v3_ortho_back.png`, `v3_ortho_left.png`:**
   - **Rear pants horseshoe saddle (`Pants_Rear_HorseshoeSaddle`)** looks like a giant pinched kidney/chaps outline with harsh black shadow in the crotch crease — flatten/flush seam cleanly with subtle flat stitching like `refs/back.jpg`.
   - **Rear MOLLE pack** reads as a flat rigid lunchbox with smooth horizontal rubber bars — round/soften silhouette, add Cordura gusset folds, top grab-handle drape, vertical stitched tack columns, and dark navy-indigo Cordura color matching front vest.
   - **Helmet side block in `v3_ortho_left.png`:** Wide flat black vertical rectangular bar/strip sits abruptly over the side dome/goggle rail — conform smoothly to helmet rail curvature & refine Velcro/strap silhouette to match `refs/left_profile.jpg`.
   - **Lower-leg outer/inner thin hairline edges** visible on `v3_ortho_front.png` & `v3_ortho_back.png` calves — inspect & clean floating seam/double-shell offset lines along calf edges.
   - **Back collar:** Covers rear neck cleanly (`PASS` coverage!), slightly taper boxy outer shoulders into smooth folded combat-shirt collar contour.
8. **Cyclorama Neutral Lighting & Three.js Parity (Gate 7 `0.8303 -> >= 0.88`):**
   - `v3_neutral_front_90mm.png` has warm magenta-brown tint + steep dark-top/bright-bottom gradient (`[20,16,20]` -> `[77,70,69]`) that breaks `_segment_ref_mask` (`n_box=[6,6,930,949]`) AND costs huge SSIM against Three.js flat neutral grey (`[46,46,48]`). Switch `render_v3_marcus.py` neutral pass (if allowed under `assets_src/marcus_zero_aaa/`) to a clean **neutral achromatic grey (`~[46,46,48]`, minimal vignette)** matching Three.js neutral studio background + white/D65 neutral light balance! (Verify zero color-cast `|a*| <= 0.5` on background!)
