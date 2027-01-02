# Dr. Clara "Catalyst" Reyes — `v3.0-checkpoint` Showcase & QA Report

> **Status:** **`v3.0-checkpoint` — Gate 6 Runtime & Rig Hygiene PASS; GOLD Held at `MAX_LOOPS = 5` by independent `@qa-gatekeeper` audit (board `#8`).**
> Not promoted as GOLD; ships major verified upgrades over `v2` (`Contact AO`, `Resp_NeckStrap`, `Pants_MainShell` stretch fix, hazel-brown eyes, rusty-arterial coat blood, poplin scrubs, ripstop pants, `88` DC, `16.1 MB`, `0` console errors) while clearly documenting the `v3.1` backlog.

## Before (`v2`) → After (`v3.0-checkpoint`) — 7-Gate Scorecard

| Metric / Gate | `v2` Baseline | `v3.0-checkpoint` (L5) | Delta / Target |
|---|---:|---:|---|
| **Composite Fidelity %** | `73.5%` | **`74.8%`** | `+1.3%` (GOLD held by QA) |
| **Gate 1 — `body_core_iou`** | `0.5939` | **`0.6131`** | `+0.0192` (target `>= 0.80`) |
| **Gate 1 — `head_helmet_iou`** | `0.5916` | **`0.6210`** | `+0.0294` |
| **Gate 1 — `torso_vest_iou`** | `0.6758` | **`0.6993`** | `+0.0235` |
| **Gate 1 — `legs_boots_iou`** | `0.5433` | **`0.5552`** | `+0.0119` |
| **Gate 2–3 — `fg_color_hist_cosine`** | `0.7545` | **`0.8019`** | `+0.0474` (target `>= 0.93`) |
| **Gate 4 — Micro-Sharpness (`face / chest / sleeves / legs`)** | `0.889 / 0.724 / 0.661 / 0.836` | **`0.822 / 0.691 / 0.802 / 0.777`** | `sleeves +0.141`, `chest < 0.75` |
| **Gate 5 — Zone ΔE*00 (`face / chest / sleeves / legs`)** | `11.41 / 7.67 / 9.37 / 4.65` | **`11.56 / 8.75 / 9.56 / 4.94`** | target `<= 3.5` |
| **Gate 6 — Runtime GLB Size / Prims** | `15.42 MB` / `99` | **`16.10 MB` / `78`** | PASS (`<= 18 MB`, `<= 100`) |
| **Gate 6 — Bones / `skins` / `IBM SHA256`** | `53` / `1` / `6b011dfa9ae30062` | **`53` / `1` / `6b011dfa9ae30062`** | **PASS (unchanged, `HeadTop_End`)** |
| **Gate 6 — `occlusion_texcoords` / `aoChannels`** | `{}` (`0` AO) | **`{"1": 26}` / `{"1": 26}`** | **PASS (zero `"0"`)** |
| **Gate 6 — `COLOR_0` / Dup Mats / Sheen / Regex** | `—` | **`1` / `[]` / `[]` / `[]`** | **PASS** |
| **Gate 6 — Roughness Dispersion (`std` / `p95−p05`)** | `—` | **`0.2455` / `0.7176`** | **PASS (`>= 0.18` / `>= 0.65`)** |
| **Gate 7 — Three.js Neutral Parity (`SSIM` / `ΔE*00_center`)** | `0.867` / `6.34` | **`0.8542` / `6.41`** | `88` DC, `0` console errors |

**Promoted Runtime GLB:** `public/assets/models/clara_reyes_aaa.glb` (`16.10 MB`, `SHA256: 4b84d646931c393b3b56ade78e13e3730dbed45b6f8fc449c35b9feda675b6d5`)

## Verified Loop 5 Fixes
- **Contact AO Atlas (`clara_contact_ao_960.png`, `960×960`, `96 spp`, `distance=0.055 m`):** Replaced inward-normal heuristic with a 3-ray `0.012 m` combined-scene BVH buried-face detector (`buried_polys_pct=45.81%`, `lift_zone_texels_pct=66.21%`) and fixed the Blender `packed_file` overwrite bug. Verified **PACKED** inside `dist/clara_reyes_export_ao.blend`: `min=0.2784`, `p50=0.8196`, `mean=0.8326`, `frac<=0.30=0.0754` (down from `0.5027` crushed floor in Loop 4!). Zero black outline halos; eliminated dark muddy crushing in Three.js `render_13_threejs_neutral_front.png`.
- **`Resp_NeckStrap` Fit:** Restricted shrinkwrap strictly to `Clara_HeadHairNeck` (`z=1.38..1.505`, `+6.5/+6.2 mm` post-smooth clearance, `3` passes at `0.35` lerp) — unbroken snug collar strap across face, left, and back views with zero floating wings or skin z-clipping.
- **Pose Stress (`5/5` PASS, `WORLD_BAD_LR=[]`):** `Pants_MainShell` crotch-guard restored stretch to v2 baseline — T-Pose `2.197`, Combat Idle `5.787` (was `9.657`), Deep Crouch `9.424` (was `15.071`), Stride `12.492` (was `23.649`), Rifle ADS `7.457` (was `13.149`); `collar=0`, `coat_ov=0`, `kp_ov=0`, `rigid<=0.00179 mm`.
- **Eyes, Vial Cap, Hair Cards, Blood & Armband:** Warm hazel-brown irises (`#4A3525`) with dark limbal ring; muted plum vial cap; ear-helix black clip gone and temple bare-skin triangle closed (`y < -0.024, z >= 1.568`); dilated v2 `hair_strand_alpha.png` (`r=2, g=0.55, frac>=0.45=0.375, MASK 0.45, doubleSided`); muted dried rusty-arterial coat blood (`*0.68, clip 0.72`) seamless across body→pocket; centered `"REYES"` armband legible in `v3_pose_combat_90mm.png`; poplin scrubs & ripstop pants; mottled suede boots grounded at `0.000 m`.

## Individual Full-Resolution `1024×1024` Verification Renders (NO Contact Grids)
- `renders/v3_front_90mm.png` — Front 90 mm beauty (`AgX - Punchy`)
- `renders/v3_three_quarter_90mm.png` — 3/4 90 mm beauty
- `renders/v3_back_90mm.png` — Back 90 mm beauty
- `renders/v3_face_105mm.png` — Face 105 mm macro close-up
- `renders/v3_ortho_front.png` — Orthographic front silhouette cutout
- `renders/v3_ortho_left.png` — Orthographic left silhouette cutout
- `renders/v3_ortho_back.png` — Orthographic back silhouette cutout
- `renders/v3_neutral_front_90mm.png` — Neutral parity front (`Khronos PBR Neutral`)
- `renders/v3_left_90mm.png` — Left profile 90 mm (`+90°` cyclorama sweep)
- `renders/v3_torso_90mm.png` — Chest rig / badge / vials / blood seam macro
- `renders/v3_legs_boots_90mm.png` — Thigh straps / kneepads / grounded boots macro
- `renders/v3_pose_combat_90mm.png` — Grounded Deep Crouch combat stress pose
- `renders/render_13_threejs_neutral_front.png` — Live Three.js r187 neutral parity (`88` DC, `0` errors)
- `dist/textures/clara_contact_ao_960.png` — Shared `960×960` Contact AO atlas

## Validated `/learn` Lessons (Clara v3)
1. **Blender `packed_file` Silent Stale AO:** When a baker calls `img.pack()` before a downstream script modifies `img.pixels.foreach_set()`, Blender retains the packed buffer unless `img.unpack(method="REMOVE")` is called before `foreach_set()`, `update()`, `save()`, `pack()`. Always verify packed image statistics by re-opening `export_ao.blend`.
2. **BVH 3-Ray Buried-Face AO Mask:** Solidified garments, layered boots, gloves, and under-hair scalps have ~42–46% physically buried polygons that bake `raw_ao == 0.0`. Casting 3 short `0.012 m` outward rays against a combined scene `BVHTree` cleanly lifts buried polygons and their non-visible gutters (`>= 0.82`) while retaining genuine exterior Cycles crevices (`p50=0.82`, `mean=0.83`, `frac<=0.30=0.075`).
3. **Preserve `Specular IOR Level` in `flatten_image_material`:** Clara's `bake_and_export_glbs.py:flatten_image_material` resets `Specular IOR Level` to `0.50` (unlike Talia & Jax which preserve `spec_ior`), causing `Mat_Clara_HairBase` (`0.07 → 0.50`) and `Mat_Clara_HeadSkin` (`0.16 → 0.50`) to look glossy/grey inside `export_ao.blend` despite crisp matte albedos (`[0.093, 0.062, 0.043]`).
4. **Hair Card Alpha Under `MASK 0.45`:** Solid background veils turn curved hair strips into flat brown planks; sparse un-dilated strands get >70% erased. Horizontal `r=2` dilation + 5-tap smooth + `gamma=0.55` on art-directed strand alphas keeps individual fibers intact without creating solid blocks.
5. **Strap Shrinkwrap & Crotch Guard:** Restrict neck-strap shrinkwraps strictly to the bare neck BVH (`+6.2 mm` post-smooth) so straps never leap to lapels/shoulders; guard thigh-flare sculpts at `|x| > 0.028–0.078` to avoid doubling `Pants_MainShell` stride stretch.
6. **Decoded IBM Check on Meshopt GLBs:** Reading raw `bufferView` bytes in Python hashes compressed Meshopt payloads; always verify `IBM SHA256` from `@gltf-transform` decoded output (`optimize_clara_glb.cjs`).

## `v3.1` Targeted Backlog (To Reach 90%+ GOLD)
1. Preserve `Specular IOR Level` inside `assets_src/clara_reyes_aaa/assembly/bake_and_export_glbs.py:flatten_image_material` (fixes glossy cool-grey `HairBase` dome and cheek sheen immediately).
2. Rebuild full-dome 3-layer overlapping `MASK` hair cards replacing `Clara_HairScalpCap` and stepped v2 forehead bangs.
3. Remove duplicate lower-right paracord coil on dorsal pack (`v3_back_90mm.png`), add real center back coat walking vent slit, close residual lumbar pack gap, tone down milky reagent bottle, and shorten hanging IV tube.
4. Boost `chest_rig` micro-sharpness (`0.691 → >= 0.78`), refine boot toe/wedge midsole slimming + pants ankle cuff transition, and calibrate Three.js brow/fill neutral parity (`SSIM >= 0.92`, `ΔE*00 <= 3.0`).
