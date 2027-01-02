# Sgt. Marcus "Zero" Cole v6 — Independent QA Review (Loop 3)

**Verdict: `[rework]`** — Massive wins on Three.js knee stipple (100% gone!), Gate 7 parity (`SSIM 0.9164`, `ΔE 2.46`), `face ΔE*00` (`3.86`), antenna caps, rear horseshoe saddle, ripstop scale, eyes, and dirty gauze! However, **Hard Gate 3 still fails on `7` objects**, **uniform sleeves/pants turned oversaturated powder-blue** (`legs own-mask ΔE 15.11`, `fg_color_hist_cosine` dipped `0.8882 -> 0.8775`), and the **hard-edged beard mask + collar corner pokes + viewer-left armpit spike + helmet side black bar** are still visibly unfixed.

## 1. Automated Hard Gates (Loop 3)

| Gate / Check | Loop 2 | Loop 3 | Status |
|---|---|---|---|
| Blender Gate 1 / 2 / 7 / 8 | pass | `pass` | PASS |
| Blender Gate 3 `topology_and_ngons` | FAIL (3 objs) | **`FAIL` (7 objs)** | **FAIL** |
| `WORLD_BAD_LR` / `nm_gt2` / `data.name` / `bad_names` | `0/0/0/[]` | `0/0/0/[]` | PASS |
| `sheen==0`, `rough/coat>=0.045`, `dup_mats=[]` | pass | `pass` | PASS |
| `min_z` / `deform_bones` / `HeadTop_End` | `0.0` / `53` / `true` | `0.0` / `53` / `true` | PASS |
| 5-Pose RAM Stress Test (`v6_deformation_audit.json`) | `5/5` | `5/5` (`drift<=0.0043mm`, `p99<=2.286`) | PASS |
| Game GLB Size / Prims / Skins / Bones | `16.98 MB / 92 / 1 / 53` | `16.99 MB / 92 / 1 / 53` | PASS |
| Decoded Game GLB `IBM SHA256` | `031fe27feabe6f85` | `031fe27feabe6f85` | PASS |
| `occ_texcoords` (GLB / Three.js) | `{"1":42}` / `{"1":51}` | `{"1":42}` / `{"1":51}` | PASS |
| Game GLB `ORM_G` std / `p95-p05` | `0.2327` / `0.7098` | `0.2313` / `0.7020` | PASS |
| Three.js `console_errors` / `zeroRough` / `sheen` | `[]` / `[]` / `[]` | `[]` / `[]` / `[]` | PASS |

### Hard Gate 3 Failures (`qa/v3_master_metrics.json`, exit 1)
- `Helmet_Velcro_Panels`: **`zero_area_faces: 58`** (NOT 1!)
- `Pants_KneeUpperPanel_L`: **`non_manifold_edges: 44`** (open single-layer sheet boundary edges; `qa_blend_and_render.py` requires closed watertight manifold edges! Add tiny closed rim/back thickness tucked into pants so `non_manifold_edges == 0`!)
- `Pants_KneeUpperPanel_R`: **`non_manifold_edges: 44`**
- `Pants_Inseam_L`: `zero_area_faces: 1`
- `Pants_Inseam_R`: `zero_area_faces: 4`
- `Pants_Outseam_L`: `zero_area_faces: 1`
- `Pants_Outseam_R`: `zero_area_faces: 1`
*(Note: `Vest_Antenna_Whip_Left` now has `0` issues — PASS!)*

## 2. 7-Gate Scorecard (v5.2 -> Loop 2 -> Loop 3)

| Metric | v5.2 | Loop 2 | Loop 3 | Target |
|---|---|---|---|---|
| `composite_body_fidelity_pct` | `75.1%` | `75.6%` | **`76.9%`** | high jump / GOLD |
| `mask_iou` / `body_core_iou` | `0.5639 / 0.6388` | `0.5749 / 0.6497` | `0.5764 / 0.6503` | `>= 0.78` stretch |
| `legs_boots_iou` / `arms_only_iou` | `0.5549 / 0.1532` | `0.5671 / 0.1647` | `0.5683 / 0.1672` | maximize w/ locked bones |
| `fg_color_hist_cosine` | `0.8885` | `0.8882` | **`0.8775` ↓** | `>= 0.93` |
| `sharpness` (`face/chest/sleeves/legs`) | `0.894/0.707/0.379/0.733` | `0.873/0.759/0.398/0.735` | `0.849/0.751/0.389/0.757` | `sleeves >= 0.75` |
| `ΔE*00` scorecard (`face/chest/sleeves/legs`) | `12.14/5.01/17.02/5.10` | `12.44/5.21/17.53/5.74` | **`3.86 / 3.95 / 11.50 / 4.03`** | `4.5/3.5/5.0/4.0` |
| `own-mask ΔE*00` diag (`face/chest/sleeves/legs`) | — | `12.34/5.24/3.30/5.76` | `7.28/5.25/11.18/`**`15.11` ↓** | `<= 5.0` |
| Gate 7 `SSIM` / `ΔE_center` | `0.8366 / 6.15` | `0.8303 / 6.13` | **`0.9164 / 2.46` ✓** | `>= 0.88` (0.92 stretch) |

### Direct Color Regression Proof (`B - R` saturation vs `refs/front.jpg`)
- `ref_thigh`: `[82, 93, 106]` (`B-R = +24`) vs **`neu_thigh`: `[94, 105, 131]` (`B-R = +37`!!)** (`b* = -14.8` vs ref `-1.9`!)
- `ref_sleeve`: `[62, 68, 75]` (`B-R = +13`) vs **`neu_sleeve`: `[73, 83, 108]` (`B-R = +35`!!)** (`bty_sleeve [62, 72, 89]`, `B-R = +27`!)
- `ref_vest`: `[49, 53, 64]` (`B-R = +15`) vs `bty_vest` pouches `[66, 62, 61]` (`B-R = -5`, warm grey straps against nice navy-indigo carrier body!)

## 3. Loop 4 Surgical Fix List (from 12/12 Full-Res `view_file` Inspection)

1. **Fix ALL 7 Gate 3 topology failures (`qa/v3_master_metrics.json` -> `all_passed: true`, `0` issues!):**
   - `Helmet_Velcro_Panels` (`zero_area_faces: 58`): remove/dissolve degenerate faces or re-snap with smooth non-collapsing offset.
   - `Pants_KneeUpperPanel_L/R` (`non_manifold_edges: 44` each): add a tiny closed thickness rim (`1.5mm` inset back-cap) so edges are `len(link_faces)==2` watertight manifold, preserving `zero_area=0` and zero Three.js stipple!
   - `Pants_Inseam_L/R`, `Pants_Outseam_L/R`: dissolve/clean `1/4/1/1` zero-area faces.
2. **Fix the UNCHANGED hard-edged beard mask in `v3_face_105mm.png`:**
   - Visually the Loop 3 beard cutout line + tan stucco texture looks nearly identical to Loop 2! Investigate why the Loop 3 6cm charcoal-espresso feathering didn't appear on `Marcus_HeadFaceNeck` (stale packed texture? secondary overlay mesh? wrong node/UV slot? shader bake cache?). Replace with genuinely feathered dark charcoal/espresso salt-and-pepper follicle fade into cheeks/sideburns/neck.
   - Also tuck BOTH collar corner serrated grey triangles cleanly underneath the shoulder straps (still poking out prominently at bottom-left/right of `v3_face_105mm.png`!), hide bright grey temple strip on viewer-left under helmet rim, refine translucent anti-glare smoked goggles (still looks opaque dark grey), and subtly add desaturated lip tint/parting.
3. **Fix Powder-Blue Uniform Shift (`Mat_Pants_Ripstop`, `Mat_CombatShirt_Ripstop`) & Straps:**
   - Desaturate + darken sleeves and cargo pants so `neu_thigh` hits `~[78, 86, 98]` (`B-R ≈ +18..+22`, dark dusty creases!) and `neu_sleeve` hits `~[58, 65, 74]` (`B-R ≈ +11..+16`). This will dramatically lift `fg_color_hist_cosine` (`0.8775 -> >= 0.92`) and cut `own-mask ΔE` on legs from `15.11` to `<= 4.5`!
   - Cool-tint warm grey mag pouches/MOLLE webbing straps (`B-R -5 -> +8..+12`) to match the crisp navy-indigo carrier body.
4. **Fix remaining visual defects:**
   - **Viewer-left armpit spike** (`v3_closeup_vest.png`): smooth/tuck remaining jagged downward pinch tip.
   - **`sleeves` sharpness (`0.389`) & faint vertical thigh stripes (`v3_closeup_legs_boots.png`):** sharpen asymmetric forearm/elbow/bicep compression crease normals + crevice AO (not soft bubbles!) and eliminate remaining faint vertical corduroy normal lines on upper thighs.
   - **`v3_ortho_left.png` vertical black bar on helmet crown:** identify & conform/trim the wide flat black vertical strip crossing the top-side helmet dome right above the goggle hinge.
   - **Bandage (`v3_closeup_bandage_hand.png`):** nice dirty tone improvement! Slightly feather blood edge beyond the single central strip & add subtle cuff hem fray/stitch detail.
   - **Boots:** deepen slightly vs flat charcoal-brown in `v3_front_90mm`, boost vamp crease relief & ochre tread dust, equalize metallic eyelets on viewer-right boot (currently darker than left).
   - **Silhouette (`legs_boots_iou 0.568`):** subtle extra outer thigh/calf/cargo volume while keeping bones locked (`IBM SHA256: 031fe27feabe6f85`).
