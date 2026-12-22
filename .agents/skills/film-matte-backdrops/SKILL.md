---
name: film-matte-backdrops
description: Use when setting up Blender Film -> Transparent 2D-over-3D plate compositing for cinema/reference renders OR deploying 2D Nano Banana matte backdrops (sky, flat building walls/facades, far skyline views) in Three.js. Enforces the strict boundary prohibiting 2D image projection onto curved 3D foreground assets.
---

# Film-Mode Matte Backdrops & Blender `Film → Transparent` Workflow

> **Nano Banana First (Mandatory — User Rule 2026-12-22):** Before designing, modeling, re-texturing, lighting, scripting VFX/audio visuals, rigging, building UI screens, or expanding biomes/terrains, **ALWAYS call Nano Banana (`generate_image`) first** to produce a grounded visual reference image matching the target aesthetic. Use Nano Banana outputs strictly as (a) visual design/pose/layout references and (b) 2D film-matte backdrops for sky, flat facades, and far skylines — **NEVER** project 2D images onto curved 3D foreground meshes.

> **Hard Boundary:** 2D Nano Banana matte imagery is strictly for **"film mode / filmography" backdrops** — **NEVER** snap or project 2D ortho sheets onto curved foreground 3D meshes (characters, heads/limbs, ambulances, Humvees, weapons, tactical gear), which causes wheel-arch, A-pillar, and ear/cheek seam tearing.
> For multi-plane (`z-scene + z-mid + z-near`) 2.5D Start/Title screens & prompt patterns adapted from [`google-gemini/demolab`](https://github.com/google-gemini/demolab/tree/main/skills/nano-banana-parallax), read [`references/nano-banana-parallax-recipes.md`](./references/nano-banana-parallax-recipes.md).

---

## Part 1 — Blender 4.x / 5.x `Film → Transparent` 2D-Over-3D Workflow (Cinema & Reference Renders)

*Critical reminder:* `Film → Transparent` by itself ONLY cuts out the world sky into an alpha channel; it does **not** bake a `Camera Background Image` into your final F12 render automatically. Always complete all 4 steps:

1. **Enable Film Transparency (`Render Properties → Film`):**
   - Check `Transparent = True` (`scene.render.film_transparent = True`).
   - In Cycles, also check `Transparent Glass = True` when glass panes should let the 2D plate show through cleanly.
   - *Verify:* Viewport/render backdrop shows alpha checkerboard instead of solid sky.
2. **Load 2D Plate as Viewport Alignment Reference (`Camera Data Properties`):**
   - Select Camera, enter camera view (`Numpad 0`), open `Object Data Properties → Background Images`, enable it, and load the 2D image/movie clip for exact 3D placement & focal alignment.
3. **Catch Ground Contact Shadows (`Object Properties → Visibility → Mask`):**
   - Place a floor plane directly beneath the 3D actors/props (`Z = 0.000 m`) and check `Shadow Catcher = True` (in EEVEE Next, wire `ensure_eevee_shadow_catcher()` clipped strictly to foreground floor in front of backwalls).
   - *Verify:* Floor plane disappears from direct camera view while preserving crisp contact & cast shadows in alpha.
4. **Composite 2D Plate Into Final Render (`Compositor` & `Output Properties`):**
   - Enable `Compositor → Use Nodes` and wire the 2D Image/Movie Clip into an **`Alpha Over`** node **under** `Render Layers` → `Composite`.
   - Set `Output Properties` to `PNG (RGBA)` or `OpenEXR` when saving separate alpha frames (never black-filled RGB PNG or JPEG).
   - *Verify:* F12 saves 3D actors + ground shadows cleanly over the 2D plate with zero chalk halos or black voids.
5. **Moving 2D Footage Gotcha:**
   - For panning/moving plates (non-tripod), NEVER float a moving 3D camera over a flat static 2D plate (causes sliding feet and broken perspective). Use Blender's **Motion Tracking workspace** (`Setup Tracking Scene` + `Film → Transparent`) OR **analytical per-pixel 2.5D camera projection** (`ShaderNodeNewGeometry.Position` aligned to exact room baseboards inside the clean parallax envelope).

---

## Part 2 — Three.js Runtime Boundary (`.glb` Assets vs. 2D Backdrops)

**Composited 2D-over-3D frames are for video/reference renders — NOT `.glb` runtime assets.**

### Allowed 2D Nano Banana Uses in Three.js (ONLY):
1. **Sky & Storm Atmosphere Backdrops:** `SkyDome` overcast storm daylight / balanced night cloud domes (zero bare floating red sky spheres).
2. **Flat Architectural Building Walls & Facades:** Planar hospital walls, exterior concrete/brick facades, signage, recessed window bays with aligned planar/triplanar UVs.
3. **Far / Distant City Skyline & Horizon Vistas:** Layered matte backdrop cards or ultra-low-poly distant skyline silhouettes blended into scene fog (`1–2` DC total, auto-hidden when indoors inside Ward 5).

### Strictly Prohibited in Three.js:
- **NEVER** snap/wrap 2D Nano Banana ortho sheets onto curved foreground 3D objects (`clara_catalyst.glb`, playable heroes, `ambulance_van.glb`, `humvee_m1009.glb`, weapons, close interactive props).
- All foreground 3D `.glb` assets MUST use clean 3D quad/smooth topology + real UV-mapped PBR textures (`roughness`, `metalness`, **OpenGL `+Y` normal map**, AO).

## Validation Gate
- Match matte backdrop luminance & color temperature to scene HDRI/fog (`DAY` & `NIGHT`).
- Inspect screenshots via `view_file` confirming zero horizon seam cuts, zero stretched perspective, and zero 2D projection tearing on any 3D foreground mesh.
