---
name: baked-gi-lightmaps
description: Afterlight and gemini-4-demo-vanilla-3D inspired offline multi-bounce Global Illumination (GI) lightmap baking pipeline for Three.js UHD scenes on mobile and desktop at +0 runtime draw calls and 0 ms bounce cost. Use when lighting interiors/exteriors (Ward 5, Sector 7, Sektor-9) or adding shader weathering and volumetric light shafts.
---

# Offline Baked Multi-Bounce GI Lightmaps (`+0` Runtime Draw Calls)

> **Nano Banana First (Mandatory — User Rule 2026-12-22):** Before designing, modeling, re-texturing, lighting, scripting VFX/audio visuals, rigging, building UI screens, or expanding biomes/terrains, **ALWAYS call Nano Banana (`generate_image`) first** to produce a grounded visual reference image matching the target aesthetic. Use Nano Banana outputs strictly as (a) visual design/pose/layout references and (b) 2D film-matte backdrops for sky, flat facades, and far skylines — **NEVER** project 2D images onto curved 3D foreground meshes.

> Mirrors the core architectural lesson from *GPT-6.3 Astra `Afterlight`* (`NL99FVm9n4Y`) and Google's `gemini-4-demo-vanilla-3D`: achieve rich indirect light bounce and deep crevice AO on mobile GPUs **with zero real-time GI overhead** by baking multi-bounce GI offline in Blender 5.3.1 Cycles onto UV2 (`uv1`) lightmap atlases, paired with shader-weathered materials and cheap volumetric shafts.

---

## 1. Blender 5.3.1 Cycles 5-Bounce Bake Pipeline

1. **Match UV2 (`uv1`) 1:1 with Three.js Runtime Geometry:**
   - Static merged arena floors and walls in Three.js use `uv1` (`uv2` in glTF / `ensureUV1()`). Compute exact planar/packed normalized coordinates matching Three.js's runtime UV mapping (e.g., for Ward 5 `x ∈ [-55, +24]`, `z ∈ [-46, +46]`: verify `U = (x + 55) / 79` and `V` orientation against Blender image top/bottom vs Three.js `flipY` before baking!).
   - Give multi-surface architectural shells non-overlapping lightmap UV islands (`Smart UV Project`, margin `>= 0.008`, `1024×1024`).
2. **Accurate Physical Occluder + Emitter Setup:**
   - Build exact light-blocking walls, counters, door frames, ceiling slabs, and pillars matching Three.js world bounds (`1 unit = 1 meter`).
   - Place real area/emissive fluorescent ceiling light strips (warm-cool hospital `5200K`) + soft cool overcast skylight portals (`6500K`) at doorway/window openings so bounce light grades naturally across rooms without uniform flat ambient fill.
   - Set Cycles `diffuse_bounces = 5`, `max_bounces = 6`, `samples = 64–96` with `use_adaptive_sampling = True` and `OIDN` denoiser. Bake `DIFFUSE` pass (`use_pass_direct = True`, `use_pass_indirect = True`, **`use_pass_color = False`** so pure irradiance/lightmap lighting is captured without double-multiplying floor albedo!).
3. **Post-Bake Conditioning & WebP Compression:**
   - Clamp fireflies (`<= 3.0`), softly blur/dilate island margins (`margin = 8px`) to prevent mipmap seams, normalize average irradiance near `[0.55..1.15]` so base PBR albedo still governs true surface brightness, and encode cleanly to `public/assets/textures/lightmaps/*.webp` (`1024×1024`, `~100–250 KB`).
   - Visually inspect the lightmap image via `view_file` to verify room silhouettes, doorway light spills, and crevice AO before wiring into Three.js!

## 2. Three.js Runtime Wiring (`+0` Extra Draw Calls)

- Load the `.webp` lightmap once inside the builder (`dispose()` tracked cleanly via `trackTex()`):
  - Set `lmTex.colorSpace = THREE.SRGBColorSpace` (or `THREE.NoColorSpace` depending on linear bake gamma — verify visually so brights never clip `#ffffff` or crush black!).
  - Match `lmTex.flipY` strictly to your `uv1` convention (`V=0` bottom in Three.js standard `flipY=true`).
  - Assign `mat.lightMap = lmTex` and `mat.lightMapIntensity` tuned separately for `DAY` (`0.85–1.05`) vs `NIGHT` (`0.45–0.65`) alongside existing PBR `map`, `normalMap`, `roughnessMap`, and `envMapIntensity`.
- Ensure geometry has `attributes.uv1` (`ensureUV1()`), keeping **`+0` extra draw calls** and **zero per-frame shader loops**.

## 3. Shader Weathering & Cheap Volumetric Light Shafts

- Layer subtle grime/puddle roughness modulation onto static architectural surfaces (`roughness 0.28..0.84`, strictly `precision: 'highp'`, zero `discard;`).
- For atmospheric skylight/doorway sunbeams (`+1` merged DC): combine slanted low-poly faded-alpha cone/card beams into one merged `BufferGeometry` with `AdditiveBlending`, `depthWrite: false`, vertex-alpha distance + Fresnel edge fade, and soft warm-cool overcast tint (`<= 0.14` opacity so corridors stay crystal clear).
