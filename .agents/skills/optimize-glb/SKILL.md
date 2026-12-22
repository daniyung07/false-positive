---
name: optimize-glb
description: Compress and validate raw GLB/Blender-exported 3D models and animation bundles using @gltf-transform/core (Meshopt + WebP + Quantization, optional KTX2) for FALSE POSITIVE Always-On UHD VRAM, draw-call, and contact-accuracy budgets.
---

# Optimize GLB Pipeline (Always-On UHD)

> **Nano Banana First (Mandatory — User Rule 2026-12-22):** Before designing, modeling, re-texturing, lighting, scripting VFX/audio visuals, rigging, building UI screens, or expanding biomes/terrains, **ALWAYS call Nano Banana (`generate_image`) first** to produce a grounded visual reference image matching the target aesthetic. Use Nano Banana outputs strictly as (a) visual design/pose/layout references and (b) 2D film-matte backdrops for sky, flat facades, and far skylines — **NEVER** project 2D images onto curved 3D foreground meshes.

1. **Toolchain:** Use our verified `@gltf-transform/core` + `sharp` Node pipeline (`optimize_game_glbs.mjs`) for `EXT_meshopt_compression` + `EXT_texture_webp` + `KHR_mesh_quantization`. Only add KTX2 (`--texture-compress ktx2`) when `ktx`/`toktx` (KTX-Software v4.4.0+) is verified on `PATH`.
2. **Always-On UHD Budgets (Zero `Cool`/`Lite` Downgrades):**
   - **Playable heroes (`15k–35k` tris):** `1024px` albedo + `512px` normal/ORM WebP, target `<= 650–680 KB` per hero GLB.
   - **Foreground weapons & vehicles (`2k–12k` tris):** `1024px` WebP PBR, 1 merged mesh (`1` DC) or minimal 3-bone articulated weapon rig (`gun_root`, `slide`/`bolt`, `mag`).
   - **Heavy environment props (e.g., Sector 7 railcars ~11.5k tris):** simplify + Meshopt high + `1024px` WebP.
   - **Active scene budget:** `<= 100` draw calls per frame (aim `<= 95`), `<= 200 MB` active texture VRAM.
3. **Lossless Animation & Normal-Map Laws:**
   - **OpenGL (`+Y`) Normals Only:** Blender and Three.js both expect OpenGL `+Y` tangent-space normals. Flip the green channel (`255 - G`) if adapting DirectX (`-Y`) UE5 asset packs.
   - **Zero Grip-Drift Curve Simplification:** When exporting or optimizing animated character/weapon GLBs (`anims_aaa_v2.glb`), set `export_frame_step=1`, `export_force_sampling=True`, and **disable destructive curve simplification (`simplify=0.0` / skip aggressive animation resampling on grip & weapon bone tracks)** so `0.0 mm` hand-to-weapon contact never slips.
4. **Post-Export Hygiene Checklist:**
   - Verify explicit `pbrMetallicRoughness.baseColorFactor`, `metallicFactor`, and `roughnessFactor` on every material (never leave unset `[1,1,1,1]` on vertex-colored Blender exports).
   - Never apply blanket `use_smooth=True` + `EDGE_SPLIT` over imported glTF custom split normals.
   - Never snap 2D Nano Banana ortho images onto curved 3D foreground GLBs (strictly follow `.agents/skills/film-matte-backdrops/SKILL.md`).
   - In Three.js, wrap quantized GLB clones in a parent `THREE.Group` before positioning (protects dequantization node translations), clone rigged actors via `SkeletonUtils.clone()`, and inspect every hero GLB in Blender **Solid + X-Ray Octahedral Viewport** before shipping.
