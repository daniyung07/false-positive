---
trigger: model_decision
description: "Apply when editing Three.js rendering, shaders, HDRI/PMREM lighting, shadows, arenas/props instancing, culling, or performance config (src/engine/**, src/world/**, src/config/thermalPresets.ts, src/gameplay/CameraController.ts)."
---

# Three.js Always-On UHD & Real Optimization Rules

- **Always-On UHD Only:** Never add `Cool`, `Ultra-Lite`, or material/shadow-stripping fallback tiers. Only `'uhd'` exists in `src/config/thermalPresets.ts` (`1.5×` desktop / `1.25×` mobile DPR, `minDynamicScale: 0.90`, toggleable `60 / 45 FPS` cap, full PBR + shadows always active).
- **WebGL2 / WebGPU & Android FP16 Safety:** Desktop uses `WebGPURenderer` with WebGL2 fallback; mobile uses native `THREE.WebGLRenderer` (WebGL2) with mandatory **`precision: 'highp'`** (NEVER `mediump` — Adreno/Mali FP16 overflows `PMREMGenerator` to pure black floors). Before calling `PMREMGenerator.fromEquirectangular()`, scrub `NaN`/Inf/negative texels, clamp HDRI luminance (`<= 10.0` Day / `<= 4.5` Night), and cool-balance night HDRI RGB (`0.38 / 0.64 / 1.18`).
- **100% Hardware Early-Z:** Never inject `discard;` into opaque arena wall/floor shaders; keep `setOpaqueSort` material-first sorting and `ACESFilmicToneMapping`.
- **"Only Render What the Camera Sees":** Maintain `<= 100` draw calls per frame (merge static meshes via `BufferGeometryUtils`, instance repeated props/VFX/decals). Register static `InstancedMesh` props & skyline with `CameraFrustumCuller`, tag mutable/destructible instanced meshes `userData.dynamicInstances = true`, hide outdoor skyline inside Ward 5, and run staggered 3-ray BVH wall-occlusion culling for distant skinned enemies.
- **Single Shadow Caster + Static Mobile Cache:** At most ONE shadow-casting `DirectionalLight` (`2048px / 46m` desktop; `1024px / 32m` player-focused static-cached mobile with `autoUpdate = false`, rebaked on mount/`markStaticShadowDirty()`/`>6.5m` travel). Never set `castShadow = true` on `PointLight`.
- **Safe Resource & Texture Lifecycle:** Explicitly `.dispose()` geometries, materials, and textures on arena/character swaps; zero per-frame allocations inside `requestAnimationFrame`. When cloning a `TextureLoader.load()` texture before `baseTex.image` finishes loading, reset `tex.version = 0` until `onLoad` fires (prevents r187 `WebGPURenderer` null-`complete` crash). When `preserveOrig === true`, never clobber untextured GLB sub-material `baseColorFactor` to `0xffffff`.
