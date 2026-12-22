## FALSE POSITIVE — Project Engineering Rules (Always-On)

### Core Stack

- Vanilla Three.js (r187+, TypeScript, Vite). Desktop uses `WebGPURenderer` (`three/webgpu`) with automatic WebGL2 fallback; mobile defaults directly to native `THREE.WebGLRenderer` (WebGL2, mandatory `precision: 'highp'`, `?webgpu=1` opt-in). Do NOT introduce React Three Fiber.
- Physics & Navigation: `@dimforge/rapier3d-compat` (WASM) for character capsules and dynamic bodies; `three-mesh-bvh` for static level raycasting (bullets, AI sightlines, occlusion); `navcat` (pure JS multi-tile NavMesh with off-mesh vault links) for crowd pathfinding.
- Cameras & HUD: Support **2-mode cycling ONLY** (`TPP` 58° default ↔ `FPP` 75°). Never re-add unused overhead/isometric cameras or opaque wall-cutaway `discard;` shaders (preserves 100% mobile hardware Early-Z/HSR). Keep FPP locomotion camera roll near `0°` (prevent motion sickness), decouple FPP viewmodel scale from world FOV punches (single-pass inverse-FOV compensation, `0` extra DC), and render the circular radar minimap on HTML5 Canvas 2D (never a second 3D camera pass).
- Art Direction & Film-Matte Split: Realistic PBR (`MeshStandardMaterial` / `MeshStandardNodeMaterial`, plus `MeshPhysicalMaterial` / `MeshPhysicalNodeMaterial` with `sheen: 0` on desktop High/Ultra wet surfaces; 4K/1K Poly Haven PMREM HDRI IBL, `ACESFilmicToneMapping`, OpenGL `+Y` normal maps).
  - **Foreground 3D Actors, Arms/Gloves, Weapons, Vehicles, Buildings, Rocks & Trees/Foliage:** Real 3D quad/smooth topology + proper UV-mapped PBR textures (never low-poly primitive mannequins, never procedural box backpacks/wrist-tubes, never bare flat-shaded box sheds, **never stacked `ConeGeometry`/icosphere/blob low-poly trees or foliage** — trees/conifers must use multi-tier **alpha-cutout (`alphaTest: 0.45`, `DoubleSide`) PBR branch-and-needle bough cards** with layered organic silhouettes, normal/roughness variation, and curved flared bark-textured trunks, staying `InstancedMesh`-batched for `<= 100` DC — and **NEVER snap 2D Nano Banana image projections onto curved 3D foreground objects**).
  - **Film-Mode Backdrops Only:** Use 2D Nano Banana matte imagery ("film mode / filmography") strictly for **sky backdrops, flat architectural building walls/facades, and far distant skyline/city views** (and `Film → Transparent` + `Shadow Catcher` + `Compositor Alpha Over` in Blender for video/reference renders — never `.glb` assets).
- Rigging & Animation: **Naked Base-Body First** — build and rig new characters on a clean unclothed anatomical quad base mesh (`mpfb` / clean base human) so joints, fingers, and weights map effortlessly BEFORE layering rigid gear (`With Empty Groups`), soft garments (`nedo_sim` NeDO + DAT), and PBR materials step by step (culling occluded inner skin faces before Three.js GLB export). Follow `docs/pose_bone_specs/` measured rig math 1:1 and Blender 5.3.1 OSS add-ons (`mpfb`, `mixamo_rig`, `nk_auto_ik`, `dynamic_parent`, `bulletproof_retarget`, `corrective_shape_keys`, `nedo_sim`). Never invent/guess bone angles; inspect rigged GLBs in Blender Solid + X-Ray Viewport before shipping.

### 4-Tier Realistic Quality & Performance Invariants (Non-Negotiable)

- **4 Live-Switchable Realistic Tiers (`low | medium | high | ultra`):** Never add clay/flat `ULTRA-LITE`/`COOL` fallback tiers that strip PBR materials or disable shadows. Keep full PBR materials, grounded shadows, and atmosphere active across ALL 4 tiers on desktop and mobile, resolving boot tier via `?quality=` > `fp_quality_tier_v2` > live GPU auto-detect.
- Enforce strictly `<= 100` draw calls per frame on **Mobile, Low, and Medium** (desktop High/Ultra scale cleanly to `240 / 350` DC). Merge static arena meshes and use `InstancedMesh` / `BatchedMesh` for repeated props, tracers, sparks, shells, and decals. Enforce "only render what the camera sees" via `CameraFrustumCuller`, tiered `WorldStreamer` loading (`60/85/160/600m`), indoor skyline hiding, and staggered 3-ray BVH wall-occlusion culling for distant skinned actors.
- Scale `devicePixelRatio` by tier (`1.0 / 1.25 / 1.5 / 2.0×` desktop; `<= 1.25×` mobile, `1.0×` mobile Low) with a user-toggleable **`45 / 60 / 120 / MAX` FPS** frame limiter (`<= 60` FPS on mobile) and restrained photographic HDR Bloom on desktop High/Ultra (`threshold >= 1.48`, `strength 0.15–0.17`, zero sky/wall/skin washout).
- Allow at most ONE shadow-casting `DirectionalLight` scaled by tier (`1024px / 30m` static-cached Low & Mobile → `2048px / 46m` Medium → `4096px / 72m` High → `8192px / 110m` Ultra, auto-clamped to `4096px` ONLY on CPU software rasterizers — shadows never disabled). Never enable `castShadow` on `PointLight` (pooled non-shadow `PointLight` budget `0 / 2 / 6 / 10` desktop, `0` mobile).
- **Android WebGL2 PMREM Guard:** Always use `precision: 'highp'` and clamp HDRI luminance (`<= 10.0` Day / `<= 4.5` Night) + scrub `NaN`/Inf/negatives before `PMREMGenerator.fromEquirectangular()` (across both `1K` Low/Medium/Mobile and `4K` High/Ultra desktop HDRIs) so real Android GPUs never overflow FP16 to pure black floors.
- Configure `GLTFLoader` with `MeshoptDecoder` and `KTX2Loader`. Always clone rigged actors with `SkeletonUtils.clone()` and locate Mixamo hand bones by suffix (`name.endsWith('RightHand')`).
- Zero per-frame object allocations inside `requestAnimationFrame`; use `ObjectPool` and call `.dispose()` on geometries, materials, textures, HDRI PMREMs, shadow maps, and post-processing passes across arena/character/tier swaps.

### Controls & UI Invariants

- Support USB/Bluetooth Gamepad (W3C Standard Gamepad layout) on phone & laptop AND Keyboard/Mouse (Pointer Lock API) seamlessly.
- Keep `TouchControls.ts` enabled on mobile touchscreens ONLY when no USB/Bluetooth W3C Gamepad is connected, and auto-hide touch controls immediately whenever a W3C Gamepad connects (or Keyboard/Mouse Pointer Lock engages).
- Poll `navigator.getGamepads()` fresh every animation frame (never cache Chrome snapshots) and unlock Web Audio `AudioContext.resume()` via one start tap/click.

### Verification Loop

- Run `npm run typecheck && npm run build` before finishing every task and confirm zero errors.
- Always follow `/plan` -> Implementation Plan approval -> execution -> visual verification (**inspect every proof shot as an individual full-resolution PNG via `view_file` — NO grids/contact sheets**).
- Read the active `.agents/LESSONS_LEARNED.md` before every task (and relevant `.agents/skills/*` on demand) and never repeat a logged mistake (see `.agents/rules/learner.md`).

- **Nano Banana First (Mandatory):** Before designing/building **ANYTHING visual** (UI pages, menus, biomes/terrains, maps, characters, poses, weapons, vehicles, props, sky/clouds, or VFX), **ALWAYS call Nano Banana (`generate_image`) first** to lock a grounded realistic visual reference image (zero SaaS/AI-website box UI; gritty zombie-shooter console aesthetic like *The Last of Us / Resident Evil / World War Z*).
