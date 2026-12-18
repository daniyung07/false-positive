## FALSE POSITIVE — Project Engineering Rules (Always-On)

### Core Stack

- Vanilla Three.js (r187+, TypeScript, Vite). Desktop uses `WebGPURenderer` (`three/webgpu`) with automatic WebGL2 fallback; mobile defaults directly to native `THREE.WebGLRenderer` (WebGL2, mandatory `precision: 'highp'`, `?webgpu=1` opt-in). Do NOT introduce React Three Fiber.
- Physics & Navigation: `@dimforge/rapier3d-compat` (WASM) for character capsules and dynamic bodies; `three-mesh-bvh` for static level raycasting (bullets, AI sightlines, occlusion); `navcat` (pure JS multi-tile NavMesh with off-mesh vault links) for crowd pathfinding.
- Cameras & HUD: Support **2-mode cycling ONLY** (`TPP` 58° default ↔ `FPP` 75°). Never re-add unused overhead/isometric cameras or opaque wall-cutaway `discard;` shaders (preserves 100% mobile hardware Early-Z/HSR). Keep FPP locomotion camera roll near `0°` (prevent motion sickness), decouple FPP viewmodel scale from world FOV punches (single-pass inverse-FOV compensation, `0` extra DC), and render the circular radar minimap on HTML5 Canvas 2D (never a second 3D camera pass).
- Art Direction & Film-Matte Split: Realistic PBR (`MeshStandardMaterial` / `MeshStandardNodeMaterial`, Poly Haven PMREM HDRI IBL, `ACESFilmicToneMapping`, OpenGL `+Y` normal maps).
  - **Foreground 3D Actors, Arms/Gloves, Weapons & Vehicles:** Real 3D quad topology + proper UV-mapped PBR textures (never low-poly primitive mannequins, never procedural box backpacks/wrist-tubes, and **NEVER snap 2D Nano Banana image projections onto curved 3D foreground objects**).
  - **Film-Mode Backdrops Only:** Use 2D Nano Banana matte imagery ("film mode / filmography") strictly for **sky backdrops, flat architectural building walls/facades, and far distant skyline/city views** (and `Film → Transparent` + `Shadow Catcher` + `Compositor Alpha Over` in Blender for video/reference renders — never `.glb` assets).
- Rigging & Animation: Follow `docs/pose_bone_specs/` measured rig math 1:1 and Blender 5.3.1 installed OSS add-ons (`mpfb`, `mixamo_rig`, `nk_auto_ik`, `dynamic_parent`, `bulletproof_retarget`, `corrective_shape_keys`). Never invent/guess bone angles; inspect rigged GLBs in Blender Solid + X-Ray Viewport before shipping.

### Always-On UHD & Real Performance Invariants (Non-Negotiable)

- **Always-On UHD ONLY:** Never add `ULTRA-LITE`, `COOL`, or material/shadow-stripping quality tiers. Keep full PBR materials, shadows, and atmosphere active on desktop and mobile; achieve smooth FPS solely through real rendering engineering.
- Target `<= 100` draw calls per frame; merge static arena meshes and use `InstancedMesh` / `BatchedMesh` for repeated props, tracers, sparks, shells, and decals. Enforce "only render what the camera sees" via `CameraFrustumCuller`, indoor skyline hiding, and staggered 3-ray BVH wall-occlusion culling for distant skinned actors.
- Cap UHD `devicePixelRatio` at `<= 1.5` desktop / `<= 1.25` mobile (`minDynamicScale: 0.90`) with a user-toggleable **60 / 45 FPS** frame limiter.
- Allow at most ONE shadow-casting `DirectionalLight` (`2048px` / `46m` desktop; `1024px` / `32m` player-focused static-cached mobile `autoUpdate=false`, rebaked on mount/`markStaticShadowDirty()`/`>6.5m` travel — shadows never disabled). Never enable `castShadow` on `PointLight`.
- **Android WebGL2 PMREM Guard:** Always use `precision: 'highp'` and clamp HDRI luminance (`<= 10.0` Day / `<= 4.5` Night) + scrub `NaN`/Inf/negatives before `PMREMGenerator.fromEquirectangular()` so real Android GPUs never overflow FP16 to pure black floors.
- Configure `GLTFLoader` with `MeshoptDecoder` and `KTX2Loader`. Always clone rigged actors with `SkeletonUtils.clone()` and locate Mixamo hand bones by suffix (`name.endsWith('RightHand')`).
- Zero per-frame object allocations inside `requestAnimationFrame`; use `ObjectPool` and call `.dispose()` on geometries, materials, and textures on arena/character swaps.

### Controls & UI Invariants

- Support USB/Bluetooth Gamepad (W3C Standard Gamepad layout) on phone & laptop AND Keyboard/Mouse (Pointer Lock API) seamlessly.
- Keep `TouchControls.ts` enabled on mobile touchscreens ONLY when no USB/Bluetooth W3C Gamepad is connected, and auto-hide touch controls immediately whenever a W3C Gamepad connects (or Keyboard/Mouse Pointer Lock engages).
- Poll `navigator.getGamepads()` fresh every animation frame (never cache Chrome snapshots) and unlock Web Audio `AudioContext.resume()` via one start tap/click.

### Verification Loop

- Run `npm run typecheck && npm run build` before finishing every task and confirm zero errors.
- Always follow `/plan` -> Implementation Plan approval -> execution -> visual verification (`view_file` every proof screenshot).
- Read the active `.agents/LESSONS_LEARNED.md` before every task (and relevant `.agents/skills/*` on demand) and never repeat a logged mistake (see `.agents/rules/learner.md`).
