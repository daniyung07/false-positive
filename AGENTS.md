## FALSE POSITIVE — Project Engineering Rules (Always-On)

### Core Stack

- Vanilla Three.js (r186+, TypeScript, Vite) using WebGPURenderer (three/webgpu) with automatic WebGL2 fallback. Do NOT introduce React Three Fiber.
- Physics & Navigation: @dimforge/rapier3d-compat (WASM) for character capsules and dynamic bodies; three-mesh-bvh for static level raycasting (bullets, AI sightlines); navcat (pure JS multi-tile NavMesh with off-mesh vault links) for crowd pathfinding.
- Cameras & HUD: Support 4-mode cycling (FPS 75 deg, TPS 58 deg, 3D Elevated Telephoto 30 deg / 45 deg pitch default, True Orthographic Isometric) with a three/tsl opacityNode wall-cutaway occlusion shader and a lightweight HTML5 Canvas 2D circular radar minimap (never render a second 3D camera pass for the minimap).
- Art Direction: Realistic PBR (MeshStandardNodeMaterial / MeshStandardMaterial, Poly Haven PMREM HDRI IBL, ACESFilmicToneMapping). Never generate low-poly/stylized placeholders for final characters or weapons.

### Thermal & Performance Invariants (Non-Negotiable)

- Target <= 100 draw calls per frame; merge static arena meshes and use InstancedMesh / BatchedMesh for repeated barriers, crates, drums, tracers, and decals.
- Clamp devicePixelRatio to <= 1.5 (Balanced) and 1.0 (Cool Laptop Mode). Include a toggleable 45/60 FPS limiter and dynamic resolution scaling when frame time > 20 ms.
- Allow at most ONE shadow-casting DirectionalLight (1024px Cool / 2048px Balanced). Never enable castShadow on PointLight instances.
- Configure GLTFLoader with MeshoptDecoder and KTX2Loader. Always clone rigged actors with SkeletonUtils.clone().
- Locate Mixamo weapon-hand bones by suffix (name.endsWith('RightHand')) because GLTFLoader strips colons.
- Zero per-frame object allocations inside requestAnimationFrame; use ObjectPool and call .dispose() on geometries, materials, and textures on arena/character swaps.

### Controls & UI Invariants

- Support USB/Bluetooth Gamepad (W3C Standard Gamepad layout) on phone & laptop AND Keyboard/Mouse (Pointer Lock API) seamlessly.
- Keep TouchControls.ts enabled on mobile touchscreens ONLY when no USB/Bluetooth W3C Gamepad is connected, and auto-hide touch controls immediately whenever a W3C Gamepad connects (or Keyboard/Mouse Pointer Lock engages).
- Poll navigator.getGamepads() fresh every animation frame (never cache Chrome snapshots) and unlock Web Audio AudioContext.resume() via one start tap/click.

### Verification Loop

- Run npm run typecheck && npm run build before finishing every task and confirm zero errors.
- Always follow /plan -> Implementation Plan approval -> execution -> verification.
- Read `.agents/LESSONS_LEARNED.md` before every task and never repeat a logged mistake (maintained by the learner agent; see `.agents/rules/learner.md`).
