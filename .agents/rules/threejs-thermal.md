---
trigger: glob
glob: "src/engine/**"
description: "Thermal, VRAM, draw-call, WebGPU/WebGL2, and memory disposal invariants for Three.js rendering."
---

# Three.js Thermal & Rendering Rules

- Use `WebGPURenderer` from `three/webgpu` with automatic fallback to WebGL2 (`THREE.WebGLRenderer` or `WebGPURenderer({ forceWebGL: true })`).
- Configure material-first opaque sorting (`setOpaqueSort`) to prevent WebGPU material rebind thrashing.
- Clamp `devicePixelRatio` to `<= 1.5` (Balanced) and `1.0` (Cool Laptop Mode); apply dynamic resolution down to `0.75` when rolling average frame time exceeds `20 ms`.
- Allow at most ONE shadow-casting `DirectionalLight` (1024px Cool / 2048px Balanced) with a tight frustum tracking the player. Never enable `castShadow` on `PointLight`.
- Maintain `<= 100` draw calls per frame during a 27-actor firefight by merging static geometry (`BufferGeometryUtils`) and instancing repeated barriers, crates, drums, railcars, tracers, and decals.
- Explicitly `.dispose()` geometries, materials, and textures on arena/character swaps; allocate zero objects inside `requestAnimationFrame`.
