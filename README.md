# FALSE POSITIVE — Realistic 3D Browser Survival Shooter

**Play Live in Chrome (PC & Mobile Gamepad — Zero Local Build Heat):**
https://daniyung07.github.io/false-positive/

Built strictly from the **FALSE POSITIVE** Design & Engineering Blueprint for **Chrome (Desktop PC & Mobile with USB/Bluetooth Gamepad)**.

## Architecture & Engineering Stack

- **Renderer:** Vanilla Three.js (`r187`, TypeScript, Vite) using `WebGPURenderer` (`three/webgpu`) with automatic WebGL2 fallback, material-first opaque sorting (`setOpaqueSort`), Poly Haven CC0 HDRI IBL, `ACESFilmicToneMapping`, and a **TSL (`three/tsl`) `opacityNode` Wall-Occlusion Cutaway Shader** on `MeshStandardNodeMaterial`.
- **Physics & Spatial Queries:** `@dimforge/rapier3d-compat` (WASM) character capsules & colliders + `three-mesh-bvh` accelerated static level raycasting (hitscan ballistics, TPS spring-arm collision, 5 Hz staggered AI sightlines).
- **Navigation:** Pure-JS `navcat` NavMesh with bidirectional off-mesh vault/climb links across waist-high concrete jersey barriers.
- **Thermal Guardrails:** Hard DPR ceiling (`1.5×` Balanced / `1.0×` Cool Laptop & Mobile Mode), 45/60 FPS frame pacing limiter, dynamic resolution scaling (> 20 ms frame time), single shadow-casting `DirectionalLight` tracking the player, merged static geometry + `InstancedMesh` props (`<= 100` draw calls), and fixed actor pools (max 18 Infected, max 8 Purge Corps).

## Gameplay Features

- **Sector 7: Urban Transit Yard (`160 m × 120 m`)** — West Annex Spawn, Red Zone Infested Freight Depot, Yellow Zone Purge Corps Outpost with two 6.5 m watchtowers, Central Switchyard with 8 InstancedMesh derelict railcars, and East Helipad Extraction LZ with animated UH-60 Black Hawk.
- **Three-Way Mutual Hostility (*Melee à Trois*)** — `PLAYER_IMMUNE` vs. `INFECTED` (Shambler, Rabid Sprinter, Bio-Spitter, Night Stalker, Armored Brute, Specimen-0 Boss) vs. `PURGE_CORPS` (CBRN Patrol Trooper, CQB Breacher, Ballistic Shield Enforcer, Perimeter Watchman Sniper, Commander Vance "The Warden" Boss).
- **5 Selectable Realistic 3D Immune Survivors** — Sgt. Marcus "Zero" Cole, Elena "Sentry" Vance, Leo "Ghost" Volkov, Dr. Talia "Doc" Lin, and Jax "Rhino" Okafor — live 3D turntable select, on-demand GLB loading with disposal on swap, unique loadouts & active perks.
- **4 Hot-Swappable Camera Perspectives (`V` / `R3`)** — 3D Elevated Telephoto (30° FOV, 45° pitch), True Orthographic Isometric (1.00× parallel scale), Over-the-Shoulder TPS (spring-arm BVH), and First-Person Tactical (75° FOV, holographic ADS).
- **4 Game Modes + Toggleable Story Modules (`src/data/storyModules.json`)** — Crossfire Sandbox (live faction sliders), Endless Siege, Scavenge & Extraction, and Story Escape (3-Act Core Spine + 5 boolean-switched modules).
- **Zero-Touch-Button Unified Input** — Seamless Desktop KB+M (Pointer Lock) and USB/Bluetooth W3C Standard Gamepad (Xbox, DualSense/DS4, Switch Pro) on PC & Mobile Chrome.

## Commands

```bash
npm install
npm run dev          # Local dev server (http://localhost:5173)
npm run typecheck    # Strict TypeScript check
npm run build        # Production bundle -> dist/
npm run preview      # Serve production build (http://localhost:4173)
```

## Credits

- 3D Character Rig: Three.js official `Soldier.glb`
- Environment HDRIs & CC0 PBR Textures: **Powered by Poly Haven**
