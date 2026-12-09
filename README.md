# FALSE POSITIVE — Realistic 3D Browser Survival Shooter

**Play Live in Chrome (PC & Mobile Gamepad — Zero Local Build Heat):**
https://daniyung07.github.io/false-positive/

Built strictly from the **FALSE POSITIVE** Design & Engineering Blueprint for **Chrome (Desktop PC & Mobile with USB/Bluetooth Gamepad)**.

## Architecture & Engineering Stack

- **Renderer:** Vanilla Three.js (`r187`, TypeScript, Vite) using `WebGPURenderer` (`three/webgpu`) with automatic WebGL2 fallback, material-first opaque sorting (`setOpaqueSort`), Poly Haven CC0 HDRI IBL, `ACESFilmicToneMapping`, and a **TSL (`three/tsl`) `opacityNode` Wall-Occlusion Cutaway Shader** on `MeshStandardNodeMaterial`.
- **Physics & Spatial Queries:** `@dimforge/rapier3d-compat` (WASM) character capsules & dynamic/static colliders + `three-mesh-bvh` accelerated static level raycasting (hitscan ballistics, TPS spring-arm collision, staggered AI sightlines).
- **Navigation:** Pure-JS `navcat` multi-tile NavMesh with bidirectional off-mesh vault/climb links across waist-high jersey barriers, stairs, and elevated catwalk ramps.
- **Spatial 3D Web Audio:** Procedural Web Audio API sound engine with 3D spatial attenuation for weapon fire, distant three-way faction skirmishes, boss roars, explosions, reloads, and ambient environment audio.
- **Verified `<= 100 DC` Thermal & Draw-Call Budget:** Merged static arena geometry, `InstancedMesh` props/tracers/decals, rigged-actor frustum culling, fixed actor pools, hard DPR ceiling (`1.5×` Balanced / `1.0×` Cool Laptop Mode), 45/60 FPS limiter, dynamic resolution scaling (> 20 ms frame time), and a single shadow-casting `DirectionalLight` — verified at **`42–79 DC`** in combat and **`<= 93 DC`** under worst-case full-frustum dual-boss stress (reduced from `160 DC`).

## Gameplay Features

- **3 Playable Combat Fields:**
  - **Sector 7: Urban Transit Yard (`160 m × 120 m`)** — Multi-lane rail switchyard flanked by an infested brick freight depot, Purge Corps watchtower outpost, derelict railcars, and East Helipad UH-60 extraction LZ.
  - **Ward 5: Quarantine Hospital (`110 m × 90 m`)** — Claustrophobic CQB bio-containment wing with tiled clinical corridors, central nurse station figure-8 loop, shattered observation bays, flickering emergency lighting, and indoor weather suppression.
  - **Sektor-9: Industrial Factory (`140 m × 110 m`)** — Multi-tier smelting foundry with walkable elevated steel catwalk gantries, access ramps, volatile fuel storage clusters, and heavy vertical ambush sightlines.
- **Three-Way Mutual Hostility, Boss Mechanics & Destructible Props:** `PLAYER_IMMUNE` vs. `INFECTED` (Shambler, Rabid Sprinter, Bio-Spitter, Night Stalker, Armored Brute, **Specimen-0** Boss) vs. `PURGE_CORPS` (CBRN Patrol Trooper, CQB Breacher, Ballistic Shield Enforcer, Perimeter Watchman Sniper, **Commander Vance "The Warden"** Boss). Features telegraphed boss phases & dedicated boss health bars, explosive fuel drums, destructible crates, and shootable lights.
- **5 Selectable Immune Survivors with Distinct Tactical Armor Palettes:** Sgt. Marcus "Zero" Cole (Recon), Elena "Sentry" Vance (CBRN + NVG Visor), Leo "Ghost" Volkov (Stealth), Dr. Talia "Doc" Lin (Medic), and Jax "Rhino" Okafor (Heavy) — live 3D turntable select, custom armor/accent/visor palettes, on-demand GLB loading with disposal on swap, unique loadouts, passives, and active perks.
- **4 Hot-Swappable Camera Perspectives (`V` / `R3`):** 3D Elevated Telephoto (30° FOV, 45° pitch), True Orthographic Isometric (1.00× parallel scale), Over-the-Shoulder TPS (spring-arm BVH), and First-Person Tactical (75° FOV, holographic ADS).
- **Tactical HUD & 4 Game Modes:** Lightweight HTML5 Canvas 2D circular radar minimap, deduplicated radio subtitle ticker & transmission log, boss health bars, and 4 modes — Crossfire Sandbox (live faction sliders), Endless Siege, Scavenge & Extraction, and Story Escape (3-Act Core Spine, dual-boss climax, 3 branching endings, and 5 toggleable story modules in `src/data/storyModules.json`).
- **Unified Input:** Seamless Desktop KB+M (Pointer Lock) and USB/Bluetooth W3C Standard Gamepad (Xbox, DualSense/DS4, Switch Pro) on PC & Mobile Chrome.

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
