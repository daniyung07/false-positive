# FALSE POSITIVE — Realistic 3D Browser Survival Shooter (V3 Halo-Style Overhaul)

**Play Live in Chrome (Desktop PC & Mobile — Zero Local Build Heat):**
https://daniyung07.github.io/false-positive/

Built from the **FALSE POSITIVE** Design & Engineering Blueprint for **Chrome on Desktop PC & Mobile** (Keyboard + Mouse Pointer Lock, USB/Bluetooth W3C Gamepad, and Customizable Touch HUD).

## V3 Halo-Style Overhaul Highlights

- **Halo-Style Finite 3-Chapter Story Campaign & 3D Objective Waypoints:** Default **Story Campaign (3-Act)** mode with finite, hand-paced regional encounters (no infinite mob spam), floating **3D projected world waypoints** with live distance telemetry and off-screen edge clamping, Halo-style milestone banners (`NEXT LEVEL UNLOCKED`), and seamless transit gate progression across **Ward 5 → Sector 7 → Sektor-9**.
- **True Optical ADS Magnification & Pixel-Perfect Dead-Center Sights:** Per-weapon optical zoom with proportional ADS look sensitivity and scope vignette (`M4A1` 34° FPP / ~2.5×, `Compound Bow` 30° FPP / ~2.9×, `Remington 700` 22° FPP / ~4.0×, plus `MP5-SD`, `Benelli M4`, and `Glock-17 Sup.`), critically-damped Halo/CODM camera look & follow smoothing, and coaxially zeroed red-dot / fiber-optic / iron sights (`|ndc| < 0.0003`, `< 1px` off center).
- **360° 4-Threat Halo Damage Radar:** Simultaneous 4-directional HUD threat arcs color-coded by damage source (Red ballistic, Acid Green toxic spit, Amber blast) tracking live camera yaw cleanly without cluttering the viewport.
- **Distinct Weapon, Infected, Soldier & Voice-Over Audio:** Synthesized multi-layer acoustic signatures for all 6 weapons, distinct infected vocalizations and Purge Corps tactical radio barks, plus toggleable Web Speech tactical voice-overs (`VOICE: ON/OFF` in the pause menu).
- **Non-Locking Sprint-to-Slide & Sprint-Preserving Jump:** Crisp `0.62s` tactical slide with golden-amber `SLIDE` badge feedback that smoothly restores upright sprint momentum without locking crouch, plus airborne sprint-momentum preservation through jumps and clean landing continuation.
- **Mobile `844×390` Clarity & Regression Polish:** Crisp, high-contrast touch button labels (`11/11` in-viewport), above-the-fold mobile pause controls, zero HUD-editor/pause spine drift, properly scaled upright bow grip, and clean Redeploy/Cutscene state resets.

## V2 Overhaul Foundation

- **12 Genuinely Distinct Rigged Mixamo Characters + 18 Shared Mocap Animations (`mixamo_anims_shared.glb`):** Zero single-rig reuse — 5 unique playable immune survivors (`marcus_swat.glb`, `elena_breacher.glb`, `leo_scout.glb`, `talia_hazmat.glb`, `jax_eod.glb`), 6 distinct infected archetypes (`zombie_shambler.glb`, `zombie_sprinter.glb`, `zombie_spitter.glb`, `zombie_stalker.glb`, `zombie_brute.glb`, `boss_specimen0.glb`), and the Purge Corps tactical hierarchy including **Commander Vance ("The Warden")** (`warden_vanguard.glb`), calibrated at 1:1 anatomical heights with on-demand GLB loading and explicit GPU disposal on swap.
- **3-Chapter Seamless Story Campaign with Live 3D Cinematics & Connected Transit Gates:** Continuous narrative campaign from **Chapter I: Ward 5 Quarantine Hospital** → recessed East Ambulance Exit Bay → **Chapter II: Sector 7 Urban Transit Yard** → East Armored Freight Spur → **Chapter III: Sektor-9 Industrial Foundry**, featuring sweeping Bezier 3D chapter intros with per-survivor monologues, live dual-boss helipad climax (**Specimen-0** vs. **Commander Vance**), ascending **UH-60 Black Hawk** extraction flyout orbit, 3 branching endings, and 5 toggleable story modules in `src/data/storyModules.json`.
- **Map-Specific Signature Modes + Core Modes:**
  - **Ward 5: Quarantine Hospital (`110 m × 90 m`)** — *Blackout Containment*: restore 3 power breakers in claustrophobic flickering corridors under Night Stalker & Breacher pressure.
  - **Sector 7: Urban Transit Yard (`160 m × 120 m`)** — *Crossfire Warzone* (Sandbox): live three-way faction war with real-time spawn sliders and open East Transit Gate roaming.
  - **Sektor-9: Industrial Factory (`140 m × 110 m`)** — *Vertical Siege*: multi-tier steel catwalk wave defense with escalating boss waves.
  - Also playable across arenas: **3-Chapter Story Campaign**, **Endless Siege**, and **Scavenge & Extraction**.
- **Overhauled FPP/ADS Weapons, 1-Tap ADS & Sticky Aim Assist:** Zero-clipping first-person & third-person weapon rigs (`M4A1 Carbine`, `Benelli M4 Shotgun`, `Compound Bow`, `Suppressed MP5-SD`, `Suppressed Glock-17`), tactical melee slash, grounded tactical slide & armed two-handed crouch walk, configurable **Sticky Aim Assist (`OFF` / `STD` / `HIGH`)**, and **1-Tap ADS** toggle.
- **Interactive Custom HUD Editor (Mobile & Tablet):** In-game drag, scale, and opacity customization with instant **2-Thumb**, **3-Finger**, and **4-Finger Claw** competitive presets (verified zero widget overlap on `844×390` landscape viewports), alongside seamless Desktop KB+M (Pointer Lock) and W3C Standard USB/Bluetooth Gamepad (Xbox, DualSense/DS4, Switch Pro) support.
- **Verified `<= 100 DC` Everywhere:** Merged static arena geometry, shared archetype materials, `InstancedMesh` props/tracers/decals, frustum + arena-tuned distance culling (`40m` Ward 5, `66m` Sektor-9, `95m` Sector 7), hard DPR ceiling (`1.5×` Balanced / `1.0×` Cool Laptop Mode), 45/60 FPS limiter, dynamic resolution scaling (> 20 ms), and a single shadow-casting `DirectionalLight` — verified across every scenario:
  - Survivor Turntables: **`36–38 DC`**
  - Ward 5 Story & East-Facing Full Corridor (TPS & FPS): **`43–68 DC`**
  - Sector 7 Story & Crossfire (Day/Night, 4 cameras): **`42–83 DC`**
  - Sektor-9 Story, Dual-Boss Helipad Climax & Crossfire (4-yaw): **`35–75 DC`**
  - UH-60 Black Hawk Ending Flyout Orbit: **`60–80 DC`**
  - Mobile `844×390` Touch Combat: **`44–97 DC`**

## Architecture & Engineering Stack

- **Renderer:** Vanilla Three.js (`r187`, TypeScript, Vite) using `WebGPURenderer` (`three/webgpu`) with automatic WebGL2 fallback, material-first opaque sorting (`setOpaqueSort`), Poly Haven CC0 HDRI IBL, `ACESFilmicToneMapping`, and a **TSL (`three/tsl`) `opacityNode` Wall-Occlusion Cutaway Shader** on `MeshStandardNodeMaterial`.
- **Physics & Spatial Queries:** `@dimforge/rapier3d-compat` (WASM) character capsules & dynamic/static colliders + `three-mesh-bvh` accelerated static level raycasting (hitscan ballistics, TPS spring-arm collision, staggered AI sightlines).
- **Navigation:** Pure-JS `navcat` multi-tile NavMesh with bidirectional off-mesh vault/climb links across waist-high jersey barriers, stairs, and elevated catwalk ramps.
- **4 Hot-Swappable Camera Perspectives (`V` / `R3`):** 3D Elevated Telephoto (30° FOV, 45° pitch), True Orthographic Isometric (1.00× parallel scale), Over-the-Shoulder TPS (spring-arm BVH), and First-Person Tactical (75° FOV, holographic ADS).
- **Spatial 3D Web Audio & Lightweight 2D Radar:** Procedural Web Audio API sound engine with 3D spatial attenuation + zero-3D-pass HTML5 Canvas 2D circular radar minimap, deduplicated radio subtitle ticker, and dedicated boss health bars.

## Playable Immune Survivors

| Survivor | Callsign | Loadout | Passive & Active Perk |
| --- | --- | --- | --- |
| **Sgt. Marcus Cole** | `ZERO` | M4A1 Carbine / Glock-17 Sup. | Combat Conditioning (1.45× ADS, +30% stamina) · **Tactical Pulse** radar scan |
| **Elena Vance** | `SENTRY` | Benelli M4 / Glock-17 Sup. | M50 Sealed Containment (50% acid resist) · **NVG Visor + Shock Trap** |
| **Leo Volkov** | `GHOST` | Compound Bow / MP5-SD | Bio-Scanner Delay (1.85× lock delay, +35% headshot) · **Steady Breath** |
| **Dr. Talia Lin** | `DOC` | MP5-SD / Glock-17 Sup. | Bleed Immunity + Fast Patch · **Biochem Surge** heal & stamina boost |
| **Jax Okafor** | `RHINO` | Benelli M4 / M4A1 Carbine | Heavy EOD Rig (75% stagger resist) · **Shrapnel Lure** explosive decoy |

## Commands

```bash
npm install
npm run dev          # Local dev server (http://localhost:5173)
npm run typecheck    # Strict TypeScript check
npm run build        # Production bundle -> dist/
npm run preview      # Serve production build (http://localhost:4173)
```

## Credits

- 3D Character Rigs & Mocap Animations: Adobe Mixamo (12 distinct rigged GLBs + 18-clip shared in-place pack)
- Environment HDRIs & CC0 PBR Textures: **Powered by Poly Haven**
