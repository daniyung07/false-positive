# FALSE POSITIVE — Realistic 3D Browser Survival Shooter (V4 Polish & Edge Neural TTS)

**Play Live in Chrome (Desktop PC & Mobile — Zero Local Build Heat):**
https://daniyung07.github.io/false-positive/

Built from the **FALSE POSITIVE** Design & Engineering Blueprint for **Chrome on Desktop PC & Mobile** (Keyboard + Mouse Pointer Lock, USB/Bluetooth W3C Gamepad, and Customizable Touch HUD).

## V4 Polish & Edge Neural TTS Highlights

- **10-Actor Microsoft Edge Neural TTS Voice Cast (41 Pre-Baked MP3s, `1.27 MB`):** Every playable survivor, commander, pilot, AI intercom, and combatant speaks with a distinct neural voice (`marcus` `en-US-ChristopherNeural`, `elena` `en-GB-SoniaNeural`, `leo` `en-AU-WilliamNeural`, `talia` `en-US-AriaNeural`, `jax` `en-NG-AbeoNeural`, `aegis` `en-GB-LibbyNeural`, `voss` `en-US-RogerNeural`, `pilot` `en-US-EricNeural`, `purge` `en-US-SteffanNeural`, `warden` `en-US-GuyNeural`) routed through spatial Web Audio clean/radio/PA DSP (`VOICE: ON/OFF` toggle in Pause).
- **KRISS Vector .45 Secondary & Zero Playable Glocks:** Replaced all playable Glock secondaries with the high-RPM **KRISS Vector .45** (`vector_45`, Alpine-FDE Super-V lower housing, dead-center micro-reflex sight `|ndc| < 0.0002`, extended `.45` stick-mag reload, distinct `.45 ACP` acoustic profile) and upgraded primary/secondary pairings across all 5 survivors.
- **Permanent Ammo Economy:** `100%` of defeated Purge Corps soldiers drop glowing golden Ammo Packs at death coordinates (`100%` for Armored Brutes/Spitters/Bosses, `35% → 85%` adaptive Infected drops when low), paired with **2 respawning Armory Ammo Crates** per arena (`25s` simulation-time auto-restock), generous `2.6m` walk-over refills for both weapons, chapter-transit `75%` top-ups, bow arrow recovery, and a crisp **`LOW AMMO`** HUD pill below `25%`.
- **Walkable Vantage Ramps (Zero Un-Climbable Ladders):** Replaced non-climbable vertical ladders with wide sloped steel access ramps wired into `getGroundHeight`, Rapier colliders, BVH, and NavMesh across **Sector 7 Watchtowers (`y = 0 → 5.25m`)** and **Ward 5 South Mezzanines (`y = 0 → 3.80m`)** at `+0` extra draw calls.
- **Honest Visual-Matched Hitboxes & Larger ~1.12× Enemy Silhouettes:** Scaled all infected & Purge Corps archetypes up for clear sightlines and eliminated off-target hitbox padding (`0.0m` air padding) — shared analytic head/torso/leg raycasts guarantee `100%` crosshair/bullet parity (shoulder hits lock crimson; `0.48m` off-shoulder misses cleanly) with pure Halo reticle friction on Touch/Gamepad.
- **4 Crystal-Clear Plain-English Modes & Collapsed Options Drawer:** Streamlined Deploy Menu to 4 plain-English cards (**Story Campaign**, **Zombie vs Human War**, **Survival Waves**, **Escape Mission**) with 1-line descriptions and a collapsed **`⚙ STORY OPTIONS (5 ON)`** drawer (`0` overlaps on Desktop `1280×720` and Mobile `844×390`).
- **3-Tier Mobile Thermal & Performance Optimization (`ULTRA-LITE` / `MOBILE / COOL` / `HIGH`):** Phones auto-default to **Mobile / Cool** (`1.0×` DPR, `12Z/6H`, MSAA off), while **Ultra-Lite** disables the shadow pass (`shadowsEnabled = false`), caps active load to `10Z/5H`, and tightens actor culling to **`53 DC`** (`<= 68 DC`), with all 3 preset buttons cleanly above the fold in Mobile Pause.
- **Silky-Smooth Dithered Sky Dome:** Floating-point Hermite atmospheric gradients with triangular-PDF ordered dithering eliminate daytime radial/grid sky banding (`avgLumStep = 1.05`).

## V3 Halo-Style Overhaul Highlights

- **Halo-Style Finite 3-Chapter Story Campaign & 3D Objective Waypoints:** Default **Story Campaign (3-Act)** mode with finite, hand-paced regional encounters (no infinite mob spam), floating **3D projected world waypoints** with live distance telemetry and off-screen edge clamping, Halo-style milestone banners (`NEXT LEVEL UNLOCKED`), and seamless transit gate progression across **Ward 5 → Sector 7 → Sektor-9**.
- **True Optical ADS Magnification & Pixel-Perfect Dead-Center Sights:** Per-weapon optical zoom with proportional ADS look sensitivity and scope vignette (`M4A1` 34° FPP / ~2.5×, `Compound Bow` 30° FPP / ~2.9×, `Remington 700` 22° FPP / ~4.0×, `KRISS Vector .45` 44° FPP, `MP5-SD`, and `Benelli M4`), critically-damped Halo/CODM camera look & follow smoothing, and coaxially zeroed red-dot / fiber-optic / iron sights (`|ndc| < 0.0003`, `< 1px` off center).
- **360° 4-Threat Halo Damage Radar:** Simultaneous 4-directional HUD threat arcs color-coded by damage source (Red ballistic, Acid Green toxic spit, Amber blast) tracking live camera yaw cleanly without cluttering the viewport.
- **Non-Locking Sprint-to-Slide & Sprint-Preserving Jump:** Crisp `0.62s` tactical slide with golden-amber `SLIDE` badge feedback that smoothly restores upright sprint momentum without locking crouch, plus airborne sprint-momentum preservation through jumps and clean landing continuation.
- **Mobile `844×390` Clarity & Regression Polish:** Crisp, high-contrast touch button labels (`11/11` in-viewport), above-the-fold mobile pause controls, zero HUD-editor/pause spine drift, properly scaled upright bow grip, and clean Redeploy/Cutscene state resets.

## V2 Overhaul Foundation

- **12 Genuinely Distinct Rigged Mixamo Characters + 18 Shared Mocap Animations (`mixamo_anims_shared.glb`):** Zero single-rig reuse — 5 unique playable immune survivors (`marcus_swat.glb`, `elena_breacher.glb`, `leo_scout.glb`, `talia_hazmat.glb`, `jax_eod.glb`), 6 distinct infected archetypes (`zombie_shambler.glb`, `zombie_sprinter.glb`, `zombie_spitter.glb`, `zombie_stalker.glb`, `zombie_brute.glb`, `boss_specimen0.glb`), and the Purge Corps tactical hierarchy including **Commander Vance ("The Warden")** (`warden_vanguard.glb`), calibrated at 1:1 anatomical heights with on-demand GLB loading and explicit GPU disposal on swap.
- **3-Chapter Seamless Story Campaign with Live 3D Cinematics & Connected Transit Gates:** Continuous narrative campaign from **Chapter I: Ward 5 Quarantine Hospital** → recessed East Ambulance Exit Bay → **Chapter II: Sector 7 Urban Transit Yard** → East Armored Freight Spur → **Chapter III: Sektor-9 Industrial Foundry**, featuring sweeping Bezier 3D chapter intros with per-survivor monologues, live dual-boss helipad climax (**Specimen-0** vs. **Commander Vance**), ascending **UH-60 Black Hawk** extraction flyout orbit, 3 branching endings, and 5 toggleable story modules in `src/data/storyModules.json`.
- **Interactive Custom HUD Editor (Mobile & Tablet):** In-game drag, scale, and opacity customization with instant **2-Thumb**, **3-Finger**, and **4-Finger Claw** competitive presets (verified zero widget overlap on `844×390` landscape viewports), alongside seamless Desktop KB+M (Pointer Lock) and W3C Standard USB/Bluetooth Gamepad (Xbox, DualSense/DS4, Switch Pro) support.
- **Verified `<= 100 DC` Everywhere:** Merged static arena geometry, shared archetype materials, `InstancedMesh` props/tracers/decals, frustum + tier-tuned distance culling, hard DPR ceiling (`1.5×` High / `1.0×` Cool / `0.85×` Ultra-Lite), 45/60 FPS limiter, dynamic resolution scaling, and a single shadow-casting `DirectionalLight` (disabled on Ultra-Lite) — verified across every scenario:
  - Survivor Turntables: **`36–38 DC`**
  - Ward 5 Story & Mezzanine Ramp: **`43–68 DC`**
  - Sector 7 Watchtower Ramp & Crossfire (Desktop): **`42–83 DC`**
  - Sektor-9 Story, Dual-Boss Helipad Climax & Crossfire: **`35–75 DC`**
  - Mobile `844×390` Touch Combat (`ULTRA-LITE` 10Z/5H / `COOL` 12Z/6H): **`53 DC`** (`ULTRA-LITE`) / **`89 DC`** (`COOL`)

## Architecture & Engineering Stack

- **Renderer:** Vanilla Three.js (`r187`, TypeScript, Vite) using `WebGPURenderer` (`three/webgpu`) with automatic WebGL2 fallback, material-first opaque sorting (`setOpaqueSort`), Poly Haven CC0 HDRI IBL, `ACESFilmicToneMapping`, and a **TSL (`three/tsl`) `opacityNode` Wall-Occlusion Cutaway Shader** on `MeshStandardNodeMaterial`.
- **Physics & Spatial Queries:** `@dimforge/rapier3d-compat` (WASM) character capsules & dynamic/static colliders + `three-mesh-bvh` accelerated static level raycasting (hitscan ballistics, TPS spring-arm collision, staggered AI sightlines).
- **Navigation:** Pure-JS `navcat` multi-tile NavMesh with walkable steel vantage ramps and bidirectional off-mesh vault links across waist-high jersey barriers and stairs.
- **4 Hot-Swappable Camera Perspectives (`V` / `R3`):** 3D Elevated Telephoto (30° FOV, 45° pitch), True Orthographic Isometric (1.00× parallel scale), Over-the-Shoulder TPS (spring-arm BVH), and First-Person Tactical (75° FOV, holographic ADS).
- **Spatial 3D Web Audio & Lightweight 2D Radar:** Pre-baked Edge Neural TTS voice engine + procedural 7-weapon Web Audio SFX with 3D spatial attenuation, plus a zero-3D-pass HTML5 Canvas 2D circular radar minimap, deduplicated radio subtitle ticker, and dedicated boss health bars.

## Playable Immune Survivors

| Survivor | Callsign | Loadout | Edge Neural Voice | Passive & Active Perk |
| --- | --- | --- | --- | --- |
| **Sgt. Marcus Cole** | `ZERO` | M4A1 Carbine / KRISS Vector .45 | `en-US-ChristopherNeural` | Combat Conditioning (1.45× ADS, +30% stamina) · **Tactical Pulse** radar scan |
| **Elena Vance** | `SENTRY` | Benelli M4 / MP5-SD | `en-GB-SoniaNeural` | M50 Sealed Containment (50% acid resist) · **NVG Visor + Shock Trap** |
| **Leo Volkov** | `GHOST` | Compound Bow / KRISS Vector .45 | `en-AU-WilliamNeural` | Bio-Scanner Delay (1.85× lock delay, +40% headshot) · **Steady Breath** |
| **Dr. Talia Lin** | `DOC` | MP5-SD / M4A1 Carbine | `en-US-AriaNeural` | Bleed Immunity + Fast Patch · **Biochem Surge** heal & stamina boost |
| **Jax Okafor** | `RHINO` | Benelli M4 / MP5-SD | `en-NG-AbeoNeural` | Heavy EOD Rig (75% stagger resist, +25% ammo yield) · **Shrapnel Lure** explosive decoy |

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
- Neural Character & Radio Voice Cast: **Microsoft Edge Neural TTS** (10 distinct neural voices, 41 pre-baked clips)
