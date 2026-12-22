---
name: blender-vfx-cinema
description: Procedural gunfire, tracers, bullet impacts, sparks, occludable lasers, and Cell Fracture destruction VFX in Blender 5.3.1 (AgX-safe) and their lightweight Three.js UHD ObjectPool (<=100 DC) translations, plus headless Blender 5.3.1 EEVEE Next / Cycles cinema stability guardrails and archived historical shot lessons.
---

# Blender 5.3.1 Procedural Combat VFX, Three.js Translation & Cinema Stability

> **Nano Banana First (Mandatory — User Rule 2026-12-22):** Before designing, modeling, re-texturing, lighting, scripting VFX/audio visuals, rigging, building UI screens, or expanding biomes/terrains, **ALWAYS call Nano Banana (`generate_image`) first** to produce a grounded visual reference image matching the target aesthetic. Use Nano Banana outputs strictly as (a) visual design/pose/layout references and (b) 2D film-matte backdrops for sky, flat facades, and far skylines — **NEVER** project 2D images onto curved 3D foreground meshes.

> Synthesizes `@nocluse1` (`CcM-cqrx2_c`) native procedural VFX (zero fluid simulations, zero paid add-ons) with FALSE POSITIVE's Blender 5.3.1 `AgX` / EEVEE Next / Cycles cinema guardrails and `ObjectPool.ts` (`<= 100` DC) real-time engine equivalents.
> Historical Dec 11–17 15-shot (`S01`–`S15`) cinema incident logs are archived in [`references/cinema-lessons-archive.md`](./references/cinema-lessons-archive.md).

---

## 1. Native Procedural Combat VFX in Blender 5.3.1 (Zero Fluid Sims)

1. **Muzzle Flashes (1-Frame Snap — NEVER smooth scale fade!):**
   - *Geometry (1 joined object, Origin at barrel exit):* `Muzzle_Front` (front plane + 4-sided UV-unwrapped open funnel) + `Muzzle_Side` (two perpendicular elongated planes crossed along barrel axis).
   - *Shader (`Muzzle_Front`):* `TexCoord (UV)` → `Mapping (Texture, Loc 0.5/0.5)` → `Gradient (Quadratic Sphere)` → `ColorRamp` (tight inside quad). Drive a `Noise (4D, W = #frame)`'s `Mapping.Scale` via `Gradient → Map Range` to streak noise radially outward! Mix Gradient + Noise → **two separate `ColorRamp`s**: `#1` pure B&W into `Mix Shader.Fac (Transparent [1], Emission [2])` and `#2` fire color into `Emission.Color`.
   - *Timing:* Snap ON strictly for **1 frame** (`scale 0→1→0` or `hide_render`), followed by gunsmoke. For auto-fire, emit from a tiny `Child Of` muzzle plane (`Lifetime = 1f`, `Gravity/Wind/Turbulence = 0`, `Rotation Random Phase = 1.0`, `Count / Duration * FPS * 60 = RPM`), **Bake** cache.
2. **Tracers:**
   - *With Motion Blur:* Tiny `Emission` cube/icosphere emitted on a 2nd particle system stretches naturally into streaks.
   - *Without/Low Motion Blur:* Two perpendicular crossed planes with UV tail-fade gradient shader (`white tip → amber → 0 alpha`). If emitted sideways, rotate geometry in **Edit Mode** (`A → R`).
3. **Single & Multi-Impact Sparks / Debris / Craters:**
   - *Single Impact (1-frame burst):* Stack 4 particle systems on 1 emitter plane: Big/Small `Debris` Collection (bevel-corner + high-Fractal subdivided rocks) + Big/Small emissive `Sparks`, floor `Collision` ON, plus PBR bullet-hole crater (`Displacement and Bump` + `Boolean Difference` snapped from underground on frame `F`) and keyed black-bg smoke puff via `Import Images as Planes`.
   - *Multi-Impact Strafes:* Single emitter with long duration and **`Object Velocity = 0.0`** (critical so teleports don't fling particles!). Use `Snap to Face (Align Rotation = OFF)`, key random hit points every 2f, and set ALL location keyframes to **`Interpolation = Constant`** (clean teleport between impacts; switch to `Linear` for laser sweeps).
4. **Dynamic Occludable Lasers:**
   - Cylinder + single Bone spanning exact length + `Empty` at bone tail (`100%` verts assigned to bone). Add Pose Mode **`Stretch To`** targeting `Empty` with **`Maintain Volume = NONE`** (constant beam width at any range!). Parent spark emitter to `Empty`.
5. **Cell Fracture + Rigid Body Destruction:**
   - Subdivide target → `Quick Effects → Cell Fracture` → assign **`Material Index = 1`** (dark charred interior PBR — never bright cardboard faces!) → `Rigid Body → Add Active`.
   - Keyframe `Rigid Body → Animated` (`Checked F-1 → Unchecked F`) on 1 shard → `Ctrl+L → Link Animation Data` to all shards.
   - Hide pre-fracture seams with a `1.002×` intact shell hidden on frame `F`. Trigger shatter with a **2–4 frame impulse `Force Field`** (`Strength: 0 → high → 0`), then bake `240 Hz` Rigid Body cache (`blender_physics_sim.py`).

---

## 2. `AgX` / `ACESFilmic` Color Management & Ray-Visibility Rules

- **Fix `AgX` Orange→Red Shift (`CcM-cqrx2_c` gotcha in Blender 4.2+/5.3):** NEVER plug a colored `ColorRamp` into `Mix Shader.Fac` (only luminance is read). Keep `ColorRamp #1` pure B&W alpha, keep `view_transform = "AgX"`, `look = "None"` (NEVER `High Contrast`), shift fire stops warmer/yellower (`#D83808 → #FFAE24 → #FFF4B8`) at `Emission Strength = 12–28`, and pair with Compositor `Glare (FOG_GLOW)`.
- **Cycles Performance Law:** Set `mat.cycles.emission_sampling = "NONE"` + camera-only rays (`visible_shadow/diffuse/glossy/transmission/volume_scatter = False`) on ALL flash/tracer/spark/laser/rain/smoke VFX so they never thrash the Light Tree; drive scene bounce light with a 1-frame `POINT` light.
- **EEVEE Next Transparency Law:** Set `surface_render_method = "BLENDED"` on transparent VFX shaders (avoids 2-sample `DITHERED` stipple), and NEVER sweep `BLENDED` volumetric cones across foreground actors in `film_transparent=True` Pass B.

---

## 3. Direct Three.js UHD `ObjectPool.ts` Translations (`<= 100` DC, Zero rAF Allocs)

| VFX Element | Three.js UHD Implementation (`src/engine/ObjectPool.ts`) | DC Cost |
|---|---|---:|
| **Muzzle Flashes** | `worldFlashMesh` (16 slots): 1 front star/funnel plane + 2 crossed side planes sampling a 2×2 procedural `CanvasTexture` atlas (`AdditiveBlending`, `depthWrite: false`, `toneMapped: false`). Snap ON `1–2` frames (`0.033–0.048s`), randomize UV tile + Z-roll per shot, spawn 1 gunsmoke puff via `chemCloudMesh` on flash-off. | `0` extra (existing 1 DC) |
| **Tracers** | `tracersMesh` (48 slots): crossed-plane/tapered bolt with 1D V-axis gradient alpha `CanvasTexture` (white core → amber tail → `0` alpha). | `0` extra (existing 1 DC) |
| **Bullet Impacts** | Layer: normal-mapped crater `decalMesh` (`polygonOffset: -3`, BVH-aligned) + `chemCloudMesh` smoke puff + dual-tier `sparksMesh` (fast narrow sparks + gravity embers) + optional `debrisMesh` (bevel-faceted chunk `InstancedMesh`, analytical gravity/ground bounce). Throttle decals/smoke to every 3rd hit on auto-fire. | `0–1` DC |
| **Dynamic Lasers** | Unit `CylinderGeometry(0.008, 0.008, 1.0, 6, 1, true)` shifted `+0.5 Y` (origin at muzzle/PEQ-15). Raycast `physics.raycastStatic()`, align via `setFromUnitVectors`, scale `(1, hitDist, 1)` (constant width!), place dot/sparks via `flareGlowMesh` + `sparksMesh`. | `0–1` DC |
| **Destructibles** | Pre-fracture props offline in Blender (`6–10` dark-interior shards → 1 shared low-poly shard mesh). Keep intact prop in static `InstancedMesh` (zero seams); on break, zero-scale intact slot, remove BVH proxy, call `markStaticShadowDirty()`, burst `8–12` pooled shards (`debrisShardMesh`, analytical radial impulse + bounce + sleep). | `+1` DC arena-wide |

---

## 4. Headless Blender 5.3.1 Cinema Stability Checklist

1. Strictly **1 Blender process** (`pgrep -af blender` empty, `nice -n 10`, `/home/antigravity/tools/blender5/blender`).
2. Chunk headless EEVEE Next renders to `<= 12–16` frames/subprocess (prevents llvmpipe `~150–200 MB/frame` leak) and end scripts with `sys.stdout.flush(); os._exit(0)` to bypass Mesa EGL teardown `-11` crashes.
3. Guard every in-place material-modifying helper with a persistent datablock custom property (`m["_fp_*"] = True`) so shader nodes NEVER compound across frames/duplicates, and call `bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=False, do_recursive=True)` between frames.
4. Never import `PIL` inside Blender Python; run image grading/4K strips via `/usr/bin/python3`. Always verify `transparent_max_bounces >= 6` and bake `240 Hz` Bullet + `Pin_Cloth` caches before Cycles.
