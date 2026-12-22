---
name: threejs-uhd-android-perf
description: Always-On UHD rendering optimization, real-Android WebGL2 highp + PMREM safety, frustum/BVH culling, animation recovery, Playwright SwiftShader QA, and signed APK verification runbook for FALSE POSITIVE. Use when optimizing frame rate, debugging Android GPU glitches, or building/verifying release APKs.
---

# Three.js Always-On UHD & Real-Android Performance Runbook

> **Nano Banana First (Mandatory — User Rule 2026-12-22):** Before designing, modeling, re-texturing, lighting, scripting VFX/audio visuals, rigging, building UI screens, or expanding biomes/terrains, **ALWAYS call Nano Banana (`generate_image`) first** to produce a grounded visual reference image matching the target aesthetic. Use Nano Banana outputs strictly as (a) visual design/pose/layout references and (b) 2D film-matte backdrops for sky, flat facades, and far skylines — **NEVER** project 2D images onto curved 3D foreground meshes.

> **Non-Negotiable Philosophy:** FALSE POSITIVE (`< 100 MB`) is **ALWAYS UHD**. Never add `ULTRA-LITE`, `COOL`, or material/shadow-stripping fallback modes. Achieve smooth 45/60 FPS strictly through real rendering engineering.

---

## 1. Real-Android WebGL2 FP16 Safety (Zero Black Floors)

1. **Mandatory `precision: 'highp'`:** Mobile defaults directly to native `THREE.WebGLRenderer` (WebGL2, `precision: 'highp'`). **NEVER** use `precision: 'mediump'` — SwiftShader emulates `mediump` as `fp32` (hiding the bug in QA), while real Android Adreno/Mali GPUs overflow `fp16` (`max 65,504`) into `NaN` inside `PMREMGenerator`, turning floors `92%+` pure `#000000` black.
2. **HDRI Firefly Clamp & Sanitizer (Before `PMREMGenerator.fromEquirectangular`):**
   - Handle BOTH `HalfFloatType` (`Uint16Array` via IEEE-754 half decode/encode) AND `Float32Array` HDR buffers.
   - Replace any `NaN`, `Infinity`, or `< 0` texel with `0`.
   - Clamp max channel luminance to **`<= 10.0`** (Day) / **`<= 4.5`** (Night) — prevents `15,488`-nit sodium lamps in `storm_night_1k.hdr` from blowing out grazing angles or overflowing GPU registers.
   - Cool-balance night HDRI RGB (`R × 0.38, G × 0.64, B × 1.18`) and tune `ATMOSPHERE_LIGHTING.night` (`sunIntensity: 1.75`, `hemiIntensity: 0.72`, `envIntensity: 0.42`, `exposure: 1.12`) so Night stays moody and 100% readable.

## 2. "Rule of Blender" — Only Render What the Camera Sees (`<= 100` DC)

1. **100% Hardware Early-Z:** Keep **2-mode camera ONLY** (`TPP 58° ↔ FPP 75°`) and **ZERO `discard;` statements** in opaque wall/floor shaders so mobile TBDR GPUs retain full Early-Z / Hidden Surface Removal.
2. **Frustum Culling (`CameraFrustumCuller`):**
   - Track camera projection dirty state (`lastProjM00`, `lastProjM11`) as well as pose so FOV zooms immediately refresh visibility.
   - Register static `InstancedMesh` prop batches & skyline rings; mark mutable/destructible instanced batches `userData.dynamicInstances = true` so `CameraFrustumCuller` never overwrites runtime zero-scaled slots.
   - Hide outdoor skyline rings whenever the player is enclosed indoors inside Ward 5.
3. **Occlusion & LOD Culling:** Run staggered 3-ray `three-mesh-bvh` wall-occlusion culling for distant skinned enemies and distance-staggered AI animation/IK LOD.
4. **Static Mobile Shadow Cache:** Single shadow-casting `DirectionalLight` (`2048px / 46m` desktop; `1024px / 32m` player-focused mobile with `shadowMap.autoUpdate = false`, rebaked via `markStaticShadowDirty()` on arena mount, destructible shatter, or `> 6.5 m` player travel). Never set `castShadow = true` on `PointLight`.
5. **UHD Resolution & Frame Limiter:** `maxDpr = 1.5` desktop / `1.25` mobile, `minDynamicScale = 0.90`, user-toggleable `60 / 45 FPS` cap, `prewarmShaders()`, zero allocations inside `requestAnimationFrame`.

## 3. Lifecycle, Animation & Cutscene Invariants

- **Cutscenes & Deploy Menu:** Enforce `body.cinematic-active #hud, #touch-controls { display: none !important }`; start chapter intro cinematic BEFORE `hud.setScreen('playing')`; pass `{ preserveLighting: true }` in `deployMatch()`; keep Deploy showcase in heroic front-facing 3/4 sway (`-0.22 + sin(t*0.55)*0.34`).
- **`LayeredAnimController` Self-Heal:** Always `stop()` + zero weight on deduplicated `legacyActions` every frame, expose `resumeAll()` (called by `CinematicDirector.restoreSnapshots()`), and auto-restart stopped weighted clips inside `update()`.
- **Texture Clone & Arena Swap Guards:** When cloning a `TextureLoader.load()` texture while `!baseTex.image`, set `tex.version = 0` until `onLoad`; guard `rAF` with `if (arenaSwitchInProgress) return`.
- **Single-Pass Viewmodel FOV Decoupling:** Compensate `fpsViewmodelAnchor` scale inversely during world FOV punches / ADS zoom (`0` extra render pass / `0` extra DC) and keep FPP locomotion camera roll near `0°`.

## 4. Verification & Signed APK Release Gate

1. Run `npm run typecheck && npm run build` (strictly `0` errors).
2. Capture Playwright Desktop (`1280×720`) + Mobile (`844×390`) proofs using `--enable-unsafe-swiftshader --disable-gpu-compositing --use-gl=angle --use-angle=swiftshader` and `setCaptureMode(true)`. Confirm `0` console/page errors, `<= 100` DC, and inspect EVERY PNG via `view_file`.
   - **Batch Chromium Sessions to Prevent SwiftShader OOM/Swap Thrash:** Never run 10+ multi-tier/multi-viewport captures inside one long-lived Chromium `gpu-process` — SwiftShader retains compiled LLVM JIT shaders until `browser.close()`. Split heavy QA suites into 2–3 sequential single-Chromium batches (strictly 1 browser alive at a time, e.g. `Ultra/Night` → `Live Tier Round-Trip` → `Mobile`), and parallelize non-CPU checks (SHA256, static audits, PNG `view_file` inspection) rather than rerunning full builds.
3. Build signed release APK via `bash scripts/build-apk.sh` (keystore `/home/antigravity/.android/false-positive-release.jks`), then verify: `exact_parity` with `dist/`, `apksigner` v2/v3 pass, `zipalign` pass, `ZIP_STORED` media, and offline Android `844×390` Playwright smoke + `view_file` before uploading to Google Drive (`1gRkW1eADHb09tyYayf5zr7wLThXlorvM`).
