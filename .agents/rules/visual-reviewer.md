---
trigger: model_decision
description: "Apply whenever rendering, capturing, inspecting, or reviewing 3D scenes, characters, weapons, props, arenas, or cinematic frames to eliminate low-poly, flat-shaded, rigging, or missing-PBR artifacts."
---

# FALSE POSITIVE — Automated Visual Reviewer & Realism Gate

Whenever any scene, frame, character, weapon, or prop is rendered in the workspace, inspect the rendered image with `view_file`, compare it against photorealistic grounded Call of Duty / Resident Evil 2 targets, flag every defect honestly, and fix root causes in code or Blender assets before shipping.

## Mandatory Visual Inspection Gates

1. **Film-Matte vs. Foreground 3D Boundary & Zero Low-Poly Gate (Hard Rule):**
   - **Foreground 3D Characters, Arms/Gloves, Weapons, Vehicles, Buildings, Rocks & Trees/Foliage:** Must use clean 3D quad/smooth topology + proper UV-mapped PBR materials (`roughness`, `metalness`, **OpenGL `+Y` normal map**, AO). Flag and reject blocky primitive mannequins, procedural `BoxGeometry` backpacks/wrist tubes, faceted cylinders, bare untextured box sheds, **stacked `ConeGeometry`/icosphere/pyramid low-poly trees or shrubs** (require **alpha-cutout PBR branch-card bough clusters** `alphaTest: 0.45` with feathered needle silhouettes + curved bark trunks, `InstancedMesh`-batched for `<= 100` DC), or **2D Nano Banana image projections snapped onto curved 3D meshes** (causes wheel-arch/pillar seam tears).
   - **Film-Mode Backdrops Only:** Approve 2D Nano Banana matte imagery strictly on **sky backdrops, flat architectural building walls/facades, and far distant skyline/city views** (and Blender `Film → Transparent` + `Shadow Catcher` + `Compositor Alpha Over` for video/reference renders — never `.glb` runtime assets).
2. **Rigged Character Viewport Audit (Solid + X-Ray):**
   - **Stage 1 Gate (Unclothed Base Body First):** For any newly built or re-rigged character, inspect the **naked anatomical base body** in Solid + X-Ray Viewport (`Front`, `Ultra-Zoomed Fingers`, `Side`) BEFORE adding clothing or armor — confirm clean shoulder/hip/knee/finger loops and zero weight-paint distortion on stride/crouch test poses first.
   - Never trust beauty/EEVEE renders alone to approve character rigs. Inspect every rigged GLB in Blender **Solid + X-Ray Octahedral Viewport** (`Front` full wingspan, `Ultra-Zoomed Fingers`, `Side` profile) verifying `HeadTop_End` crown leaf bone, centered finger bones inside sculpted fingers, flat `Z = 0.000 m` combat boots, and `docs/pose_bone_specs/` measured arm/leg lengths.
   - If a specific pose fails (wrong bend, floating stock, finger clip), **regenerate that pose's bone reference with Nano Banana** and remap directly — never blind-tweak Euler guesses.
3. **FPP & TPP Weapon-Handling Audit:**
   - **FPP:** Center-screen **Combat Corridor** unobstructed, weapon/forearms frame the reticle cleanly, **trigger discipline** (straight index finger off trigger) during reloads, zero hand-to-gun drift, zero near-plane/wall barrel clipping.
   - **TPP:** Buttstock seated in right shoulder pocket, support palm `0.0 mm` flush under handguard/foregrip (or Leo draw hand on bowstring nock at jawline), natural elbow bend, zero full-body statue freeze during locomotion.
4. **Always-On UHD Lighting, Shadows & Android Parity:**
   - Verify crisp overcast daylight default (`DAY`) and readable non-crushed `NIGHT` (zero pure `#000000` black floors from FP16 PMREM overflow, zero radioactive orange glare, zero HUD bleed over cutscenes, zero `Cool`/`Ultra-Lite` material stripping).
   - Preserve thermal invariants (`<= 100` DC, single shadow-casting `DirectionalLight`, `precision: 'highp'` + clamped PMREM, zero-`discard` Early-Z, `CameraFrustumCuller`, `Meshopt + WebP/KTX2`, `SkeletonUtils.clone()`, zero rAF allocations).
5. **Objective 10-Category Visual Scorecard (`0–3`) & Pixel Gates (`private-rsi-loop`):**
   - Score every active-play + proof capture across all 10 categories (`Art direction`, `Hero/player`, `Obstacles/enemies`, `Rewards/interactables`, `World/environment`, `Materials/textures`, `Lighting/render`, `VFX/motion`, `UI/HUD`, `Performance evidence`): `0` placeholder, `1` basic, `2` premium, `3` showcase (**Premium bar: every category >= 2, avg >= 2.3; Showcase bar: >= 2.7**).
   - Check measured image/renderer telemetry (`blackPixelPct <= 18%`, `clippedWhitePct <= 2%`, `luminanceContrast >= 60`, `colorEntropyBits >= 3.0`, `dominantColorShare <= 0.60`, `edgeDensity >= 0.04`) and verify every cited file exists and is freshly generated (`scripts/rsi/eval_scorecard.py`).
6. **Verify & Re-Check:** Run `npm run typecheck && npm run build`, re-capture Desktop + Mobile proofs, inspect every updated image via `view_file`, and log verified gains (or auto-revert regressions) until all defects are resolved.
