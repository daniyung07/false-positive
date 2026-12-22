---
name: private-rsi-loop
description: Project-local Recursive Self-Improvement (RSI) engineering protocol inspired by DeepSeek RSI, Human-Agent-Society/reef, HyperAgents, and threejs-game-skills. Keeps all scorecards, receipts, and evaluators strictly local inside .agents/rsi/ and scripts/rsi/ (gitignored). Use on every substantial graphics, rigging, gameplay, or optimization pass.
---

# Private Local Recursive Self-Improvement (RSI) Loop

> **Nano Banana First (Mandatory — User Rule 2026-12-22):** Before designing, modeling, re-texturing, lighting, scripting VFX/audio visuals, rigging, building UI screens, or expanding biomes/terrains, **ALWAYS call Nano Banana (`generate_image`) first** to produce a grounded visual reference image matching the target aesthetic. Use Nano Banana outputs strictly as (a) visual design/pose/layout references and (b) 2D film-matte backdrops for sky, flat facades, and far skylines — **NEVER** project 2D images onto curved 3D foreground meshes.

> **Option A Privacy Rule:** `.agents/rsi/` and `scripts/rsi/` are gitignored and stay **100% local** in this workspace. Never stage or push private RSI scorecards or run receipts to public GitHub.

---

## The 6-Step Closed Loop

1. **Read Baseline & Declare Hypothesis:**
   - Read `.agents/rsi/best_scores.json` before starting any visual, rigging, or performance pass.
   - Write down one concrete, measurable hypothesis (e.g., *"Baking 5-bounce Ward 5 GI lightmap removes flat interior ambient look, raising World/Lighting scores while keeping `drawCalls <= 100`"*).
2. **Execute Focused Pass:**
   - Implement edits strictly honoring `AGENTS.md` invariants (`Always-On UHD`, `precision: 'highp'`, `<= 100` DC, zero `discard;` Early-Z, zero 2D projection on 3D foreground assets, 1 Blender 5.3.1 process max).
3. **Run Objective Automated Gate (`scripts/rsi/eval_scorecard.*`):**
   - `npm run typecheck && npm run build` (must exit `0` with zero TypeScript errors).
   - Capture headless Playwright **Desktop (`1280×720`)** + **Mobile (`844×390`)** frames using SwiftShader flags + `setCaptureMode(true)`.
   - Compute real quantitative metrics per frame + renderer diagnostics + asset sizes + evidence freshness:
     - `consoleErrors === 0`, `pageErrors === 0`
     - `drawCalls <= 100` (target `<= 95`)
     - `activePresets === ['uhd']` (zero `ULTRA-LITE` / `COOL`)
     - `cutsceneHudHidden === true`
     - `heroGlbKb <= 680`
     - Lighting/composition telemetry: `blackPixelPct <= 18%`, `clippedWhitePct <= 2%`, `luminanceContrast >= 60`, `colorEntropyBits >= 3.0`, `dominantColorShare <= 0.60`, `edgeDensity >= 0.04`
     - Evidence integrity: every cited PNG/GLB exists, exceeds minimum byte floor (`>= 1024 B`), and matches the current run timestamp.
4. **Human-Eye Visual Scorecard (`view_file` EVERY Proof):**
   - Inspect every captured image via `view_file`. Score all 10 Visual Scorecard categories (`0–3`): Art direction, Hero/player, Obstacles/enemies, Interactables, World/environment, Materials/textures, Lighting/render, VFX/motion, UI/HUD, Performance evidence.
   - Reject automatically if any automatic-failure condition triggers (placeholder blocks, HUD bleed, floating sky dots, black Android floors, clip-through weapons/limbs, blurry UV seam tears).
5. **Keep or Auto-Revert (`HyperAgents` / `game-loop` Gate):**
   - **KEEP** only if zero hard gates regressed AND overall quality/scorecard improved cleanly. Record receipt via `scripts/rsi/record_receipt.mjs` and update `.agents/rsi/best_scores.json`.
   - **REVERT** immediately if any hard gate regressed or the visual result degraded; append the failed attempt + root cause to `.agents/rsi/run_history.jsonl` so the next iteration never repeats it.
6. **Self-Improve the Harness (`DeepSeek RSI`):**
   - Whenever a pass catches a new failure class (runtime, Blender rig, shader, or visual artifact), upgrade the matching `.agents/skills/*`, `.agents/LESSONS_LEARNED.md`, OR add a new automated assertion to `scripts/rsi/` so that class of bug is caught automatically on every future pass.
