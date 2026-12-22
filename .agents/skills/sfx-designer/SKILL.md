---
name: sfx-designer
description: Measurement-driven procedural and layered SFX / ambience design pipeline ("AI can't hear, so it measures"). Use when auditing, synthesizing, layering, or mastering weapon gunfire, reloads, impacts, grenades, footsteps, infected vocals, or dark room-tone beds for FALSE POSITIVE or video/cinema renders.
---

# SFX Designer — Measured Game & Cinema Audio Pipeline

> **Nano Banana First (Mandatory — User Rule 2026-12-22):** Before designing, modeling, re-texturing, lighting, scripting VFX/audio visuals, rigging, building UI screens, or expanding biomes/terrains, **ALWAYS call Nano Banana (`generate_image`) first** to produce a grounded visual reference image matching the target aesthetic. Use Nano Banana outputs strictly as (a) visual design/pose/layout references and (b) 2D film-matte backdrops for sky, flat facades, and far skylines — **NEVER** project 2D images onto curved 3D foreground meshes.

> **Core Principle:** *"The AI can't hear, so it measures instead of guessing."* Never ship unmeasured synthetic noise or blind gain boosts — every stem and final mix must pass numeric loudness, peak, clipping, silence, tail, and spectral-balance gates via `ffmpeg` (`ebur128`/`astats`) and Python (`numpy`).

## 6-Step Workflow

1. **Study the Visual Events & Timing:**
   - For video/cutscenes: probe duration/fps with `ffprobe` and timestamp exact visual triggers (muzzle flash frame, brass ejection, mag-out/mag-in/bolt-rack keyframes, explosion peak, debris tail).
   - For Three.js runtime cues: read exact weapon/animation durations and `AudioContext` call sites (via `CODE_MAP.md` / `rg -n`) so audio tails and mechanical clicks lock to actual animation checkpoints.
2. **Confirm Sound Direction (Interview / Brief):**
   - **Style:** Default for FALSE POSITIVE is **Realistic / gritty** (military & physical — punchy supersonic crack + low chest thump + tight urban slapback; zero sci-fi lasers or cartoon booms). Alternative modes when asked: *Hybrid game-cinematic* or *Stylized*.
   - **Bed:** **SFX + dark room tone** (subtle wind/distant rain/urban hum carrying silences so nothing feels dead-digital) vs *SFX only* vs *Music bed*.
3. **Write a Cue Sheet & Layer Plan:**
   - Break every hero event into discrete stems (e.g., **Gunfire:** `transient_crack` + `mechanical_bolt` + `sub_body` + `environment_tail` + `shell_clink`; **Reload:** `mag_release` + `mag_slide_out` + `pouch_rustle` + `mag_seat_lock` + `bolt_rack`).
   - Plan stereo/distance attenuation & subtle per-shot pitch/filter jitter so rapid fire never sounds robotic ("machine-gun effect").
4. **Gather & Measure Source Stems:**
   - Reuse clean verified local samples under `public/assets/audio/` or synthesize procedural physical layers (`numpy`/Web Audio/Blender/FFmpeg) — **never** download untrusted binaries from social bios.
   - Check sample rate (`44.1kHz`/`48kHz`), mono vs stereo (mono for 3D positional Web Audio emitters; stereo for room tone/UI), leading dead air (`<= 5ms` for interactive gunfire/impacts!), and DC offset (`|mean| < 0.002`).
5. **Render, Measure & Iterate (Mandatory Gates):**
   Run automated checks with `ffmpeg` (`ebur128=peak=true`, `astats`) + `numpy` and iterate until **all** checks pass:
   - **No clipping / inter-sample peaks:** True peak **`<= -1.0 dBTP`** (individual stems `-3.0` to `-1.0 dBTP` headroom; final cinema mix **`<= -1.0 dBTP`**).
   - **Target Loudness:** Cinema/showcase reels **`-10` to `-14 LUFS`** (match platform); gameplay SFX stems balanced consistently (`gunfire` peak loudest, `footsteps/foley` `-14` to `-22 dB` below shots, `dark room tone` `-34` to `-42 LUFS`).
   - **Zero harshness / muddy buildup:** Check FFT band energy (`20–120 Hz` sub, `120–600 Hz` body, `600–3500 Hz` presence/crack, `3.5–12 kHz` air/debris); high-pass room tone & foley gently so low-end doesn't muddy gunfire.
   - **Clean loop & fade tails:** Verify zero-crossing fades (`>= 3–10ms`) on one-shots so no digital clicks/pops occur, and seamless crossfade on ambience loops.
   - **Real-time Web Audio safety:** Confirm `AudioContext.resume()` unlock on first user gesture, polyphony voice capping (no distortion when 10 zombies + rifles fire), and compressed `.mp3`/`.ogg` runtime footprints.
6. **Mux / Integrate & Verify:**
   - For gameplay: rebuild `npm run typecheck && npm run build`, confirm `public/assets/audio/` === `dist/assets/audio/` SHA256 parity, and re-run the automated measurement report (save JSON scorecard under `scratch/audio_qa/`).
   - For video renders: mux with `ffmpeg -c:v copy -c:a aac -b:a 192k`, re-measure the final muxed `.mp4` true peak & LUFS, and document the pass/fail check count.
