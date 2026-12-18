# Google `nano-banana-parallax` 3-Plane Film-Matte Recipes

> Adapted directly from [`google-gemini/demolab/skills/nano-banana-parallax/`](https://github.com/google-gemini/demolab/tree/main/skills/nano-banana-parallax) (`SKILL.md` & `references/prompt-recipes.md`) for FALSE POSITIVE's **2.5D Start/Title screens, SkyDome, flat architectural backdrops, and far skyline layers**.
> **Hard Boundary:** NEVER use these layers on curved 3D foreground characters, weapons, or vehicles (they are strictly 2D film-mode backdrop planes!).

---

## 1. 3-Plane Depth Architecture (`z-scene` + `z-mid` + `z-near`)

Design multi-plane 2.5D title/intro/skyline compositions as one cohesive `16:9` photograph split across up to 3 depth layers:
1. **`z-scene` (`z-far`, Opaque Plate):** Complete background world (`SkyDome` overcast storm clouds / quarantine hospital facade / distant city towers fading into atmospheric mist), with an open calm pocket reserved for clean UI/HUD typography.
2. **`z-mid` (Grounded Mid-Plane RGBA PNG, `--background transparent`):** Midground architectural frame or hazard barricade silhouette grounded cleanly off the bottom/side edge (zero unanchored floating cutouts).
3. **`z-near` (Edge-Anchored Aperture RGBA PNG, `--background transparent`):** Ultra-close framing elements (`0.5–2 m` from lens along `1–2` outer corners/edges, leaving `72–78%` center sightline completely open & unobstructed), drifting `2×–3×` faster than `z-scene`.

## 2. Prompt Patterns & Style Anchors

Keep prompts short (`2–3` natural sentences), anchored by a single cohesive **Style Anchor** matching FALSE POSITIVE's palette:
- **Overcast Quarantine Hospital (Daylight Film Mode):** `"35mm overcast storm architectural photograph in cool steel-slate light, wet rain-slick concrete, weathered biohazard warning tape, subtle volumetric rain mist, deep atmospheric shadows"`
- **Nocturnal Lockdown Outpost (Night Film Mode):** `"cinematic nocturnal architectural photograph under sodium floodlights and cool cyan moonlight, rain-wet tarmac reflections, deep slate shadows, warm backlit interior hospital windows"`

### Scene Plate (`z-scene`, Opaque 16:9)
> `Full-frame edge-to-edge 16:9 [Style Anchor] looking across [distant skyline / hospital exterior courtyard], keeping the upper-left and center-left open sky/mist calm and readable for clean title UI, and keeping outer bottom/side corners understated for foreground framing.`

### Edge Aperture (`z-near` Transparent RGBA)
> `Matching the exact lighting, color temperature, and mist of the scene plate: close-up foreground [steel doorway frame / concrete hazard stanchion / wet rain-streaked glass edge] anchored along the far outer edges and bleeding off the 16:9 borders, leaving the center 75% completely empty and transparent, dark ambient shadows, no white rim light.`

## 3. Quality, Parallax & Mobile Safety Checklist

- **Cohesive Photograph Test:** Verify perspective horizon, light direction, scale, and ground contact across `z-scene / z-mid / z-near` look like one real camera shot.
- **No Same-Edge Yo-Yo Wipes & No Fake Fog Cards:** Keep atmosphere baked into the plate; avoid sliding props in and out of the same screen edge.
- **UI & Pointer-Motion Accessibility:** Enable subtle opposing pointer parallax ONLY on fine pointers (`@media (hover: hover) and (pointer: fine)`), automatically disable on mobile coarse touchscreens and `prefers-reduced-motion: reduce`, immediately hide the 2.5D start backdrop during gameplay so `0` active textures remain allocated, and keep active parallax textures `<= 6`.
