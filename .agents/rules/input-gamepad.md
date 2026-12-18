---
trigger: glob
glob: "src/input/**"
description: "Unified W3C Standard Gamepad, Desktop Pointer Lock, and auto-hiding Mobile TouchControls input rules."
---

# Unified Gamepad, KB+M & Mobile Touch Input Rules

- Support USB/Bluetooth W3C Standard Gamepad, Desktop Keyboard/Mouse (Pointer Lock), and mobile `TouchControls.ts` seamlessly.
- Keep `TouchControls.ts` visible on mobile touchscreens **ONLY when no USB/Bluetooth W3C Gamepad is connected** (`TouchVisibilityMode = 'auto' | 'on' | 'off'`), and auto-hide touch controls immediately whenever a W3C Gamepad connects or Desktop Pointer Lock engages.
- Poll `navigator.getGamepads()` fresh every animation frame (Chromium returns static per-frame snapshots; never cache references).
- Track `prevButtons[18]` (indices `0..17`) for single-frame edge detection (`isPressed && !wasPressed`).
- Apply scaled radial deadzone (`inner = 0.14`, `outer = 0.95`) and exponential aim curve (`exponent = 2.2`) with ~35% ADS reticle friction for gamepad aiming only.
- Trigger fire/ADS at `button.value > 0.25` to support both analog and binary Bluetooth triggers.
- Feature-detect `vibrationActuator?.playEffect('dual-rumble', ...)` before invoking haptics.
- On desktop, request `canvas.requestPointerLock({ unadjustedMovement: true })` and pause cleanly on `pointerlockchange`. Skip Pointer Lock on mobile Chrome.
- Unlock Web Audio `AudioContext.resume()` via the single minimalist start screen tap/click.
