---
trigger: glob
glob: "src/input/**"
description: "Unified W3C Standard Gamepad + Desktop Pointer Lock input rules with zero touch buttons."
---

# Unified Gamepad & KB+M Input Rules

- NEVER create on-screen touch buttons or virtual joysticks.
- Poll `navigator.getGamepads()` fresh every animation frame (Chromium returns static per-frame snapshots; never cache references).
- Track `prevButtons[17]` for single-frame edge detection (`isPressed && !wasPressed`).
- Apply scaled radial deadzone (`inner = 0.14`, `outer = 0.95`) and exponential aim curve (`exponent = 2.2`) with ~35% ADS reticle friction for gamepad aiming only.
- Trigger fire/ADS at `button.value > 0.25` to support both analog and binary Bluetooth triggers.
- Feature-detect `vibrationActuator?.playEffect('dual-rumble', ...)` before invoking haptics.
- On desktop, request `canvas.requestPointerLock({ unadjustedMovement: true })` and pause cleanly on `pointerlockchange`. Skip Pointer Lock on mobile Chrome.
- Unlock Web Audio `AudioContext.resume()` via the single minimalist start screen tap/click.
