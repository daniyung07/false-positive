import { TouchControls } from './TouchControls';

export type InputDeviceKind = 'kbm' | 'touch' | 'xbox' | 'playstation' | 'switch' | 'gamepad';

export interface UnifiedInputState {
  moveX: number;
  moveY: number;
  aimDeltaX: number;
  aimDeltaY: number;
  aimStickX: number;
  aimStickY: number;
  mouseNdcX: number;
  mouseNdcY: number;
  firing: boolean;
  /** Alias of firing for combat/aim controllers (true when right primary OR left hip-fire is held). */
  firePressed: boolean;
  /** True when Mobile Left Hip-Fire button is held (fires instant hip-fire without 1-Tap ADS!). */
  hipFirePressed: boolean;
  fireJustPressed: boolean;
  ads: boolean;
  sprint: boolean;
  crouch: boolean;
  /** Single-frame edge trigger when pressing Crouch while sprinting (triggers slide WITHOUT locking crouch!). */
  slideJustPressed: boolean;
  reloadJustPressed: boolean;
  interactJustPressed: boolean;
  jumpJustPressed: boolean;
  swapJustPressed: boolean;
  selectSlot0JustPressed: boolean;
  selectSlot1JustPressed: boolean;
  flareJustPressed: boolean;
  meleeJustPressed: boolean;
  cameraCycleJustPressed: boolean;
  flashlightJustPressed: boolean;
  perkJustPressed: boolean;
  healJustPressed: boolean;
  pauseJustPressed: boolean;
  mapJustPressed: boolean;
  // Menu navigation via Gamepad D-Pad/A/B/LB/RB/Start
  menuLeft: boolean;
  menuRight: boolean;
  menuUp: boolean;
  menuDown: boolean;
  menuConfirm: boolean;
  menuBack: boolean;
  menuPrevTab: boolean;
  menuNextTab: boolean;
  menuStart: boolean;
}

/**
 * Unified W3C Standard Gamepad + Mobile Multi-Touch + Desktop Keyboard & Mouse (Pointer Lock) Input Layer.
 * - Separate Hip-Fire Sensitivity (0.4x–2.2x) and ADS Sensitivity (0.25x–1.5x, default 0.55x).
 * - Exposes `firePressed` and `hipFirePressed` (instant hip-fire on left shoot button) for 1-Tap ADS Fire.
 * - Non-locking Tactical Slide (`slideJustPressed`) when pressing Crouch while sprinting on Touch, KB+M & Gamepad;
 *   Jump never cancels sprint or auto-sprint lock.
 * - Auto-hiding CODM/PUBG/Free Fire multi-touch controls with dynamic floating stick & auto-sprint lock.
 * - Fresh per-frame navigator.getGamepads() polling (Chromium static snapshot fix).
 * - Scaled radial deadzone (inner 0.14, outer 0.95) + exponential aim curve (exp 2.2).
 * - Desktop Pointer Lock ({ unadjustedMovement: true }), skipped on mobile Chrome.
 */
export class UnifiedInput {
  public activeDevice: InputDeviceKind = 'kbm';
  public gamepadConnected = false;
  public gamepadLabel = '';
  public pointerLocked = false;
  public isMobileBrowser: boolean;
  public readonly touch: TouchControls;

  // User-tunable settings exposed in Pause Menu
  public innerDeadzone = 0.14;
  public outerDeadzone = 0.95;
  public aimCurveExponent = 2.2;
  public sensitivityMultiplier = 1.0;
  public adsSensitivityMultiplier = 0.55;
  public mouseSensitivity = 0.0022;
  public touchLookSensitivity = 0.0056;
  public gamepadSensitivity = 2.65;
  public adsFrictionActive = false;
  public externalAdsActive = false;

  private readonly baseMouseSensitivity = 0.0022;
  private readonly baseTouchLookSensitivity = 0.0056;
  private readonly baseGamepadSensitivity = 2.65;
  private readonly _stickOut: [number, number] = [0, 0];

  private canvas: HTMLCanvasElement;
  private keys = new Set<string>();
  private keyJustPressed = new Set<string>();
  private mouseButtons = new Set<number>();
  private mouseJustPressed = new Set<number>();
  private mouseDeltaX = 0;
  private mouseDeltaY = 0;
  private mouseNdcX = 0;
  private mouseNdcY = 0;
  private wheelSwap = false;
  private pendingInteract = false;

  private activePadIndex = -1;
  private prevButtons = new Array<boolean>(18).fill(false);
  private prevStickNav = { left: false, right: false, up: false, down: false };
  private crouchToggled = false;
  private padSprintLatched = false;
  private onPointerUnlockCallback: (() => void) | null = null;

  public readonly state: UnifiedInputState = {
    moveX: 0,
    moveY: 0,
    aimDeltaX: 0,
    aimDeltaY: 0,
    aimStickX: 0,
    aimStickY: 0,
    mouseNdcX: 0,
    mouseNdcY: 0,
    firing: false,
    firePressed: false,
    hipFirePressed: false,
    fireJustPressed: false,
    ads: false,
    sprint: false,
    crouch: false,
    slideJustPressed: false,
    reloadJustPressed: false,
    interactJustPressed: false,
    jumpJustPressed: false,
    swapJustPressed: false,
    selectSlot0JustPressed: false,
    selectSlot1JustPressed: false,
    flareJustPressed: false,
    meleeJustPressed: false,
    cameraCycleJustPressed: false,
    flashlightJustPressed: false,
    perkJustPressed: false,
    healJustPressed: false,
    pauseJustPressed: false,
    mapJustPressed: false,
    menuLeft: false,
    menuRight: false,
    menuUp: false,
    menuDown: false,
    menuConfirm: false,
    menuBack: false,
    menuPrevTab: false,
    menuNextTab: false,
    menuStart: false
  };

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.isMobileBrowser = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
    this.touch = new TouchControls();
    this.touch.setHipSensitivity(this.sensitivityMultiplier);
    this.touch.setAdsSensitivity(this.adsSensitivityMultiplier);
    if (this.isMobileBrowser && this.touch.isTouchCapable) {
      this.activeDevice = 'touch';
    }
    this.bindEvents();
  }

  /** Sets Hip-Fire / Look sensitivity multiplier (0.4x – 2.2x). */
  public setSensitivity(mult: number): void {
    const clamped = Math.max(0.4, Math.min(2.2, mult));
    this.sensitivityMultiplier = clamped;
    this.mouseSensitivity = this.baseMouseSensitivity * clamped;
    this.touchLookSensitivity = this.baseTouchLookSensitivity * clamped;
    this.gamepadSensitivity = this.baseGamepadSensitivity * clamped;
    this.touch.setHipSensitivity(clamped);
  }

  /** Sets ADS / Scoped sensitivity multiplier (0.25x – 1.5x, default 0.55x). */
  public setAdsSensitivity(mult: number): void {
    const clamped = Math.max(0.25, Math.min(1.5, mult));
    this.adsSensitivityMultiplier = clamped;
    this.touch.setAdsSensitivity(clamped);
  }

  /** Allows PlayerController to report 1-Tap ADS Fire active state so ADS sensitivity applies seamlessly. */
  public setExternalAdsState(active: boolean): void {
    this.externalAdsActive = active;
  }

  /** Triggers a single-frame interactJustPressed edge (used by mobile contextual Interact pill). */
  public triggerInteract(): void {
    this.pendingInteract = true;
  }

  /** Clears crouch toggle cleanly (e.g. after slide or forced stand-up). */
  public clearCrouch(): void {
    this.crouchToggled = false;
    this.state.crouch = false;
  }

  /** Suspends live touch combat controls while CustomHudEditor is open. */
  public setHudEditing(editing: boolean): void {
    this.touch.setEditingMode(editing);
    if (editing) {
      this.resetTransientStates();
    }
  }

  public resetTransientStates(): void {
    this.crouchToggled = false;
    this.padSprintLatched = false;
    this.wheelSwap = false;
    this.pendingInteract = false;
    this.mouseDeltaX = 0;
    this.mouseDeltaY = 0;
    this.externalAdsActive = false;
    this.keyJustPressed.clear();
    this.mouseJustPressed.clear();
    this.touch.resetAllTouches();
    this.state.crouch = false;
    this.state.slideJustPressed = false;
    this.state.ads = false;
    this.state.firing = false;
    this.state.firePressed = false;
    this.state.hipFirePressed = false;
    this.state.sprint = false;
  }

  public setOnPointerUnlock(cb: () => void): void {
    this.onPointerUnlockCallback = cb;
  }

  public requestPointerLockSafe(): void {
    // Blueprint rule: skip Pointer Lock on mobile Chrome (plays on Touch or Bluetooth/USB Gamepad)
    if (this.isMobileBrowser) return;
    if (document.pointerLockElement === this.canvas) return;
    try {
      const maybePromise = this.canvas.requestPointerLock({
        unadjustedMovement: true
      } as PointerLockOptions) as unknown as Promise<void> | undefined;
      if (maybePromise && typeof maybePromise.catch === 'function') {
        maybePromise.catch(() => {
          try {
            Promise.resolve(this.canvas.requestPointerLock()).catch(() => {});
          } catch {
            // Ignored when browser blocks lock without gesture
          }
        });
      }
    } catch {
      try {
        Promise.resolve(this.canvas.requestPointerLock()).catch(() => {});
      } catch {
        // Ignored
      }
    }
  }

  public exitPointerLock(): void {
    if (document.pointerLockElement) {
      document.exitPointerLock();
    }
  }

  private bindEvents(): void {
    window.addEventListener('keydown', (e) => {
      if (['Space', 'Tab', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.code)) {
        e.preventDefault();
      }
      if (!this.keys.has(e.code)) {
        this.keyJustPressed.add(e.code);
      }
      this.keys.add(e.code);
      this.activeDevice = 'kbm';
    });

    window.addEventListener('keyup', (e) => {
      this.keys.delete(e.code);
    });

    window.addEventListener('blur', () => {
      this.keys.clear();
      this.mouseButtons.clear();
    });

    window.addEventListener('mousemove', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        this.mouseNdcX = ((e.clientX - rect.left) / rect.width) * 2 - 1;
        this.mouseNdcY = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      }
      if (document.pointerLockElement === this.canvas) {
        this.mouseDeltaX += e.movementX;
        this.mouseDeltaY += e.movementY;
        this.activeDevice = 'kbm';
      }
    });

    window.addEventListener('mousedown', (e) => {
      if (e.target === this.canvas) {
        if (!this.mouseButtons.has(e.button)) {
          this.mouseJustPressed.add(e.button);
        }
        this.mouseButtons.add(e.button);
        this.activeDevice = 'kbm';
      }
    });

    window.addEventListener('mouseup', (e) => {
      this.mouseButtons.delete(e.button);
    });

    window.addEventListener('contextmenu', (e) => {
      if (e.target === this.canvas) e.preventDefault();
    });

    window.addEventListener(
      'wheel',
      () => {
        if (document.pointerLockElement === this.canvas) {
          this.wheelSwap = true;
        }
      },
      { passive: true }
    );

    document.addEventListener('pointerlockchange', () => {
      const wasLocked = this.pointerLocked;
      this.pointerLocked = document.pointerLockElement === this.canvas;
      if (wasLocked && !this.pointerLocked && this.onPointerUnlockCallback) {
        this.onPointerUnlockCallback();
      }
    });

    window.addEventListener('gamepadconnected', (e) => {
      this.activePadIndex = e.gamepad.index;
      this.gamepadConnected = true;
      this.gamepadLabel = e.gamepad.id;
      this.activeDevice = this.detectGamepadVendor(e.gamepad.id);
    });

    window.addEventListener('gamepaddisconnected', (e) => {
      if (e.gamepad.index === this.activePadIndex) {
        this.activePadIndex = -1;
        this.gamepadConnected = false;
        this.gamepadLabel = '';
        this.activeDevice = this.touch.isTouchCapable || this.isMobileBrowser ? 'touch' : 'kbm';
      }
    });
  }

  private detectGamepadVendor(id: string): InputDeviceKind {
    const low = id.toLowerCase();
    if (low.includes('054c') || low.includes('sony') || low.includes('dualsense') || low.includes('dualshock')) {
      return 'playstation';
    }
    if (low.includes('045e') || low.includes('xbox') || low.includes('xinput') || low.includes('microsoft')) {
      return 'xbox';
    }
    if (low.includes('057e') || low.includes('nintendo') || low.includes('switch') || low.includes('pro controller')) {
      return 'switch';
    }
    return 'gamepad';
  }

  /**
   * Blueprint scaled radial deadzone + exponential response curve (zero per-frame allocations).
   */
  private applyRadialStickCurve(rawX: number, rawY: number, exponent: number): [number, number] {
    const out = this._stickOut;
    const mag = Math.hypot(rawX, rawY);
    if (mag <= this.innerDeadzone) {
      out[0] = 0;
      out[1] = 0;
      return out;
    }
    const clamped = Math.min(mag, this.outerDeadzone);
    const norm = (clamped - this.innerDeadzone) / Math.max(0.05, this.outerDeadzone - this.innerDeadzone);
    const curved = Math.pow(norm, exponent);
    out[0] = (rawX / mag) * curved;
    out[1] = (rawY / mag) * curved;
    return out;
  }

  public triggerRumble(durationMs = 80, weak = 0.25, strong = 0.45): void {
    if (this.activePadIndex < 0) return;
    const pads = navigator.getGamepads?.();
    const pad = pads?.[this.activePadIndex];
    const actuator = (pad as unknown as {
      vibrationActuator?: { playEffect?: (type: string, params: Record<string, number>) => Promise<unknown> };
    })?.vibrationActuator;
    if (actuator?.playEffect) {
      actuator
        .playEffect('dual-rumble', {
          startDelay: 0,
          duration: durationMs,
          weakMagnitude: weak,
          strongMagnitude: strong
        })
        .catch(() => {});
    }
  }

  public poll(dt: number): UnifiedInputState {
    const s = this.state;

    // Keyboard movement
    let kbX = 0;
    let kbY = 0;
    if (this.keys.has('KeyA') || this.keys.has('ArrowLeft')) kbX -= 1;
    if (this.keys.has('KeyD') || this.keys.has('ArrowRight')) kbX += 1;
    if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) kbY -= 1;
    if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) kbY += 1;
    const kbLen = Math.hypot(kbX, kbY);
    if (kbLen > 1) {
      kbX /= kbLen;
      kbY /= kbLen;
    }

    const kbCrouchEdge = this.keyJustPressed.has('KeyC') || this.keyJustPressed.has('ControlLeft');

    let padMoveX = 0;
    let padMoveY = 0;
    let padAimX = 0;
    let padAimY = 0;
    let padFire = false;
    let padFireEdge = false;
    let padAds = false;
    let padSprint = false;
    let padSprintEdge = false;
    let padReloadEdge = false;
    let padJumpEdge = false;
    let padCrouchEdge = false;
    let padSwapEdge = false;
    let padFlareEdge = false;
    let padMeleeEdge = false;
    let padCamEdge = false;
    let padLightEdge = false;
    let padPerkEdge = false;
    let padHealEdge = false;
    let padPauseEdge = false;
    let padMapEdge = false;
    let menuL = false;
    let menuR = false;
    let menuU = false;
    let menuD = false;
    let menuConfirm = false;
    let menuBack = false;
    let menuPrevTab = false;
    let menuNextTab = false;
    let menuStart = false;

    // Fresh per-frame Chrome Gamepad snapshot poll (never cached!)
    const pads = navigator.getGamepads ? navigator.getGamepads() : [];
    let pad: Gamepad | null = null;
    if (this.activePadIndex >= 0 && pads[this.activePadIndex]) {
      pad = pads[this.activePadIndex];
    } else {
      for (let i = 0; i < pads.length; i++) {
        if (pads[i]?.connected) {
          pad = pads[i];
          this.activePadIndex = i;
          this.gamepadConnected = true;
          this.gamepadLabel = pad!.id;
          break;
        }
      }
    }

    if (pad) {
      this.applyRadialStickCurve(pad.axes[0] ?? 0, pad.axes[1] ?? 0, 1.35);
      const lx = this._stickOut[0];
      const ly = this._stickOut[1];
      this.applyRadialStickCurve(pad.axes[2] ?? 0, pad.axes[3] ?? 0, this.aimCurveExponent);
      const rx = this._stickOut[0];
      const ry = this._stickOut[1];
      padMoveX = lx;
      padMoveY = ly;
      padAimX = rx;
      padAimY = ry;

      const btns = pad.buttons;
      let anyButtonActive = false;
      for (let i = 0; i < btns.length; i++) {
        const b = btns[i];
        if (b && (b.pressed || b.value > 0.25)) {
          anyButtonActive = true;
          break;
        }
      }
      if (Math.abs(lx) > 0.1 || Math.abs(ly) > 0.1 || Math.abs(rx) > 0.1 || Math.abs(ry) > 0.1 || anyButtonActive) {
        this.activeDevice = this.detectGamepadVendor(pad.id);
      }

      const pressed = (idx: number, threshold = 0.25): boolean => {
        const b = btns[idx];
        return Boolean(b && (b.pressed || b.value > threshold));
      };
      const edge = (idx: number, threshold = 0.25): boolean => {
        const now = pressed(idx, threshold);
        const was = this.prevButtons[idx] ?? false;
        this.prevButtons[idx] = now;
        return now && !was;
      };

      // W3C Standard Gamepad Mapping
      padJumpEdge = edge(0); // A / Cross
      padCrouchEdge = edge(1); // B / Circle
      padReloadEdge = edge(2); // X / Square
      padSwapEdge = edge(3); // Y / Triangle
      padFlareEdge = edge(4); // LB / L1
      padMeleeEdge = edge(5); // RB / R1
      padAds = pressed(6, 0.25); // LT / L2
      this.prevButtons[6] = padAds;
      padFireEdge = edge(7, 0.25); // RT / R2
      padFire = pressed(7, 0.25);
      padMapEdge = edge(8); // View / Share
      padPauseEdge = edge(9); // Menu / Options
      padSprintEdge = edge(10); // L3 click
      padSprint = pressed(10); // L3 hold
      padCamEdge = edge(11); // R3
      padLightEdge = edge(12); // D-Pad Up
      padHealEdge = edge(13); // D-Pad Down
      const padDpadLeftEdge = edge(14); // D-Pad Left
      const padDpadRightEdge = edge(15); // D-Pad Right
      padPerkEdge = padDpadLeftEdge || padDpadRightEdge;

      // Latch L3 sprint while left stick stays pushed forward (never broken by Jump!)
      const padMoveMag = Math.hypot(lx, ly);
      if (padSprintEdge && padMoveMag > 0.25) {
        this.padSprintLatched = true;
      } else if (padMoveMag < 0.18 || padAds) {
        this.padSprintLatched = false;
      }

      // Menu navigation (D-Pad + Left Stick threshold edges + LB/RB + A/Start)
      const stickL = lx < -0.55;
      const stickR = lx > 0.55;
      const stickU = ly < -0.55;
      const stickD = ly > 0.55;
      menuL = padDpadLeftEdge || (stickL && !this.prevStickNav.left);
      menuR = padDpadRightEdge || (stickR && !this.prevStickNav.right);
      menuU = padLightEdge || (stickU && !this.prevStickNav.up);
      menuD = padHealEdge || (stickD && !this.prevStickNav.down);
      this.prevStickNav.left = stickL;
      this.prevStickNav.right = stickR;
      this.prevStickNav.up = stickU;
      this.prevStickNav.down = stickD;
      menuConfirm = padJumpEdge;
      menuBack = padCrouchEdge;
      menuPrevTab = padFlareEdge;
      menuNextTab = padMeleeEdge;
      menuStart = padPauseEdge || padJumpEdge;
    } else {
      this.padSprintLatched = false;
    }

    const t = this.touch.poll();
    if (t.active) {
      this.activeDevice = 'touch';
    }

    // Combine KB+M, Gamepad & Mobile Multi-Touch seamlessly
    let mx = Math.abs(padMoveX) > Math.abs(kbX) ? padMoveX : kbX;
    let my = Math.abs(padMoveY) > Math.abs(kbY) ? padMoveY : kbY;
    if (Math.abs(t.moveX) > Math.abs(mx)) mx = t.moveX;
    if (Math.abs(t.moveY) > Math.abs(my)) my = t.moveY;
    s.moveX = mx;
    s.moveY = my;

    // Resolve sprint, jump, and non-locking slide BEFORE scaling look deltas!
    const kbSprinting = this.keys.has('ShiftLeft') || this.keys.has('ShiftRight');
    const padSprintActive = padSprint || this.padSprintLatched;
    const rawSprint = kbSprinting || padSprintActive || t.sprint;
    const isMoving = Math.hypot(mx, my) > 0.25;
    const jumpEdge = this.keyJustPressed.has('Space') || padJumpEdge || t.jumpJustPressed;

    let slideTriggered = t.slideJustPressed;

    // Keyboard C / Ctrl while moving & sprinting -> slideJustPressed WITHOUT locking crouchToggled!
    if (kbCrouchEdge) {
      const kbMoving = Math.hypot(kbX, kbY) > 0.25;
      if (kbMoving && kbSprinting) {
        slideTriggered = true;
      } else {
        this.crouchToggled = !this.crouchToggled;
      }
    }

    // Gamepad B / Circle while moving & sprinting -> slideJustPressed WITHOUT locking crouchToggled!
    if (padCrouchEdge) {
      const padMoving = Math.hypot(padMoveX, padMoveY) > 0.25;
      if (padMoving && padSprintActive) {
        slideTriggered = true;
      } else {
        this.crouchToggled = !this.crouchToggled;
      }
    }

    // Touch crouch tap (only emitted by TouchControls when NOT sprinting)
    if (t.crouchJustPressed && !slideTriggered) {
      this.crouchToggled = !this.crouchToggled;
    }

    // Explicitly force crouchToggled off whenever a slide triggers (KB/Gamepad/Touch) so crouch never latches!
    if (slideTriggered) {
      this.crouchToggled = false;
    }

    // Jumping stands up from crouch cleanly while NEVER interrupting sprint!
    if (jumpEdge && this.crouchToggled) {
      this.crouchToggled = false;
    }

    // Starting a sprint smoothly exits crouch without breaking slide taps
    if (rawSprint && isMoving && this.crouchToggled && !kbCrouchEdge && !padCrouchEdge && !t.crouchJustPressed) {
      this.crouchToggled = false;
    }

    // Resolve firing, hip-fire, sprint, slide, reload, and ADS BEFORE scaling look deltas by ADS sensitivity!
    const isFiring = this.mouseButtons.has(0) || padFire || t.firing;
    s.firing = isFiring;
    s.firePressed = isFiring;
    s.hipFirePressed = t.hipFirePressed && !t.primaryFirePressed;
    s.fireJustPressed = this.mouseJustPressed.has(0) || padFireEdge || t.fireJustPressed;
    s.sprint = rawSprint;
    s.crouch = this.crouchToggled;
    s.slideJustPressed = slideTriggered;

    s.reloadJustPressed = this.keyJustPressed.has('KeyR') || padReloadEdge || t.reloadJustPressed;
    let touchAds = t.ads;
    if (touchAds && (s.sprint || s.reloadJustPressed || slideTriggered)) {
      this.touch.cancelAds();
      touchAds = false;
    }
    s.ads = this.mouseButtons.has(2) || padAds || touchAds;

    // Separate Hip-Fire vs ADS Sensitivity scaling (smooth precision when scoped!)
    const adsScale = s.ads || this.externalAdsActive ? this.adsSensitivityMultiplier : 1.0;
    // Gamepad sticky friction (~35% damping) applies ONLY to gamepad aiming (never mouse)
    const padFriction = this.adsFrictionActive && (padAds || Math.abs(padAimX) > 0.01) ? 0.65 : 1.0;

    s.aimDeltaX =
      this.mouseDeltaX * this.mouseSensitivity * adsScale +
      t.aimDeltaX * this.touchLookSensitivity * adsScale +
      padAimX * this.gamepadSensitivity * adsScale * padFriction * dt;
    s.aimDeltaY =
      this.mouseDeltaY * this.mouseSensitivity * adsScale +
      t.aimDeltaY * this.touchLookSensitivity * adsScale +
      padAimY * this.gamepadSensitivity * adsScale * padFriction * dt;
    s.aimStickX = Math.abs(padAimX) > Math.abs(t.aimStickX) ? padAimX : t.aimStickX;
    s.aimStickY = Math.abs(padAimY) > Math.abs(t.aimStickY) ? padAimY : t.aimStickY;
    s.mouseNdcX = this.mouseNdcX;
    s.mouseNdcY = this.mouseNdcY;

    s.interactJustPressed =
      this.keyJustPressed.has('KeyE') || padReloadEdge || t.reloadJustPressed || this.pendingInteract;
    s.jumpJustPressed = jumpEdge;
    s.selectSlot0JustPressed = this.keyJustPressed.has('Digit1');
    s.selectSlot1JustPressed = this.keyJustPressed.has('Digit2');
    s.swapJustPressed = this.wheelSwap || padSwapEdge || t.swapJustPressed;
    s.flareJustPressed = this.keyJustPressed.has('KeyG') || padFlareEdge || t.flareJustPressed;
    s.meleeJustPressed = this.keyJustPressed.has('KeyF') || padMeleeEdge || t.meleeJustPressed;
    s.cameraCycleJustPressed = this.keyJustPressed.has('KeyV') || padCamEdge || t.cameraCycleJustPressed;
    s.flashlightJustPressed = this.keyJustPressed.has('KeyT') || padLightEdge || t.flashlightJustPressed;
    s.perkJustPressed = this.keyJustPressed.has('KeyQ') || padPerkEdge || t.perkJustPressed;
    s.healJustPressed = this.keyJustPressed.has('KeyH') || padHealEdge || t.healJustPressed;
    s.pauseJustPressed =
      this.keyJustPressed.has('KeyP') || this.keyJustPressed.has('Escape') || padPauseEdge || t.pauseJustPressed;
    s.mapJustPressed = this.keyJustPressed.has('Tab') || padMapEdge;

    s.menuLeft = menuL || this.keyJustPressed.has('ArrowLeft');
    s.menuRight = menuR || this.keyJustPressed.has('ArrowRight');
    s.menuUp = menuU || this.keyJustPressed.has('ArrowUp');
    s.menuDown = menuD || this.keyJustPressed.has('ArrowDown');
    s.menuConfirm = menuConfirm || this.keyJustPressed.has('Enter');
    s.menuBack = menuBack || this.keyJustPressed.has('Escape');
    s.menuPrevTab = menuPrevTab || this.keyJustPressed.has('KeyQ');
    s.menuNextTab = menuNextTab || this.keyJustPressed.has('KeyE');
    s.menuStart = menuStart || this.keyJustPressed.has('Enter') || this.keyJustPressed.has('Space');

    // Clear per-frame deltas & edges
    this.mouseDeltaX = 0;
    this.mouseDeltaY = 0;
    this.wheelSwap = false;
    this.pendingInteract = false;
    this.keyJustPressed.clear();
    this.mouseJustPressed.clear();

    return s;
  }

  public getPromptLabels(): {
    fire: string;
    ads: string;
    reload: string;
    interact: string;
    flare: string;
    melee: string;
    cam: string;
    perk: string;
    heal: string;
    light: string;
    pause: string;
  } {
    if (this.activeDevice === 'touch') {
      return {
        fire: 'FIRE+DRAG',
        ads: 'SCOPE',
        reload: 'RLD',
        interact: 'TAP',
        flare: 'FLARE',
        melee: 'KNIFE',
        cam: 'CAM',
        perk: 'PERK',
        heal: 'MED',
        light: 'LIGHT',
        pause: '⚙'
      };
    }
    if (this.activeDevice === 'playstation') {
      return {
        fire: 'R2',
        ads: 'L2',
        reload: '□',
        interact: '□',
        flare: 'L1',
        melee: 'R1',
        cam: 'R3',
        perk: 'D-PAD ◀',
        heal: 'D-PAD ▼',
        light: 'D-PAD ▲',
        pause: 'OPTIONS'
      };
    }
    if (this.activeDevice === 'xbox' || this.activeDevice === 'gamepad' || this.activeDevice === 'switch') {
      return {
        fire: 'RT',
        ads: 'LT',
        reload: 'X',
        interact: 'X',
        flare: 'LB',
        melee: 'RB',
        cam: 'R3',
        perk: 'D-PAD ◀',
        heal: 'D-PAD ▼',
        light: 'D-PAD ▲',
        pause: 'MENU'
      };
    }
    return {
      fire: 'LMB',
      ads: 'RMB',
      reload: 'R',
      interact: 'E',
      flare: 'G',
      melee: 'F',
      cam: 'V',
      perk: 'Q',
      heal: 'H',
      light: 'T',
      pause: 'P / ESC'
    };
  }
}
