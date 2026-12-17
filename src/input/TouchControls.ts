export type TouchVisibilityMode = 'auto' | 'on' | 'off';

export interface TouchInputSnapshot {
  active: boolean;
  moveX: number;
  moveY: number;
  sprint: boolean;
  autoSprintLocked: boolean;
  crouchJustPressed: boolean;
  slideJustPressed: boolean;
  aimDeltaX: number;
  aimDeltaY: number;
  aimStickX: number;
  aimStickY: number;
  firing: boolean;
  firePressed: boolean;
  hipFirePressed: boolean;
  primaryFirePressed: boolean;
  fireJustPressed: boolean;
  ads: boolean;
  reloadJustPressed: boolean;
  jumpJustPressed: boolean;
  swapJustPressed: boolean;
  flareJustPressed: boolean;
  perkJustPressed: boolean;
  healJustPressed: boolean;
  cameraCycleJustPressed: boolean;
  pauseJustPressed: boolean;
  meleeJustPressed: boolean;
  heavyMeleeJustPressed: boolean;
  dodgeRollJustPressed: boolean;
  proneToggleJustPressed: boolean;
  flashlightJustPressed: boolean;
}

/**
 * Call of Duty: Mobile / PUBG Mobile / Garena Free Fire Ergonomic Multi-Touch Control Layer.
 * - Dynamic floating left movement stick (wide lower-left 0..42% × 0..65% pad) with
 *   yellow Auto-Sprint Lock when pushing thumb far upward (dragY < -72px).
 * - Generous uninterrupted right-half camera swipe canvas (right 58%) with gentle 1-frame
 *   exponential smoothing (0.65 weight) + snappy flick acceleration (zero per-frame allocations).
 * - Natural right-thumb arc: Primary Right Fire (Fire + Drag Aim + 1-Tap ADS), ADS/Scope,
 *   Jump/Vault (never interrupts sprint), Crouch/Slide (non-locking slide when sprinting!),
 *   Reload, Melee, plus Left Hip-Fire and individually movable utility buttons.
 * - Auto-hides on non-touch PCs and whenever a physical Gamepad connects; pauses cleanly
 *   when CustomHudEditor (`body.hud-editing`) is active.
 */
export class TouchControls {
  public visibilityMode: TouchVisibilityMode = 'auto';
  public readonly isTouchCapable: boolean;
  public isVisible = false;
  public isEditing = false;

  // Sensitivity metadata mirrored with UnifiedInput (UnifiedInput performs the final scalar multiply)
  public hipSensitivity = 1.0;
  public adsSensitivity = 0.55;

  private rootEl: HTMLElement | null;
  private leftZoneEl: HTMLElement | null;
  private rightZoneEl: HTMLElement | null;
  private stickZoneEl: HTMLElement | null;
  private moveBaseEl: HTMLElement | null;
  private moveKnobEl: HTMLElement | null;
  private sprintLockEl: HTMLElement | null;
  private aimBaseEl: HTMLElement | null;
  private aimKnobEl: HTMLElement | null;
  private fireBtnEl: HTMLElement | null;
  private fireLeftBtnEl: HTMLElement | null;
  private adsBtnEl: HTMLElement | null;
  private crouchBtnEl: HTMLElement | null;
  private crouchLabelEl: HTMLElement | null;
  private perkBtnEl: HTMLElement | null;
  private lightBtnEl: HTMLElement | null;
  private lightLabelEl: HTMLElement | null;
  private flareBadgeEl: HTMLElement | null;
  private healBadgeEl: HTMLElement | null;
  private camModeLabelEl: HTMLElement | null;

  private readonly stickMaxRadius = 52;
  private readonly aimMaxRadius = 56;
  private readonly deadzone = 0.08;
  private readonly autoSprintLockThresholdPx = 72;
  private readonly autoSprintHintThresholdPx = 32;
  // Crisp 0.86 weight removes double-smoothing drag with CameraController's 34/s angular damper
  private readonly aimSmoothWeight = 0.86;

  // Cached layout / DOM state to guarantee ZERO forced reflows or redundant mutations during 120Hz touchmove
  private cachedStickRest: { x: number; y: number; scale: number } | null = null;
  private lastMoveBaseX = Number.NaN;
  private lastMoveBaseY = Number.NaN;
  private lastMoveBaseActive = false;
  private lastMoveBaseSprinting = false;
  private lastAimBaseX = Number.NaN;
  private lastAimBaseY = Number.NaN;
  private lastAimBaseActive = false;
  private lastPerkReadyState: boolean | null = null;
  private lastAdsActiveState: boolean | null = null;
  private lastCrouchActiveState: boolean | null = null;
  private lastLightActiveState: boolean | null = null;

  // Multi-touch pointer identifiers (simultaneous Move + Aim + Right/Left Fire + Jump/Crouch)
  private moveTouchId: number | null = null;
  private moveOriginX = 0;
  private moveOriginY = 0;
  private moveSnapTimeout: number | null = null;

  private aimTouchId: number | null = null;
  private aimOriginX = 0;
  private aimOriginY = 0;
  private aimLastX = 0;
  private aimLastY = 0;

  private fireRightTouchId: number | null = null;
  private fireOriginX = 0;
  private fireOriginY = 0;
  private fireLastX = 0;
  private fireLastY = 0;

  private fireLeftTouchId: number | null = null;

  // Live analog, auto-sprint & smoothed aim state (zero per-frame heap allocations)
  private moveX = 0;
  private moveY = 0;
  private sprint = false;
  private autoSprintLocked = false;
  private sprintingNow = false;
  private aimDeltaX = 0;
  private aimDeltaY = 0;
  private smoothAimX = 0;
  private smoothAimY = 0;
  private accelOutX = 0;
  private accelOutY = 0;
  private aimStickX = 0;
  private aimStickY = 0;
  private adsToggled = false;
  private anyActivityThisFrame = false;

  // Single-frame edge triggers
  private fireJustPressed = false;
  private crouchJustPressed = false;
  private slideJustPressed = false;
  private reloadJustPressed = false;
  private jumpJustPressed = false;
  private swapJustPressed = false;
  private desktopSwapJustPressed = false;
  private flareJustPressed = false;
  private perkJustPressed = false;
  private healJustPressed = false;
  private meleeJustPressed = false;
  private heavyMeleeJustPressed = false;
  private dodgeRollJustPressed = false;
  private proneToggleJustPressed = false;
  private flashlightJustPressed = false;
  private cameraCycleJustPressed = false;
  private pauseJustPressed = false;

  private lastCrouchTapMs = -9999;
  private crouchTouchHoldActive = false;
  private crouchTouchHoldStartMs = 0;
  private crouchTouchProneFired = false;
  private meleeTouchHoldActive = false;
  private meleeTouchHoldStartMs = 0;
  private meleeTouchHeavyFired = false;

  private seenTouchEvent = false;
  private lastTouchButtonMs = 0;
  private lastTrayTouchMs = 0;
  private lastFlaresText = '';
  private lastMedkitsText = '';
  private lastCamLabel = '';
  private lastCrouchLabel = 'CROUCH';
  private lastSlideReady = false;
  private lastLightLabel = 'LIGHT';
  private lastNvgMode = false;
  private externalSprinting = false;
  private externalAdsActive = false;
  private adsBlend = 0;
  private activeCameraMode: 'tps' | 'fps' | 'elevated' | 'ortho' = 'elevated';

  public readonly snapshot: TouchInputSnapshot = {
    active: false,
    moveX: 0,
    moveY: 0,
    sprint: false,
    autoSprintLocked: false,
    crouchJustPressed: false,
    slideJustPressed: false,
    aimDeltaX: 0,
    aimDeltaY: 0,
    aimStickX: 0,
    aimStickY: 0,
    firing: false,
    firePressed: false,
    hipFirePressed: false,
    primaryFirePressed: false,
    fireJustPressed: false,
    ads: false,
    reloadJustPressed: false,
    jumpJustPressed: false,
    swapJustPressed: false,
    flareJustPressed: false,
    perkJustPressed: false,
    healJustPressed: false,
    cameraCycleJustPressed: false,
    pauseJustPressed: false,
    meleeJustPressed: false,
    heavyMeleeJustPressed: false,
    dodgeRollJustPressed: false,
    proneToggleJustPressed: false,
    flashlightJustPressed: false
  };

  constructor() {
    this.isTouchCapable =
      'ontouchstart' in window ||
      (navigator.maxTouchPoints ?? 0) > 0 ||
      Boolean(window.matchMedia?.('(pointer: coarse)').matches);

    this.rootEl = document.getElementById('touch-controls');
    this.leftZoneEl = document.getElementById('tc-zone-left');
    this.rightZoneEl = document.getElementById('tc-zone-right');
    this.stickZoneEl = document.getElementById('tc-stick-zone');
    this.moveBaseEl = document.getElementById('tc-move-base');
    this.moveKnobEl = document.getElementById('tc-move-knob');
    this.sprintLockEl = document.getElementById('tc-sprint-lock');
    this.aimBaseEl = document.getElementById('tc-aim-base');
    this.aimKnobEl = document.getElementById('tc-aim-knob');
    this.fireBtnEl = document.getElementById('tc-fire');
    this.fireLeftBtnEl = document.getElementById('tc-fire-left');
    this.adsBtnEl = document.getElementById('tc-ads');
    this.crouchBtnEl = document.getElementById('tc-crouch');
    this.crouchLabelEl = document.getElementById('tc-crouch-label');
    this.perkBtnEl = document.getElementById('tc-perk');
    this.lightBtnEl = document.getElementById('tc-light');
    this.lightLabelEl = document.getElementById('tc-light-label');
    this.flareBadgeEl = document.getElementById('tc-flare-cnt');
    this.healBadgeEl = document.getElementById('tc-heal-cnt');
    this.camModeLabelEl = document.getElementById('tc-cam-label');

    this.bindEvents();
  }

  public setHipSensitivity(mult: number): void {
    this.hipSensitivity = Math.max(0.4, Math.min(2.2, mult));
  }

  public setAdsSensitivity(mult: number): void {
    this.adsSensitivity = Math.max(0.25, Math.min(1.5, mult));
  }

  public setEditingMode(editing: boolean): void {
    this.isEditing = editing;
    this.cachedStickRest = null;
    if (editing) {
      this.resetAllTouches();
    }
  }

  private isGameplayTouchBlocked(): boolean {
    return !this.isVisible || this.isEditing || document.body.classList.contains('hud-editing');
  }

  public setCameraMode(mode: 'tps' | 'fps' | 'elevated' | 'ortho'): void {
    this.activeCameraMode = mode;
    const label = mode === 'fps' ? 'FPP' : mode === 'tps' ? 'TPP' : mode === 'ortho' ? 'ISO' : 'TOP';
    if (this.camModeLabelEl && label !== this.lastCamLabel) {
      this.lastCamLabel = label;
      this.camModeLabelEl.textContent = label;
    }
  }

  public setVisibilityMode(mode: TouchVisibilityMode): void {
    this.visibilityMode = mode;
  }

  private pointerLocked = false;

  public setPointerLocked(locked: boolean): void {
    this.pointerLocked = locked;
    if (locked && this.isVisible) {
      this.isVisible = false;
      this.cachedStickRest = null;
      this.rootEl?.classList.remove('visible');
      document.body.classList.remove('touch-active');
      this.resetAllTouches();
    }
  }

  public syncVisibility(
    isPlaying: boolean,
    gamepadConnected: boolean,
    isMobileBrowser = true,
    pointerLocked = this.pointerLocked
  ): void {
    this.pointerLocked = pointerLocked;
    const docLocked = typeof document !== 'undefined' && Boolean(document.pointerLockElement);
    let shouldShow = false;
    if (
      isPlaying &&
      isMobileBrowser &&
      !gamepadConnected &&
      !pointerLocked &&
      !docLocked &&
      !this.isEditing &&
      !document.body.classList.contains('hud-editing')
    ) {
      if (this.visibilityMode === 'on') {
        shouldShow = true;
      } else if (this.visibilityMode === 'auto') {
        shouldShow = this.isTouchCapable || this.seenTouchEvent;
      }
    }

    if (shouldShow !== this.isVisible) {
      this.isVisible = shouldShow;
      this.cachedStickRest = null;
      this.rootEl?.classList.toggle('visible', shouldShow);
      document.body.classList.toggle('touch-active', shouldShow);
      if (!shouldShow) {
        this.resetAllTouches();
      }
    }
  }

  public cancelAds(): void {
    if (this.adsToggled) {
      this.adsToggled = false;
      this.lastAdsActiveState = false;
      this.adsBtnEl?.classList.remove('active');
    }
  }

  public cancelAutoSprint(): void {
    if (!this.autoSprintLocked) return;
    this.autoSprintLocked = false;
    if (this.moveTouchId === null) {
      this.moveX = 0;
      this.moveY = 0;
      this.sprint = false;
      this.sprintingNow = false;
    }
    this.hideSprintLockVisual();
  }

  /** Dynamically switches `#tc-light` micro-label between `NVG` (Elena) and `LIGHT`. */
  public setLightLabel(isNvg: boolean): void {
    const label = isNvg ? 'NVG' : 'LIGHT';
    if (this.lightLabelEl && label !== this.lastLightLabel) {
      this.lastLightLabel = label;
      this.lightLabelEl.textContent = label;
    }
    if (isNvg !== this.lastNvgMode) {
      this.lastNvgMode = isNvg;
      this.lightBtnEl?.classList.toggle('nvg-mode', isNvg);
    }
  }

  /** Syncs live effective ADS state & smooth 0..1 ADS blend from PlayerController/CameraController. */
  public setAdsBlend(adsLerp: number, effectiveAds?: boolean): void {
    this.adsBlend = adsLerp < 0 ? 0 : adsLerp > 1 ? 1 : adsLerp;
    if (effectiveAds !== undefined) {
      this.externalAdsActive = effectiveAds;
    }
  }

  /** Dynamically switches `#tc-crouch` micro-label between `SLIDE` (amber glow while sprinting) and `CROUCH`. */
  public setSlideHint(isSprinting: boolean, crouching = false): void {
    this.externalSprinting = isSprinting;
    const slideVis =
      !this.adsToggled &&
      !this.externalAdsActive &&
      this.fireRightTouchId === null &&
      this.moveY <= 0.18 &&
      (this.sprintingNow || this.externalSprinting);
    this.applySlideHintVisual(slideVis, crouching);
  }

  private applySlideHintVisual(isSprinting: boolean, crouching: boolean): void {
    const slideReady = isSprinting && !crouching;
    const nextLabel = isSprinting ? 'SLIDE' : 'CROUCH';
    if (this.crouchLabelEl && nextLabel !== this.lastCrouchLabel) {
      this.lastCrouchLabel = nextLabel;
      this.crouchLabelEl.textContent = nextLabel;
    }
    if (slideReady !== this.lastSlideReady) {
      this.lastSlideReady = slideReady;
      this.crouchBtnEl?.classList.toggle('slide-ready', slideReady);
    }
  }

  public syncBadges(
    flares: number,
    medkits: number,
    perkReady: boolean,
    crouching: boolean,
    flashlightOn?: boolean,
    isSprinting?: boolean,
    isNvg?: boolean
  ): void {
    if (isNvg !== undefined) {
      this.setLightLabel(isNvg);
    }
    if (!this.isVisible) return;
    const fStr = String(flares);
    if (this.flareBadgeEl && fStr !== this.lastFlaresText) {
      this.lastFlaresText = fStr;
      this.flareBadgeEl.textContent = fStr;
    }
    const mStr = String(medkits);
    if (this.healBadgeEl && mStr !== this.lastMedkitsText) {
      this.lastMedkitsText = mStr;
      this.healBadgeEl.textContent = mStr;
    }
    if (perkReady !== this.lastPerkReadyState) {
      this.lastPerkReadyState = perkReady;
      this.perkBtnEl?.classList.toggle('ready', perkReady);
    }
    if (this.adsToggled !== this.lastAdsActiveState) {
      this.lastAdsActiveState = this.adsToggled;
      this.adsBtnEl?.classList.toggle('active', this.adsToggled);
    }
    if (crouching !== this.lastCrouchActiveState) {
      this.lastCrouchActiveState = crouching;
      this.crouchBtnEl?.classList.toggle('active', crouching);
    }
    const effectiveSprinting =
      !this.adsToggled &&
      !this.externalAdsActive &&
      this.fireRightTouchId === null &&
      this.moveY <= 0.18 &&
      (this.sprintingNow || this.externalSprinting || Boolean(isSprinting));
    this.applySlideHintVisual(effectiveSprinting, crouching);
    if (flashlightOn !== undefined && flashlightOn !== this.lastLightActiveState) {
      this.lastLightActiveState = flashlightOn;
      this.lightBtnEl?.classList.toggle('active', flashlightOn);
    }
  }

  public resetAllTouches(): void {
    this.moveTouchId = null;
    this.aimTouchId = null;
    this.fireRightTouchId = null;
    this.fireLeftTouchId = null;
    this.moveX = 0;
    this.moveY = 0;
    this.sprint = false;
    this.autoSprintLocked = false;
    this.sprintingNow = false;
    this.externalSprinting = false;
    this.externalAdsActive = false;
    this.adsBlend = 0;
    this.slideJustPressed = false;
    this.crouchJustPressed = false;
    this.heavyMeleeJustPressed = false;
    this.dodgeRollJustPressed = false;
    this.proneToggleJustPressed = false;
    this.crouchTouchHoldActive = false;
    this.crouchTouchProneFired = false;
    this.meleeTouchHoldActive = false;
    this.meleeTouchHeavyFired = false;
    this.aimDeltaX = 0;
    this.aimDeltaY = 0;
    this.smoothAimX = 0;
    this.smoothAimY = 0;
    this.aimStickX = 0;
    this.aimStickY = 0;
    this.adsToggled = false;
    this.fireBtnEl?.classList.remove('active');
    this.fireLeftBtnEl?.classList.remove('active');
    this.adsBtnEl?.classList.remove('active');
    this.crouchBtnEl?.classList.remove('active', 'slide-ready');
    this.applySlideHintVisual(false, false);
    this.resetMoveStickVisual(false);
    this.hideSprintLockVisual();
    this.resetAimStickVisual();
  }

  public poll(): TouchInputSnapshot {
    const s = this.snapshot;
    const nowMs = performance.now();
    if (
      this.crouchTouchHoldActive &&
      !this.crouchTouchProneFired &&
      nowMs - this.crouchTouchHoldStartMs >= 380
    ) {
      this.crouchTouchProneFired = true;
      this.proneToggleJustPressed = true;
    }
    if (
      this.meleeTouchHoldActive &&
      !this.meleeTouchHeavyFired &&
      nowMs - this.meleeTouchHoldStartMs >= 240
    ) {
      this.meleeTouchHeavyFired = true;
      this.heavyMeleeJustPressed = true;
    }

    const primaryFiring = this.fireRightTouchId !== null;
    const hipFiring = this.fireLeftTouchId !== null;
    const isFiring = primaryFiring || hipFiring;

    // Gentle 1-frame exponential smoothing (0.65 weight) eliminates raw touchscreen micro-jitter
    // while preserving 100% of fast 180° flick acceleration!
    const w = this.aimSmoothWeight;
    this.smoothAimX = this.aimDeltaX * w + this.smoothAimX * (1 - w);
    this.smoothAimY = this.aimDeltaY * w + this.smoothAimY * (1 - w);
    const aimingHeld = this.aimTouchId !== null || primaryFiring;
    if (!aimingHeld) {
      if (Math.abs(this.smoothAimX) < 0.04) this.smoothAimX = 0;
      if (Math.abs(this.smoothAimY) < 0.04) this.smoothAimY = 0;
    }

    // If auto-sprint lock is active hands-free after thumb release, maintain forward sprint
    if (this.autoSprintLocked && this.moveTouchId === null) {
      this.moveX = 0;
      this.moveY = -1;
      this.sprint = true;
    }

    const stickMag = Math.hypot(this.moveX, this.moveY);
    this.sprintingNow =
      !this.adsToggled &&
      !this.externalAdsActive &&
      !primaryFiring &&
      this.moveY <= 0.18 &&
      (this.autoSprintLocked || this.sprint || stickMag > 0.58);

    s.active =
      this.anyActivityThisFrame ||
      this.moveTouchId !== null ||
      this.autoSprintLocked ||
      this.aimTouchId !== null ||
      isFiring;
    s.moveX = this.moveX;
    s.moveY = this.moveY;
    s.sprint = this.sprint;
    s.autoSprintLocked = this.autoSprintLocked;
    s.crouchJustPressed = this.crouchJustPressed;
    s.slideJustPressed = this.slideJustPressed;
    s.aimDeltaX = this.smoothAimX;
    s.aimDeltaY = this.smoothAimY;
    s.aimStickX = this.aimStickX;
    s.aimStickY = this.aimStickY;
    s.firing = isFiring;
    s.firePressed = isFiring;
    s.hipFirePressed = hipFiring;
    s.primaryFirePressed = primaryFiring;
    s.fireJustPressed = this.fireJustPressed;
    s.ads = this.adsToggled;
    s.reloadJustPressed = this.reloadJustPressed;
    s.jumpJustPressed = this.jumpJustPressed;
    s.swapJustPressed = this.swapJustPressed || this.desktopSwapJustPressed;
    s.flareJustPressed = this.flareJustPressed;
    s.perkJustPressed = this.perkJustPressed;
    s.healJustPressed = this.healJustPressed;
    s.meleeJustPressed = this.meleeJustPressed;
    s.heavyMeleeJustPressed = this.heavyMeleeJustPressed;
    s.dodgeRollJustPressed = this.dodgeRollJustPressed;
    s.proneToggleJustPressed = this.proneToggleJustPressed;
    s.flashlightJustPressed = this.flashlightJustPressed;
    s.cameraCycleJustPressed = this.cameraCycleJustPressed;
    s.pauseJustPressed = this.pauseJustPressed;

    // Clear per-frame raw deltas & edge triggers
    this.aimDeltaX = 0;
    this.aimDeltaY = 0;
    this.anyActivityThisFrame = false;
    this.fireJustPressed = false;
    this.crouchJustPressed = false;
    this.slideJustPressed = false;
    this.reloadJustPressed = false;
    this.jumpJustPressed = false;
    this.swapJustPressed = false;
    this.desktopSwapJustPressed = false;
    this.flareJustPressed = false;
    this.perkJustPressed = false;
    this.healJustPressed = false;
    this.meleeJustPressed = false;
    this.heavyMeleeJustPressed = false;
    this.dodgeRollJustPressed = false;
    this.proneToggleJustPressed = false;
    this.flashlightJustPressed = false;
    this.cameraCycleJustPressed = false;
    this.pauseJustPressed = false;

    return s;
  }

  /**
   * COD Mobile / Free Fire speed acceleration (zero allocations):
   * micro-adjustments stay surgical while fast flick swipes turn 180° crisply,
   * tapering smoothly with live ADS blend so fire-drag never jumps mid-drag!
   */
  private accelerateDelta(ddx: number, ddy: number): void {
    const speed = Math.hypot(ddx, ddy);
    const maxBoost = 0.95 * (1 - 0.5 * this.adsBlend);
    const boost = 1 + Math.min(maxBoost, speed * 0.024);
    this.accelOutX = ddx * boost;
    this.accelOutY = ddy * boost * 0.85;
  }

  private getStickRestCenter(): { x: number; y: number; scale: number } {
    if (this.cachedStickRest) {
      return this.cachedStickRest;
    }
    if (this.stickZoneEl) {
      const rect = this.stickZoneEl.getBoundingClientRect();
      const rawScale = parseFloat(this.stickZoneEl.style.getPropertyValue('--hud-scale') || '1');
      const scale = Number.isFinite(rawScale) && rawScale > 0.2 ? rawScale : 1;
      if (rect.width > 0 && rect.height > 0) {
        this.cachedStickRest = {
          x: rect.left + rect.width * 0.5,
          y: rect.top + rect.height * 0.5,
          scale
        };
        return this.cachedStickRest;
      }
    }
    return {
      x: window.innerWidth * 0.105,
      y: window.innerHeight * 0.73,
      scale: 1
    };
  }

  private positionSprintLock(cx: number, cy: number, mode: 'hidden' | 'hint' | 'locked'): void {
    if (!this.sprintLockEl) return;
    if (mode === 'hidden') {
      this.sprintLockEl.classList.remove('hint', 'locked');
      return;
    }
    const clampedX = Math.max(44, Math.min(window.innerWidth - 44, cx));
    const clampedY = Math.max(24, Math.min(window.innerHeight - 24, cy));
    this.sprintLockEl.style.left = `${clampedX.toFixed(1)}px`;
    this.sprintLockEl.style.top = `${clampedY.toFixed(1)}px`;
    this.sprintLockEl.classList.toggle('hint', mode === 'hint');
    this.sprintLockEl.classList.toggle('locked', mode === 'locked');
  }

  private hideSprintLockVisual(): void {
    this.sprintLockEl?.classList.remove('hint', 'locked');
  }

  private bindEvents(): void {
    window.addEventListener(
      'touchstart',
      () => {
        this.seenTouchEvent = true;
      },
      { passive: true }
    );

    window.addEventListener(
      'resize',
      () => {
        this.cachedStickRest = null;
      },
      { passive: true }
    );

    window.addEventListener('blur', () => this.resetAllTouches());
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) this.resetAllTouches();
    });

    // Tapping the glowing yellow Auto-Sprint Lock badge cancels hands-free sprint immediately
    if (this.sprintLockEl) {
      const tapUnlock = (e: Event) => {
        if (this.isGameplayTouchBlocked()) return;
        e.preventDefault();
        e.stopPropagation();
        this.cancelAutoSprint();
      };
      this.sprintLockEl.addEventListener('touchstart', tapUnlock, { passive: false });
      this.sprintLockEl.addEventListener('click', tapUnlock);
    }

    // Left Zone — Wide Dynamic Floating Movement Stick (0..42% width, bottom 0..65%) + Yellow Auto-Sprint Lock
    if (this.leftZoneEl) {
      this.leftZoneEl.addEventListener(
        'touchstart',
        (e) => {
          if (this.isGameplayTouchBlocked()) return;
          e.preventDefault();
          if (this.moveTouchId !== null) return;
          const t = e.changedTouches[0];
          if (!t) return;
          if (this.moveSnapTimeout !== null) {
            window.clearTimeout(this.moveSnapTimeout);
            this.moveSnapTimeout = null;
          }
          this.moveTouchId = t.identifier;
          this.moveOriginX = t.clientX;
          this.moveOriginY = t.clientY;
          this.anyActivityThisFrame = true;
          const rest = this.getStickRestCenter();
          this.moveBaseEl?.style.setProperty('--stick-scale', String(rest.scale));
          this.moveBaseEl?.classList.remove('snapping');
          this.stickZoneEl?.classList.add('stick-hidden');
          this.positionStick(this.moveBaseEl, this.moveKnobEl, t.clientX, t.clientY, 0, 0, true, this.autoSprintLocked);
        },
        { passive: false }
      );

      this.leftZoneEl.addEventListener(
        'touchmove',
        (e) => {
          if (this.moveTouchId === null || this.isGameplayTouchBlocked()) return;
          e.preventDefault();
          for (let i = 0; i < e.changedTouches.length; i++) {
            const t = e.changedTouches[i];
            if (t.identifier !== this.moveTouchId) continue;
            const dx = t.clientX - this.moveOriginX;
            const dy = t.clientY - this.moveOriginY;
            const dist = Math.hypot(dx, dy);
            const clampedDist = Math.min(dist, this.stickMaxRadius);
            const nx = dist > 0.001 ? dx / dist : 0;
            const ny = dist > 0.001 ? dy / dist : 0;
            const norm = clampedDist / this.stickMaxRadius;

            // Yellow Auto-Sprint Lock engagement when pushing thumb far upward (dragY < -72px) — suppressed during 1-Tap ADS fire!
            if (
              this.fireRightTouchId === null &&
              !this.adsToggled &&
              dy < -this.autoSprintLockThresholdPx &&
              Math.abs(dx) < 62
            ) {
              this.autoSprintLocked = true;
            } else if (dy > -52 || this.fireRightTouchId !== null) {
              this.autoSprintLocked = false;
            }

            if (norm <= this.deadzone && !this.autoSprintLocked) {
              this.moveX = 0;
              this.moveY = 0;
              this.sprint = false;
              this.sprintingNow = false;
            } else {
              const scaled = Math.max(0, (norm - this.deadzone) / (1 - this.deadzone));
              this.moveX = nx * scaled;
              this.moveY = ny * scaled;
              this.sprint = this.autoSprintLocked || (norm > 0.68 && ny <= 0.15);
              this.sprintingNow =
                !this.adsToggled &&
                !this.externalAdsActive &&
                this.fireRightTouchId === null &&
                ny <= 0.18 &&
                (this.autoSprintLocked || this.sprint || norm > 0.58);
              if (this.sprint) {
                this.cancelAds();
              }
            }

            // Update yellow Auto-Sprint Lock indicator position & state
            if (this.autoSprintLocked) {
              this.positionSprintLock(this.moveOriginX, this.moveOriginY - 78, 'locked');
            } else if (
              this.fireRightTouchId === null &&
              !this.adsToggled &&
              dy < -this.autoSprintHintThresholdPx &&
              Math.abs(dx) < 66
            ) {
              this.positionSprintLock(this.moveOriginX, this.moveOriginY - 78, 'hint');
            } else {
              this.hideSprintLockVisual();
            }

            this.anyActivityThisFrame = true;
            this.positionStick(
              this.moveBaseEl,
              this.moveKnobEl,
              this.moveOriginX,
              this.moveOriginY,
              nx * clampedDist,
              ny * clampedDist,
              true,
              this.sprint
            );
          }
        },
        { passive: false }
      );

      const endMove = (e: TouchEvent) => {
        if (this.moveTouchId === null) return;
        for (let i = 0; i < e.changedTouches.length; i++) {
          if (e.changedTouches[i].identifier === this.moveTouchId) {
            this.moveTouchId = null;
            if (this.autoSprintLocked) {
              // Keep hands-free sprint locked until user pulls back or cancels!
              this.moveX = 0;
              this.moveY = -1;
              this.sprint = true;
              this.sprintingNow = true;
              this.resetMoveStickVisual(true);
              const rest = this.getStickRestCenter();
              this.positionSprintLock(rest.x, rest.y - 68 * rest.scale, 'locked');
            } else {
              this.moveX = 0;
              this.moveY = 0;
              this.sprint = false;
              this.sprintingNow = false;
              this.resetMoveStickVisual(true);
              this.hideSprintLockVisual();
            }
          }
        }
      };
      this.leftZoneEl.addEventListener('touchend', endMove, { passive: true });
      this.leftZoneEl.addEventListener('touchcancel', endMove, { passive: true });
    }

    // Right Zone — Huge Uninterrupted Right-58% Camera Swipe Aim Canvas
    if (this.rightZoneEl) {
      this.rightZoneEl.addEventListener(
        'touchstart',
        (e) => {
          if (this.isGameplayTouchBlocked()) return;
          e.preventDefault();
          if (this.aimTouchId !== null) return;
          const t = e.changedTouches[0];
          if (!t) return;
          this.aimTouchId = t.identifier;
          this.aimOriginX = t.clientX;
          this.aimOriginY = t.clientY;
          this.aimLastX = t.clientX;
          this.aimLastY = t.clientY;
          this.anyActivityThisFrame = true;
          if (this.activeCameraMode === 'elevated' || this.activeCameraMode === 'ortho') {
            this.positionStick(this.aimBaseEl, this.aimKnobEl, t.clientX, t.clientY, 0, 0, true);
          }
        },
        { passive: false }
      );

      this.rightZoneEl.addEventListener(
        'touchmove',
        (e) => {
          if (this.aimTouchId === null || this.isGameplayTouchBlocked()) return;
          e.preventDefault();
          for (let i = 0; i < e.changedTouches.length; i++) {
            const t = e.changedTouches[i];
            if (t.identifier !== this.aimTouchId) continue;
            const ddx = t.clientX - this.aimLastX;
            const ddy = t.clientY - this.aimLastY;
            this.aimLastX = t.clientX;
            this.aimLastY = t.clientY;

            this.accelerateDelta(ddx, ddy);
            this.aimDeltaX += this.accelOutX;
            this.aimDeltaY += this.accelOutY;
            this.anyActivityThisFrame = true;

            if (this.activeCameraMode === 'elevated' || this.activeCameraMode === 'ortho') {
              const dx = t.clientX - this.aimOriginX;
              const dy = t.clientY - this.aimOriginY;
              const dist = Math.hypot(dx, dy);
              const clamped = Math.min(dist, this.aimMaxRadius);
              const nx = dist > 0.001 ? dx / dist : 0;
              const ny = dist > 0.001 ? dy / dist : 0;
              const norm = clamped / this.aimMaxRadius;
              if (norm > 0.14) {
                this.aimStickX = nx * norm;
                this.aimStickY = ny * norm;
              }
              this.positionStick(
                this.aimBaseEl,
                this.aimKnobEl,
                this.aimOriginX,
                this.aimOriginY,
                nx * clamped,
                ny * clamped,
                true
              );
            }
          }
        },
        { passive: false }
      );

      const endAim = (e: TouchEvent) => {
        if (this.aimTouchId === null) return;
        for (let i = 0; i < e.changedTouches.length; i++) {
          if (e.changedTouches[i].identifier === this.aimTouchId) {
            this.aimTouchId = null;
            if (this.fireRightTouchId === null) {
              this.aimStickX = 0;
              this.aimStickY = 0;
            }
            this.resetAimStickVisual();
          }
        }
      };
      this.rightZoneEl.addEventListener('touchend', endAim, { passive: true });
      this.rightZoneEl.addEventListener('touchcancel', endAim, { passive: true });
    }

    // Primary Right Fire Button (76px — Fire + Simultaneous Drag Aim + 1-Tap ADS Fire)
    if (this.fireBtnEl) {
      this.fireBtnEl.addEventListener(
        'touchstart',
        (e) => {
          if (this.isGameplayTouchBlocked()) return;
          e.preventDefault();
          e.stopPropagation();
          if (this.fireRightTouchId !== null) return;
          const t = e.changedTouches[0];
          if (!t) return;
          // Engaging Right Primary 1-Tap ADS Fire cancels hands-free auto-sprint lock cleanly
          // so releasing fire doesn't unexpectedly yank the player forward!
          if (this.autoSprintLocked) {
            this.cancelAutoSprint();
          }
          this.sprintingNow = false;
          this.fireRightTouchId = t.identifier;
          this.fireOriginX = t.clientX;
          this.fireOriginY = t.clientY;
          this.fireLastX = t.clientX;
          this.fireLastY = t.clientY;
          this.fireJustPressed = true;
          this.anyActivityThisFrame = true;
          this.fireBtnEl?.classList.add('active');
        },
        { passive: false }
      );

      this.fireBtnEl.addEventListener(
        'touchmove',
        (e) => {
          if (this.fireRightTouchId === null || this.isGameplayTouchBlocked()) return;
          e.preventDefault();
          e.stopPropagation();
          for (let i = 0; i < e.changedTouches.length; i++) {
            const t = e.changedTouches[i];
            if (t.identifier !== this.fireRightTouchId) continue;
            const ddx = t.clientX - this.fireLastX;
            const ddy = t.clientY - this.fireLastY;
            this.fireLastX = t.clientX;
            this.fireLastY = t.clientY;
            this.accelerateDelta(ddx, ddy);
            this.aimDeltaX += this.accelOutX;
            this.aimDeltaY += this.accelOutY;
            this.anyActivityThisFrame = true;

            if (this.aimTouchId === null && (this.activeCameraMode === 'elevated' || this.activeCameraMode === 'ortho')) {
              const dx = t.clientX - this.fireOriginX;
              const dy = t.clientY - this.fireOriginY;
              const dist = Math.hypot(dx, dy);
              if (dist > 10) {
                const clamped = Math.min(dist, this.aimMaxRadius);
                this.aimStickX = (dx / dist) * (clamped / this.aimMaxRadius);
                this.aimStickY = (dy / dist) * (clamped / this.aimMaxRadius);
              }
            }
          }
        },
        { passive: false }
      );

      const endFireR = (e: TouchEvent) => {
        if (this.fireRightTouchId === null) return;
        for (let i = 0; i < e.changedTouches.length; i++) {
          if (e.changedTouches[i].identifier === this.fireRightTouchId) {
            this.fireRightTouchId = null;
            if (this.aimTouchId === null) {
              this.aimStickX = 0;
              this.aimStickY = 0;
            }
            this.fireBtnEl?.classList.remove('active');
          }
        }
      };
      this.fireBtnEl.addEventListener('touchend', endFireR, { passive: true });
      this.fireBtnEl.addEventListener('touchcancel', endFireR, { passive: true });
    }

    // Left Hip-Fire Button (54px — Instant Hip-Fire without engaging 1-Tap ADS!)
    if (this.fireLeftBtnEl) {
      this.fireLeftBtnEl.addEventListener(
        'touchstart',
        (e) => {
          if (this.isGameplayTouchBlocked()) return;
          e.preventDefault();
          e.stopPropagation();
          const t = e.changedTouches[0];
          if (!t) return;
          this.fireLeftTouchId = t.identifier;
          this.fireJustPressed = true;
          this.anyActivityThisFrame = true;
          this.fireLeftBtnEl?.classList.add('active');
        },
        { passive: false }
      );
      const endFireL = (e: TouchEvent) => {
        if (this.fireLeftTouchId === null) return;
        for (let i = 0; i < e.changedTouches.length; i++) {
          if (e.changedTouches[i].identifier === this.fireLeftTouchId) {
            this.fireLeftTouchId = null;
            this.fireLeftBtnEl?.classList.remove('active');
          }
        }
      };
      this.fireLeftBtnEl.addEventListener('touchend', endFireL, { passive: true });
      this.fireLeftBtnEl.addEventListener('touchcancel', endFireL, { passive: true });
    }

    // Natural Right-Thumb Arc & Utility Buttons
    this.bindTapButton('tc-ads', () => {
      this.adsToggled = !this.adsToggled;
      if (this.adsToggled) this.cancelAutoSprint();
      this.adsBtnEl?.classList.toggle('active', this.adsToggled);
    });
    this.bindTapButton(
      'tc-crouch',
      () => {
        const stickMag = Math.hypot(this.moveX, this.moveY);
        const forwardSprintPush = stickMag > 0.58 && this.moveY <= 0.18;
        const isSprinting =
          !this.adsToggled &&
          !this.externalAdsActive &&
          this.fireRightTouchId === null &&
          this.moveY <= 0.18 &&
          (this.sprintingNow || this.autoSprintLocked || this.sprint || forwardSprintPush);
        if (isSprinting) {
          // Non-locking Tactical Slide: emit slideJustPressed WITHOUT toggling crouchToggled or killing auto-sprint!
          this.slideJustPressed = true;
          this.crouchTouchHoldActive = false;
          this.lastCrouchTapMs = -9999;
        } else {
          const nowMs = performance.now();
          if (nowMs - this.lastCrouchTapMs < 300 && stickMag > 0.2) {
            this.dodgeRollJustPressed = true;
            this.lastCrouchTapMs = -9999;
            this.crouchTouchHoldActive = false;
          } else {
            this.lastCrouchTapMs = nowMs;
            this.crouchTouchHoldActive = true;
            this.crouchTouchHoldStartMs = nowMs;
            this.crouchTouchProneFired = false;
            this.crouchJustPressed = true;
          }
        }
      },
      () => {
        this.crouchTouchHoldActive = false;
      }
    );
    this.bindTapButton('tc-reload', () => {
      this.cancelAds();
      this.reloadJustPressed = true;
    });
    this.bindTapButton('tc-jump', () => {
      // Sprint-preserving jump: NEVER clear autoSprintLocked or interrupt sprint!
      this.jumpJustPressed = true;
    });
    this.bindTapButton(
      'tc-melee',
      () => {
        this.meleeJustPressed = true;
        this.meleeTouchHoldActive = true;
        this.meleeTouchHoldStartMs = performance.now();
        this.meleeTouchHeavyFired = false;
      },
      () => {
        this.meleeTouchHoldActive = false;
      }
    );
    this.bindTapButton('tc-flare', () => {
      this.flareJustPressed = true;
    });
    this.bindTapButton('tc-heal', () => {
      this.healJustPressed = true;
    });
    this.bindTapButton('tc-perk', () => {
      this.perkJustPressed = true;
    });
    this.bindTapButton('tc-light', () => {
      this.flashlightJustPressed = true;
    });

    // Top-right nav pills
    this.bindTouchOnlyButton('tc-cam', () => {
      this.cameraCycleJustPressed = true;
    });
    this.bindTapButton('tc-pause', () => {
      this.pauseJustPressed = true;
    });
    this.bindTouchOnlyButton('tc-fullscreen', () => {
      this.toggleFullscreen();
    });

    // Bottom-Center Weapon Tray (tap or desktop click swaps weapon; ignored while HUD editing)
    const weaponTray = document.getElementById('hud-weapon-tray');
    if (weaponTray) {
      const flashTray = () => {
        weaponTray.classList.add('pressed');
        window.setTimeout(() => weaponTray.classList.remove('pressed'), 120);
      };
      const swapTap = (e: Event) => {
        if (this.isGameplayTouchBlocked()) return;
        e.preventDefault();
        e.stopPropagation();
        this.lastTrayTouchMs = performance.now();
        this.anyActivityThisFrame = true;
        this.swapJustPressed = true;
        flashTray();
      };
      weaponTray.addEventListener('touchstart', swapTap, { passive: false });
      weaponTray.addEventListener('click', (e) => {
        if (this.isEditing || document.body.classList.contains('hud-editing')) return;
        if (performance.now() - this.lastTrayTouchMs < 450) return;
        e.stopPropagation();
        this.desktopSwapJustPressed = true;
        flashTray();
      });
    }
  }

  public requestMobileFullscreen(): void {
    if (!this.isTouchCapable) return;
    this.enterFullscreen(true);
  }

  private enterFullscreen(lockLandscape: boolean): void {
    try {
      const docEl = document.documentElement as HTMLElement & { webkitRequestFullscreen?: () => Promise<void> };
      if (!document.fullscreenElement) {
        const p = docEl.requestFullscreen ? docEl.requestFullscreen() : docEl.webkitRequestFullscreen?.();
        if (p && typeof p.catch === 'function') p.catch(() => {});
      }
      if (lockLandscape) {
        const orient = screen.orientation as ScreenOrientation & { lock?: (mode: string) => Promise<void> };
        orient?.lock?.('landscape')?.catch?.(() => {});
      }
    } catch {
      // Safely ignored if browser disallows fullscreen or orientation lock
    }
  }

  public toggleFullscreen(): void {
    try {
      if (document.fullscreenElement) {
        document.exitFullscreen().catch(() => {});
      } else {
        this.enterFullscreen(this.isTouchCapable);
      }
    } catch {
      // Ignored
    }
  }

  private bindTouchOnlyButton(id: string, onPress: () => void): void {
    const el = document.getElementById(id);
    if (!el) return;
    el.addEventListener(
      'touchstart',
      (e) => {
        if (this.isGameplayTouchBlocked()) return;
        e.preventDefault();
        e.stopPropagation();
        this.lastTouchButtonMs = performance.now();
        this.anyActivityThisFrame = true;
        el.classList.add('pressed');
        window.setTimeout(() => el.classList.remove('pressed'), 120);
        onPress();
      },
      { passive: false }
    );
  }

  private bindTapButton(id: string, onPress: () => void, onRelease?: () => void): void {
    const el = document.getElementById(id);
    if (!el) return;
    const trigger = (e: Event, fromTouch: boolean) => {
      if (this.isGameplayTouchBlocked()) return;
      e.preventDefault();
      e.stopPropagation();
      if (fromTouch) {
        this.lastTouchButtonMs = performance.now();
        this.anyActivityThisFrame = true;
      } else if (performance.now() - this.lastTouchButtonMs < 450) {
        return;
      } else if (this.visibilityMode === 'on') {
        this.anyActivityThisFrame = true;
      }
      el.classList.add('pressed');
      window.setTimeout(() => el.classList.remove('pressed'), 120);
      onPress();
    };
    el.addEventListener('touchstart', (e) => trigger(e, true), { passive: false });
    el.addEventListener('mousedown', (e) => {
      if (this.isGameplayTouchBlocked()) return;
      trigger(e, false);
    });
    if (onRelease) {
      el.addEventListener('touchend', onRelease, { passive: true });
      el.addEventListener('touchcancel', onRelease, { passive: true });
      el.addEventListener('mouseup', onRelease, { passive: true });
      el.addEventListener('mouseleave', onRelease, { passive: true });
    }
  }

  private positionStick(
    baseEl: HTMLElement | null,
    knobEl: HTMLElement | null,
    cx: number,
    cy: number,
    kx: number,
    ky: number,
    active: boolean,
    sprinting = false
  ): void {
    if (!baseEl || !knobEl) return;
    if (baseEl === this.moveBaseEl) {
      if (Math.abs(cx - this.lastMoveBaseX) > 0.25) {
        this.lastMoveBaseX = cx;
        baseEl.style.left = `${cx.toFixed(1)}px`;
      }
      if (Math.abs(cy - this.lastMoveBaseY) > 0.25) {
        this.lastMoveBaseY = cy;
        baseEl.style.top = `${cy.toFixed(1)}px`;
      }
      if (active !== this.lastMoveBaseActive) {
        this.lastMoveBaseActive = active;
        baseEl.classList.toggle('active', active);
      }
      if (sprinting !== this.lastMoveBaseSprinting) {
        this.lastMoveBaseSprinting = sprinting;
        baseEl.classList.toggle('sprinting', sprinting);
      }
    } else if (baseEl === this.aimBaseEl) {
      if (Math.abs(cx - this.lastAimBaseX) > 0.25) {
        this.lastAimBaseX = cx;
        baseEl.style.left = `${cx.toFixed(1)}px`;
      }
      if (Math.abs(cy - this.lastAimBaseY) > 0.25) {
        this.lastAimBaseY = cy;
        baseEl.style.top = `${cy.toFixed(1)}px`;
      }
      if (active !== this.lastAimBaseActive) {
        this.lastAimBaseActive = active;
        baseEl.classList.toggle('active', active);
      }
    } else {
      baseEl.style.left = `${cx.toFixed(1)}px`;
      baseEl.style.top = `${cy.toFixed(1)}px`;
      baseEl.classList.toggle('active', active);
      baseEl.classList.toggle('sprinting', sprinting);
    }
    knobEl.style.transform = `translate3d(calc(-50% + ${kx.toFixed(1)}px), calc(-50% + ${ky.toFixed(1)}px), 0)`;
  }

  private resetMoveStickVisual(smoothSnap: boolean): void {
    if (!this.moveBaseEl || !this.moveKnobEl) return;
    if (this.moveSnapTimeout !== null) {
      window.clearTimeout(this.moveSnapTimeout);
      this.moveSnapTimeout = null;
    }

    const rest = this.getStickRestCenter();
    this.moveKnobEl.style.transform = 'translate3d(-50%, -50%, 0)';
    this.moveBaseEl.classList.remove('sprinting');
    this.lastMoveBaseX = rest.x;
    this.lastMoveBaseY = rest.y;
    this.lastMoveBaseActive = false;
    this.lastMoveBaseSprinting = false;

    if (smoothSnap) {
      this.moveBaseEl.classList.add('snapping');
      this.moveBaseEl.style.left = `${rest.x.toFixed(1)}px`;
      this.moveBaseEl.style.top = `${rest.y.toFixed(1)}px`;
      this.moveBaseEl.classList.remove('active');
      this.stickZoneEl?.classList.remove('stick-hidden');
      this.moveSnapTimeout = window.setTimeout(() => {
        this.moveBaseEl?.classList.remove('snapping');
        this.moveSnapTimeout = null;
      }, 170);
    } else {
      this.moveBaseEl.classList.remove('snapping', 'active');
      this.moveBaseEl.style.left = `${rest.x.toFixed(1)}px`;
      this.moveBaseEl.style.top = `${rest.y.toFixed(1)}px`;
      this.stickZoneEl?.classList.remove('stick-hidden');
    }
  }

  private resetAimStickVisual(): void {
    if (!this.aimBaseEl || !this.aimKnobEl) return;
    this.lastAimBaseX = Number.NaN;
    this.lastAimBaseY = Number.NaN;
    this.lastAimBaseActive = false;
    this.aimBaseEl.style.left = '';
    this.aimBaseEl.style.top = '';
    this.aimBaseEl.classList.remove('active');
    this.aimKnobEl.style.transform = 'translate3d(-50%, -50%, 0)';
  }
}
