export type TouchVisibilityMode = 'auto' | 'on' | 'off';

export interface TouchInputSnapshot {
  active: boolean;
  moveX: number;
  moveY: number;
  sprint: boolean;
  aimDeltaX: number;
  aimDeltaY: number;
  aimStickX: number;
  aimStickY: number;
  firing: boolean;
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
}

/**
 * Ergonomic, icon-only Multi-Touch Control Layer for Mobile Chrome & Tablets.
 * - Zero text labels on gameplay screen (pure translucent glass rings & inline SVG icons).
 * - Automatically appears on touch-capable devices when no physical Gamepad is connected,
 *   and automatically hides on non-touch PCs or whenever a physical Gamepad connects.
 * - Supports simultaneous multi-touch:
 *   * Left half: Dynamic floating movement thumbstick (push > 82% auto-sprints).
 *   * Right half: Smooth look drag (TPS/FPS) + 360° twin-stick aim (Elevated/Iso).
 *   * Fire button: Hold to fire AND drag while holding to aim + shoot with one thumb!
 */
export class TouchControls {
  public visibilityMode: TouchVisibilityMode = 'auto';
  public readonly isTouchCapable: boolean;
  public isVisible = false;

  private rootEl: HTMLElement | null;
  private leftZoneEl: HTMLElement | null;
  private rightZoneEl: HTMLElement | null;
  private moveBaseEl: HTMLElement | null;
  private moveKnobEl: HTMLElement | null;
  private aimBaseEl: HTMLElement | null;
  private aimKnobEl: HTMLElement | null;
  private fireBtnEl: HTMLElement | null;
  private adsBtnEl: HTMLElement | null;
  private perkBtnEl: HTMLElement | null;
  private flareBadgeEl: HTMLElement | null;
  private healBadgeEl: HTMLElement | null;

  private readonly stickMaxRadius = 52;
  private readonly aimMaxRadius = 56;
  private readonly deadzone = 0.1;

  // Multi-touch pointer identifiers
  private moveTouchId: number | null = null;
  private moveOriginX = 0;
  private moveOriginY = 0;

  private aimTouchId: number | null = null;
  private aimOriginX = 0;
  private aimOriginY = 0;
  private aimLastX = 0;
  private aimLastY = 0;

  private fireTouchId: number | null = null;
  private fireOriginX = 0;
  private fireOriginY = 0;
  private fireLastX = 0;
  private fireLastY = 0;

  // Live analog & toggle state
  private moveX = 0;
  private moveY = 0;
  private sprint = false;
  private aimDeltaX = 0;
  private aimDeltaY = 0;
  private aimStickX = 0;
  private aimStickY = 0;
  private firing = false;
  private adsToggled = false;
  private anyActivityThisFrame = false;

  // Single-frame edge triggers
  private fireJustPressed = false;
  private reloadJustPressed = false;
  private jumpJustPressed = false;
  private swapJustPressed = false;
  private flareJustPressed = false;
  private perkJustPressed = false;
  private healJustPressed = false;
  private cameraCycleJustPressed = false;
  private pauseJustPressed = false;

  private seenTouchEvent = false;
  private activeCameraMode: 'elevated' | 'ortho' | 'tps' | 'fps' = 'elevated';

  public readonly snapshot: TouchInputSnapshot = {
    active: false,
    moveX: 0,
    moveY: 0,
    sprint: false,
    aimDeltaX: 0,
    aimDeltaY: 0,
    aimStickX: 0,
    aimStickY: 0,
    firing: false,
    fireJustPressed: false,
    ads: false,
    reloadJustPressed: false,
    jumpJustPressed: false,
    swapJustPressed: false,
    flareJustPressed: false,
    perkJustPressed: false,
    healJustPressed: false,
    cameraCycleJustPressed: false,
    pauseJustPressed: false
  };

  constructor() {
    this.isTouchCapable =
      'ontouchstart' in window ||
      (navigator.maxTouchPoints ?? 0) > 0 ||
      Boolean(window.matchMedia?.('(pointer: coarse)').matches);

    this.rootEl = document.getElementById('touch-controls');
    this.leftZoneEl = document.getElementById('tc-zone-left');
    this.rightZoneEl = document.getElementById('tc-zone-right');
    this.moveBaseEl = document.getElementById('tc-move-base');
    this.moveKnobEl = document.getElementById('tc-move-knob');
    this.aimBaseEl = document.getElementById('tc-aim-base');
    this.aimKnobEl = document.getElementById('tc-aim-knob');
    this.fireBtnEl = document.getElementById('tc-fire');
    this.adsBtnEl = document.getElementById('tc-ads');
    this.perkBtnEl = document.getElementById('tc-perk');
    this.flareBadgeEl = document.getElementById('tc-flare-cnt');
    this.healBadgeEl = document.getElementById('tc-heal-cnt');

    this.bindEvents();
  }

  public setCameraMode(mode: 'elevated' | 'ortho' | 'tps' | 'fps'): void {
    this.activeCameraMode = mode;
  }

  public setVisibilityMode(mode: TouchVisibilityMode): void {
    this.visibilityMode = mode;
  }

  public syncVisibility(isPlaying: boolean, gamepadConnected: boolean): void {
    let shouldShow = false;
    if (isPlaying) {
      if (this.visibilityMode === 'on') {
        shouldShow = true;
      } else if (this.visibilityMode === 'auto') {
        shouldShow = (this.isTouchCapable || this.seenTouchEvent) && !gamepadConnected;
      }
    }

    if (shouldShow !== this.isVisible) {
      this.isVisible = shouldShow;
      this.rootEl?.classList.toggle('visible', shouldShow);
      document.body.classList.toggle('touch-active', shouldShow);
      if (!shouldShow) {
        this.resetAllTouches();
      }
    }
  }

  public syncBadges(flares: number, medkits: number, perkReady: boolean): void {
    if (!this.isVisible) return;
    if (this.flareBadgeEl) this.flareBadgeEl.textContent = String(flares);
    if (this.healBadgeEl) this.healBadgeEl.textContent = String(medkits);
    this.perkBtnEl?.classList.toggle('ready', perkReady);
    this.adsBtnEl?.classList.toggle('active', this.adsToggled);
  }

  public resetAllTouches(): void {
    this.moveTouchId = null;
    this.aimTouchId = null;
    this.fireTouchId = null;
    this.moveX = 0;
    this.moveY = 0;
    this.sprint = false;
    this.aimDeltaX = 0;
    this.aimDeltaY = 0;
    this.aimStickX = 0;
    this.aimStickY = 0;
    this.firing = false;
    this.adsToggled = false;
    this.fireBtnEl?.classList.remove('active');
    this.adsBtnEl?.classList.remove('active');
    this.resetMoveStickVisual();
    this.resetAimStickVisual();
  }

  public poll(): TouchInputSnapshot {
    const s = this.snapshot;
    s.active =
      this.anyActivityThisFrame ||
      this.moveTouchId !== null ||
      this.aimTouchId !== null ||
      this.fireTouchId !== null;
    s.moveX = this.moveX;
    s.moveY = this.moveY;
    s.sprint = this.sprint;
    s.aimDeltaX = this.aimDeltaX;
    s.aimDeltaY = this.aimDeltaY;
    s.aimStickX = this.aimStickX;
    s.aimStickY = this.aimStickY;
    s.firing = this.firing;
    s.fireJustPressed = this.fireJustPressed;
    s.ads = this.adsToggled;
    s.reloadJustPressed = this.reloadJustPressed;
    s.jumpJustPressed = this.jumpJustPressed;
    s.swapJustPressed = this.swapJustPressed;
    s.flareJustPressed = this.flareJustPressed;
    s.perkJustPressed = this.perkJustPressed;
    s.healJustPressed = this.healJustPressed;
    s.cameraCycleJustPressed = this.cameraCycleJustPressed;
    s.pauseJustPressed = this.pauseJustPressed;

    // Clear per-frame deltas & edge triggers
    this.aimDeltaX = 0;
    this.aimDeltaY = 0;
    this.anyActivityThisFrame = false;
    this.fireJustPressed = false;
    this.reloadJustPressed = false;
    this.jumpJustPressed = false;
    this.swapJustPressed = false;
    this.flareJustPressed = false;
    this.perkJustPressed = false;
    this.healJustPressed = false;
    this.cameraCycleJustPressed = false;
    this.pauseJustPressed = false;

    return s;
  }

  private bindEvents(): void {
    window.addEventListener(
      'touchstart',
      () => {
        this.seenTouchEvent = true;
      },
      { passive: true }
    );

    window.addEventListener('blur', () => this.resetAllTouches());
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) this.resetAllTouches();
    });

    // Left Zone — Dynamic Floating Move Stick (auto-sprint near rim)
    if (this.leftZoneEl) {
      this.leftZoneEl.addEventListener(
        'touchstart',
        (e) => {
          if (!this.isVisible) return;
          e.preventDefault();
          if (this.moveTouchId !== null) return;
          const t = e.changedTouches[0];
          if (!t) return;
          this.moveTouchId = t.identifier;
          this.moveOriginX = t.clientX;
          this.moveOriginY = t.clientY;
          this.anyActivityThisFrame = true;
          this.positionStick(this.moveBaseEl, this.moveKnobEl, t.clientX, t.clientY, 0, 0, true);
        },
        { passive: false }
      );

      this.leftZoneEl.addEventListener(
        'touchmove',
        (e) => {
          if (this.moveTouchId === null) return;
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

            if (norm <= this.deadzone) {
              this.moveX = 0;
              this.moveY = 0;
              this.sprint = false;
            } else {
              const scaled = (norm - this.deadzone) / (1 - this.deadzone);
              this.moveX = nx * scaled;
              this.moveY = ny * scaled;
              this.sprint = norm > 0.84;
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
            this.moveX = 0;
            this.moveY = 0;
            this.sprint = false;
            this.resetMoveStickVisual();
          }
        }
      };
      this.leftZoneEl.addEventListener('touchend', endMove, { passive: true });
      this.leftZoneEl.addEventListener('touchcancel', endMove, { passive: true });
    }

    // Right Zone — Look Drag (TPS/FPS) + Floating Twin-Stick Aim (Elevated/Iso)
    if (this.rightZoneEl) {
      this.rightZoneEl.addEventListener(
        'touchstart',
        (e) => {
          if (!this.isVisible) return;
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
          if (this.aimTouchId === null) return;
          e.preventDefault();
          for (let i = 0; i < e.changedTouches.length; i++) {
            const t = e.changedTouches[i];
            if (t.identifier !== this.aimTouchId) continue;
            const ddx = t.clientX - this.aimLastX;
            const ddy = t.clientY - this.aimLastY;
            this.aimLastX = t.clientX;
            this.aimLastY = t.clientY;

            this.aimDeltaX += ddx;
            this.aimDeltaY += ddy;
            this.anyActivityThisFrame = true;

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
            if (this.activeCameraMode === 'elevated' || this.activeCameraMode === 'ortho') {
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
            if (this.fireTouchId === null) {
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

    // Dynamic Fire Button — Hold to fire AND drag while holding to aim simultaneously!
    if (this.fireBtnEl) {
      this.fireBtnEl.addEventListener(
        'touchstart',
        (e) => {
          if (!this.isVisible) return;
          e.preventDefault();
          e.stopPropagation();
          const t = e.changedTouches[0];
          if (!t) return;
          this.fireTouchId = t.identifier;
          this.fireOriginX = t.clientX;
          this.fireOriginY = t.clientY;
          this.fireLastX = t.clientX;
          this.fireLastY = t.clientY;
          this.firing = true;
          this.fireJustPressed = true;
          this.anyActivityThisFrame = true;
          this.fireBtnEl?.classList.add('active');
        },
        { passive: false }
      );

      this.fireBtnEl.addEventListener(
        'touchmove',
        (e) => {
          if (this.fireTouchId === null) return;
          e.preventDefault();
          e.stopPropagation();
          for (let i = 0; i < e.changedTouches.length; i++) {
            const t = e.changedTouches[i];
            if (t.identifier !== this.fireTouchId) continue;
            const ddx = t.clientX - this.fireLastX;
            const ddy = t.clientY - this.fireLastY;
            this.fireLastX = t.clientX;
            this.fireLastY = t.clientY;
            this.aimDeltaX += ddx;
            this.aimDeltaY += ddy;
            this.anyActivityThisFrame = true;

            if (this.aimTouchId === null) {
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

      const endFire = (e: TouchEvent) => {
        if (this.fireTouchId === null) return;
        for (let i = 0; i < e.changedTouches.length; i++) {
          if (e.changedTouches[i].identifier === this.fireTouchId) {
            this.fireTouchId = null;
            this.firing = false;
            if (this.aimTouchId === null) {
              this.aimStickX = 0;
              this.aimStickY = 0;
            }
            this.fireBtnEl?.classList.remove('active');
          }
        }
      };
      this.fireBtnEl.addEventListener('touchend', endFire, { passive: true });
      this.fireBtnEl.addEventListener('touchcancel', endFire, { passive: true });
    }

    // Crisp Icon-Only Action Buttons
    this.bindTapButton('tc-ads', () => {
      this.adsToggled = !this.adsToggled;
      this.adsBtnEl?.classList.toggle('active', this.adsToggled);
    });
    this.bindTapButton('tc-reload', () => {
      this.reloadJustPressed = true;
    });
    this.bindTapButton('tc-jump', () => {
      this.jumpJustPressed = true;
    });
    this.bindTapButton('tc-swap', () => {
      this.swapJustPressed = true;
    });
    this.bindTapButton('tc-flare', () => {
      this.flareJustPressed = true;
    });
    this.bindTapButton('tc-heal', () => {
      this.healJustPressed = true;
    });
    this.bindTapButton('tc-perk', () => {
      this.perkJustPressed = true;
    });
    this.bindTapButton('tc-cam', () => {
      this.cameraCycleJustPressed = true;
    });
    this.bindTapButton('tc-pause', () => {
      this.pauseJustPressed = true;
    });
  }

  private bindTapButton(id: string, onPress: () => void): void {
    const el = document.getElementById(id);
    if (!el) return;
    const trigger = (e: Event) => {
      if (!this.isVisible) return;
      e.preventDefault();
      e.stopPropagation();
      this.anyActivityThisFrame = true;
      el.classList.add('pressed');
      window.setTimeout(() => el.classList.remove('pressed'), 120);
      onPress();
    };
    el.addEventListener('touchstart', trigger, { passive: false });
    // Also support click when user forces Touch Controls ON via Pause Menu on a mouse device
    el.addEventListener('mousedown', (e) => {
      if (this.visibilityMode !== 'on') return;
      trigger(e);
    });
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
    baseEl.style.left = `${cx}px`;
    baseEl.style.top = `${cy}px`;
    baseEl.classList.toggle('active', active);
    baseEl.classList.toggle('sprinting', sprinting);
    knobEl.style.transform = `translate(calc(-50% + ${kx.toFixed(1)}px), calc(-50% + ${ky.toFixed(1)}px))`;
  }

  private resetMoveStickVisual(): void {
    if (!this.moveBaseEl || !this.moveKnobEl) return;
    this.moveBaseEl.style.left = '';
    this.moveBaseEl.style.top = '';
    this.moveBaseEl.classList.remove('active', 'sprinting');
    this.moveKnobEl.style.transform = 'translate(-50%, -50%)';
  }

  private resetAimStickVisual(): void {
    if (!this.aimBaseEl || !this.aimKnobEl) return;
    this.aimBaseEl.style.left = '';
    this.aimBaseEl.style.top = '';
    this.aimBaseEl.classList.remove('active');
    this.aimKnobEl.style.transform = 'translate(-50%, -50%)';
  }
}
