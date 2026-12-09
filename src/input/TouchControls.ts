export type TouchVisibilityMode = 'auto' | 'on' | 'off';

export interface TouchInputSnapshot {
  active: boolean;
  moveX: number;
  moveY: number;
  sprint: boolean;
  crouchJustPressed: boolean;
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
  meleeJustPressed: boolean;
  flashlightJustPressed: boolean;
}

/**
 * Call of Duty: Mobile / Garena Free Fire style Multi-Touch Control Layer.
 * - Fixed center crosshair aiming: swipe anywhere on the right half (or drag while holding
 *   the primary right Shoot button) to rotate TPP/FPP camera smoothly with speed acceleration.
 * - Left half: floating dynamic movement joystick (push outer rim to sprint) + classic
 *   left-side secondary Shoot button for effortless 2-thumb / 3-finger mobile gunplay.
 * - Right cluster: large Fire+Drag button, Scope/ADS toggle, Jump/Vault, Crouch/Slide, Reload, Melee.
 * - Bottom-center: tappable Weapon Swap bar + Flare, Medkit, Active Perk, Flashlight/NVG quick slots.
 * - Top-right: crisp TPP/FPP toggle, Fullscreen toggle, and Settings/Pause icon.
 * - Auto-hides on non-touch PCs and whenever a physical Gamepad connects.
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
  private fireLeftBtnEl: HTMLElement | null;
  private adsBtnEl: HTMLElement | null;
  private crouchBtnEl: HTMLElement | null;
  private perkBtnEl: HTMLElement | null;
  private lightBtnEl: HTMLElement | null;
  private flareBadgeEl: HTMLElement | null;
  private healBadgeEl: HTMLElement | null;
  private camModeLabelEl: HTMLElement | null;

  private readonly stickMaxRadius = 52;
  private readonly aimMaxRadius = 56;
  private readonly deadzone = 0.08;

  // Multi-touch pointer identifiers (allows simultaneous Move + Aim + Left/Right Fire + Jump!)
  private moveTouchId: number | null = null;
  private moveOriginX = 0;
  private moveOriginY = 0;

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

  // Live analog & toggle state
  private moveX = 0;
  private moveY = 0;
  private sprint = false;
  private aimDeltaX = 0;
  private aimDeltaY = 0;
  private aimStickX = 0;
  private aimStickY = 0;
  private adsToggled = false;
  private anyActivityThisFrame = false;

  // Single-frame edge triggers
  private fireJustPressed = false;
  private crouchJustPressed = false;
  private reloadJustPressed = false;
  private jumpJustPressed = false;
  private swapJustPressed = false;
  private desktopSwapJustPressed = false;
  private flareJustPressed = false;
  private perkJustPressed = false;
  private healJustPressed = false;
  private meleeJustPressed = false;
  private flashlightJustPressed = false;
  private cameraCycleJustPressed = false;
  private pauseJustPressed = false;

  private seenTouchEvent = false;
  private lastTouchButtonMs = 0;
  private lastTrayTouchMs = 0;
  private lastFlaresText = '';
  private lastMedkitsText = '';
  private lastCamLabel = '';
  private activeCameraMode: 'tps' | 'fps' | 'elevated' | 'ortho' = 'tps';

  public readonly snapshot: TouchInputSnapshot = {
    active: false,
    moveX: 0,
    moveY: 0,
    sprint: false,
    crouchJustPressed: false,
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
    pauseJustPressed: false,
    meleeJustPressed: false,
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
    this.moveBaseEl = document.getElementById('tc-move-base');
    this.moveKnobEl = document.getElementById('tc-move-knob');
    this.aimBaseEl = document.getElementById('tc-aim-base');
    this.aimKnobEl = document.getElementById('tc-aim-knob');
    this.fireBtnEl = document.getElementById('tc-fire');
    this.fireLeftBtnEl = document.getElementById('tc-fire-left');
    this.adsBtnEl = document.getElementById('tc-ads');
    this.crouchBtnEl = document.getElementById('tc-crouch');
    this.perkBtnEl = document.getElementById('tc-perk');
    this.lightBtnEl = document.getElementById('tc-light');
    this.flareBadgeEl = document.getElementById('tc-flare-cnt');
    this.healBadgeEl = document.getElementById('tc-heal-cnt');
    this.camModeLabelEl = document.getElementById('tc-cam-label');

    this.bindEvents();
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

  public cancelAds(): void {
    if (this.adsToggled) {
      this.adsToggled = false;
      this.adsBtnEl?.classList.remove('active');
    }
  }

  public syncBadges(
    flares: number,
    medkits: number,
    perkReady: boolean,
    crouching: boolean,
    flashlightOn?: boolean
  ): void {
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
    this.perkBtnEl?.classList.toggle('ready', perkReady);
    this.adsBtnEl?.classList.toggle('active', this.adsToggled);
    this.crouchBtnEl?.classList.toggle('active', crouching);
    if (flashlightOn !== undefined) {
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
    this.aimDeltaX = 0;
    this.aimDeltaY = 0;
    this.aimStickX = 0;
    this.aimStickY = 0;
    this.adsToggled = false;
    this.fireBtnEl?.classList.remove('active');
    this.fireLeftBtnEl?.classList.remove('active');
    this.adsBtnEl?.classList.remove('active');
    this.crouchBtnEl?.classList.remove('active');
    this.resetMoveStickVisual();
    this.resetAimStickVisual();
  }

  public poll(): TouchInputSnapshot {
    const s = this.snapshot;
    const isFiring = this.fireRightTouchId !== null || this.fireLeftTouchId !== null;
    s.active =
      this.anyActivityThisFrame ||
      this.moveTouchId !== null ||
      this.aimTouchId !== null ||
      isFiring;
    s.moveX = this.moveX;
    s.moveY = this.moveY;
    s.sprint = this.sprint;
    s.crouchJustPressed = this.crouchJustPressed;
    s.aimDeltaX = this.aimDeltaX;
    s.aimDeltaY = this.aimDeltaY;
    s.aimStickX = this.aimStickX;
    s.aimStickY = this.aimStickY;
    s.firing = isFiring;
    s.fireJustPressed = this.fireJustPressed;
    s.ads = this.adsToggled;
    s.reloadJustPressed = this.reloadJustPressed;
    s.jumpJustPressed = this.jumpJustPressed;
    s.swapJustPressed = this.swapJustPressed || this.desktopSwapJustPressed;
    s.flareJustPressed = this.flareJustPressed;
    s.perkJustPressed = this.perkJustPressed;
    s.healJustPressed = this.healJustPressed;
    s.meleeJustPressed = this.meleeJustPressed;
    s.flashlightJustPressed = this.flashlightJustPressed;
    s.cameraCycleJustPressed = this.cameraCycleJustPressed;
    s.pauseJustPressed = this.pauseJustPressed;

    // Clear per-frame deltas & edge triggers
    this.aimDeltaX = 0;
    this.aimDeltaY = 0;
    this.anyActivityThisFrame = false;
    this.fireJustPressed = false;
    this.crouchJustPressed = false;
    this.reloadJustPressed = false;
    this.jumpJustPressed = false;
    this.swapJustPressed = false;
    this.desktopSwapJustPressed = false;
    this.flareJustPressed = false;
    this.perkJustPressed = false;
    this.healJustPressed = false;
    this.meleeJustPressed = false;
    this.flashlightJustPressed = false;
    this.cameraCycleJustPressed = false;
    this.pauseJustPressed = false;

    return s;
  }

  /**
   * COD Mobile / Free Fire speed acceleration: micro-adjustments stay surgical,
   * while fast flick swipes turn 180° effortlessly.
   */
  private accelerateDelta(ddx: number, ddy: number): [number, number] {
    const speed = Math.hypot(ddx, ddy);
    const boost = 1 + Math.min(0.85, speed * 0.022);
    return [ddx * boost, ddy * boost * 0.85];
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
              // Sprint engages cleanly when pushing forward/diagonally near the rim
              this.sprint = norm > 0.8 && ny < -0.25;
              if (this.sprint) {
                this.cancelAds();
              }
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

    // Right Zone — Full-Screen CODM/Free Fire Swipe-to-Look (center crosshair fixed!)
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

            const [ax, ay] = this.accelerateDelta(ddx, ddy);
            this.aimDeltaX += ax;
            this.aimDeltaY += ay;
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

    // Primary Right Fire Button (CODM/Free Fire Dynamic Shoot+Drag Aim!)
    if (this.fireBtnEl) {
      this.fireBtnEl.addEventListener(
        'touchstart',
        (e) => {
          if (!this.isVisible) return;
          e.preventDefault();
          e.stopPropagation();
          const t = e.changedTouches[0];
          if (!t) return;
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
          if (this.fireRightTouchId === null) return;
          e.preventDefault();
          e.stopPropagation();
          for (let i = 0; i < e.changedTouches.length; i++) {
            const t = e.changedTouches[i];
            if (t.identifier !== this.fireRightTouchId) continue;
            const ddx = t.clientX - this.fireLastX;
            const ddy = t.clientY - this.fireLastY;
            this.fireLastX = t.clientX;
            this.fireLastY = t.clientY;
            const [ax, ay] = this.accelerateDelta(ddx, ddy);
            this.aimDeltaX += ax;
            this.aimDeltaY += ay;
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

    // Left Secondary Fire Button (Classic CODM / Free Fire fixed left-thumb shoot!)
    if (this.fireLeftBtnEl) {
      this.fireLeftBtnEl.addEventListener(
        'touchstart',
        (e) => {
          if (!this.isVisible) return;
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

    // Crisp CODM / Free Fire Action Buttons
    this.bindTapButton('tc-ads', () => {
      this.adsToggled = !this.adsToggled;
      this.adsBtnEl?.classList.toggle('active', this.adsToggled);
    });
    this.bindTapButton('tc-crouch', () => {
      this.crouchJustPressed = true;
    });
    this.bindTapButton('tc-reload', () => {
      this.cancelAds();
      this.reloadJustPressed = true;
    });
    this.bindTapButton('tc-jump', () => {
      this.jumpJustPressed = true;
    });
    this.bindTapButton('tc-melee', () => {
      this.meleeJustPressed = true;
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
    this.bindTapButton('tc-light', () => {
      this.flashlightJustPressed = true;
    });
    // Top-right nav pills: TouchControls handles touchstart (preventing synthetic click),
    // while HUD handles desktop mouse clicks reliably regardless of touch-active state.
    this.bindTouchOnlyButton('tc-cam', () => {
      this.cameraCycleJustPressed = true;
    });
    this.bindTapButton('tc-pause', () => {
      this.pauseJustPressed = true;
    });
    this.bindTouchOnlyButton('tc-fullscreen', () => {
      this.toggleFullscreen();
    });

    // Bottom-Center Weapon Slot Bar: tap OR desktop click directly to swap Primary <-> Secondary!
    const weaponTray = document.getElementById('hud-weapon-tray');
    if (weaponTray) {
      const flashTray = () => {
        weaponTray.classList.add('pressed');
        window.setTimeout(() => weaponTray.classList.remove('pressed'), 120);
      };
      const swapTap = (e: Event) => {
        if (!this.isVisible) return;
        e.preventDefault();
        e.stopPropagation();
        this.lastTrayTouchMs = performance.now();
        this.anyActivityThisFrame = true;
        this.swapJustPressed = true;
        flashTray();
      };
      weaponTray.addEventListener('touchstart', swapTap, { passive: false });
      weaponTray.addEventListener('click', (e) => {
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
        if (!this.isVisible) return;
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

  private bindTapButton(id: string, onPress: () => void): void {
    const el = document.getElementById(id);
    if (!el) return;
    const trigger = (e: Event, fromTouch: boolean) => {
      if (!this.isVisible) return;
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
      if (!this.isVisible) return;
      trigger(e, false);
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
