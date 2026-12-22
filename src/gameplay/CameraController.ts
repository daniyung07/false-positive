import * as THREE from 'three';
import type { PhysicsWorld } from '../engine/PhysicsWorld';
import { Spring3D } from '../animation/SecondarySpringSolver';

// Module-level zero-allocation scratch vectors for FPP Procedural Wall Avoidance
const _fppWallProbeOrigin = new THREE.Vector3();
const _fppWallProbeDir = new THREE.Vector3();

export type CameraModeId = 'tps' | 'fps';
export type CameraStance = 'stand' | 'crouch' | 'slide' | 'roll' | 'prone';

export const CAMERA_MODE_META: Record<CameraModeId, { label: string; spec: string }> = {
  tps: { label: 'TPP · THIRD-PERSON', spec: '58° FOV · Over-the-Shoulder' },
  fps: { label: 'FPP · FIRST-PERSON', spec: '75° FOV · Tactical Red-Dot ADS' }
};

/**
 * 2-Mode Tactical Camera Controller (`V` / `R3` toggling):
 * 1. Over-the-Shoulder Third-Person (Default: 58° FOV, crisp shoulder framing + BVH spring-arm)
 * 2. First-Person Tactical (75° FOV, hides player body, realistic weapon viewmodel + holographic ADS)
 */
export class CameraController {
  public perspCamera: THREE.PerspectiveCamera;
  public activeCamera: THREE.Camera;
  public mode: CameraModeId = 'tps';
  /** True while an external director (e.g. CinematicDirector) owns perspCamera */
  public externalCameraActive = false;
  /** True on Start / Deploy turntable screens so FPS viewmodel NEVER renders in front of showcase camera */
  public showcaseMode = false;

  // Critically-damped camera view angles (for TPS/FPS)
  private _yaw = 0; // Radians; 0 looks along +Z, +PI/2 looks +X
  private _pitch = -0.05;
  private _targetYaw = 0;
  private _targetPitch = -0.05;
  private _lookSteppedThisFrame = false;

  // AAA 3-axis harmonic recoil spring (x = pitch, y = yaw, z = roll) + trauma^2 smooth shake
  public recoilPitch = 0;
  public recoilYaw = 0;
  public recoilRoll = 0;
  public screenShake = 0;
  private readonly _recoilSpring = new Spring3D(195, 24);
  private _recoilDirToggle = 1;
  private _prevYawForVel = 0;
  private _prevPitchForVel = -0.05;
  public lookYawVel = 0;
  public lookPitchVel = 0;
  private _strideBobVert = 0;
  private _strideBobLat = 0;
  private _landingDipY = 0;
  private _strideBobExternal = false;

  /** Survivor ADS speed multiplier (default 1.0; Marcus "Zero" = 1.45) */
  public adsSpeedMultiplier = 1.0;

  // Per-weapon optical ADS zoom configuration (updated via setAdsTargetFov on weapon swap!)
  private adsTargetFovFpp = 34;
  private adsTargetFovTpp = 36;
  private hasMagnifiedOptic = true;
  private _adsLerp = 0;
  private _adsScopeIntensity = 0;

  // FPS viewmodel mount attached directly to perspCamera
  public fpsViewmodelAnchor: THREE.Group;
  public fpsHipOffset = new THREE.Vector3(0.21, -0.2, -0.44);
  public fpsAdsOffset = new THREE.Vector3(0.0, -0.094, -0.305);

  private currentTpsDist = 3.5;
  private currentTpsShoulder = 0.62;
  private _cameraToTargetDist = 3.5;
  private aspect = 16 / 9;

  // Dynamic tactical feel: subtle FOV punch, camera bank/roll, stance heights & Cover-Lean peek
  private _fovPunch = 0;
  private _cameraRoll = 0;
  private _slideActive = false;
  private _slideTiltSign = 1;
  private _stance: CameraStance = 'stand';
  private _stanceExplicit = false;
  private _targetCoverPeek = 0;
  private _smoothedCoverPeek = 0;
  private _appliedCoverPeek = 0;
  private _rollPhase = 0;
  private _heavySmashRollTimer = 0;
  private _fppWallAvoidBlend = 0;

  // Critically-damped follow pivot (smooths ramps, curbs, crouch/slide/prone transitions & jump landings!)
  private readonly _followPos = new THREE.Vector3();
  private _followInitialized = false;
  private _smoothedPivotH = 1.62;
  private _smoothedEyeH = 1.66;

  private readonly _desiredPos = new THREE.Vector3();
  private readonly _lookTarget = new THREE.Vector3();
  private readonly _headOrigin = new THREE.Vector3();
  private readonly _pivot = new THREE.Vector3();
  private readonly _rayDir = new THREE.Vector3();
  private readonly _shakenDir = new THREE.Vector3();
  private readonly _boomTarget = new THREE.Vector3();
  private readonly _probeOrigin = new THREE.Vector3();
  private readonly _probeEnd = new THREE.Vector3();
  private readonly _probeDir = new THREE.Vector3();
  private readonly _fwd = new THREE.Vector3();
  private readonly _right = new THREE.Vector3();
  private readonly _camUp = new THREE.Vector3(0, 1, 0);
  private readonly _upDir = new THREE.Vector3(0, 1, 0);
  private readonly _downDir = new THREE.Vector3(0, -1, 0);

  constructor(aspect: number) {
    this.aspect = aspect;
    this.perspCamera = new THREE.PerspectiveCamera(58, aspect, 0.15, 320);
    this.activeCamera = this.perspCamera;

    // FPS weapon viewmodel anchor
    this.fpsViewmodelAnchor = new THREE.Group();
    this.fpsViewmodelAnchor.position.set(0.21, -0.2, -0.44);
    this.fpsViewmodelAnchor.rotation.set(0, Math.PI, 0);
    this.perspCamera.add(this.fpsViewmodelAnchor);
  }

  /** Adjusts the perspective camera far clip plane cleanly (e.g. 660m for Open World vs 320m for compact arenas). */
  public setFarPlane(farM: number): void {
    const clamped = Math.max(240, farM);
    if (Math.abs(this.perspCamera.far - clamped) < 1e-2) return;
    this.perspCamera.far = clamped;
    this.perspCamera.updateProjectionMatrix();
  }

  /** Smoothed camera yaw. Assigning directly snaps both yaw and targetYaw (for deploy/teleport/reset). */
  public get yaw(): number {
    return this._yaw;
  }

  public set yaw(value: number) {
    this._yaw = value;
    this._targetYaw = value;
  }

  public static readonly TPP_MIN_PITCH = -0.68;
  public static readonly TPP_MAX_PITCH = 0.45;
  public static readonly FPP_MIN_PITCH = -1.15;
  public static readonly FPP_MAX_PITCH = 1.15;

  /** Mode-aware minimum vertical pitch bound (radians). */
  public get minPitch(): number {
    return this.mode === 'fps' ? CameraController.FPP_MIN_PITCH : CameraController.TPP_MIN_PITCH;
  }

  /** Mode-aware maximum vertical pitch bound (radians). */
  public get maxPitch(): number {
    return this.mode === 'fps' ? CameraController.FPP_MAX_PITCH : CameraController.TPP_MAX_PITCH;
  }

  /** Returns active mode pitch bounds `{ min, max }` (radians), eliminating sky-facing dead zones. */
  public getPitchBounds(): { min: number; max: number } {
    return { min: this.minPitch, max: this.maxPitch };
  }

  /** Smoothed camera pitch. Assigning directly snaps both pitch and targetPitch clamped to mode bounds. */
  public get pitch(): number {
    return this._pitch;
  }

  public set pitch(value: number) {
    const clamped = THREE.MathUtils.clamp(value, this.minPitch, this.maxPitch);
    this._pitch = clamped;
    this._targetPitch = clamped;
  }

  public get targetYaw(): number {
    return this._targetYaw;
  }

  public get targetPitch(): number {
    return this._targetPitch;
  }

  /** Smooth 0..1 ADS blend factor (exact 1.0 when settled in ADS, exact 0.0 in hip-fire). */
  public get adsLerp(): number {
    return this._adsLerp;
  }

  /** Current wall-safe TPP right-shoulder offset in meters (used for exact parallax-free ADS aim assist). */
  public get tpsShoulderOffset(): number {
    return this.currentTpsShoulder + this._appliedCoverPeek;
  }

  /**
   * Copies the exact smoothed TPP head-pivot origin into `out` (zero allocations),
   * falling back cleanly to `fallbackPos` before first follow update or after teleports.
   */
  public getTpsHeadOrigin(out: THREE.Vector3, fallbackPos: THREE.Vector3): THREE.Vector3 {
    const useFollow = this._followInitialized && this._followPos.distanceToSquared(fallbackPos) <= 25;
    const bx = useFollow ? this._followPos.x : fallbackPos.x;
    const by = useFollow ? this._followPos.y : fallbackPos.y;
    const bz = useFollow ? this._followPos.z : fallbackPos.z;
    return out.set(bx, by + this._smoothedPivotH, bz);
  }

  /**
   * Copies the exact crosshair ray pivot origin for FPP (eye) or TPP (right-shoulder pivot) into `out`
   * with zero allocations, matching CameraController.update() & computeCenterAimRay() identically.
   */
  public getAimPivotOrigin(
    out: THREE.Vector3,
    fallbackPos: THREE.Vector3,
    yawOverride?: number
  ): THREE.Vector3 {
    const useFollow = this._followInitialized && this._followPos.distanceToSquared(fallbackPos) <= 25;
    const bx = useFollow ? this._followPos.x : fallbackPos.x;
    const by = useFollow ? this._followPos.y : fallbackPos.y;
    const bz = useFollow ? this._followPos.z : fallbackPos.z;
    const y = yawOverride ?? this._yaw;
    const rx = -Math.cos(y);
    const rz = Math.sin(y);
    if (this.mode === 'fps') {
      return out.set(
        fallbackPos.x + rx * this._appliedCoverPeek,
        by + this._smoothedEyeH,
        fallbackPos.z + rz * this._appliedCoverPeek
      );
    }
    const lat = this.currentTpsShoulder + this._appliedCoverPeek;
    return out.set(bx + rx * lat, by + this._smoothedPivotH, bz + rz * lat);
  }

  /**
   * 0..1 intensity for subtle peripheral scope lens HUD vignette (> 0 ONLY when ADSing a magnified optic!).
   */
  public get adsScopeIntensity(): number {
    return this._adsScopeIntensity;
  }

  /**
   * Configures active weapon's true optical ADS FOV targets (degrees) and magnification flag.
   */
  public setAdsTargetFov(fppDeg: number, tppDeg: number, hasMagnifiedOptic?: boolean): void {
    this.adsTargetFovFpp = THREE.MathUtils.clamp(fppDeg, 16, 72);
    this.adsTargetFovTpp = THREE.MathUtils.clamp(tppDeg, 22, 60);
    this.hasMagnifiedOptic = hasMagnifiedOptic !== undefined ? hasMagnifiedOptic : fppDeg <= 36;
  }

  /**
   * Computes uniform optical-zoom look sensitivity factor:
   * `tan(currentFov * PI / 360) / tan(baseFov * PI / 360)` so scoped 2.5x–3.9x aiming feels rock-steady & proportional.
   */
  public getZoomSensitivityScale(): number {
    const baseFov = this.mode === 'fps' ? 75 : 58;
    const currentFov = THREE.MathUtils.clamp(this.perspCamera.fov, 12, baseFov);
    return Math.tan((currentFov * Math.PI) / 360) / Math.tan((baseFov * Math.PI) / 360);
  }

  /**
   * Accumulates player look deltas into targetYaw / targetPitch for critically-damped 34/s smoothing,
   * strictly clamped to active mode pitch bounds (eliminating dead zones above visual clamp).
   */
  public addLookInput(deltaYaw: number, deltaPitch: number, minPitch?: number, maxPitch?: number): void {
    this._targetYaw += deltaYaw;
    const lo = minPitch !== undefined ? Math.max(this.minPitch, minPitch) : this.minPitch;
    const hi = maxPitch !== undefined ? Math.min(this.maxPitch, maxPitch) : this.maxPitch;
    this._targetPitch = THREE.MathUtils.clamp(this._targetPitch + deltaPitch, lo, hi);
  }

  /**
   * Sets target look angles cleanly without bypassing angular smoothing.
   */
  public setTargetAngles(targetYaw: number, targetPitch: number, minPitch?: number, maxPitch?: number): void {
    this._targetYaw = targetYaw;
    const lo = minPitch !== undefined ? Math.max(this.minPitch, minPitch) : this.minPitch;
    const hi = maxPitch !== undefined ? Math.min(this.maxPitch, maxPitch) : this.maxPitch;
    this._targetPitch = THREE.MathUtils.clamp(targetPitch, lo, hi);
  }

  /**
   * Advances critically-damped angular look smoothing (`1 - Math.exp(-34 * dt)` — ~30ms settle, zero micro-jitter!).
   */
  public stepLookSmoothing(dt: number): void {
    this._lookSteppedThisFrame = true;
    if (dt <= 0) return;
    const alpha = 1 - Math.exp(-34 * dt);
    let yawErr = this._targetYaw - this._yaw;
    while (yawErr > Math.PI) yawErr -= Math.PI * 2;
    while (yawErr < -Math.PI) yawErr += Math.PI * 2;
    if (Math.abs(yawErr) < 1e-6) {
      this._yaw = this._targetYaw;
    } else {
      this._yaw += yawErr * alpha;
      this._targetYaw = this._yaw + yawErr * (1 - alpha);
    }

    const pitchErr = this._targetPitch - this._pitch;
    if (Math.abs(pitchErr) < 1e-6) {
      this._pitch = this._targetPitch;
    } else {
      this._pitch += pitchErr * alpha;
    }
  }

  /**
   * Snaps follow-pivot damping immediately to `pos` (or next update's playerPos if omitted) on deploy/teleport/reset.
   */
  public snapFollowPosition(pos?: THREE.Vector3): void {
    if (pos) {
      this._followPos.copy(pos);
      this._followInitialized = true;
    } else {
      this._followInitialized = false;
    }
  }

  /**
   * Returns exact post-collision distance (meters) from the active camera lens to the player target pivot.
   * Used by PlayerController to cleanly hide/fade the actor mesh in tight TPS corridors when `< 0.35m`.
   */
  public getCameraToTargetDist(): number {
    return this._cameraToTargetDist;
  }

  /**
   * Resets transient ADS, recoil spring, slide tilt, stance, shake, and follow-smoothing state cleanly on match reset / deploy.
   */
  public resetTransientState(pos?: THREE.Vector3): void {
    this._adsLerp = 0;
    this._adsScopeIntensity = 0;
    this._recoilSpring.reset();
    this.recoilPitch = 0;
    this.recoilYaw = 0;
    this.recoilRoll = 0;
    this.lookYawVel = 0;
    this.lookPitchVel = 0;
    this._prevYawForVel = this._yaw;
    this._prevPitchForVel = this._pitch;
    this.screenShake = 0;
    this._fovPunch = 0;
    this._cameraRoll = 0;
    this._slideActive = false;
    this._stance = 'stand';
    this._stanceExplicit = false;
    this._targetCoverPeek = 0;
    this._smoothedCoverPeek = 0;
    this._appliedCoverPeek = 0;
    this._rollPhase = 0;
    this._heavySmashRollTimer = 0;
    this._fppWallAvoidBlend = 0;
    this._smoothedPivotH = 1.62;
    this._smoothedEyeH = 1.66;
    this.currentTpsDist = 3.5;
    this.currentTpsShoulder = 0.62;
    this._cameraToTargetDist = 3.5;
    this.fpsViewmodelAnchor.scale.setScalar(1);
    this.snapFollowPosition(pos);
  }

  /**
   * Toggles Deploy/Start showcase mode so FPS viewmodel NEVER renders in front of the turntable camera.
   */
  public setShowcaseMode(active: boolean): void {
    this.showcaseMode = active;
    if (active) {
      this.fpsViewmodelAnchor.visible = false;
      this.fpsViewmodelAnchor.scale.setScalar(1);
      this._adsScopeIntensity = 0;
    } else {
      this.fpsViewmodelAnchor.visible = this.mode === 'fps' && !this.externalCameraActive;
      this._followInitialized = false;
    }
  }

  /**
   * Hands camera control cleanly to an external cinematic director (Story Intro / Chapter Transit / Ending Flyout)
   * without CameraController fighting perspCamera transforms, and restores gameplay mode on exit.
   */
  public setExternalCameraMode(active: boolean): void {
    if (this.externalCameraActive === active) return;
    this.externalCameraActive = active;
    if (active) {
      this.activeCamera = this.perspCamera;
      this.fpsViewmodelAnchor.visible = false;
      this.fpsViewmodelAnchor.scale.setScalar(1);
      this._adsScopeIntensity = 0;
      if (Math.abs(this.perspCamera.near - 0.15) > 0.001) {
        this.perspCamera.near = 0.15;
        this.perspCamera.updateProjectionMatrix();
      }
    } else {
      this._followInitialized = false;
      this.setMode(this.mode);
    }
  }

  public setMode(next: CameraModeId): void {
    const resolved: CameraModeId = (next as string) === 'fps' ? 'fps' : 'tps';
    this.mode = resolved;
    this.activeCamera = this.perspCamera;
    if (this.externalCameraActive) {
      this.fpsViewmodelAnchor.visible = false;
      this.fpsViewmodelAnchor.scale.setScalar(1);
      this._adsScopeIntensity = 0;
      return;
    }
    if (resolved === 'tps') {
      this.perspCamera.fov = 58;
      this.perspCamera.near = 0.15;
      this._fppWallAvoidBlend = 0;
      this.fpsViewmodelAnchor.scale.setScalar(1);
      this._pitch = THREE.MathUtils.clamp(this._pitch, CameraController.TPP_MIN_PITCH, CameraController.TPP_MAX_PITCH);
      this._targetPitch = THREE.MathUtils.clamp(
        this._targetPitch,
        CameraController.TPP_MIN_PITCH,
        CameraController.TPP_MAX_PITCH
      );
    } else {
      this.perspCamera.fov = 75;
      // 0.08m near plane (+ 320m far) gives 2.4x better depth-buffer precision while clearing all FPP viewmodels!
      this.perspCamera.near = 0.08;
    }
    this.perspCamera.updateProjectionMatrix();
    this.fpsViewmodelAnchor.visible = resolved === 'fps' && !this.showcaseMode;
  }

  public cycleMode(): CameraModeId {
    const next: CameraModeId = this.mode === 'tps' ? 'fps' : 'tps';
    this.setMode(next);
    return next;
  }

  public onResize(width: number, height: number): void {
    this.aspect = Math.max(0.5, width / Math.max(1, height));
    this.perspCamera.aspect = this.aspect;
    this.perspCamera.updateProjectionMatrix();
  }

  public addRecoil(amount: number, yawSpread = 0.28): void {
    const a = Math.max(0, amount);
    this._recoilDirToggle = -this._recoilDirToggle;
    const yawKick = this._recoilDirToggle * a * yawSpread * (0.55 + Math.random() * 0.65);
    const rollKick = -yawKick * 0.65;
    this._recoilSpring.kick(a * 0.55, yawKick * 0.35, rollKick * 0.35, a * 11.5, yawKick * 7.0, rollKick * 8.5);
    this.recoilPitch = Math.min(0.24, Math.max(0, this._recoilSpring.x.value));
    this.screenShake = Math.min(0.45, this.screenShake + a * 1.5);
  }

  public addShake(amount: number): void {
    this.screenShake = Math.min(0.65, this.screenShake + amount);
  }

  /**
   * Feeds FootPhaseTracker stride bob & LocomotionKinematics landing compression directly into the camera
   * so FPS head-bob, viewmodel sway, and footsteps stay 100% phase-locked.
   */
  public setStrideBob(bobVert: number, bobLat: number, landingDipY = 0): void {
    this._strideBobVert = bobVert;
    this._strideBobLat = bobLat;
    this._landingDipY = landingDipY;
    this._strideBobExternal = true;
  }

  /**
   * Applies subtle tactical slide FOV boost & banking tilt.
   */
  public setSlideState(isSliding: boolean, tiltSign = 1): void {
    if (isSliding && !this._slideActive) {
      this._fovPunch = Math.max(this._fovPunch, 4.8);
      this._slideTiltSign = tiltSign >= 0 ? 1 : -1;
    }
    this._slideActive = isSliding;
  }

  /**
   * Zero-alloc stance synchronization across all 12 canonical poses:
   * - Lowers eye & pivot heights (`stand: 1.66m`, `crouch: 1.12m`, `slide: 0.84m`, `prone: 0.42m`)
   * - Shifts `±0.34m` laterally during Cover-Lean peek
   * - Adds subtle roll motion during Dodge Roll (`rollPhase` 0..1)
   */
  public setStanceState(
    stance: CameraStance,
    coverPeekOffset = 0,
    rollPhase = 0
  ): void {
    if (stance === 'roll' && this._stance !== 'roll') {
      this._fovPunch = Math.max(this._fovPunch, 3.2);
    }
    this._stance = stance;
    this._stanceExplicit = true;
    this._targetCoverPeek = THREE.MathUtils.clamp(coverPeekOffset, -0.34, 0.34);
    this._rollPhase = THREE.MathUtils.clamp(rollPhase, 0, 1);
  }

  /**
   * Triggers subtle camera roll/FOV punch during Heavy Overhead Smash or melee impacts.
   */
  public triggerMeleeCameraMotion(heavy: boolean): void {
    if (heavy) {
      this._heavySmashRollTimer = 0.28;
      this.addFovPunch(-2.4);
      this.addShake(0.18);
    } else {
      this.addShake(0.06);
    }
  }

  /**
   * Punches subtle camera FOV jolt, dutch tilt, and recoil kick on Armored Brute / Specimen-0 heavy hit stagger!
   */
  public triggerStaggerKick(intensity: number, rollSign?: number): void {
    const k = THREE.MathUtils.clamp(intensity, 0.15, 1.5);
    const sign = rollSign !== undefined ? (rollSign >= 0 ? 1 : -1) : Math.random() > 0.5 ? 1 : -1;
    this._cameraRoll = THREE.MathUtils.clamp(this._cameraRoll + sign * 0.085 * k, -0.14, 0.14);
    this._fovPunch = THREE.MathUtils.clamp(this._fovPunch - 3.6 * k, -6.5, 8.0);
    this._recoilSpring.kick(0.045 * k, sign * 0.018 * k, sign * 0.03 * k, 0.35 * k, 0, 0);
    this.addShake(0.28 * k);
  }

  /**
   * Adds a smooth temporary FOV punch (degrees). Positive widens, negative narrows.
   */
  public addFovPunch(deltaDeg: number): void {
    this._fovPunch = THREE.MathUtils.clamp(this._fovPunch + deltaDeg, -6.5, 8.5);
  }

  public update(
    dt: number,
    playerPos: THREE.Vector3,
    playerYaw: number,
    isAds: boolean,
    _adsFovMult: number,
    crouching: boolean,
    physics: PhysicsWorld,
    moveSpeedRatio: number,
    timeSec: number,
    adsSpeedMultOverride?: number
  ): void {
    // Allow CinematicDirector (Story Intro / Chapter Transit / Ending Flyout) full ownership of perspCamera
    if (this.externalCameraActive) {
      this.fpsViewmodelAnchor.visible = false;
      this._adsScopeIntensity = 0;
      this._lookSteppedThisFrame = false;
      return;
    }

    if (!this._lookSteppedThisFrame) {
      this.stepLookSmoothing(dt);
    }
    this._lookSteppedThisFrame = false;

    const effAdsSpeed = Math.max(0.5, adsSpeedMultOverride ?? this.adsSpeedMultiplier);
    const safeDt = Math.max(0, dt);

    // Track angular look velocity (rad/s) for FPS weapon sway lag (zero alloc)
    if (safeDt > 0.0005) {
      let dyaw = this._yaw - this._prevYawForVel;
      while (dyaw > Math.PI) dyaw -= Math.PI * 2;
      while (dyaw < -Math.PI) dyaw += Math.PI * 2;
      const dpitch = this._pitch - this._prevPitchForVel;
      const velAlpha = 1 - Math.exp(-16 * safeDt);
      this.lookYawVel += (THREE.MathUtils.clamp(dyaw / safeDt, -8, 8) - this.lookYawVel) * velAlpha;
      this.lookPitchVel += (THREE.MathUtils.clamp(dpitch / safeDt, -8, 8) - this.lookPitchVel) * velAlpha;
      this._prevYawForVel = this._yaw;
      this._prevPitchForVel = this._pitch;
    }

    // Critically-damped ADS blend with crisp enter (18/s) and smooth exit (13/s) + S-curve easing
    const adsRate = isAds ? 18 * effAdsSpeed : 13 * effAdsSpeed;
    const adsBlendAlpha = safeDt > 0 ? 1 - Math.exp(-adsRate * safeDt) : 1;
    this._adsLerp += ((isAds ? 1 : 0) - this._adsLerp) * adsBlendAlpha;
    if (isAds && this._adsLerp > 0.999) this._adsLerp = 1;
    else if (!isAds && this._adsLerp < 0.001) this._adsLerp = 0;
    const adsEased = this._adsLerp * this._adsLerp * (3 - 2 * this._adsLerp);

    const scopeTarget =
      this.hasMagnifiedOptic && !this.showcaseMode
        ? THREE.MathUtils.smoothstep(this._adsLerp, 0.2, 0.92) * (this.mode === 'fps' ? 1.0 : 0.6)
        : 0;
    const scopeAlpha = safeDt > 0 ? 1 - Math.exp(-14 * effAdsSpeed * safeDt) : 1;
    this._adsScopeIntensity += (scopeTarget - this._adsScopeIntensity) * scopeAlpha;
    if (this._adsScopeIntensity < 0.002 && scopeTarget === 0) this._adsScopeIntensity = 0;

    // 2nd-order harmonic 3-axis recoil spring + trauma^2 smooth shake decay
    this._recoilSpring.update(safeDt);
    this.recoilPitch = THREE.MathUtils.clamp(this._recoilSpring.x.value, -0.04, 0.24);
    this.recoilYaw = THREE.MathUtils.clamp(this._recoilSpring.y.value, -0.09, 0.09);
    this.recoilRoll = THREE.MathUtils.clamp(this._recoilSpring.z.value, -0.07, 0.07);
    this.screenShake = Math.max(0, this.screenShake - safeDt * 1.45);
    this._heavySmashRollTimer = Math.max(0, this._heavySmashRollTimer - safeDt);

    const effStance: CameraStance = this._stanceExplicit
      ? this._stance
      : this._slideActive
      ? 'slide'
      : crouching
      ? 'crouch'
      : 'stand';

    const peekAlpha = safeDt > 0 ? 1 - Math.exp(-14 * safeDt) : 1;
    this._smoothedCoverPeek += (this._targetCoverPeek - this._smoothedCoverPeek) * peekAlpha;
    if (Math.abs(this._smoothedCoverPeek) < 0.0005 && this._targetCoverPeek === 0) {
      this._smoothedCoverPeek = 0;
    }

    const rollMotion = effStance === 'roll' ? Math.sin(this._rollPhase * Math.PI * 2) * 0.11 : 0;
    const smashMotion =
      this._heavySmashRollTimer > 0
        ? Math.sin((1 - this._heavySmashRollTimer / 0.28) * Math.PI) * 0.045
        : 0;
    const leanRoll = -this._smoothedCoverPeek * 0.14;
    const targetFovPunch =
      effStance === 'slide' && !isAds
        ? 5.2
        : effStance === 'roll' && !isAds
        ? 3.2
        : 0;
    const targetRoll =
      (effStance === 'slide' ? this._slideTiltSign * 0.052 : 0) +
      rollMotion +
      smashMotion +
      leanRoll;

    const punchAlpha = safeDt > 0 ? 1 - Math.exp(-8.5 * safeDt) : 1;
    const rollAlpha = safeDt > 0 ? 1 - Math.exp(-11.5 * safeDt) : 1;
    this._fovPunch += (targetFovPunch - this._fovPunch) * punchAlpha;
    this._cameraRoll += (targetRoll - this._cameraRoll) * rollAlpha;
    if (Math.abs(this._cameraRoll) < 0.0001 && targetRoll === 0) this._cameraRoll = 0;

    // Critically-damped follow pivot (18/s horizontal, 14/s vertical; auto-snaps on teleport > 5m!)
    if (!this._followInitialized || this._followPos.distanceToSquared(playerPos) > 25) {
      this._followPos.copy(playerPos);
      this._followInitialized = true;
    } else if (safeDt > 0) {
      const hAlpha = 1 - Math.exp(-18 * safeDt);
      const vAlpha = 1 - Math.exp(-14 * safeDt);
      this._followPos.x += (playerPos.x - this._followPos.x) * hAlpha;
      this._followPos.z += (playerPos.z - this._followPos.z) * hAlpha;
      this._followPos.y += (playerPos.y - this._followPos.y) * vAlpha;
    }

    let rawPivotH = 1.62;
    let rawEyeH = 1.66;
    if (effStance === 'prone') {
      rawPivotH = 0.54;
      rawEyeH = 0.42;
    } else if (effStance === 'slide') {
      rawPivotH = 0.88;
      rawEyeH = 0.84;
    } else if (effStance === 'roll') {
      const dip = Math.sin(this._rollPhase * Math.PI) * 0.14;
      rawPivotH = 0.92 - dip * 0.5;
      rawEyeH = 0.84 - dip;
    } else if (effStance === 'crouch') {
      rawPivotH = 1.18;
      rawEyeH = 1.12;
    }

    const hPoseAlpha = safeDt > 0 ? 1 - Math.exp(-14 * safeDt) : 1;
    const eyePoseAlpha = safeDt > 0 ? 1 - Math.exp(-16 * safeDt) : 1;
    this._smoothedPivotH += (rawPivotH - this._smoothedPivotH) * hPoseAlpha;
    this._smoothedEyeH += (rawEyeH - this._smoothedEyeH) * eyePoseAlpha;

    // Smooth multi-harmonic trauma^2 camera shake (eliminates jagged frame-by-frame Math.random jitter!)
    const trauma = this.screenShake;
    const traumaSq = trauma * trauma;
    const shakeX =
      traumaSq > 0.0001
        ? (Math.sin(timeSec * 31.0) * 0.65 + Math.sin(timeSec * 57.3 + 1.4) * 0.35) * traumaSq * 0.34
        : 0;
    const shakeY =
      traumaSq > 0.0001
        ? (Math.cos(timeSec * 27.4 + 0.8) * 0.65 + Math.sin(timeSec * 49.1 + 2.7) * 0.35) * traumaSq * 0.34
        : 0;
    const shakeRoll =
      traumaSq > 0.0001 ? Math.sin(timeSec * 37.7 + 0.5) * traumaSq * 0.11 : 0;

    const adsFovAlpha = safeDt > 0 ? 1 - Math.exp(-(isAds ? 24 : 18) * effAdsSpeed * safeDt) : 1;
    this.fpsViewmodelAnchor.visible = this.mode === 'fps' && !this.showcaseMode;

    if (this.mode === 'tps') {
      // Competitive Over-the-Shoulder TPP (58° FOV) with Smoothstep Optical ADS Zoom,
      // Camera-Basis Trauma Shake BEFORE Wall Clamp, Continuous Pole/Pillar Boom Sweep,
      // 0.0m Safe-Distance Floor, and Stance-Aware Floor-Height Pitch Clamp!
      const minCamClearance = effStance === 'stand' ? 0.52 : 0.34;
      const pivotEstY = this._followPos.y + this._smoothedPivotH + this._landingDipY * 0.45;
      const groundEstY = physics.getGroundHeight(this._followPos.x, this._followPos.z);
      const maxFloorSafePitch = Math.asin(
        THREE.MathUtils.clamp(
          (pivotEstY - (groundEstY + minCamClearance)) / Math.max(0.8, this.currentTpsDist),
          -1,
          1
        )
      );
      const effMaxPitch = Math.max(
        CameraController.TPP_MIN_PITCH,
        Math.min(CameraController.TPP_MAX_PITCH, maxFloorSafePitch)
      );
      const effYaw = this._yaw + this.recoilYaw;
      const effPitch = THREE.MathUtils.clamp(
        this._pitch + this.recoilPitch,
        CameraController.TPP_MIN_PITCH,
        effMaxPitch
      );
      this._fwd.set(
        Math.sin(effYaw) * Math.cos(effPitch),
        Math.sin(effPitch),
        Math.cos(effYaw) * Math.cos(effPitch)
      );
      // Camera right vector (facing +Z when yaw=0 -> right is -X so character sits cleanly in lower-left)
      this._right.set(-Math.cos(effYaw), 0, Math.sin(effYaw));
      // Camera-basis up vector (right x forward = +Y when level, orthogonal to forward & right at any pitch)
      this._camUp.crossVectors(this._right, this._fwd).normalize();

      // Step 1: Safe Right-Shoulder Probe + wall-safe Cover-Lean Peek shift (±0.34m)
      this._headOrigin.set(
        this._followPos.x,
        this._followPos.y + this._smoothedPivotH + this._landingDipY * 0.45,
        this._followPos.z
      );

      const desiredShoulder = THREE.MathUtils.lerp(0.62, 0.56, adsEased);
      const shoulderProbeMax = desiredShoulder + 0.38;
      const shoulderHit = physics.raycastStatic(this._headOrigin, this._right, shoulderProbeMax);
      this._probeEnd.copy(this._headOrigin).addScaledVector(this._right, desiredShoulder);
      const shoulderSweepT = physics.sweepCameraBoom(this._headOrigin, this._probeEnd, 0.2);
      const safeShoulder = Math.max(
        0.0,
        Math.min(desiredShoulder, shoulderHit - 0.36, shoulderSweepT * desiredShoulder)
      );

      const pullInAlpha = safeDt > 0 ? 1 - Math.exp(-22 * safeDt) : 1;
      const glideOutAlpha = safeDt > 0 ? 1 - Math.exp(-9 * safeDt) : 1;

      if (safeShoulder < this.currentTpsShoulder) {
        this.currentTpsShoulder += (safeShoulder - this.currentTpsShoulder) * pullInAlpha;
        // Hard instant ceiling so rapid flicks next to containers/poles/walls never penetrate even 1 frame
        this.currentTpsShoulder = Math.min(
          this.currentTpsShoulder,
          Math.max(0.0, Math.min(shoulderHit - 0.24, shoulderSweepT * desiredShoulder))
        );
      } else {
        this.currentTpsShoulder += (safeShoulder - this.currentTpsShoulder) * glideOutAlpha;
      }

      let safePeek = this._smoothedCoverPeek;
      if (Math.abs(safePeek) > 0.005) {
        const peekSign = safePeek >= 0 ? 1 : -1;
        this._probeDir.copy(this._right).multiplyScalar(peekSign);
        this._pivot.set(
          this._headOrigin.x + this._right.x * this.currentTpsShoulder,
          this._headOrigin.y,
          this._headOrigin.z + this._right.z * this.currentTpsShoulder
        );
        const peekProbeMax = Math.abs(safePeek) + 0.3;
        const peekHit = physics.raycastStatic(this._pivot, this._probeDir, peekProbeMax);
        const maxSafePeek = Math.max(0, peekHit - 0.28);
        safePeek = peekSign * Math.min(Math.abs(safePeek), maxSafePeek);
      }
      this._appliedCoverPeek = safePeek;

      const totalLat = this.currentTpsShoulder + this._appliedCoverPeek;
      this._pivot.set(
        this._headOrigin.x + this._right.x * totalLat,
        this._headOrigin.y,
        this._headOrigin.z + this._right.z * totalLat
      );

      // Step 2: Apply Camera-Basis Trauma Shake BEFORE Wall & Pole Collision Clamping
      // so explosions/gunfire shake NEVER pushes the camera back into walls or below the floor!
      const targetDist = THREE.MathUtils.lerp(3.5, 2.4, adsEased);
      this._rayDir.copy(this._fwd).multiplyScalar(-1).normalize();
      this._boomTarget.copy(this._pivot).addScaledVector(this._rayDir, targetDist);
      if (traumaSq > 0.0001) {
        this._boomTarget.addScaledVector(this._right, shakeX);
        this._boomTarget.addScaledVector(this._camUp, shakeY);
      }
      this._shakenDir.subVectors(this._boomTarget, this._pivot);
      const shakenTargetDist = this._shakenDir.length();
      if (shakenTargetDist > 0.001) {
        this._shakenDir.divideScalar(shakenTargetDist);
      } else {
        this._shakenDir.copy(this._rayDir);
      }

      // Step 3: Full Multi-Ray BVH Spring-Arm Probes + Continuous 3D Pole/Pillar OBB Boom Sweep
      const probeMax = shakenTargetDist + 0.36;
      let minWallDist = physics.raycastStatic(this._pivot, this._shakenDir, probeMax);

      // Head-to-desired-camera diagonal probe (catches thin pillars/walls between head & camera!)
      this._probeEnd.copy(this._pivot).addScaledVector(this._shakenDir, probeMax);
      this._probeDir.subVectors(this._probeEnd, this._headOrigin);
      const diagLen = this._probeDir.length();
      if (diagLen > 0.001) {
        this._probeDir.divideScalar(diagLen);
        const d = physics.raycastStatic(this._headOrigin, this._probeDir, diagLen);
        if (d < diagLen) {
          minWallDist = Math.min(minWallDist, (d / diagLen) * probeMax);
        }
      }

      // Right fringe probe (+0.22m camera-right)
      this._probeEnd.copy(this._pivot).addScaledVector(this._shakenDir, probeMax).addScaledVector(this._right, 0.22);
      this._probeDir.subVectors(this._probeEnd, this._pivot);
      const rightLen = this._probeDir.length();
      if (rightLen > 0.001) {
        this._probeDir.divideScalar(rightLen);
        const d = physics.raycastStatic(this._pivot, this._probeDir, rightLen);
        if (d < rightLen) {
          minWallDist = Math.min(minWallDist, d * (probeMax / rightLen));
        }
      }

      // Left fringe probe (-0.22m camera-right)
      this._probeEnd.copy(this._pivot).addScaledVector(this._shakenDir, probeMax).addScaledVector(this._right, -0.22);
      this._probeDir.subVectors(this._probeEnd, this._pivot);
      const leftLen = this._probeDir.length();
      if (leftLen > 0.001) {
        this._probeDir.divideScalar(leftLen);
        const d = physics.raycastStatic(this._pivot, this._probeDir, leftLen);
        if (d < leftLen) {
          minWallDist = Math.min(minWallDist, d * (probeMax / leftLen));
        }
      }

      // Upper ceiling/lintel fringe probe (+0.18m camera-up)
      this._probeEnd.copy(this._pivot).addScaledVector(this._shakenDir, probeMax).addScaledVector(this._camUp, 0.18);
      this._probeDir.subVectors(this._probeEnd, this._pivot);
      const topLen = this._probeDir.length();
      if (topLen > 0.001) {
        this._probeDir.divideScalar(topLen);
        const d = physics.raycastStatic(this._pivot, this._probeDir, topLen);
        if (d < topLen) {
          minWallDist = Math.min(minWallDist, d * (probeMax / topLen));
        }
      }

      // Lower floor/curb fringe probe (-0.18m camera-up)
      this._probeEnd.copy(this._pivot).addScaledVector(this._shakenDir, probeMax).addScaledVector(this._camUp, -0.18);
      this._probeDir.subVectors(this._probeEnd, this._pivot);
      const botLen = this._probeDir.length();
      if (botLen > 0.001) {
        this._probeDir.divideScalar(botLen);
        const d = physics.raycastStatic(this._pivot, this._probeDir, botLen);
        if (d < botLen) {
          minWallDist = Math.min(minWallDist, d * (probeMax / botLen));
        }
      }

      // Continuous 3D sphere-expanded OBB boom sweep against all static poles, pillars, barriers & walls
      this._probeEnd.copy(this._pivot).addScaledVector(this._shakenDir, shakenTargetDist);
      const pivotSweepT = physics.sweepCameraBoom(this._pivot, this._probeEnd, 0.24);
      const headSweepT = physics.sweepCameraBoom(this._headOrigin, this._probeEnd, 0.22);
      const sweepClearDist = Math.min(pivotSweepT, headSweepT) * shakenTargetDist;

      // Collapse safeDist floor all the way down to 0.0 (eliminates corridor wall clipping!)
      const bvhSafeDist =
        minWallDist >= 1.09
          ? Math.max(0.0, Math.min(shakenTargetDist, minWallDist - 0.34))
          : Math.max(0.0, Math.min(shakenTargetDist, minWallDist - 0.22));
      const safeDist = Math.max(0.0, Math.min(bvhSafeDist, sweepClearDist));

      if (safeDist < this.currentTpsDist) {
        this.currentTpsDist += (safeDist - this.currentTpsDist) * pullInAlpha;
        const hardCap = Math.max(0.0, Math.min(minWallDist - 0.18, sweepClearDist));
        this.currentTpsDist = Math.min(this.currentTpsDist, hardCap);
      } else {
        this.currentTpsDist += (safeDist - this.currentTpsDist) * glideOutAlpha;
      }
      if (this.currentTpsDist < 0) this.currentTpsDist = 0;

      const baseFov = THREE.MathUtils.lerp(58, this.adsTargetFovTpp, adsEased);
      const targetFov = THREE.MathUtils.clamp(baseFov + this._fovPunch * (1 - 0.65 * adsEased), 22, 76);
      const targetNear = this.currentTpsDist < 0.45 ? 0.08 : 0.15;
      let projDirty = false;
      if (Math.abs(this.perspCamera.near - targetNear) > 0.001) {
        this.perspCamera.near = targetNear;
        projDirty = true;
      }
      if (Math.abs(this.perspCamera.fov - targetFov) > 0.015) {
        this.perspCamera.fov += (targetFov - this.perspCamera.fov) * adsFovAlpha;
        projDirty = true;
      } else if (this.perspCamera.fov !== targetFov) {
        this.perspCamera.fov = targetFov;
        projDirty = true;
      }
      if (projDirty) this.perspCamera.updateProjectionMatrix();

      // Step 4: Final TPS Position + Floor Height Clamp (analytic ground + downward BVH deck probe)
      this._desiredPos.copy(this._pivot).addScaledVector(this._shakenDir, this.currentTpsDist);

      const analyticGroundY = physics.getGroundHeight(this._desiredPos.x, this._desiredPos.z);
      const downProbeStartY = Math.max(this._desiredPos.y + 0.55, this._pivot.y);
      this._probeOrigin.set(this._desiredPos.x, downProbeStartY, this._desiredPos.z);
      const downMax = Math.max(0.6, downProbeStartY - analyticGroundY + 0.6);
      const downHit = physics.raycastStatic(this._probeOrigin, this._downDir, downMax);
      let bvhFloorY = -Infinity;
      if (downHit < downMax - 0.01) {
        const hitY = downProbeStartY - downHit;
        if (hitY <= this._pivot.y + 0.05) {
          bvhFloorY = hitY;
        }
      }
      const minCamY = Math.max(analyticGroundY, bvhFloorY) + minCamClearance;
      if (this._desiredPos.y < minCamY) {
        this._desiredPos.y = minCamY;
        // If lifting off the floor squeezes into a low ceiling, pull cleanly toward pivot
        if (physics.raycastStatic(this._desiredPos, this._upDir, 0.24) < 0.18) {
          this._desiredPos.lerp(this._pivot, 0.5);
        }
      }

      this.perspCamera.position.copy(this._desiredPos);
      this._cameraToTargetDist = Math.min(
        this.perspCamera.position.distanceTo(this._pivot),
        this.perspCamera.position.distanceTo(this._headOrigin)
      );

      this._lookTarget.copy(this._pivot).addScaledVector(this._fwd, 45);
      this.perspCamera.lookAt(this._lookTarget);
      const tpsTotalRoll = this._cameraRoll * 0.7 + this.recoilRoll * 0.8 + shakeRoll * 0.75;
      if (Math.abs(tpsTotalRoll) > 0.0004) {
        this.perspCamera.rotation.z += tpsTotalRoll;
      }
    } else {
      // First-Person Tactical (75° FOV -> smoothstep true optical scope ADS zoom)
      const baseFov = THREE.MathUtils.lerp(75, this.adsTargetFovFpp, adsEased);
      const targetFov = THREE.MathUtils.clamp(baseFov + this._fovPunch * (1 - 0.75 * adsEased), 18, 86);
      let projDirty = false;
      if (Math.abs(this.perspCamera.near - 0.08) > 0.001) {
        this.perspCamera.near = 0.08;
        projDirty = true;
      }
      if (Math.abs(this.perspCamera.fov - targetFov) > 0.015) {
        this.perspCamera.fov += (targetFov - this.perspCamera.fov) * adsFovAlpha;
        projDirty = true;
      } else if (this.perspCamera.fov !== targetFov) {
        this.perspCamera.fov = targetFov;
        projDirty = true;
      }
      if (projDirty) this.perspCamera.updateProjectionMatrix();

      const effYaw = this._yaw + this.recoilYaw;
      const effPitch = THREE.MathUtils.clamp(this._pitch + this.recoilPitch, -1.25, 1.25);
      const bobScale = 1 - adsEased * 0.96; // Damped <=0.04x in ADS for rock-steady magnified aiming!
      // Lock FPS camera head-bob 100% to FootPhaseTracker when active (falls back gracefully on preview screens)
      const bobY = this._strideBobExternal
        ? this._strideBobVert * 0.032 * bobScale
        : Math.sin(timeSec * 10.5) * 0.032 * moveSpeedRatio * bobScale;
      const bobX = this._strideBobExternal
        ? this._strideBobLat * 0.02 * bobScale
        : Math.cos(timeSec * 5.25) * 0.02 * moveSpeedRatio * bobScale;

      this._fwd.set(
        Math.sin(effYaw) * Math.cos(effPitch),
        Math.sin(effPitch),
        Math.cos(effYaw) * Math.cos(effPitch)
      );
      this._right.set(-Math.cos(effYaw), 0, Math.sin(effYaw));
      this._camUp.crossVectors(this._right, this._fwd).normalize();
      const eyeY = this._followPos.y + this._smoothedEyeH + this._landingDipY * 0.65;
      this._headOrigin.set(playerPos.x, eyeY, playerPos.z);

      let safePeek = this._smoothedCoverPeek;
      if (Math.abs(safePeek) > 0.005) {
        const peekSign = safePeek >= 0 ? 1 : -1;
        this._probeDir.copy(this._right).multiplyScalar(peekSign);
        const peekHit = physics.raycastStatic(this._headOrigin, this._probeDir, Math.abs(safePeek) + 0.24);
        const maxSafePeek = Math.max(0, peekHit - 0.22);
        safePeek = peekSign * Math.min(Math.abs(safePeek), maxSafePeek);
      }
      this._appliedCoverPeek = safePeek;

      // Apply camera-basis trauma shake BEFORE wall & floor collision clamp in FPP too
      this._desiredPos.set(
        playerPos.x + this._right.x * safePeek,
        eyeY + bobY,
        playerPos.z + this._right.z * safePeek
      );
      if (traumaSq > 0.0001) {
        this._desiredPos.addScaledVector(this._right, shakeX * 0.3);
        this._desiredPos.addScaledVector(this._camUp, shakeY * 0.3);
        this._probeDir.subVectors(this._desiredPos, this._headOrigin);
        const shakeLen = this._probeDir.length();
        if (shakeLen > 0.005) {
          this._probeDir.divideScalar(shakeLen);
          const wallHit = physics.raycastStatic(this._headOrigin, this._probeDir, shakeLen + 0.14);
          const safeLen = Math.max(0, Math.min(shakeLen, wallHit - 0.14));
          this._desiredPos.copy(this._headOrigin).addScaledVector(this._probeDir, safeLen);
        }
      }

      const fpsFloorMinY = Math.max(physics.getGroundHeight(this._desiredPos.x, this._desiredPos.z), playerPos.y) + 0.2;
      if (this._desiredPos.y < fpsFloorMinY) {
        this._desiredPos.y = fpsFloorMinY;
      }

      this.perspCamera.position.copy(this._desiredPos);
      this._cameraToTargetDist = 0;

      this._lookTarget.copy(this.perspCamera.position).addScaledVector(this._fwd, 30);
      this.perspCamera.lookAt(this._lookTarget);
      // Keep FPP locomotion camera roll near 0 deg (motion-sickness law) while preserving recoil & impact shake
      const fpsTotalRoll = this._cameraRoll * 0.08 + this.recoilRoll + shakeRoll * 0.65;
      if (Math.abs(fpsTotalRoll) > 0.0004) {
        this.perspCamera.rotation.z += fpsTotalRoll;
      }

      // FPP Procedural Wall Avoidance: short 0.85m forward BVH probe retracts & cants barrel upward near walls (0 alloc)
      _fppWallProbeOrigin.copy(this.perspCamera.position);
      _fppWallProbeDir.copy(this._fwd);
      const wallHitDist = physics ? physics.raycastStatic(_fppWallProbeOrigin, _fppWallProbeDir, 0.85) : 0.85;
      const targetWallAvoid = wallHitDist < 0.85 ? THREE.MathUtils.clamp((0.85 - wallHitDist) / 0.50, 0, 1) : 0;
      const avoidRate = targetWallAvoid > this._fppWallAvoidBlend ? 16 : 10;
      const avoidAlpha = safeDt > 0 ? 1 - Math.exp(-avoidRate * safeDt) : 1;
      this._fppWallAvoidBlend += (targetWallAvoid - this._fppWallAvoidBlend) * avoidAlpha;
      if (this._fppWallAvoidBlend < 0.002 && targetWallAvoid === 0) this._fppWallAvoidBlend = 0;

      // Single-pass inverse-FOV scale compensation (0 extra DC): cancels projection 1/tan(fov/2) distortion
      // while scaling anchor X/Y identically so sightLocalPos remains locked at exact NDC (0.000, 0.000)
      const tanHalfBase = Math.tan((75 * Math.PI) / 360);
      const tanHalfCur = Math.tan((THREE.MathUtils.clamp(this.perspCamera.fov, 18, 86) * Math.PI) / 360);
      const vmFovScale = THREE.MathUtils.clamp(tanHalfCur / tanHalfBase, 0.72, 1.35);

      const wallAvoid = this._fppWallAvoidBlend;
      const wallRetractZ = wallAvoid * THREE.MathUtils.lerp(0.18, 0.10, adsEased);
      const wallCantPitch = wallAvoid * 0.52 * (1 - 0.35 * adsEased);
      const wallTuckX = -0.032 * wallAvoid * (1 - adsEased);

      // Pixel-perfect ADS weapon alignment with smoothstep curve & quadratic hip recoil damping
      const hipWeight = (1 - this._adsLerp) * (1 - this._adsLerp);
      const hipX = this.fpsHipOffset.x + bobX;
      const hipY = this.fpsHipOffset.y + bobY * 0.65;
      const hipZ = this.fpsHipOffset.z + this.recoilPitch * 0.32;
      const adsX = this.fpsAdsOffset.x;
      const adsY = this.fpsAdsOffset.y;
      const adsZ = this.fpsAdsOffset.z + this.recoilPitch * 0.06;

      this.fpsViewmodelAnchor.scale.setScalar(vmFovScale);
      this.fpsViewmodelAnchor.position.set(
        (THREE.MathUtils.lerp(hipX, adsX, adsEased) + wallTuckX) * vmFovScale,
        THREE.MathUtils.lerp(hipY, adsY, adsEased) * vmFovScale,
        THREE.MathUtils.lerp(hipZ, adsZ, adsEased) + wallRetractZ
      );
      this.fpsViewmodelAnchor.rotation.set(
        this.recoilPitch * 0.34 * hipWeight + wallCantPitch,
        Math.PI,
        (this._cameraRoll * 0.45 + this.recoilRoll * 0.6) * hipWeight + 0.14 * wallAvoid
      );
    }
  }

  /**
   * Computes camera-basis ground forward/right vectors for intuitive WASD/Left-Stick movement
   * across both TPP and FPP camera perspectives!
   */
  public getMovementBasis(outForward: THREE.Vector3, outRight: THREE.Vector3): void {
    this.activeCamera.getWorldDirection(outForward);
    outForward.y = 0;
    if (outForward.lengthSq() < 0.001) {
      outForward.set(1, 0, -1);
    }
    outForward.normalize();
    outRight.set(-outForward.z, 0, outForward.x);
  }
}
