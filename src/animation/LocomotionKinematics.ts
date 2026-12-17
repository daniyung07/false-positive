import * as THREE from 'three';
import type { FootSide } from './FootPhaseTracker';
import { Spring1D } from './SecondarySpringSolver';

function wrapAngleRad(a: number): number {
  let r = a;
  while (r > Math.PI) r -= Math.PI * 2;
  while (r < -Math.PI) r += Math.PI * 2;
  return r;
}

/**
 * Zero-allocation AAA character locomotion kinematics controller inspired by AAA motion matching:
 *  - Responsive velocity acceleration & braking inertia (eliminates instant 0 <-> 8.2 m/s snaps)
 *  - Left vs Right foot-phase Run-Stop (`RunStop_L` / `RunStop_R`) with lean-back deceleration pitch,
 *    pelvis brace drop, and boot-scuff trigger
 *  - Turn-in-Place root yaw lag (twists upper body up to ±52° over planted boots, then steps root yaw)
 *  - High-speed turn banking roll (±8°)
 *  - Critically damped landing knee/pelvis/camera compression impulse
 */
export class LocomotionKinematics {
  // Smoothed planar world velocity (m/s)
  public velX = 0;
  public velZ = 0;
  public planarSpeed = 0;
  public sprintBlend = 0;

  // Decoupled visual root yaw for Turn-in-Place (prevents turntable plastic spinning while idle)
  public actorRootYaw = 0;
  /** Upper-body twist relative to actorRootYaw in radians (applied to Spine/Spine2/Neck/Head). */
  public upperBodyYawOffset = 0;
  /** Active Turn-in-Place step direction (-1 = Turn_L, +1 = Turn_R, 0 = none) & progress [0, 1]. */
  public turnStepDir: -1 | 0 | 1 = 0;
  public turnStepTimer = 0;
  public turnStepDuration = 0.28;
  public justTriggeredTurnStep = false;

  // Foot-phase RunStop_L / RunStop_R state
  public runStopTimer = 0;
  public runStopDuration = 0.38;
  public runStopFoot: FootSide = 'L';
  public runStopIntensity = 0;
  /** Signed lean-back deceleration pitch in radians (negative = leaning backward against momentum). */
  public runStopLeanPitch = 0;
  /** Pelvis drop in meters during hard run-stop brace. */
  public runStopPelvisDrop = 0;
  public justTriggeredStopScuff = false;

  // Turn banking & landing compression
  public bankRollRad = 0;
  public readonly landingSpring = new Spring1D(165, 21);
  public justLandedImpact = 0;

  private initialized = false;
  private prevAimYaw = 0;
  private prevPlanarSpeed = 0;
  private wasGrounded = true;
  private peakFallSpeed = 0;

  public reset(initialYaw: number): void {
    this.velX = 0;
    this.velZ = 0;
    this.planarSpeed = 0;
    this.sprintBlend = 0;
    this.actorRootYaw = initialYaw;
    this.upperBodyYawOffset = 0;
    this.turnStepDir = 0;
    this.turnStepTimer = 0;
    this.justTriggeredTurnStep = false;
    this.runStopTimer = 0;
    this.runStopIntensity = 0;
    this.runStopLeanPitch = 0;
    this.runStopPelvisDrop = 0;
    this.justTriggeredStopScuff = false;
    this.bankRollRad = 0;
    this.landingSpring.reset(0);
    this.justLandedImpact = 0;
    this.prevAimYaw = initialYaw;
    this.prevPlanarSpeed = 0;
    this.wasGrounded = true;
    this.peakFallSpeed = 0;
    this.initialized = true;
  }

  /**
   * Computes inertia-smoothed desired world velocity (writing into `this.velX`, `this.velZ`)
   * while keeping player controls razor-responsive (fast start, grounded crisp stop).
   */
  public stepVelocity(
    dt: number,
    targetVx: number,
    targetVz: number,
    grounded: boolean,
    sprinting: boolean,
    leadingFoot: FootSide
  ): void {
    this.justTriggeredStopScuff = false;
    const safeDt = Math.min(0.05, Math.max(0.0001, dt));
    const targetSpeedSq = targetVx * targetVx + targetVz * targetVz;
    const targetSpeed = Math.sqrt(targetSpeedSq);

    // Sprint ramp gives weight to acceleration into full sprint
    const targetSprint = sprinting && targetSpeed > 2.2 ? 1 : 0;
    this.sprintBlend += (targetSprint - this.sprintBlend) * Math.min(1, safeDt * (targetSprint > 0 ? 5.5 : 10));

    // High-responsiveness ground inertia (snappy start 28 m/s², grounded brake 24 m/s², lighter air control)
    const isStopping = targetSpeed < 0.15;
    const isReversing =
      targetSpeed > 0.2 && this.planarSpeed > 0.5 && targetVx * this.velX + targetVz * this.velZ < -0.25;
    const accelRate = !grounded
      ? 10.5
      : isStopping
        ? 24.0
        : isReversing
          ? 34.0
          : 28.0;

    const dvx = targetVx - this.velX;
    const dvz = targetVz - this.velZ;
    const dvLen = Math.hypot(dvx, dvz);
    const maxStep = accelRate * safeDt;
    if (dvLen <= maxStep || dvLen < 1e-4) {
      this.velX = targetVx;
      this.velZ = targetVz;
    } else {
      const s = maxStep / dvLen;
      this.velX += dvx * s;
      this.velZ += dvz * s;
    }

    this.prevPlanarSpeed = this.planarSpeed;
    this.planarSpeed = Math.hypot(this.velX, this.velZ);

    // Trigger Left or Right Foot-Phase Run-Stop when dropping input from brisk run/sprint
    if (grounded && isStopping && this.prevPlanarSpeed > 2.65 && this.runStopTimer <= 0.08) {
      this.runStopFoot = leadingFoot;
      this.runStopIntensity = THREE.MathUtils.clamp((this.prevPlanarSpeed - 2.2) / 4.2, 0.38, 1.0);
      this.runStopDuration = 0.32 + this.runStopIntensity * 0.14;
      this.runStopTimer = this.runStopDuration;
      this.justTriggeredStopScuff = this.runStopIntensity > 0.52;
    } else if (!isStopping && targetSpeed > 1.2) {
      // Player immediately resumed movement — cancel run-stop cleanly
      this.runStopTimer = Math.max(0, this.runStopTimer - safeDt * 4.5);
    }

    // Advance Run-Stop lean-back deceleration envelope
    if (this.runStopTimer > 0) {
      this.runStopTimer = Math.max(0, this.runStopTimer - safeDt);
      const u = 1 - this.runStopTimer / Math.max(0.05, this.runStopDuration);
      // Fast snap into lean-back brake (u=0.22), then subtle forward counter-settle (u=0.78 -> 1.0)
      const brakeCurve =
        u < 0.25
          ? Math.sin((u / 0.25) * Math.PI * 0.5)
          : Math.cos(((u - 0.25) / 0.75) * Math.PI * 0.5) - 0.14 * Math.sin(((u - 0.25) / 0.75) * Math.PI);
      this.runStopLeanPitch = -0.25 * this.runStopIntensity * brakeCurve; // up to ~-14.3° lean-back
      this.runStopPelvisDrop = 0.11 * this.runStopIntensity * Math.sin(u * Math.PI);
    } else {
      this.runStopLeanPitch *= Math.max(0, 1 - safeDt * 14);
      this.runStopPelvisDrop *= Math.max(0, 1 - safeDt * 14);
    }
  }

  /**
   * Updates Turn-in-Place root yaw, turn banking roll, and landing compression spring.
   */
  public stepPosture(
    dt: number,
    aimYaw: number,
    verticalVel: number,
    grounded: boolean,
    isFiringOrAds: boolean,
    allowTurnInPlace: boolean
  ): void {
    const safeDt = Math.min(0.05, Math.max(0.0001, dt));
    if (!this.initialized) {
      this.reset(aimYaw);
    }

    this.justTriggeredTurnStep = false;
    this.justLandedImpact = 0;

    // 1. Landing compression spring detection
    if (!grounded) {
      if (verticalVel < this.peakFallSpeed) {
        this.peakFallSpeed = verticalVel;
      }
    } else if (!this.wasGrounded && this.peakFallSpeed < -2.4) {
      const impact = THREE.MathUtils.clamp((-this.peakFallSpeed - 2.2) / 9.5, 0.22, 1.0);
      this.justLandedImpact = impact;
      this.landingSpring.impulse(-2.2 * impact);
      this.peakFallSpeed = 0;
    } else if (grounded) {
      this.peakFallSpeed = 0;
    }
    this.wasGrounded = grounded;
    this.landingSpring.update(safeDt);

    // 2. Angular velocity for curved-sprint banking lean
    const aimYawDelta = wrapAngleRad(aimYaw - this.prevAimYaw);
    const yawRate = aimYawDelta / safeDt;
    this.prevAimYaw = aimYaw;

    const targetBank =
      grounded && this.planarSpeed > 2.4
        ? THREE.MathUtils.clamp(yawRate * (this.planarSpeed / 7.5) * 0.055, -0.14, 0.14)
        : 0;
    this.bankRollRad += (targetBank - this.bankRollRad) * Math.min(1, safeDt * 8.5);

    // 3. Turn-in-Place root yaw lag while stationary (eliminates plastic turntable spinning!)
    const isStationary = grounded && this.planarSpeed < 0.28;
    const maxTwist = isFiringOrAds ? 0.56 : 0.90; // ±32° ADS / ±51.5° hip idle before stepping feet

    if (!allowTurnInPlace || !isStationary) {
      // Moving or acrobatics: smoothly align visual root to aimYaw
      const delta = wrapAngleRad(aimYaw - this.actorRootYaw);
      this.actorRootYaw = wrapAngleRad(this.actorRootYaw + delta * Math.min(1, safeDt * 16));
      this.upperBodyYawOffset = wrapAngleRad(aimYaw - this.actorRootYaw);
      this.turnStepDir = 0;
      this.turnStepTimer = 0;
      return;
    }

    const deltaYaw = wrapAngleRad(aimYaw - this.actorRootYaw);
    if (this.turnStepTimer <= 0 && Math.abs(deltaYaw) > maxTwist) {
      this.turnStepDir = deltaYaw > 0 ? 1 : -1;
      this.turnStepDuration = 0.28;
      this.turnStepTimer = this.turnStepDuration;
      this.justTriggeredTurnStep = true;
    }

    if (this.turnStepTimer > 0) {
      this.turnStepTimer = Math.max(0, this.turnStepTimer - safeDt);
      const stepDelta = wrapAngleRad(aimYaw - this.actorRootYaw);
      this.actorRootYaw = wrapAngleRad(this.actorRootYaw + stepDelta * Math.min(1, safeDt * 12.5));
      if (this.turnStepTimer <= 0.001) {
        this.turnStepDir = 0;
      }
    }

    // Clamp residual upper-body twist cleanly
    const residual = wrapAngleRad(aimYaw - this.actorRootYaw);
    if (Math.abs(residual) > 1.22) {
      const overflow = residual - Math.sign(residual) * 1.22;
      this.actorRootYaw = wrapAngleRad(this.actorRootYaw + overflow);
      this.upperBodyYawOffset = Math.sign(residual) * 1.22;
    } else {
      this.upperBodyYawOffset = residual;
    }
  }

  /** Normalized foot lift arc [0, 1] during Turn-in-Place shuffle step. */
  public getTurnStepLift(): number {
    if (this.turnStepTimer <= 0 || this.turnStepDuration <= 0) return 0;
    const u = 1 - this.turnStepTimer / this.turnStepDuration;
    return Math.sin(u * Math.PI);
  }
}
