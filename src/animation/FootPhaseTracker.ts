/**
 * Zero-allocation stride & foot-contact phase tracker.
 * Tracks exact Left/Right stance windows across Walk, Run, Sprint, and CrouchWalk cycles so:
 *  - Footstep SFX triggers on real boot-to-ground impact (never desynced timers)
 *  - FPS/TPS camera head-bob & viewmodel figure-8 sway stay 100% phase-locked to stride
 *  - RunStop_L vs RunStop_R knows which boot is currently forward/planted at braking onset
 *  - Ground Foot IK receives accurate per-foot plant weights
 */
export type FootSide = 'L' | 'R';

export class FootPhaseTracker {
  /** Normalized stride cycle phase in [0, 1): 0.0 = R strike, 0.5 = L strike. */
  public phase = 0;
  /** Weight in [0, 1] indicating Left boot contact with the ground. */
  public leftFootPlantWeight = 1;
  /** Weight in [0, 1] indicating Right boot contact with the ground. */
  public rightFootPlantWeight = 1;
  /** Which boot is currently leading forward (feeds RunStop_L / RunStop_R). */
  public leadingFoot: FootSide = 'L';
  /** Edge-triggered event: non-null on the exact frame a foot strikes the ground. */
  public justPlantedFoot: FootSide | null = null;
  /** Vertical stride bob wave in [-1, 1] (peaks twice per full L+R stride). */
  public bobVertical = 0;
  /** Lateral stride sway wave in [-1, 1] (shifts left on L stance, right on R stance). */
  public bobLateral = 0;
  /** Smoothed locomotion cadence amplitude [0, 1] for blending bob cleanly to zero at idle. */
  public cadenceWeight = 0;

  private prevLeftPlanted = true;
  private prevRightPlanted = true;
  private stepCooldown = 0;

  public reset(): void {
    this.phase = 0;
    this.leftFootPlantWeight = 1;
    this.rightFootPlantWeight = 1;
    this.leadingFoot = 'L';
    this.justPlantedFoot = null;
    this.bobVertical = 0;
    this.bobLateral = 0;
    this.cadenceWeight = 0;
    this.prevLeftPlanted = true;
    this.prevRightPlanted = true;
    this.stepCooldown = 0;
  }

  /**
   * Advances foot phase from actual planar speed and clip state.
   * `normalizedClipPhase` (optional) synchronizes directly to the active AnimationAction's normalized time.
   */
  public update(
    dt: number,
    planarSpeed: number,
    grounded: boolean,
    crouched: boolean,
    sprinting: boolean,
    backpedaling: boolean,
    normalizedClipPhase?: number,
    stepsPerClipCycle = 2
  ): void {
    this.justPlantedFoot = null;
    this.stepCooldown = Math.max(0, this.stepCooldown - dt);

    const moving = grounded && planarSpeed > 0.22;
    const targetCadence = moving ? Math.min(1, planarSpeed / (crouched ? 2.4 : 4.2)) : 0;
    const smoothRate = moving ? 12 : 10;
    this.cadenceWeight += (targetCadence - this.cadenceWeight) * Math.min(1, dt * smoothRate);

    if (!grounded) {
      this.leftFootPlantWeight = 0;
      this.rightFootPlantWeight = 0;
      this.bobVertical *= Math.max(0, 1 - dt * 10);
      this.bobLateral *= Math.max(0, 1 - dt * 10);
      return;
    }

    if (!moving) {
      // Both feet smoothly plant at idle
      this.leftFootPlantWeight += (1 - this.leftFootPlantWeight) * Math.min(1, dt * 14);
      this.rightFootPlantWeight += (1 - this.rightFootPlantWeight) * Math.min(1, dt * 14);
      this.bobVertical *= Math.max(0, 1 - dt * 12);
      this.bobLateral *= Math.max(0, 1 - dt * 12);
      this.prevLeftPlanted = true;
      this.prevRightPlanted = true;
      return;
    }

    if (normalizedClipPhase !== undefined && Number.isFinite(normalizedClipPhase)) {
      // Fold multi-stride clips (e.g. Human_Walk with 4 steps / 2 strides) into 1 canonical L+R stride [0, 1)
      const strideCount = Math.max(1, stepsPerClipCycle * 0.5);
      const raw = (normalizedClipPhase * strideCount) % 1;
      this.phase = raw < 0 ? raw + 1 : raw;
    } else {
      // Stride length calibrated to realistic human gait (crouch 1.3m, walk 1.55m, run/sprint 2.35m)
      const strideLengthM = crouched ? 1.32 : sprinting ? 2.45 : 1.75;
      const cyclesPerSec = Math.max(0.45, Math.min(2.65, planarSpeed / strideLengthM));
      const dir = backpedaling ? -1 : 1;
      this.phase = (this.phase + dt * cyclesPerSec * dir) % 1;
      if (this.phase < 0) this.phase += 1;
    }

    // Right stance occupies [0.00, 0.48], Left stance occupies [0.50, 0.98]
    // Smooth trapezoid contact weights so Foot IK blends cleanly without pops
    this.rightFootPlantWeight = stanceWindowWeight(this.phase, 0.0, 0.46, 0.08);
    this.leftFootPlantWeight = stanceWindowWeight(this.phase, 0.5, 0.96, 0.08);

    // Which foot is forward right now?
    // During [0.00, 0.50) Right foot strikes & supports forward; during [0.50, 1.00) Left foot leads forward.
    this.leadingFoot = this.phase < 0.5 ? 'R' : 'L';

    const leftNow = this.leftFootPlantWeight > 0.72;
    const rightNow = this.rightFootPlantWeight > 0.72;

    if (this.stepCooldown <= 0) {
      if (leftNow && !this.prevLeftPlanted) {
        this.justPlantedFoot = 'L';
        this.stepCooldown = sprinting ? 0.18 : 0.24;
      } else if (rightNow && !this.prevRightPlanted) {
        this.justPlantedFoot = 'R';
        this.stepCooldown = sprinting ? 0.18 : 0.24;
      }
    }
    this.prevLeftPlanted = leftNow;
    this.prevRightPlanted = rightNow;

    const tau = this.phase * Math.PI * 2;
    // Double-frequency vertical bob (lowest at foot impact, highest at mid-stance)
    this.bobVertical = -Math.cos(tau * 2) * this.cadenceWeight;
    // Single-frequency lateral weight transfer (right on R stance, left on L stance)
    this.bobLateral = Math.sin(tau) * this.cadenceWeight;
  }
}

function stanceWindowWeight(phase: number, start: number, end: number, feather: number): number {
  // Handle wrap-around cleanly around 0/1
  const p = phase < 0 ? phase + 1 : phase >= 1 ? phase - 1 : phase;
  if (p >= start && p <= end) {
    const inRamp = Math.min(1, (p - start) / Math.max(1e-4, feather));
    const outRamp = Math.min(1, (end - p) / Math.max(1e-4, feather));
    return Math.min(inRamp, outRamp);
  }
  return 0;
}
