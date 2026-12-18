import * as THREE from 'three';

const LOWER_BODY_SUFFIXES = [
  'Hips',
  'LeftUpLeg',
  'LeftLeg',
  'LeftFoot',
  'LeftToeBase',
  'LeftToe_End',
  'RightUpLeg',
  'RightLeg',
  'RightFoot',
  'RightToeBase',
  'RightToe_End'
] as const;

function isLowerBodyTrack(trackName: string): boolean {
  const dotIdx = trackName.indexOf('.');
  const boneName = dotIdx >= 0 ? trackName.slice(0, dotIdx) : trackName;
  for (let i = 0; i < LOWER_BODY_SUFFIXES.length; i++) {
    if (boneName.endsWith(LOWER_BODY_SUFFIXES[i])) return true;
  }
  return false;
}

export interface SplitClipPair {
  lower: THREE.AnimationClip;
  upper: THREE.AnimationClip;
}

const splitCache = new WeakMap<THREE.AnimationClip, SplitClipPair>();

/**
 * Splits a full-body humanoid AnimationClip ONCE (cached per clip via WeakMap) into:
 *  - `lower`: Hips + legs/feet/toes (drives locomotion blend tree independently)
 *  - `upper`: Spine/Spine1/Spine2/Neck/Head + shoulders/arms/hands/fingers (drives reload/bow/ADS/recoil/hit-react)
 * Zero allocations after first cache hit!
 */
export function getOrSplitHumanClip(clip: THREE.AnimationClip): SplitClipPair {
  const cached = splitCache.get(clip);
  if (cached) return cached;

  const lowerTracks: THREE.KeyframeTrack[] = [];
  const upperTracks: THREE.KeyframeTrack[] = [];
  for (let i = 0; i < clip.tracks.length; i++) {
    const t = clip.tracks[i];
    if (isLowerBodyTrack(t.name)) {
      lowerTracks.push(t);
    } else {
      upperTracks.push(t);
    }
  }

  const pair: SplitClipPair = {
    lower: new THREE.AnimationClip(`${clip.name}__lower`, clip.duration, lowerTracks),
    upper: new THREE.AnimationClip(`${clip.name}__upper`, clip.duration, upperTracks)
  };
  splitCache.set(clip, pair);
  return pair;
}

export type LowerLocoSlot =
  | 'idle'
  | 'walk'
  | 'run'
  | 'sprint'
  | 'crouch_idle'
  | 'crouch_walk'
  | 'runstop_l'
  | 'runstop_r'
  | 'turn_l'
  | 'turn_r'
  | 'vault'
  | 'death';

export type UpperActionSlot =
  | 'none'
  | 'reload'
  | 'bow'
  | 'ads'
  | 'fire_recoil'
  | 'hit_react';

/**
 * Zero-allocation Upper/Lower-Body Layered Animation Controller for human characters.
 *
 * Eliminates the 3 worst AI-slop animation defects:
 *  1. Statue ice-skating during Reload & Bow Draw -> Upper-body layer plays reload/bow while Lower-body keeps walking/running!
 *  2. 80ms `.reset()` stride pops on Idle <-> Walk <-> Run <-> Crouch -> Continuous phase-synced blend tree weights!
 *  3. Hardcoded one-size-fits-all clips -> Natively consumes baked AAA clips (`RunStop_L`, `RunStop_R`, `Turn_L`, `Turn_R`,
 *     `Sprint_Carry`, `ADS_Hold`, `Fire_Recoil`, `Vault`, `HitReact`) when loaded from `anims_aaa_v2.glb`, with seamless
 *     fallback when using `mixamo_anims_shared.glb`!
 */
export class LayeredAnimController {
  private readonly mixer: THREE.AnimationMixer;
  private readonly lowerActions: Partial<Record<LowerLocoSlot, THREE.AnimationAction>> = {};
  private readonly locoUpperActions: Partial<Record<LowerLocoSlot, THREE.AnimationAction>> = {};
  private readonly upperActions: Partial<Record<Exclude<UpperActionSlot, 'none'>, THREE.AnimationAction>> = {};
  private readonly lowerWeights: Record<LowerLocoSlot, number> = {
    idle: 1,
    walk: 0,
    run: 0,
    sprint: 0,
    crouch_idle: 0,
    crouch_walk: 0,
    runstop_l: 0,
    runstop_r: 0,
    turn_l: 0,
    turn_r: 0,
    vault: 0,
    death: 0
  };
  private readonly targetLowerWeights: Record<LowerLocoSlot, number> = {
    idle: 1,
    walk: 0,
    run: 0,
    sprint: 0,
    crouch_idle: 0,
    crouch_walk: 0,
    runstop_l: 0,
    runstop_r: 0,
    turn_l: 0,
    turn_r: 0,
    vault: 0,
    death: 0
  };

  private activeUpperSlot: UpperActionSlot = 'none';
  private upperBlendWeight = 0;
  private oneShotLowerSlot: LowerLocoSlot | null = null;
  private oneShotRemaining = 0;
  private isDead = false;

  // Exposed stride sync info for FootPhaseTracker
  public normalizedLocoPhase = 0;
  public activeStepsPerCycle = 2;
  /** Whether a dedicated baked Upper-Body clip (`anims_aaa_v2.glb`) is active right now. */
  public hasBakedRunStops = false;
  public hasBakedTurns = false;
  public hasBakedSprintCarry = false;
  public hasBakedVault = false;

  private readonly lowerSlots: readonly LowerLocoSlot[] = [
    'idle',
    'walk',
    'run',
    'sprint',
    'crouch_idle',
    'crouch_walk',
    'runstop_l',
    'runstop_r',
    'turn_l',
    'turn_r',
    'vault',
    'death'
  ];

  private readonly continuousLowerSlots: readonly LowerLocoSlot[] = [
    'idle',
    'walk',
    'run',
    'sprint',
    'crouch_idle',
    'crouch_walk'
  ];

  private readonly loopingUpperSlots: readonly Exclude<UpperActionSlot, 'none'>[] = ['bow', 'ads'];

  private readonly upperKeys: readonly Exclude<UpperActionSlot, 'none'>[] = [
    'reload',
    'bow',
    'ads',
    'fire_recoil',
    'hit_react'
  ];

  private readonly legacyActions: THREE.AnimationAction[] = [];

  constructor(
    mixer: THREE.AnimationMixer,
    clips: Partial<Record<LowerLocoSlot, THREE.AnimationClip>>,
    upperClips: Partial<Record<Exclude<UpperActionSlot, 'none'>, THREE.AnimationClip>>,
    legacyActions?: THREE.AnimationAction[]
  ) {
    this.mixer = mixer;

    // Split EVERY locomotion clip into pure lower-body + pure upper-body channels so active upper actions
    // (reload/bow/ADS/recoil) get 100.0% clean bone ownership with 0.0% arm bleed from walk/run/crouch!
    const registerLower = (slot: LowerLocoSlot, clip: THREE.AnimationClip | undefined, loopOnce: boolean) => {
      if (!clip) return;
      const split = getOrSplitHumanClip(clip);
      const lowerClip = split.lower.tracks.length > 0 ? split.lower : clip;
      const act = this.mixer.clipAction(lowerClip);
      act.enabled = true;
      if (loopOnce) {
        act.setLoop(THREE.LoopOnce, 1);
        act.clampWhenFinished = true;
      } else {
        act.setLoop(THREE.LoopRepeat, Infinity);
      }
      act.setEffectiveWeight(slot === 'idle' ? 1 : 0);
      act.play();
      this.lowerActions[slot] = act;

      if (split.upper.tracks.length > 0 && split.lower.tracks.length > 0) {
        const uAct = this.mixer.clipAction(split.upper);
        uAct.enabled = true;
        if (loopOnce) {
          uAct.setLoop(THREE.LoopOnce, 1);
          uAct.clampWhenFinished = true;
        } else {
          uAct.setLoop(THREE.LoopRepeat, Infinity);
        }
        uAct.setEffectiveWeight(slot === 'idle' ? 1 : 0);
        uAct.play();
        this.locoUpperActions[slot] = uAct;
      }
    };

    registerLower('idle', clips.idle, false);
    registerLower('walk', clips.walk, false);
    registerLower('run', clips.run, false);
    registerLower('sprint', clips.sprint, false);
    registerLower('crouch_idle', clips.crouch_idle, false);
    registerLower('crouch_walk', clips.crouch_walk, false);
    registerLower('runstop_l', clips.runstop_l, true);
    registerLower('runstop_r', clips.runstop_r, true);
    registerLower('turn_l', clips.turn_l, true);
    registerLower('turn_r', clips.turn_r, true);
    registerLower('vault', clips.vault, true);
    registerLower('death', clips.death, true);

    this.hasBakedRunStops = Boolean(clips.runstop_l && clips.runstop_r);
    this.hasBakedTurns = Boolean(clips.turn_l && clips.turn_r);
    this.hasBakedSprintCarry = Boolean(clips.sprint);
    this.hasBakedVault = Boolean(clips.vault);

    // Split upper-body overlay clips so they NEVER touch Hips or Legs!
    const upperKeys: readonly Exclude<UpperActionSlot, 'none'>[] = [
      'reload',
      'bow',
      'ads',
      'fire_recoil',
      'hit_react'
    ];
    for (let i = 0; i < upperKeys.length; i++) {
      const k = upperKeys[i];
      const src = upperClips[k];
      if (!src) continue;
      const split = getOrSplitHumanClip(src);
      if (split.upper.tracks.length === 0) continue;
      const act = this.mixer.clipAction(split.upper);
      act.enabled = true;
      const loopOnce = k === 'reload' || k === 'fire_recoil' || k === 'hit_react';
      act.setLoop(loopOnce ? THREE.LoopOnce : THREE.LoopRepeat, loopOnce ? 1 : Infinity);
      act.clampWhenFinished = loopOnce;
      act.setEffectiveWeight(0);
      act.play();
      this.upperActions[k] = act;
    }

    // Track any legacy actor.actions NOT owned by this controller so cutscenes or reset() can NEVER leak a ghost action!
    if (legacyActions && legacyActions.length > 0) {
      const owned = new Set<THREE.AnimationAction>();
      for (let i = 0; i < this.lowerSlots.length; i++) {
        const a = this.lowerActions[this.lowerSlots[i]];
        if (a) owned.add(a);
        const ua = this.locoUpperActions[this.lowerSlots[i]];
        if (ua) owned.add(ua);
      }
      for (let i = 0; i < upperKeys.length; i++) {
        const a = this.upperActions[upperKeys[i]];
        if (a) owned.add(a);
      }
      for (let i = 0; i < legacyActions.length; i++) {
        const leg = legacyActions[i];
        if (leg && !owned.has(leg) && !this.legacyActions.includes(leg)) {
          leg.stop();
          leg.setEffectiveWeight(0);
          this.legacyActions.push(leg);
        }
      }
    }
  }

  public getActiveUpperSlot(): UpperActionSlot {
    return this.activeUpperSlot;
  }

  public triggerDeath(): void {
    if (this.isDead) return;
    this.isDead = true;
    this.oneShotLowerSlot = 'death';
    this.oneShotRemaining = 999;
    this.activeUpperSlot = 'none';
    this.upperBlendWeight = 0;
    const act = this.lowerActions.death;
    if (act) act.reset().play();
    const uAct = this.locoUpperActions.death;
    if (uAct) uAct.reset().play();
  }

  public resumeAll(): void {
    // Silence any legacy actor.actions started externally (e.g. cutscenes)
    for (let i = 0; i < this.legacyActions.length; i++) {
      const leg = this.legacyActions[i];
      leg.stop();
      leg.setEffectiveWeight(0);
    }
    this.oneShotLowerSlot = null;
    this.oneShotRemaining = 0;

    for (let i = 0; i < this.continuousLowerSlots.length; i++) {
      const slot = this.continuousLowerSlots[i];
      const act = this.lowerActions[slot];
      if (act) {
        act.enabled = true;
        if (!act.isRunning()) act.play();
      }
      const uAct = this.locoUpperActions[slot];
      if (uAct) {
        uAct.enabled = true;
        if (!uAct.isRunning()) uAct.play();
      }
    }

    for (let i = 0; i < this.loopingUpperSlots.length; i++) {
      const slot = this.loopingUpperSlots[i];
      const uAct = this.upperActions[slot];
      if (uAct) {
        uAct.enabled = true;
        if (!uAct.isRunning()) uAct.play();
      }
    }
  }

  public revive(): void {
    this.isDead = false;
    this.oneShotLowerSlot = null;
    this.oneShotRemaining = 0;
    this.activeUpperSlot = 'none';
    this.upperBlendWeight = 0;
    this.lowerWeights.death = 0;
    const d = this.lowerActions.death;
    if (d) {
      d.stop();
      d.setEffectiveWeight(0);
    }
    const du = this.locoUpperActions.death;
    if (du) {
      du.stop();
      du.setEffectiveWeight(0);
    }
    this.resumeAll();
  }

  public triggerRunStop(foot: 'L' | 'R'): boolean {
    if (this.isDead) return false;
    const slot: LowerLocoSlot = foot === 'L' ? 'runstop_l' : 'runstop_r';
    const act = this.lowerActions[slot];
    if (!act) return false;
    act.reset().play();
    const uAct = this.locoUpperActions[slot];
    if (uAct) uAct.reset().play();
    this.oneShotLowerSlot = slot;
    this.oneShotRemaining = act.getClip().duration;
    return true;
  }

  public triggerTurnInPlace(dir: -1 | 1): boolean {
    if (this.isDead) return false;
    const slot: LowerLocoSlot = dir < 0 ? 'turn_l' : 'turn_r';
    const act = this.lowerActions[slot];
    if (!act) return false;
    act.reset().play();
    const uAct = this.locoUpperActions[slot];
    if (uAct) uAct.reset().play();
    this.oneShotLowerSlot = slot;
    this.oneShotRemaining = act.getClip().duration;
    return true;
  }

  public triggerVault(): boolean {
    if (this.isDead) return false;
    const act = this.lowerActions.vault;
    if (!act) return false;
    act.reset().play();
    const uAct = this.locoUpperActions.vault;
    if (uAct) uAct.reset().play();
    this.oneShotLowerSlot = 'vault';
    this.oneShotRemaining = act.getClip().duration;
    return true;
  }

  public triggerUpperOneShot(slot: 'reload' | 'fire_recoil' | 'hit_react', timeScale = 1): boolean {
    if (this.isDead) return false;
    const act = this.upperActions[slot];
    if (!act) return false;
    act.reset();
    act.timeScale = timeScale;
    act.play();
    this.activeUpperSlot = slot;
    return true;
  }

  /**
   * Drives continuous phase-synced lower-body locomotion blending + independent upper-body action overlay.
   * Zero allocations per frame!
   */
  public update(
    dt: number,
    planarSpeed: number,
    crouched: boolean,
    sprinting: boolean,
    backpedaling: boolean,
    reloading: boolean,
    bowDrawWeight: number,
    adsWeight: number,
    isVaulting: boolean
  ): void {
    const safeDt = Math.min(0.05, Math.max(0.0001, dt));

    // Guarantee exclusive mixer ownership: silence any legacy actor.actions started externally (e.g. cutscenes/reset)
    for (let i = 0; i < this.legacyActions.length; i++) {
      const leg = this.legacyActions[i];
      if (leg.isRunning() || leg.getEffectiveWeight() > 0) {
        leg.stop();
        leg.setEffectiveWeight(0);
      }
    }

    // Reset target lower weights
    for (let i = 0; i < this.lowerSlots.length; i++) {
      this.targetLowerWeights[this.lowerSlots[i]] = 0;
    }

    if (this.isDead) {
      this.targetLowerWeights.death = 1;
    } else {
      // Cancel RunStop/Turn one-shot immediately if player resumes brisk locomotion
      if (
        this.oneShotLowerSlot &&
        this.oneShotLowerSlot !== 'vault' &&
        planarSpeed > 1.35
      ) {
        this.oneShotLowerSlot = null;
        this.oneShotRemaining = 0;
      }

      if (this.oneShotLowerSlot) {
        this.oneShotRemaining -= safeDt;
        if (this.oneShotRemaining <= 0.04 || (this.oneShotLowerSlot === 'vault' && !isVaulting)) {
          this.oneShotLowerSlot = null;
        }
      }

      if (this.oneShotLowerSlot && this.lowerActions[this.oneShotLowerSlot]) {
        this.targetLowerWeights[this.oneShotLowerSlot] = 1;
      } else if (crouched) {
        const moveW = THREE.MathUtils.clamp((planarSpeed - 0.14) / 1.45, 0, 1);
        this.targetLowerWeights.crouch_idle = 1 - moveW;
        this.targetLowerWeights.crouch_walk = moveW;
      } else {
        // Continuous 4-point standing blend tree: Idle (0) -> Walk (1.6 m/s) -> Run (4.2 m/s) -> SprintCarry (6.5+ m/s)
        const walkPeak = 1.65;
        const runPeak = 4.35;
        const sprintPeak = 6.8;
        if (planarSpeed <= 0.14) {
          this.targetLowerWeights.idle = 1;
        } else if (planarSpeed < walkPeak) {
          const t = (planarSpeed - 0.14) / (walkPeak - 0.14);
          this.targetLowerWeights.idle = 1 - t;
          this.targetLowerWeights.walk = t;
        } else if (planarSpeed < runPeak) {
          const t = (planarSpeed - walkPeak) / (runPeak - walkPeak);
          this.targetLowerWeights.walk = 1 - t;
          this.targetLowerWeights.run = t;
        } else if (sprinting && this.hasBakedSprintCarry && !backpedaling) {
          const t = THREE.MathUtils.clamp((planarSpeed - runPeak) / (sprintPeak - runPeak), 0, 1);
          this.targetLowerWeights.run = 1 - t;
          this.targetLowerWeights.sprint = t;
        } else {
          this.targetLowerWeights.run = 1;
        }
      }
    }

    // Smoothly blend lower-body action weights (zero 80ms snaps!)
    const blendRate = this.isDead ? 14 : 11.5;
    const alpha = Math.min(1, safeDt * blendRate);
    const dirSign = backpedaling ? -1 : 1;

    // Stride-true timeScale matched to actual clip natural ground velocities (no foot-sliding!)
    const walkAct = this.lowerActions.walk;
    const runAct = this.lowerActions.run;
    const sprintAct = this.lowerActions.sprint;
    const crouchWalkAct = this.lowerActions.crouch_walk;

    // Keep Walk (2 strides/clip on Mixamo, or 1 stride on v2) & Run (1 stride/clip) phase-locked during transitions!
    const walkClipDur = walkAct ? walkAct.getClip().duration : 1.417;
    const walkHasTwoStrides = walkClipDur > 1.25; // Mixamo Human_Walk = 1.417s (4 steps), v2 Walk = 1.10s (2 steps)
    const walkRefSpeed = walkHasTwoStrides ? 1.62 : 1.55;
    const runRefSpeed = 3.25;
    const sprintRefSpeed = 5.65;
    const crouchRefSpeed = 1.35;

    if (walkAct) {
      walkAct.timeScale = dirSign * THREE.MathUtils.clamp(planarSpeed / walkRefSpeed, 0.55, 1.95);
      if (this.locoUpperActions.walk) this.locoUpperActions.walk.timeScale = walkAct.timeScale;
    }
    if (runAct) {
      runAct.timeScale = dirSign * THREE.MathUtils.clamp(planarSpeed / runRefSpeed, 0.65, 1.85);
      if (this.locoUpperActions.run) this.locoUpperActions.run.timeScale = runAct.timeScale;
    }
    if (sprintAct) {
      sprintAct.timeScale = THREE.MathUtils.clamp(planarSpeed / sprintRefSpeed, 0.8, 1.55);
      if (this.locoUpperActions.sprint) this.locoUpperActions.sprint.timeScale = sprintAct.timeScale;
    }
    if (crouchWalkAct) {
      crouchWalkAct.timeScale = dirSign * THREE.MathUtils.clamp(planarSpeed / crouchRefSpeed, 0.5, 1.85);
      if (this.locoUpperActions.crouch_walk) this.locoUpperActions.crouch_walk.timeScale = crouchWalkAct.timeScale;
    }

    // Phase-synchronize walk and run whenever both have weight > 0.05 so legs NEVER scissors-pop during crossfade!
    if (walkAct && runAct && this.lowerWeights.walk > 0.05 && this.lowerWeights.run > 0.05) {
      const rDur = runAct.getClip().duration;
      const wDur = walkAct.getClip().duration;
      if (rDur > 0.05 && wDur > 0.05) {
        const runNorm = ((runAct.time % rDur) + rDur) % rDur / rDur;
        const walkStrideDur = walkHasTwoStrides ? wDur * 0.5 : wDur;
        const walkNorm = ((walkAct.time % walkStrideDur) + walkStrideDur) % walkStrideDur / walkStrideDur;
        let phaseErr = runNorm - walkNorm;
        if (phaseErr > 0.5) phaseErr -= 1;
        if (phaseErr < -0.5) phaseErr += 1;
        if (this.lowerWeights.run >= this.lowerWeights.walk) {
          walkAct.time = (walkAct.time + phaseErr * walkStrideDur * Math.min(1, safeDt * 10) + wDur) % wDur;
          if (this.locoUpperActions.walk) this.locoUpperActions.walk.time = walkAct.time;
        } else {
          runAct.time = (runAct.time - phaseErr * rDur * Math.min(1, safeDt * 10) + rDur) % rDur;
          if (this.locoUpperActions.run) this.locoUpperActions.run.time = runAct.time;
        }
      }
    }

    // Upper-body overlay arbitration FIRST so we know exact upperBlendWeight before applying locoUpperActions!
    let desiredUpper: UpperActionSlot = 'none';
    if (!this.isDead) {
      if (reloading && this.upperActions.reload) {
        desiredUpper = 'reload';
      } else if (bowDrawWeight > 0.02 && this.upperActions.bow) {
        desiredUpper = 'bow';
      } else if (
        (this.activeUpperSlot === 'hit_react' || this.activeUpperSlot === 'fire_recoil') &&
        this.upperActions[this.activeUpperSlot]
      ) {
        const ua = this.upperActions[this.activeUpperSlot]!;
        if (ua.time < ua.getClip().duration - 0.02) {
          desiredUpper = this.activeUpperSlot;
        }
      }
      if (desiredUpper === 'none' && adsWeight > 0.15 && this.upperActions.ads) {
        desiredUpper = 'ads';
      }
    }

    if (desiredUpper === 'reload' && this.activeUpperSlot !== 'reload' && this.upperActions.reload) {
      this.upperActions.reload.reset().play();
    }
    this.activeUpperSlot = desiredUpper;

    const targetUpperBlend =
      desiredUpper === 'none'
        ? 0
        : desiredUpper === 'bow'
          ? THREE.MathUtils.clamp(bowDrawWeight, 0.25, 1)
          : desiredUpper === 'ads'
            ? THREE.MathUtils.clamp(adsWeight, 0, 1)
            : 1;
    this.upperBlendWeight += (targetUpperBlend - this.upperBlendWeight) * Math.min(1, safeDt * 14);
    const locoUpperMask = Math.max(0, 1 - this.upperBlendWeight);

    // Apply smoothed weights to pure lower-body + masked locomotion upper-body actions (0.0% arm bleed!)
    for (let i = 0; i < this.lowerSlots.length; i++) {
      const slot = this.lowerSlots[i];
      const cur = this.lowerWeights[slot];
      const tgt = this.targetLowerWeights[slot];
      const next = cur + (tgt - cur) * alpha;
      const cleaned = next < 0.004 && tgt === 0 ? 0 : next;
      this.lowerWeights[slot] = cleaned;
      const act = this.lowerActions[slot];
      if (act) {
        if (cleaned > 0 && !act.isRunning()) {
          act.enabled = true;
          act.play();
        }
        act.setEffectiveWeight(cleaned);
      }
      const uAct = this.locoUpperActions[slot];
      if (uAct) {
        const uWeight = cleaned * locoUpperMask;
        if (uWeight > 0 && !uAct.isRunning()) {
          uAct.enabled = true;
          uAct.play();
        }
        uAct.setEffectiveWeight(uWeight);
        if (act) uAct.time = act.time;
      }
    }

    // Track dominant locomotion clip phase for FootPhaseTracker
    let domAct: THREE.AnimationAction | undefined = undefined;
    let domSteps = 2;
    if (this.lowerWeights.sprint > 0.45 && sprintAct) {
      domAct = sprintAct;
      domSteps = 2;
    } else if (this.lowerWeights.run >= this.lowerWeights.walk && this.lowerWeights.run > 0.25 && runAct) {
      domAct = runAct;
      domSteps = 2;
    } else if (this.lowerWeights.walk > 0.25 && walkAct) {
      domAct = walkAct;
      domSteps = walkHasTwoStrides ? 4 : 2;
    } else if (this.lowerWeights.crouch_walk > 0.25 && crouchWalkAct) {
      domAct = crouchWalkAct;
      domSteps = 2;
    }

    if (domAct) {
      const dur = domAct.getClip().duration;
      if (dur > 0.05) {
        const norm = ((domAct.time % dur) + dur) % dur / dur;
        this.normalizedLocoPhase = norm;
        this.activeStepsPerCycle = domSteps;
      }
    }

    // Scrub bow draw pose smoothly on upper-body ONLY while legs remain 100% mobile!
    if (desiredUpper === 'bow' && this.upperActions.bow) {
      const bowAct = this.upperActions.bow;
      bowAct.timeScale = 0;
      bowAct.time = THREE.MathUtils.clamp(bowDrawWeight, 0, 1) * bowAct.getClip().duration * 0.62;
    }

    // Apply upper-body overlay weights cleanly (100% authority since locoUpperMask = 1 - upperBlendWeight!)
    for (let i = 0; i < this.upperKeys.length; i++) {
      const k = this.upperKeys[i];
      const act = this.upperActions[k];
      if (!act) continue;
      const w = k === desiredUpper ? this.upperBlendWeight : 0;
      if (w > 0 && !act.isRunning()) {
        act.enabled = true;
        act.play();
      }
      act.setEffectiveWeight(w);
    }
  }
}
