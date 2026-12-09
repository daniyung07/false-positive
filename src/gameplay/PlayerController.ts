import * as THREE from 'three';
import { getSurvivorById, type SurvivorId, type SurvivorProfile } from '../config/characters';
import { getEnemyHitboxByName } from '../config/enemies';
import { computeFalloffMultiplier, WEAPONS, type WeaponId, type WeaponSpec } from '../config/weapons';
import type { AssetLoader, RiggedActorInstance } from '../engine/AssetLoader';
import type { AudioManager, FootstepSurface } from '../engine/AudioManager';
import type { VFXPool } from '../engine/ObjectPool';
import type { PhysicsWorld, StaticRaycastHit, VaultCheckResult } from '../engine/PhysicsWorld';
import type { UnifiedInput } from '../input/UnifiedInput';
import type { ArenaData, DestructibleProp } from '../world/ArenaTypes';
import type { CameraController } from './CameraController';
import type { CombatActor, FactionMatrix } from './FactionMatrix';
import {
  buildDetailedFpsViewmodel,
  getSurvivorFpsAppearance,
  type FpsWeaponRig
} from './ViewmodelBuilder';

export interface WeaponRuntimeState {
  id: WeaponId;
  mag: number;
  reserve: number;
}

export interface DamageMarker {
  active: boolean;
  worldX: number;
  worldZ: number;
  age: number;
  duration: number;
  kind: 'bullet' | 'acid' | 'blast';
}

export type HitMarkerKind = 'none' | 'body' | 'head' | 'kill' | 'headkill' | 'shield';
export type AimAssistLevel = 'off' | 'standard' | 'strong';
type SurvivorAnimKey = 'idle' | 'walk' | 'run' | 'crouch' | 'reload' | 'bow' | 'death';

type ExtendedInputState = UnifiedInput['state'] & {
  selectSlot0JustPressed?: boolean;
  selectSlot1JustPressed?: boolean;
  hipFirePressed?: boolean;
  firePressed?: boolean;
  slideJustPressed?: boolean;
};

type RiggedWithPlayAction = RiggedActorInstance & {
  playAction?: (name: string, fadeSec?: number, loopOnce?: boolean) => boolean;
};

export class PlayerController {
  public profile: SurvivorProfile;
  public position = new THREE.Vector3(-62, 0, 0);
  public forward = new THREE.Vector3(1, 0, 0);
  public yaw = Math.PI / 2; // Facing East (+X) down Sector 7 switchyard
  public hp = 110;
  public maxHp = 110;
  public armor = 40;
  public maxArmor = 40;
  public stamina = 130;
  public maxStamina = 130;
  public antigenMeter = 18; // Symbiosis Surge immunity meter (0..100)
  public alive = true;

  public flares = 3;
  public medkits = 2;
  public flashlightOn = false;
  public nvgActive = false;
  public tacticalPulseTimer = 0;
  public steadyBreathTimer = 0;
  public biochemSurgeTimer = 0;
  public perkCooldown = 0;

  public weapons: [WeaponRuntimeState, WeaponRuntimeState];
  public activeSlot: 0 | 1 = 0;
  public reloadTimer = 0;
  public fireCooldown = 0;
  public meleeCooldown = 0;

  // AAA Mobile & Gamepad Aim Comfort settings (never interferes with desktop mouse!)
  public aimAssistLevel: AimAssistLevel = 'standard';
  /** COD Mobile 1-Tap ADS Fire: default true on touch, false on desktop KBM */
  public oneTapAdsFire: boolean;
  /** Effective ADS state this frame (explicit ADS OR active 1-Tap ADS Fire) */
  public isAdsActive = false;

  // Authoritative hitmarker & kill-confirm / shield-ricochet telemetry for HUD
  public hitMarkerTimer = 0;
  public hitMarkerHeadshot = false;
  public lastHitKind: HitMarkerKind = 'none';
  public lastHitTime = 0;

  // Multi-Threat 360° Halo Damage Radar (zero-allocation 4-slot ring buffer!)
  public readonly damageMarkers: DamageMarker[] = [
    { active: false, worldX: 0, worldZ: 0, age: 0, duration: 1.35, kind: 'bullet' },
    { active: false, worldX: 0, worldZ: 0, age: 0, duration: 1.35, kind: 'bullet' },
    { active: false, worldX: 0, worldZ: 0, age: 0, duration: 1.35, kind: 'bullet' },
    { active: false, worldX: 0, worldZ: 0, age: 0, duration: 1.35, kind: 'bullet' }
  ];
  private damageMarkerCursor = 0;

  // Legacy single-threat directional damage fields (preserved for backward compatibility)
  public readonly lastDamageWorldPos = new THREE.Vector3();
  public lastDamageTime = 0;
  public lastDamageTimer = 0;
  public damageFlash = 0;
  public bioScannerFlash = 0;

  // Leo "Ghost" Compound Bow draw-charge telemetry (0..1)
  public bowCharge = 0;

  public actor: CombatActor;
  public rigged: RiggedActorInstance | null = null;
  public flashlight: THREE.SpotLight;

  private scene: THREE.Scene;
  private assets: AssetLoader;
  private audio: AudioManager;
  private vfx: VFXPool;
  private factions: FactionMatrix;
  private cameraCtrl: CameraController;
  private activeArena: ArenaData | null = null;

  private activeWeaponWorldModel: THREE.Group | null = null;
  private activeWeaponFpsRig: FpsWeaponRig | null = null;
  private currentAnim = 'idle';
  private deathAnimPlayed = false;
  private verticalVel = 0;
  private grounded = true;
  private slideTimer = 0;
  private _slideTiltSign = 1;
  private prevCrouch = false;
  private wasSprinting = false;
  private airborneSprintCarry = false;
  private sprintLandingGraceTimer = 0;
  private readonly _slideDir = new THREE.Vector3();

  // Smooth vault & slide body posture telemetry (prevents upright running during slide/vault!)
  private vaultTimer = 0;
  private visualPitchLean = 0;
  private visualRollLean = 0;
  private visualDropY = 0;
  private readonly _vaultInfo: VaultCheckResult = {
    vaulting: false,
    vaultHeight: 0,
    barrierTopY: 0,
    progress: 0,
    colliderIndex: -1
  };

  // 1-Tap ADS Fire & Smooth Vertical Recoil Recovery state
  private oneTapAdsExplicit = false;
  private oneTapAdsReleaseTimer = 0;
  private pendingRecoilPitch = 0;
  private recoilRecoveryDelay = 0;

  // Discrete acid hazard tick timer (fixes 60 Hz acid spam -> 0.35s cadence!)
  private acidTickTimer = 0.1;

  // Player stagger, movement slow & smooth knockback state
  private staggerSlowTimer = 0;
  private staggerSlowMult = 1.0;
  private staggerKickCooldown = 0;
  private readonly _knockVel = new THREE.Vector3();

  // Compound Bow draw-charge state
  private bowDrawing = false;
  private bowFullHoldTimer = 0;
  private bowDrawAudioPlayed = false;

  // Stride-synced tactical footstep state
  private footstepTimer = 0.15;

  // Competitive shooter center-crosshair feedback
  public aimingAtEnemy = false;
  public crosshairSpread = 0;

  /** True ONLY when the center crosshair ray genuinely intersects an enemy's honest visual hitbox */
  public get targetInCrosshair(): boolean {
    return this.aimingAtEnemy;
  }

  /** True when the active weapon's combined mag + reserve drops below 25% of its max capacity */
  public get isLowAmmo(): boolean {
    const w = this.weapons[this.activeSlot];
    const spec = WEAPONS[w.id];
    const maxTotal = spec.magSize + spec.maxReserve;
    if (maxTotal <= 0) return false;
    return (w.mag + w.reserve) / maxTotal < 0.25;
  }

  public get dead(): boolean {
    return !this.alive;
  }

  public get isSliding(): boolean {
    return this.slideTimer > 0;
  }

  public get isSprinting(): boolean {
    return this.wasSprinting && this.alive;
  }

  public get fpsWeaponRig(): FpsWeaponRig | null {
    return this.activeWeaponFpsRig;
  }

  public get adsScopeIntensity(): number {
    return this.cameraCtrl.adsScopeIntensity;
  }

  public get hasRecentDamage(): boolean {
    return this.lastDamageTimer > 0;
  }

  public get elenaNvgActive(): boolean {
    return this.nvgActive;
  }

  public set elenaNvgActive(enabled: boolean) {
    this.setNvgActive(enabled);
  }

  public get scannerLockDelayMult(): number {
    return this.profile.scannerLockDelayMult;
  }

  public get isStaggered(): boolean {
    return this.staggerSlowTimer > 0;
  }

  // Zero-allocation scratch vectors & raycast hit buffer
  private readonly _moveFwd = new THREE.Vector3();
  private readonly _moveRight = new THREE.Vector3();
  private readonly _moveDir = new THREE.Vector3();
  private readonly _aimOrigin = new THREE.Vector3();
  private readonly _aimDir = new THREE.Vector3();
  private readonly _pelletDir = new THREE.Vector3();
  private readonly _endPoint = new THREE.Vector3();
  private readonly _muzzlePos = new THREE.Vector3();
  private readonly _ejectPos = new THREE.Vector3();
  private readonly _camUp = new THREE.Vector3(0, 1, 0);
  private readonly _camRight = new THREE.Vector3();
  private readonly _hitPoint = new THREE.Vector3();
  // Zero-allocation pre-aim bone pose cache so additive applyTacticalAimPose never drifts on frozen/held clips
  private hasSavedPreAimPose = false;
  private readonly _preAimSpineQ = new THREE.Quaternion();
  private readonly _preAimSpine2Q = new THREE.Quaternion();
  private readonly _preAimHeadQ = new THREE.Quaternion();
  private readonly _preAimLeftArmQ = new THREE.Quaternion();
  private readonly _preAimLeftForeArmQ = new THREE.Quaternion();
  private readonly _preAimLeftHandQ = new THREE.Quaternion();
  private readonly _preAimRightArmQ = new THREE.Quaternion();
  private readonly _preAimRightForeArmQ = new THREE.Quaternion();
  private readonly _flareVel = new THREE.Vector3();
  private readonly _trapOrigin = new THREE.Vector3();
  private readonly _trapVel = new THREE.Vector3();
  private readonly _meleeOrigin = new THREE.Vector3();
  private readonly _meleeTarget = new THREE.Vector3();
  private readonly _knockScratch = new THREE.Vector3();
  private readonly _groundPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -1.15);
  private readonly _mouseRaycaster = new THREE.Raycaster();
  private readonly _mousePlaneHit = new THREE.Vector3();
  private readonly _mouseNdc = new THREE.Vector2();
  private readonly _rayHitScratch: {
    hit: boolean;
    actor: CombatActor | null;
    dist: number;
    isHeadshot: boolean;
    relY: number;
  } = {
    hit: false,
    actor: null,
    dist: 0,
    isHeadshot: false,
    relY: 0
  };
  private readonly _staticHit: StaticRaycastHit = {
    hit: false,
    distance: 0,
    point: new THREE.Vector3(),
    normal: new THREE.Vector3(0, 1, 0),
    mesh: null
  };

  public onStatusToast: ((msg: string) => void) | null = null;
  public onNvgToggle: ((enabled: boolean) => void) | null = null;
  public onWorldHit: ((hitPos: THREE.Vector3) => void) | null = null;
  public onCrateDestroyed: ((pos: THREE.Vector3) => void) | null = null;
  public onBarrelExploded: ((pos: THREE.Vector3, radius: number) => void) | null = null;
  public onLightShattered: ((pos: THREE.Vector3, lightId: string) => void) | null = null;
  /** Interactive objective hook: hack Terminals, flip Ward 5 Breakers, disable Jammers, activate Transit Gates */
  public onInteractPressed: ((playerPos: THREE.Vector3) => boolean | void) | null = null;

  constructor(
    scene: THREE.Scene,
    assets: AssetLoader,
    audio: AudioManager,
    vfx: VFXPool,
    factions: FactionMatrix,
    cameraCtrl: CameraController,
    survivorId: SurvivorId = 'marcus'
  ) {
    this.scene = scene;
    this.assets = assets;
    this.audio = audio;
    this.vfx = vfx;
    this.factions = factions;
    this.cameraCtrl = cameraCtrl;
    this.profile = getSurvivorById(survivorId);
    this.cameraCtrl.adsSpeedMultiplier = this.profile.adsSpeedMult;
    this.oneTapAdsFire =
      typeof navigator !== 'undefined' &&
      (/Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent) ||
        (typeof window !== 'undefined' && 'ontouchstart' in window && (navigator.maxTouchPoints ?? 0) > 0));

    this.weapons = [
      this.createWeaponState(this.profile.primaryWeapon),
      this.createWeaponState(this.profile.secondaryWeapon)
    ];
    const initSpec = this.currentWeaponSpec;
    this.cameraCtrl.setAdsTargetFov(initSpec.adsFovFpp, initSpec.adsFovTpp, initSpec.hasMagnifiedOptic);

    // Tactical weapon-mounted flashlight (castShadow = false to honor 1-shadow-light thermal rule)
    this.flashlight = new THREE.SpotLight(0xeef6ff, 12.0, 34, Math.PI * 0.22, 0.55, 1.4);
    this.flashlight.castShadow = false;
    this.scene.add(this.flashlight);
    this.scene.add(this.flashlight.target);

    this.actor = {
      id: 'player_immune',
      name: this.profile.callsign,
      faction: 'PLAYER_IMMUNE',
      position: this.position,
      forward: this.forward,
      hp: this.hp,
      maxHp: this.maxHp,
      alive: true,
      height: 1.78,
      radius: 0.42,
      takeDamage: (amount, attackerFaction, attackerName, hitPos, _isHeadshot, stagger = 0, attacker) => {
        this.applyDamage(amount, attackerFaction, attackerName, hitPos, false, attacker);
        if (stagger > 0.25) {
          const src = attacker ? attacker.position : hitPos;
          this._knockScratch.set(this.position.x - src.x, 0, this.position.z - src.z);
          if (this._knockScratch.lengthSq() > 0.0004) {
            this._knockScratch.normalize();
            this.applyStagger(stagger, stagger >= 0.7 ? 0.5 : 0.28, this._knockScratch);
          } else {
            this.applyStagger(stagger, stagger >= 0.7 ? 0.5 : 0.28);
          }
        }
      }
    };
    this.factions.registerActor(this.actor);
  }

  private createWeaponState(id: WeaponId): WeaponRuntimeState {
    const spec = WEAPONS[id];
    return { id, mag: spec.magSize, reserve: spec.maxReserve };
  }

  public get currentWeaponState(): WeaponRuntimeState {
    return this.weapons[this.activeSlot];
  }

  public get currentWeaponSpec(): WeaponSpec {
    return WEAPONS[this.weapons[this.activeSlot].id];
  }

  /**
   * Binds the active arena for destructible barrels/crates, shootable floodlights, and surface footsteps.
   */
  public setArena(arena: ArenaData | null): void {
    this.activeArena = arena;
  }

  /**
   * Direct weapon slot selection (Digit1 -> slot 0, Digit2 -> slot 1).
   */
  public selectWeaponSlot(slot: 0 | 1): void {
    if (this.activeSlot === slot) return;
    this.activeSlot = slot;
    this.reloadTimer = 0;
    this.pendingRecoilPitch = 0;
    this.recoilRecoveryDelay = 0;
    this.resetBowDrawState();
    this.equipWeaponMeshes(this.currentWeaponState.id);
    this.audio.playReload();
  }

  /**
   * Toggles between primary (slot 0) and secondary (slot 1) weapons.
   */
  public swapWeapon(): void {
    this.selectWeaponSlot(this.activeSlot === 0 ? 1 : 0);
  }

  /**
   * Configures honest Halo-style reticle friction slowdown for Touch & Gamepad (NEVER affects desktop mouse,
   * zero off-axis auto-pull, and zero invisible hitbox inflation!).
   */
  public setAimAssist(level: AimAssistLevel): void {
    this.aimAssistLevel = level;
  }

  /**
   * Configures COD Mobile "1-Tap ADS Fire" mode (automatically scopes in while holding Right Primary Fire on touch).
   */
  public setOneTapAdsFire(enabled: boolean): void {
    this.oneTapAdsExplicit = true;
    this.oneTapAdsFire = enabled;
    if (!enabled) {
      this.oneTapAdsReleaseTimer = 0;
    }
  }

  /**
   * Cleanly sets or toggles Elena's CBRN Thermal/NVG Visor state without double-triggering traps.
   */
  public setNvgActive(enabled: boolean): void {
    if (this.nvgActive === enabled) return;
    this.nvgActive = enabled;
    if (enabled) {
      // Keep weapon spotlight off under phosphor NVG so Night Stalkers don't blow out bloom
      this.flashlightOn = false;
    }
    this.onNvgToggle?.(this.nvgActive);
  }

  public toggleElenaNvg(): boolean {
    this.setNvgActive(!this.nvgActive);
    this.onStatusToast?.(`CBRN THERMAL NVG VISOR ${this.nvgActive ? 'ON' : 'OFF'}`);
    return this.nvgActive;
  }

  /**
   * Populates world-space flashlight origin & normalized forward direction (zero allocations).
   * Returns true when the tactical flashlight beam is actively illuminating the scene.
   */
  public getFlashlightPose(outPos: THREE.Vector3, outDir: THREE.Vector3): boolean {
    if (!this.flashlightOn || !this.alive) return false;
    outPos.set(this.position.x, this.position.y + 1.48, this.position.z);
    const cosP = Math.cos(this.cameraCtrl.pitch);
    outDir.set(
      Math.sin(this.yaw) * cosP,
      Math.sin(this.cameraCtrl.pitch),
      Math.cos(this.yaw) * cosP
    );
    const lenSq = outDir.lengthSq();
    if (lenSq > 0.0001) {
      outDir.divideScalar(Math.sqrt(lenSq));
    } else {
      outDir.copy(this.forward);
    }
    return true;
  }

  private resetBowDrawState(): void {
    this.bowCharge = 0;
    this.bowDrawing = false;
    this.bowFullHoldTimer = 0;
    this.bowDrawAudioPlayed = false;
    this.activeWeaponFpsRig?.setBowCharge(0);
    const bowAction =
      this.rigged?.actions.bow ??
      this.rigged?.actions.Bow ??
      this.rigged?.actions.Human_BowDraw ??
      null;
    if (bowAction) {
      bowAction.paused = false;
      bowAction.timeScale = 1;
    }
  }

  /**
   * Drives forward-compatible Mixamo animations (`idle`, `walk`, `run`, `crouch`, `crouch_idle`, `reload`, `bow`, `death`)
   * via `rigged.playAction` when available, with automatic fallback to legacy `Idle`/`Walk`/`Run` clips.
   */
  private playSurvivorAnim(
    name: SurvivorAnimKey | 'crouch_idle',
    fadeSec = 0.16,
    loopOnce = false
  ): boolean {
    if (!this.rigged) return false;
    if (name === this.currentAnim && !loopOnce) return true;

    const rigExt = this.rigged as RiggedWithPlayAction;
    if (typeof rigExt.playAction === 'function') {
      const ok = rigExt.playAction(name, fadeSec, loopOnce);
      if (ok) {
        this.currentAnim = name;
        return true;
      }
    }

    // Legacy / direct action-map fallback
    const actions = this.rigged.actions;
    const candidates: string[] =
      name === 'run'
        ? ['run', 'Run', 'Human_Run']
        : name === 'walk'
        ? ['walk', 'Walk', 'Human_Walk']
        : name === 'crouch_idle'
        ? ['crouch_idle', 'Human_CrouchIdle', 'crouch', 'Crouch', 'Idle']
        : name === 'crouch'
        ? ['crouch', 'Crouch', 'Human_CrouchWalk', 'Walk', 'Idle']
        : name === 'reload'
        ? ['reload', 'Reload', 'Human_Reload', 'Idle']
        : name === 'bow'
        ? ['bow', 'Bow', 'Human_BowDraw', 'Idle']
        : name === 'death'
        ? ['death', 'Death', 'Human_Death', 'Idle']
        : ['idle', 'Idle', 'Human_Idle'];

    let nextKey: string | null = null;
    for (let i = 0; i < candidates.length; i++) {
      if (actions[candidates[i]]) {
        nextKey = candidates[i];
        break;
      }
    }
    if (!nextKey) return false;

    const prevAction =
      actions[this.currentAnim] ??
      actions[this.currentAnim.charAt(0).toUpperCase() + this.currentAnim.slice(1)];
    const nextAction = actions[nextKey];
    if (prevAction && prevAction !== nextAction) {
      prevAction.fadeOut(fadeSec);
    }
    nextAction.reset();
    if (loopOnce) {
      nextAction.setLoop(THREE.LoopOnce, 1);
      nextAction.clampWhenFinished = true;
    } else {
      nextAction.setLoop(THREE.LoopRepeat, Infinity);
      nextAction.clampWhenFinished = false;
    }
    nextAction.fadeIn(fadeSec).play();
    this.currentAnim = name;
    return true;
  }

  /**
   * Clears all 4 slots in the zero-allocation 360° Halo damage radar ring buffer.
   */
  public clearDamageMarkers(): void {
    for (let i = 0; i < this.damageMarkers.length; i++) {
      const m = this.damageMarkers[i];
      m.active = false;
      m.worldX = 0;
      m.worldZ = 0;
      m.age = 0;
      m.duration = 1.35;
      m.kind = 'bullet';
    }
    this.damageMarkerCursor = 0;
  }

  /**
   * Records a directional 1.35s threat marker into the 4-slot zero-allocation ring buffer.
   * Refreshes an existing same-kind marker within ~18° so bursts don't overwrite distinct flank threats!
   */
  public recordDamageMarker(
    worldX: number,
    worldZ: number,
    kind: 'bullet' | 'acid' | 'blast' = 'bullet',
    duration = 1.35
  ): void {
    const ndx = worldX - this.position.x;
    const ndz = worldZ - this.position.z;
    const nLen = Math.hypot(ndx, ndz);

    // 1. Coalesce rapid repeated hits from the same threat direction & kind
    if (nLen > 0.05) {
      const nux = ndx / nLen;
      const nuz = ndz / nLen;
      for (let i = 0; i < this.damageMarkers.length; i++) {
        const m = this.damageMarkers[i];
        if (!m.active || m.kind !== kind) continue;
        const mdx = m.worldX - this.position.x;
        const mdz = m.worldZ - this.position.z;
        const mLen = Math.hypot(mdx, mdz);
        if (mLen > 0.05 && (mdx * nux + mdz * nuz) / mLen > 0.95) {
          m.worldX = worldX;
          m.worldZ = worldZ;
          m.age = 0;
          m.duration = duration;
          return;
        }
      }
    }

    // 2. Use first inactive slot if available; otherwise overwrite oldest / next ring slot
    let slotIdx = -1;
    let oldestIdx = this.damageMarkerCursor;
    let maxAge = -1;
    for (let i = 0; i < this.damageMarkers.length; i++) {
      const m = this.damageMarkers[i];
      if (!m.active) {
        slotIdx = i;
        break;
      }
      if (m.age > maxAge) {
        maxAge = m.age;
        oldestIdx = i;
      }
    }
    if (slotIdx < 0) {
      slotIdx = oldestIdx;
    }
    this.damageMarkerCursor = (slotIdx + 1) % this.damageMarkers.length;

    const target = this.damageMarkers[slotIdx];
    target.active = true;
    target.worldX = worldX;
    target.worldZ = worldZ;
    target.age = 0;
    target.duration = duration;
    target.kind = kind;
  }

  /**
   * Cleanly resets all combat, health, movement, timer, weapon, and damage-radar state for a fresh match / retry!
   */
  public resetForMatch(spawnPos?: THREE.Vector3): void {
    this.hasSavedPreAimPose = false;
    this.maxHp = this.profile.maxHp;
    this.hp = this.maxHp;
    this.maxArmor = this.profile.maxArmor;
    this.armor = this.maxArmor;
    this.maxStamina = this.profile.staminaMax;
    this.stamina = this.maxStamina;
    this.flares = this.profile.startingFlares;
    this.medkits = this.profile.startingMedkits;
    this.antigenMeter = 18;
    this.alive = true;
    this.deathAnimPlayed = false;
    this.currentAnim = 'idle';
    this.reloadTimer = 0;
    this.fireCooldown = 0;
    this.meleeCooldown = 0;
    this.perkCooldown = 0;
    this.tacticalPulseTimer = 0;
    this.steadyBreathTimer = 0;
    this.biochemSurgeTimer = 0;
    this.acidTickTimer = 0.1;
    this.staggerSlowTimer = 0;
    this.staggerSlowMult = 1.0;
    this.staggerKickCooldown = 0;
    this._knockVel.set(0, 0, 0);
    this.slideTimer = 0;
    this.prevCrouch = false;
    this.wasSprinting = false;
    this.airborneSprintCarry = false;
    this.sprintLandingGraceTimer = 0;
    this.vaultTimer = 0;
    this.visualPitchLean = 0;
    this.visualRollLean = 0;
    this.visualDropY = 0;
    this.oneTapAdsReleaseTimer = 0;
    this.isAdsActive = false;
    this.pendingRecoilPitch = 0;
    this.recoilRecoveryDelay = 0;
    this.verticalVel = 0;
    this.grounded = true;
    this.hitMarkerTimer = 0;
    this.hitMarkerHeadshot = false;
    this.lastHitKind = 'none';
    this.lastHitTime = 0;
    this.lastDamageTimer = 0;
    this.lastDamageTime = 0;
    this.damageFlash = 0;
    this.bioScannerFlash = 0;
    this.footstepTimer = 0.15;
    this.clearDamageMarkers();
    this.resetBowDrawState();

    // Refill magazines & reserves cleanly on match restart
    for (let i = 0; i < this.weapons.length; i++) {
      const w = this.weapons[i];
      const spec = WEAPONS[w.id];
      w.mag = spec.magSize;
      w.reserve = spec.maxReserve;
    }

    if (spawnPos) {
      this.position.copy(spawnPos);
      if (this.activeArena) {
        this.position.y = Math.max(spawnPos.y, this.activeArena.getGroundHeight(spawnPos.x, spawnPos.z));
      }
      if (this.rigged) {
        this.rigged.root.position.copy(this.position);
      }
    }

    this.actor.name = this.profile.callsign;
    this.actor.hp = this.hp;
    this.actor.maxHp = this.maxHp;
    this.actor.alive = true;

    const wSpec = this.currentWeaponSpec;
    this.cameraCtrl.adsSpeedMultiplier = this.profile.adsSpeedMult;
    this.cameraCtrl.setAdsTargetFov(wSpec.adsFovFpp, wSpec.adsFovTpp, wSpec.hasMagnifiedOptic);
    this.cameraCtrl.resetTransientState(spawnPos ? this.position : undefined);

    if (this.rigged) {
      this.playSurvivorAnim('idle', 0.08, false);
    }
  }

  /**
   * Blueprint VRAM Guardrail: Loads only the selected survivor on demand and explicitly disposes
   * the previous survivor's geometries & cloned materials on swap!
   */
  public async loadSurvivor(survivorId: SurvivorId, spawnPos?: THREE.Vector3): Promise<void> {
    this.hasSavedPreAimPose = false;
    if (this.rigged) {
      this.scene.remove(this.rigged.root);
      this.assets.disposeObjectHierarchy(this.rigged.root);
      this.rigged = null;
    }

    const wasNvg = this.nvgActive;
    this.profile = getSurvivorById(survivorId);
    this.weapons = [
      this.createWeaponState(this.profile.primaryWeapon),
      this.createWeaponState(this.profile.secondaryWeapon)
    ];
    this.activeSlot = 0;

    if (wasNvg) {
      this.nvgActive = false;
      this.onNvgToggle?.(false);
    }

    this.resetForMatch(spawnPos);

    const gltf = await this.assets.loadGLTF(this.profile.modelUrl);
    this.rigged = this.assets.instantiateRiggedActor(gltf, {
      tint: this.profile.visual.armorTint,
      scale: this.profile.modelScale ?? 1.0,
      modelUrl: this.profile.modelUrl,
      roughness: 0.88,
      metalness: 0.08,
      castShadow: true
    });
    this.assets.decorateSurvivorKit(this.rigged, this.profile);
    this.rigged.root.position.copy(this.position);
    this.scene.add(this.rigged.root);

    this.equipWeaponMeshes(this.currentWeaponState.id);
    this.syncVisibilityForCamera(this.cameraCtrl.mode);
  }

  private equipWeaponMeshes(weaponId: WeaponId): void {
    if (this.activeWeaponWorldModel && this.activeWeaponWorldModel.parent) {
      this.activeWeaponWorldModel.parent.remove(this.activeWeaponWorldModel);
      this.assets.disposeObjectHierarchy(this.activeWeaponWorldModel);
    }
    if (this.activeWeaponFpsRig && this.activeWeaponFpsRig.root.parent) {
      this.activeWeaponFpsRig.root.parent.remove(this.activeWeaponFpsRig.root);
      this.assets.disposeObjectHierarchy(this.activeWeaponFpsRig.root);
    }

    this.activeWeaponWorldModel = this.assets.buildWeaponModel(weaponId);
    if (this.rigged?.weaponSocket) {
      this.rigged.weaponSocket.add(this.activeWeaponWorldModel);
      this.assets.syncWeaponSocket(this.rigged, weaponId);
    }

    const appearance = getSurvivorFpsAppearance(this.profile.id, this.profile.visual.armorTint);
    const sleeveHex = this.profile.sleeveColorHex ?? this.profile.visual.sleeveColorHex ?? appearance.sleeveHex;
    const gloveHex = this.profile.gloveColorHex ?? this.profile.visual.gloveColorHex ?? appearance.gloveHex;

    this.activeWeaponFpsRig = buildDetailedFpsViewmodel(weaponId, sleeveHex, gloveHex);
    this.activeWeaponFpsRig.setAppearance(sleeveHex, gloveHex);
    this.cameraCtrl.fpsHipOffset.copy(this.activeWeaponFpsRig.hipOffset);
    this.cameraCtrl.fpsAdsOffset.copy(this.activeWeaponFpsRig.adsOffset);

    // Sync active weapon's true optical scope ADS FOV & magnification vignette flag!
    const wSpec = WEAPONS[weaponId];
    this.cameraCtrl.setAdsTargetFov(wSpec.adsFovFpp, wSpec.adsFovTpp, wSpec.hasMagnifiedOptic);

    this.cameraCtrl.fpsViewmodelAnchor.add(this.activeWeaponFpsRig.root);
    this.syncVisibilityForCamera(this.cameraCtrl.mode);
  }

  /**
   * Toggles Deploy/Start showcase mode so FPS viewmodels NEVER render in front of the turntable lens!
   */
  public setShowcaseMode(active: boolean): void {
    this.cameraCtrl.setShowcaseMode(active);
    this.syncVisibilityForCamera(this.cameraCtrl.mode);
  }

  /**
   * Copies the active FPS viewmodel's exact 3D red-dot / sight-center world position into `out` (zero allocations).
   */
  public getSightWorldPosition(out: THREE.Vector3): THREE.Vector3 | null {
    return this.activeWeaponFpsRig ? this.activeWeaponFpsRig.getSightWorldPosition(out) : null;
  }

  public syncVisibilityForCamera(mode: CameraController['mode']): void {
    const isFps =
      mode === 'fps' &&
      !this.cameraCtrl.externalCameraActive &&
      !this.cameraCtrl.showcaseMode;
    // Completely hide 3rd-person survivor body in FPS so helmet/visor/collar NEVER clips the camera!
    if (this.rigged) {
      this.rigged.root.visible = !isFps;
    }
    if (this.activeWeaponFpsRig) {
      this.activeWeaponFpsRig.root.visible = isFps;
    }
    this.cameraCtrl.fpsViewmodelAnchor.visible = isFps;
  }

  /**
   * Applies heavy-hit stagger, movement slow, wall-safe knockback impulse, and camera tilt kick,
   * scaled down cleanly by `this.profile.staggerResist` (Jax "Rhino" resists 75% of Brute stagger!).
   */
  public applyStagger(intensity: number, slowDuration = 0.4, knockDir?: THREE.Vector3): void {
    if (!this.alive || intensity <= 0) return;
    const resist = THREE.MathUtils.clamp(this.profile.staggerResist, 0, 0.95);
    const effIntensity = intensity * (1 - resist);
    const effSlow = slowDuration * (1 - resist * 0.85);

    if (effIntensity < 0.08 && effSlow < 0.08) return;

    if (effSlow > 0.05) {
      this.staggerSlowTimer = Math.max(this.staggerSlowTimer, effSlow);
      const targetMult = THREE.MathUtils.clamp(1 - effIntensity * 0.42, 0.46, 0.92);
      this.staggerSlowMult = Math.min(this.staggerSlowMult, targetMult);
    }

    if (knockDir && effIntensity > 0.12 && this.staggerKickCooldown <= 0) {
      const lenSq = knockDir.x * knockDir.x + knockDir.z * knockDir.z;
      if (lenSq > 0.0001) {
        const inv = 1 / Math.sqrt(lenSq);
        const impulse = Math.min(8.0, effIntensity * 6.8);
        this._knockVel.x += knockDir.x * inv * impulse;
        this._knockVel.z += knockDir.z * inv * impulse;
      }
    }

    // Dedupe same-frame camera kick when takeDamage + onHitPlayer both fire for one heavy blow
    if (this.staggerKickCooldown <= 0 && effIntensity >= 0.14) {
      this.staggerKickCooldown = 0.08;
      this.cameraCtrl.triggerStaggerKick(effIntensity);
    }
  }

  public applyDamage(
    amount: number,
    attackerFaction: 'PLAYER_IMMUNE' | 'INFECTED' | 'PURGE_CORPS',
    attackerName: string,
    hitPos: THREE.Vector3,
    isAcid = false,
    attacker?: CombatActor,
    kind?: 'bullet' | 'acid' | 'blast'
  ): void {
    if (!this.alive || amount <= 0) return;
    let dmg = amount;
    if (isAcid) {
      dmg *= 1 - this.profile.acidResist;
    }

    // Symbiosis Surge: infected hits spike Antigen Meter instead of turning player!
    if (attackerFaction === 'INFECTED') {
      this.antigenMeter = Math.min(100, this.antigenMeter + (isAcid ? 4.5 : 12));
    }

    if (this.armor > 0 && !isAcid) {
      const absorbed = Math.min(this.armor, dmg * 0.55);
      this.armor -= absorbed;
      dmg -= absorbed;
    }

    this.hp = Math.max(0, this.hp - dmg);
    this.actor.hp = this.hp;
    this.damageFlash = isAcid ? Math.max(this.damageFlash, 0.55) : 1.0;

    // Multi-Threat 360° Halo Damage Radar + legacy single-arc fallback (prefer attacker world pos, fallback hitPos)
    const srcPos = attacker ? attacker.position : hitPos;
    const resolvedKind: 'bullet' | 'acid' | 'blast' =
      kind ??
      (isAcid || /acid|spitter|venom|toxic/i.test(attackerName)
        ? 'acid'
        : /blast|explos|barrel|lure|shockwave|grenade|mortar/i.test(attackerName)
          ? 'blast'
          : 'bullet');
    this.recordDamageMarker(srcPos.x, srcPos.z, resolvedKind, 1.35);

    const ddx = srcPos.x - this.position.x;
    const ddz = srcPos.z - this.position.z;
    if (ddx * ddx + ddz * ddz > 0.01) {
      this.lastDamageWorldPos.copy(srcPos);
      this.lastDamageTime = performance.now();
      this.lastDamageTimer = 1.35;
    } else if (!isAcid) {
      this.lastDamageWorldPos.copy(hitPos);
      this.lastDamageTime = performance.now();
      this.lastDamageTimer = 1.35;
    }

    this.cameraCtrl.addShake(isAcid ? 0.07 : 0.18);
    this.vfx.spawnBurst(hitPos, isAcid ? 0x62ff2e : 0xcc1818, isAcid ? 4 : 6, isAcid ? 2.8 : 3.8, 0.8);

    if (this.hp <= 0) {
      this.alive = false;
      this.actor.alive = false;
      if (!this.deathAnimPlayed) {
        this.deathAnimPlayed = true;
        this.playSurvivorAnim('death', 0.14, true);
      }
      this.factions.reportKill(attackerName, attackerFaction, this.profile.callsign, 'PLAYER_IMMUNE');
    }
  }

  /**
   * Generously refills BOTH Primary and Secondary weapon reserves by `fraction` of `maxReserve`
   * (default +45% on enemy Ammo Pack drops, +100% on Armory Crate restocks — scaled by Jax's +25% ammoYieldMult).
   */
  public grantAmmoPack(fraction = 0.45, showToast = true, toastLabel?: string): number {
    const mult = this.profile.ammoYieldMult;
    const clampedFrac = THREE.MathUtils.clamp(fraction, 0.05, 1.0);
    let totalAdded = 0;
    for (let i = 0; i < this.weapons.length; i++) {
      const w = this.weapons[i];
      const spec = WEAPONS[w.id];
      const add =
        clampedFrac >= 0.99
          ? spec.maxReserve
          : Math.max(1, Math.round(spec.maxReserve * clampedFrac * mult));
      const before = w.reserve;
      w.reserve = Math.min(spec.maxReserve, w.reserve + add);
      totalAdded += w.reserve - before;
    }
    this.audio.playPickup();
    if (showToast) {
      this.onStatusToast?.(
        toastLabel ?? (clampedFrac >= 0.99 ? '+ARMORY AMMO RESTOCK' : '+AMMO RESUPPLIED')
      );
    }
    return totalAdded;
  }

  /**
   * Ensures both Primary and Secondary weapons enter new Story Chapters with at least `minRatio`
   * of max magazine & reserve capacity so players never start Mission 2 or 3 dry.
   */
  public topUpAmmoToMin(minRatio = 0.75): void {
    const ratio = THREE.MathUtils.clamp(minRatio, 0, 1);
    for (let i = 0; i < this.weapons.length; i++) {
      const w = this.weapons[i];
      const spec = WEAPONS[w.id];
      const minMag = Math.min(spec.magSize, Math.max(1, Math.ceil(spec.magSize * ratio)));
      const minReserve = Math.ceil(spec.maxReserve * ratio);
      if (w.mag < minMag) w.mag = minMag;
      if (w.reserve < minReserve) w.reserve = minReserve;
    }
  }

  public grantSupplyPack(showToast = true): void {
    const mult = this.profile.ammoYieldMult;
    for (let i = 0; i < this.weapons.length; i++) {
      const w = this.weapons[i];
      const spec = WEAPONS[w.id];
      const add = Math.max(1, Math.round(spec.maxReserve * 0.5 * mult));
      w.reserve = Math.min(spec.maxReserve, w.reserve + add);
    }
    this.flares = Math.min(5, this.flares + 1);
    this.medkits = Math.min(4, this.medkits + 1);
    this.armor = Math.min(this.maxArmor, this.armor + 25);
    this.audio.playPickup();
    if (showToast) {
      this.onStatusToast?.('SUPPLY CACHE ACQUIRED — +50% AMMO, ARMOR, FLARE + MEDKIT');
    }
  }

  /**
   * Grants instant bonus loot from shattered crates, dropped enemy packs, or Armory restock crates
   * (respects survivor ammoYieldMult & healSpeedMult).
   */
  public grantCrateDrop(kind: 'ammo' | 'medkit', isArmoryCrate = false): void {
    if (kind === 'ammo') {
      const mult = this.profile.ammoYieldMult;
      const frac = isArmoryCrate ? 1.0 : 0.45;
      for (let i = 0; i < this.weapons.length; i++) {
        const w = this.weapons[i];
        const spec = WEAPONS[w.id];
        const add =
          frac >= 0.99
            ? spec.maxReserve
            : Math.max(1, Math.round(spec.maxReserve * frac * mult));
        w.reserve = Math.min(spec.maxReserve, w.reserve + add);
      }
      this.armor = Math.min(this.maxArmor, this.armor + 12);
      this.audio.playPickup();
      this.onStatusToast?.(
        isArmoryCrate ? '+ARMORY AMMO RESTOCK (100%)' : '+AMMO RESUPPLIED & ARMOR PLATES'
      );
    } else {
      const healAmt = Math.round(35 * this.profile.healSpeedMult);
      if (this.hp < this.maxHp - 5) {
        this.hp = Math.min(this.maxHp, this.hp + healAmt);
        this.actor.hp = this.hp;
        this.audio.playPickup();
        this.onStatusToast?.(`FIELD MEDKIT (+${healAmt} HP)`);
      } else {
        this.medkits = Math.min(4, this.medkits + 1);
        this.audio.playPickup();
        this.onStatusToast?.('+1 TRAUMA MEDKIT STOWED');
      }
    }
  }

  public update(
    dt: number,
    input: UnifiedInput,
    physics: PhysicsWorld,
    symbiosisEnabled: boolean,
    timeSec: number,
    arena?: ArenaData,
    isPaused = false
  ): void {
    if (arena) this.activeArena = arena;
    const currentArena = arena ?? this.activeArena ?? undefined;

    // Bulletproof FPP visibility invariant EVERY frame (prevents deploy/swap leaks from clipping helmet/visor!)
    this.syncVisibilityForCamera(this.cameraCtrl.mode);

    // Tick 360° multi-threat Halo damage radar ring buffer cleanly whenever time advances
    if (dt > 0 && !isPaused) {
      for (let i = 0; i < this.damageMarkers.length; i++) {
        const m = this.damageMarkers[i];
        if (!m.active) continue;
        m.age += dt;
        if (m.age >= m.duration) {
          m.active = false;
        }
      }
    }

    if (!this.alive) {
      if (this.rigged && dt > 0 && !isPaused) {
        this.rigged.mixer.update(dt);
      }
      return;
    }

    const st = input.state as ExtendedInputState;

    // Auto-track touch vs desktop default for COD Mobile 1-Tap ADS Fire unless explicitly toggled in Settings
    if (!this.oneTapAdsExplicit) {
      this.oneTapAdsFire = input.activeDevice === 'touch';
    }

    // Decay transient feedback timers
    this.fireCooldown = Math.max(0, this.fireCooldown - dt);
    this.meleeCooldown = Math.max(0, this.meleeCooldown - dt);
    this.perkCooldown = Math.max(0, this.perkCooldown - dt);
    this.vaultTimer = Math.max(0, this.vaultTimer - dt);
    this.sprintLandingGraceTimer = Math.max(0, this.sprintLandingGraceTimer - dt);
    this.hitMarkerTimer = Math.max(0, this.hitMarkerTimer - dt);
    if (this.hitMarkerTimer <= 0) {
      this.lastHitKind = 'none';
    }
    this.lastDamageTimer = Math.max(0, this.lastDamageTimer - dt);
    this.damageFlash = Math.max(0, this.damageFlash - dt * 2.4);
    this.bioScannerFlash = Math.max(0, this.bioScannerFlash - dt * 1.4);
    this.tacticalPulseTimer = Math.max(0, this.tacticalPulseTimer - dt);
    this.steadyBreathTimer = Math.max(0, this.steadyBreathTimer - dt);
    this.biochemSurgeTimer = Math.max(0, this.biochemSurgeTimer - dt);
    this.staggerKickCooldown = Math.max(0, this.staggerKickCooldown - dt);

    if (this.staggerSlowTimer > 0) {
      this.staggerSlowTimer = Math.max(0, this.staggerSlowTimer - dt);
      if (this.staggerSlowTimer <= 0) {
        this.staggerSlowMult = 1.0;
      }
    }

    // Slow Antigen decay
    this.antigenMeter = Math.max(12, this.antigenMeter - dt * 0.65);

    // Check armed Elena proximity shock-wire traps against all hostile actors (zero allocations)
    this.vfx.checkProximityTraps(this.factions.actors);

    // 1. Camera Cycling (V / R3)
    if (st.cameraCycleJustPressed) {
      const next = this.cameraCtrl.cycleMode();
      this.syncVisibilityForCamera(next);
      this.onStatusToast?.(`CAMERA: ${next.toUpperCase()}`);
    }

    // 2. Flashlight / Elena CBRN Thermal NVG Toggle (T / D-Pad Up)
    if (st.flashlightJustPressed) {
      if (this.profile.id === 'elena') {
        this.toggleElenaNvg();
      } else {
        this.flashlightOn = !this.flashlightOn;
      }
    }

    // 3. Medkit Heal (H / D-Pad Down)
    if (st.healJustPressed && this.medkits > 0 && this.hp < this.maxHp) {
      this.medkits--;
      const healAmt = Math.round(45 * this.profile.healSpeedMult);
      this.hp = Math.min(this.maxHp, this.hp + healAmt);
      this.actor.hp = this.hp;
      this.audio.playPickup();
      this.onStatusToast?.(`TRAUMA KIT APPLIED (+${healAmt} HP)`);
    }

    // 4. Direct Weapon Slot Selection (1 / 2) & Weapon Swap (Scroll / Y)
    if (st.selectSlot0JustPressed) {
      this.selectWeaponSlot(0);
    } else if (st.selectSlot1JustPressed) {
      this.selectWeaponSlot(1);
    } else if (st.swapJustPressed) {
      this.swapWeapon();
    }

    // 4b. Interactive Objective Hook (Terminals, Ward 5 Breakers, Sektor-9 Jammers, Sector Transit Gates)
    let interactedThisFrame = false;
    if (st.interactJustPressed && this.onInteractPressed) {
      interactedThisFrame = Boolean(this.onInteractPressed(this.position));
    }

    // 4c. COD Mobile "1-Tap ADS Fire" resolution (Right Fire -> auto-ADS + 0.18s release grace; Left Fire -> instant hip-fire!)
    const rawFiring = Boolean(st.firing || st.firePressed);
    const hipFiring = Boolean(st.hipFirePressed);
    const rightPrimaryFiring = rawFiring && !hipFiring;
    const allowOneTapAds =
      this.oneTapAdsFire &&
      input.activeDevice === 'touch' &&
      this.reloadTimer <= 0 &&
      !st.sprint &&
      this.slideTimer <= 0;

    if (allowOneTapAds) {
      if (rightPrimaryFiring) {
        this.oneTapAdsReleaseTimer = 0.18;
      } else if (hipFiring) {
        this.oneTapAdsReleaseTimer = 0;
      } else if (this.oneTapAdsReleaseTimer > 0) {
        this.oneTapAdsReleaseTimer = Math.max(0, this.oneTapAdsReleaseTimer - dt);
      }
    } else {
      this.oneTapAdsReleaseTimer = 0;
    }

    const effectiveAds =
      st.ads || (this.oneTapAdsReleaseTimer > 0 && !hipFiring && this.reloadTimer <= 0 && !st.sprint);
    this.isAdsActive = effectiveAds;
    // Sync effective ADS (including 1-Tap ADS Fire!) back to UnifiedInput so its ADS Sensitivity slider governs cleanly
    input.externalAdsActive = effectiveAds;

    // 5. Aiming, Optical FOV-Proportional Sensitivity, Honest Halo Reticle Friction & Smooth Recoil Recovery
    if (this.cameraCtrl.mode === 'fps' || this.cameraCtrl.mode === 'tps') {
      const isAssistDevice = input.activeDevice !== 'kbm';
      const assistEnabled = isAssistDevice && this.aimAssistLevel !== 'off';

      // Honest Halo reticle friction ONLY when crosshair genuinely intersects an enemy's real visual body
      // (ZERO magnetic auto-pull/snap toward off-axis targets and ZERO invisible air padding!)
      this.aimingAtEnemy = this.checkAimOverEnemy(physics);
      let frictionMult = 1.0;
      if (assistEnabled && this.aimingAtEnemy) {
        frictionMult = this.aimAssistLevel === 'strong' ? 0.45 : 0.55;
      }

      // Dynamically scale look sensitivity by tan(currentFov/2) / tan(baseFov/2) during ADS so 2.5x–3.9x optics stay rock-steady!
      const zoomSensScale =
        effectiveAds || this.cameraCtrl.adsLerp > 0.01 ? this.cameraCtrl.getZoomSensitivityScale() : 1.0;
      const sensMult = frictionMult * zoomSensScale;
      const userYawDelta = -st.aimDeltaX * sensMult;
      const userPitchDelta = -st.aimDeltaY * sensMult;

      this.cameraCtrl.addLookInput(userYawDelta, userPitchDelta, -1.08, 1.08);

      // Manual downward aim pull cancels pending recoil recovery so fighting recoil never over-dips!
      if (userPitchDelta < 0 && this.pendingRecoilPitch > 0) {
        this.pendingRecoilPitch = Math.max(0, this.pendingRecoilPitch + userPitchDelta);
      }

      // Smooth Vertical Recoil Recovery (~65% of vertical kick recovers smoothly 0.12s after firing stops!)
      this.recoilRecoveryDelay = Math.max(0, this.recoilRecoveryDelay - dt);
      if (this.recoilRecoveryDelay <= 0 && this.pendingRecoilPitch > 0.0002) {
        const recStep = this.pendingRecoilPitch * (dt > 0 ? 1 - Math.exp(-9.5 * dt) : 1);
        const applied = recStep < 0.00015 ? this.pendingRecoilPitch : recStep;
        this.cameraCtrl.addLookInput(0, -applied, -1.08, 1.08);
        this.pendingRecoilPitch = Math.max(0, this.pendingRecoilPitch - applied);
      }

      // Advance critically-damped 34/s look smoothing right now so this.yaw & firing have ZERO 1-frame lag!
      this.cameraCtrl.stepLookSmoothing(dt);
      this.yaw = this.cameraCtrl.yaw;
    } else {
      // 3D Elevated Telephoto & True Orthographic Isometric
      this.pendingRecoilPitch = 0;
      if (Math.hypot(st.aimStickX, st.aimStickY) > 0.12) {
        this.cameraCtrl.getMovementBasis(this._moveFwd, this._moveRight);
        const ax = this._moveRight.x * st.aimStickX - this._moveFwd.x * st.aimStickY;
        const az = this._moveRight.z * st.aimStickX - this._moveFwd.z * st.aimStickY;
        this.yaw = Math.atan2(ax, az);
        this.cameraCtrl.yaw = this.yaw;
      } else if (!input.pointerLocked && input.activeDevice === 'kbm') {
        this._groundPlane.constant = -(this.position.y + 1.15);
        this._mouseNdc.set(st.mouseNdcX, st.mouseNdcY);
        this._mouseRaycaster.setFromCamera(this._mouseNdc, this.cameraCtrl.activeCamera);
        if (this._mouseRaycaster.ray.intersectPlane(this._groundPlane, this._mousePlaneHit)) {
          const dx = this._mousePlaneHit.x - this.position.x;
          const dz = this._mousePlaneHit.z - this.position.z;
          if (dx * dx + dz * dz > 0.1) {
            this.yaw = Math.atan2(dx, dz);
            this.cameraCtrl.yaw = this.yaw;
          }
        }
      } else if (Math.abs(st.aimDeltaX) > 0.0001 && input.activeDevice === 'kbm') {
        this.yaw -= st.aimDeltaX;
        this.cameraCtrl.yaw = this.yaw;
      }
      this.cameraCtrl.pitch = -0.04;
    }

    // 6. Locomotion (WASD / Left Stick / Touch Stick) + Non-Locking 0.62s Tactical Slide + Sprint-Preserving Jump + Vaulting
    this.cameraCtrl.getMovementBasis(this._moveFwd, this._moveRight);
    this._moveDir.set(0, 0, 0);
    this._moveDir.addScaledVector(this._moveFwd, -st.moveY);
    this._moveDir.addScaledVector(this._moveRight, st.moveX);
    const moveMag = Math.min(1, this._moveDir.length());
    if (moveMag > 0.001) this._moveDir.divideScalar(moveMag);

    // On touch twin-stick (Elevated/Iso), gently face movement direction when walking without right-thumb aim
    if (
      (this.cameraCtrl.mode === 'elevated' || this.cameraCtrl.mode === 'ortho') &&
      input.activeDevice === 'touch' &&
      Math.hypot(st.aimStickX, st.aimStickY) <= 0.12 &&
      !rawFiring &&
      !effectiveAds &&
      moveMag > 0.16
    ) {
      const desiredYaw = Math.atan2(this._moveDir.x, this._moveDir.z);
      let diff = desiredYaw - this.yaw;
      while (diff > Math.PI) diff -= Math.PI * 2;
      while (diff < -Math.PI) diff += Math.PI * 2;
      this.yaw += diff * (dt > 0 ? 1 - Math.exp(-10 * dt) : 1);
      this.cameraCtrl.yaw = this.yaw;
    }

    this.forward.set(Math.sin(this.yaw), 0, Math.cos(this.yaw)).normalize();

    // Non-Locking Tactical Slide (0.62s burst): triggered via st.slideJustPressed OR crouch edge while sprinting!
    // Never locks crouch: when slideTimer hits 0, player smoothly stands right back up into sprint momentum!
    const crouchJustEngaged = st.crouch && !this.prevCrouch;
    this.prevCrouch = st.crouch;
    const movingFast = moveMag > 0.25;
    const slideRequested =
      Boolean(st.slideJustPressed) || (crouchJustEngaged && (st.sprint || this.wasSprinting));

    if (
      slideRequested &&
      moveMag > 0.3 &&
      this.grounded &&
      this.slideTimer <= 0 &&
      this.stamina >= 10
    ) {
      this.slideTimer = 0.62;
      this._slideDir.copy(moveMag > 0.05 ? this._moveDir : this.forward);
      this._slideTiltSign = st.moveX < -0.1 ? -1 : 1;
      this.stamina = Math.max(0, this.stamina - 12);
      this.wasSprinting = true;
    }

    let slideJustFinished = false;
    if (this.slideTimer > 0) {
      this.slideTimer = Math.max(0, this.slideTimer - dt);
      if (st.jumpJustPressed) {
        // Slide-cancel jump (preserves full sprint momentum right into the jump arc!)
        this.slideTimer = 0;
        this.wasSprinting = true;
        this.airborneSprintCarry = true;
      } else if (this.slideTimer <= 0) {
        slideJustFinished = true;
      }
    }

    if (slideJustFinished && movingFast && !effectiveAds && !st.crouch) {
      // Smoothly stand back up directly into sprint momentum!
      this.wasSprinting = true;
      this.sprintLandingGraceTimer = 0.22;
    }

    // Feed slide state into CameraController for subtle FOV widening & banking roll!
    this.cameraCtrl.setSlideState(this.slideTimer > 0, this._slideTiltSign);

    // Sprint-Preserving Jump: jumping NEVER cancels sprint! Mid-air preserves full sprint horizontal velocity
    // and landing seamlessly resumes sprint while moving forward!
    const preGroundY = physics.getGroundHeight(this.position.x, this.position.z);
    if (st.jumpJustPressed && this.grounded) {
      this.verticalVel = 6.2;
      this.grounded = false;
      if (this.wasSprinting || st.sprint || this.slideTimer > 0) {
        this.airborneSprintCarry = true;
        this.wasSprinting = true;
      }
    }

    if (!this.grounded && (!movingFast || effectiveAds)) {
      this.airborneSprintCarry = false;
    }

    const canSprintGround = movingFast && !effectiveAds && !st.crouch && this.slideTimer <= 0;
    const groundWantsSprint =
      this.grounded &&
      canSprintGround &&
      ((st.sprint && this.stamina > 4) ||
        (this.wasSprinting && (st.sprint || this.sprintLandingGraceTimer > 0) && this.stamina > 2));
    const airborneSprinting =
      !this.grounded &&
      movingFast &&
      !effectiveAds &&
      (this.airborneSprintCarry || (st.sprint && this.stamina > 4));
    const wantsSprint = groundWantsSprint || airborneSprinting;

    if (this.grounded && this.slideTimer <= 0) {
      if (groundWantsSprint) {
        this.wasSprinting = true;
      } else if (!movingFast || effectiveAds || st.crouch || (!st.sprint && this.sprintLandingGraceTimer <= 0)) {
        this.wasSprinting = false;
      }
    } else if (!this.grounded) {
      this.wasSprinting = airborneSprinting;
    }

    if (groundWantsSprint) {
      this.stamina = Math.max(0, this.stamina - 22 * dt);
    } else if (this.slideTimer <= 0 && !airborneSprinting) {
      this.stamina = Math.min(this.maxStamina, this.stamina + 18 * dt);
    }

    let speed = this.profile.moveSpeed * this.staggerSlowMult;
    if (this.slideTimer > 0) {
      // Crisp 0.62s slide boost tapering cleanly back into sprint speed over the final 0.16s!
      const slideBoost = this.slideTimer > 0.16 ? 1.22 : THREE.MathUtils.lerp(1.0, 1.22, this.slideTimer / 0.16);
      speed *= this.profile.sprintMult * slideBoost;
    } else if (wantsSprint) {
      speed *= this.profile.sprintMult;
    } else if (st.crouch) {
      speed *= 0.56;
    } else if (effectiveAds) {
      speed *= 0.68;
    }

    const canVault = !this.grounded || this.position.y > preGroundY + 0.32 || this.vaultTimer > 0;
    const moveVecX =
      (this.slideTimer > 0 ? this._slideDir.x * speed : this._moveDir.x * speed * moveMag) + this._knockVel.x;
    const moveVecZ =
      (this.slideTimer > 0 ? this._slideDir.z * speed : this._moveDir.z * speed * moveMag) + this._knockVel.z;

    physics.resolveCircleMovement(this.position, moveVecX * dt, moveVecZ * dt, 0.42, canVault, this._vaultInfo);

    if (this._vaultInfo.vaulting) {
      this.vaultTimer = Math.max(this.vaultTimer, 0.24);
    }

    // Exponentially damp knockback velocity cleanly
    const knockDamp = Math.max(0, 1 - dt * 11.5);
    this._knockVel.x *= knockDamp;
    this._knockVel.z *= knockDamp;
    if (this._knockVel.lengthSq() < 0.002) {
      this._knockVel.set(0, 0, 0);
    }

    // Re-sample ground height at resolved horizontal position for smooth ramp, catwalk & vault height
    const groundY = physics.getGroundHeight(this.position.x, this.position.z);
    const vaultFloorY = this._vaultInfo.vaulting ? Math.max(groundY, this._vaultInfo.vaultHeight) : groundY;
    if (this.grounded) {
      const dy = vaultFloorY - this.position.y;
      if (dy < -1.1) {
        // Stepped off elevated catwalk/ledge -> fall smoothly under gravity (preserve sprint carry!)
        this.grounded = false;
        this.verticalVel = 0;
        if (this.wasSprinting || st.sprint) {
          this.airborneSprintCarry = true;
        }
      } else {
        this.position.y = THREE.MathUtils.lerp(this.position.y, vaultFloorY, Math.min(1, dt * 18));
        if (Math.abs(this.position.y - vaultFloorY) < 0.012) {
          this.position.y = vaultFloorY;
        }
      }
    } else {
      this.verticalVel -= 18.0 * dt;
      this.position.y += this.verticalVel * dt;
      if (this._vaultInfo.vaulting && this.position.y < this._vaultInfo.vaultHeight) {
        this.position.y = THREE.MathUtils.lerp(this.position.y, this._vaultInfo.vaultHeight, Math.min(1, dt * 20));
        this.verticalVel = Math.max(this.verticalVel, 0.5);
      }
      if (this.position.y <= groundY && !this._vaultInfo.vaulting) {
        this.position.y = groundY;
        this.verticalVel = 0;
        this.grounded = true;
        // Seamlessly continue sprinting upon landing if carrying sprint momentum forward!
        if (this.airborneSprintCarry && movingFast && !effectiveAds && !st.crouch) {
          this.wasSprinting = true;
          this.sprintLandingGraceTimer = 0.25;
        }
        this.airborneSprintCarry = false;
        this.audio.playFootstep(this.resolveFootstepSurface(currentArena), true);
      }
    }

    physics.syncPlayerBody(this.position);

    // Dynamic competitive crosshair bloom (tightens on ADS/crouch/bow-draw, expands on sprint/recoil)
    const targetSpread = effectiveAds
      ? 0.14
      : moveMag * (wantsSprint ? 0.85 : 0.45) +
        this.cameraCtrl.recoilPitch * 5.2 +
        (st.crouch ? -0.15 : 0) -
        this.bowCharge * 0.28;
    this.crosshairSpread = THREE.MathUtils.lerp(
      this.crosshairSpread,
      THREE.MathUtils.clamp(targetSpread, 0, 1.35),
      Math.min(1, dt * 14)
    );

    // Stride-synced tactical footsteps + sprint acoustic emission (suppressed during Leo's Steady Breath)
    if (this.grounded && moveMag > 0.18 && this.slideTimer <= 0) {
      this.footstepTimer -= dt;
      if (this.footstepTimer <= 0) {
        const strideSec = wantsSprint ? 0.31 : st.crouch ? 0.62 : 0.46;
        this.footstepTimer = strideSec;
        this.audio.playFootstep(this.resolveFootstepSurface(currentArena), wantsSprint);
        if (wantsSprint && this.steadyBreathTimer <= 0) {
          this.factions.emitSound(this.position, 14 * this.profile.noiseMult, 0.45, 'PLAYER_IMMUNE');
        }
      }
    } else {
      this.footstepTimer = Math.min(this.footstepTimer, 0.12);
    }

    // 7. Discrete 0.35s Acid Pool Hazard Tick (fixes 60 Hz acid spam! Elena resists 50%)
    let acidPoolPos: THREE.Vector3 | null = null;
    for (let i = 0; i < this.vfx.acidPools.length; i++) {
      const p = this.vfx.acidPools[i];
      if (!p.active) continue;
      const dx = this.position.x - p.pos.x;
      const dz = this.position.z - p.pos.z;
      if (dx * dx + dz * dz < p.radius * p.radius && Math.abs(this.position.y - p.pos.y) < 1.85) {
        acidPoolPos = p.pos;
        break;
      }
    }
    if (acidPoolPos) {
      this.acidTickTimer -= dt;
      if (this.acidTickTimer <= 0) {
        this.acidTickTimer = 0.35;
        // 18 DPS * 0.35s = 6.3 damage per discrete tick (matches Purge Corps 0.35s cadence)
        this.applyDamage(6.3, 'INFECTED', 'Bio-Spitter Acid', acidPoolPos, true, undefined, 'acid');
      }
    } else {
      this.acidTickTimer = Math.max(0.08, this.acidTickTimer - dt);
    }

    // 8. Reload Logic (Symbiosis Surge >= 60% grants +20% reload speed, Talia Bio-Chem Surge grants 1.45x!)
    const wState = this.currentWeaponState;
    const wSpec = this.currentWeaponSpec;
    if (this.reloadTimer > 0) {
      let reloadRate = 1.0;
      if (symbiosisEnabled && this.antigenMeter >= 60) reloadRate *= 1.2;
      if (this.biochemSurgeTimer > 0) reloadRate *= 1.45;
      this.reloadTimer -= dt * reloadRate;
      if (this.reloadTimer <= 0) {
        const needed = wSpec.magSize - wState.mag;
        const load = Math.min(needed, wState.reserve);
        wState.mag += load;
        wState.reserve -= load;
        this.reloadTimer = 0;
      }
      if (wSpec.id === 'compound_bow') {
        this.resetBowDrawState();
      }
    } else if (!interactedThisFrame && st.reloadJustPressed && wState.mag < wSpec.magSize && wState.reserve > 0) {
      this.reloadTimer = wSpec.reloadTime;
      this.pendingRecoilPitch = 0;
      this.resetBowDrawState();
      this.audio.playReload();
    }

    // 9. Center-Crosshair Target Detection (PlayerController handles unified Touch/Gamepad friction directly to avoid double-damping!)
    this.aimingAtEnemy = this.checkAimOverEnemy(physics);
    input.adsFrictionActive = false;

    // 10. Firing Weapon & Compound Bow Draw-Charge Feel
    if (wSpec.id === 'compound_bow') {
      this.updateCompoundBowFiring(dt, wState, wSpec, st, effectiveAds, rawFiring, physics, input, currentArena);
    } else {
      if (this.bowCharge > 0 || this.bowDrawing) {
        this.resetBowDrawState();
      }
      const triggerPulled = wSpec.automatic ? rawFiring : st.fireJustPressed;
      if (triggerPulled && this.fireCooldown <= 0 && this.reloadTimer <= 0) {
        if (wState.mag > 0) {
          this.fireWeapon(wState, wSpec, effectiveAds, physics, input, currentArena, 0);
        } else if (wState.reserve > 0) {
          this.reloadTimer = wSpec.reloadTime;
          this.pendingRecoilPitch = 0;
          this.audio.playReload();
        }
      }
    }

    // 11. Distraction Flare Throw (G / LB / Touch Flare)
    if (st.flareJustPressed && this.flares > 0) {
      this.flares--;
      this._muzzlePos.set(this.position.x, this.position.y + 1.45, this.position.z);
      this._flareVel.copy(this.forward).multiplyScalar(15.5);
      this._flareVel.y = 6.2;
      this.vfx.spawnFlare(this._muzzlePos, this._flareVel, false, true, 'flare');
      this.audio.playFlareToss();
      this.onStatusToast?.('DISTRACTION FLARE THROWN (28m ACOUSTIC LURE)');
    }

    // 12. Animated LOS-Checked Melee Shove / Combat Knife (F / RB)
    if (st.meleeJustPressed && this.meleeCooldown <= 0) {
      this.performMelee(input, physics, currentArena);
    }

    // 13. Survivor Active Perk (Q / D-Pad Left / Touch Perk)
    if (st.perkJustPressed && this.perkCooldown <= 0) {
      this.activateSurvivorPerk(input);
    }

    // 14. Update Rigged Survivor Animations, Forward-Compatible `forwardSign`, Slide/Vault Posture & Flashlight
    if (this.rigged) {
      const forwardSign =
        typeof this.rigged.root.userData.forwardSign === 'number'
          ? this.rigged.root.userData.forwardSign
          : 1;
      const baseYaw = forwardSign < 0 ? this.yaw + Math.PI : this.yaw;

      const isSliding = this.slideTimer > 0;
      const isCrouching = st.crouch || isSliding;
      const isCrouchIdle = st.crouch && !isSliding && moveMag < 0.08;
      const isCrouchMoving = st.crouch && !isSliding && moveMag >= 0.08;
      const isBowAiming =
        wSpec.id === 'compound_bow' && (this.bowDrawing || this.bowCharge > 0.08 || effectiveAds);
      const hasCrouchIdleClip = Boolean(
        this.rigged.actions.crouch_idle || this.rigged.actions.Human_CrouchIdle
      );

      // Grounded visual posture offsets:
      // - Tactical Slide clamped strictly to -0.06 dropY (boots NEVER sink underground!) + clean -0.22 crouch-slide tilt
      // - Crouch walk uses armed two-handed Human_Walk + grounded -0.05 dropY + forward torso tuck via applyTacticalAimPose
      const targetPitchLean =
        isSliding ? -0.22 : this.vaultTimer > 0 ? 0.28 : 0;
      const targetRollLean = isSliding ? this._slideTiltSign * 0.14 : 0;
      const targetDropY =
        isSliding
          ? -0.06
          : isCrouchMoving || (isCrouchIdle && !hasCrouchIdleClip)
          ? -0.05
          : 0;

      const poseRate = Math.min(1, dt * 14);
      this.visualPitchLean = THREE.MathUtils.lerp(this.visualPitchLean, targetPitchLean, poseRate);
      this.visualRollLean = THREE.MathUtils.lerp(this.visualRollLean, targetRollLean, poseRate);
      this.visualDropY = THREE.MathUtils.lerp(this.visualDropY, targetDropY, poseRate);

      this.rigged.root.position.set(this.position.x, this.position.y + this.visualDropY, this.position.z);
      this.rigged.root.rotation.order = 'YXZ';
      this.rigged.root.rotation.set(this.visualPitchLean, baseYaw, this.visualRollLean);

      // Never play unarmed Human_CrouchWalk (which swings an empty left hand while dragging rifles behind the hip!):
      // drive crouch movement and tactical slide with two-handed armed Human_Walk + grounded crouch posture!
      let desiredAnim: SurvivorAnimKey | 'crouch_idle';
      if (this.reloadTimer > 0) {
        desiredAnim = 'reload';
      } else if (isBowAiming) {
        desiredAnim = 'bow';
      } else if (isSliding) {
        desiredAnim = 'walk';
      } else if (isCrouchIdle) {
        desiredAnim = hasCrouchIdleClip ? 'crouch_idle' : 'idle';
      } else if (isCrouchMoving) {
        desiredAnim = 'walk';
      } else if (moveMag < 0.12) {
        desiredAnim = 'idle';
      } else if (wantsSprint) {
        desiredAnim = 'run';
      } else {
        desiredAnim = 'walk';
      }

      const bowAction =
        this.rigged.actions.bow ??
        this.rigged.actions.Bow ??
        this.rigged.actions.Human_BowDraw ??
        null;
      if (desiredAnim !== 'bow' && bowAction) {
        if (bowAction.paused) bowAction.paused = false;
        if (bowAction.timeScale !== 1) bowAction.timeScale = 1;
      }

      this.playSurvivorAnim(desiredAnim, 0.14, false);

      let mixerSpeed = 1.0;
      if (isSliding && desiredAnim === 'walk') {
        mixerSpeed = 0.25;
      } else if (isCrouchMoving && desiredAnim === 'walk') {
        mixerSpeed = 0.78;
      } else if (desiredAnim === 'bow') {
        mixerSpeed = 0.9;
      }

      // Clamp Leo's Human_BowDraw (0..0.48s overhead quiver reach, 0.54s nock, 0.95s cheek-anchored full draw)
      // Keep paused = false with timeScale = 0 so weight fades advance cleanly without looping overhead.
      if (desiredAnim === 'bow' && bowAction) {
        const clipDur = Math.max(0.2, bowAction.getClip().duration);
        const nockTime = clipDur * 0.54;
        const peakDrawTime = clipDur * 0.95;
        let targetTime: number;
        if (this.bowCharge >= 0.78) {
          targetTime = THREE.MathUtils.lerp(
            clipDur * 0.92,
            peakDrawTime,
            THREE.MathUtils.clamp((this.bowCharge - 0.78) / 0.22, 0, 1)
          );
        } else if (this.bowDrawing || this.bowCharge > 0.04) {
          const drawFrac = THREE.MathUtils.clamp(this.bowCharge / 0.78, 0, 1);
          targetTime = THREE.MathUtils.lerp(nockTime, clipDur * 0.92, drawFrac);
        } else if (effectiveAds && this.fireCooldown > 0) {
          // Post-shot recovery while staying in ADS: hold nocked ready cleanly without looping overhead
          targetTime = nockTime;
        } else {
          // Holding TPP ADS: hold steady full-draw aim cleanly without looping
          targetTime = peakDrawTime;
        }
        bowAction.time = targetTime;
        bowAction.paused = false;
        bowAction.timeScale = 0;
      }

      // EXORCIST SPINE PREVENTION: ONLY restore -> mixer.update -> save -> applyTacticalAimPose
      // when dt > 0 && !isPaused (so frozen/paused frames NEVER accumulate additive spine pitch!)
      const mixerDt = dt * mixerSpeed;
      if (dt > 0 && !isPaused && mixerDt > 0) {
        if (this.hasSavedPreAimPose) {
          if (this.rigged.spineBone) this.rigged.spineBone.quaternion.copy(this._preAimSpineQ);
          if (this.rigged.spine2Bone) this.rigged.spine2Bone.quaternion.copy(this._preAimSpine2Q);
          if (this.rigged.headBone) this.rigged.headBone.quaternion.copy(this._preAimHeadQ);
          if (this.rigged.leftArmBone) this.rigged.leftArmBone.quaternion.copy(this._preAimLeftArmQ);
          if (this.rigged.leftForeArmBone) this.rigged.leftForeArmBone.quaternion.copy(this._preAimLeftForeArmQ);
          if (this.rigged.leftHandBone) this.rigged.leftHandBone.quaternion.copy(this._preAimLeftHandQ);
          if (this.rigged.rightArmBone) this.rigged.rightArmBone.quaternion.copy(this._preAimRightArmQ);
          if (this.rigged.rightForeArmBone) this.rigged.rightForeArmBone.quaternion.copy(this._preAimRightForeArmQ);
        }

        this.rigged.mixer.update(mixerDt);

        if (this.rigged.spineBone) this._preAimSpineQ.copy(this.rigged.spineBone.quaternion);
        if (this.rigged.spine2Bone) this._preAimSpine2Q.copy(this.rigged.spine2Bone.quaternion);
        if (this.rigged.headBone) this._preAimHeadQ.copy(this.rigged.headBone.quaternion);
        if (this.rigged.leftArmBone) this._preAimLeftArmQ.copy(this.rigged.leftArmBone.quaternion);
        if (this.rigged.leftForeArmBone) this._preAimLeftForeArmQ.copy(this.rigged.leftForeArmBone.quaternion);
        if (this.rigged.leftHandBone) this._preAimLeftHandQ.copy(this.rigged.leftHandBone.quaternion);
        if (this.rigged.rightArmBone) this._preAimRightArmQ.copy(this.rigged.rightArmBone.quaternion);
        if (this.rigged.rightForeArmBone) this._preAimRightForeArmQ.copy(this.rigged.rightForeArmBone.quaternion);
        this.hasSavedPreAimPose = true;

        this.assets.applyTacticalAimPose(
          this.rigged,
          this.cameraCtrl.pitch,
          this.cameraCtrl.recoilPitch,
          isCrouching
        );
      }
    }

    // Update detailed First-Person Viewmodel (recoil kick, reload mag eject, muzzle flash star, sway, steady breath, bow charge)
    if (this.activeWeaponFpsRig) {
      const reloadRatio =
        this.reloadTimer > 0 ? THREE.MathUtils.clamp(this.reloadTimer / wSpec.reloadTime, 0, 1) : 0;
      const steadyActive = this.steadyBreathTimer > 0;
      this.activeWeaponFpsRig.steadyBreathActive = steadyActive;
      this.activeWeaponFpsRig.setBowCharge(wSpec.id === 'compound_bow' ? this.bowCharge : 0);
      this.activeWeaponFpsRig.update(
        dt,
        this.cameraCtrl.recoilPitch,
        reloadRatio,
        effectiveAds,
        moveMag,
        timeSec,
        steadyActive
      );
    }

    // Update weapon-mounted flashlight
    this.flashlight.visible = this.flashlightOn;
    if (this.flashlightOn) {
      this.flashlight.position.set(this.position.x, this.position.y + 1.48, this.position.z);
      this.flashlight.target.position.set(
        this.position.x + this.forward.x * 16,
        this.position.y + 1.0 + Math.sin(this.cameraCtrl.pitch) * 10,
        this.position.z + this.forward.z * 16
      );
      this.flashlight.target.updateMatrixWorld();
    }

    // 15. Update Active Camera (passing survivor adsSpeedMult & effectiveAds!)
    this.cameraCtrl.adsSpeedMultiplier = this.profile.adsSpeedMult;
    this.cameraCtrl.update(
      dt,
      this.position,
      this.yaw,
      effectiveAds,
      wSpec.adsFovMult,
      st.crouch || this.slideTimer > 0,
      physics,
      moveMag,
      timeSec,
      this.profile.adsSpeedMult
    );
  }

  /**
   * Leo "Ghost" Compound Bow draw-charge handler:
   * - Holding explicit ADS pre-draws the bow string (0..1) with audio creak; tapping Fire releases immediately at current charge!
   * - Holding Fire (hipfire, ADS, or 1-Tap ADS Fire on touch) draws the bow smoothly while zooming into the open 3-pin sight ring;
   *   releasing Fire OR holding briefly past full draw fires a crisp precision arrow (up to 1.35x charge bonus!).
   * - Quick tap-fire still fires cleanly on release so mobile/touch ergonomics remain snappy.
   */
  private updateCompoundBowFiring(
    dt: number,
    wState: WeaponRuntimeState,
    wSpec: WeaponSpec,
    st: ExtendedInputState,
    effectiveAds: boolean,
    rawFiring: boolean,
    physics: PhysicsWorld,
    input: UnifiedInput,
    arena?: ArenaData
  ): void {
    if (this.reloadTimer > 0 || this.fireCooldown > 0) {
      return;
    }

    if (wState.mag <= 0) {
      if ((st.fireJustPressed || rawFiring) && wState.reserve > 0) {
        this.reloadTimer = wSpec.reloadTime;
        this.audio.playReload();
      }
      this.resetBowDrawState();
      return;
    }

    const drawRate = 1 / 0.54; // Full draw in 0.54s

    // Explicit ADS pre-draw + instant shot on fire press (does NOT short-circuit 1-Tap ADS hold-to-draw!)
    if (st.ads && !this.bowDrawing) {
      if (!this.bowDrawAudioPlayed) {
        this.audio.playBowDraw();
        this.bowDrawAudioPlayed = true;
      }
      this.bowCharge = Math.min(1.0, this.bowCharge + dt * drawRate);
      if (st.fireJustPressed) {
        const charge = this.bowCharge;
        this.fireWeapon(wState, wSpec, true, physics, input, arena, charge);
        this.resetBowDrawState();
        return;
      }
    }

    // Hold-fire draw & release (works seamlessly for mouse, gamepad RT, and mobile 1-Tap ADS FIRE+DRAG)
    if (rawFiring) {
      if (!this.bowDrawing) {
        this.bowDrawing = true;
        this.bowFullHoldTimer = 0;
        if (!this.bowDrawAudioPlayed) {
          this.audio.playBowDraw();
          this.bowDrawAudioPlayed = true;
        }
        // Start with small base charge so quick taps feel crisp
        this.bowCharge = Math.max(this.bowCharge, 0.12);
      } else {
        this.bowCharge = Math.min(1.0, this.bowCharge + dt * drawRate);
        if (this.bowCharge >= 0.999) {
          this.bowFullHoldTimer += dt;
          // Auto-release after holding full draw briefly (great for touch/gamepad ergonomics!)
          if (this.bowFullHoldTimer >= 0.34) {
            const charge = this.bowCharge;
            this.fireWeapon(wState, wSpec, effectiveAds, physics, input, arena, charge);
            this.resetBowDrawState();
            return;
          }
        }
      }
    } else if (this.bowDrawing) {
      // Released trigger -> fire precision arrow at accumulated draw charge!
      const charge = this.bowCharge;
      this.fireWeapon(wState, wSpec, effectiveAds, physics, input, arena, charge);
      this.resetBowDrawState();
      return;
    } else if (st.fireJustPressed) {
      // Crisp single-frame tap-fire (touch ergonomics / synthetic quick-tap)
      this.fireWeapon(wState, wSpec, effectiveAds, physics, input, arena, Math.max(0.15, this.bowCharge));
      this.resetBowDrawState();
      return;
    } else if (!st.ads && this.bowCharge > 0) {
      // Smoothly let down bowstring if player cancels ADS without firing
      this.bowCharge = Math.max(0, this.bowCharge - dt * 2.8);
      if (this.bowCharge <= 0.01) {
        this.bowCharge = 0;
        this.bowDrawAudioPlayed = false;
      }
    }
  }

  private resolveFootstepSurface(arena?: ArenaData): FootstepSurface {
    if (arena?.id === 'ward5') return 'tile';
    if (arena?.id === 'sektor9') {
      return this.position.y > 0.7 ? 'metal' : 'asphalt';
    }
    // Sector 7: elevated concrete helipad -> asphalt; central ballast switchyard tracks -> gravel
    if (this.position.y > 0.2) return 'asphalt';
    if (Math.abs(this.position.z) < 18 && Math.abs(this.position.x) < 48) return 'gravel';
    return 'asphalt';
  }

  /**
   * Computes the exact fixed center-screen aim ray origin & unit direction shared identically
   * by both `checkAimOverEnemy()` (`targetInCrosshair`) and `fireWeapon()` (zero allocations).
   */
  private computeCenterAimRay(outOrigin: THREE.Vector3, outDir: THREE.Vector3): void {
    if (this.cameraCtrl.mode === 'fps' || this.cameraCtrl.mode === 'tps') {
      this.cameraCtrl.perspCamera.getWorldPosition(outOrigin);
      this.cameraCtrl.perspCamera.getWorldDirection(outDir);
      if (this.cameraCtrl.mode === 'tps') {
        const toPlayer =
          (this.position.x - outOrigin.x) * outDir.x +
          (this.position.z - outOrigin.z) * outDir.z;
        const advance = Math.max(0, toPlayer - 0.15);
        outOrigin.addScaledVector(outDir, advance);
      }
    } else {
      outOrigin.set(this.position.x, this.position.y + 1.38, this.position.z);
      outDir.copy(this.forward);
    }
  }

  /**
   * Exact analytic 3D ray vs finite vertical cylinder intersection (slab test: handles horizontal,
   * elevated watchtower, and steep downward angles with zero edge cases and zero allocations).
   */
  private intersectVerticalCylinder(
    ox: number,
    oy: number,
    oz: number,
    dx: number,
    dy: number,
    dz: number,
    cx: number,
    cz: number,
    yMin: number,
    yMax: number,
    radius: number,
    minT: number,
    maxT: number
  ): number {
    const rx = ox - cx;
    const rz = oz - cz;
    const a2 = dx * dx + dz * dz;
    let tx0 = -Infinity;
    let tx1 = Infinity;
    if (a2 > 1e-8) {
      const b2 = rx * dx + rz * dz;
      const c2 = rx * rx + rz * rz - radius * radius;
      const disc = b2 * b2 - a2 * c2;
      if (disc < 0) return -1;
      const sqrtD = Math.sqrt(disc);
      tx0 = (-b2 - sqrtD) / a2;
      tx1 = (-b2 + sqrtD) / a2;
    } else if (rx * rx + rz * rz > radius * radius) {
      return -1;
    }

    let ty0 = -Infinity;
    let ty1 = Infinity;
    if (Math.abs(dy) > 1e-8) {
      const invDy = 1 / dy;
      const tA = (yMin - oy) * invDy;
      const tB = (yMax - oy) * invDy;
      ty0 = tA < tB ? tA : tB;
      ty1 = tA < tB ? tB : tA;
    } else if (oy < yMin || oy > yMax) {
      return -1;
    }

    const tEnter = Math.max(tx0, ty0, minT);
    const tExit = Math.min(tx1, ty1, maxT);
    return tEnter <= tExit ? tEnter : -1;
  }

  /**
   * Honest visual-matched 3-zone anatomical raycast against all living hostile actors:
   * - Head Sphere (`headRadius` = 0.27m standard, centered at 0.87× height matching skull/helmet)
   * - Upper Torso / Shoulders Cylinder (`torsoRadius` = 0.44m standard, [0.42..0.82]× height)
   * - Lower Body / Legs Cylinder (`0.78× torsoRadius`, [0.00..0.45]× height, exposing Shield shins < 0.52m)
   * ZERO invisible air padding (`mobileHitboxPadding = 0.0`) — shared identically by crosshair & bullets!
   */
  private intersectActorsHonest(
    origin: THREE.Vector3,
    dir: THREE.Vector3,
    minT: number,
    maxT: number,
    isTopDown: boolean,
    isAds: boolean
  ): boolean {
    const ox = origin.x;
    const oy = origin.y;
    const oz = origin.z;
    const dx = dir.x;
    const dy = dir.y;
    const dz = dir.z;

    // Non-negotiable honesty invariant: ZERO off-mesh phantom padding on mobile OR desktop!
    const mobileHitboxPadding = 0.0;

    let bestDist = maxT;
    let hitActor: CombatActor | null = null;
    let hitHeadshot = false;
    let hitRelY = 0;

    for (let i = 0; i < this.factions.actors.length; i++) {
      const a = this.factions.actors[i];
      if (!a.alive || a.faction === 'PLAYER_IMMUNE') continue;

      const ax = a.position.x;
      const ay = a.position.y;
      const az = a.position.z;
      const h = a.height;

      // Exact per-archetype honest visual hitbox radii from src/config/enemies.ts
      const dims = getEnemyHitboxByName(a.name);
      const torsoR = (dims ? dims.torsoRadius : Math.min(0.46, a.radius * 0.92)) + mobileHitboxPadding;
      const headR = (dims ? dims.headRadius : Math.min(0.28, a.radius * 0.56)) + mobileHitboxPadding;
      const legR = torsoR * 0.78;

      // 1. Exact Ray vs Head Sphere (centered at 0.87× height -> top matches helmet/skull cleanly!)
      const headCy = ay + h * 0.87;
      const mx = ox - ax;
      const my = oy - headCy;
      const mz = oz - az;
      const hb = mx * dx + my * dy + mz * dz;
      const hc = mx * mx + my * my + mz * mz - headR * headR;
      const hDisc = hb * hb - hc;
      let headT = -1;
      if (hDisc >= 0) {
        const sqrtH = Math.sqrt(hDisc);
        let t = -hb - sqrtH;
        if (t < minT) t = -hb + sqrtH;
        if (t >= minT && t <= bestDist) {
          headT = t;
        }
      }

      // 2. Exact Ray vs Upper Torso / Shoulders Cylinder ([0.42..0.82]× height)
      const torsoT = this.intersectVerticalCylinder(
        ox,
        oy,
        oz,
        dx,
        dy,
        dz,
        ax,
        az,
        ay + h * 0.42,
        ay + h * 0.82,
        torsoR,
        minT,
        bestDist
      );

      // 3. Exact Ray vs Lower Body / Legs Cylinder ([0.00..0.45]× height)
      const legT = this.intersectVerticalCylinder(
        ox,
        oy,
        oz,
        dx,
        dy,
        dz,
        ax,
        az,
        ay,
        ay + h * 0.45,
        legR,
        minT,
        bestDist
      );

      let bodyT = -1;
      if (torsoT >= 0 && legT >= 0) {
        bodyT = torsoT < legT ? torsoT : legT;
      } else if (torsoT >= 0) {
        bodyT = torsoT;
      } else if (legT >= 0) {
        bodyT = legT;
      }

      // Resolve closest honest zone (head wins ties within 0.08m so shoulder top doesn't steal face shots)
      let actorT = -1;
      let isHead = false;
      if (headT >= 0 && (bodyT < 0 || headT <= bodyT + 0.08)) {
        actorT = headT;
        isHead = true;
      } else if (bodyT >= 0) {
        actorT = bodyT;
        isHead = false;
      }

      if (actorT >= 0 && actorT <= bestDist) {
        const hitX = ox + dx * actorT;
        const hitY = oy + dy * actorT;
        const hitZ = oz + dz * actorT;
        if (!isHead && isTopDown && isAds) {
          const coreDist = Math.hypot(hitX - ax, hitZ - az);
          if (coreDist <= headR * 0.85) {
            isHead = true;
          }
        }
        bestDist = actorT;
        hitActor = a;
        hitHeadshot = isHead;
        hitRelY = hitY - ay;
      }
    }

    this._rayHitScratch.hit = hitActor !== null;
    this._rayHitScratch.actor = hitActor;
    this._rayHitScratch.dist = bestDist;
    this._rayHitScratch.isHeadshot = hitHeadshot;
    this._rayHitScratch.relY = hitRelY;
    return hitActor !== null;
  }

  private checkAimOverEnemy(physics: PhysicsWorld): boolean {
    this.computeCenterAimRay(this._aimOrigin, this._aimDir);
    const maxRange = this.currentWeaponSpec.range;
    const wallDist = physics.raycastStatic(this._aimOrigin, this._aimDir, maxRange);
    const isTopDown = this.cameraCtrl.mode === 'elevated' || this.cameraCtrl.mode === 'ortho';
    return this.intersectActorsHonest(
      this._aimOrigin,
      this._aimDir,
      0.2,
      wallDist,
      isTopDown,
      this.isAdsActive
    );
  }

  private fireWeapon(
    wState: WeaponRuntimeState,
    wSpec: WeaponSpec,
    isAds: boolean,
    physics: PhysicsWorld,
    input: UnifiedInput,
    arena?: ArenaData,
    bowCharge = 0
  ): void {
    wState.mag--;
    this.fireCooldown = 60 / wSpec.fireRateRpm;

    // Emit realistic weapon acoustic signature (Bow 6m, Suppressed Pistol 10m, Vector 24m, Rifle 55m, Shotgun 62m)
    this.factions.emitSound(
      this.position,
      wSpec.noiseRadius * this.profile.noiseMult,
      wSpec.suppressed ? 0.4 : 1.0,
      'PLAYER_IMMUNE'
    );
    this.audio.playWeaponFire(wSpec.id, 1.0);

    // Tactile vertical recoil climb + smooth 65% recovery after 0.12s firing pause (no permanent ceiling climb!)
    const recoilMult = this.profile.recoilMult ?? 1.0;
    const kickAmt = wSpec.recoilKick * recoilMult;
    this.cameraCtrl.addRecoil(kickAmt * 0.65);
    if (this.cameraCtrl.mode === 'fps' || this.cameraCtrl.mode === 'tps') {
      const pitchKick = kickAmt * (isAds ? wSpec.adsRecoilMult : 0.72);
      const prevPitch = this.cameraCtrl.targetPitch;
      this.cameraCtrl.addLookInput(0, pitchKick, -1.08, 1.08);
      const actualClimb = Math.max(0, this.cameraCtrl.targetPitch - prevPitch);
      this.pendingRecoilPitch = Math.min(0.28, this.pendingRecoilPitch + actualClimb * wSpec.recoilRecoveryRatio);
      this.recoilRecoveryDelay = 0.12;
    }

    if (wSpec.id === 'compound_bow' && bowCharge > 0.2) {
      this.cameraCtrl.addFovPunch(-1.6 * bowCharge);
    }
    input.triggerRumble(
      wSpec.category === 'shotgun' ? 115 : 55,
      0.2,
      wSpec.category === 'shotgun' ? 0.65 : 0.35
    );

    // Compute exact fixed center-screen aim ray shared identically with targetInCrosshair
    this.computeCenterAimRay(this._aimOrigin, this._aimDir);

    // Exact visual tracer muzzle & brass shell ejection coordinates
    if (this.cameraCtrl.mode === 'fps' && this.activeWeaponFpsRig) {
      this.activeWeaponFpsRig.triggerFlash(1.0);
      this.activeWeaponFpsRig.muzzle.getWorldPosition(this._muzzlePos);
      if (wSpec.id !== 'compound_bow') {
        this.activeWeaponFpsRig.ejectionPort.getWorldPosition(this._ejectPos);
        this._camRight.crossVectors(this._aimDir, this._camUp).normalize();
        this.vfx.spawnShellCasing(this._ejectPos, this._camRight, this._camUp);
      }
    } else {
      const worldMuzzle = this.activeWeaponWorldModel?.getObjectByName('muzzle');
      if (worldMuzzle) {
        worldMuzzle.getWorldPosition(this._muzzlePos);
      } else {
        this._muzzlePos.set(
          this.position.x + this.forward.x * 0.78,
          this.position.y + 1.42,
          this.position.z + this.forward.z * 0.78
        );
      }
      if (wSpec.id !== 'compound_bow') {
        this._camRight.set(-Math.cos(this.yaw), 0, Math.sin(this.yaw));
        this.vfx.spawnShellCasing(this._muzzlePos, this._camRight, this._camUp);
      }
    }

    const bowChargeTighten = wSpec.id === 'compound_bow' ? 1 - bowCharge * 0.55 : 1.0;
    const bowChargeDamageMult = wSpec.id === 'compound_bow' ? 1.0 + bowCharge * 0.35 : 1.0;
    const baseSpread =
      (isAds ? wSpec.adsSpreadRad : wSpec.spreadRad) *
      (this.steadyBreathTimer > 0 ? 0.25 : 1.0) *
      bowChargeTighten;

    let anyBodyHit = false;
    let anyHeadshot = false;
    let anyKill = false;
    let anyHeadKill = false;
    let anyShieldBlock = false;
    let anyPropHit = false;

    const isTopDown = this.cameraCtrl.mode === 'elevated' || this.cameraCtrl.mode === 'ortho';

    for (let p = 0; p < wSpec.pellets; p++) {
      // Zero-allocation scratch pellet ray direction!
      this._pelletDir.copy(this._aimDir);
      this._pelletDir.x += (Math.random() - 0.5) * baseSpread * 2;
      this._pelletDir.y +=
        (Math.random() - 0.5) * baseSpread * (isTopDown ? 0.35 : 2.0);
      this._pelletDir.z += (Math.random() - 0.5) * baseSpread * 2;
      this._pelletDir.normalize();

      // 1. BVH static environment hit test FIRST (guarantees bullets NEVER pierce walls!)
      const staticHit = physics.raycastStaticDetailed(
        this._aimOrigin,
        this._pelletDir,
        wSpec.range,
        this._staticHit
      );
      const wallDist = staticHit ? this._staticHit.distance : wSpec.range;
      if (staticHit) {
        this._hitPoint.copy(this._staticHit.point);
      }

      // 2. Honest visual-matched 3-zone anatomical hit test (ZERO phantom air padding!)
      const actorHit = this.intersectActorsHonest(
        this._aimOrigin,
        this._pelletDir,
        0.2,
        wallDist,
        isTopDown,
        isAds
      );
      const bestDist = actorHit ? this._rayHitScratch.dist : wallDist;
      const hitActor = actorHit ? this._rayHitScratch.actor : null;
      const isHeadshot = actorHit ? this._rayHitScratch.isHeadshot : false;
      const hitRelY = actorHit ? this._rayHitScratch.relY : 0;

      // Zero-allocation scratch endpoint!
      this._endPoint.copy(this._aimOrigin).addScaledVector(this._pelletDir, bestDist);

      const showWorldFlash = p === 0 && wSpec.muzzleFlash && this.cameraCtrl.mode !== 'fps';
      this.vfx.spawnTracer(this._muzzlePos, this._endPoint, wSpec.tracerColor, showWorldFlash);
      if (p === 0 && wSpec.muzzleFlash && this.cameraCtrl.mode === 'fps') {
        // Fixed stuck FPS muzzle light: always trigger with guaranteed decay duration!
        this.vfx.triggerMuzzleLight(this._muzzlePos, 0xffbc58, 8.5, 0.05);
      }

      const falloffMult = computeFalloffMultiplier(wSpec, bestDist);

      if (hitActor) {
        const wasAlive = hitActor.alive;
        let dmg = wSpec.damage * falloffMult * bowChargeDamageMult;

        // Detect authoritative frontal shield block (matches HumanSquadAI's exact frontal check & exposed-shin < 0.52m rule!)
        let frontalShieldBlocked = false;
        if (hitActor.hasFrontalShield && !isHeadshot && hitRelY >= 0.52) {
          const dx = this.position.x - hitActor.position.x;
          const dz = this.position.z - hitActor.position.z;
          const len = Math.hypot(dx, dz);
          if (len > 0.05) {
            const dot = (dx / len) * hitActor.forward.x + (dz / len) * hitActor.forward.z;
            frontalShieldBlocked = dot > 0.35;
          }
        }

        if (isHeadshot) {
          dmg *= wSpec.headshotMult + this.profile.headshotBonus + (this.steadyBreathTimer > 0 ? 0.35 : 0);
        } else if (hitRelY < 0.52 && !hitActor.hasFrontalShield) {
          // Lower-limb hit zone (0.82x on unshielded targets; Shield Enforcers receive full dmg so HumanSquadAI applies 0.90x + 1.4s shin stagger!)
          dmg *= 0.82;
        }

        // Pass FULL calculated damage + exact hitPos + `this.actor` (7th arg) so HumanSquadAI & ZombieAI
        // handle Shield block/shin-stagger, Brute back weakspot, Specimen-0 dorsal Phase-2, and Warden vents authoritatively!
        hitActor.takeDamage(
          dmg,
          'PLAYER_IMMUNE',
          this.profile.callsign,
          this._endPoint,
          isHeadshot,
          wSpec.staggerPower,
          this.actor
        );

        const killed = wasAlive && !hitActor.alive;
        if (killed) {
          anyKill = true;
          if (isHeadshot) anyHeadKill = true;
          // Automatic +1 arrow recovery on Compound Bow kills within 22m so archers never run dry!
          if (wSpec.id === 'compound_bow' && bestDist <= 22.0 && wState.reserve < wSpec.maxReserve) {
            wState.reserve = Math.min(wSpec.maxReserve, wState.reserve + 1);
            this.onStatusToast?.('+1 ARROW RECOVERED');
          }
        }
        if (frontalShieldBlocked) {
          anyShieldBlock = true;
        } else {
          anyBodyHit = true;
          if (isHeadshot) anyHeadshot = true;
        }
      } else {
        // 3. Test Shootable Floodlights & Destructible World Props (barrels / wooden crates)
        let handledWorldTarget = false;
        if (arena) {
          handledWorldTarget = this.tryHitShootableLight(arena, bestDist);
          if (!handledWorldTarget) {
            const propDmg = wSpec.damage * falloffMult * bowChargeDamageMult;
            handledWorldTarget = this.tryHitDestructibleProp(arena, staticHit, wallDist, propDmg);
          }
          if (handledWorldTarget) {
            anyPropHit = true;
          }
        }

        if (!handledWorldTarget && wallDist < wSpec.range) {
          this.vfx.spawnBurst(this._endPoint, 0xffc864, 5, 5.2, 0.65);
          if (p < 2) this.vfx.spawnImpactDecal(this._endPoint, this._pelletDir);
          this.onWorldHit?.(this._endPoint);
        }
      }
    }

    // Authoritative hitmarker kind & audio feedback priority
    const now = performance.now();
    if (anyHeadKill) {
      this.lastHitKind = 'headkill';
      this.lastHitTime = now;
      this.hitMarkerTimer = 0.28;
      this.hitMarkerHeadshot = true;
      this.audio.playKillConfirm(true);
    } else if (anyKill) {
      this.lastHitKind = 'kill';
      this.lastHitTime = now;
      this.hitMarkerTimer = 0.24;
      this.hitMarkerHeadshot = false;
      this.audio.playKillConfirm(false);
    } else if (anyHeadshot) {
      this.lastHitKind = 'head';
      this.lastHitTime = now;
      this.hitMarkerTimer = 0.2;
      this.hitMarkerHeadshot = true;
      this.audio.playHitMarker(true);
    } else if (anyBodyHit) {
      this.lastHitKind = 'body';
      this.lastHitTime = now;
      this.hitMarkerTimer = 0.18;
      this.hitMarkerHeadshot = false;
      this.audio.playHitMarker(false);
    } else if (anyShieldBlock) {
      this.lastHitKind = 'shield';
      this.lastHitTime = now;
      this.hitMarkerTimer = 0.2;
      this.hitMarkerHeadshot = false;
    } else if (anyPropHit) {
      this.lastHitKind = 'body';
      this.lastHitTime = now;
      this.hitMarkerTimer = 0.14;
      this.hitMarkerHeadshot = false;
      this.audio.playHitMarker(false);
    }

    // Auto-reload on bow after shot
    if (wSpec.id === 'compound_bow' && wState.mag === 0 && wState.reserve > 0) {
      this.reloadTimer = wSpec.reloadTime;
    }
  }

  private tryHitShootableLight(arena: ArenaData, maxDist: number): boolean {
    const lights = arena.shootableLights;
    if (!lights || lights.length === 0) return false;

    for (let i = 0; i < lights.length; i++) {
      const light = lights[i];
      if (!light.alive) continue;
      const ox = light.position.x - this._aimOrigin.x;
      const oy = light.position.y - this._aimOrigin.y;
      const oz = light.position.z - this._aimOrigin.z;
      const proj = ox * this._pelletDir.x + oy * this._pelletDir.y + oz * this._pelletDir.z;
      if (proj < 0.3 || proj > maxDist + 0.65) continue;

      const px = this._aimOrigin.x + this._pelletDir.x * proj;
      const py = this._aimOrigin.y + this._pelletDir.y * proj;
      const pz = this._aimOrigin.z + this._pelletDir.z * proj;
      const dx = px - light.position.x;
      const dy = py - light.position.y;
      const dz = pz - light.position.z;
      const hitRad = Math.max(0.55, light.radius + 0.32);
      if (dx * dx + dy * dy + dz * dz <= hitRad * hitRad) {
        if (arena.shatterLight(light.id)) {
          this.vfx.spawnBurst(light.position, 0xd8f0ff, 16, 6.8, 1.05);
          this.audio.playShieldRicochet(light.position);
          this.factions.emitSound(light.position, 14, 0.5, 'PLAYER_IMMUNE', false);
          this.onLightShattered?.(light.position, light.id);
          this.onStatusToast?.('FLOODLIGHT SHATTERED — SHADOW ZONE CREATED');
          return true;
        }
      }
    }
    return false;
  }

  private tryHitDestructibleProp(
    arena: ArenaData,
    staticHit: boolean,
    wallDist: number,
    damage: number
  ): boolean {
    const props = arena.destructibles;
    if (!props || props.length === 0) return false;

    // Fast path: direct BVH userData match on per-prop collision proxy!
    const bvhPropId =
      staticHit && this._staticHit.mesh
        ? (this._staticHit.mesh.userData?.destructibleId as string | undefined)
        : undefined;
    if (bvhPropId) {
      return this.applyDamageToDestructible(arena, bvhPropId, damage, this._staticHit.point, 0);
    }

    // Fallback ray-cylinder test for arenas without per-prop userData tagging
    let bestProp: DestructibleProp | null = null;
    let bestProj = wallDist + 0.45;
    for (let i = 0; i < props.length; i++) {
      const prop = props[i];
      if (!prop.alive) continue;
      const ox = prop.position.x - this._aimOrigin.x;
      const oy = prop.position.y - this._aimOrigin.y;
      const oz = prop.position.z - this._aimOrigin.z;
      const proj = ox * this._pelletDir.x + oy * this._pelletDir.y + oz * this._pelletDir.z;
      if (proj < 0.25 || proj > bestProj) continue;

      const px = this._aimOrigin.x + this._pelletDir.x * proj;
      const py = this._aimOrigin.y + this._pelletDir.y * proj;
      const pz = this._aimOrigin.z + this._pelletDir.z * proj;
      const horiz = Math.hypot(px - prop.position.x, pz - prop.position.z);
      const halfH = prop.height * 0.55 + 0.15;
      if (horiz <= prop.radius + 0.28 && Math.abs(py - prop.position.y) <= halfH) {
        bestProj = proj;
        bestProp = prop;
      }
    }

    if (bestProp) {
      return this.applyDamageToDestructible(arena, bestProp.id, damage, this._endPoint, 0);
    }
    return false;
  }

  private applyDamageToDestructible(
    arena: ArenaData,
    propId: string,
    damage: number,
    hitPos: THREE.Vector3,
    chainDepth: number
  ): boolean {
    const res = arena.damageDestructible(propId, damage);
    if (!res) return false;

    const { destroyed, prop } = res;
    if (!destroyed) {
      this.vfx.spawnBurst(hitPos, prop.kind === 'barrel' ? 0xff9b38 : 0xc69b6d, 7, 5.2, 0.8);
      return true;
    }

    if (prop.kind === 'barrel' || prop.explosive) {
      this.triggerBarrelExplosion(prop, arena, chainDepth);
    } else {
      // Breakable wooden supply crate -> wood splinters + instant bonus pickup drop!
      this.vfx.spawnBurst(prop.position, 0xc49562, 16, 6.2, 1.15);
      this.audio.playPickup();
      this.onCrateDestroyed?.(prop.position);
    }
    return true;
  }

  private triggerBarrelExplosion(prop: DestructibleProp, arena: ArenaData, chainDepth: number): void {
    const blastPos = prop.position;
    const blastRadius = prop.blastRadius ?? 7.5;
    const blastDamage = prop.blastDamage ?? 210;

    this.vfx.spawnShockwaveRing(blastPos, blastRadius, 0xff5a1f, 0.52);
    this.vfx.spawnBurst(blastPos, 0xff7722, 26, 9.5, 1.55);
    this.vfx.spawnBurst(blastPos, 0xffd266, 14, 12.0, 1.0);
    this.vfx.triggerMuzzleLight(blastPos, 0xff7722, 14.0, 0.16);
    this.audio.playBarrelExplosion(blastPos);

    // Distance-scaled camera shake
    const playerDist = this.position.distanceTo(blastPos);
    if (playerDist < 32) {
      this.cameraCtrl.addShake(Math.max(0.1, 0.36 * (1 - playerDist / 32)));
    }

    // 65m acoustic lure drawing BOTH Infected swarms & Purge Corps squads!
    this.factions.emitSound(blastPos, 65, 2.0, 'PLAYER_IMMUNE', false);

    // AoE damage to BOTH Infected AND Purge Corps (and capped self-splash if standing right next to barrel)
    let killedAny = false;
    for (let i = 0; i < this.factions.actors.length; i++) {
      const a = this.factions.actors[i];
      if (!a.alive) continue;
      const d = a.position.distanceTo(blastPos);
      if (a.faction === 'PLAYER_IMMUNE') {
        if (d < blastRadius * 0.55) {
          const splash = 36 * (1 - d / (blastRadius * 0.55));
          this.applyDamage(splash, 'PLAYER_IMMUNE', 'Fuel Drum Blast', blastPos, false, undefined, 'blast');
          this._knockScratch.subVectors(this.position, blastPos);
          this._knockScratch.y = 0;
          this.applyStagger(0.7, 0.35, this._knockScratch);
        }
        continue;
      }
      if (d < blastRadius) {
        const wasAlive = a.alive;
        const fall = 1 - (d / blastRadius) * 0.62;
        a.takeDamage(blastDamage * fall, 'PLAYER_IMMUNE', this.profile.callsign, a.position, false, 1.6, this.actor);
        if (wasAlive && !a.alive) killedAny = true;
      }
    }

    if (killedAny) {
      this.lastHitKind = 'kill';
      this.lastHitTime = performance.now();
      this.hitMarkerTimer = 0.28;
      this.hitMarkerHeadshot = false;
      this.audio.playKillConfirm(false);
    }

    // Chain-reaction detonations on nearby barrels & shattering adjacent crates!
    if (chainDepth < 4) {
      this.damageDestructiblesInRadius(blastPos, blastRadius * 0.95, 145, arena, chainDepth + 1);
    }

    this.onBarrelExploded?.(blastPos, blastRadius);
    if (chainDepth === 0) {
      this.onStatusToast?.('FUEL BARREL DETONATED — 65m ACOUSTIC SHOCKWAVE');
    }
  }

  /**
   * Applies radial explosion damage to arena destructibles (used by chain-reaction barrels & Jax's shrapnel lures!).
   */
  public damageDestructiblesInRadius(
    center: THREE.Vector3,
    radius: number,
    maxDamage: number,
    arena?: ArenaData,
    chainDepth = 0
  ): void {
    const targetArena = arena ?? this.activeArena;
    if (!targetArena || !targetArena.destructibles.length) return;
    const rSq = radius * radius;
    for (let i = 0; i < targetArena.destructibles.length; i++) {
      const prop = targetArena.destructibles[i];
      if (!prop.alive) continue;
      const dx = prop.position.x - center.x;
      const dz = prop.position.z - center.z;
      const dSq = dx * dx + dz * dz;
      if (dSq <= rSq) {
        const fall = 1 - (Math.sqrt(dSq) / Math.max(0.1, radius)) * 0.55;
        this.applyDamageToDestructible(targetArena, prop.id, maxDamage * fall, prop.position, chainDepth);
      }
    }
  }

  private performMelee(input: UnifiedInput, physics: PhysicsWorld, arena?: ArenaData): void {
    this.meleeCooldown = 0.72;
    this.activeWeaponFpsRig?.triggerMeleeSlash();
    input.triggerRumble(85, 0.3, 0.5);

    this._meleeOrigin.set(this.position.x, this.position.y + 1.28, this.position.z);

    let hitAny = false;
    let killedAny = false;
    for (let i = 0; i < this.factions.actors.length; i++) {
      const a = this.factions.actors[i];
      if (!a.alive || a.faction === 'PLAYER_IMMUNE') continue;
      const dx = a.position.x - this.position.x;
      const dz = a.position.z - this.position.z;
      const dy = Math.abs(a.position.y - this.position.y);
      if (dy > 2.0) continue;
      const dist = Math.hypot(dx, dz);
      if (dist <= 2.65) {
        const dot = (dx * this.forward.x + dz * this.forward.z) / Math.max(0.01, dist);
        if (dot > 0.25) {
          // BVH Line-of-Sight check: NEVER slice through concrete walls or closed doors!
          this._meleeTarget.set(a.position.x, a.position.y + a.height * 0.55, a.position.z);
          if (!physics.hasLineOfSight(this._meleeOrigin, this._meleeTarget)) continue;

          const wasAlive = a.alive;
          a.takeDamage(65, 'PLAYER_IMMUNE', this.profile.callsign, this._meleeTarget, false, 1.4, this.actor);
          hitAny = true;
          if (wasAlive && !a.alive) killedAny = true;
        }
      }
    }

    // Allow combat knife to smash nearby wooden supply crates cleanly
    if (arena && arena.destructibles.length > 0) {
      for (let i = 0; i < arena.destructibles.length; i++) {
        const prop = arena.destructibles[i];
        if (!prop.alive || prop.kind !== 'crate') continue;
        const dx = prop.position.x - this.position.x;
        const dz = prop.position.z - this.position.z;
        const dist = Math.hypot(dx, dz);
        if (dist <= 2.45) {
          const dot = (dx * this.forward.x + dz * this.forward.z) / Math.max(0.01, dist);
          if (dot > 0.3) {
            this.applyDamageToDestructible(arena, prop.id, 65, prop.position, 0);
            hitAny = true;
          }
        }
      }
    }

    // Play hitmarker/kill audio ONLY when a target is actually hit (never on empty-air whiff!)
    if (killedAny) {
      this.lastHitKind = 'kill';
      this.lastHitTime = performance.now();
      this.hitMarkerTimer = 0.24;
      this.hitMarkerHeadshot = false;
      this.audio.playKillConfirm(false);
    } else if (hitAny) {
      this.lastHitKind = 'body';
      this.lastHitTime = performance.now();
      this.hitMarkerTimer = 0.18;
      this.hitMarkerHeadshot = false;
      this.audio.playHitMarker(false);
    }
  }

  private handleShockTrapTrigger = (trapPos: THREE.Vector3): void => {
    const zapRadius = 4.6;
    this.audio.playShockZap(trapPos);
    this.factions.emitSound(trapPos, 24, 0.9, 'PLAYER_IMMUNE', false);

    let zappedCount = 0;
    let killedAny = false;
    for (let i = 0; i < this.factions.actors.length; i++) {
      const a = this.factions.actors[i];
      if (!a.alive || a.faction === 'PLAYER_IMMUNE') continue;
      const dx = a.position.x - trapPos.x;
      const dz = a.position.z - trapPos.z;
      const dist = Math.hypot(dx, dz);
      if (dist <= zapRadius && Math.abs(a.position.y - trapPos.y) < 2.6) {
        const wasAlive = a.alive;
        const fall = 1 - (dist / zapRadius) * 0.4;
        a.takeDamage(115 * fall, 'PLAYER_IMMUNE', this.profile.callsign, a.position, false, 1.5, this.actor);
        a.applyStun?.(2.6);
        zappedCount++;
        if (wasAlive && !a.alive) killedAny = true;
      }
    }

    if (killedAny) {
      this.lastHitKind = 'kill';
      this.lastHitTime = performance.now();
      this.hitMarkerTimer = 0.26;
      this.hitMarkerHeadshot = false;
      this.audio.playKillConfirm(false);
    } else if (zappedCount > 0) {
      this.lastHitKind = 'body';
      this.lastHitTime = performance.now();
      this.hitMarkerTimer = 0.2;
      this.hitMarkerHeadshot = false;
      this.audio.playHitMarker(false);
    }
    this.onStatusToast?.(
      zappedCount > 0
        ? `SHOCK-WIRE TRAP DETONATED — ${zappedCount} TARGET${zappedCount > 1 ? 'S' : ''} STUNNED!`
        : 'SHOCK-WIRE TRAP TRIGGERED!'
    );
  };

  private activateSurvivorPerk(input: UnifiedInput): void {
    this.perkCooldown = this.profile.activeCooldown;
    input.triggerRumble(110, 0.4, 0.4);

    switch (this.profile.activeId) {
      case 'tactical_pulse':
        this.tacticalPulseTimer = 8.5;
        // Expanding 3D cyan radar ring + minimap reveal!
        this.vfx.spawnShockwaveRing(this.position, 48, 0x38bdf8, 0.9);
        this.vfx.spawnBurst(this.position, 0x38bdf8, 10, 4.2, 1.0);
        this.audio.playPickup();
        this.onStatusToast?.('TACTICAL PULSE — 3D RADAR WAVE & PATROL PING (8.5s)');
        break;
      case 'cbrn_visor_trap':
        // Decoupled cleanly from NVG toggle (Flashlight key T toggles Elena's CBRN Thermal/NVG Visor!)
        this._trapOrigin.set(
          this.position.x + this.forward.x * 0.65,
          this.position.y + 0.55,
          this.position.z + this.forward.z * 0.65
        );
        this._trapVel.set(this.forward.x * 4.2, 2.2, this.forward.z * 4.2);
        this.vfx.spawnProximityTrap(this._trapOrigin, {
          velocity: this._trapVel,
          triggerRadius: 3.4,
          duration: 45.0,
          armDelay: 0.45,
          ownerIsPlayer: true,
          onTrigger: this.handleShockTrapTrigger
        });
        this.audio.playFlareToss();
        this.onStatusToast?.('PROXIMITY SHOCK-WIRE TRAP ARMED (T FOR CBRN NVG VISOR)');
        break;
      case 'steady_breath':
        this.steadyBreathTimer = 6.5;
        if (this.activeWeaponFpsRig) {
          this.activeWeaponFpsRig.steadyBreathActive = true;
        }
        this.audio.playPickup();
        this.onStatusToast?.('STEADY BREATH — 0.1× SWAY, SILENT SPRINT & +35% CRIT');
        break;
      case 'biochem_surge':
        this.biochemSurgeTimer = 7.0;
        this.hp = Math.min(this.maxHp, this.hp + 35);
        this.actor.hp = this.hp;
        // Real 7.5m disorienting Bio-Chem Shroud cloud breaking Purge Corps LOS & disorienting enemies inside!
        this.vfx.spawnChemCloud(this.position, 7.5, 9.0, 0x2ec4b6);
        this.vfx.spawnShockwaveRing(this.position, 7.5, 0x2ec4b6, 0.55);
        this.vfx.spawnBurst(this.position, 0x2ec4b6, 16, 4.5, 1.4);
        this.factions.registerSmokeZone(this.position, 7.5, 9.0, true, 'PLAYER_IMMUNE');
        for (let i = 0; i < this.factions.actors.length; i++) {
          const a = this.factions.actors[i];
          if (!a.alive || a.faction === 'PLAYER_IMMUNE') continue;
          const dx = a.position.x - this.position.x;
          const dz = a.position.z - this.position.z;
          if (dx * dx + dz * dz <= 7.5 * 7.5) {
            a.applyDisorient?.(3.2);
          }
        }
        this.audio.playPickup();
        this.onStatusToast?.('BIO-CHEM SURGE — +35 HP, 1.45× RELOAD & 7.5m SHROUD CLOUD');
        break;
      case 'shrapnel_lure':
        this._muzzlePos.set(this.position.x, this.position.y + 1.4, this.position.z);
        this._flareVel.copy(this.forward).multiplyScalar(14.0);
        this._flareVel.y = 5.8;
        this.vfx.spawnFlare(this._muzzlePos, this._flareVel, true, true, 'lure_mine');
        this.audio.playFlareToss();
        this.onStatusToast?.('NOISE-MAKER SHRAPNEL LURE DEPLOYED — 3.2s DETONATION');
        break;
    }
  }

  public dispose(): void {
    this.hasSavedPreAimPose = false;
    if (this.rigged) {
      this.scene.remove(this.rigged.root);
      this.assets.disposeObjectHierarchy(this.rigged.root);
      this.rigged = null;
    }
    if (this.activeWeaponWorldModel && this.activeWeaponWorldModel.parent) {
      this.activeWeaponWorldModel.parent.remove(this.activeWeaponWorldModel);
      this.assets.disposeObjectHierarchy(this.activeWeaponWorldModel);
      this.activeWeaponWorldModel = null;
    }
    if (this.activeWeaponFpsRig && this.activeWeaponFpsRig.root.parent) {
      this.activeWeaponFpsRig.root.parent.remove(this.activeWeaponFpsRig.root);
      this.assets.disposeObjectHierarchy(this.activeWeaponFpsRig.root);
      this.activeWeaponFpsRig = null;
    }
    this.scene.remove(this.flashlight);
    this.scene.remove(this.flashlight.target);
    this.factions.unregisterActor(this.actor);
  }
}
