import * as THREE from 'three';
import {
  computeGearModifiers,
  loadGearBuffs,
  saveGearBuffs,
  type GearBuffModifiers,
  type GearBuffSelection
} from '../config/buffs';
import { getSurvivorById, type SurvivorId, type SurvivorProfile } from '../config/characters';
import { getEnemyHitboxByName } from '../config/enemies';
import { detectMobileDevice } from '../config/thermalPresets';
import { computeFalloffMultiplier, WEAPONS, type WeaponId, type WeaponSpec } from '../config/weapons';
import type {
  AssetLoader,
  RiggedActorInstance,
  TacticalLocomotionPose,
  WeaponGripFamily
} from '../engine/AssetLoader';
import { FootPhaseTracker } from '../animation/FootPhaseTracker';
import { LocomotionKinematics } from '../animation/LocomotionKinematics';
import { Spring3D } from '../animation/SecondarySpringSolver';
import { getReloadCheckpoints, type ReloadCheckpointFractions } from '../animation/WeaponGripSolver';
import type { AudioManager, FootstepSurface } from '../engine/AudioManager';
import type { VFXPool } from '../engine/ObjectPool';
import { isInsideFlatDistrict, isOnBridgeDeck, THEATER_LZS } from '../world/TerrainHeightfield';
import type {
  CoverProbeResult,
  PhysicsWorld,
  StaticRaycastHit,
  VaultCheckResult
} from '../engine/PhysicsWorld';
import type { UnifiedInput } from '../input/UnifiedInput';
import type { ArenaData, DestructibleProp } from '../world/ArenaTypes';
import type { CameraController, CameraStance } from './CameraController';
import type { CombatActor, FactionMatrix } from './FactionMatrix';
import {
  buildDetailedFpsViewmodel,
  disposeViewmodelProceduralTextures,
  getSurvivorFpsAppearance,
  type FpsWeaponRig
} from './ViewmodelBuilder';

function weaponIdToGripFamily(id: WeaponId): WeaponGripFamily {
  switch (id) {
    case 'benelli_m4':
      return 'shotgun_2h';
    case 'mp5a3':
    case 'vector_45':
      return 'smg_2h';
    case 'compound_bow':
      return 'bow_2h';
    case 'glock17_sup':
    case 'tactical_pistol':
      return 'pistol_2h';
    case 'barbed_crowbar':
      return 'melee_crowbar';
    default:
      return 'rifle_2h';
  }
}

export interface WeaponRuntimeState {
  id: WeaponId;
  mag: number;
  reserve: number;
  /** Battlefield-style sectioned reload checkpoint (`0=NONE, 1=MAG_OUT, 2=MAG_IN, 3=BOLT_RACK`) */
  reloadStage?: 0 | 1 | 2 | 3;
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
export type TacticalStateId =
  | 'idle'
  | 'run'
  | 'sprint'
  | 'slide'
  | 'crouch'
  | 'dodge_roll'
  | 'vault'
  | 'cover'
  | 'melee_light'
  | 'melee_heavy'
  | 'combat_action'
  | 'prone'
  | 'heal';

type SurvivorAnimKey = 'idle' | 'walk' | 'run' | 'crouch' | 'reload' | 'bow' | 'death';

type ExtendedInputState = UnifiedInput['state'] & {
  selectSlot0JustPressed?: boolean;
  selectSlot1JustPressed?: boolean;
  hipFirePressed?: boolean;
  firePressed?: boolean;
  slideJustPressed?: boolean;
};

type RiggedWithPlayAction = RiggedActorInstance & {
  playAction?: (name: string, fadeSec?: number, loopOnce?: boolean, forceInterrupt?: boolean) => boolean;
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
  public catalystTriageTimer = 0;
  public perkCooldown = 0;

  // Character Gear Buffs, Passive Plate Regen, Weapon Overclock & Temporary Combat Power-Ups
  public gearBuffs: GearBuffSelection = loadGearBuffs();
  public armorRegenActive = false;
  public timeSinceDamaged = 99;
  public weaponOverclockLevel: 0 | 1 | 2 = 0;
  public overdriveTimer = 0;
  public doubleDamageTimer = 0;
  public onCombatKill?: (info: {
    victimName: string;
    isHeadshot: boolean;
    isBoss: boolean;
    isSlideKill: boolean;
    victimFaction: string;
  }) => void;
  public onLowHpTrigger?: () => void;
  public onHitStop?: (durationSec: number) => void;
  private lowHpCalloutCooldown = 0;
  private readonly _gearMods: GearBuffModifiers = computeGearModifiers(this.gearBuffs);

  public weapons: [WeaponRuntimeState, WeaponRuntimeState];
  public activeSlot: 0 | 1 = 0;
  public reloadTimer = 0;
  /** Battlefield-style sectioned reload stage (`0=NONE, 1=MAG_OUT, 2=MAG_IN, 3=BOLT_RACK`) */
  public reloadStage: 0 | 1 | 2 | 3 = 0;
  public fireCooldown = 0;
  public meleeCooldown = 0;

  // AAA Mobile & Gamepad Aim Comfort settings (never interferes with desktop mouse!)
  public aimAssistLevel: AimAssistLevel = 'standard';
  /** Zero-allocation live telemetry for balanced Touch/Gamepad aim assist */
  public readonly aimAssistDiag = {
    active: false,
    pulling: false,
    targetName: '',
    angleDeg: 99,
    pulledYawDeg: 0,
    pulledPitchDeg: 0
  };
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
  public flashlightBeamMesh: THREE.Mesh;
  private flashlightNightMode = false;

  private scene: THREE.Scene;
  private assets: AssetLoader;
  private audio: AudioManager;
  private vfx: VFXPool;
  private factions: FactionMatrix;
  private cameraCtrl: CameraController;
  private activeArena: ArenaData | null = null;

  private activeWeaponWorldModel: THREE.Group | null = null;
  private injectorWorldModel: THREE.Group | null = null;
  private weaponCastShadow = false;
  private activeWeaponFpsRig: FpsWeaponRig | null = null;
  private loadSurvivorGen = 0;
  public freeLookActive = false;
  public toggleFreeLook(): boolean {
    if (this.cameraCtrl.mode !== 'tps') {
      this.freeLookActive = false;
      return false;
    }
    this.freeLookActive = !this.freeLookActive;
    if (!this.freeLookActive) {
      this.cameraCtrl.yaw = this.yaw;
    } else {
      // Snap around to 3/4 front immediately on activation so player instantly sees their front animation!
      this.cameraCtrl.yaw = this.yaw + Math.PI - 0.35;
      this.cameraCtrl.pitch = THREE.MathUtils.clamp(this.cameraCtrl.pitch, -0.28, 0.22);
    }
    return this.freeLookActive;
  }
  private currentAnim = 'idle';
  private deathAnimPlayed = false;
  private verticalVel = 0;
  private grounded = true;
  private slideTimer = 0;
  private slideCooldown = 0;
  private staminaExhausted = false;
  private meleeAnimTimer = 0;
  private meleeAnimDuration = 0.28;
  private heavyMeleeActive = false;
  private _slideTiltSign = 1;
  private prevCrouch = false;
  private wasSprinting = false;
  private airborneSprintCarry = false;
  private sprintLandingGraceTimer = 0;
  private readonly _slideDir = new THREE.Vector3();

  // 12-Pose Tactical Locomotion & Field Auto-Injector Heal state (zero per-frame heap allocations)
  private proneActive = false;
  private proneBlend = 0;
  private proneCrawlPhase = 0;
  private dodgeRollTimer = 0;
  private dodgeRollCooldown = 0;
  private dodgeRollDirX = 0;
  private readonly _dodgeRollDuration = 0.52;
  private readonly _dodgeRollDir = new THREE.Vector3();
  private vaultAnimTimer = 0;
  private readonly _vaultDuration = 0.44;
  private _vaultDirX = 0;
  private _vaultDirZ = 1;
  private _vaultElapsed = 0;
  private _vaultCooldown = 0;
  private sprintLeanBlend = 0;
  private coverBlend = 0;
  private coverPeekDir = 0;
  private readonly _camRightBasis = new THREE.Vector3(1, 0, 0);
  private readonly _coverProbe: CoverProbeResult = {
    inCover: false,
    isWaistHigh: false,
    isFullWall: false,
    distance: 99,
    coverNormal: new THREE.Vector3(0, 0, 1),
    coverTangent: new THREE.Vector3(1, 0, 0),
    hitPoint: new THREE.Vector3(),
    openCornerDir: 0
  };
  private healTimer = 0;
  private healDuration = 1.1;
  private healCommitted = false;
  private lastFireActionTimer = 0;
  private _lastMoveMag = 0;

  // Smooth vault & slide body posture telemetry (prevents upright running during slide/vault!)
  private vaultTimer = 0;
  private visualPitchLean = 0;
  private visualRollLean = 0;
  private visualDropY = 0;
  private slidePoseBlend = 0;
  private airbornePoseBlend = 0;
  private strafeHipYaw = 0;
  private readonly _locoPose: TacticalLocomotionPose = {
    slideBlend: 0,
    slideTiltSign: 1,
    airborneBlend: 0,
    verticalVel: 0,
    strafeHipYaw: 0,
    sprintLeanBlend: 0,
    dodgeRollProgress: 0,
    dodgeRollDirX: 0,
    vaultProgress: 0,
    coverBlend: 0,
    coverPeekDir: 0,
    heavySmashProgress: 0,
    proneBlend: 0,
    proneCrawlPhase: 0,
    healProgress: 0,
    isMeleeWeapon: false,
    isAiming: false,
    isReloading: false,
    isFiring: false
  };
  private readonly _reloadCheckpointsScratch: ReloadCheckpointFractions = {
    magOut: 0.32,
    magIn: 0.68,
    boltRack: 0.90
  };
  private readonly _vaultInfo: VaultCheckResult = {
    vaulting: false,
    vaultHeight: 0,
    barrierTopY: 0,
    progress: 0,
    colliderIndex: -1
  };

  // 1-Tap ADS Fire, ADS entry snap timer, sticky ADS lock & Smooth Vertical Recoil Recovery state
  private readonly isMobileDevice: boolean;
  private oneTapAdsExplicit = false;
  private oneTapAdsReleaseTimer = 0;
  private prevEffectiveAds = false;
  private adsJustEnteredTimer = 0;
  private lockedAssistActor: CombatActor | null = null;
  private pendingRecoilPitch = 0;
  private recoilRecoveryDelay = 0;

  // Discrete acid hazard tick timer (fixes 60 Hz acid spam -> 0.35s cadence!)
  private acidTickTimer = 0.1;

  // Player stagger, movement slow & smooth knockback state
  private staggerSlowTimer = 0;
  private staggerSlowMult = 1.0;
  private staggerKickCooldown = 0;
  private readonly _knockVel = new THREE.Vector3();

  // Weapon Holster / Back-Sling Stow state (+22% speed, -25% sprint stamina drain while stowed!)
  public isHolstered = false;
  public holsterBlend = 0;

  // Frag & Tactical Smoke Grenade ordnance inventory + hold-to-cook / 3D arc state (zero per-frame allocs)
  public fragCount = 3;
  public maxFragCount = 4;
  public smokeCount = 2;
  public maxSmokeCount = 3;
  private grenadeAimKind: 'frag' | 'smoke' | null = null;
  private grenadeCookTimer = 0;
  private grenadeThrowTimer = 0;
  private readonly grenadeThrowDuration = 0.42;
  private grenadeThrowHadWindup = false;
  private grenadeArcVisible = false;
  private grenadeEmptyToastCooldown = 0;
  private readonly _grenadeOrigin = new THREE.Vector3();
  private readonly _grenadeVel = new THREE.Vector3();
  private readonly _grenadeDir = new THREE.Vector3();

  // Compound Bow draw-charge state (continuous ballistic draw, zero 65%->25% snap, clean interrupt gating)
  private bowDrawing = false;
  private bowDrawAudioPlayed = false;
  private bowVisualDraw = 0;
  private bowRequireFreshTrigger = false;
  private bowEmptyToastCooldown = 0;

  // Impact-apex deferred melee hit state (resolves damage at swing peak with exact 3D BVH LOS, never frame 0!)
  private pendingMeleeImpact = false;
  private pendingMeleeHeavy = false;
  private pendingMeleeDamage = 0;
  private pendingMeleeReach = 2.35;
  private pendingMeleeConeDot = 0.25;
  private pendingMeleeStagger = 1.4;
  private pendingMeleeApexNorm = 0.44;
  private pendingMeleeInput: UnifiedInput | null = null;

  // Near-camera TPS actor fade hysteresis (hides player head/body cleanly when camera < 0.35m from target)
  private nearCamHiddenTps = false;

  // Stride-synced tactical footstep & AAA locomotion kinematics state
  private footstepTimer = 0.15;
  private readonly footPhase = new FootPhaseTracker();
  private readonly locoKinematics = new LocomotionKinematics();
  private readonly weaponRecoilSpring = new Spring3D(210, 22);
  private hitFlinchYaw = 0;
  private _boundGroundHeightPhysics: PhysicsWorld | null = null;
  private _boundGroundHeightFn: ((x: number, z: number) => number) | null = null;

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
    if (spec.isMelee) return false;
    const maxTotal = this.getEffectiveMagSize(spec) + this.getEffectiveMaxReserve(spec);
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

  public get isProne(): boolean {
    return this.proneActive && this.alive;
  }

  public get isDodgeRolling(): boolean {
    return this.dodgeRollTimer > 0 && this.alive;
  }

  public get isInCover(): boolean {
    return this.coverBlend >= 0.45 && this.alive;
  }

  public get isHealing(): boolean {
    return this.healTimer > 0 && this.alive;
  }

  public getLocomotionStateId(): TacticalStateId {
    if (this.healTimer > 0) return 'heal';
    if (this.dodgeRollTimer > 0) return 'dodge_roll';
    if (this.vaultAnimTimer > 0 || this._vaultInfo.vaulting) return 'vault';
    if (this.meleeAnimTimer > 0) return this.heavyMeleeActive ? 'melee_heavy' : 'melee_light';
    if (this.slideTimer > 0) return 'slide';
    if (this.proneActive) return 'prone';
    if (this.reloadTimer > 0 || this.lastFireActionTimer > 0 || this.bowDrawing) {
      return 'combat_action';
    }
    if (this.coverBlend >= 0.45) return 'cover';
    if (this.isAdsActive) return 'combat_action';
    if (this.prevCrouch) return 'crouch';
    if (this.wasSprinting) return 'sprint';
    if (this._lastMoveMag > 0.12) return 'run';
    return 'idle';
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
  private readonly _aaCamPos = new THREE.Vector3();
  private readonly _aaCamFwd = new THREE.Vector3();
  private readonly _aaHeadOrigin = new THREE.Vector3();
  private readonly _aaToTarget = new THREE.Vector3();
  private readonly _aaTargetPt = new THREE.Vector3();
  private readonly _pelletDir = new THREE.Vector3();
  private readonly _endPoint = new THREE.Vector3();
  private readonly _muzzlePos = new THREE.Vector3();
  private readonly _ejectPos = new THREE.Vector3();
  private readonly _camUp = new THREE.Vector3(0, 1, 0);
  private readonly _camRight = new THREE.Vector3();
  private readonly _hitPoint = new THREE.Vector3();
  // Pre-aim pose restoration is handled centrally across all 19 bones by AssetLoader.restorePreAimPose()
  private hasSavedPreAimPose = false;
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
  private readonly _killInfoScratch = {
    victimName: '',
    isHeadshot: false,
    isBoss: false,
    isSlideKill: false,
    victimFaction: ''
  };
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
    computeGearModifiers(this.gearBuffs, this._gearMods);
    this.maxHp = this.profile.maxHp + this._gearMods.bonusMaxHp;
    this.hp = this.maxHp;
    this.maxArmor = this.profile.maxArmor + this._gearMods.bonusMaxArmor;
    this.armor = this.maxArmor;
    this.maxStamina = this.profile.staminaMax;
    this.stamina = this.maxStamina;
    this.cameraCtrl.adsSpeedMultiplier = this.getEffectiveAdsSpeedMult();
    this.isMobileDevice = detectMobileDevice();
    this.oneTapAdsFire = this.isMobileDevice;

    this.weapons = [
      this.createWeaponState(this.profile.primaryWeapon),
      this.createWeaponState(this.profile.secondaryWeapon)
    ];
    this.syncActiveWeaponAdsFov(this.currentWeaponSpec);

    // Tactical weapon-mounted flashlight (castShadow = false; .visible starts false -> NUM_SPOT_LIGHTS=0 in Daytime!)
    this.flashlight = new THREE.SpotLight(0xeef6ff, 0.0, 34, Math.PI * 0.22, 0.55, 1.4);
    this.flashlight.castShadow = false;
    this.flashlight.visible = false;
    this.scene.add(this.flashlight);
    this.scene.add(this.flashlight.target);

    // Lightweight additive volumetric beam cone for Daytime flashlight toggles (0 SpotLight recompiles, 0 ALU overhead!)
    const beamLen = 7.5;
    const beamGeom = new THREE.ConeGeometry(1.15, beamLen, 12, 4, true);
    beamGeom.translate(0, -beamLen * 0.5, 0);
    beamGeom.rotateX(-Math.PI / 2);
    const beamPos = beamGeom.getAttribute('position');
    const beamColors = new Float32Array(beamPos.count * 3);
    for (let i = 0; i < beamPos.count; i++) {
      const t = THREE.MathUtils.clamp(beamPos.getZ(i) / beamLen, 0, 1);
      const fade = Math.pow(1 - t, 1.8) * (0.35 + 0.65 * Math.min(1, t / 0.14));
      beamColors[i * 3] = fade;
      beamColors[i * 3 + 1] = fade * 0.98;
      beamColors[i * 3 + 2] = fade;
    }
    beamGeom.setAttribute('color', new THREE.BufferAttribute(beamColors, 3));
    const beamMat = new THREE.MeshBasicMaterial({
      color: 0xd8ecff,
      vertexColors: true,
      transparent: true,
      opacity: 0.2,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide
    });
    this.flashlightBeamMesh = new THREE.Mesh(beamGeom, beamMat);
    this.flashlightBeamMesh.name = 'player_flashlight_beam';
    this.flashlightBeamMesh.castShadow = false;
    this.flashlightBeamMesh.receiveShadow = false;
    this.flashlightBeamMesh.frustumCulled = false;
    this.flashlightBeamMesh.visible = false;
    this.scene.add(this.flashlightBeamMesh);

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

  private getOverclockDamageMult(): number {
    return this.weaponOverclockLevel === 2 ? 1.55 : this.weaponOverclockLevel === 1 ? 1.25 : 1.0;
  }

  private getOverclockMagMult(): number {
    return this.weaponOverclockLevel === 2 ? 1.35 : this.weaponOverclockLevel === 1 ? 1.2 : 1.0;
  }

  private getOverclockRpmMult(): number {
    return this.weaponOverclockLevel === 2 ? 1.18 : this.weaponOverclockLevel === 1 ? 1.1 : 1.0;
  }

  private getEffectiveAdsSpeedMult(): number {
    return this.profile.adsSpeedMult * (this.gearBuffs.tac_grip ? 1.2 : 1.0);
  }

  private syncActiveWeaponAdsFov(spec: WeaponSpec = this.currentWeaponSpec): void {
    const fpp = this.gearBuffs.tac_scope
      ? Math.max(22, spec.adsFovFpp * 0.82)
      : spec.adsFovFpp;
    const tpp = this.gearBuffs.tac_scope
      ? Math.max(24, spec.adsFovTpp * 0.84)
      : spec.adsFovTpp;
    const hasMagnifiedOptic = spec.hasMagnifiedOptic || this.gearBuffs.tac_scope;
    this.cameraCtrl.setAdsTargetFov(fpp, tpp, hasMagnifiedOptic);
  }

  public getEffectiveMagSize(spec: WeaponSpec = this.currentWeaponSpec): number {
    if (spec.isMelee || spec.id === 'compound_bow') return spec.magSize;
    const extMult = this.gearBuffs.ext_mag ? 1.4 : 1.0;
    return Math.max(1, Math.round(spec.magSize * extMult * this.getOverclockMagMult()));
  }

  public getEffectiveMaxReserve(spec: WeaponSpec = this.currentWeaponSpec): number {
    if (spec.isMelee) return 0;
    const extMult = this.gearBuffs.ext_mag ? 1.35 : 1.0;
    return Math.max(1, Math.round(spec.maxReserve * extMult * this.getOverclockMagMult()));
  }

  public getGearBuffs(): GearBuffSelection {
    return {
      ext_mag: this.gearBuffs.ext_mag,
      tac_scope: this.gearBuffs.tac_scope,
      armor_stock: this.gearBuffs.armor_stock,
      tac_grip: this.gearBuffs.tac_grip
    };
  }

  public setGearBuffs(next: Partial<GearBuffSelection>, preserveVitals = false): void {
    const prevMaxHp = this.maxHp;
    const prevMaxArmor = this.maxArmor;
    const prevExtMag = this.gearBuffs.ext_mag;
    const prevMag0 = this.getEffectiveMagSize(WEAPONS[this.weapons[0].id]);
    const prevRes0 = this.getEffectiveMaxReserve(WEAPONS[this.weapons[0].id]);
    const prevMag1 = this.getEffectiveMagSize(WEAPONS[this.weapons[1].id]);
    const prevRes1 = this.getEffectiveMaxReserve(WEAPONS[this.weapons[1].id]);

    if (typeof next.ext_mag === 'boolean') this.gearBuffs.ext_mag = next.ext_mag;
    if (typeof next.tac_scope === 'boolean') this.gearBuffs.tac_scope = next.tac_scope;
    if (typeof next.armor_stock === 'boolean') this.gearBuffs.armor_stock = next.armor_stock;
    if (typeof next.tac_grip === 'boolean') this.gearBuffs.tac_grip = next.tac_grip;

    saveGearBuffs(this.gearBuffs);
    computeGearModifiers(this.gearBuffs, this._gearMods);

    this.maxHp = this.profile.maxHp + this._gearMods.bonusMaxHp;
    this.maxArmor = this.profile.maxArmor + this._gearMods.bonusMaxArmor;

    if (!preserveVitals) {
      this.hp = this.maxHp;
      this.armor = this.maxArmor;
      for (let i = 0; i < this.weapons.length; i++) {
        const w = this.weapons[i];
        const spec = WEAPONS[w.id];
        w.mag = this.getEffectiveMagSize(spec);
        w.reserve = this.getEffectiveMaxReserve(spec);
      }
    } else {
      const hpDelta = this.maxHp - prevMaxHp;
      if (hpDelta > 0) {
        this.hp = Math.min(this.maxHp, this.hp + hpDelta);
      } else {
        this.hp = Math.min(this.maxHp, this.hp);
      }

      const armorDelta = this.maxArmor - prevMaxArmor;
      if (armorDelta > 0) {
        this.armor = Math.min(this.maxArmor, this.armor + armorDelta);
      } else {
        this.armor = Math.min(this.maxArmor, this.armor);
      }

      if (prevExtMag !== this.gearBuffs.ext_mag) {
        for (let i = 0; i < this.weapons.length; i++) {
          const w = this.weapons[i];
          const spec = WEAPONS[w.id];
          const prevMag = i === 0 ? prevMag0 : prevMag1;
          const prevRes = i === 0 ? prevRes0 : prevRes1;
          const nextMag = this.getEffectiveMagSize(spec);
          const nextRes = this.getEffectiveMaxReserve(spec);
          if (w.mag > 0) {
            w.mag = THREE.MathUtils.clamp(Math.round((w.mag * nextMag) / Math.max(1, prevMag)), 1, nextMag);
          }
          if (w.reserve > 0) {
            w.reserve = THREE.MathUtils.clamp(Math.round((w.reserve * nextRes) / Math.max(1, prevRes)), 1, nextRes);
          }
        }
      }
    }

    this.actor.maxHp = this.maxHp;
    this.actor.hp = this.hp;

    if (!this.gearBuffs.armor_stock) {
      this.armorRegenActive = false;
    }

    this.cameraCtrl.adsSpeedMultiplier = this.getEffectiveAdsSpeedMult();
    this.syncActiveWeaponAdsFov(this.currentWeaponSpec);
    this.activeWeaponFpsRig?.setExtendedMagVisual?.(this.gearBuffs.ext_mag);
  }

  public upgradeActiveWeaponOverclock(): 0 | 1 | 2 {
    if (this.weaponOverclockLevel < 2) {
      this.weaponOverclockLevel = (this.weaponOverclockLevel + 1) as 0 | 1 | 2;
    }
    const w = this.currentWeaponState;
    const spec = this.currentWeaponSpec;
    w.mag = this.getEffectiveMagSize(spec);
    w.reserve = this.getEffectiveMaxReserve(spec);
    this.audio.playReload();
    this._muzzlePos.set(this.position.x, this.position.y + 1.35, this.position.z);
    this.vfx.spawnBurst(this._muzzlePos, 0xffd166, 18, 6.2, 1.15);
    this.vfx.spawnShockwaveRing(this.position, 5.5, 0xfbbf24, 0.55);
    const tierLabel = this.weaponOverclockLevel === 2 ? 'MK-III' : 'MK-II';
    this.onStatusToast?.(`⚡ WEAPON OVERCLOCK ${tierLabel} — ${spec.shortName} SUPERCHARGED`);
    return this.weaponOverclockLevel;
  }

  public grantPowerUp(kind: 'overdrive' | 'double_damage' | 'max_ammo_armor'): void {
    this._muzzlePos.set(this.position.x, this.position.y + 1.25, this.position.z);
    if (kind === 'overdrive') {
      this.overdriveTimer = 18.0;
      this.staminaExhausted = false;
      this.stamina = this.maxStamina;
      this.vfx.spawnBurst(this._muzzlePos, 0x38bdf8, 14, 5.2, 1.0);
      this.audio.playPickup();
      this.onStatusToast?.('⚡ OVERDRIVE — +45% RELOAD, +15% SPEED & INFINITE STAMINA (18s)');
    } else if (kind === 'double_damage') {
      this.doubleDamageTimer = 15.0;
      this.vfx.spawnBurst(this._muzzlePos, 0xf97316, 14, 5.2, 1.0);
      this.audio.playPickup();
      this.onStatusToast?.('🔥 2× OVERCHARGE — DOUBLE BULLET DAMAGE (15s)');
    } else {
      for (let i = 0; i < this.weapons.length; i++) {
        const w = this.weapons[i];
        const spec = WEAPONS[w.id];
        w.mag = this.getEffectiveMagSize(spec);
        w.reserve = this.getEffectiveMaxReserve(spec);
      }
      this.armor = this.maxArmor;
      this.fragCount = this.maxFragCount;
      this.smokeCount = this.maxSmokeCount;
      this.vfx.spawnBurst(this._muzzlePos, 0x34d399, 14, 5.2, 1.0);
      this.audio.playPickup();
      this.onStatusToast?.('🛡️ MAX AMMO, FULL ARMOR & GRENADES');
    }
  }

  /**
   * Refills Frag & Tactical Smoke grenades cleanly (clamped to max capacity, plays pickup SFX if any added).
   */
  public refillGrenades(frags: number, smokes: number): void {
    const addF = Math.max(0, Math.floor(frags));
    const addS = Math.max(0, Math.floor(smokes));
    const beforeF = this.fragCount;
    const beforeS = this.smokeCount;
    this.fragCount = Math.min(this.maxFragCount, this.fragCount + addF);
    this.smokeCount = Math.min(this.maxSmokeCount, this.smokeCount + addS);
    if (this.fragCount > beforeF || this.smokeCount > beforeS) {
      this.audio.playPickup();
    }
  }

  /**
   * Toggles weapon back-sling holster (`+22%` move/sprint speed & `-25%` sprint stamina drain while stowed!).
   */
  public toggleHolster(): void {
    if (!this.alive) return;
    this.isHolstered = !this.isHolstered;
    if (this.isHolstered) {
      this.saveAndCancelReload();
      this.cancelBowDrawForInterrupt();
      this.pendingMeleeImpact = false;
    } else {
      this.onStatusToast?.('WEAPON DRAWN');
    }
    this.audio.playHolster(this.isHolstered);
  }

  /**
   * Cancels an active reload while persisting the highest reached Battlefield-style reload checkpoint
   * (`0 = NONE`, `1 = MAG_OUT`, `2 = MAG_IN`, `3 = BOLT_RACK`) on the active weapon slot.
   */
  private saveAndCancelReload(): void {
    if (this.reloadTimer <= 0) return;
    const wState = this.currentWeaponState;
    const wSpec = this.currentWeaponSpec;
    if (!wSpec.isMelee && wSpec.id !== 'compound_bow' && wSpec.reloadTime > 0.01) {
      const cp = getReloadCheckpoints(this._reloadCheckpointsScratch);
      const progress = THREE.MathUtils.clamp(1 - this.reloadTimer / wSpec.reloadTime, 0, 1);
      const prevStage = wState.reloadStage ?? this.reloadStage;
      let nextStage: 0 | 1 | 2 | 3 = prevStage;
      if (progress >= cp.boltRack && nextStage < 3) {
        nextStage = 3;
      } else if (progress >= cp.magIn && nextStage < 2) {
        nextStage = 2;
      } else if (progress >= cp.magOut && nextStage < 1) {
        nextStage = 1;
      }
      wState.reloadStage = nextStage;
      this.reloadStage = nextStage;
    } else {
      wState.reloadStage = 0;
      this.reloadStage = 0;
    }
    this.reloadTimer = 0;
  }

  /**
   * Starts a reload or resumes cleanly from the weapon's last completed Battlefield-style checkpoint (`MAG_OUT` / `MAG_IN` / `BOLT_RACK`).
   */
  private startOrResumeReload(wState: WeaponRuntimeState, wSpec: WeaponSpec, reloadRate: number): void {
    const cp = getReloadCheckpoints(this._reloadCheckpointsScratch);
    const savedStage: 0 | 1 | 2 | 3 =
      wSpec.isMelee || wSpec.id === 'compound_bow' ? 0 : (wState.reloadStage ?? 0);

    let startFrac = 0;
    let activeStage: 0 | 1 | 2 | 3 = 0;
    if (savedStage >= 3) {
      startFrac = cp.boltRack;
      activeStage = 3;
      this.onStatusToast?.('RELOAD RESUMED — BOLT RACK');
    } else if (savedStage === 2) {
      startFrac = cp.magIn;
      activeStage = 2;
      this.onStatusToast?.('RELOAD RESUMED — BOLT RACK');
    } else if (savedStage === 1) {
      startFrac = cp.magOut;
      activeStage = 1;
      this.onStatusToast?.('RELOAD RESUMED — MAG INSERT');
    }

    this.reloadStage = activeStage;
    wState.reloadStage = activeStage;
    const remaining = Math.max(0.08, wSpec.reloadTime * (1 - startFrac));
    this.reloadTimer = remaining;
    this.pendingRecoilPitch = 0;
    this.resetBowDrawState();
    this.audio.playReload(remaining / Math.max(0.5, reloadRate));
  }

  /**
   * Returns true while aiming/cooking a Frag or Smoke grenade OR playing the throw release animation.
   */
  public isThrowingGrenade(): boolean {
    return this.grenadeAimKind !== null || this.grenadeThrowTimer > 0;
  }

  public grantArmorPlates(amount: number): void {
    if (amount <= 0) return;
    const before = this.armor;
    this.armor = Math.min(this.maxArmor, this.armor + amount);
    if (this.armor > before) {
      this.audio.playPickup();
    }
  }

  private emitCombatKill(victim: CombatActor, isHeadshot: boolean): void {
    if (!this.onCombatKill) return;
    this._killInfoScratch.victimName = victim.name;
    this._killInfoScratch.isHeadshot = isHeadshot;
    this._killInfoScratch.isBoss = Boolean(victim.isBoss);
    this._killInfoScratch.isSlideKill = this.slideTimer > 0;
    this._killInfoScratch.victimFaction = victim.faction;
    this.onCombatKill(this._killInfoScratch);
  }

  private resetAimAssistDiag(): void {
    this.lockedAssistActor = null;
    this.aimAssistDiag.active = false;
    this.aimAssistDiag.pulling = false;
    this.aimAssistDiag.targetName = '';
    this.aimAssistDiag.angleDeg = 99;
    this.aimAssistDiag.pulledYawDeg = 0;
    this.aimAssistDiag.pulledPitchDeg = 0;
  }

  private createWeaponState(id: WeaponId): WeaponRuntimeState {
    const spec = WEAPONS[id];
    return {
      id,
      mag: this.getEffectiveMagSize(spec),
      reserve: this.getEffectiveMaxReserve(spec),
      reloadStage: 0
    };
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
    if (this.activeSlot === slot) {
      if (this.isHolstered) {
        this.isHolstered = false;
        this.audio.playHolster(false);
      }
      return;
    }
    this.saveAndCancelReload();
    this.activeSlot = slot;
    this.reloadStage = this.currentWeaponState.reloadStage ?? 0;
    this.fireCooldown = Math.max(0, this.fireCooldown);
    if (this.isHolstered) {
      this.isHolstered = false;
      this.audio.playHolster(false);
    }
    this.pendingMeleeImpact = false;
    if (this.healTimer > 0 && !this.healCommitted) {
      this.healTimer = 0;
    }
    this.pendingRecoilPitch = 0;
    this.recoilRecoveryDelay = 0;
    this.cancelBowDrawForInterrupt();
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
   * Configures balanced Touch & Gamepad reticle friction + moderate rotational tracking assist
   * (NEVER affects desktop mouse and NEVER inflates hitboxes!).
   */
  public setAimAssist(level: AimAssistLevel): void {
    this.aimAssistLevel = level;
    if (level === 'off') {
      this.resetAimAssistDiag();
    }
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
      this.syncFlashlightState(this.flashlightNightMode);
    }
    this.onNvgToggle?.(this.nvgActive);
  }

  public toggleElenaNvg(): boolean {
    this.setNvgActive(!this.nvgActive);
    this.onStatusToast?.(`CBRN THERMAL NVG VISOR ${this.nvgActive ? 'ON' : 'OFF'}`);
    return this.nvgActive;
  }

  /**
   * Synchronizes flashlight rendering mode BEFORE `prewarmShaders()` so gameplay flashlight toggles
   * trigger ZERO GLSL shader recompiles:
   * - Night mode (`nightMode === true`): `flashlight.visible = true` permanently, modulating `.intensity` only.
   * - Day mode (`nightMode === false`): `flashlight.visible = false` permanently (`NUM_SPOT_LIGHTS = 0`),
   *   showing/hiding the lightweight additive `flashlightBeamMesh` cone instead.
   */
  public syncFlashlightState(nightMode: boolean): void {
    this.flashlightNightMode = nightMode;
    const activeFlash = this.flashlightOn && this.alive && !this.cameraCtrl.showcaseMode;
    if (nightMode) {
      this.flashlight.visible = true;
      this.flashlight.intensity = activeFlash ? 14.0 : 0.0;
      this.flashlightBeamMesh.visible = false;
    } else {
      this.flashlight.visible = false;
      this.flashlight.intensity = 0.0;
      this.flashlightBeamMesh.visible = activeFlash;
    }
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
    this.bowDrawAudioPlayed = false;
    this.activeWeaponFpsRig?.setBowCharge(0, this.currentWeaponState.mag > 0);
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
   * Cleanly cancels an in-progress Compound Bow draw/nock on slide, vault, dodge-roll, holster, heal, melee,
   * or grenade throw, and requires a fresh trigger pull so holding Fire across an interrupt never silently auto-nocks!
   */
  private cancelBowDrawForInterrupt(): void {
    if (this.currentWeaponSpec.id === 'compound_bow' && this.reloadTimer > 0) {
      this.reloadTimer = 0;
    }
    if (this.bowDrawing || this.bowCharge > 0.01) {
      this.bowRequireFreshTrigger = true;
    }
    this.bowVisualDraw = 0;
    this.resetBowDrawState();
  }

  /**
   * Immediately triggers a non-locking tactical slide when grounded and off cooldown
   * (also usable by debug/QA harnesses).
   */
  public triggerSlideNow(): void {
    if (!this.alive || !this.grounded || this.slideTimer > 0 || this.slideCooldown > 0) {
      return;
    }
    this.cancelBowDrawForInterrupt();
    this.slideTimer = 0.56;
    this.slideCooldown = 0.58;
    this._slideDir.copy(this._moveDir.lengthSq() > 0.0025 ? this._moveDir : this.forward);
    this._slideDir.y = 0;
    if (this._slideDir.lengthSq() > 1e-6) {
      this._slideDir.normalize();
    } else {
      this._slideDir.copy(this.forward);
    }
    this._slideTiltSign = 1;
    if (this.overdriveTimer <= 0) {
      this.stamina = Math.max(0, this.stamina - 6);
      if (this.stamina <= 0.1) {
        this.stamina = 0;
        this.staminaExhausted = true;
      }
    }
    this.wasSprinting = true;
    this.cameraCtrl.setSlideState(true, this._slideTiltSign);
  }

  /**
   * Drives forward-compatible Mixamo animations (`idle`, `walk`, `run`, `crouch`, `crouch_idle`, `reload`, `bow`, `death`)
   * via `rigged.playAction` when available, with automatic fallback to legacy `Idle`/`Walk`/`Run` clips.
   */
  private playSurvivorAnim(
    name: SurvivorAnimKey | 'crouch_idle',
    fadeSec = 0.08,
    loopOnce = false,
    forceInterrupt = false
  ): boolean {
    if (!this.rigged) return false;
    if (this.rigged.layeredAnim) {
      if (name === 'death') {
        this.rigged.layeredAnim.triggerDeath();
      } else if (forceInterrupt && name === 'idle') {
        this.rigged.layeredAnim.revive();
      }
      this.currentAnim = name;
      return true;
    }
    if (name === this.currentAnim && !loopOnce && !forceInterrupt) return true;

    const rigExt = this.rigged as RiggedWithPlayAction;
    if (typeof rigExt.playAction === 'function') {
      const ok = rigExt.playAction(name, fadeSec, loopOnce, forceInterrupt);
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
    computeGearModifiers(this.gearBuffs, this._gearMods);
    this.weaponOverclockLevel = 0;
    this.overdriveTimer = 0;
    this.doubleDamageTimer = 0;
    this.timeSinceDamaged = 99;
    this.armorRegenActive = false;
    this.lowHpCalloutCooldown = 0;
    this.prevEffectiveAds = false;
    this.adsJustEnteredTimer = 0;
    this.resetAimAssistDiag();

    this.maxHp = this.profile.maxHp + this._gearMods.bonusMaxHp;
    this.hp = this.maxHp;
    this.maxArmor = this.profile.maxArmor + this._gearMods.bonusMaxArmor;
    this.armor = this.maxArmor;
    this.maxStamina = this.profile.staminaMax;
    this.stamina = this.maxStamina;
    this.staminaExhausted = false;
    this.flares = this.profile.startingFlares;
    this.medkits = this.profile.startingMedkits;
    this.isHolstered = false;
    this.holsterBlend = 0;
    this.fragCount = 3;
    this.smokeCount = 2;
    this.grenadeAimKind = null;
    this.grenadeCookTimer = 0;
    this.grenadeThrowTimer = 0;
    this.grenadeThrowHadWindup = false;
    this.grenadeArcVisible = false;
    this.grenadeEmptyToastCooldown = 0;
    this.bowVisualDraw = 0;
    this.bowRequireFreshTrigger = false;
    this.bowEmptyToastCooldown = 0;
    this.pendingMeleeImpact = false;
    this.pendingMeleeInput = null;
    this.nearCamHiddenTps = false;
    this.antigenMeter = 18;
    this.alive = true;
    this.deathAnimPlayed = false;
    this.currentAnim = 'idle';
    this.reloadTimer = 0;
    this.reloadStage = 0;
    this.fireCooldown = 0;
    this.meleeCooldown = 0;
    this.meleeAnimTimer = 0;
    this.meleeAnimDuration = 0.28;
    this.heavyMeleeActive = false;
    this.perkCooldown = 0;
    this.tacticalPulseTimer = 0;
    this.steadyBreathTimer = 0;
    this.biochemSurgeTimer = 0;
    this.catalystTriageTimer = 0;
    this.acidTickTimer = 0.1;
    this.staggerSlowTimer = 0;
    this.staggerSlowMult = 1.0;
    this.staggerKickCooldown = 0;
    this._knockVel.set(0, 0, 0);
    this.slideTimer = 0;
    this.slideCooldown = 0;
    this.prevCrouch = false;
    this.wasSprinting = false;
    this.airborneSprintCarry = false;
    this.sprintLandingGraceTimer = 0;
    this.proneActive = false;
    this.proneBlend = 0;
    this.proneCrawlPhase = 0;
    this.dodgeRollTimer = 0;
    this.dodgeRollCooldown = 0;
    this.dodgeRollDirX = 0;
    this.vaultAnimTimer = 0;
    this._vaultElapsed = 0;
    this._vaultCooldown = 0;
    this._vaultDirX = 0;
    this._vaultDirZ = 1;
    this.sprintLeanBlend = 0;
    this.coverBlend = 0;
    this.coverPeekDir = 0;
    this.healTimer = 0;
    this.healCommitted = false;
    this.lastFireActionTimer = 0;
    this._lastMoveMag = 0;
    this.vaultTimer = 0;
    this.visualPitchLean = 0;
    this.visualRollLean = 0;
    this.visualDropY = 0;
    this.slidePoseBlend = 0;
    this.airbornePoseBlend = 0;
    this.strafeHipYaw = 0;
    this.freeLookActive = false;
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
    this.footPhase.reset();
    this.locoKinematics.reset(this.yaw);
    this.weaponRecoilSpring.reset();
    this.hitFlinchYaw = 0;
    this.rigged?.layeredAnim?.revive();
    this.clearDamageMarkers();
    this.resetBowDrawState();

    // Refill magazines & reserves cleanly on match restart (respecting ext_mag buff)
    for (let i = 0; i < this.weapons.length; i++) {
      const w = this.weapons[i];
      const spec = WEAPONS[w.id];
      w.mag = this.getEffectiveMagSize(spec);
      w.reserve = this.getEffectiveMaxReserve(spec);
      w.reloadStage = 0;
    }

    if (spawnPos) {
      this.position.copy(spawnPos);
      if (this.activeArena) {
        this.position.y = this.activeArena.getGroundHeight(spawnPos.x, spawnPos.z);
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
    this.cameraCtrl.adsSpeedMultiplier = this.getEffectiveAdsSpeedMult();
    this.syncActiveWeaponAdsFov(wSpec);
    this.activeWeaponFpsRig?.setExtendedMagVisual?.(this.gearBuffs.ext_mag);
    this.activeWeaponFpsRig?.triggerHealInjector?.(0);
    if (this.activeWeaponWorldModel) this.activeWeaponWorldModel.visible = true;
    if (this.injectorWorldModel) this.injectorWorldModel.visible = false;
    this.cameraCtrl.resetTransientState(spawnPos ? this.position : undefined);

    if (this.rigged) {
      this.assets.restorePreAimPose(this.rigged);
      this.assets.syncWeaponSocket(this.rigged, this.currentWeaponState.id);
      this.rigged.isDeadAnim = false;
      this.rigged.root.rotation.set(0, this.yaw, 0);
      this.playSurvivorAnim('idle', 0.08, false, true);
    }
  }

  /**
   * Blueprint VRAM Guardrail: Loads only the selected survivor on demand and explicitly disposes
   * the previous survivor's geometries & cloned materials on swap!
   */
  public async loadSurvivor(survivorId: SurvivorId, spawnPos?: THREE.Vector3): Promise<void> {
    const gen = ++this.loadSurvivorGen;
    const nextProfile = getSurvivorById(survivorId);
    const gltf = await this.assets.loadGLTF(nextProfile.modelUrl);
    if (gen !== this.loadSurvivorGen) return;

    const nextRigged = this.assets.instantiateRiggedActor(gltf, {
      tint: nextProfile.visual.armorTint,
      scale: nextProfile.modelScale ?? 1.0,
      modelUrl: nextProfile.modelUrl,
      roughness: 0.88,
      metalness: 0.08,
      castShadow: true
    });
    this.assets.decorateSurvivorKit(nextRigged, nextProfile);

    // Atomic swap: only remove & dispose previous actor after next actor is ready to mount!
    const prevInjector = this.injectorWorldModel;
    const prevRigged = this.rigged;
    this.hasSavedPreAimPose = false;
    this.injectorWorldModel = null;

    const wasNvg = this.nvgActive;
    this.profile = nextProfile;
    this.weapons = [
      this.createWeaponState(this.profile.primaryWeapon),
      this.createWeaponState(this.profile.secondaryWeapon)
    ];
    this.activeSlot = 0;

    if (wasNvg) {
      this.nvgActive = false;
      this.onNvgToggle?.(false);
    }

    this.rigged = nextRigged;
    this.resetForMatch(spawnPos);
    this.rigged.root.position.copy(this.position);
    this.scene.add(this.rigged.root);

    this.equipWeaponMeshes(this.currentWeaponState.id);
    this.syncVisibilityForCamera(this.cameraCtrl.mode);

    if (prevInjector && prevInjector.parent) {
      prevInjector.parent.remove(prevInjector);
      this.assets.disposeObjectHierarchy(prevInjector);
    }
    if (prevRigged) {
      this.scene.remove(prevRigged.root);
      this.assets.disposeObjectHierarchy(prevRigged.root);
    }
  }

  /**
   * Toggles shadow casting on attached TPP weapon/injector meshes (defaults to false since the player body already casts the full silhouette shadow).
   */
  public setWeaponShadowCasting(enabled: boolean): void {
    this.weaponCastShadow = Boolean(enabled);
    this.applyWeaponShadowCasting(this.activeWeaponWorldModel);
    this.applyWeaponShadowCasting(this.injectorWorldModel);
  }

  private applyWeaponShadowCasting(obj: THREE.Object3D | null): void {
    if (!obj) return;
    obj.traverse((child) => {
      if (!(child as THREE.Mesh).isMesh) return;
      if (child.userData.origWeaponCastShadow === undefined) {
        child.userData.origWeaponCastShadow = child.castShadow;
      }
      child.castShadow = this.weaponCastShadow && Boolean(child.userData.origWeaponCastShadow);
    });
  }

  private equipWeaponMeshes(weaponId: WeaponId): void {
    if (this.activeWeaponWorldModel && this.activeWeaponWorldModel.parent) {
      this.activeWeaponWorldModel.parent.remove(this.activeWeaponWorldModel);
      this.assets.disposeObjectHierarchy(this.activeWeaponWorldModel);
    }
    const prevFpsRig = this.activeWeaponFpsRig;

    this.activeWeaponWorldModel = this.assets.buildWeaponModel(weaponId);
    this.applyWeaponShadowCasting(this.activeWeaponWorldModel);
    if (this.rigged?.weaponSocket) {
      this.rigged.weaponSocket.add(this.activeWeaponWorldModel);
      if (!this.injectorWorldModel) {
        this.injectorWorldModel = this.assets.buildWeaponModel('trauma_injector');
        this.applyWeaponShadowCasting(this.injectorWorldModel);
        this.injectorWorldModel.visible = false;
      }
      if (this.injectorWorldModel.parent !== this.rigged.weaponSocket) {
        this.rigged.weaponSocket.add(this.injectorWorldModel);
      }
      this.injectorWorldModel.visible = this.healTimer > 0;
      this.activeWeaponWorldModel.visible = this.healTimer <= 0;
      this.assets.syncWeaponSocket(this.rigged, this.healTimer > 0 ? 'trauma_injector' : weaponId);
    }

    const appearance = getSurvivorFpsAppearance(this.profile.id, this.profile.visual.armorTint);
    const sleeveHex = this.profile.sleeveColorHex ?? this.profile.visual.sleeveColorHex ?? appearance.sleeveHex;
    const gloveHex = this.profile.gloveColorHex ?? this.profile.visual.gloveColorHex ?? appearance.gloveHex;

    // Build replacement rig BEFORE disposing previous rig so shared CanvasTexture refcount stays >= 1 during swaps!
    this.activeWeaponFpsRig = buildDetailedFpsViewmodel(weaponId, sleeveHex, gloveHex, appearance.cuffHex, this.assets);
    if (prevFpsRig) {
      if (prevFpsRig.root.parent) {
        prevFpsRig.root.parent.remove(prevFpsRig.root);
      }
      if (prevFpsRig.dispose) {
        prevFpsRig.dispose();
      } else {
        this.assets.disposeObjectHierarchy(prevFpsRig.root);
      }
    }

    this.activeWeaponFpsRig.setAppearance(sleeveHex, gloveHex, appearance.cuffHex);
    this.activeWeaponFpsRig.setExtendedMagVisual?.(this.gearBuffs.ext_mag);
    this.activeWeaponFpsRig.triggerHealInjector?.(0);
    this.cameraCtrl.fpsHipOffset.copy(this.activeWeaponFpsRig.hipOffset);
    this.cameraCtrl.fpsAdsOffset.copy(this.activeWeaponFpsRig.adsOffset);

    // Sync active weapon's true optical scope ADS FOV & magnification vignette flag (honoring tac_scope)!
    const wSpec = WEAPONS[weaponId];
    this.syncActiveWeaponAdsFov(wSpec);

    this.cameraCtrl.fpsViewmodelAnchor.add(this.activeWeaponFpsRig.root);
    this.syncVisibilityForCamera(this.cameraCtrl.mode);
    if (this.rigged) {
      this.assets.attachLayeredAnimController(this.rigged, weaponIdToGripFamily(weaponId));
      this.rigged.layeredAnim?.update(0.016, 0, false, false, false, false, 0, 0, false);
      this.rigged.mixer.update(0);
      this.hasSavedPreAimPose = true;
      this._locoPose.isMeleeWeapon = Boolean(wSpec.isMelee);
      this._locoPose.offHandIKWeight = wSpec.isMelee ? 0 : 1;
      this._locoPose.holsterBlend = this.holsterBlend;
      this._locoPose.grenadeThrowProgress = 0;
      this.assets.applyTacticalAimPose(this.rigged, this.cameraCtrl.pitch, 0, false, 0, this._locoPose);
    }
  }

  /**
   * Toggles Deploy/Start showcase mode so FPS viewmodels NEVER render in front of the turntable lens!
   */
  public setShowcaseMode(active: boolean): void {
    this.cameraCtrl.setShowcaseMode(active);
    this.syncVisibilityForCamera(this.cameraCtrl.mode);
    this.syncFlashlightState(this.flashlightNightMode);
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
    // Near-camera TPS fade hysteresis: hide player body cleanly if tight wall pushes TPS camera < 0.35m from target!
    if (mode === 'tps' && !this.cameraCtrl.externalCameraActive && !this.cameraCtrl.showcaseMode) {
      const camDist = this.cameraCtrl.getCameraToTargetDist();
      if (camDist < 0.35) {
        this.nearCamHiddenTps = true;
      } else if (camDist > 0.4) {
        this.nearCamHiddenTps = false;
      }
    } else {
      this.nearCamHiddenTps = false;
    }
    // Completely hide 3rd-person survivor body in FPS or ultra-near TPS so helmet/visor/skull NEVER clips the camera!
    if (this.rigged) {
      this.rigged.root.visible = !isFps && !this.nearCamHiddenTps;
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
    this.timeSinceDamaged = 0;
    this.armorRegenActive = false;

    let dmg = amount;
    // Evasive Dodge Roll mid-roll damage evasion window
    if (this.dodgeRollTimer > 0.08 && this.dodgeRollTimer < 0.44) {
      dmg *= 0.55;
    }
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
    if (!isAcid) {
      this.weaponRecoilSpring.impulse(0, 0, -2.2);
      const localRightHit = (srcPos.x - this.position.x) * -Math.cos(this.yaw) + (srcPos.z - this.position.z) * Math.sin(this.yaw);
      this.hitFlinchYaw = THREE.MathUtils.clamp(localRightHit >= 0 ? -0.18 : 0.18, -0.22, 0.22);
      if (dmg >= 10) {
        this.rigged?.layeredAnim?.triggerUpperOneShot('hit_react', 1.15);
      }
    }

    if (this.hp <= 0) {
      this.alive = false;
      this.actor.alive = false;
      if (!this.deathAnimPlayed) {
        this.deathAnimPlayed = true;
        this.rigged?.layeredAnim?.triggerDeath();
        this.playSurvivorAnim('death', 0.10, true);
      }
      this.factions.reportKill(attackerName, attackerFaction, this.profile.callsign, 'PLAYER_IMMUNE');
    } else if (this.hp < this.maxHp * 0.35 && this.lowHpCalloutCooldown <= 0) {
      this.lowHpCalloutCooldown = 18;
      this.onLowHpTrigger?.();
    }
  }

  /**
   * Generously refills BOTH Primary and Secondary weapon reserves by `fraction` of effective `maxReserve`
   * (default +45% on enemy Ammo Pack drops, +100% on Armory Crate restocks — scaled by Jax's +25% ammoYieldMult).
   */
  public grantAmmoPack(fraction = 0.45, showToast = true, toastLabel?: string): number {
    const mult = this.profile.ammoYieldMult;
    const clampedFrac = THREE.MathUtils.clamp(fraction, 0.05, 1.0);
    let totalAdded = 0;
    for (let i = 0; i < this.weapons.length; i++) {
      const w = this.weapons[i];
      const spec = WEAPONS[w.id];
      if (spec.isMelee) continue;
      const maxRes = this.getEffectiveMaxReserve(spec);
      const add =
        clampedFrac >= 0.99
          ? maxRes
          : Math.max(1, Math.round(maxRes * clampedFrac * mult));
      const before = w.reserve;
      w.reserve = Math.min(maxRes, w.reserve + add);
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
   * of effective max magazine & reserve capacity so players never start Mission 2 or 3 dry.
   */
  public topUpAmmoToMin(minRatio = 0.75): void {
    const ratio = THREE.MathUtils.clamp(minRatio, 0, 1);
    for (let i = 0; i < this.weapons.length; i++) {
      const w = this.weapons[i];
      const spec = WEAPONS[w.id];
      const maxMag = this.getEffectiveMagSize(spec);
      const maxRes = this.getEffectiveMaxReserve(spec);
      const minMag = Math.min(maxMag, Math.max(1, Math.ceil(maxMag * ratio)));
      const minReserve = Math.ceil(maxRes * ratio);
      if (w.mag < minMag) w.mag = minMag;
      if (w.reserve < minReserve) w.reserve = minReserve;
    }
  }

  public grantSupplyPack(showToast = true): void {
    const mult = this.profile.ammoYieldMult;
    for (let i = 0; i < this.weapons.length; i++) {
      const w = this.weapons[i];
      const spec = WEAPONS[w.id];
      if (spec.isMelee) continue;
      const maxRes = this.getEffectiveMaxReserve(spec);
      const add = Math.max(1, Math.round(maxRes * 0.5 * mult));
      w.reserve = Math.min(maxRes, w.reserve + add);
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
        if (spec.isMelee) continue;
        const maxRes = this.getEffectiveMaxReserve(spec);
        const add =
          frac >= 0.99
            ? maxRes
            : Math.max(1, Math.round(maxRes * frac * mult));
        w.reserve = Math.min(maxRes, w.reserve + add);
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
      this.armorRegenActive = false;
      this.resetAimAssistDiag();
      if (this.rigged && dt > 0 && !isPaused) {
        this.rigged.mixer.update(dt);
      }
      return;
    }

    const st = input.state as ExtendedInputState;

    // Auto-track touch vs desktop default for COD Mobile 1-Tap ADS Fire unless explicitly toggled in Settings
    if (!this.oneTapAdsExplicit) {
      this.oneTapAdsFire =
        input.activeDevice === 'touch' || (this.isMobileDevice && !input.gamepadConnected);
    }

    // Decay transient feedback, power-up & combat callout timers
    // Scheduled full-auto fire-rate clock carries negative remainder (clamped at -0.5 * shotInterval)
    // so 30-45 FPS frame drops maintain exact weapon RPM without burst spirals on tab resume.
    const activeFireSpec = this.currentWeaponSpec;
    const activeShotInterval = 60 / Math.max(1, activeFireSpec.fireRateRpm * this.getOverclockRpmMult());
    const rawFiringEarly = Boolean(st.firing || st.firePressed);
    this.fireCooldown -= dt;
    if (!activeFireSpec.automatic || !rawFiringEarly || this.reloadTimer > 0 || this.isHolstered) {
      if (this.fireCooldown < 0) this.fireCooldown = 0;
    } else {
      const minCarry = -activeShotInterval * 0.5;
      if (this.fireCooldown < minCarry) this.fireCooldown = minCarry;
    }
    this.meleeCooldown = Math.max(0, this.meleeCooldown - dt);
    this.meleeAnimTimer = Math.max(0, this.meleeAnimTimer - dt);
    if (this.meleeAnimTimer <= 0) {
      this.heavyMeleeActive = false;
    }
    this.perkCooldown = Math.max(0, this.perkCooldown - dt);
    this.vaultTimer = Math.max(0, this.vaultTimer - dt);
    this.vaultAnimTimer = Math.max(0, this.vaultAnimTimer - dt);
    this._vaultCooldown = Math.max(0, this._vaultCooldown - dt);
    this.dodgeRollCooldown = Math.max(0, this.dodgeRollCooldown - dt);
    this.lastFireActionTimer = Math.max(0, this.lastFireActionTimer - dt);
    if (this.slideTimer <= 0) {
      this.slideCooldown = Math.max(0, this.slideCooldown - dt);
    }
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
    this.catalystTriageTimer = Math.max(0, this.catalystTriageTimer - dt);
    this.staggerKickCooldown = Math.max(0, this.staggerKickCooldown - dt);

    if (dt > 0 && !isPaused) {
      this.timeSinceDamaged += dt;
      this.lowHpCalloutCooldown = Math.max(0, this.lowHpCalloutCooldown - dt);
      this.overdriveTimer = Math.max(0, this.overdriveTimer - dt);
      this.doubleDamageTimer = Math.max(0, this.doubleDamageTimer - dt);

      if (
        this.gearBuffs.armor_stock &&
        this.alive &&
        this.timeSinceDamaged >= 5.5 &&
        this.armor < this.maxArmor
      ) {
        this.armor = Math.min(this.maxArmor, this.armor + 5.0 * dt);
        this.armorRegenActive = true;
      } else {
        this.armorRegenActive = false;
      }
    }

    if (this.staggerSlowTimer > 0) {
      this.staggerSlowTimer = Math.max(0, this.staggerSlowTimer - dt);
      if (this.staggerSlowTimer <= 0) {
        this.staggerSlowMult = 1.0;
      }
    }
    this.grenadeEmptyToastCooldown = Math.max(0, this.grenadeEmptyToastCooldown - dt);
    this.bowEmptyToastCooldown = Math.max(0, this.bowEmptyToastCooldown - dt);
    if (this.grenadeThrowTimer > 0) {
      this.grenadeThrowTimer = Math.max(0, this.grenadeThrowTimer - dt);
    }

    // Slow Antigen decay
    this.antigenMeter = Math.max(12, this.antigenMeter - dt * 0.65);

    // Check armed Elena proximity shock-wire traps against all hostile actors (zero allocations)
    this.vfx.checkProximityTraps(this.factions.actors);

    const wState = this.currentWeaponState;
    const wSpec = this.currentWeaponSpec;
    input.activeWeaponIsMelee = Boolean(wSpec.isMelee);

    // 1. Camera Cycling (V / R3)
    if (st.cameraCycleJustPressed) {
      const next = this.cameraCtrl.cycleMode();
      this.syncVisibilityForCamera(next);
      input.touch.setCameraMode(next);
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

    // 2b. Weapon Holster / Back-Sling Stow Toggle (H / D-Pad Down / Touch STOW)
    if (st.holsterJustPressed && this.healTimer <= 0 && this.dodgeRollTimer <= 0 && this.vaultAnimTimer <= 0) {
      this.toggleHolster();
    }

    // 3. Animated Field Auto-Injector Heal (1.10s / healSpeedMult -> commits +45 * healSpeedMult HP & cures toxins!)
    if (
      !st.holsterJustPressed &&
      st.healJustPressed &&
      this.medkits > 0 &&
      this.hp < this.maxHp &&
      this.healTimer <= 0 &&
      this.dodgeRollTimer <= 0 &&
      this.vaultAnimTimer <= 0
    ) {
      this.healDuration = 1.1 / Math.max(0.5, this.profile.healSpeedMult);
      this.healTimer = this.healDuration;
      this.healCommitted = false;
      this.slideTimer = 0;
      this.saveAndCancelReload();
      this.cancelBowDrawForInterrupt();
      if (this.grenadeAimKind !== null) {
        this.grenadeAimKind = null;
        this.grenadeCookTimer = 0;
      }
      this.onStatusToast?.('APPLYING FIELD AUTO-INJECTOR...');
    }

    let activeHealProgress = 0;
    if (this.healTimer > 0) {
      if (st.dodgeRollJustPressed && !this.healCommitted) {
        this.healTimer = 0;
      } else {
        this.healTimer = Math.max(0, this.healTimer - dt);
        activeHealProgress = THREE.MathUtils.clamp(
          1 - this.healTimer / Math.max(0.05, this.healDuration),
          0,
          1
        );
        if (!this.healCommitted && (activeHealProgress >= 0.72 || this.healTimer <= 0)) {
          this.healCommitted = true;
          if (this.medkits > 0) this.medkits--;
          const healAmt = Math.round(45 * this.profile.healSpeedMult);
          this.hp = Math.min(this.maxHp, this.hp + healAmt);
          this.actor.hp = this.hp;
          // Cure poison / bio-acid & slow
          this.staggerSlowTimer = 0;
          this.staggerSlowMult = 1.0;
          this.antigenMeter = Math.max(12, this.antigenMeter - 25);
          this.acidTickTimer = Math.max(this.acidTickTimer, 0.55);
          this.damageFlash = 0;
          this.audio.playHealInjector();
          this.vfx.spawnBurst(
            this._muzzlePos.set(this.position.x, this.position.y + 1.15, this.position.z),
            0x34d399,
            10,
            3.6,
            0.9
          );
          this.onStatusToast?.(`FIELD INJECTOR APPLIED (+${healAmt} HP · TOXINS PURGED)`);
        }
        if (this.healTimer <= 0) {
          activeHealProgress = 0;
        }
      }
    }

    if (this.activeWeaponWorldModel) {
      this.activeWeaponWorldModel.visible = this.healTimer <= 0;
    }
    if (this.injectorWorldModel) {
      this.injectorWorldModel.visible = this.healTimer > 0;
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

    // 4c. Auto-Draw on Fire / ADS / Reload while Holstered + smooth 0.35s holsterBlend ramp!
    const rawFiring = Boolean(st.firing || st.firePressed);
    if (
      this.isHolstered &&
      this.healTimer <= 0 &&
      (rawFiring || st.fireJustPressed || st.ads || (!interactedThisFrame && st.reloadJustPressed))
    ) {
      this.isHolstered = false;
      this.audio.playHolster(false);
    }
    const prevHolsterBlend = this.holsterBlend;
    const holsterStep = dt > 0 ? dt / 0.35 : 1;
    if (this.isHolstered) {
      this.holsterBlend = Math.min(1, this.holsterBlend + holsterStep);
    } else {
      this.holsterBlend = Math.max(0, this.holsterBlend - holsterStep);
    }
    // Restore hand bone parent cleanly when un-holstering crosses below the back-sling threshold (critical for melee crowbar!)
    if (prevHolsterBlend >= 0.48 && this.holsterBlend < 0.48 && this.rigged) {
      this.assets.syncWeaponSocket(this.rigged, this.healTimer > 0 ? 'trauma_injector' : this.currentWeaponState.id);
    }
    const holsterBlocksWeapon = this.isHolstered || this.holsterBlend >= 0.25;

    // 4d. COD Mobile "1-Tap ADS Fire" resolution (disabled for melee weapons, rolls, vaults, heals, holster & grenades)
    const hipFiring = Boolean(st.hipFirePressed);
    const rightPrimaryFiring = rawFiring && !hipFiring;
    const isTouchFireMode =
      input.activeDevice === 'touch' || (this.isMobileDevice && !input.gamepadConnected);
    const allowOneTapAds =
      this.oneTapAdsFire &&
      isTouchFireMode &&
      !wSpec.isMelee &&
      !hipFiring &&
      !holsterBlocksWeapon &&
      !this.isThrowingGrenade() &&
      this.reloadTimer <= 0 &&
      this.slideTimer <= 0 &&
      this.dodgeRollTimer <= 0 &&
      this.healTimer <= 0;

    const isCompoundBow = wSpec.id === 'compound_bow';
    if (allowOneTapAds) {
      if (rightPrimaryFiring) {
        this.oneTapAdsReleaseTimer = isCompoundBow ? 0.22 : 0.28;
      } else if (isCompoundBow && this.bowDrawing && this.oneTapAdsReleaseTimer > 0) {
        this.oneTapAdsReleaseTimer = 0.22;
      } else if (this.oneTapAdsReleaseTimer > 0) {
        this.oneTapAdsReleaseTimer = Math.max(0, this.oneTapAdsReleaseTimer - dt);
      }
    } else {
      this.oneTapAdsReleaseTimer = 0;
    }

    const effectiveAds =
      !wSpec.isMelee &&
      !holsterBlocksWeapon &&
      !this.isThrowingGrenade() &&
      this.dodgeRollTimer <= 0 &&
      this.healTimer <= 0 &&
      this.vaultAnimTimer <= 0 &&
      (st.ads ||
        (this.oneTapAdsReleaseTimer > 0 &&
          !hipFiring &&
          this.reloadTimer <= 0 &&
          this.slideTimer <= 0));
    this.isAdsActive = effectiveAds;
    if (effectiveAds && !this.prevEffectiveAds) {
      this.adsJustEnteredTimer = 0.26;
    } else if (!effectiveAds) {
      this.adsJustEnteredTimer = 0;
      this.lockedAssistActor = null;
    } else if (this.adsJustEnteredTimer > 0) {
      this.adsJustEnteredTimer = Math.max(0, this.adsJustEnteredTimer - dt);
    }
    this.prevEffectiveAds = effectiveAds;

    const rawBinaryAdsScale =
      st.ads || input.externalAdsActive ? input.adsSensitivityMultiplier : 1.0;
    input.externalAdsActive = effectiveAds;

    // 5. Aiming, Optical FOV-Proportional Sensitivity, Balanced Aim Assist & Smooth Recoil Recovery
    {
      const isAssistDevice = this.isMobileDevice || input.activeDevice !== 'kbm';
      const assistEnabled = isAssistDevice && this.aimAssistLevel !== 'off';

      this.aimingAtEnemy = this.checkAimOverEnemy(physics);
      let frictionMult = 1.0;
      if (assistEnabled) {
        const inFrictionHalo = this.aimingAtEnemy || this.checkFrictionHalo();
        if (inFrictionHalo) {
          frictionMult = this.aimAssistLevel === 'strong' ? 0.48 : 0.58;
        }
      }

      const targetSmoothAdsScale = THREE.MathUtils.lerp(
        1.0,
        input.adsSensitivityMultiplier,
        this.cameraCtrl.adsLerp
      );
      const adsScaleCorrection =
        rawBinaryAdsScale > 1e-4 ? targetSmoothAdsScale / rawBinaryAdsScale : 1.0;
      const zoomSensScale =
        effectiveAds || this.cameraCtrl.adsLerp > 0.01 ? this.cameraCtrl.getZoomSensitivityScale() : 1.0;
      const sensMult = frictionMult * adsScaleCorrection * zoomSensScale;
      const userYawDelta = -st.aimDeltaX * sensMult;
      const userPitchDelta = -st.aimDeltaY * sensMult;

      this.cameraCtrl.addLookInput(userYawDelta, userPitchDelta, this.cameraCtrl.minPitch, this.cameraCtrl.maxPitch);

      if (assistEnabled) {
        this.applyBalancedAimAssist(
          dt,
          physics,
          input,
          effectiveAds,
          rawFiring,
          userYawDelta,
          userPitchDelta
        );
      } else {
        this.resetAimAssistDiag();
      }

      if (userPitchDelta < 0 && this.pendingRecoilPitch > 0) {
        this.pendingRecoilPitch = Math.max(0, this.pendingRecoilPitch + userPitchDelta);
      }

      this.recoilRecoveryDelay = Math.max(0, this.recoilRecoveryDelay - dt);
      if (this.recoilRecoveryDelay <= 0 && this.pendingRecoilPitch > 0.0002) {
        const recStep = this.pendingRecoilPitch * (dt > 0 ? 1 - Math.exp(-9.5 * dt) : 1);
        const applied = recStep < 0.00015 ? this.pendingRecoilPitch : recStep;
        this.cameraCtrl.addLookInput(0, -applied, this.cameraCtrl.minPitch, this.cameraCtrl.maxPitch);
        this.pendingRecoilPitch = Math.max(0, this.pendingRecoilPitch - applied);
      }

      this.cameraCtrl.stepLookSmoothing(dt);
      const allowFreeOrbit =
        this.freeLookActive &&
        this.cameraCtrl.mode === 'tps' &&
        !effectiveAds &&
        !rawFiring;
      if (!allowFreeOrbit) {
        if (this.freeLookActive && (effectiveAds || rawFiring || this.cameraCtrl.mode === 'fps')) {
          this.freeLookActive = false;
        }
        this.yaw = this.cameraCtrl.yaw;
      }
    }

    // 6. Locomotion across all 12 Canonical Poses
    if (this.freeLookActive && this.cameraCtrl.mode === 'tps') {
      this._moveFwd.set(Math.sin(this.yaw), 0, Math.cos(this.yaw));
      this._moveRight.set(-Math.cos(this.yaw), 0, Math.sin(this.yaw));
    } else {
      this.cameraCtrl.getMovementBasis(this._moveFwd, this._moveRight);
    }
    this._moveDir.set(0, 0, 0);
    this._moveDir.addScaledVector(this._moveFwd, -st.moveY);
    this._moveDir.addScaledVector(this._moveRight, st.moveX);
    const moveMag = Math.min(1, this._moveDir.length());
    this._lastMoveMag = moveMag;
    if (moveMag > 0.001) this._moveDir.divideScalar(moveMag);

    this.forward.set(Math.sin(this.yaw), 0, Math.cos(this.yaw)).normalize();
    this._camRightBasis.set(-Math.cos(this.yaw), 0, Math.sin(this.yaw));

    const movingFast = moveMag > 0.25;
    const crouchJustEngaged = st.crouch && !this.prevCrouch;

    // 6a. Prone Toggle & Overhead Ceiling Clearance Guard (`physics.canStandUp`)
    if (st.proneToggleJustPressed) {
      if (this.proneActive) {
        if (physics.canStandUp(this.position, 1.82)) {
          this.proneActive = false;
          input.clearCrouch();
        } else if (physics.canStandUp(this.position, 1.08)) {
          this.proneActive = false;
          input.setCrouch(true);
        } else {
          this.onStatusToast?.('LOW CEILING — CANNOT STAND');
        }
      } else if (this.grounded && this.dodgeRollTimer <= 0 && this.vaultAnimTimer <= 0) {
        this.proneActive = true;
        this.slideTimer = 0;
        input.clearCrouch();
        this.prevCrouch = false;
      }
    }

    // Pressing Crouch while prone rises cleanly to crouch if overhead clears 1.08m
    if (this.proneActive && crouchJustEngaged) {
      if (physics.canStandUp(this.position, 1.08)) {
        this.proneActive = false;
        input.setCrouch(true);
      } else {
        input.clearCrouch();
      }
    }

    // Prevent standing up from crouch under low ceilings
    if (
      !this.proneActive &&
      !st.crouch &&
      this.prevCrouch &&
      !st.slideJustPressed &&
      !st.dodgeRollJustPressed &&
      !physics.canStandUp(this.position, 1.82)
    ) {
      input.setCrouch(true);
    }

    // 6b. Evasive Dodge Roll (Pose 06: AltLeft / KeyX / double-tap C or B while moving)
    if (
      st.dodgeRollJustPressed &&
      this.grounded &&
      this.dodgeRollTimer <= 0 &&
      this.dodgeRollCooldown <= 0 &&
      this.vaultAnimTimer <= 0 &&
      (this.overdriveTimer > 0 || (!this.staminaExhausted && this.stamina >= 6))
    ) {
      if (this.proneActive && !physics.canStandUp(this.position, 1.08)) {
        this.onStatusToast?.('LOW CEILING — CANNOT ROLL');
      } else {
        this.dodgeRollTimer = this._dodgeRollDuration;
        this.dodgeRollCooldown = 0.72;
        this.slideTimer = 0;
        this.proneActive = false;
        this.saveAndCancelReload();
        this.pendingMeleeImpact = false;
        this.cancelBowDrawForInterrupt();
        if (this.grenadeAimKind !== null) {
          this.grenadeAimKind = null;
          this.grenadeCookTimer = 0;
        }
        this._dodgeRollDir.copy(moveMag > 0.15 ? this._moveDir : this.forward);
        this._dodgeRollDir.y = 0;
        if (this._dodgeRollDir.lengthSq() > 1e-6) {
          this._dodgeRollDir.normalize();
        } else {
          this._dodgeRollDir.copy(this.forward);
        }
        const rightDot = this._dodgeRollDir.dot(this._camRightBasis);
        this.dodgeRollDirX = rightDot < -0.35 ? -1 : rightDot > 0.35 ? 1 : 0;
        if (this.overdriveTimer <= 0) {
          this.stamina = Math.max(0, this.stamina - 12);
          if (this.stamina <= 0.1) {
            this.stamina = 0;
            this.staminaExhausted = true;
          }
        }
        input.clearCrouch();
        this.prevCrouch = false;
      }
    }

    if (this.dodgeRollTimer > 0) {
      this.dodgeRollTimer = Math.max(0, this.dodgeRollTimer - dt);
      if (this.dodgeRollTimer <= 0 && !physics.canStandUp(this.position, 1.82)) {
        if (physics.canStandUp(this.position, 1.08)) {
          input.setCrouch(true);
        } else {
          this.proneActive = true;
        }
      }
    }

    // 6c. Always-Reliable Non-Locking Tactical Slide (Pose 04)
    const forwardFastSlideIntent =
      moveMag > 0.45 && (st.sprint || this.wasSprinting || Boolean(st.slideJustPressed));
    const slideRequested =
      !this.proneActive &&
      this.dodgeRollTimer <= 0 &&
      (Boolean(st.slideJustPressed) ||
        (crouchJustEngaged && !effectiveAds && (st.sprint || this.wasSprinting || forwardFastSlideIntent)));

    if (
      slideRequested &&
      moveMag > 0.25 &&
      this.grounded &&
      this.slideTimer <= 0 &&
      this.slideCooldown <= 0 &&
      this.vaultAnimTimer <= 0
    ) {
      this.slideTimer = 0.56;
      this.slideCooldown = 0.58;
      this.cancelBowDrawForInterrupt();
      this._slideDir.copy(moveMag > 0.05 ? this._moveDir : this.forward);
      this._slideTiltSign = st.moveX < -0.1 ? -1 : 1;
      if (this.overdriveTimer <= 0) {
        this.stamina = Math.max(0, this.stamina - 6);
        if (this.stamina <= 0.1) {
          this.stamina = 0;
          this.staminaExhausted = true;
        }
      }
      this.wasSprinting = true;
      input.clearCrouch();
      this.prevCrouch = false;
    } else {
      this.prevCrouch = input.state.crouch;
    }

    let slideJustFinished = false;
    if (this.slideTimer > 0) {
      this.slideTimer = Math.max(0, this.slideTimer - dt);
      if (st.jumpJustPressed) {
        if (physics.canStandUp(this.position, 1.82)) {
          this.slideTimer = 0;
          this.wasSprinting = true;
          this.airborneSprintCarry = true;
        }
      } else if (this.slideTimer <= 0) {
        slideJustFinished = true;
      }
    }

    if (slideJustFinished) {
      if (!physics.canStandUp(this.position, 1.82)) {
        if (physics.canStandUp(this.position, 1.08)) {
          input.setCrouch(true);
        } else {
          this.proneActive = true;
        }
        this.wasSprinting = false;
      } else if (movingFast && !effectiveAds && !input.state.crouch) {
        if (!this.staminaExhausted && this.stamina > 0.5) {
          this.wasSprinting = true;
          this.sprintLandingGraceTimer = 0.22;
        } else {
          this.wasSprinting = false;
        }
      }
    }

    this.cameraCtrl.setSlideState(this.slideTimer > 0, this._slideTiltSign);

    // 6d. Jump-Only Forward-Facing Barrier & Elevated Catwalk Railing Vault Initiation (Pose 07)
    // CRITICAL: Require active forward alignment (both input AND actual velocity in mid-air!) so jumping
    // with your BACK to a barrier — even if you release the stick/keys mid-air — NEVER locks into a vault!
    const preGroundY = physics.getGroundHeight(this.position.x, this.position.z);
    const inputForwardDot =
      moveMag > 0.1 ? this._moveDir.x * this.forward.x + this._moveDir.z * this.forward.z : 0;
    const horizVelSq =
      this.locoKinematics.velX * this.locoKinematics.velX +
      this.locoKinematics.velZ * this.locoKinematics.velZ;
    const velForwardDot =
      horizVelSq > 0.04
        ? (this.locoKinematics.velX * this.forward.x + this.locoKinematics.velZ * this.forward.z) /
          Math.sqrt(horizVelSq)
        : 0;
    const groundedForwardIntent = moveMag > 0.1 ? inputForwardDot > 0.42 : true;
    const airborneForwardIntent = moveMag > 0.2 && inputForwardDot > 0.42 && velForwardDot > 0.42;
    const probeVaultDirX = moveMag > 0.1 ? this._moveDir.x : this.forward.x;
    const probeVaultDirZ = moveMag > 0.1 ? this._moveDir.z : this.forward.z;
    const waistBarrierAhead =
      st.jumpJustPressed &&
      this.grounded &&
      groundedForwardIntent &&
      this._vaultCooldown <= 0 &&
      !this.proneActive &&
      this.slideTimer <= 0 &&
      this.dodgeRollTimer <= 0 &&
      physics.hasWaistHighBarrierAhead(this.position, probeVaultDirX, probeVaultDirZ, 0.96, 0.48);

    if (st.jumpJustPressed && this.grounded && this.dodgeRollTimer <= 0) {
      if (this.proneActive) {
        if (physics.canStandUp(this.position, 1.82)) {
          this.proneActive = false;
        } else if (physics.canStandUp(this.position, 1.08)) {
          this.proneActive = false;
          input.setCrouch(true);
        } else {
          this.onStatusToast?.('LOW CEILING — CANNOT STAND');
        }
      } else if (waistBarrierAhead) {
        // Explicit Forward-Facing Jump at a waist-high barrier or catwalk railing vaults cleanly over it!
        this.cancelBowDrawForInterrupt();
        const vdLen = Math.hypot(probeVaultDirX, probeVaultDirZ);
        this._vaultDirX = vdLen > 1e-4 ? probeVaultDirX / vdLen : this.forward.x;
        this._vaultDirZ = vdLen > 1e-4 ? probeVaultDirZ / vdLen : this.forward.z;
        this._vaultElapsed = 0;
        this.vaultAnimTimer = Math.max(this._vaultDuration, 0.46);
        this.vaultTimer = Math.max(this._vaultDuration, 0.46);
        this.verticalVel = 4.2;
        this.grounded = false;
        this.rigged?.layeredAnim?.triggerVault();
        input.clearCrouch();
        this.prevCrouch = false;
        if (this.wasSprinting || st.sprint) {
          this.airborneSprintCarry = true;
          this.wasSprinting = true;
        }
      } else if (!input.state.crouch || physics.canStandUp(this.position, 1.82)) {
        this.verticalVel = 6.75;
        this.grounded = false;
        if (this.wasSprinting || st.sprint || this.slideTimer > 0) {
          this.airborneSprintCarry = true;
          this.wasSprinting = true;
        }
      }
    }

    // Pressing sprint while moving from prone rises if clear
    if (this.proneActive && st.sprint && movingFast) {
      if (physics.canStandUp(this.position, 1.82)) {
        this.proneActive = false;
      }
    }

    if (!this.grounded && (!movingFast || effectiveAds)) {
      this.airborneSprintCarry = false;
    }

    // Stamina Exhaustion Hysteresis (Holstered weapon reduces sprint stamina drain by -25%!)
    if (this.overdriveTimer > 0) {
      this.staminaExhausted = false;
      this.stamina = Math.min(this.maxStamina, this.stamina + 40 * dt);
    }
    const holsterBoostActive = this.holsterBlend > 0.35;
    const canSprintGround =
      movingFast &&
      !effectiveAds &&
      !input.state.crouch &&
      !this.proneActive &&
      this.slideTimer <= 0 &&
      this.dodgeRollTimer <= 0 &&
      this.healTimer <= 0;
    const hasSprintStamina = this.overdriveTimer > 0 || (!this.staminaExhausted && this.stamina > 0.5);
    const groundWantsSprint =
      this.grounded &&
      canSprintGround &&
      hasSprintStamina &&
      (st.sprint || (this.wasSprinting && this.sprintLandingGraceTimer > 0));
    const airborneSprinting =
      !this.grounded &&
      movingFast &&
      !effectiveAds &&
      !this.proneActive &&
      (this.airborneSprintCarry || (st.sprint && hasSprintStamina));
    const wantsSprint = groundWantsSprint || airborneSprinting;

    if (this.grounded && this.slideTimer <= 0) {
      if (groundWantsSprint) {
        this.wasSprinting = true;
      } else if (
        !movingFast ||
        effectiveAds ||
        input.state.crouch ||
        this.proneActive ||
        this.dodgeRollTimer > 0 ||
        this.healTimer > 0 ||
        this.staminaExhausted ||
        (!st.sprint && this.sprintLandingGraceTimer <= 0)
      ) {
        this.wasSprinting = false;
      }
    } else if (!this.grounded) {
      this.wasSprinting = airborneSprinting;
    }

    if (groundWantsSprint) {
      if (this.overdriveTimer <= 0) {
        const holsterStaminaMult = holsterBoostActive ? 0.75 : 1.0;
        this.stamina = Math.max(0, this.stamina - 15 * holsterStaminaMult * dt);
        if (this.stamina <= 0.1) {
          this.stamina = 0;
          this.staminaExhausted = true;
          this.wasSprinting = false;
        }
      }
    } else if (this.slideTimer <= 0 && this.dodgeRollTimer <= 0 && !airborneSprinting) {
      this.stamina = Math.min(this.maxStamina, this.stamina + 26 * dt);
      if (this.staminaExhausted && this.stamina >= 22) {
        this.staminaExhausted = false;
      }
    }

    let speed = this.profile.moveSpeed * this.staggerSlowMult;
    const tacGripSprintMult = this.gearBuffs.tac_grip ? 1.06 : 1.0;
    if (this.dodgeRollTimer > 0) {
      const rp = 1 - this.dodgeRollTimer / this._dodgeRollDuration;
      speed *= 1.45 + Math.sin(rp * Math.PI) * 0.45;
    } else if (this.slideTimer > 0) {
      const slideBoost = this.slideTimer > 0.16 ? 1.22 : THREE.MathUtils.lerp(1.0, 1.22, this.slideTimer / 0.16);
      speed *= this.profile.sprintMult * slideBoost * tacGripSprintMult;
    } else if (this.proneActive) {
      speed *= 0.36;
    } else if (this.healTimer > 0) {
      speed *= 0.42;
    } else if (wantsSprint) {
      speed *= this.profile.sprintMult * tacGripSprintMult;
    } else if (input.state.crouch) {
      speed *= 0.56;
    } else if (effectiveAds) {
      speed *= 0.68;
    }
    // Holstered / Stowed Weapon Tactical Agility Bonus (+22% walk/run/sprint speed!)
    if (holsterBoostActive && !this.proneActive && this.healTimer <= 0 && this.dodgeRollTimer <= 0) {
      speed *= 1.22;
    }
    if (this.overdriveTimer > 0) {
      speed *= 1.15;
    }

    // Track active vault elapsed time with strict 0.62s anti-lock ceiling
    const wasVaultingAnim = this.vaultAnimTimer > 0;
    if (wasVaultingAnim) {
      this._vaultElapsed += dt;
      if (this._vaultElapsed >= 0.62) {
        this.vaultAnimTimer = 0;
        this.vaultTimer = 0;
        this._vaultElapsed = 0;
        this._vaultCooldown = 0.35;
      }
    }

    // Forward-facing jump-only barrier vault permission (NEVER locks when back-facing or releasing stick mid-air!)
    const activeVaultInProgress = (this.vaultTimer > 0 || this.vaultAnimTimer > 0) && this._vaultElapsed < 0.62;
    const canVault =
      activeVaultInProgress ||
      waistBarrierAhead ||
      (!this.grounded &&
        this.position.y > preGroundY + 0.32 &&
        airborneForwardIntent &&
        this._vaultCooldown <= 0);
    const vaultMinSpd = this.profile.moveSpeed * 1.18;
    const rawDesiredVelX =
      this.dodgeRollTimer > 0
        ? this._dodgeRollDir.x * speed
        : this.slideTimer > 0
        ? this._slideDir.x * speed
        : this.vaultAnimTimer > 0
        ? this._vaultDirX * Math.max(speed * Math.max(0.75, moveMag), vaultMinSpd)
        : this._moveDir.x * speed * moveMag;
    const rawDesiredVelZ =
      this.dodgeRollTimer > 0
        ? this._dodgeRollDir.z * speed
        : this.slideTimer > 0
        ? this._slideDir.z * speed
        : this.vaultAnimTimer > 0
        ? this._vaultDirZ * Math.max(speed * Math.max(0.75, moveMag), vaultMinSpd)
        : this._moveDir.z * speed * moveMag;

    // Responsive AAA locomotion inertia (snappy start/brake; instant during acrobatics so rolls, slides & vaults stay crisp)
    if (this.dodgeRollTimer > 0 || this.slideTimer > 0 || this.vaultAnimTimer > 0) {
      this.locoKinematics.velX = rawDesiredVelX;
      this.locoKinematics.velZ = rawDesiredVelZ;
      this.locoKinematics.planarSpeed = Math.hypot(rawDesiredVelX, rawDesiredVelZ);
      this.locoKinematics.justTriggeredStopScuff = false;
    } else {
      this.locoKinematics.stepVelocity(
        dt,
        rawDesiredVelX,
        rawDesiredVelZ,
        this.grounded,
        wantsSprint,
        this.footPhase.leadingFoot
      );
    }

    if (this.locoKinematics.justTriggeredStopScuff) {
      this.rigged?.layeredAnim?.triggerRunStop(this.locoKinematics.runStopFoot);
      this.audio.playBootScuff(this.locoKinematics.runStopIntensity);
    }

    const moveVecX = this.locoKinematics.velX + this._knockVel.x;
    const moveVecZ = this.locoKinematics.velZ + this._knockVel.z;

    const preMoveX = this.position.x;
    const preMoveY = this.position.y;
    const preMoveZ = this.position.z;
    physics.resolveCircleMovement(this.position, moveVecX * dt, moveVecZ * dt, 0.42, canVault, this._vaultInfo);
    const actualSpeed =
      dt > 1e-4 ? Math.hypot(this.position.x - preMoveX, this.position.z - preMoveZ) / dt : 0;

    if (this._vaultInfo.vaulting && this._vaultElapsed < 0.56) {
      if (this.vaultAnimTimer <= 0 && this._vaultCooldown <= 0 && airborneForwardIntent) {
        const vdLen = Math.hypot(probeVaultDirX, probeVaultDirZ);
        this._vaultDirX = vdLen > 1e-4 ? probeVaultDirX / vdLen : this.forward.x;
        this._vaultDirZ = vdLen > 1e-4 ? probeVaultDirZ / vdLen : this.forward.z;
        this._vaultElapsed = 0;
        this.vaultAnimTimer = this._vaultDuration;
        this.rigged?.layeredAnim?.triggerVault();
      }
      if (this.vaultAnimTimer > 0) {
        this.vaultTimer = Math.max(this.vaultTimer, Math.min(0.24, 0.58 - this._vaultElapsed));
      }
      this.cancelBowDrawForInterrupt();
      this.proneActive = false;
      input.clearCrouch();
      this.prevCrouch = false;
    } else if (wasVaultingAnim && this.vaultAnimTimer <= 0) {
      this._vaultElapsed = 0;
      this._vaultCooldown = Math.max(this._vaultCooldown, 0.24);
    }

    // Exponentially damp knockback velocity cleanly
    const knockDamp = Math.max(0, 1 - dt * 11.5);
    this._knockVel.x *= knockDamp;
    this._knockVel.z *= knockDamp;
    if (this._knockVel.lengthSq() < 0.002) {
      this._knockVel.set(0, 0, 0);
    }

    // Re-sample ground height with strict MAX_STEP_UP (<= 0.55m) guard:
    // NEVER snap a grounded or low-jumping player upward > 0.55m in a single tick (kills 3.4m Sektor-9 under-deck teleport!).
    const MAX_STEP_UP = 0.55;
    const rawGroundY = physics.getGroundHeight(this.position.x, this.position.z);
    const groundY =
      rawGroundY - preMoveY > MAX_STEP_UP
        ? preGroundY <= preMoveY + MAX_STEP_UP
          ? preGroundY
          : preMoveY
        : rawGroundY;
    const vaultFloorY = this._vaultInfo.vaulting ? Math.max(groundY, this._vaultInfo.vaultHeight) : groundY;

    if (this.grounded) {
      const dy = vaultFloorY - this.position.y;
      if (dy < -1.1) {
        this.grounded = false;
        this.verticalVel = 0;
        if (this.wasSprinting || st.sprint) {
          this.airborneSprintCarry = true;
        }
      } else {
        const lerpedY = THREE.MathUtils.lerp(this.position.y, vaultFloorY, Math.min(1, dt * 18));
        const clampedY = this._vaultInfo.vaulting ? lerpedY : Math.min(lerpedY, this.position.y + MAX_STEP_UP);
        this.position.y = clampedY;
        if (Math.abs(this.position.y - vaultFloorY) < 0.012) {
          this.position.y = Math.min(vaultFloorY, preMoveY + MAX_STEP_UP);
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
        if (
          this.airborneSprintCarry &&
          movingFast &&
          !effectiveAds &&
          !input.state.crouch &&
          !this.proneActive &&
          !this.staminaExhausted &&
          this.stamina > 0.5
        ) {
          this.wasSprinting = true;
          this.sprintLandingGraceTimer = 0.25;
        }
        this.airborneSprintCarry = false;
        this.audio.playFootstep(this.resolveFootstepSurface(currentArena), true);
      }
    }

    // Sync stance-aware Rapier player capsule height (standing 1.82m, crouch/slide/roll 1.08m, prone 0.48m)
    const targetStanceHeight = this.proneActive
      ? 0.48
      : input.state.crouch || this.slideTimer > 0 || this.dodgeRollTimer > 0
      ? 1.08
      : 1.82;
    physics.setPlayerStanceHeight(targetStanceHeight);
    physics.syncPlayerBody(this.position);

    // 6e. Take Cover / Wall-Lean Peek Detection (Pose 08 — zero allocations)
    const canTakeCover =
      this.grounded &&
      !wantsSprint &&
      this.slideTimer <= 0 &&
      this.dodgeRollTimer <= 0 &&
      this.vaultAnimTimer <= 0 &&
      !this.proneActive &&
      this.healTimer <= 0;
    let targetCover = 0;
    let targetPeek = 0;
    if (canTakeCover && physics.probeCoverState(this.position, this.forward, this._camRightBasis, this._coverProbe)) {
      targetCover = 1;
      if (st.coverLeanDir !== 0) {
        targetPeek = st.coverLeanDir;
      } else if (effectiveAds || rawFiring) {
        if (this._coverProbe.openCornerDir !== 0) {
          targetPeek = this._coverProbe.openCornerDir;
        } else if (Math.abs(st.moveX) > 0.25) {
          targetPeek = st.moveX < 0 ? -1 : 1;
        }
      }
    }
    const coverAlpha = dt > 0 ? 1 - Math.exp(-12 * dt) : 1;
    const peekAlpha = dt > 0 ? 1 - Math.exp(-14 * dt) : 1;
    this.coverBlend += (targetCover - this.coverBlend) * coverAlpha;
    this.coverPeekDir += (targetPeek - this.coverPeekDir) * peekAlpha;
    if (this.coverBlend < 0.002 && targetCover === 0) this.coverBlend = 0;
    if (Math.abs(this.coverPeekDir) < 0.002 && targetPeek === 0) this.coverPeekDir = 0;

    // Advance Prone Crawl blend & continuous alternating crawl phase
    const proneTarget = this.proneActive ? 1 : 0;
    const proneAlpha = dt > 0 ? 1 - Math.exp(-12 * dt) : 1;
    this.proneBlend += (proneTarget - this.proneBlend) * proneAlpha;
    if (this.proneBlend < 0.002 && proneTarget === 0) this.proneBlend = 0;
    if (this.proneActive && actualSpeed > 0.15) {
      this.proneCrawlPhase += actualSpeed * dt * 2.8;
    }

    // Advance Tactical Sprint Lean blend
    const sprintLeanTarget = wantsSprint && this.grounded && this.slideTimer <= 0 ? 1 : 0;
    this.sprintLeanBlend += (sprintLeanTarget - this.sprintLeanBlend) * (dt > 0 ? 1 - Math.exp(-12 * dt) : 1);

    // Step Turn-in-Place root yaw, curved-sprint banking & landing compression spring
    const allowTurnInPlace =
      this.grounded &&
      this.slideTimer <= 0 &&
      this.dodgeRollTimer <= 0 &&
      this.vaultAnimTimer <= 0 &&
      !this.proneActive &&
      this.healTimer <= 0 &&
      this.coverBlend < 0.25;
    this.locoKinematics.stepPosture(
      dt,
      this.yaw,
      this.verticalVel,
      this.grounded,
      effectiveAds || rawFiring,
      allowTurnInPlace
    );
    if (this.locoKinematics.justTriggeredTurnStep && this.locoKinematics.turnStepDir !== 0) {
      this.rigged?.layeredAnim?.triggerTurnInPlace(this.locoKinematics.turnStepDir);
      this.audio.playBootScuff(0.42);
    }

    // Step 3rd-person weapon recoil & hit-flinch secondary spring
    this.weaponRecoilSpring.update(dt);
    this.hitFlinchYaw *= Math.max(0, 1 - dt * 11);
    if (Math.abs(this.hitFlinchYaw) < 0.0005) this.hitFlinchYaw = 0;

    // Dynamic competitive crosshair bloom (tightens on prone/ADS/crouch/bow-draw, expands on sprint/recoil)
    const targetSpread = effectiveAds
      ? 0.14
      : moveMag * (wantsSprint ? 0.85 : 0.45) +
        this.cameraCtrl.recoilPitch * 5.2 +
        (this.proneActive ? -0.24 : input.state.crouch ? -0.15 : 0) -
        this.bowCharge * 0.28;
    this.crosshairSpread = THREE.MathUtils.lerp(
      this.crosshairSpread,
      THREE.MathUtils.clamp(targetSpread, 0, 1.35),
      Math.min(1, dt * 14)
    );

    // Compute locomotion heading relative to facing yaw for FootPhaseTracker & hip twist
    const moveLocalFwd =
      actualSpeed > 0.15
        ? (this.locoKinematics.velX * this.forward.x + this.locoKinematics.velZ * this.forward.z) /
          Math.max(0.2, this.locoKinematics.planarSpeed)
        : 0;
    const isBackpedalingLoco = moveLocalFwd < -0.22 && !this.proneActive;

    // Advance FootPhaseTracker (synchronized to active LayeredAnimController stride phase!)
    this.footPhase.update(
      dt,
      this.slideTimer > 0 || this.dodgeRollTimer > 0 ? 0 : actualSpeed,
      this.grounded,
      input.state.crouch,
      wantsSprint,
      isBackpedalingLoco,
      this.rigged?.layeredAnim?.normalizedLocoPhase,
      this.rigged?.layeredAnim?.activeStepsPerCycle ?? 2
    );

    // Sync FootPhaseTracker wave & landing dip directly into CameraController (100% phase-locked FPS head-bob!)
    const landingDipMeters = THREE.MathUtils.clamp(this.locoKinematics.landingSpring.value * 0.045, -0.16, 0.06);
    this.cameraCtrl.setStrideBob(this.footPhase.bobVertical, this.footPhase.bobLateral, landingDipMeters);

    // Phase-locked tactical footsteps triggered on real L/R boot ground-strike events!
    if (this.grounded && !this.proneActive && this.slideTimer <= 0 && this.dodgeRollTimer <= 0) {
      if (this.footPhase.justPlantedFoot) {
        this.audio.playFootstep(this.resolveFootstepSurface(currentArena), wantsSprint);
        if (wantsSprint && this.steadyBreathTimer <= 0) {
          this.factions.emitSound(this.position, 14 * this.profile.noiseMult, 0.45, 'PLAYER_IMMUNE');
        }
      }
      this.footstepTimer = 0.15;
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
        this.applyDamage(9.8, 'INFECTED', 'Bio-Spitter Acid', acidPoolPos, true, undefined, 'acid');
      }
    } else {
      this.acidTickTimer = Math.max(0.08, this.acidTickTimer - dt);
    }

    // 8. Reload Logic (skipped for melee weapons like barbed_crowbar; boosted +35% by Clara's catalyst_triage!)
    const effectiveMagSize = this.getEffectiveMagSize(wSpec);
    let reloadRate = 1.0 + (this.gearBuffs.tac_grip ? 0.22 : 0);
    if (symbiosisEnabled && this.antigenMeter >= 60) reloadRate *= 1.2;
    if (this.biochemSurgeTimer > 0) reloadRate *= 1.45;
    if (this.catalystTriageTimer > 0) reloadRate *= 1.35;
    if (this.overdriveTimer > 0) reloadRate *= 1.45;
    if (wSpec.isMelee || this.healTimer > 0 || this.isHolstered) {
      this.saveAndCancelReload();
    } else if (this.reloadTimer > 0) {
      this.reloadTimer -= dt * reloadRate;
      if (!wSpec.isMelee && wSpec.id !== 'compound_bow' && wSpec.reloadTime > 0.01) {
        const cp = getReloadCheckpoints(this._reloadCheckpointsScratch);
        const progress = THREE.MathUtils.clamp(1 - this.reloadTimer / wSpec.reloadTime, 0, 1);
        if (progress >= cp.boltRack) {
          this.reloadStage = 3;
          wState.reloadStage = 3;
        } else if (progress >= cp.magIn) {
          if (this.reloadStage < 2) {
            this.reloadStage = 2;
            wState.reloadStage = 2;
          }
        } else if (progress >= cp.magOut) {
          if (this.reloadStage < 1) {
            this.reloadStage = 1;
            wState.reloadStage = 1;
          }
        }
      }
      if (this.reloadTimer <= 0) {
        const needed = Math.max(0, effectiveMagSize - wState.mag);
        const load = Math.min(needed, wState.reserve);
        wState.mag += load;
        wState.reserve -= load;
        this.reloadTimer = 0;
        this.reloadStage = 0;
        wState.reloadStage = 0;
      }
      if (wSpec.id === 'compound_bow') {
        this.resetBowDrawState();
      }
    } else if (
      !interactedThisFrame &&
      !holsterBlocksWeapon &&
      !this.isThrowingGrenade() &&
      st.reloadJustPressed &&
      wState.mag < effectiveMagSize &&
      wState.reserve > 0
    ) {
      this.startOrResumeReload(wState, wSpec, reloadRate);
    }

    input.adsFrictionActive = false;

    // 10. Firing Weapon & Compound Bow Draw-Charge (blocked while holstered >= 0.25 or throwing grenade)
    if (wSpec.isMelee || holsterBlocksWeapon || this.isThrowingGrenade()) {
      if (this.bowCharge > 0 || this.bowDrawing) {
        this.cancelBowDrawForInterrupt();
      }
    } else if (this.healTimer <= 0 && this.dodgeRollTimer <= 0) {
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
            this.startOrResumeReload(wState, wSpec, reloadRate);
          }
        }
      }
    }

    // 11. Physical Frag & Tactical Smoke Grenades (hold G/LB/FRAG to cook Frag w/ 3D arc; hold B/D-Pad Right/SMOKE for Smoke!)
    const activeGrenadeProgress = this.updateGrenadeThrows(dt, st, physics);

    // 11b. Legacy Distraction Flare Throw (only when not consuming Frag grenade input)
    if (
      st.flareJustPressed &&
      !st.throwFragHeld &&
      !st.throwFragJustReleased &&
      !this.isThrowingGrenade() &&
      this.flares > 0
    ) {
      this.flares--;
      this._muzzlePos.set(this.position.x, this.position.y + 1.45, this.position.z);
      this._flareVel.copy(this.forward).multiplyScalar(15.5);
      this._flareVel.y = 6.2;
      this.vfx.spawnFlare(this._muzzlePos, this._flareVel, false, true, 'flare');
      this.audio.playFlareToss();
      this.onStatusToast?.('DISTRACTION FLARE THROWN (28m ACOUSTIC LURE)');
    }

    // 12. Light Melee Swing (09) & Heavy Overhead Smash (10) — Impact-Apex Damage + 3D BVH LOS!
    const meleeSpeedMult =
      (this.catalystTriageTimer > 0 ? 1.35 : 1.0) * (this.overdriveTimer > 0 ? 1.2 : 1.0);
    if (
      st.heavyMeleeJustPressed &&
      this.meleeCooldown <= 0 &&
      this.dodgeRollTimer <= 0 &&
      !this.isThrowingGrenade()
    ) {
      if (this.healTimer > 0 && !this.healCommitted) this.healTimer = 0;
      this.performMelee(input, physics, currentArena, true, meleeSpeedMult);
    } else if (
      st.meleeJustPressed &&
      this.meleeCooldown <= 0 &&
      this.dodgeRollTimer <= 0 &&
      !this.isThrowingGrenade()
    ) {
      if (this.healTimer > 0 && !this.healCommitted) this.healTimer = 0;
      this.performMelee(input, physics, currentArena, false, meleeSpeedMult);
    }

    // Resolve deferred melee hit cleanly at swing impact apex (44% light / 58% heavy — never frame 0!)
    if (this.pendingMeleeImpact) {
      if (!this.alive || this.dodgeRollTimer > 0) {
        this.pendingMeleeImpact = false;
        this.pendingMeleeInput = null;
      } else {
        const meleeNormNow =
          this.meleeAnimDuration > 0.01
            ? THREE.MathUtils.clamp(1 - this.meleeAnimTimer / this.meleeAnimDuration, 0, 1)
            : 1;
        if (meleeNormNow >= this.pendingMeleeApexNorm || this.meleeAnimTimer <= 0) {
          this.pendingMeleeImpact = false;
          const meleeInputRef = this.pendingMeleeInput ?? input;
          this.pendingMeleeInput = null;
          this.resolveMeleeImpactApex(meleeInputRef, physics, currentArena);
        }
      }
    }

    // 13. Survivor Active Perk (Q / D-Pad Left / Touch Perk)
    if (st.perkJustPressed && this.perkCooldown <= 0) {
      this.activateSurvivorPerk(input);
    }

    // Smooth continuous Compound Bow pose weight (eliminates 65% -> 25% backward snap on draw start!)
    const targetBowVisualDraw =
      wSpec.id === 'compound_bow' &&
      this.reloadTimer <= 0 &&
      !holsterBlocksWeapon &&
      !this.isThrowingGrenade()
        ? this.bowDrawing
          ? Math.max(this.bowCharge, effectiveAds && wState.mag > 0 ? 0.18 : 0)
          : effectiveAds && wState.mag > 0
          ? 0.18
          : this.bowCharge
        : 0;
    const bowVisAlpha = dt > 0 ? 1 - Math.exp(-18 * dt) : 1;
    this.bowVisualDraw += (targetBowVisualDraw - this.bowVisualDraw) * bowVisAlpha;
    if (Math.abs(this.bowVisualDraw - targetBowVisualDraw) < 0.001) {
      this.bowVisualDraw = targetBowVisualDraw;
    }

    // 14. Update Rigged Survivor Animations & All 12 Canonical Poses + Field Auto-Injector Heal
    if (this.rigged) {
      const forwardSign =
        typeof this.rigged.root.userData.forwardSign === 'number'
          ? this.rigged.root.userData.forwardSign
          : 1;
      const rootAimYaw = allowTurnInPlace ? this.locoKinematics.actorRootYaw : this.yaw;
      const baseYaw = forwardSign < 0 ? rootAimYaw + Math.PI : rootAimYaw;

      const isSliding = this.slideTimer > 0;
      const isRolling = this.dodgeRollTimer > 0;
      const isVaulting = this.vaultAnimTimer > 0 || this._vaultInfo.vaulting;
      const isAirborneJump = !this.grounded && !isVaulting && !isSliding && !isRolling;
      const isCrouching = input.state.crouch || isSliding;
      const isBowAiming =
        wSpec.id === 'compound_bow' && !holsterBlocksWeapon && (this.bowVisualDraw > 0.04 || effectiveAds);

      const poseRate = dt > 0 ? 1 - Math.exp(-22 * dt) : 1;
      const slideEntryRate = isSliding && dt > 0 ? 1 - Math.exp(-38 * dt) : poseRate;
      const strafeRate = dt > 0 ? 1 - Math.exp(-14 * dt) : 1;
      this.visualPitchLean = THREE.MathUtils.lerp(this.visualPitchLean, 0, poseRate);
      this.visualRollLean = THREE.MathUtils.lerp(this.visualRollLean, 0, poseRate);
      this.visualDropY = THREE.MathUtils.lerp(this.visualDropY, 0, poseRate);
      this.slidePoseBlend = THREE.MathUtils.lerp(this.slidePoseBlend, isSliding ? 1 : 0, slideEntryRate);
      this.airbornePoseBlend = THREE.MathUtils.lerp(this.airbornePoseBlend, isAirborneJump ? 1 : 0, poseRate);

      let targetStrafeYaw = 0;
      let isBackpedaling = isBackpedalingLoco;
      if (actualSpeed > 0.18 && this.grounded && !isSliding && !isRolling && !this.proneActive) {
        const invSpd = 1 / Math.max(0.2, this.locoKinematics.planarSpeed);
        const vx = this.locoKinematics.velX * invSpd;
        const vz = this.locoKinematics.velZ * invSpd;
        const localFwd = vx * this.forward.x + vz * this.forward.z;
        const localLeft = vx * Math.cos(this.yaw) - vz * Math.sin(this.yaw);
        if (localFwd < -0.22) {
          isBackpedaling = true;
          targetStrafeYaw = THREE.MathUtils.clamp(
            Math.atan2(-localLeft, Math.max(0.28, -localFwd)),
            -0.733,
            0.733
          );
        } else {
          targetStrafeYaw = THREE.MathUtils.clamp(
            Math.atan2(localLeft, Math.max(0.28, Math.abs(localFwd))),
            -0.733,
            0.733
          );
        }
      }
      this.strafeHipYaw = THREE.MathUtils.lerp(this.strafeHipYaw, targetStrafeYaw, strafeRate);

      this.rigged.root.position.set(this.position.x, this.position.y + this.visualDropY, this.position.z);
      this.rigged.root.rotation.order = 'YXZ';
      this.rigged.root.rotation.set(this.visualPitchLean, baseYaw, this.visualRollLean);

      const isReloadingFirearm = this.reloadTimer > 0 && !wSpec.isMelee && wSpec.id !== 'compound_bow';
      const bowDrawW = this.bowVisualDraw;
      const adsUpperW =
        !holsterBlocksWeapon && (effectiveAds || rawFiring)
          ? Math.max(this.cameraCtrl.adsLerp, rawFiring ? 0.85 : 0)
          : 0;

      // Upper/Lower Layered Animation Controller (zero 80ms snaps, zero reload/bow statue ice-skating!)
      let mixerSpeed = 1.0;
      if (this.rigged.layeredAnim) {
        const locoSpeedForAnim =
          isSliding || isRolling || this.proneActive || this.healTimer > 0 || isAirborneJump ? 0 : actualSpeed;
        this.rigged.layeredAnim.update(
          dt,
          locoSpeedForAnim,
          input.state.crouch && !isSliding && !isAirborneJump && !this.proneActive,
          wantsSprint && this.grounded && !isSliding,
          isBackpedaling,
          isReloadingFirearm,
          bowDrawW,
          adsUpperW,
          isVaulting
        );
        if (isSliding || isRolling || this.proneActive || this.healTimer > 0) {
          mixerSpeed = 0.25;
        } else if (isAirborneJump) {
          mixerSpeed = 0.2;
        }
      } else {
        const desiredAnim: SurvivorAnimKey | 'crouch_idle' = isReloadingFirearm
          ? 'reload'
          : isBowAiming
          ? 'bow'
          : actualSpeed > 4.2
          ? 'run'
          : actualSpeed > 0.25
          ? 'walk'
          : 'idle';
        this.playSurvivorAnim(desiredAnim, 0.12, false);
      }

      const mixerDt = dt * mixerSpeed;
      if (dt > 0 && !isPaused && mixerDt > 0) {
        this.rigged.mixer.update(mixerDt);
        this.hasSavedPreAimPose = true;

        const rollProgress =
          this.dodgeRollTimer > 0
            ? THREE.MathUtils.clamp(1 - this.dodgeRollTimer / this._dodgeRollDuration, 0, 1)
            : 0;
        const vaultProgress =
          this.vaultAnimTimer > 0
            ? THREE.MathUtils.clamp(1 - this.vaultAnimTimer / this._vaultDuration, 0, 1)
            : 0;
        const meleeNorm =
          this.meleeAnimTimer > 0
            ? THREE.MathUtils.clamp(1 - this.meleeAnimTimer / Math.max(0.1, this.meleeAnimDuration), 0, 1)
            : 0;
        const lightMeleeProgress =
          this.meleeAnimTimer > 0 && !this.heavyMeleeActive ? Math.sin(meleeNorm * Math.PI) : 0;
        const heavySmashProgress =
          this.meleeAnimTimer > 0 && this.heavyMeleeActive ? meleeNorm : 0;

        const is2HFirearmMelee =
          this.meleeAnimTimer > 0 &&
          !wSpec.isMelee &&
          wSpec.id !== 'compound_bow' &&
          wSpec.id !== 'tactical_pistol' &&
          wSpec.id !== 'glock17_sup';
        const offHandWeight =
          wSpec.isMelee ||
          holsterBlocksWeapon ||
          activeGrenadeProgress > 0.01 ||
          this.reloadTimer > 0 ||
          (this.meleeAnimTimer > 0 && !is2HFirearmMelee) ||
          this.healTimer > 0 ||
          isRolling ||
          isVaulting
            ? 0
            : 1;

        this._locoPose.slideBlend = this.slidePoseBlend;
        this._locoPose.slideTiltSign = this._slideTiltSign;
        this._locoPose.airborneBlend = this.airbornePoseBlend;
        this._locoPose.verticalVel = this.verticalVel;
        this._locoPose.strafeHipYaw = this.strafeHipYaw;
        this._locoPose.sprintLeanBlend = this.sprintLeanBlend;
        this._locoPose.dodgeRollProgress = rollProgress;
        this._locoPose.dodgeRollDirX = this.dodgeRollDirX;
        this._locoPose.vaultProgress = vaultProgress;
        this._locoPose.coverBlend = this.coverBlend;
        this._locoPose.coverPeekDir = this.coverPeekDir;
        this._locoPose.heavySmashProgress = heavySmashProgress;
        this._locoPose.proneBlend = this.proneBlend;
        this._locoPose.proneCrawlPhase = this.proneCrawlPhase;
        this._locoPose.healProgress = activeHealProgress;
        this._locoPose.isMeleeWeapon = Boolean(wSpec.isMelee);
        this._locoPose.isAiming = !holsterBlocksWeapon && (effectiveAds || rawFiring);
        const stopScale = this.rigged.layeredAnim?.hasBakedRunStops ? 0.25 : 1.0;
        this._locoPose.runStopLeanPitch = this.locoKinematics.runStopLeanPitch * stopScale;
        this._locoPose.runStopPelvisDrop = this.locoKinematics.runStopPelvisDrop * stopScale;
        this._locoPose.turnInPlaceYaw = allowTurnInPlace ? this.locoKinematics.upperBodyYawOffset : 0;
        this._locoPose.bankRollRad = this.locoKinematics.bankRollRad;
        this._locoPose.landingDropY = landingDipMeters;
        this._locoPose.hitFlinchPitch = this.weaponRecoilSpring.z.value;
        this._locoPose.hitFlinchYaw = this.hitFlinchYaw;
        this._locoPose.weaponKickZ = Math.max(0, this.weaponRecoilSpring.x.value);
        this._locoPose.weaponKickPitch = Math.max(0, this.weaponRecoilSpring.y.value);
        this._locoPose.offHandIKWeight = offHandWeight;
        this._locoPose.bowDrawWeight = bowDrawW;
        this._locoPose.holsterBlend = this.holsterBlend;
        this._locoPose.grenadeThrowProgress = activeGrenadeProgress;
        this._locoPose.isReloading = this.reloadTimer > 0 && !wSpec.isMelee;
        this._locoPose.reloadProgress =
          this.reloadTimer > 0 && !wSpec.isMelee && wSpec.reloadTime > 0.01
            ? THREE.MathUtils.clamp(1 - this.reloadTimer / wSpec.reloadTime, 0, 1)
            : 0;
        this._locoPose.isFiring =
          !holsterBlocksWeapon &&
          !wSpec.isMelee &&
          this.reloadTimer <= 0 &&
          this.healTimer <= 0 &&
          this.dodgeRollTimer <= 0 &&
          !this.isThrowingGrenade() &&
          (this.lastFireActionTimer > 0.08 ||
            (rawFiring && wState.mag > 0 && wSpec.id !== 'compound_bow'));

        this.assets.applyTacticalAimPose(
          this.rigged,
          this.cameraCtrl.pitch,
          this.cameraCtrl.recoilPitch,
          isCrouching,
          lightMeleeProgress,
          this._locoPose
        );

        // Zero-allocation Ground-Contact & Ramp Slope Foot IK (grounds both boots on Sektor-9 17.2° ramps & crouch!)
        if (this._boundGroundHeightPhysics !== physics) {
          this._boundGroundHeightPhysics = physics;
          this._boundGroundHeightFn = (x: number, z: number) => physics.getGroundHeight(x, z);
        }
        const footIKWeight =
          this.grounded && !isSliding && !isRolling && !this.proneActive && !isVaulting && this.healTimer <= 0
            ? 1.0
            : 0;
        if (footIKWeight > 0 && this._boundGroundHeightFn) {
          this.assets.applyGroundFootIK(
            this.rigged,
            this._boundGroundHeightFn,
            this.footPhase.leftFootPlantWeight,
            this.footPhase.rightFootPlantWeight,
            footIKWeight
          );
        }
      }
    }

    // 14b. Sync Stance Heights, Cover-Lean ±0.34m Peek & Dodge Roll into CameraController FIRST
    const camStance: CameraStance =
      this.dodgeRollTimer > 0
        ? 'roll'
        : this.proneActive
        ? 'prone'
        : this.slideTimer > 0
        ? 'slide'
        : input.state.crouch
        ? 'crouch'
        : 'stand';
    const camRollPhase =
      this.dodgeRollTimer > 0
        ? THREE.MathUtils.clamp(1 - this.dodgeRollTimer / this._dodgeRollDuration, 0, 1)
        : 0;
    const camCoverPeekOffset = this.coverBlend > 0.15 ? this.coverPeekDir * 0.34 * this.coverBlend : 0;
    this.cameraCtrl.setStanceState(camStance, camCoverPeekOffset, camRollPhase);

    const effAdsSpeedMult = this.getEffectiveAdsSpeedMult();
    this.cameraCtrl.adsSpeedMultiplier = effAdsSpeedMult;
    this.cameraCtrl.update(
      dt,
      this.position,
      this.yaw,
      effectiveAds,
      wSpec.adsFovMult,
      input.state.crouch || this.slideTimer > 0,
      physics,
      moveMag,
      timeSec,
      effAdsSpeedMult
    );
    // Apply near-camera TPS actor fade IMMEDIATELY after camera collision distance updates!
    this.syncVisibilityForCamera(this.cameraCtrl.mode);
    input.touch.setAdsBlend(this.cameraCtrl.adsLerp, effectiveAds);

    // 15. Update detailed First-Person Viewmodel & Trauma Injector in lockstep with CameraController
    if (this.activeWeaponFpsRig) {
      const reloadRatio =
        !wSpec.isMelee && this.reloadTimer > 0
          ? THREE.MathUtils.clamp(this.reloadTimer / wSpec.reloadTime, 0, 1)
          : 0;
      const steadyActive = this.steadyBreathTimer > 0;
      this.activeWeaponFpsRig.steadyBreathActive = steadyActive;
      this.activeWeaponFpsRig.setBowCharge(
        wSpec.id === 'compound_bow' ? this.bowCharge : 0,
        wSpec.id !== 'compound_bow' || wState.mag > 0
      );
      this.activeWeaponFpsRig.triggerHealInjector?.(activeHealProgress);
      this.activeWeaponFpsRig.update(
        dt,
        this.cameraCtrl.recoilPitch,
        reloadRatio,
        effectiveAds,
        moveMag,
        timeSec,
        steadyActive,
        wantsSprint || this.slideTimer > 0,
        this.cameraCtrl.adsLerp,
        this.cameraCtrl.lookYawVel,
        this.cameraCtrl.lookPitchVel,
        this.footPhase.bobVertical,
        this.footPhase.bobLateral,
        landingDipMeters,
        this.holsterBlend,
        activeGrenadeProgress
      );
    }

    // Update weapon-mounted flashlight with ZERO mid-combat GLSL shader recompiles:
    // - Night mode: SpotLight stays visible=true permanently; only intensity toggles (14.0 vs 0.0).
    // - Daytime: SpotLight stays visible=false permanently (NUM_SPOT_LIGHTS=0); toggle lightweight beam cone!
    const activeFlash = this.flashlightOn && this.alive && !this.cameraCtrl.showcaseMode;
    if (this.flashlightNightMode) {
      this.flashlight.intensity = activeFlash ? 14.0 : 0.0;
      this.flashlightBeamMesh.visible = false;
      if (activeFlash) {
        const flashY = this.proneActive ? 0.48 : this.prevCrouch || this.slideTimer > 0 ? 0.96 : 1.32;
        const fx = this.position.x + this.forward.x * 0.62;
        const fz = this.position.z + this.forward.z * 0.62;
        this.flashlight.position.set(fx, this.position.y + flashY, fz);
        this.flashlight.target.position.set(
          fx + this.forward.x * 16,
          this.position.y + Math.max(0.2, flashY - 0.32) + Math.sin(this.cameraCtrl.pitch) * 10,
          fz + this.forward.z * 16
        );
        this.flashlight.target.updateMatrixWorld();
      }
    } else {
      this.flashlight.intensity = 0.0;
      this.flashlightBeamMesh.visible = activeFlash;
      if (activeFlash) {
        this.getFlashlightPose(this._aimOrigin, this._aimDir);
        this.flashlightBeamMesh.position.copy(this._aimOrigin).addScaledVector(this._aimDir, 0.32);
        this._endPoint.copy(this._aimOrigin).addScaledVector(this._aimDir, 8.0);
        this.flashlightBeamMesh.lookAt(this._endPoint);
      }
    }
  }

  /**
   * Computes zero-allocation launch origin & velocity for Frag / Smoke grenades from the survivor's right shoulder/hand.
   */
  private computeGrenadeLaunch(kind: 'frag' | 'smoke', outOrigin: THREE.Vector3, outVel: THREE.Vector3): void {
    const eyeH = this.proneActive ? 0.56 : this.prevCrouch || this.slideTimer > 0 ? 1.06 : 1.54;
    this.cameraCtrl.perspCamera.getWorldDirection(this._grenadeDir);
    const rightX = -Math.cos(this.yaw);
    const rightZ = Math.sin(this.yaw);
    outOrigin.set(
      this.position.x + rightX * 0.2 + this._grenadeDir.x * 0.42,
      this.position.y + eyeH,
      this.position.z + rightZ * 0.2 + this._grenadeDir.z * 0.42
    );
    const throwSpeed = kind === 'frag' ? 17.5 : 15.0;
    const upwardArc = kind === 'frag' ? 4.4 : 3.9;
    outVel.copy(this._grenadeDir).multiplyScalar(throwSpeed);
    outVel.y += upwardArc;
  }

  /**
   * Drives hold-to-cook Frag grenades (3.2s fuse, auto-release <= 0.35s) and hold-to-aim Tactical Smoke
   * grenades (1.4s fuse) with live 3D ballistic arc preview + quick-tap release support. Zero per-frame allocations!
   * Returns normalized throw animation progress `0..1` for both 3P `WeaponGripSolver` and FPP viewmodel!
   */
  private updateGrenadeThrows(dt: number, st: ExtendedInputState, physics: PhysicsWorld): number {
    const canStartThrow =
      this.alive &&
      this.healTimer <= 0 &&
      this.dodgeRollTimer <= 0 &&
      this.vaultAnimTimer <= 0 &&
      this.grenadeThrowTimer <= 0;

    // 1. Start holding Frag or Smoke (pin pull + start cooking Frag / aiming Smoke)
    if (this.grenadeAimKind === null && canStartThrow) {
      if (st.throwFragHeld) {
        if (this.fragCount > 0) {
          this.grenadeAimKind = 'frag';
          this.grenadeCookTimer = 0;
          this.saveAndCancelReload();
          this.cancelBowDrawForInterrupt();
          this.audio.playGrenadePin();
        } else if (this.grenadeEmptyToastCooldown <= 0) {
          this.grenadeEmptyToastCooldown = 1.4;
          this.onStatusToast?.('NO FRAG GRENADES LEFT');
        }
      } else if (st.throwSmokeHeld) {
        if (this.smokeCount > 0) {
          this.grenadeAimKind = 'smoke';
          this.grenadeCookTimer = 0;
          this.saveAndCancelReload();
          this.cancelBowDrawForInterrupt();
          this.audio.playGrenadePin();
        } else if (this.grenadeEmptyToastCooldown <= 0) {
          this.grenadeEmptyToastCooldown = 1.4;
          this.onStatusToast?.('NO SMOKE GRENADES LEFT');
        }
      } else if (st.throwFragJustReleased) {
        // Quick-tap or debug pulse (`__FP_DEBUG__.throwFrag()`)
        if (this.fragCount > 0) {
          this.launchGrenadeNow('frag', 3.2, physics, false);
        } else if (this.grenadeEmptyToastCooldown <= 0) {
          this.grenadeEmptyToastCooldown = 1.4;
          this.onStatusToast?.('NO FRAG GRENADES LEFT');
        }
      } else if (st.throwSmokeJustReleased) {
        // Quick-tap or debug pulse (`__FP_DEBUG__.throwSmoke()`)
        if (this.smokeCount > 0) {
          this.launchGrenadeNow('smoke', 1.4, physics, false);
        } else if (this.grenadeEmptyToastCooldown <= 0) {
          this.grenadeEmptyToastCooldown = 1.4;
          this.onStatusToast?.('NO SMOKE GRENADES LEFT');
        }
      }
    }

    // 2. Active Aim / Cook State + Live 3D Trajectory Arc Preview
    if (this.grenadeAimKind !== null) {
      const kind = this.grenadeAimKind;
      const stillHeld = kind === 'frag' ? st.throwFragHeld : st.throwSmokeHeld;
      const justReleased = kind === 'frag' ? st.throwFragJustReleased : st.throwSmokeJustReleased;

      if (kind === 'frag') {
        this.grenadeCookTimer += dt;
      } else {
        this.grenadeCookTimer = Math.min(1.0, this.grenadeCookTimer + dt);
      }

      const fragFuseRemaining = Math.max(0.35, 3.2 - this.grenadeCookTimer);
      const mustAutoRelease = kind === 'frag' && 3.2 - this.grenadeCookTimer <= 0.35;

      if (!stillHeld || justReleased || mustAutoRelease) {
        const fuseSec = kind === 'frag' ? fragFuseRemaining : 1.4;
        this.grenadeAimKind = null;
        this.grenadeCookTimer = 0;
        this.launchGrenadeNow(kind, fuseSec, physics, true);
      } else {
        this.computeGrenadeLaunch(kind, this._grenadeOrigin, this._grenadeVel);
        this.vfx.updateGrenadeArcPreview(true, this._grenadeOrigin, this._grenadeVel, kind, physics);
        this.grenadeArcVisible = true;
        // Windup pose (0.05..0.38) while aiming/cooking
        return THREE.MathUtils.clamp(0.12 + this.grenadeCookTimer * 0.9, 0.12, 0.38);
      }
    }

    if (this.grenadeArcVisible) {
      this.vfx.updateGrenadeArcPreview(false, this._grenadeOrigin, this._grenadeVel, 'frag', physics);
      this.grenadeArcVisible = false;
    }

    if (this.grenadeThrowTimer > 0) {
      const rawT = THREE.MathUtils.clamp(1 - this.grenadeThrowTimer / this.grenadeThrowDuration, 0, 1);
      // If we already held windup, start throw release right at 0.38 -> 1.0; on quick tap sweep 0.18 -> 1.0!
      return this.grenadeThrowHadWindup ? 0.38 + rawT * 0.62 : 0.18 + rawT * 0.82;
    }
    return 0;
  }

  private launchGrenadeNow(
    kind: 'frag' | 'smoke',
    fuseSec: number,
    physics: PhysicsWorld,
    hadWindup: boolean
  ): void {
    if (kind === 'frag') {
      if (this.fragCount <= 0) return;
      this.fragCount--;
    } else {
      if (this.smokeCount <= 0) return;
      this.smokeCount--;
    }
    this.saveAndCancelReload();
    this.cancelBowDrawForInterrupt();
    this.computeGrenadeLaunch(kind, this._grenadeOrigin, this._grenadeVel);
    this.vfx.spawnThrownGrenade(
      kind,
      this._grenadeOrigin,
      this._grenadeVel,
      fuseSec,
      'PLAYER_IMMUNE',
      physics,
      this.assets,
      this.audio
    );
    this.audio.playFlareToss();
    this.grenadeThrowHadWindup = hadWindup;
    this.grenadeThrowTimer = this.grenadeThrowDuration;
    this.onStatusToast?.(
      kind === 'frag'
        ? `FRAG GRENADE THROWN (${this.fragCount} LEFT)`
        : `TACTICAL SMOKE DEPLOYED (${this.smokeCount} LEFT)`
    );
  }

  /**
   * Leo "Ghost" Compound Bow draw-and-release handler:
   * - Cleanly cancels on slide / vault / dodge-roll / holster / heal / grenade throw (`bowRequireFreshTrigger`),
   *   so holding Fire across an interrupt NEVER silently auto-nocks!
   * - Draws smoothly 0 -> 1 over 0.40s and holds steady until thumb lifts off Fire.
   * - Releases precision arrow ONLY when thumb lifts (`!rawFiring && this.bowDrawing`).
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
    if (!rawFiring) {
      this.bowRequireFreshTrigger = false;
    }

    // Cancel draw cleanly if sliding, vaulting, or rolling
    if (this.slideTimer > 0 || this.vaultAnimTimer > 0 || this.dodgeRollTimer > 0) {
      this.cancelBowDrawForInterrupt();
      return;
    }

    if (this.reloadTimer > 0 || this.fireCooldown > 0) {
      return;
    }

    if (wState.mag <= 0) {
      if (st.fireJustPressed && !this.bowRequireFreshTrigger) {
        if (wState.reserve > 0) {
          this.reloadTimer = wSpec.reloadTime;
          this.audio.playReload(wSpec.reloadTime);
        } else if (this.bowEmptyToastCooldown <= 0) {
          this.bowEmptyToastCooldown = 1.6;
          this.onStatusToast?.('OUT OF ARROWS');
        }
      }
      this.resetBowDrawState();
      return;
    }

    if (this.bowRequireFreshTrigger) {
      if (this.bowCharge > 0) {
        this.bowCharge = Math.max(0, this.bowCharge - dt * 4.0);
      }
      return;
    }

    const drawRate = 1 / 0.4; // Smooth full draw in 0.40s, holds steady until trigger release

    if (rawFiring) {
      if (!this.bowDrawing) {
        this.bowDrawing = true;
        if (!this.bowDrawAudioPlayed) {
          this.audio.playBowDraw();
          this.bowDrawAudioPlayed = true;
        }
        // Start smoothly from existing charge / ADS ready posture (ZERO 65% -> 25% backward snap!)
        this.bowCharge = Math.max(this.bowCharge, effectiveAds ? 0.18 : 0.08);
      } else {
        this.bowCharge = Math.min(1.0, this.bowCharge + dt * drawRate);
      }
      return;
    }

    if (this.bowDrawing) {
      const charge = this.bowCharge;
      this.fireWeapon(wState, wSpec, effectiveAds, physics, input, arena, charge);
      this.resetBowDrawState();
      return;
    }

    if (st.fireJustPressed) {
      this.fireWeapon(wState, wSpec, effectiveAds, physics, input, arena, Math.max(0.22, this.bowCharge));
      this.resetBowDrawState();
      return;
    }

    if (this.bowCharge > 0) {
      this.bowCharge = Math.max(0, this.bowCharge - dt * 3.0);
      if (this.bowCharge <= 0.01) {
        this.bowCharge = 0;
        this.bowDrawAudioPlayed = false;
      }
    }
  }

  private resolveFootstepSurface(arena?: ArenaData): FootstepSurface {
    if (arena?.id === 'new_meridian') {
      const x = this.position.x;
      const z = this.position.z;
      if (isOnBridgeDeck(x, z)) return 'metal';
      if (isInsideFlatDistrict(x, z)) {
        if (x < -120 && Math.abs(z) < 55) return 'tile';
        if (x > 118 && this.position.y > 0.7) return 'metal';
        if (Math.abs(x) < 48 && Math.abs(z) < 18) return 'gravel';
        return 'asphalt';
      }
      for (let i = 0; i < 3; i++) {
        const lz = THEATER_LZS[i];
        const dx = x - lz.x;
        const dz = z - lz.z;
        if (dx * dx + dz * dz < 100) return 'asphalt';
      }
      return 'gravel';
    }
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
   * In TPS, projects full 3D `(X, Y, Z)` camera-to-player-shoulder distance so elevated/depressed targets converge dead-on!
   */
  private computeCenterAimRay(outOrigin: THREE.Vector3, outDir: THREE.Vector3): void {
    this.cameraCtrl.perspCamera.getWorldPosition(outOrigin);
    this.cameraCtrl.perspCamera.getWorldDirection(outDir);
    if (this.cameraCtrl.mode === 'tps') {
      const eyeH = this.proneActive ? 0.56 : this.prevCrouch || this.slideTimer > 0 ? 1.08 : 1.54;
      const toPlayer3D =
        (this.position.x - outOrigin.x) * outDir.x +
        (this.position.y + eyeH - outOrigin.y) * outDir.y +
        (this.position.z - outOrigin.z) * outDir.z;
      const advance = Math.max(0, toPlayer3D - 0.15);
      outOrigin.addScaledVector(outDir, advance);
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
   * - Supports `minT = 0.0` so point-blank (< 0.2m) melee-range shots register reliably with ZERO blind zone!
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

      const dims = getEnemyHitboxByName(a.name);
      const torsoR = (dims ? dims.torsoRadius : Math.min(0.46, a.radius * 0.92)) + mobileHitboxPadding;
      const headR = (dims ? dims.headRadius : Math.min(0.28, a.radius * 0.56)) + mobileHitboxPadding;
      const legR = torsoR * 0.78;

      // 1. Exact Ray vs Head Sphere (handles origin inside sphere cleanly at point-blank!)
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
        const tNear = -hb - sqrtH;
        const tFar = -hb + sqrtH;
        if (tFar >= minT) {
          const t = tNear >= minT ? tNear : minT;
          if (t <= bestDist) {
            headT = t;
          }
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

  private _lastAimWallDist = 100;

  private checkAimOverEnemy(physics: PhysicsWorld): boolean {
    this.computeCenterAimRay(this._aimOrigin, this._aimDir);
    const maxRange = this.currentWeaponSpec.range;
    const wallDist = physics.raycastStatic(this._aimOrigin, this._aimDir, maxRange);
    this._lastAimWallDist = wallDist;
    return this.intersectActorsHonest(
      this._aimOrigin,
      this._aimDir,
      0.0,
      wallDist,
      false,
      this.isAdsActive
    );
  }

  /**
   * Checks a subtle 1.30x magnetic friction halo strictly for Touch/Gamepad sensitivity slowdown
   * (reuses authoritative BVH wallDist from checkAimOverEnemy — zero duplicate raycasts!).
   */
  private checkFrictionHalo(): boolean {
    const maxRange = Math.min(42, this.currentWeaponSpec.range);
    const wallDist = Math.min(maxRange, this._lastAimWallDist);
    const ox = this._aimOrigin.x;
    const oy = this._aimOrigin.y;
    const oz = this._aimOrigin.z;
    const dx = this._aimDir.x;
    const dy = this._aimDir.y;
    const dz = this._aimDir.z;

    for (let i = 0; i < this.factions.actors.length; i++) {
      const a = this.factions.actors[i];
      if (!a.alive || a.faction === 'PLAYER_IMMUNE') continue;
      const dims = getEnemyHitboxByName(a.name);
      const haloR = (dims ? dims.torsoRadius : Math.min(0.46, a.radius * 0.92)) * 1.3;
      const t = this.intersectVerticalCylinder(
        ox,
        oy,
        oz,
        dx,
        dy,
        dz,
        a.position.x,
        a.position.z,
        a.position.y,
        a.position.y + a.height,
        haloR,
        0.0,
        wallDist
      );
      if (t >= 0) return true;
    }
    return false;
  }

  /**
   * Computes exact parallax-compensated target yaw for FPP eye or TPP right-shoulder pivot
   * so the fixed center-screen ray passes dead-on through `(targetX, targetZ)` at all distances 1.0m–58m.
   */
  private computeParallaxDesiredYaw(
    targetX: number,
    targetZ: number,
    isTps: boolean,
    shoulder: number
  ): number {
    if (isTps) {
      const vx = targetX - this._aaHeadOrigin.x;
      const vz = targetZ - this._aaHeadOrigin.z;
      const horizDist = Math.hypot(vx, vz);
      if (horizDist > shoulder + 0.12) {
        return Math.atan2(vx, vz) + Math.asin(THREE.MathUtils.clamp(shoulder / horizDist, -0.95, 0.95));
      }
    }
    return Math.atan2(targetX - this._aaCamPos.x, targetZ - this._aaCamPos.z);
  }

  /**
   * Responsive COD-Mobile / Free Fire Touch & Gamepad ADS Aim-Assist Lock-On (strictly disabled on desktop KBM & 'off'):
   * - Zero hitbox inflation (`mobileHitboxPadding === 0.0`).
   * - Authoritative BVH line-of-sight guard (NEVER locks or pulls through walls!).
   * - Exact FPP eye & TPP right-shoulder parallax compensation so center crosshair lands dead-on upper chest (0.70× height) at 1.0m–58m.
   * - Crisp 0.26s ADS snap-lock (2.2 / 3.2 rad/s, exp(-18*dt)) + sticky sustained ADS tracking lock (0.95 / 1.45 rad/s, exp(-12*dt))
   *   with +3° hysteresis, automatic kill-transfer snap within 9°, strong opposite-drag release, and upward headshot micro-drag freedom!
   * - Balanced gentle hip-fire tracking (0.22 / 0.38 rad/s).
   * Zero per-frame heap allocations.
   */
  private applyBalancedAimAssist(
    dt: number,
    physics: PhysicsWorld,
    input: UnifiedInput,
    effectiveAds: boolean,
    rawFiring: boolean,
    userYawDelta: number,
    userPitchDelta: number
  ): void {
    this.aimAssistDiag.active = true;
    this.aimAssistDiag.pulling = false;
    this.aimAssistDiag.targetName = '';
    this.aimAssistDiag.angleDeg = 99;
    this.aimAssistDiag.pulledYawDeg = 0;
    this.aimAssistDiag.pulledPitchDeg = 0;

    if (dt <= 0) return;

    if (!effectiveAds) {
      this.lockedAssistActor = null;
    }

    const st = input.state;
    const movingStick = Math.hypot(st.moveX, st.moveY) > 0.1;
    const aimingInput =
      Math.abs(st.aimDeltaX) > 0.0005 ||
      Math.abs(st.aimDeltaY) > 0.0005 ||
      Math.hypot(st.aimStickX, st.aimStickY) > 0.1;
    if (!movingStick && !aimingInput && !effectiveAds && !rawFiring) {
      return;
    }

    const curYaw = this.cameraCtrl.targetYaw;
    const curPitch = this.cameraCtrl.targetPitch;
    const cosP = Math.cos(curPitch);
    this._aaCamFwd.set(Math.sin(curYaw) * cosP, Math.sin(curPitch), Math.cos(curYaw) * cosP);

    const isTps = this.cameraCtrl.mode === 'tps';
    const shoulder = isTps ? this.cameraCtrl.tpsShoulderOffset : 0;
    // Exact center-crosshair ray pivot matching CameraController & computeCenterAimRay in BOTH FPP and TPP!
    this.cameraCtrl.getAimPivotOrigin(this._aaCamPos, this.position, curYaw);
    if (isTps) {
      this.cameraCtrl.getTpsHeadOrigin(this._aaHeadOrigin, this.position);
    }

    const strong = this.aimAssistLevel === 'strong';
    const maxConeDeg = effectiveAds ? (strong ? 15.0 : 11.0) : strong ? 9.0 : 6.5;
    const minDist = 1.0;
    const maxDist = Math.min(58, this.currentWeaponSpec.range);
    const minDistSq = minDist * minDist;
    const maxDistSq = maxDist * maxDist;
    const RAD2DEG = 180 / Math.PI;

    let bestActor: CombatActor | null = null;
    let bestAngleDeg = maxConeDeg + 0.001;
    let lockedTargetJustDied = false;
    let brokenActor: CombatActor | null = null;

    // 1. Validate existing sticky ADS lock first (+3° hysteresis, BVH LOS, strong opposite-drag release)
    if (effectiveAds && this.lockedAssistActor !== null) {
      const locked = this.lockedAssistActor;
      if (!locked.alive || locked.faction === 'PLAYER_IMMUNE') {
        lockedTargetJustDied = true;
        this.lockedAssistActor = null;
      } else {
        const tx = locked.position.x;
        const ty = locked.position.y + locked.height * 0.7;
        const tz = locked.position.z;
        this._aaTargetPt.set(tx, ty, tz);
        this._aaToTarget.subVectors(this._aaTargetPt, this._aaCamPos);
        const distSq = this._aaToTarget.lengthSq();
        if (distSq >= minDistSq && distSq <= maxDistSq) {
          const dist = Math.sqrt(distSq);
          const dot = this._aaCamFwd.dot(this._aaToTarget) / dist;
          const angleDeg = Math.acos(THREE.MathUtils.clamp(dot, -1, 1)) * RAD2DEG;
          if (angleDeg <= maxConeDeg + 3.0 && physics.hasLineOfSight(this._aaCamPos, this._aaTargetPt)) {
            const lockedYaw = this.computeParallaxDesiredYaw(tx, tz, isTps, shoulder);
            let lockedNeedYaw = lockedYaw - curYaw;
            while (lockedNeedYaw > Math.PI) lockedNeedYaw -= Math.PI * 2;
            while (lockedNeedYaw < -Math.PI) lockedNeedYaw += Math.PI * 2;
            if (Math.abs(userYawDelta) > 0.018 && userYawDelta * lockedNeedYaw < 0) {
              brokenActor = locked;
              this.lockedAssistActor = null;
            } else {
              bestActor = locked;
              bestAngleDeg = angleDeg;
            }
          } else {
            this.lockedAssistActor = null;
          }
        } else {
          this.lockedAssistActor = null;
        }
      }
    }

    // 2. Acquire closest-angle visible hostile inside acquisition cone
    if (!bestActor) {
      const minCos = Math.cos((maxConeDeg * Math.PI) / 180);
      for (let i = 0; i < this.factions.actors.length; i++) {
        const a = this.factions.actors[i];
        if (!a.alive || a.faction === 'PLAYER_IMMUNE' || a === brokenActor) continue;

        // Upper torso/chest aim point (0.70x height)
        this._aaTargetPt.set(a.position.x, a.position.y + a.height * 0.7, a.position.z);
        this._aaToTarget.subVectors(this._aaTargetPt, this._aaCamPos);
        const distSq = this._aaToTarget.lengthSq();
        if (distSq < minDistSq || distSq > maxDistSq) continue;

        const dist = Math.sqrt(distSq);
        const dot = this._aaCamFwd.dot(this._aaToTarget) / dist;
        if (dot < minCos) continue;

        const angleDeg = Math.acos(THREE.MathUtils.clamp(dot, -1, 1)) * RAD2DEG;
        if (angleDeg > maxConeDeg || angleDeg >= bestAngleDeg) continue;

        // Authoritative BVH line-of-sight guard: NEVER locks through walls or closed doors!
        if (!physics.hasLineOfSight(this._aaCamPos, this._aaTargetPt)) continue;

        bestActor = a;
        bestAngleDeg = angleDeg;
      }

      if (bestActor && effectiveAds) {
        this.lockedAssistActor = bestActor;
        // Trigger a fresh crisp 0.16s re-snap if our locked target just died and another hostile stands within 9° in LOS!
        if (lockedTargetJustDied && bestAngleDeg <= 9.0) {
          this.adsJustEnteredTimer = Math.max(this.adsJustEnteredTimer, 0.16);
        }
      }
    }

    if (!bestActor) return;

    // 3. Exact parallax-compensated desired (yaw, pitch) placing the center reticle DEAD-ON upper chest in FPP & TPP!
    const tx = bestActor.position.x;
    const ty = bestActor.position.y + bestActor.height * 0.7;
    const tz = bestActor.position.z;
    let desiredYaw: number;
    let desiredPitch: number;
    let headTopPitch: number;

    if (isTps) {
      const vx = tx - this._aaHeadOrigin.x;
      const vz = tz - this._aaHeadOrigin.z;
      const horizDist = Math.hypot(vx, vz);
      if (horizDist > shoulder + 0.12) {
        const baseYaw = Math.atan2(vx, vz);
        const shoulderAngle = Math.asin(THREE.MathUtils.clamp(shoulder / horizDist, -0.95, 0.95));
        desiredYaw = baseYaw + shoulderAngle;
        const rayHoriz = Math.sqrt(Math.max(0.04, horizDist * horizDist - shoulder * shoulder));
        desiredPitch = Math.atan2(ty - this._aaHeadOrigin.y, rayHoriz);
        headTopPitch = Math.atan2(bestActor.position.y + bestActor.height * 0.94 - this._aaHeadOrigin.y, rayHoriz);
      } else {
        const dx = tx - this._aaCamPos.x;
        const dz = tz - this._aaCamPos.z;
        const h = Math.max(0.05, Math.hypot(dx, dz));
        desiredYaw = Math.atan2(dx, dz);
        desiredPitch = Math.atan2(ty - this._aaCamPos.y, h);
        headTopPitch = Math.atan2(bestActor.position.y + bestActor.height * 0.94 - this._aaCamPos.y, h);
      }
    } else {
      const dx = tx - this._aaCamPos.x;
      const dz = tz - this._aaCamPos.z;
      const h = Math.max(0.05, Math.hypot(dx, dz));
      desiredYaw = Math.atan2(dx, dz);
      desiredPitch = Math.atan2(ty - this._aaCamPos.y, h);
      headTopPitch = Math.atan2(bestActor.position.y + bestActor.height * 0.94 - this._aaCamPos.y, h);
    }

    let needYaw = desiredYaw - curYaw;
    while (needYaw > Math.PI) needYaw -= Math.PI * 2;
    while (needYaw < -Math.PI) needYaw += Math.PI * 2;
    const needPitch = desiredPitch - curPitch;

    // 4. Crisp ADS Snap-Lock -> Sticky Sustained ADS Tracking -> Balanced Hip-Fire Tracking
    const clampedDt = Math.min(dt, 0.05);
    const adsSnapBoost = effectiveAds && this.adsJustEnteredTimer > 0;
    let maxRate: number;
    let followK: number;
    if (adsSnapBoost) {
      maxRate = strong ? 3.2 : 2.2;
      followK = 18.0;
    } else if (effectiveAds) {
      maxRate = strong ? 1.45 : 0.95;
      followK = 12.0;
    } else {
      maxRate = strong ? 0.38 : 0.22;
      followK = 7.5;
    }

    const maxStep = maxRate * clampedDt;
    const followAlpha = 1 - Math.exp(-followK * clampedDt);

    let pullYaw = THREE.MathUtils.clamp(needYaw * followAlpha, -maxStep, maxStep);
    let pullPitch = THREE.MathUtils.clamp(needPitch * followAlpha, -maxStep * 0.85, maxStep * 0.85);

    // Opposite-direction manual drag immediately wins;
    // upward micro-drag (userPitchDelta > 0.0004) cleanly allows lifting onto the enemy's head for headshots!
    if (userYawDelta * needYaw < 0 && Math.abs(userYawDelta) > 0.0004) {
      pullYaw *= 0.15;
    }
    if (userPitchDelta > 0.0004 && needPitch < 0) {
      pullPitch *= 0.05;
    } else if (userPitchDelta * needPitch < 0 && Math.abs(userPitchDelta) > 0.0004) {
      pullPitch *= 0.15;
    } else if (
      !adsSnapBoost &&
      effectiveAds &&
      curPitch > desiredPitch &&
      curPitch <= headTopPitch &&
      Math.abs(needYaw) < 0.04
    ) {
      // Crosshair already lifted into headshot band while horizontally locked -> soften downward return to chest
      pullPitch *= 0.25;
    }

    this.cameraCtrl.addLookInput(pullYaw, pullPitch, this.cameraCtrl.minPitch, this.cameraCtrl.maxPitch);

    this.aimAssistDiag.pulling = Math.abs(pullYaw) > 1e-6 || Math.abs(pullPitch) > 1e-6;
    this.aimAssistDiag.targetName = bestActor.name;
    this.aimAssistDiag.angleDeg = Math.round(bestAngleDeg * 100) * 0.01;
    this.aimAssistDiag.pulledYawDeg = Math.round(pullYaw * RAD2DEG * 10000) * 0.0001;
    this.aimAssistDiag.pulledPitchDeg = Math.round(pullPitch * RAD2DEG * 10000) * 0.0001;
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
    wState.reloadStage = 0;
    this.reloadStage = 0;
    const shotInterval = 60 / Math.max(1, wSpec.fireRateRpm * this.getOverclockRpmMult());
    if (wSpec.automatic) {
      this.fireCooldown = Math.max(-shotInterval * 0.5, this.fireCooldown) + shotInterval;
    } else {
      this.fireCooldown = shotInterval;
    }
    this.lastFireActionTimer = 0.22;

    // Emit realistic weapon acoustic signature (Bow 6m, Suppressed Pistol 10m, Vector 24m, Rifle 55m, Shotgun 62m)
    this.factions.emitSound(
      this.position,
      wSpec.noiseRadius * this.profile.noiseMult,
      wSpec.suppressed ? 0.4 : 1.0,
      'PLAYER_IMMUNE'
    );
    this.audio.playWeaponFire(wSpec.id, 1.0);

    // Tactile vertical recoil climb + smooth 65% recovery after 0.12s firing pause (reduced by armor_stock, tac_grip & prone!)
    const recoilMult =
      (this.profile.recoilMult ?? 1.0) *
      (this.gearBuffs.armor_stock ? 0.82 : 1.0) *
      (this.gearBuffs.tac_grip ? 0.72 : 1.0) *
      (this.proneActive ? 0.62 : 1.0);
    const kickAmt = wSpec.recoilKick * recoilMult;
    this.cameraCtrl.addRecoil(kickAmt * 0.65);
    // Impulse 3rd-person weapon recoil spring (x = rearward kick meters, y = muzzle climb rad) & baked upper recoil
    const worldKickZ = wSpec.category === 'shotgun' ? 0.055 : wSpec.category === 'sniper' ? 0.062 : 0.032;
    const worldKickPitch = wSpec.category === 'shotgun' ? 0.19 : wSpec.category === 'sniper' ? 0.22 : 0.11;
    this.weaponRecoilSpring.impulse(worldKickZ * 14, worldKickPitch * 14, 0);
    if (wSpec.id !== 'compound_bow') {
      this.rigged?.layeredAnim?.triggerUpperOneShot('fire_recoil', 1.3);
    }
    {
      const pitchKick = kickAmt * (isAds ? wSpec.adsRecoilMult : 0.72);
      const prevPitch = this.cameraCtrl.targetPitch;
      this.cameraCtrl.addLookInput(0, pitchKick, this.cameraCtrl.minPitch, this.cameraCtrl.maxPitch);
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
        if (wSpec.muzzleFlash) {
          this.vfx.spawnMuzzleSmokePuff(this._muzzlePos);
        }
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
        const worldEject = this.activeWeaponWorldModel?.getObjectByName('ejectionPort');
        if (worldEject) {
          worldEject.getWorldPosition(this._ejectPos);
        } else {
          this._ejectPos.copy(this._muzzlePos);
        }
        this._camRight.set(-Math.cos(this.yaw), 0, Math.sin(this.yaw));
        this.vfx.spawnShellCasing(this._ejectPos, this._camRight, this._camUp);
      }
    }

    const bowChargeTighten = wSpec.id === 'compound_bow' ? 1 - bowCharge * 0.55 : 1.0;
    const bowChargeDamageMult = wSpec.id === 'compound_bow' ? 1.0 + bowCharge * 0.4 : 1.0;
    const shotDamageMult =
      bowChargeDamageMult *
      this.getOverclockDamageMult() *
      (this.doubleDamageTimer > 0 ? 2.0 : 1.0);
    const adsSpreadMult = isAds && this.gearBuffs.tac_scope ? 0.75 : 1.0;
    const baseSpread =
      (isAds ? wSpec.adsSpreadRad : wSpec.spreadRad) *
      adsSpreadMult *
      (this.steadyBreathTimer > 0 ? 0.25 : 1.0) *
      (this.proneActive ? 0.72 : 1.0) *
      bowChargeTighten;
    const effectiveMaxReserve = this.getEffectiveMaxReserve(wSpec);

    let anyBodyHit = false;
    let anyHeadshot = false;
    let anyKill = false;
    let anyHeadKill = false;
    let anyShieldBlock = false;
    let anyPropHit = false;

    for (let p = 0; p < wSpec.pellets; p++) {
      // Zero-allocation scratch pellet ray direction!
      this._pelletDir.copy(this._aimDir);
      this._pelletDir.x += (Math.random() - 0.5) * baseSpread * 2;
      this._pelletDir.y += (Math.random() - 0.5) * baseSpread * 2.0;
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

      // 2. Honest visual-matched 3-zone anatomical hit test (minT=0.0 eliminates point-blank blind zone; ZERO phantom padding!)
      const actorHit = this.intersectActorsHonest(
        this._aimOrigin,
        this._pelletDir,
        0.0,
        wallDist,
        false,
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
        // Fixed stuck FPS muzzle light: always trigger with guaranteed decay duration (restrained realistic intensity)!
        this.vfx.triggerMuzzleLight(this._muzzlePos, 0xffb352, 4.6, 0.045);
      }

      const falloffMult = computeFalloffMultiplier(wSpec, bestDist);

      if (hitActor) {
        const wasAlive = hitActor.alive;
        let dmg = wSpec.damage * falloffMult * shotDamageMult;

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
          dmg *=
            (wSpec.headshotMult + this.profile.headshotBonus + (this.steadyBreathTimer > 0 ? 0.35 : 0)) *
            (this.gearBuffs.tac_scope ? 1.15 : 1.0);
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
          this.emitCombatKill(hitActor, isHeadshot);
          // Automatic +1 arrow recovery on Compound Bow kills within 30m so archers stay lethal!
          if (wSpec.id === 'compound_bow' && bestDist <= 30.0 && wState.reserve < effectiveMaxReserve) {
            wState.reserve = Math.min(effectiveMaxReserve, wState.reserve + 1);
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
            const propDmg = wSpec.damage * falloffMult * shotDamageMult;
            handledWorldTarget = this.tryHitDestructibleProp(arena, staticHit, wallDist, propDmg);
          }
          if (handledWorldTarget) {
            anyPropHit = true;
          }
        }

        if (!handledWorldTarget && wallDist < wSpec.range) {
          this.vfx.spawnBurst(this._endPoint, 0xffc864, 5, 5.2, 0.65);
          if (p < 2) {
            this.vfx.spawnImpactDecal(
              this._endPoint,
              this._pelletDir,
              staticHit ? this._staticHit.normal : undefined
            );
          }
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
      this.onHitStop?.(0.035);
    } else if (anyKill) {
      this.lastHitKind = 'kill';
      this.lastHitTime = now;
      this.hitMarkerTimer = 0.24;
      this.hitMarkerHeadshot = false;
      this.audio.playKillConfirm(false);
      if (wSpec.category === 'shotgun' || wSpec.category === 'sniper') {
        this.onHitStop?.(0.032);
      }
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

    // Audible nock of next arrow from reserve after bow shot (never silent!)
    if (wSpec.id === 'compound_bow' && wState.mag === 0) {
      this.activeWeaponFpsRig?.setBowCharge(0, false);
      if (wState.reserve > 0) {
        this.reloadTimer = wSpec.reloadTime;
        this.audio.playReload(wSpec.reloadTime);
      }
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
        if (wasAlive && !a.alive) {
          killedAny = true;
          this.emitCombatKill(a, false);
        }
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

  private performMelee(
    input: UnifiedInput,
    _physics: PhysicsWorld,
    _arena?: ArenaData,
    heavy = false,
    speedMult = 1.0
  ): void {
    const wSpec = this.currentWeaponSpec;
    const effSpeed = Math.max(0.6, speedMult);
    const isMeleeWeapon = Boolean(wSpec.isMelee);

    this.cancelBowDrawForInterrupt();

    const baseDuration = heavy ? 0.56 : 0.28;
    const baseCooldown = heavy
      ? isMeleeWeapon
        ? 0.78
        : 0.88
      : isMeleeWeapon
      ? 0.48
      : 0.68;
    this.heavyMeleeActive = heavy;
    this.meleeAnimDuration = baseDuration / effSpeed;
    this.meleeAnimTimer = this.meleeAnimDuration;
    this.meleeCooldown = baseCooldown / effSpeed;

    this.activeWeaponFpsRig?.triggerMeleeSlash(heavy);
    this.cameraCtrl.triggerMeleeCameraMotion(heavy);
    if (isMeleeWeapon) {
      this.audio.playCrowbarSwing(heavy);
    }

    // Queue hit resolution for exact swing impact apex (44% light sweep / 58% heavy smash — never instant frame-0 damage!)
    this.pendingMeleeImpact = true;
    this.pendingMeleeHeavy = heavy;
    this.pendingMeleeApexNorm = heavy ? 0.58 : 0.44;
    this.pendingMeleeDamage =
      (heavy
        ? isMeleeWeapon
          ? (wSpec.heavySmashDamage ?? 195)
          : 135
        : isMeleeWeapon
        ? (wSpec.lightMeleeDamage ?? 85)
        : 65) * (this.doubleDamageTimer > 0 ? 2.0 : 1.0);
    this.pendingMeleeReach = heavy
      ? isMeleeWeapon
        ? (wSpec.meleeReach ?? 2.35) + 0.35
        : 2.85
      : isMeleeWeapon
      ? (wSpec.meleeReach ?? 2.35)
      : 2.65;
    this.pendingMeleeConeDot = heavy ? 0.15 : 0.25;
    this.pendingMeleeStagger = heavy ? 2.0 : isMeleeWeapon ? 1.55 : 1.4;
    this.pendingMeleeInput = input;
  }

  /**
   * Resolves melee impact at the animation swing peak using exact 3D BVH `raycastStaticDetailed`
   * line-of-sight verification so swings NEVER pass through walls, concrete barriers, or closed doors!
   */
  private resolveMeleeImpactApex(
    input: UnifiedInput,
    physics: PhysicsWorld,
    arena?: ArenaData
  ): void {
    const heavy = this.pendingMeleeHeavy;
    const meleeDamage = this.pendingMeleeDamage;
    const meleeReach = this.pendingMeleeReach;
    const coneDot = this.pendingMeleeConeDot;
    const staggerPower = this.pendingMeleeStagger;

    input.triggerRumble(heavy ? 145 : 85, heavy ? 0.48 : 0.3, heavy ? 0.78 : 0.5);

    this._meleeOrigin.set(this.position.x, this.position.y + (this.proneActive ? 0.55 : 1.28), this.position.z);

    let hitAny = false;
    let killedAny = false;
    for (let i = 0; i < this.factions.actors.length; i++) {
      const a = this.factions.actors[i];
      if (!a.alive || a.faction === 'PLAYER_IMMUNE') continue;
      const dx = a.position.x - this.position.x;
      const dz = a.position.z - this.position.z;
      const dy = Math.abs(a.position.y - this.position.y);
      if (dy > 2.15) continue;
      const dist = Math.hypot(dx, dz);
      if (dist <= meleeReach) {
        const dot = (dx * this.forward.x + dz * this.forward.z) / Math.max(0.01, dist);
        if (dot > coneDot) {
          // Exact 3D BVH Line-of-Sight check: NEVER slice through concrete walls, pillars, or closed doors!
          this._meleeTarget.set(a.position.x, a.position.y + a.height * 0.55, a.position.z);
          this._aimDir.subVectors(this._meleeTarget, this._meleeOrigin);
          const segLen = this._aimDir.length();
          if (segLen > 0.05) {
            this._aimDir.divideScalar(segLen);
            if (
              physics.raycastStaticDetailed(this._meleeOrigin, this._aimDir, segLen, this._staticHit) &&
              this._staticHit.distance < segLen - 0.12
            ) {
              continue;
            }
          }

          const wasAlive = a.alive;
          a.takeDamage(
            meleeDamage,
            'PLAYER_IMMUNE',
            this.profile.callsign,
            this._meleeTarget,
            false,
            staggerPower,
            this.actor
          );
          if (heavy) {
            this.vfx.spawnBurst(this._meleeTarget, 0xffb366, 8, 4.5, 0.85);
          }
          this.audio.playMeleeImpact(a.faction === 'PURGE_CORPS' ? 'metal' : 'flesh', this._meleeTarget);
          hitAny = true;
          if (wasAlive && !a.alive) {
            killedAny = true;
            this.emitCombatKill(a, false);
          }
        }
      }
    }

    // Allow combat knife & Barbed-Wire Crowbar to smash nearby wooden supply crates cleanly (also BVH LOS verified!)
    if (arena && arena.destructibles.length > 0) {
      for (let i = 0; i < arena.destructibles.length; i++) {
        const prop = arena.destructibles[i];
        if (!prop.alive || prop.kind !== 'crate') continue;
        const dx = prop.position.x - this.position.x;
        const dz = prop.position.z - this.position.z;
        const dist = Math.hypot(dx, dz);
        if (dist <= meleeReach) {
          const dot = (dx * this.forward.x + dz * this.forward.z) / Math.max(0.01, dist);
          if (dot > coneDot) {
            this._meleeTarget.set(prop.position.x, prop.position.y + 0.55, prop.position.z);
            this._aimDir.subVectors(this._meleeTarget, this._meleeOrigin);
            const segLen = this._aimDir.length();
            if (segLen > 0.05) {
              this._aimDir.divideScalar(segLen);
              if (
                physics.raycastStaticDetailed(this._meleeOrigin, this._aimDir, segLen, this._staticHit) &&
                this._staticHit.distance < segLen - 0.45
              ) {
                continue;
              }
            }
            this.applyDamageToDestructible(arena, prop.id, meleeDamage, prop.position, 0);
            this.audio.playMeleeImpact('wood', prop.position);
            hitAny = true;
          }
        }
      }
    }

    if (heavy) {
      this._muzzlePos.set(
        this.position.x + this.forward.x * 1.15,
        this.position.y + 0.15,
        this.position.z + this.forward.z * 1.15
      );
      this.vfx.spawnShockwaveRing(this._muzzlePos, 2.2, 0xd4a373, 0.28);
    }

    // Play hitmarker/kill audio ONLY when a target is actually hit (never on empty-air whiff!)
    if (killedAny) {
      this.lastHitKind = 'kill';
      this.lastHitTime = performance.now();
      this.hitMarkerTimer = 0.24;
      this.hitMarkerHeadshot = false;
      this.audio.playKillConfirm(false);
      if (heavy) {
        this.onHitStop?.(0.038);
      }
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
        if (wasAlive && !a.alive) {
          killedAny = true;
          this.emitCombatKill(a, false);
        }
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
      case 'catalyst_triage':
        this.catalystTriageTimer = 10.0;
        this.hp = Math.min(this.maxHp, this.hp + 45);
        this.actor.hp = this.hp;
        // Purge bio-acid / toxin & stagger slow
        this.staggerSlowTimer = 0;
        this.staggerSlowMult = 1.0;
        this.antigenMeter = Math.max(12, this.antigenMeter - 30);
        this.acidTickTimer = Math.max(this.acidTickTimer, 0.65);
        this.damageFlash = 0;
        this.vfx.spawnShockwaveRing(this.position, 5.0, 0x34d399, 0.5);
        this.vfx.spawnBurst(
          this._muzzlePos.set(this.position.x, this.position.y + 1.2, this.position.z),
          0x34d399,
          14,
          4.4,
          1.1
        );
        this.audio.playPickup();
        this.onStatusToast?.('CATALYST TRIAGE — +45 HP, TOXINS PURGED, +35% MELEE/RELOAD (10s)');
        break;
    }
  }

  public dispose(): void {
    this.hasSavedPreAimPose = false;
    this.lockedAssistActor = null;
    this.pendingMeleeImpact = false;
    this.pendingMeleeInput = null;
    if (this.injectorWorldModel && this.injectorWorldModel.parent) {
      this.injectorWorldModel.parent.remove(this.injectorWorldModel);
      this.assets.disposeObjectHierarchy(this.injectorWorldModel);
      this.injectorWorldModel = null;
    }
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
    if (this.activeWeaponFpsRig) {
      if (this.activeWeaponFpsRig.root.parent) {
        this.activeWeaponFpsRig.root.parent.remove(this.activeWeaponFpsRig.root);
      }
      if (this.activeWeaponFpsRig.dispose) {
        this.activeWeaponFpsRig.dispose();
      } else {
        this.assets.disposeObjectHierarchy(this.activeWeaponFpsRig.root);
      }
      this.activeWeaponFpsRig = null;
    }
    disposeViewmodelProceduralTextures();
    this.scene.remove(this.flashlight);
    this.scene.remove(this.flashlight.target);
    this.scene.remove(this.flashlightBeamMesh);
    this.flashlightBeamMesh.geometry.dispose();
    (this.flashlightBeamMesh.material as THREE.Material).dispose();
    this.factions.unregisterActor(this.actor);
  }
}
