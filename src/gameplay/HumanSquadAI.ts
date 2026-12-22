import * as THREE from 'three';
import { HUMAN_SPECS, type FactionId, type HumanClassId, type HumanSpec } from '../config/enemies';
import { detectMobileDevice, HARD_PERF_LIMITS } from '../config/thermalPresets';
import type { AssetLoader, RiggedActorInstance, TacticalLocomotionPose } from '../engine/AssetLoader';
import type { AudioManager } from '../engine/AudioManager';
import type { NavMeshManager } from '../engine/NavMeshManager';
import type { VFXPool } from '../engine/ObjectPool';
import type { PhysicsWorld } from '../engine/PhysicsWorld';
import { DEFAULT_ARENA_BOUNDS } from '../world/ArenaTypes';
import type { CombatActor, FactionMatrix } from './FactionMatrix';

export interface TacticalCoverNode {
  position: THREE.Vector3;
  normal: THREE.Vector3;
  isWaistHigh: boolean;
}

export type HumanTacticalRole = 'NONE' | 'SUPPRESSOR' | 'FLANKER' | 'PHALANX_ESCORT';

export interface HumanAgent {
  id: string;
  spec: HumanSpec;
  rigged: RiggedActorInstance;
  actor: CombatActor;
  position: THREE.Vector3;
  forward: THREE.Vector3;
  yaw: number;
  hp: number;
  maxHp: number;
  alive: boolean;
  deathReported: boolean;
  isPerchedSniper: boolean;
  targetActor: CombatActor | null;
  hasTargetLos: boolean;
  smokeBlockedLos: boolean;
  losLostTimer: number;
  lastKnownTargetPos: THREE.Vector3;
  waypoint: THREE.Vector3;
  homePos: THREE.Vector3;
  coverPos: THREE.Vector3;
  hasCoverPos: boolean;
  atCoverNode: boolean;
  coverNormalX: number;
  coverNormalZ: number;
  isCrouching: boolean;
  coverPeekState: 'PEEK' | 'DUCK';
  coverPeekTimer: number;
  coverPeekSide: number;
  coverSearchTimer: number;
  tacticalRole: HumanTacticalRole;
  flankSide: number;
  flankTargetPos: THREE.Vector3;
  hasFlankTarget: boolean;
  flankSearchTimer: number;
  escortShieldId: string | null;
  grenadeWindupTimer: number;
  grenadeWindupDuration: number;
  grenadeFollowThroughTimer: number;
  hasPendingGrenadeThrow: boolean;
  grenadeTargetPos: THREE.Vector3;
  verticalVel: number;
  isFalling: boolean;
  isBackpedaling: boolean;
  baseWalkTimeScale: number;
  baseRunTimeScale: number;
  repathTimer: number;
  sensorTimer: number;
  fireCooldown: number;
  burstRemaining: number;
  mag: number;
  reloadTimer: number;
  staggerTimer: number;
  disorientTimer: number;
  shieldStaggerTimer: number;
  acidTickTimer: number;
  sniperLockTimer: number;
  breacherTelegraphTimer: number;
  breacherTelegraphed: boolean;
  wardenOverheatTimer: number;
  wardenVentSparkTimer: number;
  wardenSmoke70Done: boolean;
  wardenSmoke35Done: boolean;
  scannerAccum: number;
  deathTimer: number;
  currentAnim: string;
  laserLine?: THREE.Mesh;
  shieldObj?: THREE.Object3D;
  shieldBaseRotY: number;
  ventMesh?: THREE.Mesh;
  muzzleObj?: THREE.Object3D;
  hitFlashTimer: number;
  strafeSign: number;
  strafeTimer: number;
  barkCooldown: number;
  patrolPos: THREE.Vector3;
  patrolPauseTimer: number;
  sweepHoldTimer: number;
  lastCheckX: number;
  lastCheckZ: number;
  stuckCheckTimer: number;
  stuckAccum: number;
  unstickTimer: number;
  unstickDirX: number;
  unstickDirZ: number;
  needsInitialPatrol: boolean;
  hasCustomSweepTarget: boolean;
  lastAlertUpdateSec: number;
  animSkipAccum: number;
  animLodFlip: boolean;
  animLodPhase: number;
  hitFlinchPitch: number;
  hitFlinchYaw: number;
  recoilKick: number;
  scanPhase: number;
  strafeHipYaw: number;
}

const HUMAN_SPATIAL_CELL = 2.0;
const HUMAN_SPATIAL_BUCKETS = 32;
const HUMAN_MAX_GRID_AGENTS = 32;
const ENEMY_GRENADE_GRAVITY = 14.5;
const FALL_GRAVITY = 18.0;

/**
 * Manages The Purge Corps (Aegis Containment Division — max 8 active troopers simultaneously).
 * All 5 classes: CBRN Patrol Trooper, CQB Breacher, Ballistic Shield Enforcer, Perimeter Watchman, Commander Vance ('The Warden').
 * Shares an irreversible Squad Blackboard (PATROL -> SWEEP_ALERT), runs Fire-and-Maneuver bounding overwatch
 * (SUPPRESSOR + FLANKER + PHALANX_ESCORT), peeks/ducks & reloads behind waist-high cover, flushes camping
 * players with arcing Frag grenades, respects tactical smoke LOS blocking, and engages both Infected & Player!
 */
export class HumanSquadManager {
  public agents: HumanAgent[] = [];
  private scene: THREE.Scene;
  private assets: AssetLoader;
  private audio: AudioManager;
  private vfx: VFXPool;
  private factions: FactionMatrix;
  private nav: NavMeshManager;
  private readonly isMobileDevice = detectMobileDevice();
  private crowdCastShadow = !this.isMobileDevice;
  private animLodFrame = 0;
  private _physics: PhysicsWorld | null = null;
  private _lastTimeSec = 0;
  private idCounter = 0;
  private spawnGeneration = 0;
  private coverNodes: TacticalCoverNode[] = [];

  // Squad tactical coordinator blackboard & flush-out grenade tracker (zero heap allocations)
  private _squadCoordTimer = 0;
  private readonly _engagedBuf: HumanAgent[] = [];
  private readonly _playerCampAnchor = new THREE.Vector3();
  private _playerCampInit = false;
  private _playerCampTimer = 0;
  private _squadGrenadeCooldown = 4.0;
  public readonly squadTactics = {
    suppressorId: null as string | null,
    flankerCount: 0,
    phalanxCount: 0,
    playerCampTimer: 0,
    grenadeCooldown: 4.0
  };

  // O(N) zero-allocation spatial hash buffers for crowd separation
  private readonly _gridHead = new Int16Array(HUMAN_SPATIAL_BUCKETS);
  private readonly _gridNext = new Int16Array(HUMAN_MAX_GRID_AGENTS);

  // Zero-allocation scratch vectors & pose object
  private readonly _eyeFrom = new THREE.Vector3();
  private readonly _eyeTo = new THREE.Vector3();
  private readonly _shotDir = new THREE.Vector3();
  private readonly _pelletDir = new THREE.Vector3();
  private readonly _muzzle = new THREE.Vector3();
  private readonly _hitPt = new THREE.Vector3();
  private readonly _shotEnd = new THREE.Vector3();
  private readonly _laserEnd = new THREE.Vector3();
  private readonly _evadeDir = new THREE.Vector3();
  private readonly _spawnTmp = new THREE.Vector3();
  private readonly _grenadeOrigin = new THREE.Vector3();
  private readonly _grenadeVel = new THREE.Vector3();
  private readonly _phalanxSlot = new THREE.Vector3();
  private readonly _aiLocoPose: TacticalLocomotionPose = {};
  private _boundGroundHeightPhysics: PhysicsWorld | null = null;
  private _boundGroundHeightFn: ((x: number, z: number) => number) | null = null;

  public onHumanKilled: ((spec: HumanSpec, killerFaction: FactionId) => void) | null = null;
  public onWardenReinforcements: ((pos: THREE.Vector3, stageLabel: string) => void) | null = null;
  public onEnemyThrowGrenade?: (origin: THREE.Vector3, velocity: THREE.Vector3, fuseSec: number) => void;

  constructor(
    scene: THREE.Scene,
    assets: AssetLoader,
    audio: AudioManager,
    vfx: VFXPool,
    factions: FactionMatrix,
    nav: NavMeshManager
  ) {
    this.scene = scene;
    this.assets = assets;
    this.audio = audio;
    this.vfx = vfx;
    this.factions = factions;
    this.nav = nav;
  }

  private maxActiveCap: number = HARD_PERF_LIMITS.MAX_ACTIVE_HUMANS;

  public get activeCount(): number {
    let n = 0;
    for (let i = 0; i < this.agents.length; i++) if (this.agents[i].alive) n++;
    return n;
  }

  /**
   * Updates the active Purge Corps cap cleanly at runtime across Low/Medium/High/Ultra tiers (1..14).
   */
  public setMaxActiveCap(cap: number): void {
    this.maxActiveCap = Math.max(1, Math.min(HARD_PERF_LIMITS.MAX_ACTIVE_HUMANS, Math.floor(cap)));
  }

  public getMaxActiveCap(): number {
    return this.maxActiveCap;
  }

  /**
   * Marks emissive/glass/hidden meshes once at spawn (before occlusion culling toggles visibility) so tier toggles leave them unshadowed.
   */
  private markHumanNonShadowMeshes(rigged: RiggedActorInstance): void {
    rigged.root.traverse((obj) => {
      if (!(obj as THREE.Mesh).isMesh) return;
      const n = obj.name;
      if (
        !obj.visible ||
        n === 'purge_visor_accent' ||
        n === 'watchman_laser_beam' ||
        n === 'ballistic_shield_viewport_glass'
      ) {
        obj.userData.neverCastShadow = true;
      }
    });
  }

  private isInsideWeaponGroup(obj: THREE.Object3D, stopRoot: THREE.Object3D): boolean {
    let cur: THREE.Object3D | null = obj;
    while (cur && cur !== stopRoot) {
      if (cur.name.startsWith('weapon_')) return true;
      cur = cur.parent;
    }
    return false;
  }

  private applyHumanShadowCasting(
    rigged: RiggedActorInstance,
    bodyCastShadow: boolean,
    weaponCastShadow: boolean
  ): void {
    rigged.root.traverse((obj) => {
      if (!(obj as THREE.Mesh).isMesh) return;
      if (obj.userData.neverCastShadow) {
        obj.castShadow = false;
        return;
      }
      // Keep tiny visor frames & multi-submesh weapons unshadowed whenever crowd shadows are disabled
      if (obj.name === 'purge_visor_frame' || this.isInsideWeaponGroup(obj, rigged.root)) {
        obj.castShadow = weaponCastShadow;
        return;
      }
      obj.castShadow = bodyCastShadow;
    });
  }

  /**
   * Live-toggles shadow casting on non-boss Purge troopers across quality tiers (bosses ALWAYS cast body shadows).
   * Always traverses active agents so attached gear/visors/weapons stay synchronized even when the flag is unchanged.
   */
  public setCrowdShadowCasting(enabled: boolean): void {
    const next = !this.isMobileDevice && Boolean(enabled);
    this.crowdCastShadow = next;
    for (let i = 0; i < this.agents.length; i++) {
      const h = this.agents[i];
      if (!h.rigged) continue;
      this.applyHumanShadowCasting(h.rigged, h.spec.isBoss ? true : next, next);
    }
  }

  /**
   * Registers arena waist-high cover nodes so Patrol Troopers and ground Snipers seek cover during firefights.
   */
  public setCoverNodes(nodes: TacticalCoverNode[]): void {
    this.coverNodes = nodes;
  }

  public async spawn(
    classId: HumanClassId,
    pos: THREE.Vector3,
    isPerchedSniper = false
  ): Promise<HumanAgent | null> {
    if (this.activeCount >= this.maxActiveCap) {
      return null;
    }

    const gen = this.spawnGeneration;
    const spec = HUMAN_SPECS[classId];
    const gltf = await this.assets.loadGLTF(spec.modelUrl);
    if (gen !== this.spawnGeneration) return null;

    if (this.activeCount >= this.maxActiveCap) {
      return null;
    }

    const rigged = this.assets.instantiateRiggedActor(gltf, {
      tint: spec.armorTint,
      scale: spec.scale,
      castShadow: this.crowdCastShadow || Boolean(spec.isBoss),
      archetype: 'human',
      preserveOriginalTextures: spec.id === 'warden' || !this.isMobileDevice,
      stripTinySubmeshes: this.isMobileDevice && !spec.isBoss,
      modelUrl: spec.modelUrl
    });
    const deco = this.assets.decorateHumanEnemy(rigged, spec);
    this.markHumanNonShadowMeshes(rigged);
    this.applyHumanShadowCasting(rigged, this.crowdCastShadow || Boolean(spec.isBoss), this.crowdCastShadow);
    rigged.root.position.copy(pos);
    rigged.root.rotation.y = Math.PI;
    // Immediately advance mixer & pose by 1 frame so freshly spawned troopers NEVER stand in T-pose on frame 0 or in cutscenes!
    rigged.mixer.update(0.016);
    this.assets.applyTacticalAimPose(rigged, isPerchedSniper ? -0.22 : 0, 0, false);
    this.scene.add(rigged.root);

    // Detach sniper scope-glint mesh directly into world scene (always starts hidden — pulses ONLY 0.25s pre-shot!)
    const laserLine = deco.laserLine;
    if (laserLine) {
      if (laserLine.parent) laserLine.parent.remove(laserLine);
      laserLine.frustumCulled = false;
      laserLine.visible = false;
      this.scene.add(laserLine);
    }

    // Use AssetLoader's direct shield, Vance vent & weapon muzzle handles
    const shieldObj: THREE.Object3D | undefined = deco.shieldMesh;
    const shieldBaseRotY = shieldObj ? shieldObj.rotation.y : 0;
    const ventMesh: THREE.Mesh | undefined = deco.ventMesh ?? rigged.ventMesh;
    const muzzleObj: THREE.Object3D | undefined = deco.muzzleObj;

    const id = `purge_${++this.idCounter}`;
    const position = pos.clone();
    const forward = new THREE.Vector3(0, 0, -1);
    const baseWalkTimeScale = Math.max(0.5, Math.abs(rigged.actions.walk?.timeScale ?? 1.0));
    const baseRunTimeScale = Math.max(0.5, Math.abs(rigged.actions.run?.timeScale ?? 1.0));

    const agent: HumanAgent = {
      id,
      spec,
      rigged,
      actor: null as unknown as CombatActor,
      position,
      forward,
      yaw: Math.PI, // Initially facing North across the Switchyard toward the Red Zone
      hp: spec.maxHp,
      maxHp: spec.maxHp,
      alive: true,
      deathReported: false,
      isPerchedSniper,
      targetActor: null,
      hasTargetLos: false,
      smokeBlockedLos: false,
      losLostTimer: 0,
      lastKnownTargetPos: pos.clone(),
      waypoint: pos.clone(),
      homePos: pos.clone(),
      coverPos: pos.clone(),
      hasCoverPos: false,
      atCoverNode: false,
      coverNormalX: 0,
      coverNormalZ: 1,
      isCrouching: false,
      coverPeekState: 'PEEK',
      coverPeekTimer: 1.6 + Math.random() * 0.8,
      coverPeekSide: Math.random() > 0.5 ? 1 : -1,
      coverSearchTimer: Math.random() * 1.0,
      tacticalRole: 'NONE',
      flankSide: this.idCounter % 2 === 0 ? 1 : -1,
      flankTargetPos: pos.clone(),
      hasFlankTarget: false,
      flankSearchTimer: 0,
      escortShieldId: null,
      grenadeWindupTimer: 0,
      grenadeWindupDuration: 0.45,
      grenadeFollowThroughTimer: 0,
      hasPendingGrenadeThrow: false,
      grenadeTargetPos: pos.clone(),
      verticalVel: 0,
      isFalling: false,
      isBackpedaling: false,
      baseWalkTimeScale,
      baseRunTimeScale,
      repathTimer: 0,
      sensorTimer: Math.random() * 0.2,
      fireCooldown: 0.4,
      burstRemaining: spec.burstCount,
      mag: spec.magSize,
      reloadTimer: 0,
      staggerTimer: 0,
      disorientTimer: 0,
      shieldStaggerTimer: 0,
      acidTickTimer: 0.1,
      sniperLockTimer: 0,
      breacherTelegraphTimer: 0,
      breacherTelegraphed: false,
      wardenOverheatTimer: 0,
      wardenVentSparkTimer: 0,
      wardenSmoke70Done: false,
      wardenSmoke35Done: false,
      scannerAccum: 0,
      deathTimer: 0,
      currentAnim: 'idle',
      laserLine,
      shieldObj,
      shieldBaseRotY,
      ventMesh,
      muzzleObj,
      hitFlashTimer: 0,
      strafeSign: Math.random() > 0.5 ? 1 : -1,
      strafeTimer: 2.0 + Math.random() * 2.0,
      barkCooldown: 1.2 + Math.random() * 2.0,
      patrolPos: pos.clone(),
      patrolPauseTimer: 0,
      sweepHoldTimer: 0,
      lastCheckX: pos.x,
      lastCheckZ: pos.z,
      stuckCheckTimer: 0.6,
      stuckAccum: 0,
      unstickTimer: 0,
      unstickDirX: 0,
      unstickDirZ: 0,
      needsInitialPatrol: !isPerchedSniper,
      hasCustomSweepTarget: false,
      lastAlertUpdateSec: -1,
      animSkipAccum: 0,
      animLodFlip: false,
      animLodPhase: this.idCounter % 6,
      hitFlinchPitch: 0,
      hitFlinchYaw: 0,
      recoilKick: 0,
      scanPhase: Math.random() * 4.0,
      strafeHipYaw: 0
    };

    const actor: CombatActor = {
      id,
      name: spec.name,
      faction: 'PURGE_CORPS',
      position: agent.position,
      forward: agent.forward,
      hp: agent.hp,
      maxHp: agent.maxHp,
      alive: true,
      height: 1.78 * spec.scale,
      radius: 0.44 * spec.scale,
      hasFrontalShield: spec.hasShield,
      isBoss: spec.isBoss,
      activeDisorientTimer: 0,
      stunTimer: 0,
      weakspotMultiplier: 1.0,
      bossPhase: spec.isBoss ? 1 : undefined,
      bossStatusLabel: spec.isBoss ? 'HEAVY LMG SUPPRESSION' : undefined,
      applyDisorient: (duration: number) => {
        agent.disorientTimer = Math.max(agent.disorientTimer, duration);
        agent.actor.activeDisorientTimer = agent.disorientTimer;
        agent.sniperLockTimer = 0;
        agent.hasPendingGrenadeThrow = false;
        agent.grenadeWindupTimer = 0;
      },
      applyStun: (duration: number) => {
        const eff = agent.spec.isBoss ? duration * 0.45 : duration;
        agent.staggerTimer = Math.max(agent.staggerTimer, eff);
        agent.actor.stunTimer = agent.staggerTimer;
        agent.sniperLockTimer = 0;
        agent.hasPendingGrenadeThrow = false;
        agent.grenadeWindupTimer = 0;
        if (agent.spec.hasShield) {
          agent.shieldStaggerTimer = Math.max(agent.shieldStaggerTimer, eff);
          agent.actor.hasFrontalShield = false;
        }
      },
      takeDamage: (amount, attackerFaction, attackerName, hitPos, isHeadshot, stagger = 0, attacker) => {
        this.damageAgent(agent, amount, attackerFaction, attackerName, hitPos, Boolean(isHeadshot), stagger, attacker);
      }
    };
    agent.actor = actor;

    if (!isPerchedSniper && this._physics) {
      this.pickClearPatrolPoint(agent, this._physics, agent.patrolPos);
      agent.needsInitialPatrol = false;
    }

    if (classId === 'warden') {
      this.audio.playBossAlert();
      this.audio.playSoldierBark('warden_taunt', agent.position);
    }

    this.factions.registerActor(actor);
    this.agents.push(agent);
    return agent;
  }

  private damageAgent(
    agent: HumanAgent,
    amount: number,
    attackerFaction: FactionId,
    attackerName: string,
    hitPos: THREE.Vector3,
    isHeadshot: boolean,
    stagger: number,
    attacker?: CombatActor
  ): void {
    if (!agent.alive || !agent.actor.alive || agent.deathReported) return;

    let dmg = amount;
    const relY = hitPos.y - agent.position.y;
    let shieldBlocked = false;
    let shinStaggered = false;
    let ventWeakspotHit = false;
    let armorPlateHit = false;

    // 1. Ballistic Shield Enforcer frontal defense, exposed shin stagger (<0.52m), & infected melee mitigation!
    if (agent.spec.hasShield && agent.shieldStaggerTimer <= 0) {
      let incomingFromFront = false;
      if (attacker) {
        const dx = attacker.position.x - agent.position.x;
        const dz = attacker.position.z - agent.position.z;
        const len = Math.hypot(dx, dz);
        if (len > 0.05) {
          incomingFromFront = (dx / len) * agent.forward.x + (dz / len) * agent.forward.z > 0.35;
        }
      } else {
        const hx = hitPos.x - agent.position.x;
        const hz = hitPos.z - agent.position.z;
        const len = Math.hypot(hx, hz);
        incomingFromFront = len < 0.05 ? true : (hx / len) * agent.forward.x + (hz / len) * agent.forward.z > 0.25;
      }

      if (incomingFromFront) {
        if (attackerFaction === 'INFECTED') {
          // Frontal shield reduces infected melee damage to 55%!
          dmg *= 0.55;
          shieldBlocked = true;
          this.audio.playShieldRicochet(hitPos);
        } else if (!isHeadshot && relY < 0.52) {
          // EXPOSED SHINS HIT (< 0.52m): 90% damage + 1.4s shield-drop stagger exposing torso/head!
          shinStaggered = true;
          agent.shieldStaggerTimer = 1.4;
          agent.staggerTimer = Math.max(agent.staggerTimer, 0.55);
          agent.actor.hasFrontalShield = false;
          agent.actor.stunTimer = 1.4;
          // If legacy Sprint 1 PlayerController omitted `attacker` and already applied 0.12x, restore cleanly to 90%!
          if (attackerFaction === 'PLAYER_IMMUNE' && !attacker && stagger < 0.24) {
            dmg = (amount / 0.12) * 0.9;
          } else {
            dmg *= 0.9;
          }
        } else if (!isHeadshot) {
          // Frontal ballistic shield blocks player & NPC bullets to 12% dmg + metallic ricochet SFX!
          shieldBlocked = true;
          this.audio.playShieldRicochet(hitPos);
          // Avoid double 0.12x when legacy Sprint 1 PlayerController already pre-multiplied
          if (attackerFaction !== 'PLAYER_IMMUNE' || attacker !== undefined || stagger >= 0.9) {
            dmg *= 0.12;
          }
        }
      }
    }

    // 2. Commander Vance ("The Warden") overheating shoulder vents weakspot (2.2x damage!)
    if (agent.spec.id === 'warden' && agent.wardenOverheatTimer > 0) {
      if (isHeadshot || relY >= agent.actor.height * 0.55) {
        dmg *= agent.spec.ventWeakspotMult ?? 2.2;
        ventWeakspotHit = true;
      }
    }

    // 3. Ballistic Armor-Plate vs Exposed Headshot Lethal Critical Feedback
    if (isHeadshot && !shieldBlocked) {
      // Exposed headshot bypasses chestplate completely with crisp lethal critical boost!
      dmg *= agent.spec.isBoss ? 1.12 : 1.25;
    } else if (
      !shieldBlocked &&
      !shinStaggered &&
      !ventWeakspotHit &&
      attackerFaction !== 'INFECTED' &&
      relY >= agent.actor.height * 0.40 &&
      relY <= agent.actor.height * 0.80
    ) {
      // Ballistic Kevlar chestplate torso impact: metallic clank + sparks + tactical armor mitigation!
      armorPlateHit = true;
      const plateMult = agent.spec.isBoss || agent.spec.id === 'breacher' ? 0.76 : 0.84;
      dmg *= plateMult;
      this.audio.playShieldRicochet(hitPos);
    }

    agent.hp -= dmg;
    agent.actor.hp = Math.max(0, agent.hp);
    agent.hitFlashTimer = 0.1;
    this.assets.setActorHitFlash(agent.rigged, true, shieldBlocked || armorPlateHit ? 'spark' : 'crimson');

    if (ventWeakspotHit) {
      this.vfx.spawnBurst(hitPos, 0xff7722, 16, 6.2, 1.2);
    } else if (shinStaggered) {
      this.vfx.spawnBurst(hitPos, 0xff5533, 12, 5.2, 1.0);
    } else if (shieldBlocked) {
      this.vfx.spawnBurst(hitPos, 0xffd266, 8, 6.4, 0.75);
    } else if (isHeadshot) {
      // Crisp lethal headshot crimson spray + bright visor-shatter flash!
      this.vfx.spawnBurst(hitPos, 0xe01c24, 14, 5.6, 1.15);
      this.vfx.spawnBurst(hitPos, 0xfff0c2, 6, 6.2, 0.7);
    } else if (armorPlateHit) {
      // Armored Kevlar plate hit sparks & clank with restrained impact flash
      this.vfx.spawnBurst(hitPos, 0xffcc55, 7, 5.8, 0.7);
      this.vfx.spawnBurst(hitPos, 0x992020, 3, 3.0, 0.55);
    } else {
      this.vfx.spawnBurst(hitPos, 0xc82222, 5, 4.2, 0.75);
    }

    if (!shieldBlocked && agent.hp > 0) {
      agent.hitFlinchPitch = THREE.MathUtils.clamp(
        agent.hitFlinchPitch - (isHeadshot ? 0.30 : armorPlateHit ? 0.11 : 0.15),
        -0.34,
        0.1
      );
      const localRight =
        (hitPos.x - agent.position.x) * -Math.cos(agent.yaw) +
        (hitPos.z - agent.position.z) * Math.sin(agent.yaw);
      agent.hitFlinchYaw = THREE.MathUtils.clamp(localRight >= 0 ? -0.22 : 0.22, -0.26, 0.26);
    }

    if (stagger >= 0.85 && !agent.spec.isBoss && !shieldBlocked) {
      agent.staggerTimer = Math.max(agent.staggerTimer, 0.35);
      agent.actor.stunTimer = Math.max(agent.actor.stunTimer ?? 0, agent.staggerTimer);
      agent.hasPendingGrenadeThrow = false;
      agent.grenadeWindupTimer = 0;
    }

    // Irreversible Squad Blackboard escalation onto exact attacker (fallback nearest of faction — never .find() across 160m!)
    const aggroTarget =
      attacker && attacker.alive
        ? attacker
        : this.factions.findNearestHostileOfFaction(agent.position, attackerFaction);
    if (aggroTarget) {
      agent.targetActor = aggroTarget;
      agent.hasTargetLos = true;
      agent.smokeBlockedLos = false;
      agent.losLostTimer = 0;
      agent.lastKnownTargetPos.copy(aggroTarget.position);
      this.factions.reportPurgeAlert(
        aggroTarget.position,
        attackerFaction,
        performance.now() / 1000,
        attackerFaction === 'PLAYER_IMMUNE'
      );
    }

    // Commander Vance 70% & 35% HP smoke grenade + 2-trooper reinforcement sweep!
    if (agent.spec.id === 'warden' && agent.hp > 0) {
      const hpRatio = agent.hp / agent.maxHp;
      if (hpRatio <= 0.7 && !agent.wardenSmoke70Done) {
        agent.wardenSmoke70Done = true;
        this.triggerWardenSmokeAndReinforcements(agent, '70%');
      } else if (hpRatio <= 0.35 && !agent.wardenSmoke35Done) {
        agent.wardenSmoke35Done = true;
        this.triggerWardenSmokeAndReinforcements(agent, '35%');
      }
    }

    if (agent.hp <= 0) {
      if (!agent.alive || agent.deathReported) return;
      agent.alive = false;
      agent.actor.alive = false;
      agent.deathReported = true;
      agent.hasPendingGrenadeThrow = false;
      agent.grenadeWindupTimer = 0;
      agent.sniperLockTimer = 0;
      agent.deathTimer = 3.5;
      agent.rigged.playAction('death', 0.12, true);
      if (agent.laserLine) agent.laserLine.visible = false;
      if (agent.tacticalRole === 'SUPPRESSOR') {
        this._squadCoordTimer = 0; // Immediately rotate Suppressor role to an alive flanker!
      }
      this.notifySquadManDown(agent);
      const killLabel = isHeadshot ? `${agent.spec.name} [HEADSHOT]` : agent.spec.name;
      this.factions.reportKill(attackerName, attackerFaction, killLabel, 'PURGE_CORPS');
      this.onHumanKilled?.(agent.spec, attackerFaction);
    }
  }

  private notifySquadManDown(fallen: HumanAgent): void {
    let nearest: HumanAgent | null = null;
    let bestDistSq = 28 * 28;
    for (let i = 0; i < this.agents.length; i++) {
      const mate = this.agents[i];
      if (!mate.alive || mate === fallen) continue;
      const dx = mate.position.x - fallen.position.x;
      const dz = mate.position.z - fallen.position.z;
      const dSq = dx * dx + dz * dz;
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        nearest = mate;
      }
    }
    if (nearest) {
      this.audio.playSoldierBark('man_down', nearest.position);
      nearest.barkCooldown = Math.max(nearest.barkCooldown, 4.0);
    }
  }

  private triggerWardenSmokeAndReinforcements(warden: HumanAgent, stageLabel: string): void {
    // Deploy smoke screen breaking LOS + visual smoke cloud (tactical grey 0x9aa4ae)
    this.factions.registerSmokeZone(warden.position, 6.5, 9.5, false, 'PURGE_CORPS');
    const physSmoke = this._physics as (PhysicsWorld & {
      registerSmokeCloud?: (pos: THREE.Vector3, radius: number, durationSec: number) => void;
    }) | null;
    physSmoke?.registerSmokeCloud?.(warden.position, 6.5, 9.5);
    this.vfx.spawnChemCloud(warden.position, 6.5, 9.5, 0x9aa4ae);
    this.vfx.spawnBurst(warden.position, 0xaab4be, 18, 5.5, 1.5);
    this.audio.playFlareToss(warden.position);
    this.audio.playSoldierBark('warden_taunt', warden.position);
    warden.actor.bossStatusLabel = 'SMOKE SCREEN — REINFORCEMENTS INBOUND';

    // Spawn 2-trooper reinforcement sweep flanking Vance (clamped to active arena bounds inset 3m & validated clear!)
    const physics = this._physics;
    const bnd = physics ? physics.getBounds() : DEFAULT_ARENA_BOUNDS;
    const minX = bnd.minX + 3.0;
    const maxX = bnd.maxX - 3.0;
    const minZ = bnd.minZ + 3.0;
    const maxZ = bnd.maxZ - 3.0;

    const classes: HumanClassId[] = ['trooper', 'breacher'];
    for (let r = 0; r < classes.length; r++) {
      if (this.activeCount + r >= this.maxActiveCap) break;
      const side = r === 0 ? -1 : 1;
      let bestX = THREE.MathUtils.clamp(warden.position.x + side * 6.5, minX, maxX);
      let bestZ = THREE.MathUtils.clamp(warden.position.z + 4.5, minZ, maxZ);
      let bestY = physics ? physics.getGroundHeight(bestX, bestZ) : warden.position.y;
      let foundClear = false;

      if (physics) {
        for (let tries = 0; tries < 10; tries++) {
          let candX: number;
          let candZ: number;
          if (tries === 0) {
            candX = THREE.MathUtils.clamp(warden.position.x + side * 6.5, minX, maxX);
            candZ = THREE.MathUtils.clamp(warden.position.z + 4.5, minZ, maxZ);
          } else {
            const ang = (side > 0 ? 0.55 : Math.PI - 0.55) + (Math.random() - 0.5) * 2.2;
            const radDist = 4.5 + Math.random() * 5.0;
            candX = THREE.MathUtils.clamp(warden.position.x + Math.cos(ang) * radDist, minX, maxX);
            candZ = THREE.MathUtils.clamp(warden.position.z + Math.sin(ang) * radDist, minZ, maxZ);
          }
          const candY = physics.getGroundHeight(candX, candZ);
          if (!this.isCircleBlocked(physics, candX, candY, candZ, 0.72, false)) {
            bestX = candX;
            bestY = candY;
            bestZ = candZ;
            foundClear = true;
            break;
          }
        }
        if (!foundClear) {
          bestX = THREE.MathUtils.clamp(warden.position.x, minX, maxX);
          bestZ = THREE.MathUtils.clamp(warden.position.z, minZ, maxZ);
          bestY = physics.getGroundHeight(bestX, bestZ);
        }
      }

      this._spawnTmp.set(bestX, bestY, bestZ);
      void this.spawn(classes[r], this._spawnTmp.clone(), false);
    }
    this.onWardenReinforcements?.(warden.position, stageLabel);
  }

  public update(
    dt: number,
    physics: PhysicsWorld,
    timeSec: number,
    playerSymbiosisRangeMult: number,
    bioScannerThroughCover = false,
    playerScannerLockDelayMult = 1.0
  ): void {
    this._physics = physics;
    this._lastTimeSec = timeSec;
    this.animLodFrame = (this.animLodFrame + 1) % 60000;

    // 1. Update Fire-and-Maneuver Squad Coordinator, Shield Phalanx & Player Camp Flush-Out Grenades
    this.updateSquadCoordinator(dt, physics);

    // 2. Build O(N) zero-allocation spatial hash grid for non-stacking crowd separation
    this.rebuildSpatialGrid();

    // Hoist player position lookup ONCE per frame instead of scanning factions.actors inside every agent iteration
    let hasPlayerPos = false;
    let playerPosX = 0;
    let playerPosZ = 0;
    for (let pi = 0; pi < this.factions.actors.length; pi++) {
      const pa = this.factions.actors[pi];
      if (pa.faction === 'PLAYER_IMMUNE') {
        playerPosX = pa.position.x;
        playerPosZ = pa.position.z;
        hasPlayerPos = true;
        break;
      }
    }

    for (let i = this.agents.length - 1; i >= 0; i--) {
      const a = this.agents[i];
      if (!a.alive) {
        if (a.hitFlashTimer > 0) {
          a.hitFlashTimer = 0;
          this.assets.setActorHitFlash(a.rigged, false);
        }
        a.deathTimer -= dt;
        const groundY = a.isPerchedSniper
          ? a.homePos.y
          : physics.getGroundHeight(a.position.x, a.position.z);
        if (a.rigged.root.position.y - groundY > 0.08) {
          a.verticalVel = Math.max(-24, a.verticalVel - FALL_GRAVITY * dt);
          a.rigged.root.position.y = Math.max(groundY, a.rigged.root.position.y + a.verticalVel * dt);
          a.position.y = a.rigged.root.position.y;
        } else {
          a.verticalVel = 0;
          a.rigged.root.position.y = THREE.MathUtils.lerp(a.rigged.root.position.y, groundY, Math.min(1, dt * 10));
          a.position.y = a.rigged.root.position.y;
        }
        if (a.rigged.root.visible) {
          if (a.rigged.isDeadAnim) {
            a.rigged.mixer.update(dt);
          } else {
            a.rigged.root.rotation.x = THREE.MathUtils.lerp(a.rigged.root.rotation.x, Math.PI * 0.47, Math.min(1, dt * 6));
          }
        }
        if (a.laserLine) a.laserLine.visible = false;
        if (a.deathTimer <= 0) {
          this.removeAgentAt(i);
        }
        continue;
      }

      if (a.hitFlashTimer > 0) {
        a.hitFlashTimer = Math.max(0, a.hitFlashTimer - dt);
        if (a.hitFlashTimer <= 0) {
          this.assets.setActorHitFlash(a.rigged, false);
        }
      }

      // Sync external stun/disorient writes from CombatActor (e.g. Elena's shock-wire trap / Talia's chem shroud)
      if ((a.actor.stunTimer ?? 0) > a.staggerTimer) {
        a.staggerTimer = a.actor.stunTimer!;
      }
      if ((a.actor.activeDisorientTimer ?? 0) > a.disorientTimer) {
        a.disorientTimer = a.actor.activeDisorientTimer!;
      }

      a.fireCooldown = Math.max(0, a.fireCooldown - dt);
      a.staggerTimer = Math.max(0, a.staggerTimer - dt);
      a.disorientTimer = Math.max(0, a.disorientTimer - dt);
      a.coverSearchTimer = Math.max(0, a.coverSearchTimer - dt);
      a.flankSearchTimer = Math.max(0, a.flankSearchTimer - dt);
      a.barkCooldown = Math.max(0, a.barkCooldown - dt);
      a.grenadeFollowThroughTimer = Math.max(0, a.grenadeFollowThroughTimer - dt);
      a.strafeTimer -= dt;
      if (a.strafeTimer <= 0) {
        a.strafeSign *= -1;
        a.strafeTimer = 1.8 + Math.random() * 2.2;
      }

      // Shield-drop stagger recovery
      if (a.shieldStaggerTimer > 0) {
        a.shieldStaggerTimer = Math.max(0, a.shieldStaggerTimer - dt);
        a.actor.hasFrontalShield = false;
        if (a.shieldObj) {
          a.shieldObj.rotation.y = THREE.MathUtils.lerp(a.shieldObj.rotation.y, a.shieldBaseRotY - 1.15, Math.min(1, dt * 12));
        }
        if (a.shieldStaggerTimer <= 0) {
          a.actor.hasFrontalShield = Boolean(a.spec.hasShield);
        }
      } else if (a.shieldObj) {
        a.shieldObj.rotation.y = THREE.MathUtils.lerp(a.shieldObj.rotation.y, a.shieldBaseRotY, Math.min(1, dt * 8));
      }

      // Commander Vance overheating vent cooldown visual flare + weakspot window!
      if (a.wardenOverheatTimer > 0) {
        a.wardenOverheatTimer = Math.max(0, a.wardenOverheatTimer - dt);
        a.actor.weakspotMultiplier = a.spec.ventWeakspotMult ?? 2.2;
        a.actor.bossPhase = 2;
        a.actor.bossStatusLabel = 'VENTS OVERHEATED — 2.2× WEAKSPOT';
        this.assets.setWardenVentOverheat(a.rigged, true);
        if (a.ventMesh) {
          const mat = a.ventMesh.material as THREE.MeshStandardMaterial;
          if (mat.emissive) {
            mat.emissiveIntensity = 0.36 + Math.sin(timeSec * 14) * 0.09;
          }
        }
        a.wardenVentSparkTimer -= dt;
        if (a.wardenVentSparkTimer <= 0) {
          a.wardenVentSparkTimer = 0.28;
          this._hitPt.set(a.position.x, a.position.y + 1.68 * a.spec.scale, a.position.z);
          this.vfx.spawnBurst(this._hitPt, 0xff7722, 4, 3.2, 0.75);
        }
        if (a.wardenOverheatTimer <= 0) {
          a.actor.weakspotMultiplier = 1.0;
          a.actor.bossPhase = 1;
          a.actor.bossStatusLabel = 'HEAVY LMG SUPPRESSION';
          this.assets.setWardenVentOverheat(a.rigged, false);
        }
      }

      // Check hostile Bio-Chem shroud disorientation (Dr. Talia's active perk)
      if (this.factions.isPointInHostileChemShroud(a.position, 'PURGE_CORPS')) {
        a.disorientTimer = Math.max(a.disorientTimer, 1.8);
        a.sniperLockTimer = 0;
        a.hasPendingGrenadeThrow = false;
        a.grenadeWindupTimer = 0;
      }

      a.actor.stunTimer = Math.max(a.staggerTimer, a.shieldStaggerTimer);
      a.actor.activeDisorientTimer = a.disorientTimer;

      if (a.reloadTimer > 0) {
        a.reloadTimer -= dt;
        if (a.reloadTimer <= 0) {
          a.reloadTimer = 0;
          a.mag = a.spec.magSize;
          a.burstRemaining = a.spec.burstCount + (a.tacticalRole === 'SUPPRESSOR' ? 1 : 0);
          if (a.atCoverNode) {
            a.coverPeekState = 'PEEK';
            a.coverPeekTimer = 1.6 + Math.random() * 0.8;
          }
        }
      }

      // Acid pool damage ticked cleanly at 0.35s intervals (with vertical Y check so elevated Watchmen/catwalks never burn!)
      let inAcid = false;
      this._evadeDir.set(0, 0, 0);
      for (let pIdx = 0; pIdx < this.vfx.acidPools.length; pIdx++) {
        const pool = this.vfx.acidPools[pIdx];
        if (!pool.active) continue;
        if (Math.abs(a.position.y - pool.pos.y) > 1.85) continue;
        const dx = a.position.x - pool.pos.x;
        const dz = a.position.z - pool.pos.z;
        const distSq = dx * dx + dz * dz;
        const avoidR = pool.radius + 0.55;
        if (distSq < avoidR * avoidR) {
          const inv = 1 / Math.max(0.15, Math.sqrt(distSq));
          this._evadeDir.x += dx * inv;
          this._evadeDir.z += dz * inv;
          if (distSq < pool.radius * pool.radius) {
            inAcid = true;
          }
        }
      }
      if (inAcid) {
        a.acidTickTimer -= dt;
        if (a.acidTickTimer <= 0) {
          a.acidTickTimer = 0.35;
          a.hp -= 9.8; // 28 DPS cleanly ticked at ~2.85 Hz (matches Bio-Spitter rebalance!)
          a.actor.hp = Math.max(0, a.hp);
          this.vfx.spawnBurst(a.position, 0x62ff2e, 4, 2.8, 0.7);
          if (a.hp <= 0) {
            if (!a.alive || a.deathReported) continue;
            a.alive = false;
            a.actor.alive = false;
            a.deathReported = true;
            a.hasPendingGrenadeThrow = false;
            a.grenadeWindupTimer = 0;
            a.sniperLockTimer = 0;
            a.deathTimer = 3.5;
            a.rigged.playAction('death', 0.12, true);
            if (a.laserLine) a.laserLine.visible = false;
            if (a.tacticalRole === 'SUPPRESSOR') {
              this._squadCoordTimer = 0;
            }
            this.notifySquadManDown(a);
            this.factions.reportKill('Bio-Spitter Acid', 'INFECTED', a.spec.name, 'PURGE_CORPS');
            this.onHumanKilled?.(a.spec, 'INFECTED');
            continue;
          }
        }
      } else {
        a.acidTickTimer = Math.min(a.acidTickTimer, 0.12);
      }

      // 5 Hz staggered perception
      a.sensorTimer -= dt;
      if (a.sensorTimer <= 0) {
        a.sensorTimer = 0.2;
        this.runPerception(a, physics, timeSec, playerSymbiosisRangeMult, bioScannerThroughCover, playerScannerLockDelayMult);
      }

      // Lose target after 5.5s out of LOS -> sweep lastKnownTargetPos via Squad Blackboard!
      if (a.targetActor && a.targetActor.alive) {
        if (!a.hasTargetLos) {
          a.losLostTimer += dt;
          a.sniperLockTimer = 0;
          if (a.losLostTimer >= 5.5) {
            this.factions.purgeBlackboard.lastKnownTargetPos.copy(a.lastKnownTargetPos);
            a.targetActor = null;
            a.losLostTimer = 0;
            a.smokeBlockedLos = false;
            a.breacherTelegraphed = false;
            a.hasCustomSweepTarget = false;
            a.sweepHoldTimer = 0;
            a.repathTimer = 0;
          }
        } else {
          a.losLostTimer = 0;
          a.lastKnownTargetPos.copy(a.targetActor.position);
        }
      } else if (a.targetActor && !a.targetActor.alive) {
        a.targetActor = null;
        a.hasTargetLos = false;
        a.smokeBlockedLos = false;
        a.losLostTimer = 0;
        a.sniperLockTimer = 0;
        a.breacherTelegraphed = false;
      }

      if (a.staggerTimer > 0) {
        a.unstickTimer = 0;
        a.hasPendingGrenadeThrow = false;
        a.grenadeWindupTimer = 0;
        a.lastCheckX = a.position.x;
        a.lastCheckZ = a.position.z;
        a.stuckCheckTimer = 0.6;
        // Still step smooth gravity during stagger so soldiers knocked off ledges never freeze mid-air!
        this.stepVerticalGrounding(a, dt, physics);
        a.rigged.root.position.copy(a.position);
        const flinchDecay = Math.max(0, 1 - dt * 8.5);
        a.hitFlinchPitch *= flinchDecay;
        a.hitFlinchYaw *= flinchDecay;
        if (a.rigged.root.visible) {
          a.rigged.mixer.update(dt * 0.35);
          // Keep aim pose + directional hit-flinch active during stagger so weapons & shields NEVER violently snap!
          this._aiLocoPose.strafeHipYaw = a.strafeHipYaw;
          this._aiLocoPose.isAiming = false;
          this._aiLocoPose.coverBlend = 0;
          this._aiLocoPose.coverPeekDir = 0;
          this._aiLocoPose.grenadeThrowProgress = 0;
          this._aiLocoPose.airborneBlend = a.isFalling ? 0.65 : 0;
          this._aiLocoPose.verticalVel = a.verticalVel;
          this._aiLocoPose.hitFlinchPitch = a.hitFlinchPitch - 0.14 * Math.min(1, a.staggerTimer * 2.5);
          this._aiLocoPose.hitFlinchYaw = a.hitFlinchYaw;
          this._aiLocoPose.weaponKickZ = 0;
          this._aiLocoPose.weaponKickPitch = 0;
          this._aiLocoPose.offHandIKWeight = a.spec.hasShield ? 0 : 0.75;
          this.assets.applyTacticalAimPose(a.rigged, 0, 0, a.isCrouching && !a.isPerchedSniper, 0, this._aiLocoPose);
        }
        this.updateWatchmanLaser(a, null, physics, timeSec);
        continue;
      }

      const preMoveX = a.position.x;
      const preMoveZ = a.position.z;
      let moved = false;
      let moveFast = false;
      let wantsMove = false;
      let moveDestX = a.position.x;
      let moveDestZ = a.position.z;
      let activeCoverBlend = 0;
      let activeCoverPeekDir = 0;
      a.atCoverNode = false;
      const target = a.targetActor && a.targetActor.alive ? a.targetActor : null;

      // Flush-out Frag Grenade windup & ballistic arc throw execution!
      let throwingGrenade = false;
      let grenadeThrowProg = 0;
      if (a.grenadeWindupTimer > 0) {
        throwingGrenade = true;
        a.grenadeWindupTimer = Math.max(0, a.grenadeWindupTimer - dt);
        a.isCrouching = false;
        a.coverPeekState = 'PEEK';
        const tdx = a.grenadeTargetPos.x - a.position.x;
        const tdz = a.grenadeTargetPos.z - a.position.z;
        this.faceDirection(a, tdx, tdz, dt * 12);
        const windFrac = 1 - a.grenadeWindupTimer / Math.max(0.1, a.grenadeWindupDuration);
        grenadeThrowProg = THREE.MathUtils.clamp(windFrac * 0.65, 0.05, 0.65);
        if (a.grenadeWindupTimer <= 0 && a.hasPendingGrenadeThrow) {
          a.hasPendingGrenadeThrow = false;
          a.grenadeFollowThroughTimer = 0.25;
          grenadeThrowProg = 0.72;
          this.launchFlushGrenade(a);
        }
      } else if (a.grenadeFollowThroughTimer > 0) {
        throwingGrenade = true;
        grenadeThrowProg = THREE.MathUtils.clamp(0.72 + (1 - a.grenadeFollowThroughTimer / 0.25) * 0.28, 0.72, 1.0);
      }

      // Active acid-pool evasion takes priority for grounded troopers!
      const evadingAcid = !a.isPerchedSniper && this._evadeDir.lengthSq() > 0.01;
      if (evadingAcid) {
        const eLen = Math.hypot(this._evadeDir.x, this._evadeDir.z);
        if (eLen > 0.01) {
          const ex = this._evadeDir.x / eLen;
          const ez = this._evadeDir.z / eLen;
          physics.resolveCircleMovement(
            a.position,
            ex * a.spec.speed * 1.08 * dt,
            ez * a.spec.speed * 1.08 * dt,
            a.actor.radius
          );
          moved = true;
          moveFast = true;
          a.hasCoverPos = false;
          a.isCrouching = false;
          a.unstickTimer = 0;
        }
      }

      // Active lateral unstick sidestep for grounded troopers around corners/obstacles
      const doingUnstick =
        !throwingGrenade && !a.isPerchedSniper && !evadingAcid && a.disorientTimer <= 0 && a.unstickTimer > 0;
      if (doingUnstick) {
        a.unstickTimer = Math.max(0, a.unstickTimer - dt);
        const stepSpd = target ? a.spec.speed * 0.92 : a.spec.speed * 0.8;
        physics.resolveCircleMovement(
          a.position,
          a.unstickDirX * stepSpd * dt,
          a.unstickDirZ * stepSpd * dt,
          a.actor.radius
        );
        if (!target) {
          this.faceDirection(a, a.unstickDirX, a.unstickDirZ, dt * 6);
        }
        moved = true;
        moveFast = Boolean(target);
        a.isCrouching = false;
        if (a.unstickTimer <= 0) {
          this.invalidateNavCache(a.id);
          a.repathTimer = 0;
          a.lastCheckX = a.position.x;
          a.lastCheckZ = a.position.z;
          a.stuckCheckTimer = 0.6;
        }
      }

      let liveHasLos = false;

      if (a.disorientTimer > 0) {
        a.isCrouching = false;
        // Bio-Chem shroud disorientation: stumble sideways and fail to aim
        if (!a.isPerchedSniper && !evadingAcid) {
          const sway = Math.sin(timeSec * 3.4 + i * 2.1);
          physics.resolveCircleMovement(
            a.position,
            Math.cos(a.yaw + sway) * a.spec.speed * 0.35 * dt,
            Math.sin(a.yaw + sway) * a.spec.speed * 0.35 * dt,
            a.actor.radius
          );
          moved = true;
        }
        a.yaw += Math.sin(timeSec * 4.2 + i) * 1.8 * dt;
      } else if (target) {
        const aimPos = a.hasTargetLos ? target.position : a.lastKnownTargetPos;
        const dx = aimPos.x - a.position.x;
        const dz = aimPos.z - a.position.z;
        const dist = Math.hypot(dx, dz);

        if (!throwingGrenade) {
          this.faceDirection(a, dx, dz, dt * 8.5);
        }

        const eyeY = a.position.y + (a.isCrouching ? 1.12 : 1.55);
        this._eyeFrom.set(a.position.x, eyeY, a.position.z);
        this._eyeTo.set(target.position.x, target.position.y + Math.min(1.35, target.height * 0.72), target.position.z);
        const smokeBlocked = this.isLosBlockedBySmoke(physics, this._eyeFrom, this._eyeTo, target.position, dist);
        a.smokeBlockedLos = smokeBlocked;
        if (smokeBlocked) {
          // Tactical smoke genuinely breaks sightlines & drops Watchman sniper glint immediately!
          a.hasTargetLos = false;
          a.sniperLockTimer = 0;
        }
        const hasLos =
          a.hasTargetLos &&
          !smokeBlocked &&
          dist <= a.spec.engageRange &&
          physics.hasLineOfSight(this._eyeFrom, this._eyeTo);
        liveHasLos = hasLos;

        // Tactical movement: Shield Phalanx Escort, Fire-and-Maneuver FLANKER / Smoke-Bypass, SUPPRESSOR Cover Peek/Duck!
        if (!throwingGrenade && !a.isPerchedSniper && !evadingAcid && !doingUnstick) {
          const idealMin = a.spec.id === 'breacher' ? 5.6 : a.spec.id === 'shield' ? 7.2 : 13.0;
          const idealMax = a.spec.engageRange * 0.85;
          const isReloading = a.reloadTimer > 0;

          // 1) Shield Phalanx Escort: stack tightly behind an alive, non-staggered Riot Shield Enforcer!
          let handledMovement = false;
          if (a.tacticalRole === 'PHALANX_ESCORT' && a.escortShieldId) {
            const shieldLeader = this.findAliveShieldById(a.escortShieldId);
            if (shieldLeader && shieldLeader.shieldStaggerTimer <= 0 && !isReloading) {
              const sdx = aimPos.x - shieldLeader.position.x;
              const sdz = aimPos.z - shieldLeader.position.z;
              const sLen = Math.hypot(sdx, sdz) || 1;
              const sfx = sdx / sLen;
              const sfz = sdz / sLen;
              // Stack 1.45m behind shield & 0.92m laterally offset to shoot cleanly around shield shoulder!
              const latX = -sfz * a.flankSide;
              const latZ = sfx * a.flankSide;
              const slotX = shieldLeader.position.x - sfx * 1.45 + latX * 0.92;
              const slotZ = shieldLeader.position.z - sfz * 1.45 + latZ * 0.92;
              const slotY = physics.getGroundHeight(slotX, slotZ);
              this._phalanxSlot.set(slotX, slotY, slotZ);

              const slotDx = slotX - a.position.x;
              const slotDz = slotZ - a.position.z;
              const slotDist = Math.hypot(slotDx, slotDz);
              if (slotDist > 0.55) {
                wantsMove = true;
                moveDestX = slotX;
                moveDestZ = slotZ;
                const moveSpd = Math.min(a.spec.speed * 1.05, Math.max(shieldLeader.spec.speed * 1.08, slotDist * 2.2));
                if (slotDist > 4.2) {
                  a.repathTimer -= dt;
                  if (a.repathTimer <= 0) {
                    a.repathTimer = 0.45;
                    this.nav.computeNextWaypoint(a.position, this._phalanxSlot, a.waypoint, false, a.id);
                  }
                  const wx = a.waypoint.x - a.position.x;
                  const wz = a.waypoint.z - a.position.z;
                  const wLen = Math.hypot(wx, wz);
                  if (wLen > 0.2) {
                    physics.resolveCircleMovement(a.position, (wx / wLen) * moveSpd * dt, (wz / wLen) * moveSpd * dt, a.actor.radius);
                    moved = true;
                    moveFast = slotDist > 3.2;
                  }
                } else {
                  physics.resolveCircleMovement(
                    a.position,
                    (slotDx / slotDist) * moveSpd * dt,
                    (slotDz / slotDist) * moveSpd * dt,
                    a.actor.radius
                  );
                  moved = true;
                  moveFast = slotDist > 2.8;
                }
              }
              a.hasCoverPos = false;
              a.isCrouching = false;
              handledMovement = true;
            } else {
              a.tacticalRole = 'NONE';
              a.escortShieldId = null;
            }
          }

          // 2) Fire-and-Maneuver FLANKER (or Smoke-Blocked flank reposition around smoke cloud!)
          if (!handledMovement && !a.spec.hasShield && (a.tacticalRole === 'FLANKER' || smokeBlocked) && !isReloading) {
            if (!a.hasFlankTarget || a.flankSearchTimer <= 0 || smokeBlocked) {
              if (a.flankSearchTimer <= 0 || !a.hasFlankTarget) {
                a.flankSearchTimer = smokeBlocked ? 1.4 : 3.2;
                a.hasFlankTarget = this.findFlankOrSmokeBypassPoint(a, aimPos, physics, smokeBlocked, a.flankTargetPos);
                if (a.hasFlankTarget && a.barkCooldown <= 0) {
                  a.barkCooldown = 6.0 + Math.random() * 3.0;
                  this.audio.playSoldierBark('flank', a.position);
                }
              }
            }

            if (a.hasFlankTarget) {
              const fdx = a.flankTargetPos.x - a.position.x;
              const fdz = a.flankTargetPos.z - a.position.z;
              const fDist = Math.hypot(fdx, fdz);
              if (fDist > 1.35) {
                wantsMove = true;
                moveDestX = a.flankTargetPos.x;
                moveDestZ = a.flankTargetPos.z;
                a.repathTimer -= dt;
                if (a.repathTimer <= 0) {
                  a.repathTimer = 0.45;
                  this.nav.computeNextWaypoint(a.position, a.flankTargetPos, a.waypoint, false, a.id);
                }
                const wx = a.waypoint.x - a.position.x;
                const wz = a.waypoint.z - a.position.z;
                const wLen = Math.hypot(wx, wz);
                const flankSpd = a.spec.speed * 1.18;
                if (wLen > 0.2) {
                  physics.resolveCircleMovement(a.position, (wx / wLen) * flankSpd * dt, (wz / wLen) * flankSpd * dt, a.actor.radius);
                  moved = true;
                  moveFast = true;
                } else {
                  physics.resolveCircleMovement(a.position, (fdx / fDist) * flankSpd * dt, (fdz / fDist) * flankSpd * dt, a.actor.radius);
                  moved = true;
                  moveFast = true;
                }
                a.isCrouching = false;
                handledMovement = true;
              } else {
                // Reached flank position! Hold cover node if matched, otherwise open side-angle fire!
                if (a.hasCoverPos && a.coverPos.distanceToSquared(a.flankTargetPos) < 1.5 * 1.5) {
                  a.atCoverNode = true;
                }
                if (smokeBlocked) {
                  // Still blocked by smoke from this angle -> flip flank side and push around!
                  a.flankSide *= -1;
                  a.hasFlankTarget = false;
                  a.flankSearchTimer = 0.25;
                }
              }
            }
          }

          // 3) Cover-seeking for SUPPRESSOR, Patrol Troopers, ground Watchmen, and Reloading soldiers!
          if (!handledMovement) {
            const wantsCover =
              !a.spec.hasShield &&
              this.coverNodes.length > 0 &&
              (isReloading ||
                a.tacticalRole === 'SUPPRESSOR' ||
                a.spec.id === 'trooper' ||
                a.spec.id === 'watchman') &&
              dist > 6.5 &&
              dist < a.spec.engageRange;

            if (wantsCover) {
              if (a.coverSearchTimer <= 0 || (isReloading && !a.hasCoverPos)) {
                a.coverSearchTimer = isReloading ? 0.9 : 1.8;
                const hadCover = a.hasCoverPos;
                a.hasCoverPos = this.findTacticalCover(a, aimPos, a.coverPos);
                if (a.hasCoverPos && !hadCover && a.barkCooldown <= 0) {
                  a.barkCooldown = 5.5 + Math.random() * 3.0;
                  this.audio.playSoldierBark('flank', a.position);
                }
              }
            } else if (!isReloading) {
              a.hasCoverPos = false;
            }

            if (isReloading && a.hasCoverPos) {
              // Sprint into waist-high cover to perform behind-cover reload!
              const cdx = a.coverPos.x - a.position.x;
              const cdz = a.coverPos.z - a.position.z;
              const cDist = Math.hypot(cdx, cdz);
              if (cDist > 0.62) {
                wantsMove = true;
                moveDestX = a.coverPos.x;
                moveDestZ = a.coverPos.z;
                physics.resolveCircleMovement(
                  a.position,
                  (cdx / cDist) * a.spec.speed * 1.05 * dt,
                  (cdz / cDist) * a.spec.speed * 1.05 * dt,
                  a.actor.radius
                );
                moved = true;
                moveFast = cDist > 2.4;
                a.isCrouching = false;
              } else {
                a.atCoverNode = true;
                a.coverPeekState = 'DUCK';
                a.isCrouching = true;
              }
            } else if (!hasLos || dist > idealMax) {
              // Advance via navcat NavMesh toward lastKnownTargetPos (not omniscient wallhack!)
              wantsMove = true;
              moveDestX = aimPos.x;
              moveDestZ = aimPos.z;
              a.isCrouching = false;
              a.repathTimer -= dt;
              if (a.repathTimer <= 0) {
                a.repathTimer = 0.55;
                this.nav.computeNextWaypoint(a.position, aimPos, a.waypoint, false, a.id);
              }
              const wx = a.waypoint.x - a.position.x;
              const wz = a.waypoint.z - a.position.z;
              const wLen = Math.hypot(wx, wz);
              if (wLen <= 0.22 && dist > 2.2) {
                this.invalidateNavCache(a.id);
                a.repathTimer = 0;
                const invD = 1 / Math.max(0.1, dist);
                const fx = dx * invD;
                const fz = dz * invD;
                const px = -fz * a.strafeSign;
                const pz = fx * a.strafeSign;
                let sx = fx * 0.72 + px * 0.69;
                let sz = fz * 0.72 + pz * 0.69;
                const sLen = Math.hypot(sx, sz) || 1;
                sx /= sLen;
                sz /= sLen;
                physics.resolveCircleMovement(a.position, sx * a.spec.speed * dt, sz * a.spec.speed * dt, a.actor.radius);
                moved = true;
                moveFast = a.spec.speed >= 3.2;
              } else if (wLen > 0.2) {
                physics.resolveCircleMovement(
                  a.position,
                  (wx / wLen) * a.spec.speed * dt,
                  (wz / wLen) * a.spec.speed * dt,
                  a.actor.radius
                );
                moved = true;
                moveFast = a.spec.speed >= 3.2;
              }
            } else if (dist < idealMin && target.faction === 'INFECTED') {
              // Backpedal while suppressing charging infected!
              const inv = 1 / Math.max(0.1, dist);
              physics.resolveCircleMovement(
                a.position,
                -dx * inv * a.spec.speed * 0.65 * dt,
                -dz * inv * a.spec.speed * 0.65 * dt,
                a.actor.radius
              );
              moved = true;
              a.isCrouching = false;
            } else if (a.hasCoverPos) {
              // Move into waist-high cover node and run active crouch/peek/behind-cover-reload cycle!
              const cdx = a.coverPos.x - a.position.x;
              const cdz = a.coverPos.z - a.position.z;
              const cDist = Math.hypot(cdx, cdz);
              if (cDist > 0.62) {
                wantsMove = true;
                moveDestX = a.coverPos.x;
                moveDestZ = a.coverPos.z;
                physics.resolveCircleMovement(
                  a.position,
                  (cdx / cDist) * a.spec.speed * 0.96 * dt,
                  (cdz / cDist) * a.spec.speed * 0.96 * dt,
                  a.actor.radius
                );
                moved = true;
                moveFast = cDist > 2.8;
                a.isCrouching = false;
              } else {
                a.atCoverNode = true;
              }
            } else if (a.spec.id === 'shield' && dist > idealMin) {
              // Riot Shield Enforcer steadily advances forward leading its phalanx!
              const inv = 1 / Math.max(0.1, dist);
              physics.resolveCircleMovement(
                a.position,
                (dx * inv) * a.spec.speed * 0.88 * dt,
                (dz * inv) * a.spec.speed * 0.88 * dt,
                a.actor.radius
              );
              moved = true;
              a.isCrouching = false;
            } else if (a.spec.id !== 'shield' && a.wardenOverheatTimer <= 0 && !isReloading) {
              // Tactical lateral strafing between bursts
              const rx = -dz / Math.max(0.1, dist);
              const rz = dx / Math.max(0.1, dist);
              physics.resolveCircleMovement(
                a.position,
                rx * a.strafeSign * a.spec.speed * 0.42 * dt,
                rz * a.strafeSign * a.spec.speed * 0.42 * dt,
                a.actor.radius
              );
              moved = true;
              a.isCrouching = false;
            } else {
              a.isCrouching = isReloading && !a.spec.hasShield;
            }
          }
        }

        // Active Cover Crouch, Corner Peek (1.6-2.4s) & Duck (1.0-1.5s) / Behind-Cover Reload State Machine!
        if (a.atCoverNode && !a.isPerchedSniper) {
          if (a.reloadTimer > 0 || a.wardenOverheatTimer > 0) {
            a.coverPeekState = 'DUCK';
            a.isCrouching = true;
            a.coverPeekTimer = Math.max(a.coverPeekTimer, 0.3);
            activeCoverBlend = 0.9;
            activeCoverPeekDir = 0;
          } else if (throwingGrenade) {
            a.coverPeekState = 'PEEK';
            a.isCrouching = false;
            activeCoverBlend = 0.45;
            activeCoverPeekDir = a.coverPeekSide * 0.5;
          } else {
            a.coverPeekTimer -= dt;
            if (a.coverPeekTimer <= 0) {
              if (a.coverPeekState === 'PEEK') {
                a.coverPeekState = 'DUCK';
                // Suppressors keep tighter duck windows to maintain pinning fire
                a.coverPeekTimer =
                  a.tacticalRole === 'SUPPRESSOR'
                    ? 0.95 + Math.random() * 0.35
                    : 1.0 + Math.random() * 0.5;
              } else {
                a.coverPeekState = 'PEEK';
                a.coverPeekTimer =
                  a.tacticalRole === 'SUPPRESSOR'
                    ? 1.9 + Math.random() * 0.55
                    : 1.6 + Math.random() * 0.8;
                if (Math.random() < 0.35) {
                  a.coverPeekSide *= -1;
                }
              }
            }
            a.isCrouching = a.coverPeekState === 'DUCK';
            activeCoverBlend = a.isCrouching ? 0.9 : 0.65;
            activeCoverPeekDir = a.isCrouching ? 0 : a.coverPeekSide * 0.72;
          }
        } else if (!a.isPerchedSniper && a.reloadTimer > 0 && !moved && !a.spec.hasShield) {
          a.isCrouching = true;
        } else if (!a.atCoverNode) {
          a.isCrouching = false;
        }

        // Fire disciplined bursts ONLY when not ducked behind cover, not throwing a grenade, and LOS is clear!
        const canFireNow =
          hasLos &&
          !throwingGrenade &&
          !(a.atCoverNode && a.isCrouching) &&
          a.fireCooldown <= 0 &&
          a.reloadTimer <= 0 &&
          a.wardenOverheatTimer <= 0;

        if (canFireNow) {
          if (a.mag <= 0) {
            this.triggerBehindCoverReload(a);
          } else if (a.spec.id === 'watchman') {
            const lockDur = a.spec.lockOnTime ?? 0.9;
            if (a.sniperLockTimer <= 0) {
              a.sniperLockTimer = lockDur;
            } else {
              a.sniperLockTimer -= dt;
              if (a.sniperLockTimer <= 0) {
                a.sniperLockTimer = 0;
                this.fireBurstShot(a, target, physics);
              }
            }
          } else if (a.spec.id === 'breacher' && !a.breacherTelegraphed) {
            if (a.breacherTelegraphTimer <= 0) {
              a.breacherTelegraphTimer = 0.28;
              this.audio.playReload(); // Loud shotgun pump-rack telegraph!
            } else {
              a.breacherTelegraphTimer -= dt;
              if (a.breacherTelegraphTimer <= 0) {
                a.breacherTelegraphed = true;
                this.fireBurstShot(a, target, physics);
              }
            }
          } else {
            this.fireBurstShot(a, target, physics);
          }
        } else if (!hasLos || a.isCrouching || throwingGrenade) {
          a.sniperLockTimer = 0;
        }
      } else if (this.factions.purgeBlackboard.alertState === 'SWEEP_ALERT' && !a.isPerchedSniper && !evadingAcid) {
        a.isCrouching = false;
        // Irreversible SWEEP_ALERT: converge onto shared Blackboard LKP, scan 3s, then sweep adjacent 14-22m sectors!
        const lkp = this.factions.purgeBlackboard.lastKnownTargetPos;
        if (a.lastAlertUpdateSec !== this.factions.purgeBlackboard.lastUpdateSec) {
          a.lastAlertUpdateSec = this.factions.purgeBlackboard.lastUpdateSec;
          a.hasCustomSweepTarget = false;
          a.sweepHoldTimer = 0;
          a.repathTimer = 0;
          this.invalidateNavCache(a.id);
        }

        const sweepDest = a.hasCustomSweepTarget ? a.patrolPos : lkp;
        const arriveDist = a.hasCustomSweepTarget ? 3.2 : 7.5;
        const dist = Math.hypot(sweepDest.x - a.position.x, sweepDest.z - a.position.z);

        if (dist > arriveDist) {
          a.sweepHoldTimer = 0;
          if (!doingUnstick && !throwingGrenade) {
            wantsMove = true;
            moveDestX = sweepDest.x;
            moveDestZ = sweepDest.z;
            a.repathTimer -= dt;
            if (a.repathTimer <= 0) {
              a.repathTimer = 0.65;
              this.nav.computeNextWaypoint(a.position, sweepDest, a.waypoint, false, a.id);
            }
            const wx = a.waypoint.x - a.position.x;
            const wz = a.waypoint.z - a.position.z;
            const wLen = Math.hypot(wx, wz);
            if (wLen <= 0.22 && dist > arriveDist + 1.5) {
              this.pickClearSweepPoint(a, physics, lkp, a.patrolPos);
              a.hasCustomSweepTarget = true;
              this.invalidateNavCache(a.id);
              a.repathTimer = 0;
            } else if (wLen > 0.2) {
              physics.resolveCircleMovement(
                a.position,
                (wx / wLen) * a.spec.speed * 0.85 * dt,
                (wz / wLen) * a.spec.speed * 0.85 * dt,
                a.actor.radius
              );
              this.faceDirection(a, wx, wz, dt * 6);
              moved = true;
              moveFast = a.spec.speed >= 3.2;
            }
          }
        } else {
          a.scanPhase += dt;
          const stepCycle = a.scanPhase % 2.4;
          const scanRate = stepCycle < 0.55 ? 0.95 : stepCycle < 1.2 ? 0 : stepCycle < 1.75 ? -0.95 : 0;
          a.yaw += scanRate * dt;
          a.sweepHoldTimer += dt;
          if (a.sweepHoldTimer >= 3.0) {
            a.sweepHoldTimer = 0;
            this.pickClearSweepPoint(a, physics, lkp, a.patrolPos);
            a.hasCustomSweepTarget = true;
            this.invalidateNavCache(a.id);
            a.repathTimer = 0;
          }
        }
      } else if (!a.isPerchedSniper && !evadingAcid) {
        a.isCrouching = false;
        // Active PATROL movement between valid obstacle-free checkpoints (10-18m around homePos biased toward arena lanes)!
        if (a.needsInitialPatrol) {
          a.needsInitialPatrol = false;
          this.pickClearPatrolPoint(a, physics, a.patrolPos);
          a.repathTimer = 0;
        }

        if (a.patrolPauseTimer > 0) {
          a.patrolPauseTimer = Math.max(0, a.patrolPauseTimer - dt);
          a.scanPhase += dt;
          const stepCycle = a.scanPhase % 2.2;
          const scanRate = stepCycle < 0.45 ? 0.85 : stepCycle < 1.1 ? 0 : stepCycle < 1.55 ? -0.85 : 0;
          a.yaw += scanRate * dt;
          if (a.patrolPauseTimer <= 0) {
            this.pickClearPatrolPoint(a, physics, a.patrolPos);
            this.invalidateNavCache(a.id);
            a.repathTimer = 0;
          }
        } else {
          const pDist = Math.hypot(a.patrolPos.x - a.position.x, a.patrolPos.z - a.position.z);
          if (pDist <= 2.0) {
            a.patrolPauseTimer = 1.2 + Math.random() * 1.0;
          } else if (!doingUnstick) {
            wantsMove = true;
            moveDestX = a.patrolPos.x;
            moveDestZ = a.patrolPos.z;
            a.repathTimer -= dt;
            if (a.repathTimer <= 0) {
              a.repathTimer = 0.6;
              this.nav.computeNextWaypoint(a.position, a.patrolPos, a.waypoint, false, a.id);
            }
            const wx = a.waypoint.x - a.position.x;
            const wz = a.waypoint.z - a.position.z;
            const wLen = Math.hypot(wx, wz);
            if (wLen <= 0.22 && pDist > 2.4) {
              this.pickClearPatrolPoint(a, physics, a.patrolPos);
              this.invalidateNavCache(a.id);
              a.repathTimer = 0;
            } else if (wLen > 0.18) {
              physics.resolveCircleMovement(
                a.position,
                (wx / wLen) * a.spec.speed * 0.68 * dt,
                (wz / wLen) * a.spec.speed * 0.68 * dt,
                a.actor.radius
              );
              this.faceDirection(a, wx, wz, dt * 6);
              moved = true;
              moveFast = false;
            }
          }
        }
      } else if (a.isPerchedSniper) {
        a.isCrouching = false;
        // Perimeter Watchman performs deliberate overwatch hold-and-sweep scans across switchyard lanes
        a.scanPhase += dt;
        const cycle = a.scanPhase % 4.8;
        const sectorTarget =
          cycle < 1.6
            ? Math.PI + 0.68
            : cycle < 3.2
            ? Math.PI
            : Math.PI - 0.68;
        let diff = sectorTarget - a.yaw;
        while (diff > Math.PI) diff -= Math.PI * 2;
        while (diff < -Math.PI) diff += Math.PI * 2;
        a.yaw += diff * Math.min(1, dt * 2.8);
        a.sniperLockTimer = 0;
      }

      // O(N) spatial crowd separation so soldiers NEVER clip/stack inside each other's bodies!
      if (!a.isPerchedSniper) {
        this.applyCrowdSeparation(a, i, dt, physics);
      }

      // Grounded trooper stuck-detector (0.6s interval, < 0.20m for 1.2s -> 0.7s lateral sidestep + repick!)
      if (!a.isPerchedSniper) {
        if (wantsMove && !doingUnstick) {
          a.stuckCheckTimer -= dt;
          if (a.stuckCheckTimer <= 0) {
            a.stuckCheckTimer = 0.6;
            const disp = Math.hypot(a.position.x - a.lastCheckX, a.position.z - a.lastCheckZ);
            a.lastCheckX = a.position.x;
            a.lastCheckZ = a.position.z;
            if (disp < 0.2) {
              a.stuckAccum += 0.6;
            } else {
              a.stuckAccum = Math.max(0, a.stuckAccum - 0.6);
            }
            if (a.stuckAccum >= 1.2) {
              a.stuckAccum = 0;
              this.invalidateNavCache(a.id);
              a.repathTimer = 0;
              a.strafeSign *= -1;
              a.flankSide *= -1;

              const uDestX = moveDestX - a.position.x;
              const uDestZ = moveDestZ - a.position.z;
              const uLen = Math.hypot(uDestX, uDestZ);
              const fx = uLen > 0.1 ? uDestX / uLen : a.forward.x;
              const fz = uLen > 0.1 ? uDestZ / uLen : a.forward.z;
              let px = -fz * a.strafeSign;
              let pz = fx * a.strafeSign;
              const probeRad = a.actor.radius + 0.15;
              if (
                this.isCircleBlocked(physics, a.position.x + px * 1.25, a.position.y, a.position.z + pz * 1.25, probeRad, false) &&
                !this.isCircleBlocked(physics, a.position.x - px * 1.25, a.position.y, a.position.z - pz * 1.25, probeRad, false)
              ) {
                a.strafeSign *= -1;
                px = -px;
                pz = -pz;
              }
              let ux = px * 0.92 + fx * 0.39;
              let uz = pz * 0.92 + fz * 0.39;
              const un = Math.hypot(ux, uz) || 1;
              a.unstickDirX = ux / un;
              a.unstickDirZ = uz / un;
              a.unstickTimer = 0.7;

              if (!target) {
                if (this.factions.purgeBlackboard.alertState === 'SWEEP_ALERT') {
                  this.pickClearSweepPoint(a, physics, this.factions.purgeBlackboard.lastKnownTargetPos, a.patrolPos);
                  a.hasCustomSweepTarget = true;
                  a.sweepHoldTimer = 0;
                } else {
                  this.pickClearPatrolPoint(a, physics, a.patrolPos);
                  a.patrolPauseTimer = 0;
                }
              } else {
                a.hasFlankTarget = false;
                a.flankSearchTimer = 0.4;
                if (a.hasCoverPos) {
                  a.hasCoverPos = false;
                  a.coverSearchTimer = 1.5;
                }
              }
            }
          }
        } else if (!wantsMove && !doingUnstick) {
          a.stuckCheckTimer = 0.6;
          a.stuckAccum = 0;
          a.lastCheckX = a.position.x;
          a.lastCheckZ = a.position.z;
        }
      }

      // Smoothly ground troopers on ramps & apply physical -18 m/s² gravity fall when dropping > 1.2m off catwalks/ledges!
      this.stepVerticalGrounding(a, dt, physics);

      // Sync stance-aware hitbox height (ducking behind cover physically drops head & torso behind waist-high barriers!)
      a.actor.height = (a.isCrouching && !a.isPerchedSniper ? 1.18 : 1.78) * a.spec.scale;

      // Decay directional hit-flinch & weapon recoil kick smoothly
      const flinchDecay = Math.max(0, 1 - dt * 12);
      a.hitFlinchPitch *= flinchDecay;
      a.hitFlinchYaw *= flinchDecay;
      a.recoilKick = Math.max(0, a.recoilKick - dt * 6.5);

      // Sync visual transform & drive snappy Mixamo human mocap animations (idle / crouch_idle / walk / run / reload)!
      a.rigged.root.position.copy(a.position);
      a.rigged.root.rotation.y = a.yaw;
      a.forward.set(Math.sin(a.yaw), 0, Math.cos(a.yaw));

      const moveDx = a.position.x - preMoveX;
      const moveDz = a.position.z - preMoveZ;
      const actualSpeed = dt > 1e-4 ? Math.hypot(moveDx, moveDz) / dt : 0;
      const visuallyMoving = moved && actualSpeed > 0.25;
      let targetStrafeYaw = 0;
      let isBackpedaling = false;
      if (visuallyMoving && !a.isPerchedSniper) {
        const invS = 1 / Math.max(0.001, Math.hypot(moveDx, moveDz));
        const mx = moveDx * invS;
        const mz = moveDz * invS;
        const localFwd = mx * a.forward.x + mz * a.forward.z;
        const localLeft = mx * Math.cos(a.yaw) - mz * Math.sin(a.yaw);
        isBackpedaling = localFwd < -0.22;
        targetStrafeYaw = THREE.MathUtils.clamp(
          Math.atan2(isBackpedaling ? -localLeft : localLeft, Math.max(0.3, Math.abs(localFwd))),
          -0.65,
          0.65
        );
      }
      a.isBackpedaling = isBackpedaling;
      a.strafeHipYaw = THREE.MathUtils.lerp(a.strafeHipYaw, targetStrafeYaw, Math.min(1, dt * 10));

      const isReloadOrVent = a.reloadTimer > 0 || a.wardenOverheatTimer > 0;
      const crouchedStance = a.isCrouching && !visuallyMoving && !a.isPerchedSniper;
      const nextAnim = isReloadOrVent
        ? 'reload'
        : !visuallyMoving
        ? crouchedStance
          ? 'crouch_idle'
          : 'idle'
        : isBackpedaling
        ? 'walk'
        : moveFast
        ? 'run'
        : 'walk';

      // Reverse walk action playback cleanly when backpedaling so legs NEVER moonwalk/skate!
      const walkAct = a.rigged.actions.walk;
      if (walkAct) {
        const desiredSign = isBackpedaling ? -1 : 1;
        const targetTs = desiredSign * a.baseWalkTimeScale;
        if (Math.sign(walkAct.timeScale) !== desiredSign) {
          walkAct.timeScale = targetTs;
          const clipDur = walkAct.getClip()?.duration ?? 0;
          if (desiredSign < 0 && clipDur > 0.05 && walkAct.time <= 0.01) {
            walkAct.time = clipDur - 0.02;
          }
        } else {
          walkAct.timeScale = targetTs;
        }
      }
      const runAct = a.rigged.actions.run;
      if (runAct) {
        runAct.timeScale = a.baseRunTimeScale;
      }

      if (isReloadOrVent && a.rigged.actions.reload) {
        const reloadDur = a.wardenOverheatTimer > 0 ? (a.spec.overheatCooldown ?? 2.6) : a.spec.reloadTime;
        const clipDur = Math.max(0.5, a.rigged.actions.reload.getClip()?.duration || 2.2);
        a.rigged.actions.reload.timeScale = clipDur / Math.max(0.8, reloadDur);
      }
      a.rigged.playAction(nextAnim, 0.09);
      a.currentAnim = a.rigged.currentActionName;

      // Stride-matched animation speed (always positive dt passed to mixer; sign lives on walkAct.timeScale)
      let animScale = 1.0;
      if (visuallyMoving && !isReloadOrVent) {
        const refSpd = moveFast && !isBackpedaling ? Math.max(3.6, a.spec.speed) : Math.max(2.2, a.spec.speed * 0.68);
        const baseActionTs = Math.max(0.5, Math.abs(a.rigged.activeAction?.timeScale ?? 1.0));
        const desiredEffective = THREE.MathUtils.clamp(actualSpeed / refSpd, 0.45, 1.25);
        animScale = desiredEffective / baseActionTs;
      }
      if (!a.rigged.root.visible) {
        a.animSkipAccum = Math.min(0.2, a.animSkipAccum + dt * animScale);
        this.updateWatchmanLaser(a, target && liveHasLos ? target : null, physics, timeSec);
        continue;
      }
      const stepAnimDt = dt * animScale + a.animSkipAccum;
      let distSqToPlayer = 0;
      if (hasPlayerPos) {
        const dpx = a.position.x - playerPosX;
        const dpz = a.position.z - playerPosZ;
        distSqToPlayer = dpx * dpx + dpz * dpz;
      }

      // Smart multi-tier animation & IK LOD (staggered per agent to prevent frame-spike synchronization):
      // Mobile:  <16m = 60Hz + Foot IK | 16..30m = 30Hz (skip Foot IK >18m) | >30m = 20Hz (boss/sniper 30Hz)
      // Desktop: <=28m = 60Hz (skip Foot IK >24m) | >28m = 30Hz
      let animStride = 1;
      let allowFootIK = true;
      if (this.isMobileDevice) {
        if (distSqToPlayer > 900) {
          animStride = a.spec.isBoss || a.isPerchedSniper ? 2 : 3;
          allowFootIK = false;
        } else if (distSqToPlayer > 256) {
          animStride = a.spec.isBoss || a.isPerchedSniper ? 1 : 2;
          allowFootIK = distSqToPlayer <= 324; // <= 18m
        }
      } else {
        if (distSqToPlayer > 784) {
          animStride = a.spec.isBoss || a.isPerchedSniper ? 1 : 2;
          allowFootIK = false;
        } else if (distSqToPlayer > 576) {
          allowFootIK = false; // > 24m
        }
      }

      if (animStride > 1 && ((this.animLodFrame + a.animLodPhase) % animStride) !== 0) {
        a.animSkipAccum = Math.min(0.2, stepAnimDt);
        this.updateWatchmanLaser(a, target && liveHasLos ? target : null, physics, timeSec);
        continue;
      }
      a.animSkipAccum = 0;
      a.rigged.mixer.update(Math.min(0.16, stepAnimDt));

      // Unified upper-body aim pitch (full 3D elevation atan2 for elevated catwalk/watchtower snipers!), recoil, cover peek & grenade throw!
      let aimPitch = a.isPerchedSniper ? -0.22 : 0;
      if (target && liveHasLos) {
        const dyAim = target.position.y + target.height * 0.62 - (a.position.y + (a.isCrouching ? 1.08 : 1.48));
        const horizAim = Math.max(1.2, Math.hypot(target.position.x - a.position.x, target.position.z - a.position.z));
        aimPitch = THREE.MathUtils.clamp(Math.atan2(dyAim, horizAim), -0.68, 0.68);
      }

      const groundNow = a.isPerchedSniper ? a.homePos.y : physics.getGroundHeight(a.position.x, a.position.z);
      this._aiLocoPose.strafeHipYaw = a.strafeHipYaw;
      this._aiLocoPose.isAiming = Boolean(target && liveHasLos && !(a.atCoverNode && a.isCrouching) && !throwingGrenade);
      this._aiLocoPose.coverBlend = activeCoverBlend;
      this._aiLocoPose.coverPeekDir = activeCoverPeekDir;
      this._aiLocoPose.grenadeThrowProgress = grenadeThrowProg;
      this._aiLocoPose.airborneBlend = a.isFalling ? THREE.MathUtils.clamp((a.position.y - groundNow) / 1.4, 0.25, 1) : 0;
      this._aiLocoPose.verticalVel = a.verticalVel;
      this._aiLocoPose.hitFlinchPitch = a.hitFlinchPitch;
      this._aiLocoPose.hitFlinchYaw = a.hitFlinchYaw;
      this._aiLocoPose.weaponKickZ = a.recoilKick * 0.032;
      this._aiLocoPose.weaponKickPitch = a.recoilKick * 0.1;
      this._aiLocoPose.offHandIKWeight = isReloadOrVent || a.spec.hasShield || throwingGrenade ? 0 : 1;
      this._aiLocoPose.isReloading = a.reloadTimer > 0 && !a.spec.hasShield;
      this._aiLocoPose.reloadProgress =
        a.reloadTimer > 0 && a.spec.reloadTime > 0.01
          ? THREE.MathUtils.clamp(1 - a.reloadTimer / a.spec.reloadTime, 0, 1)
          : 0;
      this._aiLocoPose.skipFingers = this.isMobileDevice && distSqToPlayer > 196;
      this.assets.applyTacticalAimPose(
        a.rigged,
        aimPitch,
        a.recoilKick * 0.075,
        crouchedStance || (a.isCrouching && isReloadOrVent),
        0,
        this._aiLocoPose
      );

      // Zero-allocation Ground-Contact & Ramp Slope Foot IK for grounded near Purge troopers
      if (!a.isPerchedSniper && !a.isFalling && allowFootIK) {
        if (this._boundGroundHeightPhysics !== physics) {
          this._boundGroundHeightPhysics = physics;
          this._boundGroundHeightFn = (x: number, z: number) => physics.getGroundHeight(x, z);
        }
        if (this._boundGroundHeightFn) {
          this.assets.applyGroundFootIK(a.rigged, this._boundGroundHeightFn, 1, 1, 0.85);
        }
      }

      // Update Watchman 0.25s pre-shot scope glint flash AFTER bone animation (zero persistent red arcade laser!)
      this.updateWatchmanLaser(a, target && liveHasLos ? target : null, physics, timeSec);
    }
  }

  private stepVerticalGrounding(a: HumanAgent, dt: number, physics: PhysicsWorld): void {
    if (a.isPerchedSniper) {
      a.verticalVel = 0;
      a.isFalling = false;
      return;
    }
    const gY = physics.getGroundHeight(a.position.x, a.position.z);
    const dropHeight = a.position.y - gY;
    if (dropHeight > 1.2 || a.isFalling) {
      a.isFalling = true;
      a.verticalVel = Math.max(-24, a.verticalVel - FALL_GRAVITY * dt);
      a.position.y += a.verticalVel * dt;
      if (a.position.y <= gY) {
        a.position.y = gY;
        a.verticalVel = 0;
        a.isFalling = false;
      }
    } else if (gY - a.position.y > 1.2) {
      // Smooth climb/ramp guard without instant upward snapping
      a.position.y = Math.min(gY, a.position.y + Math.max(0.55, dt * 8.5));
      a.verticalVel = 0;
    } else {
      a.position.y = THREE.MathUtils.lerp(a.position.y, gY, Math.min(1, dt * 16));
      a.verticalVel = 0;
    }
  }

  private isLosBlockedBySmoke(
    physics: PhysicsWorld,
    from: THREE.Vector3,
    to: THREE.Vector3,
    targetPos: THREE.Vector3,
    dist: number
  ): boolean {
    if (dist <= 1.5) return false;
    const smokePhys = physics as PhysicsWorld & {
      isSegmentBlockedBySmoke?: (a: THREE.Vector3, b: THREE.Vector3) => boolean;
    };
    if (smokePhys.isSegmentBlockedBySmoke?.(from, to)) {
      return true;
    }
    if (dist > 3.2 && this.factions.isPointInSmokeOrShroud(targetPos)) {
      return true;
    }
    return this.factions.segmentIntersectsSmokeOrShroud(from, to);
  }

  private hashCell(cx: number, cz: number): number {
    return (((cx * 73856093) ^ (cz * 19349663)) & 0x7fffffff) % HUMAN_SPATIAL_BUCKETS;
  }

  private rebuildSpatialGrid(): void {
    this._gridHead.fill(-1);
    const count = Math.min(this.agents.length, HUMAN_MAX_GRID_AGENTS);
    for (let i = 0; i < count; i++) {
      const a = this.agents[i];
      if (!a.alive || a.isPerchedSniper) {
        this._gridNext[i] = -1;
        continue;
      }
      const cx = Math.floor(a.position.x / HUMAN_SPATIAL_CELL);
      const cz = Math.floor(a.position.z / HUMAN_SPATIAL_CELL);
      const h = this.hashCell(cx, cz);
      this._gridNext[i] = this._gridHead[h];
      this._gridHead[h] = i;
    }
  }

  private applyCrowdSeparation(a: HumanAgent, agentIdx: number, dt: number, physics: PhysicsWorld): void {
    if (agentIdx >= HUMAN_MAX_GRID_AGENTS) return;
    const baseCx = Math.floor(a.position.x / HUMAN_SPATIAL_CELL);
    const baseCz = Math.floor(a.position.z / HUMAN_SPATIAL_CELL);
    let pushX = 0;
    let pushZ = 0;

    for (let ox = -1; ox <= 1; ox++) {
      for (let oz = -1; oz <= 1; oz++) {
        let j = this._gridHead[this.hashCell(baseCx + ox, baseCz + oz)];
        while (j >= 0) {
          if (j !== agentIdx) {
            const other = this.agents[j];
            if (other && other.alive && !other.isPerchedSniper && Math.abs(other.position.y - a.position.y) < 1.8) {
              const dx = a.position.x - other.position.x;
              const dz = a.position.z - other.position.z;
              const minSep = a.actor.radius + other.actor.radius + 0.28;
              const dSq = dx * dx + dz * dz;
              if (dSq < minSep * minSep) {
                const d = Math.sqrt(dSq);
                if (d > 0.001) {
                  const overlap = (minSep - d) / minSep;
                  pushX += (dx / d) * overlap;
                  pushZ += (dz / d) * overlap;
                } else {
                  const angle = (agentIdx * 2.39996) % (Math.PI * 2);
                  pushX += Math.cos(angle) * 0.6;
                  pushZ += Math.sin(angle) * 0.6;
                }
              }
            }
          }
          j = this._gridNext[j];
        }
      }
    }

    const pLen = Math.hypot(pushX, pushZ);
    if (pLen > 0.01) {
      const capSpd = Math.min(2.6, pLen * 3.8);
      physics.resolveCircleMovement(
        a.position,
        (pushX / pLen) * capSpd * dt,
        (pushZ / pLen) * capSpd * dt,
        a.actor.radius
      );
    }

    // Hard player-capsule separation so Purge troopers never clip into player torso/camera
    const actors = this.factions.actors;
    for (let k = 0; k < actors.length; k++) {
      const act = actors[k];
      if (!act.alive || act.faction !== 'PLAYER_IMMUNE') continue;
      if (Math.abs(act.position.y - a.position.y) >= 1.85) continue;
      const dx = a.position.x - act.position.x;
      const dz = a.position.z - act.position.z;
      const minSep = a.actor.radius + 0.85;
      const dSq = dx * dx + dz * dz;
      if (dSq < minSep * minSep) {
        const d = Math.sqrt(dSq);
        let nx = 1;
        let nz = 0;
        if (d > 0.001) {
          nx = dx / d;
          nz = dz / d;
        } else {
          const angle = (agentIdx * 2.39996) % (Math.PI * 2);
          nx = Math.cos(angle);
          nz = Math.sin(angle);
        }
        const pen = minSep - d;
        physics.resolveCircleMovement(a.position, nx * pen, nz * pen, a.actor.radius);
      }
      break;
    }
  }

  private findAliveShieldById(id: string): HumanAgent | null {
    for (let i = 0; i < this.agents.length; i++) {
      const ag = this.agents[i];
      if (ag.alive && ag.spec.hasShield && ag.id === id) return ag;
    }
    return null;
  }

  private updateSquadCoordinator(dt: number, physics: PhysicsWorld): void {
    this._squadGrenadeCooldown = Math.max(0, this._squadGrenadeCooldown - dt);

    // Locate alive player actor (zero alloc)
    let playerActor: CombatActor | null = null;
    for (let i = 0; i < this.factions.actors.length; i++) {
      const act = this.factions.actors[i];
      if (act.alive && act.faction === 'PLAYER_IMMUNE') {
        playerActor = act;
        break;
      }
    }

    // Track how long the player camps within 2.8m of the same cover position while Purge is engaged!
    let anyEngagingPlayer = this.factions.purgeBlackboard.alertState === 'SWEEP_ALERT' &&
      this.factions.purgeBlackboard.lastKnownFaction === 'PLAYER_IMMUNE';
    if (!anyEngagingPlayer) {
      for (let i = 0; i < this.agents.length; i++) {
        const a = this.agents[i];
        if (a.alive && a.targetActor && a.targetActor.alive && a.targetActor.faction === 'PLAYER_IMMUNE') {
          anyEngagingPlayer = true;
          break;
        }
      }
    }

    if (playerActor && anyEngagingPlayer) {
      if (!this._playerCampInit) {
        this._playerCampAnchor.copy(playerActor.position);
        this._playerCampInit = true;
        this._playerCampTimer = 0;
      } else {
        const cdx = playerActor.position.x - this._playerCampAnchor.x;
        const cdy = playerActor.position.y - this._playerCampAnchor.y;
        const cdz = playerActor.position.z - this._playerCampAnchor.z;
        if (cdx * cdx + cdy * cdy + cdz * cdz <= 2.8 * 2.8) {
          this._playerCampTimer += dt;
        } else {
          this._playerCampAnchor.copy(playerActor.position);
          this._playerCampTimer = 0;
        }
      }
    } else {
      this._playerCampTimer = Math.max(0, this._playerCampTimer - dt * 2.0);
    }

    // Flush-Out Frag Grenade trigger: player camped > 4.5s & 11s squad-wide cooldown ready!
    if (playerActor && this._playerCampTimer > 4.5 && this._squadGrenadeCooldown <= 0) {
      let bestThrower: HumanAgent | null = null;
      let bestThrowScore = -Infinity;
      for (let i = 0; i < this.agents.length; i++) {
        const a = this.agents[i];
        if (
          !a.alive ||
          a.isPerchedSniper ||
          a.spec.hasShield ||
          a.reloadTimer > 0 ||
          a.staggerTimer > 0 ||
          a.disorientTimer > 0 ||
          a.wardenOverheatTimer > 0 ||
          a.grenadeWindupTimer > 0 ||
          a.hasPendingGrenadeThrow
        ) {
          continue;
        }
        if (a.spec.id !== 'trooper' && a.spec.id !== 'breacher' && a.spec.id !== 'warden') continue;
        const dx = playerActor.position.x - a.position.x;
        const dy = playerActor.position.y - a.position.y;
        const dz = playerActor.position.z - a.position.z;
        if (Math.abs(dy) > 5.0) continue;
        const dist = Math.hypot(dx, dz);
        if (dist < 8.0 || dist > 26.0) continue;

        // Verify thrower isn't facing a solid wall 1.5m directly in front
        const inv = 1 / dist;
        this._eyeFrom.set(a.position.x, a.position.y + 1.55, a.position.z);
        this._shotDir.set(dx * inv, 0.32, dz * inv).normalize();
        const frontClear = physics.raycastStatic(this._eyeFrom, this._shotDir, 2.2);
        if (frontClear < 1.6) continue;

        const score = (a.tacticalRole === 'SUPPRESSOR' ? 12 : 0) + (26 - Math.abs(dist - 15));
        if (score > bestThrowScore) {
          bestThrowScore = score;
          bestThrower = a;
        }
      }

      if (bestThrower) {
        bestThrower.grenadeWindupDuration = 0.45;
        bestThrower.grenadeWindupTimer = 0.45;
        bestThrower.hasPendingGrenadeThrow = true;
        bestThrower.grenadeTargetPos.copy(playerActor.position);
        bestThrower.isCrouching = false;
        bestThrower.coverPeekState = 'PEEK';
        this._squadGrenadeCooldown = 11.0;
        this._playerCampTimer = 0;
        this.audio.playSoldierBark('flank', bestThrower.position);
        bestThrower.barkCooldown = Math.max(bestThrower.barkCooldown, 4.0);
      }
    }

    // 5 Hz Squad Role Assignment (SUPPRESSOR + FLANKER + PHALANX_ESCORT)
    this._squadCoordTimer -= dt;
    if (this._squadCoordTimer > 0) {
      this.squadTactics.playerCampTimer = this._playerCampTimer;
      this.squadTactics.grenadeCooldown = this._squadGrenadeCooldown;
      return;
    }
    this._squadCoordTimer = 0.2;

    this._engagedBuf.length = 0;
    for (let i = 0; i < this.agents.length; i++) {
      const a = this.agents[i];
      if (!a.alive || a.isPerchedSniper) {
        a.tacticalRole = 'NONE';
        a.escortShieldId = null;
        continue;
      }
      const targetingPlayer = Boolean(a.targetActor && a.targetActor.alive && a.targetActor.faction === 'PLAYER_IMMUNE');
      const sweepingPlayer =
        playerActor !== null &&
        this.factions.purgeBlackboard.alertState === 'SWEEP_ALERT' &&
        this.factions.purgeBlackboard.lastKnownFaction === 'PLAYER_IMMUNE' &&
        a.position.distanceToSquared(playerActor.position) < 40 * 40;
      if (targetingPlayer || sweepingPlayer) {
        this._engagedBuf.push(a);
      } else {
        a.tacticalRole = 'NONE';
        a.escortShieldId = null;
      }
    }

    let suppressor: HumanAgent | null = null;
    let flankerCount = 0;
    let phalanxCount = 0;

    if (this._engagedBuf.length >= 2) {
      // 1) Keep current valid SUPPRESSOR if still alive, loaded, unstaggered & not smoke-blinded; otherwise rotate!
      for (let i = 0; i < this._engagedBuf.length; i++) {
        const c = this._engagedBuf[i];
        if (
          c.tacticalRole === 'SUPPRESSOR' &&
          c.reloadTimer <= 0 &&
          c.staggerTimer <= 0 &&
          c.disorientTimer <= 0 &&
          c.wardenOverheatTimer <= 0 &&
          !c.smokeBlockedLos
        ) {
          suppressor = c;
          break;
        }
      }
      if (!suppressor) {
        let bestSupScore = -Infinity;
        for (let i = 0; i < this._engagedBuf.length; i++) {
          const c = this._engagedBuf[i];
          if (c.reloadTimer > 0 || c.staggerTimer > 0 || c.disorientTimer > 0 || c.wardenOverheatTimer > 0) continue;
          let sc = 0;
          if (c.spec.id === 'trooper') sc += 14;
          else if (c.spec.id === 'warden') sc += 16;
          else if (c.spec.hasShield) sc += 10;
          if (c.hasCoverPos) sc += 8;
          if (c.hasTargetLos && !c.smokeBlockedLos) sc += 12;
          if (c.mag >= Math.ceil(c.spec.magSize * 0.35)) sc += 5;
          if (sc > bestSupScore) {
            bestSupScore = sc;
            suppressor = c;
          }
        }
      }

      if (suppressor) {
        suppressor.tacticalRole = 'SUPPRESSOR';
        suppressor.escortShieldId = null;
        suppressor.hasFlankTarget = false;
      }

      // 2) Assign nearby riflemen behind alive, non-staggered Riot Shield Enforcers as PHALANX_ESCORT
      for (let i = 0; i < this._engagedBuf.length; i++) {
        const shield = this._engagedBuf[i];
        if (!shield.spec.hasShield || shield.shieldStaggerTimer > 0) continue;
        let escortsForShield = 0;
        for (let j = 0; j < this._engagedBuf.length; j++) {
          const mate = this._engagedBuf[j];
          if (mate === shield || mate === suppressor || mate.spec.hasShield || mate.spec.isBoss) continue;
          if (escortsForShield >= 1 && this._engagedBuf.length <= 3) break;
          if (escortsForShield >= 2) break;
          const dSq = mate.position.distanceToSquared(shield.position);
          if (dSq <= 14 * 14) {
            mate.tacticalRole = 'PHALANX_ESCORT';
            mate.escortShieldId = shield.id;
            mate.flankSide = escortsForShield === 0 ? 1 : -1;
            mate.hasFlankTarget = false;
            escortsForShield++;
            phalanxCount++;
          }
        }
      }

      // 3) Assign remaining engaged non-shield troopers as alternating-side FLANKERs!
      for (let i = 0; i < this._engagedBuf.length; i++) {
        const c = this._engagedBuf[i];
        if (c === suppressor || c.tacticalRole === 'PHALANX_ESCORT') continue;
        if (c.spec.hasShield) {
          c.tacticalRole = 'SUPPRESSOR';
          c.escortShieldId = null;
        } else {
          c.tacticalRole = 'FLANKER';
          c.escortShieldId = null;
          c.flankSide = flankerCount % 2 === 0 ? 1 : -1;
          flankerCount++;
        }
      }
    } else if (this._engagedBuf.length === 1) {
      this._engagedBuf[0].tacticalRole = 'NONE';
      this._engagedBuf[0].escortShieldId = null;
    }

    this.squadTactics.suppressorId = suppressor ? suppressor.id : null;
    this.squadTactics.flankerCount = flankerCount;
    this.squadTactics.phalanxCount = phalanxCount;
    this.squadTactics.playerCampTimer = this._playerCampTimer;
    this.squadTactics.grenadeCooldown = this._squadGrenadeCooldown;
  }

  private launchFlushGrenade(a: HumanAgent): void {
    this._grenadeOrigin.set(
      a.position.x + a.forward.x * 0.44,
      a.position.y + 1.54 * a.spec.scale,
      a.position.z + a.forward.z * 0.44
    );
    const dx = a.grenadeTargetPos.x - this._grenadeOrigin.x;
    const dy = a.grenadeTargetPos.y + 0.15 - this._grenadeOrigin.y;
    const dz = a.grenadeTargetPos.z - this._grenadeOrigin.z;
    const horizDist = Math.max(2.0, Math.hypot(dx, dz));
    const flightT = THREE.MathUtils.clamp(horizDist / 13.5, 0.72, 1.48);
    const vx = dx / flightT;
    const vz = dz / flightT;
    const vy = THREE.MathUtils.clamp(
      (dy + 0.5 * ENEMY_GRENADE_GRAVITY * flightT * flightT) / flightT,
      3.8,
      11.5
    );
    this._grenadeVel.set(vx, vy, vz);
    this.onEnemyThrowGrenade?.(this._grenadeOrigin, this._grenadeVel, 2.8);
  }

  private triggerBehindCoverReload(a: HumanAgent): void {
    if (a.reloadTimer > 0) return;
    a.mag = 0;
    a.reloadTimer = a.spec.reloadTime;
    a.fireCooldown = a.spec.reloadTime;
    a.breacherTelegraphed = false;
    a.sniperLockTimer = 0;
    if (a.atCoverNode) {
      a.coverPeekState = 'DUCK';
      a.isCrouching = true;
    }
    if (a.tacticalRole === 'SUPPRESSOR') {
      this._squadCoordTimer = 0; // Rotate suppressor role immediately while this trooper reloads!
    }
    this.audio.playSoldierBark('reload', a.position);
  }

  private findFlankOrSmokeBypassPoint(
    a: HumanAgent,
    threatPos: THREE.Vector3,
    physics: PhysicsWorld,
    avoidSmoke: boolean,
    outPos: THREE.Vector3
  ): boolean {
    const toSelfX = a.position.x - threatPos.x;
    const toSelfZ = a.position.z - threatPos.z;
    const curDist = Math.hypot(toSelfX, toSelfZ);
    const baseAng = curDist > 0.5 ? Math.atan2(toSelfZ, toSelfX) : Math.random() * Math.PI * 2;
    const flankSweep = avoidSmoke ? 1.32 : 0.95; // ~75° around smoke, ~55° tactical side-flank
    const desiredAng = baseAng + a.flankSide * flankSweep;
    const dirX = Math.cos(desiredAng);
    const dirZ = Math.sin(desiredAng);

    // 1. Prefer an unoccupied waist-high cover node along the player's lateral flank!
    let bestScore = -Infinity;
    let foundCover = false;
    let chosenNormalX = 0;
    let chosenNormalZ = 1;

    for (let i = 0; i < this.coverNodes.length; i++) {
      const node = this.coverNodes[i];
      if (!node.isWaistHigh) continue;
      if (Math.abs(node.position.y - a.position.y) > 2.2) continue;

      const ntx = node.position.x - threatPos.x;
      const ntz = node.position.z - threatPos.z;
      const ntDist = Math.hypot(ntx, ntz);
      if (ntDist < 7.5 || ntDist > Math.min(26, a.spec.engageRange * 0.85)) continue;

      const flankAlign = (ntx / ntDist) * dirX + (ntz / ntDist) * dirZ;
      if (flankAlign < 0.28) continue;

      const stepDistSq =
        (node.position.x - a.position.x) * (node.position.x - a.position.x) +
        (node.position.z - a.position.z) * (node.position.z - a.position.z);
      if (stepDistSq > 26 * 26 || stepDistSq < 2.2 * 2.2) continue;

      if (this.isPointNearAcid(node.position.x, node.position.y, node.position.z)) continue;

      // Verify sightline from candidate flank node to threat is NOT smoke-blocked!
      this._eyeFrom.set(node.position.x, node.position.y + 1.55, node.position.z);
      this._eyeTo.set(threatPos.x, threatPos.y + 1.25, threatPos.z);
      if (this.isLosBlockedBySmoke(physics, this._eyeFrom, this._eyeTo, threatPos, ntDist)) continue;

      let occupied = false;
      for (let j = 0; j < this.agents.length; j++) {
        const other = this.agents[j];
        if (other === a || !other.alive) continue;
        const odx = other.position.x - node.position.x;
        const odz = other.position.z - node.position.z;
        if (odx * odx + odz * odz < 2.25) {
          occupied = true;
          break;
        }
      }
      if (occupied) continue;

      const dotThreat = (-ntx / ntDist) * node.normal.x + (-ntz / ntDist) * node.normal.z;
      if (dotThreat >= -0.1) continue;

      const score = flankAlign * 16 + -dotThreat * 8 - Math.sqrt(stepDistSq) * 0.55;
      if (score > bestScore) {
        bestScore = score;
        outPos.copy(node.position);
        chosenNormalX = node.normal.x;
        chosenNormalZ = node.normal.z;
        foundCover = true;
      }
    }

    if (foundCover) {
      a.coverPos.copy(outPos);
      a.hasCoverPos = true;
      a.coverNormalX = chosenNormalX;
      a.coverNormalZ = chosenNormalZ;
      return true;
    }

    // 2. Fallback: obstacle-free open flank position on lateral arc around threat/smoke!
    const bnd = physics.getBounds();
    const minX = bnd.minX + 3.0;
    const maxX = bnd.maxX - 3.0;
    const minZ = bnd.minZ + 3.0;
    const maxZ = bnd.maxZ - 3.0;
    const rad = a.actor.radius + 0.3;

    for (let tries = 0; tries < 6; tries++) {
      const ang = desiredAng + (tries - 2.5) * 0.24 * a.flankSide;
      const rDist = THREE.MathUtils.clamp(
        (a.spec.id === 'breacher' ? 7.5 : 12.5) + (tries % 3) * 2.4,
        7.0,
        20.0
      );
      const rx = THREE.MathUtils.clamp(threatPos.x + Math.cos(ang) * rDist, minX, maxX);
      const rz = THREE.MathUtils.clamp(threatPos.z + Math.sin(ang) * rDist, minZ, maxZ);
      const gy = physics.getGroundHeight(rx, rz);
      if (Math.abs(gy - a.position.y) > 2.4) continue;
      if (this.isPointNearAcid(rx, gy, rz)) continue;
      if (this.isCircleBlocked(physics, rx, gy, rz, rad, false)) continue;

      this._eyeFrom.set(rx, gy + 1.55, rz);
      this._eyeTo.set(threatPos.x, threatPos.y + 1.25, threatPos.z);
      if (avoidSmoke && this.isLosBlockedBySmoke(physics, this._eyeFrom, this._eyeTo, threatPos, rDist)) {
        continue;
      }
      outPos.set(rx, gy, rz);
      return true;
    }

    return false;
  }

  /**
   * Alerts non-perched idle/patrolling Purge Corps troopers to sweep toward `pos`
   * via Squad Blackboard + fresh obstacle-free sweep waypoints (used by AIDirector for late-wave anti-stall).
   */
  public nudgeAllToward(pos: THREE.Vector3): void {
    const nowSec = this._lastTimeSec > 0 ? this._lastTimeSec : performance.now() / 1000;
    this.factions.reportPurgeAlert(pos, 'PLAYER_IMMUNE', nowSec, false);
    const physics = this._physics;

    for (let i = 0; i < this.agents.length; i++) {
      const a = this.agents[i];
      if (!a.alive || a.isPerchedSniper) continue;
      if (a.targetActor && a.targetActor.alive && a.hasTargetLos) continue;

      a.lastAlertUpdateSec = this.factions.purgeBlackboard.lastUpdateSec;
      a.patrolPauseTimer = 0;
      a.sweepHoldTimer = 0;
      a.needsInitialPatrol = false;
      a.stuckAccum = 0;

      if (physics) {
        const bnd = physics.getBounds();
        const minX = bnd.minX + 3.0;
        const maxX = bnd.maxX - 3.0;
        const minZ = bnd.minZ + 3.0;
        const maxZ = bnd.maxZ - 3.0;
        let bestX = THREE.MathUtils.clamp(pos.x, minX, maxX);
        let bestZ = THREE.MathUtils.clamp(pos.z, minZ, maxZ);
        let bestY = physics.getGroundHeight(bestX, bestZ);
        const rad = a.actor.radius + 0.35;
        for (let tries = 0; tries < 6; tries++) {
          const ang = i * 1.15 + tries * 1.05 + Math.random() * 0.4;
          const r = 2.0 + Math.random() * 3.5;
          const cx = THREE.MathUtils.clamp(pos.x + Math.cos(ang) * r, minX, maxX);
          const cz = THREE.MathUtils.clamp(pos.z + Math.sin(ang) * r, minZ, maxZ);
          const cy = physics.getGroundHeight(cx, cz);
          if (!this.isCircleBlocked(physics, cx, cy, cz, rad, false)) {
            bestX = cx;
            bestY = cy;
            bestZ = cz;
            break;
          }
        }
        a.patrolPos.set(bestX, bestY, bestZ);
      } else {
        a.patrolPos.set(pos.x, pos.y, pos.z);
      }

      a.hasCustomSweepTarget = true;
      this.invalidateNavCache(a.id);
      a.repathTimer = 0;
    }
  }

  private pickClearPatrolPoint(a: HumanAgent, physics: PhysicsWorld, outPos: THREE.Vector3): boolean {
    const bnd = physics.getBounds();
    const minX = bnd.minX + 3.0;
    const maxX = bnd.maxX - 3.0;
    const minZ = bnd.minZ + 3.0;
    const maxZ = bnd.maxZ - 3.0;
    const centerX = (bnd.minX + bnd.maxX) * 0.5;
    const centerZ = (bnd.minZ + bnd.maxZ) * 0.5;
    const rad = a.actor.radius + 0.35;
    const elevated = a.homePos.y > 2.0;

    // Anchor around homePos biased 30% toward arena center lanes so patrols stay visible and active
    const anchorX = elevated ? a.homePos.x : THREE.MathUtils.lerp(a.homePos.x, centerX, 0.3);
    const anchorZ = elevated ? a.homePos.z : THREE.MathUtils.lerp(a.homePos.z, centerZ, 0.3);

    for (let tries = 0; tries < 10; tries++) {
      let rx: number;
      let rz: number;
      if (elevated && tries < 6) {
        // Patrol cleanly along elevated catwalk span
        const dirSign = Math.random() > 0.5 ? 1 : -1;
        rx = THREE.MathUtils.clamp(anchorX + dirSign * (10.0 + Math.random() * 8.0), minX, maxX);
        rz = THREE.MathUtils.clamp(anchorZ + (Math.random() - 0.5) * 3.6, minZ, maxZ);
      } else {
        const ang = Math.random() * Math.PI * 2;
        const dist = 10.0 + Math.random() * 8.0;
        rx = THREE.MathUtils.clamp(anchorX + Math.cos(ang) * dist, minX, maxX);
        rz = THREE.MathUtils.clamp(anchorZ + Math.sin(ang) * dist, minZ, maxZ);
      }

      const dSq = (rx - a.position.x) * (rx - a.position.x) + (rz - a.position.z) * (rz - a.position.z);
      if (tries < 7 && dSq < 25.0) continue;

      const gy = physics.getGroundHeight(rx, rz);
      if (elevated && tries < 5 && Math.abs(gy - a.homePos.y) > 1.5) continue;
      if (this.isPointNearAcid(rx, gy, rz)) continue;
      if (!this.isCircleBlocked(physics, rx, gy, rz, rad, false)) {
        outPos.set(rx, gy, rz);
        return true;
      }
    }

    // Fallback: return toward homePos or clamped arena lane
    const fx = THREE.MathUtils.clamp(anchorX, minX, maxX);
    const fz = THREE.MathUtils.clamp(anchorZ, minZ, maxZ);
    outPos.set(fx, physics.getGroundHeight(fx, fz), fz);
    return false;
  }

  private pickClearSweepPoint(
    a: HumanAgent,
    physics: PhysicsWorld,
    lkp: THREE.Vector3,
    outPos: THREE.Vector3
  ): boolean {
    const bnd = physics.getBounds();
    const minX = bnd.minX + 3.0;
    const maxX = bnd.maxX - 3.0;
    const minZ = bnd.minZ + 3.0;
    const maxZ = bnd.maxZ - 3.0;
    const centerX = (bnd.minX + bnd.maxX) * 0.5;
    const centerZ = (bnd.minZ + bnd.maxZ) * 0.5;
    const rad = a.actor.radius + 0.35;

    // Blend LKP with arena center so squads actively sweep adjacent lanes instead of spinning in place
    const baseX = THREE.MathUtils.lerp(lkp.x, centerX, 0.25);
    const baseZ = THREE.MathUtils.lerp(lkp.z, centerZ, 0.25);

    for (let tries = 0; tries < 10; tries++) {
      const ang = Math.random() * Math.PI * 2;
      const dist = 14.0 + Math.random() * 8.0;
      const rx = THREE.MathUtils.clamp(baseX + Math.cos(ang) * dist, minX, maxX);
      const rz = THREE.MathUtils.clamp(baseZ + Math.sin(ang) * dist, minZ, maxZ);
      const dSq = (rx - a.position.x) * (rx - a.position.x) + (rz - a.position.z) * (rz - a.position.z);
      if (tries < 7 && dSq < 36.0) continue;

      const gy = physics.getGroundHeight(rx, rz);
      if (this.isPointNearAcid(rx, gy, rz)) continue;
      if (!this.isCircleBlocked(physics, rx, gy, rz, rad, false)) {
        outPos.set(rx, gy, rz);
        return true;
      }
    }

    const fx = THREE.MathUtils.clamp(centerX, minX, maxX);
    const fz = THREE.MathUtils.clamp(centerZ, minZ, maxZ);
    outPos.set(fx, physics.getGroundHeight(fx, fz), fz);
    return false;
  }

  private isPointNearAcid(x: number, y: number, z: number): boolean {
    for (let p = 0; p < this.vfx.acidPools.length; p++) {
      const pool = this.vfx.acidPools[p];
      if (!pool.active) continue;
      if (Math.abs(y - pool.pos.y) > 1.85) continue;
      const dx = x - pool.pos.x;
      const dz = z - pool.pos.z;
      const r = pool.radius + 1.0;
      if (dx * dx + dz * dz < r * r) return true;
    }
    return false;
  }

  private isCircleBlocked(
    physics: PhysicsWorld,
    x: number,
    y: number,
    z: number,
    radius: number,
    ignoreWaistHigh = false
  ): boolean {
    return physics.isCircleBlocked(x, y, z, radius, ignoreWaistHigh);
  }

  private invalidateNavCache(actorKey: string): void {
    this.nav.invalidateActorCache(actorKey);
  }

  private updateWatchmanLaser(
    a: HumanAgent,
    target: CombatActor | null,
    physics: PhysicsWorld,
    _timeSec: number
  ): void {
    if (!a.laserLine) return;

    // Never display a persistent arcade red laser line!
    // Show ONLY a brief subtle 0.25s optical scope glint flash right before a Watchman shot fires!
    const showGlint =
      a.alive &&
      a.disorientTimer <= 0 &&
      target !== null &&
      a.hasTargetLos &&
      !a.smokeBlockedLos &&
      a.sniperLockTimer > 0 &&
      a.sniperLockTimer <= 0.25;

    if (!showGlint || !target) {
      a.laserLine.visible = false;
      return;
    }

    if (a.muzzleObj) {
      a.muzzleObj.updateWorldMatrix(true, false);
      a.muzzleObj.getWorldPosition(this._muzzle);
    } else {
      this._muzzle.set(
        a.position.x + a.forward.x * 0.52,
        a.position.y + 1.50,
        a.position.z + a.forward.z * 0.52
      );
    }

    this._eyeTo.set(target.position.x, target.position.y + target.height * 0.68, target.position.z);
    this._shotDir.subVectors(this._eyeTo, this._muzzle);
    const dist = Math.max(0.2, this._shotDir.length());
    this._shotDir.divideScalar(dist);

    // Double-check smoke cloud & wall occlusion so sniper glint drops immediately in smoke!
    if (this.isLosBlockedBySmoke(physics, this._muzzle, this._eyeTo, target.position, dist)) {
      a.laserLine.visible = false;
      a.sniperLockTimer = 0;
      a.smokeBlockedLos = true;
      return;
    }

    const wallDist = physics.raycastStatic(this._muzzle, this._shotDir, Math.min(72, dist));
    if (wallDist < dist - 0.85) {
      a.laserLine.visible = false;
      return;
    }

    // Subtle compact optical glint flash at sniper optic aimed toward target (NOT a full-arena red beam!)
    const glintProgress = 1 - THREE.MathUtils.clamp(a.sniperLockTimer / 0.25, 0, 1);
    const flashEnv = Math.sin(glintProgress * Math.PI);
    const glintLen = 0.28 + flashEnv * 0.34;
    const glintWidth = 1.6 + flashEnv * 1.8;

    this._laserEnd.copy(this._muzzle).addScaledVector(this._shotDir, glintLen);
    a.laserLine.visible = true;
    a.laserLine.position.copy(this._muzzle);
    a.laserLine.lookAt(this._laserEnd);
    a.laserLine.scale.set(glintWidth, glintWidth, glintLen);

    const mat = a.laserLine.material as THREE.MeshBasicMaterial;
    mat.opacity = 0.22 + flashEnv * 0.58;
    mat.color.setHex(flashEnv > 0.6 ? 0xfff4d6 : 0xffcf78);
  }

  private findTacticalCover(a: HumanAgent, threatPos: THREE.Vector3, outPos: THREE.Vector3): boolean {
    let bestScore = -Infinity;
    let found = false;
    let bestNormalX = 0;
    let bestNormalZ = 1;

    for (let i = 0; i < this.coverNodes.length; i++) {
      const node = this.coverNodes[i];
      if (!node.isWaistHigh) continue;
      if (Math.abs(node.position.y - a.position.y) > 2.0) continue;

      const dx = node.position.x - a.position.x;
      const dz = node.position.z - a.position.z;
      const distSq = dx * dx + dz * dz;
      if (distSq > 16 * 16) continue;

      // Avoid cover nodes inside active acid pools on the same elevation tier
      let acidBad = false;
      for (let p = 0; p < this.vfx.acidPools.length; p++) {
        const pool = this.vfx.acidPools[p];
        if (!pool.active) continue;
        if (Math.abs(node.position.y - pool.pos.y) > 1.85) continue;
        const adx = node.position.x - pool.pos.x;
        const adz = node.position.z - pool.pos.z;
        if (adx * adx + adz * adz < (pool.radius + 1.2) * (pool.radius + 1.2)) {
          acidBad = true;
          break;
        }
      }
      if (acidBad) continue;

      // Avoid stacking onto another living Purge trooper's cover spot
      let occupied = false;
      for (let j = 0; j < this.agents.length; j++) {
        const other = this.agents[j];
        if (other === a || !other.alive) continue;
        const odx = other.position.x - node.position.x;
        const odz = other.position.z - node.position.z;
        if (odx * odx + odz * odz < 2.25) {
          occupied = true;
          break;
        }
      }
      if (occupied) continue;

      // Stand on the side facing AWAY from the threat so the waist-high barrier sits between trooper & threat!
      const tx = threatPos.x - node.position.x;
      const tz = threatPos.z - node.position.z;
      const tLen = Math.hypot(tx, tz);
      if (tLen < 6.5 || tLen > a.spec.engageRange * 0.9) continue;

      const dot = (tx / tLen) * node.normal.x + (tz / tLen) * node.normal.z;
      // Cover node normal points away from cover face; negative dot means node sits behind barrier from threat
      const shieldBonus = -dot * 12;
      const score = shieldBonus - Math.sqrt(distSq) * 0.85;
      if (score > bestScore && dot < -0.15) {
        bestScore = score;
        outPos.copy(node.position);
        bestNormalX = node.normal.x;
        bestNormalZ = node.normal.z;
        found = true;
      }
    }
    if (found) {
      a.coverNormalX = bestNormalX;
      a.coverNormalZ = bestNormalZ;
    }
    return found;
  }

  private runPerception(
    a: HumanAgent,
    physics: PhysicsWorld,
    timeSec: number,
    playerSymbiosisRangeMult: number,
    bioScannerThroughCover: boolean,
    playerScannerLockDelayMult: number
  ): void {
    if (a.disorientTimer > 0) {
      a.hasTargetLos = false;
      a.smokeBlockedLos = false;
      return;
    }

    let bestTarget: CombatActor | null = null;
    let bestScore = -1;
    let scannerDetectedPlayer: CombatActor | null = null;

    this._eyeFrom.set(a.position.x, a.position.y + (a.isCrouching ? 1.15 : 1.58), a.position.z);

    // Order perception checks strictly cheapest -> most expensive: squared distance -> FOV dot -> smoke -> BVH raycast
    for (let i = 0; i < this.factions.actors.length; i++) {
      const cand = this.factions.actors[i];
      if (!cand.alive || !this.factions.areHostile('PURGE_CORPS', cand.faction)) continue;

      const effRange =
        cand.faction === 'PLAYER_IMMUNE'
          ? a.spec.sightRange * playerSymbiosisRangeMult
          : a.spec.sightRange;
      const dx = cand.position.x - a.position.x;
      const dz = cand.position.z - a.position.z;
      const dSq = dx * dx + dz * dz;
      if (dSq > effRange * effRange) continue;

      const dist = Math.sqrt(dSq);
      // When in SWEEP_ALERT or within 12m, 360° combat awareness; in PATROL respect FOV cone
      if (this.factions.purgeBlackboard.alertState === 'PATROL' && dist > 12) {
        const dot = (dx / dist) * a.forward.x + (dz / dist) * a.forward.z;
        if (dot < a.spec.fovCos) continue;
      }

      this._eyeTo.set(cand.position.x, cand.position.y + Math.min(1.35, cand.height * 0.72), cand.position.z);

      // Tactical smoke clouds (PhysicsWorld + FactionMatrix) genuinely break Purge Corps & Watchman visual LOS!
      const inSmoke = this.isLosBlockedBySmoke(physics, this._eyeFrom, this._eyeTo, cand.position, dist);
      const visualLos = !inSmoke && physics.hasLineOfSight(this._eyeFrom, this._eyeTo);

      if (!visualLos) {
        // Symbiosis Surge (>=60% Antigen): Purge bio-scanners detect the player THROUGH COVER within reduced scanner radius!
        if (cand.faction === 'PLAYER_IMMUNE' && bioScannerThroughCover && !inSmoke) {
          const scannerRadius = Math.min(24, a.spec.sightRange * 0.55 * playerSymbiosisRangeMult);
          if (dist <= scannerRadius) {
            scannerDetectedPlayer = cand;
          }
        }
        continue;
      }

      // Leo "Ghost" delayed bio-scanner lock-on when Purge Corps is still in PATROL at range
      if (
        cand.faction === 'PLAYER_IMMUNE' &&
        this.factions.purgeBlackboard.alertState === 'PATROL' &&
        playerScannerLockDelayMult > 1.05 &&
        dist > 9.5
      ) {
        a.scannerAccum += 0.2;
        if (a.scannerAccum < 0.28 * playerScannerLockDelayMult) {
          continue;
        }
      }

      // Prioritize imminent charging infected or exposed targets cleanly!
      let priority = 100 - dist;
      if (cand.isBoss) priority += 26;
      if (cand.faction === 'INFECTED' && dist < 18) priority += 22;
      if (priority > bestScore) {
        bestScore = priority;
        bestTarget = cand;
      }
    }

    // Re-evaluate LOS to current target so losLostTimer & smoke-bypass trigger accurately
    if (a.targetActor && a.targetActor.alive) {
      if (bestTarget === a.targetActor) {
        a.hasTargetLos = true;
        a.smokeBlockedLos = false;
      } else {
        const tdx = a.targetActor.position.x - a.position.x;
        const tdz = a.targetActor.position.z - a.position.z;
        const tDist = Math.hypot(tdx, tdz);
        this._eyeTo.set(
          a.targetActor.position.x,
          a.targetActor.position.y + Math.min(1.35, a.targetActor.height * 0.72),
          a.targetActor.position.z
        );
        const smokeBlocked = this.isLosBlockedBySmoke(physics, this._eyeFrom, this._eyeTo, a.targetActor.position, tDist);
        a.smokeBlockedLos = smokeBlocked;
        if (smokeBlocked) {
          a.hasTargetLos = false;
          a.sniperLockTimer = 0;
        } else {
          a.hasTargetLos =
            tDist <= a.spec.sightRange * (a.targetActor.faction === 'PLAYER_IMMUNE' ? playerSymbiosisRangeMult : 1.0) &&
            physics.hasLineOfSight(this._eyeFrom, this._eyeTo);
        }
      }
    } else {
      a.hasTargetLos = false;
      a.smokeBlockedLos = false;
    }

    if (bestTarget) {
      const prevTarget = a.targetActor;
      const switchedFaction = !prevTarget || !prevTarget.alive || prevTarget.faction !== bestTarget.faction;
      a.targetActor = bestTarget;
      a.hasTargetLos = true;
      a.smokeBlockedLos = false;
      a.losLostTimer = 0;
      a.scannerAccum = 0;
      a.lastKnownTargetPos.copy(bestTarget.position);
      if (switchedFaction || a.barkCooldown <= 0) {
        a.barkCooldown = 5.0 + Math.random() * 3.0;
        if (bestTarget.faction === 'PLAYER_IMMUNE') {
          this.audio.playSoldierBark(a.spec.id === 'warden' ? 'warden_taunt' : 'spot_player', a.position);
        } else if (bestTarget.faction === 'INFECTED') {
          this.audio.playSoldierBark('spot_infected', a.position);
        }
      }
      this.factions.reportPurgeAlert(
        bestTarget.position,
        bestTarget.faction,
        timeSec,
        bestTarget.faction === 'PLAYER_IMMUNE'
      );
      return;
    }

    // Through-cover Symbiosis Surge bio-scanner ping (delayed by Leo's scannerLockDelayMult!)
    if (scannerDetectedPlayer) {
      a.scannerAccum += 0.2 / Math.max(0.5, playerScannerLockDelayMult);
      if (a.scannerAccum >= 0.45) {
        a.scannerAccum = 0;
        a.lastKnownTargetPos.copy(scannerDetectedPlayer.position);
        if (a.barkCooldown <= 0) {
          a.barkCooldown = 4.5 + Math.random() * 2.5;
          this.audio.playSoldierBark(a.spec.id === 'warden' ? 'warden_taunt' : 'spot_player', a.position);
        }
        this.factions.reportPurgeAlert(scannerDetectedPlayer.position, 'PLAYER_IMMUNE', timeSec, true);
      }
      return;
    } else {
      a.scannerAccum = Math.max(0, a.scannerAccum - 0.1);
    }

    // Check acoustic stimuli (flares or unsuppressed gunfire alert squad to LKP!)
    const stim = this.factions.findLoudestStimulus(a.position, 1.0, false);
    if (stim && stim.sourceFaction !== 'PURGE_CORPS') {
      this.factions.reportPurgeAlert(stim.origin, stim.sourceFaction, timeSec, false);
    }
  }

  private fireBurstShot(a: HumanAgent, target: CombatActor, physics: PhysicsWorld): void {
    // Guard against negative mag: immediately enter behind-cover reload at mag <= 0!
    if (a.mag <= 0) {
      this.triggerBehindCoverReload(a);
      return;
    }

    if (a.muzzleObj) {
      a.muzzleObj.updateWorldMatrix(true, false);
      a.muzzleObj.getWorldPosition(this._muzzle);
    } else {
      this._muzzle.set(
        a.position.x + a.forward.x * 0.65,
        a.position.y + (a.isCrouching ? 1.08 : 1.44),
        a.position.z + a.forward.z * 0.65
      );
    }
    this._eyeTo.set(target.position.x, target.position.y + target.height * 0.62, target.position.z);
    this._shotDir.subVectors(this._eyeTo, this._muzzle);
    const dist = Math.max(0.2, this._shotDir.length());
    this._shotDir.divideScalar(dist);

    // Final smoke-cloud LOS gate before firing so soldiers NEVER laser-beam through freshly deployed smoke!
    if (this.isLosBlockedBySmoke(physics, this._muzzle, this._eyeTo, target.position, dist)) {
      a.hasTargetLos = false;
      a.smokeBlockedLos = true;
      a.sniperLockTimer = 0;
      return;
    }

    // Full 3D Friendly-Fire Cone Guard: NEVER shoot through teammates in front (while allowing elevated catwalk snipers to shoot cleanly OVER ground teammates!)
    for (let ti = 0; ti < this.agents.length; ti++) {
      const mate = this.agents[ti];
      if (!mate.alive || mate === a) continue;
      const mateCenterY = mate.position.y + mate.actor.height * 0.52;
      const mdx = mate.position.x - this._muzzle.x;
      const mdy = mateCenterY - this._muzzle.y;
      const mdz = mate.position.z - this._muzzle.z;
      const proj = mdx * this._shotDir.x + mdy * this._shotDir.y + mdz * this._shotDir.z;
      if (proj > 0.3 && proj < dist - 0.45) {
        const rayX = this._muzzle.x + this._shotDir.x * proj;
        const rayY = this._muzzle.y + this._shotDir.y * proj;
        const rayZ = this._muzzle.z + this._shotDir.z * proj;
        const horizDx = rayX - mate.position.x;
        const horizDz = rayZ - mate.position.z;
        const clearR = mate.actor.radius + 0.22;
        const vertOverlap = rayY >= mate.position.y - 0.12 && rayY <= mate.position.y + mate.actor.height + 0.16;
        if (vertOverlap && horizDx * horizDx + horizDz * horizDz < clearR * clearR) {
          a.strafeSign *= -1;
          a.fireCooldown = Math.max(a.fireCooldown, 0.22);
          return;
        }
      }
    }

    // Decrement mag & burst AFTER friendly-fire guard and clamp strictly >= 0!
    a.mag = Math.max(0, a.mag - 1);
    a.burstRemaining = Math.max(0, a.burstRemaining - 1);

    const pellets = a.spec.pellets ?? (a.spec.id === 'breacher' ? 5 : 1);
    const spread =
      a.spec.id === 'watchman'
        ? 0.014
        : a.spec.id === 'breacher'
        ? 0.088
        : a.spec.id === 'warden'
        ? 0.048
        : a.tacticalRole === 'SUPPRESSOR'
        ? 0.046
        : 0.040;
    const tracerHex =
      a.spec.id === 'watchman'
        ? 0xff3b3b
        : a.spec.id === 'breacher'
        ? 0xffaa44
        : a.spec.isBoss
        ? 0xff7722
        : 0xffcc55;

    a.recoilKick = Math.min(1.0, a.recoilKick + (a.spec.id === 'breacher' ? 1.0 : a.spec.id === 'watchman' ? 0.95 : 0.65));

    let totalDamageDealt = 0;
    let landedAny = false;
    const hitCapR = target.radius + (a.spec.id === 'watchman' ? 0.10 : 0.16);
    const hitCapRSq = hitCapR * hitCapR;
    const targetMidY = target.position.y + target.height * 0.56;

    for (let p = 0; p < pellets; p++) {
      this._pelletDir.copy(this._shotDir);
      this._pelletDir.x += (Math.random() - 0.5) * spread * 2;
      this._pelletDir.y += (Math.random() - 0.5) * spread;
      this._pelletDir.z += (Math.random() - 0.5) * spread * 2;
      this._pelletDir.normalize();

      const wallDist = physics.raycastStatic(this._muzzle, this._pelletDir, dist + 2.5, this._hitPt);

      // Full 3D ray-to-capsule distance test (supports steep downward Watchman shots from catwalks/watchtowers!)
      const toTx = target.position.x - this._muzzle.x;
      const toTy = targetMidY - this._muzzle.y;
      const toTz = target.position.z - this._muzzle.z;
      const tAlong = Math.max(0, toTx * this._pelletDir.x + toTy * this._pelletDir.y + toTz * this._pelletDir.z);
      const px = this._muzzle.x + this._pelletDir.x * tAlong;
      const py = this._muzzle.y + this._pelletDir.y * tAlong;
      const pz = this._muzzle.z + this._pelletDir.z * tAlong;
      const ex = px - target.position.x;
      const ez = pz - target.position.z;
      const horizHit = ex * ex + ez * ez <= hitCapRSq;
      const vertHit = py >= target.position.y - 0.1 && py <= target.position.y + target.height + 0.14;
      const hitTarget = wallDist >= tAlong - 0.25 && tAlong <= dist + 1.4 && horizHit && vertHit;

      if (hitTarget) {
        this._shotEnd.set(px, py, pz);
        const perPellet = pellets > 1 ? a.spec.damage * 0.34 : a.spec.damage;
        totalDamageDealt += target.faction === 'INFECTED' ? perPellet * 1.05 : perPellet;
        landedAny = true;
      } else {
        this._shotEnd.copy(this._muzzle).addScaledVector(this._pelletDir, Math.min(wallDist, dist + 3));
      }

      this.vfx.spawnTracer(this._muzzle, this._shotEnd, tracerHex, p === 0);
    }

    this.audio.playWeaponFire(a.spec.weaponId, a.spec.id === 'watchman' ? 0.65 : 0.45, a.position);
    // Purge Corps gunfire attracts nearby Infected swarms into crossfire!
    this.factions.emitSound(a.position, a.spec.noiseRadius, 0.85, 'PURGE_CORPS');

    if (landedAny && totalDamageDealt > 0) {
      const staggerPow = a.spec.id === 'watchman' ? 0.7 : a.spec.id === 'breacher' ? 0.55 : 0.2;
      target.takeDamage(totalDamageDealt, 'PURGE_CORPS', a.spec.name, this._eyeTo, false, staggerPow, a.actor);
    }

    if (a.spec.id === 'warden' && a.burstRemaining <= 0) {
      // Commander Vance enters 2.6s overheating vent cooldown after 8-round heavy LMG burst!
      const ventDur = a.spec.overheatCooldown ?? 2.6;
      a.wardenOverheatTimer = ventDur;
      a.wardenVentSparkTimer = 0.05;
      a.burstRemaining = a.spec.burstCount;
      a.fireCooldown = ventDur;
      this.audio.playSoldierBark('warden_taunt', a.position);
      if (a.mag <= 0) {
        a.mag = a.spec.magSize;
      }
      return;
    }

    if (a.mag <= 0) {
      this.triggerBehindCoverReload(a);
    } else if (a.burstRemaining <= 0) {
      const isSup = a.tacticalRole === 'SUPPRESSOR';
      a.burstRemaining = a.spec.burstCount + (isSup ? 1 : 0);
      a.fireCooldown =
        a.spec.id === 'watchman'
          ? a.spec.fireRate
          : isSup
          ? 0.42 + Math.random() * 0.24
          : 0.72 + Math.random() * 0.38;
      if (a.spec.id === 'breacher') {
        a.breacherTelegraphed = false;
      }
      // After firing a cover burst, naturally duck back behind cover shortly afterward
      if (a.atCoverNode && !isSup && a.coverPeekState === 'PEEK') {
        a.coverPeekTimer = Math.min(a.coverPeekTimer, 0.28);
      }
    } else {
      a.fireCooldown = a.tacticalRole === 'SUPPRESSOR' ? a.spec.fireRate * 0.88 : a.spec.fireRate;
    }
  }

  private faceDirection(a: HumanAgent, dx: number, dz: number, lerpK: number): void {
    const desired = Math.atan2(dx, dz);
    let diff = desired - a.yaw;
    while (diff > Math.PI) diff -= Math.PI * 2;
    while (diff < -Math.PI) diff += Math.PI * 2;
    a.yaw += diff * Math.min(1, lerpK);
  }

  /**
   * Advances alive Purge Corps animation mixers & tactical aim posture during cutscenes without running combat/movement.
   */
  public tickMixersOnly(dt: number): void {
    for (let i = 0; i < this.agents.length; i++) {
      const a = this.agents[i];
      if (!a.alive) continue;
      a.rigged.root.rotation.y = a.yaw;
      a.rigged.mixer.update(dt);
      this.assets.applyTacticalAimPose(a.rigged, a.isPerchedSniper ? -0.22 : 0, 0, false);
    }
  }

  public clearAll(): void {
    this.spawnGeneration++;
    for (let i = this.agents.length - 1; i >= 0; i--) {
      this.removeAgentAt(i);
    }
    this._playerCampInit = false;
    this._playerCampTimer = 0;
    this._squadGrenadeCooldown = 4.0;
    this._squadCoordTimer = 0;
    this.squadTactics.suppressorId = null;
    this.squadTactics.flankerCount = 0;
    this.squadTactics.phalanxCount = 0;
    this.squadTactics.playerCampTimer = 0;
    this.squadTactics.grenadeCooldown = 4.0;
  }

  /**
   * Recycles non-boss Purge troopers further than `maxDistM` from the player (Open World encounter streaming).
   */
  public recycleBeyondDistance(px: number, pz: number, maxDistM: number): number {
    const maxSq = maxDistM * maxDistM;
    let recycled = 0;
    for (let i = this.agents.length - 1; i >= 0; i--) {
      const a = this.agents[i];
      if (!a.alive || a.spec.isBoss) continue;
      const dx = a.position.x - px;
      const dz = a.position.z - pz;
      if (dx * dx + dz * dz > maxSq) {
        this.removeAgentAt(i);
        recycled++;
      }
    }
    return recycled;
  }

  private removeAgentAt(idx: number): void {
    const a = this.agents[idx];
    a.alive = false;
    a.actor.alive = false;
    a.deathReported = true;
    a.rigged.mixer.stopAllAction();
    this.invalidateNavCache(a.id);
    this.factions.unregisterActor(a.actor);
    if (a.laserLine) {
      if (a.laserLine.parent) a.laserLine.parent.remove(a.laserLine);
      if (!a.laserLine.geometry.userData?.sharedGeometry) {
        a.laserLine.geometry.dispose();
      }
      const laserMat = a.laserLine.material as THREE.Material;
      if (!laserMat.userData?.sharedMaterial) {
        laserMat.dispose();
      }
    }
    this.scene.remove(a.rigged.root);
    this.assets.disposeObjectHierarchy(a.rigged.root);
    this.agents.splice(idx, 1);
  }
}
