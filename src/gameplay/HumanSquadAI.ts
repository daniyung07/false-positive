import * as THREE from 'three';
import { HUMAN_SPECS, type FactionId, type HumanClassId, type HumanSpec } from '../config/enemies';
import { HARD_PERF_LIMITS } from '../config/thermalPresets';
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
  isPerchedSniper: boolean;
  targetActor: CombatActor | null;
  hasTargetLos: boolean;
  losLostTimer: number;
  lastKnownTargetPos: THREE.Vector3;
  waypoint: THREE.Vector3;
  homePos: THREE.Vector3;
  coverPos: THREE.Vector3;
  hasCoverPos: boolean;
  coverSearchTimer: number;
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
  hitFlinchPitch: number;
  hitFlinchYaw: number;
  recoilKick: number;
  scanPhase: number;
  strafeHipYaw: number;
}

/**
 * Manages The Purge Corps (Aegis Containment Division — max 8 active troopers simultaneously).
 * All 5 classes: CBRN Patrol Trooper, CQB Breacher, Ballistic Shield Enforcer, Perimeter Watchman, Commander Vance ('The Warden').
 * Shares an irreversible Squad Blackboard (PATROL -> SWEEP_ALERT), seeks waist-high cover, evades acid, and engages both Infected & Player!
 */
export class HumanSquadManager {
  public agents: HumanAgent[] = [];
  private scene: THREE.Scene;
  private assets: AssetLoader;
  private audio: AudioManager;
  private vfx: VFXPool;
  private factions: FactionMatrix;
  private nav: NavMeshManager;
  private _physics: PhysicsWorld | null = null;
  private _lastTimeSec = 0;
  private idCounter = 0;
  private coverNodes: TacticalCoverNode[] = [];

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
  private readonly _aiLocoPose: TacticalLocomotionPose = {};
  private _boundGroundHeightPhysics: PhysicsWorld | null = null;
  private _boundGroundHeightFn: ((x: number, z: number) => number) | null = null;

  public onHumanKilled: ((spec: HumanSpec, killerFaction: FactionId) => void) | null = null;
  public onWardenReinforcements: ((pos: THREE.Vector3, stageLabel: string) => void) | null = null;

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

  public get activeCount(): number {
    let n = 0;
    for (let i = 0; i < this.agents.length; i++) if (this.agents[i].alive) n++;
    return n;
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
    if (this.activeCount >= HARD_PERF_LIMITS.MAX_ACTIVE_HUMANS) {
      return null;
    }

    const spec = HUMAN_SPECS[classId];
    const gltf = await this.assets.loadGLTF(spec.modelUrl);

    if (this.activeCount >= HARD_PERF_LIMITS.MAX_ACTIVE_HUMANS) {
      return null;
    }

    const rigged = this.assets.instantiateRiggedActor(gltf, {
      tint: spec.armorTint,
      scale: spec.scale,
      castShadow: Boolean(spec.isBoss),
      archetype: 'human',
      preserveOriginalTextures: spec.id === 'warden',
      stripTinySubmeshes: !spec.isBoss,
      modelUrl: spec.modelUrl
    });
    const deco = this.assets.decorateHumanEnemy(rigged, spec);
    rigged.root.position.copy(pos);
    rigged.root.rotation.y = Math.PI;
    // Immediately advance mixer & pose by 1 frame so freshly spawned troopers NEVER stand in T-pose on frame 0 or in cutscenes!
    rigged.mixer.update(0.016);
    this.assets.applyTacticalAimPose(rigged, isPerchedSniper ? -0.22 : 0, 0, false);
    this.scene.add(rigged.root);

    // Detach sniper laser beam directly into world scene so frustum culling the sniper never hides the beam crossing the player's view!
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
      isPerchedSniper,
      targetActor: null,
      hasTargetLos: false,
      losLostTimer: 0,
      lastKnownTargetPos: pos.clone(),
      waypoint: pos.clone(),
      homePos: pos.clone(),
      coverPos: pos.clone(),
      hasCoverPos: false,
      coverSearchTimer: Math.random() * 1.2,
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
      },
      applyStun: (duration: number) => {
        const eff = agent.spec.isBoss ? duration * 0.45 : duration;
        agent.staggerTimer = Math.max(agent.staggerTimer, eff);
        agent.actor.stunTimer = agent.staggerTimer;
        agent.sniperLockTimer = 0;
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
    if (!agent.alive) return;

    let dmg = amount;
    const relY = hitPos.y - agent.position.y;
    let shieldBlocked = false;
    let shinStaggered = false;
    let ventWeakspotHit = false;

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

    agent.hp -= dmg;
    agent.actor.hp = Math.max(0, agent.hp);
    agent.hitFlashTimer = 0.1;
    this.assets.setActorHitFlash(agent.rigged, true, shieldBlocked ? 'spark' : 'crimson');

    if (ventWeakspotHit) {
      this.vfx.spawnBurst(hitPos, 0xff7722, 16, 6.2, 1.2);
    } else if (shinStaggered) {
      this.vfx.spawnBurst(hitPos, 0xff5533, 12, 5.2, 1.0);
    } else if (shieldBlocked) {
      this.vfx.spawnBurst(hitPos, 0xffd266, 8, 6.4, 0.75);
    } else {
      this.vfx.spawnBurst(hitPos, 0xc82222, isHeadshot ? 10 : 5, 4.2, isHeadshot ? 1.0 : 0.75);
    }

    if (!shieldBlocked && agent.hp > 0) {
      agent.hitFlinchPitch = THREE.MathUtils.clamp(
        agent.hitFlinchPitch - (isHeadshot ? 0.26 : 0.14),
        -0.34,
        0.1
      );
      const localRight =
        (hitPos.x - agent.position.x) * -Math.cos(agent.yaw) +
        (hitPos.z - agent.position.z) * Math.sin(agent.yaw);
      agent.hitFlinchYaw = THREE.MathUtils.clamp(localRight >= 0 ? -0.2 : 0.2, -0.26, 0.26);
    }

    if (stagger >= 0.85 && !agent.spec.isBoss && !shieldBlocked) {
      agent.staggerTimer = Math.max(agent.staggerTimer, 0.35);
      agent.actor.stunTimer = Math.max(agent.actor.stunTimer ?? 0, agent.staggerTimer);
    }

    // Irreversible Squad Blackboard escalation onto exact attacker (fallback nearest of faction — never .find() across 160m!)
    const aggroTarget =
      attacker && attacker.alive
        ? attacker
        : this.factions.findNearestHostileOfFaction(agent.position, attackerFaction);
    if (aggroTarget) {
      agent.targetActor = aggroTarget;
      agent.hasTargetLos = true;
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
      agent.alive = false;
      agent.actor.alive = false;
      agent.deathTimer = 3.5;
      agent.rigged.playAction('death', 0.12, true);
      if (agent.laserLine) agent.laserLine.visible = false;
      this.notifySquadManDown(agent);
      this.factions.reportKill(attackerName, attackerFaction, agent.spec.name, 'PURGE_CORPS');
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
      if (this.activeCount + r >= HARD_PERF_LIMITS.MAX_ACTIVE_HUMANS) break;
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
        a.rigged.root.position.y = THREE.MathUtils.lerp(a.rigged.root.position.y, groundY, Math.min(1, dt * 10));
        if (a.rigged.isDeadAnim) {
          a.rigged.mixer.update(dt);
        } else {
          a.rigged.root.rotation.x = THREE.MathUtils.lerp(a.rigged.root.rotation.x, Math.PI * 0.47, Math.min(1, dt * 6));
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
      a.barkCooldown = Math.max(0, a.barkCooldown - dt);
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
      }

      a.actor.stunTimer = Math.max(a.staggerTimer, a.shieldStaggerTimer);
      a.actor.activeDisorientTimer = a.disorientTimer;

      if (a.reloadTimer > 0) {
        a.reloadTimer -= dt;
        if (a.reloadTimer <= 0) {
          a.mag = a.spec.magSize;
          a.burstRemaining = a.spec.burstCount;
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
            a.alive = false;
            a.actor.alive = false;
            a.deathTimer = 3.5;
            a.rigged.playAction('death', 0.12, true);
            if (a.laserLine) a.laserLine.visible = false;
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
        a.losLostTimer = 0;
        a.sniperLockTimer = 0;
        a.breacherTelegraphed = false;
      }

      if (a.staggerTimer > 0) {
        a.unstickTimer = 0;
        a.lastCheckX = a.position.x;
        a.lastCheckZ = a.position.z;
        a.stuckCheckTimer = 0.6;
        const flinchDecay = Math.max(0, 1 - dt * 8.5);
        a.hitFlinchPitch *= flinchDecay;
        a.hitFlinchYaw *= flinchDecay;
        a.rigged.mixer.update(dt * 0.35);
        // Keep aim pose + directional hit-flinch active during stagger so weapons & shields NEVER violently snap!
        this._aiLocoPose.strafeHipYaw = a.strafeHipYaw;
        this._aiLocoPose.isAiming = false;
        this._aiLocoPose.hitFlinchPitch = a.hitFlinchPitch - 0.14 * Math.min(1, a.staggerTimer * 2.5);
        this._aiLocoPose.hitFlinchYaw = a.hitFlinchYaw;
        this._aiLocoPose.weaponKickZ = 0;
        this._aiLocoPose.weaponKickPitch = 0;
        this._aiLocoPose.offHandIKWeight = a.spec.hasShield ? 0 : 0.75;
        this.assets.applyTacticalAimPose(a.rigged, 0, 0, a.hasCoverPos && !a.isPerchedSniper, 0, this._aiLocoPose);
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
      const target = a.targetActor && a.targetActor.alive ? a.targetActor : null;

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
          a.unstickTimer = 0;
        }
      }

      // Active lateral unstick sidestep for grounded troopers around corners/obstacles
      const doingUnstick = !a.isPerchedSniper && !evadingAcid && a.disorientTimer <= 0 && a.unstickTimer > 0;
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
        if (a.unstickTimer <= 0) {
          this.invalidateNavCache(a.id);
          a.repathTimer = 0;
          a.lastCheckX = a.position.x;
          a.lastCheckZ = a.position.z;
          a.stuckCheckTimer = 0.6;
        }
      }

      if (a.disorientTimer > 0) {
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

        this.faceDirection(a, dx, dz, dt * 8.5);

        this._eyeFrom.set(a.position.x, a.position.y + 1.55, a.position.z);
        this._eyeTo.set(target.position.x, target.position.y + 1.25, target.position.z);
        const smokeBlocked =
          dist > 3.5 &&
          (this.factions.isPointInSmokeOrShroud(target.position) ||
            this.factions.segmentIntersectsSmokeOrShroud(this._eyeFrom, this._eyeTo));
        const hasLos =
          a.hasTargetLos &&
          !smokeBlocked &&
          dist <= a.spec.engageRange &&
          physics.hasLineOfSight(this._eyeFrom, this._eyeTo);

        // Tactical cover-seeking & bounding movement (unless perched on watchtower, dodging acid, or unsticking)
        if (!a.isPerchedSniper && !evadingAcid && !doingUnstick) {
          const idealMin = a.spec.id === 'breacher' ? 5.8 : a.spec.id === 'shield' ? 8.5 : 14.0;
          const idealMax = a.spec.engageRange * 0.85;

          // Cover-seeking AI for Patrol Troopers & non-perched Snipers during firefights
          if (
            (a.spec.id === 'trooper' || a.spec.id === 'watchman') &&
            this.coverNodes.length > 0 &&
            dist > 10.5 &&
            dist < a.spec.engageRange
          ) {
            if (a.coverSearchTimer <= 0) {
              a.coverSearchTimer = 1.8;
              const hadCover = a.hasCoverPos;
              a.hasCoverPos = this.findTacticalCover(a, aimPos, a.coverPos);
              if (a.hasCoverPos && !hadCover && a.barkCooldown <= 0) {
                a.barkCooldown = 5.5 + Math.random() * 3.0;
                this.audio.playSoldierBark('flank', a.position);
              }
            }
          } else {
            a.hasCoverPos = false;
          }

          if (!hasLos || dist > idealMax) {
            // Advance via navcat NavMesh toward lastKnownTargetPos (not omniscient wallhack!)
            wantsMove = true;
            moveDestX = aimPos.x;
            moveDestZ = aimPos.z;
            a.repathTimer -= dt;
            if (a.repathTimer <= 0) {
              a.repathTimer = 0.55;
              this.nav.computeNextWaypoint(a.position, aimPos, a.waypoint, false, a.id);
            }
            const wx = a.waypoint.x - a.position.x;
            const wz = a.waypoint.z - a.position.z;
            const wLen = Math.hypot(wx, wz);
            if (wLen <= 0.22 && dist > 2.2) {
              // Partial-path tangent step toward target so troopers never stall behind doorways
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
              physics.resolveCircleMovement(
                a.position,
                sx * a.spec.speed * dt,
                sz * a.spec.speed * dt,
                a.actor.radius
              );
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
              (-dx * inv) * a.spec.speed * 0.65 * dt,
              (-dz * inv) * a.spec.speed * 0.65 * dt,
              a.actor.radius
            );
            moved = true;
          } else if (a.hasCoverPos) {
            // Move into waist-high cover position and hold while shooting!
            const cdx = a.coverPos.x - a.position.x;
            const cdz = a.coverPos.z - a.position.z;
            const cDist = Math.hypot(cdx, cdz);
            if (cDist > 0.45) {
              wantsMove = true;
              moveDestX = a.coverPos.x;
              moveDestZ = a.coverPos.z;
              physics.resolveCircleMovement(
                a.position,
                (cdx / cDist) * a.spec.speed * 0.9 * dt,
                (cdz / cDist) * a.spec.speed * 0.9 * dt,
                a.actor.radius
              );
              moved = true;
              moveFast = cDist > 3.0;
            }
          } else if (a.spec.id !== 'shield' && a.wardenOverheatTimer <= 0) {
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
          }
        }

        // Fire disciplined bursts (with Watchman 0.9s laser lock-on telegraph & Breacher pump-rack telegraph!)
        if (hasLos && a.fireCooldown <= 0 && a.reloadTimer <= 0 && a.wardenOverheatTimer <= 0) {
          if (a.spec.id === 'watchman') {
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
        } else if (!hasLos) {
          a.sniperLockTimer = 0;
        }
      } else if (this.factions.purgeBlackboard.alertState === 'SWEEP_ALERT' && !a.isPerchedSniper && !evadingAcid) {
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
          if (!doingUnstick) {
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
              // Partial-path freeze guard: pick a fresh clear tactical sweep point!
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
          // Deliberate military pause-and-hold sector scan (turn briskly to flank, hold sightline steady, sweep opposite)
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
              // Partial-path freeze guard: immediately pick a reachable patrol checkpoint!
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
        // Perimeter Watchman performs deliberate overwatch hold-and-sweep laser passes across switchyard lanes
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
              } else if (a.hasCoverPos) {
                a.hasCoverPos = false;
                a.coverSearchTimer = 1.5;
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

      // Smoothly ground troopers on arena ramps & catwalks (supports multi-tier arenas without vertical pops!)
      if (!a.isPerchedSniper) {
        const gY = physics.getGroundHeight(a.position.x, a.position.z);
        a.position.y = Math.abs(gY - a.position.y) > 1.2 ? gY : THREE.MathUtils.lerp(a.position.y, gY, Math.min(1, dt * 16));
      }

      // Decay directional hit-flinch & weapon recoil kick smoothly
      const flinchDecay = Math.max(0, 1 - dt * 12);
      a.hitFlinchPitch *= flinchDecay;
      a.hitFlinchYaw *= flinchDecay;
      a.recoilKick = Math.max(0, a.recoilKick - dt * 6.5);

      // Sync visual transform & drive snappy Mixamo human mocap animations (idle / walk / run / reload)!
      a.rigged.root.position.copy(a.position);
      a.rigged.root.rotation.y = a.yaw;
      a.forward.set(Math.sin(a.yaw), 0, Math.cos(a.yaw));

      const moveDx = a.position.x - preMoveX;
      const moveDz = a.position.z - preMoveZ;
      const actualSpeed = dt > 1e-4 ? Math.hypot(moveDx, moveDz) / dt : 0;
      let targetStrafeYaw = 0;
      if (actualSpeed > 0.25 && !a.isPerchedSniper) {
        const invS = 1 / Math.max(0.001, Math.hypot(moveDx, moveDz));
        const mx = moveDx * invS;
        const mz = moveDz * invS;
        const localFwd = mx * a.forward.x + mz * a.forward.z;
        const localLeft = mx * Math.cos(a.yaw) - mz * Math.sin(a.yaw);
        targetStrafeYaw = THREE.MathUtils.clamp(
          Math.atan2(localFwd < -0.22 ? -localLeft : localLeft, Math.max(0.3, Math.abs(localFwd))),
          -0.65,
          0.65
        );
      }
      a.strafeHipYaw = THREE.MathUtils.lerp(a.strafeHipYaw, targetStrafeYaw, Math.min(1, dt * 10));

      const isReloadOrVent = a.reloadTimer > 0 || a.wardenOverheatTimer > 0;
      const crouchedCover = a.hasCoverPos && !moved && !a.isPerchedSniper;
      const nextAnim = isReloadOrVent
        ? 'reload'
        : !moved
        ? crouchedCover
          ? 'crouch_idle'
          : 'idle'
        : moveFast
        ? 'run'
        : 'walk';
      if (isReloadOrVent && a.rigged.actions.reload) {
        const reloadDur = a.wardenOverheatTimer > 0 ? (a.spec.overheatCooldown ?? 2.6) : a.spec.reloadTime;
        const clipDur = Math.max(0.5, a.rigged.actions.reload.getClip()?.duration || 2.2);
        a.rigged.actions.reload.timeScale = clipDur / Math.max(0.8, reloadDur);
      }
      a.rigged.playAction(nextAnim, 0.09);
      a.currentAnim = a.rigged.currentActionName;

      // Stride-matched animation speed: divide out action.timeScale so Human_Walk (1.28) / Human_Run (1.22)
      // NEVER double-multiply into 1.6x foot-skating!
      let animScale = 1.0;
      if (moved && !isReloadOrVent) {
        const refSpd = moveFast ? Math.max(3.6, a.spec.speed) : Math.max(2.2, a.spec.speed * 0.68);
        const baseActionTs = Math.max(0.5, Math.abs(a.rigged.activeAction?.timeScale ?? 1.0));
        const desiredEffective = THREE.MathUtils.clamp(actualSpeed / refSpd, 0.45, 1.22);
        animScale = desiredEffective / baseActionTs;
      }
      if (!a.rigged.root.visible) {
        a.animSkipAccum = Math.min(0.2, a.animSkipAccum + dt * animScale);
        this.updateWatchmanLaser(a, target && a.hasTargetLos ? target : null, physics, timeSec);
        continue;
      }
      let stepAnimDt = dt * animScale + a.animSkipAccum;
      let farFromPlayer = false;
      for (let pi = 0; pi < this.factions.actors.length; pi++) {
        const pa = this.factions.actors[pi];
        if (pa.faction === 'PLAYER_IMMUNE') {
          const dpx = a.position.x - pa.position.x;
          const dpz = a.position.z - pa.position.z;
          farFromPlayer = dpx * dpx + dpz * dpz > 1444; // > 38m (smooth mid-range animation!)
          break;
        }
      }
      if (farFromPlayer && !a.isPerchedSniper && !a.spec.isBoss) {
        a.animLodFlip = !a.animLodFlip;
        if (a.animLodFlip) {
          a.animSkipAccum = Math.min(0.15, stepAnimDt);
          continue;
        }
      }
      a.animSkipAccum = 0;
      a.rigged.mixer.update(Math.min(0.16, stepAnimDt));

      // Unified upper-body aim pitch, recoil kick, directional hit-flinch, and 2-bone off-hand foregrip IK!
      const aimPitch =
        target && a.hasTargetLos
          ? THREE.MathUtils.clamp(
              (target.position.y - a.position.y) / Math.max(4, a.position.distanceTo(target.position)),
              -0.45,
              0.45
            )
          : a.isPerchedSniper
          ? -0.22
          : 0;
      this._aiLocoPose.strafeHipYaw = a.strafeHipYaw;
      this._aiLocoPose.isAiming = Boolean(target && a.hasTargetLos);
      this._aiLocoPose.hitFlinchPitch = a.hitFlinchPitch;
      this._aiLocoPose.hitFlinchYaw = a.hitFlinchYaw;
      this._aiLocoPose.weaponKickZ = a.recoilKick * 0.032;
      this._aiLocoPose.weaponKickPitch = a.recoilKick * 0.1;
      this._aiLocoPose.offHandIKWeight = isReloadOrVent || a.spec.hasShield ? 0 : 1;
      this.assets.applyTacticalAimPose(
        a.rigged,
        aimPitch,
        a.recoilKick * 0.075,
        crouchedCover,
        0,
        this._aiLocoPose
      );

      // Zero-allocation Ground-Contact & Ramp Slope Foot IK for near/mid Purge troopers
      if (!a.isPerchedSniper && !farFromPlayer) {
        if (this._boundGroundHeightPhysics !== physics) {
          this._boundGroundHeightPhysics = physics;
          this._boundGroundHeightFn = (x: number, z: number) => physics.getGroundHeight(x, z);
        }
        if (this._boundGroundHeightFn) {
          this.assets.applyGroundFootIK(a.rigged, this._boundGroundHeightFn, 1, 1, 0.85);
        }
      }

      // Update Watchman sniper laser AFTER bone animation + aim pitch so origin locks to exact Remington 700 muzzle tip!
      this.updateWatchmanLaser(a, target && a.hasTargetLos ? target : null, physics, timeSec);
    }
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
    timeSec: number
  ): void {
    if (!a.laserLine) return;
    a.laserLine.visible = a.alive && a.disorientTimer <= 0;
    if (!a.laserLine.visible) return;

    if (a.muzzleObj) {
      a.muzzleObj.updateWorldMatrix(true, false);
      a.muzzleObj.getWorldPosition(this._muzzle);
    } else {
      this._muzzle.set(
        a.position.x + a.forward.x * 0.65,
        a.position.y + 1.44,
        a.position.z + a.forward.z * 0.65
      );
    }

    if (target) {
      this._eyeTo.set(target.position.x, target.position.y + target.height * 0.68, target.position.z);
      this._shotDir.subVectors(this._eyeTo, this._muzzle);
      const dist = Math.max(0.2, this._shotDir.length());
      this._shotDir.divideScalar(dist);
      const wallDist = physics.raycastStatic(this._muzzle, this._shotDir, Math.min(72, dist));
      this._laserEnd.copy(this._muzzle).addScaledVector(this._shotDir, wallDist);
    } else {
      this._shotDir.set(a.forward.x, a.isPerchedSniper ? -0.14 : -0.04, a.forward.z).normalize();
      const wallDist = physics.raycastStatic(this._muzzle, this._shotDir, 44);
      this._laserEnd.copy(this._muzzle).addScaledVector(this._shotDir, wallDist);
    }

    // Align 1-DC additive cylinder beam (unit length along +Z [0..1]) cleanly from sniper muzzle -> target (zero alloc!)
    const beamDist = Math.max(0.05, this._muzzle.distanceTo(this._laserEnd));
    a.laserLine.position.copy(this._muzzle);
    a.laserLine.lookAt(this._laserEnd);

    // Brighten, widen, & pulse red laser beam during 0.9s Watchman sniper lock-on telegraph!
    const mat = a.laserLine.material as THREE.MeshBasicMaterial;
    if (a.sniperLockTimer > 0) {
      const lockDur = a.spec.lockOnTime ?? 0.9;
      const charge = 1 - THREE.MathUtils.clamp(a.sniperLockTimer / lockDur, 0, 1);
      const beamWidth = 1.0 + charge * 0.65;
      a.laserLine.scale.set(beamWidth, beamWidth, beamDist);
      mat.opacity = 0.60 + charge * 0.36;
      mat.color.setHex(a.sniperLockTimer < 0.22 && Math.sin(timeSec * 55) > 0 ? 0xffb466 : 0xff2828);
    } else {
      a.laserLine.scale.set(1.0, 1.0, beamDist);
      mat.opacity = 0.50;
      mat.color.setHex(0xff2828);
    }
  }

  private findTacticalCover(a: HumanAgent, threatPos: THREE.Vector3, outPos: THREE.Vector3): boolean {
    let bestScore = -Infinity;
    let found = false;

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
      if (tLen < 8.0 || tLen > a.spec.engageRange * 0.9) continue;

      const dot = (tx / tLen) * node.normal.x + (tz / tLen) * node.normal.z;
      // Cover node normal points away from cover face; negative dot means node sits behind barrier from threat
      const shieldBonus = -dot * 12;
      const score = shieldBonus - Math.sqrt(distSq) * 0.85;
      if (score > bestScore && dot < -0.15) {
        bestScore = score;
        outPos.copy(node.position);
        found = true;
      }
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
      return;
    }

    let bestTarget: CombatActor | null = null;
    let bestScore = -1;
    let scannerDetectedPlayer: CombatActor | null = null;

    this._eyeFrom.set(a.position.x, a.position.y + 1.58, a.position.z);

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

      this._eyeTo.set(cand.position.x, cand.position.y + 1.35, cand.position.z);

      // Smoke grenades & Dr. Talia's Bio-Chem shroud genuinely break Purge Corps visual LOS!
      const inSmoke =
        dist > 3.5 &&
        (this.factions.isPointInSmokeOrShroud(cand.position) ||
          this.factions.segmentIntersectsSmokeOrShroud(this._eyeFrom, this._eyeTo));

      const visualLos = !inSmoke && physics.hasLineOfSight(this._eyeFrom, this._eyeTo);

      if (!visualLos) {
        // Symbiosis Surge (>=60% Antigen): Purge bio-scanners detect the player THROUGH COVER within reduced scanner radius!
        if (cand.faction === 'PLAYER_IMMUNE' && bioScannerThroughCover) {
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

    // Re-evaluate LOS to current target so losLostTimer works accurately
    if (a.targetActor && a.targetActor.alive) {
      if (bestTarget === a.targetActor) {
        a.hasTargetLos = true;
      } else {
        const tdx = a.targetActor.position.x - a.position.x;
        const tdz = a.targetActor.position.z - a.position.z;
        const tDist = Math.hypot(tdx, tdz);
        this._eyeTo.set(a.targetActor.position.x, a.targetActor.position.y + 1.35, a.targetActor.position.z);
        const smokeBlocked =
          tDist > 3.5 &&
          (this.factions.isPointInSmokeOrShroud(a.targetActor.position) ||
            this.factions.segmentIntersectsSmokeOrShroud(this._eyeFrom, this._eyeTo));
        a.hasTargetLos =
          tDist <= a.spec.sightRange * (a.targetActor.faction === 'PLAYER_IMMUNE' ? playerSymbiosisRangeMult : 1.0) &&
          !smokeBlocked &&
          physics.hasLineOfSight(this._eyeFrom, this._eyeTo);
      }
    } else {
      a.hasTargetLos = false;
    }

    if (bestTarget) {
      const prevTarget = a.targetActor;
      const switchedFaction = !prevTarget || !prevTarget.alive || prevTarget.faction !== bestTarget.faction;
      a.targetActor = bestTarget;
      a.hasTargetLos = true;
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
    a.mag--;
    a.burstRemaining--;

    if (a.muzzleObj) {
      a.muzzleObj.updateWorldMatrix(true, false);
      a.muzzleObj.getWorldPosition(this._muzzle);
    } else {
      this._muzzle.set(
        a.position.x + a.forward.x * 0.65,
        a.position.y + 1.44,
        a.position.z + a.forward.z * 0.65
      );
    }
    this._eyeTo.set(target.position.x, target.position.y + target.height * 0.62, target.position.z);
    this._shotDir.subVectors(this._eyeTo, this._muzzle);
    const dist = Math.max(0.2, this._shotDir.length());
    this._shotDir.divideScalar(dist);

    const pellets = a.spec.pellets ?? (a.spec.id === 'breacher' ? 5 : 1);
    const spread =
      a.spec.id === 'watchman'
        ? 0.014
        : a.spec.id === 'breacher'
        ? 0.088
        : a.spec.id === 'warden'
        ? 0.048
        : 0.042;
    const tracerHex =
      a.spec.id === 'watchman'
        ? 0xff3b3b
        : a.spec.id === 'breacher'
        ? 0xffaa44
        : a.spec.isBoss
        ? 0xff7722
        : 0xffcc55;

    // Teammate Line-of-Fire guard: hold fire & step laterally if an allied Purge trooper stands directly in the muzzle lane!
    for (let ti = 0; ti < this.agents.length; ti++) {
      const mate = this.agents[ti];
      if (!mate.alive || mate === a) continue;
      const mdx = mate.position.x - this._muzzle.x;
      const mdz = mate.position.z - this._muzzle.z;
      const proj = mdx * this._shotDir.x + mdz * this._shotDir.z;
      if (proj > 0.35 && proj < dist - 0.55) {
        const perpX = mdx - this._shotDir.x * proj;
        const perpZ = mdz - this._shotDir.z * proj;
        const clearR = mate.actor.radius + 0.16;
        if (perpX * perpX + perpZ * perpZ < clearR * clearR) {
          a.strafeSign *= -1;
          a.fireCooldown = Math.max(a.fireCooldown, 0.22);
          return;
        }
      }
    }

    a.recoilKick = Math.min(1.0, a.recoilKick + (a.spec.id === 'breacher' ? 1.0 : a.spec.id === 'watchman' ? 0.95 : 0.65));

    let totalDamageDealt = 0;
    let landedAny = false;
    const hitCapR = target.radius + (a.spec.id === 'watchman' ? 0.08 : 0.16);
    const hitCapRSq = hitCapR * hitCapR;

    for (let p = 0; p < pellets; p++) {
      this._pelletDir.copy(this._shotDir);
      this._pelletDir.x += (Math.random() - 0.5) * spread * 2;
      this._pelletDir.y += (Math.random() - 0.5) * spread;
      this._pelletDir.z += (Math.random() - 0.5) * spread * 2;
      this._pelletDir.normalize();

      const wallDist = physics.raycastStatic(this._muzzle, this._pelletDir, dist + 2.5, this._hitPt);

      // Physical ray-to-capsule distance test (replaces fake RNG coin flip — dodging & cover peek physically evade shots!)
      const toTx = target.position.x - this._muzzle.x;
      const toTz = target.position.z - this._muzzle.z;
      const tAlong = Math.max(0, toTx * this._pelletDir.x + toTz * this._pelletDir.z);
      const px = this._muzzle.x + this._pelletDir.x * tAlong;
      const py = this._muzzle.y + this._pelletDir.y * tAlong;
      const pz = this._muzzle.z + this._pelletDir.z * tAlong;
      const ex = px - target.position.x;
      const ez = pz - target.position.z;
      const horizHit = ex * ex + ez * ez <= hitCapRSq;
      const vertHit = py >= target.position.y - 0.08 && py <= target.position.y + target.height + 0.14;
      const hitTarget = wallDist >= tAlong - 0.25 && tAlong <= dist + 1.2 && horizHit && vertHit;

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
      a.reloadTimer = a.spec.reloadTime;
      a.fireCooldown = a.spec.reloadTime;
      a.breacherTelegraphed = false;
      this.audio.playSoldierBark('reload', a.position);
    } else if (a.burstRemaining <= 0) {
      a.burstRemaining = a.spec.burstCount;
      a.fireCooldown = a.spec.id === 'watchman' ? a.spec.fireRate : 0.72 + Math.random() * 0.4;
      if (a.spec.id === 'breacher') {
        a.breacherTelegraphed = false;
      }
    } else {
      a.fireCooldown = a.spec.fireRate;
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
    for (let i = this.agents.length - 1; i >= 0; i--) {
      this.removeAgentAt(i);
    }
  }

  private removeAgentAt(idx: number): void {
    const a = this.agents[idx];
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
