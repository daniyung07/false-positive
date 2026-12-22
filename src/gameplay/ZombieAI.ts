import * as THREE from 'three';
import { ZOMBIE_SPECS, type FactionId, type ZombieCategoryId, type ZombieSpec } from '../config/enemies';
import { detectMobileDevice, HARD_PERF_LIMITS } from '../config/thermalPresets';
import type { AssetLoader, RiggedActorInstance } from '../engine/AssetLoader';
import type { AudioManager, ZombieVocalKind } from '../engine/AudioManager';
import type { NavMeshManager } from '../engine/NavMeshManager';
import type { VFXPool } from '../engine/ObjectPool';
import type { PhysicsWorld } from '../engine/PhysicsWorld';
import { isInsideFlatDistrict } from '../world/TerrainHeightfield';
import type { CombatActor, FactionMatrix } from './FactionMatrix';

const PACK_FLANK_ANGLES: readonly number[] = [0, 0.72, -0.72, 1.42, -1.42, 2.22, -2.22, 2.85];

export interface ZombieAgent {
  id: string;
  spec: ZombieSpec;
  rigged: RiggedActorInstance;
  actor: CombatActor;
  position: THREE.Vector3;
  forward: THREE.Vector3;
  yaw: number;
  hp: number;
  maxHp: number;
  alive: boolean;
  state: 'ROAM' | 'INVESTIGATE' | 'CHASE' | 'CHARGE' | 'DEAD';
  targetActor: CombatActor | null;
  hasTargetLos: boolean;
  losLostTimer: number;
  lastKnownTargetPos: THREE.Vector3;
  investigatePos: THREE.Vector3;
  waypoint: THREE.Vector3;
  repathTimer: number;
  sensorTimer: number;
  attackCooldown: number;
  staggerTimer: number;
  disorientTimer: number;
  chargeTimer: number;
  chargeWindupTimer: number;
  chargeActiveTimer: number;
  chargeDir: THREE.Vector3;
  chargeHitApplied: boolean;
  shockwaveCooldown: number;
  stalkerClickTimer: number;
  stalkerDuckTimer: number;
  stalkerDuckBlend: number;
  flankSign: number;
  flankSwitchTimer: number;
  vaultTimer: number;
  vaultDuration: number;
  vaultCooldown: number;
  phase2Triggered: boolean;
  deathTimer: number;
  currentAnim: string;
  roamCenter: THREE.Vector3;
  seedPhase: number;
  lungeTimer: number;
  meleePending: boolean;
  meleeElapsed: number;
  meleeTarget: CombatActor | null;
  meleeLungeDirX: number;
  meleeLungeDirZ: number;
  pounceWindupTimer: number;
  pounceActiveTimer: number;
  pounceCooldown: number;
  pounceHitApplied: boolean;
  pounceDirX: number;
  pounceDirZ: number;
  hitFlinchTimer: number;
  hitFlinchDuration: number;
  hitFlinchCooldown: number;
  hitFlinchSign: number;
  aggroHowlCooldown: number;
  prevTargetX: number;
  prevTargetZ: number;
  targetVelX: number;
  targetVelZ: number;
  targetVelValid: boolean;
  roarTimer: number;
  hitFlashTimer: number;
  vocalTimer: number;
  lastCheckX: number;
  lastCheckZ: number;
  stuckCheckTimer: number;
  stuckAccum: number;
  investigateTimer: number;
  roamTimer: number;
  unstickTimer: number;
  unstickDirX: number;
  unstickDirZ: number;
  needsInitialRoam: boolean;
  animSkipAccum: number;
  animLodFlip: boolean;
  animLodPhase: number;
  deathReported: boolean;
  verticalVel: number;
  isFalling: boolean;
  stallTimer: number;
}

const ZOMBIE_SPATIAL_CELL = 1.8;
const ZOMBIE_SPATIAL_BUCKETS = 64;
const ZOMBIE_MAX_GRID_AGENTS = 64;
const ZOMBIE_FALL_GRAVITY = 18.0;

/**
 * Manages the pooled Infected faction (max 18 active simultaneously per blueprint).
 * All 6 infected archetypes: Shambler, Rabid Sprinter, Bio-Spitter, Night Stalker, Armored Brute, Specimen-0.
 * Perception strictly staggered at 5 Hz: squared distance -> FOV dot -> smoke/shroud -> three-mesh-bvh raycast.
 */
export class ZombieManager {
  public agents: ZombieAgent[] = [];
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
  private idCounter = 0;
  private spawnGeneration = 0;
  private elapsedSec = 0;

  // O(N) zero-allocation spatial hash buffers for horde crowd separation
  private readonly _gridHead = new Int16Array(ZOMBIE_SPATIAL_BUCKETS);
  private readonly _gridNext = new Int16Array(ZOMBIE_MAX_GRID_AGENTS);

  // Zero-allocation scratch vectors
  private readonly _eyeFrom = new THREE.Vector3();
  private readonly _eyeTo = new THREE.Vector3();
  private readonly _toTarget = new THREE.Vector3();
  private readonly _spitStart = new THREE.Vector3();
  private readonly _spitTarget = new THREE.Vector3();
  private readonly _flankPos = new THREE.Vector3();
  private readonly _knockDir = new THREE.Vector3();
  private readonly _prevPos = new THREE.Vector3();
  private readonly _spawnTmp = new THREE.Vector3();

  // Player active flashlight cone state (for Night Stalker duck-and-flank counterplay!)
  private _flashlightOn = false;
  private readonly _flashlightPos = new THREE.Vector3();
  private readonly _flashlightDir = new THREE.Vector3(0, 0, 1);

  public onBossPhase2: ((pos: THREE.Vector3) => void) | null = null;
  public onZombieKilled: ((spec: ZombieSpec, killerFaction: FactionId) => void) | null = null;
  /** Optional callback invoked when infected land stagger/grab-slow/knockback hits on PLAYER_IMMUNE */
  public onHitPlayer: ((stagger: number, slowDuration?: number, knockDir?: THREE.Vector3) => void) | null = null;

  private readonly _onSpitImpact = (impactPos: THREE.Vector3): void => {
    this.vfx.spawnAcidPool(impactPos.x, impactPos.z, 2.75, 6.5);
    this.vfx.spawnBurst(impactPos, 0x62ff2e, 14, 5.2, 1.15);
    this.audio.playAcidSplash(impactPos);
    // Immediate splash damage on direct glob hit (dodging the visible predicted arc avoids this!)
    for (let i = 0; i < this.factions.actors.length; i++) {
      const cand = this.factions.actors[i];
      if (!cand.alive || !this.factions.areHostile('INFECTED', cand.faction)) continue;
      if (Math.abs(cand.position.y - impactPos.y) > 2.2) continue;
      const dx = cand.position.x - impactPos.x;
      const dz = cand.position.z - impactPos.z;
      if (dx * dx + dz * dz <= 2.0 * 2.0) {
        cand.takeDamage(22, 'INFECTED', 'Bio-Spitter Acid', impactPos, false, 0.25);
      }
    }
  };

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

  private maxActiveCap: number = HARD_PERF_LIMITS.MAX_ACTIVE_ZOMBIES;

  public get activeCount(): number {
    let n = 0;
    for (let i = 0; i < this.agents.length; i++) if (this.agents[i].alive) n++;
    return n;
  }

  /**
   * Updates the active infected cap cleanly at runtime across Low/Medium/High/Ultra tiers (1..42).
   */
  public setMaxActiveCap(cap: number): void {
    this.maxActiveCap = Math.max(1, Math.min(HARD_PERF_LIMITS.MAX_ACTIVE_ZOMBIES, Math.floor(cap)));
  }

  public getMaxActiveCap(): number {
    return this.maxActiveCap;
  }

  /**
   * Marks tiny emissive/hidden submeshes (captured at spawn before occlusion culling) so tier toggles never enable shadows on them.
   */
  private markZombieNonShadowMeshes(rigged: RiggedActorInstance): void {
    rigged.root.traverse((obj) => {
      if (!(obj as THREE.Mesh).isMesh) return;
      if (obj.name === 'stalker_eyes' || !obj.visible) {
        obj.userData.neverCastShadow = true;
      }
    });
  }

  private applyZombieShadowCasting(rigged: RiggedActorInstance, enabled: boolean): void {
    rigged.root.traverse((obj) => {
      if (!(obj as THREE.Mesh).isMesh) return;
      obj.castShadow = obj.userData.neverCastShadow ? false : enabled;
    });
  }

  /**
   * Live-toggles shadow casting on non-boss infected across quality tiers (bosses ALWAYS cast shadows).
   * Always traverses active agents so newly attached gear/props stay synchronized even when the flag is unchanged.
   */
  public setCrowdShadowCasting(enabled: boolean): void {
    const next = !this.isMobileDevice && Boolean(enabled);
    this.crowdCastShadow = next;
    for (let i = 0; i < this.agents.length; i++) {
      const z = this.agents[i];
      if (!z.rigged) continue;
      this.applyZombieShadowCasting(z.rigged, z.spec.isBoss ? true : next);
    }
  }

  /**
   * Feeds player's active flashlight beam to ZombieManager so Night Stalkers duck & flank when illuminated.
   */
  public setFlashlightState(on: boolean, pos: THREE.Vector3, dir: THREE.Vector3): void {
    this._flashlightOn = on;
    this._flashlightPos.copy(pos);
    this._flashlightDir.copy(dir);
    const lenSq = this._flashlightDir.lengthSq();
    if (lenSq > 0.0001) {
      this._flashlightDir.divideScalar(Math.sqrt(lenSq));
    }
  }

  /**
   * Recycles the most distant non-boss infected (preferring Shamblers) so Specimen-0 Phase 2 summons
   * or boss spawns NEVER silently drop when pool is at active tier cap (`this.maxActiveCap`).
   */
  public freePoolSlotsForSummon(needed: number, nearPos: THREE.Vector3): void {
    let toFree = this.activeCount + needed - this.maxActiveCap;
    while (toFree > 0) {
      let victimIdx = -1;
      let bestScore = -1;
      for (let i = 0; i < this.agents.length; i++) {
        const a = this.agents[i];
        if (!a.alive || a.spec.isBoss) continue;
        const dx = a.position.x - nearPos.x;
        const dz = a.position.z - nearPos.z;
        const distSq = dx * dx + dz * dz;
        // Strongly prefer recycling distant Shamblers over special infected
        const score = distSq + (a.spec.id === 'shambler' ? 100000 : 0);
        if (score > bestScore) {
          bestScore = score;
          victimIdx = i;
        }
      }
      if (victimIdx < 0) break;
      this.removeAgentAt(victimIdx);
      toFree--;
    }
  }

  /**
   * Recycles non-boss infected further than `maxDistM` from the player (Open World encounter streaming).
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

  public async spawn(
    category: ZombieCategoryId,
    pos: THREE.Vector3,
    forceRecycleIfFull = false
  ): Promise<ZombieAgent | null> {
    if (this.activeCount >= this.maxActiveCap) {
      if (category === 'specimen0' || forceRecycleIfFull) {
        this.freePoolSlotsForSummon(1, pos);
      } else {
        return null;
      }
    }

    const gen = this.spawnGeneration;
    const spec = ZOMBIE_SPECS[category];
    const gltf = await this.assets.loadGLTF(spec.modelUrl);
    if (gen !== this.spawnGeneration) return null;

    // Re-check pool cap after async GLTF yield
    if (this.activeCount >= this.maxActiveCap) {
      if (category === 'specimen0' || forceRecycleIfFull) {
        this.freePoolSlotsForSummon(1, pos);
      } else {
        return null;
      }
    }

    const archetype = category === 'brute' || category === 'specimen0' ? 'mutant' : 'zombie';
    const spawnYaw = Math.random() * Math.PI * 2;
    const seedPhase = Math.random() * Math.PI * 2;

    const rigged = this.assets.instantiateRiggedActor(gltf, {
      tint: spec.bodyTint,
      emissive: 0x000000,
      emissiveIntensity: 0.0,
      scale: spec.scale,
      castShadow: this.crowdCastShadow || Boolean(spec.isBoss),
      isZombie: true,
      archetype,
      stripTinySubmeshes: this.isMobileDevice && !spec.isBoss,
      modelUrl: spec.modelUrl
    });
    this.assets.decorateZombie(rigged, spec);
    this.markZombieNonShadowMeshes(rigged);
    this.applyZombieShadowCasting(rigged, this.crowdCastShadow || Boolean(spec.isBoss));
    rigged.root.position.copy(pos);
    rigged.root.rotation.y = spawnYaw;
    // Immediately advance mixer by 1 frame so freshly spawned infected NEVER stand in T-pose on frame 0 or in cutscenes!
    rigged.mixer.update(0.016);
    this.assets.applyZombieHunchPose(rigged, spec.id, this.elapsedSec, seedPhase, 0);
    this.scene.add(rigged.root);

    const id = `zom_${++this.idCounter}`;
    const position = pos.clone();
    const forward = new THREE.Vector3(Math.sin(spawnYaw), 0, Math.cos(spawnYaw));

    const agent: ZombieAgent = {
      id,
      spec,
      rigged,
      actor: null as unknown as CombatActor,
      position,
      forward,
      yaw: spawnYaw,
      hp: spec.maxHp,
      maxHp: spec.maxHp,
      alive: true,
      state: 'ROAM',
      targetActor: null,
      hasTargetLos: false,
      losLostTimer: 0,
      lastKnownTargetPos: pos.clone(),
      investigatePos: pos.clone(),
      waypoint: pos.clone(),
      repathTimer: 0,
      sensorTimer: Math.random() * 0.2,
      attackCooldown: 0.4,
      staggerTimer: 0,
      disorientTimer: 0,
      chargeTimer: 1.5,
      chargeWindupTimer: 0,
      chargeActiveTimer: 0,
      chargeDir: new THREE.Vector3(0, 0, 1),
      chargeHitApplied: false,
      shockwaveCooldown: 2.5,
      stalkerClickTimer: 1.2 + Math.random() * 1.5,
      stalkerDuckTimer: 0,
      stalkerDuckBlend: 0,
      flankSign: Math.random() > 0.5 ? 1 : -1,
      flankSwitchTimer: 2.2 + Math.random() * 2.0,
      vaultTimer: 0,
      vaultDuration: 0.45,
      vaultCooldown: 0,
      phase2Triggered: false,
      deathTimer: 0,
      currentAnim: 'idle',
      roamCenter: pos.clone(),
      seedPhase,
      lungeTimer: 0,
      meleePending: false,
      meleeElapsed: 0,
      meleeTarget: null,
      meleeLungeDirX: 0,
      meleeLungeDirZ: 1,
      pounceWindupTimer: 0,
      pounceActiveTimer: 0,
      pounceCooldown: 1.4 + Math.random() * 1.2,
      pounceHitApplied: false,
      pounceDirX: 0,
      pounceDirZ: 1,
      hitFlinchTimer: 0,
      hitFlinchDuration: 0.18,
      hitFlinchCooldown: 0,
      hitFlinchSign: 1,
      aggroHowlCooldown: 0,
      prevTargetX: pos.x,
      prevTargetZ: pos.z,
      targetVelX: 0,
      targetVelZ: 0,
      targetVelValid: false,
      roarTimer: 0,
      hitFlashTimer: 0,
      vocalTimer: 2.4 + Math.random() * 5.0,
      lastCheckX: pos.x,
      lastCheckZ: pos.z,
      stuckCheckTimer: 0.55,
      stuckAccum: 0,
      investigateTimer: 0,
      roamTimer: 5.5 + Math.random() * 3.0,
      unstickTimer: 0,
      unstickDirX: 0,
      unstickDirZ: 0,
      needsInitialRoam: true,
      animSkipAccum: 0,
      animLodFlip: false,
      animLodPhase: this.idCounter % 6,
      deathReported: false,
      verticalVel: 0,
      isFalling: false,
      stallTimer: 0
    };

    const actor: CombatActor = {
      id,
      name: spec.name,
      faction: 'INFECTED',
      position: agent.position,
      forward: agent.forward,
      hp: agent.hp,
      maxHp: agent.maxHp,
      alive: true,
      height: 1.75 * spec.scale,
      radius: 0.44 * spec.scale,
      isBoss: spec.isBoss,
      activeDisorientTimer: 0,
      stunTimer: 0,
      weakspotMultiplier: spec.id === 'brute' ? (spec.backWeakspotMult ?? 1.65) : 1.0,
      bossPhase: spec.isBoss ? 1 : undefined,
      bossStatusLabel: spec.isBoss ? 'PHASE 1 — APEX TYRANT' : undefined,
      applyDisorient: (duration: number) => {
        agent.disorientTimer = Math.max(agent.disorientTimer, duration);
        agent.actor.activeDisorientTimer = agent.disorientTimer;
      },
      applyStun: (duration: number) => {
        const eff = agent.spec.isBoss ? duration * 0.45 : duration;
        agent.staggerTimer = Math.max(agent.staggerTimer, eff);
        agent.actor.stunTimer = agent.staggerTimer;
        if (eff >= 0.25) {
          agent.meleePending = false;
          agent.pounceWindupTimer = 0;
          if (agent.pounceActiveTimer > 0 || agent.vaultTimer > 0) {
            agent.pounceActiveTimer = 0;
            agent.vaultTimer = 0;
            agent.isFalling = true;
            agent.verticalVel = Math.min(agent.verticalVel, -1.8);
          }
        }
      },
      takeDamage: (amount, attackerFaction, attackerName, hitPos, isHeadshot, stagger = 0, attacker) => {
        this.damageAgent(agent, amount, attackerFaction, attackerName, hitPos, Boolean(isHeadshot), stagger, attacker);
      }
    };
    agent.actor = actor;

    // Immediately assign a valid initial prowl target so freshly spawned zombies begin moving on frame 1!
    if (this._physics) {
      this.pickInitialRoamPoint(agent, this._physics);
      agent.needsInitialRoam = false;
    } else if (pos.y > 2.0) {
      agent.investigatePos.set(
        pos.x + (Math.random() - 0.5) * 16,
        pos.y,
        pos.z + (Math.random() - 0.5) * 6
      );
    } else {
      const toLen = Math.hypot(-pos.x, -pos.z);
      const baseAng = toLen > 2.0 ? Math.atan2(-pos.z, -pos.x) : Math.random() * Math.PI * 2;
      const ang = baseAng + (Math.random() - 0.5) * 1.1;
      const step = 12 + Math.random() * 10;
      agent.investigatePos.set(pos.x + Math.cos(ang) * step, pos.y, pos.z + Math.sin(ang) * step);
    }

    if (category === 'specimen0') {
      this.audio.playBossAlert();
    }

    this.factions.registerActor(actor);
    this.agents.push(agent);
    return agent;
  }

  private damageAgent(
    agent: ZombieAgent,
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
    let isWeakspotHit = false;

    // Directional rear/neck check (for Armored Brute back weakspot & Specimen-0 Phase 2 dorsal spines)
    let fromBehind = false;
    if (attacker) {
      const dx = attacker.position.x - agent.position.x;
      const dz = attacker.position.z - agent.position.z;
      const len = Math.hypot(dx, dz);
      if (len > 0.1) {
        const dot = (dx / len) * agent.forward.x + (dz / len) * agent.forward.z;
        fromBehind = dot < -0.25;
      }
    } else {
      const hx = hitPos.x - agent.position.x;
      const hz = hitPos.z - agent.position.z;
      const dot = hx * agent.forward.x + hz * agent.forward.z;
      fromBehind = dot < -0.05;
    }

    const relY = hitPos.y - agent.position.y;

    if (agent.spec.id === 'brute') {
      // Armored Brute: 1.65x back/neck weakspot vs 0.65x frontal torso armor!
      const isNeckOrBack = fromBehind || (relY >= agent.actor.height * 0.72 && relY <= agent.actor.height * 0.92);
      if (isNeckOrBack) {
        dmg *= agent.spec.backWeakspotMult ?? 1.65;
        isWeakspotHit = true;
      } else if (!isHeadshot) {
        dmg *= agent.spec.frontalArmorMult ?? 0.65;
      }
    } else if (agent.spec.id === 'specimen0' && agent.phase2Triggered) {
      // Specimen-0 Phase 2: exposed glowing dorsal weakpoints take 1.6x damage!
      if (fromBehind || relY >= agent.actor.height * 0.62) {
        dmg *= agent.spec.backWeakspotMult ?? 1.6;
        isWeakspotHit = true;
      }
    } else if (agent.spec.id === 'spitter' && isHeadshot) {
      // Bio-Spitter throat-sac rupture: bonus crit damage + 1.2s stagger!
      dmg *= 1.35;
      isWeakspotHit = true;
      agent.staggerTimer = Math.max(agent.staggerTimer, 1.2);
      agent.actor.stunTimer = agent.staggerTimer;
      agent.meleePending = false;
      this.vfx.spawnBurst(hitPos, 0x77ff22, 16, 6.0, 1.25);
    }

    agent.hp -= dmg;
    agent.actor.hp = Math.max(0, agent.hp);
    agent.hitFlashTimer = 0.12;
    this.assets.setActorHitFlash(agent.rigged, true, agent.spec.id === 'spitter' ? 'acid' : 'crimson');

    // Punchy per-zombie upper-torso hit-flinch recoil on bullet impacts (per-zombie cooldown prevents stunlocking Brutes!)
    if (agent.hp > 0 && agent.hitFlinchCooldown <= 0 && dmg >= 6) {
      const flinchDur = isHeadshot || isWeakspotHit ? 0.22 : 0.18;
      agent.hitFlinchDuration = flinchDur;
      agent.hitFlinchTimer = flinchDur;
      agent.hitFlinchCooldown = agent.spec.isBoss
        ? 1.15
        : agent.spec.id === 'brute'
        ? 0.85
        : 0.42;
      agent.hitFlinchSign = Math.random() > 0.5 ? 1 : -1;
    }

    if (isWeakspotHit) {
      this.vfx.spawnBurst(hitPos, agent.spec.id === 'spitter' ? 0x88ff33 : 0xff3b1f, 14, 5.6, 1.15);
    } else if (agent.spec.id === 'brute' && !isHeadshot) {
      // Chitinous frontal armor deflection spark
      this.vfx.spawnBurst(hitPos, 0xc4a878, 5, 4.4, 0.7);
    } else {
      this.vfx.spawnBurst(hitPos, agent.spec.id === 'spitter' ? 0x62ff2e : 0x7a1216, isHeadshot ? 11 : 6, 4.6, isHeadshot ? 1.1 : 0.8);
    }

    if (stagger >= 0.7 && !agent.spec.isBoss) {
      const heavyDur = agent.spec.id === 'brute' ? 0.24 : 0.36;
      agent.staggerTimer = Math.max(agent.staggerTimer, heavyDur);
      agent.actor.stunTimer = agent.staggerTimer;
      // Heavy stagger (shotgun blast / melee bash) cleanly interrupts telegraphed claw windups & mid-air pounces!
      if (agent.spec.id !== 'brute') {
        agent.meleePending = false;
        agent.pounceWindupTimer = 0;
        if (agent.pounceActiveTimer > 0 || agent.vaultTimer > 0) {
          agent.pounceActiveTimer = 0;
          agent.vaultTimer = 0;
          agent.isFalling = true;
          agent.verticalVel = Math.min(agent.verticalVel, -1.8);
        }
      }
    }

    // Immediate aggro onto exact attacker (fallback nearest living actor of attackerFaction — NEVER .find() across 160m!)
    if (agent.hp > 0) {
      const aggroTarget =
        attacker && attacker.alive
          ? attacker
          : this.factions.findNearestHostileOfFaction(agent.position, attackerFaction);

      if (aggroTarget) {
        const shouldSwitch =
          !agent.targetActor ||
          !agent.targetActor.alive ||
          agent.position.distanceToSquared(aggroTarget.position) <
            agent.position.distanceToSquared(agent.targetActor.position) * 0.85;
        if (shouldSwitch) {
          agent.targetActor = aggroTarget;
          agent.hasTargetLos = true;
          agent.losLostTimer = 0;
          agent.lastKnownTargetPos.copy(aggroTarget.position);
          if (agent.state !== 'CHARGE') {
            agent.state = 'CHASE';
          }
        }
      }

      // Specimen-0 Phase 2 (< 50% HP): ignite glowing dorsal weakpoints + roar + guaranteed 4 Rabid Sprinters!
      if (agent.spec.id === 'specimen0' && !agent.phase2Triggered && agent.hp < agent.maxHp * 0.5) {
        agent.phase2Triggered = true;
        agent.actor.bossPhase = 2;
        agent.actor.weakspotMultiplier = agent.spec.backWeakspotMult ?? 1.6;
        agent.actor.bossStatusLabel = 'PHASE 2 — DORSAL WEAKPOINTS EXPOSED';
        agent.roarTimer = 1.25;
        agent.rigged.playAction('roar', 0.10, true);
        this.igniteSpecimen0DorsalSpines(agent);
        this.audio.playZombieVocal('boss_roar', agent.position);
        this.audio.playBossAlert();
        this.vfx.spawnBurst(agent.position, 0xff2244, 24, 8.5, 1.6);
        this.vfx.spawnShockwaveRing(agent.position, 7.0, 0xff2244, 0.6);

        // Guarantee pool room for 4 Rabid Sprinters by recycling distant Shamblers if at cap!
        this.freePoolSlotsForSummon(4, agent.position);
        if (this.onBossPhase2) {
          this.onBossPhase2(agent.position);
        } else {
          for (let s = 0; s < 4; s++) {
            const ang = (s / 4) * Math.PI * 2;
            this._spawnTmp.set(
              agent.position.x + Math.cos(ang) * 4.5,
              agent.position.y,
              agent.position.z + Math.sin(ang) * 4.5
            );
            void this.spawn('sprinter', this._spawnTmp, true);
          }
        }
      }
      return;
    }

    // Strict guard against multi-kill double-counting (shotgun pellets / re-entrant splash / AoE)
    if (!agent.alive || agent.deathReported) return;
    agent.alive = false;
    agent.actor.alive = false;
    agent.deathReported = true;
    agent.meleePending = false;
    agent.pounceWindupTimer = 0;
    agent.pounceActiveTimer = 0;
    agent.vaultTimer = 0;
    agent.chargeWindupTimer = 0;
    agent.chargeActiveTimer = 0;
    agent.state = 'DEAD';
    agent.deathTimer = 3.4;
    agent.rigged.playAction('death', 0.12, true);
    this.audio.playZombieVocal('death_rattle', agent.position);
    if (agent.spec.id === 'spitter' && isHeadshot) {
      // Ruptured throat sac leaves a small corrosive puddle on death
      this.vfx.spawnAcidPool(agent.position.x, agent.position.z, 2.0, 4.0);
    }
    this.factions.reportKill(attackerName, attackerFaction, agent.spec.name, 'INFECTED');
    this.onZombieKilled?.(agent.spec, attackerFaction);
  }

  private igniteSpecimen0DorsalSpines(agent: ZombieAgent): void {
    const spine = agent.rigged.spine2Bone;
    if (!spine) return;
    spine.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh || !mesh.material) return;
      const mat = mesh.material as THREE.MeshStandardMaterial;
      if (mat.emissive) {
        // Clone once if shared so we never mutate shared archetype materials
        if (mat.userData?.sharedMaterial) {
          const cloned = mat.clone();
          cloned.userData = { ...cloned.userData, sharedMaterial: false };
          cloned.emissive.setHex(0xff1e38);
          cloned.emissiveIntensity = 2.6;
          mesh.material = cloned;
        } else {
          mat.emissive.setHex(0xff1e38);
          mat.emissiveIntensity = 2.6;
        }
      }
    });
  }

  public update(dt: number, physics: PhysicsWorld): void {
    this._physics = physics;
    this.elapsedSec += dt;
    this.animLodFrame = (this.animLodFrame + 1) % 60000;

    // Build O(N) zero-allocation spatial hash grid for non-stacking horde crowd separation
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
        const groundY = physics.getGroundHeight(a.position.x, a.position.z);
        if (a.rigged.root.position.y - groundY > 0.06) {
          a.verticalVel = Math.max(-24, a.verticalVel - ZOMBIE_FALL_GRAVITY * dt);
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
            // Graceful fallback if death clip ever failed to load
            a.rigged.root.rotation.x = THREE.MathUtils.lerp(a.rigged.root.rotation.x, -Math.PI * 0.48, Math.min(1, dt * 6));
          }
        }
        if (a.deathTimer <= 0) {
          this.removeAgentAt(i);
        }
        continue;
      }

      // Sync external stun/disorient writes from CombatActor (e.g. Elena's shock-wire trap or Talia's chem shroud)
      if ((a.actor.stunTimer ?? 0) > a.staggerTimer) {
        a.staggerTimer = a.actor.stunTimer!;
      }
      if ((a.actor.activeDisorientTimer ?? 0) > a.disorientTimer) {
        a.disorientTimer = a.actor.activeDisorientTimer!;
      }

      a.attackCooldown = Math.max(0, a.attackCooldown - dt);
      a.staggerTimer = Math.max(0, a.staggerTimer - dt);
      a.disorientTimer = Math.max(0, a.disorientTimer - dt);
      a.chargeTimer = Math.max(0, a.chargeTimer - dt);
      a.shockwaveCooldown = Math.max(0, a.shockwaveCooldown - dt);
      a.pounceCooldown = Math.max(0, a.pounceCooldown - dt);
      a.hitFlinchTimer = Math.max(0, a.hitFlinchTimer - dt);
      a.hitFlinchCooldown = Math.max(0, a.hitFlinchCooldown - dt);
      a.aggroHowlCooldown = Math.max(0, a.aggroHowlCooldown - dt);
      a.lungeTimer = Math.max(0, a.lungeTimer - dt);
      if (a.lungeTimer <= 0) {
        a.meleePending = false;
        a.meleeElapsed = 0;
        a.meleeTarget = null;
      }
      const wasRoaring = a.roarTimer > 0;
      a.roarTimer = Math.max(0, a.roarTimer - dt);
      a.stalkerDuckTimer = Math.max(0, a.stalkerDuckTimer - dt);
      a.stalkerDuckBlend = THREE.MathUtils.lerp(
        a.stalkerDuckBlend,
        a.stalkerDuckTimer > 0 ? 1 : 0,
        Math.min(1, dt * 14)
      );
      a.vaultCooldown = Math.max(0, a.vaultCooldown - dt);
      a.flankSwitchTimer -= dt;
      if (a.flankSwitchTimer <= 0) {
        a.flankSign *= -1;
        a.flankSwitchTimer = 2.0 + Math.random() * 2.2;
      }

      // Check hostile Bio-Chem shroud disorientation (Dr. Talia's active perk)
      if (this.factions.isPointInHostileChemShroud(a.position, 'INFECTED')) {
        a.disorientTimer = Math.max(a.disorientTimer, 1.6);
      }

      a.actor.stunTimer = a.staggerTimer;
      a.actor.activeDisorientTimer = a.disorientTimer;

      // Zero-alloc cached archetype hit-flash material restoration
      if (a.hitFlashTimer > 0) {
        a.hitFlashTimer = Math.max(0, a.hitFlashTimer - dt);
        if (a.hitFlashTimer <= 0) {
          this.assets.setActorHitFlash(a.rigged, false);
        }
      }

      // Ensure frame-1 freshly spawned zombies have a physics-validated initial roam point
      if (a.needsInitialRoam) {
        a.needsInitialRoam = false;
        if (a.state === 'ROAM' && !a.targetActor) {
          this.pickInitialRoamPoint(a, physics);
        }
      }

      // 5 Hz staggered perception pipeline (squared distance -> FOV dot -> smoke -> three-mesh-bvh raycast)
      a.sensorTimer -= dt;
      if (a.sensorTimer <= 0) {
        a.sensorTimer = 0.2;
        this.runPerception(a, physics);
      }

      // Track LOS loss timeout & smooth target velocity (for Bio-Spitter velocity-leading acid prediction!)
      if (a.targetActor && a.targetActor.alive) {
        if (a.hasTargetLos && dt > 1e-4) {
          if (a.targetVelValid) {
            const instVx = THREE.MathUtils.clamp((a.targetActor.position.x - a.prevTargetX) / dt, -12, 12);
            const instVz = THREE.MathUtils.clamp((a.targetActor.position.z - a.prevTargetZ) / dt, -12, 12);
            const alpha = Math.min(1, dt * 8);
            a.targetVelX = THREE.MathUtils.lerp(a.targetVelX, instVx, alpha);
            a.targetVelZ = THREE.MathUtils.lerp(a.targetVelZ, instVz, alpha);
          } else {
            a.targetVelX = 0;
            a.targetVelZ = 0;
            a.targetVelValid = true;
          }
          a.prevTargetX = a.targetActor.position.x;
          a.prevTargetZ = a.targetActor.position.z;
        } else {
          a.targetVelValid = false;
          a.targetVelX *= 0.85;
          a.targetVelZ *= 0.85;
        }

        if (!a.hasTargetLos) {
          a.losLostTimer += dt;
          if (a.losLostTimer >= 4.5) {
            a.investigatePos.copy(a.lastKnownTargetPos);
            a.targetActor = null;
            a.losLostTimer = 0;
            a.chargeWindupTimer = 0;
            a.chargeActiveTimer = 0;
            a.pounceWindupTimer = 0;
            a.pounceActiveTimer = 0;
            a.targetVelValid = false;
            a.state = 'INVESTIGATE';
            a.investigateTimer = 8.5;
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
        a.chargeWindupTimer = 0;
        a.chargeActiveTimer = 0;
        a.pounceWindupTimer = 0;
        a.pounceActiveTimer = 0;
        a.targetVelValid = false;
        a.state = 'ROAM';
        a.roamCenter.copy(a.position);
        a.roamTimer = 0;
      }

      if (a.staggerTimer > 0) {
        // Cleanly terminate any mid-air pounce / vault and drop smoothly under gravity onto groundY (no mid-air freeze!)
        a.chargeWindupTimer = 0;
        a.chargeActiveTimer = 0;
        a.pounceWindupTimer = 0;
        a.pounceActiveTimer = 0;
        a.vaultTimer = 0;
        a.unstickTimer = 0;
        a.stallTimer = 0;
        a.lastCheckX = a.position.x;
        a.lastCheckZ = a.position.z;
        a.stuckCheckTimer = 0.55;
        this.stepVerticalGrounding(a, dt, physics, true);
        a.rigged.root.position.copy(a.position);
        a.rigged.root.rotation.y = a.yaw;
        if (a.rigged.root.visible) {
          a.rigged.mixer.update(dt * 0.42);
          const staggerPulse = THREE.MathUtils.clamp(a.staggerTimer * 2.2, 0.35, 1.0);
          this.assets.applyZombieHunchPose(
            a.rigged,
            a.spec.id,
            this.elapsedSec,
            a.seedPhase,
            -0.45,
            a.stalkerDuckBlend,
            staggerPulse,
            a.hitFlinchSign,
            0
          );
        }
        continue;
      }

      // Night Stalker eerie wet-clicking audio cue when stalking within 8m
      if (a.spec.id === 'stalker') {
        a.stalkerClickTimer -= dt;
        if (a.stalkerClickTimer <= 0) {
          a.stalkerClickTimer = 1.45 + Math.random() * 1.35;
          if (a.targetActor && a.targetActor.alive) {
            const cdx = a.targetActor.position.x - a.position.x;
            const cdz = a.targetActor.position.z - a.position.z;
            if (cdx * cdx + cdz * cdz <= 8.2 * 8.2) {
              this.audio.playZombieVocal('stalker_click', a.position);
            }
          }
        }
      }

      // Throttled atmospheric proximity vocals (eerie groans, wet clicks, gurgles) within 22m of player!
      a.vocalTimer -= dt;
      if (a.vocalTimer <= 0) {
        a.vocalTimer =
          a.spec.id === 'stalker'
            ? 3.8 + Math.random() * 3.0
            : a.spec.isBoss
            ? 5.0 + Math.random() * 4.0
            : 5.5 + Math.random() * 6.0;
        let nearPlayer = false;
        for (let p = 0; p < this.factions.actors.length; p++) {
          const cand = this.factions.actors[p];
          if (!cand.alive || cand.faction !== 'PLAYER_IMMUNE') continue;
          const pdx = cand.position.x - a.position.x;
          const pdz = cand.position.z - a.position.z;
          if (pdx * pdx + pdz * pdz <= 22 * 22) {
            nearPlayer = true;
            break;
          }
        }
        if (nearPlayer) {
          const vocalKind: ZombieVocalKind =
            a.spec.id === 'specimen0'
              ? 'boss_roar'
              : a.spec.id === 'brute'
              ? 'brute_roar'
              : a.spec.id === 'spitter'
              ? 'spitter_gurgle'
              : a.spec.id === 'stalker'
              ? 'stalker_click'
              : a.spec.id === 'sprinter'
              ? a.state === 'CHASE'
                ? 'sprinter_shriek'
                : 'attack_snarl'
              : 'shambler_groan';
          this.audio.playZombieVocal(vocalKind, a.position);
        }
      }

      const preMoveX = a.position.x;
      const preMoveZ = a.position.z;
      let desiredMovePos: THREE.Vector3 | null = null;
      let moveSpeed = a.spec.speed;
      let directChargeMove = false;
      let moved = false;
      let pounceVisualPhase = 0;

      // Disoriented (Bio-Chem shroud): stumble erratically at reduced speed and miss attacks
      if (a.disorientTimer > 0) {
        const wanderAng = this.elapsedSec * 2.6 + a.seedPhase * 3.0;
        this._flankPos.set(
          a.position.x + Math.cos(wanderAng) * 4.0,
          a.position.y,
          a.position.z + Math.sin(wanderAng) * 4.0
        );
        desiredMovePos = this._flankPos;
        moveSpeed = a.spec.speed * 0.45;
        a.chargeWindupTimer = 0;
        a.chargeActiveTimer = 0;
        a.pounceWindupTimer = 0;
        a.pounceActiveTimer = 0;
        a.meleePending = false;
      } else if (a.pounceWindupTimer > 0) {
        // Telegraphed 0.22s crouched leap-pounce windup coil (Rabid Sprinter / Night Stalker!)
        a.pounceWindupTimer = Math.max(0, a.pounceWindupTimer - dt);
        pounceVisualPhase = -Math.sin((1 - a.pounceWindupTimer / 0.22) * Math.PI * 0.5);
        if (a.targetActor && a.targetActor.alive) {
          this.facePoint(a, a.targetActor.position, dt * 14);
          const leadX = a.targetActor.position.x + a.targetVelX * 0.16 - a.position.x;
          const leadZ = a.targetActor.position.z + a.targetVelZ * 0.16 - a.position.z;
          const ld = Math.hypot(leadX, leadZ);
          if (ld > 0.1) {
            a.pounceDirX = leadX / ld;
            a.pounceDirZ = leadZ / ld;
          }
        }
        if (a.pounceWindupTimer <= 0) {
          a.pounceActiveTimer = 0.36;
          a.pounceHitApplied = false;
          a.rigged.playAction(
            a.rigged.actions.sprint ? 'sprint' : 'run',
            0.06,
            false,
            true,
            (a.seedPhase / (Math.PI * 2)) % 1
          );
          this.vfx.spawnBurst(a.position, 0x9c8b75, 6, 3.8, 0.75);
        }
        desiredMovePos = null;
      } else if (a.pounceActiveTimer > 0) {
        // Explosive 4.8m forward leap-pounce arc with outstretched claws (beats effortless backpedal kiting!)
        a.pounceActiveTimer = Math.max(0, a.pounceActiveTimer - dt);
        const pounceDist = a.spec.pounceRange ?? 4.8;
        const pounceSpd = pounceDist / 0.36; // ~13.3 m/s for Sprinter (4.8m over 0.36s!)
        directChargeMove = true;
        const progress = 1 - a.pounceActiveTimer / 0.36;
        pounceVisualPhase = Math.sin(progress * Math.PI);

        this._prevPos.copy(a.position);
        const stepDist = pounceSpd * dt;
        physics.resolveCircleMovement(
          a.position,
          a.pounceDirX * stepDist,
          a.pounceDirZ * stepDist,
          a.actor.radius,
          true
        );
        this.faceDirection(a, a.pounceDirX, a.pounceDirZ, dt * 16);
        moved = true;

        // Check mid-leap claw impact against any hostile!
        if (!a.pounceHitApplied) {
          for (let h = 0; h < this.factions.actors.length; h++) {
            const cand = this.factions.actors[h];
            if (!cand.alive || !this.factions.areHostile('INFECTED', cand.faction)) continue;
            if (Math.abs(cand.position.y - a.position.y) > 2.2) continue;
            const dx = cand.position.x - a.position.x;
            const dz = cand.position.z - a.position.z;
            const hitRad = a.actor.radius + cand.radius + 0.72;
            if (dx * dx + dz * dz <= hitRad * hitRad) {
              a.pounceHitApplied = true;
              a.pounceActiveTimer = 0;
              a.attackCooldown = a.spec.attackCooldown;
              a.pounceCooldown = 3.8;
              a.lungeTimer = 0.34;
              a.meleePending = false;
              a.rigged.playAction('attack', 0.05, true, true);
              const dmg = this.computeMeleeDamage(a, cand);
              cand.takeDamage(dmg, 'INFECTED', a.spec.name, cand.position, false, 0.55, a.actor);
              if (cand.faction === 'PLAYER_IMMUNE') {
                this._knockDir.set(a.pounceDirX, 0, a.pounceDirZ);
                this.onHitPlayer?.(0.55, 0.5, this._knockDir);
              }
              this.vfx.spawnBurst(cand.position, 0xa8161a, 10, 5.2, 0.95);
              this.audio.playZombieVocal('attack_snarl', a.position);
              break;
            }
          }
        }
        if (a.pounceActiveTimer <= 0 && !a.pounceHitApplied) {
          a.pounceCooldown = 3.2;
        }
      } else if (a.lungeTimer > 0) {
        // Active telegraphed 0.58s grounded two-handed feral claw swipe!
        // Forward lunge-step during windup -> strike apex (0.03s..0.30s) so plain walking backward can't trivially kite!
        a.meleeElapsed += dt;
        const activeTarget = a.meleeTarget && a.meleeTarget.alive ? a.meleeTarget : a.targetActor;
        if (activeTarget && activeTarget.alive) {
          this.facePoint(a, activeTarget.position, dt * 12);
          const dx = activeTarget.position.x - a.position.x;
          const dz = activeTarget.position.z - a.position.z;
          const d = Math.hypot(dx, dz);
          if (a.meleeElapsed < 0.24 && d > 0.1) {
            a.meleeLungeDirX = dx / d;
            a.meleeLungeDirZ = dz / d;
          }
          // Step forward during windup & slash into the target (stop cleanly at 1.05m nose-to-nose)
          if (a.meleeElapsed >= 0.03 && a.meleeElapsed <= 0.30 && d > 1.05 && a.spec.id !== 'spitter') {
            const lungeSpd =
              a.spec.id === 'sprinter' || a.spec.id === 'stalker'
                ? 5.8
                : a.spec.id === 'brute' || a.spec.id === 'specimen0'
                ? 4.4
                : 4.8;
            const step = Math.min(lungeSpd * dt, Math.max(0, d - 1.02));
            physics.resolveCircleMovement(
              a.position,
              a.meleeLungeDirX * step,
              a.meleeLungeDirZ * step,
              a.actor.radius,
              a.spec.canVault
            );
            directChargeMove = true;
            moved = true;
          }
        }

        // Apply melee hit damage at the exact 0.24s strike apex (telegraphed windup -> strike -> recovery, NOT frame 0!)
        if (a.meleePending && a.meleeElapsed >= 0.24) {
          a.meleePending = false;
          this.resolveMeleeStrikeApex(a, physics);
        }
        desiredMovePos = null;
      } else if (a.chargeWindupTimer > 0) {
        // Armored Brute / Specimen-0 0.65s telegraphed wind-up roar before straight bull-rush!
        a.chargeWindupTimer = Math.max(0, a.chargeWindupTimer - dt);
        if (a.targetActor && a.targetActor.alive) {
          this.facePoint(a, a.targetActor.position, dt * 10);
          const dx = a.targetActor.position.x - a.position.x;
          const dz = a.targetActor.position.z - a.position.z;
          const d = Math.hypot(dx, dz);
          if (d > 0.1) a.chargeDir.set(dx / d, 0, dz / d);
        }
        if (a.chargeWindupTimer <= 0) {
          a.chargeActiveTimer = a.spec.id === 'specimen0' ? 1.5 : 1.4;
          a.chargeHitApplied = false;
          a.roarTimer = 0;
          a.rigged.playAction(
            a.rigged.actions.sprint ? 'sprint' : 'run',
            0.08,
            false,
            true,
            (a.seedPhase / (Math.PI * 2)) % 1
          );
          this.vfx.spawnBurst(a.position, 0xd48b44, 10, 5.2, 1.0);
        }
        desiredMovePos = null;
      } else if (a.chargeActiveTimer > 0) {
        // Straight high-speed bull-rush along locked chargeDir (8.8 m/s Brute, 9.8 m/s Specimen-0!)
        a.chargeActiveTimer = Math.max(0, a.chargeActiveTimer - dt);
        moveSpeed = a.spec.chargeSpeed ?? 8.8;
        directChargeMove = true;

        this._prevPos.copy(a.position);
        const stepDist = moveSpeed * dt;
        physics.resolveCircleMovement(
          a.position,
          a.chargeDir.x * stepDist,
          a.chargeDir.z * stepDist,
          a.actor.radius,
          a.spec.canVault
        );
        this.faceDirection(a, a.chargeDir.x, a.chargeDir.z, dt * 14);
        moved = true;

        // Check bull-rush impact against any hostile in path!
        if (!a.chargeHitApplied) {
          for (let h = 0; h < this.factions.actors.length; h++) {
            const cand = this.factions.actors[h];
            if (!cand.alive || !this.factions.areHostile('INFECTED', cand.faction)) continue;
            if (Math.abs(cand.position.y - a.position.y) > 2.2) continue;
            const dx = cand.position.x - a.position.x;
            const dz = cand.position.z - a.position.z;
            const hitRad = a.actor.radius + cand.radius + 0.72;
            if (dx * dx + dz * dz <= hitRad * hitRad) {
              a.chargeHitApplied = true;
              a.chargeActiveTimer = 0;
              a.attackCooldown = a.spec.attackCooldown;
              a.lungeTimer = 0.58;
              a.meleeElapsed = 0.24;
              a.meleePending = false;
              a.rigged.playAction('attack', 0.06, true, true);
              const impactDmg = Math.round(a.spec.attackDamage * 1.25);
              cand.takeDamage(impactDmg, 'INFECTED', a.spec.name, cand.position, false, 1.0, a.actor);
              if (cand.faction === 'PLAYER_IMMUNE') {
                this.onHitPlayer?.(1.0, 0.55, a.chargeDir);
              }
              this.vfx.spawnBurst(cand.position, 0xff5522, 16, 7.0, 1.3);
              this.audio.playZombieVocal(a.spec.id === 'specimen0' ? 'boss_roar' : 'brute_roar', a.position);
              if (a.spec.id === 'specimen0') {
                this.triggerSpecimen0Shockwave(a, cand);
              } else if (a.spec.id === 'brute') {
                a.shockwaveCooldown = 4.2;
                this.triggerBruteSlamShockwave(a, cand);
              }
              break;
            }
          }
        }

        // Wall-slam self-stagger if charge is stopped dead by cover/wall
        const actualMoved = Math.hypot(a.position.x - this._prevPos.x, a.position.z - this._prevPos.z);
        if (stepDist > 0.04 && actualMoved < stepDist * 0.28 && !a.chargeHitApplied) {
          a.chargeActiveTimer = 0;
          a.staggerTimer = a.spec.isBoss ? 0.3 : 0.55;
          this.vfx.spawnBurst(a.position, 0xc2b29b, 10, 4.5, 1.0);
        }

        if (a.chargeActiveTimer <= 0) {
          a.state = 'CHASE';
        }
      } else if (a.targetActor && a.targetActor.alive) {
        const target = a.targetActor;
        const chaseDest = a.hasTargetLos ? target.position : a.lastKnownTargetPos;
        const dx = target.position.x - a.position.x;
        const dz = target.position.z - a.position.z;
        const dist = Math.hypot(dx, dz);
        const meleeReach = a.spec.meleeRange ?? (a.spec.id === 'spitter' ? 2.05 : a.spec.attackRange);
        const spitMin = a.spec.spitMinRange ?? 4.5;
        const sameLevel = Math.abs(target.position.y - a.position.y) < 2.2;

        // Shambler close-range feral frenzy aggro burst (3.4 -> 4.5 m/s within 11.5m!)
        if (a.spec.id === 'shambler' && a.spec.frenzySpeed && dist < 11.5) {
          const burstT = THREE.MathUtils.clamp((11.5 - dist) / 5.5, 0, 1);
          moveSpeed = THREE.MathUtils.lerp(a.spec.speed, a.spec.frenzySpeed, burstT);
        }

        // Instant close-quarters LOS verify so zombies standing right next to a target attack IMMEDIATELY!
        if (!a.hasTargetLos && dist <= meleeReach + 0.45 && sameLevel) {
          this._eyeFrom.set(a.position.x, a.position.y + 1.5, a.position.z);
          this._eyeTo.set(target.position.x, target.position.y + 1.35, target.position.z);
          if (physics.hasLineOfSight(this._eyeFrom, this._eyeTo)) {
            a.hasTargetLos = true;
            a.losLostTimer = 0;
            a.lastKnownTargetPos.copy(target.position);
          }
        }

        // Armored Brute / Specimen-0 telegraphed bull-rush initiation (3.8s Brute / 4.6s Boss cooldown!)
        if (a.spec.chargeSpeed && a.hasTargetLos && sameLevel && dist > 5.4 && dist < 18.0 && a.chargeTimer <= 0) {
          a.chargeTimer = a.spec.id === 'specimen0' ? 4.6 : 3.8;
          a.chargeWindupTimer = 0.62;
          a.roarTimer = 0.62;
          a.state = 'CHARGE';
          const invD = 1 / Math.max(0.1, dist);
          a.chargeDir.set(dx * invD, 0, dz * invD);
          a.rigged.playAction('roar', 0.08, true);
          this.audio.playZombieVocal(a.spec.id === 'specimen0' ? 'boss_roar' : 'brute_roar', a.position);
          this.vfx.spawnBurst(a.position, 0xd48b44, 8, 4.0, 0.9);
          desiredMovePos = null;
        } else if (
          (a.spec.id === 'sprinter' || a.spec.id === 'stalker') &&
          a.hasTargetLos &&
          sameLevel &&
          a.pounceCooldown <= 0 &&
          a.attackCooldown <= 0 &&
          dist >= 2.7 &&
          dist <= (a.spec.id === 'sprinter' ? 5.5 : 4.8)
        ) {
          // Telegraphed 4.8m Rabid Sprinter / Night Stalker leap-pounce!
          a.pounceWindupTimer = 0.22;
          const invD = 1 / Math.max(0.1, dist);
          a.pounceDirX = dx * invD;
          a.pounceDirZ = dz * invD;
          this.audio.playZombieVocal(a.spec.id === 'sprinter' ? 'sprinter_shriek' : 'stalker_click', a.position);
          desiredMovePos = null;
        } else if (a.spec.id === 'spitter') {
          // Bio-Spitter: strict 4.5m..19m velocity-leading parabolic acid lob, strict <= 2.05m close-quarters melee!
          if (a.hasTargetLos && dist >= spitMin && dist <= a.spec.attackRange) {
            this.facePoint(a, target.position, dt * 7);
            if (a.attackCooldown <= 0) {
              a.attackCooldown = a.spec.attackCooldown;
              a.lungeTimer = 0.42;
              a.meleeElapsed = 0;
              a.meleePending = false;
              a.rigged.playAction('attack', 0.08, true, true);
              this.launchSpitProjectile(a, target.position, physics);
            }
            desiredMovePos = null;
          } else if (dist <= meleeReach && sameLevel) {
            this.facePoint(a, target.position, dt * 9);
            if (a.attackCooldown <= 0) {
              this.beginTelegraphedMelee(a, target, dx, dz, dist, a.spec.attackCooldown * 0.58);
            }
            desiredMovePos = null;
          } else if (a.hasTargetLos && sameLevel && dist < spitMin && dist > meleeReach) {
            // Back off to optimal acid-spitting range (or close if backed into wall)
            const inv = 1 / Math.max(0.1, dist);
            this._flankPos.set(
              a.position.x - dx * inv * 4.5,
              a.position.y,
              a.position.z - dz * inv * 4.5
            );
            desiredMovePos = this._flankPos;
            moveSpeed = a.spec.speed * 0.9;
          } else {
            desiredMovePos = chaseDest;
          }
        } else if (dist <= meleeReach + 0.35 && a.hasTargetLos && sameLevel) {
          // Initiate telegraphed 0.58s grounded feral two-handed claw swipe (strike lands at 0.24s apex!)
          this.facePoint(a, target.position, dt * 10);
          if (a.attackCooldown <= 0) {
            this.beginTelegraphedMelee(a, target, dx, dz, dist, a.spec.attackCooldown);
            desiredMovePos = null;
          } else if (dist > meleeReach * 0.72) {
            // Keep pressing aggressively into melee range during short cooldown instead of freezing dead!
            desiredMovePos = chaseDest;
            moveSpeed = a.spec.speed * 0.85;
          } else {
            desiredMovePos = null;
          }
        } else if (a.spec.id === 'stalker' && a.hasTargetLos) {
          // Night Stalker shadow flanker + skeletal flashlight duck-and-flank reaction!
          if (this.isStalkerInFlashlightCone(a, physics)) {
            a.stalkerDuckTimer = 0.65;
            const perpX = -this._flashlightDir.z * a.flankSign;
            const perpZ = this._flashlightDir.x * a.flankSign;
            this._flankPos.set(
              a.position.x + perpX * 6.0 - this._flashlightDir.x * 1.5,
              a.position.y,
              a.position.z + perpZ * 6.0 - this._flashlightDir.z * 1.5
            );
            desiredMovePos = this._flankPos;
            moveSpeed = a.spec.speed * 1.2;
            if (a.stalkerClickTimer > 0.4) {
              a.stalkerClickTimer = 0.15;
            }
          } else if (dist > 2.5 && dist < 16.0) {
            // Aggressive lateral curve straight toward target's rear arc for 45-dmg backstab!
            const rx = -target.forward.z;
            const rz = target.forward.x;
            const flankSpread = Math.min(4.6, dist * 0.48);
            const fx = target.position.x - target.forward.x * 2.1 + rx * a.flankSign * flankSpread;
            const fz = target.position.z - target.forward.z * 2.1 + rz * a.flankSign * flankSpread;
            const fgy = physics.getGroundHeight(fx, fz);
            if (!this.isCircleBlocked(physics, fx, fgy, fz, a.actor.radius + 0.2, true)) {
              this._flankPos.set(fx, fgy, fz);
              desiredMovePos = this._flankPos;
            } else {
              desiredMovePos = chaseDest;
            }
          } else {
            desiredMovePos = chaseDest;
          }
        } else if (a.hasTargetLos && sameLevel && dist > 2.5 && dist < 14.5) {
          // Pack Encirclement Flank Slots: fan packmates into staggered angular approach lanes around target
          // instead of marching single-file down one bullet line!
          let slotRank = 0;
          for (let j = 0; j < i; j++) {
            const other = this.agents[j];
            if (other.alive && other.targetActor === target && other.spec.id !== 'spitter') {
              slotRank++;
            }
          }
          const flankAng = PACK_FLANK_ANGLES[slotRank % PACK_FLANK_ANGLES.length];
          if (Math.abs(flankAng) > 0.05) {
            const baseAng = Math.atan2(a.position.z - target.position.z, a.position.x - target.position.x);
            const approachAng = baseAng + flankAng * 0.65;
            const offsetRad = THREE.MathUtils.clamp(dist * 0.46, 1.85, 4.8);
            const fx = target.position.x + Math.cos(approachAng) * offsetRad;
            const fz = target.position.z + Math.sin(approachAng) * offsetRad;
            const fgy = physics.getGroundHeight(fx, fz);
            if (!this.isCircleBlocked(physics, fx, fgy, fz, a.actor.radius + 0.2, a.spec.canVault)) {
              this._flankPos.set(fx, fgy, fz);
              desiredMovePos = this._flankPos;
            } else {
              desiredMovePos = chaseDest;
            }
          } else {
            desiredMovePos = chaseDest;
          }
        } else {
          desiredMovePos = chaseDest;
        }
      } else if (a.state === 'INVESTIGATE') {
        a.investigateTimer -= dt;
        const dist = Math.hypot(a.investigatePos.x - a.position.x, a.investigatePos.z - a.position.z);
        if (dist < 2.4 || a.investigateTimer <= 0) {
          a.state = 'ROAM';
          a.roamCenter.copy(a.position);
          a.investigateTimer = 0;
          this.pickClearRoamPoint(a, physics, a.investigatePos, false);
          a.roamTimer = 5.5 + Math.random() * 3.0;
          a.repathTimer = 0;
          desiredMovePos = a.investigatePos;
          moveSpeed = a.spec.speed * 0.8;
        } else {
          desiredMovePos = a.investigatePos;
          moveSpeed = a.spec.speed * 0.94;
        }
      } else {
        // Actively prowl across arena bounds (dynamic bounds + obstacle validation + combat-lane drift!)
        a.roamTimer -= dt;
        const d = Math.hypot(a.investigatePos.x - a.position.x, a.investigatePos.z - a.position.z);
        if (d < 2.5 || a.roamTimer <= 0) {
          this.pickClearRoamPoint(a, physics, a.investigatePos, false);
          a.roamTimer = 5.5 + Math.random() * 3.0;
          a.repathTimer = 0;
        }
        desiredMovePos = a.investigatePos;
        moveSpeed = a.spec.speed * 0.72;
      }

      // Move along navcat path waypoint (with lateral unstick tangent & partial-path anti-freeze!)
      if (!directChargeMove && desiredMovePos) {
        if (a.unstickTimer > 0) {
          a.unstickTimer = Math.max(0, a.unstickTimer - dt);
          physics.resolveCircleMovement(
            a.position,
            a.unstickDirX * moveSpeed * dt,
            a.unstickDirZ * moveSpeed * dt,
            a.actor.radius,
            a.spec.canVault
          );
          this.faceDirection(a, a.unstickDirX, a.unstickDirZ, dt * 8);
          moved = true;
          if (a.unstickTimer <= 0) {
            this.invalidateNavCache(a.id);
            a.repathTimer = 0;
            a.lastCheckX = a.position.x;
            a.lastCheckZ = a.position.z;
            a.stuckCheckTimer = 0.55;
          }
        } else {
          a.repathTimer -= dt;
          if (a.repathTimer <= 0) {
            a.repathTimer = 0.42;
            this.nav.computeNextWaypoint(a.position, desiredMovePos, a.waypoint, a.spec.canVault, a.id);
          }
          const tx = a.waypoint.x - a.position.x;
          const tz = a.waypoint.z - a.position.z;
          const len = Math.hypot(tx, tz);
          const destDx = desiredMovePos.x - a.position.x;
          const destDz = desiredMovePos.z - a.position.z;
          const destDist = Math.hypot(destDx, destDz);

          if (len <= 0.22 && destDist > 2.2) {
            // Partial-path freeze guard: never idle-freeze when navcat truncates near current position!
            if (a.state === 'ROAM' || a.state === 'INVESTIGATE') {
              this.pickClearRoamPoint(a, physics, a.investigatePos, true);
              this.invalidateNavCache(a.id);
              a.repathTimer = 0.42;
              if (a.state === 'INVESTIGATE') a.investigateTimer = 8.5;
              else a.roamTimer = 5.5 + Math.random() * 3.0;
              desiredMovePos = a.investigatePos;
              this.nav.computeNextWaypoint(a.position, desiredMovePos, a.waypoint, a.spec.canVault, a.id);
              const ntx = a.waypoint.x - a.position.x;
              const ntz = a.waypoint.z - a.position.z;
              const nlen = Math.hypot(ntx, ntz);
              if (nlen > 0.15) {
                const nx = ntx / nlen;
                const nz = ntz / nlen;
                physics.resolveCircleMovement(
                  a.position,
                  nx * moveSpeed * dt,
                  nz * moveSpeed * dt,
                  a.actor.radius,
                  a.spec.canVault
                );
                this.faceDirection(a, nx, nz, dt * 8);
                moved = true;
              }
            } else {
              // In CHASE: step directly along a lateral tangent toward desiredMovePos & force immediate repath!
              this.invalidateNavCache(a.id);
              a.repathTimer = 0;
              const invD = 1 / Math.max(0.1, destDist);
              const fx = destDx * invD;
              const fz = destDz * invD;
              const px = -fz * a.flankSign;
              const pz = fx * a.flankSign;
              let sx = fx * 0.72 + px * 0.69;
              let sz = fz * 0.72 + pz * 0.69;
              const sLen = Math.hypot(sx, sz) || 1;
              sx /= sLen;
              sz /= sLen;
              physics.resolveCircleMovement(
                a.position,
                sx * moveSpeed * dt,
                sz * moveSpeed * dt,
                a.actor.radius,
                a.spec.canVault
              );
              this.faceDirection(a, sx, sz, dt * 8);
              moved = true;
            }
          } else if (len > 0.15) {
            const nx = tx / len;
            const nz = tz / len;
            physics.resolveCircleMovement(
              a.position,
              nx * moveSpeed * dt,
              nz * moveSpeed * dt,
              a.actor.radius,
              a.spec.canVault
            );
            this.faceDirection(a, nx, nz, dt * 8);
            moved = true;
          }

          // Real stuck-detector (every 0.55s while attempting to move and not attacking/roaring/pouncing)
          if (a.roarTimer <= 0 && a.lungeTimer <= 0 && a.chargeWindupTimer <= 0 && a.pounceWindupTimer <= 0) {
            a.stuckCheckTimer -= dt;
            if (a.stuckCheckTimer <= 0) {
              a.stuckCheckTimer = 0.55;
              const disp = Math.hypot(a.position.x - a.lastCheckX, a.position.z - a.lastCheckZ);
              a.lastCheckX = a.position.x;
              a.lastCheckZ = a.position.z;
              if (disp < 0.22) {
                a.stuckAccum += 0.55;
              } else {
                a.stuckAccum = Math.max(0, a.stuckAccum - 0.55);
              }
              if (a.stuckAccum >= 1.1) {
                a.stuckAccum = 0;
                this.invalidateNavCache(a.id);
                a.repathTimer = 0;
                a.flankSign *= -1;

                // Compute lateral unstick tangent (prefer whichever side is open via isCircleBlocked)
                const uDestX = desiredMovePos.x - a.position.x;
                const uDestZ = desiredMovePos.z - a.position.z;
                const uLen = Math.hypot(uDestX, uDestZ);
                const fx = uLen > 0.1 ? uDestX / uLen : a.forward.x;
                const fz = uLen > 0.1 ? uDestZ / uLen : a.forward.z;
                let px = -fz * a.flankSign;
                let pz = fx * a.flankSign;
                const probeY = a.position.y;
                const probeRad = a.actor.radius + 0.15;
                if (
                  this.isCircleBlocked(physics, a.position.x + px * 1.25, probeY, a.position.z + pz * 1.25, probeRad, a.spec.canVault) &&
                  !this.isCircleBlocked(physics, a.position.x - px * 1.25, probeY, a.position.z - pz * 1.25, probeRad, a.spec.canVault)
                ) {
                  a.flankSign *= -1;
                  px = -px;
                  pz = -pz;
                }
                let ux = px * 0.92 + fx * 0.39;
                let uz = pz * 0.92 + fz * 0.39;
                const un = Math.hypot(ux, uz) || 1;
                a.unstickDirX = ux / un;
                a.unstickDirZ = uz / un;
                a.unstickTimer = 0.75;

                if (a.state === 'ROAM' || a.state === 'INVESTIGATE') {
                  this.pickClearRoamPoint(a, physics, a.investigatePos, true);
                  if (a.state === 'INVESTIGATE') a.investigateTimer = 8.5;
                  else a.roamTimer = 5.5 + Math.random() * 3.0;
                }
              }
            }
          }
        }
      } else if (!desiredMovePos) {
        a.unstickTimer = 0;
        a.stallTimer = 0;
        a.stuckCheckTimer = 0.55;
        a.stuckAccum = 0;
        a.lastCheckX = a.position.x;
        a.lastCheckZ = a.position.z;
      }

      // O(N) spatial crowd separation so infected hordes fan into menacing surrounds instead of clipping into one mesh!
      if (a.chargeActiveTimer <= 0 && a.vaultTimer <= 0) {
        this.applyCrowdSeparation(a, i, dt, physics);
      }

      // Measure actual horizontal progress BEFORE animation selection to fix blocked in-place running!
      const actualSpeed = dt > 1e-4 ? Math.hypot(a.position.x - preMoveX, a.position.z - preMoveZ) / dt : 0;
      if (
        desiredMovePos &&
        !directChargeMove &&
        a.roarTimer <= 0 &&
        a.lungeTimer <= 0 &&
        a.chargeWindupTimer <= 0 &&
        a.pounceWindupTimer <= 0
      ) {
        const minProgressSpd = Math.max(0.42, moveSpeed * 0.22);
        if (actualSpeed < minProgressSpd) {
          a.stallTimer += dt;
          if (a.stallTimer >= 0.35) {
            a.stallTimer = 0;
            // First try vaulting low barriers if archetype supports vaulting!
            if (
              a.spec.canVault &&
              a.vaultTimer <= 0 &&
              a.vaultCooldown <= 0 &&
              a.pounceActiveTimer <= 0 &&
              physics.checkVaultBarrier(a.position, a.actor.radius + 0.28)
            ) {
              a.vaultTimer = a.vaultDuration;
              a.vaultCooldown = 0.85;
            } else {
              // Trigger immediate path recompute + clean lateral sidestep around wall/barrier!
              this.invalidateNavCache(a.id);
              a.repathTimer = 0;
              a.flankSign *= -1;
              const uDestX = desiredMovePos.x - a.position.x;
              const uDestZ = desiredMovePos.z - a.position.z;
              const uLen = Math.hypot(uDestX, uDestZ);
              const fx = uLen > 0.1 ? uDestX / uLen : a.forward.x;
              const fz = uLen > 0.1 ? uDestZ / uLen : a.forward.z;
              let px = -fz * a.flankSign;
              let pz = fx * a.flankSign;
              const probeRad = a.actor.radius + 0.18;
              const sideBlocked = this.isCircleBlocked(
                physics,
                a.position.x + px * 1.15,
                a.position.y,
                a.position.z + pz * 1.15,
                probeRad,
                a.spec.canVault
              );
              const oppBlocked = this.isCircleBlocked(
                physics,
                a.position.x - px * 1.15,
                a.position.y,
                a.position.z - pz * 1.15,
                probeRad,
                a.spec.canVault
              );
              let ux = px * 0.94 + fx * 0.34;
              let uz = pz * 0.94 + fz * 0.34;
              if (sideBlocked && !oppBlocked) {
                a.flankSign *= -1;
                px = -px;
                pz = -pz;
                ux = px * 0.94 + fx * 0.34;
                uz = pz * 0.94 + fz * 0.34;
              } else if (sideBlocked && oppBlocked) {
                // Both sides tight -> back-diagonal out cleanly!
                ux = px * 0.72 - fx * 0.69;
                uz = pz * 0.72 - fz * 0.69;
              }
              const un = Math.hypot(ux, uz) || 1;
              a.unstickDirX = ux / un;
              a.unstickDirZ = uz / un;
              a.unstickTimer = 0.65;

              if (a.state === 'ROAM' || a.state === 'INVESTIGATE') {
                this.pickClearRoamPoint(a, physics, a.investigatePos, true);
                if (a.state === 'INVESTIGATE') a.investigateTimer = 8.5;
                else a.roamTimer = 5.5 + Math.random() * 3.0;
              }
            }
          }
        } else {
          a.stallTimer = Math.max(0, a.stallTimer - dt * 2.0);
        }
      } else {
        a.stallTimer = 0;
      }

      // Parabolic vault jump arc (~1.15m lift over 0.45s), leap-pounce arc (~0.58m lift over 0.36s),
      // and smooth physical -18 m/s² gravity fall when dropping > 1.2m off catwalks/ledges!
      const groundY = physics.getGroundHeight(a.position.x, a.position.z);
      if (a.spec.canVault && moved && a.vaultTimer <= 0 && a.vaultCooldown <= 0 && a.pounceActiveTimer <= 0) {
        if (physics.checkVaultBarrier(a.position, a.actor.radius)) {
          a.vaultTimer = a.vaultDuration;
          a.vaultCooldown = 0.85;
        }
      }
      if (a.pounceActiveTimer > 0) {
        const progress = 1 - a.pounceActiveTimer / 0.36;
        a.position.y = groundY + Math.sin(progress * Math.PI) * 0.58;
        a.verticalVel = 0;
        a.isFalling = false;
      } else if (a.vaultTimer > 0) {
        a.vaultTimer = Math.max(0, a.vaultTimer - dt);
        const progress = 1 - a.vaultTimer / a.vaultDuration;
        const parabolicLift = Math.sin(progress * Math.PI) * 1.15;
        a.position.y = groundY + parabolicLift;
        a.verticalVel = 0;
        a.isFalling = false;
      } else {
        this.stepVerticalGrounding(a, dt, physics, false);
      }

      // Sync rigged visual transform & snappy animation crossfade (full 0.58s claw swings never chopped mid-air!)
      a.rigged.root.position.copy(a.position);
      a.rigged.root.rotation.y = a.yaw;
      a.forward.set(Math.sin(a.yaw), 0, Math.cos(a.yaw));

      const isAirMove = a.chargeActiveTimer > 0 || a.pounceActiveTimer > 0 || a.vaultTimer > 0;
      const effectivelyMoving = moved && (isAirMove || actualSpeed >= 0.32);
      const wantsSprint =
        effectivelyMoving && (a.chargeActiveTimer > 0 || a.pounceActiveTimer > 0 || (moveSpeed >= 5.2 && actualSpeed >= 2.2));
      const nextAnim = !effectivelyMoving
        ? 'idle'
        : wantsSprint
        ? a.rigged.actions.sprint
          ? 'sprint'
          : 'run'
        : moveSpeed >= 3.2 && actualSpeed >= 1.25
        ? 'run'
        : 'walk';
      const roarJustEnded = wasRoaring && a.roarTimer <= 0;
      const busyOneShot = a.lungeTimer > 0 || a.roarTimer > 0 || a.pounceWindupTimer > 0 || a.pounceActiveTimer > 0;
      const forceInterrupt = roarJustEnded || (effectivelyMoving && !busyOneShot);
      if (a.roarTimer <= 0 && a.lungeTimer <= 0) {
        const phaseOffset = nextAnim === 'idle' ? undefined : (a.seedPhase / (Math.PI * 2)) % 1;
        a.rigged.playAction(nextAnim, 0.08, false, forceInterrupt, phaseOffset);
        a.currentAnim = a.rigged.currentActionName;
      } else {
        a.currentAnim = a.rigged.currentActionName;
      }

      // Stride-matched animation playback speed (zero in-place running when blocked against walls!)
      let animSpeed = 1.0;
      if (a.lungeTimer > 0 || a.roarTimer > 0 || a.pounceWindupTimer > 0) {
        animSpeed = 1.0;
      } else if (a.chargeActiveTimer > 0) {
        const baseTs = Math.max(0.5, Math.abs(a.rigged.activeAction?.timeScale ?? 1.0));
        animSpeed = THREE.MathUtils.clamp(actualSpeed / 5.4, 1.05, 1.55) / baseTs;
      } else if (effectivelyMoving) {
        const refSpeed = nextAnim === 'sprint' ? 5.6 : nextAnim === 'run' ? 3.8 : 2.6;
        const baseTs = Math.max(0.5, Math.abs(a.rigged.activeAction?.timeScale ?? 1.0));
        const desiredEffective = THREE.MathUtils.clamp(actualSpeed / refSpeed, 0.4, 1.42);
        animSpeed = desiredEffective / baseTs;
      }
      if (!a.rigged.root.visible) {
        a.animSkipAccum = Math.min(0.2, a.animSkipAccum + dt * animSpeed);
        continue;
      }
      const stepAnimDt = dt * animSpeed + a.animSkipAccum;
      let distSqToPlayer = 0;
      if (hasPlayerPos) {
        const dpx = a.position.x - playerPosX;
        const dpz = a.position.z - playerPosZ;
        distSqToPlayer = dpx * dpx + dpz * dpz;
      }

      // Smart multi-tier staggered animation LOD (Mobile: <16m 60Hz, 16..30m 30Hz, >30m 20Hz; Desktop: <=28m 60Hz, >28m 30Hz)
      let animStride = 1;
      if (this.isMobileDevice) {
        if (distSqToPlayer > 900) {
          animStride = a.spec.isBoss ? 2 : 3;
        } else if (distSqToPlayer > 256) {
          animStride = a.spec.isBoss ? 1 : 2;
        }
      } else if (distSqToPlayer > 784) {
        animStride = a.spec.isBoss ? 1 : 2;
      }

      const urgentAction = a.lungeTimer > 0 || a.roarTimer > 0 || a.pounceActiveTimer > 0 || a.hitFlinchTimer > 0;
      if (animStride > 1 && !urgentAction && ((this.animLodFrame + a.animLodPhase) % animStride) !== 0) {
        a.animSkipAccum = Math.min(0.2, stepAnimDt);
        continue;
      }
      a.animSkipAccum = 0;
      a.rigged.mixer.update(Math.min(0.16, stepAnimDt));

      // Organic head twitch + skeletal Night Stalker crouch + bullet impact hit-flinch + leap-pounce pose!
      const lungeVal =
        a.lungeTimer > 0
          ? Math.sin((a.lungeTimer / 0.58) * Math.PI)
          : a.vaultTimer > 0
          ? 0.45
          : 0;
      const flinchVal =
        a.hitFlinchTimer > 0
          ? Math.sin((a.hitFlinchTimer / Math.max(0.05, a.hitFlinchDuration)) * Math.PI)
          : 0;
      this.assets.applyZombieHunchPose(
        a.rigged,
        a.spec.id,
        this.elapsedSec,
        a.seedPhase,
        lungeVal,
        a.stalkerDuckBlend,
        flinchVal,
        a.hitFlinchSign,
        pounceVisualPhase
      );
    }
  }

  private stepVerticalGrounding(a: ZombieAgent, dt: number, physics: PhysicsWorld, forceDropIfAirborne: boolean): void {
    const groundY = physics.getGroundHeight(a.position.x, a.position.z);
    const dropHeight = a.position.y - groundY;
    const dropThreshold = forceDropIfAirborne ? 0.04 : 1.2;
    if (dropHeight > dropThreshold || a.isFalling) {
      a.isFalling = true;
      a.verticalVel = Math.max(-24, a.verticalVel - ZOMBIE_FALL_GRAVITY * dt);
      a.position.y += a.verticalVel * dt;
      if (a.position.y <= groundY) {
        a.position.y = groundY;
        a.verticalVel = 0;
        a.isFalling = false;
      }
    } else if (groundY - a.position.y > 1.2) {
      a.position.y = Math.min(groundY, a.position.y + Math.max(0.55, dt * 8.5));
      a.verticalVel = 0;
      a.isFalling = false;
    } else {
      a.position.y = THREE.MathUtils.lerp(a.position.y, groundY, Math.min(1, dt * 16));
      a.verticalVel = 0;
      a.isFalling = false;
    }
  }

  private hashCell(cx: number, cz: number): number {
    return (((cx * 73856093) ^ (cz * 19349663)) & 0x7fffffff) % ZOMBIE_SPATIAL_BUCKETS;
  }

  private rebuildSpatialGrid(): void {
    this._gridHead.fill(-1);
    const count = Math.min(this.agents.length, ZOMBIE_MAX_GRID_AGENTS);
    for (let i = 0; i < count; i++) {
      const a = this.agents[i];
      if (!a.alive) {
        this._gridNext[i] = -1;
        continue;
      }
      const cx = Math.floor(a.position.x / ZOMBIE_SPATIAL_CELL);
      const cz = Math.floor(a.position.z / ZOMBIE_SPATIAL_CELL);
      const h = this.hashCell(cx, cz);
      this._gridNext[i] = this._gridHead[h];
      this._gridHead[h] = i;
    }
  }

  private applyCrowdSeparation(a: ZombieAgent, agentIdx: number, dt: number, physics: PhysicsWorld): void {
    if (agentIdx >= ZOMBIE_MAX_GRID_AGENTS) return;
    const baseCx = Math.floor(a.position.x / ZOMBIE_SPATIAL_CELL);
    const baseCz = Math.floor(a.position.z / ZOMBIE_SPATIAL_CELL);
    let pushX = 0;
    let pushZ = 0;

    for (let ox = -1; ox <= 1; ox++) {
      for (let oz = -1; oz <= 1; oz++) {
        let j = this._gridHead[this.hashCell(baseCx + ox, baseCz + oz)];
        while (j >= 0) {
          if (j !== agentIdx) {
            const other = this.agents[j];
            if (other && other.alive && Math.abs(other.position.y - a.position.y) < 1.8) {
              const dx = a.position.x - other.position.x;
              const dz = a.position.z - other.position.z;
              const minSep = a.actor.radius + other.actor.radius + 0.16;
              const dSq = dx * dx + dz * dz;
              if (dSq < minSep * minSep) {
                const d = Math.sqrt(dSq);
                if (d > 0.001) {
                  const overlap = (minSep - d) / minSep;
                  pushX += (dx / d) * overlap;
                  pushZ += (dz / d) * overlap;
                } else {
                  const angle = (agentIdx * 2.39996) % (Math.PI * 2);
                  pushX += Math.cos(angle) * 0.55;
                  pushZ += Math.sin(angle) * 0.55;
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
      const capSpd = Math.min(2.5, pLen * 3.6);
      physics.resolveCircleMovement(
        a.position,
        (pushX / pLen) * capSpd * dt,
        (pushZ / pLen) * capSpd * dt,
        a.actor.radius,
        false
      );
    }

    // Hard player-capsule separation so infected never clip into player torso/FPP optic edges (melee reach >= 1.95m remains intact)
    const actors = this.factions.actors;
    for (let k = 0; k < actors.length; k++) {
      const act = actors[k];
      if (!act.alive || act.faction !== 'PLAYER_IMMUNE') continue;
      if (Math.abs(act.position.y - a.position.y) >= 1.85) continue;
      const dx = a.position.x - act.position.x;
      const dz = a.position.z - act.position.z;
      const minSep = a.actor.radius + 1.05;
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
        physics.resolveCircleMovement(a.position, nx * pen, nz * pen, a.actor.radius, false);
      }
      break;
    }
  }

  /**
   * Nudges any ROAM / idle INVESTIGATE alive infected toward a clear walkable spot near `pos` (±5m spread)
   * with a 14s investigate timer (used by AIDirector for late-wave anti-stall & lively chapter encounters).
   */
  public nudgeAllToward(pos: THREE.Vector3): void {
    const physics = this._physics;
    for (let i = 0; i < this.agents.length; i++) {
      const a = this.agents[i];
      if (!a.alive) continue;
      if (a.state !== 'ROAM' && !(a.state === 'INVESTIGATE' && (!a.targetActor || !a.targetActor.alive))) {
        continue;
      }

      let bestX = pos.x;
      let bestY = pos.y;
      let bestZ = pos.z;

      if (physics) {
        const bnd = physics.getBounds();
        const minX = bnd.minX + 3.0;
        const maxX = bnd.maxX - 3.0;
        const minZ = bnd.minZ + 3.0;
        const maxZ = bnd.maxZ - 3.0;
        bestX = THREE.MathUtils.clamp(pos.x, minX, maxX);
        bestZ = THREE.MathUtils.clamp(pos.z, minZ, maxZ);
        bestY = physics.getGroundHeight(bestX, bestZ);
        const rad = a.actor.radius + 0.3;
        for (let tries = 0; tries < 6; tries++) {
          const rx = THREE.MathUtils.clamp(pos.x + (Math.random() - 0.5) * 10.0, minX, maxX);
          const rz = THREE.MathUtils.clamp(pos.z + (Math.random() - 0.5) * 10.0, minZ, maxZ);
          const gy = physics.getGroundHeight(rx, rz);
          if (!this.isCircleBlocked(physics, rx, gy, rz, rad, a.spec.canVault)) {
            bestX = rx;
            bestY = gy;
            bestZ = rz;
            break;
          }
        }
      } else {
        bestX = pos.x + (Math.random() - 0.5) * 10.0;
        bestZ = pos.z + (Math.random() - 0.5) * 10.0;
      }

      a.investigatePos.set(bestX, bestY, bestZ);
      a.state = 'INVESTIGATE';
      a.investigateTimer = 14.0;
      a.needsInitialRoam = false;
      a.stuckAccum = 0;
      this.invalidateNavCache(a.id);
      a.repathTimer = 0;
    }
  }

  private pickInitialRoamPoint(a: ZombieAgent, physics: PhysicsWorld): void {
    const bnd = physics.getBounds();
    const minX = bnd.minX + 3.0;
    const maxX = bnd.maxX - 3.0;
    const minZ = bnd.minZ + 3.0;
    const maxZ = bnd.maxZ - 3.0;
    const centerX = (bnd.minX + bnd.maxX) * 0.5;
    const centerZ = (bnd.minZ + bnd.maxZ) * 0.5;
    const rad = a.actor.radius + 0.3;

    const isLargeOpenWorld = bnd.maxX - bnd.minX > 300;
    const isElevatedCatwalk = isLargeOpenWorld
      ? a.position.y > 2.0 && isInsideFlatDistrict(a.position.x, a.position.z)
      : a.position.y > 2.0;

    if (isElevatedCatwalk) {
      // Elevated catwalk/mezzanine spawn: keep initial prowl local (±9m) so it patrols deck cleanly or uses ramps
      for (let tries = 0; tries < 8; tries++) {
        const spanZ = tries < 4 ? 7.0 : 18.0;
        const rx = THREE.MathUtils.clamp(a.position.x + (Math.random() - 0.5) * 18.0, minX, maxX);
        const rz = THREE.MathUtils.clamp(a.position.z + (Math.random() - 0.5) * spanZ, minZ, maxZ);
        const gy = physics.getGroundHeight(rx, rz);
        const dSq = (rx - a.position.x) * (rx - a.position.x) + (rz - a.position.z) * (rz - a.position.z);
        if (tries < 6 && dSq < 9.0) continue;
        if (!this.isCircleBlocked(physics, rx, gy, rz, rad, a.spec.canVault)) {
          a.investigatePos.set(rx, gy, rz);
          a.roamTimer = 5.5 + Math.random() * 3.0;
          a.repathTimer = 0;
          return;
        }
      }
      a.investigatePos.copy(a.position);
      return;
    }

    // Ground spawn: bias initial prowl ~12-22m toward arena center so zombies march into active lanes on frame 1!
    const toCX = centerX - a.position.x;
    const toCZ = centerZ - a.position.z;
    const toCLen = Math.hypot(toCX, toCZ);
    const baseAng = toCLen > 4.0 ? Math.atan2(toCZ, toCX) : Math.random() * Math.PI * 2;

    for (let tries = 0; tries < 8; tries++) {
      const spread = tries < 5 ? 0.85 : Math.PI;
      const ang = baseAng + (Math.random() - 0.5) * 2.0 * spread;
      const dist = 12.0 + Math.random() * 10.0;
      const rx = THREE.MathUtils.clamp(a.position.x + Math.cos(ang) * dist, minX, maxX);
      const rz = THREE.MathUtils.clamp(a.position.z + Math.sin(ang) * dist, minZ, maxZ);
      const gy = physics.getGroundHeight(rx, rz);
      const dSq = (rx - a.position.x) * (rx - a.position.x) + (rz - a.position.z) * (rz - a.position.z);
      if (tries < 6 && dSq < 16.0) continue;
      if (!this.isCircleBlocked(physics, rx, gy, rz, rad, a.spec.canVault)) {
        a.investigatePos.set(rx, gy, rz);
        a.roamCenter.x = THREE.MathUtils.lerp(a.roamCenter.x, centerX, 0.35);
        a.roamCenter.z = THREE.MathUtils.lerp(a.roamCenter.z, centerZ, 0.35);
        a.roamTimer = 5.5 + Math.random() * 3.0;
        a.repathTimer = 0;
        return;
      }
    }

    // Fallback: valid open roam point via standard selector
    this.pickClearRoamPoint(a, physics, a.investigatePos, true);
  }

  private pickClearRoamPoint(
    a: ZombieAgent,
    physics: PhysicsWorld,
    outPos: THREE.Vector3,
    biasBattleZone: boolean
  ): boolean {
    const bnd = physics.getBounds();
    const minX = bnd.minX + 3.0;
    const maxX = bnd.maxX - 3.0;
    const minZ = bnd.minZ + 3.0;
    const maxZ = bnd.maxZ - 3.0;
    const centerX = (bnd.minX + bnd.maxX) * 0.5;
    const centerZ = (bnd.minZ + bnd.maxZ) * 0.5;
    const rad = a.actor.radius + 0.3;
    const isLargeOpenWorld = bnd.maxX - bnd.minX > 300;
    const elevated = isLargeOpenWorld
      ? a.position.y > 2.0 && isInsideFlatDistrict(a.position.x, a.position.z)
      : a.position.y > 2.0;

    if (!elevated) {
      // Determine hub target: nearest recent acoustic stimulus within 50m -> nearest hostile faction hub within 50m -> arena center
      let hubX = centerX;
      let hubZ = centerZ;
      let bestStimDistSq = 50 * 50;
      let foundHub = false;

      for (let i = 0; i < this.factions.stimuli.length; i++) {
        const s = this.factions.stimuli[i];
        if (!s.active) continue;
        const dx = s.origin.x - a.position.x;
        const dz = s.origin.z - a.position.z;
        const dSq = dx * dx + dz * dz;
        if (dSq < bestStimDistSq) {
          bestStimDistSq = dSq;
          hubX = s.origin.x;
          hubZ = s.origin.z;
          foundHub = true;
        }
      }

      if (!foundHub) {
        let bestHostileDistSq = 50 * 50;
        for (let i = 0; i < this.factions.actors.length; i++) {
          const cand = this.factions.actors[i];
          if (!cand.alive || !this.factions.areHostile('INFECTED', cand.faction)) continue;
          const dx = cand.position.x - a.position.x;
          const dz = cand.position.z - a.position.z;
          const dSq = dx * dx + dz * dz;
          // Prefer nearby Purge Corps / battle clusters cleanly without omniscient snapping
          const scoreDistSq = cand.faction === 'PURGE_CORPS' ? dSq * 0.75 : dSq;
          if (dSq < 50 * 50 && scoreDistSq < bestHostileDistSq) {
            bestHostileDistSq = scoreDistSq;
            hubX = cand.position.x;
            hubZ = cand.position.z;
            foundHub = true;
          }
        }
      }

      const shiftAlpha = biasBattleZone ? 0.5 : 0.35;
      a.roamCenter.x = THREE.MathUtils.clamp(THREE.MathUtils.lerp(a.roamCenter.x, hubX, shiftAlpha), minX, maxX);
      a.roamCenter.z = THREE.MathUtils.clamp(THREE.MathUtils.lerp(a.roamCenter.z, hubZ, shiftAlpha), minZ, maxZ);
    }

    const spanX = elevated ? 18.0 : 28.0;
    const baseCenterX = elevated ? a.position.x : a.roamCenter.x;
    const baseCenterZ = elevated ? a.position.z : a.roamCenter.z;

    for (let tries = 0; tries < 8; tries++) {
      const spanZ = elevated ? (tries < 4 ? 7.0 : 18.0) : 24.0;
      const rx = THREE.MathUtils.clamp(baseCenterX + (Math.random() - 0.5) * spanX, minX, maxX);
      const rz = THREE.MathUtils.clamp(baseCenterZ + (Math.random() - 0.5) * spanZ, minZ, maxZ);
      const dSq = (rx - a.position.x) * (rx - a.position.x) + (rz - a.position.z) * (rz - a.position.z);
      if (tries < 6 && dSq < 9.0) continue;
      const gy = physics.getGroundHeight(rx, rz);
      if (!this.isCircleBlocked(physics, rx, gy, rz, rad, a.spec.canVault)) {
        outPos.set(rx, gy, rz);
        return true;
      }
    }

    // Safe fallback toward arena center (or cardinal step around current position)
    const toCX = centerX - a.position.x;
    const toCZ = centerZ - a.position.z;
    const toCLen = Math.hypot(toCX, toCZ) || 1;
    const fx = THREE.MathUtils.clamp(a.position.x + (toCX / toCLen) * 6.0, minX, maxX);
    const fz = THREE.MathUtils.clamp(a.position.z + (toCZ / toCLen) * 6.0, minZ, maxZ);
    const fgy = physics.getGroundHeight(fx, fz);
    if (!this.isCircleBlocked(physics, fx, fgy, fz, rad, a.spec.canVault)) {
      outPos.set(fx, fgy, fz);
      return true;
    }

    outPos.set(centerX, physics.getGroundHeight(centerX, centerZ), centerZ);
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

  private beginTelegraphedMelee(
    a: ZombieAgent,
    target: CombatActor,
    dx: number,
    dz: number,
    dist: number,
    cooldownSec: number
  ): void {
    a.attackCooldown = cooldownSec;
    a.lungeTimer = 0.58;
    a.meleeElapsed = 0;
    a.meleePending = true;
    a.meleeTarget = target;
    const inv = 1 / Math.max(0.1, dist);
    a.meleeLungeDirX = dx * inv;
    a.meleeLungeDirZ = dz * inv;
    a.rigged.playAction('attack', 0.06, true, true);
    this.audio.playZombieVocal(
      a.spec.id === 'specimen0' ? 'boss_roar' : a.spec.id === 'brute' ? 'brute_roar' : 'attack_snarl',
      a.position
    );
  }

  private computeMeleeDamage(a: ZombieAgent, target: CombatActor): number {
    if (a.spec.id === 'spitter') {
      return Math.round(a.spec.attackDamage * 0.65);
    }
    if (a.spec.id === 'stalker' && a.spec.flankAttackDamage) {
      // Night Stalker deals 45 damage when striking from target's flank or rear arc!
      const sx = a.position.x - target.position.x;
      const sz = a.position.z - target.position.z;
      const sLen = Math.hypot(sx, sz);
      if (sLen > 0.05) {
        const dotFront = (sx / sLen) * target.forward.x + (sz / sLen) * target.forward.z;
        if (dotFront < 0.25) {
          return a.spec.flankAttackDamage;
        }
      }
    }
    return a.spec.attackDamage;
  }

  private resolveMeleeStrikeApex(a: ZombieAgent, physics: PhysicsWorld): void {
    const meleeReach = a.spec.meleeRange ?? (a.spec.id === 'spitter' ? 2.05 : a.spec.attackRange);
    const maxStrikeReach = meleeReach + 0.95;
    let target: CombatActor | null = a.meleeTarget && a.meleeTarget.alive ? a.meleeTarget : null;

    // Validate preferred target or find closest valid hostile in front claw arc!
    const isValidTarget = (cand: CombatActor): boolean => {
      if (!cand.alive || !this.factions.areHostile('INFECTED', cand.faction)) return false;
      if (Math.abs(cand.position.y - a.position.y) > 2.2) return false;
      const dx = cand.position.x - a.position.x;
      const dz = cand.position.z - a.position.z;
      const dist = Math.hypot(dx, dz);
      if (dist > maxStrikeReach) return false;
      if (dist > 1.25) {
        const dot = (dx / dist) * a.forward.x + (dz / dist) * a.forward.z;
        if (dot < -0.1) return false;
      }
      this._eyeFrom.set(a.position.x, a.position.y + 1.4, a.position.z);
      this._eyeTo.set(cand.position.x, cand.position.y + 1.2, cand.position.z);
      return physics.hasLineOfSight(this._eyeFrom, this._eyeTo);
    };

    if (!target || !isValidTarget(target)) {
      target = null;
      let bestDistSq = maxStrikeReach * maxStrikeReach;
      for (let i = 0; i < this.factions.actors.length; i++) {
        const cand = this.factions.actors[i];
        if (!isValidTarget(cand)) continue;
        const dx = cand.position.x - a.position.x;
        const dz = cand.position.z - a.position.z;
        const dSq = dx * dx + dz * dz;
        if (dSq < bestDistSq) {
          bestDistSq = dSq;
          target = cand;
        }
      }
    }

    if (!target) return;

    const dx = target.position.x - a.position.x;
    const dz = target.position.z - a.position.z;
    const dist = Math.hypot(dx, dz);
    const dmg = this.computeMeleeDamage(a, target);
    const staggerVal =
      a.spec.id === 'specimen0'
        ? 1.15
        : a.spec.id === 'brute'
        ? 0.9
        : a.spec.id === 'shambler'
        ? 0.42
        : 0.45;

    target.takeDamage(dmg, 'INFECTED', a.spec.name, target.position, false, staggerVal, a.actor);
    this.vfx.spawnBurst(target.position, a.spec.id === 'spitter' ? 0x62ff2e : 0x9c1418, 8, 4.6, 0.85);

    if (target.faction === 'PLAYER_IMMUNE') {
      const inv = 1 / Math.max(0.1, dist);
      this._knockDir.set(dx * inv, 0, dz * inv);
      if (a.spec.id === 'shambler') {
        // Shambler grab-slow (1.2s movement slow + stagger pulse!)
        this.onHitPlayer?.(staggerVal, a.spec.grabSlowDuration ?? 1.2, this._knockDir);
      } else if (a.spec.id === 'brute' || a.spec.id === 'specimen0') {
        this.onHitPlayer?.(staggerVal, 0.55, this._knockDir);
      } else {
        this.onHitPlayer?.(staggerVal, 0.25, this._knockDir);
      }
    }

    // Armored Brute 4.5m mini ground-slam shockwave!
    if (a.spec.id === 'brute' && a.shockwaveCooldown <= 0) {
      a.shockwaveCooldown = 4.2;
      this.triggerBruteSlamShockwave(a, target);
    }

    // Specimen-0 real ground shockwave AoE (6.5m radius damaging & staggering Player + Purge Corps!)
    if (a.spec.id === 'specimen0' && a.shockwaveCooldown <= 0) {
      a.shockwaveCooldown = 3.6;
      this.triggerSpecimen0Shockwave(a, target);
    }
  }

  private triggerBruteSlamShockwave(brute: ZombieAgent, excludePrimary: CombatActor | null): void {
    const radius = brute.spec.slamRadius ?? 4.5;
    this.vfx.spawnShockwaveRing(brute.position, radius, 0xd48b44, 0.46);
    this.vfx.spawnBurst(brute.position, 0xd48b44, 14, 6.4, 1.25);

    for (let i = 0; i < this.factions.actors.length; i++) {
      const cand = this.factions.actors[i];
      if (!cand.alive || !this.factions.areHostile('INFECTED', cand.faction)) continue;
      if (Math.abs(cand.position.y - brute.position.y) > 2.4) continue;
      const dx = cand.position.x - brute.position.x;
      const dz = cand.position.z - brute.position.z;
      const dist = Math.hypot(dx, dz);
      if (dist > radius) continue;

      const falloff = Math.max(0.35, 1.0 - dist / radius);
      const dmg = cand === excludePrimary ? Math.round(10 * falloff) : Math.round(24 * falloff);
      cand.takeDamage(dmg, 'INFECTED', 'Armored Brute Ground Slam', cand.position, false, 0.85, brute.actor);
      if (cand.faction === 'PLAYER_IMMUNE') {
        const inv = 1 / Math.max(0.1, dist);
        this._knockDir.set(dx * inv, 0, dz * inv);
        this.onHitPlayer?.(0.85, 0.45, this._knockDir);
      }
    }
  }

  private launchSpitProjectile(a: ZombieAgent, targetPos: THREE.Vector3, physics: PhysicsWorld): void {
    this._spitStart.set(a.position.x, a.position.y + 1.5, a.position.z);
    // Velocity-leading acid prediction: lead moving targets cleanly without lobbing out of arena bounds!
    const dist = Math.hypot(targetPos.x - a.position.x, targetPos.z - a.position.z);
    const flightSec = THREE.MathUtils.clamp(dist / 16.5, 0.25, 0.65);
    const leadX = THREE.MathUtils.clamp(a.targetVelX * flightSec, -4.5, 4.5);
    const leadZ = THREE.MathUtils.clamp(a.targetVelZ * flightSec, -4.5, 4.5);
    const bnd = physics.getBounds();
    const predX = THREE.MathUtils.clamp(targetPos.x + leadX, bnd.minX + 1.5, bnd.maxX - 1.5);
    const predZ = THREE.MathUtils.clamp(targetPos.z + leadZ, bnd.minZ + 1.5, bnd.maxZ - 1.5);
    const predY = physics.getGroundHeight(predX, predZ);
    this._spitTarget.set(predX, predY + 0.08, predZ);
    this.audio.playZombieVocal('spitter_gurgle', a.position);
    this.vfx.spawnSpitProjectile(this._spitStart, this._spitTarget, this._onSpitImpact);
  }

  private rallyNearbyPack(caller: ZombieAgent, stimulusOrigin: THREE.Vector3): void {
    const rallyRadSq = 18 * 18;
    for (let i = 0; i < this.agents.length; i++) {
      const mate = this.agents[i];
      if (mate === caller || !mate.alive) continue;
      if (mate.state === 'CHASE' || mate.state === 'CHARGE') continue;
      if (Math.abs(mate.position.y - caller.position.y) > 3.2) continue;
      const dx = mate.position.x - caller.position.x;
      const dz = mate.position.z - caller.position.z;
      if (dx * dx + dz * dz > rallyRadSq) continue;
      // Pull nearby idle/roaming infected toward the spotted disturbance origin (respects faction-ai.md sound propagation!)
      mate.investigatePos.copy(stimulusOrigin);
      mate.state = 'INVESTIGATE';
      mate.investigateTimer = 11.5;
      mate.repathTimer = 0;
      mate.sensorTimer = Math.min(mate.sensorTimer, 0.06);
      this.invalidateNavCache(mate.id);
    }
  }

  private triggerSpecimen0Shockwave(boss: ZombieAgent, excludePrimary: CombatActor | null): void {
    const radius = 6.5;
    this.vfx.spawnShockwaveRing(boss.position, radius, 0xff4422, 0.55);
    this.vfx.spawnBurst(boss.position, 0xff4422, 20, 8.2, 1.55);

    for (let i = 0; i < this.factions.actors.length; i++) {
      const cand = this.factions.actors[i];
      if (!cand.alive || !this.factions.areHostile('INFECTED', cand.faction)) continue;
      if (Math.abs(cand.position.y - boss.position.y) > 2.6) continue;
      const dx = cand.position.x - boss.position.x;
      const dz = cand.position.z - boss.position.z;
      const dist = Math.hypot(dx, dz);
      if (dist > radius) continue;

      const falloff = Math.max(0.35, 1.0 - dist / radius);
      // Primary target already took melee strike; still apply shockwave knockback + lighter splash
      const dmg = cand === excludePrimary ? Math.round(14 * falloff) : Math.round(34 * falloff);
      cand.takeDamage(dmg, 'INFECTED', 'Specimen-0 Shockwave', cand.position, false, 1.15, boss.actor);
      if (cand.faction === 'PLAYER_IMMUNE') {
        const inv = 1 / Math.max(0.1, dist);
        this._knockDir.set(dx * inv, 0, dz * inv);
        this.onHitPlayer?.(1.15, 0.6, this._knockDir);
      }
    }
  }

  private isStalkerInFlashlightCone(a: ZombieAgent, physics: PhysicsWorld): boolean {
    if (!this._flashlightOn) return false;
    const dx = a.position.x - this._flashlightPos.x;
    const dy = a.position.y + 1.1 - this._flashlightPos.y;
    const dz = a.position.z - this._flashlightPos.z;
    const distSq = dx * dx + dy * dy + dz * dz;
    if (distSq < 1.5 || distSq > 22 * 22) return false;
    const inv = 1 / Math.sqrt(distSq);
    const dot = (dx * inv) * this._flashlightDir.x + (dy * inv) * this._flashlightDir.y + (dz * inv) * this._flashlightDir.z;
    if (dot < 0.85) return false;
    this._eyeTo.set(a.position.x, a.position.y + 1.2, a.position.z);
    return physics.hasLineOfSight(this._flashlightPos, this._eyeTo);
  }

  private runPerception(a: ZombieAgent, physics: PhysicsWorld): void {
    const stim = this.factions.findLoudestStimulus(a.position, a.spec.hearingMult, true);
    const hasFlare = Boolean(stim && stim.isFlare);

    // Effective sight range drops sharply when disoriented inside Bio-Chem shroud
    const effSightRange = a.disorientTimer > 0 ? 5.0 : a.spec.sightRange;
    const rangeSq = effSightRange * effSightRange;

    let bestTarget: CombatActor | null = null;
    let bestDistSq = rangeSq;
    let bestFlareCombatTarget: CombatActor | null = null;
    let bestFlareCombatDistSq = 6.5 * 6.5;

    this._eyeFrom.set(a.position.x, a.position.y + 1.5, a.position.z);

    // Visual & proximity perception ALWAYS runs (even when lured by a flare — fixes flare blindness bug!)
    // Strict order: squared distance -> FOV dot -> smoke/shroud -> three-mesh-bvh raycast
    for (let i = 0; i < this.factions.actors.length; i++) {
      const cand = this.factions.actors[i];
      if (!cand.alive || !this.factions.areHostile('INFECTED', cand.faction)) continue;

      const dx = cand.position.x - a.position.x;
      const dz = cand.position.z - a.position.z;
      const dSq = dx * dx + dz * dz;
      if (dSq >= rangeSq) continue;

      // Close proximity (< 11m) bypasses FOV cone (360° scent/vibration); within 18m widen peripheral FOV
      if (dSq > 121) {
        const invD = 1 / Math.sqrt(dSq);
        const dot = (dx * invD) * a.forward.x + (dz * invD) * a.forward.z;
        const effFovCos = dSq <= 324 ? Math.min(a.spec.fovCos, -0.15) : a.spec.fovCos;
        if (dot < effFovCos) continue;
      }

      this._eyeTo.set(cand.position.x, cand.position.y + 1.35, cand.position.z);
      // Smoke / Bio-Chem shroud breaks sightlines beyond point-blank range (3.2m)
      const smokePhys = physics as PhysicsWorld & {
        isSegmentBlockedBySmoke?: (from: THREE.Vector3, to: THREE.Vector3) => boolean;
      };
      if (
        dSq > 3.2 * 3.2 &&
        (smokePhys.isSegmentBlockedBySmoke?.(this._eyeFrom, this._eyeTo) ||
          this.factions.isPointInSmokeOrShroud(cand.position) ||
          this.factions.segmentIntersectsSmokeOrShroud(this._eyeFrom, this._eyeTo))
      ) {
        continue;
      }

      if (!physics.hasLineOfSight(this._eyeFrom, this._eyeTo)) continue;

      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        bestTarget = cand;
      }

      // When lured by a flare, actively attack Purge Corps troopers or Player within ~6.5m of the flare (or 4.5m of self)!
      if (hasFlare && stim) {
        const fdx = cand.position.x - stim.origin.x;
        const fdz = cand.position.z - stim.origin.z;
        const fDistSq = fdx * fdx + fdz * fdz;
        if ((fDistSq <= 6.5 * 6.5 || dSq <= 4.5 * 4.5) && fDistSq < bestFlareCombatDistSq) {
          bestFlareCombatDistSq = fDistSq;
          bestFlareCombatTarget = cand;
        }
      }
    }

    // Re-check LOS to current target so losLostTimer works accurately
    if (a.targetActor && a.targetActor.alive) {
      if (bestTarget === a.targetActor || bestFlareCombatTarget === a.targetActor) {
        a.hasTargetLos = true;
      } else {
        const tdx = a.targetActor.position.x - a.position.x;
        const tdz = a.targetActor.position.z - a.position.z;
        const tDistSq = tdx * tdx + tdz * tdz;
        this._eyeTo.set(a.targetActor.position.x, a.targetActor.position.y + 1.35, a.targetActor.position.z);
        const smokePhys = physics as PhysicsWorld & {
          isSegmentBlockedBySmoke?: (from: THREE.Vector3, to: THREE.Vector3) => boolean;
        };
        const smokeBlocked =
          tDistSq > 3.2 * 3.2 &&
          (Boolean(smokePhys.isSegmentBlockedBySmoke?.(this._eyeFrom, this._eyeTo)) ||
            this.factions.isPointInSmokeOrShroud(a.targetActor.position) ||
            this.factions.segmentIntersectsSmokeOrShroud(this._eyeFrom, this._eyeTo));
        a.hasTargetLos =
          tDistSq <= rangeSq && !smokeBlocked && physics.hasLineOfSight(this._eyeFrom, this._eyeTo);
      }
    } else {
      a.hasTargetLos = false;
    }

    if (hasFlare && stim) {
      if (bestFlareCombatTarget) {
        // Engage hostiles standing near the flare so lured hordes immediately tear into Purge squads!
        a.targetActor = bestFlareCombatTarget;
        a.hasTargetLos = true;
        a.losLostTimer = 0;
        a.lastKnownTargetPos.copy(bestFlareCombatTarget.position);
        if (a.state !== 'CHARGE') a.state = 'CHASE';
        return;
      }
      // No hostile near the flare yet -> rush toward flare origin!
      a.targetActor = null;
      a.hasTargetLos = false;
      a.losLostTimer = 0;
      a.investigatePos.copy(stim.origin);
      a.state = 'INVESTIGATE';
      a.investigateTimer = 8.5;
      return;
    }

    if (bestTarget) {
      const wasCalm = a.state === 'ROAM' || a.state === 'INVESTIGATE';
      a.targetActor = bestTarget;
      a.hasTargetLos = true;
      a.losLostTimer = 0;
      a.lastKnownTargetPos.copy(bestTarget.position);
      if (a.state !== 'CHARGE') a.state = 'CHASE';
      if (wasCalm) {
        a.vocalTimer = 4.5 + Math.random() * 4.0;
        if (a.spec.id === 'sprinter') {
          a.roarTimer = 0.48;
          a.rigged.playAction('roar', 0.08, true);
          this.audio.playZombieVocal('sprinter_shriek', a.position);
        } else if (a.spec.id === 'specimen0') {
          this.audio.playZombieVocal('boss_roar', a.position);
        } else if (a.spec.id === 'brute') {
          this.audio.playZombieVocal('brute_roar', a.position);
        } else if (a.spec.id === 'spitter') {
          this.audio.playZombieVocal('spitter_gurgle', a.position);
        } else if (a.spec.id === 'stalker') {
          this.audio.playZombieVocal('stalker_click', a.position);
        } else {
          this.audio.playZombieVocal('attack_snarl', a.position);
        }
        // 18m Pack Aggro Howl: emit acoustic howl & pull nearby calm packmates into a coordinated surge!
        if (a.aggroHowlCooldown <= 0) {
          a.aggroHowlCooldown = 6.0;
          this.factions.emitSound(a.position, 18, 0.85, 'INFECTED');
          this.rallyNearbyPack(a, bestTarget.position);
        }
      }
    } else if (stim) {
      // Investigate sound origin without teleporting omniscient awareness onto player
      if (!a.targetActor || !a.targetActor.alive) {
        a.investigatePos.copy(stim.origin);
        a.state = 'INVESTIGATE';
        a.investigateTimer = 8.5;
      }
    } else if (a.targetActor && !a.targetActor.alive) {
      a.targetActor = null;
      a.hasTargetLos = false;
      a.state = 'ROAM';
      a.roamCenter.copy(a.position);
      a.roamTimer = 0;
    }
  }

  private facePoint(a: ZombieAgent, pt: THREE.Vector3, lerpK: number): void {
    this._toTarget.subVectors(pt, a.position);
    if (this._toTarget.x * this._toTarget.x + this._toTarget.z * this._toTarget.z < 0.01) return;
    this.faceDirection(a, this._toTarget.x, this._toTarget.z, lerpK);
  }

  private faceDirection(a: ZombieAgent, dx: number, dz: number, lerpK: number): void {
    const desired = Math.atan2(dx, dz);
    let diff = desired - a.yaw;
    while (diff > Math.PI) diff -= Math.PI * 2;
    while (diff < -Math.PI) diff += Math.PI * 2;
    a.yaw += diff * Math.min(1, lerpK);
  }

  /**
   * Advances alive infected animation mixers & organic idle posture during cutscenes without running combat/movement.
   */
  public tickMixersOnly(dt: number): void {
    this.elapsedSec += dt;
    for (let i = 0; i < this.agents.length; i++) {
      const a = this.agents[i];
      if (!a.alive) continue;
      a.rigged.root.rotation.y = a.yaw;
      a.rigged.mixer.update(dt);
      this.assets.applyZombieHunchPose(a.rigged, a.spec.id, this.elapsedSec, a.seedPhase, 0);
    }
  }

  public clearAll(): void {
    this.spawnGeneration++;
    for (let i = this.agents.length - 1; i >= 0; i--) {
      this.removeAgentAt(i);
    }
  }

  private removeAgentAt(idx: number): void {
    const a = this.agents[idx];
    a.alive = false;
    a.actor.alive = false;
    a.deathReported = true;
    a.rigged.mixer.stopAllAction();
    this.invalidateNavCache(a.id);
    this.factions.unregisterActor(a.actor);
    this.scene.remove(a.rigged.root);
    this.assets.disposeObjectHierarchy(a.rigged.root);
    this.agents.splice(idx, 1);
  }
}
