import * as THREE from 'three';
import { ZOMBIE_SPECS, type FactionId, type ZombieCategoryId, type ZombieSpec } from '../config/enemies';
import { HARD_PERF_LIMITS } from '../config/thermalPresets';
import type { AssetLoader, RiggedActorInstance } from '../engine/AssetLoader';
import type { AudioManager, ZombieVocalKind } from '../engine/AudioManager';
import type { NavMeshManager } from '../engine/NavMeshManager';
import type { VFXPool } from '../engine/ObjectPool';
import type { PhysicsWorld } from '../engine/PhysicsWorld';
import type { CombatActor, FactionMatrix } from './FactionMatrix';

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
}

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
  private _physics: PhysicsWorld | null = null;
  private idCounter = 0;
  private elapsedSec = 0;

  // Zero-allocation scratch vectors
  private readonly _eyeFrom = new THREE.Vector3();
  private readonly _eyeTo = new THREE.Vector3();
  private readonly _toTarget = new THREE.Vector3();
  private readonly _spitStart = new THREE.Vector3();
  private readonly _spitTarget = new THREE.Vector3();
  private readonly _flankPos = new THREE.Vector3();
  private readonly _knockDir = new THREE.Vector3();
  private readonly _prevPos = new THREE.Vector3();

  // Player active flashlight cone state (for Night Stalker duck-and-flank counterplay!)
  private _flashlightOn = false;
  private readonly _flashlightPos = new THREE.Vector3();
  private readonly _flashlightDir = new THREE.Vector3(0, 0, 1);

  public onBossPhase2: ((pos: THREE.Vector3) => void) | null = null;
  public onZombieKilled: ((spec: ZombieSpec, killerFaction: FactionId) => void) | null = null;
  /** Optional callback invoked when infected land stagger/grab-slow/knockback hits on PLAYER_IMMUNE */
  public onHitPlayer: ((stagger: number, slowDuration?: number, knockDir?: THREE.Vector3) => void) | null = null;

  private readonly _onSpitImpact = (impactPos: THREE.Vector3): void => {
    this.vfx.spawnAcidPool(impactPos.x, impactPos.z, 2.5, 6.0);
    this.vfx.spawnBurst(impactPos, 0x62ff2e, 12, 4.8, 1.05);
    this.audio.playAcidSplash(impactPos);
    // Immediate splash damage on direct glob hit (dodging the visible arc avoids this!)
    for (let i = 0; i < this.factions.actors.length; i++) {
      const cand = this.factions.actors[i];
      if (!cand.alive || !this.factions.areHostile('INFECTED', cand.faction)) continue;
      if (Math.abs(cand.position.y - impactPos.y) > 2.2) continue;
      const dx = cand.position.x - impactPos.x;
      const dz = cand.position.z - impactPos.z;
      if (dx * dx + dz * dz <= 1.85 * 1.85) {
        cand.takeDamage(12, 'INFECTED', 'Bio-Spitter Acid', impactPos, false, 0.2);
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

  public get activeCount(): number {
    let n = 0;
    for (let i = 0; i < this.agents.length; i++) if (this.agents[i].alive) n++;
    return n;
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
   * or boss spawns NEVER silently drop when pool is at HARD_PERF_LIMITS.MAX_ACTIVE_ZOMBIES (18).
   */
  public freePoolSlotsForSummon(needed: number, nearPos: THREE.Vector3): void {
    let toFree = this.activeCount + needed - HARD_PERF_LIMITS.MAX_ACTIVE_ZOMBIES;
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

  public async spawn(
    category: ZombieCategoryId,
    pos: THREE.Vector3,
    forceRecycleIfFull = false
  ): Promise<ZombieAgent | null> {
    if (this.activeCount >= HARD_PERF_LIMITS.MAX_ACTIVE_ZOMBIES) {
      if (category === 'specimen0' || forceRecycleIfFull) {
        this.freePoolSlotsForSummon(1, pos);
      } else {
        return null;
      }
    }

    const spec = ZOMBIE_SPECS[category];
    const gltf = await this.assets.loadGLTF(spec.modelUrl);

    // Re-check pool cap after async GLTF yield
    if (this.activeCount >= HARD_PERF_LIMITS.MAX_ACTIVE_ZOMBIES) {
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
      castShadow: Boolean(spec.isBoss),
      isZombie: true,
      archetype,
      stripTinySubmeshes: !spec.isBoss,
      modelUrl: spec.modelUrl
    });
    this.assets.decorateZombie(rigged, spec);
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
      animLodFlip: false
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
    if (!agent.alive) return;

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
      this.vfx.spawnBurst(hitPos, 0x77ff22, 16, 6.0, 1.25);
    }

    agent.hp -= dmg;
    agent.actor.hp = Math.max(0, agent.hp);
    agent.hitFlashTimer = 0.12;
    this.assets.setActorHitFlash(agent.rigged, true, agent.spec.id === 'spitter' ? 'acid' : 'crimson');

    if (isWeakspotHit) {
      this.vfx.spawnBurst(hitPos, agent.spec.id === 'spitter' ? 0x88ff33 : 0xff3b1f, 14, 5.6, 1.15);
    } else if (agent.spec.id === 'brute' && !isHeadshot) {
      // Chitinous frontal armor deflection spark
      this.vfx.spawnBurst(hitPos, 0xc4a878, 5, 4.4, 0.7);
    } else {
      this.vfx.spawnBurst(hitPos, agent.spec.id === 'spitter' ? 0x62ff2e : 0x7a1216, isHeadshot ? 11 : 6, 4.6, isHeadshot ? 1.1 : 0.8);
    }

    if (stagger >= 0.7 && !agent.spec.isBoss) {
      agent.staggerTimer = Math.max(agent.staggerTimer, 0.35);
      agent.actor.stunTimer = agent.staggerTimer;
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
            const spawnPt = new THREE.Vector3(
              agent.position.x + Math.cos(ang) * 4.5,
              agent.position.y,
              agent.position.z + Math.sin(ang) * 4.5
            );
            void this.spawn('sprinter', spawnPt, true);
          }
        }
      }
      return;
    }

    // Killed — play real Mixamo ground-collapse death mocap + spatial wet death rattle!
    agent.alive = false;
    agent.actor.alive = false;
    agent.state = 'DEAD';
    agent.deathTimer = 3.4;
    agent.rigged.playAction('death', 0.12, true);
    this.audio.playZombieVocal('death_rattle', agent.position);
    if (agent.spec.id === 'spitter' && isHeadshot) {
      // Ruptured throat sac leaves a small corrosive puddle on death
      this.vfx.spawnAcidPool(agent.position.x, agent.position.z, 1.8, 3.5);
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

    for (let i = this.agents.length - 1; i >= 0; i--) {
      const a = this.agents[i];

      if (!a.alive) {
        if (a.hitFlashTimer > 0) {
          a.hitFlashTimer = 0;
          this.assets.setActorHitFlash(a.rigged, false);
        }
        a.deathTimer -= dt;
        const groundY = physics.getGroundHeight(a.position.x, a.position.z);
        a.rigged.root.position.y = THREE.MathUtils.lerp(a.rigged.root.position.y, groundY, Math.min(1, dt * 10));
        if (a.rigged.isDeadAnim) {
          a.rigged.mixer.update(dt);
        } else {
          // Graceful fallback if death clip ever failed to load
          a.rigged.root.rotation.x = THREE.MathUtils.lerp(a.rigged.root.rotation.x, -Math.PI * 0.48, Math.min(1, dt * 6));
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
      a.lungeTimer = Math.max(0, a.lungeTimer - dt);
      const wasRoaring = a.roarTimer > 0;
      a.roarTimer = Math.max(0, a.roarTimer - dt);
      a.stalkerDuckTimer = Math.max(0, a.stalkerDuckTimer - dt);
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

      // Track LOS loss timeout (fixes infinite wallhack tracking!)
      if (a.targetActor && a.targetActor.alive) {
        if (!a.hasTargetLos) {
          a.losLostTimer += dt;
          if (a.losLostTimer >= 4.5) {
            a.investigatePos.copy(a.lastKnownTargetPos);
            a.targetActor = null;
            a.losLostTimer = 0;
            a.chargeWindupTimer = 0;
            a.chargeActiveTimer = 0;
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
        a.state = 'ROAM';
        a.roamCenter.copy(a.position);
        a.roamTimer = 0;
      }

      if (a.staggerTimer > 0) {
        a.chargeWindupTimer = 0;
        a.chargeActiveTimer = 0;
        a.unstickTimer = 0;
        a.lastCheckX = a.position.x;
        a.lastCheckZ = a.position.z;
        a.stuckCheckTimer = 0.55;
        a.rigged.mixer.update(dt * 0.35);
        this.assets.applyZombieHunchPose(a.rigged, a.spec.id, this.elapsedSec, a.seedPhase, -0.35);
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
      } else if (a.chargeWindupTimer > 0) {
        // Armored Brute / Specimen-0 0.65s telegraphed wind-up roar before straight bull-rush!
        a.chargeWindupTimer = Math.max(0, a.chargeWindupTimer - dt);
        a.lungeTimer = 0.25;
        if (a.targetActor && a.targetActor.alive) {
          this.facePoint(a, a.targetActor.position, dt * 10);
          const dx = a.targetActor.position.x - a.position.x;
          const dz = a.targetActor.position.z - a.position.z;
          const d = Math.hypot(dx, dz);
          if (d > 0.1) a.chargeDir.set(dx / d, 0, dz / d);
        }
        if (a.chargeWindupTimer <= 0) {
          a.chargeActiveTimer = a.spec.id === 'specimen0' ? 1.45 : 1.35;
          a.chargeHitApplied = false;
          a.roarTimer = 0;
          a.rigged.playAction(a.rigged.actions.sprint ? 'sprint' : 'run', 0.08, false, true);
          this.vfx.spawnBurst(a.position, 0xd48b44, 10, 5.2, 1.0);
        }
        desiredMovePos = null;
      } else if (a.chargeActiveTimer > 0) {
        // Straight high-speed bull-rush along locked chargeDir!
        a.chargeActiveTimer = Math.max(0, a.chargeActiveTimer - dt);
        moveSpeed = a.spec.chargeSpeed ?? 6.5;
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
            const hitRad = a.actor.radius + cand.radius + 0.65;
            if (dx * dx + dz * dz <= hitRad * hitRad) {
              a.chargeHitApplied = true;
              a.chargeActiveTimer = 0;
              a.attackCooldown = a.spec.attackCooldown;
              a.lungeTimer = 0.42;
              a.rigged.playAction('attack', 0.08, true);
              const impactDmg = Math.round(a.spec.attackDamage * 1.25);
              cand.takeDamage(impactDmg, 'INFECTED', a.spec.name, cand.position, false, 1.0, a.actor);
              if (cand.faction === 'PLAYER_IMMUNE') {
                this.onHitPlayer?.(1.0, 0.45, a.chargeDir);
              }
              this.vfx.spawnBurst(cand.position, 0xff5522, 14, 6.8, 1.25);
              this.audio.playZombieVocal(a.spec.id === 'specimen0' ? 'boss_roar' : 'brute_roar', a.position);
              if (a.spec.id === 'specimen0') {
                this.triggerSpecimen0Shockwave(a, cand);
              }
              break;
            }
          }
        }

        // Wall-slam self-stagger if charge is stopped dead by cover/wall
        const actualMoved = Math.hypot(a.position.x - this._prevPos.x, a.position.z - this._prevPos.z);
        if (stepDist > 0.04 && actualMoved < stepDist * 0.28 && !a.chargeHitApplied) {
          a.chargeActiveTimer = 0;
          a.staggerTimer = a.spec.isBoss ? 0.3 : 0.6;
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
        const meleeReach = a.spec.meleeRange ?? (a.spec.id === 'spitter' ? 2.0 : a.spec.attackRange);
        const spitMin = a.spec.spitMinRange ?? 4.5;
        const sameLevel = Math.abs(target.position.y - a.position.y) < 2.2;

        // Instant close-quarters LOS verify so zombies standing right next to a target attack IMMEDIATELY!
        if (!a.hasTargetLos && dist <= meleeReach && sameLevel) {
          this._eyeFrom.set(a.position.x, a.position.y + 1.5, a.position.z);
          this._eyeTo.set(target.position.x, target.position.y + 1.35, target.position.z);
          if (physics.hasLineOfSight(this._eyeFrom, this._eyeTo)) {
            a.hasTargetLos = true;
            a.losLostTimer = 0;
            a.lastKnownTargetPos.copy(target.position);
          }
        }

        // Armored Brute / Specimen-0 telegraphed bull-rush initiation
        if (a.spec.chargeSpeed && a.hasTargetLos && sameLevel && dist > 5.8 && dist < 17.0 && a.chargeTimer <= 0) {
          a.chargeTimer = a.spec.id === 'specimen0' ? 5.8 : 5.2;
          a.chargeWindupTimer = 0.65;
          a.roarTimer = 0.65;
          a.state = 'CHARGE';
          const invD = 1 / Math.max(0.1, dist);
          a.chargeDir.set(dx * invD, 0, dz * invD);
          a.rigged.playAction('roar', 0.08, true);
          this.audio.playZombieVocal(a.spec.id === 'specimen0' ? 'boss_roar' : 'brute_roar', a.position);
          this.vfx.spawnBurst(a.position, 0xd48b44, 8, 4.0, 0.9);
          desiredMovePos = null;
        } else if (a.spec.id === 'spitter') {
          // Bio-Spitter: strict 4.5m..18m parabolic acid lob, strict <= 2.0m close-quarters melee!
          if (a.hasTargetLos && dist >= spitMin && dist <= a.spec.attackRange) {
            this.facePoint(a, target.position, dt * 7);
            if (a.attackCooldown <= 0) {
              a.attackCooldown = a.spec.attackCooldown;
              a.lungeTimer = 0.35;
              a.rigged.playAction('attack', 0.08, true);
              this.launchSpitProjectile(a, target.position);
            }
            desiredMovePos = null;
          } else if (dist <= meleeReach && sameLevel) {
            this.facePoint(a, target.position, dt * 9);
            if (a.attackCooldown <= 0) {
              a.attackCooldown = a.spec.attackCooldown * 0.6;
              a.lungeTimer = 0.34;
              a.rigged.playAction('attack', 0.08, true);
              target.takeDamage(
                Math.round(a.spec.attackDamage * 0.65),
                'INFECTED',
                a.spec.name,
                target.position,
                false,
                0.25,
                a.actor
              );
              this.audio.playZombieVocal('attack_snarl', a.position);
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
        } else if (dist <= meleeReach && a.hasTargetLos && sameLevel) {
          // Melee strike against Player OR Purge Corps trooper!
          this.facePoint(a, target.position, dt * 9);
          if (a.attackCooldown <= 0) {
            a.attackCooldown = a.spec.attackCooldown;
            a.lungeTimer = 0.38;
            a.rigged.playAction('attack', 0.08, true);
            const staggerVal =
              a.spec.id === 'specimen0'
                ? 1.15
                : a.spec.id === 'brute'
                ? 0.85
                : a.spec.id === 'shambler'
                ? 0.35
                : 0.4;

            target.takeDamage(
              a.spec.attackDamage,
              'INFECTED',
              a.spec.name,
              target.position,
              false,
              staggerVal,
              a.actor
            );

            if (target.faction === 'PLAYER_IMMUNE') {
              const inv = 1 / Math.max(0.1, dist);
              this._knockDir.set(dx * inv, 0, dz * inv);
              if (a.spec.id === 'shambler') {
                // Shambler grab-slow (0.8s movement slow, stagger = 0.35)
                this.onHitPlayer?.(0.35, a.spec.grabSlowDuration ?? 0.8, this._knockDir);
              } else if (a.spec.id === 'brute' || a.spec.id === 'specimen0') {
                this.onHitPlayer?.(staggerVal, 0.45, this._knockDir);
              }
            }

            this.audio.playZombieVocal(
              a.spec.id === 'specimen0' ? 'boss_roar' : a.spec.id === 'brute' ? 'brute_roar' : 'attack_snarl',
              a.position
            );

            // Specimen-0 real ground shockwave AoE (6.5m radius damaging & staggering Player + Purge Corps!)
            if (a.spec.id === 'specimen0' && a.shockwaveCooldown <= 0) {
              a.shockwaveCooldown = 3.6;
              this.triggerSpecimen0Shockwave(a, target);
            }
          }
          desiredMovePos = null;
        } else if (a.spec.id === 'stalker' && a.hasTargetLos) {
          // Night Stalker shadow flanker + flashlight duck/flank reaction!
          if (this.isStalkerInFlashlightCone(a, physics)) {
            a.stalkerDuckTimer = 0.65;
            // Duck sideways perpendicular to the player's flashlight beam to flank!
            const perpX = -this._flashlightDir.z * a.flankSign;
            const perpZ = this._flashlightDir.x * a.flankSign;
            this._flankPos.set(
              a.position.x + perpX * 6.0 - this._flashlightDir.x * 1.5,
              a.position.y,
              a.position.z + perpZ * 6.0 - this._flashlightDir.z * 1.5
            );
            desiredMovePos = this._flankPos;
            moveSpeed = a.spec.speed * 1.22;
            if (a.stalkerClickTimer > 0.4) {
              a.stalkerClickTimer = 0.15;
            }
          } else if (dist > 2.6 && dist < 15.5) {
            // Curve laterally toward target's rear arc instead of running straight at their rifle!
            const rx = -target.forward.z;
            const rz = target.forward.x;
            const flankSpread = Math.min(4.2, dist * 0.45);
            this._flankPos.set(
              target.position.x - target.forward.x * 1.8 + rx * a.flankSign * flankSpread,
              target.position.y,
              target.position.z - target.forward.z * 1.8 + rz * a.flankSign * flankSpread
            );
            desiredMovePos = this._flankPos;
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
          moveSpeed = a.spec.speed * 0.92;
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
        moveSpeed = a.spec.speed * 0.8;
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

          // Real stuck-detector (every 0.55s while attempting to move and not attacking/roaring)
          if (a.roarTimer <= 0 && a.lungeTimer <= 0 && a.chargeWindupTimer <= 0) {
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
        a.stuckCheckTimer = 0.55;
        a.stuckAccum = 0;
        a.lastCheckX = a.position.x;
        a.lastCheckZ = a.position.z;
      }

      // Parabolic vault jump arc (~1.15m lift over 0.45s) when canVault infected cross rotated waist-high barriers!
      const groundY = physics.getGroundHeight(a.position.x, a.position.z);
      if (a.spec.canVault && moved && a.vaultTimer <= 0 && a.vaultCooldown <= 0) {
        if (physics.checkVaultBarrier(a.position, a.actor.radius)) {
          a.vaultTimer = a.vaultDuration;
          a.vaultCooldown = 0.85;
        }
      }
      if (a.vaultTimer > 0) {
        a.vaultTimer = Math.max(0, a.vaultTimer - dt);
        const progress = 1 - a.vaultTimer / a.vaultDuration;
        const parabolicLift = Math.sin(progress * Math.PI) * 1.15;
        a.position.y = groundY + parabolicLift;
      } else {
        // Subtle Night Stalker low-crouch dip when ducking out of flashlight beam
        const duckDip = a.stalkerDuckTimer > 0 ? -0.18 : 0;
        a.position.y = groundY + duckDip;
      }

      // Sync rigged visual transform & snappy animation crossfade (zero attack-skating!)
      a.rigged.root.position.copy(a.position);
      a.rigged.root.rotation.y = a.yaw;
      a.forward.set(Math.sin(a.yaw), 0, Math.cos(a.yaw));

      const actualSpeed = dt > 1e-4 ? Math.hypot(a.position.x - preMoveX, a.position.z - preMoveZ) / dt : 0;
      const wantsSprint = moved && (a.chargeActiveTimer > 0 || moveSpeed >= 4.4);
      const nextAnim = !moved
        ? 'idle'
        : wantsSprint
        ? a.rigged.actions.sprint
          ? 'sprint'
          : 'run'
        : moveSpeed >= 2.6
        ? 'run'
        : 'walk';
      const roarJustEnded = wasRoaring && a.roarTimer <= 0;
      const forceInterrupt = roarJustEnded || (moved && a.lungeTimer <= 0 && a.roarTimer <= 0);
      if (a.roarTimer <= 0) {
        a.rigged.playAction(nextAnim, 0.08, false, forceInterrupt);
        a.currentAnim = a.rigged.currentActionName;
      }

      let animSpeed = 1.0;
      if (a.chargeActiveTimer > 0) {
        animSpeed = THREE.MathUtils.clamp(actualSpeed / 4.8, 1.15, 1.45);
      } else if (moved) {
        const refSpeed = nextAnim === 'sprint' ? 4.8 : nextAnim === 'run' ? 3.0 : 2.0;
        animSpeed = THREE.MathUtils.clamp(actualSpeed / refSpeed, 0.95, 1.45);
      }
      if (!a.rigged.root.visible) {
        a.animSkipAccum = Math.min(0.2, a.animSkipAccum + dt * animSpeed);
        continue;
      }
      let stepAnimDt = dt * animSpeed + a.animSkipAccum;
      let farFromPlayer = false;
      for (let pi = 0; pi < this.factions.actors.length; pi++) {
        const pa = this.factions.actors[pi];
        if (pa.faction === 'PLAYER_IMMUNE') {
          const dpx = a.position.x - pa.position.x;
          const dpz = a.position.z - pa.position.z;
          farFromPlayer = dpx * dpx + dpz * dpz > 484; // > 22m
          break;
        }
      }
      if (farFromPlayer && a.lungeTimer <= 0 && a.roarTimer <= 0) {
        a.animLodFlip = !a.animLodFlip;
        if (a.animLodFlip) {
          a.animSkipAccum = Math.min(0.15, stepAnimDt);
          continue;
        }
      }
      a.animSkipAccum = 0;
      a.rigged.mixer.update(Math.min(0.16, stepAnimDt));

      // Subtle additive organic head twitch / duck posture (real Mixamo mocap drives all limbs!)
      const lungeVal =
        a.lungeTimer > 0
          ? Math.sin((a.lungeTimer / 0.38) * Math.PI)
          : a.vaultTimer > 0
          ? 0.45
          : a.stalkerDuckTimer > 0
          ? -0.25
          : 0;
      this.assets.applyZombieHunchPose(a.rigged, a.spec.id, this.elapsedSec, a.seedPhase, lungeVal);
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

    if (a.position.y > 2.0) {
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
    const elevated = a.position.y > 2.0;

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

  private launchSpitProjectile(a: ZombieAgent, targetPos: THREE.Vector3): void {
    this._spitStart.set(a.position.x, a.position.y + 1.5, a.position.z);
    this._spitTarget.set(targetPos.x, targetPos.y + 0.08, targetPos.z);
    this.audio.playZombieVocal('spitter_gurgle', a.position);
    this.vfx.spawnSpitProjectile(this._spitStart, this._spitTarget, this._onSpitImpact);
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
      if (
        dSq > 3.2 * 3.2 &&
        (this.factions.isPointInSmokeOrShroud(cand.position) ||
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
        const smokeBlocked =
          tDistSq > 3.2 * 3.2 &&
          (this.factions.isPointInSmokeOrShroud(a.targetActor.position) ||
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
          // Rabid Sprinter aggro shriek alerts nearby walkers!
          a.roarTimer = 0.52;
          a.rigged.playAction('roar', 0.08, true);
          this.audio.playZombieVocal('sprinter_shriek', a.position);
          this.factions.emitSound(a.position, 18, 0.75, 'INFECTED');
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
    for (let i = this.agents.length - 1; i >= 0; i--) {
      this.removeAgentAt(i);
    }
  }

  private removeAgentAt(idx: number): void {
    const a = this.agents[idx];
    this.invalidateNavCache(a.id);
    this.factions.unregisterActor(a.actor);
    this.scene.remove(a.rigged.root);
    this.assets.disposeObjectHierarchy(a.rigged.root);
    this.agents.splice(idx, 1);
  }
}
