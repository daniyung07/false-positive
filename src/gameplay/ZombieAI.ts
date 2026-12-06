import * as THREE from 'three';
import { ZOMBIE_SPECS, type FactionId, type ZombieCategoryId, type ZombieSpec } from '../config/enemies';
import { HARD_PERF_LIMITS } from '../config/thermalPresets';
import type { AssetLoader, RiggedActorInstance } from '../engine/AssetLoader';
import type { AudioManager } from '../engine/AudioManager';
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
  investigatePos: THREE.Vector3;
  waypoint: THREE.Vector3;
  repathTimer: number;
  sensorTimer: number;
  attackCooldown: number;
  staggerTimer: number;
  chargeTimer: number;
  phase2Triggered: boolean;
  deathTimer: number;
  currentAnim: string;
  roamCenter: THREE.Vector3;
  seedPhase: number;
  lungeTimer: number;
  hitFlashTimer: number;
}

/**
 * Manages the pooled Infected faction (max 18 active simultaneously per blueprint).
 * All 6 infected archetypes: Shambler, Rabid Sprinter, Bio-Spitter, Night Stalker, Armored Brute, Specimen-0.
 * Perception strictly staggered at 5 Hz: squared distance -> FOV dot -> three-mesh-bvh occlusion raycast.
 */
export class ZombieManager {
  public agents: ZombieAgent[] = [];
  private scene: THREE.Scene;
  private assets: AssetLoader;
  private audio: AudioManager;
  private vfx: VFXPool;
  private factions: FactionMatrix;
  private nav: NavMeshManager;
  private idCounter = 0;
  private elapsedSec = 0;

  private readonly _eyeFrom = new THREE.Vector3();
  private readonly _eyeTo = new THREE.Vector3();
  private readonly _toTarget = new THREE.Vector3();

  public onBossPhase2: ((pos: THREE.Vector3) => void) | null = null;
  public onZombieKilled: ((spec: ZombieSpec, killerFaction: FactionId) => void) | null = null;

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

  public async spawn(category: ZombieCategoryId, pos: THREE.Vector3): Promise<ZombieAgent | null> {
    if (this.activeCount >= HARD_PERF_LIMITS.MAX_ACTIVE_ZOMBIES) {
      return null;
    }

    const spec = ZOMBIE_SPECS[category];
    const gltf = await this.assets.loadGLTF('assets/models/soldier.glb');

    // Class-distinct inhuman silhouettes (gaunt sprinters/stalkers vs hulking brutes/tyrants!)
    const scaleVec: [number, number, number] =
      category === 'sprinter'
        ? [0.82, 1.04, 0.82]
        : category === 'stalker'
        ? [0.80, 1.08, 0.80]
        : category === 'spitter'
        ? [0.96, 1.02, 1.08]
        : category === 'brute'
        ? [1.54, 1.32, 1.46]
        : category === 'specimen0'
        ? [1.85, 1.66, 1.76]
        : [0.92, 0.98, 0.92];

    const zombieVariant =
      category === 'spitter'
        ? 'spitter'
        : category === 'sprinter' || category === 'specimen0'
        ? 'bloodied'
        : category === 'stalker'
        ? 'shadow'
        : 'default';

    const rigged = this.assets.instantiateRiggedActor(gltf, {
      tint: spec.bodyTint,
      emissive: 0x000000,
      emissiveIntensity: 0.0,
      scale: spec.scale,
      scaleVec,
      roughness: 0.96,
      metalness: 0.02,
      castShadow: true,
      isZombie: true,
      zombieVariant
    });
    this.assets.decorateZombie(rigged, spec);
    rigged.root.position.copy(pos);
    this.scene.add(rigged.root);

    const id = `zom_${++this.idCounter}`;
    const position = pos.clone();
    const forward = new THREE.Vector3(0, 0, 1);

    const agent: ZombieAgent = {
      id,
      spec,
      rigged,
      actor: null as unknown as CombatActor,
      position,
      forward,
      yaw: Math.random() * Math.PI * 2,
      hp: spec.maxHp,
      maxHp: spec.maxHp,
      alive: true,
      state: 'ROAM',
      targetActor: null,
      investigatePos: pos.clone(),
      waypoint: pos.clone(),
      repathTimer: Math.random() * 0.4,
      sensorTimer: Math.random() * 0.2,
      attackCooldown: 0.4,
      staggerTimer: 0,
      chargeTimer: 0,
      phase2Triggered: false,
      deathTimer: 0,
      currentAnim: 'Idle',
      roamCenter: pos.clone(),
      seedPhase: Math.random() * Math.PI * 2,
      lungeTimer: 0,
      hitFlashTimer: 0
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
      takeDamage: (amount, attackerFaction, attackerName, hitPos, isHeadshot, stagger = 0) => {
        this.damageAgent(agent, amount, attackerFaction, attackerName, hitPos, Boolean(isHeadshot), stagger);
      }
    };
    agent.actor = actor;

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
    stagger: number
  ): void {
    if (!agent.alive) return;

    // Armored Brute torso resists light non-headshot hits
    let dmg = amount;
    if (agent.spec.id === 'brute' && !isHeadshot) {
      dmg *= 0.65;
    }

    agent.hp -= dmg;
    agent.actor.hp = Math.max(0, agent.hp);
    agent.hitFlashTimer = 0.14;
    this.vfx.spawnBurst(hitPos, agent.spec.id === 'spitter' ? 0x62ff2e : 0x7a1216, isHeadshot ? 11 : 6, 4.6, isHeadshot ? 1.1 : 0.8);

    if (stagger >= 0.7 && !agent.spec.isBoss) {
      agent.staggerTimer = Math.max(agent.staggerTimer, 0.35);
    }

    // Immediate aggro onto attacker if alive
    if (agent.hp > 0) {
      const attacker = this.factions.actors.find((a) => a.alive && a.faction === attackerFaction);
      if (attacker && (!agent.targetActor || !agent.targetActor.alive)) {
        agent.targetActor = attacker;
        agent.state = 'CHASE';
      }

      // Specimen-0 Phase 2 (< 50% HP): roar + summon 4 Rabid Sprinters!
      if (agent.spec.id === 'specimen0' && !agent.phase2Triggered && agent.hp < agent.maxHp * 0.5) {
        agent.phase2Triggered = true;
        this.audio.playInfectedRoar(true);
        this.vfx.spawnBurst(agent.position, 0xff2244, 20, 8.0, 1.5);
        this.onBossPhase2?.(agent.position);
      }
      return;
    }

    // Killed
    agent.alive = false;
    agent.actor.alive = false;
    agent.state = 'DEAD';
    agent.deathTimer = 2.6;
    this.factions.reportKill(attackerName, attackerFaction, agent.spec.name, 'INFECTED');
    this.onZombieKilled?.(agent.spec, attackerFaction);
  }

  public update(dt: number, physics: PhysicsWorld): void {
    this.elapsedSec += dt;
    for (let i = this.agents.length - 1; i >= 0; i--) {
      const a = this.agents[i];

      if (!a.alive) {
        a.deathTimer -= dt;
        // Fall backward cleanly
        a.rigged.root.rotation.x = THREE.MathUtils.lerp(a.rigged.root.rotation.x, -Math.PI * 0.48, Math.min(1, dt * 6));
        a.rigged.root.position.y = THREE.MathUtils.lerp(a.rigged.root.position.y, 0.14, Math.min(1, dt * 5));
        if (a.deathTimer <= 0) {
          this.removeAgentAt(i);
        }
        continue;
      }

      a.attackCooldown = Math.max(0, a.attackCooldown - dt);
      a.staggerTimer = Math.max(0, a.staggerTimer - dt);
      a.chargeTimer = Math.max(0, a.chargeTimer - dt);
      a.lungeTimer = Math.max(0, a.lungeTimer - dt);

      // Brief visceral crimson bullet impact flash that cleanly resets to 0 emissive (no permanent neon glow!)
      if (a.hitFlashTimer > 0) {
        a.hitFlashTimer = Math.max(0, a.hitFlashTimer - dt);
        const k = a.hitFlashTimer / 0.14;
        for (let mIdx = 0; mIdx < a.rigged.materials.length; mIdx++) {
          const mat = a.rigged.materials[mIdx] as THREE.MeshStandardMaterial;
          if (mat.emissive) {
            if (k > 0.01) {
              mat.emissive.setHex(a.spec.id === 'spitter' ? 0x26440c : 0x5c0e0e);
              mat.emissiveIntensity = k * 0.65;
            } else {
              mat.emissive.setHex(0x000000);
              mat.emissiveIntensity = 0;
            }
          }
        }
      }

      // 5 Hz staggered perception pipeline (squared distance -> FOV dot -> three-mesh-bvh raycast)
      a.sensorTimer -= dt;
      if (a.sensorTimer <= 0) {
        a.sensorTimer = 0.2;
        this.runPerception(a, physics);
      }

      if (a.staggerTimer > 0) {
        a.rigged.mixer.update(dt * 0.35);
        this.assets.applyZombieHunchPose(a.rigged, a.spec.id, this.elapsedSec, a.seedPhase, -0.35);
        continue;
      }

      let desiredMovePos: THREE.Vector3 | null = null;
      let moveSpeed = a.spec.speed;

      if (a.targetActor && a.targetActor.alive) {
        const dx = a.targetActor.position.x - a.position.x;
        const dz = a.targetActor.position.z - a.position.z;
        const dist = Math.hypot(dx, dz);

        // Armored Brute / Specimen-0 shoulder charge telegraph
        if (a.spec.chargeSpeed && dist > 6 && dist < 16 && a.chargeTimer <= 0) {
          a.chargeTimer = 4.2;
          a.state = 'CHARGE';
          this.audio.playInfectedRoar(true);
        }
        if (a.state === 'CHARGE' && a.chargeTimer > 2.4) {
          moveSpeed = a.spec.chargeSpeed ?? a.spec.speed * 1.8;
        } else {
          a.state = 'CHASE';
        }

        // Bio-Spitter ranged corrosive acid lobbing!
        if (a.spec.id === 'spitter' && dist <= a.spec.attackRange && dist >= 4.5) {
          this.facePoint(a, a.targetActor.position, dt * 7);
          if (a.attackCooldown <= 0) {
            a.attackCooldown = a.spec.attackCooldown;
            a.lungeTimer = 0.35;
            const aim = a.targetActor.position;
            const start = new THREE.Vector3(a.position.x, a.position.y + 1.5, a.position.z);
            this.vfx.spawnTracer(start, aim, 0x62ff2e, false);
            this.vfx.spawnAcidPool(aim.x, aim.z, 2.5, 6.0);
            this.vfx.spawnBurst(aim, 0x62ff2e, 10, 4.5, 1.0);
            this.audio.playInfectedRoar(false);
          }
          desiredMovePos = null;
        } else if (dist <= a.spec.attackRange) {
          // Melee strike against Player OR Purge Corps trooper!
          this.facePoint(a, a.targetActor.position, dt * 9);
          if (a.attackCooldown <= 0) {
            a.attackCooldown = a.spec.attackCooldown;
            a.lungeTimer = 0.38;
            a.targetActor.takeDamage(
              a.spec.attackDamage,
              'INFECTED',
              a.spec.name,
              a.targetActor.position,
              false,
              a.spec.isBoss ? 1.2 : 0.4
            );
            this.audio.playInfectedRoar(a.spec.id === 'brute' || a.spec.id === 'specimen0');

            // Specimen-0 ground shockwave AoE
            if (a.spec.id === 'specimen0') {
              this.vfx.spawnBurst(a.position, 0xff4422, 16, 7.5, 1.5);
            }
          }
          desiredMovePos = null;
        } else {
          desiredMovePos = a.targetActor.position;
        }
      } else if (a.state === 'INVESTIGATE') {
        const dist = Math.hypot(a.investigatePos.x - a.position.x, a.investigatePos.z - a.position.z);
        if (dist < 2.2) {
          a.state = 'ROAM';
        } else {
          desiredMovePos = a.investigatePos;
          moveSpeed = a.spec.speed * 0.92;
        }
      } else {
        // Drift steadily from Freight Depot toward the Central Switchyard so crossfire stays lively
        const d = Math.hypot(a.investigatePos.x - a.position.x, a.investigatePos.z - a.position.z);
        if (d < 2.5) {
          a.investigatePos.set(
            THREE.MathUtils.clamp(a.roamCenter.x + (Math.random() - 0.5) * 28, -50, 48),
            0,
            THREE.MathUtils.clamp(a.roamCenter.z + (Math.random() - 0.5) * 24, -48, 32)
          );
        }
        desiredMovePos = a.investigatePos;
        moveSpeed = a.spec.speed * 0.55;
      }

      // Move along navcat path waypoint
      let moved = false;
      if (desiredMovePos) {
        a.repathTimer -= dt;
        if (a.repathTimer <= 0) {
          a.repathTimer = 0.45;
          this.nav.computeNextWaypoint(a.position, desiredMovePos, a.waypoint);
        }
        const tx = a.waypoint.x - a.position.x;
        const tz = a.waypoint.z - a.position.z;
        const len = Math.hypot(tx, tz);
        if (len > 0.15) {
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
      }

      // Sync rigged visual transform & animation crossfade
      a.rigged.root.position.copy(a.position);
      a.rigged.root.rotation.y = a.yaw;
      a.forward.set(Math.sin(a.yaw), 0, Math.cos(a.yaw));

      const nextAnim = !moved ? 'Idle' : moveSpeed > 3.6 ? 'Run' : 'Walk';
      if (nextAnim !== a.currentAnim && a.rigged.actions[nextAnim]) {
        a.rigged.actions[a.currentAnim]?.fadeOut(0.18);
        a.rigged.actions[nextAnim].reset().fadeIn(0.18).play();
        a.currentAnim = nextAnim;
      }
      a.rigged.mixer.update(dt * (moveSpeed > 4.5 ? 1.35 : 0.95));
      // Apply hunched clawing undead pose override every frame!
      const lungeVal = a.lungeTimer > 0 ? Math.sin((a.lungeTimer / 0.38) * Math.PI) : 0;
      this.assets.applyZombieHunchPose(a.rigged, a.spec.id, this.elapsedSec, a.seedPhase, lungeVal);
    }
  }

  private runPerception(a: ZombieAgent, physics: PhysicsWorld): void {
    // 1. Check acoustic distractions FIRST (flares & loud gunfire lure packs cleanly to sound origin!)
    const stim = this.factions.findLoudestStimulus(a.position, a.spec.hearingMult, true);
    if (stim && stim.isFlare) {
      // Thrown flare overrides chase if within flare pull range!
      a.targetActor = null;
      a.investigatePos.copy(stim.origin);
      a.state = 'INVESTIGATE';
      return;
    }

    // 2. Visual check ordered cheapest -> most expensive: squared distance -> FOV dot -> BVH raycast
    const rangeSq = a.spec.sightRange * a.spec.sightRange;
    let bestTarget: CombatActor | null = null;
    let bestDistSq = rangeSq;

    this._eyeFrom.set(a.position.x, a.position.y + 1.5, a.position.z);

    for (let i = 0; i < this.factions.actors.length; i++) {
      const cand = this.factions.actors[i];
      if (!cand.alive || !this.factions.areHostile('INFECTED', cand.faction)) continue;

      const dx = cand.position.x - a.position.x;
      const dz = cand.position.z - a.position.z;
      const dSq = dx * dx + dz * dz;
      if (dSq >= bestDistSq) continue;

      // Close proximity (< 7m) bypasses FOV cone (scent/vibration)
      if (dSq > 49) {
        const invD = 1 / Math.sqrt(dSq);
        const dot = (dx * invD) * a.forward.x + (dz * invD) * a.forward.z;
        if (dot < a.spec.fovCos) continue;
      }

      // Most expensive check last: three-mesh-bvh occlusion raycast
      this._eyeTo.set(cand.position.x, cand.position.y + 1.35, cand.position.z);
      if (physics.hasLineOfSight(this._eyeFrom, this._eyeTo)) {
        bestDistSq = dSq;
        bestTarget = cand;
      }
    }

    if (bestTarget) {
      const wasCalm = a.state === 'ROAM';
      a.targetActor = bestTarget;
      a.state = 'CHASE';
      // Rabid Sprinter aggro scream alerts nearby walkers!
      if (wasCalm && a.spec.id === 'sprinter') {
        this.audio.playInfectedRoar(false);
        this.factions.emitSound(a.position, 18, 0.75, 'INFECTED');
      }
    } else if (stim) {
      // Investigate sound origin without teleporting omniscient awareness onto player
      if (!a.targetActor || !a.targetActor.alive) {
        a.investigatePos.copy(stim.origin);
        a.state = 'INVESTIGATE';
      }
    } else if (a.targetActor && !a.targetActor.alive) {
      a.targetActor = null;
      a.state = 'ROAM';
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

  public clearAll(): void {
    for (let i = this.agents.length - 1; i >= 0; i--) {
      this.removeAgentAt(i);
    }
  }

  private removeAgentAt(idx: number): void {
    const a = this.agents[idx];
    this.factions.unregisterActor(a.actor);
    this.scene.remove(a.rigged.root);
    this.assets.disposeObjectHierarchy(a.rigged.root);
    this.agents.splice(idx, 1);
  }
}
