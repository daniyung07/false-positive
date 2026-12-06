import * as THREE from 'three';
import { HUMAN_SPECS, type FactionId, type HumanClassId, type HumanSpec } from '../config/enemies';
import { HARD_PERF_LIMITS } from '../config/thermalPresets';
import type { AssetLoader, RiggedActorInstance } from '../engine/AssetLoader';
import type { AudioManager } from '../engine/AudioManager';
import type { NavMeshManager } from '../engine/NavMeshManager';
import type { VFXPool } from '../engine/ObjectPool';
import type { PhysicsWorld } from '../engine/PhysicsWorld';
import type { CombatActor, FactionMatrix } from './FactionMatrix';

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
  waypoint: THREE.Vector3;
  homePos: THREE.Vector3;
  repathTimer: number;
  sensorTimer: number;
  fireCooldown: number;
  burstRemaining: number;
  mag: number;
  reloadTimer: number;
  staggerTimer: number;
  deathTimer: number;
  currentAnim: string;
  laserLine?: THREE.Line;
  strafeSign: number;
  strafeTimer: number;
}

/**
 * Manages The Purge Corps (Aegis Containment Division — max 8 active troopers simultaneously).
 * All 5 classes: CBRN Patrol Trooper, CQB Breacher, Ballistic Shield Enforcer, Perimeter Watchman, Commander Vance ('The Warden').
 * Shares an irreversible Squad Blackboard (PATROL -> SWEEP_ALERT) and actively engages both Infected swarms and the Player!
 */
export class HumanSquadManager {
  public agents: HumanAgent[] = [];
  private scene: THREE.Scene;
  private assets: AssetLoader;
  private audio: AudioManager;
  private vfx: VFXPool;
  private factions: FactionMatrix;
  private nav: NavMeshManager;
  private idCounter = 0;

  private readonly _eyeFrom = new THREE.Vector3();
  private readonly _eyeTo = new THREE.Vector3();
  private readonly _shotDir = new THREE.Vector3();
  private readonly _muzzle = new THREE.Vector3();
  private readonly _hitPt = new THREE.Vector3();

  public onHumanKilled: ((spec: HumanSpec, killerFaction: FactionId) => void) | null = null;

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

  public async spawn(
    classId: HumanClassId,
    pos: THREE.Vector3,
    isPerchedSniper = false
  ): Promise<HumanAgent | null> {
    if (this.activeCount >= HARD_PERF_LIMITS.MAX_ACTIVE_HUMANS) {
      return null;
    }

    const spec = HUMAN_SPECS[classId];
    const gltf = await this.assets.loadGLTF('assets/models/soldier.glb');
    const rigged = this.assets.instantiateRiggedActor(gltf, {
      tint: spec.armorTint,
      scale: spec.scale,
      roughness: 0.84,
      metalness: 0.14,
      castShadow: true
    });
    const deco = this.assets.decorateHumanEnemy(rigged, spec);
    rigged.root.position.copy(pos);
    this.scene.add(rigged.root);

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
      waypoint: pos.clone(),
      homePos: pos.clone(),
      repathTimer: Math.random() * 0.4,
      sensorTimer: Math.random() * 0.2,
      fireCooldown: 0.4,
      burstRemaining: spec.burstCount,
      mag: spec.magSize,
      reloadTimer: 0,
      staggerTimer: 0,
      deathTimer: 0,
      currentAnim: 'Idle',
      laserLine: deco.laserLine,
      strafeSign: Math.random() > 0.5 ? 1 : -1,
      strafeTimer: 2.0 + Math.random() * 2.0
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
    agent: HumanAgent,
    amount: number,
    attackerFaction: FactionId,
    attackerName: string,
    hitPos: THREE.Vector3,
    isHeadshot: boolean,
    stagger: number
  ): void {
    if (!agent.alive) return;

    agent.hp -= amount;
    agent.actor.hp = Math.max(0, agent.hp);
    this.vfx.spawnBurst(hitPos, 0xc82222, isHeadshot ? 10 : 5, 4.2, isHeadshot ? 1.0 : 0.75);

    if (stagger >= 0.85 && !agent.spec.isBoss) {
      agent.staggerTimer = Math.max(agent.staggerTimer, 0.35);
    }

    // Irreversible Squad Blackboard escalation!
    const attacker = this.factions.actors.find((a) => a.alive && a.faction === attackerFaction);
    if (attacker) {
      agent.targetActor = attacker;
      this.factions.reportPurgeAlert(attacker.position, attackerFaction, performance.now() / 1000, attackerFaction === 'PLAYER_IMMUNE');
    }

    if (agent.hp <= 0) {
      agent.alive = false;
      agent.actor.alive = false;
      agent.deathTimer = 3.0;
      if (agent.laserLine) agent.laserLine.visible = false;
      this.factions.reportKill(attackerName, attackerFaction, agent.spec.name, 'PURGE_CORPS');
      this.onHumanKilled?.(agent.spec, attackerFaction);
    }
  }

  public update(
    dt: number,
    physics: PhysicsWorld,
    timeSec: number,
    playerSymbiosisRangeMult: number
  ): void {
    for (let i = this.agents.length - 1; i >= 0; i--) {
      const a = this.agents[i];
      if (!a.alive) {
        a.deathTimer -= dt;
        a.rigged.root.rotation.x = THREE.MathUtils.lerp(a.rigged.root.rotation.x, Math.PI * 0.47, Math.min(1, dt * 6));
        a.rigged.root.position.y = THREE.MathUtils.lerp(a.rigged.root.position.y, a.isPerchedSniper ? 5.25 : 0.14, Math.min(1, dt * 5));
        if (a.deathTimer <= 0) {
          this.removeAgentAt(i);
        }
        continue;
      }

      a.fireCooldown = Math.max(0, a.fireCooldown - dt);
      a.staggerTimer = Math.max(0, a.staggerTimer - dt);
      a.strafeTimer -= dt;
      if (a.strafeTimer <= 0) {
        a.strafeSign *= -1;
        a.strafeTimer = 1.8 + Math.random() * 2.2;
      }

      if (a.reloadTimer > 0) {
        a.reloadTimer -= dt;
        if (a.reloadTimer <= 0) {
          a.mag = a.spec.magSize;
          a.burstRemaining = a.spec.burstCount;
        }
      }

      // Acid pool damage forces entrenched Shield Enforcers & troopers out of cover!
      for (let pIdx = 0; pIdx < this.vfx.acidPools.length; pIdx++) {
        const pool = this.vfx.acidPools[pIdx];
        if (!pool.active) continue;
        const dx = a.position.x - pool.pos.x;
        const dz = a.position.z - pool.pos.z;
        if (dx * dx + dz * dz < pool.radius * pool.radius) {
          a.actor.takeDamage(16 * dt, 'INFECTED', 'Bio-Spitter Acid', a.position, false, 0);
        }
      }
      if (!a.alive) continue;

      // 5 Hz staggered perception
      a.sensorTimer -= dt;
      if (a.sensorTimer <= 0) {
        a.sensorTimer = 0.2;
        this.runPerception(a, physics, timeSec, playerSymbiosisRangeMult);
      }

      if (a.staggerTimer > 0) {
        a.rigged.mixer.update(dt * 0.35);
        continue;
      }

      let moved = false;
      const target = a.targetActor && a.targetActor.alive ? a.targetActor : null;

      if (target) {
        const dx = target.position.x - a.position.x;
        const dz = target.position.z - a.position.z;
        const dist = Math.hypot(dx, dz);

        this.faceDirection(a, dx, dz, dt * 8.5);

        this._eyeFrom.set(a.position.x, a.position.y + 1.55, a.position.z);
        this._eyeTo.set(target.position.x, target.position.y + 1.25, target.position.z);
        const hasLos = dist <= a.spec.engageRange && physics.hasLineOfSight(this._eyeFrom, this._eyeTo);

        // Tactical spacing & bounding movement (unless perched on watchtower)
        if (!a.isPerchedSniper) {
          const idealMin = a.spec.id === 'breacher' ? 6.5 : a.spec.id === 'shield' ? 9.0 : 14.0;
          const idealMax = a.spec.engageRange * 0.85;

          if (!hasLos || dist > idealMax) {
            // Advance via navcat NavMesh
            a.repathTimer -= dt;
            if (a.repathTimer <= 0) {
              a.repathTimer = 0.55;
              this.nav.computeNextWaypoint(a.position, target.position, a.waypoint);
            }
            const wx = a.waypoint.x - a.position.x;
            const wz = a.waypoint.z - a.position.z;
            const wLen = Math.hypot(wx, wz);
            if (wLen > 0.2) {
              physics.resolveCircleMovement(
                a.position,
                (wx / wLen) * a.spec.speed * dt,
                (wz / wLen) * a.spec.speed * dt,
                a.actor.radius
              );
              moved = true;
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
          } else if (a.spec.id !== 'shield') {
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

        // Fire disciplined bursts at Player OR Infected!
        if (hasLos && a.fireCooldown <= 0 && a.reloadTimer <= 0) {
          this.fireBurstShot(a, target, physics);
        }
      } else if (this.factions.purgeBlackboard.alertState === 'SWEEP_ALERT' && !a.isPerchedSniper) {
        // Irreversible SWEEP_ALERT: converge in overlapping pairs onto shared Blackboard LKP!
        const lkp = this.factions.purgeBlackboard.lastKnownTargetPos;
        const dist = Math.hypot(lkp.x - a.position.x, lkp.z - a.position.z);
        if (dist > 7.5) {
          a.repathTimer -= dt;
          if (a.repathTimer <= 0) {
            a.repathTimer = 0.7;
            this.nav.computeNextWaypoint(a.position, lkp, a.waypoint);
          }
          const wx = a.waypoint.x - a.position.x;
          const wz = a.waypoint.z - a.position.z;
          const wLen = Math.hypot(wx, wz);
          if (wLen > 0.2) {
            physics.resolveCircleMovement(
              a.position,
              (wx / wLen) * a.spec.speed * 0.85 * dt,
              (wz / wLen) * a.spec.speed * 0.85 * dt,
              a.actor.radius
            );
            this.faceDirection(a, wx, wz, dt * 6);
            moved = true;
          }
        } else {
          // Sweep scanning rotation
          a.yaw += Math.sin(timeSec * 1.4 + i) * 0.6 * dt;
        }
      } else if (a.isPerchedSniper) {
        // Perimeter Watchman sweeps red laser across Sector 7 switchyard
        a.yaw = Math.PI + Math.sin(timeSec * 0.55 + i * 1.7) * 0.85;
      }

      // Sync visual transform, sniper laser sweep & animation
      a.rigged.root.position.copy(a.position);
      a.rigged.root.rotation.y = a.yaw;
      a.forward.set(Math.sin(a.yaw), 0, Math.cos(a.yaw));

      if (a.laserLine) {
        a.laserLine.visible = true;
        const posAttr = a.laserLine.geometry.getAttribute('position') as THREE.BufferAttribute;
        this._eyeFrom.set(a.position.x, a.position.y + 1.5, a.position.z);
        let desiredLen = 38;
        let localEndY = 0.2;
        if (target) {
          const dist = Math.min(58, a.position.distanceTo(target.position));
          const dy = target.position.y + 1.2 - (a.position.y + 1.5);
          this._shotDir.set(
            target.position.x - a.position.x,
            dy,
            target.position.z - a.position.z
          ).normalize();
          const wallDist = physics.raycastStatic(this._eyeFrom, this._shotDir, dist);
          desiredLen = Math.min(dist, wallDist);
          const ratio = desiredLen / Math.max(0.01, dist);
          localEndY = 1.5 + dy * ratio;
        } else {
          this._shotDir.set(a.forward.x, -0.12, a.forward.z).normalize();
          desiredLen = physics.raycastStatic(this._eyeFrom, this._shotDir, 38);
          localEndY = 1.5 - desiredLen * 0.12;
        }
        posAttr.setXYZ(1, 0, localEndY, Math.max(0.8, desiredLen));
        posAttr.needsUpdate = true;
      }

      const nextAnim = !moved ? 'Idle' : 'Run';
      if (nextAnim !== a.currentAnim && a.rigged.actions[nextAnim]) {
        a.rigged.actions[a.currentAnim]?.fadeOut(0.18);
        a.rigged.actions[nextAnim].reset().fadeIn(0.18).play();
        a.currentAnim = nextAnim;
      }
      a.rigged.mixer.update(dt * (moved ? 0.92 : 1.0));
      // Procedural upper-body tactical shoulder-aim pose so soldiers aim rifles forward at targets!
      const aimPitch = target
        ? THREE.MathUtils.clamp((target.position.y - a.position.y) / Math.max(4, a.position.distanceTo(target.position)), -0.45, 0.45)
        : a.isPerchedSniper
        ? -0.22
        : 0;
      this.assets.applyTacticalAimPose(a.rigged, aimPitch, a.fireCooldown > 0.08 ? 0.06 : 0, false);
    }
  }

  private runPerception(
    a: HumanAgent,
    physics: PhysicsWorld,
    timeSec: number,
    playerSymbiosisRangeMult: number
  ): void {
    let bestTarget: CombatActor | null = null;
    let bestScore = -1;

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
      if (!physics.hasLineOfSight(this._eyeFrom, this._eyeTo)) continue;

      // Prioritize imminent charging infected or exposed targets cleanly!
      let priority = 100 - dist;
      if (cand.isBoss) priority += 26;
      if (cand.faction === 'INFECTED' && dist < 18) priority += 22;
      if (priority > bestScore) {
        bestScore = priority;
        bestTarget = cand;
      }
    }

    if (bestTarget) {
      a.targetActor = bestTarget;
      this.factions.reportPurgeAlert(
        bestTarget.position,
        bestTarget.faction,
        timeSec,
        bestTarget.faction === 'PLAYER_IMMUNE'
      );
      return;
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

    this._muzzle.set(
      a.position.x + a.forward.x * 0.65,
      a.position.y + 1.48,
      a.position.z + a.forward.z * 0.65
    );
    this._eyeTo.set(target.position.x, target.position.y + target.height * 0.62, target.position.z);
    this._shotDir.subVectors(this._eyeTo, this._muzzle);
    const dist = Math.max(0.2, this._shotDir.length());
    this._shotDir.divideScalar(dist);

    // Realistic slight NPC burst spread (tighter for Watchman sniper, wider for Warden LMG)
    const spread = a.spec.id === 'watchman' ? 0.018 : a.spec.id === 'breacher' ? 0.065 : 0.042;
    this._shotDir.x += (Math.random() - 0.5) * spread * 2;
    this._shotDir.y += (Math.random() - 0.5) * spread;
    this._shotDir.z += (Math.random() - 0.5) * spread * 2;
    this._shotDir.normalize();

    const wallDist = physics.raycastStatic(this._muzzle, this._shotDir, dist + 2.5, this._hitPt);
    const hitTarget = wallDist >= dist - 0.45 && Math.random() < (a.spec.id === 'watchman' ? 0.78 : 0.68);

    const endPt = hitTarget
      ? this._eyeTo.clone()
      : this._muzzle.clone().addScaledVector(this._shotDir, Math.min(wallDist, dist + 3));

    const tracerHex = a.spec.id === 'watchman' ? 0xff4444 : a.spec.isBoss ? 0xff7722 : 0xffcc55;
    this.vfx.spawnTracer(this._muzzle, endPt, tracerHex, true);
    this.audio.playWeaponFire(a.spec.id === 'breacher' ? 'benelli_m4' : 'm4a1', 0.45);

    // Purge Corps gunfire attracts nearby Infected swarms into crossfire!
    this.factions.emitSound(a.position, a.spec.noiseRadius, 0.85, 'PURGE_CORPS');

    if (hitTarget) {
      // Slightly scale NPC damage vs Infected so crossfires look dramatic and lethal!
      const dmg = target.faction === 'INFECTED' ? a.spec.damage * 1.45 : a.spec.damage;
      target.takeDamage(dmg, 'PURGE_CORPS', a.spec.name, endPt, false, 0.2);
    }

    if (a.mag <= 0) {
      a.reloadTimer = a.spec.reloadTime;
      a.fireCooldown = a.spec.reloadTime;
    } else if (a.burstRemaining <= 0) {
      a.burstRemaining = a.spec.burstCount;
      a.fireCooldown = a.spec.id === 'watchman' ? a.spec.fireRate : 0.72 + Math.random() * 0.4;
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
