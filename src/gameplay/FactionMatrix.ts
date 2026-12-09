import * as THREE from 'three';
import type { FactionId } from '../config/enemies';

export type Faction = FactionId;

export interface CombatActor {
  id: string;
  name: string;
  faction: FactionId;
  position: THREE.Vector3;
  forward: THREE.Vector3;
  hp: number;
  maxHp: number;
  alive: boolean;
  height: number;
  radius: number;
  hasFrontalShield?: boolean;
  isBoss?: boolean;
  /** Disorientation duration (s) from Talia's Bio-Chem shroud or smoke grenades */
  activeDisorientTimer?: number;
  /** Stun/stagger duration (s) from Elena's shock-wire trap or Shield Enforcer shin-stagger */
  stunTimer?: number;
  /** Active weakspot multiplier (e.g., 1.65 Brute back, 1.6 Specimen-0 P2 dorsal, 2.2 Vance overheated vents) */
  weakspotMultiplier?: number;
  /** Optional boss combat phase (1 or 2) for HUD boss health bars */
  bossPhase?: number;
  /** Optional boss status callout for HUD boss health bars */
  bossStatusLabel?: string;
  /** Optional hook to disorient this actor cleanly */
  applyDisorient?: (duration: number) => void;
  /** Optional hook to stun/stagger this actor cleanly */
  applyStun?: (duration: number) => void;
  takeDamage: (
    amount: number,
    attackerFaction: FactionId,
    attackerName: string,
    hitPos: THREE.Vector3,
    isHeadshot?: boolean,
    stagger?: number,
    attacker?: CombatActor
  ) => void;
}

export interface AcousticStimulus {
  origin: THREE.Vector3;
  radius: number;
  intensity: number;
  age: number;
  maxAge: number;
  sourceFaction: FactionId;
  isFlare: boolean;
  active: boolean;
}

export type SoundStimulus = AcousticStimulus;

export interface SmokeZone {
  origin: THREE.Vector3;
  radius: number;
  remaining: number;
  maxDuration: number;
  isChemShroud: boolean;
  sourceFaction: FactionId;
  active: boolean;
}

export interface SquadBlackboard {
  alertState: 'PATROL' | 'SWEEP_ALERT';
  lastKnownTargetPos: THREE.Vector3;
  lastKnownFaction: FactionId | null;
  lastUpdateSec: number;
  alertTriggeredAt: number;
}

export interface KillFeedEntry {
  text: string;
  killerFaction: FactionId;
  victimFaction: FactionId;
  time: number;
}

const SOUND_RING_CAPACITY = 32;
const SMOKE_POOL_CAPACITY = 12;

/**
 * Three-Way Mutual Hostility Matrix (PLAYER_IMMUNE vs INFECTED vs PURGE_CORPS),
 * Zero-Allocation Pooled Acoustic Sound-Origin Propagation (32-slot ring buffer),
 * Smoke / Bio-Chem Shroud LOS-Breaking Zones, and Purge Corps Irreversible Squad Blackboard.
 */
export class FactionMatrix {
  public actors: CombatActor[] = [];
  /** Active sound stimuli references (backed by zero-allocation 32-slot ring buffer) */
  public stimuli: AcousticStimulus[] = [];
  public killFeed: KillFeedEntry[] = [];
  /** Pre-allocated smoke & Bio-Chem shroud zones */
  public readonly smokeZones: SmokeZone[] = [];

  private readonly _stimulusRing: AcousticStimulus[] = [];
  private _ringCursor = 0;
  private _smokeCursor = 0;
  private readonly _activeBosses: CombatActor[] = [];

  public readonly purgeBlackboard: SquadBlackboard = {
    alertState: 'PATROL',
    lastKnownTargetPos: new THREE.Vector3(),
    lastKnownFaction: null,
    lastUpdateSec: 0,
    alertTriggeredAt: 0
  };

  public totalKills = 0;
  public playerKills = 0;
  public crossfireKills = 0; // Infected killed by Purge Corps OR Purge Corps killed by Infected!
  public onBioScannerTrigger: (() => void) | null = null;
  public onKillFeedUpdate: ((entry: KillFeedEntry) => void) | null = null;

  constructor() {
    for (let i = 0; i < SOUND_RING_CAPACITY; i++) {
      this._stimulusRing.push({
        origin: new THREE.Vector3(),
        radius: 0,
        intensity: 0,
        age: 0,
        maxAge: 1.4,
        sourceFaction: 'PLAYER_IMMUNE',
        isFlare: false,
        active: false
      });
    }
    for (let i = 0; i < SMOKE_POOL_CAPACITY; i++) {
      this.smokeZones.push({
        origin: new THREE.Vector3(),
        radius: 0,
        remaining: 0,
        maxDuration: 1,
        isChemShroud: false,
        sourceFaction: 'PLAYER_IMMUNE',
        active: false
      });
    }
  }

  public areHostile(a: FactionId, b: FactionId): boolean {
    // True Melee à Trois: every faction is mutually hostile to the other two
    return a !== b;
  }

  public registerActor(actor: CombatActor): void {
    if (!this.actors.includes(actor)) {
      this.actors.push(actor);
    }
  }

  public unregisterActor(actor: CombatActor): void {
    const idx = this.actors.indexOf(actor);
    if (idx >= 0) this.actors.splice(idx, 1);
  }

  /**
   * Returns all living boss CombatActors (Specimen-0, Commander Vance) using a zero-alloc buffer.
   */
  public getActiveBosses(): CombatActor[] {
    this._activeBosses.length = 0;
    for (let i = 0; i < this.actors.length; i++) {
      const a = this.actors[i];
      if (a.alive && a.isBoss) {
        this._activeBosses.push(a);
      }
    }
    return this._activeBosses;
  }

  /**
   * Finds the nearest living CombatActor of a given faction to a world position (fallback when attacker omitted).
   */
  public findNearestHostileOfFaction(pos: THREE.Vector3, faction: FactionId): CombatActor | null {
    let best: CombatActor | null = null;
    let bestDistSq = Infinity;
    for (let i = 0; i < this.actors.length; i++) {
      const a = this.actors[i];
      if (!a.alive || a.faction !== faction) continue;
      const dx = a.position.x - pos.x;
      const dz = a.position.z - pos.z;
      const dSq = dx * dx + dz * dz;
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        best = a;
      }
    }
    return best;
  }

  /**
   * Registers a smoke screen or Dr. Talia Bio-Chem shroud zone that breaks Purge Corps LOS
   * and disorients hostile enemies caught inside. Zero heap allocations.
   */
  public registerSmokeZone(
    pos: THREE.Vector3,
    radius: number,
    duration: number,
    isChemShroud = false,
    sourceFaction: FactionId = 'PLAYER_IMMUNE'
  ): void {
    let slot: SmokeZone | null = null;
    for (let i = 0; i < this.smokeZones.length; i++) {
      if (!this.smokeZones[i].active) {
        slot = this.smokeZones[i];
        break;
      }
    }
    if (!slot) {
      slot = this.smokeZones[this._smokeCursor];
      this._smokeCursor = (this._smokeCursor + 1) % this.smokeZones.length;
    }
    slot.origin.copy(pos);
    slot.radius = radius;
    slot.remaining = duration;
    slot.maxDuration = Math.max(0.1, duration);
    slot.isChemShroud = isChemShroud;
    slot.sourceFaction = sourceFaction;
    slot.active = true;
  }

  /**
   * Checks whether a world point sits inside any active smoke screen or Bio-Chem shroud.
   */
  public isPointInSmokeOrShroud(pos: THREE.Vector3): boolean {
    for (let i = 0; i < this.smokeZones.length; i++) {
      const z = this.smokeZones[i];
      if (!z.active) continue;
      if (Math.abs(pos.y - z.origin.y) > 4.5) continue;
      const dx = pos.x - z.origin.x;
      const dz = pos.z - z.origin.z;
      if (dx * dx + dz * dz <= z.radius * z.radius) {
        return true;
      }
    }
    return false;
  }

  /**
   * Checks whether a point is inside a disorienting Bio-Chem shroud hostile to `actorFaction`.
   */
  public isPointInHostileChemShroud(pos: THREE.Vector3, actorFaction: FactionId): boolean {
    for (let i = 0; i < this.smokeZones.length; i++) {
      const z = this.smokeZones[i];
      if (!z.active || !z.isChemShroud) continue;
      if (!this.areHostile(actorFaction, z.sourceFaction)) continue;
      if (Math.abs(pos.y - z.origin.y) > 4.5) continue;
      const dx = pos.x - z.origin.x;
      const dz = pos.z - z.origin.z;
      if (dx * dx + dz * dz <= z.radius * z.radius) {
        return true;
      }
    }
    return false;
  }

  /**
   * Tests whether a horizontal sightline segment crosses through an active smoke/shroud volume.
   * Zero allocations.
   */
  public segmentIntersectsSmokeOrShroud(from: THREE.Vector3, to: THREE.Vector3): boolean {
    const abx = to.x - from.x;
    const abz = to.z - from.z;
    const abLenSq = abx * abx + abz * abz;
    if (abLenSq < 0.0001) return this.isPointInSmokeOrShroud(from);

    for (let i = 0; i < this.smokeZones.length; i++) {
      const z = this.smokeZones[i];
      if (!z.active) continue;
      const apx = z.origin.x - from.x;
      const apz = z.origin.z - from.z;
      let t = (apx * abx + apz * abz) / abLenSq;
      if (t < 0) t = 0;
      else if (t > 1) t = 1;
      const cx = from.x + abx * t;
      const cz = from.z + abz * t;
      const dx = z.origin.x - cx;
      const dz = z.origin.z - cz;
      if (dx * dx + dz * dz <= z.radius * z.radius) {
        return true;
      }
    }
    return false;
  }

  public emitSound(
    origin: THREE.Vector3,
    radius: number,
    intensity: number,
    sourceFaction: FactionId,
    isFlare = false
  ): void {
    // Fixed 32-slot zero-allocation ring buffer (never calls origin.clone() or allocates objects!)
    let slot: AcousticStimulus | null = null;
    for (let i = 0; i < SOUND_RING_CAPACITY; i++) {
      const idx = (this._ringCursor + i) % SOUND_RING_CAPACITY;
      if (!this._stimulusRing[idx].active) {
        slot = this._stimulusRing[idx];
        this._ringCursor = (idx + 1) % SOUND_RING_CAPACITY;
        break;
      }
    }
    if (!slot) {
      slot = this._stimulusRing[this._ringCursor];
      this._ringCursor = (this._ringCursor + 1) % SOUND_RING_CAPACITY;
    }

    const wasActive = slot.active;
    slot.origin.copy(origin);
    slot.radius = radius;
    slot.intensity = intensity;
    slot.age = 0;
    slot.maxAge = isFlare ? 2.2 : 1.4;
    slot.sourceFaction = sourceFaction;
    slot.isFlare = isFlare;
    slot.active = true;

    if (!wasActive) {
      this.stimuli.push(slot);
    }
  }

  public reportPurgeAlert(
    targetPos: THREE.Vector3,
    targetFaction: FactionId,
    timeSec: number,
    triggerScanner = false
  ): void {
    const wasPatrol = this.purgeBlackboard.alertState === 'PATROL';
    // Blueprint invariant: Purge Corps shifts irreversibly from PATROL -> SWEEP_ALERT
    this.purgeBlackboard.alertState = 'SWEEP_ALERT';
    this.purgeBlackboard.lastKnownTargetPos.copy(targetPos);
    this.purgeBlackboard.lastKnownFaction = targetFaction;
    this.purgeBlackboard.lastUpdateSec = timeSec;
    if (wasPatrol) {
      this.purgeBlackboard.alertTriggeredAt = timeSec;
    }
    if ((wasPatrol || triggerScanner) && targetFaction === 'PLAYER_IMMUNE' && this.onBioScannerTrigger) {
      this.onBioScannerTrigger();
    }
  }

  public reportKill(
    killerName: string,
    killerFaction: FactionId,
    victimName: string,
    victimFaction: FactionId
  ): void {
    this.totalKills++;
    if (killerFaction === 'PLAYER_IMMUNE') {
      this.playerKills++;
    } else if (
      (killerFaction === 'INFECTED' && victimFaction === 'PURGE_CORPS') ||
      (killerFaction === 'PURGE_CORPS' && victimFaction === 'INFECTED')
    ) {
      this.crossfireKills++;
    }

    const entry: KillFeedEntry = {
      text: `${killerName} ✕ ${victimName}`,
      killerFaction,
      victimFaction,
      time: performance.now()
    };
    this.killFeed.unshift(entry);
    if (this.killFeed.length > 6) this.killFeed.pop();
    if (this.onKillFeedUpdate) this.onKillFeedUpdate(entry);
  }

  public findLoudestStimulus(
    listenerPos: THREE.Vector3,
    hearingMult: number,
    preferFlares = true
  ): AcousticStimulus | null {
    let best: AcousticStimulus | null = null;
    let bestScore = 0;

    for (let i = 0; i < this.stimuli.length; i++) {
      const s = this.stimuli[i];
      if (!s.active) continue;
      const maxR = s.radius * hearingMult;
      const dx = s.origin.x - listenerPos.x;
      const dz = s.origin.z - listenerPos.z;
      const distSq = dx * dx + dz * dz;
      if (distSq > maxR * maxR) continue;
      const dist = Math.sqrt(distSq);
      const decay = 1.0 - s.age / s.maxAge;
      let score = s.intensity * decay * (1.0 - dist / (maxR + 1));
      if (preferFlares && s.isFlare) score *= 2.4;
      if (score > bestScore) {
        bestScore = score;
        best = s;
      }
    }
    return best;
  }

  public update(dt: number): void {
    // Update active sound stimuli with O(1) swap-remove (zero allocations)
    for (let i = this.stimuli.length - 1; i >= 0; i--) {
      const s = this.stimuli[i];
      s.age += dt;
      if (s.age >= s.maxAge) {
        s.active = false;
        const last = this.stimuli.length - 1;
        if (i !== last) {
          this.stimuli[i] = this.stimuli[last];
        }
        this.stimuli.pop();
      }
    }

    // Update active smoke & Bio-Chem shroud zones
    for (let i = 0; i < this.smokeZones.length; i++) {
      const z = this.smokeZones[i];
      if (!z.active) continue;
      z.remaining -= dt;
      if (z.remaining <= 0) {
        z.active = false;
        z.remaining = 0;
      }
    }
  }

  public reset(): void {
    for (let i = 0; i < this._stimulusRing.length; i++) {
      this._stimulusRing[i].active = false;
    }
    this.stimuli.length = 0;
    this._ringCursor = 0;
    for (let i = 0; i < this.smokeZones.length; i++) {
      this.smokeZones[i].active = false;
      this.smokeZones[i].remaining = 0;
    }
    this._smokeCursor = 0;
    this.killFeed.length = 0;
    this.totalKills = 0;
    this.playerKills = 0;
    this.crossfireKills = 0;
    this.purgeBlackboard.alertState = 'PATROL';
    this.purgeBlackboard.lastKnownFaction = null;
  }
}
