import * as THREE from 'three';
import type { FactionId } from '../config/enemies';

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
  takeDamage: (amount: number, attackerFaction: FactionId, attackerName: string, hitPos: THREE.Vector3, isHeadshot?: boolean, stagger?: number) => void;
}

export interface AcousticStimulus {
  origin: THREE.Vector3;
  radius: number;
  intensity: number;
  age: number;
  maxAge: number;
  sourceFaction: FactionId;
  isFlare: boolean;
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

/**
 * Three-Way Mutual Hostility Matrix (PLAYER_IMMUNE vs INFECTED vs PURGE_CORPS),
 * Acoustic Sound-Origin Propagation, and Purge Corps Irreversible Squad Blackboard.
 */
export class FactionMatrix {
  public actors: CombatActor[] = [];
  public stimuli: AcousticStimulus[] = [];
  public killFeed: KillFeedEntry[] = [];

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

  public emitSound(
    origin: THREE.Vector3,
    radius: number,
    intensity: number,
    sourceFaction: FactionId,
    isFlare = false
  ): void {
    // Pool/reuse capped at 24 active acoustic rings
    if (this.stimuli.length >= 24) {
      this.stimuli.shift();
    }
    this.stimuli.push({
      origin: origin.clone(),
      radius,
      intensity,
      age: 0,
      maxAge: isFlare ? 2.2 : 1.4,
      sourceFaction,
      isFlare
    });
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
    for (let i = this.stimuli.length - 1; i >= 0; i--) {
      const s = this.stimuli[i];
      s.age += dt;
      if (s.age >= s.maxAge) {
        this.stimuli.splice(i, 1);
      }
    }
  }

  public reset(): void {
    this.stimuli.length = 0;
    this.killFeed.length = 0;
    this.totalKills = 0;
    this.playerKills = 0;
    this.crossfireKills = 0;
    this.purgeBlackboard.alertState = 'PATROL';
    this.purgeBlackboard.lastKnownFaction = null;
  }
}
