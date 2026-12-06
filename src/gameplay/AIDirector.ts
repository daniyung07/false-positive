import * as THREE from 'three';
import storyData from '../data/storyModules.json';
import type { HumanClassId, ZombieCategoryId } from '../config/enemies';
import type { AudioManager } from '../engine/AudioManager';
import type { VFXPool } from '../engine/ObjectPool';
import type { Sector7Data } from '../world/Sector7Builder';
import type { FactionMatrix } from './FactionMatrix';
import type { HumanSquadManager } from './HumanSquadAI';
import type { PlayerController } from './PlayerController';
import type { ZombieManager } from './ZombieAI';

export type GameModeId =
  | 'endless_siege'
  | 'crossfire_sandbox'
  | 'scavenge_extraction'
  | 'story_escape';

export type StoryModuleKey = keyof typeof storyData.modules;

export interface StoryModuleToggles {
  mod_ghost_broadcast: boolean;
  mod_survivor_stakes: boolean;
  mod_scavenger_truce: boolean;
  mod_symbiosis_surge: boolean;
  mod_branching_endings: boolean;
}

export interface PickupEntity {
  id: string;
  kind: 'supply' | 'biodrive' | 'radiolog';
  pos: THREE.Vector3;
  mesh: THREE.Group;
  collected: boolean;
  logIndex?: number;
}

export interface DirectorStateView {
  mode: GameModeId;
  phase: 'BUILD_UP' | 'PEAK_CROSSFIRE' | 'SCAVENGE_BREATHER';
  stress: number;
  wave: number;
  score: number;
  objectiveTitle: string;
  objectiveDetail: string;
  bioDrivesCollected: number;
  bioDrivesTotal: number;
  radioLogsCollected: number;
  extractionActive: boolean;
  extractionTimer: number;
  chopperAltitude: number;
  victory: boolean;
  victoryTitle: string;
  victorySummary: string;
  endingChoicesAvailable: boolean;
}

/**
 * Adaptive Left-4-Dead-style AI Director orchestrating:
 * - Rolling Stress pacing (Build-Up -> Peak Crossfire -> Scavenge Breather)
 * - All 4 Replayable Game Modes (Endless Siege, Crossfire Sandbox, Scavenge & Extraction, Story Escape)
 * - Toggleable Story Modules from storyModules.json
 * - Randomized Supply Caches, Bio-Drives, Dr. Voss Radio Logs, and UH-60 Extraction Climax.
 */
export class AIDirector {
  public mode: GameModeId = 'crossfire_sandbox';
  public modules: StoryModuleToggles = {
    mod_ghost_broadcast: storyData.modules.mod_ghost_broadcast.enabled,
    mod_survivor_stakes: storyData.modules.mod_survivor_stakes.enabled,
    mod_scavenger_truce: storyData.modules.mod_scavenger_truce.enabled,
    mod_symbiosis_surge: storyData.modules.mod_symbiosis_surge.enabled,
    mod_branching_endings: storyData.modules.mod_branching_endings.enabled
  };

  // Crossfire Sandbox live sliders (exposed in HUD/Menu!)
  public sandboxTargetZombies = 12;
  public sandboxTargetHumans = 6;

  public pickups: PickupEntity[] = [];
  public view: DirectorStateView = {
    mode: 'crossfire_sandbox',
    phase: 'BUILD_UP',
    stress: 0,
    wave: 1,
    score: 0,
    objectiveTitle: 'SECTOR 7 CROSSFIRE',
    objectiveDetail: 'Lure Red Zone swarms into Yellow Zone Purge Corps barricades.',
    bioDrivesCollected: 0,
    bioDrivesTotal: 3,
    radioLogsCollected: 0,
    extractionActive: false,
    extractionTimer: 90,
    chopperAltitude: 42,
    victory: false,
    victoryTitle: '',
    victorySummary: '',
    endingChoicesAvailable: false
  };

  private scene: THREE.Scene;
  private sector: Sector7Data;
  private zombies: ZombieManager;
  private humans: HumanSquadManager;
  private factions: FactionMatrix;
  private audio: AudioManager;
  private vfx: VFXPool;

  private spawnTimer = 0;
  private phaseTimer = 0;
  private waveBudget = 0;
  private bossSpawned = false;
  private wardenSpawned = false;
  private convoyEventTriggered = false;
  private chopperAudioTimer = 0;
  private elapsedSec = 0;

  public onRadioMessage: ((msg: string) => void) | null = null;

  constructor(
    scene: THREE.Scene,
    sector: Sector7Data,
    zombies: ZombieManager,
    humans: HumanSquadManager,
    factions: FactionMatrix,
    audio: AudioManager,
    vfx: VFXPool
  ) {
    this.scene = scene;
    this.sector = sector;
    this.zombies = zombies;
    this.humans = humans;
    this.factions = factions;
    this.audio = audio;
    this.vfx = vfx;

    this.zombies.onZombieKilled = (spec, killerFaction) => {
      if (killerFaction === 'PLAYER_IMMUNE') {
        this.view.score += spec.scoreValue;
      } else {
        this.view.score += Math.round(spec.scoreValue * 0.35); // Crossfire tactical assist bonus!
      }
    };
    this.humans.onHumanKilled = (spec, killerFaction) => {
      if (killerFaction === 'PLAYER_IMMUNE') {
        this.view.score += spec.scoreValue;
      } else {
        this.view.score += Math.round(spec.scoreValue * 0.35);
      }
    };
    this.zombies.onBossPhase2 = (bossPos) => {
      this.onRadioMessage?.('[ALERT] SPECIMEN-0 PHASE 2 — DORSAL WEAK POINTS EXPOSED! 4 RABID SPRINTERS INBOUND!');
      for (let i = 0; i < 4; i++) {
        const ang = (i / 4) * Math.PI * 2;
        void this.zombies.spawn(
          'sprinter',
          new THREE.Vector3(bossPos.x + Math.cos(ang) * 4.5, 0, bossPos.z + Math.sin(ang) * 4.5)
        );
      }
    };
  }

  public async startMode(mode: GameModeId, player: PlayerController): Promise<void> {
    this.mode = mode;
    this.zombies.clearAll();
    this.humans.clearAll();
    this.factions.reset();
    this.vfx.clearAll();
    this.clearPickups();

    this.spawnTimer = 0.8;
    this.phaseTimer = 0;
    this.elapsedSec = 0;
    this.waveBudget = 10;
    this.bossSpawned = false;
    this.wardenSpawned = false;
    this.convoyEventTriggered = false;

    this.view = {
      mode,
      phase: 'BUILD_UP',
      stress: 15,
      wave: 1,
      score: 0,
      objectiveTitle: '',
      objectiveDetail: '',
      bioDrivesCollected: 0,
      bioDrivesTotal: 3,
      radioLogsCollected: 0,
      extractionActive: false,
      extractionTimer: 90,
      chopperAltitude: 42,
      victory: false,
      victoryTitle: '',
      victorySummary: '',
      endingChoicesAvailable: false
    };

    // Spawn supply caches across Sector 7
    for (let i = 0; i < this.sector.supplyPoints.length; i++) {
      this.createPickup('supply', this.sector.supplyPoints[i], `supply_${i}`);
    }

    // Spawn collectible Ghost Broadcast Radio Logs if module enabled
    if (this.modules.mod_ghost_broadcast && (mode === 'story_escape' || mode === 'scavenge_extraction')) {
      for (let i = 0; i < this.sector.radioLogPoints.length; i++) {
        this.createPickup('radiolog', this.sector.radioLogPoints[i], `log_${i}`, i);
      }
    }

    // Always place Perimeter Watchman snipers on the two 6.5m Zone C Watchtowers
    await this.humans.spawn('watchman', this.sector.watchtowerPerches[0], true);
    if (mode !== 'endless_siege') {
      await this.humans.spawn('watchman', this.sector.watchtowerPerches[1], true);
    }

    if (mode === 'endless_siege') {
      this.view.objectiveTitle = 'ENDLESS SIEGE — WAVE 1';
      this.view.objectiveDetail = 'Hold Sector 7 against escalating Infected waves & Purge Corps Cleanse Teams (every 3rd wave).';
      await this.spawnWaveActors(1);
    } else if (mode === 'crossfire_sandbox') {
      this.view.objectiveTitle = 'CROSSFIRE SANDBOX — FACTION CLASH';
      this.view.objectiveDetail = 'Infected vs. Purge Corps live war! Throw Flares (G / LB) to collide squads, tune live sliders in Pause.';
      await this.populateCrossfireBattle();
    } else if (mode === 'scavenge_extraction') {
      this.view.objectiveTitle = 'SCAVENGE & EXTRACTION — 0/3 BIO-DRIVES';
      this.view.objectiveDetail = 'Recover 3 Encrypted Bio-Drives (Cyan Beacons), then pop the Extraction Flare on the East Helipad.';
      for (let i = 0; i < this.sector.bioDrivePoints.length; i++) {
        this.createPickup('biodrive', this.sector.bioDrivePoints[i], `drive_${i}`);
      }
      await this.populateCrossfireBattle(8, 5);
    } else {
      // Story Escape (3-Act Core Spine + Story Modules)
      const act1 = storyData.coreSpine[0];
      this.view.objectiveTitle = act1.title.toUpperCase();
      this.view.objectiveDetail = act1.objective;
      for (let i = 0; i < this.sector.bioDrivePoints.length; i++) {
        this.createPickup('biodrive', this.sector.bioDrivePoints[i], `drive_${i}`);
      }
      await this.populateCrossfireBattle(9, 5);
      this.onRadioMessage?.(act1.radioCue);
    }

    // Survivor Personal Stakes radio briefing (mod_survivor_stakes)
    if (this.modules.mod_survivor_stakes) {
      const briefs = storyData.modules.mod_survivor_stakes.briefings as Record<string, string>;
      const line = briefs[player.profile.id];
      if (line) {
        setTimeout(() => this.onRadioMessage?.(line), 2400);
      }
    }
  }

  private async populateCrossfireBattle(zCount = this.sandboxTargetZombies, hCount = this.sandboxTargetHumans): Promise<void> {
    const zTypes: ZombieCategoryId[] = ['shambler', 'sprinter', 'shambler', 'spitter', 'stalker', 'brute', 'sprinter', 'shambler'];
    for (let i = 0; i < Math.min(zCount, 14); i++) {
      const sp = this.sector.zombieSpawns[i % this.sector.zombieSpawns.length].clone();
      sp.x += (Math.random() - 0.5) * 14;
      sp.z += (Math.random() - 0.5) * 10 + 12; // Push closer to Switchyard for instant three-way action!
      await this.zombies.spawn(zTypes[i % zTypes.length], sp);
    }

    const hTypes: HumanClassId[] = ['trooper', 'breacher', 'shield', 'trooper', 'trooper'];
    for (let i = 0; i < Math.min(hCount, 6); i++) {
      const sp = this.sector.humanSpawns[i % this.sector.humanSpawns.length].clone();
      sp.x += (Math.random() - 0.5) * 8;
      sp.z -= 6;
      await this.humans.spawn(hTypes[i % hTypes.length], sp, false);
    }
  }

  private async spawnWaveActors(wave: number): Promise<void> {
    const zCount = Math.min(14, 5 + wave * 2);
    const pool: ZombieCategoryId[] =
      wave === 1
        ? ['shambler', 'shambler', 'sprinter']
        : wave === 2
        ? ['shambler', 'sprinter', 'spitter', 'stalker']
        : ['shambler', 'sprinter', 'spitter', 'stalker', 'brute'];

    for (let i = 0; i < zCount; i++) {
      const sp = this.sector.zombieSpawns[i % this.sector.zombieSpawns.length].clone();
      sp.x += (Math.random() - 0.5) * 10;
      await this.zombies.spawn(pool[i % pool.length], sp);
    }

    // Blueprint twist: Every 3rd wave deploys a Purge Corps Cleanse Team simultaneously with Special Infected!
    if (wave % 3 === 0 || wave === 1) {
      const hClasses: HumanClassId[] = wave >= 3 ? ['trooper', 'breacher', 'shield', 'trooper'] : ['trooper', 'breacher'];
      for (let i = 0; i < hClasses.length; i++) {
        const sp = this.sector.humanSpawns[i % this.sector.humanSpawns.length].clone();
        await this.humans.spawn(hClasses[i], sp, false);
      }
      if (wave % 3 === 0) {
        this.onRadioMessage?.(`[WAVE ${wave}] PURGE CORPS CLEANSE TEAM BREACHING FROM SOUTH-EAST OUTPOST!`);
      }
    }
    if (wave >= 4 && !this.bossSpawned) {
      this.bossSpawned = true;
      await this.zombies.spawn('specimen0', new THREE.Vector3(-8, 0, -34));
      this.onRadioMessage?.('[BIO-HAZARD] SPECIMEN-0 APEX TYRANT ENTERED SECTOR 7!');
    }
  }

  public triggerExtractionClimax(player: PlayerController): void {
    if (this.view.extractionActive) return;
    this.view.extractionActive = true;
    this.view.extractionTimer = 45; // Snappy tense extraction hold!
    this.view.chopperAltitude = 36;
    this.audio.playFlareToss();

    // 80m acoustic beacon draws BOTH Specimen-0 AND Commander Vance's Purge Corps intercept squad!
    this.factions.emitSound(this.sector.helipadCenter, 85, 2.2, 'PLAYER_IMMUNE', true);
    this.vfx.spawnFlare(
      new THREE.Vector3(this.sector.helipadCenter.x, 0.4, this.sector.helipadCenter.z),
      new THREE.Vector3(0, 4.5, 0),
      false,
      true
    );

    const act3 = storyData.coreSpine[2];
    this.view.objectiveTitle = 'HOLD EAST HELIPAD — EVAC-04 INBOUND';
    this.view.objectiveDetail = 'Extraction flare ignited (80m beacon)! Survive Specimen-0 & Commander Vance until UH-60 touchdown.';
    this.onRadioMessage?.(act3.radioCue);

    if (!this.bossSpawned) {
      this.bossSpawned = true;
      void this.zombies.spawn('specimen0', new THREE.Vector3(24, 0, -24));
    }
    if (!this.wardenSpawned) {
      this.wardenSpawned = true;
      void this.humans.spawn('warden', new THREE.Vector3(34, 0, 22), false);
    }
    // Keep player stocked for the climax
    player.flares = Math.max(player.flares, 2);
  }

  public selectBranchingEnding(endingId: 'cold_escape' | 'broadcast_truth' | 'scorched_earth'): void {
    const found = storyData.modules.mod_branching_endings.endings.find((e) => e.id === endingId);
    this.view.victory = true;
    this.view.endingChoicesAvailable = false;
    this.view.victoryTitle = found ? `ENDING: ${found.title.toUpperCase()}` : 'EXTRACTION COMPLETE';
    this.view.victorySummary = found?.summary ?? 'You escaped Sector 7 before dawn sterilization.';
  }

  public update(dt: number, player: PlayerController, timeSec: number): void {
    if (this.view.victory || !player.alive) return;
    this.elapsedSec += dt;

    // 1. Update Adaptive AI Director rolling stress metric
    let nearbyThreats = 0;
    for (let i = 0; i < this.factions.actors.length; i++) {
      const a = this.factions.actors[i];
      if (!a.alive || a.faction === 'PLAYER_IMMUNE') continue;
      if (a.position.distanceToSquared(player.position) < 22 * 22) nearbyThreats++;
    }
    const lowHpStress = (1 - player.hp / player.maxHp) * 55;
    const targetStress = Math.min(100, nearbyThreats * 12 + lowHpStress);
    this.view.stress = THREE.MathUtils.lerp(this.view.stress, targetStress, Math.min(1, dt * 1.5));

    this.phaseTimer += dt;
    if (this.view.phase === 'BUILD_UP' && (this.view.stress > 55 || this.phaseTimer > 22)) {
      this.view.phase = 'PEAK_CROSSFIRE';
      this.phaseTimer = 0;
    } else if (this.view.phase === 'PEAK_CROSSFIRE' && this.phaseTimer > 26) {
      this.view.phase = 'SCAVENGE_BREATHER';
      this.phaseTimer = 0;
    } else if (this.view.phase === 'SCAVENGE_BREATHER' && this.phaseTimer > 12) {
      this.view.phase = 'BUILD_UP';
      this.phaseTimer = 0;
    }

    // 2. Animate & collect Pickups (Supply Caches, Bio-Drives, Dr. Voss Radio Logs)
    for (let i = 0; i < this.pickups.length; i++) {
      const p = this.pickups[i];
      if (p.collected) continue;
      p.mesh.rotation.y = timeSec * 1.8;
      p.mesh.position.y = 0.55 + Math.sin(timeSec * 3.0 + i) * 0.14;

      if (p.pos.distanceToSquared(player.position) < 2.6 * 2.6) {
        p.collected = true;
        p.mesh.visible = false;
        if (p.kind === 'supply') {
          player.grantSupplyPack();
          this.view.score += 100;
        } else if (p.kind === 'biodrive') {
          this.view.bioDrivesCollected++;
          this.view.score += 450;
          this.audio.playPickup();
          this.onRadioMessage?.(
            `[BIO-DRIVE ${this.view.bioDrivesCollected}/${this.view.bioDrivesTotal}] Encrypted immunity dataset secured!`
          );
          if (this.view.bioDrivesCollected >= this.view.bioDrivesTotal) {
            this.view.objectiveTitle = 'REACH EAST HELIPAD TO IGNITE FLARE';
            this.view.objectiveDetail = 'All 3 Bio-Drives recovered! Sprint to East Extraction Pad (Green Beacons).';
          } else {
            this.view.objectiveTitle = `RECOVER BIO-DRIVES — ${this.view.bioDrivesCollected}/${this.view.bioDrivesTotal}`;
          }
        } else if (p.kind === 'radiolog') {
          this.view.radioLogsCollected++;
          this.view.score += 250;
          this.audio.playPickup();
          const logText = storyData.modules.mod_ghost_broadcast.logs[p.logIndex ?? 0];
          if (logText) this.onRadioMessage?.(logText);
        }
      }
    }

    // 3. Optional Story Module: Civilian Convoy Dilemma (mod_scavenger_truce)
    if (
      this.modules.mod_scavenger_truce &&
      !this.convoyEventTriggered &&
      this.elapsedSec > 28 &&
      (this.mode === 'story_escape' || this.mode === 'scavenge_extraction')
    ) {
      this.convoyEventTriggered = true;
      this.onRadioMessage?.(storyData.modules.mod_scavenger_truce.distressCall);
      this.createPickup('supply', new THREE.Vector3(-4, 0, -19), 'convoy_drop');
      this.factions.emitSound(new THREE.Vector3(-4, 0, -19), 32, 1.0, 'PLAYER_IMMUNE', false);
    }

    // 4. Mode-specific spawn & objective progression
    this.spawnTimer -= dt;
    if (this.mode === 'crossfire_sandbox') {
      if (this.spawnTimer <= 0) {
        this.spawnTimer = 2.4;
        if (this.zombies.activeCount < this.sandboxTargetZombies) {
          const zTypes: ZombieCategoryId[] = ['shambler', 'sprinter', 'spitter', 'stalker', 'brute'];
          const zPick = zTypes[Math.floor(Math.random() * zTypes.length)];
          const sp = this.sector.zombieSpawns[Math.floor(Math.random() * this.sector.zombieSpawns.length)].clone();
          sp.z += 10;
          void this.zombies.spawn(zPick, sp);
        }
        if (this.humans.activeCount < this.sandboxTargetHumans) {
          const hTypes: HumanClassId[] = ['trooper', 'breacher', 'shield'];
          const hPick = hTypes[Math.floor(Math.random() * hTypes.length)];
          const sp = this.sector.humanSpawns[Math.floor(Math.random() * this.sector.humanSpawns.length)].clone();
          void this.humans.spawn(hPick, sp, false);
        }
      }
    } else if (this.mode === 'endless_siege') {
      if (this.zombies.activeCount === 0 && this.humans.activeCount <= 1 && this.spawnTimer <= 0) {
        this.view.wave++;
        this.spawnTimer = 3.5;
        this.view.objectiveTitle = `ENDLESS SIEGE — WAVE ${this.view.wave}`;
        this.onRadioMessage?.(`[DIRECTOR] WAVE ${this.view.wave} INBOUND — SUPPLY CACHE REPLENISHED!`);
        player.grantSupplyPack();
        void this.spawnWaveActors(this.view.wave);
      }
    } else {
      // Scavenge & Extraction / Story Escape
      // Check if player reached East Helipad after gathering drives (or immediately if pressing E near pad)
      const distToPad = player.position.distanceTo(this.sector.helipadCenter);
      if (!this.view.extractionActive && this.view.bioDrivesCollected >= this.view.bioDrivesTotal && distToPad < 11.5) {
        this.triggerExtractionClimax(player);
      }

      // Maintain dynamic pressure during extraction or exploration
      if (this.spawnTimer <= 0 && this.view.phase !== 'SCAVENGE_BREATHER') {
        this.spawnTimer = this.view.extractionActive ? 4.2 : 6.8;
        if (this.zombies.activeCount < (this.view.extractionActive ? 13 : 9)) {
          const zTypes: ZombieCategoryId[] = ['shambler', 'sprinter', 'spitter', 'stalker', 'brute'];
          const sp = this.sector.zombieSpawns[Math.floor(Math.random() * this.sector.zombieSpawns.length)];
          void this.zombies.spawn(zTypes[Math.floor(Math.random() * zTypes.length)], sp);
        }
        if (this.humans.activeCount < (this.view.extractionActive ? 6 : 4)) {
          const hTypes: HumanClassId[] = ['trooper', 'breacher', 'shield'];
          const sp = this.sector.humanSpawns[Math.floor(Math.random() * this.sector.humanSpawns.length)];
          void this.humans.spawn(hTypes[Math.floor(Math.random() * hTypes.length)], sp, false);
        }
      }
    }

    // 5. Extraction Countdown & Animated UH-60 Descent
    if (this.view.extractionActive) {
      this.view.extractionTimer = Math.max(0, this.view.extractionTimer - dt);
      const prog = 1 - this.view.extractionTimer / 45;
      this.view.chopperAltitude = THREE.MathUtils.lerp(36, 1.9, Math.min(1, prog * 1.05));
      this.chopperAudioTimer -= dt;
      if (this.chopperAudioTimer <= 0) {
        this.chopperAudioTimer = 0.14;
        this.audio.playChopperPulse();
      }
      if (this.view.extractionTimer <= 0 && player.position.distanceTo(this.sector.helipadCenter) < 12) {
        if (this.modules.mod_branching_endings && this.mode === 'story_escape') {
          this.view.endingChoicesAvailable = true;
        } else {
          this.view.victory = true;
          this.view.victoryTitle = 'EXTRACTION SUCCESSFUL';
          this.view.victorySummary = 'EVAC-04 cleared Sector 7 with all 3 encrypted immunity Bio-Drives intact.';
        }
      }
    }

    this.sector.updateVisuals(timeSec, this.view.chopperAltitude, this.view.extractionActive);
  }

  private createPickup(kind: PickupEntity['kind'], pos: THREE.Vector3, id: string, logIndex?: number): void {
    const g = new THREE.Group();
    const accentColor = kind === 'biodrive' ? 0x26e8ff : kind === 'radiolog' ? 0xffb833 : 0x52e078;

    if (kind === 'supply') {
      // Grounded military olive hardcase ammo/med crate with brushed metallic latches & subtle stencil cross
      const caseMat = new THREE.MeshStandardMaterial({ color: 0x354231, roughness: 0.72, metalness: 0.25 });
      const metalMat = new THREE.MeshStandardMaterial({ color: 0x1e2328, roughness: 0.42, metalness: 0.8 });
      const crossMat = new THREE.MeshStandardMaterial({ color: 0xd9382c, emissive: 0x55120d, emissiveIntensity: 0.4, roughness: 0.5 });

      const body = new THREE.Mesh(new THREE.BoxGeometry(0.76, 0.36, 0.48), caseMat);
      body.position.y = 0.2;
      const lid = new THREE.Mesh(new THREE.BoxGeometry(0.8, 0.08, 0.52), metalMat);
      lid.position.y = 0.4;
      const crossA = new THREE.Mesh(new THREE.BoxGeometry(0.2, 0.02, 0.06), crossMat);
      crossA.position.y = 0.45;
      const crossB = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.02, 0.2), crossMat);
      crossB.position.y = 0.45;
      g.add(body, lid, crossA, crossB);
    } else if (kind === 'biodrive') {
      // Armored titanium cryo Bio-Drive canister with glowing cyan sample core
      const frameMat = new THREE.MeshStandardMaterial({ color: 0x28323c, roughness: 0.35, metalness: 0.85 });
      const coreMat = new THREE.MeshStandardMaterial({
        color: 0x26e8ff,
        emissive: 0x16c8ee,
        emissiveIntensity: 1.8,
        roughness: 0.15
      });
      const base = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.25, 0.14, 10), frameMat);
      base.position.y = 0.14;
      const top = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.22, 0.12, 10), frameMat);
      top.position.y = 0.62;
      const core = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.14, 0.38, 10), coreMat);
      core.position.y = 0.38;
      g.add(base, top, core);
    } else {
      // Rugged military field radio transceiver with whip antenna & amber LED
      const radioMat = new THREE.MeshStandardMaterial({ color: 0x2a2f34, roughness: 0.68, metalness: 0.45 });
      const ledMat = new THREE.MeshStandardMaterial({ color: 0xffb833, emissive: 0xff9811, emissiveIntensity: 1.8 });
      const body = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.44, 0.18), radioMat);
      body.position.y = 0.24;
      const ant = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.016, 0.58, 6), radioMat);
      ant.position.set(0.1, 0.68, 0);
      const led = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.04, 0.04), ledMat);
      led.position.set(0, 0.38, 0.09);
      g.add(body, ant, led);
    }

    // Subtle thin holographic ground locator ring (readable without looking like a glowing Minecraft cube!)
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.48, 0.56, 20),
      new THREE.MeshBasicMaterial({
        color: accentColor,
        transparent: true,
        opacity: 0.45,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
        depthWrite: false
      })
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.04;
    g.add(ring);

    g.position.set(pos.x, 0.02, pos.z);
    this.scene.add(g);

    this.pickups.push({
      id,
      kind,
      pos: pos.clone(),
      mesh: g,
      collected: false,
      logIndex
    });
  }

  private clearPickups(): void {
    for (const p of this.pickups) {
      this.scene.remove(p.mesh);
    }
    this.pickups.length = 0;
  }
}
