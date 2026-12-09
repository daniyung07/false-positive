import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import storyData from '../data/storyModules.json';
import type { HumanClassId, ZombieCategoryId } from '../config/enemies';
import type { AudioManager } from '../engine/AudioManager';
import type { VFXPool } from '../engine/ObjectPool';
import type { ArenaData, ArenaId } from '../world/ArenaTypes';
import type { FactionMatrix } from './FactionMatrix';
import type { HumanSquadManager } from './HumanSquadAI';
import type { PlayerController } from './PlayerController';
import type { ZombieAgent, ZombieManager } from './ZombieAI';

export type GameModeId =
  | 'endless_siege'
  | 'crossfire_sandbox'
  | 'scavenge_extraction'
  | 'story_escape';

export type StoryModuleKey = keyof typeof storyData.modules;

export type BranchingEndingId = 'cold_escape' | 'broadcast_truth' | 'scorched_earth';

export type PickupKind = 'supply' | 'biodrive' | 'radiolog' | 'ammo' | 'medkit';

const PICKUP_KINDS: readonly PickupKind[] = ['supply', 'biodrive', 'radiolog', 'ammo', 'medkit'];
const MAX_PICKUP_INSTANCES_PER_KIND = 32;

const _pxMat = new THREE.Matrix4();
const _pxPos = new THREE.Vector3();
const _pxEuler = new THREE.Euler();
const _pxQuat = new THREE.Quaternion();
const _pxScale = new THREE.Vector3(1, 1, 1);
const _pxColor = new THREE.Color();

function xformPickupGeom(
  geom: THREE.BufferGeometry,
  px = 0,
  py = 0,
  pz = 0,
  rx = 0,
  ry = 0,
  rz = 0,
  colorHex = 0xffffff
): THREE.BufferGeometry {
  const g = geom.index ? geom.toNonIndexed() : geom;
  if (g !== geom) geom.dispose();

  _pxPos.set(px, py, pz);
  _pxEuler.set(rx, ry, rz);
  _pxQuat.setFromEuler(_pxEuler);
  _pxMat.compose(_pxPos, _pxQuat, _pxScale);
  g.applyMatrix4(_pxMat);

  if (!g.getAttribute('normal')) {
    g.computeVertexNormals();
  }

  const count = g.getAttribute('position').count;
  const colors = new Float32Array(count * 3);
  _pxColor.setHex(colorHex);
  for (let i = 0; i < count; i++) {
    const o = i * 3;
    colors[o] = _pxColor.r;
    colors[o + 1] = _pxColor.g;
    colors[o + 2] = _pxColor.b;
  }
  g.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  return g;
}

function mergePickupParts(parts: THREE.BufferGeometry[]): THREE.BufferGeometry {
  const merged = mergeGeometries(parts, false);
  for (let i = 0; i < parts.length; i++) {
    parts[i].dispose();
  }
  if (!merged) {
    throw new Error('AIDirector: mergeGeometries returned null for pickup archetype.');
  }
  return merged;
}

export interface StoryModuleToggles {
  mod_ghost_broadcast: boolean;
  mod_survivor_stakes: boolean;
  mod_scavenger_truce: boolean;
  mod_symbiosis_surge: boolean;
  mod_branching_endings: boolean;
}

export interface RadioArchiveEntry {
  sender: string;
  text: string;
  time: number;
}

export interface PickupEntity {
  id: string;
  kind: PickupKind;
  pos: THREE.Vector3;
  baseY: number;
  collected: boolean;
  logIndex?: number;
  phase: number;
}

export interface DirectorStateView {
  mode: GameModeId;
  phase: 'BUILD_UP' | 'PEAK_CROSSFIRE' | 'SCAVENGE_BREATHER';
  stress: number;
  wave: number;
  waveNumber: number;
  score: number;
  objectiveTitle: string;
  objectiveDetail: string;
  objectiveText: string;
  objectiveProgress: number;
  bioDrivesCollected: number;
  bioDrivesTotal: number;
  radioLogsCollected: number;
  extractionActive: boolean;
  extractionTimer: number;
  extractionTotal: number;
  uplinkActive: boolean;
  uplinkTimer: number;
  uplinkTotal: number;
  uplinkProgress: number;
  activeEndingMode: 'none' | BranchingEndingId;
  activeRadioMessage: RadioArchiveEntry | null;
  radioArchive: RadioArchiveEntry[];
  storyAct: 1 | 2 | 3;
  convoyEventActive: boolean;
  convoyPos: THREE.Vector3;
  helipadPos: THREE.Vector3;
  arenaId: ArenaId;
  arenaName: string;
  chopperAltitude: number;
  victory: boolean;
  victoryTitle: string;
  victorySummary: string;
  endingChoicesAvailable: boolean;
}

interface SharedPickupAssets {
  geometries: THREE.BufferGeometry[];
  materials: THREE.Material[];
  instancedMeshes: Record<PickupKind, THREE.InstancedMesh>;
  convoyPillarGeom: THREE.CylinderGeometry;
  convoyPillarMat: THREE.MeshBasicMaterial;
  convoyRingGeom: THREE.RingGeometry;
  convoyRingMat: THREE.MeshBasicMaterial;
}

const EXTRACTION_DURATION_SEC =
  (storyData as { extractionDurationSec?: number }).extractionDurationSec ?? 60;
const UPLINK_DURATION_SEC =
  (storyData as { uplinkDurationSec?: number }).uplinkDurationSec ?? 35;
const MAX_RADIO_ARCHIVE = 40;

/**
 * Adaptive Left-4-Dead-style AI Director orchestrating:
 * - Multi-arena compatibility (Sector 7, Ward 5 Hospital, Sektor-9 Factory via ArenaData)
 * - Rolling Stress pacing (Build-Up -> Peak Crossfire -> Scavenge Breather)
 * - All 4 Replayable Game Modes (Endless Siege, Crossfire Sandbox, Scavenge & Extraction, Story Escape)
 * - Real 3-Act Story Spine, Trapped Convoy Distress event, and 3 Mechanically Distinct Endings
 * - Shared zero-leak PickupAssetCache + breakable crate drops + Commander Vance reinforcement hooks.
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
  public view: DirectorStateView;

  private scene: THREE.Scene;
  private arena: ArenaData;
  private zombies: ZombieManager;
  private humans: HumanSquadManager;
  private factions: FactionMatrix;
  private audio: AudioManager;
  private vfx: VFXPool;

  private sharedAssets: SharedPickupAssets | null = null;
  private convoyBeaconGroup: THREE.Group | null = null;
  private pendingTimeouts: number[] = [];

  private spawnTimer = 0;
  private phaseTimer = 0;
  private waveInitialTotal = 8;
  private waveSpawning = false;
  private runGeneration = 0;
  private bossSpawned = false;
  private wardenSpawned = false;
  private convoyEventTriggered = false;
  private convoySprintersSpawned = false;
  private convoySprinters: ZombieAgent[] = [];
  private convoyPulseTimer = 0;
  private chopperAudioTimer = 0;
  private activeRadioTimer = 0;
  private elapsedSec = 0;
  private crateDropCounter = 0;
  private waveSupplyCounter = 0;

  // Scorched Earth boss-elimination state
  private scorchedSpecimenSpawned = false;
  private scorchedWardenSpawned = false;
  private scorchedRetryTimer = 0;

  // Zero-allocation scratch vectors & InstancedMesh pickup transform buffers
  private readonly _spawnPos = new THREE.Vector3();
  private readonly _flareOrigin = new THREE.Vector3();
  private readonly _flareVel = new THREE.Vector3();
  private readonly _convoyDropOffset = new THREE.Vector3();
  private readonly _pickupMat = new THREE.Matrix4();
  private readonly _pickupPos = new THREE.Vector3();
  private readonly _pickupEuler = new THREE.Euler();
  private readonly _pickupQuat = new THREE.Quaternion();
  private readonly _pickupScale = new THREE.Vector3(1, 1, 1);
  private readonly _pickupCounts: Record<PickupKind, number> = {
    supply: 0,
    biodrive: 0,
    radiolog: 0,
    ammo: 0,
    medkit: 0
  };

  public onRadioMessage: ((msg: string, sender?: string) => void) | null = null;

  constructor(
    scene: THREE.Scene,
    arena: ArenaData,
    zombies: ZombieManager,
    humans: HumanSquadManager,
    factions: FactionMatrix,
    audio: AudioManager,
    vfx: VFXPool
  ) {
    this.scene = scene;
    this.arena = arena;
    this.zombies = zombies;
    this.humans = humans;
    this.factions = factions;
    this.audio = audio;
    this.vfx = vfx;

    this.view = this.createInitialView('crossfire_sandbox');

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
      this.emitRadio(
        '[ALERT] SPECIMEN-0 PHASE 2 — DORSAL WEAK POINTS EXPOSED! 4 RABID SPRINTERS INBOUND!',
        'BIO-HAZARD'
      );
      for (let i = 0; i < 4; i++) {
        const ang = (i / 4) * Math.PI * 2;
        const sx = this.clampX(bossPos.x + Math.cos(ang) * 4.5);
        const sz = this.clampZ(bossPos.z + Math.sin(ang) * 4.5);
        const sy = this.arena.getGroundHeight(sx, sz);
        void this.zombies.spawn('sprinter', new THREE.Vector3(sx, sy, sz), true);
      }
    };

    // Wire Commander Vance ("The Warden") 70% / 35% HP tactical reinforcement & smoke alert!
    this.humans.onWardenReinforcements = (pos, stageLabel) => {
      this.emitRadio(
        `[COMMANDER VANCE] Smoke deployed (${stageLabel} HP) — Purge breach squad, flank and sterilize!`,
        'COMMANDER VANCE'
      );
      this.vfx.spawnShockwaveRing(pos, 7.5, 0xffaa28, 0.55);
      this.factions.emitSound(pos, 42, 1.4, 'PURGE_CORPS', false);
      // HumanSquadAI spawns flanking troopers directly; if pool was tight or arena walls blocked, guarantee backup from humanSpawns
      if (this.humans.activeCount <= 2) {
        const backupPos = this.pickSafeHumanSpawn(0, 4).clone();
        void this.humans.spawn('trooper', backupPos, false);
        const backupPos2 = this.pickSafeHumanSpawn(1, 4).clone();
        void this.humans.spawn('breacher', backupPos2, false);
      }
    };
  }

  private createInitialView(mode: GameModeId): DirectorStateView {
    return {
      mode,
      phase: 'BUILD_UP',
      stress: 15,
      wave: 1,
      waveNumber: 1,
      score: 0,
      objectiveTitle: `${this.arena.name} — CROSSFIRE`,
      objectiveDetail: 'Lure Infected swarms into Purge Corps barricades.',
      objectiveText: 'CROSSFIRE SANDBOX',
      objectiveProgress: 0,
      bioDrivesCollected: 0,
      bioDrivesTotal: Math.max(1, Math.min(3, this.arena.bioDrivePoints.length || 3)),
      radioLogsCollected: 0,
      extractionActive: false,
      extractionTimer: EXTRACTION_DURATION_SEC,
      extractionTotal: EXTRACTION_DURATION_SEC,
      uplinkActive: false,
      uplinkTimer: UPLINK_DURATION_SEC,
      uplinkTotal: UPLINK_DURATION_SEC,
      uplinkProgress: 0,
      activeEndingMode: 'none',
      activeRadioMessage: null,
      radioArchive: [],
      storyAct: 1,
      convoyEventActive: false,
      convoyPos: new THREE.Vector3(),
      helipadPos: this.arena.helipadCenter.clone(),
      arenaId: this.arena.id,
      arenaName: this.arena.name,
      chopperAltitude: 42,
      victory: false,
      victoryTitle: '',
      victorySummary: '',
      endingChoicesAvailable: false
    };
  }

  /**
   * Swaps the active ArenaData cleanly when switching between Sector 7, Ward 5 Hospital, and Sektor-9 Factory.
   */
  public setArena(arena: ArenaData): void {
    this.arena = arena;
    this.view.arenaId = arena.id;
    this.view.arenaName = arena.name;
    this.view.helipadPos.copy(arena.helipadCenter);
  }

  /**
   * Returns live Director telemetry view for HUD objective bars, uplink defense, convoy beacons, and comms archive.
   */
  public getDirectorState(): DirectorStateView {
    return this.view;
  }

  public get extractionTotal(): number {
    return this.view.extractionTotal;
  }

  public get uplinkActive(): boolean {
    return this.view.uplinkActive;
  }

  public get uplinkTimer(): number {
    return this.view.uplinkTimer;
  }

  public get uplinkTotal(): number {
    return this.view.uplinkTotal;
  }

  public get uplinkProgress(): number {
    return this.view.uplinkProgress;
  }

  public get convoyEventActive(): boolean {
    return this.view.convoyEventActive;
  }

  public get convoyPos(): THREE.Vector3 {
    return this.view.convoyPos;
  }

  public get helipadPos(): THREE.Vector3 {
    return this.view.helipadPos;
  }

  private clampX(x: number): number {
    return THREE.MathUtils.clamp(x, this.arena.bounds.minX + 2.0, this.arena.bounds.maxX - 2.0);
  }

  private clampZ(z: number): number {
    return THREE.MathUtils.clamp(z, this.arena.bounds.minZ + 2.0, this.arena.bounds.maxZ - 2.0);
  }

  private pickSafeZombieSpawn(index?: number, jitter = 6): THREE.Vector3 {
    const list = this.arena.zombieSpawns;
    const base =
      list.length > 0
        ? list[index !== undefined ? index % list.length : Math.floor(Math.random() * list.length)]
        : this.arena.playerSpawn;
    const x = this.clampX(base.x + (Math.random() - 0.5) * jitter * 2);
    const z = this.clampZ(base.z + (Math.random() - 0.5) * jitter * 2);
    const y = this.arena.getGroundHeight(x, z);
    this._spawnPos.set(x, y, z);
    return this._spawnPos;
  }

  private pickSafeHumanSpawn(index?: number, jitter = 5): THREE.Vector3 {
    const list = this.arena.humanSpawns;
    const base =
      list.length > 0
        ? list[index !== undefined ? index % list.length : Math.floor(Math.random() * list.length)]
        : this.arena.helipadCenter;
    const x = this.clampX(base.x + (Math.random() - 0.5) * jitter * 2);
    const z = this.clampZ(base.z + (Math.random() - 0.5) * jitter * 2);
    const y = this.arena.getGroundHeight(x, z);
    this._spawnPos.set(x, y, z);
    return this._spawnPos;
  }

  private pickConvoyPosition(): THREE.Vector3 {
    const pts = this.arena.supplyPoints;
    let best: THREE.Vector3 | null = null;
    let bestDistSq = Infinity;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      // Prefer a central spot away from both spawn & helipad
      const dSq = p.x * p.x + p.z * p.z;
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        best = p;
      }
    }
    const x = this.clampX(best ? best.x : 0);
    const z = this.clampZ(best ? best.z : 0);
    return new THREE.Vector3(x, this.arena.getGroundHeight(x, z), z);
  }

  private scheduleTimeout(fn: () => void, delayMs: number): void {
    const gen = this.runGeneration;
    const id = window.setTimeout(() => {
      const idx = this.pendingTimeouts.indexOf(id);
      if (idx >= 0) this.pendingTimeouts.splice(idx, 1);
      if (gen !== this.runGeneration) return;
      fn();
    }, delayMs);
    this.pendingTimeouts.push(id);
  }

  private clearPendingTimeouts(): void {
    for (let i = 0; i < this.pendingTimeouts.length; i++) {
      window.clearTimeout(this.pendingTimeouts[i]);
    }
    this.pendingTimeouts.length = 0;
  }

  private emitRadio(rawMsg: string, explicitSender?: string): void {
    let sender = explicitSender ?? 'COMMS';
    const tagMatch = rawMsg.match(/^\[([^\]]+)\]/);
    if (tagMatch && tagMatch[1]) {
      sender = tagMatch[1].trim();
    }

    const entry: RadioArchiveEntry = {
      sender,
      text: rawMsg,
      time: Number(this.elapsedSec.toFixed(1))
    };
    this.view.activeRadioMessage = entry;
    this.activeRadioTimer = 5.5;
    this.view.radioArchive.unshift(entry);
    if (this.view.radioArchive.length > MAX_RADIO_ARCHIVE) {
      this.view.radioArchive.pop();
    }
    this.onRadioMessage?.(rawMsg, sender);
  }

  public reset(): void {
    this.runGeneration++;
    this.waveSpawning = false;
    this.clearPendingTimeouts();
    this.clearPickups();
    this.setConvoyBeaconVisible(false);
    this.convoySprinters.length = 0;
    this.convoySprintersSpawned = false;
    this.convoyEventTriggered = false;
    this.convoyPulseTimer = 0;
    this.bossSpawned = false;
    this.wardenSpawned = false;
    this.scorchedSpecimenSpawned = false;
    this.scorchedWardenSpawned = false;
    this.scorchedRetryTimer = 0;
    this.activeRadioTimer = 0;
    this.spawnTimer = 0.8;
    this.phaseTimer = 0;
    this.elapsedSec = 0;
  }

  public async startMode(mode: GameModeId, player: PlayerController): Promise<void> {
    this.mode = mode;
    this.reset();
    this.zombies.clearAll();
    this.humans.clearAll();
    this.factions.reset();
    this.vfx.clearAll();

    this.view = this.createInitialView(mode);
    const bioTotal = Math.max(1, Math.min(3, this.arena.bioDrivePoints.length || 3));
    this.view.bioDrivesTotal = bioTotal;

    // Spawn supply caches across the active arena
    for (let i = 0; i < this.arena.supplyPoints.length; i++) {
      this.createPickup('supply', this.arena.supplyPoints[i], `supply_${i}`);
    }

    // Spawn collectible Ghost Broadcast Radio Logs if module enabled
    if (this.modules.mod_ghost_broadcast && (mode === 'story_escape' || mode === 'scavenge_extraction')) {
      const logCount = Math.min(
        this.arena.radioLogPoints.length,
        storyData.modules.mod_ghost_broadcast.logs.length
      );
      for (let i = 0; i < logCount; i++) {
        this.createPickup('radiolog', this.arena.radioLogPoints[i], `log_${i}`, i);
      }
    }

    // Place Perimeter Watchman snipers safely on available elevated perches (0, 1, or 2 depending on arena!)
    const maxPerches = mode === 'endless_siege' ? 1 : 2;
    const perchCount = Math.min(maxPerches, this.arena.watchtowerPerches.length);
    for (let p = 0; p < perchCount; p++) {
      await this.humans.spawn('watchman', this.arena.watchtowerPerches[p], true);
    }

    if (mode === 'endless_siege') {
      this.view.objectiveTitle = 'ENDLESS SIEGE — WAVE 1';
      this.view.objectiveDetail =
        'Hold the zone against escalating Infected waves. Commander Vance deploys every 3rd wave; Specimen-0 every 4th!';
      this.view.objectiveText = 'WAVE 1 — CLEAR HOSTILES';
      await this.spawnWaveActors(1);
    } else if (mode === 'crossfire_sandbox') {
      this.view.objectiveTitle = 'CROSSFIRE SANDBOX — FACTION CLASH';
      this.view.objectiveDetail =
        'Infected vs. Purge Corps live war! Throw Flares (G / LB) to collide squads, tune live sliders in Pause.';
      this.view.objectiveText = 'CROSSFIRE SANDBOX';
      await this.populateCrossfireBattle();
    } else if (mode === 'scavenge_extraction') {
      this.view.objectiveTitle = `SCAVENGE & EXTRACTION — 0/${bioTotal} BIO-DRIVES`;
      this.view.objectiveDetail = `Recover ${bioTotal} Encrypted Bio-Drives (Cyan Beacons), then pop the Extraction Flare at the LZ.`;
      this.view.objectiveText = `BIO-DRIVES 0/${bioTotal}`;
      for (let i = 0; i < bioTotal && i < this.arena.bioDrivePoints.length; i++) {
        this.createPickup('biodrive', this.arena.bioDrivePoints[i], `drive_${i}`);
      }
      await this.populateCrossfireBattle(8, 5);
    } else {
      // Story Escape (3-Act Core Spine + Story Modules)
      const act1 = storyData.coreSpine[0];
      this.view.storyAct = 1;
      this.view.objectiveTitle = act1.title.toUpperCase();
      this.view.objectiveDetail = act1.objective;
      this.view.objectiveText = `ACT I · DRIVES 0/${bioTotal}`;
      for (let i = 0; i < bioTotal && i < this.arena.bioDrivePoints.length; i++) {
        this.createPickup('biodrive', this.arena.bioDrivePoints[i], `drive_${i}`);
      }
      await this.populateCrossfireBattle(9, 5);
      this.emitRadio(act1.radioCue, 'AEGIS BIO-SCANNER');
    }

    // Survivor Personal Stakes radio briefing (mod_survivor_stakes) — cancellable timeout!
    if (this.modules.mod_survivor_stakes) {
      const briefs = storyData.modules.mod_survivor_stakes.briefings as Record<string, string>;
      const line = briefs[player.profile.id];
      if (line) {
        this.scheduleTimeout(() => {
          this.emitRadio(line, player.profile.callsign);
        }, 2400);
      }
    }
  }

  private async populateCrossfireBattle(
    zCount = this.sandboxTargetZombies,
    hCount = this.sandboxTargetHumans
  ): Promise<void> {
    const zTypes: ZombieCategoryId[] = [
      'shambler',
      'sprinter',
      'shambler',
      'spitter',
      'stalker',
      'brute',
      'sprinter',
      'shambler'
    ];
    for (let i = 0; i < Math.min(zCount, 14); i++) {
      const sp = this.pickSafeZombieSpawn(i, 6).clone();
      await this.zombies.spawn(zTypes[i % zTypes.length], sp);
    }

    const hTypes: HumanClassId[] = ['trooper', 'breacher', 'shield', 'trooper', 'trooper'];
    for (let i = 0; i < Math.min(hCount, 6); i++) {
      const sp = this.pickSafeHumanSpawn(i, 5).clone();
      await this.humans.spawn(hTypes[i % hTypes.length], sp, false);
    }
  }

  private async spawnWaveActors(wave: number): Promise<void> {
    const gen = this.runGeneration;
    this.waveSpawning = true;
    try {
      const zCount = Math.min(14, 5 + wave * 2);
      const pool: ZombieCategoryId[] =
        wave === 1
          ? ['shambler', 'shambler', 'sprinter']
          : wave === 2
          ? ['shambler', 'sprinter', 'spitter', 'stalker']
          : ['shambler', 'sprinter', 'spitter', 'stalker', 'brute'];

      // Wave 4 / 8 / 12 ... spawns Specimen-0 Apex Tyrant!
      if (wave % 4 === 0) {
        if (gen !== this.runGeneration) return;
        const bossPos = this.pickSafeZombieSpawn(0, 4).clone();
        await this.zombies.spawn('specimen0', bossPos, true);
        if (gen !== this.runGeneration) return;
        this.emitRadio(
          `[BIO-HAZARD — WAVE ${wave}] SPECIMEN-0 APEX TYRANT BREACHED THE PERIMETER!`,
          'BIO-HAZARD'
        );
      }

      for (let i = 0; i < zCount; i++) {
        if (gen !== this.runGeneration) return;
        const sp = this.pickSafeZombieSpawn(i, 6).clone();
        await this.zombies.spawn(pool[i % pool.length], sp);
      }

      // Wave 3 / 6 / 9 ... spawns Commander Vance ("The Warden") FIRST alongside a Purge Corps Breach Squad!
      if (wave % 3 === 0) {
        if (gen !== this.runGeneration) return;
        const wardenPos = this.pickSafeHumanSpawn(0, 4).clone();
        await this.humans.spawn('warden', wardenPos, false);

        const breachClasses: HumanClassId[] = ['trooper', 'breacher', 'shield'];
        for (let i = 0; i < breachClasses.length; i++) {
          if (gen !== this.runGeneration) return;
          const sp = this.pickSafeHumanSpawn(i + 1, 5).clone();
          await this.humans.spawn(breachClasses[i], sp, false);
        }

        if (gen === this.runGeneration && this.arena.watchtowerPerches.length > 0 && this.humans.activeCount < 7) {
          await this.humans.spawn('watchman', this.arena.watchtowerPerches[0], true);
        }

        if (gen !== this.runGeneration) return;
        this.emitRadio(
          `[WAVE ${wave}] COMMANDER VANCE ('THE WARDEN') & PURGE BREACH SQUAD DEPLOYED!`,
          'PURGE COMMS'
        );
      } else if (wave === 1) {
        const hClasses: HumanClassId[] = ['trooper', 'breacher'];
        for (let i = 0; i < hClasses.length; i++) {
          if (gen !== this.runGeneration) return;
          const sp = this.pickSafeHumanSpawn(i, 5).clone();
          await this.humans.spawn(hClasses[i], sp, false);
        }
      } else if (wave % 2 === 0 && this.arena.watchtowerPerches.length > 0) {
        if (gen !== this.runGeneration) return;
        await this.humans.spawn('watchman', this.arena.watchtowerPerches[0], true);
        if (gen !== this.runGeneration) return;
        const sp = this.pickSafeHumanSpawn(0, 5).clone();
        await this.humans.spawn('trooper', sp, false);
      }

      if (gen === this.runGeneration) {
        this.waveInitialTotal = Math.max(1, this.zombies.activeCount + this.humans.activeCount);
      }
    } finally {
      if (gen === this.runGeneration) {
        this.waveSpawning = false;
      }
    }
  }

  private respawnBetweenWaveSupplies(count = 2): void {
    const pts = this.arena.supplyPoints;
    if (!pts.length) return;

    let spawned = 0;
    // First re-enable any already-collected supply crates cleanly
    for (let i = 0; i < this.pickups.length && spawned < count; i++) {
      const p = this.pickups[i];
      if (p.kind === 'supply' && p.collected) {
        p.collected = false;
        spawned++;
      }
    }
    // If fewer than `count` were collected, spawn fresh supply caches at supply points
    while (spawned < count) {
      const pt = pts[this.waveSupplyCounter % pts.length];
      this.waveSupplyCounter++;
      this.createPickup('supply', pt, `wave_supply_${this.waveSupplyCounter}`);
      spawned++;
    }
    this.syncPickupInstances(this.elapsedSec);
  }

  private triggerAct2Progression(player: PlayerController, timeSec: number): void {
    if (this.view.storyAct >= 2) return;
    this.view.storyAct = 2;
    const act2 = storyData.coreSpine[1];
    this.view.objectiveTitle = act2.title.toUpperCase();
    this.view.objectiveDetail = act2.objective;
    this.view.objectiveText = `ACT II · DRIVES ${this.view.bioDrivesCollected}/${this.view.bioDrivesTotal}`;

    this.audio.playBioScannerAlert();
    this.factions.reportPurgeAlert(player.position, 'PLAYER_IMMUNE', timeSec, true);
    this.emitRadio(act2.radioCue, 'PURGE COMMS');

    // Commander Vance intercept warning + Purge checkpoint breach pair!
    this.scheduleTimeout(() => {
      if (this.view.victory || !player.alive) return;
      this.emitRadio(
        "[COMMANDER VANCE] Bio-Drive telemetry tripped! Seal the perimeter and intercept the carrier before LZ ignition!",
        'COMMANDER VANCE'
      );
    }, 3200);

    if (this.humans.activeCount < 6) {
      void this.humans.spawn('trooper', this.pickSafeHumanSpawn(0, 4).clone(), false);
      void this.humans.spawn('shield', this.pickSafeHumanSpawn(1, 4).clone(), false);
    }
  }

  public triggerExtractionClimax(player: PlayerController): void {
    if (this.view.extractionActive) return;
    this.view.extractionActive = true;
    this.view.storyAct = 3;
    this.view.extractionTotal = EXTRACTION_DURATION_SEC;
    this.view.extractionTimer = EXTRACTION_DURATION_SEC;
    this.view.chopperAltitude = 36;
    this.audio.playFlareToss();

    // 85m acoustic beacon draws BOTH Specimen-0 AND Commander Vance's Purge Corps intercept squad!
    this.factions.emitSound(this.arena.helipadCenter, 85, 2.2, 'PLAYER_IMMUNE', true);
    const padY = this.arena.getGroundHeight(this.arena.helipadCenter.x, this.arena.helipadCenter.z);
    this._flareOrigin.set(this.arena.helipadCenter.x, padY + 0.4, this.arena.helipadCenter.z);
    this._flareVel.set(0, 4.5, 0);
    this.vfx.spawnFlare(this._flareOrigin, this._flareVel, false, true, 'flare');

    const act3 = storyData.coreSpine[2];
    this.view.objectiveTitle = 'HOLD EXTRACTION LZ — EVAC-04 INBOUND';
    this.view.objectiveDetail = act3.objective;
    this.view.objectiveText = `EVAC HOLD ${EXTRACTION_DURATION_SEC}s`;
    this.view.objectiveProgress = 0;
    this.emitRadio(act3.radioCue, 'EVAC-04 UH-60');

    if (!this.bossSpawned) {
      this.bossSpawned = true;
      void this.zombies.spawn('specimen0', this.pickSafeZombieSpawn(0, 5).clone(), true);
    }
    if (!this.wardenSpawned) {
      this.wardenSpawned = true;
      void this.humans.spawn('warden', this.pickSafeHumanSpawn(0, 5).clone(), false);
    }
    // Keep player stocked for the climax
    player.flares = Math.max(player.flares, 2);
  }

  public selectBranchingEnding(endingId: BranchingEndingId): void {
    const found = storyData.modules.mod_branching_endings.endings.find((e) => e.id === endingId);
    this.view.endingChoicesAvailable = false;
    this.view.activeEndingMode = endingId;

    if (endingId === 'cold_escape') {
      // Ending 1: Immediate chopper boarding & victory!
      this.view.victory = true;
      this.view.objectiveProgress = 1;
      this.view.objectiveText = 'EXTRACTED — COLD ESCAPE';
      this.view.victoryTitle = found ? `ENDING: ${found.title.toUpperCase()}` : 'EXTRACTION COMPLETE';
      this.view.victorySummary =
        found?.summary ?? `You boarded EVAC-04 and escaped ${this.arena.name} before dawn sterilization.`;
      return;
    }

    if (endingId === 'broadcast_truth') {
      // Ending 2: Real 35-second Uplink Defense climax on the Helipad LZ!
      this.view.uplinkActive = true;
      this.view.uplinkTotal = UPLINK_DURATION_SEC;
      this.view.uplinkTimer = UPLINK_DURATION_SEC;
      this.view.uplinkProgress = 0;
      this.view.objectiveProgress = 0;
      this.view.objectiveTitle = 'UPLINK DEFENSE — BROADCASTING DR. VOSS LEDGER';
      this.view.objectiveDetail = `Hold the Extraction LZ for ${UPLINK_DURATION_SEC}s while Dr. Voss's immunity proof transmits across all open frequencies!`;
      this.view.objectiveText = `UPLINK 0% (${UPLINK_DURATION_SEC}s)`;
      this.audio.playBioScannerAlert();
      this.vfx.spawnShockwaveRing(this.arena.helipadCenter, 18, 0x38bdf8, 0.85);
      this.factions.emitSound(this.arena.helipadCenter, 92, 2.5, 'PLAYER_IMMUNE', true);
      this.emitRadio(
        `[DR. VOSS UPLINK] Carrier wave locked! Hold the LZ for ${UPLINK_DURATION_SEC} seconds — Purge Corps & Sprinters converging on the transmitter!`,
        'DR. VOSS UPLINK'
      );

      // Final desperate wave of Purge Corps + Rabid Sprinters converging on the transmitter!
      for (let i = 0; i < 4; i++) {
        void this.zombies.spawn('sprinter', this.pickSafeZombieSpawn(i, 6).clone(), true);
      }
      const hWave: HumanClassId[] = ['trooper', 'breacher', 'shield'];
      for (let i = 0; i < hWave.length; i++) {
        if (this.humans.activeCount + i < 7) {
          void this.humans.spawn(hWave[i], this.pickSafeHumanSpawn(i, 5).clone(), false);
        }
      }
      return;
    }

    // Ending 3: Scorched Earth — MUST eliminate BOTH Specimen-0 AND Commander Vance!
    this.view.objectiveTitle = 'SCORCHED EARTH — ELIMINATE BOTH APEX BOSSES';
    this.view.objectiveDetail =
      'Kill BOTH Specimen-0 and Commander Vance ("The Warden") to permanently shatter Directive 9!';
    this.view.objectiveProgress = 0;
    this.audio.playBossAlert();
    this.emitRadio(
      '[SCORCHED EARTH] EVAC-04 holding hover! Eliminate BOTH Specimen-0 and Commander Vance to break Directive 9!',
      'EVAC-04 UH-60'
    );

    const hasSpecimen = this.isBossAlive('specimen0');
    const hasWarden = this.isBossAlive('warden');
    this.scorchedSpecimenSpawned = hasSpecimen;
    this.scorchedWardenSpawned = hasWarden;
    this.scorchedRetryTimer = 0.5;
    const gen = this.runGeneration;

    if (!hasSpecimen) {
      void this.zombies.spawn('specimen0', this.pickSafeZombieSpawn(0, 5).clone(), true).then((ag) => {
        if (gen !== this.runGeneration) return;
        if (ag) this.scorchedSpecimenSpawned = true;
      });
    }
    if (!hasWarden) {
      void this.humans.spawn('warden', this.pickSafeHumanSpawn(0, 5).clone(), false).then((ag) => {
        if (gen !== this.runGeneration) return;
        if (ag) this.scorchedWardenSpawned = true;
      });
    }
    this.updateScorchedEarthTelemetry();
  }

  private isBossAlive(bossId: 'specimen0' | 'warden'): boolean {
    if (bossId === 'specimen0') {
      for (let i = 0; i < this.zombies.agents.length; i++) {
        const a = this.zombies.agents[i];
        if (a.alive && a.spec.id === 'specimen0') return true;
      }
      return false;
    }
    for (let i = 0; i < this.humans.agents.length; i++) {
      const a = this.humans.agents[i];
      if (a.alive && a.spec.id === 'warden') return true;
    }
    return false;
  }

  private updateScorchedEarthTelemetry(): void {
    const specAlive = this.isBossAlive('specimen0') || !this.scorchedSpecimenSpawned;
    const wardAlive = this.isBossAlive('warden') || !this.scorchedWardenSpawned;
    const killed = (specAlive ? 0 : 1) + (wardAlive ? 0 : 1);
    this.view.objectiveProgress = killed / 2;

    if (specAlive && wardAlive) {
      this.view.objectiveText = 'SCORCHED EARTH · 0/2 BOSSES';
      this.view.objectiveDetail = 'Remaining targets: SPECIMEN-0 & COMMANDER VANCE.';
    } else if (specAlive) {
      this.view.objectiveText = 'SCORCHED EARTH · KILL SPECIMEN-0';
      this.view.objectiveDetail = 'Commander Vance down! Finish SPECIMEN-0 to break Directive 9.';
    } else if (wardAlive) {
      this.view.objectiveText = 'SCORCHED EARTH · KILL VANCE';
      this.view.objectiveDetail = 'Specimen-0 down! Finish COMMANDER VANCE ("The Warden").';
    } else {
      const found = storyData.modules.mod_branching_endings.endings.find((e) => e.id === 'scorched_earth');
      this.view.victory = true;
      this.view.objectiveProgress = 1;
      this.view.objectiveText = 'DIRECTIVE 9 SHATTERED';
      this.view.victoryTitle = found ? `ENDING: ${found.title.toUpperCase()}` : 'ENDING: SCORCHED EARTH';
      this.view.victorySummary =
        found?.summary ?? 'Both Specimen-0 and Commander Vance eliminated. Directive 9 is broken.';
    }
  }

  /**
   * Spawns a grounded ammo or medkit pickup drop when a destructible wooden crate is smashed/shot!
   */
  public spawnCrateDrop(pos: THREE.Vector3): PickupEntity {
    const kind: 'ammo' | 'medkit' = Math.random() < 0.56 ? 'ammo' : 'medkit';
    const id = `crate_drop_${++this.crateDropCounter}`;
    return this.createPickup(kind, pos, id);
  }

  private startConvoyDistressEvent(): void {
    const gen = this.runGeneration;
    this.convoyEventTriggered = true;
    this.view.convoyEventActive = true;
    const convoyPos = this.pickConvoyPosition();
    this.view.convoyPos.copy(convoyPos);
    this.convoySprinters.length = 0;
    this.convoySprintersSpawned = false;
    this.convoyPulseTimer = 4.2;

    this.emitRadio(storyData.modules.mod_scavenger_truce.distressCall, 'CIVILIAN RADIO');
    this.setConvoyBeaconVisible(true, convoyPos);
    this.vfx.spawnShockwaveRing(convoyPos, 6.5, 0x32ff76, 0.9);
    this.audio.playFlareToss(convoyPos);

    // Emit distress flare sound drawing a Purge Corps patrol into the crossfire!
    this.factions.emitSound(convoyPos, 42, 1.35, 'PLAYER_IMMUNE', true);
    if (this.humans.activeCount < 6) {
      void this.humans.spawn('trooper', this.pickSafeHumanSpawn(0, 4).clone(), false);
      if (this.humans.activeCount < 5) {
        void this.humans.spawn('breacher', this.pickSafeHumanSpawn(1, 4).clone(), false);
      }
    }

    // Spawn 4 Rabid Sprinters assaulting the trapped convoy cache!
    const spawns: Promise<ZombieAgent | null>[] = [];
    for (let i = 0; i < 4; i++) {
      const ang = (i / 4) * Math.PI * 2 + 0.4;
      const sx = this.clampX(convoyPos.x + Math.cos(ang) * 4.2);
      const sz = this.clampZ(convoyPos.z + Math.sin(ang) * 4.2);
      const sy = this.arena.getGroundHeight(sx, sz);
      spawns.push(this.zombies.spawn('sprinter', new THREE.Vector3(sx, sy, sz), true));
    }
    void Promise.all(spawns).then((results) => {
      if (gen !== this.runGeneration) return;
      for (let i = 0; i < results.length; i++) {
        if (results[i]) this.convoySprinters.push(results[i]!);
      }
      this.convoySprintersSpawned = true;
    });
  }

  public update(dt: number, player: PlayerController, timeSec: number): void {
    if (this.view.victory || !player.alive) return;
    this.elapsedSec += dt;

    // Decay transient active radio banner (entries remain permanently in radioArchive!)
    if (this.activeRadioTimer > 0) {
      this.activeRadioTimer -= dt;
      if (this.activeRadioTimer <= 0) {
        this.activeRadioTimer = 0;
        this.view.activeRadioMessage = null;
      }
    }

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

    // 2. Collect & animate batched InstancedMesh Pickups (Supply Caches, Bio-Drives, Radio Logs, Breakable Crate Drops)
    for (let i = 0; i < this.pickups.length; i++) {
      const p = this.pickups[i];
      if (p.collected) continue;

      const dx = p.pos.x - player.position.x;
      const dz = p.pos.z - player.position.z;
      const dy = Math.abs(p.baseY - player.position.y);
      if (dx * dx + dz * dz < 2.6 * 2.6 && dy < 2.2) {
        p.collected = true;
        if (p.kind === 'supply') {
          player.grantSupplyPack();
          this.view.score += 100;
        } else if (p.kind === 'ammo' || p.kind === 'medkit') {
          player.grantCrateDrop(p.kind);
          this.view.score += 75;
        } else if (p.kind === 'biodrive') {
          this.view.bioDrivesCollected++;
          this.view.score += 450;
          this.audio.playPickup();
          this.emitRadio(
            `[BIO-DRIVE ${this.view.bioDrivesCollected}/${this.view.bioDrivesTotal}] Encrypted immunity dataset secured!`,
            'BIO-DRIVE'
          );

          if (!this.view.extractionActive) {
            this.view.objectiveProgress = THREE.MathUtils.clamp(
              this.view.bioDrivesCollected / Math.max(1, this.view.bioDrivesTotal),
              0,
              1
            );
          }

          // Story Escape Act I -> Act II transition on 1st Bio-Drive!
          if (this.mode === 'story_escape' && this.view.storyAct === 1 && this.view.bioDrivesCollected >= 1) {
            this.triggerAct2Progression(player, timeSec);
          }

          if (this.view.bioDrivesCollected >= this.view.bioDrivesTotal) {
            this.view.objectiveTitle = 'REACH EXTRACTION LZ TO IGNITE FLARE';
            this.view.objectiveDetail =
              'All Bio-Drives recovered! Sprint to the Extraction Helipad (Green Beacons).';
            this.view.objectiveText = 'REACH EXTRACTION LZ';
          } else {
            this.view.objectiveTitle =
              this.mode === 'story_escape' && this.view.storyAct === 2
                ? `${storyData.coreSpine[1].title.toUpperCase()} — ${this.view.bioDrivesCollected}/${this.view.bioDrivesTotal}`
                : `RECOVER BIO-DRIVES — ${this.view.bioDrivesCollected}/${this.view.bioDrivesTotal}`;
            this.view.objectiveText =
              this.mode === 'story_escape'
                ? `ACT ${this.view.storyAct === 2 ? 'II' : 'I'} · DRIVES ${this.view.bioDrivesCollected}/${this.view.bioDrivesTotal}`
                : `BIO-DRIVES ${this.view.bioDrivesCollected}/${this.view.bioDrivesTotal}`;
          }
        } else if (p.kind === 'radiolog') {
          this.view.radioLogsCollected++;
          this.view.score += 250;
          this.audio.playPickup();
          const logText = storyData.modules.mod_ghost_broadcast.logs[p.logIndex ?? 0];
          if (logText) this.emitRadio(logText, 'DR. VOSS');
        }
      }
    }
    this.syncPickupInstances(timeSec);

    // 3. Real Story Module: Trapped Convoy Distress Event (mod_scavenger_truce)
    if (
      this.modules.mod_scavenger_truce &&
      !this.convoyEventTriggered &&
      this.elapsedSec > 24 &&
      (this.mode === 'story_escape' || this.mode === 'scavenge_extraction')
    ) {
      this.startConvoyDistressEvent();
    }

    if (this.view.convoyEventActive) {
      this.convoyPulseTimer -= dt;
      if (this.convoyPulseTimer <= 0) {
        this.convoyPulseTimer = 4.5;
        this.vfx.spawnShockwaveRing(this.view.convoyPos, 5.5, 0x32ff76, 0.85);
      }
      if (this.convoyBeaconGroup) {
        this.convoyBeaconGroup.rotation.y = timeSec * 1.4;
      }
      if (this.convoySprintersSpawned) {
        let remaining = 0;
        for (let i = 0; i < this.convoySprinters.length; i++) {
          if (this.convoySprinters[i].alive) remaining++;
        }
        if (remaining === 0) {
          // Convoy defended! Award heavy supply drop + bonus medkit/ammo + thank-you transmission!
          this.view.convoyEventActive = false;
          this.setConvoyBeaconVisible(false);
          this.view.score += 350;
          this.audio.playPickup();
          this.createPickup('supply', this.view.convoyPos, 'convoy_reward_supply');
          this._convoyDropOffset.set(this.view.convoyPos.x + 1.35, this.view.convoyPos.y, this.view.convoyPos.z);
          this.createPickup('medkit', this._convoyDropOffset, 'convoy_reward_medkit');
          const rewardCall =
            (storyData.modules.mod_scavenger_truce as { rewardCall?: string }).rewardCall ??
            '[CIVILIAN CONVOY] Sprinters down! Dropping our heavy ammo & trauma cache — stay alive out there!';
          this.emitRadio(rewardCall, 'CIVILIAN CONVOY');
        }
      }
    }

    // 4. Mode-specific spawn & objective progression
    this.spawnTimer -= dt;
    if (this.mode === 'crossfire_sandbox') {
      if (this.spawnTimer <= 0) {
        this.spawnTimer = 2.4;
        if (this.zombies.activeCount < this.sandboxTargetZombies) {
          const zTypes: ZombieCategoryId[] = ['shambler', 'sprinter', 'spitter', 'stalker', 'brute'];
          const zPick = zTypes[Math.floor(Math.random() * zTypes.length)];
          void this.zombies.spawn(zPick, this.pickSafeZombieSpawn(undefined, 6).clone());
        }
        if (this.humans.activeCount < this.sandboxTargetHumans) {
          const hTypes: HumanClassId[] = ['trooper', 'breacher', 'shield'];
          const hPick = hTypes[Math.floor(Math.random() * hTypes.length)];
          void this.humans.spawn(hPick, this.pickSafeHumanSpawn(undefined, 5).clone(), false);
        }
      }
    } else if (this.mode === 'endless_siege') {
      const remainingThreats = this.zombies.activeCount + this.humans.activeCount;
      this.view.objectiveProgress = THREE.MathUtils.clamp(
        1 - remainingThreats / Math.max(1, this.waveInitialTotal),
        0,
        1
      );
      this.view.objectiveText = `WAVE ${this.view.wave} · ${remainingThreats} HOSTILES`;

      // Include Watchmen in wave clear count (wait until BOTH zombies & humans reach 0!)
      if (!this.waveSpawning && this.zombies.activeCount === 0 && this.humans.activeCount === 0 && this.spawnTimer <= 0) {
        this.view.score += 250 * this.view.wave;
        this.view.wave++;
        this.view.waveNumber = this.view.wave;
        this.spawnTimer = 3.5;
        this.view.objectiveTitle = `ENDLESS SIEGE — WAVE ${this.view.wave}`;
        this.view.objectiveText = `WAVE ${this.view.wave} INBOUND`;
        this.view.objectiveProgress = 0;
        this.emitRadio(
          `[DIRECTOR] WAVE ${this.view.wave} INBOUND — 2 SUPPLY CRATES REPLENISHED!`,
          'DIRECTOR'
        );
        player.grantSupplyPack();
        this.respawnBetweenWaveSupplies(2);
        void this.spawnWaveActors(this.view.wave);
      }
    } else {
      // Scavenge & Extraction / Story Escape
      const hc = this.arena.helipadCenter;
      const horizDistToPad = Math.hypot(player.position.x - hc.x, player.position.z - hc.z);
      const vertDistToPad = Math.abs(player.position.y - hc.y);

      if (
        !this.view.extractionActive &&
        this.view.bioDrivesCollected >= this.view.bioDrivesTotal &&
        horizDistToPad < 11.5 &&
        vertDistToPad < 3.6
      ) {
        this.triggerExtractionClimax(player);
      }

      // Maintain dynamic pressure during exploration, extraction, uplink, or scorched earth
      const climaxActive =
        this.view.extractionActive ||
        this.view.uplinkActive ||
        this.view.activeEndingMode === 'scorched_earth';
      if (this.spawnTimer <= 0 && (climaxActive || this.view.phase !== 'SCAVENGE_BREATHER')) {
        this.spawnTimer = climaxActive ? 4.0 : 6.8;
        if (this.zombies.activeCount < (climaxActive ? 13 : 9)) {
          const zTypes: ZombieCategoryId[] = this.view.uplinkActive
            ? ['sprinter', 'sprinter', 'stalker', 'spitter', 'brute']
            : ['shambler', 'sprinter', 'spitter', 'stalker', 'brute'];
          void this.zombies.spawn(
            zTypes[Math.floor(Math.random() * zTypes.length)],
            this.pickSafeZombieSpawn(undefined, 5).clone()
          );
        }
        if (this.humans.activeCount < (climaxActive ? 6 : 4)) {
          const hTypes: HumanClassId[] = ['trooper', 'breacher', 'shield'];
          void this.humans.spawn(
            hTypes[Math.floor(Math.random() * hTypes.length)],
            this.pickSafeHumanSpawn(undefined, 5).clone(),
            false
          );
        }
      }
    }

    // 5. Extraction Countdown, Animated UH-60 Descent, & Active Branching Ending Climax!
    if (this.view.extractionActive) {
      this.chopperAudioTimer -= dt;
      if (this.chopperAudioTimer <= 0) {
        this.chopperAudioTimer = 0.14;
        this.audio.playChopperPulse(this.arena.helipadCenter);
      }

      if (this.view.activeEndingMode === 'none') {
        this.view.extractionTimer = Math.max(0, this.view.extractionTimer - dt);
        const prog = 1 - this.view.extractionTimer / Math.max(1, this.view.extractionTotal);
        this.view.objectiveProgress = THREE.MathUtils.clamp(prog, 0, 1);
        this.view.chopperAltitude = THREE.MathUtils.lerp(36, 1.9, Math.min(1, prog * 1.05));

        const hc = this.arena.helipadCenter;
        const distToPad = Math.hypot(player.position.x - hc.x, player.position.z - hc.z);
        this.view.objectiveText =
          this.view.extractionTimer > 0
            ? `EVAC ${Math.ceil(this.view.extractionTimer)}s`
            : 'BOARD EVAC-04 AT LZ';

        if (this.view.extractionTimer <= 0 && distToPad < 13.5) {
          if (this.modules.mod_branching_endings && this.mode === 'story_escape') {
            this.view.endingChoicesAvailable = true;
          } else {
            this.view.victory = true;
            this.view.objectiveProgress = 1;
            this.view.victoryTitle = 'EXTRACTION SUCCESSFUL';
            this.view.victorySummary = `EVAC-04 cleared ${this.arena.name} with all ${this.view.bioDrivesTotal} encrypted immunity Bio-Drives intact.`;
          }
        }
      } else if (this.view.activeEndingMode === 'broadcast_truth' && this.view.uplinkActive) {
        // Real 35-second Uplink Defense climax (full rate near Helipad LZ, half rate if kiting outside)
        const hc = this.arena.helipadCenter;
        const distToPad = Math.hypot(player.position.x - hc.x, player.position.z - hc.z);
        const rate = distToPad <= 16 ? 1.0 : 0.45;
        this.view.uplinkTimer = Math.max(0, this.view.uplinkTimer - dt * rate);
        this.view.uplinkProgress = THREE.MathUtils.clamp(
          1 - this.view.uplinkTimer / Math.max(1, this.view.uplinkTotal),
          0,
          1
        );
        this.view.objectiveProgress = this.view.uplinkProgress;
        this.view.chopperAltitude = 2.1;
        const pct = Math.round(this.view.uplinkProgress * 100);
        this.view.objectiveText = `UPLINK ${pct}% (${Math.ceil(this.view.uplinkTimer)}s)`;

        if (this.view.uplinkTimer <= 0) {
          this.view.uplinkActive = false;
          const found = storyData.modules.mod_branching_endings.endings.find(
            (e) => e.id === 'broadcast_truth'
          );
          this.view.victory = true;
          this.view.objectiveProgress = 1;
          this.view.objectiveText = 'BROADCAST COMPLETE';
          this.view.victoryTitle = found ? `ENDING: ${found.title.toUpperCase()}` : 'ENDING: BROADCAST THE TRUTH';
          this.view.victorySummary =
            found?.summary ??
            "Dr. Voss's encrypted immunity proof broadcast across all global channels before EVAC-04 liftoff.";
        }
      } else if (this.view.activeEndingMode === 'scorched_earth') {
        this.view.chopperAltitude = 3.2;
        if (!this.scorchedWardenSpawned) {
          this.scorchedRetryTimer -= dt;
          if (this.scorchedRetryTimer <= 0) {
            this.scorchedRetryTimer = 1.0;
            const gen = this.runGeneration;
            void this.humans.spawn('warden', this.pickSafeHumanSpawn(0, 5).clone(), false).then((ag) => {
              if (gen !== this.runGeneration) return;
              if (ag) this.scorchedWardenSpawned = true;
            });
          }
        }
        this.updateScorchedEarthTelemetry();
      }
    }

    this.arena.updateVisuals(timeSec, this.view.chopperAltitude, this.view.extractionActive);
  }

  private getOrCreateSharedAssets(): SharedPickupAssets {
    if (this.sharedAssets) return this.sharedAssets;

    // 1. Supply Cache — single merged vertex-colored BufferGeometry (case + lid + clasps + red cross + beacon ring)
    const supplyGeom = mergePickupParts([
      xformPickupGeom(new THREE.BoxGeometry(0.76, 0.36, 0.48), 0, 0.22, 0, 0, 0, 0, 0x4b5c43),
      xformPickupGeom(new THREE.BoxGeometry(0.8, 0.08, 0.52), 0, 0.42, 0, 0, 0, 0, 0x252b31),
      xformPickupGeom(new THREE.BoxGeometry(0.06, 0.14, 0.06), -0.22, 0.35, 0.24, 0, 0, 0, 0x9aa4ae),
      xformPickupGeom(new THREE.BoxGeometry(0.06, 0.14, 0.06), 0.22, 0.35, 0.24, 0, 0, 0, 0x9aa4ae),
      xformPickupGeom(new THREE.BoxGeometry(0.22, 0.024, 0.064), 0, 0.472, 0, 0, 0, 0, 0xe83b2e),
      xformPickupGeom(new THREE.BoxGeometry(0.064, 0.024, 0.22), 0, 0.472, 0, 0, 0, 0, 0xe83b2e),
      xformPickupGeom(new THREE.TorusGeometry(0.52, 0.028, 6, 20), 0, 0.04, 0, Math.PI / 2, 0, 0, 0x52ff88)
    ]);
    const supplyMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      emissive: 0x164224,
      emissiveIntensity: 0.32,
      roughness: 0.62,
      metalness: 0.28
    });

    // 2. Bio-Drive — single merged vertex-colored BufferGeometry (gunmetal caps + ribs + glowing cryo core + cyan ring)
    const biodriveGeom = mergePickupParts([
      xformPickupGeom(new THREE.CylinderGeometry(0.22, 0.25, 0.14, 10), 0, 0.14, 0, 0, 0, 0, 0x32404d),
      xformPickupGeom(new THREE.CylinderGeometry(0.22, 0.22, 0.12, 10), 0, 0.62, 0, 0, 0, 0, 0x32404d),
      xformPickupGeom(new THREE.CylinderGeometry(0.145, 0.145, 0.38, 10), 0, 0.38, 0, 0, 0, 0, 0x3ef4ff),
      xformPickupGeom(new THREE.BoxGeometry(0.036, 0.42, 0.036), 0.19, 0.38, 0, 0, 0, 0, 0x4b5b6b),
      xformPickupGeom(new THREE.BoxGeometry(0.036, 0.42, 0.036), -0.19, 0.38, 0, 0, 0, 0, 0x4b5b6b),
      xformPickupGeom(new THREE.TorusGeometry(0.54, 0.032, 6, 20), 0, 0.04, 0, Math.PI / 2, 0, 0, 0x26f0ff)
    ]);
    const biodriveMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      emissive: 0x1498b8,
      emissiveIntensity: 0.72,
      roughness: 0.3,
      metalness: 0.45
    });

    // 3. Ghost Broadcast Radio Log — single merged vertex-colored BufferGeometry (chassis + antenna + amber screen + ring)
    const radiologGeom = mergePickupParts([
      xformPickupGeom(new THREE.BoxGeometry(0.32, 0.44, 0.18), 0, 0.24, 0, 0, 0, 0, 0x363d44),
      xformPickupGeom(new THREE.CylinderGeometry(0.012, 0.016, 0.58, 6), 0.1, 0.68, 0, 0, 0, 0, 0x22262b),
      xformPickupGeom(new THREE.BoxGeometry(0.14, 0.06, 0.04), 0, 0.38, 0.09, 0, 0, 0, 0xffc63d),
      xformPickupGeom(new THREE.BoxGeometry(0.22, 0.14, 0.03), 0, 0.18, 0.085, 0, 0, 0, 0x24282e),
      xformPickupGeom(new THREE.TorusGeometry(0.5, 0.028, 6, 20), 0, 0.04, 0, Math.PI / 2, 0, 0, 0xffb833)
    ]);
    const radiologMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      emissive: 0x704208,
      emissiveIntensity: 0.48,
      roughness: 0.52,
      metalness: 0.38
    });

    // 4. Tactical Ammo Can Drop — single merged vertex-colored BufferGeometry
    const ammoGeom = mergePickupParts([
      xformPickupGeom(new THREE.BoxGeometry(0.48, 0.28, 0.28), 0, 0.18, 0, 0, 0, 0, 0x525e41),
      xformPickupGeom(new THREE.BoxGeometry(0.5, 0.06, 0.08), 0, 0.34, 0, 0, 0, 0, 0xe8b842),
      xformPickupGeom(new THREE.TorusGeometry(0.46, 0.026, 6, 20), 0, 0.04, 0, Math.PI / 2, 0, 0, 0xf2c22e)
    ]);
    const ammoMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      emissive: 0x4f3a08,
      emissiveIntensity: 0.32,
      roughness: 0.54,
      metalness: 0.42
    });

    // 5. Trauma Medkit Drop — single merged vertex-colored BufferGeometry
    const medkitGeom = mergePickupParts([
      xformPickupGeom(new THREE.BoxGeometry(0.44, 0.26, 0.34), 0, 0.18, 0, 0, 0, 0, 0xe2eaee),
      xformPickupGeom(new THREE.BoxGeometry(0.2, 0.024, 0.06), 0, 0.322, 0, 0, 0, 0, 0xe6362c),
      xformPickupGeom(new THREE.BoxGeometry(0.06, 0.024, 0.2), 0, 0.322, 0, 0, 0, 0, 0xe6362c),
      xformPickupGeom(new THREE.TorusGeometry(0.46, 0.026, 6, 20), 0, 0.04, 0, Math.PI / 2, 0, 0, 0x2ce67a)
    ]);
    const medkitMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      emissive: 0x164a2a,
      emissiveIntensity: 0.32,
      roughness: 0.48,
      metalness: 0.14
    });

    const makeInstanced = (kind: PickupKind, geom: THREE.BufferGeometry, mat: THREE.MeshStandardMaterial) => {
      const im = new THREE.InstancedMesh(geom, mat, MAX_PICKUP_INSTANCES_PER_KIND);
      im.name = `pickups_instanced_${kind}`;
      im.count = 0;
      im.visible = false;
      im.castShadow = false;
      im.receiveShadow = false;
      im.frustumCulled = false;
      this.scene.add(im);
      return im;
    };

    const instancedMeshes: Record<PickupKind, THREE.InstancedMesh> = {
      supply: makeInstanced('supply', supplyGeom, supplyMat),
      biodrive: makeInstanced('biodrive', biodriveGeom, biodriveMat),
      radiolog: makeInstanced('radiolog', radiologGeom, radiologMat),
      ammo: makeInstanced('ammo', ammoGeom, ammoMat),
      medkit: makeInstanced('medkit', medkitGeom, medkitMat)
    };

    const convoyPillarGeom = new THREE.CylinderGeometry(0.12, 0.52, 8.0, 12, 1, true);
    const convoyPillarMat = new THREE.MeshBasicMaterial({
      color: 0x32ff76,
      transparent: true,
      opacity: 0.32,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
      depthWrite: false
    });
    const convoyRingGeom = new THREE.RingGeometry(0.48, 0.56, 20);
    const convoyRingMat = new THREE.MeshBasicMaterial({
      color: 0x52e078,
      transparent: true,
      opacity: 0.48,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
      depthWrite: false
    });

    this.sharedAssets = {
      geometries: [
        supplyGeom,
        biodriveGeom,
        radiologGeom,
        ammoGeom,
        medkitGeom,
        convoyPillarGeom,
        convoyRingGeom
      ],
      materials: [
        supplyMat,
        biodriveMat,
        radiologMat,
        ammoMat,
        medkitMat,
        convoyPillarMat,
        convoyRingMat
      ],
      instancedMeshes,
      convoyPillarGeom,
      convoyPillarMat,
      convoyRingGeom,
      convoyRingMat
    };

    return this.sharedAssets;
  }

  private setConvoyBeaconVisible(visible: boolean, pos?: THREE.Vector3): void {
    if (!visible) {
      if (this.convoyBeaconGroup) {
        this.convoyBeaconGroup.visible = false;
      }
      return;
    }

    const a = this.getOrCreateSharedAssets();
    if (!this.convoyBeaconGroup) {
      const g = new THREE.Group();
      const pillar = new THREE.Mesh(a.convoyPillarGeom, a.convoyPillarMat);
      pillar.position.y = 4.0;
      pillar.castShadow = false;
      pillar.receiveShadow = false;
      const ring = new THREE.Mesh(a.convoyRingGeom, a.convoyRingMat);
      ring.rotation.x = -Math.PI / 2;
      ring.scale.setScalar(2.6);
      ring.position.y = 0.08;
      ring.castShadow = false;
      ring.receiveShadow = false;
      g.add(pillar, ring);
      this.scene.add(g);
      this.convoyBeaconGroup = g;
    }

    if (pos) {
      this.convoyBeaconGroup.position.set(pos.x, pos.y, pos.z);
    }
    this.convoyBeaconGroup.visible = true;
  }

  private syncPickupInstances(timeSec: number): void {
    if (!this.sharedAssets) return;

    this._pickupCounts.supply = 0;
    this._pickupCounts.biodrive = 0;
    this._pickupCounts.radiolog = 0;
    this._pickupCounts.ammo = 0;
    this._pickupCounts.medkit = 0;

    for (let i = 0; i < this.pickups.length; i++) {
      const p = this.pickups[i];
      if (p.collected) continue;
      const slot = this._pickupCounts[p.kind];
      if (slot >= MAX_PICKUP_INSTANCES_PER_KIND) continue;

      const bobY = p.baseY + 0.55 + Math.sin(timeSec * 3.0 + p.phase) * 0.14;
      this._pickupPos.set(p.pos.x, bobY, p.pos.z);
      this._pickupEuler.set(0, timeSec * 1.8 + p.phase * 0.35, 0);
      this._pickupQuat.setFromEuler(this._pickupEuler);
      this._pickupMat.compose(this._pickupPos, this._pickupQuat, this._pickupScale);

      this.sharedAssets.instancedMeshes[p.kind].setMatrixAt(slot, this._pickupMat);
      this._pickupCounts[p.kind] = slot + 1;
    }

    for (let k = 0; k < PICKUP_KINDS.length; k++) {
      const kind = PICKUP_KINDS[k];
      const count = this._pickupCounts[kind];
      const inst = this.sharedAssets.instancedMeshes[kind];
      inst.count = count;
      inst.visible = count > 0;
      if (count > 0) {
        inst.instanceMatrix.needsUpdate = true;
      }
    }
  }

  private createPickup(
    kind: PickupKind,
    pos: THREE.Vector3,
    id: string,
    logIndex?: number
  ): PickupEntity {
    this.getOrCreateSharedAssets();
    const baseY = this.arena.getGroundHeight(pos.x, pos.z);
    const entity: PickupEntity = {
      id,
      kind,
      pos: new THREE.Vector3(pos.x, baseY, pos.z),
      baseY,
      collected: false,
      logIndex,
      phase: this.pickups.length * 0.9
    };
    this.pickups.push(entity);
    this.syncPickupInstances(this.elapsedSec);
    return entity;
  }

  private clearPickups(): void {
    this.pickups.length = 0;
    if (this.sharedAssets) {
      for (let k = 0; k < PICKUP_KINDS.length; k++) {
        const inst = this.sharedAssets.instancedMeshes[PICKUP_KINDS[k]];
        inst.count = 0;
        inst.visible = false;
      }
    }
  }

  /**
   * Cancels all pending radio timers, clears batched InstancedMesh pickups, and explicitly disposes all
   * shared pickup geometries & materials so arena swaps and restarts leak zero VRAM.
   */
  public dispose(): void {
    this.clearPendingTimeouts();
    this.clearPickups();
    if (this.convoyBeaconGroup) {
      this.scene.remove(this.convoyBeaconGroup);
      this.convoyBeaconGroup.clear();
      this.convoyBeaconGroup = null;
    }
    if (this.sharedAssets) {
      for (let k = 0; k < PICKUP_KINDS.length; k++) {
        const inst = this.sharedAssets.instancedMeshes[PICKUP_KINDS[k]];
        this.scene.remove(inst);
        inst.dispose();
      }
      for (let i = 0; i < this.sharedAssets.geometries.length; i++) {
        this.sharedAssets.geometries[i].dispose();
      }
      for (let i = 0; i < this.sharedAssets.materials.length; i++) {
        this.sharedAssets.materials[i].dispose();
      }
      this.sharedAssets = null;
    }
  }
}
