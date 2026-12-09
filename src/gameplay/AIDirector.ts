import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import storyData from '../data/storyModules.json';
import type { HumanClassId, ZombieCategoryId } from '../config/enemies';
import { WEAPONS } from '../config/weapons';
import type { AudioManager } from '../engine/AudioManager';
import type { VFXPool } from '../engine/ObjectPool';
import type {
  ArenaData,
  ArenaId,
  ArenaTerminal,
  ArenaZone,
  GameModeId
} from '../world/ArenaTypes';
import type { FactionMatrix } from './FactionMatrix';
import type { HumanSquadManager } from './HumanSquadAI';
import type { PlayerController } from './PlayerController';
import type { ZombieAgent, ZombieManager } from './ZombieAI';

export type { GameModeId } from '../world/ArenaTypes';

export type StoryModuleKey = keyof typeof storyData.modules;

export type BranchingEndingId = 'cold_escape' | 'broadcast_truth' | 'scorched_earth';

export type PickupKind = 'supply' | 'biodrive' | 'radiolog' | 'ammo' | 'medkit';

export interface InteractablePrompt {
  id: string;
  label: string;
  kind: 'terminal' | 'gate';
  distance: number;
}

export interface ActiveWaypoint {
  x: number;
  y: number;
  z: number;
  label: string;
  kind: 'terminal' | 'drive' | 'gate' | 'lz' | 'boss';
  color: string;
}

type StoryVoiceRole = 'player_male' | 'player_female' | 'aegis' | 'overwatch' | 'soldier';

type VoiceAudioBridge = Omit<AudioManager, 'speakVoiceLine'> & {
  speakVoiceLine?: (
    text: string,
    voiceRole: StoryVoiceRole,
    interrupt?: boolean,
    clipId?: string
  ) => void;
  stopVoice?: () => void;
  playRadioChirp?: (style?: 'comms' | 'aegis' | 'overwatch') => void;
};

type PlayerAmmoBridge = PlayerController & {
  grantAmmoPack?: (fraction?: number, showToast?: boolean, toastLabel?: string) => void;
  topUpAmmoToMin?: (minRatio: number) => void;
  isLowAmmo?: boolean;
};

function normalizeSurvivorClipPrefix(survivorId: string): 'marcus' | 'elena' | 'leo' | 'talia' | 'jax' {
  const lower = survivorId.toLowerCase();
  if (lower === 'elena' || lower === 'leo' || lower === 'talia' || lower === 'jax') {
    return lower;
  }
  return 'marcus';
}

function sanitizeRadioForSpeech(raw: string): string {
  return raw
    .replace(/^\[[^\]]+\]\s*/g, '')
    .replace(/→/g, ' to ')
    .replace(/\/\//g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function resolveRadioVoiceRole(sender: string, activeSurvivorId: string): StoryVoiceRole {
  const upper = sender.toUpperCase();
  if (
    upper.includes('AEGIS') ||
    upper.includes('INTERCOM') ||
    upper.includes('BIO-SCANNER') ||
    upper.includes('WARD 5 SYSTEM') ||
    upper.includes('POWER GRID') ||
    upper.includes('BIO-HAZARD')
  ) {
    return 'aegis';
  }
  if (
    upper.includes('PURGE') ||
    upper.includes('SWEEP') ||
    upper.includes('VANCE') ||
    upper.includes('WARDEN')
  ) {
    return 'soldier';
  }
  if (
    upper.includes('VOSS') ||
    upper.includes('EVAC') ||
    upper.includes('MEDEVAC') ||
    upper.includes('PILOT') ||
    upper.includes('CIVILIAN') ||
    upper.includes('TRANSIT') ||
    upper.includes('RADIO') ||
    upper.includes('DIRECTOR') ||
    upper.includes('BIO-DRIVE') ||
    upper.includes('COMMS')
  ) {
    return 'overwatch';
  }
  if (upper.includes('ELENA') || upper.includes('SENTRY') || upper.includes('TALIA') || upper.includes('DOC')) {
    return 'player_female';
  }
  if (
    upper.includes('MARCUS') ||
    upper.includes('ZERO') ||
    upper.includes('LEO') ||
    upper.includes('GHOST') ||
    upper.includes('JAX') ||
    upper.includes('RHINO')
  ) {
    return 'player_male';
  }
  return activeSurvivorId === 'elena' || activeSurvivorId === 'talia' ? 'player_female' : 'player_male';
}

function resolveChirpStyle(role: StoryVoiceRole): 'comms' | 'aegis' | 'overwatch' | null {
  if (role === 'aegis') return 'aegis';
  if (role === 'overwatch') return 'overwatch';
  if (role === 'soldier') return 'comms';
  return null;
}

interface CampaignChapterData {
  chapter: number;
  arenaId: ArenaId;
  eyebrow: string;
  title: string;
  subtitle: string;
  nextArenaId: ArenaId | null;
  stages: {
    stage1Title: string;
    stage1Detail: string;
    stage2Title: string;
    stage2Detail: string;
    stage3Title: string;
    stage3Detail: string;
  };
  transitionTitle: string;
  transitionSubtitle: string;
  transitionRadio: string;
}

interface CharacterNarrativeData {
  displayName: string;
  callsign: string;
  chapterIntros: Record<string, string>;
  midChapterBeats: Record<string, string>;
  epilogues: Record<string, string>;
}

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
  /** True for permanent Armory Ammo Resupply Crates that restock automatically on simulation time. */
  isArmoryCrate?: boolean;
  /** Remaining simulation-time seconds until an Armory Ammo Crate restocks (pauses cleanly when paused). */
  respawnTimer?: number;
  /** True for transient combat loot dropped by defeated enemies (recycled in-place at pool cap). */
  isEnemyDrop?: boolean;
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
  chapter: 1 | 2 | 3;
  chapterTitle: string;
  currentZoneName: string;
  currentZoneSubtitle: string;
  transitGateUnlocked: boolean;
  terminalsActivated: number;
  terminalsTotal: number;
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
  (storyData as { extractionDurationSec?: number }).extractionDurationSec ?? 45;
const STORY_FINALE_EXTRACTION_DURATION_SEC = 45;
const BLACKOUT_EXTRACTION_DURATION_SEC = 45;
const UPLINK_DURATION_SEC =
  (storyData as { uplinkDurationSec?: number }).uplinkDurationSec ?? 35;
const MAX_RADIO_ARCHIVE = 40;
const ARMORY_CRATE_RESPAWN_SEC = 25.0;
const MAX_ACTIVE_ENEMY_AMMO_DROPS = 22;
const MAX_ACTIVE_ENEMY_MEDKIT_DROPS = 12;
// Strict Dual-Boss Extraction / Ending Climax minion caps (8Z + 4H + Specimen-0 + Commander Vance = 14 actors max -> <= 100 DC!)
const MAX_ACTIVE_ZOMBIES_CLIMAX = 8;
const MAX_ACTIVE_HUMANS_CLIMAX = 4;

/**
 * Adaptive Halo-Campaign + Arcade AI Director orchestrating:
 * - Finite 3-Chapter Halo-style Story Campaign (Chapter 1 Ward 5 -> Chapter 2 Sector 7 -> Chapter 3 Sektor-9)
 * - Dedicated Arcade Modes (Endless Siege, Crossfire Warzone + Free-Roam Transit, Blackout Containment, Scavenge & Extraction)
 * - Live zero-alloc 3D Objective Waypoints (`getActiveWaypoint`) & Milestone Banners (`onMilestoneBanner`)
 * - Interactive world Terminals, Breakers, Signal Jammers, Relays, Helipad Extraction Flare, and Illuminated East Transit Gates
 * - Guaranteed Purge Corps ammo drops, adaptive Infected drops, 25s respawning Armory Ammo Crates & Edge Neural TTS voice cues.
 */
export class AIDirector {
  public mode: GameModeId = 'story_campaign';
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

  public activeChapter: 1 | 2 | 3 = 1;
  public activeSurvivorId = 'marcus';
  public currentZone: ArenaZone | null = null;

  public pickups: PickupEntity[] = [];
  public view: DirectorStateView;

  private scene: THREE.Scene;
  private arena: ArenaData;
  private zombies: ZombieManager;
  private humans: HumanSquadManager;
  private factions: FactionMatrix;
  private audio: VoiceAudioBridge;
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
  private enemyDropCounter = 0;
  private readonly lootDroppedIds = new Set<string>();

  // Multi-chapter finite Halo campaign, transit gate & personalized narrative state
  private storyStage2Spawned = false;
  private storyStage3Spawned = false;
  private survivorStakesQueued = false;
  private survivorStakesPlayed = false;
  private lastPlayerRef: PlayerController | null = null;
  private midChapterBeatPlayed = false;
  private transitRequested = false;
  private transitCooldown = 2.0;
  private endingCutscenePlaying = false;

  // Story Chapter 3 Finale Boss Climax state
  private finaleSpecimenSpawned = false;
  private finaleWardenSpawned = false;
  private finaleSpecimenKilled = false;
  private finaleWardenKilled = false;
  private finaleBossesEliminated = false;
  private finaleCountdownBannerFired = false;

  // Scorched Earth boss-elimination state
  private scorchedSpecimenSpawned = false;
  private scorchedWardenSpawned = false;
  private scorchedRetryTimer = 0;

  // Zero-allocation scratch vectors, interactable prompt, active 3D waypoint & InstancedMesh pickup transform buffers
  private readonly _spawnPos = new THREE.Vector3();
  private readonly _dropPos = new THREE.Vector3();
  private readonly _flareOrigin = new THREE.Vector3();
  private readonly _flareVel = new THREE.Vector3();
  private readonly _convoyDropOffset = new THREE.Vector3();
  private readonly _pickupMat = new THREE.Matrix4();
  private readonly _pickupPos = new THREE.Vector3();
  private readonly _pickupEuler = new THREE.Euler();
  private readonly _pickupQuat = new THREE.Quaternion();
  private readonly _pickupScale = new THREE.Vector3(1, 1, 1);
  private readonly _nearbyPrompt: InteractablePrompt = {
    id: '',
    label: '',
    kind: 'terminal',
    distance: 0
  };
  private readonly _activeWaypoint: ActiveWaypoint = {
    x: 0,
    y: 0,
    z: 0,
    label: '',
    kind: 'terminal',
    color: '#38bdf8'
  };
  private readonly _pickupCounts: Record<PickupKind, number> = {
    supply: 0,
    biodrive: 0,
    radiolog: 0,
    ammo: 0,
    medkit: 0
  };

  public onRadioMessage: ((msg: string, sender?: string) => void) | null = null;
  public onMilestoneBanner: ((eyebrow: string, title: string, accent?: string) => void) | null = null;
  public onZoneChange?: (zone: ArenaZone) => void;
  public onRequestChapterTransit?: (
    nextArenaId: ArenaId,
    nextChapter: 1 | 2 | 3,
    preserveStats: boolean
  ) => void;
  public onPlayEndingCutscene?: (endingTitle: string, epilogue: string) => void;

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
    this.audio = audio as unknown as VoiceAudioBridge;
    this.vfx = vfx;

    this.activeChapter = this.chapterForArena(arena.id);
    this.view = this.createInitialView('story_campaign');

    this.zombies.onZombieKilled = (spec, killerFaction) => {
      if (killerFaction === 'PLAYER_IMMUNE') {
        this.view.score += spec.scoreValue;
      } else {
        this.view.score += Math.round(spec.scoreValue * 0.35); // Crossfire tactical assist bonus!
      }
      if (spec.id === 'specimen0' && this.view.extractionActive) {
        this.finaleSpecimenKilled = true;
      }
      this.processNewlyDeadZombies();
    };
    this.humans.onHumanKilled = (spec, killerFaction) => {
      if (killerFaction === 'PLAYER_IMMUNE') {
        this.view.score += spec.scoreValue;
      } else {
        this.view.score += Math.round(spec.scoreValue * 0.35);
      }
      if (spec.id === 'warden' && this.view.extractionActive) {
        this.finaleWardenKilled = true;
      }
      this.processNewlyDeadHumans();
    };
    this.zombies.onBossPhase2 = (bossPos) => {
      if (this.finaleBossesEliminated || this.view.endingChoicesAvailable || this.view.victory) return;
      const climax = this.isClimaxActive();
      const summonCount = this.isStoryCampaignMode() ? 0 : climax ? 2 : 4;
      this.emitRadio(
        summonCount > 0
          ? `[AEGIS INTERCOM] SPECIMEN-0 PHASE 2 — DORSAL WEAK POINTS EXPOSED! ${summonCount} RABID SPRINTERS INBOUND!`
          : `[AEGIS INTERCOM] SPECIMEN-0 PHASE 2 — DORSAL WEAK POINTS EXPOSED! AIM FOR THE GLOWING SPINE!`,
        'AEGIS INTERCOM',
        true
      );
      if (summonCount <= 0) return;
      if (climax) {
        this.enforceClimaxMinionCaps(bossPos, MAX_ACTIVE_ZOMBIES_CLIMAX - summonCount, MAX_ACTIVE_HUMANS_CLIMAX);
      }
      let nonBossZ = this.countNonBossZombies();
      for (let i = 0; i < summonCount; i++) {
        if (this.zombies.activeCount + i >= 18) break;
        if (climax && nonBossZ >= MAX_ACTIVE_ZOMBIES_CLIMAX) break;
        nonBossZ++;
        const ang = (i / summonCount) * Math.PI * 2;
        const sx = this.clampX(bossPos.x + Math.cos(ang) * 4.5);
        const sz = this.clampZ(bossPos.z + Math.sin(ang) * 4.5);
        const sy = this.arena.getGroundHeight(sx, sz);
        void this.zombies.spawn('sprinter', new THREE.Vector3(sx, sy, sz), true);
      }
    };

    // Wire Commander Vance ("The Warden") 70% / 35% HP tactical reinforcement & smoke alert!
    this.humans.onWardenReinforcements = (pos, stageLabel) => {
      if (this.finaleBossesEliminated || this.view.endingChoicesAvailable || this.view.victory) return;
      this.emitRadio(
        `[PURGE RADIO · VANCE] Smoke deployed at ${stageLabel} armor — hold your fire lanes and terminate!`,
        'COMMANDER VANCE',
        true,
        false,
        'warden_reinforce'
      );
      this.vfx.spawnShockwaveRing(pos, 7.5, 0xffaa28, 0.55);
      this.factions.emitSound(pos, 42, 1.4, 'PURGE_CORPS', false);
      // In Story Campaign finale, honor guard is strictly finite — no infinite reinforcement refills!
      if (this.isStoryCampaignMode()) return;
      const climax = this.isClimaxActive();
      const maxHMinions = climax ? MAX_ACTIVE_HUMANS_CLIMAX : 6;
      const nonBossH = this.countNonBossHumans();
      if (this.humans.activeCount <= 2 && nonBossH + 2 <= maxHMinions) {
        const backupPos = this.pickSafeHumanSpawn(0, 4).clone();
        void this.humans.spawn('trooper', backupPos, false);
        const backupPos2 = this.pickSafeHumanSpawn(1, 4).clone();
        void this.humans.spawn('breacher', backupPos2, false);
      }
    };
  }

  private chapterForArena(id: ArenaId): 1 | 2 | 3 {
    if (id === 'ward5') return 1;
    if (id === 'sector7') return 2;
    return 3;
  }

  private isStoryCampaignMode(): boolean {
    return this.mode === 'story_campaign' || this.mode === 'story_escape';
  }

  private getChapterData(chapter: 1 | 2 | 3): CampaignChapterData | undefined {
    const list = (storyData as unknown as { campaignChapters?: CampaignChapterData[] }).campaignChapters;
    return list?.find((c) => c.chapter === chapter) ?? list?.[0];
  }

  private getCharacterNarrative(survivorId = this.activeSurvivorId): CharacterNarrativeData | undefined {
    const map = (storyData as unknown as { characterNarratives?: Record<string, CharacterNarrativeData> })
      .characterNarratives;
    return map?.[survivorId] ?? map?.marcus;
  }

  private createInitialView(mode: GameModeId): DirectorStateView {
    const ch = this.chapterForArena(this.arena.id);
    const chData = this.getChapterData(ch);
    const termCount = this.arena.terminals?.length ?? 0;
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
      storyAct: ch,
      chapter: ch,
      chapterTitle: chData?.title ?? this.arena.name,
      currentZoneName: '',
      currentZoneSubtitle: '',
      transitGateUnlocked: Boolean(this.arena.transitGate?.unlocked),
      terminalsActivated: 0,
      terminalsTotal: termCount,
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
    this.currentZone = null;
    this.view.arenaId = arena.id;
    this.view.arenaName = arena.name;
    this.view.helipadPos.copy(arena.helipadCenter);
    this.view.terminalsTotal = arena.terminals?.length ?? 0;
    this.view.terminalsActivated = 0;
    this.view.transitGateUnlocked = Boolean(arena.transitGate?.unlocked);
  }

  /**
   * Marks victory complete after an ending flyout cutscene finishes (`onPlayEndingCutscene` -> `CinematicDirector.playEndingFlyout`).
   */
  public completeEndingCutscene(): void {
    this.endingCutscenePlaying = false;
    this.view.victory = true;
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
    const survivorAtSchedule = this.activeSurvivorId;
    const id = window.setTimeout(() => {
      const idx = this.pendingTimeouts.indexOf(id);
      if (idx >= 0) this.pendingTimeouts.splice(idx, 1);
      if (gen !== this.runGeneration || survivorAtSchedule !== this.activeSurvivorId) return;
      fn();
    }, delayMs);
    this.pendingTimeouts.push(id);
  }

  public clearAllTimers(): void {
    for (let i = 0; i < this.pendingTimeouts.length; i++) {
      window.clearTimeout(this.pendingTimeouts[i]);
    }
    this.pendingTimeouts.length = 0;
  }

  private clearPendingTimeouts(): void {
    this.clearAllTimers();
  }

  private fireMilestoneBanner(eyebrow: string, title: string, accent = '#38bdf8'): void {
    this.onMilestoneBanner?.(eyebrow, title, accent);
  }

  private emitRadio(
    rawMsg: string,
    explicitSender?: string,
    speak = true,
    interrupt = false,
    clipId?: string
  ): void {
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

    const voiceRole = resolveRadioVoiceRole(sender, this.activeSurvivorId);
    if (speak) {
      const cleanSpeech = sanitizeRadioForSpeech(rawMsg);
      if (cleanSpeech) {
        if (typeof this.audio.speakVoiceLine === 'function') {
          this.audio.speakVoiceLine(cleanSpeech, voiceRole, interrupt, clipId);
        } else {
          const chirp = resolveChirpStyle(voiceRole);
          if (chirp) this.audio.playRadioChirp?.(chirp);
        }
      }
    } else {
      const chirp = resolveChirpStyle(voiceRole);
      if (chirp) this.audio.playRadioChirp?.(chirp);
    }
  }

  private isPlayerLowAmmo(player: PlayerController | null): boolean {
    if (!player) return false;
    const bridge = player as PlayerAmmoBridge;
    if (typeof bridge.isLowAmmo === 'boolean') {
      return bridge.isLowAmmo;
    }
    const w = player.weapons[player.activeSlot];
    const spec = w ? WEAPONS[w.id] : undefined;
    if (!w || !spec) return false;
    const totalMax = spec.magSize + spec.maxReserve;
    return totalMax > 0 && w.mag + w.reserve < totalMax * 0.25;
  }

  private topUpPlayerAmmo(minRatio = 0.75): void {
    const p = this.lastPlayerRef as PlayerAmmoBridge | null;
    if (!p) return;
    if (typeof p.topUpAmmoToMin === 'function') {
      p.topUpAmmoToMin(minRatio);
      return;
    }
    for (let i = 0; i < p.weapons.length; i++) {
      const w = p.weapons[i];
      const spec = WEAPONS[w.id];
      if (!spec) continue;
      const minRes = Math.ceil(spec.maxReserve * minRatio);
      if (w.reserve < minRes) w.reserve = minRes;
      if (w.mag < spec.magSize) w.mag = spec.magSize;
    }
  }

  /**
   * Spawns a glowing enemy drop ('ammo' or 'medkit') inside our existing 5 InstancedMeshes (0 extra DC!),
   * reusing collected drop slots or recycling the oldest active drop when at pool cap.
   */
  private spawnEnemyDrop(kind: 'ammo' | 'medkit', worldPos: THREE.Vector3): void {
    this.getOrCreateSharedAssets();
    const x = this.clampX(worldPos.x);
    const z = this.clampZ(worldPos.z);
    const baseY = this.arena.getGroundHeight(x, z);
    const maxActive = kind === 'ammo' ? MAX_ACTIVE_ENEMY_AMMO_DROPS : MAX_ACTIVE_ENEMY_MEDKIT_DROPS;

    // 1. Prefer reusing an already-collected enemy drop slot in-place (zero heap growth!)
    let recycleSlot: PickupEntity | null = null;
    let oldestActiveSlot: PickupEntity | null = null;
    let activeCount = 0;
    for (let i = 0; i < this.pickups.length; i++) {
      const p = this.pickups[i];
      if (!p.isEnemyDrop || p.kind !== kind) continue;
      if (p.collected) {
        if (!recycleSlot) recycleSlot = p;
      } else {
        activeCount++;
        if (!oldestActiveSlot) oldestActiveSlot = p;
      }
    }

    const target = recycleSlot ?? (activeCount >= maxActive ? oldestActiveSlot : null);
    if (target) {
      target.pos.set(x, baseY, z);
      target.baseY = baseY;
      target.collected = false;
      target.phase = (++this.enemyDropCounter) * 0.75;
    } else {
      this._dropPos.set(x, baseY, z);
      const ent = this.createPickup(kind, this._dropPos, `enemy_drop_${kind}_${++this.enemyDropCounter}`);
      ent.isEnemyDrop = true;
    }
    this.syncPickupInstances(this.elapsedSec);
  }

  /**
   * 100% of killed Purge Corps soldiers drop a glowing yellow AMMO PACK at their exact death spot
   * (Commander Vance also drops a bonus Trauma Medkit!).
   */
  private processNewlyDeadHumans(): void {
    const list = this.humans.agents;
    for (let i = 0; i < list.length; i++) {
      const a = list[i];
      if (a.alive || a.deathTimer <= 0 || this.lootDroppedIds.has(a.id)) continue;
      this.lootDroppedIds.add(a.id);
      this.spawnEnemyDrop('ammo', a.position);
      if (a.spec.isBoss) {
        this._dropPos.set(a.position.x + 0.95, a.position.y, a.position.z);
        this.spawnEnemyDrop('medkit', this._dropPos);
      }
    }
  }

  /**
   * Infected drop rules:
   * - 100% for Armored Brutes, Bio-Spitters, and Specimen-0 (Boss drops BOTH Ammo + Medkit!)
   * - 85% for standard Infected whenever player is low on ammo (35% otherwise)
   */
  private processNewlyDeadZombies(): void {
    const list = this.zombies.agents;
    const player = this.lastPlayerRef;
    const lowAmmo = this.isPlayerLowAmmo(player);
    const lowHp = Boolean(player && player.hp < player.maxHp * 0.6);

    for (let i = 0; i < list.length; i++) {
      const a = list[i];
      if (a.alive || a.deathTimer <= 0 || this.lootDroppedIds.has(a.id)) continue;
      this.lootDroppedIds.add(a.id);

      if (a.spec.isBoss) {
        this.spawnEnemyDrop('ammo', a.position);
        this._dropPos.set(a.position.x + 1.0, a.position.y, a.position.z);
        this.spawnEnemyDrop('medkit', this._dropPos);
        continue;
      }

      const isPriority = a.spec.id === 'brute' || a.spec.id === 'spitter';
      const dropChance = isPriority ? 1.0 : lowAmmo ? 0.85 : 0.35;
      if (Math.random() <= dropChance) {
        const dropKind: 'ammo' | 'medkit' = lowAmmo
          ? Math.random() < 0.88
            ? 'ammo'
            : 'medkit'
          : lowHp
          ? Math.random() < 0.55
            ? 'medkit'
            : 'ammo'
          : Math.random() < 0.72
          ? 'ammo'
          : 'medkit';
        this.spawnEnemyDrop(dropKind, a.position);
      }
    }
  }

  /**
   * Spawns 2 permanent glowing Armory Ammo Resupply Crates (near Player Spawn Annex & Central Hub)
   * on EVERY arena and EVERY mode; each restocks automatically 25s after pickup in simulation time.
   */
  private spawnArenaArmoryCrates(): void {
    let coords: Array<[number, number]>;
    if (this.arena.id === 'ward5') {
      coords = [
        [-37.5, 2.5], // West Observation Annex right ahead of spawn
        [-2.0, 7.2]   // Central Glass Nurse Station hub south corridor
      ];
    } else if (this.arena.id === 'sector7') {
      coords = [
        [-39.0, -4.5], // West Annex Staging beside entry
        [1.5, 1.0]     // Central Switchyard main EVAC lane
      ];
    } else if (this.arena.id === 'sektor9') {
      coords = [
        [-50.5, 3.5], // West Loading Bay right ahead of spawn
        [-5.0, 0.0]   // Central Turbine Hall directly under overhead crane
      ];
    } else {
      coords = [
        [this.clampX(this.arena.playerSpawn.x + 3.5), this.clampZ(this.arena.playerSpawn.z + 2.5)],
        [0, 0]
      ];
    }

    for (let i = 0; i < coords.length; i++) {
      const [ax, az] = coords[i];
      this._dropPos.set(ax, this.arena.getGroundHeight(ax, az), az);
      const crate = this.createPickup('ammo', this._dropPos, `armory_crate_${i}`);
      crate.isArmoryCrate = true;
      crate.respawnTimer = 0;
    }
  }

  public reset(): void {
    this.runGeneration++;
    this.waveSpawning = false;
    this.clearAllTimers();
    this.audio.stopVoice?.();
    this.clearPickups();
    this.lootDroppedIds.clear();
    this.setConvoyBeaconVisible(false);
    this.convoySprinters.length = 0;
    this.convoySprintersSpawned = false;
    this.convoyEventTriggered = false;
    this.convoyPulseTimer = 0;
    this.bossSpawned = false;
    this.wardenSpawned = false;
    this.storyStage2Spawned = false;
    this.storyStage3Spawned = false;
    this.survivorStakesQueued = false;
    this.survivorStakesPlayed = false;
    this.finaleSpecimenSpawned = false;
    this.finaleWardenSpawned = false;
    this.finaleSpecimenKilled = false;
    this.finaleWardenKilled = false;
    this.finaleBossesEliminated = false;
    this.finaleCountdownBannerFired = false;
    this.scorchedSpecimenSpawned = false;
    this.scorchedWardenSpawned = false;
    this.scorchedRetryTimer = 0;
    this.midChapterBeatPlayed = false;
    this.transitRequested = false;
    this.transitCooldown = 2.0;
    this.endingCutscenePlaying = false;
    this.currentZone = null;
    this.activeRadioTimer = 0;
    if (this.view) {
      this.view.activeRadioMessage = null;
    }
    this.spawnTimer = 0.8;
    this.phaseTimer = 0;
    this.elapsedSec = 0;
  }

  private resetArenaInteractables(unlockTransitGate: boolean): void {
    if (this.arena.terminals) {
      for (let i = 0; i < this.arena.terminals.length; i++) {
        this.arena.terminals[i].setActivated(false);
      }
    }
    this.arena.transitGate?.setUnlocked(unlockTransitGate);
    this.view.terminalsActivated = 0;
    this.view.terminalsTotal = this.arena.terminals?.length ?? 0;
    this.view.transitGateUnlocked = unlockTransitGate;
  }

  private getTerminalById(id: string): ArenaTerminal | null {
    const list = this.arena.terminals;
    if (!list) return null;
    for (let i = 0; i < list.length; i++) {
      if (list[i].id === id) return list[i];
    }
    return null;
  }

  private isTerminalActivated(id: string): boolean {
    const t = this.getTerminalById(id);
    return t ? t.activated : false;
  }

  private countActivatedTerminals(): number {
    const list = this.arena.terminals;
    if (!list) return 0;
    let c = 0;
    for (let i = 0; i < list.length; i++) {
      if (list[i].activated) c++;
    }
    return c;
  }

  private formatTerminalAction(term: ArenaTerminal): string {
    const verb =
      term.kind === 'breaker'
        ? 'FLIP'
        : term.kind === 'jammer'
        ? 'DISABLE'
        : term.kind === 'relay'
        ? 'SABOTAGE'
        : 'HACK';
    return `${verb} ${term.label.toUpperCase()}`;
  }

  private getShortTerminalWaypointLabel(term: ArenaTerminal): string {
    switch (term.id) {
      case 'ward5_nurse_terminal':
        return 'HACK NURSE CONSOLE';
      case 'ward5_morgue_breaker':
      case 'ward5_triage_breaker':
        return 'FLIP POWER BREAKER';
      case 's7_scanner_relay':
        return 'SABOTAGE SCANNER RELAY';
      case 's9_jammer_north':
        return 'DISABLE NORTH JAMMER';
      case 's9_jammer_south':
        return 'DISABLE SOUTH JAMMER';
      default:
        return this.formatTerminalAction(term);
    }
  }

  private setActiveWaypoint(
    x: number,
    y: number,
    z: number,
    label: string,
    kind: ActiveWaypoint['kind'],
    color: string
  ): ActiveWaypoint {
    this._activeWaypoint.x = x;
    this._activeWaypoint.y = y;
    this._activeWaypoint.z = z;
    this._activeWaypoint.label = label;
    this._activeWaypoint.kind = kind;
    this._activeWaypoint.color = color;
    return this._activeWaypoint;
  }

  private findNearestUncollectedBioDrive(playerPos: THREE.Vector3): PickupEntity | null {
    let best: PickupEntity | null = null;
    let bestDistSq = Infinity;
    for (let i = 0; i < this.pickups.length; i++) {
      const p = this.pickups[i];
      if (p.collected || p.kind !== 'biodrive') continue;
      const dx = p.pos.x - playerPos.x;
      const dz = p.pos.z - playerPos.z;
      const dSq = dx * dx + dz * dz;
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        best = p;
      }
    }
    return best;
  }

  private findNearestAliveBossWaypoint(playerPos: THREE.Vector3): ActiveWaypoint | null {
    let bestDistSq = Infinity;
    let bx = 0;
    let by = 0;
    let bz = 0;
    let label = '';

    for (let i = 0; i < this.zombies.agents.length; i++) {
      const z = this.zombies.agents[i];
      if (!z.alive || z.spec.id !== 'specimen0') continue;
      const dx = z.position.x - playerPos.x;
      const dz = z.position.z - playerPos.z;
      const dSq = dx * dx + dz * dz;
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        bx = z.position.x;
        by = z.position.y + 1.4;
        bz = z.position.z;
        label = 'ELIMINATE SPECIMEN-0';
      }
    }
    for (let i = 0; i < this.humans.agents.length; i++) {
      const h = this.humans.agents[i];
      if (!h.alive || h.spec.id !== 'warden') continue;
      const dx = h.position.x - playerPos.x;
      const dz = h.position.z - playerPos.z;
      const dSq = dx * dx + dz * dz;
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        bx = h.position.x;
        by = h.position.y + 1.4;
        bz = h.position.z;
        label = 'ELIMINATE WARDEN';
      }
    }

    return label ? this.setActiveWaypoint(bx, by, bz, label, 'boss', '#ef4444') : null;
  }

  /**
   * Zero-allocation live 3D Halo Objective Waypoint target `(x, y + 1.4, z)` for on-screen diamond HUD.
   * Always resolves the exact active primary objective (terminal, bio-drive, unlocked next-level gate, LZ, or boss).
   */
  public getActiveWaypoint(playerPos: THREE.Vector3): ActiveWaypoint | null {
    if (this.view.victory || this.endingCutscenePlaying) return null;

    // 1. Scorched Earth — track remaining Apex Boss directly!
    if (this.view.activeEndingMode === 'scorched_earth') {
      return this.findNearestAliveBossWaypoint(playerPos);
    }

    // 2. Broadcast the Truth — hold Uplink Helipad LZ
    if (this.view.activeEndingMode === 'broadcast_truth' && this.view.uplinkActive) {
      const hc = this.arena.helipadCenter;
      return this.setActiveWaypoint(hc.x, hc.y + 1.4, hc.z, 'DEFEND UPLINK LZ', 'lz', '#38bdf8');
    }

    // 3. Active Extraction Climax (Story Ch3 Finale / Blackout Medevac / Scavenge LZ)
    if (this.view.extractionActive) {
      const hc = this.arena.helipadCenter;
      if (this.view.extractionTimer <= 0) {
        return this.setActiveWaypoint(hc.x, hc.y + 1.4, hc.z, 'BOARD EVAC-09', 'lz', '#34d399');
      }
      return this.setActiveWaypoint(hc.x, hc.y + 1.4, hc.z, 'DEFEND HELIPAD LZ', 'lz', '#f59e0b');
    }

    // 4. Ready to ignite Extraction Flare at Helipad LZ
    if (this.isReadyForExtractionClimax()) {
      const hc = this.arena.helipadCenter;
      return this.setActiveWaypoint(hc.x, hc.y + 1.4, hc.z, 'IGNITE FLARE', 'lz', '#34d399');
    }

    // 5. Story Campaign (Finite 3-Chapter Halo Mission Progression)
    if (this.isStoryCampaignMode()) {
      const ch = this.activeChapter;
      const gate = this.arena.transitGate;

      if (ch === 1) {
        if (gate && gate.unlocked) {
          return this.setActiveWaypoint(
            gate.position.x,
            gate.position.y + 1.4,
            gate.position.z,
            'NEXT LEVEL: SECTOR 7',
            'gate',
            '#34d399'
          );
        }
        const nurse = this.getTerminalById('ward5_nurse_terminal');
        if (nurse && !nurse.activated) {
          return this.setActiveWaypoint(
            nurse.position.x,
            nurse.position.y + 1.4,
            nurse.position.z,
            'HACK NURSE CONSOLE',
            'terminal',
            '#38bdf8'
          );
        }
        // Nearest unactivated Emergency Power Breaker
        const morgue = this.getTerminalById('ward5_morgue_breaker');
        const triage = this.getTerminalById('ward5_triage_breaker');
        let bestBreaker: ArenaTerminal | null = null;
        let bestDistSq = Infinity;
        if (morgue && !morgue.activated) {
          const dx = morgue.position.x - playerPos.x;
          const dz = morgue.position.z - playerPos.z;
          bestDistSq = dx * dx + dz * dz;
          bestBreaker = morgue;
        }
        if (triage && !triage.activated) {
          const dx = triage.position.x - playerPos.x;
          const dz = triage.position.z - playerPos.z;
          const dSq = dx * dx + dz * dz;
          if (dSq < bestDistSq) {
            bestBreaker = triage;
          }
        }
        if (bestBreaker) {
          return this.setActiveWaypoint(
            bestBreaker.position.x,
            bestBreaker.position.y + 1.4,
            bestBreaker.position.z,
            'FLIP POWER BREAKER',
            'terminal',
            '#f59e0b'
          );
        }
        return null;
      }

      if (ch === 2) {
        if (gate && gate.unlocked) {
          return this.setActiveWaypoint(
            gate.position.x,
            gate.position.y + 1.4,
            gate.position.z,
            'NEXT LEVEL: SEKTOR-9',
            'gate',
            '#34d399'
          );
        }
        const relay = this.getTerminalById('s7_scanner_relay');
        if (relay && !relay.activated) {
          return this.setActiveWaypoint(
            relay.position.x,
            relay.position.y + 1.4,
            relay.position.z,
            'SABOTAGE SCANNER RELAY',
            'terminal',
            '#f59e0b'
          );
        }
        const drive = this.findNearestUncollectedBioDrive(playerPos);
        if (drive) {
          return this.setActiveWaypoint(
            drive.pos.x,
            drive.baseY + 1.4,
            drive.pos.z,
            'RECOVER BIO-DRIVE',
            'drive',
            '#22d3ee'
          );
        }
        return null;
      }

      // Chapter 3 — Sektor-9 Catwalk Signal Jammers
      const north = this.getTerminalById('s9_jammer_north');
      const south = this.getTerminalById('s9_jammer_south');
      let bestJammer: ArenaTerminal | null = null;
      let bestDistSq = Infinity;
      if (north && !north.activated) {
        const dx = north.position.x - playerPos.x;
        const dz = north.position.z - playerPos.z;
        bestDistSq = dx * dx + dz * dz;
        bestJammer = north;
      }
      if (south && !south.activated) {
        const dx = south.position.x - playerPos.x;
        const dz = south.position.z - playerPos.z;
        const dSq = dx * dx + dz * dz;
        if (dSq < bestDistSq) {
          bestJammer = south;
        }
      }
      if (bestJammer) {
        return this.setActiveWaypoint(
          bestJammer.position.x,
          bestJammer.position.y + 1.4,
          bestJammer.position.z,
          this.getShortTerminalWaypointLabel(bestJammer),
          'terminal',
          '#ef4444'
        );
      }
      return null;
    }

    // 6. Blackout Containment — nearest unactivated breaker/console
    if (this.mode === 'blackout_containment') {
      const terms = this.arena.terminals;
      let bestTerm: ArenaTerminal | null = null;
      let bestDistSq = Infinity;
      for (let i = 0; i < terms.length; i++) {
        const t = terms[i];
        if (t.activated) continue;
        const dx = t.position.x - playerPos.x;
        const dz = t.position.z - playerPos.z;
        const dSq = dx * dx + dz * dz;
        if (dSq < bestDistSq) {
          bestDistSq = dSq;
          bestTerm = t;
        }
      }
      if (bestTerm) {
        return this.setActiveWaypoint(
          bestTerm.position.x,
          bestTerm.position.y + 1.4,
          bestTerm.position.z,
          this.getShortTerminalWaypointLabel(bestTerm),
          'terminal',
          '#f59e0b'
        );
      }
      return null;
    }

    // 7. Scavenge & Extraction — nearest uncollected Bio-Drive
    if (this.mode === 'scavenge_extraction') {
      const drive = this.findNearestUncollectedBioDrive(playerPos);
      if (drive) {
        return this.setActiveWaypoint(
          drive.pos.x,
          drive.baseY + 1.4,
          drive.pos.z,
          'RECOVER BIO-DRIVE',
          'drive',
          '#22d3ee'
        );
      }
      return null;
    }

    // 8. Crossfire Warzone Free-Roam — show open East Transit Gate waypoint
    if (this.mode === 'crossfire_sandbox') {
      const gate = this.arena.transitGate;
      if (gate && gate.unlocked && gate.targetArenaId) {
        const nextTag =
          gate.targetArenaId === 'sector7'
            ? 'TRANSIT: SECTOR 7'
            : gate.targetArenaId === 'sektor9'
            ? 'TRANSIT: SEKTOR-9'
            : 'TRANSIT: WARD 5';
        return this.setActiveWaypoint(
          gate.position.x,
          gate.position.y + 1.4,
          gate.position.z,
          nextTag,
          'gate',
          '#34d399'
        );
      }
      return null;
    }

    // 9. Endless Siege — highlight active Apex Boss if present
    return this.findNearestAliveBossWaypoint(playerPos);
  }

  /**
   * Zero-allocation contextual interactable probe for HUD prompt & `[E] / TAP INTERACT`.
   * Checks unactivated Terminals/Breakers/Jammers/Relays (including height clearance for Sektor-9 catwalks!),
   * ready Helipad Extraction Flares, and unlocked East Sector Transit Gates.
   */
  public getNearbyInteractable(playerPos: THREE.Vector3): InteractablePrompt | null {
    if (this.view.victory || this.endingCutscenePlaying) return null;

    let bestDistSq = Infinity;
    let foundTerm: ArenaTerminal | null = null;
    const terms = this.arena.terminals;
    if (terms) {
      for (let i = 0; i < terms.length; i++) {
        const t = terms[i];
        if (t.activated) continue;
        const dy = Math.abs(t.position.y - playerPos.y);
        if (dy > 2.35) continue;
        const dx = t.position.x - playerPos.x;
        const dz = t.position.z - playerPos.z;
        const dSq = dx * dx + dz * dz;
        if (dSq <= t.radius * t.radius && dSq < bestDistSq) {
          bestDistSq = dSq;
          foundTerm = t;
        }
      }
    }

    if (foundTerm) {
      this._nearbyPrompt.id = foundTerm.id;
      this._nearbyPrompt.label = this.formatTerminalAction(foundTerm);
      this._nearbyPrompt.kind = 'terminal';
      this._nearbyPrompt.distance = Math.sqrt(bestDistSq);
      return this._nearbyPrompt;
    }

    if (this.isReadyForExtractionClimax()) {
      const hc = this.arena.helipadCenter;
      const dy = Math.abs(hc.y - playerPos.y);
      if (dy <= 3.6) {
        const dx = hc.x - playerPos.x;
        const dz = hc.z - playerPos.z;
        const dSq = dx * dx + dz * dz;
        if (dSq <= 13.0 * 13.0) {
          this._nearbyPrompt.id = 'helipad_flare';
          this._nearbyPrompt.label = 'IGNITE EXTRACTION FLARE';
          this._nearbyPrompt.kind = 'terminal';
          this._nearbyPrompt.distance = Math.sqrt(dSq);
          return this._nearbyPrompt;
        }
      }
    }

    const gate = this.arena.transitGate;
    if (gate && gate.unlocked && gate.targetArenaId && !this.transitRequested) {
      const dy = Math.abs(gate.position.y - playerPos.y);
      if (dy <= 2.6) {
        const dx = gate.position.x - playerPos.x;
        const dz = gate.position.z - playerPos.z;
        const dSq = dx * dx + dz * dz;
        if (dSq <= gate.radius * gate.radius) {
          this._nearbyPrompt.id = gate.id;
          this._nearbyPrompt.label = `ENTER ${gate.label}`;
          this._nearbyPrompt.kind = 'gate';
          this._nearbyPrompt.distance = Math.sqrt(dSq);
          return this._nearbyPrompt;
        }
      }
    }

    return null;
  }

  /**
   * Executes contextual world interaction at `playerPos` (activates nearby Terminal/Breaker/Jammer/Relay,
   * ignites ready Helipad Extraction Flare, OR triggers transition through an unlocked East Sector Transit Gate).
   */
  public interactAt(playerPos: THREE.Vector3, player?: PlayerController): boolean {
    const prompt = this.getNearbyInteractable(playerPos);
    if (!prompt) return false;

    if (prompt.kind === 'gate') {
      return this.requestTransitThroughGate();
    }

    if (prompt.id === 'helipad_flare') {
      const targetPlayer = player ?? this.lastPlayerRef;
      if (targetPlayer && this.isReadyForExtractionClimax()) {
        this.triggerExtractionClimax(targetPlayer);
        return true;
      }
      return false;
    }

    const terms = this.arena.terminals;
    if (!terms) return false;
    for (let i = 0; i < terms.length; i++) {
      const term = terms[i];
      if (term.id === prompt.id && !term.activated) {
        this.activateTerminal(term);
        return true;
      }
    }
    return false;
  }

  private requestTransitThroughGate(): boolean {
    const gate = this.arena.transitGate;
    if (!gate || !gate.unlocked || !gate.targetArenaId || this.transitRequested) return false;
    this.transitRequested = true;
    this.audio.playPickup();
    this.vfx.spawnShockwaveRing(gate.position, 8.0, 0x22ff7a, 0.75);

    const nextArenaId = gate.targetArenaId;
    const nextChapter: 1 | 2 | 3 = this.chapterForArena(nextArenaId);
    const chData = this.getChapterData(this.activeChapter);
    if (this.isStoryCampaignMode() && chData?.transitionRadio) {
      // Spoken audio handled smoothly by CinematicDirector.playGateTransition to avoid overlapping voice!
      this.emitRadio(chData.transitionRadio, 'DR. VOSS · RADIO', false);
    } else {
      this.emitRadio(
        `[SECTOR TRANSIT] East Blast Gate cleared — traveling to ${gate.targetLabel}!`,
        'SECTOR TRANSIT',
        false
      );
    }

    this.onRequestChapterTransit?.(nextArenaId, nextChapter, true);
    return true;
  }

  private triggerPersonalMidChapterBeat(): void {
    if (this.midChapterBeatPlayed) return;
    this.midChapterBeatPlayed = true;
    const survivorAtTrigger = this.activeSurvivorId;
    const chapterAtTrigger = this.activeChapter;
    const charNarr = this.getCharacterNarrative(survivorAtTrigger);
    const beatLine = charNarr?.midChapterBeats?.[String(chapterAtTrigger)];
    if (beatLine) {
      this.scheduleTimeout(() => {
        if (
          this.view.victory ||
          this.endingCutscenePlaying ||
          this.activeSurvivorId !== survivorAtTrigger ||
          this.activeChapter !== chapterAtTrigger
        ) {
          return;
        }
        this.emitRadio(beatLine, charNarr?.callsign ?? survivorAtTrigger.toUpperCase(), true, false);
      }, 2400);
    }
  }

  private unlockTransitGateWithFeedback(
    radioMsg: string,
    sender = 'DR. VOSS · RADIO',
    clipId = 'aegis_gate_open'
  ): void {
    const gate = this.arena.transitGate;
    if (!gate || gate.unlocked) return;
    gate.setUnlocked(true);
    this.transitCooldown = 0;
    this.view.transitGateUnlocked = true;
    this.audio.playPickup();
    this.vfx.spawnShockwaveRing(gate.position, 10.5, 0x22ff7a, 0.85);
    this.factions.emitSound(gate.position, 44, 1.3, 'PLAYER_IMMUNE', false);
    this.emitRadio(radioMsg, sender, true, true, clipId);
  }

  private spawnChapter1Stage2Encounter(): void {
    if (this.storyStage2Spawned) return;
    this.storyStage2Spawned = true;
    const gen = this.runGeneration;

    // Halo Encounter Beat: Purge Corps Breach Squad (4 troopers from South Triage)
    // vs North Morgue Infected Surge (5 Infected) — fighting EACH OTHER in front of you!
    const purgeSquad: HumanClassId[] = ['trooper', 'breacher', 'trooper', 'shield'];
    for (let i = 0; i < purgeSquad.length; i++) {
      if (this.humans.activeCount + i >= 8) break;
      const sp = this.pickSafeHumanSpawn(i, 3.5).clone();
      void this.humans.spawn(purgeSquad[i], sp, false);
    }

    const morgueSurge: ZombieCategoryId[] = ['shambler', 'sprinter', 'spitter', 'stalker', 'sprinter'];
    for (let i = 0; i < morgueSurge.length; i++) {
      if (this.zombies.activeCount + i >= 18) break;
      const sp = this.pickSafeZombieSpawn(i, 4.0).clone();
      void this.zombies.spawn(morgueSurge[i], sp, false);
    }

    // Draw both factions into the central nurse-station crossfire lane right after spawn
    this.scheduleTimeout(() => {
      if (gen !== this.runGeneration) return;
      const clashCenter = new THREE.Vector3(0, this.arena.getGroundHeight(0, 0), 0);
      this.factions.emitSound(clashCenter, 60, 1.8, 'INFECTED', false);
      this.factions.emitSound(clashCenter, 60, 1.8, 'PURGE_CORPS', false);
    }, 350);
  }

  private spawnChapter1Stage3CourtyardAmbush(): void {
    if (this.storyStage3Spawned) return;
    this.storyStage3Spawned = true;

    // Strictly 3 final ambushers guarding the East Ambulance Courtyard — ZERO endless spawns!
    const spots: Array<[number, number]> = [
      [30, -8],
      [33, 6],
      [27, 11]
    ];
    const zAmbush: ZombieCategoryId[] = ['sprinter', 'stalker'];
    for (let i = 0; i < zAmbush.length; i++) {
      if (this.zombies.activeCount + i >= 18) break;
      const sx = this.clampX(spots[i][0]);
      const sz = this.clampZ(spots[i][1]);
      const sy = this.arena.getGroundHeight(sx, sz);
      void this.zombies.spawn(zAmbush[i], new THREE.Vector3(sx, sy, sz), false);
    }
    if (this.humans.activeCount < 8) {
      const sx = this.clampX(spots[2][0]);
      const sz = this.clampZ(spots[2][1]);
      const sy = this.arena.getGroundHeight(sx, sz);
      void this.humans.spawn('breacher', new THREE.Vector3(sx, sy, sz), false);
    }
  }

  private spawnChapter2Stage2Reinforcements(): void {
    if (this.storyStage2Spawned) return;
    this.storyStage2Spawned = true;
    const gen = this.runGeneration;

    // Classic Halo Two-Betrayals reinforcement clash: 5 Infected (incl. Armored Brute) vs 3 Purge Corps!
    const zReinforce: ZombieCategoryId[] = ['brute', 'sprinter', 'spitter', 'stalker', 'shambler'];
    for (let i = 0; i < zReinforce.length; i++) {
      if (this.zombies.activeCount + i >= 18) break;
      const sp = this.pickSafeZombieSpawn(i, 4.5).clone();
      void this.zombies.spawn(zReinforce[i], sp, false);
    }
    const hReinforce: HumanClassId[] = ['shield', 'trooper', 'breacher'];
    for (let i = 0; i < hReinforce.length; i++) {
      if (this.humans.activeCount + i >= 8) break;
      const sp = this.pickSafeHumanSpawn(i, 4.0).clone();
      void this.humans.spawn(hReinforce[i], sp, false);
    }

    this.scheduleTimeout(() => {
      if (gen !== this.runGeneration) return;
      const yardMid = new THREE.Vector3(0, this.arena.getGroundHeight(0, -10), -10);
      this.factions.emitSound(yardMid, 68, 1.85, 'INFECTED', false);
      this.factions.emitSound(yardMid, 68, 1.85, 'PURGE_CORPS', false);
    }, 350);
  }

  private activateTerminal(term: ArenaTerminal): void {
    term.setActivated(true);
    const activeCount = this.countActivatedTerminals();
    this.view.terminalsActivated = activeCount;
    this.view.score += this.mode === 'blackout_containment' ? 400 : 300;

    this.audio.playPickup();
    this.audio.playBioScannerAlert(term.position);
    this.vfx.spawnShockwaveRing(term.position, 7.2, 0x26ff82, 0.7);
    // Broadcast realistic acoustic stimulus so nearby infected/Purge investigate the console rather than teleporting aggro!
    this.factions.emitSound(term.position, 32, 1.25, 'PLAYER_IMMUNE', false);

    if (this.isStoryCampaignMode()) {
      this.handleStoryCampaignTerminal(term);
      return;
    }

    if (this.mode === 'blackout_containment') {
      const total = Math.max(1, this.arena.terminals.length);
      this.view.objectiveProgress = THREE.MathUtils.clamp(activeCount / total, 0, 1);
      this.factions.reportPurgeAlert(term.position, 'PLAYER_IMMUNE', this.elapsedSec, true);

      if (activeCount >= total) {
        this.view.objectiveTitle = 'MEDEVAC LZ POWERED — REACH HELIPAD';
        this.view.objectiveDetail =
          'All 3 power breakers restored! Sprint to the Extraction Helipad to hold for 45s Medevac airlift.';
        this.view.objectiveText = 'REACH MEDEVAC LZ';
        this.fireMilestoneBanner('MEDEVAC LZ POWERED', 'REACH EXTRACTION HELIPAD & IGNITE FLARE', '#34d399');
        this.emitRadio(
          `[AEGIS INTERCOM] Power grid restored (${activeCount}/${total})! Extraction Helipad beacons online — sprint to the LZ!`,
          'AEGIS INTERCOM',
          true,
          true,
          'aegis_gate_open'
        );
      } else {
        this.view.objectiveTitle = `BLACKOUT CONTAINMENT — BREAKERS ${activeCount}/${total}`;
        this.view.objectiveDetail = `Breaker "${term.label}" online! Restore the remaining ${total - activeCount} breaker(s) in the dark corridors.`;
        this.view.objectiveText = `BREAKERS ${activeCount}/${total}`;
        this.fireMilestoneBanner(
          `BREAKER RESTORED (${activeCount}/${total})`,
          `${total - activeCount} POWER BREAKER${total - activeCount === 1 ? '' : 'S'} REMAINING`,
          '#f59e0b'
        );
        this.emitRadio(
          `[AEGIS INTERCOM] Breaker ${activeCount} of ${total} restored — ${term.label} online!`,
          'AEGIS INTERCOM',
          true
        );
        if (this.zombies.activeCount < 16) {
          void this.zombies.spawn('stalker', this.pickSafeZombieSpawn(undefined, 5).clone(), true);
        }
      }
      return;
    }

    // Optional tactical console overdrive in Crossfire / Siege / Scavenge modes
    this.emitRadio(
      `[AEGIS INTERCOM] ${term.label} overridden (+300) — acoustic pulse drawing nearby squads!`,
      'AEGIS INTERCOM',
      false
    );
  }

  private handleStoryCampaignTerminal(term: ArenaTerminal): void {
    const ch = this.activeChapter;
    const chData = this.getChapterData(ch);
    this.factions.reportPurgeAlert(term.position, 'PLAYER_IMMUNE', this.elapsedSec, true);
    this.triggerPersonalMidChapterBeat();

    if (ch === 1) {
      // Chapter 1 (Ward 5): Stage 1 Nurse Console -> Stage 2 Halo Crossfire Beat + Breaker -> Stage 3 Unlock East Gate!
      const nurseDone = this.isTerminalActivated('ward5_nurse_terminal');
      const breakerDone =
        this.isTerminalActivated('ward5_morgue_breaker') ||
        this.isTerminalActivated('ward5_triage_breaker');

      if (nurseDone && breakerDone) {
        this.view.storyAct = 3;
        this.view.objectiveProgress = 1;
        this.view.objectiveTitle = chData?.stages.stage3Title ?? 'CH I · ENTER EAST AMBULANCE GATE → SECTOR 7';
        this.view.objectiveDetail =
          chData?.stages.stage3Detail ??
          'NEXT LEVEL UNLOCKED! East Ambulance Blast Gate is GREEN & OPEN — enter the gate to reach Sector 7!';
        this.view.objectiveText = 'NEXT LEVEL: SECTOR 7';
        this.fireMilestoneBanner('NEXT LEVEL UNLOCKED', 'ENTER EAST AMBULANCE GATE → SECTOR 7', '#34d399');
        this.unlockTransitGateWithFeedback(
          '[DR. VOSS · RADIO] Lockdown broken and gate powered! The East Ambulance Gate is green and open — clear the courtyard and enter the gate into Sector 7!',
          'DR. VOSS · RADIO',
          'aegis_gate_open'
        );
        this.spawnChapter1Stage3CourtyardAmbush();
      } else if (nurseDone) {
        this.view.storyAct = 2;
        this.view.objectiveProgress = 0.5;
        this.view.objectiveTitle = chData?.stages.stage2Title ?? 'CH I · FLIP EMERGENCY POWER BREAKER';
        this.view.objectiveDetail =
          chData?.stages.stage2Detail ??
          'Purge Corps breached South Triage while Infected pour out of North Morgue! Flip EITHER Emergency Power Breaker.';
        this.view.objectiveText = 'CH I · FLIP POWER BREAKER';
        this.fireMilestoneBanner('OBJECTIVE COMPLETE', 'NURSE CONSOLE HACKED — FLIP POWER BREAKER', '#38bdf8');
        this.emitRadio(
          '[AEGIS INTERCOM] Nurse Console override detected! Purge breach squad entering South Triage while North Morgue containment fails!',
          'AEGIS INTERCOM',
          true,
          true,
          'aegis_scanner_alert'
        );
        this.spawnChapter1Stage2Encounter();
      } else {
        this.view.objectiveProgress = 0.5;
        this.view.objectiveTitle = chData?.stages.stage1Title ?? 'CH I · HACK NURSE STATION CONSOLE';
        this.view.objectiveDetail =
          'Emergency power restored! Now hack the Central Glass Nurse Station Security Console to unlock the East Ambulance Gate.';
        this.view.objectiveText = 'CH I · HACK NURSE CONSOLE';
        this.fireMilestoneBanner('POWER RESTORED', 'HACK NURSE STATION SECURITY CONSOLE', '#f59e0b');
        this.emitRadio(
          `[AEGIS INTERCOM] ${term.label} energized — hack the Central Nurse Station Security Console to unlock the East Gate!`,
          'AEGIS INTERCOM',
          true
        );
      }
      return;
    }

    if (ch === 2) {
      // Chapter 2 (Sector 7): Stage 1 Bio-Scanner Relay -> Stage 2 Reinforcement Clash + Bio-Drive -> Stage 3 Unlock Freight Gate!
      const relayDone = this.isTerminalActivated('s7_scanner_relay');
      const driveDone = this.view.bioDrivesCollected >= this.view.bioDrivesTotal;

      if (term.id !== 's7_scanner_relay') {
        this.emitRadio(
          `[DR. VOSS · RADIO] ${term.label} overridden (+300) — Purge sweep lanes disrupted!`,
          'DR. VOSS · RADIO',
          false
        );
        return;
      }

      if (relayDone && driveDone) {
        this.unlockChapter2Gate();
      } else {
        this.view.storyAct = 2;
        this.view.objectiveProgress = 0.5;
        this.view.objectiveTitle = chData?.stages.stage2Title ?? 'CH II · RECOVER ENCRYPTED FREIGHT BIO-DRIVE';
        this.view.objectiveDetail =
          chData?.stages.stage2Detail ??
          'Reinforcements clashing in the switchyard! Push north into the Red Zone Freight Depot and secure the Bio-Drive.';
        this.view.objectiveText = 'CH II · RECOVER BIO-DRIVE';
        this.fireMilestoneBanner('OBJECTIVE COMPLETE', 'SCANNER RELAY SABOTAGED — RECOVER BIO-DRIVE', '#38bdf8');
        this.emitRadio(
          '[DR. VOSS · RADIO] Yellow Zone Bio-Scanner Relay is offline! Reinforcements are clashing in the yard — push north into the Red Freight Depot for my Bio-Drive!',
          'DR. VOSS · RADIO',
          true,
          true,
          'voss_ch2'
        );
        this.spawnChapter2Stage2Reinforcements();
      }
      return;
    }

    // Chapter 3 (Sektor-9): Stage 1 Disable BOTH Catwalk Signal Jammers -> Stage 2 Ignite Helipad Flare -> Stage 3 Boss Finale!
    if (term.id === 's9_crane_power') {
      this.view.score += 50;
      const dropPos = new THREE.Vector3(this.arena.helipadCenter.x - 4, 0, this.arena.helipadCenter.z + 3);
      this.createPickup('supply', dropPos, `s9_gen_supply_${++this.waveSupplyCounter}`);
      this.fireMilestoneBanner('GENERATOR ONLINE', 'EMERGENCY SUPPLY CACHE DROPPED BY LZ', '#38bdf8');
      this.emitRadio(
        '[EVAC-09 PILOT · RADIO] Crane yard generator online! Emergency supply cache dropped beside the helipad.',
        'EVAC-09 PILOT · RADIO',
        true
      );
      return;
    }

    const northDown = this.isTerminalActivated('s9_jammer_north');
    const southDown = this.isTerminalActivated('s9_jammer_south');
    const jammersDown = (northDown ? 1 : 0) + (southDown ? 1 : 0);

    if (jammersDown >= 2) {
      this.view.storyAct = 2;
      this.view.objectiveProgress = 1;
      this.view.objectiveTitle = chData?.stages.stage2Title ?? 'CH III · IGNITE EAST CRANE EXTRACTION FLARE';
      this.view.objectiveDetail =
        chData?.stages.stage2Detail ??
        'Both Signal Jammers destroyed! Sprint to the East Crane Yard Helipad and ignite the Extraction Flare [E / step onto pad]!';
      this.view.objectiveText = 'CH III · IGNITE LZ FLARE';
      this.fireMilestoneBanner('SIGNAL JAMMERS DESTROYED', 'IGNITE EAST CRANE EXTRACTION FLARE', '#34d399');
      this.emitRadio(
        '[EVAC-09 PILOT · RADIO] Both signal jammers are dead! Clear radar lock — sprint to the East Crane Helipad and ignite your extraction flare!',
        'EVAC-09 PILOT · RADIO',
        true,
        true,
        'voss_ch3'
      );
    } else {
      const remaining = northDown ? 'South Catwalk Signal Jammer' : 'North Catwalk Signal Jammer';
      this.view.objectiveProgress = 0.5;
      this.view.objectiveTitle = `CH III · DISABLE CATWALK SIGNAL JAMMERS (${jammersDown}/2)`;
      this.view.objectiveDetail = `1/2 Jammers offline! Cross the foundry and climb the ramp to disable the ${remaining} (+3.4m).`;
      this.view.objectiveText = `CH III · JAMMERS ${jammersDown}/2`;
      this.fireMilestoneBanner('JAMMER DISABLED (1/2)', `DISABLE ${remaining.toUpperCase()}`, '#f59e0b');
      this.emitRadio(
        `[EVAC-09 PILOT · RADIO] One signal jammer down! Cross the foundry and take out the ${remaining}!`,
        'EVAC-09 PILOT · RADIO',
        true
      );
    }
  }

  private unlockChapter2Gate(): void {
    const chData = this.getChapterData(2);
    this.view.storyAct = 3;
    this.view.objectiveProgress = 1;
    this.view.objectiveTitle = chData?.stages.stage3Title ?? 'CH II · ENTER EAST FREIGHT GATE → SEKTOR-9';
    this.view.objectiveDetail =
      chData?.stages.stage3Detail ??
      'NEXT LEVEL UNLOCKED! East Armored Freight Gate is GREEN & OPEN — enter the track spur to reach Sektor-9 Foundry!';
    this.view.objectiveText = 'NEXT LEVEL: SEKTOR-9';
    this.fireMilestoneBanner('NEXT LEVEL UNLOCKED', 'ENTER EAST FREIGHT SPUR → SEKTOR-9', '#34d399');
    this.unlockTransitGateWithFeedback(
      '[DR. VOSS · RADIO] Bio-Drive secured and scanner relay dead! The East Armored Freight Gate is open — enter the rail spur to advance into Sektor-9 Foundry!',
      'DR. VOSS · RADIO',
      'aegis_gate_open'
    );
  }

  private isReadyForExtractionClimax(): boolean {
    if (this.view.extractionActive) return false;
    if (this.mode === 'scavenge_extraction') {
      return this.view.bioDrivesCollected >= this.view.bioDrivesTotal;
    }
    if (this.mode === 'blackout_containment') {
      return this.countActivatedTerminals() >= Math.max(1, this.arena.terminals.length);
    }
    if (this.isStoryCampaignMode() && this.activeChapter === 3) {
      return (
        this.isTerminalActivated('s9_jammer_north') && this.isTerminalActivated('s9_jammer_south')
      );
    }
    return false;
  }

  private finalizeVictory(title: string, summary: string, objectiveBadge = 'EXTRACTION COMPLETE'): void {
    this.clearAllTimers();
    this.view.objectiveProgress = 1;
    this.view.objectiveText = objectiveBadge;
    this.view.victoryTitle = title;
    this.view.victorySummary = summary;
    this.view.endingChoicesAvailable = false;

    if (this.onPlayEndingCutscene) {
      this.endingCutscenePlaying = true;
      this.onPlayEndingCutscene(title, summary);
    } else {
      this.view.victory = true;
    }
  }

  public async startMode(mode: GameModeId, player: PlayerController): Promise<void> {
    this.clearAllTimers();
    this.mode = mode;
    this.activeSurvivorId = player.profile.id;
    this.lastPlayerRef = player;
    this.activeChapter = this.chapterForArena(this.arena.id);
    this.reset();
    const gen = this.runGeneration;
    const survivorId = this.activeSurvivorId;

    this.zombies.clearAll();
    this.humans.clearAll();
    this.factions.reset();
    this.vfx.clearAll();

    this.view = this.createInitialView(mode);
    await this.setupArenaForActiveMode(false);
    if (gen !== this.runGeneration || this.activeSurvivorId !== survivorId) return;

    // Queue Solo Survivor Personal Stakes monologue inside live gameplay update() (after any cutscene finishes!)
    this.survivorStakesQueued = Boolean(this.modules.mod_survivor_stakes);
    this.survivorStakesPlayed = false;
  }

  /**
   * Continues an active Story Campaign (or Crossfire Free-Roam) seamlessly on a newly mounted arena
   * without resetting kills, score, or radio archive — and tops up ammo to >= 75% so Mission 2 & 3 never start dry!
   */
  public async advanceToChapter(
    arena: ArenaData,
    chapter: 1 | 2 | 3,
    survivorId: string,
    player?: PlayerController
  ): Promise<void> {
    this.clearAllTimers();
    if (player) this.lastPlayerRef = player;
    const savedScore = this.view.score;
    const savedLogs = this.view.radioLogsCollected;
    const savedArchive = this.view.radioArchive.slice(0, MAX_RADIO_ARCHIVE);

    this.activeChapter = chapter;
    this.activeSurvivorId = survivorId;
    this.setArena(arena);
    this.reset();
    const gen = this.runGeneration;

    // Guarantee >= 75% reserve ammo + topped-up magazines when advancing to Chapter 2 or Chapter 3!
    this.topUpPlayerAmmo(0.75);

    this.zombies.clearAll();
    this.humans.clearAll();
    this.factions.reset();
    this.vfx.clearAll();

    this.view = this.createInitialView(this.mode);
    this.view.score = savedScore;
    this.view.radioLogsCollected = savedLogs;
    this.view.radioArchive = savedArchive;
    this.view.chapter = chapter;
    this.view.storyAct = chapter;

    await this.setupArenaForActiveMode(true);
    if (gen !== this.runGeneration || this.activeSurvivorId !== survivorId) return;
  }

  private async setupArenaForActiveMode(isChapterTransit: boolean): Promise<void> {
    const mode = this.mode;
    const ch = this.activeChapter;
    const chData = this.getChapterData(ch);
    const gen = this.runGeneration;
    this.view.chapter = ch;
    this.view.chapterTitle = chData?.title ?? this.arena.name;

    // Reset terminals & unlock East Transit Gate immediately ONLY in Crossfire Sandbox Free-Roam!
    this.resetArenaInteractables(mode === 'crossfire_sandbox');

    const bioTotal =
      this.isStoryCampaignMode() && ch === 2
        ? 1
        : Math.max(1, Math.min(3, this.arena.bioDrivePoints.length || 3));
    this.view.bioDrivesTotal = bioTotal;

    // Spawn 2 permanent glowing Armory Ammo Resupply Crates (restock every 25s) on EVERY arena & mode!
    this.spawnArenaArmoryCrates();

    // Spawn supply caches across the active arena
    for (let i = 0; i < this.arena.supplyPoints.length; i++) {
      this.createPickup('supply', this.arena.supplyPoints[i], `supply_${i}`);
    }

    // Spawn collectible Ghost Broadcast Radio Logs if module enabled
    if (
      this.modules.mod_ghost_broadcast &&
      (this.isStoryCampaignMode() || mode === 'scavenge_extraction' || mode === 'blackout_containment')
    ) {
      const logCount = Math.min(
        this.arena.radioLogPoints.length,
        storyData.modules.mod_ghost_broadcast.logs.length
      );
      for (let i = 0; i < logCount; i++) {
        this.createPickup('radiolog', this.arena.radioLogPoints[i], `log_${i}`, i);
      }
    }

    // Non-story modes place Perimeter Watchman snipers automatically; Story Campaign manages exact finite chapter squads!
    if (!this.isStoryCampaignMode()) {
      const maxPerches = mode === 'endless_siege' || mode === 'blackout_containment' ? 1 : 2;
      const perchCount = Math.min(maxPerches, this.arena.watchtowerPerches.length);
      for (let p = 0; p < perchCount; p++) {
        if (gen !== this.runGeneration) return;
        if (this.humans.activeCount < 8) {
          await this.humans.spawn('watchman', this.arena.watchtowerPerches[p], true);
        }
      }
    }

    if (gen !== this.runGeneration) return;

    if (mode === 'endless_siege') {
      this.view.objectiveTitle = 'VERTICAL SIEGE — WAVE 1';
      this.view.objectiveDetail =
        'Hold the arena against escalating Infected & Purge waves. Commander Vance deploys every 3rd wave; Specimen-0 every 4th!';
      this.view.objectiveText = 'WAVE 1 — CLEAR HOSTILES';
      await this.spawnWaveActors(1);
    } else if (mode === 'crossfire_sandbox') {
      this.view.objectiveTitle = `${this.arena.name} — CROSSFIRE WARZONE`;
      this.view.objectiveDetail = `Infected vs. Purge Corps live war! Throw Flares (G / LB) to collide squads, or walk through the OPEN GREEN EAST GATE (${this.arena.transitGate.targetLabel}) anytime!`;
      this.view.objectiveText = 'CROSSFIRE · EAST GATE OPEN';
      await this.populateCrossfireBattle();
      if (isChapterTransit) {
        this.emitRadio(
          `[SECTOR TRANSIT] Arrived in ${this.arena.name}! East Transit Gate to ${this.arena.transitGate.targetLabel} is OPEN.`,
          'SECTOR TRANSIT',
          false
        );
      }
    } else if (mode === 'blackout_containment') {
      const total = Math.max(1, this.arena.terminals.length);
      this.view.extractionTotal = BLACKOUT_EXTRACTION_DURATION_SEC;
      this.view.extractionTimer = BLACKOUT_EXTRACTION_DURATION_SEC;
      this.view.objectiveTitle = `BLACKOUT CONTAINMENT — BREAKERS 0/${total}`;
      this.view.objectiveDetail = `Power grid failed! Restore all ${total} breakers/consoles under relentless Night Stalker & Breacher pressure to power the Medevac LZ.`;
      this.view.objectiveText = `BREAKERS 0/${total}`;
      await this.populateBlackoutActors();
      this.emitRadio(
        '[AEGIS INTERCOM] Containment power grid offline! Night Stalkers loose in the dark — restore all 3 breakers to call Medevac extraction!',
        'AEGIS INTERCOM',
        true,
        false,
        'aegis_scanner_alert'
      );
    } else if (mode === 'scavenge_extraction') {
      this.view.objectiveTitle = `SCAVENGE & EXTRACTION — 0/${bioTotal} BIO-DRIVES`;
      this.view.objectiveDetail = `Recover ${bioTotal} Encrypted Bio-Drives (Cyan Beacons), then pop the Extraction Flare at the LZ.`;
      this.view.objectiveText = `BIO-DRIVES 0/${bioTotal}`;
      for (let i = 0; i < bioTotal && i < this.arena.bioDrivePoints.length; i++) {
        this.createPickup('biodrive', this.arena.bioDrivePoints[i], `drive_${i}`);
      }
      await this.populateCrossfireBattle(8, 5);
    } else {
      // TRUE HALO-STYLE FINITE STORY CAMPAIGN (3 Connected Chapters: Ward 5 -> Sector 7 -> Sektor-9)
      // Opening radio/monologue is delivered cleanly by CinematicDirector.playChapterIntro (zero overlap!).
      this.view.storyAct = 1;
      this.view.extractionTotal = STORY_FINALE_EXTRACTION_DURATION_SEC;
      this.view.extractionTimer = STORY_FINALE_EXTRACTION_DURATION_SEC;

      if (ch === 1) {
        // Chapter 1 — Ward 5 ("TRIAGE BETRAYAL"): Finite 6-Infected Observation Ambush, ZERO endless respawns!
        this.view.objectiveTitle = chData?.stages.stage1Title ?? 'CH I · HACK NURSE STATION CONSOLE';
        this.view.objectiveDetail =
          chData?.stages.stage1Detail ??
          'Push past the Ward 5 Observation Ambush to the Central Glass Nurse Station and hack the Security Console [E / INTERACT].';
        this.view.objectiveText = 'CH I · HACK NURSE CONSOLE';

        const ch1Stage1: ZombieCategoryId[] = [
          'shambler',
          'sprinter',
          'shambler',
          'spitter',
          'stalker',
          'sprinter'
        ];
        for (let i = 0; i < ch1Stage1.length; i++) {
          if (gen !== this.runGeneration || this.zombies.activeCount >= 18) return;
          const sp = this.pickSafeZombieSpawn(i, 4.5).clone();
          await this.zombies.spawn(ch1Stage1[i], sp);
        }
      } else if (ch === 2) {
        // Chapter 2 — Sector 7 ("CROSSFIRE CORRIDOR"): Classic Halo Two-Betrayals 3-way clash!
        // Finite battle already raging in Central Switchyard: 6 Infected vs 5 Purge Corps + 2 Watchmen!
        this.view.objectiveTitle = chData?.stages.stage1Title ?? 'CH II · SABOTAGE YELLOW ZONE BIO-SCANNER RELAY';
        this.view.objectiveDetail =
          chData?.stages.stage1Detail ??
          'Use the live three-way switchyard battle as cover. Sabotage the Yellow Zone Bio-Scanner Relay [E / INTERACT].';
        this.view.objectiveText = 'CH II · SABOTAGE RELAY';
        if (this.arena.bioDrivePoints.length > 0) {
          this.createPickup('biodrive', this.arena.bioDrivePoints[0], 'ch2_red_biodrive');
        }

        const watchmenCount = Math.min(2, this.arena.watchtowerPerches.length);
        for (let p = 0; p < watchmenCount; p++) {
          if (gen !== this.runGeneration || this.humans.activeCount >= 8) return;
          await this.humans.spawn('watchman', this.arena.watchtowerPerches[p], true);
        }
        const ch2Humans: HumanClassId[] = ['trooper', 'breacher', 'shield', 'trooper', 'trooper'];
        for (let i = 0; i < ch2Humans.length; i++) {
          if (gen !== this.runGeneration || this.humans.activeCount >= 8) return;
          const sp = this.pickSafeHumanSpawn(i, 4.5).clone();
          await this.humans.spawn(ch2Humans[i], sp, false);
        }
        const ch2Zombies: ZombieCategoryId[] = [
          'shambler',
          'sprinter',
          'spitter',
          'stalker',
          'brute',
          'sprinter'
        ];
        for (let i = 0; i < ch2Zombies.length; i++) {
          if (gen !== this.runGeneration || this.zombies.activeCount >= 18) return;
          const sp = this.pickSafeZombieSpawn(i, 5.0).clone();
          await this.zombies.spawn(ch2Zombies[i], sp);
        }

        if (gen === this.runGeneration) {
          const yardClash = new THREE.Vector3(2, this.arena.getGroundHeight(2, -4), -4);
          this.factions.emitSound(yardClash, 72, 1.9, 'INFECTED', false);
          this.factions.emitSound(yardClash, 72, 1.9, 'PURGE_CORPS', false);
        }
      } else {
        // Chapter 3 — Sektor-9 ("PROTOCOL ZERO"): Finite foundry defenders (6 Infected + 5 Purge Corps across turbines & catwalks)
        this.view.objectiveTitle = chData?.stages.stage1Title ?? 'CH III · DISABLE BOTH CATWALK SIGNAL JAMMERS';
        this.view.objectiveDetail =
          chData?.stages.stage1Detail ??
          'Climb the sloped steel ramps (+3.4m) to disable BOTH North & South Catwalk Signal Jammers [E / INTERACT].';
        this.view.objectiveText = 'CH III · JAMMERS 0/2';

        const watchmenCount = Math.min(2, this.arena.watchtowerPerches.length);
        for (let p = 0; p < watchmenCount; p++) {
          if (gen !== this.runGeneration || this.humans.activeCount >= 8) return;
          await this.humans.spawn('watchman', this.arena.watchtowerPerches[p], true);
        }
        const ch3Humans: HumanClassId[] = ['trooper', 'breacher', 'shield'];
        for (let i = 0; i < ch3Humans.length; i++) {
          if (gen !== this.runGeneration || this.humans.activeCount >= 8) return;
          const sp = this.pickSafeHumanSpawn(i, 4.5).clone();
          await this.humans.spawn(ch3Humans[i], sp, false);
        }
        const ch3Zombies: Array<{ type: ZombieCategoryId; spawnIdx: number }> = [
          { type: 'spitter', spawnIdx: 6 }, // Upper North Catwalk Spitter!
          { type: 'shambler', spawnIdx: 0 },
          { type: 'sprinter', spawnIdx: 1 },
          { type: 'stalker', spawnIdx: 2 },
          { type: 'brute', spawnIdx: 3 },
          { type: 'sprinter', spawnIdx: 4 }
        ];
        for (let i = 0; i < ch3Zombies.length; i++) {
          if (gen !== this.runGeneration || this.zombies.activeCount >= 18) return;
          const entry = ch3Zombies[i];
          const jitter = entry.spawnIdx === 6 ? 1.5 : 4.5;
          const sp = this.pickSafeZombieSpawn(entry.spawnIdx, jitter).clone();
          await this.zombies.spawn(entry.type, sp);
        }
      }
    }
  }

  private async populateBlackoutActors(): Promise<void> {
    const zTypes: ZombieCategoryId[] = [
      'stalker',
      'sprinter',
      'stalker',
      'shambler',
      'stalker',
      'spitter',
      'sprinter',
      'stalker',
      'brute'
    ];
    for (let i = 0; i < zTypes.length; i++) {
      if (this.zombies.activeCount >= 16) break;
      const sp = this.pickSafeZombieSpawn(i, 5).clone();
      await this.zombies.spawn(zTypes[i], sp);
    }
    const hTypes: HumanClassId[] = ['breacher', 'trooper', 'breacher', 'shield'];
    for (let i = 0; i < hTypes.length; i++) {
      if (this.humans.activeCount >= 7) break;
      const sp = this.pickSafeHumanSpawn(i, 5).clone();
      await this.humans.spawn(hTypes[i], sp, false);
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
    const zCap = Math.min(zCount, 14);
    for (let i = 0; i < zCap; i++) {
      if (this.zombies.activeCount >= 18) break;
      const sp = this.pickSafeZombieSpawn(i, 6).clone();
      await this.zombies.spawn(zTypes[i % zTypes.length], sp);
    }

    const hTypes: HumanClassId[] = ['trooper', 'breacher', 'shield', 'trooper', 'trooper'];
    const hCap = Math.min(hCount, 6);
    for (let i = 0; i < hCap; i++) {
      if (this.humans.activeCount >= 8) break;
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

      if (wave % 4 === 0 && this.zombies.activeCount < 18) {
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
        if (gen !== this.runGeneration || this.zombies.activeCount >= 18) return;
        const sp = this.pickSafeZombieSpawn(i, 6).clone();
        await this.zombies.spawn(pool[i % pool.length], sp);
      }

      if (wave % 3 === 0) {
        if (gen !== this.runGeneration) return;
        if (this.humans.activeCount < 8) {
          const wardenPos = this.pickSafeHumanSpawn(0, 4).clone();
          await this.humans.spawn('warden', wardenPos, false);
        }

        const breachClasses: HumanClassId[] = ['trooper', 'breacher', 'shield'];
        for (let i = 0; i < breachClasses.length; i++) {
          if (gen !== this.runGeneration || this.humans.activeCount >= 8) return;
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
          if (gen !== this.runGeneration || this.humans.activeCount >= 8) return;
          const sp = this.pickSafeHumanSpawn(i, 5).clone();
          await this.humans.spawn(hClasses[i], sp, false);
        }
      } else if (wave % 2 === 0 && this.arena.watchtowerPerches.length > 0) {
        if (gen !== this.runGeneration) return;
        if (this.humans.activeCount < 8) {
          await this.humans.spawn('watchman', this.arena.watchtowerPerches[0], true);
        }
        if (gen !== this.runGeneration) return;
        if (this.humans.activeCount < 8) {
          const sp = this.pickSafeHumanSpawn(0, 5).clone();
          await this.humans.spawn('trooper', sp, false);
        }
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
    for (let i = 0; i < this.pickups.length && spawned < count; i++) {
      const p = this.pickups[i];
      if (p.kind === 'supply' && p.collected) {
        p.collected = false;
        spawned++;
      }
    }
    while (spawned < count) {
      const pt = pts[this.waveSupplyCounter % pts.length];
      this.waveSupplyCounter++;
      this.createPickup('supply', pt, `wave_supply_${this.waveSupplyCounter}`);
      spawned++;
    }
    this.syncPickupInstances(this.elapsedSec);
  }

  private isClimaxActive(): boolean {
    return (
      this.view.extractionActive ||
      this.view.uplinkActive ||
      this.view.activeEndingMode === 'scorched_earth'
    );
  }

  private countNonBossZombies(): number {
    let n = 0;
    for (let i = 0; i < this.zombies.agents.length; i++) {
      const a = this.zombies.agents[i];
      if (a.alive && !a.spec.isBoss) n++;
    }
    return n;
  }

  private countNonBossHumans(): number {
    let n = 0;
    for (let i = 0; i < this.humans.agents.length; i++) {
      const a = this.humans.agents[i];
      if (a.alive && !a.spec.isBoss) n++;
    }
    return n;
  }

  /**
   * Trims the farthest non-boss minions from `focusPos` during Dual-Boss Extraction / Ending Climax
   * so active non-boss minions immediately respect MAX_ACTIVE_ZOMBIES_CLIMAX (8) and
   * MAX_ACTIVE_HUMANS_CLIMAX (4), leaving headroom for Specimen-0 + Commander Vance (14 actors max -> <= 100 DC).
   */
  private enforceClimaxMinionCaps(
    focusPos: THREE.Vector3,
    maxNonBossZ = MAX_ACTIVE_ZOMBIES_CLIMAX,
    maxNonBossH = MAX_ACTIVE_HUMANS_CLIMAX
  ): void {
    const zTarget = Math.max(0, maxNonBossZ);
    const hTarget = Math.max(0, maxNonBossH);

    while (this.countNonBossZombies() > zTarget) {
      let farthestIdx = -1;
      let farthestDistSq = -1;
      for (let i = 0; i < this.zombies.agents.length; i++) {
        const z = this.zombies.agents[i];
        if (!z.alive || z.spec.isBoss) continue;
        const dx = z.position.x - focusPos.x;
        const dz = z.position.z - focusPos.z;
        const dSq = dx * dx + dz * dz;
        if (dSq > farthestDistSq) {
          farthestDistSq = dSq;
          farthestIdx = i;
        }
      }
      if (farthestIdx < 0) break;
      const victim = this.zombies.agents[farthestIdx];
      victim.alive = false;
      victim.actor.alive = false;
      victim.deathTimer = 0;
      victim.rigged.root.visible = false;
    }

    while (this.countNonBossHumans() > hTarget) {
      let farthestIdx = -1;
      let farthestDistSq = -1;
      for (let i = 0; i < this.humans.agents.length; i++) {
        const h = this.humans.agents[i];
        if (!h.alive || h.spec.isBoss) continue;
        const dx = h.position.x - focusPos.x;
        const dz = h.position.z - focusPos.z;
        const dSq = dx * dx + dz * dz;
        if (dSq > farthestDistSq) {
          farthestDistSq = dSq;
          farthestIdx = i;
        }
      }
      if (farthestIdx < 0) break;
      const victim = this.humans.agents[farthestIdx];
      victim.alive = false;
      victim.actor.alive = false;
      victim.deathTimer = 0;
      victim.rigged.root.visible = false;
      if (victim.laserLine) victim.laserLine.visible = false;
    }
  }

  public triggerExtractionClimax(player: PlayerController): void {
    if (this.view.extractionActive) return;
    const isStory = this.isStoryCampaignMode();
    const isBlackout = this.mode === 'blackout_containment';
    const holdDur = isStory
      ? STORY_FINALE_EXTRACTION_DURATION_SEC
      : isBlackout
      ? BLACKOUT_EXTRACTION_DURATION_SEC
      : EXTRACTION_DURATION_SEC;

    this.view.extractionActive = true;
    this.view.storyAct = 3;
    this.view.extractionTotal = holdDur;
    this.view.extractionTimer = holdDur;
    this.view.chopperAltitude = 36;
    this.finaleSpecimenSpawned = false;
    this.finaleWardenSpawned = false;
    this.finaleSpecimenKilled = false;
    this.finaleWardenKilled = false;
    this.finaleBossesEliminated = false;
    this.finaleCountdownBannerFired = false;
    this.audio.playFlareToss();

    // Trim distant non-boss minions cleanly so Dual-Boss Climax holds <= 8Z + 4H + 2 Bosses (14 actors total, <= 100 DC!)
    if (isStory) {
      this.enforceClimaxMinionCaps(this.arena.helipadCenter, 4, 2);
    } else {
      this.enforceClimaxMinionCaps(this.arena.helipadCenter);
    }

    // 85m acoustic beacon draws BOTH Specimen-0 AND Commander Vance's Purge Corps intercept squad!
    this.factions.emitSound(this.arena.helipadCenter, 85, 2.2, 'PLAYER_IMMUNE', true);
    const padY = this.arena.getGroundHeight(this.arena.helipadCenter.x, this.arena.helipadCenter.z);
    this._flareOrigin.set(this.arena.helipadCenter.x, padY + 0.4, this.arena.helipadCenter.z);
    this._flareVel.set(0, 4.5, 0);
    this.vfx.spawnFlare(this._flareOrigin, this._flareVel, false, true, 'flare');

    if (isBlackout) {
      this.view.objectiveTitle = `HOLD MEDEVAC LZ — ${holdDur}s BLACKOUT EXTRACTION`;
      this.view.objectiveDetail =
        'Medevac inbound through the blackout! Hold the courtyard pad against Stalker packs and Purge breachers!';
      this.view.objectiveText = `MEDEVAC ${holdDur}s`;
      this.fireMilestoneBanner('MEDEVAC INBOUND', `HOLD COURTYARD LZ FOR ${holdDur} SECONDS`, '#f59e0b');
      this.emitRadio(
        `[MEDEVAC-05 PILOT · RADIO] Power beacons locked! Descending to Courtyard LZ — hold perimeter for ${holdDur} seconds!`,
        'MEDEVAC-05 PILOT · RADIO',
        true,
        true,
        'pilot_inbound'
      );
    } else if (isStory) {
      const ch3 = this.getChapterData(3);
      const act3 = storyData.coreSpine[2];
      this.view.objectiveTitle =
        ch3?.stages.stage3Title ?? 'CH III · PROTOCOL ZERO — DEFEAT VANCE & SPECIMEN-0';
      this.view.objectiveDetail =
        ch3?.stages.stage3Detail ??
        'Eliminate Commander Vance & Specimen-0 OR survive the 45-second airlift countdown to choose your ending!';
      this.view.objectiveText = `EVAC ${holdDur}s · DEFEAT BOSSES`;
      this.fireMilestoneBanner(
        'PROTOCOL ZERO · FINAL STAND',
        `DEFEAT VANCE & SPECIMEN-0 OR HOLD LZ (${holdDur}s)`,
        '#ef4444'
      );
      this.emitRadio(act3.radioCue, 'EVAC-09 PILOT · RADIO', true, true, 'pilot_inbound');
    } else {
      const act3 = storyData.coreSpine[2];
      this.view.objectiveTitle = 'HOLD EXTRACTION LZ — EVAC INBOUND';
      this.view.objectiveDetail = act3.objective;
      this.view.objectiveText = `EVAC HOLD ${holdDur}s`;
      this.fireMilestoneBanner('EXTRACTION FLARE LIT', `HOLD HELIPAD LZ FOR ${holdDur} SECONDS`, '#f59e0b');
      this.emitRadio(act3.radioCue, 'EVAC-09 PILOT · RADIO', true, true, 'pilot_inbound');
    }
    this.view.objectiveProgress = 0;

    const gen = this.runGeneration;
    if (!this.bossSpawned && this.zombies.activeCount < 18) {
      this.bossSpawned = true;
      void this.zombies.spawn('specimen0', this.pickSafeZombieSpawn(0, 5).clone(), true).then((ag) => {
        if (gen !== this.runGeneration) return;
        if (ag) this.finaleSpecimenSpawned = true;
      });
    } else if (this.isBossAlive('specimen0')) {
      this.finaleSpecimenSpawned = true;
    }

    if (!this.wardenSpawned && this.humans.activeCount < 8) {
      this.wardenSpawned = true;
      void this.humans.spawn('warden', this.pickSafeHumanSpawn(0, 5).clone(), false).then((ag) => {
        if (gen !== this.runGeneration) return;
        if (ag) this.finaleWardenSpawned = true;
      });
    } else if (this.isBossAlive('warden')) {
      this.finaleWardenSpawned = true;
    }

    // Story Campaign Finale finite honor guard: strictly 4 Sprinters + 2 Breachers (ZERO further timed respawns!)
    if (isStory) {
      let nonBossZ = this.countNonBossZombies();
      for (let i = 0; i < 4; i++) {
        if (nonBossZ >= MAX_ACTIVE_ZOMBIES_CLIMAX || this.zombies.activeCount + i >= 18) break;
        nonBossZ++;
        void this.zombies.spawn('sprinter', this.pickSafeZombieSpawn(i + 1, 5).clone(), true);
      }
      let nonBossH = this.countNonBossHumans();
      for (let i = 0; i < 2; i++) {
        if (nonBossH >= MAX_ACTIVE_HUMANS_CLIMAX || this.humans.activeCount + i >= 7) break;
        nonBossH++;
        void this.humans.spawn('breacher', this.pickSafeHumanSpawn(i + 1, 5).clone(), false);
      }
    }

    player.flares = Math.max(player.flares, 2);
  }

  private getEndingEpilogue(endingId: BranchingEndingId, fallback: string): string {
    const charNarr = this.getCharacterNarrative(this.activeSurvivorId);
    const custom = charNarr?.epilogues?.[endingId];
    return custom && custom.length > 0 ? custom : fallback;
  }

  public selectBranchingEnding(endingId: BranchingEndingId): void {
    const found = storyData.modules.mod_branching_endings.endings.find((e) => e.id === endingId);
    this.view.endingChoicesAvailable = false;
    this.view.activeEndingMode = endingId;

    if (endingId === 'cold_escape') {
      const title = found ? `ENDING: ${found.title.toUpperCase()}` : 'ENDING: COLD ESCAPE';
      const epilogue = this.getEndingEpilogue(
        'cold_escape',
        found?.summary ?? `You boarded EVAC-09 and escaped ${this.arena.name} before dawn sterilization.`
      );
      this.finalizeVictory(title, epilogue, 'EXTRACTED — COLD ESCAPE');
      return;
    }

    if (endingId === 'broadcast_truth') {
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
      this.fireMilestoneBanner('BROADCASTING TRUTH', `HOLD UPLINK LZ FOR ${UPLINK_DURATION_SEC} SECONDS`, '#38bdf8');
      this.emitRadio(
        `[DR. VOSS · RADIO] Carrier wave locked! Hold the LZ for ${UPLINK_DURATION_SEC} seconds while my ledger floods every open channel!`,
        'DR. VOSS · RADIO',
        true,
        true
      );

      // Single finite uplink assault squad (zero infinite respawn loop in Story Campaign!)
      this.enforceClimaxMinionCaps(
        this.arena.helipadCenter,
        MAX_ACTIVE_ZOMBIES_CLIMAX - 3,
        MAX_ACTIVE_HUMANS_CLIMAX - 2
      );
      let nonBossZ = this.countNonBossZombies();
      for (let i = 0; i < 3; i++) {
        if (nonBossZ >= MAX_ACTIVE_ZOMBIES_CLIMAX || this.zombies.activeCount + i >= 18) break;
        nonBossZ++;
        void this.zombies.spawn('sprinter', this.pickSafeZombieSpawn(i, 6).clone(), true);
      }
      const hWave: HumanClassId[] = ['trooper', 'breacher'];
      let nonBossH = this.countNonBossHumans();
      for (let i = 0; i < hWave.length; i++) {
        if (nonBossH >= MAX_ACTIVE_HUMANS_CLIMAX || this.humans.activeCount + i >= 7) break;
        nonBossH++;
        void this.humans.spawn(hWave[i], this.pickSafeHumanSpawn(i, 5).clone(), false);
      }
      return;
    }

    // Ending 3: Scorched Earth — Eliminate BOTH Specimen-0 AND Commander Vance!
    const hasSpecimen = this.isBossAlive('specimen0');
    const hasWarden = this.isBossAlive('warden');

    // If the player ALREADY eliminated BOTH bosses during the Stage 3 climax, honor their victory immediately!
    if (this.finaleBossesEliminated || (!hasSpecimen && this.finaleSpecimenKilled && !hasWarden && this.finaleWardenKilled)) {
      const title = found ? `ENDING: ${found.title.toUpperCase()}` : 'ENDING: SCORCHED EARTH';
      const epilogue = this.getEndingEpilogue(
        'scorched_earth',
        found?.summary ?? 'Both Specimen-0 and Commander Vance eliminated. Directive 9 is broken.'
      );
      this.finalizeVictory(title, epilogue, 'DIRECTIVE 9 SHATTERED');
      return;
    }

    this.view.objectiveTitle = 'SCORCHED EARTH — ELIMINATE BOTH APEX BOSSES';
    this.view.objectiveDetail =
      'Kill BOTH Specimen-0 and Commander Vance ("The Warden") to permanently shatter Directive 9!';
    this.view.objectiveProgress = 0;
    this.audio.playBossAlert();
    this.fireMilestoneBanner('SCORCHED EARTH', 'ELIMINATE REMAINING APEX BOSS TARGETS', '#ef4444');
    this.emitRadio(
      '[EVAC-09 PILOT · RADIO] Holding hover above the crane yard! Eliminate Specimen-0 and Commander Vance to finish Directive 9!',
      'EVAC-09 PILOT · RADIO',
      true,
      true
    );

    this.enforceClimaxMinionCaps(this.arena.helipadCenter);

    this.scorchedSpecimenSpawned = hasSpecimen || this.finaleSpecimenKilled;
    this.scorchedWardenSpawned = hasWarden || this.finaleWardenKilled;
    this.scorchedRetryTimer = 0.5;
    const gen = this.runGeneration;

    if (!hasSpecimen && !this.finaleSpecimenKilled) {
      void this.zombies.spawn('specimen0', this.pickSafeZombieSpawn(0, 5).clone(), true).then((ag) => {
        if (gen !== this.runGeneration) return;
        if (ag) this.scorchedSpecimenSpawned = true;
      });
    }
    if (!hasWarden && !this.finaleWardenKilled) {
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
      const title = found ? `ENDING: ${found.title.toUpperCase()}` : 'ENDING: SCORCHED EARTH';
      const epilogue = this.getEndingEpilogue(
        'scorched_earth',
        found?.summary ?? 'Both Specimen-0 and Commander Vance eliminated. Directive 9 is broken.'
      );
      this.finalizeVictory(title, epilogue, 'DIRECTIVE 9 SHATTERED');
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

    this.emitRadio(storyData.modules.mod_scavenger_truce.distressCall, 'CIVILIAN RADIO', true);
    this.setConvoyBeaconVisible(true, convoyPos);
    this.vfx.spawnShockwaveRing(convoyPos, 6.5, 0x32ff76, 0.9);
    this.audio.playFlareToss(convoyPos);

    this.factions.emitSound(convoyPos, 42, 1.35, 'PLAYER_IMMUNE', true);
    if (this.humans.activeCount < 6) {
      void this.humans.spawn('trooper', this.pickSafeHumanSpawn(0, 4).clone(), false);
      if (this.humans.activeCount < 5) {
        void this.humans.spawn('breacher', this.pickSafeHumanSpawn(1, 4).clone(), false);
      }
    }

    const spawns: Promise<ZombieAgent | null>[] = [];
    for (let i = 0; i < 4; i++) {
      if (this.zombies.activeCount + i >= 18) break;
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
    if (this.view.victory || this.endingCutscenePlaying || !player.alive) return;
    this.lastPlayerRef = player;
    this.elapsedSec += dt;
    if (this.transitCooldown > 0) {
      this.transitCooldown = Math.max(0, this.transitCooldown - dt);
    }

    // Fallback kill-drop sweep (catches any death path not already handled by kill callbacks -> 0 missed drops!)
    this.processNewlyDeadHumans();
    this.processNewlyDeadZombies();

    // 0. Solo Survivor Personal Stakes internal monologue (uses survivor's own distinct Edge Neural TTS clip!)
    if (this.survivorStakesQueued && !this.survivorStakesPlayed && this.elapsedSec >= 2.2) {
      this.survivorStakesPlayed = true;
      const liveId = player.profile.id || this.activeSurvivorId;
      this.activeSurvivorId = liveId;
      const briefs = storyData.modules.mod_survivor_stakes.briefings as Record<string, string>;
      const line = briefs[liveId];
      if (line) {
        const charNarr = this.getCharacterNarrative(liveId);
        const stakeClipId = `${normalizeSurvivorClipPrefix(liveId)}_stake`;
        this.emitRadio(line, charNarr?.callsign ?? player.profile.callsign, true, false, stakeClipId);
      }
    }

    // 0a. District Zone Tracking (zero allocations!)
    const zone = this.arena.getZoneAt ? this.arena.getZoneAt(player.position.x, player.position.z) : null;
    if (zone && zone.id !== this.currentZone?.id) {
      this.currentZone = zone;
      this.view.currentZoneName = zone.name;
      this.view.currentZoneSubtitle = zone.subtitle;
      this.onZoneChange?.(zone);
    }

    // 0b. Auto-enter Unlocked East Sector Transit Gate when walking within 3.2m (smooth for mobile & desktop!)
    const gate = this.arena.transitGate;
    if (gate && gate.unlocked && gate.targetArenaId && !this.transitRequested && this.transitCooldown <= 0) {
      const gx = gate.position.x - player.position.x;
      const gz = gate.position.z - player.position.z;
      const gy = Math.abs(gate.position.y - player.position.y);
      if (gx * gx + gz * gz < 3.2 * 3.2 && gy < 2.4) {
        this.requestTransitThroughGate();
        return;
      }
    }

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

    // 2. Tick 25s Armory Crate respawns + collect & animate batched InstancedMesh Pickups (<= 5 DC total!)
    const pBridge = player as PlayerAmmoBridge;
    for (let i = 0; i < this.pickups.length; i++) {
      const p = this.pickups[i];
      if (p.collected) {
        if (p.isArmoryCrate) {
          const nextTimer = (p.respawnTimer ?? ARMORY_CRATE_RESPAWN_SEC) - dt;
          if (nextTimer <= 0) {
            p.collected = false;
            p.respawnTimer = 0;
            this.vfx.spawnShockwaveRing(p.pos, 3.2, 0xf2c22e, 0.5);
          } else {
            p.respawnTimer = nextTimer;
          }
        }
        continue;
      }

      const dx = p.pos.x - player.position.x;
      const dz = p.pos.z - player.position.z;
      const dy = Math.abs(p.baseY - player.position.y);
      if (dx * dx + dz * dz < 2.6 * 2.6 && dy < 2.2) {
        p.collected = true;
        if (p.kind === 'supply') {
          player.grantSupplyPack();
          this.view.score += 100;
        } else if (p.kind === 'ammo') {
          if (p.isArmoryCrate) {
            p.respawnTimer = ARMORY_CRATE_RESPAWN_SEC;
          }
          const toastLabel = p.isArmoryCrate ? '+AMMO RESUPPLIED · ARMORY CRATE' : '+AMMO RESUPPLIED';
          if (typeof pBridge.grantAmmoPack === 'function') {
            pBridge.grantAmmoPack(p.isArmoryCrate ? 1.0 : 0.45, true, toastLabel);
          } else {
            player.grantCrateDrop('ammo');
            if (p.isArmoryCrate) {
              player.grantCrateDrop('ammo');
            }
            player.onStatusToast?.(toastLabel);
          }
          this.vfx.spawnBurst(p.pos, 0xf2c22e, 8, 3.6, 0.8);
          this.view.score += p.isArmoryCrate ? 50 : 75;
        } else if (p.kind === 'medkit') {
          player.grantCrateDrop('medkit');
          this.view.score += 75;
        } else if (p.kind === 'biodrive') {
          this.view.bioDrivesCollected++;
          this.view.score += 450;
          this.audio.playPickup();

          if (this.isStoryCampaignMode() && this.activeChapter === 2) {
            this.triggerPersonalMidChapterBeat();
            if (this.isTerminalActivated('s7_scanner_relay')) {
              this.unlockChapter2Gate();
            } else {
              this.view.objectiveProgress = 0.5;
              this.view.objectiveTitle = 'CH II · SABOTAGE YELLOW ZONE BIO-SCANNER RELAY';
              this.view.objectiveDetail =
                'Red Zone Bio-Drive secured! Now sabotage the Yellow Zone Bio-Scanner Relay to open the Sektor-9 Rail Spur.';
              this.view.objectiveText = 'CH II · SABOTAGE RELAY';
              this.fireMilestoneBanner('BIO-DRIVE SECURED', 'SABOTAGE YELLOW ZONE BIO-SCANNER RELAY', '#f59e0b');
              this.emitRadio(
                '[DR. VOSS · RADIO] Encrypted Freight Bio-Drive secured! Now sabotage the Yellow Zone Bio-Scanner Relay to unlock the Sektor-9 Freight Gate!',
                'DR. VOSS · RADIO',
                true,
                false,
                'voss_ch2'
              );
            }
          } else {
            this.emitRadio(
              `[DR. VOSS · RADIO] Bio-Drive ${this.view.bioDrivesCollected} of ${this.view.bioDrivesTotal} secured!`,
              'DR. VOSS · RADIO',
              true
            );
            if (!this.view.extractionActive) {
              this.view.objectiveProgress = THREE.MathUtils.clamp(
                this.view.bioDrivesCollected / Math.max(1, this.view.bioDrivesTotal),
                0,
                1
              );
            }
            if (this.view.bioDrivesCollected >= this.view.bioDrivesTotal) {
              this.view.objectiveTitle = 'REACH EXTRACTION LZ TO IGNITE FLARE';
              this.view.objectiveDetail =
                'All Bio-Drives recovered! Sprint to the Extraction Helipad (Green Beacons).';
              this.view.objectiveText = 'REACH EXTRACTION LZ';
              this.fireMilestoneBanner('ALL BIO-DRIVES SECURED', 'REACH EXTRACTION LZ & IGNITE FLARE', '#34d399');
            } else {
              this.view.objectiveTitle = `RECOVER BIO-DRIVES — ${this.view.bioDrivesCollected}/${this.view.bioDrivesTotal}`;
              this.view.objectiveText = `BIO-DRIVES ${this.view.bioDrivesCollected}/${this.view.bioDrivesTotal}`;
              this.fireMilestoneBanner(
                `BIO-DRIVE ${this.view.bioDrivesCollected}/${this.view.bioDrivesTotal}`,
                `${this.view.bioDrivesTotal - this.view.bioDrivesCollected} ENCRYPTED DRIVE(S) REMAINING`,
                '#22d3ee'
              );
            }
          }
        } else if (p.kind === 'radiolog') {
          this.view.radioLogsCollected++;
          this.view.score += 250;
          this.audio.playPickup();
          const logIdx = p.logIndex ?? 0;
          const logText = storyData.modules.mod_ghost_broadcast.logs[logIdx];
          if (logText) {
            this.emitRadio(logText, 'DR. VOSS · RADIO', true, false, logIdx === 0 ? 'voss_log1' : undefined);
          }
        }
      }
    }
    this.syncPickupInstances(timeSec);

    // 3. Optional Side Event: Trapped Convoy Distress (Scavenge & Extraction only so Story Campaign stays strictly finite!)
    if (
      this.modules.mod_scavenger_truce &&
      !this.convoyEventTriggered &&
      this.elapsedSec > 24 &&
      this.mode === 'scavenge_extraction'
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
          this.view.convoyEventActive = false;
          this.setConvoyBeaconVisible(false);
          this.view.score += 350;
          this.audio.playPickup();
          this.createPickup('supply', this.view.convoyPos, 'convoy_reward_supply');
          this._convoyDropOffset.set(this.view.convoyPos.x + 1.35, this.view.convoyPos.y, this.view.convoyPos.z);
          this.createPickup('medkit', this._convoyDropOffset, 'convoy_reward_medkit');
          const rewardCall =
            (storyData.modules.mod_scavenger_truce as { rewardCall?: string }).rewardCall ??
            '[CIVILIAN CONVOY · RADIO] Sprinters down! Dropping our heavy ammo & trauma cache — stay alive out there!';
          this.emitRadio(rewardCall, 'CIVILIAN CONVOY · RADIO', true);
        }
      }
    }

    // 4. Mode-specific spawn & objective progression
    this.spawnTimer -= dt;
    if (this.mode === 'crossfire_sandbox') {
      if (this.spawnTimer <= 0) {
        this.spawnTimer = 2.4;
        const zTarget = Math.min(18, this.sandboxTargetZombies);
        const hTarget = Math.min(8, this.sandboxTargetHumans);
        if (this.zombies.activeCount < zTarget) {
          const zTypes: ZombieCategoryId[] = ['shambler', 'sprinter', 'spitter', 'stalker', 'brute'];
          const zPick = zTypes[Math.floor(Math.random() * zTypes.length)];
          void this.zombies.spawn(zPick, this.pickSafeZombieSpawn(undefined, 6).clone());
        }
        if (this.humans.activeCount < hTarget) {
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

      if (!this.waveSpawning && this.zombies.activeCount === 0 && this.humans.activeCount === 0 && this.spawnTimer <= 0) {
        this.view.score += 250 * this.view.wave;
        this.view.wave++;
        this.view.waveNumber = this.view.wave;
        this.spawnTimer = 3.5;
        this.view.objectiveTitle = `VERTICAL SIEGE — WAVE ${this.view.wave}`;
        this.view.objectiveText = `WAVE ${this.view.wave} INBOUND`;
        this.view.objectiveProgress = 0;
        this.fireMilestoneBanner('WAVE CLEARED', `WAVE ${this.view.wave} INBOUND — SUPPLIES DROPPED`, '#f59e0b');
        this.emitRadio(
          `[AEGIS INTERCOM] Wave ${this.view.wave} inbound — two supply crates replenished!`,
          'AEGIS INTERCOM',
          true
        );
        player.grantSupplyPack();
        this.respawnBetweenWaveSupplies(2);
        void this.spawnWaveActors(this.view.wave);
      }
    } else if (this.isStoryCampaignMode()) {
      // TRUE HALO-STYLE FINITE STORY CAMPAIGN:
      // ZERO endless timed respawns! Only step-on/interact Helipad Flare trigger when ready for Stage 3 Finale!
      const hc = this.arena.helipadCenter;
      const horizDistToPad = Math.hypot(player.position.x - hc.x, player.position.z - hc.z);
      const vertDistToPad = Math.abs(player.position.y - hc.y);

      if (this.isReadyForExtractionClimax() && horizDistToPad < 11.5 && vertDistToPad < 3.6) {
        this.triggerExtractionClimax(player);
      }
    } else {
      // Blackout Containment or Scavenge & Extraction (continuous pressure survival modes)
      const hc = this.arena.helipadCenter;
      const horizDistToPad = Math.hypot(player.position.x - hc.x, player.position.z - hc.z);
      const vertDistToPad = Math.abs(player.position.y - hc.y);

      if (this.isReadyForExtractionClimax() && horizDistToPad < 11.5 && vertDistToPad < 3.6) {
        this.triggerExtractionClimax(player);
      }

      const climaxActive =
        this.view.extractionActive ||
        this.view.uplinkActive ||
        this.view.activeEndingMode === 'scorched_earth';
      if (this.spawnTimer <= 0 && (climaxActive || this.view.phase !== 'SCAVENGE_BREATHER')) {
        const isBlackout = this.mode === 'blackout_containment';
        this.spawnTimer = climaxActive ? 3.8 : isBlackout ? 5.2 : 6.8;
        const zCap = climaxActive ? 13 : isBlackout ? 11 : 9;
        const hCap = climaxActive ? 6 : 4;
        if (this.zombies.activeCount < zCap && this.zombies.activeCount < 18) {
          const zTypes: ZombieCategoryId[] = isBlackout
            ? ['stalker', 'stalker', 'sprinter', 'shambler', 'spitter']
            : this.view.uplinkActive
            ? ['sprinter', 'sprinter', 'stalker', 'spitter', 'brute']
            : ['shambler', 'sprinter', 'spitter', 'stalker', 'brute'];
          void this.zombies.spawn(
            zTypes[Math.floor(Math.random() * zTypes.length)],
            this.pickSafeZombieSpawn(undefined, 5).clone()
          );
        }
        if (this.humans.activeCount < hCap && this.humans.activeCount < 8) {
          const hTypes: HumanClassId[] = isBlackout
            ? ['breacher', 'breacher', 'trooper', 'shield']
            : ['trooper', 'breacher', 'shield'];
          void this.humans.spawn(
            hTypes[Math.floor(Math.random() * hTypes.length)],
            this.pickSafeHumanSpawn(undefined, 5).clone(),
            false
          );
        }
      }
    }

    // 5. Extraction Countdown, Animated UH-60 Descent, Boss Elimination Check & Active Branching Ending Climax!
    if (this.view.extractionActive) {
      this.chopperAudioTimer -= dt;
      if (this.chopperAudioTimer <= 0) {
        this.chopperAudioTimer = 0.14;
        this.audio.playChopperPulse(this.arena.helipadCenter);
      }

      if (this.view.activeEndingMode === 'none') {
        // Story Campaign Finale early win path: eliminating BOTH Specimen-0 & Commander Vance immediately completes extraction!
        if (
          this.isStoryCampaignMode() &&
          !this.finaleBossesEliminated &&
          this.finaleSpecimenSpawned &&
          this.finaleWardenSpawned &&
          !this.isBossAlive('specimen0') &&
          !this.isBossAlive('warden')
        ) {
          this.finaleBossesEliminated = true;
          this.finaleSpecimenKilled = true;
          this.finaleWardenKilled = true;
          this.view.extractionTimer = 0;
          this.view.objectiveProgress = 1;
          this.view.chopperAltitude = 1.9;
          this.view.objectiveText = 'CHOOSE YOUR ENDING';
          this.fireMilestoneBanner('APEX BOSSES ELIMINATED', 'EVAC-09 TOUCHDOWN — CHOOSE YOUR ENDING', '#34d399');
          this.emitRadio(
            '[EVAC-09 PILOT · RADIO] Both Commander Vance and Specimen-0 are down! Touching down on the East Crane pad — make your call!',
            'EVAC-09 PILOT · RADIO',
            true,
            true,
            'pilot_touchdown'
          );
          if (this.modules.mod_branching_endings) {
            this.view.endingChoicesAvailable = true;
          } else {
            this.finalizeVictory(
              'CAMPAIGN VICTORY — PROTOCOL ZERO',
              this.getEndingEpilogue(
                'scorched_earth',
                'Commander Vance and Specimen-0 eliminated. EVAC-09 extracted you from Sektor-9 as Directive 9 collapsed.'
              ),
              'CAMPAIGN COMPLETE'
            );
          }
          this.arena.updateVisuals(timeSec, this.view.chopperAltitude, this.view.extractionActive);
          return;
        }

        this.view.extractionTimer = Math.max(0, this.view.extractionTimer - dt);
        const prog = 1 - this.view.extractionTimer / Math.max(1, this.view.extractionTotal);
        this.view.objectiveProgress = THREE.MathUtils.clamp(prog, 0, 1);
        this.view.chopperAltitude = THREE.MathUtils.lerp(36, 1.9, Math.min(1, prog * 1.05));

        const hc = this.arena.helipadCenter;
        const distToPad = Math.hypot(player.position.x - hc.x, player.position.z - hc.z);
        this.view.objectiveText =
          this.view.extractionTimer > 0
            ? `EVAC ${Math.ceil(this.view.extractionTimer)}s`
            : 'BOARD EVAC AT LZ';

        if (this.view.extractionTimer <= 0 && !this.finaleCountdownBannerFired) {
          this.finaleCountdownBannerFired = true;
          this.fireMilestoneBanner('EVAC-09 TOUCHDOWN', 'STEP ONTO HELIPAD LZ TO EXTRACT', '#34d399');
          this.emitRadio(
            '[EVAC-09 PILOT · RADIO] Skids down on East Crane Helipad! Get to the LZ now!',
            'EVAC-09 PILOT · RADIO',
            true,
            true,
            'pilot_touchdown'
          );
        }

        if (this.view.extractionTimer <= 0 && distToPad < 16.0) {
          if (this.modules.mod_branching_endings && this.isStoryCampaignMode()) {
            this.view.endingChoicesAvailable = true;
          } else if (this.mode === 'blackout_containment') {
            this.finalizeVictory(
              'BLACKOUT CONTAINMENT CLEARED',
              `All ${this.arena.terminals.length} power breakers restored under blackout assault. MEDEVAC airlifted ${player.profile.callsign} cleanly out of ${this.arena.name}!`,
              'MEDEVAC COMPLETE'
            );
          } else {
            this.finalizeVictory(
              'EXTRACTION SUCCESSFUL',
              `EVAC cleared ${this.arena.name} with all ${this.view.bioDrivesTotal} encrypted immunity Bio-Drives intact.`,
              'EXTRACTED'
            );
          }
        }
      } else if (this.view.activeEndingMode === 'broadcast_truth' && this.view.uplinkActive) {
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
          const title = found ? `ENDING: ${found.title.toUpperCase()}` : 'ENDING: BROADCAST THE TRUTH';
          const epilogue = this.getEndingEpilogue(
            'broadcast_truth',
            found?.summary ??
              "Dr. Voss's encrypted immunity proof broadcast across all global channels before EVAC liftoff."
          );
          this.finalizeVictory(title, epilogue, 'BROADCAST COMPLETE');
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

    // 4. Tactical Ammo Can Drop / Armory Crate — single merged vertex-colored BufferGeometry (high-visibility golden glow!)
    const ammoGeom = mergePickupParts([
      xformPickupGeom(new THREE.BoxGeometry(0.5, 0.3, 0.3), 0, 0.19, 0, 0, 0, 0, 0x5c6844),
      xformPickupGeom(new THREE.BoxGeometry(0.52, 0.08, 0.12), 0, 0.36, 0, 0, 0, 0, 0xffcc38),
      xformPickupGeom(new THREE.TorusGeometry(0.5, 0.032, 6, 20), 0, 0.04, 0, Math.PI / 2, 0, 0, 0xffd23a)
    ]);
    const ammoMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      emissive: 0x9c7208,
      emissiveIntensity: 0.68,
      roughness: 0.44,
      metalness: 0.36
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
      this._pickupScale.setScalar(p.isArmoryCrate ? 1.28 : 1.0);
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
    this.clearAllTimers();
    this.audio.stopVoice?.();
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
