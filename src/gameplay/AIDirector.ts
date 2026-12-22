import * as THREE from 'three';
import storyData from '../data/storyModules.json';
import { unlockSurvivor } from '../config/characters';
import type { HumanClassId, ZombieCategoryId } from '../config/enemies';
import {
  HARD_PERF_LIMITS,
  detectMobileDevice,
  getThermalPreset,
  type ThermalPreset,
  type ThermalPresetId
} from '../config/thermalPresets';
import { WEAPONS } from '../config/weapons';
import type { AudioManager } from '../engine/AudioManager';
import type { VFXPool } from '../engine/ObjectPool';
import type { PhysicsWorld } from '../engine/PhysicsWorld';
import type {
  ArenaData,
  ArenaId,
  ArenaTerminal,
  ArenaZone,
  GameModeId
} from '../world/ArenaTypes';
import {
  buildAmmoCanPickupGeometry,
  buildBioDrivePickupGeometry,
  buildEncryptedIntelPackGeometry,
  buildMedkitPickupGeometry,
  buildRadioLogPickupGeometry,
  buildSupplyCachePickupGeometry,
  buildVaccineVialCryoPickupGeometry,
  createPickupSurfaceTexture
} from '../world/PropGeometry';
import type { FactionMatrix } from './FactionMatrix';
import type { HumanSquadManager } from './HumanSquadAI';
import type { PlayerController } from './PlayerController';
import type { ZombieAgent, ZombieManager } from './ZombieAI';

export type { GameModeId } from '../world/ArenaTypes';

export type StoryModuleKey = keyof typeof storyData.modules;

export type BranchingEndingId = 'cold_escape' | 'broadcast_truth' | 'scorched_earth';

export type PickupKind = 'supply' | 'biodrive' | 'radiolog' | 'ammo' | 'medkit' | 'intel' | 'vial';

export type CombatPowerUpKind = 'overdrive' | 'double_damage' | 'max_ammo_armor';

export type KillMedalTier = 'double' | 'triple' | 'rampage' | 'headshot' | 'boss';

export type SurvivorCalloutKind = 'killstreak' | 'boss' | 'lowhp' | 'breach';

export interface PlayerKillInfo {
  isHeadshot?: boolean;
  isBoss?: boolean;
  isSlideKill?: boolean;
  victimName?: string;
  victimFaction?: string;
}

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
  kind: 'terminal' | 'drive' | 'gate' | 'lz' | 'boss' | 'waypoint';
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
  playKillMedal?: (tier: KillMedalTier) => void;
  playPowerUp?: () => void;
  playOverclock?: () => void;
  playSurvivorCallout?: (survivorId: string, kind: SurvivorCalloutKind) => void;
  setMusicIntensity?: (level: number) => void;
};

type PlayerCombatBridge = PlayerController & {
  grantAmmoPack?: (fraction?: number, showToast?: boolean, toastLabel?: string) => void;
  topUpAmmoToMin?: (minRatio: number) => void;
  refillGrenades?: (frags: number, smokes: number) => void;
  isLowAmmo?: boolean;
  upgradeActiveWeaponOverclock?: () => 0 | 1 | 2;
  grantPowerUp?: (kind: CombatPowerUpKind) => void;
  grantArmorPlates?: (amount: number) => void;
  weaponOverclockLevel?: number;
  overdriveTimer?: number;
  doubleDamageTimer?: number;
};

function normalizeSurvivorClipPrefix(
  survivorId: string
): 'marcus' | 'elena' | 'leo' | 'talia' | 'jax' | 'clara' {
  const lower = survivorId.toLowerCase();
  if (lower === 'elena' || lower === 'leo' || lower === 'talia' || lower === 'jax' || lower === 'clara') {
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
  if (
    upper.includes('ELENA') ||
    upper.includes('SENTRY') ||
    upper.includes('TALIA') ||
    upper.includes('DOC') ||
    upper.includes('CLARA') ||
    upper.includes('CATALYST') ||
    upper.includes('REYES')
  ) {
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
  return activeSurvivorId === 'elena' || activeSurvivorId === 'talia' || activeSurvivorId === 'clara'
    ? 'player_female'
    : 'player_male';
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

const PICKUP_KINDS: readonly PickupKind[] = ['supply', 'biodrive', 'radiolog', 'ammo', 'medkit', 'intel', 'vial'];
const MAX_PICKUP_INSTANCES_PER_KIND = 32;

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
  /** Optional Combat Power-Up payload riding on a zero-extra-DC pooled 'supply' InstancedMesh slot. */
  powerUpKind?: CombatPowerUpKind;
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
  // Wave-2 Combat Medals, Weapon Overclock, Power-Ups, Adaptive Music & Mode Telemetry
  comboMultiplier: number;
  activeMedal: string;
  activeMedalColor: string;
  overclockLevel: 0 | 1 | 2;
  overclockCost: number;
  canOverclock: boolean;
  activePowerUpLabel: string;
  activePowerUpSec: number;
  musicIntensity: number;
  waveMutatorName: string;
  flashpointName: string;
  // Open-World seamless quarantine zone telemetry
  poisDiscovered: number;
  poisTotal: number;
  contractsDone: number;
  contractsTotal: number;
}

interface SharedPickupAssets {
  geometries: THREE.BufferGeometry[];
  materials: THREE.Material[];
  textures: THREE.Texture[];
  instancedMeshes: Record<PickupKind, THREE.InstancedMesh>;
  convoyPillarGeom: THREE.CylinderGeometry;
  convoyPillarMat: THREE.MeshBasicMaterial;
  convoyRingGeom: THREE.RingGeometry;
  convoyRingMat: THREE.MeshBasicMaterial;
}

interface WaveMutatorSpec {
  name: string;
  detail: string;
  announcerClip: 'announcer_frenzy' | 'announcer_boss_wave' | null;
  isFrenzy: boolean;
  spawnWarden: boolean;
  spawnSpecimen: boolean;
  zPool: readonly ZombieCategoryId[];
  hClasses: readonly HumanClassId[];
  watchman: boolean;
  zCount: number;
}

const EXTRACTION_DURATION_SEC =
  (storyData as { extractionDurationSec?: number }).extractionDurationSec ?? 45;
const STORY_FINALE_EXTRACTION_DURATION_SEC = 45;
const BLACKOUT_EXTRACTION_DURATION_SEC = 45;
const SIEGE_EXFIL_DURATION_SEC = 30;
const EXFIL_WINDOW_DURATION_SEC = 30.0;
const UPLINK_DURATION_SEC =
  (storyData as { uplinkDurationSec?: number }).uplinkDurationSec ?? 35;
const MAX_RADIO_ARCHIVE = 40;
const ARMORY_CRATE_RESPAWN_SEC = 25.0;
const ARMORY_OVERCLOCK_RADIUS = 3.2;
const OVERCLOCK_COSTS: readonly [number, number] = [1500, 3500];
const COMBO_WINDOW_SEC = 4.5;
const MEDAL_DISPLAY_SEC = 2.6;
const FLASHPOINT_INTERVAL_SEC = 55.0;
const FLASHPOINT_CAPTURE_SEC = 10.0;
const FLASHPOINT_CAPTURE_RADIUS = 12.0;
const MAX_ACTIVE_ENEMY_AMMO_DROPS = 22;
const MAX_ACTIVE_ENEMY_MEDKIT_DROPS = 12;
const MAX_ACTIVE_POWERUP_DROPS = 8;
const POWERUP_ROTATION: readonly CombatPowerUpKind[] = ['overdrive', 'double_damage', 'max_ammo_armor'];
// Static zero-allocation spawn tables for per-frame director updates
const SANDBOX_Z_TYPES: readonly ZombieCategoryId[] = ['shambler', 'sprinter', 'spitter', 'stalker', 'brute'];
const SANDBOX_H_TYPES: readonly HumanClassId[] = ['trooper', 'breacher', 'shield'];
const BLACKOUT_Z_TYPES: readonly ZombieCategoryId[] = ['stalker', 'stalker', 'sprinter', 'shambler', 'spitter'];
const BLACKOUT_H_TYPES: readonly HumanClassId[] = ['breacher', 'breacher', 'trooper', 'shield'];
const UPLINK_Z_TYPES: readonly ZombieCategoryId[] = ['sprinter', 'sprinter', 'stalker', 'spitter', 'brute'];
// Open-World 6-biome encounter bubble pools (zero per-frame allocations)
const OW_FOB_Z: readonly ZombieCategoryId[] = ['shambler', 'sprinter', 'stalker', 'shambler'];
const OW_FOB_H: readonly HumanClassId[] = ['trooper', 'breacher', 'trooper', 'shield'];
const OW_TIMBER_Z: readonly ZombieCategoryId[] = ['stalker', 'sprinter', 'shambler', 'stalker', 'spitter'];
const OW_TIMBER_H: readonly HumanClassId[] = ['trooper', 'breacher', 'trooper'];
const OW_RIVER_Z: readonly ZombieCategoryId[] = ['shambler', 'spitter', 'sprinter', 'stalker', 'shambler'];
const OW_RIVER_H: readonly HumanClassId[] = ['breacher', 'trooper', 'shield', 'trooper'];
const OW_WARD5_Z: readonly ZombieCategoryId[] = ['stalker', 'shambler', 'stalker', 'sprinter', 'spitter', 'shambler'];
const OW_WARD5_H: readonly HumanClassId[] = ['breacher', 'breacher', 'trooper', 'shield'];
const OW_SECTOR7_Z: readonly ZombieCategoryId[] = ['sprinter', 'shambler', 'spitter', 'stalker', 'brute', 'sprinter'];
const OW_SECTOR7_H: readonly HumanClassId[] = ['trooper', 'breacher', 'shield', 'trooper'];
const OW_SEKTOR9_Z: readonly ZombieCategoryId[] = ['brute', 'sprinter', 'spitter', 'stalker', 'brute', 'sprinter'];
const OW_SEKTOR9_H: readonly HumanClassId[] = ['shield', 'breacher', 'shield', 'trooper'];
const OW_ROAD_Z: readonly ZombieCategoryId[] = ['shambler', 'sprinter', 'stalker', 'spitter'];
const OW_ROAD_H: readonly HumanClassId[] = ['trooper', 'trooper', 'breacher', 'shield'];
const OPEN_WORLD_SAFEHOUSE_COOLDOWN_SEC = 25.0;
const OPEN_WORLD_BUBBLE_TICK_SEC = 2.2;
const OPEN_WORLD_RECYCLE_DIST_M = 135.0;
const OPEN_WORLD_SPAWN_MIN_M = 26.0;
const OPEN_WORLD_SPAWN_MAX_M = 98.0;
const OPEN_WORLD_EXTRACTION_CONTRACTS_REQ = 2;
// Strict Dual-Boss Extraction / Ending Climax minion caps (8Z + 4H + Specimen-0 + Commander Vance = 14 actors max -> <= 100 DC!)
const MAX_ACTIVE_ZOMBIES_CLIMAX = 8;
const MAX_ACTIVE_HUMANS_CLIMAX = 4;

/**
 * Adaptive Halo-Campaign + Arcade AI Director orchestrating:
 * - Finite 3-Chapter Halo-style Story Campaign (Ward 5 -> Sector 7 -> Sektor-9) with Vance PA hijacks & 6 unique Voss logs
 * - 5 Distinct Replayable Modes (Story Campaign, Survival Overdrive, Faction Warzone, Blackout Hunt, Extraction Heist)
 * - Combat Power-Ups (Overdrive / 2x Damage / Max Ammo & Armor), Armory Armor Plates & MK-II/MK-III Weapon Overclock
 * - Live Killstreak / Combo Medal Engine, Adaptive Combat Music Intensity & Zero-Alloc 3D Waypoints.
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

  // Thermal-preset-aware actor pool ceilings (12/18/28/42 infected & 5/8/10/14 humans desktop; <= 12/6 mobile)
  private maxActiveZombies: number = detectMobileDevice() ? 12 : HARD_PERF_LIMITS.MAX_ACTIVE_ZOMBIES;
  private maxActiveHumans: number = detectMobileDevice() ? 6 : HARD_PERF_LIMITS.MAX_ACTIVE_HUMANS;
  private _pickupsDirty = true;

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
  private physics: PhysicsWorld | null = null;

  private sharedAssets: SharedPickupAssets | null = null;
  private convoyBeaconGroup: THREE.Group | null = null;
  private pendingTimeouts: number[] = [];

  private spawnTimer = 0;
  private phaseTimer = 0;
  private waveInitialTotal = 8;
  private waveSpawning = false;
  private lastHostileCount = 0;
  private hostileStallTimer = 0;
  private crossfireClashTimer = 2.0;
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
  private powerUpDropCounter = 0;
  private readonly lootDroppedIds = new Set<string>();
  private readonly hvtAgentIds = new Set<string>();

  // Killstreak / Combo Medal Engine state (zero per-frame alloc)
  private comboCount = 0;
  private comboTimer = 0;
  private killStreak = 0;
  private activeMedalTimer = 0;
  private lastCallbackKillSec = -10;
  private lastKillMergedExternal = false;
  private lastKillCalloutSec = -20;

  // Armory Overclock local fallback tier (synced with PlayerController.weaponOverclockLevel when present)
  private overclockLevelFallback: 0 | 1 | 2 = 0;

  // Endless Siege ("Survival Overdrive") Exfil Window & Mutator state (Waves 5, 10, 15...)
  private exfilWindowActive = false;
  private exfilWindowTimer = 0;
  private siegeExfilActive = false;
  private activeWaveIsFrenzy = false;

  // Crossfire Warzone ("Faction Warzone") Rotating Contested Flashpoint state
  private flashpointActive = false;
  private flashpointCaptured = false;
  private flashpointIndex = 0;
  private flashpointRotateTimer = 5.0;
  private flashpointCaptureProgress = 0;
  private flashpointPulseTimer = 0;
  private readonly _flashpointPos = new THREE.Vector3();

  // Open-World seamless quarantine zone state (New Meridian: 90m encounter bubble, Safehouse, 4 Contracts, Custom Map Pin)
  public customWaypoint: THREE.Vector3 | null = null;
  private readonly _customWaypointBuf = new THREE.Vector3();
  private openWorldSafehouseCooldown = 0;
  private openWorldBubbleTimer = 0;
  private openWorldContractsDone = 0;
  private openWorldContractsTotal = 4;
  private openWorldDiscoveredPois = 1;
  private openWorldTotalPois = 7;
  private readonly isMobileDevice = detectMobileDevice();
  private readonly _primaryHelipadOrig = new THREE.Vector3();
  private readonly _allHelipads: THREE.Vector3[] = [];
  private openWorldSpawnCursor = 0;
  private openWorldPendingPerchMask = 0;
  private openWorldPendingZombies = 0;
  private openWorldPendingHumans = 0;
  private readonly _pendingSpawnX = new Float32Array(24);
  private readonly _pendingSpawnZ = new Float32Array(24);
  /** 0 = free, 1 = zombie, 2 = human */
  private readonly _pendingSpawnFaction = new Uint8Array(24);

  // Multi-chapter finite Halo campaign, transit gate & personalized narrative state
  private storyStage2Spawned = false;
  private storyStage3Spawned = false;
  private coldVaultSpawned = false;
  private fp01Secured = false;
  private car07Rescued = false;
  private ward5IntelSecured = false;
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
  private scorchedSpecimenSpawning = false;
  private scorchedWardenSpawning = false;
  private scorchedRetryTimer = 0;

  // Zero-allocation scratch vectors, interactable prompt, active 3D waypoint & InstancedMesh pickup transform buffers
  private readonly _spawnPos = new THREE.Vector3();
  private readonly _clashMid = new THREE.Vector3();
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
    medkit: 0,
    intel: 0,
    vial: 0
  };
  private _lastPickupSyncSec = -10;

  public onRadioMessage: ((msg: string, sender?: string) => void) | null = null;
  public onMilestoneBanner: ((eyebrow: string, title: string, accent?: string) => void) | null = null;
  public onZoneChange?: (zone: ArenaZone) => void;
  public onRequestChapterTransit?: (
    nextArenaId: ArenaId,
    nextChapter: 1 | 2 | 3,
    preserveStats: boolean
  ) => void;
  public onRequestOpenWorldMapForTransit?: () => void;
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

    this.syncArenaHelipadCache();
    this.activeChapter = this.chapterForArena(arena.id);
    this.view = this.createInitialView('story_campaign');

    this.zombies.onZombieKilled = (spec, killerFaction) => {
      if (killerFaction === 'PLAYER_IMMUNE') {
        this.view.score += spec.scoreValue;
        const p = this.lastPlayerRef;
        const isHeadshot = Boolean(p && (p.lastHitKind === 'headkill' || p.hitMarkerHeadshot));
        const isSlideKill = Boolean(p && p.isSliding);
        this.recordPlayerKillInternal(
          {
            isBoss: Boolean(spec.isBoss),
            isHeadshot,
            isSlideKill,
            victimName: spec.name,
            victimFaction: 'INFECTED'
          },
          'callback'
        );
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
        const p = this.lastPlayerRef;
        const isHeadshot = Boolean(p && (p.lastHitKind === 'headkill' || p.hitMarkerHeadshot));
        const isSlideKill = Boolean(p && p.isSliding);
        this.recordPlayerKillInternal(
          {
            isBoss: Boolean(spec.isBoss),
            isHeadshot,
            isSlideKill,
            victimName: spec.name,
            victimFaction: 'PURGE_CORPS'
          },
          'callback'
        );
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
        if (this.zombies.activeCount + i >= this.effectiveMaxZombies) break;
        if (climax && nonBossZ >= Math.min(MAX_ACTIVE_ZOMBIES_CLIMAX, this.effectiveMaxZombies)) break;
        nonBossZ++;
        const ang = (i / summonCount) * Math.PI * 2;
        const clearPos = this.sampleClearRadialSpawn(bossPos.x, bossPos.z, 4.5, ang).clone();
        void this.zombies.spawn('sprinter', clearPos, true);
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
      const maxHMinions = Math.min(climax ? MAX_ACTIVE_HUMANS_CLIMAX : 6, this.effectiveMaxHumans);
      const nonBossH = this.countNonBossHumans();
      if (this.humans.activeCount <= 2 && nonBossH + 2 <= maxHMinions && this.humans.activeCount + 2 <= this.effectiveMaxHumans) {
        const backupPos = this.pickSafeHumanSpawn(0, 4).clone();
        void this.humans.spawn('trooper', backupPos, false);
        const backupPos2 = this.pickSafeHumanSpawn(1, 4).clone();
        void this.humans.spawn('breacher', backupPos2, false);
      }
    };
  }

  private get effectiveMaxZombies(): number {
    return Math.min(HARD_PERF_LIMITS.MAX_ACTIVE_ZOMBIES, Math.max(1, this.maxActiveZombies));
  }

  private get effectiveMaxHumans(): number {
    return Math.min(HARD_PERF_LIMITS.MAX_ACTIVE_HUMANS, Math.max(1, this.maxActiveHumans));
  }

  /**
   * Applies strict 4-tier quality preset actor pool caps (`12/18/28/42` infected & `5/8/10/14` humans desktop;
   * `<= 12` infected / `<= 6` humans mobile), forwards caps to ZombieAI & HumanSquadAI, and immediately trims
   * farthest non-boss excess actors cleanly on live downgrade.
   */
  public setThermalPresetCaps(presetOrId: ThermalPreset | ThermalPresetId): void {
    const isMob = detectMobileDevice();
    const preset = typeof presetOrId === 'string' ? getThermalPreset(presetOrId, isMob) : presetOrId;
    if (!preset) return;
    const zCap = isMob ? Math.min(preset.maxZombies, 12) : preset.maxZombies;
    const hCap = isMob ? Math.min(preset.maxHumans, 6) : preset.maxHumans;
    this.setActorPoolCaps(zCap, hCap);
  }

  /**
   * Explicitly updates active actor pool limits (hard-clamped to HARD_PERF_LIMITS: 42 infected / 14 humans).
   */
  public setActorPoolCaps(maxZombies: number, maxHumans: number): void {
    this.maxActiveZombies = Math.max(1, Math.min(HARD_PERF_LIMITS.MAX_ACTIVE_ZOMBIES, Math.floor(maxZombies)));
    this.maxActiveHumans = Math.max(1, Math.min(HARD_PERF_LIMITS.MAX_ACTIVE_HUMANS, Math.floor(maxHumans)));
    this.zombies.setMaxActiveCap(this.effectiveMaxZombies);
    this.humans.setMaxActiveCap(this.effectiveMaxHumans);
    this.sandboxTargetZombies = Math.min(this.sandboxTargetZombies, this.effectiveMaxZombies);
    this.sandboxTargetHumans = Math.min(this.sandboxTargetHumans, this.effectiveMaxHumans);
    const focus = this.lastPlayerRef?.position ?? this.arena.playerSpawn;
    if (this.zombies.activeCount > this.effectiveMaxZombies || this.humans.activeCount > this.effectiveMaxHumans) {
      const aliveBossZ = Math.max(0, this.zombies.activeCount - this.countNonBossZombies());
      const aliveBossH = Math.max(0, this.humans.activeCount - this.countNonBossHumans());
      this.enforceClimaxMinionCaps(
        focus,
        Math.max(0, this.effectiveMaxZombies - aliveBossZ),
        Math.max(0, this.effectiveMaxHumans - aliveBossH)
      );
    }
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
    const poiList = this.arena.pois;
    let initDiscovered = 0;
    if (poiList) {
      for (let i = 0; i < poiList.length; i++) {
        if (poiList[i].discovered) initDiscovered++;
      }
    }
    const contractsTotal = this.countOpenWorldContractTerminals();
    return {
      mode,
      phase: 'BUILD_UP',
      stress: 15,
      wave: 1,
      waveNumber: 1,
      score: 0,
      objectiveTitle: `${this.arena.name} — FACTION WARZONE`,
      objectiveDetail: 'Lure Infected swarms into Purge Corps barricades and capture Contested Flashpoints.',
      objectiveText: 'FACTION WARZONE',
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
      endingChoicesAvailable: false,
      comboMultiplier: 1,
      activeMedal: '',
      activeMedalColor: '#38bdf8',
      overclockLevel: 0,
      overclockCost: OVERCLOCK_COSTS[0],
      canOverclock: false,
      activePowerUpLabel: '',
      activePowerUpSec: 0,
      musicIntensity: 0.15,
      waveMutatorName: '',
      flashpointName: '',
      poisDiscovered: initDiscovered,
      poisTotal: poiList?.length ?? 0,
      contractsDone: 0,
      contractsTotal
    };
  }

  public setPhysics(physics: PhysicsWorld): void {
    this.physics = physics;
  }

  private syncArenaHelipadCache(): void {
    this._primaryHelipadOrig.copy(this.arena.helipadCenter);
    this._allHelipads.length = 0;
    this._allHelipads.push(this._primaryHelipadOrig);
    const sec = this.arena.secondaryHelipads;
    if (sec) {
      for (let i = 0; i < sec.length; i++) {
        this._allHelipads.push(sec[i]);
      }
    }
  }

  private countOpenWorldContractTerminals(): number {
    const terms = this.arena.terminals;
    if (!terms) return 0;
    let count = 0;
    for (let i = 0; i < terms.length; i++) {
      if (terms[i].id !== 'safehouse_mercy') count++;
    }
    return count;
  }

  private findNearestHelipad(pos: THREE.Vector3): THREE.Vector3 {
    const pads = this._allHelipads;
    if (pads.length === 0) return this.arena.helipadCenter;
    let best = pads[0];
    let bestDistSq = Infinity;
    for (let i = 0; i < pads.length; i++) {
      const p = pads[i];
      const dx = p.x - pos.x;
      const dz = p.z - pos.z;
      const dSq = dx * dx + dz * dz;
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        best = p;
      }
    }
    return best;
  }

  public setCustomWaypoint(x: number, z: number): THREE.Vector3 {
    const cx = this.clampX(x);
    const cz = this.clampZ(z);
    const cy = this.arena.getGroundHeight(cx, cz);
    this._customWaypointBuf.set(cx, cy, cz);
    this.customWaypoint = this._customWaypointBuf;
    this.audio.playPickup();
    return this._customWaypointBuf;
  }

  public clearCustomWaypoint(): void {
    this.customWaypoint = null;
  }

  private syncOpenWorldObjectiveView(): void {
    const cDone = this.openWorldContractsDone;
    const cTotal = Math.max(1, this.openWorldContractsTotal);
    const pDisc = this.openWorldDiscoveredPois;
    const pTotal = this.openWorldTotalPois;
    this.view.contractsDone = cDone;
    this.view.contractsTotal = this.openWorldContractsTotal;
    this.view.poisDiscovered = pDisc;
    this.view.poisTotal = pTotal;
    if (this.view.extractionActive) return;

    this.view.objectiveProgress = THREE.MathUtils.clamp(cDone / cTotal, 0, 1);
    if (cDone >= OPEN_WORLD_EXTRACTION_CONTRACTS_REQ) {
      this.view.objectiveTitle = 'NEW MERIDIAN — EXTRACTION UNLOCKED';
      this.view.objectiveText = `CONTRACTS ${cDone}/${this.openWorldContractsTotal} · POIs ${pDisc}/${pTotal}`;
      this.view.objectiveDetail =
        'EVAC-09 cleared for landing at ANY of the 3 district helipads (Ward 5, Sector 7, Sektor-9) — or keep finishing contracts and exploring!';
    } else {
      this.view.objectiveTitle = 'NEW MERIDIAN — OPEN WORLD';
      this.view.objectiveText = `CONTRACTS ${cDone}/${this.openWorldContractsTotal} · POIs ${pDisc}/${pTotal}`;
      this.view.objectiveDetail =
        'Explore Ward 5, Sector 7 & Sektor-9. Restock at Mercy St. Safehouse, complete 2+ contracts to unlock EVAC-09 at any district LZ, or press M / tap Radar for Full Map.';
    }
  }

  private clearPendingSpawnReservations(): void {
    this._pendingSpawnFaction.fill(0);
  }

  private reservePendingSpawn(x: number, z: number, faction: 'zombie' | 'human'): number {
    const code = faction === 'zombie' ? 1 : 2;
    for (let i = 0; i < this._pendingSpawnFaction.length; i++) {
      if (this._pendingSpawnFaction[i] === 0) {
        this._pendingSpawnX[i] = x;
        this._pendingSpawnZ[i] = z;
        this._pendingSpawnFaction[i] = code;
        return i;
      }
    }
    return -1;
  }

  private releasePendingSpawn(slot: number, gen: number): void {
    if (slot >= 0 && slot < this._pendingSpawnFaction.length && gen === this.runGeneration) {
      this._pendingSpawnFaction[slot] = 0;
    }
  }

  private hasPendingSpawnConflict(
    x: number,
    z: number,
    faction: 'zombie' | 'human',
    sameMinSq: number,
    oppMinSq: number
  ): boolean {
    const ownCode = faction === 'zombie' ? 1 : 2;
    for (let i = 0; i < this._pendingSpawnFaction.length; i++) {
      const f = this._pendingSpawnFaction[i];
      if (f === 0) continue;
      const dx = x - this._pendingSpawnX[i];
      const dz = z - this._pendingSpawnZ[i];
      const minSq = f === ownCode ? sameMinSq : oppMinSq;
      if (dx * dx + dz * dz < minSq) return true;
    }
    return false;
  }

  private isOpenWorldSpawnExcluded(x: number, z: number): boolean {
    if (this.arena.id !== 'new_meridian') return false;
    // Mercy St. Safehouse bay
    if (x >= -96 && x <= -72 && z >= 44 && z <= 64) return true;
    // LZ ALPHA (Command FOB Vanguard) helipad radius 22m
    const fdx = x - -145;
    const fdz = z - -278;
    return fdx * fdx + fdz * fdz < 22 * 22;
  }

  private isValidOpenWorldSpawn(
    x: number,
    y: number,
    z: number,
    originX: number,
    originZ: number,
    minDistSq: number,
    maxDistSq: number,
    faction: 'zombie' | 'human'
  ): boolean {
    const odx = x - originX;
    const odz = z - originZ;
    const oDistSq = odx * odx + odz * odz;
    if (oDistSq < minDistSq || oDistSq > maxDistSq) return false;

    // Never spawn hostiles inside Mercy St. Safehouse bay or on LZ ALPHA FOB helipad
    if (this.isOpenWorldSpawnExcluded(x, z)) {
      return false;
    }

    // Reject underwater river/estuary/flooded-dip spawns (bridge decks sit +3.8..+4.2m above water)
    // and steep cliff/ridge slopes (> 0.7 |dy/dx|+|dy/dz|)
    if (this.arena.id === 'new_meridian') {
      const waterY = this.arena.waterLevelY ?? -1.35;
      if (y < waterY + 0.15) return false;
      const slope =
        Math.abs(this.arena.getGroundHeight(x + 1, z) - this.arena.getGroundHeight(x - 1, z)) * 0.5 +
        Math.abs(this.arena.getGroundHeight(x, z + 1) - this.arena.getGroundHeight(x, z - 1)) * 0.5;
      if (slope > 0.7) return false;
    }

    if (this.isSpawnBlocked(x, y, z, 0.72)) return false;

    // Mortal-Enemies Purity: maintain >= 14m separation from alive & pending opposite-faction actors (dSq >= 196)
    const oppMinSq = 14.0 * 14.0;
    const sameMinSq = 2.2 * 2.2;
    const zList = this.zombies.agents;
    const hList = this.humans.agents;
    if (faction === 'zombie') {
      for (let i = 0; i < hList.length; i++) {
        const h = hList[i];
        if (!h.alive) continue;
        const dx = x - h.position.x;
        const dz = z - h.position.z;
        if (dx * dx + dz * dz < oppMinSq) return false;
      }
      for (let i = 0; i < zList.length; i++) {
        const zA = zList[i];
        if (!zA.alive) continue;
        const dx = x - zA.position.x;
        const dz = z - zA.position.z;
        if (dx * dx + dz * dz < sameMinSq) return false;
      }
    } else {
      for (let i = 0; i < zList.length; i++) {
        const zA = zList[i];
        if (!zA.alive) continue;
        const dx = x - zA.position.x;
        const dz = z - zA.position.z;
        if (dx * dx + dz * dz < oppMinSq) return false;
      }
      for (let i = 0; i < hList.length; i++) {
        const h = hList[i];
        if (!h.alive) continue;
        const dx = x - h.position.x;
        const dz = z - h.position.z;
        if (dx * dx + dz * dz < sameMinSq) return false;
      }
    }
    if (this.hasPendingSpawnConflict(x, z, faction, sameMinSq, oppMinSq)) return false;
    return true;
  }

  /**
   * Zero-allocation Open-World bubble spawn sampler: writes into `this._spawnPos` and returns it (or null).
   * Guarantees distance strictly within `[minDistM, maxDistM]`, unobstructed nav ground, Safehouse bay exclusion,
   * and >= 14m opposite-faction separation for Mortal-Enemies Purity.
   */
  private sampleOpenWorldBubbleSpawn(
    originX: number,
    originZ: number,
    faction: 'zombie' | 'human',
    minDistM = OPEN_WORLD_SPAWN_MIN_M,
    maxDistM = OPEN_WORLD_SPAWN_MAX_M
  ): THREE.Vector3 | null {
    const minDistSq = minDistM * minDistM;
    const maxDistSq = maxDistM * maxDistM;
    const list = faction === 'zombie' ? this.arena.zombieSpawns : this.arena.humanSpawns;

    if (list.length > 0) {
      const start = this.openWorldSpawnCursor % list.length;
      for (let i = 0; i < list.length; i++) {
        const idx = (start + i) % list.length;
        const base = list[idx];
        const bdx = base.x - originX;
        const bdz = base.z - originZ;
        const bdSq = bdx * bdx + bdz * bdz;
        if (bdSq < (minDistM - 6) * (minDistM - 6) || bdSq > (maxDistM + 6) * (maxDistM + 6)) {
          continue;
        }
        for (let attempt = 0; attempt < 3; attempt++) {
          const jx = attempt === 0 ? 0 : (Math.random() - 0.5) * 6.5;
          const jz = attempt === 0 ? 0 : (Math.random() - 0.5) * 6.5;
          const x = this.clampX(base.x + jx);
          const z = this.clampZ(base.z + jz);
          const y = this.arena.getGroundHeight(x, z);
          if (this.isValidOpenWorldSpawn(x, y, z, originX, originZ, minDistSq, maxDistSq, faction)) {
            this.openWorldSpawnCursor = (idx + 1) % list.length;
            this._spawnPos.set(x, y, z);
            return this._spawnPos;
          }
        }
      }
    }

    // Radial fallback around (originX, originZ) strictly inside [minDistM, maxDistM]
    for (let attempt = 0; attempt < 16; attempt++) {
      const ang = (attempt / 16) * Math.PI * 2 + Math.random() * 0.4;
      const dist = minDistM + Math.random() * Math.max(4, maxDistM - minDistM);
      const x = this.clampX(originX + Math.cos(ang) * dist);
      const z = this.clampZ(originZ + Math.sin(ang) * dist);
      const y = this.arena.getGroundHeight(x, z);
      if (this.isValidOpenWorldSpawn(x, y, z, originX, originZ, minDistSq, maxDistSq, faction)) {
        this._spawnPos.set(x, y, z);
        return this._spawnPos;
      }
    }

    return null;
  }

  /**
   * Swaps the active ArenaData cleanly when switching between New Meridian, Sector 7, Ward 5 Hospital, and Sektor-9 Factory,
   * flushing pooled pickups & loot tracking so zero pickups leak across arena swaps!
   */
  public setArena(arena: ArenaData): void {
    this.clearPickups();
    this.lootDroppedIds.clear();
    this.hvtAgentIds.clear();
    this.setConvoyBeaconVisible(false);
    this.arena = arena;
    this.syncArenaHelipadCache();
    this.currentZone = null;
    this.customWaypoint = null;
    this.openWorldContractsTotal = this.countOpenWorldContractTerminals();
    this.openWorldTotalPois = arena.pois?.length ?? 0;
    this.view.arenaId = arena.id;
    this.view.arenaName = arena.name;
    this.view.helipadPos.copy(arena.helipadCenter);
    this.view.terminalsTotal = arena.terminals?.length ?? 0;
    this.view.terminalsActivated = 0;
    this.view.transitGateUnlocked = Boolean(arena.transitGate?.unlocked);
    this.view.poisTotal = this.openWorldTotalPois;
    this.view.contractsTotal = this.openWorldContractsTotal;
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

  private isSpawnBlocked(x: number, y: number, z: number, radius = 0.72): boolean {
    const phys = this.physics as
      | (PhysicsWorld & {
          isCircleBlocked?: (
            x: number,
            y: number,
            z: number,
            radius: number,
            ignoreWaistHigh?: boolean
          ) => boolean;
        })
      | null;
    return Boolean(phys?.isCircleBlocked?.(x, y, z, radius, false));
  }

  private sampleClearJitteredSpawn(baseX: number, baseZ: number, jitter: number): THREE.Vector3 {
    for (let attempt = 0; attempt < 12; attempt++) {
      const x = this.clampX(baseX + (Math.random() - 0.5) * jitter * 2);
      const z = this.clampZ(baseZ + (Math.random() - 0.5) * jitter * 2);
      const y = this.arena.getGroundHeight(x, z);
      if (!this.isSpawnBlocked(x, y, z, 0.72)) {
        this._spawnPos.set(x, y, z);
        return this._spawnPos;
      }
    }
    const bx = this.clampX(baseX);
    const bz = this.clampZ(baseZ);
    const by = this.arena.getGroundHeight(bx, bz);
    this._spawnPos.set(bx, by, bz);
    return this._spawnPos;
  }

  private sampleClearRadialSpawn(
    centerX: number,
    centerZ: number,
    radius: number,
    preferredAngle: number
  ): THREE.Vector3 {
    for (let attempt = 0; attempt < 12; attempt++) {
      const ang = attempt === 0 ? preferredAngle : Math.random() * Math.PI * 2;
      const dist = attempt === 0 ? radius : radius * (0.45 + Math.random() * 0.75);
      const x = this.clampX(centerX + Math.cos(ang) * dist);
      const z = this.clampZ(centerZ + Math.sin(ang) * dist);
      const y = this.arena.getGroundHeight(x, z);
      if (!this.isSpawnBlocked(x, y, z, 0.72)) {
        this._spawnPos.set(x, y, z);
        return this._spawnPos;
      }
    }
    const bx = this.clampX(centerX);
    const bz = this.clampZ(centerZ);
    const by = this.arena.getGroundHeight(bx, bz);
    this._spawnPos.set(bx, by, bz);
    return this._spawnPos;
  }

  private pickSafeZombieSpawn(index?: number, jitter = 6): THREE.Vector3 {
    const list = this.arena.zombieSpawns;
    const base =
      list.length > 0
        ? list[index !== undefined ? index % list.length : Math.floor(Math.random() * list.length)]
        : this.arena.playerSpawn;
    return this.sampleClearJitteredSpawn(base.x, base.z, jitter);
  }

  private pickSafeHumanSpawn(index?: number, jitter = 5): THREE.Vector3 {
    const list = this.arena.humanSpawns;
    const base =
      list.length > 0
        ? list[index !== undefined ? index % list.length : Math.floor(Math.random() * list.length)]
        : this.arena.helipadCenter;
    return this.sampleClearJitteredSpawn(base.x, base.z, jitter);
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
    const bridge = player as PlayerCombatBridge;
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
    const p = this.lastPlayerRef as PlayerCombatBridge | null;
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
   * Public Killstreak / Combo Medal Engine entry point (callable externally from PlayerController.onCombatKill
   * or fed automatically from enemy death callbacks with zero double-counting).
   */
  public recordPlayerKill(info?: PlayerKillInfo): void {
    this.recordPlayerKillInternal(info ?? {}, 'external');
  }

  private recordPlayerKillInternal(info: PlayerKillInfo, source: 'callback' | 'external'): void {
    const isBoss = Boolean(info.isBoss);
    const isHeadshot = Boolean(info.isHeadshot);
    const isSlideKill = Boolean(info.isSlideKill);

    if (source === 'external' && Math.abs(this.elapsedSec - this.lastCallbackKillSec) < 0.025 && !this.lastKillMergedExternal) {
      // Same kill already counted synchronously via onZombieKilled/onHumanKilled; only enrich special medals if needed.
      this.lastKillMergedExternal = true;
      if (!this.view.activeMedal || this.comboCount === 1) {
        if (isBoss) {
          this.awardMedal('BOSS SLAYER', '#ef4444', 'boss', 'boss');
        } else if (isSlideKill && this.view.activeMedal !== 'SLIDE KILL') {
          this.awardMedal('SLIDE KILL', '#22d3ee', 'double', null);
        } else if (isHeadshot && !this.view.activeMedal) {
          this.awardMedal('DEADEYE', '#fbbf24', 'headshot', null);
        }
      }
      return;
    }

    if (source === 'callback') {
      this.lastCallbackKillSec = this.elapsedSec;
      this.lastKillMergedExternal = false;
    }

    this.killStreak++;
    if (this.comboTimer > 0) {
      this.comboCount++;
    } else {
      this.comboCount = 1;
    }
    this.comboTimer = COMBO_WINDOW_SEC;
    const mult = Math.min(5, Math.max(1, this.comboCount));
    this.view.comboMultiplier = mult;
    if (mult >= 2) {
      this.view.score += 25 * (mult - 1);
    }

    if (isBoss) {
      this.awardMedal('BOSS SLAYER', '#ef4444', 'boss', 'boss');
    } else if (this.comboCount >= 8 || (this.killStreak >= 8 && this.killStreak % 8 === 0)) {
      this.awardMedal('UNSTOPPABLE 8×', '#f43f5e', 'rampage', 'killstreak');
    } else if (this.comboCount === 5 || (this.killStreak >= 5 && this.killStreak % 5 === 0 && this.comboCount < 5)) {
      this.awardMedal('RAMPAGE 5×', '#f97316', 'rampage', 'killstreak');
    } else if (this.comboCount >= 4) {
      this.awardMedal('MULTI-KILL', '#a855f7', 'triple', null);
    } else if (this.comboCount === 3) {
      this.awardMedal('TRIPLE KILL', '#f59e0b', 'triple', null);
    } else if (this.comboCount === 2) {
      this.awardMedal('DOUBLE KILL', '#38bdf8', 'double', null);
    } else if (isSlideKill) {
      this.awardMedal('SLIDE KILL', '#22d3ee', 'double', null);
    } else if (isHeadshot) {
      this.awardMedal('DEADEYE', '#fbbf24', 'headshot', null);
    }
  }

  private awardMedal(
    label: string,
    color: string,
    tier: KillMedalTier,
    callout: 'killstreak' | 'boss' | null
  ): void {
    this.view.activeMedal = label;
    this.view.activeMedalColor = color;
    this.activeMedalTimer = MEDAL_DISPLAY_SEC;
    this.audio.playKillMedal?.(tier);

    if (callout && (callout === 'boss' || this.elapsedSec - this.lastKillCalloutSec >= 10.0)) {
      this.lastKillCalloutSec = this.elapsedSec;
      this.audio.playSurvivorCallout?.(this.activeSurvivorId, callout);
    }
  }

  private getPlayerOverclockLevel(player: PlayerController | null): 0 | 1 | 2 {
    const raw = (player as PlayerCombatBridge | null)?.weaponOverclockLevel ?? this.overclockLevelFallback;
    if (raw >= 2) return 2;
    if (raw >= 1) return 1;
    return 0;
  }

  private getOverclockCost(level: 0 | 1 | 2): number {
    if (level === 0) return OVERCLOCK_COSTS[0];
    if (level === 1) return OVERCLOCK_COSTS[1];
    return 0;
  }

  private findNearbyArmoryCrate(playerPos: THREE.Vector3): PickupEntity | null {
    let best: PickupEntity | null = null;
    let bestDistSq = ARMORY_OVERCLOCK_RADIUS * ARMORY_OVERCLOCK_RADIUS;
    for (let i = 0; i < this.pickups.length; i++) {
      const p = this.pickups[i];
      if (!p.isArmoryCrate) continue;
      if (Math.abs(p.baseY - playerPos.y) > 2.4) continue;
      const dx = p.pos.x - playerPos.x;
      const dz = p.pos.z - playerPos.z;
      const dSq = dx * dx + dz * dz;
      if (dSq <= bestDistSq) {
        bestDistSq = dSq;
        best = p;
      }
    }
    return best;
  }

  /**
   * Armory Weapon Overclock station ([E] / Interact within 3.2m of any Armory Crate):
   * Deducts 1500 pts (MK-II) or 3500 pts (MK-III), calls player.upgradeActiveWeaponOverclock(),
   * fires overclock SFX, shockwave ring & milestone banner!
   */
  public tryOverclockAtArmory(player?: PlayerController): boolean {
    const targetPlayer = player ?? this.lastPlayerRef;
    if (!targetPlayer || !targetPlayer.alive) return false;
    const crate = this.findNearbyArmoryCrate(targetPlayer.position);
    if (!crate) return false;

    const currentLevel = this.getPlayerOverclockLevel(targetPlayer);
    if (currentLevel >= 2) return false;
    const cost = this.getOverclockCost(currentLevel);
    if (this.view.score < cost) return false;

    const pBridge = targetPlayer as PlayerCombatBridge;
    this.view.score -= cost;
    const upgradedTier: 0 | 1 | 2 =
      typeof pBridge.upgradeActiveWeaponOverclock === 'function'
        ? pBridge.upgradeActiveWeaponOverclock()
        : ((Math.min(2, currentLevel + 1) as 0 | 1 | 2));
    this.overclockLevelFallback = upgradedTier;
    this.view.overclockLevel = upgradedTier;
    this.view.overclockCost = this.getOverclockCost(upgradedTier);
    this.view.canOverclock = upgradedTier < 2 && this.view.score >= this.view.overclockCost;

    if (typeof this.audio.playOverclock === 'function') {
      this.audio.playOverclock();
    } else {
      this.audio.playPickup();
    }
    const tierLabel = upgradedTier >= 2 ? 'WEAPON OVERCLOCK MK-III' : 'WEAPON OVERCLOCK MK-II';
    const fxHex = upgradedTier >= 2 ? 0xf59e0b : 0x38bdf8;
    const bannerAccent = upgradedTier >= 2 ? '#f59e0b' : '#38bdf8';
    this.vfx.spawnShockwaveRing(crate.pos, 7.0, fxHex, 0.72);
    this.vfx.spawnBurst(crate.pos, fxHex, 14, 4.8, 1.0);
    this.fireMilestoneBanner('ARMORY OVERCLOCK', tierLabel, bannerAccent);
    targetPlayer.onStatusToast?.(`⚡ ${tierLabel} ONLINE (-${cost} PTS)`);
    return true;
  }

  /**
   * Spawns a Combat Power-Up ('overdrive' | 'double_damage' | 'max_ammo_armor')
   * reusing our pooled 'supply' InstancedMesh slots (ZERO extra draw calls!).
   */
  public spawnPowerUpDrop(worldPos: THREE.Vector3, explicitKind?: CombatPowerUpKind): PickupEntity {
    this.getOrCreateSharedAssets();
    const kind: CombatPowerUpKind =
      explicitKind ?? POWERUP_ROTATION[this.powerUpDropCounter % POWERUP_ROTATION.length];
    this.powerUpDropCounter++;

    const x = this.clampX(worldPos.x);
    const z = this.clampZ(worldPos.z);
    const baseY = this.arena.getGroundHeight(x, z);

    let recycleSlot: PickupEntity | null = null;
    let oldestActiveSlot: PickupEntity | null = null;
    let activeCount = 0;
    for (let i = 0; i < this.pickups.length; i++) {
      const p = this.pickups[i];
      if (!p.powerUpKind) continue;
      if (p.collected) {
        if (!recycleSlot) recycleSlot = p;
      } else {
        activeCount++;
        if (!oldestActiveSlot) oldestActiveSlot = p;
      }
    }

    const target = recycleSlot ?? (activeCount >= MAX_ACTIVE_POWERUP_DROPS ? oldestActiveSlot : null);
    let ent: PickupEntity;
    if (target) {
      target.pos.set(x, baseY, z);
      target.baseY = baseY;
      target.collected = false;
      target.powerUpKind = kind;
      target.phase = this.powerUpDropCounter * 1.1;
      ent = target;
    } else {
      this._dropPos.set(x, baseY, z);
      ent = this.createPickup('supply', this._dropPos, `powerup_${kind}_${this.powerUpDropCounter}`);
      ent.isEnemyDrop = true;
      ent.powerUpKind = kind;
    }

    const ringColor = kind === 'overdrive' ? 0x38bdf8 : kind === 'double_damage' ? 0xf97316 : 0x34d399;
    this.vfx.spawnShockwaveRing(ent.pos, 4.2, ringColor, 0.6);
    this._pickupsDirty = true;
    this.syncPickupInstances(this.elapsedSec, true);
    return ent;
  }

  /**
   * Spawns a grounded enemy/crate drop ('ammo' or 'medkit') inside our existing InstancedMeshes (0 extra DC!),
   * reusing collected drop slots or recycling the oldest active drop when at pool cap.
   */
  private spawnEnemyDrop(kind: 'ammo' | 'medkit', worldPos: THREE.Vector3): PickupEntity {
    this.getOrCreateSharedAssets();
    const x = this.clampX(worldPos.x);
    const z = this.clampZ(worldPos.z);
    const baseY = this.arena.getGroundHeight(x, z);
    const maxActive = kind === 'ammo' ? MAX_ACTIVE_ENEMY_AMMO_DROPS : MAX_ACTIVE_ENEMY_MEDKIT_DROPS;

    // 1. Prefer reusing an already-collected enemy/crate drop slot in-place (zero heap growth!)
    let recycleSlot: PickupEntity | null = null;
    let oldestActiveSlot: PickupEntity | null = null;
    let activeCount = 0;
    for (let i = 0; i < this.pickups.length; i++) {
      const p = this.pickups[i];
      if (!p.isEnemyDrop || p.kind !== kind || p.powerUpKind) continue;
      if (p.collected) {
        if (!recycleSlot) recycleSlot = p;
      } else {
        activeCount++;
        if (!oldestActiveSlot) oldestActiveSlot = p;
      }
    }

    const target = recycleSlot ?? (activeCount >= maxActive ? oldestActiveSlot : null);
    let ent: PickupEntity;
    if (target) {
      target.pos.set(x, baseY, z);
      target.baseY = baseY;
      target.collected = false;
      target.phase = (++this.enemyDropCounter) * 0.75;
      ent = target;
    } else {
      this._dropPos.set(x, baseY, z);
      ent = this.createPickup(kind, this._dropPos, `enemy_drop_${kind}_${++this.enemyDropCounter}`);
      ent.isEnemyDrop = true;
    }
    this._pickupsDirty = true;
    this.syncPickupInstances(this.elapsedSec, true);
    return ent;
  }

  /**
   * 100% of killed Purge Corps soldiers drop a grounded AMMO PACK at their exact death spot.
   * Commander Vance & HVT Shield defenders drop guaranteed Combat Power-Ups; Shield Enforcers drop ~55%!
   */
  private processNewlyDeadHumans(): void {
    const list = this.humans.agents;
    for (let i = 0; i < list.length; i++) {
      const a = list[i];
      if (a.alive || a.deathTimer <= 0 || this.lootDroppedIds.has(a.id)) continue;
      this.lootDroppedIds.add(a.id);
      this.spawnEnemyDrop('ammo', a.position);

      const isHvt = this.hvtAgentIds.has(a.id);
      if (isHvt) {
        this.hvtAgentIds.delete(a.id);
        this.view.score += 300;
        this._dropPos.set(a.position.x + 0.9, a.position.y, a.position.z);
        this.spawnPowerUpDrop(this._dropPos);
        this.fireMilestoneBanner('HVT GUARD ELIMINATED', '+300 BOUNTY · POWER-UP DROPPED', '#22d3ee');
        continue;
      }

      if (a.spec.isBoss) {
        this._dropPos.set(a.position.x + 0.95, a.position.y, a.position.z);
        this.spawnEnemyDrop('medkit', this._dropPos);
        this._dropPos.set(a.position.x - 0.95, a.position.y, a.position.z);
        this.spawnPowerUpDrop(this._dropPos);
      } else if (a.spec.id === 'shield' && Math.random() < 0.55) {
        this._dropPos.set(a.position.x + 0.85, a.position.y, a.position.z);
        this.spawnPowerUpDrop(this._dropPos);
      }
    }
    if (this.lootDroppedIds.size > 48) {
      this.pruneStaleLootIds();
    }
  }

  /**
   * Infected drop rules:
   * - 100% for Armored Brutes, Bio-Spitters, and Specimen-0 (Boss drops Ammo + Medkit + Combat Power-Up!)
   * - HVT Brute guards drop guaranteed Power-Up + 300 bounty; standard Brutes drop ~55% Combat Power-Up!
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

      const isHvt = this.hvtAgentIds.has(a.id);
      if (isHvt) {
        this.hvtAgentIds.delete(a.id);
        this.view.score += 300;
        this.spawnEnemyDrop('ammo', a.position);
        this._dropPos.set(a.position.x + 0.95, a.position.y, a.position.z);
        this.spawnPowerUpDrop(this._dropPos);
        this.fireMilestoneBanner('HVT GUARD ELIMINATED', '+300 BOUNTY · POWER-UP DROPPED', '#22d3ee');
        continue;
      }

      if (a.spec.isBoss) {
        this.spawnEnemyDrop('ammo', a.position);
        this._dropPos.set(a.position.x + 1.0, a.position.y, a.position.z);
        this.spawnEnemyDrop('medkit', this._dropPos);
        this._dropPos.set(a.position.x - 1.0, a.position.y, a.position.z);
        this.spawnPowerUpDrop(this._dropPos);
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

      if (a.spec.id === 'brute' && Math.random() < 0.55) {
        this._dropPos.set(a.position.x + 0.85, a.position.y, a.position.z);
        this.spawnPowerUpDrop(this._dropPos);
      }
    }
    if (this.lootDroppedIds.size > 48) {
      this.pruneStaleLootIds();
    }
  }

  /**
   * Prunes dead/removed enemy IDs from `lootDroppedIds` so endless waves never leak memory.
   */
  private pruneStaleLootIds(): void {
    this.lootDroppedIds.forEach((id) => {
      let stillTracked = false;
      for (let i = 0; i < this.zombies.agents.length; i++) {
        if (this.zombies.agents[i].id === id) {
          stillTracked = true;
          break;
        }
      }
      if (!stillTracked) {
        for (let i = 0; i < this.humans.agents.length; i++) {
          if (this.humans.agents[i].id === id) {
            stillTracked = true;
            break;
          }
        }
      }
      if (!stillTracked) {
        this.lootDroppedIds.delete(id);
      }
    });
  }

  /**
   * Spawns 2 permanent glowing Armory Ammo Resupply Crates (near Player Spawn Annex & Central Hub)
   * on EVERY arena and EVERY mode; each restocks automatically 25s after pickup in simulation time
   * and doubles as an Armory Weapon Overclock station ([E] MK-II / MK-III).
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
    } else if (this.arena.id === 'new_meridian') {
      coords = [
        [-88.0, 52.0], // Mercy St. Safehouse Armory bay (clear of safehouse_mercy terminal at -84, 54)
        [4.0, 4.0],    // Sector 7 central Meridian Blvd grade crossing
        [152.0, 4.0]   // Sektor-9 Foundry central smelting floor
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
    this.lastHostileCount = 0;
    this.hostileStallTimer = 0;
    this.crossfireClashTimer = 2.0;
    this.clearAllTimers();
    this.audio.stopVoice?.();
    this.clearPickups();
    this.lootDroppedIds.clear();
    this.hvtAgentIds.clear();
    this.setConvoyBeaconVisible(false);
    this.convoySprinters.length = 0;
    this.convoySprintersSpawned = false;
    this.convoyEventTriggered = false;
    this.convoyPulseTimer = 0;
    this.bossSpawned = false;
    this.wardenSpawned = false;
    this.storyStage2Spawned = false;
    this.storyStage3Spawned = false;
    this.coldVaultSpawned = false;
    this.fp01Secured = false;
    this.car07Rescued = false;
    this.ward5IntelSecured = false;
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
    this.scorchedSpecimenSpawning = false;
    this.scorchedWardenSpawning = false;
    this.scorchedRetryTimer = 0;
    this.midChapterBeatPlayed = false;
    this.transitRequested = false;
    this.transitCooldown = 2.0;
    this.endingCutscenePlaying = false;
    this.currentZone = null;
    this.activeRadioTimer = 0;
    this.comboCount = 0;
    this.comboTimer = 0;
    this.killStreak = 0;
    this.activeMedalTimer = 0;
    this.lastCallbackKillSec = -10;
    this.lastKillMergedExternal = false;
    this.lastKillCalloutSec = -20;
    this.overclockLevelFallback = 0;
    this.exfilWindowActive = false;
    this.exfilWindowTimer = 0;
    this.siegeExfilActive = false;
    this.activeWaveIsFrenzy = false;
    this.flashpointActive = false;
    this.flashpointCaptured = false;
    this.flashpointIndex = 0;
    this.flashpointRotateTimer = 5.0;
    this.flashpointCaptureProgress = 0;
    this.flashpointPulseTimer = 0;
    this.customWaypoint = null;
    this.openWorldSafehouseCooldown = 0;
    this.openWorldBubbleTimer = 0;
    this.openWorldContractsDone = 0;
    this.openWorldContractsTotal = this.countOpenWorldContractTerminals();
    this.openWorldDiscoveredPois = 0;
    this.openWorldTotalPois = this.arena.pois?.length ?? 0;
    this.openWorldSpawnCursor = 0;
    this.openWorldPendingPerchMask = 0;
    this.openWorldPendingZombies = 0;
    this.openWorldPendingHumans = 0;
    this.clearPendingSpawnReservations();
    // Restore original primary helipad coordinates in-place (preserving OpenWorldBuilder.updateVisuals closure!)
    this.arena.helipadCenter.copy(this._primaryHelipadOrig);
    if (this.view) {
      this.view.activeRadioMessage = null;
      this.view.comboMultiplier = 1;
      this.view.activeMedal = '';
      this.view.overclockLevel = 0;
      this.view.overclockCost = OVERCLOCK_COSTS[0];
      this.view.canOverclock = false;
      this.view.activePowerUpLabel = '';
      this.view.activePowerUpSec = 0;
      this.view.musicIntensity = 0.15;
      this.view.waveMutatorName = '';
      this.view.flashpointName = '';
      this.view.helipadPos.copy(this._primaryHelipadOrig);
      this.view.poisDiscovered = 0;
      this.view.poisTotal = this.openWorldTotalPois;
      this.view.contractsDone = 0;
      this.view.contractsTotal = this.openWorldContractsTotal;
    }
    this.audio.setMusicIntensity?.(0.15);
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
    switch (term.id) {
      case 'safehouse_mercy':
        return 'RESTOCK & HEAL · MERCY SAFEHOUSE';
      case 'contract_ward5':
        return 'PURGE WARD 5 TRIAGE MAINFRAME';
      case 'contract_pileup':
        return 'RECOVER HIGHWAY BIO-DRIVE';
      case 'contract_checkpoint':
        return 'SABOTAGE CHECKPOINT JAMMER';
      case 'contract_relay':
        return 'HACK SIGNAL RELAY TOWER';
      default:
        break;
    }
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
      case 'safehouse_mercy':
        return 'MERCY SAFEHOUSE';
      case 'contract_ward5':
        return 'CONTRACT: WARD 5';
      case 'contract_pileup':
        return 'CONTRACT: PILEUP';
      case 'contract_checkpoint':
        return 'CONTRACT: CHECKPOINT';
      case 'contract_relay':
        return 'CONTRACT: SIGNAL RELAY';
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

    // 0. Open World (New Meridian) — Priority 1: Custom Waypoint Pin, P2: Active Extraction LZ, P3: Nearest Contract, P4: Nearest Helipad
    if (this.mode === 'open_world') {
      if (this.customWaypoint) {
        const cw = this.customWaypoint;
        return this.setActiveWaypoint(cw.x, cw.y + 1.4, cw.z, 'WAYPOINT PIN', 'waypoint', '#facc15');
      }
      if (this.view.extractionActive) {
        const hc = this.arena.helipadCenter;
        if (this.view.extractionTimer <= 0) {
          return this.setActiveWaypoint(hc.x, hc.y + 1.4, hc.z, 'BOARD EVAC-09', 'lz', '#34d399');
        }
        return this.setActiveWaypoint(hc.x, hc.y + 1.4, hc.z, 'DEFEND HELIPAD LZ', 'lz', '#f59e0b');
      }
      const terms = this.arena.terminals;
      let bestContract: ArenaTerminal | null = null;
      let bestDistSq = Infinity;
      if (terms) {
        for (let i = 0; i < terms.length; i++) {
          const t = terms[i];
          if (t.activated || t.id === 'safehouse_mercy') continue;
          const dx = t.position.x - playerPos.x;
          const dz = t.position.z - playerPos.z;
          const dSq = dx * dx + dz * dz;
          if (dSq < bestDistSq) {
            bestDistSq = dSq;
            bestContract = t;
          }
        }
      }
      if (bestContract) {
        return this.setActiveWaypoint(
          bestContract.position.x,
          bestContract.position.y + 1.4,
          bestContract.position.z,
          this.getShortTerminalWaypointLabel(bestContract),
          'terminal',
          '#38bdf8'
        );
      }
      const nearestPad = this.findNearestHelipad(playerPos);
      return this.setActiveWaypoint(
        nearestPad.x,
        nearestPad.y + 1.4,
        nearestPad.z,
        'IGNITE EXTRACTION FLARE',
        'lz',
        '#34d399'
      );
    }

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
        if (!this.ward5IntelSecured) {
          const gy = this.arena.getGroundHeight(-19.0, -27.2);
          return this.setActiveWaypoint(
            -19.0,
            gy + 1.4,
            -27.2,
            'GRAB INTEL PACK',
            'drive',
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
      if (!this.fp01Secured) {
        const gy = this.arena.getGroundHeight(-2, 47);
        return this.setActiveWaypoint(
          -2,
          gy + 1.4,
          47,
          'CRACK COLD-VAULT (FP-01)',
          'drive',
          '#22d3ee'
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

    // 8. Crossfire Warzone ("Faction Warzone") — active Contested Flashpoint OR open East Transit Gate
    if (this.mode === 'crossfire_sandbox') {
      if (this.flashpointActive && !this.flashpointCaptured && this.view.flashpointName) {
        return this.setActiveWaypoint(
          this._flashpointPos.x,
          this._flashpointPos.y + 1.6,
          this._flashpointPos.z,
          `FLASHPOINT: ${this.view.flashpointName}`,
          'lz',
          '#f59e0b'
        );
      }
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

    // 9. Endless Siege ("Survival Overdrive") — Exfil Window Helipad OR active Apex Boss
    if (this.mode === 'endless_siege' && this.exfilWindowActive) {
      const hc = this.arena.helipadCenter;
      return this.setActiveWaypoint(
        hc.x,
        hc.y + 1.4,
        hc.z,
        `EXFIL WINDOW (${Math.ceil(this.exfilWindowTimer)}s)`,
        'lz',
        '#34d399'
      );
    }
    return this.findNearestAliveBossWaypoint(playerPos);
  }

  /**
   * Zero-allocation contextual interactable probe for HUD prompt & `[E] / TAP INTERACT`.
   * Checks unactivated Terminals/Breakers/Jammers/Relays (including height clearance for Sektor-9 catwalks!),
   * ready Helipad Extraction/Exfil Flares, unlocked East Sector Transit Gates, and Armory Weapon Overclock crates.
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
      const hc =
        this.mode === 'open_world'
          ? this.findNearestHelipad(playerPos)
          : this.arena.helipadCenter;
      const dy = Math.abs(hc.y - playerPos.y);
      if (dy <= 3.6) {
        const dx = hc.x - playerPos.x;
        const dz = hc.z - playerPos.z;
        const dSq = dx * dx + dz * dz;
        if (dSq <= 13.0 * 13.0) {
          this._nearbyPrompt.id = 'helipad_flare';
          this._nearbyPrompt.label =
            this.mode === 'endless_siege' && this.exfilWindowActive
              ? 'IGNITE EXFIL FLARE (30s)'
              : 'IGNITE EXTRACTION FLARE';
          this._nearbyPrompt.kind = 'terminal';
          this._nearbyPrompt.distance = Math.sqrt(dSq);
          return this._nearbyPrompt;
        }
      }
    } else if (this.mode === 'open_world' && !this.view.extractionActive) {
      const lzs = this.arena.theaterLzs;
      const padCount = lzs && lzs.length > 0 ? lzs.length : this._allHelipads.length;
      let bestDistSq = 13.5 * 13.5;
      let foundLz = false;
      for (let i = 0; i < padCount; i++) {
        const pad = lzs && lzs.length > 0 ? lzs[i].pos : this._allHelipads[i];
        const dy = Math.abs(pad.y - playerPos.y);
        if (dy > 4.2) continue;
        const dx = pad.x - playerPos.x;
        const dz = pad.z - playerPos.z;
        const dSq = dx * dx + dz * dz;
        if (dSq <= bestDistSq) {
          bestDistSq = dSq;
          foundLz = true;
        }
      }
      if (foundLz) {
        this._nearbyPrompt.id = 'heli_transit_board';
        this._nearbyPrompt.label = 'BOARD UH-60 TRANSIT';
        this._nearbyPrompt.kind = 'terminal';
        this._nearbyPrompt.distance = Math.sqrt(bestDistSq);
        return this._nearbyPrompt;
      }
    }

    // Chapter 1 Story Campaign — Ward 5 Medical Records Encrypted Intel Pack
    if (
      this.isStoryCampaignMode() &&
      this.activeChapter === 1 &&
      !this.ward5IntelSecured
    ) {
      const ix = -19.0;
      const iz = -27.2;
      const iy = this.arena.getGroundHeight(ix, iz);
      const dy = Math.abs(iy - playerPos.y);
      if (dy <= 2.4) {
        const dx = ix - playerPos.x;
        const dz = iz - playerPos.z;
        const dSq = dx * dx + dz * dz;
        if (dSq <= 3.6 * 3.6) {
          this._nearbyPrompt.id = 'ward5_intel_pack';
          this._nearbyPrompt.label = 'GRAB ENCRYPTED INTEL PACK';
          this._nearbyPrompt.kind = 'terminal';
          this._nearbyPrompt.distance = Math.sqrt(dSq);
          return this._nearbyPrompt;
        }
      }
    }

    // Chapter 2 Story Campaign — Freight Railcar CAR-07 Rescue (Dr. Clara "Catalyst" Reyes)
    if (
      this.isStoryCampaignMode() &&
      this.activeChapter === 2 &&
      !this.car07Rescued
    ) {
      const rx = -2.0;
      const rz = 8.6;
      const ry = this.arena.getGroundHeight(rx, rz);
      const dy = Math.abs(ry - playerPos.y);
      if (dy <= 2.4) {
        const dx = rx - playerPos.x;
        const dz = rz - playerPos.z;
        const dSq = dx * dx + dz * dz;
        if (dSq <= 4.0 * 4.0) {
          this._nearbyPrompt.id = 's7_car07_rescue';
          this._nearbyPrompt.label = 'PRY OPEN RAILCAR CAR-07 (RESCUE CLARA)';
          this._nearbyPrompt.kind = 'terminal';
          this._nearbyPrompt.distance = Math.sqrt(dSq);
          return this._nearbyPrompt;
        }
      }
    }

    // Chapter 3 Story Campaign — Sektor-9 Subterranean Cold-Vault Safe (FP-01 Catalyst Vaccine)
    if (
      this.isStoryCampaignMode() &&
      this.activeChapter === 3 &&
      this.coldVaultSpawned &&
      !this.fp01Secured
    ) {
      const vx = -2.0;
      const vz = 47.0;
      const vy = this.arena.getGroundHeight(vx, vz);
      const dy = Math.abs(vy - playerPos.y);
      if (dy <= 2.4) {
        const dx = vx - playerPos.x;
        const dz = vz - playerPos.z;
        const dSq = dx * dx + dz * dz;
        if (dSq <= 3.6 * 3.6) {
          this._nearbyPrompt.id = 's9_cold_vault';
          this._nearbyPrompt.label = 'CRACK COLD-VAULT SAFE (FP-01)';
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

    // Armory Weapon Overclock station ([E] within 3.2m of Armory Crate with weaponOverclockLevel < 2 & score >= cost)
    const crate = this.findNearbyArmoryCrate(playerPos);
    if (crate) {
      const ocLevel = this.getPlayerOverclockLevel(this.lastPlayerRef);
      const ocCost = this.getOverclockCost(ocLevel);
      if (ocLevel < 2 && this.view.score >= ocCost) {
        const dx = crate.pos.x - playerPos.x;
        const dz = crate.pos.z - playerPos.z;
        this._nearbyPrompt.id = 'ARMORY_OVERCLOCK';
        this._nearbyPrompt.label =
          ocLevel === 0
            ? `OVERCLOCK WEAPON MK-II (${ocCost} PTS)`
            : `OVERCLOCK WEAPON MK-III (${ocCost} PTS)`;
        this._nearbyPrompt.kind = 'terminal';
        this._nearbyPrompt.distance = Math.hypot(dx, dz);
        return this._nearbyPrompt;
      }
    }

    return null;
  }

  /**
   * Executes contextual world interaction at `playerPos` (activates nearby Terminal/Breaker/Jammer/Relay,
   * grabs Ward 5 Intel Pack, rescues Dr. Clara Reyes in Railcar CAR-07, cracks Cold-Vault Safe for FP-01,
   * ignites ready Helipad Flare, overclocks weapon at Armory Crate, OR enters an unlocked Transit Gate).
   */
  public interactAt(playerPos: THREE.Vector3, player?: PlayerController): boolean {
    const prompt = this.getNearbyInteractable(playerPos);
    if (!prompt) return false;

    if (prompt.kind === 'gate') {
      return this.requestTransitThroughGate();
    }

    if (prompt.id === 'ARMORY_OVERCLOCK') {
      return this.tryOverclockAtArmory(player ?? this.lastPlayerRef ?? undefined);
    }

    if (prompt.id === 'ward5_intel_pack') {
      this.secureWard5IntelPack();
      return true;
    }

    if (prompt.id === 's7_car07_rescue') {
      this.rescueClaraInCar07();
      return true;
    }

    if (prompt.id === 's9_cold_vault') {
      this.secureFp01Vaccine();
      return true;
    }

    if (prompt.id === 'heli_transit_board') {
      this.onRequestOpenWorldMapForTransit?.();
      return true;
    }

    if (prompt.id === 'helipad_flare') {
      const targetPlayer = player ?? this.lastPlayerRef;
      if (targetPlayer && this.isReadyForExtractionClimax()) {
        if (this.mode === 'open_world') {
          const nearestPad = this.findNearestHelipad(playerPos);
          this.arena.helipadCenter.copy(nearestPad);
          this.view.helipadPos.copy(nearestPad);
        }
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
        this.activateTerminal(term, player ?? this.lastPlayerRef ?? undefined);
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

  private scheduleSurvivorCallout(kind: SurvivorCalloutKind, delayMs = 2600): void {
    const survivorAtSchedule = this.activeSurvivorId;
    this.scheduleTimeout(() => {
      if (this.view.victory || this.endingCutscenePlaying || this.activeSurvivorId !== survivorAtSchedule) {
        return;
      }
      this.audio.playSurvivorCallout?.(survivorAtSchedule, kind);
    }, delayMs);
  }

  private triggerPersonalMidChapterBeat(): void {
    if (this.midChapterBeatPlayed) return;
    this.midChapterBeatPlayed = true;
    const survivorAtTrigger = this.activeSurvivorId;
    const chapterAtTrigger = this.activeChapter;
    const charNarr = this.getCharacterNarrative(survivorAtTrigger);
    const beatLine = charNarr?.midChapterBeats?.[String(chapterAtTrigger)];
    if (beatLine) {
      // Timed after Commander Vance's live PA hijack clip so text + comms chirp never cut off Vance's audio!
      this.scheduleTimeout(() => {
        if (
          this.view.victory ||
          this.endingCutscenePlaying ||
          this.activeSurvivorId !== survivorAtTrigger ||
          this.activeChapter !== chapterAtTrigger
        ) {
          return;
        }
        this.emitRadio(beatLine, charNarr?.callsign ?? survivorAtTrigger.toUpperCase(), false, false);
      }, 4200);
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
      if (this.humans.activeCount + i >= this.effectiveMaxHumans) break;
      const sp = this.pickSafeHumanSpawn(i, 3.5).clone();
      void this.humans.spawn(purgeSquad[i], sp, false);
    }

    const morgueSurge: ZombieCategoryId[] = ['shambler', 'sprinter', 'spitter', 'stalker', 'sprinter', 'shambler'];
    for (let i = 0; i < morgueSurge.length; i++) {
      if (this.zombies.activeCount + i >= this.effectiveMaxZombies) break;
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

    // Finite courtyard breakout ambush guarding the East Ambulance Courtyard — ZERO endless spawns!
    const spots: Array<[number, number]> = [
      [30, -8],
      [33, 6],
      [27, 11],
      [36, -2],
      [29, 2]
    ];
    const zAmbush: ZombieCategoryId[] = ['sprinter', 'stalker', 'shambler', 'sprinter'];
    for (let i = 0; i < zAmbush.length; i++) {
      if (this.zombies.activeCount + i >= this.effectiveMaxZombies) break;
      const spot = spots[i % spots.length];
      const sx = this.clampX(spot[0]);
      const sz = this.clampZ(spot[1]);
      const sy = this.arena.getGroundHeight(sx, sz);
      const pos = this.isSpawnBlocked(sx, sy, sz, 0.72)
        ? this.sampleClearJitteredSpawn(sx, sz, 3.0).clone()
        : new THREE.Vector3(sx, sy, sz);
      void this.zombies.spawn(zAmbush[i], pos, false);
    }
    if (this.humans.activeCount < this.effectiveMaxHumans) {
      const sx = this.clampX(spots[2][0]);
      const sz = this.clampZ(spots[2][1]);
      const sy = this.arena.getGroundHeight(sx, sz);
      const pos = this.isSpawnBlocked(sx, sy, sz, 0.72)
        ? this.sampleClearJitteredSpawn(sx, sz, 3.0).clone()
        : new THREE.Vector3(sx, sy, sz);
      void this.humans.spawn('breacher', pos, false);
    }
  }

  private spawnChapter2Stage2Reinforcements(): void {
    if (this.storyStage2Spawned) return;
    this.storyStage2Spawned = true;
    const gen = this.runGeneration;

    // Classic Halo Two-Betrayals reinforcement clash: 7 Infected (incl. Armored Brute) vs 3 Purge Corps!
    const zReinforce: ZombieCategoryId[] = ['brute', 'sprinter', 'spitter', 'stalker', 'shambler', 'sprinter', 'stalker'];
    for (let i = 0; i < zReinforce.length; i++) {
      if (this.zombies.activeCount + i >= this.effectiveMaxZombies) break;
      const sp = this.pickSafeZombieSpawn(i, 4.5).clone();
      void this.zombies.spawn(zReinforce[i], sp, false);
    }
    const hReinforce: HumanClassId[] = ['shield', 'trooper', 'breacher'];
    for (let i = 0; i < hReinforce.length; i++) {
      if (this.humans.activeCount + i >= this.effectiveMaxHumans) break;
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

  private handleOpenWorldTerminal(term: ArenaTerminal, player?: PlayerController | null): void {
    const targetPlayer = player ?? this.lastPlayerRef;
    const pBridge = targetPlayer as PlayerCombatBridge | null;

    if (term.id === 'safehouse_mercy') {
      if (this.openWorldSafehouseCooldown > 0) return;
      this.openWorldSafehouseCooldown = OPEN_WORLD_SAFEHOUSE_COOLDOWN_SEC;
      term.setActivated(true);
      if (targetPlayer) {
        targetPlayer.hp = targetPlayer.maxHp;
        targetPlayer.actor.hp = targetPlayer.maxHp;
        targetPlayer.armor = targetPlayer.maxArmor;
        pBridge?.topUpAmmoToMin?.(1.0);
        pBridge?.grantAmmoPack?.(1.0, false);
        pBridge?.refillGrenades?.(targetPlayer.maxFragCount, targetPlayer.maxSmokeCount);
        targetPlayer.onStatusToast?.('MERCY SAFEHOUSE — FULL HP, ARMOR, AMMO & GRENADES (+150 PTS)');
      }
      this.view.score += 150;
      this.audio.playPickup();
      this.vfx.spawnShockwaveRing(term.position, 8.5, 0x22d3ee, 0.72);
      this.vfx.spawnBurst(term.position, 0x22d3ee, 14, 4.6, 0.95);
      this.fireMilestoneBanner(
        'MERCY ST. SAFEHOUSE',
        'FULL HP · ARMOR · AMMO & GRENADES RESTOCKED (+150)',
        '#22d3ee'
      );
      const pois = this.arena.pois;
      if (pois) {
        for (let i = 0; i < pois.length; i++) {
          if (pois[i].terminalId === 'safehouse_mercy' && !pois[i].discovered) {
            pois[i].discovered = true;
            this.openWorldDiscoveredPois++;
            this.syncOpenWorldObjectiveView();
          }
        }
      }
      return;
    }

    // Open-World Side Contracts (completable in any order!)
    term.setActivated(true);
    this.openWorldContractsDone++;
    this.view.contractsDone = this.openWorldContractsDone;
    this.view.terminalsActivated = this.openWorldContractsDone;
    this.view.score += 650;

    this.audio.playPickup();
    this.audio.playBioScannerAlert(term.position);
    this.vfx.spawnShockwaveRing(term.position, 8.2, 0x34d399, 0.72);
    this.factions.emitSound(term.position, 44, 1.4, 'PLAYER_IMMUNE', false);

    // Drop pooled Combat Power-Up nearby (0 extra draw calls!)
    const puPos = this.sampleClearRadialSpawn(term.position.x, term.position.z, 2.4, 0.7);
    this.spawnPowerUpDrop(puPos);

    // Mark matching POI discovered + completed
    const pois = this.arena.pois;
    if (pois) {
      for (let i = 0; i < pois.length; i++) {
        const poi = pois[i];
        if (poi.terminalId === term.id) {
          if (!poi.discovered) {
            poi.discovered = true;
            this.openWorldDiscoveredPois++;
          }
          poi.completed = true;
          break;
        }
      }
    }

    this.syncOpenWorldObjectiveView();

    if (this.openWorldContractsDone === OPEN_WORLD_EXTRACTION_CONTRACTS_REQ) {
      this.fireMilestoneBanner(
        'EXTRACTION UNLOCKED',
        '2+ CONTRACTS DONE · ANY DISTRICT LZ ACTIVE · POWER-UP DROPPED',
        '#34d399'
      );
      this.emitRadio(
        '[AEGIS INTERCOM] Priority contracts threshold met! EVAC-09 extraction beacons online at Ward 5, Sector 7, and Sektor-9 Helipads — ignite a flare at any LZ or keep clearing New Meridian!',
        'AEGIS INTERCOM',
        true,
        true,
        'aegis_gate_open'
      );
    } else {
      this.fireMilestoneBanner(
        `CONTRACT COMPLETE (${this.openWorldContractsDone}/${this.openWorldContractsTotal})`,
        `${this.getShortTerminalWaypointLabel(term)} · +650 SCORE · POWER-UP DROPPED`,
        '#22d3ee'
      );
    }
  }

  private activateTerminal(term: ArenaTerminal, player?: PlayerController): void {
    if (this.mode === 'open_world') {
      this.handleOpenWorldTerminal(term, player ?? this.lastPlayerRef);
      return;
    }

    term.setActivated(true);
    const activeCount = this.countActivatedTerminals();
    this.view.terminalsActivated = activeCount;
    this.view.score += this.mode === 'blackout_containment' ? 450 : 300;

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

      // Blackout Hunt reward: every restored breaker drops a Combat Power-Up nearby & sparks Stalker/Breacher ambush!
      const puPos = this.sampleClearRadialSpawn(term.position.x, term.position.z, 2.2, 0.7);
      this.spawnPowerUpDrop(puPos);

      if (activeCount >= total) {
        this.view.objectiveTitle = 'BLACKOUT HUNT — MEDEVAC LZ POWERED';
        this.view.objectiveDetail =
          'All power breakers restored & Power-Up dropped! Sprint to the Extraction Helipad to hold 45s Medevac airlift.';
        this.view.objectiveText = 'REACH MEDEVAC LZ';
        this.fireMilestoneBanner('MEDEVAC LZ POWERED', 'POWER-UP DROPPED · REACH HELIPAD LZ', '#34d399');
        this.emitRadio(
          `[AEGIS INTERCOM] Power grid restored (${activeCount}/${total})! Medevac Helipad beacons online — sprint to the LZ!`,
          'AEGIS INTERCOM',
          true,
          true,
          'aegis_gate_open'
        );
        this.scheduleSurvivorCallout('breach', 2600);
      } else {
        this.view.objectiveTitle = `BLACKOUT HUNT — BREAKERS ${activeCount}/${total}`;
        this.view.objectiveDetail = `Breaker "${term.label}" online (+450 & Power-Up)! Fight off the Stalker/Breacher ambush and hit the next breaker.`;
        this.view.objectiveText = `BREAKERS ${activeCount}/${total}`;
        this.fireMilestoneBanner(
          `BREAKER RESTORED (${activeCount}/${total})`,
          '+450 SCORE · POWER-UP DROPPED · STALKER AMBUSH',
          '#f59e0b'
        );
        this.emitRadio(
          `[AEGIS INTERCOM] Breaker ${activeCount} of ${total} restored — ${term.label} online! Stalkers converging in the dark!`,
          'AEGIS INTERCOM',
          true
        );
        if (this.zombies.activeCount < Math.min(16, this.effectiveMaxZombies)) {
          void this.zombies.spawn('stalker', this.pickSafeZombieSpawn(undefined, 5).clone(), true);
        }
        if (this.zombies.activeCount < Math.min(15, this.effectiveMaxZombies - 1)) {
          void this.zombies.spawn('sprinter', this.pickSafeZombieSpawn(undefined, 5).clone(), true);
        }
        if (this.humans.activeCount < Math.min(7, this.effectiveMaxHumans)) {
          void this.humans.spawn('breacher', this.pickSafeHumanSpawn(undefined, 5).clone(), false);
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
      // Chapter 1 (Ward 5): Stage 1 Nurse Console -> Stage 2 Vance PA Hijack + Intel Pack + Power Breaker -> Stage 3 Unlock East Gate!
      const nurseDone = this.isTerminalActivated('ward5_nurse_terminal');
      const breakerDone =
        this.isTerminalActivated('ward5_morgue_breaker') ||
        this.isTerminalActivated('ward5_triage_breaker');
      const intelDone = this.ward5IntelSecured;

      if (nurseDone && breakerDone && intelDone) {
        this.unlockChapter1Gate();
      } else if (nurseDone && breakerDone && !intelDone) {
        this.view.storyAct = 2;
        this.view.objectiveProgress = 0.78;
        this.view.objectiveTitle = 'CH I · GRAB ENCRYPTED INTEL PACK (MEDICAL RECORDS)';
        this.view.objectiveDetail =
          'Power restored! Grab the Encrypted Intel Pack in North Medical Records (-19, -28) to unseal the East Ambulance Gate!';
        this.view.objectiveText = 'CH I · GRAB INTEL PACK';
        this.fireMilestoneBanner('POWER ONLINE', 'GRAB ENCRYPTED INTEL PACK (-19, -28)', '#38bdf8');
        this.emitRadio(
          '[DR. VOSS · RADIO] East Gate power is back — grab my Encrypted Intel Pack from North Medical Records before moving out!',
          'DR. VOSS · RADIO',
          true
        );
      } else if (nurseDone) {
        this.view.storyAct = 2;
        this.view.objectiveProgress = intelDone ? 0.65 : 0.45;
        this.view.objectiveTitle = chData?.stages.stage2Title ?? 'CH I · VANCE HIJACK — INTEL & POWER BREAKER';
        this.view.objectiveDetail =
          chData?.stages.stage2Detail ??
          'Commander Vance hijacked the PA and breached Ward 5! Secure the Encrypted Intel Pack (-19, -28) and flip EITHER Emergency Power Breaker.';
        this.view.objectiveText = intelDone ? 'CH I · FLIP POWER BREAKER' : 'CH I · INTEL & BREAKER';
        this.audio.playBossAlert();
        this.fireMilestoneBanner(
          'LOCKDOWN HIJACKED',
          intelDone ? 'VANCE BREACHED WARD 5 — FLIP POWER BREAKER' : 'GRAB INTEL PACK & FLIP POWER BREAKER',
          '#ef4444'
        );
        this.emitRadio(
          '[COMMANDER VANCE · PA HIJACK] Triage failed, carrier! Purge Squad, breach Ward 5 and leave zero ash standing!',
          'COMMANDER VANCE',
          true,
          true,
          'warden_hijack_w5'
        );
        this.spawnChapter1Stage2Encounter();
      } else {
        this.view.objectiveProgress = 0.45;
        this.view.objectiveTitle = chData?.stages.stage1Title ?? 'CH I · HACK NURSE CONSOLE & GRAB INTEL PACK';
        this.view.objectiveDetail =
          'Emergency power restored! Now hack the Central Glass Nurse Station Security Console and grab the Encrypted Intel Pack (-19, -28).';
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
      // Chapter 2 (Sector 7): Stage 1 Bio-Scanner Relay -> Stage 2 Vance Sweep-2 Ambush + Bio-Drive -> Stage 3 Unlock Freight Gate!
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
        this.view.objectiveTitle = chData?.stages.stage2Title ?? 'CH II · SWEEP-2 AMBUSH — RECOVER BIO-DRIVE';
        this.view.objectiveDetail =
          chData?.stages.stage2Detail ??
          'Vance locked every railgun tower and deployed Sweep-2! Push north into Red Freight Depot and recover Dr. Voss’s Bio-Drive.';
        this.view.objectiveText = 'CH II · RECOVER BIO-DRIVE';
        this.audio.playBossAlert();
        this.fireMilestoneBanner('SWEEP-2 AMBUSH', 'VANCE LOCKED SECTOR 7 — RECOVER BIO-DRIVE', '#ef4444');
        this.emitRadio(
          '[COMMANDER VANCE · INTERCEPT] Every railgun tower in Sector 7 is locked on your heart-tag! Nowhere left to run!',
          'COMMANDER VANCE',
          true,
          true,
          'warden_hijack_s7'
        );
        this.spawnChapter2Stage2Reinforcements();
      }
      return;
    }

    // Chapter 3 (Sektor-9): Stage 1 Disable BOTH Catwalk Signal Jammers -> Stage 2 Ignite Helipad Flare -> Stage 3 Boss Finale!
    if (term.id === 's9_crane_power') {
      this.view.score += 50;
      const dx = this.arena.helipadCenter.x - 4;
      const dz = this.arena.helipadCenter.z + 3;
      const dropPos = new THREE.Vector3(dx, this.arena.getGroundHeight(dx, dz), dz);
      this.createPickup('supply', dropPos, `s9_gen_supply_${++this.waveSupplyCounter}`);
      this.spawnPowerUpDrop(dropPos);
      this.fireMilestoneBanner('GENERATOR ONLINE', 'EMERGENCY SUPPLY & POWER-UP DROPPED BY LZ', '#38bdf8');
      this.emitRadio(
        '[EVAC-09 PILOT · RADIO] Crane yard generator online! Emergency supply cache and boost dropped beside the helipad.',
        'EVAC-09 PILOT · RADIO',
        true
      );
      return;
    }

    const northDown = this.isTerminalActivated('s9_jammer_north');
    const southDown = this.isTerminalActivated('s9_jammer_south');
    const jammersDown = (northDown ? 1 : 0) + (southDown ? 1 : 0);

    if (jammersDown >= 2) {
      if (!this.fp01Secured) {
        this.spawnColdVaultFp01();
        this.view.storyAct = 2;
        this.view.objectiveProgress = 0.72;
        this.view.objectiveTitle =
          chData?.stages.stage2Title ?? 'CH III · CRACK COLD-VAULT SAFE FOR FP-01 VACCINE';
        this.view.objectiveDetail =
          chData?.stages.stage2Detail ??
          'Signal jammers dead! Breach the Subterranean Cold-Vault Safe in South Security Control (-2, +46.5) to recover FP-01 (Catalyst Vaccine)!';
        this.view.objectiveText = 'CH III · RECOVER FP-01';
        this.fireMilestoneBanner(
          'COLD-VAULT SAFE UNLOCKED',
          'CRACK SOUTH SECURITY VAULT FOR FP\u201101',
          '#22d3ee'
        );
        this.emitRadio(
          '[DR. VOSS · RADIO] Both jammers are slag — the Cold-Vault Safe in South Security is unlocked! Crack that vault and grab Catalyst Formula Zero-One before EVAC-09 drops!',
          'DR. VOSS · RADIO',
          true,
          true,
          'voss_vault_open'
        );
      } else {
        this.view.storyAct = 2;
        this.view.objectiveProgress = 1;
        this.view.objectiveTitle = 'CH III · IGNITE EAST CRANE EXTRACTION FLARE';
        this.view.objectiveDetail =
          'Both Signal Jammers destroyed & FP-01 Catalyst Vaccine secured! Sprint to the East Crane Yard Helipad and ignite the Extraction Flare [E / step onto pad]!';
        this.view.objectiveText = 'CH III · IGNITE LZ FLARE';
        this.fireMilestoneBanner('SIGNAL JAMMERS DESTROYED', 'IGNITE EAST CRANE EXTRACTION FLARE', '#34d399');
        this.emitRadio(
          '[EVAC-09 PILOT · RADIO] Both signal jammers are dead! Clear radar lock — sprint to the East Crane Helipad and ignite your extraction flare!',
          'EVAC-09 PILOT · RADIO',
          true,
          true,
          'pilot_inbound'
        );
      }
    } else {
      const remaining = northDown ? 'South Catwalk Signal Jammer' : 'North Catwalk Signal Jammer';
      this.view.objectiveProgress = 0.36;
      this.view.objectiveTitle = `CH III · DISABLE CATWALK SIGNAL JAMMERS (${jammersDown}/2)`;
      this.view.objectiveDetail = `1/2 Jammers offline! Vance is taunting on command PA — climb the ramp to smash the ${remaining} (+3.4m).`;
      this.view.objectiveText = `CH III · JAMMERS ${jammersDown}/2`;
      this.audio.playBossAlert();
      this.fireMilestoneBanner('VANCE INTERCEPT · 1/2 JAMMERS', `DISABLE ${remaining.toUpperCase()}`, '#ef4444');
      this.emitRadio(
        '[COMMANDER VANCE · PA] One jammer left? Come up to the crane pad and die under the sky!',
        'COMMANDER VANCE',
        true,
        true,
        'warden_final_taunt'
      );
      // Mid-chapter flanking pack surge rushing the foundry floor (strictly <= 18 active cap!)
      const jammerSurge: ZombieCategoryId[] = ['stalker', 'sprinter', 'shambler', 'sprinter'];
      for (let k = 0; k < jammerSurge.length; k++) {
        if (this.zombies.activeCount + k >= this.effectiveMaxZombies) break;
        const sp = this.pickSafeZombieSpawn(k + 1, 4.5).clone();
        void this.zombies.spawn(jammerSurge[k], sp, false);
      }
    }
  }

  private spawnColdVaultFp01(): void {
    if (this.coldVaultSpawned || this.fp01Secured) return;
    this.coldVaultSpawned = true;
    const vx = -2.0;
    const vz = 47.0;
    this._dropPos.set(vx, this.arena.getGroundHeight(vx, vz), vz);
    this.createPickup('vial', this._dropPos, 'sektor9_fp01_vaccine');
    this.vfx.spawnShockwaveRing(this._dropPos, 1.15, 0x7c96a6, 0.28);
  }

  private secureFp01Vaccine(): void {
    if (this.fp01Secured) return;
    this.fp01Secured = true;
    for (let i = 0; i < this.pickups.length; i++) {
      if (this.pickups[i].id === 'sektor9_fp01_vaccine' && !this.pickups[i].collected) {
        this.pickups[i].collected = true;
        this._pickupsDirty = true;
        break;
      }
    }
    this.syncPickupInstances(this.elapsedSec, true);
    this.view.bioDrivesCollected++;
    this.view.score += 500;
    this.audio.playPickup();
    this._dropPos.set(-2.0, this.arena.getGroundHeight(-2.0, 47.0), 47.0);
    this.vfx.spawnBurst(this._dropPos, 0x22d3ee, 16, 5.2, 0.9);
    this.vfx.spawnShockwaveRing(this._dropPos, 4.8, 0x34d399, 0.65);

    this.triggerPersonalMidChapterBeat();
    this.view.objectiveProgress = 1;
    this.view.objectiveTitle = 'CH III · IGNITE EAST CRANE EXTRACTION FLARE';
    this.view.objectiveDetail =
      'FP-01 Catalyst Vaccine secured! Sprint to the East Crane Yard Helipad and ignite the Extraction Flare [E / step onto pad]!';
    this.view.objectiveText = 'CH III · IGNITE LZ FLARE';
    this.fireMilestoneBanner(
      'FP-01 CATALYST VACCINE SECURED',
      'SPRINT TO HELIPAD · IGNITE EXTRACTION FLARE',
      '#34d399'
    );
    this.emitRadio(
      "[DR. VOSS · RADIO] Formula Zero-One is in your hands — humanity's real cure! Sprint to the East Crane Helipad and light that extraction flare — now!",
      'DR. VOSS · RADIO',
      true,
      true,
      'voss_fp01_secured'
    );
  }

  private unlockChapter1Gate(): void {
    const chData = this.getChapterData(1);
    this.view.storyAct = 3;
    this.view.objectiveProgress = 1;
    this.view.objectiveTitle = chData?.stages.stage3Title ?? 'CH I · BREACH EAST AMBULANCE GATE → SECTOR 7';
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
    this.scheduleSurvivorCallout('breach', 2600);
    this.spawnChapter1Stage3CourtyardAmbush();
  }

  private secureWard5IntelPack(): void {
    if (this.ward5IntelSecured) return;
    this.ward5IntelSecured = true;
    for (let i = 0; i < this.pickups.length; i++) {
      if (this.pickups[i].id === 'ward5_intel_pack' && !this.pickups[i].collected) {
        this.pickups[i].collected = true;
        this._pickupsDirty = true;
        break;
      }
    }
    this.syncPickupInstances(this.elapsedSec, true);
    this.view.score += 400;
    this.audio.playPickup();
    this._dropPos.set(-19.0, this.arena.getGroundHeight(-19.0, -27.2), -27.2);
    this.vfx.spawnBurst(this._dropPos, 0x38bdf8, 12, 4.4, 0.85);
    this.vfx.spawnShockwaveRing(this._dropPos, 4.0, 0x38bdf8, 0.6);

    const nurseDone = this.isTerminalActivated('ward5_nurse_terminal');
    const breakerDone =
      this.isTerminalActivated('ward5_morgue_breaker') ||
      this.isTerminalActivated('ward5_triage_breaker');

    if (nurseDone && breakerDone) {
      this.unlockChapter1Gate();
      return;
    }

    if (!nurseDone) {
      this.view.objectiveProgress = 0.35;
      this.view.objectiveTitle = 'CH I · HACK NURSE STATION CONSOLE';
      this.view.objectiveDetail =
        'Encrypted Intel Pack recovered! Now hack the Central Glass Nurse Station Console to breach lockdown.';
      this.view.objectiveText = 'CH I · HACK NURSE CONSOLE';
      this.fireMilestoneBanner('INTEL PACK SECURED', 'HACK NURSE STATION CONSOLE', '#38bdf8');
    } else {
      this.view.objectiveProgress = 0.72;
      this.view.objectiveTitle = 'CH I · FLIP EMERGENCY POWER BREAKER';
      this.view.objectiveDetail =
        'Encrypted Intel Pack recovered! Flip EITHER Emergency Power Breaker to power the East Ambulance Gate!';
      this.view.objectiveText = 'CH I · FLIP POWER BREAKER';
      this.fireMilestoneBanner('INTEL PACK SECURED', 'FLIP EMERGENCY POWER BREAKER', '#f59e0b');
    }
    this.emitRadio(
      '[DR. VOSS · RADIO] Log two — that forearm flare trips Stage-Two scanners, yet brain scans stay clean! Every execution here was a false positive!',
      'DR. VOSS · RADIO',
      true,
      false,
      'voss_log2'
    );
  }

  private rescueClaraInCar07(): void {
    if (this.car07Rescued) return;
    this.car07Rescued = true;
    const newlyUnlocked = unlockSurvivor('clara');
    this.view.score += 600;
    this.audio.playPickup();

    const claraStandIn = this.scene.getObjectByName('Sector7_CAR07_ClaraStandIn');
    if (claraStandIn) {
      claraStandIn.visible = false;
    }

    const rx = -2.0;
    const rz = 9.0;
    const ry = this.arena.getGroundHeight(rx, rz);
    this._dropPos.set(rx, ry, rz);
    this.vfx.spawnShockwaveRing(this._dropPos, 5.2, 0x34d399, 0.72);
    this.vfx.spawnBurst(this._dropPos, 0x34d399, 14, 4.8, 0.9);
    this.createPickup('medkit', this._dropPos, 'car07_clara_medkit');
    this._dropPos.set(rx + 1.2, ry, rz);
    this.spawnPowerUpDrop(this._dropPos, 'overdrive');

    this.fireMilestoneBanner(
      newlyUnlocked ? 'SURVIVOR UNLOCKED · CAR-07' : 'CAR-07 RESCUE COMPLETE',
      'DR. CLARA "CATALYST" REYES',
      '#34d399'
    );
    this.lastPlayerRef?.onStatusToast?.('★ RESCUED DR. CLARA "CATALYST" REYES (CAR-07)');
    this.emitRadio(
      "[DR. CLARA REYES · CATALYST] Thanks for cracking Car-Zero-Seven! Vance sealed the cure registry inside Sektor-Nine — I'll meet you at the foundry!",
      'DR. CLARA REYES',
      true,
      true,
      'cutscene_rescue_clara'
    );
  }

  private unlockChapter2Gate(): void {
    const chData = this.getChapterData(2);
    this.view.storyAct = 3;
    this.view.objectiveProgress = 1;
    this.view.objectiveTitle = chData?.stages.stage3Title ?? 'CH II · BREACH EAST FREIGHT GATE → SEKTOR-9';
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
    this.scheduleSurvivorCallout('breach', 2600);
  }

  private isReadyForExtractionClimax(): boolean {
    if (this.view.extractionActive) return false;
    if (this.mode === 'open_world') {
      return this.openWorldContractsDone >= OPEN_WORLD_EXTRACTION_CONTRACTS_REQ;
    }
    if (this.mode === 'endless_siege' && this.exfilWindowActive) {
      return true;
    }
    if (this.mode === 'scavenge_extraction') {
      return this.view.bioDrivesCollected >= this.view.bioDrivesTotal;
    }
    if (this.mode === 'blackout_containment') {
      return this.countActivatedTerminals() >= Math.max(1, this.arena.terminals.length);
    }
    if (this.isStoryCampaignMode() && this.activeChapter === 3) {
      return (
        this.isTerminalActivated('s9_jammer_north') &&
        this.isTerminalActivated('s9_jammer_south') &&
        this.fp01Secured
      );
    }
    return false;
  }

  private finalizeVictory(title: string, summary: string, objectiveBadge = 'EXTRACTION COMPLETE'): void {
    this.clearAllTimers();
    let finalSummary = summary;
    if (this.isStoryCampaignMode() && unlockSurvivor('clara')) {
      this.fireMilestoneBanner(
        'SURVIVOR UNLOCKED',
        'DR. CLARA "CATALYST" REYES',
        '#34d399'
      );
      finalSummary = `${summary} — UNLOCKED NEW SURVIVOR: DR. CLARA "CATALYST" REYES!`;
    }
    this.view.objectiveProgress = 1;
    this.view.objectiveText = objectiveBadge;
    this.view.victoryTitle = title;
    this.view.victorySummary = finalSummary;
    this.view.endingChoicesAvailable = false;

    if (this.onPlayEndingCutscene) {
      this.endingCutscenePlaying = true;
      this.onPlayEndingCutscene(title, finalSummary);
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

    // Guarantee >= 75% reserve ammo + topped-up magazines + grenades when advancing to Chapter 2 or Chapter 3!
    this.topUpPlayerAmmo(0.75);
    (this.lastPlayerRef as PlayerCombatBridge | null)?.refillGrenades?.(1, 1);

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

    // Spawn 2 permanent grounded Armory Ammo Resupply Crates (restock every 25s) on EVERY arena & mode!
    this.spawnArenaArmoryCrates();

    // Spawn supply caches across the active arena
    for (let i = 0; i < this.arena.supplyPoints.length; i++) {
      this.createPickup('supply', this.arena.supplyPoints[i], `supply_${i}`);
    }

    // Spawn collectible Ghost Broadcast Radio Logs if module enabled
    if (
      this.modules.mod_ghost_broadcast &&
      (this.isStoryCampaignMode() ||
        mode === 'scavenge_extraction' ||
        mode === 'blackout_containment' ||
        mode === 'open_world')
    ) {
      const logCount = Math.min(
        this.arena.radioLogPoints.length,
        storyData.modules.mod_ghost_broadcast.logs.length
      );
      for (let i = 0; i < logCount; i++) {
        this.createPickup('radiolog', this.arena.radioLogPoints[i], `log_${i}`, i);
      }
    }

    // Non-story modes place Perimeter Watchman snipers automatically; Story Campaign & Open World manage dynamic squads!
    if (!this.isStoryCampaignMode() && mode !== 'open_world') {
      const maxPerches = mode === 'endless_siege' || mode === 'blackout_containment' ? 1 : 2;
      const perchCount = Math.min(maxPerches, this.arena.watchtowerPerches.length);
      for (let p = 0; p < perchCount; p++) {
        if (gen !== this.runGeneration) return;
        if (this.humans.activeCount < this.effectiveMaxHumans) {
          await this.humans.spawn('watchman', this.arena.watchtowerPerches[p], true);
        }
      }
    }

    if (gen !== this.runGeneration) return;

    if (mode === 'open_world') {
      const pois = this.arena.pois;
      let discoveredCount = 0;
      if (pois) {
        for (let i = 0; i < pois.length; i++) {
          pois[i].discovered = pois[i].id === 'poi_safehouse_mercy';
          pois[i].completed = false;
          if (pois[i].discovered) discoveredCount++;
        }
      }
      this.openWorldDiscoveredPois = discoveredCount;
      this.openWorldTotalPois = pois?.length ?? 0;
      this.openWorldContractsDone = 0;
      this.openWorldContractsTotal = this.countOpenWorldContractTerminals();
      this.openWorldSafehouseCooldown = 0;
      this.openWorldBubbleTimer = OPEN_WORLD_BUBBLE_TICK_SEC;
      this.view.extractionTotal = EXTRACTION_DURATION_SEC;
      this.view.extractionTimer = EXTRACTION_DURATION_SEC;
      this.syncOpenWorldObjectiveView();

      this.fireMilestoneBanner(
        'NEW MERIDIAN QUARANTINE ZONE',
        `OPEN WORLD · ${this.openWorldContractsTotal} CONTRACTS · ${this.openWorldTotalPois} POIs · PRESS M FOR MAP`,
        '#22d3ee'
      );

      // Spawn initial separated 26m..98m living encounter bubble around playerSpawn (Mortal-Enemies Purity!)
      // Scales proportionally with active quality tier cap (`Low: 6Z/3H`, `Med: 8Z/4H`, `High: 12Z/5H`, `Ultra: 18Z/7H`; mobile `<= 5Z/3H`)
      const spX = this.arena.playerSpawn.x;
      const spZ = this.arena.playerSpawn.z;
      const initZ = this.isMobileDevice
        ? Math.min(5, this.effectiveMaxZombies)
        : Math.min(this.effectiveMaxZombies, Math.max(6, Math.round(this.effectiveMaxZombies * 0.42)));
      const initH = this.isMobileDevice
        ? Math.min(3, this.effectiveMaxHumans)
        : Math.min(this.effectiveMaxHumans, Math.max(3, Math.round(this.effectiveMaxHumans * 0.5)));
      for (let i = 0; i < initZ; i++) {
        if (gen !== this.runGeneration || this.zombies.activeCount >= this.effectiveMaxZombies) return;
        const pos = this.sampleOpenWorldBubbleSpawn(spX, spZ, 'zombie', OPEN_WORLD_SPAWN_MIN_M, OPEN_WORLD_SPAWN_MAX_M);
        if (!pos) continue;
        const zKind = OW_WARD5_Z[i % OW_WARD5_Z.length];
        const slot = this.reservePendingSpawn(pos.x, pos.z, 'zombie');
        try {
          await this.zombies.spawn(zKind, pos.clone());
        } finally {
          this.releasePendingSpawn(slot, gen);
        }
      }
      for (let i = 0; i < initH; i++) {
        if (gen !== this.runGeneration || this.humans.activeCount >= this.effectiveMaxHumans) return;
        const pos = this.sampleOpenWorldBubbleSpawn(spX, spZ, 'human', OPEN_WORLD_SPAWN_MIN_M, OPEN_WORLD_SPAWN_MAX_M);
        if (!pos) continue;
        const hKind = OW_ROAD_H[i % OW_ROAD_H.length];
        const slot = this.reservePendingSpawn(pos.x, pos.z, 'human');
        try {
          await this.humans.spawn(hKind, pos.clone(), false);
        } finally {
          this.releasePendingSpawn(slot, gen);
        }
      }

      if (gen === this.runGeneration) {
        // Emit twin crossfire acoustic cues down Meridian Blvd / Ward 5 Courtyard so Infected & Purge visibly clash!
        this._clashMid.set(spX - 18, this.arena.getGroundHeight(spX - 18, spZ - 10), spZ - 10);
        this.factions.emitSound(this._clashMid, 58, 1.6, 'INFECTED', false);
        this.factions.emitSound(this._clashMid, 58, 1.6, 'PURGE_CORPS', false);
      }
    } else if (mode === 'endless_siege') {
      const mut1 = this.getWaveMutator(1);
      this.view.waveMutatorName = mut1.name;
      this.view.objectiveTitle = `SURVIVAL OVERDRIVE — W1 · ${mut1.name}`;
      this.view.objectiveDetail =
        'Survive escalating mutator waves! Earn Power-Ups every clear, Overclock weapons at Armory Crates, or Exfil at Waves 5, 10, 15!';
      this.view.objectiveText = `WAVE 1 · ${mut1.name}`;
      await this.spawnWaveActors(1);
    } else if (mode === 'crossfire_sandbox') {
      this.flashpointIndex = 0;
      this.flashpointActive = false;
      this.flashpointCaptured = false;
      this.flashpointCaptureProgress = 0;
      this.flashpointRotateTimer = 4.5;
      this.view.flashpointName = '';
      this.view.objectiveTitle = `${this.arena.name} — FACTION WARZONE`;
      this.view.objectiveDetail = `Three-way faction war! Capture rotating Contested Flashpoints every 55s (+750 score & Power-Up), or enter the OPEN EAST GATE (${this.arena.transitGate.targetLabel})!`;
      this.view.objectiveText = 'WARZONE · FLASHPOINT';
      await this.populateCrossfireBattle();
      if (isChapterTransit) {
        this.emitRadio(
          `[SECTOR TRANSIT] Arrived in ${this.arena.name}! Contested Flashpoints active — East Transit Gate to ${this.arena.transitGate.targetLabel} is OPEN.`,
          'SECTOR TRANSIT',
          false
        );
      }
    } else if (mode === 'blackout_containment') {
      const total = Math.max(1, this.arena.terminals.length);
      this.view.extractionTotal = BLACKOUT_EXTRACTION_DURATION_SEC;
      this.view.extractionTimer = BLACKOUT_EXTRACTION_DURATION_SEC;
      this.view.objectiveTitle = `BLACKOUT HUNT — BREAKERS 0/${total}`;
      this.view.objectiveDetail = `Power grid failed! Restore all ${total} breakers under Stalker & Breacher ambushes (each drops a Power-Up!) to unlock 45s Medevac LZ.`;
      this.view.objectiveText = `BREAKERS 0/${total}`;
      await this.populateBlackoutActors();
      this.emitRadio(
        '[AEGIS INTERCOM] Warning. Sector power grid failed. Stalker pack containment breach in dark corridors. Restore all three breakers!',
        'AEGIS INTERCOM',
        true,
        false,
        'aegis_blackout'
      );
    } else if (mode === 'scavenge_extraction') {
      this.view.objectiveTitle = `EXTRACTION HEIST — 0/${bioTotal} BIO-DRIVES`;
      this.view.objectiveDetail = `Eliminate HVT Brute/Shield guards protecting ${bioTotal} Encrypted Bio-Drives for Power-Ups, then hold the Extraction LZ!`;
      this.view.objectiveText = `BIO-DRIVES 0/${bioTotal}`;
      for (let i = 0; i < bioTotal && i < this.arena.bioDrivePoints.length; i++) {
        const pt = this.arena.bioDrivePoints[i];
        this.createPickup('biodrive', pt, `drive_${i}`);
        if (gen !== this.runGeneration) return;
        // Spawn an HVT mini-boss defender guarding each Bio-Drive (alternating Armored Brute & Shield Enforcer!)
        const guardPos = this.sampleClearRadialSpawn(pt.x, pt.z, 3.2, i * 2.1).clone();
        if (i % 2 === 0 && this.zombies.activeCount < Math.min(16, this.effectiveMaxZombies)) {
          const hvtZ = await this.zombies.spawn('brute', guardPos, false);
          if (gen !== this.runGeneration) return;
          if (hvtZ) this.hvtAgentIds.add(hvtZ.id);
        } else if (this.humans.activeCount < Math.min(7, this.effectiveMaxHumans)) {
          const hvtH = await this.humans.spawn('shield', guardPos, false);
          if (gen !== this.runGeneration) return;
          if (hvtH) this.hvtAgentIds.add(hvtH.id);
        }
      }
      await this.populateCrossfireBattle(6, 4);
      this.fireMilestoneBanner('EXTRACTION HEIST', 'ELIMINATE HVT GUARDS & SECURE BIO-DRIVES', '#22d3ee');
    } else {
      // TRUE HALO-STYLE FINITE STORY CAMPAIGN (3 Connected Chapters: Ward 5 -> Sector 7 -> Sektor-9)
      // Opening radio/monologue is delivered cleanly by CinematicDirector.playChapterIntro (zero overlap!).
      this.view.storyAct = 1;
      this.view.extractionTotal = STORY_FINALE_EXTRACTION_DURATION_SEC;
      this.view.extractionTimer = STORY_FINALE_EXTRACTION_DURATION_SEC;

      if (ch === 1) {
        // Chapter 1 — Ward 5 ("TRIAGE BETRAYAL"): Finite 10-Infected Observation Ambush + Medical Records Intel Pack!
        this.view.objectiveTitle = chData?.stages.stage1Title ?? 'CH I · HACK NURSE CONSOLE & GRAB INTEL PACK';
        this.view.objectiveDetail =
          chData?.stages.stage1Detail ??
          'Push past the Ward 5 Observation Ambush, hack the Central Nurse Station Console, and recover the Encrypted Intel Pack in North Medical Records (-19, -28).';
        this.view.objectiveText = 'CH I · HACK CONSOLE';

        this._dropPos.set(-19.0, this.arena.getGroundHeight(-19.0, -27.2), -27.2);
        this.createPickup('intel', this._dropPos, 'ward5_intel_pack');

        const ch1Stage1: ZombieCategoryId[] = [
          'shambler',
          'sprinter',
          'shambler',
          'spitter',
          'stalker',
          'sprinter',
          'shambler',
          'stalker',
          'shambler',
          'sprinter'
        ];
        for (let i = 0; i < ch1Stage1.length; i++) {
          if (gen !== this.runGeneration || this.zombies.activeCount >= this.effectiveMaxZombies) return;
          const sp = this.pickSafeZombieSpawn(i, 4.5).clone();
          await this.zombies.spawn(ch1Stage1[i], sp);
        }

        // Wake the 10 initial Ward 5 infected so they prowl actively through Central Triage corridors
        this.scheduleTimeout(() => {
          if (gen !== this.runGeneration) return;
          const triageY = this.arena.getGroundHeight(0, 0);
          this._clashMid.set(0, triageY, 0);
          this.factions.emitSound(this._clashMid, 52, 1.2, 'PLAYER_IMMUNE', false);
        }, 500);
      } else if (ch === 2) {
        // Chapter 2 — Sector 7 ("CROSSFIRE CORRIDOR"): Classic Halo Two-Betrayals 3-way clash!
        // Finite battle already raging in Central Switchyard: 11 Infected vs 5 Purge Corps + 2 Watchmen!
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
          if (gen !== this.runGeneration || this.humans.activeCount >= this.effectiveMaxHumans) return;
          await this.humans.spawn('watchman', this.arena.watchtowerPerches[p], true);
        }
        const ch2Humans: HumanClassId[] = ['trooper', 'breacher', 'shield', 'trooper', 'trooper'];
        for (let i = 0; i < ch2Humans.length; i++) {
          if (gen !== this.runGeneration || this.humans.activeCount >= this.effectiveMaxHumans) return;
          const sp = this.pickSafeHumanSpawn(i, 4.5).clone();
          await this.humans.spawn(ch2Humans[i], sp, false);
        }
        const ch2Zombies: ZombieCategoryId[] = [
          'shambler',
          'sprinter',
          'spitter',
          'stalker',
          'brute',
          'sprinter',
          'shambler',
          'stalker',
          'shambler',
          'spitter',
          'sprinter'
        ];
        for (let i = 0; i < ch2Zombies.length; i++) {
          if (gen !== this.runGeneration || this.zombies.activeCount >= this.effectiveMaxZombies) return;
          const sp = this.pickSafeZombieSpawn(i, 5.0).clone();
          await this.zombies.spawn(ch2Zombies[i], sp);
        }

        if (gen === this.runGeneration) {
          const yardClash = new THREE.Vector3(2, this.arena.getGroundHeight(2, -4), -4);
          this.factions.emitSound(yardClash, 72, 1.9, 'INFECTED', false);
          this.factions.emitSound(yardClash, 72, 1.9, 'PURGE_CORPS', false);
        }
      } else {
        // Chapter 3 — Sektor-9 ("PROTOCOL ZERO"): Finite foundry defenders (12 Infected + 5 Purge Corps across turbines & catwalks)
        this.view.objectiveTitle = chData?.stages.stage1Title ?? 'CH III · DISABLE BOTH CATWALK SIGNAL JAMMERS';
        this.view.objectiveDetail =
          chData?.stages.stage1Detail ??
          'Climb the sloped steel ramps (+3.4m) to disable BOTH North & South Catwalk Signal Jammers [E / INTERACT].';
        this.view.objectiveText = 'CH III · JAMMERS 0/2';

        const watchmenCount = Math.min(2, this.arena.watchtowerPerches.length);
        for (let p = 0; p < watchmenCount; p++) {
          if (gen !== this.runGeneration || this.humans.activeCount >= this.effectiveMaxHumans) return;
          await this.humans.spawn('watchman', this.arena.watchtowerPerches[p], true);
        }
        const ch3Humans: HumanClassId[] = ['trooper', 'breacher', 'shield'];
        for (let i = 0; i < ch3Humans.length; i++) {
          if (gen !== this.runGeneration || this.humans.activeCount >= this.effectiveMaxHumans) return;
          const sp = this.pickSafeHumanSpawn(i, 4.5).clone();
          await this.humans.spawn(ch3Humans[i], sp, false);
        }
        const ch3Zombies: Array<{ type: ZombieCategoryId; spawnIdx: number }> = [
          { type: 'spitter', spawnIdx: 6 }, // Upper North Catwalk Spitter!
          { type: 'shambler', spawnIdx: 0 },
          { type: 'sprinter', spawnIdx: 1 },
          { type: 'stalker', spawnIdx: 2 },
          { type: 'brute', spawnIdx: 3 },
          { type: 'sprinter', spawnIdx: 4 },
          { type: 'shambler', spawnIdx: 5 },
          { type: 'stalker', spawnIdx: 0 },
          { type: 'spitter', spawnIdx: 1 },
          { type: 'sprinter', spawnIdx: 2 },
          { type: 'shambler', spawnIdx: 3 },
          { type: 'stalker', spawnIdx: 4 }
        ];
        for (let i = 0; i < ch3Zombies.length; i++) {
          if (gen !== this.runGeneration || this.zombies.activeCount >= this.effectiveMaxZombies) return;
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
      'brute',
      'sprinter',
      'shambler'
    ];
    const zLim = Math.min(16, this.effectiveMaxZombies);
    for (let i = 0; i < zTypes.length; i++) {
      if (this.zombies.activeCount >= zLim) break;
      const sp = this.pickSafeZombieSpawn(i, 5).clone();
      await this.zombies.spawn(zTypes[i], sp);
    }
    const hTypes: HumanClassId[] = ['breacher', 'trooper', 'breacher', 'shield'];
    const hLim = Math.min(7, this.effectiveMaxHumans);
    for (let i = 0; i < hTypes.length; i++) {
      if (this.humans.activeCount >= hLim) break;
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
    const zCap = Math.min(zCount, Math.min(16, this.effectiveMaxZombies));
    for (let i = 0; i < zCap; i++) {
      if (this.zombies.activeCount >= this.effectiveMaxZombies) break;
      const sp = this.pickSafeZombieSpawn(i, 6).clone();
      await this.zombies.spawn(zTypes[i % zTypes.length], sp);
    }

    const hTypes: HumanClassId[] = ['trooper', 'breacher', 'shield', 'trooper', 'trooper'];
    const hCap = Math.min(hCount, Math.min(6, this.effectiveMaxHumans));
    for (let i = 0; i < hCap; i++) {
      if (this.humans.activeCount >= this.effectiveMaxHumans) break;
      const sp = this.pickSafeHumanSpawn(i, 5).clone();
      await this.humans.spawn(hTypes[i % hTypes.length], sp, false);
    }
  }

  private getWaveMutator(wave: number): WaveMutatorSpec {
    if (wave === 1) {
      return {
        name: 'WARMUP BREACH',
        detail: 'Balanced vanguard horde — build combo streaks and score for Armory Overclock!',
        announcerClip: null,
        isFrenzy: false,
        spawnWarden: false,
        spawnSpecimen: false,
        zPool: ['shambler', 'sprinter', 'shambler', 'stalker'],
        hClasses: ['trooper', 'breacher'],
        watchman: false,
        zCount: 10
      };
    }
    if (wave === 2) {
      return {
        name: 'PURGE STRIKE TEAM',
        detail: 'Heavy Purge Corps tactical breach squad + sniper perch closing in!',
        announcerClip: null,
        isFrenzy: false,
        spawnWarden: false,
        spawnSpecimen: false,
        zPool: ['shambler', 'sprinter', 'spitter', 'stalker'],
        hClasses: ['shield', 'breacher', 'trooper', 'breacher'],
        watchman: true,
        zCount: 12
      };
    }
    if (wave === 3) {
      return {
        name: '⚡ SPRINTER FRENZY + WARDEN',
        detail: 'Rabid Sprinter pack & Commander Vance ("The Warden") breaching simultaneously!',
        announcerClip: 'announcer_frenzy',
        isFrenzy: true,
        spawnWarden: true,
        spawnSpecimen: false,
        zPool: ['sprinter', 'sprinter', 'sprinter', 'stalker'],
        hClasses: ['trooper', 'breacher', 'shield'],
        watchman: true,
        zCount: 14
      };
    }
    if (wave === 4) {
      return {
        name: '☢ BIO-OVERLOAD + SPECIMEN-0',
        detail: 'Toxic Bio-Spitters, Armored Brutes & Specimen-0 Apex Tyrant unleashed!',
        announcerClip: 'announcer_boss_wave',
        isFrenzy: false,
        spawnWarden: false,
        spawnSpecimen: true,
        zPool: ['spitter', 'brute', 'stalker', 'spitter', 'sprinter'],
        hClasses: ['trooper', 'shield'],
        watchman: false,
        zCount: 13
      };
    }
    const cycle = (wave - 5) % 4;
    if (cycle === 0) {
      return {
        name: 'BLOOD MOON RUSH',
        detail: 'Relentless high-speed Sprinter & Stalker frenzy supported by Purge Breachers!',
        announcerClip: 'announcer_frenzy',
        isFrenzy: true,
        spawnWarden: false,
        spawnSpecimen: false,
        zPool: ['sprinter', 'stalker', 'sprinter', 'sprinter', 'brute'],
        hClasses: ['breacher', 'breacher', 'trooper'],
        watchman: false,
        zCount: 16
      };
    }
    if (cycle === 1) {
      return {
        name: 'ARMORED STAMPEDE',
        detail: 'Armored Brutes, Shield Enforcers & Commander Vance advancing in formation!',
        announcerClip: 'announcer_boss_wave',
        isFrenzy: false,
        spawnWarden: true,
        spawnSpecimen: false,
        zPool: ['brute', 'brute', 'spitter', 'sprinter'],
        hClasses: ['shield', 'shield', 'breacher'],
        watchman: true,
        zCount: 12
      };
    }
    if (cycle === 2) {
      return {
        name: 'SHADOW HUNT',
        detail: 'Night Stalker hunters, acid Bio-Spitters & Watchman snipers stalking every lane!',
        announcerClip: 'announcer_frenzy',
        isFrenzy: true,
        spawnWarden: false,
        spawnSpecimen: false,
        zPool: ['stalker', 'stalker', 'spitter', 'sprinter', 'stalker'],
        hClasses: ['breacher', 'trooper', 'shield'],
        watchman: true,
        zCount: 15
      };
    }
    return {
      name: 'DUAL-BOSS APOCALYPSE',
      detail: 'BOTH Specimen-0 AND Commander Vance deployed! Focus fire or pit them against each other!',
      announcerClip: 'announcer_boss_wave',
      isFrenzy: true,
      spawnWarden: true,
      spawnSpecimen: true,
      zPool: ['sprinter', 'stalker', 'spitter', 'brute'],
      hClasses: ['trooper', 'breacher', 'shield'],
      watchman: false,
      zCount: MAX_ACTIVE_ZOMBIES_CLIMAX
    };
  }

  private activateNextFlashpoint(): void {
    const zones = this.arena.zones;
    if (!zones || zones.length === 0) return;

    const z = zones[this.flashpointIndex % zones.length];
    this.flashpointIndex++;
    const rawCx = (z.minX + z.maxX) * 0.5;
    const rawCz = (z.minZ + z.maxZ) * 0.5;
    const clearPt = this.sampleClearJitteredSpawn(rawCx, rawCz, 3.0);
    this._flashpointPos.copy(clearPt);

    this.flashpointActive = true;
    this.flashpointCaptured = false;
    this.flashpointCaptureProgress = 0;
    this.flashpointRotateTimer = FLASHPOINT_INTERVAL_SEC;
    this.flashpointPulseTimer = 1.5;
    this.view.flashpointName = z.name;
    this.view.objectiveTitle = `FACTION WARZONE — FLASHPOINT: ${z.name}`;
    this.view.objectiveDetail = `Hold within 12m of ${z.name} for 10s to capture (+750 Score + Supply & Power-Up drop)!`;
    this.view.objectiveText = `FLASHPOINT: ${z.name}`;
    this.view.objectiveProgress = 0;

    // Reuse convoy beacon pillar (0 extra DC!) tinted amber-gold so player spots the Contested Flashpoint immediately!
    this.setConvoyBeaconVisible(true, this._flashpointPos, 0xf59e0b);
    this.vfx.spawnShockwaveRing(this._flashpointPos, 9.5, 0xf59e0b, 0.85);
    this.factions.emitSound(this._flashpointPos, 85, 1.9, 'INFECTED', false);
    this.factions.emitSound(this._flashpointPos, 85, 1.9, 'PURGE_CORPS', false);

    this.fireMilestoneBanner('CONTESTED FLASHPOINT', z.name, '#f59e0b');
    this.emitRadio(
      `[WARZONE COMMS] Contested Flashpoint online at ${z.name}! Hold the zone for 10 seconds to claim heavy supplies and a Combat Power-Up!`,
      'WARZONE COMMS',
      true,
      false,
      'announcer_flashpoint'
    );
  }

  private async spawnWaveActors(wave: number): Promise<void> {
    const gen = this.runGeneration;
    this.waveSpawning = true;
    try {
      const mut = this.getWaveMutator(wave);
      this.activeWaveIsFrenzy = mut.isFrenzy;
      this.view.waveMutatorName = mut.name;
      this.view.objectiveTitle = `SURVIVAL OVERDRIVE — W${wave} · ${mut.name}`;
      this.view.objectiveDetail = mut.detail;
      this.view.objectiveText = `W${wave} · ${mut.name}`;

      // Honor strict <= 100 DC envelope on Dual-Boss waves (<= 8Z + <= 4H + 2 Bosses = 14 actors max!)
      // and strict thermal-preset-aware actor pool caps (max 18 Infected / max 8 Humans desktop)!
      const isDualBoss = mut.spawnSpecimen && mut.spawnWarden;
      const zCap = isDualBoss
        ? Math.min(MAX_ACTIVE_ZOMBIES_CLIMAX, this.effectiveMaxZombies)
        : Math.min(16, mut.zCount, this.effectiveMaxZombies);
      const hCap = isDualBoss
        ? Math.min(MAX_ACTIVE_HUMANS_CLIMAX, this.effectiveMaxHumans)
        : Math.min(7, this.effectiveMaxHumans);

      if (mut.spawnSpecimen && this.zombies.activeCount < this.effectiveMaxZombies) {
        if (gen !== this.runGeneration) return;
        const bossPos = this.pickSafeZombieSpawn(0, 4).clone();
        await this.zombies.spawn('specimen0', bossPos, true);
      }

      for (let i = 0; i < zCap; i++) {
        if (gen !== this.runGeneration || this.zombies.activeCount >= this.effectiveMaxZombies) return;
        if (isDualBoss && this.countNonBossZombies() >= Math.min(MAX_ACTIVE_ZOMBIES_CLIMAX, this.effectiveMaxZombies)) break;
        const sp = this.pickSafeZombieSpawn(i, 6).clone();
        await this.zombies.spawn(mut.zPool[i % mut.zPool.length], sp);
      }

      if (mut.spawnWarden && this.humans.activeCount < this.effectiveMaxHumans) {
        if (gen !== this.runGeneration) return;
        const wardenPos = this.pickSafeHumanSpawn(0, 4).clone();
        await this.humans.spawn('warden', wardenPos, false);
      }

      for (let i = 0; i < mut.hClasses.length; i++) {
        if (gen !== this.runGeneration || this.humans.activeCount >= this.effectiveMaxHumans) return;
        if (this.countNonBossHumans() >= hCap) break;
        const sp = this.pickSafeHumanSpawn(i + 1, 5).clone();
        await this.humans.spawn(mut.hClasses[i], sp, false);
      }

      if (
        mut.watchman &&
        gen === this.runGeneration &&
        this.arena.watchtowerPerches.length > 0 &&
        this.humans.activeCount < this.effectiveMaxHumans &&
        this.countNonBossHumans() < hCap
      ) {
        await this.humans.spawn('watchman', this.arena.watchtowerPerches[0], true);
      }

      if (gen !== this.runGeneration) return;

      if (mut.announcerClip) {
        const bannerAccent = mut.spawnSpecimen || mut.spawnWarden ? '#ef4444' : '#f97316';
        this.fireMilestoneBanner(`WAVE ${wave} MUTATOR`, mut.name, bannerAccent);
        this.emitRadio(
          `[OVERDRIVE · WAVE ${wave}] ${mut.name} — ${mut.detail}`,
          'AEGIS INTERCOM',
          true,
          false,
          mut.announcerClip
        );
      } else if (wave >= 2) {
        this.fireMilestoneBanner(`WAVE ${wave} MUTATOR`, mut.name, '#f59e0b');
      }

      this.waveInitialTotal = Math.max(1, this.zombies.activeCount + this.humans.activeCount);
    } finally {
      if (gen === this.runGeneration) {
        this.waveSpawning = false;
      }
    }
  }

  private respawnBetweenWaveSupplies(count = 2): void {
    const pts = this.arena.supplyPoints;
    if (!pts.length) return;

    const maxActiveSupplies = Math.max(3, pts.length);
    let activeSupplies = 0;
    let spawned = 0;
    for (let i = 0; i < this.pickups.length; i++) {
      const p = this.pickups[i];
      if (p.kind !== 'supply' || p.powerUpKind) continue;
      if (!p.collected) {
        activeSupplies++;
      } else if (spawned < count && activeSupplies < maxActiveSupplies) {
        p.collected = false;
        spawned++;
        activeSupplies++;
      }
    }
    while (spawned < count && activeSupplies < maxActiveSupplies) {
      const pt = pts[this.waveSupplyCounter % pts.length];
      this.waveSupplyCounter++;
      this.createPickup('supply', pt, `wave_supply_${this.waveSupplyCounter}`);
      spawned++;
      activeSupplies++;
    }
    this._pickupsDirty = true;
    this.syncPickupInstances(this.elapsedSec, true);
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
   * so active non-boss minions immediately respect thermal preset & climax pool caps (<= 100 DC).
   */
  private enforceClimaxMinionCaps(
    focusPos: THREE.Vector3,
    maxNonBossZ = MAX_ACTIVE_ZOMBIES_CLIMAX,
    maxNonBossH = MAX_ACTIVE_HUMANS_CLIMAX
  ): void {
    const zTarget = Math.max(0, Math.min(maxNonBossZ, this.effectiveMaxZombies));
    const hTarget = Math.max(0, Math.min(maxNonBossH, this.effectiveMaxHumans));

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
      victim.deathReported = true;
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
      victim.deathReported = true;
      victim.deathTimer = 0;
      victim.rigged.root.visible = false;
      if (victim.laserLine) victim.laserLine.visible = false;
    }
  }

  public triggerExtractionClimax(player: PlayerController): void {
    if (this.view.extractionActive) return;
    const isStory = this.isStoryCampaignMode();
    const isBlackout = this.mode === 'blackout_containment';
    const isSiegeExfil = this.mode === 'endless_siege' && this.exfilWindowActive;
    const holdDur = isSiegeExfil
      ? SIEGE_EXFIL_DURATION_SEC
      : isStory
      ? STORY_FINALE_EXTRACTION_DURATION_SEC
      : isBlackout
      ? BLACKOUT_EXTRACTION_DURATION_SEC
      : EXTRACTION_DURATION_SEC;

    if (isSiegeExfil) {
      this.exfilWindowActive = false;
      this.exfilWindowTimer = 0;
      this.siegeExfilActive = true;
    }

    this.view.extractionActive = true;
    this.view.storyAct = 3;
    this.view.extractionTotal = holdDur;
    this.view.extractionTimer = holdDur;
    this.view.chopperAltitude = 36;
    // Immediately blast adaptive combat music intensity to peak climax!
    this.view.musicIntensity = 1.0;
    this.audio.setMusicIntensity?.(1.0);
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

    if (isSiegeExfil) {
      this.view.objectiveTitle = `SURVIVAL OVERDRIVE EXFIL — HOLD LZ (${holdDur}s)`;
      this.view.objectiveDetail =
        'Exfil flare ignited! Hold the Helipad for 30 seconds until EVAC-09 touchdown to extract with your wave streak!';
      this.view.objectiveText = `EXFIL ${holdDur}s`;
      this.fireMilestoneBanner('EXFIL FLARE IGNITED', `HOLD HELIPAD LZ FOR ${holdDur} SECONDS`, '#34d399');
      this.emitRadio(
        `[EVAC-09 PILOT · RADIO] Exfil flare spotted! Coming in hot — hold the helipad for ${holdDur} seconds!`,
        'EVAC-09 PILOT · RADIO',
        true,
        true,
        'pilot_inbound'
      );
    } else if (isBlackout) {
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
      this.scheduleSurvivorCallout('boss', 3400);
    } else if (this.mode === 'open_world') {
      const act3 = storyData.coreSpine[2];
      this.view.objectiveTitle = 'NEW MERIDIAN EXTRACTION — HOLD LZ';
      this.view.objectiveDetail =
        'EVAC-09 inbound to your active district helipad! Hold the perimeter against converging Specimen-0 & Commander Vance!';
      this.view.objectiveText = `EVAC HOLD ${holdDur}s`;
      this.fireMilestoneBanner('EXTRACTION FLARE LIT', `HOLD ACTIVE DISTRICT LZ FOR ${holdDur} SECONDS`, '#f59e0b');
      this.emitRadio(act3.radioCue, 'EVAC-09 PILOT · RADIO', true, true, 'pilot_inbound');
      this.scheduleSurvivorCallout('boss', 3400);
    } else {
      const act3 = storyData.coreSpine[2];
      this.view.objectiveTitle = 'EXTRACTION HEIST — HOLD LZ';
      this.view.objectiveDetail = act3.objective;
      this.view.objectiveText = `EVAC HOLD ${holdDur}s`;
      this.fireMilestoneBanner('EXTRACTION FLARE LIT', `HOLD HELIPAD LZ FOR ${holdDur} SECONDS`, '#f59e0b');
      this.emitRadio(act3.radioCue, 'EVAC-09 PILOT · RADIO', true, true, 'pilot_inbound');
      this.scheduleSurvivorCallout('boss', 3400);
    }
    this.view.objectiveProgress = 0;

    const gen = this.runGeneration;
    const hc = this.arena.helipadCenter;
    if (!this.bossSpawned && this.zombies.activeCount < this.effectiveMaxZombies) {
      this.bossSpawned = true;
      const zBossPos =
        this.mode === 'open_world'
          ? (
              this.sampleOpenWorldBubbleSpawn(hc.x, hc.z, 'zombie', 28, 72) ??
              this.sampleClearRadialSpawn(hc.x, hc.z, 34, 0.6)
            ).clone()
          : this.pickSafeZombieSpawn(0, 5).clone();
      const zBossSlot = this.reservePendingSpawn(zBossPos.x, zBossPos.z, 'zombie');
      void this.zombies
        .spawn('specimen0', zBossPos, true)
        .then((ag) => {
          if (gen !== this.runGeneration) return;
          if (ag) this.finaleSpecimenSpawned = true;
        })
        .finally(() => {
          this.releasePendingSpawn(zBossSlot, gen);
        });
    } else if (this.isBossAlive('specimen0')) {
      this.finaleSpecimenSpawned = true;
    }

    if (!this.wardenSpawned && this.humans.activeCount < this.effectiveMaxHumans) {
      this.wardenSpawned = true;
      const hBossPos =
        this.mode === 'open_world'
          ? (
              this.sampleOpenWorldBubbleSpawn(hc.x, hc.z, 'human', 28, 72) ??
              this.sampleClearRadialSpawn(hc.x, hc.z, 34, 3.7)
            ).clone()
          : this.pickSafeHumanSpawn(0, 5).clone();
      const hBossSlot = this.reservePendingSpawn(hBossPos.x, hBossPos.z, 'human');
      void this.humans
        .spawn('warden', hBossPos, false)
        .then((ag) => {
          if (gen !== this.runGeneration) return;
          if (ag) this.finaleWardenSpawned = true;
        })
        .finally(() => {
          this.releasePendingSpawn(hBossSlot, gen);
        });
    } else if (this.isBossAlive('warden')) {
      this.finaleWardenSpawned = true;
    }

    // Story Campaign Finale finite honor guard: strictly 4 Sprinters + 2 Breachers (ZERO further timed respawns!)
    if (isStory) {
      let nonBossZ = this.countNonBossZombies();
      for (let i = 0; i < 4; i++) {
        if (nonBossZ >= MAX_ACTIVE_ZOMBIES_CLIMAX || this.zombies.activeCount + i >= this.effectiveMaxZombies) break;
        nonBossZ++;
        void this.zombies.spawn('sprinter', this.pickSafeZombieSpawn(i + 1, 5).clone(), true);
      }
      let nonBossH = this.countNonBossHumans();
      for (let i = 0; i < 2; i++) {
        if (nonBossH >= MAX_ACTIVE_HUMANS_CLIMAX || this.humans.activeCount + i >= Math.min(7, this.effectiveMaxHumans)) break;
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
        true,
        'voss_ch3'
      );

      // Single finite uplink assault squad (zero infinite respawn loop in Story Campaign!)
      this.enforceClimaxMinionCaps(
        this.arena.helipadCenter,
        MAX_ACTIVE_ZOMBIES_CLIMAX - 3,
        MAX_ACTIVE_HUMANS_CLIMAX - 2
      );
      let nonBossZ = this.countNonBossZombies();
      for (let i = 0; i < 3; i++) {
        if (nonBossZ >= MAX_ACTIVE_ZOMBIES_CLIMAX || this.zombies.activeCount + i >= this.effectiveMaxZombies) break;
        nonBossZ++;
        void this.zombies.spawn('sprinter', this.pickSafeZombieSpawn(i, 6).clone(), true);
      }
      const hWave: HumanClassId[] = ['trooper', 'breacher'];
      let nonBossH = this.countNonBossHumans();
      for (let i = 0; i < hWave.length; i++) {
        if (nonBossH >= MAX_ACTIVE_HUMANS_CLIMAX || this.humans.activeCount + i >= Math.min(7, this.effectiveMaxHumans)) break;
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
    this.scorchedSpecimenSpawning = false;
    this.scorchedWardenSpawning = false;
    this.scorchedRetryTimer = 0.5;
    const gen = this.runGeneration;

    if (!hasSpecimen && !this.finaleSpecimenKilled) {
      this.scorchedSpecimenSpawning = true;
      void this.zombies
        .spawn('specimen0', this.pickSafeZombieSpawn(0, 5).clone(), true)
        .then((ag) => {
          if (gen !== this.runGeneration) return;
          if (ag) this.scorchedSpecimenSpawned = true;
        })
        .finally(() => {
          if (gen === this.runGeneration) this.scorchedSpecimenSpawning = false;
        });
    }
    if (!hasWarden && !this.finaleWardenKilled) {
      this.scorchedWardenSpawning = true;
      void this.humans
        .spawn('warden', this.pickSafeHumanSpawn(0, 5).clone(), false)
        .then((ag) => {
          if (gen !== this.runGeneration) return;
          if (ag) this.scorchedWardenSpawned = true;
        })
        .finally(() => {
          if (gen === this.runGeneration) this.scorchedWardenSpawning = false;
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
   * Spawns a grounded ammo or medkit pickup drop when a destructible wooden crate is smashed/shot,
   * reusing our bounded transient pickup pool so smashed crates never leak slots across waves!
   */
  public spawnCrateDrop(pos: THREE.Vector3): PickupEntity {
    const kind: 'ammo' | 'medkit' = Math.random() < 0.56 ? 'ammo' : 'medkit';
    this.crateDropCounter++;
    return this.spawnEnemyDrop(kind, pos);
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
    if (this.humans.activeCount < Math.min(6, this.effectiveMaxHumans)) {
      void this.humans.spawn('trooper', this.pickSafeHumanSpawn(0, 4).clone(), false);
      if (this.humans.activeCount < Math.min(5, this.effectiveMaxHumans - 1)) {
        void this.humans.spawn('breacher', this.pickSafeHumanSpawn(1, 4).clone(), false);
      }
    }

    const spawns: Promise<ZombieAgent | null>[] = [];
    for (let i = 0; i < 4; i++) {
      if (this.zombies.activeCount + i >= this.effectiveMaxZombies) break;
      const ang = (i / 4) * Math.PI * 2 + 0.4;
      const clearPos = this.sampleClearRadialSpawn(convoyPos.x, convoyPos.z, 4.2, ang).clone();
      spawns.push(this.zombies.spawn('sprinter', clearPos, true));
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

    // Decay transient combo timer, medal popup, and active radio banner (zero allocations!)
    if (this.comboTimer > 0) {
      this.comboTimer -= dt;
      if (this.comboTimer <= 0) {
        this.comboTimer = 0;
        this.comboCount = 0;
        this.view.comboMultiplier = 1;
      }
    }
    if (this.activeMedalTimer > 0) {
      this.activeMedalTimer -= dt;
      if (this.activeMedalTimer <= 0) {
        this.activeMedalTimer = 0;
        this.view.activeMedal = '';
      }
    }
    if (this.activeRadioTimer > 0) {
      this.activeRadioTimer -= dt;
      if (this.activeRadioTimer <= 0) {
        this.activeRadioTimer = 0;
        this.view.activeRadioMessage = null;
      }
    }

    // 1. Update Adaptive AI Director rolling stress metric & HUD Overclock/Power-Up telemetry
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

    const pBridge = player as PlayerCombatBridge;
    const liveOcLevel = this.getPlayerOverclockLevel(player);
    const liveOcCost = this.getOverclockCost(liveOcLevel);
    this.view.overclockLevel = liveOcLevel;
    this.view.overclockCost = liveOcCost;
    this.view.canOverclock =
      liveOcLevel < 2 &&
      this.view.score >= liveOcCost &&
      this.findNearbyArmoryCrate(player.position) !== null;

    const odSec = Math.max(0, pBridge.overdriveTimer ?? 0);
    const ddSec = Math.max(0, pBridge.doubleDamageTimer ?? 0);
    if (odSec > 0 && ddSec > 0) {
      this.view.activePowerUpLabel = '⚡ OVERDRIVE · 🔥 2× DMG';
      this.view.activePowerUpSec = Math.max(odSec, ddSec);
    } else if (odSec > 0) {
      this.view.activePowerUpLabel = '⚡ OVERDRIVE';
      this.view.activePowerUpSec = odSec;
    } else if (ddSec > 0) {
      this.view.activePowerUpLabel = '🔥 2× OVERCHARGE';
      this.view.activePowerUpSec = ddSec;
    } else {
      this.view.activePowerUpLabel = '';
      this.view.activePowerUpSec = 0;
    }

    // 2. Tick 25s Armory Crate respawns + collect grounded batched InstancedMesh Pickups (<= 5 DC total!)
    for (let i = 0; i < this.pickups.length; i++) {
      const p = this.pickups[i];
      if (p.collected) {
        if (p.isArmoryCrate) {
          const nextTimer = (p.respawnTimer ?? ARMORY_CRATE_RESPAWN_SEC) - dt;
          if (nextTimer <= 0) {
            p.collected = false;
            p.respawnTimer = 0;
            this._pickupsDirty = true;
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
        this._pickupsDirty = true;
        this._lastPickupSyncSec = -10;
        if (p.powerUpKind) {
          const puKind = p.powerUpKind;
          if (typeof pBridge.grantPowerUp === 'function') {
            pBridge.grantPowerUp(puKind);
          } else if (puKind === 'max_ammo_armor') {
            player.grantSupplyPack();
            player.armor = player.maxArmor;
            player.onStatusToast?.('🛡️ MAX AMMO & FULL BALLISTIC ARMOR');
          } else if (puKind === 'overdrive') {
            player.onStatusToast?.('⚡ OVERDRIVE — SPEED & RELOAD SURGE!');
          } else {
            player.onStatusToast?.('🔥 2× OVERCHARGE — DOUBLE DAMAGE!');
          }
          if (puKind === 'max_ammo_armor') {
            pBridge.refillGrenades?.(2, 2);
          }

          if (typeof this.audio.playPowerUp === 'function') {
            this.audio.playPowerUp();
          } else {
            this.audio.playPickup();
          }
          const puColor = puKind === 'overdrive' ? 0x38bdf8 : puKind === 'double_damage' ? 0xf97316 : 0x34d399;
          const puAccent = puKind === 'overdrive' ? '#38bdf8' : puKind === 'double_damage' ? '#f97316' : '#34d399';
          const puBanner =
            puKind === 'overdrive'
              ? '⚡ OVERDRIVE ACTIVE (18s)'
              : puKind === 'double_damage'
              ? '🔥 2× DAMAGE OVERCHARGE (15s)'
              : '🛡️ MAX AMMO & FULL ARMOR';
          this.vfx.spawnShockwaveRing(p.pos, 6.4, puColor, 0.72);
          this.vfx.spawnBurst(p.pos, puColor, 12, 4.4, 0.9);
          this.view.score += 150;
          this.fireMilestoneBanner('COMBAT POWER-UP', puBanner, puAccent);
          this.emitRadio(
            `[OVERDRIVE COMMS] Combat boost acquired — ${puBanner}!`,
            'OVERDRIVE COMMS',
            true,
            false,
            'announcer_overdrive'
          );
        } else if (p.kind === 'supply') {
          player.grantSupplyPack();
          pBridge.refillGrenades?.(1, 1);
          this.view.score += 100;
        } else if (p.kind === 'ammo') {
          if (p.isArmoryCrate) {
            p.respawnTimer = ARMORY_CRATE_RESPAWN_SEC;
            // Armory Crates restore ammo, +40 Armor Plates, AND Frag + Smoke grenades!
            if (typeof pBridge.grantArmorPlates === 'function') {
              pBridge.grantArmorPlates(40);
            } else {
              player.armor = Math.min(player.maxArmor, player.armor + 40);
            }
          }
          pBridge.refillGrenades?.(1, 1);
          const toastLabel = p.isArmoryCrate
            ? '+AMMO, +40 ARMOR & GRENADES · ARMORY CRATE'
            : '+AMMO & GRENADES RESUPPLIED';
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
        } else if (p.kind === 'intel') {
          if (this.isStoryCampaignMode() && this.activeChapter === 1) {
            this.secureWard5IntelPack();
            continue;
          }
          this.view.score += 400;
          this.audio.playPickup();
        } else if (p.kind === 'vial') {
          if (this.isStoryCampaignMode() && this.activeChapter === 3) {
            this.secureFp01Vaccine();
            continue;
          }
          this.view.bioDrivesCollected++;
          this.view.score += 500;
          this.audio.playPickup();
        } else if (p.kind === 'biodrive') {
          if (p.id === 'sektor9_fp01_vaccine' && this.isStoryCampaignMode() && this.activeChapter === 3) {
            this.secureFp01Vaccine();
            continue;
          }
          this.view.bioDrivesCollected++;
          this.view.score += this.mode === 'scavenge_extraction' ? 500 : 450;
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
            // Extraction Heist bonus: recovering a Bio-Drive drops a Combat Power-Up right at the cache!
            if (this.mode === 'scavenge_extraction') {
              this._dropPos.set(p.pos.x + 1.1, p.baseY, p.pos.z);
              this.spawnPowerUpDrop(this._dropPos);
            }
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
              this.view.objectiveTitle = 'EXTRACTION HEIST — REACH LZ & IGNITE FLARE';
              this.view.objectiveDetail =
                'All Bio-Drives recovered! Sprint to the Extraction Helipad (Green Beacons) and hold for EVAC-09.';
              this.view.objectiveText = 'REACH EXTRACTION LZ';
              this.fireMilestoneBanner('ALL BIO-DRIVES SECURED', 'REACH EXTRACTION LZ & IGNITE FLARE', '#34d399');
              this.scheduleSurvivorCallout('breach', 2200);
            } else {
              this.view.objectiveTitle = `EXTRACTION HEIST — ${this.view.bioDrivesCollected}/${this.view.bioDrivesTotal} BIO-DRIVES`;
              this.view.objectiveText = `BIO-DRIVES ${this.view.bioDrivesCollected}/${this.view.bioDrivesTotal}`;
              this.fireMilestoneBanner(
                `BIO-DRIVE ${this.view.bioDrivesCollected}/${this.view.bioDrivesTotal}`,
                '+500 SCORE · POWER-UP DROPPED',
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
            // Map all 6 Voss logs (0..5) directly to unique voice clips voss_log1..voss_log6!
            const uniqueClipId = `voss_log${Math.min(6, Math.max(1, logIdx + 1))}`;
            this.emitRadio(logText, 'DR. VOSS · RADIO', true, false, uniqueClipId);
          }
        }
      }
    }
    this.syncPickupInstances(timeSec, false);

    // 3. Optional Side Event: Trapped Convoy Distress (Extraction Heist only so Story Campaign stays strictly finite!)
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
          this._convoyDropOffset.set(this.view.convoyPos.x - 1.35, this.view.convoyPos.y, this.view.convoyPos.z);
          this.spawnPowerUpDrop(this._convoyDropOffset);
          const rewardCall =
            (storyData.modules.mod_scavenger_truce as { rewardCall?: string }).rewardCall ??
            '[CIVILIAN CONVOY · RADIO] Sprinters down! Dropping our heavy ammo, trauma cache, and overdrive booster — stay alive!';
          this.emitRadio(rewardCall, 'CIVILIAN CONVOY · RADIO', true);
        }
      }
    }

    // 4. Mode-specific spawn & objective progression
    this.spawnTimer -= dt;
    if (this.mode === 'crossfire_sandbox') {
      // Rotating Contested Flashpoints every 55s across arena zones!
      this.flashpointRotateTimer -= dt;
      if (this.flashpointRotateTimer <= 0) {
        this.activateNextFlashpoint();
      }
      if (this.flashpointActive && !this.flashpointCaptured) {
        if (this.convoyBeaconGroup) {
          this.convoyBeaconGroup.rotation.y = timeSec * 1.6;
        }
        this.flashpointPulseTimer -= dt;
        if (this.flashpointPulseTimer <= 0) {
          this.flashpointPulseTimer = 6.0;
          this.vfx.spawnShockwaveRing(this._flashpointPos, 6.2, 0xf59e0b, 0.75);
          this.factions.emitSound(this._flashpointPos, 82, 1.8, 'INFECTED', false);
          this.factions.emitSound(this._flashpointPos, 82, 1.8, 'PURGE_CORPS', false);
        }

        const fdx = player.position.x - this._flashpointPos.x;
        const fdz = player.position.z - this._flashpointPos.z;
        if (fdx * fdx + fdz * fdz <= FLASHPOINT_CAPTURE_RADIUS * FLASHPOINT_CAPTURE_RADIUS) {
          this.flashpointCaptureProgress += dt;
          const pct = Math.min(1, this.flashpointCaptureProgress / FLASHPOINT_CAPTURE_SEC);
          this.view.objectiveProgress = pct;
          this.view.objectiveText = `CAPTURING FLASHPOINT ${Math.round(pct * 100)}%`;

          if (this.flashpointCaptureProgress >= FLASHPOINT_CAPTURE_SEC) {
            this.flashpointCaptured = true;
            this.setConvoyBeaconVisible(false);
            this.view.score += 750;
            this.view.objectiveProgress = 1;
            this.view.objectiveTitle = `FLASHPOINT SECURED — ${this.view.flashpointName}`;
            this.view.objectiveDetail =
              '+750 Score + Supply & Combat Power-Up dropped! Next Contested Flashpoint rotating soon.';
            this.view.objectiveText = 'FLASHPOINT CAPTURED (+750)';
            this.view.flashpointName = '';

            this.createPickup('supply', this._flashpointPos, `fp_supply_${++this.waveSupplyCounter}`);
            this._dropPos.set(this._flashpointPos.x + 1.4, this._flashpointPos.y, this._flashpointPos.z);
            this.spawnPowerUpDrop(this._dropPos);
            this.vfx.spawnShockwaveRing(this._flashpointPos, 11.0, 0x34d399, 0.9);
            if (typeof this.audio.playPowerUp === 'function') {
              this.audio.playPowerUp();
            } else {
              this.audio.playPickup();
            }
            this.fireMilestoneBanner('FLASHPOINT CAPTURED', '+750 SCORE · SUPPLY & POWER-UP DROPPED', '#34d399');
            this.flashpointRotateTimer = Math.min(this.flashpointRotateTimer, 16.0);
          }
        } else {
          if (this.flashpointCaptureProgress > 0) {
            this.flashpointCaptureProgress = Math.max(0, this.flashpointCaptureProgress - dt * 0.25);
          }
          this.view.objectiveProgress = this.flashpointCaptureProgress / FLASHPOINT_CAPTURE_SEC;
          this.view.objectiveText = `FLASHPOINT: ${this.view.flashpointName}`;
        }
      }

      this.crossfireClashTimer -= dt;
      if (this.crossfireClashTimer <= 0) {
        this.crossfireClashTimer = 10.0;
        if (this.zombies.activeCount > 0 && this.humans.activeCount > 0) {
          if (this.flashpointActive && !this.flashpointCaptured) {
            this.factions.emitSound(this._flashpointPos, 78, 1.65, 'INFECTED', false);
            this.factions.emitSound(this._flashpointPos, 78, 1.65, 'PURGE_CORPS', false);
          } else {
            const midX = (this.arena.bounds.minX + this.arena.bounds.maxX) * 0.5;
            const midZ = (this.arena.bounds.minZ + this.arena.bounds.maxZ) * 0.5;
            this._clashMid.set(midX, this.arena.getGroundHeight(midX, midZ), midZ);
            this.factions.emitSound(this._clashMid, 72, 1.45, 'INFECTED', false);
            this.factions.emitSound(this._clashMid, 72, 1.45, 'PURGE_CORPS', false);
          }
        }
      }
      if (this.spawnTimer <= 0) {
        this.spawnTimer = 2.4;
        const zTarget = Math.min(this.effectiveMaxZombies, this.sandboxTargetZombies);
        const hTarget = Math.min(this.effectiveMaxHumans, this.sandboxTargetHumans);
        if (this.zombies.activeCount < zTarget) {
          const zPick = SANDBOX_Z_TYPES[Math.floor(Math.random() * SANDBOX_Z_TYPES.length)];
          void this.zombies.spawn(zPick, this.pickSafeZombieSpawn(undefined, 6).clone());
        }
        if (this.humans.activeCount < hTarget) {
          const hPick = SANDBOX_H_TYPES[Math.floor(Math.random() * SANDBOX_H_TYPES.length)];
          void this.humans.spawn(hPick, this.pickSafeHumanSpawn(undefined, 5).clone(), false);
        }
      }
    } else if (this.mode === 'endless_siege') {
      // Optional 30s Helipad Exfil Window on Waves 5, 10, 15... (or ignore to keep pushing waves!)
      if (this.exfilWindowActive && !this.view.extractionActive) {
        this.exfilWindowTimer -= dt;
        const hc = this.arena.helipadCenter;
        const horizDist = Math.hypot(player.position.x - hc.x, player.position.z - hc.z);
        const vertDist = Math.abs(player.position.y - hc.y);
        if (horizDist < 11.5 && vertDist < 3.6) {
          this.triggerExtractionClimax(player);
        } else if (this.exfilWindowTimer <= 0) {
          this.exfilWindowActive = false;
          this.exfilWindowTimer = 0;
          this.fireMilestoneBanner('EXFIL WINDOW CLOSED', 'STAYING IN — PUSH FOR HIGHER WAVES!', '#f97316');
        }
      }

      if (!this.view.extractionActive) {
        const remainingThreats = this.zombies.activeCount + this.humans.activeCount;
        this.view.objectiveProgress = THREE.MathUtils.clamp(
          1 - remainingThreats / Math.max(1, this.waveInitialTotal),
          0,
          1
        );
        this.view.objectiveText = this.exfilWindowActive
          ? `W${this.view.wave} · ${remainingThreats} LEFT · EXFIL ${Math.ceil(this.exfilWindowTimer)}s`
          : `W${this.view.wave} · ${remainingThreats} HOSTILES`;

        // Anti-stall: if <= 4 stragglers persist unchanged for 9s, nudge both factions toward the player
        if (!this.waveSpawning && remainingThreats > 0 && remainingThreats <= 4) {
          if (remainingThreats === this.lastHostileCount) {
            this.hostileStallTimer += dt;
            if (this.hostileStallTimer >= 9.0) {
              this.hostileStallTimer = 0;
              (this.zombies as { nudgeAllToward?: (p: THREE.Vector3) => void }).nudgeAllToward?.(player.position);
              (this.humans as { nudgeAllToward?: (p: THREE.Vector3) => void }).nudgeAllToward?.(player.position);
            }
          } else {
            this.lastHostileCount = remainingThreats;
            this.hostileStallTimer = 0;
          }
        } else {
          this.lastHostileCount = remainingThreats;
          this.hostileStallTimer = 0;
        }

        if (!this.waveSpawning && this.zombies.activeCount === 0 && this.humans.activeCount === 0 && this.spawnTimer <= 0) {
          const clearedWave = this.view.wave;
          this.lastHostileCount = 0;
          this.hostileStallTimer = 0;
          this.view.score += 250 * clearedWave;
          this.view.wave++;
          this.view.waveNumber = this.view.wave;
          const openExfil = clearedWave >= 5 && clearedWave % 5 === 0;
          this.spawnTimer = openExfil ? 4.5 : 3.5;

          const nextMut = this.getWaveMutator(this.view.wave);
          this.view.waveMutatorName = nextMut.name;
          this.view.objectiveTitle = `SURVIVAL OVERDRIVE — W${this.view.wave} · ${nextMut.name}`;
          this.view.objectiveText = `WAVE ${this.view.wave} INBOUND`;
          this.view.objectiveProgress = 0;

          if (this.view.wave >= 3 && unlockSurvivor('clara')) {
            this.fireMilestoneBanner(
              'NEW SURVIVOR UNLOCKED',
              'DR. CLARA "CATALYST" REYES',
              '#34d399'
            );
            this.lastPlayerRef?.onStatusToast?.('★ SURVIVOR UNLOCKED: DR. CLARA "CATALYST" REYES');
          } else if (openExfil) {
            this.exfilWindowActive = true;
            this.exfilWindowTimer = EXFIL_WINDOW_DURATION_SEC;
            this.fireMilestoneBanner(
              `WAVE ${clearedWave} CLEARED · EXFIL OPEN (30s)`,
              'IGNITE HELIPAD FLARE TO EXTRACT — OR KEEP FIGHTING!',
              '#34d399'
            );
          } else {
            this.fireMilestoneBanner(
              `WAVE ${clearedWave} CLEARED`,
              `POWER-UP DROPPED · W${this.view.wave}: ${nextMut.name}`,
              '#f59e0b'
            );
          }
          if (openExfil && !this.exfilWindowActive) {
            this.exfilWindowActive = true;
            this.exfilWindowTimer = EXFIL_WINDOW_DURATION_SEC;
          }

          this.emitRadio(
            `[OVERDRIVE COMMS] Wave ${clearedWave} cleared! Supplies and Combat Power-Up dropped — Wave ${this.view.wave} (${nextMut.name}) inbound!`,
            'AEGIS INTERCOM',
            true,
            false,
            'announcer_wave_clear'
          );
          player.grantSupplyPack();
          pBridge.refillGrenades?.(1, 1);
          this.pruneStaleLootIds();
          this.respawnBetweenWaveSupplies(2);
          const dropAnchor =
            this.arena.supplyPoints.length > 0
              ? this.arena.supplyPoints[clearedWave % this.arena.supplyPoints.length]
              : this.arena.helipadCenter;
          this.spawnPowerUpDrop(dropAnchor);
          void this.spawnWaveActors(this.view.wave);
        }
      } else if (this.spawnTimer <= 0) {
        // Active Exfil Hold pressure during Endless Siege Exfil
        this.spawnTimer = 4.2;
        if (
          this.countNonBossZombies() < Math.min(MAX_ACTIVE_ZOMBIES_CLIMAX, this.effectiveMaxZombies) &&
          this.zombies.activeCount < Math.min(16, this.effectiveMaxZombies)
        ) {
          const zPick = UPLINK_Z_TYPES[Math.floor(Math.random() * UPLINK_Z_TYPES.length)];
          void this.zombies.spawn(zPick, this.pickSafeZombieSpawn(undefined, 5).clone());
        }
        if (
          this.countNonBossHumans() < Math.min(MAX_ACTIVE_HUMANS_CLIMAX, this.effectiveMaxHumans) &&
          this.humans.activeCount < Math.min(7, this.effectiveMaxHumans)
        ) {
          const hPick = SANDBOX_H_TYPES[Math.floor(Math.random() * SANDBOX_H_TYPES.length)];
          void this.humans.spawn(hPick, this.pickSafeHumanSpawn(undefined, 5).clone(), false);
        }
      }
    } else if (this.mode === 'open_world') {
      // 1. Mercy St. Safehouse 25s reusable cooldown tick -> re-enables cyan orb & interact prompt
      if (this.openWorldSafehouseCooldown > 0) {
        this.openWorldSafehouseCooldown = Math.max(0, this.openWorldSafehouseCooldown - dt);
        if (this.openWorldSafehouseCooldown <= 0) {
          this.getTerminalById('safehouse_mercy')?.setActivated(false);
        }
      }

      // 2. Custom Waypoint Pin auto-clear within 8m horizontal distance (zero heap alloc)
      if (this.customWaypoint) {
        const wdx = player.position.x - this.customWaypoint.x;
        const wdz = player.position.z - this.customWaypoint.z;
        if (wdx * wdx + wdz * wdz <= 64.0) {
          this.customWaypoint = null;
          this.audio.playPickup();
          player.onStatusToast?.('WAYPOINT REACHED');
        }
      }

      // 3. Discoverable Open-World POIs (zero-alloc scan)
      const pois = this.arena.pois;
      if (pois) {
        for (let i = 0; i < pois.length; i++) {
          const poi = pois[i];
          if (poi.discovered) continue;
          const pdx = player.position.x - poi.position.x;
          const pdz = player.position.z - poi.position.z;
          if (pdx * pdx + pdz * pdz <= poi.radius * poi.radius) {
            poi.discovered = true;
            this.openWorldDiscoveredPois++;
            this.view.score += 250;
            this.audio.playPickup();
            this.fireMilestoneBanner(
              'ZONE DISCOVERED (+250)',
              poi.name,
              poi.accentColor
            );
            this.syncOpenWorldObjectiveView();
          }
        }
      }

      // 4. Multi-LZ extraction waypoint tracking (extraction flare requires explicit [E] activation so LZs remain usable for UH-60 transit!)
      if (this.isReadyForExtractionClimax()) {
        const nearestPad = this.findNearestHelipad(player.position);
        this.view.helipadPos.copy(nearestPad);
      }

      // 5. Living 90m Encounter Bubble (every 2.2s: recycle > 135m, spawn district-flavored 26m..98m packs!)
      this.openWorldBubbleTimer -= dt;
      if (this.openWorldBubbleTimer <= 0) {
        this.openWorldBubbleTimer = OPEN_WORLD_BUBBLE_TICK_SEC;
        this.tickOpenWorldEncounterBubble(player);
      }

      // 6. Periodic 3-way faction clash acoustic stimulus so Infected & Purge visibly engage near player
      this.crossfireClashTimer -= dt;
      if (this.crossfireClashTimer <= 0) {
        this.crossfireClashTimer = 10.0;
        let zx = 0;
        let zz = 0;
        let zc = 0;
        let hx = 0;
        let hz = 0;
        let hcCount = 0;
        const px = player.position.x;
        const pz = player.position.z;
        const zList = this.zombies.agents;
        for (let i = 0; i < zList.length; i++) {
          const z = zList[i];
          if (!z.alive) continue;
          const dx = z.position.x - px;
          const dz = z.position.z - pz;
          if (dx * dx + dz * dz <= 85 * 85) {
            zx += z.position.x;
            zz += z.position.z;
            zc++;
          }
        }
        const hList = this.humans.agents;
        for (let i = 0; i < hList.length; i++) {
          const h = hList[i];
          if (!h.alive) continue;
          const dx = h.position.x - px;
          const dz = h.position.z - pz;
          if (dx * dx + dz * dz <= 85 * 85) {
            hx += h.position.x;
            hz += h.position.z;
            hcCount++;
          }
        }
        if (zc > 0 && hcCount > 0) {
          const mx = (zx / zc + hx / hcCount) * 0.5;
          const mz = (zz / zc + hz / hcCount) * 0.5;
          this._clashMid.set(mx, this.arena.getGroundHeight(mx, mz), mz);
          this.factions.emitSound(this._clashMid, 64, 1.5, 'INFECTED', false);
          this.factions.emitSound(this._clashMid, 64, 1.5, 'PURGE_CORPS', false);
        }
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
      // Blackout Hunt or Extraction Heist (continuous pressure survival modes)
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
        const zCap = Math.min(climaxActive ? MAX_ACTIVE_ZOMBIES_CLIMAX : isBlackout ? 11 : 9, this.effectiveMaxZombies);
        const hCap = Math.min(climaxActive ? MAX_ACTIVE_HUMANS_CLIMAX : 4, this.effectiveMaxHumans);
        if (this.countNonBossZombies() < zCap && this.zombies.activeCount < this.effectiveMaxZombies) {
          const zTable = isBlackout
            ? BLACKOUT_Z_TYPES
            : this.view.uplinkActive
            ? UPLINK_Z_TYPES
            : SANDBOX_Z_TYPES;
          void this.zombies.spawn(
            zTable[Math.floor(Math.random() * zTable.length)],
            this.pickSafeZombieSpawn(undefined, 5).clone()
          );
        }
        if (this.countNonBossHumans() < hCap && this.humans.activeCount < this.effectiveMaxHumans) {
          const hTable = isBlackout ? BLACKOUT_H_TYPES : SANDBOX_H_TYPES;
          void this.humans.spawn(
            hTable[Math.floor(Math.random() * hTable.length)],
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
            this.mode === 'open_world'
              ? '[EVAC-09 PILOT · RADIO] Skids down on the extraction LZ! Get aboard now!'
              : '[EVAC-09 PILOT · RADIO] Skids down on East Crane Helipad! Get to the LZ now!',
            'EVAC-09 PILOT · RADIO',
            true,
            true,
            'pilot_touchdown'
          );
        }

        if (this.view.extractionTimer <= 0 && distToPad < 16.0) {
          if (this.modules.mod_branching_endings && this.isStoryCampaignMode()) {
            this.view.endingChoicesAvailable = true;
          } else if (this.siegeExfilActive) {
            this.siegeExfilActive = false;
            const wavesCleared = Math.max(1, this.view.wave - 1);
            this.finalizeVictory(
              'SURVIVAL OVERDRIVE EXFILTRATED',
              `${player.profile.callsign} cleared ${wavesCleared} mutator waves and exfiltrated ${this.arena.name} aboard EVAC-09 with ${this.view.score} pts!`,
              'EXFIL COMPLETE'
            );
          } else if (this.mode === 'open_world') {
            this.finalizeVictory(
              'NEW MERIDIAN EXTRACTION COMPLETE',
              `${player.profile.callsign} completed ${this.openWorldContractsDone}/${this.openWorldContractsTotal} contracts and discovered ${this.openWorldDiscoveredPois}/${this.openWorldTotalPois} POIs in New Meridian (${this.view.score} pts)!`,
              'NEW MERIDIAN EXTRACTED'
            );
          } else if (this.mode === 'blackout_containment') {
            this.finalizeVictory(
              'BLACKOUT HUNT CLEARED',
              `All ${this.arena.terminals.length} power breakers restored under blackout stalker assault. MEDEVAC airlifted ${player.profile.callsign} cleanly out of ${this.arena.name}!`,
              'MEDEVAC COMPLETE'
            );
          } else {
            this.finalizeVictory(
              'EXTRACTION HEIST COMPLETE',
              `EVAC-09 cleared ${this.arena.name} with all ${this.view.bioDrivesTotal} encrypted immunity Bio-Drives intact!`,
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
        if (!this.scorchedSpecimenSpawned && this.isBossAlive('specimen0')) {
          this.scorchedSpecimenSpawned = true;
        }
        if (!this.scorchedWardenSpawned && this.isBossAlive('warden')) {
          this.scorchedWardenSpawned = true;
        }
        const needsSpecimen =
          !this.scorchedSpecimenSpawned && !this.scorchedSpecimenSpawning && !this.isBossAlive('specimen0');
        const needsWarden =
          !this.scorchedWardenSpawned && !this.scorchedWardenSpawning && !this.isBossAlive('warden');
        if (needsSpecimen || needsWarden) {
          this.scorchedRetryTimer -= dt;
          if (this.scorchedRetryTimer <= 0) {
            this.scorchedRetryTimer = 1.0;
            const gen = this.runGeneration;
            if (needsSpecimen) {
              this.scorchedSpecimenSpawning = true;
              void this.zombies
                .spawn('specimen0', this.pickSafeZombieSpawn(0, 5).clone(), true)
                .then((ag) => {
                  if (gen !== this.runGeneration) return;
                  if (ag) this.scorchedSpecimenSpawned = true;
                })
                .finally(() => {
                  if (gen === this.runGeneration) this.scorchedSpecimenSpawning = false;
                });
            }
            if (needsWarden) {
              this.scorchedWardenSpawning = true;
              void this.humans
                .spawn('warden', this.pickSafeHumanSpawn(0, 5).clone(), false)
                .then((ag) => {
                  if (gen !== this.runGeneration) return;
                  if (ag) this.scorchedWardenSpawned = true;
                })
                .finally(() => {
                  if (gen === this.runGeneration) this.scorchedWardenSpawning = false;
                });
            }
          }
        }
        this.updateScorchedEarthTelemetry();
      }
    }

    // 6. Smooth Adaptive Combat Music Intensity (0.15 idle -> 0.55 combat/flashpoint -> 0.85 frenzy/stress -> 1.0 bosses/climax)
    let targetMusic = 0.15;
    if (
      this.view.extractionActive ||
      this.view.uplinkActive ||
      this.view.activeEndingMode === 'scorched_earth' ||
      this.isBossAlive('specimen0') ||
      this.isBossAlive('warden')
    ) {
      targetMusic = 1.0;
    } else if (
      this.view.stress >= 68 ||
      nearbyThreats >= 5 ||
      this.comboCount >= 3 ||
      (this.mode === 'endless_siege' && this.activeWaveIsFrenzy) ||
      (this.mode === 'crossfire_sandbox' &&
        this.flashpointActive &&
        !this.flashpointCaptured &&
        this.flashpointCaptureProgress > 0.1)
    ) {
      targetMusic = 0.85;
    } else if (
      nearbyThreats >= 1 ||
      this.view.stress >= 28 ||
      (this.mode === 'crossfire_sandbox' && this.flashpointActive && !this.flashpointCaptured)
    ) {
      targetMusic = 0.55;
    }
    this.view.musicIntensity = THREE.MathUtils.lerp(
      this.view.musicIntensity,
      targetMusic,
      Math.min(1, dt * 1.8)
    );
    this.audio.setMusicIntensity?.(this.view.musicIntensity);

    this.arena.updateVisuals(timeSec, this.view.chopperAltitude, this.view.extractionActive);
  }

  /**
   * 90m living open-world encounter bubble (invoked every 2.2s):
   * Recycles non-boss actors beyond 135m, spawns district-flavored replacements strictly within 26m..98m
   * with >= 14m Mortal-Enemies separation and strict mobile/desktop caps.
   */
  private tickOpenWorldEncounterBubble(player: PlayerController): void {
    const px = player.position.x;
    const pz = player.position.z;

    this.zombies.recycleBeyondDistance(px, pz, OPEN_WORLD_RECYCLE_DIST_M);
    this.humans.recycleBeyondDistance(px, pz, OPEN_WORLD_RECYCLE_DIST_M);

    const ambientZ = this.isMobileDevice
      ? Math.min(8, this.effectiveMaxZombies)
      : Math.min(this.effectiveMaxZombies, Math.max(8, Math.round(this.effectiveMaxZombies * 0.65)));
    const ambientH = this.isMobileDevice
      ? Math.min(4, this.effectiveMaxHumans)
      : Math.min(this.effectiveMaxHumans, Math.max(4, Math.round(this.effectiveMaxHumans * 0.65)));
    const climaxZ = this.isMobileDevice
      ? Math.min(MAX_ACTIVE_ZOMBIES_CLIMAX, this.effectiveMaxZombies)
      : Math.min(this.effectiveMaxZombies, Math.max(MAX_ACTIVE_ZOMBIES_CLIMAX, Math.round(this.effectiveMaxZombies * 0.55)));
    const climaxH = this.isMobileDevice
      ? Math.min(MAX_ACTIVE_HUMANS_CLIMAX, this.effectiveMaxHumans)
      : Math.min(this.effectiveMaxHumans, Math.max(MAX_ACTIVE_HUMANS_CLIMAX, Math.round(this.effectiveMaxHumans * 0.55)));
    const zTarget = this.view.extractionActive ? climaxZ : ambientZ;
    const hTarget = this.view.extractionActive ? climaxH : ambientH;

    // Select 6-biome encounter pools by player XZ (keeping Infected & Purge mutually hostile and >=14m apart)
    let zPool = OW_ROAD_Z;
    let hPool = OW_ROAD_H;
    if (pz < -180) {
      if (px < 20) {
        zPool = OW_FOB_Z;
        hPool = OW_FOB_H;
      } else {
        zPool = OW_TIMBER_Z;
        hPool = OW_TIMBER_H;
      }
    } else if (pz < -112) {
      zPool = OW_RIVER_Z;
      hPool = OW_RIVER_H;
    } else if (pz <= 118) {
      if (px < -84) {
        zPool = OW_WARD5_Z;
        hPool = OW_WARD5_H;
      } else if (px <= 84) {
        zPool = OW_SECTOR7_Z;
        hPool = OW_SECTOR7_H;
      } else {
        zPool = OW_SEKTOR9_Z;
        hPool = OW_SEKTOR9_H;
      }
    }

    // Spawn Infected per 2.2s tick within 26m..98m (2/tick on Low/Med/Mobile, 3/tick on High/Ultra)
    let zActive = this.zombies.activeCount + this.openWorldPendingZombies;
    let zNonBoss = this.countNonBossZombies() + this.openWorldPendingZombies;
    const zPerTick = !this.isMobileDevice && this.effectiveMaxZombies >= 24 ? 3 : 2;
    const gen = this.runGeneration;
    for (let s = 0; s < zPerTick && zNonBoss < zTarget && zActive < this.effectiveMaxZombies; s++) {
      const pos = this.sampleOpenWorldBubbleSpawn(px, pz, 'zombie', OPEN_WORLD_SPAWN_MIN_M, OPEN_WORLD_SPAWN_MAX_M);
      if (!pos) break;
      const zKind = zPool[Math.floor(Math.random() * zPool.length)];
      const zSlot = this.reservePendingSpawn(pos.x, pos.z, 'zombie');
      zActive++;
      zNonBoss++;
      this.openWorldPendingZombies++;
      void this.zombies.spawn(zKind, pos.clone()).finally(() => {
        this.releasePendingSpawn(zSlot, gen);
        if (gen === this.runGeneration) {
          this.openWorldPendingZombies = Math.max(0, this.openWorldPendingZombies - 1);
        }
      });
    }

    // Spawn up to 1 Purge Corps trooper (or unoccupied nearby watchtower sniper within 32m..94m) per 2.2s tick
    const hNonBoss = this.countNonBossHumans() + this.openWorldPendingHumans;
    const hActive = this.humans.activeCount + this.openWorldPendingHumans;
    if (hNonBoss < hTarget && hActive < this.effectiveMaxHumans) {
      let spawnedPerch = false;
      const perches = this.arena.watchtowerPerches;
      if (perches && perches.length > 0) {
        const oppMinSq = 14.0 * 14.0;
        const hList = this.humans.agents;
        const zList = this.zombies.agents;
        for (let p = 0; p < perches.length; p++) {
          const perchBit = 1 << p;
          if ((this.openWorldPendingPerchMask & perchBit) !== 0) continue;
          const perch = perches[p];
          if (this.isOpenWorldSpawnExcluded(perch.x, perch.z)) continue;
          const pdx = perch.x - px;
          const pdz = perch.z - pz;
          const pdSq = pdx * pdx + pdz * pdz;
          if (pdSq < 32 * 32 || pdSq > 94 * 94) continue;
          let blocked = false;
          for (let i = 0; i < hList.length; i++) {
            const h = hList[i];
            if (!h.alive) continue;
            const ddx = h.position.x - perch.x;
            const ddz = h.position.z - perch.z;
            if (ddx * ddx + ddz * ddz <= 64) {
              blocked = true;
              break;
            }
          }
          if (!blocked) {
            // Mortal-Enemies Purity: never perch a Watchman within 14m of any alive Infected
            for (let i = 0; i < zList.length; i++) {
              const zA = zList[i];
              if (!zA.alive) continue;
              const ddx = zA.position.x - perch.x;
              const ddz = zA.position.z - perch.z;
              if (ddx * ddx + ddz * ddz < oppMinSq) {
                blocked = true;
                break;
              }
            }
          }
          if (!blocked && this.hasPendingSpawnConflict(perch.x, perch.z, 'human', 64, oppMinSq)) {
            blocked = true;
          }
          if (!blocked) {
            const perchSlot = this.reservePendingSpawn(perch.x, perch.z, 'human');
            this.openWorldPendingPerchMask |= perchBit;
            this.openWorldPendingHumans++;
            void this.humans.spawn('watchman', perch.clone(), true).finally(() => {
              this.releasePendingSpawn(perchSlot, gen);
              if (gen === this.runGeneration) {
                this.openWorldPendingPerchMask &= ~perchBit;
                this.openWorldPendingHumans = Math.max(0, this.openWorldPendingHumans - 1);
              }
            });
            spawnedPerch = true;
            break;
          }
        }
      }
      if (!spawnedPerch) {
        const pos = this.sampleOpenWorldBubbleSpawn(px, pz, 'human', OPEN_WORLD_SPAWN_MIN_M, OPEN_WORLD_SPAWN_MAX_M);
        if (pos) {
          const hKind = hPool[Math.floor(Math.random() * hPool.length)];
          const hSlot = this.reservePendingSpawn(pos.x, pos.z, 'human');
          this.openWorldPendingHumans++;
          void this.humans.spawn(hKind, pos.clone(), false).finally(() => {
            this.releasePendingSpawn(hSlot, gen);
            if (gen === this.runGeneration) {
              this.openWorldPendingHumans = Math.max(0, this.openWorldPendingHumans - 1);
            }
          });
        }
      }
    }
  }

  private getOrCreateSharedAssets(): SharedPickupAssets {
    if (this.sharedAssets) return this.sharedAssets;

    // Shared 256×256 procedural brushed tactical metal / ballistic canvas micro-texture
    // + linear-space bumpMap clone (WebGPU & WebGL2 safe, zero extra draw calls!).
    const pickupSurfaceTex = createPickupSurfaceTexture();
    const pickupBumpTex = pickupSurfaceTex.clone();
    pickupBumpTex.colorSpace = THREE.NoColorSpace;
    pickupBumpTex.needsUpdate = true;

    // 1. Supply Cache — Heavy chamfered Pelican/military tactical footlocker (1 DC, realistic PBR)
    const supplyGeom = buildSupplyCachePickupGeometry();
    const supplyMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      map: pickupSurfaceTex,
      bumpMap: pickupBumpTex,
      bumpScale: 0.014,
      emissive: 0x102818,
      emissiveIntensity: 0.10,
      roughness: 0.56,
      metalness: 0.32
    });

    // 2. Bio-Drive — 24-seg precision cryo containment cylinder + cooling fins + titanium roll-cage (1 DC)
    const biodriveGeom = buildBioDrivePickupGeometry();
    const biodriveMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      map: pickupSurfaceTex,
      bumpMap: pickupBumpTex,
      bumpScale: 0.012,
      emissive: 0x0e5668,
      emissiveIntensity: 0.24,
      roughness: 0.30,
      metalness: 0.52
    });

    // 3. Ghost Broadcast Radio Log — Detailed PRC-152 military field transceiver + spring whip antenna (1 DC)
    const radiologGeom = buildRadioLogPickupGeometry();
    const radiologMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      map: pickupSurfaceTex,
      bumpMap: pickupBumpTex,
      bumpScale: 0.014,
      emissive: 0x4a2c06,
      emissiveIntensity: 0.16,
      roughness: 0.48,
      metalness: 0.42
    });

    // 4. Tactical Ammo Can Drop / Armory Crate — Authentic M2A1 steel ammo box + 4 brass cartridges (1 DC)
    const ammoGeom = buildAmmoCanPickupGeometry();
    const ammoMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      map: pickupSurfaceTex,
      bumpMap: pickupBumpTex,
      bumpScale: 0.015,
      emissive: 0x523b08,
      emissiveIntensity: 0.14,
      roughness: 0.44,
      metalness: 0.46
    });

    // 5. Trauma Medkit Drop — Contoured hard-shell EMT trauma case + embossed medical cross (1 DC)
    const medkitGeom = buildMedkitPickupGeometry();
    const medkitMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      map: pickupSurfaceTex,
      bumpMap: pickupBumpTex,
      bumpScale: 0.011,
      emissive: 0x10301c,
      emissiveIntensity: 0.10,
      roughness: 0.44,
      metalness: 0.18
    });

    // 6. Ward 5 Medical Records Encrypted Intel Pack — Grounded PBR slate case (1 DC in Ward 5 only)
    const intelGeom = buildEncryptedIntelPackGeometry();
    const intelMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      map: pickupSurfaceTex,
      bumpMap: pickupBumpTex,
      bumpScale: 0.012,
      roughness: 0.46,
      metalness: 0.38
    });

    // 7. Catalyst FP-01 Vaccine Vial Cryo-Pickup — Grounded frosted titanium + amber serum ampoule (1 DC in Ch3 vault only)
    const vialGeom = buildVaccineVialCryoPickupGeometry();
    const vialMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      map: pickupSurfaceTex,
      bumpMap: pickupBumpTex,
      bumpScale: 0.01,
      emissive: 0x14382c,
      emissiveIntensity: 0.14,
      roughness: 0.32,
      metalness: 0.56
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
      medkit: makeInstanced('medkit', medkitGeom, medkitMat),
      intel: makeInstanced('intel', intelGeom, intelMat),
      vial: makeInstanced('vial', vialGeom, vialMat)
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
        intelGeom,
        vialGeom,
        convoyPillarGeom,
        convoyRingGeom
      ],
      materials: [
        supplyMat,
        biodriveMat,
        radiologMat,
        ammoMat,
        medkitMat,
        intelMat,
        vialMat,
        convoyPillarMat,
        convoyRingMat
      ],
      textures: [pickupSurfaceTex, pickupBumpTex],
      instancedMeshes,
      convoyPillarGeom,
      convoyPillarMat,
      convoyRingGeom,
      convoyRingMat
    };

    return this.sharedAssets;
  }

  private setConvoyBeaconVisible(visible: boolean, pos?: THREE.Vector3, colorHex = 0x32ff76): void {
    if (!visible) {
      if (this.convoyBeaconGroup) {
        this.convoyBeaconGroup.visible = false;
      }
      return;
    }

    const a = this.getOrCreateSharedAssets();
    a.convoyPillarMat.color.setHex(colorHex);
    a.convoyRingMat.color.setHex(colorHex);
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

  private syncPickupInstances(timeSec: number, force = true): void {
    if (!this.sharedAssets) return;
    if (!force && !this._pickupsDirty) return;
    this._pickupsDirty = false;
    this._lastPickupSyncSec = timeSec;

    this._pickupCounts.supply = 0;
    this._pickupCounts.biodrive = 0;
    this._pickupCounts.radiolog = 0;
    this._pickupCounts.ammo = 0;
    this._pickupCounts.medkit = 0;
    this._pickupCounts.intel = 0;
    this._pickupCounts.vial = 0;

    // Ground ALL health/ammo/supply/intel/vial/biodrive pickups cleanly ON the surface (groundY + 0.08,
    // deterministic static yaw — ZERO cartoon neon bobbing or spinning hover!).
    for (let i = 0; i < this.pickups.length; i++) {
      const p = this.pickups[i];
      if (p.collected) continue;
      const slot = this._pickupCounts[p.kind];
      if (slot >= MAX_PICKUP_INSTANCES_PER_KIND) continue;

      const isPowerUp = Boolean(p.powerUpKind);
      this._pickupPos.set(p.pos.x, p.baseY + 0.08, p.pos.z);
      this._pickupEuler.set(0, p.phase, 0);
      this._pickupQuat.setFromEuler(this._pickupEuler);
      this._pickupScale.setScalar(p.isArmoryCrate ? 1.24 : isPowerUp ? 1.12 : 1.0);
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

    // Leak-free pooling: recycle an existing collected non-armory slot of matching transient kind,
    // or recycle oldest transient drop if active count for this kind approaches MAX_PICKUP_INSTANCES_PER_KIND!
    const isReusableKind = kind === 'ammo' || kind === 'medkit' || kind === 'supply';
    let recycleSlot: PickupEntity | null = null;
    let oldestTransientActive: PickupEntity | null = null;
    let activeForKind = 0;

    for (let i = 0; i < this.pickups.length; i++) {
      const existing = this.pickups[i];
      if (existing.kind !== kind) continue;
      if (!existing.collected) {
        activeForKind++;
        if (existing.isEnemyDrop && !existing.isArmoryCrate && !oldestTransientActive) {
          oldestTransientActive = existing;
        }
      } else if (isReusableKind && !existing.isArmoryCrate && !existing.powerUpKind && !recycleSlot) {
        recycleSlot = existing;
      }
    }

    const slotToReuse =
      recycleSlot ?? (activeForKind >= MAX_PICKUP_INSTANCES_PER_KIND ? oldestTransientActive : null);

    let entity: PickupEntity;
    if (slotToReuse) {
      slotToReuse.id = id;
      slotToReuse.pos.set(pos.x, baseY, pos.z);
      slotToReuse.baseY = baseY;
      slotToReuse.collected = false;
      slotToReuse.logIndex = logIndex;
      slotToReuse.isEnemyDrop = false;
      slotToReuse.isArmoryCrate = false;
      slotToReuse.respawnTimer = 0;
      slotToReuse.powerUpKind = undefined;
      slotToReuse.phase = ((pos.x * 0.37 + pos.z * 0.53) % (Math.PI * 2));
      entity = slotToReuse;
    } else {
      entity = {
        id,
        kind,
        pos: new THREE.Vector3(pos.x, baseY, pos.z),
        baseY,
        collected: false,
        logIndex,
        phase: ((pos.x * 0.37 + pos.z * 0.53) % (Math.PI * 2))
      };
      this.pickups.push(entity);
    }

    this._pickupsDirty = true;
    this.syncPickupInstances(this.elapsedSec, true);
    return entity;
  }

  private clearPickups(): void {
    this.pickups.length = 0;
    this._pickupsDirty = false;
    this._lastPickupSyncSec = -10;
    for (let k = 0; k < PICKUP_KINDS.length; k++) {
      this._pickupCounts[PICKUP_KINDS[k]] = 0;
    }
    if (this.sharedAssets) {
      for (let k = 0; k < PICKUP_KINDS.length; k++) {
        const inst = this.sharedAssets.instancedMeshes[PICKUP_KINDS[k]];
        inst.count = 0;
        inst.visible = false;
        inst.instanceMatrix.needsUpdate = true;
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
    this.lootDroppedIds.clear();
    this.hvtAgentIds.clear();
    this.convoySprinters.length = 0;
    this.lastPlayerRef = null;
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
      for (let i = 0; i < this.sharedAssets.textures.length; i++) {
        this.sharedAssets.textures[i].dispose();
      }
      this.sharedAssets = null;
    }
  }
}
