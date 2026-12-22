import type * as THREE from 'three';
import type { WorldStreamer } from '../engine/WorldStreamer';

export type ArenaId = 'new_meridian' | 'sector7' | 'ward5' | 'sektor9';

export type GameModeId =
  | 'open_world'
  | 'story_campaign'
  | 'blackout_containment'
  | 'crossfire_sandbox'
  | 'endless_siege'
  | 'scavenge_extraction'
  | 'story_escape';

export interface ArenaBounds {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

export const DEFAULT_ARENA_BOUNDS: Readonly<ArenaBounds> = {
  minX: -78.2,
  maxX: 78.2,
  minZ: -58.2,
  maxZ: 58.2
};

export interface ArenaZone {
  id: string;
  name: string;
  subtitle: string;
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
  accentColor: string;
}

export interface ArenaTerminal {
  id: string;
  label: string;
  kind: 'terminal' | 'breaker' | 'jammer' | 'relay';
  position: THREE.Vector3;
  radius: number;
  activated: boolean;
  setActivated: (on: boolean) => void;
}

export interface ArenaTransitGate {
  id: string;
  label: string;
  position: THREE.Vector3;
  radius: number;
  targetArenaId: ArenaId | null;
  targetLabel: string;
  unlocked: boolean;
  setUnlocked: (unlocked: boolean) => void;
}

export interface ArenaCinematicPoints {
  introStart: THREE.Vector3;
  introMid: THREE.Vector3;
  introEnd: THREE.Vector3;
  lookTarget: THREE.Vector3;
  gateFocus: THREE.Vector3;
}

export interface DestructibleProp {
  id: string;
  kind: 'barrel' | 'crate';
  position: THREE.Vector3;
  radius: number;
  height: number;
  hp: number;
  maxHp: number;
  alive: boolean;
  instanceIndex: number;
  mesh?: THREE.InstancedMesh;
  colliderIndex?: number;
  /** True for volatile fuel/hazard drums that detonate with AoE blast on destruction. */
  explosive?: boolean;
  blastRadius?: number;
  blastDamage?: number;
}

export interface ShootableLight {
  id: string;
  position: THREE.Vector3;
  alive: boolean;
  beamMesh?: THREE.Mesh;
  haloIndex?: number;
  radius: number;
}

export interface CoverNode {
  /** World-space position where an AI defender stands/crouches behind cover. */
  position: THREE.Vector3;
  /** Outward unit normal pointing from the cover obstacle toward the defender (threats in -normal are shielded). */
  normal: THREE.Vector3;
  /** True for waist-high cover (jersey barriers, low walls) that can be vaulted or peeked over. */
  isWaistHigh: boolean;
}

export interface ArenaMeta {
  id: ArenaId;
  name: string;
  subtitle: string;
  description: string;
  defaultNight: boolean;
  accentColor: string;
  sizeLabel: string;
  recommendedMode: GameModeId;
  signatureModeTitle: string;
  signatureModeDesc: string;
  chapterIndex: 1 | 2 | 3;
  chapterTitle: string;
  nextArenaId: ArenaId | null;
}

export interface MinimapRect {
  x: number;
  z: number;
  w: number;
  h: number;
  angle?: number;
  kind: 'railcar' | 'building' | 'barrier' | 'watchtower' | 'helipad' | 'zone_red' | 'zone_yellow';
}

export type MinimapFeature =
  | {
      type: 'rect';
      x: number;
      z: number;
      w: number;
      h: number;
      angle?: number;
      fill?: string;
      stroke?: string;
      lineWidth?: number;
      label?: string;
      labelColor?: string;
      kind?: MinimapRect['kind'] | 'catwalk' | 'corridor' | 'courtyard' | 'prop';
    }
  | {
      type: 'line';
      x0: number;
      z0: number;
      x1: number;
      z1: number;
      stroke?: string;
      lineWidth?: number;
      dashed?: boolean;
    }
  | {
      type: 'circle';
      x: number;
      z: number;
      radius: number;
      fill?: string;
      stroke?: string;
      lineWidth?: number;
      label?: string;
      labelColor?: string;
    };

export interface NavOffMeshLink {
  start: [number, number, number];
  end: [number, number, number];
  /** 'vault' links are traversed only by canVault actors; 'climb' links connect stairs/ladders/platforms. */
  kind?: 'vault' | 'climb';
  radius?: number;
  bidirectional?: boolean;
}

export interface ArenaChopper {
  group: THREE.Group;
  mainRotor: THREE.Object3D;
  tailRotor: THREE.Object3D;
  spotlightCone: THREE.Mesh;
  strobeMat: THREE.MeshBasicMaterial;
  cabinLight?: THREE.PointLight;
}

export interface OpenWorldPOI {
  id: string;
  name: string;
  subtitle: string;
  kind: 'safehouse' | 'contract' | 'landmark' | 'helipad';
  position: THREE.Vector3;
  radius: number;
  accentColor: string;
  districtId: string;
  discovered: boolean;
  completed: boolean;
  terminalId?: string;
}

export interface ArenaTheaterLzMeta {
  id: string;
  code: string;
  name: string;
  biome: string;
  pos: THREE.Vector3;
}

export interface ArenaData {
  id: ArenaId;
  name: string;
  bounds: ArenaBounds;
  group: THREE.Group;
  navMeshes: THREE.Mesh[];
  vaultLinks: NavOffMeshLink[];
  minimapRects: MinimapRect[];
  minimapFeatures: MinimapFeature[];
  destructibles: DestructibleProp[];
  shootableLights: ShootableLight[];
  coverNodes: CoverNode[];
  zones: ArenaZone[];
  terminals: ArenaTerminal[];
  transitGate: ArenaTransitGate;
  getZoneAt: (x: number, z: number) => ArenaZone | null;
  cinematicPoints: ArenaCinematicPoints;
  playerSpawn: THREE.Vector3;
  zombieSpawns: THREE.Vector3[];
  humanSpawns: THREE.Vector3[];
  watchtowerPerches: THREE.Vector3[];
  supplyPoints: THREE.Vector3[];
  bioDrivePoints: THREE.Vector3[];
  radioLogPoints: THREE.Vector3[];
  helipadCenter: THREE.Vector3;
  chopper: ArenaChopper;
  beaconMeshes: THREE.Mesh[];
  getGroundHeight: (x: number, z: number) => number;
  update: (dt: number, elapsed: number, isNight: boolean, playerX?: number, playerZ?: number) => void;
  updateVisuals: (timeSec: number, chopperAltitude: number, extractionActive: boolean) => void;
  damageDestructible: (id: string, dmg: number) => { destroyed: boolean; prop: DestructibleProp } | null;
  shatterLight: (id: string) => boolean;
  dispose: () => void;
  /** Live-adjusts the active non-shadow world PointLight budget (`0` on Low/Mobile). */
  setLightBudget?: (maxWorldLights: number) => void;
  /** Returns the current count of visible non-shadow world PointLights in this arena. */
  getActiveLightCount?: () => number;
  /** True for seamless multi-district open-world maps (`new_meridian`). */
  isOpenWorld?: boolean;
  /** Optional district streamer for Always-On UHD open-world culling (<= 100 DC). */
  worldStreamer?: WorldStreamer;
  /** Discoverable open-world POIs, safehouses, and side contracts. */
  pois?: OpenWorldPOI[];
  /** Additional district extraction helipad coordinates in open-world mode. */
  secondaryHelipads?: THREE.Vector3[];
  /** Optional 6-LZ metadata for open-world theater map & UH-60 transit. */
  theaterLzs?: ArenaTheaterLzMeta[];
  /** Optional flight-route pairs between theater LZ IDs. */
  flightRoutes?: ReadonlyArray<[string, string]>;
  /** Optional continuous water elevation (`-1.35m` in open-world theater). */
  waterLevelY?: number;
  /** Optional deterministic topographic base map baker for Minimap/Full World Map. */
  bakeMapBaseLayer?: (
    width: number,
    height: number,
    bounds: { minX: number; maxX: number; minZ: number; maxZ: number }
  ) => ImageData;
}

export type ActiveGameModeId = Exclude<GameModeId, 'story_escape'>;

export interface GameModeIdentity {
  id: ActiveGameModeId;
  title: string;
  shortTitle: string;
  badge: string;
  tagline: string;
  description: string;
  accentColor: string;
  recommendedArena: ArenaId;
}

export const GAME_MODE_IDENTITIES: Record<ActiveGameModeId, GameModeIdentity> = {
  open_world: {
    id: 'open_world',
    title: 'Open World',
    shortTitle: 'OPEN WORLD',
    badge: '6 BIOMES',
    tagline: '760m × 600m Quarantine Theater · 6 Biomes · UH-60 LZ Transit',
    description:
      'Seamless mountain-to-coast quarantine theater spanning Command FOB Vanguard, Northern Timber Camp, Flooded River Valley & Bridges, Ward 5 Hospital, Sector 7 Rail Yard, and Sektor-9 Coastal Foundry. Complete contracts in any order and fly UH-60 Black Hawk transit across all 6 landing zones.',
    accentColor: '#22d3ee',
    recommendedArena: 'new_meridian'
  },
  story_campaign: {
    id: 'story_campaign',
    title: 'Story Campaign',
    shortTitle: 'STORY CAMPAIGN',
    badge: '3 CHAPTERS',
    tagline: 'Ward 5 → Sector 7 → Sektor-9 · Directive 9 Finale',
    description:
      'Three-chapter finite Halo-style campaign with live Commander Vance PA hijacks, 6 voiced Voss conspiracy logs, and 3 branching rooftop endings.',
    accentColor: '#38bdf8',
    recommendedArena: 'ward5'
  },
  endless_siege: {
    id: 'endless_siege',
    title: 'Survival Overdrive',
    shortTitle: 'SURVIVAL OVERDRIVE',
    badge: 'MUTATOR WAVES',
    tagline: 'Rotating Wave Mutators · Power-Ups · Wave 5/10/15 Exfil',
    description:
      'Escalating multi-tier waves with Purge Strike Teams, Sprinter Frenzy, Bio-Overload, Blood Moon Rush, Dual-Boss Apocalypse, and optional 30s Exfil Windows.',
    accentColor: '#f97316',
    recommendedArena: 'sektor9'
  },
  crossfire_sandbox: {
    id: 'crossfire_sandbox',
    title: 'Faction Warzone',
    shortTitle: 'FACTION WARZONE',
    badge: 'FLASHPOINTS',
    tagline: '3-Way War · Rotating Contested Flashpoints · Free Transit',
    description:
      'Live three-way faction war with rotating 55s Contested Flashpoints (+750 score & guaranteed Power-Ups), live unit sliders, and open sector transit gates.',
    accentColor: '#e6a832',
    recommendedArena: 'sector7'
  },
  blackout_containment: {
    id: 'blackout_containment',
    title: 'Blackout Hunt',
    shortTitle: 'BLACKOUT HUNT',
    badge: 'DARK BREAKER',
    tagline: 'Power Grid Failure · Stalker Ambushes · 45s Medevac LZ',
    description:
      'Pitch-dark corridors overrun by Night Stalkers and Purge Breachers. Every restored breaker surges score & drops a Combat Power-Up toward Medevac extraction.',
    accentColor: '#36d6b8',
    recommendedArena: 'ward5'
  },
  scavenge_extraction: {
    id: 'scavenge_extraction',
    title: 'Extraction Heist',
    shortTitle: 'EXTRACTION HEIST',
    badge: 'HVT RAIDS',
    tagline: 'HVT-Guarded Bio-Drives · Convoy Distress · LZ Defense',
    description:
      'Raid encrypted Bio-Drives guarded by Brute & Shield HVT mini-bosses for bounty Power-Ups, rescue trapped convoys, and survive the helipad airlift.',
    accentColor: '#22d3ee',
    recommendedArena: 'sector7'
  }
};

export const ARENA_CATALOG: readonly ArenaMeta[] = [
  {
    id: 'new_meridian',
    name: 'NEW MERIDIAN: QUARANTINE THEATER',
    subtitle: '6-Biome Open World · FOB Ridge ↔ River Valley ↔ Coastal Port',
    description:
      'Full 760m × 600m mountain-to-coast quarantine theater with rolling terrain, winding river & steel suspension bridges, pine-covered Command FOB Vanguard, Northern Timber Camp, Flooded Highway Village, Ward 5 Hospital, Sector 7 Rail Yard, Sektor-9 Coastal Foundry, and live UH-60 Helicopter Transit across 6 LZs.',
    defaultNight: false,
    accentColor: '#22d3ee',
    sizeLabel: '760m × 600m',
    recommendedMode: 'open_world',
    signatureModeTitle: 'Open World',
    signatureModeDesc:
      'Deploy on foot or fly UH-60 Black Hawk transit across 6 Landing Zones, navigate winding dirt switchbacks and river bridges, restock at Safehouses, clear contracts in any order, and open the Topographic Theater Map (M).',
    chapterIndex: 1,
    chapterTitle: 'Open World — New Meridian Quarantine Theater',
    nextArenaId: null
  },
  {
    id: 'ward5',
    name: 'WARD 5: QUARANTINE HOSPITAL',
    subtitle: 'Chapter I · Claustrophobic CQB Bio-Containment Wing',
    description:
      'Tight tiled clinical corridors, central glass nurse station loop, North Morgue cryo-wing, Armory Overclock crates, and East Ambulance Transit Gate to Sector 7.',
    defaultNight: false,
    accentColor: '#36d6b8',
    sizeLabel: '110m × 90m',
    recommendedMode: 'blackout_containment',
    signatureModeTitle: 'Blackout Hunt',
    signatureModeDesc:
      'Restore all 3 hospital power breakers in pitch-dark corridors under Night Stalker & Breacher ambushes—earning Power-Ups per breaker—to unlock 45s Medevac extraction.',
    chapterIndex: 1,
    chapterTitle: 'Chapter I — Ward 5 Triage Betrayal',
    nextArenaId: 'sector7'
  },
  {
    id: 'sector7',
    name: 'SECTOR 7: URBAN TRANSIT YARD',
    subtitle: 'Chapter II · Quarantine Rail Switchyard & Freight Spur',
    description:
      'Open multi-lane rail yard flanked by an infested brick freight depot, Purge Corps watchtower outpost, Armory Overclock crates, and East Armored Freight Spur to Sektor-9.',
    defaultNight: false,
    accentColor: '#e6a832',
    sizeLabel: '160m × 120m',
    recommendedMode: 'crossfire_sandbox',
    signatureModeTitle: 'Faction Warzone',
    signatureModeDesc:
      'Live three-way faction war with rotating 55s Contested Flashpoints (+750 score & Power-Up drops), real-time spawn sliders, and open East Transit Gates.',
    chapterIndex: 2,
    chapterTitle: 'Chapter II — Sector 7 Crossfire Corridor',
    nextArenaId: 'sektor9'
  },
  {
    id: 'sektor9',
    name: 'SEKTOR-9: INDUSTRIAL FACTORY',
    subtitle: 'Chapter III · Multi-Tier Foundry, Catwalks & Storm LZ',
    description:
      'Vertical smelting hall with elevated steel catwalk gantries, signal jammers, volatile fuel clusters, Armory Overclock crates, and East Crane Yard storm helipad.',
    defaultNight: false,
    accentColor: '#e85d38',
    sizeLabel: '140m × 110m',
    recommendedMode: 'endless_siege',
    signatureModeTitle: 'Survival Overdrive',
    signatureModeDesc:
      'Escalating wave survival with rotating special mutators (Sprinter Frenzy, Bio-Overload, Blood Moon Rush, Dual-Boss Apocalypse), Power-Ups & Wave 5/10/15 Exfil Windows.',
    chapterIndex: 3,
    chapterTitle: 'Chapter III — Sektor-9 Protocol Zero',
    nextArenaId: null
  }
];
