import type * as THREE from 'three';

export type ArenaId = 'sector7' | 'ward5' | 'sektor9';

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
  update: (dt: number, elapsed: number, isNight: boolean) => void;
  updateVisuals: (timeSec: number, chopperAltitude: number, extractionActive: boolean) => void;
  damageDestructible: (id: string, dmg: number) => { destroyed: boolean; prop: DestructibleProp } | null;
  shatterLight: (id: string) => boolean;
  dispose: () => void;
}

export const ARENA_CATALOG: readonly ArenaMeta[] = [
  {
    id: 'sector7',
    name: 'SECTOR 7: URBAN TRANSIT YARD',
    subtitle: 'Quarantine Rail Switchyard & East Extraction Helipad',
    description:
      'Open multi-lane rail yard flanked by an infested brick freight depot, Purge Corps watchtower outpost, and east UH-60 extraction pad.',
    defaultNight: false,
    accentColor: '#e6a832',
    sizeLabel: '160m × 120m'
  },
  {
    id: 'ward5',
    name: 'WARD 5: QUARANTINE HOSPITAL',
    subtitle: 'Claustrophobic CQB Bio-Containment Wing',
    description:
      'Tight tiled clinical corridors, central nurse station figure-8 loop, shattered observation bays, and flickering emergency lighting.',
    defaultNight: true,
    accentColor: '#36d6b8',
    sizeLabel: '110m × 90m'
  },
  {
    id: 'sektor9',
    name: 'SEKTOR-9: INDUSTRIAL FACTORY',
    subtitle: 'Multi-Tier Foundry, Catwalks & Rooftop LZ',
    description:
      'Vertical smelting floor with steel catwalk gantries, access ramps, volatile fuel storage clusters, and heavy ambush sightlines.',
    defaultNight: false,
    accentColor: '#e85d38',
    sizeLabel: '140m × 110m'
  }
];
