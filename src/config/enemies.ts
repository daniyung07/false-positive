import type { WeaponId } from './weapons';

export type FactionId = 'PLAYER_IMMUNE' | 'INFECTED' | 'PURGE_CORPS';

export type ZombieCategoryId =
  | 'shambler'
  | 'sprinter'
  | 'spitter'
  | 'stalker'
  | 'brute'
  | 'specimen0';

export type HumanClassId =
  | 'trooper'
  | 'breacher'
  | 'shield'
  | 'watchman'
  | 'warden';

export interface ZombieSpec {
  id: ZombieCategoryId;
  name: string;
  role: string;
  /** Dedicated realistic rigged Mixamo infected GLB (meter-scale, +Z forward) */
  modelUrl: string;
  maxHp: number;
  speed: number;
  chargeSpeed?: number;
  attackDamage: number;
  attackRange: number;
  /** Strict close-quarters melee reach (prevents Bio-Spitter phantom 4.4m slap!) */
  meleeRange?: number;
  /** Minimum distance for ranged acid spit */
  spitMinRange?: number;
  attackCooldown: number;
  sightRange: number;
  fovCos: number;
  hearingMult: number;
  scale: number;
  /** Visual-matched honest torso/shoulder hitbox cylinder radius (m) */
  torsoRadius: number;
  /** Visual-matched honest head/skull hitbox sphere radius (m) */
  headRadius: number;
  bodyTint: number;
  accentEmissive: number;
  emissiveIntensity: number;
  scoreValue: number;
  canVault: boolean;
  /** Damage multiplier when hitting back/dorsal weakspot */
  backWeakspotMult?: number;
  /** Damage multiplier when hitting frontal armored torso */
  frontalArmorMult?: number;
  /** Movement slow duration (s) applied on close-range grab hits */
  grabSlowDuration?: number;
  /** Close-range feral frenzy sprint speed for Shamblers */
  frenzySpeed?: number;
  /** Bonus melee damage when Night Stalker strikes from flank or behind */
  flankAttackDamage?: number;
  /** Leap-pounce burst distance for Rabid Sprinters / Night Stalkers */
  pounceRange?: number;
  /** Ground-slam mini shockwave AoE radius for Armored Brutes */
  slamRadius?: number;
  isBoss?: boolean;
}

export interface HumanSpec {
  id: HumanClassId;
  name: string;
  role: string;
  /** Dedicated realistic rigged Mixamo Purge Corps GLB (meter-scale, +Z forward) */
  modelUrl: string;
  weaponId: WeaponId;
  maxHp: number;
  speed: number;
  damage: number;
  /** Number of pellets per shot (CQB Breacher fires 5-pellet shotgun spread) */
  pellets?: number;
  fireRate: number;
  burstCount: number;
  magSize: number;
  reloadTime: number;
  /** Watchman laser lock-on telegraph duration (s) before firing */
  lockOnTime?: number;
  /** Commander Vance overheating vent cooldown (s) after burst */
  overheatCooldown?: number;
  /** Weakspot damage multiplier when boss cooling vents flare */
  ventWeakspotMult?: number;
  engageRange: number;
  sightRange: number;
  fovCos: number;
  noiseRadius: number;
  scale: number;
  /** Visual-matched honest torso/shoulder hitbox cylinder radius (m) */
  torsoRadius: number;
  /** Visual-matched honest head/helmet hitbox sphere radius (m) */
  headRadius: number;
  armorTint: number;
  visorColor: number;
  hasShield?: boolean;
  hasLaserSight?: boolean;
  isBoss?: boolean;
  scoreValue: number;
}

export const ZOMBIE_SPECS: Record<ZombieCategoryId, ZombieSpec> = {
  shambler: {
    id: 'shambler',
    name: 'Shambler',
    role: 'Tattered-Officer Quarantine Walker',
    modelUrl: 'assets/models/zombie_shambler.glb',
    maxHp: 260,
    speed: 3.4,
    frenzySpeed: 4.5,
    attackDamage: 24,
    attackRange: 1.95,
    meleeRange: 1.95,
    attackCooldown: 0.95,
    sightRange: 26,
    fovCos: 0.15,
    hearingMult: 1.05,
    scale: 1.1,
    torsoRadius: 0.44,
    headRadius: 0.27,
    bodyTint: 0xffffff,
    accentEmissive: 0x000000,
    emissiveIntensity: 0.0,
    scoreValue: 100,
    canVault: false,
    grabSlowDuration: 1.2
  },
  sprinter: {
    id: 'sprinter',
    name: 'Rabid Sprinter',
    role: 'Feral Hospital-Gown Rusher',
    modelUrl: 'assets/models/zombie_sprinter.glb',
    maxHp: 210,
    speed: 7.1,
    attackDamage: 26,
    attackRange: 2.05,
    meleeRange: 2.05,
    attackCooldown: 0.68,
    sightRange: 32,
    fovCos: 0.05,
    hearingMult: 1.35,
    scale: 1.1,
    torsoRadius: 0.44,
    headRadius: 0.27,
    bodyTint: 0xffffff,
    accentEmissive: 0x000000,
    emissiveIntensity: 0.0,
    scoreValue: 150,
    canVault: true,
    pounceRange: 4.8
  },
  spitter: {
    id: 'spitter',
    name: 'Bio-Spitter',
    role: 'Necrotic Acid-Vector Mutant',
    modelUrl: 'assets/models/zombie_spitter.glb',
    maxHp: 280,
    speed: 3.8,
    attackDamage: 28,
    attackRange: 19.0,
    meleeRange: 2.05,
    spitMinRange: 4.5,
    attackCooldown: 2.4,
    sightRange: 34,
    fovCos: 0.2,
    hearingMult: 1.05,
    scale: 1.08,
    torsoRadius: 0.44,
    headRadius: 0.27,
    bodyTint: 0xdaf0cf,
    accentEmissive: 0x000000,
    emissiveIntensity: 0.0,
    scoreValue: 220,
    canVault: false
  },
  stalker: {
    id: 'stalker',
    name: 'Night Stalker',
    role: 'Shadow Ambush Flanker',
    modelUrl: 'assets/models/zombie_stalker.glb',
    maxHp: 260,
    speed: 6.5,
    attackDamage: 34,
    flankAttackDamage: 45,
    attackRange: 2.15,
    meleeRange: 2.15,
    attackCooldown: 0.8,
    sightRange: 30,
    fovCos: -0.05,
    hearingMult: 1.3,
    scale: 1.03,
    torsoRadius: 0.42,
    headRadius: 0.26,
    bodyTint: 0xd6dfe8,
    accentEmissive: 0x000000,
    emissiveIntensity: 0.0,
    scoreValue: 240,
    canVault: true,
    pounceRange: 4.4
  },
  brute: {
    id: 'brute',
    name: 'Armored Brute',
    role: 'Riot-Kevlar Siege Infected',
    modelUrl: 'assets/models/zombie_brute.glb',
    maxHp: 980,
    speed: 3.3,
    chargeSpeed: 8.8,
    attackDamage: 48,
    attackRange: 2.65,
    meleeRange: 2.65,
    attackCooldown: 1.4,
    sightRange: 32,
    fovCos: 0.2,
    hearingMult: 1.15,
    scale: 1.24,
    torsoRadius: 0.54,
    headRadius: 0.31,
    bodyTint: 0xffffff,
    accentEmissive: 0x000000,
    emissiveIntensity: 0.0,
    scoreValue: 500,
    canVault: false,
    backWeakspotMult: 1.65,
    frontalArmorMult: 0.65,
    slamRadius: 4.5
  },
  specimen0: {
    id: 'specimen0',
    name: 'Specimen-0',
    role: 'Apex Bio-Containment Horror',
    modelUrl: 'assets/models/boss_specimen0.glb',
    maxHp: 2900,
    speed: 4.6,
    chargeSpeed: 9.8,
    attackDamage: 58,
    attackRange: 3.25,
    meleeRange: 3.25,
    attackCooldown: 1.5,
    sightRange: 50,
    fovCos: -0.2,
    hearingMult: 1.5,
    scale: 1.3,
    torsoRadius: 0.58,
    headRadius: 0.34,
    bodyTint: 0xffffff,
    accentEmissive: 0x000000,
    emissiveIntensity: 0.0,
    scoreValue: 2000,
    canVault: true,
    backWeakspotMult: 1.6,
    isBoss: true
  }
};

export const HUMAN_SPECS: Record<HumanClassId, HumanSpec> = {
  trooper: {
    id: 'trooper',
    name: 'CBRN Patrol Trooper',
    role: 'Tactical Squad Rifleman',
    modelUrl: 'assets/models/marcus_swat.glb',
    weaponId: 'm4a1',
    maxHp: 110,
    speed: 3.6,
    damage: 11,
    pellets: 1,
    fireRate: 0.14,
    burstCount: 3,
    magSize: 24,
    reloadTime: 2.2,
    engageRange: 34,
    sightRange: 42,
    fovCos: 0.3,
    noiseRadius: 50,
    scale: 1.14,
    torsoRadius: 0.44,
    headRadius: 0.27,
    armorTint: 0x626b75,
    visorColor: 0xb57c24,
    scoreValue: 180
  },
  breacher: {
    id: 'breacher',
    name: 'CQB Breacher',
    role: 'Aggressive Flush Rusher',
    modelUrl: 'assets/models/jax_eod.glb',
    weaponId: 'benelli_m4',
    maxHp: 150,
    speed: 4.3,
    damage: 24,
    pellets: 5,
    fireRate: 0.72,
    burstCount: 2,
    magSize: 8,
    reloadTime: 2.5,
    engageRange: 18,
    sightRange: 34,
    fovCos: 0.2,
    noiseRadius: 56,
    scale: 1.15,
    torsoRadius: 0.46,
    headRadius: 0.28,
    armorTint: 0x856657,
    visorColor: 0xa85928,
    scoreValue: 240
  },
  shield: {
    id: 'shield',
    name: 'Ballistic Shield Enforcer',
    role: 'Armored Squad Bulwark',
    modelUrl: 'assets/models/jax_eod.glb',
    weaponId: 'glock17_sup',
    maxHp: 180,
    speed: 2.5,
    damage: 13,
    pellets: 1,
    fireRate: 0.38,
    burstCount: 3,
    magSize: 15,
    reloadTime: 2.4,
    engageRange: 24,
    sightRange: 36,
    fovCos: 0.35,
    noiseRadius: 34,
    scale: 1.16,
    torsoRadius: 0.46,
    headRadius: 0.28,
    armorTint: 0x546478,
    visorColor: 0xb38229,
    hasShield: true,
    scoreValue: 320
  },
  watchman: {
    id: 'watchman',
    name: 'Perimeter Watchman',
    role: 'Elevated Sniper Overwatch',
    modelUrl: 'assets/models/leo_scout.glb',
    weaponId: 'remington_700',
    maxHp: 90,
    speed: 2.8,
    damage: 60,
    pellets: 1,
    fireRate: 2.35,
    burstCount: 1,
    magSize: 5,
    reloadTime: 2.8,
    lockOnTime: 0.9,
    engageRange: 66,
    sightRange: 74,
    fovCos: 0.45,
    noiseRadius: 68,
    scale: 1.12,
    torsoRadius: 0.44,
    headRadius: 0.27,
    armorTint: 0x6c7a70,
    visorColor: 0x6b2c2c,
    hasLaserSight: true,
    scoreValue: 300
  },
  warden: {
    id: 'warden',
    name: 'Commander Damien Vance',
    role: 'Aegis Purge Corps Commander (Directive-9)',
    modelUrl: 'assets/models/warden_vanguard.glb',
    weaponId: 'm4a1',
    maxHp: 750,
    speed: 3.1,
    damage: 16,
    pellets: 1,
    fireRate: 0.11,
    burstCount: 8,
    magSize: 48,
    reloadTime: 2.6,
    overheatCooldown: 2.6,
    ventWeakspotMult: 2.2,
    engageRange: 44,
    sightRange: 56,
    fovCos: 0.1,
    noiseRadius: 68,
    scale: 1.02,
    torsoRadius: 0.48,
    headRadius: 0.29,
    armorTint: 0x2b3038,
    visorColor: 0xc25b28,
    isBoss: true,
    scoreValue: 1800
  }
};

export interface EnemyHitboxDims {
  readonly torsoRadius: number;
  readonly headRadius: number;
}

const ENEMY_HITBOX_BY_NAME: Record<string, EnemyHitboxDims> = {};
for (const spec of Object.values(ZOMBIE_SPECS)) {
  ENEMY_HITBOX_BY_NAME[spec.name] = { torsoRadius: spec.torsoRadius, headRadius: spec.headRadius };
}
for (const spec of Object.values(HUMAN_SPECS)) {
  ENEMY_HITBOX_BY_NAME[spec.name] = { torsoRadius: spec.torsoRadius, headRadius: spec.headRadius };
}

/**
 * Zero-allocation lookup for an enemy's honest visual-matched torso & head hitbox radii.
 */
export function getEnemyHitboxByName(name: string): EnemyHitboxDims | undefined {
  return ENEMY_HITBOX_BY_NAME[name];
}
