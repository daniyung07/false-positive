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
  isBoss?: boolean;
}

export interface HumanSpec {
  id: HumanClassId;
  name: string;
  role: string;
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
    role: 'Relentless Swarm Walker',
    maxHp: 100,
    speed: 2.1,
    attackDamage: 14,
    attackRange: 1.75,
    meleeRange: 1.75,
    attackCooldown: 1.2,
    sightRange: 24,
    fovCos: 0.2,
    hearingMult: 1.0,
    scale: 1.0,
    bodyTint: 0xaab0a4,
    accentEmissive: 0x000000,
    emissiveIntensity: 0.0,
    scoreValue: 100,
    canVault: false,
    grabSlowDuration: 0.8
  },
  sprinter: {
    id: 'sprinter',
    name: 'Rabid Sprinter',
    role: 'High-Adrenaline Rusher',
    maxHp: 75,
    speed: 5.8,
    attackDamage: 16,
    attackRange: 1.85,
    meleeRange: 1.85,
    attackCooldown: 0.78,
    sightRange: 30,
    fovCos: 0.1,
    hearingMult: 1.35,
    scale: 0.96,
    bodyTint: 0xb59c96,
    accentEmissive: 0x000000,
    emissiveIntensity: 0.0,
    scoreValue: 150,
    canVault: true
  },
  spitter: {
    id: 'spitter',
    name: 'Bio-Spitter',
    role: 'Corrosive Area-Denial Mutant',
    maxHp: 130,
    speed: 2.6,
    attackDamage: 18,
    attackRange: 18.0,
    meleeRange: 2.0,
    spitMinRange: 4.5,
    attackCooldown: 3.4,
    sightRange: 32,
    fovCos: 0.25,
    hearingMult: 1.0,
    scale: 1.04,
    bodyTint: 0x9aa88c,
    accentEmissive: 0x000000,
    emissiveIntensity: 0.0,
    scoreValue: 220,
    canVault: false
  },
  stalker: {
    id: 'stalker',
    name: 'Night Stalker',
    role: 'Shadow Ambush Flanker',
    maxHp: 110,
    speed: 4.85,
    attackDamage: 22,
    attackRange: 1.95,
    meleeRange: 1.95,
    attackCooldown: 0.92,
    sightRange: 28,
    fovCos: 0.0,
    hearingMult: 1.25,
    scale: 0.94,
    bodyTint: 0x7a828a,
    accentEmissive: 0x000000,
    emissiveIntensity: 0.0,
    scoreValue: 240,
    canVault: true
  },
  brute: {
    id: 'brute',
    name: 'Armored Brute',
    role: 'Siege Battering Ram',
    maxHp: 480,
    speed: 2.2,
    chargeSpeed: 6.5,
    attackDamage: 34,
    attackRange: 2.4,
    meleeRange: 2.4,
    attackCooldown: 1.65,
    sightRange: 30,
    fovCos: 0.25,
    hearingMult: 1.1,
    scale: 1.35,
    bodyTint: 0x8f887e,
    accentEmissive: 0x000000,
    emissiveIntensity: 0.0,
    scoreValue: 500,
    canVault: false,
    backWeakspotMult: 1.65,
    frontalArmorMult: 0.65
  },
  specimen0: {
    id: 'specimen0',
    name: 'Specimen-0',
    role: 'Apex Tyrant Boss',
    maxHp: 1600,
    speed: 3.2,
    chargeSpeed: 7.4,
    attackDamage: 46,
    attackRange: 3.2,
    meleeRange: 3.2,
    attackCooldown: 1.75,
    sightRange: 48,
    fovCos: -0.2,
    hearingMult: 1.5,
    scale: 1.68,
    bodyTint: 0x8c7074,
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
    scale: 1.0,
    armorTint: 0x262b30,
    visorColor: 0xffbb22,
    scoreValue: 180
  },
  breacher: {
    id: 'breacher',
    name: 'CQB Breacher',
    role: 'Aggressive Flush Rusher',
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
    scale: 1.04,
    armorTint: 0x332b26,
    visorColor: 0xff7722,
    scoreValue: 240
  },
  shield: {
    id: 'shield',
    name: 'Ballistic Shield Enforcer',
    role: 'Armored Squad Bulwark',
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
    scale: 1.06,
    armorTint: 0x1f252c,
    visorColor: 0xffcc33,
    hasShield: true,
    scoreValue: 320
  },
  watchman: {
    id: 'watchman',
    name: 'Perimeter Watchman',
    role: 'Elevated Sniper Overwatch',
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
    scale: 0.98,
    armorTint: 0x2c332d,
    visorColor: 0xff2222,
    hasLaserSight: true,
    scoreValue: 300
  },
  warden: {
    id: 'warden',
    name: 'Commander Vance — "The Warden"',
    role: 'Purge Corps Directive-9 Boss',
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
    scale: 1.18,
    armorTint: 0x1a1e24,
    visorColor: 0xff4411,
    isBoss: true,
    scoreValue: 1800
  }
};
