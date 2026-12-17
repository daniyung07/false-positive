export type WeaponId =
  | 'm4a1'
  | 'benelli_m4'
  | 'compound_bow'
  | 'glock17_sup'
  | 'mp5a3'
  | 'vector_45'
  | 'remington_700'
  | 'barbed_crowbar'
  | 'tactical_pistol';

export interface WeaponSpec {
  id: WeaponId;
  name: string;
  shortName: string;
  category: 'rifle' | 'shotgun' | 'bow' | 'pistol' | 'smg' | 'sniper' | 'melee';
  /** True for dedicated melee weapons (infinite durability, light swing + heavy overhead smash) */
  isMelee?: boolean;
  /** Light horizontal sweep melee damage (for melee weapons) */
  lightMeleeDamage?: number;
  /** Heavy two-handed overhead smash damage (for melee weapons) */
  heavySmashDamage?: number;
  /** Effective close-quarters melee hit arc reach in meters */
  meleeReach?: number;
  damage: number;
  headshotMult: number;
  pellets: number;
  spreadRad: number;
  adsSpreadRad: number;
  fireRateRpm: number;
  automatic: boolean;
  magSize: number;
  maxReserve: number;
  reloadTime: number;
  range: number;
  /** Distance (m) where full base damage begins tapering linearly toward minDamageRatio */
  falloffStart: number;
  /** Distance (m) where damage reaches its minimum floor (minDamageRatio) */
  falloffEnd: number;
  /** Minimum damage multiplier at or beyond falloffEnd (0..1) */
  minDamageRatio: number;
  noiseRadius: number;
  staggerPower: number;
  recoilKick: number;
  /** Fraction of vertical recoil kick (0..1) automatically recovered once firing pauses (0.12s) */
  recoilRecoveryRatio: number;
  /** Recoil climb multiplier while aiming down sights */
  adsRecoilMult: number;
  adsFovMult: number;
  /** Target First-Person ADS vertical FOV in degrees (true optical scope magnification) */
  adsFovFpp: number;
  /** Target Third-Person ADS vertical FOV in degrees */
  adsFovTpp: number;
  /** True for magnified optical sights (~2.4x–3.9x) that engage subtle scope lens vignette */
  hasMagnifiedOptic: boolean;
  tracerColor: number;
  suppressed: boolean;
  muzzleFlash: boolean;
}

export const WEAPONS: Record<WeaponId, WeaponSpec> = {
  m4a1: {
    id: 'm4a1',
    name: 'M4A1 SOPMOD Carbine',
    shortName: 'M4A1 SOPMOD',
    category: 'rifle',
    damage: 34,
    headshotMult: 2.2,
    pellets: 1,
    spreadRad: 0.022,
    adsSpreadRad: 0.0038,
    fireRateRpm: 680,
    automatic: true,
    magSize: 30,
    maxReserve: 210,
    reloadTime: 1.85,
    range: 95,
    falloffStart: 38,
    falloffEnd: 88,
    minDamageRatio: 0.58,
    noiseRadius: 55,
    staggerPower: 0.35,
    recoilKick: 0.02,
    recoilRecoveryRatio: 0.68,
    adsRecoilMult: 0.56,
    adsFovMult: 0.72,
    adsFovFpp: 34,
    adsFovTpp: 36,
    hasMagnifiedOptic: true,
    tracerColor: 0xffd27a,
    suppressed: false,
    muzzleFlash: true
  },
  benelli_m4: {
    id: 'benelli_m4',
    name: 'Benelli M4 Super 90 14"',
    shortName: 'BENELLI M4',
    category: 'shotgun',
    damage: 22,
    headshotMult: 2.0,
    pellets: 8,
    spreadRad: 0.054, // Devastating CQB buckshot spread from the hip
    adsSpreadRad: 0.0075, // Tactical tight-choke flechette ADS capable of battling long-range!
    fireRateRpm: 155,
    automatic: true,
    magSize: 8,
    maxReserve: 64,
    reloadTime: 1.65,
    range: 84,
    falloffStart: 30,
    falloffEnd: 80,
    minDamageRatio: 0.62,
    noiseRadius: 62,
    staggerPower: 1.0,
    recoilKick: 0.032,
    recoilRecoveryRatio: 0.72,
    adsRecoilMult: 0.45,
    adsFovMult: 0.68,
    adsFovFpp: 37,
    adsFovTpp: 37,
    hasMagnifiedOptic: true,
    tracerColor: 0xffa64d,
    suppressed: false,
    muzzleFlash: true
  },
  compound_bow: {
    id: 'compound_bow',
    name: 'Tactical Compound Bow',
    shortName: 'COMPOUND BOW',
    category: 'bow',
    damage: 128,
    headshotMult: 2.8,
    pellets: 1,
    spreadRad: 0.006,
    adsSpreadRad: 0.0006,
    fireRateRpm: 95,
    automatic: false,
    magSize: 1,
    maxReserve: 42,
    reloadTime: 0.38,
    range: 95,
    falloffStart: 48,
    falloffEnd: 92,
    minDamageRatio: 0.8,
    noiseRadius: 6,
    staggerPower: 0.85,
    recoilKick: 0.01,
    recoilRecoveryRatio: 0.76,
    adsRecoilMult: 0.4,
    adsFovMult: 0.64,
    adsFovFpp: 30,
    adsFovTpp: 34,
    hasMagnifiedOptic: true,
    tracerColor: 0x99e6ff,
    suppressed: true,
    muzzleFlash: false
  },
  glock17_sup: {
    id: 'glock17_sup',
    name: 'Suppressed Glock-17',
    shortName: 'GLOCK-17 SUP',
    category: 'pistol',
    damage: 34,
    headshotMult: 2.2,
    pellets: 1,
    spreadRad: 0.015,
    adsSpreadRad: 0.0035,
    fireRateRpm: 420,
    automatic: false,
    magSize: 17,
    maxReserve: 119,
    reloadTime: 1.25,
    range: 74,
    falloffStart: 26,
    falloffEnd: 68,
    minDamageRatio: 0.55,
    noiseRadius: 10,
    staggerPower: 0.28,
    recoilKick: 0.012,
    recoilRecoveryRatio: 0.74,
    adsRecoilMult: 0.52,
    adsFovMult: 0.78,
    adsFovFpp: 42,
    adsFovTpp: 42,
    hasMagnifiedOptic: false,
    tracerColor: 0xc2d8ff,
    suppressed: true,
    muzzleFlash: false
  },
  mp5a3: {
    id: 'mp5a3',
    name: 'HK MP5A3 Submachine Gun',
    shortName: 'HK MP5A3',
    category: 'smg',
    damage: 30,
    headshotMult: 2.15,
    pellets: 1,
    spreadRad: 0.02,
    adsSpreadRad: 0.0036,
    fireRateRpm: 780,
    automatic: true,
    magSize: 35,
    maxReserve: 245,
    reloadTime: 1.45,
    range: 88,
    falloffStart: 34,
    falloffEnd: 84,
    minDamageRatio: 0.58,
    noiseRadius: 38,
    staggerPower: 0.32,
    recoilKick: 0.01,
    recoilRecoveryRatio: 0.74,
    adsRecoilMult: 0.46,
    adsFovMult: 0.72,
    adsFovFpp: 35,
    adsFovTpp: 37,
    hasMagnifiedOptic: true,
    tracerColor: 0xffe299,
    suppressed: false,
    muzzleFlash: true
  },
  vector_45: {
    id: 'vector_45',
    name: 'KRISS Vector .45 ACP',
    shortName: 'KRISS VECTOR .45',
    category: 'smg',
    damage: 29,
    headshotMult: 2.15,
    pellets: 1,
    spreadRad: 0.02,
    adsSpreadRad: 0.0042,
    fireRateRpm: 880,
    automatic: true,
    magSize: 34,
    maxReserve: 238,
    reloadTime: 1.35,
    range: 82,
    falloffStart: 28,
    falloffEnd: 78,
    minDamageRatio: 0.56,
    noiseRadius: 24,
    staggerPower: 0.32,
    recoilKick: 0.0092,
    recoilRecoveryRatio: 0.76,
    adsRecoilMult: 0.45,
    adsFovMult: 0.74,
    adsFovFpp: 38,
    adsFovTpp: 39,
    hasMagnifiedOptic: false,
    tracerColor: 0xffe8a6,
    suppressed: false,
    muzzleFlash: true
  },
  remington_700: {
    id: 'remington_700',
    name: 'Remington 700 Tactical .308',
    shortName: 'REMINGTON 700',
    category: 'sniper',
    damage: 78,
    headshotMult: 2.5,
    pellets: 1,
    spreadRad: 0.014,
    adsSpreadRad: 0.0008,
    fireRateRpm: 38,
    automatic: false,
    magSize: 5,
    maxReserve: 25,
    reloadTime: 2.45,
    range: 120,
    falloffStart: 65,
    falloffEnd: 115,
    minDamageRatio: 0.8,
    noiseRadius: 68,
    staggerPower: 1.05,
    recoilKick: 0.056,
    recoilRecoveryRatio: 0.65,
    adsRecoilMult: 0.62,
    adsFovMult: 0.44,
    adsFovFpp: 22,
    adsFovTpp: 28,
    hasMagnifiedOptic: true,
    tracerColor: 0xff5a4a,
    suppressed: false,
    muzzleFlash: true
  },
  barbed_crowbar: {
    id: 'barbed_crowbar',
    name: 'Barbed-Wire Crowbar',
    shortName: 'BARBED CROWBAR',
    category: 'melee',
    isMelee: true,
    damage: 85,
    lightMeleeDamage: 85,
    heavySmashDamage: 195,
    meleeReach: 2.35,
    headshotMult: 1.6,
    pellets: 1,
    spreadRad: 0.0,
    adsSpreadRad: 0.0,
    fireRateRpm: 120,
    automatic: false,
    magSize: 1,
    maxReserve: 0,
    reloadTime: 0.4,
    range: 2.6,
    falloffStart: 2.6,
    falloffEnd: 2.6,
    minDamageRatio: 1.0,
    noiseRadius: 4,
    staggerPower: 1.15,
    recoilKick: 0.0,
    recoilRecoveryRatio: 1.0,
    adsRecoilMult: 0.5,
    adsFovMult: 0.92,
    adsFovFpp: 66,
    adsFovTpp: 54,
    hasMagnifiedOptic: false,
    tracerColor: 0xb8c2cc,
    suppressed: true,
    muzzleFlash: false
  },
  tactical_pistol: {
    id: 'tactical_pistol',
    name: '9mm Tactical Service Pistol',
    shortName: '9MM TACTICAL',
    category: 'pistol',
    isMelee: false,
    damage: 42,
    headshotMult: 2.35,
    pellets: 1,
    spreadRad: 0.014,
    adsSpreadRad: 0.0028,
    fireRateRpm: 440,
    automatic: false,
    magSize: 15,
    maxReserve: 120,
    reloadTime: 1.2,
    range: 78,
    falloffStart: 28,
    falloffEnd: 72,
    minDamageRatio: 0.58,
    noiseRadius: 32,
    staggerPower: 0.34,
    recoilKick: 0.014,
    recoilRecoveryRatio: 0.74,
    adsRecoilMult: 0.54,
    adsFovMult: 0.8,
    adsFovFpp: 44,
    adsFovTpp: 44,
    hasMagnifiedOptic: false,
    tracerColor: 0xffd68a,
    suppressed: false,
    muzzleFlash: true
  }
};

/**
 * Computes smooth linear ballistic damage falloff multiplier (zero allocations).
 */
export function computeFalloffMultiplier(spec: WeaponSpec, distance: number): number {
  if (distance <= spec.falloffStart) return 1.0;
  if (distance >= spec.falloffEnd) return spec.minDamageRatio;
  const t = (distance - spec.falloffStart) / Math.max(0.001, spec.falloffEnd - spec.falloffStart);
  return 1.0 - t * (1.0 - spec.minDamageRatio);
}
