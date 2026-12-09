export type WeaponId =
  | 'm4a1'
  | 'benelli_m4'
  | 'compound_bow'
  | 'glock17_sup'
  | 'mp5a3'
  | 'vector_45'
  | 'remington_700';

export interface WeaponSpec {
  id: WeaponId;
  name: string;
  shortName: string;
  category: 'rifle' | 'shotgun' | 'bow' | 'pistol' | 'smg' | 'sniper';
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
    damage: 18,
    headshotMult: 1.8,
    pellets: 8,
    spreadRad: 0.075,
    adsSpreadRad: 0.044,
    fireRateRpm: 115,
    automatic: false,
    magSize: 7,
    maxReserve: 48,
    reloadTime: 2.2,
    range: 36,
    falloffStart: 14,
    falloffEnd: 36,
    minDamageRatio: 0.28,
    noiseRadius: 62,
    staggerPower: 1.0,
    recoilKick: 0.062,
    recoilRecoveryRatio: 0.65,
    adsRecoilMult: 0.64,
    adsFovMult: 0.8,
    adsFovFpp: 48,
    adsFovTpp: 45,
    hasMagnifiedOptic: false,
    tracerColor: 0xffa64d,
    suppressed: false,
    muzzleFlash: true
  },
  compound_bow: {
    id: 'compound_bow',
    name: 'Tactical Compound Bow',
    shortName: 'COMPOUND BOW',
    category: 'bow',
    damage: 98,
    headshotMult: 2.6,
    pellets: 1,
    spreadRad: 0.008,
    adsSpreadRad: 0.0009,
    fireRateRpm: 72,
    automatic: false,
    magSize: 1,
    maxReserve: 32,
    reloadTime: 0.72,
    range: 85,
    falloffStart: 36,
    falloffEnd: 82,
    minDamageRatio: 0.72,
    noiseRadius: 6,
    staggerPower: 0.75,
    recoilKick: 0.014,
    recoilRecoveryRatio: 0.7,
    adsRecoilMult: 0.5,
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
    damage: 30,
    headshotMult: 2.1,
    pellets: 1,
    spreadRad: 0.017,
    adsSpreadRad: 0.0045,
    fireRateRpm: 400,
    automatic: false,
    magSize: 17,
    maxReserve: 102,
    reloadTime: 1.35,
    range: 62,
    falloffStart: 18,
    falloffEnd: 56,
    minDamageRatio: 0.45,
    noiseRadius: 10,
    staggerPower: 0.25,
    recoilKick: 0.016,
    recoilRecoveryRatio: 0.72,
    adsRecoilMult: 0.58,
    adsFovMult: 0.82,
    adsFovFpp: 48,
    adsFovTpp: 46,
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
    damage: 25,
    headshotMult: 2.0,
    pellets: 1,
    spreadRad: 0.026,
    adsSpreadRad: 0.007,
    fireRateRpm: 800,
    automatic: true,
    magSize: 30,
    maxReserve: 210,
    reloadTime: 1.65,
    range: 68,
    falloffStart: 20,
    falloffEnd: 60,
    minDamageRatio: 0.42,
    noiseRadius: 38,
    staggerPower: 0.28,
    recoilKick: 0.014,
    recoilRecoveryRatio: 0.68,
    adsRecoilMult: 0.54,
    adsFovMult: 0.78,
    adsFovFpp: 44,
    adsFovTpp: 42,
    hasMagnifiedOptic: false,
    tracerColor: 0xffe299,
    suppressed: false,
    muzzleFlash: true
  },
  vector_45: {
    id: 'vector_45',
    name: 'KRISS Vector .45 ACP',
    shortName: 'KRISS VECTOR .45',
    category: 'smg',
    damage: 24,
    headshotMult: 2.0,
    pellets: 1,
    spreadRad: 0.0262, // 1.5° hip spread
    adsSpreadRad: 0.0061, // 0.35° razor-tight ADS spread
    fireRateRpm: 880,
    automatic: true,
    magSize: 28,
    maxReserve: 224,
    reloadTime: 1.45,
    range: 64,
    falloffStart: 18,
    falloffEnd: 58,
    minDamageRatio: 0.44,
    noiseRadius: 24,
    staggerPower: 0.3,
    recoilKick: 0.0112, // Super-V recoil mitigation (~0.32° ADS climb per shot)
    recoilRecoveryRatio: 0.74,
    adsRecoilMult: 0.5,
    adsFovMult: 0.78,
    adsFovFpp: 44,
    adsFovTpp: 42,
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
