export type WeaponId = 'm4a1' | 'benelli_m4' | 'compound_bow' | 'glock17_sup' | 'mp5a3';

export interface WeaponSpec {
  id: WeaponId;
  name: string;
  shortName: string;
  category: 'rifle' | 'shotgun' | 'bow' | 'pistol' | 'smg';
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
  noiseRadius: number;
  staggerPower: number;
  recoilKick: number;
  adsFovMult: number;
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
    adsSpreadRad: 0.004,
    fireRateRpm: 680,
    automatic: true,
    magSize: 30,
    maxReserve: 150,
    reloadTime: 1.85,
    range: 95,
    noiseRadius: 55,
    staggerPower: 0.35,
    recoilKick: 0.022,
    adsFovMult: 0.72,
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
    adsSpreadRad: 0.046,
    fireRateRpm: 115,
    automatic: false,
    magSize: 7,
    maxReserve: 42,
    reloadTime: 2.2,
    range: 36,
    noiseRadius: 62,
    staggerPower: 1.0,
    recoilKick: 0.068,
    adsFovMult: 0.82,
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
    adsSpreadRad: 0.001,
    fireRateRpm: 72,
    automatic: false,
    magSize: 1,
    maxReserve: 32,
    reloadTime: 0.72,
    range: 85,
    noiseRadius: 6,
    staggerPower: 0.75,
    recoilKick: 0.015,
    adsFovMult: 0.62,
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
    spreadRad: 0.018,
    adsSpreadRad: 0.005,
    fireRateRpm: 400,
    automatic: false,
    magSize: 17,
    maxReserve: 102,
    reloadTime: 1.35,
    range: 62,
    noiseRadius: 10,
    staggerPower: 0.25,
    recoilKick: 0.018,
    adsFovMult: 0.8,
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
    spreadRad: 0.028,
    adsSpreadRad: 0.008,
    fireRateRpm: 800,
    automatic: true,
    magSize: 30,
    maxReserve: 180,
    reloadTime: 1.65,
    range: 68,
    noiseRadius: 38,
    staggerPower: 0.28,
    recoilKick: 0.016,
    adsFovMult: 0.78,
    tracerColor: 0xffe299,
    suppressed: false,
    muzzleFlash: true
  }
};
