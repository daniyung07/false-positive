import type { WeaponId } from './weapons';

export type SurvivorId = 'marcus' | 'elena' | 'leo' | 'talia' | 'jax';

export type ActivePerkId =
  | 'tactical_pulse'
  | 'cbrn_visor_trap'
  | 'steady_breath'
  | 'biochem_surge'
  | 'shrapnel_lure';

export interface SurvivorProfile {
  id: SurvivorId;
  name: string;
  callsign: string;
  role: string;
  primaryWeapon: WeaponId;
  secondaryWeapon: WeaponId;
  maxHp: number;
  maxArmor: number;
  moveSpeed: number;
  sprintMult: number;
  staminaMax: number;
  startingFlares: number;
  startingMedkits: number;
  passiveTitle: string;
  passiveDesc: string;
  activeId: ActivePerkId;
  activeTitle: string;
  activeDesc: string;
  activeCooldown: number;
  personalArc: string;
  acidResist: number;
  headshotBonus: number;
  healSpeedMult: number;
  ammoYieldMult: number;
  noiseMult: number;
  /** ADS acquisition speed multiplier (Marcus "Zero" = 1.45) */
  adsSpeedMult: number;
  /** Bio-scanner lock-on delay multiplier (Leo "Ghost" = 1.85 delays Purge scanner lock) */
  scannerLockDelayMult: number;
  /** Stagger/knockback reduction ratio 0..1 (Jax "Rhino" = 0.75 resists Brute/boss knockback) */
  staggerResist: number;
  /** Optional recoil multiplier (Marcus "Zero" = 0.78) */
  recoilMult?: number;
  /** Optional bleed immunity (Dr. Talia "Doc" = true) */
  bleedImmune?: boolean;
  /** Dedicated realistic rigged Mixamo GLB (meter-scale, +Z forward) */
  modelUrl: string;
  /** Calibrated uniform scale so anatomical character heights match (~1.68m - 1.83m) */
  modelScale: number;
  /** Distinct first-person sleeve fabric color matching the character's 3rd-person outfit */
  sleeveColorHex: number;
  /** Distinct first-person tactical/surgical glove color (e.g. Talia teal nitrile gloves) */
  gloveColorHex: number;
  clipMap: {
    idle: string;
    walk: string;
    run: string;
    crouch: string;
    reload: string;
    bow: string;
    death: string;
  };
  visual: {
    armorTint: number;
    accentColor: number;
    visorColor: number;
    sleeveColorHex: number;
    gloveColorHex: number;
    kitStyle: 'recon' | 'cbrn' | 'stealth' | 'medic' | 'heavy';
  };
}

export const SURVIVORS: SurvivorProfile[] = [
  {
    id: 'marcus',
    name: 'Sgt. Marcus "Zero" Cole',
    callsign: 'ZERO',
    role: 'Ex-Military Assault / Recon',
    primaryWeapon: 'm4a1',
    secondaryWeapon: 'glock17_sup',
    maxHp: 110,
    maxArmor: 40,
    moveSpeed: 5.4,
    sprintMult: 1.52,
    staminaMax: 130,
    startingFlares: 3,
    startingMedkits: 2,
    passiveTitle: 'Combat Conditioning',
    passiveDesc: 'High stamina (+30%), faster ADS acquisition (1.45×), and tighter M4A1 recoil stability.',
    activeId: 'tactical_pulse',
    activeTitle: 'Tactical Pulse',
    activeDesc: 'Pings all Purge Corps radio patrols & special infected across Sector 7 for 8s.',
    activeCooldown: 18,
    personalArc: 'Former Aegis squad leader abandoned after taking a bite rescuing civilians; his old unit hunts him.',
    acidResist: 0.1,
    headshotBonus: 0.0,
    healSpeedMult: 1.0,
    ammoYieldMult: 1.0,
    noiseMult: 1.05,
    adsSpeedMult: 1.45,
    scannerLockDelayMult: 1.0,
    staggerResist: 0.2,
    recoilMult: 0.78,
    bleedImmune: false,
    modelUrl: 'assets/models/marcus_swat.glb',
    modelScale: 1.02,
    sleeveColorHex: 0x2c4254,
    gloveColorHex: 0x1a1d22,
    clipMap: {
      idle: 'Human_Idle',
      walk: 'Human_Walk',
      run: 'Human_Run',
      crouch: 'Human_CrouchWalk',
      reload: 'Human_Reload',
      bow: 'Human_BowDraw',
      death: 'Human_Death'
    },
    visual: {
      armorTint: 0x2c4254,
      accentColor: 0xc9a24b,
      visorColor: 0x3a9bd5,
      sleeveColorHex: 0x2c4254,
      gloveColorHex: 0x1a1d22,
      kitStyle: 'recon'
    }
  },
  {
    id: 'elena',
    name: 'Elena "Sentry" Vance',
    callsign: 'SENTRY',
    role: 'Combat Engineer & CBRN Breacher',
    primaryWeapon: 'benelli_m4',
    secondaryWeapon: 'glock17_sup',
    maxHp: 115,
    maxArmor: 50,
    moveSpeed: 5.1,
    sprintMult: 1.44,
    staminaMax: 105,
    startingFlares: 2,
    startingMedkits: 2,
    passiveTitle: 'M50 Sealed Containment',
    passiveDesc: '50% resistance to Bio-Spitter acid & toxic gas; faster field patching.',
    activeId: 'cbrn_visor_trap',
    activeTitle: 'NVG Visor + Proximity Trap',
    activeDesc: 'Toggles green-phosphor CBRN thermal vision and drops an armed shock-wire proximity mine.',
    activeCooldown: 16,
    personalArc: 'Containment engineer who discovered Ward 5 air-lock failure was triggered deliberately.',
    acidResist: 0.5,
    headshotBonus: 0.0,
    healSpeedMult: 1.15,
    ammoYieldMult: 1.0,
    noiseMult: 1.0,
    adsSpeedMult: 1.0,
    scannerLockDelayMult: 1.0,
    staggerResist: 0.25,
    recoilMult: 1.0,
    bleedImmune: false,
    modelUrl: 'assets/models/elena_breacher.glb',
    modelScale: 1.24,
    sleeveColorHex: 0x2e2a2e,
    gloveColorHex: 0x1f1c1d,
    clipMap: {
      idle: 'Human_Idle',
      walk: 'Human_Walk',
      run: 'Human_Run',
      crouch: 'Human_CrouchWalk',
      reload: 'Human_Reload',
      bow: 'Human_BowDraw',
      death: 'Human_Death'
    },
    visual: {
      armorTint: 0x2e2a2e,
      accentColor: 0xf4c425,
      visorColor: 0x44ff77,
      sleeveColorHex: 0x2e2a2e,
      gloveColorHex: 0x1f1c1d,
      kitStyle: 'cbrn'
    }
  },
  {
    id: 'leo',
    name: 'Leo "Ghost" Volkov',
    callsign: 'GHOST',
    role: 'Stealth Scavenger & Silent Marksman',
    primaryWeapon: 'compound_bow',
    secondaryWeapon: 'glock17_sup',
    maxHp: 95,
    maxArmor: 25,
    moveSpeed: 5.9,
    sprintMult: 1.56,
    staminaMax: 120,
    startingFlares: 3,
    startingMedkits: 2,
    passiveTitle: 'Silent Predator',
    passiveDesc: 'Near-silent Compound Bow shots, +40% headshot crit, -35% noise, delayed bio-scanner lock-on.',
    activeId: 'steady_breath',
    activeTitle: 'Steady Breath',
    activeDesc: 'Silent sprint + precision focus window (+35% crit & 0.1× weapon sway for 6s).',
    activeCooldown: 16,
    personalArc: 'Perimeter scout bitten extracting a whistleblower; carries off-grid rooftop LZ coordinates.',
    acidResist: 0.0,
    headshotBonus: 0.4,
    healSpeedMult: 1.0,
    ammoYieldMult: 1.0,
    noiseMult: 0.65,
    adsSpeedMult: 1.15,
    scannerLockDelayMult: 1.85,
    staggerResist: 0.0,
    recoilMult: 0.92,
    bleedImmune: false,
    modelUrl: 'assets/models/leo_scout.glb',
    modelScale: 1.04,
    sleeveColorHex: 0x1b1f26,
    gloveColorHex: 0x14161a,
    clipMap: {
      idle: 'Human_Idle',
      walk: 'Human_Walk',
      run: 'Human_Run',
      crouch: 'Human_CrouchWalk',
      reload: 'Human_Reload',
      bow: 'Human_BowDraw',
      death: 'Human_Death'
    },
    visual: {
      armorTint: 0x1b1f26,
      accentColor: 0x5c809e,
      visorColor: 0x77d4ff,
      sleeveColorHex: 0x1b1f26,
      gloveColorHex: 0x14161a,
      kitStyle: 'stealth'
    }
  },
  {
    id: 'talia',
    name: 'Dr. Talia "Doc" Lin',
    callsign: 'DOC',
    role: 'Outbreak Virologist & Bio-Alchemist',
    primaryWeapon: 'glock17_sup',
    secondaryWeapon: 'm4a1',
    maxHp: 105,
    maxArmor: 30,
    moveSpeed: 5.35,
    sprintMult: 1.48,
    staminaMax: 110,
    startingFlares: 2,
    startingMedkits: 3,
    passiveTitle: 'Clinical Immunity',
    passiveDesc: '+35% medkit potency, bleed immunity, and enhanced bio-hazard control.',
    activeId: 'biochem_surge',
    activeTitle: 'Adrenaline & Bio-Chem Surge',
    activeDesc: 'Burst heals +35 HP, accelerates reload, and deploys a disorienting chem-shroud that breaks LOS.',
    activeCooldown: 20,
    personalArc: 'Carries the encrypted clinical drive proving asymptomatic immunity — Purge Corps wants it erased.',
    acidResist: 0.35,
    headshotBonus: 0.1,
    healSpeedMult: 1.35,
    ammoYieldMult: 1.0,
    noiseMult: 0.9,
    adsSpeedMult: 1.05,
    scannerLockDelayMult: 1.15,
    staggerResist: 0.1,
    recoilMult: 1.0,
    bleedImmune: true,
    modelUrl: 'assets/models/talia_hazmat.glb',
    modelScale: 1.01,
    sleeveColorHex: 0xdce4ec,
    gloveColorHex: 0x1fa6a8,
    clipMap: {
      idle: 'Human_Idle',
      walk: 'Human_Walk',
      run: 'Human_Run',
      crouch: 'Human_CrouchWalk',
      reload: 'Human_Reload',
      bow: 'Human_BowDraw',
      death: 'Human_Death'
    },
    visual: {
      armorTint: 0xdce4ec,
      accentColor: 0x2ec4b6,
      visorColor: 0x2ec4b6,
      sleeveColorHex: 0xdce4ec,
      gloveColorHex: 0x1fa6a8,
      kitStyle: 'medic'
    }
  },
  {
    id: 'jax',
    name: 'Jax "Rhino" Okafor',
    callsign: 'RHINO',
    role: 'Heavy Armored Brawler & Field EOD',
    primaryWeapon: 'benelli_m4',
    secondaryWeapon: 'mp5a3',
    maxHp: 145,
    maxArmor: 75,
    moveSpeed: 4.75,
    sprintMult: 1.38,
    staminaMax: 95,
    startingFlares: 3,
    startingMedkits: 2,
    passiveTitle: 'EOD-9 Ballistic Bulk',
    passiveDesc: 'Highest HP & armor, 75% stagger resistance vs Armored Brutes, +25% scavenged ammo yield.',
    activeId: 'shrapnel_lure',
    activeTitle: 'Noise-Maker Shrapnel Lure',
    activeDesc: 'Throws an acoustic lure mine pulling infected packs for 3s before heavy shrapnel blast.',
    activeCooldown: 18,
    personalArc: 'Quarantine demolition tech fighting to breach Sector 7 perimeter walls for trapped survivors.',
    acidResist: 0.25,
    headshotBonus: 0.0,
    healSpeedMult: 1.0,
    ammoYieldMult: 1.25,
    noiseMult: 1.15,
    adsSpeedMult: 0.9,
    scannerLockDelayMult: 0.9,
    staggerResist: 0.75,
    recoilMult: 0.9,
    bleedImmune: false,
    modelUrl: 'assets/models/jax_eod.glb',
    modelScale: 1.07,
    sleeveColorHex: 0x4b4f54,
    gloveColorHex: 0x22201e,
    clipMap: {
      idle: 'Human_Idle',
      walk: 'Human_Walk',
      run: 'Human_Run',
      crouch: 'Human_CrouchWalk',
      reload: 'Human_Reload',
      bow: 'Human_BowDraw',
      death: 'Human_Death'
    },
    visual: {
      armorTint: 0x4b4f54,
      accentColor: 0xe67e22,
      visorColor: 0xff9f38,
      sleeveColorHex: 0x4b4f54,
      gloveColorHex: 0x22201e,
      kitStyle: 'heavy'
    }
  }
];

export function getSurvivorById(id: SurvivorId): SurvivorProfile {
  return SURVIVORS.find((s) => s.id === id) ?? SURVIVORS[0];
}
