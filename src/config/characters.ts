import type { WeaponId } from './weapons';

export type SurvivorId = 'marcus' | 'elena' | 'leo' | 'talia' | 'jax' | 'clara';

export type ActivePerkId =
  | 'tactical_pulse'
  | 'cbrn_visor_trap'
  | 'steady_breath'
  | 'biochem_surge'
  | 'shrapnel_lure'
  | 'catalyst_triage';

export const UNLOCKED_SURVIVORS_STORAGE_KEY = 'fp_v2_unlocked_survivors';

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
  /** Optional bleed immunity (Dr. Talia "Doc" & Dr. Clara "Catalyst" = true) */
  bleedImmune?: boolean;
  /** True for the 5 starting Fireteam Zero operators; false for unlockable mid-campaign rescues */
  unlockedByDefault: boolean;
  /** Optional unlock hint displayed in the Deploy roster while locked */
  unlockHint?: string;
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
    crouchIdle?: string;
    sprint?: string;
    slide?: string;
    roll?: string;
    vault?: string;
    cover?: string;
    meleeLight?: string;
    meleeHeavy?: string;
    heal?: string;
    prone?: string;
  };
  visual: {
    armorTint: number;
    accentColor: number;
    visorColor: number;
    sleeveColorHex: number;
    gloveColorHex: number;
    kitStyle: 'recon' | 'cbrn' | 'stealth' | 'medic' | 'heavy' | 'catalyst';
  };
}

export const SURVIVORS: SurvivorProfile[] = [
  {
    id: 'marcus',
    name: 'Sgt. Marcus "Zero" Cole',
    callsign: 'ZERO',
    role: 'Ex-Military Assault / Recon',
    primaryWeapon: 'm4a1',
    secondaryWeapon: 'vector_45',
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
    personalArc:
      "Fireteam Zero squad leader and Commander Damien Vance's former protégé; sealed inside Ward 5 on a rigged Stage-2 Positive scan to bury proof of the FP-01 cure.",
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
    unlockedByDefault: true,
    modelUrl: 'assets/models/marcus_meshy_swat.glb',
    modelScale: 1.0,
    sleeveColorHex: 0x2c4254,
    gloveColorHex: 0x1a1d22,
    clipMap: {
      idle: 'Human_Idle',
      walk: 'Human_Walk',
      run: 'Human_Run',
      crouch: 'Human_CrouchWalk',
      crouchIdle: 'Human_CrouchIdle',
      reload: 'Human_Reload',
      bow: 'Human_BowDraw',
      death: 'Human_Death',
      sprint: 'Human_Run',
      slide: 'Human_Slide',
      roll: 'Human_DodgeRoll',
      vault: 'Human_Vault',
      cover: 'Human_TakeCover',
      meleeLight: 'Human_MeleeLight',
      meleeHeavy: 'Human_MeleeHeavy',
      heal: 'Human_FieldHeal',
      prone: 'Human_ProneCrawl'
    },
    visual: {
      armorTint: 0x2c4254,
      accentColor: 0xa68745,
      visorColor: 0x4a6b82,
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
    secondaryWeapon: 'mp5a3',
    maxHp: 115,
    maxArmor: 50,
    moveSpeed: 5.25,
    sprintMult: 1.48,
    staminaMax: 112,
    startingFlares: 2,
    startingMedkits: 2,
    passiveTitle: 'M50 Sealed Containment',
    passiveDesc: '50% resistance to Bio-Spitter acid & toxic gas; faster field patching.',
    activeId: 'cbrn_visor_trap',
    activeTitle: 'NVG Visor + Proximity Trap',
    activeDesc: 'Toggles green-phosphor CBRN thermal vision and drops an armed shock-wire proximity mine.',
    activeCooldown: 16,
    personalArc:
      "Commander Damien Vance's younger sister and Ward 5 containment engineer; uncovered her own brother's remote lockdown order burying the FP-01 Antiserum.",
    acidResist: 0.5,
    headshotBonus: 0.0,
    healSpeedMult: 1.15,
    ammoYieldMult: 1.0,
    noiseMult: 1.0,
    adsSpeedMult: 1.24,
    scannerLockDelayMult: 1.0,
    staggerResist: 0.25,
    recoilMult: 0.88,
    bleedImmune: false,
    unlockedByDefault: true,
    modelUrl: 'assets/models/elena_breacher.glb',
    modelScale: 1.0,
    sleeveColorHex: 0x2e2a2e,
    gloveColorHex: 0x1f1c1d,
    clipMap: {
      idle: 'Human_Idle',
      walk: 'Human_Walk',
      run: 'Human_Run',
      crouch: 'Human_CrouchWalk',
      crouchIdle: 'Human_CrouchIdle',
      reload: 'Human_Reload',
      bow: 'Human_BowDraw',
      death: 'Human_Death',
      sprint: 'Human_Run',
      slide: 'Human_Slide',
      roll: 'Human_DodgeRoll',
      vault: 'Human_Vault',
      cover: 'Human_TakeCover',
      meleeLight: 'Human_MeleeLight',
      meleeHeavy: 'Human_MeleeHeavy',
      heal: 'Human_FieldHeal',
      prone: 'Human_ProneCrawl'
    },
    visual: {
      armorTint: 0x2e2a2e,
      accentColor: 0xb8962c,
      visorColor: 0x3a5244,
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
    secondaryWeapon: 'vector_45',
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
    personalArc:
      'Fireteam Zero overwatch sniper flagged Stage-2 Positive on perimeter recon; holds off-grid EVAC-09 rooftop LZ coordinates to extract the squad and FP-01 cure.',
    acidResist: 0.0,
    headshotBonus: 0.4,
    healSpeedMult: 1.0,
    ammoYieldMult: 1.0,
    noiseMult: 0.65,
    adsSpeedMult: 1.32,
    scannerLockDelayMult: 1.85,
    staggerResist: 0.0,
    recoilMult: 0.85,
    bleedImmune: false,
    unlockedByDefault: true,
    modelUrl: 'assets/models/leo_scout.glb',
    modelScale: 1.0,
    sleeveColorHex: 0x1b1f26,
    gloveColorHex: 0x14161a,
    clipMap: {
      idle: 'Human_Idle',
      walk: 'Human_Walk',
      run: 'Human_Run',
      crouch: 'Human_CrouchWalk',
      crouchIdle: 'Human_CrouchIdle',
      reload: 'Human_Reload',
      bow: 'Human_BowDraw',
      death: 'Human_Death',
      sprint: 'Human_Run',
      slide: 'Human_Slide',
      roll: 'Human_DodgeRoll',
      vault: 'Human_Vault',
      cover: 'Human_TakeCover',
      meleeLight: 'Human_MeleeLight',
      meleeHeavy: 'Human_MeleeHeavy',
      heal: 'Human_FieldHeal',
      prone: 'Human_ProneCrawl'
    },
    visual: {
      armorTint: 0x1b1f26,
      accentColor: 0x5c758a,
      visorColor: 0x22262b,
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
    primaryWeapon: 'mp5a3',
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
    personalArc:
      "Fireteam Zero virologist who cracks Ward 5's False Positive cover-up at the Nurse Station and traces missing Chief Immunologist Dr. Clara Reyes toward Sector 7.",
    acidResist: 0.35,
    headshotBonus: 0.1,
    healSpeedMult: 1.35,
    ammoYieldMult: 1.0,
    noiseMult: 0.9,
    adsSpeedMult: 1.25,
    scannerLockDelayMult: 1.15,
    staggerResist: 0.1,
    recoilMult: 0.86,
    bleedImmune: true,
    unlockedByDefault: true,
    modelUrl: 'assets/models/talia_hazmat.glb',
    modelScale: 1.0,
    sleeveColorHex: 0xdce4ec,
    gloveColorHex: 0x1fa6a8,
    clipMap: {
      idle: 'Human_Idle',
      walk: 'Human_Walk',
      run: 'Human_Run',
      crouch: 'Human_CrouchWalk',
      crouchIdle: 'Human_CrouchIdle',
      reload: 'Human_Reload',
      bow: 'Human_BowDraw',
      death: 'Human_Death',
      sprint: 'Human_Run',
      slide: 'Human_Slide',
      roll: 'Human_DodgeRoll',
      vault: 'Human_Vault',
      cover: 'Human_TakeCover',
      meleeLight: 'Human_MeleeLight',
      meleeHeavy: 'Human_MeleeHeavy',
      heal: 'Human_FieldHeal',
      prone: 'Human_ProneCrawl'
    },
    visual: {
      armorTint: 0xdce4ec,
      accentColor: 0x2a6f75,
      visorColor: 0x45606e,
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
    secondaryWeapon: 'm4a1',
    maxHp: 145,
    maxArmor: 75,
    moveSpeed: 5.05,
    sprintMult: 1.44,
    staminaMax: 105,
    startingFlares: 3,
    startingMedkits: 2,
    passiveTitle: 'EOD-9 Ballistic Bulk',
    passiveDesc: 'Highest HP & armor, 75% stagger resistance vs Armored Brutes, +25% scavenged ammo yield.',
    activeId: 'shrapnel_lure',
    activeTitle: 'Noise-Maker Shrapnel Lure',
    activeDesc: 'Throws an acoustic lure mine pulling infected packs for 3s before heavy shrapnel blast.',
    activeCooldown: 18,
    personalArc:
      "Fireteam Zero heavy EOD breacher who hauls wounded Marcus out of Vance's Ward 5 ambush with C4 and pries open Sector 7 Freight Railcar CAR-07 to save Clara.",
    acidResist: 0.25,
    headshotBonus: 0.0,
    healSpeedMult: 1.0,
    ammoYieldMult: 1.25,
    noiseMult: 1.15,
    adsSpeedMult: 1.2,
    scannerLockDelayMult: 0.9,
    staggerResist: 0.75,
    recoilMult: 0.84,
    bleedImmune: false,
    unlockedByDefault: true,
    modelUrl: 'assets/models/jax_eod.glb',
    modelScale: 1.07,
    sleeveColorHex: 0x4b4f54,
    gloveColorHex: 0x22201e,
    clipMap: {
      idle: 'Human_Idle',
      walk: 'Human_Walk',
      run: 'Human_Run',
      crouch: 'Human_CrouchWalk',
      crouchIdle: 'Human_CrouchIdle',
      reload: 'Human_Reload',
      bow: 'Human_BowDraw',
      death: 'Human_Death',
      sprint: 'Human_Run',
      slide: 'Human_Slide',
      roll: 'Human_DodgeRoll',
      vault: 'Human_Vault',
      cover: 'Human_TakeCover',
      meleeLight: 'Human_MeleeLight',
      meleeHeavy: 'Human_MeleeHeavy',
      heal: 'Human_FieldHeal',
      prone: 'Human_ProneCrawl'
    },
    visual: {
      armorTint: 0x4b4f54,
      accentColor: 0xb5652a,
      visorColor: 0x3b4046,
      sleeveColorHex: 0x4b4f54,
      gloveColorHex: 0x22201e,
      kitStyle: 'heavy'
    }
  },
  {
    id: 'clara',
    name: 'Dr. Clara "Catalyst" Reyes',
    callsign: 'CATALYST',
    role: 'Chief Immunologist & Field Triage Specialist',
    primaryWeapon: 'tactical_pistol',
    secondaryWeapon: 'barbed_crowbar',
    maxHp: 112,
    maxArmor: 38,
    moveSpeed: 5.45,
    sprintMult: 1.5,
    staminaMax: 118,
    startingFlares: 2,
    startingMedkits: 3,
    passiveTitle: 'Field Immunologist & Crowbar CQB',
    passiveDesc: 'Bleed immune, +45% trauma kit healing, 45% acid resistance, and heavy Barbed-Wire Crowbar melee.',
    activeId: 'catalyst_triage',
    activeTitle: 'Catalyst Field Vial & Adrenaline',
    activeDesc: 'Injects prototype stabilizer (+45 HP, purges bio-acid) and boosts melee & reload speed +35% for 10s.',
    activeCooldown: 18,
    personalArc:
      'Ward 5 Chief Immunologist who synthesized the FP-01 Antiserum, sealed the master vial inside Sektor-9 Cold-Vault, and fought off Purge teams in Railcar CAR-07.',
    acidResist: 0.45,
    headshotBonus: 0.15,
    healSpeedMult: 1.45,
    ammoYieldMult: 1.0,
    noiseMult: 0.88,
    adsSpeedMult: 1.32,
    scannerLockDelayMult: 1.2,
    staggerResist: 0.25,
    recoilMult: 0.85,
    bleedImmune: true,
    unlockedByDefault: false,
    unlockHint: 'Rescue Dr. Clara Reyes from Freight Railcar CAR-07 in Act II: Sector 7',
    modelUrl: 'assets/models/clara_catalyst.glb',
    modelScale: 1.01,
    sleeveColorHex: 0xd8d5ce,
    gloveColorHex: 0x6b6352,
    clipMap: {
      idle: 'Human_Idle',
      walk: 'Human_Walk',
      run: 'Human_Run',
      crouch: 'Human_CrouchWalk',
      crouchIdle: 'Human_CrouchIdle',
      reload: 'Human_Reload',
      bow: 'Human_BowDraw',
      death: 'Human_Death',
      sprint: 'Human_Run',
      slide: 'Human_Slide',
      roll: 'Human_DodgeRoll',
      vault: 'Human_Vault',
      cover: 'Human_TakeCover',
      meleeLight: 'Human_MeleeLight',
      meleeHeavy: 'Human_MeleeHeavy',
      heal: 'Human_FieldHeal',
      prone: 'Human_ProneCrawl'
    },
    visual: {
      armorTint: 0x4e563f,
      accentColor: 0xc29e2e,
      visorColor: 0x3b444b,
      sleeveColorHex: 0xd8d5ce,
      gloveColorHex: 0x6b6352,
      kitStyle: 'catalyst'
    }
  }
];

const _sessionUnlockedIds = new Set<SurvivorId>();

function readStoredUnlockedIds(): SurvivorId[] {
  try {
    if (typeof window === 'undefined' || !window.localStorage) {
      return [];
    }
    const raw = window.localStorage.getItem(UNLOCKED_SURVIVORS_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    const out: SurvivorId[] = [];
    for (let i = 0; i < parsed.length; i++) {
      const entry = parsed[i];
      if (typeof entry === 'string' && SURVIVORS.some((s) => s.id === entry)) {
        const sid = entry as SurvivorId;
        if (!out.includes(sid)) out.push(sid);
      }
    }
    return out;
  } catch {
    return [];
  }
}

export function getSurvivorById(id: SurvivorId): SurvivorProfile {
  return SURVIVORS.find((s) => s.id === id) ?? SURVIVORS[0];
}

/**
 * Returns true if the operator is unlocked by default or has been rescued and persisted in localStorage.
 * Zero-throw in private browsing / headless / non-DOM contexts.
 */
export function isSurvivorUnlocked(id: SurvivorId): boolean {
  const profile = SURVIVORS.find((s) => s.id === id);
  if (!profile) return false;
  if (profile.unlockedByDefault) return true;
  if (_sessionUnlockedIds.has(id)) return true;
  const stored = readStoredUnlockedIds();
  return stored.includes(id);
}

/**
 * Permanently unlocks an unlockable survivor (e.g., rescuing Dr. Clara Reyes in Act II: Sector 7).
 * Returns `true` when the survivor transitions from locked -> unlocked, `false` if already unlocked or invalid.
 * Zero-throw in private browsing / non-DOM contexts.
 */
export function unlockSurvivor(id: SurvivorId): boolean {
  const profile = SURVIVORS.find((s) => s.id === id);
  if (!profile || profile.unlockedByDefault) return false;
  const stored = readStoredUnlockedIds();
  const alreadyUnlocked = _sessionUnlockedIds.has(id) || stored.includes(id);
  _sessionUnlockedIds.add(id);
  if (!stored.includes(id)) {
    stored.push(id);
    try {
      if (typeof window !== 'undefined' && window.localStorage) {
        window.localStorage.setItem(UNLOCKED_SURVIVORS_STORAGE_KEY, JSON.stringify(stored));
      }
    } catch {
      // Ignore storage quota/access errors cleanly while preserving in-session unlock
    }
  }
  return !alreadyUnlocked;
}

/**
 * Returns all currently playable SurvivorId values in roster order.
 * Zero-throw in all runtime contexts.
 */
export function getUnlockedSurvivorIds(): SurvivorId[] {
  const unlocked: SurvivorId[] = [];
  for (let i = 0; i < SURVIVORS.length; i++) {
    const id = SURVIVORS[i].id;
    if (isSurvivorUnlocked(id)) {
      unlocked.push(id);
    }
  }
  return unlocked;
}
