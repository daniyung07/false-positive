export type GearBuffId = 'ext_mag' | 'tac_scope' | 'armor_stock' | 'tac_grip';

export type GearBuffSelection = Record<GearBuffId, boolean>;

export interface GearBuffMeta {
  id: GearBuffId;
  label: string;
  shortTag: string;
  badgeText: string;
  summary: string;
  accent: string;
}

export const GEAR_BUFF_IDS: readonly GearBuffId[] = [
  'ext_mag',
  'tac_scope',
  'armor_stock',
  'tac_grip'
] as const;

export const GEAR_BUFFS: readonly GearBuffMeta[] = [
  {
    id: 'ext_mag',
    label: 'EXTENDED MAG',
    shortTag: 'EXT MAG',
    badgeText: '+40% MAG',
    summary: '+40% Magazine Capacity, +35% Reserve Ammo & Extended Mag Model',
    accent: '#38bdf8'
  },
  {
    id: 'tac_scope',
    label: 'TACTICAL SCOPE',
    shortTag: 'TAC SCOPE',
    badgeText: 'ZOOM + CRIT',
    summary: '1.22x Deeper ADS Scope Zoom, -25% ADS Spread & +15% Headshot Damage',
    accent: '#f59e0b'
  },
  {
    id: 'armor_stock',
    label: 'ARMOR STOCK',
    shortTag: 'ARMOR STOCK',
    badgeText: '+50 ARMOR',
    summary: '+50 Max Armor, +25 Max HP, Passive Plate Regen (+5/s out of combat) & -18% Recoil',
    accent: '#34d399'
  },
  {
    id: 'tac_grip',
    label: 'QUICK-DRAW STOCK',
    shortTag: 'QUICK GRIP',
    badgeText: 'FAST RELOAD',
    summary: '+22% Reload Speed, +20% ADS Speed, +6% Sprint Speed & -28% Recoil',
    accent: '#a78bfa'
  }
] as const;

export const DEFAULT_GEAR_BUFFS: GearBuffSelection = {
  ext_mag: true,
  tac_scope: true,
  armor_stock: true,
  tac_grip: false
};

export const GEAR_BUFF_STORAGE_KEY = 'fp_gear_buffs_v1';

export interface GearBuffModifiers {
  magMult: number;
  reserveMult: number;
  adsFovFppMult: number;
  adsFovTppMult: number;
  adsSpreadMult: number;
  headshotMultFactor: number;
  bonusMaxArmor: number;
  bonusMaxHp: number;
  armorRegenPerSec: number;
  recoilMult: number;
  reloadSpeedBonus: number;
  adsSpeedMult: number;
  sprintSpeedMult: number;
}

/**
 * Loads saved tactical gear buff loadout from localStorage, safely merging with DEFAULT_GEAR_BUFFS.
 */
export function loadGearBuffs(): GearBuffSelection {
  const result: GearBuffSelection = {
    ext_mag: DEFAULT_GEAR_BUFFS.ext_mag,
    tac_scope: DEFAULT_GEAR_BUFFS.tac_scope,
    armor_stock: DEFAULT_GEAR_BUFFS.armor_stock,
    tac_grip: DEFAULT_GEAR_BUFFS.tac_grip
  };
  try {
    if (typeof window === 'undefined' || !window.localStorage) {
      return result;
    }
    const raw = window.localStorage.getItem(GEAR_BUFF_STORAGE_KEY);
    if (!raw) return result;
    const parsed = JSON.parse(raw) as Partial<Record<GearBuffId, unknown>> | null;
    if (!parsed || typeof parsed !== 'object') return result;
    if (typeof parsed.ext_mag === 'boolean') result.ext_mag = parsed.ext_mag;
    if (typeof parsed.tac_scope === 'boolean') result.tac_scope = parsed.tac_scope;
    if (typeof parsed.armor_stock === 'boolean') result.armor_stock = parsed.armor_stock;
    if (typeof parsed.tac_grip === 'boolean') result.tac_grip = parsed.tac_grip;
  } catch {
    // Ignore storage/parse errors (private browsing or corrupt key) and keep defaults
  }
  return result;
}

/**
 * Persists tactical gear buff selection to localStorage cleanly.
 */
export function saveGearBuffs(sel: GearBuffSelection): void {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return;
    window.localStorage.setItem(
      GEAR_BUFF_STORAGE_KEY,
      JSON.stringify({
        ext_mag: Boolean(sel.ext_mag),
        tac_scope: Boolean(sel.tac_scope),
        armor_stock: Boolean(sel.armor_stock),
        tac_grip: Boolean(sel.tac_grip)
      })
    );
  } catch {
    // Ignore storage quota/access errors
  }
}

/**
 * Computes combined numeric modifiers for a gear buff selection.
 * Pass a pre-allocated `out` object for zero-allocation updates.
 */
export function computeGearModifiers(
  sel: GearBuffSelection,
  out?: GearBuffModifiers
): GearBuffModifiers {
  const target: GearBuffModifiers = out ?? {
    magMult: 1,
    reserveMult: 1,
    adsFovFppMult: 1,
    adsFovTppMult: 1,
    adsSpreadMult: 1,
    headshotMultFactor: 1,
    bonusMaxArmor: 0,
    bonusMaxHp: 0,
    armorRegenPerSec: 0,
    recoilMult: 1,
    reloadSpeedBonus: 0,
    adsSpeedMult: 1,
    sprintSpeedMult: 1
  };
  target.magMult = sel.ext_mag ? 1.4 : 1.0;
  target.reserveMult = sel.ext_mag ? 1.35 : 1.0;
  target.adsFovFppMult = sel.tac_scope ? 0.82 : 1.0;
  target.adsFovTppMult = sel.tac_scope ? 0.84 : 1.0;
  target.adsSpreadMult = sel.tac_scope ? 0.75 : 1.0;
  target.headshotMultFactor = sel.tac_scope ? 1.15 : 1.0;
  target.bonusMaxArmor = sel.armor_stock ? 50 : 0;
  target.bonusMaxHp = sel.armor_stock ? 25 : 0;
  target.armorRegenPerSec = sel.armor_stock ? 5.0 : 0;
  target.recoilMult = (sel.armor_stock ? 0.82 : 1.0) * (sel.tac_grip ? 0.72 : 1.0);
  target.reloadSpeedBonus = sel.tac_grip ? 0.22 : 0;
  target.adsSpeedMult = sel.tac_grip ? 1.2 : 1.0;
  target.sprintSpeedMult = sel.tac_grip ? 1.06 : 1.0;
  return target;
}

/**
 * Counts how many tactical gear buffs are currently equipped (zero allocations).
 */
export function countActiveGearBuffs(sel: GearBuffSelection): number {
  let count = 0;
  if (sel.ext_mag) count++;
  if (sel.tac_scope) count++;
  if (sel.armor_stock) count++;
  if (sel.tac_grip) count++;
  return count;
}
