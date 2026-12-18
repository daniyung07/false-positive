export type ThermalPresetId = 'uhd';

export interface ThermalPreset {
  id: ThermalPresetId;
  label: string;
  shortLabel: string;
  description: string;
  /** Maximum devicePixelRatio cap for this tier (mirrored by maxPixelRatio for backward compatibility). */
  maxDpr: number;
  maxPixelRatio: number;
  minDynamicScale: number;
  /** Target FPS cap for this tier (mirrored by fpsCap for backward compatibility). */
  targetFps: number;
  fpsCap: number;
  shadowMapSize: number;
  shadowsEnabled: boolean;
  shadowDistance: number;
  powerPreference: 'low-power' | 'high-performance';
  enableFogParticles: boolean;
  maxDecals: number;
  maxZombies: number;
  maxHumans: number;
}

export const THERMAL_PRESET_ORDER: readonly ThermalPresetId[] = ['uhd'] as const;

export const THERMAL_PRESETS: Record<ThermalPresetId, ThermalPreset> = {
  uhd: {
    id: 'uhd',
    label: 'UHD Quality',
    shortLabel: 'UHD',
    description:
      'Always-on UHD PBR pipeline: 1.5× desktop / 1.25× mobile DPR, MSAA on, full crisp shadows, IBL & atmosphere.',
    maxDpr: 1.5,
    maxPixelRatio: 1.5,
    minDynamicScale: 0.90,
    targetFps: 60,
    fpsCap: 60,
    shadowMapSize: 2048,
    shadowsEnabled: true,
    shadowDistance: 46,
    powerPreference: 'high-performance',
    enableFogParticles: true,
    maxDecals: 48,
    maxZombies: 18,
    maxHumans: 8
  }
};

export const DEFAULT_THERMAL_PRESET_ID: ThermalPresetId = 'uhd';

/**
 * Normalizes any legacy preset ID ('lite' | 'cool' | 'balanced' | 'uhd') safely to always-on 'uhd'.
 */
export function normalizeThermalPresetId(_id?: string | null): ThermalPresetId {
  return 'uhd';
}

/**
 * Detects phones/mobile touch devices reliably across real iOS/Android UAs
 * and compact touch viewports (touch + min(screen.w, screen.h) <= 520).
 */
export function detectMobileDevice(): boolean {
  if (typeof window === 'undefined' || typeof navigator === 'undefined') return false;
  const uaMobile = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || '');
  const hasTouch =
    'ontouchstart' in window ||
    (navigator.maxTouchPoints ?? 0) > 0 ||
    Boolean(window.matchMedia?.('(pointer: coarse)').matches);
  const minScreenDim = Math.min(
    window.screen?.width || window.innerWidth || 1024,
    window.screen?.height || window.innerHeight || 1024,
    window.innerWidth || 1024,
    window.innerHeight || 1024
  );
  return uaMobile || (hasTouch && minScreenDim <= 520);
}

export function getDefaultThermalPresetId(_isMobile = detectMobileDevice()): ThermalPresetId {
  return 'uhd';
}

export function getThermalPreset(_id?: string | null): ThermalPreset {
  return THERMAL_PRESETS.uhd;
}

export const HARD_PERF_LIMITS = {
  MAX_DRAW_CALLS: 100,
  MAX_ACTIVE_ZOMBIES: 18,
  MAX_ACTIVE_HUMANS: 8,
  DYNAMIC_SCALE_FRAME_MS_HIGH: 20.0,
  DYNAMIC_SCALE_FRAME_MS_LOW: 16.5,
  AI_SENSOR_HZ: 5
} as const;
