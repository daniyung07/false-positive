export type ThermalPresetId = 'lite' | 'cool' | 'balanced';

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

export const THERMAL_PRESET_ORDER: readonly ThermalPresetId[] = ['lite', 'cool', 'balanced'] as const;

export const THERMAL_PRESETS: Record<ThermalPresetId, ThermalPreset> = {
  lite: {
    id: 'lite',
    label: 'Ultra-Lite Mobile',
    shortLabel: 'ULTRA-LITE',
    description: '1.0× DPR, MSAA on, shadows off (~45% less GPU load), 45 FPS cap — smoothest on older phones.',
    maxDpr: 1.0,
    maxPixelRatio: 1.0,
    minDynamicScale: 0.78,
    targetFps: 45,
    fpsCap: 45,
    shadowMapSize: 512,
    shadowsEnabled: false,
    shadowDistance: 28,
    powerPreference: 'low-power',
    enableFogParticles: false,
    maxDecals: 12,
    maxZombies: 10,
    maxHumans: 5
  },
  cool: {
    id: 'cool',
    label: 'Cool Laptop / Mobile',
    shortLabel: 'COOL',
    description: '1.25× DPR, MSAA on, 60 FPS cap, 1024px crisp shadows & full atmosphere — cooler thermals with sharp visuals.',
    maxDpr: 1.25,
    maxPixelRatio: 1.25,
    minDynamicScale: 0.82,
    targetFps: 60,
    fpsCap: 60,
    shadowMapSize: 1024,
    shadowsEnabled: true,
    shadowDistance: 36,
    powerPreference: 'low-power',
    enableFogParticles: true,
    maxDecals: 24,
    maxZombies: 12,
    maxHumans: 6
  },
  balanced: {
    id: 'balanced',
    label: 'High Quality',
    shortLabel: 'HIGH',
    description: '1.5× DPR, MSAA on, 60 FPS cap, 2048px crisp shadows, full PBR IBL & atmosphere — default on mobile & desktop.',
    maxDpr: 1.5,
    maxPixelRatio: 1.5,
    minDynamicScale: 0.85,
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

export const DEFAULT_THERMAL_PRESET_ID: ThermalPresetId = 'balanced';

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
  return 'balanced';
}

export function getThermalPreset(id: ThermalPresetId): ThermalPreset {
  return THERMAL_PRESETS[id] ?? THERMAL_PRESETS[DEFAULT_THERMAL_PRESET_ID];
}

export const HARD_PERF_LIMITS = {
  MAX_DRAW_CALLS: 100,
  MAX_ACTIVE_ZOMBIES: 18,
  MAX_ACTIVE_HUMANS: 8,
  DYNAMIC_SCALE_FRAME_MS_HIGH: 25.0,
  DYNAMIC_SCALE_FRAME_MS_LOW: 19.0,
  AI_SENSOR_HZ: 5
} as const;
