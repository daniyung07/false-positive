export type ThermalPresetId = 'cool' | 'balanced';

export interface ThermalPreset {
  id: ThermalPresetId;
  label: string;
  description: string;
  maxPixelRatio: number;
  minDynamicScale: number;
  fpsCap: number;
  shadowMapSize: number;
  shadowDistance: number;
  powerPreference: 'low-power' | 'high-performance';
  enableFogParticles: boolean;
  maxDecals: number;
}

export const THERMAL_PRESETS: Record<ThermalPresetId, ThermalPreset> = {
  cool: {
    id: 'cool',
    label: 'Cool Laptop / Mobile',
    description: '1.0× DPR, 45 FPS cap, 1024px shadow, zero post-FX — ultra-quiet thermals.',
    maxPixelRatio: 1.0,
    minDynamicScale: 0.75,
    fpsCap: 45,
    shadowMapSize: 1024,
    shadowDistance: 36,
    powerPreference: 'low-power',
    enableFogParticles: false,
    maxDecals: 24
  },
  balanced: {
    id: 'balanced',
    label: 'Balanced Tactical',
    description: '1.5× DPR cap, 60 FPS cap, 2048px crisp shadows, full PBR IBL.',
    maxPixelRatio: 1.5,
    minDynamicScale: 0.75,
    fpsCap: 60,
    shadowMapSize: 2048,
    shadowDistance: 46,
    powerPreference: 'high-performance',
    enableFogParticles: true,
    maxDecals: 48
  }
};

export const DEFAULT_THERMAL_PRESET_ID: ThermalPresetId = 'balanced';

export function getThermalPreset(id: ThermalPresetId): ThermalPreset {
  return THERMAL_PRESETS[id] ?? THERMAL_PRESETS[DEFAULT_THERMAL_PRESET_ID];
}

export const HARD_PERF_LIMITS = {
  MAX_DRAW_CALLS: 100,
  MAX_ACTIVE_ZOMBIES: 18,
  MAX_ACTIVE_HUMANS: 8,
  DYNAMIC_SCALE_FRAME_MS_HIGH: 20.0,
  DYNAMIC_SCALE_FRAME_MS_LOW: 13.5,
  AI_SENSOR_HZ: 5
} as const;
