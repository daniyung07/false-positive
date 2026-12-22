export type ThermalPresetId = 'low' | 'medium' | 'high' | 'ultra';
export type FpsCapOption = 45 | 60 | 120 | 240;

export const THERMAL_PRESET_ORDER: readonly ThermalPresetId[] = ['low', 'medium', 'high', 'ultra'] as const;
export const FPS_CAP_OPTIONS: readonly FpsCapOption[] = [45, 60, 120, 240] as const;
export const QUALITY_STORAGE_KEY = 'fp_quality_tier_v2';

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
  targetFps: FpsCapOption;
  fpsCap: FpsCapOption;
  msaaSamples: 0 | 4;
  maxAnisotropy: number;
  shadowMapSize: 1024 | 2048 | 4096 | 8192;
  /** Always true across all tiers — never strip grounded shadows. */
  shadowsEnabled: true;
  shadowDistance: number;
  staticShadowCache: boolean;
  shadowRebakeMoveDistM: number;
  hdriTier: '1k' | '4k';
  postFxEnabled: boolean;
  bloomThreshold: number;
  bloomStrength: number;
  bloomRadius: number;
  wetClearcoatScale: number;
  wetPuddlesEnabled: true;
  farPlaneOpenWorld: number;
  farPlaneCompact: number;
  skylineRadiusOpenWorld: number;
  fogDensityDay: number;
  fogDensityNight: number;
  streamActivateDistM: number;
  streamDeactivateDistM: number;
  maxDynamicPointLights: number;
  maxDrawCallsBudget: number;
  powerPreference: 'low-power' | 'high-performance';
  enableFogParticles: boolean;
  maxDecals: number;
  maxZombies: number;
  maxHumans: number;
}

export interface GpuDetectionInfo {
  rendererString: string;
  vendorString: string;
  isSoftwareRasterizer: boolean;
  isFlagshipGpu: boolean;
  isLowEndGpu: boolean;
  isMobile: boolean;
  recommendedTier: ThermalPresetId;
}

export interface InitialQualityResolution {
  tier: ThermalPresetId;
  source: 'url' | 'storage' | 'auto';
}

export const THERMAL_PRESETS: Record<ThermalPresetId, ThermalPreset> = {
  low: {
    id: 'low',
    label: 'Low',
    shortLabel: 'LOW',
    description:
      'Realistic PBR for integrated/small GPUs & entry phones: 1.0× DPR, 1024px cached shadows (30m), 1K HDRI, 60 FPS cap, <=100 DC.',
    maxDpr: 1.0,
    maxPixelRatio: 1.0,
    minDynamicScale: 0.75,
    targetFps: 60,
    fpsCap: 60,
    msaaSamples: 0,
    maxAnisotropy: 2,
    shadowMapSize: 1024,
    shadowsEnabled: true,
    shadowDistance: 30,
    staticShadowCache: true,
    shadowRebakeMoveDistM: 10,
    hdriTier: '1k',
    postFxEnabled: false,
    bloomThreshold: 1.5,
    bloomStrength: 0,
    bloomRadius: 0.3,
    wetClearcoatScale: 0,
    wetPuddlesEnabled: true,
    farPlaneOpenWorld: 480,
    farPlaneCompact: 320,
    skylineRadiusOpenWorld: 260,
    fogDensityDay: 0.0072,
    fogDensityNight: 0.0092,
    streamActivateDistM: 60,
    streamDeactivateDistM: 78,
    maxDynamicPointLights: 0,
    maxDrawCallsBudget: 100,
    powerPreference: 'low-power',
    enableFogParticles: false,
    maxDecals: 24,
    maxZombies: 12,
    maxHumans: 5
  },
  medium: {
    id: 'medium',
    label: 'Medium',
    shortLabel: 'MED',
    description:
      'Balanced realistic PBR for mid-range laptops & mobile: 1.25× DPR, 2048px desktop / 1024px cached mobile shadows, 1K HDRI, 60 FPS.',
    maxDpr: 1.25,
    maxPixelRatio: 1.25,
    minDynamicScale: 0.9,
    targetFps: 60,
    fpsCap: 60,
    msaaSamples: 4,
    maxAnisotropy: 4,
    shadowMapSize: 2048,
    shadowsEnabled: true,
    shadowDistance: 46,
    staticShadowCache: false,
    shadowRebakeMoveDistM: 12.5,
    hdriTier: '1k',
    postFxEnabled: false,
    bloomThreshold: 1.5,
    bloomStrength: 0,
    bloomRadius: 0.3,
    wetClearcoatScale: 0,
    wetPuddlesEnabled: true,
    farPlaneOpenWorld: 720,
    farPlaneCompact: 320,
    skylineRadiusOpenWorld: 320,
    fogDensityDay: 0.0056,
    fogDensityNight: 0.0074,
    streamActivateDistM: 85,
    streamDeactivateDistM: 105,
    maxDynamicPointLights: 2,
    maxDrawCallsBudget: 100,
    powerPreference: 'high-performance',
    enableFogParticles: true,
    maxDecals: 64,
    maxZombies: 18,
    maxHumans: 8
  },
  high: {
    id: 'high',
    label: 'High',
    shortLabel: 'HIGH',
    description:
      'High-fidelity gaming laptop realism: 1.5× DPR, 4× MSAA, 4096px live PCF shadows (72m), 4K HDRI, restrained HDR bloom, 120 FPS.',
    maxDpr: 1.5,
    maxPixelRatio: 1.5,
    minDynamicScale: 0.95,
    targetFps: 120,
    fpsCap: 120,
    msaaSamples: 4,
    maxAnisotropy: 8,
    shadowMapSize: 4096,
    shadowsEnabled: true,
    shadowDistance: 72,
    staticShadowCache: false,
    shadowRebakeMoveDistM: 12.5,
    hdriTier: '4k',
    postFxEnabled: true,
    bloomThreshold: 1.5,
    bloomStrength: 0.15,
    bloomRadius: 0.3,
    wetClearcoatScale: 0.3,
    wetPuddlesEnabled: true,
    farPlaneOpenWorld: 1080,
    farPlaneCompact: 420,
    skylineRadiusOpenWorld: 380,
    fogDensityDay: 0.0036,
    fogDensityNight: 0.005,
    streamActivateDistM: 160,
    streamDeactivateDistM: 195,
    maxDynamicPointLights: 6,
    maxDrawCallsBudget: 240,
    powerPreference: 'high-performance',
    enableFogParticles: true,
    maxDecals: 140,
    maxZombies: 28,
    maxHumans: 10
  },
  ultra: {
    id: 'ultra',
    label: 'Ultra',
    shortLabel: 'ULTRA',
    description:
      'RTX 5090 flagship realism: 2.0× DPR, 4× MSAA, 16× aniso, 8192px live PCF shadows (110m), 4K HDRI, HDR bloom, all 6 biomes loaded, MAX FPS.',
    maxDpr: 2.0,
    maxPixelRatio: 2.0,
    minDynamicScale: 1.0,
    targetFps: 240,
    fpsCap: 240,
    msaaSamples: 4,
    maxAnisotropy: 16,
    shadowMapSize: 8192,
    shadowsEnabled: true,
    shadowDistance: 110,
    staticShadowCache: false,
    shadowRebakeMoveDistM: 12.5,
    hdriTier: '4k',
    postFxEnabled: true,
    bloomThreshold: 1.48,
    bloomStrength: 0.17,
    bloomRadius: 0.32,
    wetClearcoatScale: 0.45,
    wetPuddlesEnabled: true,
    farPlaneOpenWorld: 1500,
    farPlaneCompact: 520,
    skylineRadiusOpenWorld: 460,
    fogDensityDay: 0.0024,
    fogDensityNight: 0.0036,
    streamActivateDistM: 600,
    streamDeactivateDistM: 650,
    maxDynamicPointLights: 10,
    maxDrawCallsBudget: 350,
    powerPreference: 'high-performance',
    enableFogParticles: true,
    maxDecals: 256,
    maxZombies: 42,
    maxHumans: 14
  }
};

function createMobilePreset(base: ThermalPreset): ThermalPreset {
  const isLow = base.id === 'low';
  const maxDpr = isLow ? 1.0 : Math.min(1.25, base.maxDpr);
  const maxAniso = isLow || base.id === 'medium' ? 1 : 2;
  const shadowDistance = isLow ? 30 : Math.min(36, base.shadowDistance);
  const maxDecals = Math.min(64, base.maxDecals);
  const maxZombies = Math.min(12, base.maxZombies);
  const maxHumans = isLow ? Math.min(5, base.maxHumans) : Math.min(6, base.maxHumans);
  return {
    ...base,
    maxDpr,
    maxPixelRatio: maxDpr,
    minDynamicScale: isLow ? 0.75 : 0.9,
    targetFps: 60,
    fpsCap: 60,
    msaaSamples: 0,
    maxAnisotropy: maxAniso,
    shadowMapSize: 1024,
    shadowsEnabled: true,
    shadowDistance,
    staticShadowCache: true,
    shadowRebakeMoveDistM: isLow ? 10 : 12.5,
    hdriTier: '1k',
    postFxEnabled: false,
    bloomStrength: 0,
    wetClearcoatScale: 0,
    wetPuddlesEnabled: true,
    farPlaneOpenWorld: Math.min(base.farPlaneOpenWorld, 720),
    farPlaneCompact: Math.min(base.farPlaneCompact, 320),
    skylineRadiusOpenWorld: Math.min(base.skylineRadiusOpenWorld, 320),
    streamActivateDistM: Math.min(base.streamActivateDistM, 85),
    streamDeactivateDistM: Math.min(base.streamDeactivateDistM, 105),
    maxDynamicPointLights: 0,
    maxDrawCallsBudget: 100,
    maxDecals,
    maxZombies,
    maxHumans
  };
}

const MOBILE_THERMAL_PRESETS: Record<ThermalPresetId, ThermalPreset> = {
  low: createMobilePreset(THERMAL_PRESETS.low),
  medium: createMobilePreset(THERMAL_PRESETS.medium),
  high: createMobilePreset(THERMAL_PRESETS.high),
  ultra: createMobilePreset(THERMAL_PRESETS.ultra)
};

export const DEFAULT_THERMAL_PRESET_ID: ThermalPresetId = 'high';

const SOFTWARE_RASTERIZER_RE =
  /swiftshader|llvmpipe|softpipe|lavapipe|microsoft basic render driver|warp\b|mesa offscreen|angle.*(swiftshader|warp)/i;

const FLAGSHIP_GPU_RE =
  /\b(rtx\s*(40[89]0|50[789]0|6000\s*ada|pro\s*[56]000)|radeon\s*rx\s*(7900|9070)|apple\s*m[34]\s*(max|ultra))\b/i;

const DISCRETE_DESKTOP_RE =
  /\b(rtx\s*[2345]\d{3}|gtx\s*(10[678]0|16[56]0)|radeon\s*rx\s*[56789]\d{2,3}|arc\s*a[57]\d{2}|apple\s*m[1-4]\s*(pro|max|ultra))\b/i;

const LOW_END_INTEGRATED_RE =
  /\b(intel.*(hd\s*graphics|uhd\s*graphics|iris\s*(plus|graphics))|radeon\s*(r[2-7]|vega\s*[368])|mali-g(31|52|57)|adreno\s*\(tm\)\s*(5\d\d|61\d)|powervr|geforce\s*(?:mx\s*\d+|gt\s*\d{3,4}))\b/i;

export function isValidThermalPresetId(raw?: string | null): raw is ThermalPresetId {
  if (!raw) return false;
  const v = raw.trim().toLowerCase();
  return v === 'low' || v === 'medium' || v === 'high' || v === 'ultra';
}

export function normalizeFpsCap(fps?: number | string | null, isMobile = false): FpsCapOption {
  const str = typeof fps === 'string' ? fps.trim().toLowerCase() : '';
  let num = typeof fps === 'number' ? fps : str === 'max' || str === 'unlimited' ? 240 : Number(str);
  if (!Number.isFinite(num)) num = 60;
  if (isMobile) {
    return num <= 48 ? 45 : 60;
  }
  if (num <= 48) return 45;
  if (num <= 90) return 60;
  if (num <= 180) return 120;
  return 240;
}

/**
 * Normalizes any current or legacy preset ID ('low'|'medium'|'high'|'ultra'|'uhd'|'lite'|'cool'|'balanced')
 * cleanly to a valid 4-tier ThermalPresetId.
 */
export function normalizeThermalPresetId(raw?: string | null, fallback?: ThermalPresetId): ThermalPresetId {
  const defaultFallback = fallback ?? getDefaultThermalPresetId();
  if (!raw) return defaultFallback;
  const v = raw.trim().toLowerCase();
  if (v === 'low' || v === 'medium' || v === 'high' || v === 'ultra') return v;
  if (v === 'med') return 'medium';
  if (v === 'max') return 'ultra';
  if (v === 'uhd') return fallback ?? (detectMobileDevice() ? 'medium' : 'high');
  if (v === 'lite' || v === 'cool') return 'low';
  if (v === 'balanced') return 'medium';
  return defaultFallback;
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

/**
 * Classifies live WebGPU/WebGL2 GPU renderer strings into a realistic recommended quality tier
 * and identifies CPU software rasterizers (SwiftShader/llvmpipe/WARP) for targeted VM safety.
 */
export function classifyGpuRenderer(
  rendererStr: string,
  vendorStr: string,
  isMobile: boolean,
  isFallbackAdapter = false
): GpuDetectionInfo {
  const combined = `${vendorStr || ''} ${rendererStr || ''}`.trim();
  const isSoftwareRasterizer = isFallbackAdapter || SOFTWARE_RASTERIZER_RE.test(combined);
  const isFlagshipGpu = !isMobile && !isSoftwareRasterizer && FLAGSHIP_GPU_RE.test(combined);
  const isDiscreteDesktop = !isMobile && !isSoftwareRasterizer && DISCRETE_DESKTOP_RE.test(combined);
  const isLowEndGpu = !isFlagshipGpu && !isDiscreteDesktop && LOW_END_INTEGRATED_RE.test(combined);

  let recommendedTier: ThermalPresetId;
  if (isMobile) {
    const devMem =
      typeof navigator !== 'undefined'
        ? (navigator as Navigator & { deviceMemory?: number }).deviceMemory
        : undefined;
    recommendedTier = isLowEndGpu || (typeof devMem === 'number' && devMem <= 3) ? 'low' : 'medium';
  } else if (isSoftwareRasterizer) {
    recommendedTier = 'low';
  } else if (isFlagshipGpu) {
    recommendedTier = 'ultra';
  } else if (isDiscreteDesktop) {
    recommendedTier = 'high';
  } else if (isLowEndGpu) {
    recommendedTier = 'low';
  } else {
    // Masked desktop GPU strings (privacy browsers) default to crisp laptop 'high'
    recommendedTier = 'high';
  }

  return {
    rendererString: rendererStr || 'Unknown',
    vendorString: vendorStr || 'Unknown',
    isSoftwareRasterizer,
    isFlagshipGpu,
    isLowEndGpu,
    isMobile,
    recommendedTier
  };
}

/**
 * Resolves initial quality tier with strict precedence:
 * 1) URL override `?quality=low|medium|high|ultra` (does NOT write localStorage)
 * 2) Persisted user preference in `fp_quality_tier_v2`
 * 3) Live GPU/Device auto-detection (`gpuInfo.recommendedTier`)
 */
export function resolveInitialQualityTier(
  gpuInfo: GpuDetectionInfo,
  search?: string,
  storage?: Pick<Storage, 'getItem'> | null
): InitialQualityResolution {
  const queryStr =
    search !== undefined
      ? search
      : typeof window !== 'undefined'
        ? window.location.search
        : '';
  if (queryStr) {
    try {
      const params = new URLSearchParams(queryStr);
      const urlQuality = params.get('quality');
      if (urlQuality) {
        const clean = urlQuality.trim().toLowerCase();
        if (clean === 'low' || clean === 'medium' || clean === 'med' || clean === 'high' || clean === 'ultra' || clean === 'max') {
          return {
            tier: normalizeThermalPresetId(clean, gpuInfo.recommendedTier),
            source: 'url'
          };
        }
      }
    } catch {
      // Ignore malformed search query
    }
  }

  try {
    const store =
      storage !== undefined
        ? storage
        : typeof window !== 'undefined'
          ? window.localStorage
          : null;
    const saved = store?.getItem(QUALITY_STORAGE_KEY);
    if (saved && isValidThermalPresetId(saved)) {
      return {
        tier: saved.trim().toLowerCase() as ThermalPresetId,
        source: 'storage'
      };
    }
  } catch {
    // Ignore storage access errors in private/restricted contexts
  }

  return {
    tier: gpuInfo.recommendedTier,
    source: 'auto'
  };
}

export function saveQualityTierPreference(id: ThermalPresetId): void {
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      window.localStorage.setItem(QUALITY_STORAGE_KEY, id);
    }
  } catch {
    // Ignore storage access errors in private/restricted contexts
  }
}

export function getDefaultThermalPresetId(isMobile = detectMobileDevice()): ThermalPresetId {
  return isMobile ? 'medium' : 'high';
}

export function getThermalPreset(
  id?: ThermalPresetId | string | null,
  isMobile = detectMobileDevice()
): ThermalPreset {
  const resolved = normalizeThermalPresetId(id, isMobile ? 'medium' : 'high');
  return isMobile ? MOBILE_THERMAL_PRESETS[resolved] : THERMAL_PRESETS[resolved];
}

export const HARD_PERF_LIMITS = {
  MAX_DRAW_CALLS: 100,
  MOBILE_MAX_DRAW_CALLS: 100,
  MAX_ACTIVE_ZOMBIES: 42,
  MAX_ACTIVE_HUMANS: 14,
  MAX_DECALS: 256,
  DYNAMIC_SCALE_FRAME_MS_HIGH: 20.0,
  DYNAMIC_SCALE_FRAME_MS_LOW: 16.5,
  AI_SENSOR_HZ: 5
} as const;
