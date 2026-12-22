import * as THREE from 'three';
import { PMREMGenerator as WebGPUPMREMGenerator, RenderPipeline, WebGPURenderer } from 'three/webgpu';
import { add, pass } from 'three/tsl';
import { bloom } from 'three/examples/jsm/tsl/display/BloomNode.js';
import type BloomNode from 'three/examples/jsm/tsl/display/BloomNode.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { HDRLoader } from 'three/examples/jsm/loaders/HDRLoader.js';
import {
  classifyGpuRenderer,
  detectMobileDevice,
  getDefaultThermalPresetId,
  getThermalPreset,
  HARD_PERF_LIMITS,
  normalizeFpsCap,
  resolveInitialQualityTier,
  saveQualityTierPreference,
  type FpsCapOption,
  type GpuDetectionInfo,
  type ThermalPreset,
  type ThermalPresetId
} from '../config/thermalPresets';
import { QuarantineAtmosphere } from '../world/SkyDome';

type WebGPUScenePass = ReturnType<typeof pass>;

export interface RendererStats {
  fps: number;
  frameTimeMs: number;
  workTimeMs: number;
  drawCalls: number;
  triangles: number;
  backend: string;
  effectiveDpr: number;
  presetId: ThermalPresetId;
  fpsCap: FpsCapOption;
  dynamicScale: number;
  shadowsEnabled: boolean;
  isMobileDevice: boolean;
  postFxActive: boolean;
  maxDrawCallsBudget: number;
}

const ATMOSPHERE_LIGHTING = {
  day: {
    bgHex: 0x5c6e80,
    fogHex: 0x6b7c8b,
    fogDensity: 0.0056,
    sunColor: 0xfff5e6,
    sunIntensity: 3.15,
    sunIntensityFastRec: 3.05,
    hemiSky: 0xbfd3ea,
    hemiGround: 0x454e59,
    hemiIntensity: 0.62,
    hemiIntensityFastRec: 0.86,
    bounceColor: 0xb8d4f5,
    bounceIntensity: 0.85,
    exposure: 1.12,
    envIntensity: 0.82
  },
  night: {
    bgHex: 0x0e1622,
    fogHex: 0x162232,
    fogDensity: 0.0074,
    sunColor: 0xaad0ff,
    sunIntensity: 2.55,
    sunIntensityFastRec: 1.95,
    hemiSky: 0x6283ad,
    hemiGround: 0x3b4d63,
    hemiIntensity: 0.62,
    hemiIntensityFastRec: 0.96,
    bounceColor: 0x8fbaff,
    bounceIntensity: 0.82,
    exposure: 1.26,
    envIntensity: 0.72
  },
  nvg: {
    fogHex: 0x0a2e14,
    fogDensityDay: 0.0048,
    fogDensityNight: 0.0068,
    exposure: 1.52
  }
} as const;

export interface RendererDiagnostics {
  backend: string;
  antialias: boolean;
  dpr: number;
  effectiveDpr: number;
  dynamicScale: number;
  presetId: ThermalPresetId;
  fpsCap: FpsCapOption;
  shadowMapSize: number;
  shadowDistance: number;
  shadowFrustumHalfM: number;
  staticShadowCache: boolean;
  postFxEnabled: boolean;
  bloomEnabled: boolean;
  bloomThreshold: number;
  bloomStrength: number;
  hdriTier: '1k' | '4k';
  activeHdri: string;
  farPlane: number;
  skylineRadius: number;
  fogDensity: number;
  pointLightBudget: number;
  maxAnisotropy: number;
  wetClearcoatScale: number;
  isSoftwareRasterizer: boolean;
  gpuRenderer: string;
  msaaSamples: 0 | 4;
  maxDrawCallsBudget: number;
  drawCalls: number;
  triangles: number;
  shadowRadius: number;
  shadowBias: number;
  shadowNormalBias: number;
  showcaseMode: boolean;
}

export interface SetPresetOptions {
  persist?: boolean;
  resetFpsToTierDefault?: boolean;
  preserveFpsCap?: boolean;
}

export class RendererManager {
  public renderer!: WebGPURenderer | THREE.WebGLRenderer;
  public isWebGPURenderer = false;
  public backendName = 'WebGPU';
  public readonly isMobileDevice: boolean;
  public scene: THREE.Scene;
  public sunLight: THREE.DirectionalLight;
  public hemiLight: THREE.HemisphereLight;
  public bounceFill: THREE.DirectionalLight;
  public atmosphere: QuarantineAtmosphere;
  public preset: ThermalPreset;
  public onPresetChange?: (preset: ThermalPreset) => void;

  private container: HTMLElement;
  private readonly explicitInitialPreset: string | null;
  private gpuInfo: GpuDetectionInfo;
  private isSoftwareRasterizer = false;
  private dynamicScale = 1.0;
  private rollingFrameMs = 16.6;
  private rollingWorkMs = 4.0;
  private fpsSamples = 0;
  private fpsTimer = 0;
  private dynScaleTimer = 0;
  private currentFps = 60;
  private lastRafMs = 0;
  private rawRafIntervalMs = 16.67;
  private vsyncTickCount = 0;
  private frameCreditMs = 0;
  private pmremGenerator: WebGPUPMREMGenerator | THREE.PMREMGenerator | null = null;
  private currentEnvRT: THREE.RenderTarget | null = null;
  private currentEnvTex: THREE.Texture | null = null;
  private currentEnvUrl = '';
  private currentEnvNightMode = false;
  private envLoadSeq = 0;
  private nvgMode = false;
  private nightMode = false;
  private deployShowcaseBoost = false;
  private showcaseShadowMode = false;
  private activeAntialias = false;
  private hwMaxAnisotropy = 1;
  private activeFarPlane = 660;
  private disposed = false;

  // Post-processing state (WebGPU RenderPipeline + WebGL2 EffectComposer, zero per-frame allocations)
  private postFxActive = false;
  private postFxSamples = 0;
  private glHalfFloatSupported = false;
  private renderPipeline: RenderPipeline | null = null;
  private webgpuScenePass: WebGPUScenePass | null = null;
  private webgpuBloomPass: BloomNode | null = null;
  private glComposer: EffectComposer | null = null;
  private glRenderPass: RenderPass | null = null;
  private glBloomPass: UnrealBloomPass | null = null;
  private glOutputPass: OutputPass | null = null;
  private lastActiveCamera: THREE.Camera | null = null;
  private lastComposerW = 0;
  private lastComposerH = 0;
  private lastComposerDpr = 0;
  private readonly _bloomRes = new THREE.Vector2(1, 1);

  private lastDrawCalls = 0;
  private lastTriangles = 0;
  private lastCanvasWidth = 0;
  private lastCanvasHeight = 0;
  private lastShadowTargetX = Number.NaN;
  private lastShadowTargetZ = Number.NaN;
  private readonly _lastSunTargetPos = new THREE.Vector3();
  private _hasLastSunTargetPos = false;

  private fastRecActive = false;
  private fastRecSceneSig = -1;
  private fastRecOriginalMaterials = new Map<THREE.Mesh, THREE.Material | THREE.Material[]>();
  private fastRecReplacementMaterials = new Map<THREE.Material, THREE.MeshPhongMaterial>();

  private readonly _combatSunDir = new THREE.Vector3(38, 38, 28).normalize();
  private readonly _combatSunBaseLen = new THREE.Vector3(38, 38, 28).length();
  private readonly _combatSunOffset = new THREE.Vector3(38, 38, 28); // ~38° elevation, scaled dynamically to shadow frustum
  private readonly _combatRimOffset = new THREE.Vector3(-34, 22, -32); // back-3/4 cool-silver rim separation
  private readonly _showcaseSunOffset = new THREE.Vector3(14, 11, 16); // flattering 3/4 portrait key relative to +Z hero
  private readonly _showcaseRimOffset = new THREE.Vector3(-14, 9, -15); // crisp opposite back-3/4 silhouette rim
  private readonly _sunOffset = new THREE.Vector3(38, 38, 28);
  private readonly _rimOffset = new THREE.Vector3(-34, 22, -32);
  private readonly _lightFwd = new THREE.Vector3();
  private readonly _lightRight = new THREE.Vector3();
  private readonly _lightUp = new THREE.Vector3();
  private readonly _worldUp = new THREE.Vector3(0, 1, 0);
  private readonly _stats: RendererStats = {
    fps: 60,
    frameTimeMs: 16.6,
    workTimeMs: 4.0,
    drawCalls: 0,
    triangles: 0,
    backend: 'WebGPU',
    effectiveDpr: 1,
    presetId: 'high',
    fpsCap: 120,
    dynamicScale: 1,
    shadowsEnabled: true,
    isMobileDevice: false,
    postFxActive: false,
    maxDrawCallsBudget: 240
  };

  constructor(container: HTMLElement, initialPreset?: ThermalPresetId | string) {
    this.container = container;
    this.isMobileDevice = detectMobileDevice();
    this.explicitInitialPreset = initialPreset ?? null;
    this.gpuInfo = classifyGpuRenderer('Pending Probe', 'Unknown', this.isMobileDevice, false);

    // Pre-resolve URL ?quality= / saved fp_quality_tier_v2 hint before context init (refined by live GPU probe in init())
    const preResolved = resolveInitialQualityTier(this.gpuInfo);
    const seedTier =
      preResolved.source === 'url'
        ? preResolved.tier
        : initialPreset ?? (preResolved.source === 'storage' ? preResolved.tier : getDefaultThermalPresetId(this.isMobileDevice));
    this.preset = getThermalPreset(seedTier, this.isMobileDevice);
    this.activeFarPlane = this.preset.farPlaneOpenWorld;
    this._stats.presetId = this.preset.id;
    this._stats.fpsCap = this.preset.fpsCap;
    this._stats.maxDrawCallsBudget = this.preset.maxDrawCallsBudget;
    this.hwMaxAnisotropy = 1;

    // Precompute orthonormal light-space basis for exact shadow texel snapping (zero per-frame allocs)
    this.recomputeLightBasis();

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(ATMOSPHERE_LIGHTING.day.bgHex);
    this.scene.fog = new THREE.FogExp2(ATMOSPHERE_LIGHTING.day.fogHex, this.preset.fogDensityDay);

    // Rich overcast sky/ground ambient bounce so shadowed walls keep architectural detail.
    // On mobile GPUs, fold bounceFill energy directly into HemisphereLight (0 extra direct-light GGX pass per pixel!).
    const dayHemiIntensity = this.isMobileDevice
      ? ATMOSPHERE_LIGHTING.day.hemiIntensity + ATMOSPHERE_LIGHTING.day.bounceIntensity * 0.62
      : ATMOSPHERE_LIGHTING.day.hemiIntensity;
    this.hemiLight = new THREE.HemisphereLight(
      ATMOSPHERE_LIGHTING.day.hemiSky,
      ATMOSPHERE_LIGHTING.day.hemiGround,
      dayHemiIntensity
    );
    this.scene.add(this.hemiLight);

    // Back-3/4 cool-silver rim light on desktop (disabled on mobile where hemiLight carries its fill)
    this.bounceFill = new THREE.DirectionalLight(
      ATMOSPHERE_LIGHTING.day.bounceColor,
      ATMOSPHERE_LIGHTING.day.bounceIntensity
    );
    this.bounceFill.position.copy(this._rimOffset);
    this.bounceFill.castShadow = false;
    this.bounceFill.visible = !this.isMobileDevice;
    this.scene.add(this.bounceFill);

    // Single shadow-casting DirectionalLight with tier-scaled frustum & sun offset tracking player.
    const effShadowSize = this.resolveShadowMapSize(this.preset);
    this.sunLight = new THREE.DirectionalLight(
      ATMOSPHERE_LIGHTING.day.sunColor,
      ATMOSPHERE_LIGHTING.day.sunIntensity
    );
    this.sunLight.castShadow = true;
    this.sunLight.shadow.mapSize.set(effShadowSize, effShadowSize);
    this.applyShadowFrustum(this.preset);
    this.sunLight.position.copy(this._sunOffset);
    this.bounceFill.target = this.sunLight.target;
    this.scene.add(this.sunLight);
    this.scene.add(this.sunLight.target);

    // Procedural Quarantine Sky Dome + Distant Industrial City Skyline + Storm Rain
    this.atmosphere = new QuarantineAtmosphere(this.scene, this.isMobileDevice);
  }

  private recomputeLightBasis(): void {
    this._lightFwd.copy(this._sunOffset).normalize();
    this._lightRight.crossVectors(this._worldUp, this._lightFwd).normalize();
    this._lightUp.crossVectors(this._lightFwd, this._lightRight).normalize();
  }

  private isStaticShadowCacheActive(): boolean {
    if (this.showcaseShadowMode) return false;
    return this.isMobileDevice || this.preset.staticShadowCache;
  }

  private syncStaticShadowCacheMode(): void {
    const staticCache = this.isStaticShadowCacheActive();
    this.sunLight.shadow.autoUpdate = !staticCache;
    this.sunLight.shadow.needsUpdate = true;
    if (this.renderer && !this.isWebGPURenderer) {
      const sm = this.renderer.shadowMap as { autoUpdate?: boolean; needsUpdate?: boolean };
      if (typeof sm.autoUpdate === 'boolean') sm.autoUpdate = !staticCache;
      if (typeof sm.needsUpdate === 'boolean') sm.needsUpdate = true;
    }
  }

  private resolveShadowMapSize(preset: ThermalPreset): number {
    if (this.fastRecActive) return 512;
    if (this.isMobileDevice) return Math.min(1024, preset.shadowMapSize);
    const r = this.renderer as unknown as {
      capabilities?: { maxTextureSize?: number };
      backend?: {
        capabilities?: { maxTextureSize?: number };
        device?: { limits?: { maxTextureDimension2D?: number } };
        gl?: WebGL2RenderingContext;
      };
    } | undefined;
    let maxTex = r?.capabilities?.maxTextureSize;
    if (!(typeof maxTex === 'number' && maxTex > 0)) {
      maxTex = r?.backend?.capabilities?.maxTextureSize;
    }
    if (!(typeof maxTex === 'number' && maxTex > 0)) {
      maxTex = r?.backend?.device?.limits?.maxTextureDimension2D;
    }
    if (!(typeof maxTex === 'number' && maxTex > 0) && r?.backend?.gl && typeof r.backend.gl.getParameter === 'function') {
      const glMax = r.backend.gl.getParameter(r.backend.gl.MAX_TEXTURE_SIZE);
      if (typeof glMax === 'number' && glMax > 0) maxTex = glMax;
    }

    // Clamp 8192 -> 4096 ONLY on CPU software rasterizers (SwiftShader/llvmpipe/WARP); real RTX GPUs get full 8192px!
    let target = preset.shadowMapSize;
    if (this.isSoftwareRasterizer && target > 4096) {
      target = 4096;
    }
    if (typeof maxTex === 'number' && maxTex > 0) {
      return Math.min(target, maxTex);
    }
    return target;
  }

  private resolveShadowDistance(preset: ThermalPreset): number {
    if (this.isMobileDevice) return Math.min(36, preset.shadowDistance);
    return this.showcaseShadowMode ? 4.5 : preset.shadowDistance;
  }

  private applyShadowFrustum(preset: ThermalPreset): void {
    const effActive = this.showcaseShadowMode && !this.isMobileDevice;
    const d = this.resolveShadowDistance(preset);

    if (effActive) {
      this.sunLight.shadow.camera.near = 4;
      this.sunLight.shadow.camera.far = 54;
      this.sunLight.shadow.bias = -0.00018;
      this.sunLight.shadow.normalBias = 0.008;
      this.sunLight.shadow.radius = 1.8;
    } else {
      // Scale combat sun offset & shadow far plane dynamically so 72m (High) and 110m (Ultra) frustums never clip!
      const sunDist = Math.max(this._combatSunBaseLen, d * 1.45);
      this._combatSunOffset.copy(this._combatSunDir).multiplyScalar(sunDist);
      if (!(this.deployShowcaseBoost && !this.isMobileDevice)) {
        this._sunOffset.copy(this._combatSunOffset);
        this.recomputeLightBasis();
      }
      this.sunLight.shadow.camera.near = 6;
      this.sunLight.shadow.camera.far = Math.max(140, sunDist + d * 1.65);
      this.sunLight.shadow.bias = this.isMobileDevice ? -0.0005 : -0.00025;
      this.sunLight.shadow.normalBias = this.isMobileDevice ? 0.028 : 0.018;
      this.sunLight.shadow.radius = this.isMobileDevice ? 1.0 : 2.0;
    }

    this.sunLight.shadow.camera.left = -d;
    this.sunLight.shadow.camera.right = d;
    this.sunLight.shadow.camera.top = d;
    this.sunLight.shadow.camera.bottom = -d;
    this.sunLight.shadow.camera.updateProjectionMatrix();
  }

  private async probeLiveGpuInfo(): Promise<GpuDetectionInfo> {
    let rendererStr = '';
    let vendorStr = '';
    let isFallbackAdapter = false;
    let hasFallbackFlag = false;

    const readGlStrings = (gl: WebGL2RenderingContext | WebGLRenderingContext | null | undefined): void => {
      if (!gl) return;
      try {
        const dbg = gl.getExtension('WEBGL_debug_renderer_info');
        if (dbg) {
          const unmaskedRenderer = gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL);
          const unmaskedVendor = gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL);
          if (typeof unmaskedRenderer === 'string' && unmaskedRenderer.trim()) {
            rendererStr = unmaskedRenderer.trim();
          }
          if (typeof unmaskedVendor === 'string' && unmaskedVendor.trim()) {
            vendorStr = unmaskedVendor.trim();
          }
        }
        if (!rendererStr) {
          const rParam = gl.getParameter(gl.RENDERER);
          if (typeof rParam === 'string' && rParam.trim()) rendererStr = rParam.trim();
        }
        if (!vendorStr) {
          const vParam = gl.getParameter(gl.VENDOR);
          if (typeof vParam === 'string' && vParam.trim()) vendorStr = vParam.trim();
        }
      } catch {
        // Ignore restricted WebGL debug info queries
      }
    };

    type WebGPUAdapterInfoLike = {
      vendor?: string;
      architecture?: string;
      device?: string;
      description?: string;
      isFallbackAdapter?: boolean;
    };
    type WebGPUAdapterLike = {
      isFallbackAdapter?: boolean;
      info?: WebGPUAdapterInfoLike;
      requestAdapterInfo?: () => Promise<WebGPUAdapterInfoLike>;
    };

    const applyAdapterInfo = (info?: WebGPUAdapterInfoLike | null, fallbackFlag?: boolean): void => {
      if (typeof fallbackFlag === 'boolean') {
        hasFallbackFlag = true;
        if (fallbackFlag) isFallbackAdapter = true;
      }
      if (!info) return;
      if (typeof info.isFallbackAdapter === 'boolean') {
        hasFallbackFlag = true;
        if (info.isFallbackAdapter) isFallbackAdapter = true;
      }
      if (!vendorStr && typeof info.vendor === 'string' && info.vendor.trim()) {
        vendorStr = info.vendor.trim();
      }
      if (!rendererStr) {
        const parts = [info.description, info.device, info.architecture]
          .filter((s): s is string => typeof s === 'string' && s.trim().length > 0)
          .map((s) => s.trim());
        if (parts.length > 0) {
          rendererStr = parts.join(' ');
        }
      }
    };

    if (this.isWebGPURenderer) {
      const backend = (
        this.renderer as unknown as {
          backend?: {
            isWebGPUBackend?: boolean;
            gl?: WebGL2RenderingContext;
            device?: {
              adapterInfo?: WebGPUAdapterInfoLike;
            };
            adapter?: WebGPUAdapterLike;
          };
        }
      ).backend;

      // Three.js r187 WebGPUBackend stores `this.device` (not `this.adapter`); read `device.adapterInfo` first.
      applyAdapterInfo(backend?.device?.adapterInfo);
      if (backend?.adapter) {
        applyAdapterInfo(backend.adapter.info, backend.adapter.isFallbackAdapter);
      }

      if (backend?.isWebGPUBackend && (!rendererStr || !hasFallbackFlag) && typeof navigator !== 'undefined') {
        const navGpu = (
          navigator as Navigator & {
            gpu?: {
              requestAdapter?: (options?: {
                powerPreference?: 'low-power' | 'high-performance';
              }) => Promise<WebGPUAdapterLike | null>;
            };
          }
        ).gpu;
        if (navGpu && typeof navGpu.requestAdapter === 'function') {
          try {
            const adapter = await navGpu.requestAdapter({ powerPreference: 'high-performance' });
            if (adapter) {
              const info =
                adapter.info ??
                (typeof adapter.requestAdapterInfo === 'function'
                  ? await adapter.requestAdapterInfo().catch(() => undefined)
                  : undefined);
              applyAdapterInfo(info, adapter.isFallbackAdapter);
            }
          } catch {
            // Ignore restricted or rejected WebGPU adapter queries
          }
        }
      }

      if (!rendererStr && backend?.gl) {
        readGlStrings(backend.gl);
      }
    } else {
      const glRenderer = this.renderer as THREE.WebGLRenderer;
      readGlStrings(glRenderer.getContext());
    }

    return classifyGpuRenderer(rendererStr || this.backendName, vendorStr || 'Unknown', this.isMobileDevice, isFallbackAdapter);
  }

  public async init(): Promise<void> {
    const params = new URLSearchParams(window.location.search);
    const fastRec = params.get('hdRec') === '1' || params.get('fastRec') === '1';
    const hdCapture = params.get('hdCapture') === '1';
    const forceWebGpu = params.get('webgpu') === '1';
    this.fastRecActive = fastRec;

    // WebGPURenderer (three/webgpu) on desktop with automatic WebGL2 fallback.
    // Mobile defaults directly to native THREE.WebGLRenderer (WebGL2, highp) for zero Dawn swapchain stalls.
    let mobileNativeFallback = false;
    try {
      if (fastRec || hdCapture) throw new Error('hdCapture-webgl2');
      if (this.isMobileDevice && !forceWebGpu) {
        mobileNativeFallback = true;
        throw new Error('mobile-native-webgl2');
      }
      const gpuRenderer = new WebGPURenderer({
        antialias: this.preset.msaaSamples > 0,
        alpha: false,
        powerPreference: this.preset.powerPreference
      });
      await gpuRenderer.init();
      this.renderer = gpuRenderer;
      this.isWebGPURenderer = true;

      // Detect whether active backend is WebGPU or WebGL2 fallback
      const backend = (
        gpuRenderer as unknown as {
          backend?: {
            isWebGPUBackend?: boolean;
            gl?: WebGL2RenderingContext;
          };
        }
      ).backend;
      this.backendName = backend?.isWebGPUBackend ? 'WebGPU' : 'WebGL2 (Auto-Fallback)';

      const gpuSamples = typeof gpuRenderer.samples === 'number' ? gpuRenderer.samples : 0;
      const liveGlAA = backend?.gl?.getContextAttributes?.()?.antialias;
      this.activeAntialias = backend?.isWebGPUBackend
        ? gpuSamples > 0
        : gpuRenderer.needsFrameBufferTarget
          ? gpuSamples > 0
          : Boolean(liveGlAA ?? gpuSamples > 0);

      const gpuMaxAniso = typeof gpuRenderer.getMaxAnisotropy === 'function' ? gpuRenderer.getMaxAnisotropy() : 1;
      this.hwMaxAnisotropy = Math.min(16, Math.max(1, Math.floor(gpuMaxAniso) || 1));
      this.pmremGenerator = new WebGPUPMREMGenerator(gpuRenderer);

      // Material-first opaque sort avoids WebGPU pipeline/material rebind thrashing (~100x reduction)
      gpuRenderer.setOpaqueSort((a, b) => {
        const matA = (a.material as THREE.Material | undefined)?.id ?? 0;
        const matB = (b.material as THREE.Material | undefined)?.id ?? 0;
        if (matA !== matB) return matA - matB;
        return (a.z ?? 0) - (b.z ?? 0);
      });
    } catch (err) {
      if (!fastRec && !hdCapture && !mobileNativeFallback) {
        console.warn('[RendererManager] WebGPURenderer unavailable, falling back to WebGL2Renderer:', err);
      }
      const canvas = document.createElement('canvas');
      const useAntialias = !fastRec && !this.isMobileDevice && this.preset.msaaSamples > 0;
      const glContextAttrs: WebGLContextAttributes = {
        alpha: false,
        depth: true,
        stencil: false,
        antialias: useAntialias,
        premultipliedAlpha: false,
        preserveDrawingBuffer: false,
        powerPreference: this.preset.powerPreference
      };
      const glContext = canvas.getContext('webgl2', glContextAttrs);
      const glRenderer = new THREE.WebGLRenderer({
        canvas,
        ...(glContext ? { context: glContext } : {}),
        antialias: useAntialias,
        alpha: false,
        depth: true,
        stencil: false,
        precision: 'highp',
        powerPreference: this.preset.powerPreference
      });
      glRenderer.setOpaqueSort((a, b) => {
        const matA = a.material?.id ?? 0;
        const matB = b.material?.id ?? 0;
        if (matA !== matB) return matA - matB;
        return a.z - b.z;
      });
      this.renderer = glRenderer;
      this.isWebGPURenderer = false;
      this.activeAntialias = Boolean(glRenderer.getContext()?.getContextAttributes?.()?.antialias ?? useAntialias);
      this.glHalfFloatSupported =
        glRenderer.extensions.has('EXT_color_buffer_float') ||
        glRenderer.extensions.has('EXT_color_buffer_half_float');
      this.hwMaxAnisotropy = Math.min(16, Math.max(1, Math.floor(glRenderer.capabilities?.getMaxAnisotropy?.() ?? 1) || 1));
      this.pmremGenerator = new THREE.PMREMGenerator(glRenderer);
      this.backendName = 'WebGL2';
    }

    // Live GPU probe (zero extra GL contexts) -> resolve initial tier cleanly (?quality= > storage > auto-detect)
    this.gpuInfo = await this.probeLiveGpuInfo();
    this.isSoftwareRasterizer = this.gpuInfo.isSoftwareRasterizer;
    const resolvedInit = resolveInitialQualityTier(this.gpuInfo);
    const chosenTier =
      resolvedInit.source === 'url'
        ? resolvedInit.tier
        : this.explicitInitialPreset
          ? this.explicitInitialPreset
          : resolvedInit.tier;
    this.preset = getThermalPreset(chosenTier, this.isMobileDevice);
    this.activeFarPlane = this.preset.farPlaneOpenWorld;

    this.atmosphere.setUseNodeMaterials(this.isWebGPURenderer);

    // Manual per-frame info reset so drawCalls/triangles stay exact on external rAF & synchronous frames
    if (this.renderer.info) {
      this.renderer.info.autoReset = false;
    }

    // Realistic PBR, ACES Filmic tone mapping & grounded shadows across ALL 4 tiers
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = fastRec ? THREE.BasicShadowMap : THREE.PCFShadowMap;
    this.syncStaticShadowCacheMode();
    const clampedShadowSize = this.resolveShadowMapSize(this.preset);
    this.sunLight.shadow.mapSize.set(clampedShadowSize, clampedShadowSize);
    this.applyShadowFrustum(this.preset);
    this.sunLight.position.copy(this._sunOffset);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = ATMOSPHERE_LIGHTING.day.exposure;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.applyFogAndExposure();

    this.dynamicScale = 1.0;
    this.applyPixelRatio();
    const initW = this.container.clientWidth || window.innerWidth;
    const initH = this.container.clientHeight || window.innerHeight;
    this.lastCanvasWidth = initW;
    this.lastCanvasHeight = initH;
    this.renderer.setSize(initW, initH);

    const dom = this.renderer.domElement;
    dom.style.display = 'block';
    dom.style.width = '100%';
    dom.style.height = '100%';
    dom.style.touchAction = 'none';
    this.container.innerHTML = '';
    this.container.appendChild(dom);
  }

  public getActivePreset(): ThermalPreset {
    return this.preset;
  }

  public isUsingNodeMaterials(): boolean {
    return this.isWebGPURenderer;
  }

  public isNightMode(): boolean {
    return this.nightMode;
  }

  private getEffectiveBaseSunIntensity(): number {
    const cfg = this.nightMode ? ATMOSPHERE_LIGHTING.night : ATMOSPHERE_LIGHTING.day;
    if (this.deployShowcaseBoost && !this.isMobileDevice) {
      return this.nightMode ? 2.95 : 3.45;
    }
    const baseSun = this.fastRecActive ? cfg.sunIntensityFastRec : cfg.sunIntensity;
    if (!this.deployShowcaseBoost) return baseSun;
    return baseSun * (this.nightMode ? 1.38 : 1.18);
  }

  private applyLightingRig(): void {
    const cfg = this.nightMode ? ATMOSPHERE_LIGHTING.night : ATMOSPHERE_LIGHTING.day;
    const isStudio = this.deployShowcaseBoost && !this.isMobileDevice;
    const effSun = this.getEffectiveBaseSunIntensity();

    this.sunLight.intensity = effSun;
    this.sunLight.color.setHex(isStudio ? (this.nightMode ? 0xc0d9ff : 0xfff4e4) : cfg.sunColor);

    this.hemiLight.color.setHex(cfg.hemiSky);
    this.hemiLight.groundColor.setHex(cfg.hemiGround);
    const baseHemi = isStudio
      ? (this.nightMode ? 0.64 : 0.62)
      : (this.fastRecActive ? cfg.hemiIntensityFastRec : cfg.hemiIntensity);
    this.hemiLight.intensity = this.isMobileDevice ? baseHemi + cfg.bounceIntensity * 0.62 : baseHemi;

    this.bounceFill.color.setHex(isStudio ? (this.nightMode ? 0xa6cbff : 0xc6ddf7) : cfg.bounceColor);
    this.bounceFill.intensity = isStudio ? (this.nightMode ? 0.96 : 1.12) : cfg.bounceIntensity;
    this.bounceFill.visible = !this.isMobileDevice;

    this._sunOffset.copy(isStudio ? this._showcaseSunOffset : this._combatSunOffset);
    this._rimOffset.copy(isStudio ? this._showcaseRimOffset : this._combatRimOffset);
    this.recomputeLightBasis();
    this.atmosphere.setBaseSunIntensity(effSun);
  }

  /**
   * Tightens the single shadow-casting DirectionalLight frustum to ±4.5m (~2.2mm/texel at 4096px)
   * during Deploy & PoseLab showcase, and restores the full combat frustum on exit.
   */
  public setShowcaseShadowMode(active: boolean, target?: THREE.Vector3): void {
    const effActive = active && !this.isMobileDevice;
    if (!this.isMobileDevice && this.deployShowcaseBoost !== effActive) {
      this.deployShowcaseBoost = effActive;
      this.applyLightingRig();
    }
    const targetToUse = target ?? (this._hasLastSunTargetPos ? this._lastSunTargetPos : this.sunLight.target.position);
    if (this.showcaseShadowMode === effActive) {
      this.updateSunTarget(targetToUse);
      return;
    }
    this.showcaseShadowMode = effActive;
    this.applyShadowFrustum(this.preset);
    this.syncStaticShadowCacheMode();
    this.markShadowDirty();
    this.updateSunTarget(targetToUse);
  }

  /**
   * Switches between combat directional lighting and flattering 3-point studio portrait tuning
   * during Deploy / PoseLab using the EXACT same 3 lights (zero shader permutation recompiles!).
   */
  public setDeployShowcaseBoost(active: boolean): void {
    if (this.deployShowcaseBoost === active) return;
    this.deployShowcaseBoost = active;
    this.applyLightingRig();
    if (!this.isMobileDevice) {
      this.setShowcaseShadowMode(active);
    } else {
      this.updateSunTarget(this._hasLastSunTargetPos ? this._lastSunTargetPos : this.sunLight.target.position);
    }
  }

  public setNightMode(nightMode: boolean): void {
    this.nightMode = nightMode;
    const cfg = nightMode ? ATMOSPHERE_LIGHTING.night : ATMOSPHERE_LIGHTING.day;
    const effSun = this.getEffectiveBaseSunIntensity();

    this.atmosphere.setNightMode(nightMode, effSun);

    // Keep SkyDome as the visible sky (NEVER put tourist buildings as scene.background!)
    if (this.scene.background instanceof THREE.Color) {
      this.scene.background.setHex(cfg.bgHex);
    } else {
      this.scene.background = new THREE.Color(cfg.bgHex);
    }

    this.applyLightingRig();
    this.scene.environmentIntensity = cfg.envIntensity;
    this.applyFogAndExposure();
  }

  private applyFogAndExposure(): void {
    const cfg = this.nightMode ? ATMOSPHERE_LIGHTING.night : ATMOSPHERE_LIGHTING.day;
    if (this.scene.fog instanceof THREE.FogExp2) {
      if (this.nvgMode) {
        this.scene.fog.color.setHex(ATMOSPHERE_LIGHTING.nvg.fogHex);
        this.scene.fog.density = this.nightMode
          ? ATMOSPHERE_LIGHTING.nvg.fogDensityNight
          : ATMOSPHERE_LIGHTING.nvg.fogDensityDay;
      } else {
        this.scene.fog.color.setHex(cfg.fogHex);
        this.scene.fog.density = this.nightMode ? this.preset.fogDensityNight : this.preset.fogDensityDay;
      }
    }
    if (this.renderer) {
      this.renderer.toneMappingExposure = this.nvgMode ? ATMOSPHERE_LIGHTING.nvg.exposure : cfg.exposure;
    }
  }

  private disposeEnvironmentTextures(): void {
    if (this.currentEnvRT) {
      this.currentEnvRT.dispose();
      this.currentEnvRT = null;
    }
    if (this.currentEnvTex) {
      this.currentEnvTex.dispose();
      this.currentEnvTex = null;
    }
    this.currentEnvUrl = '';
    this.currentEnvNightMode = false;
  }

  /**
   * Resolves the tier-appropriate HDRI asset path:
   * - Desktop High/Ultra (`hdriTier === '4k'`): 4K Poly Haven CC0 HDRI
   * - Low/Medium/Mobile (`hdriTier === '1k'`): 1K HDRI
   */
  private static dayHalfLuts: [Uint16Array, Uint16Array, Uint16Array] | null = null;
  private static nightHalfLuts: [Uint16Array, Uint16Array, Uint16Array] | null = null;

  private static getHalfFloatScrubLuts(nightMode: boolean): [Uint16Array, Uint16Array, Uint16Array] {
    if (!nightMode && RendererManager.dayHalfLuts) return RendererManager.dayHalfLuts;
    if (nightMode && RendererManager.nightHalfLuts) return RendererManager.nightHalfLuts;
    const maxLum = nightMode ? 4.5 : 10.0;
    const rScale = nightMode ? 0.38 : 1.0;
    const gScale = nightMode ? 0.64 : 1.0;
    const bScale = nightMode ? 1.18 : 1.0;
    const lutR = new Uint16Array(65536);
    const lutG = nightMode ? new Uint16Array(65536) : lutR;
    const lutB = nightMode ? new Uint16Array(65536) : lutR;
    for (let h = 0; h < 65536; h++) {
      let v = THREE.DataUtils.fromHalfFloat(h);
      if (!Number.isFinite(v) || v < 0) v = 0;
      lutR[h] = THREE.DataUtils.toHalfFloat(Math.min(maxLum, v * rScale));
      if (nightMode) {
        lutG[h] = THREE.DataUtils.toHalfFloat(Math.min(maxLum, v * gScale));
        lutB[h] = THREE.DataUtils.toHalfFloat(Math.min(maxLum, v * bScale));
      }
    }
    const tuple: [Uint16Array, Uint16Array, Uint16Array] = [lutR, lutG, lutB];
    if (nightMode) RendererManager.nightHalfLuts = tuple;
    else RendererManager.dayHalfLuts = tuple;
    return tuple;
  }

  public resolveHdriUrl(isNight: boolean, resolveUrl?: (relativePath: string) => string): string {
    const use4k = !this.isMobileDevice && this.preset.hdriTier === '4k';
    const relPath = use4k
      ? isNight
        ? 'assets/hdri/st_peters_square_night_4k.hdr'
        : 'assets/hdri/overcast_industrial_courtyard_4k.hdr'
      : isNight
        ? 'assets/hdri/storm_night_1k.hdr'
        : 'assets/hdri/storm_overcast_1k.hdr';
    return resolveUrl ? resolveUrl(relPath) : `./${relPath}`;
  }

  public async loadEnvironmentHDRI(url: string, nightMode = false): Promise<void> {
    this.setNightMode(nightMode);

    // Deduplicate identical HDRI + lighting mode reloads (e.g., switching High <-> Ultra or Low <-> Medium).
    // Increment envLoadSeq before returning so any earlier in-flight fetch is invalidated and cannot overwrite active IBL.
    if (url === this.currentEnvUrl && nightMode === this.currentEnvNightMode && this.scene.environment) {
      this.envLoadSeq++;
      return;
    }

    const loadSeq = ++this.envLoadSeq;

    try {
      const loader = new HDRLoader();
      const hdr = await loader.loadAsync(url);
      if (loadSeq !== this.envLoadSeq || this.disposed) {
        hdr.dispose();
        return;
      }

      // Clamp extreme HDRI fireflies BEFORE PMREM convolution for both 1K and 4K HDRIs so HalfFloatType
      // cubemaps never overflow to Inf/NaN on Android GPUs and HDR bloom stays clean on sky/walls/skin.
      const imgData = hdr.image?.data as Float32Array | Uint16Array | undefined;
      if (imgData && imgData.length >= 4) {
        const isHalf = hdr.type === THREE.HalfFloatType || imgData instanceof Uint16Array;
        const maxLum = nightMode ? 4.5 : 10.0;
        const rScale = nightMode ? 0.38 : 1.0;
        const gScale = nightMode ? 0.64 : 1.0;
        const bScale = nightMode ? 1.18 : 1.0;
        if (isHalf) {
          const luts = RendererManager.getHalfFloatScrubLuts(nightMode);
          const lutR = luts[0];
          const lutG = luts[1];
          const lutB = luts[2];
          const u16 = imgData as Uint16Array;
          for (let i = 0; i < u16.length; i += 4) {
            u16[i] = lutR[u16[i]];
            u16[i + 1] = lutG[u16[i + 1]];
            u16[i + 2] = lutB[u16[i + 2]];
          }
        } else {
          const f32 = imgData as Float32Array;
          for (let i = 0; i < f32.length; i += 4) {
            let r = f32[i];
            let g = f32[i + 1];
            let b = f32[i + 2];
            if (!Number.isFinite(r) || r < 0) r = 0;
            if (!Number.isFinite(g) || g < 0) g = 0;
            if (!Number.isFinite(b) || b < 0) b = 0;
            f32[i] = Math.min(maxLum, r * rScale);
            f32[i + 1] = Math.min(maxLum, g * gScale);
            f32[i + 2] = Math.min(maxLum, b * bScale);
          }
        }
        hdr.needsUpdate = true;
      }

      hdr.mapping = THREE.EquirectangularReflectionMapping;

      this.disposeEnvironmentTextures();

      // Use PMREM-prefiltered HDRI strictly for physically based metallic & wet-asphalt reflections!
      if (this.pmremGenerator) {
        try {
          const envRT = this.pmremGenerator.fromEquirectangular(hdr);
          hdr.dispose();
          this.currentEnvRT = envRT;
          this.scene.environment = envRT.texture;
        } catch (pmremErr) {
          console.warn('[RendererManager] PMREM generation failed, using equirectangular HDRI:', pmremErr);
          this.currentEnvTex = hdr;
          this.scene.environment = hdr;
        }
      } else {
        this.currentEnvTex = hdr;
        this.scene.environment = hdr;
      }

      this.currentEnvUrl = url;
      this.currentEnvNightMode = nightMode;

      const cfg = this.nightMode ? ATMOSPHERE_LIGHTING.night : ATMOSPHERE_LIGHTING.day;
      this.scene.environmentIntensity = cfg.envIntensity;
    } catch (err) {
      console.warn('[RendererManager] HDRI load failed, keeping procedural lighting:', err);
    }
  }

  public setNightVision(enabled: boolean): void {
    this.nvgMode = enabled;
    this.applyFogAndExposure();
  }

  public isNightVision(): boolean {
    return this.nvgMode;
  }

  private shouldEnablePostFx(): boolean {
    return Boolean(
      this.renderer &&
        !this.disposed &&
        !this.isMobileDevice &&
        !this.fastRecActive &&
        this.preset.postFxEnabled &&
        this.preset.bloomStrength > 0.001
    );
  }

  /**
   * Explicitly disposes every WebGPU post-processing node/pipeline and every WebGL2 EffectComposer pass/RT
   * so repeated live tier switches (`low <-> ultra`) leave zero leaked GPU render targets or shaders.
   */
  public disposePostProcessing(): void {
    if (this.webgpuScenePass) {
      this.webgpuScenePass.dispose();
      this.webgpuScenePass = null;
    }
    if (this.webgpuBloomPass) {
      this.webgpuBloomPass.dispose();
      this.webgpuBloomPass = null;
    }
    if (this.renderPipeline) {
      this.renderPipeline.dispose();
      this.renderPipeline = null;
    }

    if (this.glRenderPass) {
      this.glRenderPass.dispose();
      this.glRenderPass = null;
    }
    if (this.glBloomPass) {
      this.glBloomPass.dispose();
      this.glBloomPass = null;
    }
    if (this.glOutputPass) {
      this.glOutputPass.dispose();
      this.glOutputPass = null;
    }
    if (this.glComposer) {
      this.glComposer.dispose();
      this.glComposer = null;
    }

    this.lastComposerW = 0;
    this.lastComposerH = 0;
    this.lastComposerDpr = 0;
    this.postFxSamples = 0;
    this.postFxActive = false;
  }

  private syncComposerSize(): void {
    if (!this.glComposer || !this.renderer || this.isWebGPURenderer) return;
    const w = Math.max(1, this.lastCanvasWidth || this.container.clientWidth || window.innerWidth);
    const h = Math.max(1, this.lastCanvasHeight || this.container.clientHeight || window.innerHeight);
    const dpr = this.renderer.getPixelRatio();
    const sizeChanged = w !== this.lastComposerW || h !== this.lastComposerH;
    const dprChanged = Math.abs(dpr - this.lastComposerDpr) > 0.005;
    if (!sizeChanged && !dprChanged) return;

    this.lastComposerW = w;
    this.lastComposerH = h;
    this.lastComposerDpr = dpr;
    if (sizeChanged) {
      this.glComposer.setSize(w, h);
    }
    if (dprChanged) {
      this.glComposer.setPixelRatio(dpr);
    }
  }

  private syncPostProcessingForCamera(camera: THREE.Camera): void {
    if (!this.shouldEnablePostFx()) {
      if (this.postFxActive || this.renderPipeline || this.glComposer) {
        this.disposePostProcessing();
      }
      return;
    }

    if (this.isWebGPURenderer) {
      const gpuBackend = (
        this.renderer as unknown as {
          backend?: { compatibilityMode?: boolean };
        }
      ).backend;
      const targetSamples = gpuBackend?.compatibilityMode ? 0 : this.preset.msaaSamples;
      if (this.renderPipeline && this.webgpuScenePass && this.webgpuBloomPass) {
        if ((this.webgpuScenePass.options?.samples ?? 0) !== targetSamples) {
          this.disposePostProcessing();
        } else {
          if (this.webgpuScenePass.camera !== camera) {
            this.webgpuScenePass.camera = camera;
          }
          this.webgpuBloomPass.strength.value = this.preset.bloomStrength;
          this.webgpuBloomPass.radius.value = this.preset.bloomRadius;
          this.webgpuBloomPass.threshold.value = this.preset.bloomThreshold;
          this.postFxSamples = targetSamples;
          this.postFxActive = true;
          return;
        }
      }
      try {
        const gpuRenderer = this.renderer as WebGPURenderer;
        // Pass explicit `samples` so live `low -> high/ultra` switches enable WebGPU MSAA even when booted in low.
        const scenePass = pass(this.scene, camera, { samples: targetSamples });
        const scenePassColor = scenePass.getTextureNode('output');
        const bloomPass = bloom(
          scenePassColor,
          this.preset.bloomStrength,
          this.preset.bloomRadius,
          this.preset.bloomThreshold
        );
        const pipeline = new RenderPipeline(gpuRenderer, add(scenePassColor, bloomPass));
        this.webgpuScenePass = scenePass;
        this.webgpuBloomPass = bloomPass;
        this.renderPipeline = pipeline;
        this.postFxSamples = targetSamples;
        this.postFxActive = true;
      } catch (err) {
        console.warn('[RendererManager] WebGPU RenderPipeline bloom setup failed, using direct render:', err);
        this.disposePostProcessing();
      }
      return;
    }

    // WebGL2 EffectComposer path: gated on EXT_color_buffer_float || EXT_color_buffer_half_float
    if (!this.glHalfFloatSupported) {
      if (this.postFxActive || this.glComposer) {
        this.disposePostProcessing();
      }
      return;
    }

    const glRenderer = this.renderer as THREE.WebGLRenderer;
    const maxSamples = glRenderer.capabilities.maxSamples || 0;
    const samples = Math.min(this.preset.msaaSamples, maxSamples);

    if (this.glComposer && this.glRenderPass && this.glBloomPass) {
      if (this.postFxSamples !== samples) {
        this.disposePostProcessing();
      } else {
        if (this.glRenderPass.camera !== camera) {
          this.glRenderPass.camera = camera;
        }
        this.glBloomPass.threshold = this.preset.bloomThreshold;
        this.glBloomPass.strength = this.preset.bloomStrength;
        this.glBloomPass.radius = this.preset.bloomRadius;
        this.postFxActive = true;
        return;
      }
    }

    try {
      const w = Math.max(1, this.lastCanvasWidth || this.container.clientWidth || window.innerWidth);
      const h = Math.max(1, this.lastCanvasHeight || this.container.clientHeight || window.innerHeight);
      const dpr = glRenderer.getPixelRatio();

      // Pass logical (w, h) so EffectComposer stores logical _width/_height and scales cleanly once in setSize()
      const rt = new THREE.WebGLRenderTarget(w, h, {
        type: THREE.HalfFloatType,
        samples
      });
      const composer = new EffectComposer(glRenderer, rt);
      const renderPass = new RenderPass(this.scene, camera);
      this._bloomRes.set(w, h);
      const bloomPass = new UnrealBloomPass(
        this._bloomRes,
        this.preset.bloomStrength,
        this.preset.bloomRadius,
        this.preset.bloomThreshold
      );
      const outputPass = new OutputPass();
      composer.addPass(renderPass);
      composer.addPass(bloomPass);
      composer.addPass(outputPass);
      composer.setSize(w, h);

      this.glComposer = composer;
      this.glRenderPass = renderPass;
      this.glBloomPass = bloomPass;
      this.glOutputPass = outputPass;
      this.lastComposerW = w;
      this.lastComposerH = h;
      this.lastComposerDpr = dpr;
      this.postFxSamples = samples;
      this.postFxActive = true;
    } catch (err) {
      console.warn('[RendererManager] WebGL2 EffectComposer bloom setup failed, using direct render:', err);
      this.disposePostProcessing();
    }
  }

  public getGpuInfo(): GpuDetectionInfo {
    return this.gpuInfo;
  }

  public setActiveFarPlane(farPlaneM: number): void {
    if (Number.isFinite(farPlaneM) && farPlaneM > 0) {
      this.activeFarPlane = farPlaneM;
    }
  }

  public setPreset(id?: ThermalPresetId | string, options?: SetPresetOptions): void {
    const prevFpsCap = this.preset?.fpsCap;
    const prevShadowSize = this.sunLight.shadow.mapSize.x;
    const nextPreset = getThermalPreset(id, this.isMobileDevice);
    const keepPrevFps = options?.preserveFpsCap === true || options?.resetFpsToTierDefault === false;
    const resolvedFps =
      keepPrevFps && prevFpsCap !== undefined
        ? normalizeFpsCap(prevFpsCap, this.isMobileDevice)
        : nextPreset.fpsCap;

    this.preset = {
      ...nextPreset,
      shadowsEnabled: true,
      fpsCap: resolvedFps,
      targetFps: resolvedFps
    };

    if (options?.persist === true) {
      saveQualityTierPreference(this.preset.id);
    }

    this.dynamicScale = 1.0;
    this.dynScaleTimer = 0;
    this.frameCreditMs = 0;
    this.vsyncTickCount = 0;
    this.applyPixelRatio();

    // Grounded shadows remain active across ALL 4 tiers; apply per-tier static shadow cache & frustum scaling
    this.sunLight.castShadow = true;
    if (this.renderer) {
      this.renderer.shadowMap.enabled = true;
    }
    this.syncStaticShadowCacheMode();
    this.lastShadowTargetX = Number.NaN;
    this.lastShadowTargetZ = Number.NaN;

    const shadowSize = this.resolveShadowMapSize(this.preset);
    this.sunLight.shadow.mapSize.set(shadowSize, shadowSize);
    this.applyShadowFrustum(this.preset);
    // WebGL2 WebGLShadowMap recreates `shadow.map` cleanly when nulled; Three.js r187 WebGPU ShadowNode owns
    // `shadowMap` and resizes it in-place in `renderShadow()`, so nulling `shadow.map` on WebGPU detaches it.
    if (!this.isWebGPURenderer && this.sunLight.shadow.map && prevShadowSize !== shadowSize) {
      this.sunLight.shadow.map.dispose();
      this.sunLight.shadow.map = null;
    } else if (this.isWebGPURenderer && prevShadowSize !== shadowSize) {
      this.sunLight.shadow.needsUpdate = true;
    }
    if (this._hasLastSunTargetPos) {
      this.updateSunTarget(this._lastSunTargetPos);
    }

    this.applyLightingRig();
    this.applyFogAndExposure();

    if (!this.shouldEnablePostFx()) {
      this.disposePostProcessing();
    } else if (this.lastActiveCamera) {
      this.syncPostProcessingForCamera(this.lastActiveCamera);
      this.syncComposerSize();
    }

    this.onPresetChange?.(this.preset);
  }

  /**
   * Marks static-cached architectural shadows dirty (mobile & desktop Low tier) so arena mounts,
   * preset switches, or destructible collapses trigger a clean 1-frame shadow rebake on the next render.
   */
  public markShadowDirty(): void {
    this.lastShadowTargetX = Number.NaN;
    this.lastShadowTargetZ = Number.NaN;
    if (this.renderer && this.preset.shadowsEnabled) {
      this.sunLight.shadow.needsUpdate = true;
      if (!this.isWebGPURenderer) {
        const sm = this.renderer.shadowMap as { needsUpdate?: boolean };
        if (typeof sm.needsUpdate === 'boolean') {
          sm.needsUpdate = true;
        }
      }
    }
  }

  /**
   * Returns true if the next `render()` call will execute a shadow map pass
   * (always true on live shadow tiers; true on static-cached tiers ONLY on rebake frames).
   */
  public isShadowUpdatePending(): boolean {
    if (!this.renderer || !this.preset.shadowsEnabled || !this.sunLight.castShadow) {
      return false;
    }
    if (this.isWebGPURenderer) {
      return Boolean(this.sunLight.shadow.autoUpdate || this.sunLight.shadow.needsUpdate);
    }
    const sm = this.renderer.shadowMap as { enabled?: boolean; autoUpdate?: boolean; needsUpdate?: boolean };
    return Boolean(sm.enabled && (sm.autoUpdate || sm.needsUpdate));
  }

  public setFpsCap(fps: FpsCapOption | number): void {
    const normalized = normalizeFpsCap(fps, this.isMobileDevice);
    this.preset = { ...this.preset, fpsCap: normalized, targetFps: normalized };
    this.frameCreditMs = 0;
    this.vsyncTickCount = 0;
  }

  public onResize(): boolean {
    const w = this.container.clientWidth || window.innerWidth;
    const h = this.container.clientHeight || window.innerHeight;
    const prevDpr = this.renderer.getPixelRatio();
    this.applyPixelRatio();
    const dprChanged = Math.abs(this.renderer.getPixelRatio() - prevDpr) > 0.005;
    if (w === this.lastCanvasWidth && h === this.lastCanvasHeight && !dprChanged) {
      return false;
    }
    this.lastCanvasWidth = w;
    this.lastCanvasHeight = h;
    this.renderer.setSize(w, h, false);
    this.syncComposerSize();
    return true;
  }

  /**
   * Pre-compiles scene PBR, SkinnedMesh, InstancedMesh, and shadow GLSL shaders ONCE on arena mount
   * so the first combat frame, first shots, flare throws, and flashlight toggles trigger 0 shader compiles.
   * Temporarily reveals any idle VFX/beam objects passed in `extraObjects` during `compile()` and restores them immediately.
   */
  public prewarmShaders(camera: THREE.Camera, extraObjects?: readonly THREE.Object3D[]): void {
    if (!this.renderer || this.disposed) return;
    const prevVis: boolean[] | null = extraObjects && extraObjects.length > 0 ? new Array(extraObjects.length) : null;
    try {
      if (extraObjects && prevVis) {
        for (let i = 0; i < extraObjects.length; i++) {
          prevVis[i] = extraObjects[i].visible;
          extraObjects[i].visible = true;
        }
      }
      const r = this.renderer as unknown as {
        compile?: (scene: THREE.Scene, camera: THREE.Camera) => void;
      };
      if (typeof r.compile === 'function' && !this.isWebGPURenderer) {
        r.compile(this.scene, camera);
      }
    } catch {
      // Safe fallback if driver defers compilation
    } finally {
      if (extraObjects && prevVis) {
        for (let i = 0; i < extraObjects.length; i++) {
          extraObjects[i].visible = prevVis[i];
        }
      }
    }
  }

  public updateSunTarget(playerPos: THREE.Vector3): void {
    if (playerPos !== this._lastSunTargetPos && playerPos !== this.sunLight.target.position) {
      this._lastSunTargetPos.copy(playerPos);
      this._hasLastSunTargetPos = true;
    }
    if (!this.sunLight.castShadow) {
      this.sunLight.target.position.set(playerPos.x, 0, playerPos.z);
      this.sunLight.position.set(
        playerPos.x + this._sunOffset.x,
        this._sunOffset.y,
        playerPos.z + this._sunOffset.z
      );
      this.bounceFill.position.set(
        playerPos.x + this._rimOffset.x,
        this._rimOffset.y,
        playerPos.z + this._rimOffset.z
      );
      this.sunLight.target.updateMatrixWorld();
      return;
    }

    const px = playerPos.x;
    const py = this.showcaseShadowMode ? playerPos.y + 0.9 : 0;
    const pz = playerPos.z;

    // Static-cached architectural shadows (mobile & desktop Low tier): only shift & rebake the shadow frustum
    // on initial mount / markShadowDirty() or once the player travels > shadowRebakeMoveDistM from last baked center.
    if (this.isStaticShadowCacheActive() && Boolean(this.renderer)) {
      const dx = px - this.lastShadowTargetX;
      const dz = pz - this.lastShadowTargetZ;
      const rebakeDist = Math.max(4, this.preset.shadowRebakeMoveDistM || 12.5);
      if (Number.isFinite(dx) && dx * dx + dz * dz <= rebakeDist * rebakeDist) {
        return;
      }
      this.lastShadowTargetX = px;
      this.lastShadowTargetZ = pz;
      this.sunLight.shadow.needsUpdate = true;
      if (!this.isWebGPURenderer) {
        const sm = this.renderer.shadowMap as { needsUpdate?: boolean };
        if (typeof sm.needsUpdate === 'boolean') {
          sm.needsUpdate = true;
        }
      }
    }

    // Snap shadow camera target to exact shadow-map texel grid in light-camera space to eliminate shimmering & popping
    const shadowFrustumHalf = (this.sunLight.shadow.camera.right - this.sunLight.shadow.camera.left) * 0.5;
    const shadowMapSize = Math.max(1, this.sunLight.shadow.mapSize.x);
    const texelSize = (shadowFrustumHalf * 2) / shadowMapSize;

    const u = px * this._lightRight.x + py * this._lightRight.y + pz * this._lightRight.z;
    const v = px * this._lightUp.x + py * this._lightUp.y + pz * this._lightUp.z;
    const w = px * this._lightFwd.x + py * this._lightFwd.y + pz * this._lightFwd.z;

    const snappedU = Math.round(u / texelSize) * texelSize;
    const snappedV = Math.round(v / texelSize) * texelSize;

    const tx = this._lightRight.x * snappedU + this._lightUp.x * snappedV + this._lightFwd.x * w;
    const ty = this._lightRight.y * snappedU + this._lightUp.y * snappedV + this._lightFwd.y * w;
    const tz = this._lightRight.z * snappedU + this._lightUp.z * snappedV + this._lightFwd.z * w;

    this.sunLight.target.position.set(tx, ty, tz);
    this.sunLight.position.set(tx + this._sunOffset.x, ty + this._sunOffset.y, tz + this._sunOffset.z);
    this.bounceFill.position.set(tx + this._rimOffset.x, ty + this._rimOffset.y, tz + this._rimOffset.z);
    this.sunLight.target.updateMatrixWorld();
  }

  /**
   * Display-refresh-aware vsync frame pacer (honors 45/60/120/240 FPS caps cleanly across 60Hz, 90Hz, 120Hz, 144Hz, 240Hz!).
   * - Native display at or slower than cap (e.g. 60Hz with 60/120/240 cap): 0 dropped frames (pass-through).
   * - 120Hz/144Hz display + 60 FPS cap: exact integer divisor (2) with zero cadence jitter.
   * - 90Hz display + 60 FPS cap OR 60Hz + 45 FPS cap: fractional phase accumulator -> accurate throttling.
   */
  public shouldRenderFrame(nowMs: number): boolean {
    if (this.lastRafMs <= 0 || nowMs <= this.lastRafMs) {
      this.lastRafMs = nowMs;
      this.vsyncTickCount = 0;
      this.frameCreditMs = 0;
      return true;
    }
    const rawDt = nowMs - this.lastRafMs;
    this.lastRafMs = nowMs;

    // Ignore tab-pause / huge stalls when tracking native display refresh cadence
    if (rawDt >= 3.0 && rawDt <= 36.0) {
      this.rawRafIntervalMs = this.rawRafIntervalMs * 0.85 + rawDt * 0.15;
    } else if (rawDt > 120.0) {
      this.frameCreditMs = 0;
      this.vsyncTickCount = 0;
      return true;
    }

    const cap = Math.max(24, this.preset.fpsCap);
    const targetInterval = 1000 / cap;

    // Native refresh is already at or slower than cap (e.g. 60Hz panel with 60/120/240 cap -> pass through)
    if (this.rawRafIntervalMs >= targetInterval - 1.6) {
      return true;
    }

    // Near-integer multiple display (e.g. 120Hz -> 60 FPS = 2x): clean integer vsync divider
    const ratio = targetInterval / Math.max(3.5, this.rawRafIntervalMs);
    const nearestInt = Math.round(ratio);
    if (nearestInt >= 2 && Math.abs(ratio - nearestInt) < 0.14) {
      this.vsyncTickCount = (this.vsyncTickCount + 1) % nearestInt;
      return this.vsyncTickCount === 0;
    }

    // Non-integer display ratio (e.g. 90Hz -> 60 FPS or 60Hz -> 45 FPS): smooth fractional credit accumulator
    this.frameCreditMs += Math.min(rawDt, targetInterval * 2);
    if (this.frameCreditMs + 0.5 < targetInterval) {
      return false;
    }
    this.frameCreditMs = Math.max(0, this.frameCreditMs - targetInterval);
    if (this.frameCreditMs >= targetInterval) {
      this.frameCreditMs = 0;
    }
    return true;
  }

  public setFastRecActive(enabled: boolean): void {
    if (this.fastRecActive === enabled) return;
    this.fastRecActive = enabled;
    if (enabled) {
      this.disposePostProcessing();
    }
    this.applyPixelRatio();
  }

  public syncFastRecMaterials(): void {
    // Full realistic PBR materials are always preserved (never stripped to Phong).
  }

  public render(camera: THREE.Camera, frameDeltaMs: number, frameWorkMs?: number): void {
    this.lastActiveCamera = camera;
    if ((camera as THREE.PerspectiveCamera).isPerspectiveCamera) {
      this.activeFarPlane = (camera as THREE.PerspectiveCamera).far;
    }

    // Evaluate dynamic resolution scaling BEFORE rendering so setPixelRatio()->setSize() reallocation
    // is immediately repainted in this exact frame (never wiping a finished frame to black with preserveDrawingBuffer: false).
    this.dynScaleTimer += frameDeltaMs;
    if (!this.fastRecActive && this.dynScaleTimer >= 2500) {
      this.dynScaleTimer = 0;
      const isLowCap = this.preset.fpsCap < 55;
      const highMs = isLowCap
        ? Math.max(HARD_PERF_LIMITS.DYNAMIC_SCALE_FRAME_MS_HIGH, (1000 / this.preset.fpsCap) * 1.2)
        : HARD_PERF_LIMITS.DYNAMIC_SCALE_FRAME_MS_HIGH;
      const lowMs = isLowCap
        ? Math.max(HARD_PERF_LIMITS.DYNAMIC_SCALE_FRAME_MS_LOW, (1000 / this.preset.fpsCap) * 0.96)
        : HARD_PERF_LIMITS.DYNAMIC_SCALE_FRAME_MS_LOW;
      const fpsFloor = isLowCap ? this.preset.fpsCap - 6 : 52;

      if (
        this.rollingFrameMs > highMs &&
        this.currentFps < fpsFloor &&
        this.dynamicScale > this.preset.minDynamicScale
      ) {
        this.dynamicScale = Math.max(this.preset.minDynamicScale, Math.round((this.dynamicScale - 0.1) * 100) * 0.01);
        this.applyPixelRatio();
      } else if (this.rollingFrameMs < lowMs && this.dynamicScale < 1.0) {
        this.dynamicScale = Math.min(1.0, Math.round((this.dynamicScale + 0.1) * 100) * 0.01);
        this.applyPixelRatio();
      }
    }

    // Sync restrained HDR post-processing (zero allocations on steady frames; disabled on Low/Medium/Mobile/fastRec)
    this.syncPostProcessingForCamera(camera);

    const renderStartMs = performance.now();
    if (this.renderer.info && typeof this.renderer.info.reset === 'function') {
      this.renderer.info.reset();
    }
    if (this.postFxActive && this.renderPipeline) {
      this.renderPipeline.render();
    } else if (this.postFxActive && this.glComposer) {
      this.glComposer.render();
    } else {
      this.renderer.render(this.scene, camera);
    }
    const renderDurMs = performance.now() - renderStartMs;
    const renderInfo = this.renderer.info.render as unknown as { drawCalls?: number; calls: number; triangles: number };
    const dc = this.isWebGPURenderer ? (renderInfo.drawCalls ?? 0) : renderInfo.calls;
    this.lastDrawCalls = dc;
    this.lastTriangles = renderInfo.triangles;

    // Separate actual JS+submit work time from wall-clock frame interval so vsync pacing never triggers DPR thrashing
    const measuredWork = frameWorkMs !== undefined ? frameWorkMs + renderDurMs : renderDurMs;
    this.rollingWorkMs = this.rollingWorkMs * 0.88 + Math.min(measuredWork, 80) * 0.12;
    this.rollingFrameMs = this.rollingFrameMs * 0.88 + Math.min(frameDeltaMs, 80) * 0.12;
    this.fpsSamples++;
    this.fpsTimer += frameDeltaMs;
    if (this.fpsTimer >= 500) {
      this.currentFps = Math.round((this.fpsSamples * 1000) / this.fpsTimer);
      this.fpsSamples = 0;
      this.fpsTimer = 0;
    }
  }

  private disposeFastRecMaterials(_restoreOriginals: boolean): void {
    this.fastRecOriginalMaterials.clear();
    this.fastRecReplacementMaterials.clear();
    this.fastRecSceneSig = -1;
  }

  private applyPixelRatio(): void {
    if (!this.renderer) return;
    const presetDprCap = this.isMobileDevice
      ? Math.min(1.25, this.preset.maxDpr)
      : this.preset.maxDpr;
    const base = Math.min(window.devicePixelRatio || 1, presetDprCap);
    const minEffectiveDpr = Math.max(0.5, base * this.preset.minDynamicScale);
    const targetDpr = this.fastRecActive ? 0.9 : Math.max(minEffectiveDpr, base * this.dynamicScale);
    if (Math.abs(targetDpr - this.renderer.getPixelRatio()) > 0.005) {
      this.renderer.setPixelRatio(targetDpr);
      this.syncComposerSize();
    }
  }

  public getDrawCalls(): number {
    return this.lastDrawCalls;
  }

  public getMaxAnisotropy(): number {
    const cap = this.isMobileDevice ? Math.min(2, this.preset.maxAnisotropy) : this.preset.maxAnisotropy;
    return Math.max(1, Math.min(this.hwMaxAnisotropy, cap));
  }

  public getDiagnostics(): RendererDiagnostics {
    const cam = this.sunLight.shadow.camera;
    const effectiveDpr = Math.round(this.renderer.getPixelRatio() * 100) * 0.01;
    const shadowHalf = Math.round((cam.right - cam.left) * 0.5 * 100) * 0.01;
    const fogDensity =
      this.scene.fog instanceof THREE.FogExp2
        ? Math.round(this.scene.fog.density * 100000) * 0.00001
        : this.nightMode
          ? this.preset.fogDensityNight
          : this.preset.fogDensityDay;
    return {
      backend: this.backendName,
      antialias: this.activeAntialias || (this.postFxActive && this.postFxSamples > 0),
      dpr: effectiveDpr,
      effectiveDpr,
      dynamicScale: Math.round(this.dynamicScale * 100) * 0.01,
      presetId: this.preset.id,
      fpsCap: this.preset.fpsCap,
      shadowMapSize: this.sunLight.shadow.mapSize.x,
      shadowDistance: shadowHalf,
      shadowFrustumHalfM: shadowHalf,
      staticShadowCache: this.isStaticShadowCacheActive(),
      postFxEnabled: this.postFxActive,
      bloomEnabled: this.postFxActive,
      bloomThreshold: this.preset.bloomThreshold,
      bloomStrength: this.postFxActive ? this.preset.bloomStrength : 0,
      hdriTier: this.preset.hdriTier,
      activeHdri: this.currentEnvUrl,
      farPlane: Math.round(this.activeFarPlane),
      skylineRadius: Math.round(this.atmosphere.lastWorldRadius),
      fogDensity,
      pointLightBudget: this.preset.maxDynamicPointLights,
      maxAnisotropy: this.getMaxAnisotropy(),
      wetClearcoatScale: this.preset.wetClearcoatScale,
      isSoftwareRasterizer: this.isSoftwareRasterizer,
      gpuRenderer: this.gpuInfo.rendererString,
      msaaSamples: this.preset.msaaSamples,
      maxDrawCallsBudget: this.preset.maxDrawCallsBudget,
      drawCalls: this.lastDrawCalls,
      triangles: this.lastTriangles,
      shadowRadius: this.sunLight.shadow.radius,
      shadowBias: this.sunLight.shadow.bias,
      shadowNormalBias: this.sunLight.shadow.normalBias,
      showcaseMode: this.showcaseShadowMode
    };
  }

  public getStats(): RendererStats {
    const s = this._stats;
    s.fps = this.currentFps;
    s.frameTimeMs = Math.round(this.rollingFrameMs * 10) * 0.1;
    s.workTimeMs = Math.round(this.rollingWorkMs * 10) * 0.1;
    s.drawCalls = this.lastDrawCalls;
    s.triangles = this.lastTriangles;
    s.backend = this.backendName;
    s.effectiveDpr = Math.round(this.renderer.getPixelRatio() * 100) * 0.01;
    s.presetId = this.preset.id;
    s.fpsCap = this.preset.fpsCap;
    s.dynamicScale = Math.round(this.dynamicScale * 100) * 0.01;
    s.shadowsEnabled = true;
    s.isMobileDevice = this.isMobileDevice;
    s.postFxActive = this.postFxActive;
    s.maxDrawCallsBudget = this.preset.maxDrawCallsBudget;
    return s;
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.envLoadSeq++;
    this.onPresetChange = undefined;
    this.lastActiveCamera = null;

    this.disposePostProcessing();
    this.disposeFastRecMaterials(true);
    this.disposeEnvironmentTextures();
    if (this.pmremGenerator) {
      this.pmremGenerator.dispose();
      this.pmremGenerator = null;
    }
    this.scene.environment = null;

    if (this.sunLight.shadow.map) {
      this.sunLight.shadow.map.dispose();
      this.sunLight.shadow.map = null;
    }

    this.atmosphere.dispose();
    if (this.renderer) {
      this.renderer.dispose();
    }
  }
}
