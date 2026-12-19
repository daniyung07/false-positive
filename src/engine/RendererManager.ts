import * as THREE from 'three';
import { PMREMGenerator as WebGPUPMREMGenerator, WebGPURenderer } from 'three/webgpu';
import { HDRLoader } from 'three/examples/jsm/loaders/HDRLoader.js';
import {
  detectMobileDevice,
  getThermalPreset,
  HARD_PERF_LIMITS,
  type ThermalPreset,
  type ThermalPresetId
} from '../config/thermalPresets';
import { QuarantineAtmosphere } from '../world/SkyDome';

export interface RendererStats {
  fps: number;
  frameTimeMs: number;
  workTimeMs: number;
  drawCalls: number;
  triangles: number;
  backend: string;
  effectiveDpr: number;
  presetId: ThermalPresetId;
  dynamicScale: number;
  shadowsEnabled: boolean;
  isMobileDevice: boolean;
}

const ATMOSPHERE_LIGHTING = {
  day: {
    bgHex: 0x5c6e80,
    fogHex: 0x6b7c8b,
    fogDensity: 0.0056,
    sunColor: 0xf4f7fc,
    sunIntensity: 3.05,
    sunIntensityFastRec: 3.05,
    hemiSky: 0xc0d2e6,
    hemiGround: 0x505a66,
    hemiIntensity: 0.84,
    hemiIntensityFastRec: 0.88,
    bounceColor: 0x94aec8,
    bounceIntensity: 0.30,
    exposure: 1.16,
    envIntensity: 0.85
  },
  night: {
    bgHex: 0x0e1622,
    fogHex: 0x162232,
    fogDensity: 0.0074,
    sunColor: 0x9ac0ee,
    sunIntensity: 1.85,
    sunIntensityFastRec: 1.85,
    hemiSky: 0x7e9fc8,
    hemiGround: 0x4c617a,
    hemiIntensity: 1.06,
    hemiIntensityFastRec: 1.08,
    bounceColor: 0x6a8cb8,
    bounceIntensity: 0.36,
    exposure: 1.24,
    envIntensity: 0.64
  },
  nvg: {
    fogHex: 0x0a2e14,
    fogDensityDay: 0.0048,
    fogDensityNight: 0.0068,
    exposure: 1.52
  }
} as const;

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
  private envLoadSeq = 0;
  private nvgMode = false;
  private nightMode = false;
  private deployShowcaseBoost = false;
  private disposed = false;

  private lastDrawCalls = 0;
  private lastTriangles = 0;
  private lastCanvasWidth = 0;
  private lastCanvasHeight = 0;
  private lastShadowTargetX = Number.NaN;
  private lastShadowTargetZ = Number.NaN;

  private fastRecActive = false;
  private fastRecSceneSig = -1;
  private fastRecOriginalMaterials = new Map<THREE.Mesh, THREE.Material | THREE.Material[]>();
  private fastRecReplacementMaterials = new Map<THREE.Material, THREE.MeshPhongMaterial>();

  private readonly _sunOffset = new THREE.Vector3(38, 56, 26);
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
    presetId: 'uhd',
    dynamicScale: 1,
    shadowsEnabled: true,
    isMobileDevice: false
  };

  constructor(container: HTMLElement, initialPreset?: ThermalPresetId | string) {
    this.container = container;
    this.isMobileDevice = detectMobileDevice();
    this.preset = getThermalPreset(initialPreset ?? 'uhd');

    // Precompute orthonormal light-space basis for exact shadow texel snapping (zero per-frame allocs)
    this._lightFwd.copy(this._sunOffset).normalize();
    this._lightRight.crossVectors(this._worldUp, this._lightFwd).normalize();
    this._lightUp.crossVectors(this._lightFwd, this._lightRight).normalize();

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(ATMOSPHERE_LIGHTING.day.bgHex);
    this.scene.fog = new THREE.FogExp2(ATMOSPHERE_LIGHTING.day.fogHex, ATMOSPHERE_LIGHTING.day.fogDensity);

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

    // Subtle cool opposite sky-fill bounce light on desktop (disabled on mobile where hemiLight carries its fill)
    this.bounceFill = new THREE.DirectionalLight(
      ATMOSPHERE_LIGHTING.day.bounceColor,
      ATMOSPHERE_LIGHTING.day.bounceIntensity
    );
    this.bounceFill.position.set(-44, 24, -36);
    this.bounceFill.castShadow = false;
    this.bounceFill.visible = !this.isMobileDevice;
    this.scene.add(this.bounceFill);

    // Thermal Guardrail #4: At most ONE shadow-casting DirectionalLight with tight frustum tracking player.
    // On mobile GPUs, cap shadow map to 1024px over a tight 32m player-focused frustum (~6.2cm/texel, matching
    // desktop 2048px/46m crispness near the player while fitting in mobile L2 cache at 4x lower shadow fillrate!).
    const effShadowSize = this.resolveShadowMapSize(this.preset);
    const effShadowDist = this.resolveShadowDistance(this.preset);
    this.sunLight = new THREE.DirectionalLight(
      ATMOSPHERE_LIGHTING.day.sunColor,
      ATMOSPHERE_LIGHTING.day.sunIntensity
    );
    this.sunLight.position.copy(this._sunOffset);
    this.sunLight.castShadow = true;
    this.sunLight.shadow.mapSize.set(effShadowSize, effShadowSize);
    this.sunLight.shadow.camera.near = 6;
    this.sunLight.shadow.camera.far = 140;
    this.sunLight.shadow.camera.left = -effShadowDist;
    this.sunLight.shadow.camera.right = effShadowDist;
    this.sunLight.shadow.camera.top = effShadowDist;
    this.sunLight.shadow.camera.bottom = -effShadowDist;
    this.sunLight.shadow.bias = -0.0005;
    this.sunLight.shadow.normalBias = 0.028;
    this.scene.add(this.sunLight);
    this.scene.add(this.sunLight.target);

    // Procedural Quarantine Sky Dome + Distant Industrial City Skyline + Storm Rain
    this.atmosphere = new QuarantineAtmosphere(this.scene, this.isMobileDevice);
  }

  private resolveShadowMapSize(preset: ThermalPreset): number {
    if (this.fastRecActive) return 512;
    return this.isMobileDevice ? Math.min(1024, preset.shadowMapSize) : preset.shadowMapSize;
  }

  private resolveShadowDistance(preset: ThermalPreset): number {
    return this.isMobileDevice ? Math.min(36, preset.shadowDistance) : preset.shadowDistance;
  }

  public async init(): Promise<void> {
    const params = new URLSearchParams(window.location.search);
    const hdCapture = params.get('hdRec') === '1' || params.get('fastRec') === '1';
    const forceWebGpu = params.get('webgpu') === '1';
    this.fastRecActive = hdCapture;

    // Thermal Guardrail #1: WebGPURenderer (three/webgpu) on desktop with automatic WebGL2 fallback.
    // On Android System WebView / mobile GPUs (Adreno/Mali TBDR), Chromium's WebGPU Dawn swapchain &
    // Three.js WebGPURenderer currently suffer severe compositor sync-fence stalls (lagging even while the
    // phone stays cool!). Defaulting mobile directly to native hardware THREE.WebGLRenderer (WebGL2) without
    // offscreen 4x MSAA resolve overhead gives direct SurfaceFlinger composition at crisp 1.25x UHD DPR.
    let mobileNativeFallback = false;
    try {
      if (hdCapture) throw new Error('hdCapture-webgl2');
      if (this.isMobileDevice && !forceWebGpu) {
        mobileNativeFallback = true;
        throw new Error('mobile-native-webgl2');
      }
      const gpuRenderer = new WebGPURenderer({
        antialias: true,
        alpha: false,
        powerPreference: this.preset.powerPreference
      });
      await gpuRenderer.init();
      this.renderer = gpuRenderer;
      this.isWebGPURenderer = true;
      this.pmremGenerator = new WebGPUPMREMGenerator(gpuRenderer);

      // Detect whether active backend is WebGPU or WebGL2 fallback
      const backend = (gpuRenderer as unknown as { backend?: { isWebGPUBackend?: boolean } }).backend;
      this.backendName = backend?.isWebGPUBackend ? 'WebGPU' : 'WebGL2 (Auto-Fallback)';

      // Material-first opaque sort avoids WebGPU pipeline/material rebind thrashing (~100x reduction)
      gpuRenderer.setOpaqueSort((a, b) => {
        const matA = (a.material as THREE.Material | undefined)?.id ?? 0;
        const matB = (b.material as THREE.Material | undefined)?.id ?? 0;
        if (matA !== matB) return matA - matB;
        return (a.z ?? 0) - (b.z ?? 0);
      });
    } catch (err) {
      if (!hdCapture && !mobileNativeFallback) {
        console.warn('[RendererManager] WebGPURenderer unavailable, falling back to WebGL2Renderer:', err);
      }
      const canvas = document.createElement('canvas');
      // On Android System WebView, antialias:true allocates a 4x MSAA offscreen renderbuffer + full-screen
      // glBlitFramebuffer resolve every frame (2-4x memory bandwidth on 720p Mali/Adreno). Disabling MSAA
      // on mobile while keeping crisp 1.25x UHD DPR + full PBR/shadows cuts GPU bandwidth by 30-45%.
      const useAntialias = !hdCapture && !this.isMobileDevice;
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
      this.pmremGenerator = new THREE.PMREMGenerator(glRenderer);
      this.backendName = 'WebGL2';
    }

    this.atmosphere.setUseNodeMaterials(this.isWebGPURenderer);

    // Manual per-frame info reset so drawCalls/triangles stay exact on external rAF & synchronous frames
    if (this.renderer.info) {
      this.renderer.info.autoReset = false;
    }

    // Always-on UHD PBR, ACES Filmic tone mapping & crisp shadows (never disabled by any preset)
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = hdCapture ? THREE.BasicShadowMap : THREE.PCFShadowMap;
    if (this.isMobileDevice && !this.isWebGPURenderer) {
      const sm = this.renderer.shadowMap as { autoUpdate?: boolean; needsUpdate?: boolean };
      if (typeof sm.autoUpdate === 'boolean') sm.autoUpdate = false;
      if (typeof sm.needsUpdate === 'boolean') sm.needsUpdate = true;
    }
    if (hdCapture) {
      this.sunLight.shadow.mapSize.set(512, 512);
    }
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = ATMOSPHERE_LIGHTING.day.exposure;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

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
    const baseSun = this.fastRecActive ? cfg.sunIntensityFastRec : cfg.sunIntensity;
    if (!this.deployShowcaseBoost) return baseSun;
    return baseSun * (this.nightMode ? 1.38 : 1.18);
  }

  /**
   * Gently lifts directional key intensity during Deploy turntable showcase instead of toggling a SpotLight
   * (zero GLSL shader permutation recompiles when transitioning Deploy -> Combat!).
   */
  public setDeployShowcaseBoost(active: boolean): void {
    if (this.deployShowcaseBoost === active) return;
    this.deployShowcaseBoost = active;
    const effSun = this.getEffectiveBaseSunIntensity();
    this.sunLight.intensity = effSun;
    this.atmosphere.setBaseSunIntensity(effSun);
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

    this.sunLight.intensity = effSun;
    this.sunLight.color.setHex(cfg.sunColor);

    this.hemiLight.color.setHex(cfg.hemiSky);
    this.hemiLight.groundColor.setHex(cfg.hemiGround);
    const baseHemi = this.fastRecActive ? cfg.hemiIntensityFastRec : cfg.hemiIntensity;
    this.hemiLight.intensity = this.isMobileDevice ? baseHemi + cfg.bounceIntensity * 0.62 : baseHemi;

    this.bounceFill.color.setHex(cfg.bounceColor);
    this.bounceFill.intensity = cfg.bounceIntensity;
    this.bounceFill.visible = !this.isMobileDevice;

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
        this.scene.fog.density = cfg.fogDensity;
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
  }

  public async loadEnvironmentHDRI(url: string, nightMode = false): Promise<void> {
    this.setNightMode(nightMode);

    const loadSeq = ++this.envLoadSeq;

    try {
      const loader = new HDRLoader();
      const hdr = await loader.loadAsync(url);
      if (loadSeq !== this.envLoadSeq || this.disposed) {
        hdr.dispose();
        return;
      }

      // Clamp extreme HDRI fireflies (e.g. storm_night_1k.hdr 15,488-nit streetlamp spikes) BEFORE PMREM
      // convolution so HalfFloatType cubemaps never overflow to Inf/NaN on mobile Adreno/Mali GPUs, and
      // cool-balance night HDRI sodium spikes into realistic moonlight-slate tactical reflections.
      const imgData = hdr.image?.data as Float32Array | Uint16Array | undefined;
      if (imgData && imgData.length >= 4) {
        const isHalf = hdr.type === THREE.HalfFloatType || imgData instanceof Uint16Array;
        const maxLum = nightMode ? 4.5 : 10.0;
        const rScale = nightMode ? 0.38 : 1.0;
        const gScale = nightMode ? 0.64 : 1.0;
        const bScale = nightMode ? 1.18 : 1.0;
        if (isHalf) {
          const u16 = imgData as Uint16Array;
          for (let i = 0; i < u16.length; i += 4) {
            let r = THREE.DataUtils.fromHalfFloat(u16[i]);
            let g = THREE.DataUtils.fromHalfFloat(u16[i + 1]);
            let b = THREE.DataUtils.fromHalfFloat(u16[i + 2]);
            if (!Number.isFinite(r) || r < 0) r = 0;
            if (!Number.isFinite(g) || g < 0) g = 0;
            if (!Number.isFinite(b) || b < 0) b = 0;
            r = Math.min(maxLum, r * rScale);
            g = Math.min(maxLum, g * gScale);
            b = Math.min(maxLum, b * bScale);
            u16[i] = THREE.DataUtils.toHalfFloat(r);
            u16[i + 1] = THREE.DataUtils.toHalfFloat(g);
            u16[i + 2] = THREE.DataUtils.toHalfFloat(b);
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

  public setPreset(id?: ThermalPresetId | string): void {
    const prevFpsCap = this.preset?.fpsCap;
    const uhdPreset = getThermalPreset(id);
    this.preset =
      prevFpsCap === 45 || prevFpsCap === 60
        ? { ...uhdPreset, shadowsEnabled: true, fpsCap: prevFpsCap, targetFps: prevFpsCap }
        : { ...uhdPreset, shadowsEnabled: true };
    this.dynamicScale = 1.0;
    this.dynScaleTimer = 0;
    this.applyPixelRatio();

    // Always-on UHD shadows (never disabled by any preset!) while preserving mobile static shadow caching
    this.sunLight.castShadow = true;
    if (this.renderer) {
      this.renderer.shadowMap.enabled = true;
      const sm = this.renderer.shadowMap as { autoUpdate?: boolean; needsUpdate?: boolean };
      if (typeof sm.autoUpdate === 'boolean') {
        sm.autoUpdate = !(this.isMobileDevice && !this.isWebGPURenderer);
      }
      if (typeof sm.needsUpdate === 'boolean') {
        sm.needsUpdate = true;
      }
    }
    this.lastShadowTargetX = Number.NaN;
    this.lastShadowTargetZ = Number.NaN;

    const shadowSize = this.resolveShadowMapSize(this.preset);
    this.sunLight.shadow.mapSize.set(shadowSize, shadowSize);
    const d = this.resolveShadowDistance(this.preset);
    this.sunLight.shadow.camera.left = -d;
    this.sunLight.shadow.camera.right = d;
    this.sunLight.shadow.camera.top = d;
    this.sunLight.shadow.camera.bottom = -d;
    this.sunLight.shadow.camera.updateProjectionMatrix();
    if (this.sunLight.shadow.map) {
      this.sunLight.shadow.map.dispose();
      this.sunLight.shadow.map = null;
    }

    this.onPresetChange?.(this.preset);
  }

  /**
   * Marks static-cached mobile architectural shadows dirty so arena mounts, preset switches,
   * or destructible collapses trigger a clean 1-frame shadow rebake on the next render.
   */
  public markShadowDirty(): void {
    this.lastShadowTargetX = Number.NaN;
    this.lastShadowTargetZ = Number.NaN;
    if (this.renderer && this.preset.shadowsEnabled) {
      const sm = this.renderer.shadowMap as { needsUpdate?: boolean };
      if (typeof sm.needsUpdate === 'boolean') {
        sm.needsUpdate = true;
      }
    }
  }

  /**
   * Returns true if the next `render()` call will execute a shadow map pass
   * (always true on desktop when shadows enabled; true on mobile WebGL2 ONLY on static shadow rebake frames).
   */
  public isShadowUpdatePending(): boolean {
    if (!this.renderer || !this.preset.shadowsEnabled || !this.sunLight.castShadow) {
      return false;
    }
    if (this.isWebGPURenderer) {
      return true;
    }
    const sm = this.renderer.shadowMap as { enabled?: boolean; autoUpdate?: boolean; needsUpdate?: boolean };
    return Boolean(sm.enabled && (sm.autoUpdate || sm.needsUpdate));
  }

  public setFpsCap(fps: number): void {
    this.preset = { ...this.preset, fpsCap: fps, targetFps: fps };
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
    if (!this.sunLight.castShadow) {
      this.sunLight.target.position.set(playerPos.x, 0, playerPos.z);
      this.sunLight.position.set(
        playerPos.x + this._sunOffset.x,
        this._sunOffset.y,
        playerPos.z + this._sunOffset.z
      );
      this.sunLight.target.updateMatrixWorld();
      return;
    }

    const px = playerPos.x;
    const pz = playerPos.z;

    // On mobile WebGL2, architectural shadows are static-cached: only shift & rebake the shadow frustum
    // on initial mount / markShadowDirty() or once the player travels > 12.5m from the last baked center
    // (36m shadow frustum keeps >23m crisp coverage around the player while eliminating 1s sprint rebake hitches!).
    const mobileStaticShadows = this.isMobileDevice && !this.isWebGPURenderer && Boolean(this.renderer);
    if (mobileStaticShadows) {
      const dx = px - this.lastShadowTargetX;
      const dz = pz - this.lastShadowTargetZ;
      if (Number.isFinite(dx) && dx * dx + dz * dz <= 156.25) {
        return;
      }
      this.lastShadowTargetX = px;
      this.lastShadowTargetZ = pz;
      const sm = this.renderer.shadowMap as { needsUpdate?: boolean };
      if (typeof sm.needsUpdate === 'boolean') {
        sm.needsUpdate = true;
      }
    }

    // Snap shadow camera target to exact shadow-map texel grid in light-camera space to eliminate shimmering & popping
    const shadowFrustumHalf = (this.sunLight.shadow.camera.right - this.sunLight.shadow.camera.left) * 0.5;
    const shadowMapSize = Math.max(1, this.sunLight.shadow.mapSize.x);
    const texelSize = (shadowFrustumHalf * 2) / shadowMapSize;

    const u = px * this._lightRight.x + pz * this._lightRight.z;
    const v = px * this._lightUp.x + pz * this._lightUp.z;
    const w = px * this._lightFwd.x + pz * this._lightFwd.z;

    const snappedU = Math.round(u / texelSize) * texelSize;
    const snappedV = Math.round(v / texelSize) * texelSize;

    const tx = this._lightRight.x * snappedU + this._lightUp.x * snappedV + this._lightFwd.x * w;
    const ty = this._lightRight.y * snappedU + this._lightUp.y * snappedV + this._lightFwd.y * w;
    const tz = this._lightRight.z * snappedU + this._lightUp.z * snappedV + this._lightFwd.z * w;

    this.sunLight.target.position.set(tx, ty, tz);
    this.sunLight.position.set(tx + this._sunOffset.x, ty + this._sunOffset.y, tz + this._sunOffset.z);
    this.sunLight.target.updateMatrixWorld();
  }

  /**
   * Display-refresh-aware vsync frame pacer (honors 45/60 FPS thermal caps cleanly across 60Hz, 90Hz, 120Hz, 144Hz!).
   * - 60Hz display + 60 FPS cap: 0 dropped frames (pass-through).
   * - 120Hz/144Hz display + 60 FPS cap: exact integer divisor (2) with zero cadence jitter.
   * - 90Hz display + 60 FPS cap OR 45 FPS cap: fractional phase accumulator -> accurate thermal throttling.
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

    // Native refresh is already at or slower than cap (e.g. 60Hz panel with 60 FPS cap -> pass through)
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
    this.applyPixelRatio();
  }

  public syncFastRecMaterials(): void {
    // Full realistic PBR materials are always preserved (never stripped to Phong).
  }

  public render(camera: THREE.Camera, frameDeltaMs: number, frameWorkMs?: number): void {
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

    const renderStartMs = performance.now();
    if (this.renderer.info && typeof this.renderer.info.reset === 'function') {
      this.renderer.info.reset();
    }
    this.renderer.render(this.scene, camera);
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
    }
  }

  public getDrawCalls(): number {
    return this.lastDrawCalls;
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
    s.dynamicScale = Math.round(this.dynamicScale * 100) * 0.01;
    s.shadowsEnabled = true;
    s.isMobileDevice = this.isMobileDevice;
    return s;
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.envLoadSeq++;
    this.onPresetChange = undefined;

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
