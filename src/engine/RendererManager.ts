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
    bgHex: 0x566068,
    fogHex: 0x6c7378,
    fogDensity: 0.0058,
    sunColor: 0xffeed8,
    sunIntensity: 2.35,
    sunIntensityFastRec: 2.45,
    hemiSky: 0xc6d8ea,
    hemiGround: 0x5c554c,
    hemiIntensity: 1.08,
    hemiIntensityFastRec: 1.48,
    bounceColor: 0x88a8c8,
    bounceIntensity: 0.72,
    exposure: 1.16,
    envIntensity: 1.05
  },
  night: {
    bgHex: 0x0b121c,
    fogHex: 0x0e1622,
    fogDensity: 0.0095,
    sunColor: 0x8db2de,
    sunIntensity: 1.35,
    sunIntensityFastRec: 1.55,
    hemiSky: 0x527298,
    hemiGround: 0x262f3c,
    hemiIntensity: 0.72,
    hemiIntensityFastRec: 1.05,
    bounceColor: 0x4f6d96,
    bounceIntensity: 0.24,
    exposure: 1.14,
    envIntensity: 0.52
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
  private fpsSamples = 0;
  private fpsTimer = 0;
  private dynScaleTimer = 0;
  private currentFps = 60;
  private lastRenderTime = 0;
  private pmremGenerator: WebGPUPMREMGenerator | THREE.PMREMGenerator | null = null;
  private currentEnvRT: THREE.RenderTarget | null = null;
  private currentEnvTex: THREE.Texture | null = null;
  private envLoadSeq = 0;
  private nvgMode = false;
  private nightMode = false;
  private disposed = false;

  private lastDrawCalls = 0;
  private lastTriangles = 0;
  private shadowFrameCounter = 0;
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

  constructor(container: HTMLElement, initialPreset?: ThermalPresetId) {
    this.container = container;
    this.isMobileDevice = detectMobileDevice();
    const resolvedPreset: ThermalPresetId = initialPreset ?? 'balanced';
    this.preset = getThermalPreset(resolvedPreset);

    // Precompute orthonormal light-space basis for exact shadow texel snapping (zero per-frame allocs)
    this._lightFwd.copy(this._sunOffset).normalize();
    this._lightRight.crossVectors(this._worldUp, this._lightFwd).normalize();
    this._lightUp.crossVectors(this._lightFwd, this._lightRight).normalize();

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(ATMOSPHERE_LIGHTING.day.bgHex);
    this.scene.fog = new THREE.FogExp2(ATMOSPHERE_LIGHTING.day.fogHex, ATMOSPHERE_LIGHTING.day.fogDensity);

    // Rich overcast sky/ground ambient bounce so shadowed walls keep architectural detail
    this.hemiLight = new THREE.HemisphereLight(
      ATMOSPHERE_LIGHTING.day.hemiSky,
      ATMOSPHERE_LIGHTING.day.hemiGround,
      ATMOSPHERE_LIGHTING.day.hemiIntensity
    );
    this.scene.add(this.hemiLight);

    // Subtle cool opposite sky-fill bounce light (zero shadow cost, kills pure #000000 shadow sides!)
    this.bounceFill = new THREE.DirectionalLight(
      ATMOSPHERE_LIGHTING.day.bounceColor,
      ATMOSPHERE_LIGHTING.day.bounceIntensity
    );
    this.bounceFill.position.set(-44, 24, -36);
    this.bounceFill.castShadow = false;
    this.scene.add(this.bounceFill);

    // Thermal Guardrail #4: At most ONE shadow-casting DirectionalLight with tight frustum tracking player
    this.sunLight = new THREE.DirectionalLight(
      ATMOSPHERE_LIGHTING.day.sunColor,
      ATMOSPHERE_LIGHTING.day.sunIntensity
    );
    this.sunLight.position.copy(this._sunOffset);
    this.sunLight.castShadow = this.preset.shadowsEnabled;
    this.sunLight.shadow.mapSize.set(this.preset.shadowMapSize, this.preset.shadowMapSize);
    this.sunLight.shadow.camera.near = 6;
    this.sunLight.shadow.camera.far = 140;
    const d = this.preset.shadowDistance;
    this.sunLight.shadow.camera.left = -d;
    this.sunLight.shadow.camera.right = d;
    this.sunLight.shadow.camera.top = d;
    this.sunLight.shadow.camera.bottom = -d;
    this.sunLight.shadow.bias = -0.0005;
    this.sunLight.shadow.normalBias = 0.028;
    this.scene.add(this.sunLight);
    this.scene.add(this.sunLight.target);

    // Procedural Quarantine Sky Dome + Distant Industrial City Skyline + Storm Rain
    this.atmosphere = new QuarantineAtmosphere(this.scene);
  }

  public async init(): Promise<void> {
    const params = new URLSearchParams(window.location.search);
    const hdCapture = params.get('hdRec') === '1' || params.get('fastRec') === '1';
    this.fastRecActive = hdCapture;

    // Thermal Guardrail #1: WebGPURenderer (three/webgpu) with automatic WebGL2 fallback + material-first opaque sort.
    // On mobile GPUs (Adreno/Mali TBDR), if genuine hardware WebGPU is absent, prefer native THREE.WebGLRenderer
    // so hardware on-chip MSAA runs directly on the default backbuffer without WebGLBackend's expensive offscreen MSAA blit pass.
    let mobileNativeFallback = false;
    try {
      if (hdCapture) throw new Error('hdCapture-webgl2');
      if (this.isMobileDevice) {
        let hasHardwareWebGPU = false;
        try {
          const navGpu = (navigator as Navigator & { gpu?: { requestAdapter?: () => Promise<unknown> } }).gpu;
          if (navGpu && typeof navGpu.requestAdapter === 'function') {
            hasHardwareWebGPU = Boolean(await navGpu.requestAdapter());
          }
        } catch {
          hasHardwareWebGPU = false;
        }
        if (!hasHardwareWebGPU) {
          mobileNativeFallback = true;
          throw new Error('mobile-native-webgl2');
        }
      }
      const gpuRenderer = new WebGPURenderer({
        antialias: true,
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
      const glRenderer = new THREE.WebGLRenderer({
        antialias: !hdCapture,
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

    // Manual per-frame info reset so drawCalls/triangles stay exact on external rAF & synchronous frames
    if (this.renderer.info) {
      this.renderer.info.autoReset = false;
    }

    // Preserve FULL PBR & ACES Filmic tone mapping; toggle shadow pass cleanly from active thermal preset
    this.renderer.shadowMap.enabled = this.preset.shadowsEnabled;
    this.renderer.shadowMap.type = hdCapture ? THREE.BasicShadowMap : THREE.PCFShadowMap;
    if (this.isMobileDevice && !this.isWebGPURenderer && this.preset.shadowsEnabled) {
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
    this.renderer.setSize(this.container.clientWidth || window.innerWidth, this.container.clientHeight || window.innerHeight);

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

  public setNightMode(nightMode: boolean): void {
    this.nightMode = nightMode;
    const cfg = nightMode ? ATMOSPHERE_LIGHTING.night : ATMOSPHERE_LIGHTING.day;
    const baseSun = this.fastRecActive ? cfg.sunIntensityFastRec : cfg.sunIntensity;

    this.atmosphere.setNightMode(nightMode, baseSun);

    // Keep SkyDome as the visible sky (NEVER put tourist buildings as scene.background!)
    if (this.scene.background instanceof THREE.Color) {
      this.scene.background.setHex(cfg.bgHex);
    } else {
      this.scene.background = new THREE.Color(cfg.bgHex);
    }

    this.sunLight.intensity = baseSun;
    this.sunLight.color.setHex(cfg.sunColor);

    this.hemiLight.color.setHex(cfg.hemiSky);
    this.hemiLight.groundColor.setHex(cfg.hemiGround);
    this.hemiLight.intensity = this.fastRecActive ? cfg.hemiIntensityFastRec : cfg.hemiIntensity;

    this.bounceFill.color.setHex(cfg.bounceColor);
    this.bounceFill.intensity = cfg.bounceIntensity;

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
    if (this.fastRecActive) {
      this.disposeEnvironmentTextures();
      this.scene.environment = null;
      return;
    }

    try {
      const loader = new HDRLoader();
      const hdr = await loader.loadAsync(url);
      if (loadSeq !== this.envLoadSeq || this.disposed) {
        hdr.dispose();
        return;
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

  public setPreset(id: ThermalPresetId): void {
    this.preset = getThermalPreset(id);
    this.dynamicScale = 1.0;
    this.dynScaleTimer = 0;
    this.applyPixelRatio();

    // Toggle shadow pass completely off in Ultra-Lite Mobile mode (~45% less mobile GPU work!)
    this.sunLight.castShadow = this.preset.shadowsEnabled;
    if (this.renderer) {
      this.renderer.shadowMap.enabled = this.preset.shadowsEnabled;
      const sm = this.renderer.shadowMap as { autoUpdate?: boolean; needsUpdate?: boolean };
      if (typeof sm.autoUpdate === 'boolean') {
        sm.autoUpdate = this.preset.shadowsEnabled && !(this.isMobileDevice && !this.isWebGPURenderer);
      }
      if (typeof sm.needsUpdate === 'boolean') {
        sm.needsUpdate = this.preset.shadowsEnabled;
      }
    }
    this.shadowFrameCounter = 0;
    this.lastShadowTargetX = Number.NaN;
    this.lastShadowTargetZ = Number.NaN;

    // Update shadow map budget & free shadow RT VRAM immediately when disabled or resized
    const shadowSize = this.fastRecActive ? 512 : this.preset.shadowMapSize;
    this.sunLight.shadow.mapSize.set(shadowSize, shadowSize);
    const d = this.preset.shadowDistance;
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

  public setFpsCap(fps: number): void {
    this.preset = { ...this.preset, fpsCap: fps, targetFps: fps };
  }

  public onResize(): void {
    const w = this.container.clientWidth || window.innerWidth;
    const h = this.container.clientHeight || window.innerHeight;
    this.applyPixelRatio();
    this.renderer.setSize(w, h, false);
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

    // Snap shadow camera target to exact shadow-map texel grid in light-camera space to eliminate shimmering & popping
    const shadowFrustumHalf = (this.sunLight.shadow.camera.right - this.sunLight.shadow.camera.left) * 0.5;
    const shadowMapSize = Math.max(1, this.sunLight.shadow.mapSize.x);
    const texelSize = (shadowFrustumHalf * 2) / shadowMapSize;

    const px = playerPos.x;
    const pz = playerPos.z;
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

    if (this.isMobileDevice && !this.isWebGPURenderer && this.renderer) {
      const dx = px - this.lastShadowTargetX;
      const dz = pz - this.lastShadowTargetZ;
      if (!Number.isFinite(dx) || dx * dx + dz * dz > 6.25) {
        const sm = this.renderer.shadowMap as { needsUpdate?: boolean };
        if (typeof sm.needsUpdate === 'boolean') sm.needsUpdate = true;
      }
      this.lastShadowTargetX = px;
      this.lastShadowTargetZ = pz;
    }
  }

  public shouldRenderFrame(nowMs: number): boolean {
    const minInterval = 1000 / Math.max(24, this.preset.fpsCap);
    // 2.2ms jitter cushion prevents spurious 60Hz frame drops while still capping 90/120Hz phones cleanly
    if (nowMs - this.lastRenderTime < minInterval - 2.2) {
      return false;
    }
    this.lastRenderTime = nowMs;
    return true;
  }

  public setFastRecActive(enabled: boolean): void {
    if (this.fastRecActive === enabled) return;
    this.fastRecActive = enabled;
    if (!enabled) {
      this.disposeFastRecMaterials(true);
    } else {
      this.fastRecSceneSig = -1;
      this.syncFastRecMaterials();
    }
    this.applyPixelRatio();
  }

  public syncFastRecMaterials(): void {
    if (!this.fastRecActive) return;
    this.fastRecSceneSig = this.computeSceneChildrenSignature();
    this.upgradeHdRecPhongMaterials();
  }

  private computeSceneChildrenSignature(): number {
    const children = this.scene.children;
    let sig = children.length;
    for (let i = 0; i < children.length; i++) {
      sig = (sig * 31 + children[i].id) | 0;
    }
    return sig;
  }

  public render(camera: THREE.Camera, frameDeltaMs: number): void {
    if (this.fastRecActive) {
      const sig = this.computeSceneChildrenSignature();
      if (sig !== this.fastRecSceneSig) {
        this.fastRecSceneSig = sig;
        this.upgradeHdRecPhongMaterials();
      }
    }
    if (this.isMobileDevice && !this.isWebGPURenderer && this.preset.shadowsEnabled) {
      const sm = this.renderer.shadowMap as { needsUpdate?: boolean };
      if ((this.shadowFrameCounter++ & 1) === 0 && typeof sm.needsUpdate === 'boolean') {
        sm.needsUpdate = true;
      }
    }
    if (this.renderer.info && typeof this.renderer.info.reset === 'function') {
      this.renderer.info.reset();
    }
    this.renderer.render(this.scene, camera);
    const renderInfo = this.renderer.info.render as unknown as { drawCalls?: number; calls: number; triangles: number };
    const dc = this.isWebGPURenderer ? (renderInfo.drawCalls ?? 0) : renderInfo.calls;
    this.lastDrawCalls = dc;
    this.lastTriangles = renderInfo.triangles;

    // Responsive rolling frame time + brisk dynamic resolution scaling
    this.rollingFrameMs = this.rollingFrameMs * 0.86 + Math.min(frameDeltaMs, 80) * 0.14;
    this.fpsSamples++;
    this.fpsTimer += frameDeltaMs;
    this.dynScaleTimer += frameDeltaMs;
    if (this.fpsTimer >= 500) {
      this.currentFps = Math.round((this.fpsSamples * 1000) / this.fpsTimer);
      this.fpsSamples = 0;
      this.fpsTimer = 0;
    }

    if (!this.fastRecActive && this.dynScaleTimer >= 800) {
      this.dynScaleTimer = 0;
      // 60 FPS presets scale down gently above 25.0ms (<40 FPS) & recover smoothly below 19.0ms (so 60Hz 16.67ms always recovers to 1.0);
      // 45 FPS Ultra-Lite accounts for its intentional 22.2ms pacing interval so it stays crisp unless genuinely lagging
      const isLowCap = this.preset.fpsCap < 55;
      const highMs = isLowCap
        ? Math.max(HARD_PERF_LIMITS.DYNAMIC_SCALE_FRAME_MS_HIGH, (1000 / this.preset.fpsCap) * 1.25)
        : HARD_PERF_LIMITS.DYNAMIC_SCALE_FRAME_MS_HIGH;
      const lowMs = isLowCap
        ? Math.max(HARD_PERF_LIMITS.DYNAMIC_SCALE_FRAME_MS_LOW, (1000 / this.preset.fpsCap) * 1.02)
        : HARD_PERF_LIMITS.DYNAMIC_SCALE_FRAME_MS_LOW;

      if (this.rollingFrameMs > highMs && this.dynamicScale > this.preset.minDynamicScale) {
        this.dynamicScale = Math.max(this.preset.minDynamicScale, this.dynamicScale - 0.05);
        this.applyPixelRatio();
      } else if (this.rollingFrameMs < lowMs && this.dynamicScale < 1.0) {
        this.dynamicScale = Math.min(1.0, this.dynamicScale + 0.05);
        this.applyPixelRatio();
      }
    }
  }

  private getOrCreateFastRecPhong(src: THREE.Material): THREE.Material {
    if (!(src as THREE.MeshStandardMaterial).isMeshStandardMaterial) {
      return src;
    }
    const cached = this.fastRecReplacementMaterials.get(src);
    if (cached) return cached;

    const s = src as THREE.MeshStandardMaterial;
    // Respect PBR roughness physically so matte fabric/polymer/EOTech never blows out like plastic!
    const smooth = Math.max(0, 1 - s.roughness);
    const specStrength = Math.min(0.42, smooth * smooth * (0.18 + s.metalness * 0.34));
    const shininess = Math.max(6, Math.round(6 + smooth * smooth * 56));
    const phong = new THREE.MeshPhongMaterial({
      color: s.color,
      map: s.map,
      specular: new THREE.Color().setScalar(specStrength),
      shininess,
      emissive: s.emissive,
      emissiveMap: s.emissiveMap,
      emissiveIntensity: s.emissiveIntensity,
      transparent: s.transparent,
      opacity: s.opacity,
      side: s.side,
      vertexColors: s.vertexColors,
      fog: s.fog,
      depthWrite: s.depthWrite
    });
    this.fastRecReplacementMaterials.set(src, phong);
    return phong;
  }

  private upgradeHdRecPhongMaterials(): void {
    this.scene.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh || !mesh.material) return;
      if (this.fastRecOriginalMaterials.has(mesh)) return;

      // Save double CPU vertex skinning in shadow pass on distant enemies during software-VM capture
      if ((mesh as THREE.SkinnedMesh).isSkinnedMesh) {
        mesh.castShadow = false;
      }

      if (Array.isArray(mesh.material)) {
        let changed = false;
        const original = mesh.material;
        const next = original.map((m) => {
          const nm = this.getOrCreateFastRecPhong(m);
          if (nm !== m) changed = true;
          return nm;
        });
        if (changed) {
          this.fastRecOriginalMaterials.set(mesh, original);
          mesh.material = next;
        }
      } else {
        const original = mesh.material;
        const nm = this.getOrCreateFastRecPhong(original);
        if (nm !== original) {
          this.fastRecOriginalMaterials.set(mesh, original);
          mesh.material = nm;
        }
      }
    });
  }

  private disposeFastRecMaterials(restoreOriginals: boolean): void {
    if (restoreOriginals) {
      for (const [mesh, originalMat] of this.fastRecOriginalMaterials) {
        mesh.material = originalMat;
      }
    }
    this.fastRecOriginalMaterials.clear();
    for (const replacement of this.fastRecReplacementMaterials.values()) {
      replacement.dispose();
    }
    this.fastRecReplacementMaterials.clear();
    this.fastRecSceneSig = -1;
  }

  private applyPixelRatio(): void {
    if (!this.renderer) return;
    const base = Math.min(window.devicePixelRatio || 1, this.preset.maxPixelRatio);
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
    return {
      fps: this.currentFps,
      frameTimeMs: Number(this.rollingFrameMs.toFixed(1)),
      drawCalls: this.lastDrawCalls,
      triangles: this.lastTriangles,
      backend: this.backendName,
      effectiveDpr: Number(this.renderer.getPixelRatio().toFixed(2)),
      presetId: this.preset.id,
      dynamicScale: Number(this.dynamicScale.toFixed(2)),
      shadowsEnabled: this.preset.shadowsEnabled,
      isMobileDevice: this.isMobileDevice
    };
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
