import * as THREE from 'three';
import { WebGPURenderer } from 'three/webgpu';
import { HDRLoader } from 'three/examples/jsm/loaders/HDRLoader.js';
import {
  HARD_PERF_LIMITS,
  THERMAL_PRESETS,
  type ThermalPreset,
  type ThermalPresetId
} from '../config/thermalPresets';

export interface RendererStats {
  fps: number;
  frameTimeMs: number;
  drawCalls: number;
  triangles: number;
  backend: string;
  effectiveDpr: number;
  presetId: ThermalPresetId;
  dynamicScale: number;
}

export class RendererManager {
  public renderer!: WebGPURenderer | THREE.WebGLRenderer;
  public isWebGPURenderer = false;
  public backendName = 'WebGPU';
  public scene: THREE.Scene;
  public sunLight: THREE.DirectionalLight;
  public hemiLight: THREE.HemisphereLight;
  public preset: ThermalPreset;

  private container: HTMLElement;
  private dynamicScale = 1.0;
  private rollingFrameMs = 16.6;
  private fpsSamples = 0;
  private fpsTimer = 0;
  private currentFps = 60;
  private lastRenderTime = 0;
  private currentEnvTex: THREE.Texture | null = null;
  private nvgMode = false;

  private readonly _sunOffset = new THREE.Vector3(38, 56, 26);

  constructor(container: HTMLElement, initialPreset: ThermalPresetId = 'balanced') {
    this.container = container;
    this.preset = THERMAL_PRESETS[initialPreset];

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x161b20);
    this.scene.fog = new THREE.FogExp2(0x1b2127, 0.0115);

    // Subtle overcast sky/ground ambient bounce
    this.hemiLight = new THREE.HemisphereLight(0x8fa8be, 0x26231f, 0.72);
    this.scene.add(this.hemiLight);

    // Thermal Guardrail #4: At most ONE shadow-casting DirectionalLight with tight frustum tracking player
    this.sunLight = new THREE.DirectionalLight(0xdce7f2, 2.35);
    this.sunLight.position.copy(this._sunOffset);
    this.sunLight.castShadow = true;
    this.sunLight.shadow.mapSize.set(this.preset.shadowMapSize, this.preset.shadowMapSize);
    this.sunLight.shadow.camera.near = 6;
    this.sunLight.shadow.camera.far = 140;
    const d = this.preset.shadowDistance;
    this.sunLight.shadow.camera.left = -d;
    this.sunLight.shadow.camera.right = d;
    this.sunLight.shadow.camera.top = d;
    this.sunLight.shadow.camera.bottom = -d;
    this.sunLight.shadow.bias = -0.0005;
    this.sunLight.shadow.normalBias = 0.025;
    this.scene.add(this.sunLight);
    this.scene.add(this.sunLight.target);
  }

  public async init(): Promise<void> {
    const params = new URLSearchParams(window.location.search);
    const fastRec = params.get('fastRec') === '1';
    this.fastRecActive = fastRec;

    // Thermal Guardrail #1: WebGPURenderer (three/webgpu) with automatic WebGL2 fallback + material-first opaque sort
    try {
      if (fastRec) throw new Error('fastRec-webgl2');
      const gpuRenderer = new WebGPURenderer({
        antialias: true,
        powerPreference: this.preset.powerPreference
      });
      await gpuRenderer.init();
      this.renderer = gpuRenderer;
      this.isWebGPURenderer = true;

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
      if (!fastRec) {
        console.warn('[RendererManager] WebGPURenderer unavailable, falling back to WebGL2Renderer:', err);
      }
      const glRenderer = new THREE.WebGLRenderer({
        antialias: !fastRec,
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
      this.backendName = 'WebGL2';
    }

    this.renderer.shadowMap.enabled = !fastRec;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = fastRec ? THREE.NoToneMapping : THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

    if (fastRec) {
      this.dynamicScale = 0.65;
    }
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

  public async loadEnvironmentHDRI(url: string, nightMode = false): Promise<void> {
    try {
      const loader = new HDRLoader();
      const hdr = await loader.loadAsync(url);
      hdr.mapping = THREE.EquirectangularReflectionMapping;

      if (this.currentEnvTex) {
        this.currentEnvTex.dispose();
      }
      this.currentEnvTex = hdr;
      this.scene.background = hdr;
      if (this.fastRecActive) {
        this.scene.environment = null;
        this.scene.backgroundBlurriness = 0;
        this.scene.backgroundIntensity = nightMode ? 0.58 : 0.96;
        if (this.scene.fog instanceof THREE.FogExp2) {
          this.scene.fog.color.setHex(nightMode ? 0x0c141f : 0x5d6c7a);
          this.scene.fog.density = nightMode ? 0.012 : 0.0068;
        }
        this.sunLight.intensity = nightMode ? 1.85 : 2.65;
        this.sunLight.color.setHex(nightMode ? 0x99bce8 : 0xf7faff);
        this.hemiLight.groundColor.setHex(nightMode ? 0x1e2836 : 0x525c68);
        this.hemiLight.intensity = nightMode ? 1.15 : 1.75;
        return;
      }
      this.scene.environment = hdr;
      this.scene.backgroundBlurriness = 0.06;
      this.scene.backgroundIntensity = nightMode ? 0.45 : 0.78;
      this.scene.environmentIntensity = nightMode ? 0.62 : 1.15;
      if (this.scene.fog instanceof THREE.FogExp2) {
        this.scene.fog.color.setHex(nightMode ? 0x0c1218 : 0x4b5661);
        this.scene.fog.density = nightMode ? 0.014 : 0.0085;
      }
      this.sunLight.intensity = nightMode ? 1.25 : 2.65;
      this.sunLight.color.setHex(nightMode ? 0x8eaad0 : 0xeef3f8);
      this.hemiLight.intensity = nightMode ? 0.5 : 0.92;
      this.renderer.toneMappingExposure = nightMode ? 1.05 : 1.22;
    } catch (err) {
      console.warn('[RendererManager] HDRI load failed, keeping procedural lighting:', err);
    }
  }

  public setNightVision(enabled: boolean): void {
    this.nvgMode = enabled;
    if (this.scene.fog instanceof THREE.FogExp2) {
      this.scene.fog.color.setHex(enabled ? 0x0a2e14 : 0x1b2127);
    }
    this.renderer.toneMappingExposure = enabled ? 1.48 : 1.08;
  }

  public isNightVision(): boolean {
    return this.nvgMode;
  }

  public setPreset(id: ThermalPresetId): void {
    this.preset = THERMAL_PRESETS[id];
    const fastRec = new URLSearchParams(window.location.search).get('fastRec') === '1';
    this.dynamicScale = fastRec ? 0.55 : 1.0;
    this.applyPixelRatio();

    // Update shadow map budget
    this.sunLight.shadow.mapSize.set(this.preset.shadowMapSize, this.preset.shadowMapSize);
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
  }

  public setFpsCap(fps: number): void {
    this.preset = { ...this.preset, fpsCap: fps };
  }

  public onResize(): void {
    const w = this.container.clientWidth || window.innerWidth;
    const h = this.container.clientHeight || window.innerHeight;
    this.applyPixelRatio();
    this.renderer.setSize(w, h, false);
  }

  public updateSunTarget(playerPos: THREE.Vector3): void {
    // Snap shadow camera target to texel grid to prevent shimmering
    const snap = 1.0;
    const tx = Math.round(playerPos.x / snap) * snap;
    const tz = Math.round(playerPos.z / snap) * snap;
    this.sunLight.target.position.set(tx, 0, tz);
    this.sunLight.position.set(tx + this._sunOffset.x, this._sunOffset.y, tz + this._sunOffset.z);
    this.sunLight.target.updateMatrixWorld();
  }

  public shouldRenderFrame(nowMs: number): boolean {
    const minInterval = 1000 / Math.max(24, this.preset.fpsCap);
    if (nowMs - this.lastRenderTime < minInterval - 0.8) {
      return false;
    }
    this.lastRenderTime = nowMs;
    return true;
  }

  private lastDrawCalls = 0;
  private lastTriangles = 0;

  private fastRecActive = false;

  public render(camera: THREE.Camera, frameDeltaMs: number): void {
    if (this.fastRecActive) {
      this.upgradeFastRecMaterials();
    }
    this.renderer.render(this.scene, camera);
    const renderInfo = this.renderer.info.render as unknown as { drawCalls?: number; calls: number; triangles: number };
    const dc = typeof renderInfo.drawCalls === 'number' && renderInfo.drawCalls > 0 ? renderInfo.drawCalls : renderInfo.calls;
    if (dc > 0) this.lastDrawCalls = dc;
    if (renderInfo.triangles > 0) this.lastTriangles = renderInfo.triangles;

    // Rolling frame time + dynamic resolution scaling when frame time > 20ms
    this.rollingFrameMs = this.rollingFrameMs * 0.92 + Math.min(frameDeltaMs, 80) * 0.08;
    this.fpsSamples++;
    this.fpsTimer += frameDeltaMs;
    if (this.fpsTimer >= 500) {
      this.currentFps = Math.round((this.fpsSamples * 1000) / this.fpsTimer);
      this.fpsSamples = 0;
      this.fpsTimer = 0;

      if (!this.fastRecActive) {
        if (this.rollingFrameMs > HARD_PERF_LIMITS.DYNAMIC_SCALE_FRAME_MS_HIGH && this.dynamicScale > this.preset.minDynamicScale) {
          this.dynamicScale = Math.max(this.preset.minDynamicScale, this.dynamicScale - 0.05);
          this.applyPixelRatio();
        } else if (this.rollingFrameMs < HARD_PERF_LIMITS.DYNAMIC_SCALE_FRAME_MS_LOW && this.dynamicScale < 1.0) {
          this.dynamicScale = Math.min(1.0, this.dynamicScale + 0.05);
          this.applyPixelRatio();
        }
      }
    }
  }

  private upgradeFastRecMaterials(): void {
    this.scene.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh || !mesh.material) return;
      const convert = (m: THREE.Material): THREE.Material => {
        if ((m as THREE.MeshStandardMaterial).isMeshStandardMaterial) {
          const s = m as THREE.MeshStandardMaterial;
          return new THREE.MeshLambertMaterial({
            color: s.color,
            map: s.map,
            emissive: s.emissive,
            emissiveIntensity: s.emissiveIntensity,
            transparent: s.transparent,
            opacity: s.opacity,
            side: s.side,
            vertexColors: s.vertexColors,
            fog: s.fog
          });
        }
        return m;
      };
      if (Array.isArray(mesh.material)) {
        let changed = false;
        const next = mesh.material.map((m) => {
          const nm = convert(m);
          if (nm !== m) changed = true;
          return nm;
        });
        if (changed) mesh.material = next;
      } else {
        const nm = convert(mesh.material);
        if (nm !== mesh.material) mesh.material = nm;
      }
    });
  }

  private applyPixelRatio(): void {
    const base = Math.min(window.devicePixelRatio || 1, this.preset.maxPixelRatio);
    this.renderer.setPixelRatio(Math.max(this.fastRecActive ? 0.5 : 0.65, base * this.dynamicScale));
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
      dynamicScale: Number(this.dynamicScale.toFixed(2))
    };
  }

  public dispose(): void {
    if (this.currentEnvTex) {
      this.currentEnvTex.dispose();
    }
    this.renderer.dispose();
  }
}
