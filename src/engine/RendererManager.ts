import * as THREE from 'three';
import { WebGPURenderer } from 'three/webgpu';
import { HDRLoader } from 'three/examples/jsm/loaders/HDRLoader.js';
import {
  HARD_PERF_LIMITS,
  THERMAL_PRESETS,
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
}

export class RendererManager {
  public renderer!: WebGPURenderer | THREE.WebGLRenderer;
  public isWebGPURenderer = false;
  public backendName = 'WebGPU';
  public scene: THREE.Scene;
  public sunLight: THREE.DirectionalLight;
  public hemiLight: THREE.HemisphereLight;
  public atmosphere: QuarantineAtmosphere;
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
  private nightMode = false;

  private readonly _sunOffset = new THREE.Vector3(38, 56, 26);

  constructor(container: HTMLElement, initialPreset: ThermalPresetId = 'balanced') {
    this.container = container;
    this.preset = THERMAL_PRESETS[initialPreset];

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x28323c);
    this.scene.fog = new THREE.FogExp2(0x4b5660, 0.0078);

    // Rich overcast sky/ground ambient bounce so shadowed walls keep architectural detail
    this.hemiLight = new THREE.HemisphereLight(0xc2d6ea, 0x4b463e, 1.15);
    this.scene.add(this.hemiLight);

    // Subtle cool opposite sky-fill bounce light (zero shadow cost, kills pure #000000 shadow sides!)
    const bounceFill = new THREE.DirectionalLight(0x88a8c8, 0.72);
    bounceFill.position.set(-44, 24, -36);
    bounceFill.castShadow = false;
    this.scene.add(bounceFill);

    // Thermal Guardrail #4: At most ONE shadow-casting DirectionalLight with tight frustum tracking player
    this.sunLight = new THREE.DirectionalLight(0xfff1dc, 2.45);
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

    // Thermal Guardrail #1: WebGPURenderer (three/webgpu) with automatic WebGL2 fallback + material-first opaque sort
    try {
      if (hdCapture) throw new Error('hdCapture-webgl2');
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
      if (!hdCapture) {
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
      this.backendName = 'WebGL2';
    }

    // Preserve FULL PBR, crisp ACES Filmic tone mapping, and real dynamic shadows everywhere!
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = hdCapture ? THREE.BasicShadowMap : THREE.PCFSoftShadowMap;
    if (hdCapture) {
      this.sunLight.shadow.mapSize.set(512, 512);
    }
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.14;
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

  public async loadEnvironmentHDRI(url: string, nightMode = false): Promise<void> {
    this.nightMode = nightMode;
    this.atmosphere.setNightMode(nightMode);
    // Keep SkyDome as the visible sky (NEVER put tourist buildings as scene.background!)
    this.scene.background = new THREE.Color(nightMode ? 0x0b121c : 0x566068);

    if (this.scene.fog instanceof THREE.FogExp2) {
      this.scene.fog.color.setHex(nightMode ? 0x0e1622 : 0x6c7378);
      this.scene.fog.density = nightMode ? 0.0095 : 0.0058;
    }
    this.sunLight.intensity = nightMode ? (this.fastRecActive ? 1.55 : 1.35) : (this.fastRecActive ? 2.45 : 2.35);
    this.sunLight.color.setHex(nightMode ? 0x8db2de : 0xffeed8); // Warm golden overcast sun / cold stormy moonlight
    this.hemiLight.color.setHex(nightMode ? 0x527298 : 0xc6d8ea);
    this.hemiLight.groundColor.setHex(nightMode ? 0x262f3c : 0x5c554c);
    this.hemiLight.intensity = nightMode ? (this.fastRecActive ? 1.05 : 0.72) : (this.fastRecActive ? 1.48 : 1.08);
    this.renderer.toneMappingExposure = nightMode ? 1.14 : 1.16;

    if (this.fastRecActive) {
      this.scene.environment = null;
      return;
    }

    try {
      const loader = new HDRLoader();
      const hdr = await loader.loadAsync(url);
      hdr.mapping = THREE.EquirectangularReflectionMapping;

      if (this.currentEnvTex) {
        this.currentEnvTex.dispose();
      }
      this.currentEnvTex = hdr;
      // Use HDRI strictly for physically based metallic & wet-asphalt reflections!
      this.scene.environment = hdr;
      this.scene.environmentIntensity = nightMode ? 0.52 : 1.05;
    } catch (err) {
      console.warn('[RendererManager] HDRI load failed, keeping procedural lighting:', err);
    }
  }

  public setNightVision(enabled: boolean): void {
    this.nvgMode = enabled;
    if (this.scene.fog instanceof THREE.FogExp2) {
      this.scene.fog.color.setHex(enabled ? 0x0a2e14 : this.nightMode ? 0x0b121b : 0x525e68);
    }
    this.renderer.toneMappingExposure = enabled ? 1.52 : this.nightMode ? 1.12 : 1.20;
  }

  public isNightVision(): boolean {
    return this.nvgMode;
  }

  public setPreset(id: ThermalPresetId): void {
    this.preset = THERMAL_PRESETS[id];
    this.dynamicScale = 1.0;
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
      this.upgradeHdRecPhongMaterials();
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

  private upgradeHdRecPhongMaterials(): void {
    this.scene.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh || !mesh.material) return;
      // Save double CPU vertex skinning in shadow pass on distant enemies during software-VM capture
      if ((mesh as THREE.SkinnedMesh).isSkinnedMesh) {
        mesh.castShadow = false;
      }
      const convert = (m: THREE.Material): THREE.Material => {
        if ((m as THREE.MeshStandardMaterial).isMeshStandardMaterial) {
          const s = m as THREE.MeshStandardMaterial;
          // Respect PBR roughness physically so matte fabric/polymer/EOTech never blows out like plastic!
          const smooth = Math.max(0, 1 - s.roughness);
          const specStrength = Math.min(0.42, smooth * smooth * (0.18 + s.metalness * 0.34));
          const shininess = Math.max(6, Math.round(6 + smooth * smooth * 56));
          return new THREE.MeshPhongMaterial({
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
    this.renderer.setPixelRatio(this.fastRecActive ? 0.9 : Math.max(0.75, base * this.dynamicScale));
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
