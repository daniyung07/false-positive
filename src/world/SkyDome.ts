import * as THREE from 'three';
import { MeshBasicNodeMaterial } from 'three/webgpu';
import {
  Fn,
  abs,
  clamp,
  dot,
  float,
  materialOpacity,
  normalView,
  positionViewDirection,
  pow,
  smoothstep,
  uv
} from 'three/tsl';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';

interface SkyGradientStop {
  t: number;
  r: number;
  g: number;
  b: number;
}

const NIGHT_SKY_STOPS: readonly SkyGradientStop[] = [
  { t: 0.0, r: 6, g: 10, b: 20 },
  { t: 0.24, r: 15, g: 23, b: 39 },
  { t: 0.43, r: 28, g: 38, b: 56 },
  { t: 0.495, r: 59, g: 36, b: 32 }, // Distant burning quarantine city horizon glow
  { t: 0.55, r: 18, g: 24, b: 34 },
  { t: 1.0, r: 8, g: 12, b: 20 }
];

const DAY_SKY_STOPS: readonly SkyGradientStop[] = [
  { t: 0.0, r: 42, g: 60, b: 80 },
  { t: 0.22, r: 77, g: 97, b: 115 },
  { t: 0.4, r: 133, g: 145, b: 153 },
  { t: 0.475, r: 191, g: 169, b: 141 }, // Warm sunlit overcast horizon break
  { t: 0.515, r: 153, g: 146, b: 137 },
  { t: 0.58, r: 102, g: 110, b: 117 },
  { t: 1.0, r: 74, g: 82, b: 90 }
];

function sampleSmoothSkyGradient(
  stops: readonly SkyGradientStop[],
  v: number,
  outRgb: [number, number, number]
): void {
  if (v <= stops[0].t) {
    outRgb[0] = stops[0].r;
    outRgb[1] = stops[0].g;
    outRgb[2] = stops[0].b;
    return;
  }
  const last = stops.length - 1;
  if (v >= stops[last].t) {
    outRgb[0] = stops[last].r;
    outRgb[1] = stops[last].g;
    outRgb[2] = stops[last].b;
    return;
  }
  for (let i = 0; i < last; i++) {
    const a = stops[i];
    const b = stops[i + 1];
    if (v >= a.t && v <= b.t) {
      const u = (v - a.t) / (b.t - a.t);
      // C1-continuous Hermite smoothstep eliminates Mach-band creases at gradient stop junctions
      const s = u * u * (3 - 2 * u);
      outRgb[0] = a.r + (b.r - a.r) * s;
      outRgb[1] = a.g + (b.g - a.g) * s;
      outRgb[2] = a.b + (b.b - a.b) * s;
      return;
    }
  }
}

/**
 * High-frequency Interleaved Gradient Noise (IGN) sample in [0, 1).
 * Paired into a zero-mean Triangular-PDF (TPDF) ordered dither (±1.5 / 255) that breaks up 8-bit
 * quantization bands smoothly without visible Bayer grid patterns.
 */
function interleavedGradientNoise(x: number, y: number): number {
  const f = (0.06711056 * x + 0.00583715 * y) % 1;
  const g = (52.9829189 * f) % 1;
  return g < 0 ? g + 1 : g;
}

function createStormSkyTexture(night: boolean, compact = false): THREE.CanvasTexture {
  const w = compact ? 1024 : 2048;
  const h = compact ? 512 : 1024;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d')!;
  const sc = w / 2048;

  // 1. Render smooth multi-layered painterly storm clouds onto an alpha-only scratch canvas
  // so base sky, sun break, and horizon glows are evaluated in pure floating-point with zero 8-bit pre-banding.
  ctx.clearRect(0, 0, w, h);
  let seed = night ? 9123 : 4217;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };
  for (let i = 0; i < 240; i++) {
    const cx = rand() * w;
    const cy = (50 + Math.pow(rand(), 0.72) * 430) * sc;
    const rx = (110 + rand() * 300) * sc;
    const ry = (26 + rand() * 72) * sc;
    const bright = rand() > 0.48;
    const col = night
      ? bright
        ? `rgba(48, 68, 98, ${(0.09 + rand() * 0.12).toFixed(2)})`
        : `rgba(8, 12, 22, ${(0.18 + rand() * 0.2).toFixed(2)})`
      : bright
      ? `rgba(240, 232, 218, ${(0.12 + rand() * 0.16).toFixed(2)})`
      : `rgba(52, 64, 78, ${(0.14 + rand() * 0.18).toFixed(2)})`;
    for (const ox of [-w, 0, w]) {
      const gx = cx + ox;
      if (gx + rx < 0 || gx - rx > w) continue;
      ctx.save();
      ctx.translate(gx, cy);
      ctx.scale(1, ry / rx);
      const rg = ctx.createRadialGradient(0, 0, rx * 0.08, 0, 0, rx);
      rg.addColorStop(0, col);
      rg.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = rg;
      ctx.beginPath();
      ctx.arc(0, 0, rx, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }

  // 2. Float-precision atmospheric sky + periodic sun/moon halo + distant horizon ember spots + TPDF dithering (±1.5/255)
  const img = ctx.getImageData(0, 0, w, h);
  const data = img.data;
  const stops = night ? NIGHT_SKY_STOPS : DAY_SKY_STOPS;
  const rowRgb: [number, number, number] = [0, 0, 0];

  const sunX = w * 0.24;
  const sunY = h * 0.3;
  const sunRadius = 360 * sc;
  const sunInvR = 1 / sunRadius;
  const sunInnerR = night ? 175 : 255;
  const sunInnerG = night ? 212 : 245;
  const sunInnerB = night ? 250 : 218;
  const sunInnerA = night ? 0.42 : 0.68;
  const sunMidR = night ? 92 : 248;
  const sunMidG = night ? 132 : 224;
  const sunMidB = night ? 185 : 185;
  const sunMidA = night ? 0.18 : 0.28;

  const fireCentersX = [
    0.08 * w,
    0.225 * w,
    0.37 * w,
    0.515 * w,
    0.66 * w,
    0.805 * w,
    0.95 * w
  ];
  const fireY = h * 0.495;
  const fireRadius = 230 * sc;
  const fireInvR = 1 / fireRadius;
  const fireR = 235;
  const fireG = night ? 92 : 162;
  const fireB = night ? 26 : 96;
  const firePeakA = night ? 0.42 : 0.2;
  const halfW = w * 0.5;

  for (let y = 0; y < h; y++) {
    sampleSmoothSkyGradient(stops, y / (h - 1), rowRgb);
    const baseR = rowRgb[0];
    const baseG = rowRgb[1];
    const baseB = rowRgb[2];
    const dySun = y - sunY;
    const dySunSq = dySun * dySun;
    const inSunBand = Math.abs(dySun) < sunRadius;
    const dyFire = y - fireY;
    const dyFireSq = dyFire * dyFire;
    const inFireBand = Math.abs(dyFire) < fireRadius;
    const rowOff = y * w * 4;

    for (let x = 0; x < w; x++) {
      const idx = rowOff + x * 4;
      const ca = data[idx + 3] * (1 / 255);
      const invCa = 1 - ca;

      // Composite pre-rendered painterly clouds over exact floating-point sky gradient
      let r = baseR * invCa + data[idx] * ca;
      let g = baseG * invCa + data[idx + 1] * ca;
      let b = baseB * invCa + data[idx + 2] * ca;

      // Seamless periodic sun / storm-moon break (exact float smoothstep falloff -> 0 radial rings!)
      if (inSunBand) {
        let dx = Math.abs(x - sunX);
        if (dx > halfW) dx = w - dx;
        if (dx < sunRadius) {
          const dist = Math.sqrt(dx * dx + dySunSq);
          if (dist < sunRadius) {
            const u = dist * sunInvR;
            let sr: number;
            let sg: number;
            let sb: number;
            let sa: number;
            if (u < 0.31) {
              const t = u / 0.31;
              const s = t * t * (3 - 2 * t);
              sr = sunInnerR + (sunMidR - sunInnerR) * s;
              sg = sunInnerG + (sunMidG - sunInnerG) * s;
              sb = sunInnerB + (sunMidB - sunInnerB) * s;
              sa = sunInnerA + (sunMidA - sunInnerA) * s;
            } else {
              const t = (u - 0.31) / 0.69;
              const fall = 1 - t * t * (3 - 2 * t);
              sr = sunMidR;
              sg = sunMidG;
              sb = sunMidB;
              sa = sunMidA * fall;
            }
            const invSa = 1 - sa;
            r = r * invSa + sr * sa;
            g = g * invSa + sg * sa;
            b = b * invSa + sb * sa;
          }
        }
      }

      // Seamless periodic quarantined-city horizon fire glow spots
      if (inFireBand) {
        for (let fi = 0; fi < fireCentersX.length; fi++) {
          let dx = Math.abs(x - fireCentersX[fi]);
          if (dx > halfW) dx = w - dx;
          if (dx >= fireRadius) continue;
          const dist = Math.sqrt(dx * dx + dyFireSq);
          if (dist >= fireRadius) continue;
          const u = dist * fireInvR;
          const fall = 1 - u * u * (3 - 2 * u);
          const fa = firePeakA * fall;
          const invFa = 1 - fa;
          r = r * invFa + fireR * fa;
          g = g * invFa + fireG * fa;
          b = b * invFa + fireB * fa;
        }
      }

      // Triangular-PDF ordered dithering (±1.5 / 255 in 8-bit space) eliminates 100% of sky banding
      const n1 = interleavedGradientNoise(x, y);
      const n2 = interleavedGradientNoise(x + 17, y + 31);
      const dither = (n1 + n2 - 1.0) * 1.5;

      const or = r + dither;
      const og = g + dither;
      const ob = b + dither;
      data[idx] = or <= 0 ? 0 : or >= 255 ? 255 : (or + 0.5) | 0;
      data[idx + 1] = og <= 0 ? 0 : og >= 255 ? 255 : (og + 0.5) | 0;
      data[idx + 2] = ob <= 0 ? 0 : ob >= 255 ? 255 : (ob + 0.5) | 0;
      data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.format = THREE.RGBAFormat;
  tex.type = THREE.UnsignedByteType;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.generateMipmaps = false;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Shared TSL volumetric beam alpha function:
 * computes smooth Fresnel grazing fade (`normalView`, `positionViewDirection`) and smooth vertical fade (`uv().y`),
 * multiplied by `materialOpacity` so callers can animate opacity at runtime if desired.
 */
const volumetricBeamOpacityNode = Fn(() => {
  const vY = uv().y;
  const ndotv = clamp(abs(dot(normalView, positionViewDirection)), float(0.0001), float(1.0));
  const fresnel = pow(ndotv, float(2.15));
  const bottomRamp = smoothstep(float(0.0), float(0.92), vY);
  const topCapFade = float(1.0).sub(smoothstep(float(0.90), float(1.0), vY));
  const vertFade = pow(bottomRamp.max(float(0.0001)), float(1.45))
    .mul(smoothstep(float(0.0), float(0.02), vY))
    .mul(topCapFade);
  return materialOpacity.mul(fresnel).mul(vertFade);
});

/**
 * Atmospheric Quarantine Sky Dome + Distant Layered Industrial Metropolis Skyline + Night Storm Rain & Lightning.
 */
export class QuarantineAtmosphere {
  public group: THREE.Group;
  /** Optional callback fired on each Night Storm lightning strike peak (e.g. for spatial thunderclap audio). */
  public onLightningFlash?: (intensity: number) => void;

  private skyMesh: THREE.Mesh;
  private skyMat: THREE.MeshBasicMaterial;
  private daySkyTex: THREE.CanvasTexture;
  private nightSkyTex: THREE.CanvasTexture | null = null;
  private readonly compactSky: boolean;
  private skylineMesh: THREE.Mesh;
  private skylineMat: THREE.MeshBasicMaterial;
  private winTex: THREE.CanvasTexture;
  private beaconsMesh: THREE.Mesh;
  private beaconMat: THREE.MeshBasicMaterial;
  private rainLines: THREE.LineSegments;
  private rainMat: THREE.LineBasicMaterial;
  private rainPositions: Float32Array;
  private nightMode = false;
  private rainEnabled = true;
  private baseSunIntensity = 1.35;
  private lightningFlash = 0;
  private nextLightningTimer = 4.5;
  private disposed = false;

  private readonly rainCount = 340;

  constructor(scene: THREE.Scene, compactSky = false) {
    this.compactSky = compactSky;
    this.group = new THREE.Group();
    this.group.name = 'QuarantineAtmosphere';

    // 1. Pre-Baked High-Speed Overcast / Night Storm Sky Dome (1 ultra-fast draw call, 48x32 prevents zenith UV pinch!)
    // Night sky texture is lazy-baked on first Night Storm transition to save 8MB VRAM in Day mode.
    this.daySkyTex = createStormSkyTexture(false, compactSky);
    const skyGeom = new THREE.SphereGeometry(280, 48, 32);
    this.skyMat = new THREE.MeshBasicMaterial({
      map: this.daySkyTex,
      color: 0xffffff,
      side: THREE.BackSide,
      depthWrite: false,
      fog: false
    });
    this.skyMesh = new THREE.Mesh(skyGeom, this.skyMat);
    this.skyMesh.frustumCulled = false;
    this.skyMesh.renderOrder = -10;
    this.group.add(this.skyMesh);

    // 2. Distant Layered Metropolis & Industrial Port Skyline Ring (radius 158m..228m so fog creates genuine depth!)
    const bldgParts: THREE.BufferGeometry[] = [];
    const beaconParts: THREE.BufferGeometry[] = [];
    const m = new THREE.Matrix4();
    const q = new THREE.Quaternion();
    const e = new THREE.Euler();
    const pos = new THREE.Vector3();
    const unitScale = new THREE.Vector3(1, 1, 1);

    let seed = 7331;
    const rand = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    };

    const addBox = (w: number, h: number, d: number, x: number, y: number, z: number, ry: number) => {
      const g = new THREE.BoxGeometry(w, h, d);
      e.set(0, ry, 0);
      q.setFromEuler(e);
      pos.set(x, y, z);
      m.compose(pos, q, unitScale);
      g.applyMatrix4(m);
      bldgParts.push(g);
    };

    for (let i = 0; i < 72; i++) {
      const ang = (i / 72) * Math.PI * 2 + (rand() - 0.5) * 0.05;
      const dist = 160 + rand() * 68;
      const x = Math.cos(ang) * dist;
      const z = Math.sin(ang) * dist;
      const w = 11 + rand() * 20;
      const d = 11 + rand() * 18;
      const h = 16 + Math.pow(rand(), 1.45) * 62;
      addBox(w, h, d, x, h * 0.5 - 3, z, -ang);

      // Stepped skyscraper upper tier + mechanical crown for authentic city silhouette (no boring identical rectangles!)
      if (h > 30) {
        const tierH = 6 + rand() * 14;
        addBox(w * 0.68, tierH, d * 0.68, x, h + tierH * 0.5 - 3, z, -ang);
        if (rand() > 0.42) {
          const spireH = 12 + rand() * 14;
          addBox(0.65, spireH, 0.65, x, h + tierH + spireH * 0.5 - 3, z, 0);
          if (i % 3 === 0) {
            const sg = new THREE.SphereGeometry(0.85, 6, 6);
            sg.translate(x, h + tierH + spireH - 2.6, z);
            beaconParts.push(sg);
          }
        }
      } else if (rand() > 0.5) {
        // Low industrial warehouse roof gable / water tower silhouette
        addBox(w * 0.4, 4.5, d * 0.4, x, h + 0.5, z, -ang);
      }

      if (i % 9 === 0) {
        // Industrial port crane / refinery smokestack
        const sh = 40 + rand() * 22;
        const cyl = new THREE.CylinderGeometry(1.5, 2.8, sh, 8);
        cyl.translate(x + 8, sh * 0.5 - 3, z - 6);
        bldgParts.push(cyl);
      }
    }

    // High-resolution architectural office-band window texture with realistic floor clustering & blackout stories
    const winCanvas = document.createElement('canvas');
    winCanvas.width = 256;
    winCanvas.height = 512;
    const wctx = winCanvas.getContext('2d')!;
    wctx.fillStyle = '#1d242d';
    wctx.fillRect(0, 0, 256, 512);
    // Vertical structural mullions
    wctx.fillStyle = '#151b22';
    for (let mx = 0; mx < 256; mx += 32) {
      wctx.fillRect(mx, 0, 4, 512);
    }
    for (let wy = 12; wy < 500; wy += 14) {
      const floorActive = ((wy * 23) % 19) > 10; // Some floors blacked out during quarantine power failures
      wctx.fillStyle = '#12171e';
      wctx.fillRect(0, wy - 3, 256, 3); // Concrete slab spandrel band
      for (let wx = 8; wx < 248; wx += 16) {
        const r = ((wx * 37 + wy * 19) % 101) / 101;
        if (floorActive && r > 0.78) {
          wctx.fillStyle = r > 0.90 ? '#d9ab6c' : '#85a9c2';
        } else {
          wctx.fillStyle = '#161c24';
        }
        wctx.fillRect(wx, wy, 10, 6);
      }
    }
    this.winTex = new THREE.CanvasTexture(winCanvas);
    this.winTex.wrapS = THREE.RepeatWrapping;
    this.winTex.wrapT = THREE.RepeatWrapping;
    this.winTex.repeat.set(1, 2);
    this.winTex.colorSpace = THREE.SRGBColorSpace;

    this.skylineMat = new THREE.MeshBasicMaterial({
      color: 0x707d88,
      map: this.winTex,
      fog: true
    });
    const mergedSkylineGeom = mergeGeometries(bldgParts, false);
    for (let i = 0; i < bldgParts.length; i++) bldgParts[i].dispose();
    this.skylineMesh = new THREE.Mesh(mergedSkylineGeom, this.skylineMat);
    this.skylineMesh.frustumCulled = false;
    this.group.add(this.skylineMesh);

    this.beaconMat = new THREE.MeshBasicMaterial({
      color: 0xff2218,
      fog: false
    });
    const mergedBeaconGeom = mergeGeometries(beaconParts, false);
    for (let i = 0; i < beaconParts.length; i++) beaconParts[i].dispose();
    this.beaconsMesh = new THREE.Mesh(mergedBeaconGeom, this.beaconMat);
    this.beaconsMesh.frustumCulled = false;
    this.group.add(this.beaconsMesh);

    // 3. Atmospheric Falling Storm Rain Streaks (active in Night Storm; 1 draw call LineSegments)
    this.rainPositions = new Float32Array(this.rainCount * 6);
    for (let i = 0; i < this.rainCount; i++) {
      const rx = (Math.random() - 0.5) * 44;
      const ry = Math.random() * 20;
      const rz = (Math.random() - 0.5) * 44;
      const idx = i * 6;
      this.rainPositions[idx] = rx;
      this.rainPositions[idx + 1] = ry;
      this.rainPositions[idx + 2] = rz;
      this.rainPositions[idx + 3] = rx - 0.14;
      this.rainPositions[idx + 4] = ry - 0.95;
      this.rainPositions[idx + 5] = rz - 0.08;
    }
    const rainGeom = new THREE.BufferGeometry();
    rainGeom.setAttribute('position', new THREE.BufferAttribute(this.rainPositions, 3));
    this.rainMat = new THREE.LineBasicMaterial({
      color: 0x9ec0de,
      transparent: true,
      opacity: 0.28,
      depthWrite: false
    });
    this.rainLines = new THREE.LineSegments(rainGeom, this.rainMat);
    this.rainLines.visible = false;
    this.rainLines.frustumCulled = false;
    this.group.add(this.rainLines);

    scene.add(this.group);
  }

  public setBaseSunIntensity(intensity: number): void {
    this.baseSunIntensity = intensity;
  }

  public setRainEnabled(enabled: boolean): void {
    this.rainEnabled = enabled;
    this.rainLines.visible = this.nightMode && this.rainEnabled;
  }

  public setNightMode(night: boolean, baseSunIntensity?: number): void {
    this.nightMode = night;
    if (baseSunIntensity !== undefined) {
      this.baseSunIntensity = baseSunIntensity;
    }
    if (night && !this.nightSkyTex) {
      this.nightSkyTex = createStormSkyTexture(true, this.compactSky);
    }
    this.skyMat.map = night && this.nightSkyTex ? this.nightSkyTex : this.daySkyTex;
    this.skyMat.color.setHex(0xffffff);
    this.skyMat.needsUpdate = true;
    this.skylineMat.color.setHex(night ? 0x526478 : 0x8a959e);
    this.rainLines.visible = night && this.rainEnabled;
    this.lightningFlash = 0;
  }

  public update(
    dt: number,
    timeSec: number,
    cameraPos: THREE.Vector3,
    sunLight?: THREE.DirectionalLight,
    baseSunIntensity?: number
  ): void {
    if (this.disposed) return;

    // Keep sky dome centered on camera horizontally & drift storm clouds gently
    this.skyMesh.position.set(cameraPos.x, 0, cameraPos.z);
    this.skyMesh.rotation.y = timeSec * 0.008;

    // Subtle aviation warning strobe pulse
    const strobe = Math.sin(timeSec * 3.4) > 0.55 ? 1.0 : 0.25;
    this.beaconMat.color.setRGB(strobe, 0.08 * strobe, 0.06 * strobe);

    // Night storm rain & occasional dramatic distant thundercloud lightning
    if (this.nightMode) {
      this.nextLightningTimer -= dt;
      if (this.nextLightningTimer <= 0) {
        this.lightningFlash = 0.85 + Math.random() * 0.35;
        this.nextLightningTimer = 5.5 + Math.random() * 7.5;
        this.onLightningFlash?.(this.lightningFlash);
      }
      if (this.lightningFlash > 0) {
        this.lightningFlash = Math.max(0, this.lightningFlash - dt * 3.8);
      }
      const boost = 1.0 + this.lightningFlash * 1.15;
      this.skyMat.color.setRGB(boost * 0.92, boost * 0.98, boost * 1.12);
      if (baseSunIntensity !== undefined) {
        this.baseSunIntensity = baseSunIntensity;
      }
      if (sunLight) {
        // Add lightning flash delta on top of configured base night sun intensity (never clobbers RendererManager!)
        sunLight.intensity = this.baseSunIntensity + this.lightningFlash * 2.4;
      }

      // Advance rain streaks wrapped around the player/camera box
      if (this.rainLines.visible) {
        const fall = dt * 23.0;
        const windX = -dt * 3.4;
        const windZ = -dt * 1.8;
        const cx = cameraPos.x;
        const cz = cameraPos.z;
        const pos = this.rainPositions;
        for (let i = 0; i < this.rainCount; i++) {
          const idx = i * 6;
          let x = pos[idx] + windX;
          let y = pos[idx + 1] - fall;
          let z = pos[idx + 2] + windZ;
          if (y < 0.2) {
            y += 19.5;
            x = cx + (Math.random() - 0.5) * 42;
            z = cz + (Math.random() - 0.5) * 42;
          }
          if (Math.abs(x - cx) > 24) x = cx + (Math.random() - 0.5) * 42;
          if (Math.abs(z - cz) > 24) z = cz + (Math.random() - 0.5) * 42;

          pos[idx] = x;
          pos[idx + 1] = y;
          pos[idx + 2] = z;
          pos[idx + 3] = x - 0.14;
          pos[idx + 4] = y - 0.92;
          pos[idx + 5] = z - 0.07;
        }
        (this.rainLines.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
      }
    } else {
      this.skyMat.color.setHex(0xffffff);
    }
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.onLightningFlash = undefined;
    this.group.removeFromParent();

    this.daySkyTex.dispose();
    this.nightSkyTex?.dispose();
    this.nightSkyTex = null;
    this.winTex.dispose();

    this.skyMesh.geometry.dispose();
    this.skylineMesh.geometry.dispose();
    this.beaconsMesh.geometry.dispose();
    this.rainLines.geometry.dispose();

    this.skyMat.dispose();
    this.skylineMat.dispose();
    this.beaconMat.dispose();
    this.rainMat.dispose();
  }
}

/**
 * Soft-Fresnel Volumetric Light Beam Material.
 * Uses TSL `MeshBasicNodeMaterial` (`three/webgpu` + `three/tsl`) when `useNodeMaterials` is true (default),
 * with a legacy `THREE.ShaderMaterial` fallback strictly when `useNodeMaterials === false` (`WebGLRenderer`).
 * Smoothly fades grazing cylinder edges AND vertical distance so light beams look like real volumetric fog shafts.
 */
export function createVolumetricBeamMaterial(
  colorHex: number,
  opacity = 0.24,
  useNodeMaterials = true
): THREE.Material {
  if (useNodeMaterials) {
    const mat = new MeshBasicNodeMaterial({
      color: colorHex,
      opacity,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
      fog: false
    });
    mat.opacityNode = volumetricBeamOpacityNode();
    return mat;
  }

  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uColor: { value: new THREE.Color(colorHex) },
      uOpacity: { value: opacity }
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vNormalView;
      varying vec3 vViewDir;
      void main() {
        vUv = uv;
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vNormalView = normalize(normalMatrix * normal);
        vViewDir = normalize(-mvPos.xyz);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor;
      uniform float uOpacity;
      varying vec2 vUv;
      varying vec3 vNormalView;
      varying vec3 vViewDir;
      void main() {
        // Grazing angle fade kills sharp geometric side edges completely!
        float ndotv = clamp(abs(dot(normalize(vNormalView), normalize(vViewDir))), 0.0001, 1.0);
        float fresnel = pow(ndotv, 2.15);
        // Smooth vertical falloff: brightest near lamp head (vUv.y = 1), fading softly to 0 at ground (vUv.y = 0)
        float bottomRamp = smoothstep(0.0, 0.92, vUv.y);
        float topCapFade = 1.0 - smoothstep(0.90, 1.0, vUv.y);
        float vertFade = pow(max(bottomRamp, 0.0001), 1.45) * smoothstep(0.0, 0.02, vUv.y) * topCapFade;
        float alpha = fresnel * vertFade * uOpacity;
        gl_FragColor = vec4(uColor, alpha);
      }
    `
  });
}

/**
 * Soft radial additive glow halo texture for lamp fixtures, beacons, and muzzle flashes.
 */
export function createRadialGlowTexture(innerHex: string, outerRgba: string): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d')!;
  const g = ctx.createRadialGradient(32, 32, 1, 32, 32, 32);
  g.addColorStop(0.0, innerHex);
  g.addColorStop(0.28, innerHex);
  g.addColorStop(0.6, outerRgba);
  g.addColorStop(1.0, 'rgba(0,0,0,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}
