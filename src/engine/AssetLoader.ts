import * as THREE from 'three';
import { GLTFLoader, type GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/examples/jsm/loaders/KTX2Loader.js';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import * as SkeletonUtils from 'three/examples/jsm/utils/SkeletonUtils.js';
import type { WebGPURenderer } from 'three/webgpu';
import type { WeaponId } from '../config/weapons';
import type { SurvivorProfile } from '../config/characters';
import type { HumanSpec, ZombieSpec } from '../config/enemies';

export type WorldWeaponModelId = WeaponId | 'remington_700';
export type HitFlashVariant = 'crimson' | 'acid' | 'spark';

export interface PBRTextureSet {
  diff: THREE.Texture;
  nor: THREE.Texture;
  arm: THREE.Texture;
}

export interface RiggedActorInstance {
  root: THREE.Group;
  model: THREE.Object3D;
  mixer: THREE.AnimationMixer;
  actions: Record<string, THREE.AnimationAction>;
  weaponSocket: THREE.Group | null;
  headBone: THREE.Bone | null;
  spineBone: THREE.Bone | null;
  spine2Bone: THREE.Bone | null;
  leftArmBone: THREE.Bone | null;
  leftForeArmBone: THREE.Bone | null;
  rightArmBone: THREE.Bone | null;
  rightForeArmBone: THREE.Bone | null;
  meshes: THREE.SkinnedMesh[];
  /** Per-instance owned materials (empty when sharing archetype materials to avoid cross-instance mutation). */
  materials: THREE.Material[];
  /** Steady-state materials aligned 1:1 with `meshes` (shared per archetype for minimal draw calls & state changes). */
  baseMaterials: THREE.Material[];
  /** Cache key per SkinnedMesh for zero-alloc hit-flash material swaps. */
  materialKeys: string[];
  isZombie?: boolean;
  hasShield?: boolean;
  visorMerged?: boolean;
  sourceDiffuseMap?: THREE.Texture | null;
  hitFlashActive?: HitFlashVariant | null;
  ventMesh?: THREE.Mesh;
}

export interface HumanDecorationResult {
  laserLine?: THREE.Line;
  shieldMesh?: THREE.Mesh;
  ventMesh?: THREE.Mesh;
}

interface TacticalArmorPalette {
  id: string;
  armorHex: number;
  undersuitHex: number;
  accentHex: number;
  visorHex: number;
  visorEmissive: number;
  roughness: number;
  metalness: number;
  plateBoost: number;
}

const SURVIVOR_ARMOR_PALETTES: Record<SurvivorProfile['id'], TacticalArmorPalette> = {
  marcus: {
    id: 'surv_marcus',
    armorHex: 0x6c7d5e,      // Olive-Drab / Ranger Green tactical armor
    undersuitHex: 0x2b3324,  // Dark Ranger olive-charcoal ripstop
    accentHex: 0xc9a24b,     // Warm tactical gold/sand stripes
    visorHex: 0x3a9bd5,
    visorEmissive: 1.05,
    roughness: 0.84,
    metalness: 0.1,
    plateBoost: 1.12
  },
  elena: {
    id: 'surv_elena',
    armorHex: 0x425461,      // Dark CBRN Slate-Charcoal armor
    undersuitHex: 0x1e2830,  // Sealed CBRN neoprene undersuit
    accentHex: 0xf4c425,     // Bright hazard-yellow collar/helmet/waist stripes
    visorHex: 0x44ff77,
    visorEmissive: 1.15,
    roughness: 0.78,
    metalness: 0.16,
    plateBoost: 1.14
  },
  leo: {
    id: 'surv_leo',
    armorHex: 0x343942,      // Stealth Recon Matte Charcoal-Black
    undersuitHex: 0x171a20,  // Matte stealth carbon undersuit
    accentHex: 0x82a0bc,     // Cool gunmetal-steel stealth highlights
    visorHex: 0x77d4ff,
    visorEmissive: 1.15,
    roughness: 0.68,
    metalness: 0.24,
    plateBoost: 1.16
  },
  talia: {
    id: 'surv_talia',
    armorHex: 0xcfd9e3,      // Clinical Ivory-White / Light Bio-Lab Coat armor
    undersuitHex: 0x1f3654,  // Deep Clinical Navy tactical vest & undersuit
    accentHex: 0x1fb5ad,     // Clinical bio-teal medical stripes
    visorHex: 0x2ec4b6,
    visorEmissive: 1.1,
    roughness: 0.76,
    metalness: 0.08,
    plateBoost: 1.14
  },
  jax: {
    id: 'surv_jax',
    armorHex: 0x4d4640,      // Heavy EOD Dark Graphite-Brown armor
    undersuitHex: 0x221f1c,  // Heavy ballistic Kevlar charcoal
    accentHex: 0xe67e22,     // Safety-orange EOD ballistic trim
    visorHex: 0xff9f38,
    visorEmissive: 1.15,
    roughness: 0.8,
    metalness: 0.18,
    plateBoost: 1.12
  }
};

const PURGE_ARMOR_PALETTES: Record<HumanSpec['id'], TacticalArmorPalette> = {
  trooper: {
    id: 'purge_trooper',
    armorHex: 0x2f363f,
    undersuitHex: 0x171b20,
    accentHex: 0xe5a424,
    visorHex: 0xffbb22,
    visorEmissive: 1.55,
    roughness: 0.82,
    metalness: 0.16,
    plateBoost: 1.1
  },
  breacher: {
    id: 'purge_breacher',
    armorHex: 0x3e322c,
    undersuitHex: 0x1c1715,
    accentHex: 0xe85d1e,
    visorHex: 0xff7722,
    visorEmissive: 1.55,
    roughness: 0.82,
    metalness: 0.16,
    plateBoost: 1.12
  },
  shield: {
    id: 'purge_shield',
    armorHex: 0x242c37,
    undersuitHex: 0x13171e,
    accentHex: 0xd49b24,
    visorHex: 0xffcc33,
    visorEmissive: 1.55,
    roughness: 0.76,
    metalness: 0.22,
    plateBoost: 1.14
  },
  watchman: {
    id: 'purge_watchman',
    armorHex: 0x303a32,
    undersuitHex: 0x171c18,
    accentHex: 0xd62424,
    visorHex: 0xff2222,
    visorEmissive: 1.65,
    roughness: 0.84,
    metalness: 0.14,
    plateBoost: 1.1
  },
  warden: {
    id: 'purge_warden',
    armorHex: 0x232730,
    undersuitHex: 0x12141a,
    accentHex: 0xff4411,
    visorHex: 0xff4411,
    visorEmissive: 1.85,
    roughness: 0.66,
    metalness: 0.28,
    plateBoost: 1.18
  }
};

const _xfMat = new THREE.Matrix4();
const _xfQuat = new THREE.Quaternion();
const _xfEuler = new THREE.Euler();
const _xfPos = new THREE.Vector3();
const _xfScale = new THREE.Vector3();
const _xfColor = new THREE.Color();

/**
 * Transforms a primitive BufferGeometry cleanly before merging into 1 draw call.
 * Always disposes the source indexed geometry after `toNonIndexed()` to prevent GPU buffer leaks,
 * and optionally stamps uniform RGB vertex colors so multi-tone assemblies render in 1 draw call.
 */
function xformGeom(
  geom: THREE.BufferGeometry,
  px = 0,
  py = 0,
  pz = 0,
  rx = 0,
  ry = 0,
  rz = 0,
  colorHex?: number,
  sx = 1,
  sy = 1,
  sz = 1
): THREE.BufferGeometry {
  let g: THREE.BufferGeometry;
  if (geom.index) {
    g = geom.toNonIndexed();
    geom.dispose();
  } else {
    g = geom;
  }

  _xfEuler.set(rx, ry, rz);
  _xfQuat.setFromEuler(_xfEuler);
  _xfPos.set(px, py, pz);
  _xfScale.set(sx, sy, sz);
  _xfMat.compose(_xfPos, _xfQuat, _xfScale);
  g.applyMatrix4(_xfMat);

  if (!g.getAttribute('normal')) {
    g.computeVertexNormals();
  }

  if (colorHex !== undefined) {
    const posAttr = g.getAttribute('position');
    const count = posAttr.count;
    const colors = new Float32Array(count * 3);
    _xfColor.setHex(colorHex);
    for (let i = 0; i < count; i++) {
      const o = i * 3;
      colors[o] = _xfColor.r;
      colors[o + 1] = _xfColor.g;
      colors[o + 2] = _xfColor.b;
    }
    g.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  }

  return g;
}

/**
 * Merges an array of non-indexed BufferGeometries and disposes every intermediate geometry.
 */
function mergeAndDispose(parts: THREE.BufferGeometry[]): THREE.BufferGeometry {
  const merged = mergeGeometries(parts, false);
  for (let i = 0; i < parts.length; i++) {
    parts[i].dispose();
  }
  if (!merged) {
    throw new Error('AssetLoader: mergeGeometries returned null due to mismatched attributes.');
  }
  return merged;
}

function createWeaponSurfaceTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#d4d8de';
  ctx.fillRect(0, 0, 128, 128);

  let seed = 313;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  // Brushed machined metal grain & subtle micro-wear (multiplies cleanly with vertexColors)
  for (let y = 0; y < 128; y += 2) {
    const v = Math.floor(196 + rand() * 34);
    ctx.fillStyle = `rgb(${v},${v + 2},${v + 4})`;
    ctx.fillRect(0, y, 128, 2);
  }
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.14)';
  ctx.lineWidth = 1;
  for (let i = 0; i < 20; i++) {
    const y = rand() * 128;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(128, y);
    ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2, 2);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createZombieSkinTexture(variant: 'default' | 'spitter' | 'bloodied' | 'shadow'): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext('2d')!;

  // Dark gritty tattered quarantine rags + necrotic mottled flesh base (high survival-horror contrast!)
  ctx.fillStyle =
    variant === 'shadow' ? '#252a30' : variant === 'spitter' ? '#364232' : variant === 'bloodied' ? '#3f3632' : '#3a4036';
  ctx.fillRect(0, 0, 256, 256);

  let seed = variant === 'shadow' ? 401 : variant === 'spitter' ? 709 : variant === 'bloodied' ? 919 : 211;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  // Mottled necrotic flesh patches & dark soot/grime cloth tears
  for (let i = 0; i < 160; i++) {
    const x = rand() * 256;
    const y = rand() * 256;
    const r = 6 + rand() * 22;
    const dark = rand() > 0.38;
    ctx.fillStyle = dark
      ? `rgba(14, 16, 14, ${(0.28 + rand() * 0.34).toFixed(2)})`
      : `rgba(128, 134, 114, ${(0.22 + rand() * 0.26).toFixed(2)})`;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }

  // Deep arterial bloodstains & visceral lacerations
  const stainCount = variant === 'bloodied' ? 54 : 28;
  for (let i = 0; i < stainCount; i++) {
    const x = rand() * 256;
    const y = rand() * 256;
    const rw = 6 + rand() * 20;
    const rh = 8 + rand() * 30;
    ctx.fillStyle =
      variant === 'spitter' && i % 3 === 0
        ? `rgba(82, 148, 38, ${(0.45 + rand() * 0.32).toFixed(2)})`
        : `rgba(104, 14, 14, ${(0.5 + rand() * 0.36).toFixed(2)})`;
    ctx.beginPath();
    ctx.ellipse(x, y, rw, rh, rand() * Math.PI, 0, Math.PI * 2);
    ctx.fill();
  }

  // Jagged torn cloth & scar seams
  ctx.strokeStyle = 'rgba(12, 10, 10, 0.58)';
  ctx.lineWidth = 2.0;
  for (let i = 0; i < 32; i++) {
    ctx.beginPath();
    const x = rand() * 256;
    const y = rand() * 256;
    ctx.moveTo(x, y);
    ctx.lineTo(x + (rand() - 0.5) * 48, y + (rand() - 0.5) * 48);
    ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(3, 3);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export class AssetLoader {
  private gltfLoader: GLTFLoader;
  private ktx2Loader: KTX2Loader;
  private texLoader: THREE.TextureLoader;
  private cdnPrefix: string;

  private gltfCache = new Map<string, GLTF>();
  private pbrCache = new Map<string, PBRTextureSet>();
  private weaponGeomCache = new Map<WorldWeaponModelId, THREE.BufferGeometry>();
  private zombieTexCache = new Map<string, THREE.CanvasTexture>();
  private tacticalTexCache = new Map<string, THREE.CanvasTexture>();
  private mergedHumanGeomCache = new Map<GLTF, THREE.BufferGeometry>();
  private visorEmissiveMaskTex: THREE.CanvasTexture | null = null;

  // Shared per-archetype materials & geometries (slashes draw calls & material state switches!)
  private archetypeMatCache = new Map<string, THREE.MeshStandardMaterial>();
  private hitFlashMatCache = new Map<string, THREE.MeshStandardMaterial>();
  private visorMatCache = new Map<string, THREE.MeshStandardMaterial>();
  private attachmentGeomCache = new Map<string, THREE.BufferGeometry>();
  private attachmentMatCache = new Map<string, THREE.MeshStandardMaterial>();

  private weaponSurfaceTex: THREE.CanvasTexture;
  private sharedWeaponMat: THREE.MeshStandardMaterial;
  private sharedLaserMat: THREE.LineBasicMaterial;
  private disposed = false;

  constructor(renderer: WebGPURenderer | THREE.WebGLRenderer) {
    this.cdnPrefix = (import.meta.env.VITE_ASSET_CDN_URL as string | undefined)?.replace(/\/$/, '') ?? '';

    this.texLoader = new THREE.TextureLoader();
    this.gltfLoader = new GLTFLoader();
    this.ktx2Loader = new KTX2Loader();
    this.ktx2Loader.setTranscoderPath('./decoders/');
    try {
      this.ktx2Loader.detectSupport(renderer as unknown as THREE.WebGLRenderer);
    } catch {
      // Safe fallback
    }
    this.gltfLoader.setKTX2Loader(this.ktx2Loader);

    this.weaponSurfaceTex = createWeaponSurfaceTexture();
    this.sharedWeaponMat = new THREE.MeshStandardMaterial({
      map: this.weaponSurfaceTex,
      color: 0xffffff,
      vertexColors: true,
      roughness: 0.56,
      metalness: 0.44
    });
    this.sharedWeaponMat.userData.sharedMaterial = true;

    this.sharedLaserMat = new THREE.LineBasicMaterial({
      color: 0xff2424,
      transparent: true,
      opacity: 0.62,
      blending: THREE.AdditiveBlending
    });
    this.sharedLaserMat.userData.sharedMaterial = true;
  }

  private getZombieSkinTexture(variant: 'default' | 'spitter' | 'bloodied' | 'shadow'): THREE.CanvasTexture {
    let tex = this.zombieTexCache.get(variant);
    if (!tex) {
      tex = createZombieSkinTexture(variant);
      this.zombieTexCache.set(variant, tex);
    }
    return tex;
  }

  /**
   * Shared 128x128 non-mipmapped emissive mask with pure white strictly inside the zero-overlap
   * visor UV cell [u: 0.0625..0.125, v: 0.1875..0.25], enabling glowing visors inside the single
   * merged human SkinnedMesh with ZERO extra visor draw calls!
   */
  private getVisorEmissiveMask(): THREE.CanvasTexture {
    if (this.visorEmissiveMaskTex) return this.visorEmissiveMaskTex;
    const size = 128;
    const c = document.createElement('canvas');
    c.width = size;
    c.height = size;
    const ctx = c.getContext('2d')!;
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, size, size);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(8, 24, 8, 8); // Exact [0.0625..0.125, 0.1875..0.25] UV cell (flipY = false)

    const tex = new THREE.CanvasTexture(c);
    tex.flipY = false;
    tex.colorSpace = THREE.NoColorSpace;
    tex.generateMipmaps = false;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.needsUpdate = true;
    this.visorEmissiveMaskTex = tex;
    return tex;
  }

  /**
   * Bakes a cached 512x512 photorealistic tactical albedo map ONCE per survivor / Purge Corps class
   * directly from `soldier.glb`'s diffuse atlas — preserving all armor scratches, panel seams, and AO
   * while remapping tan armor plates, crimson stripes, and honeycomb undersuit to distinct tactical palettes!
   */
  private getOrBakeTacticalAlbedoTexture(
    srcMap: THREE.Texture | null | undefined,
    palette: TacticalArmorPalette
  ): THREE.CanvasTexture | null {
    const cached = this.tacticalTexCache.get(palette.id);
    if (cached) return cached;

    const img = srcMap?.image as CanvasImageSource | undefined;
    if (!img) return null;

    const size = 512;
    const c = document.createElement('canvas');
    c.width = size;
    c.height = size;
    const ctx = c.getContext('2d');
    if (!ctx) return null;

    try {
      ctx.drawImage(img, 0, 0, size, size);
    } catch {
      return null;
    }

    const imgData = ctx.getImageData(0, 0, size, size);
    const data = imgData.data;

    const ar = (palette.armorHex >> 16) & 255;
    const ag = (palette.armorHex >> 8) & 255;
    const ab = palette.armorHex & 255;

    const ur = (palette.undersuitHex >> 16) & 255;
    const ug = (palette.undersuitHex >> 8) & 255;
    const ub = palette.undersuitHex & 255;

    const sr = (palette.accentHex >> 16) & 255;
    const sg = (palette.accentHex >> 8) & 255;
    const sb = palette.accentHex & 255;

    const boost = palette.plateBoost;

    for (let i = 0; i < data.length; i += 4) {
      const r = data[i];
      const g = data[i + 1];
      const b = data[i + 2];

      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      if (lum < 6) continue;

      const maxGB = g > b ? g : b;
      const redRatio = r > 40 ? (r - maxGB) / r : 0;
      const redW =
        THREE.MathUtils.clamp((redRatio - 0.38) / 0.22, 0, 1) *
        THREE.MathUtils.clamp((r - 36) / 30, 0, 1);

      const plateW =
        (1 - redW) *
        THREE.MathUtils.clamp((lum - 62) / 36, 0, 1) *
        THREE.MathUtils.clamp((r - b - 12) / 22, 0, 1);

      const suitW = (1 - redW) * (1 - plateW);

      let outR = 0;
      let outG = 0;
      let outB = 0;

      if (redW > 0.001) {
        const sShade = THREE.MathUtils.clamp(r / 114, 0.45, 1.35);
        outR += redW * sr * sShade;
        outG += redW * sg * sShade;
        outB += redW * sb * sShade;
      }
      if (plateW > 0.001) {
        const pShade = THREE.MathUtils.clamp((lum / 172) * boost, 0.28, 1.32);
        outR += plateW * ar * pShade;
        outG += plateW * ag * pShade;
        outB += plateW * ab * pShade;
      }
      if (suitW > 0.001) {
        const uShade = THREE.MathUtils.clamp(lum / 46, 0.18, 1.85);
        outR += suitW * (ur * uShade * 0.72 + lum * 0.28);
        outG += suitW * (ug * uShade * 0.72 + lum * 0.28);
        outB += suitW * (ub * uShade * 0.72 + lum * 0.28);
      }

      data[i] = outR > 255 ? 255 : outR < 0 ? 0 : outR | 0;
      data[i + 1] = outG > 255 ? 255 : outG < 0 ? 0 : outG | 0;
      data[i + 2] = outB > 255 ? 255 : outB < 0 ? 0 : outB | 0;
    }

    ctx.putImageData(imgData, 0, 0);

    // Paint the merged visor UV island [0.064..0.123, 0.189..0.248] with crisp actor visor color!
    const vx = Math.floor(0.064 * size);
    const vy = Math.floor(0.189 * size);
    const vw = Math.ceil((0.123 - 0.064) * size);
    const vh = Math.ceil((0.248 - 0.189) * size);
    const vr = (palette.visorHex >> 16) & 255;
    const vg = (palette.visorHex >> 8) & 255;
    const vb = palette.visorHex & 255;
    const vGrad = ctx.createLinearGradient(vx, vy, vx, vy + vh);
    vGrad.addColorStop(
      0,
      `rgb(${Math.min(255, Math.round(vr * 1.15))},${Math.min(255, Math.round(vg * 1.15))},${Math.min(255, Math.round(vb * 1.15))})`
    );
    vGrad.addColorStop(1, `rgb(${Math.round(vr * 0.68)},${Math.round(vg * 0.68)},${Math.round(vb * 0.68)})`);
    ctx.fillStyle = vGrad;
    ctx.fillRect(vx, vy, vw, vh);

    const tex = new THREE.CanvasTexture(c);
    tex.flipY = srcMap ? srcMap.flipY : false;
    tex.wrapS = srcMap ? srcMap.wrapS : THREE.RepeatWrapping;
    tex.wrapT = srcMap ? srcMap.wrapT : THREE.RepeatWrapping;
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 4;
    tex.needsUpdate = true;
    this.tacticalTexCache.set(palette.id, tex);
    return tex;
  }

  /**
   * Merges `vanguard_visor` (109 verts, 2 bones: Neck+Head) directly into `vanguard_Mesh` (7,325 verts, 49 bones)
   * ONCE per loaded GLTF so every human actor (Player + all 8 Purge Corps troopers) renders its body AND glowing
   * helmet visor in 1 SINGLE SkinnedMesh draw call (saving 8-9 draw calls in full firefights!).
   */
  private getOrCreateMergedHumanGeometry(
    gltf: GLTF,
    bodyMesh: THREE.SkinnedMesh,
    visorMesh: THREE.SkinnedMesh
  ): THREE.BufferGeometry | null {
    const cached = this.mergedHumanGeomCache.get(gltf);
    if (cached) return cached;

    const bg = bodyMesh.geometry;
    const vg = visorMesh.geometry;
    const bSkel = bodyMesh.skeleton;
    const vSkel = visorMesh.skeleton;
    if (!bg || !vg || !bSkel || !vSkel) return null;

    const boneMap: number[] = [];
    for (let i = 0; i < vSkel.bones.length; i++) {
      const targetName = vSkel.bones[i].name;
      const mapped = bSkel.bones.findIndex((b) => b.name === targetName);
      if (mapped < 0) return null;
      boneMap.push(mapped);
    }

    const useUint8Joints = bSkel.bones.length <= 255;

    const buildNormalizedPart = (
      src: THREE.BufferGeometry,
      remapJoints: number[] | null,
      remapVisorUv: boolean
    ): THREE.BufferGeometry | null => {
      const pos = src.getAttribute('position');
      const nor = src.getAttribute('normal');
      const uv = src.getAttribute('uv');
      const si = src.getAttribute('skinIndex');
      const sw = src.getAttribute('skinWeight');
      const idx = src.getIndex();
      if (!pos || !nor || !uv || !si || !sw || !idx) return null;

      const count = pos.count;
      const out = new THREE.BufferGeometry();

      const posArr = new Float32Array(count * 3);
      const norArr = new Float32Array(count * 3);
      const uvArr = new Float32Array(count * 2);
      const swArr = new Float32Array(count * 4);
      const siArr = useUint8Joints ? new Uint8Array(count * 4) : new Uint16Array(count * 4);

      let minU = Infinity;
      let maxU = -Infinity;
      let minV = Infinity;
      let maxV = -Infinity;
      if (remapVisorUv) {
        for (let i = 0; i < count; i++) {
          const u = uv.getX(i);
          const v = uv.getY(i);
          if (u < minU) minU = u;
          if (u > maxU) maxU = u;
          if (v < minV) minV = v;
          if (v > maxV) maxV = v;
        }
      }
      const spanU = Math.max(0.0001, maxU - minU);
      const spanV = Math.max(0.0001, maxV - minV);

      for (let i = 0; i < count; i++) {
        posArr[i * 3] = pos.getX(i);
        posArr[i * 3 + 1] = pos.getY(i);
        posArr[i * 3 + 2] = pos.getZ(i);

        norArr[i * 3] = nor.getX(i);
        norArr[i * 3 + 1] = nor.getY(i);
        norArr[i * 3 + 2] = nor.getZ(i);

        if (remapVisorUv) {
          // Place strictly inside zero-overlap UV cell [0.0625..0.125, 0.1875..0.25] with generous texel padding
          uvArr[i * 2] = 0.074 + ((uv.getX(i) - minU) / spanU) * 0.04;
          uvArr[i * 2 + 1] = 0.199 + ((uv.getY(i) - minV) / spanV) * 0.04;
        } else {
          uvArr[i * 2] = uv.getX(i);
          uvArr[i * 2 + 1] = uv.getY(i);
        }

        swArr[i * 4] = sw.getX(i);
        swArr[i * 4 + 1] = sw.getY(i);
        swArr[i * 4 + 2] = sw.getZ(i);
        swArr[i * 4 + 3] = sw.getW(i);

        const j0 = si.getX(i);
        const j1 = si.getY(i);
        const j2 = si.getZ(i);
        const j3 = si.getW(i);
        siArr[i * 4] = remapJoints ? (remapJoints[j0] ?? 0) : j0;
        siArr[i * 4 + 1] = remapJoints ? (remapJoints[j1] ?? 0) : j1;
        siArr[i * 4 + 2] = remapJoints ? (remapJoints[j2] ?? 0) : j2;
        siArr[i * 4 + 3] = remapJoints ? (remapJoints[j3] ?? 0) : j3;
      }

      const idxArr = new Uint16Array(idx.count);
      for (let i = 0; i < idx.count; i++) {
        idxArr[i] = idx.getX(i);
      }

      out.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
      out.setAttribute('normal', new THREE.BufferAttribute(norArr, 3));
      out.setAttribute('uv', new THREE.BufferAttribute(uvArr, 2));
      out.setAttribute('skinIndex', new THREE.BufferAttribute(siArr, 4));
      out.setAttribute('skinWeight', new THREE.BufferAttribute(swArr, 4));
      out.setIndex(new THREE.BufferAttribute(idxArr, 1));
      return out;
    };

    const bodyPart = buildNormalizedPart(bg, null, false);
    const visorPart = buildNormalizedPart(vg, boneMap, true);
    if (!bodyPart || !visorPart) {
      bodyPart?.dispose();
      visorPart?.dispose();
      return null;
    }

    const merged = mergeGeometries([bodyPart, visorPart], false);
    bodyPart.dispose();
    visorPart.dispose();
    if (!merged) return null;

    merged.computeBoundingBox();
    merged.computeBoundingSphere();
    merged.userData.sharedGeometry = true;
    this.mergedHumanGeomCache.set(gltf, merged);
    return merged;
  }

  private getOrCreateArchetypeMaterial(
    origMat: THREE.MeshStandardMaterial,
    key: string,
    configure: (mat: THREE.MeshStandardMaterial) => void
  ): THREE.MeshStandardMaterial {
    let mat = this.archetypeMatCache.get(key);
    if (!mat) {
      mat = origMat.clone();
      configure(mat);
      mat.userData.sharedMaterial = true;
      this.archetypeMatCache.set(key, mat);
    }
    return mat;
  }

  private getOrCreateVisorMaterial(
    origMat: THREE.MeshStandardMaterial | null,
    colorHex: number,
    emissiveIntensity: number
  ): THREE.MeshStandardMaterial {
    const key = `visor_${colorHex}_${emissiveIntensity.toFixed(2)}`;
    let mat = this.visorMatCache.get(key);
    if (!mat) {
      mat = origMat ? origMat.clone() : new THREE.MeshStandardMaterial();
      mat.map = null;
      mat.metalnessMap = null;
      mat.roughnessMap = null;
      mat.color.setHex(colorHex);
      mat.emissive.setHex(colorHex);
      mat.emissiveIntensity = emissiveIntensity;
      mat.roughness = 0.22;
      mat.metalness = 0.68;
      mat.userData.sharedMaterial = true;
      this.visorMatCache.set(key, mat);
    }
    return mat;
  }

  private getOrCreateHitFlashMaterial(
    baseMat: THREE.MeshStandardMaterial,
    baseKey: string,
    variant: HitFlashVariant
  ): THREE.MeshStandardMaterial {
    const flashKey = `${baseKey}__flash_${variant}`;
    let mat = this.hitFlashMatCache.get(flashKey);
    if (!mat) {
      mat = baseMat.clone();
      mat.emissiveMap = null; // Flash full body cleanly rather than only the visor mask
      const flashHex = variant === 'acid' ? 0x3b7a14 : variant === 'spark' ? 0x8a5e18 : 0x7a1212;
      mat.emissive.setHex(flashHex);
      mat.emissiveIntensity = 0.72;
      mat.userData.sharedMaterial = true;
      this.hitFlashMatCache.set(flashKey, mat);
    }
    return mat;
  }

  private getOrCreateAttachmentMaterial(
    key: string,
    params: THREE.MeshStandardMaterialParameters
  ): THREE.MeshStandardMaterial {
    let mat = this.attachmentMatCache.get(key);
    if (!mat) {
      mat = new THREE.MeshStandardMaterial(params);
      mat.userData.sharedMaterial = true;
      this.attachmentMatCache.set(key, mat);
    }
    return mat;
  }

  private getOrCreateAttachmentGeometry(
    key: string,
    builder: () => THREE.BufferGeometry
  ): THREE.BufferGeometry {
    let geom = this.attachmentGeomCache.get(key);
    if (!geom) {
      geom = builder();
      geom.userData.sharedGeometry = true;
      this.attachmentGeomCache.set(key, geom);
    }
    return geom;
  }

  /**
   * Zero-allocation per-actor hit-flash material swap.
   * Swaps visible body meshes onto a cached per-archetype emissive flash material for ~0.08s,
   * then restores the shared steady-state archetype material without affecting other actors!
   */
  public setActorHitFlash(
    actor: RiggedActorInstance,
    active: boolean,
    variant: HitFlashVariant = 'crimson'
  ): void {
    const targetState: HitFlashVariant | null = active ? variant : null;
    if (actor.hitFlashActive === targetState) return;
    actor.hitFlashActive = targetState;

    for (let i = 0; i < actor.meshes.length; i++) {
      const sm = actor.meshes[i];
      if (!sm.visible) continue;
      const baseMat = actor.baseMaterials[i];
      if (!baseMat) continue;
      if (!targetState) {
        sm.material = baseMat;
      } else if ((baseMat as THREE.MeshStandardMaterial).isMeshStandardMaterial) {
        const key = actor.materialKeys[i] ?? `mat_${i}`;
        sm.material = this.getOrCreateHitFlashMaterial(
          baseMat as THREE.MeshStandardMaterial,
          key,
          targetState
        );
      }
    }
  }

  /**
   * Pulses Commander Vance's ("The Warden") shoulder exhaust vents bright incandescent orange
   * during his 2.6s overheating weakspot window.
   */
  public setWardenVentOverheat(actor: RiggedActorInstance, overheating: boolean): void {
    if (!actor.ventMesh) return;
    const mat = actor.ventMesh.material as THREE.MeshStandardMaterial;
    if (!mat || !mat.emissive) return;
    if (overheating) {
      mat.color.setHex(0xff8822);
      mat.emissive.setHex(0xff4400);
      mat.emissiveIntensity = 3.6;
    } else {
      mat.color.setHex(0x6e3522);
      mat.emissive.setHex(0xc83208);
      mat.emissiveIntensity = 1.1;
    }
  }

  public async initMeshopt(): Promise<void> {
    try {
      const mod = await import('three/examples/jsm/libs/meshopt_decoder.module.js');
      if (mod?.MeshoptDecoder) {
        await mod.MeshoptDecoder.ready;
        this.gltfLoader.setMeshoptDecoder(mod.MeshoptDecoder);
      }
    } catch {
      // Non-meshopt GLBs load cleanly
    }
  }

  public resolveUrl(relativePath: string): string {
    const clean = relativePath.replace(/^\//, '');
    if (this.cdnPrefix) {
      return `${this.cdnPrefix}/${clean}`;
    }
    return `./${clean}`;
  }

  public async loadGLTF(relativePath: string): Promise<GLTF> {
    const cached = this.gltfCache.get(relativePath);
    if (cached) return cached;
    const gltf = await this.gltfLoader.loadAsync(this.resolveUrl(relativePath));
    this.gltfCache.set(relativePath, gltf);
    return gltf;
  }

  public loadPBRSet(name: string, repeatX = 1, repeatY = 1): PBRTextureSet {
    const key = `${name}_${repeatX}_${repeatY}`;
    const existing = this.pbrCache.get(key);
    if (existing) return existing;

    const configure = (url: string, isSRGB: boolean): THREE.Texture => {
      const tex = this.texLoader.load(this.resolveUrl(url));
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.RepeatWrapping;
      tex.repeat.set(repeatX, repeatY);
      tex.anisotropy = 4;
      tex.colorSpace = isSRGB ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      return tex;
    };

    const set: PBRTextureSet = {
      diff: configure(`assets/textures/${name}_diff.jpg`, true),
      nor: configure(`assets/textures/${name}_nor.jpg`, false),
      arm: configure(`assets/textures/${name}_arm.jpg`, false)
    };
    this.pbrCache.set(key, set);
    return set;
  }

  /**
   * Clones a rigged Mixamo GLB via SkeletonUtils.clone() so bone bindings stay independent,
   * shares cached per-archetype MeshStandardMaterials across actors of the same class (0 clones per spawn!),
   * locates Mixamo upper-body bones by suffix, and compensates Mixamo's 0.01 cm root scale with a 100x socket scale.
   */
  public instantiateRiggedActor(
    gltf: GLTF,
    options: {
      tint: number;
      emissive?: number;
      emissiveIntensity?: number;
      scale?: number;
      scaleVec?: [number, number, number];
      roughness?: number;
      metalness?: number;
      castShadow?: boolean;
      isZombie?: boolean;
      zombieVariant?: 'default' | 'spitter' | 'bloodied' | 'shadow';
      visorColor?: number;
      visorEmissiveIntensity?: number;
      shareMaterials?: boolean;
    }
  ): RiggedActorInstance {
    const root = new THREE.Group();
    const cloned = SkeletonUtils.clone(gltf.scene);
    if (options.scaleVec) {
      cloned.scale.set(options.scaleVec[0], options.scaleVec[1], options.scaleVec[2]);
    } else {
      cloned.scale.setScalar(options.scale ?? 1.0);
    }
    cloned.rotation.y = Math.PI;
    root.add(cloned);

    const shareMaterials = options.shareMaterials ?? true;
    const meshes: THREE.SkinnedMesh[] = [];
    const materials: THREE.Material[] = [];
    const baseMaterials: THREE.Material[] = [];
    const materialKeys: string[] = [];

    let rightHandBone: THREE.Bone | null = null;
    let headBone: THREE.Bone | null = null;
    let spineBone: THREE.Bone | null = null;
    let spine2Bone: THREE.Bone | null = null;
    let leftArmBone: THREE.Bone | null = null;
    let leftForeArmBone: THREE.Bone | null = null;
    let rightArmBone: THREE.Bone | null = null;
    let rightForeArmBone: THREE.Bone | null = null;
    let bodyMesh: THREE.SkinnedMesh | null = null;
    let visorMesh: THREE.SkinnedMesh | null = null;
    let sourceDiffuseMap: THREE.Texture | null = null;

    const rough = options.roughness ?? 0.86;
    const metal = options.metalness ?? 0.08;
    const emHex = options.emissive ?? 0x000000;
    const emInt = options.emissive !== undefined ? (options.emissiveIntensity ?? 0.04) : 0.0;
    const zVar = options.zombieVariant ?? 'default';

    cloned.traverse((obj) => {
      if ((obj as THREE.Bone).isBone) {
        const bone = obj as THREE.Bone;
        const bn = bone.name;
        if (bn.endsWith('RightHand') && !rightHandBone) rightHandBone = bone;
        if (bn.endsWith('Head') && !headBone) headBone = bone;
        if (bn.endsWith('Spine1') && !spineBone) spineBone = bone;
        if (bn.endsWith('Spine2') && !spine2Bone) spine2Bone = bone;
        if (bn.endsWith('LeftArm') && !leftArmBone) leftArmBone = bone;
        if (bn.endsWith('LeftForeArm') && !leftForeArmBone) leftForeArmBone = bone;
        if (bn.endsWith('RightArm') && !rightArmBone) rightArmBone = bone;
        if (bn.endsWith('RightForeArm') && !rightForeArmBone) rightForeArmBone = bone;
      }
      if ((obj as THREE.SkinnedMesh).isSkinnedMesh) {
        const sm = obj as THREE.SkinnedMesh;
        const isVisorSubmesh = sm.name.toLowerCase().includes('visor');
        if (isVisorSubmesh) {
          visorMesh = sm;
        } else if (!bodyMesh) {
          bodyMesh = sm;
        }
        // Hide sleek helmet visor on zombies so they look organic/horrific and immediately save 12-18 DC!
        if (options.isZombie && isVisorSubmesh) {
          sm.visible = false;
          sm.castShadow = false;
          sm.receiveShadow = false;
        }
        // Mark template geometry shared so disposeObjectHierarchy never destroys the cached GLTF geometry
        if (sm.geometry) {
          sm.geometry.userData.sharedGeometry = true;
        }
        sm.castShadow = (options.castShadow ?? true) && !isVisorSubmesh;
        sm.receiveShadow = !(options.isZombie && isVisorSubmesh);
        sm.frustumCulled = false;
        meshes.push(sm);

        const origMat = sm.material as THREE.MeshStandardMaterial;
        if (!isVisorSubmesh && origMat?.map && !sourceDiffuseMap) {
          sourceDiffuseMap = origMat.map;
        }

        let assignedMat: THREE.MeshStandardMaterial;
        let matKey: string;

        if (isVisorSubmesh && !options.isZombie && options.visorColor !== undefined) {
          matKey = `visor_${options.visorColor}_${(options.visorEmissiveIntensity ?? 1.2).toFixed(2)}`;
          assignedMat = this.getOrCreateVisorMaterial(
            origMat,
            options.visorColor,
            options.visorEmissiveIntensity ?? 1.2
          );
        } else if (options.isZombie) {
          matKey = `z_${zVar}_${options.tint.toString(16)}`;
          const configureZombie = (m: THREE.MeshStandardMaterial) => {
            // Gritty matte necrotic skin + tattered bloodstained quarantine cloth (ZERO neon plastic glow!)
            m.map = this.getZombieSkinTexture(zVar);
            m.metalnessMap = null;
            m.roughnessMap = null;
            m.color = new THREE.Color(options.tint);
            m.roughness = 0.96;
            m.metalness = 0.02;
            m.emissive = new THREE.Color(0x000000);
            m.emissiveIntensity = 0.0;
          };
          assignedMat = shareMaterials
            ? this.getOrCreateArchetypeMaterial(origMat, matKey, configureZombie)
            : (() => {
                const c = origMat.clone();
                configureZombie(c);
                return c;
              })();
        } else {
          matKey = `h_${sm.name}_${options.tint.toString(16)}_${rough.toFixed(2)}_${metal.toFixed(2)}_${emHex.toString(16)}_${emInt.toFixed(2)}`;
          const configureHuman = (m: THREE.MeshStandardMaterial) => {
            // Matte tactical Kevlar & woven ripstop gear (no linear white lerp washout!)
            m.color = new THREE.Color(options.tint);
            m.emissive = new THREE.Color(emHex);
            m.emissiveIntensity = emInt;
            m.roughness = rough;
            m.metalness = metal;
          };
          assignedMat = shareMaterials
            ? this.getOrCreateArchetypeMaterial(origMat, matKey, configureHuman)
            : (() => {
                const c = origMat.clone();
                configureHuman(c);
                return c;
              })();
        }

        sm.material = assignedMat;
        baseMaterials.push(assignedMat);
        materialKeys.push(matKey);
        if (!shareMaterials) {
          materials.push(assignedMat);
        }
      }
    });

    // Merge vanguard_visor into vanguard_Mesh on ALL human actors (1 SkinnedMesh DC instead of 2; saves 8-9 DC!)
    let visorMerged = false;
    if (!options.isZombie && bodyMesh && visorMesh) {
      const mergedGeom = this.getOrCreateMergedHumanGeometry(gltf, bodyMesh, visorMesh);
      if (mergedGeom) {
        (bodyMesh as THREE.SkinnedMesh).geometry = mergedGeom;
        (visorMesh as THREE.SkinnedMesh).visible = false;
        (visorMesh as THREE.SkinnedMesh).castShadow = false;
        (visorMesh as THREE.SkinnedMesh).receiveShadow = false;
        visorMerged = true;
      }
    }

    let weaponSocket: THREE.Group | null = null;
    if (rightHandBone && !options.isZombie) {
      weaponSocket = new THREE.Group();
      weaponSocket.name = 'weaponSocket';
      // Mixamo Character root has scale 0.01 (cm -> m), so bone local space is 100x centimeters!
      weaponSocket.scale.setScalar(100);
      weaponSocket.position.set(1.0, 12.0, 2.5);
      // RightHand +Y points forward down the forearm when arm is aimed -> rotate -90 deg X so weapon +Z points straight forward!
      weaponSocket.rotation.set(-Math.PI * 0.48, 0.04, -0.06);
      (rightHandBone as THREE.Bone).add(weaponSocket);
    }

    const mixer = new THREE.AnimationMixer(cloned);
    const actions: Record<string, THREE.AnimationAction> = {};
    for (const clip of gltf.animations) {
      actions[clip.name] = mixer.clipAction(clip);
    }
    if (actions.Idle) {
      actions.Idle.play();
    } else if (gltf.animations[0]) {
      actions[gltf.animations[0].name].play();
    }

    return {
      root,
      model: cloned,
      mixer,
      actions,
      weaponSocket,
      headBone,
      spineBone,
      spine2Bone,
      leftArmBone,
      leftForeArmBone,
      rightArmBone,
      rightForeArmBone,
      meshes,
      materials,
      baseMaterials,
      materialKeys,
      isZombie: options.isZombie,
      hasShield: false,
      visorMerged,
      sourceDiffuseMap,
      hitFlashActive: null
    };
  }

  /**
   * Builds detailed multi-part vertex-colored weapon BufferGeometries merged into 1 draw call each.
   * Supports all 5 player weapons plus the `remington_700` scoped bolt-action sniper rifle!
   */
  private getMergedWeaponGeometry(weaponId: WorldWeaponModelId): THREE.BufferGeometry {
    const cached = this.weaponGeomCache.get(weaponId);
    if (cached) return cached;

    // Realistic tactical palette (vertex-color multipliers over brushed gunmetal surface texture)
    const STEEL = 0x3b424b;
    const DARK_STEEL = 0x22272d;
    const POLYMER = 0x24282d;
    const FDE = 0x8c785c;
    const OD_CHASSIS = 0x454f3d;
    const LENS = 0x2a6c8a;
    const BRASS = 0xb58d46;
    const SHELL_RED = 0x8f2420;
    const FLETCH = 0x3ba8c4;

    const parts: THREE.BufferGeometry[] = [];

    if (weaponId === 'm4a1') {
      // M4A1 SOPMOD Carbine: forged upper/lower receiver, vented quad-rail + FDE rail covers,
      // angled foregrip, curved 30-rd STANAG mag, SOPMOD crane stock, EOTech optic + PEQ-15, flash hider
      parts.push(
        // Upper & lower receiver + magwell
        xformGeom(new THREE.BoxGeometry(0.056, 0.072, 0.24), 0, 0.012, 0.0, 0, 0, 0, STEEL),
        xformGeom(new THREE.BoxGeometry(0.048, 0.042, 0.16), 0, -0.036, 0.03, 0, 0, 0, DARK_STEEL),
        // Full-length top Picatinny rail
        xformGeom(new THREE.BoxGeometry(0.028, 0.014, 0.50), 0, 0.053, 0.13, 0, 0, 0, DARK_STEEL),
        // Quad-rail handguard + FDE side rail panels
        xformGeom(new THREE.BoxGeometry(0.052, 0.056, 0.25), 0, 0.014, 0.26, 0, 0, 0, DARK_STEEL),
        xformGeom(new THREE.BoxGeometry(0.062, 0.026, 0.21), 0, 0.012, 0.26, 0, 0, 0, FDE),
        // PEQ-15 tactical laser module on forward top rail
        xformGeom(new THREE.BoxGeometry(0.044, 0.026, 0.085), 0.008, 0.056, 0.32, 0, 0, 0, FDE),
        // Angled vertical foregrip
        xformGeom(new THREE.BoxGeometry(0.030, 0.088, 0.038), 0, -0.056, 0.27, 0.18, 0, 0, POLYMER),
        // Free-float barrel + gas block + muzzle compensator
        xformGeom(new THREE.CylinderGeometry(0.011, 0.013, 0.30, 8), 0, 0.016, 0.50, Math.PI / 2, 0, 0, DARK_STEEL),
        xformGeom(new THREE.BoxGeometry(0.026, 0.044, 0.026), 0, 0.030, 0.42, 0, 0, 0, DARK_STEEL),
        xformGeom(new THREE.CylinderGeometry(0.018, 0.017, 0.085, 8), 0, 0.016, 0.67, Math.PI / 2, 0, 0, STEEL),
        // Buffer tube + SOPMOD crane stock + rubber buttpad
        xformGeom(new THREE.CylinderGeometry(0.018, 0.018, 0.22, 8), 0, 0.018, -0.21, Math.PI / 2, 0, 0, STEEL),
        xformGeom(new THREE.BoxGeometry(0.056, 0.112, 0.16), 0, -0.012, -0.27, 0, 0, 0, POLYMER),
        xformGeom(new THREE.BoxGeometry(0.042, 0.118, 0.024), 0, -0.014, -0.355, 0, 0, 0, DARK_STEEL),
        // Curved 30-rd STANAG magazine (two-segment curve)
        xformGeom(new THREE.BoxGeometry(0.030, 0.10, 0.064), 0, -0.095, 0.068, 0.10, 0, 0, STEEL),
        xformGeom(new THREE.BoxGeometry(0.029, 0.095, 0.062), 0, -0.175, 0.086, 0.24, 0, 0, STEEL),
        // Ergonomic pistol grip + trigger guard
        xformGeom(new THREE.BoxGeometry(0.032, 0.108, 0.044), 0, -0.084, -0.072, -0.30, 0, 0, POLYMER),
        xformGeom(new THREE.BoxGeometry(0.016, 0.008, 0.065), 0, -0.068, -0.01, 0, 0, 0, DARK_STEEL),
        // EOTech EXPS holographic optic hood + sapphire window tint + rear iron sight
        xformGeom(new THREE.BoxGeometry(0.046, 0.048, 0.088), 0, 0.080, 0.03, 0, 0, 0, DARK_STEEL),
        xformGeom(new THREE.BoxGeometry(0.034, 0.030, 0.012), 0, 0.084, 0.065, 0, 0, 0, LENS),
        xformGeom(new THREE.BoxGeometry(0.026, 0.032, 0.022), 0, 0.070, -0.08, 0, 0, 0, DARK_STEEL)
      );
    } else if (weaponId === 'benelli_m4') {
      // Benelli M4 Super 90 14": heavy receiver, top ghost-ring rail, 14" barrel + full tubular mag,
      // barrel clamp, stand-off breacher choke, ribbed forend, 4-shell crimson/brass side saddle, M1014 stock
      parts.push(
        // Heavy machined receiver + Picatinny rail + ghost-ring sight
        xformGeom(new THREE.BoxGeometry(0.056, 0.074, 0.26), 0, 0.006, 0.02, 0, 0, 0, STEEL),
        xformGeom(new THREE.BoxGeometry(0.026, 0.012, 0.18), 0, 0.047, 0.02, 0, 0, 0, DARK_STEEL),
        xformGeom(new THREE.BoxGeometry(0.032, 0.028, 0.026), 0, 0.058, -0.06, 0, 0, 0, DARK_STEEL),
        // 14" heavy barrel + stand-off breacher muzzle choke + front post sight
        xformGeom(new THREE.CylinderGeometry(0.016, 0.017, 0.58, 8), 0, 0.024, 0.42, Math.PI / 2, 0, 0, DARK_STEEL),
        xformGeom(new THREE.CylinderGeometry(0.021, 0.019, 0.055, 8), 0, 0.024, 0.72, Math.PI / 2, 0, 0, STEEL),
        xformGeom(new THREE.BoxGeometry(0.016, 0.034, 0.024), 0, 0.048, 0.66, 0, 0, 0, DARK_STEEL),
        // Under-barrel full-length tubular magazine + clamp
        xformGeom(new THREE.CylinderGeometry(0.014, 0.014, 0.50, 8), 0, -0.010, 0.39, Math.PI / 2, 0, 0, STEEL),
        xformGeom(new THREE.BoxGeometry(0.036, 0.052, 0.024), 0, 0.007, 0.56, 0, 0, 0, DARK_STEEL),
        // Ribbed polymer forend shroud
        xformGeom(new THREE.BoxGeometry(0.054, 0.056, 0.24), 0, -0.010, 0.28, 0, 0, 0, POLYMER),
        // 4-shell tactical side-saddle carrier on left receiver wall
        xformGeom(new THREE.BoxGeometry(0.012, 0.042, 0.115), 0.034, 0.006, 0.02, 0, 0, 0, POLYMER),
        xformGeom(new THREE.CylinderGeometry(0.0085, 0.0085, 0.044, 6), 0.040, 0.008, -0.015, 0, 0, 0, SHELL_RED),
        xformGeom(new THREE.CylinderGeometry(0.0085, 0.0085, 0.044, 6), 0.040, 0.008, 0.012, 0, 0, 0, SHELL_RED),
        xformGeom(new THREE.CylinderGeometry(0.0085, 0.0085, 0.044, 6), 0.040, 0.008, 0.039, 0, 0, 0, SHELL_RED),
        xformGeom(new THREE.CylinderGeometry(0.0085, 0.0085, 0.044, 6), 0.040, 0.008, 0.066, 0, 0, 0, SHELL_RED),
        xformGeom(new THREE.BoxGeometry(0.014, 0.014, 0.105), 0.040, 0.030, 0.025, 0, 0, 0, BRASS),
        // Pistol grip + M1014 skeletonized telescoping stock + cheek riser + recoil pad
        xformGeom(new THREE.BoxGeometry(0.034, 0.105, 0.046), 0, -0.072, -0.10, -0.34, 0, 0, POLYMER),
        xformGeom(new THREE.CylinderGeometry(0.016, 0.016, 0.26, 8), 0, -0.004, -0.23, Math.PI / 2, 0, 0, STEEL),
        xformGeom(new THREE.BoxGeometry(0.044, 0.052, 0.14), 0, 0.014, -0.26, 0, 0, 0, POLYMER),
        xformGeom(new THREE.BoxGeometry(0.046, 0.125, 0.065), 0, -0.026, -0.35, 0.06, 0, 0, POLYMER)
      );
    } else if (weaponId === 'compound_bow') {
      // Tactical Compound Bow: cutaway aluminum riser, ergonomic grip, forward stabilizer,
      // split swept upper & lower carbon limbs, twin anodized eccentric cams, taut bowstring + cables,
      // sight housing, and nocked carbon hunting arrow with broadhead & fletching!
      parts.push(
        // Machined cutaway riser (upper & lower vertical struts + grip block)
        xformGeom(new THREE.BoxGeometry(0.032, 0.20, 0.054), 0, -0.04, 0.02, 0, 0, 0, POLYMER),
        xformGeom(new THREE.BoxGeometry(0.034, 0.18, 0.046), 0, 0.14, 0.035, 0.14, 0, 0, STEEL),
        xformGeom(new THREE.BoxGeometry(0.034, 0.18, 0.046), 0, -0.20, 0.015, -0.14, 0, 0, STEEL),
        // Sight ring housing + arrow rest
        xformGeom(new THREE.TorusGeometry(0.032, 0.007, 6, 12), 0.032, 0.065, 0.09, 0, 0, 0, DARK_STEEL),
        // Forward vibration stabilizer rod + weighted damper tip
        xformGeom(new THREE.CylinderGeometry(0.010, 0.012, 0.24, 8), 0, -0.085, 0.16, Math.PI / 2, 0, 0, DARK_STEEL),
        xformGeom(new THREE.CylinderGeometry(0.018, 0.018, 0.045, 8), 0, -0.085, 0.28, Math.PI / 2, 0, 0, BRASS),
        // Split upper & lower carbon limbs (swept back)
        xformGeom(new THREE.BoxGeometry(0.012, 0.34, 0.036), -0.016, 0.34, -0.075, -0.52, 0, 0, DARK_STEEL),
        xformGeom(new THREE.BoxGeometry(0.012, 0.34, 0.036), 0.016, 0.34, -0.075, -0.52, 0, 0, DARK_STEEL),
        xformGeom(new THREE.BoxGeometry(0.012, 0.34, 0.036), -0.016, -0.38, -0.075, 0.52, 0, 0, DARK_STEEL),
        xformGeom(new THREE.BoxGeometry(0.012, 0.34, 0.036), 0.016, -0.38, -0.075, 0.52, 0, 0, DARK_STEEL),
        // Twin anodized eccentric cams at limb tips
        xformGeom(new THREE.CylinderGeometry(0.056, 0.056, 0.022, 12), 0, 0.48, -0.16, 0, 0, Math.PI / 2, BRASS),
        xformGeom(new THREE.CylinderGeometry(0.056, 0.056, 0.022, 12), 0, -0.52, -0.16, 0, 0, Math.PI / 2, BRASS),
        // Taut bowstring + twin power cables spanning top cam to bottom cam
        xformGeom(new THREE.CylinderGeometry(0.0035, 0.0035, 1.00, 6), 0, -0.02, -0.21, 0, 0, 0, 0xd8dce2),
        xformGeom(new THREE.CylinderGeometry(0.003, 0.003, 0.96, 6), -0.014, -0.02, -0.15, 0, 0, 0, 0x565d66),
        xformGeom(new THREE.CylinderGeometry(0.003, 0.003, 0.96, 6), 0.014, -0.02, -0.15, 0, 0, 0, 0x565d66),
        // Nocked carbon hunting arrow + broadhead blade + cyan tactical fletching
        xformGeom(new THREE.CylinderGeometry(0.0055, 0.0055, 0.72, 6), 0.022, 0.026, 0.16, Math.PI / 2, 0, 0, 0x1e2228),
        xformGeom(new THREE.ConeGeometry(0.015, 0.058, 4), 0.022, 0.026, 0.54, Math.PI / 2, 0, 0, 0x9aa4b0),
        xformGeom(new THREE.BoxGeometry(0.028, 0.004, 0.068), 0.022, 0.026, -0.14, 0, 0, 0, FLETCH),
        xformGeom(new THREE.BoxGeometry(0.004, 0.028, 0.068), 0.022, 0.026, -0.14, 0, 0, 0, FLETCH)
      );
    } else if (weaponId === 'glock17_sup') {
      // Suppressed Glock-17 Tactical: beveled gunmetal slide, RMR micro red-dot, polymer frame,
      // under-rail tactical flashlight, stippled grip + extended mag, baffled cylindrical suppressor
      parts.push(
        // Machined beveled slide + ejection cutout contrast + RMR optic hood
        xformGeom(new THREE.BoxGeometry(0.034, 0.040, 0.21), 0, 0.024, 0.06, 0, 0, 0, STEEL),
        xformGeom(new THREE.BoxGeometry(0.028, 0.024, 0.044), 0, 0.052, -0.005, 0, 0, 0, DARK_STEEL),
        xformGeom(new THREE.BoxGeometry(0.020, 0.015, 0.008), 0, 0.054, 0.012, 0, 0, 0, LENS),
        // Polymer lower frame + under-barrel tactical weapon light
        xformGeom(new THREE.BoxGeometry(0.032, 0.024, 0.19), 0, -0.006, 0.05, 0, 0, 0, POLYMER),
        xformGeom(new THREE.CylinderGeometry(0.014, 0.014, 0.08, 8), 0, -0.026, 0.115, Math.PI / 2, 0, 0, DARK_STEEL),
        // Angled stippled pistol grip + trigger guard + extended baseplate
        xformGeom(new THREE.BoxGeometry(0.032, 0.112, 0.046), 0, -0.066, -0.028, -0.26, 0, 0, POLYMER),
        xformGeom(new THREE.BoxGeometry(0.035, 0.020, 0.050), 0, -0.122, -0.044, -0.26, 0, 0, DARK_STEEL),
        xformGeom(new THREE.BoxGeometry(0.014, 0.007, 0.055), 0, -0.038, 0.025, 0, 0, 0, POLYMER),
        // Threaded barrel + matte cylindrical suppressor with textured rear collar
        xformGeom(new THREE.CylinderGeometry(0.010, 0.010, 0.03, 8), 0, 0.022, 0.175, Math.PI / 2, 0, 0, BRASS),
        xformGeom(new THREE.CylinderGeometry(0.0185, 0.0185, 0.19, 10), 0, 0.022, 0.28, Math.PI / 2, 0, 0, DARK_STEEL)
      );
    } else if (weaponId === 'remington_700') {
      // Remington 700 Scoped Bolt-Action Sniper Rifle (for Perimeter Watchman & long-range precision!)
      // Precision fluted barrel + muzzle brake, cylindrical action + right-side bolt handle/knob,
      // tactical OD sniper chassis stock + adjustable cheek riser, detachable .308 box mag,
      // folded front bipod, and long magnified scope w/ turrets & sapphire objective bell!
      parts.push(
        // Tactical sniper chassis stock (forend, action bed, buttstock, cheek riser, buttpad)
        xformGeom(new THREE.BoxGeometry(0.052, 0.064, 0.48), 0, -0.012, 0.12, 0, 0, 0, OD_CHASSIS),
        xformGeom(new THREE.BoxGeometry(0.046, 0.095, 0.26), 0, -0.026, -0.24, 0.04, 0, 0, OD_CHASSIS),
        xformGeom(new THREE.BoxGeometry(0.042, 0.032, 0.13), 0, 0.032, -0.23, 0, 0, 0, POLYMER),
        xformGeom(new THREE.BoxGeometry(0.048, 0.112, 0.024), 0, -0.032, -0.375, 0, 0, 0, DARK_STEEL),
        // Pistol grip + detachable .308 box magazine
        xformGeom(new THREE.BoxGeometry(0.034, 0.105, 0.046), 0, -0.086, -0.08, -0.28, 0, 0, POLYMER),
        xformGeom(new THREE.BoxGeometry(0.032, 0.095, 0.086), 0, -0.080, 0.075, 0.05, 0, 0, DARK_STEEL),
        // Cylindrical bolt-action receiver + oversized angled bolt handle & knob on right (-X in actor space)
        xformGeom(new THREE.CylinderGeometry(0.022, 0.022, 0.24, 10), 0, 0.024, 0.04, Math.PI / 2, 0, 0, STEEL),
        xformGeom(new THREE.CylinderGeometry(0.007, 0.007, 0.065, 6), -0.034, 0.018, -0.03, 0, 0, 1.15, 0x8d959e),
        xformGeom(new THREE.SphereGeometry(0.014, 8, 6), -0.064, 0.004, -0.03, 0, 0, 0, DARK_STEEL),
        // Long free-floating heavy fluted sniper barrel + rectangular tactical muzzle brake
        xformGeom(new THREE.CylinderGeometry(0.013, 0.017, 0.68, 10), 0, 0.026, 0.56, Math.PI / 2, 0, 0, DARK_STEEL),
        xformGeom(new THREE.BoxGeometry(0.034, 0.026, 0.080), 0, 0.026, 0.92, 0, 0, 0, STEEL),
        // Folded tactical bipod legs tucked under forward forend
        xformGeom(new THREE.BoxGeometry(0.042, 0.024, 0.044), 0, -0.052, 0.34, 0, 0, 0, DARK_STEEL),
        xformGeom(new THREE.CylinderGeometry(0.008, 0.008, 0.22, 6), -0.026, -0.058, 0.44, Math.PI / 2, 0, 0, DARK_STEEL),
        xformGeom(new THREE.CylinderGeometry(0.008, 0.008, 0.22, 6), 0.026, -0.058, 0.44, Math.PI / 2, 0, 0, DARK_STEEL),
        // Dual scope mount rings + high-magnification long sniper scope (tube, turrets, objective & ocular bells, lens)
        xformGeom(new THREE.BoxGeometry(0.026, 0.038, 0.022), 0, 0.058, -0.02, 0, 0, 0, DARK_STEEL),
        xformGeom(new THREE.BoxGeometry(0.026, 0.038, 0.022), 0, 0.058, 0.13, 0, 0, 0, DARK_STEEL),
        xformGeom(new THREE.CylinderGeometry(0.019, 0.019, 0.26, 10), 0, 0.088, 0.05, Math.PI / 2, 0, 0, DARK_STEEL),
        xformGeom(new THREE.CylinderGeometry(0.030, 0.021, 0.11, 10), 0, 0.088, 0.22, Math.PI / 2, 0, 0, STEEL),
        xformGeom(new THREE.CylinderGeometry(0.024, 0.020, 0.075, 10), 0, 0.088, -0.11, Math.PI / 2, 0, 0, STEEL),
        xformGeom(new THREE.CylinderGeometry(0.011, 0.011, 0.022, 8), 0, 0.114, 0.055, 0, 0, 0, BRASS),
        xformGeom(new THREE.CylinderGeometry(0.025, 0.025, 0.008, 10), 0, 0.088, 0.275, Math.PI / 2, 0, 0, LENS)
      );
    } else {
      // HK MP5A3 Submachine Gun: stamped steel receiver, cylindrical cocking tube + angled charging handle,
      // sloped tropical polymer handguard, tri-lug barrel + flash hider, iconic deeply curved 9mm mag,
      // retractable A3 dual-rail wire stock, claw-mount micro reflex optic
      parts.push(
        // Stamped steel upper receiver + cylindrical upper cocking tube + angled charging handle
        xformGeom(new THREE.BoxGeometry(0.048, 0.068, 0.28), 0, 0.008, 0.03, 0, 0, 0, STEEL),
        xformGeom(new THREE.CylinderGeometry(0.014, 0.014, 0.24, 8), 0, 0.042, 0.20, Math.PI / 2, 0, 0, DARK_STEEL),
        xformGeom(new THREE.CylinderGeometry(0.006, 0.006, 0.045, 6), 0.026, 0.048, 0.25, 0, 0, -0.75, POLYMER),
        // Sloped tropical triangular polymer handguard
        xformGeom(new THREE.BoxGeometry(0.050, 0.052, 0.18), 0, -0.002, 0.24, -0.08, 0, 0, POLYMER),
        // Barrel + front hooded ring sight + tri-lug flash suppressor
        xformGeom(new THREE.CylinderGeometry(0.012, 0.012, 0.18, 8), 0, 0.010, 0.36, Math.PI / 2, 0, 0, DARK_STEEL),
        xformGeom(new THREE.TorusGeometry(0.016, 0.004, 6, 10), 0, 0.054, 0.34, 0, 0, 0, DARK_STEEL),
        // Iconic curved 30-rd 9mm magazine (two-segment banana curve)
        xformGeom(new THREE.BoxGeometry(0.024, 0.105, 0.038), 0, -0.075, 0.105, 0.16, 0, 0, DARK_STEEL),
        xformGeom(new THREE.BoxGeometry(0.023, 0.100, 0.036), 0, -0.160, 0.132, 0.36, 0, 0, DARK_STEEL),
        // Polymer SEF lower trigger pack + pistol grip
        xformGeom(new THREE.BoxGeometry(0.034, 0.102, 0.044), 0, -0.076, -0.068, -0.28, 0, 0, POLYMER),
        // Retractable A3 dual-rail collapsible wire stock + rubber buttpad
        xformGeom(new THREE.BoxGeometry(0.052, 0.064, 0.042), 0, 0.008, -0.125, 0, 0, 0, DARK_STEEL),
        xformGeom(new THREE.CylinderGeometry(0.006, 0.006, 0.20, 6), -0.024, 0.014, -0.22, Math.PI / 2, 0, 0, STEEL),
        xformGeom(new THREE.CylinderGeometry(0.006, 0.006, 0.20, 6), 0.024, 0.014, -0.22, Math.PI / 2, 0, 0, STEEL),
        xformGeom(new THREE.BoxGeometry(0.042, 0.104, 0.030), 0, -0.010, -0.32, 0, 0, 0, POLYMER),
        // Low-profile claw-mount micro reflex sight
        xformGeom(new THREE.BoxGeometry(0.034, 0.034, 0.064), 0, 0.062, 0.02, 0, 0, 0, DARK_STEEL),
        xformGeom(new THREE.BoxGeometry(0.024, 0.020, 0.010), 0, 0.065, 0.046, 0, 0, 0, LENS)
      );
    }

    const merged = mergeAndDispose(parts);
    merged.userData.sharedGeometry = true;
    this.weaponGeomCache.set(weaponId, merged);
    return merged;
  }

  /**
   * Builds a SINGLE draw-call merged realistic PBR weapon assembly (vertex-colored brushed metal/polymer).
   */
  public buildWeaponModel(weaponId: WorldWeaponModelId): THREE.Group {
    const g = new THREE.Group();
    g.name = `weapon_${weaponId}`;
    const mesh = new THREE.Mesh(this.getMergedWeaponGeometry(weaponId), this.sharedWeaponMat);
    mesh.castShadow = false; // Hand shadows covered by actor mesh; saves shadow pass draw calls!
    mesh.receiveShadow = false;
    g.add(mesh);

    const muzzle = new THREE.Object3D();
    muzzle.name = 'muzzle';
    const muzzleZ =
      weaponId === 'glock17_sup'
        ? 0.38
        : weaponId === 'mp5a3'
        ? 0.45
        : weaponId === 'compound_bow'
        ? 0.56
        : weaponId === 'benelli_m4'
        ? 0.76
        : weaponId === 'remington_700'
        ? 0.96
        : 0.72;
    muzzle.position.set(0, weaponId === 'remington_700' ? 0.026 : 0.016, muzzleZ);
    g.add(muzzle);
    return g;
  }

  /**
   * Applies a cached per-archetype baked tactical armor material (distinct armor plates, undersuit,
   * accent stripes, and glowing visor via emissiveMap on the single merged SkinnedMesh — 1 DC total!).
   */
  private applyTacticalArmorPalette(actor: RiggedActorInstance, palette: TacticalArmorPalette): void {
    const bakedTex = this.getOrBakeTacticalAlbedoTexture(actor.sourceDiffuseMap, palette);
    const visorMask = actor.visorMerged ? this.getVisorEmissiveMask() : null;

    for (let i = 0; i < actor.meshes.length; i++) {
      const sm = actor.meshes[i];
      const isVisorSubmesh = sm.name.toLowerCase().includes('visor');
      if (isVisorSubmesh) {
        if (actor.visorMerged) {
          sm.visible = false;
          sm.castShadow = false;
          sm.receiveShadow = false;
        } else {
          sm.visible = true;
          const visorMat = this.getOrCreateVisorMaterial(
            sm.material as THREE.MeshStandardMaterial,
            palette.visorHex,
            palette.visorEmissive
          );
          sm.material = visorMat;
          actor.baseMaterials[i] = visorMat;
          actor.materialKeys[i] = `visor_${palette.visorHex}_${palette.visorEmissive.toFixed(2)}`;
        }
        continue;
      }

      const matKey = `tac_${palette.id}_${actor.visorMerged ? 'm1' : 'm0'}_${bakedTex ? 't1' : 't0'}`;
      const baseRef = sm.material as THREE.MeshStandardMaterial;
      const tacMat = this.getOrCreateArchetypeMaterial(baseRef, matKey, (m) => {
        if (bakedTex) {
          m.map = bakedTex;
          m.color.setHex(0xffffff);
        } else {
          m.color.setHex(palette.armorHex);
        }
        m.roughness = palette.roughness;
        m.metalness = palette.metalness;
        if (visorMask) {
          m.emissive.setHex(palette.visorHex);
          m.emissiveMap = visorMask;
          m.emissiveIntensity = palette.visorEmissive;
        } else {
          m.emissive.setHex(0x000000);
          m.emissiveMap = null;
          m.emissiveIntensity = 0.0;
        }
      });

      sm.material = tacMat;
      actor.baseMaterials[i] = tacMat;
      actor.materialKeys[i] = matKey;
    }
  }

  /**
   * Applies survivor-specific photorealistic tactical armor albedo + merged glowing visor,
   * full-scale tactical kit (100x bone space compensation!), and glowing forearm bite bandage.
   */
  public decorateSurvivorKit(actor: RiggedActorInstance, profile: SurvivorProfile): void {
    const palette = SURVIVOR_ARMOR_PALETTES[profile.id] ?? SURVIVOR_ARMOR_PALETTES.marcus;
    this.applyTacticalArmorPalette(actor, palette);

    const spineBone = actor.spine2Bone;
    const leftForearm = actor.leftForeArmBone;

    // 1. Forearm Bite Scar Bandage (signature FALSE POSITIVE story hook, cached shared geometry & material!)
    if (leftForearm) {
      const bandageGeom = this.getOrCreateAttachmentGeometry('survivor_bandage', () =>
        xformGeom(new THREE.CylinderGeometry(5.8, 5.4, 14, 10), 0, 12, 0)
      );
      const bandageMat = this.getOrCreateAttachmentMaterial('survivor_bandage', {
        color: 0xd8cfc2,
        emissive: 0x991616,
        emissiveIntensity: 0.55,
        roughness: 0.88
      });
      const bandage = new THREE.Mesh(bandageGeom, bandageMat);
      bandage.castShadow = false;
      bandage.receiveShadow = false;
      leftForearm.add(bandage);
    }

    // 2. CBRN Twin-Filter Respirator on headBone ONLY for Elena ('cbrn' kitStyle)
    if (actor.headBone && profile.visual.kitStyle === 'cbrn') {
      const cbrnGeom = this.getOrCreateAttachmentGeometry('survivor_cbrn_filters_v2', () =>
        mergeAndDispose([
          xformGeom(new THREE.CylinderGeometry(3.4, 3.4, 5.2, 8), -6.5, 4.5, 10.8, 0, 0, Math.PI * 0.35, 0x262e34),
          xformGeom(new THREE.CylinderGeometry(3.4, 3.4, 5.2, 8), 6.5, 4.5, 10.8, 0, 0, -Math.PI * 0.35, 0x262e34),
          xformGeom(new THREE.CylinderGeometry(3.55, 3.55, 1.3, 8), -7.4, 4.1, 10.8, 0, 0, Math.PI * 0.35, 0xf4c425),
          xformGeom(new THREE.CylinderGeometry(3.55, 3.55, 1.3, 8), 7.4, 4.1, 10.8, 0, 0, -Math.PI * 0.35, 0xf4c425),
          xformGeom(new THREE.BoxGeometry(7.2, 4.8, 4.4), 0, 5.0, 11.4, 0, 0, 0, 0x22282d)
        ])
      );
      const cbrnMat = this.getOrCreateAttachmentMaterial('survivor_cbrn_filters_v2', {
        color: 0xffffff,
        vertexColors: true,
        roughness: 0.72,
        metalness: 0.24
      });
      const cbrnMesh = new THREE.Mesh(cbrnGeom, cbrnMat);
      cbrnMesh.castShadow = false;
      cbrnMesh.receiveShadow = false;
      actor.headBone.add(cbrnMesh);
    }

    // 3. Slim Contoured Military Tactical Pack + IFF Accent Strip merged into 1 vertex-colored mesh!
    if (spineBone) {
      const kitStyle = profile.visual.kitStyle;
      const packColor =
        kitStyle === 'recon'
          ? 0x4b5940
          : kitStyle === 'cbrn'
          ? 0x2d3a44
          : kitStyle === 'stealth'
          ? 0x252a32
          : kitStyle === 'medic'
          ? 0x223650
          : 0x3f3934;
      const trimColor = palette.accentHex;

      const packGeom = this.getOrCreateAttachmentGeometry(`survivor_pack_v2_${profile.id}`, () => {
        const packParts: THREE.BufferGeometry[] = [
          xformGeom(new THREE.BoxGeometry(19, 25, 7.5), 0, 8, -13.5, 0, 0, 0, packColor),
          xformGeom(
            new THREE.BoxGeometry(20, 7, 8.5),
            0,
            19,
            -14.0,
            0,
            0,
            0,
            kitStyle === 'medic' ? 0xd6dfe8 : packColor
          ),
          xformGeom(new THREE.BoxGeometry(15, 9.5, 4.2), 0, 3, -18.5, 0, 0, 0, 0x24282e),
          xformGeom(new THREE.CylinderGeometry(0.9, 1.1, 28, 6), -9.5, 23, -15, -0.12, 0, 0, 0x1b1e22),
          // Crisp IFF accent patch merged into the exact same draw call!
          xformGeom(new THREE.BoxGeometry(10.0, 2.8, 1.4), 0, 18.5, -18.6, 0, 0, 0, trimColor)
        ];
        if (kitStyle === 'cbrn') {
          // Twin sealed CBRN tanks + high-vis hazard-yellow collar/shoulder bands!
          packParts.push(
            xformGeom(new THREE.CylinderGeometry(4.8, 4.8, 25, 10), -5.8, 10, -18.5, 0, 0, 0, 0x3b4852),
            xformGeom(new THREE.CylinderGeometry(4.8, 4.8, 25, 10), 5.8, 10, -18.5, 0, 0, 0, 0x3b4852),
            xformGeom(new THREE.CylinderGeometry(5.05, 5.05, 3.0, 10), -5.8, 17.5, -18.5, 0, 0, 0, 0xf4c425),
            xformGeom(new THREE.CylinderGeometry(5.05, 5.05, 3.0, 10), 5.8, 17.5, -18.5, 0, 0, 0, 0xf4c425),
            xformGeom(new THREE.BoxGeometry(5.2, 2.2, 11.5), -11.8, 19.5, -1.5, 0.12, 0, 0.2, 0xf4c425),
            xformGeom(new THREE.BoxGeometry(5.2, 2.2, 11.5), 11.8, 19.5, -1.5, 0.12, 0, -0.2, 0xf4c425)
          );
        } else if (kitStyle === 'stealth') {
          // Angled composite carbon arrow quiver + cool gunmetal shoulder strap
          packParts.push(
            xformGeom(new THREE.CylinderGeometry(4.0, 3.4, 44, 8), 11, 14, -17, 0, 0, -0.32, 0x2a3038),
            xformGeom(new THREE.CylinderGeometry(4.2, 4.2, 3.2, 8), 15.2, 29, -17, 0, 0, -0.32, 0x82a0bc)
          );
        } else if (kitStyle === 'heavy') {
          // Lowered EOD-9 blast collar resting cleanly on clavicles/shoulders (y = 13.5, well below amber visor!)
          // + safety-orange ballistic trim collar & reinforced heavy EOD demolition backplate!
          packParts.push(
            xformGeom(new THREE.TorusGeometry(17.2, 3.5, 8, 14), 0, 13.5, -1.5, Math.PI / 2 + 0.16, 0, 0, 0x38332e),
            xformGeom(new THREE.TorusGeometry(17.6, 1.05, 6, 14), 0, 13.4, -1.5, Math.PI / 2 + 0.16, 0, 0, 0xe67e22),
            xformGeom(new THREE.BoxGeometry(26, 30, 10), 0, 8, -15, 0, 0, 0, packColor),
            xformGeom(new THREE.BoxGeometry(22, 3.0, 1.6), 0, 14, -20.2, 0, 0, 0, 0xe67e22)
          );
        } else if (kitStyle === 'medic') {
          // Clinical bio-alchemist twin reagent canisters + crimson medical cross on navy/ivory medpack
          packParts.push(
            xformGeom(new THREE.CylinderGeometry(3.0, 3.0, 16, 8), -11, 14, -18, 0, 0, 0, 0x2ec4b6),
            xformGeom(new THREE.CylinderGeometry(3.0, 3.0, 16, 8), 11, 14, -18, 0, 0, 0, 0x2ec4b6),
            xformGeom(new THREE.BoxGeometry(8.5, 2.4, 1.6), 0, 11.5, -18.5, 0, 0, 0, 0xd9382c),
            xformGeom(new THREE.BoxGeometry(2.4, 8.5, 1.6), 0, 11.5, -18.5, 0, 0, 0, 0xd9382c)
          );
        }
        return mergeAndDispose(packParts);
      });

      const packMat = this.getOrCreateAttachmentMaterial('survivor_pack_shared', {
        color: 0xffffff,
        vertexColors: true,
        roughness: 0.86,
        metalness: 0.1
      });
      const packMesh = new THREE.Mesh(packGeom, packMat);
      packMesh.castShadow = false;
      packMesh.receiveShadow = false;
      spineBone.add(packMesh);
    }
  }

  /**
   * Purge Corps tactical equipment:
   * - Dark Aegis containment armor palette + merged glowing visor in 1 SINGLE SkinnedMesh DC!
   * - 1-DC merged realistic weapon (`remington_700` for Watchman, `benelli_m4` for Breacher, `glock17_sup` for Shield, `m4a1` for Trooper/Warden)
   * - Rock-solid upright Ballistic Shield mounted to `spine2Bone` (cancels combat blading yaw so it never twists during aim!)
   * - Commander Vance twin thermal exhaust vents with controllable overheat glow
   */
  public decorateHumanEnemy(actor: RiggedActorInstance, spec: HumanSpec): HumanDecorationResult {
    const palette = PURGE_ARMOR_PALETTES[spec.id] ?? PURGE_ARMOR_PALETTES.trooper;
    this.applyTacticalArmorPalette(actor, palette);

    if (actor.weaponSocket) {
      const weaponId: WorldWeaponModelId =
        spec.id === 'breacher'
          ? 'benelli_m4'
          : spec.id === 'shield'
          ? 'glock17_sup'
          : spec.id === 'watchman'
          ? 'remington_700'
          : 'm4a1';
      actor.weaponSocket.add(this.buildWeaponModel(weaponId));
    }

    let shieldMesh: THREE.Mesh | undefined;
    if (spec.hasShield && actor.spine2Bone) {
      actor.hasShield = true;
      const shieldGeom = this.getOrCreateAttachmentGeometry('purge_ballistic_shield', () =>
        mergeAndDispose([
          // Main heavy ballistic steel body (58cm wide x 114cm tall; leaves lower shins exposed!)
          xformGeom(new THREE.BoxGeometry(56, 110, 5.2), 0, 0, 0, 0, 0, 0, 0x1e242c),
          // Chamfered armored side wings
          xformGeom(new THREE.BoxGeometry(9, 104, 4.4), -30, 0, -2.5, 0, 0.35, 0, 0x262d36),
          xformGeom(new THREE.BoxGeometry(9, 104, 4.4), 30, 0, -2.5, 0, -0.35, 0, 0x262d36),
          // Upper armored viewport frame + recessed dark polycarbonate glass slit
          xformGeom(new THREE.BoxGeometry(36, 15, 6.2), 0, 34, 0.6, 0, 0, 0, 0x14181e),
          xformGeom(new THREE.BoxGeometry(28, 8.5, 6.8), 0, 34, 0.9, 0, 0, 0, 0x2d586e),
          // High-visibility Aegis containment hazard accent bar across front
          xformGeom(new THREE.BoxGeometry(46, 5.5, 1.4), 0, 18, 3.0, 0, 0, 0, 0xd49b24),
          // Rear horizontal forearm brace handle
          xformGeom(new THREE.BoxGeometry(24, 5.0, 7.0), 4, 4, -5.5, 0, 0, 0, 0x2c3238)
        ])
      );
      const shieldMat = this.getOrCreateAttachmentMaterial('purge_ballistic_shield', {
        color: 0xffffff,
        vertexColors: true,
        roughness: 0.46,
        metalness: 0.68
      });
      shieldMesh = new THREE.Mesh(shieldGeom, shieldMat);
      shieldMesh.name = 'ballistic_shield';
      shieldMesh.castShadow = false;
      shieldMesh.receiveShadow = false;
      // Spine2 bone space (+Y up, +Z forward, +X actor's left):
      // Offset slightly left (+12 cm X) and forward (+34 cm Z), centered waist-to-chin (-18 cm Y)
      // so lower shins stay exposed; -0.24 Y rotation cancels applyTacticalAimPose torso blading!
      shieldMesh.position.set(12, -18, 34);
      shieldMesh.rotation.set(0.04, -0.24, 0);
      actor.spine2Bone.add(shieldMesh);
    }

    let ventMesh: THREE.Mesh | undefined;
    if (spec.isBoss && actor.spine2Bone) {
      const ventGeom = this.getOrCreateAttachmentGeometry('warden_thermal_vents', () =>
        mergeAndDispose([
          xformGeom(new THREE.CylinderGeometry(7.2, 8.2, 34, 8), -22, 24, -17, -0.14, 0, 0.16),
          xformGeom(new THREE.CylinderGeometry(7.2, 8.2, 34, 8), 22, 24, -17, -0.14, 0, -0.16),
          xformGeom(new THREE.BoxGeometry(38, 12, 10), 0, 14, -16)
        ])
      );
      // Dedicated per-boss material (only 1 Warden spawns at a time) so overheat pulse animates cleanly
      const ventMat = new THREE.MeshStandardMaterial({
        color: 0x6e3522,
        emissive: 0xc83208,
        emissiveIntensity: 1.1,
        roughness: 0.34,
        metalness: 0.45
      });
      ventMesh = new THREE.Mesh(ventGeom, ventMat);
      ventMesh.name = 'warden_vents';
      ventMesh.castShadow = false;
      ventMesh.receiveShadow = false;
      actor.spine2Bone.add(ventMesh);
      actor.ventMesh = ventMesh;
    }

    let laserLine: THREE.Line | undefined;
    if (spec.hasLaserSight) {
      const geom = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, 1.5, 0.45),
        new THREE.Vector3(0, 1.4, 28)
      ]);
      laserLine = new THREE.Line(geom, this.sharedLaserMat);
      laserLine.frustumCulled = false;
      actor.root.add(laserLine);
    }

    return { laserLine, shieldMesh, ventMesh };
  }

  /**
   * Draw-call-budgeted Infected Horror Mutations:
   * - Basic Shamblers & Sprinters: 0 extra meshes (1 DC total per basic zombie!) — visually differentiated via
   *   distinct bloodied/necrotic textures, gaunt scale profiles, and hunched clawing poses.
   * - Special Infected (Spitter, Stalker, Brute, Specimen-0): strictly <= 1 extra merged mesh per actor,
   *   sharing cached per-archetype geometry & material (0 clones per spawn, castShadow = false)!
   */
  public decorateZombie(actor: RiggedActorInstance, spec: ZombieSpec): void {
    // 0 extra meshes on basic Shamblers & Sprinters (cuts 30+ draw calls in full hordes!)
    if (spec.id === 'shambler' || spec.id === 'sprinter') {
      return;
    }

    if (spec.id === 'spitter' && actor.headBone) {
      const geom = this.getOrCreateAttachmentGeometry('zombie_spitter_head', () =>
        mergeAndDispose([
          // Glowing sunken lime eyes + bilobed corrosive throat sac merged into 1 single mesh!
          xformGeom(new THREE.SphereGeometry(2.2, 6, 6), -3.8, 10.5, 11.2, 0, 0, 0, 0x9bff38),
          xformGeom(new THREE.SphereGeometry(2.2, 6, 6), 3.8, 10.5, 11.2, 0, 0, 0, 0x9bff38),
          xformGeom(new THREE.SphereGeometry(7.2, 10, 8), 0, -2.2, 9.8, 0, 0, 0, 0x62cc22),
          xformGeom(new THREE.SphereGeometry(4.8, 8, 6), -4.5, -4.0, 8.2, 0, 0, 0, 0x4da81a),
          xformGeom(new THREE.SphereGeometry(4.8, 8, 6), 4.5, -4.0, 8.2, 0, 0, 0, 0x4da81a)
        ])
      );
      const mat = this.getOrCreateAttachmentMaterial('zombie_spitter_head', {
        color: 0xffffff,
        vertexColors: true,
        emissive: 0x56c81c,
        emissiveIntensity: 1.05,
        roughness: 0.28,
        metalness: 0.05
      });
      const mesh = new THREE.Mesh(geom, mat);
      mesh.castShadow = false;
      mesh.receiveShadow = false;
      actor.headBone.add(mesh);
      return;
    }

    if (spec.id === 'stalker' && actor.headBone) {
      const geom = this.getOrCreateAttachmentGeometry('zombie_stalker_head', () =>
        mergeAndDispose([
          // Eerie pale-cyan sunken predator eyes + gaunt swept cranial crest
          xformGeom(new THREE.SphereGeometry(2.3, 6, 6), -3.9, 10.6, 11.4, 0, 0, 0, 0x8ce8ff),
          xformGeom(new THREE.SphereGeometry(2.3, 6, 6), 3.9, 10.6, 11.4, 0, 0, 0, 0x8ce8ff),
          xformGeom(new THREE.ConeGeometry(2.4, 11, 5), -5.2, 16.0, 2.0, -0.55, 0, 0.35, 0x262d34),
          xformGeom(new THREE.ConeGeometry(2.4, 11, 5), 5.2, 16.0, 2.0, -0.55, 0, -0.35, 0x262d34)
        ])
      );
      const mat = this.getOrCreateAttachmentMaterial('zombie_stalker_head', {
        color: 0xffffff,
        vertexColors: true,
        emissive: 0x4ac8f0,
        emissiveIntensity: 1.2,
        roughness: 0.35,
        metalness: 0.08
      });
      const mesh = new THREE.Mesh(geom, mat);
      mesh.castShadow = false;
      mesh.receiveShadow = false;
      actor.headBone.add(mesh);
      return;
    }

    if ((spec.id === 'brute' || spec.id === 'specimen0') && actor.spine2Bone) {
      const isBoss = spec.id === 'specimen0';
      const geom = this.getOrCreateAttachmentGeometry(
        isBoss ? 'zombie_specimen0_dorsal' : 'zombie_brute_dorsal',
        () => {
          const boneCol = isBoss ? 0x4c1d22 : 0x453b34;
          const veinCol = isBoss ? 0xb82228 : 0x2c2420;
          const parts: THREE.BufferGeometry[] = [
            // Calcified curved dorsal spines sweeping down the upper back
            xformGeom(new THREE.ConeGeometry(3.6, isBoss ? 24 : 18, 5), -9, 20, -16, -0.78, 0, 0.28, boneCol),
            xformGeom(new THREE.ConeGeometry(4.4, isBoss ? 30 : 22, 5), 0, 23, -18, -0.72, 0, 0, veinCol),
            xformGeom(new THREE.ConeGeometry(3.6, isBoss ? 24 : 18, 5), 9, 20, -16, -0.78, 0, -0.28, boneCol),
            xformGeom(new THREE.ConeGeometry(3.2, isBoss ? 20 : 15, 5), -4.5, 11, -17, -0.92, 0, 0.14, veinCol),
            xformGeom(new THREE.ConeGeometry(3.2, isBoss ? 20 : 15, 5), 4.5, 11, -17, -0.92, 0, -0.14, veinCol),
            // Heavy armored shoulder bone-plates for unmistakable Brute/Tyrant silhouette
            xformGeom(new THREE.BoxGeometry(14, 10, 14), -17, 17, -2, 0.12, 0, 0.24, boneCol),
            xformGeom(new THREE.BoxGeometry(14, 10, 14), 17, 17, -2, 0.12, 0, -0.24, boneCol)
          ];
          if (isBoss) {
            // Exposed Phase-2 glowing crimson dorsal bio-nodes along upper spine
            parts.push(
              xformGeom(new THREE.SphereGeometry(4.8, 8, 6), 0, 19, -15, 0, 0, 0, 0xff3b28),
              xformGeom(new THREE.SphereGeometry(3.8, 8, 6), 0, 9, -15, 0, 0, 0, 0xff3b28)
            );
          }
          return mergeAndDispose(parts);
        }
      );

      const mat = this.getOrCreateAttachmentMaterial(
        isBoss ? 'zombie_specimen0_dorsal' : 'zombie_brute_dorsal',
        {
          color: 0xffffff,
          vertexColors: true,
          emissive: isBoss ? 0x6e1014 : 0x1a0806,
          emissiveIntensity: isBoss ? 0.65 : 0.16,
          roughness: 0.84,
          metalness: 0.06
        }
      );
      const mesh = new THREE.Mesh(geom, mat);
      mesh.castShadow = false;
      mesh.receiveShadow = false;
      actor.spine2Bone.add(mesh);
    }
  }

  /**
   * Procedural upper-body tactical shoulder-aim override for Player & Purge Corps troopers.
   * Verified Mixamo local axes:
   * - RightShoulder (+90 Z): RightArm +X = World UP, +Y = Right, +Z = Forward -> +rotX swings arm FORWARD, +rotZ lowers arm!
   * - LeftShoulder (180 on 1,1,0): LeftArm +X = World UP, +Y = Left, +Z = Backward -> -rotX swings arm FORWARD, +rotZ lowers arm!
   */
  public applyTacticalAimPose(
    actor: RiggedActorInstance,
    aimPitch: number,
    recoilKick: number,
    isCrouching: boolean
  ): void {
    const p = THREE.MathUtils.clamp(aimPitch, -0.75, 0.75);
    if (actor.spineBone) {
      actor.spineBone.rotation.x += isCrouching ? 0.24 : 0.06;
    }
    if (actor.spine2Bone) {
      actor.spine2Bone.rotation.x = -p * 0.45 - recoilKick * 0.25;
      actor.spine2Bone.rotation.y = 0.24; // Combat blading stance
    }

    if (actor.hasShield) {
      // Ballistic Shield Enforcer stance: left arm braces the upright torso-mounted shield from behind,
      // right arm levels sidearm cleanly around the right edge of the shield!
      if (actor.rightArmBone) {
        actor.rightArmBone.rotation.set(1.32, -0.06, 0.36 - p * 0.45 - recoilKick * 0.4);
      }
      if (actor.rightForeArmBone) {
        actor.rightForeArmBone.rotation.set(0.18, 0.0, 0.08);
      }
      if (actor.leftArmBone) {
        actor.leftArmBone.rotation.set(-1.05, 0.06, 0.34 - p * 0.25);
      }
      if (actor.leftForeArmBone) {
        actor.leftForeArmBone.rotation.set(-0.28, 0.0, 0.14);
      }
    } else {
      if (actor.rightArmBone) {
        // Swing right arm forward to chest/shoulder rifle ready stance (NEVER overhead!)
        actor.rightArmBone.rotation.set(1.26, 0.08, 0.44 - p * 0.55 - recoilKick * 0.45);
      }
      if (actor.rightForeArmBone) {
        actor.rightForeArmBone.rotation.set(0.28, 0.0, 0.14);
      }
      if (actor.leftArmBone) {
        // Bring left support arm forward & across chest to cradle rifle handguard
        actor.leftArmBone.rotation.set(-1.12, -0.14, 0.52 - p * 0.48);
      }
      if (actor.leftForeArmBone) {
        actor.leftForeArmBone.rotation.set(-0.62, 0.0, 0.22);
      }
    }

    if (actor.headBone) {
      actor.headBone.rotation.x = -p * 0.35;
      actor.headBone.rotation.y = -0.2;
    }
  }

  /**
   * Procedural hunched undead silhouette & clawing lunge pose for Zombies.
   * Reaches BOTH arms aggressively forward with gnarled hunch & twitching head!
   */
  public applyZombieHunchPose(
    actor: RiggedActorInstance,
    specId: ZombieSpec['id'],
    timeSec: number,
    seedPhase: number,
    attackLunge: number
  ): void {
    const sway = Math.sin(timeSec * (specId === 'sprinter' ? 9.5 : 4.2) + seedPhase);
    const twitch = Math.sin(timeSec * 13.0 + seedPhase * 2.3) * 0.09;

    if (actor.spineBone) {
      actor.spineBone.rotation.x += specId === 'sprinter' ? 0.48 : specId === 'brute' ? 0.4 : 0.34;
      actor.spineBone.rotation.z += sway * 0.14;
    }
    if (actor.spine2Bone) {
      actor.spine2Bone.rotation.x += 0.28 + attackLunge * 0.35;
      actor.spine2Bone.rotation.z -= sway * 0.1;
    }
    if (actor.headBone) {
      actor.headBone.rotation.x -= 0.32;
      actor.headBone.rotation.z = 0.28 + sway * 0.16 + twitch;
    }
    // Outstretched grasping zombie arms reaching straight forward toward prey!
    if (actor.rightArmBone) {
      actor.rightArmBone.rotation.set(1.38 + sway * 0.16 + attackLunge * 0.3, 0.0, 0.34 - attackLunge * 0.42);
    }
    if (actor.rightForeArmBone) {
      actor.rightForeArmBone.rotation.set(0.32 + attackLunge * 0.35, 0.0, 0.22);
    }
    if (actor.leftArmBone) {
      actor.leftArmBone.rotation.set(-1.38 + sway * 0.16 - attackLunge * 0.3, 0.0, 0.34 - attackLunge * 0.42);
    }
    if (actor.leftForeArmBone) {
      actor.leftForeArmBone.rotation.set(-0.32 - attackLunge * 0.35, 0.0, 0.22);
    }
  }

  public disposeObjectHierarchy(obj: THREE.Object3D): void {
    obj.traverse((child) => {
      const mesh = child as THREE.Mesh;
      if (mesh.geometry && !mesh.userData.sharedGeometry && !mesh.geometry.userData?.sharedGeometry) {
        mesh.geometry.dispose();
      }
      if (mesh.material) {
        const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        for (const m of mats) {
          if (!m.userData?.sharedMaterial) {
            m.dispose();
          }
        }
      }
    });
  }

  /**
   * Releases all cached shared geometries, materials, textures, GLTF templates, and KTX2 worker resources.
   */
  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    for (const geom of this.weaponGeomCache.values()) {
      geom.dispose();
    }
    this.weaponGeomCache.clear();

    for (const geom of this.attachmentGeomCache.values()) {
      geom.dispose();
    }
    this.attachmentGeomCache.clear();

    for (const geom of this.mergedHumanGeomCache.values()) {
      geom.dispose();
    }
    this.mergedHumanGeomCache.clear();

    for (const mat of this.archetypeMatCache.values()) {
      mat.dispose();
    }
    this.archetypeMatCache.clear();

    for (const mat of this.hitFlashMatCache.values()) {
      mat.dispose();
    }
    this.hitFlashMatCache.clear();

    for (const mat of this.visorMatCache.values()) {
      mat.dispose();
    }
    this.visorMatCache.clear();

    for (const mat of this.attachmentMatCache.values()) {
      mat.dispose();
    }
    this.attachmentMatCache.clear();

    for (const tex of this.zombieTexCache.values()) {
      tex.dispose();
    }
    this.zombieTexCache.clear();

    for (const tex of this.tacticalTexCache.values()) {
      tex.dispose();
    }
    this.tacticalTexCache.clear();

    if (this.visorEmissiveMaskTex) {
      this.visorEmissiveMaskTex.dispose();
      this.visorEmissiveMaskTex = null;
    }

    for (const set of this.pbrCache.values()) {
      set.diff.dispose();
      set.nor.dispose();
      set.arm.dispose();
    }
    this.pbrCache.clear();

    for (const gltf of this.gltfCache.values()) {
      gltf.scene.traverse((child) => {
        const mesh = child as THREE.Mesh;
        if (mesh.geometry) {
          mesh.geometry.dispose();
        }
        if (mesh.material) {
          const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
          for (const m of mats) {
            const std = m as THREE.MeshStandardMaterial;
            std.map?.dispose();
            std.normalMap?.dispose();
            std.roughnessMap?.dispose();
            std.metalnessMap?.dispose();
            std.aoMap?.dispose();
            std.emissiveMap?.dispose();
            m.dispose();
          }
        }
      });
    }
    this.gltfCache.clear();

    this.sharedWeaponMat.dispose();
    this.sharedLaserMat.dispose();
    this.weaponSurfaceTex.dispose();
    this.ktx2Loader.dispose();
  }
}
