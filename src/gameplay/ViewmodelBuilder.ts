import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { WeaponId } from '../config/weapons';

export interface FpsWeaponRig {
  root: THREE.Group;
  muzzle: THREE.Object3D;
  ejectionPort: THREE.Object3D;
  muzzleFlash: THREE.Group;
  magazine: THREE.Object3D | null;
  slideOrBolt: THREE.Object3D | null;
  reticleMesh: THREE.Mesh | null;
  adsOffset: THREE.Vector3;
  hipOffset: THREE.Vector3;
  /** When true (Leo's Steady Breath), reduces weapon sway to 0.1x */
  steadyBreathActive: boolean;
  /** Sets Compound Bow draw/charge progress (0..1) pulling string & nocked arrow smoothly back */
  setBowCharge: (charge: number) => void;
  /** Plays an animated diagonal FPS tactical combat knife slash across the viewport */
  triggerMeleeSlash: () => void;
  triggerFlash: (intensity?: number) => void;
  update: (
    dt: number,
    recoilKick: number,
    reloadRatio: number,
    isAds: boolean,
    moveRatio: number,
    timeSec: number,
    steadyBreathActive?: boolean
  ) => void;
}

const _xfMat = new THREE.Matrix4();
const _xfPos = new THREE.Vector3();
const _xfQuat = new THREE.Quaternion();
const _xfEuler = new THREE.Euler();
const _xfScale = new THREE.Vector3(1, 1, 1);
const _xfColor = new THREE.Color();

function xf(
  geom: THREE.BufferGeometry,
  px = 0,
  py = 0,
  pz = 0,
  rx = 0,
  ry = 0,
  rz = 0,
  colorHex?: number
): THREE.BufferGeometry {
  const g = geom.index ? geom.toNonIndexed() : geom;
  if (g !== geom) geom.dispose();
  _xfPos.set(px, py, pz);
  _xfEuler.set(rx, ry, rz);
  _xfQuat.setFromEuler(_xfEuler);
  _xfMat.compose(_xfPos, _xfQuat, _xfScale);
  g.applyMatrix4(_xfMat);

  if (!g.getAttribute('normal')) {
    g.computeVertexNormals();
  }

  if (colorHex !== undefined) {
    const count = g.getAttribute('position').count;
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

function mergeAndDispose(parts: THREE.BufferGeometry[]): THREE.BufferGeometry {
  const merged = mergeGeometries(parts, false);
  for (let i = 0; i < parts.length; i++) {
    parts[i].dispose();
  }
  if (!merged) {
    throw new Error('ViewmodelBuilder: mergeGeometries returned null due to mismatched attributes.');
  }
  return merged;
}

function createStarFlashTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, 128, 128);

  // Soft hot plasma core
  const rad = ctx.createRadialGradient(64, 64, 2, 64, 64, 58);
  rad.addColorStop(0.0, 'rgba(255,255,245,1.0)');
  rad.addColorStop(0.22, 'rgba(255,220,115,0.92)');
  rad.addColorStop(0.55, 'rgba(255,120,30,0.42)');
  rad.addColorStop(1.0, 'rgba(255,60,10,0.0)');
  ctx.fillStyle = rad;
  ctx.fillRect(0, 0, 128, 128);

  // Sharp gas-port star spikes
  ctx.save();
  ctx.translate(64, 64);
  for (let i = 0; i < 6; i++) {
    ctx.rotate(Math.PI / 3);
    const g = ctx.createLinearGradient(0, -6, 0, -60);
    g.addColorStop(0, 'rgba(255,248,210,0.95)');
    g.addColorStop(0.45, 'rgba(255,175,55,0.65)');
    g.addColorStop(1, 'rgba(255,90,15,0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.moveTo(-7, 0);
    ctx.lineTo(0, -60);
    ctx.lineTo(7, 0);
    ctx.closePath();
    ctx.fill();
  }
  ctx.restore();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createHoloReticleTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, 128, 128);

  // Subtle sapphire optical anti-reflective lens sheen baked directly into the reticle quad (saves 1 glass DC!)
  const sheen = ctx.createLinearGradient(0, 0, 128, 128);
  sheen.addColorStop(0.0, 'rgba(42, 136, 178, 0.14)');
  sheen.addColorStop(0.5, 'rgba(22, 86, 118, 0.05)');
  sheen.addColorStop(1.0, 'rgba(42, 136, 178, 0.12)');
  ctx.fillStyle = sheen;
  ctx.fillRect(4, 4, 120, 120);

  // Crisp glowing CODM / EOTech red holographic ring + 4 ticks + 2-MOA center dot
  ctx.shadowColor = '#ff2222';
  ctx.shadowBlur = 10;
  ctx.strokeStyle = 'rgba(255, 58, 48, 0.96)';
  ctx.lineWidth = 3.2;
  ctx.beginPath();
  ctx.arc(64, 64, 28, 0, Math.PI * 2);
  ctx.stroke();

  // 4 cardinal ticks
  ctx.lineWidth = 3;
  for (const [x1, y1, x2, y2] of [
    [64, 26, 64, 37],
    [64, 91, 64, 102],
    [26, 64, 37, 64],
    [91, 64, 102, 64]
  ]) {
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }

  // Hot center dot
  ctx.fillStyle = '#ff6558';
  ctx.beginPath();
  ctx.arc(64, 64, 4.2, 0, Math.PI * 2);
  ctx.fill();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createWeaponTexture(mode: 'gunmetal' | 'polymer'): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  // Neutral bright micro-grain base so vertexColors control exact realistic tactical PBR values without darkening!
  ctx.fillStyle = mode === 'gunmetal' ? '#d8dce2' : '#d6dade';
  ctx.fillRect(0, 0, 128, 128);
  let seed = mode === 'gunmetal' ? 137 : 521;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };
  if (mode === 'gunmetal') {
    // Subtle brushed anodized gunmetal streaks + machined edge wear
    for (let y = 0; y < 128; y += 2) {
      const v = Math.floor(198 + rand() * 34);
      ctx.fillStyle = `rgb(${v},${v + 2},${v + 4})`;
      ctx.fillRect(0, y, 128, 2);
    }
    ctx.strokeStyle = 'rgba(255,255,255,0.16)';
    ctx.lineWidth = 1;
    for (let i = 0; i < 18; i++) {
      const y = rand() * 128;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(128, y);
      ctx.stroke();
    }
  } else {
    // Matte stippled / woven ripstop cloth & grip micro-texture
    for (let y = 0; y < 128; y += 4) {
      for (let x = 0; x < 128; x += 4) {
        const v = Math.floor(196 + rand() * 36);
        ctx.fillStyle = `rgb(${v},${v + 1},${v + 2})`;
        ctx.fillRect(x, y, 3, 3);
      }
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2, 2);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

let cachedFlashTex: THREE.CanvasTexture | null = null;
let cachedHoloTex: THREE.CanvasTexture | null = null;
let cachedGunmetalTex: THREE.CanvasTexture | null = null;
let cachedPolymerTex: THREE.CanvasTexture | null = null;

/**
 * Builds a draw-call-budgeted AAA First-Person Weapon Viewmodel (`<= 4-5 DC` steady-state!):
 * - Single merged vertex-colored static weapon mesh (receiver, barrel, Picatinny rails, stock, FDE furniture, optic hood, shotgun shells)
 * - Single merged vertex-colored static gloved hands & survivor-matched sleeves mesh
 * - Cleanly animated reciprocating bolt/slide, removable magazine, Compound Bow bowstring + merged arrow,
 *   combined sapphire-tinted holographic sight reticle, 1-DC merged 3D star muzzle flash, and 1-DC melee combat knife!
 */
export function buildDetailedFpsViewmodel(weaponId: WeaponId, sleeveColorHex = 0x2d332d): FpsWeaponRig {
  if (!cachedFlashTex) cachedFlashTex = createStarFlashTexture();
  if (!cachedHoloTex) cachedHoloTex = createHoloReticleTexture();
  if (!cachedGunmetalTex) cachedGunmetalTex = createWeaponTexture('gunmetal');
  if (!cachedPolymerTex) cachedPolymerTex = createWeaponTexture('polymer');

  const root = new THREE.Group();
  root.name = `fps_viewmodel_${weaponId}`;

  // Weapon pivot group (dips cleanly out of view during FPS Melee Knife Slash!)
  const weaponGroup = new THREE.Group();
  weaponGroup.name = 'weapon_body';
  root.add(weaponGroup);

  // Vertex-colored PBR palette (multiplied over bright neutral micro-grain textures)
  const STEEL = 0x58626e;
  const DARK_STEEL = 0x2f353d;
  const POLYMER = 0x333840;
  const FDE = weaponId === 'benelli_m4' ? 0x5d646d : weaponId === 'mp5a3' ? 0x4b535d : 0x9b8667;
  const SHELL_RED = 0x982420;
  const BRASS = 0xc9a04c;
  const PEQ_LED = 0x42ff82;
  const GLOVE = 0x383d44;
  const KNIFE_EDGE = 0xd6e0ea;
  const FLETCH_CYAN = 0x44d8ff;

  // Lift survivor sleeve color slightly so woven fabric reads clearly in low-light interiors
  const sleeveColor = new THREE.Color(sleeveColorHex);
  sleeveColor.lerp(new THREE.Color(0xffffff), 0.14);
  const SLEEVE = sleeveColor.getHex();

  // Only 2 opaque PBR materials total (1 for static + animated weapon parts, 1 for gloved hands + sleeves!)
  const weaponMat = new THREE.MeshStandardMaterial({
    map: cachedGunmetalTex,
    color: 0xffffff,
    vertexColors: true,
    roughness: 0.62,
    metalness: 0.44
  });
  const handsMat = new THREE.MeshStandardMaterial({
    map: cachedPolymerTex,
    color: 0xffffff,
    vertexColors: true,
    roughness: 0.92,
    metalness: 0.04
  });
  const reticleMat = new THREE.MeshBasicMaterial({
    map: cachedHoloTex,
    transparent: true,
    opacity: 0.96,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide
  });

  const staticWeaponParts: THREE.BufferGeometry[] = [];
  const staticHandsParts: THREE.BufferGeometry[] = [];

  let muzzleZ = 0.62;
  let muzzleY = 0.025;
  let opticY = 0.088;
  let opticZ = 0.01;
  let hasHolo = true;
  let magazine: THREE.Object3D | null = null;
  let slideOrBolt: THREE.Object3D | null = null;
  let slideBaseZ = 0.02;
  let magDropDirY = -0.16;
  let magDropDirZ = 0.0;

  // Compound Bow animated draw references
  let bowStringLine: THREE.Line | null = null;
  let bowArrowMesh: THREE.Mesh | null = null;

  if (weaponId === 'm4a1') {
    staticWeaponParts.push(
      // Receiver, magwell, buffer tube, forward assist
      xf(new THREE.BoxGeometry(0.044, 0.068, 0.27), 0, 0.008, -0.01, 0, 0, 0, STEEL),
      xf(new THREE.BoxGeometry(0.04, 0.022, 0.09), 0, -0.036, 0.06, 0, 0, 0, STEEL),
      xf(new THREE.CylinderGeometry(0.015, 0.015, 0.22, 10), 0, 0.014, -0.23, Math.PI / 2, 0, 0, STEEL),
      xf(new THREE.BoxGeometry(0.014, 0.02, 0.042), 0.027, 0.018, -0.06, 0, 0, 0, STEEL),
      // Barrel, gas tube, suppressor/compensator, front sight post
      xf(new THREE.CylinderGeometry(0.012, 0.013, 0.44, 12), 0, 0.018, 0.34, Math.PI / 2, 0, 0, DARK_STEEL),
      xf(new THREE.CylinderGeometry(0.004, 0.004, 0.26, 6), 0, 0.034, 0.25, Math.PI / 2, 0, 0, DARK_STEEL),
      xf(new THREE.CylinderGeometry(0.02, 0.018, 0.15, 12), 0, 0.018, 0.58, Math.PI / 2, 0, 0, DARK_STEEL),
      xf(new THREE.BoxGeometry(0.009, 0.024, 0.014), 0, 0.046, 0.44, 0, 0, 0, DARK_STEEL),
      // Handguard, grip, foregrip, crane stock, PEQ-15 housing + LED
      xf(new THREE.BoxGeometry(0.046, 0.052, 0.27), 0, 0.016, 0.26, 0, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.03, 0.112, 0.046), 0, -0.072, -0.09, -0.28, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.026, 0.082, 0.03), 0, -0.052, 0.26, 0.12, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.042, 0.108, 0.19), 0, -0.008, -0.32, 0, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.026, 0.024, 0.086), -0.032, 0.025, 0.31, 0, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.006, 0.006, 0.006), -0.032, 0.033, 0.27, 0, 0, 0, PEQ_LED),
      // FDE rail guards & cheek riser
      xf(new THREE.BoxGeometry(0.052, 0.018, 0.21), 0, 0.014, 0.26, 0, 0, 0, FDE),
      xf(new THREE.BoxGeometry(0.046, 0.028, 0.12), 0, 0.022, -0.28, 0, 0, 0, FDE),
      xf(new THREE.BoxGeometry(0.032, 0.018, 0.046), 0, -0.015, 0.26, 0, 0, 0, FDE)
    );
    for (let rz = -0.1; rz <= 0.35; rz += 0.026) {
      staticWeaponParts.push(xf(new THREE.BoxGeometry(0.024, 0.007, 0.013), 0, 0.045, rz, 0, 0, 0, POLYMER));
    }

    const magGeom = mergeAndDispose([
      xf(new THREE.BoxGeometry(0.032, 0.11, 0.062), 0, -0.09, 0.062, 0.1, 0, 0, FDE),
      xf(new THREE.BoxGeometry(0.032, 0.085, 0.062), 0, -0.175, 0.082, 0.28, 0, 0, FDE)
    ]);
    magazine = new THREE.Mesh(magGeom, weaponMat);
    magazine.castShadow = false;
    magazine.receiveShadow = false;
    weaponGroup.add(magazine);

    slideBaseZ = 0.02;
    slideOrBolt = new THREE.Mesh(xf(new THREE.BoxGeometry(0.01, 0.02, 0.072), 0, 0, 0, 0, 0, 0, DARK_STEEL), weaponMat);
    slideOrBolt.position.set(0.024, 0.018, slideBaseZ);
    slideOrBolt.castShadow = false;
    slideOrBolt.receiveShadow = false;
    weaponGroup.add(slideOrBolt);

    staticHandsParts.push(
      xf(new THREE.BoxGeometry(0.044, 0.064, 0.058), 0.005, -0.078, -0.096, -0.26, 0, 0, GLOVE),
      xf(new THREE.BoxGeometry(0.048, 0.052, 0.064), -0.012, -0.048, 0.25, 0.14, 0.22, 0, GLOVE),
      xf(new THREE.CylinderGeometry(0.028, 0.029, 0.032, 8), 0.048, -0.138, -0.165, Math.PI * 0.44, 0, -0.38, GLOVE),
      xf(new THREE.CylinderGeometry(0.029, 0.03, 0.034, 8), -0.078, -0.142, 0.14, Math.PI * 0.44, 0, 0.62, GLOVE),
      xf(new THREE.CylinderGeometry(0.028, 0.036, 0.24, 10), 0.098, -0.222, -0.245, Math.PI * 0.44, 0, -0.38, SLEEVE),
      xf(new THREE.CylinderGeometry(0.029, 0.038, 0.28, 10), -0.155, -0.238, 0.035, Math.PI * 0.44, 0, 0.62, SLEEVE)
    );
    muzzleZ = 0.67;
    muzzleY = 0.018;
    opticY = 0.094;
    opticZ = 0.01;
  } else if (weaponId === 'benelli_m4') {
    staticWeaponParts.push(
      xf(new THREE.BoxGeometry(0.046, 0.07, 0.26), 0, 0.004, 0.0, 0, 0, 0, STEEL),
      xf(new THREE.CylinderGeometry(0.016, 0.017, 0.58, 12), 0, 0.024, 0.39, Math.PI / 2, 0, 0, DARK_STEEL),
      xf(new THREE.CylinderGeometry(0.014, 0.014, 0.52, 10), 0, -0.01, 0.36, Math.PI / 2, 0, 0, DARK_STEEL),
      xf(new THREE.BoxGeometry(0.01, 0.022, 0.016), 0, 0.044, 0.62, 0, 0, 0, DARK_STEEL),
      xf(new THREE.BoxGeometry(0.048, 0.054, 0.24), 0, -0.014, 0.26, 0, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.032, 0.108, 0.046), 0, -0.068, -0.11, -0.3, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.044, 0.102, 0.28), 0, -0.018, -0.27, 0.06, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.052, 0.016, 0.18), 0, -0.012, 0.26, 0, 0, 0, FDE)
    );
    for (let rz = -0.09; rz <= 0.11; rz += 0.026) {
      staticWeaponParts.push(xf(new THREE.BoxGeometry(0.024, 0.007, 0.013), 0, 0.043, rz, 0, 0, 0, POLYMER));
    }
    // 4 crimson shotgun shells + brass rims merged directly into the static weapon draw call!
    for (let s = 0; s < 4; s++) {
      const sz = -0.02 + s * 0.024;
      staticWeaponParts.push(
        xf(new THREE.CylinderGeometry(0.0072, 0.0072, 0.036, 8), 0.028, -0.018, sz, 0, 0, 0, SHELL_RED),
        xf(new THREE.CylinderGeometry(0.0075, 0.0075, 0.01, 8), 0.028, 0.004, sz, 0, 0, 0, BRASS)
      );
    }

    slideBaseZ = 0.04;
    slideOrBolt = new THREE.Mesh(xf(new THREE.BoxGeometry(0.012, 0.022, 0.075), 0, 0, 0, 0, 0, 0, DARK_STEEL), weaponMat);
    slideOrBolt.position.set(0.024, 0.014, slideBaseZ);
    slideOrBolt.castShadow = false;
    slideOrBolt.receiveShadow = false;
    weaponGroup.add(slideOrBolt);

    staticHandsParts.push(
      xf(new THREE.BoxGeometry(0.048, 0.066, 0.062), 0.005, -0.074, -0.115, -0.26, 0, 0, GLOVE),
      xf(new THREE.BoxGeometry(0.054, 0.054, 0.068), -0.012, -0.032, 0.26, 0.1, 0.18, 0, GLOVE),
      xf(new THREE.CylinderGeometry(0.028, 0.029, 0.032, 8), 0.048, -0.136, -0.18, Math.PI * 0.44, 0, -0.38, GLOVE),
      xf(new THREE.CylinderGeometry(0.029, 0.03, 0.034, 8), -0.08, -0.135, 0.145, Math.PI * 0.44, 0, 0.62, GLOVE),
      xf(new THREE.CylinderGeometry(0.028, 0.036, 0.24, 10), 0.098, -0.222, -0.255, Math.PI * 0.44, 0, -0.38, SLEEVE),
      xf(new THREE.CylinderGeometry(0.029, 0.038, 0.28, 10), -0.155, -0.238, 0.045, Math.PI * 0.44, 0, 0.62, SLEEVE)
    );
    muzzleZ = 0.7;
    muzzleY = 0.024;
    opticY = 0.092;
    opticZ = 0.01;
  } else if (weaponId === 'mp5a3') {
    staticWeaponParts.push(
      xf(new THREE.BoxGeometry(0.052, 0.074, 0.3), 0, 0.008, 0.03, 0, 0, 0, STEEL),
      xf(new THREE.CylinderGeometry(0.015, 0.015, 0.24, 10), 0, 0.032, 0.16, Math.PI / 2, 0, 0, STEEL),
      xf(new THREE.CylinderGeometry(0.014, 0.014, 0.22, 10), 0, 0.006, 0.32, Math.PI / 2, 0, 0, DARK_STEEL),
      xf(new THREE.CylinderGeometry(0.02, 0.02, 0.12, 10), 0, 0.006, 0.41, Math.PI / 2, 0, 0, DARK_STEEL),
      xf(new THREE.BoxGeometry(0.054, 0.052, 0.18), 0, -0.008, 0.22, 0, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.032, 0.105, 0.046), 0, -0.068, -0.06, -0.26, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.042, 0.088, 0.2), 0, 0.0, -0.2, 0, 0, 0, POLYMER)
    );
    const magGeom = xf(new THREE.BoxGeometry(0.026, 0.19, 0.042), 0, -0.115, 0.09, 0.22, 0, 0, DARK_STEEL);
    magazine = new THREE.Mesh(magGeom, weaponMat);
    magazine.castShadow = false;
    magazine.receiveShadow = false;
    weaponGroup.add(magazine);

    staticHandsParts.push(
      xf(new THREE.BoxGeometry(0.046, 0.064, 0.06), 0.005, -0.072, -0.065, -0.24, 0, 0, GLOVE),
      xf(new THREE.BoxGeometry(0.05, 0.052, 0.064), -0.01, -0.028, 0.21, 0.12, 0.2, 0, GLOVE),
      xf(new THREE.CylinderGeometry(0.027, 0.029, 0.032, 8), 0.042, -0.132, -0.145, Math.PI * 0.44, 0, -0.36, GLOVE),
      xf(new THREE.CylinderGeometry(0.028, 0.036, 0.24, 10), 0.082, -0.195, -0.22, Math.PI * 0.44, 0, -0.36, SLEEVE),
      xf(new THREE.CylinderGeometry(0.029, 0.038, 0.28, 10), -0.118, -0.168, 0.05, Math.PI * 0.42, 0, 0.56, SLEEVE)
    );
    muzzleZ = 0.48;
    muzzleY = 0.006;
    opticY = 0.09;
    opticZ = 0.01;
  } else if (weaponId === 'glock17_sup') {
    // Suppressed Glock-17: NO overlapping static slide! Internal steel chamber + single animated slide + removable mag!
    staticWeaponParts.push(
      xf(new THREE.BoxGeometry(0.024, 0.024, 0.1), 0, 0.02, 0.06, 0, 0, 0, STEEL),
      xf(new THREE.CylinderGeometry(0.017, 0.017, 0.22, 12), 0, 0.022, 0.26, Math.PI / 2, 0, 0, DARK_STEEL),
      xf(new THREE.BoxGeometry(0.034, 0.026, 0.19), 0, -0.008, 0.045, 0, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.032, 0.115, 0.046), 0, -0.066, -0.03, -0.24, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.036, 0.018, 0.065), 0, -0.022, 0.1, 0, 0, 0, FDE)
    );

    slideBaseZ = 0.055;
    const slideGeom = mergeAndDispose([
      xf(new THREE.BoxGeometry(0.036, 0.038, 0.2), 0, 0, 0, 0, 0, 0, STEEL),
      xf(new THREE.BoxGeometry(0.006, 0.01, 0.014), 0, 0.022, 0.088, 0, 0, 0, DARK_STEEL)
    ]);
    slideOrBolt = new THREE.Mesh(slideGeom, weaponMat);
    slideOrBolt.position.set(0, 0.022, slideBaseZ);
    slideOrBolt.castShadow = false;
    slideOrBolt.receiveShadow = false;
    weaponGroup.add(slideOrBolt);

    const magGeom = mergeAndDispose([
      xf(new THREE.BoxGeometry(0.022, 0.125, 0.034), 0, -0.072, -0.032, -0.24, 0, 0, DARK_STEEL),
      xf(new THREE.BoxGeometry(0.028, 0.014, 0.042), 0, -0.132, -0.048, -0.24, 0, 0, POLYMER)
    ]);
    magazine = new THREE.Mesh(magGeom, weaponMat);
    magazine.castShadow = false;
    magazine.receiveShadow = false;
    magDropDirY = -0.15;
    magDropDirZ = -0.038;
    weaponGroup.add(magazine);

    staticHandsParts.push(
      xf(new THREE.BoxGeometry(0.05, 0.068, 0.062), 0.0, -0.072, -0.032, -0.22, 0, 0, GLOVE),
      xf(new THREE.CylinderGeometry(0.027, 0.029, 0.032, 8), 0.048, -0.128, -0.115, Math.PI * 0.44, 0, -0.38, GLOVE),
      xf(new THREE.CylinderGeometry(0.027, 0.029, 0.032, 8), -0.048, -0.128, -0.11, Math.PI * 0.44, 0, 0.38, GLOVE),
      xf(new THREE.CylinderGeometry(0.028, 0.036, 0.25, 10), 0.09, -0.195, -0.205, Math.PI * 0.44, 0, -0.38, SLEEVE),
      xf(new THREE.CylinderGeometry(0.028, 0.036, 0.25, 10), -0.09, -0.195, -0.195, Math.PI * 0.44, 0, 0.38, SLEEVE)
    );
    muzzleZ = 0.39;
    muzzleY = 0.022;
    opticY = 0.068;
    opticZ = -0.01;
  } else if (weaponId === 'remington_700') {
    // Scoped Remington 700 Tactical .308 Bolt-Action Rifle
    staticWeaponParts.push(
      xf(new THREE.BoxGeometry(0.044, 0.056, 0.26), 0, 0.008, 0.02, 0, 0, 0, STEEL),
      xf(new THREE.CylinderGeometry(0.013, 0.015, 0.64, 12), 0, 0.022, 0.44, Math.PI / 2, 0, 0, DARK_STEEL),
      xf(new THREE.CylinderGeometry(0.021, 0.021, 0.26, 12), 0, 0.082, 0.04, Math.PI / 2, 0, 0, DARK_STEEL),
      xf(new THREE.CylinderGeometry(0.027, 0.022, 0.08, 12), 0, 0.082, 0.2, Math.PI / 2, 0, 0, DARK_STEEL),
      xf(new THREE.BoxGeometry(0.048, 0.052, 0.42), 0, -0.008, 0.24, 0, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.042, 0.11, 0.3), 0, -0.024, -0.24, 0, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.046, 0.026, 0.14), 0, 0.024, -0.22, 0, 0, 0, FDE)
    );
    slideBaseZ = -0.03;
    slideOrBolt = new THREE.Mesh(xf(new THREE.BoxGeometry(0.042, 0.014, 0.022), 0, 0, 0, 0, 0, 0, STEEL), weaponMat);
    slideOrBolt.position.set(0.03, 0.02, slideBaseZ);
    slideOrBolt.castShadow = false;
    slideOrBolt.receiveShadow = false;
    weaponGroup.add(slideOrBolt);

    const magGeom = xf(new THREE.BoxGeometry(0.03, 0.08, 0.072), 0, -0.065, 0.04, 0, 0, 0, DARK_STEEL);
    magazine = new THREE.Mesh(magGeom, weaponMat);
    magazine.castShadow = false;
    magazine.receiveShadow = false;
    weaponGroup.add(magazine);

    staticHandsParts.push(
      xf(new THREE.BoxGeometry(0.046, 0.062, 0.058), 0.005, -0.072, -0.1, -0.25, 0, 0, GLOVE),
      xf(new THREE.BoxGeometry(0.05, 0.052, 0.064), -0.01, -0.036, 0.26, 0.1, 0.2, 0, GLOVE),
      xf(new THREE.CylinderGeometry(0.028, 0.036, 0.24, 10), 0.095, -0.22, -0.24, Math.PI * 0.44, 0, -0.38, SLEEVE),
      xf(new THREE.CylinderGeometry(0.029, 0.038, 0.28, 10), -0.15, -0.23, 0.04, Math.PI * 0.44, 0, 0.6, SLEEVE)
    );
    muzzleZ = 0.78;
    muzzleY = 0.022;
    opticY = 0.082;
    opticZ = -0.02;
  } else {
    // Tactical Compound Bow: 1-DC merged bow assembly (riser + limbs + brass cams + sight ring) + glowing pin + bowstring + 1-DC merged arrow!
    hasHolo = false;
    opticY = 0.056;
    opticZ = 0.055;
    staticWeaponParts.push(
      xf(new THREE.BoxGeometry(0.032, 0.44, 0.052), 0, 0, 0, 0, 0, 0, STEEL),
      xf(new THREE.CylinderGeometry(0.012, 0.01, 0.18, 8), 0, -0.14, 0.11, Math.PI / 2, 0, 0, DARK_STEEL),
      xf(new THREE.BoxGeometry(0.014, 0.046, 0.032), 0.018, 0.045, 0.035, 0, 0, 0, STEEL),
      xf(new THREE.BoxGeometry(0.026, 0.36, 0.028), 0, 0.32, -0.055, -0.35, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.026, 0.36, 0.028), 0, -0.32, -0.055, 0.35, 0, 0, POLYMER),
      xf(new THREE.CylinderGeometry(0.052, 0.052, 0.022, 12), 0, 0.48, -0.11, 0, 0, Math.PI / 2, BRASS),
      xf(new THREE.CylinderGeometry(0.052, 0.052, 0.022, 12), 0, -0.48, -0.11, 0, 0, Math.PI / 2, BRASS),
      xf(new THREE.TorusGeometry(0.022, 0.0032, 8, 18), 0, opticY, opticZ, 0, 0, 0, POLYMER)
    );

    const sightPin = new THREE.Mesh(
      new THREE.SphereGeometry(0.0032, 8, 8),
      new THREE.MeshBasicMaterial({ color: 0x38ff7a })
    );
    sightPin.position.set(0, opticY, opticZ);
    sightPin.castShadow = false;
    sightPin.receiveShadow = false;
    weaponGroup.add(sightPin);

    // Animated 3-vertex taut bowstring (upper cam -> nock point -> lower cam)
    const strGeom = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0.48, -0.11),
      new THREE.Vector3(0.014, 0.018, -0.11),
      new THREE.Vector3(0, -0.48, -0.11)
    ]);
    const strMat = new THREE.LineBasicMaterial({ color: 0xd8e0e8, transparent: true, opacity: 0.9 });
    bowStringLine = new THREE.Line(strGeom, strMat);
    weaponGroup.add(bowStringLine);

    // Animated nocked carbon arrow merged into 1 single vertex-colored mesh (shaft + broadhead + cyan fletching!)
    const arrowGeom = mergeAndDispose([
      xf(new THREE.CylinderGeometry(0.0048, 0.0048, 0.72, 6), 0.014, 0.018, 0.24, Math.PI / 2, 0, 0, FDE),
      xf(new THREE.ConeGeometry(0.011, 0.048, 4), 0.014, 0.018, 0.62, Math.PI / 2, 0, 0, DARK_STEEL),
      xf(new THREE.BoxGeometry(0.002, 0.028, 0.065), 0.014, 0.026, -0.06, 0, 0, 0, FLETCH_CYAN),
      xf(new THREE.BoxGeometry(0.028, 0.002, 0.065), 0.014, 0.018, -0.06, 0, 0, 0, FLETCH_CYAN)
    ]);
    bowArrowMesh = new THREE.Mesh(arrowGeom, weaponMat);
    bowArrowMesh.castShadow = false;
    bowArrowMesh.receiveShadow = false;
    weaponGroup.add(bowArrowMesh);

    staticHandsParts.push(
      xf(new THREE.BoxGeometry(0.05, 0.068, 0.06), 0, -0.02, 0, 0, 0, 0, GLOVE),
      xf(new THREE.CylinderGeometry(0.029, 0.031, 0.034, 8), -0.048, -0.088, -0.08, Math.PI * 0.44, 0, 0.42, GLOVE),
      xf(new THREE.CylinderGeometry(0.03, 0.038, 0.26, 10), -0.105, -0.165, -0.165, Math.PI * 0.44, 0, 0.42, SLEEVE)
    );
    muzzleZ = 0.58;
    muzzleY = 0.018;
  }

  // Real 3D EOTech / Holographic Reflex Sight Hood (merged into static weapon) + combined sapphire-sheen Reticle Quad!
  let reticleMesh: THREE.Mesh | null = null;
  if (hasHolo) {
    const hw = weaponId === 'glock17_sup' ? 0.026 : 0.036;
    const hh = weaponId === 'glock17_sup' ? 0.024 : 0.034;
    const hd = weaponId === 'glock17_sup' ? 0.042 : 0.068;
    const thick = 0.0052;
    staticWeaponParts.push(
      xf(new THREE.BoxGeometry(hw + 0.01, 0.014, hd), 0, opticY - hh * 0.5 - 0.008, opticZ, 0, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(thick, hh, hd), -hw * 0.5, opticY, opticZ, 0, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(thick, hh, hd), hw * 0.5, opticY, opticZ, 0, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(hw + thick, thick, hd), 0, opticY + hh * 0.5, opticZ, 0, 0, 0, POLYMER)
    );

    reticleMesh = new THREE.Mesh(new THREE.PlaneGeometry(hw * 0.84, hh * 0.84), reticleMat);
    reticleMesh.position.set(0, opticY, opticZ);
    reticleMesh.rotation.y = Math.PI;
    reticleMesh.castShadow = false;
    reticleMesh.receiveShadow = false;
    weaponGroup.add(reticleMesh);
  }

  if (staticWeaponParts.length) {
    const staticWeaponMesh = new THREE.Mesh(mergeAndDispose(staticWeaponParts), weaponMat);
    staticWeaponMesh.castShadow = false;
    staticWeaponMesh.receiveShadow = false;
    weaponGroup.add(staticWeaponMesh);
  }
  if (staticHandsParts.length) {
    const staticHandsMesh = new THREE.Mesh(mergeAndDispose(staticHandsParts), handsMat);
    staticHandsMesh.castShadow = false;
    staticHandsMesh.receiveShadow = false;
    weaponGroup.add(staticHandsMesh);
  }

  // Sleek Tactical Combat Knife merged into 1 single vertex-colored mesh (`triggerMeleeSlash()`)!
  const knifeGroup = new THREE.Group();
  knifeGroup.name = 'fps_melee_knife';
  knifeGroup.visible = false;
  const knifeGeom = mergeAndDispose([
    xf(new THREE.BoxGeometry(0.005, 0.032, 0.19), 0, 0.004, 0.12, 0, 0, 0, DARK_STEEL),
    xf(new THREE.ConeGeometry(0.017, 0.058, 4), 0, 0.004, 0.24, Math.PI / 2, Math.PI / 4, 0, DARK_STEEL),
    xf(new THREE.BoxGeometry(0.003, 0.007, 0.185), 0, -0.013, 0.12, 0, 0, 0, KNIFE_EDGE),
    xf(new THREE.BoxGeometry(0.018, 0.056, 0.012), 0, 0, 0.022, 0, 0, 0, POLYMER),
    xf(new THREE.BoxGeometry(0.024, 0.032, 0.12), 0, -0.002, -0.042, 0, 0, 0, POLYMER),
    xf(new THREE.BoxGeometry(0.056, 0.062, 0.072), 0.004, -0.008, -0.048, 0, 0, 0, GLOVE),
    xf(new THREE.CylinderGeometry(0.028, 0.036, 0.26, 10), 0.03, -0.055, -0.19, Math.PI * 0.46, 0, -0.22, SLEEVE)
  ]);
  const knifeMesh = new THREE.Mesh(knifeGeom, weaponMat);
  knifeMesh.castShadow = false;
  knifeMesh.receiveShadow = false;
  knifeGroup.add(knifeMesh);
  root.add(knifeGroup);

  // Muzzle & ejection port anchors
  const muzzle = new THREE.Object3D();
  muzzle.name = 'muzzle';
  muzzle.position.set(0, muzzleY, muzzleZ);
  weaponGroup.add(muzzle);

  const ejectionPort = new THREE.Object3D();
  ejectionPort.name = 'ejectionPort';
  ejectionPort.position.set(0.036, 0.022, 0.02);
  weaponGroup.add(ejectionPort);

  // Punchy 3D Multi-Plane Star Muzzle Flash merged into 1 single draw call + Dynamic Muzzle Flash PointLight!
  const muzzleFlash = new THREE.Group();
  muzzleFlash.position.copy(muzzle.position);
  muzzleFlash.visible = false;
  const flashMat = new THREE.MeshBasicMaterial({
    map: cachedFlashTex,
    transparent: true,
    opacity: 0.98,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide
  });
  const flashGeom = mergeAndDispose([
    xf(new THREE.PlaneGeometry(0.36, 0.36), 0, 0, 0),
    xf(new THREE.PlaneGeometry(0.4, 0.18), 0, 0, 0.16, 0, Math.PI / 2, 0),
    xf(new THREE.PlaneGeometry(0.4, 0.18), 0, 0, 0.16, Math.PI / 2, 0, Math.PI / 2)
  ]);
  const flashMesh = new THREE.Mesh(flashGeom, flashMat);
  flashMesh.castShadow = false;
  flashMesh.receiveShadow = false;
  muzzleFlash.add(flashMesh);
  weaponGroup.add(muzzleFlash);

  const muzzleLight = new THREE.PointLight(0xffb44c, 0, 12, 1.5);
  muzzleLight.position.set(0, muzzleY + 0.04, muzzleZ + 0.1);
  muzzleLight.castShadow = false;
  weaponGroup.add(muzzleLight);

  let flashTimer = 0;
  let kickZ = 0;
  let kickRotX = 0;
  let targetBowCharge = 0;
  let currentBowCharge = 0;
  let meleeSlashTimer = 0;
  const MELEE_SLASH_DUR = 0.36;

  // Exact optic alignment offset so ADS brings the 3D holographic sight (or Bow fiber-optic pin!) dead-center onto screen!
  const adsOffset = new THREE.Vector3(
    0.0,
    -(opticY + 0.002),
    weaponId === 'glock17_sup' ? -0.25 : weaponId === 'compound_bow' ? -0.22 : -0.205
  );
  const hipOffset = new THREE.Vector3(0.21, -0.2, weaponId === 'glock17_sup' ? -0.4 : -0.44);

  const setBowCharge = (charge: number) => {
    targetBowCharge = THREE.MathUtils.clamp(charge, 0, 1);
  };

  const triggerMeleeSlash = () => {
    meleeSlashTimer = MELEE_SLASH_DUR;
  };

  const triggerFlash = (intensity = 1.0) => {
    flashTimer = 0.082;
    const hasFlash = weaponId !== 'compound_bow';
    muzzleFlash.visible = hasFlash;
    const sc =
      (weaponId === 'benelli_m4' ? 1.68 : weaponId === 'glock17_sup' ? 0.48 : 1.28) *
      (0.9 + Math.random() * 0.28) *
      intensity;
    muzzleFlash.scale.setScalar(sc);
    muzzleFlash.rotation.z = Math.random() * Math.PI * 2;
    muzzleLight.intensity = hasFlash
      ? (weaponId === 'benelli_m4' ? 7.2 : weaponId === 'glock17_sup' ? 1.2 : 5.0) * intensity
      : 0;
    kickZ = Math.min(0.09, kickZ + (weaponId === 'benelli_m4' ? 0.074 : 0.038));
    kickRotX = Math.min(0.19, kickRotX + (weaponId === 'benelli_m4' ? 0.14 : 0.058));
    if (weaponId === 'compound_bow') {
      targetBowCharge = 0;
      currentBowCharge = 0;
    }
  };

  const rig: FpsWeaponRig = {
    root,
    muzzle,
    ejectionPort,
    muzzleFlash,
    magazine,
    slideOrBolt,
    reticleMesh,
    adsOffset,
    hipOffset,
    steadyBreathActive: false,
    setBowCharge,
    triggerMeleeSlash,
    triggerFlash,
    update: (
      dt: number,
      recoilPitch: number,
      reloadRatio: number,
      isAds: boolean,
      moveRatio: number,
      timeSec: number,
      steadyBreathOverride?: boolean
    ) => {
      if (flashTimer > 0) {
        flashTimer -= dt;
        muzzleLight.intensity = Math.max(0, muzzleLight.intensity * (1 - Math.min(1, dt * 22)));
        const fadeRatio = Math.max(0.35, flashTimer / 0.082);
        muzzleFlash.scale.multiplyScalar(0.92 + 0.08 * fadeRatio);
        if (flashTimer <= 0) {
          muzzleFlash.visible = false;
          muzzleLight.intensity = 0;
        }
      }

      kickZ = THREE.MathUtils.lerp(kickZ, 0, Math.min(1, dt * 18));
      kickRotX = THREE.MathUtils.lerp(kickRotX, 0, Math.min(1, dt * 14));

      if (slideOrBolt) {
        slideOrBolt.position.z = slideBaseZ - kickZ * (weaponId === 'glock17_sup' ? 1.15 : 0.9);
      }

      // Compound Bow string pull-back & nocked arrow draw animation!
      if (weaponId === 'compound_bow') {
        const effectiveTarget = reloadRatio > 0 ? 0 : targetBowCharge;
        currentBowCharge = THREE.MathUtils.lerp(currentBowCharge, effectiveTarget, Math.min(1, dt * 16));
        const pull = currentBowCharge * 0.25;
        if (bowStringLine) {
          const strPos = bowStringLine.geometry.getAttribute('position') as THREE.BufferAttribute;
          strPos.setXYZ(1, 0.014, 0.018, -0.11 - pull);
          strPos.needsUpdate = true;
        }
        if (bowArrowMesh) {
          if (reloadRatio > 0.35) {
            bowArrowMesh.visible = false;
          } else {
            bowArrowMesh.visible = true;
            const nockSlide = reloadRatio > 0 ? (reloadRatio / 0.35) * 0.18 : 0;
            bowArrowMesh.position.set(0, -nockSlide * 0.25, -pull - nockSlide);
          }
        }
      }

      // Smooth figure-8 tactical weapon sway + breathing (frozen to 0.1x during Leo's Steady Breath!)
      const isSteady = Boolean(steadyBreathOverride ?? rig.steadyBreathActive);
      const swayMult = isSteady ? 0.1 : 1.0;
      const swayAmt = (isAds ? 0.0022 : 0.011 * (0.25 + moveRatio * 0.85)) * swayMult;
      const swayX = Math.sin(timeSec * 6.5) * swayAmt;
      const swayY = (Math.abs(Math.cos(timeSec * 6.5)) * swayAmt * 0.7 + Math.sin(timeSec * 1.9) * 0.0025 * swayMult);

      // Reload tilt + magazine drop/insert animation (reloadRatio goes 1.0 -> 0.0)
      let reloadRotZ = 0;
      let reloadRotX = 0;
      let reloadDipY = 0;
      if (reloadRatio > 0) {
        const env = Math.sin(reloadRatio * Math.PI);
        reloadRotZ = 0.58 * env;
        reloadRotX = -0.35 * env;
        reloadDipY = -0.075 * env;
        if (magazine) {
          const magPull =
            reloadRatio > 0.22 && reloadRatio < 0.8
              ? Math.sin(((reloadRatio - 0.22) / 0.58) * Math.PI)
              : 0;
          magazine.position.set(0, magPull * magDropDirY, magPull * magDropDirZ);
        }
      } else if (magazine) {
        magazine.position.set(0, 0, 0);
      }

      // Animated FPS Tactical Combat Knife Slash!
      let meleeDipY = 0;
      let meleeDipRotX = 0;
      if (meleeSlashTimer > 0) {
        meleeSlashTimer = Math.max(0, meleeSlashTimer - dt);
        const p = 1 - meleeSlashTimer / MELEE_SLASH_DUR; // 0 -> 1
        const dipEnv = Math.sin(p * Math.PI);
        meleeDipY = -0.22 * dipEnv;
        meleeDipRotX = -0.55 * dipEnv;

        knifeGroup.visible = true;
        // Fast slash arc sweeping diagonally from upper-right across center to lower-left!
        // Remember fpsViewmodelAnchor has rotation.y = Math.PI, so local -X is screen-right and +X is screen-left!
        const slashT = Math.min(1, p * 1.35);
        const ease = 1 - (1 - slashT) * (1 - slashT);
        const kx = THREE.MathUtils.lerp(-0.26, 0.28, ease);
        const ky = THREE.MathUtils.lerp(0.14, -0.14, ease) + Math.sin(ease * Math.PI) * 0.05;
        const kz = THREE.MathUtils.lerp(0.16, 0.34, Math.sin(ease * Math.PI)) + 0.08;
        knifeGroup.position.set(kx, ky, kz);
        knifeGroup.rotation.set(
          THREE.MathUtils.lerp(-0.25, 0.42, ease),
          THREE.MathUtils.lerp(0.65, -0.85, ease),
          THREE.MathUtils.lerp(-0.85, 0.75, ease)
        );
      } else if (knifeGroup.visible) {
        knifeGroup.visible = false;
      }

      // Subtle tactical sprint cant when moving fast in hip-fire
      const sprintCant = !isAds && reloadRatio <= 0 && meleeSlashTimer <= 0 && moveRatio > 0.72 ? 0.22 : 0;

      weaponGroup.position.set(swayX, -swayY + reloadDipY + meleeDipY, -kickZ);
      weaponGroup.rotation.set(
        kickRotX + recoilPitch * 0.45 + reloadRotX + meleeDipRotX,
        -sprintCant * 0.65,
        reloadRotZ - sprintCant * 0.35
      );
    }
  };

  return rig;
}
