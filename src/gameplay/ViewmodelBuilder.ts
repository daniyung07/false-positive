import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { WeaponId } from '../config/weapons';

export interface SurvivorFpsAppearance {
  sleeveHex: number;
  gloveHex: number;
  cuffHex: number;
}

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
  /** Exact weapon-local coordinates of the glowing red dot / sight center */
  sightLocalPos: THREE.Vector3;
  /** Copies the world-space position of the 3D red dot / sight center into `out` (zero allocations) */
  getSightWorldPosition: (out: THREE.Vector3) => THREE.Vector3 | null;
  /** When true (Leo's Steady Breath), reduces weapon sway to 0.1x */
  steadyBreathActive: boolean;
  /** Updates FPS sleeves & tactical gloves in-place with zero extra draw calls */
  setAppearance: (sleeveColorHex: number, gloveColorHex?: number) => void;
  /** Sets Compound Bow draw/charge progress (0..1) pulling string & nocked arrow smoothly back */
  setBowCharge: (charge: number) => void;
  /** Scales firearm magazine vertically for Extended Mag buff with zero extra draw calls */
  setExtendedMagVisual?: (enabled: boolean) => void;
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
    steadyBreathActive?: boolean,
    isSprinting?: boolean
  ) => void;
}

const SURVIVOR_APPEARANCE_PRESETS: Record<string, SurvivorFpsAppearance> = {
  // Dr. Talia "Doc" Lin: Crisp white bio-hazmat suit sleeves + darker matte-teal surgical nitrile gloves!
  talia: { sleeveHex: 0xe6edf2, gloveHex: 0x1a686e, cuffHex: 0x243b55 },
  // Sgt. Marcus "Zero" Cole: Tactical dark navy/olive SWAT sleeves + charcoal tactical gloves
  marcus: { sleeveHex: 0x2a3946, gloveHex: 0x252a30, cuffHex: 0x4b5743 },
  // Elena "Sentry" Vance: Dark distressed leather/CBRN sleeves + dark slate breacher gloves
  elena: { sleeveHex: 0x2b2320, gloveHex: 0x383430, cuffHex: 0xc99622 },
  // Leo "Ghost" Volkov: Stealth matte black sleeves + stealth carbon-grey gloves
  leo: { sleeveHex: 0x1a1e24, gloveHex: 0x2c3138, cuffHex: 0x415262 },
  // Jax "Rhino" Okafor: Urban-camo graphite EOD sleeves + heavy Kevlar gloves w/ safety-orange cuff
  jax: { sleeveHex: 0x4b525c, gloveHex: 0x35312c, cuffHex: 0xd96b27 }
};

export function getSurvivorFpsAppearance(
  survivorId: string,
  fallbackSleeveHex = 0x2d332d
): SurvivorFpsAppearance {
  const preset = SURVIVOR_APPEARANCE_PRESETS[survivorId];
  if (preset) return preset;
  return {
    sleeveHex: fallbackSleeveHex,
    gloveHex: 0x2d3238,
    cuffHex: 0x22262c
  };
}

const _xfMat = new THREE.Matrix4();
const _xfPos = new THREE.Vector3();
const _xfQuat = new THREE.Quaternion();
const _xfEuler = new THREE.Euler();
const _xfScale = new THREE.Vector3(1, 1, 1);
const _xfColor = new THREE.Color();
const _tmpSleeveColor = new THREE.Color();
const _tmpGloveColor = new THREE.Color();
const _tmpCuffColor = new THREE.Color();
const _tmpHsl = { h: 0, s: 0, l: 0 };
const _whiteColor = new THREE.Color(0xffffff);

type HandPartRole = 0 | 1 | 2; // 0 = glove, 1 = cuff, 2 = sleeve

interface TaggedHandPart {
  geom: THREE.BufferGeometry;
  role: HandPartRole;
  shade?: number;
}

function xf(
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
  const g = geom.index ? geom.toNonIndexed() : geom;
  if (g !== geom) geom.dispose();
  _xfPos.set(px, py, pz);
  _xfEuler.set(rx, ry, rz);
  _xfQuat.setFromEuler(_xfEuler);
  _xfScale.set(sx, sy, sz);
  _xfMat.compose(_xfPos, _xfQuat, _xfScale);
  g.applyMatrix4(_xfMat);

  if (!g.getAttribute('normal')) {
    g.computeVertexNormals();
  }
  if (!g.getAttribute('uv')) {
    const count = g.getAttribute('position').count;
    g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(count * 2), 2));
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

function mergeTaggedHands(parts: TaggedHandPart[]): {
  geometry: THREE.BufferGeometry;
  roles: Uint8Array;
  shades: Float32Array;
} {
  let totalVerts = 0;
  for (let i = 0; i < parts.length; i++) {
    totalVerts += parts[i].geom.getAttribute('position').count;
  }
  const roles = new Uint8Array(totalVerts);
  const shades = new Float32Array(totalVerts);
  const geoms: THREE.BufferGeometry[] = [];
  let cursor = 0;
  for (let i = 0; i < parts.length; i++) {
    const g = parts[i].geom;
    const count = g.getAttribute('position').count;
    roles.fill(parts[i].role, cursor, cursor + count);
    shades.fill(parts[i].shade ?? 1.0, cursor, cursor + count);
    cursor += count;
    geoms.push(g);
  }
  const geometry = mergeAndDispose(geoms);
  return { geometry, roles, shades };
}

function paintHandRoles(
  geometry: THREE.BufferGeometry,
  roles: Uint8Array,
  shades: Float32Array,
  sleeveHex: number,
  gloveHex: number,
  cuffHex: number
): void {
  const colorAttr = geometry.getAttribute('color') as THREE.BufferAttribute | undefined;
  if (!colorAttr) return;

  _tmpSleeveColor.setHex(sleeveHex);
  // Subtle brightness lift on very dark sleeves so woven fabric reads clearly in night arenas,
  // while keeping Dr. Talia's crisp white bio-hazmat coat pure without washing out!
  if (_tmpSleeveColor.r + _tmpSleeveColor.g + _tmpSleeveColor.b < 1.2) {
    _tmpSleeveColor.lerp(_whiteColor, 0.08);
  }
  _tmpGloveColor.setHex(gloveHex);
  // Tone down overly bright/saturated nitrile glove hues (e.g. Talia's 0x1fa6a8 linear s=0.93, l=0.20) into realistic dark matte surgical nitrile
  _tmpGloveColor.getHSL(_tmpHsl);
  if (_tmpHsl.s > 0.45 && _tmpHsl.l > 0.08) {
    _tmpGloveColor.setHSL(_tmpHsl.h, Math.min(_tmpHsl.s, 0.58), Math.min(_tmpHsl.l, 0.072));
  }
  _tmpCuffColor.setHex(cuffHex);

  const arr = colorAttr.array as Float32Array;
  for (let i = 0; i < roles.length; i++) {
    const o = i * 3;
    const role = roles[i];
    const s = shades[i] ?? 1.0;
    if (role === 0) {
      arr[o] = _tmpGloveColor.r * s;
      arr[o + 1] = _tmpGloveColor.g * s;
      arr[o + 2] = _tmpGloveColor.b * s;
    } else if (role === 1) {
      arr[o] = _tmpCuffColor.r * s;
      arr[o + 1] = _tmpCuffColor.g * s;
      arr[o + 2] = _tmpCuffColor.b * s;
    } else {
      arr[o] = _tmpSleeveColor.r * s;
      arr[o + 1] = _tmpSleeveColor.g * s;
      arr[o + 2] = _tmpSleeveColor.b * s;
    }
  }
  colorAttr.needsUpdate = true;
}

function createStarFlashTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, 128, 128);

  const rad = ctx.createRadialGradient(64, 64, 2, 64, 64, 58);
  rad.addColorStop(0.0, 'rgba(255,255,245,1.0)');
  rad.addColorStop(0.22, 'rgba(255,220,115,0.92)');
  rad.addColorStop(0.55, 'rgba(255,120,30,0.42)');
  rad.addColorStop(1.0, 'rgba(255,60,10,0.0)');
  ctx.fillStyle = rad;
  ctx.fillRect(0, 0, 128, 128);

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

  // Subtle sapphire optical anti-reflective lens sheen baked directly into reticle quad (0 extra glass DC!)
  const sheen = ctx.createLinearGradient(0, 0, 128, 128);
  sheen.addColorStop(0.0, 'rgba(46, 152, 198, 0.14)');
  sheen.addColorStop(0.5, 'rgba(22, 86, 118, 0.04)');
  sheen.addColorStop(1.0, 'rgba(46, 152, 198, 0.12)');
  ctx.fillStyle = sheen;
  ctx.fillRect(4, 4, 120, 120);

  // Crisp glowing EOTech EXPS3 68-MOA holographic ring + 4 cardinal ticks + 1-MOA center dot
  ctx.shadowColor = '#ff2222';
  ctx.shadowBlur = 9;
  ctx.strokeStyle = 'rgba(255, 56, 46, 0.96)';
  ctx.lineWidth = 2.8;
  ctx.beginPath();
  ctx.arc(64, 64, 26, 0, Math.PI * 2);
  ctx.stroke();

  ctx.lineWidth = 2.8;
  for (const [x1, y1, x2, y2] of [
    [64, 28, 64, 39],
    [64, 89, 64, 100],
    [28, 64, 39, 64],
    [89, 64, 100, 64]
  ]) {
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }

  ctx.fillStyle = '#ff6b5c';
  ctx.beginPath();
  ctx.arc(64, 64, 3.6, 0, Math.PI * 2);
  ctx.fill();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createMicroRedDotTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, 128, 128);

  // Subtle ruby/sapphire coated open micro-reflex glass sheen
  const sheen = ctx.createRadialGradient(64, 64, 8, 64, 64, 60);
  sheen.addColorStop(0.0, 'rgba(40, 125, 165, 0.04)');
  sheen.addColorStop(0.8, 'rgba(54, 148, 195, 0.12)');
  sheen.addColorStop(1.0, 'rgba(54, 148, 195, 0.0)');
  ctx.fillStyle = sheen;
  ctx.fillRect(6, 6, 116, 116);

  // Razor-sharp floating micro red-dot + subtle outer halo
  ctx.shadowColor = '#ff2820';
  ctx.shadowBlur = 12;
  ctx.fillStyle = 'rgba(255, 62, 52, 0.98)';
  ctx.beginPath();
  ctx.arc(64, 64, 5.2, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = '#ffd2c4';
  ctx.beginPath();
  ctx.arc(64, 64, 2.2, 0, Math.PI * 2);
  ctx.fill();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createSniperMilDotTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, 256, 256);

  // Circular lens tint
  ctx.save();
  ctx.beginPath();
  ctx.arc(128, 128, 118, 0, Math.PI * 2);
  ctx.clip();

  const sheen = ctx.createRadialGradient(128, 128, 16, 128, 128, 118);
  sheen.addColorStop(0.0, 'rgba(35, 115, 150, 0.03)');
  sheen.addColorStop(0.82, 'rgba(20, 60, 88, 0.12)');
  sheen.addColorStop(1.0, 'rgba(10, 24, 34, 0.35)');
  ctx.fillStyle = sheen;
  ctx.fillRect(0, 0, 256, 256);

  // Fine illuminated tactical mil-dot crosshairs
  ctx.strokeStyle = 'rgba(255, 72, 62, 0.92)';
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  ctx.moveTo(16, 128);
  ctx.lineTo(116, 128);
  ctx.moveTo(140, 128);
  ctx.lineTo(240, 128);
  ctx.moveTo(128, 16);
  ctx.lineTo(128, 116);
  ctx.moveTo(128, 140);
  ctx.lineTo(128, 240);
  ctx.stroke();

  // Mil-dot stadia ticks
  for (const d of [-66, -44, -22, 22, 44, 66]) {
    ctx.fillStyle = 'rgba(255, 92, 82, 0.95)';
    ctx.beginPath();
    ctx.arc(128 + d, 128, 2.4, 0, Math.PI * 2);
    ctx.arc(128, 128 + d, 2.4, 0, Math.PI * 2);
    ctx.fill();
  }

  // Hot center aiming dot
  ctx.shadowColor = '#ff2820';
  ctx.shadowBlur = 8;
  ctx.fillStyle = '#ff6b5c';
  ctx.beginPath();
  ctx.arc(128, 128, 3.2, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createWeaponTexture(mode: 'gunmetal' | 'polymer'): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = mode === 'gunmetal' ? '#d8dde4' : '#d8dce0';
  ctx.fillRect(0, 0, 256, 256);

  let seed = mode === 'gunmetal' ? 137 : 521;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  if (mode === 'gunmetal') {
    // Rich brushed anodized metal streaks, subtle CNC bevel lines & authentic edge wear
    for (let y = 0; y < 256; y += 2) {
      const v = Math.floor(192 + rand() * 44);
      ctx.fillStyle = `rgb(${v},${v + 2},${v + 5})`;
      ctx.fillRect(0, y, 256, 2);
    }
    ctx.strokeStyle = 'rgba(255,255,255,0.22)';
    ctx.lineWidth = 1;
    for (let i = 0; i < 42; i++) {
      const y = rand() * 256;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(256, y);
      ctx.stroke();
    }
    // Subtle dark parkerized pitting & seam lines
    ctx.fillStyle = 'rgba(20,24,28,0.12)';
    for (let i = 0; i < 180; i++) {
      ctx.fillRect(rand() * 256, rand() * 256, 1 + rand() * 3, 1 + rand() * 2);
    }
  } else {
    // Crisp woven ripstop tactical fabric & stippled nitrile/glove grip grain
    for (let y = 0; y < 256; y += 4) {
      for (let x = 0; x < 256; x += 4) {
        const checker = ((x >> 2) + (y >> 2)) & 1;
        const v = Math.floor((checker ? 204 : 188) + rand() * 28);
        ctx.fillStyle = `rgb(${v},${v + 1},${v + 2})`;
        ctx.fillRect(x, y, 4, 4);
      }
    }
    // Subtle ripstop crosshatch weave lines
    ctx.strokeStyle = 'rgba(255,255,255,0.10)';
    ctx.lineWidth = 1;
    for (let i = 0; i < 256; i += 16) {
      ctx.beginPath();
      ctx.moveTo(i, 0);
      ctx.lineTo(i, 256);
      ctx.moveTo(0, i);
      ctx.lineTo(256, i);
      ctx.stroke();
    }
  }

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(3, 3);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

let cachedFlashTex: THREE.CanvasTexture | null = null;
let cachedHoloTex: THREE.CanvasTexture | null = null;
let cachedMicroDotTex: THREE.CanvasTexture | null = null;
let cachedMilDotTex: THREE.CanvasTexture | null = null;
let cachedGunmetalTex: THREE.CanvasTexture | null = null;
let cachedPolymerTex: THREE.CanvasTexture | null = null;

/**
 * Builds a draw-call-budgeted AAA First-Person Weapon Viewmodel (`<= 5 DC` steady-state across ALL 7 weapons!):
 * - `m4a1`: Open EOTech EXPS3 holographic sight window (zero barrel/post occlusion), curved mag + bolt.
 * - `benelli_m4`: Low-profile open rear ghost-ring + bright glowing red fiber-optic front bead (receiver cleanly below sightline!).
 * - `compound_bow`: Tomb Raider / Crysis 3 canted (17° upper-left -> lower-right) left-offset skeletonized riser,
 *   slim open circular sight ring dead-center with 3 glowing fiber-optic pins (green/amber/red), split carbon limbs,
 *   brass cams, animated bowstring & carbon hunting arrow!
 * - `glock17_sup`: Sleek matte-black suppressed slide + 3-dot glowing green tritium suppressor-height iron sights!
 * - `mp5a3`: Compact curved-mag SMG with ultra-slim open micro reflex red-dot optic!
 * - `vector_45`: Iconic angled Super-V KRISS Vector .45 ACP with low-bore shroud, extended angled stick mag & open micro red-dot!
 * - `remington_700`: Open hollow tubular sniper scope with crisp illuminated mil-dot reticle!
 * - Dynamic survivor-matched sleeves & gloves (`setAppearance`) + connected diagonal combat knife slash!
 */
export function buildDetailedFpsViewmodel(
  weaponId: WeaponId,
  sleeveColorHex = 0x2d332d,
  gloveColorHex = 0x2a2f36
): FpsWeaponRig {
  if (!cachedFlashTex) cachedFlashTex = createStarFlashTexture();
  if (!cachedHoloTex) cachedHoloTex = createHoloReticleTexture();
  if (!cachedMicroDotTex) cachedMicroDotTex = createMicroRedDotTexture();
  if (!cachedMilDotTex) cachedMilDotTex = createSniperMilDotTexture();
  if (!cachedGunmetalTex) cachedGunmetalTex = createWeaponTexture('gunmetal');
  if (!cachedPolymerTex) cachedPolymerTex = createWeaponTexture('polymer');

  const root = new THREE.Group();
  root.name = `fps_viewmodel_${weaponId}`;

  // Weapon pivot group (dips cleanly out of view during FPS Melee Knife Slash!)
  const weaponGroup = new THREE.Group();
  weaponGroup.name = 'weapon_body';
  root.add(weaponGroup);

  // Vertex-colored realistic tactical PBR palette (multiplied over bright neutral micro-grain textures)
  const STEEL = 0x5c6672;
  const DARK_STEEL = 0x2c323a;
  const MATTE_BLACK = 0x21252b;
  const POLYMER = 0x32373f;
  const FDE = weaponId === 'benelli_m4' ? 0x5b626b : weaponId === 'mp5a3' ? 0x474f58 : 0x9c8666;
  const OD_CHASSIS = 0x4f5a46;
  const SHELL_RED = 0x9e2520;
  const BRASS = 0xc9a04c;
  const PEQ_LED = 0x42ff82;
  const KNIFE_BLADE = 0x3b424c;
  const KNIFE_EDGE = 0xdce6f0;
  const CARBON = 0x262a31;
  const FLETCH_CYAN = 0x38d8ff;

  // 2 opaque PBR materials total (1 weapon, 1 survivor hands/sleeves!)
  const weaponMat = new THREE.MeshStandardMaterial({
    map: cachedGunmetalTex,
    color: 0xffffff,
    vertexColors: true,
    roughness: 0.56,
    metalness: 0.48
  });
  const handsMat = new THREE.MeshStandardMaterial({
    map: cachedPolymerTex,
    color: 0xffffff,
    vertexColors: true,
    roughness: 0.88,
    metalness: 0.04
  });

  const staticWeaponParts: THREE.BufferGeometry[] = [];
  const staticHandsParts: TaggedHandPart[] = [];

  const pushHand = (
    geom: THREE.BufferGeometry,
    px: number,
    py: number,
    pz: number,
    rx: number,
    ry: number,
    rz: number,
    role: HandPartRole,
    sx = 1,
    sy = 1,
    sz = 1,
    shade = 1.0
  ) => {
    staticHandsParts.push({
      geom: xf(geom, px, py, pz, rx, ry, rz, 0xffffff, sx, sy, sz),
      role,
      shade
    });
  };

  let muzzleZ = 0.62;
  let muzzleY = 0.022;
  let opticY = 0.094;
  let opticZ = 0.015;
  let sightLocalX = 0;
  let sightLocalY = 0.094;
  let sightLocalZ = 0.015;
  let sightAnchorParent: THREE.Object3D = weaponGroup;
  let sightAnchorLocalX = 0;
  let sightAnchorLocalY = 0.094;
  let sightAnchorLocalZ = 0.015;
  let adsZ = -0.23;
  let hipX = 0.21;
  let hipY = -0.2;
  let hipZ = -0.44;

  let magazine: THREE.Object3D | null = null;
  let slideOrBolt: THREE.Object3D | null = null;
  let reticleMesh: THREE.Mesh | null = null;
  let slideBaseZ = 0.02;
  let slideKickDir = -1;
  let magDropDirY = -0.22;
  let magDropDirZ = -0.02;

  // Compound Bow animated draw references
  let bowStringLine: THREE.Line | null = null;
  let bowArrowMesh: THREE.Mesh | null = null;
  // Exact arrow rest / nock vector for Compound Bow
  const bowNockBaseX = 0.044;
  const bowNockBaseY = 0.024;
  const bowNockBaseZ = -0.068;
  const bowArrowDir = new THREE.Vector3(-0.04, 0.025, 1).normalize();

  if (weaponId === 'm4a1') {
    // =========================================================================
    // M4A1 SOPMOD CARBINE — Open EOTech EXPS3 Holographic Sight + Curved STANAG
    // =========================================================================
    opticY = 0.094;
    opticZ = 0.015;
    sightLocalX = 0;
    sightLocalY = opticY;
    sightLocalZ = opticZ;
    sightAnchorParent = weaponGroup;
    sightAnchorLocalX = sightLocalX;
    sightAnchorLocalY = sightLocalY;
    sightAnchorLocalZ = sightLocalZ;
    // Magnified 34° FPP optic distance: D=0.320m -> EOTech frames crisply at ~18.4%-20.4% screen height!
    adsZ = -0.305;
    hipX = 0.21;
    hipY = -0.2;
    hipZ = -0.45;
    muzzleZ = 0.67;
    muzzleY = 0.018;

    staticWeaponParts.push(
      // Forged upper/lower receiver, bevelled magwell, buffer tube, forward assist, brass deflector
      xf(new THREE.BoxGeometry(0.044, 0.066, 0.27), 0, 0.008, -0.01, 0, 0, 0, STEEL),
      xf(new THREE.BoxGeometry(0.04, 0.024, 0.092), 0, -0.036, 0.06, 0, 0, 0, DARK_STEEL),
      xf(new THREE.CylinderGeometry(0.015, 0.015, 0.22, 10), 0, 0.014, -0.23, Math.PI / 2, 0, 0, STEEL),
      xf(new THREE.BoxGeometry(0.014, 0.018, 0.042), -0.027, 0.018, -0.055, 0, 0, 0, DARK_STEEL),
      // Free-float barrel, gas tube, 3-prong compensator, FOLDED low-profile front sight (stays strictly below y=0.055!)
      xf(new THREE.CylinderGeometry(0.0115, 0.0125, 0.44, 12), 0, 0.018, 0.34, Math.PI / 2, 0, 0, DARK_STEEL),
      xf(new THREE.CylinderGeometry(0.0038, 0.0038, 0.25, 6), 0, 0.033, 0.25, Math.PI / 2, 0, 0, STEEL),
      xf(new THREE.CylinderGeometry(0.019, 0.017, 0.14, 12), 0, 0.018, 0.58, Math.PI / 2, 0, 0, MATTE_BLACK),
      xf(new THREE.BoxGeometry(0.018, 0.009, 0.032), 0, 0.049, 0.39, 0, 0, 0, DARK_STEEL),
      // Vented quad-rail handguard, ergonomic grip, angled foregrip, SOPMOD crane stock, side PEQ-15 w/ LED
      xf(new THREE.BoxGeometry(0.046, 0.05, 0.28), 0, 0.016, 0.26, 0, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.03, 0.112, 0.046), 0, -0.072, -0.09, -0.28, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.026, 0.082, 0.032), 0, -0.052, 0.26, 0.16, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.042, 0.106, 0.19), 0, -0.008, -0.32, 0, 0, 0, POLYMER),
      // Side-mounted PEQ-15 on right rail (-wx = screen right, zero obstruction of optic!)
      xf(new THREE.BoxGeometry(0.024, 0.022, 0.086), -0.034, 0.022, 0.3, 0, 0, 0, FDE),
      xf(new THREE.BoxGeometry(0.006, 0.006, 0.006), -0.034, 0.031, 0.26, 0, 0, 0, PEQ_LED),
      // FDE rail guards & cheek riser
      xf(new THREE.BoxGeometry(0.052, 0.018, 0.22), 0, 0.014, 0.26, 0, 0, 0, FDE),
      xf(new THREE.BoxGeometry(0.046, 0.026, 0.12), 0, 0.022, -0.28, 0, 0, 0, FDE),
      xf(new THREE.BoxGeometry(0.032, 0.016, 0.046), 0, -0.015, 0.26, 0, 0, 0, FDE)
    );
    // Low-profile Picatinny rail teeth
    for (let rz = -0.1; rz <= 0.36; rz += 0.026) {
      staticWeaponParts.push(xf(new THREE.BoxGeometry(0.022, 0.006, 0.012), 0, 0.044, rz, 0, 0, 0, DARK_STEEL));
    }

    // Sleek open EOTech EXPS3 Holographic Sight Hood (100% symmetric ±0.0161m window around exact (0, opticY, opticZ))
    const hw = 0.042;
    const hh = 0.036;
    const hd = 0.056;
    const wall = 0.0038;
    const innerHalfH = hh * 0.5 - wall * 0.5; // 0.0161m exact top/bottom aperture symmetry
    staticWeaponParts.push(
      // Base battery/QD riser (top flush at opticY - 0.0161, seated cleanly onto rail y=0.044!)
      xf(new THREE.BoxGeometry(hw + 0.006, 0.02, hd + 0.014), 0, opticY - innerHalfH - 0.01, opticZ + 0.006, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.BoxGeometry(0.028, 0.014, hd + 0.004), 0, 0.051, opticZ + 0.004, 0, 0, 0, DARK_STEEL),
      // Slim left & right hood walls + protective top arch
      xf(new THREE.BoxGeometry(wall, hh, hd), -hw * 0.5, opticY, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.BoxGeometry(wall, hh, hd), hw * 0.5, opticY, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.BoxGeometry(hw + wall, wall, hd), 0, opticY + hh * 0.5, opticZ, 0, 0, 0, MATTE_BLACK),
      // Forward hood reinforcement lip
      xf(new THREE.BoxGeometry(hw + 0.008, 0.005, 0.012), 0, opticY + hh * 0.5 + 0.002, opticZ + hd * 0.42, 0, 0, 0, DARK_STEEL)
    );

    const holoMat = new THREE.MeshBasicMaterial({
      map: cachedHoloTex,
      transparent: true,
      opacity: 0.96,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide
    });
    reticleMesh = new THREE.Mesh(new THREE.PlaneGeometry(hw * 0.88, innerHalfH * 1.94), holoMat);
    reticleMesh.position.set(0, opticY, opticZ);
    reticleMesh.rotation.y = Math.PI;
    reticleMesh.castShadow = false;
    reticleMesh.receiveShadow = false;
    weaponGroup.add(reticleMesh);

    const magGeom = mergeAndDispose([
      xf(new THREE.BoxGeometry(0.03, 0.11, 0.062), 0, -0.09, 0.062, 0.1, 0, 0, FDE),
      xf(new THREE.BoxGeometry(0.03, 0.088, 0.062), 0, -0.176, 0.082, 0.28, 0, 0, FDE),
      xf(new THREE.BoxGeometry(0.034, 0.012, 0.066), 0, -0.222, 0.095, 0.28, 0, 0, MATTE_BLACK)
    ]);
    magazine = new THREE.Mesh(magGeom, weaponMat);
    magazine.castShadow = false;
    magazine.receiveShadow = false;
    magDropDirY = -0.24;
    magDropDirZ = 0.025;
    weaponGroup.add(magazine);

    slideBaseZ = 0.02;
    slideOrBolt = new THREE.Mesh(xf(new THREE.BoxGeometry(0.01, 0.019, 0.072), 0, 0, 0, 0, 0, 0, STEEL), weaponMat);
    slideOrBolt.position.set(-0.023, 0.018, slideBaseZ);
    slideOrBolt.castShadow = false;
    slideOrBolt.receiveShadow = false;
    weaponGroup.add(slideOrBolt);

    // Sculpted gloved hands (right trigger hand + left C-clamp support hand wrapping forend!) + full survivor sleeves
    // Remember: -wx = screen right, +wx = screen left
    pushHand(new THREE.BoxGeometry(0.044, 0.064, 0.058), -0.006, -0.076, -0.096, -0.26, 0, 0, 0);
    pushHand(new THREE.BoxGeometry(0.052, 0.052, 0.068), 0.014, -0.044, 0.25, 0.12, -0.2, 0, 0);
    // Support thumb resting high on left rail edge (visible in hip-fire & lower-left ADS!)
    pushHand(new THREE.CylinderGeometry(0.012, 0.012, 0.048, 8), 0.029, 0.01, 0.24, Math.PI * 0.48, 0, -0.22, 0);
    // Wrist cuffs
    pushHand(new THREE.CylinderGeometry(0.028, 0.03, 0.036, 10), -0.048, -0.138, -0.165, Math.PI * 0.44, 0, 0.36, 1);
    pushHand(new THREE.CylinderGeometry(0.029, 0.031, 0.038, 10), 0.072, -0.132, 0.145, Math.PI * 0.44, 0, -0.58, 1);
    // Full extended forearm sleeves (extend cleanly past viewport edge!)
    pushHand(new THREE.CylinderGeometry(0.029, 0.039, 0.36, 10), -0.115, -0.255, -0.275, Math.PI * 0.44, 0, 0.36, 2);
    pushHand(new THREE.CylinderGeometry(0.03, 0.04, 0.38, 10), 0.175, -0.255, 0.01, Math.PI * 0.44, 0, -0.58, 2);
  } else if (weaponId === 'benelli_m4') {
    // =========================================================================
    // BENELLI M4 SUPER 90 — Low-Profile Ghost-Ring Rear + Glowing Red Fiber-Optic Bead!
    // (Zero holo box! Receiver cleanly below sightline; 100% open target picture!)
    // =========================================================================
    opticY = 0.06;
    opticZ = -0.055;
    sightLocalX = 0;
    sightLocalY = opticY;
    sightLocalZ = 0.616; // Glowing red fiber-optic front bead (coaxial with rear ghost-ring at (0, opticY, -0.055))
    sightAnchorParent = weaponGroup;
    sightAnchorLocalX = sightLocalX;
    sightAnchorLocalY = sightLocalY;
    sightAnchorLocalZ = sightLocalZ;
    adsZ = -0.26;
    hipX = 0.21;
    hipY = -0.2;
    hipZ = -0.46;
    muzzleZ = 0.7;
    muzzleY = 0.02;

    staticWeaponParts.push(
      // Sleek matte-parkerized receiver (top at y = 0.034 — cleanly 2.6cm BELOW ghost-ring center!)
      xf(new THREE.BoxGeometry(0.044, 0.064, 0.26), 0, 0.002, 0.0, 0, 0, 0, STEEL),
      // 14" heavy barrel + stand-off breacher muzzle choke
      xf(new THREE.CylinderGeometry(0.0145, 0.0155, 0.58, 12), 0, 0.02, 0.39, Math.PI / 2, 0, 0, DARK_STEEL),
      xf(new THREE.CylinderGeometry(0.018, 0.017, 0.052, 12), 0, 0.02, 0.69, Math.PI / 2, 0, 0, MATTE_BLACK),
      // Under-barrel tubular magazine + barrel clamp
      xf(new THREE.CylinderGeometry(0.013, 0.013, 0.52, 10), 0, -0.012, 0.36, Math.PI / 2, 0, 0, DARK_STEEL),
      xf(new THREE.BoxGeometry(0.03, 0.044, 0.022), 0, 0.004, 0.52, 0, 0, 0, MATTE_BLACK),
      // Ribbed polymer forend, pistol grip, M1014 stock
      xf(new THREE.BoxGeometry(0.048, 0.05, 0.24), 0, -0.014, 0.26, 0, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.052, 0.016, 0.18), 0, -0.012, 0.26, 0, 0, 0, FDE),
      xf(new THREE.BoxGeometry(0.032, 0.106, 0.046), 0, -0.068, -0.11, -0.3, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.042, 0.096, 0.28), 0, -0.02, -0.27, 0.05, 0, 0, POLYMER),
      // Low-profile rear ghost-ring mount + protective ears + SLIM OPEN CIRCULAR GHOST-RING at (0, opticY, -0.055)!
      xf(new THREE.BoxGeometry(0.03, 0.009, 0.032), 0, 0.038, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.BoxGeometry(0.0032, 0.024, 0.018), -0.0145, 0.054, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.BoxGeometry(0.0032, 0.024, 0.018), 0.0145, 0.054, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.TorusGeometry(0.0105, 0.0017, 8, 22), 0, opticY, opticZ, 0, 0, 0, MATTE_BLACK),
      // Slim front sight tower + low protective wings at muzzle (y=0.053, bead sits cleanly at y=opticY=0.060!)
      xf(new THREE.BoxGeometry(0.012, 0.014, 0.024), 0, 0.039, 0.62, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.BoxGeometry(0.0036, 0.014, 0.012), 0, 0.051, 0.62, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.BoxGeometry(0.0026, 0.02, 0.016), -0.0105, 0.052, 0.62, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.BoxGeometry(0.0026, 0.02, 0.016), 0.0105, 0.052, 0.62, 0, 0, 0, MATTE_BLACK)
    );
    // Low-profile receiver Picatinny rail teeth (stay cleanly at y=0.038)
    for (let rz = -0.025; rz <= 0.1; rz += 0.024) {
      staticWeaponParts.push(xf(new THREE.BoxGeometry(0.022, 0.005, 0.011), 0, 0.037, rz, 0, 0, 0, MATTE_BLACK));
    }
    // 4 crimson shotgun shells + brass rims mounted cleanly HIGH on left receiver saddle (+wx = screen left, NEVER poking behind bottom HUD!)
    staticWeaponParts.push(xf(new THREE.BoxGeometry(0.008, 0.036, 0.11), 0.024, 0.004, 0.015, 0, 0, 0, MATTE_BLACK));
    for (let s = 0; s < 4; s++) {
      const sz = -0.024 + s * 0.025;
      staticWeaponParts.push(
        xf(new THREE.CylinderGeometry(0.0068, 0.0068, 0.034, 8), 0.029, 0.003, sz, 0, 0, 0, SHELL_RED),
        xf(new THREE.CylinderGeometry(0.0072, 0.0072, 0.009, 8), 0.029, 0.023, sz, 0, 0, 0, BRASS)
      );
    }

    // Crisp bright glowing RED fiber-optic front bead aligned dead-center at (0, opticY, 0.616) — 1 DC!
    const beadGeom = mergeAndDispose([
      xf(new THREE.SphereGeometry(0.003, 10, 8), 0, opticY, 0.616, 0, 0, 0, 0xff3b30),
      xf(new THREE.CylinderGeometry(0.002, 0.002, 0.016, 8), 0, opticY, 0.624, Math.PI / 2, 0, 0, 0xff5a4a)
    ]);
    const beadMat = new THREE.MeshBasicMaterial({ vertexColors: true });
    const frontBeadMesh = new THREE.Mesh(beadGeom, beadMat);
    frontBeadMesh.castShadow = false;
    frontBeadMesh.receiveShadow = false;
    weaponGroup.add(frontBeadMesh);

    slideBaseZ = 0.04;
    slideOrBolt = new THREE.Mesh(xf(new THREE.BoxGeometry(0.011, 0.02, 0.075), 0, 0, 0, 0, 0, 0, 0x9aa4b0), weaponMat);
    slideOrBolt.position.set(-0.023, 0.012, slideBaseZ);
    slideOrBolt.castShadow = false;
    slideOrBolt.receiveShadow = false;
    weaponGroup.add(slideOrBolt);

    // Gloved shotgun hands + full extended sleeves
    pushHand(new THREE.BoxGeometry(0.046, 0.064, 0.06), -0.006, -0.072, -0.115, -0.26, 0, 0, 0);
    pushHand(new THREE.BoxGeometry(0.054, 0.052, 0.072), 0.014, -0.032, 0.26, 0.1, -0.18, 0, 0);
    pushHand(new THREE.CylinderGeometry(0.012, 0.012, 0.046, 8), 0.028, 0.004, 0.25, Math.PI * 0.48, 0, -0.2, 0);
    pushHand(new THREE.CylinderGeometry(0.028, 0.03, 0.036, 10), -0.048, -0.136, -0.18, Math.PI * 0.44, 0, 0.36, 1);
    pushHand(new THREE.CylinderGeometry(0.029, 0.031, 0.038, 10), 0.076, -0.132, 0.145, Math.PI * 0.44, 0, -0.58, 1);
    pushHand(new THREE.CylinderGeometry(0.029, 0.039, 0.36, 10), -0.115, -0.255, -0.29, Math.PI * 0.44, 0, 0.36, 2);
    pushHand(new THREE.CylinderGeometry(0.03, 0.04, 0.38, 10), 0.175, -0.255, 0.015, Math.PI * 0.44, 0, -0.58, 2);
  } else if (weaponId === 'mp5a3') {
    // =========================================================================
    // HK MP5A3 SMG — Curved 9mm Banana Magazine + Sleek Open Micro Reflex Red-Dot!
    // =========================================================================
    opticY = 0.076;
    opticZ = 0.015;
    sightLocalX = 0;
    sightLocalY = opticY;
    sightLocalZ = opticZ;
    sightAnchorParent = weaponGroup;
    sightAnchorLocalX = sightLocalX;
    sightAnchorLocalY = sightLocalY;
    sightAnchorLocalZ = sightLocalZ;
    adsZ = -0.225;
    hipX = 0.2;
    hipY = -0.19;
    hipZ = -0.42;
    muzzleZ = 0.47;
    muzzleY = 0.006;

    staticWeaponParts.push(
      // Stamped steel upper receiver + cylindrical upper cocking tube + left-side charging handle (+wx)
      xf(new THREE.BoxGeometry(0.044, 0.056, 0.27), 0, 0.006, 0.025, 0, 0, 0, STEEL),
      xf(new THREE.CylinderGeometry(0.0125, 0.0125, 0.24, 10), 0, 0.034, 0.18, Math.PI / 2, 0, 0, DARK_STEEL),
      xf(new THREE.CylinderGeometry(0.0055, 0.0055, 0.042, 8), 0.024, 0.04, 0.23, 0, 0, -0.78, MATTE_BLACK),
      // Barrel + tri-lug suppressor mount + low circular front sight hood (strictly below optic line!)
      xf(new THREE.CylinderGeometry(0.012, 0.012, 0.22, 10), 0, 0.006, 0.32, Math.PI / 2, 0, 0, DARK_STEEL),
      xf(new THREE.CylinderGeometry(0.0175, 0.0175, 0.1, 10), 0, 0.006, 0.41, Math.PI / 2, 0, 0, MATTE_BLACK),
      xf(new THREE.TorusGeometry(0.011, 0.0024, 8, 14), 0, 0.046, 0.33, 0, 0, 0, MATTE_BLACK),
      // Sloped tropical triangular polymer forend + SEF grip + collapsible A3 dual wire stock
      xf(new THREE.BoxGeometry(0.048, 0.048, 0.18), 0, -0.008, 0.22, -0.06, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.03, 0.102, 0.044), 0, -0.066, -0.062, -0.26, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.046, 0.056, 0.04), 0, 0.006, -0.12, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.CylinderGeometry(0.005, 0.005, 0.18, 6), -0.022, 0.01, -0.21, Math.PI / 2, 0, 0, STEEL),
      xf(new THREE.CylinderGeometry(0.005, 0.005, 0.18, 6), 0.022, 0.01, -0.21, Math.PI / 2, 0, 0, STEEL),
      xf(new THREE.BoxGeometry(0.04, 0.094, 0.03), 0, -0.008, -0.3, 0, 0, 0, POLYMER),
      // Sleek open MICRO REFLEX RED-DOT OPTIC (100% symmetric ±0.0125m inner window centered on (0, opticY, opticZ)!)
      xf(new THREE.BoxGeometry(0.03, 0.012, 0.042), 0, 0.051, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.BoxGeometry(0.034, 0.006, 0.036), 0, opticY - 0.0155, opticZ, 0, 0, 0, DARK_STEEL),
      xf(new THREE.BoxGeometry(0.0028, 0.0278, 0.022), -0.017, opticY, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.BoxGeometry(0.0028, 0.0278, 0.022), 0.017, opticY, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.BoxGeometry(0.036, 0.0028, 0.022), 0, opticY + 0.0139, opticZ, 0, 0, 0, MATTE_BLACK)
    );

    const microDotMat = new THREE.MeshBasicMaterial({
      map: cachedMicroDotTex,
      transparent: true,
      opacity: 0.98,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide
    });
    reticleMesh = new THREE.Mesh(new THREE.PlaneGeometry(0.03, 0.024), microDotMat);
    reticleMesh.position.set(0, opticY, opticZ);
    reticleMesh.rotation.y = Math.PI;
    reticleMesh.castShadow = false;
    reticleMesh.receiveShadow = false;
    weaponGroup.add(reticleMesh);

    // Iconic 2-segment curved 9mm MP5 banana magazine!
    const magGeom = mergeAndDispose([
      xf(new THREE.BoxGeometry(0.024, 0.095, 0.038), 0, -0.068, 0.088, 0.16, 0, 0, DARK_STEEL),
      xf(new THREE.BoxGeometry(0.023, 0.095, 0.036), 0, -0.15, 0.114, 0.36, 0, 0, DARK_STEEL),
      xf(new THREE.BoxGeometry(0.027, 0.01, 0.04), 0, -0.194, 0.132, 0.36, 0, 0, MATTE_BLACK)
    ]);
    magazine = new THREE.Mesh(magGeom, weaponMat);
    magazine.castShadow = false;
    magazine.receiveShadow = false;
    magDropDirY = -0.22;
    magDropDirZ = 0.055;
    weaponGroup.add(magazine);

    slideBaseZ = 0.04;
    slideOrBolt = new THREE.Mesh(xf(new THREE.BoxGeometry(0.009, 0.018, 0.055), 0, 0, 0, 0, 0, 0, STEEL), weaponMat);
    slideOrBolt.position.set(-0.022, 0.01, slideBaseZ);
    slideOrBolt.castShadow = false;
    slideOrBolt.receiveShadow = false;
    weaponGroup.add(slideOrBolt);

    pushHand(new THREE.BoxGeometry(0.045, 0.062, 0.058), -0.006, -0.07, -0.065, -0.24, 0, 0, 0);
    pushHand(new THREE.BoxGeometry(0.05, 0.05, 0.064), 0.012, -0.028, 0.21, 0.12, -0.2, 0, 0);
    pushHand(new THREE.CylinderGeometry(0.011, 0.011, 0.044, 8), 0.026, 0.006, 0.21, Math.PI * 0.48, 0, -0.22, 0);
    pushHand(new THREE.CylinderGeometry(0.027, 0.029, 0.036, 10), -0.044, -0.132, -0.145, Math.PI * 0.44, 0, 0.36, 1);
    pushHand(new THREE.CylinderGeometry(0.028, 0.03, 0.036, 10), 0.064, -0.105, 0.115, Math.PI * 0.42, 0, -0.54, 1);
    pushHand(new THREE.CylinderGeometry(0.029, 0.039, 0.36, 10), -0.11, -0.245, -0.255, Math.PI * 0.44, 0, 0.36, 2);
    pushHand(new THREE.CylinderGeometry(0.03, 0.04, 0.36, 10), 0.16, -0.225, -0.02, Math.PI * 0.42, 0, -0.54, 2);
  } else if (weaponId === 'vector_45') {
    // =========================================================================
    // KRISS VECTOR .45 ACP — Iconic Angled Super-V Recoil Housing, Low-Bore Shroud,
    // Extended Forward-Angled .45 Stick Mag & Dead-Center Open Micro-Reflex Red-Dot!
    // =========================================================================
    opticY = 0.078;
    opticZ = 0.018;
    sightLocalX = 0;
    sightLocalY = opticY;
    sightLocalZ = opticZ;
    sightAnchorParent = weaponGroup;
    sightAnchorLocalX = sightLocalX;
    sightAnchorLocalY = sightLocalY;
    sightAnchorLocalZ = sightLocalZ;
    adsZ = -0.225;
    hipX = 0.2;
    hipY = -0.19;
    hipZ = -0.41;
    muzzleZ = 0.39;
    muzzleY = -0.022;

    const VECTOR_ACCENT = 0xa99678; // Crisp two-tone Alpine-FDE tactical Super-V housing panels

    staticWeaponParts.push(
      // Tall monolithic Vector upper receiver + continuous top Picatinny rail spine
      xf(new THREE.BoxGeometry(0.044, 0.046, 0.28), 0, 0.018, 0.03, 0, 0, 0, STEEL),
      xf(new THREE.BoxGeometry(0.022, 0.006, 0.27), 0, 0.043, 0.035, 0, 0, 0, DARK_STEEL),
      // Iconic deep angled vertical Super-V lower receiver housing / recoil counterweight block ahead of trigger!
      xf(new THREE.BoxGeometry(0.042, 0.098, 0.112), 0, -0.044, 0.114, 0.15, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.038, 0.064, 0.056), 0, -0.028, 0.174, 0.08, 0, 0, DARK_STEEL),
      // Two-tone Alpine-FDE Super-V side cheek grip panels + selector housing (instantly recognizable Vector silhouette!)
      xf(new THREE.BoxGeometry(0.046, 0.042, 0.086), 0, -0.032, 0.114, 0.15, 0, 0, VECTOR_ACCENT),
      xf(new THREE.BoxGeometry(0.047, 0.014, 0.135), 0, 0.022, 0.095, 0, 0, 0, VECTOR_ACCENT),
      // Angled flared magwell collar at base of Super-V lower
      xf(new THREE.BoxGeometry(0.038, 0.024, 0.054), 0, -0.092, 0.105, 0.22, 0, 0, MATTE_BLACK),
      // Integrated top-forward weapon light module tucked cleanly below upper rail (zero optic occlusion!)
      xf(new THREE.CylinderGeometry(0.0095, 0.0095, 0.082, 10), 0, 0.014, 0.205, Math.PI / 2, 0, 0, DARK_STEEL),
      // Low-bore short .45 ACP barrel + iconic rectangular CRB/Osprey-style shroud-suppressor
      xf(new THREE.CylinderGeometry(0.011, 0.0115, 0.11, 10), 0, -0.022, 0.235, Math.PI / 2, 0, 0, DARK_STEEL),
      xf(new THREE.BoxGeometry(0.03, 0.036, 0.135), 0, -0.024, 0.305, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.CylinderGeometry(0.0085, 0.0085, 0.016, 10), 0, -0.022, 0.376, Math.PI / 2, 0, 0, STEEL),
      // Left-side (+wx) folding charging handle + folded low-profile micro front backup sight (strictly below optic!)
      xf(new THREE.BoxGeometry(0.016, 0.014, 0.034), 0.028, 0.02, 0.125, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.BoxGeometry(0.018, 0.006, 0.022), 0, 0.049, 0.155, 0, 0, 0, MATTE_BLACK),
      // High-mounted rear pistol grip + long trigger guard bridging into Super-V lower + trigger blade
      xf(new THREE.BoxGeometry(0.03, 0.102, 0.044), 0, -0.052, -0.062, -0.26, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.014, 0.006, 0.086), 0, -0.042, 0.014, 0, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.005, 0.018, 0.005), 0, -0.026, -0.008, 0.26, 0, 0, MATTE_BLACK),
      // Compact KRISS folding side-hinge skeletal stock
      xf(new THREE.BoxGeometry(0.044, 0.046, 0.032), 0, 0.014, -0.122, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.BoxGeometry(0.018, 0.016, 0.165), 0, 0.024, -0.205, 0, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.014, 0.012, 0.165), 0, -0.014, -0.205, 0.14, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.036, 0.092, 0.026), 0, 0.002, -0.292, 0, 0, 0, MATTE_BLACK),
      // Crisp Open Low-Profile MICRO-REFLEX RED-DOT OPTIC (100% symmetric ±0.013m inner window centered DEAD-ON (0, opticY, opticZ)!)
      xf(new THREE.BoxGeometry(0.03, 0.01, 0.044), 0, 0.053, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.BoxGeometry(0.036, 0.006, 0.036), 0, opticY - 0.016, opticZ, 0, 0, 0, DARK_STEEL),
      xf(new THREE.BoxGeometry(0.0028, 0.0288, 0.022), -0.018, opticY, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.BoxGeometry(0.0028, 0.0288, 0.022), 0.018, opticY, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.BoxGeometry(0.0388, 0.0028, 0.022), 0, opticY + 0.0144, opticZ, 0, 0, 0, MATTE_BLACK)
    );
    // Low-profile top Picatinny rail teeth (stay strictly below y=0.049)
    for (let rz = -0.08; rz <= 0.14; rz += 0.026) {
      staticWeaponParts.push(xf(new THREE.BoxGeometry(0.02, 0.004, 0.012), 0, 0.047, rz, 0, 0, 0, MATTE_BLACK));
    }

    const vectorDotMat = new THREE.MeshBasicMaterial({
      map: cachedMicroDotTex,
      transparent: true,
      opacity: 0.98,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide
    });
    reticleMesh = new THREE.Mesh(new THREE.PlaneGeometry(0.032, 0.025), vectorDotMat);
    reticleMesh.position.set(0, opticY, opticZ);
    reticleMesh.rotation.y = Math.PI;
    reticleMesh.castShadow = false;
    reticleMesh.receiveShadow = false;
    weaponGroup.add(reticleMesh);

    // Signature Forward-Angled Extended .45 ACP Stick Magazine!
    const magGeom = mergeAndDispose([
      xf(new THREE.BoxGeometry(0.022, 0.155, 0.036), 0, -0.155, 0.122, 0.22, 0, 0, DARK_STEEL),
      xf(new THREE.BoxGeometry(0.026, 0.022, 0.042), 0, -0.232, 0.14, 0.22, 0, 0, MATTE_BLACK),
      // Top brass .45 ACP cartridge visible during tactical mag swap
      xf(new THREE.CylinderGeometry(0.0052, 0.0052, 0.024, 8), 0, -0.08, 0.105, Math.PI / 2, 0, 0, BRASS)
    ]);
    magazine = new THREE.Mesh(magGeom, weaponMat);
    magazine.castShadow = false;
    magazine.receiveShadow = false;
    magDropDirY = -0.22;
    magDropDirZ = 0.055;
    weaponGroup.add(magazine);

    slideBaseZ = 0.055;
    slideOrBolt = new THREE.Mesh(xf(new THREE.BoxGeometry(0.009, 0.018, 0.052), 0, 0, 0, 0, 0, 0, STEEL), weaponMat);
    slideOrBolt.position.set(-0.023, 0.018, slideBaseZ);
    slideOrBolt.castShadow = false;
    slideOrBolt.receiveShadow = false;
    weaponGroup.add(slideOrBolt);

    // Gloved tactical Vector hands (right hand high on grip, left support hand wrapping angled Super-V magwell!) + full sleeves
    pushHand(new THREE.BoxGeometry(0.044, 0.062, 0.056), -0.006, -0.058, -0.065, -0.24, 0, 0, 0);
    pushHand(new THREE.BoxGeometry(0.05, 0.052, 0.064), 0.012, -0.042, 0.155, 0.14, -0.18, 0, 0);
    pushHand(new THREE.CylinderGeometry(0.011, 0.011, 0.044, 8), 0.027, 0.002, 0.155, Math.PI * 0.48, 0, -0.22, 0);
    pushHand(new THREE.CylinderGeometry(0.027, 0.029, 0.036, 10), -0.044, -0.122, -0.145, Math.PI * 0.44, 0, 0.36, 1);
    pushHand(new THREE.CylinderGeometry(0.028, 0.03, 0.036, 10), 0.062, -0.112, 0.075, Math.PI * 0.42, 0, -0.54, 1);
    pushHand(new THREE.CylinderGeometry(0.029, 0.039, 0.36, 10), -0.11, -0.238, -0.255, Math.PI * 0.44, 0, 0.36, 2);
    pushHand(new THREE.CylinderGeometry(0.03, 0.04, 0.36, 10), 0.158, -0.232, -0.055, Math.PI * 0.42, 0, -0.54, 2);
  } else if (weaponId === 'glock17_sup') {
    // =========================================================================
    // SUPPRESSED GLOCK-17 — 3-Dot Glowing Green Tritium Suppressor-Height Iron Sights!
    // (Zero oversized box optic, zero clipped polygons, sleek reciprocating slide!)
    // =========================================================================
    // Slide center at y=0.016 (height 0.024 -> top at y=0.028). Suppressor radius 0.0135 centered at y=0.015 (top=0.0285).
    // Suppressor-height tritium dots sit at y = 0.0385 (1.0cm cleanly ABOVE suppressor & slide!).
    opticY = 0.0385;
    opticZ = -0.032;
    sightLocalX = 0;
    sightLocalY = opticY;
    sightLocalZ = 0.1285; // Front tritium dot at rest: slideBaseZ (0.05) + 0.0785
    adsZ = -0.27;
    hipX = 0.19;
    hipY = -0.18;
    hipZ = -0.39;
    muzzleZ = 0.35;
    muzzleY = 0.015;

    staticWeaponParts.push(
      // Internal barrel/chamber block (strictly smaller than slide -> ZERO z-fighting or clipped polygons!)
      xf(new THREE.BoxGeometry(0.02, 0.018, 0.095), 0, 0.015, 0.055, 0, 0, 0, DARK_STEEL),
      // Threaded barrel collar + realistic matte-black cylindrical suppressor
      xf(new THREE.CylinderGeometry(0.0085, 0.0085, 0.024, 12), 0, 0.015, 0.15, Math.PI / 2, 0, 0, BRASS),
      xf(new THREE.CylinderGeometry(0.0135, 0.0135, 0.185, 16), 0, 0.015, 0.25, Math.PI / 2, 0, 0, MATTE_BLACK),
      xf(new THREE.CylinderGeometry(0.0145, 0.0145, 0.024, 16), 0, 0.015, 0.17, Math.PI / 2, 0, 0, DARK_STEEL),
      // Sleek matte polymer lower frame, rear beavertail tang, trigger guard, trigger blade, flared magwell & compact light
      xf(new THREE.BoxGeometry(0.027, 0.019, 0.176), 0, -0.0055, 0.048, 0, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.024, 0.011, 0.028), 0, -0.0055, -0.043, 0, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.027, 0.112, 0.044), 0, -0.064, -0.026, -0.24, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.03, 0.012, 0.048), 0, -0.117, -0.039, -0.24, 0, 0, MATTE_BLACK),
      xf(new THREE.BoxGeometry(0.012, 0.0055, 0.048), 0, -0.032, 0.022, 0, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.012, 0.022, 0.0055), 0, -0.022, 0.044, 0, 0, 0, POLYMER),
      xf(new THREE.BoxGeometry(0.005, 0.017, 0.005), 0, -0.021, 0.018, 0.28, 0, 0, MATTE_BLACK),
      xf(new THREE.CylinderGeometry(0.011, 0.011, 0.068, 12), 0, -0.024, 0.102, Math.PI / 2, 0, 0, DARK_STEEL)
    );

    // Sleek Reciprocating Chamfered & Serrated Top Slide + Suppressor-Height Rear U-Notch & Front Blade!
    slideBaseZ = 0.05;
    const slideParts: THREE.BufferGeometry[] = [
      // Main lower slide flanks (y_rel in [-0.012, +0.006] -> world y in [0.004, 0.022])
      xf(new THREE.BoxGeometry(0.027, 0.018, 0.186), 0, -0.003, 0, 0, 0, 0, STEEL),
      // Tapered upper chamfered slide shoulders (breaks blocky rear-view brick silhouette!)
      xf(new THREE.BoxGeometry(0.0235, 0.0055, 0.184), 0, 0.0082, 0, 0, 0, 0, STEEL),
      // Matte top slide flat crown
      xf(new THREE.BoxGeometry(0.0185, 0.0028, 0.182), 0, 0.0118, 0, 0, 0, 0, DARK_STEEL),
      // Recessed matte-black slide backplate cover & right-side ejection port chamber hood
      xf(new THREE.BoxGeometry(0.017, 0.0155, 0.0026), 0, -0.001, -0.0928, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.BoxGeometry(0.0022, 0.009, 0.034), -0.013, 0.004, 0.016, 0, 0, 0, DARK_STEEL),
      // Suppressor-height Rear U-Notch Iron Sight ears (wide open 10mm center notch!)
      xf(new THREE.BoxGeometry(0.0048, 0.0135, 0.012), 0.0074, 0.0195, -0.082, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.BoxGeometry(0.0048, 0.0135, 0.012), -0.0074, 0.0195, -0.082, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.BoxGeometry(0.02, 0.004, 0.012), 0, 0.0145, -0.082, 0, 0, 0, MATTE_BLACK),
      // Suppressor-height Slim Front Sight Post
      xf(new THREE.BoxGeometry(0.0034, 0.013, 0.012), 0, 0.019, 0.084, 0, 0, 0, MATTE_BLACK)
    ];
    // CNC rear & front slide cocking serrations (0 extra draw calls — merged into single slide mesh!)
    for (const sz of [-0.074, -0.067, -0.06, -0.053, -0.046, 0.046, 0.053, 0.06]) {
      slideParts.push(xf(new THREE.BoxGeometry(0.0286, 0.014, 0.0024), 0, -0.0025, sz, 0, 0, 0, DARK_STEEL));
    }
    const slideGeom = mergeAndDispose(slideParts);
    slideOrBolt = new THREE.Mesh(slideGeom, weaponMat);
    slideOrBolt.position.set(0, 0.016, slideBaseZ);
    slideOrBolt.castShadow = false;
    slideOrBolt.receiveShadow = false;
    weaponGroup.add(slideOrBolt);

    // Track exact front glowing tritium dot right on the slide!
    sightAnchorParent = slideOrBolt;
    sightAnchorLocalX = 0.0;
    sightAnchorLocalY = 0.0225;
    sightAnchorLocalZ = 0.0785;

    // 3-Dot Glowing Green Tritium Sights attached directly to slide (1 DC, reciprocates cleanly with slide!)
    // Rear dots at (x = ±0.0074, y_rel = 0.0225 -> y = 0.0385), Front center dot at (x = 0, y_rel = 0.0225 -> y = 0.0385)!
    const tritiumGeom = mergeAndDispose([
      xf(new THREE.SphereGeometry(0.00145, 8, 8), 0.0074, 0.0225, -0.0875, 0, 0, 0, 0x38ff88),
      xf(new THREE.SphereGeometry(0.00145, 8, 8), -0.0074, 0.0225, -0.0875, 0, 0, 0, 0x38ff88),
      xf(new THREE.SphereGeometry(0.00175, 8, 8), 0.0, 0.0225, 0.0785, 0, 0, 0, 0x66ffaa)
    ]);
    const tritiumMesh = new THREE.Mesh(tritiumGeom, new THREE.MeshBasicMaterial({ vertexColors: true }));
    tritiumMesh.castShadow = false;
    tritiumMesh.receiveShadow = false;
    slideOrBolt.add(tritiumMesh);

    const magGeom = mergeAndDispose([
      xf(new THREE.BoxGeometry(0.02, 0.122, 0.032), 0, -0.068, -0.028, -0.24, 0, 0, DARK_STEEL),
      xf(new THREE.BoxGeometry(0.027, 0.016, 0.042), 0, -0.128, -0.044, -0.24, 0, 0, MATTE_BLACK),
      // Top brass 9mm cartridge peeking cleanly from feed lips during tactical reload!
      xf(new THREE.CylinderGeometry(0.0044, 0.0044, 0.024, 8), 0, -0.01, -0.015, Math.PI / 2, 0, 0, BRASS)
    ]);
    magazine = new THREE.Mesh(magGeom, weaponMat);
    magazine.castShadow = false;
    magazine.receiveShadow = false;
    magDropDirY = -0.092;
    magDropDirZ = -0.022;
    weaponGroup.add(magazine);

    // Sculpted Two-Handed Thumbs-Forward Gloved Grip (rounded high-segment CapsuleGeometry palms, wrapped fingers & tucked lower-rail thumb!)
    // Right firing hand (palm heel, beavertail web, indexed trigger finger, low tucked thumb)
    pushHand(new THREE.CapsuleGeometry(0.0175, 0.038, 6, 14), -0.011, -0.064, -0.034, -0.24, 0, 0.08, 0, 0.84, 1, 1.12, 0.96);
    pushHand(new THREE.CapsuleGeometry(0.0125, 0.022, 6, 14), -0.004, -0.028, -0.041, 0.35, 0, Math.PI * 0.5, 0, 1, 1, 0.85, 0.9);
    pushHand(new THREE.CapsuleGeometry(0.0058, 0.034, 5, 12), -0.0155, -0.022, 0.018, Math.PI * 0.48, 0, 0.06, 0, 1, 1, 1, 0.94);
    pushHand(new THREE.CapsuleGeometry(0.0066, 0.022, 5, 12), 0.014, -0.036, -0.022, Math.PI * 0.44, 0, -0.14, 0, 1, 1, 1, 0.82);
    // Left support hand (contoured palm heel + 4 rounded wrapped fingers under trigger guard)
    pushHand(new THREE.CapsuleGeometry(0.017, 0.042, 6, 14), 0.0165, -0.066, -0.024, -0.22, 0, -0.1, 0, 0.76, 1, 1.12, 0.98);
    pushHand(new THREE.CapsuleGeometry(0.0066, 0.026, 5, 12), 0.001, -0.044, 0.001, 0.1, 0.08, Math.PI * 0.5, 0, 1, 1, 1, 0.86);
    pushHand(new THREE.CapsuleGeometry(0.0068, 0.027, 5, 12), 0.0, -0.059, -0.003, 0.1, 0.06, Math.PI * 0.5, 0, 1, 1, 1, 0.82);
    pushHand(new THREE.CapsuleGeometry(0.0064, 0.025, 5, 12), 0.0, -0.074, -0.008, 0.1, 0.04, Math.PI * 0.5, 0, 1, 1, 1, 0.78);
    pushHand(new THREE.CapsuleGeometry(0.0058, 0.022, 5, 12), -0.001, -0.087, -0.013, 0.1, 0.02, Math.PI * 0.5, 0, 1, 1, 1, 0.76);
    // Left support thumb: 2 tapered rounded segments tucked cleanly LOW & FLUSH along lower polymer frame rail / trigger guard!
    pushHand(new THREE.CapsuleGeometry(0.0068, 0.024, 6, 14), 0.0175, -0.032, -0.004, Math.PI * 0.34, 0, -0.08, 0, 1, 1, 1, 0.92);
    pushHand(new THREE.CapsuleGeometry(0.0058, 0.022, 6, 14), 0.0162, -0.0195, 0.024, Math.PI * 0.52, 0, 0.05, 0, 1, 1, 1, 0.88);
    // Smooth wrist glove bridges, cuffs & full survivor forearm sleeves
    pushHand(new THREE.CylinderGeometry(0.022, 0.025, 0.042, 14), -0.032, -0.098, -0.082, Math.PI * 0.44, 0, 0.36, 0, 1, 1, 1, 0.9);
    pushHand(new THREE.CylinderGeometry(0.022, 0.025, 0.042, 14), 0.034, -0.098, -0.078, Math.PI * 0.44, 0, -0.36, 0, 1, 1, 1, 0.9);
    pushHand(new THREE.CylinderGeometry(0.026, 0.029, 0.036, 14), -0.05, -0.124, -0.114, Math.PI * 0.44, 0, 0.36, 1);
    pushHand(new THREE.CylinderGeometry(0.026, 0.029, 0.036, 14), 0.05, -0.124, -0.11, Math.PI * 0.44, 0, -0.36, 1);
    pushHand(new THREE.CylinderGeometry(0.028, 0.038, 0.36, 14), -0.116, -0.226, -0.236, Math.PI * 0.44, 0, 0.36, 2);
    pushHand(new THREE.CylinderGeometry(0.028, 0.038, 0.36, 14), 0.116, -0.226, -0.232, Math.PI * 0.44, 0, -0.36, 2);
  } else if (weaponId === 'remington_700') {
    // =========================================================================
    // REMINGTON 700 TACTICAL .308 — Open Hollow Tubular Sniper Scope + Mil-Dot!
    // =========================================================================
    opticY = 0.084;
    opticZ = -0.035;
    sightLocalX = 0;
    sightLocalY = opticY;
    sightLocalZ = opticZ;
    sightAnchorParent = weaponGroup;
    sightAnchorLocalX = sightLocalX;
    sightAnchorLocalY = sightLocalY;
    sightAnchorLocalZ = sightLocalZ;
    // Magnified 22° FPP sniper scope distance: ocular ring at D=0.445m, reticle at D=0.465m (~23-28% screen height!)
    adsZ = -0.5;
    hipX = 0.21;
    hipY = -0.2;
    hipZ = -0.45;
    muzzleZ = 0.78;
    muzzleY = 0.022;

    staticWeaponParts.push(
      // Cylindrical bolt-action receiver, heavy fluted barrel, tactical muzzle brake
      xf(new THREE.BoxGeometry(0.044, 0.054, 0.26), 0, 0.008, 0.02, 0, 0, 0, STEEL),
      xf(new THREE.CylinderGeometry(0.013, 0.015, 0.64, 12), 0, 0.022, 0.44, Math.PI / 2, 0, 0, DARK_STEEL),
      xf(new THREE.BoxGeometry(0.028, 0.022, 0.068), 0, 0.022, 0.77, 0, 0, 0, MATTE_BLACK),
      // Tactical OD chassis forend + stock + FDE cheek riser
      xf(new THREE.BoxGeometry(0.048, 0.05, 0.42), 0, -0.008, 0.24, 0, 0, 0, OD_CHASSIS),
      xf(new THREE.BoxGeometry(0.042, 0.106, 0.3), 0, -0.024, -0.24, 0, 0, 0, OD_CHASSIS),
      xf(new THREE.BoxGeometry(0.046, 0.024, 0.14), 0, 0.022, -0.22, 0, 0, 0, FDE),
      // Dual scope rings (strictly below optic bore!) + open hollow ocular & objective scope rings (100% open air inside!)
      xf(new THREE.BoxGeometry(0.024, 0.028, 0.02), 0, 0.052, -0.01, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.BoxGeometry(0.024, 0.028, 0.02), 0, 0.052, 0.14, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.TorusGeometry(0.022, 0.0032, 10, 24), 0, opticY, -0.055, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.TorusGeometry(0.022, 0.003, 10, 24), 0, opticY, 0.02, 0, 0, 0, DARK_STEEL),
      xf(new THREE.TorusGeometry(0.026, 0.0035, 10, 24), 0, opticY, 0.2, 0, 0, 0, MATTE_BLACK),
      // Elevation & windage turrets outside the hollow bore
      xf(new THREE.CylinderGeometry(0.009, 0.009, 0.014, 10), 0, opticY + 0.028, 0.04, 0, 0, 0, BRASS),
      xf(new THREE.CylinderGeometry(0.008, 0.008, 0.014, 10), -0.028, opticY, 0.04, 0, 0, Math.PI / 2, DARK_STEEL),
      // Thin exterior scope struts linking ocular & objective rings cleanly outside the viewing circle
      xf(new THREE.CylinderGeometry(0.0032, 0.0032, 0.255, 6), 0, opticY - 0.024, 0.072, Math.PI / 2, 0, 0, MATTE_BLACK),
      xf(new THREE.CylinderGeometry(0.0032, 0.0032, 0.255, 6), 0, opticY + 0.024, 0.072, Math.PI / 2, 0, 0, MATTE_BLACK),
      xf(new THREE.CylinderGeometry(0.0032, 0.0032, 0.255, 6), -0.024, opticY, 0.072, Math.PI / 2, 0, 0, MATTE_BLACK),
      xf(new THREE.CylinderGeometry(0.0032, 0.0032, 0.255, 6), 0.024, opticY, 0.072, Math.PI / 2, 0, 0, MATTE_BLACK)
    );

    const milDotMat = new THREE.MeshBasicMaterial({
      map: cachedMilDotTex,
      transparent: true,
      opacity: 0.96,
      depthWrite: false,
      side: THREE.DoubleSide
    });
    reticleMesh = new THREE.Mesh(new THREE.PlaneGeometry(0.042, 0.042), milDotMat);
    reticleMesh.position.set(0, opticY, opticZ);
    reticleMesh.rotation.y = Math.PI;
    reticleMesh.castShadow = false;
    reticleMesh.receiveShadow = false;
    weaponGroup.add(reticleMesh);

    slideBaseZ = -0.03;
    slideOrBolt = new THREE.Mesh(xf(new THREE.BoxGeometry(0.042, 0.014, 0.022), 0, 0, 0, 0, 0, 0, STEEL), weaponMat);
    slideOrBolt.position.set(-0.03, 0.02, slideBaseZ);
    slideOrBolt.castShadow = false;
    slideOrBolt.receiveShadow = false;
    weaponGroup.add(slideOrBolt);

    const magGeom = xf(new THREE.BoxGeometry(0.03, 0.082, 0.072), 0, -0.065, 0.04, 0, 0, 0, DARK_STEEL);
    magazine = new THREE.Mesh(magGeom, weaponMat);
    magazine.castShadow = false;
    magazine.receiveShadow = false;
    magDropDirY = -0.22;
    magDropDirZ = 0.01;
    weaponGroup.add(magazine);

    pushHand(new THREE.BoxGeometry(0.046, 0.062, 0.058), -0.006, -0.072, -0.1, -0.25, 0, 0, 0);
    pushHand(new THREE.BoxGeometry(0.05, 0.052, 0.064), 0.012, -0.036, 0.26, 0.1, -0.2, 0, 0);
    pushHand(new THREE.CylinderGeometry(0.028, 0.03, 0.036, 10), -0.048, -0.136, -0.17, Math.PI * 0.44, 0, 0.36, 1);
    pushHand(new THREE.CylinderGeometry(0.029, 0.031, 0.038, 10), 0.075, -0.132, 0.15, Math.PI * 0.44, 0, -0.58, 1);
    pushHand(new THREE.CylinderGeometry(0.029, 0.039, 0.36, 10), -0.115, -0.255, -0.28, Math.PI * 0.44, 0, 0.36, 2);
    pushHand(new THREE.CylinderGeometry(0.03, 0.04, 0.38, 10), 0.175, -0.25, 0.015, Math.PI * 0.44, 0, -0.58, 2);
  } else {
    // =========================================================================
    // TACTICAL COMPOUND BOW — Complete AAA Redesign (Tomb Raider / Crysis 3 / CODM)
    // - Canted cleanly at 17° (upper-left -> lower-right)!
    // - Machined skeletonized riser offset to the LEFT (`cx ≈ -0.068m` in ADS -> `+wx = +0.068m`)!
    // - Slim open circular sight ring (`r=0.022m, tube=0.0022m`) dead-center at `(0, opticY, opticZ)`
    //   mounted on a thin horizontal side bracket -> 100% OPEN TRANSPARENT AIR inside the ring!
    // - 3 symmetrically centered glowing fiber-optic pins (green top / bright red middle DEAD-CENTER / amber bottom)!
    // - Carbon arrow & steel broadhead along left arrow rest pointing cleanly toward center,
    //   with braided bowstring & arrow drawing smoothly backward when `bowCharge` rises 0 -> 1!
    // =========================================================================
    opticY = 0.056;
    opticZ = 0.075;
    sightLocalX = 0;
    sightLocalY = opticY;
    sightLocalZ = opticZ;
    sightAnchorParent = weaponGroup;
    sightAnchorLocalX = sightLocalX;
    sightAnchorLocalY = sightLocalY;
    sightAnchorLocalZ = sightLocalZ;
    // Magnified 30° FPP bow optic distance: D=0.430m -> sight ring frames at ~19.1%-21.0% screen height + zero full-draw clipping!
    adsZ = -0.355;
    hipX = 0.24;
    hipY = -0.16;
    hipZ = -0.37;
    muzzleZ = 0.58;
    muzzleY = 0.038;

    // Bow cant helper: pivots around riser center (px=+0.068 -> cx=-0.068m LEFT in ADS!) tilted -17° around Z
    // Remember +wx = screen LEFT, so rz = -17° (-0.2967 rad) shifts +Y (top limb) further LEFT (+wx)
    // and -Y (bottom limb) toward LOWER-RIGHT (-wx), creating natural upper-left -> lower-right cant!
    const CANT = -0.2967; // -17 degrees
    const cosC = Math.cos(CANT);
    const sinC = Math.sin(CANT);
    const pivotX = 0.068;
    const pivotY = opticY - 0.035; // 0.021
    const pivotZ = 0.038;

    const bowPart = (
      geom: THREE.BufferGeometry,
      bx: number,
      by: number,
      bz: number,
      rx: number,
      ry: number,
      rz: number,
      colorHex: number
    ): THREE.BufferGeometry => {
      const wx = pivotX + bx * cosC - by * sinC;
      const wy = pivotY + bx * sinC + by * cosC;
      const wz = pivotZ + bz;
      return xf(geom, wx, wy, wz, rx, ry, rz + CANT, colorHex);
    };

    const camToWorld = (bx: number, by: number, bz: number): [number, number, number] => [
      pivotX + bx * cosC - by * sinC,
      pivotY + bx * sinC + by * cosC,
      pivotZ + bz
    ];

    const upperCamPos = camToWorld(0, 0.43, -0.105);
    const lowerCamPos = camToWorld(0, -0.43, -0.105);

    staticWeaponParts.push(
      // Skeletonized machined aluminum riser with TRUE OPEN SIGHT-WINDOW CUTOUT (offset far left at bx=+0.022!)
      // Ergonomic rubberized grip below sight window + machined lower riser shelf bridging grip to C-cutout
      bowPart(new THREE.BoxGeometry(0.024, 0.13, 0.038), 0.0, -0.075, -0.002, 0, 0, 0, POLYMER),
      bowPart(new THREE.BoxGeometry(0.034, 0.022, 0.036), 0.011, -0.014, 0.003, 0, 0, 0, STEEL),
      // Curved C-cutout bridge around sight window (keeps cx <= -0.082m so sight window is 100% open!)
      bowPart(new THREE.BoxGeometry(0.018, 0.145, 0.032), 0.022, 0.048, 0.006, 0, 0, 0, STEEL),
      // CNC dovetail sight clamp & drop-away rest mounting collar bolted flush onto canted riser bridge
      bowPart(new THREE.BoxGeometry(0.024, 0.018, 0.024), 0.019, 0.043, 0.007, 0, 0, 0, MATTE_BLACK),
      bowPart(new THREE.BoxGeometry(0.022, 0.015, 0.018), 0.019, 0.013, 0.007, 0, 0, 0, DARK_STEEL),
      // Upper & lower riser connector struts
      bowPart(new THREE.BoxGeometry(0.022, 0.11, 0.034), 0.006, 0.155, 0.008, 0.12, 0, 0.18, STEEL),
      bowPart(new THREE.BoxGeometry(0.022, 0.11, 0.034), 0.0, -0.175, 0.006, -0.12, 0, 0, STEEL),
      // Machined limb pockets
      bowPart(new THREE.BoxGeometry(0.03, 0.052, 0.042), 0.0, 0.21, -0.004, -0.25, 0, 0, DARK_STEEL),
      bowPart(new THREE.BoxGeometry(0.03, 0.052, 0.042), 0.0, -0.22, -0.004, 0.25, 0, 0, DARK_STEEL),
      // Dual split swept matte-carbon upper & lower limbs!
      bowPart(new THREE.BoxGeometry(0.008, 0.27, 0.026), -0.011, 0.32, -0.055, -0.44, 0, 0, CARBON),
      bowPart(new THREE.BoxGeometry(0.008, 0.27, 0.026), 0.011, 0.32, -0.055, -0.44, 0, 0, CARBON),
      bowPart(new THREE.BoxGeometry(0.008, 0.27, 0.026), -0.011, -0.325, -0.055, 0.44, 0, 0, CARBON),
      bowPart(new THREE.BoxGeometry(0.008, 0.27, 0.026), 0.011, -0.325, -0.055, 0.44, 0, 0, CARBON),
      // Twin machined anodized brass eccentric cams at limb tips
      bowPart(new THREE.CylinderGeometry(0.046, 0.046, 0.016, 16), 0, 0.43, -0.105, 0, 0, Math.PI / 2, BRASS),
      bowPart(new THREE.CylinderGeometry(0.046, 0.046, 0.016, 16), 0, -0.43, -0.105, 0, 0, Math.PI / 2, BRASS),
      // Twin power cables behind riser (completely clear of sight ring!)
      bowPart(new THREE.CylinderGeometry(0.0018, 0.0018, 0.84, 6), 0.014, 0, -0.072, 0, 0, 0, DARK_STEEL),
      bowPart(new THREE.CylinderGeometry(0.0018, 0.0018, 0.84, 6), 0.02, 0, -0.068, 0, 0, 0, DARK_STEEL),
      // Forward carbon vibration stabilizer rod + knurled brass end-damper (well below center!)
      bowPart(new THREE.CylinderGeometry(0.009, 0.01, 0.2, 10), 0.004, -0.145, 0.11, Math.PI / 2, 0, 0, CARBON),
      bowPart(new THREE.CylinderGeometry(0.0145, 0.0145, 0.034, 10), 0.004, -0.145, 0.215, Math.PI / 2, 0, 0, BRASS),
      // Drop-away whisker arrow rest + full 3D support arm penetrating solidly from whisker rim into canted riser bridge!
      xf(new THREE.BoxGeometry(0.056, 0.0055, 0.009), 0.0725, opticY - 0.028, 0.0498, 0, 0.228, 0, DARK_STEEL),
      xf(new THREE.TorusGeometry(0.008, 0.0016, 8, 16), 0.038, opticY - 0.028, 0.056, 0, 0, 0, MATTE_BLACK),
      // FULL 3D HORIZONTAL SIGHT BRACKET (width=0.092) bridging solidly from canted riser dovetail (x≈0.107, z=0.043) -> sight ring outer wall (x=0.0214, z=0.075)!
      xf(new THREE.BoxGeometry(0.092, 0.0058, 0.0085), 0.0645, opticY, 0.059, 0, 0.355, 0, MATTE_BLACK),
      // SLIM OPEN CIRCULAR SIGHT RING centered DEAD-ON at (0, opticY, opticZ) -> 100% OPEN TRANSPARENT AIR inside!
      xf(new THREE.TorusGeometry(0.022, 0.0022, 10, 28), 0, opticY, opticZ, 0, 0, 0, MATTE_BLACK),
      // Three razor-thin dark pin stalks symmetrically centered inside ring (+0.0068 / 0 / -0.0068)
      xf(new THREE.BoxGeometry(0.0195, 0.001, 0.0012), 0.0102, opticY + 0.0068, opticZ, 0, 0, 0, DARK_STEEL),
      xf(new THREE.BoxGeometry(0.0205, 0.0011, 0.0012), 0.0108, opticY, opticZ, 0, 0, 0, DARK_STEEL),
      xf(new THREE.BoxGeometry(0.0195, 0.001, 0.0012), 0.0102, opticY - 0.0068, opticZ, 0, 0, 0, DARK_STEEL)
    );

    // 3 Symmetrically Centered Glowing Fiber-Optic Sight Pins merged into 1 single unlit mesh (1 DC!):
    // Top green (20m), MIDDLE PRIMARY GLOWING RED at exact (0, opticY, opticZ), Bottom amber (60m)!
    const pinsGeom = mergeAndDispose([
      xf(new THREE.SphereGeometry(0.0015, 8, 8), 0, opticY + 0.0068, opticZ, 0, 0, 0, 0x38ff7a),
      xf(new THREE.SphereGeometry(0.0019, 8, 8), 0, opticY, opticZ, 0, 0, 0, 0xff3b30),
      xf(new THREE.SphereGeometry(0.0015, 8, 8), 0, opticY - 0.0068, opticZ, 0, 0, 0, 0xffbe2e)
    ]);
    const pinsMesh = new THREE.Mesh(pinsGeom, new THREE.MeshBasicMaterial({ vertexColors: true }));
    pinsMesh.castShadow = false;
    pinsMesh.receiveShadow = false;
    weaponGroup.add(pinsMesh);

    // Animated 3-vertex braided bowstring (upper cam -> nock point -> lower cam) — 1 DC!
    const strGeom = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(upperCamPos[0], upperCamPos[1], upperCamPos[2]),
      new THREE.Vector3(bowNockBaseX, bowNockBaseY, bowNockBaseZ),
      new THREE.Vector3(lowerCamPos[0], lowerCamPos[1], lowerCamPos[2])
    ]);
    const strMat = new THREE.LineBasicMaterial({ color: 0xe2e8f0, transparent: true, opacity: 0.92 });
    bowStringLine = new THREE.Line(strGeom, strMat);
    weaponGroup.add(bowStringLine);

    // Animated nocked carbon hunting arrow + razor steel broadhead + cyan vanes (1 DC!)
    // Built along local +Z, then oriented along `bowArrowDir` from `(bowNockBaseX, bowNockBaseY, bowNockBaseZ)`
    // through the left arrow rest pointing cleanly toward the center sight target!
    const arrowYaw = Math.atan2(bowArrowDir.x, bowArrowDir.z);
    const arrowPitch = -Math.asin(bowArrowDir.y);
    const arrowLocalParts = mergeAndDispose([
      // Matte carbon shaft (0.68m long, starts at nock z=0 -> broadhead z=0.68)
      xf(new THREE.CylinderGeometry(0.0038, 0.0038, 0.68, 8), 0, 0, 0.34, Math.PI / 2, 0, 0, CARBON),
      // Machined 3-blade steel broadhead tip
      xf(new THREE.ConeGeometry(0.0095, 0.048, 3), 0, 0, 0.7, Math.PI / 2, 0, 0, KNIFE_EDGE),
      xf(new THREE.CylinderGeometry(0.0046, 0.0046, 0.022, 6), 0, 0, 0.668, Math.PI / 2, 0, 0, BRASS),
      // High-visibility cyan tactical fletching vanes near nock
      xf(new THREE.BoxGeometry(0.0018, 0.024, 0.068), 0, 0.011, 0.048, 0, 0, 0, FLETCH_CYAN),
      xf(new THREE.BoxGeometry(0.024, 0.0018, 0.068), 0, 0, 0.048, 0, 0, 0.52, FLETCH_CYAN),
      xf(new THREE.BoxGeometry(0.024, 0.0018, 0.068), 0, 0, 0.048, 0, 0, -0.52, FLETCH_CYAN),
      // Glowing nock collar
      xf(new THREE.CylinderGeometry(0.0042, 0.0042, 0.014, 6), 0, 0, 0.004, Math.PI / 2, 0, 0, FLETCH_CYAN)
    ]);
    bowArrowMesh = new THREE.Mesh(arrowLocalParts, weaponMat);
    bowArrowMesh.position.set(bowNockBaseX, bowNockBaseY, bowNockBaseZ);
    bowArrowMesh.rotation.set(arrowPitch, arrowYaw, 0);
    bowArrowMesh.castShadow = false;
    bowArrowMesh.receiveShadow = false;
    weaponGroup.add(bowArrowMesh);

    // Left gloved bow hand gripping the canted riser handle + full survivor sleeve extending cleanly down-left!
    const gripPos = camToWorld(0.0, -0.078, -0.004);
    pushHand(new THREE.BoxGeometry(0.046, 0.066, 0.056), gripPos[0], gripPos[1], gripPos[2], 0.08, 0, CANT, 0);
    pushHand(
      new THREE.CylinderGeometry(0.012, 0.012, 0.044, 8),
      gripPos[0] - 0.016,
      gripPos[1] + 0.026,
      gripPos[2] + 0.012,
      Math.PI * 0.42,
      0,
      -0.3,
      0
    );
    pushHand(
      new THREE.CylinderGeometry(0.028, 0.031, 0.038, 10),
      gripPos[0] + 0.052,
      gripPos[1] - 0.068,
      gripPos[2] - 0.072,
      Math.PI * 0.44,
      0,
      -0.46,
      1
    );
    pushHand(
      new THREE.CylinderGeometry(0.03, 0.04, 0.38, 10),
      gripPos[0] + 0.145,
      gripPos[1] - 0.195,
      gripPos[2] - 0.195,
      Math.PI * 0.44,
      0,
      -0.46,
      2
    );
  }

  if (staticWeaponParts.length) {
    const staticWeaponMesh = new THREE.Mesh(mergeAndDispose(staticWeaponParts), weaponMat);
    staticWeaponMesh.castShadow = false;
    staticWeaponMesh.receiveShadow = false;
    weaponGroup.add(staticWeaponMesh);
  }

  let staticHandsMesh: THREE.Mesh | null = null;
  let staticHandsRoles: Uint8Array | null = null;
  let staticHandsShades: Float32Array | null = null;
  if (staticHandsParts.length) {
    const mergedHands = mergeTaggedHands(staticHandsParts);
    staticHandsRoles = mergedHands.roles;
    staticHandsShades = mergedHands.shades;
    staticHandsMesh = new THREE.Mesh(mergedHands.geometry, handsMat);
    staticHandsMesh.castShadow = false;
    staticHandsMesh.receiveShadow = false;
    weaponGroup.add(staticHandsMesh);
  }

  // =========================================================================
  // CONNECTED TACTICAL COMBAT KNIFE SLASH (hidden except during 0.34s melee!)
  // Split cleanly into blade (weaponMat) + gloved hand & full 0.44m sleeve (handsMat)
  // so it NEVER floats disconnected and always wears the active survivor's gloves & sleeves!
  // =========================================================================
  const knifeGroup = new THREE.Group();
  knifeGroup.name = 'fps_melee_knife';
  knifeGroup.visible = false;

  const knifeBladeGeom = mergeAndDispose([
    // Tapered dark carbon tanto blade + bevel spine + honed gleaming silver cutting edge
    xf(new THREE.BoxGeometry(0.0048, 0.028, 0.185), 0, 0.005, 0.125, 0, 0, 0, KNIFE_BLADE),
    xf(new THREE.ConeGeometry(0.0155, 0.06, 4), 0, 0.005, 0.245, Math.PI / 2, Math.PI / 4, 0, KNIFE_BLADE),
    xf(new THREE.BoxGeometry(0.003, 0.0065, 0.185), 0, -0.011, 0.125, 0, 0, 0, KNIFE_EDGE),
    xf(new THREE.BoxGeometry(0.003, 0.006, 0.056), 0, -0.005, 0.238, -0.18, 0, 0, KNIFE_EDGE),
    // Tactical finger crossguard + contoured rubberized handle + steel pommel
    xf(new THREE.BoxGeometry(0.018, 0.054, 0.012), 0, 0.002, 0.024, 0, 0, 0, MATTE_BLACK),
    xf(new THREE.BoxGeometry(0.024, 0.032, 0.125), 0, -0.002, -0.044, 0, 0, 0, POLYMER),
    xf(new THREE.BoxGeometry(0.026, 0.034, 0.016), 0, -0.002, -0.11, 0, 0, 0, STEEL)
  ]);
  const knifeBladeMesh = new THREE.Mesh(knifeBladeGeom, weaponMat);
  knifeBladeMesh.castShadow = false;
  knifeBladeMesh.receiveShadow = false;
  knifeGroup.add(knifeBladeMesh);

  const knifeHandParts: TaggedHandPart[] = [
    // Gloved fist tightly gripping handle + wrapped thumb
    { geom: xf(new THREE.BoxGeometry(0.054, 0.06, 0.076), 0.0, -0.006, -0.048, 0, 0, 0, 0xffffff), role: 0 },
    { geom: xf(new THREE.CylinderGeometry(0.012, 0.012, 0.046, 8), 0.02, 0.022, -0.014, Math.PI * 0.45, 0, -0.2, 0xffffff), role: 0 },
    // Wrist cuff + LONG 0.44m survivor forearm sleeve anchoring smoothly past the edge of screen!
    { geom: xf(new THREE.CylinderGeometry(0.028, 0.031, 0.042, 10), -0.012, -0.026, -0.112, Math.PI * 0.46, 0, 0.14, 0xffffff), role: 1 },
    { geom: xf(new THREE.CylinderGeometry(0.031, 0.044, 0.44, 10), -0.052, -0.095, -0.325, Math.PI * 0.46, 0, 0.14, 0xffffff), role: 2 }
  ];
  const mergedKnifeArm = mergeTaggedHands(knifeHandParts);
  const knifeArmMesh = new THREE.Mesh(mergedKnifeArm.geometry, handsMat);
  knifeArmMesh.castShadow = false;
  knifeArmMesh.receiveShadow = false;
  knifeGroup.add(knifeArmMesh);
  root.add(knifeGroup);

  // Apply initial survivor sleeve/glove appearance immediately
  let curSleeveHex = sleeveColorHex;
  let curGloveHex = gloveColorHex;
  let curCuffHex = DARK_STEEL;

  const setAppearance = (nextSleeveHex: number, nextGloveHex?: number) => {
    curSleeveHex = nextSleeveHex;
    if (nextGloveHex !== undefined) {
      curGloveHex = nextGloveHex;
    }
    // Derive subtle complementary dark cuff when not explicitly overridden
    _tmpCuffColor.setHex(curSleeveHex).multiplyScalar(0.55);
    curCuffHex = _tmpCuffColor.getHex();
    if (staticHandsMesh && staticHandsRoles && staticHandsShades) {
      paintHandRoles(
        staticHandsMesh.geometry,
        staticHandsRoles,
        staticHandsShades,
        curSleeveHex,
        curGloveHex,
        curCuffHex
      );
    }
    paintHandRoles(
      knifeArmMesh.geometry,
      mergedKnifeArm.roles,
      mergedKnifeArm.shades,
      curSleeveHex,
      curGloveHex,
      curCuffHex
    );
  };
  setAppearance(sleeveColorHex, gloveColorHex);

  // Muzzle, ejection port & exact 3D red-dot / sight-center anchors
  const muzzle = new THREE.Object3D();
  muzzle.name = 'muzzle';
  muzzle.position.set(0, muzzleY, muzzleZ);
  weaponGroup.add(muzzle);

  const ejectionPort = new THREE.Object3D();
  ejectionPort.name = 'ejectionPort';
  ejectionPort.position.set(-0.036, 0.02, 0.02);
  weaponGroup.add(ejectionPort);

  const sightAnchor = new THREE.Object3D();
  sightAnchor.name = 'sight_center';
  sightAnchor.position.set(sightAnchorLocalX, sightAnchorLocalY, sightAnchorLocalZ);
  sightAnchorParent.add(sightAnchor);

  // Punchy 3D Multi-Plane Star Muzzle Flash (1 DC when visible) + Dynamic Muzzle Flash PointLight!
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
    xf(new THREE.PlaneGeometry(0.34, 0.34), 0, 0, 0),
    xf(new THREE.PlaneGeometry(0.38, 0.17), 0, 0, 0.15, 0, Math.PI / 2, 0),
    xf(new THREE.PlaneGeometry(0.38, 0.17), 0, 0, 0.15, Math.PI / 2, 0, Math.PI / 2)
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
  let adsBlend = 0;
  let currentSprintCant = 0;
  let targetBowCharge = 0;
  let currentBowCharge = 0;
  let meleeSlashTimer = 0;
  const MELEE_SLASH_DUR = 0.26;

  // EXACT sight alignment offsets derived directly from weapon-local sight center (sightLocalX === 0 on all 6 weapons):
  // With fpsViewmodelAnchor rotation (0, Math.PI, 0) & adsRot = (0, 0, 0), sight center projects to EXACT NDC (0.000, 0.000)!
  const sightLocalPos = new THREE.Vector3(sightLocalX, sightLocalY, sightLocalZ);
  const adsOffset = new THREE.Vector3(-sightLocalX, -sightLocalY, adsZ);
  const hipOffset = new THREE.Vector3(hipX, hipY, hipZ);

  const getSightWorldPosition = (out: THREE.Vector3): THREE.Vector3 | null => {
    sightAnchor.updateWorldMatrix(true, false);
    return sightAnchor.getWorldPosition(out);
  };

  const setBowCharge = (charge: number) => {
    targetBowCharge = THREE.MathUtils.clamp(charge, 0, 1);
  };

  const setExtendedMagVisual = (enabled: boolean) => {
    if (magazine && weaponId !== 'compound_bow') {
      magazine.scale.set(1, enabled ? 1.24 : 1.0, 1);
    }
  };

  const triggerMeleeSlash = () => {
    meleeSlashTimer = MELEE_SLASH_DUR;
  };

  const triggerFlash = (intensity = 1.0) => {
    flashTimer = 0.082;
    const hasFlash = weaponId !== 'compound_bow';
    muzzleFlash.visible = hasFlash;
    const sc =
      (weaponId === 'benelli_m4'
        ? 1.62
        : weaponId === 'glock17_sup'
        ? 0.42
        : weaponId === 'vector_45'
        ? 0.84
        : 1.24) *
      (0.9 + Math.random() * 0.26) *
      intensity;
    muzzleFlash.scale.setScalar(sc);
    muzzleFlash.rotation.z = Math.random() * Math.PI * 2;
    muzzleLight.intensity = hasFlash
      ? (weaponId === 'benelli_m4'
          ? 6.8
          : weaponId === 'glock17_sup'
          ? 1.0
          : weaponId === 'vector_45'
          ? 3.2
          : 4.8) * intensity
      : 0;
    kickZ = Math.min(
      0.085,
      kickZ +
        (weaponId === 'benelli_m4'
          ? 0.068
          : weaponId === 'glock17_sup'
          ? 0.028
          : weaponId === 'vector_45'
          ? 0.02
          : 0.034)
    );
    kickRotX = Math.min(
      0.18,
      kickRotX +
        (weaponId === 'benelli_m4'
          ? 0.13
          : weaponId === 'glock17_sup'
          ? 0.068
          : weaponId === 'vector_45'
          ? 0.03
          : 0.052)
    );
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
    sightLocalPos,
    getSightWorldPosition,
    steadyBreathActive: false,
    setAppearance,
    setBowCharge,
    setExtendedMagVisual,
    triggerMeleeSlash,
    triggerFlash,
    update: (
      dt: number,
      recoilPitch: number,
      reloadRatio: number,
      isAds: boolean,
      moveRatio: number,
      timeSec: number,
      steadyBreathOverride?: boolean,
      isSprinting = false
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

      // Smooth critically-damped ADS blend & recoil decay (clamped cleanly back to exact 0!)
      const adsRate = dt > 0 ? 1 - Math.exp(-16 * dt) : 1;
      adsBlend += ((isAds ? 1 : 0) - adsBlend) * adsRate;
      if (isAds && adsBlend > 0.998) adsBlend = 1;
      else if (!isAds && adsBlend < 0.002) adsBlend = 0;

      const kickZAlpha = dt > 0 ? 1 - Math.exp(-18 * dt) : 1;
      const kickRotAlpha = dt > 0 ? 1 - Math.exp(-14 * dt) : 1;
      kickZ += (0 - kickZ) * kickZAlpha;
      kickRotX += (0 - kickRotX) * kickRotAlpha;
      if (Math.abs(kickZ) < 0.00004) kickZ = 0;
      if (Math.abs(kickRotX) < 0.00004) kickRotX = 0;

      // Bolt / slide reciprocation on firing AND tactile bolt-rack at end of reload (reloadRatio 0.04..0.18)
      if (slideOrBolt) {
        let reloadRack = 0;
        if (reloadRatio > 0.04 && reloadRatio < 0.19) {
          reloadRack = Math.sin(((reloadRatio - 0.04) / 0.15) * Math.PI) * 0.048;
        }
        const fireTravel =
          kickZ * (weaponId === 'glock17_sup' ? 1.35 : weaponId === 'vector_45' ? 1.25 : 0.95);
        slideOrBolt.position.z = slideBaseZ + slideKickDir * (fireTravel + reloadRack);
      }

      // Compound Bow string pull-back & nocked arrow draw + smooth quiver-to-rest nocking reload!
      if (weaponId === 'compound_bow') {
        const effectiveTarget = reloadRatio > 0 ? 0 : targetBowCharge;
        const bowAlpha = dt > 0 ? 1 - Math.exp(-16 * dt) : 1;
        currentBowCharge += (effectiveTarget - currentBowCharge) * bowAlpha;
        const pull = currentBowCharge * 0.22;

        if (bowStringLine) {
          const strPos = bowStringLine.geometry.getAttribute('position') as THREE.BufferAttribute;
          strPos.setXYZ(
            1,
            bowNockBaseX - bowArrowDir.x * pull,
            bowNockBaseY - bowArrowDir.y * pull,
            bowNockBaseZ - bowArrowDir.z * pull
          );
          strPos.needsUpdate = true;
        }
        if (bowArrowMesh) {
          bowArrowMesh.visible = true;
          if (reloadRatio > 0) {
            // Smoothly draw a fresh carbon arrow up from lower-right quiver into arrow rest (NEVER vanishes!)
            const t = THREE.MathUtils.clamp(reloadRatio, 0, 1);
            const lift = t * t;
            bowArrowMesh.position.set(
              bowNockBaseX - lift * 0.14,
              bowNockBaseY - lift * 0.24,
              bowNockBaseZ - lift * 0.18
            );
          } else {
            bowArrowMesh.position.set(
              bowNockBaseX - bowArrowDir.x * pull,
              bowNockBaseY - bowArrowDir.y * pull,
              bowNockBaseZ - bowArrowDir.z * pull
            );
          }
        }
      }

      // Smooth tactical figure-8 sway in hip-fire; damped <=0.04x in ADS so red dot stays dead-center (|NDC| < 0.001)!
      const isSteady = Boolean(steadyBreathOverride ?? rig.steadyBreathActive);
      const swayMult = isSteady ? 0.1 : 1.0;
      const hipSwayAmt = 0.011 * (0.25 + moveRatio * 0.85) * swayMult;
      const hipSwayX = Math.sin(timeSec * 6.5) * hipSwayAmt;
      const hipSwayY =
        Math.abs(Math.cos(timeSec * 6.5)) * hipSwayAmt * 0.65 + Math.sin(timeSec * 1.9) * 0.0024 * swayMult;
      const adsSwayAmt = (moveRatio > 0.05 ? 0.0001 : 0.00003) * swayMult;
      const adsSwayX = Math.sin(timeSec * 2.1) * adsSwayAmt;
      const adsSwayY = Math.sin(timeSec * 1.65) * adsSwayAmt;
      const swayX = THREE.MathUtils.lerp(hipSwayX, adsSwayX, adsBlend);
      const swayY = THREE.MathUtils.lerp(hipSwayY, adsSwayY, adsBlend);

      // Expressive Reload Animation (tilt, drop, visible magazine eject/re-insert, bolt-tap / shell pulses)
      let reloadRotZ = 0;
      let reloadRotX = 0;
      let reloadDipY = 0;
      let reloadPushX = 0;
      if (reloadRatio > 0) {
        const env = Math.sin(reloadRatio * Math.PI);
        if (weaponId === 'benelli_m4') {
          // Shotgun tube-feed cant exposing bottom port + 3 crisp shell-insertion pulses!
          const shellPulse = reloadRatio > 0.2 && reloadRatio < 0.82
            ? Math.abs(Math.sin(((reloadRatio - 0.2) / 0.62) * Math.PI * 3)) * 0.018
            : 0;
          reloadRotZ = 0.66 * env;
          reloadRotX = 0.18 * env + shellPulse * 3.0;
          reloadDipY = -0.055 * env + shellPulse;
        } else if (weaponId === 'compound_bow') {
          // Subtle wrist roll while reaching for fresh arrow from quiver
          reloadRotZ = -0.26 * env;
          reloadRotX = -0.2 * env;
          reloadDipY = -0.06 * env;
        } else if (weaponId === 'glock17_sup') {
          // Tactical pistol workspace reload: lift & cant pistol cleanly into chest view so full mag swap stays visible!
          const seatBump =
            reloadRatio > 0.18 && reloadRatio < 0.3
              ? Math.sin(((reloadRatio - 0.18) / 0.12) * Math.PI) * 0.018
              : 0;
          reloadRotZ = 0.82 * env;
          reloadRotX = -0.22 * env + seatBump * 2.2;
          reloadDipY = 0.095 * env + seatBump;
          reloadPushX = 0.068 * env;
        } else {
          // Rifle / SMG / Sniper tactical mag-swap with crisp seat bump!
          const seatBump =
            reloadRatio > 0.18 && reloadRatio < 0.3
              ? Math.sin(((reloadRatio - 0.18) / 0.12) * Math.PI) * 0.02
              : 0;
          reloadRotZ = 0.58 * env;
          reloadRotX = -0.28 * env + seatBump * 2.5;
          reloadDipY = -0.068 * env + seatBump;
          reloadPushX = 0.03 * env;
        }

        if (magazine) {
          if (reloadRatio > 0.22 && reloadRatio < 0.82) {
            const mp = Math.sin(((reloadRatio - 0.22) / 0.6) * Math.PI);
            magazine.position.set(0, mp * magDropDirY, mp * magDropDirZ);
            magazine.rotation.set(
              -mp * (weaponId === 'glock17_sup' ? 0.14 : 0.22),
              0,
              mp * (weaponId === 'glock17_sup' ? 0.1 : 0.12)
            );
          } else {
            magazine.position.set(0, 0, 0);
            magazine.rotation.set(0, 0, 0);
          }
        }
      } else if (magazine) {
        magazine.position.set(0, 0, 0);
        magazine.rotation.set(0, 0, 0);
      }

      // Connected Animated FPS Tactical Combat Knife Slash (sweeps cleanly upper-right -> center -> lower-left!)
      let meleeDipY = 0;
      let meleeDipRotX = 0;
      if (meleeSlashTimer > 0) {
        meleeSlashTimer = Math.max(0, meleeSlashTimer - dt);
        const p = 1 - meleeSlashTimer / MELEE_SLASH_DUR; // 0 -> 1
        const dipEnv = Math.sin(p * Math.PI);
        meleeDipY = -0.34 * dipEnv;
        meleeDipRotX = -0.78 * dipEnv;

        knifeGroup.visible = true;
        // Compensate against hip/ADS anchor offset so slash sweeps identically across screen center!
        const baseX = THREE.MathUtils.lerp(hipOffset.x, adsOffset.x, adsBlend);
        const baseY = THREE.MathUtils.lerp(hipOffset.y, adsOffset.y, adsBlend);
        const baseZ = THREE.MathUtils.lerp(hipOffset.z, adsOffset.z, adsBlend);

        const slashT = Math.min(1, p * 1.25);
        const ease = 1 - Math.pow(1 - slashT, 2.2);
        // Camera-space path: upper-right (+0.34, +0.08, -0.32) -> center (0, -0.04, -0.40) -> lower-left (-0.34, -0.22, -0.31)
        const camX = THREE.MathUtils.lerp(0.34, -0.34, ease);
        const camY = THREE.MathUtils.lerp(0.08, -0.22, ease) + Math.sin(ease * Math.PI) * 0.045;
        const camZ = -0.32 - Math.sin(ease * Math.PI) * 0.095;

        // Convert camera-space target back to anchor-local coords (anchor has rotation.y = Math.PI)
        knifeGroup.position.set(baseX - camX, camY - baseY, baseZ - camZ);
        knifeGroup.rotation.set(
          THREE.MathUtils.lerp(-0.22, 0.36, ease),
          THREE.MathUtils.lerp(0.72, -0.82, ease),
          THREE.MathUtils.lerp(-0.92, 0.68, ease)
        );
      } else if (knifeGroup.visible) {
        knifeGroup.visible = false;
      }

      // Smooth tactical sprint cant when sprinting in hip-fire (zero binary pop on walk); exact adsRot = (0, 0, 0) at adsBlend === 1!
      const hipRotFactor = 1 - adsBlend;
      const targetSprintCant =
        !isAds && reloadRatio <= 0 && meleeSlashTimer <= 0 && isSprinting && moveRatio > 0.35 ? 0.22 : 0;
      const sprintCantAlpha = dt > 0 ? 1 - Math.exp(-14 * dt) : 1;
      currentSprintCant += (targetSprintCant - currentSprintCant) * sprintCantAlpha;
      if (Math.abs(currentSprintCant - targetSprintCant) < 0.0005) {
        currentSprintCant = targetSprintCant;
      }

      weaponGroup.position.set(
        swayX + reloadPushX,
        -swayY + reloadDipY + meleeDipY,
        -kickZ
      );
      weaponGroup.rotation.set(
        (kickRotX + recoilPitch * 0.42) * hipRotFactor + reloadRotX + meleeDipRotX,
        -currentSprintCant * 0.65 * hipRotFactor,
        reloadRotZ - currentSprintCant * 0.35 * hipRotFactor
      );
    }
  };

  rig.setExtendedMagVisual?.(false);
  return rig;
}
