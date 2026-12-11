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
    isSprinting?: boolean,
    syncedAdsLerp?: number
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
const _armStart = new THREE.Vector3();
const _armEnd = new THREE.Vector3();
const _armDir = new THREE.Vector3();
const _armPos = new THREE.Vector3();
const _armUp = new THREE.Vector3(0, 1, 0);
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

/**
 * Analytical 12-edge, 8-corner CNC-chamfered cuboid (44 triangles, watertight, exact outer bounds `w × h × d`).
 * Flat machined faces preserve crisp planes while 45° beveled edges catch realistic PBR metallic specular highlights!
 */
function makeChamferedBox(
  w: number,
  h: number,
  d: number,
  bevel?: number
): THREE.BufferGeometry {
  const hx = w * 0.5;
  const hy = h * 0.5;
  const hz = d * 0.5;
  const minHalf = Math.min(hx, hy, hz);
  const b = Math.min(bevel ?? minHalf * 0.22, hx * 0.44, hy * 0.44, hz * 0.44);
  if (b <= 1e-6) {
    return new THREE.BoxGeometry(w, h, d);
  }

  const ix = hx - b;
  const iy = hy - b;
  const iz = hz - b;

  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  // Consistent metric UV scale (pairs with texture repeat=3 -> ~13.5 tiles/m brushed grain!)
  const UV_SCALE = 4.5;

  const vx = (sx: number, sy: number, sz: number): [number, number, number] => [sx * hx, sy * iy, sz * iz];
  const vy = (sx: number, sy: number, sz: number): [number, number, number] => [sx * ix, sy * hy, sz * iz];
  const vz = (sx: number, sy: number, sz: number): [number, number, number] => [sx * ix, sy * iy, sz * hz];

  const pushTri = (
    a: [number, number, number],
    bPt: [number, number, number],
    c: [number, number, number],
    outX: number,
    outY: number,
    outZ: number
  ) => {
    const abx = bPt[0] - a[0];
    const aby = bPt[1] - a[1];
    const abz = bPt[2] - a[2];
    const acx = c[0] - a[0];
    const acy = c[1] - a[1];
    const acz = c[2] - a[2];
    let nx = aby * acz - abz * acy;
    let ny = abz * acx - abx * acz;
    let nz = abx * acy - aby * acx;
    const dot = nx * outX + ny * outY + nz * outZ;
    let p0 = a;
    let p1 = bPt;
    let p2 = c;
    if (dot < 0) {
      p1 = c;
      p2 = bPt;
      nx = -nx;
      ny = -ny;
      nz = -nz;
    }
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len;
    ny /= len;
    nz /= len;

    const ax = Math.abs(nx);
    const ay = Math.abs(ny);
    const az = Math.abs(nz);
    const triPts = [p0, p1, p2];
    for (let i = 0; i < 3; i++) {
      const p = triPts[i];
      positions.push(p[0], p[1], p[2]);
      normals.push(nx, ny, nz);
      if (ax >= ay && ax >= az) {
        uvs.push(p[2] * UV_SCALE, p[1] * UV_SCALE);
      } else if (ay >= ax && ay >= az) {
        uvs.push(p[0] * UV_SCALE, p[2] * UV_SCALE);
      } else {
        uvs.push(p[0] * UV_SCALE, p[1] * UV_SCALE);
      }
    }
  };

  const pushQuad = (
    a: [number, number, number],
    bPt: [number, number, number],
    c: [number, number, number],
    dPt: [number, number, number],
    outX: number,
    outY: number,
    outZ: number
  ) => {
    pushTri(a, bPt, c, outX, outY, outZ);
    pushTri(a, c, dPt, outX, outY, outZ);
  };

  // 6 flat faces
  pushQuad(vx(1, -1, 1), vx(1, -1, -1), vx(1, 1, -1), vx(1, 1, 1), 1, 0, 0);
  pushQuad(vx(-1, -1, -1), vx(-1, -1, 1), vx(-1, 1, 1), vx(-1, 1, -1), -1, 0, 0);
  pushQuad(vy(-1, 1, 1), vy(1, 1, 1), vy(1, 1, -1), vy(-1, 1, -1), 0, 1, 0);
  pushQuad(vy(-1, -1, -1), vy(1, -1, -1), vy(1, -1, 1), vy(-1, -1, 1), 0, -1, 0);
  pushQuad(vz(-1, -1, 1), vz(1, -1, 1), vz(1, 1, 1), vz(-1, 1, 1), 0, 0, 1);
  pushQuad(vz(1, -1, -1), vz(-1, -1, -1), vz(-1, 1, -1), vz(1, 1, -1), 0, 0, -1);

  // 12 chamfered edge bevels
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      pushQuad(vx(sx, sy, -1), vx(sx, sy, 1), vy(sx, sy, 1), vy(sx, sy, -1), sx, sy, 0);
    }
  }
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      pushQuad(vx(sx, -1, sz), vx(sx, 1, sz), vz(sx, 1, sz), vz(sx, -1, sz), sx, 0, sz);
    }
  }
  for (const sy of [-1, 1]) {
    for (const sz of [-1, 1]) {
      pushQuad(vy(-1, sy, sz), vy(1, sy, sz), vz(1, sy, sz), vz(-1, sy, sz), 0, sy, sz);
    }
  }

  // 8 corner bevel triangles
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      for (const sz of [-1, 1]) {
        pushTri(vx(sx, sy, sz), vy(sx, sy, sz), vz(sx, sy, sz), sx, sy, sz);
      }
    }
  }

  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  return g;
}

/**
 * Smooth-normal contoured rounded cuboid (exact bounds `w × h × d`) for ergonomic polymer grips,
 * shotgun forends, stocks, cheek welds, and anatomical gloved palms!
 */
function makeRoundedBox(
  w: number,
  h: number,
  d: number,
  radius?: number,
  segs = 4
): THREE.BufferGeometry {
  const hx = w * 0.5;
  const hy = h * 0.5;
  const hz = d * 0.5;
  const r = Math.min(radius ?? Math.min(hx, hy, hz) * 0.34, hx * 0.85, hy * 0.85, hz * 0.85);
  const geom = new THREE.BoxGeometry(w, h, d, segs, segs, segs);
  const pos = geom.getAttribute('position') as THREE.BufferAttribute;
  const nor = geom.getAttribute('normal') as THREE.BufferAttribute;

  const ix = Math.max(0, hx - r);
  const iy = Math.max(0, hy - r);
  const iz = Math.max(0, hz - r);

  // Pull intermediate grid rings cleanly toward the bevel border so flat zones stay crisp and edges round smoothly
  const remapAxis = (v: number, half: number, inner: number): number => {
    const av = Math.abs(v);
    if (av < 1e-6 || av > half - 1e-6) return v;
    const t = av / half;
    if (t < 0.75) {
      return Math.sign(v) * inner * (t / 0.5);
    }
    return Math.sign(v) * (inner + (half - inner) * ((t - 0.5) / 0.5));
  };

  for (let i = 0; i < pos.count; i++) {
    const x = remapAxis(pos.getX(i), hx, ix);
    const y = remapAxis(pos.getY(i), hy, iy);
    const z = remapAxis(pos.getZ(i), hz, iz);

    const cx = THREE.MathUtils.clamp(x, -ix, ix);
    const cy = THREE.MathUtils.clamp(y, -iy, iy);
    const cz = THREE.MathUtils.clamp(z, -iz, iz);

    const dx = x - cx;
    const dy = y - cy;
    const dz = z - cz;
    const len = Math.hypot(dx, dy, dz);
    if (len > 1e-6) {
      const inv = 1 / len;
      const nx = dx * inv;
      const ny = dy * inv;
      const nz = dz * inv;
      pos.setXYZ(i, cx + nx * r, cy + ny * r, cz + nz * r);
      nor.setXYZ(i, nx, ny, nz);
    }
  }
  pos.needsUpdate = true;
  nor.needsUpdate = true;
  return geom;
}

/**
 * Smooth revolved part (`LatheGeometry`) centered around local Y from a `[radius, y]` profile.
 * Monotonically increasing `y` produces crisp outward normals; duplicate `y` steps create machined rings/flanges!
 */
function makeLathePart(
  profile: ReadonlyArray<readonly [number, number]>,
  segments = 20
): THREE.BufferGeometry {
  const pts: THREE.Vector2[] = [];
  for (let i = 0; i < profile.length; i++) {
    pts.push(new THREE.Vector2(Math.max(0.00015, profile[i][0]), profile[i][1]));
  }
  return new THREE.LatheGeometry(pts, segments);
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

function xfQuat(
  geom: THREE.BufferGeometry,
  pos: THREE.Vector3,
  quat: THREE.Quaternion,
  colorHex?: number
): THREE.BufferGeometry {
  const g = geom.index ? geom.toNonIndexed() : geom;
  if (g !== geom) geom.dispose();
  _xfScale.set(1, 1, 1);
  _xfMat.compose(pos, quat, _xfScale);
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

/**
 * Generates a tileable 512×512 brushed anodized-aluminum / parkerized-steel / tactical polymer
 * diffuse + roughness + matching tangent-space normal map so close-up FPP firearms catch rich tactile micro-highlights!
 */
function createGunmetalPBRMaps(): {
  map: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
} {
  const S = 512;
  const height = new Float32Array(S * S);

  let seed = 13791;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  // Row-coherent directional CNC brushed metal striations + fine isotropic bead-blasted anodize micro-grain
  const rowBias = new Float32Array(S);
  for (let y = 0; y < S; y++) {
    rowBias[y] = (rand() - 0.5) * 0.34;
  }
  for (let y = 0; y < S; y++) {
    const prevBias = rowBias[(y + S - 1) & (S - 1)];
    const curBias = rowBias[y];
    const nextBias = rowBias[(y + 1) & (S - 1)];
    const smoothRow = prevBias * 0.22 + curBias * 0.56 + nextBias * 0.22;
    let streak = 0;
    for (let x = 0; x < S; x++) {
      streak = streak * 0.86 + (rand() - 0.5) * 0.24;
      const microPit = (rand() - 0.5) * 0.28;
      // Subtle machined cross-rib & anodize orange-peel texture
      const wave = Math.sin((x / S) * Math.PI * 16) * 0.03 + Math.sin((y / S) * Math.PI * 48) * 0.04;
      height[y * S + x] = THREE.MathUtils.clamp(0.5 + smoothRow + streak + microPit + wave, 0, 1);
    }
  }

  // Stamp subtle fine CNC edge-wear micro-scratches & parkerized stipple
  for (let i = 0; i < 64; i++) {
    const sy = Math.floor(rand() * S);
    const sx = Math.floor(rand() * S);
    const len = 18 + Math.floor(rand() * 88);
    const dir = rand() > 0.5 ? 1 : -1;
    const delta = (rand() > 0.35 ? 1 : -1) * (0.14 + rand() * 0.12);
    for (let k = 0; k < len; k++) {
      const px = (sx + k * dir + S) & (S - 1);
      const idx = sy * S + px;
      height[idx] = THREE.MathUtils.clamp(height[idx] + delta, 0, 1);
    }
  }

  // 1) 512×512 Diffuse Map (bright neutral range so vertexColors tint accurately without muddying!)
  const diffCanvas = document.createElement('canvas');
  diffCanvas.width = S;
  diffCanvas.height = S;
  const diffCtx = diffCanvas.getContext('2d')!;
  const diffImg = diffCtx.createImageData(S, S);
  const diffData = diffImg.data;

  // 2) 512×512 Tangent-Space Normal Map (seamless central-difference Sobel of heightfield!)
  const normCanvas = document.createElement('canvas');
  normCanvas.width = S;
  normCanvas.height = S;
  const normCtx = normCanvas.getContext('2d')!;
  const normImg = normCtx.createImageData(S, S);
  const normData = normImg.data;

  const strength = 2.6;
  for (let y = 0; y < S; y++) {
    const ym = (y + S - 1) & (S - 1);
    const yp = (y + 1) & (S - 1);
    for (let x = 0; x < S; x++) {
      const xm = (x + S - 1) & (S - 1);
      const xp = (x + 1) & (S - 1);
      const h = height[y * S + x];
      const o = (y * S + x) * 4;

      // Diffuse luminance 188..244 with subtle cool-steel micro-tint
      const lum = Math.floor(188 + h * 56);
      diffData[o] = lum;
      diffData[o + 1] = Math.min(255, lum + 2);
      diffData[o + 2] = Math.min(255, lum + 5);
      diffData[o + 3] = 255;

      // Seamless normal gradient
      const dx = (height[y * S + xp] - height[y * S + xm]) * strength;
      const dy = (height[yp * S + x] - height[ym * S + x]) * strength;
      const invLen = 1 / Math.hypot(dx, dy, 1.0);
      normData[o] = Math.floor((-dx * invLen * 0.5 + 0.5) * 255);
      normData[o + 1] = Math.floor((-dy * invLen * 0.5 + 0.5) * 255);
      normData[o + 2] = Math.floor((invLen * 0.5 + 0.5) * 255);
      normData[o + 3] = 255;
    }
  }
  diffCtx.putImageData(diffImg, 0, 0);
  normCtx.putImageData(normImg, 0, 0);

  // 3) 256×256 Roughness Map (compact VRAM; maps high brushed ridges to crisp 0.42 sheen & pits to 0.68 matte!)
  const RS = 256;
  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = RS;
  roughCanvas.height = RS;
  const roughCtx = roughCanvas.getContext('2d')!;
  const roughImg = roughCtx.createImageData(RS, RS);
  const roughData = roughImg.data;
  for (let y = 0; y < RS; y++) {
    const sy = y * 2;
    for (let x = 0; x < RS; x++) {
      const sx = x * 2;
      const hAvg =
        (height[sy * S + sx] +
          height[sy * S + sx + 1] +
          height[(sy + 1) * S + sx] +
          height[(sy + 1) * S + sx + 1]) *
        0.25;
      // High machined ridges = smoother specular (0.40); recessed micro-pits = rougher matte (0.68)
      const rVal = Math.floor(THREE.MathUtils.clamp(0.68 - hAvg * 0.28, 0.38, 0.72) * 255);
      const o = (y * RS + x) * 4;
      roughData[o] = rVal;
      roughData[o + 1] = rVal;
      roughData[o + 2] = rVal;
      roughData[o + 3] = 255;
    }
  }
  roughCtx.putImageData(roughImg, 0, 0);

  const map = new THREE.CanvasTexture(diffCanvas);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(3, 3);
  map.anisotropy = 4;
  map.colorSpace = THREE.SRGBColorSpace;

  const normalMap = new THREE.CanvasTexture(normCanvas);
  normalMap.wrapS = THREE.RepeatWrapping;
  normalMap.wrapT = THREE.RepeatWrapping;
  normalMap.repeat.set(3, 3);
  normalMap.anisotropy = 4;
  normalMap.colorSpace = THREE.NoColorSpace;

  const roughnessMap = new THREE.CanvasTexture(roughCanvas);
  roughnessMap.wrapS = THREE.RepeatWrapping;
  roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.repeat.set(3, 3);
  roughnessMap.colorSpace = THREE.NoColorSpace;

  return { map, normalMap, roughnessMap };
}

/**
 * Generates tileable 256×256 woven ballistic ripstop fabric & tactical glove stipple diffuse + micro-normal maps!
 */
function createFabricPBRMaps(): {
  map: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
} {
  const S = 256;
  const height = new Float32Array(S * S);

  let seed = 52189;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      // Twill / ripstop ballistic weave pattern + reinforced grid threads every 16px
      const cellX = (x >> 2) & 1;
      const cellY = (y >> 2) & 1;
      const localX = (x & 3) / 4;
      const localY = (y & 3) / 4;
      const warp = Math.sin(localX * Math.PI);
      const weft = Math.sin(localY * Math.PI);
      const weave = (cellX ^ cellY) ? warp * 0.52 + weft * 0.16 : weft * 0.52 + warp * 0.16;
      const ripThread = (x & 15) === 0 || (y & 15) === 0 ? 0.16 : 0;
      const grain = (rand() - 0.5) * 0.14;
      height[y * S + x] = THREE.MathUtils.clamp(0.24 + weave + ripThread + grain, 0, 1);
    }
  }

  const diffCanvas = document.createElement('canvas');
  diffCanvas.width = S;
  diffCanvas.height = S;
  const diffCtx = diffCanvas.getContext('2d')!;
  const diffImg = diffCtx.createImageData(S, S);
  const diffData = diffImg.data;

  const normCanvas = document.createElement('canvas');
  normCanvas.width = S;
  normCanvas.height = S;
  const normCtx = normCanvas.getContext('2d')!;
  const normImg = normCtx.createImageData(S, S);
  const normData = normImg.data;

  const strength = 2.8;
  for (let y = 0; y < S; y++) {
    const ym = (y + S - 1) & (S - 1);
    const yp = (y + 1) & (S - 1);
    for (let x = 0; x < S; x++) {
      const xm = (x + S - 1) & (S - 1);
      const xp = (x + 1) & (S - 1);
      const h = height[y * S + x];
      const o = (y * S + x) * 4;

      const lum = Math.floor(190 + h * 54);
      diffData[o] = lum;
      diffData[o + 1] = Math.min(255, lum + 1);
      diffData[o + 2] = Math.min(255, lum + 2);
      diffData[o + 3] = 255;

      const dx = (height[y * S + xp] - height[y * S + xm]) * strength;
      const dy = (height[yp * S + x] - height[ym * S + x]) * strength;
      const invLen = 1 / Math.hypot(dx, dy, 1.0);
      normData[o] = Math.floor((-dx * invLen * 0.5 + 0.5) * 255);
      normData[o + 1] = Math.floor((-dy * invLen * 0.5 + 0.5) * 255);
      normData[o + 2] = Math.floor((invLen * 0.5 + 0.5) * 255);
      normData[o + 3] = 255;
    }
  }
  diffCtx.putImageData(diffImg, 0, 0);
  normCtx.putImageData(normImg, 0, 0);

  const map = new THREE.CanvasTexture(diffCanvas);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(3, 3);
  map.anisotropy = 4;
  map.colorSpace = THREE.SRGBColorSpace;

  const normalMap = new THREE.CanvasTexture(normCanvas);
  normalMap.wrapS = THREE.RepeatWrapping;
  normalMap.wrapT = THREE.RepeatWrapping;
  normalMap.repeat.set(3, 3);
  normalMap.anisotropy = 4;
  normalMap.colorSpace = THREE.NoColorSpace;

  return { map, normalMap };
}

let cachedFlashTex: THREE.CanvasTexture | null = null;
let cachedHoloTex: THREE.CanvasTexture | null = null;
let cachedMicroDotTex: THREE.CanvasTexture | null = null;
let cachedMilDotTex: THREE.CanvasTexture | null = null;
let cachedGunmetalMaps: {
  map: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
} | null = null;
let cachedFabricMaps: {
  map: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
} | null = null;

/**
 * Builds a draw-call-budgeted AAA First-Person Weapon Viewmodel (`<= 5 DC` steady-state across ALL 7 weapons!):
 * - High-detail CNC-chamfered receivers, optics, handguards & smooth 18-24 segment barrels/suppressors/cams/sleeves
 * - Procedural 512×512 brushed anodized metal diffuse+roughness+normal & woven ballistic fabric micro-normal maps
 * - Sculpted tactical hands with contoured palms, armored knuckle guards, articulated fingers, pleated cuffs & contoured forearms
 * - Exact NDC `(0.000, 0.000)` ADS sight calibration across all 7 weapons!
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
  if (!cachedGunmetalMaps) cachedGunmetalMaps = createGunmetalPBRMaps();
  if (!cachedFabricMaps) cachedFabricMaps = createFabricPBRMaps();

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
  const LENS_TINT = 0x2b6e90;

  // 2 opaque PBR materials total (1 weapon, 1 survivor hands/sleeves!) -> ZERO extra draw calls!
  const weaponMat = new THREE.MeshStandardMaterial({
    map: cachedGunmetalMaps.map,
    normalMap: cachedGunmetalMaps.normalMap,
    normalScale: new THREE.Vector2(0.42, 0.42),
    roughnessMap: cachedGunmetalMaps.roughnessMap,
    color: 0xffffff,
    vertexColors: true,
    roughness: 1.0,
    metalness: 0.54
  });
  const handsMat = new THREE.MeshStandardMaterial({
    map: cachedFabricMaps.map,
    normalMap: cachedFabricMaps.normalMap,
    normalScale: new THREE.Vector2(0.55, 0.55),
    color: 0xffffff,
    vertexColors: true,
    roughness: 0.86,
    metalness: 0.05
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

  /**
   * Analytically aligned gloved wrist bridge + closed-end pleated tactical cuff + smooth 20-segment
   * tapered forearm sleeve oriented strictly along the exact unit vector `elbow -> wrist` via
   * `Quaternion.setFromUnitVectors`. Overlaps every joint by >= 1.8 cm so glove, cuff, and forearm
   * connect seamlessly with zero gaps or floating hollow tubes from any angle!
   */
  const pushAlignedArmChain = (
    wristX: number,
    wristY: number,
    wristZ: number,
    elbowX: number,
    elbowY: number,
    elbowZ: number,
    cuffR0 = 0.0275,
    cuffR1 = 0.0305,
    cuffLen = 0.048,
    sleeveR0 = 0.0295,
    sleeveR1 = 0.041,
    sleeveLen = 0.39,
    targetList: TaggedHandPart[] = staticHandsParts
  ) => {
    _armStart.set(wristX, wristY, wristZ);
    _armEnd.set(elbowX, elbowY, elbowZ);
    _armDir.subVectors(_armStart, _armEnd);
    if (_armDir.lengthSq() < 1e-8) {
      _armDir.set(0, 0, 1);
    } else {
      _armDir.normalize();
    }
    _xfQuat.setFromUnitVectors(_armUp, _armDir);

    // 1. Gloved wrist bridge (role 0 = glove): overlaps +1.6 cm into palm heel and extends -4.6 cm into cuff!
    const wristLen = 0.062;
    const wristRTop = cuffR0 * 0.86;
    const wristRBot = cuffR0 * 0.94;
    const wristGeom = new THREE.CylinderGeometry(wristRTop, wristRBot, wristLen, 18);
    _armPos.copy(_armStart).addScaledVector(_armDir, -0.015);
    targetList.push({
      geom: xfQuat(wristGeom, _armPos, _xfQuat, 0xffffff),
      role: 0,
      shade: 0.92
    });

    // 2. Watertight closed-end pleated tactical cuff (role 1 = cuff): overlaps wrist by 2.0 cm & sleeve by 2.2 cm!
    const ch = cuffLen * 0.5;
    const cuffGeom = makeLathePart(
      [
        [0.0004, -ch],
        [cuffR1 * 0.96, -ch],
        [cuffR1 * 1.05, -ch * 0.68],
        [cuffR1 * 1.03, -ch * 0.15],
        [cuffR0 * 1.06, ch * 0.2],
        [cuffR0 * 0.99, ch * 0.72],
        [cuffR0 * 0.93, ch],
        [0.0004, ch]
      ],
      20
    );
    const cuffOffset = 0.048;
    _armPos.copy(_armStart).addScaledVector(_armDir, -cuffOffset);
    targetList.push({
      geom: xfQuat(cuffGeom, _armPos, _xfQuat, 0xffffff),
      role: 1,
      shade: 0.94
    });

    // 3. Closed-end 20-segment anatomically tapered forearm sleeve (role 2 = sleeve): seated 2.2 cm inside cuff!
    const sh = sleeveLen * 0.5;
    const sleeveGeom = makeLathePart(
      [
        [0.0004, -sh],
        [sleeveR1 * 0.98, -sh],
        [sleeveR1 * 1.02, -sh * 0.65],
        [sleeveR1 * 0.97, -sh * 0.25],
        [(sleeveR0 + sleeveR1) * 0.51, sh * 0.12],
        [(sleeveR0 + sleeveR1) * 0.47, sh * 0.42],
        [sleeveR0 * 1.08, sh * 0.76],
        [sleeveR0 * 0.97, sh * 0.92],
        [sleeveR0 * 1.01, sh],
        [0.0004, sh]
      ],
      20
    );
    const sleeveCenterOffset = cuffOffset + ch - 0.022 + sh;
    _armPos.copy(_armStart).addScaledVector(_armDir, -sleeveCenterOffset);
    targetList.push({
      geom: xfQuat(sleeveGeom, _armPos, _xfQuat, 0xffffff),
      role: 2,
      shade: 1.0
    });
  };

  /**
   * Sculpted right trigger-hand gripping a rifle/shotgun/SMG pistol grip (-wx = screen right).
   * Features rounded palm heel, molded carbon knuckle guard, curled gripping fingers, indexed trigger finger & thumb!
   */
  const pushSculptedRightGripHand = (
    px: number,
    py: number,
    pz: number,
    gripPitch: number
  ) => {
    // Contoured palm wrapping right flank & backstrap of pistol grip
    pushHand(makeRoundedBox(0.036, 0.06, 0.056, 0.011, 4), px - 0.008, py, pz - 0.004, gripPitch, 0, 0.08, 0, 1, 1, 1, 0.96);
    // Molded carbon/Kevlar knuckle protector across right outer knuckles
    pushHand(makeChamferedBox(0.012, 0.044, 0.022, 0.004), px - 0.022, py + 0.004, pz + 0.014, gripPitch, 0, 0.08, 0, 1, 1, 1, 0.72);
    // Curved upper hand web against receiver tang
    pushHand(new THREE.CapsuleGeometry(0.013, 0.022, 6, 14), px + 0.001, py + 0.032, pz - 0.016, 0.32, 0, Math.PI * 0.5, 0, 1, 1, 0.88, 0.9);
    // Trigger finger reaching cleanly along right side toward trigger
    pushHand(new THREE.CapsuleGeometry(0.0062, 0.032, 5, 12), px - 0.016, py + 0.025, pz + 0.038, Math.PI * 0.46, 0, 0.06, 0, 1, 1, 1, 0.94);
    // 3 wrapped gripping fingers (middle, ring, pinky) curled cleanly around front strap
    pushHand(new THREE.CapsuleGeometry(0.007, 0.03, 5, 12), px + 0.002, py + 0.008, pz + 0.024, 0.08, 0.06, Math.PI * 0.5, 0, 1, 1, 1, 0.86);
    pushHand(new THREE.CapsuleGeometry(0.0068, 0.029, 5, 12), px + 0.002, py - 0.008, pz + 0.02, 0.08, 0.05, Math.PI * 0.5, 0, 1, 1, 1, 0.82);
    pushHand(new THREE.CapsuleGeometry(0.0062, 0.026, 5, 12), px + 0.001, py - 0.023, pz + 0.015, 0.08, 0.04, Math.PI * 0.5, 0, 1, 1, 1, 0.78);
    // Wrapped thumb resting on left selector side of grip
    pushHand(new THREE.CapsuleGeometry(0.0074, 0.026, 6, 14), px + 0.016, py + 0.022, pz + 0.005, Math.PI * 0.42, 0, -0.18, 0, 1, 1, 1, 0.88);
  };

  /**
   * Sculpted left support hand (C-clamp forend wrap, +wx = screen left) with contoured palm,
   * armored knuckle guard, 4 curled under-handguard fingers, and articulated thumb on left rail!
   */
  const pushSculptedSupportHand = (
    px: number,
    py: number,
    pz: number,
    rx: number,
    ry: number,
    thumbX: number,
    thumbY: number,
    thumbZ: number
  ) => {
    // Contoured palm cradling left/bottom of handguard
    pushHand(makeRoundedBox(0.046, 0.044, 0.066, 0.012, 4), px, py, pz, rx, ry, 0, 0, 1, 1, 1, 0.98);
    // Molded outer knuckle protector on left side of hand
    pushHand(makeChamferedBox(0.012, 0.026, 0.046, 0.004), px + 0.02, py - 0.004, pz + 0.004, rx, ry, 0, 0, 1, 1, 1, 0.74);
    // 4 curled fingers wrapping cleanly under & around the right side of the forend
    for (let fi = 0; fi < 4; fi++) {
      const fz = pz + 0.022 - fi * 0.0145;
      const rad = fi === 3 ? 0.0062 : 0.007;
      pushHand(
        new THREE.CapsuleGeometry(rad, 0.032, 5, 12),
        px - 0.015,
        py - 0.006 + fi * 0.001,
        fz,
        0,
        0,
        Math.PI * 0.46,
        0,
        1,
        1,
        1,
        0.86 - fi * 0.03
      );
    }
    // 2-segment articulated C-clamp thumb resting naturally along left rail edge (zero optic occlusion!)
    pushHand(new THREE.CapsuleGeometry(0.0085, 0.024, 6, 14), thumbX + 0.002, thumbY - 0.012, thumbZ - 0.016, Math.PI * 0.36, 0, -0.24, 0, 1, 1, 1, 0.94);
    pushHand(new THREE.CapsuleGeometry(0.0074, 0.026, 6, 14), thumbX, thumbY, thumbZ + 0.008, Math.PI * 0.48, 0, -0.18, 0, 1, 1, 1, 0.9);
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
    // M4A1 SOPMOD CARBINE — Sculpted Forged Upper/Lower, Octagonal M-LOK Rail,
    // Fluted Barrel + Multi-Port Compensator, Crane Stock & Beveled EOTech EXPS3!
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
      // Chamfered forged upper receiver + stepped lower receiver + flared beveled magwell funnel
      xf(makeChamferedBox(0.044, 0.044, 0.265, 0.0055), 0, 0.02, -0.008, 0, 0, 0, STEEL),
      xf(makeChamferedBox(0.042, 0.036, 0.23, 0.0045), 0, -0.014, -0.008, 0, 0, 0, DARK_STEEL),
      xf(makeChamferedBox(0.044, 0.028, 0.092, 0.005), 0, -0.036, 0.06, 0, 0, 0, DARK_STEEL),
      xf(makeChamferedBox(0.048, 0.009, 0.096, 0.003), 0, -0.049, 0.06, 0, 0, 0, MATTE_BLACK),
      // Angled brass shell deflector + cylindrical forward assist plunger & button (-wx = right side)
      xf(makeChamferedBox(0.015, 0.02, 0.026, 0.004), -0.026, 0.022, -0.042, 0, 0.35, 0, DARK_STEEL),
      xf(new THREE.CylinderGeometry(0.0068, 0.0075, 0.038, 18), -0.027, 0.012, -0.072, Math.PI * 0.45, 0, -0.25, STEEL),
      xf(new THREE.CylinderGeometry(0.0082, 0.0082, 0.008, 18), -0.031, 0.009, -0.09, Math.PI * 0.45, 0, -0.25, MATTE_BLACK),
      // Rear T-charging handle latch + ambidextrous safety selector & takedown pins
      xf(makeChamferedBox(0.038, 0.009, 0.016, 0.0025), 0, 0.034, -0.146, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.CylinderGeometry(0.0042, 0.0042, 0.047, 14), 0, -0.018, -0.095, 0, 0, Math.PI / 2, MATTE_BLACK),
      xf(makeChamferedBox(0.005, 0.006, 0.018, 0.0015), 0.023, -0.018, -0.092, -0.2, 0, 0, DARK_STEEL),
      // Smooth 22-seg buffer tube + ribbed castle nut & end plate
      xf(
        makeLathePart(
          [
            [0.0145, -0.11],
            [0.0155, -0.1],
            [0.0155, 0.082],
            [0.0195, 0.084],
            [0.0195, 0.098],
            [0.017, 0.1],
            [0.017, 0.11]
          ],
          22
        ),
        0,
        0.014,
        -0.23,
        Math.PI / 2,
        0,
        0,
        STEEL
      ),
      // Sculpted SOPMOD crane stock: main chamfered body + twin angled battery cheek tubes + textured rubber buttpad
      xf(makeRoundedBox(0.04, 0.104, 0.185, 0.009, 4), 0, -0.01, -0.32, 0, 0, 0, POLYMER),
      xf(new THREE.CylinderGeometry(0.0165, 0.0175, 0.175, 20), -0.022, 0.012, -0.31, Math.PI / 2, 0, 0, FDE),
      xf(new THREE.CylinderGeometry(0.0165, 0.0175, 0.175, 20), 0.022, 0.012, -0.31, Math.PI / 2, 0, 0, FDE),
      xf(makeRoundedBox(0.044, 0.114, 0.022, 0.006, 3), 0, -0.012, -0.415, 0, 0, 0, MATTE_BLACK),
      // Smooth 22-seg free-float heavy barrel + low-profile gas block + gas tube + multi-port compensator!
      xf(
        makeLathePart(
          [
            [0.014, -0.22],
            [0.0126, -0.18],
            [0.0114, 0.06],
            [0.013, 0.08],
            [0.0112, 0.18],
            [0.0125, 0.2],
            [0.0112, 0.22]
          ],
          22
        ),
        0,
        0.018,
        0.34,
        Math.PI / 2,
        0,
        0,
        DARK_STEEL
      ),
      xf(new THREE.CylinderGeometry(0.0038, 0.0038, 0.25, 14), 0, 0.033, 0.25, Math.PI / 2, 0, 0, STEEL),
      xf(makeChamferedBox(0.024, 0.034, 0.036, 0.004), 0, 0.024, 0.42, 0, 0, 0, DARK_STEEL),
      // Multi-port machined compensator / muzzle brake (22-seg stepped body + side port rings + recessed crown)
      xf(
        makeLathePart(
          [
            [0.012, -0.068],
            [0.0175, -0.062],
            [0.0175, -0.032],
            [0.0135, -0.028],
            [0.0135, -0.014],
            [0.0185, -0.01],
            [0.0185, 0.012],
            [0.014, 0.016],
            [0.014, 0.03],
            [0.0185, 0.034],
            [0.0175, 0.064],
            [0.011, 0.068],
            [0.0085, 0.056]
          ],
          22
        ),
        0,
        0.018,
        0.585,
        Math.PI / 2,
        0,
        0,
        MATTE_BLACK
      ),
      // Folded low-profile MBUS front backup sight (strictly below y=0.054 -> zero optic occlusion!)
      xf(makeChamferedBox(0.022, 0.009, 0.034, 0.0025), 0, 0.049, 0.39, 0, 0, 0, DARK_STEEL),
      // Octagonal ventilated M-LOK free-float handguard (generous 9mm chamfer catches crisp angled highlights!)
      xf(makeChamferedBox(0.047, 0.051, 0.285, 0.0105), 0, 0.016, 0.262, 0, 0, 0, POLYMER),
      // Barrel nut collar uniting upper receiver and handguard
      xf(new THREE.CylinderGeometry(0.023, 0.023, 0.024, 22), 0, 0.017, 0.118, Math.PI / 2, 0, 0, DARK_STEEL),
      // Ergonomic contoured pistol grip + beveled trigger guard + curved trigger + angled foregrip
      xf(makeRoundedBox(0.031, 0.114, 0.048, 0.009, 4), 0, -0.072, -0.09, -0.28, 0, 0, POLYMER),
      xf(makeChamferedBox(0.015, 0.007, 0.068, 0.002), 0, -0.058, -0.015, 0.04, 0, 0, DARK_STEEL),
      xf(makeChamferedBox(0.0045, 0.02, 0.006, 0.0012), 0, -0.038, -0.028, 0.28, 0, 0, STEEL),
      xf(makeRoundedBox(0.028, 0.084, 0.034, 0.007, 3), 0, -0.052, 0.26, 0.18, 0, 0, POLYMER),
      xf(makeChamferedBox(0.034, 0.016, 0.052, 0.004), 0, -0.015, 0.26, 0, 0, 0, FDE),
      // FDE M-LOK textured side rail cover panels
      xf(makeChamferedBox(0.052, 0.016, 0.22, 0.004), 0, 0.014, 0.26, 0, 0, 0, FDE),
      // Side-mounted PEQ-15 tactical laser module on right rail (-wx = screen right, zero obstruction of optic!)
      xf(makeChamferedBox(0.024, 0.022, 0.088, 0.0045), -0.035, 0.022, 0.3, 0, 0, 0, FDE),
      xf(new THREE.CylinderGeometry(0.0055, 0.0055, 0.014, 16), -0.035, 0.023, 0.346, Math.PI / 2, 0, 0, DARK_STEEL),
      xf(new THREE.CylinderGeometry(0.0042, 0.0042, 0.006, 14), -0.035, 0.033, 0.295, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.006, 0.005, 0.006, 0.001), -0.035, 0.033, 0.26, 0, 0, 0, PEQ_LED)
    );
    // Dark recessed M-LOK ventilation slots along both handguard flanks
    for (let mz = 0.16; mz <= 0.36; mz += 0.048) {
      staticWeaponParts.push(
        xf(makeChamferedBox(0.049, 0.007, 0.03, 0.0015), 0, 0.028, mz, 0, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.049, 0.007, 0.03, 0.0015), 0, 0.001, mz, 0, 0, 0, MATTE_BLACK)
      );
    }
    // Crisp beveled Picatinny top rail teeth (strictly top <= 0.047)
    for (let rz = -0.1; rz <= 0.37; rz += 0.024) {
      staticWeaponParts.push(
        xf(makeChamferedBox(0.022, 0.0055, 0.012, 0.0015), 0, 0.044, rz, 0, 0, 0, DARK_STEEL)
      );
    }

    // Beveled Open EOTech EXPS3 Holographic Sight Hood (100% symmetric ±0.0161m window around exact (0, opticY, opticZ)!)
    const hw = 0.042;
    const hh = 0.036;
    const hd = 0.056;
    const wall = 0.0038;
    const innerHalfH = hh * 0.5 - wall * 0.5; // 0.0161m exact top/bottom aperture symmetry
    staticWeaponParts.push(
      // Chamfered battery/QD riser base (top flush at opticY - 0.0161, seated cleanly onto rail y=0.044!)
      xf(makeChamferedBox(hw + 0.006, 0.02, hd + 0.014, 0.0035), 0, opticY - innerHalfH - 0.01, opticZ + 0.006, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.029, 0.014, hd + 0.004, 0.003), 0, 0.051, opticZ + 0.004, 0, 0, 0, DARK_STEEL),
      // Transverse CR123A front battery cylinder cap + knurled cap ring (18-seg!)
      xf(new THREE.CylinderGeometry(0.0082, 0.0082, hw + 0.01, 18), 0, opticY - innerHalfH - 0.01, opticZ + hd * 0.52, 0, 0, Math.PI / 2, DARK_STEEL),
      // Side tactile brightness buttons (+ / - / NV) & QD throw-lever on left rail side (+wx)
      xf(makeChamferedBox(0.004, 0.0065, 0.007, 0.001), hw * 0.5 + 0.004, opticY - innerHalfH - 0.009, opticZ - 0.012, 0, 0, 0, STEEL),
      xf(makeChamferedBox(0.004, 0.0065, 0.007, 0.001), hw * 0.5 + 0.004, opticY - innerHalfH - 0.009, opticZ - 0.002, 0, 0, 0, STEEL),
      xf(makeChamferedBox(0.005, 0.008, 0.022, 0.0015), hw * 0.5 + 0.002, 0.053, opticZ + 0.004, 0, 0, 0, STEEL),
      // Beveled left & right protective hood walls + beveled top arch (strictly outside inner aperture!)
      xf(makeChamferedBox(wall, hh, hd, 0.0012), -hw * 0.5, opticY, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(wall, hh, hd, 0.0012), hw * 0.5, opticY, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(hw + wall, wall, hd, 0.0012), 0, opticY + hh * 0.5, opticZ, 0, 0, 0, MATTE_BLACK),
      // Recessed inner lens bezel ring framing the open window + forward reinforcement lip
      xf(makeChamferedBox(hw + 0.008, 0.005, 0.012, 0.0015), 0, opticY + hh * 0.5 + 0.002, opticZ + hd * 0.42, 0, 0, 0, DARK_STEEL),
      xf(makeChamferedBox(0.002, hh - 0.004, 0.008, 0.0006), -hw * 0.5 + 0.0012, opticY, opticZ - hd * 0.36, 0, 0, 0, DARK_STEEL),
      xf(makeChamferedBox(0.002, hh - 0.004, 0.008, 0.0006), hw * 0.5 - 0.0012, opticY, opticZ - hd * 0.36, 0, 0, 0, DARK_STEEL)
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

    // Ribbed curved PMAG magazine + flared floorplate + top brass 5.56 round visible on reload!
    const magParts: THREE.BufferGeometry[] = [
      xf(makeChamferedBox(0.03, 0.11, 0.062, 0.004), 0, -0.09, 0.062, 0.1, 0, 0, FDE),
      xf(makeChamferedBox(0.03, 0.088, 0.062, 0.004), 0, -0.176, 0.082, 0.28, 0, 0, FDE),
      xf(makeChamferedBox(0.035, 0.013, 0.068, 0.003), 0, -0.222, 0.095, 0.28, 0, 0, MATTE_BLACK),
      xf(new THREE.CylinderGeometry(0.0045, 0.0045, 0.044, 14), 0, -0.036, 0.056, Math.PI / 2, 0, 0, BRASS)
    ];
    for (let ri = 0; ri < 4; ri++) {
      magParts.push(
        xf(makeChamferedBox(0.0325, 0.0055, 0.058, 0.0012), 0, -0.115 - ri * 0.022, 0.068 + ri * 0.0055, 0.22, 0, 0, DARK_STEEL)
      );
    }
    const magGeom = mergeAndDispose(magParts);
    magazine = new THREE.Mesh(magGeom, weaponMat);
    magazine.castShadow = false;
    magazine.receiveShadow = false;
    magDropDirY = -0.24;
    magDropDirZ = 0.025;
    weaponGroup.add(magazine);

    slideBaseZ = 0.02;
    slideOrBolt = new THREE.Mesh(
      xf(makeChamferedBox(0.01, 0.019, 0.072, 0.002), 0, 0, 0, 0, 0, 0, STEEL),
      weaponMat
    );
    slideOrBolt.position.set(-0.023, 0.018, slideBaseZ);
    slideOrBolt.castShadow = false;
    slideOrBolt.receiveShadow = false;
    weaponGroup.add(slideOrBolt);

    // Sculpted tactical gloved hands + analytically aligned wrist->cuff->sleeve chains (zero floating cuffs!)
    pushSculptedRightGripHand(-0.006, -0.076, -0.096, -0.26);
    pushSculptedSupportHand(0.014, -0.044, 0.25, 0.12, -0.2, 0.029, 0.008, 0.245);
    pushAlignedArmChain(-0.016, -0.096, -0.112, -0.155, -0.32, -0.35, 0.028, 0.03, 0.046, 0.029, 0.04, 0.39);
    pushAlignedArmChain(0.028, -0.056, 0.228, 0.24, -0.335, -0.08, 0.029, 0.031, 0.048, 0.03, 0.041, 0.41);
  } else if (weaponId === 'benelli_m4') {
    // =========================================================================
    // BENELLI M4 SUPER 90 — Beveled Receiver, Smooth 22-seg Heavy Barrel + Vent Rib
    // & Choke, Sculpted Ribbed Forend, 18-seg Side-Saddle Shells & Ghost-Ring Bead!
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
      // Beveled parkerized shotgun receiver (top strictly <= 0.034 — cleanly 2.6cm BELOW ghost-ring center!)
      xf(makeChamferedBox(0.044, 0.064, 0.262, 0.0065), 0, 0.002, 0.0, 0, 0, 0, STEEL),
      // Ejection port bevel rim + bolt release button (-wx = right side) + bottom shell-lifter frame
      xf(makeChamferedBox(0.004, 0.024, 0.084, 0.0012), -0.0225, 0.012, 0.04, 0, 0, 0, DARK_STEEL),
      xf(new THREE.CylinderGeometry(0.0048, 0.0048, 0.006, 16), -0.024, -0.012, 0.055, 0, 0, Math.PI / 2, MATTE_BLACK),
      // Smooth 22-seg 14" heavy barrel + stepped ported stand-off breacher muzzle choke
      xf(
        makeLathePart(
          [
            [0.0165, -0.29],
            [0.0155, -0.22],
            [0.0145, 0.26],
            [0.0152, 0.29]
          ],
          22
        ),
        0,
        0.02,
        0.39,
        Math.PI / 2,
        0,
        0,
        DARK_STEEL
      ),
      xf(
        makeLathePart(
          [
            [0.015, -0.028],
            [0.0185, -0.024],
            [0.0185, -0.004],
            [0.016, 0.0],
            [0.0188, 0.006],
            [0.0182, 0.024],
            [0.013, 0.028],
            [0.011, 0.018]
          ],
          22
        ),
        0,
        0.02,
        0.692,
        Math.PI / 2,
        0,
        0,
        MATTE_BLACK
      ),
      // Low-profile ventilated barrel rib (stays strictly <= y=0.0385, zero sight occlusion!)
      xf(makeChamferedBox(0.009, 0.0032, 0.44, 0.0008), 0, 0.0365, 0.38, 0, 0, 0, DARK_STEEL),
      // Full-length 20-seg under-barrel tubular magazine + knurled end cap + chamfered barrel clamp ring
      xf(
        makeLathePart(
          [
            [0.0132, -0.26],
            [0.0132, 0.22],
            [0.0152, 0.224],
            [0.0152, 0.252],
            [0.012, 0.26],
            [0.0002, 0.26]
          ],
          20
        ),
        0,
        -0.012,
        0.365,
        Math.PI / 2,
        0,
        0,
        DARK_STEEL
      ),
      xf(makeChamferedBox(0.032, 0.048, 0.024, 0.004), 0, 0.004, 0.52, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.CylinderGeometry(0.0045, 0.0045, 0.036, 14), 0, 0.004, 0.52, 0, 0, Math.PI / 2, STEEL),
      // Sculpted contoured ribbed polymer forend pump grip
      xf(makeRoundedBox(0.048, 0.05, 0.244, 0.011, 4), 0, -0.014, 0.26, 0, 0, 0, POLYMER),
      xf(makeRoundedBox(0.052, 0.016, 0.185, 0.005, 3), 0, -0.012, 0.26, 0, 0, 0, FDE),
      // Contoured ergonomic pistol grip + trigger guard + curved trigger + collapsible M1014 stock & cheek rest
      xf(makeRoundedBox(0.032, 0.106, 0.048, 0.009, 4), 0, -0.068, -0.11, -0.3, 0, 0, POLYMER),
      xf(makeChamferedBox(0.015, 0.007, 0.064, 0.002), 0, -0.05, -0.04, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.0045, 0.019, 0.006, 0.0012), 0, -0.034, -0.052, 0.25, 0, 0, STEEL),
      xf(new THREE.CylinderGeometry(0.014, 0.014, 0.26, 20), 0, -0.004, -0.24, Math.PI / 2, 0, 0, STEEL),
      xf(makeRoundedBox(0.042, 0.046, 0.16, 0.01, 4), 0, 0.01, -0.25, 0.04, 0, 0, POLYMER),
      xf(makeRoundedBox(0.044, 0.108, 0.085, 0.009, 4), 0, -0.024, -0.365, 0.05, 0, 0, POLYMER),
      xf(makeRoundedBox(0.046, 0.112, 0.02, 0.005, 3), 0, -0.026, -0.41, 0.05, 0, 0, MATTE_BLACK),
      // Low-profile rear ghost-ring mount + beveled protective ears + SLIM 28-SEG OPEN CIRCULAR GHOST-RING at (0, opticY, -0.055)!
      xf(makeChamferedBox(0.032, 0.009, 0.034, 0.002), 0, 0.038, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.0034, 0.024, 0.018, 0.0008), -0.0145, 0.054, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.0034, 0.024, 0.018, 0.0008), 0.0145, 0.054, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.TorusGeometry(0.0105, 0.0017, 10, 28), 0, opticY, opticZ, 0, 0, 0, MATTE_BLACK),
      // Slim front sight tower + beveled protective wings at muzzle (bead sits dead-center at y=opticY=0.060!)
      xf(makeChamferedBox(0.014, 0.014, 0.026, 0.0025), 0, 0.039, 0.62, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.0036, 0.014, 0.012, 0.0008), 0, 0.051, 0.62, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.0028, 0.02, 0.016, 0.0007), -0.0105, 0.052, 0.62, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.0028, 0.02, 0.016, 0.0007), 0.0105, 0.052, 0.62, 0, 0, 0, MATTE_BLACK)
    );
    // Forend circumferential gripping ribs
    for (let fz = 0.165; fz <= 0.355; fz += 0.026) {
      staticWeaponParts.push(
        xf(makeChamferedBox(0.051, 0.038, 0.008, 0.002), 0, -0.016, fz, 0, 0, 0, MATTE_BLACK)
      );
    }
    // Vent rib posts along top of barrel
    for (let vz = 0.18; vz <= 0.56; vz += 0.055) {
      staticWeaponParts.push(
        xf(makeChamferedBox(0.006, 0.005, 0.014, 0.001), 0, 0.034, vz, 0, 0, 0, DARK_STEEL)
      );
    }
    // Low-profile receiver Picatinny rail teeth (stay cleanly at y=0.037)
    for (let rz = -0.025; rz <= 0.1; rz += 0.024) {
      staticWeaponParts.push(
        xf(makeChamferedBox(0.022, 0.005, 0.011, 0.0012), 0, 0.037, rz, 0, 0, 0, MATTE_BLACK)
      );
    }
    // 4 smooth 18-seg crimson 12ga shotgun shells + stepped brass rims mounted cleanly HIGH on left receiver saddle (+wx)!
    staticWeaponParts.push(
      xf(makeChamferedBox(0.008, 0.036, 0.112, 0.002), 0.024, 0.004, 0.015, 0, 0, 0, MATTE_BLACK)
    );
    for (let s = 0; s < 4; s++) {
      const sz = -0.024 + s * 0.025;
      staticWeaponParts.push(
        xf(new THREE.CylinderGeometry(0.0068, 0.0068, 0.034, 18), 0.029, 0.003, sz, 0, 0, 0, SHELL_RED),
        xf(
          makeLathePart(
            [
              [0.007, -0.005],
              [0.0071, 0.003],
              [0.0078, 0.0035],
              [0.0078, 0.0052],
              [0.0022, 0.0052],
              [0.0002, 0.0052]
            ],
            18
          ),
          0.029,
          0.023,
          sz,
          0,
          0,
          0,
          BRASS
        )
      );
    }

    // Crisp bright glowing RED fiber-optic front bead aligned dead-center at (0, opticY, 0.616) — 1 DC!
    const beadGeom = mergeAndDispose([
      xf(new THREE.SphereGeometry(0.003, 16, 12), 0, opticY, 0.616, 0, 0, 0, 0xff3b30),
      xf(new THREE.CylinderGeometry(0.002, 0.002, 0.016, 16), 0, opticY, 0.624, Math.PI / 2, 0, 0, 0xff5a4a)
    ]);
    const beadMat = new THREE.MeshBasicMaterial({ vertexColors: true });
    const frontBeadMesh = new THREE.Mesh(beadGeom, beadMat);
    frontBeadMesh.castShadow = false;
    frontBeadMesh.receiveShadow = false;
    weaponGroup.add(frontBeadMesh);

    // Chamfered reciprocating bolt carrier + oversized knurled tactical charging handle
    slideBaseZ = 0.04;
    const benelliBoltGeom = mergeAndDispose([
      xf(makeChamferedBox(0.011, 0.02, 0.075, 0.0025), 0, 0, 0, 0, 0, 0, 0x9aa4b0),
      xf(new THREE.CylinderGeometry(0.0046, 0.0046, 0.024, 16), -0.012, 0.0, -0.018, 0, 0, Math.PI / 2, DARK_STEEL)
    ]);
    slideOrBolt = new THREE.Mesh(benelliBoltGeom, weaponMat);
    slideOrBolt.position.set(-0.023, 0.012, slideBaseZ);
    slideOrBolt.castShadow = false;
    slideOrBolt.receiveShadow = false;
    weaponGroup.add(slideOrBolt);

    // Sculpted shotgun hands + analytically aligned wrist->cuff->sleeve chains (zero floating cuffs!)
    pushSculptedRightGripHand(-0.006, -0.072, -0.115, -0.26);
    pushSculptedSupportHand(0.014, -0.032, 0.26, 0.1, -0.18, 0.028, 0.004, 0.25);
    pushAlignedArmChain(-0.016, -0.092, -0.131, -0.155, -0.32, -0.365, 0.028, 0.03, 0.046, 0.029, 0.04, 0.39);
    pushAlignedArmChain(0.028, -0.044, 0.238, 0.24, -0.335, -0.075, 0.029, 0.031, 0.048, 0.03, 0.041, 0.41);
  } else if (weaponId === 'mp5a3') {
    // =========================================================================
    // HK MP5A3 SMG — 22-seg Stamped Cocking Tube & Suppressor, Sloped Triangular
    // Forend, Drum Rear Diopter, Hooded Front Post, A3 Stock & Beveled Reflex Optic!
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
      // Stamped chamfered steel upper receiver + fluted side ribs + beveled magwell housing
      xf(makeChamferedBox(0.044, 0.056, 0.272, 0.006), 0, 0.006, 0.025, 0, 0, 0, STEEL),
      xf(makeChamferedBox(0.048, 0.011, 0.22, 0.0025), 0, 0.006, 0.025, 0, 0, 0, DARK_STEEL),
      xf(makeChamferedBox(0.034, 0.026, 0.052, 0.004), 0, -0.03, 0.088, 0.12, 0, 0, DARK_STEEL),
      // Smooth 22-seg tubular cocking tube + fluted end cap + angled H&K slap charging handle (+wx)
      xf(
        makeLathePart(
          [
            [0.0125, -0.12],
            [0.0125, 0.105],
            [0.0138, 0.108],
            [0.0138, 0.12],
            [0.009, 0.124],
            [0.0002, 0.124]
          ],
          22
        ),
        0,
        0.034,
        0.18,
        Math.PI / 2,
        0,
        0,
        DARK_STEEL
      ),
      xf(new THREE.CylinderGeometry(0.0052, 0.0058, 0.044, 18), 0.024, 0.04, 0.23, 0, 0, -0.78, MATTE_BLACK),
      xf(new THREE.CylinderGeometry(0.0072, 0.0068, 0.016, 18), 0.036, 0.05, 0.23, 0, 0, -0.78, POLYMER),
      // Smooth 22-seg fluted barrel + tri-lug collar + compact tactical suppressor/flash-hider
      xf(new THREE.CylinderGeometry(0.0115, 0.0125, 0.22, 22), 0, 0.006, 0.32, Math.PI / 2, 0, 0, DARK_STEEL),
      xf(
        makeLathePart(
          [
            [0.0135, -0.054],
            [0.018, -0.048],
            [0.018, -0.026],
            [0.0172, -0.022],
            [0.0172, 0.042],
            [0.0182, 0.045],
            [0.0175, 0.052],
            [0.011, 0.054],
            [0.008, 0.042]
          ],
          22
        ),
        0,
        0.006,
        0.415,
        Math.PI / 2,
        0,
        0,
        MATTE_BLACK
      ),
      // Iconic H&K rotary drum rear diopter sight (cleanly tucked behind optic, strictly below y=0.056!)
      xf(new THREE.CylinderGeometry(0.0105, 0.0105, 0.013, 20), 0, 0.042, -0.068, 0.38, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.022, 0.01, 0.022, 0.002), 0, 0.036, -0.068, 0, 0, 0, DARK_STEEL),
      // Hooded 24-seg circular front sight ring + slim center post (strictly below optic line!)
      xf(makeChamferedBox(0.016, 0.016, 0.02, 0.003), 0, 0.033, 0.33, 0, 0, 0, DARK_STEEL),
      xf(new THREE.TorusGeometry(0.011, 0.0024, 10, 24), 0, 0.046, 0.33, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.0024, 0.009, 0.004, 0.0006), 0, 0.042, 0.33, 0, 0, 0, MATTE_BLACK),
      // Iconic sloped triangular tropical polymer forend (wide ergonomic bottom tapering upward cleanly!)
      xf(makeRoundedBox(0.05, 0.036, 0.184, 0.01, 4), 0, -0.014, 0.22, -0.06, 0, 0, POLYMER),
      xf(makeChamferedBox(0.038, 0.024, 0.178, 0.007), 0, 0.006, 0.22, -0.06, 0, 0, POLYMER),
      // SEF sculpted ergonomic grip + trigger guard + curved trigger + fire selector switch
      xf(makeRoundedBox(0.03, 0.104, 0.046, 0.009, 4), 0, -0.066, -0.062, -0.26, 0, 0, POLYMER),
      xf(makeChamferedBox(0.014, 0.0065, 0.066, 0.002), 0, -0.052, 0.008, 0, 0, 0, POLYMER),
      xf(makeChamferedBox(0.0045, 0.018, 0.0055, 0.0012), 0, -0.034, -0.006, 0.25, 0, 0, STEEL),
      // Retractable A3 twin-rod steel stock (chamfered endcap + 18-seg steel rods + contoured rubber buttpad)
      xf(makeChamferedBox(0.048, 0.058, 0.042, 0.006), 0, 0.006, -0.12, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.CylinderGeometry(0.0054, 0.0054, 0.185, 18), -0.022, 0.01, -0.21, Math.PI / 2, 0, 0, STEEL),
      xf(new THREE.CylinderGeometry(0.0054, 0.0054, 0.185, 18), 0.022, 0.01, -0.21, Math.PI / 2, 0, 0, STEEL),
      xf(makeRoundedBox(0.042, 0.096, 0.032, 0.008, 4), 0, -0.008, -0.302, 0, 0, 0, POLYMER),
      // Sleek beveled open MICRO REFLEX RED-DOT OPTIC (100% symmetric ±0.0125m inner window centered on (0, opticY, opticZ)!)
      xf(makeChamferedBox(0.032, 0.012, 0.046, 0.0025), 0, 0.051, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.035, 0.006, 0.038, 0.0018), 0, opticY - 0.0155, opticZ, 0, 0, 0, DARK_STEEL),
      xf(new THREE.CylinderGeometry(0.0045, 0.0045, 0.006, 16), -0.018, opticY - 0.015, opticZ + 0.002, 0, 0, Math.PI / 2, STEEL),
      xf(makeChamferedBox(0.0028, 0.0278, 0.023, 0.0008), -0.017, opticY, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.0028, 0.0278, 0.023, 0.0008), 0.017, opticY, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.036, 0.0028, 0.023, 0.0008), 0, opticY + 0.0139, opticZ, 0, 0, 0, MATTE_BLACK)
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

    // Iconic 3-segment smooth curved 30-rd 9mm MP5 banana magazine + steel floorplate + top brass 9mm round!
    const magGeom = mergeAndDispose([
      xf(makeChamferedBox(0.024, 0.072, 0.038, 0.0035), 0, -0.056, 0.085, 0.12, 0, 0, DARK_STEEL),
      xf(makeChamferedBox(0.0235, 0.068, 0.037, 0.0035), 0, -0.118, 0.1, 0.26, 0, 0, DARK_STEEL),
      xf(makeChamferedBox(0.023, 0.066, 0.036, 0.0035), 0, -0.172, 0.124, 0.4, 0, 0, DARK_STEEL),
      xf(makeChamferedBox(0.028, 0.011, 0.041, 0.0025), 0, -0.203, 0.138, 0.4, 0, 0, MATTE_BLACK),
      xf(new THREE.CylinderGeometry(0.0044, 0.0044, 0.026, 14), 0, -0.022, 0.081, Math.PI / 2, 0, 0, BRASS)
    ]);
    magazine = new THREE.Mesh(magGeom, weaponMat);
    magazine.castShadow = false;
    magazine.receiveShadow = false;
    magDropDirY = -0.22;
    magDropDirZ = 0.055;
    weaponGroup.add(magazine);

    slideBaseZ = 0.04;
    slideOrBolt = new THREE.Mesh(
      xf(makeChamferedBox(0.009, 0.018, 0.055, 0.002), 0, 0, 0, 0, 0, 0, STEEL),
      weaponMat
    );
    slideOrBolt.position.set(-0.022, 0.01, slideBaseZ);
    slideOrBolt.castShadow = false;
    slideOrBolt.receiveShadow = false;
    weaponGroup.add(slideOrBolt);

    // Sculpted tactical SMG hands + analytically aligned wrist->cuff->sleeve chains (zero floating cuffs!)
    pushSculptedRightGripHand(-0.006, -0.07, -0.065, -0.24);
    pushSculptedSupportHand(0.012, -0.028, 0.21, 0.12, -0.2, 0.026, 0.006, 0.21);
    pushAlignedArmChain(-0.016, -0.09, -0.081, -0.15, -0.315, -0.325, 0.027, 0.029, 0.046, 0.029, 0.04, 0.39);
    pushAlignedArmChain(0.026, -0.04, 0.188, 0.225, -0.31, -0.105, 0.028, 0.03, 0.046, 0.03, 0.041, 0.4);
  } else if (weaponId === 'vector_45') {
    // =========================================================================
    // KRISS VECTOR .45 ACP — Crisp Chamfered Super-V Housing, Ventilated Shroud
    // + Smooth 22-seg Integral Suppressor, Skeleton Stock, Extended Mag & Micro-Dot!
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
      // Tall monolithic chamfered Vector upper receiver + continuous top Picatinny rail spine
      xf(makeChamferedBox(0.044, 0.046, 0.282, 0.0055), 0, 0.018, 0.03, 0, 0, 0, STEEL),
      xf(makeChamferedBox(0.022, 0.006, 0.27, 0.0018), 0, 0.043, 0.035, 0, 0, 0, DARK_STEEL),
      // Crisp chamfered angled Super-V lower receiver recoil housing ahead of trigger!
      xf(makeChamferedBox(0.042, 0.098, 0.114, 0.006), 0, -0.044, 0.114, 0.15, 0, 0, POLYMER),
      xf(makeChamferedBox(0.039, 0.066, 0.058, 0.005), 0, -0.028, 0.174, 0.08, 0, 0, DARK_STEEL),
      // Two-tone Alpine-FDE sculpted Super-V side cheek panels + selector housing
      xf(makeChamferedBox(0.046, 0.042, 0.088, 0.0045), 0, -0.032, 0.114, 0.15, 0, 0, VECTOR_ACCENT),
      xf(makeChamferedBox(0.047, 0.015, 0.136, 0.0035), 0, 0.022, 0.095, 0, 0, 0, VECTOR_ACCENT),
      // Ambidextrous selector switches & crossbolt safety
      xf(makeChamferedBox(0.05, 0.008, 0.02, 0.002), 0, 0.024, -0.025, -0.15, 0, 0, MATTE_BLACK),
      // Angled flared chamfered magwell collar at base of Super-V lower
      xf(makeChamferedBox(0.039, 0.025, 0.056, 0.004), 0, -0.092, 0.105, 0.22, 0, 0, MATTE_BLACK),
      // Integrated top-forward weapon light module (20-seg cylinder + knurled bezel ring, strictly below upper rail!)
      xf(
        makeLathePart(
          [
            [0.009, -0.042],
            [0.0096, 0.025],
            [0.0112, 0.028],
            [0.0112, 0.042],
            [0.0082, 0.042]
          ],
          20
        ),
        0,
        0.014,
        0.208,
        Math.PI / 2,
        0,
        0,
        DARK_STEEL
      ),
      xf(new THREE.CylinderGeometry(0.0078, 0.0078, 0.003, 18), 0, 0.014, 0.251, Math.PI / 2, 0, 0, LENS_TINT),
      // Ventilated chamfered barrel shroud + smooth 22-seg integral suppressor cylinder!
      xf(makeChamferedBox(0.033, 0.038, 0.072, 0.006), 0, -0.022, 0.238, 0, 0, 0, DARK_STEEL),
      xf(
        makeLathePart(
          [
            [0.0135, -0.072],
            [0.0168, -0.068],
            [0.0168, -0.048],
            [0.0158, -0.044],
            [0.0158, 0.046],
            [0.0168, 0.05],
            [0.0162, 0.068],
            [0.0105, 0.072],
            [0.0075, 0.058]
          ],
          22
        ),
        0,
        -0.022,
        0.318,
        Math.PI / 2,
        0,
        0,
        MATTE_BLACK
      ),
      // Compact angled foregrip mounted cleanly beneath forward shroud
      xf(makeRoundedBox(0.026, 0.044, 0.056, 0.006, 3), 0, -0.052, 0.21, 0.35, 0, 0, POLYMER),
      // Left-side (+wx) folding charging handle + folded low-profile micro front backup sight (strictly below optic!)
      xf(makeChamferedBox(0.017, 0.014, 0.036, 0.003), 0.028, 0.02, 0.125, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.019, 0.006, 0.022, 0.0015), 0, 0.049, 0.155, 0, 0, 0, MATTE_BLACK),
      // High-mounted contoured rear pistol grip + long trigger guard bridging into Super-V lower + curved trigger
      xf(makeRoundedBox(0.031, 0.104, 0.046, 0.009, 4), 0, -0.052, -0.062, -0.26, 0, 0, POLYMER),
      xf(makeChamferedBox(0.014, 0.0065, 0.088, 0.002), 0, -0.042, 0.014, 0, 0, 0, POLYMER),
      xf(makeChamferedBox(0.0048, 0.018, 0.0055, 0.0012), 0, -0.026, -0.008, 0.26, 0, 0, STEEL),
      // Sculpted KRISS folding side-hinge skeletal stock
      xf(makeChamferedBox(0.045, 0.048, 0.034, 0.005), 0, 0.014, -0.122, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.CylinderGeometry(0.007, 0.007, 0.044, 16), -0.024, 0.014, -0.126, 0, 0, 0, STEEL),
      xf(makeChamferedBox(0.018, 0.016, 0.168, 0.004), 0, 0.024, -0.206, 0, 0, 0, POLYMER),
      xf(makeChamferedBox(0.015, 0.012, 0.168, 0.003), 0, -0.014, -0.206, 0.14, 0, 0, POLYMER),
      xf(makeRoundedBox(0.038, 0.094, 0.028, 0.007, 4), 0, 0.002, -0.294, 0, 0, 0, MATTE_BLACK),
      // Sleek Beveled Open Low-Profile MICRO-REFLEX RED-DOT OPTIC (100% symmetric ±0.013m window DEAD-ON (0, opticY, opticZ)!)
      xf(makeChamferedBox(0.031, 0.01, 0.046, 0.0025), 0, 0.053, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.036, 0.006, 0.038, 0.0018), 0, opticY - 0.016, opticZ, 0, 0, 0, DARK_STEEL),
      xf(new THREE.CylinderGeometry(0.0042, 0.0042, 0.006, 16), -0.019, opticY - 0.016, opticZ + 0.003, 0, 0, Math.PI / 2, STEEL),
      xf(makeChamferedBox(0.0028, 0.0288, 0.023, 0.0008), -0.018, opticY, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.0028, 0.0288, 0.023, 0.0008), 0.018, opticY, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.0388, 0.0028, 0.023, 0.0008), 0, opticY + 0.0144, opticZ, 0, 0, 0, MATTE_BLACK)
    );
    // Shroud side ventilation slots + top Picatinny rail teeth (strictly below y=0.049)
    for (let vz = 0.215; vz <= 0.26; vz += 0.018) {
      staticWeaponParts.push(
        xf(makeChamferedBox(0.035, 0.006, 0.01, 0.0012), 0, -0.022, vz, 0, 0, 0, MATTE_BLACK)
      );
    }
    for (let rz = -0.08; rz <= 0.14; rz += 0.024) {
      staticWeaponParts.push(
        xf(makeChamferedBox(0.02, 0.0042, 0.012, 0.0012), 0, 0.047, rz, 0, 0, 0, MATTE_BLACK)
      );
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

    // Signature Forward-Angled Extended .45 ACP Stick Magazine with KRISS bumper pad & brass .45 cartridge!
    const magGeom = mergeAndDispose([
      xf(makeChamferedBox(0.022, 0.155, 0.036, 0.0035), 0, -0.155, 0.122, 0.22, 0, 0, DARK_STEEL),
      xf(makeChamferedBox(0.027, 0.028, 0.044, 0.0045), 0, -0.232, 0.14, 0.22, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.025, 0.006, 0.04, 0.0015), 0, -0.195, 0.132, 0.22, 0, 0, POLYMER),
      xf(new THREE.CylinderGeometry(0.0054, 0.0054, 0.025, 16), 0, -0.08, 0.105, Math.PI / 2, 0, 0, BRASS)
    ]);
    magazine = new THREE.Mesh(magGeom, weaponMat);
    magazine.castShadow = false;
    magazine.receiveShadow = false;
    magDropDirY = -0.22;
    magDropDirZ = 0.055;
    weaponGroup.add(magazine);

    slideBaseZ = 0.055;
    slideOrBolt = new THREE.Mesh(
      xf(makeChamferedBox(0.009, 0.018, 0.052, 0.002), 0, 0, 0, 0, 0, 0, STEEL),
      weaponMat
    );
    slideOrBolt.position.set(-0.023, 0.018, slideBaseZ);
    slideOrBolt.castShadow = false;
    slideOrBolt.receiveShadow = false;
    weaponGroup.add(slideOrBolt);

    // Sculpted tactical Vector hands + analytically aligned wrist->cuff->sleeve chains (zero floating cuffs!)
    pushSculptedRightGripHand(-0.006, -0.058, -0.065, -0.24);
    pushSculptedSupportHand(0.012, -0.042, 0.155, 0.14, -0.18, 0.027, 0.002, 0.155);
    pushAlignedArmChain(-0.016, -0.078, -0.081, -0.15, -0.305, -0.325, 0.027, 0.029, 0.046, 0.029, 0.04, 0.39);
    pushAlignedArmChain(0.026, -0.054, 0.133, 0.22, -0.315, -0.135, 0.028, 0.03, 0.046, 0.03, 0.041, 0.4);
  } else if (weaponId === 'glock17_sup') {
    // =========================================================================
    // SUPPRESSED GLOCK-17 — Chamfered Serrated Steel Slide, 24-seg Knurled
    // Suppressor, Sculpted Polymer Frame w/ Undercut & Under-Rail, 3-Dot Tritium!
    // =========================================================================
    // Slide center at y=0.016 (top at y=0.028). Suppressor radius 0.0135 centered at y=0.015 (top=0.0285).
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
      // Internal barrel/chamber block (strictly smaller than slide -> ZERO z-fighting!)
      xf(makeChamferedBox(0.019, 0.017, 0.095, 0.0025), 0, 0.015, 0.055, 0, 0, 0, DARK_STEEL),
      // Threaded 18-seg brass barrel collar
      xf(new THREE.CylinderGeometry(0.0085, 0.0085, 0.026, 18), 0, 0.015, 0.15, Math.PI / 2, 0, 0, BRASS),
      // Smooth 24-seg cylindrical tactical suppressor with rear booster collar, knurled grip bands & crowned bore!
      xf(
        makeLathePart(
          [
            [0.0095, -0.094],
            [0.0142, -0.09],
            [0.0142, -0.068],
            [0.013, -0.064],
            [0.0136, -0.058],
            [0.0136, -0.018],
            [0.0142, -0.015],
            [0.0142, 0.006],
            [0.0134, 0.009],
            [0.0134, 0.066],
            [0.0141, 0.069],
            [0.0141, 0.088],
            [0.0115, 0.093],
            [0.0068, 0.093],
            [0.0062, 0.08]
          ],
          24
        ),
        0,
        0.015,
        0.252,
        Math.PI / 2,
        0,
        0,
        MATTE_BLACK
      ),
      // Sculpted matte polymer lower frame, extended beavertail tang, Picatinny under-rail slots,
      // undercut trigger guard, curved safety-blade trigger, contoured grip & flared magwell!
      xf(makeChamferedBox(0.027, 0.019, 0.178, 0.0038), 0, -0.0055, 0.048, 0, 0, 0, POLYMER),
      xf(makeRoundedBox(0.025, 0.011, 0.032, 0.004, 3), 0, -0.0055, -0.044, 0, 0, 0, POLYMER),
      xf(makeRoundedBox(0.0275, 0.112, 0.045, 0.0075, 4), 0, -0.064, -0.026, -0.24, 0, 0, POLYMER),
      xf(makeChamferedBox(0.032, 0.012, 0.05, 0.003), 0, -0.117, -0.039, -0.24, 0, 0, MATTE_BLACK),
      // Trigger guard with clean ergonomic undercut + curved trigger + slide stop/takedown pins
      xf(makeChamferedBox(0.012, 0.0055, 0.048, 0.0015), 0, -0.032, 0.022, 0, 0, 0, POLYMER),
      xf(makeChamferedBox(0.012, 0.022, 0.0058, 0.0015), 0, -0.022, 0.044, 0, 0, 0, POLYMER),
      xf(makeChamferedBox(0.0046, 0.017, 0.005, 0.001), 0, -0.021, 0.018, 0.28, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.029, 0.0045, 0.014, 0.001), 0, 0.002, 0.012, 0, 0, 0, DARK_STEEL),
      // Compact SureFire X300 under-rail tactical weapon light (20-seg body + bezel + glass lens)
      xf(
        makeLathePart(
          [
            [0.0102, -0.035],
            [0.011, 0.016],
            [0.0122, 0.019],
            [0.0122, 0.035],
            [0.0092, 0.035]
          ],
          20
        ),
        0,
        -0.024,
        0.104,
        Math.PI / 2,
        0,
        0,
        DARK_STEEL
      ),
      xf(new THREE.CylinderGeometry(0.0088, 0.0088, 0.003, 18), 0, -0.024, 0.14, Math.PI / 2, 0, 0, LENS_TINT)
    );
    // Molded Picatinny under-rail cross-slots
    for (const pz of [0.068, 0.084, 0.1, 0.116]) {
      staticWeaponParts.push(
        xf(makeChamferedBox(0.021, 0.0038, 0.006, 0.0008), 0, -0.016, pz, 0, 0, 0, MATTE_BLACK)
      );
    }

    // Sleek Reciprocating CNC-Chamfered & Serrated Steel Slide + Suppressor-Height Rear U-Notch & Front Blade!
    slideBaseZ = 0.05;
    const slideParts: THREE.BufferGeometry[] = [
      // Main beveled steel slide profile (generous 4.2mm chamfer gives true Glock Gen-5 bullnose bevel!)
      xf(makeChamferedBox(0.0272, 0.024, 0.186, 0.0042), 0, 0.0, 0, 0, 0, 0, STEEL),
      // Matte anti-glare top slide flat crown
      xf(makeChamferedBox(0.0175, 0.0024, 0.18, 0.0008), 0, 0.0122, 0, 0, 0, 0, DARK_STEEL),
      // Recessed matte-black rear striker backplate cover & right-side ejection port chamber hood
      xf(makeChamferedBox(0.017, 0.0155, 0.0026, 0.0008), 0, -0.001, -0.0928, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.0026, 0.0095, 0.036, 0.0007), -0.0132, 0.004, 0.016, 0, 0, 0, DARK_STEEL),
      // Suppressor-height Rear U-Notch Iron Sight ears (wide open 10mm center notch!)
      xf(makeChamferedBox(0.0048, 0.0135, 0.012, 0.001), 0.0074, 0.0195, -0.082, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.0048, 0.0135, 0.012, 0.001), -0.0074, 0.0195, -0.082, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.02, 0.004, 0.012, 0.001), 0, 0.0145, -0.082, 0, 0, 0, MATTE_BLACK),
      // Suppressor-height Slim Front Sight Post
      xf(makeChamferedBox(0.0034, 0.013, 0.012, 0.0008), 0, 0.019, 0.084, 0, 0, 0, MATTE_BLACK)
    ];
    // CNC rear & front slide cocking serrations (0 extra draw calls — merged into single slide mesh!)
    for (const sz of [-0.074, -0.067, -0.06, -0.053, -0.046, 0.046, 0.053, 0.06, 0.067]) {
      slideParts.push(
        xf(makeChamferedBox(0.0284, 0.014, 0.0024, 0.0006), 0, -0.0025, sz, 0, 0, 0, DARK_STEEL)
      );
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
    const tritiumGeom = mergeAndDispose([
      xf(new THREE.SphereGeometry(0.00145, 14, 10), 0.0074, 0.0225, -0.0875, 0, 0, 0, 0x38ff88),
      xf(new THREE.SphereGeometry(0.00145, 14, 10), -0.0074, 0.0225, -0.0875, 0, 0, 0, 0x38ff88),
      xf(new THREE.SphereGeometry(0.00175, 14, 10), 0.0, 0.0225, 0.0785, 0, 0, 0, 0x66ffaa)
    ]);
    const tritiumMesh = new THREE.Mesh(tritiumGeom, new THREE.MeshBasicMaterial({ vertexColors: true }));
    tritiumMesh.castShadow = false;
    tritiumMesh.receiveShadow = false;
    slideOrBolt.add(tritiumMesh);

    const magGeom = mergeAndDispose([
      xf(makeChamferedBox(0.02, 0.122, 0.032, 0.003), 0, -0.068, -0.028, -0.24, 0, 0, DARK_STEEL),
      xf(makeChamferedBox(0.027, 0.016, 0.043, 0.0035), 0, -0.128, -0.044, -0.24, 0, 0, MATTE_BLACK),
      // Top brass 9mm cartridge peeking cleanly from feed lips during tactical reload!
      xf(new THREE.CylinderGeometry(0.0045, 0.0045, 0.024, 16), 0, -0.01, -0.015, Math.PI / 2, 0, 0, BRASS)
    ]);
    magazine = new THREE.Mesh(magGeom, weaponMat);
    magazine.castShadow = false;
    magazine.receiveShadow = false;
    magDropDirY = -0.092;
    magDropDirZ = -0.022;
    weaponGroup.add(magazine);

    // Sculpted Two-Handed Thumbs-Forward Gloved Grip + molded knuckle pads + 20-seg pleated cuffs & sleeves!
    pushHand(new THREE.CapsuleGeometry(0.0175, 0.038, 8, 18), -0.011, -0.064, -0.034, -0.24, 0, 0.08, 0, 0.84, 1, 1.12, 0.96);
    pushHand(makeChamferedBox(0.009, 0.038, 0.018, 0.003), -0.024, -0.058, -0.022, -0.24, 0, 0.08, 0, 1, 1, 1, 0.72);
    pushHand(new THREE.CapsuleGeometry(0.0125, 0.022, 8, 18), -0.004, -0.028, -0.041, 0.35, 0, Math.PI * 0.5, 0, 1, 1, 0.85, 0.9);
    pushHand(new THREE.CapsuleGeometry(0.0058, 0.034, 6, 14), -0.0155, -0.022, 0.018, Math.PI * 0.48, 0, 0.06, 0, 1, 1, 1, 0.94);
    pushHand(new THREE.CapsuleGeometry(0.0066, 0.022, 6, 14), 0.014, -0.036, -0.022, Math.PI * 0.44, 0, -0.14, 0, 1, 1, 1, 0.82);
    // Left support hand (contoured palm heel, knuckle pad + 4 rounded wrapped fingers under trigger guard)
    pushHand(new THREE.CapsuleGeometry(0.017, 0.042, 8, 18), 0.0165, -0.066, -0.024, -0.22, 0, -0.1, 0, 0.76, 1, 1.12, 0.98);
    pushHand(makeChamferedBox(0.009, 0.04, 0.02, 0.003), 0.028, -0.062, -0.014, -0.22, 0, -0.1, 0, 1, 1, 1, 0.74);
    pushHand(new THREE.CapsuleGeometry(0.0066, 0.026, 6, 14), 0.001, -0.044, 0.001, 0.1, 0.08, Math.PI * 0.5, 0, 1, 1, 1, 0.86);
    pushHand(new THREE.CapsuleGeometry(0.0068, 0.027, 6, 14), 0.0, -0.059, -0.003, 0.1, 0.06, Math.PI * 0.5, 0, 1, 1, 1, 0.82);
    pushHand(new THREE.CapsuleGeometry(0.0064, 0.025, 6, 14), 0.0, -0.074, -0.008, 0.1, 0.04, Math.PI * 0.5, 0, 1, 1, 1, 0.78);
    pushHand(new THREE.CapsuleGeometry(0.0058, 0.022, 6, 14), -0.001, -0.087, -0.013, 0.1, 0.02, Math.PI * 0.5, 0, 1, 1, 1, 0.76);
    // Left support thumb tucked cleanly LOW & FLUSH along lower polymer frame rail
    pushHand(new THREE.CapsuleGeometry(0.0068, 0.024, 6, 16), 0.0175, -0.032, -0.004, Math.PI * 0.34, 0, -0.08, 0, 1, 1, 1, 0.92);
    pushHand(new THREE.CapsuleGeometry(0.0058, 0.022, 6, 16), 0.0162, -0.0195, 0.024, Math.PI * 0.52, 0, 0.05, 0, 1, 1, 1, 0.88);
    // Analytically aligned wrist->cuff->sleeve chains (zero floating cuffs!)
    pushAlignedArmChain(-0.016, -0.078, -0.048, -0.165, -0.295, -0.31, 0.026, 0.029, 0.044, 0.028, 0.039, 0.38);
    pushAlignedArmChain(0.018, -0.078, -0.042, 0.165, -0.295, -0.305, 0.026, 0.029, 0.044, 0.028, 0.039, 0.38);
  } else if (weaponId === 'remington_700') {
    // =========================================================================
    // REMINGTON 700 TACTICAL .308 — 22-seg Action & Fluted Barrel, Multi-Baffle
    // Muzzle Brake, OD Chassis + Folded Bipod, True 28-seg Hollow Sniper Scope!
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

    // Watertight thin-walled 28-seg hollow sniper scope tube flaring smoothly from 44mm ocular (rIn=0.022)
    // to 72mm objective (rIn=0.036) so the entire mil-dot reticle circle has 100% open air with ZERO clipping!
    const hollowScopeGeom = makeLathePart(
      [
        // Outer silhouette (rear ocular -> magnification ring -> main tube -> flared objective bell)
        [0.0252, -0.128],
        [0.0258, -0.095],
        [0.0268, -0.088],
        [0.0268, -0.072],
        [0.029, -0.058],
        [0.0295, -0.01],
        [0.0345, 0.045],
        [0.0392, 0.098],
        [0.0398, 0.128],
        // Front objective lip
        [0.0364, 0.128],
        // Inner dark bore returning cleanly from objective back to ocular (strictly outside viewing cone!)
        [0.0358, 0.096],
        [0.0315, 0.045],
        [0.0265, -0.01],
        [0.0235, -0.072],
        [0.0222, -0.128],
        // Rear ocular lip closure
        [0.0252, -0.128]
      ],
      28
    );

    staticWeaponParts.push(
      // Cylindrical 22-seg bolt-action steel receiver + chamfered recoil lug + top rail base
      xf(new THREE.CylinderGeometry(0.021, 0.021, 0.26, 22), 0, 0.018, 0.02, Math.PI / 2, 0, 0, STEEL),
      xf(makeChamferedBox(0.044, 0.034, 0.25, 0.005), 0, 0.002, 0.02, 0, 0, 0, DARK_STEEL),
      xf(makeChamferedBox(0.024, 0.008, 0.21, 0.002), 0, 0.04, 0.04, 0, 0, 0, MATTE_BLACK),
      // Smooth 22-seg tapered heavy fluted barrel + chambered tactical muzzle brake
      xf(
        makeLathePart(
          [
            [0.0175, -0.32],
            [0.0155, -0.18],
            [0.0136, 0.28],
            [0.014, 0.32]
          ],
          22
        ),
        0,
        0.022,
        0.44,
        Math.PI / 2,
        0,
        0,
        DARK_STEEL
      ),
      xf(makeChamferedBox(0.03, 0.023, 0.07, 0.004), 0, 0.022, 0.77, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.032, 0.011, 0.012, 0.002), 0, 0.022, 0.752, 0, 0, 0, DARK_STEEL),
      xf(makeChamferedBox(0.032, 0.011, 0.012, 0.002), 0, 0.022, 0.774, 0, 0, 0, DARK_STEEL),
      // Sculpted OD tactical chassis forend + ergonomic stock + adjustable FDE cheek riser + rubber buttpad
      xf(makeChamferedBox(0.048, 0.048, 0.425, 0.008), 0, -0.008, 0.24, 0, 0, 0, OD_CHASSIS),
      xf(makeRoundedBox(0.042, 0.104, 0.295, 0.009, 4), 0, -0.024, -0.24, 0, 0, 0, OD_CHASSIS),
      xf(makeRoundedBox(0.046, 0.026, 0.145, 0.007, 3), 0, 0.022, -0.22, 0, 0, 0, FDE),
      xf(makeRoundedBox(0.044, 0.108, 0.022, 0.005, 3), 0, -0.026, -0.392, 0, 0, 0, MATTE_BLACK),
      xf(makeRoundedBox(0.032, 0.102, 0.046, 0.009, 4), 0, -0.07, -0.095, -0.26, 0, 0, POLYMER),
      // Folded twin 16-seg Harris-style tactical bipod legs tucked cleanly below forend
      xf(makeChamferedBox(0.038, 0.018, 0.038, 0.003), 0, -0.038, 0.36, 0, 0, 0, DARK_STEEL),
      xf(new THREE.CylinderGeometry(0.0068, 0.0074, 0.2, 16), -0.022, -0.044, 0.46, Math.PI / 2, 0, 0, MATTE_BLACK),
      xf(new THREE.CylinderGeometry(0.0068, 0.0074, 0.2, 16), 0.022, -0.044, 0.46, Math.PI / 2, 0, 0, MATTE_BLACK),
      // Dual heavy scope mount bases (seated solidly into outer scope tube wall, strictly outside inner optical bore!) + true 28-seg hollow scope body!
      xf(makeChamferedBox(0.026, 0.018, 0.022, 0.003), 0, 0.0505, -0.01, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.026, 0.011, 0.022, 0.0025), 0, 0.0475, 0.11, 0, 0, 0, MATTE_BLACK),
      xf(hollowScopeGeom, 0, opticY, 0.072, Math.PI / 2, 0, 0, MATTE_BLACK),
      // Precision knurled 20-seg brass elevation & steel windage/parallax turrets outside the hollow bore!
      xf(new THREE.CylinderGeometry(0.0095, 0.01, 0.016, 20), 0, opticY + 0.036, 0.05, 0, 0, 0, BRASS),
      xf(new THREE.CylinderGeometry(0.0085, 0.009, 0.015, 20), -0.036, opticY, 0.05, 0, 0, Math.PI / 2, DARK_STEEL),
      xf(new THREE.CylinderGeometry(0.008, 0.0085, 0.013, 20), 0.035, opticY, 0.05, 0, 0, Math.PI / 2, DARK_STEEL)
    );
    // M-LOK ventilation slots on OD chassis forend
    for (let mz = 0.14; mz <= 0.38; mz += 0.055) {
      staticWeaponParts.push(
        xf(makeChamferedBox(0.05, 0.008, 0.032, 0.0015), 0, -0.006, mz, 0, 0, 0, DARK_STEEL)
      );
    }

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

    // Sculpted bolt handle stem + oversized 18-seg knurled tactical bolt knob!
    slideBaseZ = -0.03;
    const sniperBoltGeom = mergeAndDispose([
      xf(new THREE.CylinderGeometry(0.0055, 0.0062, 0.04, 16), 0, 0, 0, 0, 0, Math.PI * 0.42, STEEL),
      xf(new THREE.SphereGeometry(0.0115, 18, 14), -0.022, -0.006, 0, 0, 0, 0, MATTE_BLACK)
    ]);
    slideOrBolt = new THREE.Mesh(sniperBoltGeom, weaponMat);
    slideOrBolt.position.set(-0.026, 0.02, slideBaseZ);
    slideOrBolt.castShadow = false;
    slideOrBolt.receiveShadow = false;
    weaponGroup.add(slideOrBolt);

    const magGeom = mergeAndDispose([
      xf(makeChamferedBox(0.03, 0.082, 0.072, 0.004), 0, -0.065, 0.04, 0, 0, 0, DARK_STEEL),
      xf(makeChamferedBox(0.034, 0.011, 0.076, 0.0025), 0, -0.106, 0.04, 0, 0, 0, MATTE_BLACK)
    ]);
    magazine = new THREE.Mesh(magGeom, weaponMat);
    magazine.castShadow = false;
    magazine.receiveShadow = false;
    magDropDirY = -0.22;
    magDropDirZ = 0.01;
    weaponGroup.add(magazine);

    // Sculpted rifle hands + analytically aligned wrist->cuff->sleeve chains (zero floating cuffs!)
    pushSculptedRightGripHand(-0.006, -0.072, -0.1, -0.25);
    pushSculptedSupportHand(0.012, -0.036, 0.26, 0.1, -0.2, 0.028, 0.002, 0.25);
    pushAlignedArmChain(-0.016, -0.092, -0.116, -0.155, -0.32, -0.355, 0.028, 0.03, 0.046, 0.029, 0.04, 0.39);
    pushAlignedArmChain(0.026, -0.048, 0.238, 0.24, -0.33, -0.075, 0.029, 0.031, 0.048, 0.03, 0.041, 0.41);
  } else {
    // =========================================================================
    // TACTICAL COMPOUND BOW — CNC Cutout Truss Riser, Curved Split Carbon Limbs,
    // 24-seg Spoked Dual Eccentric Cams, 32-seg Multi-Pin Fiber Sight & Carbon Arrow!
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

    const CANT = -0.2967; // -17 degrees (upper-left -> lower-right natural archer cant!)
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

    // Helper: 24-seg spoked CNC anodized eccentric cam wheel with grooved string track, axle pin & machined spokes!
    const pushEccentricCam = (cy: number) => {
      staticWeaponParts.push(
        // Outer grooved brass track rim (24-seg torus rotated into YZ bow plane!)
        bowPart(new THREE.TorusGeometry(0.043, 0.0052, 10, 24), 0, cy, -0.105, 0, Math.PI / 2, 0, BRASS),
        // Inner machined cam hub & steel axle pin
        bowPart(new THREE.CylinderGeometry(0.013, 0.013, 0.016, 20), 0, cy, -0.105, 0, 0, Math.PI / 2, DARK_STEEL),
        bowPart(new THREE.CylinderGeometry(0.005, 0.005, 0.032, 16), 0, cy, -0.105, 0, 0, Math.PI / 2, STEEL),
        // 4 machined structural radial spokes linking hub to cam rim (true skeletonized CNC wheel!)
        bowPart(makeChamferedBox(0.008, 0.08, 0.008, 0.002), 0, cy, -0.105, 0.25, 0, 0, BRASS),
        bowPart(makeChamferedBox(0.008, 0.08, 0.008, 0.002), 0, cy, -0.105, 1.82, 0, 0, BRASS),
        // Cam draw-stop peg
        bowPart(new THREE.CylinderGeometry(0.0036, 0.0036, 0.018, 12), 0, cy + (cy > 0 ? -0.024 : 0.024), -0.086, 0, 0, Math.PI / 2, MATTE_BLACK)
      );
    };

    staticWeaponParts.push(
      // Ergonomic contoured rubberized grip with diagonal grip-wrap ribs below sight window
      bowPart(makeRoundedBox(0.026, 0.132, 0.04, 0.008, 4), 0.0, -0.075, -0.002, 0, 0, 0, POLYMER),
      bowPart(makeChamferedBox(0.028, 0.014, 0.042, 0.003), 0.0, -0.048, -0.002, 0, 0, 0.18, DARK_STEEL),
      bowPart(makeChamferedBox(0.028, 0.014, 0.042, 0.003), 0.0, -0.076, -0.002, 0, 0, 0.18, DARK_STEEL),
      bowPart(makeChamferedBox(0.028, 0.014, 0.042, 0.003), 0.0, -0.104, -0.002, 0, 0, 0.18, DARK_STEEL),
      // Machined lower riser shelf bridging grip to open C-cutout sight window
      bowPart(makeChamferedBox(0.036, 0.022, 0.038, 0.0045), 0.011, -0.014, 0.003, 0, 0, 0, STEEL),
      // CNC-machined cutout dual-rail riser bridge around sight window (keeps cx <= -0.082m -> 100% open sight window!)
      bowPart(makeChamferedBox(0.017, 0.148, 0.014, 0.003), 0.022, 0.048, 0.015, 0, 0, 0, STEEL),
      bowPart(makeChamferedBox(0.017, 0.148, 0.013, 0.003), 0.022, 0.048, -0.005, 0, 0, 0, STEEL),
      bowPart(makeChamferedBox(0.016, 0.012, 0.026, 0.0025), 0.022, 0.092, 0.005, 0.35, 0, 0, DARK_STEEL),
      bowPart(makeChamferedBox(0.016, 0.012, 0.026, 0.0025), 0.022, 0.028, 0.005, -0.35, 0, 0, DARK_STEEL),
      // CNC dovetail sight clamp & drop-away rest mounting collar bolted flush onto canted riser bridge
      bowPart(makeChamferedBox(0.025, 0.018, 0.026, 0.0035), 0.019, 0.043, 0.007, 0, 0, 0, MATTE_BLACK),
      bowPart(new THREE.CylinderGeometry(0.0055, 0.0055, 0.012, 16), 0.033, 0.043, 0.007, 0, 0, Math.PI / 2, BRASS),
      bowPart(makeChamferedBox(0.022, 0.015, 0.019, 0.003), 0.019, 0.013, 0.007, 0, 0, 0, DARK_STEEL),
      // Skeletonized upper & lower machined truss riser struts
      bowPart(makeChamferedBox(0.022, 0.114, 0.016, 0.0035), 0.006, 0.155, 0.016, 0.12, 0, 0.18, STEEL),
      bowPart(makeChamferedBox(0.02, 0.112, 0.014, 0.003), 0.006, 0.155, -0.004, 0.12, 0, 0.18, DARK_STEEL),
      bowPart(makeChamferedBox(0.022, 0.114, 0.016, 0.0035), 0.0, -0.175, 0.014, -0.12, 0, 0, STEEL),
      bowPart(makeChamferedBox(0.02, 0.112, 0.014, 0.003), 0.0, -0.175, -0.004, -0.12, 0, 0, DARK_STEEL),
      // Machined anodized limb pockets + brass limb bolts
      bowPart(makeChamferedBox(0.032, 0.054, 0.044, 0.0055), 0.0, 0.21, -0.004, -0.25, 0, 0, DARK_STEEL),
      bowPart(new THREE.CylinderGeometry(0.0072, 0.0072, 0.014, 16), 0.0, 0.205, 0.019, Math.PI / 2, 0, 0, BRASS),
      bowPart(makeChamferedBox(0.032, 0.054, 0.044, 0.0055), 0.0, -0.22, -0.004, 0.25, 0, 0, DARK_STEEL),
      bowPart(new THREE.CylinderGeometry(0.0072, 0.0072, 0.014, 16), 0.0, -0.215, 0.019, Math.PI / 2, 0, 0, BRASS),
      // Split twin curved matte-carbon upper & lower limbs (2 gracefully curved chamfered segments per limb!)
      bowPart(makeChamferedBox(0.0082, 0.145, 0.027, 0.0022), -0.011, 0.268, -0.028, -0.34, 0, 0, CARBON),
      bowPart(makeChamferedBox(0.0082, 0.145, 0.027, 0.0022), 0.011, 0.268, -0.028, -0.34, 0, 0, CARBON),
      bowPart(makeChamferedBox(0.0078, 0.145, 0.023, 0.002), -0.011, 0.376, -0.078, -0.56, 0, 0, CARBON),
      bowPart(makeChamferedBox(0.0078, 0.145, 0.023, 0.002), 0.011, 0.376, -0.078, -0.56, 0, 0, CARBON),
      bowPart(makeChamferedBox(0.0082, 0.145, 0.027, 0.0022), -0.011, -0.274, -0.028, 0.34, 0, 0, CARBON),
      bowPart(makeChamferedBox(0.0082, 0.145, 0.027, 0.0022), 0.011, -0.274, -0.028, 0.34, 0, 0, CARBON),
      bowPart(makeChamferedBox(0.0078, 0.145, 0.023, 0.002), -0.011, -0.38, -0.078, 0.56, 0, 0, CARBON),
      bowPart(makeChamferedBox(0.0078, 0.145, 0.023, 0.002), 0.011, -0.38, -0.078, 0.56, 0, 0, CARBON),
      // Twin power cables behind riser (completely clear of sight ring!)
      bowPart(new THREE.CylinderGeometry(0.0019, 0.0019, 0.84, 12), 0.014, 0, -0.072, 0, 0, 0, DARK_STEEL),
      bowPart(new THREE.CylinderGeometry(0.0019, 0.0019, 0.84, 12), 0.02, 0, -0.068, 0, 0, 0, DARK_STEEL),
      // Smooth 20-seg carbon stabilizer rod + ribbed rubber harmonic vibration damper + knurled brass end-weight!
      bowPart(
        makeLathePart(
          [
            [0.012, -0.105],
            [0.0095, -0.095],
            [0.0085, 0.07],
            [0.0155, 0.074],
            [0.0115, 0.082],
            [0.0155, 0.09],
            [0.0115, 0.098],
            [0.0155, 0.106],
            [0.012, 0.11]
          ],
          20
        ),
        0.004,
        -0.145,
        0.105,
        Math.PI / 2,
        0,
        0,
        CARBON
      ),
      bowPart(new THREE.CylinderGeometry(0.015, 0.015, 0.032, 20), 0.004, -0.145, 0.228, Math.PI / 2, 0, 0, BRASS),
      // Whisker/brush arrow rest + full 3D support arm penetrating solidly from whisker rim into canted riser bridge!
      xf(makeChamferedBox(0.056, 0.0058, 0.0095, 0.0015), 0.0725, opticY - 0.028, 0.0498, 0, 0.228, 0, DARK_STEEL),
      xf(new THREE.TorusGeometry(0.0082, 0.0018, 10, 22), 0.038, opticY - 0.028, 0.056, 0, 0, 0, MATTE_BLACK),
      // Radial brush-rest bristle tabs cradling arrow shaft
      xf(makeChamferedBox(0.0045, 0.002, 0.0022, 0.0005), 0.032, opticY - 0.028, 0.056, 0, 0, 0, POLYMER),
      xf(makeChamferedBox(0.0045, 0.002, 0.0022, 0.0005), 0.044, opticY - 0.028, 0.056, 0, 0, 0, POLYMER),
      xf(makeChamferedBox(0.002, 0.0045, 0.0022, 0.0005), 0.038, opticY - 0.034, 0.056, 0, 0, 0, POLYMER),
      // FULL 3D HORIZONTAL SIGHT BRACKET bridging solidly from canted riser dovetail -> sight ring outer wall!
      xf(makeChamferedBox(0.092, 0.006, 0.009, 0.0016), 0.0645, opticY, 0.059, 0, 0.355, 0, MATTE_BLACK),
      // Knurled micro-adjust windage/elevation sight thumb dials cleanly outside the sight ring!
      xf(new THREE.CylinderGeometry(0.0042, 0.0042, 0.011, 16), 0.068, opticY + 0.007, 0.058, 0, 0, 0, BRASS),
      // SLIM 32-SEG OPEN CIRCULAR SIGHT RING centered DEAD-ON at (0, opticY, opticZ) -> 100% OPEN TRANSPARENT AIR inside!
      xf(new THREE.TorusGeometry(0.022, 0.0022, 12, 32), 0, opticY, opticZ, 0, 0, 0, MATTE_BLACK),
      // High-visibility ring bezel rim & micro spirit level capsule tucked strictly outside bottom rim
      xf(new THREE.CylinderGeometry(0.0016, 0.0016, 0.01, 14), 0, opticY - 0.0245, opticZ, 0, 0, Math.PI / 2, PEQ_LED),
      // Three razor-thin dark pin stalks symmetrically centered inside ring (+0.0068 / 0 / -0.0068)
      xf(makeChamferedBox(0.0195, 0.001, 0.0012, 0.0002), 0.0102, opticY + 0.0068, opticZ, 0, 0, 0, DARK_STEEL),
      xf(makeChamferedBox(0.0205, 0.0011, 0.0012, 0.0002), 0.0108, opticY, opticZ, 0, 0, 0, DARK_STEEL),
      xf(makeChamferedBox(0.0195, 0.001, 0.0012, 0.0002), 0.0102, opticY - 0.0068, opticZ, 0, 0, 0, DARK_STEEL)
    );
    pushEccentricCam(0.43);
    pushEccentricCam(-0.43);

    // 3 Symmetrically Centered Glowing Fiber-Optic Sight Pins merged into 1 single unlit mesh (1 DC!):
    // Top green (20m), MIDDLE PRIMARY GLOWING RED at exact (0, opticY, opticZ), Bottom amber (60m)!
    const pinsGeom = mergeAndDispose([
      xf(new THREE.SphereGeometry(0.0015, 14, 10), 0, opticY + 0.0068, opticZ, 0, 0, 0, 0x38ff7a),
      xf(new THREE.SphereGeometry(0.0019, 14, 10), 0, opticY, opticZ, 0, 0, 0, 0xff3b30),
      xf(new THREE.SphereGeometry(0.0015, 14, 10), 0, opticY - 0.0068, opticZ, 0, 0, 0, 0xffbe2e)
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

    // Animated smooth 18-seg carbon hunting arrow + 3-blade razor steel broadhead + cyan helical fletching (1 DC!)
    const arrowYaw = Math.atan2(bowArrowDir.x, bowArrowDir.z);
    const arrowPitch = -Math.asin(bowArrowDir.y);
    const arrowLocalParts = mergeAndDispose([
      // Smooth 18-seg matte carbon shaft (0.68m long, starts at nock z=0 -> broadhead z=0.68)
      xf(new THREE.CylinderGeometry(0.0038, 0.0038, 0.68, 18), 0, 0, 0.34, Math.PI / 2, 0, 0, CARBON),
      // Brass threaded insert ferrule + razor trocar tip + 3 angled steel broadhead blades!
      xf(new THREE.CylinderGeometry(0.0046, 0.0044, 0.024, 18), 0, 0, 0.668, Math.PI / 2, 0, 0, BRASS),
      xf(new THREE.ConeGeometry(0.0052, 0.048, 12), 0, 0, 0.702, Math.PI / 2, 0, 0, KNIFE_EDGE),
      xf(makeChamferedBox(0.0018, 0.015, 0.042, 0.0005), 0, 0.005, 0.692, 0.22, 0, 0, KNIFE_EDGE),
      xf(makeChamferedBox(0.0018, 0.015, 0.042, 0.0005), 0.0043, -0.0025, 0.692, -0.11, 0.19, 2.094, KNIFE_EDGE),
      xf(makeChamferedBox(0.0018, 0.015, 0.042, 0.0005), -0.0043, -0.0025, 0.692, -0.11, -0.19, -2.094, KNIFE_EDGE),
      // High-visibility cyan helical fletching vanes near nock
      xf(makeChamferedBox(0.0018, 0.024, 0.068, 0.0004), 0, 0.011, 0.048, 0, 0.04, 0, FLETCH_CYAN),
      xf(makeChamferedBox(0.024, 0.0018, 0.068, 0.0004), 0, 0, 0.048, 0.04, 0, 0.52, FLETCH_CYAN),
      xf(makeChamferedBox(0.024, 0.0018, 0.068, 0.0004), 0, 0, 0.048, -0.04, 0, -0.52, FLETCH_CYAN),
      // Smooth 16-seg glowing nock collar
      xf(new THREE.CylinderGeometry(0.0043, 0.0043, 0.015, 16), 0, 0, 0.004, Math.PI / 2, 0, 0, FLETCH_CYAN)
    ]);
    bowArrowMesh = new THREE.Mesh(arrowLocalParts, weaponMat);
    bowArrowMesh.position.set(bowNockBaseX, bowNockBaseY, bowNockBaseZ);
    bowArrowMesh.rotation.set(arrowPitch, arrowYaw, 0);
    bowArrowMesh.castShadow = false;
    bowArrowMesh.receiveShadow = false;
    weaponGroup.add(bowArrowMesh);

    // Sculpted left gloved bow hand gripping the canted riser handle + pleated cuff + 20-seg sleeve!
    const gripPos = camToWorld(0.0, -0.078, -0.004);
    pushHand(makeRoundedBox(0.044, 0.064, 0.054, 0.012, 4), gripPos[0], gripPos[1], gripPos[2], 0.08, 0, CANT, 0, 1, 1, 1, 0.96);
    pushHand(makeChamferedBox(0.012, 0.044, 0.022, 0.004), gripPos[0] + 0.018, gripPos[1] - 0.002, gripPos[2] + 0.012, 0.08, 0, CANT, 0, 1, 1, 1, 0.74);
    for (let fi = 0; fi < 4; fi++) {
      pushHand(
        new THREE.CapsuleGeometry(fi === 3 ? 0.006 : 0.0068, 0.028, 5, 12),
        gripPos[0] - 0.004,
        gripPos[1] + 0.02 - fi * 0.0145,
        gripPos[2] + 0.022,
        0,
        0,
        Math.PI * 0.45 + CANT,
        0,
        1,
        1,
        1,
        0.86 - fi * 0.03
      );
    }
    pushHand(
      new THREE.CapsuleGeometry(0.0085, 0.026, 6, 14),
      gripPos[0] - 0.014,
      gripPos[1] + 0.024,
      gripPos[2] + 0.008,
      Math.PI * 0.42,
      0,
      -0.3,
      0,
      1,
      1,
      1,
      0.92
    );
    pushAlignedArmChain(
      gripPos[0] + 0.012,
      gripPos[1] - 0.016,
      gripPos[2] - 0.016,
      gripPos[0] + 0.205,
      gripPos[1] - 0.28,
      gripPos[2] - 0.275,
      0.028,
      0.031,
      0.048,
      0.03,
      0.041,
      0.41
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
  // CONNECTED TACTICAL COMBAT KNIFE SLASH (hidden except during 0.26s melee!)
  // Sculpted beveled tanto blade + blood fuller + jimping + contoured grip +
  // sculpted clenched gloved fist & 20-seg pleated sleeve!
  // =========================================================================
  const knifeGroup = new THREE.Group();
  knifeGroup.name = 'fps_melee_knife';
  knifeGroup.visible = false;

  const knifeBladeGeom = mergeAndDispose([
    // Beveled dark carbon tanto blade + machined fuller channel + honed gleaming silver cutting edge
    xf(makeChamferedBox(0.0052, 0.028, 0.185, 0.0016), 0, 0.005, 0.125, 0, 0, 0, KNIFE_BLADE),
    xf(makeChamferedBox(0.006, 0.0065, 0.12, 0.001), 0, 0.01, 0.115, 0, 0, 0, MATTE_BLACK),
    xf(new THREE.ConeGeometry(0.0155, 0.062, 4), 0, 0.005, 0.245, Math.PI / 2, Math.PI / 4, 0, KNIFE_BLADE),
    xf(makeChamferedBox(0.003, 0.0068, 0.185, 0.0008), 0, -0.011, 0.125, 0, 0, 0, KNIFE_EDGE),
    xf(makeChamferedBox(0.003, 0.006, 0.056, 0.0008), 0, -0.005, 0.238, -0.18, 0, 0, KNIFE_EDGE),
    // Tactical chamfered double crossguard + contoured ribbed G10 handle + glass-breaker pommel
    xf(makeChamferedBox(0.02, 0.056, 0.013, 0.003), 0, 0.002, 0.024, 0, 0, 0, MATTE_BLACK),
    xf(makeRoundedBox(0.025, 0.033, 0.126, 0.007, 4), 0, -0.002, -0.044, 0, 0, 0, POLYMER),
    xf(makeChamferedBox(0.027, 0.035, 0.016, 0.004), 0, -0.002, -0.11, 0, 0, 0, STEEL),
    xf(new THREE.ConeGeometry(0.007, 0.014, 12), 0, -0.002, -0.122, -Math.PI / 2, 0, 0, STEEL)
  ]);
  const knifeBladeMesh = new THREE.Mesh(knifeBladeGeom, weaponMat);
  knifeBladeMesh.castShadow = false;
  knifeBladeMesh.receiveShadow = false;
  knifeGroup.add(knifeBladeMesh);

  const knifeHandParts: TaggedHandPart[] = [
    // Sculpted clenched gloved fist + armored knuckle guard + 4 curled fingers + locked thumb
    { geom: xf(makeRoundedBox(0.05, 0.058, 0.072, 0.013, 4), 0.0, -0.006, -0.048, 0, 0, 0, 0xffffff), role: 0, shade: 0.96 },
    { geom: xf(makeChamferedBox(0.012, 0.042, 0.054, 0.004), -0.022, 0.0, -0.046, 0, 0, 0, 0xffffff), role: 0, shade: 0.72 },
    { geom: xf(new THREE.CapsuleGeometry(0.0072, 0.032, 5, 12), 0.004, -0.022, -0.022, 0, 0, Math.PI * 0.48, 0xffffff), role: 0, shade: 0.86 },
    { geom: xf(new THREE.CapsuleGeometry(0.0072, 0.032, 5, 12), 0.004, -0.023, -0.038, 0, 0, Math.PI * 0.48, 0xffffff), role: 0, shade: 0.83 },
    { geom: xf(new THREE.CapsuleGeometry(0.0068, 0.03, 5, 12), 0.004, -0.022, -0.054, 0, 0, Math.PI * 0.48, 0xffffff), role: 0, shade: 0.8 },
    { geom: xf(new THREE.CapsuleGeometry(0.0062, 0.028, 5, 12), 0.004, -0.02, -0.068, 0, 0, Math.PI * 0.48, 0xffffff), role: 0, shade: 0.77 },
    { geom: xf(new THREE.CapsuleGeometry(0.009, 0.03, 6, 14), 0.019, 0.02, -0.018, Math.PI * 0.45, 0, -0.22, 0xffffff), role: 0, shade: 0.92 }
  ];
  pushAlignedArmChain(
    -0.004,
    -0.01,
    -0.072,
    -0.068,
    -0.12,
    -0.44,
    0.028,
    0.031,
    0.048,
    0.031,
    0.044,
    0.44,
    knifeHandParts
  );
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

  // Punchy 3D Multi-Plane Star Muzzle Flash (1 DC when visible)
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

  let flashTimer = 0;
  let kickZ = 0;
  let kickRotX = 0;
  let adsBlend = 0;
  let currentSprintCant = 0;
  let targetBowCharge = 0;
  let currentBowCharge = 0;
  let meleeSlashTimer = 0;
  const MELEE_SLASH_DUR = 0.26;

  // EXACT sight alignment offsets derived directly from weapon-local sight center (sightLocalX === 0 on all 7 weapons):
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
      isSprinting = false,
      syncedAdsLerp?: number
    ) => {
      if (flashTimer > 0) {
        flashTimer -= dt;
        const fadeRatio = Math.max(0.35, flashTimer / 0.082);
        muzzleFlash.scale.multiplyScalar(0.92 + 0.08 * fadeRatio);
        if (flashTimer <= 0) {
          muzzleFlash.visible = false;
        }
      }

      // Lockstep ADS synchronization with CameraController.adsLerp (zero phase desync on rapid 1-Tap ADS Fire or Marcus 1.45x ADS!)
      if (syncedAdsLerp !== undefined) {
        adsBlend = THREE.MathUtils.clamp(syncedAdsLerp, 0, 1);
      } else {
        const adsRate = dt > 0 ? 1 - Math.exp(-16 * dt) : 1;
        adsBlend += ((isAds ? 1 : 0) - adsBlend) * adsRate;
        if (isAds && adsBlend > 0.998) adsBlend = 1;
        else if (!isAds && adsBlend < 0.002) adsBlend = 0;
      }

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
          const shellPulse =
            reloadRatio > 0.2 && reloadRatio < 0.82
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

      // Quadratic hipRotFactor damping prevents firing during 1-Tap ADS raise from bucking awkwardly while centering!
      const oneMinusAds = 1 - adsBlend;
      const hipRotFactor = oneMinusAds * oneMinusAds;
      const targetSprintCant =
        !isAds && adsBlend < 0.08 && reloadRatio <= 0 && meleeSlashTimer <= 0 && isSprinting && moveRatio > 0.35
          ? 0.22
          : 0;
      const sprintCantAlpha = dt > 0 ? 1 - Math.exp(-14 * dt) : 1;
      currentSprintCant += (targetSprintCant - currentSprintCant) * sprintCantAlpha;
      if (Math.abs(currentSprintCant - targetSprintCant) < 0.0005) {
        currentSprintCant = targetSprintCant;
      }

      weaponGroup.position.set(swayX + reloadPushX, -swayY + reloadDipY + meleeDipY, -kickZ);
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
