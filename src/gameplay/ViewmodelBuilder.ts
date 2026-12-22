import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import * as SkeletonUtils from 'three/examples/jsm/utils/SkeletonUtils.js';
import { detectMobileDevice } from '../config/thermalPresets';
import type { WeaponId } from '../config/weapons';
import type { AssetLoader } from '../engine/AssetLoader';
import {
  FINGER_PRESETS,
  applyChainCurl,
  applyHandFingerPreset,
  applyThumbPose,
  buildHandFingerRigs,
  type FingerAnglesDeg,
  type FingerPresetId,
  type HandFingerRig
} from '../animation/WeaponGripSolver';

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
  setAppearance: (sleeveColorHex: number, gloveColorHex?: number, cuffColorHex?: number) => void;
  /** Sets Compound Bow draw/charge progress (0..1) pulling 3D bowstring, right draw hand & nocked arrow smoothly back */
  setBowCharge: (charge: number, hasArrow?: boolean) => void;
  /** Scales firearm magazine vertically for Extended Mag buff with zero extra draw calls */
  setExtendedMagVisual?: (enabled: boolean) => void;
  /** Plays an animated diagonal FPS melee slash (or heavy two-handed overhead smash when `heavy` is true) */
  triggerMeleeSlash: (heavy?: boolean) => void;
  /** Drives animated FPP trauma auto-injector heal (progress in 0..1; <= 0 or >= 1 hides cleanly, zero heap allocations) */
  triggerHealInjector?: (progress: number) => void;
  triggerFlash: (intensity?: number) => void;
  /** Releases rig-owned resources (and decrements shared procedural texture refcount) */
  dispose?: () => void;
  update: (
    dt: number,
    recoilKick: number,
    reloadRatio: number,
    isAds: boolean,
    moveRatio: number,
    timeSec: number,
    steadyBreathActive?: boolean,
    isSprinting?: boolean,
    syncedAdsLerp?: number,
    lookYawVel?: number,
    lookPitchVel?: number,
    strideBobVert?: number,
    strideBobLat?: number,
    landingDipY?: number,
    holsterBlend?: number,
    grenadeThrowProgress?: number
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
  jax: { sleeveHex: 0x4b525c, gloveHex: 0x35312c, cuffHex: 0xd96b27 },
  // Dr. Clara "Catalyst" Reyes: Weathered off-white lab coat sleeves + wrapped olive-tan tactical gloves + forearm bandage cuff
  clara: { sleeveHex: 0xd8d5ce, gloveHex: 0x6b6352, cuffHex: 0x9e9585 }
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
const _tmpKnuckleColor = new THREE.Color();
const _tmpHsl = { h: 0, s: 0, l: 0 };
const _whiteColor = new THREE.Color(0xffffff);
const _bowSegDir = new THREE.Vector3();
const _bowSegU = new THREE.Vector3();
const _bowSegV = new THREE.Vector3();
const _bowRefUp = new THREE.Vector3(1, 0, 0);

type HandPartRole = 0 | 1 | 2 | 3; // 0 = glove, 1 = cuff, 2 = sleeve, 3 = carbon/kevlar knuckle armor

interface TaggedHandPart {
  geom: THREE.BufferGeometry;
  role: HandPartRole;
  shade?: number;
}

function smootherstep01(x: number): number {
  const c = THREE.MathUtils.clamp(x, 0, 1);
  return c * c * c * (c * (c * 6 - 15) + 10);
}

/**
 * Updates a watertight 2-segment 4-sided 3D braided bowstring BufferGeometry (48 vertices) in-place with ZERO allocations!
 */
function updateFpsBowStringMesh(
  geom: THREE.BufferGeometry,
  topX: number,
  topY: number,
  topZ: number,
  nockX: number,
  nockY: number,
  nockZ: number,
  botX: number,
  botY: number,
  botZ: number,
  radius = 0.0022
): void {
  const posAttr = geom.getAttribute('position') as THREE.BufferAttribute;
  const norAttr = geom.getAttribute('normal') as THREE.BufferAttribute;
  const pos = posAttr.array as Float32Array;
  const nor = norAttr.array as Float32Array;

  let cursor = 0;
  const writeSeg = (
    ax: number,
    ay: number,
    az: number,
    bx: number,
    by: number,
    bz: number
  ) => {
    _bowSegDir.set(bx - ax, by - ay, bz - az);
    const len = _bowSegDir.length();
    if (len < 1e-6) {
      _bowSegDir.set(0, -1, 0);
    } else {
      _bowSegDir.divideScalar(len);
    }
    _bowRefUp.set(Math.abs(_bowSegDir.x) < 0.85 ? 1 : 0, Math.abs(_bowSegDir.x) < 0.85 ? 0 : 1, 0);
    _bowSegU.crossVectors(_bowSegDir, _bowRefUp).normalize().multiplyScalar(radius);
    _bowSegV.crossVectors(_bowSegDir, _bowSegU).normalize().multiplyScalar(radius);

    // 4 rectangular ribbon sides around segment (4 faces × 6 verts = 24 verts per segment -> 48 total)
    const ux = _bowSegU.x;
    const uy = _bowSegU.y;
    const uz = _bowSegU.z;
    const vx = _bowSegV.x;
    const vy = _bowSegV.y;
    const vz = _bowSegV.z;

    for (let side = 0; side < 4; side++) {
      const c0x = side === 0 ? ux : side === 1 ? vx : side === 2 ? -ux : -vx;
      const c0y = side === 0 ? uy : side === 1 ? vy : side === 2 ? -uy : -vy;
      const c0z = side === 0 ? uz : side === 1 ? vz : side === 2 ? -uz : -vz;
      const c1x = side === 0 ? vx : side === 1 ? -ux : side === 2 ? -vx : ux;
      const c1y = side === 0 ? vy : side === 1 ? -uy : side === 2 ? -vy : uy;
      const c1z = side === 0 ? vz : side === 1 ? -uz : side === 2 ? -vz : uz;

      let nx = c0x + c1x;
      let ny = c0y + c1y;
      let nz = c0z + c1z;
      const nLen = Math.hypot(nx, ny, nz) || 1;
      nx /= nLen;
      ny /= nLen;
      nz /= nLen;

      // Tri 1: a0, b0, b1
      const p0x = ax + c0x, p0y = ay + c0y, p0z = az + c0z;
      const p1x = bx + c0x, p1y = by + c0y, p1z = bz + c0z;
      const p2x = bx + c1x, p2y = by + c1y, p2z = bz + c1z;
      const p3x = ax + c1x, p3y = ay + c1y, p3z = az + c1z;

      const writeVert = (x: number, y: number, z: number) => {
        pos[cursor] = x;
        pos[cursor + 1] = y;
        pos[cursor + 2] = z;
        nor[cursor] = nx;
        nor[cursor + 1] = ny;
        nor[cursor + 2] = nz;
        cursor += 3;
      };
      writeVert(p0x, p0y, p0z);
      writeVert(p1x, p1y, p1z);
      writeVert(p2x, p2y, p2z);
      writeVert(p0x, p0y, p0z);
      writeVert(p2x, p2y, p2z);
      writeVert(p3x, p3y, p3z);
    }
  };

  writeSeg(topX, topY, topZ, nockX, nockY, nockZ);
  writeSeg(nockX, nockY, nockZ, botX, botY, botZ);
  posAttr.needsUpdate = true;
  norAttr.needsUpdate = true;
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

function mergeTaggedHands(
  parts: TaggedHandPart[],
  splitGroups = false
): {
  geometry: THREE.BufferGeometry;
  roles: Uint8Array;
  shades: Float32Array;
} {
  const ordered = splitGroups
    ? [...parts].sort((a, b) => {
        const ga = a.role === 0 ? 0 : a.role === 3 ? 2 : 1;
        const gb = b.role === 0 ? 0 : b.role === 3 ? 2 : 1;
        return ga - gb;
      })
    : parts;

  let totalVerts = 0;
  for (let i = 0; i < ordered.length; i++) {
    totalVerts += ordered[i].geom.getAttribute('position').count;
  }
  const roles = new Uint8Array(totalVerts);
  const shades = new Float32Array(totalVerts);
  const geoms: THREE.BufferGeometry[] = [];
  const groupCounts = [0, 0, 0];
  let cursor = 0;
  for (let i = 0; i < ordered.length; i++) {
    const g = ordered[i].geom;
    const role = ordered[i].role;
    const count = g.getAttribute('position').count;
    const uvAttr = g.getAttribute('uv') as THREE.BufferAttribute | undefined;
    if (splitGroups) {
      const matIdx = role === 0 ? 0 : role === 3 ? 2 : 1;
      groupCounts[matIdx] += count;
      if (uvAttr) {
        const tile = matIdx === 1 ? 3.2 : matIdx === 2 ? 4.0 : 2.8;
        for (let vi = 0; vi < count; vi++) {
          uvAttr.setXY(vi, uvAttr.getX(vi) * tile, uvAttr.getY(vi) * tile);
        }
        uvAttr.needsUpdate = true;
      }
    } else if (uvAttr) {
      // Mobile: remap V UVs cleanly into dual-zone PBR atlas (0.03..0.47 = sleeve/cuff; 0.53..0.97 = glove/knuckle)
      const isGloveZone = role === 0 || role === 3;
      const vBase = isGloveZone ? 0.53 : 0.03;
      for (let vi = 0; vi < count; vi++) {
        const u = uvAttr.getX(vi) * 2.5;
        const rawV = uvAttr.getY(vi) * 2.5;
        const fracV = rawV - Math.floor(rawV);
        uvAttr.setXY(vi, u, vBase + fracV * 0.44);
      }
      uvAttr.needsUpdate = true;
    }
    roles.fill(role, cursor, cursor + count);
    shades.fill(ordered[i].shade ?? 1.0, cursor, cursor + count);
    cursor += count;
    geoms.push(g);
  }
  const geometry = mergeAndDispose(geoms);
  if (splitGroups) {
    let gStart = 0;
    for (let mi = 0; mi < 3; mi++) {
      if (groupCounts[mi] > 0) {
        geometry.addGroup(gStart, groupCounts[mi], mi);
        gStart += groupCounts[mi];
      }
    }
  }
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
    _tmpSleeveColor.lerp(_whiteColor, 0.09);
  }
  _tmpGloveColor.setHex(gloveHex);
  // Tone down overly bright/saturated nitrile glove hues (e.g. Talia's 0x1fa6a8) into realistic matte-sheen surgical nitrile
  _tmpGloveColor.getHSL(_tmpHsl);
  if (_tmpHsl.s > 0.45 && _tmpHsl.l > 0.08) {
    _tmpGloveColor.setHSL(_tmpHsl.h, Math.min(_tmpHsl.s, 0.58), Math.min(_tmpHsl.l, 0.072));
  }
  // Ensure distinct tonal contrast between sleeve & glove when both are dark charcoal
  const sleeveLum = _tmpSleeveColor.r * 0.299 + _tmpSleeveColor.g * 0.587 + _tmpSleeveColor.b * 0.114;
  const gloveLum = _tmpGloveColor.r * 0.299 + _tmpGloveColor.g * 0.587 + _tmpGloveColor.b * 0.114;
  if (Math.abs(sleeveLum - gloveLum) < 0.035 && gloveLum < 0.16) {
    _tmpGloveColor.multiplyScalar(0.72);
  }
  _tmpCuffColor.setHex(cuffHex);
  // Molded carbon-kevlar knuckle armor: crisp dark gunmetal plate with metallic-sheen contrast vs leather/nitrile glove
  _tmpKnuckleColor.setHex(0x161b22).lerp(_tmpCuffColor, 0.14);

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
    } else if (role === 3) {
      arr[o] = _tmpKnuckleColor.r * s;
      arr[o + 1] = _tmpKnuckleColor.g * s;
      arr[o + 2] = _tmpKnuckleColor.b * s;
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

  // Soft incandescent core & turbulent muzzle gas halo (kills flat cartoon 6-point star!)
  const halo = ctx.createRadialGradient(64, 64, 1, 64, 64, 58);
  halo.addColorStop(0.0, 'rgba(255,255,248,1.0)');
  halo.addColorStop(0.16, 'rgba(255,235,160,0.96)');
  halo.addColorStop(0.4, 'rgba(255,148,48,0.52)');
  halo.addColorStop(0.74, 'rgba(220,72,18,0.16)');
  halo.addColorStop(1.0, 'rgba(180,35,8,0.0)');
  ctx.fillStyle = halo;
  ctx.fillRect(0, 0, 128, 128);

  // Asymmetric organic brake-vent flame lobes with soft feathered edges
  const lobes = [
    { a: 0.14, len: 54, w: 13, alpha: 0.88 },
    { a: 1.24, len: 42, w: 11, alpha: 0.72 },
    { a: 2.08, len: 48, w: 12, alpha: 0.8 },
    { a: 3.22, len: 52, w: 13, alpha: 0.86 },
    { a: 4.35, len: 44, w: 11, alpha: 0.76 },
    { a: 5.38, len: 46, w: 12, alpha: 0.78 }
  ];
  ctx.save();
  ctx.translate(64, 64);
  for (const lobe of lobes) {
    ctx.save();
    ctx.rotate(lobe.a);
    const g = ctx.createRadialGradient(0, -lobe.len * 0.35, 2, 0, -lobe.len * 0.45, lobe.len * 0.58);
    g.addColorStop(0.0, `rgba(255,248,212,${lobe.alpha})`);
    g.addColorStop(0.45, `rgba(255,168,54,${lobe.alpha * 0.62})`);
    g.addColorStop(1.0, 'rgba(255,80,15,0)');
    ctx.fillStyle = g;
    ctx.scale(lobe.w / (lobe.len * 0.55), 1.0);
    ctx.beginPath();
    ctx.arc(0, -lobe.len * 0.45, lobe.len * 0.55, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
  // Fine hot powder sparks bursting outward
  for (let i = 0; i < 14; i++) {
    const a = i * 2.39996;
    const r = 24 + ((i * 19) % 30);
    const sx = Math.cos(a) * r;
    const sy = Math.sin(a) * r;
    ctx.fillStyle = i % 3 === 0 ? 'rgba(255,250,210,0.88)' : 'rgba(255,180,68,0.65)';
    ctx.beginPath();
    ctx.arc(sx, sy, i % 3 === 0 ? 1.8 : 1.2, 0, Math.PI * 2);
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
function createGunmetalPBRMaps(
  isMobile: boolean,
  maxAnisotropy: number
): {
  map: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
} {
  const S = isMobile ? 512 : 1024;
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
  const scratchCount = isMobile ? 64 : 160;
  for (let i = 0; i < scratchCount; i++) {
    const sy = Math.floor(rand() * S);
    const sx = Math.floor(rand() * S);
    const len = 18 + Math.floor(rand() * (isMobile ? 88 : 160));
    const dir = rand() > 0.5 ? 1 : -1;
    const delta = (rand() > 0.35 ? 1 : -1) * (0.14 + rand() * 0.12);
    for (let k = 0; k < len; k++) {
      const px = (sx + k * dir + S) & (S - 1);
      const idx = sy * S + px;
      height[idx] = THREE.MathUtils.clamp(height[idx] + delta, 0, 1);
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

  const strength = isMobile ? 2.6 : 3.2;
  for (let y = 0; y < S; y++) {
    const ym = (y + S - 1) & (S - 1);
    const yp = (y + 1) & (S - 1);
    for (let x = 0; x < S; x++) {
      const xm = (x + S - 1) & (S - 1);
      const xp = (x + 1) & (S - 1);
      const h = height[y * S + x];
      const o = (y * S + x) * 4;

      const lum = Math.floor(188 + h * 56);
      diffData[o] = lum;
      diffData[o + 1] = Math.min(255, lum + 2);
      diffData[o + 2] = Math.min(255, lum + 5);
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

  const RS = isMobile ? 256 : S;
  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = RS;
  roughCanvas.height = RS;
  const roughCtx = roughCanvas.getContext('2d')!;
  const roughImg = roughCtx.createImageData(RS, RS);
  const roughData = roughImg.data;
  for (let y = 0; y < RS; y++) {
    for (let x = 0; x < RS; x++) {
      const hAvg = isMobile
        ? (height[y * 2 * S + x * 2] +
            height[y * 2 * S + x * 2 + 1] +
            height[(y * 2 + 1) * S + x * 2] +
            height[(y * 2 + 1) * S + x * 2 + 1]) *
          0.25
        : height[y * S + x];
      const rVal = Math.floor(THREE.MathUtils.clamp(0.66 - hAvg * 0.34, 0.28, 0.70) * 255);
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
  map.anisotropy = maxAnisotropy;
  map.colorSpace = THREE.SRGBColorSpace;

  const normalMap = new THREE.CanvasTexture(normCanvas);
  normalMap.wrapS = THREE.RepeatWrapping;
  normalMap.wrapT = THREE.RepeatWrapping;
  normalMap.repeat.set(3, 3);
  normalMap.anisotropy = maxAnisotropy;
  normalMap.colorSpace = THREE.NoColorSpace;

  const roughnessMap = new THREE.CanvasTexture(roughCanvas);
  roughnessMap.wrapS = THREE.RepeatWrapping;
  roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.repeat.set(3, 3);
  roughnessMap.anisotropy = maxAnisotropy;
  roughnessMap.colorSpace = THREE.NoColorSpace;

  return { map, normalMap, roughnessMap };
}

type HandZoneMapSet = {
  map: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
};

/**
 * Generates dedicated 1024×1024 tileable PBR maps for desktop FPP hands:
 * - 'glove': pebbled synthetic leather/nitrile micro-grain (roughness 0.42..0.64)
 * - 'sleeve': woven ballistic ripstop twill with grid reinforcement threads (roughness 0.82..0.95)
 * - 'knuckle': molded twill carbon-kevlar weave armor (roughness 0.22..0.38)
 */
function createDesktopHandZoneMaps(kind: 'glove' | 'sleeve' | 'knuckle', maxAnisotropy: number): HandZoneMapSet {
  const S = 1024;
  const height = new Float32Array(S * S);
  const rough = new Float32Array(S * S);

  let seed = kind === 'glove' ? 81911 : kind === 'sleeve' ? 52189 : 99371;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      let hVal = 0.5;
      let rVal = 0.6;
      if (kind === 'glove') {
        // Organic pebbled leather/nitrile pores + subtle palm seam stipple
        const p1 = Math.sin(x * 0.21 + Math.sin(y * 0.11) * 2.1) * 0.22;
        const p2 = Math.cos(y * 0.23 + Math.cos(x * 0.10) * 1.9) * 0.22;
        const micro = Math.sin((x + y) * 0.65) * 0.06;
        const pore = (rand() - 0.5) * 0.20;
        hVal = THREE.MathUtils.clamp(0.48 + p1 * p2 * 1.4 + micro + pore, 0, 1);
        rVal = THREE.MathUtils.clamp(0.64 - hVal * 0.22, 0.42, 0.66);
      } else if (kind === 'sleeve') {
        // Tight woven ballistic ripstop twill + raised ripstop grid every 32px
        const cellX = (x >> 3) & 1;
        const cellY = (y >> 3) & 1;
        const lx = (x & 7) / 8;
        const ly = (y & 7) / 8;
        const warp = Math.sin(lx * Math.PI);
        const weft = Math.sin(ly * Math.PI);
        const weave = (cellX ^ cellY) ? warp * 0.54 + weft * 0.14 : weft * 0.54 + warp * 0.14;
        const ripX = (x & 31) <= 1 ? 0.22 : 0;
        const ripY = (y & 31) <= 1 ? 0.22 : 0;
        const fuzz = (rand() - 0.5) * 0.12;
        hVal = THREE.MathUtils.clamp(0.22 + weave + Math.max(ripX, ripY) + fuzz, 0, 1);
        rVal = THREE.MathUtils.clamp(0.95 - hVal * 0.13, 0.82, 0.96);
      } else {
        // 2x2 twill carbon-kevlar weave armor with subtle micro-scratches
        const phase = ((x >> 3) + (y >> 3)) & 3;
        const u = (x & 7) / 8;
        const v = (y & 7) / 8;
        const strand = phase < 2 ? Math.sin(u * Math.PI) : Math.sin(v * Math.PI);
        const sheenBand = phase < 2 ? 0.16 : -0.06;
        const grain = (rand() - 0.5) * 0.08;
        hVal = THREE.MathUtils.clamp(0.32 + strand * 0.52 + sheenBand + grain, 0, 1);
        rVal = THREE.MathUtils.clamp(0.38 - strand * 0.16, 0.20, 0.42);
      }
      height[y * S + x] = hVal;
      rough[y * S + x] = rVal;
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

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = S;
  roughCanvas.height = S;
  const roughCtx = roughCanvas.getContext('2d')!;
  const roughImg = roughCtx.createImageData(S, S);
  const roughData = roughImg.data;

  const strength = kind === 'glove' ? 3.4 : kind === 'sleeve' ? 3.1 : 3.6;
  const baseLum = kind === 'glove' ? 176 : kind === 'sleeve' ? 192 : 162;
  const lumSpan = kind === 'knuckle' ? 76 : 56;
  for (let y = 0; y < S; y++) {
    const ym = (y + S - 1) & (S - 1);
    const yp = (y + 1) & (S - 1);
    for (let x = 0; x < S; x++) {
      const xm = (x + S - 1) & (S - 1);
      const xp = (x + 1) & (S - 1);
      const h = height[y * S + x];
      const o = (y * S + x) * 4;

      const lum = Math.min(255, Math.floor(baseLum + h * lumSpan));
      diffData[o] = lum;
      diffData[o + 1] = Math.min(255, lum + (kind === 'knuckle' ? 2 : 1));
      diffData[o + 2] = Math.min(255, lum + (kind === 'knuckle' ? 5 : 2));
      diffData[o + 3] = 255;

      const dx = (height[y * S + xp] - height[y * S + xm]) * strength;
      const dy = (height[yp * S + x] - height[ym * S + x]) * strength;
      const invLen = 1 / Math.hypot(dx, dy, 1.0);
      normData[o] = Math.floor((-dx * invLen * 0.5 + 0.5) * 255);
      normData[o + 1] = Math.floor((-dy * invLen * 0.5 + 0.5) * 255);
      normData[o + 2] = Math.floor((invLen * 0.5 + 0.5) * 255);
      normData[o + 3] = 255;

      const rv = Math.floor(rough[y * S + x] * 255);
      roughData[o] = rv;
      roughData[o + 1] = rv;
      roughData[o + 2] = rv;
      roughData[o + 3] = 255;
    }
  }
  diffCtx.putImageData(diffImg, 0, 0);
  normCtx.putImageData(normImg, 0, 0);
  roughCtx.putImageData(roughImg, 0, 0);

  const map = new THREE.CanvasTexture(diffCanvas);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.anisotropy = maxAnisotropy;
  map.colorSpace = THREE.SRGBColorSpace;

  const normalMap = new THREE.CanvasTexture(normCanvas);
  normalMap.wrapS = THREE.RepeatWrapping;
  normalMap.wrapT = THREE.RepeatWrapping;
  normalMap.anisotropy = maxAnisotropy;
  normalMap.colorSpace = THREE.NoColorSpace;

  const roughnessMap = new THREE.CanvasTexture(roughCanvas);
  roughnessMap.wrapS = THREE.RepeatWrapping;
  roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.anisotropy = maxAnisotropy;
  roughnessMap.colorSpace = THREE.NoColorSpace;

  return { map, normalMap, roughnessMap };
}

/**
 * Generates a dual-zone 256×512 PBR atlas for mobile FPP arms/hands (0 extra draw calls!).
 */
function createFabricPBRMaps(): HandZoneMapSet {
  const W = 256;
  const H = 512;
  const halfH = H >> 1;
  const height = new Float32Array(W * H);
  const rough = new Float32Array(W * H);

  let seed = 52189;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  for (let y = 0; y < H; y++) {
    const isGloveHalf = y < halfH;
    for (let x = 0; x < W; x++) {
      if (isGloveHalf) {
        const p1 = Math.sin(x * 0.78 + Math.sin(y * 0.42) * 1.6) * 0.24;
        const p2 = Math.cos(y * 0.84 + Math.cos(x * 0.38) * 1.4) * 0.24;
        const diag = ((x + y) & 7) === 0 || ((x - y) & 7) === 0 ? 0.14 : 0;
        const stipple = (rand() - 0.5) * 0.22;
        const hVal = THREE.MathUtils.clamp(0.46 + p1 * p2 + diag + stipple, 0, 1);
        height[y * W + x] = hVal;
        rough[y * W + x] = THREE.MathUtils.clamp(0.56 - hVal * 0.2, 0.36, 0.58);
      } else {
        const ly = y - halfH;
        const cellX = (x >> 2) & 1;
        const cellY = (ly >> 2) & 1;
        const localX = (x & 3) / 4;
        const localY = (ly & 3) / 4;
        const warp = Math.sin(localX * Math.PI);
        const weft = Math.sin(localY * Math.PI);
        const weave = (cellX ^ cellY) ? warp * 0.52 + weft * 0.16 : weft * 0.52 + warp * 0.16;
        const ripThread = (x & 15) === 0 || (ly & 15) === 0 ? 0.18 : 0;
        const grain = (rand() - 0.5) * 0.14;
        const hVal = THREE.MathUtils.clamp(0.24 + weave + ripThread + grain, 0, 1);
        height[y * W + x] = hVal;
        rough[y * W + x] = THREE.MathUtils.clamp(0.95 - hVal * 0.1, 0.84, 0.96);
      }
    }
  }

  const diffCanvas = document.createElement('canvas');
  diffCanvas.width = W;
  diffCanvas.height = H;
  const diffCtx = diffCanvas.getContext('2d')!;
  const diffImg = diffCtx.createImageData(W, H);
  const diffData = diffImg.data;

  const normCanvas = document.createElement('canvas');
  normCanvas.width = W;
  normCanvas.height = H;
  const normCtx = normCanvas.getContext('2d')!;
  const normImg = normCtx.createImageData(W, H);
  const normData = normImg.data;

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = W;
  roughCanvas.height = H;
  const roughCtx = roughCanvas.getContext('2d')!;
  const roughImg = roughCtx.createImageData(W, H);
  const roughData = roughImg.data;

  for (let y = 0; y < H; y++) {
    const isGloveHalf = y < halfH;
    const minY = isGloveHalf ? 0 : halfH;
    const maxY = isGloveHalf ? halfH - 1 : H - 1;
    const ym = y > minY ? y - 1 : maxY;
    const yp = y < maxY ? y + 1 : minY;
    const strength = isGloveHalf ? 3.2 : 2.8;
    for (let x = 0; x < W; x++) {
      const xm = (x + W - 1) & (W - 1);
      const xp = (x + 1) & (W - 1);
      const h = height[y * W + x];
      const r = Math.floor(rough[y * W + x] * 255);
      const o = (y * W + x) * 4;

      const lum = Math.floor((isGloveHalf ? 182 : 192) + h * 58);
      diffData[o] = lum;
      diffData[o + 1] = Math.min(255, lum + 1);
      diffData[o + 2] = Math.min(255, lum + 2);
      diffData[o + 3] = 255;

      const dx = (height[y * W + xp] - height[y * W + xm]) * strength;
      const dy = (height[yp * W + x] - height[ym * W + x]) * strength;
      const invLen = 1 / Math.hypot(dx, dy, 1.0);
      normData[o] = Math.floor((-dx * invLen * 0.5 + 0.5) * 255);
      normData[o + 1] = Math.floor((-dy * invLen * 0.5 + 0.5) * 255);
      normData[o + 2] = Math.floor((invLen * 0.5 + 0.5) * 255);
      normData[o + 3] = 255;

      roughData[o] = r;
      roughData[o + 1] = r;
      roughData[o + 2] = r;
      roughData[o + 3] = 255;
    }
  }
  diffCtx.putImageData(diffImg, 0, 0);
  normCtx.putImageData(normImg, 0, 0);
  roughCtx.putImageData(roughImg, 0, 0);

  const map = new THREE.CanvasTexture(diffCanvas);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.ClampToEdgeWrapping;
  map.anisotropy = 1;
  map.colorSpace = THREE.SRGBColorSpace;

  const normalMap = new THREE.CanvasTexture(normCanvas);
  normalMap.wrapS = THREE.RepeatWrapping;
  normalMap.wrapT = THREE.ClampToEdgeWrapping;
  normalMap.anisotropy = 1;
  normalMap.colorSpace = THREE.NoColorSpace;

  const roughnessMap = new THREE.CanvasTexture(roughCanvas);
  roughnessMap.wrapS = THREE.RepeatWrapping;
  roughnessMap.wrapT = THREE.ClampToEdgeWrapping;
  roughnessMap.anisotropy = 1;
  roughnessMap.colorSpace = THREE.NoColorSpace;

  return { map, normalMap, roughnessMap };
}

let cachedFlashTex: THREE.CanvasTexture | null = null;
let cachedHoloTex: THREE.CanvasTexture | null = null;
let cachedMicroDotTex: THREE.CanvasTexture | null = null;
let cachedMilDotTex: THREE.CanvasTexture | null = null;
let cachedGunmetalMaps: HandZoneMapSet | null = null;
let cachedFabricMaps: HandZoneMapSet | null = null;
let cachedDesktopGloveMaps: HandZoneMapSet | null = null;
let cachedDesktopSleeveMaps: HandZoneMapSet | null = null;
let cachedDesktopKnuckleMaps: HandZoneMapSet | null = null;
let activeViewmodelRigCount = 0;

function disposeMapSet(set: HandZoneMapSet | null): null {
  if (set) {
    set.map.dispose();
    set.normalMap.dispose();
    set.roughnessMap.dispose();
  }
  return null;
}

/**
 * Disposes all cached procedural FPP viewmodel CanvasTextures cleanly on game/player teardown (0 VRAM leaks).
 * Textures recreate automatically on demand if a new match starts later.
 */
export function disposeViewmodelProceduralTextures(): void {
  if (cachedFlashTex) {
    cachedFlashTex.dispose();
    cachedFlashTex = null;
  }
  if (cachedHoloTex) {
    cachedHoloTex.dispose();
    cachedHoloTex = null;
  }
  if (cachedMicroDotTex) {
    cachedMicroDotTex.dispose();
    cachedMicroDotTex = null;
  }
  if (cachedMilDotTex) {
    cachedMilDotTex.dispose();
    cachedMilDotTex = null;
  }
  cachedGunmetalMaps = disposeMapSet(cachedGunmetalMaps);
  cachedFabricMaps = disposeMapSet(cachedFabricMaps);
  cachedDesktopGloveMaps = disposeMapSet(cachedDesktopGloveMaps);
  cachedDesktopSleeveMaps = disposeMapSet(cachedDesktopSleeveMaps);
  cachedDesktopKnuckleMaps = disposeMapSet(cachedDesktopKnuckleMaps);
  for (const tex of _normalizedFppAlbedoCache.values()) {
    tex.dispose();
  }
  _normalizedFppAlbedoCache.clear();
}

// ============================================================================
// Articulated FPP Quad-Hand Rig Controller (`fpp_hands_master.glb`, 52j / 16,080t)
// Merged into 4 SkinnedMeshes (Glove, Sleeve, Cuff, KnuckleArmor) = 4 DC total!
// ============================================================================
const _normalizedFppAlbedoCache = new Map<string, THREE.CanvasTexture>();
const _fppForeLen = 0.2755;
const _fppPalmOffset = 0.072; // Measured fpp_hands_master.glb *Hand wrist -> palm center along bone +Y
const _fppDeg2Rad = Math.PI / 180;

// Module-level zero-allocation scratch math objects (NEVER allocate inside rAF update!)
const _fppMat = new THREE.Matrix4();
const _fppPalm = new THREE.Vector3();
const _fppWrist = new THREE.Vector3();
const _fppElbow = new THREE.Vector3();
const _fppPalmFwd = new THREE.Vector3();
const _fppPalmOut = new THREE.Vector3();
const _fppForeDir = new THREE.Vector3();
const _fppForePos = new THREE.Vector3();
const _fppBx = new THREE.Vector3();
const _fppBy = new THREE.Vector3();
const _fppBz = new THREE.Vector3();
const _fppBasisM = new THREE.Matrix4();
const _fppForeQ = new THREE.Quaternion();
const _fppHandQ = new THREE.Quaternion();
const _fppTmpQ = new THREE.Quaternion();
const _fppTmpEuler = new THREE.Euler(0, 0, 0, 'XYZ');
const _fppTmpScale = new THREE.Vector3(1, 1, 1);
const _fppHiddenPos = new THREE.Vector3(0, -2.5, -2.5);
const _fppZeroScale = new THREE.Vector3(0.0001, 0.0001, 0.0001);

interface FppArmPoseSpec {
  /** Desired palm center in anchor local space (+Y = bone fwd, +Z = palm face normal) */
  palm: readonly [number, number, number];
  elbow: readonly [number, number, number];
  palmFwd: readonly [number, number, number];
  palmOut: readonly [number, number, number];
}

interface FppWeaponHandLayout {
  right: FppArmPoseSpec;
  left: FppArmPoseSpec | null;
  rightFingers: FingerPresetId;
  leftFingers: FingerPresetId;
  /** Magazine body palm grab target in weaponGroup local space when magazine is at rest */
  magPalm: readonly [number, number, number] | null;
  /** Charging handle / slide rack left-hand palm target in weaponGroup local space */
  rackPalm: readonly [number, number, number] | null;
  rackFwd?: readonly [number, number, number];
  rackOut?: readonly [number, number, number];
}

// All palm positions derived mathematically from weapon GLB bounds + ViewmodelBuilder offsets:
// Weapon space (parent fpsViewmodelAnchor rotY = PI): +X = cam LEFT, +Y = cam UP, +Z = cam FORWARD.
// fpp_hands_master.glb bone axes: +Y = wrist->knuckle, +Z = palm inner face, Right +X = thumb, Left -X = thumb.
// NOTE: fpp_hands_master.glb Thumb1 rest quaternion already contains ~55 deg palm/side opposition,
// so FPP overrides thumb/finger presets locally without affecting TPP WeaponGripSolver.ts!
const FPP_FINGER_PRESETS: Partial<Record<FingerPresetId, FingerAnglesDeg>> = {
  // Marcus (M4A1), Elena/Jax (Benelli M4), Talia (MP5A3): snug pistol-grip wrap + forward-tucked thumb (zero hollow loop!)
  rifle_main_right: {
    index: [44, 62, 36],
    middle: [72, 88, 58],
    ring: [76, 90, 60],
    pinky: [78, 88, 58],
    thumb1: [-25, -25, -10],
    thumb2X: 20,
    thumb3X: 14
  },
  // Clara (9mm Tactical Pistol) / Glock17: authentic thumbs-forward high-tang wrap (right thumb crosses diagonally below hammer onto left thumb base)
  pistol_main_right: {
    index: [50, 70, 44],
    middle: [64, 78, 50],
    ring: [66, 78, 50],
    pinky: [68, 76, 48],
    thumb1: [10, 6, -48],
    thumb2X: 10,
    thumb3X: 6
  },
  // Pistol support hand: thumbs-forward parallel cleanly OUTSIDE left slide/frame (zero slide penetration or puffy lobe)
  pistol_thumbs_fwd_left: {
    index: [66, 82, 54],
    middle: [70, 84, 56],
    ring: [72, 84, 54],
    pinky: [70, 80, 52],
    thumb1: [-46, -24, 4],
    thumb2X: 6,
    thumb3X: 4
  },
  // MP5A3 front handguard cup (fingers wrapped snugly under handguard, thumb forward along left wall!)
  foregrip_cclamp_left: {
    index: [50, 64, 42],
    middle: [56, 70, 46],
    ring: [58, 72, 46],
    pinky: [56, 68, 44],
    thumb1: [-30, 25, 15],
    thumb2X: 14,
    thumb3X: 10
  },
  // Auto-injector grip: tight cylindrical wrap around r=14mm barrel + thumb folded cleanly over front knuckles
  injector_grip_right: {
    index: [82, 94, 62],
    middle: [84, 96, 64],
    ring: [86, 94, 62],
    pinky: [84, 92, 60],
    thumb1: [-70, -35, -5],
    thumb2X: 52,
    thumb3X: 42
  },
  // Compound Bow riser grip: tight wrap around riser + relaxed forward thumb away from arrow flight path
  bow_riser_left: {
    index: [54, 68, 44],
    middle: [60, 74, 48],
    ring: [62, 74, 48],
    pinky: [60, 70, 46],
    thumb1: [-45, -15, 0],
    thumb2X: 24,
    thumb3X: 10
  },
  // Compound Bow draw hand: 3-finger Mediterranean archery hook + thumb tucked high-inward (zero dangling downward!)
  bow_string_draw_right: {
    index: [48, 82, 62],
    middle: [50, 84, 62],
    ring: [52, 82, 60],
    pinky: [74, 82, 56],
    thumb1: [-45, 45, 15],
    thumb2X: 36,
    thumb3X: 24
  },
  // Compound Bow low-ready carry
  bow_ready_right: {
    index: [34, 48, 32],
    middle: [40, 54, 36],
    ring: [44, 56, 36],
    pinky: [48, 56, 36],
    thumb1: [-45, 30, 10],
    thumb2X: 28,
    thumb3X: 16
  },
  // Knife & Crowbar tight closed fist: zero air gap around shaft + thumb folded tightly across front knuckles!
  crowbar_fist_right: {
    index: [88, 102, 70],
    middle: [90, 104, 72],
    ring: [92, 102, 70],
    pinky: [90, 100, 68],
    thumb1: [-70, -25, -5],
    thumb2X: 60,
    thumb3X: 48
  },
  // M67 Frag Grenade hold: snug body cradle + thumb wrapped tightly across spoon/collar!
  grenade_hold_right: {
    index: [58, 70, 44],
    middle: [60, 74, 46],
    ring: [62, 74, 46],
    pinky: [60, 70, 44],
    thumb1: [-10, -25, 0],
    thumb2X: 32,
    thumb3X: 24
  },
  // Natural relaxed cupped off-hand guard (replaces rigid splayed 3-up crab-claw in fpp_08/10/11!)
  relaxed_open_left: {
    index: [38, 50, 32],
    middle: [44, 56, 36],
    ring: [50, 62, 40],
    pinky: [56, 66, 42],
    thumb1: [-45, -15, 0],
    thumb2X: 36,
    thumb3X: 10
  }
};

// Dedicated left-hand index hook for M67 grenade safety pull-ring (ref_grenade_grip_single)
const FPP_GRENADE_PIN_HOOK_LEFT: FingerAnglesDeg = {
  index: [44, 72, 52],
  middle: [64, 80, 52],
  ring: [68, 82, 52],
  pinky: [70, 82, 50],
  thumb1: [-12, -26, -24],
  thumb2X: 16,
  thumb3X: 10
};

function applyFppHandPreset(handRig: HandFingerRig, presetId: FingerPresetId, weight = 1.0): void {
  const ov = FPP_FINGER_PRESETS[presetId];
  if (!ov) {
    applyHandFingerPreset(handRig, presetId, weight);
    return;
  }
  applyChainCurl(handRig.index, ov.index[0], ov.index[1], ov.index[2], weight);
  applyChainCurl(handRig.middle, ov.middle[0], ov.middle[1], ov.middle[2], weight);
  applyChainCurl(handRig.ring, ov.ring[0], ov.ring[1], ov.ring[2], weight);
  applyChainCurl(handRig.pinky, ov.pinky[0], ov.pinky[1], ov.pinky[2], weight);
  applyThumbPose(handRig.thumb, ov.thumb1, ov.thumb2X, ov.thumb3X, weight);
}

function applyFppAnglesDirect(handRig: HandFingerRig, p: FingerAnglesDeg, weight = 1.0): void {
  applyChainCurl(handRig.index, p.index[0], p.index[1], p.index[2], weight);
  applyChainCurl(handRig.middle, p.middle[0], p.middle[1], p.middle[2], weight);
  applyChainCurl(handRig.ring, p.ring[0], p.ring[1], p.ring[2], weight);
  applyChainCurl(handRig.pinky, p.pinky[0], p.pinky[1], p.pinky[2], weight);
  applyThumbPose(handRig.thumb, p.thumb1, p.thumb2X, p.thumb3X, weight);
}

function applyBlendedFppHandPresets(
  handRig: HandFingerRig,
  presetA: FingerPresetId,
  presetB: FingerPresetId,
  t: number
): void {
  const a = FPP_FINGER_PRESETS[presetA] ?? FINGER_PRESETS[presetA];
  const b = FPP_FINGER_PRESETS[presetB] ?? FINGER_PRESETS[presetB];
  const lerp = THREE.MathUtils.lerp;
  applyChainCurl(handRig.index, lerp(a.index[0], b.index[0], t), lerp(a.index[1], b.index[1], t), lerp(a.index[2], b.index[2], t), 1.0);
  applyChainCurl(handRig.middle, lerp(a.middle[0], b.middle[0], t), lerp(a.middle[1], b.middle[1], t), lerp(a.middle[2], b.middle[2], t), 1.0);
  applyChainCurl(handRig.ring, lerp(a.ring[0], b.ring[0], t), lerp(a.ring[1], b.ring[1], t), lerp(a.ring[2], b.ring[2], t), 1.0);
  applyChainCurl(handRig.pinky, lerp(a.pinky[0], b.pinky[0], t), lerp(a.pinky[1], b.pinky[1], t), lerp(a.pinky[2], b.pinky[2], t), 1.0);
  applyThumbPose(
    handRig.thumb,
    [lerp(a.thumb1[0], b.thumb1[0], t), lerp(a.thumb1[1], b.thumb1[1], t), lerp(a.thumb1[2], b.thumb1[2], t)],
    lerp(a.thumb2X, b.thumb2X, t),
    lerp(a.thumb3X, b.thumb3X, t),
    1.0
  );
}

/**
 * Smoothly extrudes the open rear cuff boundary loop of `FPP_Sleeve_Left/Right` backward along `-Y_ForeArm`
 * by `extLen` (m) on the cloned geometry so every FPP forearm enters seamlessly from off-screen bottom-left /
 * bottom-right with ZERO floating truncated sleeve cones (0 extra draw calls, 0 GLB edits, RepeatWrapping UVs!).
 */
function extendSleeveGeometry(
  geom: THREE.BufferGeometry,
  skeleton: THREE.Skeleton,
  bindMatrix: THREE.Matrix4,
  side: 'Left' | 'Right',
  extLen = 0.44
): THREE.BufferGeometry {
  const posAttr = geom.getAttribute('position') as THREE.BufferAttribute | THREE.InterleavedBufferAttribute | undefined;
  const norAttr = geom.getAttribute('normal') as THREE.BufferAttribute | THREE.InterleavedBufferAttribute | undefined;
  const uvAttr = geom.getAttribute('uv') as THREE.BufferAttribute | THREE.InterleavedBufferAttribute | undefined;
  const idxAttr = geom.getIndex();
  if (!posAttr || !idxAttr) return geom;

  const faIdx = skeleton.bones.findIndex((b) => b.name.endsWith(`${side}ForeArm`));
  if (faIdx < 0 || faIdx >= skeleton.boneInverses.length) return geom;

  const meshToFA = new THREE.Matrix4().copy(skeleton.boneInverses[faIdx]).multiply(bindMatrix);
  const faToMesh = new THREE.Matrix4().copy(meshToFA).invert();

  const tmpV = new THREE.Vector3();
  const vCount = posAttr.count;
  const faY = new Float32Array(vCount);
  const faX = new Float32Array(vCount);
  const faZ = new Float32Array(vCount);
  for (let i = 0; i < vCount; i++) {
    tmpV.fromBufferAttribute(posAttr, i).applyMatrix4(meshToFA);
    faX[i] = tmpV.x;
    faY[i] = tmpV.y;
    faZ[i] = tmpV.z;
  }

  // Count undirected edges & keep directed winding (a->b) + adjacent triangle dv/dy for seamless UV tiling
  const edgeCount = new Map<string, number>();
  const dirEdges: Array<[number, number, number]> = [];
  const edgeKey = (a: number, b: number) => (a < b ? `${a}_${b}` : `${b}_${a}`);
  for (let t = 0; t < idxAttr.count; t += 3) {
    const i0 = idxAttr.getX(t);
    const i1 = idxAttr.getX(t + 1);
    const i2 = idxAttr.getX(t + 2);
    const tri: Array<[number, number, number]> = [
      [i0, i1, i2],
      [i1, i2, i0],
      [i2, i0, i1]
    ];
    for (const [a, b, opp] of tri) {
      const k = edgeKey(a, b);
      edgeCount.set(k, (edgeCount.get(k) || 0) + 1);
      dirEdges.push([a, b, opp]);
    }
  }

  const rearEdges: Array<[number, number, number]> = [];
  const rearVertSet = new Set<number>();
  for (const [a, b, opp] of dirEdges) {
    if (edgeCount.get(edgeKey(a, b)) !== 1) continue;
    const midY = 0.5 * (faY[a] + faY[b]);
    if (midY < 0.056 && Math.abs(faY[a] - faY[b]) < 0.008) {
      rearEdges.push([a, b, opp]);
      rearVertSet.add(a);
      rearVertSet.add(b);
    }
  }
  if (rearEdges.length === 0) return geom;

  // Estimate loop centroid in ForeArm XZ plane + UV dv/dy scale along sleeve axis
  let cx = 0;
  let cz = 0;
  for (const vi of rearVertSet) {
    cx += faX[vi];
    cz += faZ[vi];
  }
  cx /= rearVertSet.size;
  cz /= rearVertSet.size;

  let dvdySum = 0;
  let dvdyWeight = 0;
  if (uvAttr) {
    for (const [a, b, opp] of rearEdges) {
      const midY = 0.5 * (faY[a] + faY[b]);
      const dy = faY[opp] - midY;
      if (Math.abs(dy) > 0.002) {
        const midV = 0.5 * (uvAttr.getY(a) + uvAttr.getY(b));
        const dv = uvAttr.getY(opp) - midV;
        dvdySum += (dv / dy) * Math.abs(dy);
        dvdyWeight += Math.abs(dy);
      }
    }
  }
  const dvdy = dvdyWeight > 1e-5 ? THREE.MathUtils.clamp(dvdySum / dvdyWeight, -12, 12) : -4.5;

  const ringDists = [0.09, 0.21, 0.33, extLen];
  const ringFlares = [1.03, 1.07, 1.11, 1.14];
  const rearVerts = Array.from(rearVertSet);
  const newVertCount = vCount + rearVerts.length * ringDists.length;
  const newTriCount = idxAttr.count + rearEdges.length * ringDists.length * 6;

  const cloneAttr = (
    attr: THREE.BufferAttribute | THREE.InterleavedBufferAttribute
  ): THREE.BufferAttribute => {
    const itemSize = attr.itemSize;
    const isInterleaved = (attr as THREE.InterleavedBufferAttribute).isInterleavedBufferAttribute === true;
    const src = isInterleaved
      ? ((attr as THREE.InterleavedBufferAttribute).data.array as ArrayLike<number>)
      : ((attr as THREE.BufferAttribute).array as ArrayLike<number>);
    const SrcArray = src.constructor as new (len: number) => THREE.TypedArray;
    const arr = new SrcArray(newVertCount * itemSize);
    const copyCount = Math.min(vCount, attr.count, newVertCount);
    if (isInterleaved) {
      const il = attr as THREE.InterleavedBufferAttribute;
      const stride = il.data.stride;
      const offset = il.offset;
      for (let i = 0; i < copyCount; i++) {
        const srcBase = i * stride + offset;
        const dstBase = i * itemSize;
        for (let k = 0; k < itemSize; k++) {
          arr[dstBase + k] = src[srcBase + k];
        }
      }
    } else {
      const plainArr = (attr as THREE.BufferAttribute).array;
      const copyElems = Math.min(copyCount * itemSize, plainArr.length, arr.length);
      arr.set(
        (copyElems === plainArr.length ? plainArr : plainArr.subarray(0, copyElems)) as ArrayLike<number>,
        0
      );
    }
    const outAttr = new THREE.BufferAttribute(arr, itemSize, attr.normalized);
    if ('gpuType' in attr && attr.gpuType !== undefined) {
      outAttr.gpuType = attr.gpuType;
    }
    return outAttr;
  };

  const tanAttr = geom.getAttribute('tangent') as THREE.BufferAttribute | THREE.InterleavedBufferAttribute | undefined;
  const siAttr = geom.getAttribute('skinIndex') as THREE.BufferAttribute | THREE.InterleavedBufferAttribute | undefined;
  const swAttr = geom.getAttribute('skinWeight') as THREE.BufferAttribute | THREE.InterleavedBufferAttribute | undefined;

  const newPos = cloneAttr(posAttr);
  const newNor = norAttr ? cloneAttr(norAttr) : null;
  const newUv = uvAttr ? cloneAttr(uvAttr) : null;
  const newTan = tanAttr ? cloneAttr(tanAttr) : null;
  const newSi = siAttr ? cloneAttr(siAttr) : null;
  const newSw = swAttr ? cloneAttr(swAttr) : null;
  const tmpN = new THREE.Vector3();

  const ringIndexMap: Array<Map<number, number>> = [];
  let cursor = vCount;
  for (let r = 0; r < ringDists.length; r++) {
    const dist = ringDists[r];
    const flare = ringFlares[r];
    const map = new Map<number, number>();
    for (const srcIdx of rearVerts) {
      const dst = cursor++;
      map.set(srcIdx, dst);
      const rx = faX[srcIdx] - cx;
      const rz = faZ[srcIdx] - cz;
      const px = cx + rx * flare;
      const py = faY[srcIdx] - dist;
      const pz = cz + rz * flare;
      tmpV.set(px, py, pz).applyMatrix4(faToMesh);
      newPos.setXYZ(dst, tmpV.x, tmpV.y, tmpV.z);
      if (newNor) {
        const rLen = Math.hypot(rx, rz) || 1;
        tmpN.set(rx / rLen, 0, rz / rLen).transformDirection(faToMesh).normalize();
        newNor.setXYZ(dst, tmpN.x, tmpN.y, tmpN.z);
      }
      if (newUv && uvAttr) newUv.setXY(dst, uvAttr.getX(srcIdx), uvAttr.getY(srcIdx) - dvdy * dist);
      if (newTan && tanAttr) newTan.setXYZW(dst, tanAttr.getX(srcIdx), tanAttr.getY(srcIdx), tanAttr.getZ(srcIdx), tanAttr.getW(srcIdx));
      if (newSi && siAttr) newSi.setXYZW(dst, siAttr.getX(srcIdx), siAttr.getY(srcIdx), siAttr.getZ(srcIdx), siAttr.getW(srcIdx));
      if (newSw && swAttr) newSw.setXYZW(dst, swAttr.getX(srcIdx), swAttr.getY(srcIdx), swAttr.getZ(srcIdx), swAttr.getW(srcIdx));
    }
    ringIndexMap.push(map);
  }

  const newIdx = new Uint32Array(newTriCount);
  for (let i = 0; i < idxAttr.count; i++) newIdx[i] = idxAttr.getX(i);
  let ic = idxAttr.count;
  for (let r = 0; r < ringDists.length; r++) {
    const curMap = ringIndexMap[r];
    const prevMap = r > 0 ? ringIndexMap[r - 1] : null;
    for (const [a, b] of rearEdges) {
      const p0 = prevMap ? prevMap.get(a)! : a;
      const p1 = prevMap ? prevMap.get(b)! : b;
      const n0 = curMap.get(a)!;
      const n1 = curMap.get(b)!;
      // Guarantee outward CCW winding radially away from sleeve axis (cx, cz) regardless of source hem side
      const ux = faX[b] - faX[a];
      const uz = faZ[b] - faZ[a];
      const radX = 0.5 * (faX[a] + faX[b]) - cx;
      const radZ = 0.5 * (faZ[a] + faZ[b]) - cz;
      // Candidate (p1, p0, n0): cross((p0-p1), (n0-p1)) = (-ux,0,-uz) x (-ux,-dist,-uz) = (-dist*uz, 0, +dist*ux)
      const dotOut = -uz * radX + ux * radZ;
      if (dotOut >= 0) {
        newIdx[ic++] = p1;
        newIdx[ic++] = p0;
        newIdx[ic++] = n0;
        newIdx[ic++] = p1;
        newIdx[ic++] = n0;
        newIdx[ic++] = n1;
      } else {
        newIdx[ic++] = p0;
        newIdx[ic++] = p1;
        newIdx[ic++] = n1;
        newIdx[ic++] = p0;
        newIdx[ic++] = n1;
        newIdx[ic++] = n0;
      }
    }
  }

  const out = new THREE.BufferGeometry();
  out.setAttribute('position', newPos);
  if (newNor) out.setAttribute('normal', newNor);
  if (newUv) out.setAttribute('uv', newUv);
  if (newTan) out.setAttribute('tangent', newTan);
  if (newSi) out.setAttribute('skinIndex', newSi);
  if (newSw) out.setAttribute('skinWeight', newSw);
  out.setIndex(new THREE.BufferAttribute(newIdx, 1));
  out.computeBoundingBox();
  out.computeBoundingSphere();
  return out;
}

/** Smooth beveled rounded-rectangle optic hood (EOTech EXPS3) centered at (0,0,0), open along +Z/-Z! */
function makeRoundedOpticHood(
  outerW: number,
  outerH: number,
  outerR: number,
  innerW: number,
  innerH: number,
  innerR: number,
  depth: number,
  bevel = 0.0014
): THREE.BufferGeometry {
  const pushRoundedRect = (p: THREE.Shape | THREE.Path, w: number, h: number, r: number, ccw: boolean) => {
    const hw = w * 0.5;
    const hh = h * 0.5;
    const rad = Math.min(r, hw * 0.9, hh * 0.9);
    if (ccw) {
      p.moveTo(-hw + rad, -hh);
      p.lineTo(hw - rad, -hh);
      p.absarc(hw - rad, -hh + rad, rad, -Math.PI * 0.5, 0, false);
      p.lineTo(hw, hh - rad);
      p.absarc(hw - rad, hh - rad, rad, 0, Math.PI * 0.5, false);
      p.lineTo(-hw + rad, hh);
      p.absarc(-hw + rad, hh - rad, rad, Math.PI * 0.5, Math.PI, false);
      p.lineTo(-hw, -hh + rad);
      p.absarc(-hw + rad, -hh + rad, rad, Math.PI, Math.PI * 1.5, false);
    } else {
      p.moveTo(-hw + rad, -hh);
      p.absarc(-hw + rad, -hh + rad, rad, -Math.PI * 0.5, -Math.PI, true);
      p.lineTo(-hw, hh - rad);
      p.absarc(-hw + rad, hh - rad, rad, Math.PI, Math.PI * 0.5, true);
      p.lineTo(hw - rad, hh);
      p.absarc(hw - rad, hh - rad, rad, Math.PI * 0.5, 0, true);
      p.lineTo(hw, -hh + rad);
      p.absarc(hw - rad, -hh + rad, rad, 0, -Math.PI * 0.5, true);
    }
  };
  const shape = new THREE.Shape();
  pushRoundedRect(shape, outerW, outerH, outerR, true);
  const hole = new THREE.Path();
  pushRoundedRect(hole, innerW, innerH, innerR, false);
  shape.holes.push(hole);
  const extrudeLen = Math.max(0.004, depth - bevel * 2);
  const geom = new THREE.ExtrudeGeometry(shape, {
    depth: extrudeLen,
    bevelEnabled: true,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelSegments: 3,
    curveSegments: 10
  });
  geom.translate(0, 0, -extrudeLen * 0.5);
  return geom;
}

/** Smooth circular-arched Micro-Reflex / RMR optic housing centered at (0,0,0), zero jagged facets! */
function makeArchedReflexHood(
  outerR: number,
  innerR: number,
  baseDrop: number,
  depth: number,
  bevel = 0.0012
): THREE.BufferGeometry {
  const segs = 28;
  const shape = new THREE.Shape();
  shape.moveTo(-outerR, -baseDrop);
  shape.lineTo(outerR, -baseDrop);
  for (let i = 0; i <= segs; i++) {
    const a = (i / segs) * Math.PI;
    shape.lineTo(Math.cos(a) * outerR, Math.sin(a) * outerR);
  }
  shape.closePath();

  const hole = new THREE.Path();
  const innerFloor = -baseDrop + (outerR - innerR) * 1.15;
  hole.moveTo(-innerR, innerFloor);
  for (let i = segs; i >= 0; i--) {
    const a = (i / segs) * Math.PI;
    hole.lineTo(Math.cos(a) * innerR, Math.sin(a) * innerR);
  }
  hole.lineTo(innerR, innerFloor);
  hole.closePath();
  shape.holes.push(hole);

  const extrudeLen = Math.max(0.004, depth - bevel * 2);
  const geom = new THREE.ExtrudeGeometry(shape, {
    depth: extrudeLen,
    bevelEnabled: true,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelSegments: 3,
    curveSegments: 16
  });
  geom.translate(0, 0, -extrudeLen * 0.5);
  return geom;
}

const FPP_PALM_LAYOUTS: Record<WeaponId, FppWeaponHandLayout> = {
  m4a1: {
    // m4a1.glb shifted (0, -0.046, 0.03): grip y[-0.182..-0.063] z[-0.115..-0.035], handguard z[0.20..0.40] y[-0.023..0.056],
    // mag center (0.004, -0.132, 0.124), T-charging handle left wing (0.024, 0.052, -0.095)
    right: { palm: [-0.012, -0.098, -0.068], elbow: [-0.215, -0.345, -0.365], palmFwd: [0.06, 0.24, 0.969], palmOut: [0.98, 0.0, -0.18] },
    left: { palm: [0.018, -0.028, 0.278], elbow: [0.305, -0.340, -0.095], palmFwd: [-0.26, 0.22, 0.940], palmOut: [-0.46, 0.88, -0.12] },
    rightFingers: 'rifle_main_right',
    leftFingers: 'forend_cup_left',
    magPalm: [0.024, -0.134, 0.116],
    rackPalm: [0.034, 0.056, -0.092],
    rackFwd: [-0.58, 0.18, 0.79],
    rackOut: [-0.30, -0.94, 0.12]
  },
  benelli_m4: {
    right: { palm: [-0.014, -0.092, -0.072], elbow: [-0.185, -0.335, -0.375], palmFwd: [0.04, 0.12, 0.992], palmOut: [0.99, 0.0, -0.12] },
    left: { palm: [0.014, -0.036, 0.278], elbow: [0.275, -0.340, -0.085], palmFwd: [-0.34, 0.16, 0.927], palmOut: [-0.26, 0.96, -0.08] },
    rightFingers: 'rifle_main_right',
    leftFingers: 'forend_cup_left',
    magPalm: [0.016, -0.072, 0.105],
    rackPalm: [0.028, 0.034, -0.035],
    rackFwd: [-0.55, 0.15, 0.82],
    rackOut: [-0.35, -0.93, 0.08]
  },
  mp5a3: {
    // mp5a3.glb shifted (0, -0.066, 0.065): rear grip z[-0.10..-0.06] y[-0.156..-0.087],
    // handguard z[0.12..0.22] x[-0.027..0.026], receiver z[-0.02..0.12] x[-0.029..0.028]
    right: { palm: [-0.012, -0.096, -0.058], elbow: [-0.210, -0.335, -0.345], palmFwd: [0.06, 0.22, 0.974], palmOut: [0.98, 0.0, -0.16] },
    left: { palm: [0.008, -0.044, 0.180], elbow: [0.275, -0.320, -0.095], palmFwd: [-0.20, 0.18, 0.963], palmOut: [-0.36, 0.92, -0.12] },
    rightFingers: 'rifle_main_right',
    leftFingers: 'foregrip_cclamp_left',
    magPalm: [0.024, -0.125, -0.046],
    rackPalm: [0.036, 0.022, 0.038],
    rackFwd: [-0.50, 0.14, 0.85],
    rackOut: [-0.62, -0.78, 0.08]
  },
  vector_45: {
    right: { palm: [-0.012, -0.076, -0.022], elbow: [-0.180, -0.325, -0.335], palmFwd: [0.04, 0.12, 0.992], palmOut: [0.99, 0.0, -0.10] },
    left: { palm: [0.014, -0.048, 0.178], elbow: [0.255, -0.330, -0.135], palmFwd: [-0.30, 0.14, 0.943], palmOut: [-0.28, 0.96, -0.06] },
    rightFingers: 'rifle_main_right',
    leftFingers: 'forend_cup_left',
    magPalm: [0.022, -0.105, 0.048],
    rackPalm: [0.032, 0.024, 0.035],
    rackFwd: [-0.52, 0.16, 0.84],
    rackOut: [-0.48, -0.87, 0.08]
  },
  remington_700: {
    right: { palm: [-0.014, -0.090, -0.056], elbow: [-0.185, -0.335, -0.365], palmFwd: [0.04, 0.12, 0.992], palmOut: [0.99, 0.0, -0.10] },
    left: { palm: [0.014, -0.042, 0.278], elbow: [0.275, -0.340, -0.085], palmFwd: [-0.34, 0.16, 0.927], palmOut: [-0.26, 0.96, -0.08] },
    rightFingers: 'rifle_main_right',
    leftFingers: 'forend_cup_left',
    magPalm: [0.020, -0.092, 0.068],
    rackPalm: [-0.034, 0.034, -0.015],
    rackFwd: [0.40, 0.12, 0.91],
    rackOut: [0.55, -0.82, -0.14]
  },
  glock17_sup: {
    right: { palm: [-0.024, -0.074, -0.026], elbow: [-0.310, -0.285, -0.275], palmFwd: [0.08, 0.22, 0.972], palmOut: [0.95, 0.14, -0.26] },
    left: { palm: [0.027, -0.052, 0.012], elbow: [0.320, -0.280, -0.250], palmFwd: [-0.14, 0.22, 0.965], palmOut: [-0.92, 0.34, -0.18] },
    rightFingers: 'pistol_main_right',
    leftFingers: 'pistol_thumbs_fwd_left',
    magPalm: [0.018, -0.095, -0.014],
    rackPalm: [0.022, 0.042, -0.022],
    rackFwd: [-0.35, 0.12, 0.93],
    rackOut: [-0.88, -0.45, 0.12]
  },
  tactical_pistol: {
    // tactical_pistol.glb shifted (0, -0.039, 0): grip y[-0.105..-0.015] z[-0.055..0.022], slide top y=0.0294 x[-0.014..0.017]
    // Authentic thumbs-forward wrap: right thumb sweeps diagonally across upper grip tang onto left thumb base; left thumb runs forward cleanly outside left slide!
    right: { palm: [-0.024, -0.078, -0.026], elbow: [-0.315, -0.285, -0.275], palmFwd: [0.08, 0.22, 0.972], palmOut: [0.95, 0.14, -0.26] },
    left: { palm: [0.027, -0.056, 0.012], elbow: [0.320, -0.280, -0.250], palmFwd: [-0.14, 0.22, 0.965], palmOut: [-0.92, 0.34, -0.18] },
    rightFingers: 'pistol_main_right',
    leftFingers: 'pistol_thumbs_fwd_left',
    magPalm: [0.018, -0.098, -0.016],
    rackPalm: [0.022, 0.032, -0.020],
    rackFwd: [-0.35, 0.12, 0.93],
    rackOut: [-0.88, -0.45, 0.12]
  },
  compound_bow: {
    // bowGlbScale=0.84, CANT=-0.2967, pivot=(0.068,0.021,0.038); riser grip world=(0.034,-0.014,0.038)
    right: { palm: [-0.018, -0.006, -0.010], elbow: [-0.320, -0.200, -0.320], palmFwd: [0.16, 0.08, 0.984], palmOut: [0.97, -0.08, -0.18] },
    left: { palm: [0.042, -0.038, 0.034], elbow: [0.325, -0.325, -0.235], palmFwd: [-0.14, 0.14, 0.980], palmOut: [-0.96, 0.18, -0.18] },
    rightFingers: 'bow_string_draw_right',
    leftFingers: 'bow_riser_left',
    magPalm: null,
    rackPalm: null
  },
  barbed_crowbar: {
    // Oriented so -Z J-hook claw points UP-FORWARD-LEFT, +Z straight handle sits at grip (0, -0.040, 0)
    right: { palm: [-0.010, -0.042, 0.002], elbow: [-0.250, -0.315, -0.285], palmFwd: [0.22, 0.34, 0.914], palmOut: [0.95, -0.10, -0.22] },
    left: { palm: [0.225, -0.155, 0.065], elbow: [0.365, -0.345, -0.215], palmFwd: [-0.32, 0.10, 0.942], palmOut: [-0.90, -0.34, 0.24] },
    rightFingers: 'crowbar_fist_right',
    leftFingers: 'relaxed_open_left',
    magPalm: null,
    rackPalm: null
  }
};

// Knife handle centered at (0, -0.002, -0.044), blade runs straight forward along +Z (rotated diagonally left-up during slash!)
const FPP_KNIFE_RIGHT: FppArmPoseSpec = {
  palm: [-0.010, -0.004, -0.044],
  elbow: [-0.240, -0.285, -0.305],
  palmFwd: [0.14, 0.22, 0.965],
  palmOut: [0.96, -0.08, -0.18]
};
const FPP_KNIFE_LEFT_GUARD: FppArmPoseSpec = {
  palm: [0.235, -0.150, 0.060],
  elbow: [0.375, -0.335, -0.215],
  palmFwd: [-0.30, 0.12, 0.946],
  palmOut: [-0.90, -0.34, 0.22]
};
// Heal auto-injector barrel centered at (0.0, 0.0, 0.0), orange plunger cap at y=+0.072; lowered natural left brace
const FPP_HEAL_RIGHT: FppArmPoseSpec = {
  palm: [-0.008, -0.004, 0.004],
  elbow: [-0.215, -0.285, -0.315],
  palmFwd: [0.20, 0.56, 0.804],
  palmOut: [0.94, -0.22, -0.16]
};
const FPP_HEAL_LEFT: FppArmPoseSpec = {
  palm: [0.165, -0.118, 0.042],
  elbow: [0.325, -0.325, -0.245],
  palmFwd: [-0.36, 0.14, 0.922],
  palmOut: [-0.88, -0.32, 0.26]
};
// Frag grenade body centered at (0.0, 0.008, 0.015), pull-ring at (+0.035, +0.056, +0.015)
const FPP_GRENADE_RIGHT: FppArmPoseSpec = {
  palm: [-0.012, 0.004, 0.008],
  elbow: [-0.235, -0.295, -0.295],
  palmFwd: [0.16, 0.34, 0.926],
  palmOut: [0.96, -0.14, -0.18]
};
// Left index finger curls directly onto steel pull-ring (+0.035, +0.056, +0.015)!
const FPP_GRENADE_LEFT_PIN: FppArmPoseSpec = {
  palm: [0.109, 0.046, 0.013],
  elbow: [0.305, -0.285, -0.235],
  palmFwd: [-0.36, 0.38, 0.852],
  palmOut: [-0.86, -0.42, 0.28]
};

function resolveHeroHandScale(sleeveHex: number, gloveHex: number): number {
  if (sleeveHex === 0xd8d5ce && gloveHex === 0x6b6352) return 0.83; // Clara (slim)
  if (sleeveHex === 0xe6edf2 && gloveHex === 0x1a686e) return 0.85; // Talia (slim)
  if (sleeveHex === 0x2b2320 && gloveHex === 0x383430) return 0.86; // Elena (slim)
  if (sleeveHex === 0x1a1e24 && gloveHex === 0x2c3138) return 0.94; // Leo
  if (sleeveHex === 0x4b525c && gloveHex === 0x35312c) return 1.05; // Jax (heavy)
  return 1.0; // Marcus baseline
}

/**
 * Normalizes a dark baked albedo texture into a cached 512×512 grayscale weave/grain map (mean ~0.86)
 * ONCE off the frame loop so per-hero tints (white hazmat, teal nitrile, orange/amber cuffs) stay vivid
 * on BOTH WebGL2 and WebGPURenderer without shader hacks or crushing Marcus's textures.
 */
function getNormalizedFppAlbedo(
  matName: string,
  origMap: THREE.Texture | null,
  maxAniso: number
): THREE.CanvasTexture | null {
  if (!origMap || !origMap.image || typeof document === 'undefined') return null;
  const cacheKey = origMap.uuid || matName;
  const cached = _normalizedFppAlbedoCache.get(cacheKey);
  if (cached) return cached;
  try {
    const size = 512;
    const canvas = document.createElement('canvas');
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;
    ctx.drawImage(origMap.image as CanvasImageSource, 0, 0, size, size);
    const imgData = ctx.getImageData(0, 0, size, size);
    const data = imgData.data;
    let sum = 0;
    const pxCount = size * size;
    for (let i = 0; i < data.length; i += 4) {
      sum += 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
    }
    const mean = Math.max(12, sum / Math.max(1, pxCount));
    const gain = THREE.MathUtils.clamp(218 / mean, 1.0, 5.5);
    for (let i = 0; i < data.length; i += 4) {
      const lum = 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
      const v = Math.min(255, Math.max(0, Math.round(lum * gain)));
      data[i] = v;
      data[i + 1] = v;
      data[i + 2] = v;
    }
    ctx.putImageData(imgData, 0, 0);
    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.flipY = origMap.flipY;
    tex.wrapS = origMap.wrapS;
    tex.wrapT = origMap.wrapT;
    tex.repeat.copy(origMap.repeat);
    tex.offset.copy(origMap.offset);
    tex.center.copy(origMap.center);
    tex.rotation = origMap.rotation;
    tex.anisotropy = maxAniso;
    tex.needsUpdate = true;
    _normalizedFppAlbedoCache.set(cacheKey, tex);
    return tex;
  } catch {
    return null;
  }
}

interface FppHandsController {
  root: THREE.Group;
  setAppearance: (sleeveHex: number, gloveHex: number, cuffHex: number) => void;
  update: (params: {
    weaponGroup: THREE.Group;
    knifeGroup: THREE.Group;
    healGroup: THREE.Group;
    grenadeThrowGroup: THREE.Group;
    magazine: THREE.Object3D | null;
    magDropY: number;
    magDropZ: number;
    reloadRack: number;
    isKnifeActive: boolean;
    isHealActive: boolean;
    healProgress: number;
    isGrenadeActive: boolean;
    grenadeProgress: number;
    isHeavyMelee: boolean;
    isSprinting: boolean;
    isAds: boolean;
    adsBlend: number;
    kickZ: number;
    reloadRatio: number;
    lhOffX: number;
    lhOffY: number;
    lhOffZ: number;
    bowDrawRightPosX: number;
    bowDrawRightPosY: number;
    bowDrawRightPosZ: number;
    bowCharge: number;
    holsterClamped: number;
  }) => void;
  dispose: () => void;
}

function findBoneBySuffix(root: THREE.Object3D, suffix: string): THREE.Bone | null {
  let found: THREE.Bone | null = null;
  root.traverse((obj) => {
    if (!found && (obj as THREE.Bone).isBone && obj.name.endsWith(suffix)) {
      found = obj as THREE.Bone;
    }
  });
  return found;
}

function createFppHandsController(
  masterScene: THREE.Group,
  weaponId: WeaponId,
  isMobile: boolean,
  maxAniso: number,
  initialSleeve: number,
  initialGlove: number,
  initialCuff: number
): FppHandsController | null {
  const cloned = SkeletonUtils.clone(masterScene) as THREE.Group;
  cloned.name = `fpp_hands_rig_${weaponId}`;

  const leftArm = findBoneBySuffix(cloned, 'LeftArm');
  const leftForeArm = findBoneBySuffix(cloned, 'LeftForeArm');
  const leftHand = findBoneBySuffix(cloned, 'LeftHand');
  const rightArm = findBoneBySuffix(cloned, 'RightArm');
  const rightForeArm = findBoneBySuffix(cloned, 'RightForeArm');
  const rightHand = findBoneBySuffix(cloned, 'RightHand');
  if (!leftArm || !leftForeArm || !leftHand || !rightArm || !rightForeArm || !rightHand) {
    return null;
  }

  const fingerRigs: { leftHand: HandFingerRig; rightHand: HandFingerRig } = buildHandFingerRigs(cloned);

  // Merge 17 SkinnedMesh primitives into 4 SkinnedMeshes grouped by material (4 DC total, 0 skinning loss!)
  const matGroups = new Map<string, THREE.SkinnedMesh[]>();
  cloned.traverse((obj) => {
    const sm = obj as THREE.SkinnedMesh;
    if (!sm.isSkinnedMesh) return;
    const mat = Array.isArray(sm.material) ? sm.material[0] : sm.material;
    const key = mat?.name || 'Mat_Hand_Glove';
    let list = matGroups.get(key);
    if (!list) {
      list = [];
      matGroups.set(key, list);
    }
    list.push(sm);
  });

  const zoneMats = new Map<string, { mat: THREE.MeshStandardMaterial; origMap: THREE.Texture | null }>();
  const mergedGeoms: THREE.BufferGeometry[] = [];
  const mergedContainer = new THREE.Group();
  mergedContainer.name = 'fpp_hands_merged_meshes';
  cloned.add(mergedContainer);

  for (const [matName, meshes] of matGroups.entries()) {
    const src = meshes[0];
    const srcMat = (Array.isArray(src.material) ? src.material[0] : src.material) as THREE.MeshStandardMaterial;
    let clonedMat: THREE.MeshStandardMaterial;
    // Preserve MeshStandardMaterial downgrade on mobile WebGL2 while keeping full MeshPhysicalMaterial on desktop!
    if (isMobile && (srcMat as THREE.MeshPhysicalMaterial).isMeshPhysicalMaterial) {
      clonedMat = new THREE.MeshStandardMaterial({
        name: matName,
        color: srcMat.color.clone(),
        map: srcMat.map ?? null,
        normalMap: srcMat.normalMap ?? null,
        normalScale: srcMat.normalScale.clone(),
        roughnessMap: srcMat.roughnessMap ?? null,
        roughness: srcMat.roughness,
        metalnessMap: srcMat.metalnessMap ?? null,
        metalness: srcMat.metalness,
        aoMap: srcMat.aoMap ?? null,
        aoMapIntensity: srcMat.aoMapIntensity,
        envMapIntensity: srcMat.envMapIntensity,
        side: srcMat.side
      });
    } else {
      clonedMat = srcMat.clone();
      clonedMat.name = matName;
    }
    clonedMat.userData.sharedMaterial = false;
    if (clonedMat.map) clonedMat.map.anisotropy = maxAniso;
    if (clonedMat.normalMap) clonedMat.normalMap.anisotropy = maxAniso;
    if (clonedMat.roughnessMap) clonedMat.roughnessMap.anisotropy = maxAniso;
    if (clonedMat.metalnessMap) clonedMat.metalnessMap.anisotropy = maxAniso;
    if (clonedMat.aoMap) clonedMat.aoMap.anisotropy = maxAniso;
    zoneMats.set(matName, { mat: clonedMat, origMap: srcMat.map ?? null });

    let merged: THREE.BufferGeometry | null = null;
    if (meshes.length > 1) {
      const copies = meshes.map((m) => {
        if (matName === 'Mat_FPP_Sleeve' && m.name.includes('Left')) {
          return extendSleeveGeometry(m.geometry, m.skeleton, m.bindMatrix, 'Left', 0.44);
        }
        if (matName === 'Mat_FPP_Sleeve' && m.name.includes('Right')) {
          return extendSleeveGeometry(m.geometry, m.skeleton, m.bindMatrix, 'Right', 0.44);
        }
        return m.geometry.clone();
      });
      merged = mergeGeometries(copies, false);
      for (const c of copies) c.dispose();
    }
    if (merged) {
      mergedGeoms.push(merged);
      const mergedSm = new THREE.SkinnedMesh(merged, clonedMat);
      mergedSm.name = `fpp_merged_${matName}`;
      mergedSm.bindMode = src.bindMode;
      mergedSm.bind(src.skeleton, src.bindMatrix.clone());
      mergedSm.frustumCulled = false;
      mergedSm.castShadow = false;
      mergedSm.receiveShadow = false;
      mergedContainer.add(mergedSm);
      for (const old of meshes) {
        old.parent?.remove(old);
      }
    } else {
      for (const old of meshes) {
        old.material = clonedMat;
        old.frustumCulled = false;
        old.castShadow = false;
        old.receiveShadow = false;
      }
    }
  }

  // Cache static inverse parent matrices once at identity root so per-frame arm placement is 0-alloc & camera-independent
  cloned.position.set(0, 0, 0);
  cloned.rotation.set(0, 0, 0);
  cloned.scale.set(1, 1, 1);
  cloned.updateMatrixWorld(true);
  const lArmInvM = leftArm.matrixWorld.clone().invert();
  const rArmInvM = rightArm.matrixWorld.clone().invert();
  const lArmInvQ = new THREE.Quaternion();
  const rArmInvQ = new THREE.Quaternion();
  leftArm.getWorldQuaternion(lArmInvQ).invert();
  rightArm.getWorldQuaternion(rArmInvQ).invert();

  let handScale = 1.0;

  const applyArmPoseFromPalmAnchor = (
    foreArm: THREE.Bone,
    hand: THREE.Bone,
    armInvM: THREE.Matrix4,
    armInvQ: THREE.Quaternion,
    anchorMat: THREE.Matrix4,
    palmX: number,
    palmY: number,
    palmZ: number,
    elbowX: number,
    elbowY: number,
    elbowZ: number,
    pFwdX: number,
    pFwdY: number,
    pFwdZ: number,
    pOutX: number,
    pOutY: number,
    pOutZ: number
  ) => {
    _fppPalm.set(palmX, palmY, palmZ).applyMatrix4(anchorMat);
    _fppElbow.set(elbowX, elbowY, elbowZ).applyMatrix4(anchorMat);
    _fppPalmFwd.set(pFwdX, pFwdY, pFwdZ).transformDirection(anchorMat);
    _fppPalmOut.set(pOutX, pOutY, pOutZ).transformDirection(anchorMat);

    // Orthonormal hand basis (+Y = wrist->knuckle, +Z = palm inner face normal, +X = Y × Z)
    _fppBy.copy(_fppPalmFwd).normalize();
    const proj = _fppPalmOut.dot(_fppBy);
    _fppBz.copy(_fppPalmOut).addScaledVector(_fppBy, -proj);
    if (_fppBz.lengthSq() < 1e-6) _fppBz.set(0, 1, 0);
    _fppBz.normalize();
    _fppBx.crossVectors(_fppBy, _fppBz).normalize();
    _fppBasisM.makeBasis(_fppBx, _fppBy, _fppBz);
    _fppHandQ.setFromRotationMatrix(_fppBasisM);

    // Exact wrist position offset backward from palm center by measured 0.072m * handScale along bone +Y!
    _fppWrist.copy(_fppPalm).addScaledVector(_fppBy, -_fppPalmOffset * handScale);

    // Forearm basis (+Y_fore points elbow -> wrist, +Z aligned to palm normal to prevent wrist cuff twist)
    _fppForeDir.subVectors(_fppWrist, _fppElbow);
    if (_fppForeDir.lengthSq() < 1e-6) _fppForeDir.set(0, 0, 1);
    _fppForeDir.normalize();
    _fppForePos.copy(_fppWrist).addScaledVector(_fppForeDir, -_fppForeLen * handScale);

    _fppBy.copy(_fppForeDir);
    const fProj = _fppBz.dot(_fppBy);
    _fppBz.addScaledVector(_fppBy, -fProj);
    if (_fppBz.lengthSq() < 1e-6) _fppBz.set(0, 1, 0);
    _fppBz.normalize();
    _fppBx.crossVectors(_fppBy, _fppBz).normalize();
    _fppBasisM.makeBasis(_fppBx, _fppBy, _fppBz);
    _fppForeQ.setFromRotationMatrix(_fppBasisM);

    // Transform forearm TRS into static parent *Arm local space (0 heap allocs!)
    foreArm.position.copy(_fppForePos).applyMatrix4(armInvM);
    foreArm.quaternion.copy(armInvQ).multiply(_fppForeQ);
    _fppTmpScale.setScalar(handScale);
    foreArm.scale.copy(_fppTmpScale);
    // Relative hand orientation preserves exact world wrist orientation regardless of forearm angle
    hand.quaternion.copy(_fppForeQ).invert().multiply(_fppHandQ);
  };

  const hideArm = (foreArm: THREE.Bone, armInvM: THREE.Matrix4) => {
    foreArm.position.copy(_fppHiddenPos).applyMatrix4(armInvM);
    foreArm.scale.copy(_fppZeroScale);
  };

  const setAppearance = (sleeveHex: number, gloveHex: number, cuffHex: number) => {
    handScale = resolveHeroHandScale(sleeveHex, gloveHex);
    const sleeveZone = zoneMats.get('Mat_FPP_Sleeve');
    if (sleeveZone) {
      if (sleeveHex === 0x2a3946 && sleeveZone.origMap) {
        sleeveZone.mat.map = sleeveZone.origMap;
        sleeveZone.mat.color.setHex(0xffffff);
      } else {
        const norm = getNormalizedFppAlbedo('Mat_FPP_Sleeve', sleeveZone.origMap, maxAniso);
        sleeveZone.mat.map = norm;
        sleeveZone.mat.color.setHex(sleeveHex);
      }
      sleeveZone.mat.needsUpdate = true;
    }
    const gloveZone = zoneMats.get('Mat_Hand_Glove');
    if (gloveZone) {
      const gm = gloveZone.mat as THREE.MeshStandardMaterial & { clearcoat?: number; clearcoatRoughness?: number };
      if (gloveHex === 0x252a30 && gloveZone.origMap) {
        gloveZone.mat.map = gloveZone.origMap;
        gloveZone.mat.color.setHex(0xffffff);
      } else {
        const norm = getNormalizedFppAlbedo('Mat_Hand_Glove', gloveZone.origMap, maxAniso);
        gloveZone.mat.map = norm;
        // Clara's 0x6b6352 blows out to chalky light gray after 4.68x albedo normalization; deepen to matte dark olive-charcoal leather!
        gloveZone.mat.color.setHex(gloveHex === 0x6b6352 ? 0x3a3731 : gloveHex);
      }
      if (gloveHex === 0x1a686e) {
        // Subtle matte-teal surgical nitrile gloss for Talia (keep MeshStandardMaterial on mobile!)
        gloveZone.mat.roughness = isMobile ? 0.52 : 0.44;
        gloveZone.mat.normalScale.set(0.68, 0.68);
        gloveZone.mat.aoMapIntensity = 1.0;
        gloveZone.mat.envMapIntensity = 1.0;
        if ('clearcoat' in gm) gm.clearcoat = 0.05;
      } else if (gloveHex === 0x6b6352) {
        gloveZone.mat.roughness = 1.0;
        gloveZone.mat.normalScale.set(0.92, 0.92);
        gloveZone.mat.aoMapIntensity = 1.25;
        gloveZone.mat.envMapIntensity = 0.50;
        if ('clearcoat' in gm) gm.clearcoat = 0.0;
      } else {
        gloveZone.mat.roughness = 1.0;
        gloveZone.mat.normalScale.set(0.68, 0.68);
        gloveZone.mat.aoMapIntensity = 1.0;
        gloveZone.mat.envMapIntensity = 1.0;
        if ('clearcoat' in gm) gm.clearcoat = 0.05;
      }
      gloveZone.mat.needsUpdate = true;
    }
    const cuffZone = zoneMats.get('Mat_Hand_Cuff');
    if (cuffZone) {
      if ((cuffHex === 0x4b5743 || cuffHex === 0x22262c) && cuffZone.origMap) {
        cuffZone.mat.map = cuffZone.origMap;
        cuffZone.mat.color.setHex(0xffffff);
      } else {
        const norm = getNormalizedFppAlbedo('Mat_Hand_Cuff', cuffZone.origMap, maxAniso);
        cuffZone.mat.map = norm;
        cuffZone.mat.color.setHex(cuffHex === 0x9e9585 ? 0x454139 : cuffHex);
      }
      if (cuffHex === 0x9e9585) {
        cuffZone.mat.normalScale.set(0.95, 0.95);
        cuffZone.mat.envMapIntensity = 0.58;
      } else {
        cuffZone.mat.normalScale.set(0.75, 0.75);
        cuffZone.mat.envMapIntensity = 1.0;
      }
      cuffZone.mat.needsUpdate = true;
    }
  };

  setAppearance(initialSleeve, initialGlove, initialCuff);
  const layout = FPP_PALM_LAYOUTS[weaponId];
  const isPistol = weaponId === 'glock17_sup' || weaponId === 'tactical_pistol';
  const isBow = weaponId === 'compound_bow';
  const isCrowbar = weaponId === 'barbed_crowbar';

  const applyDisciplineR = () => {
    const idx = fingerRigs.rightHand.index;
    if (idx.b1) {
      _fppTmpEuler.set(18 * _fppDeg2Rad, 0, -4 * _fppDeg2Rad, 'XYZ');
      _fppTmpQ.setFromEuler(_fppTmpEuler);
      idx.b1.quaternion.copy(idx.neutral1).multiply(_fppTmpQ);
    }
    if (idx.b2) {
      _fppTmpEuler.set(22 * _fppDeg2Rad, 0, 0, 'XYZ');
      _fppTmpQ.setFromEuler(_fppTmpEuler);
      idx.b2.quaternion.copy(idx.neutral2).multiply(_fppTmpQ);
    }
    if (idx.b3) {
      _fppTmpEuler.set(12 * _fppDeg2Rad, 0, 0, 'XYZ');
      _fppTmpQ.setFromEuler(_fppTmpEuler);
      idx.b3.quaternion.copy(idx.neutral3).multiply(_fppTmpQ);
    }
  };

  const update: FppHandsController['update'] = (s) => {
    if (s.holsterClamped >= 0.92 && !s.isKnifeActive && !s.isHealActive && !s.isGrenadeActive) {
      cloned.visible = false;
      return;
    }
    cloned.visible = true;

    if (s.isHealActive) {
      s.healGroup.updateMatrix();
      _fppMat.copy(s.healGroup.matrix);
      const plunge = s.healProgress > 0.32 && s.healProgress < 0.68 ? Math.sin(((s.healProgress - 0.32) / 0.36) * Math.PI) : 0;
      applyArmPoseFromPalmAnchor(
        rightForeArm, rightHand, rArmInvM, rArmInvQ, _fppMat,
        FPP_HEAL_RIGHT.palm[0], FPP_HEAL_RIGHT.palm[1] - plunge * 0.014, FPP_HEAL_RIGHT.palm[2],
        FPP_HEAL_RIGHT.elbow[0], FPP_HEAL_RIGHT.elbow[1], FPP_HEAL_RIGHT.elbow[2],
        FPP_HEAL_RIGHT.palmFwd[0], FPP_HEAL_RIGHT.palmFwd[1], FPP_HEAL_RIGHT.palmFwd[2],
        FPP_HEAL_RIGHT.palmOut[0], FPP_HEAL_RIGHT.palmOut[1], FPP_HEAL_RIGHT.palmOut[2]
      );
      applyArmPoseFromPalmAnchor(
        leftForeArm, leftHand, lArmInvM, lArmInvQ, _fppMat,
        FPP_HEAL_LEFT.palm[0], FPP_HEAL_LEFT.palm[1], FPP_HEAL_LEFT.palm[2],
        FPP_HEAL_LEFT.elbow[0], FPP_HEAL_LEFT.elbow[1], FPP_HEAL_LEFT.elbow[2],
        FPP_HEAL_LEFT.palmFwd[0], FPP_HEAL_LEFT.palmFwd[1], FPP_HEAL_LEFT.palmFwd[2],
        FPP_HEAL_LEFT.palmOut[0], FPP_HEAL_LEFT.palmOut[1], FPP_HEAL_LEFT.palmOut[2]
      );
      applyFppHandPreset(fingerRigs.rightHand, 'injector_grip_right', 1.0);
      if (plunge > 0.01) {
        const tp = FPP_FINGER_PRESETS.injector_grip_right ?? FINGER_PRESETS.injector_grip_right;
        applyThumbPose(
          fingerRigs.rightHand.thumb,
          [tp.thumb1[0] + plunge * 4, tp.thumb1[1], tp.thumb1[2] + plunge * 4],
          tp.thumb2X + plunge * 8,
          tp.thumb3X + plunge * 6,
          1.0
        );
      }
      applyFppHandPreset(fingerRigs.leftHand, 'relaxed_open_left', 1.0);
      return;
    }

    if (s.isGrenadeActive) {
      s.grenadeThrowGroup.updateMatrix();
      _fppMat.copy(s.grenadeThrowGroup.matrix);
      applyArmPoseFromPalmAnchor(
        rightForeArm, rightHand, rArmInvM, rArmInvQ, _fppMat,
        FPP_GRENADE_RIGHT.palm[0], FPP_GRENADE_RIGHT.palm[1], FPP_GRENADE_RIGHT.palm[2],
        FPP_GRENADE_RIGHT.elbow[0], FPP_GRENADE_RIGHT.elbow[1], FPP_GRENADE_RIGHT.elbow[2],
        FPP_GRENADE_RIGHT.palmFwd[0], FPP_GRENADE_RIGHT.palmFwd[1], FPP_GRENADE_RIGHT.palmFwd[2],
        FPP_GRENADE_RIGHT.palmOut[0], FPP_GRENADE_RIGHT.palmOut[1], FPP_GRENADE_RIGHT.palmOut[2]
      );
      applyFppHandPreset(
        fingerRigs.rightHand,
        s.grenadeProgress < 0.50 ? 'grenade_hold_right' : 'relaxed_open_right',
        1.0
      );
      if (s.grenadeProgress < 0.48) {
        const pullOut = s.grenadeProgress > 0.38 ? smootherstep01((s.grenadeProgress - 0.38) / 0.10) : 0;
        applyArmPoseFromPalmAnchor(
          leftForeArm, leftHand, lArmInvM, lArmInvQ, _fppMat,
          FPP_GRENADE_LEFT_PIN.palm[0] + pullOut * 0.05,
          FPP_GRENADE_LEFT_PIN.palm[1] - pullOut * 0.02,
          FPP_GRENADE_LEFT_PIN.palm[2],
          FPP_GRENADE_LEFT_PIN.elbow[0], FPP_GRENADE_LEFT_PIN.elbow[1], FPP_GRENADE_LEFT_PIN.elbow[2],
          FPP_GRENADE_LEFT_PIN.palmFwd[0], FPP_GRENADE_LEFT_PIN.palmFwd[1], FPP_GRENADE_LEFT_PIN.palmFwd[2],
          FPP_GRENADE_LEFT_PIN.palmOut[0], FPP_GRENADE_LEFT_PIN.palmOut[1], FPP_GRENADE_LEFT_PIN.palmOut[2]
        );
        applyFppAnglesDirect(fingerRigs.leftHand, FPP_GRENADE_PIN_HOOK_LEFT, 1.0);
      } else {
        hideArm(leftForeArm, lArmInvM);
      }
      return;
    }

    if (s.isKnifeActive) {
      s.knifeGroup.updateMatrix();
      _fppMat.copy(s.knifeGroup.matrix);
      applyArmPoseFromPalmAnchor(
        rightForeArm, rightHand, rArmInvM, rArmInvQ, _fppMat,
        FPP_KNIFE_RIGHT.palm[0], FPP_KNIFE_RIGHT.palm[1], FPP_KNIFE_RIGHT.palm[2],
        FPP_KNIFE_RIGHT.elbow[0], FPP_KNIFE_RIGHT.elbow[1], FPP_KNIFE_RIGHT.elbow[2],
        FPP_KNIFE_RIGHT.palmFwd[0], FPP_KNIFE_RIGHT.palmFwd[1], FPP_KNIFE_RIGHT.palmFwd[2],
        FPP_KNIFE_RIGHT.palmOut[0], FPP_KNIFE_RIGHT.palmOut[1], FPP_KNIFE_RIGHT.palmOut[2]
      );
      applyArmPoseFromPalmAnchor(
        leftForeArm, leftHand, lArmInvM, lArmInvQ, _fppMat,
        FPP_KNIFE_LEFT_GUARD.palm[0], FPP_KNIFE_LEFT_GUARD.palm[1], FPP_KNIFE_LEFT_GUARD.palm[2],
        FPP_KNIFE_LEFT_GUARD.elbow[0], FPP_KNIFE_LEFT_GUARD.elbow[1], FPP_KNIFE_LEFT_GUARD.elbow[2],
        FPP_KNIFE_LEFT_GUARD.palmFwd[0], FPP_KNIFE_LEFT_GUARD.palmFwd[1], FPP_KNIFE_LEFT_GUARD.palmFwd[2],
        FPP_KNIFE_LEFT_GUARD.palmOut[0], FPP_KNIFE_LEFT_GUARD.palmOut[1], FPP_KNIFE_LEFT_GUARD.palmOut[2]
      );
      applyFppHandPreset(fingerRigs.rightHand, 'crowbar_fist_right', 1.0);
      applyFppHandPreset(fingerRigs.leftHand, 'relaxed_open_left', 1.0);
      return;
    }

    // Active Weapon Mode (Rifle/SMG/Shotgun/Sniper/Pistol/Bow/Crowbar)
    s.weaponGroup.updateMatrix();
    _fppMat.copy(s.weaponGroup.matrix);

    if (isBow) {
      const rw = layout.right;
      const idleAdsTuck = s.adsBlend * (1.0 - s.bowCharge);
      applyArmPoseFromPalmAnchor(
        rightForeArm, rightHand, rArmInvM, rArmInvQ, _fppMat,
        s.bowDrawRightPosX + rw.palm[0] - 0.095 * idleAdsTuck,
        s.bowDrawRightPosY + rw.palm[1] - 0.052 * idleAdsTuck,
        s.bowDrawRightPosZ + rw.palm[2] + 0.018 * idleAdsTuck,
        rw.elbow[0] + Math.min(0, s.bowDrawRightPosX) * 0.45 - 0.08 * s.adsBlend,
        rw.elbow[1] - 0.09 * s.adsBlend,
        rw.elbow[2] + (s.bowDrawRightPosZ + 0.058) * 0.55 + 0.04 * s.adsBlend,
        rw.palmFwd[0], rw.palmFwd[1], rw.palmFwd[2],
        rw.palmOut[0], rw.palmOut[1], rw.palmOut[2]
      );
      if (layout.left) {
        applyArmPoseFromPalmAnchor(
          leftForeArm, leftHand, lArmInvM, lArmInvQ, _fppMat,
          layout.left.palm[0], layout.left.palm[1], layout.left.palm[2],
          layout.left.elbow[0], layout.left.elbow[1], layout.left.elbow[2],
          layout.left.palmFwd[0], layout.left.palmFwd[1], layout.left.palmFwd[2],
          layout.left.palmOut[0], layout.left.palmOut[1], layout.left.palmOut[2]
        );
      }
      applyFppHandPreset(fingerRigs.leftHand, 'bow_riser_left', 1.0);
      if (s.bowCharge < 0.08 && s.kickZ > 0.002) {
        applyFppHandPreset(fingerRigs.rightHand, 'bow_release_right', 1.0);
      } else {
        applyBlendedFppHandPresets(fingerRigs.rightHand, 'bow_ready_right', 'bow_string_draw_right', s.bowCharge);
      }
      return;
    }

    const rw = layout.right;
    applyArmPoseFromPalmAnchor(
      rightForeArm, rightHand, rArmInvM, rArmInvQ, _fppMat,
      rw.palm[0], rw.palm[1], rw.palm[2],
      rw.elbow[0], rw.elbow[1], rw.elbow[2],
      rw.palmFwd[0], rw.palmFwd[1], rw.palmFwd[2],
      rw.palmOut[0], rw.palmOut[1], rw.palmOut[2]
    );
    applyFppHandPreset(fingerRigs.rightHand, layout.rightFingers, 1.0);
    if (!isCrowbar) {
      if (s.reloadRatio > 0 || s.isSprinting) {
        applyDisciplineR();
      } else if (s.kickZ > 0.004) {
        applyChainCurl(fingerRigs.rightHand.index, isPistol ? 38 : 40, isPistol ? 60 : 66, isPistol ? 40 : 42, 1.0);
      } else if (s.isAds) {
        if (isPistol) {
          applyChainCurl(fingerRigs.rightHand.index, 58, 76, 48, 1.0);
        } else {
          applyChainCurl(fingerRigs.rightHand.index, 28, 46, 24, 1.0);
        }
      }
    }

    if (layout.left) {
      const lw = layout.left;
      let px = lw.palm[0];
      let py = lw.palm[1];
      let pz = lw.palm[2];
      let ex = lw.elbow[0];
      let ey = lw.elbow[1];
      let ez = lw.elbow[2];
      let fx = lw.palmFwd[0];
      let fy = lw.palmFwd[1];
      let fz = lw.palmFwd[2];
      let ox = lw.palmOut[0];
      let oy = lw.palmOut[1];
      let oz = lw.palmOut[2];
      let leftPreset: FingerPresetId = layout.leftFingers;

      if (isCrowbar) {
        if (s.isHeavyMelee) {
          // Two-handed heavy overhead smash gripping shaft below right hand
          px = -0.012;
          py = -0.105;
          pz = -0.018;
          ex = 0.225;
          ey = -0.295;
          ez = -0.225;
          fx = -0.24;
          fy = 0.30;
          fz = 0.92;
          ox = -0.94;
          oy = -0.12;
          oz = -0.22;
          leftPreset = 'mag_grip_left';
        }
      } else if (s.reloadRatio > 0) {
        if (weaponId === 'benelli_m4') {
          px = lw.palm[0] + s.lhOffX;
          py = lw.palm[1] + s.lhOffY;
          pz = lw.palm[2] + s.lhOffZ;
          ex = lw.elbow[0] + s.lhOffX * 0.45;
          ey = lw.elbow[1] + s.lhOffY * 0.25;
          ez = lw.elbow[2] + s.lhOffZ * 0.35;
          leftPreset = s.reloadRatio > 0.16 && s.reloadRatio < 0.82 ? 'shell_pinch_left' : layout.leftFingers;
        } else if (layout.magPalm && layout.rackPalm) {
          const m = layout.magPalm;
          const rk = layout.rackPalm;
          const rkF = layout.rackFwd ?? lw.palmFwd;
          const rkO = layout.rackOut ?? lw.palmOut;
          const mgF0 = -0.16, mgF1 = 0.22, mgF2 = 0.96;
          const mgO0 = -0.95, mgO1 = 0.14, mgO2 = -0.20;
          const liveMagX = s.magazine ? s.magazine.position.x : 0;
          const liveMagY = s.magazine ? s.magazine.position.y : 0;
          const liveMagZ = s.magazine ? s.magazine.position.z : 0;

          if (s.reloadRatio > 0.84) {
            // Smooth reach from idle forend -> seated magazine body
            const u = smootherstep01((1.0 - s.reloadRatio) / 0.16);
            px = THREE.MathUtils.lerp(lw.palm[0], m[0], u);
            py = THREE.MathUtils.lerp(lw.palm[1], m[1], u);
            pz = THREE.MathUtils.lerp(lw.palm[2], m[2], u);
            ex = THREE.MathUtils.lerp(lw.elbow[0], 0.240, u);
            ey = THREE.MathUtils.lerp(lw.elbow[1], -0.320, u);
            ez = THREE.MathUtils.lerp(lw.elbow[2], -0.145, u);
            fx = THREE.MathUtils.lerp(lw.palmFwd[0], mgF0, u);
            fy = THREE.MathUtils.lerp(lw.palmFwd[1], mgF1, u);
            fz = THREE.MathUtils.lerp(lw.palmFwd[2], mgF2, u);
            ox = THREE.MathUtils.lerp(lw.palmOut[0], mgO0, u);
            oy = THREE.MathUtils.lerp(lw.palmOut[1], mgO1, u);
            oz = THREE.MathUtils.lerp(lw.palmOut[2], mgO2, u);
            leftPreset = u > 0.45 ? (isPistol ? 'pistol_mag_pinch_left' : 'mag_grip_left') : layout.leftFingers;
          } else if (s.reloadRatio > 0.24) {
            // LOCK left palm directly onto the live moving Magazine mesh during drop & fresh insert!
            const p = 1.0 - s.reloadRatio;
            const followY = p >= 0.44 && p < 0.56 ? s.magDropY : liveMagY;
            const followZ = p >= 0.44 && p < 0.56 ? s.magDropZ : liveMagZ;
            px = m[0] + liveMagX;
            py = m[1] + followY;
            pz = m[2] + followZ;
            ex = 0.240;
            ey = -0.320 + followY * 0.45;
            ez = -0.145 + followZ * 0.35;
            fx = mgF0; fy = mgF1; fz = mgF2;
            ox = mgO0; oy = mgO1; oz = mgO2;
            leftPreset = isPistol ? 'pistol_mag_pinch_left' : 'mag_grip_left';
          } else if (s.reloadRatio > 0.16) {
            // Smooth C1 arc UP from seated magwell -> T-charging handle / slide rack!
            const u = smootherstep01((0.24 - s.reloadRatio) / 0.08);
            px = THREE.MathUtils.lerp(m[0], rk[0], u);
            py = THREE.MathUtils.lerp(m[1], rk[1], u);
            pz = THREE.MathUtils.lerp(m[2], rk[2] - s.reloadRack, u);
            ex = THREE.MathUtils.lerp(0.240, 0.245, u);
            ey = THREE.MathUtils.lerp(-0.320, -0.215, u);
            ez = THREE.MathUtils.lerp(-0.145, -0.265, u);
            fx = THREE.MathUtils.lerp(mgF0, rkF[0], u);
            fy = THREE.MathUtils.lerp(mgF1, rkF[1], u);
            fz = THREE.MathUtils.lerp(mgF2, rkF[2], u);
            ox = THREE.MathUtils.lerp(mgO0, rkO[0], u);
            oy = THREE.MathUtils.lerp(mgO1, rkO[1], u);
            oz = THREE.MathUtils.lerp(mgO2, rkO[2], u);
            leftPreset = 'bolt_rack_hook_left';
          } else if (s.reloadRatio > 0.08) {
            // Hold & pull T-charging handle / bolt rearward cleanly!
            px = rk[0];
            py = rk[1];
            pz = rk[2] - s.reloadRack;
            ex = 0.245;
            ey = -0.215;
            ez = -0.265;
            fx = rkF[0]; fy = rkF[1]; fz = rkF[2];
            ox = rkO[0]; oy = rkO[1]; oz = rkO[2];
            leftPreset = 'bolt_rack_hook_left';
          } else {
            // Smooth return from T-charging handle -> idle handguard grip
            const u = smootherstep01((0.08 - s.reloadRatio) / 0.08);
            px = THREE.MathUtils.lerp(rk[0], lw.palm[0], u);
            py = THREE.MathUtils.lerp(rk[1], lw.palm[1], u);
            pz = THREE.MathUtils.lerp(rk[2] - s.reloadRack, lw.palm[2], u);
            ex = THREE.MathUtils.lerp(0.245, lw.elbow[0], u);
            ey = THREE.MathUtils.lerp(-0.215, lw.elbow[1], u);
            ez = THREE.MathUtils.lerp(-0.265, lw.elbow[2], u);
            fx = THREE.MathUtils.lerp(rkF[0], lw.palmFwd[0], u);
            fy = THREE.MathUtils.lerp(rkF[1], lw.palmFwd[1], u);
            fz = THREE.MathUtils.lerp(rkF[2], lw.palmFwd[2], u);
            ox = THREE.MathUtils.lerp(rkO[0], lw.palmOut[0], u);
            oy = THREE.MathUtils.lerp(rkO[1], lw.palmOut[1], u);
            oz = THREE.MathUtils.lerp(rkO[2], lw.palmOut[2], u);
            leftPreset = u > 0.5 ? layout.leftFingers : 'bolt_rack_hook_left';
          }
        }
      }

      applyArmPoseFromPalmAnchor(
        leftForeArm, leftHand, lArmInvM, lArmInvQ, _fppMat,
        px, py, pz,
        ex, ey, ez,
        fx, fy, fz,
        ox, oy, oz
      );
      applyFppHandPreset(fingerRigs.leftHand, leftPreset, 1.0);
    } else {
      hideArm(leftForeArm, lArmInvM);
    }
  };

  const dispose = () => {
    cloned.parent?.remove(cloned);
    for (const g of mergedGeoms) g.dispose();
    for (const entry of zoneMats.values()) {
      entry.mat.dispose();
    }
    zoneMats.clear();
  };

  return { root: cloned, setAppearance, update, dispose };
}

/**
 * Builds a draw-call-budgeted AAA First-Person Weapon Viewmodel:
 * - Mounts real cached weapon GLBs (`assets/models/weapons/${weaponId}.glb`) when available, with seamless procedural fallback
 * - Desktop: 3 distinct 1024px MeshPhysicalMaterial hand zones (glove, ripstop sleeve w/ sheen, carbon-kevlar knuckle clearcoat) + maxAnisotropy
 * - Mobile: single dual-zone 256×512 PBR MeshStandardMaterial (0 extra draw calls)
 * - Exact NDC `(0.000, 0.000)` ADS sight calibration, upward recoil kick, C1-continuous reloads, & holster/grenade motion!
 */
export function buildDetailedFpsViewmodel(
  weaponId: WeaponId,
  sleeveColorHex = 0x2d332d,
  gloveColorHex = 0x2a2f36,
  cuffColorHex?: number,
  assets?: AssetLoader
): FpsWeaponRig {
  const isMobile = detectMobileDevice();
  const maxAniso = isMobile ? 1 : (assets?.getMaxAnisotropy?.() ?? 1);
  if (!cachedFlashTex) cachedFlashTex = createStarFlashTexture();
  if (!cachedHoloTex) cachedHoloTex = createHoloReticleTexture();
  if (!cachedMicroDotTex) cachedMicroDotTex = createMicroRedDotTexture();
  if (!cachedMilDotTex) cachedMilDotTex = createSniperMilDotTexture();
  if (!cachedGunmetalMaps) cachedGunmetalMaps = createGunmetalPBRMaps(isMobile, maxAniso);
  if (isMobile) {
    if (!cachedFabricMaps) cachedFabricMaps = createFabricPBRMaps();
  } else {
    if (!cachedDesktopGloveMaps) cachedDesktopGloveMaps = createDesktopHandZoneMaps('glove', maxAniso);
    if (!cachedDesktopSleeveMaps) cachedDesktopSleeveMaps = createDesktopHandZoneMaps('sleeve', maxAniso);
    if (!cachedDesktopKnuckleMaps) cachedDesktopKnuckleMaps = createDesktopHandZoneMaps('knuckle', maxAniso);
  }
  activeViewmodelRigCount++;

  const glbWeaponModel =
    assets?.instantiatePropFromCache(`assets/models/weapons/${weaponId}.glb`, undefined, {
      castShadow: false,
      receiveShadow: false
    }) ?? null;
  const hasGlbWeapon = glbWeaponModel !== null;

  const root = new THREE.Group();
  root.name = `fps_viewmodel_${weaponId}`;

  // Weapon pivot group (dips cleanly out of view during FPS Melee Knife Slash, Heal, Holster, or Grenade Throw!)
  const weaponGroup = new THREE.Group();
  weaponGroup.name = 'weapon_body';
  root.add(weaponGroup);

  // Vertex-colored realistic matte-black parkerized/anodized tactical PBR palette
  const STEEL = 0x343b44;
  const DARK_STEEL = 0x1b2027;
  const MATTE_BLACK = 0x12151a;
  const POLYMER = 0x1e2329;
  const FDE = weaponId === 'benelli_m4' ? 0x3a4048 : weaponId === 'mp5a3' ? 0x2f353d : 0x7c6a50;
  const OD_CHASSIS = 0x3b4434;
  const SHELL_RED = 0x9e2520;
  const BRASS = 0xc9a04c;
  const PEQ_LED = 0x42ff82;
  const KNIFE_BLADE = 0x2a3038;
  const KNIFE_EDGE = 0xdce6f0;
  const CARBON = 0x191d23;
  const FLETCH_CYAN = 0x38d8ff;
  const LENS_TINT = 0x2b6e90;

  const weaponMat: THREE.MeshStandardMaterial = isMobile
    ? new THREE.MeshStandardMaterial({
        map: cachedGunmetalMaps.map,
        normalMap: cachedGunmetalMaps.normalMap,
        normalScale: new THREE.Vector2(0.45, 0.45),
        roughnessMap: cachedGunmetalMaps.roughnessMap,
        color: 0xffffff,
        vertexColors: true,
        roughness: 1.0,
        metalness: 0.58
      })
    : new THREE.MeshPhysicalMaterial({
        map: cachedGunmetalMaps.map,
        normalMap: cachedGunmetalMaps.normalMap,
        normalScale: new THREE.Vector2(0.62, 0.62),
        roughnessMap: cachedGunmetalMaps.roughnessMap,
        color: 0xffffff,
        vertexColors: true,
        roughness: 1.0,
        metalness: 0.72,
        specularIntensity: 0.92,
        clearcoat: 0.08,
        clearcoatRoughness: 0.42
      });

  const splitHandGroups = !isMobile;
  const handsMat: THREE.Material | THREE.Material[] = isMobile
    ? new THREE.MeshStandardMaterial({
        map: cachedFabricMaps!.map,
        normalMap: cachedFabricMaps!.normalMap,
        normalScale: new THREE.Vector2(0.68, 0.68),
        roughnessMap: cachedFabricMaps!.roughnessMap,
        color: 0xffffff,
        vertexColors: true,
        roughness: 1.0,
        metalness: 0.1
      })
    : [
        // 0: Matte pebbled leather / nitrile tactical glove
        new THREE.MeshPhysicalMaterial({
          map: cachedDesktopGloveMaps!.map,
          normalMap: cachedDesktopGloveMaps!.normalMap,
          normalScale: new THREE.Vector2(0.75, 0.75),
          roughnessMap: cachedDesktopGloveMaps!.roughnessMap,
          color: 0xffffff,
          vertexColors: true,
          roughness: 1.0,
          metalness: 0.04,
          specularIntensity: 0.65,
          clearcoat: 0.14,
          clearcoatRoughness: 0.52
        }),
        // 1: Woven ballistic ripstop sleeve + cuff
        new THREE.MeshPhysicalMaterial({
          map: cachedDesktopSleeveMaps!.map,
          normalMap: cachedDesktopSleeveMaps!.normalMap,
          normalScale: new THREE.Vector2(0.78, 0.78),
          roughnessMap: cachedDesktopSleeveMaps!.roughnessMap,
          color: 0xffffff,
          vertexColors: true,
          roughness: 1.0,
          metalness: 0.02,
          sheen: 0.18,
          sheenRoughness: 0.88,
          sheenColor: new THREE.Color(sleeveColorHex).multiplyScalar(0.55).lerp(new THREE.Color(0x3a463f), 0.45)
        }),
        // 2: Molded twill carbon-kevlar knuckle armor
        new THREE.MeshPhysicalMaterial({
          map: cachedDesktopKnuckleMaps!.map,
          normalMap: cachedDesktopKnuckleMaps!.normalMap,
          normalScale: new THREE.Vector2(0.85, 0.85),
          roughnessMap: cachedDesktopKnuckleMaps!.roughnessMap,
          color: 0xffffff,
          vertexColors: true,
          roughness: 1.0,
          metalness: 0.35,
          clearcoat: 0.72,
          clearcoatRoughness: 0.22
        })
      ];

  const staticWeaponParts: THREE.BufferGeometry[] = [];
  const staticHandsParts: TaggedHandPart[] = [];
  const leftSupportHandParts: TaggedHandPart[] = [];
  let activeHandTarget: TaggedHandPart[] = staticHandsParts;
  const isArticulatedFirearm = weaponId !== 'compound_bow' && weaponId !== 'barbed_crowbar';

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
    activeHandTarget.push({
      geom: xf(geom, px, py, pz, rx, ry, rz, 0xffffff, sx, sy, sz),
      role,
      shade
    });
  };

  /**
   * Analytically aligned gloved wrist bridge + closed-end pleated tactical cuff + wrist Velcro strap + smooth 20-segment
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
    targetList?: TaggedHandPart[]
  ) => {
    const destList =
      targetList ?? (isArticulatedFirearm && elbowX > 0.05 ? leftSupportHandParts : staticHandsParts);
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
    destList.push({
      geom: xfQuat(wristGeom, _armPos, _xfQuat, 0xffffff),
      role: 0,
      shade: 0.92
    });

    // 1b. Molded tactical Velcro wrist retention strap (role 3 = carbon/kevlar contrast band!)
    const strapGeom = new THREE.CylinderGeometry(cuffR0 * 0.99, cuffR0 * 1.01, 0.014, 18);
    _armPos.copy(_armStart).addScaledVector(_armDir, -0.024);
    destList.push({
      geom: xfQuat(strapGeom, _armPos, _xfQuat, 0xffffff),
      role: 3,
      shade: 0.95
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
    destList.push({
      geom: xfQuat(cuffGeom, _armPos, _xfQuat, 0xffffff),
      role: 1,
      shade: 0.96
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
    destList.push({
      geom: xfQuat(sleeveGeom, _armPos, _xfQuat, 0xffffff),
      role: 2,
      shade: 1.0
    });
  };

  /**
   * Sculpted right trigger-hand gripping a rifle/shotgun/SMG pistol grip (-wx = screen right).
   * Features rounded palm heel, molded carbon knuckle guard (role 3), curled gripping fingers, indexed trigger finger & thumb!
   */
  const pushSculptedRightGripHand = (
    px: number,
    py: number,
    pz: number,
    gripPitch: number
  ) => {
    // Contoured palm wrapping right flank & backstrap of pistol grip
    pushHand(makeRoundedBox(0.036, 0.06, 0.056, 0.011, 4), px - 0.008, py, pz - 0.004, gripPitch, 0, 0.08, 0, 1, 1, 1, 0.98);
    // Molded carbon/Kevlar knuckle armor plate across right outer knuckles (role 3!)
    pushHand(makeChamferedBox(0.013, 0.045, 0.023, 0.004), px - 0.0225, py + 0.004, pz + 0.014, gripPitch, 0, 0.08, 3, 1, 1, 1, 1.05);
    // Curved upper hand web against receiver tang
    pushHand(new THREE.CapsuleGeometry(0.013, 0.022, 6, 14), px + 0.001, py + 0.032, pz - 0.016, 0.32, 0, Math.PI * 0.5, 0, 1, 1, 0.88, 0.92);
    // Trigger finger reaching cleanly along right side toward trigger
    pushHand(new THREE.CapsuleGeometry(0.0062, 0.032, 5, 12), px - 0.016, py + 0.025, pz + 0.038, Math.PI * 0.46, 0, 0.06, 0, 1, 1, 1, 0.96);
    // 3 wrapped gripping fingers (middle, ring, pinky) curled cleanly around front strap
    pushHand(new THREE.CapsuleGeometry(0.007, 0.03, 5, 12), px + 0.002, py + 0.008, pz + 0.024, 0.08, 0.06, Math.PI * 0.5, 0, 1, 1, 1, 0.86);
    pushHand(new THREE.CapsuleGeometry(0.0068, 0.029, 5, 12), px + 0.002, py - 0.008, pz + 0.02, 0.08, 0.05, Math.PI * 0.5, 0, 1, 1, 1, 0.82);
    pushHand(new THREE.CapsuleGeometry(0.0062, 0.026, 5, 12), px + 0.001, py - 0.023, pz + 0.015, 0.08, 0.04, Math.PI * 0.5, 0, 1, 1, 1, 0.78);
    // Wrapped thumb resting on left selector side of grip
    pushHand(new THREE.CapsuleGeometry(0.0074, 0.026, 6, 14), px + 0.016, py + 0.022, pz + 0.005, Math.PI * 0.42, 0, -0.18, 0, 1, 1, 1, 0.9);
  };

  /**
   * Sculpted left support hand (C-clamp forend wrap, +wx = screen left) with contoured palm,
   * molded carbon knuckle armor (role 3), 4 curled under-handguard fingers, and articulated thumb on left rail!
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
    const prevTarget = activeHandTarget;
    if (isArticulatedFirearm) {
      activeHandTarget = leftSupportHandParts;
    }
    // Contoured palm cradling left/bottom of handguard
    pushHand(makeRoundedBox(0.046, 0.044, 0.066, 0.012, 4), px, py, pz, rx, ry, 0, 0, 1, 1, 1, 0.98);
    // Molded outer carbon knuckle protector on left side of hand (role 3!)
    pushHand(makeChamferedBox(0.013, 0.027, 0.048, 0.004), px + 0.0205, py - 0.004, pz + 0.004, rx, ry, 0, 3, 1, 1, 1, 1.05);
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
    activeHandTarget = prevTarget;
  };

  let muzzleX = 0;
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

  // Barbed-Wire Crowbar two-handed Heavy Smash left support arm (0 DC unless smashing!)
  let crowbarHeavyLeftArmMesh: THREE.Mesh | null = null;
  let crowbarHeavyLeftRoles: Uint8Array | null = null;
  let crowbarHeavyLeftShades: Float32Array | null = null;

  // Compound Bow animated 3D bowstring mesh, nocked carbon arrow & right archery draw hand!
  let bowStringMesh: THREE.Mesh | null = null;
  let bowArrowMesh: THREE.Mesh | null = null;
  let bowDrawRightHandMesh: THREE.Mesh | null = null;
  let bowDrawRightRoles: Uint8Array | null = null;
  let bowDrawRightShades: Float32Array | null = null;
  let bowUpperCamX = 0;
  let bowUpperCamY = 0.43;
  let bowUpperCamZ = -0.067;
  let bowLowerCamX = 0;
  let bowLowerCamY = -0.43;
  let bowLowerCamZ = -0.067;
  // Exact arrow rest / nock vector for Compound Bow
  let bowNockBaseX = 0.044;
  let bowNockBaseY = 0.024;
  let bowNockBaseZ = -0.068;
  let bowRestX = 0.044;
  let bowRestY = 0.028;
  let bowRestZ = 0.072;
  const bowArrowDir = new THREE.Vector3(-0.04, 0.025, 1).normalize();

  if (weaponId === 'm4a1') {
    // =========================================================================
    // M4A1 SOPMOD CARBINE — Real GLB when cached + Sculpted Procedural Fallback,
    // Crisp Beveled EOTech EXPS3 Holographic Sight & Aligned Muzzle Marker!
    // =========================================================================
    // Lower-1/3 cowitness above m4a1.glb front sight post (y=0.0967): red dot at 0.122 clears post by ~25.3mm!
    opticY = hasGlbWeapon ? 0.122 : 0.094;
    opticZ = 0.015;
    sightLocalX = 0;
    sightLocalY = opticY;
    sightLocalZ = opticZ;
    sightAnchorParent = weaponGroup;
    sightAnchorLocalX = sightLocalX;
    sightAnchorLocalY = sightLocalY;
    sightAnchorLocalZ = sightLocalZ;
    // Clear SOPMOD receiver/charging handle cleanly past near=0.08m clip plane & match ref_m4a1_fpp_ads framing!
    adsZ = hasGlbWeapon ? -0.275 : -0.305;
    hipX = 0.155;
    hipY = -0.145;
    hipZ = -0.495;
    muzzleX = hasGlbWeapon ? 0.002 : 0;
    muzzleZ = hasGlbWeapon ? 0.615 : 0.67;
    muzzleY = 0.018;

    const hw = 0.042;
    const hh = 0.036;
    const hd = 0.056;
    const wall = 0.0038;
    const innerHalfH = hh * 0.5 - wall * 0.5; // 0.0161m exact top/bottom aperture symmetry

    if (hasGlbWeapon && glbWeaponModel) {
      glbWeaponModel.name = 'fps_glb_m4a1';
      glbWeaponModel.position.set(0, -0.046, 0.03);
      weaponGroup.add(glbWeaponModel);
      magazine = glbWeaponModel.getObjectByName('Magazine') ?? null;
      slideOrBolt = glbWeaponModel.getObjectByName('Bolt') ?? null;
      slideBaseZ = slideOrBolt ? slideOrBolt.position.z : 0;
      // Sleek beveled rounded-arch EOTech EXPS3 hood + flush QD riser pedestal down to flat-top rail (y = 0.054m)
      const hoodOuterW = 0.046;
      const hoodOuterH = 0.040;
      const hoodInnerW = 0.035;
      const hoodInnerH = 0.029;
      const hoodBottomY = opticY - hoodOuterH * 0.5;
      const railTopY = 0.054;
      const riserH = Math.max(0.014, hoodBottomY - railTopY + 0.004);
      const riserMidY = railTopY + riserH * 0.5 - 0.002;
      staticWeaponParts.push(
        // Solid lower-1/3 QD riser pedestal + clamp base flush on Picatinny rail
        xf(makeChamferedBox(0.034, riserH, hd + 0.008, 0.0025), 0, riserMidY, opticZ, 0, 0, 0, DARK_STEEL),
        xf(makeChamferedBox(hw + 0.005, 0.011, hd + 0.006, 0.0028), 0, hoodBottomY + 0.001, opticZ, 0, 0, 0, MATTE_BLACK),
        // Front transverse battery compartment cylinder & rear button bezel (ref_m4a1_fpp_ads silhouette)
        xf(new THREE.CylinderGeometry(0.0078, 0.0078, hw + 0.008, 18), 0, hoodBottomY + 0.001, opticZ + hd * 0.50, 0, 0, Math.PI / 2, DARK_STEEL),
        xf(makeChamferedBox(0.006, 0.007, 0.009, 0.0012), -0.009, hoodBottomY + 0.002, opticZ - hd * 0.51, 0, 0, 0, STEEL),
        xf(makeChamferedBox(0.006, 0.007, 0.009, 0.0012), 0.009, hoodBottomY + 0.002, opticZ - hd * 0.51, 0, 0, 0, STEEL),
        xf(new THREE.CylinderGeometry(0.0038, 0.0038, 0.006, 12), 0, hoodBottomY + 0.004, opticZ - hd * 0.51, Math.PI / 2, 0, 0, STEEL),
        // Smooth beveled rounded-rectangle protective EOTech hood (0 extra DC!)
        xf(makeRoundedOpticHood(hoodOuterW, hoodOuterH, 0.009, hoodInnerW, hoodInnerH, 0.0055, hd, 0.0016), 0, opticY, opticZ, 0, 0, 0, MATTE_BLACK),
        // Subtle inner machined frame step catching rim light
        xf(makeRoundedOpticHood(hoodInnerW + 0.004, hoodInnerH + 0.004, 0.0065, hoodInnerW - 0.0005, hoodInnerH - 0.0005, 0.005, hd * 0.25, 0.0006), 0, opticY, opticZ - hd * 0.30, 0, 0, 0, DARK_STEEL)
      );
    } else {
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
      staticWeaponParts.push(
        xf(makeChamferedBox(hw + 0.006, 0.02, hd + 0.014, 0.0035), 0, opticY - innerHalfH - 0.01, opticZ + 0.006, 0, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.029, 0.014, hd + 0.004, 0.003), 0, 0.051, opticZ + 0.004, 0, 0, 0, DARK_STEEL),
        xf(new THREE.CylinderGeometry(0.0082, 0.0082, hw + 0.01, 18), 0, opticY - innerHalfH - 0.01, opticZ + hd * 0.52, 0, 0, Math.PI / 2, DARK_STEEL),
        xf(makeChamferedBox(0.004, 0.0065, 0.007, 0.001), hw * 0.5 + 0.004, opticY - innerHalfH - 0.009, opticZ - 0.012, 0, 0, 0, STEEL),
        xf(makeChamferedBox(0.004, 0.0065, 0.007, 0.001), hw * 0.5 + 0.004, opticY - innerHalfH - 0.009, opticZ - 0.002, 0, 0, 0, STEEL),
        xf(makeChamferedBox(0.005, 0.008, 0.022, 0.0015), hw * 0.5 + 0.002, 0.053, opticZ + 0.004, 0, 0, 0, STEEL),
        xf(makeChamferedBox(wall, hh, hd, 0.0012), -hw * 0.5, opticY, opticZ, 0, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(wall, hh, hd, 0.0012), hw * 0.5, opticY, opticZ, 0, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(hw + wall, wall, hd, 0.0012), 0, opticY + hh * 0.5, opticZ, 0, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(hw + 0.008, 0.005, 0.012, 0.0015), 0, opticY + hh * 0.5 + 0.002, opticZ + hd * 0.42, 0, 0, 0, DARK_STEEL),
        xf(makeChamferedBox(0.002, hh - 0.004, 0.008, 0.0006), -hw * 0.5 + 0.0012, opticY, opticZ - hd * 0.36, 0, 0, 0, DARK_STEEL),
        xf(makeChamferedBox(0.002, hh - 0.004, 0.008, 0.0006), hw * 0.5 - 0.0012, opticY, opticZ - hd * 0.36, 0, 0, 0, DARK_STEEL)
      );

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
    }

    magDropDirY = -0.14;
    magDropDirZ = 0.012;

    const holoMat = new THREE.MeshBasicMaterial({
      map: cachedHoloTex,
      transparent: true,
      opacity: 0.96,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide
    });
    reticleMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(hasGlbWeapon ? 0.031 : hw * 0.88, hasGlbWeapon ? 0.025 : innerHalfH * 1.94),
      holoMat
    );
    reticleMesh.position.set(0, opticY, opticZ);
    reticleMesh.rotation.y = Math.PI;
    reticleMesh.castShadow = false;
    reticleMesh.receiveShadow = false;
    weaponGroup.add(reticleMesh);

    // Sculpted tactical gloved hands + analytically aligned wrist->cuff->sleeve chains (zero floating cuffs!)
    pushSculptedRightGripHand(-0.006, -0.076, -0.096, -0.26);
    pushSculptedSupportHand(0.014, -0.044, 0.25, 0.12, -0.2, 0.029, 0.008, 0.245);
    pushAlignedArmChain(-0.016, -0.096, -0.112, -0.155, -0.32, -0.35, 0.028, 0.03, 0.046, 0.029, 0.04, 0.39);
    pushAlignedArmChain(0.028, -0.056, 0.228, 0.24, -0.335, -0.08, 0.029, 0.031, 0.048, 0.03, 0.041, 0.41);
  } else if (weaponId === 'benelli_m4') {
    // =========================================================================
    // BENELLI M4 SUPER 90 — Real GLB when cached + Sculpted Procedural Fallback,
    // Glowing Fiber-Optic Front Bead & Exact Ghost-Ring Alignment!
    // =========================================================================
    opticY = hasGlbWeapon ? 0.082 : 0.06;
    opticZ = -0.055;
    sightLocalX = 0;
    sightLocalY = opticY;
    sightLocalZ = hasGlbWeapon ? 0.63 : 0.616;
    sightAnchorParent = weaponGroup;
    sightAnchorLocalX = sightLocalX;
    sightAnchorLocalY = sightLocalY;
    sightAnchorLocalZ = sightLocalZ;
    adsZ = -0.26;
    hipX = 0.21;
    hipY = -0.2;
    hipZ = -0.46;
    muzzleX = hasGlbWeapon ? 0.007 : 0;
    muzzleZ = hasGlbWeapon ? 0.652 : 0.7;
    muzzleY = 0.02;

    if (hasGlbWeapon && glbWeaponModel) {
      glbWeaponModel.name = 'fps_glb_benelli_m4';
      glbWeaponModel.position.set(0, -0.022, 0.02);
      weaponGroup.add(glbWeaponModel);
    } else {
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
      for (let fz = 0.165; fz <= 0.355; fz += 0.026) {
        staticWeaponParts.push(
          xf(makeChamferedBox(0.051, 0.038, 0.008, 0.002), 0, -0.016, fz, 0, 0, 0, MATTE_BLACK)
        );
      }
      for (let vz = 0.18; vz <= 0.56; vz += 0.055) {
        staticWeaponParts.push(
          xf(makeChamferedBox(0.006, 0.005, 0.014, 0.001), 0, 0.034, vz, 0, 0, 0, DARK_STEEL)
        );
      }
      for (let rz = -0.025; rz <= 0.1; rz += 0.024) {
        staticWeaponParts.push(
          xf(makeChamferedBox(0.022, 0.005, 0.011, 0.0012), 0, 0.037, rz, 0, 0, 0, MATTE_BLACK)
        );
      }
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
    }

    // Crisp bright glowing RED fiber-optic front bead aligned dead-center at (0, opticY, sightLocalZ) — 1 DC!
    const beadGeom = mergeAndDispose([
      xf(new THREE.SphereGeometry(0.003, 16, 12), 0, opticY, sightLocalZ, 0, 0, 0, 0xff3b30),
      xf(new THREE.CylinderGeometry(0.002, 0.002, 0.016, 16), 0, opticY, sightLocalZ + 0.008, Math.PI / 2, 0, 0, 0xff5a4a)
    ]);
    const beadMat = new THREE.MeshBasicMaterial({ vertexColors: true });
    const frontBeadMesh = new THREE.Mesh(beadGeom, beadMat);
    frontBeadMesh.castShadow = false;
    frontBeadMesh.receiveShadow = false;
    weaponGroup.add(frontBeadMesh);

    // Sculpted shotgun hands + analytically aligned wrist->cuff->sleeve chains (zero floating cuffs!)
    pushSculptedRightGripHand(-0.006, -0.072, -0.115, -0.26);
    pushSculptedSupportHand(0.014, -0.032, 0.26, 0.1, -0.18, 0.028, 0.004, 0.25);
    pushAlignedArmChain(-0.016, -0.092, -0.131, -0.155, -0.32, -0.365, 0.028, 0.03, 0.046, 0.029, 0.04, 0.39);
    pushAlignedArmChain(0.028, -0.044, 0.238, 0.24, -0.335, -0.075, 0.029, 0.031, 0.048, 0.03, 0.041, 0.41);
  } else if (weaponId === 'mp5a3') {
    // =========================================================================
    // HK MP5A3 SMG — Real GLB when cached + Sculpted Procedural Fallback,
    // Reticle Centered Inside Smooth Beveled Micro-Reflex Housing & Physical Mag/Bolt!
    // =========================================================================
    opticY = hasGlbWeapon ? 0.082 : 0.076;
    opticZ = hasGlbWeapon ? -0.012 : 0.015;
    sightLocalX = 0;
    sightLocalY = opticY;
    sightLocalZ = opticZ;
    sightAnchorParent = weaponGroup;
    sightAnchorLocalX = sightLocalX;
    sightAnchorLocalY = sightLocalY;
    sightAnchorLocalZ = sightLocalZ;
    adsZ = hasGlbWeapon ? -0.235 : -0.225;
    hipX = 0.16;
    hipY = -0.155;
    hipZ = -0.43;
    muzzleX = 0;
    muzzleZ = hasGlbWeapon ? 0.46 : 0.47;
    muzzleY = hasGlbWeapon ? 0.022 : 0.006;

    if (hasGlbWeapon && glbWeaponModel) {
      // mp5a3.glb's integrated low-poly reflex hood (182 tris, rawY > 0.118, rawZ ∈ [-0.125..-0.045]) has jagged
      // asymmetric rims once the lens panes are stripped. Remove the entire low-poly hood on a cloned geometry
      // and seat a smooth beveled circular-arched Micro-Reflex housing flush onto the receiver top (y = 0.0518)!
      glbWeaponModel.name = 'fps_glb_mp5a3';
      glbWeaponModel.position.set(0, -0.066, 0.065);
      const mp5Body = glbWeaponModel.getObjectByName('weapon_mp5a3') as THREE.Mesh | undefined;
      if (mp5Body && mp5Body.isMesh && mp5Body.geometry?.index) {
        const gClone = mp5Body.geometry.clone();
        const posAttr = gClone.getAttribute('position');
        const idxArr = gClone.index!.array;
        const kept: number[] = [];
        for (let t = 0; t < idxArr.length; t += 3) {
          const i0 = idxArr[t];
          const i1 = idxArr[t + 1];
          const i2 = idxArr[t + 2];
          const y0 = posAttr.getY(i0);
          const y1 = posAttr.getY(i1);
          const y2 = posAttr.getY(i2);
          const my = (y0 + y1 + y2) / 3;
          const maxY = Math.max(y0, y1, y2);
          const mz = (posAttr.getZ(i0) + posAttr.getZ(i1) + posAttr.getZ(i2)) / 3;
          const isLegacyHoodTri = (my > 0.118 || maxY > 0.1142) && mz > -0.128 && mz < -0.045;
          if (!isLegacyHoodTri) {
            kept.push(i0, i1, i2);
          }
        }
        if (kept.length < idxArr.length) {
          gClone.setIndex(kept);
          gClone.userData.sharedGeometry = false;
          mp5Body.geometry = gClone;
          mp5Body.userData.sharedGeometry = false;
        } else {
          gClone.dispose();
        }
      }
      // Flush low-profile claw mount adapter + smooth circular-arch beveled Micro-Reflex housing (0 extra DC!)
      staticWeaponParts.push(
        xf(makeChamferedBox(0.036, 0.016, 0.072, 0.0025), 0, 0.056, opticZ - 0.004, 0, 0, 0, DARK_STEEL),
        xf(makeChamferedBox(0.040, 0.008, 0.042, 0.002), 0, opticY - 0.0185, opticZ, 0, 0, 0, MATTE_BLACK),
        xf(new THREE.CylinderGeometry(0.0045, 0.0045, 0.006, 16), -0.020, opticY - 0.018, opticZ + 0.004, 0, 0, Math.PI / 2, STEEL),
        xf(makeArchedReflexHood(0.021, 0.0162, 0.0165, 0.032, 0.0014), 0, opticY, opticZ, 0, 0, 0, MATTE_BLACK)
      );
      weaponGroup.add(glbWeaponModel);
      magazine = glbWeaponModel.getObjectByName('Magazine') ?? null;
      slideOrBolt = glbWeaponModel.getObjectByName('Bolt') ?? null;
      slideBaseZ = slideOrBolt ? slideOrBolt.position.z : 0;
    } else {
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
    }

    magDropDirY = -0.14;
    magDropDirZ = hasGlbWeapon ? -0.018 : 0.055;

    const microDotMat = new THREE.MeshBasicMaterial({
      map: cachedMicroDotTex,
      transparent: true,
      opacity: 0.98,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide
    });
    reticleMesh = new THREE.Mesh(new THREE.PlaneGeometry(0.026, 0.022), microDotMat);
    reticleMesh.position.set(0, opticY, opticZ);
    reticleMesh.rotation.y = Math.PI;
    reticleMesh.castShadow = false;
    reticleMesh.receiveShadow = false;
    weaponGroup.add(reticleMesh);

    // Sculpted tactical SMG hands + analytically aligned wrist->cuff->sleeve chains (zero floating cuffs!)
    pushSculptedRightGripHand(-0.006, -0.07, -0.065, -0.24);
    pushSculptedSupportHand(0.012, -0.028, 0.21, 0.12, -0.2, 0.026, 0.006, 0.21);
    pushAlignedArmChain(-0.016, -0.09, -0.081, -0.15, -0.315, -0.325, 0.027, 0.029, 0.046, 0.029, 0.04, 0.39);
    pushAlignedArmChain(0.026, -0.04, 0.188, 0.225, -0.31, -0.105, 0.028, 0.03, 0.046, 0.03, 0.041, 0.4);
  } else if (weaponId === 'vector_45') {
    // =========================================================================
    // KRISS VECTOR .45 ACP — Real GLB when cached + Sculpted Procedural Fallback,
    // Rail-Flush Micro-Dot Sight Alignment & Physical Mag/Bolt!
    // =========================================================================
    opticY = hasGlbWeapon ? 0.064 : 0.078;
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
    muzzleX = hasGlbWeapon ? 0.002 : 0;
    muzzleZ = hasGlbWeapon ? 0.415 : 0.39;
    muzzleY = hasGlbWeapon ? 0.008 : -0.022;

    const VECTOR_ACCENT = 0xa99678; // Crisp two-tone Alpine-FDE tactical Super-V housing panels

    if (hasGlbWeapon && glbWeaponModel) {
      // Flat-top GLB rail sits at gy=+0.0734 -> with y=-0.032, rail top = +0.0414m -> riser+base seated DEAD-FLUSH!
      glbWeaponModel.name = 'fps_glb_vector_45';
      glbWeaponModel.position.set(0, -0.032, -0.02);
      weaponGroup.add(glbWeaponModel);
      magazine = glbWeaponModel.getObjectByName('Magazine') ?? null;
      slideOrBolt = glbWeaponModel.getObjectByName('Bolt') ?? null;
      slideBaseZ = slideOrBolt ? slideOrBolt.position.z : 0;
      // Sleek beveled open micro-reflex frame + Picatinny QD clamp riser biting flush into upper rail (y=0.0414m)!
      staticWeaponParts.push(
        xf(makeChamferedBox(0.028, 0.009, 0.042, 0.0018), 0, opticY - 0.0215, opticZ, 0, 0, 0, DARK_STEEL),
        xf(makeChamferedBox(0.036, 0.006, 0.038, 0.0018), 0, opticY - 0.016, opticZ, 0, 0, 0, DARK_STEEL),
        xf(makeChamferedBox(0.0028, 0.0288, 0.023, 0.0008), -0.018, opticY, opticZ, 0, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.0028, 0.0288, 0.023, 0.0008), 0.018, opticY, opticZ, 0, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.0388, 0.0028, 0.023, 0.0008), 0, opticY + 0.0144, opticZ, 0, 0, 0, MATTE_BLACK)
      );
    } else {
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
    }

    magDropDirY = -0.22;
    magDropDirZ = 0.055;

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

    // Sculpted tactical Vector hands + analytically aligned wrist->cuff->sleeve chains (zero floating cuffs!)
    pushSculptedRightGripHand(-0.006, -0.058, -0.065, -0.24);
    pushSculptedSupportHand(0.012, -0.042, 0.155, 0.14, -0.18, 0.027, 0.002, 0.155);
    pushAlignedArmChain(-0.016, -0.078, -0.081, -0.15, -0.305, -0.325, 0.027, 0.029, 0.046, 0.029, 0.04, 0.39);
    pushAlignedArmChain(0.026, -0.054, 0.133, 0.22, -0.315, -0.135, 0.028, 0.03, 0.046, 0.03, 0.041, 0.4);
  } else if (weaponId === 'glock17_sup') {
    // =========================================================================
    // SUPPRESSED GLOCK-17 — Real GLB when cached + Sculpted Procedural Fallback,
    // Suppressor-Height 3-Dot Glowing Green Tritium Sights & Muzzle Calibration!
    // =========================================================================
    opticY = hasGlbWeapon ? 0.044 : 0.0385;
    opticZ = -0.032;
    sightLocalX = 0;
    sightLocalY = opticY;
    sightLocalZ = hasGlbWeapon ? 0.165 : 0.1285;
    adsZ = -0.38;
    hipX = 0.19;
    hipY = -0.18;
    hipZ = -0.39;
    muzzleX = 0;
    muzzleZ = hasGlbWeapon ? 0.345 : 0.35;
    muzzleY = 0.015;

    if (hasGlbWeapon && glbWeaponModel) {
      glbWeaponModel.name = 'fps_glb_glock17_sup';
      glbWeaponModel.position.set(0, -0.008, 0.0);
      weaponGroup.add(glbWeaponModel);
      magazine = glbWeaponModel.getObjectByName('Magazine') ?? null;
      slideOrBolt = glbWeaponModel.getObjectByName('Slide') ?? null;
      slideBaseZ = slideOrBolt ? slideOrBolt.position.z : 0;
      sightAnchorParent = weaponGroup;
      sightAnchorLocalX = 0;
      sightAnchorLocalY = opticY;
      sightAnchorLocalZ = sightLocalZ;

      // Suppressor-height steel sight blades seated firmly into GLB slide top (y=0.0370 after -0.008 shift)
      // so the 3 glowing green tritium dots never float in mid-air (0 extra draw calls via staticWeaponParts)!
      staticWeaponParts.push(
        // Rear dovetail base + left/right notched blades flanking rear tritium dots at (x=±0.0074, y=0.044, z=-0.038)
        xf(makeChamferedBox(0.0215, 0.0055, 0.011, 0.001), 0, 0.0365, -0.0315, 0, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.0058, 0.0108, 0.010, 0.0009), 0.0074, 0.0418, -0.0315, 0, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.0058, 0.0108, 0.010, 0.0009), -0.0074, 0.0418, -0.0315, 0, 0, 0, MATTE_BLACK),
        // Front suppressor-height steel post blade seated behind/under front tritium dot at (0, 0.044, sightLocalZ)
        xf(makeChamferedBox(0.0068, 0.0040, 0.012, 0.0008), 0, 0.0362, sightLocalZ + 0.0065, 0, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.0044, 0.0118, 0.010, 0.0007), 0, 0.0416, sightLocalZ + 0.0065, 0, 0, 0, MATTE_BLACK)
      );

      // Suppressor-height 3-Dot Glowing Green Tritium Sights seated flush on the rear/front sight blades!
      const tritiumGeom = mergeAndDispose([
        xf(new THREE.SphereGeometry(0.00145, 14, 10), 0.0074, opticY, -0.0372, 0, 0, 0, 0x38ff88),
        xf(new THREE.SphereGeometry(0.00145, 14, 10), -0.0074, opticY, -0.0372, 0, 0, 0, 0x38ff88),
        xf(new THREE.SphereGeometry(0.00175, 14, 10), 0.0, opticY, sightLocalZ + 0.0010, 0, 0, 0, 0x66ffaa)
      ]);
      const tritiumMesh = new THREE.Mesh(tritiumGeom, new THREE.MeshBasicMaterial({ vertexColors: true }));
      tritiumMesh.castShadow = false;
      tritiumMesh.receiveShadow = false;
      weaponGroup.add(tritiumMesh);
    } else {
      staticWeaponParts.push(
        xf(makeChamferedBox(0.019, 0.017, 0.095, 0.0025), 0, 0.015, 0.055, 0, 0, 0, DARK_STEEL),
        xf(new THREE.CylinderGeometry(0.0085, 0.0085, 0.026, 18), 0, 0.015, 0.15, Math.PI / 2, 0, 0, BRASS),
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
        xf(makeChamferedBox(0.027, 0.019, 0.178, 0.0038), 0, -0.0055, 0.048, 0, 0, 0, POLYMER),
        xf(makeRoundedBox(0.025, 0.011, 0.032, 0.004, 3), 0, -0.0055, -0.044, 0, 0, 0, POLYMER),
        xf(makeRoundedBox(0.0275, 0.112, 0.045, 0.0075, 4), 0, -0.064, -0.026, -0.24, 0, 0, POLYMER),
        xf(makeChamferedBox(0.032, 0.012, 0.05, 0.003), 0, -0.117, -0.039, -0.24, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.012, 0.0055, 0.048, 0.0015), 0, -0.032, 0.022, 0, 0, 0, POLYMER),
        xf(makeChamferedBox(0.012, 0.022, 0.0058, 0.0015), 0, -0.022, 0.044, 0, 0, 0, POLYMER),
        xf(makeChamferedBox(0.0046, 0.017, 0.005, 0.001), 0, -0.021, 0.018, 0.28, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.029, 0.0045, 0.014, 0.001), 0, 0.002, 0.012, 0, 0, 0, DARK_STEEL),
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
      for (const pz of [0.068, 0.084, 0.1, 0.116]) {
        staticWeaponParts.push(
          xf(makeChamferedBox(0.021, 0.0038, 0.006, 0.0008), 0, -0.016, pz, 0, 0, 0, MATTE_BLACK)
        );
      }

      slideBaseZ = 0.05;
      const slideParts: THREE.BufferGeometry[] = [
        xf(makeChamferedBox(0.0272, 0.024, 0.186, 0.0042), 0, 0.0, 0, 0, 0, 0, STEEL),
        xf(makeChamferedBox(0.0175, 0.0024, 0.18, 0.0008), 0, 0.0122, 0, 0, 0, 0, DARK_STEEL),
        xf(makeChamferedBox(0.017, 0.0155, 0.0026, 0.0008), 0, -0.001, -0.0928, 0, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.0026, 0.0095, 0.036, 0.0007), -0.0132, 0.004, 0.016, 0, 0, 0, DARK_STEEL),
        xf(makeChamferedBox(0.0048, 0.0135, 0.012, 0.001), 0.0074, 0.0195, -0.082, 0, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.0048, 0.0135, 0.012, 0.001), -0.0074, 0.0195, -0.082, 0, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.02, 0.004, 0.012, 0.001), 0, 0.0145, -0.082, 0, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.0034, 0.013, 0.012, 0.0008), 0, 0.019, 0.084, 0, 0, 0, MATTE_BLACK)
      ];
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

      sightAnchorParent = slideOrBolt;
      sightAnchorLocalX = 0.0;
      sightAnchorLocalY = 0.0225;
      sightAnchorLocalZ = 0.0785;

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
        xf(new THREE.CylinderGeometry(0.0045, 0.0045, 0.024, 16), 0, -0.01, -0.015, Math.PI / 2, 0, 0, BRASS)
      ]);
      magazine = new THREE.Mesh(magGeom, weaponMat);
      magazine.castShadow = false;
      magazine.receiveShadow = false;
      weaponGroup.add(magazine);
    }

    magDropDirY = -0.092;
    magDropDirZ = -0.022;

    // Sculpted Two-Handed Thumbs-Forward Gloved Grip + molded carbon knuckle armor (role 3) + 20-seg cuffs & sleeves!
    pushHand(new THREE.CapsuleGeometry(0.0175, 0.038, 8, 18), -0.011, -0.064, -0.034, -0.24, 0, 0.08, 0, 0.84, 1, 1.12, 0.98);
    pushHand(makeChamferedBox(0.01, 0.039, 0.019, 0.003), -0.0245, -0.058, -0.022, -0.24, 0, 0.08, 3, 1, 1, 1, 1.05);
    pushHand(new THREE.CapsuleGeometry(0.0125, 0.022, 8, 18), -0.004, -0.028, -0.041, 0.35, 0, Math.PI * 0.5, 0, 1, 1, 0.85, 0.92);
    pushHand(new THREE.CapsuleGeometry(0.0058, 0.034, 6, 14), -0.0155, -0.022, 0.018, Math.PI * 0.48, 0, 0.06, 0, 1, 1, 1, 0.96);
    pushHand(new THREE.CapsuleGeometry(0.0066, 0.022, 6, 14), 0.014, -0.036, -0.022, Math.PI * 0.44, 0, -0.14, 0, 1, 1, 1, 0.82);
    // Left support hand (contoured palm heel, molded carbon knuckle armor role 3 + 4 rounded wrapped fingers under trigger guard)
    activeHandTarget = leftSupportHandParts;
    pushHand(new THREE.CapsuleGeometry(0.017, 0.042, 8, 18), 0.0165, -0.066, -0.024, -0.22, 0, -0.1, 0, 0.76, 1, 1.12, 0.98);
    pushHand(makeChamferedBox(0.01, 0.041, 0.021, 0.003), 0.0285, -0.062, -0.014, -0.22, 0, -0.1, 3, 1, 1, 1, 1.05);
    pushHand(new THREE.CapsuleGeometry(0.0066, 0.026, 6, 14), 0.001, -0.044, 0.001, 0.1, 0.08, Math.PI * 0.5, 0, 1, 1, 1, 0.86);
    pushHand(new THREE.CapsuleGeometry(0.0068, 0.027, 6, 14), 0.0, -0.059, -0.003, 0.1, 0.06, Math.PI * 0.5, 0, 1, 1, 1, 0.82);
    pushHand(new THREE.CapsuleGeometry(0.0064, 0.025, 6, 14), 0.0, -0.074, -0.008, 0.1, 0.04, Math.PI * 0.5, 0, 1, 1, 1, 0.78);
    pushHand(new THREE.CapsuleGeometry(0.0058, 0.022, 6, 14), -0.001, -0.087, -0.013, 0.1, 0.02, Math.PI * 0.5, 0, 1, 1, 1, 0.76);
    pushHand(new THREE.CapsuleGeometry(0.0068, 0.024, 6, 16), 0.0175, -0.032, -0.004, Math.PI * 0.34, 0, -0.08, 0, 1, 1, 1, 0.92);
    pushHand(new THREE.CapsuleGeometry(0.0058, 0.022, 6, 16), 0.0162, -0.0195, 0.024, Math.PI * 0.52, 0, 0.05, 0, 1, 1, 1, 0.88);
    activeHandTarget = staticHandsParts;
    pushAlignedArmChain(-0.016, -0.078, -0.048, -0.165, -0.295, -0.31, 0.026, 0.029, 0.044, 0.028, 0.039, 0.38);
    pushAlignedArmChain(0.018, -0.078, -0.042, 0.165, -0.295, -0.305, 0.026, 0.029, 0.044, 0.028, 0.039, 0.38);
  } else if (weaponId === 'remington_700') {
    // =========================================================================
    // REMINGTON 700 TACTICAL .308 — Real GLB when cached + Sculpted Procedural Fallback,
    // True 28-seg Hollow Sniper Scope Tube & Glowing Mil-Dot Reticle!
    // =========================================================================
    opticY = hasGlbWeapon ? 0.104 : 0.084;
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
    muzzleX = hasGlbWeapon ? 0.007 : 0;
    muzzleZ = hasGlbWeapon ? 0.785 : 0.78;
    muzzleY = 0.022;

    // Watertight thin-walled 28-seg hollow sniper scope tube flaring smoothly from 44mm ocular (rIn=0.022)
    // to 72mm objective (rIn=0.036) so the entire mil-dot reticle circle has 100% open air with ZERO clipping!
    const hollowScopeGeom = makeLathePart(
      [
        [0.0252, -0.128],
        [0.0258, -0.095],
        [0.0268, -0.088],
        [0.0268, -0.072],
        [0.029, -0.058],
        [0.0295, -0.01],
        [0.0345, 0.045],
        [0.0392, 0.098],
        [0.0398, 0.128],
        [0.0364, 0.128],
        [0.0358, 0.096],
        [0.0315, 0.045],
        [0.0265, -0.01],
        [0.0235, -0.072],
        [0.0222, -0.128],
        [0.0252, -0.128]
      ],
      28
    );

    if (hasGlbWeapon && glbWeaponModel) {
      glbWeaponModel.name = 'fps_glb_remington_700';
      glbWeaponModel.position.set(0, -0.028, -0.02);
      weaponGroup.add(glbWeaponModel);
      magazine = glbWeaponModel.getObjectByName('Magazine') ?? null;
      slideOrBolt = glbWeaponModel.getObjectByName('Bolt') ?? null;
      slideBaseZ = slideOrBolt ? slideOrBolt.position.z : 0;
      // True 28-seg hollow sniper scope & dual rings mounted cleanly above the GLB receiver (bottom y=0.079 > GLB top 0.067!)
      staticWeaponParts.push(
        xf(makeChamferedBox(0.024, 0.018, 0.02, 0.0025), 0, opticY - 0.034, -0.01, 0, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.024, 0.016, 0.02, 0.0025), 0, opticY - 0.035, 0.11, 0, 0, 0, MATTE_BLACK),
        xf(hollowScopeGeom, 0, opticY, 0.072, Math.PI / 2, 0, 0, MATTE_BLACK),
        xf(new THREE.CylinderGeometry(0.0095, 0.01, 0.016, 20), 0, opticY + 0.036, 0.05, 0, 0, 0, BRASS),
        xf(new THREE.CylinderGeometry(0.0085, 0.009, 0.015, 20), -0.036, opticY, 0.05, 0, 0, Math.PI / 2, DARK_STEEL),
        xf(new THREE.CylinderGeometry(0.008, 0.0085, 0.013, 20), 0.035, opticY, 0.05, 0, 0, Math.PI / 2, DARK_STEEL)
      );
    } else {
      staticWeaponParts.push(
        xf(new THREE.CylinderGeometry(0.021, 0.021, 0.26, 22), 0, 0.018, 0.02, Math.PI / 2, 0, 0, STEEL),
        xf(makeChamferedBox(0.044, 0.034, 0.25, 0.005), 0, 0.002, 0.02, 0, 0, 0, DARK_STEEL),
        xf(makeChamferedBox(0.024, 0.008, 0.21, 0.002), 0, 0.04, 0.04, 0, 0, 0, MATTE_BLACK),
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
        xf(makeChamferedBox(0.048, 0.048, 0.425, 0.008), 0, -0.008, 0.24, 0, 0, 0, OD_CHASSIS),
        xf(makeRoundedBox(0.042, 0.104, 0.295, 0.009, 4), 0, -0.024, -0.24, 0, 0, 0, OD_CHASSIS),
        xf(makeRoundedBox(0.046, 0.026, 0.145, 0.007, 3), 0, 0.022, -0.22, 0, 0, 0, FDE),
        xf(makeRoundedBox(0.044, 0.108, 0.022, 0.005, 3), 0, -0.026, -0.392, 0, 0, 0, MATTE_BLACK),
        xf(makeRoundedBox(0.032, 0.102, 0.046, 0.009, 4), 0, -0.07, -0.095, -0.26, 0, 0, POLYMER),
        xf(makeChamferedBox(0.038, 0.018, 0.038, 0.003), 0, -0.038, 0.36, 0, 0, 0, DARK_STEEL),
        xf(new THREE.CylinderGeometry(0.0068, 0.0074, 0.2, 16), -0.022, -0.044, 0.46, Math.PI / 2, 0, 0, MATTE_BLACK),
        xf(new THREE.CylinderGeometry(0.0068, 0.0074, 0.2, 16), 0.022, -0.044, 0.46, Math.PI / 2, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.026, 0.018, 0.022, 0.003), 0, 0.0505, -0.01, 0, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.026, 0.011, 0.022, 0.0025), 0, 0.0475, 0.11, 0, 0, 0, MATTE_BLACK),
        xf(hollowScopeGeom, 0, opticY, 0.072, Math.PI / 2, 0, 0, MATTE_BLACK),
        xf(new THREE.CylinderGeometry(0.0095, 0.01, 0.016, 20), 0, opticY + 0.036, 0.05, 0, 0, 0, BRASS),
        xf(new THREE.CylinderGeometry(0.0085, 0.009, 0.015, 20), -0.036, opticY, 0.05, 0, 0, Math.PI / 2, DARK_STEEL),
        xf(new THREE.CylinderGeometry(0.008, 0.0085, 0.013, 20), 0.035, opticY, 0.05, 0, 0, Math.PI / 2, DARK_STEEL)
      );
      for (let mz = 0.14; mz <= 0.38; mz += 0.055) {
        staticWeaponParts.push(
          xf(makeChamferedBox(0.05, 0.008, 0.032, 0.0015), 0, -0.006, mz, 0, 0, 0, DARK_STEEL)
        );
      }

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
      weaponGroup.add(magazine);
    }

    magDropDirY = -0.22;
    magDropDirZ = 0.01;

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

    // Sculpted rifle hands + analytically aligned wrist->cuff->sleeve chains (zero floating cuffs!)
    pushSculptedRightGripHand(-0.006, -0.072, -0.1, -0.25);
    pushSculptedSupportHand(0.012, -0.036, 0.26, 0.1, -0.2, 0.028, 0.002, 0.25);
    pushAlignedArmChain(-0.016, -0.092, -0.116, -0.155, -0.32, -0.355, 0.028, 0.03, 0.046, 0.029, 0.04, 0.39);
    pushAlignedArmChain(0.026, -0.048, 0.238, 0.24, -0.33, -0.075, 0.029, 0.031, 0.048, 0.03, 0.041, 0.41);
  } else if (weaponId === 'tactical_pistol') {
    // =========================================================================
    // 9MM TACTICAL SERVICE PISTOL — Real GLB when cached + Sculpted Procedural
    // Fallback, 3-Dot High-Visibility Tritium Iron Sights & Role-3 Knuckles!
    // =========================================================================
    opticY = 0.0275;
    opticZ = -0.03;
    sightLocalX = 0;
    sightLocalY = opticY;
    sightLocalZ = hasGlbWeapon ? 0.155 : 0.13;
    adsZ = -0.39;
    hipX = 0.17;
    hipY = -0.16;
    hipZ = -0.38;
    muzzleX = 0;
    muzzleZ = 0.175;
    muzzleY = 0.016;

    const SLIDE_STEEL = 0x6b7582;

    if (hasGlbWeapon && glbWeaponModel) {
      glbWeaponModel.name = 'fps_glb_tactical_pistol';
      glbWeaponModel.position.set(0, -0.039, 0.0);
      glbWeaponModel.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        if (!mesh.isMesh || !mesh.material) return;
        const src = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
        const std = src as THREE.MeshStandardMaterial;
        if (std.name === 'service_pistol') {
          const cloned = std.clone();
          cloned.userData.sharedMaterial = false;
          // service_pistol_arm_1k has low green roughness (~0.41) and high blue metalness (~0.69) which smears sky reflections on the backstrap; keep map/normalMap/aoMap intact!
          cloned.roughnessMap = null;
          cloned.metalnessMap = null;
          cloned.roughness = 0.72;
          cloned.metalness = 0.24;
          cloned.envMapIntensity = 0.30;
          cloned.color.setHex(0x8a8e94);
          mesh.material = cloned;
        }
      });
      weaponGroup.add(glbWeaponModel);
      magazine = glbWeaponModel.getObjectByName('Magazine') ?? null;
      slideOrBolt = glbWeaponModel.getObjectByName('Slide') ?? null;
      slideBaseZ = slideOrBolt ? slideOrBolt.position.z : 0;
      sightAnchorParent = weaponGroup;
      sightAnchorLocalX = 0;
      sightAnchorLocalY = opticY;
      sightAnchorLocalZ = sightLocalZ;

      // Ground tiny rear/front sight blades flush onto GLB slide (0.016..0.026) so tritium dots never float in air
      staticWeaponParts.push(
        xf(makeChamferedBox(0.0042, 0.0095, 0.007, 0.0008), 0.0068, 0.0245, -0.038, 0, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.0042, 0.0095, 0.007, 0.0008), -0.0068, 0.0245, -0.038, 0, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.0036, 0.0145, 0.009, 0.0008), 0.0, 0.0218, sightLocalZ, 0, 0, 0, MATTE_BLACK)
      );
      const tacTritiumGeom = mergeAndDispose([
        xf(new THREE.SphereGeometry(0.00145, 14, 10), 0.0068, opticY, -0.0415, 0, 0, 0, 0x3ea86c),
        xf(new THREE.SphereGeometry(0.00145, 14, 10), -0.0068, opticY, -0.0415, 0, 0, 0, 0x3ea86c),
        xf(new THREE.SphereGeometry(0.00175, 14, 10), 0.0, opticY, sightLocalZ - 0.0045, 0, 0, 0, 0x6ad68f)
      ]);
      const tacTritiumMesh = new THREE.Mesh(tacTritiumGeom, new THREE.MeshBasicMaterial({ vertexColors: true }));
      tacTritiumMesh.castShadow = false;
      tacTritiumMesh.receiveShadow = false;
      weaponGroup.add(tacTritiumMesh);
    } else {
      staticWeaponParts.push(
        xf(
          makeLathePart(
            [
              [0.0085, -0.06],
              [0.0085, 0.048],
              [0.0082, 0.062],
              [0.0062, 0.064],
              [0.0046, 0.064],
              [0.0044, 0.045]
            ],
            22
          ),
          0,
          0.016,
          0.108,
          Math.PI / 2,
          0,
          0,
          STEEL
        ),
        xf(makeChamferedBox(0.02, 0.018, 0.095, 0.0025), 0, 0.016, 0.056, 0, 0, 0, 0x86909c),
        xf(makeChamferedBox(0.0275, 0.02, 0.184, 0.004), 0, -0.0055, 0.046, 0, 0, 0, POLYMER),
        xf(makeRoundedBox(0.025, 0.011, 0.034, 0.004, 3), 0, -0.0045, -0.046, 0, 0, 0, POLYMER),
        xf(new THREE.CylinderGeometry(0.0052, 0.0052, 0.012, 16), 0, 0.001, 0.141, Math.PI / 2, 0, 0, DARK_STEEL),
        xf(makeRoundedBox(0.0285, 0.114, 0.046, 0.0075, 4), 0, -0.064, -0.028, -0.24, 0, 0, POLYMER),
        xf(makeRoundedBox(0.025, 0.088, 0.014, 0.004, 3), 0, -0.062, -0.049, -0.24, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.033, 0.012, 0.051, 0.003), 0, -0.118, -0.041, -0.24, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.012, 0.0055, 0.05, 0.0015), 0, -0.033, 0.022, 0, 0, 0, POLYMER),
        xf(makeChamferedBox(0.012, 0.022, 0.0058, 0.0015), 0, -0.022, 0.045, 0, 0, 0, POLYMER),
        xf(makeChamferedBox(0.0046, 0.018, 0.005, 0.001), 0, -0.021, 0.018, 0.28, 0, 0, STEEL),
        xf(makeChamferedBox(0.0295, 0.005, 0.018, 0.0012), 0, 0.002, 0.01, 0, 0, 0, DARK_STEEL),
        xf(makeChamferedBox(0.005, 0.015, 0.014, 0.0015), 0, 0.012, -0.052, -0.42, 0, 0, DARK_STEEL),
        xf(new THREE.CylinderGeometry(0.0045, 0.0045, 0.0055, 14), 0, 0.016, -0.057, 0, 0, Math.PI / 2, STEEL),
        xf(makeChamferedBox(0.024, 0.011, 0.062, 0.0025), 0, -0.02, 0.104, 0, 0, 0, DARK_STEEL),
        xf(new THREE.CylinderGeometry(0.0055, 0.0055, 0.005, 14), 0, -0.02, 0.136, Math.PI / 2, 0, 0, LENS_TINT)
      );
      for (const pz of [0.068, 0.084, 0.1, 0.116]) {
        staticWeaponParts.push(
          xf(makeChamferedBox(0.022, 0.0038, 0.006, 0.0008), 0, -0.016, pz, 0, 0, 0, MATTE_BLACK)
        );
      }

      slideBaseZ = 0.048;
      const slideParts: THREE.BufferGeometry[] = [
        xf(makeChamferedBox(0.0276, 0.0245, 0.186, 0.0045), 0, 0.0, 0, 0, 0, 0, SLIDE_STEEL),
        xf(makeChamferedBox(0.0165, 0.0026, 0.18, 0.0008), 0, 0.0125, 0, 0, 0, 0, DARK_STEEL),
        xf(makeChamferedBox(0.017, 0.0155, 0.0028, 0.0008), 0, -0.001, -0.0928, 0, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.0028, 0.0095, 0.038, 0.0008), -0.0132, 0.004, 0.014, 0, 0, 0, DARK_STEEL),
        xf(makeChamferedBox(0.0046, 0.012, 0.012, 0.001), 0.0074, 0.0185, -0.082, 0, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.0046, 0.012, 0.012, 0.001), -0.0074, 0.0185, -0.082, 0, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.02, 0.004, 0.012, 0.001), 0, 0.0142, -0.082, 0, 0, 0, MATTE_BLACK),
        xf(makeChamferedBox(0.0034, 0.012, 0.012, 0.0008), 0, 0.0185, 0.082, 0, 0, 0, MATTE_BLACK)
      ];
      for (const sz of [-0.074, -0.067, -0.06, -0.053, -0.046, 0.048, 0.055, 0.062, 0.069]) {
        slideParts.push(
          xf(makeChamferedBox(0.0286, 0.014, 0.0024, 0.0006), 0, -0.002, sz, 0, 0, 0, DARK_STEEL)
        );
      }
      slideOrBolt = new THREE.Mesh(mergeAndDispose(slideParts), weaponMat);
      slideOrBolt.position.set(0, 0.016, slideBaseZ);
      slideOrBolt.castShadow = false;
      slideOrBolt.receiveShadow = false;
      weaponGroup.add(slideOrBolt);

      sightAnchorParent = slideOrBolt;
      sightAnchorLocalX = 0.0;
      sightAnchorLocalY = 0.0205;
      sightAnchorLocalZ = 0.082;

      const tacTritiumGeom = mergeAndDispose([
        xf(new THREE.SphereGeometry(0.00145, 14, 10), 0.0074, 0.0205, -0.0865, 0, 0, 0, 0x3ea86c),
        xf(new THREE.SphereGeometry(0.00145, 14, 10), -0.0074, 0.0205, -0.0865, 0, 0, 0, 0x3ea86c),
        xf(new THREE.SphereGeometry(0.00175, 14, 10), 0.0, 0.0205, 0.082, 0, 0, 0, 0x6ad68f)
      ]);
      const tacTritiumMesh = new THREE.Mesh(tacTritiumGeom, new THREE.MeshBasicMaterial({ vertexColors: true }));
      tacTritiumMesh.castShadow = false;
      tacTritiumMesh.receiveShadow = false;
      slideOrBolt.add(tacTritiumMesh);

      const tacMagGeom = mergeAndDispose([
        xf(makeChamferedBox(0.02, 0.122, 0.032, 0.003), 0, -0.068, -0.028, -0.24, 0, 0, DARK_STEEL),
        xf(makeChamferedBox(0.027, 0.016, 0.043, 0.0035), 0, -0.128, -0.044, -0.24, 0, 0, MATTE_BLACK),
        xf(new THREE.CylinderGeometry(0.0045, 0.0045, 0.024, 16), 0, -0.01, -0.015, Math.PI / 2, 0, 0, BRASS)
      ]);
      magazine = new THREE.Mesh(tacMagGeom, weaponMat);
      magazine.castShadow = false;
      magazine.receiveShadow = false;
      weaponGroup.add(magazine);
    }

    magDropDirY = -0.092;
    magDropDirZ = -0.022;

    // Sculpted Two-Handed Thumbs-Forward Tactical Pistol Grip + role 3 carbon knuckles + 20-seg aligned arm chains
    pushHand(new THREE.CapsuleGeometry(0.0175, 0.038, 8, 18), -0.011, -0.064, -0.034, -0.24, 0, 0.08, 0, 0.84, 1, 1.12, 0.98);
    pushHand(makeChamferedBox(0.01, 0.039, 0.019, 0.003), -0.0245, -0.058, -0.022, -0.24, 0, 0.08, 3, 1, 1, 1, 1.05);
    pushHand(new THREE.CapsuleGeometry(0.0125, 0.022, 8, 18), -0.004, -0.028, -0.041, 0.35, 0, Math.PI * 0.5, 0, 1, 1, 0.85, 0.92);
    pushHand(new THREE.CapsuleGeometry(0.0058, 0.034, 6, 14), -0.0155, -0.022, 0.018, Math.PI * 0.48, 0, 0.06, 0, 1, 1, 1, 0.96);
    pushHand(new THREE.CapsuleGeometry(0.0066, 0.022, 6, 14), 0.014, -0.036, -0.022, Math.PI * 0.44, 0, -0.14, 0, 1, 1, 1, 0.82);
    activeHandTarget = leftSupportHandParts;
    pushHand(new THREE.CapsuleGeometry(0.017, 0.042, 8, 18), 0.0165, -0.066, -0.024, -0.22, 0, -0.1, 0, 0.76, 1, 1.12, 0.98);
    pushHand(makeChamferedBox(0.01, 0.041, 0.021, 0.003), 0.0285, -0.062, -0.014, -0.22, 0, -0.1, 3, 1, 1, 1, 1.05);
    pushHand(new THREE.CapsuleGeometry(0.0066, 0.026, 6, 14), 0.001, -0.044, 0.001, 0.1, 0.08, Math.PI * 0.5, 0, 1, 1, 1, 0.86);
    pushHand(new THREE.CapsuleGeometry(0.0068, 0.027, 6, 14), 0.0, -0.059, -0.003, 0.1, 0.06, Math.PI * 0.5, 0, 1, 1, 1, 0.82);
    pushHand(new THREE.CapsuleGeometry(0.0064, 0.025, 6, 14), 0.0, -0.074, -0.008, 0.1, 0.04, Math.PI * 0.5, 0, 1, 1, 1, 0.78);
    pushHand(new THREE.CapsuleGeometry(0.0058, 0.022, 6, 14), -0.001, -0.087, -0.013, 0.1, 0.02, Math.PI * 0.5, 0, 1, 1, 1, 0.76);
    pushHand(new THREE.CapsuleGeometry(0.0068, 0.024, 6, 16), 0.0175, -0.032, -0.004, Math.PI * 0.34, 0, -0.08, 0, 1, 1, 1, 0.92);
    pushHand(new THREE.CapsuleGeometry(0.0058, 0.022, 6, 16), 0.0162, -0.0195, 0.024, Math.PI * 0.52, 0, 0.05, 0, 1, 1, 1, 0.88);
    activeHandTarget = staticHandsParts;
    pushAlignedArmChain(-0.016, -0.078, -0.048, -0.165, -0.295, -0.31, 0.026, 0.029, 0.044, 0.028, 0.039, 0.38);
    pushAlignedArmChain(0.018, -0.078, -0.042, 0.165, -0.295, -0.305, 0.026, 0.029, 0.044, 0.028, 0.039, 0.38);
  } else if (weaponId === 'barbed_crowbar') {
    // =========================================================================
    // BARBED-WIRE CROWBAR — Real GLB when cached + Sculpted Procedural Fallback,
    // One-Handed Light Sweep & Two-Handed Heavy Overhead Smash Support Arm!
    // =========================================================================
    opticY = 0.08;
    opticZ = 0.12;
    sightLocalX = 0;
    sightLocalY = opticY;
    sightLocalZ = opticZ;
    sightAnchorParent = weaponGroup;
    sightAnchorLocalX = sightLocalX;
    sightAnchorLocalY = sightLocalY;
    sightAnchorLocalZ = sightLocalZ;
    hipX = 0.15;
    hipY = -0.13;
    hipZ = -0.49;
    adsZ = -0.34;
    muzzleX = 0;
    muzzleZ = 0.32;
    muzzleY = 0.14;

    const cbQuat = new THREE.Quaternion().setFromEuler(new THREE.Euler(0.62, 0.18, -0.12, 'YXZ'));
    const cbZeroPos = new THREE.Vector3(0, 0, 0);
    const cbPart = (
      geom: THREE.BufferGeometry,
      lx: number,
      ly: number,
      lz: number,
      rx: number,
      ry: number,
      rz: number,
      colorHex: number
    ): THREE.BufferGeometry => {
      const g1 = xf(geom, lx, ly, lz, rx, ry, rz, colorHex);
      return xfQuat(g1, cbZeroPos, cbQuat);
    };
    const cbHand = (
      geom: THREE.BufferGeometry,
      lx: number,
      ly: number,
      lz: number,
      rx: number,
      ry: number,
      rz: number,
      role: HandPartRole,
      sx = 1,
      sy = 1,
      sz = 1,
      shade = 1.0,
      targetList: TaggedHandPart[] = staticHandsParts
    ) => {
      const g1 = xf(geom, lx, ly, lz, rx, ry, rz, 0xffffff, sx, sy, sz);
      targetList.push({
        geom: xfQuat(g1, cbZeroPos, cbQuat),
        role,
        shade
      });
    };

    const BAR_STEEL = 0x515b67;
    const BAR_DARK = 0x343a42;
    const BAR_WORN = 0xa2acb8;
    const TAPE_LIGHT = 0x918672;
    const TAPE_DARK = 0x766c5a;
    const WIRE_DARK = 0x353a41;
    const WIRE_BRIGHT = 0x828b96;

    if (hasGlbWeapon && glbWeaponModel) {
      // M2B-2A verified barbed_crowbar.glb: -Z [-0.080..0.003] = curved J-hook claw, +Z [0.044..0.580] = shaft+chisel,
      // grip anchor = (0, 0.037, 0.440). Orient -Z UP-FORWARD-LEFT, hook curving forward (+Z_w/+X_w), grip dead-on (0,-0.040,0)!
      glbWeaponModel.name = 'fps_glb_barbed_crowbar';
      glbWeaponModel.rotation.order = 'YXZ';
      glbWeaponModel.rotation.set(1.2525, -2.6779, 0.1426);
      glbWeaponModel.position.set(0.0724, 0.3664, 0.1566);
      weaponGroup.add(glbWeaponModel);
    } else {
      staticWeaponParts.push(
        cbPart(new THREE.CylinderGeometry(0.0114, 0.0118, 0.29, 6), 0, -0.065, 0, 0, 0, 0, BAR_DARK),
        cbPart(new THREE.CylinderGeometry(0.0116, 0.0114, 0.26, 6), 0, 0.205, 0, 0, 0, 0, BAR_STEEL),
        cbPart(makeChamferedBox(0.022, 0.056, 0.014, 0.0028), 0, -0.228, -0.006, -0.22, 0, 0, BAR_STEEL),
        cbPart(makeChamferedBox(0.033, 0.048, 0.0075, 0.0018), 0, -0.268, -0.02, -0.42, 0, 0, 0x78828e),
        cbPart(makeChamferedBox(0.0115, 0.024, 0.0055, 0.0012), -0.01, -0.294, -0.032, -0.45, 0, 0, BAR_WORN),
        cbPart(makeChamferedBox(0.0115, 0.024, 0.0055, 0.0012), 0.01, -0.294, -0.032, -0.45, 0, 0, BAR_WORN),
        cbPart(makeChamferedBox(0.022, 0.054, 0.018, 0.0035), 0, 0.345, 0.013, 0.48, 0, 0, BAR_STEEL),
        cbPart(makeChamferedBox(0.024, 0.054, 0.016, 0.0035), 0, 0.384, 0.046, 1.08, 0, 0, BAR_STEEL),
        cbPart(makeChamferedBox(0.027, 0.052, 0.013, 0.003), 0, 0.39, 0.088, 1.68, 0, 0, 0x79838f),
        cbPart(makeChamferedBox(0.01, 0.04, 0.007, 0.0015), -0.0088, 0.36, 0.124, 2.16, 0, 0, BAR_WORN),
        cbPart(makeChamferedBox(0.01, 0.04, 0.007, 0.0015), 0.0088, 0.36, 0.124, 2.16, 0, 0, BAR_WORN),
        cbPart(new THREE.CylinderGeometry(0.0156, 0.0148, 0.016, 16), 0, -0.175, 0, 0, 0, 0, 0x4b3b2d),
        cbPart(new THREE.CylinderGeometry(0.0156, 0.0148, 0.016, 16), 0, 0.048, 0, 0, 0, 0, 0x4b3b2d)
      );
      for (let ti = 0; ti < 9; ti++) {
        const ty = -0.155 + ti * 0.0235;
        const tiltSign = ti % 2 === 0 ? 1 : -1;
        staticWeaponParts.push(
          cbPart(
            new THREE.CylinderGeometry(0.0146, 0.0152, 0.026, 14),
            0,
            ty,
            0,
            0.07 * tiltSign,
            0,
            0.06 * tiltSign,
            ti % 2 === 0 ? TAPE_LIGHT : TAPE_DARK
          )
        );
      }
      for (let wi = 0; wi < 11; wi++) {
        const wy = 0.072 + wi * 0.0215;
        const dir = wi % 2 === 0 ? 1 : -1;
        staticWeaponParts.push(
          cbPart(
            new THREE.TorusGeometry(0.0156, 0.0021, 6, 16),
            0,
            wy,
            0,
            Math.PI * 0.5 + 0.32 * dir,
            0,
            0.18 * dir,
            wi % 2 === 0 ? WIRE_BRIGHT : WIRE_DARK
          )
        );
      }
      for (let bi = 0; bi < 14; bi++) {
        const by = 0.078 + bi * 0.0162;
        const ang = bi * 2.15;
        const bx = Math.cos(ang) * 0.0165;
        const bz = Math.sin(ang) * 0.0165;
        staticWeaponParts.push(
          cbPart(new THREE.SphereGeometry(0.003, 6, 5), bx, by, bz, 0, 0, 0, WIRE_DARK),
          cbPart(new THREE.ConeGeometry(0.0021, 0.019, 4), bx * 1.18, by + 0.003, bz * 1.18, 0.68, -ang, 0.45, BAR_WORN),
          cbPart(new THREE.ConeGeometry(0.0021, 0.019, 4), bx * 1.18, by - 0.003, bz * 1.18, -0.68, -ang, -0.45, WIRE_BRIGHT)
        );
      }
    }

    // Right sculpted gloved hand gripping upper taped handle (ly = -0.01) + role 3 carbon knuckles + aligned forearm chain
    cbHand(makeRoundedBox(0.044, 0.064, 0.056, 0.012, 4), -0.008, -0.01, -0.008, 0, 0, 0.06, 0, 1, 1, 1, 0.98);
    cbHand(makeChamferedBox(0.013, 0.043, 0.023, 0.004), -0.0245, -0.008, 0.012, 0, 0, 0.06, 3, 1, 1, 1, 1.05);
    for (let fi = 0; fi < 4; fi++) {
      cbHand(
        new THREE.CapsuleGeometry(fi === 3 ? 0.0062 : 0.007, 0.032, 5, 12),
        0.006,
        0.014 - fi * 0.0155,
        0.014,
        0,
        0,
        Math.PI * 0.48,
        0,
        1,
        1,
        1,
        0.86 - fi * 0.03
      );
    }
    cbHand(new THREE.CapsuleGeometry(0.0082, 0.026, 6, 14), 0.016, 0.024, 0.002, Math.PI * 0.36, 0, -0.22, 0, 1, 1, 1, 0.92);

    _armStart.set(-0.016, -0.042, -0.018).applyQuaternion(cbQuat);
    pushAlignedArmChain(_armStart.x, _armStart.y, _armStart.z, -0.17, -0.3, -0.34, 0.027, 0.03, 0.046, 0.029, 0.041, 0.39);

    // Optional Two-Handed Heavy Smash Left Support Arm (visible ONLY during Heavy Smash!)
    const crowbarHeavyLeftParts: TaggedHandPart[] = [];
    cbHand(makeRoundedBox(0.044, 0.06, 0.054, 0.012, 4), 0.008, -0.115, -0.006, 0, 0, -0.06, 0, 1, 1, 1, 0.98, crowbarHeavyLeftParts);
    cbHand(makeChamferedBox(0.013, 0.041, 0.023, 0.004), 0.0245, -0.113, 0.012, 0, 0, -0.06, 3, 1, 1, 1, 1.05, crowbarHeavyLeftParts);
    for (let fi = 0; fi < 4; fi++) {
      cbHand(
        new THREE.CapsuleGeometry(fi === 3 ? 0.006 : 0.0068, 0.03, 5, 12),
        -0.006,
        -0.092 - fi * 0.0145,
        0.014,
        0,
        0,
        -Math.PI * 0.48,
        0,
        1,
        1,
        1,
        0.86 - fi * 0.03,
        crowbarHeavyLeftParts
      );
    }
    cbHand(new THREE.CapsuleGeometry(0.008, 0.024, 6, 14), -0.015, -0.082, 0.002, Math.PI * 0.36, 0, 0.22, 0, 1, 1, 1, 0.92, crowbarHeavyLeftParts);
    _armStart.set(0.016, -0.142, -0.018).applyQuaternion(cbQuat);
    pushAlignedArmChain(
      _armStart.x,
      _armStart.y,
      _armStart.z,
      0.21,
      -0.31,
      -0.29,
      0.027,
      0.03,
      0.046,
      0.029,
      0.041,
      0.4,
      crowbarHeavyLeftParts
    );
    const mergedHeavyLeft = mergeTaggedHands(crowbarHeavyLeftParts, splitHandGroups);
    crowbarHeavyLeftRoles = mergedHeavyLeft.roles;
    crowbarHeavyLeftShades = mergedHeavyLeft.shades;
    crowbarHeavyLeftArmMesh = new THREE.Mesh(mergedHeavyLeft.geometry, handsMat);
    crowbarHeavyLeftArmMesh.castShadow = false;
    crowbarHeavyLeftArmMesh.receiveShadow = false;
    crowbarHeavyLeftArmMesh.visible = false;
    weaponGroup.add(crowbarHeavyLeftArmMesh);
  } else {
    // =========================================================================
    // TACTICAL COMPOUND BOW — Real GLB when cached + Sculpted Procedural Fallback,
    // Dynamic 3D Braided Bowstring Mesh, Carbon Arrow & Right Archery Draw Hand!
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
    // Magnified 24.6°-30° FPP bow optic distance: keeps articulated draw hand & bowstring framed cleanly without occluding center-left viewport!
    adsZ = -0.64;
    hipX = 0.045;
    hipY = -0.045;
    hipZ = -0.60;
    muzzleX = 0;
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

    const bowGlbScale = 0.84;
    const upperCamPos = camToWorld(
      hasGlbWeapon ? -0.0296 * bowGlbScale : 0,
      hasGlbWeapon ? 0.4051 * bowGlbScale : 0.43,
      hasGlbWeapon ? -0.115 * bowGlbScale : -0.105
    );
    const lowerCamPos = camToWorld(
      hasGlbWeapon ? -0.0296 * bowGlbScale : 0,
      hasGlbWeapon ? -0.4001 * bowGlbScale : -0.43,
      hasGlbWeapon ? -0.115 * bowGlbScale : -0.105
    );
    bowUpperCamX = upperCamPos[0];
    bowUpperCamY = upperCamPos[1];
    bowUpperCamZ = upperCamPos[2];
    bowLowerCamX = lowerCamPos[0];
    bowLowerCamY = lowerCamPos[1];
    bowLowerCamZ = lowerCamPos[2];
    // Seat resting arrow nock dead-on the exact midpoint of the cam-to-cam bowstring!
    bowNockBaseX = 0.5 * (bowUpperCamX + bowLowerCamX);
    bowNockBaseY = 0.5 * (bowUpperCamY + bowLowerCamY);
    bowNockBaseZ = 0.5 * (bowUpperCamZ + bowLowerCamZ);
    const restPos = camToWorld(hasGlbWeapon ? -0.028 * bowGlbScale : 0, 0.01 * bowGlbScale, 0.04 * bowGlbScale);
    bowRestX = restPos[0];
    bowRestY = restPos[1];
    bowRestZ = restPos[2];
    bowArrowDir
      .set(restPos[0] - bowNockBaseX, restPos[1] - bowNockBaseY, restPos[2] - bowNockBaseZ)
      .normalize();

    if (hasGlbWeapon && glbWeaponModel) {
      glbWeaponModel.name = 'fps_glb_compound_bow';
      glbWeaponModel.position.set(pivotX, pivotY, pivotZ);
      glbWeaponModel.rotation.set(0, 0, CANT);
      glbWeaponModel.scale.setScalar(bowGlbScale);
      weaponGroup.add(glbWeaponModel);
    } else {
      const pushEccentricCam = (cy: number) => {
        staticWeaponParts.push(
          bowPart(new THREE.TorusGeometry(0.043, 0.0052, 10, 24), 0, cy, -0.105, 0, Math.PI / 2, 0, BRASS),
          bowPart(new THREE.CylinderGeometry(0.013, 0.013, 0.016, 20), 0, cy, -0.105, 0, 0, Math.PI / 2, DARK_STEEL),
          bowPart(new THREE.CylinderGeometry(0.005, 0.005, 0.032, 16), 0, cy, -0.105, 0, 0, Math.PI / 2, STEEL),
          bowPart(makeChamferedBox(0.008, 0.08, 0.008, 0.002), 0, cy, -0.105, 0.25, 0, 0, BRASS),
          bowPart(makeChamferedBox(0.008, 0.08, 0.008, 0.002), 0, cy, -0.105, 1.82, 0, 0, BRASS),
          bowPart(new THREE.CylinderGeometry(0.0036, 0.0036, 0.018, 12), 0, cy + (cy > 0 ? -0.024 : 0.024), -0.086, 0, 0, Math.PI / 2, MATTE_BLACK)
        );
      };
      staticWeaponParts.push(
        bowPart(makeRoundedBox(0.026, 0.132, 0.04, 0.008, 4), 0.0, -0.075, -0.002, 0, 0, 0, POLYMER),
        bowPart(makeChamferedBox(0.028, 0.014, 0.042, 0.003), 0.0, -0.048, -0.002, 0, 0, 0.18, DARK_STEEL),
        bowPart(makeChamferedBox(0.028, 0.014, 0.042, 0.003), 0.0, -0.076, -0.002, 0, 0, 0.18, DARK_STEEL),
        bowPart(makeChamferedBox(0.028, 0.014, 0.042, 0.003), 0.0, -0.104, -0.002, 0, 0, 0.18, DARK_STEEL),
        bowPart(makeChamferedBox(0.036, 0.022, 0.038, 0.0045), 0.011, -0.014, 0.003, 0, 0, 0, STEEL),
        bowPart(makeChamferedBox(0.017, 0.148, 0.014, 0.003), 0.022, 0.048, 0.015, 0, 0, 0, STEEL),
        bowPart(makeChamferedBox(0.017, 0.148, 0.013, 0.003), 0.022, 0.048, -0.005, 0, 0, 0, STEEL),
        bowPart(makeChamferedBox(0.016, 0.012, 0.026, 0.0025), 0.022, 0.092, 0.005, 0.35, 0, 0, DARK_STEEL),
        bowPart(makeChamferedBox(0.016, 0.012, 0.026, 0.0025), 0.022, 0.028, 0.005, -0.35, 0, 0, DARK_STEEL),
        bowPart(makeChamferedBox(0.025, 0.018, 0.026, 0.0035), 0.019, 0.043, 0.007, 0, 0, 0, MATTE_BLACK),
        bowPart(new THREE.CylinderGeometry(0.0055, 0.0055, 0.012, 16), 0.033, 0.043, 0.007, 0, 0, Math.PI / 2, BRASS),
        bowPart(makeChamferedBox(0.022, 0.015, 0.019, 0.003), 0.019, 0.013, 0.007, 0, 0, 0, DARK_STEEL),
        bowPart(makeChamferedBox(0.022, 0.114, 0.016, 0.0035), 0.006, 0.155, 0.016, 0.12, 0, 0.18, STEEL),
        bowPart(makeChamferedBox(0.02, 0.112, 0.014, 0.003), 0.006, 0.155, -0.004, 0.12, 0, 0.18, DARK_STEEL),
        bowPart(makeChamferedBox(0.022, 0.114, 0.016, 0.0035), 0.0, -0.175, 0.014, -0.12, 0, 0, STEEL),
        bowPart(makeChamferedBox(0.02, 0.112, 0.014, 0.003), 0.0, -0.175, -0.004, -0.12, 0, 0, DARK_STEEL),
        bowPart(makeChamferedBox(0.032, 0.054, 0.044, 0.0055), 0.0, 0.21, -0.004, -0.25, 0, 0, DARK_STEEL),
        bowPart(new THREE.CylinderGeometry(0.0072, 0.0072, 0.014, 16), 0.0, 0.205, 0.019, Math.PI / 2, 0, 0, BRASS),
        bowPart(makeChamferedBox(0.032, 0.054, 0.044, 0.0055), 0.0, -0.22, -0.004, 0.25, 0, 0, DARK_STEEL),
        bowPart(new THREE.CylinderGeometry(0.0072, 0.0072, 0.014, 16), 0.0, -0.215, 0.019, Math.PI / 2, 0, 0, BRASS),
        bowPart(makeChamferedBox(0.0082, 0.145, 0.027, 0.0022), -0.011, 0.268, -0.028, -0.34, 0, 0, CARBON),
        bowPart(makeChamferedBox(0.0082, 0.145, 0.027, 0.0022), 0.011, 0.268, -0.028, -0.34, 0, 0, CARBON),
        bowPart(makeChamferedBox(0.0078, 0.145, 0.023, 0.002), -0.011, 0.376, -0.078, -0.56, 0, 0, CARBON),
        bowPart(makeChamferedBox(0.0078, 0.145, 0.023, 0.002), 0.011, 0.376, -0.078, -0.56, 0, 0, CARBON),
        bowPart(makeChamferedBox(0.0082, 0.145, 0.027, 0.0022), -0.011, -0.274, -0.028, 0.34, 0, 0, CARBON),
        bowPart(makeChamferedBox(0.0082, 0.145, 0.027, 0.0022), 0.011, -0.274, -0.028, 0.34, 0, 0, CARBON),
        bowPart(makeChamferedBox(0.0078, 0.145, 0.023, 0.002), -0.011, -0.38, -0.078, 0.56, 0, 0, CARBON),
        bowPart(makeChamferedBox(0.0078, 0.145, 0.023, 0.002), 0.011, -0.38, -0.078, 0.56, 0, 0, CARBON),
        bowPart(new THREE.CylinderGeometry(0.0019, 0.0019, 0.84, 12), 0.014, 0, -0.072, 0, 0, 0, DARK_STEEL),
        bowPart(new THREE.CylinderGeometry(0.0019, 0.0019, 0.84, 12), 0.02, 0, -0.068, 0, 0, 0, DARK_STEEL),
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
        bowPart(new THREE.CylinderGeometry(0.015, 0.015, 0.032, 20), 0.004, -0.145, 0.228, Math.PI / 2, 0, 0, BRASS)
      );
      pushEccentricCam(0.43);
      pushEccentricCam(-0.43);
    }

    // Precision Multi-Pin Sight Ring & Whisker Arrow Rest (always present for crisp NDC (0,0) aiming on GLB + fallback!)
    staticWeaponParts.push(
      xf(makeChamferedBox(0.056, 0.0058, 0.0095, 0.0015), 0.0725, opticY - 0.028, 0.0498, 0, 0.228, 0, DARK_STEEL),
      xf(new THREE.TorusGeometry(0.0082, 0.0018, 10, 22), 0.038, opticY - 0.028, 0.056, 0, 0, 0, MATTE_BLACK),
      xf(makeChamferedBox(0.0045, 0.002, 0.0022, 0.0005), 0.032, opticY - 0.028, 0.056, 0, 0, 0, POLYMER),
      xf(makeChamferedBox(0.0045, 0.002, 0.0022, 0.0005), 0.044, opticY - 0.028, 0.056, 0, 0, 0, POLYMER),
      xf(makeChamferedBox(0.002, 0.0045, 0.0022, 0.0005), 0.038, opticY - 0.034, 0.056, 0, 0, 0, POLYMER),
      xf(makeChamferedBox(0.092, 0.006, 0.009, 0.0016), 0.0645, opticY, 0.059, 0, 0.355, 0, MATTE_BLACK),
      xf(new THREE.CylinderGeometry(0.0042, 0.0042, 0.011, 16), 0.068, opticY + 0.007, 0.058, 0, 0, 0, BRASS),
      xf(new THREE.TorusGeometry(0.022, 0.0022, 12, 32), 0, opticY, opticZ, 0, 0, 0, MATTE_BLACK),
      xf(new THREE.CylinderGeometry(0.0016, 0.0016, 0.01, 14), 0, opticY - 0.0245, opticZ, 0, 0, Math.PI / 2, PEQ_LED),
      xf(makeChamferedBox(0.0195, 0.001, 0.0012, 0.0002), 0.0102, opticY + 0.0068, opticZ, 0, 0, 0, DARK_STEEL),
      xf(makeChamferedBox(0.0205, 0.0011, 0.0012, 0.0002), 0.0108, opticY, opticZ, 0, 0, 0, DARK_STEEL),
      xf(makeChamferedBox(0.0195, 0.001, 0.0012, 0.0002), 0.0102, opticY - 0.0068, opticZ, 0, 0, 0, DARK_STEEL)
    );

    // 3 Symmetrically Centered Glowing Fiber-Optic Sight Pins merged into 1 single unlit mesh (1 DC!):
    const pinsGeom = mergeAndDispose([
      xf(new THREE.SphereGeometry(0.0015, 14, 10), 0, opticY + 0.0068, opticZ, 0, 0, 0, 0x38ff7a),
      xf(new THREE.SphereGeometry(0.0019, 14, 10), 0, opticY, opticZ, 0, 0, 0, 0xff3b30),
      xf(new THREE.SphereGeometry(0.0015, 14, 10), 0, opticY - 0.0068, opticZ, 0, 0, 0, 0xffbe2e)
    ]);
    const pinsMesh = new THREE.Mesh(pinsGeom, new THREE.MeshBasicMaterial({ vertexColors: true }));
    pinsMesh.castShadow = false;
    pinsMesh.receiveShadow = false;
    weaponGroup.add(pinsMesh);

    // True Dynamic 3D Braided Bowstring Mesh (48 pre-allocated verts updated zero-alloc in-place — replaces 1px line!)
    const strGeom = new THREE.BufferGeometry();
    const strPos = new Float32Array(48 * 3);
    const strNor = new Float32Array(48 * 3);
    const strUv = new Float32Array(48 * 2);
    const strCol = new Float32Array(48 * 3);
    for (let vi = 0; vi < 48; vi++) {
      strNor[vi * 3 + 2] = 1;
      strCol[vi * 3 + 0] = 0.86;
      strCol[vi * 3 + 1] = 0.89;
      strCol[vi * 3 + 2] = 0.93;
    }
    const strPosAttr = new THREE.BufferAttribute(strPos, 3);
    strPosAttr.setUsage(THREE.DynamicDrawUsage);
    const strNorAttr = new THREE.BufferAttribute(strNor, 3);
    strNorAttr.setUsage(THREE.DynamicDrawUsage);
    strGeom.setAttribute('position', strPosAttr);
    strGeom.setAttribute('normal', strNorAttr);
    strGeom.setAttribute('uv', new THREE.BufferAttribute(strUv, 2));
    strGeom.setAttribute('color', new THREE.BufferAttribute(strCol, 3));
    updateFpsBowStringMesh(
      strGeom,
      bowUpperCamX,
      bowUpperCamY,
      bowUpperCamZ,
      bowNockBaseX,
      bowNockBaseY,
      bowNockBaseZ,
      bowLowerCamX,
      bowLowerCamY,
      bowLowerCamZ
    );
    bowStringMesh = new THREE.Mesh(strGeom, weaponMat);
    bowStringMesh.name = 'fps_bow_string_3d';
    bowStringMesh.castShadow = false;
    bowStringMesh.receiveShadow = false;
    bowStringMesh.frustumCulled = false;
    weaponGroup.add(bowStringMesh);

    // Animated smooth 18-seg carbon hunting arrow + 3-blade razor steel broadhead + cyan helical fletching (1 DC!)
    const arrowYaw = Math.atan2(bowArrowDir.x, bowArrowDir.z);
    const arrowPitch = -Math.asin(bowArrowDir.y);
    const arrowLocalParts = mergeAndDispose([
      xf(new THREE.CylinderGeometry(0.0038, 0.0038, 0.68, 18), 0, 0, 0.34, Math.PI / 2, 0, 0, CARBON),
      xf(new THREE.CylinderGeometry(0.0046, 0.0044, 0.024, 18), 0, 0, 0.668, Math.PI / 2, 0, 0, BRASS),
      xf(new THREE.ConeGeometry(0.0052, 0.048, 12), 0, 0, 0.702, Math.PI / 2, 0, 0, KNIFE_EDGE),
      xf(makeChamferedBox(0.0018, 0.015, 0.042, 0.0005), 0, 0.005, 0.692, 0.22, 0, 0, KNIFE_EDGE),
      xf(makeChamferedBox(0.0018, 0.015, 0.042, 0.0005), 0.0043, -0.0025, 0.692, -0.11, 0.19, 2.094, KNIFE_EDGE),
      xf(makeChamferedBox(0.0018, 0.015, 0.042, 0.0005), -0.0043, -0.0025, 0.692, -0.11, -0.19, -2.094, KNIFE_EDGE),
      xf(makeChamferedBox(0.0018, 0.024, 0.068, 0.0004), 0, 0.011, 0.048, 0, 0.04, 0, FLETCH_CYAN),
      xf(makeChamferedBox(0.024, 0.0018, 0.068, 0.0004), 0, 0, 0.048, 0.04, 0, 0.52, FLETCH_CYAN),
      xf(makeChamferedBox(0.024, 0.0018, 0.068, 0.0004), 0, 0, 0.048, -0.04, 0, -0.52, FLETCH_CYAN),
      xf(new THREE.CylinderGeometry(0.0043, 0.0043, 0.015, 16), 0, 0, 0.004, Math.PI / 2, 0, 0, FLETCH_CYAN)
    ]);
    bowArrowMesh = new THREE.Mesh(arrowLocalParts, weaponMat);
    bowArrowMesh.position.set(bowNockBaseX, bowNockBaseY, bowNockBaseZ);
    bowArrowMesh.rotation.set(arrowPitch, arrowYaw, 0);
    bowArrowMesh.castShadow = false;
    bowArrowMesh.receiveShadow = false;
    weaponGroup.add(bowArrowMesh);

    // Sculpted left gloved bow hand gripping the canted riser handle + role 3 carbon knuckle armor + pleated cuff + sleeve!
    const gripPos = camToWorld(0.0, -0.078, -0.004);
    pushHand(makeRoundedBox(0.044, 0.064, 0.054, 0.012, 4), gripPos[0], gripPos[1], gripPos[2], 0.08, 0, CANT, 0, 1, 1, 1, 0.98);
    pushHand(makeChamferedBox(0.013, 0.045, 0.023, 0.004), gripPos[0] + 0.0185, gripPos[1] - 0.002, gripPos[2] + 0.012, 0.08, 0, CANT, 3, 1, 1, 1, 1.05);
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
    pushHand(new THREE.CapsuleGeometry(0.0085, 0.026, 6, 14), gripPos[0] - 0.014, gripPos[1] + 0.024, gripPos[2] + 0.008, Math.PI * 0.42, 0, -0.3, 0, 1, 1, 1, 0.92);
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

    // Sculpted Right Archery Draw Hand + 3-Finger String Hook + Role-3 Carbon Knuckles + Aligned Forearm!
    // Origin sits directly on the live bowstring nock (0, 0, 0) and slides cleanly back as the bow draws!
    const bowRightParts: TaggedHandPart[] = [
      // Contoured right draw palm angled vertically on right flank of bowstring (-wx = screen right)
      { geom: xf(makeRoundedBox(0.034, 0.062, 0.056, 0.011, 4), -0.022, -0.012, -0.028, 0.14, -0.22, 0.18, 0xffffff), role: 0, shade: 0.98 },
      // Molded carbon knuckle protector along outer right draw hand (role 3!)
      { geom: xf(makeChamferedBox(0.012, 0.044, 0.024, 0.004), -0.038, -0.01, -0.012, 0.14, -0.22, 0.18, 0xffffff), role: 3, shade: 1.05 },
      // 3 hooked Mediterranean archery draw fingers (index above nock, middle & ring below nock gripping bowstring!)
      { geom: xf(new THREE.CapsuleGeometry(0.0068, 0.032, 5, 12), -0.006, 0.012, 0.002, Math.PI * 0.44, 0.28, 0.16, 0xffffff), role: 0, shade: 0.92 },
      { geom: xf(new THREE.CapsuleGeometry(0.007, 0.033, 5, 12), -0.006, -0.009, 0.003, Math.PI * 0.44, 0.28, 0.16, 0xffffff), role: 0, shade: 0.88 },
      { geom: xf(new THREE.CapsuleGeometry(0.0065, 0.029, 5, 12), -0.007, -0.024, -0.001, Math.PI * 0.44, 0.28, 0.16, 0xffffff), role: 0, shade: 0.84 },
      // Curled pinky + relaxed thumb tucked inside palm
      { geom: xf(new THREE.CapsuleGeometry(0.0058, 0.023, 5, 10), -0.01, -0.036, -0.008, Math.PI * 0.4, 0.22, 0.2, 0xffffff), role: 0, shade: 0.8 },
      { geom: xf(new THREE.CapsuleGeometry(0.0074, 0.026, 6, 12), -0.012, -0.016, -0.034, 0.22, -0.25, -0.35, 0xffffff), role: 0, shade: 0.9 }
    ];
    pushAlignedArmChain(
      -0.026,
      -0.024,
      -0.048,
      -0.25,
      -0.22,
      -0.31,
      0.027,
      0.03,
      0.046,
      0.029,
      0.041,
      0.4,
      bowRightParts
    );
    const mergedBowRight = mergeTaggedHands(bowRightParts, splitHandGroups);
    bowDrawRightRoles = mergedBowRight.roles;
    bowDrawRightShades = mergedBowRight.shades;
    bowDrawRightHandMesh = new THREE.Mesh(mergedBowRight.geometry, handsMat);
    bowDrawRightHandMesh.name = 'fps_bow_draw_right_hand';
    bowDrawRightHandMesh.position.set(bowNockBaseX, bowNockBaseY, bowNockBaseZ);
    bowDrawRightHandMesh.castShadow = false;
    bowDrawRightHandMesh.receiveShadow = false;
    weaponGroup.add(bowDrawRightHandMesh);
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
    const mergedHands = mergeTaggedHands(staticHandsParts, splitHandGroups);
    staticHandsRoles = mergedHands.roles;
    staticHandsShades = mergedHands.shades;
    staticHandsMesh = new THREE.Mesh(mergedHands.geometry, handsMat);
    staticHandsMesh.castShadow = false;
    staticHandsMesh.receiveShadow = false;
    weaponGroup.add(staticHandsMesh);
  }

  let leftSupportHandMesh: THREE.Mesh | null = null;
  let leftSupportHandRoles: Uint8Array | null = null;
  let leftSupportHandShades: Float32Array | null = null;
  if (leftSupportHandParts.length) {
    const mergedLeftHand = mergeTaggedHands(leftSupportHandParts, splitHandGroups);
    leftSupportHandRoles = mergedLeftHand.roles;
    leftSupportHandShades = mergedLeftHand.shades;
    leftSupportHandMesh = new THREE.Mesh(mergedLeftHand.geometry, handsMat);
    leftSupportHandMesh.name = 'fps_left_support_hand';
    leftSupportHandMesh.castShadow = false;
    leftSupportHandMesh.receiveShadow = false;
    weaponGroup.add(leftSupportHandMesh);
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
    // Sculpted clenched gloved fist + molded carbon knuckle armor (role 3) + 4 curled fingers + locked thumb
    { geom: xf(makeRoundedBox(0.05, 0.058, 0.072, 0.013, 4), 0.0, -0.006, -0.048, 0, 0, 0, 0xffffff), role: 0, shade: 0.98 },
    { geom: xf(makeChamferedBox(0.013, 0.043, 0.055, 0.004), -0.0225, 0.0, -0.046, 0, 0, 0, 0xffffff), role: 3, shade: 1.05 },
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
  const mergedKnifeArm = mergeTaggedHands(knifeHandParts, splitHandGroups);
  const knifeArmMesh = new THREE.Mesh(mergedKnifeArm.geometry, handsMat);
  knifeArmMesh.castShadow = false;
  knifeArmMesh.receiveShadow = false;
  knifeGroup.add(knifeArmMesh);
  root.add(knifeGroup);

  // =========================================================================
  // FIELD FIRST-AID TRAUMA AUTO-INJECTOR HEAL (hidden unless healing!)
  // =========================================================================
  const healGroup = new THREE.Group();
  healGroup.name = 'fps_field_heal';
  healGroup.visible = false;

  const healPropGeom = mergeAndDispose([
    // Tactical olive-drab auto-injector lower/mid barrel + flared clinical-white collar + vivid orange plunger cap!
    xf(
      makeLathePart(
        [
          [0.0028, -0.088],
          [0.0046, -0.068],
          [0.0095, -0.056],
          [0.0138, -0.048],
          [0.0138, 0.048],
          [0.0155, 0.052],
          [0.0155, 0.062],
          [0.0110, 0.064],
          [0.0004, 0.064]
        ],
        20
      ),
      0,
      0,
      0,
      0,
      0,
      0,
      0x586647
    ),
    // Crisp white clinical sleeve & instruction band above grip fingers
    xf(new THREE.CylinderGeometry(0.0143, 0.0143, 0.042, 18), 0, 0.028, 0, 0, 0, 0, 0xd8dce0),
    // Bio-gel status stripe (high contrast vs dark gloves)
    xf(new THREE.CylinderGeometry(0.0146, 0.0146, 0.009, 18), 0, 0.012, 0, 0, 0, 0, 0x38b878),
    // Bright orange thumb-safety actuator cap clearly visible above curled right fist
    xf(new THREE.CylinderGeometry(0.0152, 0.0160, 0.022, 18), 0, 0.066, 0, 0, 0, 0, 0xe8641e),
    xf(new THREE.CylinderGeometry(0.0126, 0.0146, 0.008, 18), 0, 0.079, 0, 0, 0, 0, 0xf27d32),
    // Brushed steel sterile needle shroud at bottom tip
    xf(new THREE.CylinderGeometry(0.0034, 0.0052, 0.026, 14), 0, -0.078, 0, 0, 0, 0, KNIFE_EDGE)
  ]);
  const healPropMesh = new THREE.Mesh(healPropGeom, weaponMat);
  healPropMesh.castShadow = false;
  healPropMesh.receiveShadow = false;
  healGroup.add(healPropMesh);

  const healArmParts: TaggedHandPart[] = [
    // Right gloved hand clutching trauma injector + role 3 carbon knuckles
    { geom: xf(makeRoundedBox(0.046, 0.054, 0.062, 0.012, 4), 0.014, 0.002, 0.012, 0.22, 0, 0.34, 0xffffff), role: 0, shade: 0.98 },
    { geom: xf(makeChamferedBox(0.013, 0.039, 0.047, 0.004), -0.0085, 0.008, 0.014, 0.22, 0, 0.34, 0xffffff), role: 3, shade: 1.05 },
    { geom: xf(new THREE.CapsuleGeometry(0.0068, 0.028, 5, 12), 0.028, 0.014, 0.028, 0.2, 0, Math.PI * 0.48, 0xffffff), role: 0, shade: 0.86 },
    { geom: xf(new THREE.CapsuleGeometry(0.0068, 0.028, 5, 12), 0.03, -0.002, 0.022, 0.2, 0, Math.PI * 0.48, 0xffffff), role: 0, shade: 0.82 },
    { geom: xf(new THREE.CapsuleGeometry(0.0064, 0.026, 5, 12), 0.032, -0.018, 0.016, 0.2, 0, Math.PI * 0.48, 0xffffff), role: 0, shade: 0.78 },
    { geom: xf(new THREE.CapsuleGeometry(0.0084, 0.028, 6, 14), 0.008, 0.038, 0.028, 0.15, 0, 0.12, 0xffffff), role: 0, shade: 0.92 },
    { geom: xf(makeRoundedBox(0.046, 0.044, 0.068, 0.012, 4), 0.088, -0.088, 0.002, -0.08, -0.45, 0.16, 0xffffff), role: 0, shade: 0.96 }
  ];
  pushAlignedArmChain(-0.002, -0.008, -0.014, -0.15, -0.27, -0.34, 0.027, 0.03, 0.046, 0.029, 0.041, 0.4, healArmParts);
  pushAlignedArmChain(0.068, -0.088, -0.012, 0.24, -0.26, -0.28, 0.028, 0.031, 0.048, 0.03, 0.042, 0.39, healArmParts);
  const mergedHealArm = mergeTaggedHands(healArmParts, splitHandGroups);
  const healArmMesh = new THREE.Mesh(mergedHealArm.geometry, handsMat);
  healArmMesh.castShadow = false;
  healArmMesh.receiveShadow = false;
  healGroup.add(healArmMesh);
  root.add(healGroup);

  // =========================================================================
  // POOLED FPP OVERHAND GRENADE THROW HAND (0 DC when idle!)
  // =========================================================================
  const grenadeThrowGroup = new THREE.Group();
  grenadeThrowGroup.name = 'fps_grenade_throw';
  grenadeThrowGroup.visible = false;

  const grenadePropGeom = mergeAndDispose([
    // M67 olive frag body + metallic fuze neck + yellow HE ring + curved steel safety spoon + bright +X pull-ring
    xf(new THREE.SphereGeometry(0.032, 16, 12), 0.0, 0.008, 0.015, 0, 0, 0, 0x4d5a3b, 0.94, 1.12, 0.94),
    xf(new THREE.TorusGeometry(0.030, 0.0028, 6, 18), 0.0, 0.018, 0.015, Math.PI / 2, 0, 0, 0xc8a432),
    xf(new THREE.CylinderGeometry(0.0115, 0.0135, 0.024, 14), 0.0, 0.049, 0.015, 0, 0, 0, STEEL),
    xf(makeChamferedBox(0.020, 0.010, 0.016, 0.002), 0.0, 0.061, 0.015, 0, 0, 0, DARK_STEEL),
    xf(makeChamferedBox(0.008, 0.056, 0.014, 0.002), -0.024, 0.028, 0.015, 0, 0, 0.24, STEEL),
    // Safety pin & pull-ring clearly exposed on +X (screen left) for left-hand pinch!
    xf(new THREE.CylinderGeometry(0.0022, 0.0022, 0.026, 8), 0.012, 0.056, 0.015, 0, 0, Math.PI / 2, KNIFE_EDGE),
    xf(new THREE.TorusGeometry(0.0135, 0.0022, 8, 18), 0.035, 0.056, 0.015, 0, 0.25, 0, KNIFE_EDGE)
  ]);
  const grenadePropMesh = new THREE.Mesh(grenadePropGeom, weaponMat);
  grenadePropMesh.castShadow = false;
  grenadePropMesh.receiveShadow = false;
  grenadeThrowGroup.add(grenadePropMesh);

  const grenadeHandParts: TaggedHandPart[] = [
    { geom: xf(makeRoundedBox(0.048, 0.056, 0.064, 0.012, 4), -0.014, -0.006, 0.004, 0.1, 0, 0.14, 0xffffff), role: 0, shade: 0.98 },
    { geom: xf(makeChamferedBox(0.013, 0.04, 0.044, 0.004), -0.034, -0.002, 0.012, 0.1, 0, 0.14, 0xffffff), role: 3, shade: 1.05 },
    { geom: xf(new THREE.CapsuleGeometry(0.007, 0.03, 5, 12), 0.008, 0.012, 0.034, 0.15, 0, Math.PI * 0.45, 0xffffff), role: 0, shade: 0.88 },
    { geom: xf(new THREE.CapsuleGeometry(0.007, 0.03, 5, 12), 0.01, -0.004, 0.03, 0.15, 0, Math.PI * 0.45, 0xffffff), role: 0, shade: 0.84 },
    { geom: xf(new THREE.CapsuleGeometry(0.0065, 0.028, 5, 12), 0.009, -0.02, 0.024, 0.15, 0, Math.PI * 0.45, 0xffffff), role: 0, shade: 0.8 },
    { geom: xf(new THREE.CapsuleGeometry(0.0082, 0.028, 6, 12), -0.006, 0.026, 0.002, 0.35, 0, -0.28, 0xffffff), role: 0, shade: 0.92 }
  ];
  pushAlignedArmChain(-0.02, -0.028, -0.016, -0.18, -0.28, -0.34, 0.027, 0.03, 0.046, 0.029, 0.041, 0.4, grenadeHandParts);
  const mergedGrenadeHand = mergeTaggedHands(grenadeHandParts, splitHandGroups);
  const grenadeHandMesh = new THREE.Mesh(mergedGrenadeHand.geometry, handsMat);
  grenadeHandMesh.castShadow = false;
  grenadeHandMesh.receiveShadow = false;
  grenadeThrowGroup.add(grenadeHandMesh);
  root.add(grenadeThrowGroup);

  // Apply initial survivor sleeve/glove/cuff appearance immediately
  let curSleeveHex = sleeveColorHex;
  let curGloveHex = gloveColorHex;
  let curCuffHex = cuffColorHex ?? DARK_STEEL;

  const resolvePresetCuffHex = (sHex: number, gHex: number): number | null => {
    for (const key in SURVIVOR_APPEARANCE_PRESETS) {
      const p = SURVIVOR_APPEARANCE_PRESETS[key];
      if (p && p.sleeveHex === sHex && p.gloveHex === gHex) {
        return p.cuffHex;
      }
    }
    return null;
  };

  const setAppearance = (nextSleeveHex: number, nextGloveHex?: number, nextCuffHex?: number) => {
    curSleeveHex = nextSleeveHex;
    if (nextGloveHex !== undefined) {
      curGloveHex = nextGloveHex;
    }
    if (nextCuffHex !== undefined) {
      curCuffHex = nextCuffHex;
    } else {
      const presetCuff = resolvePresetCuffHex(curSleeveHex, curGloveHex);
      if (presetCuff !== null) {
        curCuffHex = presetCuff;
      } else {
        _tmpCuffColor.setHex(curSleeveHex).multiplyScalar(0.55);
        curCuffHex = _tmpCuffColor.getHex();
      }
    }
    if (fppHands) {
      fppHands.setAppearance(curSleeveHex, curGloveHex, curCuffHex);
    }
    if (staticHandsMesh && staticHandsRoles && staticHandsShades) {
      paintHandRoles(staticHandsMesh.geometry, staticHandsRoles, staticHandsShades, curSleeveHex, curGloveHex, curCuffHex);
    }
    if (leftSupportHandMesh && leftSupportHandRoles && leftSupportHandShades) {
      paintHandRoles(
        leftSupportHandMesh.geometry,
        leftSupportHandRoles,
        leftSupportHandShades,
        curSleeveHex,
        curGloveHex,
        curCuffHex
      );
    }
    if (crowbarHeavyLeftArmMesh && crowbarHeavyLeftRoles && crowbarHeavyLeftShades) {
      paintHandRoles(
        crowbarHeavyLeftArmMesh.geometry,
        crowbarHeavyLeftRoles,
        crowbarHeavyLeftShades,
        curSleeveHex,
        curGloveHex,
        curCuffHex
      );
    }
    if (bowDrawRightHandMesh && bowDrawRightRoles && bowDrawRightShades) {
      paintHandRoles(
        bowDrawRightHandMesh.geometry,
        bowDrawRightRoles,
        bowDrawRightShades,
        curSleeveHex,
        curGloveHex,
        curCuffHex
      );
    }
    paintHandRoles(knifeArmMesh.geometry, mergedKnifeArm.roles, mergedKnifeArm.shades, curSleeveHex, curGloveHex, curCuffHex);
    paintHandRoles(healArmMesh.geometry, mergedHealArm.roles, mergedHealArm.shades, curSleeveHex, curGloveHex, curCuffHex);
    paintHandRoles(
      grenadeHandMesh.geometry,
      mergedGrenadeHand.roles,
      mergedGrenadeHand.shades,
      curSleeveHex,
      curGloveHex,
      curCuffHex
    );
  };
  let fppHands: FppHandsController | null = null;
  let lastBowDrawRightX = bowNockBaseX;
  let lastBowDrawRightY = bowNockBaseY;
  let lastBowDrawRightZ = bowNockBaseZ;
  let rigDisposedRef = false;
  const _fppUpdateState = {
    weaponGroup,
    knifeGroup,
    healGroup,
    grenadeThrowGroup,
    magazine: null as THREE.Object3D | null,
    magDropY: 0,
    magDropZ: 0,
    reloadRack: 0,
    isKnifeActive: false,
    isHealActive: false,
    healProgress: 0,
    isGrenadeActive: false,
    grenadeProgress: 0,
    isHeavyMelee: false,
    isSprinting: false,
    isAds: false,
    adsBlend: 0,
    kickZ: 0,
    reloadRatio: 0,
    lhOffX: 0,
    lhOffY: 0,
    lhOffZ: 0,
    bowDrawRightPosX: bowNockBaseX,
    bowDrawRightPosY: bowNockBaseY,
    bowDrawRightPosZ: bowNockBaseZ,
    bowCharge: 0,
    holsterClamped: 0
  };
  const hideProceduralHandsForFpp = () => {
    if (staticHandsMesh) staticHandsMesh.visible = false;
    if (leftSupportHandMesh) leftSupportHandMesh.visible = false;
    if (crowbarHeavyLeftArmMesh) crowbarHeavyLeftArmMesh.visible = false;
    if (bowDrawRightHandMesh) bowDrawRightHandMesh.visible = false;
    knifeArmMesh.visible = false;
    healArmMesh.visible = false;
    grenadeHandMesh.visible = false;
  };
  const attachFppHands = (masterScene: THREE.Group) => {
    if (rigDisposedRef || fppHands) return;
    const ctrl = createFppHandsController(
      masterScene,
      weaponId,
      isMobile,
      maxAniso,
      curSleeveHex,
      curGloveHex,
      curCuffHex
    );
    if (!ctrl) return;
    fppHands = ctrl;
    root.add(ctrl.root);
    hideProceduralHandsForFpp();
  };
  setAppearance(sleeveColorHex, gloveColorHex, cuffColorHex);
  const cachedFppMaster = assets?.getFppHandsMaster?.() ?? null;
  if (cachedFppMaster) {
    attachFppHands(cachedFppMaster);
  } else if (assets?.ensureFppHandsLoaded) {
    void assets
      .ensureFppHandsLoaded()
      .then((master) => {
        if (master && !rigDisposedRef) {
          attachFppHands(master);
        }
      })
      .catch((err) => {
        console.warn('[ViewmodelBuilder] FPP hands load failed:', err);
      });
  }

  // Muzzle, ejection port & exact 3D red-dot / sight-center anchors
  const muzzle = new THREE.Object3D();
  muzzle.name = 'muzzle';
  muzzle.position.set(muzzleX, muzzleY, muzzleZ);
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
  let swayLagX = 0;
  let swayLagY = 0;
  let targetBowCharge = 0;
  let currentBowCharge = 0;
  let bowHasArrow = true;
  let meleeSlashTimer = 0;
  let meleeSlashDuration = 0.26;
  let isHeavyMelee = false;
  let healActive = false;
  let healProgress = 0;
  let rigDisposed = false;

  // EXACT sight alignment offsets derived directly from weapon-local sight center:
  // With fpsViewmodelAnchor rotation (0, Math.PI, 0) & adsRot = (0, 0, 0), sight center projects to EXACT NDC (0.000, 0.000)!
  const sightLocalPos = new THREE.Vector3(sightLocalX, sightLocalY, sightLocalZ);
  const adsOffset = new THREE.Vector3(-sightLocalX, -sightLocalY, adsZ);
  const hipOffset = new THREE.Vector3(hipX, hipY, hipZ);

  const getSightWorldPosition = (out: THREE.Vector3): THREE.Vector3 | null => {
    sightAnchor.updateWorldMatrix(true, false);
    return sightAnchor.getWorldPosition(out);
  };

  const setBowCharge = (charge: number, hasArrow?: boolean) => {
    targetBowCharge = THREE.MathUtils.clamp(charge, 0, 1);
    if (hasArrow !== undefined) {
      bowHasArrow = hasArrow;
    }
  };

  const setExtendedMagVisual = (enabled: boolean) => {
    if (magazine && weaponId !== 'compound_bow' && weaponId !== 'barbed_crowbar') {
      magazine.scale.set(1, enabled ? 1.24 : 1.0, 1);
    }
  };

  const triggerMeleeSlash = (heavy = false) => {
    isHeavyMelee = Boolean(heavy);
    meleeSlashDuration = weaponId === 'barbed_crowbar' ? (isHeavyMelee ? 0.52 : 0.3) : isHeavyMelee ? 0.4 : 0.26;
    meleeSlashTimer = meleeSlashDuration;
  };

  const applyHealGroupPose = (p: number) => {
    const baseX = THREE.MathUtils.lerp(hipOffset.x, adsOffset.x, adsBlend);
    const baseY = THREE.MathUtils.lerp(hipOffset.y, adsOffset.y, adsBlend);
    const baseZ = THREE.MathUtils.lerp(hipOffset.z, adsOffset.z, adsBlend);

    const raise = p < 0.28 ? p / 0.28 : p > 0.72 ? (1 - p) / 0.28 : 1.0;
    const ease = raise * raise * (3 - 2 * raise);
    const plunge = p > 0.32 && p < 0.68 ? Math.sin(((p - 0.32) / 0.36) * Math.PI) : 0;

    const camX = THREE.MathUtils.lerp(0.16, 0.075, ease) - plunge * 0.012;
    const camY = THREE.MathUtils.lerp(-0.28, -0.115, ease) - plunge * 0.022;
    const camZ = THREE.MathUtils.lerp(-0.32, -0.36, ease) - plunge * 0.016;

    healGroup.position.set(baseX - camX, camY - baseY, baseZ - camZ);
    healGroup.rotation.set(0.12 * ease + plunge * 0.14, 0.18 * ease, 0.22 * ease);
    healPropMesh.position.set(0, -plunge * 0.014, 0);
  };

  const triggerHealInjector = (progress: number) => {
    if (!Number.isFinite(progress) || progress <= 0.001 || progress >= 0.999) {
      healActive = false;
      healProgress = 0;
      healGroup.visible = false;
      return;
    }
    healActive = true;
    healProgress = THREE.MathUtils.clamp(progress, 0, 1);
    healGroup.visible = true;
    applyHealGroupPose(healProgress);
  };

  const triggerFlash = (intensity = 1.0) => {
    if (weaponId === 'barbed_crowbar') {
      return;
    }
    flashTimer = 0.082;
    const hasFlash = weaponId !== 'compound_bow';
    muzzleFlash.visible = hasFlash;
    const sc =
      (weaponId === 'benelli_m4'
        ? 1.62
        : weaponId === 'glock17_sup'
        ? 0.42
        : weaponId === 'tactical_pistol'
        ? 0.94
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
          : weaponId === 'tactical_pistol'
          ? 0.036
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
          : weaponId === 'tactical_pistol'
          ? 0.082
          : weaponId === 'vector_45'
          ? 0.03
          : 0.052)
    );
    if (weaponId === 'compound_bow') {
      targetBowCharge = 0;
      currentBowCharge = 0;
    }
  };

  const disposeRig = () => {
    if (rigDisposed) return;
    rigDisposed = true;
    rigDisposedRef = true;
    if (fppHands) {
      fppHands.dispose();
      fppHands = null;
    }
    root.traverse((obj) => {
      const m = obj as THREE.Mesh;
      if (m.geometry && !m.userData?.sharedGeometry && !m.geometry.userData?.sharedGeometry) {
        m.geometry.dispose();
      }
      if (m.material) {
        const mats = Array.isArray(m.material) ? m.material : [m.material];
        for (const mat of mats) {
          if (!mat.userData?.sharedMaterial) {
            mat.dispose();
          }
        }
      }
    });
    activeViewmodelRigCount = Math.max(0, activeViewmodelRigCount - 1);
    if (activeViewmodelRigCount === 0) {
      disposeViewmodelProceduralTextures();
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
    triggerHealInjector,
    triggerFlash,
    dispose: disposeRig,
    update: (
      dt: number,
      recoilPitch: number,
      reloadRatio: number,
      isAds: boolean,
      moveRatio: number,
      timeSec: number,
      steadyBreathOverride?: boolean,
      isSprinting = false,
      syncedAdsLerp?: number,
      lookYawVel = 0,
      lookPitchVel = 0,
      _strideBobVert = 0,
      strideBobLat = 0,
      landingDipY = 0,
      holsterBlend = 0,
      grenadeThrowProgress = 0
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

      // Angular-velocity weapon lag sway (heavily damped 85% in ADS so optics stay locked to target)
      const lagDamp = 1 - adsBlend * 0.85;
      const targetLagX = THREE.MathUtils.clamp(-lookYawVel * 0.0065, -0.028, 0.028) * lagDamp;
      const targetLagY = THREE.MathUtils.clamp(-lookPitchVel * 0.0055, -0.022, 0.022) * lagDamp;
      const lagAlpha = dt > 0 ? 1 - Math.exp(-14 * dt) : 1;
      swayLagX += (targetLagX - swayLagX) * lagAlpha;
      swayLagY += (targetLagY - swayLagY) * lagAlpha;
      if (Math.abs(swayLagX) < 0.00003) swayLagX = 0;
      if (Math.abs(swayLagY) < 0.00003) swayLagY = 0;

      // C1-smooth raised-cosine bolt / slide reciprocation on firing AND tactile bolt-rack at end of reload (0.04..0.19)
      let reloadRack = 0;
      if (reloadRatio > 0.04 && reloadRatio < 0.19) {
        const ru = (reloadRatio - 0.04) / 0.15;
        reloadRack = (0.5 - 0.5 * Math.cos(ru * Math.PI * 2)) * 0.048;
      }
      if (slideOrBolt) {
        const fireTravel =
          kickZ *
          (weaponId === 'glock17_sup' || weaponId === 'tactical_pistol'
            ? 1.35
            : weaponId === 'vector_45'
            ? 1.25
            : 0.95);
        slideOrBolt.position.z = slideBaseZ + slideKickDir * (fireTravel + reloadRack);
      }

      // Compound Bow dynamic 3D braided bowstring + nocked carbon arrow + right archery draw hand!
      if (weaponId === 'compound_bow') {
        const effectiveTarget = reloadRatio > 0 || !bowHasArrow ? 0 : targetBowCharge;
        const bowAlpha = dt > 0 ? 1 - Math.exp(-16 * dt) : 1;
        currentBowCharge += (effectiveTarget - currentBowCharge) * bowAlpha;
        if (Math.abs(currentBowCharge - effectiveTarget) < 0.0004) {
          currentBowCharge = effectiveTarget;
        }
        const pull = currentBowCharge * THREE.MathUtils.lerp(0.22, 0.145, adsBlend);
        const drawShiftX = -currentBowCharge * THREE.MathUtils.lerp(0.115, 0.105, adsBlend);
        const drawShiftY = -currentBowCharge * THREE.MathUtils.lerp(0.024, 0.036, adsBlend);
        const liveNockX = bowNockBaseX - bowArrowDir.x * pull + drawShiftX;
        const liveNockY = bowNockBaseY - bowArrowDir.y * pull + drawShiftY;
        const liveNockZ = bowNockBaseZ - bowArrowDir.z * pull;

        if (bowStringMesh) {
          updateFpsBowStringMesh(
            bowStringMesh.geometry,
            bowUpperCamX,
            bowUpperCamY,
            bowUpperCamZ,
            liveNockX,
            liveNockY,
            liveNockZ,
            bowLowerCamX,
            bowLowerCamY,
            bowLowerCamZ
          );
        }
        if (bowArrowMesh) {
          if (reloadRatio > 0) {
            bowArrowMesh.visible = true;
            // C1-smooth quiver-to-rest nocking curve
            const lift = smootherstep01(reloadRatio);
            bowArrowMesh.position.set(
              bowNockBaseX - lift * 0.14,
              bowNockBaseY - lift * 0.24,
              bowNockBaseZ - lift * 0.18
            );
            const dx = bowRestX - bowNockBaseX;
            const dy = bowRestY - bowNockBaseY;
            const dz = bowRestZ - bowNockBaseZ;
            const len = Math.hypot(dx, dy, dz) || 1;
            bowArrowMesh.rotation.set(-Math.asin(THREE.MathUtils.clamp(dy / len, -1, 1)), Math.atan2(dx, dz), 0);
          } else {
            bowArrowMesh.visible = bowHasArrow;
            bowArrowMesh.position.set(liveNockX, liveNockY, liveNockZ);
            const dx = bowRestX - liveNockX;
            const dy = bowRestY - liveNockY;
            const dz = bowRestZ - liveNockZ;
            const len = Math.hypot(dx, dy, dz) || 1;
            bowArrowMesh.rotation.set(-Math.asin(THREE.MathUtils.clamp(dy / len, -1, 1)), Math.atan2(dx, dz), 0);
          }
        }
        if (reloadRatio > 0) {
          const lift = smootherstep01(reloadRatio);
          lastBowDrawRightX = bowNockBaseX - lift * 0.14;
          lastBowDrawRightY = bowNockBaseY - lift * 0.24;
          lastBowDrawRightZ = bowNockBaseZ - lift * 0.18;
        } else {
          lastBowDrawRightX = liveNockX;
          lastBowDrawRightY = liveNockY;
          lastBowDrawRightZ = liveNockZ;
        }
        if (bowDrawRightHandMesh && !fppHands) {
          bowDrawRightHandMesh.position.set(lastBowDrawRightX, lastBowDrawRightY, lastBowDrawRightZ);
        }
      }

      // Single-source vertical bob: CameraController drives vertical stride bob on camera & fpsViewmodelAnchor;
      // ViewmodelBuilder adds ONLY gentle organic breathing sway + subtle lateral figure-8 accent (ZERO double vertical bob!).
      const isSteady = Boolean(steadyBreathOverride ?? rig.steadyBreathActive);
      const swayMult = isSteady ? 0.1 : 1.0;
      const hasExternalStride = Math.abs(strideBobLat) > 1e-5;
      const hipSwayX = hasExternalStride
        ? strideBobLat * 0.0045 * swayMult
        : Math.sin(timeSec * 5.25) * 0.004 * (0.2 + moveRatio * 0.8) * swayMult;
      const hipSwayY = Math.sin(timeSec * 1.9) * 0.0022 * swayMult;
      const adsSwayAmt = (moveRatio > 0.05 ? 0.0001 : 0.00003) * swayMult;
      const adsSwayX = Math.sin(timeSec * 2.1) * adsSwayAmt;
      const adsSwayY = Math.sin(timeSec * 1.65) * adsSwayAmt;
      const swayX = THREE.MathUtils.lerp(hipSwayX, adsSwayX, adsBlend) + swayLagX;
      const swayY = THREE.MathUtils.lerp(hipSwayY, adsSwayY, adsBlend) - swayLagY;

      // C1-Continuous Reload Animation (zero snap jumps or slope kinks at 1.0 / 0.82 / 0.22 / 0.11 / 0.0!)
      let reloadRotZ = 0;
      let reloadRotX = 0;
      let reloadDipY = 0;
      let reloadPushX = 0;
      let lhOffX = 0;
      let lhOffY = 0;
      let lhOffZ = 0;
      let lhRotX = 0;
      let lhRotZ = 0;
      const isPistol = weaponId === 'glock17_sup' || weaponId === 'tactical_pistol';
      if (reloadRatio > 0 && weaponId !== 'barbed_crowbar') {
        const env = 0.5 - 0.5 * Math.cos(reloadRatio * Math.PI * 2);
        if (weaponId === 'benelli_m4') {
          // Shotgun tube-feed cant exposing bottom port + 3 C1-smooth shell-insertion pulses
          const shellPulse =
            reloadRatio > 0.2 && reloadRatio < 0.82
              ? (0.5 - 0.5 * Math.cos(((reloadRatio - 0.2) / 0.62) * Math.PI * 6)) * 0.018
              : 0;
          reloadRotZ = 0.66 * env;
          reloadRotX = 0.18 * env + shellPulse * 3.0;
          reloadDipY = -0.055 * env + shellPulse;
          const reachEase =
            reloadRatio > 0.82
              ? smootherstep01((1.0 - reloadRatio) / 0.18)
              : reloadRatio < 0.2
              ? smootherstep01(reloadRatio / 0.2)
              : 1.0;
          lhOffX = -0.012 * reachEase;
          lhOffY = -0.055 * reachEase + shellPulse * 1.9;
          lhOffZ = -0.175 * reachEase;
          lhRotX = 0.18 * reachEase - shellPulse * 2.5;
          lhRotZ = -0.22 * reachEase;
        } else if (weaponId === 'compound_bow') {
          reloadRotZ = -0.26 * env;
          reloadRotX = -0.2 * env;
          reloadDipY = -0.06 * env;
        } else if (isPistol) {
          // C1-smooth tactical pistol workspace reload (lift/cant -> mag drop/seat -> slide rack -> return)
          const seatBump =
            reloadRatio > 0.18 && reloadRatio < 0.3
              ? (0.5 - 0.5 * Math.cos(((reloadRatio - 0.18) / 0.12) * Math.PI * 2)) * 0.018
              : 0;
          reloadRotZ = 0.82 * env;
          reloadRotX = -0.22 * env + seatBump * 2.2;
          reloadDipY = 0.095 * env + seatBump;
          reloadPushX = 0.068 * env;
          if (reloadRatio > 0.22 && reloadRatio < 0.84) {
            const mp = 0.5 - 0.5 * Math.cos(((reloadRatio - 0.22) / 0.62) * Math.PI * 2);
            lhOffX = 0.014 * mp;
            lhOffY = mp * magDropDirY * 1.15 - 0.025 * mp;
            lhOffZ = mp * magDropDirZ * 1.1;
            lhRotZ = -0.18 * mp;
          } else if (reloadRatio > 0.0 && reloadRatio <= 0.22) {
            const rackEnv = 0.5 - 0.5 * Math.cos((reloadRatio / 0.22) * Math.PI * 2);
            lhOffX = 0.012 * rackEnv;
            lhOffY = 0.072 * rackEnv;
            lhOffZ = 0.01 * rackEnv + slideKickDir * reloadRack * 1.1;
            lhRotX = -0.16 * rackEnv;
          }
        } else {
          // C1-continuous Rifle / SMG / Sniper tactical mag-swap (ZERO +19cm snap jump at reloadRatio = 0.22!)
          const seatBump =
            reloadRatio > 0.18 && reloadRatio < 0.3
              ? (0.5 - 0.5 * Math.cos(((reloadRatio - 0.18) / 0.12) * Math.PI * 2)) * 0.02
              : 0;
          reloadRotZ = 0.50 * env;
          reloadRotX = -0.10 * env + seatBump * 2.5;
          reloadDipY = 0.055 * env + seatBump;
          reloadPushX = -0.028 * env;
          const toMagZ = weaponId === 'vector_45' ? -0.09 : weaponId === 'mp5a3' ? -0.14 : -0.19;
          if (reloadRatio > 0.82) {
            // Forend (0,0,0) -> Magwell (0, -0.036, toMagZ), rot (0, -0.22)
            const u = smootherstep01((1.0 - reloadRatio) / 0.18);
            lhOffY = -0.036 * u;
            lhOffZ = toMagZ * u;
            lhRotZ = -0.22 * u;
          } else if (reloadRatio > 0.22) {
            // Pull empty mag down & seat fresh mag cleanly back to exact Magwell knot (0, -0.036, toMagZ), slope=0 at endpoints!
            const mp = 0.5 - 0.5 * Math.cos(((reloadRatio - 0.22) / 0.6) * Math.PI * 2);
            lhOffX = 0.012 * mp;
            lhOffY = -0.036 + mp * magDropDirY * 0.92;
            lhOffZ = toMagZ + mp * magDropDirZ;
            lhRotX = 0.16 * mp;
            lhRotZ = -0.22;
          } else if (reloadRatio > 0.11) {
            // Smooth C1 transition UP from Magwell (0, -0.036, toMagZ) -> Charging Handle (0.016, 0.056, toMagZ * 0.88)!
            const u = smootherstep01((0.22 - reloadRatio) / 0.11);
            lhOffX = 0.016 * u;
            lhOffY = THREE.MathUtils.lerp(-0.036, 0.056, u);
            lhOffZ = THREE.MathUtils.lerp(toMagZ, toMagZ * 0.88, u) + slideKickDir * reloadRack * 1.15;
            lhRotX = -0.14 * u;
            lhRotZ = THREE.MathUtils.lerp(-0.22, -0.14, u);
          } else {
            // Smooth C1 return from Charging Handle -> Forend (0, 0, 0)
            const u = smootherstep01((0.11 - reloadRatio) / 0.11);
            const invU = 1 - u;
            lhOffX = 0.016 * invU;
            lhOffY = 0.056 * invU;
            lhOffZ = toMagZ * 0.88 * invU + slideKickDir * reloadRack * 1.15;
            lhRotX = -0.14 * invU;
            lhRotZ = -0.14 * invU;
          }
        }

        if (magazine) {
          // Forward reload progress p in [0..1] (reloadRatio counts DOWN from 1 -> 0):
          //   0.00..0.16: reach for magwell (old mag seated)
          //   0.16..0.44: OLD empty magazine physically pulled out & stripped downward!
          //   0.44..0.56: EMPTY MAGWELL nadir (magazine.visible = false while hand grabs fresh mag!)
          //   0.56..0.80: FRESH magazine rises from below, pauses briefly at magwell lip, then snaps seated flush!
          //   0.80..1.00: seated flush while bolt/slide racks & weapon recovers!
          const p = THREE.MathUtils.clamp(1.0 - reloadRatio, 0, 1);
          if (p < 0.16) {
            magazine.visible = true;
            magazine.position.set(0, 0, 0);
            magazine.rotation.set(0, 0, 0);
          } else if (p < 0.44) {
            const t = smootherstep01((p - 0.16) / 0.28);
            magazine.visible = true;
            magazine.position.set(0, t * magDropDirY * 1.15, t * magDropDirZ * 1.15);
            magazine.rotation.set(-t * (isPistol ? 0.16 : 0.26), 0, t * (isPistol ? 0.12 : 0.14));
          } else if (p < 0.56) {
            magazine.visible = false;
            magazine.position.set(0, magDropDirY * 1.15, magDropDirZ * 1.15);
            magazine.rotation.set(0, 0, 0);
          } else if (p < 0.80) {
            const u = (p - 0.56) / 0.24;
            // Subtle tactile magwell lip alignment pause around u=0.62 before crisp final slap home!
            const guided =
              u < 0.65
                ? smootherstep01(u / 0.65) * 0.82
                : 0.82 + smootherstep01((u - 0.65) / 0.35) * 0.18;
            const t = 1.0 - guided;
            magazine.visible = true;
            magazine.position.set(0, t * magDropDirY * 1.15, t * magDropDirZ * 1.15);
            magazine.rotation.set(-t * (isPistol ? 0.12 : 0.18), 0, t * (isPistol ? 0.08 : 0.10));
          } else {
            magazine.visible = true;
            magazine.position.set(0, 0, 0);
            magazine.rotation.set(0, 0, 0);
          }
        }
      } else if (magazine) {
        magazine.visible = true;
        magazine.position.set(0, 0, 0);
        magazine.rotation.set(0, 0, 0);
      }

      if (leftSupportHandMesh) {
        leftSupportHandMesh.position.set(lhOffX, lhOffY, lhOffZ);
        leftSupportHandMesh.rotation.set(lhRotX, 0, lhRotZ);
      }

      // Connected Animated FPS Melee
      let meleeOffsetX = 0;
      let meleeOffsetY = 0;
      let meleeOffsetZ = 0;
      let meleeRotX = 0;
      let meleeRotY = 0;
      let meleeRotZ = 0;

      if (meleeSlashTimer > 0) {
        meleeSlashTimer = Math.max(0, meleeSlashTimer - dt);
        const p = THREE.MathUtils.clamp(1 - meleeSlashTimer / Math.max(0.01, meleeSlashDuration), 0, 1);
        const baseX = THREE.MathUtils.lerp(hipOffset.x, adsOffset.x, adsBlend);
        const baseY = THREE.MathUtils.lerp(hipOffset.y, adsOffset.y, adsBlend);
        const baseZ = THREE.MathUtils.lerp(hipOffset.z, adsOffset.z, adsBlend);

        if (weaponId === 'barbed_crowbar') {
          knifeGroup.visible = false;
          if (crowbarHeavyLeftArmMesh) {
            crowbarHeavyLeftArmMesh.visible = !fppHands && isHeavyMelee;
          }

          let camX = baseX;
          let camY = baseY;
          let camZ = baseZ;

          if (!isHeavyMelee) {
            if (p < 0.24) {
              const w = p / 0.24;
              const smoothW = w * w * (3 - 2 * w);
              camX = THREE.MathUtils.lerp(baseX, 0.34, smoothW);
              camY = THREE.MathUtils.lerp(baseY, -0.09, smoothW);
              camZ = THREE.MathUtils.lerp(baseZ, -0.35, smoothW);
              meleeRotX = THREE.MathUtils.lerp(0, 0.52, smoothW);
              meleeRotY = THREE.MathUtils.lerp(0, -0.45, smoothW);
              meleeRotZ = THREE.MathUtils.lerp(0, -0.96, smoothW);
            } else if (p < 0.68) {
              const s = (p - 0.24) / 0.44;
              const ease = 1 - Math.pow(1 - s, 2.3);
              camX = THREE.MathUtils.lerp(0.34, -0.34, ease);
              camY = THREE.MathUtils.lerp(-0.09, -0.14, ease) + Math.sin(ease * Math.PI) * 0.04;
              camZ = -0.35 - Math.sin(ease * Math.PI) * 0.13;
              meleeRotX = THREE.MathUtils.lerp(0.52, 0.32, ease);
              meleeRotY = THREE.MathUtils.lerp(-0.45, 1.15, ease);
              meleeRotZ = THREE.MathUtils.lerp(-0.96, 0.85, ease);
            } else {
              const r = (p - 0.68) / 0.32;
              const smoothR = r * r * (3 - 2 * r);
              camX = THREE.MathUtils.lerp(-0.34, baseX, smoothR);
              camY = THREE.MathUtils.lerp(-0.14, baseY, smoothR);
              camZ = THREE.MathUtils.lerp(-0.35, baseZ, smoothR);
              meleeRotX = THREE.MathUtils.lerp(0.32, 0, smoothR);
              meleeRotY = THREE.MathUtils.lerp(1.15, 0, smoothR);
              meleeRotZ = THREE.MathUtils.lerp(0.85, 0, smoothR);
            }
          } else {
            if (p < 0.38) {
              const w = p / 0.38;
              const smoothW = w * w * (3 - 2 * w);
              camX = THREE.MathUtils.lerp(baseX, 0.02, smoothW);
              camY = THREE.MathUtils.lerp(baseY, 0.22, smoothW);
              camZ = THREE.MathUtils.lerp(baseZ, -0.35, smoothW);
              meleeRotX = THREE.MathUtils.lerp(0, -0.82, smoothW);
              meleeRotY = THREE.MathUtils.lerp(0, -0.08, smoothW);
              meleeRotZ = THREE.MathUtils.lerp(0, -0.08, smoothW);
            } else if (p < 0.66) {
              const s = (p - 0.38) / 0.28;
              const smash = s * s;
              camX = THREE.MathUtils.lerp(0.02, -0.02, smash);
              camY = THREE.MathUtils.lerp(0.22, -0.22, smash);
              camZ = THREE.MathUtils.lerp(-0.35, -0.49, Math.sin(smash * Math.PI * 0.7));
              meleeRotX = THREE.MathUtils.lerp(-0.82, 1.28, smash);
              meleeRotY = THREE.MathUtils.lerp(-0.08, 0.06, smash);
              meleeRotZ = THREE.MathUtils.lerp(-0.08, 0.14, smash);
            } else if (p < 0.76) {
              const b = Math.sin(((p - 0.66) / 0.1) * Math.PI) * 0.015;
              camX = -0.02;
              camY = -0.22 + b;
              camZ = -0.46;
              meleeRotX = 1.28 - b * 2.0;
              meleeRotY = 0.06;
              meleeRotZ = 0.14;
            } else {
              const r = (p - 0.76) / 0.24;
              const smoothR = r * r * (3 - 2 * r);
              camX = THREE.MathUtils.lerp(-0.02, baseX, smoothR);
              camY = THREE.MathUtils.lerp(-0.22, baseY, smoothR);
              camZ = THREE.MathUtils.lerp(-0.46, baseZ, smoothR);
              meleeRotX = THREE.MathUtils.lerp(1.28, 0, smoothR);
              meleeRotY = THREE.MathUtils.lerp(0.06, 0, smoothR);
              meleeRotZ = THREE.MathUtils.lerp(0.14, 0, smoothR);
            }
          }

          meleeOffsetX = baseX - camX;
          meleeOffsetY = camY - baseY;
          meleeOffsetZ = baseZ - camZ;
        } else {
          const dipEnv = Math.sin(p * Math.PI);
          meleeOffsetY = -0.34 * dipEnv;
          meleeRotX = 0.68 * dipEnv;

          knifeGroup.visible = true;
          const slashT = Math.min(1, p * 1.15);
          const ease = 1 - Math.pow(1 - slashT, 2.0);
          const camX = isHeavyMelee
            ? THREE.MathUtils.lerp(0.20, 0.04, ease)
            : THREE.MathUtils.lerp(0.22, 0.05, ease);
          const camY = isHeavyMelee
            ? THREE.MathUtils.lerp(0.02, -0.16, ease)
            : THREE.MathUtils.lerp(-0.08, -0.15, ease) + Math.sin(ease * Math.PI) * 0.025;
          const camZ = -0.40 - Math.sin(ease * Math.PI) * (isHeavyMelee ? 0.08 : 0.06);

          knifeGroup.position.set(baseX - camX, camY - baseY, baseZ - camZ);
          knifeGroup.rotation.set(
            THREE.MathUtils.lerp(isHeavyMelee ? -0.34 : -0.22, isHeavyMelee ? 0.16 : 0.10, ease),
            THREE.MathUtils.lerp(isHeavyMelee ? 1.12 : 1.18, isHeavyMelee ? 0.78 : 0.85, ease),
            THREE.MathUtils.lerp(isHeavyMelee ? -0.30 : -0.26, isHeavyMelee ? 0.16 : 0.12, ease)
          );
        }
      } else {
        if (knifeGroup.visible) {
          knifeGroup.visible = false;
        }
        if (crowbarHeavyLeftArmMesh && crowbarHeavyLeftArmMesh.visible) {
          crowbarHeavyLeftArmMesh.visible = false;
        }
      }

      // Field First-Aid Auto-Injector Heal dip & prop animation
      let healDipY = 0;
      let healDipRotX = 0;
      if (healActive) {
        const healEnv = Math.sin(healProgress * Math.PI);
        healDipY = -0.38 * healEnv;
        healDipRotX = 0.64 * healEnv;
        healGroup.visible = true;
        applyHealGroupPose(healProgress);
      } else if (healGroup.visible) {
        healGroup.visible = false;
      }

      // Smooth Holster / Stow lower/raise offset + Overhand Grenade Throw dip & pooled right-hand motion!
      const hClamped = THREE.MathUtils.clamp(holsterBlend, 0, 1);
      const hEase = smootherstep01(hClamped);
      const holsterDipY = -0.34 * hEase;
      const holsterDipZ = -0.14 * hEase;
      const holsterRotX = 0.78 * hEase;
      const holsterRotZ = -0.32 * hEase;

      const gProg = THREE.MathUtils.clamp(grenadeThrowProgress, 0, 1);
      let grenadeDipY = 0;
      let grenadeDipRotX = 0;
      if (gProg > 0.005 && gProg < 0.995 && !healActive && meleeSlashTimer <= 0) {
        const gEnv = Math.sin(gProg * Math.PI);
        grenadeDipY = -0.44 * gEnv;
        grenadeDipRotX = 0.68 * gEnv;

        const baseX = THREE.MathUtils.lerp(hipOffset.x, adsOffset.x, adsBlend);
        const baseY = THREE.MathUtils.lerp(hipOffset.y, adsOffset.y, adsBlend);
        const baseZ = THREE.MathUtils.lerp(hipOffset.z, adsOffset.z, adsBlend);
        let camX = 0.24;
        let camY = -0.32;
        let camZ = -0.32;
        let gRotX = 0;
        let gRotZ = 0;
        if (gProg < 0.4) {
          const k = smootherstep01(gProg / 0.4);
          camX = THREE.MathUtils.lerp(0.18, 0.08, k);
          camY = THREE.MathUtils.lerp(-0.24, -0.09, k);
          camZ = THREE.MathUtils.lerp(-0.32, -0.36, k);
          gRotX = -0.14 * k;
          gRotZ = -0.08 * k;
        } else if (gProg < 0.78) {
          const k = smootherstep01((gProg - 0.4) / 0.38);
          camX = THREE.MathUtils.lerp(0.08, 0.04, k);
          camY = THREE.MathUtils.lerp(-0.09, -0.14, k) + Math.sin(k * Math.PI) * 0.07;
          camZ = THREE.MathUtils.lerp(-0.36, -0.52, Math.sin(k * Math.PI * 0.85));
          gRotX = THREE.MathUtils.lerp(-0.14, 0.58, k);
          gRotZ = THREE.MathUtils.lerp(-0.08, 0.24, k);
        } else {
          const k = smootherstep01((gProg - 0.78) / 0.22);
          camX = THREE.MathUtils.lerp(0.04, 0.28, k);
          camY = THREE.MathUtils.lerp(-0.14, -0.38, k);
          camZ = THREE.MathUtils.lerp(-0.42, -0.28, k);
          gRotX = THREE.MathUtils.lerp(0.58, 0.2, k);
          gRotZ = THREE.MathUtils.lerp(0.24, 0, k);
        }
        grenadeThrowGroup.visible = true;
        grenadePropMesh.visible = gProg < 0.5;
        grenadeThrowGroup.position.set(baseX - camX, camY - baseY, baseZ - camZ);
        grenadeThrowGroup.rotation.set(gRotX, 0.12, gRotZ);
      } else if (grenadeThrowGroup.visible) {
        grenadeThrowGroup.visible = false;
      }

      // Hide stowed weapon cleanly once fully lowered (0 DC while running holstered in FPP!)
      weaponGroup.visible = hClamped < 0.96 || meleeSlashTimer > 0;

      // Quadratic hipRotFactor damping prevents firing during 1-Tap ADS raise from bucking awkwardly while centering!
      const oneMinusAds = 1 - adsBlend;
      const hipRotFactor = oneMinusAds * oneMinusAds;
      const targetSprintCant =
        !isAds &&
        adsBlend < 0.08 &&
        reloadRatio <= 0 &&
        meleeSlashTimer <= 0 &&
        !healActive &&
        hClamped < 0.15 &&
        gProg <= 0.005 &&
        isSprinting &&
        moveRatio > 0.35
          ? 0.22
          : 0;
      const sprintCantAlpha = dt > 0 ? 1 - Math.exp(-14 * dt) : 1;
      currentSprintCant += (targetSprintCant - currentSprintCant) * sprintCantAlpha;
      if (Math.abs(currentSprintCant - targetSprintCant) < 0.0005) {
        currentSprintCant = targetSprintCant;
      }

      const landDip = landingDipY * (0.28 * hipRotFactor + 0.05);
      weaponGroup.position.set(
        swayX + reloadPushX + meleeOffsetX,
        -swayY + reloadDipY + meleeOffsetY + healDipY + holsterDipY + grenadeDipY + landDip,
        -kickZ + meleeOffsetZ + holsterDipZ
      );
      // NOTE: fpsViewmodelAnchor has rotation.y = Math.PI, so NEGATIVE rotation.x pitches the +Z muzzle UP!
      // Net pitch compensates fpsViewmodelAnchor's +0.34*recoilPitch so firing ALWAYS kicks UP (zero nose-dive!).
      const adsRecoilScale = 0.26 + 0.74 * hipRotFactor;
      const recoilUpX = -kickRotX * adsRecoilScale - recoilPitch * 0.76 * hipRotFactor;
      weaponGroup.rotation.set(
        recoilUpX +
          (swayLagY * 1.15 - landDip * 0.9) * hipRotFactor +
          reloadRotX +
          meleeRotX +
          healDipRotX +
          holsterRotX +
          grenadeDipRotX,
        (-currentSprintCant * 0.65 + swayLagX * 1.4) * hipRotFactor + meleeRotY,
        reloadRotZ + holsterRotZ + (-currentSprintCant * 0.35 - swayLagX * 1.2) * hipRotFactor + meleeRotZ
      );

      if (fppHands) {
        _fppUpdateState.magazine = magazine;
        _fppUpdateState.magDropY = magDropDirY * 1.15;
        _fppUpdateState.magDropZ = magDropDirZ * 1.15;
        _fppUpdateState.reloadRack = reloadRack;
        _fppUpdateState.isKnifeActive = knifeGroup.visible;
        _fppUpdateState.isHealActive = healActive && healGroup.visible;
        _fppUpdateState.healProgress = healProgress;
        _fppUpdateState.isGrenadeActive = grenadeThrowGroup.visible && !healActive && meleeSlashTimer <= 0;
        _fppUpdateState.grenadeProgress = gProg;
        _fppUpdateState.isHeavyMelee = meleeSlashTimer > 0 && isHeavyMelee;
        _fppUpdateState.isSprinting = isSprinting && moveRatio > 0.35 && !isAds && adsBlend < 0.15;
        _fppUpdateState.isAds = adsBlend > 0.55;
        _fppUpdateState.adsBlend = adsBlend;
        _fppUpdateState.kickZ = kickZ;
        _fppUpdateState.reloadRatio = reloadRatio;
        _fppUpdateState.lhOffX = lhOffX;
        _fppUpdateState.lhOffY = lhOffY;
        _fppUpdateState.lhOffZ = lhOffZ;
        _fppUpdateState.bowDrawRightPosX = lastBowDrawRightX;
        _fppUpdateState.bowDrawRightPosY = lastBowDrawRightY;
        _fppUpdateState.bowDrawRightPosZ = lastBowDrawRightZ;
        _fppUpdateState.bowCharge = currentBowCharge;
        _fppUpdateState.holsterClamped = hClamped;
        fppHands.update(_fppUpdateState);
      }
    }
  };

  rig.setExtendedMagVisual?.(false);
  return rig;
}
