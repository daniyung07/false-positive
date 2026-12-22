import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { detectMobileDevice } from '../config/thermalPresets';
import type { AssetLoader } from '../engine/AssetLoader';
import type { PhysicsWorld, StaticBoxCollider } from '../engine/PhysicsWorld';
import { clearTrackedMaterials, createCutawayStandardMaterial } from '../engine/TSLOcclusion';
import { clearTrackedArenaMaterials, createArenaPBRMaterial } from './ArenaMaterials';
import {
  buildBeveledSlabPart,
  buildChemicalVatParts,
  buildColdVaultSafeGeometry,
  buildDetailedUH60Helicopter,
  buildDrainageGrateParts,
  buildFramedMilitaryCrateGeometry,
  buildIndustrialTurbineParts,
  buildJerseyBarrierGeometry,
  buildParkingWheelStopPart,
  buildRibbedSteelDrumGeometry,
  buildRubbleBermParts,
  buildSafetyBollardParts,
  buildThresholdPlateParts,
  createOrganicPuddleTexture,
  createPuddleRippleNormalTexture,
  extractCachedPropMesh,
  makeWorldTiledBox,
  setChopperCabinLightBudget
} from './PropGeometry';
import { createRadialGlowTexture, createVolumetricBeamMaterial } from './SkyDome';
import type {
  ArenaBounds,
  ArenaCinematicPoints,
  ArenaData,
  ArenaTerminal,
  ArenaTransitGate,
  ArenaZone,
  CoverNode,
  DestructibleProp,
  MinimapFeature,
  MinimapRect,
  NavOffMeshLink,
  ShootableLight
} from './ArenaTypes';

// Module-level zero-allocation scratch objects for frame updates & build helpers
const _sPos = new THREE.Vector3();
const _sQuat = new THREE.Quaternion();
const _sScale = new THREE.Vector3();
const _sEuler = new THREE.Euler();
const _sMat = new THREE.Matrix4();
const _sZeroMat = new THREE.Matrix4().makeScale(0, 0, 0);
const _sWorldPt = new THREE.Vector3();
const _sColor = new THREE.Color();
const _sDir = new THREE.Vector3();
const _sUp = new THREE.Vector3(0, 1, 0);

function ensureUV1(geom: THREE.BufferGeometry): THREE.BufferGeometry {
  const uv = geom.getAttribute('uv');
  if (uv && !geom.getAttribute('uv1')) {
    geom.setAttribute('uv1', uv.clone());
  }
  return geom;
}

/**
 * Merges temporary BufferGeometries and disposes EVERY input geometry immediately to prevent GPU leaks.
 */
function mergeAndDispose(
  parts: THREE.BufferGeometry[],
  options?: { ensureUv1?: boolean; nonIndexed?: boolean }
): THREE.BufferGeometry {
  const ensureUv1 = options?.ensureUv1 ?? true;
  const forceNonIndexed = options?.nonIndexed ?? false;

  let anyIndexed = false;
  let anyNonIndexed = false;
  for (let i = 0; i < parts.length; i++) {
    if (parts[i].index) anyIndexed = true;
    else anyNonIndexed = true;
  }
  const convertAllToNonIndexed = forceNonIndexed || (anyIndexed && anyNonIndexed);

  const normalized: THREE.BufferGeometry[] = [];
  const tempToDispose: THREE.BufferGeometry[] = [];

  for (let i = 0; i < parts.length; i++) {
    const src = parts[i];
    if (convertAllToNonIndexed && src.index) {
      const ni = src.toNonIndexed();
      normalized.push(ni);
      tempToDispose.push(ni);
    } else {
      normalized.push(src);
    }
  }

  const merged = mergeGeometries(normalized, false);

  for (let i = 0; i < parts.length; i++) {
    parts[i].dispose();
  }
  for (let i = 0; i < tempToDispose.length; i++) {
    tempToDispose[i].dispose();
  }

  if (!merged) {
    throw new Error('[Sektor9FactoryBuilder] mergeGeometries returned null');
  }
  if (ensureUv1) {
    ensureUV1(merged);
  }
  return merged;
}

function makePositionedBox(
  w: number,
  h: number,
  d: number,
  x: number,
  y: number,
  z: number,
  ry = 0
): THREE.BufferGeometry {
  const g = new THREE.BoxGeometry(w, h, d);
  _sMat.makeRotationY(ry);
  _sMat.setPosition(x, y, z);
  g.applyMatrix4(_sMat);
  return g;
}

function makePositionedCylinder(
  rt: number,
  rb: number,
  h: number,
  segs: number,
  x: number,
  y: number,
  z: number,
  rx = 0,
  rz = 0
): THREE.BufferGeometry {
  const g = new THREE.CylinderGeometry(rt, rb, h, segs);
  _sEuler.set(rx, 0, rz);
  _sQuat.setFromEuler(_sEuler);
  _sPos.set(x, y, z);
  _sScale.set(1, 1, 1);
  _sMat.compose(_sPos, _sQuat, _sScale);
  g.applyMatrix4(_sMat);
  return g;
}

/**
 * Builds a square steel diagonal bracing strut connecting exact 3D points `a -> b` (0 extra DC when merged!).
 */
function makeDiagonalStrut(
  x0: number,
  y0: number,
  z0: number,
  x1: number,
  y1: number,
  z1: number,
  thickness = 0.14
): THREE.BufferGeometry {
  _sDir.set(x1 - x0, y1 - y0, z1 - z0);
  const len = _sDir.length();
  const g = new THREE.BoxGeometry(thickness, Math.max(0.05, len), thickness);
  if (len > 1e-5) {
    _sDir.divideScalar(len);
    _sQuat.setFromUnitVectors(_sUp, _sDir);
  } else {
    _sQuat.identity();
  }
  _sPos.set((x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5);
  _sScale.set(1, 1, 1);
  _sMat.compose(_sPos, _sQuat, _sScale);
  g.applyMatrix4(_sMat);
  return g;
}

/**
 * Builds a safety yellow-black hazard curb strip with world-scaled UVs along its major axis
 * (matches the 3.4m jersey-barrier hazard stripe density with zero diagonal stretching!).
 */
function makeHazardCurbStrip(
  w: number,
  h: number,
  d: number,
  x: number,
  y: number,
  z: number
): THREE.BufferGeometry {
  const alongZ = d > w;
  const span = alongZ ? d : w;
  const width = alongZ ? w : d;
  const g = new THREE.BoxGeometry(span, h, width);
  const uv = g.getAttribute('uv') as THREE.BufferAttribute;
  const uScale = Math.max(0.25, span / 3.4);
  for (let i = 0; i < uv.count; i++) {
    uv.setX(i, uv.getX(i) * uScale);
  }
  uv.needsUpdate = true;
  if (alongZ) g.rotateY(Math.PI * 0.5);
  g.translate(x, y, z);
  return g;
}

/**
 * Builds an exact sheared-prism sloped ramp slab along X whose TOP surface runs linearly from
 * `(x0, y0)` to `(x1, y1)` with vertical end cuts flush at `x0` & `x1` (ZERO top-deck wedge overshoot!).
 */
function makeSlopedRampX(
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  centerZ: number,
  widthZ: number,
  thickness = 0.28
): THREE.BufferGeometry {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const spanX = Math.max(0.01, Math.abs(dx));
  const cosA = spanX / Math.hypot(spanX, dy);
  const tVert = thickness / Math.max(0.25, cosA);
  const g = new THREE.BoxGeometry(spanX, tVert, widthZ);
  const pos = g.getAttribute('position') as THREE.BufferAttribute;
  const minX = Math.min(x0, x1);
  const yStart = x0 <= x1 ? y0 : y1;
  const yEnd = x0 <= x1 ? y1 : y0;
  for (let i = 0; i < pos.count; i++) {
    const lx = pos.getX(i);
    const ly = pos.getY(i);
    const lz = pos.getZ(i);
    const t = (lx + spanX * 0.5) / spanX;
    const topY = yStart + (yEnd - yStart) * t;
    pos.setXYZ(i, minX + t * spanX, ly > 0 ? topY : topY - tVert, centerZ + lz);
  }
  pos.needsUpdate = true;
  g.computeVertexNormals();
  return g;
}

function createIsotropicBillboardGeometry(): THREE.BufferGeometry {
  const pXY = new THREE.PlaneGeometry(1, 1);
  const pYZ = new THREE.PlaneGeometry(1, 1);
  pYZ.rotateY(Math.PI / 2);
  const pXZ = new THREE.PlaneGeometry(1, 1);
  pXZ.rotateX(-Math.PI / 2);
  return mergeAndDispose([pXY, pYZ, pXZ], { ensureUv1: false });
}

function createGratedCatwalkTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext('2d')!;

  // Dark galvanized industrial steel grating base
  ctx.fillStyle = '#3b434b';
  ctx.fillRect(0, 0, 256, 256);

  // Grating grid cells
  ctx.fillStyle = '#20262b';
  for (let y = 4; y < 256; y += 16) {
    for (let x = 4; x < 256; x += 16) {
      ctx.fillRect(x, y, 10, 10);
    }
  }

  // Brushed steel specular ribs
  ctx.strokeStyle = 'rgba(170, 185, 198, 0.35)';
  ctx.lineWidth = 2;
  for (let i = 0; i <= 256; i += 16) {
    ctx.beginPath();
    ctx.moveTo(i, 0);
    ctx.lineTo(i, 256);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, i);
    ctx.lineTo(256, i);
    ctx.stroke();
  }

  // Subtle yellow edge warning stripe bands
  ctx.fillStyle = 'rgba(218, 162, 34, 0.65)';
  ctx.fillRect(0, 0, 256, 8);
  ctx.fillRect(0, 248, 256, 8);

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(10, 2);
  tex.anisotropy = 4;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createContainerTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 256;
  const ctx = c.getContext('2d')!;

  ctx.fillStyle = '#adb5bc';
  ctx.fillRect(0, 0, 512, 256);
  for (let x = 0; x < 512; x += 16) {
    ctx.fillStyle = '#c4ccd2';
    ctx.fillRect(x, 0, 6, 256);
    ctx.fillStyle = '#828b94';
    ctx.fillRect(x + 6, 0, 4, 256);
    ctx.fillStyle = '#626a72';
    ctx.fillRect(x + 10, 0, 6, 256);
  }
  ctx.fillStyle = '#6c747c';
  ctx.fillRect(0, 0, 512, 16);
  ctx.fillRect(0, 232, 512, 24);

  const rustGrad = ctx.createLinearGradient(0, 165, 0, 256);
  rustGrad.addColorStop(0, 'rgba(84, 46, 26, 0)');
  rustGrad.addColorStop(1, 'rgba(84, 46, 26, 0.5)');
  ctx.fillStyle = rustGrad;
  ctx.fillRect(0, 165, 512, 91);

  ctx.fillStyle = 'rgba(242, 244, 246, 0.8)';
  ctx.font = 'bold 22px monospace';
  ctx.fillText('SEKTOR-9 // FOUNDRY FREIGHT', 32, 66);
  ctx.fillStyle = '#e5a424';
  ctx.fillRect(18, 236, 44, 10);
  ctx.fillRect(450, 236, 44, 10);

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createSektor9SignTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#1b1d20';
  ctx.fillRect(0, 0, 512, 128);
  ctx.strokeStyle = '#e85d38';
  ctx.lineWidth = 8;
  ctx.strokeRect(5, 5, 502, 118);
  ctx.fillStyle = '#e5a424';
  ctx.fillRect(14, 14, 484, 22);
  ctx.fillStyle = '#15171a';
  ctx.font = 'bold 14px monospace';
  ctx.textAlign = 'center';
  ctx.fillText('HEAVY SMELTING & TURBINE COMPLEX  //  ZONE 9', 256, 30, 464);
  ctx.fillStyle = '#f2ece4';
  ctx.font = 'bold 32px sans-serif';
  ctx.fillText('SEKTOR-9 FOUNDRY', 256, 79, 444);
  ctx.fillStyle = '#e85d38';
  ctx.font = 'bold 14px monospace';
  ctx.fillText('HIGH-VOLTAGE TURBINES  •  CHEMICAL VAT HAZARD', 256, 108, 464);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createHazardStripeTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 64;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#de9f1c';
  ctx.fillRect(0, 0, 256, 64);
  ctx.fillStyle = '#181a1c';
  for (let x = -64; x < 320; x += 48) {
    ctx.beginPath();
    ctx.moveTo(x, 64);
    ctx.lineTo(x + 24, 64);
    ctx.lineTo(x + 56, 0);
    ctx.lineTo(x + 32, 0);
    ctx.closePath();
    ctx.fill();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(3, 1);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createFactoryChopperTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 256;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#535f56';
  ctx.fillRect(0, 0, 512, 256);

  ctx.strokeStyle = 'rgba(22,26,24,0.45)';
  ctx.lineWidth = 2;
  for (let x = 0; x < 512; x += 64) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, 256);
    ctx.stroke();
  }
  for (let y = 0; y < 256; y += 64) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(512, y);
    ctx.stroke();
  }
  ctx.fillStyle = 'rgba(244,208,112,0.88)';
  ctx.font = 'bold 24px monospace';
  ctx.fillText('EVAC-09', 44, 132);
  ctx.fillStyle = 'rgba(220,228,220,0.72)';
  ctx.font = 'bold 14px monospace';
  ctx.fillText('SEKTOR-9 AIRLIFT // HEAVY EXTRACTION', 44, 154);
  ctx.fillStyle = '#e85d38';
  ctx.fillRect(0, 212, 512, 10);

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createSteamSmokeTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d')!;
  const g = ctx.createRadialGradient(32, 32, 3, 32, 32, 31);
  g.addColorStop(0.0, 'rgba(130,148,142,0.48)');
  g.addColorStop(0.55, 'rgba(72,82,80,0.24)');
  g.addColorStop(1.0, 'rgba(30,34,36,0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

interface CachedHelipadPixels {
  diffCanvas: HTMLCanvasElement;
  roughCanvas: HTMLCanvasElement;
  bumpCanvas: HTMLCanvasElement;
}

let cachedHelipadPixels: CachedHelipadPixels | null = null;

function createStormHelipadTextures(
  trackTex: <T extends THREE.Texture>(t: T) => T
): { diff: THREE.CanvasTexture; roughness: THREE.CanvasTexture; bump: THREE.CanvasTexture } {
  if (!cachedHelipadPixels) {
    const S = 1024;
    const diffC = document.createElement('canvas');
    diffC.width = S;
    diffC.height = S;
    const roughC = document.createElement('canvas');
    roughC.width = S;
    roughC.height = S;
    const bumpC = document.createElement('canvas');
    bumpC.width = S;
    bumpC.height = S;

    const dCtx = diffC.getContext('2d')!;
    const rCtx = roughC.getContext('2d')!;
    const bCtx = bumpC.getContext('2d')!;

    // 1. Gritty wet asphalt/concrete base + expansion seams + weathered markings
    const dImg = dCtx.createImageData(S, S);
    const rImg = rCtx.createImageData(S, S);
    const bImg = bCtx.createImageData(S, S);
    const dd = dImg.data;
    const rd = rImg.data;
    const bd = bImg.data;

    const hash2 = (ix: number, iy: number) => {
      const n = Math.sin(ix * 127.1 + iy * 311.7 + 19.3) * 43758.5453;
      return n - Math.floor(n);
    };
    const noise2 = (x: number, y: number) => {
      const ix = Math.floor(x);
      const iy = Math.floor(y);
      const fx = x - ix;
      const fy = y - iy;
      const ux = fx * fx * (3 - 2 * fx);
      const uy = fy * fy * (3 - 2 * fy);
      const a = hash2(ix, iy);
      const b = hash2(ix + 1, iy);
      const c = hash2(ix, iy + 1);
      const e = hash2(ix + 1, iy + 1);
      return a + (b - a) * ux + ((c + (e - c) * ux) - (a + (b - a) * ux)) * uy;
    };

    for (let py = 0; py < S; py++) {
      const ny = py / S;
      const v = ny * 2 - 1;
      for (let px = 0; px < S; px++) {
        const nx = px / S;
        const u = nx * 2 - 1;
        const o = (py * S + px) * 4;

        const grain = hash2(px * 0.87, py * 0.87);
        const fbm =
          noise2(nx * 9.0, ny * 9.0) * 0.56 +
          noise2(nx * 21.0 + 4.3, ny * 21.0 - 2.1) * 0.3 +
          noise2(nx * 46.0 - 1.7, ny * 46.0 + 7.2) * 0.14;

        // Expansion joint seams (4x4 concrete apron slabs)
        const sx = Math.abs(((nx * 4.0) % 1.0) - 0.5);
        const sy = Math.abs(((ny * 4.0) % 1.0) - 0.5);
        const seam = sx > 0.493 || sy > 0.493 ? 1.0 : 0.0;

        // Rainwater puddle pools (wide feathered edge -> zero white specular donut ring in daylight)
        const rad = Math.hypot(u, v);
        const ang = Math.atan2(v, u);
        const puddleField =
          noise2(nx * 6.5 + 3.2, ny * 6.5 + 1.8) * 0.62 +
          noise2(nx * 14.0 - 2.4, ny * 14.0 + 5.1) * 0.28 +
          0.1 * Math.sin(ang * 3 + rad * 5.0);
        const puddleMask = THREE.MathUtils.smoothstep(puddleField, 0.48, 0.64);

        // Realistic wet daylight concrete/asphalt (52..68 damp, 36..46 puddles) with fine aggregate grain
        const dampRim = THREE.MathUtils.smoothstep(puddleField, 0.40, 0.56);
        const agg = (grain - 0.5) * 9.0 + (fbm - 0.5) * 14.0;
        let cr = 59 + agg - dampRim * 7 - puddleMask * 15 - seam * 12;
        let cg = 62 + agg - dampRim * 7 - puddleMask * 14 - seam * 12;
        let cb = 66 + agg - dampRim * 6 - puddleMask * 13 - seam * 12;

        // Weathered faded off-white/grey concentric aiming circle (R in 0.49..0.55) + H (within |u|<=0.25, |v|<=0.29)
        const inCircle = rad >= 0.485 && rad <= 0.545;
        const inHLeft = Math.abs(u + 0.145) <= 0.044 && Math.abs(v) <= 0.27;
        const inHRight = Math.abs(u - 0.145) <= 0.044 && Math.abs(v) <= 0.27;
        const inHCross = Math.abs(u) <= 0.145 && Math.abs(v) <= 0.046;
        const inH = inCircle || inHLeft || inHRight || inHCross;

        if (inH) {
          const wear = THREE.MathUtils.clamp((0.68 + fbm * 0.30 - grain * 0.20) * (1 - puddleMask * 0.35), 0.20, 0.78);
          cr = THREE.MathUtils.lerp(cr, 182, wear);
          cg = THREE.MathUtils.lerp(cg, 188, wear);
          cb = THREE.MathUtils.lerp(cb, 194, wear);
        }

        // 45° Diagonal yellow-and-black hazard perimeter border stripe (inset at |u|,|v| in 0.85..0.925)
        const maxEdge = Math.max(Math.abs(u), Math.abs(v));
        if (maxEdge >= 0.85 && maxEdge <= 0.922) {
          const stripeDiag = Math.floor((px + py) / 34) % 2 === 0;
          const borderWear = THREE.MathUtils.clamp(0.84 - fbm * 0.18 - puddleMask * 0.25, 0.35, 0.92);
          if (stripeDiag) {
            cr = THREE.MathUtils.lerp(cr, 208, borderWear);
            cg = THREE.MathUtils.lerp(cg, 148, borderWear);
            cb = THREE.MathUtils.lerp(cb, 24, borderWear);
          } else {
            cr = THREE.MathUtils.lerp(cr, 28, borderWear);
            cg = THREE.MathUtils.lerp(cg, 30, borderWear);
            cb = THREE.MathUtils.lerp(cb, 34, borderWear);
          }
        }

        dd[o] = Math.max(0, Math.min(255, Math.round(cr)));
        dd[o + 1] = Math.max(0, Math.min(255, Math.round(cg)));
        dd[o + 2] = Math.max(0, Math.min(255, Math.round(cb)));
        dd[o + 3] = 255;

        // Gentle wet roughness transition (0.64 damp -> 0.26 puddles, zero mirror cliff!)
        const roughVal = Math.round(THREE.MathUtils.lerp(163 + (grain - 0.5) * 16, 66, puddleMask));
        rd[o] = roughVal;
        rd[o + 1] = roughVal;
        rd[o + 2] = roughVal;
        rd[o + 3] = 255;

        // Flat continuous bump across puddle boundaries (zero sharp crater edge normals!)
        const bumpVal = Math.max(0, Math.min(255, Math.round(128 + (grain - 0.5) * 28 * (1 - puddleMask * 0.45) - seam * 68)));
        bd[o] = bumpVal;
        bd[o + 1] = bumpVal;
        bd[o + 2] = bumpVal;
        bd[o + 3] = 255;
      }
    }

    dCtx.putImageData(dImg, 0, 0);
    rCtx.putImageData(rImg, 0, 0);
    bCtx.putImageData(bImg, 0, 0);
    cachedHelipadPixels = { diffCanvas: diffC, roughCanvas: roughC, bumpCanvas: bumpC };
  }

  const diff = trackTex(new THREE.CanvasTexture(cachedHelipadPixels.diffCanvas));
  diff.colorSpace = THREE.SRGBColorSpace;
  diff.anisotropy = 4;

  const roughness = trackTex(new THREE.CanvasTexture(cachedHelipadPixels.roughCanvas));
  roughness.colorSpace = THREE.NoColorSpace;
  roughness.anisotropy = 4;

  const bump = trackTex(new THREE.CanvasTexture(cachedHelipadPixels.bumpCanvas));
  bump.colorSpace = THREE.NoColorSpace;
  bump.anisotropy = 4;

  return { diff, roughness, bump };
}

function createSkylineWindowTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext('2d')!;

  // Dark slate spandrel masonry / window sash frame
  ctx.fillStyle = '#0f1419';
  ctx.fillRect(0, 0, 512, 512);

  let seed = 7331;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  const cols = 8;
  const rows = 8;
  const cellW = 512 / cols;
  const cellH = 512 / rows;

  for (let r = 0; r < rows; r++) {
    for (let col = 0; col < cols; col++) {
      const px = col * cellW + 5;
      const py = r * cellH + 6;
      const pw = cellW - 10;
      const ph = cellH - 12;
      const roll = rand();

      if (roll > 0.84) {
        // ~16% varied muted warm amber or cool slate inhabited offices with venetian blind gradient
        const warm = rand() > 0.38;
        const grad = ctx.createLinearGradient(px, py, px, py + ph);
        if (warm) {
          grad.addColorStop(0.0, 'rgba(176, 134, 72, 0.72)');
          grad.addColorStop(0.55, 'rgba(116, 82, 42, 0.56)');
          grad.addColorStop(1.0, 'rgba(30, 24, 18, 0.78)');
        } else {
          grad.addColorStop(0.0, 'rgba(94, 128, 154, 0.62)');
          grad.addColorStop(0.6, 'rgba(54, 74, 92, 0.52)');
          grad.addColorStop(1.0, 'rgba(18, 24, 32, 0.78)');
        }
        ctx.fillStyle = grad;
      } else {
        // ~84% dark storm-sky glass panes
        const grad = ctx.createLinearGradient(px, py, px, py + ph);
        grad.addColorStop(0.0, '#161e27');
        grad.addColorStop(1.0, '#0a0f14');
        ctx.fillStyle = grad;
      }
      ctx.fillRect(px, py, pw, ph);

      // Center window mullion crossbars
      ctx.fillStyle = '#0d1116';
      ctx.fillRect(px + pw * 0.5 - 1.5, py, 3, ph);
      ctx.fillRect(px, py + ph * 0.5 - 1.5, pw, 3);
    }
  }

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

/**
 * Builds Field 4: Sektor-9 Industrial Factory (140 m x 110 m, defaultNight: false).
 * - Multi-tier vertical industrial combat with North & South elevated grated steel catwalks (y = 3.4 m)
 *   connected seamlessly to the ground floor via 4 wide walkable sloped ramps (17.2 deg slope, continuous NavMesh!).
 * - Exact continuous heightfield `getGroundHeight(x, z)` returning 0 -> 3.4m across all 4 ramps & 3.4m on catwalks.
 * - West Loading Bay (Player Spawn), Central Turbine Machinery Hall with 4 massive rusted turbines & yellow crane bridge,
 *   North Chemical Vat Wing (Red Zone), South Security Loading Control (Yellow Zone), East Crane Yard Helipad (LZ).
 * - 10 explosive industrial fuel drums, 10 breakable shipping crates, 5 shootable overhead worklights/skylight shafts.
 * - Draw calls: 27 DC idle / 31 DC during extraction (<= 32 DC thermal invariant).
 */
export function buildSektor9FactoryArena(
  assets: AssetLoader,
  physics: PhysicsWorld,
  useNodeMaterials = true
): ArenaData {
  const group = new THREE.Group();
  group.name = 'Sektor9_IndustrialFactory';

  const bounds: ArenaBounds = {
    minX: -68.2,
    maxX: 68.2,
    minZ: -53.2,
    maxZ: 53.2
  };
  const helipadCenter = new THREE.Vector3(53, 0.35, 0);

  const CATWALK_Y = 3.4;
  const RAMP_RUN = 11.0;
  const DOCK_Y = 0.12;
  const turbineCenters: Array<[number, number]> = [
    [-19, -9.5],
    [9, -9.5],
    [-19, 9.5],
    [9, 9.5]
  ];
  const vatSpecs: Array<[number, number, number]> = [
    [-30, -45, 2.3],
    [-14, -45, 2.3],
    [2, -45, 2.3],
    [18, -45, 2.3],
    [30, -47, 2.2]
  ];

  /**
   * Exact continuous multi-tier walkable heightfield (zero allocations, O(1)):
   * - North Catwalk (`z in [-31.1, -24.9]`): Ramp NW (`x: -37 -> -26`), Deck (`x: -26..22` at 3.4m), Ramp NE (`x: 22 -> 33`).
   * - South Catwalk (`z in [24.9, 31.1]`): Ramp SW (`x: -37 -> -26`), Deck (`x: -26..22` at 3.4m), Ramp SE (`x: 22 -> 33`).
   * - East Crane Yard Helipad (`22m x 22m` centered at `(53, 0)`): `0.35m` + West sloped ramp (`x: 40.4 -> 42.0`).
   * - Foundry turbine/vat safety curb pads & East/West loading-dock concrete aprons (`0.12m`).
   */
  const getGroundHeight = (x: number, z: number): number => {
    // North Catwalk (z = -28): flat deck (±3.1m) vs ramp corridor between guardrails (±2.52m)
    if (z >= -31.1 && z <= -24.9) {
      if (x >= -26.0 && x <= 22.0) return CATWALK_Y;
      if (z >= -30.52 && z <= -25.48) {
        if (x >= -37.0 && x < -26.0) return ((x + 37.0) / RAMP_RUN) * CATWALK_Y;
        if (x > 22.0 && x <= 33.0) return ((33.0 - x) / RAMP_RUN) * CATWALK_Y;
      }
    }
    // South Catwalk (z = +28): flat deck (±3.1m) vs ramp corridor between guardrails (±2.52m)
    if (z >= 24.9 && z <= 31.1) {
      if (x >= -26.0 && x <= 22.0) return CATWALK_Y;
      if (z >= 25.48 && z <= 30.52) {
        if (x >= -37.0 && x < -26.0) return ((x + 37.0) / RAMP_RUN) * CATWALK_Y;
        if (x > 22.0 && x <= 33.0) return ((33.0 - x) / RAMP_RUN) * CATWALK_Y;
      }
    }
    if (Math.abs(x - 53) <= 11.1 && Math.abs(z) <= 11.1) {
      return 0.35;
    }
    // Helipad West sloped concrete access ramp (x: 40.4 -> 42.0, z in [-3.2..+3.2])
    if (x >= 40.4 && x < 42.0 && Math.abs(z) <= 3.25) {
      return ((x - 40.4) / 1.6) * 0.35;
    }
    // West Loading Bay concrete dock curb apron (x in [-68.8..-66.2], z in [-24..24]) + central sloped ramp
    if (x >= -68.85 && x <= -65.15 && Math.abs(z) <= 24.05) {
      if (x <= -66.18) return DOCK_Y;
      if (Math.abs(z) <= 5.05) return ((-65.18 - x) / 1.0) * DOCK_Y;
      if (x <= -66.02) return ((-66.02 - x) / 0.16) * DOCK_Y;
    }
    // East Crane Yard loading-dock concrete aprons flanking East facade piers (x in [36.6..39.3])
    if (x >= 36.55 && x <= 39.32) {
      const az = Math.abs(z);
      if ((az >= 7.0 && az <= 15.0) || (az >= 38.0 && az <= 52.0)) {
        return x <= 39.12 ? DOCK_Y : ((39.32 - x) / 0.2) * DOCK_Y;
      }
    }
    // Central Turbine concrete drip-basin & safety curb aprons (12.4m x 5.2m, h = 0.12m)
    for (let i = 0; i < turbineCenters.length; i++) {
      const [tx, tz] = turbineCenters[i];
      if (Math.abs(x - tx) <= 6.22 && Math.abs(z - tz) <= 2.62) {
        return DOCK_Y;
      }
    }
    // North Chemical Vat concrete containment bund pads ((vr*2.6) square, h = 0.12m)
    for (let i = 0; i < vatSpecs.length; i++) {
      const [vx, vz, vr] = vatSpecs[i];
      const half = vr * 1.32;
      if (Math.abs(x - vx) <= half && Math.abs(z - vz) <= half) {
        return DOCK_Y;
      }
    }
    return 0;
  };

  physics.setBounds(bounds);
  physics.setGroundHeightFn(getGroundHeight);

  const navMeshes: THREE.Mesh[] = [];
  const vaultLinks: NavOffMeshLink[] = [];
  const minimapRects: MinimapRect[] = [];
  const minimapFeatures: MinimapFeature[] = [];
  const beaconMeshes: THREE.Mesh[] = [];
  const destructibles: DestructibleProp[] = [];
  const shootableLights: ShootableLight[] = [];
  const coverNodes: CoverNode[] = [];

  const ownedGeometries: THREE.BufferGeometry[] = [];
  const ownedMaterials: THREE.Material[] = [];
  const ownedTextures: THREE.Texture[] = [];
  const orphanProxyMeshes: THREE.Mesh[] = [];
  const destructibleById = new Map<string, DestructibleProp>();
  const destructibleBvhById = new Map<string, THREE.Mesh>();
  const lightById = new Map<string, ShootableLight>();
  const lightIndexById = new Map<string, number>();

  const trackGeom = <T extends THREE.BufferGeometry>(g: T): T => {
    ownedGeometries.push(g);
    return g;
  };
  const trackMat = <T extends THREE.Material>(m: T): T => {
    ownedMaterials.push(m);
    return m;
  };
  const trackTex = <T extends THREE.Texture>(t: T): T => {
    ownedTextures.push(t);
    return t;
  };

  // Reuse cached Poly Haven 1K PBR sets (owned by AssetLoader — never disposed here!)
  const asphaltTex = assets.loadPBRSet('asphalt', 10, 16);
  const brickTex = assets.loadPBRSet('brick', 5, 3);
  const corrugatedTex = assets.loadPBRSet('corrugated', 5, 2);
  const metalTex = assets.loadPBRSet('metal', 3, 2);
  const rustTex = assets.loadPBRSet('rust', 4, 2);
  const woodTex = assets.loadPBRSet('wood', 2, 2);
  const steelPlateTex = assets.loadPBRSet('steel_plate', 2, 2);

  const catwalkTex = trackTex(createGratedCatwalkTexture());
  const containerTex = trackTex(createContainerTexture());

  const factoryFloorMat = trackMat(
    createArenaPBRMaterial({
      map: asphaltTex.diff,
      normalMap: asphaltTex.nor,
      normalScale: new THREE.Vector2(0.75, 0.75),
      armMap: asphaltTex.arm,
      aoMapIntensity: 0.78,
      roughness: 0.74,
      metalness: 0.08,
      color: 0x76808a,
      wetPuddles: true,
      useNodeMaterials
    })
  );

  const craneYardMat = trackMat(
    createArenaPBRMaterial({
      map: asphaltTex.diff,
      normalMap: asphaltTex.nor,
      armMap: asphaltTex.arm,
      aoMapIntensity: 0.74,
      roughness: 0.78,
      metalness: 0.06,
      color: 0x869099,
      wetPuddles: true,
      useNodeMaterials
    })
  );

  const catwalkDeckMat = trackMat(
    createArenaPBRMaterial({
      map: catwalkTex,
      normalMap: metalTex.nor,
      armMap: metalTex.arm,
      aoMapIntensity: 0.65,
      roughness: 0.50,
      metalness: 0.44,
      color: 0xcbd4dc,
      useNodeMaterials
    })
  );

  const brickCutawayMat = trackMat(
    createCutawayStandardMaterial(
      {
        map: brickTex.diff,
        normalMap: brickTex.nor,
        roughnessMap: brickTex.arm,
        metalnessMap: brickTex.arm,
        aoMap: brickTex.arm,
        aoMapIntensity: 0.68,
        roughness: 0.85,
        metalness: 0.1,
        color: 0xc2aea2
      },
      useNodeMaterials
    )
  );

  const corrugatedCutawayMat = trackMat(
    createCutawayStandardMaterial(
      {
        map: corrugatedTex.diff,
        normalMap: corrugatedTex.nor,
        roughnessMap: corrugatedTex.arm,
        metalnessMap: corrugatedTex.arm,
        aoMap: corrugatedTex.arm,
        aoMapIntensity: 0.70,
        roughness: 0.66,
        metalness: 0.36,
        color: 0xadb8c2
      },
      useNodeMaterials
    )
  );

  const concreteStructMat = trackMat(
    createArenaPBRMaterial({
      map: asphaltTex.diff,
      normalMap: asphaltTex.nor,
      armMap: asphaltTex.arm,
      aoMapIntensity: 0.72,
      roughness: 0.86,
      metalness: 0.06,
      color: 0xb0b8c0,
      useNodeMaterials
    })
  );

  const rustedMachineryMat = trackMat(
    createArenaPBRMaterial({
      map: rustTex.diff,
      normalMap: rustTex.nor,
      armMap: rustTex.arm,
      aoMapIntensity: 0.72,
      roughness: 0.76,
      metalness: 0.36,
      color: 0xc8a48c,
      useNodeMaterials
    })
  );

  const darkSteelMat = trackMat(
    createArenaPBRMaterial({
      map: steelPlateTex.diff,
      normalMap: steelPlateTex.nor,
      armMap: steelPlateTex.arm,
      aoMapIntensity: 0.68,
      roughness: 0.44,
      metalness: 0.44,
      color: 0xc6d0d8,
      useNodeMaterials
    })
  );

  const yellowCraneMat = trackMat(
    createArenaPBRMaterial({
      map: metalTex.diff,
      normalMap: metalTex.nor,
      armMap: metalTex.arm,
      aoMapIntensity: 0.65,
      roughness: 0.56,
      metalness: 0.36,
      color: 0xe6ac2a,
      useNodeMaterials
    })
  );

  const containerMat = trackMat(
    createArenaPBRMaterial({
      map: containerTex,
      normalMap: corrugatedTex.nor,
      normalScale: new THREE.Vector2(1.15, 1.15),
      armMap: corrugatedTex.arm,
      aoMapIntensity: 0.65,
      roughness: 0.72,
      metalness: 0.32,
      color: 0xffffff,
      useNodeMaterials
    })
  );

  const woodCrateMat = trackMat(
    createArenaPBRMaterial({
      map: woodTex.diff,
      normalMap: woodTex.nor,
      armMap: woodTex.arm,
      aoMapIntensity: 0.7,
      roughness: 0.86,
      metalness: 0.06,
      color: 0xb69c7e,
      useNodeMaterials
    })
  );

  // =========================================================================
  // MINIMAP HELPERS (both legacy minimapRects & rich minimapFeatures)
  // =========================================================================
  const addMinimapRect = (rect: MinimapRect, label?: string) => {
    minimapRects.push(rect);
    const fillMap: Record<MinimapRect['kind'], string> = {
      zone_red: 'rgba(215, 52, 42, 0.17)',
      zone_yellow: 'rgba(232, 178, 48, 0.15)',
      helipad: 'rgba(46, 214, 108, 0.20)',
      railcar: '#5e463b',
      watchtower: '#e8a232',
      building: '#3f4852',
      barrier: '#737d85'
    };
    const strokeMap: Partial<Record<MinimapRect['kind'], string>> = {
      helipad: 'rgba(65, 240, 128, 0.72)',
      railcar: '#8f6c58'
    };
    minimapFeatures.push({
      type: 'rect',
      x: rect.x,
      z: rect.z,
      w: rect.w,
      h: rect.h,
      angle: rect.angle,
      kind: rect.kind,
      fill: fillMap[rect.kind],
      stroke: strokeMap[rect.kind],
      lineWidth: rect.kind === 'helipad' ? 1.3 : rect.kind === 'railcar' ? 0.9 : undefined,
      label,
      labelColor: rect.kind === 'helipad' ? 'rgba(240, 210, 78, 0.92)' : undefined
    });
  };

  addMinimapRect({ x: -4, z: -43, w: 68, h: 22, kind: 'zone_red' });
  addMinimapRect({ x: -4, z: 43, w: 68, h: 22, kind: 'zone_yellow' });
  addMinimapRect({ x: 53, z: 0, w: 24, h: 24, kind: 'helipad' }, 'H');

  // Catwalk & Ramp features on dynamic minimap
  for (const cz of [-28, 28]) {
    minimapFeatures.push({
      type: 'rect',
      x: -2,
      z: cz,
      w: 48,
      h: 6,
      kind: 'catwalk',
      fill: 'rgba(220, 165, 55, 0.22)',
      stroke: 'rgba(232, 185, 72, 0.75)',
      lineWidth: 1.1,
      label: cz < 0 ? 'CAT-N' : 'CAT-S',
      labelColor: 'rgba(245, 210, 115, 0.85)'
    });
    // Ramps shown as dashed connectors
    minimapFeatures.push(
      { type: 'line', x0: -37, z0: cz, x1: -26, z1: cz, stroke: 'rgba(242, 198, 92, 0.85)', lineWidth: 2.2, dashed: true },
      { type: 'line', x0: 22, z0: cz, x1: 33, z1: cz, stroke: 'rgba(242, 198, 92, 0.85)', lineWidth: 2.2, dashed: true }
    );
  }
  // Overhead crane centerline
  minimapFeatures.push({
    type: 'line',
    x0: -5,
    z0: -33,
    x1: -5,
    z1: 33,
    stroke: 'rgba(232, 168, 38, 0.35)',
    lineWidth: 1.5,
    dashed: true
  });

  const registerStaticCollider = (box: StaticBoxCollider, minimapKind?: MinimapRect['kind']): number => {
    const idx = physics.addStaticBoxCollider(box);
    if (minimapKind) {
      addMinimapRect({
        x: box.cx,
        z: box.cz,
        w: box.hx * 2,
        h: box.hz * 2,
        angle: box.yaw,
        kind: minimapKind
      });
    }
    return idx;
  };

  // =========================================================================
  // 1. FLOORS: Foundry Concrete Hall (1 DC) + East Crane Yard Asphalt (1 DC)
  // Butt cleanly at EXACT x = +36.0 with ZERO coplanar overlap (eliminates 21.2% FPP Z-fighting)!
  // =========================================================================
  const foundryFloorGeom = trackGeom(ensureUV1(new THREE.PlaneGeometry(107, 112, 20, 20)));
  foundryFloorGeom.rotateX(-Math.PI / 2);
  foundryFloorGeom.translate(-17.5, 0, 0); // Exact x ∈ [-71.0, +36.0]
  const foundryFloorMesh = new THREE.Mesh(foundryFloorGeom, factoryFloorMat);
  foundryFloorMesh.receiveShadow = true;
  foundryFloorMesh.name = 'Sektor9_FoundryFloor';
  foundryFloorMesh.updateMatrixWorld(true);
  group.add(foundryFloorMesh);
  physics.registerBVHMesh(foundryFloorMesh);
  navMeshes.push(foundryFloorMesh);

  const yardFloorGeom = trackGeom(ensureUV1(new THREE.PlaneGeometry(35, 112, 8, 20)));
  yardFloorGeom.rotateX(-Math.PI / 2);
  yardFloorGeom.translate(53.5, 0, 0); // Exact x ∈ [+36.0, +71.0]
  const yardFloorMesh = new THREE.Mesh(yardFloorGeom, craneYardMat);
  yardFloorMesh.receiveShadow = true;
  yardFloorMesh.name = 'Sektor9_CraneYardFloor';
  yardFloorMesh.updateMatrixWorld(true);
  group.add(yardFloorMesh);
  physics.registerBVHMesh(yardFloorMesh);
  navMeshes.push(yardFloorMesh);

  // Shared ripple normal map for glowing North Vat chemical spills (wet rainwater puddles are now shader-driven on floor!)
  const puddleRippleNor = trackTex(createPuddleRippleNormalTexture());

  // Structural merge buckets
  const catwalkDeckParts: THREE.BufferGeometry[] = [];
  const brickParts: THREE.BufferGeometry[] = [];
  const corrugatedParts: THREE.BufferGeometry[] = [];
  const concreteParts: THREE.BufferGeometry[] = [];
  const rustParts: THREE.BufferGeometry[] = [];
  const steelParts: THREE.BufferGeometry[] = [];
  const craneParts: THREE.BufferGeometry[] = [];
  const chemSpillParts: THREE.BufferGeometry[] = [];
  const hazardCurbParts: THREE.BufferGeometry[] = [];

  // =========================================================================
  // 2. PERIMETER CONTAINMENT WALLS (140m x 110m)
  // =========================================================================
  const perimWalls: Array<[number, number, number, number, number, number]> = [
    [140, 5.2, 1.2, 0, 2.6, -55],
    [140, 5.2, 1.2, 0, 2.6, 55],
    [1.2, 5.2, 110, -70, 2.6, 0],
    [1.2, 5.2, 110, 70, 2.6, 0]
  ];
  for (const [w, h, d, x, y, z] of perimWalls) {
    concreteParts.push(makeWorldTiledBox(w, h, d, x, y, z, 10, 8, 3.6));
  }
  for (let px = -60; px <= 60; px += 15) {
    concreteParts.push(makeWorldTiledBox(1.3, 6.2, 1.8, px, 3.1, -54.5, 10, 8, 3.6));
    concreteParts.push(makeWorldTiledBox(1.3, 6.2, 1.8, px, 3.1, 54.5, 10, 8, 3.6));
  }

  // =========================================================================
  // 3. ZONE A: WEST LOADING BAY (Player Spawn)
  // =========================================================================
  // Roll-up shutter bulkhead along x = -42 with twin wide vehicle doors (z in [-16,-6] & [6,16]) + central portal ([-2.5,2.5])
  const westLoadingWalls: Array<[number, number, number, number, number, number]> = [
    [1.2, 5.8, 12, -42, 2.9, -22],
    [1.2, 5.8, 3.5, -42, 2.9, -4.25],
    [1.2, 5.8, 3.5, -42, 2.9, 4.25],
    [1.2, 5.8, 12, -42, 2.9, 22]
  ];
  const westLoadingWallNavParts: THREE.BufferGeometry[] = [];
  for (const [w, h, d, x, y, z] of westLoadingWalls) {
    corrugatedParts.push(makePositionedBox(w, h, d, x, y, z));
    westLoadingWallNavParts.push(makePositionedBox(w, h, d, x, y, z));
    registerStaticCollider({ cx: x, cy: y, cz: z, hx: w / 2, hy: h / 2, hz: d / 2 }, 'building');
  }
  // 0-DC NavMesh-only obstacle proxy for ground-level West Loading Bay walls (keeps y = 10.1m roof eaves out of NavMesh!)
  const westLoadingWallsNavProxy = new THREE.Mesh(
    mergeAndDispose(westLoadingWallNavParts, { ensureUv1: false, nonIndexed: true })
  );
  westLoadingWallsNavProxy.name = 'Sektor9_WestLoadingWallsNavProxy';
  westLoadingWallsNavProxy.updateMatrixWorld(true);
  navMeshes.push(westLoadingWallsNavProxy);
  orphanProxyMeshes.push(westLoadingWallsNavProxy);
  // Rolled-up corrugated dock shutters along West perimeter wall + dock-side loading awning (kept clear of Foundry sign sightlines!)
  corrugatedParts.push(
    makePositionedBox(0.6, 4.4, 8.0, -69.1, 2.2, -12),
    makePositionedBox(0.6, 4.4, 8.0, -69.1, 2.2, 0),
    makePositionedBox(0.6, 4.4, 8.0, -69.1, 2.2, 12),
    makePositionedBox(9.0, 0.35, 36, -65.0, 6.1, 0)
  );
  // Overhead Sektor-9 Foundry Sign mounted cleanly ABOVE steel girder (girder top = 6.64m, sign y = 6.75..8.35m, 100% unobstructed from West & East!)
  steelParts.push(
    makePositionedBox(0.45, 6.6, 0.45, -42, 3.3, -16.2),
    makePositionedBox(0.45, 6.6, 0.45, -42, 3.3, 16.2),
    makePositionedBox(0.42, 0.48, 33, -42, 6.4, 0),
    makePositionedBox(0.2, 0.28, 0.22, -42, 6.68, -3.1),
    makePositionedBox(0.2, 0.28, 0.22, -42, 6.68, 3.1),
    makeDiagonalStrut(-42, 4.8, -16.2, -42, 6.35, -14.2, 0.16),
    makeDiagonalStrut(-42, 4.8, 16.2, -42, 6.35, 14.2, 0.16)
  );
  const signTex = trackTex(createSektor9SignTexture());
  const signMat = trackMat(new THREE.MeshStandardMaterial({ map: signTex, roughness: 0.52, metalness: 0.25 }));
  const signGeom = trackGeom(new THREE.BoxGeometry(0.24, 1.6, 7.2));
  const signMesh = new THREE.Mesh(signGeom, signMat);
  signMesh.position.set(-42.0, 7.55, 0);
  group.add(signMesh);

  // =========================================================================
  // 4. ELEVATED STEEL CATWALKS (y = 3.4 m) + 4 WIDE WALKABLE SLOPED RAMPS!
  // =========================================================================
  const catwalkFlanks: Array<{ sign: -1 | 1; zCenter: number }> = [
    { sign: -1, zCenter: -28 }, // North Catwalk
    { sign: 1, zCenter: 28 }    // South Catwalk
  ];

  const catwalkRailProxyParts: THREE.BufferGeometry[] = [];
  for (const flank of catwalkFlanks) {
    const cz = flank.zCenter;
    const zInner = cz - flank.sign * 2.85; // Edge facing Central Turbine Hall (z = -25.15 or +25.15)
    const zOuter = cz + flank.sign * 2.85; // Edge facing North Vat / South Security wing (z = -30.85 or +30.85)

    // 4a. Grated steel elevated catwalk deck (48m x 6.0m, top surface strictly at y = 3.4m!)
    catwalkDeckParts.push(makePositionedBox(48.2, 0.28, 6.0, -2, CATWALK_Y - 0.14, cz));

    // 4b. West & East wide walkable sloped ramps (11m run, 4.9m width, exact flush sheared prisms = ZERO top lip overshoot!)
    // West ramp: x = -37 (y=0) -> x = -26 (y=3.4)
    catwalkDeckParts.push(makeSlopedRampX(-37, 0, -26, CATWALK_Y, cz, 4.9, 0.28));
    // East ramp: x = 22 (y=3.4) -> x = 33 (y=0)
    catwalkDeckParts.push(makeSlopedRampX(22, CATWALK_Y, 33, 0, cz, 4.9, 0.28));

    // 4c. Solid industrial machinery plinth foundation beneath catwalk deck (y = 0..3.12)
    // Exact full-span under-deck seal (x = -26.05..22.05, z = cz ± 2.98, top = 2.80m < 3.40m deck) -> ZERO 3.4m ground pockets!
    concreteParts.push(makePositionedBox(48.0, 3.12, 5.6, -2, 1.56, cz));
    registerStaticCollider({
      cx: -2,
      cy: 1.4,
      cz,
      hx: 24.05,
      hy: 1.4,
      hz: 2.98
    });
    // Structural steel ribs, catwalk edge fascia girders & diagonal X-bracing along plinth bays (0 extra DC!)
    for (let sx = -24; sx <= 20; sx += 8) {
      steelParts.push(makePositionedBox(0.45, 3.3, 6.05, sx, 1.65, cz));
      if (sx < 20) {
        steelParts.push(
          makeDiagonalStrut(sx, 0.35, zInner + flank.sign * 0.02, sx + 8, 3.05, zInner + flank.sign * 0.02, 0.12),
          makeDiagonalStrut(sx + 8, 0.35, zInner + flank.sign * 0.02, sx, 3.05, zInner + flank.sign * 0.02, 0.12)
        );
      }
    }
    steelParts.push(
      makePositionedBox(48.2, 0.22, 0.14, -2, CATWALK_Y - 0.14, zInner - flank.sign * 0.14),
      makePositionedBox(48.2, 0.22, 0.14, -2, CATWALK_Y - 0.14, zOuter + flank.sign * 0.14)
    );

    // 4d. Upper catwalk safety guardrails (y = 3.4..4.42 -> blocks actors from falling off while allowing firing over!)
    for (const rz of [zInner, zOuter]) {
      // Top & mid steel rails + vertical stanchions
      steelParts.push(
        makePositionedBox(48.0, 0.1, 0.1, -2, CATWALK_Y + 0.98, rz),
        makePositionedBox(48.0, 0.08, 0.08, -2, CATWALK_Y + 0.52, rz)
      );
      for (let px = -25; px <= 21; px += 4.6) {
        steelParts.push(makePositionedBox(0.1, 1.02, 0.1, px, CATWALK_Y + 0.51, rz));
      }
      // Upper-level guardrail collider (active at catwalk height y >= 3.35, waist-high so players can jump/vault over cleanly!)
      registerStaticCollider({
        cx: -2,
        cy: CATWALK_Y + 0.55,
        cz: rz,
        hx: 24.0,
        hy: 0.55,
        hz: 0.24,
        isWaistHigh: true
      });
      catwalkRailProxyParts.push(makePositionedBox(48.0, 0.45, 0.18, -2, CATWALK_Y + 0.24, rz));
    }

    // 4e. Ramp side guardrails along z = cz ± 2.55 (stepped waist-high vaultable rails + solid sealed under-ramp skirts!)
    const CATWALK_RAIL_STEPS = 8;
    for (const isWestRamp of [true, false]) {
      const rampFootX = isWestRamp ? -37.0 : 33.0;
      const rampTopX = isWestRamp ? -26.0 : 22.0;
      for (const side of [-1, 1]) {
        const wallZ = cz + side * 2.58;
        // Visual solid sloped stringer beam + steel rail posts
        steelParts.push(
          makeSlopedRampX(
            isWestRamp ? -37 : 22,
            isWestRamp ? 1.0 : CATWALK_Y + 1.0,
            isWestRamp ? -26 : 33,
            isWestRamp ? CATWALK_Y + 1.0 : 1.0,
            wallZ,
            0.16,
            1.05
          )
        );
        // Stepped waist-high ramp rail colliders (vaultable/jumpable along the ramp) + flush solid under-ramp skirts
        for (let s = 0; s < CATWALK_RAIL_STEPS; s++) {
          const f0 = s / CATWALK_RAIL_STEPS;
          const f1 = (s + 1) / CATWALK_RAIL_STEPS;
          const sx0 = rampFootX + (rampTopX - rampFootX) * f0;
          const sx1 = rampFootX + (rampTopX - rampFootX) * f1;
          const segCx = (sx0 + sx1) * 0.5;
          const segHx = Math.abs(sx1 - sx0) * 0.5 + 0.04;
          const yLow = CATWALK_Y * f0;
          const yMid = CATWALK_Y * ((f0 + f1) * 0.5);
          const railBottom = Math.max(0, yLow - 0.05);
          const railTop = yMid + 1.02;
          registerStaticCollider({
            cx: segCx,
            cy: (railBottom + railTop) * 0.5,
            cz: wallZ,
            hx: segHx,
            hy: (railTop - railBottom) * 0.5,
            hz: 0.18,
            isWaistHigh: true
          });
          if (yLow > 0.25) {
            const skirtTop = Math.max(0.22, yLow - 0.10);
            registerStaticCollider({
              cx: segCx,
              cy: skirtTop * 0.5,
              cz: wallZ,
              hx: segHx,
              hy: skirtTop * 0.5,
              hz: 0.22
            });
          }
        }
        // Sloped BVH & NavMesh handrail proxy matching visual height so shots clear the ramp guardrail cleanly!
        catwalkRailProxyParts.push(
          makeSlopedRampX(
            isWestRamp ? -37 : 22,
            isWestRamp ? 1.0 : CATWALK_Y + 1.0,
            isWestRamp ? -26 : 33,
            isWestRamp ? CATWALK_Y + 1.0 : 1.0,
            wallZ,
            0.22,
            1.08
          )
        );
      }
      // Solid interior under-ramp core block where ramp height >= 0.75m (prevents sliding sideways under ramps & popping up!)
      for (let s = 2; s < CATWALK_RAIL_STEPS; s++) {
        const f0 = s / CATWALK_RAIL_STEPS;
        const f1 = (s + 1) / CATWALK_RAIL_STEPS;
        const sx0 = rampFootX + (rampTopX - rampFootX) * f0;
        const sx1 = rampFootX + (rampTopX - rampFootX) * f1;
        const yLow = CATWALK_Y * f0;
        const coreTop = Math.max(0.35, yLow - 0.35);
        registerStaticCollider({
          cx: (sx0 + sx1) * 0.5,
          cy: coreTop * 0.5,
          cz,
          hx: Math.abs(sx1 - sx0) * 0.5 + 0.03,
          hy: coreTop * 0.5,
          hz: 2.52
        });
      }
    }

    // 4f. Waist-high armored ballistic cover plates ON the catwalk deck (y = 3.4m) + elevated CoverNodes!
    for (const cx of [-14, 2, 14]) {
      const coverZ = cz - flank.sign * 1.95;
      steelParts.push(makePositionedBox(3.4, 1.02, 0.28, cx, CATWALK_Y + 0.51, coverZ));
      registerStaticCollider({
        cx,
        cy: CATWALK_Y + 0.51,
        cz: coverZ,
        hx: 1.72,
        hy: 0.51,
        hz: 0.2,
        isWaistHigh: true
      });
      catwalkRailProxyParts.push(makePositionedBox(3.4, 1.04, 0.3, cx, CATWALK_Y + 0.52, coverZ));

      coverNodes.push({
        position: new THREE.Vector3(cx, CATWALK_Y, coverZ + flank.sign * 0.9),
        normal: new THREE.Vector3(0, 0, flank.sign),
        isWaistHigh: true
      });
    }
  }

  // Register catwalk + ramps walkable surface mesh (1 DC, BVH + NavMesh!)
  const catwalkDeckMesh = new THREE.Mesh(trackGeom(mergeAndDispose(catwalkDeckParts)), catwalkDeckMat);
  catwalkDeckMesh.castShadow = true;
  catwalkDeckMesh.receiveShadow = true;
  catwalkDeckMesh.name = 'Sektor9_CatwalksAndRamps';
  catwalkDeckMesh.updateMatrixWorld(true);
  group.add(catwalkDeckMesh);
  physics.registerBVHMesh(catwalkDeckMesh);
  navMeshes.push(catwalkDeckMesh);

  // =========================================================================
  // 5. CENTRAL TURBINE MACHINERY HALL (4 Massive Rusted Turbines + Safety Curb Pads + Floor Grating Trenches)
  // =========================================================================
  for (const [tx, tz] of turbineCenters) {
    // Wider beveled concrete drip-basin safety plinth apron (12.4m x 0.12m x 5.2m) + main generator pedestal
    concreteParts.push(
      buildBeveledSlabPart(12.4, DOCK_Y + 0.02, 5.2, tx, DOCK_Y * 0.5 - 0.01, tz, 0.024, 0, 0.34),
      makePositionedBox(11.2, 1.1, 4.1, tx, 0.55, tz)
    );
    // Yellow-black safety hazard curb border strips framing all 4 sides of the turbine plinth (non-overlapping corners!)
    hazardCurbParts.push(
      makeHazardCurbStrip(12.44, 0.132, 0.22, tx, 0.066, tz - 2.52),
      makeHazardCurbStrip(12.44, 0.132, 0.22, tx, 0.066, tz + 2.52),
      makeHazardCurbStrip(0.22, 0.132, 4.82, tx - 6.11, 0.066, tz),
      makeHazardCurbStrip(0.22, 0.132, 4.82, tx + 6.11, 0.066, tz)
    );
    // 4 heavy steel corner machinery bumper posts anchored on the turbine curb apron
    for (const [ox, oz] of [[-5.92, -2.32], [5.92, -2.32], [-5.92, 2.32], [5.92, 2.32]]) {
      steelParts.push(makePositionedCylinder(0.08, 0.09, 0.72, 8, tx + ox, DOCK_Y + 0.36, tz + oz));
    }
    // Massive horizontal 24-seg rusted cylindrical turbine casing + stator cooling rings + flanged manifolds
    buildIndustrialTurbineParts(tx, tz, rustParts, steelParts);
    registerStaticCollider({ cx: tx, cy: 2.1, cz: tz, hx: 5.65, hy: 2.1, hz: 2.1 }, 'railcar');
    catwalkRailProxyParts.push(makePositionedBox(11.3, 4.2, 4.2, tx, 2.1, tz));

    // Full-height tactical cover nodes along North & South flanks of every turbine island
    coverNodes.push(
      { position: new THREE.Vector3(tx - 2.2, 0, tz - 2.95), normal: new THREE.Vector3(0, 0, -1), isWaistHigh: false },
      { position: new THREE.Vector3(tx + 2.2, 0, tz - 2.95), normal: new THREE.Vector3(0, 0, -1), isWaistHigh: false },
      { position: new THREE.Vector3(tx - 2.2, 0, tz + 2.95), normal: new THREE.Vector3(0, 0, 1), isWaistHigh: false },
      { position: new THREE.Vector3(tx + 2.2, 0, tz + 2.95), normal: new THREE.Vector3(0, 0, 1), isWaistHigh: false }
    );
  }

  // Recessed Cast-Iron Steel Floor Grating Trench Channels spanning the Smelting Hall Floor (merged into steelParts -> 0 extra DC!)
  // 1. Central E-W main foundry coolant/utility trench along z = 0.0 (segmented cleanly around jersey barriers!)
  for (const [tx, tlen] of [[-35.9, 6.2], [-20.6, 16.4], [-4.0, 7.2], [12.3, 15.8], [29.4, 11.2]]) {
    buildDrainageGrateParts(tx, 0, 0, tlen, 1.12, 'x', steelParts);
  }
  // 2. North & South turbine service grating channels along z = -16.5 & z = +16.5 (clears barriers at (-6,-18) & (6,18))
  buildDrainageGrateParts(-20.75, 0, -16.5, 24.5, 0.84, 'x', steelParts);
  buildDrainageGrateParts(10.5, 0, -16.5, 27.4, 0.84, 'x', steelParts);
  buildDrainageGrateParts(-14.9, 0, 16.5, 36.2, 0.84, 'x', steelParts);
  buildDrainageGrateParts(16.35, 0, 16.5, 15.7, 0.84, 'x', steelParts);
  // 3. Three Transverse N-S cross-trenches (x = -34, -5 beneath overhead crane, +25; strictly non-overlapping at z=0 & ±16.5!)
  for (const cx of [-34.0, -5.0, 25.0]) {
    buildDrainageGrateParts(cx, 0, -8.3, 14.8, 0.78, 'z', steelParts);
    buildDrainageGrateParts(cx, 0, 8.3, 14.8, 0.78, 'z', steelParts);
  }
  // 4. North Chemical Vat Wing drainage trench along z = -35.8 (clears drums & crates!)
  for (const [vx, vlen] of [[-28.25, 11.4], [-14.75, 5.4], [0.75, 17.4], [21.75, 14.4]]) {
    buildDrainageGrateParts(vx, 0, -35.8, vlen, 0.72, 'x', steelParts);
  }
  // 5. West Loading Bay shutter doorway threshold plates & drainage trench
  buildThresholdPlateParts(-42.0, 0, -11.0, 9.6, 1.15, 'z', steelParts);
  buildThresholdPlateParts(-42.0, 0, 0.0, 4.8, 1.15, 'z', steelParts);
  buildThresholdPlateParts(-42.0, 0, 11.0, 9.6, 1.15, 'z', steelParts);
  buildDrainageGrateParts(-43.6, 0, -11.0, 8.6, 0.56, 'z', steelParts);
  buildDrainageGrateParts(-43.6, 0, 11.0, 8.6, 0.56, 'z', steelParts);

  // Iconic Overhead Yellow Steel Gantry Crane Bridge spanning North-South across Central Hall (y = 8.4m)
  craneParts.push(
    makePositionedBox(1.2, 1.15, 64, -6.8, 8.4, 0),
    makePositionedBox(1.2, 1.15, 64, -3.2, 8.4, 0),
    makePositionedBox(4.8, 0.85, 3.6, -5.0, 9.25, -4.5), // Yellow crane trolley winch cab
    makePositionedBox(0.72, 0.56, 0.42, -5.0, 6.25, -4.5) // Compact yellow pulley block shroud
  );
  // Crane steel rails, twin continuous hoist cables reaching winch cab, pulley cheeks & forged hook (0 extra DC!)
  steelParts.push(
    makePositionedBox(0.55, 0.55, 64, -6.8, 7.65, 0),
    makePositionedBox(0.55, 0.55, 64, -3.2, 7.65, 0),
    makePositionedCylinder(0.085, 0.085, 2.95, 8, -5.22, 7.72, -4.5),
    makePositionedCylinder(0.085, 0.085, 2.95, 8, -4.78, 7.72, -4.5),
    makePositionedCylinder(0.22, 0.22, 0.48, 10, -5.0, 6.25, -4.5, Math.PI / 2, 0), // Steel pulley sheave drum
    makePositionedBox(0.84, 0.14, 0.52, -5.0, 5.92, -4.5), // Lower crosshead yoke
    makePositionedCylinder(0.08, 0.08, 0.34, 8, -5.0, 5.72, -4.5) // Hook shank
  );
  // Overhead industrial flanged pipe manifolds linking North Vat Wing across Turbine Hall
  for (const pz of [-19.5, 19.5]) {
    rustParts.push(
      makePositionedCylinder(0.32, 0.32, 72, 12, -4, 7.45, pz, 0, Math.PI / 2),
      makePositionedCylinder(0.24, 0.24, 72, 10, -4, 8.15, pz, 0, Math.PI / 2)
    );
    for (let fx = -32; fx <= 26; fx += 14.5) {
      steelParts.push(makePositionedCylinder(0.42, 0.42, 0.22, 10, fx, 7.45, pz, 0, Math.PI / 2));
    }
  }
  // High factory clerestory roof trusses & cutaway side roof eaves (leaves central skylight gap!)
  for (let rx = -34; rx <= 28; rx += 12.4) {
    steelParts.push(makePositionedBox(0.45, 0.65, 64, rx, 9.6, 0));
  }
  corrugatedParts.push(
    makePositionedBox(76, 0.35, 14, -3, 10.1, -30),
    makePositionedBox(76, 0.35, 14, -3, 10.1, 30)
  );

  // =========================================================================
  // 6. NORTH CHEMICAL VAT WING (Red Zone) & SOUTH SECURITY LOADING CONTROL (Yellow Zone)
  // =========================================================================
  for (const [vx, vz, vr] of vatSpecs) {
    const bundSize = vr * 2.62;
    const bundHalf = bundSize * 0.5;
    // Wider beveled concrete spill-containment bund pad + main vat plinth + yellow-black safety curb border
    concreteParts.push(
      buildBeveledSlabPart(bundSize, DOCK_Y + 0.02, bundSize, vx, DOCK_Y * 0.5 - 0.01, vz, 0.024, 0, 0.34),
      makePositionedBox(vr * 2.1, 0.55, vr * 2.1, vx, 0.275, vz)
    );
    hazardCurbParts.push(
      makeHazardCurbStrip(bundSize + 0.04, 0.132, 0.20, vx, 0.066, vz - bundHalf + 0.08),
      makeHazardCurbStrip(bundSize + 0.04, 0.132, 0.20, vx, 0.066, vz + bundHalf - 0.08),
      makeHazardCurbStrip(0.20, 0.132, bundSize - 0.36, vx - bundHalf + 0.08, 0.066, vz),
      makeHazardCurbStrip(0.20, 0.132, bundSize - 0.36, vx + bundHalf - 0.08, 0.066, vz)
    );
    buildChemicalVatParts(vx, vz, vr, rustParts, steelParts);
    registerStaticCollider({ cx: vx, cy: 2.8, cz: vz, hx: vr + 0.15, hy: 2.8, hz: vr + 0.15 }, 'building');
    catwalkRailProxyParts.push(makePositionedBox(vr * 2.1, 5.6, vr * 2.1, vx, 2.8, vz));
    minimapFeatures.push({
      type: 'circle',
      x: vx,
      z: vz,
      radius: vr,
      fill: '#5c463c',
      stroke: '#8a6b54',
      lineWidth: 1
    });

    // Cover node on South face of each chemical vat
    coverNodes.push({
      position: new THREE.Vector3(vx, getGroundHeight(vx, vz + vr + 1.05), vz + vr + 1.05),
      normal: new THREE.Vector3(0, 0, 1),
      isWaistHigh: false
    });
  }

  // Organic Feathered Dark Corrosive Chemical Spills in North Vat Wing (1 DC, polygonOffset, realistic wet sludge!)
  const spillCoords: Array<[number, number, number, number]> = [
    [-22, -41, 3.6, 2.4], [-6, -40, 4.2, 2.6], [10, -41, 3.8, 2.3], [24, -43, 3.4, 2.2]
  ];
  for (let i = 0; i < spillCoords.length; i++) {
    const [sx, sz, rx, rz] = spillCoords[i];
    const g = new THREE.PlaneGeometry(rx * 2.25, rz * 2.25);
    g.rotateX(-Math.PI / 2);
    g.rotateY(i * 0.78);
    g.translate(sx, 0.014, sz);
    chemSpillParts.push(g);
  }
  const chemSpillTex = trackTex(createOrganicPuddleTexture('chemical'));
  const chemSpillMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: chemSpillTex,
      normalMap: puddleRippleNor,
      normalScale: new THREE.Vector2(0.22, 0.22),
      color: 0xbcd0bc,
      emissive: 0x265e1a,
      emissiveMap: chemSpillTex,
      emissiveIntensity: 0.34,
      roughness: 0.18,
      metalness: 0.06,
      transparent: true,
      opacity: 0.86,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2
    })
  );
  const chemSpillMesh = new THREE.Mesh(
    trackGeom(mergeAndDispose(chemSpillParts, { ensureUv1: false })),
    chemSpillMat
  );
  group.add(chemSpillMesh);

  // South Security Loading Control Blockhouse (cutaway brick walls + corrugated roof + Subterranean Cold-Vault Safe!)
  const controlWalls: Array<[number, number, number, number, number, number]> = [
    [16, 3.8, 1.1, -2, 1.9, 51],
    [1.1, 3.8, 9.0, -9.5, 1.9, 46.5],
    [1.1, 3.8, 9.0, 5.5, 1.9, 46.5],
    // East factory facade piers at x = +36 leaving wide ramp exits & 14m center crane bay!
    [1.2, 6.0, 8.0, 36, 3.0, -11],
    [1.2, 6.0, 8.0, 36, 3.0, 11],
    [1.2, 6.0, 16.0, 36, 3.0, -46],
    [1.2, 6.0, 16.0, 36, 3.0, 46]
  ];
  for (const [w, h, d, x, y, z] of controlWalls) {
    brickParts.push(makePositionedBox(w, h, d, x, y, z));
    registerStaticCollider({ cx: x, cy: y, cz: z, hx: w / 2, hy: h / 2, hz: d / 2 }, 'building');
  }
  corrugatedParts.push(makePositionedBox(17, 0.32, 10, -2, 3.95, 46.5));

  // South Security Cold-Vault I-Beam Corner Columns, Conduit Piping, Breaker Boxes, Floor Cables & Caged Lamps (0 extra DC!)
  for (const vx of [-8.8, -5.0, 1.2, 4.8]) {
    steelParts.push(
      makePositionedBox(0.28, 3.8, 0.28, vx, 1.9, 50.32),
      makePositionedBox(0.42, 0.16, 0.42, vx, 0.08, 50.32)
    );
  }
  steelParts.push(
    makePositionedBox(13.8, 0.22, 0.24, -2.0, 3.65, 50.25),
    makePositionedBox(3.4, 0.02, 2.0, -2.0, 0.01, 47.4),
    makePositionedCylinder(0.06, 0.06, 13.6, 8, -2.0, 2.85, 50.34, 0, Math.PI / 2),
    makePositionedCylinder(0.045, 0.045, 13.6, 8, -2.0, 3.05, 50.34, 0, Math.PI / 2),
    // Wall electrical breaker boxes & vertical conduit runs flanking Cold-Vault
    makePositionedBox(0.56, 0.72, 0.16, -7.2, 1.55, 50.35),
    makePositionedBox(0.56, 0.72, 0.16, 3.2, 1.55, 50.35),
    makePositionedCylinder(0.03, 0.03, 1.85, 8, -7.28, 2.8, 50.35),
    makePositionedCylinder(0.03, 0.03, 1.85, 8, 3.28, 2.8, 50.35),
    // Overhead caged bulkhead light frames inside South Security Cold-Vault
    makePositionedBox(0.74, 0.14, 0.28, -5.2, 3.74, 46.2),
    makePositionedBox(0.74, 0.14, 0.28, 1.2, 3.74, 46.2),
    // Floor power conduit runs tucked cleanly along the back south wall toward Cold-Vault base
    makePositionedCylinder(0.026, 0.026, 4.2, 8, -5.2, 0.024, 49.85, 0, Math.PI / 2),
    makePositionedCylinder(0.022, 0.022, 4.0, 8, -5.2, 0.022, 49.72, 0, Math.PI / 2),
    makePositionedCylinder(0.024, 0.024, 3.8, 8, 1.4, 0.024, 49.85, 0, Math.PI / 2)
  );
  rustParts.push(
    makePositionedCylinder(0.09, 0.09, 8.2, 8, -8.82, 2.6, 46.5, Math.PI / 2),
    makePositionedCylinder(0.09, 0.09, 8.2, 8, 4.82, 2.6, 46.5, Math.PI / 2)
  );

  // Subterranean Cold-Vault Safe (mounted from sektor9_coldvault.glb via wrapper so quantized t.y=1.57 is preserved!)
  const glbVault = assets.instantiatePropFromCache(
    'assets/models/sektor9_coldvault.glb',
    'Sektor9_ColdVaultSafe_GLB',
    { castShadow: false, receiveShadow: true }
  );
  if (glbVault) {
    glbVault.position.set(-2.0, 0, 49.0);
    glbVault.name = 'Sektor9_ColdVaultSafe';
    group.add(glbVault);
  } else {
    const coldVaultGeom = trackGeom(buildColdVaultSafeGeometry());
    const coldVaultMat = trackMat(
      createArenaPBRMaterial({
        map: steelPlateTex.diff,
        normalMap: steelPlateTex.nor,
        armMap: steelPlateTex.arm,
        aoMapIntensity: 0.78,
        color: 0xe6ecf0,
        vertexColors: true,
        roughness: 0.46,
        metalness: 0.72,
        useNodeMaterials
      })
    );
    const coldVaultMesh = new THREE.Mesh(coldVaultGeom, coldVaultMat);
    coldVaultMesh.position.set(-2.0, 0, 49.0);
    coldVaultMesh.castShadow = true;
    coldVaultMesh.receiveShadow = true;
    coldVaultMesh.name = 'Sektor9_ColdVaultSafe';
    group.add(coldVaultMesh);
  }
  registerStaticCollider({ cx: -2, cy: 1.25, cz: 49.0, hx: 1.28, hy: 1.25, hz: 0.85 }, 'building');
  minimapFeatures.push({
    type: 'rect',
    x: -2,
    z: 49.0,
    w: 3.4,
    h: 2.2,
    fill: 'rgba(34, 211, 238, 0.22)',
    stroke: 'rgba(34, 211, 238, 0.85)',
    lineWidth: 1.2,
    label: 'VAULT',
    labelColor: '#a5f3fc'
  });

  // Beveled steel industrial doorway threshold plates & structural portal frames across East Factory Facade (x = +36.0 seam, 0 extra DC!)
  for (const [cz, span] of [[-26.5, 23.0], [0, 14.0], [26.5, 23.0]]) {
    steelParts.push(
      // Beveled industrial diamond-plate steel doorway sill bridging Foundry/Yard x = 36.0 seam cleanly!
      makePositionedBox(1.32, 0.018, span, 36.0, 0.009, cz),
      makePositionedBox(0.94, 0.026, span - 0.16, 36.0, 0.013, cz),
      // Heavy steel portal jambs & overhead lintel I-beam header
      makePositionedBox(1.36, 6.05, 0.28, 36.0, 3.025, cz - span * 0.5 + 0.14),
      makePositionedBox(1.36, 6.05, 0.28, 36.0, 3.025, cz + span * 0.5 - 0.14),
      makePositionedBox(1.38, 0.42, span, 36.0, 5.82, cz)
    );
  }

  // Elevated Sniper Perches on South Catwalk Overwatch Alcoves (facing North across Turbine Hall!)
  const watchtowerPerches: THREE.Vector3[] = [
    new THREE.Vector3(-14, CATWALK_Y, 27.5),
    new THREE.Vector3(14, CATWALK_Y, 27.5)
  ];
  for (const p of watchtowerPerches) {
    addMinimapRect({ x: p.x, z: p.z, w: 3.4, h: 2.8, kind: 'watchtower' });
  }

  // =========================================================================
  // 7. EAST CRANE YARD STORM HELIPAD + LOADING DOCK APRONS + DRAINAGE GRATES + SLAG/RUBBLE BERMS
  // =========================================================================
  concreteParts.push(
    makePositionedBox(22, 0.33, 22, helipadCenter.x, 0.165, helipadCenter.z),
    // West sloped concrete helipad access ramp (x: 40.4 -> 42.0, z in [-3.2..+3.2])
    makeSlopedRampX(40.4, 0, 42.0, 0.35, 0, 6.4, 0.18)
  );

  // East Crane Yard concrete loading-dock aprons flanking East Factory brick piers (x in [36.6..39.12], h = 0.12m, 0 extra DC!)
  const eastDockSpans: Array<[number, number]> = [
    [-52.0, -38.0],
    [-15.0, -7.0],
    [7.0, 15.0],
    [38.0, 52.0]
  ];
  for (const [z0, z1] of eastDockSpans) {
    const span = z1 - z0;
    const zMid = (z0 + z1) * 0.5;
    concreteParts.push(
      buildBeveledSlabPart(2.52, DOCK_Y + 0.02, span, 37.86, DOCK_Y * 0.5 - 0.01, zMid, 0.024, 0, 0.34),
      makeSlopedRampX(39.12, DOCK_Y, 39.32, 0, zMid, span, 0.12)
    );
    hazardCurbParts.push(makeHazardCurbStrip(0.18, 0.132, span - 0.12, 39.04, 0.066, zMid));
  }
  // West Loading Bay concrete dock curb along West shutter wall (x in [-68.8..-66.18], z in [-24..24]) + central sloped ramp
  concreteParts.push(
    buildBeveledSlabPart(2.62, DOCK_Y + 0.02, 48.0, -67.49, DOCK_Y * 0.5 - 0.01, 0, 0.024, 0, 0.34),
    makeSlopedRampX(-66.18, DOCK_Y, -65.18, 0, 0, 10.0, 0.14),
    makeSlopedRampX(-66.18, DOCK_Y, -66.02, 0, -14.5, 19.0, 0.12),
    makeSlopedRampX(-66.18, DOCK_Y, -66.02, 0, 14.5, 19.0, 0.12)
  );
  hazardCurbParts.push(
    makeHazardCurbStrip(0.18, 0.132, 18.8, -66.26, 0.066, -14.5),
    makeHazardCurbStrip(0.18, 0.132, 18.8, -66.26, 0.066, 14.5)
  );

  // Recessed East Crane Yard stormwater drainage grates around Helipad perimeter & crane apron (0 extra DC!)
  buildDrainageGrateParts(41.35, 0, -7.2, 6.2, 0.54, 'z', steelParts);
  buildDrainageGrateParts(41.35, 0, 7.2, 6.2, 0.54, 'z', steelParts);
  buildDrainageGrateParts(64.65, 0, -5.0, 8.0, 0.54, 'z', steelParts);
  buildDrainageGrateParts(64.65, 0, 5.0, 8.0, 0.54, 'z', steelParts);
  buildDrainageGrateParts(48.0, 0, -11.55, 8.4, 0.52, 'x', steelParts);
  buildDrainageGrateParts(58.0, 0, -11.55, 8.4, 0.52, 'x', steelParts);
  buildDrainageGrateParts(48.0, 0, 11.55, 8.4, 0.52, 'x', steelParts);
  buildDrainageGrateParts(58.0, 0, 11.55, 8.4, 0.52, 'x', steelParts);

  const helipadTex = createStormHelipadTextures(trackTex);
  const helipadSurfaceMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: helipadTex.diff,
      roughnessMap: helipadTex.roughness,
      bumpMap: helipadTex.bump,
      bumpScale: 0.012,
      roughness: 1.0,
      metalness: 0.03,
      envMapIntensity: 0.38
    })
  );
  const helipadSurfaceGeom = trackGeom(ensureUV1(new THREE.BoxGeometry(22, 0.02, 22)));
  const helipadSurfaceMesh = new THREE.Mesh(helipadSurfaceGeom, helipadSurfaceMat);
  helipadSurfaceMesh.position.set(helipadCenter.x, 0.34, helipadCenter.z);
  helipadSurfaceMesh.receiveShadow = true;
  helipadSurfaceMesh.name = 'Sektor9_StormHelipadDeck';
  group.add(helipadSurfaceMesh);

  // Cast-iron slotted drainage grates at all 4 helipad apron corners (0 extra DC!)
  for (const gx of [helipadCenter.x - 8.4, helipadCenter.x + 8.4]) {
    for (const gz of [helipadCenter.z - 8.4, helipadCenter.z + 8.4]) {
      steelParts.push(makePositionedBox(1.55, 0.022, 1.05, gx, 0.352, gz));
      for (let slot = -0.58; slot <= 0.59; slot += 0.22) {
        steelParts.push(makePositionedBox(0.08, 0.028, 0.88, gx + slot, 0.356, gz));
      }
    }
  }

  // Centered Weathered Concrete Utility Penthouse Booth behind Helipad (z = 0) + East Parapet Coping + Chain-Link Fence (0 extra DC!)
  concreteParts.push(
    makePositionedBox(2.2, 3.2, 4.4, 68.4, 1.6, 0),
    makePositionedBox(2.5, 0.25, 4.7, 68.4, 3.32, 0),
    makePositionedBox(1.5, 0.24, 110, 70.0, 5.26, 0) // East perimeter parapet concrete coping cap
  );
  steelParts.push(
    makePositionedBox(0.18, 2.2, 1.15, 67.22, 1.1, 0), // Steel penthouse door centered at z = 0
    makePositionedBox(0.24, 0.26, 1.25, 67.22, 2.28, 0), // Door lintel frame
    makePositionedBox(0.55, 0.75, 0.95, 67.15, 0.45, 2.9), // AC utility condenser box
    makePositionedBox(2.56, 0.14, 4.76, 68.4, 3.44, 0), // Steel roof parapet flashing
    // Perimeter chain-link fence posts, horizontal rails & angled barbed-wire brackets behind helipad
    makePositionedBox(0.12, 0.08, 32.0, 69.25, 2.45, 0),
    makePositionedBox(0.12, 0.08, 32.0, 69.25, 1.35, 0)
  );
  for (let fz = -16; fz <= 16; fz += 4.0) {
    steelParts.push(
      makePositionedCylinder(0.06, 0.07, 2.7, 6, 69.25, 1.35, fz),
      makeDiagonalStrut(69.25, 2.65, fz, 69.02, 2.90, fz, 0.05)
    );
  }
  craneParts.push(
    makePositionedCylinder(0.09, 0.09, 1.05, 8, 66.85, 0.525, -1.05), // Yellow safety bollards flanking centered door
    makePositionedCylinder(0.09, 0.09, 1.05, 8, 66.85, 0.525, 1.05)
  );
  registerStaticCollider({ cx: 66.85, cy: 0.525, cz: -1.05, hx: 0.16, hy: 0.525, hz: 0.16, isWaistHigh: true });
  registerStaticCollider({ cx: 66.85, cy: 0.525, cz: 1.05, hx: 0.16, hy: 0.525, hz: 0.16, isWaistHigh: true });

  // =========================================================================
  // 8. INSTANCED SHIPPING CONTAINERS (4 corrugated ISO containers on beveled concrete pads, 1 DC!)
  // =========================================================================
  const containerSpecs: Array<{ x: number; z: number; ry: number; color: number }> = [
    { x: -54, z: -18, ry: 0.08, color: 0xb06a52 },
    { x: -54, z: 18, ry: -0.1, color: 0x6c8ca2 },
    { x: 48, z: -26, ry: -0.22, color: 0x768e74 },
    { x: 48, z: 26, ry: 0.25, color: 0x9c7c5c }
  ];
  const glbContainer = extractCachedPropMesh(assets, 'assets/models/props/shipping_container.glb', {
    targetWidthX: 10.0,
    targetHeightY: 2.82,
    targetDepthZ: 2.55,
    trackGeom,
    trackMat,
    roughnessFloor: 0.56,
    metalnessCap: 0.42
  });
  let containerGeom: THREE.BufferGeometry;
  let containerRenderMat: THREE.Material;
  if (glbContainer) {
    containerGeom = glbContainer.geometry;
    containerRenderMat = glbContainer.material;
  } else {
    const containerParts: THREE.BufferGeometry[] = [
      makePositionedBox(10.0, 2.74, 2.5, 0, 1.4, 0),
      makePositionedBox(10.2, 0.2, 2.7, 0, 2.82, 0),
      makePositionedBox(10.2, 0.2, 2.7, 0, 0.12, 0)
    ];
    for (let rx = -4.5; rx <= 4.5; rx += 0.9) {
      containerParts.push(makePositionedBox(0.14, 2.68, 2.66, rx, 1.42, 0));
    }
    for (let rx = -4.0; rx <= 4.0; rx += 1.6) {
      containerParts.push(makePositionedBox(0.16, 0.08, 2.58, rx, 2.94, 0));
    }
    for (const sx of [-1, 1]) {
      containerParts.push(
        makePositionedBox(0.08, 2.62, 0.08, sx * 5.08, 1.42, -0.46),
        makePositionedBox(0.08, 2.62, 0.08, sx * 5.08, 1.42, 0.46)
      );
      for (const sz of [-1, 1]) {
        containerParts.push(
          makePositionedBox(0.38, 0.28, 0.38, sx * 4.96, 2.82, sz * 1.22),
          makePositionedBox(0.38, 0.28, 0.38, sx * 4.96, 0.14, sz * 1.22)
        );
      }
    }
    containerGeom = trackGeom(mergeAndDispose(containerParts));
    containerRenderMat = containerMat;
  }
  const containersInst = new THREE.InstancedMesh(containerGeom, containerRenderMat, containerSpecs.length);
  containersInst.castShadow = true;
  containersInst.receiveShadow = true;

  const dummy = new THREE.Object3D();
  for (let i = 0; i < containerSpecs.length; i++) {
    const c = containerSpecs[i];
    // Concrete shipping container footing pad (10.6m x 0.10m x 3.0m) -> 0 extra DC!
    concreteParts.push(buildBeveledSlabPart(10.6, 0.12, 3.0, c.x, 0.05, c.z, 0.02, c.ry, 0.36));
    dummy.position.set(c.x, 0.1, c.z);
    dummy.rotation.set(0, c.ry, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    containersInst.setMatrixAt(i, dummy.matrix);
    containersInst.setColorAt(i, _sColor.setHex(c.color));

    registerStaticCollider({ cx: c.x, cy: 1.5, cz: c.z, hx: 5.1, hy: 1.5, hz: 1.35, yaw: c.ry }, 'railcar');
    catwalkRailProxyParts.push(makePositionedBox(10.2, 3.0, 2.7, c.x, 1.5, c.z, c.ry));

    const sinY = Math.sin(c.ry);
    const cosY = Math.cos(c.ry);
    coverNodes.push(
      {
        position: new THREE.Vector3(c.x + sinY * 2.1, 0, c.z + cosY * 2.1),
        normal: new THREE.Vector3(sinY, 0, cosY),
        isWaistHigh: false
      },
      {
        position: new THREE.Vector3(c.x - sinY * 2.1, 0, c.z - cosY * 2.1),
        normal: new THREE.Vector3(-sinY, 0, -cosY),
        isWaistHigh: false
      }
    );
  }
  containersInst.instanceMatrix.needsUpdate = true;
  if (containersInst.instanceColor) containersInst.instanceColor.needsUpdate = true;
  containersInst.computeBoundingSphere();
  group.add(containersInst);

  // =========================================================================
  // 8b. FOUNDRY SAFETY BOLLARDS, CRANE YARD WHEEL-STOPS & PERIMETER SLAG/RUBBLE BERMS (0 EXTRA DC!)
  // =========================================================================
  const s9Bollards: Array<[number, number]> = [
    [-41.2, -5.6], [-41.2, 5.6],
    [38.6, -7.5], [38.6, 7.5],
    [38.6, -38.5], [38.6, 38.5],
    [41.4, -11.4], [41.4, 11.4],
    [64.6, -11.4], [64.6, 11.4]
  ];
  for (const [bx, bz] of s9Bollards) {
    const by = getGroundHeight(bx, bz);
    buildSafetyBollardParts(bx, by, bz, 0.96, concreteParts, steelParts);
    registerStaticCollider({ cx: bx, cy: by + 0.48, cz: bz, hx: 0.18, hy: 0.48, hz: 0.18, isWaistHigh: true });
    catwalkRailProxyParts.push(makePositionedBox(0.36, 0.96, 0.36, bx, by + 0.48, bz));
  }
  // Crane Yard & West Loading Bay concrete truck wheel-stops
  for (const wx of [44.5, 51.0, 57.5]) {
    concreteParts.push(
      buildParkingWheelStopPart(wx, 0, -48.5, 0, 2.1, 0.14),
      buildParkingWheelStopPart(wx, 0, 48.5, 0, 2.1, 0.14)
    );
  }
  for (const wz of [-12, 0, 12]) {
    concreteParts.push(buildParkingWheelStopPart(-64.2, 0, wz, Math.PI * 0.5, 2.1, 0.14));
  }

  // Industrial foundry perimeter concrete rubble & slag berms (merged into concreteParts + steelParts -> 0 extra DC!)
  const s9SlagBerms: Array<{ x: number; z: number; span: number; depth: number; h: number; yaw: number; seed: number }> = [
    // North perimeter wall toe (behind Chemical Vats & NE Crane Yard)
    { x: -54, z: -53.6, span: 6.2, depth: 1.7, h: 0.72, yaw: 0.05, seed: 301 },
    { x: -22, z: -53.6, span: 5.4, depth: 1.5, h: 0.62, yaw: -0.04, seed: 302 },
    { x: -6, z: -53.6, span: 5.6, depth: 1.5, h: 0.64, yaw: 0.06, seed: 303 },
    { x: 10, z: -53.6, span: 5.2, depth: 1.5, h: 0.60, yaw: -0.05, seed: 304 },
    { x: 46, z: -53.5, span: 5.8, depth: 1.7, h: 0.70, yaw: 0.08, seed: 305 },
    { x: 62, z: -53.2, span: 4.8, depth: 1.8, h: 0.76, yaw: 0.42, seed: 306 },
    // South perimeter wall toe
    { x: -52, z: 53.6, span: 6.0, depth: 1.7, h: 0.70, yaw: -0.05, seed: 307 },
    { x: -26, z: 53.6, span: 5.4, depth: 1.6, h: 0.65, yaw: 0.04, seed: 308 },
    { x: 22, z: 53.6, span: 5.6, depth: 1.6, h: 0.68, yaw: -0.04, seed: 309 },
    { x: 46, z: 53.5, span: 5.8, depth: 1.7, h: 0.70, yaw: 0.06, seed: 310 },
    { x: 62, z: 53.2, span: 4.8, depth: 1.8, h: 0.75, yaw: -0.38, seed: 311 },
    // West & East perimeter walls
    { x: -68.6, z: -38, span: 5.4, depth: 1.5, h: 0.64, yaw: Math.PI * 0.5, seed: 312 },
    { x: -68.6, z: 38, span: 5.4, depth: 1.5, h: 0.64, yaw: Math.PI * 0.5, seed: 313 },
    { x: 68.6, z: -40, span: 5.2, depth: 1.5, h: 0.66, yaw: Math.PI * 0.5, seed: 314 },
    { x: 68.6, z: 34, span: 5.6, depth: 1.6, h: 0.68, yaw: Math.PI * 0.5, seed: 315 }
  ];
  for (const sb of s9SlagBerms) {
    buildRubbleBermParts(sb.x, 0, sb.z, sb.span, sb.depth, sb.h, sb.yaw, sb.seed, concreteParts, steelParts);
    registerStaticCollider({
      cx: sb.x,
      cy: sb.h * 0.45,
      cz: sb.z,
      hx: sb.span * 0.46,
      hy: sb.h * 0.45,
      hz: sb.depth * 0.46,
      yaw: sb.yaw,
      isWaistHigh: true
    });
    catwalkRailProxyParts.push(makePositionedBox(sb.span * 0.92, sb.h * 0.9, sb.depth * 0.92, sb.x, sb.h * 0.45, sb.z, sb.yaw));
  }

  // =========================================================================
  // 9. INSTANCED WAIST-HIGH CONCRETE BARRIERS & MACHINE GUARDS (20 props + 1-DC Safety Hazard Curbs)
  // =========================================================================
  const barrierSpecs: Array<[number, number, number]> = [
    [-48, -7, 0.14], [-48, 7, -0.14],
    [-31, -2, Math.PI / 2], [-10, 0, 0.12], [2, 0, -0.12], [22, -2, Math.PI / 2],
    [-6, -18, 0.08], [6, 18, -0.08],
    [-22, 36, 0.1], [-10, 36, 0], [6, 36, 0], [18, 36, -0.1],
    [40, -10, Math.PI / 2], [40, 10, Math.PI / 2],
    [46, -12.6, 0.05], [53, -12.6, -0.04], [60, -12.6, 0.08],
    [46, 12.6, -0.05], [53, 12.6, 0.04], [60, 12.6, -0.08]
  ];
  const glbBarrier = extractCachedPropMesh(assets, 'assets/models/props/concrete_barrier.glb', {
    targetWidthX: 3.4,
    targetHeightY: 1.12,
    targetDepthZ: 0.82,
    trackGeom,
    trackMat,
    roughnessFloor: 0.72,
    metalnessCap: 0.15
  });
  const barrierGeom = glbBarrier ? glbBarrier.geometry : trackGeom(buildJerseyBarrierGeometry(3.4));
  const barrierMat = glbBarrier ? glbBarrier.material : concreteStructMat;
  const barriersInst = new THREE.InstancedMesh(barrierGeom, barrierMat, barrierSpecs.length);
  barriersInst.castShadow = true;
  barriersInst.receiveShadow = true;

  const hazardTex = trackTex(createHazardStripeTexture());
  const stripeMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: hazardTex,
      roughness: 0.7,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2
    })
  );
  const stripeGeom = trackGeom(new THREE.BoxGeometry(3.37, 0.16, 0.415));
  const stripeInst = new THREE.InstancedMesh(stripeGeom, stripeMat, barrierSpecs.length);

  // Merge all turbine, chemical vat & loading-dock yellow-black safety curb pads into 1 DC reusing stripeMat!
  if (hazardCurbParts.length > 0) {
    const hazardCurbMesh = new THREE.Mesh(
      trackGeom(mergeAndDispose(hazardCurbParts, { ensureUv1: false })),
      stripeMat
    );
    hazardCurbMesh.receiveShadow = true;
    hazardCurbMesh.name = 'Sektor9_SafetyHazardCurbs';
    group.add(hazardCurbMesh);
  }

  for (let i = 0; i < barrierSpecs.length; i++) {
    const [bx, bz, bry] = barrierSpecs[i];
    const baseY = getGroundHeight(bx, bz);
    dummy.position.set(bx, baseY, bz);
    dummy.rotation.set(0, bry, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    barriersInst.setMatrixAt(i, dummy.matrix);

    dummy.position.set(bx, baseY + 0.96, bz);
    dummy.updateMatrix();
    stripeInst.setMatrixAt(i, dummy.matrix);

    registerStaticCollider(
      { cx: bx, cy: baseY + 0.56, cz: bz, hx: 1.72, hy: 0.56, hz: 0.44, yaw: bry, isWaistHigh: true },
      'barrier'
    );
    catwalkRailProxyParts.push(makePositionedBox(3.4, 1.12, 0.84, bx, baseY + 0.56, bz, bry));

    const sinY = Math.sin(bry);
    const cosY = Math.cos(bry);
    vaultLinks.push({
      start: [bx - sinY * 1.8, baseY + 0.1, bz - cosY * 1.8],
      end: [bx + sinY * 1.8, baseY + 0.1, bz + cosY * 1.8],
      kind: 'vault',
      radius: 1.35
    });
    coverNodes.push(
      {
        position: new THREE.Vector3(bx + sinY * 1.08, baseY, bz + cosY * 1.08),
        normal: new THREE.Vector3(sinY, 0, cosY),
        isWaistHigh: true
      },
      {
        position: new THREE.Vector3(bx - sinY * 1.08, baseY, bz - cosY * 1.08),
        normal: new THREE.Vector3(-sinY, 0, -cosY),
        isWaistHigh: true
      }
    );
  }
  barriersInst.instanceMatrix.needsUpdate = true;
  barriersInst.computeBoundingSphere();
  stripeInst.instanceMatrix.needsUpdate = true;
  stripeInst.computeBoundingSphere();
  if (glbBarrier) {
    group.add(barriersInst);
  } else {
    group.add(barriersInst, stripeInst);
  }

  // Register unified baked collision proxy (railings, turbines, vats, containers, bollards, slag berms, barriers -> 0 DC!)
  const propsCollisionProxy = new THREE.Mesh(
    mergeAndDispose(catwalkRailProxyParts, { ensureUv1: false, nonIndexed: true })
  );
  propsCollisionProxy.name = 'Sektor9_PropsCollisionProxy';
  propsCollisionProxy.updateMatrixWorld(true);
  physics.registerBVHMesh(propsCollisionProxy);
  navMeshes.push(propsCollisionProxy);
  orphanProxyMeshes.push(propsCollisionProxy);

  // =========================================================================
  // 10. DESTRUCTIBLES: 10 EXPLOSIVE INDUSTRIAL FUEL DRUMS + 10 SHIPPING CRATES (2 DC)
  // =========================================================================
  const drumCoords: Array<[number, number]> = [
    [-46, -12], [-28, -16], [-5, -10], [18, -12],
    [-28, 16], [18, 14], [-10, -35], [14, 38],
    [-8, -29.6], [44, -14] // Note: (-8, -29.6) sits on North Elevated Catwalk (y = 3.4m)!
  ];
  const glbDrum = extractCachedPropMesh(assets, 'assets/models/props/oil_barrel.glb', {
    targetWidthX: 0.76,
    targetHeightY: 1.08,
    targetDepthZ: 0.76,
    offsetY: -0.54,
    trackGeom,
    trackMat,
    roughnessFloor: 0.45,
    metalnessCap: 0.48
  });
  const drumGeom = glbDrum ? glbDrum.geometry : trackGeom(buildRibbedSteelDrumGeometry(0.38, 1.08));
  const drumMat = glbDrum ? glbDrum.material : rustedMachineryMat;
  const drumsInst = new THREE.InstancedMesh(drumGeom, drumMat, drumCoords.length);
  drumsInst.receiveShadow = true;

  const fireDrumIndices = [1, 2, 6, 9];
  const fireDrumSlotByIdx = new Map<number, number>();
  const fireDrumAlive: boolean[] = new Array(fireDrumIndices.length).fill(true);
  for (let f = 0; f < fireDrumIndices.length; f++) {
    fireDrumSlotByIdx.set(fireDrumIndices[f], f);
  }

  const destructNavParts: THREE.BufferGeometry[] = [];
  for (let i = 0; i < drumCoords.length; i++) {
    const [dx, dz] = drumCoords[i];
    const baseY = getGroundHeight(dx, dz);
    dummy.position.set(dx, baseY + 0.54, dz);
    dummy.rotation.set(0, i * 0.85, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    drumsInst.setMatrixAt(i, dummy.matrix);
    drumsInst.setColorAt(i, _sColor.setHex(fireDrumSlotByIdx.has(i) ? 0xd43624 : 0xb82e22));

    const colliderIndex = registerStaticCollider({
      cx: dx,
      cy: baseY + 0.54,
      cz: dz,
      hx: 0.42,
      hy: 0.54,
      hz: 0.42,
      isWaistHigh: true,
      label: `sektor9_drum_${i}`
    });

    const id = `sektor9_drum_${i}`;
    const prop: DestructibleProp = {
      id,
      kind: 'barrel',
      position: new THREE.Vector3(dx, baseY + 0.54, dz),
      radius: 0.46,
      height: 1.08,
      hp: 40,
      maxHp: 40,
      alive: true,
      instanceIndex: i,
      mesh: drumsInst,
      colliderIndex,
      explosive: true,
      blastRadius: 6.5,
      blastDamage: 190
    };
    destructibles.push(prop);
    destructibleById.set(id, prop);

    const rawBox = makePositionedBox(0.8, 1.1, 0.8, dx, baseY + 0.55, dz);
    const niBox = rawBox.toNonIndexed();
    rawBox.dispose();
    const bvh = new THREE.Mesh(niBox);
    bvh.userData.destructibleId = id;
    bvh.updateMatrixWorld(true);
    physics.registerBVHMesh(bvh);
    destructibleBvhById.set(id, bvh);
    orphanProxyMeshes.push(bvh);

    destructNavParts.push(makePositionedBox(0.84, 1.1, 0.84, dx, baseY + 0.55, dz));
  }
  drumsInst.instanceMatrix.needsUpdate = true;
  if (drumsInst.instanceColor) drumsInst.instanceColor.needsUpdate = true;
  drumsInst.computeBoundingSphere();
  group.add(drumsInst);

  const crateCoords: Array<[number, number, number]> = [
    [-60, -8, 0.1], [-60, 8, -0.2], [-34, 8, 0.25], [-5, 4, -0.1],
    [22, 6, 0.15], [-20, -37, 0.3], [12, -37, -0.2], [-18, 42, 0.15],
    [8, -29.5, 0.05], [44, 14, -0.3] // Note: (8, -29.5) sits on North Elevated Catwalk (y = 3.4m)!
  ];
  const glbCrate = extractCachedPropMesh(assets, 'assets/models/props/military_crate.glb', {
    targetWidthX: 1.45,
    targetHeightY: 1.06,
    targetDepthZ: 1.16,
    offsetY: -0.53,
    trackGeom,
    trackMat,
    roughnessFloor: 0.72,
    metalnessCap: 0.15
  });
  const crateGeom = glbCrate ? glbCrate.geometry : trackGeom(buildFramedMilitaryCrateGeometry(1.45, 1.06, 1.16));
  const crateMat = glbCrate ? glbCrate.material : woodCrateMat;
  const cratesInst = new THREE.InstancedMesh(crateGeom, crateMat, crateCoords.length);
  cratesInst.castShadow = !detectMobileDevice();
  cratesInst.receiveShadow = true;

  for (let i = 0; i < crateCoords.length; i++) {
    const [cx, cz, cry] = crateCoords[i];
    const baseY = getGroundHeight(cx, cz);
    dummy.position.set(cx, baseY + 0.53, cz);
    dummy.rotation.set(0, cry, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    cratesInst.setMatrixAt(i, dummy.matrix);

    const colliderIndex = registerStaticCollider({
      cx,
      cy: baseY + 0.53,
      cz,
      hx: 0.74,
      hy: 0.53,
      hz: 0.6,
      yaw: cry,
      isWaistHigh: true,
      label: `sektor9_crate_${i}`
    });

    const id = `sektor9_crate_${i}`;
    const prop: DestructibleProp = {
      id,
      kind: 'crate',
      position: new THREE.Vector3(cx, baseY + 0.53, cz),
      radius: 0.88,
      height: 1.06,
      hp: 55,
      maxHp: 55,
      alive: true,
      instanceIndex: i,
      mesh: cratesInst,
      colliderIndex,
      explosive: false
    };
    destructibles.push(prop);
    destructibleById.set(id, prop);

    const rawBox = makePositionedBox(1.46, 1.08, 1.18, cx, baseY + 0.54, cz, cry);
    const niBox = rawBox.toNonIndexed();
    rawBox.dispose();
    const bvh = new THREE.Mesh(niBox);
    bvh.userData.destructibleId = id;
    bvh.updateMatrixWorld(true);
    physics.registerBVHMesh(bvh);
    destructibleBvhById.set(id, bvh);
    orphanProxyMeshes.push(bvh);

    destructNavParts.push(makePositionedBox(1.48, 1.08, 1.2, cx, baseY + 0.54, cz, cry));
  }
  cratesInst.instanceMatrix.needsUpdate = true;
  cratesInst.computeBoundingSphere();
  group.add(cratesInst);

  const destructNavProxy = new THREE.Mesh(
    mergeAndDispose(destructNavParts, { ensureUv1: false, nonIndexed: true })
  );
  destructNavProxy.name = 'Sektor9_DestructNavProxy';
  destructNavProxy.updateMatrixWorld(true);
  navMeshes.push(destructNavProxy);
  orphanProxyMeshes.push(destructNavProxy);

  // =========================================================================
  // 11. BEACONS & 5 SHOOTABLE OVERHEAD WORKLIGHTS / ANGLED SKYLIGHT SHAFTS
  // =========================================================================
  const greenBeaconMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x22e868,
      emissive: 0x1ee660,
      emissiveIntensity: 1.9,
      roughness: 0.35
    })
  );
  const greenBeaconParts: THREE.BufferGeometry[] = [];
  const helipadHaloPositions: Array<[number, number, number]> = [];
  for (let bx = -9.6; bx <= 9.61; bx += 6.4) {
    for (const bz of [-9.6, 9.6]) {
      const gx = helipadCenter.x + bx;
      const gz = helipadCenter.z + bz;
      greenBeaconParts.push(makePositionedCylinder(0.14, 0.18, 0.12, 8, gx, 0.41, gz));
      helipadHaloPositions.push([gx, 0.49, gz]);
    }
  }
  const greenBeaconsMesh = new THREE.Mesh(
    trackGeom(mergeAndDispose(greenBeaconParts, { ensureUv1: false })),
    greenBeaconMat
  );
  group.add(greenBeaconsMesh);
  beaconMeshes.push(greenBeaconsMesh);

  const redBeaconMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xff3a1e,
      emissive: 0xff2c14,
      emissiveIntensity: 2.2,
      roughness: 0.25
    })
  );
  const redBeaconParts: THREE.BufferGeometry[] = [];
  for (const [rx, ry, rz] of [[-14, 6.4, -45], [2, 6.4, -45], [-5, 9.8, -4.5], [36, 6.3, -11], [36, 6.3, 11], [67.12, 2.38, 0]]) {
    const sg = new THREE.SphereGeometry(0.22, 8, 8);
    sg.translate(rx, ry, rz);
    redBeaconParts.push(sg);
  }
  const redBeaconsMesh = new THREE.Mesh(
    trackGeom(mergeAndDispose(redBeaconParts, { ensureUv1: false })),
    redBeaconMat
  );
  group.add(redBeaconsMesh);
  beaconMeshes.push(redBeaconsMesh);

  // 5 Shootable Overhead Industrial Worklights / Dusty Skylight Shafts
  const lightSpecs: Array<{ x: number; y: number; z: number; color: number; tiltZ: number; pole: boolean }> = [
    { x: -18, y: 9.2, z: 0, color: 0xffe4b4, tiltZ: 0.22, pole: false },   // Angled dusty skylight shaft W
    { x: 8, y: 9.2, z: 0, color: 0xffe4b4, tiltZ: 0.22, pole: false },     // Angled dusty skylight shaft E
    { x: -6, y: 8.6, z: -38, color: 0xd0ffbe, tiltZ: 0, pole: true },      // North Chemical Vat worklight
    { x: -2, y: 8.6, z: 38, color: 0xffd28e, tiltZ: 0, pole: true },       // South Security Control floodlight
    { x: 43, y: 8.8, z: -15, color: 0xcce8ff, tiltZ: 0, pole: true }       // East Crane Yard helipad pole
  ];
  const lampHeadMat = trackMat(new THREE.MeshBasicMaterial({ color: 0xfff4d8 }));
  const lampHeadGeom = trackGeom(new THREE.BoxGeometry(1.55, 0.26, 0.48));
  const lampHeadInst = new THREE.InstancedMesh(lampHeadGeom, lampHeadMat, lightSpecs.length);

  const skylightBeamMat = trackMat(createVolumetricBeamMaterial(0xffe6ba, 0.19, useNodeMaterials));
  const warmBeamMat = trackMat(createVolumetricBeamMaterial(0xffd28e, 0.22, useNodeMaterials));
  const chemBeamMat = trackMat(createVolumetricBeamMaterial(0xc0ffae, 0.2, useNodeMaterials));
  const coolBeamMat = trackMat(createVolumetricBeamMaterial(0xcce8ff, 0.22, useNodeMaterials));
  const workConeGeom = trackGeom(new THREE.CylinderGeometry(0.65, 5.4, 9.2, 18, 1, true));
  workConeGeom.translate(0, -4.6, 0);

  const puddleReflectPositions: Array<[number, number, number]> = [
    [helipadCenter.x - 7.5, 0.37, helipadCenter.z - 7.2],
    [helipadCenter.x + 7.5, 0.37, helipadCenter.z - 7.2],
    [helipadCenter.x - 7.5, 0.37, helipadCenter.z + 7.2],
    [helipadCenter.x + 7.5, 0.37, helipadCenter.z + 7.2]
  ];
  let wasHelipadExtractionColor = false;

  const HELIPAD_HALO_OFFSET = 0; // 8 slots [0..7]
  const LAMP_HALO_OFFSET = helipadHaloPositions.length; // 5 slots [8..12]
  const FIRE_GLOW_OFFSET = LAMP_HALO_OFFSET + lightSpecs.length; // 4 * 3 = 12 slots [13..24]
  const CHOPPER_GLOW_OFFSET = FIRE_GLOW_OFFSET + fireDrumIndices.length * 3; // 4 slots [25..28]
  const TERMINAL_GLOW_OFFSET = CHOPPER_GLOW_OFFSET + 4; // 3 slots [29..31]
  const GATE_GLOW_OFFSET = TERMINAL_GLOW_OFFSET + 3; // 2 slots [32..33]
  const PUDDLE_REFLECT_OFFSET = GATE_GLOW_OFFSET + 2; // 4 slots [34..37]
  const TOTAL_GLOW_INSTANCES = PUDDLE_REFLECT_OFFSET + puddleReflectPositions.length;

  for (let i = 0; i < lightSpecs.length; i++) {
    const ls = lightSpecs[i];
    if (ls.pole) {
      steelParts.push(
        makePositionedCylinder(0.14, 0.22, ls.y + 0.1, 8, ls.x, ls.y * 0.5, ls.z),
        makePositionedBox(1.8, 0.22, 0.34, ls.x, ls.y + 0.1, ls.z)
      );
      registerStaticCollider({ cx: ls.x, cy: ls.y * 0.5, cz: ls.z, hx: 0.26, hy: ls.y * 0.5, hz: 0.26 });
    } else {
      steelParts.push(makePositionedBox(1.85, 0.24, 0.55, ls.x, ls.y + 0.16, ls.z));
    }

    dummy.position.set(ls.x, ls.y, ls.z);
    dummy.rotation.set(0, 0, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    lampHeadInst.setMatrixAt(i, dummy.matrix);

    const beamMat =
      ls.color === 0xcce8ff
        ? coolBeamMat
        : ls.color === 0xd0ffbe
        ? chemBeamMat
        : ls.tiltZ !== 0
        ? skylightBeamMat
        : warmBeamMat;
    const beamMesh = new THREE.Mesh(workConeGeom, beamMat);
    beamMesh.position.set(ls.x, ls.y, ls.z);
    beamMesh.rotation.z = ls.tiltZ;
    beamMesh.name = `Sektor9_WorklightBeam_${i}`;
    group.add(beamMesh);

    const lightId = `sektor9_light_${i}`;
    const light: ShootableLight = {
      id: lightId,
      position: new THREE.Vector3(ls.x, ls.y, ls.z),
      alive: true,
      beamMesh,
      haloIndex: LAMP_HALO_OFFSET + i,
      radius: 1.3
    };
    shootableLights.push(light);
    lightById.set(lightId, light);
    lightIndexById.set(lightId, i);
  }
  lampHeadInst.instanceMatrix.needsUpdate = true;
  lampHeadInst.computeBoundingSphere();
  group.add(lampHeadInst);

  // =========================================================================
  // 12. POOLED BILLBOARDS: ADDITIVE GLOW/FLAMES (1 DC) + STEAM/SMOKE (1 DC)
  // =========================================================================
  const billboardGeom = trackGeom(createIsotropicBillboardGeometry());
  const glowTex = trackTex(createRadialGlowTexture('rgba(255,255,255,0.96)', 'rgba(255,232,195,0.22)'));
  const glowFlameMat = trackMat(
    new THREE.MeshBasicMaterial({
      map: glowTex,
      color: 0xffffff,
      transparent: true,
      opacity: 0.44,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide
    })
  );
  const glowFlameInst = new THREE.InstancedMesh(billboardGeom, glowFlameMat, TOTAL_GLOW_INSTANCES);
  glowFlameInst.name = 'Sektor9_PooledGlowFlameBillboards';
  glowFlameInst.frustumCulled = false;

  for (let i = 0; i < helipadHaloPositions.length; i++) {
    glowFlameInst.setColorAt(HELIPAD_HALO_OFFSET + i, _sColor.setHex(i % 2 === 0 ? 0xff381e : 0xff9424));
  }
  for (let i = 0; i < lightSpecs.length; i++) {
    glowFlameInst.setColorAt(LAMP_HALO_OFFSET + i, _sColor.setHex(lightSpecs[i].color));
  }
  for (let f = 0; f < fireDrumIndices.length; f++) {
    const base = FIRE_GLOW_OFFSET + f * 3;
    glowFlameInst.setColorAt(base, _sColor.setHex(0xff5e14));
    glowFlameInst.setColorAt(base + 1, _sColor.setHex(0xff9c24));
    glowFlameInst.setColorAt(base + 2, _sColor.setHex(0xfff0b0));
  }
  glowFlameInst.setColorAt(CHOPPER_GLOW_OFFSET, _sColor.setHex(0xff3b2f));
  glowFlameInst.setColorAt(CHOPPER_GLOW_OFFSET + 1, _sColor.setHex(0xff2218));
  glowFlameInst.setColorAt(CHOPPER_GLOW_OFFSET + 2, _sColor.setHex(0x22ff66));
  glowFlameInst.setColorAt(CHOPPER_GLOW_OFFSET + 3, _sColor.setHex(0xff7e30));
  glowFlameInst.setColorAt(TERMINAL_GLOW_OFFSET, _sColor.setHex(0xff3e24));
  glowFlameInst.setColorAt(TERMINAL_GLOW_OFFSET + 1, _sColor.setHex(0xff3e24));
  glowFlameInst.setColorAt(TERMINAL_GLOW_OFFSET + 2, _sColor.setHex(0xffa824));
  glowFlameInst.setColorAt(GATE_GLOW_OFFSET, _sColor.setHex(0xff2620));
  glowFlameInst.setColorAt(GATE_GLOW_OFFSET + 1, _sColor.setHex(0xff2620));
  for (let i = 0; i < puddleReflectPositions.length; i++) {
    glowFlameInst.setColorAt(PUDDLE_REFLECT_OFFSET + i, _sColor.setHex(i % 2 === 0 ? 0xd42814 : 0xd46814));
  }
  if (glowFlameInst.instanceColor) glowFlameInst.instanceColor.needsUpdate = true;
  group.add(glowFlameInst);

  // =========================================================================
  // 12b. ELEVATED CATWALK SIGNAL JAMMERS (2) + HELIPAD GENERATOR + TRANSIT TUNNEL (1 DC!)
  // =========================================================================
  const indicatorBoxGeom = trackGeom(new THREE.BoxGeometry(1, 1, 1));
  const indicatorMat = trackMat(
    new THREE.MeshBasicMaterial({
      color: 0xffffff,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2
    })
  );
  const interactiveIndicatorsInst = new THREE.InstancedMesh(indicatorBoxGeom, indicatorMat, 10);
  interactiveIndicatorsInst.name = 'Sektor9_InteractiveTerminalAndGateBeacons';
  interactiveIndicatorsInst.frustumCulled = false;

  const terminalSpecs: Array<{
    id: string;
    label: string;
    kind: ArenaTerminal['kind'];
    x: number;
    y: number;
    z: number;
    yaw: number;
    idleColor: number;
  }> = [
    {
      id: 's9_jammer_north',
      label: 'North Catwalk Signal Jammer',
      kind: 'jammer',
      x: -10.5,
      y: CATWALK_Y,
      z: -27.6,
      yaw: 0,
      idleColor: 0xff3e24
    },
    {
      id: 's9_jammer_south',
      label: 'South Catwalk Signal Jammer',
      kind: 'jammer',
      x: 4.5,
      y: CATWALK_Y,
      z: 28.2,
      yaw: Math.PI,
      idleColor: 0xff3e24
    },
    {
      id: 's9_crane_power',
      label: 'Helipad Beacon Generator',
      kind: 'breaker',
      x: 39.5,
      y: 0,
      z: -2.0,
      yaw: -Math.PI * 0.5,
      idleColor: 0xffa824
    }
  ];

  const terminals: ArenaTerminal[] = [];
  for (let i = 0; i < terminalSpecs.length; i++) {
    const ts = terminalSpecs[i];
    const baseY = ts.y;
    const sinY = Math.sin(ts.yaw);
    const cosY = Math.cos(ts.yaw);

    // Armored jammer / generator chassis + recessed monitor shroud hood + keypad deck + flanged transmitter mast (0 extra DC!)
    steelParts.push(
      makePositionedBox(1.16, 0.14, 0.84, ts.x, baseY + 0.07, ts.z, ts.yaw),
      makePositionedBox(1.05, 1.0, 0.72, ts.x, baseY + 0.5, ts.z, ts.yaw),
      makePositionedBox(1.0, 0.12, 0.34, ts.x + sinY * 0.24, baseY + 1.02, ts.z + cosY * 0.24, ts.yaw),
      makePositionedBox(0.92, 0.78, 0.48, ts.x - sinY * 0.08, baseY + 1.38, ts.z - cosY * 0.08, ts.yaw),
      // Recessed armored steel monitor hood framing the indicator display cleanly
      makePositionedBox(0.92, 0.08, 0.26, ts.x + sinY * 0.22, baseY + 1.66, ts.z + cosY * 0.22, ts.yaw),
      makePositionedBox(0.08, 0.58, 0.24, ts.x + sinY * 0.2 - cosY * 0.42, baseY + 1.38, ts.z + cosY * 0.2 + sinY * 0.42, ts.yaw),
      makePositionedBox(0.08, 0.58, 0.24, ts.x + sinY * 0.2 + cosY * 0.42, baseY + 1.38, ts.z + cosY * 0.2 - sinY * 0.42, ts.yaw),
      makePositionedBox(0.14, 2.2, 0.14, ts.x + cosY * 0.44, baseY + 1.1, ts.z - sinY * 0.44, ts.yaw),
      makePositionedCylinder(0.04, 0.06, 1.45, 8, ts.x + cosY * 0.44, baseY + 2.75, ts.z - sinY * 0.44),
      makePositionedCylinder(0.24, 0.08, 0.18, 10, ts.x + cosY * 0.44, baseY + 3.42, ts.z - sinY * 0.44)
    );
    registerStaticCollider({
      cx: ts.x,
      cy: baseY + 0.95,
      cz: ts.z,
      hx: 0.56,
      hy: 0.95,
      hz: 0.44,
      yaw: ts.yaw,
      label: ts.id
    });

    _sPos.set(ts.x + sinY * 0.22, baseY + 1.38, ts.z + cosY * 0.22);
    _sEuler.set(-0.22, ts.yaw, 0, 'YXZ');
    _sQuat.setFromEuler(_sEuler);
    _sScale.set(0.72, 0.44, 0.06);
    _sMat.compose(_sPos, _sQuat, _sScale);
    interactiveIndicatorsInst.setMatrixAt(i, _sMat);
    interactiveIndicatorsInst.setColorAt(i, _sColor.setHex(ts.idleColor));

    _sPos.set(ts.x, baseY + 1.88, ts.z);
    _sEuler.set(0, ts.yaw, 0);
    _sQuat.setFromEuler(_sEuler);
    _sScale.set(0.84, 0.12, 0.16);
    _sMat.compose(_sPos, _sQuat, _sScale);
    interactiveIndicatorsInst.setMatrixAt(3 + i, _sMat);
    interactiveIndicatorsInst.setColorAt(3 + i, _sColor.setHex(ts.idleColor));

    const idx = i;
    const idleHex = ts.idleColor;
    const term: ArenaTerminal = {
      id: ts.id,
      label: ts.label,
      kind: ts.kind,
      position: new THREE.Vector3(ts.x, baseY, ts.z),
      radius: 3.5,
      activated: false,
      setActivated: (on: boolean) => {
        term.activated = on;
        const hex = on ? 0x26ff82 : idleHex;
        interactiveIndicatorsInst.setColorAt(idx, _sColor.setHex(hex));
        interactiveIndicatorsInst.setColorAt(3 + idx, _sColor.setHex(hex));
        if (interactiveIndicatorsInst.instanceColor) {
          interactiveIndicatorsInst.instanceColor.needsUpdate = true;
        }
        glowFlameInst.setColorAt(TERMINAL_GLOW_OFFSET + idx, _sColor.setHex(hex));
        if (glowFlameInst.instanceColor) {
          glowFlameInst.instanceColor.needsUpdate = true;
        }
      }
    };
    terminals.push(term);
  }

  // East Service Tunnel Armored Blast Gate -> Ward 5 Quarantine Hospital (0 extra DC!)
  const gateArchX = 66.5;
  const gateZ = -24.0;
  const gatePos = new THREE.Vector3(64.5, 0, gateZ);
  concreteParts.push(
    makePositionedBox(2.0, 5.4, 1.6, gateArchX, 2.7, gateZ - 4.25),
    makePositionedBox(2.0, 5.4, 1.6, gateArchX, 2.7, gateZ + 4.25),
    makePositionedBox(3.4, 5.2, 0.85, 68.0, 2.6, gateZ - 3.9),
    makePositionedBox(3.4, 5.2, 0.85, 68.0, 2.6, gateZ + 3.9),
    makePositionedBox(3.6, 0.55, 8.6, 68.0, 5.0, gateZ),
    makePositionedBox(0.55, 1.15, 0.55, gateArchX - 1.25, 0.575, gateZ - 4.0),
    makePositionedBox(0.55, 1.15, 0.55, gateArchX - 1.25, 0.575, gateZ + 4.0)
  );
  corrugatedParts.push(makePositionedBox(0.35, 4.7, 7.0, 69.25, 2.35, gateZ));
  steelParts.push(
    makePositionedBox(1.7, 0.95, 10.2, gateArchX, 5.2, gateZ),
    makePositionedBox(0.55, 4.9, 0.55, gateArchX - 0.55, 2.45, gateZ - 3.4),
    makePositionedBox(0.55, 4.9, 0.55, gateArchX - 0.55, 2.45, gateZ + 3.4),
    makePositionedBox(0.38, 0.28, 8.4, gateArchX - 0.6, 6.2, gateZ),
    makeDiagonalStrut(gateArchX - 0.6, 5.25, gateZ - 3.8, gateArchX - 0.6, 6.18, gateZ - 1.9, 0.12),
    makeDiagonalStrut(gateArchX - 0.6, 5.25, gateZ - 1.9, gateArchX - 0.6, 6.18, gateZ, 0.12),
    makeDiagonalStrut(gateArchX - 0.6, 5.25, gateZ, gateArchX - 0.6, 6.18, gateZ + 1.9, 0.12),
    makeDiagonalStrut(gateArchX - 0.6, 5.25, gateZ + 1.9, gateArchX - 0.6, 6.18, gateZ + 3.8, 0.12),
    // Recessed blast-shutter roller drum & horizontal armored slats
    makePositionedBox(0.82, 0.7, 7.0, 68.78, 4.4, gateZ),
    makePositionedBox(0.16, 0.14, 6.9, 69.04, 0.75, gateZ),
    makePositionedBox(0.16, 0.14, 6.9, 69.04, 1.5, gateZ),
    makePositionedBox(0.16, 0.14, 6.9, 69.04, 2.25, gateZ),
    makePositionedBox(0.16, 0.14, 6.9, 69.04, 3.0, gateZ),
    makePositionedBox(0.16, 0.14, 6.9, 69.04, 3.75, gateZ)
  );
  registerStaticCollider({ cx: gateArchX, cy: 2.6, cz: gateZ - 4.2, hx: 1.05, hy: 2.6, hz: 0.8 }, 'building');
  registerStaticCollider({ cx: gateArchX, cy: 2.6, cz: gateZ + 4.2, hx: 1.05, hy: 2.6, hz: 0.8 }, 'building');
  minimapFeatures.push({
    type: 'rect',
    x: gatePos.x,
    z: gatePos.z,
    w: 3.0,
    h: 8.0,
    kind: 'courtyard',
    fill: 'rgba(232, 93, 56, 0.20)',
    stroke: 'rgba(232, 93, 56, 0.78)',
    lineWidth: 1.1,
    label: 'TUNL',
    labelColor: 'rgba(255, 224, 210, 0.9)'
  });

  _sQuat.identity();
  _sPos.set(gateArchX - 0.8, 4.95, gateZ);
  _sScale.set(0.34, 0.4, 7.4);
  _sMat.compose(_sPos, _sQuat, _sScale);
  interactiveIndicatorsInst.setMatrixAt(6, _sMat);
  _sPos.set(gateArchX - 0.82, 2.4, gateZ - 3.35);
  _sScale.set(0.24, 4.1, 0.24);
  _sMat.compose(_sPos, _sQuat, _sScale);
  interactiveIndicatorsInst.setMatrixAt(7, _sMat);
  _sPos.set(gateArchX - 0.82, 2.4, gateZ + 3.35);
  _sScale.set(0.24, 4.1, 0.24);
  _sMat.compose(_sPos, _sQuat, _sScale);
  interactiveIndicatorsInst.setMatrixAt(8, _sMat);
  _sPos.set(gateArchX - 1.35, 0.015, gateZ);
  _sScale.set(0.48, 0.03, 6.0);
  _sMat.compose(_sPos, _sQuat, _sScale);
  interactiveIndicatorsInst.setMatrixAt(9, _sMat);
  for (let slot = 6; slot <= 9; slot++) {
    interactiveIndicatorsInst.setColorAt(slot, _sColor.setHex(0xff2620));
  }
  interactiveIndicatorsInst.instanceMatrix.needsUpdate = true;
  if (interactiveIndicatorsInst.instanceColor) interactiveIndicatorsInst.instanceColor.needsUpdate = true;
  group.add(interactiveIndicatorsInst);

  const transitGate: ArenaTransitGate = {
    id: 'sektor9_east_gate',
    label: 'TRANSIT TUNNEL → WARD 5 QUARANTINE',
    position: gatePos,
    radius: 4.8,
    targetArenaId: 'ward5',
    targetLabel: 'WARD 5: QUARANTINE HOSPITAL',
    unlocked: false,
    setUnlocked: (unlocked: boolean) => {
      transitGate.unlocked = unlocked;
      const hex = unlocked ? 0x1eff7a : 0xff2620;
      for (let slot = 6; slot <= 9; slot++) {
        interactiveIndicatorsInst.setColorAt(slot, _sColor.setHex(hex));
      }
      if (interactiveIndicatorsInst.instanceColor) {
        interactiveIndicatorsInst.instanceColor.needsUpdate = true;
      }
      glowFlameInst.setColorAt(GATE_GLOW_OFFSET, _sColor.setHex(hex));
      glowFlameInst.setColorAt(GATE_GLOW_OFFSET + 1, _sColor.setHex(hex));
      if (glowFlameInst.instanceColor) {
        glowFlameInst.instanceColor.needsUpdate = true;
      }
    }
  };

  // Named District Zones & Zero-Allocation Zone Lookup (both North & South elevated decks map to Upper Steel Catwalks!)
  const zones: ArenaZone[] = [
    {
      id: 's9_west_loading',
      name: 'WEST LOADING BAY',
      subtitle: 'FOUNDRY ENTRY · CORRUGATED SHUTTER DOCKS',
      minX: -69,
      maxX: -41.5,
      minZ: -54,
      maxZ: 54,
      accentColor: '#94a3b8'
    },
    {
      id: 's9_upper_catwalks',
      name: 'UPPER STEEL CATWALKS',
      subtitle: 'ELEVATED GANTRY (+3.4M) · SIGNAL JAMMERS & OVERWATCH',
      minX: -37,
      maxX: 33,
      minZ: -31.5,
      maxZ: -24.5,
      accentColor: '#f59e0b'
    },
    {
      id: 's9_north_vats',
      name: 'NORTH CHEMICAL VATS',
      subtitle: 'RED ZONE · BIO-SLUDGE STORAGE & INFECTED BREACH',
      minX: -41.5,
      maxX: 36.5,
      minZ: -54,
      maxZ: -31.5,
      accentColor: '#4ade80'
    },
    {
      id: 's9_east_crane_yard',
      name: 'EAST CRANE YARD HELIPAD',
      subtitle: 'EVAC-09 EXTRACTION LZ & SERVICE TRANSIT TUNNEL',
      minX: 36.5,
      maxX: 69,
      minZ: -54,
      maxZ: 54,
      accentColor: '#32e67c'
    },
    {
      id: 's9_turbine_hall',
      name: 'CENTRAL TURBINE HALL',
      subtitle: 'HEAVY SMELTING FLOOR · OVERHEAD CRANE CROSSFIRE',
      minX: -41.5,
      maxX: 36.5,
      minZ: -24.5,
      maxZ: 54,
      accentColor: '#e85d38'
    }
  ];

  const getZoneAt = (x: number, z: number): ArenaZone | null => {
    // Match BOTH North and South elevated steel catwalks & ramps cleanly
    if (x >= -37 && x <= 33 && ((z >= -31.5 && z <= -24.5) || (z >= 24.5 && z <= 31.5))) {
      return zones[1];
    }
    for (let i = 0; i < zones.length; i++) {
      const zn = zones[i];
      if (x >= zn.minX && x <= zn.maxX && z >= zn.minZ && z <= zn.maxZ) {
        return zn;
      }
    }
    return null;
  };

  const cinematicPoints: ArenaCinematicPoints = {
    introStart: new THREE.Vector3(-48, 17.5, -36),
    introMid: new THREE.Vector3(14, 13.5, 22),
    introEnd: new THREE.Vector3(-62, 4.8, -5.0),
    lookTarget: new THREE.Vector3(-4, 3.2, 0),
    gateFocus: new THREE.Vector3(gatePos.x, 2.8, gatePos.z)
  };

  // Steam plumes rising from burning fuel drums, chemical vat vents & rooftop skyline vents (1 DC)
  const PUFFS_PER_SOURCE = 3;
  const vatVentCoords: Array<[number, number]> = [[-22, -41], [-6, -40], [10, -41]];
  const rooftopVentCoords: Array<[number, number, number]> = [
    [77.5, 22.0, 18.0],
    [79.0, 27.5, -21.0],
    [54.0, 19.5, 61.0]
  ];
  const steamSmokeTex = trackTex(createSteamSmokeTexture());
  const steamSmokeMat = trackMat(
    new THREE.MeshBasicMaterial({
      map: steamSmokeTex,
      color: 0xffffff,
      transparent: true,
      opacity: 0.4,
      depthWrite: false,
      side: THREE.DoubleSide
    })
  );
  const steamSmokeInst = new THREE.InstancedMesh(
    billboardGeom,
    steamSmokeMat,
    (fireDrumIndices.length + vatVentCoords.length + rooftopVentCoords.length) * PUFFS_PER_SOURCE
  );
  steamSmokeInst.name = 'Sektor9_PooledSteamSmoke';
  steamSmokeInst.frustumCulled = false;
  group.add(steamSmokeInst);

  // =========================================================================
  // 12c. URBAN BRICK & CONCRETE SKYLINE TOWERS + WATER TOWERS + LAYERED WINDOWS (3 DC!)
  // =========================================================================
  const skyBrickParts: THREE.BufferGeometry[] = [];
  const skyConcreteParts: THREE.BufferGeometry[] = [];
  const skyWinParts: THREE.BufferGeometry[] = [];

  const skylineSpecs: Array<{
    x: number;
    z: number;
    w: number;
    h: number;
    d: number;
    kind: 'brick' | 'concrete';
    waterTower: boolean;
    fireEscape: boolean;
  }> = [
    // East backdrop skyline directly framing the UH-60 & Storm Helipad (1797008431428.jpg!)
    { x: 85, z: 0, w: 18, h: 36, d: 24, kind: 'concrete', waterTower: true, fireEscape: false },
    { x: 95, z: -18, w: 20, h: 46, d: 22, kind: 'concrete', waterTower: false, fireEscape: false },
    { x: 83, z: 24, w: 17, h: 25, d: 24, kind: 'brick', waterTower: true, fireEscape: true },
    { x: 88, z: -36, w: 18, h: 31, d: 22, kind: 'brick', waterTower: true, fireEscape: true },
    { x: 96, z: 42, w: 20, h: 40, d: 24, kind: 'concrete', waterTower: false, fireEscape: false },
    // North & South flanking mid-rise brick/concrete loft blocks
    { x: 52, z: -68, w: 28, h: 29, d: 18, kind: 'concrete', waterTower: false, fireEscape: false },
    { x: 52, z: 68, w: 28, h: 27, d: 18, kind: 'brick', waterTower: true, fireEscape: true },
    { x: 24, z: -69, w: 24, h: 24, d: 16, kind: 'brick', waterTower: false, fireEscape: false }
  ];

  const pushTowerWindowFace = (cx: number, cy: number, cz: number, w: number, h: number, ry: number) => {
    const wg = new THREE.PlaneGeometry(w, h);
    wg.rotateY(ry);
    wg.translate(cx, cy, cz);
    const uvAttr = wg.getAttribute('uv');
    const repU = Math.max(1, Math.round(w / 8));
    const repV = Math.max(1, Math.round(h / 9));
    for (let u = 0; u < uvAttr.count; u++) {
      uvAttr.setXY(u, uvAttr.getX(u) * repU, uvAttr.getY(u) * repV);
    }
    skyWinParts.push(wg);
  };

  for (const sb of skylineSpecs) {
    const targetParts = sb.kind === 'brick' ? skyBrickParts : skyConcreteParts;
    // Main stepped tower mass + upper setback penthouse + cornice trim
    targetParts.push(makePositionedBox(sb.w, sb.h, sb.d, sb.x, sb.h * 0.5, sb.z));
    targetParts.push(
      makePositionedBox(sb.w * 0.76, sb.h * 0.24, sb.d * 0.76, sb.x + 0.6, sb.h + sb.h * 0.12, sb.z),
      makePositionedBox(sb.w + 0.7, 0.55, sb.d + 0.7, sb.x, sb.h - 0.3, sb.z)
    );
    // Vertical architectural concrete/brick window mullions framing the bay
    for (let mz = sb.z - sb.d * 0.42; mz <= sb.z + sb.d * 0.43; mz += sb.d * 0.21) {
      targetParts.push(makePositionedBox(0.45, sb.h - 2.2, 0.42, sb.x - sb.w * 0.5 - 0.15, sb.h * 0.5, mz));
    }
    // Layered recessed window panes facing West (-X toward helipad/arena) & South/North
    pushTowerWindowFace(sb.x - sb.w * 0.5 - 0.04, sb.h * 0.52, sb.z, sb.d * 0.88, sb.h * 0.84, -Math.PI / 2);
    pushTowerWindowFace(
      sb.x - sb.w * 0.38 + 0.56,
      sb.h + sb.h * 0.12,
      sb.z,
      sb.d * 0.66,
      sb.h * 0.18,
      -Math.PI / 2
    );
    if (sb.z < 0) {
      pushTowerWindowFace(sb.x, sb.h * 0.52, sb.z + sb.d * 0.5 + 0.04, sb.w * 0.88, sb.h * 0.84, 0);
    } else if (sb.z > 0) {
      pushTowerWindowFace(sb.x, sb.h * 0.52, sb.z - sb.d * 0.5 - 0.04, sb.w * 0.88, sb.h * 0.84, Math.PI);
    }
    // Exterior steel fire-escape landings & diagonal stair flights on brick towers
    if (sb.fireEscape) {
      const fx = sb.x - sb.w * 0.5 - 0.55;
      for (let fy = 4.5; fy < sb.h - 2.5; fy += 4.2) {
        steelParts.push(
          makePositionedBox(1.05, 0.14, 3.6, fx, fy, sb.z + 1.2),
          makePositionedBox(0.08, 0.82, 3.6, fx - 0.48, fy + 0.44, sb.z + 1.2),
          makeDiagonalStrut(fx, fy, sb.z - 0.2, fx, fy + 4.2, sb.z + 2.6, 0.1)
        );
      }
    }
    // Rooftop cylindrical cedar/steel water tower + pitched cone cap + support stilts
    if (sb.waterTower) {
      const wtx = sb.x - sb.w * 0.18;
      const wty = sb.h + sb.h * 0.24;
      const wtz = sb.z + sb.d * 0.18;
      steelParts.push(
        makePositionedCylinder(0.14, 0.16, 3.2, 6, wtx - 1.0, wty + 1.6, wtz - 1.0),
        makePositionedCylinder(0.14, 0.16, 3.2, 6, wtx + 1.0, wty + 1.6, wtz - 1.0),
        makePositionedCylinder(0.14, 0.16, 3.2, 6, wtx - 1.0, wty + 1.6, wtz + 1.0),
        makePositionedCylinder(0.14, 0.16, 3.2, 6, wtx + 1.0, wty + 1.6, wtz + 1.0),
        makePositionedCylinder(1.65, 1.65, 3.4, 14, wtx, wty + 4.8, wtz),
        makePositionedCylinder(0.12, 1.85, 1.2, 14, wtx, wty + 7.1, wtz)
      );
    }
  }

  const skylineBrickMat = trackMat(
    createArenaPBRMaterial({
      map: brickTex.diff,
      normalMap: brickTex.nor,
      armMap: brickTex.arm,
      aoMapIntensity: 0.72,
      roughness: 0.88,
      metalness: 0.08,
      color: 0x865d4f,
      useNodeMaterials
    })
  );
  const skylineConcreteMat = trackMat(
    createArenaPBRMaterial({
      map: asphaltTex.diff,
      normalMap: asphaltTex.nor,
      armMap: asphaltTex.arm,
      aoMapIntensity: 0.72,
      roughness: 0.86,
      metalness: 0.06,
      color: 0x808890,
      useNodeMaterials
    })
  );
  const skylineWinTex = trackTex(createSkylineWindowTexture());
  const skylineWinMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: skylineWinTex,
      emissive: 0xffffff,
      emissiveMap: skylineWinTex,
      emissiveIntensity: 0.34,
      roughness: 0.42,
      metalness: 0.22,
      envMapIntensity: 0.42
    })
  );

  const applySkylineTriplanarUVs = (geom: THREE.BufferGeometry, scale: number) => {
    const g = geom.index ? geom.toNonIndexed() : geom;
    if (g !== geom) geom.dispose();
    const pos = g.getAttribute('position');
    const nor = g.getAttribute('normal');
    const uv = g.getAttribute('uv');
    for (let i = 0; i < pos.count; i++) {
      const nx = Math.abs(nor.getX(i));
      const ny = Math.abs(nor.getY(i));
      const nz = Math.abs(nor.getZ(i));
      const px = pos.getX(i);
      const py = pos.getY(i);
      const pz = pos.getZ(i);
      if (ny >= nx && ny >= nz) {
        uv.setXY(i, px * scale, pz * scale);
      } else if (nx >= nz) {
        uv.setXY(i, pz * scale, py * scale);
      } else {
        uv.setXY(i, px * scale, py * scale);
      }
    }
    uv.needsUpdate = true;
    ensureUV1(g);
    return g;
  };

  const skyBrickGeom = trackGeom(applySkylineTriplanarUVs(mergeAndDispose(skyBrickParts), 0.065));
  const skylineBrickMesh = new THREE.Mesh(skyBrickGeom, skylineBrickMat);
  skylineBrickMesh.name = 'Sektor9_SkylineBrickTowers';
  group.add(skylineBrickMesh);

  const skyConcreteGeom = trackGeom(applySkylineTriplanarUVs(mergeAndDispose(skyConcreteParts), 0.045));
  const skylineConcreteMesh = new THREE.Mesh(skyConcreteGeom, skylineConcreteMat);
  skylineConcreteMesh.name = 'Sektor9_SkylineConcreteTowers';
  group.add(skylineConcreteMesh);

  const skylineWindowsMesh = new THREE.Mesh(trackGeom(mergeAndDispose(skyWinParts, { ensureUv1: false })), skylineWinMat);
  skylineWindowsMesh.name = 'Sektor9_SkylineWindows';
  group.add(skylineWindowsMesh);

  // =========================================================================
  // 13. MERGED STATIC STRUCTURAL MESHES (6 DC: brick, corrugated, concrete, rust, steel, yellow crane)
  // =========================================================================
  const brickMesh = new THREE.Mesh(trackGeom(mergeAndDispose(brickParts)), brickCutawayMat);
  brickMesh.castShadow = true;
  brickMesh.receiveShadow = true;
  brickMesh.name = 'Sektor9_BrickCutawayWalls';
  brickMesh.updateMatrixWorld(true);
  group.add(brickMesh);
  physics.registerBVHMesh(brickMesh);
  navMeshes.push(brickMesh);

  const corrugatedMesh = new THREE.Mesh(trackGeom(mergeAndDispose(corrugatedParts)), corrugatedCutawayMat);
  corrugatedMesh.castShadow = true;
  corrugatedMesh.receiveShadow = true;
  corrugatedMesh.name = 'Sektor9_CorrugatedCutawayShell';
  corrugatedMesh.updateMatrixWorld(true);
  group.add(corrugatedMesh);
  physics.registerBVHMesh(corrugatedMesh);

  const concreteMesh = new THREE.Mesh(trackGeom(mergeAndDispose(concreteParts)), concreteStructMat);
  concreteMesh.castShadow = true;
  concreteMesh.receiveShadow = true;
  concreteMesh.name = 'Sektor9_ConcreteFoundations';
  concreteMesh.updateMatrixWorld(true);
  group.add(concreteMesh);
  physics.registerBVHMesh(concreteMesh);
  navMeshes.push(concreteMesh);

  const rustedMachineryMesh = new THREE.Mesh(trackGeom(mergeAndDispose(rustParts)), rustedMachineryMat);
  rustedMachineryMesh.castShadow = true;
  rustedMachineryMesh.receiveShadow = true;
  rustedMachineryMesh.name = 'Sektor9_TurbinesAndVats';
  group.add(rustedMachineryMesh);

  const lowerSteelParts: THREE.BufferGeometry[] = [];
  const overheadSteelParts: THREE.BufferGeometry[] = [];
  for (let i = 0; i < steelParts.length; i++) {
    const g = steelParts[i];
    g.computeBoundingBox();
    if (g.boundingBox && g.boundingBox.min.y >= 6.0) {
      overheadSteelParts.push(g);
    } else {
      lowerSteelParts.push(g);
    }
  }
  const steelMesh = new THREE.Mesh(trackGeom(mergeAndDispose(lowerSteelParts)), darkSteelMat);
  steelMesh.castShadow = false;
  steelMesh.receiveShadow = true;
  steelMesh.name = 'Sektor9_SteelInfra';
  group.add(steelMesh);

  if (overheadSteelParts.length > 0) {
    const overheadSteelMesh = new THREE.Mesh(trackGeom(mergeAndDispose(overheadSteelParts)), darkSteelMat);
    overheadSteelMesh.castShadow = false;
    overheadSteelMesh.receiveShadow = true;
    overheadSteelMesh.name = 'Sektor9_OverheadRoofTrusses';
    overheadSteelMesh.userData.hideInOverheadCam = true;
    group.add(overheadSteelMesh);
  }

  const craneMesh = new THREE.Mesh(trackGeom(mergeAndDispose(craneParts)), yellowCraneMat);
  craneMesh.castShadow = false;
  craneMesh.receiveShadow = true;
  craneMesh.name = 'Sektor9_OverheadYellowCrane';
  craneMesh.userData.hideInOverheadCam = true;
  group.add(craneMesh);

  // Localized non-shadow PointLight pools (desktop only; castShadow = false strictly!)
  const isMobileS9 = detectMobileDevice();
  const arenaPointLights: Array<{ light: THREE.PointLight; baseIntensity: number }> = [];
  if (!isMobileS9) {
    const s9Lights: Array<[number, number, number, number, number, number]> = [
      [53.0, 2.2, 0.0, 0xff5a28, 6.0, 18],   // Helipad warm red/amber beacon + cabin bounce
      [-2.0, 3.3, 47.0, 0xeaf2fa, 28.0, 22], // Cold-Vault overhead industrial worklight fill
      [-2.0, 2.2, 45.2, 0xdceaf5, 24.0, 20], // Cold-Vault soft front fill on safe, FP-01 & Vance
      [-2.0, 1.3, 48.0, 0x68c4e8, 10.0, 10]  // Cold-Vault cryo canister accent glow
    ];
    for (const [lx, ly, lz, hex, intensity, dist] of s9Lights) {
      const pl = new THREE.PointLight(hex, intensity, dist, 1.5);
      pl.position.set(lx, ly, lz);
      pl.castShadow = false;
      group.add(pl);
      arenaPointLights.push({ light: pl, baseIntensity: intensity });
    }
  }

  // =========================================================================
  // 14. UH-60 EXTRACTION BLACK HAWK (Shared High-Detail Hollow-Bay Assembly!)
  // =========================================================================
  const chopperTex = trackTex(createFactoryChopperTexture());
  const chopperMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: chopperTex,
      vertexColors: true,
      color: 0xffffff,
      roughness: 0.36,
      metalness: 0.32
    })
  );
  const chopper = buildDetailedUH60Helicopter({
    name: 'EVAC09_UH60_BlackHawk',
    bodyMat: chopperMat,
    useNodeMaterials,
    trackGeom,
    trackMat,
    trackTex,
    assets,
    accentColorHex: 0xe85d38
  });
  chopper.group.position.set(helipadCenter.x, 38, helipadCenter.z);
  chopper.group.visible = false;
  group.add(chopper.group);

  // =========================================================================
  // 15. TACTICAL SPAWN, OBJECTIVE & SCAVENGE COORDINATES (Ground & Catwalk!)
  // =========================================================================
  const playerSpawn = new THREE.Vector3(-56, 0, 0);
  const zombieSpawns = [
    new THREE.Vector3(-24, 0, -37),
    new THREE.Vector3(-6, 0, -38),
    new THREE.Vector3(10, 0, -38),
    new THREE.Vector3(24, 0, -38),
    new THREE.Vector3(-22, 0, -49),
    new THREE.Vector3(10, 0, -49),
    new THREE.Vector3(-4, CATWALK_Y, -28) // Upper North Catwalk Bio-Spitter spawn!
  ];
  const humanSpawns = [
    new THREE.Vector3(-26, 0, 41),
    new THREE.Vector3(-4, 0, 40),
    new THREE.Vector3(16, 0, 41),
    new THREE.Vector3(-18, 0, 48),
    new THREE.Vector3(14, 0, 48),
    new THREE.Vector3(40, 0, 20)
  ];
  const supplyPoints = [
    new THREE.Vector3(-49, 0, -1),
    new THREE.Vector3(-5, 0, -16),
    new THREE.Vector3(-5, 0, 16),
    new THREE.Vector3(-18, CATWALK_Y, -28), // Elevated North Catwalk scavenge drop
    new THREE.Vector3(24, 0, 11),
    new THREE.Vector3(41, 0, 12)
  ];
  const bioDrivePoints = [
    new THREE.Vector3(-6, 0, -48),
    new THREE.Vector3(-2, CATWALK_Y, -28), // Elevated North Catwalk bio-drive!
    new THREE.Vector3(-2, 0, 45)
  ];
  const radioLogPoints = [
    new THREE.Vector3(-58, 0, 12),
    new THREE.Vector3(-22, 0, -36),
    new THREE.Vector3(14, CATWALK_Y, -28),
    new THREE.Vector3(-5, 0, -4),
    new THREE.Vector3(0, CATWALK_Y, 28),
    new THREE.Vector3(42, 0, -18)
  ];

  // =========================================================================
  // 16. ZERO-ALLOCATION ENVIRONMENT & BILLBOARD ANIMATION
  // =========================================================================
  let lastIsNight = false;
  let lastExtractionActive = false;
  let lastAnimNight = false;
  let lastAnimExtraction = false;
  let lastAnimatedElapsed = -10;

  const setBillboardMatrix = (
    inst: THREE.InstancedMesh,
    index: number,
    px: number,
    py: number,
    pz: number,
    sx: number,
    sy: number,
    sz: number,
    rotY = 0
  ) => {
    _sPos.set(px, py, pz);
    _sEuler.set(0, rotY, 0);
    _sQuat.setFromEuler(_sEuler);
    _sScale.set(sx, sy, sz);
    _sMat.compose(_sPos, _sQuat, _sScale);
    inst.setMatrixAt(index, _sMat);
  };

  const animateEnvironment = (elapsed: number, isNight: boolean, extractionActive: boolean) => {
    if (
      Math.abs(elapsed - lastAnimatedElapsed) < 0.032 &&
      isNight === lastAnimNight &&
      extractionActive === lastAnimExtraction
    ) {
      return;
    }
    lastAnimatedElapsed = elapsed;
    lastAnimNight = isNight;
    lastAnimExtraction = extractionActive;

    const pulse = 0.65 + 0.35 * Math.sin(elapsed * (extractionActive ? 7.5 : 3.2));
    greenBeaconMat.color.setHex(0xff5a28);
    greenBeaconMat.emissive.setHex(0xff3b18);
    greenBeaconMat.emissiveIntensity = extractionActive ? 1.65 + pulse * 1.4 : 1.35 + pulse * 0.75;
    redBeaconMat.emissiveIntensity = 1.1 + Math.abs(Math.sin(elapsed * 4.2)) * 1.9;
    chemSpillMat.emissiveIntensity = 0.30 + 0.08 * Math.sin(elapsed * 2.4);

    const nightScale = isNight ? 1.25 : 0.92;

    // 1. Helipad perimeter warm red/amber beacon halos (8 pooled instances) + 4 wet puddle reflection streaks
    const padScale = (extractionActive ? 1.05 + pulse * 0.35 : 0.95 + pulse * 0.25) * nightScale;
    let colorDirty = false;
    if (extractionActive !== wasHelipadExtractionColor) {
      wasHelipadExtractionColor = extractionActive;
      for (let i = 0; i < helipadHaloPositions.length; i++) {
        glowFlameInst.setColorAt(
          HELIPAD_HALO_OFFSET + i,
          _sColor.setHex(i % 2 === 0 ? 0xff381e : 0xff9424)
        );
      }
      colorDirty = true;
    }
    for (let i = 0; i < helipadHaloPositions.length; i++) {
      const h = helipadHaloPositions[i];
      setBillboardMatrix(glowFlameInst, HELIPAD_HALO_OFFSET + i, h[0], h[1], h[2], padScale, padScale, padScale);
    }
    for (let i = 0; i < puddleReflectPositions.length; i++) {
      const p = puddleReflectPositions[i];
      const ps = (1.05 + 0.16 * Math.sin(elapsed * 2.8 + i * 1.7)) * nightScale;
      setBillboardMatrix(glowFlameInst, PUDDLE_REFLECT_OFFSET + i, p[0], p[1], p[2], ps * 0.95, ps * 0.28, ps * 0.95);
    }
    if (colorDirty && glowFlameInst.instanceColor) {
      glowFlameInst.instanceColor.needsUpdate = true;
    }

    // 2. Overhead worklights & skylight shafts (zero-scaled when shot out!)
    const lampScale = isNight ? 4.3 : 2.9;
    for (let i = 0; i < shootableLights.length; i++) {
      const light = shootableLights[i];
      const slot = LAMP_HALO_OFFSET + i;
      if (!light.alive) {
        glowFlameInst.setMatrixAt(slot, _sZeroMat);
      } else {
        const hum = 1.0 + 0.04 * Math.sin(elapsed * 8.5 + i * 1.9);
        const s = lampScale * hum;
        setBillboardMatrix(glowFlameInst, slot, light.position.x, light.position.y + 0.05, light.position.z, s, s, s);
      }
    }

    // 3. Burning industrial fuel drum flames + rising smoke
    for (let f = 0; f < fireDrumIndices.length; f++) {
      const baseGlow = FIRE_GLOW_OFFSET + f * 3;
      const baseSmoke = f * PUFFS_PER_SOURCE;

      if (!fireDrumAlive[f]) {
        glowFlameInst.setMatrixAt(baseGlow, _sZeroMat);
        glowFlameInst.setMatrixAt(baseGlow + 1, _sZeroMat);
        glowFlameInst.setMatrixAt(baseGlow + 2, _sZeroMat);
        for (let k = 0; k < PUFFS_PER_SOURCE; k++) {
          steamSmokeInst.setMatrixAt(baseSmoke + k, _sZeroMat);
        }
        continue;
      }

      const [fx, fz] = drumCoords[fireDrumIndices[f]];
      const fy = getGroundHeight(fx, fz);
      const f1 = Math.sin(elapsed * 14.0 + f * 2.3);
      const f2 = Math.cos(elapsed * 21.5 + f * 1.4);
      const flick = 0.86 + 0.22 * f1 + 0.1 * f2;
      const swayX = 0.07 * Math.sin(elapsed * 11.0 + f * 1.8);
      const swayZ = 0.07 * Math.cos(elapsed * 12.8 + f * 2.5);

      const glowS = (isNight ? 1.48 : 1.12) * (0.94 + 0.08 * f1);
      setBillboardMatrix(glowFlameInst, baseGlow, fx, fy + 1.26, fz, glowS, glowS, glowS);
      setBillboardMatrix(
        glowFlameInst,
        baseGlow + 1,
        fx + swayX * 0.7,
        fy + 1.32 + 0.06 * f1,
        fz + swayZ * 0.7,
        0.62 + 0.08 * f2,
        1.02 * flick,
        0.62 + 0.08 * f2,
        elapsed * 0.8 + f
      );
      setBillboardMatrix(
        glowFlameInst,
        baseGlow + 2,
        fx - swayX * 0.4,
        fy + 1.20 + 0.04 * f2,
        fz - swayZ * 0.4,
        0.38,
        0.66 * flick,
        0.38,
        -elapsed * 1.1 + f * 1.7
      );

      for (let k = 0; k < PUFFS_PER_SOURCE; k++) {
        const phase = (elapsed * 0.35 + k / PUFFS_PER_SOURCE + f * 0.21) % 1.0;
        const env = Math.sin(phase * Math.PI);
        const sScale = (0.68 + phase * 1.75) * env;
        const sx = fx + phase * 0.8 + Math.sin(elapsed * 1.5 + f + k * 2.0) * 0.18;
        const sy = fy + 1.35 + phase * 2.85;
        const sz = fz - phase * 0.4 + Math.cos(elapsed * 1.3 + f + k * 1.7) * 0.15;
        setBillboardMatrix(steamSmokeInst, baseSmoke + k, sx, sy, sz, sScale, sScale, sScale, phase * 1.7 + k);
      }
    }

    // 4. Chemical vat + skyline rooftop drifting steam plumes (0 extra DC!)
    const vatBaseOffset = fireDrumIndices.length * PUFFS_PER_SOURCE;
    for (let v = 0; v < vatVentCoords.length; v++) {
      const [vx, vz] = vatVentCoords[v];
      const base = vatBaseOffset + v * PUFFS_PER_SOURCE;
      for (let k = 0; k < PUFFS_PER_SOURCE; k++) {
        const phase = (elapsed * 0.28 + k / PUFFS_PER_SOURCE + v * 0.27) % 1.0;
        const env = Math.sin(phase * Math.PI);
        const s = (1.1 + phase * 2.2) * env;
        const sx = vx + Math.sin(elapsed * 1.1 + v + k * 2.2) * 0.35;
        const sy = 0.6 + phase * 3.1;
        const sz = vz + phase * 0.65;
        setBillboardMatrix(steamSmokeInst, base + k, sx, sy, sz, s, s * 0.85, s, phase * 1.5 + k);
      }
    }
    const roofBaseOffset = vatBaseOffset + vatVentCoords.length * PUFFS_PER_SOURCE;
    for (let r = 0; r < rooftopVentCoords.length; r++) {
      const [rx, ry, rz] = rooftopVentCoords[r];
      const base = roofBaseOffset + r * PUFFS_PER_SOURCE;
      for (let k = 0; k < PUFFS_PER_SOURCE; k++) {
        const phase = (elapsed * 0.22 + k / PUFFS_PER_SOURCE + r * 0.31) % 1.0;
        const env = Math.sin(phase * Math.PI);
        const s = (1.6 + phase * 3.2) * env;
        const sx = rx + phase * 1.4 + Math.sin(elapsed * 0.8 + r + k * 1.9) * 0.45;
        const sy = ry + phase * 4.2;
        const sz = rz - phase * 0.7;
        setBillboardMatrix(steamSmokeInst, base + k, sx, sy, sz, s, s * 0.82, s, phase * 1.3 + k);
      }
    }

    // 5. UH-60 Black Hawk nav/strobe/cabin glows (0 extra DC!)
    if (chopper.group.visible) {
      chopper.group.updateMatrixWorld();
      const cs = chopper.strobeMat.opacity > 0.5 ? 1.55 : 0.32;
      _sWorldPt.set(0, 4.18, -10.2).applyMatrix4(chopper.group.matrixWorld);
      setBillboardMatrix(glowFlameInst, CHOPPER_GLOW_OFFSET, _sWorldPt.x, _sWorldPt.y, _sWorldPt.z, cs, cs, cs);

      _sWorldPt.set(-2.45, 1.78, 1.0).applyMatrix4(chopper.group.matrixWorld);
      setBillboardMatrix(glowFlameInst, CHOPPER_GLOW_OFFSET + 1, _sWorldPt.x, _sWorldPt.y, _sWorldPt.z, 0.30, 0.30, 0.30);

      _sWorldPt.set(2.45, 1.78, 1.0).applyMatrix4(chopper.group.matrixWorld);
      setBillboardMatrix(glowFlameInst, CHOPPER_GLOW_OFFSET + 2, _sWorldPt.x, _sWorldPt.y, _sWorldPt.z, 0.30, 0.30, 0.30);

      _sWorldPt.set(0, 1.45, -0.4).applyMatrix4(chopper.group.matrixWorld);
      setBillboardMatrix(glowFlameInst, CHOPPER_GLOW_OFFSET + 3, _sWorldPt.x, _sWorldPt.y, _sWorldPt.z, 2.2, 1.5, 2.2);
    } else {
      glowFlameInst.setMatrixAt(CHOPPER_GLOW_OFFSET, _sZeroMat);
      glowFlameInst.setMatrixAt(CHOPPER_GLOW_OFFSET + 1, _sZeroMat);
      glowFlameInst.setMatrixAt(CHOPPER_GLOW_OFFSET + 2, _sZeroMat);
      glowFlameInst.setMatrixAt(CHOPPER_GLOW_OFFSET + 3, _sZeroMat);
    }

    // 6. Interactive catwalk jammer, beacon generator & East Transit Tunnel halos (0 extra DC!)
    for (let t = 0; t < terminals.length; t++) {
      const term = terminals[t];
      const tPulse = term.activated
        ? 0.95 + 0.15 * Math.sin(elapsed * 2.4 + t)
        : 1.6 + 0.48 * Math.sin(elapsed * 5.0 + t * 1.4);
      const ts = tPulse * nightScale;
      setBillboardMatrix(
        glowFlameInst,
        TERMINAL_GLOW_OFFSET + t,
        term.position.x,
        term.position.y + 1.92,
        term.position.z,
        ts,
        ts,
        ts
      );
    }
    const gatePulse = transitGate.unlocked
      ? (2.6 + 0.9 * Math.sin(elapsed * 6.4)) * nightScale
      : (1.6 + 0.45 * Math.sin(elapsed * 3.4)) * nightScale;
    setBillboardMatrix(glowFlameInst, GATE_GLOW_OFFSET, gateArchX - 0.85, 5.0, gateZ - 2.7, gatePulse, gatePulse, gatePulse);
    setBillboardMatrix(glowFlameInst, GATE_GLOW_OFFSET + 1, gateArchX - 0.85, 5.0, gateZ + 2.7, gatePulse, gatePulse, gatePulse);

    glowFlameInst.instanceMatrix.needsUpdate = true;
    steamSmokeInst.instanceMatrix.needsUpdate = true;
  };

  animateEnvironment(0, false, false);

  const update = (_dt: number, elapsed: number, isNight: boolean): void => {
    lastIsNight = isNight;
    animateEnvironment(elapsed, isNight, lastExtractionActive);
  };

  const updateVisuals = (timeSec: number, chopperAltitude: number, extractionActive: boolean): void => {
    lastExtractionActive = extractionActive;

    if (extractionActive || chopperAltitude < 34) {
      chopper.group.visible = true;
      chopper.group.position.set(
        helipadCenter.x + Math.sin(timeSec * 0.45) * Math.max(0, (chopperAltitude - 2.5) * 0.22),
        Math.max(2.0, chopperAltitude),
        helipadCenter.z + Math.cos(timeSec * 0.38) * Math.max(0, (chopperAltitude - 2.5) * 0.2)
      );
      chopper.group.rotation.y = Math.PI * 0.72 + Math.sin(timeSec * 0.6) * 0.06;
      chopper.group.rotation.z = Math.sin(timeSec * 0.85) * 0.04;
      chopper.mainRotor.rotation.y = timeSec * 26.0;
      chopper.tailRotor.rotation.x = timeSec * 38.0;
      chopper.spotlightCone.rotation.z = Math.sin(timeSec * 1.4) * 0.18;
      chopper.strobeMat.opacity = Math.sin(timeSec * 8.0) > 0.65 ? 1.0 : 0.15;
    } else {
      chopper.group.visible = false;
    }

    animateEnvironment(timeSec, lastIsNight, extractionActive);
  };

  // =========================================================================
  // 17. INTERACTIVE DESTRUCTIBLES & SHOOTABLE OVERHEAD WORKLIGHTS
  // =========================================================================
  const damageDestructible = (id: string, dmg: number): { destroyed: boolean; prop: DestructibleProp } | null => {
    const prop = destructibleById.get(id);
    if (!prop || !prop.alive || dmg <= 0) return null;

    prop.hp = Math.max(0, prop.hp - dmg);
    if (prop.hp > 0) {
      return { destroyed: false, prop };
    }

    prop.alive = false;
    if (prop.mesh) {
      prop.mesh.setMatrixAt(prop.instanceIndex, _sZeroMat);
      prop.mesh.instanceMatrix.needsUpdate = true;
    }
    if (prop.colliderIndex !== undefined) {
      physics.setStaticBoxDisabled(prop.colliderIndex, true);
    }
    const bvhProxy = destructibleBvhById.get(id);
    if (bvhProxy) {
      physics.unregisterBVHMesh(bvhProxy, true);
      destructibleBvhById.delete(id);
    }

    if (prop.kind === 'barrel') {
      const fireSlot = fireDrumSlotByIdx.get(prop.instanceIndex);
      if (fireSlot !== undefined) {
        fireDrumAlive[fireSlot] = false;
        const baseGlow = FIRE_GLOW_OFFSET + fireSlot * 3;
        glowFlameInst.setMatrixAt(baseGlow, _sZeroMat);
        glowFlameInst.setMatrixAt(baseGlow + 1, _sZeroMat);
        glowFlameInst.setMatrixAt(baseGlow + 2, _sZeroMat);
        glowFlameInst.instanceMatrix.needsUpdate = true;

        const baseSmoke = fireSlot * PUFFS_PER_SOURCE;
        for (let k = 0; k < PUFFS_PER_SOURCE; k++) {
          steamSmokeInst.setMatrixAt(baseSmoke + k, _sZeroMat);
        }
        steamSmokeInst.instanceMatrix.needsUpdate = true;
      }
    }

    return { destroyed: true, prop };
  };

  const shatterLight = (id: string): boolean => {
    const light = lightById.get(id);
    if (!light || !light.alive) return false;

    light.alive = false;
    if (light.beamMesh) {
      light.beamMesh.visible = false;
    }
    if (light.haloIndex !== undefined) {
      glowFlameInst.setMatrixAt(light.haloIndex, _sZeroMat);
      glowFlameInst.instanceMatrix.needsUpdate = true;
    }
    const idx = lightIndexById.get(id);
    if (idx !== undefined) {
      lampHeadInst.setMatrixAt(idx, _sZeroMat);
      lampHeadInst.instanceMatrix.needsUpdate = true;
    }
    return true;
  };

  // =========================================================================
  // 18. FULL LEAK-FREE ARENA DISPOSAL
  // =========================================================================
  let disposed = false;
  const dispose = (): void => {
    if (disposed) return;
    disposed = true;

    physics.unregisterBVHMesh(foundryFloorMesh, false);
    physics.unregisterBVHMesh(yardFloorMesh, false);
    physics.unregisterBVHMesh(catwalkDeckMesh, false);
    physics.unregisterBVHMesh(brickMesh, false);
    physics.unregisterBVHMesh(corrugatedMesh, false);
    physics.unregisterBVHMesh(concreteMesh, false);

    for (let i = 0; i < orphanProxyMeshes.length; i++) {
      physics.unregisterBVHMesh(orphanProxyMeshes[i], true);
    }
    orphanProxyMeshes.length = 0;
    destructibleBvhById.clear();

    for (let i = 0; i < ownedGeometries.length; i++) {
      const g = ownedGeometries[i] as THREE.BufferGeometry & { disposeBoundsTree?: () => void };
      g.disposeBoundsTree?.();
      g.dispose();
    }
    ownedGeometries.length = 0;

    for (let i = 0; i < ownedMaterials.length; i++) {
      ownedMaterials[i].dispose();
    }
    ownedMaterials.length = 0;
    clearTrackedMaterials();
    clearTrackedArenaMaterials();

    for (let i = 0; i < ownedTextures.length; i++) {
      ownedTextures[i].dispose();
    }
    ownedTextures.length = 0;

    containersInst.dispose();
    barriersInst.dispose();
    stripeInst.dispose();
    drumsInst.dispose();
    cratesInst.dispose();
    lampHeadInst.dispose();
    glowFlameInst.dispose();
    steamSmokeInst.dispose();
    interactiveIndicatorsInst.dispose();
    group.removeFromParent();
    group.clear();
  };

  const setLightBudget = (maxWorldLights: number): void => {
    const allowed = isMobileS9 ? 0 : Math.max(0, Math.floor(maxWorldLights));
    for (let i = 0; i < arenaPointLights.length; i++) {
      const entry = arenaPointLights[i];
      const on = i < allowed;
      entry.light.visible = on;
      entry.light.intensity = on ? entry.baseIntensity : 0;
    }
    setChopperCabinLightBudget(chopper, allowed);
  };

  const getActiveLightCount = (): number => {
    let n = 0;
    for (let i = 0; i < arenaPointLights.length; i++) {
      if (arenaPointLights[i].light.visible) n++;
    }
    if (chopper.group.visible && chopper.cabinLight?.visible) n++;
    return n;
  };

  // Mark destructible & animated InstancedMeshes so CameraFrustumCuller never overwrites mutable slots
  drumsInst.userData.dynamicInstances = true;
  cratesInst.userData.dynamicInstances = true;
  lampHeadInst.userData.dynamicInstances = true;
  glowFlameInst.userData.dynamicInstances = true;
  interactiveIndicatorsInst.userData.dynamicInstances = true;
  steamSmokeInst.userData.dynamicInstances = true;

  return {
    id: 'sektor9',
    name: 'SEKTOR-9: INDUSTRIAL FACTORY',
    bounds,
    group,
    navMeshes,
    vaultLinks,
    minimapRects,
    minimapFeatures,
    destructibles,
    shootableLights,
    coverNodes,
    zones,
    terminals,
    transitGate,
    getZoneAt,
    cinematicPoints,
    playerSpawn,
    zombieSpawns,
    humanSpawns,
    watchtowerPerches,
    supplyPoints,
    bioDrivePoints,
    radioLogPoints,
    helipadCenter,
    chopper,
    beaconMeshes,
    getGroundHeight,
    update,
    updateVisuals,
    damageDestructible,
    shatterLight,
    dispose,
    setLightBudget,
    getActiveLightCount
  };
}
