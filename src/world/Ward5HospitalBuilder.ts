import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { detectMobileDevice } from '../config/thermalPresets';
import type { AssetLoader } from '../engine/AssetLoader';
import type { PhysicsWorld, StaticBoxCollider } from '../engine/PhysicsWorld';
import { clearTrackedMaterials, createCutawayStandardMaterial } from '../engine/TSLOcclusion';
import { clearTrackedArenaMaterials, createArenaPBRMaterial } from './ArenaMaterials';
import {
  buildBeveledSlabPart,
  buildBioCanisterGeometry,
  buildDetailedUH60Helicopter,
  buildDrainageGrateParts,
  buildFramedMilitaryCrateGeometry,
  buildHospitalGurneyGeometry,
  buildJerseyBarrierGeometry,
  buildParkingWheelStopPart,
  buildRubbleBermParts,
  buildSafetyBollardParts,
  buildThresholdPlateParts,
  buildWreckedAmbulanceGeometry,
  createClinicalCrtTexture,
  createShatteredGlassTexture,
  createVehicleMetalNormalTexture,
  dequantizeBufferGeometry,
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
const _sUpAxis = new THREE.Vector3(0, 1, 0);
const _sBeamDir = new THREE.Vector3();
const _sBeamMid = new THREE.Vector3();

function makeSlantedSunbeamPart(
  topX: number,
  topY: number,
  topZ: number,
  botX: number,
  botY: number,
  botZ: number,
  rTop: number,
  rBot: number,
  radialSegments = 18
): THREE.BufferGeometry {
  _sBeamDir.set(topX - botX, topY - botY, topZ - botZ);
  const len = Math.max(0.2, _sBeamDir.length());
  _sBeamDir.divideScalar(len);
  const g = new THREE.CylinderGeometry(rTop, rBot, len, radialSegments, 1, true);
  _sQuat.setFromUnitVectors(_sUpAxis, _sBeamDir);
  _sBeamMid.set((topX + botX) * 0.5, (topY + botY) * 0.5, (topZ + botZ) * 0.5);
  _sScale.set(1, 1, 1);
  _sMat.compose(_sBeamMid, _sQuat, _sScale);
  g.applyMatrix4(_sMat);
  return g;
}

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
    throw new Error('[Ward5HospitalBuilder] mergeGeometries returned null');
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

/**
 * World-scaled horizontal UVs for Ward 5 wainscot/hazard-stripe walls & columns:
 * keeps vertical `v ∈ [0,1]` aligned with dado rail + stripe + plaster height while
 * scaling horizontal `u = faceWidth / tileWidthM` so 0.95m columns & 22m walls match identically.
 */
function makeClinicalWallBox(
  w: number,
  h: number,
  d: number,
  x: number,
  y: number,
  z: number,
  tileWidthM = 6.0
): THREE.BufferGeometry {
  const g = new THREE.BoxGeometry(w, h, d);
  const uv = g.getAttribute('uv');
  if (uv && uv.count >= 24) {
    // BoxGeometry face order: +X (d), -X (d), +Y (w), -Y (w), +Z (w), -Z (w)
    const faceWidths = [d, d, w, w, w, w];
    for (let f = 0; f < 6; f++) {
      const su = Math.max(0.14, faceWidths[f] / tileWidthM);
      const base = f * 4;
      for (let v = 0; v < 4; v++) {
        uv.setX(base + v, uv.getX(base + v) * su);
      }
    }
    uv.needsUpdate = true;
  }
  _sMat.makeTranslation(x, y, z);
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
  thickness = 0.26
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

/**
 * Builds an exact sheared-prism sloped ramp slab along Z whose TOP surface runs linearly from
 * `(z0, y0)` to `(z1, y1)` with vertical end cuts flush at `z0` & `z1` (ZERO top-deck wedge overshoot!).
 */
function makeSlopedRampZ(
  z0: number,
  y0: number,
  z1: number,
  y1: number,
  centerX: number,
  widthX: number,
  thickness = 0.26
): THREE.BufferGeometry {
  const dz = z1 - z0;
  const dy = y1 - y0;
  const spanZ = Math.max(0.01, Math.abs(dz));
  const cosA = spanZ / Math.hypot(spanZ, dy);
  const tVert = thickness / Math.max(0.25, cosA);
  const g = new THREE.BoxGeometry(widthX, tVert, spanZ);
  const pos = g.getAttribute('position') as THREE.BufferAttribute;
  const minZ = Math.min(z0, z1);
  const yStart = z0 <= z1 ? y0 : y1;
  const yEnd = z0 <= z1 ? y1 : y0;
  for (let i = 0; i < pos.count; i++) {
    const lx = pos.getX(i);
    const ly = pos.getY(i);
    const lz = pos.getZ(i);
    const t = (lz + spanZ * 0.5) / spanZ;
    const topY = yStart + (yEnd - yStart) * t;
    pos.setXYZ(i, centerX + lx, ly > 0 ? topY : topY - tVert, minZ + t * spanZ);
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

function createClinicalWallTexture(): THREE.CanvasTexture {
  const W = 1024;
  const H = 512;
  const c = document.createElement('canvas');
  c.width = W;
  c.height = H;
  const ctx = c.getContext('2d')!;

  // Upper weathered stained institutional concrete plaster (#707672 base)
  ctx.fillStyle = '#707672';
  ctx.fillRect(0, 0, W, 256);

  let seed = 8821;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  // Multi-scale mottled damp concrete blotches & peeling paint patches (no flat stripes!)
  for (let i = 0; i < 65; i++) {
    const gx = rand() * W;
    const gy = rand() * 245;
    const gr = 28 + rand() * 88;
    const dark = rand() > 0.35;
    const alpha = 0.05 + rand() * 0.11;
    const g = ctx.createRadialGradient(gx, gy, 2, gx, gy, gr);
    g.addColorStop(0, dark ? `rgba(26, 30, 29, ${alpha.toFixed(3)})` : `rgba(148, 154, 149, ${(alpha * 0.7).toFixed(3)})`);
    g.addColorStop(1, 'rgba(30, 34, 33, 0)');
    ctx.fillStyle = g;
    ctx.fillRect(gx - gr, gy - gr, gr * 2, gr * 2);
  }

  // Soft architectural ceiling damp shadow & subtle vertical water run streaks
  const topShadow = ctx.createLinearGradient(0, 0, 0, 74);
  topShadow.addColorStop(0, 'rgba(14, 18, 18, 0.58)');
  topShadow.addColorStop(1, 'rgba(14, 18, 18, 0)');
  ctx.fillStyle = topShadow;
  ctx.fillRect(0, 0, W, 74);

  for (let i = 0; i < 48; i++) {
    const sx = rand() * W;
    const sy = rand() * 90;
    const sh = 60 + rand() * 170;
    const sw = 3 + rand() * 14;
    const sg = ctx.createLinearGradient(sx, sy, sx, sy + sh);
    sg.addColorStop(0, `rgba(22, 26, 25, ${(0.08 + rand() * 0.12).toFixed(2)})`);
    sg.addColorStop(1, 'rgba(22, 26, 25, 0)');
    ctx.fillStyle = sg;
    ctx.fillRect(sx, sy, sw, sh);
  }

  // Fine hairline concrete plaster cracks
  ctx.strokeStyle = 'rgba(22, 25, 24, 0.45)';
  ctx.lineWidth = 1.4;
  for (let i = 0; i < 18; i++) {
    let cx = rand() * W;
    let cy = rand() * 230;
    let ang = rand() * Math.PI * 2;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    for (let s = 0; s < 6; s++) {
      ang += (rand() - 0.5) * 0.85;
      cx += Math.cos(ang) * (10 + rand() * 16);
      cy += Math.sin(ang) * (10 + rand() * 16);
      ctx.lineTo(cx, cy);
    }
    ctx.stroke();
  }

  // Deep clinical bio-teal glazed ceramic lower wainscot tiles with per-tile tonal variation
  ctx.fillStyle = '#243a38';
  ctx.fillRect(0, 296, W, 216);
  const tw = 48;
  const th = 36;
  for (let ty = 296; ty < 488; ty += th) {
    for (let tx = 0; tx < W; tx += tw) {
      const jit = Math.floor((rand() - 0.5) * 14);
      ctx.fillStyle = `rgb(${40 + jit}, ${68 + jit}, ${64 + jit})`;
      ctx.fillRect(tx + 2, ty + 2, tw - 4, th - 4);
      if (rand() > 0.86) {
        ctx.fillStyle = 'rgba(26, 34, 33, 0.45)';
        ctx.fillRect(tx + 4, ty + 4, tw * 0.45, th * 0.5);
      }
    }
  }

  // Crisp weathered crimson / dark bumper / amber biohazard quarantine trim band
  ctx.fillStyle = '#92261f';
  ctx.fillRect(0, 252, W, 8);
  ctx.fillStyle = '#151a1c';
  ctx.fillRect(0, 260, W, 12);
  ctx.fillStyle = '#ba8520';
  ctx.fillRect(0, 272, W, 24);
  ctx.fillStyle = '#15181a';
  for (let x = -32; x < W + 32; x += 64) {
    ctx.beginPath();
    ctx.moveTo(x, 296);
    ctx.lineTo(x + 24, 296);
    ctx.lineTo(x + 44, 272);
    ctx.lineTo(x + 20, 272);
    ctx.closePath();
    ctx.fill();
  }

  // Subtle recessed panel joints
  ctx.strokeStyle = 'rgba(16, 22, 22, 0.34)';
  ctx.lineWidth = 2;
  for (let x = 0; x < W; x += 128) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, H);
    ctx.stroke();
  }

  // Dark rubberized floor baseboard + water-damage grime gradient
  const grime = ctx.createLinearGradient(0, 380, 0, 488);
  grime.addColorStop(0, 'rgba(12, 16, 16, 0)');
  grime.addColorStop(1, 'rgba(12, 16, 16, 0.64)');
  ctx.fillStyle = grime;
  ctx.fillRect(0, 380, W, 108);
  ctx.fillStyle = '#141c1c';
  ctx.fillRect(0, 484, W, 28);

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(1, 1);
  tex.anisotropy = 4;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createWard5SignTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#121a1d';
  ctx.fillRect(0, 0, 512, 128);
  ctx.strokeStyle = '#36d6b8';
  ctx.lineWidth = 7;
  ctx.strokeRect(5, 5, 502, 118);
  ctx.fillStyle = '#cc3228';
  ctx.fillRect(14, 14, 484, 24);
  ctx.fillStyle = '#f4f7f8';
  ctx.font = 'bold 15px monospace';
  ctx.textAlign = 'center';
  ctx.fillText('BIO-CONTAINMENT LOCKDOWN  //  PROTOCOL 5-DELTA', 256, 31);
  ctx.fillStyle = '#d8f6ef';
  ctx.font = 'bold 34px sans-serif';
  ctx.fillText('WARD 5 — POSITIVE STAGE 2', 256, 78);
  ctx.fillStyle = '#f2b830';
  ctx.font = 'bold 16px monospace';
  ctx.fillText('OBSERVATION WING  •  RESPIRATORY & EXPOSURE HAZARD', 256, 106);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createHazardStripeTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 64;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#d49e1f';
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

function createMedevacChopperTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 256;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#4e5c57';
  ctx.fillRect(0, 0, 512, 256);

  ctx.strokeStyle = 'rgba(20,26,24,0.45)';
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
  ctx.fillStyle = '#262e34';
  ctx.fillRect(356, 76, 82, 82);
  ctx.fillStyle = '#6d767c';
  ctx.fillRect(360, 80, 74, 74);
  ctx.fillStyle = '#a42822';
  ctx.fillRect(387, 90, 20, 54);
  ctx.fillRect(370, 107, 54, 20);

  ctx.fillStyle = 'rgba(240,220,130,0.88)';
  ctx.font = 'bold 24px monospace';
  ctx.fillText('MEDEVAC-05', 42, 130);
  ctx.fillStyle = 'rgba(220,235,230,0.72)';
  ctx.font = 'bold 14px monospace';
  ctx.fillText('WARD 5 AIRLIFT // QUARANTINE EVAC', 42, 152);
  ctx.fillStyle = '#36d6b8';
  ctx.fillRect(0, 212, 512, 10);

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createCryoMistTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d')!;
  const g = ctx.createRadialGradient(32, 32, 3, 32, 32, 31);
  g.addColorStop(0.0, 'rgba(175,212,218,0.42)');
  g.addColorStop(0.55, 'rgba(130,166,174,0.20)');
  g.addColorStop(1.0, 'rgba(80,104,112,0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Builds Field 1: Ward 5 Quarantine Hospital (110 m x 90 m, defaultNight: true).
 * - West Triage & Observation Bay (Player Spawn) with shattered safety glass & biohazard header signage.
 * - Central Glass Nurse Station Figure-8 Loop with tiled floors, waist-high triage dividers, and flickering lights.
 * - North Morgue & Quarantine Wing (Red Zone) with cold-storage cabinets, overturned surgical tables & red beacons.
 * - South Aegis Triage Barricade (Yellow Zone) with fortified jersey barriers, ambulance wrecks & 2 elevated mezzanine perches (y = 3.8 m).
 * - East Ambulance Courtyard Helipad (Extraction LZ) with green beacons & compact 4-DC merged UH-60 Black Hawk.
 * - Draw calls: 26 DC idle / 30 DC during extraction (<= 32 DC thermal invariant).
 */
export function buildWard5HospitalArena(
  assets: AssetLoader,
  physics: PhysicsWorld,
  useNodeMaterials = true
): ArenaData {
  const group = new THREE.Group();
  group.name = 'Ward5_QuarantineHospital';

  const bounds: ArenaBounds = {
    minX: -53.2,
    maxX: 53.2,
    minZ: -43.2,
    maxZ: 43.2
  };
  const helipadCenter = new THREE.Vector3(40, 0.35, 0);

  // 2 Elevated South Mezzanine Overlooks (y = 3.8m) connected to ground by walkable 24.1-deg sloped steel ramps!
  const MEZZ_Y = 3.8;
  const MEZZ_RAMP_RUN = 8.5;
  const MEZZ_HALF_X = 2.7; // 5.4m wide deck
  const MEZZ_HALF_Z = 2.3; // 4.6m deep deck
  const MEZZ_RAMP_HALF_W = 1.4; // 2.8m wide steel ramp
  const mezzanineSpecs: Array<{ x: number; z: number; rampAxis: 'west' | 'north' }> = [
    { x: -14, z: 33, rampAxis: 'west' }, // West ramp: x = -25.2 (y=0) -> x = -16.7 (y=3.8) along z = 33
    { x: 14, z: 33, rampAxis: 'north' }  // North ramp: z = 22.2 (y=0) -> z = 30.7 (y=3.8) along x = 14
  ];

  const SIDEWALK_Y = 0.12;
  const getGroundHeight = (x: number, z: number): number => {
    // Walkable South Mezzanine Overlooks (y = 3.8m) & sloped steel access ramps (y = 0 <-> 3.8m)
    for (let i = 0; i < mezzanineSpecs.length; i++) {
      const m = mezzanineSpecs[i];
      if (Math.abs(x - m.x) <= MEZZ_HALF_X + 0.04 && Math.abs(z - m.z) <= MEZZ_HALF_Z + 0.04) {
        return MEZZ_Y;
      }
      if (m.rampAxis === 'west') {
        if (Math.abs(z - m.z) <= MEZZ_RAMP_HALF_W + 0.04) {
          const topX = m.x - MEZZ_HALF_X;
          const footX = topX - MEZZ_RAMP_RUN;
          if (x >= footX && x <= topX) {
            return ((x - footX) / MEZZ_RAMP_RUN) * MEZZ_Y;
          }
        }
      } else {
        if (Math.abs(x - m.x) <= MEZZ_RAMP_HALF_W + 0.04) {
          const topZ = m.z - MEZZ_HALF_Z;
          const footZ = topZ - MEZZ_RAMP_RUN;
          if (z >= footZ && z <= topZ) {
            return ((z - footZ) / MEZZ_RAMP_RUN) * MEZZ_Y;
          }
        }
      }
    }
    // Raised concrete medevac helipad (20m x 20m centered at (40, 0), top at y = 0.35m) + West & South sloped access ramps
    if (Math.abs(x - 40) <= 10.1 && Math.abs(z) <= 10.1) {
      return 0.35;
    }
    if (x >= 28.4 && x < 30.0 && Math.abs(z) <= 2.45) {
      return ((x - 28.4) / 1.6) * 0.35;
    }
    if (z > 10.0 && z <= 11.6 && x >= 36.95 && x <= 43.05) {
      return ((11.6 - z) / 1.6) * 0.35;
    }

    // East Hospital Entrance raised concrete sidewalk & curb apron (x in [24.55..26.82], z in [-38..+38], y = 0.12m)
    if (x >= 24.52 && x <= 28.05 && Math.abs(z) <= 39.05) {
      const inDoorBayZ = Math.abs(z) <= 5.05 || (z >= -29.05 && z <= -17.95) || (z >= 17.95 && z <= 29.05);
      const inMainRampZ = Math.abs(z) <= 4.65;
      const inNorthBayRampZ = z >= -27.55 && z <= -19.45;
      const inSouthBayRampZ = z >= 19.45 && z <= 27.55;
      // Interior threshold transition bevel at the 3 East hospital exits (clears x=24.0 steel sill cleanly!)
      if (inDoorBayZ && x >= 24.52 && x < 24.92) {
        return 0.02 + ((x - 24.52) / 0.4) * (SIDEWALK_Y - 0.02);
      }
      if (x >= (inDoorBayZ ? 24.92 : 24.55) && x <= 26.82) {
        if (Math.abs(z) <= 38.0) return SIDEWALK_Y;
        if (z < -38.0 && z >= -39.0) return ((z + 39.0) / 1.0) * SIDEWALK_Y;
        if (z > 38.0 && z <= 39.0) return ((39.0 - z) / 1.0) * SIDEWALK_Y;
      }
      // East sloped wheelchair/gurney access ramps descending onto courtyard asphalt
      if (x > 26.82 && x <= 28.02 && (inMainRampZ || inNorthBayRampZ || inSouthBayRampZ)) {
        return ((28.02 - x) / 1.2) * SIDEWALK_Y;
      }
      // Beveled curb lip along non-ramp sidewalk face
      if (x > 26.82 && x <= 26.98 && Math.abs(z) <= 38.0) {
        return ((26.98 - x) / 0.16) * SIDEWALK_Y;
      }
    }

    // South Gate Lane flanking concrete curbs (z in [18.2..19.0] & [26.0..26.8], x in [42.2..51.8])
    if (x >= 42.2 && x <= 51.8 && ((z >= 18.2 && z <= 19.0) || (z >= 26.0 && z <= 26.8))) {
      return x >= 43.0 ? SIDEWALK_Y : ((x - 42.2) / 0.8) * SIDEWALK_Y;
    }

    // Courtyard Quarantine Checkpost concrete staging pads (NE (46.8,-28,yaw=-0.22) & SE (33.5,29,yaw=0.18))
    {
      const dx1 = x - 46.8;
      const dz1 = z + 28.0;
      const lx1 = dx1 * 0.9759 + dz1 * 0.2182;
      const lz1 = -dx1 * 0.2182 + dz1 * 0.9759;
      if (Math.abs(lx1) <= 2.02 && Math.abs(lz1) <= 1.42) return SIDEWALK_Y;
      const dx2 = x - 33.5;
      const dz2 = z - 29.0;
      const lx2 = dx2 * 0.9838 - dz2 * 0.1790;
      const lz2 = dx2 * 0.1790 + dz2 * 0.9838;
      if (Math.abs(lx2) <= 2.02 && Math.abs(lz2) <= 1.42) return SIDEWALK_Y;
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
  let disposed = false;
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
  const asphaltTex = assets.loadPBRSet('asphalt', 10, 14);
  const metalTex = assets.loadPBRSet('metal', 3, 2);
  const rustTex = assets.loadPBRSet('rust', 3, 2);
  const woodTex = assets.loadPBRSet('wood', 2, 2);
  const corrugatedTex = assets.loadPBRSet('corrugated', 4, 2);
  const tileClinicalTex = assets.loadPBRSet('tile_clinical', 20, 22);
  const steelPlateTex = assets.loadPBRSet('steel_plate', 3, 2);

  // Procedural hospital wall wainscot+hazard+plaster composite texture (owned & disposed cleanly)
  const clinicalWallTex = trackTex(createClinicalWallTexture());

  const clinicalFloorMat = trackMat(
    createArenaPBRMaterial({
      map: tileClinicalTex.diff,
      normalMap: tileClinicalTex.nor,
      normalScale: new THREE.Vector2(0.82, 0.82),
      armMap: tileClinicalTex.arm,
      aoMapIntensity: 0.78,
      roughness: 0.72,
      metalness: 0.04,
      color: 0xc4ced4,
      wetPuddles: false,
      useNodeMaterials
    })
  );
  clinicalFloorMat.envMapIntensity = 0.56;

  // Offline 5-bounce Cycles GI lightmap on interior clinical floor (uv1, +0 runtime draw calls).
  // Mobile runs 0 dynamic PointLights (matching Sector 7 & Sektor-9 for 3x faster fragment shader!) and leans smoothly on baked Cycles GI.
  const isMobileWard5 = detectMobileDevice();
  const WARD5_LM_INTENSITY_DAY = isMobileWard5 ? 0.64 : 0.48;
  const WARD5_LM_INTENSITY_NIGHT = isMobileWard5 ? 0.72 : 0.54;
  let ward5LightMapReady = false;
  let lastIsNight = false;
  const ward5GiUrl = assets.resolveUrl('assets/textures/lightmaps/ward5_gi_lm.webp');
  const ward5GiTex = trackTex(
    new THREE.TextureLoader().load(
      ward5GiUrl,
      (tex) => {
        if (disposed) {
          tex.dispose();
          return;
        }
        tex.flipY = true;
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.channel = 1;
        tex.wrapS = THREE.ClampToEdgeWrapping;
        tex.wrapT = THREE.ClampToEdgeWrapping;
        tex.needsUpdate = true;
        ward5LightMapReady = true;
        clinicalFloorMat.lightMap = tex;
        clinicalFloorMat.lightMapIntensity = lastIsNight ? WARD5_LM_INTENSITY_NIGHT : WARD5_LM_INTENSITY_DAY;
        clinicalFloorMat.needsUpdate = true;
      },
      undefined,
      () => {
        ward5LightMapReady = false;
        clinicalFloorMat.lightMap = null;
        clinicalFloorMat.lightMapIntensity = 0;
      }
    )
  );
  ward5GiTex.flipY = true;
  ward5GiTex.colorSpace = THREE.SRGBColorSpace;
  ward5GiTex.channel = 1;
  ward5GiTex.wrapS = THREE.ClampToEdgeWrapping;
  ward5GiTex.wrapT = THREE.ClampToEdgeWrapping;
  if (!ward5GiTex.image) {
    ward5GiTex.version = 0;
  }

  const courtyardAsphaltMat = trackMat(
    createArenaPBRMaterial({
      map: asphaltTex.diff,
      normalMap: asphaltTex.nor,
      armMap: asphaltTex.arm,
      aoMapIntensity: 0.74,
      roughness: 0.66,
      metalness: 0.12,
      color: 0xaab4be,
      wetPuddles: true,
      useNodeMaterials
    })
  );

  const clinicalWallCutawayMat = trackMat(
    createCutawayStandardMaterial(
      {
        map: clinicalWallTex,
        normalMap: asphaltTex.nor,
        normalScale: new THREE.Vector2(0.42, 0.42),
        roughnessMap: asphaltTex.arm,
        metalnessMap: asphaltTex.arm,
        aoMap: asphaltTex.arm,
        aoMapIntensity: 0.72,
        roughness: 0.80,
        metalness: 0.06,
        color: 0xd8dedb
      },
      useNodeMaterials
    )
  );

  const ceilingCutawayMat = trackMat(
    createCutawayStandardMaterial(
      {
        map: asphaltTex.diff,
        normalMap: asphaltTex.nor,
        normalScale: new THREE.Vector2(0.42, 0.42),
        roughnessMap: asphaltTex.arm,
        metalnessMap: asphaltTex.arm,
        aoMap: asphaltTex.arm,
        aoMapIntensity: 0.68,
        roughness: 0.88,
        metalness: 0.04,
        color: 0xaab2b8
      },
      useNodeMaterials
    )
  );

  const ceilingLightMat = trackMat(
    createCutawayStandardMaterial(
      {
        color: 0xd8eff4,
        emissive: 0x9edce6,
        emissiveIntensity: 1.25,
        roughness: 0.24,
        metalness: 0.06
      },
      useNodeMaterials
    )
  );

  const roofCutawayMat = trackMat(
    createCutawayStandardMaterial(
      {
        map: corrugatedTex.diff,
        normalMap: corrugatedTex.nor,
        roughnessMap: corrugatedTex.arm,
        metalnessMap: corrugatedTex.arm,
        aoMap: corrugatedTex.arm,
        aoMapIntensity: 0.7,
        roughness: 0.68,
        metalness: 0.36,
        color: 0xb2bec6
      },
      useNodeMaterials
    )
  );

  const concreteMat = trackMat(
    createArenaPBRMaterial({
      map: asphaltTex.diff,
      normalMap: asphaltTex.nor,
      armMap: asphaltTex.arm,
      aoMapIntensity: 0.72,
      roughness: 0.86,
      metalness: 0.04,
      color: 0xd4d9de,
      useNodeMaterials
    })
  );

  const clinicalSteelMat = trackMat(
    createArenaPBRMaterial({
      map: steelPlateTex.diff,
      normalMap: steelPlateTex.nor,
      armMap: steelPlateTex.arm,
      aoMapIntensity: 0.72,
      roughness: 0.46,
      metalness: 0.44,
      color: 0xd4dce4,
      useNodeMaterials
    })
  );

  const rustCanisterMat = trackMat(
    createArenaPBRMaterial({
      map: rustTex.diff,
      normalMap: rustTex.nor,
      armMap: rustTex.arm,
      aoMapIntensity: 0.65,
      roughness: 0.56,
      metalness: 0.44,
      color: 0xffffff,
      useNodeMaterials
    })
  );

  const medCrateMat = trackMat(
    createArenaPBRMaterial({
      map: woodTex.diff,
      normalMap: woodTex.nor,
      armMap: woodTex.arm,
      aoMapIntensity: 0.68,
      roughness: 0.82,
      metalness: 0.08,
      color: 0xaec2b8,
      useNodeMaterials
    })
  );

  const shatteredGlassTex = trackTex(createShatteredGlassTexture());
  const glassMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: shatteredGlassTex,
      color: 0xd4eaf0,
      emissive: 0x000000,
      emissiveIntensity: 0,
      roughness: 0.09,
      metalness: 0.25,
      envMapIntensity: 1.45,
      transparent: true,
      alphaTest: 0.06,
      opacity: 0.88,
      side: THREE.DoubleSide
    })
  );

  // =========================================================================
  // MINIMAP REGISTRATION HELPERS (legacy minimapRects + dynamic minimapFeatures)
  // =========================================================================
  const addMinimapRect = (rect: MinimapRect, label?: string) => {
    minimapRects.push(rect);
    const fillMap: Record<MinimapRect['kind'], string> = {
      zone_red: 'rgba(215, 52, 42, 0.17)',
      zone_yellow: 'rgba(232, 178, 48, 0.15)',
      helipad: 'rgba(46, 214, 108, 0.20)',
      railcar: '#5e463b',
      watchtower: '#d49d35',
      building: '#39474d',
      barrier: '#6d8088'
    };
    const strokeMap: Partial<Record<MinimapRect['kind'], string>> = {
      helipad: 'rgba(65, 240, 128, 0.72)'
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
      lineWidth: rect.kind === 'helipad' ? 1.3 : undefined,
      label,
      labelColor: rect.kind === 'helipad' ? 'rgba(240, 210, 78, 0.92)' : undefined
    });
  };

  // Highlight zones on radar
  addMinimapRect({ x: -4, z: -32, w: 54, h: 24, kind: 'zone_red' });
  addMinimapRect({ x: -2, z: 32, w: 52, h: 24, kind: 'zone_yellow' });
  addMinimapRect({ x: 40, z: 0, w: 22, h: 22, kind: 'helipad' }, 'H');
  minimapFeatures.push({
    type: 'rect',
    x: -2,
    z: 0,
    w: 10,
    h: 8,
    kind: 'corridor',
    fill: 'rgba(54, 214, 184, 0.14)',
    stroke: 'rgba(54, 214, 184, 0.55)',
    lineWidth: 1,
    label: 'HUB',
    labelColor: 'rgba(130, 242, 224, 0.85)'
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
  // 1. FLOORS: Interior Clinical Hospital Tiles (1 DC) + East Ambulance Courtyard (1 DC)
  // Butt cleanly at EXACT x = +24.0 with ZERO coplanar overlap (eliminates 43% FPP Z-fighting)!
  // Real-time shader wet puddles & concentric rain ripples run inside the floor PBR shaders (0 extra DC!).
  // =========================================================================
  const interiorFloorGeom = trackGeom(ensureUV1(new THREE.PlaneGeometry(79, 92, 16, 18)));
  interiorFloorGeom.rotateX(-Math.PI / 2);
  interiorFloorGeom.translate(-15.5, 0, 0); // Exact x ∈ [-55.0, +24.0]
  const interiorFloorMesh = new THREE.Mesh(interiorFloorGeom, clinicalFloorMat);
  interiorFloorMesh.receiveShadow = true;
  interiorFloorMesh.name = 'Ward5_ClinicalFloor';
  interiorFloorMesh.updateMatrixWorld(true);
  group.add(interiorFloorMesh);
  physics.registerBVHMesh(interiorFloorMesh);
  navMeshes.push(interiorFloorMesh);

  const courtyardGeom = trackGeom(ensureUV1(new THREE.PlaneGeometry(33, 92, 8, 18)));
  courtyardGeom.rotateX(-Math.PI / 2);
  courtyardGeom.translate(40.5, 0, 0); // Exact x ∈ [+24.0, +57.0]
  const courtyardMesh = new THREE.Mesh(courtyardGeom, courtyardAsphaltMat);
  courtyardMesh.receiveShadow = true;
  courtyardMesh.name = 'Ward5_CourtyardFloor';
  courtyardMesh.updateMatrixWorld(true);
  group.add(courtyardMesh);
  physics.registerBVHMesh(courtyardMesh);
  navMeshes.push(courtyardMesh);

  // Structural merge buckets
  const clinicalWallParts: THREE.BufferGeometry[] = [];
  const concreteParts: THREE.BufferGeometry[] = [];
  const ceilingParts: THREE.BufferGeometry[] = [];
  const ceilingLightParts: THREE.BufferGeometry[] = [];
  const roofParts: THREE.BufferGeometry[] = [];
  const steelParts: THREE.BufferGeometry[] = [];
  const glassParts: THREE.BufferGeometry[] = [];
  const monitorParts: THREE.BufferGeometry[] = [];

  // =========================================================================
  // 2. PERIMETER CONTAINMENT WALLS (110m x 90m; East wall split around Gate z = 22.5 ± 3.4m!)
  // =========================================================================
  const EAST_GATE_Z = 22.5;
  const perimWalls: Array<[number, number, number, number, number, number]> = [
    [110, 4.6, 1.2, 0, 2.3, -45],
    [110, 4.6, 1.2, 0, 2.3, 45],
    [1.2, 4.6, 90, -55, 2.3, 0],
    // East perimeter split cleanly around recessed East Ambulance Gate bay (z in [19.1, 25.9])
    [1.2, 4.6, 64.1, 55, 2.3, -12.95],
    [1.2, 4.6, 19.1, 55, 2.3, 35.45]
  ];
  for (const [w, h, d, x, y, z] of perimWalls) {
    concreteParts.push(makeWorldTiledBox(w, h, d, x, y, z, 6, 4, 3.6));
  }
  for (let px = -48; px <= 48; px += 16) {
    concreteParts.push(makeWorldTiledBox(1.1, 5.0, 1.6, px, 2.5, -44.6, 6, 4, 3.6));
    concreteParts.push(makeWorldTiledBox(1.1, 5.0, 1.6, px, 2.5, 44.6, 6, 4, 3.6));
  }
  // Precast concrete wall coping cap along courtyard perimeter (architectural silhouette break!)
  concreteParts.push(
    makeWorldTiledBox(110.4, 0.24, 1.56, 0, 4.72, -45, 6, 4, 4.2),
    makeWorldTiledBox(110.4, 0.24, 1.56, 0, 4.72, 45, 6, 4, 4.2),
    makeWorldTiledBox(1.56, 0.24, 90.4, -55, 4.72, 0, 6, 4, 4.2),
    makeWorldTiledBox(1.56, 0.24, 64.1, 55, 4.72, -12.95, 6, 4, 4.2),
    makeWorldTiledBox(1.56, 0.24, 19.1, 55, 4.72, 35.45, 6, 4, 4.2)
  );

  // =========================================================================
  // 3. ZONE A: WEST TRIAGE & OBSERVATION BAY (Player Spawn)
  // =========================================================================
  // Elevated 5.0m hospital atrium walls + 5.25m matte acoustic architectural concrete ceiling (ZERO corrugated moiré!)
  const westTriageWalls: Array<[number, number, number, number, number, number]> = [
    // North & South observation room walls span x=[-55, -30] flush into West perimeter wall & East bulkhead (no corner gaps!)
    [25.0, 5.0, 1.0, -42.5, 2.5, -18],
    [25.0, 5.0, 1.0, -42.5, 2.5, 18],
    // East shattered observation glass bulkhead along x = -30 with twin wide doorways & breached center bay
    [1.0, 5.0, 4.0, -30, 2.5, -16],
    [1.0, 1.15, 4.4, -30, 0.575, -5.6], // Low wall below shattered glass north window
    [1.0, 1.15, 4.4, -30, 0.575, 5.6],  // Low wall below shattered glass south window
    [1.0, 5.0, 4.0, -30, 2.5, 16]
  ];
  for (const [w, h, d, x, y, z] of westTriageWalls) {
    clinicalWallParts.push(makeClinicalWallBox(w, h, d, x, y, z));
    registerStaticCollider(
      { cx: x, cy: y, cz: z, hx: w / 2, hy: h / 2, hz: d / 2, isWaistHigh: h < 1.3 },
      h < 1.3 ? 'barrier' : 'building'
    );
  }
  // Architectural interior wall pilasters, stainless bumper crash-rails & doorway steel frames (0 extra DC!)
  for (const px of [-50, -42, -34]) {
    concreteParts.push(
      makePositionedBox(0.55, 5.0, 0.24, px, 2.5, -17.42),
      makePositionedBox(0.55, 5.0, 0.24, px, 2.5, 17.42)
    );
  }
  steelParts.push(
    // Stainless steel corridor crash-rails along West Triage north/south walls
    makePositionedBox(23.9, 0.14, 0.12, -42.45, 0.96, -17.44),
    makePositionedBox(23.9, 0.14, 0.12, -42.45, 0.96, 17.44),
    // West Triage doorway steel jambs & overhead lintel headers at x = -30 (north, center & south openings)
    makePositionedBox(1.14, 0.28, 6.4, -30, 4.2, -10.9),
    makePositionedBox(1.14, 0.28, 6.4, -30, 4.2, 10.9),
    makePositionedBox(1.14, 0.28, 7.0, -30, 4.2, 0),
    makePositionedBox(1.14, 4.2, 0.22, -30, 2.1, -13.9),
    makePositionedBox(1.14, 4.2, 0.22, -30, 2.1, -7.9),
    makePositionedBox(1.14, 4.2, 0.22, -30, 2.1, 7.9),
    makePositionedBox(1.14, 4.2, 0.22, -30, 2.1, 13.9)
  );
  // Shattered safety glass panes & full-height steel mullions framing the observation room windows
  glassParts.push(
    makePositionedBox(0.12, 1.6, 1.8, -30, 2.2, -6.4),
    makePositionedBox(0.12, 1.1, 1.2, -30, 1.85, -4.4),
    makePositionedBox(0.12, 1.5, 1.7, -30, 2.15, 6.4),
    makePositionedBox(0.12, 1.0, 1.3, -30, 1.8, 4.4)
  );
  steelParts.push(
    makePositionedBox(0.24, 5.05, 0.24, -30, 2.525, -3.5),
    makePositionedBox(0.24, 5.05, 0.24, -30, 2.525, 3.5),
    makePositionedBox(0.38, 0.36, 36.4, -30, 5.0, 0),
    // Vertical gantry brackets anchoring rooftop signage cleanly above raised 5.25m ceiling slab
    makePositionedBox(0.22, 0.42, 0.22, -30.15, 5.56, -2.5),
    makePositionedBox(0.22, 0.42, 0.22, -30.15, 5.56, 2.5)
  );
  registerStaticCollider({ cx: -30, cy: 2.525, cz: -3.5, hx: 0.18, hy: 2.525, hz: 0.18 });
  registerStaticCollider({ cx: -30, cy: 2.525, cz: 3.5, hx: 0.18, hy: 2.525, hz: 0.18 });
  // Matte acoustic concrete architectural ceiling slab over West Triage annex (y = 5.25m, cutaway, flush to x=-55!)
  ceilingParts.push(makePositionedBox(25.0, 0.36, 37, -42.5, 5.25, 0));

  // Exposed dark steel ceiling I-beams, overhead HVAC sheet-metal ductwork & conduit trays (0 extra DC!)
  for (const bx of [-50, -45, -40, -35, -30.5]) {
    steelParts.push(
      makePositionedBox(0.22, 0.34, 35.6, bx, 4.92, 0),
      makePositionedBox(0.42, 0.06, 35.6, bx, 4.74, 0)
    );
  }
  for (const bz of [-10.5, -4.1, 4.1, 10.5]) {
    steelParts.push(makePositionedBox(24.2, 0.22, 0.24, -42.5, 4.98, bz));
  }
  // Overhead rectangular HVAC ventilation ducts + parallel hospital oxygen/electrical conduit runs
  steelParts.push(
    makePositionedBox(24.0, 0.44, 0.78, -42.5, 4.54, -6.8),
    makePositionedBox(24.0, 0.44, 0.78, -42.5, 4.54, 6.8),
    makePositionedCylinder(0.08, 0.08, 24.0, 8, -42.5, 4.62, -5.8, 0, Math.PI / 2),
    makePositionedCylinder(0.08, 0.08, 24.0, 8, -42.5, 4.62, 5.8, 0, Math.PI / 2)
  );

  // Soft recessed fluorescent ceiling light panels (emissive strips, 0 extra lights!) guiding sightlines to Nurse Hub
  for (const lx of [-47.5, -42.5, -37.5, -32.6]) {
    for (const lz of [-2.05, 2.05]) {
      steelParts.push(makePositionedBox(2.9, 0.1, 0.56, lx, 5.06, lz));
      ceilingLightParts.push(makePositionedBox(2.7, 0.06, 0.42, lx, 5.035, lz));
    }
  }
  for (const lx of [-42.5, -35.0]) {
    for (const lz of [-13.0, 13.0]) {
      steelParts.push(makePositionedBox(2.8, 0.1, 0.56, lx, 5.06, lz));
      ceilingLightParts.push(makePositionedBox(2.6, 0.06, 0.42, lx, 5.035, lz));
    }
  }

  // Biohazard Parapet Gantry Sign mounted neatly above raised Observation Arch roofline (y = 5.575..6.825m; 1 DC, cutaway)
  const signTex = trackTex(createWard5SignTexture());
  const signMat = trackMat(
    createCutawayStandardMaterial(
      {
        map: signTex,
        emissive: 0x16443d,
        emissiveIntensity: 0.45,
        roughness: 0.48,
        metalness: 0.22
      },
      useNodeMaterials
    )
  );
  const signGeom = trackGeom(ensureUV1(new THREE.BoxGeometry(0.24, 1.25, 6.2)));
  const signMesh = new THREE.Mesh(signGeom, signMat);
  signMesh.position.set(-30.15, 6.2, 0);
  signMesh.name = 'Ward5_EntryGantrySign';
  group.add(signMesh);

  // =========================================================================
  // 4. ZONE B: CENTRAL GLASS NURSE STATION FIGURE-8 LOOP
  // =========================================================================
  // Central Nurse Station Hub at (-2, 0): waist-high counters on West & East sides (vaultable!)
  // plus 4 corner structural columns + shattered upper glass screens + glowing clinical monitors.
  const nurseCounters: Array<[number, number, number, number, number, number]> = [
    [0.85, 1.12, 6.4, -7, 0.56, 0], // West waist-high triage counter
    [0.85, 1.12, 6.4, 3, 0.56, 0],  // East waist-high triage counter
    [2.8, 1.12, 0.85, -5.2, 0.56, -4.0], // NW desk corner
    [2.8, 1.12, 0.85, 1.2, 0.56, -4.0],  // NE desk corner
    [2.8, 1.12, 0.85, -5.2, 0.56, 4.0],  // SW desk corner
    [2.8, 1.12, 0.85, 1.2, 0.56, 4.0]    // SE desk corner
  ];
  for (const [w, h, d, x, y, z] of nurseCounters) {
    concreteParts.push(makePositionedBox(w, h, d, x, y, z));
    registerStaticCollider({ cx: x, cy: y, cz: z, hx: w / 2, hy: h / 2, hz: d / 2, isWaistHigh: true }, 'barrier');
  }
  // Vault links across West & East nurse station counters for agile Infected!
  vaultLinks.push(
    { start: [-9.2, 0.1, 0], end: [-4.8, 0.1, 0], kind: 'vault', radius: 1.35 },
    { start: [0.8, 0.1, 0], end: [5.2, 0.1, 0], kind: 'vault', radius: 1.35 }
  );
  // Cover nodes around Central Nurse Station hub
  coverNodes.push(
    { position: new THREE.Vector3(-8.2, 0, -1.6), normal: new THREE.Vector3(-1, 0, 0), isWaistHigh: true },
    { position: new THREE.Vector3(-8.2, 0, 1.6), normal: new THREE.Vector3(-1, 0, 0), isWaistHigh: true },
    { position: new THREE.Vector3(4.2, 0, -1.6), normal: new THREE.Vector3(1, 0, 0), isWaistHigh: true },
    { position: new THREE.Vector3(4.2, 0, 1.6), normal: new THREE.Vector3(1, 0, 0), isWaistHigh: true },
    { position: new THREE.Vector3(-5.2, 0, -5.2), normal: new THREE.Vector3(0, 0, -1), isWaistHigh: true },
    { position: new THREE.Vector3(1.2, 0, 5.2), normal: new THREE.Vector3(0, 0, 1), isWaistHigh: true }
  );

  // Corner columns + overhead ring beam + shattered nurse-station glass panels + glowing medical monitors
  for (const [cx, cz] of [[-7, -4], [3, -4], [-7, 4], [3, 4]]) {
    clinicalWallParts.push(makeClinicalWallBox(0.95, 4.2, 0.95, cx, 2.1, cz));
    registerStaticCollider({ cx, cy: 2.1, cz, hx: 0.48, hy: 2.1, hz: 0.48 });
  }
  steelParts.push(
    makePositionedBox(10.6, 0.35, 0.35, -2, 4.05, -4),
    makePositionedBox(10.6, 0.35, 0.35, -2, 4.05, 4),
    makePositionedBox(0.35, 0.35, 8.4, -7, 4.05, 0),
    makePositionedBox(0.35, 0.35, 8.4, 3, 4.05, 0)
  );
  glassParts.push(
    makePositionedBox(0.06, 1.25, 2.1, -7, 2.05, -1.8),
    makePositionedBox(0.06, 0.95, 1.8, 3, 1.9, 1.9),
    makePositionedBox(2.0, 1.2, 0.06, -5.2, 2.0, -4.0),
    makePositionedBox(2.0, 1.2, 0.06, 1.2, 2.0, 4.0)
  );
  // Dark metal perimeter frames & vertical/horizontal mullions framing Nurse Station glass (0 extra DC!)
  steelParts.push(
    // West glass (-7, 2.05, -1.8)
    makePositionedBox(0.14, 0.07, 2.16, -7, 2.68, -1.8),
    makePositionedBox(0.14, 0.07, 2.16, -7, 1.42, -1.8),
    makePositionedBox(0.14, 1.28, 0.07, -7, 2.05, -2.84),
    makePositionedBox(0.14, 1.28, 0.07, -7, 2.05, -1.80),
    makePositionedBox(0.14, 1.28, 0.07, -7, 2.05, -0.76),
    // East glass (3, 1.9, 1.9)
    makePositionedBox(0.14, 0.07, 1.86, 3, 2.38, 1.9),
    makePositionedBox(0.14, 0.07, 1.86, 3, 1.42, 1.9),
    makePositionedBox(0.14, 0.98, 0.07, 3, 1.9, 1.0),
    makePositionedBox(0.14, 0.98, 0.07, 3, 1.9, 1.9),
    makePositionedBox(0.14, 0.98, 0.07, 3, 1.9, 2.8),
    // North glass (-5.2, 2.0, -4.0)
    makePositionedBox(2.06, 0.07, 0.14, -5.2, 2.60, -4.0),
    makePositionedBox(2.06, 0.07, 0.14, -5.2, 1.40, -4.0),
    makePositionedBox(0.07, 1.24, 0.14, -6.20, 2.0, -4.0),
    makePositionedBox(0.07, 1.24, 0.14, -5.20, 2.0, -4.0),
    makePositionedBox(0.07, 1.24, 0.14, -4.20, 2.0, -4.0),
    // South glass (1.2, 2.0, 4.0)
    makePositionedBox(2.06, 0.07, 0.14, 1.2, 2.60, 4.0),
    makePositionedBox(2.06, 0.07, 0.14, 1.2, 1.40, 4.0),
    makePositionedBox(0.07, 1.24, 0.14, 0.20, 2.0, 4.0),
    makePositionedBox(0.07, 1.24, 0.14, 1.20, 2.0, 4.0),
    makePositionedBox(0.07, 1.24, 0.14, 2.20, 2.0, 4.0)
  );
  monitorParts.push(
    makePositionedBox(0.14, 0.44, 0.84, -6.32, 1.46, -1.8),
    makePositionedBox(0.14, 0.44, 0.84, -6.32, 1.46, 1.8),
    makePositionedBox(0.14, 0.44, 0.84, 2.32, 1.46, 0),
    makePositionedBox(0.80, 0.42, 0.14, -5.2, 1.44, -3.32)
  );
  // Recessed dark steel CRT monitor hoods & stands around Nurse Station screens (0 extra DC!)
  for (const [mx, my, mz] of [[-6.3, 1.46, -1.8], [-6.3, 1.46, 1.8], [2.3, 1.46, 0]]) {
    steelParts.push(
      makePositionedBox(0.28, 0.08, 0.96, mx, my + 0.24, mz),
      makePositionedBox(0.28, 0.08, 0.96, mx, my - 0.24, mz),
      makePositionedBox(0.28, 0.56, 0.08, mx, my, mz - 0.46),
      makePositionedBox(0.28, 0.56, 0.08, mx, my, mz + 0.46),
      makePositionedBox(0.16, 0.24, 0.22, mx, my - 0.34, mz)
    );
  }
  steelParts.push(
    makePositionedBox(0.92, 0.08, 0.26, -5.2, 1.66, -3.3),
    makePositionedBox(0.92, 0.08, 0.26, -5.2, 1.22, -3.3),
    makePositionedBox(0.08, 0.52, 0.26, -5.62, 1.44, -3.3),
    makePositionedBox(0.08, 0.52, 0.26, -4.78, 1.44, -3.3),
    makePositionedBox(0.22, 0.24, 0.18, -5.2, 1.16, -3.3)
  );

  // Figure-8 Loop Structural Wing Columns & Triage Dividers (left & right loops around central hub)
  const loopPillars: Array<[number, number, number, number, number, number]> = [
    [1.6, 4.2, 1.6, -18, 2.1, -9],
    [1.6, 4.2, 1.6, -18, 2.1, 9],
    [1.6, 4.2, 1.6, 13, 2.1, -9],
    [1.6, 4.2, 1.6, 13, 2.1, 9],
    // Partial clinical room partition baffles creating figure-8 flanks with wide sightlines
    [6.5, 3.8, 0.9, -18, 1.9, 0],
    [5.5, 3.8, 0.9, 13, 1.9, 0]
  ];
  for (const [w, h, d, x, y, z] of loopPillars) {
    clinicalWallParts.push(makeClinicalWallBox(w, h, d, x, y, z));
    registerStaticCollider({ cx: x, cy: y, cz: z, hx: w / 2, hy: h / 2, hz: d / 2 }, 'building');
    coverNodes.push(
      { position: new THREE.Vector3(x, 0, z - d / 2 - 0.95), normal: new THREE.Vector3(0, 0, -1), isWaistHigh: false },
      { position: new THREE.Vector3(x, 0, z + d / 2 + 0.95), normal: new THREE.Vector3(0, 0, 1), isWaistHigh: false }
    );
  }

  // =========================================================================
  // 5. ZONE C: NORTH MORGUE & QUARANTINE WING (Red Zone — Infected Territory)
  // =========================================================================
  // Heavy bulkhead wall along z = -19 with 3 wide doorway breaches at x = -22, x = -2, x = +15
  const northBulkhead: Array<[number, number, number, number, number, number]> = [
    [12, 4.2, 1.0, -12, 2.1, -19],
    [11, 4.2, 1.0, 6.5, 2.1, -19],
    [6.0, 4.2, 1.0, 21.5, 2.1, -19],
    // Interior morgue cold-storage dividing walls
    [1.0, 4.2, 12, -16, 2.1, -38],
    [1.0, 4.2, 12, 8, 2.1, -38],
    [1.0, 4.2, 24, -32, 2.1, -32]
  ];
  for (const [w, h, d, x, y, z] of northBulkhead) {
    clinicalWallParts.push(makeClinicalWallBox(w, h, d, x, y, z));
    registerStaticCollider({ cx: x, cy: y, cz: z, hx: w / 2, hy: h / 2, hz: d / 2 }, 'building');
  }
  // Surface-mounted steel conduit runs & wall electrical breaker panels on North Corridor wall (0 extra DC!)
  steelParts.push(
    makePositionedBox(0.56, 0.72, 0.14, -10.4, 1.55, -19.55),
    makePositionedBox(0.32, 0.42, 0.12, -15.8, 1.48, -19.54),
    makePositionedCylinder(0.032, 0.032, 2.75, 8, -10.52, 2.85, -19.54),
    makePositionedCylinder(0.032, 0.032, 2.75, 8, -10.28, 2.85, -19.54),
    makePositionedCylinder(0.028, 0.028, 2.85, 8, -15.8, 2.85, -19.53),
    makePositionedCylinder(0.032, 0.032, 11.4, 8, -12.0, 3.62, -19.54, 0, Math.PI / 2),
    makePositionedCylinder(0.024, 0.024, 11.4, 8, -12.0, 3.48, -19.54, 0, Math.PI / 2)
  );
  // Stainless steel morgue cold-storage locker banks along North wall (z = -43.2)
  for (const mx of [-24, -4, 15]) {
    steelParts.push(makePositionedBox(8.2, 2.8, 1.2, mx, 1.4, -43.4));
    registerStaticCollider({ cx: mx, cy: 1.4, cz: -43.4, hx: 4.1, hy: 1.4, hz: 0.65 });
  }
  // North-West Medical Records Desk & Encrypted Registry Filing Bank at (-19.0, 0, -28.6)
  const glbMedDesk = assets.instantiatePropFromCache('assets/models/ward5_setpieces.glb', 'Ward5_MedRecordsDesk', {
    castShadow: true,
    receiveShadow: true
  });
  if (glbMedDesk) {
    glbMedDesk.position.set(-19.0, 0, -28.6);
    group.add(glbMedDesk);
  } else {
    concreteParts.push(makePositionedBox(1.75, 0.88, 0.84, -19.0, 0.44, -28.6));
    steelParts.push(
      makePositionedBox(1.82, 0.08, 0.90, -19.0, 0.92, -28.6),
      makePositionedBox(0.65, 1.55, 0.62, -20.3, 0.775, -28.6),
      // Recessed armored monitor bezel hood & keyboard tray on Medical Records desk
      makePositionedBox(0.56, 0.06, 0.22, -19.4, 1.32, -28.6),
      makePositionedBox(0.56, 0.05, 0.22, -19.4, 0.98, -28.6),
      makePositionedBox(0.06, 0.38, 0.22, -19.65, 1.15, -28.6),
      makePositionedBox(0.06, 0.38, 0.22, -19.15, 1.15, -28.6),
      makePositionedBox(0.52, 0.38, 0.08, -19.4, 1.15, -28.68),
      makePositionedBox(0.46, 0.03, 0.22, -18.85, 0.975, -28.52)
    );
    monitorParts.push(makePositionedBox(0.42, 0.28, 0.08, -19.4, 1.15, -28.58));
  }
  registerStaticCollider({ cx: -19.0, cy: 0.52, cz: -28.6, hx: 0.95, hy: 0.52, hz: 0.48 }, 'barrier');
  minimapFeatures.push({
    type: 'rect',
    x: -19.0,
    z: -28.6,
    w: 2.4,
    h: 1.4,
    fill: 'rgba(56, 189, 248, 0.18)',
    stroke: 'rgba(56, 189, 248, 0.78)',
    lineWidth: 1.1,
    label: 'INTEL',
    labelColor: '#bae6fd'
  });
  // North Morgue bulkhead steel doorway frames (x = -22, -2, +15) + overhead HVAC cryo ductwork (0 extra DC!)
  for (const [dx, dw] of [[-25, 14.0], [-2.5, 7.0], [15.25, 6.5]]) {
    steelParts.push(
      makePositionedBox(dw, 0.28, 1.16, dx, 4.06, -19),
      makePositionedBox(0.22, 4.2, 1.16, dx - dw * 0.5 + 0.11, 2.1, -19),
      makePositionedBox(0.22, 4.2, 1.16, dx + dw * 0.5 - 0.11, 2.1, -19)
    );
  }
  // Overhead stainless cryo-ventilation duct trunking running East-West along North Morgue ceiling
  steelParts.push(
    makePositionedBox(52.0, 0.42, 0.85, -4, 3.92, -31.5),
    makePositionedCylinder(0.09, 0.09, 52.0, 8, -4, 3.98, -30.5, 0, Math.PI / 2),
    makePositionedBox(52.0, 0.36, 0.72, -4, 3.96, -22.2)
  );
  // Cutaway matte concrete corridor ceiling slabs sealing North Morgue (zero 9m sky gap!),
  // Central Figure-8 Nurse Hub wing, and South Triage perimeter bays + recessed fluorescent strips!
  ceilingParts.push(
    // Complete North Morgue roof slab (x in [-32..+24], z in [-44..-19])
    makePositionedBox(56, 0.34, 25, -4, 4.38, -31.5),
    // Central Nurse Station / Figure-8 atrium coffered ceiling (x in [-30..+24], z in [-19..+19], y = 5.25m)
    makePositionedBox(54, 0.36, 38, -3, 5.25, 0),
    // South Triage perimeter ceiling bays (clear of mezzanine perches at z ~ +28..36 with 6.6m high bay!)
    makePositionedBox(56, 0.36, 26, -4, 6.65, 32)
  );
  // Recessed clinical fluorescent ceiling troffers across Morgue, Central Atrium & South Triage
  for (const lx of [-18, -4, 10]) {
    ceilingLightParts.push(
      makePositionedBox(3.4, 0.06, 0.42, lx, 4.18, -38.5),
      makePositionedBox(3.4, 0.06, 0.42, lx, 4.18, -29.5),
      makePositionedBox(3.4, 0.06, 0.42, lx, 4.18, -22.0),
      makePositionedBox(3.6, 0.06, 0.46, lx, 5.04, -10.5),
      makePositionedBox(3.6, 0.06, 0.46, lx, 5.04, 0.0),
      makePositionedBox(3.6, 0.06, 0.46, lx, 5.04, 10.5),
      makePositionedBox(3.6, 0.06, 0.46, lx, 6.44, 30.0)
    );
  }
  for (let tx = -28; tx <= 20; tx += 8) {
    steelParts.push(
      makePositionedBox(0.32, 0.42, 25, tx, 4.12, -31.5),
      makePositionedBox(0.34, 0.38, 38, tx, 4.98, 0)
    );
  }

  // =========================================================================
  // 6. ZONE D: SOUTH AEGIS TRIAGE BARRICADE (Yellow Zone + 2 Mezzanine Overlooks)
  // =========================================================================
  // Wall along z = +19 with 3 wide tactical checkpoint lanes at x = -21, x = -2, x = +15
  // Keep segments at 3.2m height so South Mezzanine snipers (eye height y = 5.3m) have clear commanding sightlines!
  const southBulkhead: Array<[number, number, number, number, number, number]> = [
    [11, 3.2, 1.0, -11.5, 1.6, 19],
    [11, 3.2, 1.0, 6.5, 1.6, 19],
    [6.0, 3.2, 1.0, 21.5, 1.6, 19],
    [1.0, 4.2, 24, -32, 2.1, 32]
  ];
  for (const [w, h, d, x, y, z] of southBulkhead) {
    clinicalWallParts.push(makeClinicalWallBox(w, h, d, x, y, z));
    registerStaticCollider({ cx: x, cy: y, cz: z, hx: w / 2, hy: h / 2, hz: d / 2 }, 'building');
  }
  // Pilasters & stainless crash-rails along South Triage bulkhead (0 extra DC!)
  for (const px of [-16.5, -6.5, 1.5, 11.5, 19.0]) {
    concreteParts.push(makePositionedBox(0.45, 3.26, 1.22, px, 1.63, 19));
  }

  // 2 Elevated Mezzanine Security Overlooks (y = 3.8m) with walkable 24.1-deg sloped steel access ramps!
  const watchtowerPerches: THREE.Vector3[] = [];
  const mezzanineRampProxyParts: THREE.BufferGeometry[] = [];
  for (const m of mezzanineSpecs) {
    const mx = m.x;
    const mz = m.z;
    watchtowerPerches.push(new THREE.Vector3(mx, MEZZ_Y, mz));

    // Base pad + 4 full-height steel support columns + elevated concrete mezzanine deck (top y = 3.8m)
    concreteParts.push(makePositionedBox(5.6, 0.35, 4.8, mx, 0.175, mz));
    for (const [ox, oz] of [[-2.35, -2.0], [2.35, -2.0], [-2.35, 2.0], [2.35, 2.0]]) {
      steelParts.push(makePositionedBox(0.32, 6.35, 0.32, mx + ox, 3.175, mz + oz));
    }
    concreteParts.push(makePositionedBox(5.4, 0.3, 4.6, mx, MEZZ_Y - 0.15, mz));
    roofParts.push(makePositionedBox(5.8, 0.22, 5.0, mx, 6.35, mz));

    if (m.rampAxis === 'west') {
      // Mezzanine 1: West ramp (-X) from x = -25.2 (y=0) -> x = -16.7 (y=3.8) along z = 33
      const topX = mx - MEZZ_HALF_X;
      const footX = topX - MEZZ_RAMP_RUN;

      // Solid North, South, East parapets; West parapet open 2.8m wide for ramp access!
      steelParts.push(
        makePositionedBox(5.4, 0.98, 0.22, mx, MEZZ_Y + 0.49, mz - 2.18),
        makePositionedBox(5.4, 0.98, 0.22, mx, MEZZ_Y + 0.49, mz + 2.18),
        makePositionedBox(0.22, 0.98, 4.6, mx + 2.58, MEZZ_Y + 0.49, mz),
        makePositionedBox(0.22, 0.98, 0.88, mx - 2.58, MEZZ_Y + 0.49, mz - 1.84),
        makePositionedBox(0.22, 0.98, 0.88, mx - 2.58, MEZZ_Y + 0.49, mz + 1.84),
        // Structural lower bay struts under deck
        makePositionedBox(4.7, 0.2, 0.2, mx, 1.85, mz - 2.0),
        makePositionedBox(4.7, 0.2, 0.2, mx, 1.85, mz + 2.0),
        makePositionedBox(0.2, 0.2, 4.0, mx + 2.35, 1.85, mz)
      );

      // Sloped steel ramp deck (exact flush sheared prism + steel deck transition plate = ZERO lip overshoot!)
      steelParts.push(
        makeSlopedRampX(footX, 0, topX, MEZZ_Y, mz, MEZZ_RAMP_HALF_W * 2, 0.22),
        makePositionedBox(0.24, 0.016, MEZZ_RAMP_HALF_W * 2, topX + 0.1, MEZZ_Y - 0.005, mz)
      );
      mezzanineRampProxyParts.push(
        makeSlopedRampX(footX, 0, topX, MEZZ_Y, mz, MEZZ_RAMP_HALF_W * 2 + 0.08, 0.26),
        makePositionedBox(0.32, 0.08, MEZZ_RAMP_HALF_W * 2 + 0.08, topX + 0.12, MEZZ_Y - 0.04, mz)
      );

      // Trestle support posts under ramp
      for (const frac of [0.38, 0.72]) {
        const lx = footX + MEZZ_RAMP_RUN * frac;
        const ly = MEZZ_Y * frac;
        steelParts.push(
          makePositionedBox(0.2, ly, 0.2, lx, ly * 0.5, mz - 1.32),
          makePositionedBox(0.2, ly, 0.2, lx, ly * 0.5, mz + 1.32),
          makePositionedBox(0.18, 0.18, 2.66, lx, ly - 0.3, mz)
        );
        const trestleH = Math.max(0.3, ly - 0.35);
        registerStaticCollider({ cx: lx, cy: trestleH * 0.5, cz: mz - 1.32, hx: 0.16, hy: trestleH * 0.5, hz: 0.16 });
        registerStaticCollider({ cx: lx, cy: trestleH * 0.5, cz: mz + 1.32, hx: 0.16, hy: trestleH * 0.5, hz: 0.16 });
      }

      // Sloped steel handrails & stepped waist-high vaultable ramp guardrails
      const MEZZ_RAIL_STEPS = 8;
      for (const side of [-1, 1]) {
        const railZ = mz + side * (MEZZ_RAMP_HALF_W + 0.06);
        const colZ = mz + side * (MEZZ_RAMP_HALF_W + 0.1);
        steelParts.push(
          makeSlopedRampX(footX, 0.14, topX, MEZZ_Y + 0.14, railZ, 0.12, 0.28),
          makeSlopedRampX(footX, 0.54, topX, MEZZ_Y + 0.54, railZ, 0.07, 0.07),
          makeSlopedRampX(footX, 0.98, topX, MEZZ_Y + 0.98, railZ, 0.09, 0.09)
        );
        for (let s = 0; s <= 4; s++) {
          const frac = s / 4;
          const px = footX + MEZZ_RAMP_RUN * frac;
          const py = MEZZ_Y * frac;
          steelParts.push(makePositionedBox(0.09, 1.0, 0.09, px, py + 0.5, railZ));
        }

        for (let s = 0; s < MEZZ_RAIL_STEPS; s++) {
          const f0 = s / MEZZ_RAIL_STEPS;
          const f1 = (s + 1) / MEZZ_RAIL_STEPS;
          const sx0 = footX + MEZZ_RAMP_RUN * f0;
          const sx1 = footX + MEZZ_RAMP_RUN * f1;
          const segCx = (sx0 + sx1) * 0.5;
          const segHx = Math.abs(sx1 - sx0) * 0.5 + 0.04;
          const yLow = MEZZ_Y * f0;
          const yMid = MEZZ_Y * ((f0 + f1) * 0.5);
          const railBottom = Math.max(0, yLow - 0.05);
          const railTop = yMid + 1.0;
          registerStaticCollider({
            cx: segCx,
            cy: (railBottom + railTop) * 0.5,
            cz: colZ,
            hx: segHx,
            hy: (railTop - railBottom) * 0.5,
            hz: 0.16,
            isWaistHigh: true
          });
          if (yLow > 0.65) {
            const skirtTop = yLow - 0.35;
            registerStaticCollider({
              cx: segCx,
              cy: skirtTop * 0.5,
              cz: colZ,
              hx: segHx,
              hy: skirtTop * 0.5,
              hz: 0.16
            });
          }
        }
        // Under-deck overlap seal (top at 3.10m -> below 3.80m mezzanine deck, zero snagging!)
        registerStaticCollider({
          cx: topX + 0.45,
          cy: 1.55,
          cz: colZ,
          hx: 0.45,
          hy: 1.55,
          hz: 0.16
        });
        mezzanineRampProxyParts.push(
          makeSlopedRampX(footX, 0.9, topX, MEZZ_Y + 0.9, mz + side * (MEZZ_RAMP_HALF_W + 0.08), 0.18, 1.1)
        );
      }

      // Inset under-deck base collider (top at 3.10m -> 0.70m below 3.80m deck; inset 0.85m from West ramp top!)
      registerStaticCollider({ cx: mx + 0.45, cy: 1.55, cz: mz, hx: 2.3, hy: 1.55, hz: 2.35 });
      registerStaticCollider({ cx: mx - 2.32, cy: 1.55, cz: mz - 1.95, hx: 0.42, hy: 1.55, hz: 0.42 });
      registerStaticCollider({ cx: mx - 2.32, cy: 1.55, cz: mz + 1.95, hx: 0.42, hy: 1.55, hz: 0.42 });

      // Upper deck parapet colliders (active at y >= 3.8m, waist-high so players can jump/vault over railings cleanly!)
      registerStaticCollider({ cx: mx, cy: MEZZ_Y + 0.5, cz: mz - 2.22, hx: 2.75, hy: 0.5, hz: 0.16, isWaistHigh: true });
      registerStaticCollider({ cx: mx, cy: MEZZ_Y + 0.5, cz: mz + 2.22, hx: 2.75, hy: 0.5, hz: 0.16, isWaistHigh: true });
      registerStaticCollider({ cx: mx + 2.62, cy: MEZZ_Y + 0.5, cz: mz, hx: 0.16, hy: 0.5, hz: 2.35, isWaistHigh: true });
      registerStaticCollider({ cx: mx - 2.62, cy: MEZZ_Y + 0.5, cz: mz - 1.84, hx: 0.16, hy: 0.5, hz: 0.48, isWaistHigh: true });
      registerStaticCollider({ cx: mx - 2.62, cy: MEZZ_Y + 0.5, cz: mz + 1.84, hx: 0.16, hy: 0.5, hz: 0.48, isWaistHigh: true });

      mezzanineRampProxyParts.push(
        makePositionedBox(5.4, 0.9, 0.22, mx, MEZZ_Y + 0.45, mz - 2.18),
        makePositionedBox(5.4, 0.9, 0.22, mx, MEZZ_Y + 0.45, mz + 2.18),
        makePositionedBox(0.22, 0.9, 4.6, mx + 2.58, MEZZ_Y + 0.45, mz)
      );

      addMinimapRect({ x: mx, z: mz, w: 5.5, h: 4.7, kind: 'watchtower' });
      minimapFeatures.push({
        type: 'line',
        x0: footX,
        z0: mz,
        x1: topX,
        z1: mz,
        stroke: 'rgba(242, 198, 92, 0.92)',
        lineWidth: 2.3,
        dashed: true
      });
    } else {
      // Mezzanine 2: North ramp (-Z) from z = 22.2 (y=0) -> z = 30.7 (y=3.8) along x = 14
      const topZ = mz - MEZZ_HALF_Z;
      const footZ = topZ - MEZZ_RAMP_RUN;

      // Solid South, West, East parapets; North parapet open 2.8m wide for ramp access!
      steelParts.push(
        makePositionedBox(5.4, 0.98, 0.22, mx, MEZZ_Y + 0.49, mz + 2.18),
        makePositionedBox(0.22, 0.98, 4.6, mx - 2.58, MEZZ_Y + 0.49, mz),
        makePositionedBox(0.22, 0.98, 4.6, mx + 2.58, MEZZ_Y + 0.49, mz),
        makePositionedBox(1.25, 0.98, 0.22, mx - 2.08, MEZZ_Y + 0.49, mz - 2.18),
        makePositionedBox(1.25, 0.98, 0.22, mx + 2.08, MEZZ_Y + 0.49, mz - 2.18),
        // Structural lower bay struts under deck
        makePositionedBox(4.7, 0.2, 0.2, mx, 1.85, mz + 2.0),
        makePositionedBox(0.2, 0.2, 4.0, mx - 2.35, 1.85, mz),
        makePositionedBox(0.2, 0.2, 4.0, mx + 2.35, 1.85, mz)
      );

      // Sloped steel ramp deck (exact flush sheared prism + steel deck transition plate = ZERO lip overshoot!)
      steelParts.push(
        makeSlopedRampZ(footZ, 0, topZ, MEZZ_Y, mx, MEZZ_RAMP_HALF_W * 2, 0.22),
        makePositionedBox(MEZZ_RAMP_HALF_W * 2, 0.016, 0.24, mx, MEZZ_Y - 0.005, topZ + 0.1)
      );
      mezzanineRampProxyParts.push(
        makeSlopedRampZ(footZ, 0, topZ, MEZZ_Y, mx, MEZZ_RAMP_HALF_W * 2 + 0.08, 0.26),
        makePositionedBox(MEZZ_RAMP_HALF_W * 2 + 0.08, 0.08, 0.32, mx, MEZZ_Y - 0.04, topZ + 0.12)
      );

      // Trestle support posts under ramp
      for (const frac of [0.38, 0.72]) {
        const lz = footZ + MEZZ_RAMP_RUN * frac;
        const ly = MEZZ_Y * frac;
        steelParts.push(
          makePositionedBox(0.2, ly, 0.2, mx - 1.32, ly * 0.5, lz),
          makePositionedBox(0.2, ly, 0.2, mx + 1.32, ly * 0.5, lz),
          makePositionedBox(2.66, 0.18, 0.18, mx, ly - 0.3, lz)
        );
        const trestleH = Math.max(0.3, ly - 0.35);
        registerStaticCollider({ cx: mx - 1.32, cy: trestleH * 0.5, cz: lz, hx: 0.16, hy: trestleH * 0.5, hz: 0.16 });
        registerStaticCollider({ cx: mx + 1.32, cy: trestleH * 0.5, cz: lz, hx: 0.16, hy: trestleH * 0.5, hz: 0.16 });
      }

      // Sloped steel handrails & stepped waist-high vaultable ramp guardrails
      const MEZZ_RAIL_STEPS = 8;
      for (const side of [-1, 1]) {
        const railX = mx + side * (MEZZ_RAMP_HALF_W + 0.06);
        const colX = mx + side * (MEZZ_RAMP_HALF_W + 0.1);
        steelParts.push(
          makeSlopedRampZ(footZ, 0.14, topZ, MEZZ_Y + 0.14, railX, 0.12, 0.28),
          makeSlopedRampZ(footZ, 0.54, topZ, MEZZ_Y + 0.54, railX, 0.07, 0.07),
          makeSlopedRampZ(footZ, 0.98, topZ, MEZZ_Y + 0.98, railX, 0.09, 0.09)
        );
        for (let s = 0; s <= 4; s++) {
          const frac = s / 4;
          const pz = footZ + MEZZ_RAMP_RUN * frac;
          const py = MEZZ_Y * frac;
          steelParts.push(makePositionedBox(0.09, 1.0, 0.09, railX, py + 0.5, pz));
        }

        for (let s = 0; s < MEZZ_RAIL_STEPS; s++) {
          const f0 = s / MEZZ_RAIL_STEPS;
          const f1 = (s + 1) / MEZZ_RAIL_STEPS;
          const sz0 = footZ + MEZZ_RAMP_RUN * f0;
          const sz1 = footZ + MEZZ_RAMP_RUN * f1;
          const segCz = (sz0 + sz1) * 0.5;
          const segHz = Math.abs(sz1 - sz0) * 0.5 + 0.04;
          const yLow = MEZZ_Y * f0;
          const yMid = MEZZ_Y * ((f0 + f1) * 0.5);
          const railBottom = Math.max(0, yLow - 0.05);
          const railTop = yMid + 1.0;
          registerStaticCollider({
            cx: colX,
            cy: (railBottom + railTop) * 0.5,
            cz: segCz,
            hx: 0.16,
            hy: (railTop - railBottom) * 0.5,
            hz: segHz,
            isWaistHigh: true
          });
          if (yLow > 0.65) {
            const skirtTop = yLow - 0.35;
            registerStaticCollider({
              cx: colX,
              cy: skirtTop * 0.5,
              cz: segCz,
              hx: 0.16,
              hy: skirtTop * 0.5,
              hz: segHz
            });
          }
        }
        // Under-deck overlap seal (top at 3.10m -> below 3.80m mezzanine deck, zero snagging!)
        registerStaticCollider({
          cx: colX,
          cy: 1.55,
          cz: topZ + 0.45,
          hx: 0.16,
          hy: 1.55,
          hz: 0.45
        });
        mezzanineRampProxyParts.push(
          makeSlopedRampZ(footZ, 0.9, topZ, MEZZ_Y + 0.9, mx + side * (MEZZ_RAMP_HALF_W + 0.08), 0.18, 1.1)
        );
      }

      // Inset under-deck base collider (top at 3.10m -> 0.70m below 3.80m deck; inset 0.85m from North ramp top!)
      registerStaticCollider({ cx: mx, cy: 1.55, cz: mz + 0.45, hx: 2.75, hy: 1.55, hz: 1.9 });
      registerStaticCollider({ cx: mx - 2.32, cy: 1.55, cz: mz - 1.95, hx: 0.44, hy: 1.55, hz: 0.42 });
      registerStaticCollider({ cx: mx + 2.32, cy: 1.55, cz: mz - 1.95, hx: 0.44, hy: 1.55, hz: 0.42 });

      // Upper deck parapet colliders (active at y >= 3.8m, waist-high so players can jump/vault over railings cleanly!)
      registerStaticCollider({ cx: mx, cy: MEZZ_Y + 0.5, cz: mz + 2.22, hx: 2.75, hy: 0.5, hz: 0.16, isWaistHigh: true });
      registerStaticCollider({ cx: mx - 2.62, cy: MEZZ_Y + 0.5, cz: mz, hx: 0.16, hy: 0.5, hz: 2.35, isWaistHigh: true });
      registerStaticCollider({ cx: mx + 2.62, cy: MEZZ_Y + 0.5, cz: mz, hx: 0.16, hy: 0.5, hz: 2.35, isWaistHigh: true });
      registerStaticCollider({ cx: mx - 2.08, cy: MEZZ_Y + 0.5, cz: mz - 2.22, hx: 0.65, hy: 0.5, hz: 0.16, isWaistHigh: true });
      registerStaticCollider({ cx: mx + 2.08, cy: MEZZ_Y + 0.5, cz: mz - 2.22, hx: 0.65, hy: 0.5, hz: 0.16, isWaistHigh: true });

      mezzanineRampProxyParts.push(
        makePositionedBox(5.4, 0.9, 0.22, mx, MEZZ_Y + 0.45, mz + 2.18),
        makePositionedBox(0.22, 0.9, 4.6, mx - 2.58, MEZZ_Y + 0.45, mz),
        makePositionedBox(0.22, 0.9, 4.6, mx + 2.58, MEZZ_Y + 0.45, mz)
      );

      addMinimapRect({ x: mx, z: mz, w: 5.5, h: 4.7, kind: 'watchtower' });
      minimapFeatures.push({
        type: 'line',
        x0: mx,
        z0: footZ,
        x1: mx,
        z1: topZ,
        stroke: 'rgba(242, 198, 92, 0.92)',
        lineWidth: 2.3,
        dashed: true
      });
    }

    // Elevated sniper cover node on top of mezzanine deck
    coverNodes.push({
      position: new THREE.Vector3(mx, MEZZ_Y, mz - 1.15),
      normal: new THREE.Vector3(0, 0, -1),
      isWaistHigh: true
    });
  }

  // Register unified 0-DC BVH & NavMesh proxy for both Mezzanine steel ramps & deck parapets!
  const mezzanineRampProxy = new THREE.Mesh(
    mergeAndDispose(mezzanineRampProxyParts, { ensureUv1: false, nonIndexed: true })
  );
  mezzanineRampProxy.name = 'Ward5_MezzanineRampProxy';
  mezzanineRampProxy.updateMatrixWorld(true);
  physics.registerBVHMesh(mezzanineRampProxy);
  navMeshes.push(mezzanineRampProxy);
  orphanProxyMeshes.push(mezzanineRampProxy);

  // =========================================================================
  // 7. ZONE E: EAST HOSPITAL FACADE & AMBULANCE COURTYARD HELIPAD (Extraction LZ)
  // =========================================================================
  // East exterior facade at x = +24 with 3 wide ambulance bay exits (z in [-29,-18], [-5,5], [18,29])
  const eastFacade: Array<[number, number, number, number, number, number]> = [
    [1.1, 4.4, 15, 24, 2.2, -36.5],
    [1.1, 4.4, 13, 24, 2.2, -11.5],
    [1.1, 4.4, 13, 24, 2.2, 11.5],
    [1.1, 4.4, 15, 24, 2.2, 36.5]
  ];
  for (const [w, h, d, x, y, z] of eastFacade) {
    clinicalWallParts.push(makeClinicalWallBox(w, h, d, x, y, z));
    registerStaticCollider({ cx: x, cy: y, cz: z, hx: w / 2, hy: h / 2, hz: d / 2 }, 'building');
  }
  // Beveled steel doorway threshold sills (bridging x=24.0 interior/courtyard seam cleanly!), steel doorframes & facade pilasters (0 extra DC!)
  for (const [cz, span] of [[-23.5, 11.0], [0, 10.0], [23.5, 11.0]]) {
    steelParts.push(
      // Stepped beveled steel threshold sill plate centered over x = 24.0 seam (ends at x = 24.52 before sidewalk ramp)
      makePositionedBox(1.04, 0.018, span, 24.0, 0.009, cz),
      makePositionedBox(0.74, 0.024, span - 0.16, 24.0, 0.012, cz),
      // Heavy steel ambulance bay doorway jambs & overhead steel lintel header
      makePositionedBox(1.24, 4.42, 0.24, 24.0, 2.21, cz - span * 0.5 + 0.12),
      makePositionedBox(1.24, 4.42, 0.24, 24.0, 2.21, cz + span * 0.5 - 0.12),
      makePositionedBox(1.26, 0.34, span, 24.0, 4.24, cz)
    );
  }
  for (const pz of [-36.5, -11.5, 11.5, 36.5]) {
    concreteParts.push(makePositionedBox(1.38, 4.5, 0.65, 24.0, 2.25, pz));
  }
  // Ambulance canopy roof extending slightly over main East exit (matte architectural concrete slab)
  ceilingParts.push(makePositionedBox(7.5, 0.3, 14, 27.8, 4.35, 0));
  steelParts.push(
    makePositionedBox(0.35, 4.35, 0.35, 31.2, 2.175, -6.5),
    makePositionedBox(0.35, 4.35, 0.35, 31.2, 2.175, 6.5)
  );
  // Concrete footing collars + colliders for the 2 East ambulance canopy columns (resting on y = 0.35m helipad edge)
  for (const cz of [-6.5, 6.5]) {
    concreteParts.push(buildBeveledSlabPart(0.68, 0.22, 0.68, 31.2, 0.46, cz, 0.03, 0, 0.45));
    registerStaticCollider({ cx: 31.2, cy: 2.35, cz, hx: 0.34, hy: 2.0, hz: 0.34 });
  }

  // Raised concrete Medevac Helipad (20m x 20m centered at (40, 0), top y = 0.35m) + West & South sloped access ramps (0 extra DC!)
  concreteParts.push(
    makePositionedBox(20, 0.35, 20, helipadCenter.x, 0.175, helipadCenter.z),
    // West gurney/personnel ramp (x: 28.4 -> 30.0, z in [-2.4..+2.4], clears canister at (30,3))
    makeSlopedRampX(28.4, 0, 30.0, 0.35, 0, 4.8, 0.18),
    // South helipad approach ramp (z: 11.6 -> 10.0, x in [37..43])
    makeSlopedRampZ(10.0, 0.35, 11.6, 0, 40.0, 6.0, 0.18)
  );

  // =========================================================================
  // 7b. EAST COURTYARD SCULPTED TERRAIN RELIEF (0 EXTRA DC — merged into concreteParts & steelParts!)
  // =========================================================================
  // 1. Raised concrete hospital entrance sidewalk & beveled curb apron (x in [24.55..26.82], z in [-38..+38], h = 0.12m)
  // Solid wall sections: full width x in [24.55..26.82] (2.27m wide)
  const sidewalkSolidSegments: Array<[number, number]> = [
    [-38.0, -29.0],
    [-18.0, -5.0],
    [5.0, 18.0],
    [29.0, 38.0]
  ];
  for (const [z0, z1] of sidewalkSolidSegments) {
    const segLen = z1 - z0;
    const segCz = (z0 + z1) * 0.5;
    concreteParts.push(
      buildBeveledSlabPart(2.27, SIDEWALK_Y + 0.02, segLen, 25.685, SIDEWALK_Y * 0.5 - 0.01, segCz, 0.022, 0, 0.32),
      // Sloped beveled concrete curb lip along East edge (x: 26.82 -> 26.98)
      makeSlopedRampX(26.82, SIDEWALK_Y, 26.98, 0, segCz, segLen, 0.12)
    );
  }
  // Doorway sidewalk deck sections (x in [24.92..26.82], plus smooth interior transition bevel x in [24.52..24.92])
  const sidewalkDoorSegments: Array<[number, number]> = [
    [-29.0, -18.0],
    [-5.0, 5.0],
    [18.0, 29.0]
  ];
  for (const [z0, z1] of sidewalkDoorSegments) {
    const segLen = z1 - z0;
    const segCz = (z0 + z1) * 0.5;
    concreteParts.push(
      buildBeveledSlabPart(1.90, SIDEWALK_Y + 0.02, segLen, 25.87, SIDEWALK_Y * 0.5 - 0.01, segCz, 0.02, 0, 0.32),
      makeSlopedRampX(24.52, 0.02, 24.92, SIDEWALK_Y, segCz, segLen, 0.12)
    );
  }
  // Sloped wheelchair / gurney access ramps descending East (x: 26.82 -> 28.02) at Main Doorway, North Bay & South Gate lane
  const sidewalkRampSpans: Array<[number, number]> = [
    [-27.5, -19.5], // North Ambulance Bay ramp
    [-4.6, 4.6],    // Main East Hospital Entrance wheelchair/gurney ramp
    [19.5, 27.5]    // South Bay / South Gate lane gurney ramp
  ];
  for (const [z0, z1] of sidewalkRampSpans) {
    const span = z1 - z0;
    const rCz = (z0 + z1) * 0.5;
    concreteParts.push(
      makeSlopedRampX(26.82, SIDEWALK_Y, 28.02, 0, rCz, span, 0.14),
      // Tactile concrete ramp side curb cheeks framing each wheelchair/gurney cutout cleanly
      makeSlopedRampX(26.82, SIDEWALK_Y + 0.02, 28.02, 0.02, z0 - 0.12, 0.20, 0.14),
      makeSlopedRampX(26.82, SIDEWALK_Y + 0.02, 28.02, 0.02, z1 + 0.12, 0.20, 0.14)
    );
  }
  // North & South sidewalk end sloped transitions (z in [-39..-38] and [38..39])
  concreteParts.push(
    makeSlopedRampZ(-39.0, 0, -38.0, SIDEWALK_Y, 25.685, 2.27, 0.14),
    makeSlopedRampZ(38.0, SIDEWALK_Y, 39.0, 0, 25.685, 2.27, 0.14)
  );
  // South Gate Lane raised concrete approach curbs flanking East Ambulance Gate (z = 22.5)
  for (const cz of [18.6, 26.4]) {
    concreteParts.push(
      buildBeveledSlabPart(8.8, SIDEWALK_Y + 0.02, 0.80, 47.4, SIDEWALK_Y * 0.5 - 0.01, cz, 0.025, 0, 0.36),
      makeSlopedRampX(42.2, 0, 43.0, SIDEWALK_Y, cz, 0.80, 0.14)
    );
  }

  // 2. Recessed cast-iron storm drainage channel grates along x = 27.18 & Helipad perimeter apron (0 extra DC!)
  const sidewalkDrainSpans: Array<[number, number]> = [
    [-33.5, 8.2],
    [-11.5, 11.4],
    [11.5, 11.4],
    [33.5, 8.2]
  ];
  for (const [dz, dlen] of sidewalkDrainSpans) {
    buildDrainageGrateParts(27.24, 0, dz, dlen, 0.52, 'z', steelParts);
  }
  // Helipad perimeter stormwater apron grates (strictly clear of West & South helipad access ramps!)
  buildDrainageGrateParts(29.42, 0, -6.4, 6.2, 0.54, 'z', steelParts);
  buildDrainageGrateParts(29.42, 0, 6.4, 6.2, 0.54, 'z', steelParts);
  buildDrainageGrateParts(50.58, 0, -4.8, 7.6, 0.54, 'z', steelParts);
  buildDrainageGrateParts(50.58, 0, 4.8, 7.6, 0.54, 'z', steelParts);
  buildDrainageGrateParts(35.4, 0, -10.58, 7.4, 0.54, 'x', steelParts);
  buildDrainageGrateParts(44.6, 0, -10.58, 7.4, 0.54, 'x', steelParts);
  buildDrainageGrateParts(33.4, 0, 10.58, 5.4, 0.54, 'x', steelParts);
  buildDrainageGrateParts(46.6, 0, 10.58, 5.4, 0.54, 'x', steelParts);

  // 3. Precast concrete parking wheel-stops along North & South courtyard ambulance stalls + wrecked ambulance bay
  for (const wx of [29.8, 34.8, 39.8, 44.8, 49.8]) {
    concreteParts.push(
      buildParkingWheelStopPart(wx, 0, -40.2, 0, 1.95, 0.14),
      buildParkingWheelStopPart(wx, 0, 40.2, 0, 1.95, 0.14)
    );
  }
  concreteParts.push(
    buildParkingWheelStopPart(31.2, 0, -31.8, -0.45, 1.95, 0.14),
    buildParkingWheelStopPart(39.0, 0, -24.2, -0.45, 1.95, 0.14)
  );

  // =========================================================================
  // 7c. INTERIOR HOSPITAL CORRIDOR ARCHITECTURAL RELIEF (0 EXTRA DC!)
  // Column plinths (0.18m beveled), stainless doorway expansion-joint thresholds (0.018m), & wall baseboard curbs (0.16m)
  // =========================================================================
  // Architectural concrete column plinth bases (0.18m high chamfered footings)
  for (const [cx, cz] of [[-7, -4], [3, -4], [-7, 4], [3, 4]]) {
    concreteParts.push(buildBeveledSlabPart(1.18, 0.18, 1.18, cx, 0.09, cz, 0.025, 0, 0.45));
  }
  for (const [cx, cz] of [[-18, -9], [-18, 9], [13, -9], [13, 9]]) {
    concreteParts.push(buildBeveledSlabPart(1.92, 0.18, 1.92, cx, 0.09, cz, 0.03, 0, 0.42));
  }
  for (const cz of [-3.5, 3.5]) {
    concreteParts.push(buildBeveledSlabPart(0.54, 0.18, 0.54, -30, 0.09, cz, 0.025, 0, 0.5));
  }
  for (const px of [-50, -42, -34]) {
    concreteParts.push(
      buildBeveledSlabPart(0.74, 0.18, 0.36, px, 0.09, -17.34, 0.022, 0, 0.45),
      buildBeveledSlabPart(0.74, 0.18, 0.36, px, 0.09, 17.34, 0.022, 0, 0.45)
    );
  }
  for (const px of [-16.5, -6.5, 1.5, 11.5, 19.0]) {
    concreteParts.push(buildBeveledSlabPart(0.64, 0.18, 1.38, px, 0.09, 19.0, 0.025, 0, 0.45));
  }

  // Stainless floor expansion-joint threshold plates across all major interior doorways & corridor bays
  // West Triage doorways (x = -30.0)
  buildThresholdPlateParts(-30.0, 0, -10.9, 5.6, 1.02, 'z', steelParts);
  buildThresholdPlateParts(-30.0, 0, 0.0, 6.6, 1.02, 'z', steelParts);
  buildThresholdPlateParts(-30.0, 0, 10.9, 5.6, 1.02, 'z', steelParts);
  // North Morgue bulkhead doorways (z = -19.0)
  buildThresholdPlateParts(-25.0, 0, -19.0, 13.4, 1.02, 'x', steelParts);
  buildThresholdPlateParts(-2.5, 0, -19.0, 6.4, 1.02, 'x', steelParts);
  buildThresholdPlateParts(15.25, 0, -19.0, 6.0, 1.02, 'x', steelParts);
  // South Triage bulkhead doorways (z = +19.0)
  buildThresholdPlateParts(-24.5, 0, 19.0, 13.6, 1.02, 'x', steelParts);
  buildThresholdPlateParts(-2.5, 0, 19.0, 6.4, 1.02, 'x', steelParts);
  buildThresholdPlateParts(15.25, 0, 19.0, 6.0, 1.02, 'x', steelParts);
  // Central atrium stainless corridor expansion joints (flush 16mm relief, clear of painted lines)
  buildThresholdPlateParts(-18.0, 0, -4.6, 6.4, 0.20, 'z', steelParts);
  buildThresholdPlateParts(-18.0, 0, 4.6, 6.4, 0.20, 'z', steelParts);
  buildThresholdPlateParts(13.0, 0, -4.6, 6.4, 0.20, 'z', steelParts);
  buildThresholdPlateParts(13.0, 0, 4.6, 6.4, 0.20, 'z', steelParts);
  buildThresholdPlateParts(-2.0, 0, -11.5, 11.4, 0.20, 'z', steelParts);
  buildThresholdPlateParts(-2.0, 0, 11.5, 11.4, 0.20, 'z', steelParts);

  // Architectural beveled baseboard wall curbs (0.16m high) anchoring interior walls cleanly to clinical floor
  concreteParts.push(
    // West Triage North, South & West walls
    buildBeveledSlabPart(21.6, 0.16, 0.16, -42, 0.08, -17.42, 0.02, 0, 0.4),
    buildBeveledSlabPart(21.6, 0.16, 0.16, -42, 0.08, 17.42, 0.02, 0, 0.4),
    buildBeveledSlabPart(0.18, 0.16, 34.8, -54.32, 0.08, 0, 0.02, 0, 0.4),
    // Nurse Station counter recessed terrazzo toe-kick curbs
    buildBeveledSlabPart(0.14, 0.14, 6.2, -7.48, 0.07, 0, 0.018, 0, 0.45),
    buildBeveledSlabPart(0.14, 0.14, 6.2, 3.48, 0.07, 0, 0.018, 0, 0.45),
    buildBeveledSlabPart(2.6, 0.14, 0.14, -5.2, 0.07, -4.48, 0.018, 0, 0.45),
    buildBeveledSlabPart(2.6, 0.14, 0.14, 1.2, 0.07, -4.48, 0.018, 0, 0.45),
    buildBeveledSlabPart(2.6, 0.14, 0.14, -5.2, 0.07, 4.48, 0.018, 0, 0.45),
    buildBeveledSlabPart(2.6, 0.14, 0.14, 1.2, 0.07, 4.48, 0.018, 0, 0.45),
    // Figure-8 corridor partition baffle baseboards
    buildBeveledSlabPart(6.7, 0.16, 0.14, -18, 0.08, -0.52, 0.02, 0, 0.4),
    buildBeveledSlabPart(6.7, 0.16, 0.14, -18, 0.08, 0.52, 0.02, 0, 0.4),
    buildBeveledSlabPart(5.7, 0.16, 0.14, 13, 0.08, -0.52, 0.02, 0, 0.4),
    buildBeveledSlabPart(5.7, 0.16, 0.14, 13, 0.08, 0.52, 0.02, 0, 0.4),
    // North Morgue bulkhead wall baseboards (both corridor & morgue faces)
    buildBeveledSlabPart(11.8, 0.16, 0.14, -12, 0.08, -18.43, 0.02, 0, 0.4),
    buildBeveledSlabPart(11.8, 0.16, 0.14, -12, 0.08, -19.57, 0.02, 0, 0.4),
    buildBeveledSlabPart(10.8, 0.16, 0.14, 6.5, 0.08, -18.43, 0.02, 0, 0.4),
    buildBeveledSlabPart(10.8, 0.16, 0.14, 6.5, 0.08, -19.57, 0.02, 0, 0.4),
    buildBeveledSlabPart(5.8, 0.16, 0.14, 21.5, 0.08, -18.43, 0.02, 0, 0.4),
    buildBeveledSlabPart(5.8, 0.16, 0.14, 21.5, 0.08, -19.57, 0.02, 0, 0.4),
    // North Morgue interior divider walls + cold-storage locker kick-plinths
    buildBeveledSlabPart(0.14, 0.16, 11.8, -15.43, 0.08, -38, 0.02, 0, 0.4),
    buildBeveledSlabPart(0.14, 0.16, 11.8, -16.57, 0.08, -38, 0.02, 0, 0.4),
    buildBeveledSlabPart(0.14, 0.16, 11.8, 7.43, 0.08, -38, 0.02, 0, 0.4),
    buildBeveledSlabPart(0.14, 0.16, 11.8, 8.57, 0.08, -38, 0.02, 0, 0.4),
    buildBeveledSlabPart(0.14, 0.16, 23.6, -31.43, 0.08, -32, 0.02, 0, 0.4),
    buildBeveledSlabPart(8.4, 0.16, 0.18, -24, 0.08, -42.72, 0.02, 0, 0.4),
    buildBeveledSlabPart(8.4, 0.16, 0.18, -4, 0.08, -42.72, 0.02, 0, 0.4),
    buildBeveledSlabPart(8.4, 0.16, 0.18, 15, 0.08, -42.72, 0.02, 0, 0.4),
    // South Triage bulkhead wall baseboards
    buildBeveledSlabPart(10.8, 0.16, 0.14, -11.5, 0.08, 18.43, 0.02, 0, 0.4),
    buildBeveledSlabPart(10.8, 0.16, 0.14, -11.5, 0.08, 19.57, 0.02, 0, 0.4),
    buildBeveledSlabPart(10.8, 0.16, 0.14, 6.5, 0.08, 18.43, 0.02, 0, 0.4),
    buildBeveledSlabPart(10.8, 0.16, 0.14, 6.5, 0.08, 19.57, 0.02, 0, 0.4),
    buildBeveledSlabPart(5.8, 0.16, 0.14, 21.5, 0.08, 18.43, 0.02, 0, 0.4),
    buildBeveledSlabPart(5.8, 0.16, 0.14, 21.5, 0.08, 19.57, 0.02, 0, 0.4),
    buildBeveledSlabPart(0.14, 0.16, 23.6, -31.43, 0.08, 32, 0.02, 0, 0.4),
    // East Facade interior baseboards
    buildBeveledSlabPart(0.14, 0.16, 14.6, 23.38, 0.08, -36.5, 0.02, 0, 0.4),
    buildBeveledSlabPart(0.14, 0.16, 12.6, 23.38, 0.08, -11.5, 0.02, 0, 0.4),
    buildBeveledSlabPart(0.14, 0.16, 12.6, 23.38, 0.08, 11.5, 0.02, 0, 0.4),
    buildBeveledSlabPart(0.14, 0.16, 14.6, 23.38, 0.08, 36.5, 0.02, 0, 0.4)
  );

  // Helipad markings + clinical triage floor guide lines + courtyard ambulance stall lines (merged 1 DC, ZERO coplanar overlap + polygonOffset!)
  const padMarkMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xe6bc36,
      emissive: 0x453508,
      emissiveIntensity: 0.32,
      roughness: 0.72,
      metalness: 0.05,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2
    })
  );
  const markParts: THREE.BufferGeometry[] = [
    // Yellow H on Medevac Helipad (crossbar trimmed cleanly to 3.6m between ±2.3m uprights -> ZERO self-overlap!)
    makePositionedBox(1.0, 0.012, 7.2, helipadCenter.x - 2.3, 0.356, helipadCenter.z),
    makePositionedBox(1.0, 0.012, 7.2, helipadCenter.x + 2.3, 0.356, helipadCenter.z),
    makePositionedBox(3.6, 0.012, 1.0, helipadCenter.x, 0.356, helipadCenter.z),
    // Outer square border (N/S strips trimmed strictly between E/W inner edges -> ZERO corner self-overlap!)
    makePositionedBox(16.78, 0.012, 0.42, helipadCenter.x, 0.356, helipadCenter.z - 8.6),
    makePositionedBox(16.78, 0.012, 0.42, helipadCenter.x, 0.356, helipadCenter.z + 8.6),
    makePositionedBox(0.42, 0.012, 17.62, helipadCenter.x - 8.6, 0.356, helipadCenter.z),
    makePositionedBox(0.42, 0.012, 17.62, helipadCenter.x + 8.6, 0.356, helipadCenter.z),
    // Triage floor guide strips leading from West Observation -> Nurse Hub -> East Doorway Sill (stops cleanly before x = 23.3!)
    makePositionedBox(18, 0.008, 0.22, -38, 0.005, -10.5),
    makePositionedBox(18, 0.008, 0.22, -38, 0.005, 10.5),
    makePositionedBox(15.2, 0.008, 0.22, 15.6, 0.005, 0),
    // East Ambulance Gate lane stripes (outside z ∈ [19.9..25.1] threshold slabs!) & non-overlapping chevrons
    makePositionedBox(6.8, 0.008, 0.24, 52.4, 0.005, EAST_GATE_Z - 2.85),
    makePositionedBox(6.8, 0.008, 0.24, 52.4, 0.005, EAST_GATE_Z + 2.85),
    makePositionedBox(1.6, 0.008, 0.32, 49.6, 0.005, EAST_GATE_Z - 0.52, -0.58),
    makePositionedBox(1.6, 0.008, 0.32, 49.6, 0.005, EAST_GATE_Z + 0.52, 0.58),
    makePositionedBox(1.6, 0.008, 0.32, 53.85, 0.005, EAST_GATE_Z - 0.52, -0.58),
    makePositionedBox(1.6, 0.008, 0.32, 53.85, 0.005, EAST_GATE_Z + 0.52, 0.58),
    // Raised East Sidewalk safety yellow edge curb striping (strictly at y = SIDEWALK_Y + 0.006 -> ZERO overlap!)
    makePositionedBox(0.16, 0.008, 8.6, 26.72, SIDEWALK_Y + 0.005, -33.5),
    makePositionedBox(0.16, 0.008, 12.6, 26.72, SIDEWALK_Y + 0.005, -11.5),
    makePositionedBox(0.16, 0.008, 12.6, 26.72, SIDEWALK_Y + 0.005, 11.5),
    makePositionedBox(0.16, 0.008, 8.6, 26.72, SIDEWALK_Y + 0.005, 33.5)
  ];
  // Painted ambulance parking stall dividers & quarantine staging lane ticks in East Courtyard (0 extra DC!)
  for (const sx of [27.3, 32.3, 37.3, 42.3, 47.3, 52.3]) {
    markParts.push(
      makePositionedBox(0.16, 0.008, 5.4, sx, 0.005, -38.8),
      makePositionedBox(0.16, 0.008, 5.4, sx, 0.005, 38.8)
    );
  }
  const padMarksMesh = new THREE.Mesh(trackGeom(mergeAndDispose(markParts, { ensureUv1: false })), padMarkMat);
  padMarksMesh.receiveShadow = true;
  group.add(padMarksMesh);

  // =========================================================================
  // 8. INSTANCED HOSPITAL GURNEYS & SURGICAL TABLES (12 waist-high cover props, 1 DC!)
  // =========================================================================
  const gurneySpecs: Array<[number, number, number]> = [
    [-40, -11, 0.12], [-39, 10, -0.18], [-25, -9, 0.05], [-25, 9, -0.08],
    [-12, -13, 0.35], [6, -13, -0.25], [-12, 13, -0.2], [7, 13, 0.28],
    [-24, -31, 0.45], [-6, -29, -0.35], [14, -28, 0.22], [18, 5, Math.PI / 2]
  ];
  const glbGurney = assets.getCachedGLTF('assets/models/ward5_setpieces.glb')?.scene.getObjectByName('Ward5_Gurney') as
    | THREE.Mesh
    | undefined;
  const realBed = extractCachedPropMesh(assets, 'assets/models/props/hospital_bed.glb', {
    targetWidthX: 2.25,
    rotY: Math.PI * 0.5,
    trackGeom,
    trackMat,
    roughnessFloor: 0.45,
    metalnessCap: 0.48
  });
  let gurneyGeom: THREE.BufferGeometry;
  let gurneyMat: THREE.Material;
  if (realBed) {
    gurneyGeom = realBed.geometry;
    gurneyMat = realBed.material;
  } else if (glbGurney && glbGurney.isMesh && glbGurney.geometry && glbGurney.material) {
    glbGurney.updateMatrix();
    const bakedG = dequantizeBufferGeometry(glbGurney.geometry.clone());
    bakedG.applyMatrix4(glbGurney.matrix);
    gurneyGeom = trackGeom(bakedG);
    gurneyMat = Array.isArray(glbGurney.material) ? glbGurney.material[0] : glbGurney.material;
    gurneyMat.userData.sharedMaterial = true;
  } else {
    gurneyGeom = trackGeom(buildHospitalGurneyGeometry());
    gurneyMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xffffff,
        vertexColors: true,
        roughness: 0.48,
        metalness: 0.46
      })
    );
  }
  const gurneysInst = new THREE.InstancedMesh(gurneyGeom, gurneyMat, gurneySpecs.length);
  gurneysInst.castShadow = !isMobileWard5;
  gurneysInst.receiveShadow = true;

  const dummy = new THREE.Object3D();
  const propProxyParts: THREE.BufferGeometry[] = [];
  for (let i = 0; i < gurneySpecs.length; i++) {
    const [gx, gz, gry] = gurneySpecs[i];
    dummy.position.set(gx, 0, gz);
    dummy.rotation.set(0, gry, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    gurneysInst.setMatrixAt(i, dummy.matrix);

    registerStaticCollider(
      { cx: gx, cy: 0.56, cz: gz, hx: 1.15, hy: 0.56, hz: 0.5, yaw: gry, isWaistHigh: true },
      'barrier'
    );
    propProxyParts.push(makePositionedBox(2.26, 1.12, 0.98, gx, 0.56, gz, gry));

    const sinY = Math.sin(gry);
    const cosY = Math.cos(gry);
    vaultLinks.push({
      start: [gx - sinY * 1.65, 0.1, gz - cosY * 1.65],
      end: [gx + sinY * 1.65, 0.1, gz + cosY * 1.65],
      kind: 'vault',
      radius: 1.25
    });
    coverNodes.push(
      {
        position: new THREE.Vector3(gx + sinY * 1.15, 0, gz + cosY * 1.15),
        normal: new THREE.Vector3(sinY, 0, cosY),
        isWaistHigh: true
      },
      {
        position: new THREE.Vector3(gx - sinY * 1.15, 0, gz - cosY * 1.15),
        normal: new THREE.Vector3(-sinY, 0, -cosY),
        isWaistHigh: true
      }
    );
  }
  gurneysInst.instanceMatrix.needsUpdate = true;
  gurneysInst.computeBoundingSphere();
  group.add(gurneysInst);

  // =========================================================================
  // 9. INSTANCED AEGIS JERSEY BARRIERS (18 waist-high barricades incl. East Courtyard staging, 2 DC)
  // =========================================================================
  const barrierSpecs: Array<[number, number, number]> = [
    [-21, 22, 0.12], [-6, 23, 0], [8, 23, -0.08], [19.5, 22.5, -0.15],
    [-4, 30, 0.08], [6, 31, -0.08], [-18, -21, 0.1], [14, -21, -0.12],
    [28, -9, Math.PI / 2], [28, 9, Math.PI / 2], [32, -16, 0.25], [32, 16, -0.25],
    // East Courtyard military quarantine checkpoint staging cover (keeps helipad LZ & gate lane clear!)
    [41.5, -21.5, 0.38], [45.8, -17.5, -0.28], [36.0, -15.5, -0.18],
    [36.5, 16.5, 0.22], [42.5, 15.8, -0.25], [38.5, 32.0, 0.14]
  ];
  const realBarrier = extractCachedPropMesh(assets, 'assets/models/props/concrete_barrier.glb', {
    targetWidthX: 3.18,
    targetHeightY: 1.08,
    targetDepthZ: 0.78,
    trackGeom,
    trackMat,
    roughnessFloor: 0.72,
    metalnessCap: 0.15
  });
  const barrierGeom = realBarrier ? realBarrier.geometry : trackGeom(buildJerseyBarrierGeometry(3.2));
  const barriersInst = new THREE.InstancedMesh(barrierGeom, realBarrier ? realBarrier.material : concreteMat, barrierSpecs.length);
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
  const stripeGeom = trackGeom(new THREE.BoxGeometry(3.17, 0.16, 0.415));
  const stripeInst = new THREE.InstancedMesh(stripeGeom, stripeMat, barrierSpecs.length + 2);

  for (let i = 0; i < barrierSpecs.length; i++) {
    const [bx, bz, bry] = barrierSpecs[i];
    const baseY = getGroundHeight(bx, bz);
    dummy.position.set(bx, baseY, bz);
    dummy.rotation.set(0, bry, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    barriersInst.setMatrixAt(i, dummy.matrix);

    if (realBarrier) {
      // Photoscanned barrier already has weathered concrete crown detail — hide flat stripe box on barriers
      stripeInst.setMatrixAt(i, _sZeroMat);
    } else {
      dummy.position.set(bx, baseY + 0.95, bz);
      dummy.updateMatrix();
      stripeInst.setMatrixAt(i, dummy.matrix);
    }

    registerStaticCollider(
      { cx: bx, cy: baseY + 0.55, cz: bz, hx: 1.62, hy: 0.55, hz: 0.42, yaw: bry, isWaistHigh: true },
      'barrier'
    );
    propProxyParts.push(makePositionedBox(3.22, 1.1, 0.82, bx, baseY + 0.55, bz, bry));

    const sinY = Math.sin(bry);
    const cosY = Math.cos(bry);
    vaultLinks.push({
      start: [bx - sinY * 1.75, baseY + 0.1, bz - cosY * 1.75],
      end: [bx + sinY * 1.75, baseY + 0.1, bz + cosY * 1.75],
      kind: 'vault',
      radius: 1.3
    });
    coverNodes.push(
      {
        position: new THREE.Vector3(bx + sinY * 1.05, baseY, bz + cosY * 1.05),
        normal: new THREE.Vector3(sinY, 0, cosY),
        isWaistHigh: true
      },
      {
        position: new THREE.Vector3(bx - sinY * 1.05, baseY, bz - cosY * 1.05),
        normal: new THREE.Vector3(-sinY, 0, -cosY),
        isWaistHigh: true
      }
    );
  }
  // 2 recessed East Ambulance Gate hazard floor threshold strips (strictly inside z ∈ [19.9..25.1], zero overlap with lane stripes or indicator!)
  dummy.position.set(52.05, 0.008, EAST_GATE_Z);
  dummy.rotation.set(0, Math.PI / 2, 0);
  dummy.scale.set(1.62, 0.09, 1.32);
  dummy.updateMatrix();
  stripeInst.setMatrixAt(barrierSpecs.length, dummy.matrix);

  dummy.position.set(55.9, 0.008, EAST_GATE_Z);
  dummy.rotation.set(0, Math.PI / 2, 0);
  dummy.scale.set(1.62, 0.09, 1.32);
  dummy.updateMatrix();
  stripeInst.setMatrixAt(barrierSpecs.length + 1, dummy.matrix);
  dummy.scale.set(1, 1, 1);

  barriersInst.instanceMatrix.needsUpdate = true;
  barriersInst.computeBoundingSphere();
  stripeInst.instanceMatrix.needsUpdate = true;
  stripeInst.computeBoundingSphere();
  group.add(barriersInst, stripeInst);

  // =========================================================================
  // 10. WRECKED TRIAGE AMBULANCES (2 full-height cover vehicles, 1 DC!)
  // =========================================================================
  const ambulanceSpecs: Array<[number, number, number]> = [
    [-2, 39.5, 0.18],
    [35, -28, -0.45]
  ];
  const realAmb = extractCachedPropMesh(assets, 'assets/models/props/ambulance_van.glb', {
    targetDepthZ: 5.55,
    trackGeom,
    trackMat,
    roughnessFloor: 0.42,
    metalnessCap: 0.45
  });
  const ambulanceGeom = realAmb ? realAmb.geometry : trackGeom(buildWreckedAmbulanceGeometry());
  const vehicleMetalNor = trackTex(createVehicleMetalNormalTexture());
  const ambulanceMat = realAmb
    ? realAmb.material
    : trackMat(
        new THREE.MeshStandardMaterial({
          color: 0xffffff,
          vertexColors: true,
          normalMap: vehicleMetalNor,
          normalScale: new THREE.Vector2(0.32, 0.32),
          roughness: 0.62,
          metalness: 0.20
        })
      );
  const ambulancesInst = new THREE.InstancedMesh(ambulanceGeom, ambulanceMat, ambulanceSpecs.length);
  ambulancesInst.castShadow = true;
  ambulancesInst.receiveShadow = true;
  for (let i = 0; i < ambulanceSpecs.length; i++) {
    const [ax, az, ary] = ambulanceSpecs[i];
    dummy.position.set(ax, 0, az);
    dummy.rotation.set(0, ary, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    ambulancesInst.setMatrixAt(i, dummy.matrix);

    registerStaticCollider({ cx: ax, cy: 1.25, cz: az, hx: 1.32, hy: 1.25, hz: 2.95, yaw: ary }, 'railcar');
    propProxyParts.push(makePositionedBox(2.55, 2.5, 5.8, ax, 1.25, az, ary));

    const cosY = Math.cos(ary);
    const sinY = Math.sin(ary);
    coverNodes.push(
      {
        position: new THREE.Vector3(ax + cosY * 2.05, 0, az - sinY * 2.05),
        normal: new THREE.Vector3(cosY, 0, -sinY),
        isWaistHigh: false
      },
      {
        position: new THREE.Vector3(ax - cosY * 2.05, 0, az + sinY * 2.05),
        normal: new THREE.Vector3(-cosY, 0, sinY),
        isWaistHigh: false
      }
    );
  }
  ambulancesInst.instanceMatrix.needsUpdate = true;
  ambulancesInst.computeBoundingSphere();
  group.add(ambulancesInst);

  // =========================================================================
  // 10a. COURTYARD CORNER BOLLARDS, RUBBLE BERMS & MILITARY TRIAGE CHECKPOSTS (0 EXTRA DC!)
  // =========================================================================
  // Steel safety bollards flanking sidewalk doorways, helipad approach & South Gate lane
  const bollardSpecs: Array<[number, number, number]> = [
    [26.52, SIDEWALK_Y, -5.45],
    [26.52, SIDEWALK_Y, 5.45],
    [26.52, SIDEWALK_Y, -17.55],
    [26.52, SIDEWALK_Y, -29.45],
    [26.52, SIDEWALK_Y, 17.55],
    [26.52, SIDEWALK_Y, 29.45],
    [29.1, 0, -10.6],
    [29.1, 0, 10.6],
    [50.9, 0, -10.6],
    [50.9, 0, 10.6],
    [48.2, SIDEWALK_Y, 18.6],
    [48.2, SIDEWALK_Y, 26.4]
  ];
  for (const [bx, by, bz] of bollardSpecs) {
    buildSafetyBollardParts(bx, by, bz, 0.96, concreteParts, steelParts);
    registerStaticCollider({ cx: bx, cy: by + 0.48, cz: bz, hx: 0.18, hy: 0.48, hz: 0.18, isWaistHigh: true });
    propProxyParts.push(makePositionedBox(0.36, 0.96, 0.36, bx, by + 0.48, bz));
  }

  // Perimeter rubble & shattered-concrete debris berms along Courtyard walls + wrecked ambulances (0 extra DC!)
  const rubbleBermSpecs: Array<{
    x: number;
    z: number;
    span: number;
    depth: number;
    h: number;
    yaw: number;
    seed: number;
    solidCollider: boolean;
  }> = [
    // Courtyard North perimeter wall toe (z = -43.5)
    { x: 28.8, z: -43.5, span: 4.4, depth: 1.5, h: 0.58, yaw: 0.04, seed: 101, solidCollider: true },
    { x: 41.2, z: -43.5, span: 5.2, depth: 1.6, h: 0.65, yaw: -0.05, seed: 102, solidCollider: true },
    { x: 51.4, z: -43.2, span: 4.2, depth: 1.7, h: 0.72, yaw: 0.38, seed: 103, solidCollider: true },
    // Courtyard South perimeter wall toe (z = +43.5)
    { x: 29.2, z: 43.5, span: 4.6, depth: 1.5, h: 0.55, yaw: -0.04, seed: 104, solidCollider: true },
    { x: 42.6, z: 43.5, span: 5.0, depth: 1.6, h: 0.62, yaw: 0.06, seed: 105, solidCollider: true },
    { x: 51.6, z: 43.2, span: 4.2, depth: 1.7, h: 0.70, yaw: -0.35, seed: 106, solidCollider: true },
    // Courtyard East perimeter wall toe (x = 53.6)
    { x: 53.6, z: -34.0, span: 4.8, depth: 1.4, h: 0.56, yaw: Math.PI * 0.5, seed: 107, solidCollider: true },
    { x: 53.6, z: -17.8, span: 4.2, depth: 1.35, h: 0.52, yaw: Math.PI * 0.5, seed: 108, solidCollider: true },
    { x: 53.6, z: 8.8, span: 4.4, depth: 1.35, h: 0.50, yaw: Math.PI * 0.5, seed: 109, solidCollider: true },
    { x: 53.6, z: 35.8, span: 4.6, depth: 1.4, h: 0.58, yaw: Math.PI * 0.5, seed: 110, solidCollider: true },
    // Wrecked Courtyard Ambulance (35, -28) crash debris clusters hugging wreck skirt
    { x: 32.8, z: -31.1, span: 2.6, depth: 1.0, h: 0.32, yaw: -0.45, seed: 111, solidCollider: false },
    { x: 37.5, z: -25.1, span: 2.4, depth: 0.95, h: 0.30, yaw: -0.45, seed: 112, solidCollider: false },
    // Wrecked South Triage Ambulance (-2, 39.5) impact rubble & rebar
    { x: 0.9, z: 42.1, span: 2.8, depth: 1.15, h: 0.42, yaw: 0.22, seed: 113, solidCollider: true },
    { x: -4.9, z: 38.0, span: 2.4, depth: 1.0, h: 0.34, yaw: 0.14, seed: 114, solidCollider: false }
  ];
  for (const rb of rubbleBermSpecs) {
    buildRubbleBermParts(rb.x, 0, rb.z, rb.span, rb.depth, rb.h, rb.yaw, rb.seed, concreteParts, steelParts);
    if (rb.solidCollider) {
      registerStaticCollider({
        cx: rb.x,
        cy: rb.h * 0.45,
        cz: rb.z,
        hx: rb.span * 0.46,
        hy: rb.h * 0.45,
        hz: rb.depth * 0.46,
        yaw: rb.yaw,
        isWaistHigh: true
      });
      propProxyParts.push(makePositionedBox(rb.span * 0.92, rb.h * 0.9, rb.depth * 0.92, rb.x, rb.h * 0.45, rb.z, rb.yaw));
    }
  }

  // Two Military Quarantine Triage Checkpoint Stations in East Courtyard (NE & SE — 0 extra DC, full cover & colliders!)
  const checkpostSpecs: Array<{ x: number; z: number; yaw: number }> = [
    { x: 46.8, z: -28.0, yaw: -0.22 }, // NE Yard Quarantine Checkpost
    { x: 33.5, z: 29.0, yaw: 0.18 }    // SE Yard Medical Staging Shelter
  ];
  for (const cp of checkpostSpecs) {
    const cosY = Math.cos(cp.yaw);
    const sinY = Math.sin(cp.yaw);
    // Raised beveled concrete staging pad (4.0m x 0.12m x 2.8m)
    concreteParts.push(buildBeveledSlabPart(4.0, SIDEWALK_Y + 0.02, 2.8, cp.x, SIDEWALK_Y * 0.5 - 0.01, cp.z, 0.025, cp.yaw, 0.35));
    // Waist-high reinforced concrete triage barricade counter (2.6m x 1.02m x 0.68m)
    concreteParts.push(buildBeveledSlabPart(2.6, 1.02, 0.68, cp.x, SIDEWALK_Y + 0.51, cp.z, 0.03, cp.yaw, 0.38));
    // Stainless steel worktop cap, 4 steel canopy posts & angled weather awning
    steelParts.push(
      makePositionedBox(2.68, 0.08, 0.76, cp.x, SIDEWALK_Y + 1.05, cp.z, cp.yaw),
      makePositionedBox(3.75, 0.14, 2.45, cp.x, SIDEWALK_Y + 2.68, cp.z, cp.yaw),
      makePositionedBox(3.86, 0.24, 0.10, cp.x + 1.18 * sinY, SIDEWALK_Y + 2.72, cp.z + 1.18 * cosY, cp.yaw),
      makePositionedBox(3.86, 0.24, 0.10, cp.x - 1.18 * sinY, SIDEWALK_Y + 2.72, cp.z - 1.18 * cosY, cp.yaw),
      makePositionedBox(0.10, 0.24, 2.48, cp.x + 1.84 * cosY, SIDEWALK_Y + 2.72, cp.z - 1.84 * sinY, cp.yaw),
      makePositionedBox(0.10, 0.24, 2.48, cp.x - 1.84 * cosY, SIDEWALK_Y + 2.72, cp.z + 1.84 * sinY, cp.yaw),
      makePositionedBox(3.38, 0.08, 0.10, cp.x + 1.05 * sinY, SIDEWALK_Y + 2.52, cp.z + 1.05 * cosY, cp.yaw),
      makePositionedBox(3.38, 0.08, 0.10, cp.x - 1.05 * sinY, SIDEWALK_Y + 2.52, cp.z - 1.05 * cosY, cp.yaw)
    );
    for (const [ox, oz] of [[-1.65, -1.05], [1.65, -1.05], [-1.65, 1.05], [1.65, 1.05]]) {
      const px = cp.x + ox * cosY + oz * sinY;
      const pz = cp.z - ox * sinY + oz * cosY;
      steelParts.push(makePositionedBox(0.14, 2.62, 0.14, px, SIDEWALK_Y + 1.31, pz, cp.yaw));
      registerStaticCollider({ cx: px, cy: SIDEWALK_Y + 1.31, cz: pz, hx: 0.14, hy: 1.31, hz: 0.14, yaw: cp.yaw });
      propProxyParts.push(makePositionedBox(0.28, 2.62, 0.28, px, SIDEWALK_Y + 1.31, pz, cp.yaw));
    }
    registerStaticCollider(
      { cx: cp.x, cy: SIDEWALK_Y + 0.55, cz: cp.z, hx: 1.36, hy: 0.55, hz: 0.42, yaw: cp.yaw, isWaistHigh: true },
      'barrier'
    );
    propProxyParts.push(makePositionedBox(2.72, 1.1, 0.84, cp.x, SIDEWALK_Y + 0.55, cp.z, cp.yaw));
    coverNodes.push(
      {
        position: new THREE.Vector3(cp.x + sinY * 1.12, SIDEWALK_Y, cp.z + cosY * 1.12),
        normal: new THREE.Vector3(sinY, 0, cosY),
        isWaistHigh: true
      },
      {
        position: new THREE.Vector3(cp.x - sinY * 1.12, SIDEWALK_Y, cp.z - cosY * 1.12),
        normal: new THREE.Vector3(-sinY, 0, -cosY),
        isWaistHigh: true
      }
    );
  }

  // NeDO-baked Draped Field Quarantine Supply Tarps (1 DC InstancedMesh + waist-high cover & OBB colliders!)
  const realQuarantineTarp = extractCachedPropMesh(assets, 'assets/models/props/quarantine_tarp.glb', {
    targetHeightY: 1.20,
    trackGeom,
    trackMat,
    roughnessFloor: 0.45,
    metalnessCap: 0.35
  });
  if (realQuarantineTarp) {
    const tarpMats = Array.isArray(realQuarantineTarp.material)
      ? realQuarantineTarp.material
      : [realQuarantineTarp.material];
    for (const m of tarpMats) {
      m.side = THREE.DoubleSide;
    }
    const tarpSpecs: Array<[number, number, number]> = [
      [-41.5, -10.5, 0.14],  // West Triage NW staging bay (visible right from player spawn!)
      [41.0, -28.2, -0.22],  // East Courtyard NE Quarantine Checkpost open staging asphalt (clear of barriers/crates)
      [34.5, 24.4, 0.22],    // East Courtyard SE Medical Staging Shelter asphalt
      [-14.5, 22.0, -0.16]   // South Corridor bio-supply staging bay
    ];
    const tarpsInst = new THREE.InstancedMesh(
      realQuarantineTarp.geometry,
      realQuarantineTarp.material,
      tarpSpecs.length
    );
    tarpsInst.name = 'Ward5_QuarantineTarpsGLB';
    tarpsInst.castShadow = !isMobileWard5;
    tarpsInst.receiveShadow = true;
    for (let i = 0; i < tarpSpecs.length; i++) {
      const [tx, tz, tryaw] = tarpSpecs[i];
      const ty = getGroundHeight(tx, tz);
      dummy.position.set(tx, ty, tz);
      dummy.rotation.set(0, tryaw, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      tarpsInst.setMatrixAt(i, dummy.matrix);

      // Solid waist-high OBB collider + NavMesh/BVH proxy + tactical cover nodes around draped crate cluster
      registerStaticCollider(
        { cx: tx, cy: ty + 0.56, cz: tz, hx: 1.12, hy: 0.56, hz: 0.78, yaw: tryaw, isWaistHigh: true },
        'barrier'
      );
      propProxyParts.push(makePositionedBox(2.24, 1.12, 1.56, tx, ty + 0.56, tz, tryaw));
      const sinT = Math.sin(tryaw);
      const cosT = Math.cos(tryaw);
      coverNodes.push(
        {
          position: new THREE.Vector3(tx + sinT * 1.48, ty, tz + cosT * 1.48),
          normal: new THREE.Vector3(sinT, 0, cosT),
          isWaistHigh: true
        },
        {
          position: new THREE.Vector3(tx - sinT * 1.48, ty, tz - cosT * 1.48),
          normal: new THREE.Vector3(-sinT, 0, -cosT),
          isWaistHigh: true
        }
      );
    }
    tarpsInst.instanceMatrix.needsUpdate = true;
    tarpsInst.computeBoundingSphere();
    group.add(tarpsInst);
  }

  // Register combined static prop collision proxy (gurneys + barriers + ambulances + bollards + checkposts + tarps -> 0 DC!)
  const propsCollisionProxy = new THREE.Mesh(
    mergeAndDispose(propProxyParts, { ensureUv1: false, nonIndexed: true })
  );
  propsCollisionProxy.name = 'Ward5_PropsCollisionProxy';
  propsCollisionProxy.updateMatrixWorld(true);
  physics.registerBVHMesh(propsCollisionProxy);
  navMeshes.push(propsCollisionProxy);
  orphanProxyMeshes.push(propsCollisionProxy);

  // =========================================================================
  // 10b. REAL POLY HAVEN CC0 HOSPITAL DRESSING PROPS (<= 3 extra DC total, 0 physics changes)
  // =========================================================================
  const realTrolley = extractCachedPropMesh(assets, 'assets/models/props/medical_trolley.glb', {
    targetHeightY: 1.05,
    trackGeom,
    trackMat,
    roughnessFloor: 0.42,
    metalnessCap: 0.55
  });
  if (realTrolley) {
    // 6 stainless medical trolleys parked cleanly parallel to ward hallway walls & East entrance sidewalk
    const trolleySpecs: Array<[number, number, number, number]> = [
      [-36.5, 0, -16.6, Math.PI * 0.5],  // West Triage north wall between pilasters
      [-36.5, 0, 16.6, -Math.PI * 0.5],  // West Triage south wall between pilasters
      [-11.5, 0, -17.9, Math.PI * 0.5],  // North bulkhead corridor wall
      [6.5, 0, 17.9, -Math.PI * 0.5],    // South bulkhead corridor wall
      [25.6, SIDEWALK_Y, -13.5, 0.04],   // East Hospital raised entrance sidewalk (north)
      [25.6, SIDEWALK_Y, 13.5, -0.04]    // East Hospital raised entrance sidewalk (south)
    ];
    const trolleysInst = new THREE.InstancedMesh(
      realTrolley.geometry,
      realTrolley.material,
      trolleySpecs.length
    );
    trolleysInst.name = 'Ward5_MedicalTrolleysGLB';
    trolleysInst.castShadow = false;
    trolleysInst.receiveShadow = true;
    for (let i = 0; i < trolleySpecs.length; i++) {
      const [tx, ty, tz, tryaw] = trolleySpecs[i];
      dummy.position.set(tx, ty, tz);
      dummy.rotation.set(0, tryaw, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      trolleysInst.setMatrixAt(i, dummy.matrix);
    }
    trolleysInst.instanceMatrix.needsUpdate = true;
    trolleysInst.computeBoundingSphere();
    group.add(trolleysInst);
  }

  const realWheelchair = extractCachedPropMesh(assets, 'assets/models/props/wheelchair.glb', {
    targetHeightY: 1.05,
    trackGeom,
    trackMat,
    roughnessFloor: 0.46,
    metalnessCap: 0.48
  });
  if (realWheelchair) {
    const wcMats = Array.isArray(realWheelchair.material)
      ? realWheelchair.material
      : [realWheelchair.material];
    for (const m of wcMats) {
      m.side = THREE.DoubleSide;
    }
    // 3 wheelchairs tucked neatly into triage / waiting alcoves
    const wheelchairSpecs: Array<[number, number, number, number]> = [
      [-49.5, 0, -15.4, 0.32],  // West Observation NW triage alcove
      [-49.5, 0, 15.2, 2.78],   // West Observation SW triage alcove
      [10.8, 0, -16.8, -2.65]   // Central-North ward waiting alcove
    ];
    const wheelchairsInst = new THREE.InstancedMesh(
      realWheelchair.geometry,
      realWheelchair.material,
      wheelchairSpecs.length
    );
    wheelchairsInst.name = 'Ward5_WheelchairsGLB';
    wheelchairsInst.castShadow = false;
    wheelchairsInst.receiveShadow = true;
    for (let i = 0; i < wheelchairSpecs.length; i++) {
      const [wx, wy, wz, wry] = wheelchairSpecs[i];
      dummy.position.set(wx, wy, wz);
      dummy.rotation.set(0, wry, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      wheelchairsInst.setMatrixAt(i, dummy.matrix);
    }
    wheelchairsInst.instanceMatrix.needsUpdate = true;
    wheelchairsInst.computeBoundingSphere();
    group.add(wheelchairsInst);
  }

  const realMedBox = extractCachedPropMesh(assets, 'assets/models/props/medical_box.glb', {
    scale: 1.25,
    trackGeom,
    trackMat,
    roughnessFloor: 0.45,
    metalnessCap: 0.25
  });
  if (realMedBox) {
    // 4 trauma medical supply boxes resting flush on Central Nurse Station & triage counter tops (y = 1.12m)
    const medBoxSpecs: Array<[number, number, number, number]> = [
      [-7.0, 1.12, 0.2, 0.14],   // West Nurse Station open counter top
      [3.0, 1.12, -1.8, -0.22],  // East Nurse Station open counter top
      [1.1, 1.12, -4.0, 0.08],   // NE Nurse Station desk corner
      [-5.1, 1.12, 4.0, -0.18]   // SW Nurse Station desk corner
    ];
    const medBoxesInst = new THREE.InstancedMesh(
      realMedBox.geometry,
      realMedBox.material,
      medBoxSpecs.length
    );
    medBoxesInst.name = 'Ward5_MedicalBoxesGLB';
    medBoxesInst.castShadow = false;
    medBoxesInst.receiveShadow = true;
    for (let i = 0; i < medBoxSpecs.length; i++) {
      const [mx, my, mz, mry] = medBoxSpecs[i];
      dummy.position.set(mx, my, mz);
      dummy.rotation.set(0, mry, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      medBoxesInst.setMatrixAt(i, dummy.matrix);
    }
    medBoxesInst.instanceMatrix.needsUpdate = true;
    medBoxesInst.computeBoundingSphere();
    group.add(medBoxesInst);
  }

  // NeDO-baked Split Quarantine Bio-Curtains (1 DC InstancedMesh across 6 bulkhead doorways, unobstructed center lane!)
  const realBioCurtain = extractCachedPropMesh(assets, 'assets/models/props/bio_curtain.glb', {
    targetWidthX: 5.6,
    offsetY: 0.12,
    trackGeom,
    trackMat,
    roughnessFloor: 0.32,
    metalnessCap: 0.88
  });
  if (realBioCurtain) {
    // Re-anchor top galvanized steel track strictly to localZ = 0 (extractCachedPropMesh centers billowing Z bounds)
    if (realBioCurtain.geometry.boundingBox) {
      const railShiftZ = realBioCurtain.geometry.boundingBox.max.z - 0.06;
      realBioCurtain.geometry.translate(0, 0, -railShiftZ);
      realBioCurtain.geometry.computeBoundingBox();
      realBioCurtain.geometry.computeBoundingSphere();
    }
    const curtainMats = Array.isArray(realBioCurtain.material)
      ? realBioCurtain.material
      : [realBioCurtain.material];
    for (const m of curtainMats) {
      m.side = THREE.DoubleSide;
    }
    // 6 wide quarantine doorway headers: 3 West Triage (x=-30) + 3 North Morgue Red-Zone breaches (z=-19)
    const bioCurtainSpecs: Array<[number, number, number, number, number]> = [
      [-30.0, 0, -10.9, -Math.PI * 0.5, 1.03], // West Triage north doorway (6.0m clear)
      [-30.0, 0, 0.0, -Math.PI * 0.5, 1.22],   // West Triage center doorway (7.0m clear, flush to +-3.5m mullions!)
      [-30.0, 0, 10.9, -Math.PI * 0.5, 1.03],  // West Triage south doorway (6.0m clear)
      [-22.0, 0, -19.0, 0.0, 1.04],            // North Morgue west breach (billows north into Red Zone)
      [-2.0, 0, -19.0, 0.0, 1.12],             // North Morgue center breach
      [15.0, 0, -19.0, 0.0, 1.04]              // North Morgue east breach
    ];
    const bioCurtainsInst = new THREE.InstancedMesh(
      realBioCurtain.geometry,
      realBioCurtain.material,
      bioCurtainSpecs.length
    );
    bioCurtainsInst.name = 'Ward5_BioCurtainsGLB';
    bioCurtainsInst.castShadow = false;
    bioCurtainsInst.receiveShadow = true;
    for (let i = 0; i < bioCurtainSpecs.length; i++) {
      const [cx, cy, cz, cry, scaleX] = bioCurtainSpecs[i];
      dummy.position.set(cx, cy, cz);
      dummy.rotation.set(0, cry, 0);
      dummy.scale.set(scaleX, 1, 1);
      dummy.updateMatrix();
      bioCurtainsInst.setMatrixAt(i, dummy.matrix);
    }
    bioCurtainsInst.instanceMatrix.needsUpdate = true;
    bioCurtainsInst.computeBoundingSphere();
    group.add(bioCurtainsInst);
  }

  // =========================================================================
  // 11. DESTRUCTIBLES: 10 EXPLOSIVE OXYGEN/BIO-FUEL CANISTERS + 13 MEDICAL CRATES (2 DC)
  // =========================================================================
  const canisterCoords: Array<[number, number]> = [
    [-34, -12], [-22, -14], [-10, -24], [8, -28],
    [16, -8], [-12, 26], [10, 27], [30, 3],
    // East Courtyard quarantine staging explosive traps
    [44.6, -19.8], [39.6, 17.6]
  ];
  const realBarrel = extractCachedPropMesh(assets, 'assets/models/props/oil_barrel.glb', {
    targetHeightY: 1.04,
    trackGeom,
    trackMat,
    roughnessFloor: 0.45,
    metalnessCap: 0.48
  });
  const canisterGeom = realBarrel ? realBarrel.geometry : trackGeom(buildBioCanisterGeometry(0.34, 1.08));
  const canistersInst = new THREE.InstancedMesh(canisterGeom, realBarrel ? realBarrel.material : rustCanisterMat, canisterCoords.length);
  canistersInst.receiveShadow = true;

  const destructNavParts: THREE.BufferGeometry[] = [];
  for (let i = 0; i < canisterCoords.length; i++) {
    const [cx, cz] = canisterCoords[i];
    const baseY = getGroundHeight(cx, cz);
    dummy.position.set(cx, baseY, cz);
    dummy.rotation.set(0, i * 0.7, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    canistersInst.setMatrixAt(i, dummy.matrix);
    canistersInst.setColorAt(i, _sColor.setHex(i % 2 === 0 ? 0xd02e24 : 0xb83824));

    const colliderIndex = registerStaticCollider({
      cx,
      cy: baseY + 0.56,
      cz,
      hx: 0.38,
      hy: 0.56,
      hz: 0.38,
      isWaistHigh: true,
      label: `ward5_canister_${i}`
    });

    const id = `ward5_canister_${i}`;
    const prop: DestructibleProp = {
      id,
      kind: 'barrel',
      position: new THREE.Vector3(cx, baseY + 0.56, cz),
      radius: 0.44,
      height: 1.16,
      hp: 35,
      maxHp: 35,
      alive: true,
      instanceIndex: i,
      mesh: canistersInst,
      colliderIndex,
      explosive: true,
      blastRadius: 6.2,
      blastDamage: 185
    };
    destructibles.push(prop);
    destructibleById.set(id, prop);

    const rawBox = makePositionedBox(0.76, 1.16, 0.76, cx, baseY + 0.58, cz);
    const niBox = rawBox.toNonIndexed();
    rawBox.dispose();
    const bvh = new THREE.Mesh(niBox);
    bvh.userData.destructibleId = id;
    bvh.updateMatrixWorld(true);
    physics.registerBVHMesh(bvh);
    destructibleBvhById.set(id, bvh);
    orphanProxyMeshes.push(bvh);

    destructNavParts.push(makePositionedBox(0.8, 1.16, 0.8, cx, baseY + 0.58, cz));
  }
  canistersInst.instanceMatrix.needsUpdate = true;
  if (canistersInst.instanceColor) canistersInst.instanceColor.needsUpdate = true;
  canistersInst.computeBoundingSphere();
  group.add(canistersInst);

  const crateCoords: Array<[number, number, number]> = [
    [-46, -12, 0.15], [-46, 12, -0.2], [-22, -36, 0.2], [2, -33, -0.1],
    [18, -16, 0.3], [-24, 27.5, 0.1], [20, 32, -0.25], [34, 10, 0.2],
    // East Courtyard quarantine supply crate clusters (0 extra DC!)
    [43.2, -23.4, 0.35], [39.2, -29.6, -0.22], [29.2, -23.5, 0.12],
    [34.8, 18.6, -0.18], [41.2, 33.2, 0.28]
  ];
  const realCrate = extractCachedPropMesh(assets, 'assets/models/props/military_crate.glb', {
    targetWidthX: 1.32,
    targetHeightY: 0.92,
    targetDepthZ: 1.02,
    offsetY: -0.46,
    trackGeom,
    trackMat,
    roughnessFloor: 0.65,
    metalnessCap: 0.22
  });
  const crateGeom = realCrate ? realCrate.geometry : trackGeom(buildFramedMilitaryCrateGeometry(1.35, 0.98, 1.05));
  const cratesInst = new THREE.InstancedMesh(crateGeom, realCrate ? realCrate.material : medCrateMat, crateCoords.length);
  cratesInst.castShadow = !isMobileWard5;
  cratesInst.receiveShadow = true;

  for (let i = 0; i < crateCoords.length; i++) {
    const [cx, cz, cry] = crateCoords[i];
    const baseY = getGroundHeight(cx, cz);
    dummy.position.set(cx, baseY + 0.49, cz);
    dummy.rotation.set(0, cry, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    cratesInst.setMatrixAt(i, dummy.matrix);

    const colliderIndex = registerStaticCollider({
      cx,
      cy: baseY + 0.49,
      cz,
      hx: 0.7,
      hy: 0.49,
      hz: 0.56,
      yaw: cry,
      isWaistHigh: true,
      label: `ward5_crate_${i}`
    });

    const id = `ward5_crate_${i}`;
    const prop: DestructibleProp = {
      id,
      kind: 'crate',
      position: new THREE.Vector3(cx, baseY + 0.49, cz),
      radius: 0.84,
      height: 0.98,
      hp: 50,
      maxHp: 50,
      alive: true,
      instanceIndex: i,
      mesh: cratesInst,
      colliderIndex,
      explosive: false
    };
    destructibles.push(prop);
    destructibleById.set(id, prop);

    const rawBox = makePositionedBox(1.38, 1.0, 1.08, cx, baseY + 0.5, cz, cry);
    const niBox = rawBox.toNonIndexed();
    rawBox.dispose();
    const bvh = new THREE.Mesh(niBox);
    bvh.userData.destructibleId = id;
    bvh.updateMatrixWorld(true);
    physics.registerBVHMesh(bvh);
    destructibleBvhById.set(id, bvh);
    orphanProxyMeshes.push(bvh);

    destructNavParts.push(makePositionedBox(1.4, 1.0, 1.1, cx, baseY + 0.5, cz, cry));
  }
  cratesInst.instanceMatrix.needsUpdate = true;
  cratesInst.computeBoundingSphere();
  group.add(cratesInst);

  const destructNavProxy = new THREE.Mesh(
    mergeAndDispose(destructNavParts, { ensureUv1: false, nonIndexed: true })
  );
  destructNavProxy.name = 'Ward5_DestructNavProxy';
  destructNavProxy.updateMatrixWorld(true);
  navMeshes.push(destructNavProxy);
  orphanProxyMeshes.push(destructNavProxy);

  // =========================================================================
  // 12. EMISSIVE BEACONS, CLINICAL MONITORS & 5 SHOOTABLE EMERGENCY FLOODLIGHTS
  // =========================================================================
  const greenBeaconMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x22e868,
      emissive: 0x1ee660,
      emissiveIntensity: 2.0,
      roughness: 0.35
    })
  );
  const greenBeaconParts: THREE.BufferGeometry[] = [];
  const helipadHaloPositions: Array<[number, number, number]> = [];
  for (let bx = -9.0; bx <= 9.0; bx += 6) {
    for (const bz of [-9.0, 9.0]) {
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
      color: 0xff2820,
      emissive: 0xff1e16,
      emissiveIntensity: 2.4,
      roughness: 0.25
    })
  );
  const redStrobePositions: Array<[number, number, number]> = [
    [-22, 3.8, -18.4],
    [14, 3.8, -18.4],
    [-4, 3.8, -36],
    [-29.4, 3.8, -11],
    [-29.4, 3.8, 11]
  ];
  const redBeaconParts: THREE.BufferGeometry[] = [];
  for (const [rx, ry, rz] of redStrobePositions) {
    redBeaconParts.push(makePositionedCylinder(0.075, 0.095, 0.14, 12, rx, ry, rz));
    steelParts.push(makePositionedCylinder(0.11, 0.11, 0.05, 12, rx, ry + 0.09, rz));
  }
  const redBeaconsMesh = new THREE.Mesh(
    trackGeom(mergeAndDispose(redBeaconParts, { ensureUv1: false })),
    redBeaconMat
  );
  group.add(redBeaconsMesh);
  beaconMeshes.push(redBeaconsMesh);

  const clinicalCrtTex = trackTex(createClinicalCrtTexture());
  const cyanMonitorMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: clinicalCrtTex,
      emissiveMap: clinicalCrtTex,
      color: 0xdaf2f0,
      emissive: 0x3ce6d4,
      emissiveIntensity: 0.92,
      roughness: 0.24,
      metalness: 0.08
    })
  );
  const cyanMonitorsMesh = new THREE.Mesh(
    trackGeom(mergeAndDispose(monitorParts, { ensureUv1: false })),
    cyanMonitorMat
  );
  group.add(cyanMonitorsMesh);

  // 5 Shootable Overhead Emergency Fluorescent / Floodlight Fixtures
  const lightSpecs: Array<[number, number, number, number]> = [
    [-14, 4.2, -8, 0xb8f0f8],  // NW Nurse loop cold fluorescent
    [10, 4.2, 8, 0xb8f0f8],    // SE Nurse loop cold fluorescent
    [-4, 4.2, -30, 0xff8c7a],  // North Morgue quarantine emergency flood
    [0, 4.2, 25, 0xffe0a8],    // South Aegis barricade floodlight
    [32, 7.6, -12, 0xcce8ff]   // East Courtyard medevac approach pole flood
  ];
  const lampHeadMat = trackMat(new THREE.MeshBasicMaterial({ color: 0xeafaff }));
  const lampHeadGeom = trackGeom(new THREE.BoxGeometry(1.5, 0.2, 0.42));
  const lampHeadInst = new THREE.InstancedMesh(lampHeadGeom, lampHeadMat, lightSpecs.length);

  const coldBeamMat = trackMat(createVolumetricBeamMaterial(0xb4ecf8, 0.2, useNodeMaterials));
  const redBeamMat = trackMat(createVolumetricBeamMaterial(0xff7260, 0.22, useNodeMaterials));
  const warmBeamMat = trackMat(createVolumetricBeamMaterial(0xffdfa6, 0.22, useNodeMaterials));

  const interiorConeGeom = trackGeom(new THREE.CylinderGeometry(0.45, 3.6, 4.15, 16, 1, true));
  interiorConeGeom.translate(0, -2.075, 0);
  const courtyardConeGeom = trackGeom(new THREE.CylinderGeometry(0.52, 5.2, 7.6, 18, 1, true));
  courtyardConeGeom.translate(0, -3.8, 0);

  // Courtyard floodlight pole
  steelParts.push(
    makePositionedCylinder(0.13, 0.2, 7.7, 8, 32, 3.85, -12),
    makePositionedBox(1.7, 0.2, 0.3, 32, 7.68, -12)
  );
  registerStaticCollider({ cx: 32, cy: 3.85, cz: -12, hx: 0.26, hy: 3.85, hz: 0.26 });

  const HELIPAD_HALO_OFFSET = 0; // 8 slots [0..7]
  const LAMP_HALO_OFFSET = helipadHaloPositions.length; // 5 slots [8..12]
  const RED_STROBE_OFFSET = LAMP_HALO_OFFSET + lightSpecs.length; // 5 slots [13..17]
  const HUB_GLOW_OFFSET = RED_STROBE_OFFSET + redStrobePositions.length; // 1 slot [18]
  const CHOPPER_GLOW_OFFSET = HUB_GLOW_OFFSET + 1; // 4 slots [19..22]
  const TERMINAL_GLOW_OFFSET = CHOPPER_GLOW_OFFSET + 4; // 3 slots [23..25]
  const GATE_GLOW_OFFSET = TERMINAL_GLOW_OFFSET + 3; // 2 slots [26..27]
  const TOTAL_GLOW_INSTANCES = GATE_GLOW_OFFSET + 2;

  for (let i = 0; i < lightSpecs.length; i++) {
    const [lx, ly, lz, colHex] = lightSpecs[i];
    if (ly < 5) {
      steelParts.push(makePositionedBox(1.7, 0.14, 0.48, lx, ly + 0.12, lz));
    }

    dummy.position.set(lx, ly, lz);
    dummy.rotation.set(0, 0, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    lampHeadInst.setMatrixAt(i, dummy.matrix);

    const beamMat = colHex === 0xff8c7a ? redBeamMat : colHex === 0xffe0a8 ? warmBeamMat : coldBeamMat;
    const beamGeom = ly > 5 ? courtyardConeGeom : interiorConeGeom;
    const beamMesh = new THREE.Mesh(beamGeom, beamMat);
    beamMesh.position.set(lx, ly > 5 ? ly - 0.10 : ly - 0.14, lz);
    beamMesh.name = `Ward5_EmergencyBeam_${i}`;
    group.add(beamMesh);

    const lightId = `ward5_light_${i}`;
    const light: ShootableLight = {
      id: lightId,
      position: new THREE.Vector3(lx, ly, lz),
      alive: true,
      beamMesh,
      haloIndex: LAMP_HALO_OFFSET + i,
      radius: 1.2
    };
    shootableLights.push(light);
    lightById.set(lightId, light);
    lightIndexById.set(lightId, i);
  }
  lampHeadInst.instanceMatrix.needsUpdate = true;
  lampHeadInst.computeBoundingSphere();
  group.add(lampHeadInst);

  // 1 single merged additive volumetric sunbeam mesh (+1 DC total) streaming through East ambulance bay openings
  const sunbeamMat = trackMat(createVolumetricBeamMaterial(0xfff2da, 0.17, useNodeMaterials));
  const sunbeamGeom = trackGeom(
    mergeAndDispose(
      [
        // North Ambulance Bay East Portal (outer scatter + soft inner core)
        makeSlantedSunbeamPart(26.2, 3.75, -22.2, 15.5, 0.0, -25.2, 1.15, 2.75, 18),
        makeSlantedSunbeamPart(26.2, 3.75, -22.2, 15.5, 0.0, -25.2, 0.52, 1.25, 14),
        // Main East Entrance under canopy soffit (outer scatter + soft inner core)
        makeSlantedSunbeamPart(30.5, 3.85, 1.5, 16.0, 0.0, -1.4, 1.05, 2.55, 18),
        makeSlantedSunbeamPart(30.5, 3.85, 1.5, 16.0, 0.0, -1.4, 0.48, 1.15, 14),
        // South Ambulance Bay East Portal (outer scatter + soft inner core)
        makeSlantedSunbeamPart(26.2, 3.80, 24.8, 15.5, 0.0, 21.8, 1.15, 2.75, 18),
        makeSlantedSunbeamPart(26.2, 3.80, 24.8, 15.5, 0.0, 21.8, 0.52, 1.25, 14)
      ],
      { ensureUv1: false }
    )
  );
  const sunbeamsMesh = new THREE.Mesh(sunbeamGeom, sunbeamMat);
  sunbeamsMesh.name = 'Ward5_EastSunbeamsMerged';
  sunbeamsMesh.castShadow = false;
  sunbeamsMesh.receiveShadow = false;
  sunbeamsMesh.renderOrder = 2;
  group.add(sunbeamsMesh);

  // =========================================================================
  // 13. POOLED BILLBOARDS: ADDITIVE GLOWS (1 DC) + CRYO MORGUE MIST (1 DC)
  // =========================================================================
  const billboardGeom = trackGeom(createIsotropicBillboardGeometry());
  const glowTex = trackTex(createRadialGlowTexture('rgba(255,255,255,0.96)', 'rgba(215,245,255,0.20)'));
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
  glowFlameInst.name = 'Ward5_PooledGlowBillboards';
  glowFlameInst.frustumCulled = false;

  for (let i = 0; i < helipadHaloPositions.length; i++) {
    glowFlameInst.setColorAt(HELIPAD_HALO_OFFSET + i, _sColor.setHex(0x32ff76));
  }
  for (let i = 0; i < lightSpecs.length; i++) {
    glowFlameInst.setColorAt(LAMP_HALO_OFFSET + i, _sColor.setHex(lightSpecs[i][3]));
  }
  for (let i = 0; i < redStrobePositions.length; i++) {
    glowFlameInst.setColorAt(RED_STROBE_OFFSET + i, _sColor.setHex(0xff2c20));
  }
  glowFlameInst.setColorAt(HUB_GLOW_OFFSET, _sColor.setHex(0x36d6b8));
  glowFlameInst.setColorAt(CHOPPER_GLOW_OFFSET, _sColor.setHex(0xff3b2f));
  glowFlameInst.setColorAt(CHOPPER_GLOW_OFFSET + 1, _sColor.setHex(0xff2218));
  glowFlameInst.setColorAt(CHOPPER_GLOW_OFFSET + 2, _sColor.setHex(0x22ff66));
  glowFlameInst.setColorAt(CHOPPER_GLOW_OFFSET + 3, _sColor.setHex(0xff8438));
  glowFlameInst.setColorAt(TERMINAL_GLOW_OFFSET, _sColor.setHex(0x36e6ff));
  glowFlameInst.setColorAt(TERMINAL_GLOW_OFFSET + 1, _sColor.setHex(0xff9a24));
  glowFlameInst.setColorAt(TERMINAL_GLOW_OFFSET + 2, _sColor.setHex(0xff9a24));
  glowFlameInst.setColorAt(GATE_GLOW_OFFSET, _sColor.setHex(0xff2a20));
  glowFlameInst.setColorAt(GATE_GLOW_OFFSET + 1, _sColor.setHex(0xff2a20));
  if (glowFlameInst.instanceColor) glowFlameInst.instanceColor.needsUpdate = true;
  group.add(glowFlameInst);

  // =========================================================================
  // 13b. INTERACTIVE TERMINALS (3) & EAST AMBULANCE TRANSIT GATE (1 DC TOTAL!)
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
  interactiveIndicatorsInst.name = 'Ward5_InteractiveTerminalAndGateBeacons';
  interactiveIndicatorsInst.frustumCulled = false;

  const terminalSpecs: Array<{
    id: string;
    label: string;
    kind: ArenaTerminal['kind'];
    x: number;
    z: number;
    yaw: number;
    idleColor: number;
  }> = [
    {
      id: 'ward5_nurse_terminal',
      label: 'Nurse Station Security Console',
      kind: 'terminal',
      x: -2.0,
      z: -2.5,
      yaw: 0,
      idleColor: 0x38e8ff
    },
    {
      id: 'ward5_morgue_breaker',
      label: 'North Morgue Power Breaker',
      kind: 'breaker',
      x: -4.0,
      z: -37.5,
      yaw: 0,
      idleColor: 0xff8c24
    },
    {
      id: 'ward5_triage_breaker',
      label: 'South Triage Grid Breaker',
      kind: 'breaker',
      x: 1.5,
      z: 27.0,
      yaw: Math.PI,
      idleColor: 0xff8c24
    }
  ];

  const terminals: ArenaTerminal[] = [];
  for (let i = 0; i < terminalSpecs.length; i++) {
    const ts = terminalSpecs[i];
    const baseY = getGroundHeight(ts.x, ts.z);
    const sinY = Math.sin(ts.yaw);
    const cosY = Math.cos(ts.yaw);

    // Armored steel console housing, recessed display shroud hood, keypad deck & mast (0 extra DC!)
    steelParts.push(
      makePositionedBox(1.12, 0.14, 0.84, ts.x, baseY + 0.07, ts.z, ts.yaw),
      makePositionedBox(1.05, 0.96, 0.72, ts.x, baseY + 0.48, ts.z, ts.yaw),
      makePositionedBox(1.02, 0.12, 0.36, ts.x + sinY * 0.24, baseY + 0.98, ts.z + cosY * 0.24, ts.yaw),
      makePositionedBox(0.96, 0.74, 0.46, ts.x - sinY * 0.08, baseY + 1.32, ts.z - cosY * 0.08, ts.yaw),
      // Recessed protective monitor bezel hood framing indicator screen cleanly
      makePositionedBox(0.94, 0.08, 0.24, ts.x + sinY * 0.22, baseY + 1.62, ts.z + cosY * 0.22, ts.yaw),
      makePositionedBox(0.08, 0.56, 0.22, ts.x + sinY * 0.2 - cosY * 0.43, baseY + 1.34, ts.z + cosY * 0.2 + sinY * 0.43, ts.yaw),
      makePositionedBox(0.08, 0.56, 0.22, ts.x + sinY * 0.2 + cosY * 0.43, baseY + 1.34, ts.z + cosY * 0.2 - sinY * 0.43, ts.yaw),
      makePositionedBox(0.12, 1.85, 0.12, ts.x + cosY * 0.44, baseY + 0.92, ts.z - sinY * 0.44, ts.yaw),
      makePositionedCylinder(0.03, 0.04, 0.95, 6, ts.x + cosY * 0.44, baseY + 2.25, ts.z - sinY * 0.44)
    );
    registerStaticCollider({
      cx: ts.x,
      cy: baseY + 0.9,
      cz: ts.z,
      hx: 0.56,
      hy: 0.9,
      hz: 0.44,
      yaw: ts.yaw,
      label: ts.id
    });

    // Screen indicator instance [i] + top overhead status strip [3 + i]
    _sPos.set(ts.x + sinY * 0.21, baseY + 1.32, ts.z + cosY * 0.21);
    _sEuler.set(-0.24, ts.yaw, 0, 'YXZ');
    _sQuat.setFromEuler(_sEuler);
    _sScale.set(0.72, 0.42, 0.06);
    _sMat.compose(_sPos, _sQuat, _sScale);
    interactiveIndicatorsInst.setMatrixAt(i, _sMat);
    interactiveIndicatorsInst.setColorAt(i, _sColor.setHex(ts.idleColor));

    _sPos.set(ts.x, baseY + 1.78, ts.z);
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

  // East Ambulance Courtyard Transit Gate -> Sector 7 Urban Transit Yard (Recessed Shadowed Exit Bay, 0 extra DC!)
  const gateArchX = 52.6;
  const gateZ = EAST_GATE_Z;
  const gatePos = new THREE.Vector3(51.0, 0, gateZ);
  // Heavy blast-arch buttresses + recessed exit tunnel cheek walls & shadow-casting ceiling soffit (x = 52.6..56.8)
  concreteParts.push(
    makePositionedBox(1.8, 4.9, 1.4, gateArchX, 2.45, gateZ - 4.1),
    makePositionedBox(1.8, 4.9, 1.4, gateArchX, 2.45, gateZ + 4.1),
    makePositionedBox(4.2, 4.9, 0.8, 54.7, 2.45, gateZ - 3.6),
    makePositionedBox(4.2, 4.9, 0.8, 54.7, 2.45, gateZ + 3.6),
    makePositionedBox(4.4, 0.55, 8.0, 54.8, 4.65, gateZ)
  );
  // Dark corrugated roll-up shutter backdrop recessed inside the shadowed exit bay (merged into roofParts -> 0 extra DC!)
  roofParts.push(makePositionedBox(0.35, 4.4, 6.6, 56.55, 2.2, gateZ));
  // Steel overhead truss, jamb frames, tunnel guide ribs, roller housing & horizontal shutter slats (0 extra DC!)
  steelParts.push(
    makePositionedBox(1.5, 0.85, 9.6, gateArchX, 4.85, gateZ),
    makePositionedBox(0.55, 4.55, 0.55, gateArchX - 0.5, 2.275, gateZ - 3.35),
    makePositionedBox(0.55, 4.55, 0.55, gateArchX - 0.5, 2.275, gateZ + 3.35),
    makePositionedBox(0.35, 0.25, 7.2, gateArchX - 0.55, 5.45, gateZ),
    // Recessed tunnel ribs & shutter track posts
    makePositionedBox(0.24, 4.4, 0.24, 54.4, 2.2, gateZ - 3.15),
    makePositionedBox(0.24, 4.4, 0.24, 54.4, 2.2, gateZ + 3.15),
    makePositionedBox(0.24, 4.4, 0.24, 56.25, 2.2, gateZ - 3.15),
    makePositionedBox(0.24, 4.4, 0.24, 56.25, 2.2, gateZ + 3.15),
    makePositionedBox(0.28, 0.24, 6.5, 54.4, 4.3, gateZ),
    // Upper roll-up shutter drum hood & horizontal ribbed security slats
    makePositionedBox(0.75, 0.65, 6.5, 56.05, 4.05, gateZ),
    makePositionedBox(0.14, 0.12, 6.45, 56.32, 0.55, gateZ),
    makePositionedBox(0.14, 0.12, 6.45, 56.32, 1.15, gateZ),
    makePositionedBox(0.14, 0.12, 6.45, 56.32, 1.75, gateZ),
    makePositionedBox(0.14, 0.12, 6.45, 56.32, 2.35, gateZ),
    makePositionedBox(0.14, 0.12, 6.45, 56.32, 2.95, gateZ),
    makePositionedBox(0.14, 0.12, 6.45, 56.32, 3.55, gateZ)
  );
  // Colliders strictly on flanking pillars — open center bay lets players sprint straight through!
  registerStaticCollider({ cx: gateArchX, cy: 2.45, cz: gateZ - 4.1, hx: 0.95, hy: 2.45, hz: 0.75 }, 'building');
  registerStaticCollider({ cx: gateArchX, cy: 2.45, cz: gateZ + 4.1, hx: 0.95, hy: 2.45, hz: 0.75 }, 'building');
  minimapFeatures.push({
    type: 'rect',
    x: gatePos.x,
    z: gatePos.z,
    w: 2.8,
    h: 7.4,
    kind: 'courtyard',
    fill: 'rgba(54, 214, 184, 0.18)',
    stroke: 'rgba(232, 184, 58, 0.75)',
    lineWidth: 1.1,
    label: 'GATE',
    labelColor: 'rgba(240, 248, 250, 0.88)'
  });

  // Gate indicator bars in interactiveIndicatorsInst slots [6..9]
  _sQuat.identity();
  _sPos.set(gateArchX - 0.72, 4.65, gateZ);
  _sScale.set(0.32, 0.36, 7.0);
  _sMat.compose(_sPos, _sQuat, _sScale);
  interactiveIndicatorsInst.setMatrixAt(6, _sMat);
  _sPos.set(gateArchX - 0.76, 2.25, gateZ - 3.32);
  _sScale.set(0.22, 3.85, 0.22);
  _sMat.compose(_sPos, _sQuat, _sScale);
  interactiveIndicatorsInst.setMatrixAt(7, _sMat);
  _sPos.set(gateArchX - 0.76, 2.25, gateZ + 3.32);
  _sScale.set(0.22, 3.85, 0.22);
  _sMat.compose(_sPos, _sQuat, _sScale);
  interactiveIndicatorsInst.setMatrixAt(8, _sMat);
  // Floor light threshold cleanly inside z ∈ [19.9..25.1] & x ∈ [50.82..51.18] -> ZERO overlap with lane stripes or hazard slabs!
  _sPos.set(51.0, 0.015, gateZ);
  _sScale.set(0.36, 0.028, 5.1);
  _sMat.compose(_sPos, _sQuat, _sScale);
  interactiveIndicatorsInst.setMatrixAt(9, _sMat);
  for (let slot = 6; slot <= 9; slot++) {
    interactiveIndicatorsInst.setColorAt(slot, _sColor.setHex(0xff2620));
  }
  interactiveIndicatorsInst.instanceMatrix.needsUpdate = true;
  if (interactiveIndicatorsInst.instanceColor) interactiveIndicatorsInst.instanceColor.needsUpdate = true;
  group.add(interactiveIndicatorsInst);

  const transitGate: ArenaTransitGate = {
    id: 'ward5_east_gate',
    label: 'EAST AMBULANCE GATE → SECTOR 7 TRANSIT YARD',
    position: gatePos,
    radius: 4.5,
    targetArenaId: 'sector7',
    targetLabel: 'SECTOR 7: URBAN TRANSIT YARD',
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

  // Named District Zones & Zero-Allocation Zone Lookup
  const zones: ArenaZone[] = [
    {
      id: 'ward5_west_obs',
      name: 'WEST OBSERVATION BAY',
      subtitle: 'QUARANTINE LOCKDOWN ENTRY · PROTOCOL 5-DELTA',
      minX: -54,
      maxX: -29.5,
      minZ: -44,
      maxZ: 44,
      accentColor: '#36d6b8'
    },
    {
      id: 'ward5_north_morgue',
      name: 'NORTH MORGUE WING',
      subtitle: 'RED ZONE · HIGH INFECTED DENSITY',
      minX: -29.5,
      maxX: 24.5,
      minZ: -44,
      maxZ: -18.5,
      accentColor: '#e8453c'
    },
    {
      id: 'ward5_south_triage',
      name: 'SOUTH AEGIS TRIAGE BARRICADE',
      subtitle: 'YELLOW ZONE · PURGE CORPS OVERLOOK',
      minX: -29.5,
      maxX: 24.5,
      minZ: 18.5,
      maxZ: 44,
      accentColor: '#e8b230'
    },
    {
      id: 'ward5_east_courtyard',
      name: 'EAST AMBULANCE COURTYARD',
      subtitle: 'MEDEVAC LZ & EAST SECTOR TRANSIT GATE',
      minX: 24.5,
      maxX: 54,
      minZ: -44,
      maxZ: 44,
      accentColor: '#32e67c'
    },
    {
      id: 'ward5_central_nurse',
      name: 'CENTRAL GLASS NURSE STATION',
      subtitle: 'TRIAGE HUB · SECURITY CONSOLE & FIGURE-8 LOOP',
      minX: -29.5,
      maxX: 24.5,
      minZ: -18.5,
      maxZ: 18.5,
      accentColor: '#38bdf8'
    }
  ];

  const getZoneAt = (x: number, z: number): ArenaZone | null => {
    for (let i = 0; i < zones.length; i++) {
      const zn = zones[i];
      if (x >= zn.minX && x <= zn.maxX && z >= zn.minZ && z <= zn.maxZ) {
        return zn;
      }
    }
    return null;
  };

  const cinematicPoints: ArenaCinematicPoints = {
    introStart: new THREE.Vector3(-48, 12.5, -24),
    introMid: new THREE.Vector3(-12, 10.5, 16),
    introEnd: new THREE.Vector3(-36, 4.2, -5.5),
    lookTarget: new THREE.Vector3(-4, 1.4, 0),
    gateFocus: new THREE.Vector3(gatePos.x, 2.4, gatePos.z)
  };

  // Cold cryo-vent mist plumes in North Morgue & broken steam pipes (1 DC)
  const cryoVents: Array<[number, number]> = [
    [-24, -40], [-4, -40], [15, -40], [-28, -2], [18, -14]
  ];
  const MIST_PUFFS_PER_VENT = 3;
  const mistTex = trackTex(createCryoMistTexture());
  const mistMat = trackMat(
    new THREE.MeshBasicMaterial({
      map: mistTex,
      color: 0xffffff,
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
      side: THREE.DoubleSide
    })
  );
  const steamMistInst = new THREE.InstancedMesh(billboardGeom, mistMat, cryoVents.length * MIST_PUFFS_PER_VENT);
  steamMistInst.name = 'Ward5_PooledCryoMist';
  steamMistInst.frustumCulled = false;
  group.add(steamMistInst);

  // =========================================================================
  // 14. MERGED STATIC STRUCTURAL MESHES (5 DC: clinical walls, concrete, roof, steel, glass)
  // =========================================================================
  const clinicalWallsMesh = new THREE.Mesh(
    trackGeom(mergeAndDispose(clinicalWallParts)),
    clinicalWallCutawayMat
  );
  clinicalWallsMesh.castShadow = true;
  clinicalWallsMesh.receiveShadow = true;
  clinicalWallsMesh.name = 'Ward5_ClinicalCutawayWalls';
  clinicalWallsMesh.updateMatrixWorld(true);
  group.add(clinicalWallsMesh);
  physics.registerBVHMesh(clinicalWallsMesh);
  navMeshes.push(clinicalWallsMesh);

  const concreteMesh = new THREE.Mesh(trackGeom(mergeAndDispose(concreteParts)), concreteMat);
  concreteMesh.castShadow = true;
  concreteMesh.receiveShadow = true;
  concreteMesh.name = 'Ward5_ConcreteStructures';
  concreteMesh.updateMatrixWorld(true);
  group.add(concreteMesh);
  physics.registerBVHMesh(concreteMesh);
  navMeshes.push(concreteMesh);

  const ceilingMesh = new THREE.Mesh(trackGeom(mergeAndDispose(ceilingParts)), ceilingCutawayMat);
  ceilingMesh.castShadow = true;
  ceilingMesh.receiveShadow = true;
  ceilingMesh.name = 'Ward5_CutawayCeilings';
  ceilingMesh.userData.hideInOverheadCam = true;
  ceilingMesh.updateMatrixWorld(true);
  group.add(ceilingMesh);
  physics.registerBVHMesh(ceilingMesh);

  const ceilingLightsMesh = new THREE.Mesh(
    trackGeom(mergeAndDispose(ceilingLightParts, { ensureUv1: false })),
    ceilingLightMat
  );
  ceilingLightsMesh.castShadow = false;
  ceilingLightsMesh.receiveShadow = false;
  ceilingLightsMesh.name = 'Ward5_RecessedCeilingLights';
  ceilingLightsMesh.userData.hideInOverheadCam = true;
  group.add(ceilingLightsMesh);

  const roofMesh = new THREE.Mesh(trackGeom(mergeAndDispose(roofParts)), roofCutawayMat);
  roofMesh.castShadow = true;
  roofMesh.receiveShadow = true;
  roofMesh.name = 'Ward5_CutawayRoofs';
  roofMesh.userData.hideInOverheadCam = true;
  roofMesh.updateMatrixWorld(true);
  group.add(roofMesh);
  physics.registerBVHMesh(roofMesh);

  const wallSteelParts: THREE.BufferGeometry[] = [];
  const overheadSteelParts: THREE.BufferGeometry[] = [];
  for (let i = 0; i < steelParts.length; i++) {
    const g = steelParts[i];
    g.computeBoundingBox();
    if (g.boundingBox && g.boundingBox.min.y >= 3.6) {
      overheadSteelParts.push(g);
    } else {
      wallSteelParts.push(g);
    }
  }
  const steelMesh = new THREE.Mesh(trackGeom(mergeAndDispose(wallSteelParts)), clinicalSteelMat);
  steelMesh.castShadow = false;
  steelMesh.receiveShadow = true;
  steelMesh.name = 'Ward5_ClinicalSteelInfra';
  group.add(steelMesh);

  if (overheadSteelParts.length > 0) {
    const overheadSteelMesh = new THREE.Mesh(
      trackGeom(mergeAndDispose(overheadSteelParts)),
      clinicalSteelMat
    );
    overheadSteelMesh.castShadow = false;
    overheadSteelMesh.receiveShadow = true;
    overheadSteelMesh.name = 'Ward5_OverheadSteelBeams';
    overheadSteelMesh.userData.hideInOverheadCam = true;
    group.add(overheadSteelMesh);
  }

  const glassMesh = new THREE.Mesh(trackGeom(mergeAndDispose(glassParts, { ensureUv1: false })), glassMat);
  glassMesh.name = 'Ward5_ShatteredObservationGlass';
  group.add(glassMesh);

  // Optional AAA Blender setpiece wall breaker boxes (1 DC InstancedMesh when ward5_setpieces.glb is loaded)
  const glbBreaker = assets.getCachedGLTF('assets/models/ward5_setpieces.glb')?.scene.getObjectByName('Ward5_WallBreaker') as
    | THREE.Mesh
    | undefined;
  if (glbBreaker && glbBreaker.isMesh && glbBreaker.geometry && glbBreaker.material) {
    glbBreaker.updateMatrix();
    const bakedB = dequantizeBufferGeometry(glbBreaker.geometry.clone());
    bakedB.applyMatrix4(glbBreaker.matrix);
    const bGeom = trackGeom(bakedB);
    const bMat = Array.isArray(glbBreaker.material) ? glbBreaker.material[0] : glbBreaker.material;
    bMat.userData.sharedMaterial = true;
    const breakerCoords: Array<[number, number, number, number]> = [
      [-10.4, 1.55, -19.56, Math.PI],
      [-15.8, 1.48, -19.56, Math.PI],
      [6.5, 1.55, -19.56, Math.PI],
      [-30.55, 1.55, -11.0, Math.PI / 2]
    ];
    const breakersInst = new THREE.InstancedMesh(bGeom, bMat, breakerCoords.length);
    for (let i = 0; i < breakerCoords.length; i++) {
      const [bx, by, bz, bry] = breakerCoords[i];
      dummy.position.set(bx, by, bz);
      dummy.rotation.set(0, bry, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      breakersInst.setMatrixAt(i, dummy.matrix);
    }
    breakersInst.instanceMatrix.needsUpdate = true;
    breakersInst.receiveShadow = true;
    breakersInst.name = 'Ward5_WallBreakersGLB';
    group.add(breakersInst);
  }

  // Localized non-shadow PointLight pools (castShadow = false strictly! 0 on mobile — Ward 5 uses 5-bounce Cycles GI lightmap like Sector 7/Sektor-9!)
  const wardLights: Array<[number, number, number, number, number, number]> = isMobileWard5
    ? []
    : [
        [-34.0, 3.8, 0.0, 0xc8e4f4, 14.0, 28],   // West Triage / Observation Bay cool overhead fluorescent pool
        [-17.0, 3.6, -24.0, 0xb8d4e8, 15.0, 26], // NW Morgue / Medical Records Wing cool fluorescent pool
        [-6.0, 3.6, -24.0, 0xb8d4e8, 13.5, 26],  // North Corridor cool fluorescent fill
        [-2.0, 3.3, 0.0, 0x7cd4e0, 14.0, 24]     // Central Nurse Station moody teal console pool
      ];
  const arenaPointLights: Array<{ light: THREE.PointLight; baseIntensity: number }> = [];
  for (const [lx, ly, lz, hex, intensity, dist] of wardLights) {
    const pl = new THREE.PointLight(hex, intensity, dist, 1.5);
    pl.position.set(lx, ly, lz);
    pl.castShadow = false;
    group.add(pl);
    arenaPointLights.push({ light: pl, baseIntensity: intensity });
  }

  // =========================================================================
  // 15. UH-60 MEDEVAC BLACK HAWK (Shared High-Detail Hollow-Bay 5-DC Assembly!)
  // =========================================================================
  const chopperTex = trackTex(createMedevacChopperTexture());
  const chopperMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: chopperTex,
      vertexColors: true,
      color: 0xffffff,
      roughness: 0.68,
      metalness: 0.34
    })
  );
  const chopper = buildDetailedUH60Helicopter({
    name: 'MEDEVAC05_UH60_BlackHawk',
    bodyMat: chopperMat,
    useNodeMaterials,
    trackGeom,
    trackMat,
    trackTex,
    assets,
    accentColorHex: 0x36d6b8
  });
  chopper.group.position.set(helipadCenter.x, 38, helipadCenter.z);
  chopper.group.visible = false;
  group.add(chopper.group);

  // =========================================================================
  // 16. TACTICAL SPAWN, OBJECTIVE & SCAVENGE COORDINATES
  // =========================================================================
  const playerSpawn = new THREE.Vector3(-44, 0, 0);
  const zombieSpawns = [
    new THREE.Vector3(-24, 0, -36),
    new THREE.Vector3(-10, 0, -38),
    new THREE.Vector3(3, 0, -37),
    new THREE.Vector3(16, 0, -34),
    new THREE.Vector3(-22, 0, -24),
    new THREE.Vector3(0, 0, -24),
    new THREE.Vector3(18, 0, -14)
  ];
  const humanSpawns = [
    new THREE.Vector3(-20, 0, 26),
    new THREE.Vector3(-2, 0, 26),
    new THREE.Vector3(19.5, 0, 27.5),
    new THREE.Vector3(-8, 0, 39),
    new THREE.Vector3(8, 0, 39),
    new THREE.Vector3(30, 0, 22)
  ];
  const supplyPoints = [
    new THREE.Vector3(-39, 0, -6),
    new THREE.Vector3(-14, 0, -6),
    new THREE.Vector3(9, 0, -4),
    new THREE.Vector3(-12, 0, 10),
    new THREE.Vector3(3, 0, 24),
    new THREE.Vector3(31, 0, 12)
  ];
  const bioDrivePoints = [
    new THREE.Vector3(-8, 0, -34),
    new THREE.Vector3(-2, 0, 0),
    new THREE.Vector3(2, 0, 34)
  ];
  const radioLogPoints = [
    new THREE.Vector3(-44, 0, 12),
    new THREE.Vector3(-22, 0, -28),
    new THREE.Vector3(14, 0, -33),
    new THREE.Vector3(-14, 0, 8),
    new THREE.Vector3(10, 0, 10),
    new THREE.Vector3(31, 0, -14)
  ];

  // =========================================================================
  // 17. ZERO-ALLOCATION ENVIRONMENT ANIMATION (Flickering fluorescents, red strobes, cryo mist, UH-60)
  // =========================================================================
  let lastExtractionActive = false;
  let lastAnimNight = true;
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
    const nightChanged = isNight !== lastAnimNight;
    lastAnimNight = isNight;
    lastAnimExtraction = extractionActive;

    if (nightChanged || elapsed === 0) {
      if (ward5LightMapReady) {
        clinicalFloorMat.lightMapIntensity = isNight ? WARD5_LM_INTENSITY_NIGHT : WARD5_LM_INTENSITY_DAY;
      }
      const beamHex = isNight ? 0x76aef0 : 0xfff2da;
      const beamOpacity = isNight ? 0.055 : 0.17;
      const beamUniforms = (sunbeamMat as THREE.ShaderMaterial).uniforms;
      if (beamUniforms?.uColor && beamUniforms?.uOpacity) {
        (beamUniforms.uColor.value as THREE.Color).setHex(beamHex);
        beamUniforms.uOpacity.value = beamOpacity;
      } else {
        const beamNodeMat = sunbeamMat as THREE.MeshBasicMaterial;
        beamNodeMat.color?.setHex(beamHex);
        beamNodeMat.opacity = beamOpacity;
      }
    }

    const pulse = 0.65 + 0.35 * Math.sin(elapsed * (extractionActive ? 7.5 : 3.2));
    greenBeaconMat.emissiveIntensity = extractionActive ? 1.6 + pulse * 2.4 : 1.15 + pulse * 0.65;
    const redStrobeWave = Math.sin(elapsed * 5.6) > 0.25 ? 1.0 : 0.18;
    redBeaconMat.emissiveIntensity = 0.55 + redStrobeWave * 1.35;
    cyanMonitorMat.emissiveIntensity = 0.55 + 0.14 * Math.sin(elapsed * 3.1);

    const nightScale = isNight ? 1.25 : 0.92;

    // 1. Helipad perimeter green halos (8 pooled instances)
    const padScale = (extractionActive ? 1.08 + pulse * 0.52 : 0.92 + pulse * 0.22) * nightScale;
    for (let i = 0; i < helipadHaloPositions.length; i++) {
      const h = helipadHaloPositions[i];
      setBillboardMatrix(glowFlameInst, HELIPAD_HALO_OFFSET + i, h[0], h[1], h[2], padScale, padScale, padScale);
    }

    // 2. Shootable overhead fluorescent / emergency lamps (subtle survival-horror flicker on fixtures 0 & 2!)
    const baseLampScale = isNight ? 3.5 : 2.4;
    for (let i = 0; i < shootableLights.length; i++) {
      const light = shootableLights[i];
      const slot = LAMP_HALO_OFFSET + i;
      if (!light.alive) {
        glowFlameInst.setMatrixAt(slot, _sZeroMat);
      } else {
        let flicker = 1.0;
        if (i === 0 || i === 2) {
          const fWave = Math.sin(elapsed * 19.0 + i * 3.7) * Math.cos(elapsed * 7.3 + i);
          flicker = fWave > 0.72 ? 0.35 : 0.96 + 0.06 * Math.sin(elapsed * 11.0 + i);
          if (light.beamMesh) {
            light.beamMesh.visible = flicker > 0.5;
          }
        }
        const s = baseLampScale * flicker;
        setBillboardMatrix(glowFlameInst, slot, light.position.x, light.position.y + 0.04, light.position.z, s, s, s);
      }
    }

    // 3. Quarantine crimson strobe halos (5 pooled instances)
    const strobeScale = (0.42 + redStrobeWave * 0.52) * nightScale;
    for (let i = 0; i < redStrobePositions.length; i++) {
      const r = redStrobePositions[i];
      setBillboardMatrix(glowFlameInst, RED_STROBE_OFFSET + i, r[0], r[1], r[2], strobeScale, strobeScale, strobeScale);
    }

    // 4. Central Nurse Station cyan ambient console glow
    const hubS = (1.1 + 0.14 * Math.sin(elapsed * 2.8)) * nightScale;
    setBillboardMatrix(glowFlameInst, HUB_GLOW_OFFSET, -2, 1.95, 0, hubS, hubS * 0.65, hubS);

    // 5. Cold cryo-vent mist plumes in Morgue & broken pipes
    for (let v = 0; v < cryoVents.length; v++) {
      const [vx, vz] = cryoVents[v];
      const base = v * MIST_PUFFS_PER_VENT;
      for (let k = 0; k < MIST_PUFFS_PER_VENT; k++) {
        const phase = (elapsed * 0.26 + k / MIST_PUFFS_PER_VENT + v * 0.19) % 1.0;
        const env = Math.sin(phase * Math.PI);
        const s = (1.1 + phase * 2.0) * env;
        const px = vx + Math.sin(elapsed * 0.9 + v + k * 1.8) * 0.45;
        const py = 0.55 + phase * 2.1;
        const pz = vz + phase * 0.75;
        setBillboardMatrix(steamMistInst, base + k, px, py, pz, s, s * 0.75, s, phase * 1.4 + k);
      }
    }

    // 6. UH-60 Black Hawk pooled nav/strobe/cabin glows (0 extra DC!)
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

    // 7. Interactive terminal & East Transit Gate beacon halos (0 extra DC!)
    for (let t = 0; t < terminals.length; t++) {
      const term = terminals[t];
      const tPulse = term.activated
        ? 0.95 + 0.15 * Math.sin(elapsed * 2.4 + t)
        : 1.45 + 0.45 * Math.sin(elapsed * 4.8 + t * 1.4);
      const ts = tPulse * nightScale;
      setBillboardMatrix(
        glowFlameInst,
        TERMINAL_GLOW_OFFSET + t,
        term.position.x,
        term.position.y + 1.82,
        term.position.z,
        ts,
        ts,
        ts
      );
    }
    const gatePulse = transitGate.unlocked
      ? (2.4 + 0.85 * Math.sin(elapsed * 6.4)) * nightScale
      : (1.5 + 0.45 * Math.sin(elapsed * 3.4)) * nightScale;
    setBillboardMatrix(glowFlameInst, GATE_GLOW_OFFSET, gateArchX - 0.8, 4.7, gateZ - 2.6, gatePulse, gatePulse, gatePulse);
    setBillboardMatrix(glowFlameInst, GATE_GLOW_OFFSET + 1, gateArchX - 0.8, 4.7, gateZ + 2.6, gatePulse, gatePulse, gatePulse);

    glowFlameInst.instanceMatrix.needsUpdate = true;
    steamMistInst.instanceMatrix.needsUpdate = true;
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
        helipadCenter.x + Math.sin(timeSec * 0.45) * Math.max(0, (chopperAltitude - 2.5) * 0.2),
        Math.max(2.0, chopperAltitude),
        helipadCenter.z + Math.cos(timeSec * 0.38) * Math.max(0, (chopperAltitude - 2.5) * 0.18)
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
  // 18. INTERACTIVE DESTRUCTIBLES & SHOOTABLE LIGHTS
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
  // 19. FULL LEAK-FREE ARENA DISPOSAL
  // =========================================================================
  const dispose = (): void => {
    if (disposed) return;
    disposed = true;

    physics.unregisterBVHMesh(interiorFloorMesh, false);
    physics.unregisterBVHMesh(courtyardMesh, false);
    physics.unregisterBVHMesh(clinicalWallsMesh, false);
    physics.unregisterBVHMesh(concreteMesh, false);
    physics.unregisterBVHMesh(ceilingMesh, false);
    physics.unregisterBVHMesh(roofMesh, false);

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

    group.traverse((child) => {
      if ((child as THREE.InstancedMesh).isInstancedMesh) {
        (child as THREE.InstancedMesh).dispose();
      }
    });
    group.removeFromParent();
    group.clear();
  };

  const setLightBudget = (maxWorldLights: number): void => {
    const allowed = isMobileWard5 ? 0 : Math.max(0, Math.floor(maxWorldLights));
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
  canistersInst.userData.dynamicInstances = true;
  cratesInst.userData.dynamicInstances = true;
  lampHeadInst.userData.dynamicInstances = true;
  glowFlameInst.userData.dynamicInstances = true;
  interactiveIndicatorsInst.userData.dynamicInstances = true;
  steamMistInst.userData.dynamicInstances = true;

  return {
    id: 'ward5',
    name: 'WARD 5: QUARANTINE HOSPITAL',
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
