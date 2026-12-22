import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { detectMobileDevice } from '../config/thermalPresets';
import type { AssetLoader } from '../engine/AssetLoader';
import type { PhysicsWorld, StaticBoxCollider } from '../engine/PhysicsWorld';
import { clearTrackedMaterials, createCutawayStandardMaterial } from '../engine/TSLOcclusion';
import { clearTrackedArenaMaterials, createArenaPBRMaterial } from './ArenaMaterials';
import {
  buildArmoredHumveeGeometry,
  buildBeveledSlabPart,
  buildDetailedUH60Helicopter,
  buildDrainageGrateParts,
  buildFramedMilitaryCrateGeometry,
  buildJerseyBarrierGeometry,
  buildParkingWheelStopPart,
  buildRibbedSteelDrumGeometry,
  buildRubbleBermParts,
  buildSafetyBollardParts,
  buildThresholdPlateParts,
  buildTrapezoidalEmbankmentPart,
  createVehicleMetalNormalTexture,
  extractCachedPropMesh,
  makeWorldTiledBox,
  setChopperCabinLightBudget
} from './PropGeometry';
import { createRadialGlowTexture, createVolumetricBeamMaterial } from './SkyDome';
import {
  DEFAULT_ARENA_BOUNDS,
  type ArenaBounds,
  type ArenaCinematicPoints,
  type ArenaData,
  type ArenaTerminal,
  type ArenaTransitGate,
  type ArenaZone,
  type CoverNode,
  type DestructibleProp,
  type MinimapFeature,
  type MinimapRect,
  type NavOffMeshLink,
  type ShootableLight
} from './ArenaTypes';

export type { MinimapRect } from './ArenaTypes';
export type Sector7Data = ArenaData;
export type Sector7ArenaData = ArenaData;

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
 * Optionally generates `uv1` for PBR `aoMap` sampling and/or converts to non-indexed for BVH collision proxies.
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
    throw new Error('[Sector7Builder] mergeGeometries returned null');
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
 * Builds a square steel diagonal X-bracing strut connecting exact 3D points `a -> b` (0 extra DC when merged!).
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
  thickness = 0.24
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

/**
 * 3-plane orthogonal star quad (6 triangles) so pooled additive glows, fire plumes, and smoke puffs
 * look volumetric from EVERY camera mode (FPS, TPS, 45-deg Elevated Telephoto, and True Isometric)
 * without requiring per-frame camera billboarding.
 */
function createIsotropicBillboardGeometry(): THREE.BufferGeometry {
  const pXY = new THREE.PlaneGeometry(1, 1);
  const pYZ = new THREE.PlaneGeometry(1, 1);
  pYZ.rotateY(Math.PI / 2);
  const pXZ = new THREE.PlaneGeometry(1, 1);
  pXZ.rotateX(-Math.PI / 2);
  return mergeAndDispose([pXY, pYZ, pXZ], { ensureUv1: false });
}

function createSmokePuffTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d')!;
  const g = ctx.createRadialGradient(32, 32, 3, 32, 32, 31);
  g.addColorStop(0.0, 'rgba(36,38,42,0.56)');
  g.addColorStop(0.55, 'rgba(28,30,34,0.28)');
  g.addColorStop(1.0, 'rgba(20,22,26,0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createRailcarTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 256;
  const ctx = c.getContext('2d')!;

  ctx.fillStyle = '#aeb6bd';
  ctx.fillRect(0, 0, 512, 256);

  for (let x = 0; x < 512; x += 16) {
    ctx.fillStyle = '#c5cdd4';
    ctx.fillRect(x, 0, 6, 256);
    ctx.fillStyle = '#8b939b';
    ctx.fillRect(x + 6, 0, 4, 256);
    ctx.fillStyle = '#687078';
    ctx.fillRect(x + 10, 0, 6, 256);
  }

  ctx.fillStyle = '#757d84';
  ctx.fillRect(0, 0, 512, 16);
  ctx.fillRect(0, 226, 512, 30);

  const grime = ctx.createLinearGradient(0, 160, 0, 256);
  grime.addColorStop(0, 'rgba(72,44,30,0)');
  grime.addColorStop(1, 'rgba(72,44,30,0.45)');
  ctx.fillStyle = grime;
  ctx.fillRect(0, 160, 512, 96);

  ctx.fillStyle = 'rgba(235,238,240,0.78)';
  ctx.font = 'bold 20px monospace';
  ctx.fillText('S7-CARGO // 4092', 36, 62);
  ctx.font = 'bold 12px monospace';
  ctx.fillStyle = 'rgba(225,228,232,0.58)';
  ctx.fillText('MAX GROSS 30,480 KG   AEGIS FREIGHT', 36, 82);
  ctx.fillStyle = '#e0aa2b';
  ctx.fillRect(14, 232, 36, 10);
  ctx.fillRect(462, 232, 36, 10);

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createBlackHawkTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 256;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#58645b';
  ctx.fillRect(0, 0, 512, 256);

  ctx.strokeStyle = 'rgba(24,28,26,0.45)';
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
  ctx.fillStyle = 'rgba(240,210,120,0.82)';
  ctx.font = 'bold 24px monospace';
  ctx.fillText('EVAC-04', 44, 134);
  ctx.fillStyle = 'rgba(220,226,220,0.68)';
  ctx.font = 'bold 14px monospace';
  ctx.fillText('UNITED STATES ARMY // MEDEVAC', 44, 156);
  ctx.fillStyle = '#d99a1e';
  ctx.fillRect(0, 210, 512, 10);

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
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

function createQuarantineSignTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#1a1e22';
  ctx.fillRect(0, 0, 512, 128);
  ctx.strokeStyle = '#d49e1f';
  ctx.lineWidth = 8;
  ctx.strokeRect(6, 6, 500, 116);
  ctx.fillStyle = '#d49e1f';
  ctx.fillRect(14, 14, 484, 22);
  ctx.fillStyle = '#14171a';
  ctx.font = 'bold 16px monospace';
  ctx.textAlign = 'center';
  ctx.fillText('AEGIS CONTAINMENT AUTHORITY  //  DIRECTIVE 9', 256, 31);
  ctx.fillStyle = '#eceff2';
  ctx.font = 'bold 42px sans-serif';
  ctx.fillText('SECTOR 7 QUARANTINE', 256, 82);
  ctx.fillStyle = '#e04238';
  ctx.font = 'bold 18px monospace';
  ctx.fillText('LETHAL FORCE AUTHORIZED BEYOND THIS POINT', 256, 108);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Builds flagship 160m x 120m Sector 7: "Urban Transit Yard"
 * - Complete BVH & NavMesh coverage (ground, roofs, barriers, railcars, Humvees, crates, barrels, walkable watchtower ramps).
 * - Rotated OBB colliders for angled Humvees, railcars, barriers, and crates.
 * - Ultra-lean draw-call budget (~27 static DC / ~31 DC with UH-60 Black Hawk active; down from 74 / 86 DC!).
 * - Interactive destructible explosive barrels & supply crates, shootable floodlights, 60+ tactical cover nodes,
 *   dynamic minimap features, PBR aoMap/metalnessMap with uv1, and leak-free dispose().
 */
export function buildSector7Arena(
  assets: AssetLoader,
  physics: PhysicsWorld,
  useNodeMaterials: boolean
): ArenaData {
  const group = new THREE.Group();
  group.name = 'Sector7_UrbanTransitYard';

  const bounds: ArenaBounds = {
    minX: DEFAULT_ARENA_BOUNDS.minX,
    maxX: DEFAULT_ARENA_BOUNDS.maxX,
    minZ: DEFAULT_ARENA_BOUNDS.minZ,
    maxZ: DEFAULT_ARENA_BOUNDS.maxZ
  };
  const helipadCenter = new THREE.Vector3(58, 0.35, -2);

  // Yellow Zone Watchtowers (y = 5.25m) connected to ground by wide walkable sloped steel ramps (22.8 deg slope!)
  const WATCHTOWER_Y = 5.25;
  const WATCHTOWER_RAMP_RUN = 12.5;
  const WATCHTOWER_HALF_DECK = 2.5;
  const WATCHTOWER_RAMP_HALF_W = 1.5; // 3.0m wide steel ramp deck
  const watchtowerSpecs: Array<{ x: number; z: number; rampDir: -1 | 1 }> = [
    { x: -2, z: 34, rampDir: -1 }, // West sloped ramp: x = -17.0 (y=0) -> x = -4.5 (y=5.25)
    { x: 34, z: 42, rampDir: 1 }   // East sloped ramp: x = 49.0 (y=0) -> x = 36.5 (y=5.25)
  ];

  const BALLAST_H = 0.14;
  const DOCK_H = 0.14;
  const APRON_H = 0.12;
  const railTrackSpecs: Array<{ rz: number; endX: number; hasBumper: boolean }> = [
    { rz: -14, endX: 44.4, hasBumper: true },
    { rz: -4, endX: 44.4, hasBumper: true },
    { rz: 6, endX: 41.4, hasBumper: true },   // Terminates cleanly before jersey barrier (x=43) & helipad (x=46)
    { rz: 15, endX: 62.0, hasBumper: false }  // South track clears helipad (z=+10) cleanly by 2.8m
  ];

  const getGroundHeight = (x: number, z: number): number => {
    // Walkable Watchtower sniper decks (y = 5.25m) & sloped steel access ramps (y = 0 <-> 5.25m)
    for (let i = 0; i < watchtowerSpecs.length; i++) {
      const wt = watchtowerSpecs[i];
      if (
        Math.abs(x - wt.x) <= WATCHTOWER_HALF_DECK + 0.04 &&
        Math.abs(z - wt.z) <= WATCHTOWER_HALF_DECK + 0.04
      ) {
        return WATCHTOWER_Y;
      }
      if (Math.abs(z - wt.z) <= WATCHTOWER_RAMP_HALF_W + 0.04) {
        if (wt.rampDir === -1) {
          const topX = wt.x - WATCHTOWER_HALF_DECK;
          const footX = topX - WATCHTOWER_RAMP_RUN;
          if (x >= footX && x <= topX) {
            return ((x - footX) / WATCHTOWER_RAMP_RUN) * WATCHTOWER_Y;
          }
        } else {
          const topX = wt.x + WATCHTOWER_HALF_DECK;
          const footX = topX + WATCHTOWER_RAMP_RUN;
          if (x >= topX && x <= footX) {
            return ((footX - x) / WATCHTOWER_RAMP_RUN) * WATCHTOWER_Y;
          }
        }
      }
    }

    let h = 0;
    // Raised concrete helipad deck (24m x 24m centered at (58, -2), top at y = 0.35m) + West, North & South access ramps
    if (Math.abs(x - 58) <= 12.1 && Math.abs(z + 2) <= 12.1) {
      return 0.35;
    }
    if (x >= 44.6 && x < 46.0 && z >= -0.25 && z <= 3.85) {
      h = Math.max(h, ((x - 44.6) / 1.4) * 0.35);
    }
    if (z >= -15.6 && z < -14.0 && x >= 54.95 && x <= 61.05) {
      h = Math.max(h, ((z + 15.6) / 1.6) * 0.35);
    }
    if (z > 10.0 && z <= 11.6 && x >= 54.95 && x <= 61.05) {
      h = Math.max(h, ((11.6 - z) / 1.6) * 0.35);
    }

    // Trapezoidal gravel rail-bed ballast embankments (4 main switchyard tracks + NE armored spur, 0.14m crown)
    for (let i = 0; i < railTrackSpecs.length; i++) {
      const tr = railTrackSpecs[i];
      if (x >= -66.0 && x <= tr.endX) {
        const dz = Math.abs(z - tr.rz);
        if (dz <= 1.62) {
          h = Math.max(h, BALLAST_H);
        } else if (dz <= 2.72) {
          h = Math.max(h, BALLAST_H * (1 - (dz - 1.62) / 1.1));
        }
      }
    }
    if (x >= 40.0 && x <= 76.0) {
      const dz = Math.abs(z + 19.0);
      if (dz <= 1.32) {
        h = Math.max(h, BALLAST_H);
      } else if (dz <= 2.22) {
        h = Math.max(h, BALLAST_H * (1 - (dz - 1.32) / 0.9));
      }
    }

    // West Brick Depot loading platform curbs & sloped ramps (x in [-51.5..-47.3], z in [-15.5..-4.0] & [4.0..15.5])
    if (x >= -51.55 && x <= -47.28) {
      const az = Math.abs(z);
      if (az >= 5.2 && az <= 15.55) {
        h = Math.max(h, x <= -48.5 ? DOCK_H : (( -47.3 - x) / 1.2) * DOCK_H);
      } else if (az >= 4.0 && az < 5.2 && x <= -48.5) {
        h = Math.max(h, ((az - 4.0) / 1.2) * DOCK_H);
      }
    }

    // North Red Zone Brick Depot freight loading dock curb (z in [-25.5..-23.5]) & sloped doorway ramps (z in [-23.5..-22.2])
    if (z >= -25.5 && z <= -22.18 && x >= -34.45 && x <= 22.45) {
      if (z <= -23.48) {
        if (x >= -33.0 && x <= 21.0) {
          h = Math.max(h, DOCK_H);
        } else if (x < -33.0 && x >= -34.4) {
          h = Math.max(h, ((x + 34.4) / 1.4) * DOCK_H);
        } else if (x > 21.0 && x <= 22.4) {
          h = Math.max(h, ((22.4 - x) / 1.4) * DOCK_H);
        }
      } else if ((x >= -20.55 && x <= -14.45) || (x >= 1.45 && x <= 8.55)) {
        h = Math.max(h, ((-22.2 - z) / 1.3) * DOCK_H);
      }
    }

    // East Watchtower & Yellow Outpost concrete apron (x in [24.8..36.5], z in [35.8..47.0], y = 0.12m)
    if (x >= 24.8 && x <= 36.55 && z >= 35.8 && z <= 47.05) {
      const tx = x >= 26.0 ? 1 : (x - 24.8) / 1.2;
      const tz = z >= 37.0 ? 1 : (z - 35.8) / 1.2;
      h = Math.max(h, APRON_H * Math.min(tx, tz));
    }

    return h;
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

  // Owned GPU resource registries for leak-free arena disposal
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

  // Load CC0 Poly Haven 1K PBR texture sets (shared/cached inside AssetLoader — never disposed here!)
  const asphaltTex = assets.loadPBRSet('asphalt', 22, 16);
  const brickTex = assets.loadPBRSet('brick', 5, 3);
  const gravelTex = assets.loadPBRSet('gravel', 16, 6);
  const rustTex = assets.loadPBRSet('rust', 4, 2);
  const corrugatedTex = assets.loadPBRSet('corrugated', 5, 2);
  const woodTex = assets.loadPBRSet('wood', 2, 2);
  const metalTex = assets.loadPBRSet('metal', 3, 2);
  const steelPlateTex = assets.loadPBRSet('steel_plate', 3, 2);

  // PBR Materials with single-fetch ARM (R=AO, G=Roughness, B=Metalness on WebGL2)
  const asphaltMat = trackMat(
    createArenaPBRMaterial({
      map: asphaltTex.diff,
      normalMap: asphaltTex.nor,
      armMap: asphaltTex.arm,
      aoMapIntensity: 0.72,
      roughness: 0.78,
      metalness: 0.12,
      color: 0xaab4be,
      wetPuddles: true,
      useNodeMaterials
    })
  );

  const gravelMat = trackMat(
    createArenaPBRMaterial({
      map: gravelTex.diff,
      normalMap: gravelTex.nor,
      armMap: gravelTex.arm,
      aoMapIntensity: 0.7,
      roughness: 0.92,
      metalness: 0.06,
      color: 0xb0a698,
      useNodeMaterials
    })
  );

  const concreteMat = trackMat(
    createArenaPBRMaterial({
      map: asphaltTex.diff,
      normalMap: asphaltTex.nor,
      armMap: asphaltTex.arm,
      aoMapIntensity: 0.74,
      roughness: 0.86,
      metalness: 0.04,
      color: 0xcad0d6,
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
        aoMapIntensity: 0.72,
        roughness: 0.86,
        metalness: 0.08,
        color: 0xc8aea0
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
        aoMapIntensity: 0.72,
        roughness: 0.66,
        metalness: 0.38,
        color: 0xb6c0c8
      },
      useNodeMaterials
    )
  );

  const railcarTex = trackTex(createRailcarTexture());
  const railcarSteelMat = trackMat(
    createArenaPBRMaterial({
      map: railcarTex,
      normalMap: corrugatedTex.nor,
      normalScale: new THREE.Vector2(1.25, 1.25),
      armMap: corrugatedTex.arm,
      aoMapIntensity: 0.68,
      roughness: 0.64,
      metalness: 0.42,
      color: 0xf4eee8,
      useNodeMaterials
    })
  );

  const rustSteelMat = trackMat(
    createArenaPBRMaterial({
      map: rustTex.diff,
      normalMap: rustTex.nor,
      armMap: rustTex.arm,
      aoMapIntensity: 0.70,
      roughness: 0.76,
      metalness: 0.44,
      color: 0xd0ae98,
      useNodeMaterials
    })
  );

  const darkSteelMat = trackMat(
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

  const woodMat = trackMat(
    createArenaPBRMaterial({
      map: woodTex.diff,
      normalMap: woodTex.nor,
      armMap: woodTex.arm,
      aoMapIntensity: 0.7,
      roughness: 0.88,
      metalness: 0.08,
      color: 0xb69c80,
      useNodeMaterials
    })
  );

  // =========================================================================
  // 1. Main 160m x 120m Yard Asphalt Ground (1 DC, registered to BVH + NavMesh)
  // Real-time shader wet puddles & concentric rain ripples run inside asphaltMat (0 extra DC!).
  // =========================================================================
  const groundGeom = trackGeom(ensureUV1(new THREE.PlaneGeometry(164, 124, 24, 18)));
  groundGeom.rotateX(-Math.PI / 2);
  const groundMesh = new THREE.Mesh(groundGeom, asphaltMat);
  groundMesh.receiveShadow = true;
  groundMesh.name = 'Sector7_Ground';
  groundMesh.updateMatrixWorld(true);
  group.add(groundMesh);
  physics.registerBVHMesh(groundMesh);
  navMeshes.push(groundMesh);

  // Zone highlight markers for Minimap (both legacy minimapRects & dynamic minimapFeatures)
  const addMinimapRect = (rect: MinimapRect, label?: string) => {
    minimapRects.push(rect);
    const fillMap: Record<MinimapRect['kind'], string> = {
      zone_red: 'rgba(215, 52, 42, 0.16)',
      zone_yellow: 'rgba(232, 178, 48, 0.14)',
      helipad: 'rgba(46, 214, 108, 0.18)',
      railcar: '#5e463b',
      watchtower: '#d49d35',
      building: '#3d464f',
      barrier: '#737d85'
    };
    const strokeMap: Partial<Record<MinimapRect['kind'], string>> = {
      helipad: 'rgba(65, 240, 128, 0.65)',
      railcar: '#907060'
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
      lineWidth: rect.kind === 'helipad' ? 1.2 : rect.kind === 'railcar' ? 0.8 : undefined,
      label,
      labelColor: rect.kind === 'helipad' ? 'rgba(235, 200, 68, 0.85)' : undefined
    });
  };

  addMinimapRect({ x: -6, z: -38, w: 60, h: 38, kind: 'zone_red' });
  addMinimapRect({ x: 18, z: 36, w: 56, h: 36, kind: 'zone_yellow' });
  addMinimapRect({ x: 58, z: -2, w: 28, h: 28, kind: 'helipad' }, 'H');

  // =========================================================================
  // 2. Central Switchyard Trapezoidal Gravel Railbed Embankments (0.14m, 1 DC) + Steel Rails + Sleepers
  // Tracks rz ∈ {-14, -4, +6} terminate cleanly BEFORE the concrete helipad wall (x < 45.2) with steel bumper stops!
  // =========================================================================
  const gravelParts: THREE.BufferGeometry[] = [];
  const brickParts: THREE.BufferGeometry[] = [];
  const concreteParts: THREE.BufferGeometry[] = [];
  const roofParts: THREE.BufferGeometry[] = [];
  const steelParts: THREE.BufferGeometry[] = [];

  const sleeperPositions: Array<[number, number]> = [];
  for (const track of railTrackSpecs) {
    const { rz, endX, hasBumper } = track;
    const startX = -66.0;
    const gravelLen = endX - startX;
    const gravelCx = (startX + endX) * 0.5;
    const railEndX = endX - 0.5;
    const railLen = railEndX - (startX + 1.0);
    const railCx = (startX + 1.0 + railEndX) * 0.5;

    // Real 3D trapezoidal sloped gravel ballast embankment (bottom 5.4m -> top 3.2m, height 0.14m)
    gravelParts.push(
      buildTrapezoidalEmbankmentPart(gravelLen, 5.4, 3.2, BALLAST_H, gravelCx, 0, rz, 'x', 0.24)
    );
    steelParts.push(makePositionedBox(railLen, 0.12, 0.14, railCx, BALLAST_H + 0.08, rz - 0.75));
    steelParts.push(makePositionedBox(railLen, 0.12, 0.14, railCx, BALLAST_H + 0.08, rz + 0.75));

    // Heavy A-frame steel railway bumper stop terminating spur cleanly before concrete helipad!
    if (hasBumper) {
      const bx = railEndX - 0.25;
      steelParts.push(
        makePositionedBox(0.32, 0.34, 2.2, bx, 0.94, rz),
        makeDiagonalStrut(bx - 1.15, BALLAST_H + 0.08, rz - 0.75, bx, 0.94, rz - 0.75, 0.14),
        makeDiagonalStrut(bx - 1.15, BALLAST_H + 0.08, rz + 0.75, bx, 0.94, rz + 0.75, 0.14),
        makeDiagonalStrut(bx + 0.45, BALLAST_H + 0.06, rz - 0.75, bx, 0.94, rz - 0.75, 0.14),
        makeDiagonalStrut(bx + 0.45, BALLAST_H + 0.06, rz + 0.75, bx, 0.94, rz + 0.75, 0.14),
        makePositionedBox(0.24, 0.24, 0.28, bx - 0.2, 0.94, rz - 0.75),
        makePositionedBox(0.24, 0.24, 0.28, bx - 0.2, 0.94, rz + 0.75)
      );
    }

    minimapFeatures.push({
      type: 'line',
      x0: -64,
      z0: rz,
      x1: railEndX,
      z1: rz,
      stroke: 'rgba(145, 160, 170, 0.25)',
      lineWidth: 1
    });
    for (let sx = -62; sx <= railEndX - 0.8; sx += 0.85) {
      sleeperPositions.push([sx, rz]);
    }
  }
  // North-East Armored Freight Spur (z = -19, 5m north of helipad wall, leading cleanly into East Gate!)
  gravelParts.push(buildTrapezoidalEmbankmentPart(36, 4.4, 2.6, BALLAST_H, 58, 0, -19, 'x', 0.24));
  steelParts.push(makePositionedBox(36, 0.12, 0.14, 58, BALLAST_H + 0.08, -19.75));
  steelParts.push(makePositionedBox(36, 0.12, 0.14, 58, BALLAST_H + 0.08, -18.25));
  for (let sx = 42; sx <= 74; sx += 0.85) {
    sleeperPositions.push([sx, -19]);
  }
  minimapFeatures.push({
    type: 'line',
    x0: 40,
    z0: -19,
    x1: 76,
    z1: -19,
    stroke: 'rgba(145, 160, 170, 0.22)',
    lineWidth: 1
  });

  const gravelMesh = new THREE.Mesh(trackGeom(mergeAndDispose(gravelParts)), gravelMat);
  gravelMesh.receiveShadow = true;
  gravelMesh.name = 'Sector7_TrapezoidalRailBallast';
  gravelMesh.updateMatrixWorld(true);
  group.add(gravelMesh);
  navMeshes.push(gravelMesh);

  const sleeperGeom = trackGeom(ensureUV1(new THREE.BoxGeometry(0.28, 0.1, 2.35)));
  const sleepersInst = new THREE.InstancedMesh(sleeperGeom, woodMat, sleeperPositions.length);
  sleepersInst.receiveShadow = true;
  const dummy = new THREE.Object3D();
  for (let i = 0; i < sleeperPositions.length; i++) {
    dummy.position.set(sleeperPositions[i][0], BALLAST_H + 0.015, sleeperPositions[i][1]);
    dummy.rotation.set(0, 0, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    sleepersInst.setMatrixAt(i, dummy.matrix);
  }
  sleepersInst.instanceMatrix.needsUpdate = true;
  sleepersInst.computeBoundingSphere();
  group.add(sleepersInst);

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

  // Perimeter Boundary Containment Concrete Walls with Buttress Pillars
  const perimWalls: Array<[number, number, number, number, number, number]> = [
    [160, 4.6, 1.2, 0, 2.3, -60],
    [160, 4.6, 1.2, 0, 2.3, 60],
    [1.2, 4.6, 120, -80, 2.3, 0],
    [1.2, 4.6, 120, 80, 2.3, 0]
  ];
  for (const [w, h, d, x, y, z] of perimWalls) {
    concreteParts.push(makeWorldTiledBox(w, h, d, x, y, z, 6, 4, 3.6));
  }
  for (let px = -72; px <= 72; px += 16) {
    concreteParts.push(makeWorldTiledBox(1.2, 5.2, 1.8, px, 2.6, -59.6, 6, 4, 3.6));
    concreteParts.push(makeWorldTiledBox(1.2, 5.2, 1.8, px, 2.6, 59.6, 6, 4, 3.6));
  }

  // ZONE A: WEST ANNEX
  const westWalls: Array<[number, number, number, number, number, number]> = [
    [1.0, 4.2, 16, -74, 2.1, 0],
    [14, 4.2, 1.0, -67, 2.1, -16],
    [14, 4.2, 1.0, -67, 2.1, 16],
    [1.0, 3.8, 10, -52, 1.9, 0]
  ];
  for (const [w, h, d, x, y, z] of westWalls) {
    brickParts.push(makeWorldTiledBox(w, h, d, x, y, z, 5, 3, 1.85));
    registerStaticCollider({ cx: x, cy: y, cz: z, hx: w / 2, hy: h / 2, hz: d / 2 }, 'building');
  }
  roofParts.push(makePositionedBox(12, 0.35, 16, -68, 4.35, 0));

  // Overhead Quarantine Checkpoint Gantry Sign at entry to Central Switchyard (1 DC)
  steelParts.push(
    makePositionedBox(0.45, 6.2, 0.45, -45, 3.1, -8.5),
    makePositionedBox(0.45, 6.2, 0.45, -45, 3.1, 8.5),
    makePositionedBox(0.4, 0.45, 17.5, -45, 6.0, 0),
    makeDiagonalStrut(-45, 4.2, -8.5, -45, 6.0, -6.5, 0.16),
    makeDiagonalStrut(-45, 4.2, 8.5, -45, 6.0, 6.5, 0.16)
  );
  registerStaticCollider({ cx: -45, cy: 3.1, cz: -8.5, hx: 0.28, hy: 3.1, hz: 0.28 });
  registerStaticCollider({ cx: -45, cy: 3.1, cz: 8.5, hx: 0.28, hy: 3.1, hz: 0.28 });
  const signTex = trackTex(createQuarantineSignTexture());
  const signMat = trackMat(new THREE.MeshStandardMaterial({ map: signTex, roughness: 0.55, metalness: 0.25 }));
  const signGeom = trackGeom(new THREE.BoxGeometry(0.22, 1.75, 7.2));
  const signMesh = new THREE.Mesh(signGeom, signMat);
  signMesh.position.set(-45, 5.4, 0);
  group.add(signMesh);

  // ZONE B: RED ZONE — INFESTED FREIGHT DEPOT
  const depotWalls: Array<[number, number, number, number, number, number]> = [
    [54, 6.2, 1.2, -6, 3.1, -54],
    [1.2, 6.2, 26, -33, 3.1, -41],
    [1.2, 6.2, 26, 21, 3.1, -41],
    [12, 5.2, 1.1, -27, 2.6, -26],
    [14, 5.2, 1.1, -6, 2.6, -26],
    [12, 5.2, 1.1, 15, 2.6, -26],
    [1.6, 6.0, 1.6, -16, 3.0, -39],
    [1.6, 6.0, 1.6, 4, 3.0, -39]
  ];
  for (const [w, h, d, x, y, z] of depotWalls) {
    brickParts.push(makeWorldTiledBox(w, h, d, x, y, z, 5, 3, 1.85));
    registerStaticCollider({ cx: x, cy: y, cz: z, hx: w / 2, hy: h / 2, hz: d / 2 }, 'building');
  }
  roofParts.push(makePositionedBox(56, 0.35, 11, -6, 6.3, -49));
  roofParts.push(makePositionedBox(56, 0.35, 7, -6, 6.3, -30));
  for (let tx = -30; tx <= 18; tx += 8) {
    steelParts.push(makePositionedBox(0.45, 0.55, 28, tx, 6.0, -40));
  }

  // ZONE C: YELLOW ZONE — PURGE CORPS OUTPOST (Watchtowers + Walkable Sloped Steel Access Ramps + Bunkers)
  const watchtowerPerches: THREE.Vector3[] = [];
  const watchtowerRampProxyParts: THREE.BufferGeometry[] = [];
  for (const wt of watchtowerSpecs) {
    const wx = wt.x;
    const wz = wt.z;
    const dir = wt.rampDir; // -1 = ramp extends West (-X), +1 = ramp extends East (+X)
    const topX = wx + dir * WATCHTOWER_HALF_DECK;
    const footX = topX + dir * WATCHTOWER_RAMP_RUN;
    const x0 = Math.min(footX, topX);
    const x1 = Math.max(footX, topX);
    const y0 = dir === -1 ? 0 : WATCHTOWER_Y;
    const y1 = dir === -1 ? WATCHTOWER_Y : 0;

    watchtowerPerches.push(new THREE.Vector3(wx, WATCHTOWER_Y, wz));

    // Ground concrete plinth + 4 full-height corner steel columns + elevated concrete sniper deck (top at y = 5.25m)
    concreteParts.push(makePositionedBox(5.2, 0.45, 5.2, wx, 0.22, wz));
    for (const [ox, oz] of [[-2.1, -2.1], [2.1, -2.1], [-2.1, 2.1], [2.1, 2.1]]) {
      steelParts.push(makePositionedBox(0.38, 7.85, 0.38, wx + ox, 3.925, wz + oz));
    }
    // Cross-braced lower steel bay struts + full structural X-bracing trusses & canopy knee-braces (0 extra DC!)
    steelParts.push(
      makePositionedBox(4.3, 0.22, 0.22, wx, 2.6, wz - 2.1),
      makePositionedBox(4.3, 0.22, 0.22, wx, 2.6, wz + 2.1),
      makePositionedBox(0.22, 0.22, 4.3, wx - dir * 2.1, 2.6, wz),
      // North face lower & upper X-bracing
      makeDiagonalStrut(wx - 2.1, 0.45, wz - 2.1, wx + 2.1, 2.6, wz - 2.1, 0.13),
      makeDiagonalStrut(wx + 2.1, 0.45, wz - 2.1, wx - 2.1, 2.6, wz - 2.1, 0.13),
      makeDiagonalStrut(wx - 2.1, 2.6, wz - 2.1, wx + 2.1, 5.05, wz - 2.1, 0.13),
      makeDiagonalStrut(wx + 2.1, 2.6, wz - 2.1, wx - 2.1, 5.05, wz - 2.1, 0.13),
      // South face lower & upper X-bracing
      makeDiagonalStrut(wx - 2.1, 0.45, wz + 2.1, wx + 2.1, 2.6, wz + 2.1, 0.13),
      makeDiagonalStrut(wx + 2.1, 0.45, wz + 2.1, wx - 2.1, 2.6, wz + 2.1, 0.13),
      makeDiagonalStrut(wx - 2.1, 2.6, wz + 2.1, wx + 2.1, 5.05, wz + 2.1, 0.13),
      makeDiagonalStrut(wx + 2.1, 2.6, wz + 2.1, wx - 2.1, 5.05, wz + 2.1, 0.13),
      // Opposite-from-ramp flank X-bracing
      makeDiagonalStrut(wx - dir * 2.1, 0.45, wz - 2.1, wx - dir * 2.1, 2.6, wz + 2.1, 0.13),
      makeDiagonalStrut(wx - dir * 2.1, 0.45, wz + 2.1, wx - dir * 2.1, 2.6, wz - 2.1, 0.13),
      makeDiagonalStrut(wx - dir * 2.1, 2.6, wz - 2.1, wx - dir * 2.1, 5.05, wz + 2.1, 0.13),
      makeDiagonalStrut(wx - dir * 2.1, 2.6, wz + 2.1, wx - dir * 2.1, 5.05, wz - 2.1, 0.13),
      // Roof overhang truss fascia beams & angled knee-braces
      makePositionedBox(5.65, 0.22, 0.2, wx, 7.68, wz - 2.65),
      makePositionedBox(5.65, 0.22, 0.2, wx, 7.68, wz + 2.65),
      makePositionedBox(0.2, 0.22, 5.65, wx - 2.65, 7.68, wz),
      makePositionedBox(0.2, 0.22, 5.65, wx + 2.65, 7.68, wz),
      makeDiagonalStrut(wx - 2.1, 6.8, wz - 2.1, wx - 1.1, 7.72, wz - 2.1, 0.12),
      makeDiagonalStrut(wx + 2.1, 6.8, wz - 2.1, wx + 1.1, 7.72, wz - 2.1, 0.12),
      makeDiagonalStrut(wx - 2.1, 6.8, wz + 2.1, wx - 1.1, 7.72, wz + 2.1, 0.12),
      makeDiagonalStrut(wx + 2.1, 6.8, wz + 2.1, wx + 1.1, 7.72, wz + 2.1, 0.12)
    );
    concreteParts.push(makePositionedBox(5.0, 0.3, 5.0, wx, WATCHTOWER_Y - 0.15, wz));

    // Upper steel ballistic parapets + heavy armored top cap rail (0 extra DC!)
    steelParts.push(
      makePositionedBox(5.0, 1.0, 0.24, wx, WATCHTOWER_Y + 0.5, wz - 2.38),
      makePositionedBox(5.0, 1.0, 0.24, wx, WATCHTOWER_Y + 0.5, wz + 2.38),
      makePositionedBox(0.24, 1.0, 5.0, wx - dir * 2.38, WATCHTOWER_Y + 0.5, wz),
      makePositionedBox(5.2, 0.12, 0.34, wx, WATCHTOWER_Y + 1.02, wz - 2.38),
      makePositionedBox(5.2, 0.12, 0.34, wx, WATCHTOWER_Y + 1.02, wz + 2.38),
      makePositionedBox(0.34, 0.12, 5.2, wx - dir * 2.38, WATCHTOWER_Y + 1.02, wz),
      // Short corner parapet returns flanking the 3.0m wide ramp entrance
      makePositionedBox(0.24, 1.0, 0.96, wx + dir * 2.38, WATCHTOWER_Y + 0.5, wz - 2.02),
      makePositionedBox(0.24, 1.0, 0.96, wx + dir * 2.38, WATCHTOWER_Y + 0.5, wz + 2.02)
    );
    roofParts.push(makePositionedBox(5.6, 0.25, 5.6, wx, 7.85, wz));

    // Walkable sloped steel access ramp deck (exact flush sheared prism + deck transition plate = ZERO top lip overshoot!)
    steelParts.push(
      makeSlopedRampX(x0, y0, x1, y1, wz, WATCHTOWER_RAMP_HALF_W * 2, 0.24),
      makePositionedBox(0.24, 0.016, WATCHTOWER_RAMP_HALF_W * 2, topX - dir * 0.1, WATCHTOWER_Y - 0.005, wz)
    );
    watchtowerRampProxyParts.push(
      makeSlopedRampX(x0, y0, x1, y1, wz, WATCHTOWER_RAMP_HALF_W * 2 + 0.08, 0.28),
      makePositionedBox(0.32, 0.08, WATCHTOWER_RAMP_HALF_W * 2 + 0.08, topX - dir * 0.12, WATCHTOWER_Y - 0.04, wz)
    );

    // Structural trestle legs + cross-bracing supporting the sloped steel ramp beneath
    for (const frac of [0.34, 0.68]) {
      const lx = footX - dir * (WATCHTOWER_RAMP_RUN * frac);
      const ly = WATCHTOWER_Y * frac;
      steelParts.push(
        makePositionedBox(0.24, ly, 0.24, lx, ly * 0.5, wz - 1.42),
        makePositionedBox(0.24, ly, 0.24, lx, ly * 0.5, wz + 1.42),
        makePositionedBox(0.22, 0.22, 2.86, lx, ly - 0.35, wz),
        makeDiagonalStrut(lx, 0.2, wz - 1.42, lx, ly - 0.35, wz + 1.42, 0.1),
        makeDiagonalStrut(lx, 0.2, wz + 1.42, lx, ly - 0.35, wz - 1.42, 0.1)
      );
      const trestleH = Math.max(0.3, ly - 0.35);
      registerStaticCollider({ cx: lx, cy: trestleH * 0.5, cz: wz - 1.42, hx: 0.18, hy: trestleH * 0.5, hz: 0.18 });
      registerStaticCollider({ cx: lx, cy: trestleH * 0.5, cz: wz + 1.42, hx: 0.18, hy: trestleH * 0.5, hz: 0.18 });
    }

    // Sloped steel side guardrails + vertical stanchion posts along BOTH ramp flanks (0 extra DC!)
    const RAMP_RAIL_STEPS = 10;
    const deckSealX0 = Math.min(topX, wx + dir * 1.65);
    const deckSealX1 = Math.max(topX, wx + dir * 1.65);
    for (const side of [-1, 1]) {
      const railZ = wz + side * (WATCHTOWER_RAMP_HALF_W + 0.06);
      const colZ = wz + side * (WATCHTOWER_RAMP_HALF_W + 0.1);
      // Solid sloped curb stringer + mid rail + top handrail
      steelParts.push(
        makeSlopedRampX(x0, y0 + 0.14, x1, y1 + 0.14, railZ, 0.14, 0.32),
        makeSlopedRampX(x0, y0 + 0.56, x1, y1 + 0.56, railZ, 0.08, 0.08),
        makeSlopedRampX(x0, y0 + 1.02, x1, y1 + 1.02, railZ, 0.1, 0.1)
      );
      for (let s = 0; s <= 5; s++) {
        const frac = s / 5;
        const px = footX - dir * (WATCHTOWER_RAMP_RUN * frac);
        const py = WATCHTOWER_Y * frac;
        steelParts.push(makePositionedBox(0.1, 1.04, 0.1, px, py + 0.52, railZ));
      }

      // Stepped waist-high ramp rail colliders (vaultable/jumpable at any point along the ramp) + under-ramp skirt
      for (let s = 0; s < RAMP_RAIL_STEPS; s++) {
        const f0 = s / RAMP_RAIL_STEPS;
        const f1 = (s + 1) / RAMP_RAIL_STEPS;
        const sx0 = footX - dir * (WATCHTOWER_RAMP_RUN * f0);
        const sx1 = footX - dir * (WATCHTOWER_RAMP_RUN * f1);
        const segCx = (sx0 + sx1) * 0.5;
        const segHx = Math.abs(sx1 - sx0) * 0.5 + 0.04;
        const yLow = WATCHTOWER_Y * f0;
        const yMid = WATCHTOWER_Y * ((f0 + f1) * 0.5);
        const railBottom = Math.max(0, yLow - 0.05);
        const railTop = yMid + 1.02;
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
      // Solid under-deck seal overlapping inset base cleanly (top at y = 4.40m -> below 5.25m deck)
      registerStaticCollider({
        cx: (deckSealX0 + deckSealX1) * 0.5,
        cy: 2.2,
        cz: colZ,
        hx: (deckSealX1 - deckSealX0) * 0.5,
        hy: 2.2,
        hz: 0.16
      });
      watchtowerRampProxyParts.push(
        makeSlopedRampX(
          x0,
          y0 + 0.92,
          x1,
          y1 + 0.92,
          wz + side * (WATCHTOWER_RAMP_HALF_W + 0.08),
          0.2,
          1.15
        )
      );
    }

    // Inset under-deck base collider (top at y = 4.40m -> 0.85m below 5.25m deck; inset 0.85m from ramp top so climbers NEVER snag!)
    registerStaticCollider({
      cx: wx - dir * 0.45,
      cy: 2.2,
      cz: wz,
      hx: 2.1,
      hy: 2.2,
      hz: 2.55
    });
    // Corner pillar colliders sealing the two ground-level corners flanking the ramp entry
    registerStaticCollider({ cx: wx + dir * 2.08, cy: 2.2, cz: wz - 2.08, hx: 0.46, hy: 2.2, hz: 0.48 });
    registerStaticCollider({ cx: wx + dir * 2.08, cy: 2.2, cz: wz + 2.08, hx: 0.46, hy: 2.2, hz: 0.48 });

    // Upper deck parapet colliders (active at y >= 5.25m, waist-high so players can jump/vault over railings cleanly!)
    registerStaticCollider({ cx: wx, cy: WATCHTOWER_Y + 0.52, cz: wz - 2.42, hx: 2.55, hy: 0.52, hz: 0.18, isWaistHigh: true });
    registerStaticCollider({ cx: wx, cy: WATCHTOWER_Y + 0.52, cz: wz + 2.42, hx: 2.55, hy: 0.52, hz: 0.18, isWaistHigh: true });
    registerStaticCollider({ cx: wx - dir * 2.42, cy: WATCHTOWER_Y + 0.52, cz: wz, hx: 0.18, hy: 0.52, hz: 2.55, isWaistHigh: true });
    registerStaticCollider({ cx: wx + dir * 2.42, cy: WATCHTOWER_Y + 0.52, cz: wz - 2.02, hx: 0.18, hy: 0.52, hz: 0.52, isWaistHigh: true });
    registerStaticCollider({ cx: wx + dir * 2.42, cy: WATCHTOWER_Y + 0.52, cz: wz + 2.02, hx: 0.18, hy: 0.52, hz: 0.52, isWaistHigh: true });

    // Low upper-deck parapet BVH & NavMesh edge carvers (allow shooting cleanly over parapet while fencing NavMesh!)
    watchtowerRampProxyParts.push(
      makePositionedBox(5.0, 0.92, 0.24, wx, WATCHTOWER_Y + 0.46, wz - 2.38),
      makePositionedBox(5.0, 0.92, 0.24, wx, WATCHTOWER_Y + 0.46, wz + 2.38),
      makePositionedBox(0.24, 0.92, 5.0, wx - dir * 2.38, WATCHTOWER_Y + 0.46, wz)
    );

    // Minimap watchtower footprint + gold dashed ramp connector so players immediately spot the sniper access ramp!
    addMinimapRect({ x: wx, z: wz, w: 5.2, h: 5.2, kind: 'watchtower' });
    minimapFeatures.push({
      type: 'line',
      x0: footX,
      z0: wz,
      x1: topX,
      z1: wz,
      stroke: 'rgba(242, 198, 92, 0.92)',
      lineWidth: 2.4,
      dashed: true
    });

    // Elevated tactical sniper cover node on top of watchtower deck facing North over the switchyard
    coverNodes.push({
      position: new THREE.Vector3(wx, WATCHTOWER_Y, wz - 1.45),
      normal: new THREE.Vector3(0, 0, -1),
      isWaistHigh: true
    });
  }

  // Register unified 0-DC BVH & NavMesh proxy for both Watchtower ramps & deck parapets!
  const watchtowerRampProxy = new THREE.Mesh(
    mergeAndDispose(watchtowerRampProxyParts, { ensureUv1: false, nonIndexed: true })
  );
  watchtowerRampProxy.name = 'Sector7_WatchtowerRampProxy';
  watchtowerRampProxy.updateMatrixWorld(true);
  physics.registerBVHMesh(watchtowerRampProxy);
  navMeshes.push(watchtowerRampProxy);
  orphanProxyMeshes.push(watchtowerRampProxy);

  const outpostWalls: Array<[number, number, number, number, number, number]> = [
    [14, 3.2, 1.1, 16, 1.6, 48],
    [1.1, 3.2, 10, 9, 1.6, 43],
    [1.1, 3.2, 10, 23, 1.6, 43],
    [10, 2.4, 1.0, 6, 1.2, 23],
    [10, 2.4, 1.0, 26, 1.2, 23]
  ];
  for (const [w, h, d, x, y, z] of outpostWalls) {
    concreteParts.push(makePositionedBox(w, h, d, x, y, z));
    registerStaticCollider({ cx: x, cy: y, cz: z, hx: w / 2, hy: h / 2, hz: d / 2 }, 'building');
  }
  roofParts.push(makePositionedBox(15, 0.35, 11, 16, 3.35, 43));

  for (let fx = -10; fx <= 44; fx += 6) {
    steelParts.push(makePositionedCylinder(0.08, 0.08, 3.0, 6, fx, 1.5, 55));
    registerStaticCollider({ cx: fx, cy: 1.5, cz: 55, hx: 0.14, hy: 1.5, hz: 0.14 });
  }

  // =========================================================================
  // ZONE D: CENTRAL SWITCHYARD — 8 CORRUGATED FREIGHT RAILCARS (1 DC + merged BVH/Nav proxy + OBB)
  // =========================================================================
  const railcarSpecs: Array<{ x: number; z: number; ry: number; color: number }> = [
    { x: -34, z: -14, ry: 0, color: 0xb26d5c },
    { x: -6, z: -14, ry: 0.03, color: 0x7692a8 },
    { x: 24, z: -14, ry: -0.02, color: 0x829478 },
    { x: -22, z: -4, ry: 0.02, color: 0x7b909e },
    { x: 10, z: -4, ry: -0.04, color: 0xa4886c },
    { x: -32, z: 6, ry: -0.02, color: 0x828f7e },
    { x: -2, z: 6, ry: 0.05, color: 0xb8725e },
    { x: 26, z: 15, ry: -0.06, color: 0x728a9b }
  ];

  // Upgraded corrugated freight railcar geometry: dense corrugation ribs, ISO corner castings, doors, ladders & bogie wheels (STILL 1 DC!)
  const carParts: THREE.BufferGeometry[] = [
    makePositionedBox(13.5, 3.05, 2.86, 0, 2.15, 0),
    makePositionedBox(14.0, 0.36, 3.16, 0, 0.58, 0),
    makePositionedBox(13.9, 0.24, 3.14, 0, 3.76, 0),
    makePositionedBox(0.35, 3.25, 3.18, -6.68, 2.15, 0),
    makePositionedBox(0.35, 3.25, 3.18, 6.68, 2.15, 0),
    // Recessed sliding boxcar cargo door + overhead track & bottom guide rail
    makePositionedBox(2.6, 2.85, 3.08, 0.0, 2.12, 0),
    makePositionedBox(3.4, 0.14, 3.22, 0.0, 3.58, 0),
    makePositionedBox(3.4, 0.12, 3.2, 0.0, 0.78, 0),
    // Twin heavy steel bogie truck frames + air-brake reservoir underbelly
    makePositionedBox(2.6, 0.42, 2.28, -4.5, 0.36, 0),
    makePositionedBox(2.6, 0.42, 2.28, 4.5, 0.36, 0),
    makePositionedBox(1.8, 0.32, 1.2, 0, 0.46, 0)
  ];
  // Dense vertical container corrugation ribs + roof ribs
  for (let rx = -5.85; rx <= 5.85; rx += 0.9) {
    if (Math.abs(rx) < 1.35) continue;
    carParts.push(makePositionedBox(0.14, 3.02, 3.04, rx, 2.15, 0));
  }
  for (let rx = -5.4; rx <= 5.4; rx += 1.8) {
    carParts.push(makePositionedBox(0.16, 0.09, 3.02, rx, 3.9, 0));
  }
  // 8 ISO corner casting blocks + end door vertical locking rods + front/rear knuckle couplers
  for (const sx of [-1, 1]) {
    carParts.push(
      makePositionedBox(0.55, 0.24, 0.42, sx * 7.12, 0.56, 0), // Heavy knuckle coupler
      makePositionedBox(0.08, 2.85, 0.08, sx * 6.84, 2.15, -0.52),
      makePositionedBox(0.08, 2.85, 0.08, sx * 6.84, 2.15, 0.52)
    );
    for (const sz of [-1, 1]) {
      carParts.push(
        makePositionedBox(0.46, 0.32, 0.46, sx * 6.72, 3.74, sz * 1.42),
        makePositionedBox(0.46, 0.32, 0.46, sx * 6.72, 0.62, sz * 1.42)
      );
    }
  }
  // 8 flanged steel railway bogie wheels (12-seg cylinders resting cleanly on rail top y = 0.20!)
  for (const bx of [-5.3, -3.7, 3.7, 5.3]) {
    carParts.push(
      makePositionedCylinder(0.34, 0.34, 0.16, 12, bx, 0.38, -0.78, Math.PI / 2),
      makePositionedCylinder(0.34, 0.34, 0.16, 12, bx, 0.38, 0.78, Math.PI / 2)
    );
  }
  const mergedRailcarGeom = trackGeom(mergeAndDispose(carParts));
  const railcarInst = new THREE.InstancedMesh(mergedRailcarGeom, railcarSteelMat, railcarSpecs.length);
  railcarInst.castShadow = true;
  railcarInst.receiveShadow = true;
  railcarInst.name = 'Sector7_InstancedRailcars';

  const glbCar07 = assets.instantiatePropFromCache(
    'assets/models/sector7_car07.glb',
    'Sector7_HeroBoxcar_CAR07',
    { castShadow: true, receiveShadow: true }
  );
  if (glbCar07) {
    glbCar07.position.set(-2, 0.14, 6);
    glbCar07.rotation.y = 0.05;
    group.add(glbCar07);
  }

  const railcarProxyParts: THREE.BufferGeometry[] = [];
  for (let i = 0; i < railcarSpecs.length; i++) {
    const c = railcarSpecs[i];
    if (i === 6 && glbCar07) {
      railcarInst.setMatrixAt(i, _sZeroMat);
    } else {
      dummy.position.set(c.x, 0.08, c.z);
      dummy.rotation.set(0, c.ry, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      railcarInst.setMatrixAt(i, dummy.matrix);
    }
    railcarInst.setColorAt(i, _sColor.setHex(c.color));

    // Exact rotated OBB collider
    registerStaticCollider({ cx: c.x, cy: 1.98, cz: c.z, hx: 6.9, hy: 1.9, hz: 1.55, yaw: c.ry }, 'railcar');
    railcarProxyParts.push(makePositionedBox(13.8, 3.7, 3.05, c.x, 1.98, c.z, c.ry));

    // Full-height tactical cover nodes on both railcar flanks
    const cosY = Math.cos(c.ry);
    const sinY = Math.sin(c.ry);
    const sideOffset = 2.25;
    coverNodes.push(
      {
        position: new THREE.Vector3(c.x + sinY * sideOffset, getGroundHeight(c.x + sinY * sideOffset, c.z + cosY * sideOffset), c.z + cosY * sideOffset),
        normal: new THREE.Vector3(sinY, 0, cosY),
        isWaistHigh: false
      },
      {
        position: new THREE.Vector3(c.x - sinY * sideOffset, getGroundHeight(c.x - sinY * sideOffset, c.z - cosY * sideOffset), c.z - cosY * sideOffset),
        normal: new THREE.Vector3(-sinY, 0, -cosY),
        isWaistHigh: false
      }
    );
  }
  minimapFeatures.push({
    type: 'rect',
    x: -2,
    z: 6,
    w: 13.5,
    h: 2.9,
    angle: 0.05,
    fill: 'rgba(52, 211, 153, 0.16)',
    stroke: 'rgba(52, 211, 153, 0.72)',
    lineWidth: 1.1,
    label: 'CAR-07',
    labelColor: '#a7f3d0'
  });
  railcarInst.instanceMatrix.needsUpdate = true;
  if (railcarInst.instanceColor) railcarInst.instanceColor.needsUpdate = true;
  railcarInst.computeBoundingSphere();
  group.add(railcarInst);

  const railcarCollisionProxy = new THREE.Mesh(
    mergeAndDispose(railcarProxyParts, { ensureUv1: false, nonIndexed: true })
  );
  railcarCollisionProxy.name = 'Sector7_RailcarCollisionProxy';
  railcarCollisionProxy.updateMatrixWorld(true);
  physics.registerBVHMesh(railcarCollisionProxy);
  navMeshes.push(railcarCollisionProxy);
  orphanProxyMeshes.push(railcarCollisionProxy);

  // =========================================================================
  // WRECKED MILITARY ARMORED HUMVEES (2 DC + OBB colliders + merged BVH & NavMesh proxy!)
  // =========================================================================
  const vehicleSpecs: Array<[number, number, number]> = [
    [-40, 8.8, 0.32],
    [-12, -21, -0.18],
    [22, 26, 2.82],
    [40, -14, -0.55]
  ];
  const vehicleMetalNor = trackTex(createVehicleMetalNormalTexture());
  const glbHumvee = extractCachedPropMesh(assets, 'assets/models/props/humvee_m1009.glb', {
    targetDepthZ: 4.85,
    offsetY: 0,
    rotY: Math.PI,
    roughnessFloor: 0.52,
    metalnessCap: 0.35
  });
  const humveeMat = glbHumvee
    ? trackMat(glbHumvee.material)
    : trackMat(
        new THREE.MeshStandardMaterial({
          color: 0xffffff,
          vertexColors: true,
          normalMap: vehicleMetalNor,
          normalScale: new THREE.Vector2(0.35, 0.35),
          roughness: 0.66,
          metalness: 0.22
        })
      );
  const humveeInst = new THREE.InstancedMesh(
    trackGeom(glbHumvee ? glbHumvee.geometry : buildArmoredHumveeGeometry()),
    humveeMat,
    vehicleSpecs.length
  );
  humveeInst.castShadow = true;
  humveeInst.receiveShadow = true;

  const amberHazardMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffaa18,
      emissive: 0xff8800,
      emissiveIntensity: 2.0,
      roughness: 0.2
    })
  );
  const hazardParts: THREE.BufferGeometry[] = [];
  const humveeProxyParts: THREE.BufferGeometry[] = [];
  for (let i = 0; i < vehicleSpecs.length; i++) {
    const [vx, vz, vry] = vehicleSpecs[i];
    const baseY = getGroundHeight(vx, vz);
    dummy.position.set(vx, baseY, vz);
    dummy.rotation.set(0, vry, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    humveeInst.setMatrixAt(i, dummy.matrix);

    // Exact rotated OBB collider matching rendered Humvee footprint
    registerStaticCollider({ cx: vx, cy: baseY + 1.05, cz: vz, hx: 1.25, hy: 1.05, hz: 2.4, yaw: vry }, 'barrier');
    humveeProxyParts.push(makePositionedBox(2.4, 2.1, 4.8, vx, baseY + 1.05, vz, vry));

    // Tactical flank cover nodes on both sides of each armored Humvee
    const cosY = Math.cos(vry);
    const sinY = Math.sin(vry);
    const sideOff = 1.95;
    coverNodes.push(
      {
        position: new THREE.Vector3(vx + cosY * sideOff, getGroundHeight(vx + cosY * sideOff, vz - sinY * sideOff), vz - sinY * sideOff),
        normal: new THREE.Vector3(cosY, 0, -sinY),
        isWaistHigh: false
      },
      {
        position: new THREE.Vector3(vx - cosY * sideOff, getGroundHeight(vx - cosY * sideOff, vz + sinY * sideOff), vz + sinY * sideOff),
        normal: new THREE.Vector3(-cosY, 0, sinY),
        isWaistHigh: false
      }
    );
  }
  humveeInst.instanceMatrix.needsUpdate = true;
  humveeInst.computeBoundingSphere();
  group.add(humveeInst);

  // =========================================================================
  // ABANDONED DRAPED CIVILIAN CARS (3 instances along outer yard / parking bays, 1 DC + OBB colliders!)
  // =========================================================================
  const glbCoveredCar = extractCachedPropMesh(assets, 'assets/models/props/covered_car.glb', {
    targetDepthZ: 4.45,
    offsetY: 0,
    trackGeom,
    trackMat,
    colorHex: 0xc2ccd6,
    roughnessFloor: 0.78,
    metalnessCap: 0.12
  });
  if (glbCoveredCar) {
    const coveredCarSpecs: Array<[number, number, number]> = [
      [-58, 34, 0.16],   // SW outer staging parking bay
      [-56, -34, -0.22], // NW outer yard parking bay (14m clear of depot/spawns)
      [58, 32, -0.28]    // SE outer perimeter parking lot
    ];
    const coveredCarInst = new THREE.InstancedMesh(
      glbCoveredCar.geometry,
      glbCoveredCar.material,
      coveredCarSpecs.length
    );
    coveredCarInst.name = 'Sector7_CoveredCarsGLB';
    coveredCarInst.castShadow = true;
    coveredCarInst.receiveShadow = true;
    for (let i = 0; i < coveredCarSpecs.length; i++) {
      const [cx, cz, cry] = coveredCarSpecs[i];
      const baseY = getGroundHeight(cx, cz);
      dummy.position.set(cx, baseY, cz);
      dummy.rotation.set(0, cry, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      coveredCarInst.setMatrixAt(i, dummy.matrix);

      // Exact rotated OBB collider + BVH/NavMesh proxy matching covered_car.glb (1.83m x 1.44m x 4.45m)
      registerStaticCollider({ cx, cy: baseY + 0.72, cz, hx: 0.96, hy: 0.72, hz: 2.26, yaw: cry }, 'barrier');
      humveeProxyParts.push(makePositionedBox(1.92, 1.44, 4.52, cx, baseY + 0.72, cz, cry));

      const cosY = Math.cos(cry);
      const sinY = Math.sin(cry);
      const sideOff = 1.6;
      coverNodes.push(
        {
          position: new THREE.Vector3(cx + cosY * sideOff, baseY, cz - sinY * sideOff),
          normal: new THREE.Vector3(cosY, 0, -sinY),
          isWaistHigh: false
        },
        {
          position: new THREE.Vector3(cx - cosY * sideOff, baseY, cz + sinY * sideOff),
          normal: new THREE.Vector3(-cosY, 0, sinY),
          isWaistHigh: false
        }
      );
    }
    coveredCarInst.instanceMatrix.needsUpdate = true;
    coveredCarInst.computeBoundingSphere();
    group.add(coveredCarInst);
  }

  // =========================================================================
  // SCULPTED SWITCHYARD TERRAIN RELIEF: FREIGHT LOADING DOCKS, RAMPS, STORM DRAINS, BOLLARDS & RUBBLE BERMS (0 EXTRA DC!)
  // =========================================================================
  // 1. West Annex Brick Depot concrete loading curbs & sloped ramps (x in [-51.5..-47.3], h = 0.14m)
  for (const sign of [-1, 1]) {
    const zMid = sign * 10.35;
    concreteParts.push(
      buildBeveledSlabPart(3.0, DOCK_H + 0.02, 10.3, -50.0, DOCK_H * 0.5 - 0.01, zMid, 0.024, 0, 0.34),
      makeSlopedRampX(-48.5, DOCK_H, -47.3, 0, zMid, 10.3, 0.16),
      makeSlopedRampZ(
        sign < 0 ? -5.2 : 4.0,
        sign < 0 ? DOCK_H : 0,
        sign < 0 ? -4.0 : 5.2,
        sign < 0 ? 0 : DOCK_H,
        -50.0,
        3.0,
        0.16
      )
    );
  }
  // 2. North Red Zone Brick Depot freight loading dock apron (z in [-25.45..-23.5], x in [-33..21], h = 0.14m) + sloped doorway ramps
  concreteParts.push(
    buildBeveledSlabPart(54.0, DOCK_H + 0.02, 1.95, -6.0, DOCK_H * 0.5 - 0.01, -24.475, 0.024, 0, 0.32),
    makeSlopedRampX(-34.4, 0, -33.0, DOCK_H, -24.475, 1.95, 0.16),
    makeSlopedRampX(21.0, DOCK_H, 22.4, 0, -24.475, 1.95, 0.16),
    // Two wide sloped freight dock ramps aligned with the depot south openings
    makeSlopedRampZ(-23.5, DOCK_H, -22.2, 0, -17.5, 6.0, 0.16),
    makeSlopedRampZ(-23.5, DOCK_H, -22.2, 0, 5.0, 7.0, 0.16)
  );
  // Stainless freight doorway threshold plates at North Depot openings & West Annex entry
  buildThresholdPlateParts(-17.5, DOCK_H, -25.42, 6.2, 0.85, 'x', steelParts);
  buildThresholdPlateParts(5.0, DOCK_H, -25.42, 7.2, 0.85, 'x', steelParts);
  buildThresholdPlateParts(-51.5, 0, 0, 8.2, 0.9, 'z', steelParts);

  // 3. East Watchtower & Yellow Outpost raised concrete apron (x in [26..36.5], z in [37..47], h = 0.12m) + sloped ramps
  concreteParts.push(
    buildBeveledSlabPart(10.5, APRON_H + 0.02, 10.0, 31.25, APRON_H * 0.5 - 0.01, 42.0, 0.024, 0, 0.34),
    makeSlopedRampX(24.8, 0, 26.0, APRON_H, 42.0, 10.0, 0.14),
    makeSlopedRampZ(35.8, 0, 37.0, APRON_H, 31.25, 10.5, 0.14)
  );

  // 4. Safety pipe bollards flanking Quarantine Gantry, Freight Dock corners & Helipad approaches (with colliders + proxy!)
  const s7Bollards: Array<[number, number]> = [
    [-45.0, -7.2], [-45.0, 7.2],
    [-48.7, -5.4], [-48.7, 5.4],
    [-20.8, -23.7], [-14.2, -23.7], [1.2, -23.7], [8.8, -23.7],
    [45.6, -13.6], [45.6, 9.6], [70.4, -13.6], [70.4, 9.6]
  ];
  for (const [bx, bz] of s7Bollards) {
    const by = getGroundHeight(bx, bz);
    buildSafetyBollardParts(bx, by, bz, 0.96, concreteParts, steelParts);
    registerStaticCollider({ cx: bx, cy: by + 0.48, cz: bz, hx: 0.18, hy: 0.48, hz: 0.18, isWaistHigh: true });
    humveeProxyParts.push(makePositionedBox(0.36, 0.96, 0.36, bx, by + 0.48, bz));
  }

  // 5. Concrete parking wheel-stops in NW, SW, SE parking bays & West Annex staging lot
  for (const wz of [-22, -26, 22, 26]) {
    concreteParts.push(buildParkingWheelStopPart(-62.5, 0, wz, Math.PI * 0.5, 2.0, 0.14));
  }
  concreteParts.push(
    buildParkingWheelStopPart(-58.0, 0, 37.4, 0.16, 2.0, 0.14),
    buildParkingWheelStopPart(-53.5, 0, 37.4, 0.16, 2.0, 0.14),
    buildParkingWheelStopPart(-56.0, 0, -37.4, -0.22, 2.0, 0.14),
    buildParkingWheelStopPart(-51.5, 0, -37.4, -0.22, 2.0, 0.14),
    buildParkingWheelStopPart(58.0, 0, 35.6, -0.28, 2.0, 0.14),
    buildParkingWheelStopPart(63.0, 0, 35.6, -0.28, 2.0, 0.14)
  );

  // 6. Perimeter concrete rubble berms & tire/wreck debris clusters (0 extra DC!)
  const s7RubbleBerms: Array<{ x: number; z: number; span: number; depth: number; h: number; yaw: number; seed: number; solid: boolean }> = [
    // North & South perimeter wall toes
    { x: -64, z: -58.6, span: 6.0, depth: 1.8, h: 0.72, yaw: 0.05, seed: 201, solid: true },
    { x: 42, z: -58.6, span: 6.4, depth: 1.8, h: 0.74, yaw: -0.04, seed: 202, solid: true },
    { x: 70, z: -58.2, span: 5.2, depth: 1.9, h: 0.78, yaw: 0.42, seed: 203, solid: true },
    { x: -62, z: 58.6, span: 6.2, depth: 1.8, h: 0.68, yaw: -0.06, seed: 204, solid: true },
    { x: -24, z: 58.6, span: 5.8, depth: 1.7, h: 0.64, yaw: 0.04, seed: 205, solid: true },
    { x: 64, z: 58.6, span: 6.0, depth: 1.8, h: 0.72, yaw: -0.12, seed: 206, solid: true },
    // West & East perimeter wall toes
    { x: -78.6, z: -38, span: 5.6, depth: 1.6, h: 0.66, yaw: Math.PI * 0.5, seed: 207, solid: true },
    { x: -78.6, z: 38, span: 5.6, depth: 1.6, h: 0.66, yaw: Math.PI * 0.5, seed: 208, solid: true },
    { x: 78.6, z: 12, span: 5.2, depth: 1.5, h: 0.62, yaw: Math.PI * 0.5, seed: 209, solid: true },
    { x: 78.6, z: 42, span: 5.8, depth: 1.6, h: 0.68, yaw: Math.PI * 0.5, seed: 210, solid: true },
    // Wrecked Humvee crash rubble & Red Zone depot corner spall
    { x: -34.2, z: -26.2, span: 3.2, depth: 1.2, h: 0.46, yaw: 0.25, seed: 211, solid: true },
    { x: 22.4, z: -26.2, span: 3.0, depth: 1.2, h: 0.44, yaw: -0.28, seed: 212, solid: true }
  ];
  for (const rb of s7RubbleBerms) {
    const by = getGroundHeight(rb.x, rb.z);
    buildRubbleBermParts(rb.x, by, rb.z, rb.span, rb.depth, rb.h, rb.yaw, rb.seed, concreteParts, steelParts);
    if (rb.solid) {
      registerStaticCollider({
        cx: rb.x,
        cy: by + rb.h * 0.45,
        cz: rb.z,
        hx: rb.span * 0.46,
        hy: rb.h * 0.45,
        hz: rb.depth * 0.46,
        yaw: rb.yaw,
        isWaistHigh: true
      });
      humveeProxyParts.push(makePositionedBox(rb.span * 0.92, rb.h * 0.9, rb.depth * 0.92, rb.x, by + rb.h * 0.45, rb.z, rb.yaw));
    }
  }

  if (hazardParts.length > 0) {
    const hazardMesh = new THREE.Mesh(trackGeom(mergeAndDispose(hazardParts, { ensureUv1: false })), amberHazardMat);
    group.add(hazardMesh);
  }

  const humveeCollisionProxy = new THREE.Mesh(
    mergeAndDispose(humveeProxyParts, { ensureUv1: false, nonIndexed: true })
  );
  humveeCollisionProxy.name = 'Sector7_HumveeCollisionProxy';
  humveeCollisionProxy.updateMatrixWorld(true);
  physics.registerBVHMesh(humveeCollisionProxy);
  navMeshes.push(humveeCollisionProxy);
  orphanProxyMeshes.push(humveeCollisionProxy);

  // =========================================================================
  // ZONE E: EAST EXTRACTION POINT — ILLUMINATED CONCRETE HELIPAD + RAMPS + STORM DRAINS + ROAD MARKINGS
  // =========================================================================
  concreteParts.push(
    makePositionedBox(24, 0.35, 24, helipadCenter.x, 0.175, helipadCenter.z),
    // Sloped concrete helipad access ramps (West-South clearing crate at (43.8,-1), North & South)
    makeSlopedRampX(44.6, 0, 46.0, 0.35, 1.8, 4.0, 0.18),
    makeSlopedRampZ(-15.6, 0, -14.0, 0.35, 58.0, 6.0, 0.18),
    makeSlopedRampZ(10.0, 0.35, 11.6, 0, 58.0, 6.0, 0.18)
  );
  // Beveled roadside concrete curbs framing the central EVAC lane & helipad approach (0 extra DC!)
  concreteParts.push(
    buildBeveledSlabPart(18, 0.16, 0.34, -32, 0.08, -1.6, 0.025, 0, 0.36),
    buildBeveledSlabPart(18, 0.16, 0.34, -32, 0.08, 3.6, 0.025, 0, 0.36),
    buildBeveledSlabPart(18, 0.16, 0.34, 18, 0.08, -1.6, 0.025, 0, 0.36),
    buildBeveledSlabPart(18, 0.16, 0.34, 18, 0.08, 3.6, 0.025, 0, 0.36)
  );
  // Recessed cast-iron storm drain grates along central asphalt EVAC roadway gutters & cross-channels (0 extra DC!)
  for (const dx of [-36, -26, -10, 11, 22, 33]) {
    buildDrainageGrateParts(dx, 0, -1.10, 3.2, 0.50, 'x', steelParts);
    buildDrainageGrateParts(dx, 0, 3.10, 3.2, 0.50, 'x', steelParts);
  }
  buildDrainageGrateParts(-41.5, 0, 1.0, 4.4, 0.56, 'z', steelParts);
  buildDrainageGrateParts(39.0, 0, 1.0, 4.4, 0.56, 'z', steelParts);
  // Helipad perimeter storm drain grates along East/North/South edges
  buildDrainageGrateParts(70.55, 0, -6.5, 7.2, 0.52, 'z', steelParts);
  buildDrainageGrateParts(70.55, 0, 2.5, 7.2, 0.52, 'z', steelParts);

  const padMarkMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xe2b432,
      emissive: 0x4a3908,
      emissiveIntensity: 0.32,
      roughness: 0.78,
      metalness: 0.04,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2
    })
  );
  const markParts: THREE.BufferGeometry[] = [
    // Yellow H on Helipad (crossbar trimmed cleanly to 4.1m between ±2.6m uprights -> ZERO self-overlap!)
    makePositionedBox(1.1, 0.012, 8.0, helipadCenter.x - 2.6, 0.356, helipadCenter.z),
    makePositionedBox(1.1, 0.012, 8.0, helipadCenter.x + 2.6, 0.356, helipadCenter.z),
    makePositionedBox(4.1, 0.012, 1.1, helipadCenter.x, 0.356, helipadCenter.z),
    // Outer border (N/S strips trimmed cleanly between E/W inner edges -> ZERO corner self-overlap!)
    makePositionedBox(19.55, 0.012, 0.45, helipadCenter.x, 0.356, helipadCenter.z - 10),
    makePositionedBox(19.55, 0.012, 0.45, helipadCenter.x, 0.356, helipadCenter.z + 10),
    makePositionedBox(0.45, 0.012, 20.45, helipadCenter.x - 10, 0.356, helipadCenter.z),
    makePositionedBox(0.45, 0.012, 20.45, helipadCenter.x + 10, 0.356, helipadCenter.z)
  ];
  // Merge Central Switchyard yellow EVAC road lane dashes into padMarksMesh (flush 8mm + polygonOffset = ZERO Z-fight!)
  for (let lx = -44; lx <= 38; lx += 6.5) {
    markParts.push(makePositionedBox(3.4, 0.008, 0.22, lx, 0.005, 1.0));
  }
  const padMarksMesh = new THREE.Mesh(trackGeom(mergeAndDispose(markParts, { ensureUv1: false })), padMarkMat);
  padMarksMesh.receiveShadow = true;
  group.add(padMarksMesh);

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
  for (let bx = -10.5; bx <= 10.5; bx += 7) {
    for (const bz of [-10.5, 10.5]) {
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
      color: 0xff2e24,
      emissive: 0xff2218,
      emissiveIntensity: 1.85,
      roughness: 0.22
    })
  );
  const redBeaconParts: THREE.BufferGeometry[] = [];
  for (const [rx, rz] of [[-21, -25.4], [9, -25.4], [-32.4, -28]]) {
    // Compact caged cylindrical lens + dark steel mounting collar (replaces bare 8-seg floating sphere!)
    redBeaconParts.push(makePositionedCylinder(0.085, 0.105, 0.16, 12, rx, 4.35, rz));
    steelParts.push(
      makePositionedCylinder(0.12, 0.12, 0.055, 12, rx, 4.46, rz),
      makePositionedCylinder(0.115, 0.125, 0.045, 12, rx, 4.25, rz)
    );
  }
  const redBeaconsMesh = new THREE.Mesh(
    trackGeom(mergeAndDispose(redBeaconParts, { ensureUv1: false })),
    redBeaconMat
  );
  group.add(redBeaconsMesh);
  beaconMeshes.push(redBeaconsMesh);

  // =========================================================================
  // INSTANCED WAIST-HIGH COVER: 18 CONCRETE JERSEY BARRIERS (2 DC + BVH + NavMesh + OBB + CoverNodes)
  // =========================================================================
  const barrierSpecs: Array<[number, number, number]> = [
    [-58, -7, 0.15], [-58, 7, -0.15], [-46, -2, Math.PI / 2],
    [-40, -21, 0], [-18, -20, 0.1], [14, -20, -0.1],
    [-14, 1, 0], [22, 2, 0.08], [-20, 14, 0], [6, 15, -0.05],
    [-8, 25, 0.2], [16, 22, 0], [36, 25, -0.22], [16, 33, 0],
    [43, -9, Math.PI / 2], [43, 5, Math.PI / 2], [48, -14, 0.15], [48, 12, -0.15]
  ];
  const glbBarrier = extractCachedPropMesh(assets, 'assets/models/props/concrete_barrier.glb', {
    targetWidthX: 3.4,
    targetHeightY: 1.12,
    targetDepthZ: 0.82,
    offsetY: 0,
    roughnessFloor: 0.72,
    metalnessCap: 0.15
  });
  const barrierGeom = trackGeom(glbBarrier ? glbBarrier.geometry : buildJerseyBarrierGeometry(3.4));
  const barrierMat = glbBarrier ? trackMat(glbBarrier.material) : concreteMat;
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

  const barrierProxyParts: THREE.BufferGeometry[] = [];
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

    // Exact rotated OBB waist-high collider
    registerStaticCollider(
      {
        cx: bx,
        cy: baseY + 0.56,
        cz: bz,
        hx: 1.72,
        hy: 0.56,
        hz: 0.44,
        yaw: bry,
        isWaistHigh: true
      },
      'barrier'
    );

    // World-space barrier proxy box for BVH bullets/sightlines AND navcat obstacle carving
    barrierProxyParts.push(makePositionedBox(3.4, 1.12, 0.84, bx, baseY + 0.56, bz, bry));

    // Normal across barrier thickness (local +Z rotated by bry = (sin(bry), 0, cos(bry)))
    const sinY = Math.sin(bry);
    const cosY = Math.cos(bry);

    // Off-mesh vault link endpoints pushed cleanly outside carved barrier footprint (±2.1m)
    const nxVault = sinY * 2.1;
    const nzVault = cosY * 2.1;
    const startX = bx - nxVault;
    const startZ = bz - nzVault;
    const endX = bx + nxVault;
    const endZ = bz + nzVault;
    vaultLinks.push({
      start: [startX, getGroundHeight(startX, startZ) + 0.1, startZ],
      end: [endX, getGroundHeight(endX, endZ) + 0.1, endZ],
      kind: 'vault',
      radius: 1.5
    });

    // Waist-high tactical cover nodes on BOTH faces of every jersey barrier
    const coverDist = 1.05;
    coverNodes.push(
      {
        position: new THREE.Vector3(bx + sinY * coverDist, getGroundHeight(bx + sinY * coverDist, bz + cosY * coverDist), bz + cosY * coverDist),
        normal: new THREE.Vector3(sinY, 0, cosY),
        isWaistHigh: true
      },
      {
        position: new THREE.Vector3(bx - sinY * coverDist, getGroundHeight(bx - sinY * coverDist, bz - cosY * coverDist), bz - cosY * coverDist),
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
    // Real Poly Haven barrier has weathered concrete relief & lift loops — skip boxy stripe overlay to save 1 DC
    group.add(barriersInst);
  } else {
    group.add(barriersInst, stripeInst);
  }

  const barriersCollisionProxy = new THREE.Mesh(
    mergeAndDispose(barrierProxyParts, { ensureUv1: false, nonIndexed: true })
  );
  barriersCollisionProxy.name = 'Sector7_BarriersCollisionProxy';
  barriersCollisionProxy.updateMatrixWorld(true);
  physics.registerBVHMesh(barriersCollisionProxy);
  navMeshes.push(barriersCollisionProxy);
  orphanProxyMeshes.push(barriersCollisionProxy);

  // =========================================================================
  // DESTRUCTIBLE EXPLOSIVE OIL BARRELS (12) + BREAKABLE SUPPLY CRATES (11)
  // =========================================================================
  const barrelCoords: Array<[number, number]> = [
    [-55, -12], [-54, -11.2], [-30, -25], [-12, -31], [11, -33],
    [-25, -8], [4, -9], [18, 9], [-8, 18], [28, 30], [44, 15], [52, -17]
  ];
  const glbBarrel = extractCachedPropMesh(assets, 'assets/models/props/oil_barrel.glb', {
    targetWidthX: 0.74,
    targetHeightY: 1.05,
    targetDepthZ: 0.74,
    offsetY: -0.525,
    roughnessFloor: 0.45,
    metalnessCap: 0.48
  });
  const barrelGeom = trackGeom(glbBarrel ? glbBarrel.geometry : buildRibbedSteelDrumGeometry(0.37, 1.05));
  const barrelMat = glbBarrel ? trackMat(glbBarrel.material) : rustSteelMat;
  const barrelInst = new THREE.InstancedMesh(barrelGeom, barrelMat, barrelCoords.length);
  barrelInst.castShadow = false;
  barrelInst.receiveShadow = true;

  const propsNavParts: THREE.BufferGeometry[] = [];
  const fireBarrelIndices = [0, 3, 5, 7, 8, 11];
  const fireBarrelSlotByBarrelIndex = new Map<number, number>();
  const fireBarrelAlive: boolean[] = new Array(fireBarrelIndices.length).fill(true);
  for (let f = 0; f < fireBarrelIndices.length; f++) {
    fireBarrelSlotByBarrelIndex.set(fireBarrelIndices[f], f);
  }

  for (let i = 0; i < barrelCoords.length; i++) {
    const [x, z] = barrelCoords[i];
    const baseY = getGroundHeight(x, z);
    dummy.position.set(x, baseY + 0.525, z);
    dummy.rotation.set(0, i * 0.9, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    barrelInst.setMatrixAt(i, dummy.matrix);
    // Bold red volatile drums so players recognize shootable explosive hazards immediately
    const isBurning = fireBarrelSlotByBarrelIndex.has(i);
    barrelInst.setColorAt(i, _sColor.setHex(isBurning ? 0xd43624 : 0xb82e22));

    const colliderIndex = registerStaticCollider({
      cx: x,
      cy: baseY + 0.525,
      cz: z,
      hx: 0.42,
      hy: 0.525,
      hz: 0.42,
      isWaistHigh: true,
      label: `sector7_barrel_${i}`
    });

    const id = `sector7_barrel_${i}`;
    const prop: DestructibleProp = {
      id,
      kind: 'barrel',
      position: new THREE.Vector3(x, baseY + 0.525, z),
      radius: 0.46,
      height: 1.05,
      hp: 40,
      maxHp: 40,
      alive: true,
      instanceIndex: i,
      mesh: barrelInst,
      colliderIndex,
      explosive: true,
      blastRadius: 6.5,
      blastDamage: 185
    };
    destructibles.push(prop);
    destructibleById.set(id, prop);

    // Per-barrel non-indexed BVH collision proxy (removed cleanly when detonated!)
    const rawBarrelBox = makePositionedBox(0.78, 1.06, 0.78, x, baseY + 0.53, z);
    const niBarrelBox = rawBarrelBox.toNonIndexed();
    rawBarrelBox.dispose();
    const barrelBvh = new THREE.Mesh(niBarrelBox);
    barrelBvh.userData.destructibleId = id;
    barrelBvh.updateMatrixWorld(true);
    physics.registerBVHMesh(barrelBvh);
    destructibleBvhById.set(id, barrelBvh);
    orphanProxyMeshes.push(barrelBvh);

    propsNavParts.push(makePositionedBox(0.84, 1.08, 0.84, x, baseY + 0.54, z));
  }
  barrelInst.instanceMatrix.needsUpdate = true;
  if (barrelInst.instanceColor) barrelInst.instanceColor.needsUpdate = true;
  barrelInst.computeBoundingSphere();
  group.add(barrelInst);

  const crateCoords: Array<[number, number, number]> = [
    [-64, -5, 0.1], [-64, 6, -0.2], [-22, -34, 0.3], [6, -34, -0.15],
    [-10, -10, 0.2], [16, -9, -0.1], [-16, 10, 0.4], [14, 38, 0],
    [30, 34, 0.25], [43.8, -1.0, 0.12], [50.2, 8.8, -0.15]
  ];
  const glbCrate = extractCachedPropMesh(assets, 'assets/models/props/military_crate.glb', {
    targetWidthX: 1.45,
    targetHeightY: 1.05,
    targetDepthZ: 1.15,
    offsetY: -0.525,
    roughnessFloor: 0.65,
    metalnessCap: 0.22
  });
  const crateGeom = trackGeom(glbCrate ? glbCrate.geometry : buildFramedMilitaryCrateGeometry(1.45, 1.05, 1.15));
  const crateMat = glbCrate ? trackMat(glbCrate.material) : woodMat;
  const crateInst = new THREE.InstancedMesh(crateGeom, crateMat, crateCoords.length);
  crateInst.castShadow = !detectMobileDevice();
  crateInst.receiveShadow = true;
  for (let i = 0; i < crateCoords.length; i++) {
    const [x, z, ry] = crateCoords[i];
    const baseY = getGroundHeight(x, z);
    const cy = baseY + 0.525;
    dummy.position.set(x, cy, z);
    dummy.rotation.set(0, ry, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    crateInst.setMatrixAt(i, dummy.matrix);

    const colliderIndex = registerStaticCollider({
      cx: x,
      cy,
      cz: z,
      hx: 0.74,
      hy: 0.525,
      hz: 0.6,
      yaw: ry,
      isWaistHigh: true,
      label: `sector7_crate_${i}`
    });

    const id = `sector7_crate_${i}`;
    const prop: DestructibleProp = {
      id,
      kind: 'crate',
      position: new THREE.Vector3(x, cy, z),
      radius: 0.88,
      height: 1.05,
      hp: 55,
      maxHp: 55,
      alive: true,
      instanceIndex: i,
      mesh: crateInst,
      colliderIndex,
      explosive: false
    };
    destructibles.push(prop);
    destructibleById.set(id, prop);

    // Per-crate rotated non-indexed BVH collision proxy (removed cleanly when shattered!)
    const rawCrateBox = makePositionedBox(1.46, 1.06, 1.16, x, baseY + 0.53, z, ry);
    const niCrateBox = rawCrateBox.toNonIndexed();
    rawCrateBox.dispose();
    const crateBvh = new THREE.Mesh(niCrateBox);
    crateBvh.userData.destructibleId = id;
    crateBvh.updateMatrixWorld(true);
    physics.registerBVHMesh(crateBvh);
    destructibleBvhById.set(id, crateBvh);
    orphanProxyMeshes.push(crateBvh);

    propsNavParts.push(makePositionedBox(1.48, 1.08, 1.18, x, baseY + 0.54, z, ry));
  }
  crateInst.instanceMatrix.needsUpdate = true;
  crateInst.computeBoundingSphere();
  group.add(crateInst);

  // =========================================================================
  // EN2500 FIELD GENERATORS (2 instances near floodlight towers / checkpoint, 1 DC + OBB colliders!)
  // =========================================================================
  const glbGenerator = extractCachedPropMesh(assets, 'assets/models/props/generator.glb', {
    targetWidthX: 1.25,
    offsetY: 0,
    trackGeom,
    trackMat,
    roughnessFloor: 0.45,
    metalnessCap: 0.48
  });
  if (glbGenerator) {
    const generatorSpecs: Array<[number, number, number]> = [
      [-42.1, -18.2, 0.24], // Beside West Checkpoint floodlight tower (-44, -18)
      [30.2, 25.4, -0.35]   // Beside Yellow Outpost floodlight tower (32, 24)
    ];
    const generatorInst = new THREE.InstancedMesh(
      glbGenerator.geometry,
      glbGenerator.material,
      generatorSpecs.length
    );
    generatorInst.name = 'Sector7_FieldGeneratorsGLB';
    generatorInst.castShadow = false;
    generatorInst.receiveShadow = true;
    const genBvhParts: THREE.BufferGeometry[] = [];
    for (let i = 0; i < generatorSpecs.length; i++) {
      const [gx, gz, gry] = generatorSpecs[i];
      dummy.position.set(gx, 0, gz);
      dummy.rotation.set(0, gry, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      generatorInst.setMatrixAt(i, dummy.matrix);

      registerStaticCollider(
        { cx: gx, cy: 0.45, cz: gz, hx: 0.65, hy: 0.45, hz: 0.46, yaw: gry, isWaistHigh: true },
        'barrier'
      );
      genBvhParts.push(makePositionedBox(1.3, 0.9, 0.92, gx, 0.45, gz, gry));
      propsNavParts.push(makePositionedBox(1.36, 0.94, 0.98, gx, 0.47, gz, gry));
    }
    generatorInst.instanceMatrix.needsUpdate = true;
    generatorInst.computeBoundingSphere();
    group.add(generatorInst);

    const genBvhProxy = new THREE.Mesh(
      mergeAndDispose(genBvhParts, { ensureUv1: false, nonIndexed: true })
    );
    genBvhProxy.name = 'Sector7_GeneratorCollisionProxy';
    genBvhProxy.updateMatrixWorld(true);
    physics.registerBVHMesh(genBvhProxy);
    orphanProxyMeshes.push(genBvhProxy);
  }

  const propsNavProxy = new THREE.Mesh(
    mergeAndDispose(propsNavParts, { ensureUv1: false, nonIndexed: true })
  );
  propsNavProxy.name = 'Sector7_PropsNavProxy';
  propsNavProxy.updateMatrixWorld(true);
  navMeshes.push(propsNavProxy);
  orphanProxyMeshes.push(propsNavProxy);

  // =========================================================================
  // SHOOTABLE FLOODLIGHT TOWERS (5 individual shootable beams + pooled lamp heads & halos!)
  // =========================================================================
  const lightTowers: Array<[number, number, number]> = [
    [-44, -18, 0xffdfb0],
    [2, 24, 0xffcf88],
    [32, 24, 0xffcf88],
    [45, -15, 0xcce8ff],
    [70, 12, 0xcce8ff]
  ];

  const lampHeadMat = trackMat(new THREE.MeshBasicMaterial({ color: 0xfff5db }));
  const lampHeadGeom = trackGeom(new THREE.BoxGeometry(1.45, 0.26, 0.45));
  const lampHeadInst = new THREE.InstancedMesh(lampHeadGeom, lampHeadMat, lightTowers.length);

  const warmBeamMat = trackMat(createVolumetricBeamMaterial(0xffdfa8, 0.22, useNodeMaterials));
  const coolBeamMat = trackMat(createVolumetricBeamMaterial(0xcce8ff, 0.22, useNodeMaterials));
  const floodConeGeom = trackGeom(new THREE.CylinderGeometry(0.55, 5.6, 9.0, 20, 1, true));
  floodConeGeom.translate(0, -4.5, 0);

  const HELIPAD_HALO_OFFSET = 0; // 8 instances [0..7]
  const LAMP_HALO_OFFSET = helipadHaloPositions.length; // 5 instances [8..12]
  const FIRE_GLOW_OFFSET = LAMP_HALO_OFFSET + lightTowers.length; // 6 * 3 = 18 instances [13..30]
  const CHOPPER_GLOW_OFFSET = FIRE_GLOW_OFFSET + fireBarrelIndices.length * 3; // 4 instances [31..34]
  const TERMINAL_GLOW_OFFSET = CHOPPER_GLOW_OFFSET + 4; // 3 instances [35..37]
  const GATE_GLOW_OFFSET = TERMINAL_GLOW_OFFSET + 3; // 2 instances [38..39]
  const TOTAL_GLOW_INSTANCES = GATE_GLOW_OFFSET + 2;

  for (let i = 0; i < lightTowers.length; i++) {
    const [lx, lz, colHex] = lightTowers[i];
    // Concrete anchor plinth + tapered mast + cross-arm knee-braces (0 extra DC!)
    concreteParts.push(makePositionedBox(0.95, 0.55, 0.95, lx, 0.275, lz));
    steelParts.push(
      makePositionedCylinder(0.14, 0.22, 9.2, 8, lx, 4.6, lz),
      makePositionedBox(1.9, 0.22, 0.36, lx, 9.18, lz),
      makeDiagonalStrut(lx, 8.2, lz, lx - 0.85, 9.15, lz, 0.08),
      makeDiagonalStrut(lx, 8.2, lz, lx + 0.85, 9.15, lz, 0.08)
    );
    // Stacked colliders: concrete anchor plinth (y = 0..0.55m) + slim tapered steel mast (y = 0.55..9.2m)
    registerStaticCollider({ cx: lx, cy: 0.275, cz: lz, hx: 0.48, hy: 0.275, hz: 0.48 });
    registerStaticCollider({ cx: lx, cy: 4.875, cz: lz, hx: 0.22, hy: 4.325, hz: 0.22 });

    dummy.position.set(lx, 9.05, lz);
    dummy.rotation.set(0, 0, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    lampHeadInst.setMatrixAt(i, dummy.matrix);

    const beamMat = colHex === 0xcce8ff ? coolBeamMat : warmBeamMat;
    const beamMesh = new THREE.Mesh(floodConeGeom, beamMat);
    beamMesh.position.set(lx, 9.05, lz);
    beamMesh.name = `Sector7_FloodBeam_${i}`;
    group.add(beamMesh);

    const lightId = `sector7_light_${i}`;
    const light: ShootableLight = {
      id: lightId,
      position: new THREE.Vector3(lx, 9.05, lz),
      alive: true,
      beamMesh,
      haloIndex: LAMP_HALO_OFFSET + i,
      radius: 1.25
    };
    shootableLights.push(light);
    lightById.set(lightId, light);
    lightIndexById.set(lightId, i);
  }
  lampHeadInst.instanceMatrix.needsUpdate = true;
  lampHeadInst.computeBoundingSphere();
  group.add(lampHeadInst);

  // =========================================================================
  // POOLED BILLBOARD INSTANCEDMESHES (Collapses 49 un-instanced sprites/fire planes -> 2 DC!)
  // =========================================================================
  const billboardGeom = trackGeom(createIsotropicBillboardGeometry());

  // Pool 1: Additive Glow & Flame Billboards (1 DC for helipad halos + lamp halos + fire flames + chopper nav lights + terminals + gate)
  const glowTex = trackTex(createRadialGlowTexture('rgba(255,255,255,0.96)', 'rgba(255,235,205,0.22)'));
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
  glowFlameInst.name = 'Sector7_PooledGlowFlameBillboards';
  glowFlameInst.frustumCulled = false;

  // Assign static per-instance tint colors
  for (let i = 0; i < helipadHaloPositions.length; i++) {
    glowFlameInst.setColorAt(HELIPAD_HALO_OFFSET + i, _sColor.setHex(0x32ff76));
  }
  for (let i = 0; i < lightTowers.length; i++) {
    glowFlameInst.setColorAt(LAMP_HALO_OFFSET + i, _sColor.setHex(lightTowers[i][2]));
  }
  for (let f = 0; f < fireBarrelIndices.length; f++) {
    const base = FIRE_GLOW_OFFSET + f * 3;
    glowFlameInst.setColorAt(base, _sColor.setHex(0xff5e14));     // Warm ambient ember glow
    glowFlameInst.setColorAt(base + 1, _sColor.setHex(0xff9c24)); // Tall outer flame tongue
    glowFlameInst.setColorAt(base + 2, _sColor.setHex(0xfff0b0)); // Bright hot flame core
  }
  // Chopper nav/strobe/cabin glow orbs (zero extra DC on the helicopter!)
  glowFlameInst.setColorAt(CHOPPER_GLOW_OFFSET, _sColor.setHex(0xff3b2f));     // Tail strobe
  glowFlameInst.setColorAt(CHOPPER_GLOW_OFFSET + 1, _sColor.setHex(0xff2218)); // Port red nav light
  glowFlameInst.setColorAt(CHOPPER_GLOW_OFFSET + 2, _sColor.setHex(0x22ff66)); // Starboard green nav light
  glowFlameInst.setColorAt(CHOPPER_GLOW_OFFSET + 3, _sColor.setHex(0xff7e30)); // Warm open cabin glow
  glowFlameInst.setColorAt(TERMINAL_GLOW_OFFSET, _sColor.setHex(0xffaa24));
  glowFlameInst.setColorAt(TERMINAL_GLOW_OFFSET + 1, _sColor.setHex(0xff4a24));
  glowFlameInst.setColorAt(TERMINAL_GLOW_OFFSET + 2, _sColor.setHex(0x38e8ff));
  glowFlameInst.setColorAt(GATE_GLOW_OFFSET, _sColor.setHex(0xff2620));
  glowFlameInst.setColorAt(GATE_GLOW_OFFSET + 1, _sColor.setHex(0xff2620));
  if (glowFlameInst.instanceColor) glowFlameInst.instanceColor.needsUpdate = true;
  group.add(glowFlameInst);

  // =========================================================================
  // INTERACTIVE TERMINALS (3) & EAST ARMORED FREIGHT SPUR GATE (1 DC TOTAL!)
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
  const interactiveIndicatorsInst = new THREE.InstancedMesh(indicatorBoxGeom, indicatorMat, 12);
  interactiveIndicatorsInst.name = 'Sector7_InteractiveTerminalAndGateBeacons';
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
      id: 's7_relay_west',
      label: 'Switchyard Track Signal',
      kind: 'relay',
      x: -24.0,
      z: 1.0,
      yaw: Math.PI * 0.5,
      idleColor: 0xffaa24
    },
    {
      id: 's7_scanner_relay',
      label: 'Yellow Zone Bio-Scanner Relay',
      kind: 'relay',
      x: 16.0,
      z: 29.0,
      yaw: Math.PI,
      idleColor: 0xff5226
    },
    {
      id: 's7_rail_switch',
      label: 'East Freight Gate Switch',
      kind: 'terminal',
      x: 46.0,
      z: -23.0,
      yaw: 0,
      idleColor: 0x38e8ff
    }
  ];

  const terminals: ArenaTerminal[] = [];
  for (let i = 0; i < terminalSpecs.length; i++) {
    const ts = terminalSpecs[i];
    const baseY = getGroundHeight(ts.x, ts.z);
    const sinY = Math.sin(ts.yaw);
    const cosY = Math.cos(ts.yaw);

    // Armored steel relay cabinet + recessed display bezel shroud + keypad deck + comms antenna (0 extra DC!)
    steelParts.push(
      makePositionedBox(1.18, 0.14, 0.86, ts.x, baseY + 0.07, ts.z, ts.yaw),
      makePositionedBox(1.1, 1.0, 0.74, ts.x, baseY + 0.48, ts.z, ts.yaw),
      makePositionedBox(1.04, 0.12, 0.36, ts.x + sinY * 0.25, baseY + 1.02, ts.z + cosY * 0.25, ts.yaw),
      makePositionedBox(0.98, 0.76, 0.48, ts.x - sinY * 0.08, baseY + 1.38, ts.z - cosY * 0.08, ts.yaw),
      // Recessed monitor bezel hood framing the screen cleanly (zero naked flat box look!)
      makePositionedBox(0.96, 0.08, 0.26, ts.x + sinY * 0.22, baseY + 1.66, ts.z + cosY * 0.22, ts.yaw),
      makePositionedBox(0.08, 0.58, 0.24, ts.x + sinY * 0.2 - cosY * 0.44, baseY + 1.38, ts.z + cosY * 0.2 + sinY * 0.44, ts.yaw),
      makePositionedBox(0.08, 0.58, 0.24, ts.x + sinY * 0.2 + cosY * 0.44, baseY + 1.38, ts.z + cosY * 0.2 - sinY * 0.44, ts.yaw),
      makePositionedBox(0.14, 2.1, 0.14, ts.x + cosY * 0.46, baseY + 1.05, ts.z - sinY * 0.46, ts.yaw),
      makePositionedCylinder(0.03, 0.05, 1.3, 6, ts.x + cosY * 0.46, baseY + 2.65, ts.z - sinY * 0.46)
    );
    registerStaticCollider({
      cx: ts.x,
      cy: baseY + 0.95,
      cz: ts.z,
      hx: 0.6,
      hy: 0.95,
      hz: 0.46,
      yaw: ts.yaw,
      label: ts.id
    });

    _sPos.set(ts.x + sinY * 0.22, baseY + 1.36, ts.z + cosY * 0.22);
    _sEuler.set(-0.24, ts.yaw, 0, 'YXZ');
    _sQuat.setFromEuler(_sEuler);
    _sScale.set(0.74, 0.44, 0.06);
    _sMat.compose(_sPos, _sQuat, _sScale);
    interactiveIndicatorsInst.setMatrixAt(i, _sMat);
    interactiveIndicatorsInst.setColorAt(i, _sColor.setHex(ts.idleColor));

    _sPos.set(ts.x, baseY + 1.84, ts.z);
    _sEuler.set(0, ts.yaw, 0);
    _sQuat.setFromEuler(_sEuler);
    _sScale.set(0.86, 0.12, 0.16);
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
      radius: 3.6,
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

  // Physical Freight Railcar CAR-07 Medical Override Terminal + Sealed Field Medical Cases at (-2.0, 0, 8.45)
  const car07X = -2.0;
  const car07Z = 8.45;
  const glbCar07Terminal = assets.instantiatePropFromCache(
    'assets/models/sector7_car07.glb',
    'Sector7_CAR07_Terminal',
    { castShadow: true, receiveShadow: true }
  );
  if (glbCar07Terminal) {
    glbCar07Terminal.position.set(car07X, 0, car07Z);
    group.add(glbCar07Terminal);
  } else {
    steelParts.push(
      makePositionedBox(1.06, 0.12, 0.72, car07X, 0.06, car07Z),
      makePositionedBox(0.92, 0.94, 0.56, car07X, 0.47, car07Z),
      makePositionedBox(0.96, 0.10, 0.34, car07X, 0.99, car07Z + 0.18), // Slanted keyboard tray
      makePositionedBox(0.88, 0.64, 0.40, car07X, 1.24, car07Z - 0.06),
      // Recessed beveled armored monitor hood framing the CAR-07 screen cleanly
      makePositionedBox(0.88, 0.08, 0.24, car07X, 1.54, car07Z + 0.14),
      makePositionedBox(0.88, 0.07, 0.22, car07X, 0.98, car07Z + 0.14),
      makePositionedBox(0.08, 0.54, 0.24, car07X - 0.40, 1.26, car07Z + 0.14),
      makePositionedBox(0.08, 0.54, 0.24, car07X + 0.40, 1.26, car07Z + 0.14),
      makePositionedBox(0.10, 1.85, 0.10, car07X + 0.42, 0.92, car07Z - 0.16),
      // Heavy armored floor power conduit cables snaking from CAR-07 kiosk toward the railcar
      makePositionedCylinder(0.025, 0.025, 1.35, 8, car07X - 0.58, 0.024, car07Z - 0.42, Math.PI / 2, 0.28),
      makePositionedCylinder(0.022, 0.022, 1.25, 8, car07X - 0.66, 0.022, car07Z - 0.38, Math.PI / 2, 0.38)
    );
  }
  registerStaticCollider({
    cx: car07X,
    cy: 0.85,
    cz: car07Z,
    hx: 0.54,
    hy: 0.85,
    hz: 0.38,
    label: 's7_car07_console'
  });

  // Grounded 1-DC PBR Sealed Military Medical Pelican Cases & Trauma Field Pack beside CAR-07
  const glbCar07Cases = assets.instantiatePropFromCache(
    'assets/models/sector7_car07.glb',
    'Sector7_CAR07_Cases',
    { castShadow: true, receiveShadow: true }
  );
  if (glbCar07Cases) {
    glbCar07Cases.name = 'Sector7_CAR07_ClaraStandIn';
    glbCar07Cases.position.set(-1.05, 0, 8.35);
    glbCar07Cases.rotation.y = 0.25;
    group.add(glbCar07Cases);
  } else {
    const paintColor = (g: THREE.BufferGeometry, hex: number) => {
      const ni = g.index ? g.toNonIndexed() : g;
      if (ni !== g) g.dispose();
      const cnt = ni.getAttribute('position').count;
      const cols = new Float32Array(cnt * 3);
      _sColor.setHex(hex);
      for (let k = 0; k < cnt; k++) {
        cols[k * 3] = _sColor.r;
        cols[k * 3 + 1] = _sColor.g;
        cols[k * 3 + 2] = _sColor.b;
      }
      ni.setAttribute('color', new THREE.BufferAttribute(cols, 3));
      return ni;
    };
    const caseParts: THREE.BufferGeometry[] = [];
    const addCasePart = (g: THREE.BufferGeometry, px: number, py: number, pz: number, hex: number, rx = 0, ry = 0, rz = 0) => {
      g.rotateX(rx);
      g.rotateY(ry);
      g.rotateZ(rz);
      g.translate(px, py, pz);
      caseParts.push(paintColor(g, hex));
    };
    // Heavy olive-drab Pelican medical supply chest + molded lid ribs + twin titanium snap latches
    addCasePart(new THREE.BoxGeometry(0.68, 0.26, 0.46), 0, 0.13, 0, 0x3b4435);
    addCasePart(new THREE.BoxGeometry(0.70, 0.08, 0.48), 0, 0.29, 0, 0x2c3328);
    addCasePart(new THREE.BoxGeometry(0.06, 0.10, 0.03), -0.18, 0.25, 0.245, 0x7a858d);
    addCasePart(new THREE.BoxGeometry(0.06, 0.10, 0.03), 0.18, 0.25, 0.245, 0x7a858d);
    addCasePart(new THREE.BoxGeometry(0.14, 0.015, 0.14), 0, 0.335, 0, 0xcfd4d8); // Recessed medical badge plate
    addCasePart(new THREE.BoxGeometry(0.09, 0.02, 0.03), 0, 0.34, 0, 0x9b2c25);   // Muted cross H
    addCasePart(new THREE.BoxGeometry(0.03, 0.02, 0.09), 0, 0.34, 0, 0x9b2c25);   // Muted cross V
    // Stacked charcoal armored cryo sample Pelican case + olive canvas trauma field pack leaning beside it
    addCasePart(new THREE.BoxGeometry(0.46, 0.16, 0.34), -0.04, 0.41, -0.02, 0x252b32, 0, 0.18, 0);
    addCasePart(new THREE.BoxGeometry(0.32, 0.42, 0.22), 0.44, 0.21, 0.08, 0x4b533e, -0.18, -0.35, 0);
    addCasePart(new THREE.BoxGeometry(0.34, 0.11, 0.23), 0.44, 0.36, 0.05, 0x383f30, -0.18, -0.35, 0);
    const claraStandinGeom = trackGeom(mergeGeometries(caseParts, false)!);
    for (const cp of caseParts) cp.dispose();
    const claraStandinMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xffffff,
        vertexColors: true,
        roughness: 0.62,
        metalness: 0.24
      })
    );
    const claraStandinMesh = new THREE.Mesh(claraStandinGeom, claraStandinMat);
    claraStandinMesh.name = 'Sector7_CAR07_ClaraStandIn';
    claraStandinMesh.position.set(-1.05, 0, 8.35);
    claraStandinMesh.rotation.y = 0.25;
    claraStandinMesh.castShadow = true;
    claraStandinMesh.receiveShadow = true;
    group.add(claraStandinMesh);
  }

  // CAR-07 recessed screen [10] & muted tactical amber/emerald status beacon [11] (zeroed when GLB terminal mounted!)
  if (glbCar07Terminal) {
    interactiveIndicatorsInst.setMatrixAt(10, _sZeroMat);
    interactiveIndicatorsInst.setMatrixAt(11, _sZeroMat);
  } else {
    _sPos.set(car07X, 1.26, car07Z + 0.145);
    _sEuler.set(-0.18, 0, 0, 'YXZ');
    _sQuat.setFromEuler(_sEuler);
    _sScale.set(0.62, 0.34, 0.04);
    _sMat.compose(_sPos, _sQuat, _sScale);
    interactiveIndicatorsInst.setMatrixAt(10, _sMat);
    interactiveIndicatorsInst.setColorAt(10, _sColor.setHex(0x1b4d3e));

    _sPos.set(car07X, 1.54, car07Z + 0.252);
    _sEuler.set(0, 0, 0);
    _sQuat.setFromEuler(_sEuler);
    _sScale.set(0.22, 0.032, 0.04);
    _sMat.compose(_sPos, _sQuat, _sScale);
    interactiveIndicatorsInst.setMatrixAt(11, _sMat);
    interactiveIndicatorsInst.setColorAt(11, _sColor.setHex(0x8c5a16));
  }

  // East Extraction Rail Spur Armored Blast Gate -> Sektor-9 Foundry (straddling z = -19 tracks, 0 extra DC!)
  const gateArchX = 76.2;
  const gateZ = -19.0;
  const gatePos = new THREE.Vector3(74.2, 0, gateZ);
  // Heavy concrete blast buttresses + recessed tunnel cheeks + jersey wing-walls + concrete bumper bollards
  concreteParts.push(
    makePositionedBox(2.0, 5.4, 1.6, gateArchX, 2.7, gateZ - 4.35),
    makePositionedBox(2.0, 5.4, 1.6, gateArchX, 2.7, gateZ + 4.35),
    makePositionedBox(3.6, 5.2, 0.9, 77.8, 2.6, gateZ - 4.0),
    makePositionedBox(3.6, 5.2, 0.9, 77.8, 2.6, gateZ + 4.0),
    makePositionedBox(3.8, 0.55, 8.9, 77.8, 5.0, gateZ),
    // Angled armored concrete barricade wing-walls channeling the spur into the gate
    makePositionedBox(3.4, 1.35, 0.72, gateArchX - 2.3, 0.675, gateZ - 5.15, 0.32),
    makePositionedBox(3.4, 1.35, 0.72, gateArchX - 2.3, 0.675, gateZ + 5.15, -0.32),
    makePositionedBox(0.55, 1.15, 0.55, gateArchX - 1.25, 0.575, gateZ - 4.1),
    makePositionedBox(0.55, 1.15, 0.55, gateArchX - 1.25, 0.575, gateZ + 4.1)
  );
  // Recessed dark corrugated blast shutter backdrop inside gate tunnel (merged into roofParts -> 0 extra DC!)
  roofParts.push(makePositionedBox(0.35, 4.7, 7.2, 79.15, 2.35, gateZ));
  // Armored overhead gantry truss with diagonal cross-bracing, shutter guide tracks, roller hood & ribbed slats (0 extra DC!)
  steelParts.push(
    makePositionedBox(1.7, 0.95, 10.4, gateArchX, 5.2, gateZ),
    makePositionedBox(0.55, 4.9, 0.55, gateArchX - 0.55, 2.45, gateZ - 3.5),
    makePositionedBox(0.55, 4.9, 0.55, gateArchX - 0.55, 2.45, gateZ + 3.5),
    makePositionedBox(0.38, 0.28, 8.8, gateArchX - 0.6, 6.25, gateZ),
    makePositionedBox(0.28, 1.15, 0.28, gateArchX - 0.6, 5.72, gateZ - 4.1),
    makePositionedBox(0.28, 1.15, 0.28, gateArchX - 0.6, 5.72, gateZ + 4.1),
    makeDiagonalStrut(gateArchX - 0.6, 5.25, gateZ - 4.0, gateArchX - 0.6, 6.22, gateZ - 2.0, 0.12),
    makeDiagonalStrut(gateArchX - 0.6, 5.25, gateZ - 2.0, gateArchX - 0.6, 6.22, gateZ, 0.12),
    makeDiagonalStrut(gateArchX - 0.6, 5.25, gateZ, gateArchX - 0.6, 6.22, gateZ + 2.0, 0.12),
    makeDiagonalStrut(gateArchX - 0.6, 5.25, gateZ + 2.0, gateArchX - 0.6, 6.22, gateZ + 4.0, 0.12),
    // Recessed blast-door roller drum hood & horizontal armored shutter ribs
    makePositionedBox(0.85, 0.72, 7.2, 78.65, 4.42, gateZ),
    makePositionedBox(0.16, 0.14, 7.1, 78.92, 0.75, gateZ),
    makePositionedBox(0.16, 0.14, 7.1, 78.92, 1.5, gateZ),
    makePositionedBox(0.16, 0.14, 7.1, 78.92, 2.25, gateZ),
    makePositionedBox(0.16, 0.14, 7.1, 78.92, 3.0, gateZ),
    makePositionedBox(0.16, 0.14, 7.1, 78.92, 3.75, gateZ)
  );
  registerStaticCollider({ cx: gateArchX, cy: 2.6, cz: gateZ - 4.3, hx: 1.05, hy: 2.6, hz: 0.8 }, 'building');
  registerStaticCollider({ cx: gateArchX, cy: 2.6, cz: gateZ + 4.3, hx: 1.05, hy: 2.6, hz: 0.8 }, 'building');
  minimapFeatures.push({
    type: 'rect',
    x: gatePos.x,
    z: gatePos.z,
    w: 3.2,
    h: 8.2,
    kind: 'courtyard',
    fill: 'rgba(230, 168, 50, 0.20)',
    stroke: 'rgba(230, 168, 50, 0.78)',
    lineWidth: 1.1,
    label: 'SPUR',
    labelColor: 'rgba(248, 232, 180, 0.9)'
  });

  _sQuat.identity();
  _sPos.set(gateArchX - 0.8, 4.95, gateZ);
  _sScale.set(0.34, 0.4, 7.6);
  _sMat.compose(_sPos, _sQuat, _sScale);
  interactiveIndicatorsInst.setMatrixAt(6, _sMat);
  _sPos.set(gateArchX - 0.82, 2.4, gateZ - 3.45);
  _sScale.set(0.24, 4.1, 0.24);
  _sMat.compose(_sPos, _sQuat, _sScale);
  interactiveIndicatorsInst.setMatrixAt(7, _sMat);
  _sPos.set(gateArchX - 0.82, 2.4, gateZ + 3.45);
  _sScale.set(0.24, 4.1, 0.24);
  _sMat.compose(_sPos, _sQuat, _sScale);
  interactiveIndicatorsInst.setMatrixAt(8, _sMat);
  _sPos.set(gateArchX - 1.35, 0.015, gateZ);
  _sScale.set(0.48, 0.03, 6.2);
  _sMat.compose(_sPos, _sQuat, _sScale);
  interactiveIndicatorsInst.setMatrixAt(9, _sMat);
  for (let slot = 6; slot <= 9; slot++) {
    interactiveIndicatorsInst.setColorAt(slot, _sColor.setHex(0xff2620));
  }
  interactiveIndicatorsInst.instanceMatrix.needsUpdate = true;
  if (interactiveIndicatorsInst.instanceColor) interactiveIndicatorsInst.instanceColor.needsUpdate = true;
  group.add(interactiveIndicatorsInst);

  const transitGate: ArenaTransitGate = {
    id: 'sector7_east_gate',
    label: 'ARMORED FREIGHT SPUR → SEKTOR-9 FOUNDRY',
    position: gatePos,
    radius: 4.8,
    targetArenaId: 'sektor9',
    targetLabel: 'SEKTOR-9: INDUSTRIAL FACTORY',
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
      id: 's7_west_annex',
      name: 'WEST ANNEX STAGING',
      subtitle: 'CHECKPOINT ENTRY · DIRECTIVE 9 PERIMETER',
      minX: -79,
      maxX: -44,
      minZ: -59,
      maxZ: 59,
      accentColor: '#94a3b8'
    },
    {
      id: 's7_red_depot',
      name: 'RED ZONE INFESTED FREIGHT DEPOT',
      subtitle: 'BIO-CONTAINMENT BREACH · SPECIMEN TERRITORY',
      minX: -44,
      maxX: 42,
      minZ: -59,
      maxZ: -22,
      accentColor: '#e8453c'
    },
    {
      id: 's7_yellow_outpost',
      name: 'YELLOW ZONE PURGE OUTPOST',
      subtitle: 'AEGIS WATCHTOWERS · LETHAL SWEEP GARRISON',
      minX: -44,
      maxX: 44,
      minZ: 22,
      maxZ: 59,
      accentColor: '#e6a832'
    },
    {
      id: 's7_east_rail_spur',
      name: 'EAST EXTRACTION RAIL SPUR',
      subtitle: 'EVAC-04 HELIPAD & SEKTOR-9 FREIGHT SPUR',
      minX: 42,
      maxX: 79,
      minZ: -59,
      maxZ: 59,
      accentColor: '#32e67c'
    },
    {
      id: 's7_central_switchyard',
      name: 'CENTRAL SWITCHYARD',
      subtitle: 'THREE-WAY CROSSFIRE LANES · RAILCAR CORRIDOR',
      minX: -44,
      maxX: 42,
      minZ: -22,
      maxZ: 22,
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
    introStart: new THREE.Vector3(-56, 17.0, -34),
    introMid: new THREE.Vector3(6, 14.0, 26),
    introEnd: new THREE.Vector3(-49, 4.8, -5.5),
    lookTarget: new THREE.Vector3(2, 2.0, -2),
    gateFocus: new THREE.Vector3(gatePos.x, 2.8, gatePos.z)
  };

  // Pool 2: Rising Dark Smoke Billboards (1 DC for all 6 burning oil drums × 3 drifting smoke puffs)
  const SMOKE_PUFFS_PER_BARREL = 3;
  const smokeTex = trackTex(createSmokePuffTexture());
  const smokeMat = trackMat(
    new THREE.MeshBasicMaterial({
      map: smokeTex,
      color: 0xffffff,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
      side: THREE.DoubleSide
    })
  );
  const smokeInst = new THREE.InstancedMesh(
    billboardGeom,
    smokeMat,
    fireBarrelIndices.length * SMOKE_PUFFS_PER_BARREL
  );
  smokeInst.name = 'Sector7_PooledSmokeBillboards';
  smokeInst.frustumCulled = false;
  group.add(smokeInst);

  // =========================================================================
  // MERGED STATIC STRUCTURAL MESHES (4 DC: brick, concrete, roof, steel)
  // =========================================================================
  const brickMesh = new THREE.Mesh(trackGeom(mergeAndDispose(brickParts)), brickCutawayMat);
  brickMesh.castShadow = true;
  brickMesh.receiveShadow = true;
  brickMesh.name = 'Sector7_BrickWalls';
  brickMesh.updateMatrixWorld(true);
  group.add(brickMesh);
  physics.registerBVHMesh(brickMesh);
  navMeshes.push(brickMesh);

  const concreteMesh = new THREE.Mesh(trackGeom(mergeAndDispose(concreteParts)), concreteMat);
  concreteMesh.castShadow = true;
  concreteMesh.receiveShadow = true;
  concreteMesh.name = 'Sector7_ConcreteStructures';
  concreteMesh.updateMatrixWorld(true);
  group.add(concreteMesh);
  physics.registerBVHMesh(concreteMesh);
  navMeshes.push(concreteMesh);

  const roofMesh = new THREE.Mesh(trackGeom(mergeAndDispose(roofParts)), corrugatedCutawayMat);
  roofMesh.castShadow = true;
  roofMesh.receiveShadow = true;
  roofMesh.name = 'Sector7_CutawayRoofs';
  roofMesh.updateMatrixWorld(true);
  group.add(roofMesh);
  // Register roofMesh to BVH so elevated cameras / watchtower sightlines cannot shoot through roofs!
  physics.registerBVHMesh(roofMesh);

  const steelMesh = new THREE.Mesh(trackGeom(mergeAndDispose(steelParts)), darkSteelMat);
  steelMesh.castShadow = false;
  steelMesh.receiveShadow = true;
  steelMesh.name = 'Sector7_SteelInfrastructure';
  group.add(steelMesh);

  // Localized non-shadow PointLight pools (desktop only; castShadow = false strictly!)
  const isMobileS7 = detectMobileDevice();
  const arenaPointLights: Array<{ light: THREE.PointLight; baseIntensity: number }> = [];
  if (!isMobileS7) {
    const s7Lights: Array<[number, number, number, number, number, number]> = [
      [-2.0, 2.7, 9.2, 0xffd9a0, 5.5, 13],  // CAR-07 terminal warm worklight bounce
      [-6.0, 4.2, -32.0, 0xff4826, 4.8, 16] // Red Zone freight depot emergency pool
    ];
    for (const [lx, ly, lz, hex, intensity, dist] of s7Lights) {
      const pl = new THREE.PointLight(hex, intensity, dist, 1.7);
      pl.position.set(lx, ly, lz);
      pl.castShadow = false;
      group.add(pl);
      arenaPointLights.push({ light: pl, baseIntensity: intensity });
    }
  }

  // =========================================================================
  // UH-60 BLACK HAWK EXTRACTION HELICOPTER (Shared High-Detail Hollow-Bay 5-DC Assembly!)
  // =========================================================================
  const blackHawkTex = trackTex(createBlackHawkTexture());
  const blackHawkMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: blackHawkTex,
      vertexColors: true,
      color: 0xffffff,
      roughness: 0.68,
      metalness: 0.34
    })
  );
  const chopper = buildDetailedUH60Helicopter({
    name: 'EVAC04_UH60_BlackHawk',
    bodyMat: blackHawkMat,
    useNodeMaterials,
    trackGeom,
    trackMat,
    trackTex,
    assets,
    accentColorHex: 0xd8a832
  });
  chopper.group.position.set(helipadCenter.x, 38, helipadCenter.z);
  chopper.group.visible = false;
  group.add(chopper.group);

  // Tactical Spawn & Objective Coordinates
  const playerSpawn = new THREE.Vector3(-42, 0, 1);
  const zombieSpawns = [
    new THREE.Vector3(-24, 0, -45),
    new THREE.Vector3(-8, 0, -47),
    new THREE.Vector3(12, 0, -45),
    new THREE.Vector3(-28, 0, -28),
    new THREE.Vector3(4, 0, -29),
    new THREE.Vector3(-42, 0, -34),
    new THREE.Vector3(28, 0, -34)
  ];
  const humanSpawns = [
    new THREE.Vector3(4, 0, 28),
    new THREE.Vector3(16, 0, 30),
    new THREE.Vector3(28, 0, 28),
    new THREE.Vector3(16, 0, 40),
    new THREE.Vector3(-4, 0, 39),
    new THREE.Vector3(38, 0, 34)
  ];
  const supplyPoints = [
    new THREE.Vector3(-38, 0, 0),
    new THREE.Vector3(-18, 0, -9),
    new THREE.Vector3(12, 0, 2),
    new THREE.Vector3(-4, 0, 17),
    new THREE.Vector3(46, 0, -10)
  ];
  const bioDrivePoints = [
    new THREE.Vector3(-14, 0, -40),
    new THREE.Vector3(2, 0, 1),
    new THREE.Vector3(16, 0, 42)
  ];
  const radioLogPoints = [
    new THREE.Vector3(-56, 0, 11),
    new THREE.Vector3(-28, 0, -34),
    new THREE.Vector3(8, 0, -18),
    new THREE.Vector3(-14, 0, 20),
    new THREE.Vector3(28, 0, 20),
    new THREE.Vector3(48, 0, 8)
  ];

  // =========================================================================
  // ZERO-ALLOCATION ENVIRONMENT & BILLBOARD ANIMATION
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
    greenBeaconMat.emissiveIntensity = extractionActive ? 1.5 + pulse * 2.4 : 1.1 + pulse * 0.6;
    redBeaconMat.emissiveIntensity = 1.2 + Math.abs(Math.sin(elapsed * 4.5)) * 1.8;
    amberHazardMat.emissiveIntensity = Math.sin(elapsed * 6.2) > 0 ? 2.4 : 0.25;

    const nightHaloScale = isNight ? 1.25 : 0.92;

    // 1. Helipad green deck halos (8 pooled instances)
    const padHaloScale = (extractionActive ? 1.05 + pulse * 0.55 : 0.95 + pulse * 0.22) * nightHaloScale;
    for (let i = 0; i < helipadHaloPositions.length; i++) {
      const h = helipadHaloPositions[i];
      setBillboardMatrix(glowFlameInst, HELIPAD_HALO_OFFSET + i, h[0], h[1], h[2], padHaloScale, padHaloScale, padHaloScale);
    }

    // 2. Floodlight tower halos (5 pooled instances — zero-scaled when shattered!)
    const lampScale = (isNight ? 4.4 : 2.9);
    for (let i = 0; i < shootableLights.length; i++) {
      const light = shootableLights[i];
      const slot = LAMP_HALO_OFFSET + i;
      if (!light.alive) {
        glowFlameInst.setMatrixAt(slot, _sZeroMat);
      } else {
        const hum = 1.0 + 0.04 * Math.sin(elapsed * 9.0 + i * 1.7);
        const s = lampScale * hum;
        setBillboardMatrix(glowFlameInst, slot, light.position.x, light.position.y + 0.05, light.position.z, s, s, s);
      }
    }

    // 3. Burning quarantine oil drum flames + rising drifting smoke puffs (zero allocations!)
    for (let f = 0; f < fireBarrelIndices.length; f++) {
      const baseGlow = FIRE_GLOW_OFFSET + f * 3;
      const baseSmoke = f * SMOKE_PUFFS_PER_BARREL;

      if (!fireBarrelAlive[f]) {
        glowFlameInst.setMatrixAt(baseGlow, _sZeroMat);
        glowFlameInst.setMatrixAt(baseGlow + 1, _sZeroMat);
        glowFlameInst.setMatrixAt(baseGlow + 2, _sZeroMat);
        for (let k = 0; k < SMOKE_PUFFS_PER_BARREL; k++) {
          smokeInst.setMatrixAt(baseSmoke + k, _sZeroMat);
        }
        continue;
      }

      const [fx, fz] = barrelCoords[fireBarrelIndices[f]];
      const fy = getGroundHeight(fx, fz);
      const f1 = Math.sin(elapsed * 14.5 + f * 2.1);
      const f2 = Math.cos(elapsed * 22.0 + f * 1.3);
      const flick = 0.86 + 0.22 * f1 + 0.1 * f2;
      const swayX = 0.07 * Math.sin(elapsed * 11.2 + f * 1.9);
      const swayZ = 0.07 * Math.cos(elapsed * 13.1 + f * 2.7);

      // Ambient warm fire glow
      const glowS = (isNight ? 1.50 : 1.15) * (0.94 + 0.08 * f1);
      setBillboardMatrix(glowFlameInst, baseGlow, fx, fy + 1.24, fz, glowS, glowS, glowS);
      // Tall outer licking orange flame plume
      setBillboardMatrix(
        glowFlameInst,
        baseGlow + 1,
        fx + swayX * 0.7,
        fy + 1.30 + 0.06 * f1,
        fz + swayZ * 0.7,
        0.62 + 0.08 * f2,
        1.02 * flick,
        0.62 + 0.08 * f2,
        elapsed * 0.8 + f
      );
      // Bright yellow-white hot core tongue
      setBillboardMatrix(
        glowFlameInst,
        baseGlow + 2,
        fx - swayX * 0.4,
        fy + 1.18 + 0.04 * f2,
        fz - swayZ * 0.4,
        0.38,
        0.66 * flick,
        0.38,
        -elapsed * 1.1 + f * 1.7
      );

      // 3 rising drifting smoke puffs per burning barrel
      for (let k = 0; k < SMOKE_PUFFS_PER_BARREL; k++) {
        const phase = (elapsed * 0.36 + k / SMOKE_PUFFS_PER_BARREL + f * 0.23) % 1.0;
        const env = Math.sin(phase * Math.PI);
        const sScale = (0.65 + phase * 1.7) * env;
        const sx = fx + phase * 0.85 + Math.sin(elapsed * 1.6 + f + k * 2.1) * 0.18;
        const sy = fy + 1.32 + phase * 2.75;
        const sz = fz - phase * 0.42 + Math.cos(elapsed * 1.4 + f + k * 1.7) * 0.15;
        setBillboardMatrix(smokeInst, baseSmoke + k, sx, sy, sz, sScale, sScale, sScale, phase * 1.8 + k);
      }
    }

    // 4. UH-60 Black Hawk nav/strobe/cabin glows (pooled into glowFlameInst -> 0 extra DC!)
    if (chopper.group.visible) {
      chopper.group.updateMatrixWorld();
      const strobeS = chopper.strobeMat.opacity > 0.5 ? 1.55 : 0.32;
      _sWorldPt.set(0, 4.18, -10.2).applyMatrix4(chopper.group.matrixWorld);
      setBillboardMatrix(glowFlameInst, CHOPPER_GLOW_OFFSET, _sWorldPt.x, _sWorldPt.y, _sWorldPt.z, strobeS, strobeS, strobeS);

      _sWorldPt.set(-2.45, 1.78, 1.0).applyMatrix4(chopper.group.matrixWorld);
      setBillboardMatrix(glowFlameInst, CHOPPER_GLOW_OFFSET + 1, _sWorldPt.x, _sWorldPt.y, _sWorldPt.z, 0.88, 0.88, 0.88);

      _sWorldPt.set(2.45, 1.78, 1.0).applyMatrix4(chopper.group.matrixWorld);
      setBillboardMatrix(glowFlameInst, CHOPPER_GLOW_OFFSET + 2, _sWorldPt.x, _sWorldPt.y, _sWorldPt.z, 0.88, 0.88, 0.88);

      _sWorldPt.set(0, 1.45, -0.4).applyMatrix4(chopper.group.matrixWorld);
      setBillboardMatrix(glowFlameInst, CHOPPER_GLOW_OFFSET + 3, _sWorldPt.x, _sWorldPt.y, _sWorldPt.z, 2.2, 1.5, 2.2);
    } else {
      glowFlameInst.setMatrixAt(CHOPPER_GLOW_OFFSET, _sZeroMat);
      glowFlameInst.setMatrixAt(CHOPPER_GLOW_OFFSET + 1, _sZeroMat);
      glowFlameInst.setMatrixAt(CHOPPER_GLOW_OFFSET + 2, _sZeroMat);
      glowFlameInst.setMatrixAt(CHOPPER_GLOW_OFFSET + 3, _sZeroMat);
    }

    // 5. Interactive terminal & East Armored Freight Spur Gate beacon halos (0 extra DC!)
    for (let t = 0; t < terminals.length; t++) {
      const term = terminals[t];
      const tPulse = term.activated
        ? 0.95 + 0.15 * Math.sin(elapsed * 2.4 + t)
        : 1.55 + 0.45 * Math.sin(elapsed * 4.8 + t * 1.4);
      const ts = tPulse * nightHaloScale;
      setBillboardMatrix(
        glowFlameInst,
        TERMINAL_GLOW_OFFSET + t,
        term.position.x,
        term.position.y + 1.88,
        term.position.z,
        ts,
        ts,
        ts
      );
    }
    const gatePulse = transitGate.unlocked
      ? (2.6 + 0.9 * Math.sin(elapsed * 6.4)) * nightHaloScale
      : (1.6 + 0.45 * Math.sin(elapsed * 3.4)) * nightHaloScale;
    setBillboardMatrix(glowFlameInst, GATE_GLOW_OFFSET, gateArchX - 0.85, 5.0, gateZ - 2.8, gatePulse, gatePulse, gatePulse);
    setBillboardMatrix(glowFlameInst, GATE_GLOW_OFFSET + 1, gateArchX - 0.85, 5.0, gateZ + 2.8, gatePulse, gatePulse, gatePulse);

    glowFlameInst.instanceMatrix.needsUpdate = true;
    smokeInst.instanceMatrix.needsUpdate = true;
  };

  // Seed initial billboard transforms so first rendered frame is clean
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
  // INTERACTIVE DESTRUCTIBLES & SHOOTABLE FLOODLIGHTS
  // =========================================================================
  const damageDestructible = (id: string, dmg: number): { destroyed: boolean; prop: DestructibleProp } | null => {
    const prop = destructibleById.get(id);
    if (!prop || !prop.alive || dmg <= 0) return null;

    prop.hp = Math.max(0, prop.hp - dmg);
    if (prop.hp > 0) {
      return { destroyed: false, prop };
    }

    prop.alive = false;

    // Hide destroyed instance cleanly
    if (prop.mesh) {
      prop.mesh.setMatrixAt(prop.instanceIndex, _sZeroMat);
      prop.mesh.instanceMatrix.needsUpdate = true;
    }

    // Disable physics box collider immediately so actors walk freely through cleared space
    if (prop.colliderIndex !== undefined) {
      physics.setStaticBoxDisabled(prop.colliderIndex, true);
    }

    // Unregister & dispose its BVH proxy so bullets & AI sightlines pass cleanly through
    const bvhProxy = destructibleBvhById.get(id);
    if (bvhProxy) {
      physics.unregisterBVHMesh(bvhProxy, true);
      destructibleBvhById.delete(id);
    }

    // If this was a burning oil drum, extinguish its pooled flames & rising smoke immediately
    if (prop.kind === 'barrel') {
      const fireSlot = fireBarrelSlotByBarrelIndex.get(prop.instanceIndex);
      if (fireSlot !== undefined) {
        fireBarrelAlive[fireSlot] = false;
        const baseGlow = FIRE_GLOW_OFFSET + fireSlot * 3;
        glowFlameInst.setMatrixAt(baseGlow, _sZeroMat);
        glowFlameInst.setMatrixAt(baseGlow + 1, _sZeroMat);
        glowFlameInst.setMatrixAt(baseGlow + 2, _sZeroMat);
        glowFlameInst.instanceMatrix.needsUpdate = true;

        const baseSmoke = fireSlot * SMOKE_PUFFS_PER_BARREL;
        for (let k = 0; k < SMOKE_PUFFS_PER_BARREL; k++) {
          smokeInst.setMatrixAt(baseSmoke + k, _sZeroMat);
        }
        smokeInst.instanceMatrix.needsUpdate = true;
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
  // FULL LEAK-FREE ARENA DISPOSAL
  // =========================================================================
  let disposed = false;
  const dispose = (): void => {
    if (disposed) return;
    disposed = true;

    physics.unregisterBVHMesh(groundMesh, false);
    physics.unregisterBVHMesh(brickMesh, false);
    physics.unregisterBVHMesh(concreteMesh, false);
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
    const allowed = isMobileS7 ? 0 : Math.max(0, Math.floor(maxWorldLights));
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
  barrelInst.userData.dynamicInstances = true;
  crateInst.userData.dynamicInstances = true;
  lampHeadInst.userData.dynamicInstances = true;
  glowFlameInst.userData.dynamicInstances = true;
  interactiveIndicatorsInst.userData.dynamicInstances = true;
  smokeInst.userData.dynamicInstances = true;

  return {
    id: 'sector7',
    name: 'SECTOR 7: URBAN TRANSIT YARD',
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
