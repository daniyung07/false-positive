import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { detectMobileDevice } from '../config/thermalPresets';
import type { AssetLoader } from '../engine/AssetLoader';
import type { PhysicsWorld, StaticBoxCollider } from '../engine/PhysicsWorld';
import { clearTrackedMaterials } from '../engine/TSLOcclusion';
import { WorldStreamer } from '../engine/WorldStreamer';
import { clearTrackedArenaMaterials, createArenaPBRMaterial } from './ArenaMaterials';
import {
  buildArmoredHumveeGeometry,
  buildBioCanisterGeometry,
  buildChemicalVatParts,
  buildDetailedUH60Helicopter,
  buildFramedMilitaryCrateGeometry,
  buildHospitalGurneyGeometry,
  buildJerseyBarrierGeometry,
  buildRibbedSteelDrumGeometry,
  buildWreckedAmbulanceGeometry,
  extractCachedPropMesh,
  makeWorldTiledBox,
  setChopperCabinLightBudget
} from './PropGeometry';
import { createVolumetricBeamMaterial } from './SkyDome';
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
  OpenWorldPOI,
  ShootableLight
} from './ArenaTypes';
import {
  buildCommandFobVanguard,
  buildFloodedRiverValley,
  buildNorthernTimberCamp,
  composeSlopeGroundedMatrix,
  createInstancedConiferForest,
  createInstancedMossyBoulders,
  createSkyReflectingWater,
  type BiomeSharedDeps
} from './OpenWorldBiomes';
import {
  bakeTopographicMapImageData,
  buildRapierHeightfieldData,
  buildTerrainChunks,
  isInsideFlatDistrict,
  sampleTerrainHeight,
  sampleWalkableHeight,
  THEATER_BOUNDS,
  THEATER_FLIGHT_ROUTES,
  THEATER_LZS,
  WATER_LEVEL_Y
} from './TerrainHeightfield';

// Zero-allocation scratch objects shared across build helpers and per-frame updates
const _owPos = new THREE.Vector3();
const _owQuat = new THREE.Quaternion();
const _owScale = new THREE.Vector3(1, 1, 1);
const _owEuler = new THREE.Euler();
const _owMat = new THREE.Matrix4();
const _owZeroMat = new THREE.Matrix4().makeScale(0, 0, 0);
const _owCol = new THREE.Color();

function ensureUV1(geom: THREE.BufferGeometry): THREE.BufferGeometry {
  const uv = geom.getAttribute('uv');
  if (uv && !geom.getAttribute('uv1')) {
    geom.setAttribute('uv1', uv.clone());
  }
  return geom;
}

function mergeAndDispose(
  parts: THREE.BufferGeometry[],
  options?: { ensureUv1?: boolean; nonIndexed?: boolean; keepColor?: boolean }
): THREE.BufferGeometry {
  const ensureUv1 = options?.ensureUv1 ?? true;
  const forceNonIndexed = options?.nonIndexed ?? false;
  const keepColor = options?.keepColor ?? false;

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
    const g = convertAllToNonIndexed && src.index ? src.toNonIndexed() : src;
    if (g !== src) tempToDispose.push(g);
    if (!g.getAttribute('normal')) g.computeVertexNormals();
    if (!g.getAttribute('uv')) {
      const count = g.getAttribute('position').count;
      g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(count * 2), 2));
    }
    for (const key of Object.keys(g.attributes)) {
      if (key !== 'position' && key !== 'normal' && key !== 'uv' && !(keepColor && key === 'color')) {
        g.deleteAttribute(key);
      }
    }
    normalized.push(g);
  }

  const merged = mergeGeometries(normalized, false);
  for (let i = 0; i < parts.length; i++) parts[i].dispose();
  for (let i = 0; i < tempToDispose.length; i++) tempToDispose[i].dispose();

  if (!merged) {
    throw new Error('[OpenWorldBuilder] mergeGeometries returned null');
  }
  if (ensureUv1) {
    ensureUV1(merged);
  }
  merged.computeBoundingBox();
  merged.computeBoundingSphere();
  return merged;
}

function paintGeomColor(geom: THREE.BufferGeometry, hex: number): THREE.BufferGeometry {
  const count = geom.getAttribute('position').count;
  const c = new THREE.Color(hex);
  const cols = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    cols[i * 3] = c.r;
    cols[i * 3 + 1] = c.g;
    cols[i * 3 + 2] = c.b;
  }
  geom.setAttribute('color', new THREE.BufferAttribute(cols, 3));
  return geom;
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
  _owMat.makeRotationY(ry);
  _owMat.setPosition(x, y, z);
  g.applyMatrix4(_owMat);
  return g;
}

/** Flush horizontal world-tiled roadway quad (zero vertical drop-edge seam, 14mm anti-z-fight lift). */
function makeWorldTiledRoadQuad(
  w: number,
  d: number,
  x: number,
  y: number,
  z: number,
  tileMeters = 5.0
): THREE.BufferGeometry {
  const g = new THREE.PlaneGeometry(w, d);
  g.rotateX(-Math.PI * 0.5);
  g.translate(x, y, z);
  const pos = g.getAttribute('position');
  const uv = g.getAttribute('uv');
  for (let i = 0; i < pos.count; i++) {
    uv.setXY(i, pos.getX(i) / tileMeters, pos.getZ(i) / tileMeters);
  }
  uv.needsUpdate = true;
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
  _owEuler.set(rx, 0, rz);
  _owQuat.setFromEuler(_owEuler);
  _owPos.set(x, y, z);
  _owScale.set(1, 1, 1);
  _owMat.compose(_owPos, _owQuat, _owScale);
  g.applyMatrix4(_owMat);
  return g;
}

/**
 * Generates a 256x256 soft pill-shaped dark contact-AO RGBA CanvasTexture for grounding parked
 * vehicles, jersey barriers, tarps, shipping containers, floodlights, and rubble piles (1 DC InstancedMesh).
 */
function createPropContactAOTexture(): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, size, size);
    const img = ctx.createImageData(size, size);
    const data = img.data;
    for (let y = 0; y < size; y++) {
      const ny = (y / (size - 1)) * 2.0 - 1.0;
      for (let x = 0; x < size; x++) {
        const nx = (x / (size - 1)) * 2.0 - 1.0;
        // Rounded super-ellipse / soft pill SDF for grounded rectangular vehicle/prop footprints
        const px = Math.max(0, Math.abs(nx) - 0.32) / 0.68;
        const py = Math.max(0, Math.abs(ny) - 0.42) / 0.58;
        const d = Math.hypot(px, py);
        const falloff = d >= 1.0 ? 0.0 : Math.pow(1.0 - d * d, 1.85);
        const idx = (y * size + x) * 4;
        data[idx] = 6;
        data[idx + 1] = 9;
        data[idx + 2] = 14;
        data[idx + 3] = Math.max(0, Math.min(255, Math.round(falloff * 228)));
      }
    }
    ctx.putImageData(img, 0, 0);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Builds strictly FLAT vertical planar architectural wall quads (+Z, -Z, +X, -X) around a rectangular
 * building footprint with aligned architectural UVs (`u = span / tileW`, `v = h / tileH`, anchored at baseY)
 * for `/film-matte-backdrops` Part 2 distant/horizon-shell facades — zero windows on roofs, zero curved projection!
 */
function makePlanarFacadeWalls(
  w: number,
  h: number,
  d: number,
  cx: number,
  baseY: number,
  cz: number,
  tileW: number,
  tileH: number
): THREE.BufferGeometry[] {
  const cy = baseY + h * 0.5;
  const vRepeat = h / Math.max(0.5, tileH);
  const scaleUV = (g: THREE.BufferGeometry, spanW: number) => {
    const uv = g.getAttribute('uv');
    const uRepeat = spanW / Math.max(0.5, tileW);
    for (let i = 0; i < uv.count; i++) {
      uv.setXY(i, uv.getX(i) * uRepeat, uv.getY(i) * vRepeat);
    }
    uv.needsUpdate = true;
    return g;
  };

  // South (+Z)
  const fSouth = scaleUV(new THREE.PlaneGeometry(w, h), w);
  fSouth.translate(cx, cy, cz + d * 0.5);

  // North (-Z)
  const fNorth = scaleUV(new THREE.PlaneGeometry(w, h), w);
  fNorth.rotateY(Math.PI);
  fNorth.translate(cx, cy, cz - d * 0.5);

  // East (+X)
  const fEast = scaleUV(new THREE.PlaneGeometry(d, h), d);
  fEast.rotateY(Math.PI * 0.5);
  fEast.translate(cx + w * 0.5, cy, cz);

  // West (-X)
  const fWest = scaleUV(new THREE.PlaneGeometry(d, h), d);
  fWest.rotateY(-Math.PI * 0.5);
  fWest.translate(cx - w * 0.5, cy, cz);

  return [fSouth, fNorth, fEast, fWest];
}

/** Exact sheared-prism sloped ramp along X whose top runs linearly from (x0,y0) to (x1,y1). */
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

/** Exact sheared-prism sloped ramp along Z whose top runs linearly from (z0,y0) to (z1,y1). */
function makeSlopedRampZ(
  z0: number,
  y0: number,
  z1: number,
  y1: number,
  centerX: number,
  widthX: number,
  thickness = 0.28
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
 * Builds the seamless 460m x 300m NEW MERIDIAN QUARANTINE ZONE open-world map:
 *  - West District: Ward 5 Quarantine Hospital (clinical halls, Nurse Hub, NeDO bio-curtains, Medevac LZ)
 *  - Center District: Sector 7 Urban Rail Switchyard (railcars, Brick Depot, Gantry Arch, Watchtower, Switchyard LZ)
 *  - East District: Sektor-9 Industrial Foundry (smelter hall, 3.2m catwalks + 4 ramps, Cold Vault, Storm LZ)
 *  - Always-Visible Meridian Blvd, North/South/East/West Ring Roads, Mercy St. & Causeway Ave
 *  - 4 Roadside POIs: Mercy St. Safehouse & Armory, Evacuation Highway Pileup, Checkpoint Alpha, Signal Relay Ridge
 *  - Zero-allocation WorldStreamer toggling distant districts into 1-DC Horizon Shells (<= 100 DC everywhere!)
 */
export function buildNewMeridianOpenWorld(
  assets: AssetLoader,
  physics: PhysicsWorld,
  useNodeMaterials = true
): ArenaData {
  const group = new THREE.Group();
  group.name = 'NewMeridianOpenWorld';

  const ownedGeometries: THREE.BufferGeometry[] = [];
  const ownedMaterials: THREE.Material[] = [];
  const ownedTextures: THREE.Texture[] = [];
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

  const bounds: ArenaBounds = { ...THEATER_BOUNDS };
  physics.setBounds(bounds);
  physics.setHeightfieldCollider(buildRapierHeightfieldData());

  // =========================================================================
  // 1. CONTINUOUS SINGLE-VALUED OPEN-WORLD ELEVATION FUNCTION
  // =========================================================================
  const HELIPADS: ReadonlyArray<{ x: number; z: number; id: string; label: string }> = [
    { x: -109, z: -32, id: 'lz_ward5', label: 'WARD 5 MEDEVAC LZ' },
    { x: 40, z: -34, id: 'lz_sector7', label: 'SECTOR 7 RAIL LZ' },
    { x: 158, z: -68, id: 'lz_sektor9', label: 'SEKTOR-9 STORM LZ' }
  ];
  const FOB_PAD = THEATER_LZS[0]; // (-145, 38.0, -278)
  const HELI_Y = 0.35;
  const FOB_DECK_Y = FOB_PAD.y + HELI_Y; // 38.35
  const RELAY_Y = 1.6;
  const WATCH_Y = 2.8;
  const CATWALK_Y = 3.2;

  const getGroundHeight = (x: number, z: number): number => {
    // 0. Command FOB Vanguard elevated ridge helipad (18m x 18m at y=38.35m + 2.4m ramps W/N/S)
    const fdx = x - FOB_PAD.x;
    const fdz = z - FOB_PAD.z;
    if (Math.abs(fdx) <= 9.0 && Math.abs(fdz) <= 9.0) {
      return FOB_DECK_Y;
    }
    if (fdx >= -11.4 && fdx < -9.0 && Math.abs(fdz) <= 5.0) {
      return FOB_PAD.y + HELI_Y * ((fdx + 11.4) / 2.4);
    }
    if (fdz >= -11.4 && fdz < -9.0 && Math.abs(fdx) <= 4.0) {
      return FOB_PAD.y + HELI_Y * ((fdz + 11.4) / 2.4);
    }
    if (fdz > 9.0 && fdz <= 11.4 && Math.abs(fdx) <= 4.0) {
      return FOB_PAD.y + HELI_Y * ((11.4 - fdz) / 2.4);
    }

    // Outside existing flat engineered districts -> terrain + walkable bridge deck heightfield
    if (!isInsideFlatDistrict(x, z)) {
      return sampleWalkableHeight(x, z);
    }

    // 1. Three District Helipad Concrete Decks (20m x 20m at y=0.35m + 2.0m smooth ramps on all 4 sides)
    for (let i = 0; i < HELIPADS.length; i++) {
      const hp = HELIPADS[i];
      const dx = Math.abs(x - hp.x);
      const dz = Math.abs(z - hp.z);
      if (dx <= 10.0 && dz <= 10.0) return HELI_Y;
      if (dx <= 12.0 && dz <= 12.0) {
        const ex = Math.max(0, dx - 10.0);
        const ez = Math.max(0, dz - 10.0);
        const edge = Math.max(ex, ez);
        return HELI_Y * Math.max(0, 1 - edge / 2.0);
      }
    }

    // 2. Signal Relay Ridge Elevated Sniper Platform (x in [77..91], z in [-60..-48], y=1.6m) + South Ramp (z in [-48..-42])
    if (x >= 77 && x <= 91 && z >= -60 && z <= -48) {
      return RELAY_Y;
    }
    if (x >= 81 && x <= 87 && z > -48 && z <= -42) {
      return RELAY_Y * ((-42 - z) / 6.0);
    }

    // 3. Sector 7 SE Watchtower (x in [28..38], z in [32..42], y=2.8m) + West Ramp (x in [19..28], z in [34.5..39.5])
    if (x >= 28 && x <= 38 && z >= 32 && z <= 42) {
      return WATCH_Y;
    }
    if (x >= 19 && x < 28 && z >= 34.5 && z <= 39.5) {
      return WATCH_Y * ((x - 19) / 9.0);
    }

    // 4. Sektor-9 North & South Industrial Catwalks (y=3.2m, backed by solid side bulkheads -> 100% single-valued!)
    if (z >= -30.2 && z <= -23.8) {
      if (x >= 132 && x <= 174) return CATWALK_Y;
      if (x >= 121 && x < 132) return CATWALK_Y * ((x - 121) / 11.0);
      if (x > 174 && x <= 184) return CATWALK_Y * ((184 - x) / 10.0);
    }
    if (z >= 23.8 && z <= 30.2) {
      if (x >= 132 && x <= 174) return CATWALK_Y;
      if (x >= 121 && x < 132) return CATWALK_Y * ((x - 121) / 11.0);
      if (x > 174 && x <= 184) return CATWALK_Y * ((184 - x) / 10.0);
    }

    return 0;
  };
  physics.setGroundHeightFn(getGroundHeight);

  // =========================================================================
  // 2. SHARED PBR TEXTURES & MATERIALS (Poly Haven Always-On UHD)
  // =========================================================================
  const asphaltGroundTex = assets.loadPBRSet('asphalt', 46, 30);
  const asphaltWallTex = assets.loadPBRSet('asphalt', 1, 1);
  const gravelTex = assets.loadPBRSet('gravel', 28, 18);
  const brickTex = assets.loadPBRSet('brick', 1, 1);
  const corrugatedTex = assets.loadPBRSet('corrugated', 1, 1);
  const metalTex = assets.loadPBRSet('metal', 2, 2);
  const rustTex = assets.loadPBRSet('rust', 2, 2);
  const steelPlateTex = assets.loadPBRSet('steel_plate', 2, 2);
  const tileClinicalTex = assets.loadPBRSet('tile_clinical', 18, 24);

  const groundAsphaltMat = trackMat(
    createArenaPBRMaterial({
      map: asphaltGroundTex.diff,
      normalMap: asphaltGroundTex.nor,
      armMap: asphaltGroundTex.arm,
      color: 0x626972,
      roughness: 0.86,
      metalness: 0.08,
      useNodeMaterials,
      wetPuddles: true,
      wetnessStrength: 0.72
    })
  );

  const roadDeckMat = trackMat(
    createArenaPBRMaterial({
      map: asphaltWallTex.diff,
      normalMap: asphaltWallTex.nor,
      armMap: asphaltWallTex.arm,
      color: 0x3b4149,
      roughness: 0.76,
      metalness: 0.1,
      useNodeMaterials,
      wetPuddles: true,
      wetnessStrength: 0.82
    })
  );

  const gravelMat = trackMat(
    createArenaPBRMaterial({
      map: gravelTex.diff,
      normalMap: gravelTex.nor,
      armMap: gravelTex.arm,
      color: 0x736f67,
      roughness: 0.94,
      metalness: 0.04,
      useNodeMaterials,
      wetPuddles: false
    })
  );

  const concreteWallMat = trackMat(
    createArenaPBRMaterial({
      map: asphaltWallTex.diff,
      normalMap: asphaltWallTex.nor,
      armMap: asphaltWallTex.arm,
      color: 0xa2a9a7,
      roughness: 0.88,
      metalness: 0.04,
      useNodeMaterials
    })
  );

  const clinicalWallMat = trackMat(
    createArenaPBRMaterial({
      map: asphaltWallTex.diff,
      normalMap: asphaltWallTex.nor,
      armMap: asphaltWallTex.arm,
      color: 0xc2ccd1,
      roughness: 0.68,
      metalness: 0.06,
      useNodeMaterials
    })
  );

  const clinicalTileMat = trackMat(
    createArenaPBRMaterial({
      map: tileClinicalTex.diff,
      normalMap: tileClinicalTex.nor,
      armMap: tileClinicalTex.arm,
      color: 0xb6c4c9,
      roughness: 0.56,
      metalness: 0.06,
      useNodeMaterials,
      wetPuddles: false
    })
  );

  const brickMat = trackMat(
    createArenaPBRMaterial({
      map: brickTex.diff,
      normalMap: brickTex.nor,
      armMap: brickTex.arm,
      color: 0x8b5b49,
      roughness: 0.88,
      metalness: 0.05,
      useNodeMaterials
    })
  );

  const corrugatedMat = trackMat(
    createArenaPBRMaterial({
      map: corrugatedTex.diff,
      normalMap: corrugatedTex.nor,
      armMap: corrugatedTex.arm,
      color: 0x6c757e,
      roughness: 0.72,
      metalness: 0.44,
      useNodeMaterials
    })
  );

  const metalMat = trackMat(
    createArenaPBRMaterial({
      map: metalTex.diff,
      normalMap: metalTex.nor,
      armMap: metalTex.arm,
      color: 0xc4ced8,
      roughness: 0.52,
      metalness: 0.45,
      useNodeMaterials
    })
  );

  const rustMat = trackMat(
    createArenaPBRMaterial({
      map: rustTex.diff,
      normalMap: rustTex.nor,
      armMap: rustTex.arm,
      color: 0x8b563c,
      roughness: 0.78,
      metalness: 0.42,
      useNodeMaterials
    })
  );

  const steelDeckMat = trackMat(
    createArenaPBRMaterial({
      map: steelPlateTex.diff,
      normalMap: steelPlateTex.nor,
      armMap: steelPlateTex.arm,
      color: 0x5e6873,
      roughness: 0.6,
      metalness: 0.64,
      useNodeMaterials
    })
  );

  const yellowPaintMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xdcb038,
      roughness: 0.64,
      metalness: 0.05
    })
  );
  yellowPaintMat.envMapIntensity = 1.15;

  const glassMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x7cb7c9,
      roughness: 0.16,
      metalness: 0.2,
      transparent: true,
      opacity: 0.34,
      depthWrite: false
    })
  );

  const staticEmissiveMat = trackMat(new THREE.MeshBasicMaterial({ color: 0xffffff, vertexColors: true }));
  const clinicalStripMat = trackMat(new THREE.MeshBasicMaterial({ color: 0xb9f5ff }));
  const foundryGlowMat = trackMat(new THREE.MeshBasicMaterial({ color: 0xff6e2e }));

  // Film-Matte Distant/Horizon-Shell Flat Architectural Facade Materials (`/film-matte-backdrops` Part 2 — strictly flat walls ONLY!)
  const facadeLoader = new THREE.TextureLoader();
  const initFacadeAniso = Math.max(1, assets.getMaxAnisotropy());
  let arenaDisposed = false;
  const loadFlatMatteFacadeTex = (url: string): THREE.Texture => {
    const tex = trackTex(
      facadeLoader.load(url, (loaded) => {
        if (arenaDisposed) {
          loaded.dispose();
          return;
        }
        loaded.anisotropy = Math.max(1, assets.getMaxAnisotropy());
        loaded.needsUpdate = true;
      })
    );
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.anisotropy = initFacadeAniso;
    tex.generateMipmaps = true;
    return tex;
  };
  const facadeConcreteHospitalTex = loadFlatMatteFacadeTex('assets/textures/mattes/facade_concrete_hospital.jpg');
  const facadeBrickIndustrialTex = loadFlatMatteFacadeTex('assets/textures/mattes/facade_brick_industrial.jpg');

  const matteHospitalFacadeMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: facadeConcreteHospitalTex,
      color: 0xc8cfd6,
      roughness: 0.88,
      metalness: 0.0,
      fog: true
    })
  );
  const matteIndustrialFacadeMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: facadeBrickIndustrialTex,
      color: 0xcdc4be,
      roughness: 0.86,
      metalness: 0.0,
      fog: true
    })
  );

  // Outer-theater biome PBR materials (FOB Vanguard, Timber Camp, Flooded River Valley, Conifers)
  const loadLinearClampTex = (url: string, isSRGB: boolean, repeat = false): THREE.Texture => {
    const tex = trackTex(
      facadeLoader.load(url, (loaded) => {
        if (arenaDisposed) {
          loaded.dispose();
          return;
        }
        loaded.anisotropy = Math.max(1, assets.getMaxAnisotropy());
        loaded.needsUpdate = true;
      })
    );
    tex.colorSpace = isSRGB ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    tex.wrapS = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
    tex.wrapT = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.anisotropy = initFacadeAniso;
    tex.generateMipmaps = true;
    return tex;
  };
  const woodTex = assets.loadPBRSet('wood', 1, 1);
  const pineBarkDiff = loadLinearClampTex('assets/textures/terrain/pine_bark_diff.jpg', true, true);
  const pineBarkNor = loadLinearClampTex('assets/textures/terrain/pine_bark_nor.jpg', false, true);
  const pineBoughDiff = loadLinearClampTex('assets/textures/terrain/douglas_fir_bough.webp', true, false);
  const pineBoughNor = loadLinearClampTex('assets/textures/terrain/douglas_fir_bough_nor.jpg', false, false);
  const terrainAtlasDiff = loadLinearClampTex('assets/textures/terrain/terrain_atlas_diff.jpg', true, false);
  const terrainAtlasNor = loadLinearClampTex('assets/textures/terrain/terrain_atlas_nor.jpg', false, false);
  const terrainAtlasArm = loadLinearClampTex('assets/textures/terrain/terrain_atlas_arm.jpg', false, false);

  const woodMat = trackMat(
    createArenaPBRMaterial({
      map: woodTex.diff,
      normalMap: woodTex.nor,
      armMap: woodTex.arm,
      color: 0xb7aba0,
      roughness: 0.88,
      metalness: 0.02,
      useNodeMaterials,
      wetPuddles: false
    })
  );
  // Procedural 512x512 weathered military GP-medium ripstop canvas PBR (woven duck grain, panel seams, grommets, rain grime & base mud)
  const createOliveCanvasPBR = () => {
    const S = 512;
    const dc = document.createElement('canvas');
    dc.width = S;
    dc.height = S;
    const dCtx = dc.getContext('2d')!;
    const bc = document.createElement('canvas');
    bc.width = S;
    bc.height = S;
    const bCtx = bc.getContext('2d')!;

    dCtx.fillStyle = '#4e5942';
    dCtx.fillRect(0, 0, S, S);
    bCtx.fillStyle = '#808080';
    bCtx.fillRect(0, 0, S, S);

    // Fine cross-hatch canvas weave + subtle ripstop reinforcement grid
    for (let y = 0; y < S; y += 4) {
      dCtx.fillStyle = y % 32 === 0 ? 'rgba(28,34,24,0.22)' : 'rgba(22,26,18,0.08)';
      dCtx.fillRect(0, y, S, 1);
      bCtx.fillStyle = y % 32 === 0 ? '#a8a8a8' : '#707070';
      bCtx.fillRect(0, y, S, 1);
    }
    for (let x = 0; x < S; x += 4) {
      dCtx.fillStyle = x % 32 === 0 ? 'rgba(30,36,26,0.20)' : 'rgba(24,28,20,0.07)';
      dCtx.fillRect(x, 0, 1, S);
      bCtx.fillStyle = x % 32 === 0 ? '#a4a4a4' : '#747474';
      bCtx.fillRect(x, 0, 1, S);
    }
    // Vertical tarp panel folds & stitched seams
    for (let sx = 0; sx < S; sx += 128) {
      const grad = dCtx.createLinearGradient(sx, 0, sx + 128, 0);
      grad.addColorStop(0.0, 'rgba(18,22,15,0.28)');
      grad.addColorStop(0.06, 'rgba(92,102,78,0.12)');
      grad.addColorStop(0.50, 'rgba(18,22,15,0.10)');
      grad.addColorStop(0.92, 'rgba(90,100,76,0.08)');
      grad.addColorStop(1.0, 'rgba(18,22,15,0.28)');
      dCtx.fillStyle = grad;
      dCtx.fillRect(sx, 0, 128, S);

      dCtx.fillStyle = 'rgba(20,24,18,0.55)';
      dCtx.fillRect(sx, 0, 3, S);
      bCtx.fillStyle = '#404040';
      bCtx.fillRect(sx, 0, 3, S);
      bCtx.fillStyle = '#c8c8c8';
      bCtx.fillRect(sx + 3, 0, 2, S);
    }
    // Subtle weathering mottling & rain streaks
    for (let i = 0; i < 60; i++) {
      const rx = ((i * 97) % S);
      const ry = ((i * 53) % S);
      const rr = 18 + (i % 5) * 12;
      const g = dCtx.createRadialGradient(rx, ry, 2, rx, ry, rr);
      g.addColorStop(0, i % 2 === 0 ? 'rgba(34,38,28,0.14)' : 'rgba(96,104,78,0.10)');
      g.addColorStop(1, 'rgba(0,0,0,0)');
      dCtx.fillStyle = g;
      dCtx.beginPath();
      dCtx.arc(rx, ry, rr, 0, Math.PI * 2);
      dCtx.fill();
    }
    // Bottom horizontal hem strip + subtle mud grime + dark grommet rivets
    const mudG = dCtx.createLinearGradient(0, S * 0.72, 0, S);
    mudG.addColorStop(0, 'rgba(54,46,34,0.0)');
    mudG.addColorStop(1, 'rgba(54,46,34,0.52)');
    dCtx.fillStyle = mudG;
    dCtx.fillRect(0, S * 0.72, S, S * 0.28);
    dCtx.fillStyle = 'rgba(26,28,22,0.45)';
    dCtx.fillRect(0, S - 22, S, 22);
    for (let gx = 32; gx < S; gx += 64) {
      dCtx.fillStyle = '#1e201d';
      dCtx.beginPath();
      dCtx.arc(gx, S - 11, 5, 0, Math.PI * 2);
      dCtx.fill();
      dCtx.strokeStyle = '#686b64';
      dCtx.lineWidth = 2;
      dCtx.stroke();
    }

    const diff = trackTex(new THREE.CanvasTexture(dc));
    diff.colorSpace = THREE.SRGBColorSpace;
    diff.wrapS = THREE.RepeatWrapping;
    diff.wrapT = THREE.RepeatWrapping;
    diff.anisotropy = initFacadeAniso;
    const bump = trackTex(new THREE.CanvasTexture(bc));
    bump.colorSpace = THREE.NoColorSpace;
    bump.wrapS = THREE.RepeatWrapping;
    bump.wrapT = THREE.RepeatWrapping;
    bump.anisotropy = initFacadeAniso;
    return { diff, bump };
  };
  const oliveCanvasPBR = createOliveCanvasPBR();
  const oliveCanvasMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: oliveCanvasPBR.diff,
      bumpMap: oliveCanvasPBR.bump,
      bumpScale: 0.045,
      roughness: 0.92,
      metalness: 0.0,
      side: THREE.DoubleSide
    })
  );
  // Procedural 512x512 Hesco Bastion PBR (woven sandy-olive burlap, welded galvanized wire grid, creases & base mud splash)
  const createHescoPBRTextures = () => {
    const S = 512;
    const diffC = document.createElement('canvas');
    diffC.width = S;
    diffC.height = S;
    const dCtx = diffC.getContext('2d')!;
    const dImg = dCtx.createImageData(S, S);

    const roughC = document.createElement('canvas');
    roughC.width = S;
    roughC.height = S;
    const rCtx = roughC.getContext('2d')!;
    const rImg = rCtx.createImageData(S, S);

    const hField = new Float32Array(S * S);
    const cellPx = 64; // ~8x8 welded steel wire mesh cells across a 1.24m Hesco basket
    const dd = dImg.data;
    const rd = rImg.data;

    for (let y = 0; y < S; y++) {
      // v=0 at bottom of canvas row (flipY=true -> y=S-1 is bottom of Hesco basket!)
      const v = 1 - y / (S - 1);
      const cellV = (y % cellPx) / cellPx;
      const distWireY = Math.min(y % cellPx, cellPx - (y % cellPx));
      const bulgeV = Math.sin(cellV * Math.PI);
      const mudSplash = Math.max(0, Math.min(1, (0.28 - v) / 0.28));
      const topRim = Math.max(0, Math.min(1, (v - 0.88) / 0.12));

      for (let x = 0; x < S; x++) {
        const u = x / (S - 1);
        const cellU = (x % cellPx) / cellPx;
        const distWireX = Math.min(x % cellPx, cellPx - (x % cellPx));
        const bulgeU = Math.sin(cellU * Math.PI);
        const pillow = bulgeU * bulgeV;

        // Deterministic micro-grain & woven burlap cross-hatch threads
        const hash = Math.sin(x * 12.9898 + y * 78.233) * 43758.5453;
        const noise = hash - Math.floor(hash);
        const weaveX = Math.sin(x * 1.45) * 0.5 + 0.5;
        const weaveY = Math.sin(y * 1.45) * 0.5 + 0.5;
        const weave = (x + y) % 2 === 0 ? weaveX : weaveY;
        const crease = Math.sin(u * Math.PI * 10 + v * 2.4) * Math.sin(v * Math.PI * 6 - u * 1.8) * 0.18;
        const topFold = topRim * (0.45 * Math.sin(u * Math.PI * 16 + noise * 0.4) - 0.35);

        const isWire = distWireX <= 2.2 || distWireY <= 2.2;
        const wireAO = isWire ? 0 : Math.min(1, Math.min(distWireX, distWireY) / 7.5);
        const aoFactor = 0.68 + 0.32 * wireAO;
        const idx = y * S + x;

        let rCol = (138 + weave * 14 + crease * 24 + (noise - 0.5) * 18) * aoFactor;
        let gCol = (126 + weave * 12 + crease * 20 + (noise - 0.5) * 16) * aoFactor;
        let bCol = (96 + weave * 10 + crease * 14 + (noise - 0.5) * 14) * aoFactor;
        let roughVal = 0.87 + (noise - 0.5) * 0.08 + (1 - weave) * 0.04;
        let height = 0.32 + pillow * 0.38 + weave * 0.08 + crease * 0.12 + topFold * 0.15;

        // Top slumped soil-filled sand crease darkening
        if (topRim > 0) {
          rCol = rCol * (1 - topRim * 0.25) + 92 * topRim * 0.25;
          gCol = gCol * (1 - topRim * 0.25) + 84 * topRim * 0.25;
          bCol = bCol * (1 - topRim * 0.25) + 64 * topRim * 0.25;
        }
        // Damp earthy mud splatter along lower 28% of basket
        if (mudSplash > 0) {
          const splat = mudSplash * mudSplash * (0.65 + 0.55 * noise + 0.25 * Math.sin(u * 29.0));
          const mMix = Math.min(0.88, splat);
          rCol = rCol * (1 - mMix) + 64 * mMix;
          gCol = gCol * (1 - mMix) + 56 * mMix;
          bCol = bCol * (1 - mMix) + 44 * mMix;
          roughVal = roughVal * (1 - mMix) + 0.74 * mMix;
        }
        // Galvanized welded steel wire-mesh cage grid lines on top of burlap
        if (isWire) {
          const rustBit = noise > 0.74 ? 1 : 0;
          rCol = rustBit ? 108 : 132 + (noise - 0.5) * 20;
          gCol = rustBit ? 88 : 136 + (noise - 0.5) * 20;
          bCol = rustBit ? 70 : 134 + (noise - 0.5) * 20;
          roughVal = 0.44 + (noise - 0.5) * 0.08;
          height = 0.94;
        }

        hField[idx] = height;
        const p4 = idx * 4;
        dd[p4] = Math.max(0, Math.min(255, Math.round(rCol)));
        dd[p4 + 1] = Math.max(0, Math.min(255, Math.round(gCol)));
        dd[p4 + 2] = Math.max(0, Math.min(255, Math.round(bCol)));
        dd[p4 + 3] = 255;
        const rv = Math.max(0, Math.min(255, Math.round(roughVal * 255)));
        rd[p4] = rv;
        rd[p4 + 1] = rv;
        rd[p4 + 2] = rv;
        rd[p4 + 3] = 255;
      }
    }
    dCtx.putImageData(dImg, 0, 0);
    rCtx.putImageData(rImg, 0, 0);

    // Derive crisp OpenGL (+Y) tangent-space normal map from hField
    const norC = document.createElement('canvas');
    norC.width = S;
    norC.height = S;
    const nCtx = norC.getContext('2d')!;
    const nImg = nCtx.createImageData(S, S);
    const nd = nImg.data;
    const str = 3.2;
    for (let y = 0; y < S; y++) {
      const ym = (y - 1 + S) % S;
      const yp = (y + 1) % S;
      for (let x = 0; x < S; x++) {
        const xm = (x - 1 + S) % S;
        const xp = (x + 1) % S;
        const dx = (hField[y * S + xp] - hField[y * S + xm]) * str;
        const dy = (hField[ym * S + x] - hField[yp * S + x]) * str; // +Y OpenGL upward!
        const inv = 1 / Math.hypot(-dx, dy, 1.0);
        const p4 = (y * S + x) * 4;
        nd[p4] = Math.round((-dx * inv * 0.5 + 0.5) * 255);
        nd[p4 + 1] = Math.round((dy * inv * 0.5 + 0.5) * 255);
        nd[p4 + 2] = Math.round((inv * 0.5 + 0.5) * 255);
        nd[p4 + 3] = 255;
      }
    }
    nCtx.putImageData(nImg, 0, 0);

    const makeCanvasTex = (canvas: HTMLCanvasElement, isSrgb: boolean) => {
      const t = trackTex(new THREE.CanvasTexture(canvas));
      t.colorSpace = isSrgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      t.wrapS = THREE.RepeatWrapping;
      t.wrapT = THREE.RepeatWrapping;
      t.anisotropy = initFacadeAniso;
      t.needsUpdate = true;
      return t;
    };
    return {
      diff: makeCanvasTex(diffC, true),
      nor: makeCanvasTex(norC, false),
      rough: makeCanvasTex(roughC, false)
    };
  };

  const hescoPbr = createHescoPBRTextures();
  const burlapMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: hescoPbr.diff,
      normalMap: hescoPbr.nor,
      normalScale: new THREE.Vector2(1.25, 1.25),
      roughnessMap: hescoPbr.rough,
      color: 0xffffff,
      roughness: 1.0,
      metalness: 0.08
    })
  );
  burlapMat.envMapIntensity = 0.85;

  // Procedural 256x256 weathered galvanized industrial steel albedo for Sektor-9 harbor gantry cranes (no near-black silhouettes!)
  const createGalvanizedSteelTex = (): THREE.CanvasTexture => {
    const S = 256;
    const c = document.createElement('canvas');
    c.width = S;
    c.height = S;
    const ctx = c.getContext('2d')!;
    ctx.fillStyle = '#8b959e';
    ctx.fillRect(0, 0, S, S);
    // Subtle spangle/brushed galvanized steel mottling
    for (let i = 0; i < 420; i++) {
      const px = (i * 73) % S;
      const py = (i * 137) % S;
      const w = 10 + (i % 18);
      const h = 8 + ((i * 7) % 16);
      const v = 122 + ((i * 29) % 34);
      ctx.fillStyle = `rgba(${v}, ${v + 6}, ${v + 12}, 0.24)`;
      ctx.fillRect(px, py, w, h);
    }
    // Panel seam lines & subtle corner bolts
    ctx.strokeStyle = 'rgba(66, 74, 80, 0.45)';
    ctx.lineWidth = 2;
    ctx.strokeRect(2, 2, S - 4, S * 0.5 - 3);
    ctx.strokeRect(2, S * 0.5 + 1, S - 4, S * 0.5 - 3);
    ctx.fillStyle = 'rgba(84, 70, 56, 0.22)';
    for (let x = 14; x < S; x += 28) {
      ctx.fillRect(x, 0, 3 + (x % 3), 28 + ((x * 11) % 64));
      ctx.fillRect(x, S * 0.5, 2 + (x % 2), 20 + ((x * 13) % 58));
    }
    ctx.fillStyle = 'rgba(60, 66, 72, 0.55)';
    for (const bx of [10, S - 10]) {
      for (const by of [10, S * 0.5 - 10, S * 0.5 + 10, S - 10]) {
        ctx.beginPath();
        ctx.arc(bx, by, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    const tex = trackTex(new THREE.CanvasTexture(c));
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.anisotropy = initFacadeAniso;
    tex.needsUpdate = true;
    return tex;
  };
  const craneSteelMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: createGalvanizedSteelTex(),
      normalMap: metalTex.nor,
      normalScale: new THREE.Vector2(0.75, 0.75),
      color: 0xe6edf2,
      roughness: 0.64,
      metalness: 0.36
    })
  );
  craneSteelMat.envMapIntensity = 1.12;

  // Runtime weathering enhancer for humvee_m1009_atlas_albedo (zero mutation of public/ assets!)
  const enhanceHumveeAlbedo = (srcMap: THREE.Texture | null | undefined): THREE.CanvasTexture | null => {
    const img = srcMap?.image as HTMLImageElement | ImageBitmap | HTMLCanvasElement | undefined;
    if (!img) return null;
    const w = (img as { width?: number }).width || 512;
    const h = (img as { height?: number }).height || 512;
    if (w < 64 || h < 64) return null;
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d');
    if (!ctx) return null;
    ctx.drawImage(img as CanvasImageSource, 0, 0, w, h);

    // 1. Top-left CARC Olive-Drab body panel region: mottled grime, rain streaks & mud splash
    const bodyW = Math.round(w * 0.5);
    const bodyH = Math.round(h * 0.52);
    for (let i = 0; i < 420; i++) {
      const px = Math.abs(Math.sin(i * 19.37)) * bodyW;
      const py = Math.abs(Math.cos(i * 31.11)) * bodyH;
      const rad = 10 + (i % 24);
      ctx.fillStyle = i % 3 === 0 ? 'rgba(34, 42, 28, 0.14)' : i % 3 === 1 ? 'rgba(104, 108, 82, 0.08)' : 'rgba(62, 54, 40, 0.10)';
      ctx.beginPath();
      ctx.arc(px, py, rad, 0, Math.PI * 2);
      ctx.fill();
    }
    // Rain grime vertical streaks + subtle bottom mud gradient on body panels
    ctx.fillStyle = 'rgba(28, 32, 24, 0.11)';
    for (let x = 8; x < bodyW; x += 22) {
      ctx.fillRect(x, 0, 2 + (x % 3), bodyH * (0.35 + ((x * 7) % 10) * 0.05));
    }
    const mudG = ctx.createLinearGradient(0, bodyH * 0.62, 0, bodyH);
    mudG.addColorStop(0, 'rgba(68, 56, 42, 0.0)');
    mudG.addColorStop(1, 'rgba(68, 56, 42, 0.56)');
    ctx.fillStyle = mudG;
    ctx.fillRect(0, bodyH * 0.62, bodyW, bodyH * 0.38);

    // 2. Keep tire/bumper/undercarriage region (bottom-left) dark dusty charcoal rubber (no blocky rect flecks)
    ctx.fillStyle = 'rgba(42, 43, 39, 0.68)';
    ctx.fillRect(0, Math.round(h * 0.72), bodyW, Math.round(h * 0.28));
    for (let i = 0; i < 120; i++) {
      ctx.fillStyle = i % 2 === 0 ? 'rgba(66, 61, 50, 0.16)' : 'rgba(26, 27, 25, 0.18)';
      ctx.beginPath();
      ctx.arc(Math.abs(Math.sin(i * 41.3)) * bodyW, h * 0.73 + Math.abs(Math.cos(i * 13.7)) * h * 0.26, 4 + (i % 6), 0, Math.PI * 2);
      ctx.fill();
    }

    // 3. Darken lower-right rocker trim & rim region to muddy matte olive-charcoal #3a3d33 (kills LEGO brick stripes!)
    ctx.fillStyle = 'rgba(58, 61, 51, 0.94)';
    ctx.fillRect(bodyW, Math.round(h * 0.50), w - bodyW, Math.round(h * 0.25));
    for (let i = 0; i < 90; i++) {
      const rx = bodyW + Math.abs(Math.sin(i * 29.7)) * (w - bodyW);
      const ry = h * 0.50 + Math.abs(Math.cos(i * 17.3)) * (h * 0.25);
      ctx.fillStyle = i % 2 === 0 ? 'rgba(46, 43, 35, 0.26)' : 'rgba(72, 74, 62, 0.16)';
      ctx.beginPath();
      ctx.arc(rx, ry, 6 + (i % 10), 0, Math.PI * 2);
      ctx.fill();
    }
    // 4. Subtle dusty sky sheen lift on top-right windshield glass region
    ctx.fillStyle = 'rgba(60, 74, 82, 0.22)';
    ctx.fillRect(bodyW, 0, w - bodyW, Math.round(h * 0.26));

    const tex = trackTex(new THREE.CanvasTexture(c));
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.flipY = srcMap?.flipY ?? false;
    tex.anisotropy = initFacadeAniso;
    tex.needsUpdate = true;
    return tex;
  };
  const pineBarkMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: pineBarkDiff,
      normalMap: pineBarkNor,
      color: 0x8d7d6c,
      roughness: 0.94,
      metalness: 0.0
    })
  );
  const biomeHorizonMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x5c646c,
      roughness: 0.92,
      metalness: 0.05,
      fog: true
    })
  );

  // =========================================================================
  // 3. DATA REGISTRIES (Colliders, NavMesh, Cover, Minimap, Zones, POIs)
  // =========================================================================
  const navMeshes: THREE.Mesh[] = [];
  const vaultLinks: NavOffMeshLink[] = [];
  const minimapRects: MinimapRect[] = [];
  const minimapFeatures: MinimapFeature[] = [];
  const destructibles: DestructibleProp[] = [];
  const shootableLights: ShootableLight[] = [];
  const coverNodes: CoverNode[] = [];
  const terminals: ArenaTerminal[] = [];
  const beaconMeshes: THREE.Mesh[] = [];
  const orphanProxyMeshes: THREE.Mesh[] = [];
  const bvhMeshes: THREE.Mesh[] = [];

  const solidBvhParts: THREE.BufferGeometry[] = [];
  const walkableNavParts: THREE.BufferGeometry[] = [];
  const obstacleNavParts: THREE.BufferGeometry[] = [];

  const registerBoxCollider = (
    box: StaticBoxCollider,
    minimapKind?: MinimapRect['kind'],
    addBvhProxy = true
  ): number => {
    const idx = physics.addStaticBox(box);
    if (addBvhProxy) {
      solidBvhParts.push(
        makePositionedBox(box.hx * 2, box.hy * 2, box.hz * 2, box.cx, box.cy, box.cz, box.yaw ?? 0)
      );
    }
    obstacleNavParts.push(
      makePositionedBox(box.hx * 2, box.hy * 2, box.hz * 2, box.cx, box.cy, box.cz, box.yaw ?? 0)
    );
    if (minimapKind) {
      minimapRects.push({
        x: box.cx,
        z: box.cz,
        w: box.hx * 2,
        h: box.hz * 2,
        angle: box.yaw ?? 0,
        kind: minimapKind
      });
    }
    return idx;
  };

  // =========================================================================
  // 4. ALWAYS-VISIBLE TERRAIN CHUNKS, WATER, CONIFERS, URBAN SLAB & ROADWAYS
  // =========================================================================
  const terrainResult = buildTerrainChunks({
    useNodeMaterials,
    atlasDiff: terrainAtlasDiff,
    atlasNor: terrainAtlasNor,
    atlasArm: terrainAtlasArm,
    maxAnisotropy: initFacadeAniso
  });
  group.add(terrainResult.group);
  // Urban-only distant props group streamed via WorldStreamer (hidden at FOB/Timber on Low/Med, 100% visible in city & High/Ultra)
  const cityPropsGroup = new THREE.Group();
  cityPropsGroup.name = 'District_CityProps_Detail';
  group.add(cityPropsGroup);
  for (let i = 0; i < terrainResult.meshes.length; i++) {
    const tm = terrainResult.meshes[i];
    physics.registerBVHMesh(tm);
    bvhMeshes.push(tm);
  }

  // Engineered wet-asphalt city slab strictly over Ward 5 / Sector 7 / Sektor-9 (x in [-228,236], z in [-112,118])
  const urbanFloorGeom = trackGeom(new THREE.PlaneGeometry(464, 230));
  urbanFloorGeom.rotateX(-Math.PI * 0.5);
  ensureUV1(urbanFloorGeom);
  const urbanFloorMesh = new THREE.Mesh(urbanFloorGeom, groundAsphaltMat);
  urbanFloorMesh.name = 'NewMeridian_UrbanGround';
  urbanFloorMesh.position.set(4, 0.008, 3);
  urbanFloorMesh.receiveShadow = true;
  group.add(urbanFloorMesh);
  physics.registerBVHMesh(urbanFloorMesh);
  bvhMeshes.push(urbanFloorMesh);
  walkableNavParts.push(makePositionedBox(464, 0.2, 230, 4, -0.1, 3));

  // Subsampled dry-land terrain NavMesh proxy outside the flat engineered city slab (excludes deep water bed!)
  {
    const nx = 64;
    const nz = 48;
    const verts: number[] = [];
    for (let iz = 0; iz < nz; iz++) {
      const z0 = THEATER_BOUNDS.minZ + ((THEATER_BOUNDS.maxZ - THEATER_BOUNDS.minZ) * iz) / nz;
      const z1 = THEATER_BOUNDS.minZ + ((THEATER_BOUNDS.maxZ - THEATER_BOUNDS.minZ) * (iz + 1)) / nz;
      const zm = (z0 + z1) * 0.5;
      for (let ix = 0; ix < nx; ix++) {
        const x0 = THEATER_BOUNDS.minX + ((THEATER_BOUNDS.maxX - THEATER_BOUNDS.minX) * ix) / nx;
        const x1 = THEATER_BOUNDS.minX + ((THEATER_BOUNDS.maxX - THEATER_BOUNDS.minX) * (ix + 1)) / nx;
        const xm = (x0 + x1) * 0.5;
        if (isInsideFlatDistrict(xm, zm)) continue;
        const h00 = sampleTerrainHeight(x0, z0);
        const h10 = sampleTerrainHeight(x1, z0);
        const h01 = sampleTerrainHeight(x0, z1);
        const h11 = sampleTerrainHeight(x1, z1);
        if (Math.max(h00, h10, h01, h11) < WATER_LEVEL_Y - 0.35) continue;
        verts.push(
          x0, h00, z0, x0, h01, z1, x1, h10, z0,
          x1, h10, z0, x0, h01, z1, x1, h11, z1
        );
      }
    }
    if (verts.length > 0) {
      const ng = new THREE.BufferGeometry();
      ng.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
      ng.computeVertexNormals();
      walkableNavParts.push(ng);
    }
  }

  // Initialize shared WorldStreamer & outer-theater biomes (Water 1 DC, Conifers 2 DC, 3 new biomes!)
  const worldStreamer = new WorldStreamer();
  const biomeDeps: BiomeSharedDeps = {
    group,
    useNodeMaterials,
    maxAnisotropy: initFacadeAniso,
    isDisposed: () => arenaDisposed,
    trackGeom,
    trackMat,
    trackTex,
    registerBoxCollider,
    walkableNavParts,
    coverNodes,
    vaultLinks,
    minimapFeatures,
    concreteMat: concreteWallMat,
    roadDeckMat,
    metalMat,
    rustMat,
    corrugatedMat,
    woodMat,
    oliveCanvasMat,
    burlapMat,
    pineBarkMat,
    pineBoughDiff,
    pineBoughNor,
    horizonMat: biomeHorizonMat
  };
  const waterSystem = createSkyReflectingWater(biomeDeps);
  createInstancedConiferForest(biomeDeps);
  createInstancedMossyBoulders(biomeDeps, {
    map: gravelTex.diff,
    normalMap: gravelTex.nor
  });

  // Flush non-overlapping horizontal roadway quads (lifted 14mm above terrain -> zero z-fighting, zero dark vertical curb seam!)
  // Stopped cleanly outside Ward 5 & Sektor-9 interiors, and N-S avenues split around E-W intersections.
  const roadParts: THREE.BufferGeometry[] = [];
  const pushRoadStrip = (
    x: number,
    z: number,
    w: number,
    d: number,
    label?: string,
    addMinimap = true
  ) => {
    roadParts.push(makeWorldTiledRoadQuad(w, d, x, 0.014, z, 5.0));
    if (addMinimap) {
      minimapFeatures.push({
        type: 'rect',
        x,
        z,
        w,
        h: d,
        fill: 'rgba(42, 52, 66, 0.72)',
        stroke: 'rgba(116, 138, 160, 0.34)',
        lineWidth: 1,
        kind: 'corridor',
        label,
        labelColor: 'rgba(196, 214, 232, 0.72)'
      });
    }
  };
  const pushNorthSouthAvenue = (x: number, w: number) => {
    // Split strictly between North Ring (z=-96), Meridian Blvd (z=±9), and South Ring (z=+96) -> 0 overlapping polygons!
    roadParts.push(makeWorldTiledRoadQuad(w, 87, x, 0.014, -52.5, 5.0));
    roadParts.push(makeWorldTiledRoadQuad(w, 87, x, 0.014, 52.5, 5.0));
    minimapFeatures.push({
      type: 'rect',
      x,
      z: 0,
      w,
      h: 224,
      fill: 'rgba(42, 52, 66, 0.72)',
      stroke: 'rgba(116, 138, 160, 0.34)',
      lineWidth: 1,
      kind: 'corridor',
      labelColor: 'rgba(196, 214, 232, 0.72)'
    });
  };

  // Meridian Blvd (East-West central artery: stops cleanly at Ward 5 x=-186..-124 & Sektor-9 x=118..190 doorways!)
  pushRoadStrip(-204, 0, 36, 18, undefined, false);
  pushRoadStrip(-3, 0, 242, 18, undefined, false);
  pushRoadStrip(206, 0, 32, 18, undefined, false);
  minimapFeatures.push({
    type: 'rect',
    x: 0,
    z: 0,
    w: 444,
    h: 18,
    fill: 'rgba(42, 52, 66, 0.72)',
    stroke: 'rgba(116, 138, 160, 0.34)',
    lineWidth: 1,
    kind: 'corridor',
    label: 'MERIDIAN BLVD',
    labelColor: 'rgba(196, 214, 232, 0.72)'
  });
  // North & South Ring Roads
  pushRoadStrip(0, -104, 424, 16, 'NORTH RING RD');
  pushRoadStrip(0, 104, 424, 16, 'SOUTH RING RD');
  // West & East Ring Avenues + Mercy Street (West N-S) & Causeway Ave (East N-S)
  pushNorthSouthAvenue(-204, 16);
  pushNorthSouthAvenue(204, 16);
  pushNorthSouthAvenue(-84, 16);
  pushNorthSouthAvenue(84, 16);

  const roadMesh = new THREE.Mesh(trackGeom(mergeAndDispose(roadParts)), roadDeckMat);
  roadMesh.name = 'NewMeridian_RoadNetwork';
  roadMesh.receiveShadow = true;
  group.add(roadMesh);

  // Dashed highway lane markings + helipad 'H' circles (strictly outdoors — never inside Ward 5 or Sektor-9!)
  const markingParts: THREE.BufferGeometry[] = [];
  for (let x = -212; x <= 212; x += 14) {
    const insideBuilding = (x > -190 && x < -120) || (x > 114 && x < 194);
    if (!insideBuilding) {
      markingParts.push(makePositionedBox(6.5, 0.012, 0.28, x, 0.024, 0));
    }
    if (Math.abs(x) <= 198) {
      markingParts.push(makePositionedBox(6.0, 0.012, 0.24, x, 0.024, -104));
      markingParts.push(makePositionedBox(6.0, 0.012, 0.24, x, 0.024, 104));
    }
  }
  for (let z = -94; z <= 94; z += 14) {
    if (Math.abs(z) < 12) continue;
    markingParts.push(makePositionedBox(0.24, 0.012, 6.0, -84, 0.024, z));
    markingParts.push(makePositionedBox(0.24, 0.012, 6.0, 84, 0.024, z));
    markingParts.push(makePositionedBox(0.24, 0.012, 6.0, -204, 0.024, z));
    markingParts.push(makePositionedBox(0.24, 0.012, 6.0, 204, 0.024, z));
  }

  // Concrete structures (Perimeter blast walls, 3 helipad decks + ramps, Signal Relay Ridge bunker, Checkpoint booth)
  const concreteParts: THREE.BufferGeometry[] = [];
  const poiMetalParts: THREE.BufferGeometry[] = [];
  const staticEmissiveParts: THREE.BufferGeometry[] = [];

  // 3 District Helipads (20m x 20m concrete pads at y=0.35m + 4-sided 2m sloped ramps + yellow H markings)
  const helipadBeaconMats: THREE.MeshBasicMaterial[] = [];
  const helipadBeaconPositions: THREE.Vector3[] = [];
  // Compact ~0.13m amber runway-edge diode lens (nested inside bolted 0.18m steel wire cage!)
  const beaconGeom = trackGeom(new THREE.CylinderGeometry(0.11, 0.135, 0.15, 10));
  for (let i = 0; i < HELIPADS.length; i++) {
    const hp = HELIPADS[i];
    concreteParts.push(makeWorldTiledBox(20, HELI_Y, 20, hp.x, HELI_Y * 0.5, hp.z, 1, 1, 4.5));
    concreteParts.push(makeSlopedRampX(hp.x - 12, 0, hp.x - 10, HELI_Y, hp.z, 20, 0.32));
    concreteParts.push(makeSlopedRampX(hp.x + 10, HELI_Y, hp.x + 12, 0, hp.z, 20, 0.32));
    concreteParts.push(makeSlopedRampZ(hp.z - 12, 0, hp.z - 10, HELI_Y, hp.x, 20, 0.32));
    concreteParts.push(makeSlopedRampZ(hp.z + 10, HELI_Y, hp.z + 12, 0, hp.x, 20, 0.32));
    walkableNavParts.push(makePositionedBox(24, 0.25, 24, hp.x, HELI_Y - 0.1, hp.z));

    // Yellow H & border stripes on deck (lifted 20mm above HELI_Y)
    const hy = HELI_Y + 0.02;
    markingParts.push(
      makePositionedBox(1.2, 0.016, 9.0, hp.x - 3.2, hy, hp.z),
      makePositionedBox(1.2, 0.016, 9.0, hp.x + 3.2, hy, hp.z),
      makePositionedBox(6.4, 0.016, 1.2, hp.x, hy, hp.z),
      makePositionedBox(17.6, 0.016, 0.45, hp.x, hy, hp.z - 8.8),
      makePositionedBox(17.6, 0.016, 0.45, hp.x, hy, hp.z + 8.8),
      makePositionedBox(0.45, 0.016, 17.6, hp.x - 8.8, hy, hp.z),
      makePositionedBox(0.45, 0.016, 17.6, hp.x + 8.8, hy, hp.z)
    );

    minimapFeatures.push({
      type: 'circle',
      x: hp.x,
      z: hp.z,
      radius: 10.5,
      fill: 'rgba(250, 204, 21, 0.16)',
      stroke: 'rgba(250, 204, 21, 0.85)',
      lineWidth: 2,
      label: 'LZ',
      labelColor: '#facc15'
    });

    // Bolted steel-caged amber runway edge light at pad corner (+0 extra DC for cage!)
    const bx = hp.x + 8.6;
    const bz = hp.z + 8.6;
    concreteParts.push(makeWorldTiledBox(0.48, 0.08, 0.48, bx, HELI_Y + 0.04, bz, 1, 1, 1.5));
    poiMetalParts.push(
      makePositionedCylinder(0.16, 0.18, 0.09, 10, bx, HELI_Y + 0.12, bz),
      makePositionedCylinder(0.16, 0.16, 0.025, 10, bx, HELI_Y + 0.30, bz)
    );
    for (let ri = 0; ri < 4; ri++) {
      const ra = ri * (Math.PI * 0.5) + Math.PI * 0.25;
      poiMetalParts.push(
        makePositionedCylinder(0.016, 0.016, 0.20, 5, bx + Math.cos(ra) * 0.155, HELI_Y + 0.20, bz + Math.sin(ra) * 0.155)
      );
    }
    helipadBeaconPositions.push(new THREE.Vector3(bx, HELI_Y + 0.21, bz));
  }

  // Quarantine North Wall (z = -112.8) with 4 WIDE open highway gates to West Bridge, LZ VALKYRIE, Flooded Village & East Bridge!
  const perimeterBermParts: THREE.BufferGeometry[] = [];
  const addNorthWallSeg = (x0: number, x1: number) => {
    const segW = x1 - x0;
    const segCx = (x0 + x1) * 0.5;
    concreteParts.push(makeWorldTiledBox(segW, 5.2, 1.4, segCx, 2.6, -112.8, 1, 1, 5.0));
    registerBoxCollider({ cx: segCx, cy: 2.6, cz: -112.8, hx: segW * 0.5, hy: 2.6, hz: 0.72 }, 'building');
    // Keep exterior North berm strictly on dry Ward 5 ridge (x <= -130), completely clear of
    // West Bridge approach, LZ VALKYRIE, Flooded Village/road/vehicles, East Bridge, and coastal estuary.
    const bermX0 = x0 + 0.4;
    const bermX1 = Math.min(x1 - 0.4, -130.0);
    const bermW = bermX1 - bermX0;
    if (bermW >= 12) {
      perimeterBermParts.push(
        makeSlopedRampZ(-125.0, -0.45, -113.2, 3.85, (bermX0 + bermX1) * 0.5, bermW, 3.6)
      );
    }
  };
  addNorthWallSeg(-228, -94);
  addNorthWallSeg(-74, -68);
  addNorthWallSeg(-48, 74);
  addNorthWallSeg(94, 142);
  addNorthWallSeg(166, 236);
  // Concrete retaining apron flush with terrain/road edge across z=-112.0 (zero trip lip at highway breaches!)
  concreteParts.push(
    makeWorldTiledBox(464, 0.35, 1.2, 4, -0.16, -112.0, 1, 1, 4.5)
  );

  // West Quarantine Blast Wall (trimmed strictly to flat urban district z in [-112.8..+118.8])
  concreteParts.push(makeWorldTiledBox(1.6, 6.2, 231.6, -227.2, 3.1, 3.0, 1, 1, 5.0));
  registerBoxCollider({ cx: -227.2, cy: 3.1, cz: 3.0, hx: 0.8, hy: 3.1, hz: 115.8 }, 'building');
  perimeterBermParts.push(makeSlopedRampX(-243.5, -0.5, -227.7, 4.2, 3.0, 230.0, 4.0));
  // South West Blast Wall (x in [-228..+10], keeping harbor ocean open east of x=+10!)
  concreteParts.push(makeWorldTiledBox(238, 5.8, 1.6, -109, 2.9, 118.8, 1, 1, 5.0));
  registerBoxCollider({ cx: -109, cy: 2.9, cz: 118.8, hx: 119, hy: 2.9, hz: 0.8 }, 'building');
  perimeterBermParts.push(makeSlopedRampZ(119.3, 4.0, 133.5, -0.5, -109.0, 236.0, 3.8));

  // Mount sloped outer perimeter earthen/moss berms (1 DC!)
  if (perimeterBermParts.length > 0) {
    const bermMat = trackMat(
      new THREE.MeshStandardMaterial({
        map: gravelTex.diff,
        normalMap: gravelTex.nor,
        color: 0x3b4833,
        roughness: 0.94,
        metalness: 0.0
      })
    );
    const bermMesh = new THREE.Mesh(trackGeom(mergeAndDispose(perimeterBermParts)), bermMat);
    bermMesh.name = 'NewMeridian_PerimeterBerms';
    bermMesh.castShadow = false;
    bermMesh.receiveShadow = true;
    cityPropsGroup.add(bermMesh);
  }

  // Concrete buttress pillars along trimmed West / SW perimeter walls
  for (let x = -220; x <= 4; x += 44) {
    concreteParts.push(makeWorldTiledBox(2.2, 6.8, 2.2, x, 3.4, 118.0, 1, 1, 4.0));
  }
  for (let z = -104; z <= 112; z += 44) {
    concreteParts.push(makeWorldTiledBox(2.2, 7.2, 2.2, -226.5, 3.6, z, 1, 1, 4.0));
  }

  // --- SEKTOR-9 COASTAL CONCRETE SEAWALL (x=236 East Pier, z=118 South Pier) & HARBOR GANTRY CRANES ---
  // Drops solidly to y = -5.2m below coastal ocean seabed so port pier never floats!
  concreteParts.push(
    makeWorldTiledBox(2.8, 5.45, 231.0, 236.0, -2.47, 3.0, 1, 1, 5.0),
    makeWorldTiledBox(228.0, 5.45, 2.8, 123.0, -2.47, 118.0, 1, 1, 5.0),
    // Low harbor waist-high safety curb / bollard rail coping
    makeWorldTiledBox(0.85, 0.92, 230.0, 236.6, 0.46, 3.0, 1, 1, 4.0),
    makeWorldTiledBox(226.0, 0.92, 0.85, 123.0, 0.46, 118.6, 1, 1, 4.0),
    // Distant East Bay Opposite-Shore Concrete Quay / Seawall Pier grounding the 4 harbor-side skyline buildings (+0 DC!)
    makeWorldTiledBox(226.0, 5.75, 556.0, 497.0, -2.325, -82.0, 1, 1, 12.0),
    makeWorldTiledBox(2.4, 0.95, 556.0, 385.2, 0.85, -82.0, 1, 1, 6.0)
  );
  // Concrete dock bollards & rugged riprap boulder armor bank along the distant East Bay seawall (+0 DC!)
  for (let bz = -330; bz <= 170; bz += 36) {
    concreteParts.push(makePositionedCylinder(0.45, 0.55, 1.35, 6, 386.8, 1.25, bz));
  }
  for (let rz = -290; rz <= 165; rz += 18) {
    const rRock = new THREE.IcosahedronGeometry(3.2 + (Math.abs(rz * 13) % 19) * 0.14, 1);
    rRock.scale(1.35, 0.46, 1.85);
    rRock.translate(382.2 + ((Math.abs(rz * 7) % 5) - 2) * 0.6, -1.05, rz);
    concreteParts.push(rRock);
  }
  registerBoxCollider({ cx: 236.6, cy: 0.55, cz: 3.0, hx: 0.5, hy: 0.65, hz: 115.0, isWaistHigh: true }, 'barrier');
  registerBoxCollider({ cx: 123.0, cy: 0.55, cz: 118.6, hx: 113.0, hy: 0.65, hz: 0.5, isWaistHigh: true }, 'barrier');

  // Helper building diagonal tubular/box steel lattice truss struts between 2 points
  const craneSteelParts: THREE.BufferGeometry[] = [];
  const craneGlassParts: THREE.BufferGeometry[] = [];
  const addCraneStrut = (
    x0: number, y0: number, z0: number,
    x1: number, y1: number, z1: number,
    r = 0.12
  ) => {
    const dx = x1 - x0;
    const dy = y1 - y0;
    const dz = z1 - z0;
    const len = Math.max(0.08, Math.hypot(dx, dy, dz));
    const g = new THREE.CylinderGeometry(r, r, len, 6, 1);
    const vFrom = new THREE.Vector3(0, 1, 0);
    const vTo = new THREE.Vector3(dx / len, dy / len, dz / len);
    const q = new THREE.Quaternion().setFromUnitVectors(vFrom, vTo);
    const m = new THREE.Matrix4().compose(
      new THREE.Vector3((x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5),
      q,
      new THREE.Vector3(1, 1, 1)
    );
    g.applyMatrix4(m);
    craneSteelParts.push(g);
  };

  // Dockside steel crane rails running along the East pier edge
  craneSteelParts.push(
    makePositionedBox(0.32, 0.22, 130.0, 224.0, 0.11, 14.0),
    makePositionedBox(0.32, 0.22, 130.0, 232.0, 0.11, 14.0)
  );

  // Twin galvanized weathered-steel lattice ship-to-shore container gantry cranes (`craneSteelMat` + muted hazard yellow!)
  const craneConfigs: Array<{ gz: number; trolleyX: number; hoistDrop: number }> = [
    { gz: -28, trolleyX: 244.0, hoistDrop: 6.8 },
    { gz: 56, trolleyX: 248.5, hoistDrop: 9.2 }
  ];
  for (const cfg of craneConfigs) {
    const gz = cfg.gz;
    const z0 = gz - 5.4;
    const z1 = gz + 5.4;
    const legH = 22.0;

    // 4 concrete rail bogie footings + muted yellow industrial lower leg hazard bands
    for (const lx of [224.0, 232.0]) {
      for (const lz of [z0, z1]) {
        concreteParts.push(makeWorldTiledBox(1.85, 0.55, 3.2, lx, 0.275, lz, 1, 1, 2.5));
        // Heavy vertical box-girder steel leg
        craneSteelParts.push(makePositionedBox(0.88, legH, 0.88, lx, legH * 0.5 + 0.55, lz));
        // Subtle muted yellow industrial hazard band near base
        markingParts.push(makePositionedBox(0.96, 1.35, 0.96, lx, 2.1, lz));
      }
      // Side X-bracing & horizontal girts along Z between front & back legs
      const zTiers = [0.6, 5.8, 11.0, 16.2, 21.8];
      for (let t = 0; t < zTiers.length - 1; t++) {
        const yA = zTiers[t];
        const yB = zTiers[t + 1];
        addCraneStrut(lx, yB, z0, lx, yB, z1, 0.16);
        addCraneStrut(lx, yA, z0, lx, yB, z1, 0.105);
        addCraneStrut(lx, yA, z1, lx, yB, z0, 0.105);
      }
    }
    // Cross-portal X-bracing along X between waterside & landside legs (overhead clearance above y=11m!)
    for (const lz of [z0, z1]) {
      addCraneStrut(224.0, 15.8, lz, 232.0, 15.8, lz, 0.22);
      addCraneStrut(224.0, 22.0, lz, 232.0, 22.0, lz, 0.22);
      addCraneStrut(224.0, 11.0, lz, 232.0, 15.8, lz, 0.12);
      addCraneStrut(232.0, 11.0, lz, 224.0, 15.8, lz, 0.12);
      addCraneStrut(224.0, 15.8, lz, 232.0, 22.0, lz, 0.12);
      addCraneStrut(232.0, 15.8, lz, 224.0, 22.0, lz, 0.12);
    }

    // Main horizontal machinery deck / portal cross-beams
    craneSteelParts.push(
      makePositionedBox(9.8, 0.92, 11.8, 228.0, 16.0, gz),
      makePositionedBox(9.8, 0.95, 11.8, 228.0, 22.1, gz),
      // Elevated rear machinery house counterweight cabin
      makePositionedBox(5.2, 2.5, 6.2, 225.2, 23.6, gz)
    );

    // Tapered A-frame apex mast rising to y = 33.4m
    const apexY = 33.4;
    for (const lz of [z0 + 0.8, z1 - 0.8]) {
      addCraneStrut(224.2, 22.4, lz, 228.0, apexY, lz, 0.28);
      addCraneStrut(231.8, 22.4, lz, 228.0, apexY, lz, 0.28);
      addCraneStrut(225.2, 27.6, lz, 230.8, 27.6, lz, 0.15);
    }
    addCraneStrut(228.0, apexY, z0 + 0.8, 228.0, apexY, z1 - 0.8, 0.26);
    addCraneStrut(228.0, 27.6, z0 + 0.8, 228.0, apexY, z1 - 0.8, 0.11);
    addCraneStrut(228.0, 27.6, z1 - 0.8, 228.0, apexY, z0 + 0.8, 0.11);

    // Lattice cantilevered steel truss boom spanning x = 211 (backreach) .. 260 (waterside tip over ocean!)
    const boomBotY = 17.5;
    const boomTopY = 19.3;
    const bZ0 = gz - 1.35;
    const bZ1 = gz + 1.35;
    for (const bz of [bZ0, bZ1]) {
      craneSteelParts.push(
        makePositionedBox(49.0, 0.34, 0.34, 235.5, boomBotY, bz),
        makePositionedBox(49.0, 0.28, 0.28, 235.5, boomTopY, bz)
      );
      for (let bx = 211.0; bx < 259.5; bx += 4.9) {
        const bxN = bx + 4.9;
        addCraneStrut(bx, boomBotY, bz, bx, boomTopY, bz, 0.085);
        addCraneStrut(bx, boomBotY, bz, bxN, boomTopY, bz, 0.075);
      }
      // Subtle muted yellow industrial warning tip on boom nose
      markingParts.push(makePositionedBox(2.2, 0.48, 0.42, 259.0, boomBotY + 0.12, bz));
    }
    for (let bx = 211.0; bx <= 260.01; bx += 4.9) {
      addCraneStrut(bx, boomBotY, bZ0, bx, boomBotY, bZ1, 0.085);
      addCraneStrut(bx, boomTopY, bZ0, bx, boomTopY, bZ1, 0.075);
    }

    // Forestay & backstay diagonal tension steel cables from apex tower to boom tip & backreach!
    for (const bz of [bZ0, bZ1]) {
      const topZ = bz < gz ? z0 + 0.8 : z1 - 0.8;
      addCraneStrut(228.0, apexY, topZ, 257.5, boomTopY, bz, 0.09);
      addCraneStrut(228.0, apexY, topZ, 241.5, boomTopY, bz, 0.075);
      addCraneStrut(228.0, apexY, topZ, 212.0, boomTopY, bz, 0.09);
    }

    // Elevated operator cab tucked under waterside boom with dark reflective glass pane
    craneSteelParts.push(makePositionedBox(2.8, 2.3, 2.2, 236.5, 16.0, gz + 2.3));
    craneGlassParts.push(makePositionedBox(2.92, 1.35, 1.5, 236.6, 16.05, gz + 2.7));

    // Movable trolley carriage + 4 vertical steel hoist cables + container spreader beam
    const tx = cfg.trolleyX;
    craneSteelParts.push(makePositionedBox(3.4, 0.72, 3.2, tx, boomBotY - 0.35, gz));
    const spY = boomBotY - cfg.hoistDrop;
    for (const sx of [-1.1, 1.1]) {
      for (const sz of [-0.95, 0.95]) {
        addCraneStrut(tx + sx, boomBotY - 0.65, gz + sz, tx + sx, spY + 0.35, gz + sz, 0.045);
      }
    }
    craneSteelParts.push(makePositionedBox(2.7, 0.42, 6.4, tx, spY, gz));
    markingParts.push(
      makePositionedBox(2.85, 0.48, 0.55, tx, spY, gz - 3.1),
      makePositionedBox(2.85, 0.48, 0.55, tx, spY, gz + 3.1)
    );
  }

  if (craneGlassParts.length > 0) {
    craneSteelParts.push(...craneGlassParts);
    craneGlassParts.length = 0;
  }

  const craneSteelMesh = new THREE.Mesh(trackGeom(mergeAndDispose(craneSteelParts)), craneSteelMat);
  craneSteelMesh.name = 'NewMeridian_HarborGantryCranes';
  craneSteelMesh.castShadow = true;
  craneSteelMesh.receiveShadow = true;
  cityPropsGroup.add(craneSteelMesh);

  // --- ROADSIDE POI 1: MERCY STREET SAFEHOUSE & ARMORY (-84, 0, +52) ---
  // Back concrete wall (z=+62), West wing wall (x=-94), East wing wall (x=-74) with wide open North bay!
  concreteParts.push(
    makeWorldTiledBox(20.4, 4.2, 0.8, -84, 2.1, 61.8, 1, 1, 4.5),
    makeWorldTiledBox(0.8, 4.2, 12.0, -94.0, 2.1, 56.0, 1, 1, 4.5),
    makeWorldTiledBox(0.8, 4.2, 12.0, -74.0, 2.1, 56.0, 1, 1, 4.5),
    makeWorldTiledBox(20.0, 0.12, 14.0, -84, 0.06, 55.0, 1, 1, 4.5)
  );
  poiMetalParts.push(makeWorldTiledBox(21.4, 0.28, 13.6, -84, 4.34, 55.6, 1, 1, 3.8));
  poiMetalParts.push(
    makePositionedBox(0.32, 4.2, 0.32, -93.4, 2.1, 49.4),
    makePositionedBox(0.32, 4.2, 0.32, -74.6, 2.1, 49.4),
    makePositionedBox(19.2, 0.36, 0.36, -84.0, 4.08, 49.4)
  );
  registerBoxCollider({ cx: -84, cy: 2.1, cz: 61.8, hx: 10.2, hy: 2.1, hz: 0.45 }, 'building');
  registerBoxCollider({ cx: -94.0, cy: 2.1, cz: 56.0, hx: 0.45, hy: 2.1, hz: 6.0 }, 'building');
  registerBoxCollider({ cx: -74.0, cy: 2.1, cz: 56.0, hx: 0.45, hy: 2.1, hz: 6.0 }, 'building');

  // Glowing cyan Safehouse fascia bar (merged into NewMeridian_StaticEmissives -> -1 DC!)
  staticEmissiveParts.push(
    paintGeomColor(makePositionedBox(8.4, 0.38, 0.16, -84, 4.18, 48.95), 0x22d3ee)
  );

  // --- ROADSIDE POI 3: QUARANTINE CHECKPOINT ALPHA (+84, 0, +50) ---
  // Guardhouse bunker on East shoulder (+94, +50) + overhead checkpoint crossbar spanning Causeway Ave
  concreteParts.push(
    makeWorldTiledBox(6.4, 3.6, 7.2, 95.5, 1.8, 50.0, 1, 1, 4.0)
  );
  poiMetalParts.push(makeWorldTiledBox(7.2, 0.25, 8.0, 95.5, 3.72, 50.0, 1, 1, 3.8));
  poiMetalParts.push(
    makePositionedBox(0.45, 5.8, 0.45, 74.8, 2.9, 50.0),
    makePositionedBox(0.45, 5.8, 0.45, 92.2, 2.9, 50.0),
    makePositionedBox(18.4, 0.65, 0.55, 83.5, 5.55, 50.0)
  );
  registerBoxCollider({ cx: 95.5, cy: 1.8, cz: 50.0, hx: 3.2, hy: 1.8, hz: 3.6 }, 'building');
  registerBoxCollider({ cx: 74.8, cy: 2.9, cz: 50.0, hx: 0.28, hy: 2.9, hz: 0.28 });
  registerBoxCollider({ cx: 92.2, cy: 2.9, cz: 50.0, hx: 0.28, hy: 2.9, hz: 0.28 });

  // --- ROADSIDE POI 4: SIGNAL RELAY RIDGE (+84, 1.6, -54) ---
  // Solid concrete bunker platform (14m x 12m, y=1.6m) + 6m South ramp (x in [81..87], z in [-48..-42]) + 12m steel radio mast
  concreteParts.push(
    makeWorldTiledBox(14.0, RELAY_Y, 12.0, 84, RELAY_Y * 0.5, -54, 1, 1, 4.0),
    makeSlopedRampZ(-48, RELAY_Y, -42, 0, 84, 6.0, 0.35),
    // Waist-high perimeter parapets on North, West, East (open South ramp!)
    makeWorldTiledBox(14.0, 1.05, 0.55, 84, RELAY_Y + 0.52, -59.72, 1, 1, 4.0),
    makeWorldTiledBox(0.55, 1.05, 11.4, 77.28, RELAY_Y + 0.52, -54.0, 1, 1, 4.0),
    makeWorldTiledBox(0.55, 1.05, 11.4, 90.72, RELAY_Y + 0.52, -54.0, 1, 1, 4.0)
  );
  poiMetalParts.push(
    makePositionedCylinder(0.24, 0.42, 11.5, 8, 88.5, RELAY_Y + 5.75, -57.5),
    makePositionedBox(3.4, 0.16, 0.16, 88.5, RELAY_Y + 9.2, -57.5),
    makePositionedBox(0.16, 0.16, 3.4, 88.5, RELAY_Y + 10.4, -57.5)
  );
  walkableNavParts.push(
    makePositionedBox(13.6, 0.25, 11.6, 84, RELAY_Y - 0.1, -54),
    makeSlopedRampZ(-48, RELAY_Y, -42, 0, 84, 6.0, 0.25)
  );
  registerBoxCollider({ cx: 84, cy: RELAY_Y + 0.52, cz: -59.72, hx: 7.0, hy: 0.52, hz: 0.3, isWaistHigh: true }, 'barrier');
  registerBoxCollider({ cx: 77.28, cy: RELAY_Y + 0.52, cz: -54.0, hx: 0.3, hy: 0.52, hz: 5.7, isWaistHigh: true }, 'barrier');
  registerBoxCollider({ cx: 90.72, cy: RELAY_Y + 0.52, cz: -54.0, hx: 0.3, hy: 0.52, hz: 5.7, isWaistHigh: true }, 'barrier');
  // Solid ground-level retaining sides around the elevated platform (open only at the South ramp!)
  registerBoxCollider({ cx: 84, cy: RELAY_Y * 0.5, cz: -59.8, hx: 7.0, hy: RELAY_Y * 0.5, hz: 0.35 });
  registerBoxCollider({ cx: 77.2, cy: RELAY_Y * 0.5, cz: -54.0, hx: 0.35, hy: RELAY_Y * 0.5, hz: 6.0 });
  registerBoxCollider({ cx: 90.8, cy: RELAY_Y * 0.5, cz: -54.0, hx: 0.35, hy: RELAY_Y * 0.5, hz: 6.0 });
  registerBoxCollider({ cx: 79.0, cy: RELAY_Y * 0.5, cz: -48.2, hx: 2.0, hy: RELAY_Y * 0.5, hz: 0.35 });
  registerBoxCollider({ cx: 89.0, cy: RELAY_Y * 0.5, cz: -48.2, hx: 2.0, hy: RELAY_Y * 0.5, hz: 0.35 });
  registerBoxCollider({ cx: 88.5, cy: RELAY_Y + 3.0, cz: -57.5, hx: 0.45, hy: 3.0, hz: 0.45 });

  // --- MERIDIAN BLVD HIGHWAY GANTRIES (x = -68.0 West, x = +56.0 East — merged into poiMetalParts + concreteParts, +0 DC!) ---
  const gantryXs = [-68.0, 56.0];
  for (let gi = 0; gi < gantryXs.length; gi++) {
    const gx = gantryXs[gi];
    // Concrete base plinths + steel vertical piers strictly outside 18m roadway at z = ±11.2m
    concreteParts.push(
      makeWorldTiledBox(1.35, 0.85, 1.35, gx, 0.425, -11.2, 1, 1, 3.6),
      makeWorldTiledBox(1.35, 0.85, 1.35, gx, 0.425, 11.2, 1, 1, 3.6)
    );
    poiMetalParts.push(
      makePositionedBox(1.05, 8.8, 1.05, gx, 4.4, -11.2),
      makePositionedBox(1.05, 8.8, 1.05, gx, 4.4, 11.2),
      // Overhead steel box truss span (y = 7.4..8.8m -> high clear sightline!)
      makePositionedBox(0.42, 0.34, 23.4, gx, 7.57, 0),
      makePositionedBox(0.42, 0.34, 23.4, gx, 8.63, 0),
      // Highway overhead directional sign backing plate
      makePositionedBox(0.18, 1.35, 7.6, gx, 8.1, 0)
    );
    for (let tz = -9.6; tz <= 9.61; tz += 3.2) {
      poiMetalParts.push(makePositionedBox(0.24, 1.12, 0.24, gx, 8.1, tz));
    }
    registerBoxCollider({ cx: gx, cy: 4.5, cz: -11.2, hx: 0.65, hy: 4.5, hz: 0.65 }, 'building');
    registerBoxCollider({ cx: gx, cy: 4.5, cz: 11.2, hx: 0.65, hy: 4.5, hz: 0.65 }, 'building');
  }

  // --- MERIDIAN BLVD SEGMENTED ROAD CURBS (z = ±9.18, h = 0.14m) & STORM DRAINS (z = ±8.55, visual-only +0 DC!) ---
  // Clear of Mercy St. [-92..-76], Sector 7 rail tracks [-24.5..+24.5], and Causeway Ave [+76..+92]
  const curbSpans: Array<[number, number]> = [
    [-122.0, -93.0],
    [-75.0, -25.5],
    [25.5, 75.0],
    [93.0, 116.0]
  ];
  for (let ci = 0; ci < curbSpans.length; ci++) {
    const [x0, x1] = curbSpans[ci];
    const segLen = x1 - x0;
    const segCx = (x0 + x1) * 0.5;
    concreteParts.push(
      makeWorldTiledBox(segLen, 0.14, 0.36, segCx, 0.07, -9.18, 1, 1, 4.0),
      makeWorldTiledBox(segLen, 0.14, 0.36, segCx, 0.07, 9.18, 1, 1, 4.0)
    );
  }
  const drainXs = [-110.0, -70.0, -44.0, 38.0, 64.0, 104.0];
  for (let di = 0; di < drainXs.length; di++) {
    const dx = drainXs[di];
    poiMetalParts.push(
      makePositionedBox(1.05, 0.024, 0.5, dx, 0.022, -8.55),
      makePositionedBox(1.05, 0.024, 0.5, dx, 0.022, 8.55)
    );
  }

  // --- FLAT FILM-MATTE OUTER PERIMETER ARCHITECTURAL BACKDROP BUILDINGS (West & SW skyline rim ONLY — North river & East/SE ocean stay WIDE open!) ---
  const outerConcreteFacadeParts: THREE.BufferGeometry[] = [];
  const outerConcreteBlocks: Array<[number, number, number, number, number]> = [
    // [cx, cz, w, h, d] — West & SW civic/medical skyline rim behind blast walls (baseY = -5.5m -> zero floating!)
    [-254, -76, 36, 28, 54],
    [-254, 18, 36, 32, 62],
    [-254, 102, 34, 24, 46],
    [-158, 174, 54, 26, 34],
    [-76, 176, 48, 25, 34],
    [-26, 176, 46, 22, 32]
  ];
  for (let i = 0; i < outerConcreteBlocks.length; i++) {
    const [bx, bz, bw, bh, bd] = outerConcreteBlocks[i];
    outerConcreteFacadeParts.push(...makePlanarFacadeWalls(bw, bh, bd, bx, -5.5, bz, 32.0, 18.0));
    if (i === outerConcreteBlocks.length - 1) {
      poiMetalParts.push(makeWorldTiledBox(bw + 0.4, 0.5, bd + 0.4, bx, bh - 5.5 + 0.25, bz, 1, 1, 6.0));
    } else {
      concreteParts.push(makeWorldTiledBox(bw + 0.4, 0.6, bd + 0.4, bx, bh - 5.5 + 0.3, bz, 1, 1, 6.0));
    }
  }

  const outerConcreteFacadesMesh = new THREE.Mesh(
    trackGeom(mergeAndDispose(outerConcreteFacadeParts)),
    matteHospitalFacadeMat
  );
  outerConcreteFacadesMesh.name = 'NewMeridian_OuterConcreteFacades';
  outerConcreteFacadesMesh.castShadow = false;
  outerConcreteFacadesMesh.receiveShadow = false;
  cityPropsGroup.add(outerConcreteFacadesMesh);

  // Mount 3 new outer-theater biomes into WorldStreamer (each 5 DC detail + 1 DC horizonShell!)
  // Merge FOB Vanguard helipad 'H'/safety markings & corner beacons directly into 0-extra-DC shared batches!
  const fobBiome = buildCommandFobVanguard(biomeDeps);
  for (let i = 0; i < fobBiome.extraMarkings.length; i++) {
    markingParts.push(fobBiome.extraMarkings[i]);
  }
  for (let i = 0; i < fobBiome.extraBeaconPositions.length; i++) {
    helipadBeaconPositions.push(fobBiome.extraBeaconPositions[i]);
  }
  if (helipadBeaconPositions.length > 0) {
    const sharedBeaconMat = trackMat(new THREE.MeshBasicMaterial({ color: 0xd98a1f }));
    helipadBeaconMats.push(sharedBeaconMat);
    const beaconInst = new THREE.InstancedMesh(beaconGeom, sharedBeaconMat, helipadBeaconPositions.length);
    beaconInst.name = 'NewMeridian_HelipadBeacons';
    beaconInst.castShadow = false;
    beaconInst.receiveShadow = false;
    const _beaconDummy = new THREE.Object3D();
    for (let i = 0; i < helipadBeaconPositions.length; i++) {
      _beaconDummy.position.copy(helipadBeaconPositions[i]);
      _beaconDummy.rotation.set(0, 0, 0);
      _beaconDummy.scale.set(1, 1, 1);
      _beaconDummy.updateMatrix();
      beaconInst.setMatrixAt(i, _beaconDummy.matrix);
    }
    beaconInst.instanceMatrix.needsUpdate = true;
    beaconInst.computeBoundingSphere();
    group.add(beaconInst);
    beaconMeshes.push(beaconInst);
  }
  worldStreamer.registerDistrict({
    id: 'fob_vanguard',
    name: 'Command FOB Vanguard',
    centerX: -145,
    centerZ: -278,
    radius: 56,
    activateDist: 85,
    deactivateDist: 105,
    detailGroup: fobBiome.detailGroup,
    horizonShell: fobBiome.horizonShell
  });

  const timberBiome = buildNorthernTimberCamp(biomeDeps);
  worldStreamer.registerDistrict({
    id: 'timber_camp',
    name: 'Northern Timber & Logging Camp',
    centerX: 190,
    centerZ: -258,
    radius: 52,
    activateDist: 85,
    deactivateDist: 105,
    detailGroup: timberBiome.detailGroup,
    horizonShell: timberBiome.horizonShell
  });

  const riverBiome = buildFloodedRiverValley(biomeDeps);
  worldStreamer.registerDistrict({
    id: 'river_valley',
    name: 'Flooded River Valley & Bridges',
    centerX: 12,
    centerZ: -152,
    radius: 120,
    activateDist: 85,
    deactivateDist: 105,
    detailGroup: riverBiome.detailGroup,
    horizonShell: riverBiome.horizonShell
  });
  worldStreamer.registerDistrict({
    id: 'city_props',
    name: 'New Meridian Urban Props',
    centerX: 0,
    centerZ: 0,
    radius: 215,
    activateDist: 60,
    deactivateDist: 78,
    detailGroup: cityPropsGroup,
    horizonShell: null
  });

  const concreteBaseMesh = new THREE.Mesh(trackGeom(mergeAndDispose(concreteParts)), concreteWallMat);
  concreteBaseMesh.name = 'NewMeridian_ConcretePerimeterAndPads';
  concreteBaseMesh.castShadow = true;
  concreteBaseMesh.receiveShadow = true;
  group.add(concreteBaseMesh);

  const roadMarkingsMesh = new THREE.Mesh(trackGeom(mergeAndDispose(markingParts)), yellowPaintMat);
  roadMarkingsMesh.name = 'NewMeridian_RoadMarkings';
  roadMarkingsMesh.receiveShadow = true;
  group.add(roadMarkingsMesh);

  // poiCorrugatedParts (3 flat roofs) folded into poiMetalParts (-1 DC); poiMetalMesh merges after streetlamp poles & pedestals append!

  // =========================================================================
  // 5. SHARED INSTANCED ROADWAY PROPS (Streetlamps, Barriers, Vehicles, Tarps)
  // =========================================================================
  const dummy = new THREE.Object3D();

  // Static Streetlamp Poles (merged into poiMetalParts -> 0 extra DC!) + Emissive Sodium Heads (1 DC!)
  const lampPoleGeom = mergeAndDispose([
    makePositionedCylinder(0.11, 0.16, 7.6, 8, 0, 3.8, 0),
    makePositionedBox(0.18, 0.18, 2.2, 0, 7.52, 0.98)
  ]);
  const lampHeadGeom = makePositionedBox(0.46, 0.12, 0.78, 0, 7.38, 1.88);
  const lampSpecs: Array<[number, number, number]> = [
    [-190, -10.4, 0], [-140, -10.4, 0], [-102, -10.4, 0], [-62, -10.4, 0], [-22, -10.4, 0],
    [22, -10.4, 0], [62, -10.4, 0], [102, -10.4, 0], [140, -10.4, 0], [190, -10.4, 0],
    [-190, 10.4, Math.PI], [-102, 10.4, Math.PI], [-62, 10.4, Math.PI], [22, 10.4, Math.PI],
    [62, 10.4, Math.PI], [102, 10.4, Math.PI], [190, 10.4, Math.PI],
    [-84 - 9.2, -55, Math.PI * 0.5], [-84 - 9.2, 36, Math.PI * 0.5],
    [84 + 9.2, -55, -Math.PI * 0.5], [84 + 9.2, 36, -Math.PI * 0.5],
    [-140, -94.5, Math.PI], [0, -94.5, Math.PI], [140, -94.5, Math.PI],
    [-140, 94.5, 0], [0, 94.5, 0], [140, 94.5, 0]
  ];
  for (let i = 0; i < lampSpecs.length; i++) {
    const [lx, lz, lry] = lampSpecs[i];
    dummy.position.set(lx, 0, lz);
    dummy.rotation.set(0, lry, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    const polePart = lampPoleGeom.clone();
    polePart.applyMatrix4(dummy.matrix);
    poiMetalParts.push(polePart);
    const headPart = paintGeomColor(lampHeadGeom.clone(), 0xffd79a);
    headPart.applyMatrix4(dummy.matrix);
    staticEmissiveParts.push(headPart);
    registerBoxCollider({ cx: lx, cy: 3.8, cz: lz, hx: 0.24, hy: 3.8, hz: 0.24 }, undefined, false);
  }
  lampPoleGeom.dispose();
  lampHeadGeom.dispose();
  const staticEmissivesMesh = new THREE.Mesh(
    trackGeom(mergeAndDispose(staticEmissiveParts, { keepColor: true })),
    staticEmissiveMat
  );
  staticEmissivesMesh.name = 'NewMeridian_StaticEmissives';
  staticEmissivesMesh.castShadow = false;
  staticEmissivesMesh.receiveShadow = false;
  cityPropsGroup.add(staticEmissivesMesh);

  // Collect grounded soft Contact-AO shadow decals emitted under all vehicles, barriers, tarps, containers, rubble, & floodlights (1 DC!)
  const propContactAoSpecs: Array<[number, number, number, number, number, number]> = [];
  const pushPropContactAO = (x: number, y: number, z: number, yaw: number, sx: number, sz: number) => {
    if (y < WATER_LEVEL_Y + 0.05) return; // Never paint black AO decals on top of flooded river water
    propContactAoSpecs.push([x, y + 0.019, z, yaw, sx, sz]);
  };

  // Shared Concrete Jersey Barriers across roads, Highway Pileup, Checkpoint Alpha & District gates (1 DC!)
  const realBarrier = extractCachedPropMesh(assets, 'assets/models/props/concrete_barrier.glb', {
    targetWidthX: 3.2,
    trackGeom,
    trackMat,
    roughnessFloor: 0.72,
    metalnessCap: 0.18
  });
  const barrierGeom = realBarrier ? realBarrier.geometry : trackGeom(buildJerseyBarrierGeometry(3.2));
  const barrierMat = realBarrier ? realBarrier.material : concreteWallMat;
  const barrierSpecs: Array<[number, number, number]> = [
    // Meridian Blvd tactical chicane cover (leaving wide >= 9.0m central lane |z| < 4.5!)
    [-106, -5.2, 0.14], [-106, 6.2, -0.18],
    [-64, -5.8, -0.15], [-64, 5.8, 0.18],
    // V2 West Evac Convoy flanking jersey barriers
    [-52.5, -5.8, 0.24], [-31.5, 6.0, -0.22],
    [64, -5.8, 0.16], [64, 5.8, -0.16],
    [106, -5.6, -0.14], [106, 5.6, 0.14],
    // Mercy St. Safehouse perimeter cover
    [-90.2, 46.8, 0.08], [-77.8, 46.8, -0.08],
    // Evacuation Highway Pileup roadblock
    [-89.0, -42.5, 0.28], [-79.2, -52.5, -0.32], [-84.0, -56.2, 0.05],
    // Quarantine Checkpoint Alpha fortified chicane
    [79.5, 44.0, 0.18], [88.5, 44.0, -0.16], [79.5, 56.2, -0.14], [88.5, 56.2, 0.15],
    // Sector 7 central yard cover
    [-16, -24, 0.2], [16, 22, -0.22], [-30, 20, 0.12], [24, -14, -0.14],
    // Ring Road patrol chicanes
    [-145, -100.5, 0.1], [0, -107.5, -0.12], [145, -100.5, 0.08],
    [-145, 107.5, -0.1], [0, 100.5, 0.12], [145, 107.5, -0.08],
    // Outer theater cover: Command FOB Vanguard & LZ Valkyrie (+0 extra DC!)
    [-166.5, -269.5, 0.35], [-134.5, -269.5, -0.32],
    [-64.5, -112.5, 0.18], [-53.5, -124.5, -0.12]
  ];
  const barriersInst = new THREE.InstancedMesh(barrierGeom, barrierMat, barrierSpecs.length);
  barriersInst.name = 'NewMeridian_ConcreteBarriers';
  barriersInst.castShadow = true;
  barriersInst.receiveShadow = true;
  for (let i = 0; i < barrierSpecs.length; i++) {
    const [bx, bz, bry] = barrierSpecs[i];
    const by = getGroundHeight(bx, bz);
    dummy.position.set(bx, by, bz);
    dummy.rotation.set(0, bry, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    barriersInst.setMatrixAt(i, dummy.matrix);
    pushPropContactAO(bx, by, bz, bry, 3.65, 1.45);
    registerBoxCollider({ cx: bx, cy: by + 0.56, cz: bz, hx: 1.62, hy: 0.56, hz: 0.44, yaw: bry, isWaistHigh: true }, 'barrier');
    const sinB = Math.sin(bry);
    const cosB = Math.cos(bry);
    coverNodes.push(
      { position: new THREE.Vector3(bx + sinB * 1.15, by, bz + cosB * 1.15), normal: new THREE.Vector3(sinB, 0, cosB), isWaistHigh: true },
      { position: new THREE.Vector3(bx - sinB * 1.15, by, bz - cosB * 1.15), normal: new THREE.Vector3(-sinB, 0, -cosB), isWaistHigh: true }
    );
    vaultLinks.push({
      start: [bx - sinB * 1.85, by + 0.1, bz - cosB * 1.85],
      end: [bx + sinB * 1.85, by + 0.1, bz + cosB * 1.85],
      kind: 'vault',
      radius: 1.45,
      bidirectional: true
    });
  }
  barriersInst.instanceMatrix.needsUpdate = true;
  barriersInst.computeBoundingSphere();
  group.add(barriersInst);

  // Shared NeDO Draped Field Quarantine Tarps (1 DC InstancedMesh across Safehouse, Highway Pileup, V1 Medevac, Checkpoint Alpha & Ward 5 Courtyard!)
  const realTarp = extractCachedPropMesh(assets, 'assets/models/props/quarantine_tarp.glb', {
    targetHeightY: 1.2,
    trackGeom,
    trackMat,
    roughnessFloor: 0.45,
    metalnessCap: 0.35
  });
  if (realTarp) {
    const mats = Array.isArray(realTarp.material) ? realTarp.material : [realTarp.material];
    for (const m of mats) m.side = THREE.DoubleSide;
    const tarpSpecs: Array<[number, number, number]> = [
      [-77.2, 54.0, -0.22],   // Mercy St. Safehouse Armory supply stack
      [-80.2, -45.5, 0.34],   // Evacuation Highway Pileup medical convoy dump
      [-71.5, -13.6, 0.12],   // V1 West Medevac Pull-off draped medical crates
      [78.5, 51.5, 0.16],     // Quarantine Checkpoint Alpha Purge munitions
      [-116.5, 22.0, -0.18],  // Ward 5 East Courtyard staging bay
      [-18.0, 32.0, 0.25],    // Sector 7 South yard logistics
      [126.0, -14.0, -0.15],  // Sektor-9 West intake staging
      [-162.5, -267.0, 0.28], // Command FOB Vanguard ammo tarp under camo canopy
      [194.0, -252.0, -0.35], // Northern Timber Camp draped log stack tarp
      [-62.5, -114.5, 0.12]   // LZ VALKYRIE riverbank supply tarp
    ];
    const tarpsInst = new THREE.InstancedMesh(realTarp.geometry, realTarp.material, tarpSpecs.length);
    tarpsInst.name = 'NewMeridian_QuarantineTarpsGLB';
    tarpsInst.castShadow = false;
    tarpsInst.receiveShadow = true;
    for (let i = 0; i < tarpSpecs.length; i++) {
      const [tx, tz, tryaw] = tarpSpecs[i];
      const ty = getGroundHeight(tx, tz);
      dummy.position.set(tx, ty, tz);
      dummy.rotation.set(0, tryaw, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      tarpsInst.setMatrixAt(i, dummy.matrix);
      pushPropContactAO(tx, ty, tz, tryaw, 2.85, 2.15);
      registerBoxCollider({ cx: tx, cy: ty + 0.56, cz: tz, hx: 1.12, hy: 0.56, hz: 0.78, yaw: tryaw, isWaistHigh: true }, 'barrier');
    }
    tarpsInst.instanceMatrix.needsUpdate = true;
    tarpsInst.computeBoundingSphere();
    group.add(tarpsInst);
  }

  // Shared Roadway Vehicles: Ambulances (1 DC), Humvees (1 DC), Covered Cars (1 DC)
  const realAmbulance = extractCachedPropMesh(assets, 'assets/models/props/ambulance_van.glb', {
    targetDepthZ: 5.8,
    trackGeom,
    trackMat,
    roughnessFloor: 0.35,
    metalnessCap: 0.55
  });
  const ambSpecs: Array<[number, number, number, number?, number?, number?]> = [
    [-113.0, 16.5, 0.35],  // Ward 5 East Ambulance Courtyard
    [-97.5, 42.5, -0.45],  // Mercy St. Safehouse approach
    [-88.8, -50.8, 0.55],  // Evacuation Highway Pileup lead ambulance (>2.5m clear of contract_pileup)
    [-168.0, 102.0, 1.48], // South Ring Road abandoned EMS van
    [-72.5, -7.2, 1.42],   // V1 West Medevac Pull-off EMS unit
    [96.5, -7.2, -1.35],   // V4 East Causeway Approach EMS unit
    [22.0, -129.0, 1.48],  // Flooded Highway Village half-submerged EMS van (0.23m deep!)
    [36.5, -128.6, -1.32, 0.028, 0.062, -0.14] // Flooded Highway Village east tilted EMS wreck (replaces chunky tarp prism!)
  ];
  const ambInst = new THREE.InstancedMesh(
    realAmbulance ? realAmbulance.geometry : trackGeom(buildWreckedAmbulanceGeometry()),
    realAmbulance ? realAmbulance.material : clinicalWallMat,
    ambSpecs.length
  );
  ambInst.name = 'NewMeridian_AmbulancesGLB';
  ambInst.castShadow = true;
  ambInst.receiveShadow = true;
  for (let i = 0; i < ambSpecs.length; i++) {
    const [vx, vz, vry, vrx = 0, vrz = 0, sinkY = 0] = ambSpecs[i];
    const vy = getGroundHeight(vx, vz);
    if (!isInsideFlatDistrict(vx, vz) && vy > WATER_LEVEL_Y && vrx === 0 && vrz === 0) {
      composeSlopeGroundedMatrix(vx, vz, vry, 0.08, _owMat);
      ambInst.setMatrixAt(i, _owMat);
    } else {
      dummy.position.set(vx, vy + sinkY, vz);
      dummy.rotation.set(vrx, vry, vrz);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      ambInst.setMatrixAt(i, dummy.matrix);
    }
    pushPropContactAO(vx, vy, vz, vry, 3.15, 6.45);
    registerBoxCollider({ cx: vx, cy: vy + 1.25, cz: vz, hx: 1.22, hy: 1.25, hz: 2.85, yaw: vry }, 'railcar');
  }
  ambInst.instanceMatrix.needsUpdate = true;
  ambInst.computeBoundingSphere();
  cityPropsGroup.add(ambInst);

  const realHumvee = extractCachedPropMesh(assets, 'assets/models/props/humvee_m1009.glb', {
    targetDepthZ: 4.85,
    trackGeom,
    trackMat,
    roughnessFloor: 0.60,
    metalnessCap: 0.28
  });
  if (realHumvee) {
    const hMat = (Array.isArray(realHumvee.material) ? realHumvee.material[0] : realHumvee.material) as THREE.MeshStandardMaterial;
    if (hMat?.isMeshStandardMaterial) {
      const weatheredMap = enhanceHumveeAlbedo(hMat.map);
      if (weatheredMap) {
        hMat.map = weatheredMap;
      }
      hMat.envMapIntensity = 0.85;
      hMat.needsUpdate = true;
    }
  }
  const humveeSpecs: Array<[number, number, number, number?, number?, number?]> = [
    [77.5, 40.5, 0.25],     // Quarantine Checkpoint Alpha Purge Patrol
    [89.5, 59.5, -2.85],    // Checkpoint Alpha South Escort
    [-38.0, 26.0, 1.28],    // Sector 7 South Rail Outpost
    [114.0, -34.0, -0.75],  // Sektor-9 North Causeway Recon
    [42.0, -6.8, -1.65],    // V3 East Purge Blockade tactical Humvee
    [-148.0, -262.0, -0.58], // Command FOB Vanguard parked ridge Humvee (beside helipad!)
    [188.0, -246.0, 0.85],  // Northern Timber Camp yard utility truck
    [-24.0, -124.0, 1.25],  // Flooded Highway Village shore Humvee
    [2.0, -128.5, 1.68, 0.022, -0.056, -0.12] // Flooded Highway Village tilted Humvee wreck (replaces western tarp prism!)
  ];
  const humveeInst = new THREE.InstancedMesh(
    realHumvee ? realHumvee.geometry : trackGeom(buildArmoredHumveeGeometry()),
    realHumvee ? realHumvee.material : rustMat,
    humveeSpecs.length
  );
  humveeInst.name = 'NewMeridian_HumveesGLB';
  humveeInst.castShadow = true;
  humveeInst.receiveShadow = true;
  for (let i = 0; i < humveeSpecs.length; i++) {
    const [vx, vz, vry, vrx = 0, vrz = 0, sinkY = 0] = humveeSpecs[i];
    const vy = getGroundHeight(vx, vz);
    if (!isInsideFlatDistrict(vx, vz) && vy > WATER_LEVEL_Y && Math.abs(vy - 4.2) > 0.1 && vrx === 0 && vrz === 0) {
      composeSlopeGroundedMatrix(vx, vz, vry, 0.08, _owMat);
      humveeInst.setMatrixAt(i, _owMat);
    } else {
      dummy.position.set(vx, vy + sinkY, vz);
      dummy.rotation.set(vrx, vry, vrz);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      humveeInst.setMatrixAt(i, dummy.matrix);
    }
    pushPropContactAO(vx, vy, vz, vry, 2.95, 5.55);
    registerBoxCollider({ cx: vx, cy: vy + 1.05, cz: vz, hx: 1.15, hy: 1.05, hz: 2.42, yaw: vry }, 'railcar');
  }
  humveeInst.instanceMatrix.needsUpdate = true;
  humveeInst.computeBoundingSphere();
  group.add(humveeInst);

  const realCoveredCar = extractCachedPropMesh(assets, 'assets/models/props/covered_car.glb', {
    targetDepthZ: 4.4,
    trackGeom,
    trackMat,
    roughnessFloor: 0.56,
    metalnessCap: 0.24
  });
  if (realCoveredCar) {
    const carSpecs: Array<[number, number, number]> = [
      [-80.8, -54.0, -0.58],  // Highway Pileup civilian wreck 1
      [-88.4, -44.2, 0.88],   // Highway Pileup civilian wreck 2
      [-46.0, -101.0, 1.44],  // North Ring Road stranded sedan
      [48.0, 106.5, -1.62],   // South Ring Road stranded sedan
      [200.5, 44.0, 0.22],    // East Ring Ave stranded sedan
      [-46.5, -6.8, 1.68],    // V2 West Evac Convoy north shoulder sedan
      [-36.0, 7.0, -1.42],    // V2 West Evac Convoy south shoulder sedan
      [50.5, 6.8, 1.38],      // V3 East Purge Blockade south shoulder sedan
      [-114.2, -176.0, 0.14], // West Suspension Bridge north-span wrecked sedan (combat cover!)
      [-109.8, -158.0, -0.22], // West Suspension Bridge south-span wrecked sedan
      [196.0, -268.0, -0.4]   // Northern Timber Camp abandoned sedan
    ];
    const carsInst = new THREE.InstancedMesh(realCoveredCar.geometry, realCoveredCar.material, carSpecs.length);
    carsInst.name = 'NewMeridian_CoveredCarsGLB';
    carsInst.castShadow = true;
    carsInst.receiveShadow = true;
    for (let i = 0; i < carSpecs.length; i++) {
      const [vx, vz, vry] = carSpecs[i];
      const vy = getGroundHeight(vx, vz);
      dummy.position.set(vx, vy, vz);
      dummy.rotation.set(0, vry, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      carsInst.setMatrixAt(i, dummy.matrix);
      pushPropContactAO(vx, vy, vz, vry, 2.65, 5.05);
      registerBoxCollider({ cx: vx, cy: vy + 0.85, cz: vz, hx: 1.02, hy: 0.85, hz: 2.18, yaw: vry, isWaistHigh: true }, 'barrier');
    }
    carsInst.instanceMatrix.needsUpdate = true;
    carsInst.computeBoundingSphere();
    group.add(carsInst);
  }

  // Extract Shipping Container once so V3 Meridian Blvd blockade container stays always-visible (matching its collider)
  // AND Sektor-9 East Crane Yard reuses the exact same cached geometry/material!
  const realContainer = extractCachedPropMesh(assets, 'assets/models/props/shipping_container.glb', {
    targetDepthZ: 6.2,
    trackGeom,
    trackMat,
    roughnessFloor: 0.56,
    metalnessCap: 0.44
  });
  if (realContainer) {
    const roadContSpecs: Array<[number, number, number]> = [
      [34.5, 13.0, 1.54] // V3 East Purge Blockade south-shoulder quarantine container
    ];
    const roadContInst = new THREE.InstancedMesh(realContainer.geometry, realContainer.material, roadContSpecs.length);
    roadContInst.name = 'NewMeridian_RoadContainersGLB';
    roadContInst.castShadow = true;
    roadContInst.receiveShadow = true;
    for (let i = 0; i < roadContSpecs.length; i++) {
      const [cx, cz, cry] = roadContSpecs[i];
      const cy = getGroundHeight(cx, cz);
      dummy.position.set(cx, cy, cz);
      dummy.rotation.set(0, cry, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      roadContInst.setMatrixAt(i, dummy.matrix);
      pushPropContactAO(cx, cy, cz, cry, 3.25, 6.85);
      registerBoxCollider({ cx, cy: cy + 1.35, cz, hx: 1.3, hy: 1.35, hz: 3.1, yaw: cry }, 'railcar');
    }
    roadContInst.instanceMatrix.needsUpdate = true;
    roadContInst.computeBoundingSphere();
    cityPropsGroup.add(roadContInst);
  }

  // Meridian Blvd Shoulder Rubble Piles (1 DC InstancedMesh — V2, V3, V4)
  const realRubble = extractCachedPropMesh(assets, 'assets/models/props/rubble_pile.glb', {
    targetWidthX: 3.2,
    trackGeom,
    trackMat,
    roughnessFloor: 0.84,
    metalnessCap: 0.12
  });
  if (realRubble) {
    const rubbleSpecs: Array<[number, number, number]> = [
      [-41.0, -12.6, 0.35], // V2 West Evac Convoy north shoulder debris
      [-45.5, 12.8, -0.45], // V2 West Evac Convoy south shoulder debris
      [48.5, -12.4, 0.65],  // V3 East Purge Blockade north debris
      [112.0, 12.2, -0.8]   // V4 East Causeway Approach south debris
    ];
    const rubbleInst = new THREE.InstancedMesh(realRubble.geometry, realRubble.material, rubbleSpecs.length);
    rubbleInst.name = 'NewMeridian_RubblePilesGLB';
    rubbleInst.castShadow = false;
    rubbleInst.receiveShadow = true;
    for (let i = 0; i < rubbleSpecs.length; i++) {
      const [rx, rz, rry] = rubbleSpecs[i];
      const ry = getGroundHeight(rx, rz);
      dummy.position.set(rx, ry, rz);
      dummy.rotation.set(0, rry, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      rubbleInst.setMatrixAt(i, dummy.matrix);
      pushPropContactAO(rx, ry, rz, rry, 3.65, 3.65);
      registerBoxCollider({ cx: rx, cy: ry + 0.42, cz: rz, hx: 1.42, hy: 0.42, hz: 1.42, yaw: rry, isWaistHigh: true }, 'barrier');
    }
    rubbleInst.instanceMatrix.needsUpdate = true;
    rubbleInst.computeBoundingSphere();
    cityPropsGroup.add(rubbleInst);
  }

  // Meridian Blvd Portable Quarantine Floodlights (1 DC InstancedMesh — V1, V3, V4; restrained bloom-safe emissive)
  const realFloodLight = extractCachedPropMesh(assets, 'assets/models/props/flood_light.glb', {
    targetWidthX: 2.5,
    trackGeom,
    trackMat,
    roughnessFloor: 0.42,
    metalnessCap: 0.55
  });
  if (realFloodLight) {
    const flMats = Array.isArray(realFloodLight.material) ? realFloodLight.material : [realFloodLight.material];
    for (let mi = 0; mi < flMats.length; mi++) {
      const sm = flMats[mi] as THREE.MeshStandardMaterial;
      if (sm && typeof sm.emissiveIntensity === 'number' && sm.emissiveIntensity > 2.2) {
        sm.emissiveIntensity = 2.2;
      }
    }
    const floodSpecs: Array<[number, number, number]> = [
      [-74.2, -11.6, 0.45],   // V1 West Medevac Pull-off floodlight
      [38.5, -11.4, -0.35],   // V3 East Purge Blockade north floodlight
      [60.0, 12.2, 2.8],      // V3 East Purge Blockade south floodlight
      [110.5, -11.2, -0.6],   // V4 East Causeway Approach floodlight
      [-153.5, -271.5, 0.72]  // Command FOB Vanguard helipad worklight
    ];
    const floodInst = new THREE.InstancedMesh(realFloodLight.geometry, realFloodLight.material, floodSpecs.length);
    floodInst.name = 'NewMeridian_FloodLightsGLB';
    floodInst.castShadow = false;
    floodInst.receiveShadow = true;
    for (let i = 0; i < floodSpecs.length; i++) {
      const [fx, fz, fry] = floodSpecs[i];
      const fy = getGroundHeight(fx, fz);
      dummy.position.set(fx, fy, fz);
      dummy.rotation.set(0, fry, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      floodInst.setMatrixAt(i, dummy.matrix);
      pushPropContactAO(fx, fy, fz, fry, 2.8, 1.55);
      registerBoxCollider({ cx: fx, cy: fy + 0.62, cz: fz, hx: 1.22, hy: 0.62, hz: 0.62, yaw: fry, isWaistHigh: true }, 'barrier');
    }
    floodInst.instanceMatrix.needsUpdate = true;
    floodInst.computeBoundingSphere();
    group.add(floodInst);
  }

  // Grounded Contact-AO Shadow Decals under all parked vehicles, barriers, tarps, containers, rubble & floodlights (1 DC!)
  if (propContactAoSpecs.length > 0) {
    const propAoTex = trackTex(createPropContactAOTexture());
    const propAoGeom = trackGeom(new THREE.PlaneGeometry(1, 1));
    propAoGeom.rotateX(-Math.PI * 0.5);
    const propAoMat = trackMat(
      new THREE.MeshBasicMaterial({
        map: propAoTex,
        transparent: true,
        opacity: 0.62,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -2,
        polygonOffsetUnits: -2
      })
    );
    const propAoInst = new THREE.InstancedMesh(propAoGeom, propAoMat, propContactAoSpecs.length);
    propAoInst.name = 'NewMeridian_PropContactAO';
    propAoInst.castShadow = false;
    propAoInst.receiveShadow = false;
    propAoInst.renderOrder = 1;
    for (let i = 0; i < propContactAoSpecs.length; i++) {
      const [ax, ay, az, ary, asx, asz] = propContactAoSpecs[i];
      dummy.position.set(ax, ay, az);
      dummy.rotation.set(0, ary, 0);
      dummy.scale.set(asx, 1, asz);
      dummy.updateMatrix();
      propAoInst.setMatrixAt(i, dummy.matrix);
    }
    propAoInst.instanceMatrix.needsUpdate = true;
    propAoInst.computeBoundingSphere();
    group.add(propAoInst);
  }

  // =========================================================================
  // 6. WORLD STREAMER — 6 STREAMED DISTRICTS (3 existing city + 3 outer biomes!)
  // =========================================================================

  // -------------------------------------------------------------------------
  // DISTRICT 1: WARD 5 QUARANTINE HOSPITAL (Center: -155, 0)
  // -------------------------------------------------------------------------
  const w5Detail = new THREE.Group();
  w5Detail.name = 'District_Ward5_Detail';
  const w5Horizon = new THREE.Group();
  w5Horizon.name = 'District_Ward5_Horizon';
  group.add(w5Detail, w5Horizon);

  // Horizon Shell — flat precast concrete hospital matte facade walls + flat concrete roof caps (0 curved 2D projection!)
  const w5HorizonFacadesMesh = new THREE.Mesh(
    trackGeom(
      mergeAndDispose([
        ...makePlanarFacadeWalls(62, 6.8, 88, -155, 0, 0, 32.0, 18.0),
        ...makePlanarFacadeWalls(28, 4.4, 34, -155, 6.8, -8, 32.0, 18.0)
      ])
    ),
    matteHospitalFacadeMat
  );
  w5HorizonFacadesMesh.name = 'Ward5_HorizonShell_Facades';
  const w5HorizonMesh = new THREE.Mesh(
    trackGeom(
      mergeAndDispose([
        makeWorldTiledBox(62.4, 0.45, 88.4, -155, 6.9, 0, 1, 1, 5.0),
        makeWorldTiledBox(28.4, 0.45, 34.4, -155, 11.3, -8, 1, 1, 5.0),
        makeWorldTiledBox(12, 2.8, 12, -144, 8.2, 20, 1, 1, 5.0)
      ])
    ),
    concreteWallMat
  );
  w5HorizonMesh.name = 'Ward5_HorizonShell';
  w5Horizon.add(w5HorizonFacadesMesh, w5HorizonMesh);

  // Clinical interior tiled floor (wetPuddles: false!)
  const w5FloorGeom = trackGeom(new THREE.PlaneGeometry(62, 88));
  w5FloorGeom.rotateX(-Math.PI * 0.5);
  ensureUV1(w5FloorGeom);
  const w5FloorMesh = new THREE.Mesh(w5FloorGeom, clinicalTileMat);
  w5FloorMesh.position.set(-155, 0.025, 0);
  w5FloorMesh.receiveShadow = true;
  w5Detail.add(w5FloorMesh);

  // Hospital walls (clean world-tiled UVs, WIDE open East Ambulance Gate, North & South flanking gates!)
  const w5Walls: THREE.BufferGeometry[] = [];
  const addW5Wall = (cx: number, cz: number, w: number, h: number, d: number) => {
    w5Walls.push(makeWorldTiledBox(w, h, d, cx, h * 0.5, cz, 1, 1, 4.0));
    registerBoxCollider({ cx, cy: h * 0.5, cz, hx: w * 0.5, hy: h * 0.5, hz: d * 0.5 }, 'building');
  };
  // West solid facade (x = -186)
  addW5Wall(-186, 0, 1.0, 6.4, 88);
  // East facade (x = -124) with wide 18m Ambulance Gate opening across Meridian Blvd (z in [-9..+9])
  addW5Wall(-124, -26.5, 1.0, 6.4, 35);
  addW5Wall(-124, 26.5, 1.0, 6.4, 35);
  // North facade (z = -44) with 14m North Morgue Breach opening (x in [-162..-148])
  addW5Wall(-174, -44, 24, 6.4, 1.0);
  addW5Wall(-136, -44, 24, 6.4, 1.0);
  // South facade (z = +44) with 14m South Triage Exit opening (x in [-162..-148])
  addW5Wall(-174, 44, 24, 6.4, 1.0);
  addW5Wall(-136, 44, 24, 6.4, 1.0);
  // West Triage interior bulkhead (x = -168) leaving exact 6.0m bio-curtain doorways at z = -16 and z = +16 + 9.0m central archway!
  addW5Wall(-168, -31.25, 0.65, 5.4, 24.5);
  addW5Wall(-168, -8.75, 0.65, 5.4, 8.5);
  addW5Wall(-168, 8.75, 0.65, 5.4, 8.5);
  addW5Wall(-168, 31.25, 0.65, 5.4, 24.5);
  // North Morgue interior Red-Zone bulkhead (z = -22) flush to outer walls with exact 6.0m doorways at x = -155 and x = -138!
  addW5Wall(-176.9125, -22, 17.175, 5.4, 0.65);
  addW5Wall(-162.8375, -22, 9.675, 5.4, 0.65);
  addW5Wall(-146.5, -22, 11.0, 5.4, 0.65);
  addW5Wall(-129.75, -22, 10.5, 5.4, 0.65);
  // 1.45m overhead doorway lintels (bottom y=3.95m, top y=5.40m) merged into w5Walls (0 extra DC!) so bio-curtains sit flush with zero top gap
  w5Walls.push(
    makeWorldTiledBox(0.65, 1.45, 6.2, -168.0, 4.675, -16.0, 1, 1, 4.0),
    makeWorldTiledBox(0.65, 1.45, 6.2, -168.0, 4.675, 16.0, 1, 1, 4.0),
    makeWorldTiledBox(6.2, 1.45, 0.65, -155.0, 4.675, -22.0, 1, 1, 4.0),
    makeWorldTiledBox(6.2, 1.45, 0.65, -138.0, 4.675, -22.0, 1, 1, 4.0)
  );
  // Central Nurse Hub low waist-high counters (x in [-160..-148], z in [-7..+7], open E/W doors)
  w5Walls.push(
    makeWorldTiledBox(11.6, 1.15, 0.55, -154, 0.575, -6.8, 1, 1, 4.0),
    makeWorldTiledBox(11.6, 1.15, 0.55, -154, 0.575, 6.8, 1, 1, 4.0)
  );
  registerBoxCollider({ cx: -154, cy: 0.575, cz: -6.8, hx: 5.8, hy: 0.575, hz: 0.3, isWaistHigh: true }, 'barrier');
  registerBoxCollider({ cx: -154, cy: 0.575, cz: 6.8, hx: 5.8, hy: 0.575, hz: 0.3, isWaistHigh: true }, 'barrier');

  const w5WallMesh = new THREE.Mesh(trackGeom(mergeAndDispose(w5Walls)), clinicalWallMat);
  w5WallMesh.name = 'Ward5_Walls';
  w5WallMesh.castShadow = true;
  w5WallMesh.receiveShadow = true;
  w5Detail.add(w5WallMesh);

  // Ward 5 Roof Beam Framing + Ambulance Gate Header + Clinical Fluorescent Ceiling Strips (2 DC)
  const w5SteelMesh = new THREE.Mesh(
    trackGeom(
      mergeAndDispose([
        makePositionedBox(1.4, 1.1, 18.8, -124, 5.85, 0),
        makePositionedBox(14.8, 1.1, 1.4, -155, 5.85, -44),
        makePositionedBox(14.8, 1.1, 1.4, -155, 5.85, 44),
        // Partial perimeter roof canopies (open central atrium courtyard skylight lets crisp sunlight/shadows flood in!)
        makePositionedBox(19.0, 0.35, 88, -176.5, 6.55, 0),
        makePositionedBox(62.0, 0.35, 22, -155, 6.55, -33),
        makePositionedBox(12.2, 0.25, 14.2, -154, 3.85, 0)
      ])
    ),
    metalMat
  );
  w5SteelMesh.name = 'Ward5_SteelCanopies';
  w5SteelMesh.castShadow = true;
  w5SteelMesh.receiveShadow = true;
  w5Detail.add(w5SteelMesh);

  const w5GlassMesh = new THREE.Mesh(
    trackGeom(
      mergeAndDispose([
        makePositionedBox(11.4, 2.4, 0.12, -154, 2.45, -6.8),
        makePositionedBox(11.4, 2.4, 0.12, -154, 2.45, 6.8)
      ])
    ),
    glassMat
  );
  w5GlassMesh.name = 'Ward5_NurseHubGlass';
  w5Detail.add(w5GlassMesh);

  const w5LightsMesh = new THREE.Mesh(
    trackGeom(
      mergeAndDispose([
        makePositionedBox(8.5, 0.12, 0.55, -154, 3.68, 0),
        makePositionedBox(0.55, 0.12, 16.0, -176, 6.3, -16),
        makePositionedBox(0.55, 0.12, 16.0, -176, 6.3, 16),
        makePositionedBox(14.0, 0.12, 0.55, -155, 6.3, -33),
        makePositionedBox(0.4, 0.4, 16.0, -123.3, 5.95, 0)
      ])
    ),
    clinicalStripMat
  );
  w5LightsMesh.name = 'Ward5_ClinicalStrips';
  w5Detail.add(w5LightsMesh);

  // NeDO-baked Bio-Curtains mounted flush across Ward 5's 4 interior bulkhead doorways (1 DC!)
  const realBioCurtain = extractCachedPropMesh(assets, 'assets/models/props/bio_curtain.glb', {
    targetWidthX: 5.6,
    offsetY: 0.12,
    trackGeom,
    trackMat,
    roughnessFloor: 0.32,
    metalnessCap: 0.88
  });
  if (realBioCurtain) {
    if (realBioCurtain.geometry.boundingBox) {
      const railShiftZ = realBioCurtain.geometry.boundingBox.max.z - 0.06;
      realBioCurtain.geometry.translate(0, 0, -railShiftZ);
      realBioCurtain.geometry.computeBoundingBox();
      realBioCurtain.geometry.computeBoundingSphere();
    }
    const cMats = Array.isArray(realBioCurtain.material) ? realBioCurtain.material : [realBioCurtain.material];
    for (const m of cMats) m.side = THREE.DoubleSide;
    const curtainSpecs: Array<[number, number, number, number]> = [
      [-168.0, -16.0, -Math.PI * 0.5, 1.09],
      [-168.0, 16.0, -Math.PI * 0.5, 1.09],
      [-155.0, -22.0, 0, 1.09],
      [-138.0, -22.0, 0, 1.09]
    ];
    const bioInst = new THREE.InstancedMesh(realBioCurtain.geometry, realBioCurtain.material, curtainSpecs.length);
    bioInst.name = 'Ward5_BioCurtainsGLB';
    bioInst.receiveShadow = true;
    for (let i = 0; i < curtainSpecs.length; i++) {
      const [cx, cz, cry, sx] = curtainSpecs[i];
      dummy.position.set(cx, 0, cz);
      dummy.rotation.set(0, cry, 0);
      dummy.scale.set(sx, 1, 1);
      dummy.updateMatrix();
      bioInst.setMatrixAt(i, dummy.matrix);
    }
    bioInst.instanceMatrix.needsUpdate = true;
    bioInst.computeBoundingSphere();
    w5Detail.add(bioInst);
  }

  // Ward 5 Hospital Beds (1 DC) & Medical Trolleys (1 DC)
  const realBed = extractCachedPropMesh(assets, 'assets/models/props/hospital_bed.glb', {
    targetDepthZ: 2.25,
    trackGeom,
    trackMat,
    roughnessFloor: 0.4,
    metalnessCap: 0.65
  });
  const bedCoords: Array<[number, number, number]> = [
    [-178, -32, Math.PI * 0.5], [-178, -24, Math.PI * 0.5], [-178, -6, Math.PI * 0.5],
    [-178, 8, Math.PI * 0.5], [-178, 24, Math.PI * 0.5], [-178, 34, Math.PI * 0.5],
    [-136, 22, -0.3], [-144, 30, 0.25]
  ];
  const bedsInst = new THREE.InstancedMesh(
    realBed ? realBed.geometry : trackGeom(buildHospitalGurneyGeometry()),
    realBed ? realBed.material : metalMat,
    bedCoords.length
  );
  bedsInst.name = 'Ward5_HospitalBedsGLB';
  bedsInst.castShadow = false;
  bedsInst.receiveShadow = true;
  for (let i = 0; i < bedCoords.length; i++) {
    const [bx, bz, bry] = bedCoords[i];
    dummy.position.set(bx, 0.02, bz);
    dummy.rotation.set(0, bry, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    bedsInst.setMatrixAt(i, dummy.matrix);
    registerBoxCollider({ cx: bx, cy: 0.55, cz: bz, hx: 0.58, hy: 0.55, hz: 1.15, yaw: bry, isWaistHigh: true }, 'barrier');
  }
  bedsInst.instanceMatrix.needsUpdate = true;
  bedsInst.computeBoundingSphere();
  w5Detail.add(bedsInst);

  const realTrolley = extractCachedPropMesh(assets, 'assets/models/props/medical_trolley.glb', {
    targetHeightY: 0.98,
    trackGeom,
    trackMat,
    roughnessFloor: 0.36,
    metalnessCap: 0.72
  });
  if (realTrolley) {
    const trolleyCoords: Array<[number, number, number]> = [
      [-158, -32, 0.2], [-142, -33, -0.4], [-140, -12, 0.5],
      [-160, 18, -0.25], [-134, 14, 0.8], [-152, 26, 0.1]
    ];
    const trolleysInst = new THREE.InstancedMesh(realTrolley.geometry, realTrolley.material, trolleyCoords.length);
    trolleysInst.name = 'Ward5_MedTrolleysGLB';
    trolleysInst.receiveShadow = true;
    for (let i = 0; i < trolleyCoords.length; i++) {
      const [tx, tz, tryaw] = trolleyCoords[i];
      dummy.position.set(tx, 0.02, tz);
      dummy.rotation.set(0, tryaw, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      trolleysInst.setMatrixAt(i, dummy.matrix);
      registerBoxCollider({ cx: tx, cy: 0.48, cz: tz, hx: 0.46, hy: 0.48, hz: 0.34, yaw: tryaw, isWaistHigh: true });
    }
    trolleysInst.instanceMatrix.needsUpdate = true;
    trolleysInst.computeBoundingSphere();
    w5Detail.add(trolleysInst);
  }

  minimapFeatures.push({
    type: 'rect',
    x: -155,
    z: 0,
    w: 62,
    h: 88,
    fill: 'rgba(54, 214, 184, 0.11)',
    stroke: 'rgba(54, 214, 184, 0.72)',
    lineWidth: 2,
    label: 'WARD 5 HOSPITAL',
    labelColor: '#5eead4'
  });

  worldStreamer.registerDistrict({
    id: 'ward5',
    name: 'Ward 5 Quarantine Hospital',
    centerX: -155,
    centerZ: 0,
    radius: 42,
    activateDist: 85,
    deactivateDist: 105,
    detailGroup: w5Detail,
    horizonShell: w5Horizon
  });

  // -------------------------------------------------------------------------
  // DISTRICT 2: SECTOR 7 URBAN RAIL SWITCHYARD (Center: 0, 0)
  // -------------------------------------------------------------------------
  const s7Detail = new THREE.Group();
  s7Detail.name = 'District_Sector7_Detail';
  const s7Horizon = new THREE.Group();
  s7Horizon.name = 'District_Sector7_Horizon';
  group.add(s7Detail, s7Horizon);

  // Horizon Shell (1 DC — world-tiled red-brick PBR depot, Watchtower & Gantry Arch silhouette, 0 extra materials!)
  const s7HorizonMesh = new THREE.Mesh(
    trackGeom(
      mergeAndDispose([
        makeWorldTiledBox(26, 6.2, 26, -45, 3.1, -38, 1, 1, 3.6), // NW Brick Depot silhouette
        makeWorldTiledBox(10, 6.4, 10, 33, 3.2, 37, 1, 1, 3.6),   // SE Watchtower silhouette
        makeWorldTiledBox(1.8, 10.6, 1.8, -4, 5.3, -12, 1, 1, 3.6),
        makeWorldTiledBox(1.8, 10.6, 1.8, -4, 5.3, 12, 1, 1, 3.6),
        makeWorldTiledBox(2.2, 1.8, 26.0, -4, 10.2, 0, 1, 1, 3.6) // Quarantine Gantry Arch
      ])
    ),
    brickMat
  );
  s7HorizonMesh.name = 'Sector7_HorizonShell';
  s7Horizon.add(s7HorizonMesh);

  // Gravel Rail Ballast Beds (3 parallel N-S switchyard tracks at x = -22, 0, +22, interrupted cleanly across Meridian Blvd!)
  const s7GravelParts: THREE.BufferGeometry[] = [];
  const s7SteelParts: THREE.BufferGeometry[] = [];
  const trackXs = [-22, 0, 22];
  for (let ti = 0; ti < trackXs.length; ti++) {
    const tx = trackXs[ti];
    // North track ballast (z in [-72..-11]) & South track ballast (z in [+11..+72])
    s7GravelParts.push(
      makeWorldTiledBox(4.6, 0.1, 61, tx, 0.05, -41.5, 28, 18, 4.5),
      makeWorldTiledBox(4.6, 0.1, 61, tx, 0.05, 41.5, 28, 18, 4.5)
    );
    // Steel rails running straight across the grade crossing (flush at y=0.06 on road, 0.13 on ballast)
    s7SteelParts.push(
      makePositionedBox(0.14, 0.08, 144, tx - 0.78, 0.09, 0),
      makePositionedBox(0.14, 0.08, 144, tx + 0.78, 0.09, 0)
    );
    minimapFeatures.push({
      type: 'line',
      x0: tx,
      z0: -72,
      x1: tx,
      z1: 72,
      stroke: 'rgba(180, 195, 212, 0.42)',
      lineWidth: 2,
      dashed: true
    });
  }
  const s7GravelMesh = new THREE.Mesh(trackGeom(mergeAndDispose(s7GravelParts)), gravelMat);
  s7GravelMesh.name = 'Sector7_RailBallast';
  s7GravelMesh.receiveShadow = true;
  s7Detail.add(s7GravelMesh);

  // Quarantine Gantry Arch spanning Meridian Blvd at x = -4 + SE Watchtower elevated deck (y=2.8m) & ramp!
  s7SteelParts.push(
    // Gantry Arch piers (outside the 18m roadway at z = ±12.2!)
    makePositionedBox(1.4, 10.6, 1.4, -4, 5.3, -12.2),
    makePositionedBox(1.4, 10.6, 1.4, -4, 5.3, 12.2),
    makePositionedBox(1.8, 1.4, 26.4, -4, 10.2, 0),
    // SE Purge Watchtower elevated steel deck (x in [28..38], z in [32..42], y=2.8m) + West Ramp (x in [19..28]) + canopy roof
    makeWorldTiledBox(10.0, WATCH_Y, 10.0, 33, WATCH_Y * 0.5, 37, 2, 2, 3.6),
    makeSlopedRampX(19, 0, 28, WATCH_Y, 37, 5.0, 0.3),
    makePositionedBox(0.32, 3.2, 0.32, 28.4, WATCH_Y + 1.6, 32.4),
    makePositionedBox(0.32, 3.2, 0.32, 37.6, WATCH_Y + 1.6, 32.4),
    makePositionedBox(0.32, 3.2, 0.32, 28.4, WATCH_Y + 1.6, 41.6),
    makePositionedBox(0.32, 3.2, 0.32, 37.6, WATCH_Y + 1.6, 41.6),
    makePositionedBox(10.6, 0.28, 10.6, 33, WATCH_Y + 3.24, 37),
    // Waist-high deck rails (open on West ramp x=28)
    makePositionedBox(9.8, 1.0, 0.24, 33, WATCH_Y + 0.5, 32.15),
    makePositionedBox(9.8, 1.0, 0.24, 33, WATCH_Y + 0.5, 41.85),
    makePositionedBox(0.24, 1.0, 9.8, 37.85, WATCH_Y + 0.5, 37)
  );
  walkableNavParts.push(
    makePositionedBox(10.0, 0.25, 10.0, 33, WATCH_Y - 0.1, 37),
    makeSlopedRampX(19, 0, 28, WATCH_Y, 37, 5.0, 0.25)
  );
  registerBoxCollider({ cx: -4, cy: 5.3, cz: -12.2, hx: 0.78, hy: 5.3, hz: 0.78 }, 'building');
  registerBoxCollider({ cx: -4, cy: 5.3, cz: 12.2, hx: 0.78, hy: 5.3, hz: 0.78 }, 'building');
  // Watchtower solid ground plinth sides (open West ramp x=28!) & deck waist-high rails
  registerBoxCollider({ cx: 33, cy: WATCH_Y * 0.5, cz: 32.2, hx: 5.0, hy: WATCH_Y * 0.5, hz: 0.35 }, 'watchtower');
  registerBoxCollider({ cx: 33, cy: WATCH_Y * 0.5, cz: 41.8, hx: 5.0, hy: WATCH_Y * 0.5, hz: 0.35 });
  registerBoxCollider({ cx: 37.8, cy: WATCH_Y * 0.5, cz: 37.0, hx: 0.35, hy: WATCH_Y * 0.5, hz: 5.0 });
  registerBoxCollider({ cx: 33, cy: WATCH_Y + 0.5, cz: 32.15, hx: 4.9, hy: 0.5, hz: 0.2, isWaistHigh: true });
  registerBoxCollider({ cx: 33, cy: WATCH_Y + 0.5, cz: 41.85, hx: 4.9, hy: 0.5, hz: 0.2, isWaistHigh: true });
  registerBoxCollider({ cx: 37.85, cy: WATCH_Y + 0.5, cz: 37.0, hx: 0.2, hy: 0.5, hz: 4.9, isWaistHigh: true });

  const s7SteelMesh = new THREE.Mesh(trackGeom(mergeAndDispose(s7SteelParts)), metalMat);
  s7SteelMesh.name = 'Sector7_RailsGantryWatchtower';
  s7SteelMesh.castShadow = true;
  s7SteelMesh.receiveShadow = true;
  s7Detail.add(s7SteelMesh);

  // NW Brick Freight Depot (x in [-58..-32], z in [-52..-24], open East & South cargo doors -> walk-through!)
  const s7BrickParts: THREE.BufferGeometry[] = [];
  const addBrickWall = (cx: number, cz: number, w: number, h: number, d: number) => {
    s7BrickParts.push(makeWorldTiledBox(w, h, d, cx, h * 0.5, cz, 1, 1, 3.6));
    registerBoxCollider({ cx, cy: h * 0.5, cz, hx: w * 0.5, hy: h * 0.5, hz: d * 0.5 }, 'building');
  };
  addBrickWall(-58, -38, 0.9, 6.0, 28); // West wall
  addBrickWall(-45, -52, 26, 6.0, 0.9); // North wall
  addBrickWall(-32, -46.5, 0.9, 6.0, 11); // East wall north of bay door
  addBrickWall(-32, -29.5, 0.9, 6.0, 11); // East wall south of bay door (6m open bay door at z=-38!)
  addBrickWall(-51.5, -24, 13, 6.0, 0.9); // South wall west of bay door
  addBrickWall(-36.5, -24, 9, 6.0, 0.9);  // South wall east of bay door (4m open bay door at x=-43!)
  const s7BrickMesh = new THREE.Mesh(trackGeom(mergeAndDispose(s7BrickParts)), brickMat);
  s7BrickMesh.name = 'Sector7_BrickFreightDepot';
  s7BrickMesh.castShadow = true;
  s7BrickMesh.receiveShadow = true;
  s7Detail.add(s7BrickMesh);

  // Corrugated Freight Railcars + Brick Depot Roof (1 DC!)
  const s7CorrParts: THREE.BufferGeometry[] = [
    makeWorldTiledBox(27.2, 0.35, 29.2, -45, 6.18, -38, 1, 1, 4.0)
  ];
  const railcarSpecs: Array<[number, number, number]> = [
    [-22, -32, 16.5], [0, -48, 17.0], [0, -24, 14.5], [22, -58, 16.0],
    [-22, 34, 16.5], [0, 46, 17.5], [22, 20, 13.5]
  ];
  for (let i = 0; i < railcarSpecs.length; i++) {
    const [rx, rz, rlen] = railcarSpecs[i];
    s7CorrParts.push(makeWorldTiledBox(3.4, 3.6, rlen, rx, 2.25, rz, 1, 1, 3.8));
    registerBoxCollider({ cx: rx, cy: 2.0, cz: rz, hx: 1.75, hy: 2.0, hz: rlen * 0.5 }, 'railcar');
    coverNodes.push(
      { position: new THREE.Vector3(rx - 2.6, 0, rz), normal: new THREE.Vector3(-1, 0, 0), isWaistHigh: false },
      { position: new THREE.Vector3(rx + 2.6, 0, rz), normal: new THREE.Vector3(1, 0, 0), isWaistHigh: false }
    );
  }
  const s7CorrMesh = new THREE.Mesh(trackGeom(mergeAndDispose(s7CorrParts)), corrugatedMat);
  s7CorrMesh.name = 'Sector7_FreightRailcars';
  s7CorrMesh.castShadow = true;
  s7CorrMesh.receiveShadow = true;
  s7Detail.add(s7CorrMesh);

  // Sector 7 Generators (1 DC) + Ammo Boxes (1 DC)
  const realGen = extractCachedPropMesh(assets, 'assets/models/props/generator.glb', {
    targetDepthZ: 2.2,
    trackGeom,
    trackMat,
    roughnessFloor: 0.45,
    metalnessCap: 0.55
  });
  if (realGen) {
    const genCoords: Array<[number, number, number]> = [
      [-38, -34, 0.3], [22, 38, -0.4], [-10, 18, 0.2], [44, -18, 1.4]
    ];
    const gensInst = new THREE.InstancedMesh(realGen.geometry, realGen.material, genCoords.length);
    gensInst.name = 'Sector7_GeneratorsGLB';
    gensInst.castShadow = false;
    gensInst.receiveShadow = true;
    for (let i = 0; i < genCoords.length; i++) {
      const [gx, gz, gry] = genCoords[i];
      dummy.position.set(gx, 0, gz);
      dummy.rotation.set(0, gry, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      gensInst.setMatrixAt(i, dummy.matrix);
      registerBoxCollider({ cx: gx, cy: 0.72, cz: gz, hx: 0.75, hy: 0.72, hz: 1.12, yaw: gry, isWaistHigh: true }, 'barrier');
    }
    gensInst.instanceMatrix.needsUpdate = true;
    gensInst.computeBoundingSphere();
    s7Detail.add(gensInst);
  }

  minimapFeatures.push({
    type: 'rect',
    x: 0,
    z: 0,
    w: 132,
    h: 124,
    fill: 'rgba(230, 168, 50, 0.09)',
    stroke: 'rgba(230, 168, 50, 0.65)',
    lineWidth: 2,
    label: 'SECTOR 7 RAIL YARD',
    labelColor: '#facc15'
  });

  worldStreamer.registerDistrict({
    id: 'sector7',
    name: 'Sector 7 Urban Rail Switchyard',
    centerX: 0,
    centerZ: 0,
    radius: 50,
    activateDist: 82,
    deactivateDist: 100,
    detailGroup: s7Detail,
    horizonShell: s7Horizon
  });

  // -------------------------------------------------------------------------
  // DISTRICT 3: SEKTOR-9 INDUSTRIAL FOUNDRY (Center: +158, 0)
  // -------------------------------------------------------------------------
  const s9Detail = new THREE.Group();
  s9Detail.name = 'District_Sektor9_Detail';
  const s9Horizon = new THREE.Group();
  s9Horizon.name = 'District_Sektor9_Horizon';
  group.add(s9Detail, s9Horizon);

  // Horizon Shell — flat industrial brick matte perimeter walls + corrugated roof monitor & twin 26m smokestacks
  const s9HorizonFacadesMesh = new THREE.Mesh(
    trackGeom(mergeAndDispose(makePlanarFacadeWalls(70, 9.2, 82, 155, 0, 0, 16.0, 9.2))),
    matteIndustrialFacadeMat
  );
  s9HorizonFacadesMesh.name = 'Sektor9_HorizonShell_Facades';
  const s9HorizonMesh = new THREE.Mesh(
    trackGeom(
      mergeAndDispose([
        makeWorldTiledBox(70.4, 0.45, 82.4, 155, 9.3, 0, 1, 1, 4.5),
        makeWorldTiledBox(48, 3.6, 22, 155, 11.0, 0, 1, 1, 4.5),
        makePositionedCylinder(1.8, 2.8, 26.0, 10, 146, 13.0, -34),
        makePositionedCylinder(1.8, 2.8, 26.0, 10, 164, 13.0, -34)
      ])
    ),
    corrugatedMat
  );
  s9HorizonMesh.name = 'Sektor9_HorizonShell';
  s9Horizon.add(s9HorizonFacadesMesh, s9HorizonMesh);

  // Sektor-9 Foundry Corrugated Exterior Walls (open West Tunnel Arch onto Meridian Blvd, North/South Ring bays, East Crane Yard!)
  const s9CorrParts: THREE.BufferGeometry[] = [];
  const addS9Wall = (cx: number, cz: number, w: number, h: number, d: number) => {
    s9CorrParts.push(makeWorldTiledBox(w, h, d, cx, h * 0.5, cz, 1, 1, 4.0));
    registerBoxCollider({ cx, cy: h * 0.5, cz, hx: w * 0.5, hy: h * 0.5, hz: d * 0.5 }, 'building');
  };
  // West wall (x = +118) leaving wide 18m Foundry Tunnel Arch across Meridian Blvd (z in [-9..+9])
  addS9Wall(118, -26.5, 1.0, 8.6, 35);
  addS9Wall(118, 26.5, 1.0, 8.6, 35);
  // North wall (z = -44) leaving 16m North Bay door (x in [147..163])
  addS9Wall(132.5, -44, 29, 8.6, 1.0);
  addS9Wall(176.5, -44, 27, 8.6, 1.0);
  // South wall (z = +44) leaving 16m South Bay door (x in [147..163])
  addS9Wall(132.5, 44, 29, 8.6, 1.0);
  addS9Wall(176.5, 44, 27, 8.6, 1.0);
  // East Foundry Gate piers (x = +190, wide open 26m East Crane Yard opening at z in [-13..+13])
  addS9Wall(190, -28.5, 1.0, 8.6, 31);
  addS9Wall(190, 28.5, 1.0, 8.6, 31);
  // Roof Monitor Side Bays (keeping open central daylight skylight)
  s9CorrParts.push(
    makeWorldTiledBox(73, 0.4, 20, 154, 8.8, -34, 1, 1, 4.5),
    makeWorldTiledBox(73, 0.4, 20, 154, 8.8, 34, 1, 1, 4.5),
    makeWorldTiledBox(1.4, 2.2, 20, 118, 7.5, 0, 1, 1, 4.0) // West Tunnel Arch lintel
  );
  const s9CorrMesh = new THREE.Mesh(trackGeom(mergeAndDispose(s9CorrParts)), corrugatedMat);
  s9CorrMesh.name = 'Sektor9_FoundryWalls';
  s9CorrMesh.castShadow = true;
  s9CorrMesh.receiveShadow = true;
  s9Detail.add(s9CorrMesh);

  // Elevated North & South Industrial Steel Catwalks (y=3.2m, x in [132..174]) + 4 Walkable Ramps (5.5m East landing apron!) + Twin 26m Smokestacks
  const s9DeckParts: THREE.BufferGeometry[] = [
    // North Catwalk solid bulkhead deck (x in [132..174], z in [-30..-24], y=3.2m) + West/East Ramps
    makeWorldTiledBox(42.0, CATWALK_Y, 6.4, 153, CATWALK_Y * 0.5, -27, 2, 2, 3.6),
    makeSlopedRampX(121, 0, 132, CATWALK_Y, -27, 6.0, 0.34),
    makeSlopedRampX(174, CATWALK_Y, 184, 0, -27, 6.0, 0.34),
    // South Catwalk solid bulkhead deck (x in [132..174], z in [+24..+30], y=3.2m) + West/East Ramps
    makeWorldTiledBox(42.0, CATWALK_Y, 6.4, 153, CATWALK_Y * 0.5, 27, 2, 2, 3.6),
    makeSlopedRampX(121, 0, 132, CATWALK_Y, 27, 6.0, 0.34),
    makeSlopedRampX(174, CATWALK_Y, 184, 0, 27, 6.0, 0.34),
    // Waist-high catwalk safety guardrails on inner smelting-hall edge (world-tiled diamond steel plate!)
    makeWorldTiledBox(41.5, 1.02, 0.2, 153, CATWALK_Y + 0.51, -23.95, 2, 2, 3.6),
    makeWorldTiledBox(41.5, 1.02, 0.2, 153, CATWALK_Y + 0.51, 23.95, 2, 2, 3.6),
    // Dark steel high-bay luminaire fixture housings mounted flush to the y=8.60m roof monitor underside (0 extra DC!)
    makePositionedBox(12.6, 0.24, 0.62, 155, 8.52, -24.42),
    makePositionedBox(12.6, 0.24, 0.62, 155, 8.52, 24.42),
    // Steel plinth bases under the two pressurized chemical vats (y in [0..0.56m]) so vat bases ground flush
    makePositionedCylinder(2.08, 2.2, 0.56, 16, 142, 0.28, 14),
    makePositionedCylinder(2.08, 2.2, 0.56, 16, 168, 0.28, 14)
  ];
  walkableNavParts.push(
    makePositionedBox(42.0, 0.25, 6.2, 153, CATWALK_Y - 0.1, -27),
    makeSlopedRampX(121, 0, 132, CATWALK_Y, -27, 6.0, 0.25),
    makeSlopedRampX(174, CATWALK_Y, 184, 0, -27, 6.0, 0.25),
    makePositionedBox(42.0, 0.25, 6.2, 153, CATWALK_Y - 0.1, 27),
    makeSlopedRampX(121, 0, 132, CATWALK_Y, 27, 6.0, 0.25),
    makeSlopedRampX(174, CATWALK_Y, 184, 0, 27, 6.0, 0.25)
  );
  // Solid ground-level catwalk bulkhead retaining walls (open strictly at West/East ramps!)
  registerBoxCollider({ cx: 153, cy: CATWALK_Y * 0.5, cz: -23.9, hx: 21.0, hy: CATWALK_Y * 0.5, hz: 0.35 });
  registerBoxCollider({ cx: 153, cy: CATWALK_Y * 0.5, cz: -30.1, hx: 21.0, hy: CATWALK_Y * 0.5, hz: 0.35 });
  registerBoxCollider({ cx: 153, cy: CATWALK_Y * 0.5, cz: 23.9, hx: 21.0, hy: CATWALK_Y * 0.5, hz: 0.35 });
  registerBoxCollider({ cx: 153, cy: CATWALK_Y * 0.5, cz: 30.1, hx: 21.0, hy: CATWALK_Y * 0.5, hz: 0.35 });
  // Waist-high top rails
  registerBoxCollider({ cx: 153, cy: CATWALK_Y + 0.51, cz: -23.95, hx: 20.75, hy: 0.51, hz: 0.16, isWaistHigh: true });
  registerBoxCollider({ cx: 153, cy: CATWALK_Y + 0.51, cz: 23.95, hx: 20.75, hy: 0.51, hz: 0.16, isWaistHigh: true });

  // Twin Towering 26m Foundry Smokestacks + Industrial Chemical Vats (appended into s9RustParts & s9DeckParts BEFORE merge -> 0 extra DC!)
  const s9RustParts: THREE.BufferGeometry[] = [
    makePositionedCylinder(1.6, 2.6, 26.0, 12, 146, 13.0, -37),
    makePositionedCylinder(1.6, 2.6, 26.0, 12, 164, 13.0, -37)
  ];
  buildChemicalVatParts(142, 14, 1.95, s9RustParts, s9DeckParts);
  buildChemicalVatParts(168, 14, 1.95, s9RustParts, s9DeckParts);
  registerBoxCollider({ cx: 146, cy: 4.0, cz: -37, hx: 2.5, hy: 4.0, hz: 2.5 }, 'building');
  registerBoxCollider({ cx: 164, cy: 4.0, cz: -37, hx: 2.5, hy: 4.0, hz: 2.5 }, 'building');
  registerBoxCollider({ cx: 142, cy: 2.0, cz: 14, hx: 2.2, hy: 2.0, hz: 2.2 }, 'building');
  registerBoxCollider({ cx: 168, cy: 2.0, cz: 14, hx: 2.2, hy: 2.0, hz: 2.2 }, 'building');

  const s9DeckMesh = new THREE.Mesh(trackGeom(mergeAndDispose(s9DeckParts)), steelDeckMat);
  s9DeckMesh.name = 'Sektor9_CatwalksAndRamps';
  s9DeckMesh.castShadow = true;
  s9DeckMesh.receiveShadow = true;
  s9Detail.add(s9DeckMesh);

  const s9RustMesh = new THREE.Mesh(trackGeom(mergeAndDispose(s9RustParts)), rustMat);
  s9RustMesh.name = 'Sektor9_SmokestacksAndVats';
  s9RustMesh.castShadow = true;
  s9RustMesh.receiveShadow = true;
  s9Detail.add(s9RustMesh);

  const s9GlowMesh = new THREE.Mesh(
    trackGeom(
      mergeAndDispose([
        // High-bay sodium luminaire diffusers nested flush inside the roof monitor steel housings (zero floating bars!)
        makePositionedBox(11.8, 0.10, 0.34, 155, 8.38, -24.42),
        makePositionedBox(11.8, 0.10, 0.34, 155, 8.38, 24.42),
        // Raised external vat pressure-seam glow collars & top hatch rings (never buried inside 6.5m vessel!)
        makePositionedCylinder(2.08, 2.08, 0.22, 16, 142, 4.32, 14),
        makePositionedCylinder(2.08, 2.08, 0.22, 16, 168, 4.32, 14),
        makePositionedCylinder(0.66, 0.72, 0.16, 14, 142, 6.72, 14),
        makePositionedCylinder(0.66, 0.72, 0.16, 14, 168, 6.72, 14)
      ])
    ),
    foundryGlowMat
  );
  s9GlowMesh.name = 'Sektor9_SmelterGlow';
  s9Detail.add(s9GlowMesh);

  // Sektor-9 Shipping Containers in East Crane Yard (1 DC — reuses realContainer extracted in Section 5!)
  if (realContainer) {
    const contSpecs: Array<[number, number, number]> = [
      [198, 12, 0.08], [198, 28, -0.14], [184, 34, 1.48],
      [136, -14, 1.56], [174, -14, -1.52]
    ];
    const contInst = new THREE.InstancedMesh(realContainer.geometry, realContainer.material, contSpecs.length);
    contInst.name = 'Sektor9_ContainersGLB';
    contInst.castShadow = true;
    contInst.receiveShadow = true;
    for (let i = 0; i < contSpecs.length; i++) {
      const [cx, cz, cry] = contSpecs[i];
      dummy.position.set(cx, 0, cz);
      dummy.rotation.set(0, cry, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      contInst.setMatrixAt(i, dummy.matrix);
      registerBoxCollider({ cx, cy: 1.35, cz, hx: 1.3, hy: 1.35, hz: 3.1, yaw: cry }, 'railcar');
    }
    contInst.instanceMatrix.needsUpdate = true;
    contInst.computeBoundingSphere();
    s9Detail.add(contInst);
  }

  // Sektor-9 Tool Carts (1 DC)
  const realToolCart = extractCachedPropMesh(assets, 'assets/models/props/tool_cart.glb', {
    targetHeightY: 0.96,
    trackGeom,
    trackMat,
    roughnessFloor: 0.42,
    metalnessCap: 0.65
  });
  if (realToolCart) {
    const tcCoords: Array<[number, number, number]> = [
      [134, 12, 0.3], [156, 16, -0.4], [176, 10, 0.6], [148, -14, -0.2]
    ];
    const tcInst = new THREE.InstancedMesh(realToolCart.geometry, realToolCart.material, tcCoords.length);
    tcInst.name = 'Sektor9_ToolCartsGLB';
    tcInst.receiveShadow = true;
    for (let i = 0; i < tcCoords.length; i++) {
      const [tx, tz, tryaw] = tcCoords[i];
      dummy.position.set(tx, 0, tz);
      dummy.rotation.set(0, tryaw, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      tcInst.setMatrixAt(i, dummy.matrix);
      registerBoxCollider({ cx: tx, cy: 0.48, cz: tz, hx: 0.55, hy: 0.48, hz: 0.35, yaw: tryaw, isWaistHigh: true });
    }
    tcInst.instanceMatrix.needsUpdate = true;
    tcInst.computeBoundingSphere();
    s9Detail.add(tcInst);
  }

  minimapFeatures.push({
    type: 'rect',
    x: 154,
    z: 0,
    w: 74,
    h: 88,
    fill: 'rgba(232, 93, 56, 0.11)',
    stroke: 'rgba(232, 93, 56, 0.72)',
    lineWidth: 2,
    label: 'SEKTOR-9 FOUNDRY',
    labelColor: '#fb923c'
  });

  worldStreamer.registerDistrict({
    id: 'sektor9',
    name: 'Sektor-9 Industrial Foundry',
    centerX: 158,
    centerZ: 0,
    radius: 42,
    activateDist: 85,
    deactivateDist: 105,
    detailGroup: s9Detail,
    horizonShell: s9Horizon
  });

  // =========================================================================
  // 7. SHARED DESTRUCTIBLES (20 Explosive Barrels + 18 Supply Crates -> 2 DC!)
  // =========================================================================
  const barrelCoords: Array<[number, number]> = [
    [-162, -10], [-142, 16], [-116, -8], [-88, -40], [-78, -54],
    [-76, 44], [-50, -20], [-28, 14], [-8, -16], [12, 14],
    [28, -16], [42, 26], [78, 46], [88, 54], [80, -44],
    [126, 8], [148, -8], [164, 10], [182, -12], [194, 4]
  ];
  const realBarrel = extractCachedPropMesh(assets, 'assets/models/props/oil_barrel.glb', {
    targetHeightY: 1.04,
    trackGeom,
    trackMat,
    roughnessFloor: 0.45,
    metalnessCap: 0.48
  });
  const barrelInst = new THREE.InstancedMesh(
    realBarrel ? realBarrel.geometry : trackGeom(buildBioCanisterGeometry(0.34, 1.04)),
    realBarrel ? realBarrel.material : rustMat,
    barrelCoords.length
  );
  barrelInst.name = 'NewMeridian_ExplosiveBarrels';
  barrelInst.receiveShadow = true;
  barrelInst.userData.dynamicInstances = true;

  for (let i = 0; i < barrelCoords.length; i++) {
    const [bx, bz] = barrelCoords[i];
    const by = getGroundHeight(bx, bz);
    dummy.position.set(bx, by, bz);
    dummy.rotation.set(0, (i * 1.1) % (Math.PI * 2), 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    barrelInst.setMatrixAt(i, dummy.matrix);
    const colIdx = physics.addStaticBox({ cx: bx, cy: by + 0.52, cz: bz, hx: 0.36, hy: 0.52, hz: 0.36, isWaistHigh: true });
    destructibles.push({
      id: `ow_barrel_${i}`,
      kind: 'barrel',
      position: new THREE.Vector3(bx, by, bz),
      radius: 0.48,
      height: 1.04,
      hp: 45,
      maxHp: 45,
      alive: true,
      instanceIndex: i,
      mesh: barrelInst,
      colliderIndex: colIdx,
      explosive: true,
      blastRadius: 6.4,
      blastDamage: 125
    });
  }
  barrelInst.instanceMatrix.needsUpdate = true;
  barrelInst.computeBoundingSphere();
  cityPropsGroup.add(barrelInst);

  const crateCoords: Array<[number, number]> = [
    [-162, 16], [-134, -14], [-86, 56], [-80, 56], [-86, -54],
    [-42, -36], [-14, -28], [16, -24], [32, 34], [84, 54],
    [82, -56], [86, -56], [134, -10], [154, -27], [154, 27],
    [172, 12], [192, -16], [-102, -100]
  ];
  const realCrate = extractCachedPropMesh(assets, 'assets/models/props/military_crate.glb', {
    targetHeightY: 0.86,
    trackGeom,
    trackMat,
    roughnessFloor: 0.55,
    metalnessCap: 0.25
  });
  const crateInst = new THREE.InstancedMesh(
    realCrate ? realCrate.geometry : trackGeom(buildFramedMilitaryCrateGeometry(1.1, 0.86, 0.9)),
    realCrate ? realCrate.material : corrugatedMat,
    crateCoords.length
  );
  crateInst.name = 'NewMeridian_SupplyCrates';
  crateInst.receiveShadow = true;
  crateInst.userData.dynamicInstances = true;

  for (let i = 0; i < crateCoords.length; i++) {
    const [cx, cz] = crateCoords[i];
    const cy = getGroundHeight(cx, cz);
    dummy.position.set(cx, cy, cz);
    dummy.rotation.set(0, (i * 0.7) % Math.PI, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    crateInst.setMatrixAt(i, dummy.matrix);
    const colIdx = physics.addStaticBox({ cx, cy: cy + 0.43, cz, hx: 0.56, hy: 0.43, hz: 0.48, isWaistHigh: true });
    destructibles.push({
      id: `ow_crate_${i}`,
      kind: 'crate',
      position: new THREE.Vector3(cx, cy, cz),
      radius: 0.62,
      height: 0.86,
      hp: 65,
      maxHp: 65,
      alive: true,
      instanceIndex: i,
      mesh: crateInst,
      colliderIndex: colIdx
    });
  }
  crateInst.instanceMatrix.needsUpdate = true;
  crateInst.computeBoundingSphere();
  cityPropsGroup.add(crateInst);

  // =========================================================================
  // 8. INTERACTIVE TERMINALS (1 SAFEHOUSE + 4 SIDE CONTRACTS) & OPEN-WORLD POIs
  // =========================================================================
  const termBaseGeom = buildRibbedSteelDrumGeometry(0.42, 1.22);
  const termOrbGeom = trackGeom(new THREE.OctahedronGeometry(0.26, 0));

  const terminalDefs: Array<{
    id: string;
    label: string;
    kind: ArenaTerminal['kind'];
    x: number;
    z: number;
    activeHex: number;
    idleHex: number;
  }> = [
    {
      id: 'safehouse_mercy',
      label: 'MERCY ST. SAFEHOUSE — RESTOCK & HEAL',
      kind: 'breaker',
      x: -84,
      z: 54,
      activeHex: 0x34d399,
      idleHex: 0x22d3ee
    },
    {
      id: 'contract_ward5',
      label: 'CONTRACT: PURGE WARD 5 TRIAGE MAINFRAME',
      kind: 'terminal',
      x: -154,
      z: 0,
      activeHex: 0x34d399,
      idleHex: 0x38bdf8
    },
    {
      id: 'contract_pileup',
      label: 'CONTRACT: RECOVER HIGHWAY CONVOY BIO-DRIVE',
      kind: 'relay',
      x: -84,
      z: -48,
      activeHex: 0x34d399,
      idleHex: 0xf59e0b
    },
    {
      id: 'contract_checkpoint',
      label: 'CONTRACT: SABOTAGE CHECKPOINT ALPHA JAMMER',
      kind: 'jammer',
      x: 84,
      z: 50,
      activeHex: 0x34d399,
      idleHex: 0xf97316
    },
    {
      id: 'contract_relay',
      label: 'CONTRACT: HACK SIGNAL RELAY RIDGE TOWER',
      kind: 'relay',
      x: 84,
      z: -54,
      activeHex: 0x34d399,
      idleHex: 0xa78bfa
    }
  ];

  const termOrbMat = trackMat(new THREE.MeshBasicMaterial({ color: 0xffffff }));
  const termOrbInst = new THREE.InstancedMesh(termOrbGeom, termOrbMat, terminalDefs.length);
  termOrbInst.name = 'NewMeridian_TerminalOrbs';
  termOrbInst.castShadow = false;
  termOrbInst.receiveShadow = false;
  const termOrbYaws = new Float32Array(terminalDefs.length);
  const _orbColor = new THREE.Color();

  for (let i = 0; i < terminalDefs.length; i++) {
    const td = terminalDefs[i];
    const ty = getGroundHeight(td.x, td.z);
    dummy.position.set(td.x, ty, td.z);
    dummy.rotation.set(0, 0, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    const pedPart = termBaseGeom.clone();
    pedPart.applyMatrix4(dummy.matrix);
    poiMetalParts.push(pedPart);

    dummy.position.set(td.x, ty + 1.65, td.z);
    dummy.updateMatrix();
    termOrbInst.setMatrixAt(i, dummy.matrix);
    _orbColor.setHex(td.idleHex);
    termOrbInst.setColorAt(i, _orbColor);

    const orbIndex = i;
    const termObj: ArenaTerminal = {
      id: td.id,
      label: td.label,
      kind: td.kind,
      position: new THREE.Vector3(td.x, ty, td.z),
      radius: 3.4,
      activated: false,
      setActivated: (on: boolean) => {
        termObj.activated = on;
        _orbColor.setHex(on ? td.activeHex : td.idleHex);
        termOrbInst.setColorAt(orbIndex, _orbColor);
        if (termOrbInst.instanceColor) termOrbInst.instanceColor.needsUpdate = true;
      }
    };
    terminals.push(termObj);
  }
  termBaseGeom.dispose();
  termOrbInst.instanceMatrix.needsUpdate = true;
  if (termOrbInst.instanceColor) termOrbInst.instanceColor.needsUpdate = true;
  termOrbInst.computeBoundingSphere();
  cityPropsGroup.add(termOrbInst);

  // Merge POI steel frames + static streetlamp poles + terminal pedestals into 1 shared metalMat draw call!
  const poiMetalMesh = new THREE.Mesh(trackGeom(mergeAndDispose(poiMetalParts)), metalMat);
  poiMetalMesh.name = 'NewMeridian_POISteel';
  poiMetalMesh.castShadow = true;
  poiMetalMesh.receiveShadow = true;
  group.add(poiMetalMesh);

  // Open-World Discoverable POIs (7 iconic locations across the 460m x 300m city)
  const pois: OpenWorldPOI[] = [
    {
      id: 'poi_safehouse_mercy',
      name: 'MERCY ST. SAFEHOUSE',
      subtitle: 'Tactical Armory & Field Medbay · Full Restock',
      kind: 'safehouse',
      position: new THREE.Vector3(-84, 0, 54),
      radius: 18,
      accentColor: '#22d3ee',
      districtId: 'meridian_west',
      discovered: true,
      completed: false,
      terminalId: 'safehouse_mercy'
    },
    {
      id: 'poi_ward5_hospital',
      name: 'WARD 5 HOSPITAL',
      subtitle: 'Bio-Containment Wing · Triage Mainframe Contract',
      kind: 'contract',
      position: new THREE.Vector3(-154, 0, 0),
      radius: 32,
      accentColor: '#36d6b8',
      districtId: 'ward5',
      discovered: false,
      completed: false,
      terminalId: 'contract_ward5'
    },
    {
      id: 'poi_highway_pileup',
      name: 'HIGHWAY EVAC PILEUP',
      subtitle: 'Stranded EMS Convoy · Bio-Drive Recovery Contract',
      kind: 'contract',
      position: new THREE.Vector3(-84, 0, -48),
      radius: 22,
      accentColor: '#f59e0b',
      districtId: 'meridian_west',
      discovered: false,
      completed: false,
      terminalId: 'contract_pileup'
    },
    {
      id: 'poi_sector7_yard',
      name: 'SECTOR 7 RAIL YARD',
      subtitle: 'Contested 3-Way Switchyard · Purge Watchtower',
      kind: 'landmark',
      position: new THREE.Vector3(0, 0, 0),
      radius: 36,
      accentColor: '#e6a832',
      districtId: 'sector7',
      discovered: false,
      completed: false
    },
    {
      id: 'poi_checkpoint_alpha',
      name: 'CHECKPOINT ALPHA',
      subtitle: 'Purge Roadblock · Jammer Sabotage Contract',
      kind: 'contract',
      position: new THREE.Vector3(84, 0, 50),
      radius: 22,
      accentColor: '#f97316',
      districtId: 'causeway_east',
      discovered: false,
      completed: false,
      terminalId: 'contract_checkpoint'
    },
    {
      id: 'poi_signal_relay',
      name: 'SIGNAL RELAY RIDGE',
      subtitle: 'Elevated Sniper Outpost · Radio Tower Hack Contract',
      kind: 'contract',
      position: new THREE.Vector3(84, RELAY_Y, -54),
      radius: 22,
      accentColor: '#a78bfa',
      districtId: 'causeway_east',
      discovered: false,
      completed: false,
      terminalId: 'contract_relay'
    },
    {
      id: 'poi_sektor9_foundry',
      name: 'SEKTOR-9 FOUNDRY',
      subtitle: 'Industrial Smelting Hall · 3.2m Catwalks & Apex Zone',
      kind: 'landmark',
      position: new THREE.Vector3(158, 0, 0),
      radius: 34,
      accentColor: '#e85d38',
      districtId: 'sektor9',
      discovered: false,
      completed: false
    },
    {
      id: 'poi_fob_vanguard',
      name: 'COMMAND FOB VANGUARD',
      subtitle: 'Mountain Ridge Outpost · UH-60 Transit Helipad (LZ ALPHA)',
      kind: 'safehouse',
      position: new THREE.Vector3(FOB_PAD.x, FOB_PAD.y, FOB_PAD.z),
      radius: 42,
      accentColor: '#d9b468',
      districtId: 'fob_vanguard',
      discovered: true,
      completed: false
    },
    {
      id: 'poi_timber_camp',
      name: 'NORTHERN TIMBER CAMP',
      subtitle: 'Abandoned Sawmill & Logging Hills · LZ ECHO',
      kind: 'landmark',
      position: new THREE.Vector3(190, 18.0, -258),
      radius: 38,
      accentColor: '#a3b18a',
      districtId: 'timber_camp',
      discovered: false,
      completed: false
    },
    {
      id: 'poi_river_valley',
      name: 'FLOODED RIVER VALLEY',
      subtitle: 'Steel Suspension Bridge & Submerged Village · LZ VALKYRIE',
      kind: 'landmark',
      position: new THREE.Vector3(-58, 0.8, -118),
      radius: 46,
      accentColor: '#7cb7c9',
      districtId: 'river_valley',
      discovered: false,
      completed: false
    }
  ];

  // =========================================================================
  // 9. ZONES, SPAWNS, EXTRACTION HELICOPTER, BVH & NAVMESH PROXIES
  // =========================================================================
  const zones: ArenaZone[] = [
    { id: 'fob_vanguard', name: 'COMMAND FOB VANGUARD', subtitle: 'Elevated Ridge Helipad · LZ ALPHA', minX: -220, maxX: -95, minZ: -335, maxZ: -225, accentColor: '#d9b468' },
    { id: 'timber_camp', name: 'NORTHERN TIMBER CAMP', subtitle: 'Sawmill Clearing & Pine Hills · LZ ECHO', minX: 140, maxX: 255, minZ: -315, maxZ: -215, accentColor: '#a3b18a' },
    { id: 'river_valley', name: 'FLOODED RIVER VALLEY', subtitle: 'Steel Suspension Bridges & Village', minX: -185, maxX: 195, minZ: -215, maxZ: -112, accentColor: '#7cb7c9' },
    { id: 'north_ridge', name: 'NORTHERN PINE RIDGE', subtitle: 'Mountain Forest Switchbacks', minX: -380, maxX: 380, minZ: -390, maxZ: -215, accentColor: '#6b8068' },
    { id: 'ward5', name: 'WARD 5 QUARANTINE HOSPITAL', subtitle: 'West Bio-Containment Wing', minX: -200, maxX: -102, minZ: -64, maxZ: 64, accentColor: '#36d6b8' },
    { id: 'safehouse_mercy', name: 'MERCY ST. SAFEHOUSE', subtitle: 'Safe-Zone Armory & Medbay', minX: -102, maxX: -66, minZ: 28, maxZ: 74, accentColor: '#22d3ee' },
    { id: 'highway_pileup', name: 'EVACUATION HIGHWAY PILEUP', subtitle: 'Stranded EMS Convoy · Bio-Hazard', minX: -102, maxX: -66, minZ: -74, maxZ: -24, accentColor: '#f59e0b' },
    { id: 'sector7', name: 'SECTOR 7 RAIL SWITCHYARD', subtitle: 'Central Contested Rail Yard', minX: -66, maxX: 66, minZ: -74, maxZ: 74, accentColor: '#e6a832' },
    { id: 'checkpoint_alpha', name: 'QUARANTINE CHECKPOINT ALPHA', subtitle: 'Purge Corps Fortified Roadblock', minX: 66, maxX: 104, minZ: 24, maxZ: 74, accentColor: '#f97316' },
    { id: 'signal_relay', name: 'SIGNAL RELAY RIDGE', subtitle: 'Elevated Comms Bunker & Sniper Perch', minX: 66, maxX: 104, minZ: -74, maxZ: -24, accentColor: '#a78bfa' },
    { id: 'sektor9', name: 'SEKTOR-9 INDUSTRIAL FOUNDRY', subtitle: 'East Smelting Hall & Crane Yard', minX: 104, maxX: 214, minZ: -74, maxZ: 74, accentColor: '#e85d38' },
    { id: 'meridian_blvd', name: 'MERIDIAN BOULEVARD', subtitle: 'Central Quarantine Artery', minX: -226, maxX: 226, minZ: -24, maxZ: 24, accentColor: '#38bdf8' },
    { id: 'north_ring', name: 'NORTH RING ROAD', subtitle: 'Outer Quarantine Flanking Loop', minX: -226, maxX: 226, minZ: -112, maxZ: -74, accentColor: '#94a3b8' },
    { id: 'south_ring', name: 'SOUTH RING ROAD', subtitle: 'Outer Quarantine Flanking Loop', minX: -226, maxX: 226, minZ: 74, maxZ: 118, accentColor: '#94a3b8' }
  ];
  const getZoneAt = (x: number, z: number): ArenaZone | null => {
    for (let i = 0; i < zones.length; i++) {
      const zn = zones[i];
      if (x >= zn.minX && x <= zn.maxX && z >= zn.minZ && z <= zn.maxZ) return zn;
    }
    return zones[11];
  };

  // Combined Solid Static BVH Collider Proxy (0 extra draw calls — invisible!)
  if (solidBvhParts.length > 0) {
    const bvhProxy = new THREE.Mesh(mergeAndDispose(solidBvhParts, { ensureUv1: false, nonIndexed: true }));
    bvhProxy.name = 'NewMeridian_StaticBVHProxy';
    bvhProxy.visible = false;
    bvhProxy.updateMatrixWorld(true);
    physics.registerBVHMesh(bvhProxy);
    orphanProxyMeshes.push(bvhProxy);
  }

  // NavMesh walkable + obstacle proxies for multi-tile generateTiledNavMesh()
  const navWalkMesh = new THREE.Mesh(mergeAndDispose(walkableNavParts, { ensureUv1: false, nonIndexed: true }));
  navWalkMesh.name = 'NewMeridian_NavWalkable';
  navWalkMesh.visible = false;
  navWalkMesh.updateMatrixWorld(true);
  navMeshes.push(navWalkMesh);

  if (obstacleNavParts.length > 0) {
    const navObsMesh = new THREE.Mesh(mergeAndDispose(obstacleNavParts, { ensureUv1: false, nonIndexed: true }));
    navObsMesh.name = 'NewMeridian_NavObstacles';
    navObsMesh.visible = false;
    navObsMesh.updateMatrixWorld(true);
    navMeshes.push(navObsMesh);
  }

  // UH-60 Extraction & Transit Helicopter (EVAC-09 — parked on LZ ALPHA ridge at boot!)
  const helipadCenter = new THREE.Vector3(FOB_PAD.x, FOB_DECK_Y, FOB_PAD.z);
  const secondaryHelipads = THEATER_LZS.slice(1).map(
    (lz) => new THREE.Vector3(lz.x, lz.y, lz.z)
  );
  const chopper = buildDetailedUH60Helicopter({
    name: 'NewMeridian_EVAC09',
    bodyMat: metalMat,
    useNodeMaterials,
    trackGeom,
    trackMat,
    trackTex,
    assets,
    accentColorHex: 0x22d3ee
  });
  chopper.group.position.copy(helipadCenter);
  chopper.group.rotation.y = 0.78; // Facing SE overlooking river, bridges & burning city
  chopper.group.visible = true;
  chopper.spotlightCone.visible = false;
  group.add(chopper.group);

  // Subtle night-time Volumetric Streetlight Cone on Mercy St. Safehouse (1 DC, night-only!)
  const safehouseBeamMat = trackMat(createVolumetricBeamMaterial(0x38bdf8, 0.22, useNodeMaterials));
  const safehouseBeam = new THREE.Mesh(trackGeom(new THREE.CylinderGeometry(0.45, 5.2, 6.2, 12, 1, true)), safehouseBeamMat);
  safehouseBeam.position.set(-84, 3.1, 52);
  safehouseBeam.visible = false;
  group.add(safehouseBeam);

  // Dummy open transit gate (no loading-screen gates needed in Open World — kept for ArenaData compatibility)
  const transitGate: ArenaTransitGate = {
    id: 'ow_open_zone',
    label: 'NEW MERIDIAN OPEN PERIMETER',
    position: new THREE.Vector3(0, 0, -142),
    radius: 2.0,
    targetArenaId: null,
    targetLabel: 'OPEN WORLD',
    unlocked: false,
    setUnlocked: () => {}
  };

  // Player Spawn on Command FOB Vanguard ridge overlooking helipad, parked UH-60, river, bridges & burning city!
  const playerSpawn = new THREE.Vector3(-158, 38.0, -284);

  // Rich distributed spawn networks spanning ALL 6 biomes, Cross Avenues & Ring Roads!
  // Strictly separated: >= 14.5m between Infected & Purge spawns, >= 21m from Watchman perches, clear of crates/pedestals.
  const zombieSpawns: THREE.Vector3[] = [
    // Ward 5 Hospital & Morgue
    new THREE.Vector3(-174, 0, -32), new THREE.Vector3(-174, 0, 26), new THREE.Vector3(-156, 0, -34),
    new THREE.Vector3(-150, 0, -30), new THREE.Vector3(-156, 0, 28), new THREE.Vector3(-118, 0, -14),
    // Highway Pileup & Mercy St. Corridor
    new THREE.Vector3(-92, 0, -34), new THREE.Vector3(-76, 0, -58), new THREE.Vector3(-102, 0, -76),
    new THREE.Vector3(-64, 0, 34), new THREE.Vector3(-124, 0, 88), new THREE.Vector3(-164, 0, -98),
    // Sector 7 Rail Switchyard
    new THREE.Vector3(-44, 0, -38), new THREE.Vector3(-16, 0, -14), new THREE.Vector3(-12, 0, -38),
    new THREE.Vector3(12, 0, -40), new THREE.Vector3(-14, 0, 34), new THREE.Vector3(12, 0, 36),
    new THREE.Vector3(44, 0, 14), new THREE.Vector3(-48, 0, 44), new THREE.Vector3(0, 0, -98),
    // Causeway, Checkpoint Alpha & Signal Relay Ridge
    new THREE.Vector3(74, 0, -36), new THREE.Vector3(100, 0, -68), new THREE.Vector3(68, 0, 28),
    new THREE.Vector3(102, 0, 72), new THREE.Vector3(84, 0, -98), new THREE.Vector3(84, 0, 98),
    // Sektor-9 Industrial Foundry & East Crane Yard (clear of catwalk crates & Watchman perches!)
    new THREE.Vector3(128, 0, -16), new THREE.Vector3(140, 0, -2), new THREE.Vector3(176, 0, 2),
    new THREE.Vector3(134, 0, -36), new THREE.Vector3(176, 0, 38),
    new THREE.Vector3(196, 0, -24), new THREE.Vector3(202, 0, -12), new THREE.Vector3(160, 0, 98),
    // Northern Timber Camp hills & Flooded River Valley
    new THREE.Vector3(172, getGroundHeight(172, -244), -244),
    new THREE.Vector3(208, getGroundHeight(208, -248), -248),
    new THREE.Vector3(-186, getGroundHeight(-186, -246), -246),
    new THREE.Vector3(-40, getGroundHeight(-40, -122), -122),
    new THREE.Vector3(56, getGroundHeight(56, -124), -124)
  ];

  const humanSpawns: THREE.Vector3[] = [
    // Ward 5 Containment Perimeter
    new THREE.Vector3(-132, 0, 20), new THREE.Vector3(-120, 0, 26), new THREE.Vector3(-130, 0, -36),
    // Mercy St. & Meridian Blvd Patrols
    new THREE.Vector3(-72, 0, -24), new THREE.Vector3(-56, 0, 8), new THREE.Vector3(-110, 0, -98),
    // Sector 7 Switchyard & Watchtower flanking cover (offset clear of Watchtower perch & retaining wall)
    new THREE.Vector3(-36, 0, -20), new THREE.Vector3(-10, 0, 20), new THREE.Vector3(16, 0, -12),
    new THREE.Vector3(41, 0, 34), new THREE.Vector3(48, 0, -20), new THREE.Vector3(0, 0, 98),
    // Checkpoint Alpha & Signal Relay Ridge (offset clear of contract_relay pedestal & perch)
    new THREE.Vector3(84, 0, 42), new THREE.Vector3(84, 0, 60), new THREE.Vector3(79.5, RELAY_Y, -51.0),
    new THREE.Vector3(72, 0, -12), new THREE.Vector3(98, 0, 12),
    // Sektor-9 Foundry Garrison
    new THREE.Vector3(136, 0, 16), new THREE.Vector3(160, 0, -16), new THREE.Vector3(166, CATWALK_Y, -27),
    new THREE.Vector3(146, CATWALK_Y, 27), new THREE.Vector3(196, 0, 24), new THREE.Vector3(156, 0, -98),
    // Outer theater Purge patrols: FOB approach ridge, Timber sawmill, West Bridge north abutment & LZ VALKYRIE
    new THREE.Vector3(-128, getGroundHeight(-128, -264), -264),
    new THREE.Vector3(192, getGroundHeight(192, -262), -262),
    new THREE.Vector3(-112, 4.2, -190),
    new THREE.Vector3(-60, getGroundHeight(-60, -118), -118)
  ];

  const watchtowerPerches: THREE.Vector3[] = [
    new THREE.Vector3(33, WATCH_Y, 37),
    new THREE.Vector3(80.0, RELAY_Y, -57.2),
    new THREE.Vector3(158, CATWALK_Y, -27),
    new THREE.Vector3(158, CATWALK_Y, 27),
    new THREE.Vector3(-131, 46.1, -295)
  ];

  const supplyPoints: THREE.Vector3[] = [
    new THREE.Vector3(-84, 0, 50),
    new THREE.Vector3(-150, 0, 10),
    new THREE.Vector3(-82, 0, -44),
    new THREE.Vector3(-40, 0, -34),
    new THREE.Vector3(24, 0, 28),
    new THREE.Vector3(84, 0, 46),
    new THREE.Vector3(84, RELAY_Y, -52),
    new THREE.Vector3(156, 0, 4),
    new THREE.Vector3(192, 0, -14),
    new THREE.Vector3(-164, 38.0, -268),
    new THREE.Vector3(186, 18.0, -262),
    new THREE.Vector3(-60, getGroundHeight(-60, -114), -114)
  ];

  const bioDrivePoints: THREE.Vector3[] = [
    new THREE.Vector3(-154, 0, -28),
    new THREE.Vector3(-84, 0, -48),
    new THREE.Vector3(-42, 0, -38),
    new THREE.Vector3(84, 0, 50),
    new THREE.Vector3(158, 0, -10)
  ];

  const radioLogPoints: THREE.Vector3[] = [
    new THREE.Vector3(-79.5, 0, 52.0),
    new THREE.Vector3(-148, 0, -6),
    new THREE.Vector3(32, WATCH_Y, 36),
    new THREE.Vector3(84, RELAY_Y, -56),
    new THREE.Vector3(154, CATWALK_Y, -26)
  ];

  const cinematicPoints: ArenaCinematicPoints = {
    introStart: new THREE.Vector3(-186, 56, -310),
    introMid: new THREE.Vector3(-166, 46, -294),
    introEnd: new THREE.Vector3(-158, 40.2, -284),
    lookTarget: new THREE.Vector3(-112, 16.0, -168),
    gateFocus: new THREE.Vector3(FOB_PAD.x, FOB_DECK_Y + 1.5, FOB_PAD.z)
  };

  // Force initial streamer state around playerSpawn immediately so Frame 1 is crisp!
  worldStreamer.update(playerSpawn.x, playerSpawn.z, true);

  // =========================================================================
  // 10. PROXIMITY-POOLED NON-SHADOW DYNAMIC POINTLIGHT POOL (8 SLOTS, 0 MOBILE!)
  // =========================================================================
  // Strictly castShadow = false; `.visible` toggled ONLY inside `setLightBudget()` (never per frame!).
  interface WorldLightAnchor {
    readonly x: number;
    readonly y: number;
    readonly z: number;
    readonly hex: number;
    readonly altHex?: number;
    readonly dayIntensity: number;
    readonly nightIntensity: number;
    readonly distance: number;
    readonly strobePhase?: number;
  }

  const WORLD_LIGHT_ANCHORS: readonly WorldLightAnchor[] = [
    // Mercy St. Safehouse cyan bay
    { x: -84.0, y: 3.8, z: 52.0, hex: 0x38d9f5, dayIntensity: 4.5, nightIntensity: 14.0, distance: 24 },
    // 4 Grounded Ambulance alternating red/blue emergency strobes (V1, Ward 5 Courtyard, Pileup, V4)
    { x: -72.5, y: 2.35, z: -7.2, hex: 0xff2b22, altHex: 0x2688ff, dayIntensity: 3.4, nightIntensity: 11.5, distance: 18, strobePhase: 0.0 },
    { x: -113.0, y: 2.35, z: 16.5, hex: 0xff2b22, altHex: 0x2688ff, dayIntensity: 3.4, nightIntensity: 11.5, distance: 18, strobePhase: 1.55 },
    { x: -88.8, y: 2.35, z: -50.8, hex: 0xff2b22, altHex: 0x2688ff, dayIntensity: 3.4, nightIntensity: 11.5, distance: 18, strobePhase: 3.1 },
    { x: 96.5, y: 2.35, z: -7.2, hex: 0xff2b22, altHex: 0x2688ff, dayIntensity: 3.4, nightIntensity: 11.5, distance: 18, strobePhase: 4.65 },
    // Checkpoint Alpha overhead amber sodium
    { x: 84.0, y: 5.1, z: 50.0, hex: 0xffa84c, dayIntensity: 2.8, nightIntensity: 13.5, distance: 24 },
    // Key Meridian Blvd lamps & portable floodlights
    { x: -62.0, y: 6.8, z: -8.5, hex: 0xffc478, dayIntensity: 1.8, nightIntensity: 12.5, distance: 24 },
    { x: -74.2, y: 2.6, z: -11.6, hex: 0xdceeff, dayIntensity: 2.4, nightIntensity: 11.0, distance: 20 },
    { x: -22.0, y: 6.8, z: -8.5, hex: 0xffc478, dayIntensity: 1.6, nightIntensity: 12.0, distance: 24 },
    { x: 22.0, y: 6.8, z: 8.5, hex: 0xffc478, dayIntensity: 1.6, nightIntensity: 12.0, distance: 24 },
    { x: 38.5, y: 2.6, z: -11.4, hex: 0xdceeff, dayIntensity: 2.4, nightIntensity: 11.0, distance: 20 },
    { x: 62.0, y: 6.8, z: -8.5, hex: 0xffc478, dayIntensity: 1.8, nightIntensity: 12.5, distance: 24 },
    // District hubs: Ward 5 Triage, Sector 7 Freight Hub, Sektor-9 Smelter Core, Signal Relay Ridge
    { x: -154.0, y: 3.6, z: 0.0, hex: 0x7cd4e0, dayIntensity: 4.8, nightIntensity: 13.0, distance: 24 },
    { x: 0.0, y: 4.4, z: -24.0, hex: 0xffb464, dayIntensity: 2.0, nightIntensity: 11.5, distance: 22 },
    { x: 155.0, y: 4.2, z: 0.0, hex: 0xff6e2e, dayIntensity: 5.2, nightIntensity: 15.5, distance: 26 },
    { x: 84.0, y: 4.2, z: -54.0, hex: 0x90a8ff, dayIntensity: 2.0, nightIntensity: 10.5, distance: 20 },
    // Outer theater biomes: Command FOB Vanguard (offset beside tents off UH-60 rotor mast!), Timber Camp sawmill, Flooded Village
    { x: -160.5, y: 42.2, z: -289.5, hex: 0xffcf88, dayIntensity: 1.8, nightIntensity: 8.5, distance: 26 },
    { x: 184.0, y: 21.8, z: -260.0, hex: 0xffb468, dayIntensity: 2.0, nightIntensity: 12.0, distance: 26 },
    { x: -58.0, y: 4.0, z: -118.0, hex: 0x9ad8f0, dayIntensity: 1.8, nightIntensity: 10.5, distance: 22 }
  ];

  const MAX_WORLD_POOL_LIGHTS = 8;
  const isMobileOpenWorld = detectMobileDevice();
  const pooledWorldLights: THREE.PointLight[] = [];
  for (let i = 0; i < MAX_WORLD_POOL_LIGHTS; i++) {
    const pl = new THREE.PointLight(0xffc478, 0, 22, 1.6);
    pl.castShadow = false;
    pl.visible = false;
    pl.name = `NewMeridian_PooledLight_${i}`;
    group.add(pl);
    pooledWorldLights.push(pl);
  }
  const assignedAnchorIdx = new Int32Array(MAX_WORLD_POOL_LIGHTS).fill(-1);
  const nearestAnchorIdx = new Int32Array(MAX_WORLD_POOL_LIGHTS);
  const nearestAnchorDistSq = new Float32Array(MAX_WORLD_POOL_LIGHTS);

  let activeWorldLightBudget = 0;
  let lightReassignAccum = 1.0; // Force immediate assignment on first update
  let lastMatteNight: boolean | null = null;

  const setLightBudget = (maxWorldLights: number): void => {
    const clampedTotal = isMobileOpenWorld
      ? 0
      : Math.max(0, Math.min(MAX_WORLD_POOL_LIGHTS, Math.floor(maxWorldLights)));
    const reserveCabin =
      !isMobileOpenWorld && clampedTotal > 0 && Boolean(chopper?.cabinLight) ? 1 : 0;
    const worldSlots = Math.max(0, clampedTotal - reserveCabin);
    activeWorldLightBudget = worldSlots;
    // Keep all 8 world slots attached/visible whenever world lights are enabled (High=3 lit + 1 cabin, Ultra=7 lit + 1 cabin)
    // so High <-> Ultra live swaps share one compiled NUM_POINT_LIGHTS shader program (0 recompile hitch & 0 extra JIT RAM),
    // while Low / Medium / Mobile (clampedTotal === 0) compile all world PointLights out completely!
    const poolVisible = clampedTotal > 0;
    for (let i = 0; i < MAX_WORLD_POOL_LIGHTS; i++) {
      pooledWorldLights[i].visible = poolVisible;
      if (i >= worldSlots) {
        pooledWorldLights[i].intensity = 0;
        assignedAnchorIdx[i] = -1;
      }
    }
    setChopperCabinLightBudget(chopper, clampedTotal);
    lightReassignAccum = 1.0;
  };

  const getActiveLightCount = (): number => {
    const chopperLight = chopper.group.visible && chopper.cabinLight?.visible ? 1 : 0;
    return activeWorldLightBudget + chopperLight;
  };

  // Safe initial default before live preset budget sync (`0` on mobile, `4` on desktop)
  setLightBudget(isMobileOpenWorld ? 0 : 4);

  const assignNearestWorldLights = (px: number, pz: number, count: number): void => {
    for (let s = 0; s < count; s++) {
      nearestAnchorIdx[s] = -1;
      nearestAnchorDistSq[s] = 1e18;
    }
    for (let a = 0; a < WORLD_LIGHT_ANCHORS.length; a++) {
      const anc = WORLD_LIGHT_ANCHORS[a];
      const dx = anc.x - px;
      const dz = anc.z - pz;
      const dSq = dx * dx + dz * dz;
      // Insert into sorted top-K buffer (zero allocations!)
      if (dSq >= nearestAnchorDistSq[count - 1]) continue;
      let pos = count - 1;
      while (pos > 0 && dSq < nearestAnchorDistSq[pos - 1]) {
        nearestAnchorDistSq[pos] = nearestAnchorDistSq[pos - 1];
        nearestAnchorIdx[pos] = nearestAnchorIdx[pos - 1];
        pos--;
      }
      nearestAnchorDistSq[pos] = dSq;
      nearestAnchorIdx[pos] = a;
    }
    for (let s = 0; s < count; s++) {
      const idx = nearestAnchorIdx[s];
      assignedAnchorIdx[s] = idx;
      const pl = pooledWorldLights[s];
      if (idx >= 0) {
        const anc = WORLD_LIGHT_ANCHORS[idx];
        pl.position.set(anc.x, anc.y, anc.z);
        pl.distance = anc.distance;
        pl.color.setHex(anc.hex);
      } else {
        pl.intensity = 0;
      }
    }
  };

  const update = (dt: number, elapsed: number, isNight: boolean, playerX?: number, playerZ?: number): void => {
    waterSystem.update(elapsed, isNight);

    // Gentle hover & spin on active POI/Contract beacons (1-DC InstancedMesh, zero allocations)
    for (let i = 0; i < terminals.length; i++) {
      const tp = terminals[i].position;
      termOrbYaws[i] += dt * 1.85;
      dummy.position.set(tp.x, tp.y + 1.65 + Math.sin(elapsed * 2.8 + i) * 0.14, tp.z);
      dummy.rotation.set(0, termOrbYaws[i], 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      termOrbInst.setMatrixAt(i, dummy.matrix);
    }
    termOrbInst.instanceMatrix.needsUpdate = true;
    safehouseBeam.visible = isNight;

    // Match flat outer-perimeter & horizon-shell film-matte facade luminance/color temperature cleanly in Day vs Night
    if (lastMatteNight !== isNight) {
      lastMatteNight = isNight;
      matteHospitalFacadeMat.color.setHex(isNight ? 0x6e829b : 0xc8cfd6);
      matteIndustrialFacadeMat.color.setHex(isNight ? 0x6c768a : 0xcdc4be);
      biomeHorizonMat.color.setHex(isNight ? 0x263240 : 0x5c646c);
    }

    // Proximity-assign active pooled non-shadow PointLights every 0.25s (zero allocations!)
    if (activeWorldLightBudget > 0) {
      lightReassignAccum += dt;
      if (lightReassignAccum >= 0.25) {
        lightReassignAccum = 0;
        const px = playerX !== undefined ? playerX : playerSpawn.x;
        const pz = playerZ !== undefined ? playerZ : playerSpawn.z;
        assignNearestWorldLights(px, pz, activeWorldLightBudget);
      }
      for (let s = 0; s < activeWorldLightBudget; s++) {
        const aIdx = assignedAnchorIdx[s];
        const pl = pooledWorldLights[s];
        if (aIdx < 0) {
          pl.intensity = 0;
          continue;
        }
        const anc = WORLD_LIGHT_ANCHORS[aIdx];
        const baseI = isNight ? anc.nightIntensity : anc.dayIntensity;
        if (anc.altHex !== undefined && anc.strobePhase !== undefined) {
          // Alternating realistic red/blue ambulance lightbar pulse
          const cycle = (elapsed * 2.4 + anc.strobePhase) % 2.0;
          const isRed = cycle < 1.0;
          const localT = isRed ? cycle : cycle - 1.0;
          const doubleFlash = (localT < 0.22 || (localT > 0.34 && localT < 0.56)) ? 1.0 : 0.12;
          pl.color.setHex(isRed ? anc.hex : anc.altHex);
          pl.intensity = baseI * doubleFlash;
        } else {
          pl.intensity = baseI;
        }
      }
    }
  };

  const updateVisuals = (timeSec: number, chopperAltitude: number, extractionActive: boolean): void => {
    const pulse = 0.5 + 0.5 * Math.sin(timeSec * (extractionActive ? 7.5 : 2.6));
    for (let i = 0; i < helipadBeaconMats.length; i++) {
      _owCol.setHex(extractionActive ? 0x22c55e : 0xd98a1f).multiplyScalar(0.45 + pulse * 0.55);
      helipadBeaconMats[i].color.copy(_owCol);
    }

    if (extractionActive || chopperAltitude < 42) {
      chopper.group.visible = true;
      chopper.group.position.set(
        helipadCenter.x,
        helipadCenter.y + chopperAltitude,
        helipadCenter.z
      );
      chopper.mainRotor.rotation.y = timeSec * 24.0;
      chopper.tailRotor.rotation.x = timeSec * 36.0;
      chopper.spotlightCone.visible = true;
    } else {
      // Idle parked visibly on helipadCenter (LZ ALPHA ridge at boot; skipped by main.ts during 'heli_transit')
      chopper.group.visible = true;
      chopper.group.position.copy(helipadCenter);
      chopper.group.rotation.set(0, 0.78, 0);
      chopper.mainRotor.rotation.y = timeSec * 1.4;
      chopper.tailRotor.rotation.x = timeSec * 2.2;
      chopper.spotlightCone.visible = false;
    }
  };

  const damageDestructible = (id: string, dmg: number): { destroyed: boolean; prop: DestructibleProp } | null => {
    for (let i = 0; i < destructibles.length; i++) {
      const p = destructibles[i];
      if (p.id !== id || !p.alive) continue;
      p.hp -= dmg;
      if (p.hp <= 0) {
        p.alive = false;
        if (p.mesh) {
          p.mesh.setMatrixAt(p.instanceIndex, _owZeroMat);
          p.mesh.instanceMatrix.needsUpdate = true;
        }
        if (p.colliderIndex !== undefined) {
          physics.setStaticBoxDisabled(p.colliderIndex, true);
        }
        return { destroyed: true, prop: p };
      }
      return { destroyed: false, prop: p };
    }
    return null;
  };

  const shatterLight = (_id: string): boolean => false;

  const dispose = (): void => {
    arenaDisposed = true;
    worldStreamer.dispose();
    for (let i = 0; i < bvhMeshes.length; i++) {
      physics.unregisterBVHMesh(bvhMeshes[i], false);
    }
    bvhMeshes.length = 0;
    terrainResult.dispose();

    for (let i = 0; i < orphanProxyMeshes.length; i++) {
      const m = orphanProxyMeshes[i];
      physics.unregisterBVHMesh(m, true);
      if (Array.isArray(m.material)) {
        for (let j = 0; j < m.material.length; j++) m.material[j].dispose();
      } else {
        m.material.dispose();
      }
    }
    orphanProxyMeshes.length = 0;

    for (let i = 0; i < navMeshes.length; i++) {
      const m = navMeshes[i];
      m.geometry.dispose();
      if (Array.isArray(m.material)) {
        for (let j = 0; j < m.material.length; j++) m.material[j].dispose();
      } else {
        m.material.dispose();
      }
    }
    navMeshes.length = 0;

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

  const theaterLzs = THEATER_LZS.map((lz) => ({
    id: lz.id,
    code: lz.code,
    name: lz.name,
    biome: lz.biome,
    pos: new THREE.Vector3(lz.x, lz.id === 'lz_alpha' ? FOB_DECK_Y : lz.y, lz.z)
  }));

  return {
    id: 'new_meridian',
    name: 'NEW MERIDIAN: OPEN WORLD',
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
    getActiveLightCount,
    isOpenWorld: true,
    worldStreamer,
    pois,
    secondaryHelipads,
    theaterLzs,
    flightRoutes: THEATER_FLIGHT_ROUTES,
    waterLevelY: WATER_LEVEL_Y,
    bakeMapBaseLayer: bakeTopographicMapImageData
  };
}
