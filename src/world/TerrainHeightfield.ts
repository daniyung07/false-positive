import * as THREE from 'three';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import {
  attribute,
  cameraPosition,
  cameraViewMatrix,
  clamp,
  cross,
  distance,
  dot,
  float,
  fract,
  log2,
  max,
  mix,
  normalWorld,
  normalize,
  positionWorld,
  pow,
  sin,
  smoothstep as tslSmoothstep,
  textureLevel,
  transformDirection,
  vec2,
  vec3
} from 'three/tsl';

export interface TheaterLzSpec {
  id: 'lz_alpha' | 'lz_echo' | 'lz_valkyrie' | 'lz_apex' | 'lz_bravo' | 'lz_whiskey';
  code: string;
  name: string;
  biome: 'fob' | 'timber' | 'river' | 'ward5' | 'sector7' | 'sektor9';
  x: number;
  y: number;
  z: number;
  padRadius: number;
}

export interface BridgeDeckSpec {
  id: string;
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
  deckY: number;
  rampLen: number;
}

/** Continuous water elevation across river channel, flooded highway dip, estuary, and harbor ocean. */
export const WATER_LEVEL_Y = -1.35;

/** Playable 760m × 600m theater bounds (North = -Z, East = +X, Up = +Y). */
export const THEATER_BOUNDS = {
  minX: -380,
  maxX: 380,
  minZ: -390,
  maxZ: 210
} as const;

/** Outer 880m × 700m terrain skirt bounds including perimeter cliffs and coastal ocean bed. */
export const THEATER_SKIRT_BOUNDS = {
  minX: -440,
  maxX: 440,
  minZ: -440,
  maxZ: 260
} as const;

export const THEATER_LZS: readonly TheaterLzSpec[] = [
  {
    id: 'lz_alpha',
    code: 'LZ ALPHA',
    name: 'Command FOB Vanguard',
    biome: 'fob',
    x: -145,
    y: 38.0,
    z: -278,
    padRadius: 28
  },
  {
    id: 'lz_echo',
    code: 'LZ ECHO',
    name: 'Northern Timber & Logging Camp',
    biome: 'timber',
    x: 190,
    y: 18.0,
    z: -258,
    padRadius: 24
  },
  {
    id: 'lz_valkyrie',
    code: 'LZ VALKYRIE',
    name: 'Flooded River Valley & Bridges',
    biome: 'river',
    x: -58,
    y: 0.8,
    z: -118,
    padRadius: 15
  },
  {
    id: 'lz_apex',
    code: 'LZ APEX',
    name: 'Quarantine Medical Complex (Ward 5)',
    biome: 'ward5',
    x: -109,
    y: 0.35,
    z: -32,
    padRadius: 12
  },
  {
    id: 'lz_bravo',
    code: 'LZ BRAVO',
    name: 'Sector 7 Rail Yard Corridor',
    biome: 'sector7',
    x: 40,
    y: 0.35,
    z: -34,
    padRadius: 12
  },
  {
    id: 'lz_whiskey',
    code: 'LZ WHISKEY',
    name: 'Coastal Cargo Port & Foundry (Sektor-9)',
    biome: 'sektor9',
    x: 158,
    y: 0.35,
    z: -68,
    padRadius: 12
  }
] as const;

export const THEATER_BRIDGES: readonly BridgeDeckSpec[] = [
  {
    id: 'west_suspension',
    minX: -117,
    maxX: -107,
    minZ: -198,
    maxZ: -138,
    deckY: 4.2,
    rampLen: 14
  },
  {
    id: 'east_connector',
    minX: 143,
    maxX: 153,
    minZ: -194,
    maxZ: -136,
    deckY: 3.8,
    rampLen: 14
  }
] as const;

export const THEATER_FLIGHT_ROUTES: ReadonlyArray<[TheaterLzSpec['id'], TheaterLzSpec['id']]> = [
  ['lz_alpha', 'lz_valkyrie'],
  ['lz_alpha', 'lz_echo'],
  ['lz_alpha', 'lz_apex'],
  ['lz_valkyrie', 'lz_apex'],
  ['lz_valkyrie', 'lz_bravo'],
  ['lz_echo', 'lz_bravo'],
  ['lz_echo', 'lz_whiskey'],
  ['lz_apex', 'lz_bravo'],
  ['lz_bravo', 'lz_whiskey']
] as const;

interface RoadSegment {
  ax: number;
  az: number;
  ay: number;
  bx: number;
  bz: number;
  by: number;
  halfWidth: number;
  blendWidth: number;
  isAsphalt: boolean;
}

const FLAT_DISTRICT_MIN_X = -228;
const FLAT_DISTRICT_MAX_X = 236;
const FLAT_DISTRICT_MIN_Z = -112; // North edge of existing North Ring Rd (z = -104, w = 16 -> -112..-96)
const FLAT_DISTRICT_MAX_Z = 118;

const DEFAULT_HF_NROWS = 128; // Z axis (row in Rapier heightfield)
const DEFAULT_HF_NCOLS = 104; // X axis (col in Rapier heightfield)

// Precomputed dirt switchback roads & flooded valley highway connector (0 extra DC, baked into splat R!)
const ROAD_POLYLINES: ReadonlyArray<{
  halfWidth: number;
  blendWidth: number;
  isAsphalt: boolean;
  pts: ReadonlyArray<[number, number, number]>; // [x, z, targetY]
}> = [
  // FOB Vanguard (-145, 38, -278) switchback down ridge -> West Suspension Bridge (-112, 4.2, -198)
  {
    halfWidth: 4.5,
    blendWidth: 9.0,
    isAsphalt: false,
    pts: [
      [-145, -278, 38.0],
      [-178, -264, 31.5],
      [-196, -242, 23.0],
      [-160, -228, 14.5],
      [-122, -214, 7.2]
    ]
  },
  // Wider graded embankment shoulder on final West Suspension Bridge north approach (keeps painted halfWidth unchanged)
  {
    halfWidth: 4.5,
    blendWidth: 18.0,
    isAsphalt: false,
    pts: [
      [-122, -214, 7.2],
      [-112, -198, 4.2]
    ]
  },
  // West Bridge south end (-112, 4.2, -138) -> LZ Valkyrie (-58, 0.8, -118) -> Sector 7 North Ring
  {
    halfWidth: 4.8,
    blendWidth: 8.5,
    isAsphalt: false,
    pts: [
      [-112, -138, 4.2],
      [-98, -124, 1.3],
      [-58, -118, 0.8],
      [-58, -106, 0.0]
    ]
  },
  // West Bridge spur -> Mercy St. / Ward 5 North Ring (-84, 0, -106)
  {
    halfWidth: 4.5,
    blendWidth: 7.0,
    isAsphalt: false,
    pts: [
      [-98, -124, 1.3],
      [-84, -112, 0.0]
    ]
  },
  // FOB Vanguard -> East Ridge Trail -> Northern Timber Camp LZ Echo (+190, 18, -258)
  {
    halfWidth: 4.5,
    blendWidth: 10.0,
    isAsphalt: false,
    pts: [
      [-145, -278, 38.0],
      [-92, -296, 33.5],
      [-28, -308, 29.0],
      [38, -296, 25.5],
      [104, -278, 22.0],
      [154, -264, 19.2],
      [190, -258, 18.0]
    ]
  },
  // Timber Camp (+190, 18, -258) -> East Valley Connector Bridge (+148, 3.8, -194)
  {
    halfWidth: 4.5,
    blendWidth: 9.0,
    isAsphalt: false,
    pts: [
      [190, -258, 18.0],
      [218, -238, 13.5],
      [204, -216, 9.0],
      [164, -206, 5.4],
      [148, -194, 3.8]
    ]
  },
  // East Bridge south end (+148, 3.8, -136) -> Sektor-9 / Sector 7 North Ring
  // Wider graded embankment shoulder on final south abutment approach (keeps painted halfWidth unchanged)
  {
    halfWidth: 4.8,
    blendWidth: 18.0,
    isAsphalt: false,
    pts: [
      [148, -136, 3.8],
      [148, -118, 0.6]
    ]
  },
  {
    halfWidth: 4.8,
    blendWidth: 8.0,
    isAsphalt: false,
    pts: [
      [148, -118, 0.6],
      [158, -108, 0.0]
    ]
  },
  {
    halfWidth: 4.2,
    blendWidth: 7.5,
    isAsphalt: false,
    pts: [
      [148, -118, 0.6],
      [108, -114, 0.2],
      [84, -106, 0.0]
    ]
  },
  // Flooded Highway Village east-west road dipping smoothly under shallow water (-1.58m)
  {
    halfWidth: 5.5,
    blendWidth: 8.0,
    isAsphalt: true,
    pts: [
      [-58, -118, 0.8],
      [-28, -124, -0.4],
      [2, -129, -1.56],
      [34, -129, -1.56],
      [62, -124, -0.3],
      [84, -108, 0.0]
    ]
  }
];

const ROAD_SEGMENTS: RoadSegment[] = [];
for (const poly of ROAD_POLYLINES) {
  for (let i = 0; i < poly.pts.length - 1; i++) {
    const a = poly.pts[i];
    const b = poly.pts[i + 1];
    ROAD_SEGMENTS.push({
      ax: a[0],
      az: a[1],
      ay: a[2],
      bx: b[0],
      bz: b[1],
      by: b[2],
      halfWidth: poly.halfWidth,
      blendWidth: poly.blendWidth,
      isAsphalt: poly.isAsphalt
    });
  }
}

function clamp01(v: number): number {
  return v <= 0 ? 0 : v >= 1 ? 1 : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / (edge1 - edge0 || 1e-6));
  return t * t * (3 - 2 * t);
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/** Deterministic integer hash -> [0, 1). */
function hash2(ix: number, iz: number): number {
  let n = Math.imul(ix, 374761393) + Math.imul(iz, 668265263);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function valueNoise2D(x: number, z: number): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const a = hash2(ix, iz);
  const b = hash2(ix + 1, iz);
  const c = hash2(ix, iz + 1);
  const d = hash2(ix + 1, iz + 1);
  return lerp(lerp(a, b, ux), lerp(c, d, ux), uz);
}

function fbm2D(x: number, z: number, octaves = 4): number {
  let sum = 0;
  let amp = 0.5;
  let freq = 1;
  let norm = 0;
  for (let i = 0; i < octaves; i++) {
    sum += valueNoise2D(x * freq, z * freq) * amp;
    norm += amp;
    freq *= 2.03;
    amp *= 0.5;
  }
  return sum / norm;
}

/** Winding river channel centerline Z coordinate, safely north of existing Ward 5/Sector 7/Sektor-9. */
export function getRiverCenterZ(x: number): number {
  return -168 + Math.sin((x + 112) * 0.012) * 10 + Math.sin((x + 112) * 0.024) * 3.5;
}

function getRiverHalfWidth(x: number): number {
  return 16.5 + Math.sin(x * 0.019 + 1.2) * 3.0;
}

function getEstuaryCenterX(z: number): number {
  return 264 + Math.sin((z + 170) * 0.015) * 12 + smoothstep(-90, 140, z) * 26;
}

/** True strictly inside existing flat engineered pads (`ward5` / `sector7` / `sektor9` + North/South Ring Rd). */
export function isInsideFlatDistrict(x: number, z: number): boolean {
  return (
    x >= FLAT_DISTRICT_MIN_X &&
    x <= FLAT_DISTRICT_MAX_X &&
    z >= FLAT_DISTRICT_MIN_Z &&
    z <= FLAT_DISTRICT_MAX_Z
  );
}

const BRIDGE_RAMP_LAT_FEATHER = 8.0;
const BRIDGE_ABUTMENT_SKIRT_Z = 14.0;

function getBridgeDeckInfo(x: number, z: number): { y: number; rampBlend: number } {
  for (let i = 0; i < THEATER_BRIDGES.length; i++) {
    const b = THEATER_BRIDGES[i];
    const latDist = x < b.minX ? b.minX - x : x > b.maxX ? x - b.maxX : 0;
    if (latDist >= BRIDGE_RAMP_LAT_FEATHER) continue;
    const latW = 1 - smoothstep(0, BRIDGE_RAMP_LAT_FEATHER, latDist);
    if (z >= b.minZ && z <= b.maxZ) {
      // Continuously blend abutment flanks across deck edges and corners while keeping mid-span riverbed carved.
      const endDist = Math.min(z - b.minZ, b.maxZ - z);
      if (endDist < BRIDGE_ABUTMENT_SKIRT_Z) {
        const endW = 1 - smoothstep(0, BRIDGE_ABUTMENT_SKIRT_Z, endDist);
        return { y: b.deckY, rampBlend: endW * latW };
      }
      continue;
    }
    if (z >= b.minZ - b.rampLen && z < b.minZ) {
      const t = smoothstep(b.minZ - b.rampLen, b.minZ, z);
      return { y: b.deckY, rampBlend: t * latW };
    }
    if (z > b.maxZ && z <= b.maxZ + b.rampLen) {
      const t = 1 - smoothstep(b.maxZ, b.maxZ + b.rampLen, z);
      return { y: b.deckY, rampBlend: t * latW };
    }
  }
  return { y: 0, rampBlend: 0 };
}

/** True when `(x, z)` sits directly on one of the walkable river bridge decks. */
export function isOnBridgeDeck(x: number, z: number): boolean {
  for (let i = 0; i < THEATER_BRIDGES.length; i++) {
    const b = THEATER_BRIDGES[i];
    if (x >= b.minX && x <= b.maxX && z >= b.minZ && z <= b.maxZ) {
      return true;
    }
  }
  return false;
}

function evaluateRoadInfluence(x: number, z: number): { mask: number; gradeWeight: number; gradeY: number; isAsphalt: number } {
  let maxMask = 0;
  let maxGrade = 0;
  let gradeWSum = 0;
  let gradeWTotal = 0;
  let asphaltMask = 0;
  for (let i = 0; i < ROAD_SEGMENTS.length; i++) {
    const s = ROAD_SEGMENTS[i];
    const abx = s.bx - s.ax;
    const abz = s.bz - s.az;
    const abLenSq = abx * abx + abz * abz;
    const t = abLenSq > 1e-6 ? clamp01(((x - s.ax) * abx + (z - s.az) * abz) / abLenSq) : 0;
    const px = s.ax + abx * t;
    const pz = s.az + abz * t;
    const dist = Math.hypot(x - px, z - pz);
    if (dist < s.halfWidth + s.blendWidth) {
      const m = 1 - smoothstep(s.halfWidth * 0.65, s.halfWidth + 2.2, dist);
      if (m > maxMask) maxMask = m;
      if (s.isAsphalt && m > asphaltMask) asphaltMask = m;
      const g = 1 - smoothstep(s.halfWidth, s.halfWidth + s.blendWidth, dist);
      if (g > 0) {
        const segY = lerp(s.ay, s.by, t);
        gradeWSum += g * segY;
        gradeWTotal += g;
        if (g > maxGrade) maxGrade = g;
      }
    }
  }
  return {
    mask: maxMask,
    gradeWeight: maxGrade,
    gradeY: gradeWTotal > 0 ? gradeWSum / gradeWTotal : 0,
    isAsphalt: asphaltMask
  };
}

/** 0..1 mask covering dirt switchback roads, flooded valley road, and flat LZ pads. */
export function isOnRoadOrPad(x: number, z: number): number {
  let mask = evaluateRoadInfluence(x, z).mask;
  for (let i = 0; i < 3; i++) {
    const lz = THEATER_LZS[i];
    const d = Math.hypot(x - lz.x, z - lz.z);
    if (d < lz.padRadius + 6) {
      const pm = 1 - smoothstep(lz.padRadius - 2, lz.padRadius + 5, d);
      if (pm > mask) mask = pm;
    }
  }
  return clamp01(mask);
}

/**
 * Deterministic single-valued natural + engineered terrain height (excludes bridge decks).
 * Used 1:1 by terrain chunk vertices, Rapier `ColliderDesc.heightfield`, and topographic map baker.
 */
export function sampleTerrainHeight(x: number, z: number): number {
  // Base macro hills rising smoothly north of the river valley toward FOB Vanguard (+38m) & Timber Camp (+18m)
  const northRise = smoothstep(-162, -295, z);
  const fbmMacro = fbm2D(x * 0.0048 + 3.1, z * 0.0048 - 1.7, 4);
  const fbmMid = fbm2D(x * 0.015 - 5.4, z * 0.015 + 2.9, 3);
  const fbmFine = fbm2D(x * 0.042 + 11.2, z * 0.042 - 7.3, 2);

  // Subtle mountain ridge across north/northwest (higher in west near FOB, rolling conifer hills in east)
  const westBias = smoothstep(140, -210, x);
  let h =
    northRise * lerp(14.0, 34.0, westBias) +
    (fbmMacro - 0.45) * lerp(11.0, 26.0, northRise) +
    (fbmMid - 0.5) * lerp(3.4, 7.5, northRise) +
    (fbmFine - 0.5) * 1.1;

  // Keep valley south of river gentle around existing districts before clamping flat district pad
  const valleyLow = smoothstep(-152, -118, z) * (1 - smoothstep(-116, -90, z));
  h = lerp(h, Math.min(h, 4.0) * 0.35 + 0.6, valleyLow * 0.65);

  // Perimeter mountain cliffs framing W / N / NE so player never sees a slab drop-off (+48..+82m)
  const cliffW = smoothstep(-290, -430, x) * (1 - smoothstep(115, 225, z) * 0.72);
  const cliffN = smoothstep(-318, -438, z);
  const cliffNE = smoothstep(265, 428, x) * smoothstep(-160, -290, z);
  const rimMask = Math.max(cliffW, cliffN, cliffNE);
  if (rimMask > 0) {
    const ridged = 1 - Math.abs(fbm2D(x * 0.0082 + 2.3, z * 0.0082 + 4.1, 4) * 2 - 1);
    const cliffBoost = rimMask * rimMask * (34 + ridged * 24 + (fbmMid - 0.45) * 8);
    h += cliffBoost;
  }

  // Natural forested NE mountain ridge behind Timber Camp (far outside LZ ECHO r>115m, hides far skyline corner!)
  const timberBackX = smoothstep(245, 325, x) * (1 - smoothstep(420, 445, x));
  const timberBackZ = smoothstep(-318, -382, z) * (1 - smoothstep(-438, -448, z));
  const timberRidgeMask = timberBackX * timberBackZ;
  if (timberRidgeMask > 0) {
    h += timberRidgeMask * (26.0 + (fbmMid - 0.4) * 7.0);
  }
  if (h > 82) h = 82 - (82 - Math.min(h, 96)) * 0.15;

  // Southwest wooded bluff behind Ward 5 so south edge feels natural before harbor opens east of x=+10
  if (x < 25 && z > 118) {
    const swBluff = smoothstep(118, 198, z) * smoothstep(24, -40, x);
    h = lerp(h, 7.5 + (fbmMacro - 0.35) * 14.0 + cliffW * 26.0, swBluff * 0.85);
  }

  // Grade dirt switchback roads smoothly before carving river channel so bridge ramps meet terrain cleanly
  const road = evaluateRoadInfluence(x, z);
  if (road.gradeWeight > 0) {
    h = lerp(h, road.gradeY, road.gradeWeight * 0.92);
  }

  // Engineer flat elevated LZ pads for Command FOB Vanguard, Timber Camp, and LZ Valkyrie
  for (let i = 0; i < 3; i++) {
    const lz = THEATER_LZS[i];
    const dist = Math.hypot(x - lz.x, z - lz.z);
    if (dist < lz.padRadius + 24) {
      const blend = 1 - smoothstep(lz.padRadius, lz.padRadius + 24, dist);
      h = lerp(h, lz.y, blend);
    }
  }

  // Carve winding river channel (West->East at z ≈ -168 ± 13.5, channel bed y = -3.4m)
  const riverZ = getRiverCenterZ(x);
  const riverHW = getRiverHalfWidth(x);
  const distRiver = Math.abs(z - riverZ);
  if (distRiver < riverHW + 18) {
    const bankCut = 1 - smoothstep(riverHW * 0.58, riverHW + 15, distRiver);
    const bedDepth = -3.4 + (fbmFine - 0.5) * 0.35;
    h = lerp(h, Math.min(h, bedDepth), bankCut);
  }

  // Bridge earthen approach ramps (keeps terrain flush against both bridge ends above river banks)
  const bridge = getBridgeDeckInfo(x, z);
  if (bridge.rampBlend > 0) {
    h = lerp(h, bridge.y, bridge.rampBlend * 0.97);
  }

  // Flooded Highway Village dip bordering south bank of river (x in [-18, +62], z in [-142, -118]) -> y = -1.58m
  const dipX = smoothstep(-28, -8, x) * (1 - smoothstep(52, 74, x));
  const dipZ = smoothstep(-114, -122, z) * (1 - smoothstep(-138, -148, z));
  const dipMask = dipX * dipZ;
  if (dipMask > 0) {
    h = lerp(h, -1.58, dipMask);
  }

  // East estuary bending south along x ≈ +264 east of Sektor-9 seawall into coastal ocean bay
  if (z > -182) {
    const estX = getEstuaryCenterX(z);
    const estW = lerp(20, 48, smoothstep(-170, 120, z));
    const estBlend = (1 - smoothstep(estW * 0.5, estW + 18, Math.abs(x - estX))) * smoothstep(-185, -145, z);
    if (estBlend > 0) {
      h = lerp(h, Math.min(h, -3.8), estBlend);
    }
  }

  // Open coastal ocean harbor bay: z > +130 for x > +10, and x > +245 east of Sektor-9 concrete seawall
  const baySouth = smoothstep(118, 146, z) * smoothstep(2, 28, x);
  const bayEast = smoothstep(236, 260, x) * smoothstep(-185, -135, z);
  const oceanMask = Math.max(baySouth, bayEast);
  if (oceanMask > 0) {
    h = lerp(h, -4.2, oceanMask);
  }

  // Flat engineered concrete slab for existing Ward 5 / Sector 7 / Sektor-9 + North/South Ring Roads (y = 0.0m)
  const fx =
    x < FLAT_DISTRICT_MIN_X
      ? FLAT_DISTRICT_MIN_X - x
      : x > FLAT_DISTRICT_MAX_X
        ? x - FLAT_DISTRICT_MAX_X
        : 0;
  const fz =
    z < FLAT_DISTRICT_MIN_Z
      ? FLAT_DISTRICT_MIN_Z - z
      : z > FLAT_DISTRICT_MAX_Z
        ? z - FLAT_DISTRICT_MAX_Z
        : 0;
  const flatDist = Math.hypot(fx, fz);
  if (flatDist < 12) {
    // Tighter collar on north/east seawall edges so flooded dip & ocean bay remain crisp
    const blend = z < FLAT_DISTRICT_MIN_Z || x > FLAT_DISTRICT_MAX_X || z > FLAT_DISTRICT_MAX_Z
      ? 1 - smoothstep(0, 6.5, flatDist)
      : 1 - smoothstep(0, 12, flatDist);
    h = lerp(h, 0.0, blend);
  }

  // Hard guard against NaN/Inf
  return Number.isFinite(h) ? h : 0;
}

/**
 * Walkable elevation for Physics/Player/AI: returns bridge deck height directly on spans,
 * otherwise exact `sampleTerrainHeight(x, z)`.
 */
export function sampleWalkableHeight(x: number, z: number): number {
  for (let i = 0; i < THEATER_BRIDGES.length; i++) {
    const b = THEATER_BRIDGES[i];
    if (x >= b.minX && x <= b.maxX && z >= b.minZ && z <= b.maxZ) {
      return b.deckY;
    }
  }
  return sampleTerrainHeight(x, z);
}

/** Central-difference terrain surface normal (normalized, zero allocations when `out` supplied). */
export function sampleTerrainNormal(
  x: number,
  z: number,
  out: THREE.Vector3 = new THREE.Vector3()
): THREE.Vector3 {
  const eps = 1.2;
  const hL = sampleTerrainHeight(x - eps, z);
  const hR = sampleTerrainHeight(x + eps, z);
  const hD = sampleTerrainHeight(x, z - eps);
  const hU = sampleTerrainHeight(x, z + eps);
  out.set(hL - hR, 2 * eps, hD - hU).normalize();
  if (!Number.isFinite(out.y) || out.lengthSq() < 0.5) {
    out.set(0, 1, 0);
  }
  return out;
}

/** |dy/dx| + |dy/dz| slope magnitude (`0` flat, `> 0.7` steep). */
export function sampleTerrainSlope(x: number, z: number): number {
  const eps = 1.0;
  const dx = Math.abs(sampleTerrainHeight(x + eps, z) - sampleTerrainHeight(x - eps, z)) / (2 * eps);
  const dz = Math.abs(sampleTerrainHeight(x, z + eps) - sampleTerrainHeight(x, z - eps)) / (2 * eps);
  return dx + dz;
}

/** True when terrain surface is submerged under `WATER_LEVEL_Y + margin` and NOT on a bridge deck. */
export function isUnderWater(x: number, z: number, margin = 0): boolean {
  if (isOnBridgeDeck(x, z)) return false;
  return sampleTerrainHeight(x, z) < WATER_LEVEL_Y + margin;
}

/** Normalized 4-layer terrain splat weights: `[mud/road, forest, grass, rock]`. */
export function sampleBiomeWeights(x: number, z: number): [number, number, number, number] {
  const h = sampleTerrainHeight(x, z);
  const slope = sampleTerrainSlope(x, z);
  const noise = fbm2D(x * 0.019 + 4.7, z * 0.019 - 2.3, 3);
  const rockNoise = fbm2D(x * 0.044 - 8.1, z * 0.044 + 6.5, 2);
  const roadPad = isOnRoadOrPad(x, z);

  // Dark churned wet mud / shoreline / dirt roads
  let wMud = smoothstep(0.18, 0.82, roadPad) * 0.98;
  if (h < WATER_LEVEL_Y + 2.8) {
    wMud = Math.max(wMud, (1 - smoothstep(WATER_LEVEL_Y + 0.2, WATER_LEVEL_Y + 2.8, h)) * 0.95);
  }

  // Weathered slate outcrops on steep cliff faces + high crags so wooded hills remain mossy green
  const outcropPatch = smoothstep(0.60, 0.84, rockNoise) * smoothstep(0.36, 0.62, slope) * 0.38;
  let wRock = smoothstep(0.52, 0.98, slope) * 1.05 + smoothstep(48, 76, h) * 0.55 + outcropPatch;
  wRock = clamp01(wRock * (1 - roadPad * 0.82));

  // Deep dark mossy pine-needle loam across north hills, around FOB/Timber, and lower ridges
  const forestZone =
    smoothstep(-126, -162, z) * 0.92 +
    smoothstep(3, 16, h) * 0.58 +
    (noise - 0.32) * 0.65;
  let wForest = clamp01(forestZone * (1 - wRock * 0.76) * (1 - roadPad * 0.88));

  // Damp overcast moss-grass breaks up open flats and lower slopes
  let wGrass = clamp01(
    (1.0 - wMud * 0.88 - wRock * 0.86 - wForest * 0.68) * (0.65 + (1 - noise) * 0.55)
  );

  if (isInsideFlatDistrict(x, z)) {
    // Under concrete city slabs: subdued gravel/mud/grass margin
    wMud = 0.55;
    wForest = 0.05;
    wGrass = 0.25;
    wRock = 0.15;
  }

  const sum = wMud + wForest + wGrass + wRock;
  if (sum <= 1e-6) return [0.25, 0.25, 0.5, 0.0];
  const inv = 1 / sum;
  return [wMud * inv, wForest * inv, wGrass * inv, wRock * inv];
}

/**
 * Column-major heightfield payload matching `@dimforge/rapier3d-compat`
 * `ColliderDesc.heightfield(nrows, ncols, heights, scale)`.
 * Verified empirically against Rapier WASM: `row` indexes local Z, `col` indexes local X:
 * `heights[row + col * (nrows + 1)]`.
 */
export function buildRapierHeightfieldData(
  nrows = DEFAULT_HF_NROWS,
  ncols = DEFAULT_HF_NCOLS
): {
  nrows: number;
  ncols: number;
  heights: Float32Array;
  scale: { x: number; y: number; z: number };
  centerX: number;
  centerZ: number;
} {
  const { minX, maxX, minZ, maxZ } = THEATER_SKIRT_BOUNDS;
  const spanX = maxX - minX;
  const spanZ = maxZ - minZ;
  const heights = new Float32Array((nrows + 1) * (ncols + 1));

  for (let col = 0; col <= ncols; col++) {
    const x = minX + (col / ncols) * spanX;
    for (let row = 0; row <= nrows; row++) {
      const z = minZ + (row / nrows) * spanZ;
      heights[row + col * (nrows + 1)] = sampleTerrainHeight(x, z);
    }
  }

  return {
    nrows,
    ncols,
    heights,
    scale: { x: spanX, y: 1.0, z: spanZ },
    centerX: (minX + maxX) * 0.5,
    centerZ: (minZ + maxZ) * 0.5
  };
}

function createTerrainSplatMaterial(opts: {
  useNodeMaterials: boolean;
  atlasDiff: THREE.Texture | null;
  atlasNor: THREE.Texture | null;
  atlasArm: THREE.Texture | null;
  maxAnisotropy: number;
}): THREE.Material {
  const { useNodeMaterials, atlasDiff, atlasNor, atlasArm, maxAnisotropy } = opts;

  const configureAtlasTex = (t: THREE.Texture | null, isColor: boolean) => {
    if (!t) return;
    t.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    t.wrapS = THREE.ClampToEdgeWrapping;
    t.wrapT = THREE.ClampToEdgeWrapping;
    t.anisotropy = Math.max(1, maxAnisotropy);
    t.needsUpdate = true;
  };
  configureAtlasTex(atlasDiff, true);
  configureAtlasTex(atlasNor, false);
  configureAtlasTex(atlasArm, false);

  const hasAtlas = Boolean(atlasDiff);

  if (useNodeMaterials && hasAtlas && atlasDiff) {
    const nodeMat = new MeshStandardNodeMaterial({
      color: 0xffffff,
      roughness: 0.9,
      metalness: 0.0,
      side: THREE.FrontSide
    });
    const splat = attribute('aSplat', 'vec4');
    const worldXZ = positionWorld.xz;
    const rawTile = vec2(worldXZ.x, worldXZ.y.negate()).mul(float(1.0 / 9.5));
    const tileFrac = fract(rawTile);
    // 32px periodic wrap gutter inside each 512px quadrant -> [0.0625..0.9375] of quadrant
    const inQuad = tileFrac.mul(float(0.875)).add(float(0.0625)).mul(float(0.5));
    const uvQ0 = inQuad.add(vec2(0.0, 0.5)); // Top-left: mud/road
    const uvQ1 = inQuad.add(vec2(0.5, 0.5)); // Top-right: forest floor
    const uvQ2 = inQuad;                     // Bottom-left: grass
    const uvQ3 = inQuad.add(vec2(0.5, 0.0)); // Bottom-right: rock

    // Continuous distance-based LOD capped at mip 4.5 (zero wrap-edge derivative spike, zero quadrant bleed!)
    const lod = clamp(log2(max(distance(positionWorld, cameraPosition).mul(0.16), float(1.0))), float(0.0), float(4.5));

    const c0 = textureLevel(atlasDiff, uvQ0, lod).rgb.mul(vec3(0.92, 0.84, 0.68)); // Dark damp brown earth/road
    const c1 = textureLevel(atlasDiff, uvQ1, lod).rgb.mul(vec3(0.58, 1.15, 0.62)); // Deep PNW mossy forest loam
    const c2 = textureLevel(atlasDiff, uvQ2, lod).rgb.mul(vec3(0.72, 0.70, 0.56)); // Muted damp olive grass
    const c3 = textureLevel(atlasDiff, uvQ3, lod).rgb.mul(vec3(0.34, 0.35, 0.34)); // Dark damp weathered slate
    const macroWaveA = sin(worldXZ.x.mul(0.043).add(worldXZ.y.mul(0.029)))
      .mul(sin(worldXZ.x.mul(-0.021).add(worldXZ.y.mul(0.051))));
    const macroWaveB = sin(worldXZ.x.mul(0.095).sub(worldXZ.y.mul(0.071))).mul(0.45);
    const macroVar = float(0.96).add(macroWaveA.add(macroWaveB).mul(float(0.22)));
    const wRaw = pow(max(splat, float(0.0001)), float(1.55));
    const wSum = max(wRaw.x.add(wRaw.y).add(wRaw.z).add(wRaw.w), float(0.001));
    const w = wRaw.div(wSum);
    let blendedCol = c0.mul(w.x).add(c1.mul(w.y)).add(c2.mul(w.z)).add(c3.mul(w.w)).mul(macroVar);

    const flatMask = tslSmoothstep(float(0.90), float(0.985), normalize(normalWorld).y);
    const wetWave = sin(worldXZ.x.mul(0.21).add(worldXZ.y.mul(0.17)))
      .mul(sin(worldXZ.x.mul(-0.13).add(worldXZ.y.mul(0.29))))
      .mul(0.5)
      .add(0.5)
      .add(sin(worldXZ.x.mul(0.55).sub(worldXZ.y.mul(0.41))).mul(0.18));
    const wetStreak = tslSmoothstep(float(0.28), float(0.76), wetWave);
    const mudStreak = w.x.mul(flatMask).mul(wetStreak);
    const shoreWet = float(1.0).sub(tslSmoothstep(float(WATER_LEVEL_Y - 0.1), float(WATER_LEVEL_Y + 1.65), positionWorld.y));
    blendedCol = blendedCol.mul(mix(float(1.0), float(0.78), mudStreak.mul(0.65)));
    blendedCol = blendedCol.mul(mix(float(1.0), float(0.46), shoreWet));
    nodeMat.colorNode = clamp(blendedCol, float(0.0), float(1.5));

    const mudWet = clamp(max(mudStreak.mul(0.85), shoreWet.mul(0.85)), float(0.0), float(1.0));
    if (atlasArm) {
      const a0 = textureLevel(atlasArm, uvQ0, lod).rg;
      const a1 = textureLevel(atlasArm, uvQ1, lod).rg;
      const a2 = textureLevel(atlasArm, uvQ2, lod).rg;
      const a3 = textureLevel(atlasArm, uvQ3, lod).rg;
      const armMix = a0.mul(w.x).add(a1.mul(w.y)).add(a2.mul(w.z)).add(a3.mul(w.w));
      const baseRough = clamp(float(0.78).add(armMix.y.mul(0.18)), float(0.84), float(0.95));
      nodeMat.aoNode = armMix.x;
      nodeMat.roughnessNode = mix(baseRough, float(0.38), mudWet.mul(0.68));
    } else {
      nodeMat.roughnessNode = mix(float(0.92), float(0.38), mudWet.mul(0.68));
    }

    if (atlasNor) {
      const n0 = textureLevel(atlasNor, uvQ0, lod).rgb;
      const n1 = textureLevel(atlasNor, uvQ1, lod).rgb;
      const n2 = textureLevel(atlasNor, uvQ2, lod).rgb;
      const n3 = textureLevel(atlasNor, uvQ3, lod).rgb;
      const nMix = n0.mul(w.x).add(n1.mul(w.y)).add(n2.mul(w.z)).add(n3.mul(w.w)).mul(2.0).sub(1.0);
      const nw = normalize(normalWorld);
      const tWorld = normalize(vec3(1.0, 0.0, 0.0).sub(nw.mul(dot(nw, vec3(1.0, 0.0, 0.0)))));
      const bWorld = normalize(cross(nw, tWorld));
      const perturbedWorld = normalize(
        tWorld
          .mul(nMix.x.mul(float(1.38)))
          .add(bWorld.mul(nMix.y.mul(float(1.38))))
          .add(nw.mul(max(nMix.z, float(0.22))))
      );
      nodeMat.normalNode = normalize(transformDirection(perturbedWorld, cameraViewMatrix));
    }

    return nodeMat;
  }

  // WebGL2 GLSL 300 es single-material splat path (<= 3 custom samplers, zero discard, Early-Z 100% preserved)
  const mat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.9,
    metalness: 0.0,
    side: THREE.FrontSide
  });

  if (!hasAtlas || !atlasDiff) {
    // Graceful fallback tint when caller passes null textures
    mat.onBeforeCompile = (shader) => {
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', '#include <common>\nattribute vec4 aSplat;\nvarying vec4 vFpSplat;')
        .replace('#include <worldpos_vertex>', '#include <worldpos_vertex>\nvFpSplat = aSplat;');
      shader.fragmentShader = shader.fragmentShader
        .replace('#include <common>', '#include <common>\nvarying vec4 vFpSplat;')
        .replace(
          '#include <color_fragment>',
          `#include <color_fragment>
vec3 fb = vFpSplat.x * vec3(0.18, 0.14, 0.10) + vFpSplat.y * vec3(0.11, 0.14, 0.08) + vFpSplat.z * vec3(0.15, 0.20, 0.11) + vFpSplat.w * vec3(0.22, 0.23, 0.22);
diffuseColor.rgb = fb;`
        );
    };
    mat.customProgramCacheKey = () => 'fp_terrain_fallback_v1';
    return mat;
  }

  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uTerrainDiff = { value: atlasDiff };
    shader.uniforms.uTerrainNor = { value: atlasNor };
    shader.uniforms.uTerrainArm = { value: atlasArm };
    shader.uniforms.uHasTerrainNor = { value: atlasNor ? 1.0 : 0.0 };
    shader.uniforms.uHasTerrainArm = { value: atlasArm ? 1.0 : 0.0 };
    shader.uniforms.uWaterLevelY = { value: WATER_LEVEL_Y };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
attribute vec4 aSplat;
varying vec4 vFpSplat;
varying highp vec3 vFpTerrainWPos;
varying vec3 vFpTerrainWNorm;`
      )
      .replace(
        '#include <worldpos_vertex>',
        `#include <worldpos_vertex>
vFpSplat = aSplat;
vFpTerrainWPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
vFpTerrainWNorm = normalize(mat3(modelMatrix) * objectNormal);`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
uniform sampler2D uTerrainDiff;
uniform sampler2D uTerrainNor;
uniform sampler2D uTerrainArm;
uniform float uHasTerrainNor;
uniform float uHasTerrainArm;
uniform float uWaterLevelY;
varying vec4 vFpSplat;
varying highp vec3 vFpTerrainWPos;
varying vec3 vFpTerrainWNorm;

vec4 fpSampleQuad(sampler2D tex, vec2 quadOff, vec2 tileUv, vec2 gx, vec2 gy) {
  vec2 inQ = (fract(tileUv) * 0.875 + 0.0625) * 0.5;
  vec2 uvQ = quadOff + inQ;
#if __VERSION__ >= 300
  return textureGrad(tex, uvQ, gx, gy);
#else
  return texture2D(tex, uvQ);
#endif
}`
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
highp vec2 fpTileUv = vec2(vFpTerrainWPos.x, -vFpTerrainWPos.z) * (1.0 / 9.5);
// Clamp derivatives so distant terrain stops at mip 4 (~1px seamless gutter margin -> zero quadrant bleed!)
vec2 fpGx = dFdx(fpTileUv) * 0.4375;
vec2 fpGy = dFdy(fpTileUv) * 0.4375;
float fpMaxD = max(length(fpGx), length(fpGy));
if (fpMaxD > 0.015625) {
  float sc = 0.015625 / fpMaxD;
  fpGx *= sc;
  fpGy *= sc;
}
vec4 fpWRaw = pow(max(vFpSplat, vec4(0.0001)), vec4(1.55));
vec4 fpW = fpWRaw / max(fpWRaw.x + fpWRaw.y + fpWRaw.z + fpWRaw.w, 0.001);
vec3 fpC0 = fpSampleQuad(uTerrainDiff, vec2(0.0, 0.5), fpTileUv, fpGx, fpGy).rgb * vec3(0.92, 0.84, 0.68);
vec3 fpC1 = fpSampleQuad(uTerrainDiff, vec2(0.5, 0.5), fpTileUv, fpGx, fpGy).rgb * vec3(0.58, 1.15, 0.62);
vec3 fpC2 = fpSampleQuad(uTerrainDiff, vec2(0.0, 0.0), fpTileUv, fpGx, fpGy).rgb * vec3(0.72, 0.70, 0.56);
vec3 fpC3 = fpSampleQuad(uTerrainDiff, vec2(0.5, 0.0), fpTileUv, fpGx, fpGy).rgb * vec3(0.34, 0.35, 0.34);
float fpMacroA = sin(vFpTerrainWPos.x * 0.043 + vFpTerrainWPos.z * 0.029) * sin(vFpTerrainWPos.x * -0.021 + vFpTerrainWPos.z * 0.051);
float fpMacroB = sin(vFpTerrainWPos.x * 0.095 - vFpTerrainWPos.z * 0.071) * 0.45;
float fpMacro = 0.96 + 0.22 * (fpMacroA + fpMacroB);
vec3 fpAlbedo = (fpC0 * fpW.x + fpC1 * fpW.y + fpC2 * fpW.z + fpC3 * fpW.w) * fpMacro;
float fpFlatMask = smoothstep(0.90, 0.985, normalize(vFpTerrainWNorm).y);
float fpWetWave = sin(vFpTerrainWPos.x * 0.21 + vFpTerrainWPos.z * 0.17) * sin(vFpTerrainWPos.x * -0.13 + vFpTerrainWPos.z * 0.29) * 0.5 + 0.5 + sin(vFpTerrainWPos.x * 0.55 - vFpTerrainWPos.z * 0.41) * 0.18;
float fpWetStreak = smoothstep(0.28, 0.76, fpWetWave);
float fpMudStreak = fpW.x * fpFlatMask * fpWetStreak;
float fpShoreWet = 1.0 - smoothstep(uWaterLevelY - 0.1, uWaterLevelY + 1.65, vFpTerrainWPos.y);
fpAlbedo *= mix(1.0, 0.78, fpMudStreak * 0.65);
fpAlbedo *= mix(1.0, 0.46, fpShoreWet);
diffuseColor.rgb = clamp(fpAlbedo, 0.0, 1.5);`
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `float roughnessFactor = roughness;
float fpTerrainAO = 1.0;
float fpMudWet = clamp(max(fpMudStreak * 0.85, fpShoreWet * 0.85), 0.0, 1.0);
if (uHasTerrainArm > 0.5) {
  vec2 fpA0 = fpSampleQuad(uTerrainArm, vec2(0.0, 0.5), fpTileUv, fpGx, fpGy).rg;
  vec2 fpA1 = fpSampleQuad(uTerrainArm, vec2(0.5, 0.5), fpTileUv, fpGx, fpGy).rg;
  vec2 fpA2 = fpSampleQuad(uTerrainArm, vec2(0.0, 0.0), fpTileUv, fpGx, fpGy).rg;
  vec2 fpA3 = fpSampleQuad(uTerrainArm, vec2(0.5, 0.0), fpTileUv, fpGx, fpGy).rg;
  vec2 fpArm = fpA0 * fpW.x + fpA1 * fpW.y + fpA2 * fpW.z + fpA3 * fpW.w;
  float fpBaseRough = clamp(0.78 + fpArm.y * 0.18, 0.84, 0.95);
  fpTerrainAO = fpArm.x;
  roughnessFactor = mix(fpBaseRough, 0.38, fpMudWet * 0.68);
} else {
  roughnessFactor = mix(0.92, 0.38, fpMudWet * 0.68);
}`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
if (uHasTerrainNor > 0.5) {
  vec3 fpN0 = fpSampleQuad(uTerrainNor, vec2(0.0, 0.5), fpTileUv, fpGx, fpGy).rgb;
  vec3 fpN1 = fpSampleQuad(uTerrainNor, vec2(0.5, 0.5), fpTileUv, fpGx, fpGy).rgb;
  vec3 fpN2 = fpSampleQuad(uTerrainNor, vec2(0.0, 0.0), fpTileUv, fpGx, fpGy).rgb;
  vec3 fpN3 = fpSampleQuad(uTerrainNor, vec2(0.5, 0.0), fpTileUv, fpGx, fpGy).rgb;
  vec3 fpTn = (fpN0 * fpW.x + fpN1 * fpW.y + fpN2 * fpW.z + fpN3 * fpW.w) * 2.0 - 1.0;
  vec3 fpNw = normalize(vFpTerrainWNorm);
  vec3 fpTw = normalize(vec3(1.0, 0.0, 0.0) - fpNw * fpNw.x);
  vec3 fpBw = normalize(cross(fpNw, fpTw));
  vec3 fpPerturbW = normalize(fpTw * (fpTn.x * 1.38) + fpBw * (fpTn.y * 1.38) + fpNw * max(fpTn.z, 0.22));
  normal = normalize((viewMatrix * vec4(fpPerturbW, 0.0)).xyz);
}`
      )
      .replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
reflectedLight.indirectDiffuse *= fpTerrainAO;
reflectedLight.indirectSpecular *= mix(0.28, 0.72, fpMudWet);`
      );
  };
  mat.customProgramCacheKey = () =>
    `fp_terrain_splat_v3_${atlasNor ? 1 : 0}_${atlasArm ? 1 : 0}`;
  return mat;
}

/**
 * Builds 2×2 = 4 seamless terrain chunks covering `THEATER_SKIRT_BOUNDS` (880m × 700m).
 * Uses exact `sampleTerrainHeight` + `sampleTerrainNormal` across chunk boundaries for zero seams.
 */
export function buildTerrainChunks(opts: {
  useNodeMaterials: boolean;
  atlasDiff: THREE.Texture | null;
  atlasNor: THREE.Texture | null;
  atlasArm: THREE.Texture | null;
  maxAnisotropy?: number;
}): { group: THREE.Group; meshes: THREE.Mesh[]; material: THREE.Material; dispose: () => void } {
  const { minX, maxX, minZ, maxZ } = THEATER_SKIRT_BOUNDS;
  const midX = (minX + maxX) * 0.5;
  const midZ = (minZ + maxZ) * 0.5;
  const segX = Math.floor(DEFAULT_HF_NCOLS / 2); // 52 cells per chunk
  const segZ = Math.floor(DEFAULT_HF_NROWS / 2); // 64 cells per chunk

  const material = createTerrainSplatMaterial({
    useNodeMaterials: opts.useNodeMaterials,
    atlasDiff: opts.atlasDiff,
    atlasNor: opts.atlasNor,
    atlasArm: opts.atlasArm,
    maxAnisotropy: opts.maxAnisotropy ?? 4
  });

  const group = new THREE.Group();
  group.name = 'NewMeridian_TerrainChunks';
  const meshes: THREE.Mesh[] = [];
  const geometries: THREE.BufferGeometry[] = [];
  const tmpNorm = new THREE.Vector3();

  const quads: Array<[number, number, number, number, string]> = [
    [minX, midX, minZ, midZ, 'Terrain_NW'],
    [midX, maxX, minZ, midZ, 'Terrain_NE'],
    [minX, midX, midZ, maxZ, 'Terrain_SW'],
    [midX, maxX, midZ, maxZ, 'Terrain_SE']
  ];

  for (let q = 0; q < quads.length; q++) {
    const [x0, x1, z0, z1, name] = quads[q];
    const vx = segX + 1;
    const vz = segZ + 1;
    const vertCount = vx * vz;
    const positions = new Float32Array(vertCount * 3);
    const normals = new Float32Array(vertCount * 3);
    const uvs = new Float32Array(vertCount * 2);
    const splats = new Float32Array(vertCount * 4);
    const indices = new Uint32Array(segX * segZ * 6);

    let vi = 0;
    for (let iz = 0; iz <= segZ; iz++) {
      const z = lerp(z0, z1, iz / segZ);
      for (let ix = 0; ix <= segX; ix++) {
        const x = lerp(x0, x1, ix / segX);
        const y = sampleTerrainHeight(x, z);
        sampleTerrainNormal(x, z, tmpNorm);
        const w = sampleBiomeWeights(x, z);

        positions[vi * 3] = x;
        positions[vi * 3 + 1] = y;
        positions[vi * 3 + 2] = z;

        normals[vi * 3] = tmpNorm.x;
        normals[vi * 3 + 1] = tmpNorm.y;
        normals[vi * 3 + 2] = tmpNorm.z;

        uvs[vi * 2] = x / 9.5;
        uvs[vi * 2 + 1] = -z / 9.5;

        splats[vi * 4] = w[0];
        splats[vi * 4 + 1] = w[1];
        splats[vi * 4 + 2] = w[2];
        splats[vi * 4 + 3] = w[3];
        vi++;
      }
    }

    let ii = 0;
    for (let iz = 0; iz < segZ; iz++) {
      for (let ix = 0; ix < segX; ix++) {
        const a = iz * vx + ix;
        const b = a + 1;
        const c = a + vx;
        const d = c + 1;
        // Counter-clockwise upward-facing winding (+Y normal): (a, c, b), (b, c, d)
        indices[ii++] = a;
        indices[ii++] = c;
        indices[ii++] = b;
        indices[ii++] = b;
        indices[ii++] = c;
        indices[ii++] = d;
      }
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geom.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
    geom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    geom.setAttribute('aSplat', new THREE.BufferAttribute(splats, 4));
    geom.setIndex(new THREE.BufferAttribute(indices, 1));
    geom.computeBoundingSphere();
    geometries.push(geom);

    const mesh = new THREE.Mesh(geom, material);
    mesh.name = name;
    mesh.receiveShadow = true;
    mesh.castShadow = false;
    group.add(mesh);
    meshes.push(mesh);
  }

  return {
    group,
    meshes,
    material,
    dispose: () => {
      for (let i = 0; i < geometries.length; i++) {
        geometries[i].dispose();
      }
      material.dispose();
    }
  };
}

/**
 * Deterministic topographic tactical base plate rendered straight from `sampleTerrainHeight`,
 * biome weights, water, hillshade (NW sun), 6m/18m contours, dirt roads, bridges, and urban pads.
 */
export function bakeTopographicMapImageData(
  width: number,
  height: number,
  bounds: { minX: number; maxX: number; minZ: number; maxZ: number }
): ImageData {
  const data = new Uint8ClampedArray(width * height * 4);
  const spanX = bounds.maxX - bounds.minX;
  const spanZ = bounds.maxZ - bounds.minZ;
  const heights = new Float32Array(width * height);

  // NW directional sun vector (normalized)
  const sunX = -0.6;
  const sunY = 0.68;
  const sunZ = -0.42;
  const sunInv = 1 / Math.hypot(sunX, sunY, sunZ);
  const sx = sunX * sunInv;
  const sy = sunY * sunInv;
  const sz = sunZ * sunInv;

  for (let py = 0; py < height; py++) {
    const z = bounds.minZ + ((py + 0.5) / height) * spanZ;
    for (let px = 0; px < width; px++) {
      const x = bounds.minX + ((px + 0.5) / width) * spanX;
      heights[py * width + px] = sampleTerrainHeight(x, z);
    }
  }

  for (let py = 0; py < height; py++) {
    const z = bounds.minZ + ((py + 0.5) / height) * spanZ;
    for (let px = 0; px < width; px++) {
      const x = bounds.minX + ((px + 0.5) / width) * spanX;
      const idx = py * width + px;
      const h = heights[idx];
      const o = idx * 4;

      const onBridge = isOnBridgeDeck(x, z);
      const waterDepth = WATER_LEVEL_Y - h;

      if (!onBridge && waterDepth > 0) {
        // Dark slate-blue river / estuary / ocean harbor with subtle shallow turquoise-olive shelf & foam rim
        const deepT = clamp01(waterDepth / 3.0);
        let r = lerp(42, 16, deepT);
        let g = lerp(58, 28, deepT);
        let b = lerp(66, 38, deepT);
        if (waterDepth < 0.28) {
          const foam = 1 - smoothstep(0.0, 0.28, waterDepth);
          r = lerp(r, 98, foam * 0.45);
          g = lerp(g, 114, foam * 0.45);
          b = lerp(b, 120, foam * 0.45);
        }
        data[o] = r;
        data[o + 1] = g;
        data[o + 2] = b;
        data[o + 3] = 255;
        continue;
      }

      const hL = px > 0 ? heights[idx - 1] : h;
      const hR = px < width - 1 ? heights[idx + 1] : h;
      const hU = py > 0 ? heights[idx - width] : h;
      const hD = py < height - 1 ? heights[idx + width] : h;
      const dxM = (2 * spanX) / width;
      const dzM = (2 * spanZ) / height;
      const nx = hL - hR;
      const ny = (dxM + dzM) * 0.5;
      const nz = hU - hD;
      const nInv = 1 / (Math.hypot(nx, ny, nz) || 1);
      const shade = clamp01((nx * sx + ny * sy + nz * sz) * nInv);
      const hill = lerp(0.56, 1.18, shade);

      const slope = Math.abs(hR - hL) / dxM + Math.abs(hD - hU) / dzM;
      const noise = fbm2D(x * 0.018 + 4.7, z * 0.018 - 2.3, 2);
      const road = isOnRoadOrPad(x, z);
      const flat = isInsideFlatDistrict(x, z);
      let w0 = road * 0.94;
      if (h < WATER_LEVEL_Y + 2.4) {
        w0 = Math.max(w0, 1 - smoothstep(WATER_LEVEL_Y + 0.3, WATER_LEVEL_Y + 2.4, h));
      }
      let w3 = clamp01((smoothstep(0.46, 0.92, slope) + smoothstep(42, 62, h) * 0.65) * (1 - road * 0.7));
      let w1 = clamp01((smoothstep(-142, -182, z) * 0.75 + smoothstep(8, 22, h) * 0.45 + (noise - 0.38) * 0.6) * (1 - w3 * 0.8) * (1 - road * 0.85));
      let w2 = clamp01(1.0 - w0 * 0.85 - w3 * 0.85 - w1 * 0.55 + (1 - noise) * 0.25);
      const wSum = w0 + w1 + w2 + w3 || 1;
      w0 /= wSum; w1 /= wSum; w2 /= wSum; w3 /= wSum;
      const canopySpeck = (hash2(Math.floor(x * 0.7), Math.floor(z * 0.7)) - 0.5) * 14;

      // Muted military satellite palette matching Nano Banana PNW theater refs
      let r = w0 * 86 + w1 * 42 + w2 * 58 + w3 * 82;
      let g = w0 * 72 + w1 * 54 + w2 * 70 + w3 * 84;
      let b = w0 * 56 + w1 * 38 + w2 * 46 + w3 * 80;

      if (w1 > 0.35 && road < 0.25) {
        r += canopySpeck * 0.5;
        g += canopySpeck * 0.75;
        b += canopySpeck * 0.35;
      }

      // Engineered flat urban districts (concrete/asphalt base)
      if (flat) {
        r = 56;
        g = 60;
        b = 64;
        // District boundary grid lines subtle tint
        if (Math.abs(x - -84) < 2.5 || Math.abs(x - 84) < 2.5 || Math.abs(z) < 2.0) {
          r = 74;
          g = 78;
          b = 82;
        }
      }

      // Dirt switchback roads & LZ pads
      if (road > 0.15) {
        const rm = smoothstep(0.15, 0.75, road);
        r = lerp(r, 114, rm * 0.78);
        g = lerp(g, 98, rm * 0.78);
        b = lerp(b, 78, rm * 0.78);
      }

      if (onBridge) {
        r = 122;
        g = 114;
        b = 104;
      }

      // Contour lines every 6m (subtle) and index contours every 18m (crisper)
      if (!flat && !onBridge && h > WATER_LEVEL_Y + 0.5) {
        const c6 = Math.floor(h / 6);
        const c18 = Math.floor(h / 18);
        const edge18 = c18 !== Math.floor(hL / 18) || c18 !== Math.floor(hU / 18);
        const edge6 = c6 !== Math.floor(hL / 6) || c6 !== Math.floor(hU / 6);
        if (edge18) {
          r = lerp(r, 18, 0.48);
          g = lerp(g, 20, 0.48);
          b = lerp(b, 18, 0.48);
        } else if (edge6) {
          r = lerp(r, 24, 0.24);
          g = lerp(g, 26, 0.24);
          b = lerp(b, 24, 0.24);
        }
      }

      // Subtle shoreline wet edge darkening
      if (!onBridge && h >= WATER_LEVEL_Y && h < WATER_LEVEL_Y + 1.2) {
        const sw = 1 - smoothstep(WATER_LEVEL_Y, WATER_LEVEL_Y + 1.2, h);
        r *= lerp(1.0, 0.68, sw);
        g *= lerp(1.0, 0.70, sw);
        b *= lerp(1.0, 0.72, sw);
      }

      data[o] = Math.max(0, Math.min(255, Math.round(r * hill)));
      data[o + 1] = Math.max(0, Math.min(255, Math.round(g * hill)));
      data[o + 2] = Math.max(0, Math.min(255, Math.round(b * hill)));
      data[o + 3] = 255;
    }
  }

  return new ImageData(data, width, height);
}
