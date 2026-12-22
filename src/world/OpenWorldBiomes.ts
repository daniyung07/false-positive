import * as THREE from 'three';
import { MeshBasicNodeMaterial } from 'three/webgpu';
import {
  abs,
  attribute,
  cameraPosition,
  clamp,
  dot,
  float,
  max,
  mix,
  normalize,
  positionWorld,
  pow,
  reflect,
  smoothstep as tslSmoothstep,
  texture,
  uniform,
  vec2,
  vec3
} from 'three/tsl';
import { mergeGeometries, mergeVertices } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { StaticBoxCollider } from '../engine/PhysicsWorld';
import type { MinimapFeature, MinimapRect, NavOffMeshLink } from './ArenaTypes';
import {
  getRiverCenterZ,
  isInsideFlatDistrict,
  isOnBridgeDeck,
  isOnRoadOrPad,
  isUnderWater,
  sampleTerrainHeight,
  sampleTerrainNormal,
  THEATER_BRIDGES,
  THEATER_LZS,
  THEATER_SKIRT_BOUNDS,
  WATER_LEVEL_Y
} from './TerrainHeightfield';

// Shared zero-alloc scratch math objects
const _pos = new THREE.Vector3();
const _quat = new THREE.Quaternion();
const _qYaw = new THREE.Quaternion();
const _scale = new THREE.Vector3(1, 1, 1);
const _euler = new THREE.Euler();
const _mat = new THREE.Matrix4();
const _col = new THREE.Color();
const _up = new THREE.Vector3(0, 1, 0);
const _a = new THREE.Vector3();
const _b = new THREE.Vector3();
const _dir = new THREE.Vector3();
const _mid = new THREE.Vector3();

/** Deterministic PRNG (Mulberry32) so forests, rocks, and prop scatter match map & colliders identically. */
function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function ensureUV1(geom: THREE.BufferGeometry): THREE.BufferGeometry {
  const uv = geom.getAttribute('uv');
  if (uv && !geom.getAttribute('uv1')) {
    geom.setAttribute('uv1', uv.clone());
  }
  return geom;
}

function mergeBiomeParts(
  parts: THREE.BufferGeometry[],
  options?: { keepColor?: boolean; ensureUv1?: boolean; nonIndexed?: boolean }
): THREE.BufferGeometry {
  if (parts.length === 0) {
    return new THREE.BoxGeometry(0.01, 0.01, 0.01);
  }
  const keepColor = options?.keepColor ?? false;
  const ensureUv1 = options?.ensureUv1 ?? true;
  const forceNonIndexed = options?.nonIndexed ?? false;

  let anyIndexed = false;
  let anyNonIndexed = false;
  for (let i = 0; i < parts.length; i++) {
    if (parts[i].index) anyIndexed = true;
    else anyNonIndexed = true;
  }
  const toNonIdx = forceNonIndexed || (anyIndexed && anyNonIndexed);

  const normalized: THREE.BufferGeometry[] = [];
  const temps: THREE.BufferGeometry[] = [];
  for (let i = 0; i < parts.length; i++) {
    const src = parts[i];
    const g = toNonIdx && src.index ? src.toNonIndexed() : src;
    if (g !== src) temps.push(g);
    if (!g.getAttribute('normal')) g.computeVertexNormals();
    if (!g.getAttribute('uv')) {
      const cnt = g.getAttribute('position').count;
      g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(cnt * 2), 2));
    }
    if (keepColor && !g.getAttribute('color')) {
      const cnt = g.getAttribute('position').count;
      const arr = new Float32Array(cnt * 3);
      arr.fill(1);
      g.setAttribute('color', new THREE.BufferAttribute(arr, 3));
    }
    for (const key of Object.keys(g.attributes)) {
      if (key === 'position' || key === 'normal' || key === 'uv') continue;
      if (keepColor && key === 'color') continue;
      g.deleteAttribute(key);
    }
    normalized.push(g);
  }

  const merged = mergeGeometries(normalized, false);
  for (let i = 0; i < parts.length; i++) parts[i].dispose();
  for (let i = 0; i < temps.length; i++) temps[i].dispose();
  if (!merged) {
    throw new Error('[OpenWorldBiomes] mergeGeometries returned null');
  }
  if (ensureUv1) ensureUV1(merged);
  merged.computeBoundingBox();
  merged.computeBoundingSphere();
  return merged;
}

function worldBox(
  w: number,
  h: number,
  d: number,
  cx: number,
  cy: number,
  cz: number,
  tileMeters = 4.0,
  ry = 0,
  rx = 0,
  rz = 0
): THREE.BufferGeometry {
  const g = new THREE.BoxGeometry(w, h, d);
  const pos = g.getAttribute('position');
  const norm = g.getAttribute('normal');
  const uv = g.getAttribute('uv');
  for (let i = 0; i < pos.count; i++) {
    const nx = Math.abs(norm.getX(i));
    const ny = Math.abs(norm.getY(i));
    const px = pos.getX(i);
    const py = pos.getY(i);
    const pz = pos.getZ(i);
    if (ny > 0.7) {
      uv.setXY(i, px / tileMeters, pz / tileMeters);
    } else if (nx > 0.7) {
      uv.setXY(i, pz / tileMeters, py / tileMeters);
    } else {
      uv.setXY(i, px / tileMeters, py / tileMeters);
    }
  }
  uv.needsUpdate = true;
  if (rx !== 0 || ry !== 0 || rz !== 0) {
    _euler.set(rx, ry, rz);
    _quat.setFromEuler(_euler);
    _pos.set(cx, cy, cz);
    _scale.set(1, 1, 1);
    _mat.compose(_pos, _quat, _scale);
    g.applyMatrix4(_mat);
  } else {
    g.translate(cx, cy, cz);
  }
  return g;
}

function makeStrutBetween(
  x0: number,
  y0: number,
  z0: number,
  x1: number,
  y1: number,
  z1: number,
  radius: number,
  radialSegs = 6
): THREE.BufferGeometry {
  _a.set(x0, y0, z0);
  _b.set(x1, y1, z1);
  _dir.subVectors(_b, _a);
  const len = _dir.length();
  const safeLen = Math.max(0.05, len);
  _dir.multiplyScalar(1 / safeLen);
  _mid.addVectors(_a, _b).multiplyScalar(0.5);
  _quat.setFromUnitVectors(_up, _dir);
  _scale.set(1, 1, 1);
  _mat.compose(_mid, _quat, _scale);
  const g = new THREE.CylinderGeometry(radius, radius, safeLen, radialSegs, 1);
  g.applyMatrix4(_mat);
  return g;
}

function makeCyl(
  rt: number,
  rb: number,
  h: number,
  segs: number,
  cx: number,
  cy: number,
  cz: number,
  rx = 0,
  ry = 0,
  rz = 0
): THREE.BufferGeometry {
  const g = new THREE.CylinderGeometry(rt, rb, h, segs, 1);
  _euler.set(rx, ry, rz);
  _quat.setFromEuler(_euler);
  _pos.set(cx, cy, cz);
  _scale.set(1, 1, 1);
  _mat.compose(_pos, _quat, _scale);
  g.applyMatrix4(_mat);
  return g;
}

function makeSlopedSlabX(
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  centerZ: number,
  widthZ: number,
  thickness = 0.35
): THREE.BufferGeometry {
  const spanX = Math.max(0.05, Math.abs(x1 - x0));
  const dy = y1 - y0;
  const cosA = spanX / Math.hypot(spanX, dy);
  const tVert = thickness / Math.max(0.25, cosA);
  const g = new THREE.BoxGeometry(spanX, tVert, widthZ);
  const pos = g.getAttribute('position') as THREE.BufferAttribute;
  const minX = Math.min(x0, x1);
  const yStart = x0 <= x1 ? y0 : y1;
  const yEnd = x0 <= x1 ? y1 : y0;
  for (let i = 0; i < pos.count; i++) {
    const t = (pos.getX(i) + spanX * 0.5) / spanX;
    const topY = yStart + (yEnd - yStart) * t;
    pos.setXYZ(i, minX + t * spanX, pos.getY(i) > 0 ? topY : topY - tVert, centerZ + pos.getZ(i));
  }
  pos.needsUpdate = true;
  g.computeVertexNormals();
  return g;
}

function makeSlopedSlabZ(
  z0: number,
  y0: number,
  z1: number,
  y1: number,
  centerX: number,
  widthX: number,
  thickness = 0.35
): THREE.BufferGeometry {
  const spanZ = Math.max(0.05, Math.abs(z1 - z0));
  const dy = y1 - y0;
  const cosA = spanZ / Math.hypot(spanZ, dy);
  const tVert = thickness / Math.max(0.25, cosA);
  const g = new THREE.BoxGeometry(widthX, tVert, spanZ);
  const pos = g.getAttribute('position') as THREE.BufferAttribute;
  const minZ = Math.min(z0, z1);
  const yStart = z0 <= z1 ? y0 : y1;
  const yEnd = z0 <= z1 ? y1 : y0;
  for (let i = 0; i < pos.count; i++) {
    const t = (pos.getZ(i) + spanZ * 0.5) / spanZ;
    const topY = yStart + (yEnd - yStart) * t;
    pos.setXYZ(i, centerX + pos.getX(i), pos.getY(i) > 0 ? topY : topY - tVert, minZ + t * spanZ);
  }
  pos.needsUpdate = true;
  g.computeVertexNormals();
  return g;
}

function loadSafeTex(
  loader: THREE.TextureLoader,
  url: string,
  opts: {
    srgb: boolean;
    repeat?: boolean;
    aniso: number;
    isDisposed: () => boolean;
    trackTex: <T extends THREE.Texture>(t: T) => T;
  }
): THREE.Texture {
  const tex = opts.trackTex(
    loader.load(url, (loaded) => {
      if (opts.isDisposed()) {
        loaded.dispose();
        return;
      }
      loaded.anisotropy = Math.max(1, opts.aniso);
      loaded.needsUpdate = true;
    })
  );
  tex.colorSpace = opts.srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.wrapS = opts.repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.wrapT = opts.repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = Math.max(1, opts.aniso);
  return tex;
}

/** Transforms a local-space BufferGeometry by translation + yaw around +Y. */
function transformLocal(
  g: THREE.BufferGeometry,
  tx: number,
  ty: number,
  tz: number,
  ry = 0
): THREE.BufferGeometry {
  if (ry !== 0) g.rotateY(ry);
  g.translate(tx, ty, tz);
  return g;
}

/** Builds a pitched gable roof pair of corrugated panels over local footprint (w along X, d along Z). */
function buildGableRoofParts(
  out: THREE.BufferGeometry[],
  cx: number,
  eaveY: number,
  cz: number,
  spanX: number,
  spanZ: number,
  ridgeHeight: number,
  overhang: number,
  thickness: number,
  yaw = 0,
  ridgeAlongZ = true,
  fasciaOut?: THREE.BufferGeometry[]
): void {
  const halfSpan = (ridgeAlongZ ? spanX : spanZ) * 0.5 + overhang;
  const length = (ridgeAlongZ ? spanZ : spanX) + overhang * 2;
  const slopeLen = Math.hypot(halfSpan, ridgeHeight);
  const angle = Math.atan2(ridgeHeight, halfSpan);
  const midY = eaveY + ridgeHeight * 0.5;
  for (const side of [-1, 1]) {
    let g: THREE.BufferGeometry;
    if (ridgeAlongZ) {
      g = worldBox(slopeLen, thickness, length, side * (halfSpan * 0.5), midY, 0, 3.6, 0, 0, -side * angle);
    } else {
      g = worldBox(length, thickness, slopeLen, 0, midY, side * (halfSpan * 0.5), 3.6, 0, side * angle, 0);
    }
    transformLocal(g, cx, 0, cz, yaw);
    out.push(g);

    if (fasciaOut) {
      // Solid outer eave fascia board + gable rake bargeboard capping raw corrugated edges cleanly
      if (ridgeAlongZ) {
        fasciaOut.push(
          transformLocal(worldBox(0.14, 0.28, length + 0.08, side * (halfSpan + 0.04), eaveY - 0.04, 0, 2.5), cx, 0, cz, yaw),
          transformLocal(worldBox(slopeLen + 0.08, 0.26, 0.14, side * (halfSpan * 0.5), midY - 0.02, -length * 0.5, 2.5, 0, 0, -side * angle), cx, 0, cz, yaw),
          transformLocal(worldBox(slopeLen + 0.08, 0.26, 0.14, side * (halfSpan * 0.5), midY - 0.02, length * 0.5, 2.5, 0, 0, -side * angle), cx, 0, cz, yaw)
        );
      } else {
        fasciaOut.push(
          transformLocal(worldBox(length + 0.08, 0.28, 0.14, 0, eaveY - 0.04, side * (halfSpan + 0.04), 2.5), cx, 0, cz, yaw),
          transformLocal(worldBox(0.14, 0.26, slopeLen + 0.08, -length * 0.5, midY - 0.02, side * (halfSpan * 0.5), 2.5, 0, side * angle, 0), cx, 0, cz, yaw),
          transformLocal(worldBox(0.14, 0.26, slopeLen + 0.08, length * 0.5, midY - 0.02, side * (halfSpan * 0.5), 2.5, 0, side * angle, 0), cx, 0, cz, yaw)
        );
      }
    }
  }
  if (fasciaOut) {
    const ridgeBeam = ridgeAlongZ
      ? worldBox(0.24, 0.22, length + 0.12, 0, eaveY + ridgeHeight + 0.04, 0, 2.5)
      : worldBox(length + 0.12, 0.22, 0.24, 0, eaveY + ridgeHeight + 0.04, 0, 2.5);
    fasciaOut.push(transformLocal(ridgeBeam, cx, 0, cz, yaw));
  }
}

export interface BiomeSharedDeps {
  group: THREE.Group;
  useNodeMaterials: boolean;
  maxAnisotropy: number;
  isDisposed: () => boolean;
  trackGeom: <T extends THREE.BufferGeometry>(g: T) => T;
  trackMat: <T extends THREE.Material>(m: T) => T;
  trackTex: <T extends THREE.Texture>(t: T) => T;
  registerBoxCollider: (
    box: StaticBoxCollider,
    minimapKind?: MinimapRect['kind'],
    addBvhProxy?: boolean
  ) => number;
  walkableNavParts: THREE.BufferGeometry[];
  coverNodes: { position: THREE.Vector3; normal: THREE.Vector3; isWaistHigh: boolean }[];
  vaultLinks: NavOffMeshLink[];
  minimapFeatures: MinimapFeature[];
  concreteMat: THREE.Material;
  roadDeckMat: THREE.Material;
  metalMat: THREE.Material;
  rustMat: THREE.Material;
  corrugatedMat: THREE.Material;
  woodMat: THREE.Material;
  oliveCanvasMat: THREE.Material;
  burlapMat: THREE.Material;
  pineBarkMat: THREE.Material;
  pineBoughDiff: THREE.Texture;
  pineBoughNor: THREE.Texture;
  horizonMat: THREE.Material;
}

// ============================================================================
// 1. SKY-REFLECTING PLANAR WATER (1 DC, Dual-Path WebGPU TSL / WebGL2 GLSL)
// ============================================================================
export interface WaterSystem {
  mesh: THREE.Mesh;
  update: (elapsedSec: number, isNight: boolean) => void;
}

export function createSkyReflectingWater(deps: BiomeSharedDeps): WaterSystem {
  const { minX, maxX, minZ, maxZ } = THEATER_SKIRT_BOUNDS;
  const widthX = maxX - minX;
  const depthZ = maxZ - minZ;
  const cx = (minX + maxX) * 0.5;
  const cz = (minZ + maxZ) * 0.5;

  const segX = 72;
  const segZ = 56;
  const geom = new THREE.PlaneGeometry(widthX, depthZ, segX, segZ);
  geom.rotateX(-Math.PI * 0.5);
  geom.translate(cx, WATER_LEVEL_Y, cz);

  // Bake analytical water depth into vertex attribute (0 extra DC, 0 depth-prepass read!)
  const pos = geom.getAttribute('position') as THREE.BufferAttribute;
  const depths = new Float32Array(pos.count);
  for (let i = 0; i < pos.count; i++) {
    const wx = pos.getX(i);
    const wz = pos.getZ(i);
    const th = sampleTerrainHeight(wx, wz);
    depths[i] = Math.max(0, Math.min(5.0, WATER_LEVEL_Y - th));
  }
  geom.setAttribute('aWaterDepth', new THREE.BufferAttribute(depths, 1));
  ensureUV1(geom);
  geom.computeBoundingSphere();
  deps.trackGeom(geom);

  const loader = new THREE.TextureLoader();
  const waterNormalTex = loadSafeTex(loader, 'assets/textures/terrain/water_normal.jpg', {
    srgb: false,
    repeat: true,
    aniso: deps.maxAnisotropy,
    isDisposed: deps.isDisposed,
    trackTex: deps.trackTex
  });
  const cloudDayTex = loadSafeTex(loader, 'assets/textures/mattes/sky_clouds_day.jpg', {
    srgb: true,
    repeat: true,
    aniso: deps.maxAnisotropy,
    isDisposed: deps.isDisposed,
    trackTex: deps.trackTex
  });
  const cloudNightTex = loadSafeTex(loader, 'assets/textures/mattes/sky_clouds_night.jpg', {
    srgb: true,
    repeat: true,
    aniso: deps.maxAnisotropy,
    isDisposed: deps.isDisposed,
    trackTex: deps.trackTex
  });

  const uTimeNode = uniform(0.0);
  const uNightNode = uniform(0.0);
  const uTimeGlsl = { value: 0.0 };
  const uNightGlsl = { value: 0.0 };

  let mat: THREE.Material;
  // Shared sky sun direction matching SkyDome.ts so restrained crest glints align naturally
  const sunDirX = 0.525;
  const sunDirY = 0.774;
  const sunDirZ = 0.359;
  const sunLen = Math.hypot(sunDirX, sunDirY, sunDirZ);
  const sdx = sunDirX / sunLen;
  const sdy = sunDirY / sunLen;
  const sdz = sunDirZ / sunLen;

  if (deps.useNodeMaterials) {
    // Unlit controlled optical water shader (WebGPU): prevents hemi/sun/PMREM diffuse washout!
    const nodeMat = new MeshBasicNodeMaterial({
      side: THREE.FrontSide,
      fog: true,
      depthWrite: true
    });
    const wXZ = positionWorld.xz;
    const depth = clamp(attribute('aWaterDepth', 'float'), float(0.0), float(5.0));
    const flowBias = float(1.0).sub(tslSmoothstep(float(-118.0), float(-92.0), wXZ.y));
    const uvA = wXZ.mul(0.145).add(vec2(uTimeNode.mul(0.036).mul(flowBias.mul(0.75).add(0.35)), uTimeNode.mul(0.015)));
    const uvB = wXZ.mul(0.285).add(vec2(uTimeNode.mul(-0.026), uTimeNode.mul(0.042)));
    const nA = texture(waterNormalTex, uvA).rgb.mul(2.0).sub(1.0);
    const nB = texture(waterNormalTex, uvB).rgb.mul(2.0).sub(1.0);
    const ripScale = mix(float(0.58), float(0.95), tslSmoothstep(float(0.02), float(0.55), depth));
    const nMix = nA.add(nB.mul(0.92)).mul(0.58);
    const nW = normalize(vec3(nMix.x.mul(ripScale), float(1.0), nMix.y.mul(ripScale)));
    const rippleCrest = clamp(float(0.84).add(nMix.x.mul(0.62)).add(nMix.y.mul(0.52)), float(0.46), float(1.42));

    const V = normalize(cameraPosition.sub(positionWorld));
    const R = reflect(V.negate(), nW);
    const sunDir = vec3(sdx, sdy, sdz);
    const specRaw = pow(max(dot(R, sunDir), float(0.0)), float(38.0));
    const specGlint = specRaw.mul(mix(float(0.075), float(0.024), uNightNode));

    const skyUv = R.xz.div(max(abs(R.y).add(0.28), float(0.28))).mul(0.34).add(vec2(uTimeNode.mul(0.005), uTimeNode.mul(0.002)));
    // Heavily muted overcast cloud reflection capped strictly so water stays murky olive-slate (#182426..#213033)
    const cDay = texture(cloudDayTex, skyUv).rgb.mul(vec3(0.11, 0.145, 0.155));
    const cNight = texture(cloudNightTex, skyUv).rgb.mul(vec3(0.045, 0.068, 0.095));
    const skyRefl = clamp(mix(cDay, cNight, uNightNode), float(0.0), float(0.062));

    const ndotv = clamp(dot(nW, V), float(0.001), float(1.0));
    const fresnel = clamp(float(0.04).add(float(0.96).mul(pow(float(1.0).sub(ndotv), float(4.2)))), float(0.04), float(0.22));

    // Exact linear olive-slate targets -> sRGB ~(24..46, 36..58, 38..62)
    const shallowDay = vec3(0.015, 0.026, 0.025);
    const deepDay = vec3(0.007, 0.015, 0.017);
    const shallowNight = vec3(0.005, 0.009, 0.010);
    const deepNight = vec3(0.002, 0.005, 0.006);
    const shoreDark = mix(float(0.68), float(1.0), tslSmoothstep(float(0.0), float(0.22), depth));
    const waterBase = mix(
      mix(shallowDay, deepDay, tslSmoothstep(float(0.04), float(1.35), depth)),
      mix(shallowNight, deepNight, tslSmoothstep(float(0.04), float(1.35), depth)),
      uNightNode
    ).mul(rippleCrest).mul(shoreDark);
    const shoreFoam = float(1.0).sub(tslSmoothstep(float(0.01), float(0.08), depth)).mul(mix(float(0.010), float(0.004), uNightNode));
    const glintTint = mix(vec3(0.76, 0.88, 0.90), vec3(0.45, 0.62, 0.82), uNightNode).mul(specGlint);

    nodeMat.colorNode = clamp(
      mix(waterBase, skyRefl, fresnel).add(glintTint).add(vec3(shoreFoam.mul(0.8), shoreFoam.mul(0.85), shoreFoam.mul(0.75))),
      float(0.0),
      float(0.115)
    );
    mat = nodeMat;
  } else {
    // Unlit controlled optical water ShaderMaterial (WebGL2, highp-safe, zero discard, full fog + ACES output)
    const uniforms = THREE.UniformsUtils.merge([
      THREE.UniformsLib.fog,
      {
        uWaterNormal: { value: waterNormalTex },
        uWaterCloudDay: { value: cloudDayTex },
        uWaterCloudNight: { value: cloudNightTex },
        uWaterTime: uTimeGlsl,
        uWaterNight: uNightGlsl,
        uSunDir: { value: new THREE.Vector3(sdx, sdy, sdz) }
      }
    ]);
    const shaderMat = new THREE.ShaderMaterial({
      uniforms,
      fog: true,
      depthWrite: true,
      side: THREE.FrontSide,
      vertexShader: /* glsl */ `
precision highp float;
attribute float aWaterDepth;
varying float vFpWaterDepth;
varying highp vec3 vFpWaterWPos;
#include <common>
#include <fog_pars_vertex>
void main() {
  vFpWaterDepth = aWaterDepth;
  vec4 worldPosition = modelMatrix * vec4(position, 1.0);
  vFpWaterWPos = worldPosition.xyz;
  vec4 mvPosition = viewMatrix * worldPosition;
  gl_Position = projectionMatrix * mvPosition;
  #include <fog_vertex>
}`,
      fragmentShader: /* glsl */ `
precision highp float;
uniform sampler2D uWaterNormal;
uniform sampler2D uWaterCloudDay;
uniform sampler2D uWaterCloudNight;
uniform float uWaterTime;
uniform float uWaterNight;
uniform vec3 uSunDir;
varying float vFpWaterDepth;
varying highp vec3 vFpWaterWPos;
#include <common>
#include <fog_pars_fragment>
void main() {
  highp vec2 fpWxz = vFpWaterWPos.xz;
  float fpDepth = clamp(vFpWaterDepth, 0.0, 5.0);
  float fpFlow = 1.0 - smoothstep(-118.0, -92.0, fpWxz.y);
  highp vec2 fpUvA = fpWxz * 0.145 + vec2(uWaterTime * 0.036 * (0.35 + fpFlow * 0.75), uWaterTime * 0.015);
  highp vec2 fpUvB = fpWxz * 0.285 + vec2(-uWaterTime * 0.026, uWaterTime * 0.042);
  vec3 fpNa = texture2D(uWaterNormal, fpUvA).rgb * 2.0 - 1.0;
  vec3 fpNb = texture2D(uWaterNormal, fpUvB).rgb * 2.0 - 1.0;
  float fpRip = mix(0.58, 0.95, smoothstep(0.02, 0.55, fpDepth));
  vec2 fpNmix = (fpNa.xy + fpNb.xy * 0.92) * 0.58;
  vec3 fpNW = normalize(vec3(fpNmix.x * fpRip, 1.0, fpNmix.y * fpRip));
  float fpRipShade = clamp(0.84 + fpNmix.x * 0.62 + fpNmix.y * 0.52, 0.46, 1.42);
  vec3 fpV = normalize(cameraPosition - vFpWaterWPos);
  vec3 fpR = reflect(-fpV, fpNW);
  float fpSpec = pow(max(dot(fpR, uSunDir), 0.0), 38.0) * mix(0.075, 0.024, uWaterNight);
  vec2 fpSkyUv = fpR.xz / max(abs(fpR.y) + 0.28, 0.28) * 0.34 + vec2(uWaterTime * 0.005, uWaterTime * 0.002);
  vec3 fpCloudDay = texture2D(uWaterCloudDay, fpSkyUv).rgb * vec3(0.11, 0.145, 0.155);
  vec3 fpCloudNight = texture2D(uWaterCloudNight, fpSkyUv).rgb * vec3(0.045, 0.068, 0.095);
  vec3 fpSkyRefl = clamp(mix(fpCloudDay, fpCloudNight, uWaterNight), 0.0, 0.062);
  float fpNdotV = clamp(dot(fpNW, fpV), 0.001, 1.0);
  float fpFres = clamp(0.04 + 0.96 * pow(1.0 - fpNdotV, 4.2), 0.04, 0.22);
  vec3 fpDayBase = mix(vec3(0.015, 0.026, 0.025), vec3(0.007, 0.015, 0.017), smoothstep(0.04, 1.35, fpDepth));
  vec3 fpNightBase = mix(vec3(0.005, 0.009, 0.010), vec3(0.002, 0.005, 0.006), smoothstep(0.04, 1.35, fpDepth));
  float fpShoreDark = mix(0.68, 1.0, smoothstep(0.0, 0.22, fpDepth));
  vec3 fpBase = mix(fpDayBase, fpNightBase, uWaterNight) * fpRipShade * fpShoreDark;
  float fpFoam = (1.0 - smoothstep(0.01, 0.08, fpDepth)) * mix(0.010, 0.004, uWaterNight);
  vec3 fpGlint = mix(vec3(0.76, 0.88, 0.90), vec3(0.45, 0.62, 0.82), uWaterNight) * fpSpec;
  vec3 fpCol = clamp(mix(fpBase, fpSkyRefl, fpFres) + fpGlint + vec3(fpFoam * 0.8, fpFoam * 0.85, fpFoam * 0.75), 0.0, 0.115);
  gl_FragColor = vec4(fpCol, 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
  #include <fog_fragment>
}`
    });
    mat = shaderMat;
  }
  deps.trackMat(mat);

  const mesh = new THREE.Mesh(geom, mat);
  mesh.name = 'NewMeridian_Water';
  mesh.castShadow = false;
  mesh.receiveShadow = false;
  mesh.renderOrder = 2;
  deps.group.add(mesh);

  return {
    mesh,
    update: (elapsedSec: number, isNight: boolean) => {
      uTimeNode.value = elapsedSec;
      uTimeGlsl.value = elapsedSec;
      const n = isNight ? 1.0 : 0.0;
      uNightNode.value = n;
      uNightGlsl.value = n;
    }
  };
}

// ============================================================================
// 2. INSTANCED LOD CONIFER PINE FOREST (2 DC for ~1,300 Lush Douglas-Firs!)
// ============================================================================
function buildConiferPrototype(): {
  trunkGeom: THREE.BufferGeometry;
  canopyGeom: THREE.BufferGeometry;
} {
  const rng = makeRng(0x2f18a913);
  const trunkParts: THREE.BufferGeometry[] = [];
  const canopyParts: THREE.BufferGeometry[] = [];

  // Compact furrowed smooth-shaded trunk (root sunk -1.4m into steep slopes!)
  const mainTrunk = new THREE.CylinderGeometry(0.03, 0.34, 12.6, 7, 2, true);
  mainTrunk.translate(0, 4.9, 0); // spans y = -1.4m .. +11.2m
  const tPos = mainTrunk.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < tPos.count; i++) {
    const py = tPos.getY(i);
    if (py < 0.35) {
      const flare = 1 + (0.35 - py) * 0.38;
      tPos.setX(i, tPos.getX(i) * flare);
      tPos.setZ(i, tPos.getZ(i) * flare);
    }
    const bend = Math.sin(py * 0.21) * 0.08;
    tPos.setX(i, tPos.getX(i) + bend);
  }
  tPos.needsUpdate = true;
  mainTrunk.computeVertexNormals();
  trunkParts.push(mainTrunk);

  // 2 stubby lower dead pine branches sticking below the lush drooping skirt
  for (let bi = 0; bi < 2; bi++) {
    const a = bi * 2.8 + 0.6;
    const by = 1.15 + bi * 0.32;
    const stub = new THREE.CylinderGeometry(0.022, 0.048, 0.85, 4, 1, true);
    _a.set(0, by, 0);
    _b.set(Math.cos(a) * 0.82, by - 0.24, Math.sin(a) * 0.82);
    _dir.subVectors(_b, _a).normalize();
    _mid.addVectors(_a, _b).multiplyScalar(0.5);
    _quat.setFromUnitVectors(_up, _dir);
    _scale.set(1, 1, 1);
    _mat.compose(_mid, _quat, _scale);
    stub.applyMatrix4(_mat);
    trunkParts.push(stub);
  }

  // Neutral AO grayscale vertex shades (douglas_fir_bough.webp already carries true PNW evergreen hue!)
  const colInner = new THREE.Color(0x666666);
  const colMid = new THREE.Color(0xb0b0b0);
  const colTip = new THREE.Color(0xe6e6e6);
  const colSpire = new THREE.Color(0xf6f6f6);
  const tmpCol = new THREE.Color();

  // Adds one arched, V-cupped alpha-cutout Douglas-fir branch-and-needle frond card
  // UV v=0 sits at woody stem inside trunk; UV v=1 fans outward to feathery needle tips.
  const addBoughCard = (
    yBase: number,
    az: number,
    width: number,
    length: number,
    pitchDown: number,
    droopTip: number,
    vFold: number,
    roll: number,
    aoFactor: number,
    segsV: number
  ) => {
    const verts: number[] = [];
    const norms: number[] = [];
    const cols: number[] = [];
    const uvs: number[] = [];
    const idx: number[] = [];

    const cA = Math.cos(az);
    const sA = Math.sin(az);
    const cP = Math.cos(pitchDown);
    const sP = Math.sin(pitchDown);
    const cR = Math.cos(roll);
    const sR = Math.sin(roll);
    const halfW = width * 0.5;
    // Slight stem tuck inside trunk so zero detached floating card gaps show
    const rStart = 0.04;

    const rows = segsV + 1;
    const colsCount = 3; // left edge, raised woody center spine, right edge
    for (let rv = 0; rv < rows; rv++) {
      const vt = rv / segsV;
      // Forward distance along bough & quadratic natural gravity droop
      const fLocal = rStart + vt * length;
      const yDroop = -droopTip * vt * vt;
      // Gentle taper on local width only slightly (photo texture already tapers cleanly!)
      const wHere = halfW;

      for (let cv = 0; cv < colsCount; cv++) {
        const ut = cv * 0.5; // 0, 0.5, 1.0
        const side = (ut - 0.5) * 2.0; // -1, 0, +1
        const sLocal = side * wHere;
        // Arch cross-section: center woody spine slightly raised (+vFold), wingtips gently cupped down
        const archY = (1.0 - Math.abs(side)) * vFold;

        // Roll around local forward axis (bough twist)
        const rx = sLocal * cR - archY * sR;
        const ry0 = sLocal * sR + archY * cR + yDroop;
        // Pitch downward from trunk
        const fwd = fLocal * cP - ry0 * sP;
        const wy = yBase + (-fLocal * sP + ry0 * cP);

        // Rotate around tree Y axis by azimuth
        const wx = cA * fwd - sA * rx;
        const wz = sA * fwd + cA * rx;
        verts.push(wx, wy, wz);

        // Soft hemispherical crown-blended normal so overcast light wraps naturally across crossed cards
        _dir.set(cA * (0.68 + vt * 0.24) - sA * side * 0.30, 0.58 - vt * 0.22 + (1 - Math.abs(side)) * 0.14, sA * (0.68 + vt * 0.24) + cA * side * 0.30).normalize();
        norms.push(_dir.x, _dir.y, _dir.z);

        // AO gradient: darker near trunk underside, brighter toward outer sky-facing needle tips
        tmpCol.copy(colInner).lerp(colMid, Math.min(1, vt * 1.15)).lerp(colTip, Math.max(0, (vt - 0.45) * 1.8));
        if (aoFactor > 0.72) tmpCol.lerp(colSpire, (aoFactor - 0.72) * 1.2);
        const shade = (0.76 + aoFactor * 0.34) * (0.90 + Math.abs(side) * 0.12);
        cols.push(tmpCol.r * shade, tmpCol.g * shade, tmpCol.b * shade);
        uvs.push(ut, vt);
      }
    }

    for (let rv = 0; rv < segsV; rv++) {
      for (let cv = 0; cv < 2; cv++) {
        const a = rv * 3 + cv;
        const b = a + 1;
        const c = a + 3;
        const d = c + 1;
        idx.push(a, c, b, b, c, d);
      }
    }

    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(norms, 3));
    g.setAttribute('color', new THREE.Float32BufferAttribute(cols, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    g.setIndex(idx);
    canopyParts.push(g);
  };

  // 13 tightly overlapped drooping spiral whorls of V-cupped Douglas-fir branch cards (ZERO ConeGeometry, ZERO ladder gaps!)
  // Alternating roll twist gives lush side-on needle volume; ~280 tris/tree across the exact same 2 InstancedMesh DC total.
  const tiers: Array<[number, number, number, number, number, number, number, number]> = [
    // [yBase, count, width, length, pitchDownRad, droopTip, ao, segsV]
    [1.80, 6, 5.20, 4.70, 0.56, 1.85, 0.04, 1],
    [2.58, 5, 4.95, 4.45, 0.54, 1.72, 0.12, 1],
    [3.38, 6, 4.65, 4.20, 0.51, 1.60, 0.20, 1],
    [4.18, 5, 4.30, 3.90, 0.48, 1.48, 0.28, 1],
    [4.98, 5, 3.95, 3.60, 0.45, 1.35, 0.36, 1],
    [5.78, 5, 3.60, 3.25, 0.42, 1.22, 0.44, 1],
    [6.55, 5, 3.20, 2.95, 0.38, 1.08, 0.52, 1],
    [7.32, 4, 2.82, 2.65, 0.34, 0.94, 0.60, 1],
    [8.08, 4, 2.45, 2.32, 0.30, 0.80, 0.68, 1],
    [8.82, 4, 2.08, 2.02, 0.24, 0.66, 0.76, 1],
    [9.52, 4, 1.72, 1.75, 0.14, 0.50, 0.84, 1],
    [10.15, 3, 1.40, 1.50, -0.04, 0.32, 0.90, 1],
    [10.72, 3, 1.12, 1.28, -0.32, 0.18, 0.95, 1]
  ];
  let phi = rng() * Math.PI * 2;
  for (let ti = 0; ti < tiers.length; ti++) {
    const [yB, cnt, wCard, lenCard, pitch, droop, ao, segs] = tiers[ti];
    for (let k = 0; k < cnt; k++) {
      const az = phi + (k / cnt) * Math.PI * 2 + (rng() - 0.5) * 0.38;
      const yJit = yB + (rng() - 0.5) * 0.42;
      const wJit = wCard * (0.90 + rng() * 0.24);
      const lJit = lenCard * (0.88 + rng() * 0.24);
      const pJit = pitch + (rng() - 0.5) * 0.16;
      // Alternating bough roll (±0.38..0.62 rad) presents broad lush needle faces horizontally AND side-on!
      const sign = ((ti + k) % 2 === 0) ? 1 : -1;
      const rJit = sign * (0.30 + rng() * 0.32);
      addBoughCard(yJit, az, wJit, lJit, pJit, droop * (0.88 + rng() * 0.24), 0.22 + (1 - ao) * 0.14, rJit, ao, segs);
    }
    phi += 2.39996 + (rng() - 0.5) * 0.30;
  }
  // 10 steep inner evergreen skirt fill cards tucked close to trunk so no bare horizontal ladder gaps ever show!
  for (let fi = 0; fi < 10; fi++) {
    const fy = 2.4 + fi * 0.82;
    const t = fi / 9;
    const az = fi * 2.39996 + 0.7;
    addBoughCard(fy, az, 2.75 - t * 1.45, 2.55 - t * 1.25, 0.88 - t * 0.22, 0.95 - t * 0.55, 0.18, (fi % 2 === 0 ? 0.38 : -0.38), 0.08 + t * 0.65, 1);
  }
  // 3 crossed apical leader tip boughs tucked seamlessly into top whorl (ZERO floating tuft!)
  for (let s = 0; s < 3; s++) {
    addBoughCard(10.55 + s * 0.22, phi + (s * Math.PI * 2) / 3, 1.38 - s * 0.16, 2.15 - s * 0.20, -1.24, 0.06, 0.14, (rng() - 0.5) * 0.24, 0.98, 1);
  }

  return {
    trunkGeom: mergeBiomeParts(trunkParts, { ensureUv1: true }),
    canopyGeom: mergeBiomeParts(canopyParts, { keepColor: true, ensureUv1: true })
  };
}

export function createInstancedConiferForest(deps: BiomeSharedDeps): {
  treeCount: number;
  trunkInst: THREE.InstancedMesh;
  canopyInst: THREE.InstancedMesh;
} {
  const { trunkGeom, canopyGeom } = buildConiferPrototype();
  deps.trackGeom(trunkGeom);
  deps.trackGeom(canopyGeom);

  const canopyMat = deps.trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: deps.pineBoughDiff,
      normalMap: deps.pineBoughNor,
      normalScale: new THREE.Vector2(0.75, 0.75),
      alphaTest: 0.22,
      vertexColors: true,
      side: THREE.DoubleSide,
      roughness: 0.88,
      metalness: 0.0
    })
  );
  canopyMat.envMapIntensity = 0.38;

  const rng = makeRng(0x7c44be21);
  const placedX: number[] = [];
  const placedZ: number[] = [];
  const trees: Array<[number, number, number, number, number, number]> = []; // x, y, z, yaw, scaleXZ, scaleY

  const isClear = (x: number, z: number, minSpace: number): boolean => {
    if (x < THEATER_SKIRT_BOUNDS.minX + 10 || x > THEATER_SKIRT_BOUNDS.maxX - 10) return false;
    if (z < THEATER_SKIRT_BOUNDS.minZ + 10 || z > THEATER_SKIRT_BOUNDS.maxZ - 10) return false;
    if (isInsideFlatDistrict(x, z)) return false;
    // Keep 5.0m margin outside blast walls / harbor seawall (allows close perimeter berm pines!)
    if (x >= -232.5 && x <= 240.5 && z >= -116.5 && z <= 123.0) return false;
    // West & SW rim architectural backdrop buildings (prevent trees poking through roofs!)
    if (x >= -278 && x <= -230 && z >= -108 && z <= 130) return false;
    if (x >= -190 && x <= 2 && z >= 152 && z <= 198) return false;
    // Flooded Village clearing
    if (x >= -26 && x <= 64 && z >= -152 && z <= -108) return false;
    // Timber Camp sawmill / cabin / log yard clearing (keep surrounding hills lush & tight!)
    if (x >= 166 && x <= 216 && z >= -279 && z <= -238) return false;
    // Keep river channel + shore clear
    if (isUnderWater(x, z, 0.85)) return false;
    const h = sampleTerrainHeight(x, z);
    if (h < WATER_LEVEL_Y + 0.85) return false;
    if (isOnRoadOrPad(x, z) > 0.25) return false;
    if (isOnBridgeDeck(x, z)) return false;
    for (let bi = 0; bi < THEATER_BRIDGES.length; bi++) {
      const b = THEATER_BRIDGES[bi];
      if (x >= b.minX - 9 && x <= b.maxX + 9 && z >= b.minZ - b.rampLen - 4 && z <= b.maxZ + b.rampLen + 4) {
        return false;
      }
    }
    // Keep North wall highway gate breaches open!
    if (z >= -130 && z <= -112) {
      if ((x > -98 && x < -44) || (x > 70 && x < 98) || (x > 138 && x < 170)) return false;
    }
    // Clear of LZ pads + FOB hero sightline wedge looking SE over UH-60 toward river & city!
    if (Math.hypot(x - -145, z - -278) < 31) return false;
    if (x > -156 && x < -102 && z > -282 && z < -234) return false; // SE cliff vista wedge!
    if (Math.hypot(x - 190, z - -258) < 26) return false;
    if (Math.hypot(x - -58, z - -118) < 21) return false;

    const minSq = minSpace * minSpace;
    for (let i = 0; i < placedX.length; i++) {
      const dx = placedX[i] - x;
      const dz = placedZ[i] - z;
      if (dx * dx + dz * dz < minSq) return false;
    }
    return true;
  };

  const tryAdd = (x: number, z: number, minSpace: number, sMin: number, sMax: number): boolean => {
    if (!isClear(x, z, minSpace)) return false;
    const y = sampleTerrainHeight(x, z);
    const sY = sMin + rng() * (sMax - sMin);
    const sXZ = sY * (0.94 + rng() * 0.30);
    placedX.push(x);
    placedZ.push(z);
    trees.push([x, y, z, rng() * Math.PI * 2, sXZ, sY]);
    return true;
  };

  // Ring 1: Dense conifers framing Command FOB Vanguard ridge (~310 trees)
  for (let i = 0; i < 1100 && trees.length < 310; i++) {
    const a = rng() * Math.PI * 2;
    const r = 32 + rng() * 86;
    tryAdd(-145 + Math.cos(a) * r, -278 + Math.sin(a) * r, 4.4, 0.88, 1.54);
  }
  // Ring 2: Very dense lush Timber Camp hillside forest wall matching logging camp ref (+790 -> ~1,100)
  for (let i = 0; i < 3200 && trees.length < 1100; i++) {
    const x = 110 + rng() * 310;
    const z = -430 + rng() * 230;
    tryAdd(x, z, 4.2, 0.94, 1.72);
  }
  // Ring 3: Dense outer perimeter berm pines breaking up Ward 5 / Sector 7 / Sektor-9 straight concrete walls (+260 -> ~1,360)
  for (let i = 0; i < 1200 && trees.length < 1360; i++) {
    const pick = rng();
    if (pick < 0.38) {
      tryAdd(-236 + rng() * 474, -132 + rng() * 15.0, 3.9, 0.78, 1.38);
    } else if (pick < 0.70) {
      tryAdd(-256 + rng() * 22.5, -114 + rng() * 236, 4.0, 0.80, 1.38);
    } else {
      tryAdd(-234 + rng() * 242, 123.5 + rng() * 28, 4.2, 0.80, 1.42);
    }
  }
  // Ring 4: Winding River Valley wooded north & south slopes (+760 -> ~2,120)
  for (let i = 0; i < 3200 && trees.length < 2120; i++) {
    const x = -415 + rng() * 785;
    const rz = getRiverCenterZ(x);
    const side = rng() > 0.42 ? -1 : 1;
    const z = rz + side * (19 + rng() * 96);
    tryAdd(x, z, 4.6, 0.86, 1.56);
  }
  // Ring 5: Sektor-9 flanking distant hills & East Bay backdrop ridges (+280 -> ~2,400)
  for (let i = 0; i < 1600 && trees.length < 2400; i++) {
    const x = 165 + rng() * 265;
    const z = -225 + rng() * 105;
    tryAdd(x, z, 4.5, 0.90, 1.65);
  }
  // Ring 6: Full theater mountain cliffs, ridges & SW wooded bluff fill (~2,850 trees total!)
  for (let i = 0; i < 4800 && trees.length < 2850; i++) {
    const x = -432 + rng() * 856;
    const z = -432 + rng() * 665;
    tryAdd(x, z, 5.8, 0.84, 1.66);
  }

  const trunkInst = new THREE.InstancedMesh(trunkGeom, deps.pineBarkMat, trees.length);
  trunkInst.name = 'NewMeridian_ConiferTrunks';
  trunkInst.castShadow = false;
  trunkInst.receiveShadow = true;

  const canopyInst = new THREE.InstancedMesh(canopyGeom, canopyMat, trees.length);
  canopyInst.name = 'NewMeridian_ConiferCanopies';
  canopyInst.castShadow = false;
  canopyInst.receiveShadow = true;

  // Subtle natural evergreen tint shifts (photo bough texture carries base PNW green!)
  const palette = [0xffffff, 0xeaf2e4, 0xdce6d6, 0xf2f1e1, 0xd6e1d3, 0xe6f0e0, 0xdfe9d9];
  for (let i = 0; i < trees.length; i++) {
    const [tx, ty, tz, yaw, sXZ, sY] = trees[i];
    _euler.set((rng() - 0.5) * 0.055, yaw, (rng() - 0.5) * 0.055);
    _quat.setFromEuler(_euler);
    _pos.set(tx, ty, tz);
    _scale.set(sXZ, sY, sXZ);
    _mat.compose(_pos, _quat, _scale);
    trunkInst.setMatrixAt(i, _mat);
    canopyInst.setMatrixAt(i, _mat);
    _col.setHex(palette[Math.floor(rng() * palette.length)]);
    canopyInst.setColorAt(i, _col);
  }
  trunkInst.instanceMatrix.needsUpdate = true;
  canopyInst.instanceMatrix.needsUpdate = true;
  if (canopyInst.instanceColor) canopyInst.instanceColor.needsUpdate = true;
  trunkInst.computeBoundingSphere();
  canopyInst.computeBoundingSphere();
  deps.group.add(trunkInst, canopyInst);

  return { treeCount: trees.length, trunkInst, canopyInst };
}

/** Computes dominant-axis box-projected UVs so granite/gravel PBR never stretches across boulders. */
function applyBoxProjectedRockUVs(geom: THREE.BufferGeometry, tileMeters = 1.8): void {
  const pos = geom.getAttribute('position') as THREE.BufferAttribute;
  const norm = geom.getAttribute('normal') as THREE.BufferAttribute;
  const uvs = new Float32Array(pos.count * 2);
  const inv = 1 / Math.max(0.25, tileMeters);
  for (let i = 0; i < pos.count; i++) {
    const px = pos.getX(i);
    const py = pos.getY(i);
    const pz = pos.getZ(i);
    const ax = Math.abs(norm.getX(i));
    const ay = Math.abs(norm.getY(i));
    const az = Math.abs(norm.getZ(i));
    if (ay >= ax && ay >= az) {
      uvs[i * 2] = px * inv;
      uvs[i * 2 + 1] = pz * inv;
    } else if (ax >= az) {
      uvs[i * 2] = pz * inv;
      uvs[i * 2 + 1] = py * inv;
    } else {
      uvs[i * 2] = px * inv;
      uvs[i * 2 + 1] = py * inv;
    }
  }
  geom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
}

/** Deterministic cleavage-plane angular displacement keeping shared vertices crack-free prior to un-indexing. */
function displaceAngularGranite(geom: THREE.BufferGeometry, seed: number): void {
  const pos = geom.getAttribute('position') as THREE.BufferAttribute;
  const planes: Array<[number, number, number, number]> = [
    [0.72, 0.42, 0.55, 0.78 + ((seed & 7) * 0.015)],
    [-0.64, 0.58, 0.50, 0.74 + (((seed >> 3) & 7) * 0.018)],
    [0.24, 0.88, -0.41, 0.66 + (((seed >> 6) & 7) * 0.016)],
    [-0.45, -0.32, -0.83, 0.76 + (((seed >> 9) & 7) * 0.015)]
  ];
  for (let i = 0; i < pos.count; i++) {
    let vx = pos.getX(i);
    let vy = pos.getY(i);
    let vz = pos.getZ(i);
    const len = Math.hypot(vx, vy, vz) || 1;
    const nx = vx / len;
    const ny = vy / len;
    const nz = vz / len;
    // Quantize direction mildly for crisp fractured ridges with zero cracks across shared corners
    const f1 = Math.sin(nx * 3.1 + ny * 2.4 + nz * 2.9 + seed) * 0.14;
    const f2 = Math.cos(nx * 5.7 - nz * 4.9 + ny * 3.7 + seed * 0.7) * 0.08;
    const rad = 0.94 + f1 + f2;
    vx *= rad;
    vy *= rad;
    vz *= rad;
    // Slice flat fractured granite cleavage faces
    for (let p = 0; p < planes.length; p++) {
      const [px, py, pz, dist] = planes[p];
      const d = vx * px + vy * py + vz * pz;
      const lim = dist * len;
      if (d > lim) {
        const push = (d - lim) * 0.78;
        vx -= px * push;
        vy -= py * push;
        vz -= pz * push;
      }
    }
    const sy = vy < -0.2 ? vy * 0.58 : vy * 0.74;
    pos.setXYZ(i, vx * 1.14, sy, vz * 0.96);
  }
  pos.needsUpdate = true;
}

/** Builds a grounded craggy mossy granite boulder (1 DC instanced, welded manifold normals, flared base skirt). */
function buildMossyBoulderPrototype(): THREE.BufferGeometry {
  const raw = new THREE.IcosahedronGeometry(1.0, 2);
  raw.deleteAttribute('normal');
  raw.deleteAttribute('uv');
  const g = mergeVertices(raw, 1e-4);
  raw.dispose();
  const pos = g.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    const vx = pos.getX(i);
    const vy = pos.getY(i);
    const vz = pos.getZ(i);
    const len = Math.hypot(vx, vy, vz) || 1;
    const nx = vx / len;
    const ny = vy / len;
    const nz = vz / len;
    // Craggy multi-octave ridged granite displacement (broad angular rock facets, no smooth boat hull)
    const r1 = (1.0 - Math.abs(Math.sin(nx * 2.4 + ny * 1.7 + nz * 2.1 + 1.2))) * 0.20 - 0.08;
    const r2 = Math.cos(nx * 4.5 - nz * 3.9 + ny * 2.8 + 0.7) * 0.095;
    const r3 = (1.0 - Math.abs(Math.sin(nz * 6.1 + nx * 5.2 - ny * 2.9 + 2.0))) * 0.065 - 0.025;
    const rad = 0.90 + r1 + r2 + r3;
    // Broaden lower hemisphere smoothly into a planted base skirt (never pinches inward like a whale belly)
    const baseFlare = vy < 0 ? 1.0 + Math.min(1, -vy) * 0.34 : 1.0 - Math.max(0, vy - 0.15) * 0.08;
    const sy = vy < 0 ? vy * rad * 0.68 : vy * rad * 0.86;
    pos.setXYZ(i, vx * rad * 1.04 * baseFlare, sy, vz * rad * 0.94 * baseFlare);
  }
  pos.needsUpdate = true;
  g.computeVertexNormals();
  applyBoxProjectedRockUVs(g, 1.8);
  const norm = g.getAttribute('normal') as THREE.BufferAttribute;
  const cols = new Float32Array(pos.count * 3);
  const colBot = new THREE.Color(0x313632);
  const colGranite = new THREE.Color(0x4d524c);
  const colMoss = new THREE.Color(0x34462a);
  const tmp = new THREE.Color();
  for (let i = 0; i < pos.count; i++) {
    const ny = norm.getY(i);
    const py = pos.getY(i);
    const px = pos.getX(i);
    const pz = pos.getZ(i);
    const rockShade = 0.82 + 0.26 * (0.5 + 0.5 * Math.sin(px * 3.3 + pz * 2.8));
    tmp.copy(colGranite).multiplyScalar(rockShade);
    if (py < -0.10) {
      tmp.lerp(colBot, Math.min(1, (-0.10 - py) * 1.15));
    }
    const mossMask = Math.max(0, Math.min(1, (ny - 0.18) * 2.05 + Math.sin(px * 3.9 - pz * 3.4) * 0.26));
    tmp.lerp(colMoss, mossMask * 0.78);
    cols[i * 3] = tmp.r;
    cols[i * 3 + 1] = tmp.g;
    cols[i * 3 + 2] = tmp.b;
  }
  g.setAttribute('color', new THREE.BufferAttribute(cols, 3));
  ensureUV1(g);
  g.computeBoundingBox();
  g.computeBoundingSphere();
  return g;
}

export function createInstancedMossyBoulders(
  deps: BiomeSharedDeps,
  rockMatOptions?: { map?: THREE.Texture | null; normalMap?: THREE.Texture | null }
): { boulderCount: number; mesh: THREE.InstancedMesh } {
  const geom = deps.trackGeom(buildMossyBoulderPrototype());
  const mat = deps.trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: rockMatOptions?.map ?? null,
      normalMap: rockMatOptions?.normalMap ?? null,
      normalScale: new THREE.Vector2(1.25, 1.25),
      vertexColors: true,
      flatShading: false,
      roughness: 0.95,
      metalness: 0.0
    })
  );
  mat.envMapIntensity = 0.18;

  const rng = makeRng(0x5b3c9e17);
  const rocks: Array<[number, number, number, number, number, number, number]> = []; // x, y, z, yaw, sx, sy, sz

  const tryRock = (x: number, z: number, sMin: number, sMax: number): boolean => {
    if (x < THEATER_SKIRT_BOUNDS.minX + 12 || x > THEATER_SKIRT_BOUNDS.maxX - 12) return false;
    if (z < THEATER_SKIRT_BOUNDS.minZ + 12 || z > THEATER_SKIRT_BOUNDS.maxZ - 12) return false;
    if (isInsideFlatDistrict(x, z)) return false;
    if (x >= -232 && x <= 240 && z >= -116 && z <= 122) return false;
    // Keep Flooded Village left house-stilt foreground apron completely clear of bank boulders (`05`!)
    if (x >= -28 && x <= 68 && z >= -156 && z <= -112) return false;
    if (isOnRoadOrPad(x, z) > 0.42) return false;
    if (isOnBridgeDeck(x, z)) return false;
    // Keep boulders strictly off FOB Vanguard walkable apron & >= 6.0m from playerSpawn (-158, -284)
    if (Math.hypot(x - -145, z - -278) < 15.0) return false;
    if (Math.hypot(x - -158, z - -284) < 6.0) return false;
    if (x > 162 && x < 216 && z > -294 && z < -244) return false; // Keep sawmill yard & west/north fence perimeter clear
    const y = sampleTerrainHeight(x, z);
    if (y < WATER_LEVEL_Y - 0.65) return false;
    const base = sMin + rng() * (sMax - sMin);
    rocks.push([
      x,
      y,
      z,
      rng() * Math.PI * 2,
      base * (0.85 + rng() * 0.65),
      base * (0.62 + rng() * 0.42),
      base * (0.85 + rng() * 0.65)
    ]);
    return true;
  };

  // FOB Vanguard cliff rim & helipad perimeter rocky outcrops
  for (let i = 0; i < 95 && rocks.length < 44; i++) {
    const a = rng() * Math.PI * 2;
    const r = 13.5 + rng() * 34;
    tryRock(-145 + Math.cos(a) * r, -278 + Math.sin(a) * r, 0.9, 2.6);
  }
  // Timber Camp surrounding hillsides & rocky ledges
  for (let i = 0; i < 120 && rocks.length < 96; i++) {
    const a = rng() * Math.PI * 2;
    const r = 24 + rng() * 68;
    tryRock(190 + Math.cos(a) * r, -258 + Math.sin(a) * r, 1.0, 2.9);
  }
  // River Valley shorelines & rocky bridge embankments
  for (let i = 0; i < 180 && rocks.length < 156; i++) {
    const x = -280 + rng() * 540;
    const rz = getRiverCenterZ(x);
    const side = rng() > 0.5 ? -1 : 1;
    tryRock(x, rz + side * (16 + rng() * 24), 0.95, 2.5);
  }
  // Outer perimeter berms outside Ward 5 / Sector 7 / Sektor-9 walls
  for (let i = 0; i < 140 && rocks.length < 198; i++) {
    const pick = rng();
    if (pick < 0.4) tryRock(-228 + rng() * 455, -124 + rng() * 7, 0.9, 2.1);
    else if (pick < 0.72) tryRock(-242 + rng() * 9, -110 + rng() * 228, 1.0, 2.4);
    else tryRock(-226 + rng() * 220, 122 + rng() * 14, 0.9, 2.2);
  }

  const inst = new THREE.InstancedMesh(geom, mat, rocks.length);
  inst.name = 'NewMeridian_MossyBoulders';
  inst.castShadow = false;
  inst.receiveShadow = true;
  const rockTint = [0x989e96, 0x889186, 0xa2a59c, 0x7e887d];
  const posAttr = geom.getAttribute('position') as THREE.BufferAttribute;
  const _v = new THREE.Vector3();
  const _slopeQuat = new THREE.Quaternion();
  const _yawQuat = new THREE.Quaternion();
  const _jitQuat = new THREE.Quaternion();
  const _up = new THREE.Vector3(0, 1, 0);
  for (let i = 0; i < rocks.length; i++) {
    const [rx, ry, rz, yaw, sx, sy, sz] = rocks[i];
    // Align boulder tilt with hillside normal so downhill rim never lifts above slopes
    sampleTerrainNormal(rx, rz, _b);
    _dir.lerpVectors(_up, _b, 0.72).normalize();
    _slopeQuat.setFromUnitVectors(_up, _dir);
    _yawQuat.setFromAxisAngle(_up, yaw);
    _euler.set((rng() - 0.5) * 0.12, 0, (rng() - 0.5) * 0.12);
    _jitQuat.setFromEuler(_euler);
    _quat.copy(_slopeQuat).multiply(_yawQuat).multiply(_jitQuat);
    _scale.set(sx, sy, sz);
    _pos.set(rx, ry, rz);
    _mat.compose(_pos, _quat, _scale);
    // Embed every lower-hemisphere & equator-rim vertex strictly beneath terrain
    let maxRimGap = 0;
    for (let vi = 0; vi < posAttr.count; vi++) {
      const ly = posAttr.getY(vi);
      if (ly > 0.12) continue;
      _v.set(posAttr.getX(vi), ly, posAttr.getZ(vi)).applyMatrix4(_mat);
      const gap = _v.y - sampleTerrainHeight(_v.x, _v.z);
      if (gap > maxRimGap) maxRimGap = gap;
    }
    _pos.set(rx, ry - Math.max(sy * 0.28, maxRimGap + sy * 0.14), rz);
    _mat.compose(_pos, _quat, _scale);
    inst.setMatrixAt(i, _mat);
    _col.setHex(rockTint[Math.floor(rng() * rockTint.length)]);
    inst.setColorAt(i, _col);
  }
  inst.instanceMatrix.needsUpdate = true;
  if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
  inst.computeBoundingSphere();
  deps.group.add(inst);
  return { boulderCount: rocks.length, mesh: inst };
}

// ============================================================================
// 3. COMMAND FOB VANGUARD (LZ ALPHA — 5 DC detail + 1 DC horizonShell)
// ============================================================================
function addHescoRow(
  burlapParts: THREE.BufferGeometry[],
  metalParts: THREE.BufferGeometry[],
  deps: BiomeSharedDeps,
  x0: number,
  z0: number,
  x1: number,
  z1: number,
  withRazorWire: boolean,
  baseOverrideY?: number
): void {
  const dx = x1 - x0;
  const dz = z1 - z0;
  const len = Math.hypot(dx, dz);
  const cells = Math.max(1, Math.round(len / 1.32));
  const yaw = Math.atan2(dx, dz);
  for (let i = 0; i < cells; i++) {
    const t = (i + 0.5) / cells;
    const cx = x0 + dx * t;
    const cz = z0 + dz * t;
    const gy = baseOverrideY ?? sampleTerrainHeight(cx, cz);
    // Unit-mapped 1.24x1.62x1.24 basket so v=0 (mud splash) sits strictly at the bottom & wire grid wraps cleanly!
    const basket = new THREE.BoxGeometry(1.24, 1.62, 1.24);
    const bNorm = basket.getAttribute('normal') as THREE.BufferAttribute;
    const bUv = basket.getAttribute('uv') as THREE.BufferAttribute;
    for (let vi = 0; vi < bUv.count; vi++) {
      if (Math.abs(bNorm.getY(vi)) > 0.7) {
        // Top cap samples clean sandy-olive filled soil interior (avoiding wire rim stripe)
        bUv.setXY(vi, 0.12 + bUv.getX(vi) * 0.76, 0.62 + bUv.getY(vi) * 0.30);
      }
    }
    bUv.needsUpdate = true;
    _euler.set(0, yaw, 0);
    _quat.setFromEuler(_euler);
    _pos.set(cx, gy + 0.53, cz);
    _scale.set(1, 1, 1);
    _mat.compose(_pos, _quat, _scale);
    basket.applyMatrix4(_mat);
    burlapParts.push(basket);

    // Steel welded cage perimeter horizontal ribs (bottom, mid, top) & corner hinge pins
    metalParts.push(
      worldBox(1.28, 0.045, 1.28, cx, gy + 0.04, cz, 2.0, yaw),
      worldBox(1.28, 0.045, 1.28, cx, gy + 0.68, cz, 2.0, yaw),
      worldBox(1.28, 0.055, 1.28, cx, gy + 1.28, cz, 2.0, yaw)
    );
    if (withRazorWire && i % 2 === 0) {
      const coil = new THREE.TorusGeometry(0.32, 0.024, 5, 10);
      coil.rotateY(yaw + 0.2);
      coil.translate(cx, gy + 1.60, cz);
      metalParts.push(coil);
    }
  }
  const midX = (x0 + x1) * 0.5;
  const midZ = (z0 + z1) * 0.5;
  const midY = baseOverrideY ?? sampleTerrainHeight(midX, midZ);
  deps.registerBoxCollider(
    {
      cx: midX,
      cy: midY + 0.72,
      cz: midZ,
      hx: 0.68,
      hy: 0.72,
      hz: len * 0.5,
      yaw,
      isWaistHigh: true
    },
    'barrier'
  );
}

function addATent(
  canvasParts: THREE.BufferGeometry[],
  metalParts: THREE.BufferGeometry[],
  concreteParts: THREE.BufferGeometry[],
  deps: BiomeSharedDeps,
  cx: number,
  cz: number,
  w: number,
  d: number,
  yaw: number
): void {
  const gy = sampleTerrainHeight(cx, cz);
  const wallH = 1.65;
  const ridgeH = 3.45;
  // Concrete tent skirt plinth sunk -0.8m
  concreteParts.push(transformLocal(worldBox(w + 0.4, 0.9, d + 0.4, 0, -0.38, 0, 4.0), cx, gy, cz, yaw));
  // Side canvas walls
  canvasParts.push(transformLocal(worldBox(0.14, wallH, d, -w * 0.5, wallH * 0.5, 0, 3.0), cx, gy, cz, yaw));
  canvasParts.push(transformLocal(worldBox(0.14, wallH, d, w * 0.5, wallH * 0.5, 0, 3.0), cx, gy, cz, yaw));
  // Back canvas gable wall
  canvasParts.push(transformLocal(worldBox(w, wallH, 0.14, 0, wallH * 0.5, -d * 0.5, 3.0), cx, gy, cz, yaw));
  // Upper gable back triangle approximation via stepped horizontal canvas plank
  canvasParts.push(transformLocal(worldBox(w * 0.66, (ridgeH - wallH) * 0.52, 0.14, 0, wallH + 0.45, -d * 0.5, 3.0), cx, gy, cz, yaw));
  // Open front doorway side flaps leaving wide walkable entry!
  canvasParts.push(transformLocal(worldBox(w * 0.28, wallH, 0.14, -w * 0.36, wallH * 0.5, d * 0.5, 3.0), cx, gy, cz, yaw));
  canvasParts.push(transformLocal(worldBox(w * 0.28, wallH, 0.14, w * 0.36, wallH * 0.5, d * 0.5, 3.0), cx, gy, cz, yaw));
  // Pitched canvas A-frame roof slopes
  buildGableRoofParts(canvasParts, cx, gy + wallH, cz, w, d, ridgeH - wallH, 0.25, 0.12, yaw, true);
  // Exposed ridge pole & corner poles
  metalParts.push(
    transformLocal(makeCyl(0.06, 0.06, d + 0.5, 6, 0, ridgeH, 0, Math.PI * 0.5, 0, 0), cx, gy, cz, yaw),
    transformLocal(makeCyl(0.045, 0.045, wallH, 6, -w * 0.49, wallH * 0.5, d * 0.49), cx, gy, cz, yaw),
    transformLocal(makeCyl(0.045, 0.045, wallH, 6, w * 0.49, wallH * 0.5, d * 0.49), cx, gy, cz, yaw)
  );
  // Wall colliders (leaving front doorway open so player can walk inside!)
  const cosY = Math.cos(yaw);
  const sinY = Math.sin(yaw);
  deps.registerBoxCollider({ cx: cx - cosY * w * 0.5, cy: gy + 1.2, cz: cz + sinY * w * 0.5, hx: 0.25, hy: 1.2, hz: d * 0.5, yaw }, 'building');
  deps.registerBoxCollider({ cx: cx + cosY * w * 0.5, cy: gy + 1.2, cz: cz - sinY * w * 0.5, hx: 0.25, hy: 1.2, hz: d * 0.5, yaw }, 'building');
  deps.registerBoxCollider({ cx: cx - sinY * d * 0.5, cy: gy + 1.2, cz: cz - cosY * d * 0.5, hx: w * 0.5, hy: 1.2, hz: 0.25, yaw }, 'building');
}

export interface BiomeBuildResult {
  detailGroup: THREE.Group;
  horizonShell: THREE.Group;
  drawCallsDetail: number;
  drawCallsHorizon: number;
  extraMarkings: THREE.BufferGeometry[];
  extraBeaconPositions: THREE.Vector3[];
}

export function buildCommandFobVanguard(deps: BiomeSharedDeps): BiomeBuildResult {
  const detail = new THREE.Group();
  detail.name = 'District_FOBVanguard_Detail';
  const horizon = new THREE.Group();
  horizon.name = 'District_FOBVanguard_Horizon';
  deps.group.add(detail, horizon);

  const concreteParts: THREE.BufferGeometry[] = [];
  const burlapParts: THREE.BufferGeometry[] = [];
  const canvasParts: THREE.BufferGeometry[] = [];
  const metalParts: THREE.BufferGeometry[] = [];
  const corrParts: THREE.BufferGeometry[] = [];
  const extraMarkings: THREE.BufferGeometry[] = [];
  const extraBeaconPositions: THREE.Vector3[] = [];

  const pad = THEATER_LZS[0]; // (-145, 38.0, -278)
  const py = pad.y; // 38.0
  const deckY = py + 0.35; // 38.35

  // 1. Concrete Helipad 18m x 18m + deep -14.5m cliff retaining foundation skirt + feathered sloped concrete curb aprons
  concreteParts.push(worldBox(18.0, 1.0, 18.0, pad.x, deckY - 0.5, pad.z, 4.5));
  // Cliff-edge concrete retaining wall skirt extending down -14.5m on SE/E/S rim so pad never floats!
  concreteParts.push(worldBox(19.0, 14.5, 19.0, pad.x, py - 7.35, pad.z, 5.5));
  for (let b = -6; b <= 6; b += 6) {
    concreteParts.push(
      worldBox(1.4, 14.0, 1.8, pad.x + b, py - 7.1, pad.z + 9.6, 4.0),
      worldBox(1.8, 14.0, 1.4, pad.x + 9.6, py - 7.1, pad.z + b, 4.0)
    );
  }
  // Wide feathered concrete apron ramps around West, North, and South rims + corner curb fills (dips -0.45m into ridge!)
  concreteParts.push(
    makeSlopedSlabX(pad.x - 13.0, py - 0.35, pad.x - 8.95, deckY, pad.z, 19.6, 0.45),
    makeSlopedSlabZ(pad.z - 13.0, py - 0.35, pad.z - 8.95, deckY, pad.x, 19.6, 0.45),
    makeSlopedSlabZ(pad.z + 8.95, deckY, pad.z + 13.0, py - 0.35, pad.x, 19.6, 0.45),
    // Flared bevel curb shoulders along exposed W/N/S corner seams tucked flush into slope (zero sharp protruding corner!)
    worldBox(3.4, 0.48, 3.4, pad.x - 10.2, py - 0.30, pad.z - 10.2, 3.5, Math.PI * 0.25, 0.16, -0.16),
    worldBox(3.4, 0.48, 3.4, pad.x - 10.2, py - 0.30, pad.z + 10.2, 3.5, -Math.PI * 0.25, -0.16, -0.16),
    worldBox(3.2, 0.48, 3.2, pad.x + 9.2, py - 0.32, pad.z - 10.2, 3.5, -Math.PI * 0.25, 0.18, 0.18),
    worldBox(3.2, 0.48, 3.2, pad.x + 9.2, py - 0.32, pad.z + 10.2, 3.5, Math.PI * 0.25, -0.18, 0.18)
  );
  // Angular fractured granite riprap embankment rocks tucked strictly along outer cliff drop-off skirts (+0 DC!)
  // Cleared >= 5.0m from playerSpawn (-158, 38, -284) and completely off the walkable helipad apron & W/N/S ramps.
  const ripRng = makeRng(0x1f7e8c23);
  const ripSides: Array<[number, number, number, number, number]> = [
    [pad.x + 11.2, pad.z - 11.2, 0, 1, 8],  // East cliff drop-off skirt base
    [pad.x - 1.5, pad.z - 14.0, 1, 0, 5],   // North-East outer embankment (clear of North ramp & spawn!)
    [pad.x - 1.5, pad.z + 14.0, 1, 0, 5]    // South-East outer embankment (clear of South ramp & spawn!)
  ];
  let ripIdx = 0;
  for (const [bx0, bz0, dxS, dzS, count] of ripSides) {
    for (let ri = 0; ri < count; ri++) {
      const rx = bx0 + dxS * (ri * 3.1 + (ripRng() - 0.5) * 0.8) + (ripRng() - 0.5) * 0.6;
      const rz = bz0 + dzS * (ri * 3.1 + (ripRng() - 0.5) * 0.8) + (ripRng() - 0.5) * 0.6;
      if (Math.hypot(rx - -158.0, rz - -284.0) < 5.0) continue;
      if (Math.abs(rx - pad.x) < 10.6 && Math.abs(rz - pad.z) < 13.4) continue;
      const ry = sampleTerrainHeight(rx, rz);
      const rRad = 0.68 + ripRng() * 0.62;
      const rawRock = new THREE.IcosahedronGeometry(rRad, 2);
      rawRock.deleteAttribute('normal');
      rawRock.deleteAttribute('uv');
      const rock = mergeVertices(rawRock, 1e-4);
      rawRock.dispose();
      displaceAngularGranite(rock, 31 + ripIdx++);
      rock.scale(1.18 + ripRng() * 0.42, 0.56 + ripRng() * 0.28, 0.92 + ripRng() * 0.42);
      rock.rotateY(ripRng() * Math.PI);
      rock.computeVertexNormals();
      applyBoxProjectedRockUVs(rock, 2.0);
      rock.translate(rx, Math.min(py - 0.18, ry) - rRad * 0.08, rz);
      concreteParts.push(rock);
    }
  }
  deps.walkableNavParts.push(worldBox(20.0, 0.25, 20.0, pad.x, deckY - 0.1, pad.z, 4.0));

  // Helipad yellow 'H', safety ring box & small steel-caged amber runway-edge lights (merged into 0-DC arrays!)
  const hy = deckY + 0.025;
  extraMarkings.push(
    worldBox(1.1, 0.018, 8.4, pad.x - 2.9, hy, pad.z, 1),
    worldBox(1.1, 0.018, 8.4, pad.x + 2.9, hy, pad.z, 1),
    worldBox(5.8, 0.018, 1.1, pad.x, hy, pad.z, 1),
    worldBox(15.6, 0.018, 0.42, pad.x, hy, pad.z - 7.8, 1),
    worldBox(15.6, 0.018, 0.42, pad.x, hy, pad.z + 7.8, 1),
    worldBox(0.42, 0.018, 15.6, pad.x - 7.8, hy, pad.z, 1),
    worldBox(0.42, 0.018, 15.6, pad.x + 7.8, hy, pad.z, 1)
  );
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const bx = pad.x + sx * 8.4;
      const bz = pad.z + sz * 8.4;
      // Bolted low concrete pad + steel base collar + 4-rib protective wire cage (~0.18m radius)
      concreteParts.push(worldBox(0.48, 0.08, 0.48, bx, deckY + 0.04, bz, 1.5));
      metalParts.push(
        makeCyl(0.16, 0.18, 0.09, 10, bx, deckY + 0.12, bz),
        makeCyl(0.16, 0.16, 0.025, 10, bx, deckY + 0.31, bz)
      );
      for (let ri = 0; ri < 4; ri++) {
        const ra = ri * (Math.PI * 0.5) + Math.PI * 0.25;
        metalParts.push(
          makeCyl(0.016, 0.016, 0.21, 5, bx + Math.cos(ra) * 0.155, deckY + 0.21, bz + Math.sin(ra) * 0.155)
        );
      }
      extraBeaconPositions.push(new THREE.Vector3(bx, deckY + 0.22, bz));
    }
  }

  // Helipad steel safety railing & grating overhang around East cliff drop edge (open on W/N/S ramps)
  for (const rz of [-8.8, 8.8]) {
    metalParts.push(
      worldBox(0.14, 0.95, 0.14, pad.x + 8.8, deckY + 0.47, pad.z + rz, 1),
      worldBox(4.8, 0.08, 0.08, pad.x + 6.4, deckY + 0.95, pad.z + rz, 1)
    );
  }
  metalParts.push(
    worldBox(0.08, 0.08, 17.6, pad.x + 8.95, deckY + 0.95, pad.z, 1),
    worldBox(0.08, 0.08, 17.6, pad.x + 8.95, deckY + 0.50, pad.z, 1),
    worldBox(1.2, 0.08, 18.2, pad.x + 9.45, deckY - 0.06, pad.z, 2)
  );
  for (let rz = -8.5; rz <= 8.51; rz += 2.83) {
    metalParts.push(worldBox(0.10, 1.0, 0.10, pad.x + 8.95, deckY + 0.48, pad.z + rz, 1));
  }
  deps.registerBoxCollider({ cx: pad.x + 9.0, cy: deckY + 0.55, cz: pad.z, hx: 0.25, hy: 0.65, hz: 9.0, isWaistHigh: true }, 'barrier');

  // 2. Hesco Bastion & Sandbag Perimeter (open W road entrance & clear spawn -> UH-60 SE sightline!)
  addHescoRow(burlapParts, metalParts, deps, -178, -296, -158, -306, true, py);
  addHescoRow(burlapParts, metalParts, deps, -156, -306, -128, -302, true, py);
  addHescoRow(burlapParts, metalParts, deps, -179, -294, -179, -276, true, py);
  addHescoRow(burlapParts, metalParts, deps, -172, -262, -158, -256, true, py);
  addHescoRow(burlapParts, metalParts, deps, -154, -258, -138, -261, false, py); // low cliff overlook sandbags

  // Low stacked sandbag bunker flanking West edge of helipad
  for (let row = 0; row < 2; row++) {
    burlapParts.push(
      worldBox(3.4, 0.34, 0.85, -156.5, py + 0.17 + row * 0.32, -270.0, 1.2, 0.18),
      worldBox(3.2, 0.34, 0.85, -137.5, py + 0.17 + row * 0.32, -288.0, 1.2, -0.34)
    );
  }

  // 3. Two Olive-Drab A-Frame Command Tents + Camo Netting Canopy
  addATent(canvasParts, metalParts, concreteParts, deps, -170.5, -283.5, 6.2, 9.6, 0.16);
  addATent(canvasParts, metalParts, concreteParts, deps, -150.5, -298.5, 5.6, 8.4, 1.38);
  // Camo netting canopy over sandbag tactical post (SW flank, clear of SE city view!)
  const camX = -163.5;
  const camZ = -265.0;
  const camY = sampleTerrainHeight(camX, camZ);
  canvasParts.push(worldBox(6.8, 0.10, 5.2, camX, camY + 2.85, camZ, 2.2, 0.22));
  for (const sx of [-3.1, 3.1]) {
    for (const sz of [-2.3, 2.3]) {
      metalParts.push(makeCyl(0.055, 0.065, 3.2, 6, camX + sx, camY + 1.4, camZ + sz));
    }
  }

  // 4. Elevated Steel Lattice Guard Tower (-131, 38.0, -295) (~11.5m tall!)
  const tx = -131.0;
  const tz = -295.0;
  const ty = sampleTerrainHeight(tx, tz);
  concreteParts.push(worldBox(5.2, 1.4, 5.2, tx, ty - 0.55, tz, 3.5));
  const botOff = 1.9;
  const topOff = 1.45;
  const cabY = ty + 8.1;
  const corners: Array<[number, number]> = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
  for (let i = 0; i < 4; i++) {
    const [sx, sz] = corners[i];
    const [nx, nz] = corners[(i + 1) % 4];
    // Corner main steel leg
    metalParts.push(makeStrutBetween(tx + sx * botOff, ty - 0.4, tz + sz * botOff, tx + sx * topOff, cabY, tz + sz * topOff, 0.12, 6));
    // 3 tiers of horizontal girts + diagonal X-bracing
    for (let tier = 0; tier < 3; tier++) {
      const f0 = tier / 3;
      const f1 = (tier + 1) / 3;
      const y0 = ty + f0 * 8.1;
      const y1 = ty + f1 * 8.1;
      const o0 = botOff + (topOff - botOff) * f0;
      const o1 = botOff + (topOff - botOff) * f1;
      metalParts.push(
        makeStrutBetween(tx + sx * o1, y1, tz + sz * o1, tx + nx * o1, y1, tz + nz * o1, 0.065, 5),
        makeStrutBetween(tx + sx * o0, y0, tz + sz * o0, tx + nx * o1, y1, tz + nz * o1, 0.045, 5),
        makeStrutBetween(tx + nx * o0, y0, tz + nz * o0, tx + sx * o1, y1, tz + sz * o1, 0.045, 5)
      );
    }
    // Cab corner window struts
    metalParts.push(makeCyl(0.08, 0.08, 2.5, 6, tx + sx * 1.75, cabY + 1.25, tz + sz * 1.75));
  }
  // Tower observation deck, waist-high cab paneling & pitched corrugated roof
  burlapParts.push(worldBox(3.75, 0.18, 3.75, tx, cabY, tz, 2.0));
  metalParts.push(
    worldBox(3.9, 1.05, 0.12, tx, cabY + 0.55, tz + 1.85, 2.0),
    worldBox(3.9, 1.05, 0.12, tx, cabY + 0.55, tz - 1.85, 2.0),
    worldBox(0.12, 1.05, 3.9, tx - 1.85, cabY + 0.55, tz, 2.0),
    worldBox(0.12, 1.05, 3.9, tx + 1.85, cabY + 0.55, tz, 2.0),
    // Ladder rails
    makeStrutBetween(tx - 0.3, ty, tz + 2.05, tx - 0.3, cabY, tz + 1.65, 0.04, 5),
    makeStrutBetween(tx + 0.3, ty, tz + 2.05, tx + 0.3, cabY, tz + 1.65, 0.04, 5)
  );
  for (let r = 0.5; r < 7.8; r += 0.55) {
    const f = r / 8.1;
    metalParts.push(worldBox(0.62, 0.04, 0.04, tx, ty + r, tz + 2.05 - 0.4 * f, 1.0));
  }
  buildGableRoofParts(corrParts, tx, cabY + 2.45, tz, 4.1, 4.1, 0.85, 0.55, 0.12, 0.0, false);
  deps.registerBoxCollider({ cx: tx, cy: ty + 4.0, cz: tz, hx: 1.9, hy: 4.0, hz: 1.9 }, 'building');

  // 5. Steel Comms/Radar Mast + Twin Microwave Dishes + Comms Container + Geodesic Radome
  const mx = -158.0;
  const mz = -302.5;
  const my = sampleTerrainHeight(mx, mz);
  concreteParts.push(worldBox(3.0, 1.2, 3.0, mx, my - 0.5, mz, 3.0));
  const mastH = 14.5;
  const triAngles = [0, (Math.PI * 2) / 3, (Math.PI * 4) / 3];
  for (let i = 0; i < 3; i++) {
    const a0 = triAngles[i];
    const a1 = triAngles[(i + 1) % 3];
    metalParts.push(makeStrutBetween(mx + Math.cos(a0) * 0.9, my, mz + Math.sin(a0) * 0.9, mx + Math.cos(a0) * 0.28, my + mastH, mz + Math.sin(a0) * 0.28, 0.065, 5));
    for (let t = 0; t < 4; t++) {
      const f0 = t / 4;
      const f1 = (t + 1) / 4;
      const r0 = 0.9 + (0.28 - 0.9) * f0;
      const r1 = 0.9 + (0.28 - 0.9) * f1;
      metalParts.push(
        makeStrutBetween(mx + Math.cos(a0) * r1, my + mastH * f1, mz + Math.sin(a0) * r1, mx + Math.cos(a1) * r1, my + mastH * f1, mz + Math.sin(a1) * r1, 0.035, 4),
        makeStrutBetween(mx + Math.cos(a0) * r0, my + mastH * f0, mz + Math.sin(a0) * r0, mx + Math.cos(a1) * r1, my + mastH * f1, mz + Math.sin(a1) * r1, 0.025, 4)
      );
    }
  }
  // Microwave dishes facing SE toward New Meridian
  metalParts.push(
    makeCyl(0.85, 0.85, 0.22, 12, mx + 0.55, my + 10.6, mz + 0.55, Math.PI * 0.45, 0.78, 0),
    makeCyl(0.58, 0.58, 0.18, 10, mx - 0.42, my + 12.2, mz + 0.48, Math.PI * 0.45, 0.55, 0),
    makeCyl(0.03, 0.04, 3.2, 5, mx, my + mastH + 1.5, mz)
  );
  // Comms Container Shack (-162, -296)
  const shY = sampleTerrainHeight(-162, -296);
  concreteParts.push(worldBox(6.4, 1.0, 3.0, -162, shY - 0.45, -296, 3.5));
  corrParts.push(worldBox(6.0, 2.6, 2.6, -162, shY + 1.35, -296, 2.8, 0.1));
  deps.registerBoxCollider({ cx: -162, cy: shY + 1.35, cz: -296, hx: 3.0, hy: 1.35, hz: 1.3, yaw: 0.1 }, 'building');
  // White/grey geodesic radome dome (-167, -299)
  const rdY = sampleTerrainHeight(-167, -299);
  concreteParts.push(worldBox(3.4, 1.2, 3.4, -167, rdY - 0.3, -299, 3.0));
  const dome = new THREE.IcosahedronGeometry(1.55, 1);
  dome.translate(-167, rdY + 1.4, -299);
  concreteParts.push(dome);
  deps.registerBoxCollider({ cx: -167, cy: rdY + 1.2, cz: -299, hx: 1.55, hy: 1.2, hz: 1.55 }, 'building');

  // Fold tower roof & comms container corrugated steel into metalParts so FOB Vanguard renders in 4 detail DC (was 5)
  metalParts.push(...corrParts);
  corrParts.length = 0;

  // Assemble exact 4 DC detail meshes
  const cMesh = new THREE.Mesh(deps.trackGeom(mergeBiomeParts(concreteParts)), deps.concreteMat);
  cMesh.castShadow = true;
  cMesh.receiveShadow = true;
  const bMesh = new THREE.Mesh(deps.trackGeom(mergeBiomeParts(burlapParts)), deps.burlapMat);
  bMesh.castShadow = true;
  bMesh.receiveShadow = true;
  const tMesh = new THREE.Mesh(deps.trackGeom(mergeBiomeParts(canvasParts)), deps.oliveCanvasMat);
  tMesh.castShadow = true;
  tMesh.receiveShadow = true;
  const mMesh = new THREE.Mesh(deps.trackGeom(mergeBiomeParts(metalParts)), deps.metalMat);
  mMesh.castShadow = true;
  mMesh.receiveShadow = true;
  detail.add(cMesh, bMesh, tMesh, mMesh);

  // Horizon Shell (1 DC silhouette: ridge pad cliff + guard tower + comms mast + tent silhouettes)
  const hzMesh = new THREE.Mesh(
    deps.trackGeom(
      mergeBiomeParts([
        worldBox(19.0, 14.5, 19.0, pad.x, py - 7.0, pad.z, 8.0),
        worldBox(3.8, 11.2, 3.8, tx, ty + 5.6, tz, 6.0),
        worldBox(1.4, 15.0, 1.4, mx, my + 7.5, mz, 6.0),
        worldBox(6.2, 3.2, 9.6, -170.5, py + 1.6, -283.5, 6.0, 0.16),
        worldBox(5.6, 3.0, 8.4, -150.5, py + 1.5, -298.5, 6.0, 1.38)
      ])
    ),
    deps.horizonMat
  );
  hzMesh.name = 'FOBVanguard_HorizonShell';
  horizon.add(hzMesh);

  deps.minimapFeatures.push(
    { type: 'circle', x: pad.x, z: pad.z, radius: 10.5, fill: 'rgba(250, 204, 21, 0.18)', stroke: 'rgba(250, 204, 21, 0.88)', lineWidth: 2, label: 'LZ ALPHA', labelColor: '#facc15' },
    { type: 'rect', x: -170.5, z: -283.5, w: 6.2, h: 9.6, fill: 'rgba(72, 90, 68, 0.65)', stroke: 'rgba(138, 160, 128, 0.5)', lineWidth: 1 }
  );

  return { detailGroup: detail, horizonShell: horizon, drawCallsDetail: 4, drawCallsHorizon: 1, extraMarkings, extraBeaconPositions };
}

// ============================================================================
// 4. NORTHERN TIMBER & LOGGING CAMP (LZ ECHO — 5 DC detail + 1 DC horizonShell)
// ============================================================================
function addLogPile(
  barkParts: THREE.BufferGeometry[],
  concreteParts: THREE.BufferGeometry[],
  deps: BiomeSharedDeps,
  cx: number,
  cz: number,
  yaw: number,
  baseCount: number,
  logLen: number
): void {
  const gy = sampleTerrainHeight(cx, cz);
  const r = 0.29;
  const rows = Math.min(4, baseCount);
  concreteParts.push(transformLocal(worldBox(baseCount * 0.64 + 0.6, 1.2, logLen - 1.0, 0, -0.5, 0, 3.0), cx, gy, cz, yaw));
  for (let row = 0; row < rows; row++) {
    const cnt = baseCount - row;
    const y = gy + r + row * (r * 1.72);
    for (let i = 0; i < cnt; i++) {
      const lx = (i - (cnt - 1) * 0.5) * (r * 2.04);
      const lenJit = logLen * (0.94 + ((i * 37 + row * 19) % 11) * 0.012);
      barkParts.push(transformLocal(makeCyl(r * 0.94, r, lenJit, 7, lx, y, 0, Math.PI * 0.5, 0, 0), cx, 0, cz, yaw));
    }
  }
  deps.registerBoxCollider(
    {
      cx,
      cy: gy + rows * 0.27,
      cz,
      hx: baseCount * r * 1.02,
      hy: rows * 0.27,
      hz: logLen * 0.5,
      yaw,
      isWaistHigh: rows <= 3
    },
    'barrier'
  );
}

export function buildNorthernTimberCamp(deps: BiomeSharedDeps): BiomeBuildResult {
  const detail = new THREE.Group();
  detail.name = 'District_TimberCamp_Detail';
  const horizon = new THREE.Group();
  horizon.name = 'District_TimberCamp_Horizon';
  deps.group.add(detail, horizon);

  const woodParts: THREE.BufferGeometry[] = [];
  const barkParts: THREE.BufferGeometry[] = [];
  const corrParts: THREE.BufferGeometry[] = [];
  const rustParts: THREE.BufferGeometry[] = [];
  const concreteParts: THREE.BufferGeometry[] = [];

  // 1. Open-Sided Post-and-Beam Timber Sawmill Shed (184, 18.0, -264)
  const smX = 184.0;
  const smZ = -264.0;
  const smYaw = 0.18;
  const smW = 9.4;
  const smD = 16.0;
  const eaveH = 4.4;
  // Sample max terrain height across entire shed footprint & lift slab cleanly +0.18m (zero z-fight speckles!)
  let smMaxY = sampleTerrainHeight(smX, smZ);
  for (const cxOff of [-smW * 0.5, smW * 0.5]) {
    for (const czOff of [-smD * 0.5, 0, smD * 0.5]) {
      const wx = smX + cxOff * Math.cos(smYaw) + czOff * Math.sin(smYaw);
      const wz = smZ - cxOff * Math.sin(smYaw) + czOff * Math.cos(smYaw);
      smMaxY = Math.max(smMaxY, sampleTerrainHeight(wx, wz));
    }
  }
  const smY = smMaxY + 0.18;
  concreteParts.push(transformLocal(worldBox(smW + 0.8, 3.2, smD + 0.8, 0, -1.6, 0, 4.5), smX, smY, smZ, smYaw));
  for (const sx of [-smW * 0.48, smW * 0.48]) {
    for (let zi = -smD * 0.46; zi <= smD * 0.46 + 0.01; zi += smD * 0.23) {
      // Heavy oak post
      woodParts.push(transformLocal(worldBox(0.36, eaveH, 0.36, sx, eaveH * 0.5, zi, 3.0), smX, smY, smZ, smYaw));
      // Concrete footing cap
      concreteParts.push(transformLocal(worldBox(0.68, 0.55, 0.68, sx, 0.24, zi, 2.5), smX, smY, smZ, smYaw));
      // Diagonal knee brace
      woodParts.push(
        transformLocal(
          makeStrutBetween(sx, eaveH - 1.15, zi, sx + (sx > 0 ? -1.05 : 1.05), eaveH - 0.1, zi, 0.11, 4),
          smX,
          smY,
          smZ,
          smYaw
        )
      );
    }
    // Top longitudinal eave plate beam
    woodParts.push(transformLocal(worldBox(0.36, 0.38, smD + 0.8, sx, eaveH, 0, 4.0), smX, smY, smZ, smYaw));
  }
  // King-post roof trusses + gable end plank walls with dark loft window opening
  for (const zi of [-smD * 0.46, 0, smD * 0.46]) {
    woodParts.push(
      transformLocal(worldBox(smW, 0.32, 0.28, 0, eaveH, zi, 4.0), smX, smY, smZ, smYaw),
      transformLocal(worldBox(0.26, 2.6, 0.26, 0, eaveH + 1.3, zi, 3.0), smX, smY, smZ, smYaw)
    );
  }
  // Gable end plank siding (leaving central loft window hole on front/back!)
  for (const sz of [-smD * 0.48, smD * 0.48]) {
    woodParts.push(
      transformLocal(worldBox(smW * 0.32, 1.8, 0.2, -smW * 0.28, eaveH + 0.9, sz, 3.0), smX, smY, smZ, smYaw),
      transformLocal(worldBox(smW * 0.32, 1.8, 0.2, smW * 0.28, eaveH + 0.9, sz, 3.0), smX, smY, smZ, smYaw),
      transformLocal(worldBox(smW * 0.28, 0.65, 0.2, 0, eaveH + 2.25, sz, 3.0), smX, smY, smZ, smYaw)
    );
  }
  // Back half plank wall (keeps West & Front bays open!)
  woodParts.push(transformLocal(worldBox(0.22, eaveH, smD * 0.52, -smW * 0.49, eaveH * 0.5, -smD * 0.22, 3.5), smX, smY, smZ, smYaw));
  // Sawmill interior saw deck bench, stacked lumber planks & circular blade wheel
  woodParts.push(
    transformLocal(worldBox(2.2, 0.92, 6.8, -0.5, 0.46, 0.5, 2.5), smX, smY, smZ, smYaw),
    transformLocal(worldBox(1.8, 0.65, 4.2, 2.4, 0.32, -2.2, 2.5), smX, smY, smZ, smYaw)
  );
  rustParts.push(
    transformLocal(makeCyl(0.75, 0.75, 0.08, 14, -0.5, 1.38, 0.5, 0, 0, Math.PI * 0.5), smX, smY, smZ, smYaw),
    transformLocal(worldBox(0.42, 1.15, 0.65, -0.5, 1.45, 0.5, 2.0), smX, smY, smZ, smYaw),
    transformLocal(worldBox(0.18, 0.14, 7.6, -1.6, 0.95, 0.5, 3.0), smX, smY, smZ, smYaw)
  );
  buildGableRoofParts(corrParts, smX, smY + eaveH, smZ, smW, smD, 2.75, 0.75, 0.14, smYaw, true, woodParts);
  // Colliders for saw deck + back plank wall (walkable right through shed!)
  deps.registerBoxCollider({ cx: smX, cy: smY + 0.55, cz: smZ, hx: 1.2, hy: 0.55, hz: 3.4, yaw: smYaw, isWaistHigh: true }, 'barrier');
  deps.registerBoxCollider({ cx: smX - Math.cos(smYaw) * smW * 0.49, cy: smY + 2.2, cz: smZ + Math.sin(smYaw) * smW * 0.49, hx: 0.25, hy: 2.2, hz: smD * 0.26, yaw: smYaw }, 'building');

  // 2. Rustic Weathered Logging Cabin (207, 18.0, -271)
  const cbX = 207.0;
  const cbZ = -271.0;
  const cbYaw = -0.22;
  let cbMaxY = sampleTerrainHeight(cbX, cbZ);
  for (const cxOff of [-4.2, 4.2]) {
    for (const czOff of [-3.2, 4.5]) {
      cbMaxY = Math.max(cbMaxY, sampleTerrainHeight(cbX + cxOff, cbZ + czOff));
    }
  }
  const cbY = cbMaxY + 0.18;
  concreteParts.push(transformLocal(worldBox(8.6, 3.2, 6.8, 0, -1.6, 0, 4.5), cbX, cbY, cbZ, cbYaw));
  woodParts.push(
    transformLocal(worldBox(8.2, 3.2, 0.26, 0, 1.6, -2.9, 3.5), cbX, cbY, cbZ, cbYaw),
    transformLocal(worldBox(0.26, 3.2, 6.0, -4.0, 1.6, 0, 3.5), cbX, cbY, cbZ, cbYaw),
    transformLocal(worldBox(0.26, 3.2, 6.0, 4.0, 1.6, 0, 3.5), cbX, cbY, cbZ, cbYaw),
    transformLocal(worldBox(2.9, 3.2, 0.26, -2.6, 1.6, 2.9, 3.5), cbX, cbY, cbZ, cbYaw),
    transformLocal(worldBox(2.9, 3.2, 0.26, 2.6, 1.6, 2.9, 3.5), cbX, cbY, cbZ, cbYaw),
    transformLocal(worldBox(8.2, 0.22, 2.0, 0, 0.14, 3.9, 3.0), cbX, cbY, cbZ, cbYaw),
    transformLocal(worldBox(0.22, 3.0, 0.22, -3.7, 1.6, 4.6, 2.5), cbX, cbY, cbZ, cbYaw),
    transformLocal(worldBox(0.22, 3.0, 0.22, 3.7, 1.6, 4.6, 2.5), cbX, cbY, cbZ, cbYaw)
  );
  buildGableRoofParts(corrParts, cbX, cbY + 3.2, cbZ, 8.6, 7.6, 2.0, 0.55, 0.14, cbYaw, false, woodParts);
  deps.registerBoxCollider({ cx: cbX + 2.9 * Math.sin(cbYaw), cy: cbY + 1.6, cz: cbZ - 2.9 * Math.cos(cbYaw), hx: 4.1, hy: 1.6, hz: 0.3, yaw: cbYaw }, 'building');
  deps.registerBoxCollider({ cx: cbX - 4.0 * Math.cos(cbYaw), cy: cbY + 1.6, cz: cbZ + 4.0 * Math.sin(cbYaw), hx: 0.3, hy: 1.6, hz: 3.0, yaw: cbYaw }, 'building');
  deps.registerBoxCollider({ cx: cbX + 4.0 * Math.cos(cbYaw), cy: cbY + 1.6, cz: cbZ - 4.0 * Math.sin(cbYaw), hx: 0.3, hy: 1.6, hz: 3.0, yaw: cbYaw }, 'building');

  // 3. Stacked Mossy Pine Log Piles
  addLogPile(barkParts, concreteParts, deps, 199.5, -249.5, 1.32, 6, 6.2);
  addLogPile(barkParts, concreteParts, deps, 173.5, -252.5, 0.28, 5, 5.8);
  addLogPile(barkParts, concreteParts, deps, 204.5, -241.0, 1.52, 5, 5.6);
  addLogPile(barkParts, concreteParts, deps, 176.0, -277.0, -0.35, 4, 5.2);

  // 4. Rusted Chain-Link Perimeter Fence Posts & Rails (open on West & South road entries!)
  const fenceSpans: Array<[number, number, number, number]> = [
    [166, -244, 166, -274],
    [168, -276, 196, -280],
    [214, -276, 214, -248]
  ];
  for (const [fx0, fz0, fx1, fz1] of fenceSpans) {
    const fLen = Math.hypot(fx1 - fx0, fz1 - fz0);
    const fYaw = Math.atan2(fx1 - fx0, fz1 - fz0);
    const midX = (fx0 + fx1) * 0.5;
    const midZ = (fz0 + fz1) * 0.5;
    const midY = sampleTerrainHeight(midX, midZ);
    const posts = Math.max(2, Math.round(fLen / 4.0));
    for (let pi = 0; pi <= posts; pi++) {
      const t = pi / posts;
      const px = fx0 + (fx1 - fx0) * t;
      const pz = fz0 + (fz1 - fz0) * t;
      const py = sampleTerrainHeight(px, pz);
      rustParts.push(
        makeCyl(0.055, 0.06, 2.8, 5, px, py + 1.2, pz),
        makeStrutBetween(px, py + 2.6, pz, px + Math.cos(fYaw) * 0.45, py + 3.05, pz - Math.sin(fYaw) * 0.45, 0.03, 4)
      );
    }
    rustParts.push(
      worldBox(0.06, 0.06, fLen, midX, midY + 2.55, midZ, 4.0, fYaw),
      worldBox(0.06, 0.06, fLen, midX, midY + 1.3, midZ, 4.0, fYaw),
      worldBox(0.06, 0.06, fLen, midX, midY + 0.3, midZ, 4.0, fYaw)
    );
    deps.registerBoxCollider({ cx: midX, cy: midY + 1.2, cz: midZ, hx: 0.25, hy: 1.2, hz: fLen * 0.5, yaw: fYaw }, 'barrier');
  }

  // 5. Timber Camp Grounded Clutter (matching biome_logging_camp_ref: pallets, dirt-track tire ruts, sawdust piles, puddles!)
  // 5a. Multi-slat 3D Wooden Pallets (+0 DC — merged into deps.woodMat!)
  const addWoodenPallet = (px: number, pz: number, yaw: number, liftY = 0, tiltX = 0, tiltZ = 0) => {
    const gy = liftY > 0 ? liftY : sampleTerrainHeight(px, pz);
    const localParts: THREE.BufferGeometry[] = [];
    // 3 bottom stringer runners (along Z = 1.02m)
    for (const sx of [-0.52, 0, 0.52]) {
      localParts.push(worldBox(0.10, 0.032, 1.02, sx, 0.016, 0, 1.5));
    }
    // 9 corner/center spacer blocks
    for (const sx of [-0.52, 0, 0.52]) {
      for (const sz of [-0.44, 0, 0.44]) {
        localParts.push(worldBox(0.10, 0.078, 0.11, sx, 0.071, sz, 1.2));
      }
    }
    // 6 spaced top deck slats (along X = 1.22m)
    for (let si = 0; si < 6; si++) {
      const sz = -0.44 + si * 0.176;
      localParts.push(worldBox(1.22, 0.026, 0.125, 0, 0.123, sz, 1.5));
    }
    _euler.set(tiltX, yaw, tiltZ);
    _quat.setFromEuler(_euler);
    _pos.set(px, gy, pz);
    _scale.set(1, 1, 1);
    _mat.compose(_pos, _quat, _scale);
    for (let pi = 0; pi < localParts.length; pi++) {
      localParts[pi].applyMatrix4(_mat);
      woodParts.push(localParts[pi]);
    }
  };
  // Foreground pallet stack left of sawmill apron + leaning pallet against post + cabin porch pallets
  addWoodenPallet(179.4, -252.8, 0.42);
  addWoodenPallet(179.5, -252.7, 0.65, sampleTerrainHeight(179.4, -252.8) + 0.136);
  addWoodenPallet(177.20, -254.25, -0.35);
  const p3x = 190.75;
  const p3z = -261.35;
  const p3BaseY = sampleTerrainHeight(p3x, p3z);
  addWoodenPallet(p3x, p3z, 0.18);
  addWoodenPallet(190.85, -261.45, 0.06, p3BaseY + 0.136);
  addWoodenPallet(190.72, -261.28, -0.14, p3BaseY + 0.272);
  addWoodenPallet(193.6, -259.6, 1.18);
  addWoodenPallet(180.6, -258.5, 0.24, smY + 0.01);
  addWoodenPallet(203.2, -267.4, -0.25);
  addWoodenPallet(203.3, -267.5, -0.05, sampleTerrainHeight(203.2, -267.4) + 0.136);
  // Leaning pallet grounded on dirt, clearing slab lip & footing cap, resting flush against front-west oak post face
  const fwLocalX = -4.950;
  const fwLocalZ = smD * 0.46;
  const fwPostX = smX + fwLocalX * Math.cos(smYaw) + fwLocalZ * Math.sin(smYaw);
  const fwPostZ = smZ - fwLocalX * Math.sin(smYaw) + fwLocalZ * Math.cos(smYaw);
  const fwGroundY = sampleTerrainHeight(fwPostX, fwPostZ);
  addWoodenPallet(fwPostX, fwPostZ, smYaw, fwGroundY + 0.556, 0.0, 1.16);

  // Exact 5 DC core structure detail meshes
  const wMesh = new THREE.Mesh(deps.trackGeom(mergeBiomeParts(woodParts)), deps.woodMat);
  wMesh.castShadow = true;
  wMesh.receiveShadow = true;
  const kMesh = new THREE.Mesh(deps.trackGeom(mergeBiomeParts(barkParts)), deps.pineBarkMat);
  kMesh.castShadow = true;
  kMesh.receiveShadow = true;
  const rMesh = new THREE.Mesh(deps.trackGeom(mergeBiomeParts(corrParts)), deps.corrugatedMat);
  rMesh.castShadow = true;
  rMesh.receiveShadow = true;
  const sMesh = new THREE.Mesh(deps.trackGeom(mergeBiomeParts(rustParts)), deps.rustMat);
  sMesh.castShadow = true;
  sMesh.receiveShadow = true;
  const cMesh = new THREE.Mesh(deps.trackGeom(mergeBiomeParts(concreteParts)), deps.concreteMat);
  cMesh.castShadow = true;
  cMesh.receiveShadow = true;
  detail.add(wMesh, kMesh, rMesh, sMesh, cMesh);

  // 5b. Muddy Dirt-Track / Tire-Rut Ground Strips (conformal +0.032m, polygonOffset, soft feathered CanvasTexture, zero discard!)
  const createDirtTrackTexture = (): THREE.CanvasTexture => {
    const W = 128;
    const H = 128;
    const c = document.createElement('canvas');
    c.width = W;
    c.height = H;
    const ctx = c.getContext('2d')!;
    const img = ctx.createImageData(W, H);
    const d = img.data;
    for (let y = 0; y < H; y++) {
      const v = y / H;
      for (let x = 0; x < W; x++) {
        const u = x / W; // 0..1 across track width
        const edgeFade = Math.max(0, Math.min(1, Math.sin(u * Math.PI) * 1.45));
        const rutL = Math.exp(-Math.pow((u - 0.28) / 0.11, 2));
        const rutR = Math.exp(-Math.pow((u - 0.72) / 0.11, 2));
        const rut = Math.max(rutL, rutR);
        const tread = 0.88 + 0.12 * Math.sin(v * Math.PI * 26.0 + rut * 1.6);
        const grit = 0.92 + 0.08 * Math.sin(u * Math.PI * 14.0 + v * Math.PI * 18.0) * Math.cos(u * Math.PI * 10.0 - v * Math.PI * 12.0);
        // Dark damp mud inside tire ruts (#29221a), warmer sandy gravel crown (#574837)
        const rC = (84 * (1 - rut) + 38 * rut) * tread * grit;
        const gC = (70 * (1 - rut) + 32 * rut) * tread * grit;
        const bC = (54 * (1 - rut) + 25 * rut) * tread * grit;
        const alpha = Math.min(1, edgeFade * (0.48 + 0.44 * rut));
        const idx = (y * W + x) * 4;
        d[idx] = Math.round(rC);
        d[idx + 1] = Math.round(gC);
        d[idx + 2] = Math.round(bC);
        d[idx + 3] = Math.round(alpha * 255);
      }
    }
    ctx.putImageData(img, 0, 0);
    const tex = deps.trackTex(new THREE.CanvasTexture(c));
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.anisotropy = Math.max(1, deps.maxAnisotropy);
    tex.needsUpdate = true;
    return tex;
  };
  const buildConformalDirtTrack = (pts: Array<[number, number]>, halfW: number): THREE.BufferGeometry => {
    const posArr: number[] = [];
    const uvArr: number[] = [];
    const idxArr: number[] = [];
    let vDist = 0;
    const stepsPerSeg = 6;
    const samples: Array<[number, number, number]> = [];
    for (let i = 0; i < pts.length - 1; i++) {
      const p0 = pts[Math.max(0, i - 1)];
      const p1 = pts[i];
      const p2 = pts[i + 1];
      const p3 = pts[Math.min(pts.length - 1, i + 2)];
      for (let s = 0; s < stepsPerSeg; s++) {
        const t = s / stepsPerSeg;
        const t2 = t * t;
        const t3 = t2 * t;
        const x = 0.5 * (2 * p1[0] + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3);
        const z = 0.5 * (2 * p1[1] + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3);
        if (samples.length > 0) {
          vDist += Math.hypot(x - samples[samples.length - 1][0], z - samples[samples.length - 1][1]);
        }
        samples.push([x, z, vDist]);
      }
    }
    const last = pts[pts.length - 1];
    vDist += Math.hypot(last[0] - samples[samples.length - 1][0], last[1] - samples[samples.length - 1][1]);
    samples.push([last[0], last[1], vDist]);

    for (let i = 0; i < samples.length; i++) {
      const prev = samples[Math.max(0, i - 1)];
      const next = samples[Math.min(samples.length - 1, i + 1)];
      const tx = next[0] - prev[0];
      const tz = next[1] - prev[1];
      const tl = Math.hypot(tx, tz) || 1;
      const nx = -tz / tl;
      const nz = tx / tl;
      const [sx, sz, dM] = samples[i];
      const endFade = Math.min(1, dM / 2.2, (vDist - dM) / 2.2);
      const wScale = 0.85 + 0.15 * endFade;
      for (const side of [-1, 1]) {
        const wx = sx + nx * halfW * wScale * side;
        const wz = sz + nz * halfW * wScale * side;
        const wy = sampleTerrainHeight(wx, wz) + 0.032;
        posArr.push(wx, wy, wz);
        uvArr.push(side < 0 ? 0 : 1, dM * 0.25);
      }
      if (i > 0) {
        const b = i * 2;
        idxArr.push(b - 2, b - 1, b, b - 1, b + 1, b);
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(posArr, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(uvArr, 2));
    g.setIndex(idxArr);
    g.computeVertexNormals();
    ensureUV1(g);
    return g;
  };
  const dirtTrackMat = deps.trackMat(
    new THREE.MeshStandardMaterial({
      map: createDirtTrackTexture(),
      roughness: 0.78,
      metalness: 0.04,
      transparent: true,
      opacity: 0.90,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2
    })
  );
  dirtTrackMat.envMapIntensity = 0.28;
  // Main dirt-track curving from switchback road past parked Humvee (188, -246) right to sawmill front apron!
  const dirtTrackGeom = deps.trackGeom(
    mergeBiomeParts([
      buildConformalDirtTrack(
        [
          [156.0, -262.0],
          [169.5, -255.0],
          [181.5, -248.5],
          [188.0, -247.5],
          [191.5, -254.0],
          [186.5, -257.5]
        ],
        2.15
      ),
      buildConformalDirtTrack(
        [
          [188.0, -247.5],
          [195.5, -248.0],
          [202.0, -256.5],
          [204.0, -265.0]
        ],
        1.75
      )
    ])
  );
  const dirtTrackMesh = new THREE.Mesh(dirtTrackGeom, dirtTrackMat);
  dirtTrackMesh.name = 'TimberCamp_DirtTrackRuts';
  dirtTrackMesh.castShadow = false;
  dirtTrackMesh.receiveShadow = true;
  dirtTrackMesh.renderOrder = 1;
  detail.add(dirtTrackMesh);

  // 5c. Organic Damp Sawdust / Wood-Chip Piles clear of all pallet stacks (+1 DC, 0 extra DC vs prior)
  const createSawdustTextures = (): { map: THREE.CanvasTexture; bumpMap: THREE.CanvasTexture } => {
    const S = 128;
    const cAlb = document.createElement('canvas');
    cAlb.width = S;
    cAlb.height = S;
    const ctxAlb = cAlb.getContext('2d')!;
    const imgAlb = ctxAlb.createImageData(S, S);
    const dA = imgAlb.data;

    const cBump = document.createElement('canvas');
    cBump.width = S;
    cBump.height = S;
    const ctxBump = cBump.getContext('2d')!;
    const imgBump = ctxBump.createImageData(S, S);
    const dB = imgBump.data;

    const rngSd = makeRng(0x3a91c4d7);
    for (let i = 0; i < S * S; i++) {
      const n1 = rngSd();
      const n2 = rngSd();
      const fleck = n1 < 0.14 ? -22 : n1 > 0.89 ? 16 : (n2 - 0.5) * 18;
      // Damp earthy sawdust brown-ochre (#6f5838 - #7d6542 with dark bark flecks)
      const r = Math.max(48, Math.min(155, Math.round(118 + fleck + (n2 - 0.5) * 10)));
      const g = Math.max(38, Math.min(126, Math.round(94 + fleck * 0.84 + (n2 - 0.5) * 8)));
      const b = Math.max(24, Math.min(92, Math.round(61 + fleck * 0.62 + (n2 - 0.5) * 6)));
      const idx = i * 4;
      dA[idx] = r;
      dA[idx + 1] = g;
      dA[idx + 2] = b;
      dA[idx + 3] = 255;

      const bh = Math.max(0, Math.min(255, Math.round(128 + fleck * 3.0 + (n2 - 0.5) * 85)));
      dB[idx] = bh;
      dB[idx + 1] = bh;
      dB[idx + 2] = bh;
      dB[idx + 3] = 255;
    }
    ctxAlb.putImageData(imgAlb, 0, 0);
    ctxBump.putImageData(imgBump, 0, 0);

    // Subtle wood-splinter streaks so piles read granular up close instead of smooth sand/clay
    for (let s = 0; s < 160; s++) {
      const x = rngSd() * S;
      const y = rngSd() * S;
      const len = 2.0 + rngSd() * 5.0;
      const ang = rngSd() * Math.PI * 2;
      const dark = rngSd() < 0.55;
      ctxAlb.strokeStyle = dark ? 'rgba(66,49,29,0.52)' : 'rgba(138,113,76,0.42)';
      ctxAlb.lineWidth = 1;
      ctxAlb.beginPath();
      ctxAlb.moveTo(x, y);
      ctxAlb.lineTo(x + Math.cos(ang) * len, y + Math.sin(ang) * len);
      ctxAlb.stroke();

      ctxBump.strokeStyle = dark ? 'rgba(72,72,72,0.6)' : 'rgba(218,218,218,0.55)';
      ctxBump.lineWidth = 1;
      ctxBump.beginPath();
      ctxBump.moveTo(x, y);
      ctxBump.lineTo(x + Math.cos(ang) * len, y + Math.sin(ang) * len);
      ctxBump.stroke();
    }

    const map = deps.trackTex(new THREE.CanvasTexture(cAlb));
    map.colorSpace = THREE.SRGBColorSpace;
    map.wrapS = THREE.RepeatWrapping;
    map.wrapT = THREE.RepeatWrapping;
    map.anisotropy = Math.max(1, deps.maxAnisotropy);
    map.needsUpdate = true;

    const bumpMap = deps.trackTex(new THREE.CanvasTexture(cBump));
    bumpMap.wrapS = THREE.RepeatWrapping;
    bumpMap.wrapT = THREE.RepeatWrapping;
    bumpMap.anisotropy = Math.max(1, deps.maxAnisotropy);
    bumpMap.needsUpdate = true;
    return { map, bumpMap };
  };

  const sawdustParts: THREE.BufferGeometry[] = [];
  // Shifted clear of all wooden pallets & sawmill footing (conflicting foreground pallet pile removed)
  const sawdustSpecs: Array<[number, number, number, number, number]> = [
    [173.6, -260.8, 1.85, 0.44, 1.55],
    [192.6, -267.4, 1.48, 0.38, 1.28],
    [198.2, -244.6, 1.42, 0.36, 1.22]
  ];
  for (let si = 0; si < sawdustSpecs.length; si++) {
    const [sx, sz, radX, moundH, radZ] = sawdustSpecs[si];
    const mound = new THREE.SphereGeometry(1.0, 16, 8, 0, Math.PI * 2, 0, Math.PI * 0.56);
    const mPos = mound.getAttribute('position') as THREE.BufferAttribute;
    const mUv = mound.getAttribute('uv') as THREE.BufferAttribute;
    const mCols = new Float32Array(mPos.count * 3);
    const cTop = new THREE.Color(0xffffff);
    const cBot = new THREE.Color(0x6e665c);
    const cTmp = new THREE.Color();
    for (let vi = 0; vi < mPos.count; vi++) {
      const lx = mPos.getX(vi);
      const ly = mPos.getY(vi);
      const lz = mPos.getZ(vi);
      const rHoriz = Math.hypot(lx, lz);
      const ang = Math.atan2(lz, lx);
      const lobe = 1.0 + 0.11 * Math.sin(ang * 3.0 + si * 1.9) + 0.06 * Math.cos(ang * 5.0 - si * 1.3);
      const micro = 0.045 * Math.sin(lx * 9.5 + si * 2.1) * Math.cos(lz * 8.7 - si * 1.7);
      const pyNorm = Math.max(0, Math.min(1, ly));
      // Flatter settled angle-of-repose wood-chip heap (never inflated dome/pillow)
      const repose = Math.pow(pyNorm, 1.38) * (1.0 + micro * 1.4);
      const skirt = 1.0 + (1.0 - pyNorm) * 0.16;
      const dx = lx * radX * lobe * skirt * (1.0 + micro * 0.6);
      const dz = lz * radZ * lobe * skirt * (1.0 + micro * 0.6);
      const dy = Math.max(-0.04, repose * moundH - (rHoriz > 0.85 ? 0.05 * (rHoriz - 0.85) : 0));
      mPos.setXYZ(vi, dx, dy, dz);
      // Planar world-scaled UVs eliminate polar pinching on top of the mound
      mUv.setXY(vi, dx * 0.72 + si * 0.37, dz * 0.72 - si * 0.23);
      cTmp.copy(cBot).lerp(cTop, Math.pow(pyNorm, 0.75));
      mCols[vi * 3] = cTmp.r;
      mCols[vi * 3 + 1] = cTmp.g;
      mCols[vi * 3 + 2] = cTmp.b;
    }
    mPos.needsUpdate = true;
    mUv.needsUpdate = true;
    mound.setAttribute('color', new THREE.BufferAttribute(mCols, 3));
    mound.computeVertexNormals();
    mound.translate(sx, sampleTerrainHeight(sx, sz) - 0.06, sz);
    sawdustParts.push(mound);
  }
  const sdTex = createSawdustTextures();
  const sawdustMat = deps.trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: sdTex.map,
      bumpMap: sdTex.bumpMap,
      bumpScale: 0.045,
      vertexColors: true,
      roughness: 0.96,
      metalness: 0.0
    })
  );
  sawdustMat.envMapIntensity = 0.35;
  const sawdustMesh = new THREE.Mesh(deps.trackGeom(mergeBiomeParts(sawdustParts, { keepColor: true })), sawdustMat);
  sawdustMesh.name = 'TimberCamp_SawdustPiles';
  sawdustMesh.castShadow = false;
  sawdustMesh.receiveShadow = true;
  detail.add(sawdustMesh);

  // 5d. Muddy Rain Puddles nestled along tire ruts & sawmill apron (+1 DC, soft feathered oval CanvasTexture, NO milky glare!)
  const createPuddleAlphaTex = (): THREE.CanvasTexture => {
    const S = 128;
    const c = document.createElement('canvas');
    c.width = S;
    c.height = S;
    const ctx = c.getContext('2d')!;
    const img = ctx.createImageData(S, S);
    const d = img.data;
    const half = S * 0.5;
    for (let y = 0; y < S; y++) {
      for (let x = 0; x < S; x++) {
        const dx = (x + 0.5 - half) / half;
        const dy = (y + 0.5 - half) / half;
        const ang = Math.atan2(dy, dx);
        const wobble = 0.80 + 0.11 * Math.sin(ang * 3.0 + 0.8) + 0.07 * Math.cos(ang * 5.0 - 0.5);
        const r = Math.hypot(dx, dy) / wobble;
        const alpha = r >= 1.0 ? 0 : Math.max(0, Math.min(1, (1.0 - r) * 3.4));
        const idx = (y * S + x) * 4;
        d[idx] = 28;
        d[idx + 1] = 27;
        d[idx + 2] = 22;
        d[idx + 3] = Math.round(alpha * 218);
      }
    }
    ctx.putImageData(img, 0, 0);
    const tex = deps.trackTex(new THREE.CanvasTexture(c));
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.needsUpdate = true;
    return tex;
  };
  const puddleParts: THREE.BufferGeometry[] = [];
  const puddleSpecs: Array<[number, number, number, number, number]> = [
    [183.4, -249.6, 2.3, 1.35, 0.35],
    [176.8, -251.2, 2.6, 1.4, -0.45],
    [191.2, -252.8, 1.85, 1.2, 0.92],
    [185.8, -255.4, 2.0, 1.15, 0.18],
    [194.2, -248.6, 1.65, 1.1, -0.25],
    [200.4, -262.8, 1.9, 1.25, 0.65]
  ];
  for (const [px, pz, sx, sz, yaw] of puddleSpecs) {
    const pg = new THREE.PlaneGeometry(sx * 2, sz * 2, 4, 4);
    pg.rotateX(-Math.PI * 0.5);
    pg.rotateY(yaw);
    const pPos = pg.getAttribute('position') as THREE.BufferAttribute;
    for (let vi = 0; vi < pPos.count; vi++) {
      const wx = px + pPos.getX(vi);
      const wz = pz + pPos.getZ(vi);
      pPos.setXYZ(vi, wx, sampleTerrainHeight(wx, wz) + 0.045, wz);
    }
    pPos.needsUpdate = true;
    pg.computeVertexNormals();
    puddleParts.push(pg);
  }
  const puddleMat = deps.trackMat(
    new THREE.MeshStandardMaterial({
      map: createPuddleAlphaTex(),
      color: 0xffffff,
      roughness: 0.16,
      metalness: 0.08,
      transparent: true,
      opacity: 0.86,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -3,
      polygonOffsetUnits: -3
    })
  );
  puddleMat.envMapIntensity = 0.36;
  const puddleMesh = new THREE.Mesh(deps.trackGeom(mergeBiomeParts(puddleParts)), puddleMat);
  puddleMesh.name = 'TimberCamp_MuddyPuddles';
  puddleMesh.castShadow = false;
  puddleMesh.receiveShadow = false;
  puddleMesh.renderOrder = 2;
  detail.add(puddleMesh);

  // Horizon Shell (1 DC silhouette: sawmill shed + cabin + log stacks)
  const hzMesh = new THREE.Mesh(
    deps.trackGeom(
      mergeBiomeParts([
        worldBox(smW, 6.2, smD, smX, smY + 3.1, smZ, 8.0, smYaw),
        worldBox(8.4, 4.8, 6.2, cbX, cbY + 2.4, cbZ, 8.0, cbYaw),
        worldBox(4.0, 2.2, 6.2, 199.5, smY + 1.1, -249.5, 6.0, 1.32),
        worldBox(3.4, 1.8, 5.8, 173.5, smY + 0.9, -252.5, 6.0, 0.28)
      ])
    ),
    deps.horizonMat
  );
  hzMesh.name = 'TimberCamp_HorizonShell';
  horizon.add(hzMesh);

  deps.minimapFeatures.push(
    { type: 'circle', x: 190, z: -258, radius: 10.0, fill: 'rgba(250, 204, 21, 0.16)', stroke: 'rgba(250, 204, 21, 0.85)', lineWidth: 2, label: 'LZ ECHO', labelColor: '#facc15' },
    { type: 'rect', x: smX, z: smZ, w: smW, h: smD, fill: 'rgba(116, 86, 58, 0.72)', stroke: 'rgba(176, 146, 112, 0.5)', lineWidth: 1 }
  );

  return { detailGroup: detail, horizonShell: horizon, drawCallsDetail: 8, drawCallsHorizon: 1, extraMarkings: [], extraBeaconPositions: [] };
}

// ============================================================================
// 5. FLOODED RIVER VALLEY & STEEL SUSPENSION BRIDGES (5 DC + 1 DC horizonShell)
// ============================================================================
function addVillageBuilding(
  woodParts: THREE.BufferGeometry[],
  corrParts: THREE.BufferGeometry[],
  concreteParts: THREE.BufferGeometry[],
  deps: BiomeSharedDeps,
  cx: number,
  cz: number,
  w: number,
  h: number,
  d: number,
  yaw: number,
  withPorch: boolean
): void {
  const gy = Math.max(WATER_LEVEL_Y - 0.5, sampleTerrainHeight(cx, cz));
  // Deep foundation plinth down below riverbed (-4.2m) so flooded structures never float!
  const fTop = gy + 0.18;
  const fBot = -4.2;
  concreteParts.push(transformLocal(worldBox(w + 0.4, fTop - fBot, d + 0.4, 0, (fTop + fBot) * 0.5, 0, 4.0), cx, 0, cz, yaw));
  woodParts.push(transformLocal(worldBox(w, h, d, 0, fTop + h * 0.5, 0, 3.5), cx, 0, cz, yaw));
  if (withPorch) {
    const porchZ = -d * 0.5 - 1.1;
    const frontZ = -d * 0.5 - 2.02;
    const pileH = fTop + 0.08 - fBot;
    const pileCy = (fTop + 0.08 + fBot) * 0.5;
    woodParts.push(
      // Porch deck + thick rim fascia joist
      transformLocal(worldBox(w + 0.28, 0.26, 2.28, 0, fTop + 0.08, porchZ, 3.0), cx, 0, cz, yaw),
      transformLocal(worldBox(w + 0.34, 0.32, 0.16, 0, fTop - 0.04, frontZ - 0.12, 3.0), cx, 0, cz, yaw),
      // Upper porch canopy posts + roof overhang
      transformLocal(worldBox(0.22, 2.8, 0.22, -w * 0.46, fTop + 1.4, frontZ, 2.5), cx, 0, cz, yaw),
      transformLocal(worldBox(0.22, 2.8, 0.22, w * 0.46, fTop + 1.4, frontZ, 2.5), cx, 0, cz, yaw),
      transformLocal(worldBox(0.2, 2.8, 0.2, 0, fTop + 1.4, frontZ, 2.5), cx, 0, cz, yaw),
      transformLocal(worldBox(w + 0.4, 0.18, 2.45, 0, fTop + 2.75, porchZ, 3.0), cx, 0, cz, yaw),
      // Subtle timber porch side rails
      transformLocal(worldBox(w * 0.44, 0.1, 0.1, -w * 0.24, fTop + 0.92, frontZ, 2.0), cx, 0, cz, yaw),
      transformLocal(worldBox(w * 0.44, 0.1, 0.1, w * 0.24, fTop + 0.92, frontZ, 2.0), cx, 0, cz, yaw),
      transformLocal(worldBox(0.1, 0.1, 1.9, -w * 0.46, fTop + 0.92, porchZ, 2.0), cx, 0, cz, yaw),
      transformLocal(worldBox(0.1, 0.1, 1.9, w * 0.46, fTop + 0.92, porchZ, 2.0), cx, 0, cz, yaw)
    );
    // 4 sturdy front timber support pilings/stilts + concrete pier footing collars down to -4.2m!
    const frontPileXs = [-w * 0.46, -w * 0.16, w * 0.16, w * 0.46];
    for (const px of frontPileXs) {
      woodParts.push(transformLocal(worldBox(0.28, pileH, 0.28, px, pileCy, frontZ, 2.5), cx, 0, cz, yaw));
      concreteParts.push(
        transformLocal(worldBox(0.56, 1.35, 0.56, px, fTop - 0.85, frontZ, 2.5), cx, 0, cz, yaw)
      );
    }
    // 2 mid-depth side timber support pilings tying the porch cleanly into the riverbank foundation!
    for (const sx of [-w * 0.46, w * 0.46]) {
      woodParts.push(transformLocal(worldBox(0.28, pileH, 0.28, sx, pileCy, porchZ + 0.15, 2.5), cx, 0, cz, yaw));
      concreteParts.push(
        transformLocal(worldBox(0.52, 1.35, 0.52, sx, fTop - 0.85, porchZ + 0.15, 2.5), cx, 0, cz, yaw)
      );
    }
  }
  buildGableRoofParts(corrParts, cx, fTop + h, cz, w, d, h * 0.42, 0.48, 0.14, yaw, false, woodParts);
  deps.registerBoxCollider({ cx, cy: fTop + h * 0.5, cz, hx: w * 0.5, hy: h * 0.5, hz: d * 0.5, yaw }, 'building');
}

export function buildFloodedRiverValley(deps: BiomeSharedDeps): BiomeBuildResult {
  const detail = new THREE.Group();
  detail.name = 'District_RiverValley_Detail';
  const horizon = new THREE.Group();
  horizon.name = 'District_RiverValley_Horizon';
  deps.group.add(detail, horizon);

  const concreteParts: THREE.BufferGeometry[] = [];
  const rustParts: THREE.BufferGeometry[] = [];
  const deckParts: THREE.BufferGeometry[] = [];
  const woodParts: THREE.BufferGeometry[] = [];
  const corrParts: THREE.BufferGeometry[] = [];

  // --- A. WEST STEEL SUSPENSION BRIDGE (x in [-117,-107], z in [-198,-138], deckY = 4.2m) ---
  const wb = THEATER_BRIDGES[0];
  const wbCx = (wb.minX + wb.maxX) * 0.5; // -112
  const wbW = wb.maxX - wb.minX; // 10
  const wbLen = wb.maxZ - wb.minZ; // 60
  const wbCz = (wb.minZ + wb.maxZ) * 0.5; // -168
  const wbY = wb.deckY; // 4.2

  // Walkable asphalt deck (top strictly at 4.20m!)
  deckParts.push(worldBox(wbW, 0.52, wbLen, wbCx, wbY - 0.26, wbCz, 5.0));
  deps.walkableNavParts.push(worldBox(wbW, 0.25, wbLen, wbCx, wbY - 0.1, wbCz, 4.0));
  // Concrete abutments + twin heavy tapered river piers sunk to -5.0m!
  concreteParts.push(
    worldBox(wbW + 3.0, wbY + 5.0, 3.6, wbCx, (wbY - 5.0) * 0.5, wb.minZ - 0.8, 4.5),
    worldBox(wbW + 3.0, wbY + 5.0, 3.6, wbCx, (wbY - 5.0) * 0.5, wb.maxZ + 0.8, 4.5)
  );
  const towerZs = [-184.0, -152.0];
  const towerTopY = wbY + 21.0; // 25.2m
  for (const tz of towerZs) {
    concreteParts.push(worldBox(wbW + 3.6, wbY + 5.2, 3.4, wbCx, (wbY - 5.2) * 0.5 + 0.1, tz, 4.5));
    // Twin vertical rusted steel lattice truss towers with 4 crossbeams & X-bracing
    const colXs = [wb.minX - 0.55, wb.maxX + 0.55];
    for (const cx of colXs) {
      rustParts.push(
        worldBox(0.95, 21.4, 1.35, cx, wbY + 10.6, tz, 3.0),
        worldBox(1.35, 0.55, 1.75, cx, towerTopY + 0.1, tz, 3.0) // cable saddle cap
      );
    }
    const tiers = [wbY + 6.0, wbY + 11.2, wbY + 16.0, wbY + 20.6];
    let prevY = wbY + 1.0;
    for (const ty of tiers) {
      rustParts.push(worldBox(wbW + 1.6, 0.65, 0.85, wbCx, ty, tz, 3.0));
      rustParts.push(
        makeStrutBetween(colXs[0], prevY, tz, colXs[1], ty, tz, 0.12, 5),
        makeStrutBetween(colXs[1], prevY, tz, colXs[0], ty, tz, 0.12, 5)
      );
      prevY = ty;
    }
  }

  // Deck edge steel truss girders + waist-high side guardrails (open center 10m roadway!)
  for (const sideX of [wb.minX - 0.35, wb.maxX + 0.35]) {
    rustParts.push(
      worldBox(0.45, 1.05, wbLen, sideX, wbY - 0.65, wbCz, 3.5),
      worldBox(0.28, 0.18, wbLen, sideX, wbY + 1.08, wbCz, 3.5),
      worldBox(0.24, 0.14, wbLen, sideX, wbY + 0.55, wbCz, 3.5)
    );
    for (let z = wb.minZ; z <= wb.maxZ + 0.1; z += 4.0) {
      rustParts.push(worldBox(0.22, 1.45, 0.22, sideX, wbY + 0.45, z, 2.0));
    }
    deps.registerBoxCollider({ cx: sideX, cy: wbY + 0.6, cz: wbCz, hx: 0.3, hy: 0.65, hz: wbLen * 0.5, isWaistHigh: false }, 'barrier');
  }
  // Underside cross-girders
  for (let z = wb.minZ + 2; z <= wb.maxZ - 2; z += 6.0) {
    rustParts.push(worldBox(wbW + 1.0, 0.55, 0.45, wbCx, wbY - 0.78, z, 3.0));
  }

  // Dual parabolic catenary suspension cables + vertical steel hanger rods
  const evalCableY = (z: number): number => {
    if (z <= towerZs[0]) {
      const t = Math.max(0, Math.min(1, (z - (wb.minZ - 2.0)) / (towerZs[0] - (wb.minZ - 2.0))));
      return wbY + 0.6 + (towerTopY - (wbY + 0.6)) * t * t * 0.8 + (towerTopY - (wbY + 0.6)) * t * 0.2;
    }
    if (z >= towerZs[1]) {
      const t = Math.max(0, Math.min(1, (wb.maxZ + 2.0 - z) / (wb.maxZ + 2.0 - towerZs[1])));
      return wbY + 0.6 + (towerTopY - (wbY + 0.6)) * t * t * 0.8 + (towerTopY - (wbY + 0.6)) * t * 0.2;
    }
    const mid = (towerZs[0] + towerZs[1]) * 0.5;
    const half = (towerZs[1] - towerZs[0]) * 0.5;
    const u = (z - mid) / half;
    return wbY + 3.4 + (towerTopY - (wbY + 3.4)) * u * u;
  };
  for (const sideX of [wb.minX - 0.55, wb.maxX + 0.55]) {
    const segs = 26;
    const zStart = wb.minZ - 2.0;
    const zEnd = wb.maxZ + 2.0;
    for (let i = 0; i < segs; i++) {
      const z0 = zStart + ((zEnd - zStart) * i) / segs;
      const z1 = zStart + ((zEnd - zStart) * (i + 1)) / segs;
      rustParts.push(makeStrutBetween(sideX, evalCableY(z0), z0, sideX, evalCableY(z1), z1, 0.16, 6));
    }
    for (let z = wb.minZ + 2; z <= wb.maxZ - 2; z += 4.0) {
      const cy = evalCableY(z);
      if (cy > wbY + 0.9) {
        rustParts.push(makeStrutBetween(sideX, wbY + 0.15, z, sideX, cy, z, 0.055, 4));
      }
    }
  }

  // --- B. EAST VALLEY CONNECTOR BRIDGE (x in [143,153], z in [-194,-136], deckY = 3.8m) ---
  const eb = THEATER_BRIDGES[1];
  const ebCx = (eb.minX + eb.maxX) * 0.5; // 148
  const ebW = eb.maxX - eb.minX; // 10
  const ebLen = eb.maxZ - eb.minZ; // 58
  const ebCz = (eb.minZ + eb.maxZ) * 0.5; // -165
  const ebY = eb.deckY; // 3.8

  deckParts.push(worldBox(ebW, 0.48, ebLen, ebCx, ebY - 0.24, ebCz, 5.0));
  deps.walkableNavParts.push(worldBox(ebW, 0.25, ebLen, ebCx, ebY - 0.1, ebCz, 4.0));
  concreteParts.push(
    worldBox(ebW + 2.6, ebY + 5.0, 3.2, ebCx, (ebY - 5.0) * 0.5, eb.minZ - 0.6, 4.5),
    worldBox(ebW + 2.6, ebY + 5.0, 3.2, ebCx, (ebY - 5.0) * 0.5, eb.maxZ + 0.6, 4.5),
    worldBox(ebW + 2.4, ebY + 5.2, 2.8, ebCx, (ebY - 5.2) * 0.5, -180.0, 4.5),
    worldBox(ebW + 2.4, ebY + 5.2, 2.8, ebCx, (ebY - 5.2) * 0.5, -152.0, 4.5)
  );
  // Steel Warren pony-truss edge girders & end portals
  for (const sideX of [eb.minX - 0.3, eb.maxX + 0.3]) {
    rustParts.push(
      worldBox(0.38, 0.9, ebLen, sideX, ebY - 0.55, ebCz, 3.5),
      worldBox(0.28, 0.22, ebLen, sideX, ebY + 2.35, ebCz, 3.5),
      worldBox(0.24, 0.16, ebLen, sideX, ebY + 0.95, ebCz, 3.5)
    );
    for (let z = eb.minZ; z < eb.maxZ - 0.1; z += 5.8) {
      const zMid = Math.min(eb.maxZ, z + 2.9);
      const zEnd = Math.min(eb.maxZ, z + 5.8);
      rustParts.push(
        makeStrutBetween(sideX, ebY, z, sideX, ebY + 2.35, zMid, 0.10, 5),
        makeStrutBetween(sideX, ebY + 2.35, zMid, sideX, ebY, zEnd, 0.10, 5)
      );
    }
    deps.registerBoxCollider({ cx: sideX, cy: ebY + 0.6, cz: ebCz, hx: 0.3, hy: 0.65, hz: ebLen * 0.5 }, 'barrier');
  }
  for (const pz of [eb.minZ + 1.0, eb.maxZ - 1.0]) {
    rustParts.push(
      worldBox(0.45, 5.4, 0.45, eb.minX - 0.3, ebY + 2.7, pz, 3.0),
      worldBox(0.45, 5.4, 0.45, eb.maxX + 0.3, ebY + 2.7, pz, 3.0),
      worldBox(ebW + 1.0, 0.55, 0.48, ebCx, ebY + 5.3, pz, 3.0)
    );
  }

  // --- C. FLOODED HIGHWAY VILLAGE (x in [-18,62], z in [-142,-114]) ---
  // Farmhouse facing flooded highway, river shack, weathered barn, boathouse, LZ Valkyrie outpost
  addVillageBuilding(woodParts, corrParts, concreteParts, deps, 31.0, -117.5, 9.2, 5.4, 6.8, -0.08, true);
  addVillageBuilding(woodParts, corrParts, concreteParts, deps, -15.5, -118.0, 6.4, 3.6, 5.2, 0.16, false);
  addVillageBuilding(woodParts, corrParts, concreteParts, deps, 4.5, -142.5, 6.8, 3.4, 5.6, 0.12, false);
  addVillageBuilding(woodParts, corrParts, concreteParts, deps, 46.5, -140.0, 9.8, 5.2, 7.6, -0.14, false);

  // Derelict rusted gas station canopy + pump island (12.0, -118.0)
  const gsX = 12.0;
  const gsZ = -118.0;
  const gsY = Math.max(WATER_LEVEL_Y - 0.3, sampleTerrainHeight(gsX, gsZ));
  concreteParts.push(
    worldBox(12.2, 3.8, 7.4, gsX, gsY - 1.85, gsZ, 4.0),
    worldBox(1.2, 0.25, 5.2, gsX - 2.6, gsY + 0.15, gsZ, 3.0),
    worldBox(1.2, 0.25, 5.2, gsX + 2.6, gsY + 0.15, gsZ, 3.0)
  );
  corrParts.push(worldBox(13.0, 0.58, 8.2, gsX, gsY + 4.35, gsZ, 3.5));
  for (const sx of [-2.6, 2.6]) {
    for (const sz of [-2.0, 2.0]) {
      rustParts.push(
        makeCyl(0.18, 0.18, 4.2, 8, gsX + sx, gsY + 2.1, gsZ + sz),
        worldBox(0.68, 1.48, 0.48, gsX + sx, gsY + 0.9, gsZ + sz * 0.35, 2.0)
      );
    }
  }
  deps.registerBoxCollider({ cx: gsX - 2.6, cy: gsY + 1.0, cz: gsZ, hx: 0.6, hy: 1.0, hz: 2.5, isWaistHigh: false }, 'barrier');
  deps.registerBoxCollider({ cx: gsX + 2.6, cy: gsY + 1.0, cz: gsZ, hx: 0.6, hy: 1.0, hz: 2.5, isWaistHigh: false }, 'barrier');

  // LZ VALKYRIE dry sandbag/concrete curb pad (-58, 0.8, -118)
  const lv = THEATER_LZS[2];
  const lvY = sampleTerrainHeight(lv.x, lv.z);
  concreteParts.push(worldBox(14.5, 1.4, 14.5, lv.x, lvY - 0.64, lv.z, 4.5));
  woodParts.push(worldBox(4.8, 0.95, 1.1, lv.x - 7.5, lvY + 0.45, lv.z + 4.8, 2.0, 0.25));
  deps.walkableNavParts.push(worldBox(14.5, 0.25, 14.5, lv.x, lvY - 0.05, lv.z, 4.0));

  // Rusted steel highway guardrails lining flooded river road shoulders
  const railPts: Array<[number, number]> = [
    [-46, -124.2], [-28, -130.5], [-2, -135.8], [32, -135.8], [58, -130.5]
  ];
  for (let i = 0; i < railPts.length - 1; i++) {
    const [x0, z0] = railPts[i];
    const [x1, z1] = railPts[i + 1];
    const y0 = Math.max(WATER_LEVEL_Y + 0.55, sampleTerrainHeight(x0, z0) + 0.72);
    const y1 = Math.max(WATER_LEVEL_Y + 0.55, sampleTerrainHeight(x1, z1) + 0.72);
    rustParts.push(makeStrutBetween(x0, y0, z0, x1, y1, z1, 0.09, 5));
    const steps = 4;
    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      const rx = x0 + (x1 - x0) * t;
      const rz = z0 + (z1 - z0) * t;
      const ry = y0 + (y1 - y0) * t;
      rustParts.push(worldBox(0.14, 1.85, 0.14, rx, ry - 0.85, rz, 2.0));
    }
  }

  // Exact 5 DC detail meshes
  const cMesh = new THREE.Mesh(deps.trackGeom(mergeBiomeParts(concreteParts)), deps.concreteMat);
  cMesh.castShadow = true;
  cMesh.receiveShadow = true;
  const rMesh = new THREE.Mesh(deps.trackGeom(mergeBiomeParts(rustParts)), deps.rustMat);
  rMesh.castShadow = true;
  rMesh.receiveShadow = true;
  const dMesh = new THREE.Mesh(deps.trackGeom(mergeBiomeParts(deckParts)), deps.roadDeckMat);
  dMesh.castShadow = false;
  dMesh.receiveShadow = true;
  const wMesh = new THREE.Mesh(deps.trackGeom(mergeBiomeParts(woodParts)), deps.woodMat);
  wMesh.castShadow = true;
  wMesh.receiveShadow = true;
  const crMesh = new THREE.Mesh(deps.trackGeom(mergeBiomeParts(corrParts)), deps.corrugatedMat);
  crMesh.castShadow = true;
  crMesh.receiveShadow = true;
  detail.add(cMesh, rMesh, dMesh, wMesh, crMesh);

  // Horizon Shell (1 DC silhouette: twin suspension bridge towers, deck spans, east bridge, farmhouse & barn!)
  const hzMesh = new THREE.Mesh(
    deps.trackGeom(
      mergeBiomeParts([
        worldBox(wbW + 1.4, 1.2, wbLen, wbCx, wbY, wbCz, 8.0),
        worldBox(wbW + 2.2, 22.0, 2.2, wbCx, wbY + 11.0, towerZs[0], 8.0),
        worldBox(wbW + 2.2, 22.0, 2.2, wbCx, wbY + 11.0, towerZs[1], 8.0),
        worldBox(ebW + 1.0, 2.6, ebLen, ebCx, ebY + 1.0, ebCz, 8.0),
        worldBox(9.2, 5.8, 6.8, 31.0, 2.9, -117.5, 6.0, -0.08),
        worldBox(9.8, 5.6, 7.6, 46.5, 2.0, -140.0, 6.0, -0.14),
        worldBox(13.0, 0.9, 8.2, gsX, gsY + 4.35, gsZ, 6.0)
      ])
    ),
    deps.horizonMat
  );
  hzMesh.name = 'RiverValley_HorizonShell';
  horizon.add(hzMesh);

  deps.minimapFeatures.push(
    { type: 'circle', x: lv.x, z: lv.z, radius: 9.0, fill: 'rgba(250, 204, 21, 0.16)', stroke: 'rgba(250, 204, 21, 0.85)', lineWidth: 2, label: 'LZ VALKYRIE', labelColor: '#facc15' },
    { type: 'rect', x: wbCx, z: wbCz, w: wbW, h: wbLen, fill: 'rgba(130, 108, 92, 0.78)', stroke: 'rgba(196, 174, 152, 0.55)', lineWidth: 1, label: 'WEST BRIDGE' },
    { type: 'rect', x: ebCx, z: ebCz, w: ebW, h: ebLen, fill: 'rgba(130, 108, 92, 0.78)', stroke: 'rgba(196, 174, 152, 0.55)', lineWidth: 1 }
  );

  return { detailGroup: detail, horizonShell: horizon, drawCallsDetail: 5, drawCallsHorizon: 1, extraMarkings: [], extraBeaconPositions: [] };
}

/**
 * Helper returning a terrain-grounded yaw + gentle slope tilt matrix so ridge/slope vehicles
 * never float one corner above ground.
 */
export function composeSlopeGroundedMatrix(
  x: number,
  z: number,
  yaw: number,
  sinkY: number,
  outMat: THREE.Matrix4
): number {
  const gy = sampleTerrainHeight(x, z);
  sampleTerrainNormal(x, z, _b);
  _a.set(0, 1, 0);
  // Clamp tilt to gentle 18deg max so tall vehicles stay natural
  _dir.lerpVectors(_a, _b, 0.55).normalize();
  _quat.setFromUnitVectors(_a, _dir);
  _euler.set(0, yaw, 0);
  _scale.set(1, 1, 1);
  _pos.set(x, gy - sinkY, z);
  _qYaw.setFromEuler(_euler);
  _quat.multiply(_qYaw);
  outMat.compose(_pos, _quat, _scale);
  return gy - sinkY;
}
