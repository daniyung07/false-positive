import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { detectMobileDevice } from '../config/thermalPresets';
import type { AssetLoader } from '../engine/AssetLoader';
import type { ArenaChopper } from './ArenaTypes';
import { createVolumetricBeamMaterial } from './SkyDome';

// Module-level reusable scratch math objects (zero runtime allocations in hot paths;
// build-time helpers reset these before every transform).
const _m = new THREE.Matrix4();
const _pos = new THREE.Vector3();
const _euler = new THREE.Euler();
const _quat = new THREE.Quaternion();
const _scale = new THREE.Vector3(1, 1, 1);
const _col = new THREE.Color();

interface MergePropOptions {
  vertexColors?: boolean;
  ensureUv1?: boolean;
}

/**
 * Normalizes a list of temporary BufferGeometries (converts to non-indexed, guarantees matching
 * `position`, `normal`, `uv`, and optional `color` attributes), merges them into a single
 * BufferGeometry, and disposes EVERY input and intermediate geometry immediately.
 */
function mergePropParts(
  parts: THREE.BufferGeometry[],
  options: MergePropOptions = {}
): THREE.BufferGeometry {
  const useVertexColors = options.vertexColors ?? false;
  const ensureUv1 = options.ensureUv1 ?? !useVertexColors;

  const normalized: THREE.BufferGeometry[] = [];
  const tempsToDispose: THREE.BufferGeometry[] = [];

  for (let i = 0; i < parts.length; i++) {
    const src = parts[i];
    const g = src.index ? src.toNonIndexed() : src;
    if (g !== src) tempsToDispose.push(g);

    const posAttr = g.getAttribute('position');
    if (!posAttr || posAttr.count === 0) continue;

    if (!g.getAttribute('normal')) {
      g.computeVertexNormals();
    }

    if (!g.getAttribute('uv')) {
      applyTriplanarUVs(g, 0.5, 0.5);
    }

    if (useVertexColors && !g.getAttribute('color')) {
      paintVertexColor(g, 0xffffff);
    }

    // Keep strictly the expected attribute set so mergeGeometries never fails on mismatches.
    for (const key of Object.keys(g.attributes)) {
      if (
        key !== 'position' &&
        key !== 'normal' &&
        key !== 'uv' &&
        !(useVertexColors && key === 'color')
      ) {
        g.deleteAttribute(key);
      }
    }

    normalized.push(g);
  }

  const merged = mergeGeometries(normalized, false);

  for (let i = 0; i < parts.length; i++) {
    parts[i].dispose();
  }
  for (let i = 0; i < tempsToDispose.length; i++) {
    tempsToDispose[i].dispose();
  }

  if (!merged) {
    throw new Error('[PropGeometry] mergeGeometries returned null');
  }

  if (ensureUv1) {
    const uv = merged.getAttribute('uv');
    if (uv && !merged.getAttribute('uv1')) {
      merged.setAttribute('uv1', uv.clone());
    }
  }

  merged.computeBoundingBox();
  merged.computeBoundingSphere();
  return merged;
}

/**
 * Paints a uniform sRGB hex color (automatically converted to linear RGB) into a BufferGeometry's
 * `color` attribute.
 */
function paintVertexColor(geom: THREE.BufferGeometry, colorHex: number): THREE.BufferGeometry {
  const count = geom.getAttribute('position').count;
  const colors = new Float32Array(count * 3);
  _col.setHex(colorHex);
  for (let i = 0; i < count; i++) {
    const o = i * 3;
    colors[o] = _col.r;
    colors[o + 1] = _col.g;
    colors[o + 2] = _col.b;
  }
  geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  return geom;
}

/**
 * Generates clean box-projected (triplanar) UVs based on vertex normals so ExtrudeGeometry,
 * beveled boxes, and merged concrete/wood parts have crisp, distortion-free PBR texture density.
 */
function applyTriplanarUVs(
  geom: THREE.BufferGeometry,
  scaleU: number,
  scaleV: number
): THREE.BufferGeometry {
  if (!geom.getAttribute('normal')) {
    geom.computeVertexNormals();
  }
  const pos = geom.getAttribute('position');
  const norm = geom.getAttribute('normal');
  const uvs = new Float32Array(pos.count * 2);
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const ax = Math.abs(norm.getX(i));
    const ay = Math.abs(norm.getY(i));
    const az = Math.abs(norm.getZ(i));
    let u: number;
    let v: number;
    if (ax >= ay && ax >= az) {
      u = z * scaleU;
      v = y * scaleV;
    } else if (ay >= ax && ay >= az) {
      u = x * scaleU;
      v = z * scaleV;
    } else {
      u = x * scaleU;
      v = y * scaleV;
    }
    uvs[i * 2] = u;
    uvs[i * 2 + 1] = v;
  }
  geom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  return geom;
}

/**
 * Applies translation + Euler rotation (and optional vertex color) to a geometry in place,
 * converting to non-indexed first when needed.
 */
function xformPart(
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

  _pos.set(px, py, pz);
  _euler.set(rx, ry, rz);
  _quat.setFromEuler(_euler);
  _scale.set(1, 1, 1);
  _m.compose(_pos, _quat, _scale);
  g.applyMatrix4(_m);

  if (!g.getAttribute('normal')) {
    g.computeVertexNormals();
  }
  if (!g.getAttribute('uv')) {
    applyTriplanarUVs(g, 0.5, 0.5);
  }
  if (colorHex !== undefined) {
    paintVertexColor(g, colorHex);
  }
  return g;
}

function makeBox(
  w: number,
  h: number,
  d: number,
  px = 0,
  py = 0,
  pz = 0,
  rx = 0,
  ry = 0,
  rz = 0,
  colorHex?: number
): THREE.BufferGeometry {
  return xformPart(new THREE.BoxGeometry(w, h, d), px, py, pz, rx, ry, rz, colorHex);
}

function makeCyl(
  rt: number,
  rb: number,
  h: number,
  segs: number,
  px = 0,
  py = 0,
  pz = 0,
  rx = 0,
  ry = 0,
  rz = 0,
  colorHex?: number
): THREE.BufferGeometry {
  return xformPart(new THREE.CylinderGeometry(rt, rb, h, segs), px, py, pz, rx, ry, rz, colorHex);
}

/**
 * Creates a cleanly chamfered/beveled box centered at (0, 0, 0) with exact outer dimensions
 * (w, h, d) so tactical cases, hoods, armor cabins, and mattresses catch real PBR edge highlights.
 */
function makeChamferedBox(
  w: number,
  h: number,
  d: number,
  bevel = 0.02,
  bevelSegments = 1,
  px = 0,
  py = 0,
  pz = 0,
  rx = 0,
  ry = 0,
  rz = 0,
  colorHex?: number
): THREE.BufferGeometry {
  const b = Math.min(bevel, w * 0.24, h * 0.24, d * 0.24);
  const hx = Math.max(0.002, w * 0.5 - b);
  const hy = Math.max(0.002, h * 0.5 - b);
  const depth = Math.max(0.002, d - b * 2);

  const shape = new THREE.Shape();
  shape.moveTo(-hx, -hy);
  shape.lineTo(hx, -hy);
  shape.lineTo(hx, hy);
  shape.lineTo(-hx, hy);
  shape.closePath();

  const geom = new THREE.ExtrudeGeometry(shape, {
    depth,
    bevelEnabled: true,
    bevelThickness: b,
    bevelSize: b,
    bevelOffset: 0,
    bevelSegments,
    curveSegments: 2
  });
  geom.translate(0, 0, -depth * 0.5);
  applyTriplanarUVs(geom, 1.0 / Math.max(w, d, 0.2), 1.0 / Math.max(h, 0.2));
  return xformPart(geom, px, py, pz, rx, ry, rz, colorHex);
}

/**
 * Builds a smooth tubular member along a 3D Catmull-Rom curve (for gurney safety rails,
 * push handles, IV drip hooks, bio-drive roll-cage bars, and ammo/medkit carry bails).
 */
function makeTube(
  points: Array<[number, number, number]>,
  radius: number,
  tubularSegments: number,
  radialSegments: number,
  colorHex?: number
): THREE.BufferGeometry {
  const vecs = points.map(([x, y, z]) => new THREE.Vector3(x, y, z));
  const curve = new THREE.CatmullRomCurve3(vecs);
  const tube = new THREE.TubeGeometry(curve, tubularSegments, radius, radialSegments, false);
  return xformPart(tube, 0, 0, 0, 0, 0, 0, colorHex);
}

/**
 * Creates a sleek, razor-thin double-faced 32-segment flat ground holo-ring so pickup beacons
 * look sharp and modern from both above and low angles with single-sided opaque materials.
 */
function makeFlatHoloRing(
  innerRadius: number,
  outerRadius: number,
  y: number,
  colorHex: number,
  segments = 32
): THREE.BufferGeometry[] {
  const top = xformPart(
    new THREE.RingGeometry(innerRadius, outerRadius, segments),
    0,
    y + 0.002,
    0,
    -Math.PI / 2,
    0,
    0,
    colorHex
  );
  const bottom = xformPart(
    new THREE.RingGeometry(innerRadius, outerRadius, segments),
    0,
    y - 0.002,
    0,
    Math.PI / 2,
    0,
    0,
    colorHex
  );
  return [top, bottom];
}

// ============================================================================
// 1. INDUSTRIAL 55-GALLON RIBBED STEEL DRUM (24-seg Lathe + Top Bung Caps)
// ============================================================================

/**
 * Builds a realistic 55-gallon ribbed industrial steel drum centered at (0, 0, 0)
 * spanning `y ∈ [-height/2, +height/2]` (drop-in replacement for `CylinderGeometry`).
 * Features a 24-segment LatheGeometry profile with rolled bottom/top chimes, twin raised
 * circumferential rolling ribs, recessed top head, and twin threaded top bung caps (2" + 3/4").
 */
export function buildRibbedSteelDrumGeometry(
  radius = 0.37,
  height = 1.06
): THREE.BufferGeometry {
  const halfH = height * 0.5;
  const r = radius;
  const segs = 24;

  // Profile ordered bottom -> top so Three.js LatheGeometry normals point strictly outward.
  // Subtle doubled corner steps keep rolled chimes crisp while rolling ribs shade smoothly.
  const pts: THREE.Vector2[] = [
    // Recessed bottom head & rolled bottom chime
    new THREE.Vector2(0.001, -halfH + 0.022),
    new THREE.Vector2(r * 0.90, -halfH + 0.022),
    new THREE.Vector2(r * 0.915, -halfH),
    new THREE.Vector2(r * 0.985, -halfH),
    new THREE.Vector2(r * 1.018, -halfH + 0.014),
    new THREE.Vector2(r * 1.018, -halfH + 0.042),
    new THREE.Vector2(r * 0.985, -halfH + 0.052),
    // Lower recessed barrel band
    new THREE.Vector2(r * 0.962, -halfH + 0.062),
    new THREE.Vector2(r * 0.962, -height * 0.215),
    // Lower raised circumferential rolling rib
    new THREE.Vector2(r * 0.975, -height * 0.200),
    new THREE.Vector2(r * 1.028, -height * 0.184),
    new THREE.Vector2(r * 1.045, -height * 0.165),
    new THREE.Vector2(r * 1.028, -height * 0.146),
    new THREE.Vector2(r * 0.975, -height * 0.130),
    // Center smooth barrel panel
    new THREE.Vector2(r * 0.962, -height * 0.118),
    new THREE.Vector2(r * 0.958, 0),
    new THREE.Vector2(r * 0.962, height * 0.118),
    // Upper raised circumferential rolling rib
    new THREE.Vector2(r * 0.975, height * 0.130),
    new THREE.Vector2(r * 1.028, height * 0.146),
    new THREE.Vector2(r * 1.045, height * 0.165),
    new THREE.Vector2(r * 1.028, height * 0.184),
    new THREE.Vector2(r * 0.975, height * 0.200),
    // Upper barrel wall & rolled upper chime rim
    new THREE.Vector2(r * 0.962, height * 0.215),
    new THREE.Vector2(r * 0.962, halfH - 0.062),
    new THREE.Vector2(r * 0.985, halfH - 0.052),
    new THREE.Vector2(r * 1.022, halfH - 0.040),
    new THREE.Vector2(r * 1.022, halfH - 0.012),
    new THREE.Vector2(r * 0.985, halfH),
    // Recessed top head deck
    new THREE.Vector2(r * 0.925, halfH),
    new THREE.Vector2(r * 0.905, halfH - 0.032),
    new THREE.Vector2(r * 0.885, halfH - 0.036),
    new THREE.Vector2(0.001, halfH - 0.036)
  ];

  const body = new THREE.LatheGeometry(pts, segs);
  const topDeckY = halfH - 0.036;

  // Large 2" threaded filler bung + hex wrench flange
  const mainBungBase = makeCyl(r * 0.13, r * 0.145, 0.028, 16, r * 0.48, topDeckY + 0.014, r * 0.08);
  const mainBungPlug = makeCyl(r * 0.095, r * 0.095, 0.016, 6, r * 0.48, topDeckY + 0.034, r * 0.08);

  // Small 3/4" vent bung cap on opposite side of recessed lid
  const ventBungBase = makeCyl(r * 0.075, r * 0.088, 0.024, 12, -r * 0.46, topDeckY + 0.012, -r * 0.08);
  const ventBungCap = makeCyl(r * 0.056, r * 0.056, 0.012, 6, -r * 0.46, topDeckY + 0.029, -r * 0.08);

  return mergePropParts([body, mainBungBase, mainBungPlug, ventBungBase, ventBungCap], {
    vertexColors: false,
    ensureUv1: true
  });
}

// ============================================================================
// 2. FRAMED MILITARY / MEDICAL SHIPPING CRATE (Recessed Core + X-Braces)
// ============================================================================

/**
 * Builds a high-detail framed wooden military/ordnance crate centered at (0, 0, 0)
 * spanning `[-w/2..+w/2] × [-h/2..+h/2] × [-d/2..+d/2]` (drop-in replacement for `BoxGeometry`).
 * Features a recessed plank core, full corner posts, perimeter lid/base rim rails, side horizontal
 * framing battens, front/back diagonal X-brace battens, top lid slats, and corner reinforcements
 * with proportional wood-grain UVs + `uv1`.
 */
export function buildFramedMilitaryCrateGeometry(
  w: number,
  h: number,
  d: number
): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const uvDensity = 0.68;

  const addPlank = (
    pw: number,
    ph: number,
    pd: number,
    px: number,
    py: number,
    pz: number,
    rx = 0,
    ry = 0,
    rz = 0
  ) => {
    const g = new THREE.BoxGeometry(pw, ph, pd);
    // Compute local-space triplanar UVs BEFORE rotating so diagonal X-brace wood grain aligns
    // along the length of each diagonal board!
    applyTriplanarUVs(g, uvDensity, uvDensity);
    parts.push(xformPart(g, px, py, pz, rx, ry, rz));
  };

  const minDim = Math.min(w, h, d);
  const postT = Math.max(0.08, minDim * 0.115);
  const railH = Math.max(0.08, h * 0.115);
  const railD = Math.max(0.065, minDim * 0.085);
  const battenT = Math.max(0.045, minDim * 0.055);
  const battenW = Math.max(0.08, minDim * 0.095);

  const hw = w * 0.5;
  const hh = h * 0.5;
  const hd = d * 0.5;

  // 1. Recessed inner plank core (0.90w × 0.88h × 0.90d) for deep natural shadow relief
  addPlank(w * 0.90, h * 0.88, d * 0.90, 0, 0, 0);

  // 2. Four full-height vertical corner posts
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      addPlank(postT, h, postT, sx * (hw - postT * 0.5), 0, sz * (hd - postT * 0.5));
    }
  }

  // 3. Top & bottom perimeter lid/base rim rails (fitted cleanly between corner posts -> zero z-fight)
  const spanX = Math.max(0.1, w - postT * 2);
  const spanZ = Math.max(0.1, d - postT * 2);
  for (const sy of [-1, 1]) {
    const ryPos = sy * (hh - railH * 0.5);
    for (const sz of [-1, 1]) {
      addPlank(spanX, railH, railD, 0, ryPos, sz * (hd - railD * 0.5));
    }
    for (const sx of [-1, 1]) {
      addPlank(railD, railH, spanZ, sx * (hw - railD * 0.5), ryPos, 0);
    }
  }

  // 4. Top lid recessed transverse planking slats (adds crisp detail from 45° elevated camera!)
  const lidSlatY = hh - railH * 0.32;
  addPlank(battenW * 1.15, railH * 0.38, spanZ, -w * 0.17, lidSlatY, 0);
  addPlank(battenW * 1.15, railH * 0.38, spanZ, w * 0.17, lidSlatY, 0);

  // 5. Left & right side horizontal center framing battens + vertical cleat
  for (const sx of [-1, 1]) {
    const faceX = sx * (hw - battenT * 0.52);
    addPlank(battenT, battenW, spanZ, faceX, 0, 0);
    addPlank(battenT * 0.92, h - railH * 2, battenW * 0.85, faceX, 0, 0);
  }

  // 6. Front & back diagonal X-brace battens (slightly offset in Z at crossing to prevent z-fighting)
  const innerW = Math.max(0.15, w - postT * 2);
  const innerH = Math.max(0.15, h - railH * 2);
  const diagLen = Math.hypot(innerW, innerH) - 0.05;
  const diagAngle = Math.atan2(innerH, innerW);
  for (const sz of [-1, 1]) {
    const baseZ = sz * (hd - battenT * 0.62);
    addPlank(diagLen, battenW * 0.86, battenT * 0.78, 0, 0, baseZ - sz * 0.004, 0, 0, diagAngle);
    addPlank(diagLen, battenW * 0.86, battenT * 0.78, 0, 0, baseZ + sz * 0.004, 0, 0, -diagAngle);
  }

  // 7. Eight reinforced outer corner cap blocks (stepped heavy ordnance framing corners)
  const capW = postT * 1.12;
  const capH = railH * 0.82;
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      for (const sz of [-1, 1]) {
        addPlank(
          capW,
          capH,
          capW,
          sx * (hw - capW * 0.48),
          sy * (hh - capH * 0.48),
          sz * (hd - capW * 0.48)
        );
      }
    }
  }

  return mergePropParts(parts, { vertexColors: false, ensureUv1: true });
}

// ============================================================================
// 3. BEVELED NEW JERSEY F-SHAPE CONCRETE ROAD BARRIER (with Forklift Slots!)
// ============================================================================

/**
 * Builds an authentic beveled New Jersey F-shape precast concrete road barrier resting on `y = 0`,
 * centered along X (`[-length/2 .. +length/2]`), total width `0.82m` at base tapering up to a
 * `0.40m` upper stem and chamfered top cap (`height ≈ 1.09m`), with twin open forklift / drainage
 * notch slots along the bottom toe.
 * Generates normalized triplanar concrete UVs + `uv1` so concrete PBR maps wrap cleanly.
 */
export function buildJerseyBarrierGeometry(length = 3.2): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];

  const bevelSize = 0.015;
  const bevelThickness = 0.022;
  const extrudeDepth = Math.max(0.4, length - bevelThickness * 2);

  // Main continuous F-shape body from y = 0.11 up to y = 1.09 (taking bevelSize=0.015 into account).
  // 2D Shape X maps to barrier Z thickness after rotating +90° around Y.
  const bodyShape = new THREE.Shape();
  bodyShape.moveTo(-0.395, 0.125);
  bodyShape.lineTo(0.395, 0.125);
  bodyShape.lineTo(0.395, 0.155); // Lower shoulder above toe
  bodyShape.lineTo(0.215, 0.375); // Steep 55° New Jersey tire-deflection slope
  bodyShape.lineTo(0.185, 1.015); // Tapered upper concrete stem (0.40m outer width near y=0.95)
  bodyShape.lineTo(0.130, 1.075); // Chamfered concrete top cap (outer top at y=1.09)
  bodyShape.lineTo(-0.130, 1.075);
  bodyShape.lineTo(-0.185, 1.015);
  bodyShape.lineTo(-0.215, 0.375);
  bodyShape.lineTo(-0.395, 0.155);
  bodyShape.closePath();

  const mainBody = new THREE.ExtrudeGeometry(bodyShape, {
    depth: extrudeDepth,
    bevelEnabled: true,
    bevelThickness,
    bevelSize,
    bevelOffset: 0,
    bevelSegments: 2,
    curveSegments: 2
  });
  // Center extrusion along Z then rotate around Y so length runs along X [-length/2 .. +length/2].
  mainBody.translate(0, 0, -extrudeDepth * 0.5);
  mainBody.rotateY(Math.PI / 2);
  applyTriplanarUVs(mainBody, 0.22, 0.24);
  parts.push(mainBody);

  // Bottom vertical concrete foot blocks (y = 0..0.125) split into 3 pads to leave TWO genuine
  // open pass-through forklift / drainage notch tunnels under the barrier!
  const slotCenter = length * 0.245;
  const slotHalfW = 0.15; // 0.30m wide × 0.11m tall pass-through forklift slots
  const halfL = length * 0.5;
  const footSegments: Array<[number, number]> = [
    [-halfL, -slotCenter - slotHalfW],
    [-slotCenter + slotHalfW, slotCenter - slotHalfW],
    [slotCenter + slotHalfW, halfL]
  ];

  const toeShape = new THREE.Shape();
  toeShape.moveTo(-0.402, 0.008);
  toeShape.lineTo(0.402, 0.008);
  toeShape.lineTo(0.402, 0.122);
  toeShape.lineTo(-0.402, 0.122);
  toeShape.closePath();

  const toeBevel = 0.008;
  for (let i = 0; i < footSegments.length; i++) {
    const [x0, x1] = footSegments[i];
    const segLen = x1 - x0;
    const segCenter = (x0 + x1) * 0.5;
    const segDepth = Math.max(0.05, segLen - toeBevel * 2);
    const foot = new THREE.ExtrudeGeometry(toeShape, {
      depth: segDepth,
      bevelEnabled: true,
      bevelThickness: toeBevel,
      bevelSize: toeBevel,
      bevelOffset: 0,
      bevelSegments: 1,
      curveSegments: 1
    });
    foot.translate(0, 0, -segDepth * 0.5);
    foot.rotateY(Math.PI / 2);
    foot.translate(segCenter, 0, 0);
    applyTriplanarUVs(foot, 0.22, 0.24);
    parts.push(foot);
  }

  return mergePropParts(parts, { vertexColors: false, ensureUv1: true });
}

// ============================================================================
// 4. ARMORED TACTICAL HMMWV / HUMVEE (Single Merged Vertex-Colored 1-DC Mesh!)
// ============================================================================

/**
 * Builds a recognizable, high-detail wrecked military armored HMMWV (Humvee) resting on `y = 0`,
 * facing `+Z`, matching Sector 7's exact OBB collider footprint (`~2.4m × 2.1m × 4.8m`).
 * Single merged vertex-colored BufferGeometry -> 1 draw call via InstancedMesh!
 */
export function buildArmoredHumveeGeometry(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];

  // Multi-tone tactical military color palette
  const COL_ARMOR = 0x444e3c;      // Olive drab main armor plating
  const COL_ARMOR_DARK = 0x384131; // Weathered armor panels, fenders & hood trim
  const COL_CHASSIS = 0x2a3026;    // Underbody frame, intake louvers, door recesses
  const COL_TIRE = 0x1b1e22;       // Matte charcoal off-road rubber tires
  const COL_RIM = 0x464e44;        // Recessed dark-olive steel wheel rims
  const COL_STEEL = 0x5a6268;      // Metallic steel bullbar, hubcaps, turret pintle, step rails
  const COL_GLASS = 0x16242c;      // Dark reflective tinted armored ballistic glass
  const COL_AMBER = 0xd48a20;      // Amber front turn-signal lenses
  const COL_HEADLIGHT = 0xc6d0ca;  // Recessed headlight glass lenses
  const COL_TAILLIGHT = 0x94241e;  // Rear red military brake lights

  // --- A. Heavy Undercarriage Chassis, Axles & Step Rails ---
  parts.push(
    makeBox(1.86, 0.34, 4.46, 0, 0.62, 0.0, 0, 0, 0, COL_CHASSIS),
    // Front & rear solid axle tubes + differential pumpkins
    makeCyl(0.10, 0.10, 2.02, 12, 0, 0.47, 1.48, 0, 0, Math.PI / 2, COL_CHASSIS),
    makeCyl(0.10, 0.10, 2.02, 12, 0, 0.47, -1.48, 0, 0, Math.PI / 2, COL_CHASSIS),
    xformPart(new THREE.SphereGeometry(0.17, 12, 8), 0, 0.47, 1.48, 0, 0, 0, COL_CHASSIS),
    xformPart(new THREE.SphereGeometry(0.17, 12, 8), 0, 0.47, -1.48, 0, 0, 0, COL_CHASSIS)
  );

  // Side steel tubular step rails / rock sliders between front and rear wheels
  for (const sx of [-1, 1]) {
    parts.push(
      makeCyl(0.042, 0.042, 1.88, 10, sx * 1.12, 0.49, 0.0, Math.PI / 2, 0, 0, COL_STEEL),
      makeBox(0.24, 0.05, 0.12, sx * 0.98, 0.51, -0.68, 0, 0, 0, COL_CHASSIS),
      makeBox(0.24, 0.05, 0.12, sx * 0.98, 0.51, 0.68, 0, 0, 0, COL_CHASSIS)
    );
  }

  // --- B. Lower Armored Body Tub (Clear of Wheel Wells) ---
  parts.push(
    // Central main armored body beltline
    makeChamferedBox(2.14, 0.62, 2.28, 0.04, 1, 0, 1.04, -0.02, 0, 0, 0, COL_ARMOR),
    // Front engine bay inner tub between front wheels
    makeChamferedBox(1.52, 0.58, 1.38, 0.03, 1, 0, 1.02, 1.56, 0, 0, 0, COL_ARMOR_DARK),
    // Rear cargo lower tub between rear wheels
    makeChamferedBox(1.56, 0.60, 1.24, 0.03, 1, 0, 1.04, -1.68, 0, 0, 0, COL_ARMOR_DARK),
    // Full-width upper beltline shoulder armor above wheels
    makeChamferedBox(2.18, 0.24, 4.46, 0.035, 1, 0, 1.24, 0.02, 0, 0, 0, COL_ARMOR)
  );

  // --- C. Sloped Armored Hood, Intake Louver Grille, Headlights & Brush-Guard Bullbar ---
  // Sloped extruded hood side profile spanning z ∈ [+0.80 .. +2.28]
  const hoodShape = new THREE.Shape();
  hoodShape.moveTo(0.78, 1.26);
  hoodShape.lineTo(2.26, 1.24);
  hoodShape.lineTo(2.26, 1.33); // Slightly angled front hood lip
  hoodShape.lineTo(0.78, 1.44); // Higher cowl base near windshield
  hoodShape.closePath();
  const hoodExtrude = new THREE.ExtrudeGeometry(hoodShape, {
    depth: 1.76,
    bevelEnabled: true,
    bevelThickness: 0.035,
    bevelSize: 0.025,
    bevelSegments: 1
  });
  hoodExtrude.translate(0, 0, -0.88);
  hoodExtrude.rotateY(-Math.PI / 2); // Shape X -> +Z (front!), Shape Y -> +Y!
  parts.push(xformPart(hoodExtrude, 0, 0, 0, 0, 0, 0, COL_ARMOR));

  // Recessed hood air-intake louver grille with 5 dark angled slats
  parts.push(makeBox(0.78, 0.055, 0.52, 0, 1.39, 1.52, 0.075, 0, 0, COL_CHASSIS));
  for (let i = 0; i < 5; i++) {
    const lz = 1.34 + i * 0.09;
    parts.push(makeBox(0.68, 0.024, 0.048, 0, 1.425 - i * 0.006, lz, 0.28, 0, 0, COL_ARMOR_DARK));
  }

  // Front radiator grille housing + 7 iconic vertical HMMWV intake bars
  parts.push(makeBox(1.36, 0.40, 0.09, 0, 1.04, 2.28, 0, 0, 0, COL_TIRE));
  for (let i = -3; i <= 3; i++) {
    parts.push(makeBox(0.065, 0.36, 0.11, i * 0.18, 1.04, 2.30, 0, 0, 0, COL_ARMOR));
  }

  // Twin recessed circular headlight bezels + glass lenses + amber turn-signal lenses
  for (const sx of [-1, 1]) {
    parts.push(
      makeCyl(0.12, 0.12, 0.08, 16, sx * 0.78, 1.06, 2.28, Math.PI / 2, 0, 0, COL_CHASSIS),
      makeCyl(0.088, 0.088, 0.095, 16, sx * 0.78, 1.06, 2.29, Math.PI / 2, 0, 0, COL_HEADLIGHT),
      makeBox(0.14, 0.065, 0.07, sx * 0.94, 1.18, 2.27, 0, 0, 0, COL_AMBER)
    );
  }

  // Heavy steel front bumper + tubular brush-guard bullbar + tow shackles
  parts.push(
    makeChamferedBox(2.26, 0.20, 0.20, 0.025, 1, 0, 0.78, 2.38, 0, 0, 0, COL_STEEL),
    // Twin forged tow shackle mounts
    makeBox(0.10, 0.12, 0.14, -0.52, 0.78, 2.50, 0, 0, 0, COL_CHASSIS),
    makeBox(0.10, 0.12, 0.14, 0.52, 0.78, 2.50, 0, 0, 0, COL_CHASSIS),
    // Twin vertical brush-guard uprights + upper/lower crossbars
    makeBox(0.07, 0.56, 0.07, -0.46, 1.10, 2.43, -0.10, 0, 0, COL_STEEL),
    makeBox(0.07, 0.56, 0.07, 0.46, 1.10, 2.43, -0.10, 0, 0, COL_STEEL),
    makeCyl(0.032, 0.032, 1.98, 10, 0, 1.32, 2.41, 0, 0, Math.PI / 2, COL_STEEL),
    makeCyl(0.028, 0.028, 1.98, 10, 0, 1.04, 2.44, 0, 0, Math.PI / 2, COL_STEEL),
    makeBox(0.055, 0.34, 0.055, -0.96, 1.18, 2.42, 0, 0, 0, COL_STEEL),
    makeBox(0.055, 0.34, 0.055, 0.96, 1.18, 2.42, 0, 0, 0, COL_STEEL)
  );

  // --- D. Beveled Armored Cabin, Angled A-Pillars, Split Windshield & Slant-Back Rear Hatch ---
  // Armored roof plate (sits at y ≈ 2.02..2.11 so Sector 7's amber beacon bar at y=2.18, z=0 rests cleanly!)
  parts.push(
    makeChamferedBox(2.00, 0.14, 2.18, 0.035, 1, 0, 2.03, -0.34, 0, 0, 0, COL_ARMOR),
    // Inner cabin core behind recessed windows (gives solid dark interior depth)
    makeBox(1.88, 0.66, 2.14, 0, 1.66, -0.34, 0, 0, 0, COL_CHASSIS)
  );

  // Angled A-pillars + split armored ballistic windshield (z ≈ +0.76, tilted back ~18°)
  const wsTilt = -0.30;
  parts.push(
    // Windshield outer armor frame (left A-pillar, right A-pillar, center divider, top/bottom headers)
    makeBox(0.14, 0.72, 0.12, -0.93, 1.68, 0.74, wsTilt, 0, 0, COL_ARMOR),
    makeBox(0.14, 0.72, 0.12, 0.93, 1.68, 0.74, wsTilt, 0, 0, COL_ARMOR),
    makeBox(0.12, 0.70, 0.11, 0, 1.68, 0.74, wsTilt, 0, 0, COL_ARMOR),
    makeBox(1.98, 0.10, 0.12, 0, 2.00, 0.65, wsTilt, 0, 0, COL_ARMOR),
    makeBox(1.98, 0.10, 0.12, 0, 1.38, 0.84, wsTilt, 0, 0, COL_ARMOR),
    // Twin recessed dark reflective tinted split-windshield panes
    makeBox(0.76, 0.54, 0.045, -0.45, 1.69, 0.73, wsTilt, 0, 0, COL_GLASS),
    makeBox(0.76, 0.54, 0.045, 0.45, 1.69, 0.73, wsTilt, 0, 0, COL_GLASS)
  );

  // Side armored doors, B/C-pillars, recessed tinted armored side windows & external side mirrors
  for (const sx of [-1, 1]) {
    parts.push(
      // B-pillar (between front and rear doors) & C-pillar (rear cabin corner)
      makeBox(0.12, 0.68, 0.18, sx * 0.96, 1.67, -0.22, 0, 0, 0, COL_ARMOR),
      makeBox(0.12, 0.68, 0.24, sx * 0.96, 1.67, -1.32, 0, 0, 0, COL_ARMOR),
      // Top door header rail & lower window sill
      makeBox(0.10, 0.10, 2.08, sx * 0.97, 1.96, -0.34, 0, 0, 0, COL_ARMOR_DARK),
      // Front & rear recessed dark tinted side armored glass panes
      makeBox(0.05, 0.50, 0.78, sx * 0.95, 1.67, 0.26, 0, 0, 0, COL_GLASS),
      makeBox(0.05, 0.50, 0.82, sx * 0.95, 1.67, -0.78, 0, 0, 0, COL_GLASS),
      // Raised lower armored door skins with bolt-line shadow seam
      makeBox(0.08, 0.52, 0.92, sx * 1.08, 1.04, 0.26, 0, 0, 0, COL_ARMOR_DARK),
      makeBox(0.08, 0.52, 0.92, sx * 1.08, 1.04, -0.78, 0, 0, 0, COL_ARMOR_DARK),
      // Recessed door latches
      makeBox(0.04, 0.06, 0.14, sx * 1.12, 1.18, -0.02, 0, 0, 0, COL_CHASSIS),
      makeBox(0.04, 0.06, 0.14, sx * 1.12, 1.18, -1.06, 0, 0, 0, COL_CHASSIS),
      // Tactical side mirrors (bracket arm + rectangular mirror housing)
      makeBox(0.18, 0.035, 0.035, sx * 1.11, 1.56, 0.64, 0, 0, 0, COL_STEEL),
      makeBox(0.06, 0.24, 0.14, sx * 1.21, 1.58, 0.62, 0, sx * -0.18, 0, COL_STEEL)
    );
  }

  // Right-side military snorkel air intake stack along right A-pillar
  parts.push(
    makeCyl(0.055, 0.055, 0.82, 12, 1.08, 1.64, 0.78, -0.22, 0, 0, COL_CHASSIS),
    makeCyl(0.09, 0.065, 0.12, 12, 1.08, 2.05, 0.68, 0, 0, 0, COL_CHASSIS)
  );

  // Iconic angled slant-back rear cargo hatch (sloping cleanly from roof z=-1.38 down to tailgate z=-2.26)
  const slantShape = new THREE.Shape();
  slantShape.moveTo(-2.26, 1.26);
  slantShape.lineTo(-1.34, 1.26);
  slantShape.lineTo(-1.34, 2.04);
  slantShape.lineTo(-1.46, 2.04);
  slantShape.lineTo(-2.26, 1.36);
  slantShape.closePath();
  const slantExtrude = new THREE.ExtrudeGeometry(slantShape, {
    depth: 1.92,
    bevelEnabled: true,
    bevelThickness: 0.03,
    bevelSize: 0.02,
    bevelSegments: 1
  });
  slantExtrude.translate(0, 0, -0.96);
  slantExtrude.rotateY(-Math.PI / 2);
  parts.push(xformPart(slantExtrude, 0, 0, 0, 0, 0, 0, COL_ARMOR));

  // Slant-back raised armor hatch stiffener ribs + rear armored bumper + red tail lights
  parts.push(
    makeBox(1.36, 0.055, 0.88, 0, 1.72, -1.86, -0.70, 0, 0, COL_ARMOR_DARK),
    makeChamferedBox(2.20, 0.20, 0.18, 0.02, 1, 0, 0.78, -2.32, 0, 0, 0, COL_STEEL),
    makeBox(0.18, 0.10, 0.06, -0.88, 1.08, -2.28, 0, 0, 0, COL_TAILLIGHT),
    makeBox(0.18, 0.10, 0.06, 0.88, 1.08, -2.28, 0, 0, 0, COL_TAILLIGHT),
    // Rear jerry-can / stowage rack detail on tailgate
    makeChamferedBox(0.38, 0.42, 0.18, 0.02, 1, 0.46, 1.08, -2.32, 0, 0, 0, COL_ARMOR_DARK)
  );

  // --- E. Roof-Mounted Circular Armored Turret Ring (20-seg) & Gun Shield Plate ---
  // Centered at z = -0.74 so Sector 7's amber beacon bar at (z = 0, y = 2.18) sits cleanly in front!
  const turretZ = -0.74;
  parts.push(
    makeCyl(0.48, 0.52, 0.12, 20, 0, 2.15, turretZ, 0, 0, 0, COL_ARMOR_DARK),
    makeCyl(0.37, 0.37, 0.14, 20, 0, 2.16, turretZ, 0, 0, 0, COL_CHASSIS),
    // Angled armored turret gun shield plate with weapon port notch (wings angled back around ring)
    makeBox(0.30, 0.38, 0.055, -0.22, 2.34, turretZ + 0.36, -0.14, -0.26, 0, COL_ARMOR),
    makeBox(0.30, 0.38, 0.055, 0.22, 2.34, turretZ + 0.36, -0.14, 0.26, 0, COL_ARMOR),
    makeBox(0.24, 0.16, 0.055, 0, 2.24, turretZ + 0.40, -0.14, 0, 0, COL_ARMOR),
    // Steel turret weapon pintle cradle
    makeCyl(0.036, 0.044, 0.28, 10, 0, 2.34, turretZ + 0.28, 0, 0, 0, COL_STEEL),
    makeBox(0.14, 0.08, 0.22, 0, 2.48, turretZ + 0.32, 0, 0, 0, COL_STEEL)
  );

  // --- F. Four 20-Segment Off-Road Tires, Wheel Rims, Hubcaps & Flared Fender Arches ---
  const wheelPositions: Array<[number, number]> = [
    [-1.04, 1.48],
    [1.04, 1.48],
    [-1.04, -1.48],
    [1.04, -1.48]
  ];
  for (const [wx, wz] of wheelPositions) {
    const sx = Math.sign(wx);
    // Chunky beveled matte-black rubber tire (main tread + stepped inner/outer sidewalls)
    parts.push(
      makeCyl(0.47, 0.47, 0.28, 20, wx, 0.47, wz, 0, 0, Math.PI / 2, COL_TIRE),
      makeCyl(0.425, 0.425, 0.36, 20, wx, 0.47, wz, 0, 0, Math.PI / 2, COL_TIRE),
      // Recessed dark-olive steel wheel rim
      makeCyl(0.26, 0.26, 0.378, 20, wx, 0.47, wz, 0, 0, Math.PI / 2, COL_RIM),
      // Lug ring & protruding metallic hubcap (outer side)
      makeCyl(0.175, 0.175, 0.05, 12, wx + sx * 0.178, 0.47, wz, 0, 0, Math.PI / 2, COL_CHASSIS),
      makeCyl(0.105, 0.115, 0.065, 12, wx + sx * 0.195, 0.47, wz, 0, 0, Math.PI / 2, COL_STEEL),
      // Flared trapezoidal fender wheel arch (top flat lip + front & rear angled flare cheeks)
      makeBox(0.32, 0.08, 0.72, sx * 1.12, 1.12, wz, 0, 0, 0, COL_ARMOR_DARK),
      makeBox(0.30, 0.08, 0.46, sx * 1.12, 0.94, wz + 0.50, 0.82, 0, 0, COL_ARMOR_DARK),
      makeBox(0.30, 0.08, 0.46, sx * 1.12, 0.94, wz - 0.50, -0.82, 0, 0, COL_ARMOR_DARK)
    );
  }

  return mergePropParts(parts, { vertexColors: true, ensureUv1: false });
}

// ============================================================================
// 5. CLINICAL HOSPITAL GURNEY / STRETCHER (Single Merged Vertex-Colored 1-DC Mesh!)
// ============================================================================

/**
 * Builds a detailed clinical hospital stretcher/gurney resting on `y = 0`, aligned along X
 * (`~2.2m` long × `~0.92m` wide), matching Ward 5's exact waist-high cover collider footprint.
 * Includes 4 tubular stainless-steel legs with 16-seg swivel caster wheels, lower O2 storage tray
 * + 16-seg green medical oxygen tank, beveled steel deck + cushioned contoured mattress & pillow,
 * sculpted tubular side safety rails, curved end push-handles, and a tall chrome IV drip pole!
 */
export function buildHospitalGurneyGeometry(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];

  const COL_STEEL = 0x9eb0b8;      // Brushed stainless-steel frame, legs & side rails
  const COL_CHROME = 0xc8d4da;     // Polished chrome IV pole & stanchions
  const COL_DARK_METAL = 0x56646c; // Caster forks, brackets & undercarriage crossbars
  const COL_RUBBER = 0x1e2226;     // Caster tire treads, corner wall-bumpers, handle grips
  const COL_MATTRESS = 0xd2dfdc;   // Clinical vinyl mattress pad
  const COL_PILLOW = 0xe4eeec;     // Raised ergonomic headrest cushion
  const COL_STRAP = 0x445058;      // Restraint strap across mattress
  const COL_O2_GREEN = 0x268854;   // Clinical medical oxygen bottle green
  const COL_BRASS = 0xc6a444;      // O2 regulator brass valve assembly
  const COL_SALINE = 0x8ad0da;     // Hanging IV fluid pouch

  // --- A. Four Tubular Stainless-Steel Legs & 16-seg Swivel Caster Wheels ---
  const legCoords: Array<[number, number]> = [
    [-0.86, -0.35],
    [0.86, -0.35],
    [-0.86, 0.35],
    [0.86, 0.35]
  ];
  for (const [lx, lz] of legCoords) {
    parts.push(
      // 16-seg swivel caster rubber wheel + inner steel hub
      makeCyl(0.075, 0.075, 0.042, 16, lx, 0.075, lz, Math.PI / 2, 0, 0, COL_RUBBER),
      makeCyl(0.042, 0.042, 0.048, 12, lx, 0.075, lz, Math.PI / 2, 0, 0, COL_STEEL),
      // Caster swivel fork & brake pedal tab
      makeBox(0.06, 0.085, 0.068, lx, 0.13, lz, 0, 0, 0, COL_DARK_METAL),
      // Vertical stainless tubular leg post
      makeCyl(0.026, 0.026, 0.56, 12, lx, 0.44, lz, 0, 0, 0, COL_STEEL)
    );
  }

  // Lower tubular cross-bracing chassis frame connecting all 4 legs
  parts.push(
    makeCyl(0.020, 0.020, 1.72, 10, 0, 0.26, -0.35, 0, 0, Math.PI / 2, COL_DARK_METAL),
    makeCyl(0.020, 0.020, 1.72, 10, 0, 0.26, 0.35, 0, 0, Math.PI / 2, COL_DARK_METAL),
    makeCyl(0.020, 0.020, 0.70, 10, -0.86, 0.26, 0, Math.PI / 2, 0, 0, COL_DARK_METAL),
    makeCyl(0.020, 0.020, 0.70, 10, 0.86, 0.26, 0, Math.PI / 2, 0, 0, COL_DARK_METAL),
    // Central hydraulic lift cylinder column
    makeCyl(0.055, 0.062, 0.42, 14, 0, 0.50, 0, 0, 0, 0, COL_DARK_METAL),
    makeCyl(0.036, 0.036, 0.22, 12, 0, 0.64, 0, 0, 0, 0, COL_CHROME)
  );

  // --- B. Lower Oxygen-Tank Storage Tray & Curved Horizontal 16-seg Medical O2 Bottle ---
  parts.push(
    makeChamferedBox(1.48, 0.038, 0.62, 0.01, 1, 0, 0.285, 0, 0, 0, 0, COL_DARK_METAL),
    // Tray raised perimeter lip rails
    makeBox(1.48, 0.045, 0.022, 0, 0.315, -0.30, 0, 0, 0, COL_STEEL),
    makeBox(1.48, 0.045, 0.022, 0, 0.315, 0.30, 0, 0, 0, COL_STEEL),
    makeBox(0.022, 0.045, 0.60, -0.73, 0.315, 0, 0, 0, 0, COL_STEEL),
    makeBox(0.022, 0.045, 0.60, 0.73, 0.315, 0, 0, 0, 0, COL_STEEL),
    // Twin O2 tank cradle saddles
    makeBox(0.05, 0.06, 0.20, -0.40, 0.32, 0.05, 0, 0, 0, COL_RUBBER),
    makeBox(0.05, 0.06, 0.20, 0.02, 0.32, 0.05, 0, 0, 0, COL_RUBBER),
    // Horizontal 16-seg green medical O2 cylinder + hemispherical shoulder + brass regulator
    makeCyl(0.082, 0.082, 0.60, 16, -0.20, 0.39, 0.05, 0, 0, Math.PI / 2, COL_O2_GREEN),
    xformPart(new THREE.SphereGeometry(0.082, 16, 8), 0.10, 0.39, 0.05, 0, 0, 0, COL_O2_GREEN),
    makeCyl(0.028, 0.032, 0.09, 10, 0.20, 0.39, 0.05, 0, 0, Math.PI / 2, COL_BRASS),
    makeCyl(0.038, 0.038, 0.025, 12, 0.23, 0.43, 0.05, Math.PI / 2, 0, 0, COL_BRASS)
  );

  // --- C. Beveled Perimeter Steel Deck Frame, Corner Bumpers & Contoured Cushioned Mattress ---
  parts.push(
    makeChamferedBox(2.14, 0.075, 0.88, 0.018, 1, 0, 0.74, 0, 0, 0, 0, COL_STEEL),
    // Cushioned contoured vinyl mattress (generous bevel for soft padded silhouette)
    makeChamferedBox(2.02, 0.165, 0.80, 0.042, 2, 0, 0.86, 0, 0, 0, 0, COL_MATTRESS),
    // Raised contoured headrest / clinical pillow at head end (x = -0.72)
    makeChamferedBox(0.42, 0.095, 0.62, 0.034, 2, -0.72, 0.965, 0, 0, 0, -0.14, COL_PILLOW),
    // Patient restraint belt strap across mid-mattress
    makeBox(0.09, 0.175, 0.82, 0.16, 0.862, 0, 0, 0, 0, COL_STRAP),
    makeBox(0.11, 0.03, 0.09, 0.16, 0.955, 0, 0, 0, 0, COL_CHROME)
  );

  // Four round rubber corner wall-bumper rollers
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      parts.push(makeCyl(0.058, 0.058, 0.046, 12, sx * 1.05, 0.74, sz * 0.42, 0, 0, 0, COL_RUBBER));
    }
  }

  // --- D. Sculpted Tubular Side Safety Rails (Both Sides z = ±0.445) ---
  for (const sz of [-1, 1]) {
    const rz = sz * 0.445;
    // Sculpted arched tubular top safety rail dropping cleanly into deck mounts
    parts.push(
      makeTube(
        [
          [-0.78, 0.76, rz],
          [-0.72, 1.09, rz],
          [-0.36, 1.12, rz],
          [0.36, 1.12, rz],
          [0.72, 1.09, rz],
          [0.78, 0.76, rz]
        ],
        0.018,
        18,
        8,
        COL_STEEL
      ),
      // Mid horizontal stiffening rail
      makeCyl(0.012, 0.012, 1.48, 8, 0, 0.94, rz, 0, 0, Math.PI / 2, COL_CHROME)
    );
    // Four vertical tubular safety stanchions per side
    for (const sx of [-0.54, -0.18, 0.18, 0.54]) {
      parts.push(makeCyl(0.012, 0.012, 0.35, 8, sx, 0.935, rz, 0, 0, 0, COL_CHROME));
    }
  }

  // --- E. Curved Tubular End Push-Handles (Head & Foot Ends) ---
  for (const sx of [-1, 1]) {
    const ex = sx * 1.06;
    const outX = sx * 1.12;
    parts.push(
      makeTube(
        [
          [ex, 0.76, -0.32],
          [outX, 1.01, -0.30],
          [outX, 1.04, 0],
          [outX, 1.01, 0.30],
          [ex, 0.76, 0.32]
        ],
        0.017,
        14,
        8,
        COL_STEEL
      ),
      // Dark rubber grip sleeve along center of push handle
      makeCyl(0.022, 0.022, 0.44, 8, outX, 1.035, 0, Math.PI / 2, 0, 0, COL_RUBBER)
    );
  }

  // --- F. Tall Chrome IV Drip Pole with Curved Hook Top & Saline Bag ---
  const ivX = -0.96;
  const ivZ = -0.38;
  parts.push(
    makeCyl(0.024, 0.028, 0.10, 10, ivX, 0.79, ivZ, 0, 0, 0, COL_DARK_METAL),
    makeCyl(0.015, 0.015, 0.62, 10, ivX, 1.10, ivZ, 0, 0, 0, COL_CHROME),
    makeCyl(0.022, 0.022, 0.05, 10, ivX, 1.40, ivZ, 0, 0, 0, COL_RUBBER),
    makeCyl(0.010, 0.010, 0.52, 10, ivX, 1.66, ivZ, 0, 0, 0, COL_CHROME),
    // Dual curved IV hook arms at top of pole
    makeTube(
      [
        [ivX, 1.91, ivZ],
        [ivX + 0.05, 1.96, ivZ + 0.04],
        [ivX + 0.10, 1.93, ivZ + 0.07],
        [ivX + 0.09, 1.88, ivZ + 0.06]
      ],
      0.007,
      10,
      6,
      COL_CHROME
    ),
    makeTube(
      [
        [ivX, 1.91, ivZ],
        [ivX - 0.05, 1.96, ivZ - 0.04],
        [ivX - 0.10, 1.93, ivZ - 0.07],
        [ivX - 0.09, 1.88, ivZ - 0.06]
      ],
      0.007,
      10,
      6,
      COL_CHROME
    ),
    // Small hanging clinical IV saline pouch
    makeChamferedBox(0.075, 0.14, 0.032, 0.01, 1, ivX + 0.09, 1.79, ivZ + 0.06, 0, 0.4, 0, COL_SALINE)
  );

  return mergePropParts(parts, { vertexColors: true, ensureUv1: false });
}

// ============================================================================
// 6. PRESSURIZED BIO-HAZARD CRYO CANISTER (24-seg Dome + Valve Wheel + Collars)
// ============================================================================

/**
 * Builds a smooth 24-segment pressurized bio-hazard / oxygen canister resting on `y = 0`,
 * spanning `y ∈ [0, height + ~0.11]` (drop-in replacement for Ward 5's `canisterGeom`).
 * Features a heavy protective foot ring, twin banded steel containment collars, hemispherical dome
 * cap, threaded neck collar, pressure-valve handwheel with spokes, side gauge boss, and guard bails.
 */
export function buildBioCanisterGeometry(
  radius = 0.34,
  height = 1.08
): THREE.BufferGeometry {
  const r = radius;
  const h = height;
  const segs = 24;

  // Main body height up to dome equator (~70% of nominal height), leaving clean room for neck collar
  const domeStartY = h * 0.70;
  const domeRadiusY = h * 0.215; // Dome rises from 0.70h to ~0.91h

  const pts: THREE.Vector2[] = [
    // Heavy protective foot ring
    new THREE.Vector2(0.001, 0.016),
    new THREE.Vector2(r * 0.88, 0.016),
    new THREE.Vector2(r * 0.90, 0.0),
    new THREE.Vector2(r * 1.04, 0.0),
    new THREE.Vector2(r * 1.05, 0.068),
    new THREE.Vector2(r * 0.98, 0.082),
    // Lower cylindrical wall
    new THREE.Vector2(r * 0.95, 0.092),
    new THREE.Vector2(r * 0.95, h * 0.24),
    // Lower steel containment collar band
    new THREE.Vector2(r * 1.035, h * 0.252),
    new THREE.Vector2(r * 1.035, h * 0.312),
    new THREE.Vector2(r * 0.95, h * 0.324),
    // Mid pressure-vessel wall
    new THREE.Vector2(r * 0.95, h * 0.54),
    // Upper steel containment collar band
    new THREE.Vector2(r * 1.035, h * 0.552),
    new THREE.Vector2(r * 1.035, h * 0.612),
    new THREE.Vector2(r * 0.95, h * 0.624),
    new THREE.Vector2(r * 0.95, domeStartY)
  ];

  // Smooth 7-step hemispherical dome cap curving cleanly to neck radius
  const domeSteps = 7;
  for (let s = 1; s <= domeSteps; s++) {
    const t = s / domeSteps;
    const angle = t * (Math.PI * 0.43); // Up to ~77° so neck meets cleanly at r * 0.22
    const dr = Math.cos(angle) * r * 0.95;
    const dy = domeStartY + Math.sin(angle) * domeRadiusY;
    pts.push(new THREE.Vector2(Math.max(r * 0.22, dr), dy));
  }

  // Threaded neck collar & top flange boss (strictly monotonic Y up to h)
  const neckBaseY = domeStartY + Math.sin(Math.PI * 0.43) * domeRadiusY;
  const neckRem = Math.max(0.05, h - neckBaseY);
  pts.push(
    new THREE.Vector2(r * 0.30, neckBaseY + neckRem * 0.14),
    new THREE.Vector2(r * 0.34, neckBaseY + neckRem * 0.32),
    new THREE.Vector2(r * 0.34, neckBaseY + neckRem * 0.68),
    new THREE.Vector2(r * 0.26, neckBaseY + neckRem * 0.80),
    new THREE.Vector2(r * 0.26, h),
    new THREE.Vector2(0.001, h)
  );

  const vessel = new THREE.LatheGeometry(pts, segs);

  // Top pressure-valve stem, circular handwheel torus + 4 spokes, gauge dial & twin guard handles
  const valveWheelY = h + 0.088;
  const parts: THREE.BufferGeometry[] = [
    vessel,
    makeCyl(0.028, 0.036, 0.095, 12, 0, h + 0.046, 0),
    xformPart(
      new THREE.TorusGeometry(r * 0.34, 0.017, 10, 20),
      0,
      valveWheelY,
      0,
      Math.PI / 2,
      0,
      0
    ),
    makeCyl(0.011, 0.011, r * 0.66, 8, 0, valveWheelY, 0, 0, 0, Math.PI / 2),
    makeCyl(0.011, 0.011, r * 0.66, 8, 0, valveWheelY, 0, Math.PI / 2, 0, 0),
    // Side pressure gauge dial housing on neck
    makeCyl(0.044, 0.044, 0.032, 12, r * 0.36, neckBaseY + 0.05, 0, 0, 0, Math.PI / 2),
    // Twin curved protective valve-guard handles flanking the dome shoulder
    makeTube(
      [
        [r * 0.52, domeStartY + domeRadiusY * 0.62, -0.06],
        [r * 0.56, h + 0.09, -0.05],
        [r * 0.56, h + 0.09, 0.05],
        [r * 0.52, domeStartY + domeRadiusY * 0.62, 0.06]
      ],
      0.016,
      10,
      8
    ),
    makeTube(
      [
        [-r * 0.52, domeStartY + domeRadiusY * 0.62, -0.06],
        [-r * 0.56, h + 0.09, -0.05],
        [-r * 0.56, h + 0.09, 0.05],
        [-r * 0.52, domeStartY + domeRadiusY * 0.62, 0.06]
      ],
      0.016,
      10,
      8
    )
  ];

  return mergePropParts(parts, { vertexColors: false, ensureUv1: true });
}

// ============================================================================
// 7. PROCEDURAL BRUSHED TACTICAL METAL / CANVAS PICKUP TEXTURE (256x256)
// ============================================================================

/**
 * Generates a crisp 256×256 procedural brushed tactical metal & ballistic canvas micro-texture.
 * Luminance is centered high (`~224–246`) so vertex-colored pickup archetypes retain true, vivid
 * military & UI indicator tones while gaining realistic machined surface micro-detail up close.
 */
export function createPickupSurfaceTexture(): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');

  if (ctx) {
    // High-value neutral brushed alloy base so vertex colors multiply cleanly
    ctx.fillStyle = '#e5e9ed';
    ctx.fillRect(0, 0, size, size);

    // Deterministic pseudo-random helper so texture is 100% consistent across runs
    let seed = 172941;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };

    // Fine directional brushed anodized grain
    for (let y = 0; y < size; y++) {
      const shade = 216 + Math.floor(rand() * 34);
      const alpha = 0.22 + rand() * 0.24;
      ctx.fillStyle = `rgba(${shade}, ${shade + 2}, ${shade + 4}, ${alpha.toFixed(3)})`;
      ctx.fillRect(0, y, size, 1);
    }

    // Ballistic ripstop canvas micro-weave cross-hatch
    ctx.fillStyle = 'rgba(28, 36, 44, 0.045)';
    for (let i = 0; i < size; i += 4) {
      ctx.fillRect(i, 0, 1, size);
      ctx.fillRect(0, i, size, 1);
    }

    // Subtle machined micro-scratches & highlight streaks
    for (let s = 0; s < 96; s++) {
      const sx = rand() * size;
      const sy = rand() * size;
      const len = 10 + rand() * 36;
      const bright = rand() > 0.42;
      ctx.strokeStyle = bright ? 'rgba(255, 255, 255, 0.14)' : 'rgba(24, 30, 36, 0.09)';
      ctx.lineWidth = 0.8 + rand() * 0.7;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(sx + len, sy + (rand() - 0.5) * 4);
      ctx.stroke();
    }

    // Subtle micro-stipple powder-coat grit
    for (let n = 0; n < 700; n++) {
      const nx = Math.floor(rand() * size);
      const ny = Math.floor(rand() * size);
      const v = rand() > 0.5 ? 255 : 40;
      ctx.fillStyle = `rgba(${v}, ${v}, ${v}, 0.075)`;
      ctx.fillRect(nx, ny, 2, 2);
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2, 2);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

// ============================================================================
// 8. HIGH-DETAIL MILITARY RESOURCE DROPS / PICKUPS (1 Merged 1-DC Mesh Each!)
// ============================================================================

/**
 * 1. Supply Cache — Heavy-duty chamfered Pelican/military tactical footlocker with reinforced
 * corner bumpers, ribbed structural lid, twin recessed steel hinge clasps, side fold-down steel
 * carry handles, embossed crimson cross on a white badge plate, and a sleek 32-seg ground ring.
 */
export function buildSupplyCachePickupGeometry(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];

  const COL_OLIVE = 0x4b5c43;
  const COL_LID = 0x262d33;
  const COL_RIB = 0x343d46;
  const COL_BUMPER = 0x1b2026;
  const COL_STEEL = 0xa2acb6;
  const COL_BADGE = 0xe8eff2;
  const COL_CROSS = 0xea362a;
  const COL_RING = 0x52ff88;

  // Main chamfered footlocker lower case + black weather-seal gasket + chamfered lid
  parts.push(
    makeChamferedBox(0.74, 0.28, 0.46, 0.022, 1, 0, 0.22, 0, 0, 0, 0, COL_OLIVE),
    makeBox(0.755, 0.022, 0.475, 0, 0.365, 0, 0, 0, 0, COL_BUMPER),
    makeChamferedBox(0.78, 0.088, 0.50, 0.020, 1, 0, 0.415, 0, 0, 0, 0, COL_LID)
  );

  // Structural stiffening lid ribs flanking the center badge plate
  for (const rx of [-0.31, -0.22, 0.22, 0.31]) {
    parts.push(makeBox(0.036, 0.022, 0.44, rx, 0.464, 0, 0, 0, 0, COL_RIB));
  }
  // Side vertical reinforcement ribs on lower tub
  for (const rx of [-0.26, 0, 0.26]) {
    parts.push(makeBox(0.034, 0.22, 0.474, rx, 0.22, 0, 0, 0, 0, 0x3f4e38));
  }

  // Eight reinforced molded corner bumpers (top lid & bottom corners)
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      parts.push(
        makeChamferedBox(0.095, 0.095, 0.095, 0.015, 1, sx * 0.345, 0.11, sz * 0.205, 0, 0, 0, COL_BUMPER),
        makeChamferedBox(0.10, 0.088, 0.10, 0.015, 1, sx * 0.36, 0.415, sz * 0.22, 0, 0, 0, COL_BUMPER)
      );
    }
  }

  // Twin recessed steel compression hinge clasps on BOTH front & rear faces
  for (const sz of [-1, 1]) {
    for (const cx of [-0.20, 0.20]) {
      parts.push(
        makeBox(0.082, 0.145, 0.028, cx, 0.36, sz * 0.242, 0, 0, 0, COL_BUMPER),
        makeBox(0.052, 0.118, 0.042, cx, 0.36, sz * 0.248, 0, 0, 0, COL_STEEL),
        makeBox(0.064, 0.026, 0.052, cx, 0.30, sz * 0.254, 0, 0, 0, COL_STEEL)
      );
    }
  }

  // Side fold-down steel carry handles on left & right ends
  for (const sx of [-1, 1]) {
    const hx = sx * 0.375;
    const outX = sx * 0.425;
    parts.push(
      makeBox(0.032, 0.04, 0.036, hx, 0.28, -0.09, 0, 0, 0, COL_BUMPER),
      makeBox(0.032, 0.04, 0.036, hx, 0.28, 0.09, 0, 0, 0, COL_BUMPER),
      makeTube(
        [
          [hx, 0.28, -0.09],
          [outX, 0.23, -0.08],
          [outX, 0.21, 0],
          [outX, 0.23, 0.08],
          [hx, 0.28, 0.09]
        ],
        0.012,
        10,
        8,
        COL_STEEL
      )
    );
  }

  // Embossed crimson medical/ordnance cross on a white recessed badge plate
  parts.push(
    makeBox(0.28, 0.014, 0.28, 0, 0.460, 0, 0, 0, 0, COL_BUMPER),
    makeBox(0.245, 0.018, 0.245, 0, 0.466, 0, 0, 0, 0, COL_BADGE),
    makeBox(0.185, 0.022, 0.058, 0, 0.478, 0, 0, 0, 0, COL_CROSS),
    makeBox(0.058, 0.022, 0.185, 0, 0.478, 0, 0, 0, 0, COL_CROSS)
  );

  // Sleek flat 32-segment slim ground holo-ring
  parts.push(...makeFlatHoloRing(0.46, 0.53, 0.03, COL_RING, 32));

  return mergePropParts(parts, { vertexColors: true, ensureUv1: false });
}

/**
 * 2. Tactical Ammo Can — Authentic military M2A1 5.56/7.62 steel ammo box with beveled hinged lid,
 * raised top wire carry handle, front clamping latch assembly, stamped side stiffening ribs,
 * metallic brass stencil trim + 4 smooth brass cartridge tips in a recessed top bandolier clip,
 * and a sleek 32-seg gold ground ring.
 */
export function buildAmmoCanPickupGeometry(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];

  const COL_OLIVE = 0x556340;
  const COL_OLIVE_DARK = 0x3c462d;
  const COL_OLIVE_RIB = 0x64744c;
  const COL_STEEL = 0x8e98a0;
  const COL_DARK = 0x22272c;
  const COL_STENCIL = 0xe8bc34;
  const COL_BRASS = 0xf4c83e;
  const COL_COPPER = 0xd97d36;
  const COL_RING = 0xffd23a;

  // Main stamped-steel M2A1 ammo can body + bottom rolled seam lip + beveled hinged lid
  parts.push(
    makeChamferedBox(0.50, 0.26, 0.26, 0.016, 1, 0, 0.19, 0, 0, 0, 0, COL_OLIVE),
    makeBox(0.515, 0.024, 0.275, 0, 0.068, 0, 0, 0, 0, COL_OLIVE_DARK),
    makeChamferedBox(0.53, 0.054, 0.285, 0.012, 1, 0, 0.342, 0, 0, 0, 0, COL_OLIVE_DARK)
  );

  // Stamped side stiffening ribs + metallic brass ordnance stencil trim on both long faces
  for (const sz of [-1, 1]) {
    for (const rx of [-0.15, 0, 0.15]) {
      parts.push(makeBox(0.028, 0.19, 0.014, rx, 0.19, sz * 0.132, 0, 0, 0, COL_OLIVE_RIB));
    }
    // Bold military brass stencil identification stripe
    parts.push(makeBox(0.38, 0.044, 0.012, 0, 0.215, sz * 0.134, 0, 0, 0, COL_STENCIL));
  }

  // Rear lid hinge knuckles (-X end)
  parts.push(
    makeCyl(0.018, 0.018, 0.06, 10, -0.265, 0.335, -0.065, Math.PI / 2, 0, 0, COL_DARK),
    makeCyl(0.018, 0.018, 0.06, 10, -0.265, 0.335, 0.065, Math.PI / 2, 0, 0, COL_DARK)
  );

  // Authentic front draw-clamping latch assembly (+X end)
  parts.push(
    makeBox(0.036, 0.055, 0.11, 0.266, 0.32, 0, 0, 0, 0, COL_OLIVE_DARK),
    makeBox(0.028, 0.135, 0.088, 0.274, 0.23, 0, 0, 0, -0.14, COL_STEEL),
    makeBox(0.038, 0.028, 0.10, 0.282, 0.165, 0, 0, 0, 0, COL_DARK)
  );

  // Raised top wire carry handle along the rear-center spine of the lid
  parts.push(
    makeBox(0.03, 0.022, 0.03, -0.13, 0.376, -0.055, 0, 0, 0, COL_DARK),
    makeBox(0.03, 0.022, 0.03, 0.13, 0.376, -0.055, 0, 0, 0, COL_DARK),
    makeTube(
      [
        [-0.13, 0.375, -0.055],
        [-0.11, 0.445, -0.055],
        [0, 0.455, -0.055],
        [0.11, 0.445, -0.055],
        [0.13, 0.375, -0.055]
      ],
      0.011,
      12,
      8,
      COL_STEEL
    ),
    makeCyl(0.016, 0.016, 0.12, 10, 0, 0.452, -0.055, 0, 0, Math.PI / 2, COL_DARK)
  );

  // Recessed top bandolier clip tray + 4 visible smooth 14-seg brass cartridges with copper tips!
  parts.push(makeBox(0.32, 0.022, 0.072, 0, 0.378, 0.058, 0, 0, 0, COL_DARK));
  for (let i = 0; i < 4; i++) {
    const cx = -0.105 + i * 0.07;
    // Cartridges angled nicely upward/forward in clip so gleaming brass & copper tips read from 45°!
    parts.push(
      makeCyl(0.015, 0.016, 0.076, 14, cx, 0.415, 0.052, 0.32, 0, 0, COL_BRASS),
      makeCyl(0.002, 0.014, 0.038, 14, cx, 0.468, 0.069, 0.32, 0, 0, COL_COPPER)
    );
  }

  // Sleek flat 32-segment slim gold ground holo-ring
  parts.push(...makeFlatHoloRing(0.45, 0.52, 0.03, COL_RING, 32));

  return mergePropParts(parts, { vertexColors: true, ensureUv1: false });
}

/**
 * 3. Trauma Medkit — Contoured hard-shell EMT trauma case with rounded corner guards, molded arched
 * carrying handle, recessed twin latches, embossed white/crimson medical cross on a beveled top
 * panel, and a sleek 32-seg emerald ground ring.
 */
export function buildMedkitPickupGeometry(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];

  const COL_SHELL = 0xe2eaee;
  const COL_PANEL = 0xf2f7f9;
  const COL_GUARD = 0x283138;
  const COL_CROSS = 0xe83228;
  const COL_LATCH = 0xcc2e26;
  const COL_PIN = 0x9aa6b0;
  const COL_RING = 0x2ce67a;

  // Contoured hard-shell EMT clamshell case with generous rounded bevels + perimeter gasket seal
  parts.push(
    makeChamferedBox(0.44, 0.24, 0.34, 0.032, 2, 0, 0.185, 0, 0, 0, 0, COL_SHELL),
    makeBox(0.448, 0.020, 0.348, 0, 0.195, 0, 0, 0, 0, COL_GUARD)
  );

  // Molded dark polymer corner bumper guards (4 bottom + 4 top corners)
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      parts.push(
        makeChamferedBox(0.075, 0.072, 0.075, 0.014, 1, sx * 0.195, 0.095, sz * 0.145, 0, 0, 0, COL_GUARD),
        makeChamferedBox(0.072, 0.062, 0.072, 0.014, 1, sx * 0.195, 0.275, sz * 0.145, 0, 0, 0, COL_GUARD)
      );
    }
  }

  // Molded arched carrying handle on the front spine (keeps the bold top cross 100% unobstructed!)
  parts.push(
    makeBox(0.038, 0.044, 0.036, -0.095, 0.215, 0.175, 0, 0, 0, COL_GUARD),
    makeBox(0.038, 0.044, 0.036, 0.095, 0.215, 0.175, 0, 0, 0, COL_GUARD),
    makeTube(
      [
        [-0.095, 0.215, 0.178],
        [-0.085, 0.245, 0.242],
        [0, 0.255, 0.252],
        [0.085, 0.245, 0.242],
        [0.095, 0.215, 0.178]
      ],
      0.017,
      12,
      8,
      COL_CROSS
    )
  );

  // Recessed twin crimson snap latches on rear/front edges
  for (const lx of [-0.14, 0.14]) {
    parts.push(
      makeBox(0.056, 0.082, 0.028, lx, 0.20, 0.172, 0, 0, 0, COL_LATCH),
      makeCyl(0.008, 0.008, 0.058, 8, lx, 0.225, 0.184, 0, 0, Math.PI / 2, COL_PIN),
      makeBox(0.056, 0.082, 0.028, lx, 0.20, -0.172, 0, 0, 0, COL_GUARD)
    );
  }

  // Beveled top emblem panel + bold embossed crimson medical cross
  parts.push(
    makeChamferedBox(0.30, 0.024, 0.24, 0.008, 1, 0, 0.312, 0, 0, 0, 0, COL_PANEL),
    makeBox(0.20, 0.026, 0.062, 0, 0.328, 0, 0, 0, 0, COL_CROSS),
    makeBox(0.062, 0.026, 0.20, 0, 0.328, 0, 0, 0, 0, COL_CROSS)
  );

  // Sleek flat 32-segment slim emerald ground holo-ring
  parts.push(...makeFlatHoloRing(0.43, 0.50, 0.03, COL_RING, 32));

  return mergePropParts(parts, { vertexColors: true, ensureUv1: false });
}

/**
 * 4. Cryo Bio-Drive — High-detail 24-segment precision containment cylinder with beveled alloy
 * base & crown caps, stacked horizontal cooling fins, 4 curved dark-titanium protective roll-cage
 * bars, glowing inner cryo core tube + suspension rings, top carry bail, and sleek 32-seg cyan ring.
 */
export function buildBioDrivePickupGeometry(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];

  const COL_ALLOY = 0x344250;
  const COL_FIN = 0x56697b;
  const COL_CAGE = 0x242e38;
  const COL_BAIL = 0x8496a6;
  const COL_CORE = 0x3ef4ff;
  const COL_CORE_RING = 0x98ffff;
  const COL_RING = 0x26f0ff;

  // 24-segment beveled alloy base cap (LatheGeometry)
  const basePts: THREE.Vector2[] = [
    new THREE.Vector2(0.001, 0.06),
    new THREE.Vector2(0.235, 0.06),
    new THREE.Vector2(0.248, 0.085),
    new THREE.Vector2(0.238, 0.145),
    new THREE.Vector2(0.212, 0.185),
    new THREE.Vector2(0.185, 0.195),
    new THREE.Vector2(0.001, 0.195)
  ];
  parts.push(xformPart(new THREE.LatheGeometry(basePts, 24), 0, 0, 0, 0, 0, 0, COL_ALLOY));

  // 24-segment beveled alloy crown cap (LatheGeometry) + top cryo status dome
  const crownPts: THREE.Vector2[] = [
    new THREE.Vector2(0.001, 0.565),
    new THREE.Vector2(0.185, 0.565),
    new THREE.Vector2(0.215, 0.580),
    new THREE.Vector2(0.235, 0.625),
    new THREE.Vector2(0.218, 0.675),
    new THREE.Vector2(0.175, 0.690),
    new THREE.Vector2(0.001, 0.690)
  ];
  parts.push(
    xformPart(new THREE.LatheGeometry(crownPts, 24), 0, 0, 0, 0, 0, 0, COL_ALLOY),
    xformPart(new THREE.SphereGeometry(0.068, 16, 8), 0, 0.688, 0, 0, 0, 0, COL_CORE_RING)
  );

  // Stacked horizontal machined cooling fins near base & crown
  for (const fy of [0.215, 0.248, 0.281, 0.479, 0.512, 0.545]) {
    parts.push(makeCyl(0.182, 0.182, 0.013, 24, 0, fy, 0, 0, 0, 0, COL_FIN));
  }

  // Glowing 24-seg inner cryo core tube + 3 internal suspension rings
  parts.push(makeCyl(0.126, 0.126, 0.38, 24, 0, 0.38, 0, 0, 0, 0, COL_CORE));
  for (const ry of [0.315, 0.38, 0.445]) {
    parts.push(
      xformPart(new THREE.TorusGeometry(0.138, 0.012, 8, 24), 0, ry, 0, Math.PI / 2, 0, 0, COL_CORE_RING)
    );
  }

  // Four curved dark-titanium protective roll-cage bars spaced at 0°, 90°, 180°, 270°
  for (let i = 0; i < 4; i++) {
    const angle = (i * Math.PI) / 2 + Math.PI / 4;
    const ca = Math.cos(angle);
    const sa = Math.sin(angle);
    parts.push(
      makeTube(
        [
          [ca * 0.21, 0.135, sa * 0.21],
          [ca * 0.242, 0.24, sa * 0.242],
          [ca * 0.248, 0.38, sa * 0.248],
          [ca * 0.242, 0.52, sa * 0.242],
          [ca * 0.21, 0.625, sa * 0.21]
        ],
        0.017,
        12,
        8,
        COL_CAGE
      )
    );
  }

  // Top hinged alloy carry bail arch
  parts.push(
    makeTube(
      [
        [-0.14, 0.665, 0],
        [-0.12, 0.765, 0],
        [0, 0.79, 0],
        [0.12, 0.765, 0],
        [0.14, 0.665, 0]
      ],
      0.013,
      12,
      8,
      COL_BAIL
    )
  );

  // Sleek flat 32-segment slim cyan ground holo-ring
  parts.push(...makeFlatHoloRing(0.46, 0.53, 0.03, COL_RING, 32));

  return mergePropParts(parts, { vertexColors: true, ensureUv1: false });
}

/**
 * 5. Ghost Broadcast Radio Log — Detailed PRC-152 military field transceiver with beveled
 * ruggedized chassis, knurled top channel/volume knobs (16-seg), recessed glowing amber frequency
 * display screen, slatted speaker grille + keypad bumps, side coiled handset bracket, 12-seg
 * tapered flexible whip antenna with spring base, and a sleek 32-seg amber ground ring.
 */
export function buildRadioLogPickupGeometry(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];

  const COL_CHASSIS = 0x353d45;
  const COL_BOOT = 0x20252b;
  const COL_DARK = 0x1a1e23;
  const COL_METAL = 0x76808a;
  const COL_SLAT = 0x4b555f;
  const COL_SCREEN = 0xffc83e;
  const COL_ACCENT = 0xe89c24;
  const COL_RING = 0xffb833;

  // Ruggedized beveled PRC-152 chassis + rubberized bottom battery boot + side armored bumpers
  parts.push(
    makeChamferedBox(0.30, 0.42, 0.165, 0.020, 1, 0, 0.265, 0, 0, 0, 0, COL_CHASSIS),
    makeChamferedBox(0.315, 0.095, 0.18, 0.015, 1, 0, 0.095, 0, 0, 0, 0, COL_BOOT),
    makeBox(0.026, 0.34, 0.175, -0.155, 0.27, 0, 0, 0, 0, COL_BOOT),
    makeBox(0.026, 0.34, 0.175, 0.155, 0.27, 0, 0, 0, 0, COL_BOOT)
  );

  // Knurled top channel & volume selector knobs (16-seg cylinders + metallic collar bands)
  parts.push(
    makeCyl(0.036, 0.038, 0.056, 16, -0.075, 0.502, 0, 0, 0, 0, COL_DARK),
    makeCyl(0.040, 0.040, 0.014, 16, -0.075, 0.484, 0, 0, 0, 0, COL_METAL),
    makeCyl(0.026, 0.028, 0.048, 16, 0.008, 0.498, 0, 0, 0, 0, COL_DARK),
    makeCyl(0.030, 0.030, 0.012, 16, 0.008, 0.482, 0, 0, 0, 0, COL_METAL)
  );

  // Recessed glowing amber frequency display screen + dark bezel
  parts.push(
    makeBox(0.22, 0.105, 0.018, 0, 0.382, 0.084, 0, 0, 0, COL_DARK),
    makeBox(0.186, 0.076, 0.014, 0, 0.382, 0.090, 0, 0, 0, COL_SCREEN)
  );

  // Slatted speaker grille recess + 4 raised acoustic slats
  parts.push(makeBox(0.21, 0.088, 0.012, 0, 0.272, 0.084, 0, 0, 0, COL_DARK));
  for (let i = 0; i < 4; i++) {
    parts.push(makeBox(0.195, 0.011, 0.016, 0, 0.242 + i * 0.020, 0.088, 0, 0, 0, COL_SLAT));
  }

  // Tactile 3×3 keypad button matrix (with bright amber PTT/enter key)
  for (let row = 0; row < 3; row++) {
    for (let col = 0; col < 3; col++) {
      const bx = (col - 1) * 0.062;
      const by = 0.145 + row * 0.032;
      const keyColor = row === 2 && col === 2 ? COL_ACCENT : COL_BOOT;
      parts.push(makeBox(0.042, 0.020, 0.018, bx, by, 0.088, 0, 0, 0, keyColor));
    }
  }

  // Side coiled handset bracket & PTT jack (-X side)
  parts.push(
    makeCyl(0.026, 0.026, 0.036, 12, -0.175, 0.34, 0.01, 0, 0, Math.PI / 2, COL_METAL),
    makeBox(0.045, 0.15, 0.055, -0.185, 0.27, 0.01, 0, 0, 0, COL_DARK)
  );
  // Coiled handset cord rings hanging beside the chassis
  for (let c = 0; c < 5; c++) {
    parts.push(
      xformPart(
        new THREE.TorusGeometry(0.018, 0.006, 6, 12),
        -0.188,
        0.185 - c * 0.022,
        0.01,
        Math.PI / 2,
        0.2,
        0,
        COL_BOOT
      )
    );
  }

  // 12-segment tapered flexible whip antenna with brass SMA base & coiled shock-spring collar
  const antX = 0.095;
  const antZ = -0.01;
  parts.push(
    makeCyl(0.024, 0.026, 0.036, 12, antX, 0.492, antZ, 0, 0, 0, COL_METAL),
    // Ribbed flexible shock-spring base
    makeCyl(0.021, 0.021, 0.012, 12, antX, 0.516, antZ, 0, 0, 0, COL_DARK),
    makeCyl(0.019, 0.019, 0.012, 12, antX, 0.534, antZ, 0, 0, 0, COL_METAL),
    makeCyl(0.017, 0.017, 0.012, 12, antX, 0.552, antZ, 0, 0, 0, COL_DARK),
    // 12-seg tapered flexible whip mast slightly canted for realistic tension
    makeCyl(0.005, 0.014, 0.50, 12, antX + 0.015, 0.805, antZ, 0, 0, -0.058, COL_DARK),
    xformPart(new THREE.SphereGeometry(0.010, 8, 6), antX + 0.030, 1.055, antZ, 0, 0, 0, COL_ACCENT)
  );

  // Sleek flat 32-segment slim amber ground holo-ring
  parts.push(...makeFlatHoloRing(0.45, 0.52, 0.03, COL_RING, 32));

  return mergePropParts(parts, { vertexColors: true, ensureUv1: false });
}

/**
 * 6. Ward 5 Medical Records Encrypted Intel Pack — Ruggedized medical/forensic hard-case data slate
 * (`0.42m × 0.14m × 0.32m`), chamfered dark-titanium shell, corner rubber bumpers, dual steel
 * snap latches, recessed medical registry emblem & muted amber telemetry strip (ZERO neon glow).
 */
export function buildEncryptedIntelPackGeometry(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];

  const COL_SHELL = 0x262f38;
  const COL_LID = 0x333f4a;
  const COL_BUMPER = 0x171b20;
  const COL_STEEL = 0x87929c;
  const COL_PLATE = 0xd6dfe4;
  const COL_CROSS = 0xb83028;
  const COL_AMBER = 0xc98a22;
  const COL_RING = 0x38bdf8;

  // Chamfered ruggedized data-slate lower & upper clamshell housing + rubberized gasket
  parts.push(
    makeChamferedBox(0.42, 0.085, 0.31, 0.014, 2, 0, 0.12, 0, 0, 0, 0, COL_SHELL),
    makeBox(0.43, 0.015, 0.32, 0, 0.165, 0, 0, 0, 0, COL_BUMPER),
    makeChamferedBox(0.43, 0.048, 0.32, 0.012, 2, 0, 0.195, 0, 0, 0, 0, COL_LID)
  );

  // Corner bumper guards
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      parts.push(
        makeChamferedBox(0.068, 0.125, 0.068, 0.01, 1, sx * 0.185, 0.15, sz * 0.132, 0, 0, 0, COL_BUMPER)
      );
    }
  }

  // Twin brushed titanium front snap latches + carry handle loop
  for (const lx of [-0.11, 0.11]) {
    parts.push(
      makeBox(0.046, 0.072, 0.024, lx, 0.155, 0.162, 0, 0, 0, COL_STEEL),
      makeBox(0.056, 0.02, 0.032, lx, 0.125, 0.166, 0, 0, 0, COL_BUMPER)
    );
  }
  parts.push(
    makeTube(
      [
        [-0.075, 0.14, 0.16],
        [-0.065, 0.14, 0.21],
        [0, 0.14, 0.218],
        [0.065, 0.14, 0.21],
        [0.075, 0.14, 0.16]
      ],
      0.011,
      10,
      8,
      COL_STEEL
    )
  );

  // Recessed hospital registry badge + cross + muted amber encrypted indicator strip
  parts.push(
    makeBox(0.24, 0.012, 0.16, 0, 0.222, -0.02, 0, 0, 0, COL_BUMPER),
    makeBox(0.21, 0.014, 0.13, 0, 0.225, -0.02, 0, 0, 0, COL_PLATE),
    makeBox(0.078, 0.016, 0.024, -0.04, 0.228, -0.02, 0, 0, 0, COL_CROSS),
    makeBox(0.024, 0.016, 0.078, -0.04, 0.228, -0.02, 0, 0, 0, COL_CROSS),
    makeBox(0.075, 0.016, 0.026, 0.05, 0.228, -0.02, 0, 0, 0, COL_AMBER)
  );

  // Subtle 32-seg perimeter ground locator ring
  parts.push(...makeFlatHoloRing(0.42, 0.48, 0.03, COL_RING, 32));

  return mergePropParts(parts, { vertexColors: true, ensureUv1: false });
}

/**
 * 7. Subterranean Cryo Cold-Vault Safe (Sektor-9 South Security Blockhouse) — 1-DC merged
 * heavy ballistic steel safe (`~2.2m × 2.3m × 1.35m` resting on `y = 0`), chamfered cryo door,
 * 16-segment stainless locking handwheel + 4 spokes, heavy hinge barrels, and liquid-nitrogen
 * manifold pipework + brass pressure dial (ZERO neon sci-fi glow).
 */
export function buildColdVaultSafeGeometry(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];

  const COL_PLINTH = 0x3b4248;
  const COL_BODY = 0x2b333b;
  const COL_DOOR = 0x3c4752;
  const COL_STEEL = 0x86929c;
  const COL_PIPE = 0x62707c;
  const COL_DARK = 0x1b2025;
  const COL_BRASS = 0xb88b3a;

  // Anchored concrete-and-steel vault plinth + main heavy insulated safe cabinet
  parts.push(
    makeChamferedBox(2.45, 0.18, 1.55, 0.03, 2, 0, 0.09, 0, 0, 0, 0, COL_PLINTH),
    makeChamferedBox(2.22, 2.08, 1.24, 0.045, 2, 0, 1.22, 0.04, 0, 0, 0, COL_BODY),
    // Recessed heavy armored door slab facing -Z (north into control blockhouse)
    makeChamferedBox(1.74, 1.78, 0.18, 0.03, 2, 0, 1.22, -0.58, 0, 0, 0, COL_DOOR),
    // Heavy outer perimeter bezel frame
    makeBox(1.94, 0.12, 0.14, 0, 2.12, -0.57, 0, 0, 0, COL_DARK),
    makeBox(1.94, 0.12, 0.14, 0, 0.32, -0.57, 0, 0, 0, COL_DARK),
    makeBox(0.12, 1.92, 0.14, -0.91, 1.22, -0.57, 0, 0, 0, COL_DARK),
    makeBox(0.12, 1.92, 0.14, 0.91, 1.22, -0.57, 0, 0, 0, COL_DARK)
  );

  // Heavy forged vault hinge barrels on left door edge (-X)
  for (const hy of [0.58, 1.22, 1.86]) {
    parts.push(makeCyl(0.065, 0.065, 0.24, 14, -0.88, hy, -0.66, 0, 0, 0, COL_STEEL));
  }

  // 16-segment stainless steel circular vault locking wheel + rim torus + 4 spokes + keypad box
  const wheelZ = -0.71;
  parts.push(
    makeCyl(0.13, 0.14, 0.12, 16, 0.05, 1.22, wheelZ + 0.03, Math.PI / 2, 0, 0, COL_STEEL),
    xformPart(new THREE.TorusGeometry(0.32, 0.028, 10, 24), 0.05, 1.22, wheelZ - 0.03, 0, 0, 0, COL_STEEL),
    makeBox(0.64, 0.042, 0.042, 0.05, 1.22, wheelZ - 0.02, 0, 0, 0, COL_STEEL),
    makeBox(0.042, 0.64, 0.042, 0.05, 1.22, wheelZ - 0.02, 0, 0, 0, COL_STEEL),
    // Electronic biometric keypad & brass lock cylinder on right door jamb
    makeChamferedBox(0.22, 0.34, 0.09, 0.015, 1, 0.62, 1.32, -0.68, 0, 0, 0, COL_DARK),
    makeBox(0.15, 0.09, 0.02, 0.62, 1.40, -0.725, 0, 0, 0, 0x55606a)
  );

  // Top liquid-nitrogen cryo manifold pipes + brass pressure gauge dial
  parts.push(
    makeBox(2.26, 0.12, 1.28, 0, 2.31, 0.04, 0, 0, 0, COL_DARK),
    makeCyl(0.075, 0.075, 1.75, 16, 0, 2.45, -0.18, 0, 0, Math.PI / 2, COL_PIPE),
    makeCyl(0.075, 0.075, 1.75, 16, 0, 2.45, 0.22, 0, 0, Math.PI / 2, COL_PIPE),
    makeCyl(0.11, 0.11, 0.22, 16, -0.78, 2.42, -0.18, 0, 0, 0, COL_STEEL),
    makeCyl(0.11, 0.11, 0.22, 16, 0.78, 2.42, 0.22, 0, 0, 0, COL_STEEL),
    makeCyl(0.095, 0.095, 0.06, 16, -0.45, 2.48, -0.42, Math.PI / 2, 0, 0, COL_BRASS)
  );

  return mergePropParts(parts, { vertexColors: true, ensureUv1: false });
}

/**
 * 8. Catalyst FP-01 Vaccine Vial Cryo-Pickup — Grounded PBR frosted-titanium cryo-canister
 * (`24-seg` Lathe alloy end caps, `4` dark titanium protective bars, borosilicate glass chamber
 * enclosing an amber-gold `FP-01` antiserum ampoule, and slim subtle locator ring).
 */
export function buildVaccineVialCryoPickupGeometry(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];

  const COL_TITANIUM = 0x5c6873;
  const COL_CAP_DARK = 0x2a333c;
  const COL_STRUT = 0x20272e;
  const COL_GLASS = 0xaecad6;
  const COL_SERUM = 0xd69324;
  const COL_RING = 0x8a7248;

  const basePts: THREE.Vector2[] = [
    new THREE.Vector2(0.001, 0.06),
    new THREE.Vector2(0.205, 0.06),
    new THREE.Vector2(0.218, 0.09),
    new THREE.Vector2(0.205, 0.155),
    new THREE.Vector2(0.165, 0.185),
    new THREE.Vector2(0.001, 0.185)
  ];
  const crownPts: THREE.Vector2[] = [
    new THREE.Vector2(0.001, 0.56),
    new THREE.Vector2(0.165, 0.56),
    new THREE.Vector2(0.205, 0.59),
    new THREE.Vector2(0.215, 0.64),
    new THREE.Vector2(0.185, 0.68),
    new THREE.Vector2(0.001, 0.68)
  ];

  parts.push(
    xformPart(new THREE.LatheGeometry(basePts, 24), 0, 0, 0, 0, 0, 0, COL_TITANIUM),
    xformPart(new THREE.LatheGeometry(crownPts, 24), 0, 0, 0, 0, 0, 0, COL_TITANIUM),
    // Knurled seal rotary valve & upper glass neck collar
    makeCyl(0.095, 0.105, 0.055, 20, 0, 0.705, 0, 0, 0, 0, COL_CAP_DARK),
    makeCyl(0.118, 0.118, 0.024, 20, 0, 0.545, 0, 0, 0, 0, COL_GLASS),
    makeCyl(0.118, 0.118, 0.024, 20, 0, 0.200, 0, 0, 0, 0, COL_GLASS),
    // Directly visible golden-amber FP-01 antiserum ampoule + cryo plunger + dark crimp collar
    makeCyl(0.088, 0.088, 0.315, 22, 0, 0.365, 0, 0, 0, 0, COL_SERUM),
    makeCyl(0.098, 0.098, 0.036, 20, 0, 0.525, 0, 0, 0, 0, COL_CAP_DARK),
    makeCyl(0.042, 0.042, 0.065, 16, 0, 0.565, 0, 0, 0, 0, COL_TITANIUM),
    makeCyl(0.098, 0.098, 0.028, 20, 0, 0.210, 0, 0, 0, 0, COL_CAP_DARK)
  );

  // 4 protective brushed-steel cryo cage struts
  for (let i = 0; i < 4; i++) {
    const angle = (i * Math.PI) / 2 + Math.PI / 4;
    const ca = Math.cos(angle);
    const sa = Math.sin(angle);
    parts.push(
      makeTube(
        [
          [ca * 0.185, 0.145, sa * 0.185],
          [ca * 0.205, 0.372, sa * 0.205],
          [ca * 0.185, 0.595, sa * 0.185]
        ],
        0.015,
        10,
        8,
        COL_STRUT
      )
    );
  }

  parts.push(...makeFlatHoloRing(0.30, 0.34, 0.025, COL_RING, 28));

  return mergePropParts(parts, { vertexColors: true, ensureUv1: false });
}

// ============================================================================
// 9. BONUS ENVIRONMENT DETAIL BUILDERS (0 Extra DC! Used by Ward 5 & Sektor-9)
// ============================================================================

/**
 * High-detail wrecked triage ambulance (single merged vertex-colored 1-DC InstancedMesh)
 * matching Ward 5's exact OBB collider footprint (`~2.5m × 2.5m × 5.8m`, wheels on `y = 0`).
 * Upgrades 10-seg cylinders to 20-seg rubber tires + rims, beveled box cargo module, windshield
 * pillars, side mirrors, red emergency stripe & roof strobe lightbar, rear doors & steel bumpers.
 */
export function buildWreckedAmbulanceGeometry(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];

  const COL_BODY = 0xcbd2d4;
  const COL_CAB = 0xb9c2c6;
  const COL_STRIPE = 0xb82822;
  const COL_STROBE = 0xe23026;
  const COL_GLASS = 0x1d303a;
  const COL_TIRE = 0x1b1e22;
  const COL_RIM = 0x727d84;
  const COL_STEEL = 0x4c565e;
  const COL_HEADLIGHT = 0xd2dcd8;

  // Beveled ambulance medical box module + iconic crimson rescue stripe + rear door seam
  parts.push(
    makeChamferedBox(2.44, 2.02, 3.82, 0.06, 1, 0, 1.48, -0.55, 0, 0, 0, COL_BODY),
    makeBox(2.48, 0.28, 3.86, 0, 1.45, -0.55, 0, 0, 0, COL_STRIPE),
    // Side medical cross decals on box flanks
    makeBox(2.50, 0.44, 0.14, 0, 1.88, -0.55, 0, 0, 0, COL_STRIPE),
    makeBox(2.50, 0.14, 0.44, 0, 1.88, -0.55, 0, 0, 0, COL_STRIPE),
    // Rear double-door recess seam & steel step bumper
    makeBox(0.06, 1.66, 0.05, 0, 1.42, -2.46, 0, 0, 0, COL_STEEL),
    makeChamferedBox(2.48, 0.22, 0.24, 0.025, 1, 0, 0.56, -2.52, 0, 0, 0, COL_STEEL),
    // Forward cab & sloped nose hood (fits cleanly within Ward 5 collider Z ∈ [-2.55..+3.12])
    makeChamferedBox(2.22, 1.42, 1.38, 0.05, 1, 0, 1.18, 2.02, 0, 0, 0, COL_CAB),
    makeChamferedBox(2.14, 0.72, 0.62, 0.04, 1, 0, 0.92, 2.74, 0, 0, 0, COL_CAB),
    // Front grille + twin headlights + steel front bumper
    makeBox(1.44, 0.34, 0.08, 0, 0.88, 3.04, 0, 0, 0, COL_TIRE),
    makeBox(0.24, 0.18, 0.08, -0.86, 0.92, 3.04, 0, 0, 0, COL_HEADLIGHT),
    makeBox(0.24, 0.18, 0.08, 0.86, 0.92, 3.04, 0, 0, 0, COL_HEADLIGHT),
    makeChamferedBox(2.30, 0.22, 0.20, 0.025, 1, 0, 0.56, 3.08, 0, 0, 0, COL_STEEL),
    // Tinted recessed windshield & side cab windows + side mirrors
    makeBox(1.94, 0.58, 0.08, 0, 1.54, 2.66, -0.22, 0, 0, COL_GLASS),
    makeBox(2.26, 0.50, 0.82, 0, 1.52, 2.12, 0, 0, 0, COL_GLASS),
    makeBox(0.08, 0.26, 0.14, -1.24, 1.42, 2.46, 0, 0, 0, COL_STEEL),
    makeBox(0.08, 0.26, 0.14, 1.24, 1.42, 2.46, 0, 0, 0, COL_STEEL),
    // Roof emergency strobe lightbar with steel mounting base
    makeBox(1.52, 0.08, 0.34, 0, 2.52, 0.96, 0, 0, 0, COL_STEEL),
    makeChamferedBox(1.44, 0.18, 0.30, 0.03, 1, 0, 2.64, 0.96, 0, 0, 0, COL_STROBE)
  );

  // 4 smooth 20-seg rubber tires + recessed steel rims + hubcaps
  const wheelCoords: Array<[number, number]> = [
    [-1.12, 1.88],
    [1.12, 1.88],
    [-1.12, -1.62],
    [1.12, -1.62]
  ];
  for (const [wx, wz] of wheelCoords) {
    const sx = Math.sign(wx);
    parts.push(
      makeCyl(0.43, 0.43, 0.30, 20, wx, 0.43, wz, 0, 0, Math.PI / 2, COL_TIRE),
      makeCyl(0.39, 0.39, 0.36, 20, wx, 0.43, wz, 0, 0, Math.PI / 2, COL_TIRE),
      makeCyl(0.24, 0.24, 0.375, 20, wx, 0.43, wz, 0, 0, Math.PI / 2, COL_RIM),
      makeCyl(0.11, 0.11, 0.055, 12, wx + sx * 0.185, 0.43, wz, 0, 0, Math.PI / 2, COL_STEEL)
    );
  }

  return mergePropParts(parts, { vertexColors: true, ensureUv1: false });
}

/**
 * Builds high-detail 24-segment rusted turbine stator & casing geometries for Sektor-9's
 * Central Turbine Hall (appends directly into `rustParts` / `steelParts` -> 0 extra DC!).
 */
export function buildIndustrialTurbineParts(
  tx: number,
  tz: number,
  rustParts: THREE.BufferGeometry[],
  steelParts: THREE.BufferGeometry[]
): void {
  // Smooth 24-seg horizontal cylindrical main turbine casing
  rustParts.push(makeCyl(1.55, 1.55, 9.4, 24, tx, 2.5, tz, 0, 0, Math.PI / 2));

  // Twin heavy stepped stator housing drums + 5 intermediate cooling flange rings (24-seg)
  rustParts.push(
    makeCyl(1.86, 1.86, 1.72, 24, tx - 3.0, 2.5, tz, 0, 0, Math.PI / 2),
    makeCyl(1.86, 1.86, 1.72, 24, tx + 3.0, 2.5, tz, 0, 0, Math.PI / 2)
  );
  for (const rx of [-3.95, -2.05, -0.95, 0, 0.95, 2.05, 3.95]) {
    rustParts.push(makeCyl(1.68, 1.68, 0.18, 24, tx + rx, 2.5, tz, 0, 0, Math.PI / 2));
  }

  // Beveled end generator housing boxes & smooth 16-seg vertical exhaust stack with flanged cap
  rustParts.push(
    makeChamferedBox(2.2, 2.9, 3.2, 0.10, 1, tx - 4.4, 2.5, tz),
    makeChamferedBox(2.2, 2.9, 3.2, 0.10, 1, tx + 4.4, 2.5, tz),
    makeCyl(0.42, 0.46, 3.4, 16, tx, 4.6, tz),
    makeCyl(0.56, 0.56, 0.18, 16, tx, 6.26, tz)
  );

  // Steel foundation skid plate + 16-seg flanged coolant riser pipes
  steelParts.push(
    makeBox(11.4, 0.24, 4.3, tx, 1.15, tz),
    makeCyl(0.28, 0.28, 3.8, 16, tx - 2.0, 3.9, tz - 1.5),
    makeCyl(0.36, 0.36, 0.14, 16, tx - 2.0, 2.6, tz - 1.5),
    makeCyl(0.28, 0.28, 3.8, 16, tx + 2.0, 3.9, tz + 1.5),
    makeCyl(0.36, 0.36, 0.14, 16, tx + 2.0, 2.6, tz + 1.5)
  );
}

/**
 * Builds high-detail 24-segment pressurized chemical storage vat geometries for Sektor-9's
 * North Chemical Vat Wing (appends directly into `rustParts` / `steelParts` -> 0 extra DC!).
 */
export function buildChemicalVatParts(
  vx: number,
  vz: number,
  vr: number,
  rustParts: THREE.BufferGeometry[],
  steelParts: THREE.BufferGeometry[]
): void {
  // Smooth 24-seg LatheGeometry vat vessel: flanged base + twin reinforcing bands + domed crown
  const pts: THREE.Vector2[] = [
    new THREE.Vector2(vr * 1.04, 0.55),
    new THREE.Vector2(vr * 1.04, 0.85),
    new THREE.Vector2(vr * 0.99, 0.95),
    new THREE.Vector2(vr * 0.99, 2.25),
    new THREE.Vector2(vr * 1.05, 2.32),
    new THREE.Vector2(vr * 1.05, 2.52),
    new THREE.Vector2(vr * 0.99, 2.59),
    new THREE.Vector2(vr * 0.99, 4.15),
    new THREE.Vector2(vr * 1.05, 4.22),
    new THREE.Vector2(vr * 1.05, 4.42),
    new THREE.Vector2(vr * 0.99, 4.49),
    new THREE.Vector2(vr * 0.99, 5.65),
    new THREE.Vector2(vr * 0.86, 6.08),
    new THREE.Vector2(vr * 0.62, 6.38),
    new THREE.Vector2(vr * 0.34, 6.50),
    new THREE.Vector2(0.001, 6.50)
  ];
  const vatBody = xformPart(new THREE.LatheGeometry(pts, 24), vx, 0, vz);
  rustParts.push(vatBody);

  // Top bolted pressure hatch collar & 16-seg side steel chemical riser pipe with flange brackets
  steelParts.push(
    makeCyl(vr * 0.28, vr * 0.32, 0.32, 16, vx, 6.62, vz),
    makeCyl(0.24, 0.24, 6.8, 16, vx + vr + 0.2, 3.4, vz),
    makeBox(0.55, 0.16, 0.28, vx + vr + 0.02, 2.4, vz),
    makeBox(0.55, 0.16, 0.28, vx + vr + 0.02, 4.6, vz)
  );
}

// ============================================================================
// 10. PROCEDURAL ORGANIC FEATHERED PUDDLE & CHEMICAL SPILL TEXTURE (0 Sharp Edges!)
// ============================================================================

/**
 * Generates a 256×256 procedural alpha-feathered organic puddle or glowing chemical-spill texture
 * with multi-harmonic irregular shoreline lobes, 2D value-noise perturbation, damp darkened wet rim,
 * and smooth radial alpha fade to 0 well before the quad edges (replaces sharp 14-seg cartoon ovals!).
 */
export function createOrganicPuddleTexture(variant: 'rain' | 'chemical'): THREE.CanvasTexture {
  const S = 256;
  const c = document.createElement('canvas');
  c.width = S;
  c.height = S;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(S, S);
  const data = img.data;

  // Deterministic 2D smooth value noise for irregular organic shorelines & internal shimmer
  const hash2 = (ix: number, iy: number): number => {
    const n = Math.sin(ix * 127.1 + iy * 311.7 + (variant === 'chemical' ? 43.1 : 11.7)) * 43758.5453;
    return n - Math.floor(n);
  };
  const noise2 = (x: number, y: number): number => {
    const ix = Math.floor(x);
    const iy = Math.floor(y);
    const fx = x - ix;
    const fy = y - iy;
    const ux = fx * fx * (3 - 2 * fx);
    const uy = fy * fy * (3 - 2 * fy);
    const a = hash2(ix, iy);
    const b = hash2(ix + 1, iy);
    const d = hash2(ix, iy + 1);
    const e = hash2(ix + 1, iy + 1);
    return (a + (b - a) * ux) + ((d + (e - d) * ux) - (a + (b - a) * ux)) * uy;
  };
  const fbm = (x: number, y: number): number =>
    noise2(x, y) * 0.62 + noise2(x * 2.13 + 5.2, y * 2.13 - 3.7) * 0.28 + noise2(x * 4.3, y * 4.3) * 0.1;

  for (let py = 0; py < S; py++) {
    const v = (py / (S - 1)) * 2 - 1;
    for (let px = 0; px < S; px++) {
      const u = (px / (S - 1)) * 2 - 1;
      const r = Math.hypot(u, v);
      const ang = Math.atan2(v, u);

      // Multi-harmonic organic puddle boundary + 2D FBM coastal lobes (stays strictly inside unit circle!)
      const nBoundary = fbm(u * 2.6 + 4.1, v * 2.6 + 2.3) - 0.5;
      const boundary =
        0.72 +
        0.11 * Math.sin(ang * 2 + 0.7) +
        0.075 * Math.cos(ang * 3 - 1.2) +
        0.055 * Math.sin(ang * 5 + 2.1) +
        nBoundary * 0.22;

      const edge = 1.0 - r / Math.max(0.28, boundary);
      const o = (py * S + px) * 4;
      if (edge <= 0) {
        data[o] = 0;
        data[o + 1] = 0;
        data[o + 2] = 0;
        data[o + 3] = 0;
        continue;
      }

      // Soft cubic feathering from damp shoreline rim -> full pool depth
      const feather = THREE.MathUtils.smoothstep(edge, 0.0, 0.32);
      const core = THREE.MathUtils.smoothstep(edge, 0.14, 0.52);
      const internal = fbm(u * 4.8 + 11.0, v * 4.8 - 6.0);

      if (variant === 'rain') {
        // Physically dark neutral wet surface so PMREM HDRI specular Fresnel carries sky/light reflections (zero neon-blue paint!)
        const sheen = Math.sin(u * 9.0 + v * 7.0 + internal * 5.0) * 0.5 + 0.5;
        const base = 18 + core * (12 + sheen * 6);
        data[o] = Math.min(255, Math.floor(base));
        data[o + 1] = Math.min(255, Math.floor(base + 1));
        data[o + 2] = Math.min(255, Math.floor(base + 3));
        data[o + 3] = Math.floor(THREE.MathUtils.clamp(feather * (0.42 + core * 0.44), 0, 0.86) * 255);
      } else {
        // Bio-hazardous Sektor-9 chemical spill: dark corroded concrete edge -> glowing toxic green veins & bubbles
        const vein = THREE.MathUtils.smoothstep(internal, 0.46, 0.76);
        const bubble = THREE.MathUtils.smoothstep(noise2(u * 13.0, v * 13.0), 0.78, 0.94) * core;
        const cr = 18 + core * 48 + vein * 65 + bubble * 95;
        const cg = 42 + core * 145 + vein * 55 + bubble * 45;
        const cb = 20 + core * 42 + vein * 28 + bubble * 50;
        data[o] = Math.min(255, Math.floor(cr));
        data[o + 1] = Math.min(255, Math.floor(cg));
        data[o + 2] = Math.min(255, Math.floor(cb));
        data[o + 3] = Math.floor(THREE.MathUtils.clamp(feather * (0.58 + core * 0.36), 0, 0.94) * 255);
      }
    }
  }

  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

/**
 * Generates a tileable 256×256 tangent-space micro-ripple normal map for dielectric wet puddles
 * and bio-spills (breaks up flat mirror reflections with realistic wind & raindrop disturbance).
 */
export function createPuddleRippleNormalTexture(): THREE.CanvasTexture {
  const S = 256;
  const c = document.createElement('canvas');
  c.width = S;
  c.height = S;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(S, S);
  const data = img.data;
  const height = new Float32Array(S * S);

  // Concentric raindrop rings + soft wind capillary waves (seamless periodic domain)
  const drops: Array<[number, number, number, number]> = [
    [0.24, 0.32, 0.14, 1.0],
    [0.72, 0.28, 0.11, 0.85],
    [0.54, 0.68, 0.16, 0.95],
    [0.18, 0.78, 0.09, 0.75],
    [0.82, 0.74, 0.12, 0.8],
    [0.45, 0.22, 0.08, 0.65]
  ];

  for (let py = 0; py < S; py++) {
    const v = py / S;
    for (let px = 0; px < S; px++) {
      const u = px / S;
      let h =
        Math.sin((u * 3 + v * 1) * Math.PI * 2) * 0.14 +
        Math.cos((u * 2 - v * 4) * Math.PI * 2) * 0.11 +
        Math.sin((u * 7 + v * 5) * Math.PI * 2) * 0.05;
      for (let d = 0; d < drops.length; d++) {
        const [cx, cy, rad, amp] = drops[d];
        let du = u - cx;
        let dv = v - cy;
        if (du > 0.5) du -= 1;
        if (du < -0.5) du += 1;
        if (dv > 0.5) dv -= 1;
        if (dv < -0.5) dv += 1;
        const dist = Math.hypot(du, dv);
        if (dist < rad * 2.1) {
          const env = Math.max(0, 1 - dist / (rad * 2.1));
          h += Math.sin((dist / rad) * Math.PI * 4.5) * env * env * 0.32 * amp;
        }
      }
      height[py * S + px] = h;
    }
  }

  const strength = 2.4;
  for (let py = 0; py < S; py++) {
    const y0 = (py - 1 + S) % S;
    const y1 = (py + 1) % S;
    for (let px = 0; px < S; px++) {
      const x0 = (px - 1 + S) % S;
      const x1 = (px + 1) % S;
      const dx = (height[py * S + x1] - height[py * S + x0]) * strength;
      const dy = (height[y1 * S + px] - height[y0 * S + px]) * strength;
      const invLen = 1 / Math.hypot(-dx, -dy, 1);
      const o = (py * S + px) * 4;
      data[o] = Math.round(((-dx * invLen) * 0.5 + 0.5) * 255);
      data[o + 1] = Math.round(((-dy * invLen) * 0.5 + 0.5) * 255);
      data[o + 2] = Math.round((invLen * 0.5 + 0.5) * 255);
      data[o + 3] = 255;
    }
  }

  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2, 2);
  return tex;
}

/**
 * Generates a tileable 256×256 weathered painted-armor / sheet-metal panel-seam + micro-dent normal map
 * for wrecked military Humvees and triage ambulances (eliminates smooth untextured toy-plastic shading).
 */
export function createVehicleMetalNormalTexture(): THREE.CanvasTexture {
  const S = 256;
  const c = document.createElement('canvas');
  c.width = S;
  c.height = S;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(S, S);
  const data = img.data;
  const h = new Float32Array(S * S);

  for (let py = 0; py < S; py++) {
    for (let px = 0; px < S; px++) {
      // Subtle painted-metal orange-peel grain + stamped panel grooves & bolt rivets
      const n =
        Math.sin(px * 0.37 + py * 0.21) * 0.08 +
        Math.cos(px * 0.91 - py * 0.73) * 0.06 +
        Math.sin((px * 12.9898 + py * 78.233) * 0.13) * 0.05;
      let val = n;
      // Panel seam lines every 128 px
      if (px % 128 < 2 || py % 128 < 2) val -= 0.48;
      // Subtle rivet bumps near seams
      if ((px % 32 === 6 || px % 32 === 7) && (py % 128 === 8 || py % 128 === 9)) val += 0.38;
      h[py * S + px] = val;
    }
  }

  const strength = 2.0;
  for (let py = 0; py < S; py++) {
    const y0 = (py - 1 + S) % S;
    const y1 = (py + 1) % S;
    for (let px = 0; px < S; px++) {
      const x0 = (px - 1 + S) % S;
      const x1 = (px + 1) % S;
      const dx = (h[py * S + x1] - h[py * S + x0]) * strength;
      const dy = (h[y1 * S + px] - h[y0 * S + px]) * strength;
      const invLen = 1 / Math.hypot(-dx, -dy, 1);
      const o = (py * S + px) * 4;
      data[o] = Math.round(((-dx * invLen) * 0.5 + 0.5) * 255);
      data[o + 1] = Math.round(((-dy * invLen) * 0.5 + 0.5) * 255);
      data[o + 2] = Math.round((invLen * 0.5 + 0.5) * 255);
      data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(3, 3);
  return tex;
}

/**
 * Generates a recessed dark clinical telemetry CRT readout texture for Ward 5 Nurse Station monitors
 * (replaces flat solid-teal slabs with scanlines, ECG trace, and quarantine alert header).
 */
export function createClinicalCrtTexture(): THREE.CanvasTexture {
  const W = 256;
  const H = 128;
  const c = document.createElement('canvas');
  c.width = W;
  c.height = H;
  const ctx = c.getContext('2d')!;

  ctx.fillStyle = '#071416';
  ctx.fillRect(0, 0, W, H);

  // Recessed CRT bezel vignette
  const vig = ctx.createRadialGradient(W * 0.5, H * 0.5, 22, W * 0.5, H * 0.5, W * 0.65);
  vig.addColorStop(0, 'rgba(20, 82, 86, 0.42)');
  vig.addColorStop(1, 'rgba(2, 8, 10, 0.92)');
  ctx.fillStyle = vig;
  ctx.fillRect(0, 0, W, H);

  // Alert header bar
  ctx.fillStyle = 'rgba(210, 52, 42, 0.85)';
  ctx.fillRect(10, 10, W - 20, 16);
  ctx.fillStyle = '#f2f6f8';
  ctx.font = 'bold 10px monospace';
  ctx.fillText('WARD-5 CONTAINMENT // LOCKDOWN', 16, 21);

  // Subtle grid lines
  ctx.strokeStyle = 'rgba(46, 178, 168, 0.16)';
  ctx.lineWidth = 1;
  for (let x = 16; x < W - 12; x += 24) {
    ctx.beginPath();
    ctx.moveTo(x, 32);
    ctx.lineTo(x, H - 12);
    ctx.stroke();
  }
  for (let y = 36; y < H - 12; y += 20) {
    ctx.beginPath();
    ctx.moveTo(10, y);
    ctx.lineTo(W - 10, y);
    ctx.stroke();
  }

  // Green/teal ECG trace
  ctx.strokeStyle = '#38e8c8';
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let x = 14; x < W - 14; x += 3) {
    const t = (x - 14) % 54;
    let dy = 0;
    if (t > 18 && t < 24) dy = -18;
    else if (t >= 24 && t < 29) dy = 10;
    else if (t >= 34 && t < 42) dy = -5;
    if (x === 14) ctx.moveTo(x, 72 + dy);
    else ctx.lineTo(x, 72 + dy);
  }
  ctx.stroke();

  // Telemetry text rows
  ctx.fillStyle = 'rgba(96, 224, 210, 0.78)';
  ctx.font = '9px monospace';
  ctx.fillText('ISO-AIR: NEG  |  BIO-SEAL: BREACH', 14, 108);

  // CRT scanlines
  ctx.fillStyle = 'rgba(0, 0, 0, 0.22)';
  for (let y = 0; y < H; y += 3) {
    ctx.fillRect(0, y, W, 1);
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

// ============================================================================
// 11. HIGH-DETAIL HOLLOW-BAY UH-60 BLACK HAWK HELICOPTER (Shared 5-DC Assembly!)
// ============================================================================

export interface DetailedUH60Options {
  name: string;
  bodyMat: THREE.Material;
  useNodeMaterials: boolean;
  trackGeom: <T extends THREE.BufferGeometry>(g: T) => T;
  trackMat: <T extends THREE.Material>(m: T) => T;
  trackTex?: <T extends THREE.Texture>(t: T) => T;
  /** Optional AssetLoader instance for mounting the real Blender-exported Meshopt+WebP `uh60_blackhawk.glb` */
  assets?: AssetLoader;
  /** Optional unit-livery accent stripe hex (e.g. 0x36d6b8 Ward 5 medevac, 0xe85d38 Sektor-9, 0xd8a832 Sector 7) */
  accentColorHex?: number;
}

/**
 * Generates a 512×512 procedural radial motion-blurred 4-blade main rotor disc alpha texture
 * with raised-cosine blade blur lobes, subtle tip vortex streak rings, and yellow safety tip blur.
 */
function createRotorBlurDiscTexture(): THREE.CanvasTexture {
  const S = 512;
  const c = document.createElement('canvas');
  c.width = S;
  c.height = S;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(S, S);
  const data = img.data;
  const half = S * 0.5;

  for (let y = 0; y < S; y++) {
    const dy = (y - half) / half;
    for (let x = 0; x < S; x++) {
      const dx = (x - half) / half;
      const r = Math.hypot(dx, dy);
      const o = (y * S + x) * 4;
      if (r < 0.08 || r > 0.99) {
        data[o] = 0;
        data[o + 1] = 0;
        data[o + 2] = 0;
        data[o + 3] = 0;
        continue;
      }

      const ang = Math.atan2(dy, dx);
      // 4-blade azimuthal raised-cosine blur lobes + smooth outer feathering (no harsh orange ring)
      const lobe = Math.pow(0.5 + 0.5 * Math.cos(ang * 4.0 + r * 0.55), 1.45);
      const ring = 0.84 + 0.16 * Math.sin(r * 44.0);
      const innerFade = THREE.MathUtils.smoothstep(r, 0.08, 0.22);
      const outerFade = 1.0 - THREE.MathUtils.smoothstep(r, 0.72, 0.99);
      const alpha = THREE.MathUtils.clamp((0.26 + 0.48 * lobe) * ring * innerFade * outerFade, 0, 0.82);

      const isTipStripe = r > 0.82 && r < 0.89;
      const tipMix = isTipStripe ? 0.22 * lobe : 0.0;
      const cr = THREE.MathUtils.lerp(40, 184, tipMix);
      const cg = THREE.MathUtils.lerp(45, 148, tipMix);
      const cb = THREE.MathUtils.lerp(42, 54, tipMix);

      data[o] = Math.round(cr);
      data[o + 1] = Math.round(cg);
      data[o + 2] = Math.round(cb);
      data[o + 3] = Math.round(alpha * 255);
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

/**
 * Paints a weathered US Army CARC Olive-Drab (`#4b563c` / `rgb(75, 86, 60)`) riveted aluminum
 * airframe skin onto the caller's existing CanvasTexture canvas (zero extra textures/draw calls!).
 */
function paintCleanUH60HullTexture(canvas: HTMLCanvasElement): void {
  const w = canvas.width || 512;
  const h = canvas.height || 256;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  // Base US Army CARC Olive-Drab (#4b563c / rgb(75, 86, 60))
  ctx.fillStyle = '#4b563c';
  ctx.fillRect(0, 0, w, h);

  let seed = 4197;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  // Symmetrical aircraft sheet-metal panel grid with authentic weathered olive-drab variance
  const step = 64;
  for (let py = 0; py < h; py += step) {
    for (let px = 0; px < w; px += step) {
      const jitter = Math.floor((rand() - 0.5) * 12);
      ctx.fillStyle = `rgb(${75 + jitter}, ${86 + jitter}, ${60 + Math.floor(jitter * 0.7)})`;
      ctx.fillRect(px + 1, py + 1, step - 2, step - 2);

      // Wet rain-slick directional sheen across each aluminum panel
      const grad = ctx.createLinearGradient(px, py, px, py + step);
      grad.addColorStop(0, 'rgba(170, 184, 150, 0.10)');
      grad.addColorStop(0.5, 'rgba(0, 0, 0, 0)');
      grad.addColorStop(1, 'rgba(14, 18, 12, 0.22)');
      ctx.fillStyle = grad;
      ctx.fillRect(px + 1, py + 1, step - 2, step - 2);
    }
  }

  // Fine brushed grain & turbine exhaust soot streaks along upper panel bands
  for (let i = 0; i < 480; i++) {
    const gx = rand() * w;
    const gy = rand() * h;
    const gw = 10 + rand() * 26;
    ctx.fillStyle = rand() > 0.42 ? 'rgba(16, 20, 14, 0.08)' : 'rgba(168, 180, 144, 0.04)';
    ctx.fillRect(gx, gy, gw, 1.2);
  }
  const sootGrad = ctx.createLinearGradient(0, 0, 0, 72);
  sootGrad.addColorStop(0, 'rgba(14, 16, 13, 0.34)');
  sootGrad.addColorStop(1, 'rgba(14, 16, 13, 0.0)');
  ctx.fillStyle = sootGrad;
  ctx.fillRect(0, 0, w, 72);

  // Recessed dark panel seams + subtle upper-left micro-bevel highlights
  ctx.strokeStyle = 'rgba(14, 18, 12, 0.62)';
  ctx.lineWidth = 1.5;
  for (let x = 0; x <= w; x += step) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
    ctx.stroke();
  }
  for (let y = 0; y <= h; y += step) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }

  ctx.strokeStyle = 'rgba(176, 188, 156, 0.14)';
  ctx.lineWidth = 1;
  for (let x = 0; x < w; x += step) {
    ctx.beginPath();
    ctx.moveTo(x + 2, 0);
    ctx.lineTo(x + 2, h);
    ctx.stroke();
  }
  for (let y = 0; y < h; y += step) {
    ctx.beginPath();
    ctx.moveTo(0, y + 2);
    ctx.lineTo(w, y + 2);
    ctx.stroke();
  }

  // Countersunk structural rivets running neatly along every aluminum skin seam
  ctx.fillStyle = 'rgba(18, 22, 16, 0.48)';
  for (let py = 0; py < h; py += step) {
    for (let px = 0; px < w; px += step) {
      for (let k = 8; k < step; k += 12) {
        ctx.fillRect(px + k, py + 4, 2, 2);
        ctx.fillRect(px + k, py + step - 6, 2, 2);
        ctx.fillRect(px + 4, py + k, 2, 2);
        ctx.fillRect(px + step - 6, py + k, 2, 2);
      }
    }
  }

  // Subtle symmetrical recessed louvered avionics inspection hatches on 2 panel bays (zero text!)
  for (const [hx, hy] of [[80, 80], [336, 144]]) {
    ctx.strokeStyle = 'rgba(14, 18, 12, 0.62)';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(hx, hy, 32, 32);
    ctx.fillStyle = 'rgba(16, 20, 14, 0.42)';
    for (let ly = hy + 6; ly < hy + 28; ly += 6) {
      ctx.fillRect(hx + 5, ly, 22, 2.5);
    }
  }
}

/** Generates a soft radial-feathered dark olive-gunmetal 4-blade rotor motion-blur texture (ZERO bright rim ring!). */
function createTailRotorBlurTexture(): THREE.CanvasTexture {
  const S = 256;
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
      const r = Math.hypot(dx, dy);
      if (r >= 0.98 || r < 0.08) continue;
      const ang = Math.atan2(dy, dx);
      // Feathered 4-blade azimuthal blur streaks fading smoothly to 0 at outer rim (zero rim ring!)
      const lobe = 0.5 + 0.5 * Math.cos(ang * 4.0);
      const trail = Math.pow(0.5 + 0.5 * Math.cos(ang * 4.0 + 0.42), 2.2);
      const innerFade = r < 0.22 ? (r - 0.08) / 0.14 : 1.0;
      const outerFade = r > 0.54 ? Math.pow(Math.max(0, (0.98 - r) / 0.44), 1.6) : 1.0;
      const radialEnv = innerFade * outerFade;
      const radialStreak = 0.84 + 0.16 * Math.sin(r * 46.0 + ang * 2.0);
      const alpha = Math.min(0.56, radialEnv * (0.12 + 0.34 * Math.pow(lobe, 1.5) + 0.16 * trail) * radialStreak);
      const shade = 0.86 + 0.24 * lobe;
      const idx = (y * S + x) * 4;
      d[idx] = Math.round(68 * shade);
      d[idx + 1] = Math.round(76 * shade);
      d[idx + 2] = Math.round(62 * shade);
      d[idx + 3] = Math.round(alpha * 255);
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Toggles the UH-60 cabin PointLight visibility strictly on tier switches (`0` on Low & Mobile).
 */
export function setChopperCabinLightBudget(
  chopper: ArenaChopper | null | undefined,
  maxWorldLights: number
): void {
  const light = chopper?.cabinLight;
  if (!light) return;
  const allow = !detectMobileDevice() && maxWorldLights > 0;
  light.visible = allow;
  light.intensity = allow ? 0.9 : 0.0;
}

export function buildDetailedUH60Helicopter(options: DetailedUH60Options): ArenaChopper {
  const { name, bodyMat, useNodeMaterials, trackGeom, trackMat, trackTex, assets, accentColorHex = 0xd8a832 } = options;

  const glbChopper = assets?.instantiatePropFromCache('assets/models/uh60_blackhawk.glb', undefined, {
    castShadow: true,
    receiveShadow: true
  });
  if (glbChopper) {
    const g = new THREE.Group();
    g.name = name;
    // Single clean feathered dark olive-gunmetal rotor blur texture shared across main & tail discs (0 halo rings!)
    const rawRotorBlurTex = createTailRotorBlurTexture();
    const sharedRotorBlurTex = trackTex ? trackTex(rawRotorBlurTex) : rawRotorBlurTex;
    glbChopper.traverse((obj) => {
      const m = obj as THREE.Mesh;
      if (m.isMesh) {
        if (obj.name.includes('BlurDisc') || obj.name.includes('Glass')) {
          m.castShadow = false;
        }
        const mats = Array.isArray(m.material) ? m.material : [m.material];
        for (const mat of mats) {
          const std = mat as THREE.MeshStandardMaterial;
          if (!std) continue;
          if (obj.name.includes('Glass')) {
            std.opacity = 0.45;
            std.roughness = 0.06;
            std.envMapIntensity = 1.15;
          } else if (obj.name.includes('BlurDisc')) {
            std.map = sharedRotorBlurTex;
            std.color.setHex(0xffffff);
            std.transparent = true;
            std.depthWrite = false;
            std.opacity = 0.85;
            std.roughness = 0.72;
            std.metalness = 0.05;
            std.envMapIntensity = 0.22;
            std.side = THREE.DoubleSide;
            std.needsUpdate = true;
          } else if (obj.name.includes('TailRotor')) {
            // uh60_blackhawk.glb bakes ~0.05 charcoal COLOR_0 onto TailRotor_Blades; disable vertexColors so olive-gunmetal shows!
            std.vertexColors = false;
            std.color.setHex(0x586250);
            std.roughness = 0.58;
            std.metalness = 0.28;
            std.envMapIntensity = 0.62;
            std.needsUpdate = true;
          } else if (obj.name.includes('MainRotor')) {
            // Disable ~0.047 charcoal COLOR_0 baked onto MainRotor_Blades so both rotors read as olive-gunmetal metal
            std.vertexColors = false;
            std.color.setHex(0x4d5648);
            std.roughness = 0.60;
            std.metalness = 0.26;
            std.envMapIntensity = 0.54;
            std.needsUpdate = true;
          } else if (obj.name.includes('Airframe')) {
            std.envMapIntensity = 0.72;
          }
        }
      }
    });
    g.add(glbChopper);

    let cabinLight: THREE.PointLight | undefined;
    if (!detectMobileDevice()) {
      // Positioned low inside aft doorway with restrained intensity so zero orange glint hits the top mast
      cabinLight = new THREE.PointLight(0xffb86c, 0.9, 2.8, 2.0);
      cabinLight.position.set(0.0, 1.15, -0.45);
      cabinLight.castShadow = false;
      cabinLight.name = 'UH60_CabinLight';
      g.add(cabinLight);
    }

    const mainRotor = glbChopper.getObjectByName('MainRotor') ?? new THREE.Group();
    const tailRotor = glbChopper.getObjectByName('TailRotor') ?? new THREE.Group();

    // Attach soft radial-feathered spinning tail rotor blur disc (0 castShadow, YZ plane, no outer halo ring!)
    if (tailRotor.parent) {
      const tailBlurGeom = trackGeom(new THREE.CircleGeometry(1.56, 32));
      tailBlurGeom.rotateY(Math.PI * 0.5);
      const tailBlurMat = trackMat(
        new THREE.MeshStandardMaterial({
          map: sharedRotorBlurTex,
          color: 0xffffff,
          transparent: true,
          opacity: 0.85,
          depthWrite: false,
          roughness: 0.72,
          metalness: 0.05,
          side: THREE.DoubleSide
        })
      );
      tailBlurMat.envMapIntensity = 0.22;
      const tailBlurDisc = new THREE.Mesh(tailBlurGeom, tailBlurMat);
      tailBlurDisc.name = 'TailRotor_BlurDisc';
      tailBlurDisc.castShadow = false;
      tailBlurDisc.receiveShadow = false;
      tailBlurDisc.renderOrder = 3;
      tailRotor.add(tailBlurDisc);
    }

    const strobeMat = trackMat(new THREE.MeshBasicMaterial({ color: 0xff3b2f, transparent: true, opacity: 1.0 }));

    const outerSpotGeom = new THREE.CylinderGeometry(0.16, 2.55, 8.5, 24, 1, true);
    outerSpotGeom.translate(0, -4.25, 0);
    const innerSpotGeom = new THREE.CylinderGeometry(0.08, 1.05, 7.6, 20, 1, true);
    innerSpotGeom.translate(0, -3.8, 0);
    const spotGeom = trackGeom(mergePropParts([outerSpotGeom, innerSpotGeom], { vertexColors: false, ensureUv1: false }));
    const spotMat = trackMat(createVolumetricBeamMaterial(0xdcf0ff, 0.22, useNodeMaterials));
    const spotlightCone = new THREE.Mesh(spotGeom, spotMat);
    spotlightCone.position.set(0, 0.68, 4.92);
    spotlightCone.rotation.x = -0.52;
    g.add(spotlightCone);

    return { group: g, mainRotor, tailRotor, spotlightCone, strobeMat, cabinLight };
  }

  // Replace any legacy grey/text livery canvas with weathered US Army CARC Olive-Drab + wet satin PBR
  const stdBodyMat = bodyMat as THREE.MeshStandardMaterial;
  if (stdBodyMat.map && stdBodyMat.map.image instanceof HTMLCanvasElement) {
    paintCleanUH60HullTexture(stdBodyMat.map.image);
    stdBodyMat.map.anisotropy = 4;
    stdBodyMat.map.needsUpdate = true;
    stdBodyMat.bumpMap = stdBodyMat.map;
    stdBodyMat.bumpScale = 0.012;
    stdBodyMat.roughness = 0.36;
    stdBodyMat.metalness = 0.32;
    stdBodyMat.envMapIntensity = 1.25;
    stdBodyMat.needsUpdate = true;
  }

  const g = new THREE.Group();
  g.name = name;

  const hullParts: THREE.BufferGeometry[] = [];
  const emissiveParts: THREE.BufferGeometry[] = [];

  // Realistic UH-60 military surface vertex-tint palette (multiplies over weathered CARC Olive-Drab bodyMat!)
  const COL_HULL = 0xffffff;       // Main CARC Olive-Drab airframe
  const COL_HULL_SHADE = 0xd9dfd2; // Secondary structural panels, aft fairing, doors
  const COL_DARK_METAL = 0x3b423c; // Turbine cowlings, struts, slide tracks, window frames
  const COL_DECK = 0x262a26;       // Dark armored non-slip interior cabin deck floor
  const COL_BULKHEAD = 0x212420;   // Dark quilted interior soundproofing / cabin walls
  const COL_COCKPIT = 0x15252e;    // Dark smoked reflective ballistic cockpit glass
  const COL_INTAKE = 0x181c1e;     // Recessed engine intakes, exhaust interiors, chin FLIR lens
  const COL_TIRE = 0x1e2225;       // Matte off-road aircraft tires
  const COL_HUB = 0x747e78;        // Anodized landing gear hubs & oleo pistons

  // --- Helper: side-profile extruded fuselage segment (Shape X -> +Z, Shape Y -> +Y, extruded symmetrically in X) ---
  const pushSideExtrude = (
    pts: Array<[number, number]>,
    widthX: number,
    bevel: number,
    colorHex: number,
    offsetX = 0
  ) => {
    const b = Math.min(bevel, widthX * 0.28);
    const depth = Math.max(0.04, widthX - b * 2);
    const shape = new THREE.Shape();
    shape.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) {
      shape.lineTo(pts[i][0], pts[i][1]);
    }
    shape.closePath();
    const eg = new THREE.ExtrudeGeometry(shape, {
      depth,
      bevelEnabled: b > 0.001,
      bevelThickness: b,
      bevelSize: b,
      bevelOffset: 0,
      bevelSegments: 2,
      curveSegments: 10
    });
    eg.translate(0, 0, -depth * 0.5);
    eg.rotateY(-Math.PI / 2); // Shape X -> +Z, Shape Y -> +Y, Extrude Z -> +X
    applyTriplanarUVs(eg, 0.16, 0.22);
    hullParts.push(xformPart(eg, offsetX, 0, 0, 0, 0, 0, colorHex));
  };

  // --- Helper: exact point-to-point cylindrical strut (zero dangling ends!) ---
  const _strutDir = new THREE.Vector3();
  const _strutUp = new THREE.Vector3(0, 1, 0);
  const makeStrut = (
    x0: number,
    y0: number,
    z0: number,
    x1: number,
    y1: number,
    z1: number,
    rTop: number,
    rBot: number,
    segs: number,
    colorHex: number
  ): THREE.BufferGeometry => {
    _strutDir.set(x1 - x0, y1 - y0, z1 - z0);
    const len = Math.max(0.04, _strutDir.length());
    _strutDir.divideScalar(len);
    const cg = new THREE.CylinderGeometry(rTop, rBot, len, segs);
    const ni = cg.toNonIndexed();
    cg.dispose();
    _quat.setFromUnitVectors(_strutUp, _strutDir);
    _pos.set((x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5);
    _scale.set(1, 1, 1);
    _m.compose(_pos, _quat, _scale);
    ni.applyMatrix4(_m);
    if (!ni.getAttribute('normal')) ni.computeVertexNormals();
    if (!ni.getAttribute('uv')) {
      ni.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(ni.attributes.position.count * 2), 2));
    }
    const count = ni.attributes.position.count;
    const cols = new Float32Array(count * 3);
    _col.setHex(colorHex);
    for (let i = 0; i < count; i++) {
      const o = i * 3;
      cols[o] = _col.r;
      cols[o + 1] = _col.g;
      cols[o + 2] = _col.b;
    }
    ni.setAttribute('color', new THREE.BufferAttribute(cols, 3));
    return ni;
  };

  // =========================================================================
  // 1. HOLLOW OPEN TROOP / CARGO BAY (z ∈ [-1.72..+1.02], floor top EXACT y = 1.45!)
  // =========================================================================
  // Lower tapered armored belly hull + fuel cell sponsons (strictly y <= 1.45!)
  hullParts.push(
    // Flat interior troop floor deck: TOP SURFACE AT EXACT LOCAL y = 1.45!
    makeChamferedBox(2.62, 0.22, 2.84, 0.025, 1, 0, 1.34, -0.35, 0, 0, 0, COL_DECK),
    // Tapered lower belly keel pan underneath deck (y = 0.88..1.25)
    makeChamferedBox(2.14, 0.36, 3.35, 0.09, 1, 0, 1.06, -0.3, 0, 0, 0, COL_HULL_SHADE),
    // Port & starboard door sill edge scuff plates (flush with y = 1.45 deck edge)
    makeBox(0.14, 0.05, 2.66, -1.28, 1.43, -0.35, 0, 0, 0, COL_DARK_METAL),
    makeBox(0.14, 0.05, 2.66, 1.28, 1.43, -0.35, 0, 0, 0, COL_DARK_METAL),
    // Longitudinal cargo floor tie-down tracks flush in cabin deck
    makeBox(0.08, 0.014, 2.52, -0.78, 1.452, -0.35, 0, 0, 0, COL_DARK_METAL),
    makeBox(0.08, 0.014, 2.52, 0.78, 1.452, -0.35, 0, 0, 0, COL_DARK_METAL),
    // Low fold-up side jump-seat frames tucked tightly against aft bulkhead (keeps z ∈ [-1.52..0.90] wide open!)
    makeBox(1.85, 0.07, 0.26, 0, 1.88, -1.58, 0, 0, 0, COL_DARK_METAL)
  );

  // Overhead troop cabin roof shell (underside cleanly at y = 2.75 -> 1.30m clear headroom above 1.45 floor!)
  hullParts.push(
    makeChamferedBox(2.66, 0.22, 2.94, 0.05, 1, 0, 2.86, -0.34, 0, 0, 0, COL_HULL),
    // Interior cabin structural ceiling cross-ribs
    makeBox(2.44, 0.06, 0.14, 0, 2.74, 0.65, 0, 0, 0, COL_DARK_METAL),
    makeBox(2.44, 0.06, 0.14, 0, 2.74, -0.35, 0, 0, 0, COL_DARK_METAL),
    makeBox(2.44, 0.06, 0.14, 0, 2.74, -1.35, 0, 0, 0, COL_DARK_METAL),
    // 4 slender vertical armored doorway frame posts (leaves x ∈ [-1.24..1.24], z ∈ [-1.62..0.92] 100% OPEN!)
    makeBox(0.14, 1.34, 0.16, -1.28, 2.11, 0.98, 0, 0, 0, COL_HULL_SHADE),
    makeBox(0.14, 1.34, 0.16, 1.28, 2.11, 0.98, 0, 0, 0, COL_HULL_SHADE),
    makeBox(0.14, 1.34, 0.16, -1.28, 2.11, -1.68, 0, 0, 0, COL_HULL_SHADE),
    makeBox(0.14, 1.34, 0.16, 1.28, 2.11, -1.68, 0, 0, 0, COL_HULL_SHADE)
  );

  // Forward cockpit bulkhead (z = +1.12) with open central aisle peeking into cockpit!
  hullParts.push(
    makeBox(0.84, 1.36, 0.18, -0.84, 2.12, 1.12, 0, 0, 0, COL_BULKHEAD),
    makeBox(0.84, 1.36, 0.18, 0.84, 2.12, 1.12, 0, 0, 0, COL_BULKHEAD),
    makeBox(0.88, 0.34, 0.18, 0, 2.62, 1.12, 0, 0, 0, COL_BULKHEAD)
  );
  // Aft transmission/avionics bulkhead wall (z = -1.78) with recessed equipment panel ribs
  hullParts.push(
    makeBox(2.54, 1.36, 0.22, 0, 2.12, -1.78, 0, 0, 0, COL_BULKHEAD),
    makeBox(0.16, 1.22, 0.08, -0.62, 2.1, -1.66, 0, 0, 0, COL_DARK_METAL),
    makeBox(0.16, 1.22, 0.08, 0.62, 2.1, -1.66, 0, 0, 0, COL_DARK_METAL)
  );

  // Merged 3D Interior Crew Chief & Door Gunner Silhouettes + Olive Gear Crate (0 extra DC!)
  const COL_CREW_SUIT = 0x4b563c;
  const COL_CREW_GEAR = 0x2c3328;
  const COL_HELMET = 0x232823;
  const COL_CRATE_OD = 0x46513a;
  hullParts.push(
    // Olive tactical ordnance / medevac equipment crate strapped aft in open bay
    makeChamferedBox(0.56, 0.40, 0.44, 0.02, 1, -0.46, 1.66, -1.12, 0, 0.14, 0, COL_CRATE_OD),
    makeBox(0.58, 0.04, 0.06, -0.46, 1.86, -1.12, 0, 0.14, 0, COL_DARK_METAL),
    // Crew Chief seated/crouched near port-center bay (-0.34, y=1.45, z=-0.62) looking outward
    makeCyl(0.15, 0.18, 0.48, 10, -0.34, 1.94, -0.62, 0.08, 0, -0.1, COL_CREW_SUIT),
    makeChamferedBox(0.32, 0.34, 0.22, 0.03, 1, -0.34, 1.96, -0.62, 0.08, 0, 0, COL_CREW_GEAR),
    makeCyl(0.06, 0.055, 0.36, 8, -0.24, 1.62, -0.54, 0.55, 0, 0, COL_CREW_SUIT),
    makeCyl(0.06, 0.055, 0.36, 8, -0.44, 1.62, -0.58, 0.55, 0, 0, COL_CREW_SUIT),
    xformPart(new THREE.SphereGeometry(0.125, 12, 10), -0.32, 2.30, -0.60, 0, 0, 0, COL_HELMET),
    makeBox(0.15, 0.09, 0.08, -0.22, 2.29, -0.60, 0, 0, 0, COL_INTAKE),
    // Door Gunner crouched/leaning by starboard open bay (+0.72, y=1.45, z=+0.12) on M240 pintle bar
    makeCyl(0.14, 0.17, 0.52, 10, 0.68, 2.02, 0.14, 0.12, 0, 0.14, COL_CREW_SUIT),
    makeChamferedBox(0.31, 0.34, 0.22, 0.03, 1, 0.68, 2.04, 0.14, 0.12, 0, 0.12, COL_CREW_GEAR),
    makeCyl(0.055, 0.05, 0.44, 8, 0.62, 1.66, 0.22, 0.15, 0, 0.05, COL_CREW_SUIT),
    makeCyl(0.055, 0.05, 0.44, 8, 0.74, 1.66, 0.06, -0.15, 0, 0.05, COL_CREW_SUIT),
    xformPart(new THREE.SphereGeometry(0.125, 12, 10), 0.72, 2.38, 0.16, 0, 0, 0, COL_HELMET),
    makeBox(0.15, 0.09, 0.08, 0.82, 2.37, 0.16, 0, 0, 0, COL_INTAKE),
    // Door gunner pintle mount & M240 barrel silhouette
    makeCyl(0.028, 0.032, 0.56, 8, 1.06, 1.72, 0.28, 0, 0, 0, COL_DARK_METAL),
    makeBox(0.46, 0.09, 0.09, 1.08, 2.02, 0.28, 0, -0.18, 0, COL_INTAKE),
    makeCyl(0.018, 0.022, 0.52, 8, 1.38, 2.03, 0.24, 0, 0, Math.PI / 2, COL_DARK_METAL)
  );

  // Slid-back external armored troop sliding doors parked AFT along fuselage flanks + tubular guide rails
  for (const sx of [-1, 1]) {
    hullParts.push(
      // Door skin parked aft at z ∈ [-3.76..-1.80]
      makeChamferedBox(0.11, 1.22, 1.94, 0.02, 1, sx * 1.4, 2.08, -2.78, 0, 0, 0, COL_HULL_SHADE),
      // Recessed tinted troop-door window
      makeBox(0.05, 0.46, 0.72, sx * 1.44, 2.26, -2.62, 0, 0, 0, COL_COCKPIT),
      // Upper & lower external sliding door rail tracks spanning open bay + aft park zone
      makeCyl(0.032, 0.032, 4.9, 12, sx * 1.38, 2.74, -1.4, Math.PI / 2, 0, 0, COL_DARK_METAL),
      makeCyl(0.032, 0.032, 4.9, 12, sx * 1.38, 1.44, -1.4, Math.PI / 2, 0, 0, COL_DARK_METAL),
      // Livery unit accent stripe along lower fuselage side sill
      makeBox(0.05, 0.14, 2.75, sx * 1.34, 1.24, -0.35, 0, 0, 0, accentColorHex)
    );
  }

  // Localized subtle warm amber interior cabin dome fixture + cockpit MFD + strobe/nav lenses (ZERO flat orange bars!)
  emissiveParts.push(
    xformPart(new THREE.SphereGeometry(0.12, 12, 8), 0.15, 2.71, -0.35, 0, 0, 0, 0xd9862c),
    makeBox(0.24, 0.04, 0.36, -0.58, 2.48, -1.62, 0, 0, 0, 0xc97b28),
    // Glowing cyan cockpit avionics MFD instrument console strip visible from front & cabin!
    makeBox(1.15, 0.12, 0.14, 0, 1.88, 3.42, -0.32, 0, 0, 0x38e8ff),
    // Strobe & wingtip nav emitter lenses (matched to map glowFlameInst coordinates!)
    xformPart(new THREE.SphereGeometry(0.10, 10, 8), 0, 4.18, -10.2, 0, 0, 0, 0xff3828),
    xformPart(new THREE.SphereGeometry(0.055, 10, 8), -2.45, 1.78, 1.0, 0, 0, 0, 0xff261c),
    xformPart(new THREE.SphereGeometry(0.055, 10, 8), 2.45, 1.78, 1.0, 0, 0, 0, 0x22ff6a)
  );

  // =========================================================================
  // 2. CONTOURED AERODYNAMIC NOSE, FLUSH ARMORED COCKPIT CANOPY & CHIN TURRET (z ∈ [+1.08..+6.42])
  // =========================================================================
  // Sleek tapered UH-60 forward cockpit tub & nose avionics cone (side-profile ExtrudeGeometry!)
  pushSideExtrude(
    [
      [1.06, 0.92],
      [3.95, 0.95],
      [5.55, 1.1],
      [6.28, 1.28],
      [6.26, 1.48],
      [5.48, 1.66],
      [4.35, 1.76],
      [1.06, 1.76]
    ],
    2.36,
    0.16,
    COL_HULL
  );
  // Narrower pointed radar radome tip fairing at very front (z = +5.1..+6.44)
  pushSideExtrude(
    [
      [5.1, 1.04],
      [6.18, 1.18],
      [6.44, 1.36],
      [6.15, 1.56],
      [5.1, 1.68]
    ],
    1.52,
    0.18,
    COL_HULL_SHADE
  );

  // Contoured sloped armored cockpit side cheeks + flush recessed triangular quarter-windows (ZERO jutting corners!)
  for (const sx of [-1, 1]) {
    // Full contoured side armored frame flowing cleanly from roof (z=2.88, y=2.88) down to nose cowl (z=4.18, y=1.82)
    pushSideExtrude(
      [
        [1.08, 1.72],
        [4.24, 1.72],
        [4.18, 1.84],
        [2.88, 2.88],
        [1.08, 2.9]
      ],
      0.24,
      0.03,
      COL_HULL,
      sx * 1.06
    );
    // Triangular forward side quarter-window recessed strictly INSIDE the sloped armored cheek frame!
    pushSideExtrude(
      [
        [2.86, 1.88],
        [3.84, 1.88],
        [2.86, 2.64]
      ],
      0.05,
      0.0,
      COL_COCKPIT,
      sx * 1.165
    );
  }

  // Exact windshield slope angle from (z=2.88, y=2.88) -> (z=4.18, y=1.82): atan2(1.30, 1.06) = 0.8867 rad
  const WINDSHIELD_RX = -0.8867;
  hullParts.push(
    // Forward cockpit upper roof cap & armored windshield brow header
    makeChamferedBox(2.38, 0.24, 1.86, 0.05, 1, 0, 2.82, 1.94, 0, 0, 0, COL_HULL),
    makeChamferedBox(2.34, 0.22, 0.4, 0.04, 1, 0, 2.81, 2.88, 0.16, 0, 0, COL_HULL),
    // Lower armored windshield cowl sill seated flush on nose deck
    makeChamferedBox(2.22, 0.18, 0.36, 0.03, 1, 0, 1.82, 4.14, 0.22, 0, 0, COL_HULL),
    // Side crew-chief & pilot door recessed dark smoked windows
    makeBox(0.06, 0.62, 0.72, -1.175, 2.26, 1.56, 0, 0, 0, COL_COCKPIT),
    makeBox(0.06, 0.62, 0.72, 1.175, 2.26, 1.56, 0, 0, 0, COL_COCKPIT),
    makeBox(0.06, 0.62, 0.64, -1.175, 2.26, 2.4, 0, 0, 0, COL_COCKPIT),
    makeBox(0.06, 0.62, 0.64, 1.175, 2.26, 2.4, 0, 0, 0, COL_COCKPIT),
    // Cockpit armored pilot seat backrests visible through smoked glass & forward doorway
    makeBox(0.46, 0.72, 0.14, -0.52, 1.96, 2.28, -0.1, 0, 0, COL_DARK_METAL),
    makeBox(0.46, 0.72, 0.14, 0.52, 1.96, 2.28, -0.1, 0, 0, COL_DARK_METAL),
    // Twin flush recessed smoked ballistic front windshield panes (tucked 4cm strictly inside armored bezel!)
    makeBox(0.84, 1.32, 0.08, -0.47, 2.32, 3.5, WINDSHIELD_RX, 0, 0, COL_COCKPIT),
    makeBox(0.84, 1.32, 0.08, 0.47, 2.32, 3.5, WINDSHIELD_RX, 0, 0, COL_COCKPIT),
    // Armored windshield center spine mullion & outer A-pillars flush with sloped side cheeks
    makeBox(0.14, 1.56, 0.14, 0, 2.34, 3.53, WINDSHIELD_RX, 0, 0, COL_HULL_SHADE),
    makeBox(0.18, 1.58, 0.16, -0.96, 2.34, 3.53, WINDSHIELD_RX, 0, 0, COL_HULL_SHADE),
    makeBox(0.18, 1.58, 0.16, 0.96, 2.34, 3.53, WINDSHIELD_RX, 0, 0, COL_HULL_SHADE),
    // Lower chin observation glazing panes
    makeBox(0.66, 0.24, 0.08, -0.52, 1.26, 4.92, -0.55, 0.14, 0, COL_COCKPIT),
    makeBox(0.66, 0.24, 0.08, 0.52, 1.26, 4.92, -0.55, -0.14, 0, COL_COCKPIT),
    // Under-chin FLIR / searchlight gimbal turret + twin nose pitot tubes & compact wire-strike cutters
    makeCyl(0.24, 0.26, 0.26, 18, 0, 0.86, 4.85, 0, 0, 0, COL_DARK_METAL),
    xformPart(new THREE.SphereGeometry(0.23, 18, 12), 0, 0.72, 4.85, 0, 0, 0, COL_INTAKE),
    makeBox(0.05, 0.28, 0.16, 0, 2.98, 2.66, -0.36, 0, 0, COL_DARK_METAL), // Upper wire-strike cutter
    makeBox(0.05, 0.28, 0.16, 0, 0.84, 4.1, 0.36, 0, 0, COL_DARK_METAL),   // Lower wire-strike cutter
    makeCyl(0.025, 0.032, 0.65, 10, -0.78, 1.62, 5.55, Math.PI / 2, 0, 0, COL_DARK_METAL),
    makeCyl(0.025, 0.032, 0.65, 10, 0.78, 1.62, 5.55, Math.PI / 2, 0, 0, COL_DARK_METAL)
  );

  // =========================================================================
  // 3. TWIN T700 TURBINE NACELLES & TRANSMISSION DOGHOUSE (y ∈ [2.85..3.42])
  // =========================================================================
  // Central transmission "doghouse" spine fairing
  pushSideExtrude(
    [
      [-2.1, 2.86],
      [1.75, 2.86],
      [1.52, 3.24],
      [0.85, 3.36],
      [-1.45, 3.28],
      [-2.1, 3.02]
    ],
    1.16,
    0.09,
    COL_HULL_SHADE
  );

  // Sculpted 24-segment twin turbine engine pods with recessed intakes & canted HIRSS exhaust nozzles
  const nacelleProfile: THREE.Vector2[] = [
    new THREE.Vector2(0.01, -1.95),
    new THREE.Vector2(0.28, -1.95),
    new THREE.Vector2(0.42, -1.55),
    new THREE.Vector2(0.5, -0.75),
    new THREE.Vector2(0.52, 0.75),
    new THREE.Vector2(0.47, 1.55),
    new THREE.Vector2(0.36, 1.88),
    new THREE.Vector2(0.24, 1.92),
    new THREE.Vector2(0.22, 1.72),
    new THREE.Vector2(0.01, 1.72)
  ];
  for (const sx of [-1, 1]) {
    const pod = new THREE.LatheGeometry(nacelleProfile, 24);
    applyTriplanarUVs(pod, 0.3, 0.3);
    hullParts.push(
      xformPart(pod, sx * 0.92, 2.98, 0.05, Math.PI / 2, 0, 0, COL_HULL_SHADE),
      // Dark recessed circular air intake mouth
      makeCyl(0.27, 0.27, 0.14, 20, sx * 0.92, 2.98, 1.92, Math.PI / 2, 0, 0, COL_INTAKE),
      // Angled outboard HIRSS infrared-suppressor exhaust duct + dark exhaust nozzle
      makeChamferedBox(0.52, 0.42, 0.95, 0.05, 1, sx * 1.18, 2.94, -1.78, 0, sx * 0.34, 0, COL_DARK_METAL),
      makeCyl(0.18, 0.21, 0.38, 18, sx * 1.38, 2.92, -2.14, Math.PI / 2, sx * 0.42, 0, COL_INTAKE)
    );
  }

  // =========================================================================
  // 4. ESSS STUB WINGS / STORES PYLONS (anchored at z = +1.0, wingspan ±2.45m!)
  // =========================================================================
  for (const sx of [-1, 1]) {
    hullParts.push(
      // Tapered swept stub-wing airfoil fairing (clear of open troop doors!)
      makeChamferedBox(1.22, 0.24, 1.06, 0.04, 1, sx * 1.82, 1.78, 1.04, 0, sx * -0.14, sx * -0.06, COL_HULL_SHADE),
      // Wingtip nav-light fairing pod centered right at (±2.45, 1.78, 1.0)
      makeChamferedBox(0.22, 0.28, 0.96, 0.04, 1, sx * 2.42, 1.78, 1.0, 0, 0, 0, COL_DARK_METAL),
      // Under-wing twin weapons/rescue hoist hardpoint pylon rack
      makeBox(0.14, 0.32, 0.72, sx * 1.95, 1.54, 1.0, 0, 0, 0, COL_DARK_METAL)
    );
  }

  // =========================================================================
  // 5. TAPERED AFT FUSELAGE, SWEPT TAIL BOOM, VERTICAL FIN & STABILATOR
  // =========================================================================
  // Tapered aft cabin-to-boom transition hull (z ∈ [-4.45..-1.72])
  pushSideExtrude(
    [
      [-4.45, 1.56],
      [-1.72, 0.96],
      [-1.72, 2.86],
      [-2.75, 2.82],
      [-4.45, 2.46]
    ],
    2.12,
    0.18,
    COL_HULL
  );
  // Multi-stage smooth 20-segment cylindrical tail boom angling cleanly up toward tail rotor (z ∈ [-9.7..-4.1])
  hullParts.push(
    makeCyl(0.56, 0.78, 3.1, 20, 0, 2.02, -5.5, Math.PI / 2 - 0.04, 0, 0, COL_HULL),
    makeCyl(0.38, 0.56, 3.1, 20, 0, 2.16, -8.25, Math.PI / 2 - 0.04, 0, 0, COL_HULL),
    // Upper tail-rotor drive-shaft spine fairing & dorsal VHF antenna
    makeChamferedBox(0.32, 0.26, 5.4, 0.04, 2, 0, 2.58, -6.7, -0.04, 0, 0, COL_HULL_SHADE),
    makeBox(0.06, 0.32, 0.14, 0, 2.82, -6.1, 0, 0, 0, COL_DARK_METAL),
    makeBox(0.06, 0.32, 0.14, 0, 2.84, -7.6, 0, 0, 0, COL_DARK_METAL),
    makeCyl(0.025, 0.025, 1.65, 10, 0, 2.94, -6.85, Math.PI / 2, 0, 0, COL_DARK_METAL),
    // Livery tail-boom identification band
    makeCyl(0.52, 0.54, 0.42, 20, 0, 2.1, -6.8, Math.PI / 2 - 0.04, 0, 0, accentColorHex)
  );

  // Iconic swept-back Black Hawk vertical tail fin pylon (reaches y = 4.16 at z = -10.2)
  pushSideExtrude(
    [
      [-10.48, 2.28],
      [-8.78, 1.92],
      [-8.95, 2.48],
      [-9.65, 4.14],
      [-10.34, 4.14],
      [-10.52, 3.25]
    ],
    0.34,
    0.045,
    COL_HULL
  );
  // Canted tail-rotor gearbox fairing pod on starboard/port fin flank
  hullParts.push(
    makeCyl(0.24, 0.3, 0.42, 16, 0.24, 3.32, -10.0, 0, 0, Math.PI / 2 - 0.22, COL_DARK_METAL)
  );

  // Low-mounted wide horizontal stabilator (swept airfoil stabilizer at y = 1.88, z = -9.7)
  hullParts.push(
    makeChamferedBox(3.85, 0.16, 0.88, 0.035, 1, 0, 1.88, -9.72, 0.06, 0, 0, COL_HULL_SHADE),
    makeChamferedBox(0.14, 0.42, 0.86, 0.02, 1, -1.94, 1.94, -9.72, 0, 0, 0, COL_DARK_METAL),
    makeChamferedBox(0.14, 0.42, 0.86, 0.02, 1, 1.94, 1.94, -9.72, 0, 0, 0, COL_DARK_METAL)
  );

  // =========================================================================
  // 6. ARTICULATED MAIN LANDING GEAR & TAILWHEEL (exact point-to-point struts; tires touch y = 0.0!)
  // =========================================================================
  for (const sx of [-1, 1]) {
    hullParts.push(
      // Upper heavy sponson strut arm + exact point-to-point oleo shock & aft drag brace (ZERO dangling ends!)
      makeChamferedBox(0.22, 0.22, 0.72, 0.03, 1, sx * 1.24, 1.12, 1.38, 0, 0, sx * -0.45, COL_HULL_SHADE),
      makeStrut(sx * 1.24, 1.12, 1.38, sx * 1.56, 0.56, 1.38, 0.085, 0.075, 14, COL_DARK_METAL),
      makeStrut(sx * 1.52, 0.64, 1.38, sx * 1.66, 0.44, 1.38, 0.055, 0.055, 12, COL_HUB),
      makeStrut(sx * 1.18, 1.06, 0.9, sx * 1.58, 0.48, 1.36, 0.045, 0.045, 10, COL_DARK_METAL),
      // Smooth 24-segment beveled aircraft tire (r = 0.44 at y = 0.44 -> bottom flush at y = 0.0!) + rim hub
      makeCyl(0.44, 0.44, 0.32, 24, sx * 1.68, 0.44, 1.38, 0, 0, Math.PI / 2, COL_TIRE),
      makeCyl(0.40, 0.40, 0.38, 24, sx * 1.68, 0.44, 1.38, 0, 0, Math.PI / 2, COL_TIRE),
      makeCyl(0.22, 0.22, 0.4, 20, sx * 1.68, 0.44, 1.38, 0, 0, Math.PI / 2, COL_HUB)
    );
  }
  // Aft tailwheel strut & 20-segment rubber tailwheel (bottom at y = 0.03)
  hullParts.push(
    makeStrut(0, 1.82, -8.32, 0, 0.28, -8.68, 0.065, 0.055, 12, COL_DARK_METAL),
    makeCyl(0.23, 0.23, 0.18, 20, 0, 0.26, -8.68, 0, 0, Math.PI / 2, COL_TIRE),
    makeCyl(0.11, 0.11, 0.21, 16, 0, 0.26, -8.68, 0, 0, Math.PI / 2, COL_HUB)
  );

  // Merge complete hollow UH-60 hull into 1 draw call (DC #1)
  const hullGeom = trackGeom(mergePropParts(hullParts, { vertexColors: true, ensureUv1: false }));
  const hull = new THREE.Mesh(hullGeom, bodyMat);
  hull.castShadow = true;
  hull.receiveShadow = true;
  g.add(hull);

  // Merge localized warm amber dome glow + cockpit MFD + strobe/nav lenses (DC #2)
  const emissiveMat = trackMat(
    new THREE.MeshBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.84,
      toneMapped: false
    })
  );
  const cabinEmissiveMesh = new THREE.Mesh(
    trackGeom(mergePropParts(emissiveParts, { vertexColors: true, ensureUv1: false })),
    emissiveMat
  );
  g.add(cabinEmissiveMesh);

  // Kept for backward-compatible ArenaChopper contract (drives pooled tail strobe scale in animateEnvironment)
  const strobeMat = trackMat(new THREE.MeshBasicMaterial({ color: 0xff3b2f, transparent: true, opacity: 1.0 }));

  // =========================================================================
  // 7. SCULPTED 4-BLADE MAIN ROTOR + MOTION-BLUR DISC (DC #3-4) & TAIL ROTOR (DC #5)
  // =========================================================================
  const bladeMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      roughness: 0.42,
      metalness: 0.38
    })
  );

  const COL_ROTOR_DARK = 0x22262b;
  const COL_ROTOR_HUB = 0x454d54;
  const COL_TIP_WARN = 0xe8b832;
  const COL_TIP_RED = 0xc82c22;

  const mainRotorParts: THREE.BufferGeometry[] = [
    // Stepped rotor mast, swashplate ring, upper pitch-control dome & rotor cap
    makeCyl(0.16, 0.2, 0.42, 16, 0, -0.14, 0, 0, 0, 0, COL_ROTOR_HUB),
    makeCyl(0.46, 0.52, 0.14, 16, 0, -0.02, 0, 0, 0, 0, COL_ROTOR_HUB),
    makeCyl(0.38, 0.44, 0.18, 16, 0, 0.1, 0, 0, 0, 0, COL_ROTOR_DARK),
    makeCyl(0.16, 0.34, 0.12, 14, 0, 0.22, 0, 0, 0, 0, COL_ROTOR_HUB)
  ];
  for (let b = 0; b < 4; b++) {
    const ang = (b * Math.PI) / 2;
    const ca = Math.cos(ang);
    const sa = Math.sin(ang);
    // Slimmer composite airfoil blade so the wide motion-blur disc dominates during flight
    mainRotorParts.push(
      makeChamferedBox(0.92, 0.10, 0.22, 0.02, 1, ca * 0.72, 0.04, sa * 0.72, 0, -ang, 0, COL_ROTOR_HUB),
      makeChamferedBox(5.15, 0.055, 0.28, 0.014, 1, ca * 3.72, 0.04, sa * 3.72, 0.08, -ang, 0, COL_ROTOR_DARK),
      makeChamferedBox(0.46, 0.058, 0.26, 0.012, 1, ca * 6.5, 0.04, sa * 6.5, 0.08, -ang, 0, COL_TIP_WARN),
      makeChamferedBox(0.42, 0.052, 0.22, 0.012, 1, ca * 6.9, 0.04, sa * 6.9, 0.08, -ang - 0.16, 0, COL_ROTOR_DARK)
    );
  }
  const mainRotor = new THREE.Mesh(
    trackGeom(mergePropParts(mainRotorParts, { vertexColors: true, ensureUv1: false })),
    bladeMat
  );
  mainRotor.position.set(0, 3.42, 0.4);

  // Wide translucent radial motion-blurred main rotor disc spinning cleanly with mainRotor (+1 DC when visible)
  const blurTexRaw = createRotorBlurDiscTexture();
  const blurTex = trackTex ? trackTex(blurTexRaw) : blurTexRaw;
  const blurDiscGeom = trackGeom(new THREE.CircleGeometry(7.2, 48));
  blurDiscGeom.rotateX(-Math.PI / 2);
  const blurDiscMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: blurTex,
      color: 0xffffff,
      transparent: true,
      opacity: 0.86,
      depthWrite: false,
      roughness: 0.26,
      metalness: 0.12,
      side: THREE.DoubleSide
    })
  );
  const rotorBlurDisc = new THREE.Mesh(blurDiscGeom, blurDiscMat);
  rotorBlurDisc.position.y = 0.045;
  mainRotor.add(rotorBlurDisc);
  g.add(mainRotor);

  const tailRotorParts: THREE.BufferGeometry[] = [
    makeCyl(0.18, 0.22, 0.22, 12, 0, 0, 0, 0, 0, Math.PI / 2, COL_ROTOR_HUB)
  ];
  for (let b = 0; b < 4; b++) {
    const ang = (b * Math.PI) / 2 + Math.PI / 4;
    const cy = Math.cos(ang);
    const cz = Math.sin(ang);
    tailRotorParts.push(
      makeBox(0.065, 1.02, 0.2, 0.06, cy * 0.64, cz * 0.64, ang, 0, 0, COL_ROTOR_DARK),
      makeBox(0.068, 0.22, 0.19, 0.06, cy * 1.24, cz * 1.24, ang, 0, 0, b % 2 === 0 ? COL_TIP_WARN : COL_TIP_RED)
    );
  }
  const tailRotor = new THREE.Mesh(
    trackGeom(mergePropParts(tailRotorParts, { vertexColors: true, ensureUv1: false })),
    bladeMat
  );
  tailRotor.position.set(0.44, 3.32, -10.0);
  g.add(tailRotor);

  // =========================================================================
  // 8. DUAL-LAYER SOFT-FRESNEL VOLUMETRIC XENON SEARCHLIGHT CONE (DC #6)
  // =========================================================================
  const outerSpotGeom = new THREE.CylinderGeometry(0.16, 2.55, 8.5, 24, 1, true);
  outerSpotGeom.translate(0, -4.25, 0);
  const innerSpotGeom = new THREE.CylinderGeometry(0.08, 1.05, 7.6, 20, 1, true);
  innerSpotGeom.translate(0, -3.8, 0);
  const spotGeom = trackGeom(mergePropParts([outerSpotGeom, innerSpotGeom], { vertexColors: false, ensureUv1: false }));
  const spotMat = trackMat(createVolumetricBeamMaterial(0xdcf0ff, 0.21, useNodeMaterials));
  const spotlightCone = new THREE.Mesh(spotGeom, spotMat);
  spotlightCone.position.set(0, 0.64, 4.88);
  spotlightCone.rotation.x = -0.36;
  g.add(spotlightCone);

  return { group: g, mainRotor, tailRotor, spotlightCone, strobeMat };
}

export interface ExtractedPropAsset {
  geometry: THREE.BufferGeometry;
  material: THREE.Material;
}

/**
 * Extracts a single baked BufferGeometry + PBR Material from a preloaded real 3D GLB prop
 * (e.g. `assets/models/props/humvee_m1009.glb`, `ambulance_van.glb`, `hospital_bed.glb`, `concrete_barrier.glb`)
 * ready for 1-draw-call `THREE.InstancedMesh` mounting across all 3 arenas!
 * Optional `scale`, `rotY`, `centerY` normalize the asset cleanly to the arena slot footprint.
 */
/**
 * Converts any KHR_mesh_quantization (`Int16`/`Int8`/`Uint16` or `InterleavedBufferAttribute`)
 * position/normal attribute into uncompressed `Float32Array` `THREE.BufferAttribute` storage
 * BEFORE calling `geom.applyMatrix4()`, `geom.scale()`, or `geom.translate()`.
 * Prevents catastrophic Int16 clamping/crushing on quantized vehicle/prop GLBs!
 */
export function dequantizeBufferGeometry(geom: THREE.BufferGeometry): THREE.BufferGeometry {
  const attrNames = ['position', 'normal'] as const;
  for (let ai = 0; ai < attrNames.length; ai++) {
    const name = attrNames[ai];
    const attr = geom.getAttribute(name);
    if (!attr) continue;
    const needsCopy =
      (attr as THREE.InterleavedBufferAttribute).isInterleavedBufferAttribute ||
      !(attr.array instanceof Float32Array) ||
      attr.normalized;
    if (!needsCopy) continue;
    const count = attr.count;
    const itemSize = attr.itemSize;
    const out = new Float32Array(count * itemSize);
    for (let i = 0; i < count; i++) {
      const o = i * itemSize;
      out[o] = attr.getX(i);
      if (itemSize > 1) out[o + 1] = attr.getY(i);
      if (itemSize > 2) out[o + 2] = attr.getZ(i);
      if (itemSize > 3) out[o + 3] = attr.getW(i);
    }
    geom.setAttribute(name, new THREE.BufferAttribute(out, itemSize, false));
  }
  return geom;
}

export function extractCachedPropMesh(
  assets: AssetLoader,
  url: string,
  options?: {
    scale?: number;
    scaleVec?: [number, number, number];
    rotY?: number;
    offsetY?: number;
    targetWidthX?: number;
    targetHeightY?: number;
    targetDepthZ?: number;
    trackGeom?: <T extends THREE.BufferGeometry>(g: T) => T;
    trackMat?: <T extends THREE.Material>(m: T) => T;
    colorHex?: number;
    roughnessFloor?: number;
    metalnessCap?: number;
  }
): ExtractedPropAsset | null {
  const gltf = assets.getCachedGLTF(url);
  if (!gltf?.scene) return null;

  gltf.scene.updateMatrixWorld(true);
  let bestMesh: THREE.Mesh | null = null;
  let bestVerts = 0;
  gltf.scene.traverse((child) => {
    const m = child as THREE.Mesh;
    if (!m.isMesh || !m.geometry) return;
    const cnt = m.geometry.attributes.position?.count ?? 0;
    if (cnt > bestVerts) {
      bestVerts = cnt;
      bestMesh = m;
    }
  });
  if (!bestMesh) return null;

  const bm = bestMesh as THREE.Mesh;
  const geom = dequantizeBufferGeometry(bm.geometry.clone());
  geom.applyMatrix4(bm.matrixWorld);

  if (options?.rotY) {
    geom.rotateY(options.rotY);
  }
  geom.computeBoundingBox();
  if (geom.boundingBox) {
    const bb = geom.boundingBox;
    const sx = Math.max(1e-4, bb.max.x - bb.min.x);
    const sy = Math.max(1e-4, bb.max.y - bb.min.y);
    const sz = Math.max(1e-4, bb.max.z - bb.min.z);
    if (options?.targetWidthX || options?.targetHeightY || options?.targetDepthZ) {
      const fx = options.targetWidthX ? options.targetWidthX / sx : 1;
      const fy = options.targetHeightY ? options.targetHeightY / sy : 1;
      const fz = options.targetDepthZ ? options.targetDepthZ / sz : 1;
      const uniformF =
        options.targetWidthX && !options.targetHeightY && !options.targetDepthZ
          ? fx
          : options.targetHeightY && !options.targetWidthX && !options.targetDepthZ
          ? fy
          : options.targetDepthZ && !options.targetWidthX && !options.targetHeightY
          ? fz
          : 0;
      if (uniformF > 0) {
        geom.scale(uniformF, uniformF, uniformF);
      } else {
        geom.scale(fx, fy, fz);
      }
    } else if (options?.scaleVec) {
      geom.scale(options.scaleVec[0], options.scaleVec[1], options.scaleVec[2]);
    } else if (options?.scale && options.scale !== 1) {
      geom.scale(options.scale, options.scale, options.scale);
    }
    geom.computeBoundingBox();
    const bb2 = geom.boundingBox!;
    const cx = (bb2.min.x + bb2.max.x) * 0.5;
    const cz = (bb2.min.z + bb2.max.z) * 0.5;
    geom.translate(-cx, -bb2.min.y + (options?.offsetY ?? 0), -cz);
  }
  geom.computeBoundingBox();
  geom.computeBoundingSphere();

  const rawMat = Array.isArray(bm.material) ? bm.material[0] : bm.material;
  let mat: THREE.MeshStandardMaterial;
  if (rawMat && (rawMat as THREE.MeshPhysicalMaterial).isMeshPhysicalMaterial) {
    const pm = rawMat as THREE.MeshPhysicalMaterial;
    if (detectMobileDevice()) {
      mat = new THREE.MeshStandardMaterial({
        name: pm.name,
        color: pm.color.clone(),
        map: pm.map,
        normalMap: pm.normalMap,
        normalScale: pm.normalScale.clone(),
        roughnessMap: pm.roughnessMap,
        metalnessMap: pm.metalnessMap,
        aoMap: pm.aoMap,
        aoMapIntensity: pm.aoMapIntensity,
        emissive: pm.emissive.clone(),
        emissiveMap: pm.emissiveMap,
        emissiveIntensity: pm.emissiveIntensity,
        roughness: pm.roughness,
        metalness: pm.metalness,
        transparent: pm.transparent,
        opacity: pm.opacity,
        alphaTest: pm.alphaTest,
        side: pm.side,
        vertexColors: pm.vertexColors
      });
    } else {
      const clonedPm = pm.clone();
      clonedPm.sheen = 0;
      clonedPm.sheenColor?.setHex(0x000000);
      mat = clonedPm;
    }
  } else {
    mat = (rawMat
      ? rawMat.clone()
      : new THREE.MeshStandardMaterial({ color: 0x9aa4ae, roughness: 0.55, metalness: 0.25 })) as THREE.MeshStandardMaterial;
  }
  if (mat.isMeshStandardMaterial) {
    if (options?.colorHex !== undefined) {
      mat.color.setHex(options.colorHex);
    }
    if (options?.roughnessFloor !== undefined) {
      mat.roughness = Math.max(options.roughnessFloor, mat.roughness ?? 0.5);
    }
    if (options?.metalnessCap !== undefined) {
      mat.metalness = Math.min(options.metalnessCap, mat.metalness ?? 0.35);
    }
    if (geom.getAttribute('color')) {
      mat.vertexColors = true;
    }
  }
  if (options?.trackGeom) options.trackGeom(geom);
  if (options?.trackMat) options.trackMat(mat);

  return { geometry: geom, material: mat };
}

/**
 * Generates a realistic fractured/shattered observation-glass texture (spiderweb bullet/impact cracks,
 * missing jagged blowout hole, frosted dusty corners & glass glint) for Ward 5 Nurse Station panes.
 */
export function createShatteredGlassTexture(): THREE.CanvasTexture {
  const S = 256;
  const c = document.createElement('canvas');
  c.width = S;
  c.height = S;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, S, S);

  // Subtle dusty hospital tempered glass pane fill
  const bg = ctx.createLinearGradient(0, 0, S, S);
  bg.addColorStop(0, 'rgba(130, 170, 185, 0.36)');
  bg.addColorStop(0.5, 'rgba(95, 130, 145, 0.22)');
  bg.addColorStop(1, 'rgba(145, 185, 198, 0.42)');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, S, S);

  // Grime border around frame edge
  ctx.strokeStyle = 'rgba(26, 36, 40, 0.55)';
  ctx.lineWidth = 10;
  ctx.strokeRect(5, 5, S - 10, S - 10);

  // Spiderweb fracture lines radiating from impact epicenter
  const cx = S * 0.56;
  const cy = S * 0.44;
  ctx.strokeStyle = 'rgba(230, 248, 255, 0.78)';
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * Math.PI * 2 + (i % 3) * 0.09;
    const len = 46 + ((i * 37) % 110);
    ctx.lineWidth = i % 3 === 0 ? 1.8 : 1.0;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    const mx = cx + Math.cos(a + 0.06) * (len * 0.52);
    const my = cy + Math.sin(a + 0.06) * (len * 0.52);
    ctx.lineTo(mx, my);
    ctx.lineTo(cx + Math.cos(a) * len, cy + Math.sin(a) * len);
    ctx.stroke();
  }
  // Concentric stress rings
  for (const rad of [24, 46, 74]) {
    ctx.lineWidth = 1.0;
    ctx.strokeStyle = 'rgba(215, 240, 250, 0.55)';
    ctx.beginPath();
    for (let k = 0; k <= 14; k++) {
      const a = (k / 14) * Math.PI * 2;
      const r = rad + ((k * 19) % 9) - 4;
      const px = cx + Math.cos(a) * r;
      const py = cy + Math.sin(a) * r;
      if (k === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.stroke();
  }

  // Jagged blown-out glass hole right at impact center (alpha = 0!)
  ctx.save();
  ctx.globalCompositeOperation = 'destination-out';
  ctx.beginPath();
  for (let k = 0; k < 11; k++) {
    const a = (k / 11) * Math.PI * 2;
    const r = 16 + ((k * 23) % 18);
    const px = cx + Math.cos(a) * r;
    const py = cy + Math.sin(a) * r;
    if (k === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
  ctx.fill();
  ctx.restore();

  // Sharp white glint rim around jagged hole edge
  ctx.strokeStyle = 'rgba(245, 252, 255, 0.92)';
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  for (let k = 0; k < 11; k++) {
    const a = (k / 11) * Math.PI * 2;
    const r = 16 + ((k * 23) % 18);
    const px = cx + Math.cos(a) * r;
    const py = cy + Math.sin(a) * r;
    if (k === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
  ctx.stroke();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

// ============================================================================
// 14. SCULPTED ARENA TERRAIN-RELIEF BUILDERS (0-DC Merged Static Buckets!)
// ============================================================================

/**
 * Normalizes a standalone terrain geometry piece to non-indexed with strictly `{ position, normal, uv }`
 * attributes so it merges cleanly alongside `BoxGeometry` / `CylinderGeometry` in arena builders.
 */
function finalizeTerrainPart(
  geom: THREE.BufferGeometry,
  uvScale = 0.35
): THREE.BufferGeometry {
  const g = geom.index ? geom.toNonIndexed() : geom;
  if (g !== geom) geom.dispose();
  g.computeVertexNormals();
  applyTriplanarUVs(g, uvScale, uvScale);
  for (const key of Object.keys(g.attributes)) {
    if (key !== 'position' && key !== 'normal' && key !== 'uv') {
      g.deleteAttribute(key);
    }
  }
  return g;
}

/**
 * Builds a chamfered/beveled concrete curb, walkway slab, plinth, or loading-dock block centered at
 * `(x, y, z)` with exact outer extents `(w, h, d)` and world-space triplanar UVs (`{position, normal, uv}`).
 */
export function buildBeveledSlabPart(
  w: number,
  h: number,
  d: number,
  x: number,
  y: number,
  z: number,
  bevel = 0.025,
  ry = 0,
  uvScale = 0.34
): THREE.BufferGeometry {
  const b = Math.min(bevel, w * 0.22, h * 0.24, d * 0.22);
  const hx = Math.max(0.004, w * 0.5 - b);
  const hy = Math.max(0.004, h * 0.5 - b);
  const depth = Math.max(0.004, d - b * 2);

  const shape = new THREE.Shape();
  shape.moveTo(-hx, -hy);
  shape.lineTo(hx, -hy);
  shape.lineTo(hx, hy);
  shape.lineTo(-hx, hy);
  shape.closePath();

  const geom = new THREE.ExtrudeGeometry(shape, {
    depth,
    bevelEnabled: true,
    bevelThickness: b,
    bevelSize: b,
    bevelOffset: 0,
    bevelSegments: 1,
    curveSegments: 1
  });
  geom.translate(0, 0, -depth * 0.5);
  if (ry !== 0) {
    geom.rotateY(ry);
  }
  geom.translate(x, y, z);
  return finalizeTerrainPart(geom, uvScale);
}

/**
 * Builds a genuine 3D trapezoidal prism embankment (gravel rail-bed ballast, concrete curb bumper, or
 * sloped berm) resting at `yBase` with top crown at `yBase + height`. Extrudes along `axis` (`'x'` or `'z'`).
 */
export function buildTrapezoidalEmbankmentPart(
  length: number,
  bottomWidth: number,
  topWidth: number,
  height: number,
  x: number,
  yBase: number,
  z: number,
  axis: 'x' | 'z' = 'x',
  uvScale = 0.26,
  ry = 0
): THREE.BufferGeometry {
  const hb = bottomWidth * 0.5;
  const ht = Math.min(hb, topWidth * 0.5);
  const shape = new THREE.Shape();
  shape.moveTo(-hb, 0);
  shape.lineTo(hb, 0);
  shape.lineTo(ht, height);
  shape.lineTo(-ht, height);
  shape.closePath();

  const geom = new THREE.ExtrudeGeometry(shape, {
    depth: Math.max(0.05, length),
    bevelEnabled: false,
    curveSegments: 1
  });
  geom.translate(0, 0, -length * 0.5);
  if (axis === 'x') {
    geom.rotateY(Math.PI / 2);
  }
  if (ry !== 0) {
    geom.rotateY(ry);
  }
  geom.translate(x, yBase, z);
  return finalizeTerrainPart(geom, uvScale);
}

/**
 * Builds a recessed 3D cast-iron storm-drain / foundry floor grating trench strip cleanly above `yBase`
 * (zero coplanar Z-fighting with `y = yBase` floor!) and pushes parts into `outSteelParts` (0 extra DC!).
 */
export function buildDrainageGrateParts(
  cx: number,
  yBase: number,
  cz: number,
  length: number,
  width: number,
  alongAxis: 'x' | 'z',
  outSteelParts: THREE.BufferGeometry[]
): void {
  const pushBox = (bw: number, bh: number, bd: number, px: number, py: number, pz: number) => {
    const g = new THREE.BoxGeometry(bw, bh, bd);
    g.translate(px, py, pz);
    outSteelParts.push(finalizeTerrainPart(g, 0.75));
  };

  const frameW = 0.055;
  const innerW = Math.max(0.12, width - frameW * 2);
  const innerL = Math.max(0.16, length - frameW * 2);
  const barStep = 0.24;
  const barCount = Math.max(2, Math.floor(innerL / barStep));
  const actualStep = innerL / barCount;

  if (alongAxis === 'x') {
    // Recessed dark trough bottom plate (strictly above floor yBase -> zero Z-fight)
    pushBox(innerL, 0.006, innerW, cx, yBase + 0.008, cz);
    // Longitudinal curb frame rails
    pushBox(length, 0.020, frameW, cx, yBase + 0.012, cz - (width - frameW) * 0.5);
    pushBox(length, 0.020, frameW, cx, yBase + 0.012, cz + (width - frameW) * 0.5);
    // End frame caps
    pushBox(frameW, 0.020, innerW, cx - (length - frameW) * 0.5, yBase + 0.012, cz);
    pushBox(frameW, 0.020, innerW, cx + (length - frameW) * 0.5, yBase + 0.012, cz);
    // Center longitudinal stiffener rib
    pushBox(innerL, 0.014, 0.036, cx, yBase + 0.016, cz);
    // Transverse cast-iron grate bars
    for (let i = 1; i < barCount; i++) {
      const bx = cx - innerL * 0.5 + i * actualStep;
      pushBox(0.044, 0.016, innerW, bx, yBase + 0.018, cz);
    }
  } else {
    pushBox(innerW, 0.006, innerL, cx, yBase + 0.008, cz);
    pushBox(frameW, 0.020, length, cx - (width - frameW) * 0.5, yBase + 0.012, cz);
    pushBox(frameW, 0.020, length, cx + (width - frameW) * 0.5, yBase + 0.012, cz);
    pushBox(innerW, 0.020, frameW, cx, yBase + 0.012, cz - (length - frameW) * 0.5);
    pushBox(innerW, 0.020, frameW, cx, yBase + 0.012, cz + (length - frameW) * 0.5);
    pushBox(0.036, 0.014, innerL, cx, yBase + 0.016, cz);
    for (let i = 1; i < barCount; i++) {
      const bz = cz - innerL * 0.5 + i * actualStep;
      pushBox(innerW, 0.016, 0.044, cx, yBase + 0.018, bz);
    }
  }
}

/**
 * Builds a stepped stainless expansion-joint doorway threshold sill plate cleanly above `yBase`
 * (`top = yBase + 0.019m`, ZERO coplanar Z-fighting) pushed into `outSteelParts` (0 extra DC!).
 */
export function buildThresholdPlateParts(
  cx: number,
  yBase: number,
  cz: number,
  length: number,
  width: number,
  alongAxis: 'x' | 'z',
  outSteelParts: THREE.BufferGeometry[]
): void {
  const pushBox = (bw: number, bh: number, bd: number, px: number, py: number, pz: number) => {
    const g = new THREE.BoxGeometry(bw, bh, bd);
    g.translate(px, py, pz);
    outSteelParts.push(finalizeTerrainPart(g, 0.6));
  };
  if (alongAxis === 'x') {
    pushBox(length, 0.024, width, cx, yBase + 0.012, cz);
    pushBox(Math.max(0.1, length - 0.12), 0.026, width * 0.56, cx, yBase + 0.025, cz);
  } else {
    pushBox(width, 0.024, length, cx, yBase + 0.012, cz);
    pushBox(width * 0.56, 0.026, Math.max(0.1, length - 0.12), cx, yBase + 0.025, cz);
  }
}

/**
 * Builds a realistic trapezoidal precast concrete parking wheel-stop (`height = 0.14m`, beveled profile)
 * resting flush on `yBase` for hospital ambulance bays & rail yard parking lots (0 extra DC when merged!).
 */
export function buildParkingWheelStopPart(
  cx: number,
  yBase: number,
  cz: number,
  yaw = 0,
  length = 1.9,
  height = 0.14
): THREE.BufferGeometry {
  return buildTrapezoidalEmbankmentPart(length, 0.24, 0.11, height, cx, yBase, cz, 'x', 0.45, yaw);
}

/**
 * Builds a heavy steel safety pipe bollard anchored in a chamfered concrete footing collar
 * (merged straight into `outConcreteParts` + `outSteelParts` -> 0 extra DC!).
 */
export function buildSafetyBollardParts(
  cx: number,
  yBase: number,
  cz: number,
  height: number,
  outConcreteParts: THREE.BufferGeometry[],
  outSteelParts: THREE.BufferGeometry[]
): void {
  outConcreteParts.push(buildBeveledSlabPart(0.32, 0.14, 0.32, cx, yBase + 0.07, cz, 0.025, 0, 0.5));
  const shaftH = Math.max(0.45, height - 0.14);
  const shaft = new THREE.CylinderGeometry(0.082, 0.088, shaftH, 10);
  shaft.translate(cx, yBase + 0.14 + shaftH * 0.5, cz);
  outSteelParts.push(finalizeTerrainPart(shaft, 0.7));

  const cap = new THREE.CylinderGeometry(0.068, 0.095, 0.055, 10);
  cap.translate(cx, yBase + 0.14 + shaftH + 0.022, cz);
  outSteelParts.push(finalizeTerrainPart(cap, 0.7));

  const ring = new THREE.CylinderGeometry(0.102, 0.102, 0.045, 10);
  ring.translate(cx, yBase + 0.14 + shaftH * 0.74, cz);
  outSteelParts.push(finalizeTerrainPart(ring, 0.7));
}

/**
 * Builds a deterministic, grounded architectural rubble / concrete debris / foundry slag berm
 * with angled fractured chunks embedded slightly below `yBase` (zero floating!) and optional protruding
 * bent steel rebar rods -> 0 extra DC when merged into `concreteParts` + `steelParts`.
 */
export function buildRubbleBermParts(
  cx: number,
  yBase: number,
  cz: number,
  span: number,
  depth: number,
  peakHeight: number,
  yaw: number,
  seed: number,
  outConcreteParts: THREE.BufferGeometry[],
  outSteelParts?: THREE.BufferGeometry[]
): void {
  let s = (Math.abs(Math.floor(seed * 9973)) % 2147483645) + 1;
  const rand = () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };

  const cosY = Math.cos(yaw);
  const sinY = Math.sin(yaw);
  const toWorld = (lx: number, lz: number): [number, number] => [
    cx + lx * cosY + lz * sinY,
    cz - lx * sinY + lz * cosY
  ];

  // Low trapezoidal core debris mound embedded 2cm into floor so zero seam gaps
  outConcreteParts.push(
    buildTrapezoidalEmbankmentPart(
      span * 0.92,
      depth,
      depth * 0.36,
      peakHeight * 0.72,
      cx,
      yBase - 0.015,
      cz,
      'x',
      0.42,
      yaw
    )
  );

  // 6 irregular fractured concrete blocks scattered across the berm
  const chunkCount = 6;
  for (let i = 0; i < chunkCount; i++) {
    const frac = (i / (chunkCount - 1)) - 0.5;
    const lx = frac * span * 0.78 + (rand() - 0.5) * 0.25;
    const lz = (rand() - 0.5) * depth * 0.52;
    const cw = 0.28 + rand() * 0.38;
    const ch = Math.max(0.12, peakHeight * (0.45 + rand() * 0.55));
    const cd = 0.24 + rand() * 0.32;
    const [wx, wz] = toWorld(lx, lz);
    const g = new THREE.BoxGeometry(cw, ch, cd);
    _euler.set((rand() - 0.5) * 0.42, yaw + rand() * Math.PI, (rand() - 0.5) * 0.42);
    _quat.setFromEuler(_euler);
    _pos.set(wx, yBase + ch * 0.34, wz);
    _scale.set(1, 1, 1);
    _m.compose(_pos, _quat, _scale);
    g.applyMatrix4(_m);
    outConcreteParts.push(finalizeTerrainPart(g, 0.55));
  }

  // Optional protruding twisted steel rebar / structural scrap bars
  if (outSteelParts) {
    for (let r = 0; r < 2; r++) {
      const lx = (r === 0 ? -0.24 : 0.22) * span;
      const lz = (rand() - 0.5) * depth * 0.28;
      const [wx, wz] = toWorld(lx, lz);
      const len = 0.55 + rand() * 0.45;
      const bar = new THREE.CylinderGeometry(0.018, 0.022, len, 6);
      _euler.set(0.35 + rand() * 0.45, yaw + rand() * Math.PI, (rand() - 0.5) * 0.65);
      _quat.setFromEuler(_euler);
      _pos.set(wx, yBase + peakHeight * 0.52, wz);
      _scale.set(1, 1, 1);
      _m.compose(_pos, _quat, _scale);
      bar.applyMatrix4(_m);
      outSteelParts.push(finalizeTerrainPart(bar, 0.8));
    }
  }
}

/**
 * Builds an axis-aligned or Y-rotated BoxGeometry whose per-face UVs are scaled in exact world meters
 * compensated for the material's `texture.repeat (repeatX, repeatY)` so long 160m perimeter walls
 * and narrow 1.2m buttress pillars share crisp 1:1 masonry/concrete texel density (+0 extra DC!).
 */
export function makeWorldTiledBox(
  w: number,
  h: number,
  d: number,
  x: number,
  y: number,
  z: number,
  repeatX = 1,
  repeatY = 1,
  tileMeters = 3.6,
  ry = 0
): THREE.BufferGeometry {
  const g = new THREE.BoxGeometry(w, h, d);
  const uv = g.getAttribute('uv');
  if (uv && uv.count >= 24) {
    const denomU = Math.max(0.01, repeatX * tileMeters);
    const denomV = Math.max(0.01, repeatY * tileMeters);
    // BoxGeometry face order: +X (d,h), -X (d,h), +Y (w,d), -Y (w,d), +Z (w,h), -Z (w,h)
    const faceDims: readonly [number, number][] = [
      [d, h],
      [d, h],
      [w, d],
      [w, d],
      [w, h],
      [w, h]
    ];
    for (let f = 0; f < 6; f++) {
      const su = faceDims[f][0] / denomU;
      const sv = faceDims[f][1] / denomV;
      const base = f * 4;
      for (let v = 0; v < 4; v++) {
        uv.setXY(base + v, uv.getX(base + v) * su, uv.getY(base + v) * sv);
      }
    }
    uv.needsUpdate = true;
  }
  _m.makeRotationY(ry);
  _m.setPosition(x, y, z);
  g.applyMatrix4(_m);
  return g;
}



