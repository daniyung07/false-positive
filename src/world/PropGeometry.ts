import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';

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
