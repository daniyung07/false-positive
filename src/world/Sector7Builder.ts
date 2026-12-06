import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { AssetLoader } from '../engine/AssetLoader';
import type { PhysicsWorld, StaticBoxCollider } from '../engine/PhysicsWorld';
import { createCutawayStandardMaterial } from '../engine/TSLOcclusion';
import { createRadialGlowTexture, createVolumetricBeamMaterial } from './SkyDome';

export interface MinimapRect {
  x: number;
  z: number;
  w: number;
  h: number;
  angle?: number;
  kind: 'railcar' | 'building' | 'barrier' | 'watchtower' | 'helipad' | 'zone_red' | 'zone_yellow';
}

export interface Sector7Data {
  group: THREE.Group;
  navMeshes: THREE.Mesh[];
  vaultLinks: Array<{ start: [number, number, number]; end: [number, number, number] }>;
  minimapRects: MinimapRect[];
  playerSpawn: THREE.Vector3;
  zombieSpawns: THREE.Vector3[];
  humanSpawns: THREE.Vector3[];
  watchtowerPerches: THREE.Vector3[];
  supplyPoints: THREE.Vector3[];
  bioDrivePoints: THREE.Vector3[];
  radioLogPoints: THREE.Vector3[];
  helipadCenter: THREE.Vector3;
  chopper: {
    group: THREE.Group;
    mainRotor: THREE.Object3D;
    tailRotor: THREE.Object3D;
    spotlightCone: THREE.Mesh;
    strobeMat: THREE.MeshBasicMaterial;
  };
  beaconMeshes: THREE.Mesh[];
  updateVisuals: (timeSec: number, chopperAltitude: number, extractionActive: boolean) => void;
}

function makePositionedBox(w: number, h: number, d: number, x: number, y: number, z: number, ry = 0): THREE.BufferGeometry {
  const g = new THREE.BoxGeometry(w, h, d);
  const m = new THREE.Matrix4();
  m.makeRotationY(ry);
  m.setPosition(x, y, z);
  g.applyMatrix4(m);
  return g;
}

function makePositionedCylinder(rt: number, rb: number, h: number, segs: number, x: number, y: number, z: number, rx = 0, rz = 0): THREE.BufferGeometry {
  const g = new THREE.CylinderGeometry(rt, rb, h, segs);
  const m = new THREE.Matrix4();
  const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, 0, rz));
  m.compose(new THREE.Vector3(x, y, z), q, new THREE.Vector3(1, 1, 1));
  g.applyMatrix4(m);
  return g;
}

function createFireFlameTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 192;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, 128, 192);

  // Turbulent jagged multi-tongue fire plumes (NO smooth ice-cream cone!)
  const tongues: Array<[number, number, number, number, string, string]> = [
    [64, 176, 46, 152, 'rgba(255,105,12,0.72)', 'rgba(170,22,0,0.0)'],
    [42, 178, 28, 128, 'rgba(255,140,22,0.82)', 'rgba(180,35,0,0.0)'],
    [88, 178, 26, 118, 'rgba(255,125,18,0.80)', 'rgba(165,25,0,0.0)'],
    [56, 178, 24, 140, 'rgba(255,195,48,0.92)', 'rgba(240,85,10,0.0)'],
    [74, 178, 20, 112, 'rgba(255,220,90,0.95)', 'rgba(245,110,15,0.0)'],
    [64, 176, 18, 74, 'rgba(255,252,225,1.0)', 'rgba(255,195,60,0.0)']
  ];
  for (let i = 0; i < tongues.length; i++) {
    const [bx, by, w, h, c0, c1] = tongues[i];
    const grad = ctx.createLinearGradient(bx, by, bx, by - h);
    grad.addColorStop(0.0, c0);
    grad.addColorStop(0.55, c0);
    grad.addColorStop(1.0, c1);
    ctx.fillStyle = grad;
    const tipDrift = ((i % 2 === 0 ? -1 : 1) * (6 + i * 3));
    ctx.beginPath();
    ctx.moveTo(bx - w * 0.55, by);
    ctx.bezierCurveTo(bx - w * 0.72, by - h * 0.35, bx - w * 0.12 + tipDrift, by - h * 0.72, bx + tipDrift, by - h);
    ctx.bezierCurveTo(bx + w * 0.28 + tipDrift * 0.5, by - h * 0.68, bx + w * 0.68, by - h * 0.32, bx + w * 0.55, by);
    ctx.closePath();
    ctx.fill();
  }
  // Tiny rising ember sparks above the flames
  for (let s = 0; s < 14; s++) {
    const sx = 30 + ((s * 37) % 68);
    const sy = 14 + ((s * 29) % 72);
    ctx.fillStyle = s % 2 === 0 ? 'rgba(255,225,120,0.92)' : 'rgba(255,130,30,0.82)';
    ctx.beginPath();
    ctx.arc(sx, sy, 1.4 + (s % 3) * 0.7, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createSmokePuffTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d')!;
  const g = ctx.createRadialGradient(32, 32, 3, 32, 32, 31);
  g.addColorStop(0.0, 'rgba(36,38,42,0.52)');
  g.addColorStop(0.55, 'rgba(28,30,34,0.26)');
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

  // Mid-tone steel base (balanced so instanceColor never crushes shadow faces to #000!)
  ctx.fillStyle = '#aeb6bd';
  ctx.fillRect(0, 0, 512, 256);

  // Crisp vertical corrugated ribs with light/shadow bevels
  for (let x = 0; x < 512; x += 16) {
    ctx.fillStyle = '#c5cdd4';
    ctx.fillRect(x, 0, 6, 256);
    ctx.fillStyle = '#8b939b';
    ctx.fillRect(x + 6, 0, 4, 256);
    ctx.fillStyle = '#687078';
    ctx.fillRect(x + 10, 0, 6, 256);
  }

  // Horizontal upper & lower steel framing rails + bolt rivets
  ctx.fillStyle = '#757d84';
  ctx.fillRect(0, 0, 512, 16);
  ctx.fillRect(0, 226, 512, 30);

  // Subtle grime & rust weathering along lower skirt & vertical rain streaks
  const grime = ctx.createLinearGradient(0, 160, 0, 256);
  grime.addColorStop(0, 'rgba(72,44,30,0)');
  grime.addColorStop(1, 'rgba(72,44,30,0.45)');
  ctx.fillStyle = grime;
  ctx.fillRect(0, 160, 512, 96);

  // Authentic stenciled freight cargo ID + subtle white/amber corner reflectors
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

  // Riveted aluminum panel lines & military olive-slate modulation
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
  // Olive-drab lower grime + stenciled military rescue markings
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

function createRotorBlurTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, 128, 128);
  const g = ctx.createRadialGradient(64, 64, 6, 64, 64, 62);
  g.addColorStop(0.0, 'rgba(30,36,42,0.55)');
  g.addColorStop(0.68, 'rgba(38,44,52,0.22)');
  g.addColorStop(0.92, 'rgba(160,185,175,0.28)');
  g.addColorStop(1.0, 'rgba(0,0,0,0)');
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(64, 64, 62, 0, Math.PI * 2);
  ctx.fill();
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
 * - High-craft corrugated railcars, wrecked military Humvees, burning quarantine oil drums,
 *   wet reflective asphalt puddles, soft-Fresnel volumetric floodlight shafts, & dramatic UH-60 Black Hawk.
 * - Merged static geometry + InstancedMesh props (~34 environment draw calls total).
 */
export function buildSector7Arena(
  assets: AssetLoader,
  physics: PhysicsWorld,
  useNodeMaterials: boolean
): Sector7Data {
  const group = new THREE.Group();
  group.name = 'Sector7_UrbanTransitYard';

  const navMeshes: THREE.Mesh[] = [];
  const vaultLinks: Array<{ start: [number, number, number]; end: [number, number, number] }> = [];
  const minimapRects: MinimapRect[] = [];
  const beaconMeshes: THREE.Mesh[] = [];

  // Load real CC0 Poly Haven 1K PBR texture sets with crisp high-density tiling (zero stretched blotches!)
  const asphaltTex = assets.loadPBRSet('asphalt', 22, 16);
  const concreteTex = assets.loadPBRSet('concrete', 6, 4);
  const brickTex = assets.loadPBRSet('brick', 5, 3);
  const gravelTex = assets.loadPBRSet('gravel', 16, 6);
  const rustTex = assets.loadPBRSet('rust', 4, 2);
  const corrugatedTex = assets.loadPBRSet('corrugated', 5, 2);
  const woodTex = assets.loadPBRSet('wood', 2, 2);
  const metalTex = assets.loadPBRSet('metal', 3, 2);

  // Materials (PBR with ARM packed R=AO, G=Roughness, B=Metalness)
  const asphaltMat = new THREE.MeshStandardMaterial({
    map: asphaltTex.diff,
    normalMap: asphaltTex.nor,
    roughnessMap: asphaltTex.arm,
    aoMap: asphaltTex.arm,
    roughness: 0.82,
    metalness: 0.08,
    color: 0xaab2ba
  });

  const gravelMat = new THREE.MeshStandardMaterial({
    map: gravelTex.diff,
    normalMap: gravelTex.nor,
    roughnessMap: gravelTex.arm,
    roughness: 0.94,
    metalness: 0.04,
    color: 0x9b9286
  });

  const concreteMat = new THREE.MeshStandardMaterial({
    map: concreteTex.diff,
    normalMap: concreteTex.nor,
    roughnessMap: concreteTex.arm,
    roughness: 0.86,
    metalness: 0.06,
    color: 0xb2b8bc
  });

  const brickCutawayMat = createCutawayStandardMaterial(
    {
      map: brickTex.diff,
      normalMap: brickTex.nor,
      roughnessMap: brickTex.arm,
      roughness: 0.88,
      metalness: 0.05,
      color: 0xb89c8c
    },
    useNodeMaterials
  );

  const corrugatedCutawayMat = createCutawayStandardMaterial(
    {
      map: corrugatedTex.diff,
      normalMap: corrugatedTex.nor,
      roughnessMap: corrugatedTex.arm,
      metalnessMap: corrugatedTex.arm,
      roughness: 0.72,
      metalness: 0.42,
      color: 0x9aa4ad
    },
    useNodeMaterials
  );

  // High-craft Corrugated Freight Railcar Material with baked bevel ribs, grime, & cargo stencils!
  const railcarTex = createRailcarTexture();
  const railcarSteelMat = new THREE.MeshStandardMaterial({
    map: railcarTex,
    normalMap: corrugatedTex.nor,
    normalScale: new THREE.Vector2(1.25, 1.25),
    roughness: 0.74,
    metalness: 0.18,
    color: 0xffffff
  });

  const rustSteelMat = new THREE.MeshStandardMaterial({
    map: rustTex.diff,
    normalMap: rustTex.nor,
    roughnessMap: rustTex.arm,
    roughness: 0.84,
    metalness: 0.25,
    color: 0xb08a74
  });

  const darkSteelMat = new THREE.MeshStandardMaterial({
    map: metalTex.diff,
    normalMap: metalTex.nor,
    roughnessMap: metalTex.arm,
    roughness: 0.56,
    metalness: 0.52,
    color: 0x6f7c86
  });

  const woodMat = new THREE.MeshStandardMaterial({
    map: woodTex.diff,
    normalMap: woodTex.nor,
    roughnessMap: woodTex.arm,
    roughness: 0.9,
    metalness: 0.04,
    color: 0xa0886d
  });

  // 1. Main 160m x 120m Yard Asphalt Ground (1 draw call)
  const groundGeom = new THREE.PlaneGeometry(164, 124);
  groundGeom.rotateX(-Math.PI / 2);
  const groundMesh = new THREE.Mesh(groundGeom, asphaltMat);
  groundMesh.receiveShadow = true;
  groundMesh.name = 'Sector7_Ground';
  group.add(groundMesh);
  navMeshes.push(groundMesh);

  // 1b. Wet Reflective Rain Puddles across Sector 7 (reflects HDRI sky & gun flashes; 1 draw call!)
  const puddleMat = new THREE.MeshStandardMaterial({
    color: 0x1a222b,
    roughness: 0.07,
    metalness: 0.78,
    transparent: true,
    opacity: 0.52,
    depthWrite: false
  });
  const puddleCoords: Array<[number, number, number, number]> = [
    [-48, -6, 3.8, 2.2], [-34, 10, 4.4, 2.6], [-20, -10, 3.2, 1.9], [-12, 2, 4.2, 2.4],
    [4, -8, 3.6, 2.1], [14, 6, 4.8, 2.5], [24, -6, 3.4, 2.0], [36, 4, 4.0, 2.6],
    [46, -6, 3.5, 2.2], [54, 6, 4.2, 2.4], [-4, 20, 3.9, 2.1], [18, 26, 4.5, 2.3],
    [-26, -24, 4.1, 2.5], [62, -10, 3.6, 2.1]
  ];
  const puddleParts: THREE.BufferGeometry[] = [];
  for (let i = 0; i < puddleCoords.length; i++) {
    const [px, pz, sx, sz] = puddleCoords[i];
    const pg = new THREE.CircleGeometry(1, 14);
    pg.rotateX(-Math.PI / 2);
    pg.scale(sx, 1, sz);
    pg.rotateY(i * 0.85);
    pg.translate(px, 0.02, pz);
    puddleParts.push(pg);
  }
  const puddlesMesh = new THREE.Mesh(mergeGeometries(puddleParts, false), puddleMat);
  puddlesMesh.receiveShadow = true;
  group.add(puddlesMesh);

  // Zone highlight markers for Minimap
  minimapRects.push({ x: -6, z: -38, w: 60, h: 38, kind: 'zone_red' });
  minimapRects.push({ x: 18, z: 36, w: 56, h: 36, kind: 'zone_yellow' });
  minimapRects.push({ x: 58, z: -2, w: 28, h: 28, kind: 'helipad' });

  // 2. Central Switchyard Gravel Railbeds (merged into 1 draw call)
  const gravelParts: THREE.BufferGeometry[] = [];
  const railZLines = [-14, -4, 6, 15];
  for (const rz of railZLines) {
    gravelParts.push(makePositionedBox(128, 0.08, 4.4, -2, 0.04, rz));
  }
  const gravelMesh = new THREE.Mesh(mergeGeometries(gravelParts, false), gravelMat);
  gravelMesh.receiveShadow = true;
  group.add(gravelMesh);

  // 3. Parallel Steel Rails + Instanced Wooden Sleepers
  const railParts: THREE.BufferGeometry[] = [];
  const sleeperPositions: Array<[number, number]> = [];
  for (const rz of railZLines) {
    railParts.push(makePositionedBox(126, 0.12, 0.14, -2, 0.14, rz - 0.75));
    railParts.push(makePositionedBox(126, 0.12, 0.14, -2, 0.14, rz + 0.75));
    for (let sx = -62; sx <= 58; sx += 2.2) {
      sleeperPositions.push([sx, rz]);
    }
  }
  railParts.push(makePositionedBox(36, 0.12, 0.14, 58, 0.14, -19.75));
  railParts.push(makePositionedBox(36, 0.12, 0.14, 58, 0.14, -18.25));

  const railsMesh = new THREE.Mesh(mergeGeometries(railParts, false), darkSteelMat);
  railsMesh.receiveShadow = true;
  group.add(railsMesh);

  const sleeperGeom = new THREE.BoxGeometry(0.28, 0.1, 2.35);
  const sleepersInst = new THREE.InstancedMesh(sleeperGeom, woodMat, sleeperPositions.length);
  sleepersInst.receiveShadow = true;
  const dummy = new THREE.Object3D();
  for (let i = 0; i < sleeperPositions.length; i++) {
    dummy.position.set(sleeperPositions[i][0], 0.09, sleeperPositions[i][1]);
    dummy.rotation.set(0, 0, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    sleepersInst.setMatrixAt(i, dummy.matrix);
  }
  group.add(sleepersInst);

  const brickParts: THREE.BufferGeometry[] = [];
  const concreteParts: THREE.BufferGeometry[] = [];
  const roofParts: THREE.BufferGeometry[] = [];
  const steelParts: THREE.BufferGeometry[] = [];

  const registerStaticCollider = (box: StaticBoxCollider, minimapKind?: MinimapRect['kind']) => {
    physics.addStaticBox(box);
    if (minimapKind) {
      minimapRects.push({
        x: box.cx,
        z: box.cz,
        w: box.hx * 2,
        h: box.hz * 2,
        kind: minimapKind
      });
    }
  };

  // Perimeter Boundary Containment Concrete Walls with Buttress Pillars
  const perimWalls: Array<[number, number, number, number, number, number]> = [
    [160, 4.6, 1.2, 0, 2.3, -60],
    [160, 4.6, 1.2, 0, 2.3, 60],
    [1.2, 4.6, 120, -80, 2.3, 0],
    [1.2, 4.6, 120, 80, 2.3, 0]
  ];
  for (const [w, h, d, x, y, z] of perimWalls) {
    concreteParts.push(makePositionedBox(w, h, d, x, y, z));
  }
  for (let px = -72; px <= 72; px += 16) {
    concreteParts.push(makePositionedBox(1.2, 5.2, 1.8, px, 2.6, -59.6));
    concreteParts.push(makePositionedBox(1.2, 5.2, 1.8, px, 2.6, 59.6));
  }

  // ZONE A: WEST ANNEX
  const westWalls: Array<[number, number, number, number, number, number]> = [
    [1.0, 4.2, 16, -74, 2.1, 0],
    [14, 4.2, 1.0, -67, 2.1, -16],
    [14, 4.2, 1.0, -67, 2.1, 16],
    [1.0, 3.8, 10, -52, 1.9, 0]
  ];
  for (const [w, h, d, x, y, z] of westWalls) {
    brickParts.push(makePositionedBox(w, h, d, x, y, z));
    registerStaticCollider({ cx: x, cy: y, cz: z, hx: w / 2, hy: h / 2, hz: d / 2 }, 'building');
  }
  roofParts.push(makePositionedBox(12, 0.35, 16, -68, 4.35, 0));

  // Overhead Quarantine Checkpoint Gantry Sign at entry to Central Switchyard!
  steelParts.push(
    makePositionedBox(0.45, 6.2, 0.45, -45, 3.1, -8.5),
    makePositionedBox(0.45, 6.2, 0.45, -45, 3.1, 8.5),
    makePositionedBox(0.4, 0.45, 17.5, -45, 6.0, 0)
  );
  const signMesh = new THREE.Mesh(
    new THREE.BoxGeometry(0.22, 1.75, 7.2),
    new THREE.MeshStandardMaterial({ map: createQuarantineSignTexture(), roughness: 0.55, metalness: 0.25 })
  );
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
    brickParts.push(makePositionedBox(w, h, d, x, y, z));
    registerStaticCollider({ cx: x, cy: y, cz: z, hx: w / 2, hy: h / 2, hz: d / 2 }, 'building');
  }
  roofParts.push(makePositionedBox(56, 0.35, 11, -6, 6.3, -49));
  roofParts.push(makePositionedBox(56, 0.35, 7, -6, 6.3, -30));
  for (let tx = -30; tx <= 18; tx += 8) {
    steelParts.push(makePositionedBox(0.45, 0.55, 28, tx, 6.0, -40));
  }

  // ZONE C: YELLOW ZONE — PURGE CORPS OUTPOST (Watchtowers + Bunkers)
  const watchtowerCoords: Array<[number, number]> = [
    [-2, 34],
    [34, 42]
  ];
  const watchtowerPerches: THREE.Vector3[] = [];
  for (const [wx, wz] of watchtowerCoords) {
    watchtowerPerches.push(new THREE.Vector3(wx, 5.2, wz));
    concreteParts.push(makePositionedBox(5.2, 0.45, 5.2, wx, 0.22, wz));
    for (const [ox, oz] of [[-2.1, -2.1], [2.1, -2.1], [-2.1, 2.1], [2.1, 2.1]]) {
      steelParts.push(makePositionedBox(0.38, 6.6, 0.38, wx + ox, 3.3, wz + oz));
    }
    concreteParts.push(makePositionedBox(5.0, 0.3, 5.0, wx, 5.1, wz));
    steelParts.push(makePositionedBox(5.0, 1.05, 0.25, wx, 5.75, wz - 2.38));
    steelParts.push(makePositionedBox(5.0, 1.05, 0.25, wx, 5.75, wz + 2.38));
    steelParts.push(makePositionedBox(0.25, 1.05, 5.0, wx - 2.38, 5.75, wz));
    steelParts.push(makePositionedBox(0.25, 1.05, 5.0, wx + 2.38, 5.75, wz));
    roofParts.push(makePositionedBox(5.6, 0.25, 5.6, wx, 7.6, wz));
    registerStaticCollider({ cx: wx, cy: 2.5, cz: wz, hx: 2.55, hy: 2.5, hz: 2.55 }, 'watchtower');
  }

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
  }

  // ZONE D: CENTRAL SWITCHYARD — 8 DETAILED CORRUGATED FREIGHT RAILCARS (InstancedMesh)
  // Balanced mid-tone weathered industrial colors so shadow faces stay rich corrugated steel, NEVER #000!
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

  // Sculpted corrugated freight car geometry with vertical I-beam ribs, corner castings, doors, & wheel bogies
  const carParts: THREE.BufferGeometry[] = [
    makePositionedBox(13.5, 3.05, 2.9, 0, 2.15, 0),
    makePositionedBox(14.0, 0.36, 3.16, 0, 0.58, 0),
    makePositionedBox(13.9, 0.24, 3.14, 0, 3.76, 0),
    // Corner heavy structural posts
    makePositionedBox(0.35, 3.25, 3.18, -6.68, 2.15, 0),
    makePositionedBox(0.35, 3.25, 3.18, 6.68, 2.15, 0),
    // Center sliding cargo door frame
    makePositionedBox(2.6, 2.85, 3.12, 0.0, 2.12, 0),
    makePositionedBox(2.4, 0.14, 3.18, 0.0, 3.55, 0),
    // Wheel bogies
    makePositionedBox(2.5, 0.56, 2.45, -4.5, 0.3, 0),
    makePositionedBox(2.5, 0.56, 2.45, 4.5, 0.3, 0)
  ];
  for (let rx = -5.6; rx <= 5.6; rx += 1.4) {
    if (Math.abs(rx) < 1.3) continue;
    carParts.push(makePositionedBox(0.18, 3.05, 3.06, rx, 2.15, 0));
  }
  const mergedRailcarGeom = mergeGeometries(carParts, false);
  const railcarInst = new THREE.InstancedMesh(mergedRailcarGeom, railcarSteelMat, railcarSpecs.length);
  railcarInst.castShadow = true;
  railcarInst.receiveShadow = true;
  railcarInst.name = 'Sector7_InstancedRailcars';

  const colorTmp = new THREE.Color();
  for (let i = 0; i < railcarSpecs.length; i++) {
    const c = railcarSpecs[i];
    dummy.position.set(c.x, 0, c.z);
    dummy.rotation.set(0, c.ry, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    railcarInst.setMatrixAt(i, dummy.matrix);
    railcarInst.setColorAt(i, colorTmp.setHex(c.color));

    registerStaticCollider({ cx: c.x, cy: 1.9, cz: c.z, hx: 6.9, hy: 1.9, hz: 1.55 });
    minimapRects.push({ x: c.x, z: c.z, w: 13.8, h: 3.1, angle: c.ry, kind: 'railcar' });

    const bvhBox = new THREE.Mesh(makePositionedBox(13.8, 3.7, 3.05, c.x, 1.9, c.z, c.ry));
    bvhBox.updateMatrixWorld(true);
    physics.registerBVHMesh(bvhBox);
    navMeshes.push(bvhBox);
  }
  if (railcarInst.instanceColor) railcarInst.instanceColor.needsUpdate = true;
  group.add(railcarInst);

  // =========================================================================
  // WRECKED MILITARY ARMORED HUMVEES / QUARANTINE TRUCKS (Instanced 2 draw calls!)
  // =========================================================================
  const vehicleSpecs: Array<[number, number, number]> = [
    [-40, 12, 0.32],
    [-12, -21, -0.18],
    [22, 26, 2.82],
    [40, -14, -0.55]
  ];
  const humveeParts: THREE.BufferGeometry[] = [
    makePositionedBox(2.25, 0.85, 4.75, 0, 0.92, 0), // Armored lower chassis
    makePositionedBox(2.15, 0.78, 2.35, 0, 1.72, -0.25), // Armored cab roof
    makePositionedBox(1.95, 0.65, 1.45, 0, 1.15, 1.6), // Sloped engine hood
    makePositionedBox(2.38, 0.35, 0.25, 0, 0.78, 2.42), // Front steel bullbar
    // 4 chunky military wheels
    makePositionedCylinder(0.46, 0.46, 0.38, 12, -1.12, 0.46, 1.48, 0, Math.PI / 2),
    makePositionedCylinder(0.46, 0.46, 0.38, 12, 1.12, 0.46, 1.48, 0, Math.PI / 2),
    makePositionedCylinder(0.46, 0.46, 0.38, 12, -1.12, 0.46, -1.48, 0, Math.PI / 2),
    makePositionedCylinder(0.46, 0.46, 0.38, 12, 1.12, 0.46, -1.48, 0, Math.PI / 2)
  ];
  const humveeMat = new THREE.MeshStandardMaterial({
    color: 0x3b4437,
    roughness: 0.66,
    metalness: 0.38
  });
  const humveeInst = new THREE.InstancedMesh(mergeGeometries(humveeParts, false), humveeMat, vehicleSpecs.length);
  humveeInst.castShadow = true;
  humveeInst.receiveShadow = true;

  const amberHazardMat = new THREE.MeshStandardMaterial({
    color: 0xffaa18,
    emissive: 0xff8800,
    emissiveIntensity: 2.0,
    roughness: 0.2
  });
  const hazardParts: THREE.BufferGeometry[] = [];
  for (let i = 0; i < vehicleSpecs.length; i++) {
    const [vx, vz, vry] = vehicleSpecs[i];
    dummy.position.set(vx, 0, vz);
    dummy.rotation.set(0, vry, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    humveeInst.setMatrixAt(i, dummy.matrix);
    // Roof emergency lightbar
    const lb = makePositionedBox(1.1, 0.16, 0.26, vx, 2.18, vz, vry);
    hazardParts.push(lb);

    registerStaticCollider({ cx: vx, cy: 1.0, cz: vz, hx: 1.4, hy: 1.0, hz: 2.3 }, 'barrier');
    const bvhV = new THREE.Mesh(makePositionedBox(2.4, 2.1, 4.8, vx, 1.05, vz, vry));
    bvhV.updateMatrixWorld(true);
    physics.registerBVHMesh(bvhV);
  }
  group.add(humveeInst);
  const hazardMesh = new THREE.Mesh(mergeGeometries(hazardParts, false), amberHazardMat);
  group.add(hazardMesh);

  // =========================================================================
  // ZONE E: EAST EXTRACTION POINT — ILLUMINATED CONCRETE HELIPAD & SPUR
  // =========================================================================
  const helipadCenter = new THREE.Vector3(58, 0.25, -2);
  concreteParts.push(makePositionedBox(24, 0.35, 24, helipadCenter.x, 0.17, helipadCenter.z));

  const padMarkMat = new THREE.MeshStandardMaterial({
    color: 0xe6b830,
    emissive: 0x4a3908,
    emissiveIntensity: 0.35,
    roughness: 0.72
  });
  const markParts: THREE.BufferGeometry[] = [
    makePositionedBox(1.1, 0.04, 8.0, helipadCenter.x - 2.6, 0.37, helipadCenter.z),
    makePositionedBox(1.1, 0.04, 8.0, helipadCenter.x + 2.6, 0.37, helipadCenter.z),
    makePositionedBox(5.2, 0.04, 1.1, helipadCenter.x, 0.37, helipadCenter.z),
    makePositionedBox(20, 0.04, 0.45, helipadCenter.x, 0.37, helipadCenter.z - 10),
    makePositionedBox(20, 0.04, 0.45, helipadCenter.x, 0.37, helipadCenter.z + 10),
    makePositionedBox(0.45, 0.04, 20, helipadCenter.x - 10, 0.37, helipadCenter.z),
    makePositionedBox(0.45, 0.04, 20, helipadCenter.x + 10, 0.37, helipadCenter.z)
  ];
  const padMarksMesh = new THREE.Mesh(mergeGeometries(markParts, false), padMarkMat);
  padMarksMesh.receiveShadow = true;
  group.add(padMarksMesh);

  const greenBeaconMat = new THREE.MeshStandardMaterial({
    color: 0x22e868,
    emissive: 0x1ee660,
    emissiveIntensity: 1.9,
    roughness: 0.35
  });
  const greenBeaconParts: THREE.BufferGeometry[] = [];
  const deckHaloTex = createRadialGlowTexture('rgba(50,255,118,0.85)', 'rgba(20,200,80,0.12)');
  const deckHaloMat = new THREE.SpriteMaterial({
    map: deckHaloTex,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    opacity: 0.55
  });
  for (let bx = -10.5; bx <= 10.5; bx += 7) {
    for (const bz of [-10.5, 10.5]) {
      greenBeaconParts.push(makePositionedCylinder(0.14, 0.18, 0.12, 8, helipadCenter.x + bx, 0.41, helipadCenter.z + bz));
      const h = new THREE.Sprite(deckHaloMat);
      h.position.set(helipadCenter.x + bx, 0.48, helipadCenter.z + bz);
      h.scale.set(1.15, 1.15, 1);
      group.add(h);
    }
  }
  const greenBeaconsMesh = new THREE.Mesh(mergeGeometries(greenBeaconParts, false), greenBeaconMat);
  group.add(greenBeaconsMesh);
  beaconMeshes.push(greenBeaconsMesh);

  const redBeaconMat = new THREE.MeshStandardMaterial({
    color: 0xff2e24,
    emissive: 0xff2218,
    emissiveIntensity: 2.2,
    roughness: 0.25
  });
  const redBeaconParts: THREE.BufferGeometry[] = [];
  for (const [rx, rz] of [[-21, -25.4], [9, -25.4], [-32.4, -28]]) {
    const sg = new THREE.SphereGeometry(0.24, 8, 8);
    sg.translate(rx, 4.4, rz);
    redBeaconParts.push(sg);
  }
  const redBeaconsMesh = new THREE.Mesh(mergeGeometries(redBeaconParts, false), redBeaconMat);
  group.add(redBeaconsMesh);
  beaconMeshes.push(redBeaconsMesh);

  // =========================================================================
  // INSTANCED WAIST-HIGH COVER: CONCRETE JERSEY BARRIERS + HAZARD STRIPES
  // =========================================================================
  const barrierSpecs: Array<[number, number, number]> = [
    [-58, -7, 0.15], [-58, 7, -0.15], [-46, -2, Math.PI / 2],
    [-40, -21, 0], [-18, -20, 0.1], [14, -20, -0.1],
    [-14, 1, 0], [22, 2, 0.08], [-20, 14, 0], [6, 15, -0.05],
    [-8, 25, 0.2], [16, 22, 0], [36, 25, -0.22], [16, 33, 0],
    [43, -9, Math.PI / 2], [43, 5, Math.PI / 2], [48, -14, 0.15], [48, 12, -0.15]
  ];
  const barrierGeom = mergeGeometries(
    [
      makePositionedBox(3.4, 0.45, 0.82, 0, 0.225, 0),
      makePositionedBox(3.35, 0.65, 0.42, 0, 0.77, 0)
    ],
    false
  );
  const barriersInst = new THREE.InstancedMesh(barrierGeom, concreteMat, barrierSpecs.length);
  barriersInst.castShadow = true;
  barriersInst.receiveShadow = true;

  const stripeMat = new THREE.MeshStandardMaterial({ map: createHazardStripeTexture(), roughness: 0.7 });
  const stripeInst = new THREE.InstancedMesh(new THREE.BoxGeometry(3.37, 0.16, 0.44), stripeMat, barrierSpecs.length);

  for (let i = 0; i < barrierSpecs.length; i++) {
    const [bx, bz, bry] = barrierSpecs[i];
    dummy.position.set(bx, 0, bz);
    dummy.rotation.set(0, bry, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    barriersInst.setMatrixAt(i, dummy.matrix);

    dummy.position.set(bx, 0.96, bz);
    dummy.updateMatrix();
    stripeInst.setMatrixAt(i, dummy.matrix);

    const isRotated = Math.abs(Math.sin(bry)) > 0.7;
    registerStaticCollider(
      {
        cx: bx,
        cy: 0.55,
        cz: bz,
        hx: isRotated ? 0.5 : 1.75,
        hy: 0.55,
        hz: isRotated ? 1.75 : 0.5,
        isWaistHigh: true
      },
      'barrier'
    );

    const nx = Math.sin(bry) * 1.4;
    const nz = Math.cos(bry) * 1.4;
    vaultLinks.push({
      start: [bx - nx, 0.1, bz - nz],
      end: [bx + nx, 0.1, bz + nz]
    });
  }
  group.add(barriersInst, stripeInst);

  // =========================================================================
  // INDUSTRIAL BARRELS + ANIMATED BURNING QUARANTINE FIRE DRUMS + CRATES
  // =========================================================================
  const barrelCoords: Array<[number, number]> = [
    [-55, -12], [-54, -11.2], [-30, -25], [-12, -31], [11, -33],
    [-25, -8], [4, -9], [18, 9], [-8, 18], [28, 30], [44, 15], [52, -17]
  ];
  const barrelInst = new THREE.InstancedMesh(
    new THREE.CylinderGeometry(0.36, 0.38, 1.05, 10),
    rustSteelMat,
    barrelCoords.length
  );
  barrelInst.castShadow = false;
  barrelInst.receiveShadow = true;
  for (let i = 0; i < barrelCoords.length; i++) {
    const [x, z] = barrelCoords[i];
    dummy.position.set(x, 0.52, z);
    dummy.rotation.set(0, i * 0.9, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    barrelInst.setMatrixAt(i, dummy.matrix);
    barrelInst.setColorAt(i, colorTmp.setHex(i % 3 === 0 ? 0x8f2e24 : i % 3 === 1 ? 0x354857 : 0x515342));
    registerStaticCollider({ cx: x, cy: 0.52, cz: z, hx: 0.42, hy: 0.52, hz: 0.42, isWaistHigh: true });
  }
  if (barrelInst.instanceColor) barrelInst.instanceColor.needsUpdate = true;
  group.add(barrelInst);

  // Central Switchyard painted yellow EVAC road lane dashes (grounds the asphalt visually; 1 draw call!)
  const laneParts: THREE.BufferGeometry[] = [];
  for (let lx = -44; lx <= 38; lx += 6.5) {
    laneParts.push(makePositionedBox(3.4, 0.025, 0.22, lx, 0.02, 1.0));
  }
  const laneMesh = new THREE.Mesh(
    mergeGeometries(laneParts, false),
    new THREE.MeshStandardMaterial({ color: 0xd4a634, roughness: 0.86, metalness: 0.04 })
  );
  laneMesh.receiveShadow = true;
  group.add(laneMesh);

  // Burning Fire Plumes on 6 key quarantine oil drums (jagged multi-tongue alpha-blended fire + rising smoke!)
  const fireBarrelIndices = [0, 3, 5, 7, 8, 11];
  const flameTex = createFireFlameTexture();
  const flameMat = new THREE.MeshBasicMaterial({
    map: flameTex,
    transparent: true,
    opacity: 0.92,
    depthWrite: false,
    side: THREE.DoubleSide
  });
  const smokeTex = createSmokePuffTexture();
  const smokeMat = new THREE.SpriteMaterial({
    map: smokeTex,
    transparent: true,
    depthWrite: false,
    opacity: 0.46
  });
  const flameMeshes: THREE.Group[] = [];
  const fireGlowTex = createRadialGlowTexture('rgba(255,145,40,0.68)', 'rgba(255,62,8,0.14)');
  const fireGlowMat = new THREE.SpriteMaterial({
    map: fireGlowTex,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    opacity: 0.42
  });
  for (const bIdx of fireBarrelIndices) {
    const [fx, fz] = barrelCoords[bIdx];
    const fg = new THREE.Group();
    fg.position.set(fx, 1.00, fz);
    const scales: Array<[number, number, number, number]> = [
      [0.98, 1.48, 0.0, 0.0],
      [0.82, 1.22, 0.09, -0.06],
      [0.74, 1.10, -0.08, 0.07]
    ];
    for (let k = 0; k < 3; k++) {
      const [fw, fh, ox, oz] = scales[k];
      const p = new THREE.Mesh(new THREE.PlaneGeometry(fw, fh), flameMat);
      p.position.set(ox, fh * 0.44, oz);
      p.rotation.y = (k * Math.PI) / 3 + 0.25;
      fg.add(p);
    }
    const glow = new THREE.Sprite(fireGlowMat);
    glow.position.y = 0.54;
    glow.scale.set(2.3, 2.3, 1);
    const smoke1 = new THREE.Sprite(smokeMat);
    smoke1.position.set(0.14, 1.75, -0.08);
    smoke1.scale.set(1.65, 1.65, 1);
    const smoke2 = new THREE.Sprite(smokeMat);
    smoke2.position.set(-0.20, 2.58, 0.14);
    smoke2.scale.set(2.3, 2.3, 1);
    fg.add(glow, smoke1, smoke2);
    group.add(fg);
    flameMeshes.push(fg);
  }

  const crateCoords: Array<[number, number, number]> = [
    [-64, -5, 0.1], [-64, 6, -0.2], [-22, -34, 0.3], [6, -34, -0.15],
    [-10, -10, 0.2], [16, -9, -0.1], [-16, 10, 0.4], [14, 38, 0],
    [30, 34, 0.25], [46, -1, 0], [50, 9, -0.3]
  ];
  const crateInst = new THREE.InstancedMesh(new THREE.BoxGeometry(1.45, 1.05, 1.15), woodMat, crateCoords.length);
  crateInst.castShadow = true;
  crateInst.receiveShadow = true;
  for (let i = 0; i < crateCoords.length; i++) {
    const [x, z, ry] = crateCoords[i];
    dummy.position.set(x, 0.52, z);
    dummy.rotation.set(0, ry, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    crateInst.setMatrixAt(i, dummy.matrix);
    registerStaticCollider({ cx: x, cy: 0.52, cz: z, hx: 0.78, hy: 0.52, hz: 0.65, isWaistHigh: true });
  }
  group.add(crateInst);

  // =========================================================================
  // FLOODLIGHT TOWERS + SOFT-FRESNEL VOLUMETRIC SHAFTS + HALO GLOW SPRITES!
  // (Completely replaces ugly hard-edged flat polygon triangles!)
  // =========================================================================
  const lightTowers: Array<[number, number, number]> = [
    [-44, -18, 0xffdfb0],
    [2, 24, 0xffcf88],
    [32, 24, 0xffcf88],
    [45, -15, 0xcce8ff],
    [70, 12, 0xcce8ff]
  ];

  const coneMat = createVolumetricBeamMaterial(0xffdfa8, 0.22);
  const lampHeadMat = new THREE.MeshBasicMaterial({ color: 0xfff5db });
  const lampHaloTex = createRadialGlowTexture('rgba(255,244,214,0.92)', 'rgba(255,205,130,0.22)');
  const lampHaloMat = new THREE.SpriteMaterial({
    map: lampHaloTex,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    opacity: 0.78
  });

  const coneParts: THREE.BufferGeometry[] = [];
  const headParts: THREE.BufferGeometry[] = [];
  for (const [lx, lz] of lightTowers) {
    steelParts.push(makePositionedCylinder(0.14, 0.22, 9.2, 8, lx, 4.6, lz));
    steelParts.push(makePositionedBox(1.8, 0.22, 0.32, lx, 9.15, lz));
    headParts.push(makePositionedBox(1.45, 0.26, 0.45, lx, 9.05, lz));
    const cg = new THREE.CylinderGeometry(0.55, 5.6, 9.0, 20, 1, true);
    cg.translate(lx, 4.55, lz);
    coneParts.push(cg);

    const halo = new THREE.Sprite(lampHaloMat);
    halo.position.set(lx, 9.1, lz);
    halo.scale.set(4.2, 4.2, 1);
    group.add(halo);
  }
  group.add(new THREE.Mesh(mergeGeometries(headParts, false), lampHeadMat));
  group.add(new THREE.Mesh(mergeGeometries(coneParts, false), coneMat));

  // Merge all static structural meshes by material & index for three-mesh-bvh
  const brickMesh = new THREE.Mesh(mergeGeometries(brickParts, false), brickCutawayMat);
  brickMesh.castShadow = true;
  brickMesh.receiveShadow = true;
  brickMesh.name = 'Sector7_BrickWalls';
  group.add(brickMesh);
  physics.registerBVHMesh(brickMesh);
  navMeshes.push(brickMesh);

  const concreteMesh = new THREE.Mesh(mergeGeometries(concreteParts, false), concreteMat);
  concreteMesh.castShadow = true;
  concreteMesh.receiveShadow = true;
  concreteMesh.name = 'Sector7_ConcreteStructures';
  group.add(concreteMesh);
  physics.registerBVHMesh(concreteMesh);
  navMeshes.push(concreteMesh);

  const roofMesh = new THREE.Mesh(mergeGeometries(roofParts, false), corrugatedCutawayMat);
  roofMesh.castShadow = false;
  roofMesh.receiveShadow = true;
  roofMesh.name = 'Sector7_CutawayRoofs';
  group.add(roofMesh);

  const steelMesh = new THREE.Mesh(mergeGeometries(steelParts, false), darkSteelMat);
  steelMesh.castShadow = false;
  steelMesh.receiveShadow = true;
  steelMesh.name = 'Sector7_SteelInfrastructure';
  group.add(steelMesh);

  // =========================================================================
  // UH-60 BLACK HAWK EXTRACTION HELICOPTER (Matte Olive-Slate Hull + Cabin Light + Fresnel Spotlight)
  // =========================================================================
  const blackHawkMat = new THREE.MeshStandardMaterial({
    map: createBlackHawkTexture(),
    color: 0xffffff,
    roughness: 0.78,
    metalness: 0.22
  });
  const chopper = buildUH60Helicopter(blackHawkMat);
  chopper.group.position.set(helipadCenter.x, 38, helipadCenter.z);
  chopper.group.visible = false;
  group.add(chopper.group);

  // Tactical Spawn & Objective Coordinates (open clear lane spawn!)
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

  const updateVisuals = (timeSec: number, chopperAltitude: number, extractionActive: boolean) => {
    const pulse = 0.65 + 0.35 * Math.sin(timeSec * (extractionActive ? 7.5 : 3.2));
    greenBeaconMat.emissiveIntensity = extractionActive ? 1.5 + pulse * 2.4 : 1.1 + pulse * 0.6;
    redBeaconMat.emissiveIntensity = 1.2 + Math.abs(Math.sin(timeSec * 4.5)) * 1.8;
    amberHazardMat.emissiveIntensity = Math.sin(timeSec * 6.2) > 0 ? 2.4 : 0.25;

    // Turbulent flickering quarantine fire barrels
    for (let i = 0; i < flameMeshes.length; i++) {
      const f = flameMeshes[i];
      const flick = 0.84 + 0.24 * Math.sin(timeSec * 15.5 + i * 2.1) + 0.12 * Math.cos(timeSec * 24.0 + i);
      f.scale.set(0.92 + 0.14 * Math.sin(timeSec * 12 + i), flick, 0.92 + 0.14 * Math.cos(timeSec * 14 + i));
    }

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
  };

  return {
    group,
    navMeshes,
    vaultLinks,
    minimapRects,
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
    updateVisuals
  };
}

function buildUH60Helicopter(bodyMat: THREE.Material): Sector7Data['chopper'] {
  const g = new THREE.Group();
  g.name = 'EVAC04_UH60_BlackHawk';

  const fuselageParts: THREE.BufferGeometry[] = [
    makePositionedBox(2.9, 2.25, 7.6, 0, 1.5, 0),
    makePositionedBox(2.2, 1.45, 2.8, 0, 1.15, 4.7),
    makePositionedBox(1.5, 0.85, 1.4, 0, 0.9, 6.2), // Tapered tactical nose cone
    makePositionedBox(0.92, 0.96, 7.2, 0, 1.9, -6.7), // Tail boom
    makePositionedBox(0.28, 2.35, 1.65, 0, 2.95, -10.0), // Vertical stabilizer fin
    makePositionedBox(3.6, 0.24, 0.9, 0, 1.85, -9.8), // Horizontal stabilator
    makePositionedBox(4.8, 0.36, 1.35, 0, 1.75, 1.0), // Stub weapon pylons
    makePositionedCylinder(0.55, 0.55, 2.8, 10, -1.0, 2.55, 0.4, Math.PI / 2), // Twin T700 turbine nacelles
    makePositionedCylinder(0.55, 0.55, 2.8, 10, 1.0, 2.55, 0.4, Math.PI / 2),
    // Twin landing gear struts & armored rubber tires
    makePositionedBox(0.2, 0.85, 0.24, -1.55, 0.88, 1.2),
    makePositionedBox(0.2, 0.85, 0.24, 1.55, 0.88, 1.2),
    makePositionedCylinder(0.46, 0.46, 0.36, 12, -1.68, 0.46, 1.2, 0, Math.PI / 2),
    makePositionedCylinder(0.46, 0.46, 0.36, 12, 1.68, 0.46, 1.2, 0, Math.PI / 2)
  ];
  const hull = new THREE.Mesh(mergeGeometries(fuselageParts, false), bodyMat);
  hull.castShadow = true;
  g.add(hull);

  // Armored tinted cockpit glass with glowing emerald avionics HUD console inside!
  const cockpitGlass = new THREE.Mesh(
    new THREE.BoxGeometry(2.15, 0.92, 1.85),
    new THREE.MeshStandardMaterial({ color: 0x1e4c52, emissive: 0x165e54, emissiveIntensity: 1.15, roughness: 0.22, metalness: 0.65 })
  );
  cockpitGlass.position.set(0, 1.78, 4.15);
  g.add(cockpitGlass);

  // Open side tactical cabin interior glowing warm emergency amber + real cabin PointLight!
  const cabinGlow = new THREE.Mesh(
    new THREE.BoxGeometry(2.96, 1.15, 2.5),
    new THREE.MeshBasicMaterial({ color: 0xff6e2b })
  );
  cabinGlow.position.set(0, 1.45, -0.4);
  const cabinLight = new THREE.PointLight(0xff8438, 4.5, 18, 1.4);
  cabinLight.position.set(0, 1.35, -0.4);
  cabinLight.castShadow = false;
  g.add(cabinGlow, cabinLight);

  // Red/Green wingtip nav lights + soft additive tail strobe (NO boxy bright white patch!)
  const strobeMat = new THREE.MeshBasicMaterial({ color: 0xff3b2f, transparent: true, opacity: 1.0 });
  const tailStrobe = new THREE.Mesh(new THREE.SphereGeometry(0.22, 8, 8), strobeMat);
  tailStrobe.position.set(0, 4.18, -10.2);
  const portLight = new THREE.Mesh(new THREE.SphereGeometry(0.22, 8, 8), new THREE.MeshBasicMaterial({ color: 0xff2218 }));
  portLight.position.set(-2.45, 1.78, 1.0);
  const stbdLight = new THREE.Mesh(new THREE.SphereGeometry(0.22, 8, 8), new THREE.MeshBasicMaterial({ color: 0x22ff66 }));
  stbdLight.position.set(2.45, 1.78, 1.0);
  g.add(tailStrobe, portLight, stbdLight);

  // Main 4-blade rotor + smooth radial translucent rotor blur disc
  const mainRotor = new THREE.Group();
  mainRotor.position.set(0, 3.18, 0.4);
  const bladeMat = new THREE.MeshStandardMaterial({ color: 0x22262b, roughness: 0.68, metalness: 0.35 });
  const bladeA = new THREE.Mesh(new THREE.BoxGeometry(13.4, 0.08, 0.42), bladeMat);
  const bladeB = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.08, 13.4), bladeMat);
  const rotorBlur = new THREE.Mesh(
    new THREE.PlaneGeometry(13.8, 13.8),
    new THREE.MeshBasicMaterial({
      map: createRotorBlurTexture(),
      transparent: true,
      opacity: 0.55,
      side: THREE.DoubleSide,
      depthWrite: false
    })
  );
  rotorBlur.rotation.x = -Math.PI / 2;
  mainRotor.add(bladeA, bladeB, rotorBlur);
  g.add(mainRotor);

  // Tail rotor
  const tailRotor = new THREE.Group();
  tailRotor.position.set(0.38, 3.25, -10.0);
  tailRotor.add(new THREE.Mesh(new THREE.BoxGeometry(0.08, 2.5, 0.22), bladeMat));
  tailRotor.add(new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.22, 2.5), bladeMat));
  g.add(tailRotor);

  // Soft-Fresnel sweeping searchlight shaft (NO hard-edged triangle borders!)
  const spotGeom = new THREE.CylinderGeometry(0.42, 6.2, 24, 20, 1, true);
  spotGeom.translate(0, -12, 0);
  const spotlightCone = new THREE.Mesh(spotGeom, createVolumetricBeamMaterial(0xd8f0ff, 0.28));
  spotlightCone.position.set(0, 0.45, 4.2);
  g.add(spotlightCone);

  return { group: g, mainRotor, tailRotor, spotlightCone, strobeMat };
}

