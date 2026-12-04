import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { AssetLoader } from '../engine/AssetLoader';
import type { PhysicsWorld, StaticBoxCollider } from '../engine/PhysicsWorld';
import { createCutawayStandardMaterial } from '../engine/TSLOcclusion';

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

/**
 * Builds flagship 160m x 120m Sector 7: "Urban Transit Yard"
 * - Merged static geometry by PBR material + InstancedMesh props (~22 environment draw calls total).
 * - TSL opacityNode wall-cutaway occlusion shader on tall Freight Depot walls & overhead structures.
 * - Real CC0 Poly Haven 1K PBR texture sets (Diffuse + Normal + ARM).
 * - Registers Rapier + three-mesh-bvh colliders + navcat walkable meshes & off-mesh vault links.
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

  // Load real CC0 Poly Haven 1K PBR texture sets
  const asphaltTex = assets.loadPBRSet('asphalt', 16, 12);
  const concreteTex = assets.loadPBRSet('concrete', 4, 4);
  const brickTex = assets.loadPBRSet('brick', 3, 2);
  const gravelTex = assets.loadPBRSet('gravel', 12, 5);
  const rustTex = assets.loadPBRSet('rust', 2, 1);
  const corrugatedTex = assets.loadPBRSet('corrugated', 3, 2);
  const woodTex = assets.loadPBRSet('wood', 2, 2);
  const metalTex = assets.loadPBRSet('metal', 2, 2);

  // Materials (PBR with ARM packed R=AO, G=Roughness, B=Metalness)
  const asphaltMat = new THREE.MeshStandardMaterial({
    map: asphaltTex.diff,
    normalMap: asphaltTex.nor,
    roughnessMap: asphaltTex.arm,
    aoMap: asphaltTex.arm,
    roughness: 0.88,
    metalness: 0.08,
    color: 0x9aa2a8
  });

  const gravelMat = new THREE.MeshStandardMaterial({
    map: gravelTex.diff,
    normalMap: gravelTex.nor,
    roughnessMap: gravelTex.arm,
    roughness: 0.96,
    metalness: 0.04,
    color: 0x8f8a82
  });

  const concreteMat = new THREE.MeshStandardMaterial({
    map: concreteTex.diff,
    normalMap: concreteTex.nor,
    roughnessMap: concreteTex.arm,
    roughness: 0.86,
    metalness: 0.08,
    color: 0xaab0b2
  });

  // Tall walls & roofs use TSL opacityNode wall-cutaway occlusion material
  const brickCutawayMat = createCutawayStandardMaterial(
    {
      map: brickTex.diff,
      normalMap: brickTex.nor,
      roughnessMap: brickTex.arm,
      roughness: 0.9,
      metalness: 0.05,
      color: 0xa89185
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
      metalness: 0.58,
      color: 0x798287
    },
    useNodeMaterials
  );

  const rustSteelMat = new THREE.MeshStandardMaterial({
    map: rustTex.diff,
    normalMap: rustTex.nor,
    roughnessMap: rustTex.arm,
    metalnessMap: rustTex.arm,
    roughness: 0.76,
    metalness: 0.62,
    color: 0xb28770
  });

  const darkSteelMat = new THREE.MeshStandardMaterial({
    map: metalTex.diff,
    normalMap: metalTex.nor,
    roughnessMap: metalTex.arm,
    metalnessMap: metalTex.arm,
    roughness: 0.52,
    metalness: 0.78,
    color: 0x4b555c
  });

  const woodMat = new THREE.MeshStandardMaterial({
    map: woodTex.diff,
    normalMap: woodTex.nor,
    roughnessMap: woodTex.arm,
    roughness: 0.92,
    metalness: 0.04,
    color: 0x8a7560
  });

  // 1. Main 160m x 120m Yard Asphalt Ground (1 draw call)
  const groundGeom = new THREE.PlaneGeometry(164, 124);
  groundGeom.rotateX(-Math.PI / 2);
  const groundMesh = new THREE.Mesh(groundGeom, asphaltMat);
  groundMesh.receiveShadow = true;
  groundMesh.name = 'Sector7_Ground';
  group.add(groundMesh);
  navMeshes.push(groundMesh);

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

  // 3. Parallel Steel Rails (merged into 1 draw call) + Instanced Wooden Sleepers (1 draw call)
  const railParts: THREE.BufferGeometry[] = [];
  const sleeperPositions: Array<[number, number]> = [];
  for (const rz of railZLines) {
    railParts.push(makePositionedBox(126, 0.12, 0.14, -2, 0.14, rz - 0.75));
    railParts.push(makePositionedBox(126, 0.12, 0.14, -2, 0.14, rz + 0.75));
    for (let sx = -62; sx <= 58; sx += 2.2) {
      sleeperPositions.push([sx, rz]);
    }
  }
  // Emergency extraction train spur leading into Zone E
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

  // Collector arrays for merged static geometry (Brick, Concrete, Corrugated/Roof, Steel)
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

  // Perimeter Boundary Containment Concrete Walls (160m x 120m enclosure)
  const perimWalls: Array<[number, number, number, number, number, number]> = [
    [160, 4.4, 1.2, 0, 2.2, -60],
    [160, 4.4, 1.2, 0, 2.2, 60],
    [1.2, 4.4, 120, -80, 2.2, 0],
    [1.2, 4.4, 120, 80, 2.2, 0]
  ];
  for (const [w, h, d, x, y, z] of perimWalls) {
    concreteParts.push(makePositionedBox(w, h, d, x, y, z));
  }

  // =========================================================================
  // ZONE A: WEST ANNEX (Player Spawn Staging Area — Collapsed Brick Station)
  // =========================================================================
  const westWalls: Array<[number, number, number, number, number, number]> = [
    [1.0, 4.2, 16, -74, 2.1, 0],
    [14, 4.2, 1.0, -67, 2.1, -16],
    [14, 4.2, 1.0, -67, 2.1, 16],
    // Front annex facade with twin flanking alleys (gap at z in [-14,-6] and [6,14])
    [1.0, 3.8, 10, -52, 1.9, 0]
  ];
  for (const [w, h, d, x, y, z] of westWalls) {
    brickParts.push(makePositionedBox(w, h, d, x, y, z));
    registerStaticCollider({ cx: x, cy: y, cz: z, hx: w / 2, hy: h / 2, hz: d / 2 }, 'building');
  }
  // Annex collapsed canopy beam
  roofParts.push(makePositionedBox(12, 0.35, 16, -68, 4.35, 0));

  // =========================================================================
  // ZONE B: RED ZONE — INFESTED FREIGHT DEPOT (North-Central, 60m x 40m)
  // Tall brick train shed with cutaway roof trusses & open bays
  // =========================================================================
  const depotWalls: Array<[number, number, number, number, number, number]> = [
    [54, 6.2, 1.2, -6, 3.1, -54], // Back North Wall
    [1.2, 6.2, 26, -33, 3.1, -41], // West Shed Wall
    [1.2, 6.2, 26, 21, 3.1, -41], // East Shed Wall
    // South Depot Frontage with 3 wide breach doorways for horde spills
    [12, 5.2, 1.1, -27, 2.6, -26],
    [14, 5.2, 1.1, -6, 2.6, -26],
    [12, 5.2, 1.1, 15, 2.6, -26],
    // Interior support brick pillars
    [1.6, 6.0, 1.6, -16, 3.0, -39],
    [1.6, 6.0, 1.6, 4, 3.0, -39]
  ];
  for (const [w, h, d, x, y, z] of depotWalls) {
    brickParts.push(makePositionedBox(w, h, d, x, y, z));
    registerStaticCollider({ cx: x, cy: y, cz: z, hx: w / 2, hy: h / 2, hz: d / 2 }, 'building');
  }
  // Cutaway industrial freight shed roof beams & partial corrugated skylight panels
  roofParts.push(makePositionedBox(56, 0.35, 11, -6, 6.3, -49));
  roofParts.push(makePositionedBox(56, 0.35, 7, -6, 6.3, -30));
  for (let tx = -30; tx <= 18; tx += 8) {
    steelParts.push(makePositionedBox(0.45, 0.55, 28, tx, 6.0, -40));
  }

  // =========================================================================
  // ZONE C: YELLOW ZONE — PURGE CORPS OUTPOST (South-East, 55m x 40m)
  // Two 6.5m Guard Watchtowers + Perimeter Bunkers + Razor-Wire Posts
  // =========================================================================
  const watchtowerCoords: Array<[number, number]> = [
    [-2, 34],
    [34, 42]
  ];
  const watchtowerPerches: THREE.Vector3[] = [];
  for (const [wx, wz] of watchtowerCoords) {
    watchtowerPerches.push(new THREE.Vector3(wx, 5.2, wz));
    // 4 heavy steel support legs + concrete base + 5.2m sniper deck + 1.1m ballistic parapet
    concreteParts.push(makePositionedBox(5.2, 0.45, 5.2, wx, 0.22, wz));
    for (const [ox, oz] of [[-2.1, -2.1], [2.1, -2.1], [-2.1, 2.1], [2.1, 2.1]]) {
      steelParts.push(makePositionedBox(0.38, 6.6, 0.38, wx + ox, 3.3, wz + oz));
    }
    concreteParts.push(makePositionedBox(5.0, 0.3, 5.0, wx, 5.1, wz));
    // Parapet walls around sniper perch
    steelParts.push(makePositionedBox(5.0, 1.05, 0.25, wx, 5.75, wz - 2.38));
    steelParts.push(makePositionedBox(5.0, 1.05, 0.25, wx, 5.75, wz + 2.38));
    steelParts.push(makePositionedBox(0.25, 1.05, 5.0, wx - 2.38, 5.75, wz));
    steelParts.push(makePositionedBox(0.25, 1.05, 5.0, wx + 2.38, 5.75, wz));
    // Watchtower awning roof
    roofParts.push(makePositionedBox(5.6, 0.25, 5.6, wx, 7.6, wz));
    registerStaticCollider({ cx: wx, cy: 2.5, cz: wz, hx: 2.55, hy: 2.5, hz: 2.55 }, 'watchtower');
  }

  // Purge Corps command pillbox & fortified concrete blast walls
  const outpostWalls: Array<[number, number, number, number, number, number]> = [
    [14, 3.2, 1.1, 16, 1.6, 48],
    [1.1, 3.2, 10, 9, 1.6, 43],
    [1.1, 3.2, 10, 23, 1.6, 43],
    // Forward checkpoint concrete bunker cheeks
    [10, 2.4, 1.0, 6, 1.2, 23],
    [10, 2.4, 1.0, 26, 1.2, 23]
  ];
  for (const [w, h, d, x, y, z] of outpostWalls) {
    concreteParts.push(makePositionedBox(w, h, d, x, y, z));
    registerStaticCollider({ cx: x, cy: y, cz: z, hx: w / 2, hy: h / 2, hz: d / 2 }, 'building');
  }
  roofParts.push(makePositionedBox(15, 0.35, 11, 16, 3.35, 43));

  // Perimeter chain-link steel posts lining Zone C
  for (let fx = -10; fx <= 44; fx += 6) {
    steelParts.push(makePositionedCylinder(0.08, 0.08, 3.0, 6, fx, 1.5, 55));
  }

  // =========================================================================
  // ZONE D: CENTRAL SWITCHYARD — 8 DERELICT FREIGHT RAILCARS (InstancedMesh)
  // Staggered figure-8 cover islands breaking sniper sightlines!
  // =========================================================================
  const railcarSpecs: Array<{ x: number; z: number; ry: number; color: number }> = [
    { x: -34, z: -14, ry: 0, color: 0x7c4a38 },
    { x: -6, z: -14, ry: 0.03, color: 0x4f5f68 },
    { x: 24, z: -14, ry: -0.02, color: 0x6b563c },
    { x: -22, z: -4, ry: 0.02, color: 0x5c3e36 },
    { x: 10, z: -4, ry: -0.04, color: 0x475248 },
    { x: -32, z: 6, ry: -0.02, color: 0x5b5852 },
    { x: -2, z: 6, ry: 0.05, color: 0x784434 },
    { x: 26, z: 15, ry: -0.06, color: 0x45535c }
  ];

  // Build detailed composite freight car geometry (hull + ribs + bogies + ladders = 1 InstancedMesh!)
  const carParts: THREE.BufferGeometry[] = [
    makePositionedBox(13.6, 3.1, 2.95, 0, 2.15, 0), // Main corrugated freight hull
    makePositionedBox(14.0, 0.35, 3.15, 0, 0.58, 0), // Steel underframe chassis
    makePositionedBox(13.8, 0.22, 3.1, 0, 3.78, 0), // Roof overhang lip
    // Structural vertical side ribs
    makePositionedBox(0.22, 3.15, 3.12, -5.0, 2.15, 0),
    makePositionedBox(0.22, 3.15, 3.12, -2.5, 2.15, 0),
    makePositionedBox(0.22, 3.15, 3.12, 0.0, 2.15, 0),
    makePositionedBox(0.22, 3.15, 3.12, 2.5, 2.15, 0),
    makePositionedBox(0.22, 3.15, 3.12, 5.0, 2.15, 0),
    // Front & rear wheel bogies
    makePositionedBox(2.4, 0.55, 2.5, -4.5, 0.3, 0),
    makePositionedBox(2.4, 0.55, 2.5, 4.5, 0.3, 0)
  ];
  const mergedRailcarGeom = mergeGeometries(carParts, false);
  const railcarInst = new THREE.InstancedMesh(mergedRailcarGeom, rustSteelMat, railcarSpecs.length);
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

    // Collider & Minimap footprint (solid full-height cover breaking sniper sightlines)
    registerStaticCollider({ cx: c.x, cy: 1.9, cz: c.z, hx: 6.9, hy: 1.9, hz: 1.55 });
    minimapRects.push({ x: c.x, z: c.z, w: 13.8, h: 3.1, angle: c.ry, kind: 'railcar' });

    // Also add proxy mesh for BVH bullet & TPS camera raycasting against each railcar
    const bvhBox = new THREE.Mesh(makePositionedBox(13.8, 3.7, 3.05, c.x, 1.9, c.z, c.ry));
    bvhBox.updateMatrixWorld(true);
    physics.registerBVHMesh(bvhBox);
    navMeshes.push(bvhBox);
  }
  if (railcarInst.instanceColor) railcarInst.instanceColor.needsUpdate = true;
  group.add(railcarInst);

  // =========================================================================
  // ZONE E: EAST EXTRACTION POINT — ILLUMINATED CONCRETE HELIPAD & SPUR
  // =========================================================================
  const helipadCenter = new THREE.Vector3(58, 0.25, -2);
  concreteParts.push(makePositionedBox(24, 0.35, 24, helipadCenter.x, 0.17, helipadCenter.z));

  // Painted yellow H-marking & perimeter safety ring (merged 1 draw call)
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
    // Outer square safety lines
    makePositionedBox(20, 0.04, 0.45, helipadCenter.x, 0.37, helipadCenter.z - 10),
    makePositionedBox(20, 0.04, 0.45, helipadCenter.x, 0.37, helipadCenter.z + 10),
    makePositionedBox(0.45, 0.04, 20, helipadCenter.x - 10, 0.37, helipadCenter.z),
    makePositionedBox(0.45, 0.04, 20, helipadCenter.x + 10, 0.37, helipadCenter.z)
  ];
  const padMarksMesh = new THREE.Mesh(mergeGeometries(markParts, false), padMarkMat);
  padMarksMesh.receiveShadow = true;
  group.add(padMarksMesh);

  // Glowing green landing beacons around the helipad (merged into 1 draw call!)
  const greenBeaconMat = new THREE.MeshStandardMaterial({
    color: 0x35ff75,
    emissive: 0x22ee66,
    emissiveIntensity: 2.2,
    roughness: 0.2
  });
  const greenBeaconParts: THREE.BufferGeometry[] = [];
  for (let bx = -10.5; bx <= 10.5; bx += 7) {
    for (const bz of [-10.5, 10.5]) {
      greenBeaconParts.push(makePositionedCylinder(0.18, 0.24, 0.34, 8, helipadCenter.x + bx, 0.52, helipadCenter.z + bz));
    }
  }
  const greenBeaconsMesh = new THREE.Mesh(mergeGeometries(greenBeaconParts, false), greenBeaconMat);
  group.add(greenBeaconsMesh);
  beaconMeshes.push(greenBeaconsMesh);

  // Red warning beacons on Zone B Infested Freight Depot (merged into 1 draw call!)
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
  // INSTANCED WAIST-HIGH COVER: CONCRETE JERSEY BARRIERS (1.1m) + OFF-MESH VAULTS
  // =========================================================================
  const barrierSpecs: Array<[number, number, number]> = [
    // Zone A starter cover
    [-58, -7, 0.15],
    [-58, 7, -0.15],
    [-46, -2, Math.PI / 2],
    // Central switchyard tactical lanes
    [-40, -21, 0],
    [-18, -20, 0.1],
    [14, -20, -0.1],
    [-14, 1, 0],
    [22, 2, 0.08],
    [-20, 14, 0],
    [6, 15, -0.05],
    // Zone C Purge Corps checkpoint firing lanes
    [-8, 25, 0.2],
    [16, 22, 0],
    [36, 25, -0.22],
    [16, 33, 0],
    // Zone E Helipad approach cover
    [43, -9, Math.PI / 2],
    [43, 5, Math.PI / 2],
    [48, -14, 0.15],
    [48, 12, -0.15]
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
  for (let i = 0; i < barrierSpecs.length; i++) {
    const [bx, bz, bry] = barrierSpecs[i];
    dummy.position.set(bx, 0, bz);
    dummy.rotation.set(0, bry, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    barriersInst.setMatrixAt(i, dummy.matrix);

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

    // Off-mesh vault connection across waist-high concrete barriers for Rabid Sprinters & Night Stalkers!
    const nx = Math.sin(bry) * 1.4;
    const nz = Math.cos(bry) * 1.4;
    vaultLinks.push({
      start: [bx - nx, 0.1, bz - nz],
      end: [bx + nx, 0.1, bz + nz]
    });
  }
  group.add(barriersInst);

  // =========================================================================
  // INSTANCED INDUSTRIAL PROPS: METAL BARRELS + MILITARY CRATES (2 draw calls)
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
    barrelInst.setColorAt(i, colorTmp.setHex(i % 3 === 0 ? 0x993529 : i % 3 === 1 ? 0x3b4f5e : 0x5c5c4a));
    registerStaticCollider({ cx: x, cy: 0.52, cz: z, hx: 0.42, hy: 0.52, hz: 0.42, isWaistHigh: true });
  }
  if (barrelInst.instanceColor) barrelInst.instanceColor.needsUpdate = true;
  group.add(barrelInst);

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
  // FLOODLIGHT TOWERS + VOLUMETRIC LIGHT CONES (Zero shadow PointLights!)
  // =========================================================================
  const lightTowers: Array<[number, number, number]> = [
    [-44, -18, 0xffe4b5],
    [2, 24, 0xffcc77],
    [32, 24, 0xffcc77],
    [45, -15, 0xcceeff],
    [70, 12, 0xcceeff]
  ];
  // Soft vertical alpha-gradient haze texture so floodlights look atmospheric instead of hard triangles
  const beamCanvas = document.createElement('canvas');
  beamCanvas.width = 16;
  beamCanvas.height = 128;
  const bCtx = beamCanvas.getContext('2d')!;
  const grad = bCtx.createLinearGradient(0, 0, 0, 128);
  grad.addColorStop(0.0, 'rgba(255,255,255,0.65)');
  grad.addColorStop(0.35, 'rgba(255,255,255,0.28)');
  grad.addColorStop(1.0, 'rgba(255,255,255,0.0)');
  bCtx.fillStyle = grad;
  bCtx.fillRect(0, 0, 16, 128);
  const beamAlpha = new THREE.CanvasTexture(beamCanvas);

  const coneMat = new THREE.MeshBasicMaterial({
    color: 0xffdea8,
    alphaMap: beamAlpha,
    transparent: true,
    opacity: 0.14,
    side: THREE.DoubleSide,
    depthWrite: false,
    blending: THREE.AdditiveBlending
  });
  const lampHeadMat = new THREE.MeshBasicMaterial({ color: 0xfff0cc });
  const coneParts: THREE.BufferGeometry[] = [];
  const headParts: THREE.BufferGeometry[] = [];
  for (const [lx, lz] of lightTowers) {
    steelParts.push(makePositionedCylinder(0.14, 0.2, 9.2, 6, lx, 4.6, lz));
    headParts.push(makePositionedBox(1.5, 0.35, 0.5, lx, 9.2, lz));
    const cg = new THREE.CylinderGeometry(0.45, 5.4, 9.0, 14, 1, true);
    cg.translate(lx, 4.6, lz);
    coneParts.push(cg);
  }
  group.add(new THREE.Mesh(mergeGeometries(headParts, false), lampHeadMat));
  group.add(new THREE.Mesh(mergeGeometries(coneParts, false), coneMat));

  // Merge all static structural meshes by material (4 total draw calls!) & index for three-mesh-bvh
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
  // UH-60 BLACK HAWK EXTRACTION HELICOPTER (Animated for Extraction / Act III)
  // =========================================================================
  const chopper = buildUH60Helicopter(darkSteelMat);
  chopper.group.position.set(helipadCenter.x, 38, helipadCenter.z);
  chopper.group.visible = false;
  group.add(chopper.group);

  // Tactical Spawn & Objective Coordinates
  const playerSpawn = new THREE.Vector3(-62, 0, 0);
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
    new THREE.Vector3(-56, 0, -2),
    new THREE.Vector3(-18, 0, -9),
    new THREE.Vector3(12, 0, 2),
    new THREE.Vector3(-4, 0, 17),
    new THREE.Vector3(46, 0, -10)
  ];
  const bioDrivePoints = [
    new THREE.Vector3(-14, 0, -40), // Inside Red Zone Infested Freight Depot
    new THREE.Vector3(2, 0, 1), // Contested Central Switchyard
    new THREE.Vector3(16, 0, 42) // Inside Yellow Zone Purge Corps Outpost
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

    if (extractionActive || chopperAltitude < 34) {
      chopper.group.visible = true;
      chopper.group.position.set(
        helipadCenter.x + Math.sin(timeSec * 0.45) * Math.max(0, (chopperAltitude - 2.5) * 0.25),
        Math.max(1.85, chopperAltitude),
        helipadCenter.z + Math.cos(timeSec * 0.38) * Math.max(0, (chopperAltitude - 2.5) * 0.22)
      );
      chopper.group.rotation.y = Math.PI * 0.72 + Math.sin(timeSec * 0.6) * 0.06;
      chopper.mainRotor.rotation.y = timeSec * 24.0;
      chopper.tailRotor.rotation.x = timeSec * 36.0;
      chopper.spotlightCone.rotation.z = Math.sin(timeSec * 1.5) * 0.14;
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
    makePositionedBox(2.8, 2.2, 7.6, 0, 1.5, 0),
    makePositionedBox(2.2, 1.5, 2.6, 0, 1.15, 4.6),
    makePositionedBox(0.95, 1.1, 6.8, 0, 1.85, -6.5),
    makePositionedBox(0.35, 2.2, 1.6, 0, 2.8, -9.8),
    makePositionedBox(3.4, 0.25, 0.9, 0, 1.8, -9.6),
    // Stub wings / landing gear struts
    makePositionedBox(4.4, 0.35, 1.2, 0, 1.7, 1.0),
    makePositionedCylinder(0.45, 0.45, 0.35, 10, -1.6, 0.45, 1.2, 0, Math.PI / 2),
    makePositionedCylinder(0.45, 0.45, 0.35, 10, 1.6, 0.45, 1.2, 0, Math.PI / 2)
  ];
  const hull = new THREE.Mesh(mergeGeometries(fuselageParts, false), bodyMat);
  hull.castShadow = true;
  g.add(hull);

  const cockpitGlass = new THREE.Mesh(
    new THREE.BoxGeometry(2.15, 0.95, 1.7),
    new THREE.MeshStandardMaterial({ color: 0x162b38, emissive: 0x123848, emissiveIntensity: 0.7, roughness: 0.15, metalness: 0.9 })
  );
  cockpitGlass.position.set(0, 1.72, 4.2);
  g.add(cockpitGlass);

  // Main 4-blade rotor
  const mainRotor = new THREE.Group();
  mainRotor.position.set(0, 3.05, 0.4);
  const bladeMat = new THREE.MeshStandardMaterial({ color: 0x181b1e, roughness: 0.5, metalness: 0.6 });
  const bladeA = new THREE.Mesh(new THREE.BoxGeometry(12.8, 0.08, 0.48), bladeMat);
  const bladeB = new THREE.Mesh(new THREE.BoxGeometry(0.48, 0.08, 12.8), bladeMat);
  mainRotor.add(bladeA, bladeB);
  g.add(mainRotor);

  // Tail rotor
  const tailRotor = new THREE.Group();
  tailRotor.position.set(0.35, 3.2, -9.8);
  tailRotor.add(new THREE.Mesh(new THREE.BoxGeometry(0.08, 2.5, 0.26), bladeMat));
  tailRotor.add(new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.26, 2.5), bladeMat));
  g.add(tailRotor);

  // Sweeping searchlight cone
  const spotGeom = new THREE.CylinderGeometry(0.35, 5.5, 22, 14, 1, true);
  spotGeom.translate(0, -11, 0);
  const spotlightCone = new THREE.Mesh(
    spotGeom,
    new THREE.MeshBasicMaterial({
      color: 0xd8f0ff,
      transparent: true,
      opacity: 0.13,
      side: THREE.DoubleSide,
      depthWrite: false,
      blending: THREE.AdditiveBlending
    })
  );
  spotlightCone.position.set(0, 0.4, 3.8);
  g.add(spotlightCone);

  return { group: g, mainRotor, tailRotor, spotlightCone };
}
