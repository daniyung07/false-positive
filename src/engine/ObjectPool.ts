import * as THREE from 'three';

export type GroundHeightFn = (x: number, z: number) => number;
export type WallRaycastHit = { distance: number; normal: THREE.Vector3 };
export type WallRaycastFn = (
  origin: THREE.Vector3,
  dir: THREE.Vector3,
  maxDist: number
) => WallRaycastHit | null;

export type TacticalDeployableKind = 'flare' | 'lure_mine' | 'shock_trap';

interface TracerSlot {
  active: boolean;
  life: number;
  maxLife: number;
  color: THREE.Color;
}

interface SparkSlot {
  active: boolean;
  life: number;
  maxLife: number;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  scale: number;
  stretch: number;
  color: THREE.Color;
}

interface ShellSlot {
  active: boolean;
  life: number;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  rot: THREE.Vector3;
  rotVel: THREE.Vector3;
}

interface WorldFlashSlot {
  active: boolean;
  life: number;
  pos: THREE.Vector3;
  scale: number;
  rotZ: number;
}

interface DecalSlot {
  active: boolean;
  life: number;
}

export interface AcidPoolSlot {
  active: boolean;
  life: number;
  maxLife: number;
  pos: THREE.Vector3;
  radius: number;
}

export interface FlareSlot {
  active: boolean;
  kind: TacticalDeployableKind;
  life: number;
  maxLife: number;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  emitTimer: number;
  isShrapnelLure: boolean;
  detonated: boolean;
  ownerIsPlayer: boolean;
  armed: boolean;
  armTimer: number;
  triggerRadius: number;
  onTrigger?: (pos: THREE.Vector3) => void;
}

interface ShockwaveSlot {
  active: boolean;
  life: number;
  maxLife: number;
  pos: THREE.Vector3;
  maxRadius: number;
  color: THREE.Color;
}

export interface ChemCloudSlot {
  active: boolean;
  life: number;
  maxLife: number;
  pos: THREE.Vector3;
  radius: number;
  color: THREE.Color;
  seed: number;
}

interface SpitProjectileSlot {
  active: boolean;
  life: number;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  dripTimer: number;
  onImpact?: (pos: THREE.Vector3) => void;
}

interface DustMoteSeed {
  ox: number;
  oy: number;
  oz: number;
  phase: number;
  speed: number;
  scale: number;
}

export interface ProximityTrapOptions {
  velocity?: THREE.Vector3;
  triggerRadius?: number;
  duration?: number;
  armDelay?: number;
  ownerIsPlayer?: boolean;
  onTrigger?: (trapPos: THREE.Vector3) => void;
}

function createAcidPoolTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, 128, 128);

  const g = ctx.createRadialGradient(64, 64, 6, 64, 64, 58);
  g.addColorStop(0.0, 'rgba(16, 36, 10, 0.88)');
  g.addColorStop(0.45, 'rgba(30, 68, 16, 0.78)');
  g.addColorStop(0.74, 'rgba(66, 130, 24, 0.56)');
  g.addColorStop(0.92, 'rgba(40, 82, 16, 0.16)');
  g.addColorStop(1.0, 'rgba(20, 40, 10, 0.0)');
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(64, 64, 58, 0, Math.PI * 2);
  ctx.fill();

  for (let i = 0; i < 14; i++) {
    const ang = i * 2.39996;
    const rad = 12 + (i % 4) * 10;
    const bx = 64 + Math.cos(ang) * rad;
    const by = 64 + Math.sin(ang) * rad;
    const br = 2.0 + (i % 3) * 1.4;
    ctx.fillStyle = 'rgba(120, 188, 52, 0.28)';
    ctx.beginPath();
    ctx.arc(bx, by, br, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createScorchDecalTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  // Outer soot halo
  const soot = ctx.createRadialGradient(64, 64, 14, 64, 64, 58);
  soot.addColorStop(0.0, 'rgba(18, 16, 15, 0.78)');
  soot.addColorStop(0.45, 'rgba(34, 31, 28, 0.42)');
  soot.addColorStop(1.0, 'rgba(0, 0, 0, 0.0)');
  ctx.fillStyle = soot;
  ctx.fillRect(0, 0, 128, 128);

  // Pale chipped concrete / plaster spall rim around crater
  ctx.strokeStyle = 'rgba(155, 148, 138, 0.62)';
  ctx.lineWidth = 4;
  ctx.beginPath();
  for (let i = 0; i <= 14; i++) {
    const a = (i / 14) * Math.PI * 2;
    const r = 18 + Math.sin(i * 3.7) * 5 + Math.cos(i * 5.3) * 3;
    const x = 64 + Math.cos(a) * r;
    const y = 64 + Math.sin(a) * r;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.closePath();
  ctx.stroke();

  // Radial fracture cracks
  ctx.strokeStyle = 'rgba(12, 11, 10, 0.72)';
  ctx.lineWidth = 1.6;
  for (let i = 0; i < 7; i++) {
    const a = (i / 7) * Math.PI * 2 + 0.25;
    ctx.beginPath();
    ctx.moveTo(64 + Math.cos(a) * 10, 64 + Math.sin(a) * 10);
    ctx.lineTo(64 + Math.cos(a + 0.08) * 34, 64 + Math.sin(a + 0.08) * 34);
    ctx.stroke();
  }

  // Deep bullet entry core
  const core = ctx.createRadialGradient(64, 64, 1, 64, 64, 17);
  core.addColorStop(0.0, 'rgba(5, 5, 5, 0.98)');
  core.addColorStop(0.55, 'rgba(14, 12, 11, 0.94)');
  core.addColorStop(1.0, 'rgba(28, 25, 22, 0.0)');
  ctx.fillStyle = core;
  ctx.beginPath();
  ctx.arc(64, 64, 18, 0, Math.PI * 2);
  ctx.fill();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Feathered organic multi-lobe volumetric muzzle-blast gas plume (replaces flat 2D starburst cutout!).
 * Designed to map cleanly onto a 3-plane crossed volumetric flash geometry.
 */
function createWorldMuzzleTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, 128, 128);

  // Soft outer orange-amber thermal gas halo
  const halo = ctx.createRadialGradient(64, 64, 4, 64, 64, 60);
  halo.addColorStop(0.0, 'rgba(255, 250, 225, 0.95)');
  halo.addColorStop(0.24, 'rgba(255, 198, 92, 0.82)');
  halo.addColorStop(0.55, 'rgba(235, 108, 26, 0.34)');
  halo.addColorStop(1.0, 'rgba(180, 42, 8, 0.0)');
  ctx.fillStyle = halo;
  ctx.fillRect(0, 0, 128, 128);

  // Organic asymmetric burning-gas cloud lobes (feathered gradients — zero cartoon triangle spikes!)
  const lobes: Array<[number, number, number, number]> = [
    [64, 64, 24, 1.0],
    [82, 60, 22, 0.76],
    [46, 66, 20, 0.72],
    [66, 44, 18, 0.68],
    [62, 84, 17, 0.64],
    [76, 48, 14, 0.52],
    [52, 80, 14, 0.48]
  ];
  for (let i = 0; i < lobes.length; i++) {
    const [lx, ly, lr, alpha] = lobes[i];
    const lg = ctx.createRadialGradient(lx, ly, 1, lx, ly, lr);
    lg.addColorStop(0.0, `rgba(255, 252, 232, ${(0.92 * alpha).toFixed(2)})`);
    lg.addColorStop(0.42, `rgba(255, 192, 82, ${(0.58 * alpha).toFixed(2)})`);
    lg.addColorStop(1.0, 'rgba(230, 88, 18, 0.0)');
    ctx.fillStyle = lg;
    ctx.beginPath();
    ctx.arc(lx, ly, lr, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createShockwaveRingTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, 128, 128);

  const g = ctx.createRadialGradient(64, 64, 34, 64, 64, 62);
  g.addColorStop(0.0, 'rgba(255, 255, 255, 0.0)');
  g.addColorStop(0.42, 'rgba(255, 255, 255, 0.14)');
  g.addColorStop(0.76, 'rgba(255, 255, 255, 0.96)');
  g.addColorStop(0.88, 'rgba(255, 255, 255, 0.62)');
  g.addColorStop(1.0, 'rgba(255, 255, 255, 0.0)');
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(64, 64, 62, 0, Math.PI * 2);
  ctx.fill();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createChemCloudTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, 128, 128);

  // Layered soft organic smoke/vapor lobes for billowing Bio-Chem shroud & tactical smoke
  const lobes: [number, number, number, number][] = [
    [64, 64, 52, 0.52],
    [46, 56, 36, 0.34],
    [82, 58, 34, 0.34],
    [60, 44, 32, 0.30],
    [66, 78, 36, 0.30]
  ];
  for (const [x, y, r, a] of lobes) {
    const g = ctx.createRadialGradient(x, y, 4, x, y, r);
    g.addColorStop(0.0, `rgba(255, 255, 255, ${a})`);
    g.addColorStop(0.55, `rgba(240, 248, 248, ${(a * 0.55).toFixed(2)})`);
    g.addColorStop(1.0, 'rgba(220, 240, 240, 0.0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createFlareGlowTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, 128, 128);

  const g = ctx.createRadialGradient(64, 64, 2, 64, 64, 62);
  g.addColorStop(0.0, 'rgba(255, 255, 255, 0.96)');
  g.addColorStop(0.22, 'rgba(255, 255, 255, 0.68)');
  g.addColorStop(0.55, 'rgba(255, 255, 255, 0.28)');
  g.addColorStop(0.84, 'rgba(255, 255, 255, 0.08)');
  g.addColorStop(1.0, 'rgba(255, 255, 255, 0.0)');
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(64, 64, 62, 0, Math.PI * 2);
  ctx.fill();

  // Subtle emissive inner ring for unmistakable tactical beacon readability
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.42)';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.arc(64, 64, 24, 0, Math.PI * 2);
  ctx.stroke();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createContactShadowTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, 64, 64);

  const g = ctx.createRadialGradient(32, 32, 3, 32, 32, 30);
  g.addColorStop(0.0, 'rgba(6, 9, 14, 0.58)');
  g.addColorStop(0.45, 'rgba(6, 9, 14, 0.36)');
  g.addColorStop(0.76, 'rgba(6, 9, 14, 0.12)');
  g.addColorStop(1.0, 'rgba(6, 9, 14, 0.0)');
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(32, 32, 30, 0, Math.PI * 2);
  ctx.fill();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createDustMoteTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 32;
  c.height = 32;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, 32, 32);
  const g = ctx.createRadialGradient(16, 16, 1, 16, 16, 14);
  g.addColorStop(0.0, 'rgba(215, 224, 232, 0.85)');
  g.addColorStop(0.45, 'rgba(195, 206, 218, 0.35)');
  g.addColorStop(1.0, 'rgba(180, 192, 205, 0.0)');
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(16, 16, 14, 0, Math.PI * 2);
  ctx.fill();
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export interface ContactShadowActorLike {
  alive: boolean;
  position: THREE.Vector3;
  rigged?: { root: THREE.Object3D } | null;
  spec?: { id?: string; isBoss?: boolean };
}

const CHEM_PUFFS_PER_CLOUD = 5;
const MAX_CHEM_CLOUDS = 8;
const DUST_MOTE_COUNT = 48;
const MAX_CONTACT_SHADOWS = 32;

/**
 * AAA Zero-Allocation VFX & Ballistic Pool:
 * - Zero idle draw calls (`mesh.visible = activeCount > 0` on every pool!)
 * - Simulation-time driven (`simTime += dt`) so pausing freezes every effect cleanly
 * - Ground height & wall bounce physics for multi-level arenas & realistic throwables
 * - Thermal preset enforcement (`maxDecals`, `enableFogParticles`)
 * - Shockwave rings, Bio-Chem shrouds / smoke grenades, proximity shock-wire traps, & parabolic acid spit projectiles
 * - 1-DC InstancedMesh grounded contact shadow pool + mobile zero-PointLight flare glow pool
 */
export class VFXPool {
  private scene: THREE.Scene;
  private readonly isMobile: boolean;
  private disposed = false;
  private simTime = 0;

  private groundHeightFn: GroundHeightFn | null = null;
  private wallRaycastFn: WallRaycastFn | null = null;
  private maxActiveDecals = 48;
  private fogParticlesEnabled = true;

  private tracersMesh: THREE.InstancedMesh;
  private tracers: TracerSlot[] = [];
  private tracerCursor = 0;

  private sparksMesh: THREE.InstancedMesh;
  private sparks: SparkSlot[] = [];
  private sparkCursor = 0;

  private shellsMesh: THREE.InstancedMesh;
  private shells: ShellSlot[] = [];
  private shellCursor = 0;

  private worldFlashMesh: THREE.InstancedMesh;
  private worldFlashes: WorldFlashSlot[] = [];
  private worldFlashCursor = 0;

  private decalMesh: THREE.InstancedMesh;
  private decals: DecalSlot[] = [];
  private decalCursor = 0;

  private acidMesh: THREE.InstancedMesh;
  public acidPools: AcidPoolSlot[] = [];

  private flareMesh: THREE.InstancedMesh;
  private flareGlowMesh: THREE.InstancedMesh;
  public flares: FlareSlot[] = [];

  private shockwaveMesh: THREE.InstancedMesh;
  private shockwaves: ShockwaveSlot[] = [];
  private shockwaveCursor = 0;

  private chemCloudMesh: THREE.InstancedMesh;
  public chemClouds: ChemCloudSlot[] = [];

  private spitMesh: THREE.InstancedMesh;
  private spitProjectiles: SpitProjectileSlot[] = [];
  private spitCursor = 0;

  private dustMesh: THREE.InstancedMesh;
  private dustSeeds: DustMoteSeed[] = [];

  private contactShadowMesh: THREE.InstancedMesh;
  private contactShadowCursor = 0;
  private prevContactShadowCount = 0;

  private ownedTextures: THREE.Texture[] = [];
  private ownedMeshes: THREE.InstancedMesh[] = [];

  public muzzleLight: THREE.PointLight;
  private muzzleLightLife = 0;
  public flareLight: THREE.PointLight;

  private readonly _dummy = new THREE.Object3D();
  private readonly _up = new THREE.Vector3(0, 1, 0);
  private readonly _zAxis = new THREE.Vector3(0, 0, 1);
  private readonly _dir = new THREE.Vector3();
  private readonly _mid = new THREE.Vector3();
  private readonly _stepDir = new THREE.Vector3();
  private readonly _impactPos = new THREE.Vector3();
  private readonly _quat = new THREE.Quaternion();
  private readonly _zeroMatrix = new THREE.Matrix4().makeScale(0, 0, 0);
  private readonly _tmpColor = new THREE.Color();

  constructor(scene: THREE.Scene, isMobile = false) {
    this.scene = scene;
    this.isMobile = isMobile;

    // 1. Sleek Tapered Incandescent Tracers (48 instances = 1 draw call when active, 0 when idle)
    const tracerGeom = new THREE.CylinderGeometry(0.006, 0.011, 1.0, 5, 1, true);
    const tracerMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.85,
      blending: THREE.AdditiveBlending,
      depthWrite: false
    });
    this.tracersMesh = this.registerInstancedPool(tracerGeom, tracerMat, 48);
    for (let i = 0; i < 48; i++) {
      this.tracers.push({ active: false, life: 0, maxLife: 0.06, color: new THREE.Color(0xffd27a) });
      this.tracersMesh.setMatrixAt(i, this._zeroMatrix);
      this.tracersMesh.setColorAt(i, this._tmpColor.setHex(0xffd27a));
    }

    // 2. Sharp Velocity-Stretched Sparks / Arterial Blood Droplets (220 instances)
    const sparkGeom = new THREE.BoxGeometry(0.022, 0.09, 0.022);
    const sparkMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.9
    });
    this.sparksMesh = this.registerInstancedPool(sparkGeom, sparkMat, 220);
    for (let i = 0; i < 220; i++) {
      this.sparks.push({
        active: false,
        life: 0,
        maxLife: 0.35,
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        scale: 1,
        stretch: 1,
        color: new THREE.Color(0xffffff)
      });
      this.sparksMesh.setMatrixAt(i, this._zeroMatrix);
      this.sparksMesh.setColorAt(i, this._tmpColor.setHex(0xffffff));
    }

    // 3. Ejecting Spinning Brass Shell Casings (40 instances)
    const shellGeom = new THREE.CylinderGeometry(0.006, 0.006, 0.032, 6);
    const shellMat = new THREE.MeshStandardMaterial({
      color: 0xd9a840,
      emissive: 0x3b2806,
      emissiveIntensity: 0.25,
      roughness: 0.28,
      metalness: 0.92
    });
    this.shellsMesh = this.registerInstancedPool(shellGeom, shellMat, 40);
    for (let i = 0; i < 40; i++) {
      this.shells.push({
        active: false,
        life: 0,
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        rot: new THREE.Vector3(),
        rotVel: new THREE.Vector3()
      });
      this.shellsMesh.setMatrixAt(i, this._zeroMatrix);
    }

    // 4. World-Space 3-Plane Crossed Volumetric Muzzle Flashes for TPP & Purge Corps rifles (16 instances, 1 DC!)
    const flashPlaneA = new THREE.PlaneGeometry(0.56, 0.56);
    const flashPlaneB = new THREE.PlaneGeometry(0.52, 0.64);
    flashPlaneB.rotateY(Math.PI * 0.34);
    const flashPlaneC = new THREE.PlaneGeometry(0.52, 0.64);
    flashPlaneC.rotateY(-Math.PI * 0.34);
    flashPlaneC.rotateX(Math.PI * 0.28);
    const flashGeom = new THREE.BufferGeometry();
    const parts = [flashPlaneA, flashPlaneB, flashPlaneC];
    const posArr: number[] = [];
    const uvArr: number[] = [];
    const idxArr: number[] = [];
    let vertBase = 0;
    for (let p = 0; p < parts.length; p++) {
      const g = parts[p];
      const pa = g.attributes.position;
      const ua = g.attributes.uv;
      for (let v = 0; v < pa.count; v++) {
        posArr.push(pa.getX(v), pa.getY(v), pa.getZ(v));
        uvArr.push(ua.getX(v), ua.getY(v));
      }
      const gi = g.index;
      if (gi) {
        for (let k = 0; k < gi.count; k++) idxArr.push(gi.getX(k) + vertBase);
      }
      vertBase += pa.count;
      g.dispose();
    }
    flashGeom.setAttribute('position', new THREE.Float32BufferAttribute(posArr, 3));
    flashGeom.setAttribute('uv', new THREE.Float32BufferAttribute(uvArr, 2));
    flashGeom.setIndex(idxArr);
    const flashTex = createWorldMuzzleTexture();
    this.ownedTextures.push(flashTex);
    const flashMat = new THREE.MeshBasicMaterial({
      map: flashTex,
      transparent: true,
      opacity: 0.92,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide
    });
    this.worldFlashMesh = this.registerInstancedPool(flashGeom, flashMat, 16);
    for (let i = 0; i < 16; i++) {
      this.worldFlashes.push({ active: false, life: 0, pos: new THREE.Vector3(), scale: 1, rotZ: 0 });
      this.worldFlashMesh.setMatrixAt(i, this._zeroMatrix);
    }

    // 5. Bullet-Hole Impact Scorch Decals (capacity 60, capped at runtime by thermal preset 24 / 48)
    const decalGeom = new THREE.PlaneGeometry(0.2, 0.2);
    const decalTex = createScorchDecalTexture();
    this.ownedTextures.push(decalTex);
    const decalMat = new THREE.MeshBasicMaterial({
      map: decalTex,
      transparent: true,
      opacity: 0.85,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -3,
      polygonOffsetUnits: -3,
      side: THREE.DoubleSide
    });
    this.decalMesh = this.registerInstancedPool(decalGeom, decalMat, 60);
    for (let i = 0; i < 60; i++) {
      this.decals.push({ active: false, life: 0 });
      this.decalMesh.setMatrixAt(i, this._zeroMatrix);
    }

    // 6. Organic Bubbling Corrosive Acid Pools (12 instances)
    const acidGeom = new THREE.PlaneGeometry(2.2, 2.2);
    acidGeom.rotateX(-Math.PI / 2);
    const acidTex = createAcidPoolTexture();
    this.ownedTextures.push(acidTex);
    const acidMat = new THREE.MeshStandardMaterial({
      map: acidTex,
      emissive: 0x3b7a16,
      emissiveMap: acidTex,
      emissiveIntensity: 0.85,
      roughness: 0.16,
      metalness: 0.1,
      transparent: true,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -3,
      polygonOffsetUnits: -3
    });
    this.acidMesh = this.registerInstancedPool(acidGeom, acidMat, 12);
    for (let i = 0; i < 12; i++) {
      this.acidPools.push({ active: false, life: 0, maxLife: 6.0, pos: new THREE.Vector3(), radius: 2.3 });
      this.acidMesh.setMatrixAt(i, this._zeroMatrix);
    }

    // 7. Distraction Flares, Shrapnel Lures & Proximity Shock-Wire Traps (12 instances, per-instance colored!)
    const flareGeom = new THREE.CylinderGeometry(0.045, 0.045, 0.24, 8);
    const flareMat = new THREE.MeshBasicMaterial({
      color: 0xffffff
    });
    this.flareMesh = this.registerInstancedPool(flareGeom, flareMat, 12);
    for (let i = 0; i < 12; i++) {
      this.flares.push({
        active: false,
        kind: 'flare',
        life: 0,
        maxLife: 10.0,
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        emitTimer: 0,
        isShrapnelLure: false,
        detonated: false,
        ownerIsPlayer: true,
        armed: false,
        armTimer: 0,
        triggerRadius: 3.2
      });
      this.flareMesh.setMatrixAt(i, this._zeroMatrix);
      this.flareMesh.setColorAt(i, this._tmpColor.setHex(0xff3b2f));
    }

    // 8. Expanding Tactical Shockwave Rings (12 instances — Specimen-0 slam, barrels, mines, Marcus Pulse!)
    const shockGeom = new THREE.PlaneGeometry(2.0, 2.0);
    shockGeom.rotateX(-Math.PI / 2);
    const shockTex = createShockwaveRingTexture();
    this.ownedTextures.push(shockTex);
    const shockMat = new THREE.MeshBasicMaterial({
      map: shockTex,
      color: 0xffffff,
      transparent: true,
      opacity: 0.94,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -3,
      polygonOffsetUnits: -3,
      side: THREE.DoubleSide
    });
    this.shockwaveMesh = this.registerInstancedPool(shockGeom, shockMat, 12);
    for (let i = 0; i < 12; i++) {
      this.shockwaves.push({
        active: false,
        life: 0,
        maxLife: 0.45,
        pos: new THREE.Vector3(),
        maxRadius: 6.0,
        color: new THREE.Color(0xff6622)
      });
      this.shockwaveMesh.setMatrixAt(i, this._zeroMatrix);
      this.shockwaveMesh.setColorAt(i, this._tmpColor.setHex(0xff6622));
    }

    // 9. Billowing Bio-Chem Shroud & Tactical Smoke Clouds (8 logical clouds x 5 puffs = 40 billboards)
    const chemGeom = new THREE.PlaneGeometry(2.4, 2.4);
    const chemTex = createChemCloudTexture();
    this.ownedTextures.push(chemTex);
    const chemMat = new THREE.MeshBasicMaterial({
      map: chemTex,
      color: 0xffffff,
      transparent: true,
      opacity: 0.56,
      depthWrite: false,
      side: THREE.DoubleSide
    });
    this.chemCloudMesh = this.registerInstancedPool(chemGeom, chemMat, MAX_CHEM_CLOUDS * CHEM_PUFFS_PER_CLOUD);
    for (let i = 0; i < MAX_CHEM_CLOUDS; i++) {
      this.chemClouds.push({
        active: false,
        life: 0,
        maxLife: 6.0,
        pos: new THREE.Vector3(),
        radius: 4.5,
        color: new THREE.Color(0x2ec4b6),
        seed: i * 1.618
      });
    }
    for (let i = 0; i < MAX_CHEM_CLOUDS * CHEM_PUFFS_PER_CLOUD; i++) {
      this.chemCloudMesh.setMatrixAt(i, this._zeroMatrix);
      this.chemCloudMesh.setColorAt(i, this._tmpColor.setHex(0x2ec4b6));
    }

    // 10. Bio-Spitter Parabolic Glowing Acid Spit Projectiles (16 instances)
    const spitGeom = new THREE.IcosahedronGeometry(0.16, 1);
    const spitMat = new THREE.MeshBasicMaterial({
      color: 0x86ff2e
    });
    this.spitMesh = this.registerInstancedPool(spitGeom, spitMat, 16);
    for (let i = 0; i < 16; i++) {
      this.spitProjectiles.push({
        active: false,
        life: 0,
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        dripTimer: 0
      });
      this.spitMesh.setMatrixAt(i, this._zeroMatrix);
    }

    // 11. Subtle Thermal-Gated Atmospheric Dust / Ash Motes (48 instances; disabled in Cool Laptop Mode!)
    const dustGeom = new THREE.PlaneGeometry(0.045, 0.045);
    const dustTex = createDustMoteTexture();
    this.ownedTextures.push(dustTex);
    const dustMat = new THREE.MeshBasicMaterial({
      map: dustTex,
      color: 0xaab4c0,
      transparent: true,
      opacity: 0.16,
      depthWrite: false,
      side: THREE.DoubleSide
    });
    this.dustMesh = this.registerInstancedPool(dustGeom, dustMat, DUST_MOTE_COUNT);
    let dSeed = 1337;
    const dRand = () => {
      dSeed = (dSeed * 16807) % 2147483647;
      return (dSeed - 1) / 2147483646;
    };
    for (let i = 0; i < DUST_MOTE_COUNT; i++) {
      this.dustSeeds.push({
        ox: (dRand() - 0.5) * 22,
        oy: 0.4 + dRand() * 6.0,
        oz: (dRand() - 0.5) * 22,
        phase: dRand() * Math.PI * 2,
        speed: 0.35 + dRand() * 0.55,
        scale: 0.65 + dRand() * 0.9
      });
      this.dustMesh.setMatrixAt(i, this._zeroMatrix);
    }

    // 12. Crisp Emissive Additive Ground Light-Pool Glow Rings for Active Flares / Lures / Shock Traps (1 DC when active!)
    const flareGlowGeom = new THREE.PlaneGeometry(1.0, 1.0);
    flareGlowGeom.rotateX(-Math.PI / 2);
    const flareGlowTex = createFlareGlowTexture();
    this.ownedTextures.push(flareGlowTex);
    const flareGlowMat = new THREE.MeshBasicMaterial({
      map: flareGlowTex,
      color: 0xffffff,
      transparent: true,
      opacity: this.isMobile ? 0.88 : 0.48,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -3,
      polygonOffsetUnits: -3
    });
    this.flareGlowMesh = this.registerInstancedPool(flareGlowGeom, flareGlowMat, 12);
    for (let i = 0; i < 12; i++) {
      this.flareGlowMesh.setMatrixAt(i, this._zeroMatrix);
      this.flareGlowMesh.setColorAt(i, this._tmpColor.setHex(0xff3b2f));
    }

    // 13. 1-DC Grounded Soft Radial Contact Shadow Pool (player + all visible zombies & humans -> 1 DC total!)
    const contactGeom = new THREE.PlaneGeometry(1.0, 1.0);
    contactGeom.rotateX(-Math.PI / 2);
    const contactTex = createContactShadowTexture();
    this.ownedTextures.push(contactTex);
    const contactMat = new THREE.MeshBasicMaterial({
      map: contactTex,
      color: 0xffffff,
      transparent: true,
      opacity: 1.0,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -3,
      polygonOffsetUnits: -3
    });
    this.contactShadowMesh = this.registerInstancedPool(contactGeom, contactMat, MAX_CONTACT_SHADOWS);
    for (let i = 0; i < MAX_CONTACT_SHADOWS; i++) {
      this.contactShadowMesh.setMatrixAt(i, this._zeroMatrix);
    }

    // On mobile, omit PointLights from the scene completely (NUM_POINT_LIGHTS = 0 -> eliminates 2 full GGX
    // PointLight BRDF loops per pixel every frame!), compensated visually by richer muzzle flashes & flare ground glow pools!
    this.muzzleLight = new THREE.PointLight(0xffb454, 0, 14, 1.8);
    this.muzzleLight.castShadow = false;
    this.flareLight = new THREE.PointLight(0xff3824, 0, 18, 1.8);
    this.flareLight.castShadow = false;
    if (this.isMobile) {
      this.muzzleLight.visible = false;
      this.flareLight.visible = false;
    } else {
      scene.add(this.muzzleLight);
      scene.add(this.flareLight);
    }
  }

  private registerInstancedPool(
    geom: THREE.BufferGeometry,
    mat: THREE.Material,
    count: number
  ): THREE.InstancedMesh {
    const mesh = new THREE.InstancedMesh(geom, mat, count);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.frustumCulled = false;
    mesh.visible = false; // Zero draw calls when idle!
    this.scene.add(mesh);
    this.ownedMeshes.push(mesh);
    return mesh;
  }

  /**
   * Returns all owned instanced VFX meshes so `RendererManager.prewarmShaders()` can temporarily compile
   * every pool's shader ONCE before gameplay (0 mid-combat shader compiles on first shot or flare throw!).
   */
  public getOwnedMeshes(): readonly THREE.Object3D[] {
    return this.ownedMeshes;
  }

  private pushContactShadow(x: number, y: number, z: number, radius: number): void {
    if (this.contactShadowCursor >= MAX_CONTACT_SHADOWS) return;
    const idx = this.contactShadowCursor++;
    const floorY = this.getGroundY(x, z);
    const heightAboveGround = Math.max(0, y - floorY);
    const airScale = Math.max(0.32, 1.0 - heightAboveGround * 0.25);
    const diameter = radius * 2.0 * airScale;
    this._dummy.position.set(x, floorY + 0.022, z);
    this._dummy.rotation.set(0, 0, 0);
    this._dummy.scale.set(diameter, 1, diameter);
    this._dummy.updateMatrix();
    this.contactShadowMesh.setMatrixAt(idx, this._dummy.matrix);
  }

  /**
   * Updates the single-draw-call grounded contact shadow pool for player + all visible alive actors (zero allocations!).
   */
  public updateContactShadows(
    player: ContactShadowActorLike | null,
    zombies: readonly ContactShadowActorLike[] | null,
    humans: readonly ContactShadowActorLike[] | null,
    nonShadowCastersOnly = false
  ): void {
    if (this.disposed) return;
    this.contactShadowCursor = 0;

    if (!nonShadowCastersOnly && player && player.alive && player.rigged && player.rigged.root.visible) {
      this.pushContactShadow(player.position.x, player.position.y, player.position.z, 0.72);
    }
    if (zombies) {
      for (let i = 0; i < zombies.length; i++) {
        const z = zombies[i];
        if (!z.alive || !z.rigged || !z.rigged.root.visible) continue;
        if (nonShadowCastersOnly && z.spec?.isBoss) continue;
        const rad = z.spec?.isBoss ? 1.18 : z.spec?.id === 'brute' ? 0.94 : 0.66;
        this.pushContactShadow(z.position.x, z.position.y, z.position.z, rad);
      }
    }
    if (humans) {
      for (let i = 0; i < humans.length; i++) {
        const h = humans[i];
        if (!h.alive || !h.rigged || !h.rigged.root.visible) continue;
        if (nonShadowCastersOnly && h.spec?.isBoss) continue;
        const rad = h.spec?.isBoss ? 0.96 : 0.68;
        this.pushContactShadow(h.position.x, h.position.y, h.position.z, rad);
      }
    }

    const count = this.contactShadowCursor;
    for (let i = count; i < this.prevContactShadowCount; i++) {
      this.contactShadowMesh.setMatrixAt(i, this._zeroMatrix);
    }
    if (count > 0 || this.prevContactShadowCount > 0) {
      this.contactShadowMesh.instanceMatrix.needsUpdate = true;
    }
    this.prevContactShadowCount = count;
    this.contactShadowMesh.visible = count > 0;
  }

  public clearContactShadows(): void {
    if (this.prevContactShadowCount > 0) {
      for (let i = 0; i < this.prevContactShadowCount; i++) {
        this.contactShadowMesh.setMatrixAt(i, this._zeroMatrix);
      }
      this.contactShadowMesh.instanceMatrix.needsUpdate = true;
      this.prevContactShadowCount = 0;
    }
    this.contactShadowCursor = 0;
    this.contactShadowMesh.visible = false;
  }

  private getGroundY(x: number, z: number): number {
    return this.groundHeightFn ? this.groundHeightFn(x, z) : 0;
  }

  /**
   * Registers an arena terrain height sampler so shells, acid pools, flares, and mines
   * rest accurately on elevated helipads, ramps, and multi-tier catwalks.
   */
  public setGroundHeightFn(fn: GroundHeightFn | null): void {
    this.groundHeightFn = fn;
  }

  /**
   * Registers a static-world BVH raycast function so thrown flares, mines, shock traps,
   * and Bio-Spitter projectiles bounce off or impact walls, barriers, and railcars.
   */
  public setWallRaycastFn(fn: WallRaycastFn | null): void {
    this.wallRaycastFn = fn;
  }

  /**
   * Applies Cool Laptop / Balanced thermal preset budgets cleanly at runtime.
   */
  public applyThermalPreset(maxDecals: number, enableFogParticles: boolean): void {
    const clamped = Math.max(1, Math.min(this.decals.length, Math.floor(maxDecals)));
    this.maxActiveDecals = clamped;
    if (this.decalCursor >= clamped) {
      this.decalCursor = 0;
    }

    let decalDirty = false;
    let activeDecals = 0;
    for (let i = 0; i < this.decals.length; i++) {
      if (i >= clamped && this.decals[i].active) {
        this.decals[i].active = false;
        this.decals[i].life = 0;
        this.decalMesh.setMatrixAt(i, this._zeroMatrix);
        decalDirty = true;
      } else if (this.decals[i].active) {
        activeDecals++;
      }
    }
    if (decalDirty) this.decalMesh.instanceMatrix.needsUpdate = true;
    this.decalMesh.visible = activeDecals > 0;

    this.fogParticlesEnabled = enableFogParticles;
    if (!enableFogParticles) {
      this.dustMesh.visible = false;
    }
  }

  /**
   * Triggers the shared non-shadow muzzle flash PointLight (desktop) with a guaranteed decay timer
   * so FPS shots never leave stuck floating orange lights in midair.
   */
  public triggerMuzzleLight(
    pos: THREE.Vector3,
    colorHex = 0xffb855,
    intensity = 9.5,
    duration = 0.05
  ): void {
    if (this.isMobile) return;
    this.muzzleLight.position.copy(pos);
    this.muzzleLight.color.setHex(colorHex);
    this.muzzleLight.intensity = intensity;
    this.muzzleLightLife = Math.max(0.015, duration);
  }

  public spawnTracer(from: THREE.Vector3, to: THREE.Vector3, colorHex: number, showFlash = false): void {
    const idx = this.tracerCursor;
    this.tracerCursor = (this.tracerCursor + 1) % this.tracers.length;
    const slot = this.tracers[idx];
    slot.active = true;
    slot.life = 0.055;
    slot.maxLife = 0.055;
    slot.color.setHex(colorHex);

    this._dir.subVectors(to, from);
    const fullLen = Math.max(0.2, this._dir.length());
    this._dir.divideScalar(fullLen);
    const startOffset = Math.min(fullLen * 0.15, 1.2);
    const streakLen = Math.min(fullLen - startOffset, Math.max(3.5, fullLen * 0.65));
    this._mid.copy(from).addScaledVector(this._dir, startOffset + streakLen * 0.5);
    this._quat.setFromUnitVectors(this._up, this._dir);

    this._dummy.position.copy(this._mid);
    this._dummy.quaternion.copy(this._quat);
    this._dummy.scale.set(1, Math.max(0.25, streakLen), 1);
    this._dummy.updateMatrix();
    this.tracersMesh.setMatrixAt(idx, this._dummy.matrix);
    this.tracersMesh.setColorAt(idx, slot.color);
    this.tracersMesh.instanceMatrix.needsUpdate = true;
    if (this.tracersMesh.instanceColor) this.tracersMesh.instanceColor.needsUpdate = true;
    this.tracersMesh.visible = true;

    if (showFlash) {
      this.triggerMuzzleLight(from, 0xffb855, 9.5, 0.05);
      this.spawnWorldMuzzleFlash(from, this.isMobile ? 1.24 : 0.95);
      if (!this.isMobile) {
        this.spawnMuzzleSmokePuff(from);
      }
    }
  }

  /**
   * Emits a subtle, fast-dissipating wispy grey gunsmoke puff using the existing chemCloudMesh pool (0 extra DC!).
   * Uses radius 0.36m (< 0.8m) so `isPositionInChemCloud` never confuses gunsmoke with tactical Bio-Chem shrouds.
   */
  public spawnMuzzleSmokePuff(pos: THREE.Vector3): void {
    // Only reuse an inactive slot so gunsmoke never evicts an active Talia/Vance tactical smoke shroud
    let idx = -1;
    for (let i = 0; i < this.chemClouds.length; i++) {
      if (!this.chemClouds[i].active) {
        idx = i;
        break;
      }
    }
    if (idx === -1) return;
    const cloud = this.chemClouds[idx];
    cloud.active = true;
    cloud.life = 0.42;
    cloud.maxLife = 0.42;
    cloud.pos.copy(pos);
    cloud.radius = 0.36;
    cloud.color.setHex(0xb8c2cc);
    const baseInstance = idx * CHEM_PUFFS_PER_CLOUD;
    for (let p = 0; p < CHEM_PUFFS_PER_CLOUD; p++) {
      const shade = 0.62 + (p % 3) * 0.1;
      this._tmpColor.copy(cloud.color).multiplyScalar(shade);
      this.chemCloudMesh.setColorAt(baseInstance + p, this._tmpColor);
    }
    if (this.chemCloudMesh.instanceColor) this.chemCloudMesh.instanceColor.needsUpdate = true;
    this.chemCloudMesh.visible = true;
  }

  public spawnWorldMuzzleFlash(pos: THREE.Vector3, scale = 1.0): void {
    const idx = this.worldFlashCursor;
    this.worldFlashCursor = (this.worldFlashCursor + 1) % this.worldFlashes.length;
    const f = this.worldFlashes[idx];
    f.active = true;
    f.life = this.isMobile ? 0.056 : 0.048;
    f.pos.copy(pos);
    const mobileBoost = this.isMobile ? 1.18 : 1.0;
    f.scale = scale * mobileBoost * (0.85 + Math.random() * 0.35);
    f.rotZ = Math.random() * Math.PI * 2;
    this.worldFlashMesh.visible = true;
  }

  public spawnShellCasing(pos: THREE.Vector3, rightDir: THREE.Vector3, upDir: THREE.Vector3): void {
    const idx = this.shellCursor;
    this.shellCursor = (this.shellCursor + 1) % this.shells.length;
    const sh = this.shells[idx];
    sh.active = true;
    sh.life = 1.4;
    sh.pos.copy(pos);
    const ejectSpeed = 1.8 + Math.random() * 1.1;
    sh.vel
      .copy(rightDir)
      .multiplyScalar(ejectSpeed)
      .addScaledVector(upDir, 1.3 + Math.random() * 0.8);
    sh.rot.set(Math.random() * 3, Math.random() * 3, Math.random() * 3);
    sh.rotVel.set(12 + Math.random() * 10, 14 + Math.random() * 12, 8 + Math.random() * 8);
    this.shellsMesh.visible = true;
  }

  public spawnImpactDecal(pos: THREE.Vector3, shotDir: THREE.Vector3, surfaceNormal?: THREE.Vector3): void {
    const limit = this.maxActiveDecals;
    const idx = this.decalCursor % limit;
    this.decalCursor = (idx + 1) % limit;
    this.decals[idx].active = true;
    this.decals[idx].life = 14.0;

    // Orient flush to actual BVH surface normal when available (prevents angled hits tilting off walls!)
    if (surfaceNormal && surfaceNormal.lengthSq() > 0.01) {
      this._dir.copy(surfaceNormal).normalize();
    } else {
      this._dir.copy(shotDir).multiplyScalar(-1).normalize();
    }
    this._dummy.position.copy(pos).addScaledVector(this._dir, 0.018);
    const groundFloor = this.getGroundY(this._dummy.position.x, this._dummy.position.z) + 0.016;
    if (this._dummy.position.y < groundFloor) {
      this._dummy.position.y = groundFloor;
    }
    this._quat.setFromUnitVectors(this._zAxis, this._dir);
    this._dummy.quaternion.copy(this._quat);
    this._dummy.rotateZ(Math.random() * Math.PI * 2);
    const s = 0.72 + Math.random() * 0.48;
    this._dummy.scale.set(s, s, 1);
    this._dummy.updateMatrix();
    this.decalMesh.setMatrixAt(idx, this._dummy.matrix);
    this.decalMesh.instanceMatrix.needsUpdate = true;
    this.decalMesh.visible = true;
  }

  public spawnBurst(pos: THREE.Vector3, colorHex: number, count = 8, speed = 5.5, scale = 1.0): void {
    const isBlood = colorHex === 0xcc1818 || colorHex === 0x7a1216 || colorHex === 0x5c0c10;
    const stretch = isBlood ? 0.9 : 2.1;
    for (let c = 0; c < count; c++) {
      const idx = this.sparkCursor;
      this.sparkCursor = (this.sparkCursor + 1) % this.sparks.length;
      const s = this.sparks[idx];
      s.active = true;
      s.life = 0.2 + Math.random() * 0.22;
      s.maxLife = s.life;
      s.pos.copy(pos);
      const a = Math.random() * Math.PI * 2;
      const up = 0.35 + Math.random() * 1.05;
      const r = (0.3 + Math.random() * 0.9) * speed;
      s.vel.set(Math.cos(a) * r, up * speed * 0.65, Math.sin(a) * r);
      s.scale = scale * (isBlood ? 0.72 : 0.62) * (0.65 + Math.random() * 0.7);
      s.stretch = stretch;
      s.color.setHex(isBlood ? 0x6b0b0f : colorHex);
      this.sparksMesh.setColorAt(idx, s.color);
    }
    if (this.sparksMesh.instanceColor) this.sparksMesh.instanceColor.needsUpdate = true;
    this.sparksMesh.visible = true;
  }

  public spawnAcidPool(x: number, z: number, radius = 2.4, duration = 6.0): void {
    let target: AcidPoolSlot | undefined;
    for (let i = 0; i < this.acidPools.length; i++) {
      if (!this.acidPools[i].active) {
        target = this.acidPools[i];
        break;
      }
    }
    if (!target) target = this.acidPools[0];
    target.active = true;
    target.life = duration;
    target.maxLife = duration;
    target.pos.set(x, this.getGroundY(x, z) + 0.05, z);
    target.radius = radius;
    this.acidMesh.visible = true;
  }

  /**
   * Spawns a throwable distraction flare, shrapnel lure mine, or proximity shock-wire trap.
   * Backward-compatible with existing 4-argument callers.
   */
  public spawnFlare(
    origin: THREE.Vector3,
    velocity: THREE.Vector3,
    isShrapnelLure = false,
    ownerIsPlayer = true,
    kind?: TacticalDeployableKind
  ): FlareSlot {
    const resolvedKind: TacticalDeployableKind = kind ?? (isShrapnelLure ? 'lure_mine' : 'flare');
    let idx = -1;
    for (let i = 0; i < this.flares.length; i++) {
      if (!this.flares[i].active) {
        idx = i;
        break;
      }
    }
    if (idx === -1) idx = 0;

    const slot = this.flares[idx];
    slot.active = true;
    slot.kind = resolvedKind;
    slot.isShrapnelLure = resolvedKind === 'lure_mine';
    slot.life = resolvedKind === 'lure_mine' ? 3.2 : resolvedKind === 'shock_trap' ? 45.0 : 10.5;
    slot.maxLife = slot.life;
    slot.pos.copy(origin);
    slot.vel.copy(velocity);
    slot.emitTimer = resolvedKind === 'shock_trap' ? 0.6 : 0.1;
    slot.detonated = false;
    slot.ownerIsPlayer = ownerIsPlayer;
    slot.armed = resolvedKind !== 'shock_trap';
    slot.armTimer = resolvedKind === 'shock_trap' ? 0.45 : 0;
    slot.triggerRadius = 3.2;
    slot.onTrigger = undefined;

    const colorHex =
      resolvedKind === 'lure_mine' ? 0xff9a24 : resolvedKind === 'shock_trap' ? 0x26b8d8 : 0xff3b2f;
    this._tmpColor.setHex(colorHex);
    this.flareMesh.setColorAt(idx, this._tmpColor);
    if (this.flareMesh.instanceColor) this.flareMesh.instanceColor.needsUpdate = true;
    this.flareMesh.visible = true;
    this.flareGlowMesh.setColorAt(idx, this._tmpColor);
    if (this.flareGlowMesh.instanceColor) this.flareGlowMesh.instanceColor.needsUpdate = true;
    this.flareGlowMesh.visible = true;
    return slot;
  }

  /**
   * Deploys Elena's armed proximity shock-wire trap that stays armed on the ground until an enemy
   * steps within `triggerRadius`, instead of exploding on a 3.2s fuse.
   */
  public spawnProximityTrap(
    pos: THREE.Vector3,
    options?: ProximityTrapOptions | ((trapPos: THREE.Vector3) => void)
  ): FlareSlot {
    const opts: ProximityTrapOptions = typeof options === 'function' ? { onTrigger: options } : (options ?? {});
    const vel = opts.velocity;
    this._dir.set(vel ? vel.x : 0, vel ? vel.y : 1.2, vel ? vel.z : 0);
    const slot = this.spawnFlare(pos, this._dir, false, opts.ownerIsPlayer ?? true, 'shock_trap');
    slot.triggerRadius = opts.triggerRadius ?? 3.2;
    slot.life = opts.duration ?? 45.0;
    slot.maxLife = slot.life;
    slot.armTimer = opts.armDelay ?? 0.45;
    slot.armed = slot.armTimer <= 0;
    slot.onTrigger = opts.onTrigger;
    return slot;
  }

  /**
   * Detonates an armed proximity shock-wire trap with electric arc shockwave & sparks.
   */
  public triggerProximityTrap(slot: FlareSlot): boolean {
    if (!slot.active || slot.kind !== 'shock_trap' || slot.detonated) return false;
    slot.detonated = true;
    slot.active = false;
    this._impactPos.copy(slot.pos);
    const cb = slot.onTrigger;
    slot.onTrigger = undefined;

    this.spawnShockwaveRing(this._impactPos, slot.triggerRadius + 1.4, 0x38e8ff, 0.38);
    this.spawnBurst(this._impactPos, 0x66f0ff, 22, 9.5, 1.3);
    this.triggerMuzzleLight(this._impactPos, 0x44ddff, 11.0, 0.14);
    cb?.(this._impactPos);
    return true;
  }

  /**
   * Zero-alloc convenience check for armed proximity shock-wire traps against enemy actors.
   * Returns how many traps were triggered this tick.
   */
  public checkProximityTraps(
    targets: ReadonlyArray<{ alive: boolean; position: THREE.Vector3; faction?: string }>,
    onZap?: (trapPos: THREE.Vector3, triggerRadius: number) => void
  ): number {
    let triggered = 0;
    for (let i = 0; i < this.flares.length; i++) {
      const f = this.flares[i];
      if (!f.active || f.kind !== 'shock_trap' || !f.armed || f.detonated) continue;
      const rSq = f.triggerRadius * f.triggerRadius;
      for (let t = 0; t < targets.length; t++) {
        const actor = targets[t];
        if (!actor.alive) continue;
        if (f.ownerIsPlayer && actor.faction === 'PLAYER_IMMUNE') continue;
        const dx = actor.position.x - f.pos.x;
        const dz = actor.position.z - f.pos.z;
        const dy = Math.abs(actor.position.y - f.pos.y);
        if (dy < 2.2 && dx * dx + dz * dz <= rSq) {
          const rad = f.triggerRadius;
          if (this.triggerProximityTrap(f)) {
            this.flareMesh.setMatrixAt(i, this._zeroMatrix);
            this.flareMesh.instanceMatrix.needsUpdate = true;
            this.flareGlowMesh.setMatrixAt(i, this._zeroMatrix);
            this.flareGlowMesh.instanceMatrix.needsUpdate = true;
            onZap?.(this._impactPos, rad);
            triggered++;
          }
          break;
        }
      }
    }
    return triggered;
  }

  /**
   * Expanding horizontal tactical shockwave ring (Specimen-0 slam, barrels, mines, Marcus 3D Pulse).
   */
  public spawnShockwaveRing(
    pos: THREE.Vector3,
    maxRadius: number,
    colorHex: number,
    duration = 0.45
  ): void {
    const idx = this.shockwaveCursor;
    this.shockwaveCursor = (this.shockwaveCursor + 1) % this.shockwaves.length;
    const sw = this.shockwaves[idx];
    sw.active = true;
    sw.life = Math.max(0.08, duration);
    sw.maxLife = sw.life;
    const floorY = this.getGroundY(pos.x, pos.z) + 0.08;
    sw.pos.set(pos.x, Math.max(pos.y, floorY), pos.z);
    sw.maxRadius = Math.max(0.5, maxRadius);
    sw.color.setHex(colorHex);
    this.shockwaveMesh.visible = true;
  }

  /**
   * Spawns a billowing disorienting Bio-Chem shroud (Dr. Talia, teal 0x2ec4b6) or tactical smoke grenade
   * (Commander Vance, charcoal 0x7c8690).
   */
  public spawnChemCloud(
    pos: THREE.Vector3,
    radius: number,
    duration: number,
    colorHex = 0x2ec4b6
  ): ChemCloudSlot {
    let idx = -1;
    for (let i = 0; i < this.chemClouds.length; i++) {
      if (!this.chemClouds[i].active) {
        idx = i;
        break;
      }
    }
    if (idx === -1) idx = 0;
    const cloud = this.chemClouds[idx];
    cloud.active = true;
    cloud.life = Math.max(0.5, duration);
    cloud.maxLife = cloud.life;
    const floorY = this.getGroundY(pos.x, pos.z);
    cloud.pos.set(pos.x, Math.max(pos.y, floorY + 0.1), pos.z);
    cloud.radius = Math.max(1.2, radius);
    cloud.color.setHex(colorHex);

    const baseInstance = idx * CHEM_PUFFS_PER_CLOUD;
    for (let p = 0; p < CHEM_PUFFS_PER_CLOUD; p++) {
      const shade = 0.84 + (p % 3) * 0.08;
      this._tmpColor.copy(cloud.color).multiplyScalar(shade);
      this.chemCloudMesh.setColorAt(baseInstance + p, this._tmpColor);
    }
    if (this.chemCloudMesh.instanceColor) this.chemCloudMesh.instanceColor.needsUpdate = true;
    this.chemCloudMesh.visible = true;
    return cloud;
  }

  /**
   * Zero-alloc query for AI/player to check if a world position is inside an active Bio-Chem shroud / smoke cloud.
   */
  public isPositionInChemCloud(x: number, z: number): boolean {
    for (let i = 0; i < this.chemClouds.length; i++) {
      const c = this.chemClouds[i];
      if (!c.active || c.radius < 0.8) continue;
      const dx = x - c.pos.x;
      const dz = z - c.pos.z;
      if (dx * dx + dz * dz <= c.radius * c.radius) {
        return true;
      }
    }
    return false;
  }

  /**
   * Launches a visible glowing green parabolic Bio-Spitter acid glob from `origin` toward `targetPos`,
   * invoking `onImpact(pos)` when it strikes terrain, cover, or a wall so players can visually dodge it!
   */
  public spawnSpitProjectile(
    origin: THREE.Vector3,
    targetPos: THREE.Vector3,
    onImpact?: (pos: THREE.Vector3) => void,
    flightSpeed = 16.5
  ): void {
    const idx = this.spitCursor;
    this.spitCursor = (this.spitCursor + 1) % this.spitProjectiles.length;
    const sp = this.spitProjectiles[idx];
    sp.active = true;
    sp.life = 2.6;
    sp.pos.copy(origin);
    sp.dripTimer = 0.04;
    sp.onImpact = onImpact;

    const dx = targetPos.x - origin.x;
    const dy = targetPos.y - origin.y;
    const dz = targetPos.z - origin.z;
    const horizDist = Math.hypot(dx, dz);
    const travelTime = THREE.MathUtils.clamp(horizDist / Math.max(6, flightSpeed), 0.28, 1.55);
    const gravity = 14.0;
    sp.vel.set(
      dx / travelTime,
      (dy + 0.5 * gravity * travelTime * travelTime) / travelTime,
      dz / travelTime
    );
    this.spitMesh.visible = true;
  }

  public update(
    dt: number,
    onFlarePulse: (pos: THREE.Vector3, radius: number, intensity: number) => void,
    onShrapnelDetonate: (pos: THREE.Vector3) => void,
    cameraPos?: THREE.Vector3
  ): void {
    if (this.disposed) return;
    this.simTime += dt;

    // 1. Muzzle flash light decay (includes safety decay if a legacy caller writes muzzleLight.intensity directly)
    if (this.muzzleLightLife > 0) {
      this.muzzleLightLife -= dt;
      if (this.muzzleLightLife <= 0) {
        this.muzzleLightLife = 0;
        this.muzzleLight.intensity = 0;
      }
    } else if (this.muzzleLight.intensity > 0) {
      this.muzzleLightLife = 0.045;
    }

    // 2. World-space billboard muzzle flashes
    let wfDirty = false;
    let wfActive = 0;
    for (let i = 0; i < this.worldFlashes.length; i++) {
      const f = this.worldFlashes[i];
      if (!f.active) continue;
      wfDirty = true;
      f.life -= dt;
      if (f.life <= 0) {
        f.active = false;
        this.worldFlashMesh.setMatrixAt(i, this._zeroMatrix);
        continue;
      }
      wfActive++;
      this._dummy.position.copy(f.pos);
      if (cameraPos) {
        this._dummy.lookAt(cameraPos);
      }
      this._dummy.rotateZ(f.rotZ);
      this._dummy.scale.setScalar(f.scale * (0.6 + (f.life / 0.048) * 0.5));
      this._dummy.updateMatrix();
      this.worldFlashMesh.setMatrixAt(i, this._dummy.matrix);
    }
    if (wfDirty) this.worldFlashMesh.instanceMatrix.needsUpdate = true;
    this.worldFlashMesh.visible = wfActive > 0;

    // 3. Tracers
    let tracerDirty = false;
    let tracerActive = 0;
    for (let i = 0; i < this.tracers.length; i++) {
      const t = this.tracers[i];
      if (!t.active) continue;
      t.life -= dt;
      if (t.life <= 0) {
        t.active = false;
        this.tracersMesh.setMatrixAt(i, this._zeroMatrix);
        tracerDirty = true;
      } else {
        tracerActive++;
      }
    }
    if (tracerDirty) this.tracersMesh.instanceMatrix.needsUpdate = true;
    this.tracersMesh.visible = tracerActive > 0;

    // 4. Velocity-aligned sparks / blood droplets
    let sparkDirty = false;
    let sparkActive = 0;
    for (let i = 0; i < this.sparks.length; i++) {
      const s = this.sparks[i];
      if (!s.active) continue;
      sparkDirty = true;
      s.life -= dt;
      if (s.life <= 0) {
        s.active = false;
        this.sparksMesh.setMatrixAt(i, this._zeroMatrix);
        continue;
      }
      sparkActive++;
      s.vel.y -= 16.5 * dt;
      s.pos.addScaledVector(s.vel, dt);
      const floorY = this.getGroundY(s.pos.x, s.pos.z) + 0.04;
      if (s.pos.y < floorY) {
        s.pos.y = floorY;
        s.vel.y *= -0.35;
        s.vel.x *= 0.55;
        s.vel.z *= 0.55;
      }
      const k = (s.life / s.maxLife) * s.scale;
      this._dummy.position.copy(s.pos);
      const spd = s.vel.length();
      if (spd > 0.2) {
        this._dir.copy(s.vel).divideScalar(spd);
        this._quat.setFromUnitVectors(this._up, this._dir);
        this._dummy.quaternion.copy(this._quat);
      }
      this._dummy.scale.set(k, k * s.stretch, k);
      this._dummy.updateMatrix();
      this.sparksMesh.setMatrixAt(i, this._dummy.matrix);
    }
    if (sparkDirty) this.sparksMesh.instanceMatrix.needsUpdate = true;
    this.sparksMesh.visible = sparkActive > 0;

    // 5. Ejecting spinning brass shells
    let shellDirty = false;
    let shellActive = 0;
    for (let i = 0; i < this.shells.length; i++) {
      const sh = this.shells[i];
      if (!sh.active) continue;
      shellDirty = true;
      sh.life -= dt;
      if (sh.life <= 0) {
        sh.active = false;
        this.shellsMesh.setMatrixAt(i, this._zeroMatrix);
        continue;
      }
      shellActive++;
      sh.vel.y -= 15.0 * dt;
      sh.pos.addScaledVector(sh.vel, dt);
      const floorY = this.getGroundY(sh.pos.x, sh.pos.z) + 0.03;
      if (sh.pos.y < floorY) {
        sh.pos.y = floorY;
        sh.vel.y *= -0.32;
        sh.vel.x *= 0.5;
        sh.vel.z *= 0.5;
        sh.rotVel.multiplyScalar(0.5);
      }
      sh.rot.addScaledVector(sh.rotVel, dt);
      this._dummy.position.copy(sh.pos);
      this._dummy.rotation.set(sh.rot.x, sh.rot.y, sh.rot.z);
      this._dummy.scale.setScalar(1.0);
      this._dummy.updateMatrix();
      this.shellsMesh.setMatrixAt(i, this._dummy.matrix);
    }
    if (shellDirty) this.shellsMesh.instanceMatrix.needsUpdate = true;
    this.shellsMesh.visible = shellActive > 0;

    // 6. Bullet impact decals timeout
    let decalDirty = false;
    let decalActive = 0;
    for (let i = 0; i < this.decals.length; i++) {
      const d = this.decals[i];
      if (!d.active) continue;
      d.life -= dt;
      if (d.life <= 0) {
        d.active = false;
        this.decalMesh.setMatrixAt(i, this._zeroMatrix);
        decalDirty = true;
      } else {
        decalActive++;
      }
    }
    if (decalDirty) this.decalMesh.instanceMatrix.needsUpdate = true;
    this.decalMesh.visible = decalActive > 0;

    // 7. Corrosive acid pools (simulation-time pulsing, elevated surface aware)
    let acidDirty = false;
    let acidActive = 0;
    for (let i = 0; i < this.acidPools.length; i++) {
      const p = this.acidPools[i];
      if (!p.active) continue;
      acidDirty = true;
      p.life -= dt;
      if (p.life <= 0) {
        p.active = false;
        this.acidMesh.setMatrixAt(i, this._zeroMatrix);
        continue;
      }
      acidActive++;
      const fade = Math.min(1, p.life / 1.0);
      const r = p.radius * (0.92 + 0.08 * Math.sin(this.simTime * 4.5 + i)) * fade;
      this._dummy.position.copy(p.pos);
      this._dummy.rotation.set(0, this.simTime * 0.25 + i, 0);
      this._dummy.scale.set(r, 1, r);
      this._dummy.updateMatrix();
      this.acidMesh.setMatrixAt(i, this._dummy.matrix);
    }
    if (acidDirty) this.acidMesh.instanceMatrix.needsUpdate = true;
    this.acidMesh.visible = acidActive > 0;

    // 8. Thrown flares, shrapnel lure mines & proximity shock-wire traps (wall bounce + terrain height + light priority!)
    let flareDirty = false;
    let flareColorDirty = false;
    let flareActive = 0;
    let primaryLightFlare: FlareSlot | null = null;
    let primaryLightScore = Infinity;
    let trapLightFlare: FlareSlot | null = null;
    let trapLightScore = Infinity;

    for (let i = 0; i < this.flares.length; i++) {
      const f = this.flares[i];
      if (!f.active) continue;
      flareDirty = true;
      f.life -= dt;

      const restOffset = f.kind === 'shock_trap' ? 0.06 : 0.12;
      const floorY = this.getGroundY(f.pos.x, f.pos.z) + restOffset;

      if (f.pos.y > floorY + 0.005 || f.vel.y > 0) {
        f.vel.y -= 16.5 * dt;
      } else {
        const friction = Math.pow(0.08, dt);
        f.vel.x *= friction;
        f.vel.z *= friction;
        if (Math.abs(f.vel.x) < 0.03) f.vel.x = 0;
        if (Math.abs(f.vel.z) < 0.03) f.vel.z = 0;
      }

      // Wall / railcar bounce raycast along velocity step
      const speed = f.vel.length();
      if (speed > 0.05) {
        const stepDist = speed * dt;
        if (this.wallRaycastFn) {
          this._stepDir.copy(f.vel).divideScalar(speed);
          const hit = this.wallRaycastFn(f.pos, this._stepDir, stepDist + 0.14);
          if (hit && hit.distance < stepDist + 0.14) {
            const safeDist = Math.max(0, hit.distance - 0.12);
            f.pos.addScaledVector(this._stepDir, safeDist);
            const vn = f.vel.dot(hit.normal);
            if (vn < 0) {
              f.vel.addScaledVector(hit.normal, -2 * vn);
            }
            const bounce = f.kind === 'flare' ? 0.44 : 0.32;
            f.vel.multiplyScalar(bounce);
            this.spawnBurst(f.pos, 0xffd27a, 2, 2.2, 0.45);
          } else {
            f.pos.addScaledVector(f.vel, dt);
          }
        } else {
          f.pos.addScaledVector(f.vel, dt);
        }
      }

      const nextFloorY = this.getGroundY(f.pos.x, f.pos.z) + restOffset;
      if (f.pos.y <= nextFloorY) {
        f.pos.y = nextFloorY;
        if (f.vel.y < -0.45) {
          f.vel.y *= f.kind === 'shock_trap' ? -0.15 : -0.28;
          f.vel.x *= 0.52;
          f.vel.z *= 0.52;
        } else {
          f.vel.y = 0;
        }
      }

      if (f.kind === 'shock_trap') {
        if (!f.armed) {
          f.armTimer -= dt;
          if (f.armTimer <= 0) {
            f.armed = true;
            this._tmpColor.setHex(0x38eeff);
            this.flareMesh.setColorAt(i, this._tmpColor);
            this.flareGlowMesh.setColorAt(i, this._tmpColor);
            flareColorDirty = true;
            this.spawnShockwaveRing(f.pos, f.triggerRadius * 0.55, 0x38e8ff, 0.28);
          }
        } else {
          f.emitTimer -= dt;
          if (f.emitTimer <= 0) {
            f.emitTimer = 1.15;
            this.spawnBurst(f.pos, 0x55e8ff, 2, 1.6, 0.45);
          }
        }
      } else {
        f.emitTimer -= dt;
        if (f.emitTimer <= 0) {
          f.emitTimer = 0.75;
          onFlarePulse(f.pos, f.isShrapnelLure ? 34 : 28, f.isShrapnelLure ? 1.5 : 1.15);
          this.spawnBurst(f.pos, f.isShrapnelLure ? 0xff9922 : 0xff3b2f, 4, 2.8, 0.7);
        }
      }

      if (f.life <= 0) {
        if (f.isShrapnelLure && !f.detonated) {
          f.detonated = true;
          this.spawnBurst(f.pos, 0xff9933, 28, 12.0, 1.8);
          this.spawnShockwaveRing(f.pos, 8.5, 0xff8822, 0.48);
          onShrapnelDetonate(f.pos);
        }
        f.active = false;
        f.onTrigger = undefined;
        this.flareMesh.setMatrixAt(i, this._zeroMatrix);
        this.flareGlowMesh.setMatrixAt(i, this._zeroMatrix);
        continue;
      }

      flareActive++;
      const distScore = cameraPos ? f.pos.distanceToSquared(cameraPos) : i;
      if (f.kind === 'shock_trap') {
        if (distScore < trapLightScore) {
          trapLightScore = distScore;
          trapLightFlare = f;
        }
      } else if (distScore < primaryLightScore) {
        primaryLightScore = distScore;
        primaryLightFlare = f;
      }

      this._dummy.position.copy(f.pos);
      if (f.kind === 'shock_trap') {
        // Flat armed proximity puck/beacon on ground with subtle pulse
        const pulse = f.armed ? 1.0 + 0.14 * Math.sin(this.simTime * 7.5 + i) : 0.85;
        this._dummy.rotation.set(0, this.simTime * 1.4, 0);
        this._dummy.scale.set(2.1 * pulse, 0.42, 2.1 * pulse);
      } else {
        this._dummy.rotation.set(Math.PI / 2, this.simTime * 3.0 + i, 0);
        this._dummy.scale.setScalar(f.isShrapnelLure ? 1.35 : 1.0);
      }
      this._dummy.updateMatrix();
      this.flareMesh.setMatrixAt(i, this._dummy.matrix);

      // Vivid additive ground light-pool glow ring so flares/lures/traps light up arenas even with 0 PointLights on mobile!
      const glowFloorY = this.getGroundY(f.pos.x, f.pos.z) + 0.036;
      const flicker =
        f.kind === 'shock_trap'
          ? (f.armed ? 1.0 + 0.16 * Math.sin(this.simTime * 9.0 + i) : 0.65)
          : 1.0 + 0.14 * Math.sin(this.simTime * 26.0 + i * 1.7);
      const glowDiameter =
        f.kind === 'shock_trap'
          ? (this.isMobile ? 4.4 : 3.2) * flicker
          : (f.isShrapnelLure ? (this.isMobile ? 6.8 : 4.8) : this.isMobile ? 7.8 : 5.2) * flicker;
      this._dummy.position.set(f.pos.x, glowFloorY, f.pos.z);
      this._dummy.rotation.set(0, this.simTime * 0.9 + i, 0);
      this._dummy.scale.set(glowDiameter, 1, glowDiameter);
      this._dummy.updateMatrix();
      this.flareGlowMesh.setMatrixAt(i, this._dummy.matrix);
    }
    if (flareDirty) {
      this.flareMesh.instanceMatrix.needsUpdate = true;
      this.flareGlowMesh.instanceMatrix.needsUpdate = true;
    }
    if (flareColorDirty) {
      if (this.flareMesh.instanceColor) this.flareMesh.instanceColor.needsUpdate = true;
      if (this.flareGlowMesh.instanceColor) this.flareGlowMesh.instanceColor.needsUpdate = true;
    }
    this.flareMesh.visible = flareActive > 0;
    this.flareGlowMesh.visible = flareActive > 0;

    // Priority dynamic light (desktop only — mobile uses flareGlowMesh with NUM_POINT_LIGHTS=0!)
    if (!this.isMobile) {
      const chosenLight = primaryLightFlare ?? trapLightFlare;
      if (chosenLight) {
        this.flareLight.position.set(chosenLight.pos.x, chosenLight.pos.y + 0.6, chosenLight.pos.z);
        if (chosenLight.kind === 'shock_trap') {
          this.flareLight.color.setHex(0x38e8ff);
          this.flareLight.intensity = chosenLight.armed ? 3.2 + Math.sin(this.simTime * 10.0) * 1.3 : 1.5;
        } else {
          this.flareLight.color.setHex(chosenLight.isShrapnelLure ? 0xff9922 : 0xff3222);
          this.flareLight.intensity = 6.5 + Math.sin(this.simTime * 28.0) * 2.2;
        }
      } else {
        this.flareLight.intensity = 0;
      }
    }

    // 9. Expanding Tactical Shockwave Rings
    let swDirty = false;
    let swActive = 0;
    for (let i = 0; i < this.shockwaves.length; i++) {
      const sw = this.shockwaves[i];
      if (!sw.active) continue;
      swDirty = true;
      sw.life -= dt;
      if (sw.life <= 0) {
        sw.active = false;
        this.shockwaveMesh.setMatrixAt(i, this._zeroMatrix);
        continue;
      }
      swActive++;
      const t = 1 - sw.life / sw.maxLife;
      const eased = 1 - (1 - t) * (1 - t);
      const radius = 0.35 + (sw.maxRadius - 0.35) * eased;
      const fade = (1 - t) * (1 - t);

      this._dummy.position.copy(sw.pos);
      this._dummy.rotation.set(0, this.simTime * 0.6 + i, 0);
      this._dummy.scale.set(radius, 1, radius);
      this._dummy.updateMatrix();
      this.shockwaveMesh.setMatrixAt(i, this._dummy.matrix);

      this._tmpColor.copy(sw.color).multiplyScalar(fade);
      this.shockwaveMesh.setColorAt(i, this._tmpColor);
    }
    if (swDirty) {
      this.shockwaveMesh.instanceMatrix.needsUpdate = true;
      if (this.shockwaveMesh.instanceColor) this.shockwaveMesh.instanceColor.needsUpdate = true;
    }
    this.shockwaveMesh.visible = swActive > 0;

    // 10. Bio-Chem Shroud & Tactical Smoke Clouds
    let chemDirty = false;
    let chemActive = 0;
    for (let i = 0; i < this.chemClouds.length; i++) {
      const c = this.chemClouds[i];
      if (!c.active) continue;
      chemDirty = true;
      c.life -= dt;
      const baseIdx = i * CHEM_PUFFS_PER_CLOUD;
      if (c.life <= 0) {
        c.active = false;
        for (let p = 0; p < CHEM_PUFFS_PER_CLOUD; p++) {
          this.chemCloudMesh.setMatrixAt(baseIdx + p, this._zeroMatrix);
        }
        continue;
      }
      chemActive++;
      const age = c.maxLife - c.life;
      const growIn = Math.min(1, age / 0.35);
      const fadeOut = Math.min(1, c.life / 1.25);
      const envelope = growIn * fadeOut;

      for (let p = 0; p < CHEM_PUFFS_PER_CLOUD; p++) {
        const ang = c.seed + p * ((Math.PI * 2) / CHEM_PUFFS_PER_CLOUD) + this.simTime * (p % 2 === 0 ? 0.22 : -0.18);
        const ringR = p === 0 ? 0.12 * c.radius : c.radius * 0.48;
        const bob = Math.sin(this.simTime * 1.15 + p * 1.4 + c.seed) * 0.25;
        this._dummy.position.set(
          c.pos.x + Math.cos(ang) * ringR * growIn,
          c.pos.y + 0.9 + (p % 3) * 0.42 + bob,
          c.pos.z + Math.sin(ang) * ringR * growIn
        );
        if (cameraPos) {
          this._dummy.lookAt(cameraPos);
        }
        this._dummy.rotateZ(c.seed + p * 0.9 + this.simTime * 0.16);
        const puffScale = c.radius * (p === 0 ? 0.68 : 0.56) * envelope;
        this._dummy.scale.setScalar(Math.max(0.01, puffScale));
        this._dummy.updateMatrix();
        this.chemCloudMesh.setMatrixAt(baseIdx + p, this._dummy.matrix);
      }
    }
    if (chemDirty) this.chemCloudMesh.instanceMatrix.needsUpdate = true;
    this.chemCloudMesh.visible = chemActive > 0;

    // 11. Bio-Spitter Parabolic Glowing Acid Spit Projectiles
    let spitDirty = false;
    let spitActive = 0;
    for (let i = 0; i < this.spitProjectiles.length; i++) {
      const sp = this.spitProjectiles[i];
      if (!sp.active) continue;
      spitDirty = true;
      sp.life -= dt;
      sp.vel.y -= 14.0 * dt;

      const speed = sp.vel.length();
      const stepDist = speed * dt;
      let impacted = false;

      if (this.wallRaycastFn && speed > 0.05) {
        this._stepDir.copy(sp.vel).divideScalar(speed);
        const hit = this.wallRaycastFn(sp.pos, this._stepDir, stepDist + 0.16);
        if (hit && hit.distance < stepDist + 0.16) {
          sp.pos.addScaledVector(this._stepDir, Math.max(0, hit.distance - 0.05));
          impacted = true;
        }
      }

      if (!impacted) {
        sp.pos.addScaledVector(sp.vel, dt);
        const floorY = this.getGroundY(sp.pos.x, sp.pos.z) + 0.08;
        if (sp.pos.y <= floorY) {
          sp.pos.y = floorY;
          impacted = true;
        }
      }

      if (impacted || sp.life <= 0) {
        sp.active = false;
        this.spitMesh.setMatrixAt(i, this._zeroMatrix);
        this._impactPos.copy(sp.pos);
        const cb = sp.onImpact;
        sp.onImpact = undefined;
        this.spawnBurst(this._impactPos, 0x62ff2e, 10, 4.5, 1.0);
        cb?.(this._impactPos);
        continue;
      }

      spitActive++;
      sp.dripTimer -= dt;
      if (sp.dripTimer <= 0) {
        sp.dripTimer = 0.055;
        this.spawnBurst(sp.pos, 0x76ff33, 1, 1.4, 0.5);
      }

      this._dummy.position.copy(sp.pos);
      if (speed > 0.2) {
        this._dir.copy(sp.vel).divideScalar(speed);
        this._quat.setFromUnitVectors(this._up, this._dir);
        this._dummy.quaternion.copy(this._quat);
      }
      this._dummy.scale.set(0.85, 1.55, 0.85);
      this._dummy.updateMatrix();
      this.spitMesh.setMatrixAt(i, this._dummy.matrix);
    }
    if (spitDirty) this.spitMesh.instanceMatrix.needsUpdate = true;
    this.spitMesh.visible = spitActive > 0;

    // 12. Subtle Atmospheric Dust / Ash Motes (strictly gated by thermal preset `enableFogParticles`)
    if (this.fogParticlesEnabled && cameraPos) {
      const box = 22.0;
      const half = 11.0;
      const cx = cameraPos.x;
      const cz = cameraPos.z;
      for (let i = 0; i < DUST_MOTE_COUNT; i++) {
        const m = this.dustSeeds[i];
        let wx = m.ox + this.simTime * m.speed * 0.7;
        let wz = m.oz + Math.sin(this.simTime * 0.4 + m.phase) * 1.4;
        // Wrap cleanly around camera horizontal position without allocations
        wx = cx + ((((wx - cx + half) % box) + box) % box) - half;
        wz = cz + ((((wz - cz + half) % box) + box) % box) - half;
        const wy = this.getGroundY(wx, wz) + m.oy + Math.sin(this.simTime * m.speed + m.phase) * 0.45;
        const dx = wx - cx;
        const dy = wy - cameraPos.y;
        const dz = wz - cz;
        if (dx * dx + dy * dy + dz * dz < 6.76) {
          this.dustMesh.setMatrixAt(i, this._zeroMatrix);
          continue;
        }

        this._dummy.position.set(wx, wy, wz);
        this._dummy.lookAt(cameraPos);
        this._dummy.scale.setScalar(m.scale);
        this._dummy.updateMatrix();
        this.dustMesh.setMatrixAt(i, this._dummy.matrix);
      }
      this.dustMesh.instanceMatrix.needsUpdate = true;
      this.dustMesh.visible = true;
    } else {
      this.dustMesh.visible = false;
    }
  }

  /**
   * Clears all active pooled VFX instances, resets simulation clock, and hides every pool (0 DC).
   */
  public reset(): void {
    this.simTime = 0;
    this.muzzleLightLife = 0;
    this.muzzleLight.intensity = 0;
    this.flareLight.intensity = 0;
    this.contactShadowCursor = 0;
    this.prevContactShadowCount = 0;

    for (let i = 0; i < this.tracers.length; i++) {
      this.tracers[i].active = false;
      this.tracersMesh.setMatrixAt(i, this._zeroMatrix);
    }
    for (let i = 0; i < this.sparks.length; i++) {
      this.sparks[i].active = false;
      this.sparksMesh.setMatrixAt(i, this._zeroMatrix);
    }
    for (let i = 0; i < this.shells.length; i++) {
      this.shells[i].active = false;
      this.shellsMesh.setMatrixAt(i, this._zeroMatrix);
    }
    for (let i = 0; i < this.worldFlashes.length; i++) {
      this.worldFlashes[i].active = false;
      this.worldFlashMesh.setMatrixAt(i, this._zeroMatrix);
    }
    for (let i = 0; i < this.decals.length; i++) {
      this.decals[i].active = false;
      this.decalMesh.setMatrixAt(i, this._zeroMatrix);
    }
    for (let i = 0; i < this.acidPools.length; i++) {
      this.acidPools[i].active = false;
      this.acidMesh.setMatrixAt(i, this._zeroMatrix);
    }
    for (let i = 0; i < this.flares.length; i++) {
      this.flares[i].active = false;
      this.flares[i].onTrigger = undefined;
      this.flareMesh.setMatrixAt(i, this._zeroMatrix);
      this.flareGlowMesh.setMatrixAt(i, this._zeroMatrix);
    }
    for (let i = 0; i < this.shockwaves.length; i++) {
      this.shockwaves[i].active = false;
      this.shockwaveMesh.setMatrixAt(i, this._zeroMatrix);
    }
    for (let i = 0; i < this.chemClouds.length; i++) {
      this.chemClouds[i].active = false;
    }
    for (let i = 0; i < MAX_CHEM_CLOUDS * CHEM_PUFFS_PER_CLOUD; i++) {
      this.chemCloudMesh.setMatrixAt(i, this._zeroMatrix);
    }
    for (let i = 0; i < this.spitProjectiles.length; i++) {
      this.spitProjectiles[i].active = false;
      this.spitProjectiles[i].onImpact = undefined;
      this.spitMesh.setMatrixAt(i, this._zeroMatrix);
    }
    for (let i = 0; i < DUST_MOTE_COUNT; i++) {
      this.dustMesh.setMatrixAt(i, this._zeroMatrix);
    }
    for (let i = 0; i < MAX_CONTACT_SHADOWS; i++) {
      this.contactShadowMesh.setMatrixAt(i, this._zeroMatrix);
    }

    for (let i = 0; i < this.ownedMeshes.length; i++) {
      this.ownedMeshes[i].instanceMatrix.needsUpdate = true;
      this.ownedMeshes[i].visible = false;
    }
  }

  /** Backward-compatible alias for `reset()`. */
  public clearAll(): void {
    this.reset();
  }

  /**
   * Permanently disposes all instanced meshes, geometries, materials, textures, and dynamic lights.
   */
  public dispose(): void {
    if (this.disposed) return;
    this.reset();
    this.disposed = true;
    this.groundHeightFn = null;
    this.wallRaycastFn = null;

    for (let i = 0; i < this.ownedMeshes.length; i++) {
      const m = this.ownedMeshes[i];
      this.scene.remove(m);
      m.geometry.dispose();
      if (Array.isArray(m.material)) {
        for (const mat of m.material) mat.dispose();
      } else {
        m.material.dispose();
      }
      m.dispose();
    }
    this.ownedMeshes = [];

    for (let i = 0; i < this.ownedTextures.length; i++) {
      this.ownedTextures[i].dispose();
    }
    this.ownedTextures = [];

    this.scene.remove(this.muzzleLight);
    this.scene.remove(this.flareLight);
  }
}
