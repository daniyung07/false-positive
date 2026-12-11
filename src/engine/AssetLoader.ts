import * as THREE from 'three';
import { GLTFLoader, type GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/examples/jsm/loaders/KTX2Loader.js';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import * as SkeletonUtils from 'three/examples/jsm/utils/SkeletonUtils.js';
import type { WebGPURenderer } from 'three/webgpu';
import type { WeaponId } from '../config/weapons';
import type { SurvivorProfile } from '../config/characters';
import type { HumanSpec, ZombieSpec } from '../config/enemies';
import { detectMobileDevice } from '../config/thermalPresets';

export type WorldWeaponModelId = WeaponId | 'remington_700';
export type HitFlashVariant = 'crimson' | 'acid' | 'spark';
export type ActorArchetype = 'human' | 'zombie' | 'mutant';
export type ActorActionName =
  | 'idle'
  | 'walk'
  | 'run'
  | 'sprint'
  | 'crouch'
  | 'crouch_idle'
  | 'reload'
  | 'bow'
  | 'attack'
  | 'roar'
  | 'death';

export const SHARED_ANIM_PACK_URL = 'assets/models/mixamo_anims_shared.glb';

/** Reference standing Hips.y (meters) of the unified Leeoo Mixamo animation donor rig */
const CLIP_REF_HIPS_Y = 1.03;

/** Calibrated ground Y offsets (in unscaled model meters) after Hips-proportional scaling */
const MODEL_GROUND_OFFSETS: Record<string, number> = {
  'marcus_swat.glb': 0.0,
  'elena_breacher.glb': 0.0,
  'leo_scout.glb': 0.0,
  'talia_hazmat.glb': 0.0,
  'jax_eod.glb': 0.0,
  'warden_vanguard.glb': -0.015,
  'zombie_shambler.glb': 0.0,
  'zombie_sprinter.glb': 0.0,
  'zombie_spitter.glb': 0.0,
  'zombie_stalker.glb': 0.0,
  'zombie_brute.glb': 0.085,
  'boss_specimen0.glb': 0.045
};

/** Default 1:1 world-meter RightHand socket transform aligning rifle/shotgun pistol grip in palm & foregrip in LeftHand */
const FIREARM_SOCKET_POS = new THREE.Vector3(0.048, 0.124, 0.014);
const FIREARM_SOCKET_ROT = new THREE.Euler(-1.44, -0.04, -1.62, 'XYZ');

/** Clean 1:1 world-meter RightHand socket offset for suppressed Glock-17 (keeps grip in right palm & away from suppressor) */
const GLOCK_SOCKET_POS = new THREE.Vector3(0.048, 0.072, 0.008);

/** Right firing-notch pistol offset for Ballistic Shield Enforcer (clears shield edge & viewport glass cleanly) */
const SHIELD_GLOCK_SOCKET_POS = new THREE.Vector3(0.075, 0.125, 0.019);
const SHIELD_GLOCK_SOCKET_ROT = new THREE.Euler(-1.127, 0.104, -1.742, 'XYZ');

/** Meter-scale LeftHand palm grip offset for Leo's Compound Bow (upright alignment solved dynamically in actor space) */
const BOW_GRIP_LOCAL_POS = new THREE.Vector3(0.014, 0.072, 0.018);

export interface TacticalLocomotionPose {
  /** Smooth 0..1 grounded low combat slide blend */
  slideBlend?: number;
  /** Slide lead-side tilt sign (-1 or +1) */
  slideTiltSign?: number;
  /** Smooth 0..1 airborne jump/fall pose blend */
  airborneBlend?: number;
  /** Vertical velocity (m/s) modulating jump tuck vs landing brace */
  verticalVel?: number;
  /** Lower-body strafe hip yaw twist in radians (clamped strictly to [-0.733, +0.733] = ±42 deg) */
  strafeHipYaw?: number;
}

export interface PreAimQuatCache {
  hipsPos: THREE.Vector3;
  hips: THREE.Quaternion;
  spineRoot: THREE.Quaternion;
  spine: THREE.Quaternion;
  spine2: THREE.Quaternion;
  head: THREE.Quaternion;
  leftShoulder: THREE.Quaternion;
  leftArm: THREE.Quaternion;
  leftForeArm: THREE.Quaternion;
  leftHand: THREE.Quaternion;
  rightShoulder: THREE.Quaternion;
  rightArm: THREE.Quaternion;
  rightForeArm: THREE.Quaternion;
  rightHand: THREE.Quaternion;
  leftUpLeg: THREE.Quaternion;
  leftLeg: THREE.Quaternion;
  leftFoot: THREE.Quaternion;
  rightUpLeg: THREE.Quaternion;
  rightLeg: THREE.Quaternion;
  rightFoot: THREE.Quaternion;
}

export interface PreZombieQuatCache {
  hipsPos: THREE.Vector3;
  hips: THREE.Quaternion;
  spineRoot: THREE.Quaternion;
  spine: THREE.Quaternion;
  spine2: THREE.Quaternion;
  head: THREE.Quaternion;
  leftArm: THREE.Quaternion;
  leftForeArm: THREE.Quaternion;
  rightArm: THREE.Quaternion;
  rightForeArm: THREE.Quaternion;
  leftUpLeg: THREE.Quaternion;
  leftLeg: THREE.Quaternion;
  leftFoot: THREE.Quaternion;
  rightUpLeg: THREE.Quaternion;
  rightLeg: THREE.Quaternion;
  rightFoot: THREE.Quaternion;
}

export interface PBRTextureSet {
  diff: THREE.Texture;
  nor: THREE.Texture;
  arm: THREE.Texture;
}

export interface RiggedActorInstance {
  root: THREE.Group;
  model: THREE.Object3D;
  mixer: THREE.AnimationMixer;
  actions: Record<string, THREE.AnimationAction>;
  /** Direct action handles preserved for backward compatibility */
  idleAction: THREE.AnimationAction | null;
  walkAction: THREE.AnimationAction | null;
  runAction: THREE.AnimationAction | null;
  activeAction: THREE.AnimationAction | null;
  currentActionName: ActorActionName;
  isDeadAnim: boolean;
  /**
   * Smoothly crossfades to a canonical action ('idle'|'walk'|'run'|'sprint'|'crouch'|'crouch_idle'|'reload'|'bow'|'attack'|'roar'|'death')
   * or legacy capitalized ('Idle'|'Walk'|'Run'). One-shots ('attack'|'roar') auto-return to the active loop; 'death' clamps permanently.
   */
  playAction: (
    name: ActorActionName | string,
    fadeSec?: number,
    loopOnce?: boolean,
    forceInterrupt?: boolean
  ) => boolean;
  weaponSocket: THREE.Group | null;
  hipsBone: THREE.Bone | null;
  headBone: THREE.Bone | null;
  spineRootBone: THREE.Bone | null;
  spineBone: THREE.Bone | null;
  spine2Bone: THREE.Bone | null;
  leftShoulderBone: THREE.Bone | null;
  leftArmBone: THREE.Bone | null;
  leftForeArmBone: THREE.Bone | null;
  leftHandBone: THREE.Bone | null;
  rightShoulderBone: THREE.Bone | null;
  rightArmBone: THREE.Bone | null;
  rightForeArmBone: THREE.Bone | null;
  rightHandBone: THREE.Bone | null;
  leftUpLegBone: THREE.Bone | null;
  leftLegBone: THREE.Bone | null;
  leftFootBone: THREE.Bone | null;
  rightUpLegBone: THREE.Bone | null;
  rightLegBone: THREE.Bone | null;
  rightFootBone: THREE.Bone | null;
  restHipsY: number;
  meshes: THREE.SkinnedMesh[];
  /** Per-instance owned materials (empty when sharing archetype materials to avoid cross-instance mutation). */
  materials: THREE.Material[];
  /** Steady-state materials aligned 1:1 with `meshes` (shared per archetype for minimal draw calls & state changes). */
  baseMaterials: THREE.Material[];
  /** Cache key per SkinnedMesh for zero-alloc hit-flash material swaps. */
  materialKeys: string[];
  archetype: ActorArchetype;
  modelUrl: string;
  baseScale: number;
  groundOffsetY: number;
  isZombie?: boolean;
  hasShield?: boolean;
  shieldPivot?: THREE.Group;
  visorMerged?: boolean;
  sourceDiffuseMap?: THREE.Texture | null;
  hitFlashActive?: HitFlashVariant | null;
  ventMesh?: THREE.Mesh;
  ventCoreMesh?: THREE.Mesh;
  /** Cached pre-aim bone quaternions guaranteeing 100% idempotent aim offsets (prevents spine drift under Pause/HUD Editor/Deploy). */
  _preAimQuats: PreAimQuatCache;
  /** True while additive tactical aim pose is currently applied on top of `_preAimQuats`. */
  _aimPoseApplied: boolean;
  /** Cached pre-hunch bone quaternions for zombie organic head/spine/leg offsets. */
  _preZombieQuats: PreZombieQuatCache;
  /** True while additive zombie hunch pose is currently applied on top of `_preZombieQuats`. */
  _zombiePoseApplied: boolean;
}

export type RiggedActor = RiggedActorInstance;

/**
 * Restores cached pre-aim bone transforms before mixer evaluation or consecutive `applyTacticalAimPose` calls,
 * making cumulative 180-degree spine/head/leg drift mathematically impossible under Pause, HUD Editor, or Deploy Menu.
 */
export function restorePreAimPose(rig: RiggedActorInstance | null | undefined): void {
  if (!rig || !rig._aimPoseApplied) return;
  const q = rig._preAimQuats;
  if (rig.hipsBone) {
    rig.hipsBone.position.copy(q.hipsPos);
    rig.hipsBone.quaternion.copy(q.hips);
  }
  if (rig.spineRootBone) rig.spineRootBone.quaternion.copy(q.spineRoot);
  if (rig.spineBone) rig.spineBone.quaternion.copy(q.spine);
  if (rig.spine2Bone) rig.spine2Bone.quaternion.copy(q.spine2);
  if (rig.headBone) rig.headBone.quaternion.copy(q.head);
  if (rig.leftShoulderBone) rig.leftShoulderBone.quaternion.copy(q.leftShoulder);
  if (rig.leftArmBone) rig.leftArmBone.quaternion.copy(q.leftArm);
  if (rig.leftForeArmBone) rig.leftForeArmBone.quaternion.copy(q.leftForeArm);
  if (rig.leftHandBone) rig.leftHandBone.quaternion.copy(q.leftHand);
  if (rig.rightShoulderBone) rig.rightShoulderBone.quaternion.copy(q.rightShoulder);
  if (rig.rightArmBone) rig.rightArmBone.quaternion.copy(q.rightArm);
  if (rig.rightForeArmBone) rig.rightForeArmBone.quaternion.copy(q.rightForeArm);
  if (rig.rightHandBone) rig.rightHandBone.quaternion.copy(q.rightHand);
  if (rig.leftUpLegBone) rig.leftUpLegBone.quaternion.copy(q.leftUpLeg);
  if (rig.leftLegBone) rig.leftLegBone.quaternion.copy(q.leftLeg);
  if (rig.leftFootBone) rig.leftFootBone.quaternion.copy(q.leftFoot);
  if (rig.rightUpLegBone) rig.rightUpLegBone.quaternion.copy(q.rightUpLeg);
  if (rig.rightLegBone) rig.rightLegBone.quaternion.copy(q.rightLeg);
  if (rig.rightFootBone) rig.rightFootBone.quaternion.copy(q.rightFoot);
  rig._aimPoseApplied = false;
}

/**
 * Restores cached pre-hunch bone transforms on infected actors before mixer evaluation or consecutive hunch calls.
 */
export function restorePreZombiePose(rig: RiggedActorInstance | null | undefined): void {
  if (!rig || !rig._zombiePoseApplied) return;
  const q = rig._preZombieQuats;
  if (rig.hipsBone) {
    rig.hipsBone.position.copy(q.hipsPos);
    rig.hipsBone.quaternion.copy(q.hips);
  }
  if (rig.spineRootBone) rig.spineRootBone.quaternion.copy(q.spineRoot);
  if (rig.spineBone) rig.spineBone.quaternion.copy(q.spine);
  if (rig.spine2Bone) rig.spine2Bone.quaternion.copy(q.spine2);
  if (rig.headBone) rig.headBone.quaternion.copy(q.head);
  if (rig.leftArmBone) rig.leftArmBone.quaternion.copy(q.leftArm);
  if (rig.leftForeArmBone) rig.leftForeArmBone.quaternion.copy(q.leftForeArm);
  if (rig.rightArmBone) rig.rightArmBone.quaternion.copy(q.rightArm);
  if (rig.rightForeArmBone) rig.rightForeArmBone.quaternion.copy(q.rightForeArm);
  if (rig.leftUpLegBone) rig.leftUpLegBone.quaternion.copy(q.leftUpLeg);
  if (rig.leftLegBone) rig.leftLegBone.quaternion.copy(q.leftLeg);
  if (rig.leftFootBone) rig.leftFootBone.quaternion.copy(q.leftFoot);
  if (rig.rightUpLegBone) rig.rightUpLegBone.quaternion.copy(q.rightUpLeg);
  if (rig.rightLegBone) rig.rightLegBone.quaternion.copy(q.rightLeg);
  if (rig.rightFootBone) rig.rightFootBone.quaternion.copy(q.rightFoot);
  rig._zombiePoseApplied = false;
}

export interface HumanDecorationResult {
  laserLine?: THREE.Mesh;
  shieldMesh?: THREE.Mesh;
  ventMesh?: THREE.Mesh;
  muzzleObj?: THREE.Object3D;
}

interface TacticalArmorPalette {
  id: string;
  armorHex: number;
  undersuitHex: number;
  accentHex: number;
  visorHex: number;
  visorEmissive: number;
  roughness: number;
  metalness: number;
  plateBoost: number;
}

/** Dark Aegis Commander armor bake specifically for Commander Vance ("The Warden") on Vanguard's armor atlas */
const WARDEN_ARMOR_PALETTE: TacticalArmorPalette = {
  id: 'purge_warden_v2',
  armorHex: 0x353c48,      // Dark obsidian-gunmetal ballistic plates (preserves full scratch/panel detail!)
  undersuitHex: 0x161920,  // Matte black Kevlar honeycomb undersuit
  accentHex: 0xe63518,     // Incandescent Directive-9 crimson armor trim
  visorHex: 0xff3311,
  visorEmissive: 2.2,
  roughness: 0.64,
  metalness: 0.3,
  plateBoost: 1.18
};

const _xfMat = new THREE.Matrix4();
const _xfQuat = new THREE.Quaternion();
const _xfEuler = new THREE.Euler();
const _xfPos = new THREE.Vector3();
const _xfScale = new THREE.Vector3();
const _xfColor = new THREE.Color();

// Zero-allocation scratch objects for keeping Shield Enforcer's ballistic shield dead-vertical in actor space
const _shieldDesiredMat = new THREE.Matrix4();
const _shieldParentInv = new THREE.Matrix4();
const _shieldLocalMat = new THREE.Matrix4();
const _shieldPos = new THREE.Vector3();
const _shieldQuat = new THREE.Quaternion();
const _shieldScale = new THREE.Vector3();

// Zero-allocation scratch objects for keeping Leo's Compound Bow strictly upright & forward-aimed in LeftHand
const _bowRootWorldQ = new THREE.Quaternion();
const _bowHandWorldQ = new THREE.Quaternion();
const _bowDesiredActorQ = new THREE.Quaternion();
const _bowDesiredWorldQ = new THREE.Quaternion();
const _bowAimEuler = new THREE.Euler(0, 0, 0, 'YXZ');

// Zero-allocation scratch objects for exact actor-space procedural bone offsets (slide, jump, strafe, bash, flinch, stalker crouch)
const _actorRootQ = new THREE.Quaternion();
const _actorParentQ = new THREE.Quaternion();
const _actorRelParentQ = new THREE.Quaternion();
const _actorRelInvQ = new THREE.Quaternion();
const _poseDeltaQ = new THREE.Quaternion();
const _poseEuler = new THREE.Euler(0, 0, 0, 'YXZ');

/**
 * Applies an actor-space rotation delta `actorDeltaQ` cleanly onto `bone` without allocating.
 * Actor space has +X = character Left, +Y = Up, +Z = Forward.
 */
function applyActorSpaceBoneRot(
  root: THREE.Object3D,
  bone: THREE.Bone | null,
  rx: number,
  ry: number,
  rz: number
): void {
  if (!bone || !bone.parent) return;
  if (Math.abs(rx) < 1e-4 && Math.abs(ry) < 1e-4 && Math.abs(rz) < 1e-4) return;
  _poseEuler.set(rx, ry, rz, 'YXZ');
  _poseDeltaQ.setFromEuler(_poseEuler);
  root.updateWorldMatrix(false, false);
  bone.parent.updateWorldMatrix(true, false);
  root.getWorldQuaternion(_actorRootQ);
  bone.parent.getWorldQuaternion(_actorParentQ);
  _actorRelParentQ.copy(_actorRootQ).invert().multiply(_actorParentQ);
  _actorRelInvQ.copy(_actorRelParentQ).invert();
  bone.quaternion.premultiply(_actorRelParentQ).premultiply(_poseDeltaQ).premultiply(_actorRelInvQ);
}

/**
 * Transforms a primitive BufferGeometry cleanly before merging into 1 draw call.
 * Always disposes the source indexed geometry after `toNonIndexed()` to prevent GPU buffer leaks,
 * and optionally stamps uniform RGB vertex colors so multi-tone assemblies render in 1 draw call.
 */
function xformGeom(
  geom: THREE.BufferGeometry,
  px = 0,
  py = 0,
  pz = 0,
  rx = 0,
  ry = 0,
  rz = 0,
  colorHex?: number,
  sx = 1,
  sy = 1,
  sz = 1
): THREE.BufferGeometry {
  let g: THREE.BufferGeometry;
  if (geom.index) {
    g = geom.toNonIndexed();
    geom.dispose();
  } else {
    g = geom;
  }

  _xfEuler.set(rx, ry, rz);
  _xfQuat.setFromEuler(_xfEuler);
  _xfPos.set(px, py, pz);
  _xfScale.set(sx, sy, sz);
  _xfMat.compose(_xfPos, _xfQuat, _xfScale);
  g.applyMatrix4(_xfMat);

  if (!g.getAttribute('normal')) {
    g.computeVertexNormals();
  }
  if (!g.getAttribute('uv')) {
    const count = g.getAttribute('position').count;
    g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(count * 2), 2));
  }

  if (colorHex !== undefined) {
    const posAttr = g.getAttribute('position');
    const count = posAttr.count;
    const colors = new Float32Array(count * 3);
    _xfColor.setHex(colorHex);
    for (let i = 0; i < count; i++) {
      const o = i * 3;
      colors[o] = _xfColor.r;
      colors[o + 1] = _xfColor.g;
      colors[o + 2] = _xfColor.b;
    }
    g.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  }

  return g;
}

/**
 * Merges an array of non-indexed BufferGeometries and disposes every intermediate geometry.
 */
function mergeAndDispose(parts: THREE.BufferGeometry[]): THREE.BufferGeometry {
  const merged = mergeGeometries(parts, false);
  for (let i = 0; i < parts.length; i++) {
    parts[i].dispose();
  }
  if (!merged) {
    throw new Error('AssetLoader: mergeGeometries returned null due to mismatched attributes.');
  }
  return merged;
}

/**
 * Analytical 12-edge, 8-corner CNC-chamfered cuboid (44 tris, watertight, exact outer bounds `w × h × d`)
 * so world firearms catch crisp specular highlights along receivers, slides, stocks, handguards, and optics!
 */
function makeWorldChamferedBox(
  w: number,
  h: number,
  d: number,
  bevel?: number
): THREE.BufferGeometry {
  const hx = w * 0.5;
  const hy = h * 0.5;
  const hz = d * 0.5;
  const b = Math.min(bevel ?? Math.min(hx, hy, hz) * 0.22, hx * 0.44, hy * 0.44, hz * 0.44);
  if (b <= 1e-6) {
    return new THREE.BoxGeometry(w, h, d);
  }
  const ix = hx - b;
  const iy = hy - b;
  const iz = hz - b;

  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const UV_SCALE = 4.5;

  const vx = (sx: number, sy: number, sz: number): [number, number, number] => [sx * hx, sy * iy, sz * iz];
  const vy = (sx: number, sy: number, sz: number): [number, number, number] => [sx * ix, sy * hy, sz * iz];
  const vz = (sx: number, sy: number, sz: number): [number, number, number] => [sx * ix, sy * iy, sz * hz];

  const pushTri = (
    a: [number, number, number],
    bPt: [number, number, number],
    c: [number, number, number],
    outX: number,
    outY: number,
    outZ: number
  ) => {
    const abx = bPt[0] - a[0];
    const aby = bPt[1] - a[1];
    const abz = bPt[2] - a[2];
    const acx = c[0] - a[0];
    const acy = c[1] - a[1];
    const acz = c[2] - a[2];
    let nx = aby * acz - abz * acy;
    let ny = abz * acx - abx * acz;
    let nz = abx * acy - aby * acx;
    let p1 = bPt;
    let p2 = c;
    if (nx * outX + ny * outY + nz * outZ < 0) {
      p1 = c;
      p2 = bPt;
      nx = -nx;
      ny = -ny;
      nz = -nz;
    }
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len;
    ny /= len;
    nz /= len;
    const ax = Math.abs(nx);
    const ay = Math.abs(ny);
    const az = Math.abs(nz);
    const pts = [a, p1, p2];
    for (let i = 0; i < 3; i++) {
      const p = pts[i];
      positions.push(p[0], p[1], p[2]);
      normals.push(nx, ny, nz);
      if (ax >= ay && ax >= az) {
        uvs.push(p[2] * UV_SCALE, p[1] * UV_SCALE);
      } else if (ay >= ax && ay >= az) {
        uvs.push(p[0] * UV_SCALE, p[2] * UV_SCALE);
      } else {
        uvs.push(p[0] * UV_SCALE, p[1] * UV_SCALE);
      }
    }
  };

  const pushQuad = (
    a: [number, number, number],
    bPt: [number, number, number],
    c: [number, number, number],
    dPt: [number, number, number],
    outX: number,
    outY: number,
    outZ: number
  ) => {
    pushTri(a, bPt, c, outX, outY, outZ);
    pushTri(a, c, dPt, outX, outY, outZ);
  };

  pushQuad(vx(1, -1, 1), vx(1, -1, -1), vx(1, 1, -1), vx(1, 1, 1), 1, 0, 0);
  pushQuad(vx(-1, -1, -1), vx(-1, -1, 1), vx(-1, 1, 1), vx(-1, 1, -1), -1, 0, 0);
  pushQuad(vy(-1, 1, 1), vy(1, 1, 1), vy(1, 1, -1), vy(-1, 1, -1), 0, 1, 0);
  pushQuad(vy(-1, -1, -1), vy(1, -1, -1), vy(1, -1, 1), vy(-1, -1, 1), 0, -1, 0);
  pushQuad(vz(-1, -1, 1), vz(1, -1, 1), vz(1, 1, 1), vz(-1, 1, 1), 0, 0, 1);
  pushQuad(vz(1, -1, -1), vz(-1, -1, -1), vz(-1, 1, -1), vz(1, 1, -1), 0, 0, -1);

  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      pushQuad(vx(sx, sy, -1), vx(sx, sy, 1), vy(sx, sy, 1), vy(sx, sy, -1), sx, sy, 0);
    }
  }
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      pushQuad(vx(sx, -1, sz), vx(sx, 1, sz), vz(sx, 1, sz), vz(sx, -1, sz), sx, 0, sz);
    }
  }
  for (const sy of [-1, 1]) {
    for (const sz of [-1, 1]) {
      pushQuad(vy(-1, sy, sz), vy(1, sy, sz), vz(1, sy, sz), vz(-1, sy, sz), 0, sy, sz);
    }
  }
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      for (const sz of [-1, 1]) {
        pushTri(vx(sx, sy, sz), vy(sx, sy, sz), vz(sx, sy, sz), sx, sy, sz);
      }
    }
  }

  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  return g;
}

function makeWorldLathePart(
  profile: ReadonlyArray<readonly [number, number]>,
  segments = 16
): THREE.BufferGeometry {
  const pts: THREE.Vector2[] = [];
  for (let i = 0; i < profile.length; i++) {
    pts.push(new THREE.Vector2(Math.max(0.00015, profile[i][0]), profile[i][1]));
  }
  return new THREE.LatheGeometry(pts, segments);
}

/**
 * Dequantizes a SkinnedMesh BufferGeometry into plain Float32/Uint16 attributes with optional
 * vertex-space transform and skeleton bone index remapping so two same-material SkinnedMeshes
 * (e.g. `marcus_swat.glb` Soldier_head_1 helmet + Soldier_body) merge losslessly into 1 draw call!
 */
function dequantizeSkinnedGeometry(
  srcGeom: THREE.BufferGeometry,
  transformMat: THREE.Matrix4 | null,
  skinRemap: Int32Array | null
): THREE.BufferGeometry {
  const g = new THREE.BufferGeometry();
  const attrNames = ['position', 'normal', 'uv', 'skinIndex', 'skinWeight'] as const;
  for (let ai = 0; ai < attrNames.length; ai++) {
    const name = attrNames[ai];
    const attr = srcGeom.getAttribute(name);
    if (!attr) continue;
    const itemSize = attr.itemSize;
    const count = attr.count;
    if (name === 'skinIndex') {
      const out = new Uint16Array(count * itemSize);
      for (let i = 0; i < count; i++) {
        for (let k = 0; k < itemSize; k++) {
          const raw = Math.round(attr.getComponent(i, k));
          out[i * itemSize + k] = skinRemap ? skinRemap[raw] : raw;
        }
      }
      g.setAttribute(name, new THREE.BufferAttribute(out, itemSize));
    } else {
      const out = new Float32Array(count * itemSize);
      for (let i = 0; i < count; i++) {
        for (let k = 0; k < itemSize; k++) {
          out[i * itemSize + k] = attr.getComponent(i, k);
        }
      }
      g.setAttribute(name, new THREE.BufferAttribute(out, itemSize));
    }
  }
  if (srcGeom.index) {
    const srcIdx = srcGeom.index;
    const outIdx = new Uint32Array(srcIdx.count);
    for (let i = 0; i < srcIdx.count; i++) {
      outIdx[i] = srcIdx.getX(i);
    }
    g.setIndex(new THREE.BufferAttribute(outIdx, 1));
  }
  if (transformMat) {
    g.applyMatrix4(transformMat);
  }
  return g;
}

/**
 * Merges same-material non-visor SkinnedMeshes within a cached GLTF template scene ONCE on load
 * (e.g. merges `marcus_swat.glb`'s `Soldier_head_1` helmet into `Soldier_body` -> -1 DC per Marcus & Purge Trooper!).
 */
function mergeSameMaterialSkinnedMeshes(scene: THREE.Object3D): void {
  try {
    scene.updateMatrixWorld(true);
    const byMat = new Map<THREE.Material, THREE.SkinnedMesh[]>();
    scene.traverse((obj) => {
      if (!(obj as THREE.SkinnedMesh).isSkinnedMesh) return;
      const sm = obj as THREE.SkinnedMesh;
      if (sm.name.toLowerCase().includes('visor')) return;
      if (Array.isArray(sm.material) || !sm.skeleton) return;
      const list = byMat.get(sm.material) ?? [];
      list.push(sm);
      byMat.set(sm.material, list);
    });

    for (const group of byMat.values()) {
      if (group.length < 2) continue;
      // Pick the largest mesh (most bones / triangles) as primary host
      group.sort((a, b) => b.skeleton.bones.length - a.skeleton.bones.length);
      const host = group[0];
      const hostBones = host.skeleton.bones.slice();
      const hostInverses = host.skeleton.boneInverses.map((m) => m.clone());
      const parts: THREE.BufferGeometry[] = [dequantizeSkinnedGeometry(host.geometry, null, null)];
      const mergedDonors: THREE.SkinnedMesh[] = [];

      for (let gi = 1; gi < group.length; gi++) {
        const donor = group[gi];
        // Find a shared bone to compute exact quantization-space alignment matrix M
        let sharedD = -1;
        let sharedH = -1;
        for (let di = 0; di < donor.skeleton.bones.length; di++) {
          const hi = hostBones.indexOf(donor.skeleton.bones[di]);
          if (hi >= 0) {
            sharedD = di;
            sharedH = hi;
            break;
          }
        }
        if (sharedD < 0 || sharedH < 0) continue;

        const matM = hostInverses[sharedH].clone().invert().multiply(donor.skeleton.boneInverses[sharedD]);
        const matMinv = matM.clone().invert();
        const remap = new Int32Array(donor.skeleton.bones.length);
        for (let di = 0; di < donor.skeleton.bones.length; di++) {
          const bone = donor.skeleton.bones[di];
          let hi = hostBones.indexOf(bone);
          if (hi < 0) {
            hi = hostBones.length;
            hostBones.push(bone);
            hostInverses.push(donor.skeleton.boneInverses[di].clone().multiply(matMinv));
          }
          remap[di] = hi;
        }
        parts.push(dequantizeSkinnedGeometry(donor.geometry, matM, remap));
        mergedDonors.push(donor);
      }

      if (mergedDonors.length === 0) {
        parts[0].dispose();
        continue;
      }

      const mergedGeom = mergeGeometries(parts, false);
      for (let i = 0; i < parts.length; i++) parts[i].dispose();
      if (!mergedGeom) continue;

      host.geometry.dispose();
      host.geometry = mergedGeom;
      const combinedSkel = new THREE.Skeleton(hostBones, hostInverses);
      host.bind(combinedSkel, host.bindMatrix);

      for (let i = 0; i < mergedDonors.length; i++) {
        const donor = mergedDonors[i];
        donor.geometry.dispose();
        if (donor.parent) donor.parent.remove(donor);
      }
    }
  } catch (err) {
    console.warn('[AssetLoader] SkinnedMesh same-material merge skipped:', err);
  }
}

function createWeaponSurfaceTextures(): {
  map: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
} {
  const S = 256;
  const height = new Float32Array(S * S);

  let seed = 3137;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  const rowBias = new Float32Array(S);
  for (let y = 0; y < S; y++) {
    rowBias[y] = (rand() - 0.5) * 0.34;
  }
  for (let y = 0; y < S; y++) {
    const smoothRow =
      rowBias[(y + S - 1) & (S - 1)] * 0.22 + rowBias[y] * 0.56 + rowBias[(y + 1) & (S - 1)] * 0.22;
    let streak = 0;
    for (let x = 0; x < S; x++) {
      streak = streak * 0.84 + (rand() - 0.5) * 0.24;
      const grain = (rand() - 0.5) * 0.26;
      height[y * S + x] = THREE.MathUtils.clamp(0.5 + smoothRow + streak + grain, 0, 1);
    }
  }

  const diffCanvas = document.createElement('canvas');
  diffCanvas.width = S;
  diffCanvas.height = S;
  const diffCtx = diffCanvas.getContext('2d')!;
  const diffImg = diffCtx.createImageData(S, S);
  const diffData = diffImg.data;

  const normCanvas = document.createElement('canvas');
  normCanvas.width = S;
  normCanvas.height = S;
  const normCtx = normCanvas.getContext('2d')!;
  const normImg = normCtx.createImageData(S, S);
  const normData = normImg.data;

  const strength = 2.4;
  for (let y = 0; y < S; y++) {
    const ym = (y + S - 1) & (S - 1);
    const yp = (y + 1) & (S - 1);
    for (let x = 0; x < S; x++) {
      const xm = (x + S - 1) & (S - 1);
      const xp = (x + 1) & (S - 1);
      const h = height[y * S + x];
      const o = (y * S + x) * 4;

      const lum = Math.floor(190 + h * 52);
      diffData[o] = lum;
      diffData[o + 1] = Math.min(255, lum + 2);
      diffData[o + 2] = Math.min(255, lum + 4);
      diffData[o + 3] = 255;

      const dx = (height[y * S + xp] - height[y * S + xm]) * strength;
      const dy = (height[yp * S + x] - height[ym * S + x]) * strength;
      const invLen = 1 / Math.hypot(dx, dy, 1.0);
      normData[o] = Math.floor((-dx * invLen * 0.5 + 0.5) * 255);
      normData[o + 1] = Math.floor((-dy * invLen * 0.5 + 0.5) * 255);
      normData[o + 2] = Math.floor((invLen * 0.5 + 0.5) * 255);
      normData[o + 3] = 255;
    }
  }
  diffCtx.putImageData(diffImg, 0, 0);
  normCtx.putImageData(normImg, 0, 0);

  const map = new THREE.CanvasTexture(diffCanvas);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(2, 2);
  map.colorSpace = THREE.SRGBColorSpace;

  const normalMap = new THREE.CanvasTexture(normCanvas);
  normalMap.wrapS = THREE.RepeatWrapping;
  normalMap.wrapT = THREE.RepeatWrapping;
  normalMap.repeat.set(2, 2);
  normalMap.colorSpace = THREE.NoColorSpace;

  return { map, normalMap };
}

function basenameOf(url: string): string {
  const idx = url.lastIndexOf('/');
  return idx >= 0 ? url.slice(idx + 1) : url;
}

function normalizeActionKey(raw: string): ActorActionName {
  const lower = raw.toLowerCase();
  if (lower === 'idle' || lower === 'human_idle' || lower === 'zombie_idle' || lower === 'mutant_idle') return 'idle';
  if (lower === 'walk' || lower === 'human_walk' || lower === 'zombie_walk') return 'walk';
  if (lower === 'sprint' || lower === 'zombie_sprint') return 'sprint';
  if (lower === 'run' || lower === 'human_run' || lower === 'zombie_run' || lower === 'mutant_run') return 'run';
  if (lower === 'crouch' || lower === 'crouchwalk' || lower === 'human_crouchwalk') return 'crouch';
  if (lower === 'crouch_idle' || lower === 'crouchidle' || lower === 'human_crouchidle') return 'crouch_idle';
  if (lower === 'reload' || lower === 'human_reload') return 'reload';
  if (lower === 'bow' || lower === 'bowdraw' || lower === 'human_bowdraw') return 'bow';
  if (lower === 'attack' || lower === 'zombie_attack' || lower === 'mutant_attack') return 'attack';
  if (lower === 'roar' || lower === 'mutant_roar') return 'roar';
  if (lower === 'death' || lower === 'human_death' || lower === 'zombie_death') return 'death';
  return 'idle';
}

export class AssetLoader {
  private gltfLoader: GLTFLoader;
  private ktx2Loader: KTX2Loader;
  private texLoader: THREE.TextureLoader;
  private cdnPrefix: string;

  private gltfCache = new Map<string, GLTF>();
  private gltfPending = new Map<string, Promise<GLTF>>();
  private gltfUrlByObj = new WeakMap<GLTF, string>();
  private sharedAnimClips = new Map<string, THREE.AnimationClip>();
  private sharedAnimPromise: Promise<Map<string, THREE.AnimationClip>> | null = null;
  private adaptedClipCache = new Map<string, THREE.AnimationClip>();

  private readonly isMobile: boolean;
  private pbrCache = new Map<string, PBRTextureSet>();
  private basePbrTexCache = new Map<string, THREE.Texture>();
  private basePbrPendingClones = new Map<string, THREE.Texture[]>();
  private weaponGeomCache = new Map<WorldWeaponModelId, THREE.BufferGeometry>();
  private tacticalTexCache = new Map<string, THREE.CanvasTexture>();

  // Shared per-archetype materials & geometries (slashes draw calls & material state switches!)
  private archetypeMatCache = new Map<string, THREE.MeshStandardMaterial>();
  private hitFlashMatCache = new Map<string, THREE.MeshStandardMaterial>();
  private visorMatCache = new Map<string, THREE.MeshStandardMaterial>();
  private attachmentGeomCache = new Map<string, THREE.BufferGeometry>();
  private attachmentMatCache = new Map<string, THREE.MeshStandardMaterial>();

  private weaponSurfaceTex: THREE.CanvasTexture;
  private weaponNormalTex: THREE.CanvasTexture;
  private sharedWeaponMat: THREE.MeshStandardMaterial;
  private sharedLaserGeom: THREE.CylinderGeometry;
  private sharedLaserMat: THREE.MeshBasicMaterial;
  private disposed = false;

  constructor(renderer: WebGPURenderer | THREE.WebGLRenderer) {
    this.isMobile = detectMobileDevice();
    this.cdnPrefix = (import.meta.env.VITE_ASSET_CDN_URL as string | undefined)?.replace(/\/$/, '') ?? '';

    this.texLoader = new THREE.TextureLoader();
    this.gltfLoader = new GLTFLoader();
    this.ktx2Loader = new KTX2Loader();
    try {
      this.ktx2Loader.detectSupport(renderer as unknown as THREE.WebGLRenderer);
    } catch {
      // Safe fallback
    }
    this.gltfLoader.setKTX2Loader(this.ktx2Loader);

    const weaponMaps = createWeaponSurfaceTextures();
    this.weaponSurfaceTex = weaponMaps.map;
    this.weaponNormalTex = weaponMaps.normalMap;
    this.sharedWeaponMat = new THREE.MeshStandardMaterial({
      map: this.weaponSurfaceTex,
      normalMap: this.weaponNormalTex,
      normalScale: new THREE.Vector2(0.38, 0.38),
      color: 0xffffff,
      vertexColors: true,
      roughness: 0.52,
      metalness: 0.48
    });
    this.sharedWeaponMat.userData.sharedMaterial = true;

    // Sleek 1-DC additive cylinder sniper beam (unit length along +Z [0..1] so scale.z = distance!)
    this.sharedLaserGeom = new THREE.CylinderGeometry(0.008, 0.008, 1, 5, 1, true);
    this.sharedLaserGeom.rotateX(Math.PI / 2);
    this.sharedLaserGeom.translate(0, 0, 0.5);
    this.sharedLaserGeom.userData.sharedGeometry = true;

    this.sharedLaserMat = new THREE.MeshBasicMaterial({
      color: 0xff2828,
      transparent: true,
      opacity: 0.54,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide
    });
    this.sharedLaserMat.userData.sharedMaterial = true;
  }

  /**
   * Loads and caches the 18-clip shared in-place Mixamo animation pack once for all 12 character rigs.
   */
  public loadSharedAnimations(): Promise<Map<string, THREE.AnimationClip>> {
    if (this.sharedAnimPromise) return this.sharedAnimPromise;
    this.sharedAnimPromise = (async () => {
      try {
        const gltf = await this.gltfLoader.loadAsync(this.resolveUrl(SHARED_ANIM_PACK_URL));
        this.gltfCache.set(SHARED_ANIM_PACK_URL, gltf);
        this.gltfUrlByObj.set(gltf, SHARED_ANIM_PACK_URL);
        for (const clip of gltf.animations) {
          this.sharedAnimClips.set(clip.name, clip);
        }
      } catch (err) {
        console.warn('[AssetLoader] Failed to load shared Mixamo animation pack:', err);
      }
      return this.sharedAnimClips;
    })();
    return this.sharedAnimPromise;
  }

  /**
   * Adapts a shared Mixamo AnimationClip ONCE per (modelFile, clipName):
   * 1. Filters out bone tracks missing from the target skeleton (zero Three.js PropertyBinding warnings on 37-joint Mutant!).
   * 2. Scales Hips vertical translation proportionally to `restHipsY / CLIP_REF_HIPS_Y` so every character (1.36m Eve -> 2.13m Maw)
   *    keeps its feet planted cleanly on y = 0 during idle, locomotion, attacks, AND full-ground death collapse!
   */
  private getOrAdaptSharedClip(
    modelKey: string,
    clipName: string,
    restHipsY: number,
    boneNames: Set<string>,
    variantKey?: string
  ): THREE.AnimationClip | null {
    const cacheKey = variantKey ? `${modelKey}::${clipName}::${variantKey}` : `${modelKey}::${clipName}`;
    const cached = this.adaptedClipCache.get(cacheKey);
    if (cached) return cached;

    const src = this.sharedAnimClips.get(clipName);
    if (!src) return null;

    const cloned = src.clone();
    const ratio = THREE.MathUtils.clamp(restHipsY / CLIP_REF_HIPS_Y, 0.55, 1.45);
    const kept: THREE.KeyframeTrack[] = [];

    for (let i = 0; i < cloned.tracks.length; i++) {
      const tr = cloned.tracks[i];
      const dotIdx = tr.name.indexOf('.');
      const nodeName = dotIdx >= 0 ? tr.name.slice(0, dotIdx) : tr.name;
      if (!boneNames.has(nodeName)) continue;

      if (tr.name.endsWith('.position') && nodeName.toLowerCase().includes('hips')) {
        const vals = tr.values;
        for (let k = 1; k < vals.length; k += 3) {
          vals[k] *= ratio;
        }
      }
      kept.push(tr);
    }

    cloned.tracks = kept;
    this.adaptedClipCache.set(cacheKey, cloned);
    return cloned;
  }

  /**
   * Builds & caches ONCE per model a clean 0.58s grounded feral two-handed claw lunge clip
   * replacing the broken Mixamo karate high-kick `Mutant_Attack`/`Zombie_Attack` clip!
   * Keeps BOTH feet 100% planted from `Zombie_Idle`/`Mutant_Idle` while animating a ferocious
   * windup (0.14s) -> double-claw forward-inward strike apex (0.24s) -> follow-through (0.38s) -> recovery (0.58s).
   */
  private getOrBuildGroundedZombieClawClip(
    modelKey: string,
    baseIdleClipName: string,
    restHipsY: number,
    boneNames: Set<string>,
    root: THREE.Object3D,
    cloned: THREE.Object3D
  ): THREE.AnimationClip | null {
    const cacheKey = `${modelKey}::GroundedZombieClaw::${baseIdleClipName}`;
    const cached = this.adaptedClipCache.get(cacheKey);
    if (cached) return cached;

    const baseIdle = this.getOrAdaptSharedClip(modelKey, baseIdleClipName, restHipsY, boneNames);
    if (!baseIdle) return null;

    const duration = 0.58;
    const boneByName = new Map<string, THREE.Bone>();
    const savedQuats = new Map<THREE.Bone, THREE.Quaternion>();
    const savedPos = new Map<THREE.Bone, THREE.Vector3>();
    cloned.traverse((obj) => {
      if ((obj as THREE.Bone).isBone) {
        const b = obj as THREE.Bone;
        boneByName.set(b.name, b);
        savedQuats.set(b, b.quaternion.clone());
        savedPos.set(b, b.position.clone());
      }
    });

    const findBoneBySuffix = (suffix: string): THREE.Bone | null => {
      for (const [name, b] of boneByName) {
        if (name.endsWith(suffix)) return b;
      }
      return null;
    };

    const applyBasePoseFrame0 = () => {
      for (let i = 0; i < baseIdle.tracks.length; i++) {
        const tr = baseIdle.tracks[i];
        const dotIdx = tr.name.indexOf('.');
        const nodeName = dotIdx >= 0 ? tr.name.slice(0, dotIdx) : tr.name;
        const prop = dotIdx >= 0 ? tr.name.slice(dotIdx + 1) : '';
        const b = boneByName.get(nodeName);
        if (!b) continue;
        if (prop === 'quaternion' && tr.values.length >= 4) {
          b.quaternion.set(tr.values[0], tr.values[1], tr.values[2], tr.values[3]);
        } else if (prop === 'position' && tr.values.length >= 3) {
          b.position.set(tr.values[0], tr.values[1], tr.values[2]);
        }
      }
    };

    const sp1 = findBoneBySuffix('Spine1');
    const sp2 = findBoneBySuffix('Spine2');
    const hd = findBoneBySuffix('Head');
    const lArm = findBoneBySuffix('LeftArm');
    const lFore = findBoneBySuffix('LeftForeArm');
    const rArm = findBoneBySuffix('RightArm');
    const rFore = findBoneBySuffix('RightForeArm');

    const animatedBones = [sp1, sp2, hd, lArm, lFore, rArm, rFore].filter(
      (b): b is THREE.Bone => b !== null
    );
    const animatedNames = new Set(animatedBones.map((b) => b.name));

    // Verified FK keyframes: [t, spPitch, spYaw, hdPitch, lP, lY, lR, lElbow, rP, rY, rR, rElbow]
    const keyframes: ReadonlyArray<readonly number[]> = [
      [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      [0.14, -0.32, -0.18, -0.25, -1.75, 0.32, 0.55, -0.35, -1.85, -0.32, -0.55, -0.35],
      [0.24, 0.48, 0.22, 0.14, -1.22, -0.55, -0.25, -0.55, -1.15, 0.55, 0.25, -0.55],
      [0.38, 0.28, 0.1, 0.08, -0.55, -0.25, -0.1, -0.2, -0.55, 0.25, 0.1, -0.2],
      [0.58, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ];

    const times = new Float32Array(keyframes.length);
    const quatBuffers = new Map<string, Float32Array>();
    for (const b of animatedBones) {
      quatBuffers.set(b.name, new Float32Array(keyframes.length * 4));
    }

    for (let k = 0; k < keyframes.length; k++) {
      const [t, spP, spY, hdP, lP, lY, lR, lE, rP, rY, rR, rE] = keyframes[k];
      times[k] = t;
      applyBasePoseFrame0();
      applyActorSpaceBoneRot(root, sp1, spP * 0.45, spY * 0.4, 0);
      applyActorSpaceBoneRot(root, sp2, spP * 0.55, spY * 0.6, 0);
      applyActorSpaceBoneRot(root, hd, hdP, -spY * 0.4, 0);
      applyActorSpaceBoneRot(root, lArm, lP, lY, lR);
      applyActorSpaceBoneRot(root, lFore, lE, 0, 0);
      applyActorSpaceBoneRot(root, rArm, rP, rY, rR);
      applyActorSpaceBoneRot(root, rFore, rE, 0, 0);
      for (const b of animatedBones) {
        const buf = quatBuffers.get(b.name)!;
        buf[k * 4] = b.quaternion.x;
        buf[k * 4 + 1] = b.quaternion.y;
        buf[k * 4 + 2] = b.quaternion.z;
        buf[k * 4 + 3] = b.quaternion.w;
      }
    }

    // Restore rest skeleton transforms cleanly
    for (const [b, q] of savedQuats) {
      b.quaternion.copy(q);
      const p = savedPos.get(b);
      if (p) b.position.copy(p);
    }

    const tracks: THREE.KeyframeTrack[] = [];
    for (let i = 0; i < baseIdle.tracks.length; i++) {
      const tr = baseIdle.tracks[i];
      const dotIdx = tr.name.indexOf('.');
      const nodeName = dotIdx >= 0 ? tr.name.slice(0, dotIdx) : tr.name;
      const prop = dotIdx >= 0 ? tr.name.slice(dotIdx + 1) : '';
      if (prop === 'quaternion' && animatedNames.has(nodeName)) continue;
      // Hold grounded base frame 0 across 0..0.58s so feet stay 100% locked flat on y = 0!
      const stride = tr.getValueSize();
      const dup = new Float32Array(stride * 2);
      for (let c = 0; c < stride; c++) {
        dup[c] = tr.values[c];
        dup[stride + c] = tr.values[c];
      }
      if (prop === 'position') {
        tracks.push(new THREE.VectorKeyframeTrack(tr.name, [0, duration], dup));
      } else if (prop === 'quaternion') {
        tracks.push(new THREE.QuaternionKeyframeTrack(tr.name, [0, duration], dup));
      }
    }
    for (const b of animatedBones) {
      tracks.push(new THREE.QuaternionKeyframeTrack(`${b.name}.quaternion`, times.slice(), quatBuffers.get(b.name)!));
    }

    const clip = new THREE.AnimationClip(`GroundedZombieClaw_${baseIdleClipName}`, duration, tracks);
    this.adaptedClipCache.set(cacheKey, clip);
    return clip;
  }

  /**
   * Builds & caches ONCE per human model a masked two-handed crouch-walk clip:
   * lower body (`Hips`, legs, feet, toes) plays real Mixamo `Human_CrouchWalk` (boots strictly >= 0),
   * while `Spine` counter-rotates `Hips` and the upper body locks onto `Human_CrouchIdle`'s armed two-handed rifle hold!
   */
  private getOrBuildMaskedCrouchWalkClip(
    modelKey: string,
    restHipsY: number,
    boneNames: Set<string>
  ): THREE.AnimationClip | null {
    const cacheKey = `${modelKey}::MaskedCrouchWalk`;
    const cached = this.adaptedClipCache.get(cacheKey);
    if (cached) return cached;

    const cw = this.getOrAdaptSharedClip(modelKey, 'Human_CrouchWalk', restHipsY, boneNames);
    const ci = this.getOrAdaptSharedClip(modelKey, 'Human_CrouchIdle', restHipsY, boneNames);
    if (!cw || !ci) return cw ?? ci;

    const isLowerBone = (node: string): boolean =>
      node.endsWith('Hips') ||
      node.endsWith('LeftUpLeg') ||
      (node.endsWith('LeftLeg') && !node.endsWith('UpLeg')) ||
      node.endsWith('LeftFoot') ||
      node.endsWith('LeftToeBase') ||
      node.endsWith('LeftToe_End') ||
      node.endsWith('RightUpLeg') ||
      (node.endsWith('RightLeg') && !node.endsWith('UpLeg')) ||
      node.endsWith('RightFoot') ||
      node.endsWith('RightToeBase') ||
      node.endsWith('RightToe_End');

    const ciHipsTr = ci.tracks.find((t) => t.name.endsWith('Hips.quaternion'));
    const ciSpineTr = ci.tracks.find((t) => t.name.endsWith('Spine.quaternion'));
    const cwHipsRot = cw.tracks.find((t) => t.name.endsWith('Hips.quaternion'));
    if (!ciHipsTr || !ciSpineTr || !cwHipsRot) return cw;

    const spineTrackName = ciSpineTr.name;
    const qCiHips = new THREE.Quaternion(ciHipsTr.values[0], ciHipsTr.values[1], ciHipsTr.values[2], ciHipsTr.values[3]);
    const qCiSpine = new THREE.Quaternion(ciSpineTr.values[0], ciSpineTr.values[1], ciSpineTr.values[2], ciSpineTr.values[3]);
    const qCiSpineWorld = qCiHips.clone().multiply(qCiSpine);

    const spineVals = new Float32Array(cwHipsRot.values.length);
    const qH = new THREE.Quaternion();
    const qS = new THREE.Quaternion();
    for (let i = 0; i < cwHipsRot.times.length; i++) {
      qH.set(
        cwHipsRot.values[i * 4],
        cwHipsRot.values[i * 4 + 1],
        cwHipsRot.values[i * 4 + 2],
        cwHipsRot.values[i * 4 + 3]
      );
      qS.copy(qH).invert().multiply(qCiSpineWorld);
      spineVals[i * 4] = qS.x;
      spineVals[i * 4 + 1] = qS.y;
      spineVals[i * 4 + 2] = qS.z;
      spineVals[i * 4 + 3] = qS.w;
    }

    const maskedTracks: THREE.KeyframeTrack[] = [];
    for (let i = 0; i < cw.tracks.length; i++) {
      const tr = cw.tracks[i];
      const dotIdx = tr.name.indexOf('.');
      const node = dotIdx >= 0 ? tr.name.slice(0, dotIdx) : tr.name;
      if (isLowerBone(node)) {
        maskedTracks.push(tr.clone());
      }
    }
    maskedTracks.push(new THREE.QuaternionKeyframeTrack(spineTrackName, cwHipsRot.times.slice(), spineVals));
    for (let i = 0; i < ci.tracks.length; i++) {
      const tr = ci.tracks[i];
      const dotIdx = tr.name.indexOf('.');
      const node = dotIdx >= 0 ? tr.name.slice(0, dotIdx) : tr.name;
      if (isLowerBone(node) || tr.name === spineTrackName) continue;
      if (!tr.name.endsWith('.quaternion')) continue;
      const stride = tr.getValueSize();
      const dup = new Float32Array(stride * 2);
      for (let c = 0; c < stride; c++) {
        dup[c] = tr.values[c];
        dup[stride + c] = tr.values[c];
      }
      maskedTracks.push(new THREE.QuaternionKeyframeTrack(tr.name, [0, cw.duration], dup));
    }

    const clip = new THREE.AnimationClip('Human_MaskedCrouchWalk', cw.duration, maskedTracks);
    this.adaptedClipCache.set(cacheKey, clip);
    return clip;
  }

  /**
   * Builds & caches ONCE per human model a clean 2.20s horizontal chest tactical magazine reload clip,
   * fixing Mixamo `Human_Reload` (which pointed the rifle vertically/90 deg sideways while leaving the left hand at the hip).
   * Keeps the weapon cradled horizontally across the chest while the left hand reaches squarely to the magwell,
   * drops to the chest/belt pouch, seats a fresh mag, and taps the bolt release!
   */
  private getOrBuildTacticalChestReloadClip(
    modelKey: string,
    restHipsY: number,
    boneNames: Set<string>,
    root: THREE.Object3D,
    cloned: THREE.Object3D
  ): THREE.AnimationClip | null {
    const cacheKey = `${modelKey}::TacticalChestReload`;
    const cached = this.adaptedClipCache.get(cacheKey);
    if (cached) return cached;

    const baseIdle = this.getOrAdaptSharedClip(modelKey, 'Human_Idle', restHipsY, boneNames);
    if (!baseIdle) return null;

    const duration = 2.2;
    const boneByName = new Map<string, THREE.Bone>();
    const savedQuats = new Map<THREE.Bone, THREE.Quaternion>();
    const savedPos = new Map<THREE.Bone, THREE.Vector3>();
    cloned.traverse((obj) => {
      if ((obj as THREE.Bone).isBone) {
        const b = obj as THREE.Bone;
        boneByName.set(b.name, b);
        savedQuats.set(b, b.quaternion.clone());
        savedPos.set(b, b.position.clone());
      }
    });

    const findBoneBySuffix = (suffix: string): THREE.Bone | null => {
      for (const [name, b] of boneByName) {
        if (name.endsWith(suffix)) return b;
      }
      return null;
    };

    const applyBasePoseFrame0 = () => {
      for (let i = 0; i < baseIdle.tracks.length; i++) {
        const tr = baseIdle.tracks[i];
        const dotIdx = tr.name.indexOf('.');
        const nodeName = dotIdx >= 0 ? tr.name.slice(0, dotIdx) : tr.name;
        const prop = dotIdx >= 0 ? tr.name.slice(dotIdx + 1) : '';
        const b = boneByName.get(nodeName);
        if (!b) continue;
        if (prop === 'quaternion' && tr.values.length >= 4) {
          b.quaternion.set(tr.values[0], tr.values[1], tr.values[2], tr.values[3]);
        } else if (prop === 'position' && tr.values.length >= 3) {
          b.position.set(tr.values[0], tr.values[1], tr.values[2]);
        }
      }
    };

    const sp2 = findBoneBySuffix('Spine2');
    const hd = findBoneBySuffix('Head');
    const rArm = findBoneBySuffix('RightArm');
    const rFore = findBoneBySuffix('RightForeArm');
    const lArm = findBoneBySuffix('LeftArm');
    const lFore = findBoneBySuffix('LeftForeArm');

    const animatedBones = [sp2, hd, rArm, rFore, lArm, lFore].filter((b): b is THREE.Bone => b !== null);
    const animatedNames = new Set(animatedBones.map((b) => b.name));

    // Verified FK keyframes: [frac, sp2P, sp2Y, hdP, rArmP, rArmY, rArmR, rForeP, lArmP, lArmY, lArmR, lForeP, lForeY]
    const keyframes: ReadonlyArray<readonly number[]> = [
      [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      [0.14, 0.06, -0.06, 0.22, 0.14, 0.22, -0.18, 0.04, 0.26, 0.16, 0.06, -0.16, 0.08],
      [0.36, 0.08, -0.08, 0.26, 0.16, 0.24, -0.2, 0.04, 0.74, 0.22, 0.22, 0.36, 0.05],
      [0.54, 0.08, -0.08, 0.24, 0.16, 0.24, -0.2, 0.04, 0.82, 0.32, 0.26, 0.48, 0.08],
      [0.72, 0.06, -0.06, 0.2, 0.12, 0.22, -0.18, 0.03, 0.25, 0.16, 0.06, -0.18, 0.08],
      [0.86, 0.04, -0.04, 0.12, 0.08, 0.16, -0.12, 0.02, 0.12, 0.12, 0.04, -0.1, 0.06],
      [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ];

    const times = new Float32Array(keyframes.length);
    const quatBuffers = new Map<string, Float32Array>();
    for (const b of animatedBones) {
      quatBuffers.set(b.name, new Float32Array(keyframes.length * 4));
    }

    for (let k = 0; k < keyframes.length; k++) {
      const [frac, spP, spY, hdP, rP, rY, rR, rFP, lP, lY, lR, lFP, lFY] = keyframes[k];
      times[k] = frac * duration;
      applyBasePoseFrame0();
      applyActorSpaceBoneRot(root, sp2, spP, spY, 0);
      applyActorSpaceBoneRot(root, hd, hdP, 0, 0);
      applyActorSpaceBoneRot(root, rArm, rP, rY, rR);
      applyActorSpaceBoneRot(root, rFore, rFP, 0, 0);
      applyActorSpaceBoneRot(root, lArm, lP, lY, lR);
      applyActorSpaceBoneRot(root, lFore, lFP, lFY, 0);
      for (const b of animatedBones) {
        const buf = quatBuffers.get(b.name)!;
        buf[k * 4] = b.quaternion.x;
        buf[k * 4 + 1] = b.quaternion.y;
        buf[k * 4 + 2] = b.quaternion.z;
        buf[k * 4 + 3] = b.quaternion.w;
      }
    }

    for (const [b, q] of savedQuats) {
      b.quaternion.copy(q);
      const p = savedPos.get(b);
      if (p) b.position.copy(p);
    }

    const tracks: THREE.KeyframeTrack[] = [];
    for (let i = 0; i < baseIdle.tracks.length; i++) {
      const tr = baseIdle.tracks[i];
      const dotIdx = tr.name.indexOf('.');
      const nodeName = dotIdx >= 0 ? tr.name.slice(0, dotIdx) : tr.name;
      const prop = dotIdx >= 0 ? tr.name.slice(dotIdx + 1) : '';
      if (prop === 'quaternion' && animatedNames.has(nodeName)) continue;
      const stride = tr.getValueSize();
      const dup = new Float32Array(stride * 2);
      for (let c = 0; c < stride; c++) {
        dup[c] = tr.values[c];
        dup[stride + c] = tr.values[c];
      }
      if (prop === 'position') {
        tracks.push(new THREE.VectorKeyframeTrack(tr.name, [0, duration], dup));
      } else if (prop === 'quaternion') {
        tracks.push(new THREE.QuaternionKeyframeTrack(tr.name, [0, duration], dup));
      }
    }
    for (const b of animatedBones) {
      tracks.push(new THREE.QuaternionKeyframeTrack(`${b.name}.quaternion`, times.slice(), quatBuffers.get(b.name)!));
    }

    const clip = new THREE.AnimationClip('Human_TacticalChestReload', duration, tracks);
    this.adaptedClipCache.set(cacheKey, clip);
    return clip;
  }

  /**
   * Bakes a cached 512x512 photorealistic dark Aegis armor albedo map for Commander Vance ("The Warden")
   * directly from Vanguard's diffuse atlas — preserving all armor scratches, panel seams, and AO!
   */
  private getOrBakeTacticalAlbedoTexture(
    srcMap: THREE.Texture | null | undefined,
    palette: TacticalArmorPalette
  ): THREE.CanvasTexture | null {
    const cached = this.tacticalTexCache.get(palette.id);
    if (cached) return cached;

    const img = srcMap?.image as CanvasImageSource | undefined;
    if (!img) return null;

    const size = 512;
    const c = document.createElement('canvas');
    c.width = size;
    c.height = size;
    const ctx = c.getContext('2d');
    if (!ctx) return null;

    try {
      ctx.drawImage(img, 0, 0, size, size);
    } catch {
      return null;
    }

    const imgData = ctx.getImageData(0, 0, size, size);
    const data = imgData.data;

    const ar = (palette.armorHex >> 16) & 255;
    const ag = (palette.armorHex >> 8) & 255;
    const ab = palette.armorHex & 255;

    const ur = (palette.undersuitHex >> 16) & 255;
    const ug = (palette.undersuitHex >> 8) & 255;
    const ub = palette.undersuitHex & 255;

    const sr = (palette.accentHex >> 16) & 255;
    const sg = (palette.accentHex >> 8) & 255;
    const sb = palette.accentHex & 255;

    const boost = palette.plateBoost;

    for (let i = 0; i < data.length; i += 4) {
      const r = data[i];
      const g = data[i + 1];
      const b = data[i + 2];

      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      if (lum < 6) continue;

      const maxGB = g > b ? g : b;
      const redRatio = r > 40 ? (r - maxGB) / r : 0;
      const redW =
        THREE.MathUtils.clamp((redRatio - 0.38) / 0.22, 0, 1) *
        THREE.MathUtils.clamp((r - 36) / 30, 0, 1);

      const plateW =
        (1 - redW) *
        THREE.MathUtils.clamp((lum - 62) / 36, 0, 1) *
        THREE.MathUtils.clamp((r - b - 12) / 22, 0, 1);

      const suitW = (1 - redW) * (1 - plateW);

      let outR = 0;
      let outG = 0;
      let outB = 0;

      if (redW > 0.001) {
        const sShade = THREE.MathUtils.clamp(r / 114, 0.45, 1.35);
        outR += redW * sr * sShade;
        outG += redW * sg * sShade;
        outB += redW * sb * sShade;
      }
      if (plateW > 0.001) {
        const pShade = THREE.MathUtils.clamp((lum / 172) * boost, 0.28, 1.32);
        outR += plateW * ar * pShade;
        outG += plateW * ag * pShade;
        outB += plateW * ab * pShade;
      }
      if (suitW > 0.001) {
        const uShade = THREE.MathUtils.clamp(lum / 46, 0.18, 1.85);
        outR += suitW * (ur * uShade * 0.72 + lum * 0.28);
        outG += suitW * (ug * uShade * 0.72 + lum * 0.28);
        outB += suitW * (ub * uShade * 0.72 + lum * 0.28);
      }

      data[i] = outR > 255 ? 255 : outR < 0 ? 0 : outR | 0;
      data[i + 1] = outG > 255 ? 255 : outG < 0 ? 0 : outG | 0;
      data[i + 2] = outB > 255 ? 255 : outB < 0 ? 0 : outB | 0;
    }

    ctx.putImageData(imgData, 0, 0);

    const tex = new THREE.CanvasTexture(c);
    tex.flipY = srcMap ? srcMap.flipY : false;
    tex.wrapS = srcMap ? srcMap.wrapS : THREE.RepeatWrapping;
    tex.wrapT = srcMap ? srcMap.wrapT : THREE.RepeatWrapping;
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 4;
    tex.needsUpdate = true;
    this.tacticalTexCache.set(palette.id, tex);
    return tex;
  }

  private getOrCreateArchetypeMaterial(
    origMat: THREE.MeshStandardMaterial,
    key: string,
    configure: (mat: THREE.MeshStandardMaterial) => void
  ): THREE.MeshStandardMaterial {
    let mat = this.archetypeMatCache.get(key);
    if (!mat) {
      mat = origMat.clone();
      configure(mat);
      mat.userData.sharedMaterial = true;
      this.archetypeMatCache.set(key, mat);
    }
    return mat;
  }

  private getOrCreateVisorMaterial(
    origMat: THREE.MeshStandardMaterial | null,
    colorHex: number,
    emissiveIntensity: number
  ): THREE.MeshStandardMaterial {
    const key = `visor_${colorHex.toString(16)}_${emissiveIntensity.toFixed(2)}`;
    let mat = this.visorMatCache.get(key);
    if (!mat) {
      mat = origMat ? origMat.clone() : new THREE.MeshStandardMaterial();
      mat.map = null;
      mat.metalnessMap = null;
      mat.roughnessMap = null;
      mat.normalMap = null;
      mat.color.setHex(colorHex);
      mat.emissive.setHex(colorHex);
      mat.emissiveIntensity = emissiveIntensity;
      mat.roughness = 0.2;
      mat.metalness = 0.72;
      mat.userData.sharedMaterial = true;
      this.visorMatCache.set(key, mat);
    }
    return mat;
  }

  private getOrCreateHitFlashMaterial(
    baseMat: THREE.MeshStandardMaterial,
    baseKey: string,
    variant: HitFlashVariant
  ): THREE.MeshStandardMaterial {
    const flashKey = `${baseKey}__flash_${variant}`;
    let mat = this.hitFlashMatCache.get(flashKey);
    if (!mat) {
      mat = baseMat.clone();
      // Preserve baseMat.emissiveMap so Three.js reuses the ALREADY-COMPILED skinned PBR shader program
      // instead of triggering a 150-400ms mid-combat GLSL permutation recompile on the first shot!
      const flashHex = variant === 'acid' ? 0x3b7a14 : variant === 'spark' ? 0x8a5e18 : 0x7a1212;
      mat.emissive.setHex(flashHex);
      mat.emissiveIntensity = 0.72;
      mat.userData.sharedMaterial = true;
      this.hitFlashMatCache.set(flashKey, mat);
    }
    return mat;
  }

  private getOrCreateAttachmentMaterial(
    key: string,
    params: THREE.MeshStandardMaterialParameters
  ): THREE.MeshStandardMaterial {
    let mat = this.attachmentMatCache.get(key);
    if (!mat) {
      mat = new THREE.MeshStandardMaterial(params);
      mat.userData.sharedMaterial = true;
      this.attachmentMatCache.set(key, mat);
    }
    return mat;
  }

  private getOrCreateAttachmentGeometry(
    key: string,
    builder: () => THREE.BufferGeometry
  ): THREE.BufferGeometry {
    let geom = this.attachmentGeomCache.get(key);
    if (!geom) {
      geom = builder();
      geom.userData.sharedGeometry = true;
      this.attachmentGeomCache.set(key, geom);
    }
    return geom;
  }

  /**
   * Zero-allocation per-actor hit-flash material swap.
   * Swaps visible body meshes onto a cached per-archetype emissive flash material for ~0.08s,
   * then restores the shared steady-state archetype material without affecting other actors!
   */
  public setActorHitFlash(
    actor: RiggedActorInstance,
    active: boolean,
    variant: HitFlashVariant = 'crimson'
  ): void {
    const targetState: HitFlashVariant | null = active ? variant : null;
    if (actor.hitFlashActive === targetState) return;
    actor.hitFlashActive = targetState;

    for (let i = 0; i < actor.meshes.length; i++) {
      const sm = actor.meshes[i];
      if (!sm.visible) continue;
      const baseMat = actor.baseMaterials[i];
      if (!baseMat) continue;
      if (!targetState) {
        sm.material = baseMat;
      } else if ((baseMat as THREE.MeshStandardMaterial).isMeshStandardMaterial) {
        const key = actor.materialKeys[i] ?? `mat_${i}`;
        sm.material = this.getOrCreateHitFlashMaterial(
          baseMat as THREE.MeshStandardMaterial,
          key,
          targetState
        );
      }
    }
  }

  /**
   * Pulses Commander Vance's ("The Warden") recessed thermal vent core slats incandescent molten orange
   * during his 2.6s overheating weakspot window.
   */
  public setWardenVentOverheat(actor: RiggedActorInstance, overheating: boolean): void {
    const targetMesh = actor.ventCoreMesh ?? actor.ventMesh;
    if (!targetMesh) return;
    const mat = targetMesh.material as THREE.MeshStandardMaterial;
    if (!mat || !mat.emissive) return;
    if (overheating) {
      mat.color.setHex(0xff7722);
      mat.emissive.setHex(0xff3b00);
      mat.emissiveIntensity = 3.2;
    } else {
      mat.color.setHex(0x4a2216);
      mat.emissive.setHex(0x8a1e08);
      mat.emissiveIntensity = 0.65;
    }
  }

  public async initMeshopt(): Promise<void> {
    try {
      const mod = await import('three/examples/jsm/libs/meshopt_decoder.module.js');
      if (mod?.MeshoptDecoder) {
        await mod.MeshoptDecoder.ready;
        this.gltfLoader.setMeshoptDecoder(mod.MeshoptDecoder);
      }
    } catch {
      // Non-meshopt GLBs load cleanly
    }
  }

  public resolveUrl(relativePath: string): string {
    const clean = relativePath.replace(/^\//, '');
    if (this.cdnPrefix) {
      return `${this.cdnPrefix}/${clean}`;
    }
    return `./${clean}`;
  }

  public async loadGLTF(relativePath: string): Promise<GLTF> {
    const cached = this.gltfCache.get(relativePath);
    if (cached) {
      if (relativePath.includes('assets/models/') && !relativePath.endsWith('mixamo_anims_shared.glb')) {
        await this.loadSharedAnimations();
      }
      return cached;
    }

    let pending = this.gltfPending.get(relativePath);
    if (!pending) {
      const isCharacterModel =
        relativePath.includes('assets/models/') && !relativePath.endsWith('mixamo_anims_shared.glb');
      pending = (async () => {
        const animPromise = isCharacterModel ? this.loadSharedAnimations() : Promise.resolve(this.sharedAnimClips);
        const [gltf] = await Promise.all([this.gltfLoader.loadAsync(this.resolveUrl(relativePath)), animPromise]);
        if (isCharacterModel) {
          mergeSameMaterialSkinnedMeshes(gltf.scene);
        }
        this.gltfCache.set(relativePath, gltf);
        this.gltfUrlByObj.set(gltf, relativePath);
        this.gltfPending.delete(relativePath);
        return gltf;
      })();
      this.gltfPending.set(relativePath, pending);
    }
    return pending;
  }

  public loadPBRSet(name: string, repeatX = 1, repeatY = 1): PBRTextureSet {
    const key = `${name}_${repeatX}_${repeatY}`;
    const existing = this.pbrCache.get(key);
    if (existing) return existing;

    const isMobile = this.isMobile;
    const targetAniso = isMobile ? 2 : 4;

    const configure = (url: string, isSRGB: boolean): THREE.Texture => {
      const resolvedUrl = this.resolveUrl(url);
      let baseTex = this.basePbrTexCache.get(resolvedUrl);
      if (!baseTex) {
        const pendingClones: THREE.Texture[] = [];
        this.basePbrPendingClones.set(resolvedUrl, pendingClones);
        baseTex = this.texLoader.load(resolvedUrl, (loaded) => {
          const clones = this.basePbrPendingClones.get(resolvedUrl);
          if (clones) {
            this.basePbrPendingClones.delete(resolvedUrl);
            const ver = Math.max(1, loaded.version);
            for (let i = 0; i < clones.length; i++) {
              clones[i].version = ver;
            }
          }
        });
        baseTex.wrapS = THREE.RepeatWrapping;
        baseTex.wrapT = THREE.RepeatWrapping;
        baseTex.anisotropy = targetAniso;
        baseTex.colorSpace = isSRGB ? THREE.SRGBColorSpace : THREE.NoColorSpace;
        if (isMobile) {
          baseTex.minFilter = THREE.LinearMipmapNearestFilter;
        }
        this.basePbrTexCache.set(resolvedUrl, baseTex);
      }

      const tex = baseTex.clone();
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.RepeatWrapping;
      tex.repeat.set(repeatX, repeatY);
      tex.anisotropy = targetAniso;
      tex.colorSpace = isSRGB ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      if (isMobile) {
        tex.minFilter = THREE.LinearMipmapNearestFilter;
      }
      if (baseTex.image) {
        tex.version = Math.max(1, baseTex.version);
      } else {
        const pending = this.basePbrPendingClones.get(resolvedUrl);
        if (pending) {
          pending.push(tex);
        }
      }
      return tex;
    };

    const set: PBRTextureSet = {
      diff: configure(`assets/textures/${name}_diff.jpg`, true),
      nor: configure(`assets/textures/${name}_nor.jpg`, false),
      arm: configure(`assets/textures/${name}_arm.jpg`, false)
    };
    this.pbrCache.set(key, set);
    return set;
  }

  /**
   * Clones a unified meter-scale (+Z forward) Mixamo GLB via SkeletonUtils.clone(),
   * shares cached per-archetype PBR materials (0 material clones per spawn!),
   * binds all 18 real in-place mocap clips from `mixamo_anims_shared.glb` with proportional Hips grounding,
   * and exposes `playAction(name, fadeSec, loopOnce)` + 1:1 meter-scale `weaponSocket`.
   */
  public instantiateRiggedActor(
    gltf: GLTF,
    options: {
      tint?: number;
      emissive?: number;
      emissiveIntensity?: number;
      scale?: number;
      scaleVec?: [number, number, number];
      roughness?: number;
      metalness?: number;
      castShadow?: boolean;
      isZombie?: boolean;
      archetype?: ActorArchetype;
      zombieVariant?: 'default' | 'spitter' | 'bloodied' | 'shadow';
      visorColor?: number;
      visorEmissiveIntensity?: number;
      shareMaterials?: boolean;
      preserveOriginalTextures?: boolean;
      stripTinySubmeshes?: boolean;
      modelUrl?: string;
    }
  ): RiggedActorInstance {
    const modelUrl = options.modelUrl ?? this.gltfUrlByObj.get(gltf) ?? 'unknown.glb';
    const modelFile = basenameOf(modelUrl);
    const groundOffsetY = MODEL_GROUND_OFFSETS[modelFile] ?? 0.0;
    const archetype: ActorArchetype =
      options.archetype ??
      (options.isZombie
        ? modelFile === 'zombie_brute.glb' || modelFile === 'boss_specimen0.glb'
          ? 'mutant'
          : 'zombie'
        : 'human');

    const root = new THREE.Group();
    // Unified Leeoo Mixamo rigs natively face +Z (matching Math.atan2(dx, dz) world-forward!)
    root.userData.forwardSign = 1;

    const cloned = SkeletonUtils.clone(gltf.scene);
    const baseScale = options.scale ?? 1.0;
    if (options.scaleVec) {
      cloned.scale.set(options.scaleVec[0], options.scaleVec[1], options.scaleVec[2]);
      cloned.position.y = groundOffsetY * options.scaleVec[1];
    } else {
      cloned.scale.setScalar(baseScale);
      cloned.position.y = groundOffsetY * baseScale;
    }
    root.add(cloned);

    // Pre-sum total triangle count so spawned non-boss enemies can strip tiny (<12%) cosmetic submeshes (e.g. eye/drool scraps -> -1 DC!)
    let totalActorTris = 0;
    if (options.stripTinySubmeshes) {
      cloned.traverse((obj) => {
        if ((obj as THREE.SkinnedMesh).isSkinnedMesh) {
          const sm = obj as THREE.SkinnedMesh;
          const idx = sm.geometry?.index;
          const pos = sm.geometry?.getAttribute('position');
          totalActorTris += idx ? idx.count / 3 : pos ? pos.count / 3 : 0;
        }
      });
    }

    const shareMaterials = options.shareMaterials ?? true;
    const preserveOrig = options.preserveOriginalTextures ?? !options.isZombie;
    const meshes: THREE.SkinnedMesh[] = [];
    const materials: THREE.Material[] = [];
    const baseMaterials: THREE.Material[] = [];
    const materialKeys: string[] = [];
    const boneNames = new Set<string>();

    let hipsBone: THREE.Bone | null = null;
    let rightHandBone: THREE.Bone | null = null;
    let leftHandBone: THREE.Bone | null = null;
    let headBone: THREE.Bone | null = null;
    let spineRootBone: THREE.Bone | null = null;
    let spineBone: THREE.Bone | null = null;
    let spine2Bone: THREE.Bone | null = null;
    let leftShoulderBone: THREE.Bone | null = null;
    let leftArmBone: THREE.Bone | null = null;
    let leftForeArmBone: THREE.Bone | null = null;
    let rightShoulderBone: THREE.Bone | null = null;
    let rightArmBone: THREE.Bone | null = null;
    let rightForeArmBone: THREE.Bone | null = null;
    let leftUpLegBone: THREE.Bone | null = null;
    let leftLegBone: THREE.Bone | null = null;
    let leftFootBone: THREE.Bone | null = null;
    let rightUpLegBone: THREE.Bone | null = null;
    let rightLegBone: THREE.Bone | null = null;
    let rightFootBone: THREE.Bone | null = null;
    let sourceDiffuseMap: THREE.Texture | null = null;

    const tintHex = options.tint ?? 0xffffff;
    const emHex = options.emissive ?? 0x000000;
    const emInt = options.emissive !== undefined ? (options.emissiveIntensity ?? 0.0) : 0.0;

    cloned.traverse((obj) => {
      if ((obj as THREE.Bone).isBone) {
        const bone = obj as THREE.Bone;
        const bn = bone.name;
        boneNames.add(bn);
        if (bn.endsWith('Hips') && !hipsBone) hipsBone = bone;
        if (bn.endsWith('RightHand') && !rightHandBone) rightHandBone = bone;
        if (bn.endsWith('LeftHand') && !leftHandBone) leftHandBone = bone;
        if (bn.endsWith('Head') && !headBone) headBone = bone;
        if (bn.endsWith('Spine') && !spineRootBone) spineRootBone = bone;
        if (bn.endsWith('Spine1') && !spineBone) spineBone = bone;
        if (bn.endsWith('Spine2') && !spine2Bone) spine2Bone = bone;
        if (bn.endsWith('LeftShoulder') && !leftShoulderBone) leftShoulderBone = bone;
        if (bn.endsWith('LeftArm') && !leftArmBone) leftArmBone = bone;
        if (bn.endsWith('LeftForeArm') && !leftForeArmBone) leftForeArmBone = bone;
        if (bn.endsWith('RightShoulder') && !rightShoulderBone) rightShoulderBone = bone;
        if (bn.endsWith('RightArm') && !rightArmBone) rightArmBone = bone;
        if (bn.endsWith('RightForeArm') && !rightForeArmBone) rightForeArmBone = bone;
        if (bn.endsWith('LeftUpLeg') && !leftUpLegBone) leftUpLegBone = bone;
        if (bn.endsWith('LeftLeg') && !bn.endsWith('UpLeg') && !leftLegBone) leftLegBone = bone;
        if (bn.endsWith('LeftFoot') && !leftFootBone) leftFootBone = bone;
        if (bn.endsWith('RightUpLeg') && !rightUpLegBone) rightUpLegBone = bone;
        if (bn.endsWith('RightLeg') && !bn.endsWith('UpLeg') && !rightLegBone) rightLegBone = bone;
        if (bn.endsWith('RightFoot') && !rightFootBone) rightFootBone = bone;
      }

      if ((obj as THREE.SkinnedMesh).isSkinnedMesh) {
        const sm = obj as THREE.SkinnedMesh;
        const smLower = sm.name.toLowerCase();
        const isVisorSubmesh = smLower.includes('visor');

        // Mark template geometry shared so disposeObjectHierarchy never destroys the cached GLTF geometry
        if (sm.geometry) {
          sm.geometry.userData.sharedGeometry = true;
        }

        const origMat = sm.material as THREE.MeshStandardMaterial;
        const idx = sm.geometry?.index;
        const pos = sm.geometry?.getAttribute('position');
        const smTris = idx ? idx.count / 3 : pos ? pos.count / 3 : 0;

        // Cull zero-opacity helper layers (Yaku 'yifu') and tiny (<12%) cosmetic enemy scraps (Parasite 76-tri BLEND layer -> -1 DC!)
        const isZeroOpacityHelper = Boolean(origMat && origMat.transparent && origMat.opacity < 0.02);
        const isTinyCosmeticEnemyMesh =
          Boolean(options.stripTinySubmeshes) &&
          totalActorTris > 0 &&
          smTris < totalActorTris * 0.12 &&
          !isVisorSubmesh &&
          !smLower.includes('head') &&
          !smLower.includes('body');

        if (isZeroOpacityHelper || isTinyCosmeticEnemyMesh) {
          sm.visible = false;
          sm.castShadow = false;
          sm.receiveShadow = false;
          meshes.push(sm);
          baseMaterials.push(origMat);
          materialKeys.push(`${modelFile}_hidden`);
          return;
        }

        if (!isVisorSubmesh && origMat?.map && !sourceDiffuseMap) {
          sourceDiffuseMap = origMat.map;
        }

        sm.castShadow = !this.isMobile && (options.castShadow ?? false) && !isVisorSubmesh;
        sm.receiveShadow = !isVisorSubmesh;
        sm.frustumCulled = false;
        meshes.push(sm);

        let assignedMat: THREE.MeshStandardMaterial;
        let matKey: string;

        if (isVisorSubmesh && !options.isZombie && options.visorColor !== undefined) {
          matKey = `visor_${options.visorColor.toString(16)}_${(options.visorEmissiveIntensity ?? 1.8).toFixed(2)}`;
          assignedMat = this.getOrCreateVisorMaterial(
            origMat,
            options.visorColor,
            options.visorEmissiveIntensity ?? 1.8
          );
        } else if (options.isZombie) {
          // Preserve each zombie GLB's genuine high-res PBR diffuse & normal maps, while clamping shiny Mixamo specular
          // so dark-skinned Maw/Yaku/Warzombie look gritty matte horror instead of wet plastic!
          matKey = `z_${modelFile}_${origMat?.name ?? sm.name}_${tintHex.toString(16)}`;
          const configureZombie = (m: THREE.MeshStandardMaterial) => {
            m.color.setHex(tintHex);
            if (!m.roughnessMap) {
              m.roughness = Math.max(m.roughness ?? 0.85, 0.86);
              m.metalness = Math.min(m.metalness ?? 0.04, 0.06);
            } else {
              m.roughness = Math.max(m.roughness, 0.78);
              m.metalness = Math.min(m.metalness, 0.12);
            }
            m.emissive.setHex(emHex);
            m.emissiveIntensity = emInt;
          };
          assignedMat = shareMaterials
            ? this.getOrCreateArchetypeMaterial(origMat, matKey, configureZombie)
            : (() => {
                const c = origMat.clone();
                configureZombie(c);
                return c;
              })();
        } else {
          // Human rigs (Playable Survivors preserve natural PBR textures at 0xffffff; Purge Corps receive dark Aegis tint)
          const effTint = preserveOrig ? 0xffffff : tintHex;
          matKey = `h_${modelFile}_${origMat?.name ?? sm.name}_${effTint.toString(16)}_${emHex.toString(16)}`;
          const configureHuman = (m: THREE.MeshStandardMaterial) => {
            m.color.setHex(effTint);
            if (!m.roughnessMap) {
              m.roughness = Math.max(m.roughness ?? 0.75, 0.72);
              m.metalness = Math.min(m.metalness ?? 0.1, 0.18);
            }
            m.emissive.setHex(emHex);
            m.emissiveIntensity = emInt;
          };
          assignedMat = shareMaterials
            ? this.getOrCreateArchetypeMaterial(origMat, matKey, configureHuman)
            : (() => {
                const c = origMat.clone();
                configureHuman(c);
                return c;
              })();
        }

        sm.material = assignedMat;
        baseMaterials.push(assignedMat);
        materialKeys.push(matKey);
        if (!shareMaterials) {
          materials.push(assignedMat);
        }
      }
    });

    // True 1:1 world-meter weapon socket on RightHand (inverse-scaled by 1/baseScale so Elena 1.24x / Jax 1.07x stay 1:1!)
    let weaponSocket: THREE.Group | null = null;
    if (rightHandBone && !options.isZombie) {
      const invScale = 1 / Math.max(0.1, baseScale);
      weaponSocket = new THREE.Group();
      weaponSocket.name = 'weaponSocket';
      weaponSocket.scale.set(invScale, invScale, invScale);
      weaponSocket.position.copy(FIREARM_SOCKET_POS).multiplyScalar(invScale);
      weaponSocket.rotation.copy(FIREARM_SOCKET_ROT);
      (rightHandBone as THREE.Bone).add(weaponSocket);
    }

    // Bind real in-place mocap clips from `mixamo_anims_shared.glb`
    const mixer = new THREE.AnimationMixer(cloned);
    const actions: Record<string, THREE.AnimationAction> = {};
    const restHipsY = hipsBone ? (hipsBone as THREE.Bone).position.y : 0.96;

    const clipPairs: Array<[ActorActionName, string, number?]> =
      archetype === 'human'
        ? [
            ['idle', 'Human_Idle', 1.0],
            ['walk', 'Human_Walk', 1.28],
            ['run', 'Human_Run', 1.22],
            ['crouch', 'Human_CrouchWalk', 1.15],
            ['crouch_idle', 'Human_CrouchIdle', 1.0],
            ['reload', 'Human_Reload', 1.0],
            ['bow', 'Human_BowDraw', 1.25],
            ['death', 'Human_Death', 1.65]
          ]
        : archetype === 'mutant'
        ? [
            ['idle', 'Mutant_Idle', 1.0],
            ['walk', 'Zombie_Walk', 1.12],
            ['run', 'Mutant_Run', 1.28],
            ['sprint', 'Mutant_Run', 1.32],
            ['attack', 'GroundedMutantClaw', 1.0],
            ['roar', 'Mutant_Roar', 1.75],
            ['death', 'Zombie_Death', 1.65]
          ]
        : [
            ['idle', 'Zombie_Idle', 1.0],
            ['walk', 'Zombie_Walk', 1.22],
            ['run', 'Zombie_Run', 1.38],
            ['sprint', 'Zombie_Sprint', 1.18],
            ['attack', 'GroundedZombieClaw', 1.0],
            ['roar', 'Mutant_Roar', 1.85],
            ['death', 'Zombie_Death', 1.65]
          ];

    const usedClipNames = new Set<string>();
    for (const [key, clipName, defaultTimeScale] of clipPairs) {
      const variantKey = usedClipNames.has(clipName) ? key : undefined;
      usedClipNames.add(clipName);
      let adapted: THREE.AnimationClip | null = null;
      if (archetype !== 'human' && key === 'attack') {
        // Eliminates the broken Mixamo karate high-kick clip with a grounded 0.58s two-handed feral claw lunge!
        adapted = this.getOrBuildGroundedZombieClawClip(
          modelFile,
          archetype === 'mutant' ? 'Mutant_Idle' : 'Zombie_Idle',
          restHipsY,
          boneNames,
          root,
          cloned
        );
      } else if (archetype === 'human' && key === 'crouch') {
        // Masked two-handed armed crouch-walk (Human_CrouchWalk legs + counter-rotated Human_CrouchIdle upper body!)
        adapted = this.getOrBuildMaskedCrouchWalkClip(modelFile, restHipsY, boneNames);
      } else if (archetype === 'human' && key === 'reload') {
        // Fixed horizontal chest tactical magazine swap reload (no vertical/sideways selfie-stick rifle flip!)
        adapted = this.getOrBuildTacticalChestReloadClip(modelFile, restHipsY, boneNames, root, cloned);
      } else {
        adapted = this.getOrAdaptSharedClip(modelFile, clipName, restHipsY, boneNames, variantKey);
      }
      if (adapted) {
        const act = mixer.clipAction(adapted);
        if (defaultTimeScale && defaultTimeScale !== 1.0) {
          act.timeScale = defaultTimeScale;
        }
        actions[key] = act;
      }
    }

    // Fallback to any embedded GLTF clips if shared pack hasn't loaded
    if (Object.keys(actions).length === 0 && gltf.animations.length > 0) {
      for (const clip of gltf.animations) {
        actions[clip.name] = mixer.clipAction(clip);
        actions[clip.name.toLowerCase()] = actions[clip.name];
      }
    }

    // Backward-compatible capitalized aliases for existing callers (PlayerController, main.ts)
    if (actions.idle) actions.Idle = actions.idle;
    if (actions.walk) actions.Walk = actions.walk;
    if (actions.run) actions.Run = actions.run;
    if (actions.sprint) actions.Sprint = actions.sprint;

    let oneShotActive = false;
    let desiredLoopAction: ActorActionName = 'idle';

    const _preAimQuats: PreAimQuatCache = {
      hipsPos: new THREE.Vector3(),
      hips: new THREE.Quaternion(),
      spineRoot: new THREE.Quaternion(),
      spine: new THREE.Quaternion(),
      spine2: new THREE.Quaternion(),
      head: new THREE.Quaternion(),
      leftShoulder: new THREE.Quaternion(),
      leftArm: new THREE.Quaternion(),
      leftForeArm: new THREE.Quaternion(),
      leftHand: new THREE.Quaternion(),
      rightShoulder: new THREE.Quaternion(),
      rightArm: new THREE.Quaternion(),
      rightForeArm: new THREE.Quaternion(),
      rightHand: new THREE.Quaternion(),
      leftUpLeg: new THREE.Quaternion(),
      leftLeg: new THREE.Quaternion(),
      leftFoot: new THREE.Quaternion(),
      rightUpLeg: new THREE.Quaternion(),
      rightLeg: new THREE.Quaternion(),
      rightFoot: new THREE.Quaternion()
    };
    const _preZombieQuats: PreZombieQuatCache = {
      hipsPos: new THREE.Vector3(),
      hips: new THREE.Quaternion(),
      spineRoot: new THREE.Quaternion(),
      spine: new THREE.Quaternion(),
      spine2: new THREE.Quaternion(),
      head: new THREE.Quaternion(),
      leftArm: new THREE.Quaternion(),
      leftForeArm: new THREE.Quaternion(),
      rightArm: new THREE.Quaternion(),
      rightForeArm: new THREE.Quaternion(),
      leftUpLeg: new THREE.Quaternion(),
      leftLeg: new THREE.Quaternion(),
      leftFoot: new THREE.Quaternion(),
      rightUpLeg: new THREE.Quaternion(),
      rightLeg: new THREE.Quaternion(),
      rightFoot: new THREE.Quaternion()
    };

    const actor: RiggedActorInstance = {
      root,
      model: cloned,
      mixer,
      actions,
      idleAction: actions.idle ?? null,
      walkAction: actions.walk ?? null,
      runAction: actions.run ?? null,
      activeAction: null,
      currentActionName: 'idle',
      isDeadAnim: false,
      playAction: (rawName, fadeSec, loopOnce, forceInterrupt = false) => {
        const key = normalizeActionKey(rawName);
        if (actor.isDeadAnim) return false;
        // Clear stale oneShotActive latch if caller revived a previously dead rig (cleared isDeadAnim)
        if (actor.currentActionName === 'death' && key !== 'death') {
          oneShotActive = false;
        }

        const targetAction = actor.actions[key] ?? (key === 'sprint' ? actor.actions.run : undefined);
        if (!targetAction) return false;

        const isDeath = key === 'death';
        const isOneShot = isDeath || loopOnce === true || (loopOnce === undefined && (key === 'attack' || key === 'roar'));

        if (isDeath) {
          restorePreAimPose(actor);
          restorePreZombiePose(actor);
          actor.isDeadAnim = true;
          oneShotActive = true;
          const prev = actor.activeAction;
          targetAction.reset();
          targetAction.setLoop(THREE.LoopOnce, 1);
          targetAction.clampWhenFinished = true;
          targetAction.enabled = true;
          if (prev && prev !== targetAction) {
            prev.crossFadeTo(targetAction, fadeSec ?? 0.10, false);
          }
          targetAction.play();
          actor.activeAction = targetAction;
          actor.currentActionName = 'death';
          return true;
        }

        if (isOneShot) {
          oneShotActive = true;
          const prev = actor.activeAction;
          targetAction.reset();
          targetAction.setLoop(THREE.LoopOnce, 1);
          targetAction.clampWhenFinished = false;
          targetAction.enabled = true;
          if (prev && prev !== targetAction) {
            prev.crossFadeTo(targetAction, fadeSec ?? 0.07, false);
          }
          targetAction.play();
          actor.activeAction = targetAction;
          actor.currentActionName = key;
          return true;
        }

        // Looping locomotion / stance action
        desiredLoopAction = key;
        if (oneShotActive && !forceInterrupt) {
          return false;
        }
        oneShotActive = false;

        if (actor.activeAction === targetAction && targetAction.isRunning()) {
          return true;
        }

        const prev = actor.activeAction;
        targetAction.reset();
        targetAction.setLoop(THREE.LoopRepeat, Infinity);
        targetAction.clampWhenFinished = false;
        targetAction.enabled = true;
        if (prev && prev !== targetAction) {
          prev.crossFadeTo(targetAction, fadeSec ?? 0.09, false);
        } else {
          targetAction.fadeIn(fadeSec ?? 0.09);
        }
        targetAction.play();
        actor.activeAction = targetAction;
        actor.currentActionName = key;
        return true;
      },
      weaponSocket,
      hipsBone,
      headBone,
      spineRootBone,
      spineBone,
      spine2Bone,
      leftShoulderBone,
      leftArmBone,
      leftForeArmBone,
      leftHandBone,
      rightShoulderBone,
      rightArmBone,
      rightForeArmBone,
      rightHandBone,
      leftUpLegBone,
      leftLegBone,
      leftFootBone,
      rightUpLegBone,
      rightLegBone,
      rightFootBone,
      restHipsY,
      meshes,
      materials,
      baseMaterials,
      materialKeys,
      archetype,
      modelUrl,
      baseScale,
      groundOffsetY,
      isZombie: options.isZombie,
      hasShield: false,
      visorMerged: false,
      sourceDiffuseMap,
      hitFlashActive: null,
      _preAimQuats,
      _aimPoseApplied: false,
      _preZombieQuats,
      _zombiePoseApplied: false
    };

    // Automatically restore cached pre-aim / pre-zombie bone quaternions right before EVERY mixer.update(dt),
    // guaranteeing zero cumulative bone drift even when mixer.update(0) runs during HUD Editor, Pause, or Deploy!
    const origMixerUpdate = mixer.update.bind(mixer);
    mixer.update = (deltaTime: number) => {
      if (actor._aimPoseApplied) {
        restorePreAimPose(actor);
      }
      if (actor._zombiePoseApplied) {
        restorePreZombiePose(actor);
      }
      return origMixerUpdate(deltaTime);
    };

    // Smoothly return to desired locomotion loop when a non-death one-shot ('attack' / 'roar' / 'reload') completes
    mixer.addEventListener('finished', (evt: { action: THREE.AnimationAction }) => {
      if (actor.isDeadAnim) return;
      if (evt.action === actor.activeAction) {
        oneShotActive = false;
        const resumeAct = actor.actions[desiredLoopAction] ?? actor.actions.idle;
        if (resumeAct && resumeAct !== evt.action) {
          resumeAct.reset();
          resumeAct.setLoop(THREE.LoopRepeat, Infinity);
          resumeAct.clampWhenFinished = false;
          resumeAct.enabled = true;
          evt.action.crossFadeTo(resumeAct, 0.08, false);
          resumeAct.play();
          actor.activeAction = resumeAct;
          actor.currentActionName = desiredLoopAction;
        }
      }
    });

    // Start cleanly in idle
    if (actor.actions.idle) {
      actor.actions.idle.play();
      actor.activeAction = actor.actions.idle;
      actor.currentActionName = 'idle';
    }

    return actor;
  }

  /**
   * Builds high-detail multi-part vertex-colored weapon BufferGeometries merged into 1 draw call each.
   * Supports all 6 player weapons plus the `remington_700` scoped bolt-action sniper rifle!
   */
  private getMergedWeaponGeometry(weaponId: WorldWeaponModelId): THREE.BufferGeometry {
    const cached = this.weaponGeomCache.get(weaponId);
    if (cached) return cached;

    const STEEL = 0x424a54;
    const DARK_STEEL = 0x242a31;
    const MATTE_BLACK = 0x1a1e24;
    const POLYMER = 0x272c32;
    const FDE = 0x8f7b5e;
    const OD_CHASSIS = 0x485340;
    const LENS = 0x2c7394;
    const BRASS = 0xb99148;
    const SHELL_RED = 0x962620;
    const FLETCH = 0x3bb0ce;

    const parts: THREE.BufferGeometry[] = [];

    if (weaponId === 'm4a1') {
      parts.push(
        // Chamfered forged upper/lower receiver + magwell funnel + shell deflector + forward assist
        xformGeom(makeWorldChamferedBox(0.056, 0.052, 0.245, 0.007), 0, 0.018, 0.0, 0, 0, 0, STEEL),
        xformGeom(makeWorldChamferedBox(0.048, 0.044, 0.165, 0.006), 0, -0.032, 0.03, 0, 0, 0, DARK_STEEL),
        xformGeom(makeWorldChamferedBox(0.016, 0.02, 0.028, 0.004), -0.031, 0.022, -0.035, 0, 0.32, 0, DARK_STEEL),
        xformGeom(new THREE.CylinderGeometry(0.0075, 0.008, 0.036, 14), -0.032, 0.012, -0.068, Math.PI * 0.45, 0, -0.22, STEEL),
        // Full top Picatinny rail spine + octagonal chamfered M-LOK handguard + FDE rail panels + PEQ-15
        xformGeom(makeWorldChamferedBox(0.026, 0.012, 0.50, 0.0025), 0, 0.051, 0.13, 0, 0, 0, DARK_STEEL),
        xformGeom(makeWorldChamferedBox(0.053, 0.056, 0.255, 0.011), 0, 0.014, 0.26, 0, 0, 0, DARK_STEEL),
        xformGeom(makeWorldChamferedBox(0.062, 0.022, 0.21, 0.005), 0, 0.012, 0.26, 0, 0, 0, FDE),
        xformGeom(makeWorldChamferedBox(0.042, 0.025, 0.086, 0.005), 0.008, 0.056, 0.32, 0, 0, 0, FDE),
        xformGeom(new THREE.CylinderGeometry(0.006, 0.006, 0.014, 14), 0.008, 0.057, 0.366, Math.PI / 2, 0, 0, LENS),
        // Angled tactical foregrip
        xformGeom(makeWorldChamferedBox(0.030, 0.088, 0.038, 0.006), 0, -0.056, 0.27, 0.18, 0, 0, POLYMER),
        // Smooth 16-seg fluted barrel + gas block + gas tube + stepped 16-seg multi-port compensator
        xformGeom(new THREE.CylinderGeometry(0.011, 0.013, 0.30, 16), 0, 0.016, 0.50, Math.PI / 2, 0, 0, DARK_STEEL),
        xformGeom(new THREE.CylinderGeometry(0.0045, 0.0045, 0.22, 12), 0, 0.034, 0.30, Math.PI / 2, 0, 0, STEEL),
        xformGeom(makeWorldChamferedBox(0.026, 0.042, 0.028, 0.0045), 0, 0.028, 0.42, 0, 0, 0, DARK_STEEL),
        xformGeom(
          makeWorldLathePart(
            [
              [0.012, -0.045],
              [0.0185, -0.04],
              [0.0185, -0.014],
              [0.0145, -0.01],
              [0.0185, 0.006],
              [0.0185, 0.038],
              [0.012, 0.044]
            ],
            16
          ),
          0,
          0.016,
          0.672,
          Math.PI / 2,
          0,
          0,
          STEEL
        ),
        // Smooth 16-seg buffer tube + SOPMOD crane stock with twin cheek tubes & rubber buttpad
        xformGeom(new THREE.CylinderGeometry(0.017, 0.018, 0.22, 16), 0, 0.018, -0.21, Math.PI / 2, 0, 0, STEEL),
        xformGeom(makeWorldChamferedBox(0.052, 0.11, 0.16, 0.01), 0, -0.012, -0.27, 0, 0, 0, POLYMER),
        xformGeom(new THREE.CylinderGeometry(0.017, 0.018, 0.155, 16), -0.022, 0.012, -0.27, Math.PI / 2, 0, 0, FDE),
        xformGeom(new THREE.CylinderGeometry(0.017, 0.018, 0.155, 16), 0.022, 0.012, -0.27, Math.PI / 2, 0, 0, FDE),
        xformGeom(makeWorldChamferedBox(0.044, 0.118, 0.024, 0.006), 0, -0.014, -0.355, 0, 0, 0, MATTE_BLACK),
        // Curved 2-segment chamfered PMAG + floorplate + ergonomic pistol grip + trigger guard
        xformGeom(makeWorldChamferedBox(0.030, 0.10, 0.064, 0.005), 0, -0.095, 0.068, 0.10, 0, 0, FDE),
        xformGeom(makeWorldChamferedBox(0.029, 0.095, 0.062, 0.005), 0, -0.175, 0.086, 0.24, 0, 0, FDE),
        xformGeom(makeWorldChamferedBox(0.034, 0.014, 0.068, 0.003), 0, -0.224, 0.098, 0.24, 0, 0, MATTE_BLACK),
        xformGeom(makeWorldChamferedBox(0.032, 0.108, 0.044, 0.007), 0, -0.084, -0.072, -0.30, 0, 0, POLYMER),
        xformGeom(makeWorldChamferedBox(0.016, 0.008, 0.066, 0.002), 0, -0.068, -0.01, 0, 0, 0, DARK_STEEL),
        // Beveled EOTech holographic sight hood + battery cylinder + sapphire lens + rear backup sight
        xformGeom(makeWorldChamferedBox(0.048, 0.022, 0.092, 0.004), 0, 0.066, 0.034, 0, 0, 0, MATTE_BLACK),
        xformGeom(new THREE.CylinderGeometry(0.009, 0.009, 0.052, 14), 0, 0.066, 0.076, 0, 0, Math.PI / 2, DARK_STEEL),
        xformGeom(makeWorldChamferedBox(0.046, 0.034, 0.064, 0.005), 0, 0.09, 0.022, 0, 0, 0, DARK_STEEL),
        xformGeom(makeWorldChamferedBox(0.034, 0.026, 0.012, 0.002), 0, 0.09, 0.052, 0, 0, 0, LENS),
        xformGeom(makeWorldChamferedBox(0.026, 0.028, 0.022, 0.004), 0, 0.068, -0.08, 0, 0, 0, DARK_STEEL)
      );
    } else if (weaponId === 'benelli_m4') {
      parts.push(
        // Chamfered shotgun receiver + top rail + ghost-ring rear sight (20-seg!)
        xformGeom(makeWorldChamferedBox(0.056, 0.074, 0.262, 0.008), 0, 0.006, 0.02, 0, 0, 0, STEEL),
        xformGeom(makeWorldChamferedBox(0.026, 0.011, 0.18, 0.0025), 0, 0.047, 0.02, 0, 0, 0, DARK_STEEL),
        xformGeom(makeWorldChamferedBox(0.032, 0.014, 0.026, 0.003), 0, 0.052, -0.06, 0, 0, 0, DARK_STEEL),
        xformGeom(new THREE.TorusGeometry(0.012, 0.0028, 8, 20), 0, 0.066, -0.06, 0, 0, 0, MATTE_BLACK),
        // Smooth 16-seg heavy barrel + stepped breacher choke + front sight wings + 16-seg underbarrel mag tube
        xformGeom(new THREE.CylinderGeometry(0.016, 0.017, 0.58, 16), 0, 0.024, 0.42, Math.PI / 2, 0, 0, DARK_STEEL),
        xformGeom(
          makeWorldLathePart(
            [
              [0.0165, -0.03],
              [0.0215, -0.025],
              [0.0215, 0.005],
              [0.019, 0.01],
              [0.021, 0.026],
              [0.015, 0.03]
            ],
            16
          ),
          0,
          0.024,
          0.722,
          Math.PI / 2,
          0,
          0,
          MATTE_BLACK
        ),
        xformGeom(makeWorldChamferedBox(0.018, 0.032, 0.024, 0.003), 0, 0.048, 0.66, 0, 0, 0, DARK_STEEL),
        xformGeom(new THREE.CylinderGeometry(0.014, 0.014, 0.50, 16), 0, -0.010, 0.39, Math.PI / 2, 0, 0, STEEL),
        xformGeom(new THREE.CylinderGeometry(0.016, 0.015, 0.032, 16), 0, -0.010, 0.648, Math.PI / 2, 0, 0, MATTE_BLACK),
        xformGeom(makeWorldChamferedBox(0.036, 0.054, 0.026, 0.005), 0, 0.007, 0.56, 0, 0, 0, MATTE_BLACK),
        // Contoured chamfered ribbed forend + carrier plate
        xformGeom(makeWorldChamferedBox(0.054, 0.056, 0.244, 0.011), 0, -0.010, 0.28, 0, 0, 0, POLYMER),
        xformGeom(makeWorldChamferedBox(0.012, 0.042, 0.118, 0.003), 0.034, 0.006, 0.02, 0, 0, 0, MATTE_BLACK),
        // 4 smooth 14-seg red 12ga side-saddle shells with individual 14-seg brass rims!
        xformGeom(new THREE.CylinderGeometry(0.0085, 0.0085, 0.042, 14), 0.040, 0.006, -0.015, 0, 0, 0, SHELL_RED),
        xformGeom(new THREE.CylinderGeometry(0.0092, 0.0092, 0.011, 14), 0.040, 0.030, -0.015, 0, 0, 0, BRASS),
        xformGeom(new THREE.CylinderGeometry(0.0085, 0.0085, 0.042, 14), 0.040, 0.006, 0.012, 0, 0, 0, SHELL_RED),
        xformGeom(new THREE.CylinderGeometry(0.0092, 0.0092, 0.011, 14), 0.040, 0.030, 0.012, 0, 0, 0, BRASS),
        xformGeom(new THREE.CylinderGeometry(0.0085, 0.0085, 0.042, 14), 0.040, 0.006, 0.039, 0, 0, 0, SHELL_RED),
        xformGeom(new THREE.CylinderGeometry(0.0092, 0.0092, 0.011, 14), 0.040, 0.030, 0.039, 0, 0, 0, BRASS),
        xformGeom(new THREE.CylinderGeometry(0.0085, 0.0085, 0.042, 14), 0.040, 0.006, 0.066, 0, 0, 0, SHELL_RED),
        xformGeom(new THREE.CylinderGeometry(0.0092, 0.0092, 0.011, 14), 0.040, 0.030, 0.066, 0, 0, 0, BRASS),
        // Ergonomic pistol grip + 16-seg collapsible M1014 stock tube + cheek rest + buttpad
        xformGeom(makeWorldChamferedBox(0.034, 0.105, 0.046, 0.007), 0, -0.072, -0.10, -0.34, 0, 0, POLYMER),
        xformGeom(new THREE.CylinderGeometry(0.016, 0.016, 0.26, 16), 0, -0.004, -0.23, Math.PI / 2, 0, 0, STEEL),
        xformGeom(makeWorldChamferedBox(0.044, 0.052, 0.145, 0.009), 0, 0.014, -0.26, 0, 0, 0, POLYMER),
        xformGeom(makeWorldChamferedBox(0.046, 0.125, 0.068, 0.009), 0, -0.026, -0.35, 0.06, 0, 0, POLYMER),
        xformGeom(makeWorldChamferedBox(0.048, 0.128, 0.018, 0.005), 0, -0.028, -0.388, 0.06, 0, 0, MATTE_BLACK)
      );
    } else if (weaponId === 'compound_bow') {
      // Strictly 1.040m world height (upper cam top +0.520m, lower cam bottom -0.520m),
      // ergonomic palm grip centered at (0, 0, 0.008), limbs sweeping backward to cams at z = -0.150,
      // bowstring at z = -0.194, and right-handed archer arrow/sight on inner side (x = -0.020) nocked flush on string!
      parts.push(
        // Ergonomic chamfered polymer palm grip centered at (0, 0, 0.008)
        xformGeom(makeWorldChamferedBox(0.028, 0.16, 0.044, 0.007), 0, 0.0, 0.008, 0, 0, 0, POLYMER),
        // Skeletonized CNC-machined dual-rail upper & lower riser truss + limb pockets
        xformGeom(makeWorldChamferedBox(0.028, 0.175, 0.018, 0.004), 0, 0.145, 0.030, 0.12, 0, 0, STEEL),
        xformGeom(makeWorldChamferedBox(0.024, 0.17, 0.015, 0.0035), 0, 0.145, 0.006, 0.12, 0, 0, DARK_STEEL),
        xformGeom(makeWorldChamferedBox(0.028, 0.175, 0.018, 0.004), 0, -0.145, 0.026, -0.12, 0, 0, STEEL),
        xformGeom(makeWorldChamferedBox(0.024, 0.17, 0.015, 0.0035), 0, -0.145, 0.002, -0.12, 0, 0, DARK_STEEL),
        xformGeom(makeWorldChamferedBox(0.036, 0.052, 0.046, 0.006), 0, 0.222, 0.004, -0.25, 0, 0, DARK_STEEL),
        xformGeom(makeWorldChamferedBox(0.036, 0.052, 0.046, 0.006), 0, -0.222, 0.002, 0.25, 0, 0, DARK_STEEL),
        // Smooth 20-seg sight ring + dovetail mounting arm cleanly on archer sighting side (-X)
        xformGeom(makeWorldChamferedBox(0.028, 0.01, 0.048, 0.002), -0.012, 0.072, 0.048, 0, 0.35, 0, MATTE_BLACK),
        xformGeom(new THREE.TorusGeometry(0.026, 0.0045, 10, 20), -0.024, 0.072, 0.068, 0, 0, 0, MATTE_BLACK),
        // Smooth 16-seg carbon stabilizer rod + vibration damper + brass end weight
        xformGeom(new THREE.CylinderGeometry(0.009, 0.011, 0.22, 16), 0, -0.088, 0.135, Math.PI / 2, 0, 0, DARK_STEEL),
        xformGeom(new THREE.CylinderGeometry(0.016, 0.016, 0.040, 16), 0, -0.088, 0.250, Math.PI / 2, 0, 0, BRASS),
        // Curved split twin carbon upper & lower limbs (2 angled chamfered segments per limb!)
        xformGeom(makeWorldChamferedBox(0.010, 0.16, 0.030, 0.0025), -0.014, 0.285, -0.034, -0.38, 0, 0, MATTE_BLACK),
        xformGeom(makeWorldChamferedBox(0.010, 0.16, 0.030, 0.0025), 0.014, 0.285, -0.034, -0.38, 0, 0, MATTE_BLACK),
        xformGeom(makeWorldChamferedBox(0.0095, 0.16, 0.026, 0.0022), -0.014, 0.398, -0.098, -0.60, 0, 0, MATTE_BLACK),
        xformGeom(makeWorldChamferedBox(0.0095, 0.16, 0.026, 0.0022), 0.014, 0.398, -0.098, -0.60, 0, 0, MATTE_BLACK),
        xformGeom(makeWorldChamferedBox(0.010, 0.16, 0.030, 0.0025), -0.014, -0.285, -0.034, 0.38, 0, 0, MATTE_BLACK),
        xformGeom(makeWorldChamferedBox(0.010, 0.16, 0.030, 0.0025), 0.014, -0.285, -0.034, 0.38, 0, 0, MATTE_BLACK),
        xformGeom(makeWorldChamferedBox(0.0095, 0.16, 0.026, 0.0022), -0.014, -0.398, -0.098, 0.60, 0, 0, MATTE_BLACK),
        xformGeom(makeWorldChamferedBox(0.0095, 0.16, 0.026, 0.0022), 0.014, -0.398, -0.098, 0.60, 0, 0, MATTE_BLACK),
        // Twin spoked anodized brass eccentric cams (outer radius 0.048 at y = ±0.472 -> exact total height 1.040m!)
        xformGeom(new THREE.TorusGeometry(0.043, 0.005, 8, 20), 0, 0.472, -0.150, 0, Math.PI / 2, 0, BRASS),
        xformGeom(new THREE.CylinderGeometry(0.014, 0.014, 0.018, 16), 0, 0.472, -0.150, 0, 0, Math.PI / 2, DARK_STEEL),
        xformGeom(new THREE.CylinderGeometry(0.005, 0.005, 0.034, 14), 0, 0.472, -0.150, 0, 0, Math.PI / 2, STEEL),
        xformGeom(makeWorldChamferedBox(0.008, 0.084, 0.008, 0.002), 0, 0.472, -0.150, 0.35, 0, 0, BRASS),
        xformGeom(makeWorldChamferedBox(0.008, 0.084, 0.008, 0.002), 0, 0.472, -0.150, 1.92, 0, 0, BRASS),
        xformGeom(new THREE.TorusGeometry(0.043, 0.005, 8, 20), 0, -0.472, -0.150, 0, Math.PI / 2, 0, BRASS),
        xformGeom(new THREE.CylinderGeometry(0.014, 0.014, 0.018, 16), 0, -0.472, -0.150, 0, 0, Math.PI / 2, DARK_STEEL),
        xformGeom(new THREE.CylinderGeometry(0.005, 0.005, 0.034, 14), 0, -0.472, -0.150, 0, 0, Math.PI / 2, STEEL),
        xformGeom(makeWorldChamferedBox(0.008, 0.084, 0.008, 0.002), 0, -0.472, -0.150, 0.35, 0, 0, BRASS),
        xformGeom(makeWorldChamferedBox(0.008, 0.084, 0.008, 0.002), 0, -0.472, -0.150, 1.92, 0, 0, BRASS),
        // Taut silver bowstring & twin dark power cables (12-seg!)
        xformGeom(new THREE.CylinderGeometry(0.0032, 0.0032, 0.944, 12), 0, 0, -0.194, 0, 0, 0, 0xd8dce2),
        xformGeom(new THREE.CylinderGeometry(0.0026, 0.0026, 0.91, 12), -0.012, 0, -0.145, 0, 0, 0, 0x565d66),
        xformGeom(new THREE.CylinderGeometry(0.0026, 0.0026, 0.91, 12), 0.012, 0, -0.145, 0, 0, 0, 0x565d66),
        // Smooth 14-seg carbon hunting arrow on inner archer rest (-X = -0.020): nock flush on string -> broadhead tip (z = +0.55)
        xformGeom(new THREE.CylinderGeometry(0.0048, 0.0048, 0.72, 14), -0.020, 0.042, 0.166, Math.PI / 2, 0, 0, 0x1e2228),
        xformGeom(new THREE.CylinderGeometry(0.0056, 0.0054, 0.022, 14), -0.020, 0.042, 0.518, Math.PI / 2, 0, 0, BRASS),
        xformGeom(new THREE.ConeGeometry(0.013, 0.056, 3), -0.020, 0.042, 0.548, Math.PI / 2, 0, 0, 0x9aa4b0),
        xformGeom(makeWorldChamferedBox(0.024, 0.0032, 0.066, 0.0006), -0.020, 0.042, -0.148, 0, 0, 0, FLETCH),
        xformGeom(makeWorldChamferedBox(0.0032, 0.024, 0.066, 0.0006), -0.020, 0.042, -0.148, 0, 0, 0, FLETCH)
      );
    } else if (weaponId === 'glock17_sup') {
      parts.push(
        // Chamfered beveled steel slide + micro RMR reflex optic & lens
        xformGeom(makeWorldChamferedBox(0.034, 0.040, 0.212, 0.006), 0, 0.024, 0.06, 0, 0, 0, STEEL),
        xformGeom(makeWorldChamferedBox(0.036, 0.022, 0.006, 0.0012), 0, 0.022, -0.02, 0, 0, 0, DARK_STEEL),
        xformGeom(makeWorldChamferedBox(0.036, 0.022, 0.006, 0.0012), 0, 0.022, -0.008, 0, 0, 0, DARK_STEEL),
        xformGeom(makeWorldChamferedBox(0.036, 0.022, 0.006, 0.0012), 0, 0.022, 0.004, 0, 0, 0, DARK_STEEL),
        xformGeom(makeWorldChamferedBox(0.028, 0.024, 0.046, 0.004), 0, 0.052, -0.005, 0, 0, 0, MATTE_BLACK),
        xformGeom(makeWorldChamferedBox(0.020, 0.015, 0.008, 0.0015), 0, 0.054, 0.014, 0, 0, 0, LENS),
        // Sculpted chamfered polymer frame, under-rail 16-seg weapon light, grip, flared magwell & trigger guard
        xformGeom(makeWorldChamferedBox(0.032, 0.024, 0.192, 0.0045), 0, -0.006, 0.05, 0, 0, 0, POLYMER),
        xformGeom(new THREE.CylinderGeometry(0.014, 0.014, 0.082, 16), 0, -0.026, 0.115, Math.PI / 2, 0, 0, DARK_STEEL),
        xformGeom(new THREE.CylinderGeometry(0.011, 0.011, 0.004, 14), 0, -0.026, 0.157, Math.PI / 2, 0, 0, LENS),
        xformGeom(makeWorldChamferedBox(0.032, 0.112, 0.046, 0.007), 0, -0.066, -0.028, -0.26, 0, 0, POLYMER),
        xformGeom(makeWorldChamferedBox(0.036, 0.020, 0.052, 0.0045), 0, -0.122, -0.044, -0.26, 0, 0, MATTE_BLACK),
        xformGeom(makeWorldChamferedBox(0.014, 0.007, 0.056, 0.002), 0, -0.038, 0.025, 0, 0, 0, POLYMER),
        // Smooth 14-seg threaded brass barrel collar + 16-seg knurled cylindrical tactical suppressor!
        xformGeom(new THREE.CylinderGeometry(0.010, 0.010, 0.032, 14), 0, 0.022, 0.175, Math.PI / 2, 0, 0, BRASS),
        xformGeom(
          makeWorldLathePart(
            [
              [0.012, -0.096],
              [0.0192, -0.092],
              [0.0192, -0.068],
              [0.018, -0.064],
              [0.0185, 0.065],
              [0.0194, 0.069],
              [0.019, 0.09],
              [0.013, 0.096]
            ],
            16
          ),
          0,
          0.022,
          0.282,
          Math.PI / 2,
          0,
          0,
          MATTE_BLACK
        )
      );
    } else if (weaponId === 'remington_700') {
      parts.push(
        // Sculpted OD tactical chassis forend, buttstock, cheek riser, rubber buttpad, pistol grip & box mag
        xformGeom(makeWorldChamferedBox(0.052, 0.064, 0.484, 0.009), 0, -0.012, 0.12, 0, 0, 0, OD_CHASSIS),
        xformGeom(makeWorldChamferedBox(0.046, 0.095, 0.264, 0.009), 0, -0.026, -0.24, 0.04, 0, 0, OD_CHASSIS),
        xformGeom(makeWorldChamferedBox(0.042, 0.032, 0.134, 0.007), 0, 0.032, -0.23, 0, 0, 0, FDE),
        xformGeom(makeWorldChamferedBox(0.048, 0.112, 0.024, 0.005), 0, -0.032, -0.375, 0, 0, 0, MATTE_BLACK),
        xformGeom(makeWorldChamferedBox(0.034, 0.105, 0.046, 0.007), 0, -0.086, -0.08, -0.28, 0, 0, POLYMER),
        xformGeom(makeWorldChamferedBox(0.032, 0.095, 0.086, 0.005), 0, -0.080, 0.075, 0.05, 0, 0, DARK_STEEL),
        // Smooth 16-seg cylindrical action receiver + swept bolt handle & 14-seg tactical bolt knob
        xformGeom(new THREE.CylinderGeometry(0.022, 0.022, 0.24, 16), 0, 0.024, 0.04, Math.PI / 2, 0, 0, STEEL),
        xformGeom(new THREE.CylinderGeometry(0.007, 0.007, 0.065, 14), -0.034, 0.018, -0.03, 0, 0, 1.15, 0x8d959e),
        xformGeom(new THREE.SphereGeometry(0.014, 14, 12), -0.064, 0.004, -0.03, 0, 0, 0, MATTE_BLACK),
        // Smooth 16-seg heavy tapered barrel + chamfered chambered tactical muzzle brake
        xformGeom(new THREE.CylinderGeometry(0.013, 0.0175, 0.68, 16), 0, 0.026, 0.56, Math.PI / 2, 0, 0, DARK_STEEL),
        xformGeom(makeWorldChamferedBox(0.034, 0.026, 0.082, 0.005), 0, 0.026, 0.92, 0, 0, 0, STEEL),
        // Folded twin 14-seg tactical bipod legs + mount block
        xformGeom(makeWorldChamferedBox(0.042, 0.024, 0.044, 0.004), 0, -0.052, 0.34, 0, 0, 0, DARK_STEEL),
        xformGeom(new THREE.CylinderGeometry(0.008, 0.0085, 0.22, 14), -0.026, -0.058, 0.44, Math.PI / 2, 0, 0, MATTE_BLACK),
        xformGeom(new THREE.CylinderGeometry(0.008, 0.0085, 0.22, 14), 0.026, -0.058, 0.44, Math.PI / 2, 0, 0, MATTE_BLACK),
        // Chamfered dual scope rings + smooth 16-seg Lathe telescopic sniper scope + brass turrets + sapphire objective lens
        xformGeom(makeWorldChamferedBox(0.028, 0.038, 0.024, 0.004), 0, 0.058, -0.02, 0, 0, 0, MATTE_BLACK),
        xformGeom(makeWorldChamferedBox(0.028, 0.038, 0.024, 0.004), 0, 0.058, 0.13, 0, 0, 0, MATTE_BLACK),
        xformGeom(
          makeWorldLathePart(
            [
              [0.0245, -0.215],
              [0.0245, -0.155],
              [0.0195, -0.13],
              [0.0195, 0.075],
              [0.023, 0.095],
              [0.0305, 0.145],
              [0.031, 0.205],
              [0.026, 0.21]
            ],
            16
          ),
          0,
          0.088,
          0.068,
          Math.PI / 2,
          0,
          0,
          DARK_STEEL
        ),
        xformGeom(new THREE.CylinderGeometry(0.011, 0.011, 0.022, 14), 0, 0.114, 0.055, 0, 0, 0, BRASS),
        xformGeom(new THREE.CylinderGeometry(0.0095, 0.0095, 0.020, 14), -0.026, 0.088, 0.055, 0, 0, Math.PI / 2, DARK_STEEL),
        xformGeom(new THREE.CylinderGeometry(0.0255, 0.0255, 0.008, 16), 0, 0.088, 0.278, Math.PI / 2, 0, 0, LENS)
      );
    } else if (weaponId === 'vector_45') {
      // Iconic 1-DC merged KRISS Vector .45 ACP (chamfered monolithic upper, angled Super-V counterweight lower,
      // forward-canted extended .45 stick mag, shrouded 16-seg integral suppressor & folding skeleton stock)
      const VECTOR_TAN = 0x9b8a6f;
      parts.push(
        // Chamfered monolithic upper receiver + top Picatinny rail spine
        xformGeom(makeWorldChamferedBox(0.05, 0.052, 0.302, 0.007), 0, 0.020, 0.05, 0, 0, 0, STEEL),
        xformGeom(makeWorldChamferedBox(0.026, 0.008, 0.29, 0.002), 0, 0.048, 0.05, 0, 0, 0, DARK_STEEL),
        // Signature chamfered angled vertical Super-V lower housing / recoil counterweight block
        xformGeom(makeWorldChamferedBox(0.046, 0.112, 0.128, 0.0075), 0, -0.048, 0.135, 0.16, 0, 0, POLYMER),
        xformGeom(makeWorldChamferedBox(0.052, 0.048, 0.096, 0.0055), 0, -0.034, 0.135, 0.16, 0, 0, VECTOR_TAN),
        // Forward ventilated shroud & angled support foregrip (aligns cleanly with Mixamo left support hand at z~0.23!)
        xformGeom(makeWorldChamferedBox(0.044, 0.068, 0.115, 0.007), 0, -0.020, 0.235, 0, 0, 0, DARK_STEEL),
        xformGeom(makeWorldChamferedBox(0.028, 0.068, 0.036, 0.006), 0, -0.068, 0.235, 0.18, 0, 0, POLYMER),
        // Low-axis smooth 16-seg integral cylindrical suppressor + knurled collar
        xformGeom(
          makeWorldLathePart(
            [
              [0.015, -0.078],
              [0.0195, -0.074],
              [0.0195, -0.05],
              [0.0185, -0.046],
              [0.0185, 0.056],
              [0.0195, 0.06],
              [0.0185, 0.074],
              [0.012, 0.078]
            ],
            16
          ),
          0,
          -0.016,
          0.362,
          Math.PI / 2,
          0,
          0,
          MATTE_BLACK
        ),
        // Left-side folding charging handle
        xformGeom(makeWorldChamferedBox(0.020, 0.016, 0.038, 0.0035), 0.032, 0.022, 0.155, 0, 0, 0, POLYMER),
        // Signature chamfered extended forward-angled .45 ACP stick magazine + bumper pad
        xformGeom(makeWorldChamferedBox(0.024, 0.175, 0.040, 0.004), 0, -0.172, 0.158, 0.22, 0, 0, DARK_STEEL),
        xformGeom(makeWorldChamferedBox(0.029, 0.024, 0.048, 0.0045), 0, -0.260, 0.178, 0.22, 0, 0, MATTE_BLACK),
        // High rear pistol grip (centered cleanly on FIREARM_SOCKET_POS right palm!) + trigger guard
        xformGeom(makeWorldChamferedBox(0.034, 0.104, 0.044, 0.007), 0, -0.072, -0.068, -0.28, 0, 0, POLYMER),
        xformGeom(makeWorldChamferedBox(0.016, 0.008, 0.090, 0.002), 0, -0.056, 0.015, 0, 0, 0, POLYMER),
        // Compact KRISS folding side-hinge skeletal stock
        xformGeom(makeWorldChamferedBox(0.048, 0.050, 0.036, 0.006), 0, 0.016, -0.115, 0, 0, 0, MATTE_BLACK),
        xformGeom(new THREE.CylinderGeometry(0.008, 0.008, 0.048, 14), -0.026, 0.016, -0.118, 0, 0, 0, STEEL),
        xformGeom(makeWorldChamferedBox(0.020, 0.018, 0.185, 0.004), 0, 0.028, -0.210, 0, 0, 0, POLYMER),
        xformGeom(makeWorldChamferedBox(0.016, 0.014, 0.185, 0.0035), 0, -0.016, -0.210, 0.14, 0, 0, POLYMER),
        xformGeom(makeWorldChamferedBox(0.040, 0.102, 0.028, 0.006), 0, 0.004, -0.305, 0, 0, 0, MATTE_BLACK),
        // Beveled low-profile open micro-reflex red-dot sight on top rail
        xformGeom(makeWorldChamferedBox(0.034, 0.032, 0.056, 0.005), 0, 0.068, 0.025, 0, 0, 0, MATTE_BLACK),
        xformGeom(makeWorldChamferedBox(0.024, 0.018, 0.010, 0.002), 0, 0.071, 0.048, 0, 0, 0, LENS)
      );
    } else {
      // HK MP5A3 SMG — Chamfered stamped steel receiver, 16-seg tubular cocking tube, compact suppressor,
      // 20-seg hooded front sight, rear drum diopter, curved 3-seg banana mag & twin-rod A3 stock!
      parts.push(
        xformGeom(makeWorldChamferedBox(0.048, 0.068, 0.282, 0.0075), 0, 0.008, 0.03, 0, 0, 0, STEEL),
        xformGeom(new THREE.CylinderGeometry(0.014, 0.014, 0.24, 16), 0, 0.042, 0.20, Math.PI / 2, 0, 0, DARK_STEEL),
        xformGeom(new THREE.CylinderGeometry(0.0065, 0.0065, 0.046, 14), 0.026, 0.048, 0.25, 0, 0, -0.75, POLYMER),
        // Sloped triangular tropical polymer forend
        xformGeom(makeWorldChamferedBox(0.052, 0.052, 0.184, 0.011), 0, -0.002, 0.24, -0.08, 0, 0, POLYMER),
        // Smooth 16-seg barrel + tri-lug compact suppressor/flash-hider
        xformGeom(new THREE.CylinderGeometry(0.012, 0.012, 0.16, 16), 0, 0.010, 0.34, Math.PI / 2, 0, 0, DARK_STEEL),
        xformGeom(
          makeWorldLathePart(
            [
              [0.013, -0.046],
              [0.0185, -0.04],
              [0.0185, 0.038],
              [0.013, 0.046]
            ],
            16
          ),
          0,
          0.010,
          0.41,
          Math.PI / 2,
          0,
          0,
          MATTE_BLACK
        ),
        // Iconic 20-seg hooded circular front sight & 16-seg rotary drum rear diopter
        xformGeom(new THREE.TorusGeometry(0.016, 0.0038, 8, 20), 0, 0.054, 0.34, 0, 0, 0, MATTE_BLACK),
        xformGeom(new THREE.CylinderGeometry(0.011, 0.011, 0.015, 16), 0, 0.048, -0.068, 0.35, 0, 0, MATTE_BLACK),
        // Smooth 3-segment curved chamfered 30-rd banana magazine + floorplate
        xformGeom(makeWorldChamferedBox(0.024, 0.075, 0.038, 0.004), 0, -0.062, 0.100, 0.14, 0, 0, DARK_STEEL),
        xformGeom(makeWorldChamferedBox(0.0235, 0.072, 0.037, 0.004), 0, -0.125, 0.118, 0.28, 0, 0, DARK_STEEL),
        xformGeom(makeWorldChamferedBox(0.023, 0.068, 0.036, 0.004), 0, -0.180, 0.144, 0.42, 0, 0, DARK_STEEL),
        xformGeom(makeWorldChamferedBox(0.028, 0.012, 0.042, 0.003), 0, -0.212, 0.158, 0.42, 0, 0, MATTE_BLACK),
        // Ergonomic SEF pistol grip + retractable A3 twin 14-seg steel stock rods + contoured buttpad
        xformGeom(makeWorldChamferedBox(0.034, 0.102, 0.044, 0.007), 0, -0.076, -0.068, -0.28, 0, 0, POLYMER),
        xformGeom(makeWorldChamferedBox(0.052, 0.064, 0.044, 0.007), 0, 0.008, -0.125, 0, 0, 0, MATTE_BLACK),
        xformGeom(new THREE.CylinderGeometry(0.006, 0.006, 0.20, 14), -0.024, 0.014, -0.22, Math.PI / 2, 0, 0, STEEL),
        xformGeom(new THREE.CylinderGeometry(0.006, 0.006, 0.20, 14), 0.024, 0.014, -0.22, Math.PI / 2, 0, 0, STEEL),
        xformGeom(makeWorldChamferedBox(0.042, 0.104, 0.032, 0.007), 0, -0.010, -0.32, 0, 0, 0, POLYMER),
        // Beveled micro-reflex red-dot optic + sapphire lens
        xformGeom(makeWorldChamferedBox(0.034, 0.034, 0.064, 0.005), 0, 0.062, 0.02, 0, 0, 0, MATTE_BLACK),
        xformGeom(makeWorldChamferedBox(0.024, 0.020, 0.010, 0.002), 0, 0.065, 0.048, 0, 0, 0, LENS)
      );
    }

    const merged = mergeAndDispose(parts);
    merged.userData.sharedGeometry = true;
    this.weaponGeomCache.set(weaponId, merged);
    return merged;
  }

  /**
   * Builds a SINGLE draw-call merged realistic PBR weapon assembly (vertex-colored brushed metal/polymer).
   */
  public buildWeaponModel(weaponId: WorldWeaponModelId): THREE.Group {
    const g = new THREE.Group();
    g.name = `weapon_${weaponId}`;
    g.scale.set(1, 1, 1);
    const mesh = new THREE.Mesh(this.getMergedWeaponGeometry(weaponId), this.sharedWeaponMat);
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    g.add(mesh);

    const muzzle = new THREE.Object3D();
    muzzle.name = 'muzzle';
    const muzzleZ =
      weaponId === 'glock17_sup'
        ? 0.38
        : weaponId === 'vector_45'
        ? 0.44
        : weaponId === 'mp5a3'
        ? 0.45
        : weaponId === 'compound_bow'
        ? 0.56
        : weaponId === 'benelli_m4'
        ? 0.76
        : weaponId === 'remington_700'
        ? 0.96
        : 0.72;
    muzzle.position.set(
      weaponId === 'compound_bow' ? -0.02 : 0,
      weaponId === 'compound_bow'
        ? 0.042
        : weaponId === 'remington_700'
        ? 0.026
        : weaponId === 'vector_45'
        ? -0.016
        : 0.016,
      muzzleZ
    );
    g.add(muzzle);
    return g;
  }

  /**
   * Applies survivor calibrated scale + grounding + distinct meter-scale kit attachments
   * while preserving each survivor GLB's genuine photorealistic PBR textures!
   */
  public decorateSurvivorKit(actor: RiggedActorInstance, profile: SurvivorProfile): void {
    // Apply exact anatomical modelScale so Eve (1.24x -> 1.69m), Jax (1.07x -> 1.83m), etc. always match!
    const s = profile.modelScale ?? 1.0;
    actor.baseScale = s;
    actor.model.scale.set(s, s, s);
    actor.model.position.y = actor.groundOffsetY * s;

    // Keep weaponSocket strictly 1:1 world-meter scale (absolute .scale.set, NEVER multiplyScalar!)
    if (actor.weaponSocket) {
      const invS = 1 / Math.max(0.1, s);
      actor.weaponSocket.scale.set(invS, invS, invS);
      if (profile.primaryWeapon === 'compound_bow' && actor.leftHandBone) {
        if (actor.weaponSocket.parent !== actor.leftHandBone) {
          actor.leftHandBone.add(actor.weaponSocket);
        }
        actor.weaponSocket.position.copy(BOW_GRIP_LOCAL_POS).multiplyScalar(invS);
      } else {
        if (actor.rightHandBone && actor.weaponSocket.parent !== actor.rightHandBone) {
          actor.rightHandBone.add(actor.weaponSocket);
        }
        actor.weaponSocket.position.copy(FIREARM_SOCKET_POS).multiplyScalar(invS);
        actor.weaponSocket.rotation.copy(FIREARM_SOCKET_ROT);
      }
    }

    // Normalize body material tint to pure 0xffffff so genuine PBR textures (Talia white hazmat + teal gloves,
    // Marcus SWAT uniform, Elena dark leather/gold breacher, Leo matte stealth, Jax urban camo) never darken!
    for (let i = 0; i < actor.meshes.length; i++) {
      const sm = actor.meshes[i];
      if (!sm.visible) continue;
      const baseRef = sm.material as THREE.MeshStandardMaterial;
      if (!baseRef?.isMeshStandardMaterial) continue;
      const matKey = `surv_pbr_${profile.id}_${sm.name}_${i}`;
      const pbrMat = this.getOrCreateArchetypeMaterial(baseRef, matKey, (m) => {
        m.color.setHex(0xffffff);
        if (!m.roughnessMap) {
          m.roughness = Math.max(m.roughness ?? 0.74, 0.7);
          m.metalness = Math.min(m.metalness ?? 0.1, 0.16);
        }
        // Fix Talia's Ch11_body alphaMode=BLEND export artifact causing hood forehead bleed
        if (profile.id === 'talia' && m.transparent) {
          m.alphaTest = 0.5;
          m.transparent = false;
          m.depthWrite = true;
        }
        m.emissive.setHex(0x000000);
        m.emissiveIntensity = 0.0;
      });
      sm.material = pbrMat;
      actor.baseMaterials[i] = pbrMat;
      actor.materialKeys[i] = matKey;
    }

    const spineBone = actor.spine2Bone;
    const leftForearm = actor.leftForeArmBone;
    // Elena's unscaled mesh is ~0.78x Marcus's before her 1.24x modelScale -> scale local attachment dims cleanly!
    const localUnit = profile.id === 'elena' ? 0.80 : 1.0;

    // 1. Snug Muted Dirty-Gauze Bite Bandage flush on left wrist cuff (signature FALSE POSITIVE hook, zero sleeve clipping!)
    if (leftForearm) {
      const invS = 1 / Math.max(0.1, s);
      const wristLen = actor.leftHandBone ? actor.leftHandBone.position.y : 0.25 * localUnit;
      const wristY = Math.max(0.06, wristLen - 0.042 * invS);
      const bandageKey = `survivor_bandage_wrist_v2_${profile.id}`;
      const bandageGeom = this.getOrCreateAttachmentGeometry(bandageKey, () =>
        xformGeom(
          new THREE.CylinderGeometry(0.036 * invS, 0.035 * invS, 0.065 * invS, 10),
          0,
          wristY,
          0
        )
      );
      const bandageMat = this.getOrCreateAttachmentMaterial('survivor_bandage_gauze_v2', {
        color: 0x9e9082,
        emissive: 0x5c0d0d,
        emissiveIntensity: 0.08,
        roughness: 0.92,
        metalness: 0.0
      });
      const bandage = new THREE.Mesh(bandageGeom, bandageMat);
      bandage.name = 'bite_bandage';
      bandage.castShadow = false;
      bandage.receiveShadow = false;
      leftForearm.add(bandage);
    }

    // 2. Role-Distinct Meter-Scale Survivor Kit on Spine2 (1 merged vertex-colored mesh, castShadow = false!)
    if (spineBone) {
      const kitStyle = profile.visual.kitStyle;
      const geomKey = `survivor_kit_m_v4_${profile.id}`;
      const kitGeom = this.getOrCreateAttachmentGeometry(geomKey, () => {
        const parts: THREE.BufferGeometry[] = [];
        if (kitStyle === 'recon') {
          // Marcus: Tactical shoulder radio handset + whip antenna + compact assault pack
          parts.push(
            xformGeom(new THREE.BoxGeometry(0.16, 0.22, 0.068), 0, 0.04, -0.145, 0, 0, 0, 0x2c3640),
            xformGeom(new THREE.BoxGeometry(0.14, 0.08, 0.036), 0, -0.02, -0.19, 0, 0, 0, 0x1e242a),
            xformGeom(new THREE.BoxGeometry(0.045, 0.095, 0.035), -0.095, 0.145, -0.12, 0, 0, 0, 0x1c2024),
            xformGeom(new THREE.CylinderGeometry(0.0045, 0.006, 0.28, 6), -0.105, 0.29, -0.125, -0.12, 0, 0.06, 0x181b1f),
            xformGeom(new THREE.BoxGeometry(0.085, 0.022, 0.012), 0, 0.11, -0.185, 0, 0, 0, 0xc9a24b)
          );
        } else if (kitStyle === 'cbrn') {
          // Elena: Compact twin CBRN containment tanks tightened flush against Eve's back!
          const u = localUnit;
          parts.push(
            xformGeom(new THREE.BoxGeometry(0.13 * u, 0.18 * u, 0.030 * u), 0, 0.05 * u, -0.092 * u, 0, 0, 0, 0x252d34),
            xformGeom(new THREE.CylinderGeometry(0.031 * u, 0.031 * u, 0.20 * u, 10), -0.040 * u, 0.055 * u, -0.122 * u, 0, 0, 0, 0x354049),
            xformGeom(new THREE.CylinderGeometry(0.031 * u, 0.031 * u, 0.20 * u, 10), 0.040 * u, 0.055 * u, -0.122 * u, 0, 0, 0, 0x354049),
            xformGeom(new THREE.CylinderGeometry(0.033 * u, 0.033 * u, 0.034 * u, 10), -0.040 * u, 0.108 * u, -0.122 * u, 0, 0, 0, 0xc49c24),
            xformGeom(new THREE.CylinderGeometry(0.033 * u, 0.033 * u, 0.034 * u, 10), 0.040 * u, 0.108 * u, -0.122 * u, 0, 0, 0, 0xc49c24),
            xformGeom(new THREE.CylinderGeometry(0.011 * u, 0.011 * u, 0.028 * u, 8), -0.040 * u, 0.165 * u, -0.122 * u, 0, 0, 0, 0x7d868e),
            xformGeom(new THREE.CylinderGeometry(0.011 * u, 0.011 * u, 0.028 * u, 8), 0.040 * u, 0.165 * u, -0.122 * u, 0, 0, 0, 0x7d868e)
          );
        } else if (kitStyle === 'stealth') {
          // Leo: Angled composite carbon arrow quiver + fletched carbon arrows over RIGHT shoulder (-X in Mixamo Spine2!)
          parts.push(
            xformGeom(new THREE.CylinderGeometry(0.038, 0.030, 0.42, 8), -0.085, 0.09, -0.145, 0, 0, 0.34, 0x20252c),
            xformGeom(new THREE.CylinderGeometry(0.041, 0.041, 0.028, 8), -0.145, 0.26, -0.145, 0, 0, 0.34, 0x6f93b0),
            xformGeom(new THREE.CylinderGeometry(0.0045, 0.0045, 0.12, 6), -0.16, 0.32, -0.14, 0, 0, 0.34, 0x16191e),
            xformGeom(new THREE.CylinderGeometry(0.0045, 0.0045, 0.12, 6), -0.18, 0.31, -0.155, 0, 0, 0.34, 0x16191e),
            xformGeom(new THREE.BoxGeometry(0.016, 0.036, 0.004), -0.175, 0.365, -0.14, 0, 0, 0.34, 0x3ba8c4),
            xformGeom(new THREE.BoxGeometry(0.016, 0.036, 0.004), -0.195, 0.355, -0.155, 0, 0, 0.34, 0x3ba8c4)
          );
        } else if (kitStyle === 'medic') {
          // Dr. Talia: Sleek muted clinical slate/ivory trauma pouch flush against back + compact teal bio-vials
          parts.push(
            xformGeom(new THREE.BoxGeometry(0.145, 0.185, 0.050), 0, 0.048, -0.124, 0, 0, 0, 0xb8c0c8),
            xformGeom(new THREE.BoxGeometry(0.150, 0.048, 0.054), 0, 0.122, -0.126, 0, 0, 0, 0x3d4852),
            xformGeom(new THREE.BoxGeometry(0.120, 0.064, 0.022), 0, -0.012, -0.154, 0, 0, 0, 0x8e99a4),
            xformGeom(new THREE.BoxGeometry(0.056, 0.016, 0.008), 0, 0.055, -0.151, 0, 0, 0, 0x9e2a24),
            xformGeom(new THREE.BoxGeometry(0.016, 0.056, 0.008), 0, 0.055, -0.151, 0, 0, 0, 0x9e2a24),
            xformGeom(new THREE.CylinderGeometry(0.013, 0.013, 0.082, 8), -0.082, 0.055, -0.128, 0, 0, 0, 0x2b7e7e),
            xformGeom(new THREE.CylinderGeometry(0.013, 0.013, 0.082, 8), 0.082, 0.055, -0.128, 0, 0, 0, 0x2b7e7e),
            xformGeom(new THREE.CylinderGeometry(0.0145, 0.0145, 0.016, 8), -0.082, 0.100, -0.128, 0, 0, 0, 0x525c66),
            xformGeom(new THREE.CylinderGeometry(0.0145, 0.0145, 0.016, 8), 0.082, 0.100, -0.128, 0, 0, 0, 0x525c66)
          );
        } else {
          // Jax: Heavy safety-orange trimmed EOD ballistic blast collar neatly resting on upper shoulders + EOD pack
          parts.push(
            xformGeom(new THREE.TorusGeometry(0.155, 0.028, 8, 16), 0, 0.135, -0.015, Math.PI / 2 + 0.18, 0, 0, 0x34312d),
            xformGeom(new THREE.TorusGeometry(0.160, 0.0085, 6, 16), 0, 0.134, -0.015, Math.PI / 2 + 0.18, 0, 0, 0xe67e22),
            xformGeom(new THREE.BoxGeometry(0.21, 0.24, 0.082), 0, 0.05, -0.155, 0, 0, 0, 0x383532),
            xformGeom(new THREE.BoxGeometry(0.17, 0.026, 0.014), 0, 0.11, -0.20, 0, 0, 0, 0xe67e22)
          );
        }
        return mergeAndDispose(parts);
      });

      const kitMat = this.getOrCreateAttachmentMaterial('survivor_kit_shared_m', {
        color: 0xffffff,
        vertexColors: true,
        roughness: 0.80,
        metalness: 0.12
      });
      const kitMesh = new THREE.Mesh(kitGeom, kitMat);
      kitMesh.name = `kit_${profile.id}`;
      kitMesh.castShadow = false;
      kitMesh.receiveShadow = false;
      spineBone.add(kitMesh);
    }
  }

  /**
   * Purge Corps tactical equipment (meter-scale):
   * - Dark Aegis material tinting preserving full realistic fabric/armor texture detail (never muddy black!)
   * - Commander Vance ("The Warden"): dark obsidian-gunmetal baked Vanguard armor + glowing crimson visor + armored thermal vents
   * - Patrol Trooper: clean dark Aegis tint + subtle emissive amber accent (ZERO floating clipping visor mesh -> -1 DC!)
   * - Breacher / Shield / Watchman: glowing Aegis tactical visor strip on headBone
   * - 1-DC merged weapon in 1:1 `weaponSocket` + exact `muzzleObj` handle for Watchman sniper laser & gunfire tracers
   * - Dead-vertical steel Ballistic Shield on `hipsBone` pivot for Shield Enforcer + right-notch pistol aim
   */
  public decorateHumanEnemy(actor: RiggedActorInstance, spec: HumanSpec): HumanDecorationResult {
    // 1. Apply Purge Corps class materials
    if (spec.id === 'warden') {
      // Commander Vance ("The Warden"): dark obsidian Aegis baked Vanguard armor + glowing crimson visor!
      const bakedTex = this.getOrBakeTacticalAlbedoTexture(actor.sourceDiffuseMap, WARDEN_ARMOR_PALETTE);
      for (let i = 0; i < actor.meshes.length; i++) {
        const sm = actor.meshes[i];
        if (!sm.visible) continue;
        const isVisorSubmesh = sm.name.toLowerCase().includes('visor');
        if (isVisorSubmesh) {
          const visorMat = this.getOrCreateVisorMaterial(
            sm.material as THREE.MeshStandardMaterial,
            WARDEN_ARMOR_PALETTE.visorHex,
            WARDEN_ARMOR_PALETTE.visorEmissive
          );
          sm.material = visorMat;
          actor.baseMaterials[i] = visorMat;
          actor.materialKeys[i] = 'warden_visor';
          continue;
        }
        const matKey = `warden_body_${bakedTex ? 't1' : 't0'}`;
        const bodyMat = this.getOrCreateArchetypeMaterial(sm.material as THREE.MeshStandardMaterial, matKey, (m) => {
          if (bakedTex) {
            m.map = bakedTex;
            m.color.setHex(0xffffff);
          } else {
            m.color.setHex(WARDEN_ARMOR_PALETTE.armorHex);
          }
          m.roughness = WARDEN_ARMOR_PALETTE.roughness;
          m.metalness = WARDEN_ARMOR_PALETTE.metalness;
          m.emissive.setHex(0x000000);
          m.emissiveIntensity = 0.0;
        });
        sm.material = bodyMat;
        actor.baseMaterials[i] = bodyMat;
        actor.materialKeys[i] = matKey;
      }
    } else {
      // Non-boss Purge Corps troopers: dark Aegis tinting keeping realistic fabric & armor grain clearly visible!
      for (let i = 0; i < actor.meshes.length; i++) {
        const sm = actor.meshes[i];
        if (!sm.visible) continue;
        const origMat = sm.material as THREE.MeshStandardMaterial;
        if (!origMat?.isMeshStandardMaterial) continue;
        const isTrooperHead = spec.id === 'trooper' && sm.name.toLowerCase().includes('head');
        const matKey = `purge_${spec.id}_${origMat.name || sm.name}_${spec.armorTint.toString(16)}`;
        const purgeMat = this.getOrCreateArchetypeMaterial(origMat, matKey, (m) => {
          m.color.setHex(spec.armorTint);
          if (!m.roughnessMap) {
            m.roughness = Math.max(m.roughness ?? 0.78, 0.76);
            m.metalness = Math.min(m.metalness ?? 0.14, 0.22);
          }
          if (spec.id === 'trooper') {
            // Subtle Aegis amber accent directly on goggles/armor — eliminates floating clipping visor mesh (-1 DC/trooper!)
            m.emissive.setHex(isTrooperHead ? 0x5c3606 : 0x261704);
            m.emissiveIntensity = isTrooperHead ? 0.22 : 0.10;
          } else {
            m.emissive.setHex(0x000000);
            m.emissiveIntensity = 0.0;
          }
        });
        sm.material = purgeMat;
        actor.baseMaterials[i] = purgeMat;
        actor.materialKeys[i] = matKey;
      }

      // Glowing Aegis tactical visor strip for Breacher / Shield / Watchman (Trooper uses built-in SWAT goggles -> 0 clip, -1 DC!)
      if (actor.headBone && spec.id !== 'trooper') {
        const visorGeomKey = spec.id === 'watchman' ? 'purge_visor_sniper_m' : 'purge_visor_goggle_m';
        const visorGeom = this.getOrCreateAttachmentGeometry(visorGeomKey, () => {
          if (spec.id === 'watchman') {
            // Sleek crimson optical sniper rangefinder visor over right eye + goggle band
            return mergeAndDispose([
              xformGeom(new THREE.BoxGeometry(0.115, 0.028, 0.022), 0, 0.105, 0.108, 0, 0, 0),
              xformGeom(new THREE.CylinderGeometry(0.015, 0.015, 0.032, 8), -0.032, 0.105, 0.122, Math.PI / 2, 0, 0)
            ]);
          }
          // Contoured glowing tactical ballistic goggle visor across eyes
          return xformGeom(new THREE.BoxGeometry(0.125, 0.034, 0.026), 0, 0.102, 0.112, 0, 0, 0);
        });
        const visorMat = this.getOrCreateVisorMaterial(null, spec.visorColor, 1.75);
        const visorMesh = new THREE.Mesh(visorGeom, visorMat);
        visorMesh.name = 'purge_visor_accent';
        visorMesh.castShadow = false;
        visorMesh.receiveShadow = false;
        actor.headBone.add(visorMesh);
      }
    }

    // 2. Equip realistic 1-DC weapon into 1:1 RightHand weaponSocket + capture muzzle Object3D
    let muzzleObj: THREE.Object3D | undefined;
    if (actor.weaponSocket) {
      const weaponId: WorldWeaponModelId =
        spec.id === 'breacher'
          ? 'benelli_m4'
          : spec.id === 'shield'
          ? 'glock17_sup'
          : spec.id === 'watchman'
          ? 'remington_700'
          : 'm4a1';
      const wModel = this.buildWeaponModel(weaponId);
      actor.weaponSocket.add(wModel);
      muzzleObj = wModel.getObjectByName('muzzle') ?? undefined;
      if (spec.hasShield) {
        const invS = 1 / Math.max(0.1, actor.baseScale);
        actor.weaponSocket.position.copy(SHIELD_GLOCK_SOCKET_POS).multiplyScalar(invS);
        actor.weaponSocket.rotation.copy(SHIELD_GLOCK_SOCKET_ROT);
      }
    }

    // 3. Ballistic Shield Enforcer: dead-vertical steel ballistic shield via hipsBone pivot (zero thigh/hand/pistol clipping!)
    let shieldMesh: THREE.Mesh | undefined;
    const shieldParent = actor.hipsBone ?? actor.spine2Bone;
    if (spec.hasShield && shieldParent) {
      actor.hasShield = true;
      const shieldGeom = this.getOrCreateAttachmentGeometry('purge_ballistic_shield_m_v2', () =>
        mergeAndDispose([
          // Main heavy ballistic steel plate (0.54m wide x 1.04m tall -> leaves lower shins <0.52m visibly exposed!)
          xformGeom(new THREE.BoxGeometry(0.54, 1.04, 0.048), 0, 0, 0, 0, 0, 0, 0x1e242c),
          // Chamfered armored side wings & beveled top/bottom ballistic lips
          xformGeom(new THREE.BoxGeometry(0.088, 0.96, 0.042), -0.292, 0, -0.026, 0, 0.38, 0, 0x262d36),
          xformGeom(new THREE.BoxGeometry(0.088, 0.96, 0.042), 0.292, 0, -0.026, 0, -0.38, 0, 0x262d36),
          xformGeom(new THREE.BoxGeometry(0.50, 0.055, 0.036), 0, 0.528, -0.012, 0.34, 0, 0, 0x2a323c),
          xformGeom(new THREE.BoxGeometry(0.50, 0.055, 0.036), 0, -0.528, -0.012, -0.34, 0, 0, 0x2a323c),
          // Recessed ballistic polycarbonate viewport frame + dark tinted glass slit
          xformGeom(new THREE.BoxGeometry(0.34, 0.14, 0.056), 0, 0.32, 0.008, 0, 0, 0, 0x14181e),
          xformGeom(new THREE.BoxGeometry(0.26, 0.08, 0.062), 0, 0.32, 0.011, 0, 0, 0, 0x2d586e),
          // High-visibility Aegis containment hazard accent bar across front
          xformGeom(new THREE.BoxGeometry(0.44, 0.048, 0.012), 0, 0.16, 0.029, 0, 0, 0, 0xd49b24),
          // Rear horizontal forearm brace handle strictly behind back face (zero front-face bleed!)
          xformGeom(new THREE.BoxGeometry(0.20, 0.042, 0.042), 0.04, 0.04, -0.058, 0, 0, 0, 0x2c3238)
        ])
      );
      const shieldMat = this.getOrCreateAttachmentMaterial('purge_ballistic_shield_m', {
        color: 0xffffff,
        vertexColors: true,
        roughness: 0.46,
        metalness: 0.68
      });
      // Zero-DC pivot keeps shield dead-vertical in actor space while letting HumanSquadAI animate shieldMesh.rotation.y on shin-stagger!
      const shieldPivot = new THREE.Group();
      shieldPivot.name = 'ballistic_shield_pivot';
      const invS = 1 / Math.max(0.1, actor.baseScale);
      shieldPivot.scale.setScalar(invS);
      shieldPivot.position.set(0.32, 0.10, 0.32);
      shieldPivot.rotation.set(0.24, 0.70, -0.03);
      shieldParent.add(shieldPivot);
      actor.shieldPivot = shieldPivot;

      shieldMesh = new THREE.Mesh(shieldGeom, shieldMat);
      shieldMesh.name = 'ballistic_shield';
      shieldMesh.castShadow = false;
      shieldMesh.receiveShadow = false;
      shieldMesh.position.set(0, 0, 0);
      shieldMesh.rotation.set(0, 0, 0);
      shieldPivot.add(shieldMesh);
    }

    // 4. Commander Vance ("The Warden"): sleek armored dorsal thermal radiator manifolds + glowing core slats
    let ventMesh: THREE.Mesh | undefined;
    if (spec.isBoss && actor.spine2Bone) {
      const housingGeom = this.getOrCreateAttachmentGeometry('warden_vent_housing_m', () =>
        mergeAndDispose([
          // Dark gunmetal armored dorsal backpack manifold + angled twin exhaust shrouds
          xformGeom(new THREE.BoxGeometry(0.26, 0.24, 0.095), 0, 0.05, -0.155, 0, 0, 0, 0x222730),
          xformGeom(new THREE.BoxGeometry(0.075, 0.24, 0.085), -0.145, 0.14, -0.15, -0.14, 0, 0.16, 0x2a303a),
          xformGeom(new THREE.BoxGeometry(0.075, 0.24, 0.085), 0.145, 0.14, -0.15, -0.14, 0, -0.16, 0x2a303a),
          // Top exhaust cap collars
          xformGeom(new THREE.BoxGeometry(0.088, 0.028, 0.096), -0.165, 0.265, -0.168, -0.14, 0, 0.16, 0x16191f),
          xformGeom(new THREE.BoxGeometry(0.088, 0.028, 0.096), 0.165, 0.265, -0.168, -0.14, 0, -0.16, 0x16191f)
        ])
      );
      const housingMat = this.getOrCreateAttachmentMaterial('warden_vent_housing_m', {
        color: 0xffffff,
        vertexColors: true,
        roughness: 0.42,
        metalness: 0.65
      });
      const housingMesh = new THREE.Mesh(housingGeom, housingMat);
      housingMesh.name = 'warden_vent_housing';
      housingMesh.castShadow = false;
      housingMesh.receiveShadow = false;
      actor.spine2Bone.add(housingMesh);

      const coreGeom = this.getOrCreateAttachmentGeometry('warden_vent_cores_m', () =>
        mergeAndDispose([
          // Recessed molten-orange thermal radiator grilles inside the twin exhaust manifolds
          xformGeom(new THREE.CylinderGeometry(0.028, 0.030, 0.20, 8), -0.148, 0.145, -0.172, -0.14, 0, 0.16),
          xformGeom(new THREE.CylinderGeometry(0.028, 0.030, 0.20, 8), 0.148, 0.145, -0.172, -0.14, 0, -0.16),
          xformGeom(new THREE.BoxGeometry(0.16, 0.045, 0.028), 0, 0.06, -0.205, 0, 0, 0)
        ])
      );
      // Dedicated per-boss emissive material (only 1 Warden spawns at a time) for smooth overheat flare animation!
      const coreMat = new THREE.MeshStandardMaterial({
        color: 0x4a2216,
        emissive: 0x8a1e08,
        emissiveIntensity: 0.65,
        roughness: 0.34,
        metalness: 0.35
      });
      ventMesh = new THREE.Mesh(coreGeom, coreMat);
      ventMesh.name = 'warden_vents';
      ventMesh.castShadow = false;
      ventMesh.receiveShadow = false;
      actor.spine2Bone.add(ventMesh);
      actor.ventMesh = ventMesh;
      actor.ventCoreMesh = ventMesh;
    }

    let laserLine: THREE.Mesh | undefined;
    if (spec.hasLaserSight) {
      // Per-sniper cloned material so lock-on telegraph pulsing never overwrites another Watchman; geometry is shared!
      const laserMat = this.sharedLaserMat.clone();
      laserMat.userData.sharedMaterial = false;
      laserLine = new THREE.Mesh(this.sharedLaserGeom, laserMat);
      laserLine.name = 'watchman_laser_beam';
      laserLine.castShadow = false;
      laserLine.receiveShadow = false;
      laserLine.frustumCulled = false;
      actor.root.add(laserLine);
    }

    return { laserLine, shieldMesh, ventMesh, muzzleObj };
  }

  /**
   * Minimal draw-call-budgeted Infected Horror Accents (meter-scale):
   * - Shambler, Rabid Sprinter, Armored Brute: 0 extra meshes (genuine distinct Mixamo horror GLBs in 1-2 DC!)
   * - Bio-Spitter (`Parasite_L_Starkie`): rich toxic-green corrosive sac tucked cleanly into its split ribcage maw (+1 DC; 2 DC total!)
   * - Night Stalker (`Yaku_J_Ignite`): pale-cyan predator eyes flush in eye sockets (+1 DC; `yifu` culled -> 2 DC total!)
   * - Specimen-0 Boss (`Maw_J_Laygo`): subtle glowing crimson dorsal spine weakpoint nodes for Phase-2 (+1 DC, 2 DC total!)
   */
  public decorateZombie(actor: RiggedActorInstance, spec: ZombieSpec): void {
    if (spec.id === 'shambler' || spec.id === 'sprinter' || spec.id === 'brute') {
      return;
    }

    if (spec.id === 'spitter' && actor.spine2Bone) {
      // Rich toxic-green corrosive acid sac tucked cleanly into Parasite_L_Starkie's split ribcage maw (no ACES white-out!)
      const geom = this.getOrCreateAttachmentGeometry('zombie_spitter_sac_v2', () =>
        mergeAndDispose([
          xformGeom(new THREE.SphereGeometry(0.082, 10, 8), 0, 0.085, 0.095, 0, 0, 0, 0x5ac422),
          xformGeom(new THREE.SphereGeometry(0.056, 8, 6), -0.052, 0.055, 0.088, 0, 0, 0, 0x429c16),
          xformGeom(new THREE.SphereGeometry(0.056, 8, 6), 0.052, 0.055, 0.088, 0, 0, 0, 0x429c16),
          xformGeom(new THREE.SphereGeometry(0.048, 8, 6), 0, 0.165, 0.112, 0, 0, 0, 0x78d832)
        ])
      );
      const mat = this.getOrCreateAttachmentMaterial('zombie_spitter_sac_v2', {
        color: 0xffffff,
        vertexColors: true,
        emissive: 0x3da814,
        emissiveIntensity: 0.50,
        roughness: 0.28,
        metalness: 0.04
      });
      const mesh = new THREE.Mesh(geom, mat);
      mesh.name = 'spitter_acid_sac';
      mesh.castShadow = false;
      mesh.receiveShadow = false;
      actor.spine2Bone.add(mesh);
      return;
    }

    if (spec.id === 'stalker' && actor.headBone) {
      // Pale-cyan predator eye pinpoints tucked cleanly inside Yaku_J_Ignite's eye sockets
      const geom = this.getOrCreateAttachmentGeometry('zombie_stalker_eyes_v3', () =>
        mergeAndDispose([
          xformGeom(new THREE.SphereGeometry(0.014, 6, 6), -0.031, 0.052, 0.148, 0, 0, 0, 0x8ce8ff),
          xformGeom(new THREE.SphereGeometry(0.014, 6, 6), 0.031, 0.052, 0.148, 0, 0, 0, 0x8ce8ff)
        ])
      );
      const mat = this.getOrCreateAttachmentMaterial('zombie_stalker_eyes_m', {
        color: 0xffffff,
        vertexColors: true,
        emissive: 0x58d4ff,
        emissiveIntensity: 1.6,
        roughness: 0.25,
        metalness: 0.05
      });
      const mesh = new THREE.Mesh(geom, mat);
      mesh.name = 'stalker_eyes';
      mesh.castShadow = false;
      mesh.receiveShadow = false;
      actor.headBone.add(mesh);
      return;
    }

    if (spec.id === 'specimen0' && actor.spine2Bone) {
      // Subtle glowing crimson bio-luminescent dorsal spine nodes along Maw_J_Laygo's back (ignite bright in Phase-2!)
      const geom = this.getOrCreateAttachmentGeometry('zombie_specimen0_nodes_m', () =>
        mergeAndDispose([
          xformGeom(new THREE.SphereGeometry(0.072, 10, 8), 0, 0.16, -0.17, 0, 0, 0, 0xff3b28),
          xformGeom(new THREE.SphereGeometry(0.058, 8, 6), -0.085, 0.12, -0.155, 0, 0, 0, 0xd82228),
          xformGeom(new THREE.SphereGeometry(0.058, 8, 6), 0.085, 0.12, -0.155, 0, 0, 0, 0xd82228),
          xformGeom(new THREE.SphereGeometry(0.056, 8, 6), 0, 0.04, -0.175, 0, 0, 0, 0xff3b28),
          xformGeom(new THREE.SphereGeometry(0.046, 8, 6), 0, -0.06, -0.165, 0, 0, 0, 0xd82228)
        ])
      );
      const mat = this.getOrCreateAttachmentMaterial('zombie_specimen0_nodes_m', {
        color: 0xffffff,
        vertexColors: true,
        emissive: 0x9c161c,
        emissiveIntensity: 0.85,
        roughness: 0.32,
        metalness: 0.08
      });
      const mesh = new THREE.Mesh(geom, mat);
      mesh.name = 'specimen0_dorsal_nodes';
      mesh.castShadow = false;
      mesh.receiveShadow = false;
      actor.spine2Bone.add(mesh);
    }
  }

  /**
   * Restores cached pre-aim bone quaternions on a rigged actor (delegates to exported `restorePreAimPose`).
   */
  public restorePreAimPose(rig: RiggedActorInstance | null | undefined): void {
    restorePreAimPose(rig);
  }

  /**
   * 100% idempotent tactical pose solver:
   * - Lower-body strafe hip leg-twist (clamped strictly to ±42 deg with Spine counter-rotation)
   * - Grounded low combat slide pose (pelvis lowered cleanly, lead leg extended, trailing knee bent, ALL boots >= 0.08m!)
   * - Tucked mid-air jump/fall leg pose
   * - Upper-body pitch aim adjustment on Spine2 & Head (clamped strictly to [-0.38, +0.38] rad)
   * - Clean two-handed rifle-butt melee bash arc (left hand stays strictly under handguard — ZERO clipping!)
   * - Exact 1:1 world-scale weapon socket alignment, world-upright LeftHand Compound Bow orientation,
   *   and Shield Enforcer dead-vertical ballistic shield (+6cm forward clearance, zero left-arm clip)!
   */
  public applyTacticalAimPose(
    actor: RiggedActorInstance,
    aimPitch: number,
    recoilKick: number,
    isCrouching: boolean,
    meleeSwingProgress = 0,
    loco?: TacticalLocomotionPose
  ): void {
    if (actor.isDeadAnim) {
      restorePreAimPose(actor);
      return;
    }

    // Rock-solid idempotency guard: if mixer.update did not run since the previous call
    // (or mixer.update(0) was invoked externally), restore pre-aim transforms BEFORE re-applying!
    if (actor._aimPoseApplied) {
      restorePreAimPose(actor);
    }

    // Snapshot clean pre-aim bone transforms (zero per-frame heap allocations)
    const pre = actor._preAimQuats;
    if (actor.hipsBone) {
      pre.hipsPos.copy(actor.hipsBone.position);
      pre.hips.copy(actor.hipsBone.quaternion);
    }
    if (actor.spineRootBone) pre.spineRoot.copy(actor.spineRootBone.quaternion);
    if (actor.spineBone) pre.spine.copy(actor.spineBone.quaternion);
    if (actor.spine2Bone) pre.spine2.copy(actor.spine2Bone.quaternion);
    if (actor.headBone) pre.head.copy(actor.headBone.quaternion);
    if (actor.leftShoulderBone) pre.leftShoulder.copy(actor.leftShoulderBone.quaternion);
    if (actor.leftArmBone) pre.leftArm.copy(actor.leftArmBone.quaternion);
    if (actor.leftForeArmBone) pre.leftForeArm.copy(actor.leftForeArmBone.quaternion);
    if (actor.leftHandBone) pre.leftHand.copy(actor.leftHandBone.quaternion);
    if (actor.rightShoulderBone) pre.rightShoulder.copy(actor.rightShoulderBone.quaternion);
    if (actor.rightArmBone) pre.rightArm.copy(actor.rightArmBone.quaternion);
    if (actor.rightForeArmBone) pre.rightForeArm.copy(actor.rightForeArmBone.quaternion);
    if (actor.rightHandBone) pre.rightHand.copy(actor.rightHandBone.quaternion);
    if (actor.leftUpLegBone) pre.leftUpLeg.copy(actor.leftUpLegBone.quaternion);
    if (actor.leftLegBone) pre.leftLeg.copy(actor.leftLegBone.quaternion);
    if (actor.leftFootBone) pre.leftFoot.copy(actor.leftFootBone.quaternion);
    if (actor.rightUpLegBone) pre.rightUpLeg.copy(actor.rightUpLegBone.quaternion);
    if (actor.rightLegBone) pre.rightLeg.copy(actor.rightLegBone.quaternion);
    if (actor.rightFootBone) pre.rightFoot.copy(actor.rightFootBone.quaternion);
    actor._aimPoseApplied = true;

    const invScale = 1 / Math.max(0.1, actor.baseScale || 1.0);
    const isReloading = actor.currentActionName === 'reload';
    const firstChild = actor.weaponSocket ? actor.weaponSocket.children[0] : undefined;
    const isBow = Boolean(firstChild && firstChild.name === 'weapon_compound_bow');
    const isPistol = Boolean(firstChild && firstChild.name === 'weapon_glock17_sup');

    // 1. Dynamic Lower-Body Locomotion Overrides (Strafe Leg-Twist / Grounded Slide / Airborne Jump)
    const slideBlend = loco?.slideBlend ? THREE.MathUtils.clamp(loco.slideBlend, 0, 1) : 0;
    const airborneBlend = loco?.airborneBlend ? THREE.MathUtils.clamp(loco.airborneBlend, 0, 1) : 0;
    const strafeHipYaw = loco?.strafeHipYaw
      ? THREE.MathUtils.clamp(loco.strafeHipYaw, -0.733, 0.733) // strictly <= ±42 deg!
      : 0;

    if (slideBlend > 0.005 && actor.hipsBone) {
      // Verified Grounded Low Combat Slide (ALL 5 survivors keep minFootY >= 0.079m, pelvis cleanly lowered, weapon aimed forward!)
      const sign = (loco?.slideTiltSign ?? 1) < 0 ? -1 : 1;
      const targetHipsY = (actor.restHipsY || 0.94) * 0.5;
      actor.hipsBone.position.y = THREE.MathUtils.lerp(actor.hipsBone.position.y, targetHipsY, slideBlend);

      applyActorSpaceBoneRot(actor.root, actor.hipsBone, -0.24 * slideBlend, -0.22 * sign * slideBlend, -0.08 * sign * slideBlend);
      applyActorSpaceBoneRot(
        actor.root,
        actor.spineRootBone ?? actor.spineBone,
        0.28 * slideBlend,
        0.22 * sign * slideBlend,
        0.08 * sign * slideBlend
      );

      // Lead leg extends cleanly forward skimming above ground; trailing knee tucks bent cleanly above ground!
      const leadUp = sign > 0 ? actor.leftUpLegBone : actor.rightUpLegBone;
      const leadKnee = sign > 0 ? actor.leftLegBone : actor.rightLegBone;
      const leadFoot = sign > 0 ? actor.leftFootBone : actor.rightFootBone;
      const trailUp = sign > 0 ? actor.rightUpLegBone : actor.leftUpLegBone;
      const trailKnee = sign > 0 ? actor.rightLegBone : actor.leftLegBone;
      const trailFoot = sign > 0 ? actor.rightFootBone : actor.leftFootBone;

      applyActorSpaceBoneRot(actor.root, leadUp, -0.92 * slideBlend, 0.16 * sign * slideBlend, 0.08 * sign * slideBlend);
      applyActorSpaceBoneRot(actor.root, leadKnee, 0.22 * slideBlend, 0, 0);
      applyActorSpaceBoneRot(actor.root, leadFoot, -0.28 * slideBlend, 0, 0);

      applyActorSpaceBoneRot(actor.root, trailUp, -0.78 * slideBlend, -0.42 * sign * slideBlend, -0.32 * sign * slideBlend);
      applyActorSpaceBoneRot(actor.root, trailKnee, 1.62 * slideBlend, 0, 0);
      applyActorSpaceBoneRot(actor.root, trailFoot, -0.18 * slideBlend, 0, 0);
    } else {
      // Strafe lower-body hip twist (<= ±42 deg) with exact upper-body counter-rotation so aim stays rock-solid!
      if (Math.abs(strafeHipYaw) > 0.005 && actor.hipsBone) {
        const effStrafe = strafeHipYaw * (1 - airborneBlend * 0.7);
        applyActorSpaceBoneRot(actor.root, actor.hipsBone, 0, effStrafe, 0);
        applyActorSpaceBoneRot(actor.root, actor.spineRootBone ?? actor.spineBone, 0, -effStrafe * 0.55, 0);
        applyActorSpaceBoneRot(actor.root, actor.spine2Bone, 0, -effStrafe * 0.45, 0);
      }

      // Athletic Airborne Jump/Fall Pose (replaces slow-mo mid-air run!)
      if (airborneBlend > 0.005) {
        const upTuck = THREE.MathUtils.clamp((loco?.verticalVel ?? 0) / 6.2, -0.5, 1.0);
        applyActorSpaceBoneRot(actor.root, actor.spineRootBone ?? actor.spineBone, 0.10 * airborneBlend, 0, 0);
        applyActorSpaceBoneRot(actor.root, actor.leftUpLegBone, -(0.68 + upTuck * 0.22) * airborneBlend, 0.08 * airborneBlend, 0);
        applyActorSpaceBoneRot(actor.root, actor.leftLegBone, (1.10 + upTuck * 0.22) * airborneBlend, 0, 0);
        applyActorSpaceBoneRot(actor.root, actor.leftFootBone, 0.24 * airborneBlend, 0, 0);
        applyActorSpaceBoneRot(actor.root, actor.rightUpLegBone, (0.12 - upTuck * 0.14) * airborneBlend, -0.06 * airborneBlend, 0);
        applyActorSpaceBoneRot(actor.root, actor.rightLegBone, (0.56 + upTuck * 0.16) * airborneBlend, 0, 0);
        applyActorSpaceBoneRot(actor.root, actor.rightFootBone, 0.28 * airborneBlend, 0, 0);
      }
    }

    const safePitch = Number.isFinite(aimPitch) ? aimPitch : 0;
    const safeRecoil = Number.isFinite(recoilKick) ? THREE.MathUtils.clamp(recoilKick, 0, 0.35) : 0;
    const p = THREE.MathUtils.clamp(safePitch, -0.68, 0.68);
    // Strict [-0.38, +0.38] rad clamp makes backward 180-degree spine bend mathematically impossible!
    const spinePitchDelta = THREE.MathUtils.clamp(-p * 0.42 - safeRecoil * 0.22, -0.38, 0.38);
    const headPitchDelta = THREE.MathUtils.clamp(-p * 0.28, -0.38, 0.38);

    if (
      actor.spineBone &&
      isCrouching &&
      slideBlend < 0.2 &&
      actor.currentActionName !== 'crouch' &&
      actor.currentActionName !== 'crouch_idle'
    ) {
      actor.spineBone.rotation.x += 0.14;
    }

    if (actor.spine2Bone && !isReloading) {
      // Additive pitch tilt + subtle -Y trim so weapon aims dead-center toward +Z target
      actor.spine2Bone.rotation.x += spinePitchDelta;
      if (
        actor.currentActionName === 'idle' ||
        actor.currentActionName === 'walk' ||
        actor.currentActionName === 'run'
      ) {
        actor.spine2Bone.rotation.y -= 0.14;
      }
    }

    if (actor.headBone && !isReloading) {
      actor.headBone.rotation.x += headPitchDelta;
    }

    // Coordinated Two-Handed Rifle-Butt Melee Bash Arc (left hand stays strictly under handguard — ZERO M4A1 clipping!)
    const meleeSwing = Number.isFinite(meleeSwingProgress) ? THREE.MathUtils.clamp(meleeSwingProgress, 0, 1) : 0;
    if (meleeSwing > 0.001) {
      if (isBow || isPistol) {
        applyActorSpaceBoneRot(actor.root, actor.spine2Bone, meleeSwing * 0.16, meleeSwing * 0.38, 0);
        applyActorSpaceBoneRot(actor.root, actor.rightArmBone, -meleeSwing * 0.38, meleeSwing * 0.42, 0);
        applyActorSpaceBoneRot(actor.root, actor.rightForeArmBone, -meleeSwing * 0.18, meleeSwing * 0.24, 0);
      } else {
        // Verified FK two-handed horizontal cross-body rifle-butt bash: BOTH arms move in lockstep!
        applyActorSpaceBoneRot(actor.root, actor.spine2Bone, meleeSwing * 0.14, meleeSwing * 0.44, 0);
        applyActorSpaceBoneRot(actor.root, actor.rightArmBone, -meleeSwing * 0.16, meleeSwing * 0.18, meleeSwing * 0.12);
        applyActorSpaceBoneRot(actor.root, actor.rightForeArmBone, -meleeSwing * 0.06, meleeSwing * 0.12, 0);
        applyActorSpaceBoneRot(actor.root, actor.leftArmBone, -meleeSwing * 0.24, meleeSwing * 0.36, -meleeSwing * 0.04);
        applyActorSpaceBoneRot(actor.root, actor.leftForeArmBone, -meleeSwing * 0.06, meleeSwing * 0.24, 0);
      }
    }

    // Shield Enforcer: keep left arm/forearm/gloved hand gripping cleanly behind the rear shield brace across idle/walk/run/reload,
    // right arm + Glock cleanly at right firing notch, and lock shieldPivot dead-vertical with ZERO fingertip poke-through!
    if (actor.hasShield) {
      const isLocomotion = actor.currentActionName === 'walk' || actor.currentActionName === 'run';
      if (actor.leftArmBone) {
        actor.leftArmBone.rotation.x -= 0.16;
        actor.leftArmBone.rotation.y += 0.54;
        actor.leftArmBone.rotation.z -= 0.76;
      }
      // Pull left arm & forearm cleanly onto the rear brace (cancels Human_Walk's +19cm forward arm reach!)
      applyActorSpaceBoneRot(
        actor.root,
        actor.leftArmBone,
        isLocomotion ? 0.24 : 0.04,
        isLocomotion ? 0.14 : 0.04,
        0
      );
      applyActorSpaceBoneRot(
        actor.root,
        actor.leftForeArmBone,
        isLocomotion ? 0.14 : 0.04,
        isLocomotion ? -0.26 : -0.06,
        0
      );
      if (actor.leftHandBone) {
        // Curl gloved wrist gently onto the horizontal rear grip bar
        actor.leftHandBone.rotation.x += 0.16;
      }
      if (!isReloading) {
        if (actor.rightArmBone) {
          actor.rightArmBone.rotation.x += 0.20;
        }
        if (actor.rightForeArmBone) {
          actor.rightForeArmBone.rotation.z += 0.55;
        }
      }

      if (actor.shieldPivot && actor.shieldPivot.parent) {
        actor.root.updateWorldMatrix(false, false);
        actor.shieldPivot.parent.updateWorldMatrix(true, false);
        // Scale shield offset cleanly with actor scale (1.06 -> 1.16) + 0.03m forward clearance -> ZERO fingertip poke-through!
        const shieldRatio = THREE.MathUtils.clamp((actor.baseScale || 1.06) / 1.06, 0.92, 1.25);
        _shieldDesiredMat
          .makeTranslation(0.11 * shieldRatio, 1.10 * shieldRatio, 0.62 * shieldRatio)
          .premultiply(actor.root.matrixWorld);
        _shieldParentInv.copy(actor.shieldPivot.parent.matrixWorld).invert();
        _shieldLocalMat.multiplyMatrices(_shieldParentInv, _shieldDesiredMat);
        _shieldLocalMat.decompose(_shieldPos, _shieldQuat, _shieldScale);
        actor.shieldPivot.position.copy(_shieldPos);
        actor.shieldPivot.quaternion.copy(_shieldQuat);
        actor.shieldPivot.scale.copy(_shieldScale);
      }
    } else if (isPistol && !isReloading && actor.leftArmBone && actor.leftForeArmBone) {
      // Suppressed Glock-17 two-handed pistol hold: support hand cleanly under grip frame
      actor.leftArmBone.rotation.y += 0.60;
      actor.leftArmBone.rotation.z -= 0.40;
      actor.leftForeArmBone.rotation.z += 0.80;
    } else if (isBow && !isReloading && actor.currentActionName !== 'bow' && actor.leftHandBone) {
      // Rotate Leo's bow-holding wrist slightly inward so his left fingers wrap vertically around the riser grip
      actor.leftHandBone.rotation.y += 0.35;
    }

    // Keep Compound Bow cleanly in LeftHand (vertical upright archer grip!) and firearms cleanly in RightHand
    // at absolute 1:1 world-meter scale (NEVER .multiplyScalar() on weaponSocket.scale!)
    if (actor.weaponSocket && actor.rightHandBone && actor.leftHandBone) {
      actor.weaponSocket.scale.set(invScale, invScale, invScale);
      if (firstChild) {
        firstChild.scale.set(1, 1, 1);
      }
      if (isBow) {
        if (actor.weaponSocket.parent !== actor.leftHandBone) {
          actor.leftHandBone.add(actor.weaponSocket);
        }
        actor.weaponSocket.position.copy(BOW_GRIP_LOCAL_POS).multiplyScalar(invScale);

        // Solve exact world-upright actor-space orientation AFTER spine & arm poses so the curved riser & brass cams
        // sit vertically upright in front of Leo and the nocked arrow points straight forward along his gaze (+Z)!
        actor.root.updateWorldMatrix(false, false);
        actor.leftHandBone.updateWorldMatrix(true, false);
        actor.root.getWorldQuaternion(_bowRootWorldQ);
        actor.leftHandBone.getWorldQuaternion(_bowHandWorldQ);
        const bowPitch = THREE.MathUtils.clamp(-p * 0.65, -0.38, 0.38);
        const bowCant = actor.currentActionName === 'bow' ? -0.10 : 0.0;
        _bowAimEuler.set(bowPitch, 0, bowCant, 'YXZ');
        _bowDesiredActorQ.setFromEuler(_bowAimEuler);
        _bowDesiredWorldQ.copy(_bowRootWorldQ).multiply(_bowDesiredActorQ);
        actor.weaponSocket.quaternion.copy(_bowHandWorldQ).invert().multiply(_bowDesiredWorldQ);
      } else {
        if (actor.weaponSocket.parent !== actor.rightHandBone) {
          actor.rightHandBone.add(actor.weaponSocket);
        }
        if (actor.hasShield && !isReloading) {
          actor.weaponSocket.position.copy(SHIELD_GLOCK_SOCKET_POS).multiplyScalar(invScale);
          actor.weaponSocket.rotation.copy(SHIELD_GLOCK_SOCKET_ROT);
        } else if (isPistol) {
          actor.weaponSocket.position.copy(GLOCK_SOCKET_POS).multiplyScalar(invScale);
          actor.weaponSocket.rotation.copy(FIREARM_SOCKET_ROT);
        } else {
          actor.weaponSocket.position.copy(FIREARM_SOCKET_POS).multiplyScalar(invScale);
          actor.weaponSocket.rotation.copy(FIREARM_SOCKET_ROT);
        }
      }
    }
  }

  /**
   * Immediately parents and aligns `actor.weaponSocket` onto the correct hand bone (LeftHand for Compound Bow,
   * RightHand for firearms) at 1:1 world-meter scale so swapping weapons (e.g. Leo Bow <-> KRISS Vector .45)
   * never shows a 1-frame hand mismatch on turntable, pause, or live combat!
   */
  public syncWeaponSocket(actor: RiggedActorInstance, weaponId: WorldWeaponModelId): void {
    if (!actor.weaponSocket) return;
    const invScale = 1 / Math.max(0.1, actor.baseScale || 1.0);
    actor.weaponSocket.scale.set(invScale, invScale, invScale);
    if (weaponId === 'compound_bow' && actor.leftHandBone) {
      if (actor.weaponSocket.parent !== actor.leftHandBone) {
        actor.leftHandBone.add(actor.weaponSocket);
      }
      actor.weaponSocket.position.copy(BOW_GRIP_LOCAL_POS).multiplyScalar(invScale);
      actor.root.updateWorldMatrix(false, false);
      actor.leftHandBone.updateWorldMatrix(true, false);
      actor.root.getWorldQuaternion(_bowRootWorldQ);
      actor.leftHandBone.getWorldQuaternion(_bowHandWorldQ);
      _bowAimEuler.set(0, 0, 0, 'YXZ');
      _bowDesiredActorQ.setFromEuler(_bowAimEuler);
      _bowDesiredWorldQ.copy(_bowRootWorldQ).multiply(_bowDesiredActorQ);
      actor.weaponSocket.quaternion.copy(_bowHandWorldQ).invert().multiply(_bowDesiredWorldQ);
    } else if (actor.rightHandBone) {
      if (actor.weaponSocket.parent !== actor.rightHandBone) {
        actor.rightHandBone.add(actor.weaponSocket);
      }
      if (weaponId === 'glock17_sup') {
        actor.weaponSocket.position.copy(GLOCK_SOCKET_POS).multiplyScalar(invScale);
      } else {
        actor.weaponSocket.position.copy(FIREARM_SOCKET_POS).multiplyScalar(invScale);
      }
      actor.weaponSocket.rotation.copy(FIREARM_SOCKET_ROT);
    }
  }

  /**
   * Idempotent zero-alloc infected posture overlay on top of real Mixamo clips + our grounded feral claw attack:
   * - Organic feral head twitch
   * - Night Stalker skeletal crouch (`stalkerDuckBlend`: lowers Hips & bends thighs/knees/ankles so feet stay at y >= 0!)
   * - Bullet hit-flinch stagger recoil (`hitFlinch`, `flinchSign`: crisp upper-torso/head/shoulder snapback!)
   * - Sprinter/Stalker leap-pounce coil & outstretched mid-air claw reach (`pouncePhase`: <0 coil, >0 leap!)
   */
  public applyZombieHunchPose(
    actor: RiggedActorInstance,
    specId: ZombieSpec['id'],
    timeSec: number,
    seedPhase: number,
    attackLunge: number,
    stalkerDuckBlend = 0,
    hitFlinch = 0,
    flinchSign = 1,
    pouncePhase = 0
  ): void {
    if (actor.isDeadAnim) {
      restorePreZombiePose(actor);
      return;
    }

    if (actor._zombiePoseApplied) {
      restorePreZombiePose(actor);
    }
    const pre = actor._preZombieQuats;
    if (actor.hipsBone) {
      pre.hipsPos.copy(actor.hipsBone.position);
      pre.hips.copy(actor.hipsBone.quaternion);
    }
    if (actor.spineRootBone) pre.spineRoot.copy(actor.spineRootBone.quaternion);
    if (actor.spineBone) pre.spine.copy(actor.spineBone.quaternion);
    if (actor.spine2Bone) pre.spine2.copy(actor.spine2Bone.quaternion);
    if (actor.headBone) pre.head.copy(actor.headBone.quaternion);
    if (actor.leftArmBone) pre.leftArm.copy(actor.leftArmBone.quaternion);
    if (actor.leftForeArmBone) pre.leftForeArm.copy(actor.leftForeArmBone.quaternion);
    if (actor.rightArmBone) pre.rightArm.copy(actor.rightArmBone.quaternion);
    if (actor.rightForeArmBone) pre.rightForeArm.copy(actor.rightForeArmBone.quaternion);
    if (actor.leftUpLegBone) pre.leftUpLeg.copy(actor.leftUpLegBone.quaternion);
    if (actor.leftLegBone) pre.leftLeg.copy(actor.leftLegBone.quaternion);
    if (actor.leftFootBone) pre.leftFoot.copy(actor.leftFootBone.quaternion);
    if (actor.rightUpLegBone) pre.rightUpLeg.copy(actor.rightUpLegBone.quaternion);
    if (actor.rightLegBone) pre.rightLeg.copy(actor.rightLegBone.quaternion);
    if (actor.rightFootBone) pre.rightFoot.copy(actor.rightFootBone.quaternion);
    actor._zombiePoseApplied = true;

    const twitch = THREE.MathUtils.clamp(
      Math.sin(timeSec * (specId === 'sprinter' ? 9.0 : 4.5) + seedPhase * 2.1) * 0.07,
      -0.12,
      0.12
    );
    if (actor.headBone) {
      actor.headBone.rotation.z += twitch;
    }

    // 1. Night Stalker skeletal crouch (replaces root position.y -= 0.18 so BOTH feet stay cleanly planted at y >= 0!)
    const duckB = THREE.MathUtils.clamp(stalkerDuckBlend, 0, 1);
    const pounceCoil = pouncePhase < 0 ? THREE.MathUtils.clamp(-pouncePhase, 0, 1) : 0;
    const crouchB = Math.max(duckB, pounceCoil);
    if (crouchB > 0.005 && actor.hipsBone) {
      actor.hipsBone.position.y -= 0.22 * crouchB;
      applyActorSpaceBoneRot(actor.root, actor.leftUpLegBone, -0.62 * crouchB, 0.12 * crouchB, 0);
      applyActorSpaceBoneRot(actor.root, actor.leftLegBone, 0.82 * crouchB, 0, 0);
      applyActorSpaceBoneRot(actor.root, actor.leftFootBone, -0.20 * crouchB, 0, 0);
      applyActorSpaceBoneRot(actor.root, actor.rightUpLegBone, -0.62 * crouchB, -0.12 * crouchB, 0);
      applyActorSpaceBoneRot(actor.root, actor.rightLegBone, 0.82 * crouchB, 0, 0);
      applyActorSpaceBoneRot(actor.root, actor.rightFootBone, -0.20 * crouchB, 0, 0);
      applyActorSpaceBoneRot(actor.root, actor.spine2Bone, 0.28 * crouchB, 0, 0);
      applyActorSpaceBoneRot(actor.root, actor.headBone, -0.24 * crouchB, 0, 0);
    }

    // 2. Sprinter / Stalker mid-air predatory leap-pounce pose (arms outstretched forward claws!)
    if (pouncePhase > 0.005) {
      const lp = THREE.MathUtils.clamp(pouncePhase, 0, 1);
      applyActorSpaceBoneRot(actor.root, actor.spine2Bone, 0.34 * lp, 0, 0);
      applyActorSpaceBoneRot(actor.root, actor.headBone, -0.22 * lp, 0, 0);
      applyActorSpaceBoneRot(actor.root, actor.leftArmBone, -1.35 * lp, -0.18 * lp, 0.15 * lp);
      applyActorSpaceBoneRot(actor.root, actor.leftForeArmBone, -0.28 * lp, 0, 0);
      applyActorSpaceBoneRot(actor.root, actor.rightArmBone, -1.35 * lp, 0.18 * lp, -0.15 * lp);
      applyActorSpaceBoneRot(actor.root, actor.rightForeArmBone, -0.28 * lp, 0, 0);
      applyActorSpaceBoneRot(actor.root, actor.leftUpLegBone, -0.45 * lp, 0, 0);
      applyActorSpaceBoneRot(actor.root, actor.leftLegBone, 0.72 * lp, 0, 0);
      applyActorSpaceBoneRot(actor.root, actor.rightUpLegBone, 0.28 * lp, 0, 0);
      applyActorSpaceBoneRot(actor.root, actor.rightLegBone, 0.55 * lp, 0, 0);
    }

    // 3. Bullet impact upper-torso stagger/recoil flinch (heavier Brutes/Boss recoil 0.45x so they feel armored!)
    const flinchRaw = THREE.MathUtils.clamp(hitFlinch, 0, 1);
    if (flinchRaw > 0.005) {
      const heavyScale = specId === 'brute' || specId === 'specimen0' ? 0.45 : 1.0;
      const f = flinchRaw * heavyScale;
      const sgn = flinchSign < 0 ? -1 : 1;
      applyActorSpaceBoneRot(actor.root, actor.spineBone, -0.18 * f, 0.14 * sgn * f, 0.08 * sgn * f);
      applyActorSpaceBoneRot(actor.root, actor.spine2Bone, -0.26 * f, 0.20 * sgn * f, 0.10 * sgn * f);
      applyActorSpaceBoneRot(actor.root, actor.headBone, -0.34 * f, -0.14 * sgn * f, 0.12 * sgn * f);
      applyActorSpaceBoneRot(actor.root, actor.leftArmBone, -0.18 * f, 0.22 * f, 0.25 * f);
      applyActorSpaceBoneRot(actor.root, actor.rightArmBone, -0.18 * f, -0.22 * f, -0.25 * f);
    } else if (actor.spine2Bone && attackLunge < 0 && duckB < 0.01) {
      // Legacy fallback crouch/stagger tilt for callers using 5-arg signature
      actor.spine2Bone.rotation.x += Math.min(0.24, Math.abs(attackLunge) * 0.35);
    }
  }

  /** Alias for `applyZombieHunchPose` */
  public applyZombiePosture(
    actor: RiggedActorInstance,
    specId: ZombieSpec['id'],
    timeSec: number,
    seedPhase: number,
    attackLunge: number,
    stalkerDuckBlend = 0,
    hitFlinch = 0,
    flinchSign = 1,
    pouncePhase = 0
  ): void {
    this.applyZombieHunchPose(
      actor,
      specId,
      timeSec,
      seedPhase,
      attackLunge,
      stalkerDuckBlend,
      hitFlinch,
      flinchSign,
      pouncePhase
    );
  }

  public disposeObjectHierarchy(obj: THREE.Object3D): void {
    obj.traverse((child) => {
      const mesh = child as THREE.Mesh;
      if (mesh.geometry && !mesh.userData.sharedGeometry && !mesh.geometry.userData?.sharedGeometry) {
        mesh.geometry.dispose();
      }
      if (mesh.material) {
        const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        for (const m of mats) {
          if (!m.userData?.sharedMaterial) {
            m.dispose();
          }
        }
      }
    });
  }

  /**
   * Releases all cached shared geometries, materials, textures, GLTF templates, adapted clips, and KTX2 worker resources.
   */
  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    this.adaptedClipCache.clear();
    this.sharedAnimClips.clear();
    this.sharedAnimPromise = null;
    this.gltfPending.clear();

    for (const geom of this.weaponGeomCache.values()) {
      geom.dispose();
    }
    this.weaponGeomCache.clear();

    for (const geom of this.attachmentGeomCache.values()) {
      geom.dispose();
    }
    this.attachmentGeomCache.clear();

    for (const mat of this.archetypeMatCache.values()) {
      mat.dispose();
    }
    this.archetypeMatCache.clear();

    for (const mat of this.hitFlashMatCache.values()) {
      mat.dispose();
    }
    this.hitFlashMatCache.clear();

    for (const mat of this.visorMatCache.values()) {
      mat.dispose();
    }
    this.visorMatCache.clear();

    for (const mat of this.attachmentMatCache.values()) {
      mat.dispose();
    }
    this.attachmentMatCache.clear();

    for (const tex of this.tacticalTexCache.values()) {
      tex.dispose();
    }
    this.tacticalTexCache.clear();

    for (const set of this.pbrCache.values()) {
      set.diff.dispose();
      set.nor.dispose();
      set.arm.dispose();
    }
    this.pbrCache.clear();
    for (const baseTex of this.basePbrTexCache.values()) {
      baseTex.dispose();
    }
    this.basePbrTexCache.clear();
    this.basePbrPendingClones.clear();

    for (const gltf of this.gltfCache.values()) {
      gltf.scene.traverse((child) => {
        const mesh = child as THREE.Mesh;
        if (mesh.geometry) {
          mesh.geometry.dispose();
        }
        if (mesh.material) {
          const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
          for (const m of mats) {
            const std = m as THREE.MeshStandardMaterial;
            std.map?.dispose();
            std.normalMap?.dispose();
            std.roughnessMap?.dispose();
            std.metalnessMap?.dispose();
            std.aoMap?.dispose();
            std.emissiveMap?.dispose();
            m.dispose();
          }
        }
      });
    }
    this.gltfCache.clear();

    this.sharedWeaponMat.dispose();
    this.sharedLaserGeom.dispose();
    this.sharedLaserMat.dispose();
    this.weaponSurfaceTex.dispose();
    this.weaponNormalTex.dispose();
    this.ktx2Loader.dispose();
  }
}
