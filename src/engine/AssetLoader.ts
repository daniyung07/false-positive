import * as THREE from 'three';
import { GLTFLoader, type GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/examples/jsm/loaders/KTX2Loader.js';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import * as SkeletonUtils from 'three/examples/jsm/utils/SkeletonUtils.js';
import type { WebGPURenderer } from 'three/webgpu';
import type { WeaponId } from '../config/weapons';
import type { SurvivorProfile } from '../config/characters';
import type { HumanSpec, ZombieSpec } from '../config/enemies';
import { detectMobileDevice } from '../config/thermalPresets';
import { solveGroundFootIK, solveTwoBoneIK, type FootIKOutput } from '../animation/TwoBoneIK';
import { LayeredAnimController, type LowerLocoSlot, type UpperActionSlot } from '../animation/LayeredAnimController';
import {
  WEAPON_RELOAD_ANCHORS,
  applyMeleeTwoHandGrip,
  applyTriggerDisciplineIndex,
  applyVaultHandsAndFingers,
  buildActorWeaponRig,
  restorePreAimFingers,
  setWeaponSocketManifest,
  snapshotPreAimFingers,
  solveCrowbarIdlePose,
  solveCrowbarMeleePose,
  solveFullWeaponPoseAndGrips,
  solveHealInjectorPose,
  updateDynamicCompoundBowMesh,
  type ActorWeaponRig
} from '../animation/WeaponGripSolver';
import { dequantizeBufferGeometry } from '../world/PropGeometry';

export type WorldWeaponModelId = WeaponId | 'remington_700' | 'trauma_injector';
export type HitFlashVariant = 'crimson' | 'acid' | 'spark';
export type ActorArchetype = 'human' | 'zombie' | 'mutant';
export type WeaponGripFamily = 'rifle_2h' | 'shotgun_2h' | 'smg_2h' | 'bow_2h' | 'pistol_2h' | 'melee_crowbar' | 'shield_1h';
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
export const AAA_ANIM_PACK_URL = 'assets/models/anims_aaa_v2.glb';
export const FPP_HANDS_URL = 'assets/models/fpp_hands_master.glb';
export const WEAPON_SOCKETS_URL = 'assets/models/weapon_sockets.json';

export interface WeaponSocketManifest {
  version?: number;
  clipRefHipsY?: number;
  fps?: number;
  reloadCheckpoints?: {
    mag_out?: number;
    mag_in?: number;
    bolt_rack?: number;
    [key: string]: number | undefined;
  };
  families?: Record<
    string,
    {
      hand?: 'right' | 'left';
      pos?: [number, number, number];
      quat?: [number, number, number, number];
      eulerXYZ?: [number, number, number];
      mainGripLocalPos?: [number, number, number];
      restNockLocalPos?: [number, number, number];
      foregripLocalPos?: [number, number, number];
      ejectionPortLocalPos?: [number, number, number];
      muzzleLocalPos?: [number, number, number];
      bowStringNockLocalPos?: [number, number, number];
    }
  >;
  characters?: Record<string, { heightM?: number; hipsY?: number; modelScale?: number }>;
}

/** Reference standing Hips.y (meters) of the unified Leeoo Mixamo animation donor rig */
const CLIP_REF_HIPS_Y = 1.03;

/** Calibrated ground Y offsets (in unscaled model meters) after Hips-proportional scaling */
const MODEL_GROUND_OFFSETS: Record<string, number> = {
  'marcus_swat.glb': 0.0,
  'marcus_meshy_swat.glb': 0.0,
  'elena_breacher.glb': 0.0,
  'leo_scout.glb': 0.0,
  'talia_hazmat.glb': 0.0,
  'jax_eod.glb': 0.0,
  'clara_catalyst.glb': 0.0,
  'warden_vanguard.glb': 0.0,
  'zombie_shambler.glb': 0.0,
  'zombie_sprinter.glb': 0.0,
  'zombie_spitter.glb': 0.0,
  'zombie_stalker.glb': 0.0,
  'zombie_brute.glb': 0.085,
  'boss_specimen0.glb': 0.045
};

/** Default 1:1 world-meter RightHand socket transform synced to `weapon_sockets.json` `families.rifle_2h` (0.00° drift). */
const FIREARM_SOCKET_POS = new THREE.Vector3(0.0023, 0.1291, 0.0319);
const FIREARM_SOCKET_QUAT = new THREE.Quaternion(-0.45124, -0.61788, -0.34384, 0.54441).normalize();
const FIREARM_SOCKET_ROT = new THREE.Euler().setFromQuaternion(FIREARM_SOCKET_QUAT, 'XYZ');

/** Clean 1:1 world-meter RightHand socket offset for pistols (Glock-17 / 9mm Tactical) */
const GLOCK_SOCKET_POS = new THREE.Vector3(0.048, 0.072, 0.008);

/** Clean 1:1 world-meter RightHand palm grip for Clara's Barbed-Wire Crowbar: straight handle [0,0.037,0.440] in palm, curved J-hook (-Z) rising upright-forward. */
const CROWBAR_SOCKET_POS = new THREE.Vector3(0.4012, 0.2405, 0.0220);
const CROWBAR_SOCKET_ROT = new THREE.Euler(1.57080, -1.22373, -1.57080, 'XYZ');

/** Clean 1:1 world-meter RightHand palm socket for Field Auto-Injector: olive grip [0,0,-0.018] inside palm, orange cap (-Z) on thumb (+X), needle (+Z) exiting pinky (-X). */
const INJECTOR_SOCKET_POS = new THREE.Vector3(-0.018, 0.052, 0.026);
const INJECTOR_SOCKET_QUAT = new THREE.Quaternion(0, -Math.SQRT1_2, 0, Math.SQRT1_2);

/** Lazily cached TPP held frag grenade prop per actor (0 extra DC when hidden, zero interface changes). */
const _tppGrenadeProps = new WeakMap<RiggedActorInstance, THREE.Object3D>();
const _tppGrenadeQuat = new THREE.Quaternion()
  .setFromAxisAngle(new THREE.Vector3(0, 0, 1), -Math.PI * 0.5)
  .multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), (210 * Math.PI) / 180));

/** Right firing-notch pistol offset for Ballistic Shield Enforcer (clears shield edge & viewport glass cleanly) */
const SHIELD_GLOCK_SOCKET_POS = new THREE.Vector3(0.075, 0.125, 0.019);
const SHIELD_GLOCK_SOCKET_ROT = new THREE.Euler(-1.38, 0.06, -1.64, 'XYZ');

/** Meter-scale LeftHand palm grip offset for Leo's Compound Bow (upright alignment solved dynamically in actor space) */
const BOW_GRIP_LOCAL_POS = new THREE.Vector3(0.014, 0.072, 0.018);

/** Verified `compound_bow.glb` rest-nock coords (clears riser shelf x∈[-0.0361,-0.0232] by +6.4mm; matches WeaponGripSolver.ts) */
const BOW_REST_NOCK_X = -0.012;
const BOW_REST_NOCK_Y = 0.032;
const BOW_REST_NOCK_Z = -0.142;

// Zero-alloc scratch vectors for Analytical 2-Bone Off-Hand Weapon IK inside applyTacticalAimPose
const _ikTargetW = new THREE.Vector3();
const _ikPoleW = new THREE.Vector3();
const _ikRootFwd = new THREE.Vector3();
const _ikRootRight = new THREE.Vector3();
const _ikRootUp = new THREE.Vector3(0, 1, 0);
const _ikShoulderW = new THREE.Vector3();
const _ikRecoilQ = new THREE.Quaternion();
const _ikRecoilEuler = new THREE.Euler(0, 0, 0, 'XYZ');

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
  /** Smooth 0..1 tactical sprint forward athletic lean blend (Pose 03) */
  sprintLeanBlend?: number;
  /** 0..1 evasive 360-deg shoulder dodge roll progress (Pose 06) */
  dodgeRollProgress?: number;
  /** Dodge roll lateral sign (-1 left, 0 forward/back, +1 right) */
  dodgeRollDirX?: number;
  /** 0..1 one-handed barrier vault progress (Pose 07) */
  vaultProgress?: number;
  /** Smooth 0..1 take-cover / wall-brace blend (Pose 08) */
  coverBlend?: number;
  /** Cover wall-lean peek direction (-1 left, 0 centered, +1 right) */
  coverPeekDir?: number;
  /** 0..1 heavy two-handed overhead smash progress (Pose 10) */
  heavySmashProgress?: number;
  /** Smooth 0..1 belly-flat prone crawl stance blend (Pose 12) */
  proneBlend?: number;
  /** Continuous crawl alternation phase in radians when moving prone */
  proneCrawlPhase?: number;
  /** 0..1 kneeling field auto-injector heal progress */
  healProgress?: number;
  /** True when wielding a one-handed melee weapon (e.g. barbed_crowbar) */
  isMeleeWeapon?: boolean;
  /** True when actively aiming/firing in combat */
  isAiming?: boolean;
  /** Signed RunStop lean-back deceleration pitch (rad, negative = leaning back against momentum) */
  runStopLeanPitch?: number;
  /** Pelvis drop in meters during hard sprint RunStop brace */
  runStopPelvisDrop?: number;
  /** Turn-in-Place upper-body yaw twist (rad) while boots stay planted */
  turnInPlaceYaw?: number;
  /** High-speed curved sprint lateral banking roll (rad) */
  bankRollRad?: number;
  /** Critically damped landing knee/pelvis compression drop (meters, negative = dip down) */
  landingDropY?: number;
  /** Directional hit-flinch pitch impulse (rad) for Purge troopers & player stagger */
  hitFlinchPitch?: number;
  /** Directional hit-flinch yaw impulse (rad) */
  hitFlinchYaw?: number;
  /** 3rd-person damped weapon socket rearward recoil kick (meters) */
  weaponKickZ?: number;
  /** 3rd-person damped weapon muzzle climb kick (rad) */
  weaponKickPitch?: number;
  /** Off-hand 2-bone IK lock weight [0..1] (smoothly 0 during reload mag-pull / melee) */
  offHandIKWeight?: number;
  /** Compound bow draw tension [0..1] for RightHand bowstring nock IK */
  bowDrawWeight?: number;
  /** Smooth 0..1 weapon holster/back-sling tuck blend (1 = stowed on Spine2 back for +22% speed 2-arm sprint) */
  holsterBlend?: number;
  /** 0..1 overhand Frag/Smoke grenade throw animation progress */
  grenadeThrowProgress?: number;
  /** True while reloading a firearm/bow (drives right Index1-3 trigger discipline) */
  isReloading?: boolean;
  /** Normalized 0..1 reload progress (0=start, 0.18..0.46=mag out, 0.46..0.56=empty magwell, 0.56..0.82=fresh mag in, 0.82..0.96=bolt rack) */
  reloadProgress?: number;
  /** True while firing / squeezing trigger (drives right Index1-3 live trigger curl) */
  isFiring?: boolean;
  /** True for distant mobile AI soldiers (>14m) to skip sub-cm 30-finger bone updates */
  skipFingers?: boolean;
}

export interface PreAimQuatCache {
  hipsPos: THREE.Vector3;
  hips: THREE.Quaternion;
  spineRoot: THREE.Quaternion;
  spine: THREE.Quaternion;
  spine2: THREE.Quaternion;
  neck: THREE.Quaternion;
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
  leftToe: THREE.Quaternion;
  rightUpLeg: THREE.Quaternion;
  rightLeg: THREE.Quaternion;
  rightFoot: THREE.Quaternion;
  rightToe: THREE.Quaternion;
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
  /** Optional AAA Upper/Lower layered animation controller (eliminates statue ice-skating & 80ms snaps). */
  layeredAnim?: LayeredAnimController;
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
    forceInterrupt?: boolean,
    initialPhase?: number
  ) => boolean;
  weaponSocket: THREE.Group | null;
  hipsBone: THREE.Bone | null;
  neckBone: THREE.Bone | null;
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
  leftToeBone: THREE.Bone | null;
  rightUpLegBone: THREE.Bone | null;
  rightLegBone: THREE.Bone | null;
  rightFootBone: THREE.Bone | null;
  rightToeBone: THREE.Bone | null;
  restHipsY: number;
  /** Measured rest-pose ankle joint height above ground (world meters) for exact Foot IK. */
  ankleRestHeightY: number;
  /** Optional detached secondary-spring kit prop (whip antenna / IV pack / quiver) for dynamic motion. */
  kitDangleNode?: THREE.Object3D;
  kitDangleRestRot?: THREE.Euler;
  /** Cached 30-bone finger rig + measured unscaled arm/palm proportions for zero-alloc WeaponGripSolver. */
  weaponRig?: ActorWeaponRig;
  /** Cached bone name set for runtime layered clip binding on weapon family swaps. */
  boneNames?: Set<string>;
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
  if (rig.neckBone) rig.neckBone.quaternion.copy(q.neck);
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
  if (rig.leftToeBone) rig.leftToeBone.quaternion.copy(q.leftToe);
  if (rig.rightUpLegBone) rig.rightUpLegBone.quaternion.copy(q.rightUpLeg);
  if (rig.rightLegBone) rig.rightLegBone.quaternion.copy(q.rightLeg);
  if (rig.rightFootBone) rig.rightFootBone.quaternion.copy(q.rightFoot);
  if (rig.rightToeBone) rig.rightToeBone.quaternion.copy(q.rightToe);
  restorePreAimFingers(rig.weaponRig);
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

/** Grounded matte slate armor palette for Commander Damien Vance ("The Warden") */
const WARDEN_ARMOR_PALETTE: TacticalArmorPalette = {
  id: 'purge_warden_v3',
  armorHex: 0x2b3038,      // Matte slate command armor
  undersuitHex: 0x16191f,  // Matte black Kevlar honeycomb undersuit
  accentHex: 0x9e5426,     // Subtle burnt-orange / warm bronze seam trim
  visorHex: 0x2b3038,
  visorEmissive: 0.0,
  roughness: 0.72,
  metalness: 0.24,
  plateBoost: 1.05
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
const _boneWorldPos = new THREE.Vector3();
const _childWorldPos = new THREE.Vector3();
const _curBoneDir = new THREE.Vector3();
const _targetBoneDir = new THREE.Vector3();
const _rootInvWorldQ = new THREE.Quaternion();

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
 * Slerps a bone cleanly to an exact actor-space orientation `Euler(rx, ry, rz, 'YXZ')` (zero allocations).
 * Eliminates baked clip yaw/twist (e.g. Human_Idle's -0.52 rad pelvis twist in face-down PRONE).
 */
function setActorSpaceBoneAbsRot(
  root: THREE.Object3D,
  bone: THREE.Bone | null,
  rx: number,
  ry: number,
  rz: number,
  blend = 1.0
): void {
  if (!bone || !bone.parent || blend <= 1e-4) return;
  _poseEuler.set(rx, ry, rz, 'YXZ');
  _poseDeltaQ.setFromEuler(_poseEuler);
  root.updateWorldMatrix(false, false);
  bone.parent.updateWorldMatrix(true, false);
  root.getWorldQuaternion(_actorRootQ);
  bone.parent.getWorldQuaternion(_actorParentQ);
  _actorRelInvQ.copy(_actorParentQ).invert().multiply(_actorRootQ).multiply(_poseDeltaQ);
  if (blend >= 0.999) {
    bone.quaternion.copy(_actorRelInvQ);
  } else {
    bone.quaternion.slerp(_actorRelInvQ, blend);
  }
}

/**
 * Aims a limb segment (`bone -> childBone`) cleanly along `(tx, ty, tz)` in actor space (zero allocations).
 */
function setActorSpaceBoneTargetDir(
  root: THREE.Object3D,
  bone: THREE.Bone | null,
  childBone: THREE.Bone | null,
  tx: number,
  ty: number,
  tz: number,
  blend = 1.0
): void {
  if (!bone || !bone.parent || !childBone) return;
  root.updateWorldMatrix(false, true);
  bone.getWorldPosition(_boneWorldPos);
  childBone.getWorldPosition(_childWorldPos);
  _curBoneDir.subVectors(_childWorldPos, _boneWorldPos);
  if (_curBoneDir.lengthSq() < 1e-6) return;
  root.getWorldQuaternion(_actorRootQ);
  _rootInvWorldQ.copy(_actorRootQ).invert();
  _curBoneDir.applyQuaternion(_rootInvWorldQ).normalize();
  _targetBoneDir.set(tx, ty, tz);
  if (_targetBoneDir.lengthSq() < 1e-6) return;
  _targetBoneDir.normalize();
  _poseDeltaQ.setFromUnitVectors(_curBoneDir, _targetBoneDir);
  if (blend < 0.999) {
    _actorParentQ.identity();
    _poseDeltaQ.slerp(_actorParentQ, 1 - blend);
  }
  bone.parent.getWorldQuaternion(_actorParentQ);
  _actorRelParentQ.copy(_rootInvWorldQ).multiply(_actorParentQ);
  _actorRelInvQ.copy(_actorRelParentQ).invert();
  bone.quaternion.premultiply(_actorRelParentQ).premultiply(_poseDeltaQ).premultiply(_actorRelInvQ);
}

/**
 * Temporarily slings an operator's weapon diagonally onto `actor.spine2Bone` (1:1 world meters),
 * matching `WeaponGripSolver.ts` back-sling transforms so `VAULT` / unarmed `HEAL` never detach or clip guns.
 */
function slingWeaponToSpine2(
  actor: RiggedActorInstance,
  invScale: number,
  isBow: boolean,
  isPistol: boolean,
  weaponName = ''
): void {
  if (!actor.weaponSocket || !actor.spine2Bone) return;
  if (actor.weaponSocket.parent !== actor.spine2Bone) {
    actor.spine2Bone.add(actor.weaponSocket);
  }
  actor.weaponSocket.scale.set(invScale, invScale, invScale);
  if (isPistol) {
    actor.weaponSocket.position.set(-0.14 * invScale, -0.22 * invScale, -0.06 * invScale);
    actor.weaponSocket.rotation.set(1.42, 0.12, 0.18, 'XYZ');
  } else if (isBow) {
    // Compound bow slung behind left back, angled clear of Leo's diagonal quiver cylinder (+4.3cm), bowstring (+6.2cm), arrows (+12.2cm) & body (+17.9cm)
    actor.weaponSocket.position.set(0.16 * invScale, 0.04 * invScale, -0.32 * invScale);
    actor.weaponSocket.rotation.set(0.0, Math.PI * 0.5, 0.18, 'XYZ');
  } else if (weaponName === 'weapon_mp5a3') {
    // MP5A3 slung flat sideways against rear plate carrier so curved mag clears OliveVest (+4.2cm Z / +5.7cm 3D) & straps (+11.8cm)
    actor.weaponSocket.position.set(-0.01 * invScale, 0.02 * invScale, -0.21 * invScale);
    actor.weaponSocket.rotation.set(-Math.PI * 0.5, -0.42, -Math.PI * 0.5, 'XYZ');
  } else {
    actor.weaponSocket.position.set(-0.04 * invScale, 0.01 * invScale, -0.205 * invScale);
    actor.weaponSocket.rotation.set(-1.64, -0.24, 0.44, 'XYZ');
  }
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
  dequantizeBufferGeometry(g);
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

const ALL_PBR_TEX_SLOTS = [
  'map',
  'normalMap',
  'roughnessMap',
  'metalnessMap',
  'aoMap',
  'emissiveMap',
  'alphaMap',
  'clearcoatMap',
  'clearcoatNormalMap',
  'clearcoatRoughnessMap',
  'sheenColorMap',
  'sheenRoughnessMap',
  'specularIntensityMap',
  'specularColorMap',
  'iridescenceMap',
  'iridescenceThicknessMap',
  'transmissionMap',
  'thicknessMap',
  'anisotropyMap',
  'bumpMap',
  'diffuseRoughnessMap',
  'displacementMap',
  'lightMap'
] as const;

interface LiveAnisoGlContext {
  gl: WebGLRenderingContext | WebGL2RenderingContext;
  ext: { TEXTURE_MAX_ANISOTROPY_EXT: number };
  properties: { get: (obj: object) => { __webglTexture?: WebGLTexture; __currentAnisotropy?: number } | undefined };
  seen: Set<WebGLTexture>;
}

function applyAnisotropyToTexture(
  tex: THREE.Texture | null | undefined,
  targetAniso: number,
  liveGl?: LiveAnisoGlContext | null
): void {
  if (!tex || tex.anisotropy === targetAniso) return;
  tex.anisotropy = targetAniso;
  // NEVER set `tex.needsUpdate = true` on already-uploaded textures just to change anisotropy:
  // Three.js r187 includes `anisotropy` in `getTextureCacheKey`, so `needsUpdate = true` reallocates
  // a brand-new WebGLTexture and re-uploads 1.8 GB of 4K bitmaps + regenerates mipmaps over IPC!
  // Instead, update GL_TEXTURE_MAX_ANISOTROPY_EXT in-place on the existing WebGLTexture handle (<0.2ms, 0 bytes uploaded).
  const texTagged = tex as THREE.Texture & {
    isCubeTexture?: boolean;
    isData3DTexture?: boolean;
    isDataArrayTexture?: boolean;
  };
  if (
    liveGl &&
    tex.image &&
    tex.version > 0 &&
    !texTagged.isCubeTexture &&
    !texTagged.isData3DTexture &&
    !texTagged.isDataArrayTexture
  ) {
    const props = liveGl.properties.get(tex);
    const glTex = props?.__webglTexture;
    if (glTex && !liveGl.seen.has(glTex)) {
      liveGl.seen.add(glTex);
      liveGl.gl.bindTexture(liveGl.gl.TEXTURE_2D, glTex);
      liveGl.gl.texParameterf(liveGl.gl.TEXTURE_2D, liveGl.ext.TEXTURE_MAX_ANISOTROPY_EXT, targetAniso);
      if (props) props.__currentAnisotropy = targetAniso;
    }
  }
}

function applyAnisotropyToMaterial(
  mat: THREE.Material | null | undefined,
  targetAniso: number,
  liveGl?: LiveAnisoGlContext | null
): void {
  if (!mat) return;
  const rec = mat as unknown as Record<string, THREE.Texture | null | undefined>;
  for (let i = 0; i < ALL_PBR_TEX_SLOTS.length; i++) {
    applyAnisotropyToTexture(rec[ALL_PBR_TEX_SLOTS[i]], targetAniso, liveGl);
  }
}

function applyAnisotropyToScene(
  root: THREE.Object3D,
  targetAniso: number,
  liveGl?: LiveAnisoGlContext | null
): void {
  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh || !mesh.material) return;
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    for (let i = 0; i < mats.length; i++) {
      applyAnisotropyToMaterial(mats[i], targetAniso, liveGl);
    }
  });
}

interface AoFallbackTracker {
  bySourceTex: WeakMap<THREE.Texture, THREE.Texture>;
  disposables: Set<THREE.Texture>;
}

function syncAoMapChannel(
  geom: THREE.BufferGeometry | null | undefined,
  mat: THREE.Material | null | undefined,
  tracker?: AoFallbackTracker
): void {
  if (!geom || !mat) return;
  const std = mat as THREE.MeshStandardMaterial;
  const orig = std.aoMap;
  if (!orig) return;
  const ch = orig.channel ?? 0;
  // Preserve explicit glTF occlusionTexture.texCoord === 0 (never force 0 -> 1 just because uv1 exists!).
  if (ch === 0) return;
  const uvAttrName = `uv${ch}`;
  if (geom.getAttribute(uvAttrName)) return;
  // Referenced uv channel is absent on this mesh: assign a cloned Texture header with channel=0
  // without mutating `orig.channel` (prevents clobbering sibling meshes sharing `orig`!).
  let fallback = tracker?.bySourceTex.get(orig);
  if (fallback && tracker && !tracker.disposables.has(fallback)) {
    fallback = undefined;
  }
  if (!fallback) {
    fallback = orig.clone();
    fallback.channel = 0;
    // LESSONS_LEARNED tex.version=0 rule: avoid marking unloaded textures ready via clone()'s needsUpdate=true.
    if (!orig.image || orig.version === 0) {
      fallback.version = 0;
    }
    tracker?.bySourceTex.set(orig, fallback);
    tracker?.disposables.add(fallback);
  }
  std.aoMap = fallback;
}

function disposeMaterialTextures(mat: THREE.Material, disposedTex?: Set<THREE.Texture>): void {
  const rec = mat as unknown as Record<string, THREE.Texture | null | undefined>;
  for (let i = 0; i < ALL_PBR_TEX_SLOTS.length; i++) {
    const tx = rec[ALL_PBR_TEX_SLOTS[i]];
    if (tx && (!disposedTex || !disposedTex.has(tx))) {
      disposedTex?.add(tx);
      tx.dispose();
    }
  }
}

/**
 * Dequantizes a SkinnedMesh BufferGeometry into plain Float32/Uint16 attributes with optional
 * vertex-space transform and skeleton bone index remapping while preserving `uv1`, `uv2`, `color`,
 * and `tangent` so merged characters keep AO maps, vertex colors, and MikkTSpace tangents!
 */
function dequantizeSkinnedGeometry(
  srcGeom: THREE.BufferGeometry,
  transformMat: THREE.Matrix4 | null,
  skinRemap: Int32Array | null
): THREE.BufferGeometry {
  const g = new THREE.BufferGeometry();
  const attrNames = ['position', 'normal', 'uv', 'uv1', 'uv2', 'color', 'tangent', 'skinIndex', 'skinWeight'] as const;
  for (let ai = 0; ai < attrNames.length; ai++) {
    const name = attrNames[ai];
    const attr = srcGeom.getAttribute(name);
    if (!attr) continue;
    const itemSize = attr.itemSize;
    const count = attr.count;
    if (name === 'skinIndex') {
      const out = new Uint16Array(count * itemSize);
      let warnedOob = false;
      for (let i = 0; i < count; i++) {
        for (let k = 0; k < itemSize; k++) {
          const raw = Math.round(attr.getComponent(i, k));
          if (skinRemap) {
            if (raw < 0 || raw >= skinRemap.length) {
              if (!warnedOob) {
                warnedOob = true;
                console.warn(`[AssetLoader] Out-of-bounds skinIndex ${raw} (len ${skinRemap.length}); clamping to 0.`);
              }
              out[i * itemSize + k] = 0;
            } else {
              const mapped = skinRemap[raw];
              out[i * itemSize + k] = mapped >= 0 ? mapped : 0;
            }
          } else {
            if (raw < 0 && !warnedOob) {
              warnedOob = true;
              console.warn(`[AssetLoader] Negative skinIndex ${raw}; clamping to 0.`);
            }
            out[i * itemSize + k] = raw >= 0 ? raw : 0;
          }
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
    // BufferGeometry.applyMatrix4() already transforms tangent.xyz via transformDirection();
    // only flip tangent.w handedness when the transform mirrors (determinant < 0).
    g.applyMatrix4(transformMat);
    const tan = g.getAttribute('tangent');
    if (tan && tan.itemSize === 4 && transformMat.determinant() < 0) {
      for (let i = 0; i < tan.count; i++) {
        tan.setW(i, -tan.getW(i));
      }
      tan.needsUpdate = true;
    }
  }
  return g;
}

function getSkinnedAttrSignature(geom: THREE.BufferGeometry): string {
  const parts: string[] = [geom.index ? 'idx:1' : 'idx:0'];
  const check = ['normal', 'uv', 'uv1', 'uv2', 'color', 'tangent', 'skinIndex', 'skinWeight'] as const;
  for (let i = 0; i < check.length; i++) {
    const a = geom.getAttribute(check[i]);
    if (a) parts.push(`${check[i]}:${a.itemSize}`);
  }
  return parts.join('|');
}

/**
 * Merges same-material non-visor SkinnedMeshes with matching vertex-attribute signatures
 * within a cached GLTF template scene ONCE on load (never drops uv1/uv2/color/tangent!).
 */
function mergeSameMaterialSkinnedMeshes(scene: THREE.Object3D): void {
  try {
    scene.updateMatrixWorld(true);
    const byMatAndAttr = new Map<string, THREE.SkinnedMesh[]>();
    scene.traverse((obj) => {
      if (!(obj as THREE.SkinnedMesh).isSkinnedMesh) return;
      const sm = obj as THREE.SkinnedMesh;
      if (sm.name.toLowerCase().includes('visor')) return;
      if (Array.isArray(sm.material) || !sm.skeleton) return;
      const groupKey = `${sm.material.uuid}__${getSkinnedAttrSignature(sm.geometry)}`;
      const list = byMatAndAttr.get(groupKey) ?? [];
      list.push(sm);
      byMatAndAttr.set(groupKey, list);
    });

    for (const group of byMatAndAttr.values()) {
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

function createWeaponSurfaceTextures(
  isMobile: boolean,
  maxAnisotropy: number
): {
  map: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
} {
  const S = isMobile ? 256 : 1024;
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
      streak = streak * 0.86 + (rand() - 0.5) * 0.22;
      const grain = (rand() - 0.5) * 0.24;
      const machWave = Math.sin((y / S) * Math.PI * 64) * 0.03;
      height[y * S + x] = THREE.MathUtils.clamp(0.5 + smoothRow + streak + grain + machWave, 0, 1);
    }
  }

  // Fine brushed CNC wear scratches on desktop 1K map
  const scratchCount = isMobile ? 16 : 96;
  for (let i = 0; i < scratchCount; i++) {
    const sy = Math.floor(rand() * S);
    const sx = Math.floor(rand() * S);
    const len = 18 + Math.floor(rand() * (S >> 3));
    const dir = rand() > 0.5 ? 1 : -1;
    const delta = (rand() > 0.35 ? 1 : -1) * (0.12 + rand() * 0.14);
    for (let k = 0; k < len; k++) {
      const px = (sx + k * dir + S) & (S - 1);
      const idx = sy * S + px;
      height[idx] = THREE.MathUtils.clamp(height[idx] + delta, 0, 1);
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

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = S;
  roughCanvas.height = S;
  const roughCtx = roughCanvas.getContext('2d')!;
  const roughImg = roughCtx.createImageData(S, S);
  const roughData = roughImg.data;

  const strength = isMobile ? 2.4 : 3.2;
  for (let y = 0; y < S; y++) {
    const ym = (y + S - 1) & (S - 1);
    const yp = (y + 1) & (S - 1);
    for (let x = 0; x < S; x++) {
      const xm = (x + S - 1) & (S - 1);
      const xp = (x + 1) & (S - 1);
      const h = height[y * S + x];
      const o = (y * S + x) * 4;

      const lum = Math.floor(190 + h * 54);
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

      // High brushed steel ridges = crisper specular (0.30); parkerized pits = matte (0.64)
      const rv = Math.floor(THREE.MathUtils.clamp(0.64 - h * 0.34, 0.28, 0.68) * 255);
      roughData[o] = rv;
      roughData[o + 1] = rv;
      roughData[o + 2] = rv;
      roughData[o + 3] = 255;
    }
  }
  diffCtx.putImageData(diffImg, 0, 0);
  normCtx.putImageData(normImg, 0, 0);
  roughCtx.putImageData(roughImg, 0, 0);

  const map = new THREE.CanvasTexture(diffCanvas);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(2, 2);
  map.anisotropy = maxAnisotropy;
  map.colorSpace = THREE.SRGBColorSpace;

  const normalMap = new THREE.CanvasTexture(normCanvas);
  normalMap.wrapS = THREE.RepeatWrapping;
  normalMap.wrapT = THREE.RepeatWrapping;
  normalMap.repeat.set(2, 2);
  normalMap.anisotropy = maxAnisotropy;
  normalMap.colorSpace = THREE.NoColorSpace;

  const roughnessMap = new THREE.CanvasTexture(roughCanvas);
  roughnessMap.wrapS = THREE.RepeatWrapping;
  roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.repeat.set(2, 2);
  roughnessMap.anisotropy = maxAnisotropy;
  roughnessMap.colorSpace = THREE.NoColorSpace;

  return { map, normalMap, roughnessMap };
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
  private actorMixerMap = new WeakMap<THREE.Object3D, THREE.AnimationMixer>();
  private optionalMissingUrls = new Set<string>();
  private sharedAnimClips = new Map<string, THREE.AnimationClip>();
  private sharedAnimPromise: Promise<Map<string, THREE.AnimationClip>> | null = null;
  private adaptedClipCache = new Map<string, THREE.AnimationClip>();

  private readonly isMobile: boolean;
  private readonly hwMaxAnisotropy: number;
  private maxAnisotropy: number;
  private pbrCache = new Map<string, PBRTextureSet>();
  private basePbrTexCache = new Map<string, THREE.Texture>();
  private basePbrPendingClones = new Map<string, THREE.Texture[]>();
  private weaponGeomCache = new Map<WorldWeaponModelId, THREE.BufferGeometry>();
  private tacticalTexCache = new Map<string, THREE.CanvasTexture>();
  private readonly aoFallbackTracker: AoFallbackTracker = {
    bySourceTex: new WeakMap<THREE.Texture, THREE.Texture>(),
    disposables: new Set<THREE.Texture>()
  };

  // Shared per-archetype materials & geometries (slashes draw calls & material state switches!)
  private archetypeMatCache = new Map<string, THREE.MeshStandardMaterial>();
  private hitFlashMatCache = new Map<string, THREE.MeshStandardMaterial>();
  private visorMatCache = new Map<string, THREE.MeshStandardMaterial>();
  private attachmentGeomCache = new Map<string, THREE.BufferGeometry>();
  private attachmentMatCache = new Map<string, THREE.MeshStandardMaterial>();

  private weaponSurfaceTex: THREE.CanvasTexture;
  private weaponNormalTex: THREE.CanvasTexture;
  private weaponRoughnessTex: THREE.CanvasTexture;
  private sharedWeaponMat: THREE.MeshStandardMaterial;
  private sharedLaserGeom: THREE.CylinderGeometry;
  private sharedLaserMat: THREE.MeshBasicMaterial;
  private weaponSocketManifest: WeaponSocketManifest | null = null;
  private readonly _footIKOut: FootIKOutput = { pelvisOffsetY: 0, leftGroundY: 0, rightGroundY: 0 };
  private disposed = false;

  constructor(renderer: WebGPURenderer | THREE.WebGLRenderer) {
    this.isMobile = detectMobileDevice();
    const r = renderer as unknown as {
      getMaxAnisotropy?: () => number;
      capabilities?: { getMaxAnisotropy?: () => number };
    };
    const reported =
      typeof r.getMaxAnisotropy === 'function'
        ? r.getMaxAnisotropy()
        : typeof r.capabilities?.getMaxAnisotropy === 'function'
          ? r.capabilities.getMaxAnisotropy()
          : 1;
    this.hwMaxAnisotropy = Math.min(16, Math.max(1, Math.floor(reported) || 1));
    this.maxAnisotropy = this.isMobile ? 1 : this.hwMaxAnisotropy;
    this.cdnPrefix = (import.meta.env.VITE_ASSET_CDN_URL as string | undefined)?.replace(/\/$/, '') ?? '';

    this.texLoader = new THREE.TextureLoader();
    this.gltfLoader = new GLTFLoader();
    this.ktx2Loader = new KTX2Loader();
    this.ktx2Loader.setTranscoderPath(this.resolveUrl('basis/'));
    try {
      this.ktx2Loader.detectSupport(renderer as unknown as THREE.WebGLRenderer);
    } catch {
      // Safe fallback
    }
    this.gltfLoader.setKTX2Loader(this.ktx2Loader);

    const weaponMaps = createWeaponSurfaceTextures(this.isMobile, this.maxAnisotropy);
    this.weaponSurfaceTex = weaponMaps.map;
    this.weaponNormalTex = weaponMaps.normalMap;
    this.weaponRoughnessTex = weaponMaps.roughnessMap;
    this.sharedWeaponMat = this.isMobile
      ? new THREE.MeshStandardMaterial({
          map: this.weaponSurfaceTex,
          normalMap: this.weaponNormalTex,
          normalScale: new THREE.Vector2(0.42, 0.42),
          roughnessMap: this.weaponRoughnessTex,
          color: 0xffffff,
          vertexColors: true,
          roughness: 1.0,
          metalness: 0.65
        })
      : new THREE.MeshPhysicalMaterial({
          map: this.weaponSurfaceTex,
          normalMap: this.weaponNormalTex,
          normalScale: new THREE.Vector2(0.55, 0.55),
          roughnessMap: this.weaponRoughnessTex,
          color: 0xffffff,
          vertexColors: true,
          roughness: 1.0,
          metalness: 0.72,
          specularIntensity: 0.9,
          clearcoat: 0.08,
          clearcoatRoughness: 0.42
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
   * Loads and caches the shared Mixamo animation pack PLUS the AAA v2 baked weapon-family pack (`anims_aaa_v2.glb`)
   * and Blender-solved `weapon_sockets.json` manifest (gracefully falling back if v2 pack is absent).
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

      // Opportunistically load baked 6-stage AAA weapon-family clips (`anims_aaa_v2.glb`)
      try {
        const aaaGltf = await this.gltfLoader.loadAsync(this.resolveUrl(AAA_ANIM_PACK_URL));
        this.gltfCache.set(AAA_ANIM_PACK_URL, aaaGltf);
        this.gltfUrlByObj.set(aaaGltf, AAA_ANIM_PACK_URL);
        for (const clip of aaaGltf.animations) {
          this.sharedAnimClips.set(clip.name, clip);
        }
      } catch {
        // Optional v2 pack not yet present — shared Mixamo clips + runtime LayeredAnim/IK provide full coverage
      }

      // Opportunistically load Blender-solved weapon socket manifest
      try {
        const resp = await fetch(this.resolveUrl(WEAPON_SOCKETS_URL));
        if (resp.ok) {
          this.weaponSocketManifest = (await resp.json()) as WeaponSocketManifest;
          setWeaponSocketManifest(this.weaponSocketManifest);
          const fam = this.weaponSocketManifest?.families;
          if (fam?.rifle_2h?.pos) {
            FIREARM_SOCKET_POS.set(fam.rifle_2h.pos[0], fam.rifle_2h.pos[1], fam.rifle_2h.pos[2]);
          }
          if (fam?.rifle_2h?.quat) {
            FIREARM_SOCKET_QUAT.set(
              fam.rifle_2h.quat[0],
              fam.rifle_2h.quat[1],
              fam.rifle_2h.quat[2],
              fam.rifle_2h.quat[3]
            ).normalize();
            FIREARM_SOCKET_ROT.setFromQuaternion(FIREARM_SOCKET_QUAT, 'XYZ');
          }
          if (fam?.pistol_2h?.pos) {
            GLOCK_SOCKET_POS.set(fam.pistol_2h.pos[0], fam.pistol_2h.pos[1], fam.pistol_2h.pos[2]);
          }
          if (fam?.melee_1h?.pos) {
            CROWBAR_SOCKET_POS.set(fam.melee_1h.pos[0], fam.melee_1h.pos[1], fam.melee_1h.pos[2]);
          }
          if (fam?.melee_1h?.eulerXYZ) {
            CROWBAR_SOCKET_ROT.set(
              fam.melee_1h.eulerXYZ[0],
              fam.melee_1h.eulerXYZ[1],
              fam.melee_1h.eulerXYZ[2],
              'XYZ'
            );
          }
          if (fam?.trauma_injector?.pos) {
            INJECTOR_SOCKET_POS.set(
              fam.trauma_injector.pos[0],
              fam.trauma_injector.pos[1],
              fam.trauma_injector.pos[2]
            );
          }
          if (fam?.trauma_injector?.quat) {
            INJECTOR_SOCKET_QUAT.set(
              fam.trauma_injector.quat[0],
              fam.trauma_injector.quat[1],
              fam.trauma_injector.quat[2],
              fam.trauma_injector.quat[3]
            ).normalize();
          }
        }
      } catch {
        // Fallback to calibrated built-in socket constants
      }
      return this.sharedAnimClips;
    })();
    return this.sharedAnimPromise;
  }

  public getWeaponSocketManifest(): WeaponSocketManifest | null {
    return this.weaponSocketManifest;
  }

  /**
   * Adapts a shared Mixamo / AAA v2 AnimationClip ONCE per (modelFile, clipName):
   * 1. Matches exact bone names first, falling back to suffix-stripped Mixamo bone names (`mixamorig:X` <-> `mixamorigX`)
   *    so colon-stripped GLBs never drop tracks or freeze in T-pose!
   * 2. Filters out missing bones (zero Three.js PropertyBinding warnings on 37-joint Mutant!).
   * 3. Scales Hips vertical translation proportionally to `restHipsY / CLIP_REF_HIPS_Y`.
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

    // Build suffix lookup map once per adaptation for colon-safe matching
    const suffixMap = new Map<string, string>();
    for (const bn of boneNames) {
      const stripped = bn.replace(/^mixamorig:?/i, '');
      suffixMap.set(stripped, bn);
    }

    const cloned = src.clone();
    const ratio = THREE.MathUtils.clamp(restHipsY / CLIP_REF_HIPS_Y, 0.55, 1.45);
    const kept: THREE.KeyframeTrack[] = [];

    for (let i = 0; i < cloned.tracks.length; i++) {
      const tr = cloned.tracks[i];
      const dotIdx = tr.name.indexOf('.');
      const nodeName = dotIdx >= 0 ? tr.name.slice(0, dotIdx) : tr.name;
      const propPart = dotIdx >= 0 ? tr.name.slice(dotIdx) : '';

      let matchedBone: string | undefined;
      if (boneNames.has(nodeName)) {
        matchedBone = nodeName;
      } else {
        const stripped = nodeName.replace(/^mixamorig:?/i, '');
        matchedBone = suffixMap.get(stripped);
      }
      if (!matchedBone) continue;

      if (matchedBone !== nodeName) {
        tr.name = `${matchedBone}${propPart}`;
      }

      if (propPart === '.position' && matchedBone.toLowerCase().includes('hips')) {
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

    const size = this.isMobile ? 512 : 2048;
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
    tex.anisotropy = this.maxAnisotropy;
    tex.needsUpdate = true;
    this.tacticalTexCache.set(palette.id, tex);
    return tex;
  }

  /**
   * On mobile: clones a GLB material into a lean MeshStandardMaterial (saves GPU shader cost).
   * On desktop: preserves full MeshPhysicalMaterial extensions (clearcoat, sheen, specular, IOR, iridescence)!
   */
  private cloneAsLeanStandardMaterial(origMat: THREE.MeshStandardMaterial): THREE.MeshStandardMaterial {
    if (!this.isMobile) {
      const cloned = origMat.clone();
      if ((cloned as THREE.MeshPhysicalMaterial).isMeshPhysicalMaterial) {
        (cloned as THREE.MeshPhysicalMaterial).sheen = 0;
      }
      applyAnisotropyToMaterial(cloned, this.maxAnisotropy);
      return cloned;
    }
    if ((origMat as THREE.MeshPhysicalMaterial).isMeshPhysicalMaterial) {
      const pm = origMat as THREE.MeshPhysicalMaterial;
      return new THREE.MeshStandardMaterial({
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
    }
    return origMat.clone();
  }

  private getOrCreateArchetypeMaterial(
    origMat: THREE.MeshStandardMaterial,
    key: string,
    configure: (mat: THREE.MeshStandardMaterial) => void
  ): THREE.MeshStandardMaterial {
    let mat = this.archetypeMatCache.get(key);
    if (!mat) {
      mat = this.cloneAsLeanStandardMaterial(origMat);
      configure(mat);
      applyAnisotropyToMaterial(mat, this.maxAnisotropy);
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
    const key = `visor_${this.isMobile ? 'm' : 'd'}_${colorHex.toString(16)}_${emissiveIntensity.toFixed(2)}`;
    let mat = this.visorMatCache.get(key);
    if (!mat) {
      if (this.isMobile) {
        mat = origMat ? origMat.clone() : new THREE.MeshStandardMaterial();
        mat.map = null;
        mat.metalnessMap = null;
        mat.roughnessMap = null;
        mat.normalMap = null;
        mat.aoMap = null;
        mat.emissiveMap = null;
        mat.color.setHex(colorHex);
        mat.emissive.setHex(colorHex);
        mat.emissiveIntensity = emissiveIntensity;
        mat.roughness = 0.2;
        mat.metalness = 0.72;
      } else {
        const glassColor = new THREE.Color(colorHex).multiplyScalar(0.55);
        mat = new THREE.MeshPhysicalMaterial({
          color: glassColor,
          emissive: colorHex,
          emissiveIntensity: Math.min(emissiveIntensity, 0.72),
          roughness: 0.08,
          metalness: 0.28,
          clearcoat: 1.0,
          clearcoatRoughness: 0.05,
          ior: 1.54,
          reflectivity: 0.9,
          specularIntensity: 1.0
        });
      }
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
    params: THREE.MeshPhysicalMaterialParameters
  ): THREE.MeshStandardMaterial {
    let mat = this.attachmentMatCache.get(key);
    if (!mat) {
      if (this.isMobile) {
        const stdParams: THREE.MeshStandardMaterialParameters = {
          color: params.color,
          vertexColors: params.vertexColors,
          map: params.map,
          normalMap: params.normalMap,
          normalScale: params.normalScale,
          roughnessMap: params.roughnessMap,
          metalnessMap: params.metalnessMap,
          aoMap: params.aoMap,
          emissive: params.emissive,
          emissiveMap: params.emissiveMap,
          emissiveIntensity: params.emissiveIntensity,
          roughness: params.roughness,
          metalness: params.metalness,
          transparent: params.transparent,
          opacity: params.opacity,
          depthWrite: params.depthWrite,
          side: params.side
        };
        mat = new THREE.MeshStandardMaterial(stdParams);
      } else {
        mat = new THREE.MeshPhysicalMaterial(params);
        applyAnisotropyToMaterial(mat, this.maxAnisotropy);
      }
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
   * Pulses Commander Damien Vance's ("The Warden") recessed thermal vent core slats subtle warm bronze
   * during his overheating weakspot window (strictly <= 0.15 emissiveIntensity, zero sci-fi neon!).
   */
  public setWardenVentOverheat(actor: RiggedActorInstance, overheating: boolean): void {
    const targetMesh = actor.ventCoreMesh ?? actor.ventMesh;
    if (!targetMesh) return;
    const mat = targetMesh.material as THREE.MeshStandardMaterial;
    if (!mat || !mat.emissive) return;
    if (overheating) {
      mat.color.setHex(0xb8662a);
      mat.emissive.setHex(0x9e4b16);
      mat.emissiveIntensity = 0.15;
    } else {
      mat.color.setHex(0x5c3e26);
      mat.emissive.setHex(0x6e421c);
      mat.emissiveIntensity = 0.10;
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

  public getMaxAnisotropy(): number {
    return this.maxAnisotropy;
  }

  /**
   * Live-updates texture anisotropy across cached PBR/weapon/tactical/GLTF textures and an optional active scene.
   * Clamps to hardware max and 1..2 on mobile; updates WebGL2 sampler state in-place (zero pixel re-upload!).
   */
  public setMaxAnisotropy(cap: number, scene?: THREE.Object3D, glRenderer?: THREE.WebGLRenderer): void {
    const maxAllowed = this.isMobile ? Math.min(2, this.hwMaxAnisotropy) : this.hwMaxAnisotropy;
    const clamped = Math.max(1, Math.min(maxAllowed, Math.floor(cap) || 1));
    const changed = clamped !== this.maxAnisotropy;
    this.maxAnisotropy = clamped;

    let liveGl: LiveAnisoGlContext | null = null;
    let prevBoundTex: WebGLTexture | null = null;
    if (glRenderer && typeof glRenderer.getContext === 'function') {
      const gl = glRenderer.getContext();
      const ext = glRenderer.extensions?.get?.('EXT_texture_filter_anisotropic') as
        | { TEXTURE_MAX_ANISOTROPY_EXT: number }
        | null
        | undefined;
      const props = (glRenderer as unknown as { properties?: LiveAnisoGlContext['properties'] }).properties;
      if (gl && ext && typeof ext.TEXTURE_MAX_ANISOTROPY_EXT === 'number' && props && typeof props.get === 'function') {
        prevBoundTex = gl.getParameter(gl.TEXTURE_BINDING_2D) as WebGLTexture | null;
        liveGl = { gl, ext, properties: props, seen: new Set<WebGLTexture>() };
      }
    }

    try {
      if (changed) {
        applyAnisotropyToTexture(this.weaponSurfaceTex, clamped, liveGl);
        applyAnisotropyToTexture(this.weaponNormalTex, clamped, liveGl);
        applyAnisotropyToTexture(this.weaponRoughnessTex, clamped, liveGl);

        for (const tex of this.basePbrTexCache.values()) {
          applyAnisotropyToTexture(tex, clamped, liveGl);
        }
        for (const set of this.pbrCache.values()) {
          applyAnisotropyToTexture(set.diff, clamped, liveGl);
          applyAnisotropyToTexture(set.nor, clamped, liveGl);
          applyAnisotropyToTexture(set.arm, clamped, liveGl);
        }
        for (const tex of this.tacticalTexCache.values()) {
          applyAnisotropyToTexture(tex, clamped, liveGl);
        }
        for (const mat of this.archetypeMatCache.values()) {
          applyAnisotropyToMaterial(mat, clamped, liveGl);
        }
        for (const mat of this.hitFlashMatCache.values()) {
          applyAnisotropyToMaterial(mat, clamped, liveGl);
        }
        for (const mat of this.visorMatCache.values()) {
          applyAnisotropyToMaterial(mat, clamped, liveGl);
        }
        for (const mat of this.attachmentMatCache.values()) {
          applyAnisotropyToMaterial(mat, clamped, liveGl);
        }
        for (const gltf of this.gltfCache.values()) {
          applyAnisotropyToScene(gltf.scene, clamped, liveGl);
        }
      }

      if (scene) {
        applyAnisotropyToScene(scene, clamped, liveGl);
      }
    } finally {
      if (liveGl) {
        liveGl.gl.bindTexture(liveGl.gl.TEXTURE_2D, prevBoundTex);
      }
    }
  }

  public resolveUrl(relativePath: string): string {
    const clean = relativePath.replace(/^\//, '');
    if (this.cdnPrefix) {
      return `${this.cdnPrefix}/${clean}`;
    }
    return `./${clean}`;
  }

  private isStaticSetpieceGLB(relativePath: string): boolean {
    return /(?:uh60_blackhawk|ward5_setpieces|sector7_car07|sektor9_coldvault)\.glb$/i.test(relativePath);
  }

  public async loadGLTF(relativePath: string): Promise<GLTF> {
    const isCharacterModel =
      relativePath.includes('assets/models/') &&
      !relativePath.endsWith('mixamo_anims_shared.glb') &&
      !this.isStaticSetpieceGLB(relativePath);

    const cached = this.gltfCache.get(relativePath);
    if (cached) {
      if (isCharacterModel) {
        await this.loadSharedAnimations();
      }
      return cached;
    }

    let pending = this.gltfPending.get(relativePath);
    if (!pending) {
      pending = (async () => {
        const animPromise = isCharacterModel ? this.loadSharedAnimations() : Promise.resolve(this.sharedAnimClips);
        const [gltf] = await Promise.all([this.gltfLoader.loadAsync(this.resolveUrl(relativePath)), animPromise]);
        if (isCharacterModel) {
          mergeSameMaterialSkinnedMeshes(gltf.scene);
        }
        applyAnisotropyToScene(gltf.scene, this.maxAnisotropy);
        gltf.scene.traverse((obj) => {
          const mesh = obj as THREE.Mesh;
          if (!mesh.isMesh || !mesh.material) return;
          const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
          for (let i = 0; i < mats.length; i++) syncAoMapChannel(mesh.geometry, mats[i], this.aoFallbackTracker);
        });
        this.gltfCache.set(relativePath, gltf);
        this.gltfUrlByObj.set(gltf, relativePath);
        this.gltfPending.delete(relativePath);
        return gltf;
      })();
      this.gltfPending.set(relativePath, pending);
    }
    return pending;
  }

  /**
   * Non-throwing optional loader for static setpiece / vehicle GLBs (`uh60_blackhawk.glb`, etc.).
   * Validates the binary `glTF` header so Vite's SPA HTML fallback never triggers parse errors.
   */
  public async tryLoadOptionalGLTF(relativePath: string): Promise<GLTF | null> {
    const cached = this.gltfCache.get(relativePath);
    if (cached) return cached;
    if (this.optionalMissingUrls.has(relativePath) || typeof fetch !== 'function') return null;

    try {
      const resolvedUrl = this.resolveUrl(relativePath);
      const res = await fetch(resolvedUrl);
      if (!res.ok) {
        this.optionalMissingUrls.add(relativePath);
        return null;
      }
      const ctype = (res.headers.get('content-type') || '').toLowerCase();
      if (ctype.includes('text/html')) {
        this.optionalMissingUrls.add(relativePath);
        return null;
      }
      const buf = await res.arrayBuffer();
      if (buf.byteLength < 12) {
        this.optionalMissingUrls.add(relativePath);
        return null;
      }
      const magic = new DataView(buf).getUint32(0, true);
      if (magic !== 0x46546c67) {
        this.optionalMissingUrls.add(relativePath);
        return null;
      }
      const basePath = resolvedUrl.slice(0, resolvedUrl.lastIndexOf('/') + 1);
      const gltf = await new Promise<GLTF>((resolve, reject) => {
        this.gltfLoader.parse(buf, basePath, resolve, reject);
      });
      gltf.scene.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        if (mesh.isMesh) {
          if (mesh.geometry) mesh.geometry.userData.sharedGeometry = true;
          if (mesh.material) {
            const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
            for (const m of mats) {
              m.userData.sharedMaterial = true;
              applyAnisotropyToMaterial(m, this.maxAnisotropy);
              syncAoMapChannel(mesh.geometry, m, this.aoFallbackTracker);
            }
          }
        }
      });
      this.gltfCache.set(relativePath, gltf);
      this.gltfUrlByObj.set(gltf, relativePath);
      return gltf;
    } catch {
      this.optionalMissingUrls.add(relativePath);
      return null;
    }
  }

  public getCachedGLTF(relativePath: string): GLTF | null {
    return this.gltfCache.get(relativePath) ?? null;
  }

  public instantiatePropFromCache(
    relativePath: string,
    nodeName?: string,
    opts?: { castShadow?: boolean; receiveShadow?: boolean }
  ): THREE.Object3D | null {
    const gltf = this.gltfCache.get(relativePath);
    if (!gltf) return null;
    const src = nodeName ? gltf.scene.getObjectByName(nodeName) : gltf.scene;
    if (!src) return null;
    const cloned = src.clone(true);
    const castShadow = opts?.castShadow ?? false;
    const receiveShadow = opts?.receiveShadow ?? true;
    cloned.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (mesh.isMesh) {
        mesh.castShadow = castShadow;
        mesh.receiveShadow = receiveShadow;
        if (mesh.geometry) mesh.geometry.userData.sharedGeometry = true;
        if (mesh.material) {
          const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
          for (const m of mats) {
            m.userData.sharedMaterial = true;
          }
        }
      }
    });
    const wrapper = new THREE.Group();
    wrapper.name = src.name || 'GLTFPropWrapper';
    wrapper.add(cloned);
    return wrapper;
  }

  private sharedModelsPreloaded = false;

  public async preloadSharedModels(): Promise<void> {
    if (this.sharedModelsPreloaded) return;
    this.sharedModelsPreloaded = true;
    const sharedPaths = [
      // Real free-license 3D weapons (Poly Haven CC0 / BlenderKit Free, normalized +Z forward, 1-2 DC)
      'assets/models/weapons/m4a1.glb',
      'assets/models/weapons/benelli_m4.glb',
      'assets/models/weapons/mp5a3.glb',
      'assets/models/weapons/vector_45.glb',
      'assets/models/weapons/remington_700.glb',
      'assets/models/weapons/glock17_sup.glb',
      'assets/models/weapons/tactical_pistol.glb',
      'assets/models/weapons/compound_bow.glb',
      'assets/models/weapons/barbed_crowbar.glb',
      'assets/models/weapons/purge_shield.glb',
      'assets/models/weapons/frag_grenade.glb',
      'assets/models/weapons/smoke_grenade.glb',
      // Articulated quad FPP viewmodel arms/hands master (52j, 16,080t, 4 materials)
      FPP_HANDS_URL,
      // Shared ruined skyline buildings & common arena cover/destructibles
      'assets/models/props/skyline_bldg_1.glb',
      'assets/models/props/concrete_barrier.glb',
      'assets/models/props/oil_barrel.glb',
      'assets/models/props/military_crate.glb'
    ];
    await Promise.all(sharedPaths.map((p) => this.tryLoadOptionalGLTF(p)));
  }

  /** Returns the cached `fpp_hands_master.glb` root scene if already loaded, else null. */
  public getFppHandsMaster(): THREE.Group | null {
    return this.gltfCache.get(FPP_HANDS_URL)?.scene ?? null;
  }

  /** Triggers loading `fpp_hands_master.glb` if absent and resolves with its root scene (graceful null on error). */
  public ensureFppHandsLoaded(): Promise<THREE.Group | null> {
    const existing = this.getFppHandsMaster();
    if (existing) return Promise.resolve(existing);
    return this.tryLoadOptionalGLTF(FPP_HANDS_URL).then((g) => g?.scene ?? null);
  }

  public async preloadArenaSetpieces(arenaId: string): Promise<void> {
    const paths = ['assets/models/uh60_blackhawk.glb'];
    if (arenaId === 'ward5') {
      paths.push(
        'assets/models/ward5_setpieces.glb',
        'assets/models/props/hospital_bed.glb',
        'assets/models/props/ambulance_van.glb',
        'assets/models/props/medical_trolley.glb',
        'assets/models/props/wheelchair.glb',
        'assets/models/props/medical_box.glb',
        'assets/models/props/bio_curtain.glb',
        'assets/models/props/quarantine_tarp.glb'
      );
    } else if (arenaId === 'sector7') {
      paths.push(
        'assets/models/sector7_car07.glb',
        'assets/models/props/humvee_m1009.glb',
        'assets/models/props/covered_car.glb',
        'assets/models/props/generator.glb',
        'assets/models/props/ammo_box.glb'
      );
    } else if (arenaId === 'sektor9') {
      paths.push(
        'assets/models/sektor9_coldvault.glb',
        'assets/models/props/shipping_container.glb',
        'assets/models/props/generator.glb',
        'assets/models/props/tool_cart.glb',
        'assets/models/props/power_box.glb'
      );
    } else if (arenaId === 'new_meridian') {
      paths.push(
        'assets/models/ward5_setpieces.glb',
        'assets/models/sector7_car07.glb',
        'assets/models/sektor9_coldvault.glb',
        'assets/models/props/bio_curtain.glb',
        'assets/models/props/quarantine_tarp.glb',
        'assets/models/props/ambulance_van.glb',
        'assets/models/props/humvee_m1009.glb',
        'assets/models/props/covered_car.glb',
        'assets/models/props/hospital_bed.glb',
        'assets/models/props/medical_trolley.glb',
        'assets/models/props/medical_box.glb',
        'assets/models/props/shipping_container.glb',
        'assets/models/props/generator.glb',
        'assets/models/props/tool_cart.glb',
        'assets/models/props/power_box.glb',
        'assets/models/props/ammo_box.glb',
        'assets/models/props/rubble_pile.glb',
        'assets/models/props/flood_light.glb'
      );
    }
    await Promise.all([this.preloadSharedModels(), ...paths.map((p) => this.tryLoadOptionalGLTF(p))]);
  }

  /**
   * Disposes & evicts arena-exclusive GLB templates (and their embedded GPU textures) that belong ONLY
   * to other arenas, keeping GPU texture memory flat across Ward 5 -> Sector 7 -> Sektor-9 swaps!
   */
  public evictOtherArenaSetpieces(keepArenaId: string): void {
    const arenaExclusive: Record<string, readonly string[]> = {
      ward5: [
        'assets/models/ward5_setpieces.glb',
        'assets/models/props/hospital_bed.glb',
        'assets/models/props/ambulance_van.glb',
        'assets/models/props/medical_trolley.glb',
        'assets/models/props/wheelchair.glb',
        'assets/models/props/medical_box.glb',
        'assets/models/props/bio_curtain.glb',
        'assets/models/props/quarantine_tarp.glb'
      ],
      sector7: [
        'assets/models/sector7_car07.glb',
        'assets/models/props/humvee_m1009.glb',
        'assets/models/props/covered_car.glb',
        'assets/models/props/ammo_box.glb'
      ],
      sektor9: [
        'assets/models/sektor9_coldvault.glb',
        'assets/models/props/shipping_container.glb',
        'assets/models/props/tool_cart.glb',
        'assets/models/props/power_box.glb'
      ],
      new_meridian: [
        'assets/models/props/rubble_pile.glb',
        'assets/models/props/flood_light.glb'
      ]
    };
    const keepSet = new Set<string>(
      keepArenaId === 'new_meridian'
        ? [
            ...arenaExclusive.ward5,
            ...arenaExclusive.sector7,
            ...arenaExclusive.sektor9,
            ...arenaExclusive.new_meridian
          ]
        : (arenaExclusive[keepArenaId] ?? [])
    );
    if (keepArenaId === 'sector7' || keepArenaId === 'sektor9' || keepArenaId === 'new_meridian') {
      keepSet.add('assets/models/props/generator.glb');
    }

    const toEvict = new Set<string>();
    for (const [arenaKey, list] of Object.entries(arenaExclusive)) {
      if (arenaKey === keepArenaId) continue;
      for (let i = 0; i < list.length; i++) {
        if (!keepSet.has(list[i])) toEvict.add(list[i]);
      }
    }
    if (!keepSet.has('assets/models/props/generator.glb')) {
      toEvict.add('assets/models/props/generator.glb');
    }

    for (const relPath of toEvict) {
      const gltf = this.gltfCache.get(relPath);
      if (!gltf) continue;
      this.gltfCache.delete(relPath);
      this.gltfUrlByObj.delete(gltf);
      const disposedTex = new Set<THREE.Texture>();
      gltf.scene.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        if (!mesh.isMesh) return;
        mesh.geometry?.dispose();
        const mats = Array.isArray(mesh.material) ? mesh.material : mesh.material ? [mesh.material] : [];
        for (let i = 0; i < mats.length; i++) {
          const m = mats[i];
          disposeMaterialTextures(m, disposedTex);
          m.dispose();
        }
      });
      for (const tex of disposedTex) {
        this.aoFallbackTracker.disposables.delete(tex);
      }
    }
  }

  public loadPBRSet(name: string, repeatX = 1, repeatY = 1): PBRTextureSet {
    const key = `${name}_${repeatX}_${repeatY}`;
    const existing = this.pbrCache.get(key);
    if (existing) return existing;

    const isMobile = this.isMobile;
    const targetAniso = isMobile ? Math.min(2, this.maxAnisotropy) : this.maxAnisotropy;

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
              clones[i].source = loaded.source;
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
        // THREE.Texture.clone() calls copy() which sets needsUpdate=true (version=1) even when
        // baseTex.image is still null — causing WebGPURenderer.updateTexture() to throw on image.complete.
        // Hold version at 0 until the base texture's onLoad callback resolves.
        tex.version = 0;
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
    let neckBone: THREE.Bone | null = null;
    let leftUpLegBone: THREE.Bone | null = null;
    let leftLegBone: THREE.Bone | null = null;
    let leftFootBone: THREE.Bone | null = null;
    let leftToeBone: THREE.Bone | null = null;
    let rightUpLegBone: THREE.Bone | null = null;
    let rightLegBone: THREE.Bone | null = null;
    let rightFootBone: THREE.Bone | null = null;
    let rightToeBone: THREE.Bone | null = null;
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
        if (bn.endsWith('Neck') && !neckBone) neckBone = bone;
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
        if (bn.endsWith('LeftToeBase') && !leftToeBone) leftToeBone = bone;
        if (bn.endsWith('RightUpLeg') && !rightUpLegBone) rightUpLegBone = bone;
        if (bn.endsWith('RightLeg') && !bn.endsWith('UpLeg') && !rightLegBone) rightLegBone = bone;
        if (bn.endsWith('RightFoot') && !rightFootBone) rightFootBone = bone;
        if (bn.endsWith('RightToeBase') && !rightToeBone) rightToeBone = bone;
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
          // On mobile: matte clamp hides Mixamo specular flicker.
          // On desktop: trust PBR maps whenever roughnessMap/metalnessMap is present; apply only a
          // gentle dielectric floor to untextured legacy Mixamo assets (e.g. Maw 0.14/0.40, Yaku/Parasite 0.30/0.40)
          // so they read as wet organic flesh instead of chrome mirrors before M3 ships!
          matKey = `z_${this.isMobile ? 'm' : 'd'}_${modelFile}_${origMat?.name ?? sm.name}_${tintHex.toString(16)}`;
          const configureZombie = (m: THREE.MeshStandardMaterial) => {
            m.color.setHex(tintHex);
            if (this.isMobile) {
              if (!m.roughnessMap) {
                m.roughness = Math.max(m.roughness ?? 0.85, 0.86);
                m.metalness = Math.min(m.metalness ?? 0.04, 0.06);
              } else {
                m.roughness = Math.max(m.roughness, 0.78);
                m.metalness = Math.min(m.metalness, 0.12);
              }
            } else if (!m.roughnessMap && !m.metalnessMap) {
              m.roughness = Math.max(m.roughness ?? 0.68, 0.56);
              m.metalness = Math.min(m.metalness ?? 0.06, 0.12);
            }
            m.emissive.setHex(emHex);
            m.emissiveIntensity = emInt;
          };
          assignedMat = shareMaterials
            ? this.getOrCreateArchetypeMaterial(origMat, matKey, configureZombie)
            : (() => {
                const c = this.cloneAsLeanStandardMaterial(origMat);
                configureZombie(c);
                return c;
              })();
        } else {
          // Human rigs: Playable Survivors & authored hero/boss GLBs keep their exact GLB-authored baseColorFactor
          // and full PBR roughness/metalness response on desktop; untextured legacy Mixamo skin/fabric stays non-mirror!
          const effTint = preserveOrig ? origMat.color.getHex() : tintHex;
          matKey = `h_${this.isMobile ? 'm' : 'd'}_${modelFile}_${origMat?.name ?? sm.name}_${effTint.toString(16)}_${emHex.toString(16)}`;
          const configureHuman = (m: THREE.MeshStandardMaterial) => {
            if (!preserveOrig) {
              m.color.setHex(tintHex);
            }
            if (this.isMobile) {
              if (!m.roughnessMap) {
                m.roughness = Math.max(m.roughness ?? 0.75, 0.72);
                m.metalness = Math.min(m.metalness ?? 0.1, 0.18);
              }
            } else if (!m.roughnessMap && !m.metalnessMap) {
              // Preserve authored metallic sub-parts (buckles, tanks, steel) while preventing glossy legacy Mixamo skin/suits
              const mNameLower = `${m.name || ''} ${sm.name || ''}`.toLowerCase();
              const isSkinOrCloth =
                mNameLower.includes('head') ||
                mNameLower.includes('face') ||
                mNameLower.includes('skin') ||
                mNameLower.includes('soldier_body');
              m.roughness = Math.max(m.roughness ?? 0.60, isSkinOrCloth ? 0.56 : 0.36);
              if (isSkinOrCloth) {
                m.metalness = Math.min(m.metalness ?? 0.05, 0.10);
              }
            }
            m.emissive.setHex(emHex);
            m.emissiveIntensity = emInt;
          };
          assignedMat = shareMaterials
            ? this.getOrCreateArchetypeMaterial(origMat, matKey, configureHuman)
            : (() => {
                const c = this.cloneAsLeanStandardMaterial(origMat);
                configureHuman(c);
                return c;
              })();
        }

        syncAoMapChannel(sm.geometry, assignedMat, this.aoFallbackTracker);
        sm.material = assignedMat;
        baseMaterials.push(assignedMat);
        materialKeys.push(matKey);
        if (!shareMaterials) {
          materials.push(assignedMat);
        }
      }
    });

    // Capture clean T-pose 30-bone finger bind quaternions & exact unscaled arm/palm lengths BEFORE mixer plays!
    const weaponRig = !options.isZombie
      ? buildActorWeaponRig(
          cloned,
          modelFile,
          leftArmBone,
          leftForeArmBone,
          leftHandBone,
          rightArmBone,
          rightForeArmBone,
          rightHandBone
        )
      : undefined;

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
    this.actorMixerMap.set(root, mixer);
    this.actorMixerMap.set(cloned, mixer);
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

    // Measure live rest-pose ankle height above root y = 0 for accurate ramp & crouch Foot IK
    root.updateMatrixWorld(true);
    let measuredAnkleY = 0.095;
    if (leftFootBone) {
      _ikTargetW.setFromMatrixPosition((leftFootBone as THREE.Bone).matrixWorld);
      measuredAnkleY = THREE.MathUtils.clamp(_ikTargetW.y, 0.065, 0.165);
    }

    const _preAimQuats: PreAimQuatCache = {
      hipsPos: new THREE.Vector3(),
      hips: new THREE.Quaternion(),
      spineRoot: new THREE.Quaternion(),
      spine: new THREE.Quaternion(),
      spine2: new THREE.Quaternion(),
      neck: new THREE.Quaternion(),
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
      leftToe: new THREE.Quaternion(),
      rightUpLeg: new THREE.Quaternion(),
      rightLeg: new THREE.Quaternion(),
      rightFoot: new THREE.Quaternion(),
      rightToe: new THREE.Quaternion()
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
      playAction: (rawName, fadeSec, loopOnce, forceInterrupt = false, initialPhase?: number) => {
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
        if (initialPhase !== undefined && Number.isFinite(initialPhase)) {
          const dur = targetAction.getClip().duration;
          if (dur > 0.05) {
            const norm = ((initialPhase % 1) + 1) % 1;
            targetAction.time = norm * dur;
          }
        }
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
      neckBone,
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
      leftToeBone,
      rightUpLegBone,
      rightLegBone,
      rightFootBone,
      rightToeBone,
      restHipsY,
      ankleRestHeightY: measuredAnkleY,
      weaponRig,
      boneNames,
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
      if (actor.layeredAnim) return; // LayeredAnimController manages its own upper/lower blending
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
   * Attaches a zero-allocation Upper/Lower `LayeredAnimController` to a human RiggedActorInstance.
   * Prefers baked 6-stage AAA weapon-family clips (`Idle_<fam>`, `RunStop_L_<fam>`, `Turn_L_<fam>`, etc. from
   * `anims_aaa_v2.glb`) and seamlessly falls back to `mixamo_anims_shared.glb` when a family isn't baked yet.
   */
  public attachLayeredAnimController(
    actor: RiggedActorInstance,
    weaponFamily: WeaponGripFamily = 'rifle_2h'
  ): LayeredAnimController {
    const modelFile = actor.modelUrl.split('/').pop() ?? actor.modelUrl;
    const bones = actor.boneNames ?? new Set<string>();
    const pick = (aaaBase: string, fallbackActionKey?: ActorActionName): THREE.AnimationClip | undefined => {
      const famClip = this.getOrAdaptSharedClip(modelFile, `${aaaBase}_${weaponFamily}`, actor.restHipsY, bones, weaponFamily);
      if (famClip) return famClip;
      if (weaponFamily !== 'rifle_2h') {
        const rifleClip = this.getOrAdaptSharedClip(modelFile, `${aaaBase}_rifle_2h`, actor.restHipsY, bones, 'rifle_2h');
        if (rifleClip) return rifleClip;
      }
      if (fallbackActionKey && actor.actions[fallbackActionKey]) {
        return actor.actions[fallbackActionKey].getClip();
      }
      return undefined;
    };

    const lowerClips: Partial<Record<LowerLocoSlot, THREE.AnimationClip>> = {
      idle: pick('Idle', 'idle'),
      walk: pick('Walk', 'walk'),
      run: pick('Run', 'run'),
      sprint: pick('Sprint_Carry'),
      crouch_idle: pick('Crouch_Idle', 'crouch_idle'),
      crouch_walk: pick('Crouch_Walk', 'crouch'),
      runstop_l: pick('RunStop_L'),
      runstop_r: pick('RunStop_R'),
      turn_l: pick('Turn_L'),
      turn_r: pick('Turn_R'),
      vault: pick('Vault'),
      death: pick('Death', 'death')
    };

    const upperClips: Partial<Record<Exclude<UpperActionSlot, 'none'>, THREE.AnimationClip>> = {
      reload: pick('Reload', 'reload'),
      bow: pick('Bow_Draw', 'bow'),
      ads: pick('ADS_Hold'),
      fire_recoil: pick('Fire_Recoil'),
      hit_react: pick('HitReact')
    };

    // Stop legacy single-track actions so LayeredAnimController owns the mixer weights exclusively
    actor.mixer.stopAllAction();
    const ctrl = new LayeredAnimController(actor.mixer, lowerClips, upperClips, Object.values(actor.actions));
    actor.layeredAnim = ctrl;
    return ctrl;
  }

  /**
   * Zero-allocation O(1) Ground-Contact & Ramp Slope Foot IK wrapper for players & human AI.
   * Keeps both boots grounded flush on Sektor-9 17.2° ramps and prevents crouch left-boot floor sink.
   */
  public applyGroundFootIK(
    actor: RiggedActorInstance,
    getGroundHeight: (x: number, z: number) => number,
    leftPlantWeight: number,
    rightPlantWeight: number,
    overallWeight = 1.0
  ): void {
    if (
      actor.isDeadAnim ||
      overallWeight <= 0.01 ||
      !actor.hipsBone ||
      !actor.leftUpLegBone ||
      !actor.leftLegBone ||
      !actor.leftFootBone ||
      !actor.rightUpLegBone ||
      !actor.rightLegBone ||
      !actor.rightFootBone
    ) {
      return;
    }
    const scaledAnkle = actor.ankleRestHeightY * Math.max(0.5, actor.baseScale || 1.0);
    solveGroundFootIK(
      actor.root,
      actor.hipsBone,
      actor.leftUpLegBone,
      actor.leftLegBone,
      actor.leftFootBone,
      actor.rightUpLegBone,
      actor.rightLegBone,
      actor.rightFootBone,
      getGroundHeight,
      scaledAnkle,
      leftPlantWeight,
      rightPlantWeight,
      overallWeight,
      this._footIKOut
    );
  }

  /**
   * Builds high-detail multi-part vertex-colored weapon BufferGeometries merged into 1 draw call each.
   * Supports all 6 player weapons plus the `remington_700` scoped bolt-action sniper rifle!
   */
  private getMergedWeaponGeometry(weaponId: WorldWeaponModelId): THREE.BufferGeometry {
    const cached = this.weaponGeomCache.get(weaponId);
    if (cached) return cached;

    const STEEL = 0x262c34;
    const DARK_STEEL = 0x161a20;
    const MATTE_BLACK = 0x0f1217;
    const POLYMER = 0x1b1f25;
    const FDE = 0x7c6a50;
    const OD_CHASSIS = 0x3b4435;
    const LENS = 0x245d78;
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
        // Twin dark static power cables (12-seg); main taut silver bowstring & sliding carbon arrow are attached dynamically in buildWeaponModel!
        xformGeom(new THREE.CylinderGeometry(0.0026, 0.0026, 0.91, 12), -0.012, 0, -0.145, 0, 0, 0, 0x565d66),
        xformGeom(new THREE.CylinderGeometry(0.0026, 0.0026, 0.91, 12), 0.012, 0, -0.145, 0, 0, 0, 0x565d66)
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
    } else if (weaponId === 'barbed_crowbar') {
      // Barbed-Wire Crowbar — Forged hexagonal steel shaft, curved split J-hook head, chisel claw, taped grip & coiled barbed wire!
      const RUST_WIRE = 0x5c3e2e;
      const TAPE_GRIP = 0x3a3731;
      parts.push(
        // Main forged steel hexagonal shaft (grip at z=0, hook toward +Z, chisel tail at -Z)
        xformGeom(new THREE.CylinderGeometry(0.0115, 0.0115, 0.62, 6), 0, 0, 0.11, Math.PI / 2, 0, 0, DARK_STEEL),
        // Taped cloth/rubber grip sleeve centered on palm (z = -0.05 .. +0.11)
        xformGeom(new THREE.CylinderGeometry(0.0145, 0.0142, 0.165, 10), 0, 0, 0.03, Math.PI / 2, 0, 0, TAPE_GRIP),
        xformGeom(new THREE.TorusGeometry(0.0148, 0.0025, 6, 12), 0, 0, -0.048, 0, 0, 0, MATTE_BLACK),
        xformGeom(new THREE.TorusGeometry(0.0148, 0.0025, 6, 12), 0, 0, 0.108, 0, 0, 0, MATTE_BLACK),
        // Angled forged rear chisel pry tip (-Z pommel)
        xformGeom(makeWorldChamferedBox(0.024, 0.009, 0.068, 0.002), 0, -0.012, -0.225, 0.36, 0, 0, STEEL),
        // Curved J-hook gooseneck crowbar head (+Z end) + split nail-puller prongs
        xformGeom(makeWorldChamferedBox(0.022, 0.046, 0.032, 0.004), 0, 0.018, 0.432, -0.45, 0, 0, STEEL),
        xformGeom(makeWorldChamferedBox(0.024, 0.048, 0.028, 0.004), 0, 0.054, 0.456, 0.12, 0, 0, STEEL),
        xformGeom(makeWorldChamferedBox(0.026, 0.022, 0.068, 0.0035), 0, 0.072, 0.422, 0.58, 0, 0, STEEL),
        xformGeom(makeWorldChamferedBox(0.0085, 0.012, 0.038, 0.002), -0.008, 0.052, 0.388, 0.72, 0, 0, STEEL),
        xformGeom(makeWorldChamferedBox(0.0085, 0.012, 0.038, 0.002), 0.008, 0.052, 0.388, 0.72, 0, 0, STEEL)
      );
      // Coiled 3D barbed wire wraps & radial steel barbs along upper shaft (z = 0.21 .. 0.40)
      for (let wi = 0; wi < 6; wi++) {
        const wz = 0.215 + wi * 0.034;
        const ang = wi * 1.15;
        parts.push(
          xformGeom(new THREE.TorusGeometry(0.0155, 0.0028, 6, 12), 0, 0, wz, 0.28 * Math.sin(ang), 0.28 * Math.cos(ang), 0, RUST_WIRE),
          xformGeom(
            new THREE.ConeGeometry(0.0026, 0.018, 4),
            Math.cos(ang) * 0.021,
            Math.sin(ang) * 0.021,
            wz,
            0,
            0,
            ang - Math.PI / 2,
            STEEL
          ),
          xformGeom(
            new THREE.ConeGeometry(0.0026, 0.018, 4),
            -Math.cos(ang) * 0.021,
            -Math.sin(ang) * 0.021,
            wz + 0.012,
            0,
            0,
            ang + Math.PI / 2,
            STEEL
          )
        );
      }
    } else if (weaponId === 'tactical_pistol') {
      // 9mm Tactical Service Pistol — chamfered gunmetal slide, exposed muzzle, 3-dot tritium sights, polymer rail frame + tactical light
      parts.push(
        // Chamfered brushed gunmetal slide + muzzle barrel tip
        xformGeom(makeWorldChamferedBox(0.032, 0.036, 0.205, 0.0045), 0, 0.024, 0.068, 0, 0, 0, STEEL),
        xformGeom(new THREE.CylinderGeometry(0.0085, 0.0085, 0.032, 12), 0, 0.024, 0.174, Math.PI / 2, 0, 0, DARK_STEEL),
        // High-vis 3-dot tritium front & rear sights
        xformGeom(makeWorldChamferedBox(0.007, 0.011, 0.012, 0.0015), 0, 0.045, 0.156, 0, 0, 0, MATTE_BLACK),
        xformGeom(makeWorldChamferedBox(0.026, 0.011, 0.014, 0.0015), 0, 0.045, -0.022, 0, 0, 0, MATTE_BLACK),
        // Polymer receiver frame + accessory Picatinny rail + compact underbarrel weapon light
        xformGeom(makeWorldChamferedBox(0.030, 0.024, 0.184, 0.004), 0, 0.0, 0.06, 0, 0, 0, POLYMER),
        xformGeom(makeWorldChamferedBox(0.026, 0.024, 0.056, 0.004), 0, -0.022, 0.118, 0, 0, 0, MATTE_BLACK),
        xformGeom(new THREE.CylinderGeometry(0.009, 0.009, 0.012, 10), 0, -0.022, 0.148, Math.PI / 2, 0, 0, LENS),
        // Textured ergonomic grip + trigger guard + extended mag baseplate
        xformGeom(makeWorldChamferedBox(0.032, 0.112, 0.046, 0.0065), 0, -0.064, -0.02, -0.24, 0, 0, POLYMER),
        xformGeom(makeWorldChamferedBox(0.034, 0.016, 0.052, 0.003), 0, -0.118, -0.032, -0.24, 0, 0, DARK_STEEL),
        xformGeom(makeWorldChamferedBox(0.014, 0.007, 0.054, 0.002), 0, -0.036, 0.038, 0, 0, 0, POLYMER)
      );
    } else if (weaponId === 'trauma_injector') {
      // Field Auto-Injector — brushed alloy body, olive grip collar, teal serum ampoule, stainless needle shroud & safety-orange plunger
      const SERUM_TEAL = 0x2ec4b6;
      const SAFETY_ORANGE = 0xd96b27;
      parts.push(
        xformGeom(new THREE.CylinderGeometry(0.013, 0.013, 0.115, 12), 0, 0, 0.01, Math.PI / 2, 0, 0, STEEL),
        xformGeom(new THREE.CylinderGeometry(0.0145, 0.0145, 0.048, 12), 0, 0, -0.018, Math.PI / 2, 0, 0, 0x4b5743),
        xformGeom(new THREE.CylinderGeometry(0.0105, 0.0105, 0.042, 12), 0, 0, 0.035, Math.PI / 2, 0, 0, SERUM_TEAL),
        xformGeom(new THREE.CylinderGeometry(0.0065, 0.0095, 0.032, 10), 0, 0, 0.082, Math.PI / 2, 0, 0, MATTE_BLACK),
        xformGeom(new THREE.CylinderGeometry(0.014, 0.014, 0.022, 12), 0, 0, -0.058, Math.PI / 2, 0, 0, SAFETY_ORANGE)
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
   * Builds a SINGLE/DUAL draw-call realistic PBR weapon assembly, preferring real free-license 3D GLBs
   * (`assets/models/weapons/*.glb`) when preloaded, with seamless fallback to merged procedural meshes.
   */
  public buildWeaponModel(weaponId: WorldWeaponModelId): THREE.Group {
    const g = new THREE.Group();
    g.name = `weapon_${weaponId}`;
    g.scale.set(1, 1, 1);

    const glbPath = weaponId !== 'trauma_injector' ? `assets/models/weapons/${weaponId}.glb` : '';
    const castWeaponShadow = !this.isMobile;
    const glbModel = glbPath
      ? this.instantiatePropFromCache(glbPath, undefined, {
          castShadow: castWeaponShadow,
          receiveShadow: castWeaponShadow
        })
      : null;
    if (glbModel) {
      glbModel.name = `weapon_glb_${weaponId}`;
      g.add(glbModel);
    } else {
      const mesh = new THREE.Mesh(this.getMergedWeaponGeometry(weaponId), this.sharedWeaponMat);
      mesh.castShadow = castWeaponShadow;
      mesh.receiveShadow = castWeaponShadow;
      g.add(mesh);
    }

    const muzzle = new THREE.Object3D();
    muzzle.name = 'muzzle';
    if (weaponId === 'm4a1') {
      muzzle.position.set(0, 0.068, 0.585);
    } else if (weaponId === 'benelli_m4') {
      muzzle.position.set(0, 0.055, 0.632);
    } else if (weaponId === 'mp5a3') {
      muzzle.position.set(0, 0.072, 0.288);
    } else if (weaponId === 'vector_45') {
      muzzle.position.set(0, 0.052, 0.435);
    } else if (weaponId === 'remington_700') {
      muzzle.position.set(0, 0.048, 0.805);
    } else if (weaponId === 'tactical_pistol') {
      muzzle.position.set(0, 0.042, 0.175);
    } else if (weaponId === 'glock17_sup') {
      muzzle.position.set(0, 0.020, 0.345);
    } else if (weaponId === 'compound_bow') {
      muzzle.position.set(-0.015, 0.032, 0.56);
    } else if (weaponId === 'barbed_crowbar') {
      muzzle.position.set(0, 0.055, 0.48);
    } else {
      // trauma_injector
      muzzle.position.set(0, 0.0, 0.1);
    }
    g.add(muzzle);

    // Receiver ejection port marker (0 DC) so 3rd-person spent casings eject from the receiver, never the barrel tip!
    const ejectionPort = new THREE.Object3D();
    ejectionPort.name = 'ejectionPort';
    if (weaponId === 'm4a1') {
      ejectionPort.position.set(-0.028, 0.072, 0.065);
    } else if (weaponId === 'benelli_m4') {
      ejectionPort.position.set(-0.028, 0.055, 0.04);
    } else if (weaponId === 'mp5a3') {
      ejectionPort.position.set(-0.028, 0.072, 0.02);
    } else if (weaponId === 'vector_45') {
      ejectionPort.position.set(-0.028, 0.052, 0.02);
    } else if (weaponId === 'remington_700') {
      ejectionPort.position.set(-0.028, 0.048, 0.06);
    } else if (weaponId === 'tactical_pistol') {
      ejectionPort.position.set(-0.024, 0.042, 0.05);
    } else if (weaponId === 'glock17_sup') {
      ejectionPort.position.set(-0.024, 0.020, 0.05);
    } else {
      ejectionPort.position.set(-0.028, 0.022, 0.02);
    }
    g.add(ejectionPort);

    // Off-hand TwoBoneIK target markers + live dynamic Compound Bow string & sliding carbon arrow
    if (weaponId === 'compound_bow') {
      const bowNock = new THREE.Object3D();
      bowNock.name = 'bowNock';
      bowNock.position.set(BOW_REST_NOCK_X, BOW_REST_NOCK_Y, BOW_REST_NOCK_Z);
      g.add(bowNock);

      // Sliding carbon hunting arrow (nock at local z = 0, broadhead tip at z = +0.74 -> slides cleanly with pulled string!)
      const arrowParts: THREE.BufferGeometry[] = [
        xformGeom(new THREE.CylinderGeometry(0.0048, 0.0048, 0.72, 14), 0, 0, 0.36, Math.PI / 2, 0, 0, 0x1e2228),
        xformGeom(new THREE.CylinderGeometry(0.0056, 0.0054, 0.022, 14), 0, 0, 0.712, Math.PI / 2, 0, 0, 0xb99148),
        xformGeom(new THREE.ConeGeometry(0.013, 0.056, 3), 0, 0, 0.742, Math.PI / 2, 0, 0, 0x9aa4b0),
        xformGeom(makeWorldChamferedBox(0.024, 0.0032, 0.066, 0.0006), 0, 0, 0.046, 0, 0, 0, 0x3bb0ce),
        xformGeom(makeWorldChamferedBox(0.0032, 0.024, 0.066, 0.0006), 0, 0, 0.046, 0, 0, 0, 0x3bb0ce)
      ];
      const arrowGeom = mergeAndDispose(arrowParts);
      const arrowMesh = new THREE.Mesh(arrowGeom, this.sharedWeaponMat);
      arrowMesh.name = 'bowArrow';
      arrowMesh.castShadow = castWeaponShadow;
      arrowMesh.receiveShadow = castWeaponShadow;
      arrowMesh.position.set(BOW_REST_NOCK_X, BOW_REST_NOCK_Y, BOW_REST_NOCK_Z);
      g.add(arrowMesh);

      // Dynamic 2-segment watertight 4-sided silver bowstring (48 vertices updated in-place zero-alloc on draw!)
      const strGeom = new THREE.BufferGeometry();
      const posArr = new Float32Array(48 * 3);
      const norArr = new Float32Array(48 * 3);
      const uvArr = new Float32Array(48 * 2);
      const colArr = new Float32Array(48 * 3);
      for (let vi = 0; vi < 48; vi++) {
        norArr[vi * 3 + 2] = 1;
        colArr[vi * 3 + 0] = 0.85;
        colArr[vi * 3 + 1] = 0.87;
        colArr[vi * 3 + 2] = 0.90;
      }
      strGeom.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
      strGeom.setAttribute('normal', new THREE.BufferAttribute(norArr, 3));
      strGeom.setAttribute('uv', new THREE.BufferAttribute(uvArr, 2));
      strGeom.setAttribute('color', new THREE.BufferAttribute(colArr, 3));
      const strMesh = new THREE.Mesh(strGeom, this.sharedWeaponMat);
      strMesh.name = 'bowStringMesh';
      strMesh.castShadow = castWeaponShadow;
      strMesh.receiveShadow = castWeaponShadow;
      strMesh.frustumCulled = false;
      g.add(strMesh);
      updateDynamicCompoundBowMesh(g, BOW_REST_NOCK_X, BOW_REST_NOCK_Y, BOW_REST_NOCK_Z);
    } else if (weaponId !== 'barbed_crowbar' && weaponId !== 'trauma_injector') {
      const foregrip = new THREE.Object3D();
      foregrip.name = 'foregrip';
      if (weaponId === 'glock17_sup') {
        foregrip.position.set(0.014, -0.062, 0.002);
      } else if (weaponId === 'tactical_pistol') {
        foregrip.position.set(0.014, -0.028, -0.006);
      } else if (weaponId === 'benelli_m4') {
        foregrip.position.set(0.0, 0.006, 0.260);
      } else if (weaponId === 'mp5a3') {
        foregrip.position.set(0.0, -0.038, 0.054);
      } else if (weaponId === 'vector_45') {
        foregrip.position.set(0.0, 0.020, 0.185);
      } else if (weaponId === 'remington_700') {
        foregrip.position.set(0.0, 0.006, 0.245);
      } else {
        // M4A1 ribbed handguard underside
        foregrip.position.set(0.0, 0.024, 0.255);
      }
      g.add(foregrip);

      if (weaponId === 'benelli_m4') {
        // Lightweight pooled 12ga red hull + brass head (0 DC outside reload rp ∈ [0.46..0.78])
        const shellGeom = mergeAndDispose([
          xformGeom(new THREE.CylinderGeometry(0.0102, 0.0102, 0.056, 12), 0, 0, 0.008, Math.PI / 2, 0, 0, 0x9e2520),
          xformGeom(new THREE.CylinderGeometry(0.0106, 0.0106, 0.016, 12), 0, 0, -0.024, Math.PI / 2, 0, 0, 0xc9a04c)
        ]);
        const shellMesh = new THREE.Mesh(shellGeom, this.sharedWeaponMat);
        shellMesh.name = 'reloadShell';
        shellMesh.visible = false;
        shellMesh.castShadow = false;
        shellMesh.receiveShadow = false;
        g.add(shellMesh);
      }
    }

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
        if (profile.primaryWeapon === 'tactical_pistol' || profile.primaryWeapon === 'glock17_sup') {
          actor.weaponSocket.position.copy(GLOCK_SOCKET_POS).multiplyScalar(invS);
          actor.weaponSocket.rotation.copy(FIREARM_SOCKET_ROT);
        } else if (profile.primaryWeapon === 'barbed_crowbar') {
          actor.weaponSocket.position.copy(CROWBAR_SOCKET_POS).multiplyScalar(invS);
          actor.weaponSocket.rotation.copy(CROWBAR_SOCKET_ROT);
        } else {
          actor.weaponSocket.position.copy(FIREARM_SOCKET_POS).multiplyScalar(invS);
          actor.weaponSocket.rotation.copy(FIREARM_SOCKET_ROT);
        }
      }
    }

    // Preserve GLB-authored baseColorFactor and PBR response on desktop (never blindly wipe m.color or clamp roughness/metalness!).
    // On mobile: normalize textured tint to 0xffffff and apply safe matte fallback when roughnessMap is absent.
    for (let i = 0; i < actor.meshes.length; i++) {
      const sm = actor.meshes[i];
      if (!sm.visible) continue;
      const baseRef = sm.material as THREE.MeshStandardMaterial;
      if (!baseRef?.isMeshStandardMaterial) continue;
      const matKey = `surv_pbr_${this.isMobile ? 'm' : 'd'}_${profile.id}_${sm.name}_${i}`;
      const pbrMat = this.getOrCreateArchetypeMaterial(baseRef, matKey, (m) => {
        if (this.isMobile && m.map) {
          m.color.setHex(0xffffff);
          if (!m.roughnessMap) {
            m.roughness = Math.max(m.roughness ?? 0.74, 0.7);
            m.metalness = Math.min(m.metalness ?? 0.1, 0.16);
          }
        }
        // Fix Talia's Ch11_body alphaMode=BLEND export artifact causing hood forehead bleed (removed once M2 fixes GLB!)
        if (profile.id === 'talia' && m.transparent) {
          m.alphaTest = 0.5;
          m.transparent = false;
          m.depthWrite = true;
        }
        m.emissive.setHex(0x000000);
        m.emissiveIntensity = 0.0;
      });
      syncAoMapChannel(sm.geometry, pbrMat, this.aoFallbackTracker);
      sm.material = pbrMat;
      actor.baseMaterials[i] = pbrMat;
      actor.materialKeys[i] = matKey;
    }
  }

  /**
   * Purge Corps tactical equipment (meter-scale):
   * - Dark Aegis material tinting preserving full realistic fabric/armor texture detail (never muddy black!)
   * - Commander Damien Vance ("The Warden"): unhelmeted scarred human head (`Vance_Head` / `Mat_Vance_Head`)
   *   over grounded matte slate command plate armor (`0x2b3038`, zero glowing sci-fi visors!) + subtle warm bronze vents
   * - Patrol Trooper: clean dark Aegis tint + subtle emissive amber accent (ZERO floating clipping visor mesh -> -1 DC!)
   * - Breacher / Shield / Watchman: glowing Aegis tactical visor strip on headBone
   * - 1-DC merged weapon in 1:1 `weaponSocket` + exact `muzzleObj` handle for Watchman sniper laser & gunfire tracers
   * - Dead-vertical steel Ballistic Shield on `hipsBone` pivot for Shield Enforcer + right-notch pistol aim
   */
  public decorateHumanEnemy(actor: RiggedActorInstance, spec: HumanSpec): HumanDecorationResult {
    const castGearShadow = !this.isMobile;
    // 1. Apply Purge Corps class materials
    if (spec.id === 'warden') {
      // Commander Damien Vance ("The Warden"): unhelmeted scarred human head + matte slate command armor (ZERO glowing crimson visors!)
      for (let i = 0; i < actor.meshes.length; i++) {
        const sm = actor.meshes[i];
        if (!sm.visible) continue;
        const origMat = sm.material as THREE.MeshStandardMaterial;
        if (!origMat?.isMeshStandardMaterial) continue;
        const smLower = sm.name.toLowerCase();
        const matNameLower = (origMat.name || '').toLowerCase();
        const isHeadMesh =
          smLower.includes('head') ||
          smLower.includes('face') ||
          smLower.includes('skin') ||
          smLower.includes('hair') ||
          smLower.includes('eye') ||
          matNameLower.includes('head');
        const isPrebakedVanceArmor =
          smLower.includes('vance_armor') || matNameLower.includes('vance_armor') || matNameLower.includes('vance');

        if (isHeadMesh) {
          // Preserve sculpted scarred human head textures at true 0xffffff color with zero glow!
          const matKey = `warden_head_${this.isMobile ? 'm' : 'd'}_${origMat.name || sm.name}_${i}`;
          const headMat = this.getOrCreateArchetypeMaterial(origMat, matKey, (m) => {
            m.color.setHex(0xffffff);
            if (!m.roughnessMap) {
              if (this.isMobile) {
                m.roughness = Math.max(m.roughness ?? 0.64, 0.58);
                m.metalness = Math.min(m.metalness ?? 0.05, 0.08);
              } else {
                const isEye = smLower.includes('eye') || matNameLower.includes('eye');
                m.roughness = isEye ? 0.14 : Math.max(m.roughness ?? 0.52, 0.42);
                m.metalness = Math.min(m.metalness ?? 0.02, 0.06);
              }
            }
            m.emissive.setHex(0x000000);
            m.emissiveIntensity = 0.0;
          });
          syncAoMapChannel(sm.geometry, headMat, this.aoFallbackTracker);
          sm.material = headMat;
          actor.baseMaterials[i] = headMat;
          actor.materialKeys[i] = matKey;
        } else if (isPrebakedVanceArmor) {
          // Preserve already-baked matte slate-black, burnt-orange command trim, gaiter & hair PBR on warden_vanguard.glb
          const matKey = `warden_armor_${this.isMobile ? 'm' : 'd'}_${origMat.name || sm.name}_${i}`;
          const armorMat = this.getOrCreateArchetypeMaterial(origMat, matKey, (m) => {
            if (!m.roughnessMap && !m.metalnessMap) {
              if (this.isMobile) {
                m.roughness = Math.max(m.roughness ?? WARDEN_ARMOR_PALETTE.roughness, 0.56);
                m.metalness = Math.min(m.metalness ?? WARDEN_ARMOR_PALETTE.metalness, 0.28);
              } else {
                m.roughness = Math.max(m.roughness ?? WARDEN_ARMOR_PALETTE.roughness, 0.32);
              }
            }
            m.emissive.setHex(0x000000);
            m.emissiveIntensity = 0.0;
          });
          syncAoMapChannel(sm.geometry, armorMat, this.aoFallbackTracker);
          sm.material = armorMat;
          actor.baseMaterials[i] = armorMat;
          actor.materialKeys[i] = matKey;
        } else {
          // Fallback matte slate armor bake (never glowing crimson!)
          const bakedTex = this.getOrBakeTacticalAlbedoTexture(origMat.map ?? actor.sourceDiffuseMap, WARDEN_ARMOR_PALETTE);
          const matKey = `warden_body_${this.isMobile ? 'm' : 'd'}_${bakedTex ? 't1' : 't0'}_${i}`;
          const bodyMat = this.getOrCreateArchetypeMaterial(origMat, matKey, (m) => {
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
          syncAoMapChannel(sm.geometry, bodyMat, this.aoFallbackTracker);
          sm.material = bodyMat;
          actor.baseMaterials[i] = bodyMat;
          actor.materialKeys[i] = matKey;
        }
      }
    } else {
      // Non-boss Purge Corps troopers:
      // On desktop, preserve real PBR skin/fabric/gear albedo without full-atlas tint multiply or full-mesh amber emissive wash!
      const subtleFactionTint = new THREE.Color(0xffffff);
      const specTintCol = new THREE.Color(spec.armorTint);
      subtleFactionTint.lerp(specTintCol, spec.id === 'trooper' ? 0.14 : 0.28);
      for (let i = 0; i < actor.meshes.length; i++) {
        const sm = actor.meshes[i];
        if (!sm.visible) continue;
        const origMat = sm.material as THREE.MeshStandardMaterial;
        if (!origMat?.isMeshStandardMaterial) continue;
        const smLower = sm.name.toLowerCase();
        const isTrooperHead = spec.id === 'trooper' && smLower.includes('head');
        const isSkinOrHead = smLower.includes('head') || smLower.includes('face') || smLower.includes('skin');
        const matKey = `purge_${this.isMobile ? 'm' : 'd'}_${spec.id}_${origMat.name || sm.name}_${spec.armorTint.toString(16)}_${isSkinOrHead ? 'skin' : 'gear'}`;
        const purgeMat = this.getOrCreateArchetypeMaterial(origMat, matKey, (m) => {
          if (this.isMobile) {
            m.color.setHex(spec.armorTint);
            if (!m.roughnessMap) {
              m.roughness = Math.max(m.roughness ?? 0.78, 0.76);
              m.metalness = Math.min(m.metalness ?? 0.14, 0.22);
            }
            if (spec.id === 'trooper') {
              m.emissive.setHex(isTrooperHead ? 0x5c3606 : 0x261704);
              m.emissiveIntensity = isTrooperHead ? 0.22 : 0.10;
            } else {
              m.emissive.setHex(0x000000);
              m.emissiveIntensity = 0.0;
            }
          } else {
            if (!isSkinOrHead) {
              m.color.copy(subtleFactionTint);
            } else {
              m.color.setHex(0xffffff);
            }
            if (!m.roughnessMap && !m.metalnessMap) {
              m.roughness = Math.max(m.roughness ?? 0.62, 0.48);
              m.metalness = Math.min(m.metalness ?? 0.08, 0.16);
            }
            m.emissive.setHex(0x000000);
            m.emissiveIntensity = 0.0;
          }
        });
        syncAoMapChannel(sm.geometry, purgeMat, this.aoFallbackTracker);
        sm.material = purgeMat;
        actor.baseMaterials[i] = purgeMat;
        actor.materialKeys[i] = matKey;
      }

      // Contoured multi-part beveled tactical goggle visor & anodized frame for Breacher / Shield / Watchman
      // (Trooper uses marcus_swat.glb's built-in sculpted 3D helmet goggles — avoids forehead/brow clipping!)
      if (!this.isMobile && actor.headBone && spec.id !== 'trooper') {
        const frameGeomKey =
          spec.id === 'watchman' ? 'purge_visor_frame_sniper_v2' : 'purge_visor_frame_goggle_v2';
        const lensGeomKey =
          spec.id === 'watchman' ? 'purge_visor_lens_sniper_v2' : 'purge_visor_lens_goggle_v2';

        const frameGeom = this.getOrCreateAttachmentGeometry(frameGeomKey, () => {
          if (spec.id === 'watchman') {
            return mergeAndDispose([
              xformGeom(new RoundedBoxGeometry(0.128, 0.036, 0.026, 2, 0.006), 0, 0.105, 0.104, 0, 0, 0, 0x1a1f26),
              xformGeom(new THREE.CylinderGeometry(0.017, 0.019, 0.036, 18), -0.032, 0.105, 0.119, Math.PI / 2, 0, 0, 0x20262f),
              xformGeom(new THREE.CylinderGeometry(0.012, 0.013, 0.028, 16), 0.030, 0.105, 0.116, Math.PI / 2, 0, 0, 0x20262f),
              xformGeom(new RoundedBoxGeometry(0.138, 0.010, 0.024, 2, 0.003), 0, 0.123, 0.106, 0, 0, 0, 0x12161c)
            ]);
          }
          const h = 0.042;
          const w = 0.136;
          return mergeAndDispose([
            xformGeom(new RoundedBoxGeometry(w, h, 0.026, 2, 0.007), 0, 0.102, 0.106, 0, 0, 0, 0x191e25),
            // Brow guard & recessed nose bridge notch
            xformGeom(new RoundedBoxGeometry(w + 0.010, 0.010, 0.030, 2, 0.003), 0, 0.102 + h * 0.5, 0.109, 0.12, 0, 0, 0x11151b),
            xformGeom(new RoundedBoxGeometry(0.018, 0.014, 0.022, 2, 0.004), 0, 0.102 - h * 0.36, 0.115, 0, 0, 0, 0x11151b)
          ]);
        });
        const frameMat = this.getOrCreateAttachmentMaterial('purge_visor_anodized_frame_v2', {
          color: 0xffffff,
          vertexColors: true,
          normalMap: this.weaponNormalTex,
          normalScale: new THREE.Vector2(0.32, 0.32),
          roughnessMap: this.weaponRoughnessTex,
          roughness: 1.0,
          metalness: 0.72,
          clearcoat: 0.15,
          clearcoatRoughness: 0.35
        });
        const frameMesh = new THREE.Mesh(frameGeom, frameMat);
        frameMesh.name = 'purge_visor_frame';
        frameMesh.castShadow = castGearShadow;
        frameMesh.receiveShadow = castGearShadow;
        actor.headBone.add(frameMesh);

        const lensGeom = this.getOrCreateAttachmentGeometry(lensGeomKey, () => {
          if (spec.id === 'watchman') {
            return mergeAndDispose([
              xformGeom(new RoundedBoxGeometry(0.114, 0.024, 0.014, 2, 0.004), 0, 0.105, 0.113, 0, 0, 0),
              xformGeom(new THREE.CylinderGeometry(0.0125, 0.0125, 0.008, 18), -0.032, 0.105, 0.135, Math.PI / 2, 0, 0),
              xformGeom(new THREE.CylinderGeometry(0.009, 0.009, 0.008, 16), 0.030, 0.105, 0.128, Math.PI / 2, 0, 0)
            ]);
          }
          const h = 0.030;
          const w = 0.122;
          return mergeAndDispose([
            xformGeom(new RoundedBoxGeometry(w * 0.46, h, 0.016, 3, 0.005), -w * 0.25, 0.102, 0.115, 0, -0.14, 0),
            xformGeom(new RoundedBoxGeometry(w * 0.46, h, 0.016, 3, 0.005), w * 0.25, 0.102, 0.115, 0, 0.14, 0)
          ]);
        });
        const visorMat = this.getOrCreateVisorMaterial(
          null,
          spec.visorColor,
          0.72
        );
        const visorMesh = new THREE.Mesh(lensGeom, visorMat);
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

    // 3. Ballistic Shield Enforcer: mount cached purge_shield.glb (1 DC) with seamless procedural fallback!
    let shieldMesh: THREE.Mesh | undefined;
    const shieldParent = actor.hipsBone ?? actor.spine2Bone;
    if (spec.hasShield && shieldParent) {
      actor.hasShield = true;
      // Zero-DC pivot keeps shield dead-vertical in actor space while letting HumanSquadAI animate shieldMesh.rotation.y on shin-stagger!
      const shieldPivot = new THREE.Group();
      shieldPivot.name = 'ballistic_shield_pivot';
      const invS = 1 / Math.max(0.1, actor.baseScale);
      shieldPivot.scale.setScalar(invS);
      shieldPivot.position.set(0.32, 0.10, 0.32);
      shieldPivot.rotation.set(0.24, 0.70, -0.03);
      shieldParent.add(shieldPivot);
      actor.shieldPivot = shieldPivot;

      const cachedShieldGltf = this.getCachedGLTF('assets/models/weapons/purge_shield.glb');
      let cachedShieldSrcMesh: THREE.Mesh | null = null;
      if (cachedShieldGltf?.scene) {
        cachedShieldGltf.scene.traverse((obj) => {
          const m = obj as THREE.Mesh;
          if (!cachedShieldSrcMesh && m.isMesh && m.geometry) {
            cachedShieldSrcMesh = m;
          }
        });
      }

      if (cachedShieldSrcMesh) {
        const srcMesh = cachedShieldSrcMesh as THREE.Mesh;
        srcMesh.geometry.userData.sharedGeometry = true;
        const mats = Array.isArray(srcMesh.material) ? srcMesh.material : [srcMesh.material];
        for (let mi = 0; mi < mats.length; mi++) {
          if (mats[mi]) mats[mi].userData.sharedMaterial = true;
        }
        shieldMesh = new THREE.Mesh(srcMesh.geometry, srcMesh.material);
        shieldMesh.name = 'ballistic_shield';
        shieldMesh.userData.sharedGeometry = true;
        shieldMesh.castShadow = castGearShadow;
        shieldMesh.receiveShadow = castGearShadow;
        shieldMesh.position.set(0, 0, 0);
        shieldMesh.rotation.set(0, 0, 0);
        shieldPivot.add(shieldMesh);
      } else {
        const shieldGeom = this.getOrCreateAttachmentGeometry('purge_ballistic_shield_m_v3', () =>
          mergeAndDispose([
            // Lower ballistic steel plate below viewport (y = -0.52 .. +0.26 -> leaves real cutout window at y = 0.26..0.38!)
            xformGeom(new RoundedBoxGeometry(0.54, 0.78, 0.046, 2, 0.006), 0, -0.13, 0, 0, 0, 0, 0x171b21),
            // Upper brow ballistic plate above viewport (y = +0.38 .. +0.52)
            xformGeom(new RoundedBoxGeometry(0.54, 0.14, 0.046, 2, 0.006), 0, 0.45, 0, 0, 0, 0, 0x171b21),
            // Left & right steel cheek pillars flanking the open polycarbonate viewport slit
            xformGeom(new RoundedBoxGeometry(0.14, 0.12, 0.046, 2, 0.005), -0.20, 0.32, 0, 0, 0, 0, 0x171b21),
            xformGeom(new RoundedBoxGeometry(0.14, 0.12, 0.046, 2, 0.005), 0.20, 0.32, 0, 0, 0, 0, 0x171b21),
            // Recessed bolted steel viewport bezel bars around open window
            xformGeom(new RoundedBoxGeometry(0.32, 0.024, 0.058, 2, 0.004), 0, 0.385, 0.004, 0, 0, 0, 0x101318),
            xformGeom(new RoundedBoxGeometry(0.32, 0.024, 0.058, 2, 0.004), 0, 0.255, 0.004, 0, 0, 0, 0x101318),
            xformGeom(new RoundedBoxGeometry(0.028, 0.15, 0.058, 2, 0.004), -0.146, 0.32, 0.004, 0, 0, 0, 0x101318),
            xformGeom(new RoundedBoxGeometry(0.028, 0.15, 0.058, 2, 0.004), 0.146, 0.32, 0.004, 0, 0, 0, 0x101318),
            // Chamfered armored side wings & beveled top/bottom ballistic lips
            xformGeom(new RoundedBoxGeometry(0.088, 0.96, 0.042, 2, 0.005), -0.292, 0, -0.026, 0, 0.38, 0, 0x1e242c),
            xformGeom(new RoundedBoxGeometry(0.088, 0.96, 0.042, 2, 0.005), 0.292, 0, -0.026, 0, -0.38, 0, 0x1e242c),
            xformGeom(new RoundedBoxGeometry(0.50, 0.055, 0.036, 2, 0.005), 0, 0.528, -0.012, 0.34, 0, 0, 0x20262f),
            xformGeom(new RoundedBoxGeometry(0.50, 0.055, 0.036, 2, 0.005), 0, -0.528, -0.012, -0.34, 0, 0, 0x20262f),
            // High-visibility Aegis containment hazard accent bar across front
            xformGeom(new RoundedBoxGeometry(0.44, 0.048, 0.012, 2, 0.003), 0, 0.16, 0.029, 0, 0, 0, 0xc99220),
            // Rear horizontal forearm brace handle strictly behind back face (zero front-face bleed!)
            xformGeom(new RoundedBoxGeometry(0.20, 0.042, 0.042, 2, 0.005), 0.04, 0.04, -0.058, 0, 0, 0, 0x222830)
          ])
        );
        const shieldMat = this.getOrCreateAttachmentMaterial('purge_ballistic_shield_m_v3', {
          color: 0xffffff,
          vertexColors: true,
          normalMap: this.weaponNormalTex,
          normalScale: new THREE.Vector2(0.45, 0.45),
          roughnessMap: this.weaponRoughnessTex,
          roughness: 1.0,
          metalness: 0.68,
          clearcoat: 0.14,
          clearcoatRoughness: 0.42
        });
        const shieldGlassGeom = this.getOrCreateAttachmentGeometry('purge_shield_polycarb_glass', () => {
          const g = new RoundedBoxGeometry(0.265, 0.112, 0.016, 2, 0.003);
          g.translate(0, 0.32, 0.004);
          return g;
        });
        const shieldGlassMat = this.getOrCreateAttachmentMaterial('purge_shield_polycarb_mat', {
          color: 0x6ea8c2,
          roughness: 0.06,
          metalness: 0.12,
          clearcoat: 1.0,
          clearcoatRoughness: 0.04,
          ior: 1.58,
          transparent: true,
          opacity: 0.34,
          depthWrite: false
        });
        shieldMesh = new THREE.Mesh(shieldGeom, shieldMat);
        shieldMesh.name = 'ballistic_shield';
        shieldMesh.castShadow = castGearShadow;
        shieldMesh.receiveShadow = castGearShadow;
        shieldMesh.position.set(0, 0, 0);
        shieldMesh.rotation.set(0, 0, 0);
        const glassPane = new THREE.Mesh(shieldGlassGeom, shieldGlassMat);
        glassPane.name = 'ballistic_shield_viewport_glass';
        shieldMesh.add(glassPane);
        shieldPivot.add(shieldMesh);
      }
    }

    // 4. Commander Vance ("The Warden"): beveled multi-part dorsal thermal radiator manifolds + ribbed heatsink fins & 20-seg turbine cores
    let ventMesh: THREE.Mesh | undefined;
    if (spec.isBoss && actor.spine2Bone) {
      const housingGeom = this.getOrCreateAttachmentGeometry('warden_vent_housing_v2', () =>
        mergeAndDispose([
          // Beveled gunmetal armored dorsal backpack chassis + angled side buttress ribs
          xformGeom(new RoundedBoxGeometry(0.255, 0.235, 0.092, 3, 0.014), 0, 0.05, -0.155, 0, 0, 0, 0x222730),
          xformGeom(new RoundedBoxGeometry(0.185, 0.048, 0.028, 2, 0.006), 0, 0.12, -0.198, 0, 0, 0, 0x1a1e26),
          xformGeom(new RoundedBoxGeometry(0.185, 0.048, 0.028, 2, 0.006), 0, -0.02, -0.198, 0, 0, 0, 0x1a1e26),
          // Twin angled exhaust manifold shrouds + collar flanges + top beveled nozzles
          xformGeom(new RoundedBoxGeometry(0.078, 0.245, 0.086, 3, 0.012), -0.145, 0.14, -0.15, -0.14, 0, 0.16, 0x2a303a),
          xformGeom(new RoundedBoxGeometry(0.078, 0.245, 0.086, 3, 0.012), 0.145, 0.14, -0.15, -0.14, 0, -0.16, 0x2a303a),
          xformGeom(new THREE.CylinderGeometry(0.042, 0.046, 0.032, 20), -0.165, 0.264, -0.168, -0.14, 0, 0.16, 0x16191f),
          xformGeom(new THREE.CylinderGeometry(0.042, 0.046, 0.032, 20), 0.165, 0.264, -0.168, -0.14, 0, -0.16, 0x16191f),
          // Heat-sink louver slats across lower radiator port
          xformGeom(new RoundedBoxGeometry(0.17, 0.010, 0.018, 1, 0.002), 0, 0.072, -0.205, 0.25, 0, 0, 0x14171d),
          xformGeom(new RoundedBoxGeometry(0.17, 0.010, 0.018, 1, 0.002), 0, 0.050, -0.205, 0.25, 0, 0, 0x14171d),
          xformGeom(new RoundedBoxGeometry(0.17, 0.010, 0.018, 1, 0.002), 0, 0.028, -0.205, 0.25, 0, 0, 0x14171d)
        ])
      );
      const housingMat = this.getOrCreateAttachmentMaterial('warden_vent_housing_v2', {
        color: 0xffffff,
        vertexColors: true,
        normalMap: this.weaponNormalTex,
        normalScale: new THREE.Vector2(0.45, 0.45),
        roughnessMap: this.weaponRoughnessTex,
        roughness: 1.0,
        metalness: 0.72,
        clearcoat: 0.12,
        clearcoatRoughness: 0.38
      });
      const housingMesh = new THREE.Mesh(housingGeom, housingMat);
      housingMesh.name = 'warden_vent_housing';
      housingMesh.castShadow = castGearShadow;
      housingMesh.receiveShadow = castGearShadow;
      actor.spine2Bone.add(housingMesh);

      const coreGeom = this.getOrCreateAttachmentGeometry('warden_vent_cores_v2', () =>
        mergeAndDispose([
          // Smooth 20-seg recessed warm-bronze turbine exhaust cores + beveled center radiator core
          xformGeom(new THREE.CylinderGeometry(0.028, 0.030, 0.20, 20), -0.148, 0.145, -0.172, -0.14, 0, 0.16),
          xformGeom(new THREE.CylinderGeometry(0.028, 0.030, 0.20, 20), 0.148, 0.145, -0.172, -0.14, 0, -0.16),
          xformGeom(new RoundedBoxGeometry(0.156, 0.044, 0.024, 2, 0.004), 0, 0.056, -0.200, 0, 0, 0)
        ])
      );
      // Dedicated per-boss warm bronze vent material (emissiveIntensity <= 0.15)
      const coreMat = this.isMobile
        ? new THREE.MeshStandardMaterial({
            color: 0x5c3e26,
            emissive: 0x6e421c,
            emissiveIntensity: 0.12,
            roughness: 0.42,
            metalness: 0.48
          })
        : new THREE.MeshPhysicalMaterial({
            color: 0x6b472b,
            emissive: 0x6e421c,
            emissiveIntensity: 0.12,
            normalMap: this.weaponNormalTex,
            normalScale: new THREE.Vector2(0.35, 0.35),
            roughness: 0.34,
            metalness: 0.68,
            clearcoat: 0.22,
            clearcoatRoughness: 0.28
          });
      ventMesh = new THREE.Mesh(coreGeom, coreMat);
      ventMesh.name = 'warden_vents';
      ventMesh.castShadow = castGearShadow;
      ventMesh.receiveShadow = castGearShadow;
      actor.spine2Bone.add(ventMesh);
      actor.ventMesh = ventMesh;
      actor.ventCoreMesh = ventMesh;
    }

    let laserLine: THREE.Mesh | undefined;
    if (spec.hasLaserSight) {
      // Per-sniper cloned material so lock-on telegraph pulsing never overwrites another Watchman; geometry is shared!
      // Starts hidden — HumanSquadAI pulses a brief subtle 0.25s scope glint right before firing!
      const laserMat = this.sharedLaserMat.clone();
      laserMat.userData.sharedMaterial = false;
      laserLine = new THREE.Mesh(this.sharedLaserGeom, laserMat);
      laserLine.name = 'watchman_laser_beam';
      laserLine.castShadow = false;
      laserLine.receiveShadow = false;
      laserLine.frustumCulled = false;
      laserLine.visible = false;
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
  private getOrCreateSpitterSacMaps(): {
    map: THREE.CanvasTexture;
    normalMap: THREE.CanvasTexture;
    roughnessMap: THREE.CanvasTexture;
  } {
    const kMap = 'spitter_sac_vein_map_d';
    const kNor = 'spitter_sac_vein_nor_d';
    const kRough = 'spitter_sac_vein_rough_d';
    const existingMap = this.tacticalTexCache.get(kMap);
    const existingNor = this.tacticalTexCache.get(kNor);
    const existingRough = this.tacticalTexCache.get(kRough);
    if (existingMap && existingNor && existingRough) {
      return { map: existingMap, normalMap: existingNor, roughnessMap: existingRough };
    }

    const S = 512;
    const hash2 = (ix: number, iy: number, period: number, seed: number): number => {
      const x = ((ix % period) + period) % period;
      const y = ((iy % period) + period) % period;
      let h = (x * 374761393 + y * 668265263 + seed * 1442695041) | 0;
      h = Math.imul(h ^ (h >>> 13), 1274126177);
      return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
    };
    const smooth = (t: number): number => t * t * (3 - 2 * t);
    const noiseP = (u: number, v: number, period: number, seed: number): number => {
      const fx = u * period;
      const fy = v * period;
      const x0 = Math.floor(fx);
      const y0 = Math.floor(fy);
      const tx = smooth(fx - x0);
      const ty = smooth(fy - y0);
      const a = hash2(x0, y0, period, seed);
      const b = hash2(x0 + 1, y0, period, seed);
      const c = hash2(x0, y0 + 1, period, seed);
      const d = hash2(x0 + 1, y0 + 1, period, seed);
      return a + (b - a) * tx + (c - a) * ty + (a - b - c + d) * tx * ty;
    };
    const fbmP = (u: number, v: number, basePeriod: number, seed: number): number => {
      let sum = 0;
      let amp = 0.5;
      let norm = 0;
      let p = basePeriod;
      for (let o = 0; o < 4; o++) {
        sum += noiseP(u, v, p, seed + o * 17) * amp;
        norm += amp;
        amp *= 0.5;
        p *= 2;
      }
      return sum / norm;
    };

    const height = new Float32Array(S * S);
    const veinPrimary = new Float32Array(S * S);
    const veinSecondary = new Float32Array(S * S);
    const tissueMottle = new Float32Array(S * S);

    for (let y = 0; y < S; y++) {
      const v = y / S;
      for (let x = 0; x < S; x++) {
        const u = x / S;
        const idx = y * S + x;
        const wx = (fbmP(u, v, 4, 11) - 0.5) * 0.16;
        const wy = (fbmP(u + 0.37, v + 0.71, 4, 29) - 0.5) * 0.16;
        const wu = u + wx;
        const wv = v + wy;

        const r1 = 1.0 - Math.abs(fbmP(wu, wv, 4, 53) * 2.0 - 1.0);
        const vp = Math.pow(THREE.MathUtils.clamp(r1, 0, 1), 8.5);
        const wu2 = wu + (noiseP(u, v, 8, 71) - 0.5) * 0.08;
        const wv2 = wv + (noiseP(u + 0.19, v + 0.61, 8, 97) - 0.5) * 0.08;
        const r2 = 1.0 - Math.abs(fbmP(wu2, wv2, 8, 131) * 2.0 - 1.0);
        const vs = Math.pow(THREE.MathUtils.clamp(r2, 0, 1), 7.0);
        const mot = fbmP(u + wx * 0.4, v + wy * 0.4, 6, 173);
        const pore = noiseP(wu, wv, 24, 211);

        veinPrimary[idx] = vp;
        veinSecondary[idx] = vs;
        tissueMottle[idx] = mot;
        height[idx] = THREE.MathUtils.clamp(0.40 + mot * 0.24 + vp * 0.36 + vs * 0.18 + (pore - 0.5) * 0.08, 0, 1);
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

    const roughCanvas = document.createElement('canvas');
    roughCanvas.width = S;
    roughCanvas.height = S;
    const roughCtx = roughCanvas.getContext('2d')!;
    const roughImg = roughCtx.createImageData(S, S);
    const roughData = roughImg.data;

    const strength = 5.2;
    for (let y = 0; y < S; y++) {
      const ym = (y + S - 1) & (S - 1);
      const yp = (y + 1) & (S - 1);
      for (let x = 0; x < S; x++) {
        const xm = (x + S - 1) & (S - 1);
        const xp = (x + 1) & (S - 1);
        const idx = y * S + x;
        const o = idx * 4;

        const mot = tissueMottle[idx];
        const vp = veinPrimary[idx];
        const vs = veinSecondary[idx];
        const veinBlend = THREE.MathUtils.clamp(vp * 1.15 + vs * 0.62, 0, 1);

        // High-value tissue tint preserves existing dark-green vertexColor lobe gradients without crushing to black
        const tr = 188 + mot * 64;
        const tg = 218 + mot * 36;
        const tb = 132 + mot * 68;
        // Dark necrotic olive-brown veins for sharp organic vascular contrast
        const vr = 38;
        const vg = 54;
        const vb = 18;
        diffData[o] = Math.floor(THREE.MathUtils.lerp(tr, vr, veinBlend));
        diffData[o + 1] = Math.floor(THREE.MathUtils.lerp(tg, vg, veinBlend));
        diffData[o + 2] = Math.floor(THREE.MathUtils.lerp(tb, vb, veinBlend));
        diffData[o + 3] = 255;

        // OpenGL +Y tangent-space normal (HTML Canvas row y increases downward = -V, so ny = +dy)
        const dx = (height[y * S + xp] - height[y * S + xm]) * strength;
        const dy = (height[yp * S + x] - height[ym * S + x]) * strength;
        const invLen = 1 / Math.hypot(dx, dy, 1.0);
        normData[o] = Math.floor((-dx * invLen * 0.5 + 0.5) * 255);
        normData[o + 1] = Math.floor((dy * invLen * 0.5 + 0.5) * 255);
        normData[o + 2] = Math.floor((invLen * 0.5 + 0.5) * 255);
        normData[o + 3] = 255;

        // Wet mucus pits (0.16) -> stretched membrane (0.28) -> fibrous raised vein ridges (0.52)
        const rv = THREE.MathUtils.clamp(0.16 + mot * 0.16 + veinBlend * 0.24, 0.16, 0.52);
        const rb = Math.floor(rv * 255);
        roughData[o] = rb;
        roughData[o + 1] = rb;
        roughData[o + 2] = rb;
        roughData[o + 3] = 255;
      }
    }
    diffCtx.putImageData(diffImg, 0, 0);
    normCtx.putImageData(normImg, 0, 0);
    roughCtx.putImageData(roughImg, 0, 0);

    const map = new THREE.CanvasTexture(diffCanvas);
    map.wrapS = THREE.RepeatWrapping;
    map.wrapT = THREE.RepeatWrapping;
    map.repeat.set(2, 2);
    map.anisotropy = this.maxAnisotropy;
    map.colorSpace = THREE.SRGBColorSpace;

    const normalMap = new THREE.CanvasTexture(normCanvas);
    normalMap.wrapS = THREE.RepeatWrapping;
    normalMap.wrapT = THREE.RepeatWrapping;
    normalMap.repeat.set(2, 2);
    normalMap.anisotropy = this.maxAnisotropy;
    normalMap.colorSpace = THREE.NoColorSpace;

    const roughnessMap = new THREE.CanvasTexture(roughCanvas);
    roughnessMap.wrapS = THREE.RepeatWrapping;
    roughnessMap.wrapT = THREE.RepeatWrapping;
    roughnessMap.repeat.set(2, 2);
    roughnessMap.anisotropy = this.maxAnisotropy;
    roughnessMap.colorSpace = THREE.NoColorSpace;

    this.tacticalTexCache.set(kMap, map);
    this.tacticalTexCache.set(kNor, normalMap);
    this.tacticalTexCache.set(kRough, roughnessMap);
    return { map, normalMap, roughnessMap };
  }

  public decorateZombie(actor: RiggedActorInstance, spec: ZombieSpec): void {
    if (spec.id === 'shambler' || spec.id === 'sprinter' || spec.id === 'brute') {
      return;
    }
    const castNodeShadow = !this.isMobile;

    if (spec.id === 'spitter' && actor.spine2Bone) {
      // Smooth organic wet-bio corrosive acid sac tucked cleanly into Parasite_L_Starkie's split ribcage maw
      const segW = this.isMobile ? 10 : 24;
      const segH = this.isMobile ? 8 : 18;
      const geom = this.getOrCreateAttachmentGeometry(`zombie_spitter_sac_v4_${segW}`, () =>
        mergeAndDispose([
          xformGeom(new THREE.SphereGeometry(0.082, segW, segH), 0, 0.085, 0.095, 0.14, 0, 0, 0x357a16, 1.02, 1.12, 0.94),
          xformGeom(new THREE.SphereGeometry(0.056, segW, segH), -0.052, 0.055, 0.088, 0.1, 0, -0.25, 0x24560e, 0.96, 1.08, 0.92),
          xformGeom(new THREE.SphereGeometry(0.056, segW, segH), 0.052, 0.055, 0.088, 0.1, 0, 0.25, 0x24560e, 0.96, 1.08, 0.92),
          xformGeom(new THREE.SphereGeometry(0.048, segW, segH), 0, 0.165, 0.112, -0.1, 0, 0, 0x4b9c1f, 0.92, 1.05, 0.92)
        ])
      );
      const desktopMaps = this.isMobile ? null : this.getOrCreateSpitterSacMaps();
      const mat = this.getOrCreateAttachmentMaterial(
        `zombie_spitter_sac_v5_${this.isMobile ? 'm' : 'd'}`,
        this.isMobile
          ? {
              color: 0xffffff,
              vertexColors: true,
              emissive: 0x22680e,
              emissiveIntensity: 0.50,
              roughness: 0.28,
              metalness: 0.04
            }
          : {
              color: 0xffffff,
              vertexColors: true,
              map: desktopMaps!.map,
              normalMap: desktopMaps!.normalMap,
              normalScale: new THREE.Vector2(0.85, 0.85),
              roughnessMap: desktopMaps!.roughnessMap,
              roughness: 1.0,
              metalness: 0.04,
              clearcoat: 0.78,
              clearcoatRoughness: 0.14,
              ior: 1.44,
              emissive: 0x1e580d,
              emissiveIntensity: 0.12
            }
      );
      const mesh = new THREE.Mesh(geom, mat);
      mesh.name = 'spitter_acid_sac';
      mesh.castShadow = castNodeShadow;
      mesh.receiveShadow = castNodeShadow;
      actor.spine2Bone.add(mesh);
      return;
    }

    if (spec.id === 'stalker' && actor.headBone) {
      // Smooth wet corneal cyan predator eyes tucked cleanly inside Yaku_J_Ignite's eye sockets
      const segW = this.isMobile ? 6 : 20;
      const segH = this.isMobile ? 6 : 16;
      const geom = this.getOrCreateAttachmentGeometry(`zombie_stalker_eyes_v4_${segW}`, () =>
        mergeAndDispose([
          xformGeom(new THREE.SphereGeometry(0.014, segW, segH), -0.031, 0.052, 0.148, 0, 0, 0, 0x8ce8ff),
          xformGeom(new THREE.SphereGeometry(0.014, segW, segH), 0.031, 0.052, 0.148, 0, 0, 0, 0x8ce8ff)
        ])
      );
      const mat = this.getOrCreateAttachmentMaterial(`zombie_stalker_eyes_v4_${this.isMobile ? 'm' : 'd'}`, {
        color: 0xffffff,
        vertexColors: true,
        emissive: 0x58d4ff,
        emissiveIntensity: this.isMobile ? 1.6 : 1.2,
        roughness: this.isMobile ? 0.25 : 0.08,
        metalness: 0.04,
        clearcoat: 1.0,
        clearcoatRoughness: 0.04,
        ior: 1.46
      });
      const mesh = new THREE.Mesh(geom, mat);
      mesh.name = 'stalker_eyes';
      mesh.castShadow = false;
      mesh.receiveShadow = false;
      actor.headBone.add(mesh);
      return;
    }

    if (spec.id === 'specimen0' && actor.spine2Bone) {
      // Smooth bioluminescent wet-bio dorsal spine nodules along Maw_J_Laygo's back (ignite bright in Phase-2!)
      const segW = this.isMobile ? 10 : 22;
      const segH = this.isMobile ? 8 : 16;
      const geom = this.getOrCreateAttachmentGeometry(`zombie_specimen0_nodes_v3_${segW}`, () =>
        mergeAndDispose([
          xformGeom(new THREE.SphereGeometry(0.072, segW, segH), 0, 0.16, -0.17, 0.16, 0, 0, 0xb8281c, 0.94, 1.16, 0.88),
          xformGeom(new THREE.SphereGeometry(0.058, segW, segH), -0.085, 0.12, -0.155, 0.1, 0, 0.24, 0x8c161b, 0.92, 1.12, 0.86),
          xformGeom(new THREE.SphereGeometry(0.058, segW, segH), 0.085, 0.12, -0.155, 0.1, 0, -0.24, 0x8c161b, 0.92, 1.12, 0.86),
          xformGeom(new THREE.SphereGeometry(0.056, segW, segH), 0, 0.04, -0.175, 0.08, 0, 0, 0xb8281c, 0.92, 1.14, 0.88),
          xformGeom(new THREE.SphereGeometry(0.046, segW, segH), 0, -0.06, -0.165, 0, 0, 0, 0x8c161b, 0.92, 1.12, 0.88)
        ])
      );
      const mat = this.getOrCreateAttachmentMaterial(`zombie_specimen0_nodes_v3_${this.isMobile ? 'm' : 'd'}`, {
        color: 0xffffff,
        vertexColors: true,
        emissive: 0x781016,
        emissiveIntensity: this.isMobile ? 0.85 : 0.36,
        roughness: this.isMobile ? 0.32 : 0.20,
        metalness: 0.06,
        clearcoat: 0.95,
        clearcoatRoughness: 0.12,
        ior: 1.44
      });
      const mesh = new THREE.Mesh(geom, mat);
      mesh.name = 'specimen0_dorsal_nodes';
      mesh.castShadow = castNodeShadow;
      mesh.receiveShadow = castNodeShadow;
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
    if (actor.neckBone) pre.neck.copy(actor.neckBone.quaternion);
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
    if (actor.leftToeBone) pre.leftToe.copy(actor.leftToeBone.quaternion);
    if (actor.rightUpLegBone) pre.rightUpLeg.copy(actor.rightUpLegBone.quaternion);
    if (actor.rightLegBone) pre.rightLeg.copy(actor.rightLegBone.quaternion);
    if (actor.rightFootBone) pre.rightFoot.copy(actor.rightFootBone.quaternion);
    if (actor.rightToeBone) pre.rightToe.copy(actor.rightToeBone.quaternion);
    snapshotPreAimFingers(actor.weaponRig);
    actor._aimPoseApplied = true;

    const invScale = 1 / Math.max(0.1, actor.baseScale || 1.0);
    const isReloading =
      Boolean(loco?.isReloading) ||
      actor.currentActionName === 'reload' ||
      actor.layeredAnim?.getActiveUpperSlot() === 'reload';
    let activeWeaponObj: THREE.Object3D | undefined;
    if (actor.weaponSocket) {
      const ch = actor.weaponSocket.children;
      for (let ci = 0; ci < ch.length; ci++) {
        if (ch[ci].visible) {
          activeWeaponObj = ch[ci];
          break;
        }
      }
      if (!activeWeaponObj) activeWeaponObj = ch[0];
    }
    const weaponName = activeWeaponObj?.name ?? '';
    const isBow = weaponName === 'weapon_compound_bow';
    const isPistol = weaponName === 'weapon_glock17_sup' || weaponName === 'weapon_tactical_pistol';
    const isInjector = weaponName === 'weapon_trauma_injector';
    const isMeleeWeapon =
      weaponName === 'weapon_barbed_crowbar' ||
      (Boolean(loco?.isMeleeWeapon) && weaponName === '');
    const isTwoHandFirearm = !isBow && !isPistol && !isMeleeWeapon && !isInjector && !actor.hasShield;

    const safePitch = Number.isFinite(aimPitch) ? aimPitch : 0;
    const safeRecoil = Number.isFinite(recoilKick) ? THREE.MathUtils.clamp(recoilKick, 0, 0.35) : 0;
    const p = THREE.MathUtils.clamp(safePitch, -0.68, 0.68);
    // Strict [-0.38, +0.38] rad clamp makes backward 180-degree spine bend mathematically impossible!
    const spinePitchDelta = THREE.MathUtils.clamp(-p * 0.42 - safeRecoil * 0.22, -0.38, 0.38);
    const headPitchDelta = THREE.MathUtils.clamp(-p * 0.28, -0.38, 0.38);

    // 1. Dynamic Lower-Body & Full-Body Stance Overrides (Dodge Roll / Prone / Slide / Vault / Heal / Strafe / Jump / Sprint / Cover)
    const slideBlend = loco?.slideBlend ? THREE.MathUtils.clamp(loco.slideBlend, 0, 1) : 0;
    const airborneBlend = loco?.airborneBlend ? THREE.MathUtils.clamp(loco.airborneBlend, 0, 1) : 0;
    const strafeHipYaw = loco?.strafeHipYaw
      ? THREE.MathUtils.clamp(loco.strafeHipYaw, -0.733, 0.733) // strictly <= ±42 deg!
      : 0;
    const sprintLean = loco?.sprintLeanBlend ? THREE.MathUtils.clamp(loco.sprintLeanBlend, 0, 1) : 0;
    const dodgeRoll = loco?.dodgeRollProgress ? THREE.MathUtils.clamp(loco.dodgeRollProgress, 0, 1) : 0;
    const dodgeDirX = loco?.dodgeRollDirX ?? 0;
    const vaultP = loco?.vaultProgress ? THREE.MathUtils.clamp(loco.vaultProgress, 0, 1) : 0;
    const coverBlend = loco?.coverBlend ? THREE.MathUtils.clamp(loco.coverBlend, 0, 1) : 0;
    const coverPeekDir = loco?.coverPeekDir ? THREE.MathUtils.clamp(loco.coverPeekDir, -1, 1) : 0;
    const heavySmash = loco?.heavySmashProgress ? THREE.MathUtils.clamp(loco.heavySmashProgress, 0, 1) : 0;
    const proneBlend = loco?.proneBlend ? THREE.MathUtils.clamp(loco.proneBlend, 0, 1) : 0;
    const pronePhase = loco?.proneCrawlPhase ?? 0;
    const healP = loco?.healProgress ? THREE.MathUtils.clamp(loco.healProgress, 0, 1) : 0;

    let suppressAimOffsets = false;

    if (dodgeRoll > 0.005 && actor.hipsBone) {
      // Pose 06: Evasive 360-deg Tucked Shoulder Roll (scaled by invScale so Elena/Jax/Marcus keep identical clearance!)
      suppressAimOffsets = true;
      const env = Math.sin(dodgeRoll * Math.PI);
      const restY = actor.restHipsY || 0.94;
      const rollHipsY = (0.50 + 0.10 * env) * invScale;
      actor.hipsBone.position.y = THREE.MathUtils.lerp(restY, rollHipsY, env);

      const rollSpinX = dodgeRoll * Math.PI * 2;
      const diagTiltZ = -dodgeDirX * 0.42 * env;
      applyActorSpaceBoneRot(actor.root, actor.hipsBone, rollSpinX, dodgeDirX * 0.28 * env, diagTiltZ);
      applyActorSpaceBoneRot(actor.root, actor.spineRootBone ?? actor.spineBone, 0.48 * env, 0, 0);
      applyActorSpaceBoneRot(actor.root, actor.spine2Bone, 0.48 * env, 0, 0);
      applyActorSpaceBoneRot(actor.root, actor.headBone, 0.68 * env, 0, 0);

      applyActorSpaceBoneRot(actor.root, actor.leftArmBone, -0.95 * env, 0.32 * env, 0);
      applyActorSpaceBoneRot(actor.root, actor.leftForeArmBone, -1.25 * env, 0, 0);
      applyActorSpaceBoneRot(actor.root, actor.rightArmBone, -0.95 * env, -0.32 * env, 0);
      applyActorSpaceBoneRot(actor.root, actor.rightForeArmBone, -1.25 * env, 0, 0);

      applyActorSpaceBoneRot(actor.root, actor.leftUpLegBone, -1.55 * env, 0.08 * env, 0);
      applyActorSpaceBoneRot(actor.root, actor.leftLegBone, 2.05 * env, 0, 0);
      applyActorSpaceBoneRot(actor.root, actor.rightUpLegBone, -1.55 * env, -0.08 * env, 0);
      applyActorSpaceBoneRot(actor.root, actor.rightLegBone, 2.05 * env, 0, 0);
    } else if (proneBlend > 0.005 && actor.hipsBone) {
      // Pose 12: Belly-Flat Prone Crawl (deterministic actor-space pelvis/spine/head eliminate Human_Idle's -0.52 rad
      // twist so BOTH hips/knees/boots stay 100% level & symmetric above y=0, rifle tucked level at chest!)
      const crawlSwing = Math.sin(pronePhase) * 0.14 * proneBlend;
      const targetProneY = 0.24 * invScale;
      actor.hipsBone.position.y = THREE.MathUtils.lerp(actor.hipsBone.position.y, targetProneY, proneBlend);

      setActorSpaceBoneAbsRot(actor.root, actor.hipsBone, 1.36, crawlSwing * 0.12, 0, proneBlend);
      setActorSpaceBoneAbsRot(actor.root, actor.spineRootBone, 1.32, 0, 0, proneBlend);
      setActorSpaceBoneAbsRot(actor.root, actor.spineBone, 1.22, 0, 0, proneBlend);
      setActorSpaceBoneAbsRot(actor.root, actor.spine2Bone, 1.08, -crawlSwing * 0.08, 0, proneBlend);
      setActorSpaceBoneAbsRot(actor.root, actor.headBone, 0.06 - p * 0.18, 0, 0, proneBlend);

      // Aim legs deterministically in actor space so knees rest gently at ~0.16m, ankles flat at ~0.14m,
      // and boots splayed laterally outward on medial edges (zero toe plunge, 0.00m L/R asymmetry!).
      const lKneeLift = Math.max(0, -crawlSwing) * 0.16;
      const rKneeLift = Math.max(0, crawlSwing) * 0.16;
      setActorSpaceBoneTargetDir(actor.root, actor.leftUpLegBone, actor.leftLegBone, 0.14, -0.20 + lKneeLift, -0.97, proneBlend);
      setActorSpaceBoneTargetDir(actor.root, actor.leftLegBone, actor.leftFootBone, 0.05, -0.04 + rKneeLift, -0.998, proneBlend);
      setActorSpaceBoneTargetDir(actor.root, actor.leftFootBone, actor.leftToeBone, 0.92, -0.03, -0.39, proneBlend);
      setActorSpaceBoneTargetDir(actor.root, actor.rightUpLegBone, actor.rightLegBone, -0.14, -0.20 + rKneeLift, -0.97, proneBlend);
      setActorSpaceBoneTargetDir(actor.root, actor.rightLegBone, actor.rightFootBone, -0.05, -0.04 + lKneeLift, -0.998, proneBlend);
      setActorSpaceBoneTargetDir(actor.root, actor.rightFootBone, actor.rightToeBone, -0.92, -0.03, -0.39, proneBlend);

      // Grounded elbows with left forearm lifted toward handguard height (snapped flush by 2-bone foregrip IK below)
      setActorSpaceBoneTargetDir(actor.root, actor.leftArmBone, actor.leftForeArmBone, 0.12, -0.46, 0.88 + crawlSwing * 0.45, proneBlend);
      setActorSpaceBoneTargetDir(actor.root, actor.leftForeArmBone, actor.leftHandBone, -0.34, 0.72, 0.60, proneBlend);
      setActorSpaceBoneTargetDir(actor.root, actor.rightArmBone, actor.rightForeArmBone, -0.36, -0.80, 0.48 - crawlSwing * 0.5, proneBlend);
      setActorSpaceBoneTargetDir(actor.root, actor.rightForeArmBone, actor.rightHandBone, 0.44, 0.64, 0.63, proneBlend);
      suppressAimOffsets = true;
    } else if (slideBlend > 0.005 && actor.hipsBone) {
      // Pose 04: Grounded Figure-4 Tactical Baseball Slide (world hips 0.38m grounds pelvis cleanly on shadow;
      // deterministic actor-space legs keep lead & trailing boots in [0.08, 0.14]m across all 6 heroes!)
      const sign = (loco?.slideTiltSign ?? 1) < 0 ? -1 : 1;
      const targetHipsY = 0.38 * invScale;
      actor.hipsBone.position.y = THREE.MathUtils.lerp(actor.hipsBone.position.y, targetHipsY, slideBlend);

      applyActorSpaceBoneRot(actor.root, actor.hipsBone, -0.24 * slideBlend, -0.18 * sign * slideBlend, -0.06 * sign * slideBlend);
      applyActorSpaceBoneRot(
        actor.root,
        actor.spineRootBone ?? actor.spineBone,
        0.26 * slideBlend,
        0.18 * sign * slideBlend,
        0.06 * sign * slideBlend
      );

      const leadUp = sign > 0 ? actor.leftUpLegBone : actor.rightUpLegBone;
      const leadKnee = sign > 0 ? actor.leftLegBone : actor.rightLegBone;
      const leadFoot = sign > 0 ? actor.leftFootBone : actor.rightFootBone;
      const leadToe = sign > 0 ? actor.leftToeBone : actor.rightToeBone;
      const trailUp = sign > 0 ? actor.rightUpLegBone : actor.leftUpLegBone;
      const trailKnee = sign > 0 ? actor.rightLegBone : actor.leftLegBone;
      const trailFoot = sign > 0 ? actor.rightFootBone : actor.leftFootBone;
      const trailToe = sign > 0 ? actor.rightToeBone : actor.leftToeBone;

      // Lead leg stretched low forward with slight shock-absorbing knee flex & heel-skim dorsiflexed boot
      setActorSpaceBoneTargetDir(actor.root, leadUp, leadKnee, 0.10 * sign, -0.28, 0.955, slideBlend);
      setActorSpaceBoneTargetDir(actor.root, leadKnee, leadFoot, 0.04 * sign, -0.25, 0.967, slideBlend);
      setActorSpaceBoneTargetDir(actor.root, leadFoot, leadToe, 0.03 * sign, 0.24, 0.97, slideBlend);

      // Trailing leg figure-4 bent out-front & tucked low beneath/beside lead thigh (outer boot edge skimming floor)
      setActorSpaceBoneTargetDir(actor.root, trailUp, trailKnee, -0.64 * sign, -0.35, 0.685, slideBlend);
      setActorSpaceBoneTargetDir(actor.root, trailKnee, trailFoot, 0.76 * sign, -0.20, -0.618, slideBlend);
      setActorSpaceBoneTargetDir(actor.root, trailFoot, trailToe, 0.85 * sign, 0.04, 0.52, slideBlend);

      if (isMeleeWeapon) {
        applyActorSpaceBoneRot(actor.root, actor.leftArmBone, -0.32 * slideBlend, 0.18 * slideBlend, -0.45 * slideBlend);
        applyActorSpaceBoneRot(actor.root, actor.rightArmBone, 0.42 * slideBlend, -0.24 * slideBlend, 0.35 * slideBlend);
      }
    } else if (vaultP > 0.005 && actor.hipsBone) {
      // Pose 07: One-Handed Barrier Vault — when baked Vault clip is active (`hasBakedVault`), let the baked clip
      // own lower-body hurdle lift & leg tuck cleanly without double-stacking leg/hip offsets;
      // when weapon is slung on Spine2, always override both arms out of invisible-rifle grip posture!
      suppressAimOffsets = true;
      const env = Math.sin(vaultP * Math.PI);
      const slingArmW =
        actor.spine2Bone && !actor.hasShield && !isInjector
          ? THREE.MathUtils.smoothstep(vaultP, 0.0, 0.14) * (1 - THREE.MathUtils.smoothstep(vaultP, 0.86, 1.0))
          : 0;
      if (!actor.layeredAnim?.hasBakedVault) {
        actor.hipsBone.position.y += 0.30 * invScale * env;
        applyActorSpaceBoneRot(actor.root, actor.hipsBone, 0.14 * env, 0.38 * env, 0.22 * env);
        applyActorSpaceBoneRot(actor.root, actor.spine2Bone, 0.32 * env, -0.22 * env, 0);
        applyActorSpaceBoneRot(actor.root, actor.headBone, -0.30 * env, 0, 0);

        // Legs swept sideways & tucked cleanly above barrier
        applyActorSpaceBoneRot(actor.root, actor.leftUpLegBone, -1.18 * env, 0.38 * env, 0.22 * env);
        applyActorSpaceBoneRot(actor.root, actor.leftLegBone, 1.65 * env, 0, 0);
        applyActorSpaceBoneRot(actor.root, actor.rightUpLegBone, -0.78 * env, 0.34 * env, 0.18 * env);
        applyActorSpaceBoneRot(actor.root, actor.rightLegBone, 1.45 * env, 0, 0);
      }
      if (slingArmW > 0.001) {
        // Left arm plants down-forward onto barrier top; right arm trails out-back clear of vest & slung rifle
        setActorSpaceBoneTargetDir(actor.root, actor.leftArmBone, actor.leftForeArmBone, 0.24, -0.58, 0.78, slingArmW);
        setActorSpaceBoneTargetDir(actor.root, actor.leftForeArmBone, actor.leftHandBone, 0.12, -0.92, 0.37, slingArmW);
        setActorSpaceBoneTargetDir(actor.root, actor.rightArmBone, actor.rightForeArmBone, -0.62, -0.46, -0.63, slingArmW);
        setActorSpaceBoneTargetDir(actor.root, actor.rightForeArmBone, actor.rightHandBone, -0.46, -0.22, -0.86, slingArmW);
      }
    } else if (healP > 0.005 && actor.hipsBone) {
      // Pose 11: Grounded Kneeling Field Heal (deterministic actor-space overrides — zero additive stacking over Crouch_Idle!)
      suppressAimOffsets = true;
      const env = Math.sin(healP * Math.PI);
      const plunge = healP > 0.36 && healP < 0.74 ? Math.sin(((healP - 0.36) / 0.38) * Math.PI) * 0.14 : 0;
      const targetHealY = (actor.restHipsY || 0.94) * 0.492;
      actor.hipsBone.position.y = THREE.MathUtils.lerp(actor.hipsBone.position.y, targetHealY, env);

      // Pelvis & cumulative spine forward medic hunch + downward gaze toward med-kit/auto-injector
      setActorSpaceBoneAbsRot(actor.root, actor.hipsBone, 0.419, -0.105, 0, env);
      setActorSpaceBoneAbsRot(actor.root, actor.spineRootBone, 0.576, -0.126, 0, env);
      setActorSpaceBoneAbsRot(actor.root, actor.spineBone, 0.759, -0.150, 0, env);
      setActorSpaceBoneAbsRot(actor.root, actor.spine2Bone, 0.942, -0.175, 0, env);
      setActorSpaceBoneAbsRot(actor.root, actor.neckBone, 0.72, -0.19, 0, env);
      setActorSpaceBoneAbsRot(actor.root, actor.headBone, 0.88, -0.22, 0, env);

      // Left leg wide-splayed outward (+0.40m X, y ≈ 0.127m, knee pole out-left +0.425m X so arms clear thigh cleanly!)
      setActorSpaceBoneTargetDir(actor.root, actor.leftUpLegBone, actor.leftLegBone, 0.762, 0.201, 0.616, env);
      setActorSpaceBoneTargetDir(actor.root, actor.leftLegBone, actor.leftFootBone, -0.062, -0.997, -0.054, env);
      setActorSpaceBoneTargetDir(actor.root, actor.leftFootBone, actor.leftToeBone, 0.530, 0.0, 0.848, env);

      // Right leg kneeling on pad (y ≈ 0.00m), boot pitched +58° on dorsiflexed toe-box flat along ground
      setActorSpaceBoneTargetDir(actor.root, actor.rightUpLegBone, actor.rightLegBone, -0.282, -0.947, 0.149, env);
      setActorSpaceBoneTargetDir(actor.root, actor.rightLegBone, actor.rightFootBone, 0.138, 0.321, -0.937, env);
      setActorSpaceBoneTargetDir(actor.root, actor.rightFootBone, actor.rightToeBone, -0.055, -0.848, 0.527, env);
      const rightToeEnd = (actor.rightToeBone?.children[0] as THREE.Bone | undefined) ?? null;
      if (rightToeEnd) {
        setActorSpaceBoneTargetDir(actor.root, actor.rightToeBone, rightToeEnd, -0.105, 0.0, 0.994, env);
      }

      // Both arms reach cleanly inside wide-splayed stance over trauma workspace (zero thigh collision)
      setActorSpaceBoneTargetDir(actor.root, actor.leftArmBone, actor.leftForeArmBone, 0.167, -0.932, -0.320, env);
      setActorSpaceBoneTargetDir(actor.root, actor.leftForeArmBone, actor.leftHandBone, -0.468, -0.489, 0.735, env);
      setActorSpaceBoneTargetDir(actor.root, actor.rightArmBone, actor.rightForeArmBone, -0.316, -0.936, -0.156, env);
      setActorSpaceBoneTargetDir(
        actor.root,
        actor.rightForeArmBone,
        actor.rightHandBone,
        0.479 + plunge,
        -0.531 - plunge * 0.25,
        0.698,
        env
      );
    } else {
      // Strafe lower-body hip twist (<= ±42 deg) with exact upper-body counter-rotation so aim stays rock-solid!
      if (Math.abs(strafeHipYaw) > 0.005 && actor.hipsBone) {
        const effStrafe = strafeHipYaw * (1 - airborneBlend * 0.7);
        applyActorSpaceBoneRot(actor.root, actor.hipsBone, 0, effStrafe, 0);
        applyActorSpaceBoneRot(actor.root, actor.spineRootBone ?? actor.spineBone, 0, -effStrafe * 0.55, 0);
        applyActorSpaceBoneRot(actor.root, actor.spine2Bone, 0, -effStrafe * 0.45, 0);
      }

      // Pose 03: Tactical Sprint Athletic Forward Lean
      if (sprintLean > 0.005 && airborneBlend < 0.2) {
        applyActorSpaceBoneRot(actor.root, actor.spineRootBone ?? actor.spineBone, 0.16 * sprintLean, 0, 0);
        applyActorSpaceBoneRot(actor.root, actor.spine2Bone, 0.14 * sprintLean, 0, 0);
        applyActorSpaceBoneRot(actor.root, actor.headBone, -0.20 * sprintLean, 0, 0);
      }

      // Pose 08: Take Cover / Wall-Lean Peek
      if (coverBlend > 0.005 && actor.hipsBone) {
        const lean = coverPeekDir * coverBlend;
        actor.hipsBone.position.y -= (isCrouching ? 0.02 : 0.05) * coverBlend;
        if (Math.abs(lean) > 0.01) {
          actor.hipsBone.position.x -= lean * 0.08 * invScale;
        }
        applyActorSpaceBoneRot(
          actor.root,
          actor.spineRootBone ?? actor.spineBone,
          -0.06 * coverBlend,
          0,
          lean * 0.20
        );
        applyActorSpaceBoneRot(
          actor.root,
          actor.spine2Bone,
          -0.04 * coverBlend,
          -lean * 0.14,
          lean * 0.22
        );
        applyActorSpaceBoneRot(actor.root, actor.headBone, 0, 0, -lean * 0.16);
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

    // 1b. AAA Kinematic Posture Modifiers: RunStop Lean-Back, Turn-in-Place Twist, Banking Roll, Landing Compression & Directional Hit-Flinch
    const runStopPitch = loco?.runStopLeanPitch ? THREE.MathUtils.clamp(loco.runStopLeanPitch, -0.32, 0.12) : 0;
    const runStopDrop = loco?.runStopPelvisDrop ? THREE.MathUtils.clamp(loco.runStopPelvisDrop, 0, 0.18) : 0;
    const turnYaw = loco?.turnInPlaceYaw ? THREE.MathUtils.clamp(loco.turnInPlaceYaw, -1.15, 1.15) : 0;
    const bankRoll = loco?.bankRollRad ? THREE.MathUtils.clamp(loco.bankRollRad, -0.18, 0.18) : 0;
    const landingDrop = loco?.landingDropY ? THREE.MathUtils.clamp(loco.landingDropY, -0.16, 0.04) : 0;
    const flinchPitch = loco?.hitFlinchPitch ? THREE.MathUtils.clamp(loco.hitFlinchPitch, -0.34, 0.34) : 0;
    const flinchYaw = loco?.hitFlinchYaw ? THREE.MathUtils.clamp(loco.hitFlinchYaw, -0.45, 0.45) : 0;

    if (!suppressAimOffsets && actor.hipsBone) {
      const totalDropY = (-runStopDrop + landingDrop) * invScale;
      if (Math.abs(totalDropY) > 0.001) {
        actor.hipsBone.position.y += totalDropY;
      }
      if (Math.abs(runStopPitch) > 0.002 || Math.abs(bankRoll) > 0.002) {
        applyActorSpaceBoneRot(actor.root, actor.hipsBone, runStopPitch * 0.45, 0, bankRoll * 0.45);
      }
    }

    if (
      !suppressAimOffsets &&
      actor.spineBone &&
      isCrouching &&
      slideBlend < 0.2 &&
      !actor.layeredAnim &&
      actor.currentActionName !== 'crouch' &&
      actor.currentActionName !== 'crouch_idle'
    ) {
      applyActorSpaceBoneRot(actor.root, actor.spineBone, 0.14, 0, 0);
    }

    const meleeSwing = Number.isFinite(meleeSwingProgress) ? THREE.MathUtils.clamp(meleeSwingProgress, 0, 1) : 0;
    const holsterBlend = loco?.holsterBlend ? THREE.MathUtils.clamp(loco.holsterBlend, 0, 1) : 0;
    const grenadeThrow = loco?.grenadeThrowProgress ? THREE.MathUtils.clamp(loco.grenadeThrowProgress, 0, 1) : 0;
    const isHolsterOrThrow = holsterBlend > 0.04 || grenadeThrow > 0.01;

    const isStanceClear =
      meleeSwing <= 0.001 &&
      heavySmash <= 0.001 &&
      vaultP <= 0.005 &&
      healP <= 0.005 &&
      proneBlend <= 0.2;

    // Full Head->Neck->Spine->Arms->Hands->WeaponSocket->30-Finger-Bone Solver eligibility
    // (also handles back-sling holster, grenade throw, bow Pose 27 quiver reload, and firearm workspace reload!)
    const canUseFullGripSolver =
      Boolean(actor.weaponRig && activeWeaponObj) &&
      !suppressAimOffsets &&
      !actor.hasShield &&
      !isInjector &&
      (isHolsterOrThrow ||
        (isBow && isReloading) ||
        (isStanceClear && (!isReloading || !isMeleeWeapon)));

    // When full grip solver drives active firearm/bow aim, it applies weapon pitch & hitFlinch directly — avoid doubling spine aimPitch!
    const willUseFullGripAim =
      canUseFullGripSolver &&
      !isHolsterOrThrow &&
      !isMeleeWeapon &&
      Boolean(actor.rightArmBone && actor.rightForeArmBone && actor.leftArmBone && actor.leftForeArmBone);

    // Unified Actor-Space Spine/Neck/Head Aim Pitch + Turn-in-Place Twist + RunStop Lean-Back + Directional Hit-Flinch
    // (100% consistent across standing & crouching — eliminates crouch yaw pop & raw local Euler drift!)
    if (!suppressAimOffsets && !isReloading) {
      const pitchTotal = willUseFullGripAim
        ? runStopPitch * 0.55
        : spinePitchDelta + runStopPitch * 0.55 + flinchPitch;
      const yawTotal = turnYaw + flinchYaw;
      if (actor.spineRootBone && (Math.abs(pitchTotal) > 0.002 || Math.abs(yawTotal) > 0.002 || Math.abs(bankRoll) > 0.002)) {
        applyActorSpaceBoneRot(
          actor.root,
          actor.spineRootBone,
          pitchTotal * 0.28,
          yawTotal * 0.28,
          bankRoll * 0.35
        );
      }
      if (actor.spine2Bone) {
        const useGripSolverSpine = Boolean(
          actor.weaponRig && !actor.hasShield && !isInjector && !isMeleeWeapon && activeWeaponObj
        );
        applyActorSpaceBoneRot(
          actor.root,
          actor.spine2Bone,
          pitchTotal * 0.52,
          yawTotal * 0.44 - (useGripSolverSpine ? 0 : 0.10),
          bankRoll * 0.20
        );
      }
      if (actor.neckBone) {
        applyActorSpaceBoneRot(
          actor.root,
          actor.neckBone,
          headPitchDelta * 0.35 + (willUseFullGripAim ? 0 : flinchPitch * 0.25),
          yawTotal * 0.14,
          0
        );
      }
      if (actor.headBone) {
        applyActorSpaceBoneRot(
          actor.root,
          actor.headBone,
          headPitchDelta * 0.65 + (willUseFullGripAim ? 0 : flinchPitch * 0.30),
          yawTotal * 0.14,
          0
        );
      }
    }

    // Pose 09: Heavy Two-Handed Overhead Smash (3-phase windup -> explosive slam -> smooth recovery!)
    if (!suppressAimOffsets && heavySmash > 0.001) {
      if (isTwoHandFirearm) {
        // Deterministic Pose 09 two-handed rifle smash: keep LeftHand free for exact foregrip TwoBoneIK lock!
        let smBlend = 0;
        let spineRx = 0;
        let headRx = 0;
        let rArmX = -0.26;
        let rArmY = 0.36;
        let rArmZ = 0.89;
        let rForeX = 0.66;
        let rForeY = 0.56;
        let rForeZ = -0.50;
        let lungeScale = 0;

        if (heavySmash < 0.36) {
          smBlend = THREE.MathUtils.smoothstep(heavySmash, 0, 0.36);
          spineRx = -0.07;
          headRx = 0.04;
        } else if (heavySmash < 0.62) {
          const s = THREE.MathUtils.smoothstep(heavySmash, 0.36, 0.62);
          smBlend = 1.0;
          spineRx = THREE.MathUtils.lerp(-0.07, 0.34, s);
          headRx = THREE.MathUtils.lerp(0.04, -0.14, s);
          rArmX = THREE.MathUtils.lerp(-0.26, -0.28, s);
          rArmY = THREE.MathUtils.lerp(0.36, -0.54, s);
          rArmZ = THREE.MathUtils.lerp(0.89, 0.79, s);
          rForeX = THREE.MathUtils.lerp(0.66, 0.42, s);
          rForeY = THREE.MathUtils.lerp(0.56, 0.14, s);
          rForeZ = THREE.MathUtils.lerp(-0.50, 0.90, s);
          lungeScale = s;
        } else {
          smBlend = 1 - THREE.MathUtils.smoothstep(heavySmash, 0.62, 1.0);
          spineRx = 0.34;
          headRx = -0.14;
          rArmX = -0.28;
          rArmY = -0.54;
          rArmZ = 0.79;
          rForeX = 0.42;
          rForeY = 0.14;
          rForeZ = 0.90;
          lungeScale = smBlend;
        }

        if (smBlend > 0.001) {
          setActorSpaceBoneAbsRot(actor.root, actor.spine2Bone, spineRx, 0, 0, smBlend);
          setActorSpaceBoneAbsRot(actor.root, actor.headBone, headRx, 0, 0, smBlend);
          setActorSpaceBoneTargetDir(actor.root, actor.rightArmBone, actor.rightForeArmBone, rArmX, rArmY, rArmZ, smBlend);
          setActorSpaceBoneTargetDir(actor.root, actor.rightForeArmBone, actor.rightHandBone, rForeX, rForeY, rForeZ, smBlend);
          if (lungeScale > 0.01 && airborneBlend < 0.2 && slideBlend < 0.2) {
            applyActorSpaceBoneRot(actor.root, actor.rightUpLegBone, -0.32 * lungeScale, 0, 0);
            applyActorSpaceBoneRot(actor.root, actor.rightLegBone, 0.52 * lungeScale, 0, 0);
          }
        }
      } else if (isMeleeWeapon) {
        // Arm IK, elbow poles & torso coil are solved deterministically in solveCrowbarMeleePose(); keep only subtle lower-body lunge here!
        const lungeScale =
          heavySmash >= 0.30 && heavySmash < 0.56
            ? THREE.MathUtils.smoothstep(heavySmash, 0.30, 0.56)
            : heavySmash >= 0.56
              ? 1 - THREE.MathUtils.smoothstep(heavySmash, 0.56, 1.0)
              : 0;
        if (lungeScale > 0.01 && airborneBlend < 0.2 && slideBlend < 0.2) {
          applyActorSpaceBoneRot(actor.root, actor.rightUpLegBone, -0.32 * lungeScale, 0, 0);
          applyActorSpaceBoneRot(actor.root, actor.rightLegBone, 0.50 * lungeScale, 0, 0);
        }
      } else {
        let armRx = 0;
        let rightRy = 0;
        let rightRz = 0;
        let leftRy = 0;
        let leftRz = 0;
        let foreRx = 0;
        let spineRx = 0;
        let headRx = 0;
        let lungeScale = 0;

        if (heavySmash < 0.36) {
          const w = THREE.MathUtils.smoothstep(heavySmash, 0, 0.36);
          armRx = -2.35 * w;
          rightRy = -0.22 * w;
          rightRz = 0.26 * w;
          leftRy = 0.28 * w;
          leftRz = -0.26 * w;
          foreRx = -0.58 * w;
          spineRx = -0.26 * w;
          headRx = 0.16 * w;
        } else if (heavySmash < 0.62) {
          const s = THREE.MathUtils.smoothstep(heavySmash, 0.36, 0.62);
          armRx = THREE.MathUtils.lerp(-2.35, -0.32, s);
          rightRy = THREE.MathUtils.lerp(-0.22, 0.24, s);
          rightRz = THREE.MathUtils.lerp(0.26, -0.14, s);
          leftRy = THREE.MathUtils.lerp(0.28, -0.18, s);
          leftRz = THREE.MathUtils.lerp(-0.26, 0.14, s);
          foreRx = THREE.MathUtils.lerp(-0.58, -0.18, s);
          spineRx = THREE.MathUtils.lerp(-0.26, 0.42, s);
          headRx = THREE.MathUtils.lerp(0.16, -0.24, s);
          lungeScale = s;
        } else {
          const r = 1 - THREE.MathUtils.smoothstep(heavySmash, 0.62, 1.0);
          armRx = -0.32 * r;
          rightRy = 0.24 * r;
          rightRz = -0.14 * r;
          leftRy = -0.18 * r;
          leftRz = 0.14 * r;
          foreRx = -0.18 * r;
          spineRx = 0.42 * r;
          headRx = -0.24 * r;
          lungeScale = r;
        }

        applyActorSpaceBoneRot(actor.root, actor.spine2Bone, spineRx, 0, 0);
        applyActorSpaceBoneRot(actor.root, actor.headBone, headRx, 0, 0);
        applyActorSpaceBoneRot(actor.root, actor.rightArmBone, armRx, rightRy, rightRz);
        applyActorSpaceBoneRot(actor.root, actor.rightForeArmBone, foreRx, 0, 0);
        applyActorSpaceBoneRot(actor.root, actor.leftArmBone, armRx * 0.96, leftRy, leftRz);
        applyActorSpaceBoneRot(actor.root, actor.leftForeArmBone, foreRx, 0, 0);
        if (lungeScale > 0.01 && airborneBlend < 0.2 && slideBlend < 0.2) {
          applyActorSpaceBoneRot(actor.root, actor.rightUpLegBone, -0.36 * lungeScale, 0, 0);
          applyActorSpaceBoneRot(actor.root, actor.rightLegBone, 0.58 * lungeScale, 0, 0);
        }
      }
    } else if (!suppressAimOffsets && meleeSwing > 0.001) {
      // Pose 09: Light Melee Swing (crowbar arms solved cleanly in solveCrowbarMeleePose!)
      if (isMeleeWeapon) {
        // Delegated to solveCrowbarMeleePose() below (prevents double-stacking elbow over face!)
      } else if (isBow || isPistol) {
        applyActorSpaceBoneRot(actor.root, actor.spine2Bone, meleeSwing * 0.16, meleeSwing * 0.38, 0);
        applyActorSpaceBoneRot(actor.root, actor.rightArmBone, -meleeSwing * 0.38, meleeSwing * 0.42, 0);
        applyActorSpaceBoneRot(actor.root, actor.rightForeArmBone, -meleeSwing * 0.18, meleeSwing * 0.24, 0);
      } else {
        // Two-handed rifle-butt / muzzle bash: LeftHand stays locked to foregrip via TwoBoneIK below!
        setActorSpaceBoneAbsRot(actor.root, actor.spine2Bone, 0.14, 0.32, 0, meleeSwing);
        setActorSpaceBoneTargetDir(actor.root, actor.rightArmBone, actor.rightForeArmBone, -0.34, -0.78, 0.52, meleeSwing);
        setActorSpaceBoneTargetDir(actor.root, actor.rightForeArmBone, actor.rightHandBone, 0.48, 0.44, 0.76, meleeSwing);
      }
    } else if (!suppressAimOffsets && isMeleeWeapon && !isReloading && !isHolsterOrThrow) {
      // Pose 01/02/03: Delegated to deterministic solveCrowbarIdlePose() below for exact wrist roll & J-hook orientation!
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
    } else if (
      isBow &&
      !canUseFullGripSolver &&
      !suppressAimOffsets &&
      !isReloading &&
      actor.currentActionName !== 'bow' &&
      !actor.layeredAnim?.hasBakedRunStops &&
      actor.leftHandBone
    ) {
      actor.leftHandBone.rotation.y += 0.35;
    }

    // Keep Compound Bow cleanly in LeftHand (vertical upright archer grip!) and firearms/crowbar/injector in RightHand
    // at absolute 1:1 world-meter scale, plus 3rd-person damped weapon kickback & muzzle climb impulse!
    const wKickZ = loco?.weaponKickZ ? THREE.MathUtils.clamp(loco.weaponKickZ, -0.08, 0.02) : 0;
    const wKickPitch = loco?.weaponKickPitch ? THREE.MathUtils.clamp(loco.weaponKickPitch, -0.28, 0.28) : 0;

    if (actor.weaponSocket && actor.rightHandBone && actor.leftHandBone) {
      actor.weaponSocket.scale.set(invScale, invScale, invScale);
      if (activeWeaponObj) {
        activeWeaponObj.scale.set(1, 1, 1);
      }

      // Physical TPP Magazine Removal & Replacement + Bolt/Slide Rack updated BEFORE solveFullWeaponPoseAndGrips
      // so LeftHand locks directly to the exact same-frame `tppMag.matrixWorld` (<= 1.5cm flush contact, 0-frame lag)!
      if (activeWeaponObj) {
        const tppMag = activeWeaponObj.getObjectByName('Magazine');
        const tppBolt = activeWeaponObj.getObjectByName('Bolt') ?? activeWeaponObj.getObjectByName('Slide');
        const rp = loco?.reloadProgress ? THREE.MathUtils.clamp(loco.reloadProgress, 0, 1) : 0;
        const reloadAnchor = WEAPON_RELOAD_ANCHORS[activeWeaponObj.name];
        if (tppMag && (!reloadAnchor || reloadAnchor.hasMag)) {
          if (isReloading && rp > 0.005 && rp < 0.995) {
            const dropY = reloadAnchor ? reloadAnchor.dropY : isPistol ? -0.105 : -0.24;
            const dropZ = reloadAnchor ? reloadAnchor.dropZ : isPistol ? -0.028 : 0.02;
            const pivX = reloadAnchor ? reloadAnchor.magBaseLocal[0] : 0.0;
            const pivY = reloadAnchor ? reloadAnchor.magBaseLocal[1] : isPistol ? -0.048 : -0.095;
            const pivZ = reloadAnchor ? reloadAnchor.magBaseLocal[2] : isPistol ? -0.016 : 0.094;
            let t = 0;
            let rx = 0;
            let rz = 0;
            if (rp < 0.16) {
              tppMag.visible = true;
              tppMag.position.set(0, 0, 0);
              tppMag.rotation.set(0, 0, 0);
            } else if (rp < 0.44) {
              const u = (rp - 0.16) / 0.28;
              t = u * u * (3 - 2 * u);
              rx = -t * (isPistol ? 0.08 : 0.20);
              rz = t * (isPistol ? 0.05 : 0.10);
              tppMag.visible = true;
              tppMag.rotation.set(rx, 0, rz);
              _ikTargetW.set(pivX, pivY, pivZ).applyQuaternion(tppMag.quaternion);
              tppMag.position.set(
                pivX - _ikTargetW.x,
                t * dropY + (pivY - _ikTargetW.y),
                t * dropZ + (pivZ - _ikTargetW.z)
              );
            } else if (rp < 0.56) {
              tppMag.visible = false;
              tppMag.position.set(0, dropY, dropZ);
              tppMag.rotation.set(0, 0, 0);
            } else if (rp < 0.80) {
              const u = (rp - 0.56) / 0.24;
              const s = u * u * (3 - 2 * u);
              t = 1 - s;
              rx = -t * (isPistol ? 0.06 : 0.16);
              rz = t * (isPistol ? 0.04 : 0.07);
              tppMag.visible = true;
              tppMag.rotation.set(rx, 0, rz);
              _ikTargetW.set(pivX, pivY, pivZ).applyQuaternion(tppMag.quaternion);
              tppMag.position.set(
                pivX - _ikTargetW.x,
                t * dropY + (pivY - _ikTargetW.y),
                t * dropZ + (pivZ - _ikTargetW.z)
              );
            } else {
              tppMag.visible = true;
              tppMag.position.set(0, 0, 0);
              tppMag.rotation.set(0, 0, 0);
            }
          } else {
            tppMag.visible = true;
            tppMag.position.set(0, 0, 0);
            tppMag.rotation.set(0, 0, 0);
          }
          tppMag.updateMatrixWorld(false);
        }
        if (tppBolt) {
          let rackZ = 0;
          if (isReloading && rp > 0.80 && rp < 0.96) {
            const u = (rp - 0.80) / 0.16;
            rackZ = -(0.5 - 0.5 * Math.cos(u * Math.PI * 2)) * 0.042;
          }
          tppBolt.position.z = rackZ;
          tppBolt.updateMatrixWorld(false);
        }
      }

      const keepTwoHandMeleeGrip = isTwoHandFirearm && (meleeSwing > 0.001 || heavySmash > 0.001);
      const offHandWeight = keepTwoHandMeleeGrip
        ? 1.0
        : !suppressAimOffsets &&
          !isReloading &&
          !actor.hasShield &&
          !isMeleeWeapon &&
          !isInjector &&
          meleeSwing <= 0.001 &&
          heavySmash <= 0.001 &&
          vaultP <= 0.005 &&
          healP <= 0.005 &&
          proneBlend <= 0.2
          ? THREE.MathUtils.clamp(loco?.offHandIKWeight ?? 1.0, 0, 1)
          : 0;

      const solvedByFullGrip =
        canUseFullGripSolver && activeWeaponObj
          ? solveFullWeaponPoseAndGrips(actor, activeWeaponObj, p, wKickZ, wKickPitch, offHandWeight, loco)
          : false;

      // TPP held grenade prop (lazily instantiated from cached frag_grenade.glb, 0 DC when hidden!)
      if (actor.rightHandBone) {
        const showTppGrenade = grenadeThrow > 0.01 && grenadeThrow < 0.52;
        let gProp = _tppGrenadeProps.get(actor);
        if (showTppGrenade && !gProp) {
          gProp = this.instantiatePropFromCache('assets/models/weapons/frag_grenade.glb', undefined, {
            castShadow: !this.isMobile,
            receiveShadow: !this.isMobile
          }) ?? undefined;
          if (gProp) {
            gProp.name = 'tppGrenadeProp';
            actor.rightHandBone.add(gProp);
            _tppGrenadeProps.set(actor, gProp);
          }
        }
        if (gProp) {
          gProp.visible = showTppGrenade;
          if (showTppGrenade) {
            const palmY = actor.weaponRig
              ? Math.min(0.068, Math.max(0.044, actor.weaponRig.rightHand.palmLenUnscaled * 0.56))
              : 0.052;
            gProp.scale.set(invScale, invScale, invScale);
            gProp.position.set(0.0, palmY + 0.008 * invScale, 0.040 * invScale);
            gProp.quaternion.copy(_tppGrenadeQuat);
          }
        }
      }

      const slingForVaultOrHeal = Boolean(
        actor.spine2Bone && !actor.hasShield && !isInjector && (vaultP > 0.005 || healP > 0.005)
      );

      if (slingForVaultOrHeal || (healP > 0.005 && isInjector)) {
        if (slingForVaultOrHeal) {
          slingWeaponToSpine2(actor, invScale, isBow, isPistol, weaponName);
        }
        if (vaultP > 0.005) {
          const vaultWristW =
            THREE.MathUtils.smoothstep(vaultP, 0.0, 0.14) * (1 - THREE.MathUtils.smoothstep(vaultP, 0.86, 1.0));
          applyVaultHandsAndFingers(actor, vaultWristW, Boolean(loco?.skipFingers), vaultP);
        } else if (healP > 0.005) {
          if (isInjector && actor.rightHandBone) {
            if (actor.weaponSocket.parent !== actor.rightHandBone) {
              actor.rightHandBone.add(actor.weaponSocket);
            }
            const palmY = actor.weaponRig
              ? Math.min(0.068, Math.max(0.044, actor.weaponRig.rightHand.palmLenUnscaled * 0.56))
              : INJECTOR_SOCKET_POS.y;
            actor.weaponSocket.position.set(
              INJECTOR_SOCKET_POS.x * invScale,
              palmY,
              INJECTOR_SOCKET_POS.z * invScale
            );
            actor.weaponSocket.quaternion.copy(INJECTOR_SOCKET_QUAT);
          }
          solveHealInjectorPose(actor, healP, Boolean(loco?.skipFingers));
        }
      } else if (!solvedByFullGrip && holsterBlend < 0.48 && grenadeThrow <= 0.01) {
        if (isBow) {
          if (actor.weaponSocket.parent !== actor.leftHandBone) {
            actor.leftHandBone.add(actor.weaponSocket);
          }
          actor.weaponSocket.position.copy(BOW_GRIP_LOCAL_POS).multiplyScalar(invScale);

          actor.root.updateWorldMatrix(false, false);
          actor.leftHandBone.updateWorldMatrix(true, false);
          actor.root.getWorldQuaternion(_bowRootWorldQ);
          actor.leftHandBone.getWorldQuaternion(_bowHandWorldQ);
          const bowPitch = THREE.MathUtils.clamp(-p * 0.65, -0.38, 0.38);
          const bowCant = actor.currentActionName === 'bow' || (loco?.bowDrawWeight ?? 0) > 0.1 ? -0.10 : 0.0;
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
            actor.weaponSocket.quaternion.copy(FIREARM_SOCKET_QUAT);
          } else if (isMeleeWeapon) {
            actor.weaponSocket.position.copy(CROWBAR_SOCKET_POS).multiplyScalar(invScale);
            actor.weaponSocket.rotation.copy(CROWBAR_SOCKET_ROT);
          } else if (isInjector) {
            const palmY = actor.weaponRig
              ? Math.min(0.068, Math.max(0.044, actor.weaponRig.rightHand.palmLenUnscaled * 0.56))
              : INJECTOR_SOCKET_POS.y;
            actor.weaponSocket.position.set(
              INJECTOR_SOCKET_POS.x * invScale,
              palmY,
              INJECTOR_SOCKET_POS.z * invScale
            );
            actor.weaponSocket.quaternion.copy(INJECTOR_SOCKET_QUAT);
          } else {
            actor.weaponSocket.position.copy(FIREARM_SOCKET_POS).multiplyScalar(invScale);
            actor.weaponSocket.quaternion.copy(FIREARM_SOCKET_QUAT);
          }

          // Deterministic 2-bone IK solver for barbed crowbar idle carry, light sweep & heavy smash
          if (!suppressAimOffsets && isMeleeWeapon) {
            if (meleeSwing > 0.001 || heavySmash > 0.001) {
              solveCrowbarMeleePose(actor, meleeSwing, heavySmash, Boolean(loco?.skipFingers));
            } else if (!isReloading) {
              solveCrowbarIdlePose(actor, Boolean(loco?.skipFingers));
            }
          }

          // Keep firearms dead level forward in prone (suppressAimOffsets skips WeaponGripSolver when proneBlend > 0.2)
          if (proneBlend > 0.2 && !isReloading && !isMeleeWeapon && !isInjector && !actor.hasShield) {
            actor.root.updateWorldMatrix(false, false);
            actor.rightHandBone.updateWorldMatrix(true, false);
            actor.root.getWorldQuaternion(_bowRootWorldQ);
            actor.rightHandBone.getWorldQuaternion(_bowHandWorldQ);
            _bowAimEuler.set(THREE.MathUtils.clamp(-p * 0.45, -0.35, 0.35), 0, 0, 'YXZ');
            _bowDesiredActorQ.setFromEuler(_bowAimEuler);
            _bowDesiredWorldQ.copy(_bowRootWorldQ).multiply(_bowDesiredActorQ);
            _bowHandWorldQ.invert().multiply(_bowDesiredWorldQ);
            actor.weaponSocket.quaternion.slerp(_bowHandWorldQ, proneBlend);
          }

          // Apply crisp 3rd-person damped firearm recoil kickback & muzzle climb directly on weaponSocket
          if (Math.abs(wKickZ) > 0.0005 || Math.abs(wKickPitch) > 0.001) {
            actor.weaponSocket.position.z += wKickZ * invScale;
            _ikRecoilEuler.set(-wKickPitch, 0, 0, 'XYZ');
            _ikRecoilQ.setFromEuler(_ikRecoilEuler);
            actor.weaponSocket.quaternion.multiply(_ikRecoilQ);
          }
          if (isReloading && !isMeleeWeapon && !isInjector && !actor.hasShield) {
            applyTriggerDisciplineIndex(actor.weaponRig);
          }
        }

        const proneForegripW =
          proneBlend > 0.2 &&
          !isBow &&
          !isReloading &&
          !isMeleeWeapon &&
          !isInjector &&
          !actor.hasShield
            ? proneBlend * THREE.MathUtils.clamp(loco?.offHandIKWeight ?? 1.0, 0, 1)
            : 0;
        const effectiveOffHandW = Math.max(offHandWeight, proneForegripW);

        if (effectiveOffHandW > 0.02 && activeWeaponObj) {
          actor.root.updateMatrixWorld(true);
          const ry = actor.root.rotation.y;
          _ikRootFwd.set(Math.sin(ry), 0, Math.cos(ry));
          _ikRootRight.set(-Math.cos(ry), 0, Math.sin(ry));

          if (isBow) {
            const bowDrawW = THREE.MathUtils.clamp(loco?.bowDrawWeight ?? 0, 0, 1);
            const nock = activeWeaponObj.getObjectByName('bowNock');
            if (
              !actor.layeredAnim?.hasBakedRunStops &&
              bowDrawW > 0.08 &&
              nock &&
              actor.rightArmBone &&
              actor.rightForeArmBone &&
              actor.rightHandBone
            ) {
              nock.getWorldPosition(_ikTargetW);
              _ikTargetW.addScaledVector(_ikRootFwd, -0.22 * bowDrawW);
              _ikShoulderW.setFromMatrixPosition(actor.rightArmBone.matrixWorld);
              _ikPoleW
                .copy(_ikShoulderW)
                .addScaledVector(_ikRootRight, 0.42)
                .addScaledVector(_ikRootFwd, -0.22)
                .addScaledVector(_ikRootUp, 0.14);
              solveTwoBoneIK(
                actor.rightArmBone,
                actor.rightForeArmBone,
                actor.rightHandBone,
                _ikTargetW,
                _ikPoleW,
                bowDrawW * offHandWeight,
                -0.55,
                0
              );
            }
          } else {
            const foregrip = activeWeaponObj.getObjectByName('foregrip');
            if (foregrip && actor.leftArmBone && actor.leftForeArmBone && actor.leftHandBone) {
              foregrip.getWorldPosition(_ikTargetW);
              _ikShoulderW.setFromMatrixPosition(actor.leftArmBone.matrixWorld);
              const smashPoleUp =
                keepTwoHandMeleeGrip && heavySmash > 0.001
                  ? heavySmash < 0.36
                    ? THREE.MathUtils.smoothstep(heavySmash, 0, 0.36)
                    : heavySmash < 0.62
                      ? 1 - THREE.MathUtils.smoothstep(heavySmash, 0.36, 0.62)
                      : 0
                  : 0;
              _ikPoleW
                .copy(_ikShoulderW)
                .addScaledVector(_ikRootRight, -0.34)
                .addScaledVector(_ikRootUp, THREE.MathUtils.lerp(-0.44, 0.22, smashPoleUp))
                .addScaledVector(_ikRootFwd, -0.10);
              solveTwoBoneIK(
                actor.leftArmBone,
                actor.leftForeArmBone,
                actor.leftHandBone,
                _ikTargetW,
                _ikPoleW,
                effectiveOffHandW,
                0.55,
                0
              );
              if (keepTwoHandMeleeGrip) {
                applyMeleeTwoHandGrip(actor, activeWeaponObj, Boolean(loco?.skipFingers));
              }
            }
          }
        }
      }
    }
  }

  /**
   * Immediately parents and aligns `actor.weaponSocket` onto the correct hand bone (LeftHand for Compound Bow,
   * RightHand for firearms, crowbar, and trauma injector) at 1:1 world-meter scale.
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
      if (weaponId === 'glock17_sup' || weaponId === 'tactical_pistol') {
        actor.weaponSocket.position.copy(GLOCK_SOCKET_POS).multiplyScalar(invScale);
        actor.weaponSocket.quaternion.copy(FIREARM_SOCKET_QUAT);
      } else if (weaponId === 'barbed_crowbar') {
        actor.weaponSocket.position.copy(CROWBAR_SOCKET_POS).multiplyScalar(invScale);
        actor.weaponSocket.rotation.copy(CROWBAR_SOCKET_ROT);
      } else if (weaponId === 'trauma_injector') {
        const palmY = actor.weaponRig
          ? Math.min(0.068, Math.max(0.044, actor.weaponRig.rightHand.palmLenUnscaled * 0.56))
          : INJECTOR_SOCKET_POS.y;
        actor.weaponSocket.position.set(
          INJECTOR_SOCKET_POS.x * invScale,
          palmY,
          INJECTOR_SOCKET_POS.z * invScale
        );
        actor.weaponSocket.quaternion.copy(INJECTOR_SOCKET_QUAT);
      } else {
        actor.weaponSocket.position.copy(FIREARM_SOCKET_POS).multiplyScalar(invScale);
        actor.weaponSocket.quaternion.copy(FIREARM_SOCKET_QUAT);
      }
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

  public disposeObjectHierarchy(obj: THREE.Object3D, mixer?: THREE.AnimationMixer): void {
    const uncacheTrackedMixer = (target: THREE.Object3D, explicitMixer?: THREE.AnimationMixer): void => {
      const m = explicitMixer ?? this.actorMixerMap.get(target);
      if (!m) return;
      m.stopAllAction();
      const mixerRoot = m.getRoot() as THREE.Object3D | undefined;
      if (mixerRoot) {
        m.uncacheRoot(mixerRoot);
        this.actorMixerMap.delete(mixerRoot);
      }
      m.uncacheRoot(target);
      this.actorMixerMap.delete(target);
    };

    uncacheTrackedMixer(obj, mixer);
    obj.traverse((child) => {
      uncacheTrackedMixer(child);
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

    for (const tex of this.aoFallbackTracker.disposables) {
      tex.dispose();
    }
    this.aoFallbackTracker.disposables.clear();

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

    const disposedTex = new Set<THREE.Texture>();
    for (const gltf of this.gltfCache.values()) {
      gltf.scene.traverse((child) => {
        const mesh = child as THREE.Mesh;
        if (mesh.geometry) {
          mesh.geometry.dispose();
        }
        if (mesh.material) {
          const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
          for (const m of mats) {
            disposeMaterialTextures(m, disposedTex);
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
    this.weaponRoughnessTex.dispose();
    this.ktx2Loader.dispose();
  }
}
