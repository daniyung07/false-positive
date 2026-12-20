import * as THREE from 'three';
import { solveTwoBoneIK } from './TwoBoneIK';
import type { RiggedActorInstance, TacticalLocomotionPose, WeaponSocketManifest } from '../engine/AssetLoader';

export interface ReloadCheckpointFractions {
  magOut: number;
  magIn: number;
  boltRack: number;
}

const DEFAULT_RELOAD_CHECKPOINTS: ReloadCheckpointFractions = {
  magOut: 0.32,
  magIn: 0.68,
  boltRack: 0.90
};

let _weaponSocketManifest: WeaponSocketManifest | null = null;

/**
 * Registers the Blender-solved `weapon_sockets.json` manifest (called by AssetLoader once loaded).
 * Gracefully handles null/partial manifests, optional `clara`, and optional `reloadCheckpoints`.
 */
export function setWeaponSocketManifest(manifest: WeaponSocketManifest | null | undefined): void {
  _weaponSocketManifest = manifest ?? null;
}

/**
 * Returns normalized `[0..1]` Battlefield-style reload checkpoint thresholds (`magOut`, `magIn`, `boltRack`),
 * reading `weapon_sockets.json` when available and falling back safely to `[0.32, 0.68, 0.90]`.
 */
export function getReloadCheckpoints(out?: ReloadCheckpointFractions): ReloadCheckpointFractions {
  const rc = _weaponSocketManifest?.reloadCheckpoints;
  const rawOut = typeof rc?.mag_out === 'number' && Number.isFinite(rc.mag_out) ? rc.mag_out : DEFAULT_RELOAD_CHECKPOINTS.magOut;
  const rawIn = typeof rc?.mag_in === 'number' && Number.isFinite(rc.mag_in) ? rc.mag_in : DEFAULT_RELOAD_CHECKPOINTS.magIn;
  const rawBolt = typeof rc?.bolt_rack === 'number' && Number.isFinite(rc.bolt_rack) ? rc.bolt_rack : DEFAULT_RELOAD_CHECKPOINTS.boltRack;

  const valid =
    rawOut >= 0.10 &&
    rawOut < rawIn &&
    rawIn < rawBolt &&
    rawBolt <= 0.99;

  const magOut = valid ? rawOut : DEFAULT_RELOAD_CHECKPOINTS.magOut;
  const magIn = valid ? rawIn : DEFAULT_RELOAD_CHECKPOINTS.magIn;
  const boltRack = valid ? rawBolt : DEFAULT_RELOAD_CHECKPOINTS.boltRack;

  if (out) {
    out.magOut = magOut;
    out.magIn = magIn;
    out.boltRack = boltRack;
    return out;
  }
  return { magOut, magIn, boltRack };
}

/**
 * Cached 3-phalanx chain for a single Mixamo finger (bind-pose rest quats + pre-aim snapshot quats).
 * Zero allocations after initial actor creation.
 */
export interface FingerChainRig {
  b1: THREE.Bone | null;
  b2: THREE.Bone | null;
  b3: THREE.Bone | null;
  /** Exact T-pose bind local quaternions captured ONCE at GLB clone time before any AnimationMixer updates. */
  bind1: THREE.Quaternion;
  bind2: THREE.Quaternion;
  bind3: THREE.Quaternion;
  /** Thumb1 bind quaternion with Euler XYZ Z-abduction stripped (equals bind1 on non-thumb chains). */
  neutral1: THREE.Quaternion;
  /** Pre-aim snapshot quaternions restored by `restorePreAimPose()` for 100% idempotency (zero drift). */
  pre1: THREE.Quaternion;
  pre2: THREE.Quaternion;
  pre3: THREE.Quaternion;
}

export interface HandFingerRig {
  thumb: FingerChainRig;
  index: FingerChainRig;
  middle: FingerChainRig;
  ring: FingerChainRig;
  pinky: FingerChainRig;
  /** Measured unscaled distance from Hand wrist joint to Middle1 MCP knuckle (meters). */
  palmLenUnscaled: number;
}

export interface ActorWeaponRig {
  leftHand: HandFingerRig;
  rightHand: HandFingerRig;
  /** Measured unscaled total arm reach (UpArm + ForeArm, meters). */
  leftArmLenUnscaled: number;
  rightArmLenUnscaled: number;
  /** Measured per-hero safe IK reach ceilings (docs/pose_bone_specs/00_Master_Rig_Standards_Foot_Hand_6Heroes.md). */
  safeLeftArmReachUnscaled: number;
  safeRightArmReachUnscaled: number;
  /** Measured unscaled shoulder-to-shoulder half-width (meters). */
  shoulderHalfWidthUnscaled: number;
  /** True for bulky armor rigs (e.g. Jax EOD-9) needing extra forward/outer chest clearance. */
  isBulkyArmor: boolean;
}

type FingerPresetId =
  | 'rifle_main_right'
  | 'pistol_main_right'
  | 'foregrip_cclamp_left'
  | 'forend_cup_left'
  | 'pistol_thumbs_fwd_left'
  | 'bow_riser_left'
  | 'bow_string_draw_right'
  | 'bow_ready_right'
  | 'crowbar_fist_right'
  | 'relaxed_open_left'
  | 'relaxed_open_right';

interface FingerAnglesDeg {
  /** [proximal X, intermediate X, distal X] curl inward (+deg curls into palm +Z_hand). */
  index: readonly [number, number, number];
  middle: readonly [number, number, number];
  ring: readonly [number, number, number];
  pinky: readonly [number, number, number];
  /** Thumb1 Euler [rx, ry, rz] deg + Thumb2 rx + Thumb3 rx (+Z Right / -Z Left opposes thumb inward). */
  thumb1: readonly [number, number, number];
  thumb2X: number;
  thumb3X: number;
}

interface HandBasisSpec {
  /** Desired wrist->knuckle direction (+Y_hand) in weapon local space. */
  palmFwd: readonly [number, number, number];
  /** Desired palm-facing normal (+Z_hand) in weapon local space. */
  palmOut: readonly [number, number, number];
  /** Fraction of palmLen from wrist to palm grip center along +Y_hand. */
  palmFwdRatio: number;
  /** Glove/palm thickness + half grip radius along +Z_hand (meters). */
  palmThickness: number;
}

interface WeaponGripSpec {
  mode: 'rifle_2h' | 'pistol_2h' | 'bow_2h' | 'melee_1h';
  /** Main hand grip center in weapon local space (meters). */
  mainGripLocal: readonly [number, number, number];
  /** Buttpad local Z for shoulder-fired weapons (meters). */
  buttpadLocalZ: number;
  /** Buttpad local Y for shoulder-fired weapons (meters). */
  buttpadLocalY: number;
  /** Auxiliary support hand palm surface target in weapon local space (meters). */
  auxGripLocal: readonly [number, number, number];
  /** Actor-space upper-torso blade yaw (rad, negative rotates LeftShoulder forward & RightShoulder back). */
  torsoBladeYaw: number;
  /** Actor-space forward athletic torso lean pitch (rad, positive leans chest slightly forward). */
  torsoForwardPitch: number;
  /** Subtle chin tuck / cheek weld pitch on Head (rad). */
  headCheekPitch: number;
  /** Shoulder-pocket anchor offsets relative to chest/shoulder height in actor space (meters). */
  pocketSide: number;
  pocketUp: number;
  pocketFwd: number;
  /** Additional ADS raise (meters) and inward cheek-weld pull toward eye centerline (meters). */
  adsRaiseY: number;
  adsCenterShift: number;
  mainHand: HandBasisSpec;
  auxHand: HandBasisSpec;
  mainFingers: FingerPresetId;
  auxFingers: FingerPresetId;
}

const DEG2RAD = Math.PI / 180;

/**
 * Anatomical 15-bone per-hand finger curl presets calibrated directly from our 6 Nano Banana 3-panel
 * rigging sheets and verified universal Mixamo local bone axes across all 6 hero GLBs:
 *  - Index/Middle/Ring/Pinky local +X rotates fingers INWARD into palm (+Z_hand) on BOTH hands.
 *  - Thumb1 local +X curls thumb inward; +Z (Right) / -Z (Left) opposes thumb across palm.
 */
const FINGER_PRESETS: Record<FingerPresetId, FingerAnglesDeg> = {
  // Marcus (M4A1), Elena/Jax (Benelli M4), Talia (MP5A3): natural poised trigger-frame index + tight 3-finger pistol-grip wrap
  rifle_main_right: {
    index: [28, 44, 22],
    middle: [64, 82, 54],
    ring: [68, 84, 56],
    pinky: [70, 82, 54],
    thumb1: [16, -12, 26],
    thumb2X: 16,
    thumb3X: 10
  },
  // Clara (9mm Tactical Pistol): high-tang master grip, natural poised index along frame/trigger shoe, high forward thumb
  pistol_main_right: {
    index: [28, 44, 22],
    middle: [68, 84, 56],
    ring: [72, 86, 56],
    pinky: [74, 84, 54],
    thumb1: [10, -16, 20],
    thumb2X: 8,
    thumb3X: 4
  },
  // MP5A3 front vertical foregrip wrap + high forward thumb
  foregrip_cclamp_left: {
    index: [56, 70, 46],
    middle: [62, 76, 50],
    ring: [64, 76, 50],
    pinky: [62, 72, 46],
    thumb1: [12, 14, -18],
    thumb2X: 12,
    thumb3X: 6
  },
  // Marcus (M4A1 ribbed handguard), Elena/Jax (Benelli M4 ribbed forend), Vector/Remington: flat palm cup underneath, 4 fingers curling vertically up right flank
  forend_cup_left: {
    index: [48, 60, 40],
    middle: [52, 64, 42],
    ring: [52, 64, 42],
    pinky: [48, 58, 38],
    thumb1: [10, 12, -14],
    thumb2X: 10,
    thumb3X: 6
  },
  // Clara (9mm Tactical Pistol auxiliary support hand): thumbs-forward left wrap over right knuckles beneath trigger guard
  pistol_thumbs_fwd_left: {
    index: [62, 76, 50],
    middle: [66, 80, 54],
    ring: [68, 80, 54],
    pinky: [66, 76, 50],
    thumb1: [14, 16, -24],
    thumb2X: 18,
    thumb3X: 12
  },
  // Leo (Compound Bow main left hand): THUMB UP (+Y), relaxed 4-finger wrap around CNC riser front clear of arrow rest
  bow_riser_left: {
    index: [46, 60, 38],
    middle: [52, 64, 42],
    ring: [54, 66, 42],
    pinky: [52, 62, 40],
    thumb1: [6, 8, -10],
    thumb2X: 10,
    thumb3X: 6
  },
  // Leo (Compound Bow right draw hand at jawline): crisp 3-finger Mediterranean archery string hook + tucked pinky/thumb
  bow_string_draw_right: {
    index: [44, 78, 58],
    middle: [46, 80, 60],
    ring: [48, 78, 58],
    pinky: [68, 76, 50],
    thumb1: [24, -10, 34],
    thumb2X: 26,
    thumb3X: 14
  },
  // Leo (Compound Bow low-ready carry): gentle fingers resting on string/nock
  bow_ready_right: {
    index: [34, 48, 32],
    middle: [38, 52, 34],
    ring: [42, 54, 34],
    pinky: [46, 54, 34],
    thumb1: [16, -8, 22],
    thumb2X: 16,
    thumb3X: 8
  },
  // Clara (Barbed-Wire Crowbar): tight closed melee fist
  crowbar_fist_right: {
    index: [72, 86, 58],
    middle: [76, 88, 60],
    ring: [78, 86, 58],
    pinky: [76, 84, 56],
    thumb1: [26, -14, 40],
    thumb2X: 30,
    thumb3X: 16
  },
  // Natural relaxed athletic off-hand when holding 1-handed melee weapon or stowed sprint (Left thumb -Z inward)
  relaxed_open_left: {
    index: [22, 26, 16],
    middle: [26, 30, 18],
    ring: [30, 34, 20],
    pinky: [34, 38, 22],
    thumb1: [10, 8, -10],
    thumb2X: 10,
    thumb3X: 6
  },
  // Natural relaxed athletic right hand when weapon is stowed/holstered (Right thumb +Z inward)
  relaxed_open_right: {
    index: [22, 26, 16],
    middle: [26, 30, 18],
    ring: [30, 34, 20],
    pinky: [34, 38, 22],
    thumb1: [10, -8, 10],
    thumb2X: 10,
    thumb3X: 6
  }
};

const WEAPON_GRIP_SPECS: Record<string, WeaponGripSpec> = {
  weapon_m4a1: {
    mode: 'rifle_2h',
    mainGripLocal: [0.0, -0.068, -0.076],
    buttpadLocalZ: -0.352,
    buttpadLocalY: 0.015,
    auxGripLocal: [0.0, 0.024, 0.175],
    torsoBladeYaw: -0.54,
    torsoForwardPitch: 0.08,
    headCheekPitch: 0.05,
    pocketSide: -0.088,
    pocketUp: -0.040,
    pocketFwd: 0.128,
    adsRaiseY: 0.032,
    adsCenterShift: 0.022,
    mainHand: {
      palmFwd: [0.0, -0.12, 0.993],
      palmOut: [1.0, 0.0, 0.0],
      palmFwdRatio: 0.56,
      palmThickness: 0.021
    },
    auxHand: {
      // Palm flat UP flush underneath ribbed M4A1 handguard (0.0 mm contact, zero floating below barrel)
      palmFwd: [-0.88, -0.18, 0.44],
      palmOut: [-0.20, 0.98, 0.0],
      palmFwdRatio: 0.54,
      palmThickness: 0.020
    },
    mainFingers: 'rifle_main_right',
    auxFingers: 'forend_cup_left'
  },
  weapon_benelli_m4: {
    mode: 'rifle_2h',
    mainGripLocal: [0.0, -0.032, -0.080],
    buttpadLocalZ: -0.388,
    buttpadLocalY: -0.025,
    auxGripLocal: [0.0, 0.006, 0.260],
    torsoBladeYaw: -0.46,
    torsoForwardPitch: 0.09,
    headCheekPitch: 0.04,
    pocketSide: -0.092,
    pocketUp: -0.042,
    pocketFwd: 0.030,
    adsRaiseY: 0.036,
    adsCenterShift: 0.020,
    mainHand: {
      palmFwd: [0.0, -0.12, 0.993],
      palmOut: [1.0, 0.0, 0.0],
      palmFwdRatio: 0.56,
      palmThickness: 0.021
    },
    auxHand: {
      // Palm flat UP under ribbed forend, fingers pointing right-forward curling UP right flank, thumb forward along left flank!
      palmFwd: [-0.88, -0.18, 0.44],
      palmOut: [-0.20, 0.98, 0.0],
      palmFwdRatio: 0.54,
      palmThickness: 0.020
    },
    mainFingers: 'rifle_main_right',
    auxFingers: 'forend_cup_left'
  },
  weapon_mp5a3: {
    mode: 'rifle_2h',
    mainGripLocal: [0.0, -0.042, -0.112],
    buttpadLocalZ: -0.230,
    buttpadLocalY: 0.072,
    auxGripLocal: [0.0, -0.024, 0.068],
    torsoBladeYaw: -0.40,
    torsoForwardPitch: 0.07,
    headCheekPitch: 0.04,
    pocketSide: -0.080,
    pocketUp: -0.038,
    pocketFwd: 0.085,
    adsRaiseY: 0.036,
    adsCenterShift: 0.018,
    mainHand: {
      palmFwd: [0.0, -0.12, 0.993],
      palmOut: [1.0, 0.0, 0.0],
      palmFwdRatio: 0.56,
      palmThickness: 0.020
    },
    auxHand: {
      // Left palm wraps cleanly around the MP5A3 front vertical foregrip (0.72x scaled GLB)
      palmFwd: [-0.52, -0.18, 0.835],
      palmOut: [-0.84, 0.16, -0.518],
      palmFwdRatio: 0.54,
      palmThickness: 0.020
    },
    mainFingers: 'rifle_main_right',
    auxFingers: 'foregrip_cclamp_left'
  },
  weapon_vector_45: {
    mode: 'rifle_2h',
    mainGripLocal: [0.0, -0.050, -0.078],
    buttpadLocalZ: -0.305,
    buttpadLocalY: 0.012,
    auxGripLocal: [0.0, 0.020, 0.185],
    torsoBladeYaw: -0.40,
    torsoForwardPitch: 0.07,
    headCheekPitch: 0.04,
    pocketSide: -0.082,
    pocketUp: -0.040,
    pocketFwd: 0.032,
    adsRaiseY: 0.040,
    adsCenterShift: 0.018,
    mainHand: {
      palmFwd: [0.0, -0.12, 0.993],
      palmOut: [1.0, 0.0, 0.0],
      palmFwdRatio: 0.56,
      palmThickness: 0.020
    },
    auxHand: {
      // Left palm cupped flush underneath Vector .45 handguard
      palmFwd: [-0.88, -0.18, 0.44],
      palmOut: [-0.20, 0.98, 0.0],
      palmFwdRatio: 0.54,
      palmThickness: 0.020
    },
    mainFingers: 'rifle_main_right',
    auxFingers: 'forend_cup_left'
  },
  weapon_remington_700: {
    mode: 'rifle_2h',
    mainGripLocal: [0.0, -0.022, -0.080],
    buttpadLocalZ: -0.375,
    buttpadLocalY: -0.048,
    auxGripLocal: [0.0, 0.006, 0.245],
    torsoBladeYaw: -0.46,
    torsoForwardPitch: 0.08,
    headCheekPitch: 0.05,
    pocketSide: -0.088,
    pocketUp: -0.042,
    pocketFwd: 0.026,
    adsRaiseY: 0.048,
    adsCenterShift: 0.020,
    mainHand: {
      palmFwd: [0.0, -0.12, 0.993],
      palmOut: [1.0, 0.0, 0.0],
      palmFwdRatio: 0.56,
      palmThickness: 0.021
    },
    auxHand: {
      palmFwd: [-0.88, -0.18, 0.44],
      palmOut: [-0.20, 0.98, 0.0],
      palmFwdRatio: 0.54,
      palmThickness: 0.020
    },
    mainFingers: 'rifle_main_right',
    auxFingers: 'forend_cup_left'
  },
  weapon_tactical_pistol: {
    mode: 'pistol_2h',
    mainGripLocal: [0.0, -0.010, -0.014],
    buttpadLocalZ: -0.055,
    buttpadLocalY: 0.0,
    auxGripLocal: [0.014, -0.016, -0.004],
    torsoBladeYaw: -0.04,
    torsoForwardPitch: 0.06,
    headCheekPitch: 0.03,
    pocketSide: -0.008,
    pocketUp: -0.045,
    pocketFwd: 0.425,
    adsRaiseY: 0.052,
    adsCenterShift: 0.008,
    mainHand: {
      palmFwd: [0.0, -0.10, 0.995],
      palmOut: [1.0, 0.0, 0.0],
      palmFwdRatio: 0.56,
      palmThickness: 0.019
    },
    auxHand: {
      // Left heel of palm on left grip panel (~13° forward cant), left thumb straight forward along dust cover, 4 fingers wrapped under trigger guard!
      palmFwd: [0.08, -0.22, 0.972],
      palmOut: [-0.98, 0.14, 0.14],
      palmFwdRatio: 0.54,
      palmThickness: 0.019
    },
    mainFingers: 'pistol_main_right',
    auxFingers: 'pistol_thumbs_fwd_left'
  },
  weapon_glock17_sup: {
    mode: 'pistol_2h',
    mainGripLocal: [0.0, -0.058, -0.012],
    buttpadLocalZ: -0.055,
    buttpadLocalY: 0.0,
    auxGripLocal: [0.014, -0.062, 0.002],
    torsoBladeYaw: -0.04,
    torsoForwardPitch: 0.06,
    headCheekPitch: 0.03,
    pocketSide: -0.008,
    pocketUp: -0.045,
    pocketFwd: 0.425,
    adsRaiseY: 0.052,
    adsCenterShift: 0.008,
    mainHand: {
      palmFwd: [0.0, -0.10, 0.995],
      palmOut: [1.0, 0.0, 0.0],
      palmFwdRatio: 0.56,
      palmThickness: 0.019
    },
    auxHand: {
      palmFwd: [0.08, -0.22, 0.972],
      palmOut: [-0.98, 0.14, 0.14],
      palmFwdRatio: 0.54,
      palmThickness: 0.019
    },
    mainFingers: 'pistol_main_right',
    auxFingers: 'pistol_thumbs_fwd_left'
  },
  weapon_compound_bow: {
    mode: 'bow_2h',
    mainGripLocal: [-0.030, -0.010, 0.059],
    buttpadLocalZ: 0.0,
    buttpadLocalY: 0.0,
    auxGripLocal: [-0.012, 0.032, -0.142],
    torsoBladeYaw: -0.78,
    torsoForwardPitch: 0.03,
    headCheekPitch: 0.02,
    pocketSide: 0.065,
    pocketUp: -0.015,
    pocketFwd: 0.465,
    adsRaiseY: 0.02,
    adsCenterShift: 0.0,
    mainHand: {
      // Left bow hand: THUMB STRAIGHT UP (+Y_bow = -X_hand), palm pushing behind riser, 4 fingers lightly curled around front of riser!
      palmFwd: [-0.24, -0.05, 0.97],
      palmOut: [-0.97, 0.0, -0.24],
      palmFwdRatio: 0.54,
      palmThickness: 0.022
    },
    auxHand: {
      // Right draw hand at right jawline: palm inward (+X_bow toward cheek), fingers pointing forward (+Z_bow) hooking string at Middle2/3!
      palmFwd: [0.0, -0.04, 0.999],
      palmOut: [1.0, 0.0, 0.0],
      palmFwdRatio: 0.82,
      palmThickness: 0.034
    },
    mainFingers: 'bow_riser_left',
    auxFingers: 'bow_string_draw_right'
  },
  weapon_barbed_crowbar: {
    mode: 'melee_1h',
    mainGripLocal: [0.0, 0.038, 0.160],
    buttpadLocalZ: 0.0,
    buttpadLocalY: 0.0,
    auxGripLocal: [0.0, 0.0, 0.0],
    torsoBladeYaw: -0.18,
    torsoForwardPitch: 0.05,
    headCheekPitch: 0.02,
    pocketSide: -0.22,
    pocketUp: -0.26,
    pocketFwd: 0.30,
    adsRaiseY: 0.0,
    adsCenterShift: 0.0,
    mainHand: {
      palmFwd: [0.0, -0.15, 0.988],
      palmOut: [1.0, 0.0, 0.0],
      palmFwdRatio: 0.55,
      palmThickness: 0.018
    },
    auxHand: {
      palmFwd: [0, 0, 1],
      palmOut: [-1, 0, 0],
      palmFwdRatio: 0.5,
      palmThickness: 0.02
    },
    mainFingers: 'crowbar_fist_right',
    auxFingers: 'relaxed_open_left'
  }
};

interface WeaponReloadAnchor {
  /** Local palm target on upper-mid Magazine body (or shotgun bottom loading port) in weapon space (meters). */
  magBaseLocal: readonly [number, number, number];
  /** Local Bolt / Slide / charging-handle target in weapon space (meters). */
  boltLocal: readonly [number, number, number];
  /** True for detachable-magazine firearms animating `Magazine` mesh; false for tube-fed shotguns. */
  hasMag: boolean;
}

/** Exact magazine & bolt/slide local anchors measured directly from `public/assets/models/weapons/*.glb`. */
const WEAPON_RELOAD_ANCHORS: Record<string, WeaponReloadAnchor> = {
  weapon_m4a1: { magBaseLocal: [0.0, -0.030, 0.094], boltLocal: [-0.024, 0.066, 0.042], hasMag: true },
  weapon_benelli_m4: { magBaseLocal: [0.0, -0.032, 0.055], boltLocal: [-0.024, 0.025, 0.080], hasMag: false },
  weapon_mp5a3: { magBaseLocal: [0.0, -0.030, -0.118], boltLocal: [-0.022, 0.072, -0.035], hasMag: true },
  weapon_vector_45: { magBaseLocal: [0.0, -0.025, 0.039], boltLocal: [-0.022, 0.045, 0.035], hasMag: true },
  weapon_remington_700: { magBaseLocal: [0.0, -0.020, 0.048], boltLocal: [-0.029, 0.045, -0.005], hasMag: true },
  weapon_tactical_pistol: { magBaseLocal: [0.0, -0.040, -0.016], boltLocal: [0.0, 0.046, 0.060], hasMag: true },
  weapon_glock17_sup: { magBaseLocal: [0.0, -0.075, -0.016], boltLocal: [-0.014, 0.032, 0.040], hasMag: true }
};

// ============================================================================
// Module-level zero-allocation scratch objects (NEVER allocate in frame loop!)
// ============================================================================
const _rootWorldQ = new THREE.Quaternion();
const _rootInvQ = new THREE.Quaternion();
const _parentWorldQ = new THREE.Quaternion();
const _relParentQ = new THREE.Quaternion();
const _relInvQ = new THREE.Quaternion();
const _deltaQ = new THREE.Quaternion();
const _euler = new THREE.Euler(0, 0, 0, 'YXZ');
const _fingerEuler = new THREE.Euler(0, 0, 0, 'XYZ');
const _fingerQ = new THREE.Quaternion();

const _fwdW = new THREE.Vector3();
const _leftW = new THREE.Vector3();
const _rightW = new THREE.Vector3();
const _upW = new THREE.Vector3();

const _rShoulderW = new THREE.Vector3();
const _lShoulderW = new THREE.Vector3();
const _headW = new THREE.Vector3();
const _spine2W = new THREE.Vector3();
const _midShoulderW = new THREE.Vector3();

const _wpnQ = new THREE.Quaternion();
const _wpnAimQ = new THREE.Quaternion();
const _wpnOriginW = new THREE.Vector3();
const _wpnFwdW = new THREE.Vector3();
const _wpnUpW = new THREE.Vector3();
const _wpnLeftW = new THREE.Vector3();

const _gripOffsetW = new THREE.Vector3();
const _targetGripW = new THREE.Vector3();
const _palmFwdW = new THREE.Vector3();
const _palmOutW = new THREE.Vector3();
const _basisX = new THREE.Vector3();
const _basisY = new THREE.Vector3();
const _basisZ = new THREE.Vector3();
const _basisM = new THREE.Matrix4();
const _handWorldQ = new THREE.Quaternion();

const _wristTargetW = new THREE.Vector3();
const _actualWristW = new THREE.Vector3();
const _actualPalmW = new THREE.Vector3();
const _poleW = new THREE.Vector3();

const _sockParentInvM = new THREE.Matrix4();
const _sockTargetWorldM = new THREE.Matrix4();
const _sockLocalM = new THREE.Matrix4();
const _sockPos = new THREE.Vector3();
const _sockQuat = new THREE.Quaternion();
const _sockScale = new THREE.Vector3();
const _oneScale = new THREE.Vector3(1, 1, 1);

const _auxTargetW = new THREE.Vector3();
const _jawAnchorW = new THREE.Vector3();
const _nockLocalV = new THREE.Vector3();
const _bowInvM = new THREE.Matrix4();

const _vTmpA = new THREE.Vector3();
const _vTmpB = new THREE.Vector3();
const _vTmpC = new THREE.Vector3();
const _vTmpD = new THREE.Vector3();
const _vStrDir = new THREE.Vector3();
const _vStrRight = new THREE.Vector3();
const _vStrFwd = new THREE.Vector3();
const _vCamTop = new THREE.Vector3(-0.0296, 0.406, -0.150);
const _vCamBot = new THREE.Vector3(-0.0296, -0.406, -0.150);
const _vNockPos = new THREE.Vector3();
const _twForeW = new THREE.Vector3();
const _twHandW = new THREE.Vector3();
const _twAxis = new THREE.Vector3();
const _twCurHandQ = new THREE.Quaternion();
const _twDeltaQ = new THREE.Quaternion();
const _twTwistQ = new THREE.Quaternion();
const _twForeQ = new THREE.Quaternion();
const _twParentQ = new THREE.Quaternion();
const _bindEuler = new THREE.Euler(0, 0, 0, 'XYZ');

/**
 * Per-hero measured safe IK arm-reach ceilings (meters, unscaled) from
 * `docs/pose_bone_specs/00_Master_Rig_Standards_Foot_Hand_6Heroes.md`.
 */
const HERO_SAFE_ARM_REACH: Record<string, { right: number; left: number }> = {
  marcus: { right: 0.520, left: 0.540 },
  elena: { right: 0.436, left: 0.436 },
  leo: { right: 0.520, left: 0.538 },
  talia: { right: 0.465, left: 0.478 },
  jax: { right: 0.555, left: 0.575 },
  clara: { right: 0.478, left: 0.492 }
};

function resolveHeroSafeArmReach(lowerFile: string): { right: number; left: number } {
  if (lowerFile.includes('elena')) return HERO_SAFE_ARM_REACH.elena;
  if (lowerFile.includes('leo')) return HERO_SAFE_ARM_REACH.leo;
  if (lowerFile.includes('talia')) return HERO_SAFE_ARM_REACH.talia;
  if (lowerFile.includes('jax') || lowerFile.includes('eod')) return HERO_SAFE_ARM_REACH.jax;
  if (lowerFile.includes('clara')) return HERO_SAFE_ARM_REACH.clara;
  return HERO_SAFE_ARM_REACH.marcus;
}

/**
 * Zero-allocation safe arm-reach clamp preventing 180-degree elbow singularity on any hero skeleton.
 */
function clampTargetToArmReach(
  shoulderW: THREE.Vector3,
  targetW: THREE.Vector3,
  maxReach: number
): void {
  if (maxReach <= 0.05) return;
  _vTmpD.subVectors(targetW, shoulderW);
  const lenSq = _vTmpD.lengthSq();
  if (lenSq > maxReach * maxReach) {
    _vTmpD.multiplyScalar(maxReach / Math.sqrt(lenSq));
    targetW.copy(shoulderW).add(_vTmpD);
  }
}

// ============================================================================
// One-time Rig Discovery & Pre-Aim Finger Snapshot / Restore
// ============================================================================

function makeEmptyChain(): FingerChainRig {
  return {
    b1: null,
    b2: null,
    b3: null,
    bind1: new THREE.Quaternion(),
    bind2: new THREE.Quaternion(),
    bind3: new THREE.Quaternion(),
    neutral1: new THREE.Quaternion(),
    pre1: new THREE.Quaternion(),
    pre2: new THREE.Quaternion(),
    pre3: new THREE.Quaternion()
  };
}

function makeEmptyHandRig(): HandFingerRig {
  return {
    thumb: makeEmptyChain(),
    index: makeEmptyChain(),
    middle: makeEmptyChain(),
    ring: makeEmptyChain(),
    pinky: makeEmptyChain(),
    palmLenUnscaled: 0.092
  };
}

function bindFingerBone(chain: FingerChainRig, seg: 1 | 2 | 3, bone: THREE.Bone, stripZ = false): void {
  if (seg === 1 && !chain.b1) {
    chain.b1 = bone;
    chain.bind1.copy(bone.quaternion);
    if (stripZ) {
      // Remove Mixamo GLB abducted rest Z so Left -Z / Right +Z thumb opposition matches identically across all 6 heroes
      _bindEuler.setFromQuaternion(bone.quaternion, 'XYZ');
      _bindEuler.z = 0;
      chain.neutral1.setFromEuler(_bindEuler);
    } else {
      chain.neutral1.copy(bone.quaternion);
    }
    chain.pre1.copy(bone.quaternion);
  } else if (seg === 2 && !chain.b2) {
    chain.b2 = bone;
    chain.bind2.copy(bone.quaternion);
    chain.pre2.copy(bone.quaternion);
  } else if (seg === 3 && !chain.b3) {
    chain.b3 = bone;
    chain.bind3.copy(bone.quaternion);
    chain.pre3.copy(bone.quaternion);
  }
}

/**
 * Discovers all 30 articulated Mixamo finger bones (15 Left + 15 Right), caches their clean
 * T-pose bind quaternions, and measures exact unscaled arm/palm/shoulder dimensions ONCE at load time.
 */
export function buildActorWeaponRig(
  clonedModel: THREE.Object3D,
  modelFile: string,
  leftArm: THREE.Bone | null,
  leftForeArm: THREE.Bone | null,
  leftHand: THREE.Bone | null,
  rightArm: THREE.Bone | null,
  rightForeArm: THREE.Bone | null,
  rightHand: THREE.Bone | null
): ActorWeaponRig {
  const leftRig = makeEmptyHandRig();
  const rightRig = makeEmptyHandRig();

  const matchFinger = (rig: HandFingerRig, sidePrefix: 'LeftHand' | 'RightHand', name: string, bone: THREE.Bone) => {
    const idx = name.lastIndexOf(sidePrefix);
    if (idx < 0) return;
    const tail = name.slice(idx + sidePrefix.length);
    if (tail === 'Thumb1') bindFingerBone(rig.thumb, 1, bone, true);
    else if (tail === 'Thumb2') bindFingerBone(rig.thumb, 2, bone);
    else if (tail === 'Thumb3') bindFingerBone(rig.thumb, 3, bone);
    else if (tail === 'Index1') bindFingerBone(rig.index, 1, bone);
    else if (tail === 'Index2') bindFingerBone(rig.index, 2, bone);
    else if (tail === 'Index3') bindFingerBone(rig.index, 3, bone);
    else if (tail === 'Middle1') bindFingerBone(rig.middle, 1, bone);
    else if (tail === 'Middle2') bindFingerBone(rig.middle, 2, bone);
    else if (tail === 'Middle3') bindFingerBone(rig.middle, 3, bone);
    else if (tail === 'Ring1') bindFingerBone(rig.ring, 1, bone);
    else if (tail === 'Ring2') bindFingerBone(rig.ring, 2, bone);
    else if (tail === 'Ring3') bindFingerBone(rig.ring, 3, bone);
    else if (tail === 'Pinky1') bindFingerBone(rig.pinky, 1, bone);
    else if (tail === 'Pinky2') bindFingerBone(rig.pinky, 2, bone);
    else if (tail === 'Pinky3') bindFingerBone(rig.pinky, 3, bone);
  };

  clonedModel.traverse((obj) => {
    if (!(obj as THREE.Bone).isBone) return;
    const bone = obj as THREE.Bone;
    matchFinger(leftRig, 'LeftHand', bone.name, bone);
    matchFinger(rightRig, 'RightHand', bone.name, bone);
  });

  // Measure exact unscaled anatomical bone lengths in T-pose
  const prevScaleX = clonedModel.scale.x || 1;
  clonedModel.updateMatrixWorld(true);
  const invModelScale = 1 / Math.max(0.1, Math.abs(prevScaleX));

  let leftArmLenUnscaled = 0.48;
  if (leftArm && leftForeArm && leftHand) {
    _vTmpA.setFromMatrixPosition(leftArm.matrixWorld);
    _vTmpB.setFromMatrixPosition(leftForeArm.matrixWorld);
    _vTmpC.setFromMatrixPosition(leftHand.matrixWorld);
    const l = (_vTmpA.distanceTo(_vTmpB) + _vTmpB.distanceTo(_vTmpC)) * invModelScale;
    if (l > 0.25 && l < 0.85) leftArmLenUnscaled = l;
  }

  let rightArmLenUnscaled = 0.48;
  if (rightArm && rightForeArm && rightHand) {
    _vTmpA.setFromMatrixPosition(rightArm.matrixWorld);
    _vTmpB.setFromMatrixPosition(rightForeArm.matrixWorld);
    _vTmpC.setFromMatrixPosition(rightHand.matrixWorld);
    const l = (_vTmpA.distanceTo(_vTmpB) + _vTmpB.distanceTo(_vTmpC)) * invModelScale;
    if (l > 0.25 && l < 0.85) rightArmLenUnscaled = l;
  }

  if (leftHand && leftRig.middle.b1) {
    _vTmpA.setFromMatrixPosition(leftHand.matrixWorld);
    _vTmpB.setFromMatrixPosition(leftRig.middle.b1.matrixWorld);
    const p = _vTmpA.distanceTo(_vTmpB) * invModelScale;
    if (p > 0.04 && p < 0.16) leftRig.palmLenUnscaled = p;
  }
  if (rightHand && rightRig.middle.b1) {
    _vTmpA.setFromMatrixPosition(rightHand.matrixWorld);
    _vTmpB.setFromMatrixPosition(rightRig.middle.b1.matrixWorld);
    const p = _vTmpA.distanceTo(_vTmpB) * invModelScale;
    if (p > 0.04 && p < 0.16) rightRig.palmLenUnscaled = p;
  }

  let shoulderHalfWidthUnscaled = 0.18;
  if (leftArm && rightArm) {
    _vTmpA.setFromMatrixPosition(leftArm.matrixWorld);
    _vTmpB.setFromMatrixPosition(rightArm.matrixWorld);
    const hw = _vTmpA.distanceTo(_vTmpB) * 0.5 * invModelScale;
    if (hw > 0.1 && hw < 0.32) shoulderHalfWidthUnscaled = hw;
  }

  const lowerFile = modelFile.toLowerCase();
  const isBulkyArmor = lowerFile.includes('jax') || lowerFile.includes('eod');
  const heroSafe = resolveHeroSafeArmReach(lowerFile);
  const safeLeftArmReachUnscaled = Math.min(leftArmLenUnscaled * 0.945, heroSafe.left);
  const safeRightArmReachUnscaled = Math.min(rightArmLenUnscaled * 0.945, heroSafe.right);

  return {
    leftHand: leftRig,
    rightHand: rightRig,
    leftArmLenUnscaled,
    rightArmLenUnscaled,
    safeLeftArmReachUnscaled,
    safeRightArmReachUnscaled,
    shoulderHalfWidthUnscaled,
    isBulkyArmor
  };
}

function snapshotChain(c: FingerChainRig): void {
  if (c.b1) c.pre1.copy(c.b1.quaternion);
  if (c.b2) c.pre2.copy(c.b2.quaternion);
  if (c.b3) c.pre3.copy(c.b3.quaternion);
}

function restoreChain(c: FingerChainRig): void {
  if (c.b1) c.b1.quaternion.copy(c.pre1);
  if (c.b2) c.b2.quaternion.copy(c.pre2);
  if (c.b3) c.b3.quaternion.copy(c.pre3);
}

export function snapshotPreAimFingers(rig: ActorWeaponRig | undefined): void {
  if (!rig) return;
  snapshotChain(rig.leftHand.thumb);
  snapshotChain(rig.leftHand.index);
  snapshotChain(rig.leftHand.middle);
  snapshotChain(rig.leftHand.ring);
  snapshotChain(rig.leftHand.pinky);
  snapshotChain(rig.rightHand.thumb);
  snapshotChain(rig.rightHand.index);
  snapshotChain(rig.rightHand.middle);
  snapshotChain(rig.rightHand.ring);
  snapshotChain(rig.rightHand.pinky);
}

export function restorePreAimFingers(rig: ActorWeaponRig | undefined): void {
  if (!rig) return;
  restoreChain(rig.leftHand.thumb);
  restoreChain(rig.leftHand.index);
  restoreChain(rig.leftHand.middle);
  restoreChain(rig.leftHand.ring);
  restoreChain(rig.leftHand.pinky);
  restoreChain(rig.rightHand.thumb);
  restoreChain(rig.rightHand.index);
  restoreChain(rig.rightHand.middle);
  restoreChain(rig.rightHand.ring);
  restoreChain(rig.rightHand.pinky);
}

// ============================================================================
// Low-Level Zero-Alloc Kinematic Helpers
// ============================================================================

function applyActorDeltaRot(
  root: THREE.Object3D,
  bone: THREE.Bone | null,
  rx: number,
  ry: number,
  rz: number
): void {
  if (!bone || !bone.parent) return;
  if (Math.abs(rx) < 1e-4 && Math.abs(ry) < 1e-4 && Math.abs(rz) < 1e-4) return;
  _euler.set(rx, ry, rz, 'YXZ');
  _deltaQ.setFromEuler(_euler);
  root.updateWorldMatrix(false, false);
  bone.parent.updateWorldMatrix(true, false);
  root.getWorldQuaternion(_rootWorldQ);
  bone.parent.getWorldQuaternion(_parentWorldQ);
  _relParentQ.copy(_rootWorldQ).invert().multiply(_parentWorldQ);
  _relInvQ.copy(_relParentQ).invert();
  bone.quaternion.premultiply(_relParentQ).premultiply(_deltaQ).premultiply(_relInvQ);
}

/**
 * Sets a hand bone's exact world orientation from desired palm-forward (+Y_hand) and palm-out (+Z_hand)
 * unit vectors in world space! Mathematically enforces X = Y × Z so RightHand Thumb (+X) and LeftHand
 * Thumb (-X) are GUARANTEED anatomically right-side-up on every single Mixamo skeleton!
 */
function setHandWorldBasis(
  handBone: THREE.Bone,
  palmFwdW: THREE.Vector3,
  palmOutW: THREE.Vector3,
  weight = 1.0
): void {
  if (!handBone.parent || weight <= 0.001) return;
  _basisY.copy(palmFwdW).normalize();
  const proj = palmOutW.dot(_basisY);
  _basisZ.copy(palmOutW).addScaledVector(_basisY, -proj);
  if (_basisZ.lengthSq() < 1e-6) return;
  _basisZ.normalize();
  _basisX.crossVectors(_basisY, _basisZ).normalize();

  _basisM.makeBasis(_basisX, _basisY, _basisZ);
  _handWorldQ.setFromRotationMatrix(_basisM);

  handBone.parent.updateWorldMatrix(true, false);
  handBone.parent.getWorldQuaternion(_parentWorldQ);
  _relInvQ.copy(_parentWorldQ).invert().multiply(_handWorldQ);

  if (weight >= 0.999) {
    handBone.quaternion.copy(_relInvQ);
  } else {
    handBone.quaternion.slerp(_relInvQ, weight);
  }
  handBone.updateMatrixWorld(false);
}

/**
 * Splits axial forearm pronation/supination twist 50% onto `foreArmBone` and 50% onto `handBone`
 * around the live `foreArm -> hand` axis (0.000 mm wrist position drift, zero heap allocations).
 */
function applyForearmTwistSplitAndHandBasis(
  foreArmBone: THREE.Bone | null,
  handBone: THREE.Bone,
  palmFwdW: THREE.Vector3,
  palmOutW: THREE.Vector3,
  weight = 1.0,
  maxForeTwistRad = 0.90
): void {
  if (!handBone.parent || weight <= 0.001) return;
  if (!foreArmBone || !foreArmBone.parent) {
    setHandWorldBasis(handBone, palmFwdW, palmOutW, weight);
    return;
  }

  _basisY.copy(palmFwdW).normalize();
  const projOut = palmOutW.dot(_basisY);
  _basisZ.copy(palmOutW).addScaledVector(_basisY, -projOut);
  if (_basisZ.lengthSq() < 1e-6) return;
  _basisZ.normalize();
  _basisX.crossVectors(_basisY, _basisZ).normalize();
  _basisM.makeBasis(_basisX, _basisY, _basisZ);
  _handWorldQ.setFromRotationMatrix(_basisM);

  foreArmBone.parent.updateWorldMatrix(true, false);
  foreArmBone.updateMatrixWorld(true);
  _twForeW.setFromMatrixPosition(foreArmBone.matrixWorld);
  _twHandW.setFromMatrixPosition(handBone.matrixWorld);
  _twAxis.subVectors(_twHandW, _twForeW);
  if (_twAxis.lengthSq() > 1e-6) {
    _twAxis.normalize();
    handBone.getWorldQuaternion(_twCurHandQ);
    _twDeltaQ.copy(_handWorldQ).multiply(_twCurHandQ.invert());
    if (_twDeltaQ.w < 0) {
      _twDeltaQ.set(-_twDeltaQ.x, -_twDeltaQ.y, -_twDeltaQ.z, -_twDeltaQ.w);
    }
    const twistProj = _twDeltaQ.x * _twAxis.x + _twDeltaQ.y * _twAxis.y + _twDeltaQ.z * _twAxis.z;
    const rawTwist = 2 * Math.atan2(twistProj, _twDeltaQ.w);
    const halfTwist = THREE.MathUtils.clamp(rawTwist * 0.5 * weight, -maxForeTwistRad, maxForeTwistRad);
    if (Math.abs(halfTwist) > 1e-4) {
      _twTwistQ.setFromAxisAngle(_twAxis, halfTwist);
      foreArmBone.getWorldQuaternion(_twForeQ);
      foreArmBone.parent.getWorldQuaternion(_twParentQ);
      _twForeQ.premultiply(_twTwistQ);
      foreArmBone.quaternion.copy(_twParentQ.invert().multiply(_twForeQ));
      foreArmBone.updateMatrixWorld(false);
    }
  }

  setHandWorldBasis(handBone, palmFwdW, palmOutW, weight);
}

/**
 * Places `weaponSocket` (parented to main hand bone) at an exact world-space origin & orientation
 * at 1:1 world-meter scale regardless of actor modelScale or hand rotation!
 */
function lockWeaponSocketWorld(
  weaponSocket: THREE.Group,
  worldOrigin: THREE.Vector3,
  worldQuat: THREE.Quaternion
): void {
  if (!weaponSocket.parent) return;
  weaponSocket.parent.updateWorldMatrix(true, false);
  _sockTargetWorldM.compose(worldOrigin, worldQuat, _oneScale);
  _sockParentInvM.copy(weaponSocket.parent.matrixWorld).invert();
  _sockLocalM.multiplyMatrices(_sockParentInvM, _sockTargetWorldM);
  _sockLocalM.decompose(_sockPos, _sockQuat, _sockScale);
  weaponSocket.position.copy(_sockPos);
  weaponSocket.quaternion.copy(_sockQuat);
  weaponSocket.scale.copy(_sockScale);
  weaponSocket.updateMatrixWorld(true);
}

function applyChainCurl(
  chain: FingerChainRig,
  deg1: number,
  deg2: number,
  deg3: number,
  weight: number
): void {
  if (chain.b1) {
    _fingerEuler.set(deg1 * DEG2RAD, 0, 0, 'XYZ');
    _fingerQ.setFromEuler(_fingerEuler);
    _deltaQ.copy(chain.bind1).multiply(_fingerQ);
    if (weight >= 0.999) chain.b1.quaternion.copy(_deltaQ);
    else chain.b1.quaternion.slerp(_deltaQ, weight);
  }
  if (chain.b2) {
    _fingerEuler.set(deg2 * DEG2RAD, 0, 0, 'XYZ');
    _fingerQ.setFromEuler(_fingerEuler);
    _deltaQ.copy(chain.bind2).multiply(_fingerQ);
    if (weight >= 0.999) chain.b2.quaternion.copy(_deltaQ);
    else chain.b2.quaternion.slerp(_deltaQ, weight);
  }
  if (chain.b3) {
    _fingerEuler.set(deg3 * DEG2RAD, 0, 0, 'XYZ');
    _fingerQ.setFromEuler(_fingerEuler);
    _deltaQ.copy(chain.bind3).multiply(_fingerQ);
    if (weight >= 0.999) chain.b3.quaternion.copy(_deltaQ);
    else chain.b3.quaternion.slerp(_deltaQ, weight);
  }
}

function applyThumbPose(
  chain: FingerChainRig,
  t1: readonly [number, number, number],
  t2X: number,
  t3X: number,
  weight: number
): void {
  if (chain.b1) {
    _fingerEuler.set(t1[0] * DEG2RAD, t1[1] * DEG2RAD, t1[2] * DEG2RAD, 'XYZ');
    _fingerQ.setFromEuler(_fingerEuler);
    _deltaQ.copy(chain.neutral1).multiply(_fingerQ);
    if (weight >= 0.999) chain.b1.quaternion.copy(_deltaQ);
    else chain.b1.quaternion.slerp(_deltaQ, weight);
  }
  if (chain.b2) {
    _fingerEuler.set(t2X * DEG2RAD, 0, 0, 'XYZ');
    _fingerQ.setFromEuler(_fingerEuler);
    _deltaQ.copy(chain.bind2).multiply(_fingerQ);
    if (weight >= 0.999) chain.b2.quaternion.copy(_deltaQ);
    else chain.b2.quaternion.slerp(_deltaQ, weight);
  }
  if (chain.b3) {
    _fingerEuler.set(t3X * DEG2RAD, 0, 0, 'XYZ');
    _fingerQ.setFromEuler(_fingerEuler);
    _deltaQ.copy(chain.bind3).multiply(_fingerQ);
    if (weight >= 0.999) chain.b3.quaternion.copy(_deltaQ);
    else chain.b3.quaternion.slerp(_deltaQ, weight);
  }
}

function applyHandFingerPreset(
  handRig: HandFingerRig,
  presetId: FingerPresetId,
  weight = 1.0
): void {
  if (weight <= 0.001) return;
  const p = FINGER_PRESETS[presetId];
  applyChainCurl(handRig.index, p.index[0], p.index[1], p.index[2], weight);
  applyChainCurl(handRig.middle, p.middle[0], p.middle[1], p.middle[2], weight);
  applyChainCurl(handRig.ring, p.ring[0], p.ring[1], p.ring[2], weight);
  applyChainCurl(handRig.pinky, p.pinky[0], p.pinky[1], p.pinky[2], weight);
  applyThumbPose(handRig.thumb, p.thumb1, p.thumb2X, p.thumb3X, weight);
}

/**
 * Straightens right Index1-3 cleanly along receiver/frame outside the trigger guard (trigger discipline).
 * Zero allocations.
 */
export function applyTriggerDisciplineIndex(rig: ActorWeaponRig | undefined, weight = 1.0): void {
  if (!rig || weight <= 0.001) return;
  applyChainCurl(rig.rightHand.index, 6, 8, 4, weight);
}

function applyBlendedHandFingerPresets(
  handRig: HandFingerRig,
  presetA: FingerPresetId,
  presetB: FingerPresetId,
  t: number
): void {
  const a = FINGER_PRESETS[presetA];
  const b = FINGER_PRESETS[presetB];
  const lerp = THREE.MathUtils.lerp;
  applyChainCurl(
    handRig.index,
    lerp(a.index[0], b.index[0], t),
    lerp(a.index[1], b.index[1], t),
    lerp(a.index[2], b.index[2], t),
    1.0
  );
  applyChainCurl(
    handRig.middle,
    lerp(a.middle[0], b.middle[0], t),
    lerp(a.middle[1], b.middle[1], t),
    lerp(a.middle[2], b.middle[2], t),
    1.0
  );
  applyChainCurl(
    handRig.ring,
    lerp(a.ring[0], b.ring[0], t),
    lerp(a.ring[1], b.ring[1], t),
    lerp(a.ring[2], b.ring[2], t),
    1.0
  );
  applyChainCurl(
    handRig.pinky,
    lerp(a.pinky[0], b.pinky[0], t),
    lerp(a.pinky[1], b.pinky[1], t),
    lerp(a.pinky[2], b.pinky[2], t),
    1.0
  );
  // Zero-alloc inline thumb blend using abduction-stripped neutral1 basis
  if (handRig.thumb.b1) {
    _fingerEuler.set(
      lerp(a.thumb1[0], b.thumb1[0], t) * DEG2RAD,
      lerp(a.thumb1[1], b.thumb1[1], t) * DEG2RAD,
      lerp(a.thumb1[2], b.thumb1[2], t) * DEG2RAD,
      'XYZ'
    );
    _fingerQ.setFromEuler(_fingerEuler);
    handRig.thumb.b1.quaternion.copy(handRig.thumb.neutral1).multiply(_fingerQ);
  }
  if (handRig.thumb.b2) {
    _fingerEuler.set(lerp(a.thumb2X, b.thumb2X, t) * DEG2RAD, 0, 0, 'XYZ');
    _fingerQ.setFromEuler(_fingerEuler);
    handRig.thumb.b2.quaternion.copy(handRig.thumb.bind2).multiply(_fingerQ);
  }
  if (handRig.thumb.b3) {
    _fingerEuler.set(lerp(a.thumb3X, b.thumb3X, t) * DEG2RAD, 0, 0, 'XYZ');
    _fingerQ.setFromEuler(_fingerEuler);
    handRig.thumb.b3.quaternion.copy(handRig.thumb.bind3).multiply(_fingerQ);
  }
}

/**
 * Updates the Compound Bow's live 2-segment V-shaped bowstring ribbon + sliding carbon arrow
 * in-place with ZERO heap allocations so the bowstring visibly pulls straight into Leo's right jawline hook!
 */
export function updateDynamicCompoundBowMesh(
  bowObj: THREE.Object3D,
  nockX: number,
  nockY: number,
  nockZ: number,
  showArrow = true
): void {
  const arrow = bowObj.getObjectByName('bowArrow');
  if (arrow) {
    arrow.visible = showArrow;
    // Arrow geometry has nock at z = 0, broadhead tip at z = +0.74
    arrow.position.set(nockX, nockY, nockZ);
  }
  const nockMarker = bowObj.getObjectByName('bowNock');
  if (nockMarker) {
    nockMarker.visible = showArrow;
    nockMarker.position.set(nockX, nockY, nockZ);
  }

  const strMesh = bowObj.getObjectByName('bowStringMesh') as THREE.Mesh | undefined;
  if (!strMesh || !strMesh.geometry) return;
  const posAttr = strMesh.geometry.getAttribute('position') as THREE.BufferAttribute | undefined;
  if (!posAttr || posAttr.count < 48) return;

  _vNockPos.set(nockX, nockY, nockZ);
  const r = 0.0026;
  // Write 2 watertight 4-sided 3D square-tube segments: Upper Cam -> Nock -> Lower Cam (24 verts each = 48 verts)
  writeStringSegment(posAttr, 0, _vCamTop, _vNockPos, r);
  writeStringSegment(posAttr, 24, _vNockPos, _vCamBot, r);
  posAttr.needsUpdate = true;
}

const _p0A = new THREE.Vector3();
const _p0B = new THREE.Vector3();
const _p0C = new THREE.Vector3();
const _p0D = new THREE.Vector3();
const _p1A = new THREE.Vector3();
const _p1B = new THREE.Vector3();
const _p1C = new THREE.Vector3();
const _p1D = new THREE.Vector3();

function writeStringSegment(
  posAttr: THREE.BufferAttribute,
  vertOffset: number,
  p0: THREE.Vector3,
  p1: THREE.Vector3,
  radius: number
): void {
  _vStrDir.subVectors(p1, p0);
  if (_vStrDir.lengthSq() < 1e-8) return;
  _vStrDir.normalize();
  _vStrRight.set(1, 0, 0);
  _vStrFwd.crossVectors(_vStrDir, _vStrRight);
  if (_vStrFwd.lengthSq() < 1e-5) {
    _vStrRight.set(0, 0, 1);
    _vStrFwd.crossVectors(_vStrDir, _vStrRight);
  }
  _vStrFwd.normalize();
  _vStrRight.crossVectors(_vStrFwd, _vStrDir).normalize();

  // 4 corners around p0 and p1 in CCW order looking along _vStrDir (outward FrontSide winding!)
  _p0A.copy(p0).addScaledVector(_vStrRight, radius).addScaledVector(_vStrFwd, radius);
  _p0B.copy(p0).addScaledVector(_vStrRight, -radius).addScaledVector(_vStrFwd, radius);
  _p0C.copy(p0).addScaledVector(_vStrRight, -radius).addScaledVector(_vStrFwd, -radius);
  _p0D.copy(p0).addScaledVector(_vStrRight, radius).addScaledVector(_vStrFwd, -radius);

  _p1A.copy(p1).addScaledVector(_vStrRight, radius).addScaledVector(_vStrFwd, radius);
  _p1B.copy(p1).addScaledVector(_vStrRight, -radius).addScaledVector(_vStrFwd, radius);
  _p1C.copy(p1).addScaledVector(_vStrRight, -radius).addScaledVector(_vStrFwd, -radius);
  _p1D.copy(p1).addScaledVector(_vStrRight, radius).addScaledVector(_vStrFwd, -radius);

  // 4 outward-facing side quads (8 triangles = 24 vertices)
  setTri(posAttr, vertOffset + 0, _p0A, _p1A, _p1B);
  setTri(posAttr, vertOffset + 3, _p0A, _p1B, _p0B);
  setTri(posAttr, vertOffset + 6, _p0B, _p1B, _p1C);
  setTri(posAttr, vertOffset + 9, _p0B, _p1C, _p0C);
  setTri(posAttr, vertOffset + 12, _p0C, _p1C, _p1D);
  setTri(posAttr, vertOffset + 15, _p0C, _p1D, _p0D);
  setTri(posAttr, vertOffset + 18, _p0D, _p1D, _p1A);
  setTri(posAttr, vertOffset + 21, _p0D, _p1A, _p0A);
}

function setTri(
  attr: THREE.BufferAttribute,
  idx: number,
  p0: THREE.Vector3,
  p1: THREE.Vector3,
  p2: THREE.Vector3
): void {
  attr.setXYZ(idx, p0.x, p0.y, p0.z);
  attr.setXYZ(idx + 1, p1.x, p1.y, p1.z);
  attr.setXYZ(idx + 2, p2.x, p2.y, p2.z);
}

// ============================================================================
// Master Full-Chain Weapon Pose, Hand Orientation & 30-Bone Finger Solver
// ============================================================================

function measureBoneActorYaw(rootInvQ: THREE.Quaternion, bone: THREE.Bone | null): number {
  if (!bone) return 0;
  bone.updateWorldMatrix(true, false);
  bone.getWorldQuaternion(_parentWorldQ);
  // Mixamo Spine/Head local +Z is anatomical forward! Project into actor space:
  _vTmpA.set(0, 0, 1).applyQuaternion(_parentWorldQ).applyQuaternion(rootInvQ);
  const lenXZ = Math.hypot(_vTmpA.x, _vTmpA.z);
  if (lenXZ < 0.15) return 0;
  // Positive Y rotation in Three.js sends (0,0,1) -> (+sin(yaw), 0, +cos(yaw)), so atan2(x, z) is exact signed actor yaw!
  return Math.atan2(_vTmpA.x, _vTmpA.z);
}

/**
 * Closed-loop Head-to-Pelvis upper-body yaw alignment:
 * Converges Spine2 to exact `targetChestYaw` (eliminating double-twist over baked ADS/Idle clips!)
 * and converges Head through Neck+Head to exact `targetHeadYaw` (0.0° straight downrange through sights!).
 */
function alignSpineAndHeadYaw(
  actor: RiggedActorInstance,
  targetChestYaw: number,
  targetHeadYaw: number,
  leanPitch: number,
  headCheekPitch: number
): void {
  actor.root.updateMatrixWorld(true);
  actor.root.getWorldQuaternion(_rootWorldQ);
  _rootInvQ.copy(_rootWorldQ).invert();

  const curChestYaw = measureBoneActorYaw(_rootInvQ, actor.spine2Bone ?? actor.spineBone);
  const chestDelta = THREE.MathUtils.clamp(targetChestYaw - curChestYaw, -1.25, 1.25);

  applyActorDeltaRot(actor.root, actor.spineRootBone, leanPitch * 0.30, chestDelta * 0.28, 0);
  applyActorDeltaRot(actor.root, actor.spineBone, leanPitch * 0.35, chestDelta * 0.32, 0);
  applyActorDeltaRot(actor.root, actor.spine2Bone, leanPitch * 0.35, chestDelta * 0.40, 0);

  // Re-measure live Head yaw AFTER spine rotation and close 100% of remaining error across Neck + Head!
  actor.root.updateMatrixWorld(true);
  const curHeadYaw = measureBoneActorYaw(_rootInvQ, actor.headBone ?? actor.neckBone);
  const headDelta = THREE.MathUtils.clamp(targetHeadYaw - curHeadYaw, -1.35, 1.35);

  applyActorDeltaRot(actor.root, actor.neckBone, -leanPitch * 0.30, headDelta * 0.46, 0);
  applyActorDeltaRot(actor.root, actor.headBone, -leanPitch * 0.50 + headCheekPitch, headDelta * 0.54, 0);
}

/**
 * Solves the COMPLETE Head -> Neck -> Spine2/1/Spine -> Clavicles -> UpperArms -> ForeArms ->
 * Main Hand -> Weapon Socket -> Auxiliary Hand -> ALL 30 Articulated Finger Bones chain in zero allocations!
 *
 * Guarantees across ALL 6 playable heroes (Marcus 1.85m, Elena 1.74m, Leo 1.82m, Talia 1.68m, Jax 1.88m,
 * Clara 1.70m) & all Purge Troopers:
 *  - Dead-horizontal 0° firearm barrels matching camera `aimPitch` (zero +25° sky-aim!)
 *  - 0.00 mm main-hand palm-to-pistol-grip / bow-riser contact lock
 *  - 0.00 mm auxiliary-hand palm-to-foregrip / under-forend / pistol-wrap / pulled-bowstring contact lock
 *  - Anatomical elbow bends & pole planes (zero straight locked arms, zero elbow behind Leo's head)
 *  - 30 articulated finger bones matching our 6 Nano Banana reference sheets (zero flat splayed jazz hands!)
 */
export function solveFullWeaponPoseAndGrips(
  actor: RiggedActorInstance,
  activeWeaponObj: THREE.Object3D,
  safePitch: number,
  wKickZ: number,
  wKickPitch: number,
  offHandWeight: number,
  loco?: TacticalLocomotionPose
): boolean {
  const rig = actor.weaponRig;
  const spec = WEAPON_GRIP_SPECS[activeWeaponObj.name];
  if (!rig || !spec || !actor.weaponSocket || !actor.rightHandBone || !actor.leftHandBone) {
    return false;
  }

  const scale = Math.max(0.4, actor.baseScale || 1.0);
  const leftPalmLen = rig.leftHand.palmLenUnscaled * scale;
  const rightPalmLen = rig.rightHand.palmLenUnscaled * scale;
  const leftArmLen = rig.leftArmLenUnscaled * scale;
  const safeLeftArmReach = rig.safeLeftArmReachUnscaled * scale;
  const safeRightArmReach = rig.safeRightArmReachUnscaled * scale;

  const isAiming = Boolean(loco?.isAiming);
  const sprintBlend = loco?.sprintLeanBlend ? THREE.MathUtils.clamp(loco.sprintLeanBlend, 0, 1) : 0;
  const holsterBlend = loco?.holsterBlend ? THREE.MathUtils.clamp(loco.holsterBlend, 0, 1) : 0;
  const grenadeThrow = loco?.grenadeThrowProgress ? THREE.MathUtils.clamp(loco.grenadeThrowProgress, 0, 1) : 0;
  const readyFactor = isAiming ? 1.0 : Math.max(0, 1.0 - sprintBlend * 0.85);
  const adsFactor = isAiming ? 1.0 : 0.0;
  const sprintCarry = isAiming ? 0.0 : sprintBlend;
  const extraYaw = THREE.MathUtils.clamp((loco?.turnInPlaceYaw ?? 0) + (loco?.hitFlinchYaw ?? 0), -0.65, 0.65);
  const extraPitch = THREE.MathUtils.clamp(loco?.hitFlinchPitch ?? 0, -0.35, 0.35);

  // --------------------------------------------------------------------------
  // 0. HOLSTERED / BACK-SLING SOCKET MANAGEMENT (`Spine2` Back-Sling vs Hand Bone)
  // --------------------------------------------------------------------------
  const handParentBone = spec.mode === 'bow_2h' ? actor.leftHandBone : actor.rightHandBone;
  if (holsterBlend >= 0.48 && actor.spine2Bone) {
    const invS = 1 / Math.max(0.1, scale);
    // Mount weapon cleanly slung diagonally across operator's upper back (1:1 world meters!)
    if (actor.weaponSocket.parent !== actor.spine2Bone) {
      actor.spine2Bone.add(actor.weaponSocket);
    }
    const isBowWpn = spec.mode === 'bow_2h';
    const isPistolWpn = spec.mode === 'pistol_2h';
    actor.weaponSocket.scale.set(invS, invS, invS);
    if (isPistolWpn) {
      // Sidearm tucked neatly into right-hip/lower-back tactical holster
      actor.weaponSocket.position.set(-0.14 * invS, -0.22 * invS, -0.06 * invS);
      actor.weaponSocket.rotation.set(1.42, 0.12, 0.18, 'XYZ');
    } else if (isBowWpn) {
      // Compound bow slung diagonally across upper back
      actor.weaponSocket.position.set(0.02 * invS, 0.08 * invS, -0.18 * invS);
      actor.weaponSocket.rotation.set(0.08, Math.PI * 0.5, 0.62, 'XYZ');
    } else {
      // Rifle / shotgun / SMG / crowbar slung steeply along back plate carrier diagonal
      actor.weaponSocket.position.set(-0.04 * invS, 0.01 * invS, -0.205 * invS);
      actor.weaponSocket.rotation.set(-1.64, -0.24, 0.44, 'XYZ');
    }
    // If not throwing a grenade, run free with relaxed athletic runner arms & fingers (ZERO invisible-grip chest clip!)
    if (grenadeThrow <= 0.01) {
      if (isBowWpn) {
        updateDynamicCompoundBowMesh(activeWeaponObj, -0.012, 0.032, -0.142, false);
      }
      const stowArmW = THREE.MathUtils.smoothstep(holsterBlend, 0.48, 0.80);
      if (
        stowArmW > 0.01 &&
        actor.leftArmBone &&
        actor.leftForeArmBone &&
        actor.rightArmBone &&
        actor.rightForeArmBone
      ) {
        actor.root.updateMatrixWorld(true);
        actor.root.getWorldQuaternion(_rootWorldQ);
        _leftW.set(1, 0, 0).applyQuaternion(_rootWorldQ).normalize();
        _rightW.copy(_leftW).negate();
        _upW.set(0, 1, 0).applyQuaternion(_rootWorldQ).normalize();
        _fwdW.set(0, 0, 1).applyQuaternion(_rootWorldQ).normalize();
        _rShoulderW.setFromMatrixPosition(actor.rightArmBone.matrixWorld);
        _lShoulderW.setFromMatrixPosition(actor.leftArmBone.matrixWorld);

        const abductor = rig.isBulkyArmor ? 0.28 : 0.23;
        const locoPhase = actor.layeredAnim?.normalizedLocoPhase ?? 0;
        const s = Math.sin(locoPhase * Math.PI * 2);
        const rSwing = -s;
        const lSwing = s;

        // Right arm: relaxed hang outside vest/plate-carrier -> counter-phase sprint pump
        const rRestX = abductor;
        const rRestY = -0.96;
        const rRestZ = 0.14;
        const rRunX = abductor + 0.05;
        const rRunY = -0.56 + 0.22 * Math.max(0, rSwing) + 0.08 * Math.max(0, -rSwing);
        const rRunZ = 0.24 + 0.48 * rSwing;
        const rReach = safeRightArmReach * THREE.MathUtils.lerp(0.92, THREE.MathUtils.lerp(0.76, 0.66, Math.max(0, rSwing)), sprintBlend);
        _vTmpA
          .set(0, 0, 0)
          .addScaledVector(_rightW, THREE.MathUtils.lerp(rRestX, rRunX, sprintBlend))
          .addScaledVector(_upW, THREE.MathUtils.lerp(rRestY, rRunY, sprintBlend))
          .addScaledVector(_fwdW, THREE.MathUtils.lerp(rRestZ, rRunZ, sprintBlend))
          .normalize();
        _wristTargetW.copy(_rShoulderW).addScaledVector(_vTmpA, rReach);
        _poleW
          .copy(_rShoulderW)
          .addScaledVector(_rightW, 0.36)
          .addScaledVector(_upW, -0.45)
          .addScaledVector(_fwdW, -0.35);
        solveTwoBoneIK(actor.rightArmBone, actor.rightForeArmBone, actor.rightHandBone, _wristTargetW, _poleW, stowArmW, -0.32, 0);
        _palmFwdW
          .copy(_upW)
          .multiplyScalar(THREE.MathUtils.lerp(-0.92, -0.32 + 0.26 * rSwing, sprintBlend))
          .addScaledVector(_fwdW, THREE.MathUtils.lerp(0.38, 0.88, sprintBlend))
          .normalize();
        setHandWorldBasis(actor.rightHandBone, _palmFwdW, _leftW, stowArmW);

        // Left arm: relaxed hang outside vest/plate-carrier -> counter-phase sprint pump
        const lRestX = abductor;
        const lRestY = -0.96;
        const lRestZ = 0.14;
        const lRunX = abductor + 0.05;
        const lRunY = -0.56 + 0.22 * Math.max(0, lSwing) + 0.08 * Math.max(0, -lSwing);
        const lRunZ = 0.24 + 0.48 * lSwing;
        const lReach = safeLeftArmReach * THREE.MathUtils.lerp(0.92, THREE.MathUtils.lerp(0.76, 0.66, Math.max(0, lSwing)), sprintBlend);
        _vTmpA
          .set(0, 0, 0)
          .addScaledVector(_leftW, THREE.MathUtils.lerp(lRestX, lRunX, sprintBlend))
          .addScaledVector(_upW, THREE.MathUtils.lerp(lRestY, lRunY, sprintBlend))
          .addScaledVector(_fwdW, THREE.MathUtils.lerp(lRestZ, lRunZ, sprintBlend))
          .normalize();
        _wristTargetW.copy(_lShoulderW).addScaledVector(_vTmpA, lReach);
        _poleW
          .copy(_lShoulderW)
          .addScaledVector(_leftW, 0.36)
          .addScaledVector(_upW, -0.45)
          .addScaledVector(_fwdW, -0.35);
        solveTwoBoneIK(actor.leftArmBone, actor.leftForeArmBone, actor.leftHandBone, _wristTargetW, _poleW, stowArmW, 0.32, 0);
        _palmFwdW
          .copy(_upW)
          .multiplyScalar(THREE.MathUtils.lerp(-0.92, -0.32 + 0.26 * lSwing, sprintBlend))
          .addScaledVector(_fwdW, THREE.MathUtils.lerp(0.38, 0.88, sprintBlend))
          .normalize();
        setHandWorldBasis(actor.leftHandBone, _palmFwdW, _rightW, stowArmW);
      }
      applyHandFingerPreset(rig.rightHand, 'relaxed_open_right', holsterBlend);
      applyHandFingerPreset(rig.leftHand, 'relaxed_open_left', holsterBlend);
      return true;
    }
  } else if (actor.spine2Bone && actor.weaponSocket.parent === actor.spine2Bone) {
    // Immediately recover weapon socket from back-sling back onto hand bone when drawing below 0.48
    handParentBone.add(actor.weaponSocket);
    actor.weaponSocket.position.set(0, 0, 0);
    actor.weaponSocket.rotation.set(0, 0, 0);
    actor.weaponSocket.scale.set(1, 1, 1);
  }

  // --------------------------------------------------------------------------
  // 0b. OVERHAND GRENADE THROW POSE (Frag / Tactical Smoke — works armed OR holstered!)
  // --------------------------------------------------------------------------
  if (grenadeThrow > 0.01 && actor.rightArmBone && actor.rightForeArmBone) {
    // C1-smooth Windup (0..0.40) -> Whip forward release (0.40..0.78) -> Follow-through (0.78..1.0)
    let pitchArm = 0;
    let yawArm = 0;
    let elbowFlex = 0;
    let leftBalance = 0;
    if (grenadeThrow < 0.40) {
      const u = grenadeThrow / 0.40;
      const k = u * u * (3 - 2 * u);
      pitchArm = -1.65 * k;
      yawArm = -0.52 * k;
      elbowFlex = -1.35 * k;
      leftBalance = k;
    } else if (grenadeThrow < 0.78) {
      const u = (grenadeThrow - 0.40) / 0.38;
      const k = u * u * (3 - 2 * u);
      pitchArm = THREE.MathUtils.lerp(-1.65, 0.65, k);
      yawArm = THREE.MathUtils.lerp(-0.52, 0.28, k);
      elbowFlex = THREE.MathUtils.lerp(-1.35, -0.22, k);
      leftBalance = 1 - k * 0.5;
    } else {
      const u = (grenadeThrow - 0.78) / 0.22;
      const k = u * u * (3 - 2 * u);
      pitchArm = THREE.MathUtils.lerp(0.65, 0, k);
      yawArm = THREE.MathUtils.lerp(0.28, 0, k);
      elbowFlex = THREE.MathUtils.lerp(-0.22, 0, k);
      leftBalance = 0.5 * (1 - k);
    }
    applyActorDeltaRot(actor.root, actor.spine2Bone, 0.14 * Math.sin(grenadeThrow * Math.PI), -yawArm * 0.45, 0);
    applyActorDeltaRot(actor.root, actor.rightArmBone, pitchArm, yawArm, 0.22);
    applyActorDeltaRot(actor.root, actor.rightForeArmBone, elbowFlex, 0, 0);
    if (actor.leftArmBone && leftBalance > 0.01) {
      applyActorDeltaRot(actor.root, actor.leftArmBone, -0.35 * leftBalance, 0.24 * leftBalance, -0.18 * leftBalance);
    }
    applyHandFingerPreset(
      rig.rightHand,
      grenadeThrow < 0.52 ? 'crowbar_fist_right' : 'relaxed_open_left',
      1.0
    );
    applyHandFingerPreset(rig.leftHand, 'relaxed_open_left', Math.max(holsterBlend, leftBalance * 0.8));
    return true;
  }

  // Smooth reach-behind-shoulder stow/draw transition (0.04..0.48)
  if (holsterBlend > 0.04 && actor.spine2Bone) {
    const u = holsterBlend / 0.48;
    const reachT = u * u * (3 - 2 * u);
    applyActorDeltaRot(actor.root, actor.rightArmBone, -0.75 * reachT, -0.35 * reachT, 0.25 * reachT);
    applyActorDeltaRot(actor.root, actor.rightForeArmBone, -0.95 * reachT, 0, 0);
    applyHandFingerPreset(rig.rightHand, spec.mainFingers, 1.0 - reachT * 0.5);
    applyTriggerDisciplineIndex(rig, 1.0);
    return true;
  }

  // --------------------------------------------------------------------------
  // 1. MELEE 1-HANDED (Clara's Barbed-Wire Crowbar)
  // --------------------------------------------------------------------------
  if (spec.mode === 'melee_1h') {
    applyHandFingerPreset(rig.rightHand, spec.mainFingers, 1.0);
    applyHandFingerPreset(rig.leftHand, spec.auxFingers, 1.0);
    return false; // Let existing crowbar socket & swing animations handle arm placement
  }

  // Extract live actor orthonormal world basis (+X = Left, +Y = Up, +Z = Forward)
  actor.root.updateMatrixWorld(true);
  actor.root.getWorldQuaternion(_rootWorldQ);
  _rootInvQ.copy(_rootWorldQ).invert();
  _leftW.set(1, 0, 0).applyQuaternion(_rootWorldQ).normalize();
  _rightW.copy(_leftW).negate();
  _upW.set(0, 1, 0).applyQuaternion(_rootWorldQ).normalize();
  _fwdW.set(0, 0, 1).applyQuaternion(_rootWorldQ).normalize();

  // --------------------------------------------------------------------------
  // 2. COMPOUND BOW (Leo "Ghost" Volkov) — Full Broadside Draw + Live V-String!
  // --------------------------------------------------------------------------
  if (spec.mode === 'bow_2h') {
    const isBowReload = Boolean(loco?.isReloading);
    const drawBlend = isBowReload
      ? 0.0
      : THREE.MathUtils.clamp(loco?.bowDrawWeight ?? (isAiming ? 0.85 : 0.0), 0, 1);

    // 2a. Closed-Loop Head-to-Pelvis Spine Chain: preserve turnInPlaceYaw & hitFlinch!
    const targetChestYaw = isBowReload
      ? -0.18 + extraYaw * 0.55
      : THREE.MathUtils.lerp(-0.34, spec.torsoBladeYaw, drawBlend) + extraYaw * 0.65;
    const leanPitch = THREE.MathUtils.lerp(0.04, spec.torsoForwardPitch, drawBlend) + extraPitch;
    alignSpineAndHeadYaw(actor, targetChestYaw, extraYaw * 0.25, leanPitch, spec.headCheekPitch);

    // Subtle clavicle protraction on LeftShoulder (bow arm) & retraction on RightShoulder (draw/quiver arm)
    applyActorDeltaRot(actor.root, actor.leftShoulderBone, 0, -0.14 * drawBlend, 0.06 * drawBlend);
    if (isBowReload) {
      applyActorDeltaRot(actor.root, actor.rightShoulderBone, 0, -0.10, -0.12);
    } else {
      applyActorDeltaRot(actor.root, actor.rightShoulderBone, 0, -0.12 * drawBlend, -0.05 * drawBlend);
    }

    actor.root.updateMatrixWorld(true);
    if (!actor.leftArmBone || !actor.leftForeArmBone || !actor.rightArmBone || !actor.rightForeArmBone) {
      return false;
    }
    _lShoulderW.setFromMatrixPosition(actor.leftArmBone.matrixWorld);
    _rShoulderW.setFromMatrixPosition(actor.rightArmBone.matrixWorld);
    _headW.setFromMatrixPosition((actor.headBone ?? actor.spine2Bone ?? actor.leftArmBone).matrixWorld);

    // 2b. Pose 27: Over-Shoulder Quiver Arrow Draw & Re-Nock (`isReloading` branch)
    if (isBowReload) {
      const rp = THREE.MathUtils.clamp(loco?.reloadProgress ?? 0.5, 0, 1);
      // Cradle unloaded bow diagonally across lower chest/left side with natural left wrist angle
      _euler.set(0.24, -0.52, -0.22, 'YXZ');
      _wpnAimQ.setFromEuler(_euler);
      _wpnQ.copy(_rootWorldQ).multiply(_wpnAimQ);
      _wpnUpW.set(0, 1, 0).applyQuaternion(_wpnQ).normalize();
      _wpnFwdW.set(0, 0, 1).applyQuaternion(_wpnQ).normalize();

      const cradleDist = Math.min(safeLeftArmReach, leftArmLen * 0.62);
      _palmFwdW
        .set(spec.mainHand.palmFwd[0], -0.34, 0.91)
        .normalize()
        .applyQuaternion(_wpnQ)
        .normalize();
      _palmOutW
        .set(spec.mainHand.palmOut[0], spec.mainHand.palmOut[1], spec.mainHand.palmOut[2])
        .applyQuaternion(_wpnQ)
        .normalize();

      _targetGripW
        .copy(_lShoulderW)
        .addScaledVector(_fwdW, cradleDist * 0.78)
        .addScaledVector(_rightW, 0.06);
      _targetGripW.y = _lShoulderW.y - 0.34;
      _wristTargetW
        .copy(_targetGripW)
        .addScaledVector(_palmFwdW, -leftPalmLen * spec.mainHand.palmFwdRatio)
        .addScaledVector(_palmOutW, -spec.mainHand.palmThickness);
      clampTargetToArmReach(_lShoulderW, _wristTargetW, safeLeftArmReach);

      _poleW
        .copy(_lShoulderW)
        .addScaledVector(_leftW, 0.42)
        .addScaledVector(_upW, -0.32)
        .addScaledVector(_fwdW, 0.06);
      solveTwoBoneIK(
        actor.leftArmBone,
        actor.leftForeArmBone,
        actor.leftHandBone,
        _wristTargetW,
        _poleW,
        1.0,
        0.42,
        0
      );
      applyForearmTwistSplitAndHandBasis(actor.leftForeArmBone, actor.leftHandBone, _palmFwdW, _palmOutW, 1.0);
      actor.leftHandBone.updateMatrixWorld(true);

      if (actor.weaponSocket.parent !== actor.leftHandBone) {
        actor.leftHandBone.add(actor.weaponSocket);
      }
      _actualWristW.setFromMatrixPosition(actor.leftHandBone.matrixWorld);
      _actualPalmW
        .copy(_actualWristW)
        .addScaledVector(_palmFwdW, leftPalmLen * spec.mainHand.palmFwdRatio)
        .addScaledVector(_palmOutW, spec.mainHand.palmThickness);
      _gripOffsetW
        .set(spec.mainGripLocal[0], spec.mainGripLocal[1], spec.mainGripLocal[2])
        .applyQuaternion(_wpnQ);
      _wpnOriginW.copy(_actualPalmW).sub(_gripOffsetW);
      lockWeaponSocketWorld(actor.weaponSocket, _wpnOriginW, _wpnQ);

      const restNockX = -0.012;
      const restNockY = 0.032;
      const restNockZ = -0.142;
      const showArrow = rp >= 0.72;
      activeWeaponObj.updateMatrixWorld(true);
      updateDynamicCompoundBowMesh(activeWeaponObj, restNockX, restNockY, restNockZ, showArrow);

      // Right hand: reach behind right shoulder to quiver (0..0.35), extract arrow (0.35..0.72), re-nock (0.72..1.0)
      _auxTargetW.set(restNockX, restNockY, restNockZ).applyMatrix4(activeWeaponObj.matrixWorld);
      _vTmpA
        .copy(_rShoulderW)
        .addScaledVector(_rightW, 0.08)
        .addScaledVector(_fwdW, -0.14)
        .addScaledVector(_upW, 0.22); // high behind right shoulder at quiver rim
      _vTmpB
        .copy(_rShoulderW)
        .addScaledVector(_rightW, 0.14)
        .addScaledVector(_fwdW, 0.08)
        .addScaledVector(_upW, 0.16); // pulling arrow clear over shoulder

      if (rp < 0.35) {
        const u = THREE.MathUtils.smoothstep(rp, 0.0, 0.35);
        _vTmpC.copy(_rShoulderW).addScaledVector(_rightW, 0.10).addScaledVector(_fwdW, 0.10).addScaledVector(_upW, -0.34);
        _wristTargetW.lerpVectors(_vTmpC, _vTmpA, u);
      } else if (rp < 0.72) {
        const u = THREE.MathUtils.smoothstep(rp, 0.35, 0.72);
        _wristTargetW.lerpVectors(_vTmpA, _vTmpB, u);
      } else {
        const u = THREE.MathUtils.smoothstep(rp, 0.72, 1.0);
        _wristTargetW.lerpVectors(_vTmpB, _auxTargetW, u);
      }
      clampTargetToArmReach(_rShoulderW, _wristTargetW, safeRightArmReach);

      _poleW
        .copy(_rShoulderW)
        .addScaledVector(_rightW, 0.44)
        .addScaledVector(_fwdW, -0.20)
        .addScaledVector(_upW, -0.04);
      solveTwoBoneIK(
        actor.rightArmBone,
        actor.rightForeArmBone,
        actor.rightHandBone,
        _wristTargetW,
        _poleW,
        1.0,
        -0.38,
        0
      );
      _palmFwdW.copy(_upW).multiplyScalar(rp < 0.72 ? 0.85 : 0.25).addScaledVector(_fwdW, rp < 0.72 ? -0.45 : 0.92).normalize();
      setHandWorldBasis(actor.rightHandBone, _palmFwdW, _leftW, 1.0);

      applyHandFingerPreset(rig.leftHand, spec.mainFingers, 1.0);
      applyBlendedHandFingerPresets(rig.rightHand, 'bow_ready_right', spec.auxFingers, rp >= 0.72 ? 0.85 : 0.25);
      return true;
    }

    // 2c. Desired Compound Bow World Orientation (clean upright front-left ready carry at drawBlend=0 -> full broadside draw at drawBlend=1!)
    const bowPitch = THREE.MathUtils.clamp(-safePitch * 0.72 + (1 - drawBlend) * 0.05, -0.45, 0.55);
    const bowCant = THREE.MathUtils.lerp(-0.08, -0.07, drawBlend);
    const bowYaw = (1 - drawBlend) * 0.12;
    _euler.set(bowPitch, bowYaw, bowCant, 'YXZ');
    _wpnAimQ.setFromEuler(_euler);
    _wpnQ.copy(_rootWorldQ).multiply(_wpnAimQ);

    _wpnLeftW.set(1, 0, 0).applyQuaternion(_wpnQ).normalize();
    _wpnUpW.set(0, 1, 0).applyQuaternion(_wpnQ).normalize();
    _wpnFwdW.set(0, 0, 1).applyQuaternion(_wpnQ).normalize();

    // 2d. Main Hand (LEFT BOW HAND) TwoBoneIK + THUMB-UP Basis!
    // Enforce per-hero safe left arm reach ceiling (never straightens elbow to 180 deg)
    const reachDist = Math.min(safeLeftArmReach, leftArmLen * THREE.MathUtils.lerp(0.56, 0.935, drawBlend));
    const liftT = THREE.MathUtils.smoothstep(drawBlend, 0.0, 0.75);
    const desiredBowPalmY = THREE.MathUtils.lerp(_lShoulderW.y - 0.34, _headW.y - 0.105, liftT);

    // Blend mainHand.palmFwd downward when relaxed at drawBlend=0 so wrist follows forearm without a 45° kink
    const relaxedPalmFwdY = THREE.MathUtils.lerp(-0.42, spec.mainHand.palmFwd[1], drawBlend);
    _palmFwdW
      .set(spec.mainHand.palmFwd[0], relaxedPalmFwdY, spec.mainHand.palmFwd[2])
      .normalize()
      .applyQuaternion(_wpnQ)
      .normalize();
    _palmOutW
      .set(spec.mainHand.palmOut[0], spec.mainHand.palmOut[1], spec.mainHand.palmOut[2])
      .applyQuaternion(_wpnQ)
      .normalize();

    // Target palm grip world pos: relaxed front-left ready carry at rest -> centerline full draw!
    _targetGripW
      .copy(_lShoulderW)
      .addScaledVector(_wpnFwdW, reachDist)
      .addScaledVector(_rightW, THREE.MathUtils.lerp(-0.01, 0.055, drawBlend));
    _targetGripW.y = desiredBowPalmY;

    // Offset wrist back from palm grip center and clamp to safe left arm reach!
    _wristTargetW
      .copy(_targetGripW)
      .addScaledVector(_palmFwdW, -leftPalmLen * spec.mainHand.palmFwdRatio)
      .addScaledVector(_palmOutW, -spec.mainHand.palmThickness);
    clampTargetToArmReach(_lShoulderW, _wristTargetW, safeLeftArmReach);

    // Bow-arm elbow pole: OUT-LEFT & SLIGHTLY DOWN (anatomical archer bow arm with zero hyperextension)
    _poleW
      .copy(_lShoulderW)
      .addScaledVector(_leftW, 0.42)
      .addScaledVector(_upW, -0.28)
      .addScaledVector(_fwdW, 0.10);

    solveTwoBoneIK(
      actor.leftArmBone,
      actor.leftForeArmBone,
      actor.leftHandBone,
      _wristTargetW,
      _poleW,
      1.0,
      0.42,
      0
    );

    // Split pronation/supination twist 50% LeftForeArm / 50% LeftHand while keeping THUMB-UP (+Y_bow)
    applyForearmTwistSplitAndHandBasis(actor.leftForeArmBone, actor.leftHandBone, _palmFwdW, _palmOutW, 1.0);
    actor.leftHandBone.updateMatrixWorld(true);

    // 2e. Lock Compound Bow 0.00 mm inside LeftHand palm V-web!
    if (actor.weaponSocket.parent !== actor.leftHandBone) {
      actor.leftHandBone.add(actor.weaponSocket);
    }
    _actualWristW.setFromMatrixPosition(actor.leftHandBone.matrixWorld);
    _actualPalmW
      .copy(_actualWristW)
      .addScaledVector(_palmFwdW, leftPalmLen * spec.mainHand.palmFwdRatio)
      .addScaledVector(_palmOutW, spec.mainHand.palmThickness);

    _gripOffsetW
      .set(spec.mainGripLocal[0], spec.mainGripLocal[1], spec.mainGripLocal[2])
      .applyQuaternion(_wpnQ);
    _wpnOriginW.copy(_actualPalmW).sub(_gripOffsetW);
    lockWeaponSocketWorld(actor.weaponSocket, _wpnOriginW, _wpnQ);

    // 2f. Dynamic Pulled Bowstring + Sliding Carbon Arrow + Auxiliary Right Draw Hand at Chin/Jawline!
    // Drop jaw anchor to chin/jaw height near shoulder level so right elbow opens cleanly without ear flare
    _jawAnchorW
      .copy(_headW)
      .addScaledVector(_rightW, 0.080)
      .addScaledVector(_fwdW, 0.085)
      .addScaledVector(_upW, -0.085);

    // Project jawline anchor into bow local space to compute exact physical draw-length nock Z!
    activeWeaponObj.updateMatrixWorld(true);
    _bowInvM.copy(activeWeaponObj.matrixWorld).invert();
    _nockLocalV.copy(_jawAnchorW).applyMatrix4(_bowInvM);

    const restNockX = -0.012;
    const restNockY = 0.032;
    const restNockZ = -0.142;
    const manifestNock = _weaponSocketManifest?.families?.bow_2h?.bowStringNockLocalPos;
    const minPullZ =
      manifestNock && Number.isFinite(manifestNock[2])
        ? THREE.MathUtils.clamp(manifestNock[2], -0.62, -0.45)
        : -0.58;
    // Clamp realistic physical draw pull between brace height (-0.142m) and full cheek draw
    const pulledZ = THREE.MathUtils.clamp(_nockLocalV.z, minPullZ, restNockZ);
    const liveNockX = THREE.MathUtils.lerp(restNockX, THREE.MathUtils.clamp(_nockLocalV.x, -0.06, 0.02), drawBlend);
    const liveNockY = THREE.MathUtils.lerp(restNockY, THREE.MathUtils.clamp(_nockLocalV.y, 0.01, 0.075), drawBlend);
    const liveNockZ = THREE.MathUtils.lerp(restNockZ, pulledZ, drawBlend);

    // Hide loose arrow during carry (drawBlend < 0.04) so no shaft spears through the riser in Pose 25 / C-WALK
    updateDynamicCompoundBowMesh(activeWeaponObj, liveNockX, liveNockY, liveNockZ, drawBlend >= 0.04);

    // Smooth engagement factor: at drawBlend=0 (Deploy/idle), right arm rests naturally at right side/hip
    // instead of reaching awkwardly across chest; rises cleanly to string nock as drawBlend ramps up!
    const drawReachT = THREE.MathUtils.smoothstep(drawBlend, 0.04, 0.32);

    // 2f-pre: Apply finger curl presets first so Middle2/3 hook crease sits cleanly on string nock when drawing!
    applyHandFingerPreset(rig.leftHand, spec.mainFingers, 1.0);
    applyBlendedHandFingerPresets(rig.rightHand, 'bow_ready_right', spec.auxFingers, drawBlend);

    // Solve Right Draw Hand: relaxed right-hip ready carry at rest -> 0.00 mm string nock hook on draw!
    if (offHandWeight > 0.02) {
      // Natural athletic right-thigh ready wrist target (close to hip, zero chest crossing or flared elbow!)
      _vTmpA
        .copy(_rShoulderW)
        .addScaledVector(_rightW, 0.04)
        .addScaledVector(_fwdW, 0.06)
        .addScaledVector(_upW, -0.50);
      clampTargetToArmReach(_rShoulderW, _vTmpA, safeRightArmReach);

      // String-nock draw wrist target
      _auxTargetW.set(liveNockX, liveNockY, liveNockZ).applyMatrix4(activeWeaponObj.matrixWorld);

      // Right draw hand basis: palm faces INWARD (+X_bow toward cheek), fingers point FORWARD (+Z_bow) hooking string!
      _palmFwdW
        .set(spec.auxHand.palmFwd[0], spec.auxHand.palmFwd[1], spec.auxHand.palmFwd[2])
        .applyQuaternion(_wpnQ)
        .normalize();
      _palmOutW
        .set(spec.auxHand.palmOut[0], spec.auxHand.palmOut[1], spec.auxHand.palmOut[2])
        .applyQuaternion(_wpnQ)
        .normalize();

      const effPalmFwdRatio = THREE.MathUtils.lerp(1.20, spec.auxHand.palmFwdRatio, drawBlend);
      const effPalmThickness = THREE.MathUtils.lerp(0.026, spec.auxHand.palmThickness, drawBlend);
      _wristTargetW
        .copy(_auxTargetW)
        .addScaledVector(_palmFwdW, -rightPalmLen * effPalmFwdRatio)
        .addScaledVector(_palmOutW, -effPalmThickness)
        .addScaledVector(_wpnUpW, -0.014);
      clampTargetToArmReach(_rShoulderW, _wristTargetW, safeRightArmReach);

      // Blend smoothly from natural right-hip carry to string-nock draw
      _wristTargetW.lerpVectors(_vTmpA, _wristTargetW, drawReachT);

      // Blend hand orientation from relaxed downward-forward hip palm to string-hook palm
      _vTmpB.copy(_fwdW).multiplyScalar(0.28).addScaledVector(_upW, -0.96).normalize();
      _palmFwdW.lerpVectors(_vTmpB, _palmFwdW, drawReachT).normalize();
      _palmOutW.lerpVectors(_leftW, _palmOutW, drawReachT).normalize();

      // Elbow pole: relaxed down-back at rest -> OUT-RIGHT & slightly BELOW shoulder collinear with arrow on full draw!
      _poleW
        .copy(_rShoulderW)
        .addScaledVector(_rightW, THREE.MathUtils.lerp(0.18, 0.58, drawReachT))
        .addScaledVector(_fwdW, THREE.MathUtils.lerp(-0.26, -0.18 * drawBlend, drawReachT))
        .addScaledVector(_upW, THREE.MathUtils.lerp(-0.46, -0.06, drawReachT));

      solveTwoBoneIK(
        actor.rightArmBone,
        actor.rightForeArmBone,
        actor.rightHandBone,
        _wristTargetW,
        _poleW,
        offHandWeight,
        THREE.MathUtils.lerp(-0.25, -0.48, drawReachT),
        0
      );
      setHandWorldBasis(actor.rightHandBone, _palmFwdW, _palmOutW, offHandWeight);

      // 1-pass zero-allocation finger-hook residual lock onto exact live bowstring nock (active only when drawing!)
      if (drawReachT >= 0.95 && offHandWeight >= 0.95 && rig.rightHand.middle.b2 && rig.rightHand.middle.b3) {
        actor.rightHandBone.updateMatrixWorld(true);
        _vTmpA.setFromMatrixPosition(rig.rightHand.middle.b2.matrixWorld);
        _vTmpB.setFromMatrixPosition(rig.rightHand.middle.b3.matrixWorld);
        _vTmpA.add(_vTmpB).multiplyScalar(0.5);
        _vTmpC.subVectors(_auxTargetW, _vTmpA);
        const errSq = _vTmpC.lengthSq();
        if (errSq > 0.000004 && errSq < 0.0049) {
          _wristTargetW.add(_vTmpC);
          clampTargetToArmReach(_rShoulderW, _wristTargetW, safeRightArmReach);
          solveTwoBoneIK(
            actor.rightArmBone,
            actor.rightForeArmBone,
            actor.rightHandBone,
            _wristTargetW,
            _poleW,
            offHandWeight,
            -0.48,
            0
          );
          setHandWorldBasis(actor.rightHandBone, _palmFwdW, _palmOutW, offHandWeight);
        }
      }
    }
    return true;
  }

  // --------------------------------------------------------------------------
  // 3. FIREARMS: 2-Hand Rifles/Shotguns/SMGs (`rifle_2h`) & 2-Hand Isosceles Pistol (`pistol_2h`)
  // --------------------------------------------------------------------------
  const isFirearmReload =
    Boolean(loco?.isReloading) ||
    actor.currentActionName === 'reload' ||
    actor.layeredAnim?.getActiveUpperSlot() === 'reload';
  const isPistolMode = spec.mode === 'pistol_2h';
  const rp = isFirearmReload ? THREE.MathUtils.clamp(loco?.reloadProgress ?? 0.35, 0, 1) : 0;
  const reloadPoseW = isFirearmReload
    ? THREE.MathUtils.smoothstep(rp, 0.0, 0.10) * (1 - THREE.MathUtils.smoothstep(rp, 0.90, 1.0))
    : 0;

  // 3a. Closed-Loop Head-to-Pelvis Full Spine Chain: preserve turnInPlaceYaw & hitFlinch!
  const bladeScale = 1.0 - sprintCarry * 0.35;
  const aimChestYaw = spec.torsoBladeYaw * bladeScale;
  const reloadChestYaw = isPistolMode ? -0.06 : -0.46;
  const targetChestYaw = THREE.MathUtils.lerp(aimChestYaw, reloadChestYaw, reloadPoseW) + extraYaw * 0.65;
  const leanPitch = THREE.MathUtils.lerp(spec.torsoForwardPitch * readyFactor, 0.08, reloadPoseW) + extraPitch;
  const headPitch = THREE.MathUtils.lerp(spec.headCheekPitch * adsFactor, 0.14 * Math.sin(rp * Math.PI), reloadPoseW);
  alignSpineAndHeadYaw(actor, targetChestYaw, extraYaw * 0.25, leanPitch, headPitch);

  // Subtle anatomical LeftShoulder clavicle protraction on long guns (brings left arm smoothly forward to foregrip/magwell!)
  if (spec.mode === 'rifle_2h') {
    applyActorDeltaRot(actor.root, actor.leftShoulderBone, 0, -0.22 * Math.max(readyFactor, reloadPoseW), 0);
  }

  actor.root.updateMatrixWorld(true);
  if (!actor.rightArmBone || !actor.rightForeArmBone || !actor.leftArmBone || !actor.leftForeArmBone) {
    return false;
  }
  _rShoulderW.setFromMatrixPosition(actor.rightArmBone.matrixWorld);
  _lShoulderW.setFromMatrixPosition(actor.leftArmBone.matrixWorld);
  _headW.setFromMatrixPosition((actor.headBone ?? actor.spine2Bone ?? actor.rightArmBone).matrixWorld);
  _spine2W.setFromMatrixPosition((actor.spine2Bone ?? actor.rightArmBone).matrixWorld);
  _midShoulderW.addVectors(_lShoulderW, _rShoulderW).multiplyScalar(0.5);

  // 3b. Exact Desired Firearm World Orientation:
  // Clean single-applied pitch matching camera elevation + recoil climb + low-ready sprint carry,
  // smoothly tilted slightly up & magwell-outward during tactical workspace reload (zero vest/chest clip!)
  const sprintPitchDown = sprintCarry * 0.28;
  const sprintYawAcross = sprintCarry * 0.38;
  const readyCantYaw = spec.mode === 'rifle_2h' ? 0.14 * (1 - adsFactor) * (1 - sprintCarry) : 0;
  const aimPitch = THREE.MathUtils.clamp(-safePitch * 0.72 - wKickPitch + sprintPitchDown, -0.58, 0.62);
  const aimYaw = (spec.mode === 'rifle_2h' ? sprintYawAcross : sprintYawAcross * 0.5) + readyCantYaw;
  const aimRoll = sprintCarry * -0.18;
  const reloadPitch = THREE.MathUtils.clamp(-0.14 - safePitch * 0.22, -0.42, 0.32);
  const reloadYaw = isPistolMode ? 0.14 : 0.38;
  const reloadRoll = isPistolMode ? 0.22 : 0.26;
  const totalPitch = THREE.MathUtils.lerp(aimPitch, reloadPitch, reloadPoseW);
  const firearmYaw = THREE.MathUtils.lerp(aimYaw, reloadYaw, reloadPoseW);
  const firearmRoll = THREE.MathUtils.lerp(aimRoll, reloadRoll, reloadPoseW);

  _euler.set(totalPitch, firearmYaw, firearmRoll, 'YXZ');
  _wpnAimQ.setFromEuler(_euler);
  _wpnQ.copy(_rootWorldQ).multiply(_wpnAimQ);

  _wpnLeftW.set(1, 0, 0).applyQuaternion(_wpnQ).normalize();
  _wpnUpW.set(0, 1, 0).applyQuaternion(_wpnQ).normalize();
  _wpnFwdW.set(0, 0, 1).applyQuaternion(_wpnQ).normalize();

  // 3c. Exact Height-Invariant Firearm Origin Placement (calibrated per hero proportion + Jax bulky EOD armor clearance!)
  const armorFwdClear = rig.isBulkyArmor ? 0.032 : 0.0;
  const armorSideClear = rig.isBulkyArmor ? -0.022 : 0.0;
  const recoilBack = -Math.abs(wKickZ);

  if (isPistolMode) {
    // Two-Hand Isosceles Combat Pistol (Clara): centered on torso midline, ready at upper chest & raising to eye-line on ADS!
    const minSafeArmLen = Math.min(safeLeftArmReach, safeRightArmReach);
    const armExt = minSafeArmLen * (THREE.MathUtils.lerp(0.82, 0.88, readyFactor) + 0.04 * adsFactor);
    const pistolReadyY = _midShoulderW.y + spec.pocketUp;
    const pistolAdsY = Math.min(pistolReadyY + spec.adsRaiseY, _headW.y - 0.105);
    const pistolY = THREE.MathUtils.lerp(pistolReadyY, pistolAdsY, adsFactor) - sprintCarry * 0.14;
    _wpnOriginW
      .copy(_midShoulderW)
      .addScaledVector(_fwdW, armExt + armorFwdClear + recoilBack)
      .addScaledVector(_leftW, spec.pocketSide + spec.adsCenterShift * adsFactor);
    _wpnOriginW.y = pistolY;
  } else {
    // Shoulder-Fired Rifle / Shotgun / SMG (Marcus, Elena, Talia, Jax):
    // Anchor buttpad directly from LIVE right shoulder pocket (tracks torso blading depth accurately!)
    _vTmpA
      .lerpVectors(_rShoulderW, _midShoulderW, 0.28 + 0.12 * adsFactor)
      .addScaledVector(_leftW, armorSideClear + spec.adsCenterShift * adsFactor)
      .addScaledVector(_fwdW, spec.pocketFwd + armorFwdClear + recoilBack + sprintCarry * 0.04);
    _vTmpA.y =
      THREE.MathUtils.lerp(
        _rShoulderW.y + spec.pocketUp,
        Math.min(_rShoulderW.y + spec.pocketUp + spec.adsRaiseY, _headW.y - 0.13),
        adsFactor
      ) -
      sprintCarry * 0.09;

    // Subtract BOTH buttpadLocalZ along barrel axis AND buttpadLocalY along weapon up axis to get exact weapon origin!
    _wpnOriginW
      .copy(_vTmpA)
      .addScaledVector(_wpnFwdW, -spec.buttpadLocalZ)
      .addScaledVector(_wpnUpW, -spec.buttpadLocalY);
  }

  // Tactical workspace reload anchor: hold receiver & magwell ~0.31-0.36m forward of Spine2, clear of vest/pouches!
  if (reloadPoseW > 0.001) {
    if (isPistolMode) {
      _vTmpB
        .copy(_midShoulderW)
        .addScaledVector(_rightW, 0.03)
        .addScaledVector(_fwdW, 0.32 + armorFwdClear);
      _vTmpB.y = _midShoulderW.y - 0.10;
    } else {
      const armReachScale = Math.min(1.0, safeLeftArmReach / 0.52);
      const rldOrigZ = 0.33 * (0.88 + 0.12 * armReachScale) + armorFwdClear;
      _vTmpB
        .copy(_midShoulderW)
        .addScaledVector(_rightW, 0.07)
        .addScaledVector(_fwdW, rldOrigZ);
      _vTmpB.y = _rShoulderW.y - 0.11;
    }
    _wpnOriginW.lerp(_vTmpB, reloadPoseW);
  }

  // Ensure the auxiliary hand can comfortably reach auxGripLocal without over-stretching OR unseating buttpad!
  if (offHandWeight > 0.02 && !isFirearmReload) {
    _auxTargetW
      .set(spec.auxGripLocal[0], spec.auxGripLocal[1], spec.auxGripLocal[2])
      .applyQuaternion(_wpnQ)
      .add(_wpnOriginW);
    const dLeft = _lShoulderW.distanceTo(_auxTargetW);
    const maxComfortReach = safeLeftArmReach + leftPalmLen * 0.45;
    if (dLeft > maxComfortReach) {
      // Allow only gentle vest-pad compression (<= 2.2cm) so buttpad stays flush in shoulder pocket
      const pullBack = Math.min(0.022, dLeft - maxComfortReach);
      _wpnOriginW.addScaledVector(_wpnFwdW, -pullBack);
    }
  }

  // 3d. Solve Main Hand (RIGHT HAND) TwoBoneIK + Exact Pistol-Grip Palm Orientation!
  _palmFwdW
    .set(spec.mainHand.palmFwd[0], spec.mainHand.palmFwd[1], spec.mainHand.palmFwd[2])
    .applyQuaternion(_wpnQ)
    .normalize();
  _palmOutW
    .set(spec.mainHand.palmOut[0], spec.mainHand.palmOut[1], spec.mainHand.palmOut[2])
    .applyQuaternion(_wpnQ)
    .normalize();

  _gripOffsetW
    .set(spec.mainGripLocal[0], spec.mainGripLocal[1], spec.mainGripLocal[2])
    .applyQuaternion(_wpnQ);
  _targetGripW.copy(_wpnOriginW).add(_gripOffsetW);

  _wristTargetW
    .copy(_targetGripW)
    .addScaledVector(_palmFwdW, -rightPalmLen * spec.mainHand.palmFwdRatio)
    .addScaledVector(_palmOutW, -spec.mainHand.palmThickness);
  clampTargetToArmReach(_rShoulderW, _wristTargetW, safeRightArmReach);

  // Main trigger elbow pole: tucked cleanly DOWN & OUT-RIGHT (never flared awkwardly upward!)
  _poleW
    .copy(_rShoulderW)
    .addScaledVector(_rightW, isPistolMode ? 0.34 : 0.36)
    .addScaledVector(_upW, isPistolMode ? -0.42 : -0.52)
    .addScaledVector(_fwdW, isPistolMode ? 0.10 : -0.06);

  solveTwoBoneIK(
    actor.rightArmBone,
    actor.rightForeArmBone,
    actor.rightHandBone,
    _wristTargetW,
    _poleW,
    1.0,
    -0.52,
    0
  );
  setHandWorldBasis(actor.rightHandBone, _palmFwdW, _palmOutW, 1.0);
  actor.rightHandBone.updateMatrixWorld(true);

  // 3e. Lock Weapon Socket 0.00 mm inside RightHand's LIVE solved palm center!
  if (actor.weaponSocket.parent !== actor.rightHandBone) {
    actor.rightHandBone.add(actor.weaponSocket);
  }
  _actualWristW.setFromMatrixPosition(actor.rightHandBone.matrixWorld);
  _actualPalmW
    .copy(_actualWristW)
    .addScaledVector(_palmFwdW, rightPalmLen * spec.mainHand.palmFwdRatio)
    .addScaledVector(_palmOutW, spec.mainHand.palmThickness);

  _wpnOriginW.copy(_actualPalmW).sub(_gripOffsetW);
  lockWeaponSocketWorld(actor.weaponSocket, _wpnOriginW, _wpnQ);

  // 3f. Solve Auxiliary Hand (LEFT HAND): 5-phase magazine/pouch/bolt reload OR live foregrip/forend/pistol wrap!
  if (isFirearmReload) {
    activeWeaponObj.updateMatrixWorld(true);
    const anchor = WEAPON_RELOAD_ANCHORS[activeWeaponObj.name];
    const magX = anchor ? anchor.magBaseLocal[0] : 0.0;
    const magY = anchor ? anchor.magBaseLocal[1] : -0.030;
    const magZ = anchor ? anchor.magBaseLocal[2] : 0.085;
    const boltX = anchor ? anchor.boltLocal[0] : -0.024;
    const boltY = anchor ? anchor.boltLocal[1] : 0.055;
    const boltZ = anchor ? anchor.boltLocal[2] : 0.042;
    const hasMag = anchor ? anchor.hasMag : true;
    // Exact drop offsets synced 1:1 with AssetLoader.ts tppMag animation
    const dropY = isPistolMode ? -0.15 : -0.24;
    const dropZ = isPistolMode ? -0.032 : 0.02;

    // Left chest/belt mag-pouch anchor (clear of vest front, well inside every hero's safe left arm reach)
    _vTmpC
      .copy(_midShoulderW)
      .addScaledVector(_leftW, 0.14)
      .addScaledVector(_fwdW, 0.24 + armorFwdClear)
      .addScaledVector(_upW, -0.30);

    let pouchBasisW = 0;
    let boltBasisW = 0;
    if (rp < 0.16) {
      const k = THREE.MathUtils.smoothstep(rp, 0.0, 0.12);
      _vTmpA.set(spec.auxGripLocal[0], spec.auxGripLocal[1], spec.auxGripLocal[2]).applyMatrix4(activeWeaponObj.matrixWorld);
      _vTmpB.set(magX, magY, magZ).applyMatrix4(activeWeaponObj.matrixWorld);
      _auxTargetW.lerpVectors(_vTmpA, _vTmpB, k);
    } else if (rp < 0.44) {
      const u = (rp - 0.16) / 0.28;
      const t = u * u * (3 - 2 * u);
      if (hasMag) {
        _auxTargetW.set(magX, magY + t * dropY, magZ + t * dropZ).applyMatrix4(activeWeaponObj.matrixWorld);
      } else {
        _vTmpA.set(magX, magY, magZ).applyMatrix4(activeWeaponObj.matrixWorld);
        _auxTargetW.lerpVectors(_vTmpA, _vTmpC, t);
        pouchBasisW = t;
      }
    } else if (rp < 0.56) {
      if (hasMag) {
        const k = rp < 0.50 ? THREE.MathUtils.smoothstep(rp, 0.44, 0.50) : 1 - THREE.MathUtils.smoothstep(rp, 0.50, 0.56);
        _vTmpA.set(magX, magY + dropY, magZ + dropZ).applyMatrix4(activeWeaponObj.matrixWorld);
        _auxTargetW.lerpVectors(_vTmpA, _vTmpC, k);
        pouchBasisW = k;
      } else {
        _auxTargetW.copy(_vTmpC);
        pouchBasisW = 1.0;
      }
    } else if (rp < 0.80) {
      const u = (rp - 0.56) / 0.24;
      const s = u * u * (3 - 2 * u);
      const t = 1 - s;
      if (hasMag) {
        _auxTargetW.set(magX, magY + t * dropY, magZ + t * dropZ).applyMatrix4(activeWeaponObj.matrixWorld);
      } else {
        _vTmpA.set(magX, magY, magZ).applyMatrix4(activeWeaponObj.matrixWorld);
        _auxTargetW.lerpVectors(_vTmpC, _vTmpA, s);
        pouchBasisW = t;
      }
    } else if (rp < 0.96) {
      const u = (rp - 0.80) / 0.16;
      const rackZ = -(0.5 - 0.5 * Math.cos(u * Math.PI * 2)) * 0.042;
      const k = THREE.MathUtils.smoothstep(u, 0.0, 0.25);
      _vTmpA.set(magX, magY, magZ).applyMatrix4(activeWeaponObj.matrixWorld);
      _vTmpB.set(boltX, boltY, boltZ + rackZ).applyMatrix4(activeWeaponObj.matrixWorld);
      _auxTargetW.lerpVectors(_vTmpA, _vTmpB, k);
      boltBasisW = k;
    } else {
      const k = THREE.MathUtils.smoothstep(rp, 0.96, 1.0);
      _vTmpA.set(boltX, boltY, boltZ).applyMatrix4(activeWeaponObj.matrixWorld);
      _vTmpB.set(spec.auxGripLocal[0], spec.auxGripLocal[1], spec.auxGripLocal[2]).applyMatrix4(activeWeaponObj.matrixWorld);
      _auxTargetW.lerpVectors(_vTmpA, _vTmpB, k);
      boltBasisW = 1 - k;
    }

    // Magazine-grip basis: left palm flush against +X_wpn left flank (facing -X_wpn), fingers forward, thumb straight UP (+Y_wpn)
    _palmFwdW.set(0.08, -0.18, 0.98).applyQuaternion(_wpnQ).normalize();
    _palmOutW.set(-1.0, 0.0, 0.0).applyQuaternion(_wpnQ).normalize();
    if (pouchBasisW > 0.001) {
      _vTmpA.set(0, 0, 0).addScaledVector(_leftW, 0.20).addScaledVector(_upW, -0.82).addScaledVector(_fwdW, 0.54).normalize();
      _vTmpB.set(0, 0, 0).addScaledVector(_leftW, -0.78).addScaledVector(_upW, -0.45).addScaledVector(_fwdW, -0.42).normalize();
      _palmFwdW.lerp(_vTmpA, pouchBasisW).normalize();
      _palmOutW.lerp(_vTmpB, pouchBasisW).normalize();
    } else if (boltBasisW > 0.001) {
      _vTmpA.set(-0.88, 0.12, 0.46).applyQuaternion(_wpnQ).normalize();
      _vTmpB.set(-0.46, -0.82, -0.34).applyQuaternion(_wpnQ).normalize();
      _palmFwdW.lerp(_vTmpA, boltBasisW).normalize();
      _palmOutW.lerp(_vTmpB, boltBasisW).normalize();
    }

    _wristTargetW
      .copy(_auxTargetW)
      .addScaledVector(_palmFwdW, -leftPalmLen * 0.48)
      .addScaledVector(_palmOutW, -0.022);
    clampTargetToArmReach(_lShoulderW, _wristTargetW, safeLeftArmReach);

    _poleW
      .copy(_lShoulderW)
      .addScaledVector(_leftW, 0.34)
      .addScaledVector(_upW, -0.44)
      .addScaledVector(_fwdW, -0.04);

    solveTwoBoneIK(
      actor.leftArmBone,
      actor.leftForeArmBone,
      actor.leftHandBone,
      _wristTargetW,
      _poleW,
      1.0,
      0.50,
      0
    );
    setHandWorldBasis(actor.leftHandBone, _palmFwdW, _palmOutW, 1.0);
  } else if (offHandWeight > 0.02) {
    activeWeaponObj.updateMatrixWorld(true);
    _auxTargetW
      .set(spec.auxGripLocal[0], spec.auxGripLocal[1], spec.auxGripLocal[2])
      .applyMatrix4(activeWeaponObj.matrixWorld);

    _palmFwdW
      .set(spec.auxHand.palmFwd[0], spec.auxHand.palmFwd[1], spec.auxHand.palmFwd[2])
      .applyQuaternion(_wpnQ)
      .normalize();
    _palmOutW
      .set(spec.auxHand.palmOut[0], spec.auxHand.palmOut[1], spec.auxHand.palmOut[2])
      .applyQuaternion(_wpnQ)
      .normalize();

    _wristTargetW
      .copy(_auxTargetW)
      .addScaledVector(_palmFwdW, -leftPalmLen * spec.auxHand.palmFwdRatio)
      .addScaledVector(_palmOutW, -spec.auxHand.palmThickness);
    clampTargetToArmReach(_lShoulderW, _wristTargetW, safeLeftArmReach);

    // Support elbow pole: natural DOWN & OUT-LEFT (never pointing straight into camera lens!)
    _poleW
      .copy(_lShoulderW)
      .addScaledVector(_leftW, isPistolMode ? 0.34 : 0.30)
      .addScaledVector(_upW, isPistolMode ? -0.42 : -0.54)
      .addScaledVector(_fwdW, isPistolMode ? 0.10 : -0.04);

    solveTwoBoneIK(
      actor.leftArmBone,
      actor.leftForeArmBone,
      actor.leftHandBone,
      _wristTargetW,
      _poleW,
      offHandWeight,
      0.52,
      0
    );
    setHandWorldBasis(actor.leftHandBone, _palmFwdW, _palmOutW, offHandWeight);
  }

  // 3g. Apply ALL 30 articulated finger bones (15 Main Hand + 15 Auxiliary Hand) + live trigger curl/discipline!
  // Distant mobile AI soldiers (>14m) skip sub-centimeter finger bone updates to save CPU/skinning overhead.
  if (!loco?.skipFingers) {
    applyHandFingerPreset(rig.rightHand, spec.mainFingers, 1.0);
    if (isFirearmReload || sprintCarry >= 0.25 || holsterBlend > 0.04) {
      // Trigger discipline: straighten right Index1-3 cleanly along receiver/frame outside trigger guard
      applyChainCurl(rig.rightHand.index, 6, 8, 4, 1.0);
    } else if (loco?.isFiring) {
      // Crisp trigger pull onto trigger shoe on live fire
      const idx1 = isPistolMode ? 40 : 44;
      const idx2 = isPistolMode ? 62 : 68;
      const idx3 = isPistolMode ? 40 : 44;
      applyChainCurl(rig.rightHand.index, idx1, idx2, idx3, 1.0);
    }
    if (isFirearmReload) {
      const leftPreset: FingerPresetId =
        rp < 0.44 || (rp >= 0.56 && rp < 0.80)
          ? 'foregrip_cclamp_left'
          : rp >= 0.94
            ? spec.auxFingers
            : 'forend_cup_left';
      applyHandFingerPreset(rig.leftHand, leftPreset, 1.0);
    } else if (offHandWeight > 0.02) {
      applyHandFingerPreset(rig.leftHand, spec.auxFingers, offHandWeight);
    }
  }

  return true;
}

/**
 * Releases both hands cleanly out of firing-grip posture during Pose 07 barrier vaults when
 * the weapon is slung onto `Spine2`: LeftHand plants flat down-forward on the barrier top while
 * RightHand trails behind/outside the vest, with relaxed open fingers on both hands. Zero allocations.
 */
export function applyVaultHandsAndFingers(
  actor: RiggedActorInstance,
  wristWeight: number,
  skipFingers = false
): void {
  const rig = actor.weaponRig;
  if (wristWeight > 0.001 && (actor.leftHandBone || actor.rightHandBone)) {
    actor.root.updateMatrixWorld(true);
    actor.root.getWorldQuaternion(_rootWorldQ);
    _leftW.set(1, 0, 0).applyQuaternion(_rootWorldQ).normalize();
    _upW.set(0, 1, 0).applyQuaternion(_rootWorldQ).normalize();
    _fwdW.set(0, 0, 1).applyQuaternion(_rootWorldQ).normalize();

    if (actor.leftHandBone) {
      _palmFwdW
        .set(0, 0, 0)
        .addScaledVector(_leftW, 0.12)
        .addScaledVector(_upW, -0.52)
        .addScaledVector(_fwdW, 0.85)
        .normalize();
      _palmOutW.copy(_upW).negate();
      setHandWorldBasis(actor.leftHandBone, _palmFwdW, _palmOutW, wristWeight);
    }

    if (actor.rightHandBone) {
      _palmFwdW
        .set(0, 0, 0)
        .addScaledVector(_leftW, -0.36)
        .addScaledVector(_upW, -0.45)
        .addScaledVector(_fwdW, -0.82)
        .normalize();
      _palmOutW.copy(_leftW);
      setHandWorldBasis(actor.rightHandBone, _palmFwdW, _palmOutW, wristWeight);
    }
  }

  if (rig && !skipFingers) {
    applyHandFingerPreset(rig.leftHand, 'relaxed_open_left', 1.0);
    applyHandFingerPreset(rig.rightHand, 'relaxed_open_right', 1.0);
  }
}
