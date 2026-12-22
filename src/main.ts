import './styles.css';
import * as THREE from 'three';
import {
  loadGearBuffs,
  saveGearBuffs,
  type GearBuffSelection
} from './config/buffs';
import { type SurvivorId } from './config/characters';
import {
  HUMAN_SPECS,
  ZOMBIE_SPECS,
  type HumanClassId,
  type ZombieCategoryId
} from './config/enemies';
import type { FpsCapOption, ThermalPreset, ThermalPresetId } from './config/thermalPresets';
import type { WeaponId } from './config/weapons';
import { ALL_VOICE_CLIP_IDS } from './data/voiceManifest';
import { AssetLoader, type RiggedActorInstance } from './engine/AssetLoader';
import {
  AudioManager,
  type AudioWeaponId,
  type VoiceClipId,
  type VoiceRole
} from './engine/AudioManager';
import { NavMeshManager } from './engine/NavMeshManager';
import { CameraFrustumCuller } from './engine/CameraFrustumCuller';
import { VFXPool, type WallRaycastHit } from './engine/ObjectPool';
import { PhysicsWorld, type StaticRaycastHit } from './engine/PhysicsWorld';
import { RendererManager, type SetPresetOptions } from './engine/RendererManager';
import { clearTrackedMaterials } from './engine/TSLOcclusion';
import {
  AIDirector,
  type ActiveWaypoint,
  type BranchingEndingId,
  type CombatPowerUpKind,
  type DirectorStateView,
  type GameModeId,
  type InteractablePrompt
} from './gameplay/AIDirector';
import { CameraController, type CameraModeId } from './gameplay/CameraController';
import { CinematicDirector, type CinematicKind } from './gameplay/CinematicDirector';
import { FactionMatrix } from './gameplay/FactionMatrix';
import { HumanSquadManager } from './gameplay/HumanSquadAI';
import { PlayerController, type AimAssistLevel } from './gameplay/PlayerController';
import { ZombieManager } from './gameplay/ZombieAI';
import { UnifiedInput } from './input/UnifiedInput';
import type { TouchVisibilityMode } from './input/TouchControls';
import type { HudPresetId } from './ui/CustomHudEditor';
import {
  GameHUD,
  type CinematicOverlayState,
  type CombatHUDUpdateOptions
} from './ui/HUD';
import { CircularMinimap } from './ui/Minimap';
import { PoseLab, type PoseLabAngleId, type PoseLabPoseId } from './ui/PoseLab';
import { buildArena, getArenaMeta, type ArenaData, type ArenaId } from './world/ArenaRegistry';
import {
  getTrackedPhysicalMaterialCount,
  setArenaQualityUniforms,
  updateArenaWetnessUniforms
} from './world/ArenaMaterials';
import { setChopperCabinLightBudget } from './world/PropGeometry';

type AppState = 'start' | 'deploy' | 'playing' | 'paused' | 'poselab';

export interface FPDebugBossInfo {
  id: string;
  name: string;
  faction: string;
  hp: number;
  maxHp: number;
  phase: number;
  status: string;
}

export interface FPDebugSightNdc {
  ndcX: number;
  ndcY: number;
  fov: number;
  scopeIntensity: number;
  weaponId: WeaponId;
}

export interface FPDebugPlayerPoseDiag {
  spine2RotX: number;
  headRotX: number;
  fpsAnchorVisible: boolean;
  bowWorldHeight: number;
  isSprinting: boolean;
  isCrouching: boolean;
  slideTimer: number;
  grounded: boolean;
  speed: number;
  stamina: number;
  dead: boolean;
}

export interface FPDebugZombieActivityDiag {
  id: string;
  kind: string;
  state: string;
  pos: [number, number, number];
  hasTarget: boolean;
  hasLos: boolean;
  anim: string;
  alive: boolean;
}

export interface FPDebugHumanActivityDiag {
  id: string;
  kind: string;
  pos: [number, number, number];
  hasTarget: boolean;
  hasLos: boolean;
  anim: string;
  alive: boolean;
}

export interface FPDebugAiActivityDiag {
  zombies: FPDebugZombieActivityDiag[];
  humans: FPDebugHumanActivityDiag[];
}

export interface FPDebugStepResult {
  simTime: number;
  dc: number;
  arenaId: ArenaId;
  chapter: 1 | 2 | 3;
  hp: number;
  mag: number;
  reserve: number;
  kills: number;
  score: number;
}

export interface FPDebugAudioEvent {
  t: number;
  type: string;
  detail?: string;
}

export interface FPDebugAmmoState {
  weaponId: WeaponId;
  mag: number;
  reserve: number;
  maxReserve: number;
  isLowAmmo: boolean;
  activePickups: number;
}

export interface FPDebugAimAssistDiag {
  level: AimAssistLevel;
  active: boolean;
  pulling: boolean;
  targetName: string;
  angleDeg: number;
  pulledYawDeg: number;
  pulledPitchDeg: number;
}

export interface FPDebugMedalTestResult {
  activeMedal: string;
  activeMedalColor: string;
  comboMultiplier: number;
}

export interface FPDebugEnemyHpEntry {
  id: string;
  kind: string;
  name: string;
  faction: 'INFECTED' | 'PURGE_CORPS';
  hp: number;
  maxHp: number;
  alive: boolean;
  isBoss: boolean;
}

export type FPDebugDirectorView = Omit<DirectorStateView, 'convoyPos' | 'helipadPos' | 'radioArchive'> & {
  convoyPos: [number, number, number];
  helipadPos: [number, number, number];
  radioArchiveCount: number;
};

export interface FPDebugStats {
  fps: number;
  drawCalls: number;
  triangles: number;
  backend: string;
  arenaId: ArenaId;
  arenaName: string;
  survivorId: SurvivorId;
  cameraMode: CameraModeId;
  nightMode: boolean;
  nvgActive: boolean;
  appState: AppState;
  endingModalOpen: boolean;
  matchEnded: boolean;
  activeZombies: number;
  activeHumans: number;
  bosses: FPDebugBossInfo[];
  playerPos: [number, number, number];
  playerHp: number;
  playerMaxHp: number;
  playerArmor: number;
  flares: number;
  medkits: number;
  perkCooldown: number;
  navReady: boolean;
  navOffMeshLinks: number;
  presetId: ThermalPresetId;
  chapter: 1 | 2 | 3;
  currentZone: string;
  cinematicActive: boolean;
  transitGateUnlocked: boolean;
  hudEditorOpen: boolean;
  oneTapAdsFire: boolean;
  aimAssistLevel: AimAssistLevel;
}

export interface FPDebugCutsceneState {
  active: boolean;
  kind: CinematicKind;
  variant: string;
  eyebrow: string;
  title: string;
  subtitle: string;
  dialogueSpeaker: string;
  dialogueLine: string;
  shotLabel: string;
  progress: number;
  elapsed: number;
  duration: number;
  timeScale: number;
  musicIntensity: number;
  fadeAlpha: number;
  flashAlpha: number;
  flashColor: string;
  desaturate: number;
  skippable: boolean;
  stuntActorCount: number;
  chopperVisible: boolean;
  chopperPos: [number, number, number];
  heroVisible: boolean;
  heroPos: [number, number, number];
  heroAction: string;
}

export interface FPDebugHolsterState {
  isHolstered: boolean;
  holsterBlend: number;
  fragCount: number;
  maxFragCount: number;
  smokeCount: number;
  maxSmokeCount: number;
  throwingGrenade: boolean;
}

export interface FPDebugOpenWorldStatus {
  isOpenWorld: boolean;
  arenaId: ArenaId;
  mode: GameModeId;
  activeDistricts: string[];
  activeDistrictCount: number;
  totalDistricts: number;
  horizonDistricts: string[];
  poisDiscovered: number;
  poisTotal: number;
  contractsDone: number;
  contractsTotal: number;
  navMeshReady: boolean;
  drawCalls: number;
  worldMapOpen: boolean;
  customWaypoint: [number, number] | null;
  playerPos: [number, number, number];
  currentZone: string;
  presetId: ThermalPresetId;
  fpsCap: FpsCapOption;
  effectiveDpr: number;
  shadowMapSize: number;
  shadowDistance: number;
  staticShadowCache: boolean;
  postFxEnabled: boolean;
  bloomEnabled: boolean;
  bloomThreshold: number;
  bloomStrength: number;
  hdriTier: '1k' | '4k';
  activeHdri: string;
  farPlane: number;
  skylineRadius: number;
  fogDensity: number;
  activePointLights: number;
  pointLightBudget: number;
  maxAnisotropy: number;
  wetClearcoatScale: number;
  meshPhysicalCount: number;
  maxDecals: number;
  maxZombies: number;
  maxHumans: number;
  isSoftwareRasterizer: boolean;
  gpuRenderer: string;
  theaterLzCount: number;
  playerGroundedDiff: number;
  waterLevelY: number | null;
}

export interface FPDebugHeliTransitStatus {
  active: boolean;
  kind: string | null;
  chopperPos: [number, number, number] | null;
  lzs: Array<{ id: string; code: string; x: number; y: number; z: number }>;
}

export interface FPDebugAPI {
  getStats: () => FPDebugStats;
  getOpenWorldStatus: () => FPDebugOpenWorldStatus;
  getTheaterLzs: () => Array<{ id: string; code: string; name: string; biome: string; x: number; y: number; z: number }>;
  getHeliTransitStatus: () => FPDebugHeliTransitStatus;
  flyToLz: (lzId: string) => boolean;
  setWorldMapOpen: (open?: boolean) => boolean;
  toggleWorldMap: (open?: boolean) => boolean;
  setCustomWaypoint: (x: number, z: number) => [number, number];
  clearCustomWaypoint: () => void;
  selectArena: (id: ArenaId) => Promise<void>;
  selectSurvivor: (id: SurvivorId) => Promise<void>;
  deploy: (mode?: GameModeId) => Promise<void>;
  setCameraMode: (mode: CameraModeId) => void;
  setNightMode: (night: boolean) => Promise<void>;
  setTurntableAngle: (rad: number | null) => void;
  togglePause: (open?: boolean) => void;
  triggerFire: () => void;
  triggerPerk: () => void;
  triggerFlare: () => void;
  toggleHolster: () => boolean;
  throwFrag: () => boolean;
  throwSmoke: () => boolean;
  getHolsterState: () => FPDebugHolsterState;
  skipCinematic: () => boolean;
  triggerCutscene: (
    kind: CinematicKind,
    chapterOrEnding?: 1 | 2 | 3 | BranchingEndingId | ArenaId | string
  ) => Promise<void>;
  getCutsceneState: () => FPDebugCutsceneState;
  openHudEditor: (open: boolean) => void;
  applyHudPreset: (preset: '2thumb' | '3finger' | '4finger' | '4claw') => void;
  triggerInteract: () => boolean;
  triggerChapterTransit: (arenaId: ArenaId) => void;
  setAds: (on: boolean) => void;
  selectWeaponSlot: (slot: 0 | 1) => void;
  triggerReload: () => void;
  triggerMelee: () => void;
  triggerSlide: () => void;
  getNearbyInteractable: () => InteractablePrompt | null;
  teleportPlayer: (x: number, z: number) => void;
  getSightNdc: () => FPDebugSightNdc;
  getPlayerPoseDiag: () => FPDebugPlayerPoseDiag;
  getAiActivityDiag: () => FPDebugAiActivityDiag;
  simulateHitFrom: (worldX: number, worldZ: number, kind?: 'bullet' | 'acid' | 'blast') => void;
  getActiveWaypoint: () => ActiveWaypoint | null;
  playWeaponSfx: (weaponId: AudioWeaponId) => void;
  triggerVoiceTest: (line?: string, role?: VoiceRole) => { voiceEnabled: boolean; eventCount: number };
  setFixedStepMode: (enabled: boolean) => void;
  stepFrame: (dtSec?: number) => FPDebugStepResult;
  setLookAngles: (yaw: number, pitch: number) => void;
  setVirtualMove: (x: number, y: number, sprint?: boolean, crouch?: boolean) => void;
  setVirtualFire: (firing: boolean) => void;
  aimAtNearestEnemy: (leadY?: number) => boolean;
  getSimAudioEvents: () => FPDebugAudioEvent[];
  clearSimAudioEvents: () => void;
  setThermalPreset: (id: ThermalPresetId | string) => void;
  setFpsCap: (fps: FpsCapOption | number) => void;
  getAmmoState: () => FPDebugAmmoState;
  setGearBuffs: (next: Partial<GearBuffSelection>, preserveVitals?: boolean) => GearBuffSelection;
  getGearBuffs: () => GearBuffSelection;
  getAimAssistDiag: () => FPDebugAimAssistDiag;
  getVoiceManifestCount: () => number;
  grantPowerUp: (kind?: CombatPowerUpKind) => void;
  upgradeOverclock: () => 0 | 1 | 2;
  triggerMedalTest: (
    countOrLabel?: number | string,
    opts?: { isHeadshot?: boolean; isBoss?: boolean; isSlideKill?: boolean }
  ) => FPDebugMedalTestResult;
  getDirectorView: () => FPDebugDirectorView;
  getEnemyHpList: () => FPDebugEnemyHpEntry[];
}

declare global {
  interface Window {
    __FP_DEBUG__?: FPDebugAPI;
    __FALSE_POSITIVE__?: Record<string, unknown>;
  }
}

async function bootstrap(): Promise<void> {
  const viewport = document.getElementById('viewport')!;

  // 1. Core 4-Tier Realistic WebGPU / WebGL2 Renderer + Atmosphere
  //    RendererManager.init() resolves ?quality= > fp_quality_tier_v2 > live GPU auto-detect cleanly.
  const rendererMgr = new RendererManager(viewport);
  await rendererMgr.init();
  document.body.classList.toggle('is-mobile', rendererMgr.isMobileDevice);

  const assets = new AssetLoader(rendererMgr.renderer);
  await assets.initMeshopt();

  // 2. Rapier WASM Physics + three-mesh-bvh + NavCat + Pooled VFX + Spatial Audio + Faction Matrix + Input
  const physics = new PhysicsWorld();
  await physics.init();

  const nav = new NavMeshManager();
  const vfx = new VFXPool(rendererMgr.scene, rendererMgr.isMobileDevice);
  const audio = new AudioManager();

  // Deterministic fixed-step video-capture state & audio event log (strictly gated behind fixedStepMode -> zero live overhead!)
  let fixedStepMode = false;
  let fixedSimTime = 0;
  let inSoldierBarkCall = false;
  const simAudioEvents: FPDebugAudioEvent[] = [];

  function pushSimAudioEvent(type: string, detail?: string): void {
    const t = Number(fixedSimTime.toFixed(4));
    if (detail !== undefined) {
      simAudioEvents.push({ t, type, detail });
    } else {
      simAudioEvents.push({ t, type });
    }
  }

  // Wrap AudioManager playback hooks once at boot so fixed-step video capture logs EVERY Edge TTS clip & combat SFX with exact simTime
  const rawPlayVoiceClip = audio.playVoiceClip.bind(audio);
  audio.playVoiceClip = (clipId, options) => {
    if (fixedStepMode && !inSoldierBarkCall && audio.isVoiceEnabled()) {
      pushSimAudioEvent('voice', clipId);
    }
    return rawPlayVoiceClip(clipId, options);
  };

  const rawPlayWeaponFire = audio.playWeaponFire.bind(audio);
  audio.playWeaponFire = (weaponId, volumeScale, sourcePos) => {
    if (fixedStepMode && audio.combatAudioEnabled) {
      pushSimAudioEvent('weapon_fire', weaponId);
    }
    return rawPlayWeaponFire(weaponId, volumeScale, sourcePos);
  };

  const rawPlayZombieVocal = audio.playZombieVocal.bind(audio);
  audio.playZombieVocal = (kind = 'attack_snarl', sourcePos) => {
    if (fixedStepMode) {
      pushSimAudioEvent('zombie_vocal', kind);
    }
    return rawPlayZombieVocal(kind, sourcePos);
  };

  const rawPlaySoldierBark = audio.playSoldierBark.bind(audio);
  audio.playSoldierBark = (event, sourcePos) => {
    if (fixedStepMode && audio.combatAudioEnabled) {
      pushSimAudioEvent('soldier_bark', event);
    }
    inSoldierBarkCall = true;
    try {
      return rawPlaySoldierBark(event, sourcePos);
    } finally {
      inSoldierBarkCall = false;
    }
  };

  const rawPlayExplosion = audio.playExplosion.bind(audio);
  audio.playExplosion = (sourcePos, volumeScale) => {
    if (fixedStepMode) {
      pushSimAudioEvent('explosion');
    }
    return rawPlayExplosion(sourcePos, volumeScale);
  };

  const rawPlayBarrelExplosion = audio.playBarrelExplosion.bind(audio);
  audio.playBarrelExplosion = (sourcePos) => {
    if (fixedStepMode) {
      pushSimAudioEvent('barrel_explosion');
    }
    return rawPlayBarrelExplosion(sourcePos);
  };

  const rawPlayChopperPulse = audio.playChopperPulse.bind(audio);
  audio.playChopperPulse = (sourcePos, maxDistM) => {
    if (fixedStepMode) {
      pushSimAudioEvent('chopper');
    }
    return rawPlayChopperPulse(sourcePos, maxDistM);
  };

  const rawPlayPickup = audio.playPickup.bind(audio);
  audio.playPickup = () => {
    if (fixedStepMode) {
      pushSimAudioEvent('pickup');
    }
    return rawPlayPickup();
  };

  const rawPlayReload = audio.playReload.bind(audio);
  audio.playReload = () => {
    if (fixedStepMode) {
      pushSimAudioEvent('reload');
    }
    return rawPlayReload();
  };

  const rawPlayHitMarker = audio.playHitMarker.bind(audio);
  audio.playHitMarker = (headshot = false) => {
    if (fixedStepMode) {
      pushSimAudioEvent('hit', headshot ? 'head' : 'body');
    }
    return rawPlayHitMarker(headshot);
  };

  const rawPlayKillConfirm = audio.playKillConfirm.bind(audio);
  audio.playKillConfirm = (headshot = false) => {
    if (fixedStepMode) {
      pushSimAudioEvent('kill', headshot ? 'head' : 'body');
    }
    return rawPlayKillConfirm(headshot);
  };

  const rawPlayBioScannerAlert = audio.playBioScannerAlert.bind(audio);
  audio.playBioScannerAlert = (sourcePos) => {
    if (fixedStepMode) {
      pushSimAudioEvent('scanner');
    }
    return rawPlayBioScannerAlert(sourcePos);
  };

  const rawPlayBossAlert = audio.playBossAlert.bind(audio);
  audio.playBossAlert = () => {
    if (fixedStepMode) {
      pushSimAudioEvent('boss_alert');
    }
    return rawPlayBossAlert();
  };

  const rawPlayFlareToss = audio.playFlareToss.bind(audio);
  audio.playFlareToss = (sourcePos) => {
    if (fixedStepMode) {
      pushSimAudioEvent('flare');
    }
    return rawPlayFlareToss(sourcePos);
  };

  const rawPlayAcidSplash = audio.playAcidSplash.bind(audio);
  audio.playAcidSplash = (sourcePos) => {
    if (fixedStepMode) {
      pushSimAudioEvent('acid');
    }
    return rawPlayAcidSplash(sourcePos);
  };

  const rawPlayThunder = audio.playThunder.bind(audio);
  audio.playThunder = (intensity) => {
    if (fixedStepMode) {
      pushSimAudioEvent('thunder');
    }
    return rawPlayThunder(intensity);
  };

  const rawPlayShieldRicochet = audio.playShieldRicochet.bind(audio);
  audio.playShieldRicochet = (sourcePos) => {
    if (fixedStepMode) {
      pushSimAudioEvent('ricochet');
    }
    return rawPlayShieldRicochet(sourcePos);
  };

  const rawPlayShockZap = audio.playShockZap.bind(audio);
  audio.playShockZap = (sourcePos) => {
    if (fixedStepMode) {
      pushSimAudioEvent('shock');
    }
    return rawPlayShockZap(sourcePos);
  };

  const rawPlayBowDraw = audio.playBowDraw.bind(audio);
  audio.playBowDraw = () => {
    if (fixedStepMode) {
      pushSimAudioEvent('bow_draw');
    }
    return rawPlayBowDraw();
  };

  const rawPlayFootstep = audio.playFootstep.bind(audio);
  audio.playFootstep = (surface, sprinting) => {
    if (fixedStepMode) {
      pushSimAudioEvent('footstep', sprinting ? `${surface}_sprint` : surface);
    }
    return rawPlayFootstep(surface, sprinting);
  };

  const rawPlayCinematicStinger = audio.playCinematicStinger.bind(audio);
  audio.playCinematicStinger = (kind) => {
    if (fixedStepMode) {
      pushSimAudioEvent('cinematic_stinger', kind);
    }
    return rawPlayCinematicStinger(kind);
  };

  let voicePreloadSeq = 0;
  let voicePreloadTimer: number | null = null;
  function preloadCoreVoiceClips(survivorId: SurvivorId): void {
    if (!audio.isUnlocked()) return;
    const seq = ++voicePreloadSeq;
    if (voicePreloadTimer !== null) {
      window.clearTimeout(voicePreloadTimer);
      voicePreloadTimer = null;
    }

    // Immediately warm the opening Chapter 1 cutscene clips so Ch1 starts with instant vocal punch
    audio.preloadVoiceClips(['cutscene_breach_voss', `${survivorId}_ch1`, 'voss_ch1']);

    const deferredClips: VoiceClipId[] = [
      'cutscene_convoy_voss',
      'cutscene_foundry_warden',
      'cutscene_skyhook_pilot',
      'cutscene_rescue_clara',
      `${survivorId}_ch2`,
      `${survivorId}_ch3`,
      `${survivorId}_stake`,
      'voss_ch2',
      'voss_ch3',
      'voss_vault_open',
      'voss_fp01_secured',
      'pilot_inbound',
      'pilot_touchdown',
      'aegis_gate_open',
      'aegis_scanner_alert'
    ];
    let idx = 0;
    const stepQueue = (): void => {
      if (seq !== voicePreloadSeq || idx >= deferredClips.length) {
        voicePreloadTimer = null;
        return;
      }
      audio.preloadVoiceClips([deferredClips[idx++]]);
      if (idx < deferredClips.length) {
        voicePreloadTimer = window.setTimeout(stepQueue, 600);
      } else {
        voicePreloadTimer = null;
      }
    };
    voicePreloadTimer = window.setTimeout(stepQueue, 600);
  }

  const cinematics = new CinematicDirector(audio);
  const factions = new FactionMatrix();
  const input = new UnifiedInput(rendererMgr.renderer.domElement);

  const cameraCtrl = new CameraController(window.innerWidth / Math.max(1, window.innerHeight));
  rendererMgr.scene.add(cameraCtrl.perspCamera);
  cameraCtrl.setMode('tps');

  // 3. Player Controller (6 Realistic Survivors), Pooled Zombies (<=18), Pooled Purge Corps (<=8)
  const player = new PlayerController(rendererMgr.scene, assets, audio, vfx, factions, cameraCtrl, 'marcus');
  player.syncVisibilityForCamera('tps');
  input.touch.setCameraMode('tps');
  const zombies = new ZombieManager(rendererMgr.scene, assets, audio, vfx, factions, nav);
  const humans = new HumanSquadManager(rendererMgr.scene, assets, audio, vfx, factions, nav);

  cinematics.setSceneContext({
    scene: rendererMgr.scene,
    player,
    assets,
    vfx,
    audio,
    getArena: () => activeArena
  });

  // Enforce UHD actor caps cleanly (desktop: 18Z/8H, mobile: 12Z/6H)
  let desiredSandboxZombies = 12;
  let desiredSandboxHumans = 6;
  let pendingZombieSpawns = 0;
  let pendingHumanSpawns = 0;

  function trimExcessZombies(maxAllowed: number, nearPos: THREE.Vector3): void {
    while (zombies.activeCount > maxAllowed) {
      let victimIdx = -1;
      let bestScore = -1;
      for (let i = 0; i < zombies.agents.length; i++) {
        const a = zombies.agents[i];
        if (!a.alive || a.spec.isBoss) continue;
        const dx = a.position.x - nearPos.x;
        const dz = a.position.z - nearPos.z;
        const score = dx * dx + dz * dz + (a.spec.id === 'shambler' ? 100000 : 0);
        if (score > bestScore) {
          bestScore = score;
          victimIdx = i;
        }
      }
      if (victimIdx < 0) break;
      const victim = zombies.agents[victimIdx];
      factions.unregisterActor(victim.actor);
      rendererMgr.scene.remove(victim.rigged.root);
      assets.disposeObjectHierarchy(victim.rigged.root, victim.rigged.mixer);
      zombies.agents.splice(victimIdx, 1);
    }
  }

  function trimExcessHumans(maxAllowed: number, nearPos: THREE.Vector3): void {
    while (humans.activeCount > maxAllowed) {
      let victimIdx = -1;
      let bestScore = -1;
      for (let i = 0; i < humans.agents.length; i++) {
        const a = humans.agents[i];
        if (!a.alive || a.spec.isBoss) continue;
        const dx = a.position.x - nearPos.x;
        const dz = a.position.z - nearPos.z;
        const score = dx * dx + dz * dz + (a.isPerchedSniper ? 0 : 25000);
        if (score > bestScore) {
          bestScore = score;
          victimIdx = i;
        }
      }
      if (victimIdx < 0) break;
      const victim = humans.agents[victimIdx];
      factions.unregisterActor(victim.actor);
      if (victim.laserLine) {
        if (victim.laserLine.parent) victim.laserLine.parent.remove(victim.laserLine);
        if (!victim.laserLine.geometry.userData?.sharedGeometry) {
          victim.laserLine.geometry.dispose();
        }
        const laserMat = victim.laserLine.material as THREE.Material;
        if (!laserMat.userData?.sharedMaterial) {
          laserMat.dispose();
        }
      }
      rendererMgr.scene.remove(victim.rigged.root);
      assets.disposeObjectHierarchy(victim.rigged.root, victim.rigged.mixer);
      humans.agents.splice(victimIdx, 1);
    }
  }

  const rawZombieSpawn = zombies.spawn.bind(zombies);
  zombies.spawn = async (category, pos, forceRecycleIfFull = false) => {
    const presetMaxZ = rendererMgr.getActivePreset().maxZombies;
    const maxZ = rendererMgr.isMobileDevice ? Math.min(presetMaxZ, 12) : presetMaxZ;
    const isBoss = category === 'specimen0';
    if (zombies.activeCount + pendingZombieSpawns >= maxZ) {
      if (isBoss || forceRecycleIfFull) {
        trimExcessZombies(Math.max(0, maxZ - 1), pos);
      } else {
        return null;
      }
    }
    pendingZombieSpawns++;
    try {
      const spawned = await rawZombieSpawn(category, pos, forceRecycleIfFull);
      const livePresetZ = rendererMgr.getActivePreset().maxZombies;
      const liveMaxZ = rendererMgr.isMobileDevice ? Math.min(livePresetZ, 12) : livePresetZ;
      if (spawned && !isBoss && zombies.activeCount > liveMaxZ) {
        trimExcessZombies(liveMaxZ, player.position);
      }
      return spawned;
    } finally {
      pendingZombieSpawns = Math.max(0, pendingZombieSpawns - 1);
    }
  };

  const rawHumanSpawn = humans.spawn.bind(humans);
  humans.spawn = async (classId, pos, isPerchedSniper = false) => {
    const presetMaxH = rendererMgr.getActivePreset().maxHumans;
    const maxH = rendererMgr.isMobileDevice ? Math.min(presetMaxH, 6) : presetMaxH;
    const isBoss = classId === 'warden';
    if (humans.activeCount + pendingHumanSpawns >= maxH) {
      if (isBoss) {
        trimExcessHumans(Math.max(0, maxH - 1), pos);
      } else {
        return null;
      }
    }
    pendingHumanSpawns++;
    try {
      const spawned = await rawHumanSpawn(classId, pos, isPerchedSniper);
      const livePresetH = rendererMgr.getActivePreset().maxHumans;
      const liveMaxH = rendererMgr.isMobileDevice ? Math.min(livePresetH, 6) : livePresetH;
      if (spawned && !isBoss && humans.activeCount > liveMaxH) {
        trimExcessHumans(liveMaxH, player.position);
      }
      return spawned;
    } finally {
      pendingHumanSpawns = Math.max(0, pendingHumanSpawns - 1);
    }
  };

  // Default 1-Tap ADS Fire strictly from active device unless explicitly toggled in Settings
  player.oneTapAdsFire = input.activeDevice === 'touch';
  let oneTapAdsUserToggled = false;
  let lastSyncedOneTapAds = player.oneTapAdsFire;

  // Persistent list of idle VFX/beam objects temporarily revealed during shader prewarm (0 mid-combat shader compiles!)
  const prewarmObjects: THREE.Object3D[] = [...vfx.getOwnedMeshes(), player.flashlightBeamMesh];
  function prewarmSceneShaders(cam: THREE.Camera): void {
    player.syncFlashlightState(nightStorm);
    rendererMgr.prewarmShaders(cam, prewarmObjects);
  }

  // Zero-allocation persistent scratch buffers for per-frame simulation, waypoints, raycasting & QA hooks
  const _camForward = new THREE.Vector3(0, 0, -1);
  const _flashPos = new THREE.Vector3();
  const _flashDir = new THREE.Vector3(0, 0, 1);
  const _arenaCenter = new THREE.Vector3(0, 0, 0);
  const _cullFrustum = new THREE.Frustum();
  const _cullProjMatrix = new THREE.Matrix4();
  const _cullSphere = new THREE.Sphere();
  const _wpWorld = new THREE.Vector3();
  const _wpCam = new THREE.Vector3();
  const _wpNdc = new THREE.Vector3();
  const _sightTmp = new THREE.Vector3();
  const _simHitTmp = new THREE.Vector3();
  const _aimEyeTmp = new THREE.Vector3();
  const _aimTargetTmp = new THREE.Vector3();
  const _bowBoxTmp = new THREE.Box3();
  const _suppressSpherePos = new THREE.Vector3();
  const _enemyGrenadePosTmp = new THREE.Vector3();
  const _fragKnockDirTmp = new THREE.Vector3();
  const _minimapOverlays: {
    smokeClouds: ReadonlyArray<{
      active: boolean;
      x: number;
      z: number;
      radius: number;
      remainingSec: number;
      durationSec: number;
    }> | null;
    enemyGrenadePos: THREE.Vector3 | null;
  } = {
    smokeClouds: null,
    enemyGrenadePos: null
  };
  const turntableOrigin = new THREE.Vector3();
  const noopCutsceneFlareSound = (): void => {};
  const noopCutsceneLureDetonate = (): void => {};
  const _transitHoldOverlay: CinematicOverlayState = {
    active: true,
    kind: 'gate_transit',
    eyebrow: 'SECTOR TRANSIT GATE · LOADING',
    title: 'ENTERING NEXT SECTOR',
    subtitle: '',
    dialogueSpeaker: '',
    dialogueLine: '',
    progress: 1,
    fadeAlpha: 1,
    flashAlpha: 0,
    desaturate: 0,
    skippable: false
  };

  const _vfxStaticHit: StaticRaycastHit = {
    hit: false,
    distance: 0,
    point: new THREE.Vector3(),
    normal: new THREE.Vector3(0, 1, 0),
    mesh: null
  };
  const _vfxWallHitOut: WallRaycastHit = {
    distance: 0,
    normal: _vfxStaticHit.normal
  };
  const vfxWallRaycastFn = (
    origin: THREE.Vector3,
    dir: THREE.Vector3,
    maxDist: number
  ): WallRaycastHit | null => {
    if (physics.raycastStaticDetailed(origin, dir, maxDist, _vfxStaticHit)) {
      _vfxWallHitOut.distance = _vfxStaticHit.distance;
      return _vfxWallHitOut;
    }
    return null;
  };

  // App, arena, lighting, cinematic, HUD editor, and modal state
  let appState: AppState = 'start';
  let selectedSurvivor: SurvivorId = 'marcus';
  let selectedMode: GameModeId = 'open_world';
  let gearBuffs: GearBuffSelection = loadGearBuffs();
  player.setGearBuffs(gearBuffs, false);
  let nightStorm = false;
  let endingModalOpen = false;
  let matchEnded = false;
  let hudEditorOpen = false;
  let worldMapOpen = false;
  let suppressPauseFrame = false;
  let transitInProgress = false;
  let deployInProgress = false;
  let cinematicSessionSeq = 0;
  let debugAdsOverride: boolean | null = null;
  let turntableAngleOverride: number | null = null;
  let deployTurntableTime = 0;
  let lastPlayerSpeed = 0;
  let hitStopTimer = 0;
  let timeSec = 0;
  let cutsceneClockSec = 0;

  let activeArenaId: ArenaId = 'new_meridian';
  let activeArena!: ArenaData;
  let director!: AIDirector;
  let minimap!: CircularMinimap;
  let minimapAccumSec = 99;
  let hud: GameHUD | null = null;

  let arenaSwitchInProgress = false;
  let pendingArenaSwitch: { id: ArenaId; force: boolean; preserveLighting: boolean } | null = null;

  function applyThermalPresetBudgets(preset: ThermalPreset): void {
    setArenaQualityUniforms(preset.wetClearcoatScale);
    assets.setMaxAnisotropy(
      preset.maxAnisotropy,
      rendererMgr.scene,
      rendererMgr.isWebGPURenderer ? undefined : (rendererMgr.renderer as THREE.WebGLRenderer)
    );
    vfx.applyThermalPreset(preset.maxDecals, preset.enableFogParticles);

    const maxCombatLights = preset.maxDynamicPointLights >= 2 ? 2 : 0;
    const maxWorldLights = Math.max(0, preset.maxDynamicPointLights - maxCombatLights);
    vfx.setDynamicLightBudget(maxCombatLights);
    activeArena?.setLightBudget?.(maxWorldLights);
    setChopperCabinLightBudget(activeArena?.chopper, maxWorldLights);

    syncAtmosphereRain();

    const maxZ = rendererMgr.isMobileDevice ? Math.min(preset.maxZombies, 12) : preset.maxZombies;
    const maxH = rendererMgr.isMobileDevice ? Math.min(preset.maxHumans, 6) : preset.maxHumans;
    const crowdShadows = !rendererMgr.isMobileDevice && preset.maxDrawCallsBudget > 100;
    zombies.setMaxActiveCap(maxZ);
    humans.setMaxActiveCap(maxH);
    zombies.setCrowdShadowCasting(crowdShadows);
    humans.setCrowdShadowCasting(crowdShadows);
    director?.setThermalPresetCaps(preset);

    const cappedZ = Math.min(desiredSandboxZombies, maxZ);
    const cappedH = Math.min(desiredSandboxHumans, maxH);
    if (director) {
      director.sandboxTargetZombies = cappedZ;
      director.sandboxTargetHumans = cappedH;
    }

    const zSlider = document.getElementById('slider-zombies') as HTMLInputElement | null;
    const hSlider = document.getElementById('slider-humans') as HTMLInputElement | null;
    const zVal = document.getElementById('val-zombies');
    const hVal = document.getElementById('val-humans');
    if (zSlider) {
      zSlider.max = String(maxZ);
      zSlider.value = String(cappedZ);
    }
    if (hSlider) {
      hSlider.max = String(maxH);
      hSlider.value = String(cappedH);
    }
    if (zVal) zVal.textContent = String(cappedZ);
    if (hVal) hVal.textContent = String(cappedH);

    trimExcessZombies(maxZ, player.position);
    trimExcessHumans(maxH, player.position);

    if (
      activeArena?.worldStreamer?.setStreamDistances(
        preset.streamActivateDistM,
        preset.streamDeactivateDistM,
        player?.position.x ?? activeArena.playerSpawn.x,
        player?.position.z ?? activeArena.playerSpawn.z
      )
    ) {
      instanceCuller.markDirty();
      rendererMgr.markShadowDirty();
    }

    const farPlane = activeArena?.isOpenWorld ? preset.farPlaneOpenWorld : preset.farPlaneCompact;
    cameraCtrl.setFarPlane(farPlane);
    rendererMgr.setActiveFarPlane(farPlane);
    const worldRadius = activeArena?.isOpenWorld ? preset.skylineRadiusOpenWorld : 136;
    rendererMgr.atmosphere.setWorldRadius(worldRadius, farPlane);
    if (skylineModelsMounted) {
      instanceCuller.refreshSkylineMeshes(rendererMgr.atmosphere.getImportedSkylineMeshes());
    } else {
      instanceCuller.refreshSkylineMeshes();
    }

    if (activeArena) {
      const hdriUrl = rendererMgr.resolveHdriUrl(nightStorm, (rel) => assets.resolveUrl(rel));
      void rendererMgr.loadEnvironmentHDRI(hdriUrl, nightStorm);
    }

    hud?.setPresetUI(preset.id, preset);
    hud?.setFpsCapUI(preset.fpsCap);
    if (appState === 'paused') {
      hud?.syncPauseTelemetry(
        rendererMgr.getStats(),
        zombies.activeCount,
        humans.activeCount,
        factions.crossfireKills,
        input.activeDevice
      );
    }
  }

  function applyThermalPreset(id?: ThermalPresetId | string, options?: SetPresetOptions): void {
    rendererMgr.setPreset(id, options);
  }

  // Prime pre-mount quality budgets & wire live tier switch + Night Storm thunderclaps
  const initialThermal = rendererMgr.getActivePreset();
  setArenaQualityUniforms(initialThermal.wetClearcoatScale);
  assets.setMaxAnisotropy(initialThermal.maxAnisotropy);
  vfx.applyThermalPreset(initialThermal.maxDecals, initialThermal.enableFogParticles);
  vfx.setDynamicLightBudget(initialThermal.maxDynamicPointLights >= 2 ? 2 : 0);
  const initCrowdShadows = !rendererMgr.isMobileDevice && initialThermal.maxDrawCallsBudget > 100;
  zombies.setMaxActiveCap(rendererMgr.isMobileDevice ? Math.min(initialThermal.maxZombies, 12) : initialThermal.maxZombies);
  humans.setMaxActiveCap(rendererMgr.isMobileDevice ? Math.min(initialThermal.maxHumans, 6) : initialThermal.maxHumans);
  zombies.setCrowdShadowCasting(initCrowdShadows);
  humans.setCrowdShadowCasting(initCrowdShadows);
  rendererMgr.onPresetChange = (preset) => {
    applyThermalPresetBudgets(preset);
  };
  rendererMgr.atmosphere.onLightningFlash = (intensity) => {
    audio.playThunder(intensity);
  };

  function syncOpenWorldMenuChopperVisibility(): void {
    if (!activeArena?.isOpenWorld || !activeArena.chopper?.group) return;
    const hideForShowcase = appState === 'deploy' || appState === 'poselab';
    activeArena.chopper.group.visible = !hideForShowcase;
  }

  function setAppState(next: AppState): void {
    appState = next;
    syncOpenWorldMenuChopperVisibility();
    const isShowcase = next === 'start' || next === 'deploy';
    rendererMgr.setDeployShowcaseBoost(next === 'deploy' || next === 'poselab');
    if (next === 'deploy' || next === 'poselab') {
      rendererMgr.markShadowDirty();
    }
    player.setShowcaseMode(isShowcase);
    if (isShowcase && player.rigged) {
      assets.restorePreAimPose(player.rigged);
      if (next === 'deploy') {
        player.rigged.layeredAnim?.revive();
      }
    }
    if (next !== 'playing') {
      if (worldMapOpen) setWorldMapOpen(false);
      lastPlayerSpeed = 0;
      hud?.updateWorldWaypoint(null);
      hud?.setScopeVignette(0);
    }
  }

  // Enforce initial Start-screen showcase mode immediately so FPS anchor stays hidden from frame 0
  player.setShowcaseMode(true);

  // Serialized survivor loader so rapid deploy-menu clicks never overlap meshes
  let survivorLoadChain: Promise<void> = Promise.resolve();
  let survivorLoadSeq = 0;
  function loadSurvivorSafe(id: SurvivorId, spawnPos: THREE.Vector3): Promise<void> {
    const seq = ++survivorLoadSeq;
    const posSnap = spawnPos.clone();
    survivorLoadChain = survivorLoadChain.then(async () => {
      if (seq !== survivorLoadSeq) return;
      await player.loadSurvivor(id, posSnap);
      const isShowcase = appState === 'start' || appState === 'deploy' || appState === 'poselab';
      player.setShowcaseMode(isShowcase);
      if (showcaseEnemyRig && player.rigged) {
        player.rigged.root.visible = false;
      }
      if (appState === 'deploy' && player.rigged && !showcaseEnemyRig) {
        player.rigged.root.position.copy(turntableOrigin);
        player.rigged.root.visible = true;
        const yaw =
          turntableAngleOverride !== null
            ? turntableAngleOverride
            : -0.22 + Math.sin(deployTurntableTime * 0.55) * 0.34;
        player.rigged.root.rotation.set(0, yaw, 0);
        assets.restorePreAimPose(player.rigged);
        player.rigged.layeredAnim?.revive();
        player.rigged.layeredAnim?.update(0.016, 0, false, false, false, false, 0, 0, false);
        player.rigged.mixer.update(0.016);
        assets.applyTacticalAimPose(player.rigged, -0.04, 0, false);
      } else if (isShowcase && player.rigged) {
        assets.restorePreAimPose(player.rigged);
      } else if (player.rigged) {
        player.rigged.mixer.update(0.016);
        assets.applyTacticalAimPose(player.rigged, cameraCtrl.pitch, 0, false, 0, {
          isMeleeWeapon: Boolean(player.currentWeaponSpec.isMelee)
        });
      }
      if (appState === 'playing' || appState === 'paused') {
        hud?.updateCombatHUD(
          0,
          player,
          cameraCtrl.mode,
          player.isAdsActive,
          factions,
          zombies,
          humans,
          director,
          rendererMgr.getStats(),
          input,
          hudOptions
        );
      }
      rendererMgr.syncFastRecMaterials();
    });
    return survivorLoadChain;
  }

  let poseLabReturnState: 'deploy' | 'paused' = 'deploy';
  const savedPlayerPosForPoseLab = new THREE.Vector3();
  let savedPlayerYawForPoseLab = 0;

  let showcaseEnemyRig: RiggedActorInstance | null = null;
  let showcaseEnemyId: ZombieCategoryId | HumanClassId | null = null;
  let showcaseEnemyIsZombie = false;
  let showcaseEnemyLoadSeq = 0;

  function clearShowcaseEnemy(): void {
    showcaseEnemyLoadSeq++;
    if (showcaseEnemyRig) {
      rendererMgr.scene.remove(showcaseEnemyRig.root);
      assets.disposeObjectHierarchy(showcaseEnemyRig.root);
      showcaseEnemyRig = null;
    }
    showcaseEnemyId = null;
    showcaseEnemyIsZombie = false;
    if (player.rigged && (appState === 'poselab' || appState === 'deploy')) {
      player.rigged.root.visible = true;
    }
  }

  async function showShowcaseEnemy(id: ZombieCategoryId | HumanClassId): Promise<void> {
    const zSpec = (ZOMBIE_SPECS as Record<string, (typeof ZOMBIE_SPECS)[ZombieCategoryId]>)[id];
    const hSpec = (HUMAN_SPECS as Record<string, (typeof HUMAN_SPECS)[HumanClassId]>)[id];
    if (!zSpec && !hSpec) {
      throw new Error(`Unknown showcase enemy id: ${id}`);
    }
    if (appState !== 'poselab') {
      openPoseLab();
    }
    const seq = ++showcaseEnemyLoadSeq;
    const isZ = Boolean(zSpec);
    const modelUrl = isZ ? zSpec.modelUrl : hSpec.modelUrl;
    const gltf = await assets.loadGLTF(modelUrl);
    if (seq !== showcaseEnemyLoadSeq) return;

    if (showcaseEnemyRig) {
      rendererMgr.scene.remove(showcaseEnemyRig.root);
      assets.disposeObjectHierarchy(showcaseEnemyRig.root);
      showcaseEnemyRig = null;
    }

    const rig = isZ
      ? assets.instantiateRiggedActor(gltf, {
          tint: zSpec.bodyTint,
          emissive: 0x000000,
          emissiveIntensity: 0.0,
          scale: zSpec.scale,
          castShadow: !rendererMgr.isMobileDevice || Boolean(zSpec.isBoss),
          isZombie: true,
          archetype: zSpec.id === 'brute' || zSpec.id === 'specimen0' ? 'mutant' : 'zombie',
          stripTinySubmeshes: rendererMgr.isMobileDevice && !zSpec.isBoss,
          modelUrl
        })
      : assets.instantiateRiggedActor(gltf, {
          tint: hSpec.armorTint,
          scale: hSpec.scale,
          castShadow: !rendererMgr.isMobileDevice || Boolean(hSpec.isBoss),
          archetype: 'human',
          preserveOriginalTextures: hSpec.id === 'warden' || !rendererMgr.isMobileDevice,
          stripTinySubmeshes: rendererMgr.isMobileDevice && !hSpec.isBoss,
          modelUrl
        });
    if (isZ) {
      assets.decorateZombie(rig, zSpec);
      rig.mixer.update(0.016);
      assets.applyZombieHunchPose(rig, zSpec.id, 0.25, 0, 0);
    } else {
      assets.decorateHumanEnemy(rig, hSpec);
      rig.mixer.update(0.016);
      assets.applyTacticalAimPose(rig, -0.04, 0, false);
    }
    rig.root.position.copy(turntableOrigin);
    rig.root.rotation.set(0, 0, 0);
    rendererMgr.scene.add(rig.root);

    showcaseEnemyRig = rig;
    showcaseEnemyId = id;
    showcaseEnemyIsZombie = isZ;
    if (player.rigged) {
      player.rigged.root.visible = false;
    }
  }

  const poseLab = new PoseLab({
    onSelectHero: (id) => {
      clearShowcaseEnemy();
      selectedSurvivor = id;
      hud?.setSelectedSurvivor(id);
      void loadSurvivorSafe(id, turntableOrigin);
    },
    onClose: () => closePoseLab()
  });

  function openPoseLab(): void {
    if (appState === 'poselab') return;
    if (worldMapOpen) setWorldMapOpen(false);
    poseLabReturnState = appState === 'paused' ? 'paused' : 'deploy';
    savedPlayerPosForPoseLab.copy(player.position);
    savedPlayerYawForPoseLab = player.yaw;
    input.exitPointerLock();
    if (hud?.hudEditor.isOpen) hud.hudEditor.close(true);
    setAppState('poselab');
    document.body.classList.add('poselab-active');
    player.setShowcaseMode(true);
    poseLab.open(selectedSurvivor);
  }

  function closePoseLab(): void {
    if (appState !== 'poselab') return;
    clearShowcaseEnemy();
    poseLab.setProgressOverride(null);
    poseLab.close();
    document.body.classList.remove('poselab-active');
    if (player.rigged) {
      assets.restorePreAimPose(player.rigged);
    }
    if (poseLabReturnState === 'paused') {
      player.position.copy(savedPlayerPosForPoseLab);
      player.yaw = savedPlayerYawForPoseLab;
      player.setShowcaseMode(false);
      setAppState('paused');
      hud?.setScreen('paused');
    } else {
      deployTurntableTime = 0;
      setAppState('deploy');
      hud?.setScreen('deploy');
      player.setShowcaseMode(true);
      player.position.copy(turntableOrigin);
    }
  }

  // Interactive Full Tactical World Map Modal (M / Tab / Gamepad View / Tap Radar / #tc-map)
  const worldMapModalEl = document.getElementById('world-map-modal');
  const worldMapCanvas = document.getElementById('world-map-canvas') as HTMLCanvasElement | null;
  const worldMapTitleEl = document.getElementById('world-map-title');
  const worldMapStatusEl = document.getElementById('world-map-status');
  const worldMapPinReadoutEl = document.getElementById('world-map-pin-readout');
  const worldMapLzBarEl = document.getElementById('world-map-lz-bar');
  const worldMapLzBtns = Array.from(
    document.querySelectorAll<HTMLButtonElement>('#world-map-lz-bar .world-map-lz-btn')
  );
  const btnWorldMapClear = document.getElementById('btn-world-map-clear') as HTMLButtonElement | null;
  const btnWorldMapClose = document.getElementById('btn-world-map-close');
  const btnWorldMapCloseX = document.getElementById('btn-world-map-close-x');
  const tcMapBtn = document.getElementById('tc-map');
  const minimapWrapEl = document.getElementById('minimap-wrap');

  const _heliStreamPos = new THREE.Vector3();
  const _heliFromPadBuf = new THREE.Vector3();
  const _heliToPadBuf = new THREE.Vector3();
  let hoveredTheaterLzId: string | null = null;
  let lastWorldMapTitle = '';
  let lastWorldMapStatus = '';
  let lastWorldMapPinReadout = '';
  let lastWorldMapClearDisabled: boolean | null = null;

  function findNearestTheaterLzId(): string | null {
    const lzs = activeArena?.theaterLzs;
    if (!lzs || lzs.length === 0) return null;
    let bestId = lzs[0].id;
    let bestDistSq = Infinity;
    for (let i = 0; i < lzs.length; i++) {
      const lz = lzs[i];
      const dx = lz.pos.x - player.position.x;
      const dz = lz.pos.z - player.position.z;
      const dSq = dx * dx + dz * dz;
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        bestId = lz.id;
      }
    }
    return bestId;
  }

  function syncWorldMapLzBar(nearestId: string | null): void {
    const lzs = activeArena?.theaterLzs;
    const hasLzs = Boolean(lzs && lzs.length > 0);
    if (worldMapLzBarEl) {
      worldMapLzBarEl.classList.toggle('hidden', !hasLzs);
    }
    if (!hasLzs) return;
    for (let i = 0; i < worldMapLzBtns.length; i++) {
      const btn = worldMapLzBtns[i];
      const lzId = btn.dataset.lzId ?? '';
      btn.classList.toggle('current', lzId === nearestId);
      btn.classList.toggle('hovered', lzId === hoveredTheaterLzId);
    }
  }

  function syncWorldMapReadout(): void {
    if (!activeArena || !director) return;
    if (worldMapTitleEl) {
      const nextTitle = `${activeArena.name.toUpperCase()} · TACTICAL MAP`;
      if (nextTitle !== lastWorldMapTitle) {
        lastWorldMapTitle = nextTitle;
        worldMapTitleEl.textContent = nextTitle;
      }
    }
    if (worldMapStatusEl) {
      let nextStatus: string;
      if (activeArena.isOpenWorld) {
        const activeD = activeArena.worldStreamer?.getActiveDistrictCount() ?? 0;
        const totalD = activeArena.worldStreamer?.getDistrictCount() ?? 6;
        nextStatus = `POIs ${director.view.poisDiscovered}/${director.view.poisTotal} · CONTRACTS ${director.view.contractsDone}/${director.view.contractsTotal} · ACTIVE DISTRICTS ${activeD}/${totalD}`;
      } else {
        const zn = director.currentZone?.name ?? activeArena.name;
        nextStatus = `${zn.toUpperCase()} · SCORE ${director.view.score}`;
      }
      if (nextStatus !== lastWorldMapStatus) {
        lastWorldMapStatus = nextStatus;
        worldMapStatusEl.textContent = nextStatus;
      }
    }
    const cw = director.customWaypoint;
    if (worldMapPinReadoutEl) {
      const hasLzs = Boolean(activeArena.theaterLzs && activeArena.theaterLzs.length > 0);
      const nextPinReadout = cw
        ? `(${Math.round(cw.x)}, ${Math.round(cw.z)}) · ${Math.round(
            Math.hypot(cw.x - player.position.x, cw.z - player.position.z)
          )}m`
        : hasLzs
        ? 'CLICK LZ TO FLY · CLICK MAP TO PIN'
        : 'CLICK / TAP MAP TO PIN WAYPOINT';
      if (nextPinReadout !== lastWorldMapPinReadout) {
        lastWorldMapPinReadout = nextPinReadout;
        worldMapPinReadoutEl.textContent = nextPinReadout;
      }
    }
    if (btnWorldMapClear) {
      const nextDisabled = !cw;
      if (nextDisabled !== lastWorldMapClearDisabled) {
        lastWorldMapClearDisabled = nextDisabled;
        btnWorldMapClear.disabled = nextDisabled;
      }
    }
    syncWorldMapLzBar(findNearestTheaterLzId());
  }

  function renderWorldMapNow(): void {
    if (!worldMapCanvas || !minimap || !director) return;
    minimap.renderFullWorldMap(
      worldMapCanvas,
      player,
      factions,
      director,
      timeSec,
      hoveredTheaterLzId,
      findNearestTheaterLzId()
    );
    syncWorldMapReadout();
  }

  function startHeliTransit(lzId: string): boolean {
    const lzs = activeArena?.theaterLzs;
    if (!lzs || lzs.length === 0) return false;
    if (
      appState !== 'playing' ||
      transitInProgress ||
      cinematics.isActive() ||
      endingModalOpen ||
      matchEnded ||
      deployInProgress ||
      hudEditorOpen
    ) {
      return false;
    }
    const toLz = lzs.find((item) => item.id === lzId);
    if (!toLz) return false;

    let fromLz = lzs[0];
    let bestDistSq = Infinity;
    for (let i = 0; i < lzs.length; i++) {
      const item = lzs[i];
      const dx = item.pos.x - player.position.x;
      const dz = item.pos.z - player.position.z;
      const dSq = dx * dx + dz * dz;
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        fromLz = item;
      }
    }

    const distToDest = Math.hypot(toLz.pos.x - player.position.x, toLz.pos.z - player.position.z);
    if (distToDest < 8.0) {
      hud?.showMilestoneBanner('UH-60 STANDBY', `ALREADY AT ${toLz.code}`, '#b5382e');
      return false;
    }

    hoveredTheaterLzId = null;
    setWorldMapOpen(false);
    input.exitPointerLock();
    input.resetTransientStates();
    hud?.setInteractPrompt(null);
    hud?.updateWorldWaypoint(null);
    hud?.setScopeVignette(0);
    hud?.hideMilestoneBanner();

    _heliFromPadBuf.copy(fromLz.pos);
    _heliToPadBuf.copy(toLz.pos);
    const destX = toLz.pos.x;
    const destZ = toLz.pos.z;
    const session = ++cinematicSessionSeq;

    cameraCtrl.setExternalCameraMode(true);
    audio.setPaused(false);
    const arrivalClipMap: Record<string, string> = {
      lz_alpha: 'ow_lz_alpha',
      lz_echo: 'ow_lz_echo',
      lz_valkyrie: 'ow_lz_valkyrie',
      lz_apex: 'ow_lz_apex',
      lz_bravo: 'ow_lz_bravo',
      lz_whiskey: 'ow_lz_whiskey'
    };
    const arrivalClipId = arrivalClipMap[toLz.id];
    const started = cinematics.playHeliTransit({
      fromPad: _heliFromPadBuf,
      toPad: _heliToPadBuf,
      fromLabel: fromLz.code,
      toLabel: toLz.code,
      getGroundHeight: activeArena.getGroundHeight,
      onProgress: (worldPos) => {
        if (activeArena.worldStreamer?.update(worldPos.x, worldPos.z)) {
          instanceCuller.markDirty();
        }
      },
      onArrive: () => {
        if (session !== cinematicSessionSeq) return;
        cameraCtrl.setExternalCameraMode(false);
        hud?.updateCinematic(null);
        fpDebugApi.teleportPlayer(destX, destZ);
        if (activeArena.worldStreamer) {
          activeArena.worldStreamer.update(destX, destZ, true);
          instanceCuller.markDirty();
        }
        rendererMgr.markShadowDirty();
        player.syncVisibilityForCamera(cameraCtrl.mode);
        input.resetTransientStates();
        if (arrivalClipId) {
          void audio.playVoiceClip(arrivalClipId as import('./data/voiceManifest').VoiceClipId, { interrupt: false });
        }
        if (
          appState === 'playing' &&
          !endingModalOpen &&
          !matchEnded &&
          !hudEditorOpen &&
          input.activeDevice === 'kbm' &&
          (cameraCtrl.mode === 'fps' || cameraCtrl.mode === 'tps')
        ) {
          input.requestPointerLockSafe();
        }
      }
    });
    if (started) {
      void audio.playVoiceClip('heli_boarding', { interrupt: true });
    }
    if (!started) {
      cameraCtrl.setExternalCameraMode(false);
      hud?.updateCinematic(null);
      return false;
    }
    cinematics.update(0, cameraCtrl.perspCamera);
    hud?.updateCinematic(cinematics.state);
    return true;
  }

  function setWorldMapOpen(open: boolean): boolean {
    if (open) {
      if (
        appState !== 'playing' ||
        cinematics.isActive() ||
        transitInProgress ||
        hudEditorOpen ||
        endingModalOpen ||
        matchEnded ||
        deployInProgress
      ) {
        return false;
      }
      // Set worldMapOpen BEFORE exitPointerLock() so setOnPointerUnlock never opens Pause!
      worldMapOpen = true;
      worldMapModalEl?.classList.add('visible');
      tcMapBtn?.classList.add('active');
      hud?.updateWorldWaypoint(null);
      hud?.setInteractPrompt(null);
      input.setInteractPromptActive(false);
      input.exitPointerLock();
      input.resetTransientStates();
      renderWorldMapNow();
      return true;
    }

    if (!worldMapOpen && !worldMapModalEl?.classList.contains('visible')) {
      return false;
    }
    hoveredTheaterLzId = null;
    worldMapOpen = false;
    worldMapModalEl?.classList.remove('visible');
    tcMapBtn?.classList.remove('active');
    if (document.activeElement instanceof HTMLElement) {
      document.activeElement.blur();
    }
    input.resetTransientStates();
    if (
      appState === 'playing' &&
      !endingModalOpen &&
      !matchEnded &&
      !hudEditorOpen &&
      !cinematics.isActive() &&
      !transitInProgress &&
      input.activeDevice === 'kbm' &&
      (cameraCtrl.mode === 'fps' || cameraCtrl.mode === 'tps')
    ) {
      input.requestPointerLockSafe();
    }
    return false;
  }

  const handleWorldMapPin = (clientX: number, clientY: number) => {
    if (!worldMapOpen || !worldMapCanvas || !minimap || !director) return;
    const rect = worldMapCanvas.getBoundingClientRect();
    const ox = clientX - rect.left;
    const oy = clientY - rect.top;
    const hitLz = minimap.hitTestTheaterLz(worldMapCanvas, ox, oy, 18);
    if (hitLz) {
      startHeliTransit(hitLz.id);
      return;
    }
    const pos = minimap.fullMapCanvasToWorld(worldMapCanvas, ox, oy);
    director.setCustomWaypoint(pos.x, pos.z);
    renderWorldMapNow();
    _minimapOverlays.smokeClouds = physics.getActiveSmokeClouds();
    _minimapOverlays.enemyGrenadePos = null;
    minimap.render(player, factions, director, timeSec, _minimapOverlays);
  };
  worldMapCanvas?.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    e.stopPropagation();
    handleWorldMapPin(e.clientX, e.clientY);
  });
  worldMapCanvas?.addEventListener('pointermove', (e) => {
    if (!worldMapOpen || !worldMapCanvas || !minimap) return;
    const rect = worldMapCanvas.getBoundingClientRect();
    const hit = minimap.hitTestTheaterLz(worldMapCanvas, e.clientX - rect.left, e.clientY - rect.top, 18);
    const nextId = hit ? hit.id : null;
    if (nextId !== hoveredTheaterLzId) {
      hoveredTheaterLzId = nextId;
      worldMapCanvas.style.cursor = nextId ? 'pointer' : 'crosshair';
      renderWorldMapNow();
    }
  });
  worldMapCanvas?.addEventListener('pointerleave', () => {
    if (hoveredTheaterLzId !== null) {
      hoveredTheaterLzId = null;
      if (worldMapCanvas) worldMapCanvas.style.cursor = 'crosshair';
      if (worldMapOpen) renderWorldMapNow();
    }
  });
  for (let i = 0; i < worldMapLzBtns.length; i++) {
    const btn = worldMapLzBtns[i];
    btn.addEventListener('pointerenter', () => {
      hoveredTheaterLzId = btn.dataset.lzId ?? null;
      if (worldMapOpen) renderWorldMapNow();
    });
    btn.addEventListener('pointerleave', () => {
      hoveredTheaterLzId = null;
      if (worldMapOpen) renderWorldMapNow();
    });
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      const lzId = btn.dataset.lzId;
      if (lzId) startHeliTransit(lzId);
    });
  }
  btnWorldMapClear?.addEventListener('click', (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (!director) return;
    director.clearCustomWaypoint();
    renderWorldMapNow();
    _minimapOverlays.smokeClouds = physics.getActiveSmokeClouds();
    _minimapOverlays.enemyGrenadePos = null;
    minimap?.render(player, factions, director, timeSec, _minimapOverlays);
  });
  const handleCloseWorldMapBtn = (e: Event) => {
    e.preventDefault();
    e.stopPropagation();
    setWorldMapOpen(false);
  };
  btnWorldMapClose?.addEventListener('click', handleCloseWorldMapBtn);
  btnWorldMapCloseX?.addEventListener('click', handleCloseWorldMapBtn);
  worldMapModalEl?.addEventListener('click', (e) => {
    if (e.target === worldMapModalEl) {
      setWorldMapOpen(false);
    }
  });

  let lastMapTriggerMs = -1000;
  const handleMapToggleTrigger = (e?: Event) => {
    if (e) {
      e.preventDefault();
      e.stopPropagation();
    }
    const nowMs = performance.now();
    if (nowMs - lastMapTriggerMs < 240) return;
    lastMapTriggerMs = nowMs;
    if (appState !== 'playing' || hudEditorOpen) return;
    if (minimapWrapEl instanceof HTMLElement) minimapWrapEl.blur();
    if (tcMapBtn instanceof HTMLElement) tcMapBtn.blur();
    setWorldMapOpen(!worldMapOpen);
  };
  tcMapBtn?.addEventListener('click', handleMapToggleTrigger);
  tcMapBtn?.addEventListener('touchstart', handleMapToggleTrigger, { passive: false });
  minimapWrapEl?.addEventListener('click', (e) => {
    if (hudEditorOpen || hud?.isHudEditorOpen()) return;
    handleMapToggleTrigger(e);
  });
  minimapWrapEl?.addEventListener(
    'touchend',
    (e) => {
      if (hudEditorOpen || hud?.isHudEditorOpen()) return;
      handleMapToggleTrigger(e);
    },
    { passive: false }
  );
  minimapWrapEl?.addEventListener('keydown', (e) => {
    if (document.pointerLockElement) return;
    if ((e.code === 'Enter' || e.code === 'Space') && !hudEditorOpen) {
      handleMapToggleTrigger(e);
    }
  });

  const tcOrbitBtn = document.getElementById('tc-orbit');
  function syncOrbitPillUI(): void {
    if (!tcOrbitBtn) return;
    const isTps = cameraCtrl.mode === 'tps';
    tcOrbitBtn.style.display = isTps ? '' : 'none';
    tcOrbitBtn.classList.toggle('active', isTps && player.freeLookActive);
  }
  const handleOrbitToggle = (e?: Event) => {
    if (e) {
      e.preventDefault();
      e.stopPropagation();
    }
    if (appState !== 'playing' || worldMapOpen || cameraCtrl.mode !== 'tps') return;
    player.toggleFreeLook();
    syncOrbitPillUI();
  };
  tcOrbitBtn?.addEventListener('click', handleOrbitToggle);
  tcOrbitBtn?.addEventListener('touchstart', handleOrbitToggle, { passive: false });
  document.getElementById('btn-deploy-poselab')?.addEventListener('click', () => openPoseLab());
  document.getElementById('btn-pause-poselab')?.addEventListener('click', () => openPoseLab());
  window.addEventListener('keydown', (e) => {
    if (e.code === 'KeyM' && appState === 'playing' && !e.repeat && !hudEditorOpen) {
      e.preventDefault();
      setWorldMapOpen(!worldMapOpen);
    } else if (e.code === 'Escape' && worldMapOpen) {
      e.preventDefault();
      suppressPauseFrame = true;
      setWorldMapOpen(false);
    } else if (e.code === 'KeyO' && appState === 'playing' && !worldMapOpen && !e.repeat) {
      handleOrbitToggle();
    } else if (e.code === 'Escape' && appState === 'poselab') {
      e.preventDefault();
      closePoseLab();
    }
  });

  // Persistent HUD options object (zero per-frame allocations)
  const hudOptions: CombatHUDUpdateOptions = {
    cameraForward: _camForward,
    helipadPos: undefined,
    arenaName: '',
    scopeIntensity: 0,
    enemyGrenadePos: null,
    camera: cameraCtrl.activeCamera
  };

  function syncAtmosphereRain(_isNight = nightStorm): void {
    const allowRain =
      activeArenaId !== 'ward5' &&
      rendererMgr.getActivePreset().enableFogParticles;
    rendererMgr.atmosphere.setRainEnabled(allowRain);
  }

  async function applyLightingMode(isNight: boolean): Promise<void> {
    nightStorm = isNight;
    player.flashlightOn = isNight && !player.elenaNvgActive;
    player.syncFlashlightState(isNight);
    syncAtmosphereRain(isNight);
    rendererMgr.setNightMode(isNight);
    hud?.setLightingUI(isNight);
    const url = rendererMgr.resolveHdriUrl(isNight, (rel) => assets.resolveUrl(rel));
    await rendererMgr.loadEnvironmentHDRI(url, isNight);
    syncAtmosphereRain(nightStorm);
    if (!arenaSwitchInProgress && activeArena) {
      prewarmSceneShaders(cameraCtrl.activeCamera);
    }
  }

  function repositionTurntableAnchors(arena: ArenaData): void {
    const padY = arena.getGroundHeight(arena.helipadCenter.x, arena.helipadCenter.z);
    turntableOrigin.set(arena.helipadCenter.x, padY, arena.helipadCenter.z);

    _arenaCenter.set(
      (arena.bounds.minX + arena.bounds.maxX) * 0.5,
      0,
      (arena.bounds.minZ + arena.bounds.maxZ) * 0.5
    );
    hudOptions.helipadPos = arena.helipadCenter;
    hudOptions.arenaName = arena.name;
  }

  let skylineModelsMounted = false;
  const instanceCuller = new CameraFrustumCuller();
  let lastSkylineVisible = true;
  const overheadCeilingMeshes: THREE.Object3D[] = [];
  let lastOverheadCeilingHidden = false;
  function syncOverheadCeilings(hide: boolean): void {
    if (hide === lastOverheadCeilingHidden) return;
    lastOverheadCeilingHidden = hide;
    const vis = !hide;
    for (let i = 0; i < overheadCeilingMeshes.length; i++) {
      overheadCeilingMeshes[i].visible = vis;
    }
  }

  // Unified multi-arena boot + hot-swap pipeline (guarded against rapid overlapping clicks)
  async function mountArena(
    id: ArenaId,
    opts?: { isBoot?: boolean; force?: boolean; preserveLighting?: boolean }
  ): Promise<void> {
    const isBoot = Boolean(opts?.isBoot);
    const force = Boolean(opts?.force);
    const preserveLighting = Boolean(opts?.preserveLighting);

    if (!isBoot && arenaSwitchInProgress) {
      pendingArenaSwitch = { id, force, preserveLighting };
      return;
    }
    if (!isBoot && !force && id === activeArenaId) {
      player.setShowcaseMode(appState === 'start' || appState === 'deploy');
      hud?.setSelectedArena(id);
      return;
    }

    arenaSwitchInProgress = true;
    try {
      if (!isBoot) {
        if (worldMapOpen) setWorldMapOpen(false);
        zombies.clearAll();
        humans.clearAll();
        vfx.reset();
        director.reset();
        director.view.victory = false;
        director.view.endingChoicesAvailable = false;
        endingModalOpen = false;
        matchEnded = false;
        hud?.showEndingModal(false);
        hud?.showGameOver(false);
        hud?.hideMilestoneBanner();
        hud?.resetDamageRadar();
        hud?.updateWorldWaypoint(null);
        hud?.setScopeVignette(0);

        // Remove any lingering non-player actors and reset faction telemetry/stimuli
        for (let i = factions.actors.length - 1; i >= 0; i--) {
          if (factions.actors[i].faction !== 'PLAYER_IMMUNE') {
            factions.actors.splice(i, 1);
          }
        }
        factions.reset();

        // Restore & clear ALL culler entries (including skyline!) so SkyDome.setWorldRadius() lays out fresh matrices cleanly
        instanceCuller.restoreAll();
        instanceCuller.clear(false);
        if (activeArena) {
          rendererMgr.scene.remove(activeArena.group);
          activeArena.dispose();
        }
        clearTrackedMaterials();
        physics.reset();
        assets.evictOtherArenaSetpieces(id);
      }

      activeArenaId = id;
      await assets.preloadArenaSetpieces(id);
      if (!skylineModelsMounted) {
        const skyTemplates: THREE.Object3D[] = [];
        const b1 = assets.getCachedGLTF('assets/models/props/skyline_bldg_1.glb');
        if (b1?.scene) skyTemplates.push(b1.scene);
        if (skyTemplates.length > 0) {
          rendererMgr.atmosphere.mountSkylineModels(skyTemplates);
          skylineModelsMounted = true;
        }
      }
      activeArena = buildArena(id, assets, physics, rendererMgr.isUsingNodeMaterials(), rendererMgr.scene);
      // Scale horizon skyline radius & camera far plane BEFORE registering skyline meshes into CameraFrustumCuller!
      const activePreset = rendererMgr.getActivePreset();
      const mountFarPlane = activeArena.isOpenWorld ? activePreset.farPlaneOpenWorld : activePreset.farPlaneCompact;
      const mountWorldRadius = activeArena.isOpenWorld ? activePreset.skylineRadiusOpenWorld : 136;
      rendererMgr.atmosphere.setWorldRadius(mountWorldRadius, mountFarPlane);
      cameraCtrl.setFarPlane(mountFarPlane);
      rendererMgr.setActiveFarPlane(mountFarPlane);

      const destructibleMeshSet = new Set<THREE.InstancedMesh>();
      for (let di = 0; di < activeArena.destructibles.length; di++) {
        const dm = activeArena.destructibles[di].mesh;
        if (dm) destructibleMeshSet.add(dm);
      }
      if (skylineModelsMounted) {
        instanceCuller.registerSkylineMeshes(rendererMgr.atmosphere.getImportedSkylineMeshes());
      }
      instanceCuller.registerArenaRoot(activeArena.group, destructibleMeshSet);
      activeArena.worldStreamer?.setStreamDistances(
        activePreset.streamActivateDistM,
        activePreset.streamDeactivateDistM,
        activeArena.playerSpawn.x,
        activeArena.playerSpawn.z
      );
      activeArena.worldStreamer?.update(activeArena.playerSpawn.x, activeArena.playerSpawn.z, true);
      lastSkylineVisible = true;
      rendererMgr.atmosphere.setSkylineVisible(true);
      instanceCuller.markDirty();
      overheadCeilingMeshes.length = 0;
      lastOverheadCeilingHidden = false;
      activeArena.group.traverse((obj) => {
        if (obj.userData?.hideInOverheadCam) {
          overheadCeilingMeshes.push(obj);
        }
      });
      cinematics.setArena(activeArena);

      physics.setBounds(activeArena.bounds);
      physics.setGroundHeightFn(activeArena.getGroundHeight);
      nav.buildFromMeshes(activeArena.navMeshes, activeArena.vaultLinks);

      vfx.setGroundHeightFn(activeArena.getGroundHeight);
      vfx.setWallRaycastFn(vfxWallRaycastFn);

      humans.setCoverNodes(activeArena.coverNodes);
      player.setArena(activeArena);

      if (!director) {
        director = new AIDirector(rendererMgr.scene, activeArena, zombies, humans, factions, audio, vfx);
        director.setPhysics(physics);
      } else {
        director.setArena(activeArena);
      }

      if (!minimap) {
        minimap = new CircularMinimap(document.getElementById('minimap-canvas') as HTMLCanvasElement, activeArena);
      } else {
        minimap.rebuild(activeArena);
      }

      const spawnY = activeArena.getGroundHeight(activeArena.playerSpawn.x, activeArena.playerSpawn.z);
      physics.createPlayerCapsule(activeArena.playerSpawn.x, spawnY + 1.0, activeArena.playerSpawn.z);
      repositionTurntableAnchors(activeArena);

      const isShowcase = appState === 'start' || appState === 'deploy';
      player.setShowcaseMode(isShowcase);
      if (isShowcase && player.rigged) {
        assets.restorePreAimPose(player.rigged);
      }

      if (appState === 'deploy') {
        player.position.copy(turntableOrigin);
        if (player.rigged) {
          player.rigged.root.position.copy(turntableOrigin);
          player.rigged.root.visible = true;
        }
      } else if (!isBoot) {
        player.position.set(activeArena.playerSpawn.x, spawnY, activeArena.playerSpawn.z);
        if (player.rigged) {
          player.rigged.root.position.copy(player.position);
        }
      }

      const meta = getArenaMeta(id);
      const targetNight = preserveLighting ? nightStorm : meta.defaultNight;
      await applyLightingMode(targetNight);
      applyThermalPresetBudgets(rendererMgr.getActivePreset());
      hud?.setSelectedArena(id);

      const lightFocusX = appState === 'deploy' ? turntableOrigin.x : isBoot ? activeArena.playerSpawn.x : player.position.x;
      const lightFocusZ = appState === 'deploy' ? turntableOrigin.z : isBoot ? activeArena.playerSpawn.z : player.position.z;
      activeArena.update(0, timeSec, rendererMgr.isNightMode(), lightFocusX, lightFocusZ);
      activeArena.updateVisuals(timeSec, 42, false);
      syncOpenWorldMenuChopperVisibility();
      rendererMgr.syncFastRecMaterials();
      rendererMgr.markShadowDirty();
      if (!isBoot) {
        prewarmSceneShaders(cameraCtrl.perspCamera);
      }
    } finally {
      arenaSwitchInProgress = false;
      if (pendingArenaSwitch) {
        const next = pendingArenaSwitch;
        pendingArenaSwitch = null;
        if (next.force || next.id !== activeArenaId) {
          await mountArena(next.id, { force: next.force, preserveLighting: next.preserveLighting });
        }
      }
    }
  }

  async function switchArena(id: ArenaId): Promise<void> {
    await mountArena(id);
  }

  // Initial New Meridian Open World boot via the exact same unified arena pipeline
  await mountArena('new_meridian', { isBoot: true });
  await loadSurvivorSafe(selectedSurvivor, activeArena.playerSpawn);
  player.setGearBuffs(gearBuffs, false);
  rendererMgr.markShadowDirty();
  prewarmSceneShaders(cameraCtrl.perspCamera);

  // Wire combat, destructibles, enemy grenades & AI Director callbacks
  zombies.onHitPlayer = (stagger, slowDuration, knockDir) => {
    player.applyStagger(stagger, slowDuration, knockDir);
  };
  humans.onEnemyThrowGrenade = (origin, vel, fuse) => {
    vfx.spawnThrownGrenade('frag', origin, vel, fuse, 'PURGE_CORPS', physics, assets, audio);
  };
  player.onCrateDestroyed = (pos) => {
    director.spawnCrateDrop(pos);
    rendererMgr.markShadowDirty();
  };
  player.onBarrelExploded = () => {
    rendererMgr.markShadowDirty();
  };

  // Persistent zero-allocation VFX callbacks (no per-frame arrow closures inside animate/step!)
  const onFlareEmitSound = (pos: THREE.Vector3, radius: number, intensity: number): void => {
    factions.emitSound(pos, radius, intensity, 'PLAYER_IMMUNE', true);
  };

  const onLureMineDetonate = (blastPos: THREE.Vector3): void => {
    audio.playExplosion(blastPos);
    cameraCtrl.addShake(0.32);
    factions.emitSound(blastPos, 68, 1.8, 'PLAYER_IMMUNE', false);
    for (let i = 0; i < factions.actors.length; i++) {
      const a = factions.actors[i];
      if (!a.alive || a.faction === 'PLAYER_IMMUNE') continue;
      const d = a.position.distanceTo(blastPos);
      if (d < 8.5) {
        a.takeDamage(
          (1 - d / 8.5) * 260,
          'PLAYER_IMMUNE',
          player.profile.callsign,
          a.position,
          false,
          1.5,
          player.actor
        );
      }
    }
    // Chain-detonate nearby explosive barrels & shatter crates!
    player.damageDestructiblesInRadius(blastPos, 8.5, 220, activeArena);
  };

  const onFragDetonate = (
    blastPos: THREE.Vector3,
    ownerFaction: 'PLAYER_IMMUNE' | 'PURGE_CORPS'
  ): void => {
    audio.playExplosion(blastPos);
    cameraCtrl.addShake(0.38);
    factions.emitSound(blastPos, 72, 1.9, ownerFaction, false);
    const attackerName = ownerFaction === 'PLAYER_IMMUNE' ? player.profile.callsign : 'Purge Frag Grenade';
    const attackerActor = ownerFaction === 'PLAYER_IMMUNE' ? player.actor : undefined;
    for (let i = 0; i < factions.actors.length; i++) {
      const a = factions.actors[i];
      if (!a.alive || a.faction === 'PLAYER_IMMUNE') continue;
      const d = a.position.distanceTo(blastPos);
      if (d < 6.5) {
        a.takeDamage(
          (1 - d / 6.5) * 240,
          ownerFaction,
          attackerName,
          a.position,
          false,
          1.45,
          attackerActor
        );
      }
    }
    if (player.alive) {
      const dp = player.position.distanceTo(blastPos);
      if (dp < 6.2) {
        const falloff = 1 - dp / 6.2;
        player.applyDamage(
          falloff * 65,
          ownerFaction,
          ownerFaction === 'PLAYER_IMMUNE' ? 'Frag Blast' : 'Purge Frag Grenade',
          blastPos,
          false,
          undefined,
          'blast'
        );
        _fragKnockDirTmp.subVectors(player.position, blastPos);
        _fragKnockDirTmp.y = 0;
        if (_fragKnockDirTmp.lengthSq() > 1e-4) {
          _fragKnockDirTmp.normalize();
          player.applyStagger(0.35 + falloff * 0.65, 0.25 + falloff * 0.35, _fragKnockDirTmp);
        } else {
          player.applyStagger(0.85, 0.45);
        }
      }
    }
    player.damageDestructiblesInRadius(blastPos, 6.5, 220, activeArena);
  };

  const onSmokeDeploy = (smokePos: THREE.Vector3): void => {
    factions.emitSound(smokePos, 24, 0.7, 'PLAYER_IMMUNE', false);
  };

  const virtualControls = {
    moveActive: false,
    moveX: 0,
    moveY: 0,
    sprint: false,
    crouch: false,
    firing: false,
    fireEdgePending: false
  };

  function clearVirtualControls(): void {
    virtualControls.moveActive = false;
    virtualControls.moveX = 0;
    virtualControls.moveY = 0;
    virtualControls.sprint = false;
    virtualControls.crouch = false;
    virtualControls.firing = false;
    virtualControls.fireEdgePending = false;
  }

  function cancelActiveCinematics(): void {
    cinematicSessionSeq++;
    transitInProgress = false;
    hud?.stopOpeningVideo(false, false);
    audio.stopVoice();
    cinematics.cancel();
    cameraCtrl.setExternalCameraMode(false);
    player.syncVisibilityForCamera(cameraCtrl.mode);
    hud?.updateCinematic(null);
  }

  function resetMatchOverlayAndTransientState(): void {
    cancelActiveCinematics();
    if (worldMapOpen) setWorldMapOpen(false);
    hud?.updateCinematic(null);
    hud?.showGameOver(false);
    hud?.showEndingModal(false);
    hud?.hideMilestoneBanner();
    hud?.resetDamageRadar();
    hud?.clearCommsArchive();
    hud?.updateWorldWaypoint(null);
    hud?.setScopeVignette(0);
    hud?.setInteractPrompt(null);
    audio.stopVoice();
    director.reset();
    director.view.victory = false;
    director.view.endingChoicesAvailable = false;
    player.resetForMatch(activeArena.playerSpawn);
    input.resetTransientStates();
    matchEnded = false;
    endingModalOpen = false;
    lastPlayerSpeed = 0;
  }

  function skipActiveCinematic(): boolean {
    if (hud?.isOpeningVideoActive()) {
      hud.stopOpeningVideo(true);
      return true;
    }
    if (!cinematics.isActive()) return false;
    audio.stopVoice();
    input.resetTransientStates();
    cinematics.skip();
    if (!cinematics.isActive() && transitInProgress) {
      hud?.updateCinematic(_transitHoldOverlay);
    } else {
      hud?.updateCinematic(cinematics.isActive() ? cinematics.state : null);
    }
    return true;
  }

  function syncCombatVisualFrameNow(): void {
    cameraCtrl.setExternalCameraMode(false);
    if (player.rigged) {
      player.rigged.root.position.copy(player.position);
      player.rigged.root.rotation.set(0, player.yaw, 0);
    }
    cameraCtrl.snapFollowPosition(player.position);
    cameraCtrl.update(
      0,
      player.position,
      player.yaw,
      false,
      player.currentWeaponSpec.adsFovMult,
      input.state.crouch || player.isSliding,
      physics,
      0,
      timeSec,
      1.0
    );
    player.syncVisibilityForCamera(cameraCtrl.mode);
    hud?.setCameraModeUI(cameraCtrl.mode);
    input.touch.setCameraMode(cameraCtrl.mode);
    input.touch.syncVisibility(
      appState === 'playing' &&
        !deployInProgress &&
        !endingModalOpen &&
        !matchEnded &&
        !hudEditorOpen &&
        !worldMapOpen &&
        !cinematics.isActive(),
      input.gamepadConnected,
      input.isMobileBrowser
    );
    minimapAccumSec = 0;
    _minimapOverlays.smokeClouds = physics.getActiveSmokeClouds();
    _minimapOverlays.enemyGrenadePos = null;
    minimap.render(player, factions, director, timeSec, _minimapOverlays);
    hudOptions.camera = cameraCtrl.activeCamera;
    hudOptions.scopeIntensity = 0;
    hudOptions.enemyGrenadePos = null;
    hud?.updateCombatHUD(
      0,
      player,
      cameraCtrl.mode,
      false,
      factions,
      zombies,
      humans,
      director,
      rendererMgr.getStats(),
      input,
      hudOptions
    );
    input.touch.syncBadges(
      player.flares,
      player.medkits,
      player.perkCooldown <= 0,
      input.state.crouch || player.isSliding,
      player.flashlightOn || player.elenaNvgActive,
      player.isSprinting,
      player.profile.id === 'elena'
    );
    input.touch.syncOrdnanceBadges(player.fragCount, player.smokeCount, player.isHolstered);
  }

  function finishCutsceneAndResumeCombat(): void {
    hud?.updateCinematic(cinematics.isActive() ? cinematics.state : null);
    syncCombatVisualFrameNow();
    input.resetTransientStates();
    if (
      appState === 'playing' &&
      !endingModalOpen &&
      !matchEnded &&
      !hudEditorOpen &&
      input.activeDevice === 'kbm' &&
      (cameraCtrl.mode === 'fps' || cameraCtrl.mode === 'tps')
    ) {
      input.requestPointerLockSafe();
    }
  }

  function startChapterIntroCinematic(chapterNum: 1 | 2 | 3, skipOpeningVideo = false): void {
    const session = ++cinematicSessionSeq;
    input.exitPointerLock();
    input.resetTransientStates();
    hud?.setInteractPrompt(null);
    hud?.updateWorldWaypoint(null);
    hud?.setScopeVignette(0);
    cameraCtrl.setExternalCameraMode(true);
    player.syncVisibilityForCamera(cameraCtrl.mode);
    audio.setPaused(false);

    const launch3DIntro = () => {
      if (session !== cinematicSessionSeq) return;
      cinematics.playChapterIntro(activeArena, chapterNum, selectedSurvivor, () => {
        if (session !== cinematicSessionSeq) return;
        finishCutsceneAndResumeCombat();
      });
      cinematics.update(0, cameraCtrl.perspCamera);
      hud?.updateCinematic(cinematics.state);
    };

    void skipOpeningVideo;
    launch3DIntro();
  }

  function handleChapterTransit(
    nextArenaId: ArenaId,
    nextChapter: 1 | 2 | 3,
    preserveStats: boolean
  ): void {
    if (transitInProgress) return;
    transitInProgress = true;
    const session = ++cinematicSessionSeq;
    const nextMeta = getArenaMeta(nextArenaId);
    const savedMode = director.mode;
    const savedTotalKills = preserveStats ? factions.totalKills : 0;
    const savedPlayerKills = preserveStats ? factions.playerKills : 0;
    const savedCrossfireKills = preserveStats ? factions.crossfireKills : 0;
    const savedScore = preserveStats ? director.view.score : 0;

    _transitHoldOverlay.title = `MOVING TO ${nextMeta.name.toUpperCase()}`;
    _transitHoldOverlay.subtitle = nextMeta.subtitle;

    input.exitPointerLock();
    input.resetTransientStates();
    hud?.setInteractPrompt(null);
    hud?.updateWorldWaypoint(null);
    hud?.setScopeVignette(0);
    hud?.hideMilestoneBanner();
    cameraCtrl.setExternalCameraMode(true);
    player.syncVisibilityForCamera(cameraCtrl.mode);
    audio.setPaused(false);

    let swapPromise: Promise<ArenaData | void> | null = null;
    const runMidpointSwap = (): Promise<ArenaData | void> => {
      if (swapPromise) return swapPromise;
      if (session !== cinematicSessionSeq) return Promise.resolve();
      swapPromise = (async (): Promise<ArenaData | void> => {
        await mountArena(nextArenaId, { force: true });
        if (session !== cinematicSessionSeq) return;

        // Place survivor cleanly at the next arena's entry spawn while preserving survivor/HP/ammo/weapons!
        const spawnY = activeArena.getGroundHeight(activeArena.playerSpawn.x, activeArena.playerSpawn.z);
        player.position.set(activeArena.playerSpawn.x, spawnY, activeArena.playerSpawn.z);
        physics.createPlayerCapsule(activeArena.playerSpawn.x, spawnY + 1.0, activeArena.playerSpawn.z);
        player.yaw = Math.PI / 2;
        cameraCtrl.yaw = Math.PI / 2;
        cameraCtrl.pitch = -0.04;
        player.flashlightOn = nightStorm && !player.elenaNvgActive;
        player.syncFlashlightState(nightStorm);
        if (player.rigged) {
          player.rigged.root.position.copy(player.position);
          player.rigged.root.rotation.set(0, player.yaw, 0);
        }

        director.mode = savedMode;
        await director.advanceToChapter(activeArena, nextChapter, selectedSurvivor, player);
        if (session !== cinematicSessionSeq) return;

        if (preserveStats) {
          factions.totalKills = savedTotalKills;
          factions.playerKills = savedPlayerKills;
          factions.crossfireKills = savedCrossfireKills;
          director.view.score = savedScore;
        }
        rendererMgr.syncFastRecMaterials();
        rendererMgr.markShadowDirty();
        prewarmSceneShaders(cameraCtrl.perspCamera);
        return activeArena;
      })();
      return swapPromise;
    };

    cinematics.playGateTransition(
      activeArena,
      nextMeta.name,
      runMidpointSwap,
      () => {
        void (async () => {
          if (!swapPromise) {
            void runMidpointSwap();
          }
          try {
            await swapPromise;
          } finally {
            if (session === cinematicSessionSeq) {
              transitInProgress = false;
            }
          }
          if (session !== cinematicSessionSeq || appState !== 'playing') return;

          // Ensure hero rig is snapped cleanly onto the newly mounted arena spawn (even if skipped mid-swap)
          if (player.rigged) {
            assets.restorePreAimPose(player.rigged);
            player.rigged.root.position.copy(player.position);
            player.rigged.root.rotation.set(0, player.yaw, 0);
          }

          // Animated gate_transit cutscenes (Convoy Breakout / Into the Furnace) already deliver full Ch2/Ch3 arrival & VO —
          // drop cleanly into live combat without playing a redundant passive chapter intro!
          finishCutsceneAndResumeCombat();
        })();
      },
      undefined,
      selectedSurvivor
    );
    cinematics.update(0, cameraCtrl.perspCamera);
    hud?.updateCinematic(cinematics.state);
  }

  function handleHudEditorToggle(open: boolean): void {
    hudEditorOpen = open;
    input.setHudEditing(open);
    if (open) {
      if (worldMapOpen) setWorldMapOpen(false);
      if (player.rigged) {
        assets.restorePreAimPose(player.rigged);
      }
      hud?.updateWorldWaypoint(null);
      hud?.setScopeVignette(0);
      input.exitPointerLock();
      audio.stopVoice();
      audio.setPaused(true);
    } else {
      input.resetTransientStates();
      if (appState === 'playing') {
        const pausedNow = endingModalOpen || matchEnded || worldMapOpen;
        audio.setPaused(pausedNow);
        if (
          !pausedNow &&
          !cinematics.isActive() &&
          !transitInProgress &&
          input.activeDevice === 'kbm' &&
          (cameraCtrl.mode === 'fps' || cameraCtrl.mode === 'tps')
        ) {
          input.requestPointerLockSafe();
        }
      } else if (appState === 'deploy') {
        audio.setPaused(false);
      }
    }
  }

  function resumeFromPause(): void {
    if (hud?.isHudEditorOpen()) {
      hud.closeHudEditor(true);
    }
    input.resetTransientStates();
    setAppState('playing');
    hud?.setScreen('playing');
    audio.setPaused(endingModalOpen || matchEnded);
    if (
      !endingModalOpen &&
      !matchEnded &&
      !hudEditorOpen &&
      !worldMapOpen &&
      !cinematics.isActive() &&
      !transitInProgress &&
      input.activeDevice === 'kbm' &&
      (cameraCtrl.mode === 'fps' || cameraCtrl.mode === 'tps')
    ) {
      input.requestPointerLockSafe();
    }
  }

  function showGameOverModal(): void {
    const v = director.view;
    hud?.showGameOver(
      true,
      v.victory ? 'EXTRACTED' : 'KIA',
      v.victory ? v.victoryTitle : 'TERMINATED',
      v.victory ? v.victorySummary : `${player.profile.callsign} down in ${activeArena.name}.`,
      `SCORE ${v.score} · KILLS ${factions.playerKills} · 3-WAY ${factions.crossfireKills}`
    );
  }

  function syncMatchAndEndingModals(): void {
    // NEVER trigger KIA TERMINATED or Branching Ending modals while a cutscene, transit, or redeploy is active!
    if (cinematics.isActive() || transitInProgress || deployInProgress) return;

    const nowEnded = director.view.victory || !player.alive;
    if (nowEnded) {
      if (!matchEnded) {
        if (worldMapOpen) setWorldMapOpen(false);
        matchEnded = true;
        endingModalOpen = false;
        hud?.showEndingModal(false);
        hud?.setInteractPrompt(null);
        hud?.updateWorldWaypoint(null);
        hud?.setScopeVignette(0);
        input.exitPointerLock();
        audio.stopVoice();
        audio.setPaused(true);
        showGameOverModal();
      }
      return;
    }

    if (director.view.endingChoicesAvailable && !endingModalOpen) {
      if (worldMapOpen) setWorldMapOpen(false);
      endingModalOpen = true;
      hud?.setInteractPrompt(null);
      hud?.updateWorldWaypoint(null);
      hud?.setScopeVignette(0);
      input.exitPointerLock();
      audio.stopVoice();
      audio.setPaused(true);
      hud?.showEndingModal(true);
    }
  }

  function cleanupCombatForMenu(): void {
    clearVirtualControls();
    resetMatchOverlayAndTransientState();
    debugAdsOverride = null;
    input.exitPointerLock();
    zombies.clearAll();
    humans.clearAll();
    vfx.reset();
    physics.clearSmokeClouds();
    rendererMgr.setNightVision(false);
    hud?.setNightVisionUI(false);
    audio.stopVoice();
    audio.setPaused(false);
  }

  hud = new GameHUD({
    onAudioUnlockStart: () => {
      audio.unlock();
      audio.setPaused(false);
      preloadCoreVoiceClips(selectedSurvivor);
      input.touch.requestMobileFullscreen();
      deployTurntableTime = 0;
      setAppState('deploy');
      hud?.setScreen('deploy');
      // Place active survivor flush on the active arena's illuminated helipad turntable facing showcase camera (+Z)
      player.position.copy(turntableOrigin);
      if (player.rigged) {
        player.rigged.root.position.copy(turntableOrigin);
        player.rigged.root.rotation.set(0, turntableAngleOverride ?? -0.22, 0);
        player.rigged.root.visible = true;
        player.rigged.layeredAnim?.revive();
        player.rigged.layeredAnim?.update(0.016, 0, false, false, false, false, 0, 0, false);
        player.rigged.mixer.update(0.016);
        assets.applyTacticalAimPose(player.rigged, -0.04, 0, false);
      }
    },
    onSelectSurvivor: (id) => {
      selectedSurvivor = id;
      deployTurntableTime = 0;
      preloadCoreVoiceClips(id);
      void loadSurvivorSafe(id, turntableOrigin);
    },
    onSelectArena: (id) => {
      if (id !== 'new_meridian' && selectedMode === 'open_world') {
        selectedMode = getArenaMeta(id).recommendedMode;
        hud?.setSelectedMode(selectedMode);
      } else if (id === 'new_meridian' && selectedMode === 'story_campaign') {
        selectedMode = 'open_world';
        hud?.setSelectedMode('open_world');
      }
      void switchArena(id);
    },
    onSelectMode: (mode) => {
      selectedMode = mode;
      if (mode === 'open_world' && activeArenaId !== 'new_meridian') {
        void switchArena('new_meridian');
      }
    },
    onGearBuffsChange: (next, inMatch) => {
      gearBuffs = {
        ext_mag: Boolean(next.ext_mag),
        tac_scope: Boolean(next.tac_scope),
        armor_stock: Boolean(next.armor_stock),
        tac_grip: Boolean(next.tac_grip)
      };
      saveGearBuffs(gearBuffs);
      player.setGearBuffs(gearBuffs, inMatch);
      hud?.setGearBuffsUI(gearBuffs);
    },
    onToggleModule: (key, enabled) => {
      director.modules[key] = enabled;
    },
    onDeploy: () => {
      if (hud?.isHudEditorOpen()) {
        hud.closeHudEditor(true);
      }
      input.touch.requestMobileFullscreen();
      void deployMatch();
    },
    onResume: () => {
      resumeFromPause();
    },
    onReturnToMenu: () => {
      if (hud?.isHudEditorOpen()) {
        hud.closeHudEditor(true);
      }
      cleanupCombatForMenu();
      deployTurntableTime = 0;
      setAppState('deploy');
      hud?.setScreen('deploy');
      void loadSurvivorSafe(selectedSurvivor, turntableOrigin);
    },
    onSetThermalPreset: (preset) => {
      applyThermalPreset(preset, { persist: true, resetFpsToTierDefault: true });
    },
    onSetFpsCap: (fps) => {
      rendererMgr.setFpsCap(fps);
      hud?.setFpsCapUI(rendererMgr.getActivePreset().fpsCap);
    },
    onSetTouchMode: (mode: TouchVisibilityMode) => {
      input.touch.setVisibilityMode(mode);
      hud?.setTouchModeUI(mode);
    },
    onSetCameraMode: (mode: CameraModeId) => {
      const resolved: CameraModeId = (mode as string) === 'fps' ? 'fps' : 'tps';
      if (resolved === 'fps') player.freeLookActive = false;
      cameraCtrl.setMode(resolved);
      player.syncVisibilityForCamera(resolved);
      input.touch.setCameraMode(resolved);
      hud?.setCameraModeUI(resolved);
      syncOrbitPillUI();
    },
    onToggleLighting: () => {
      void applyLightingMode(!nightStorm);
    },
    onSandboxSliders: (z, h) => {
      desiredSandboxZombies = z;
      desiredSandboxHumans = h;
      const activePreset = rendererMgr.getActivePreset();
      director.sandboxTargetZombies = Math.min(z, activePreset.maxZombies);
      director.sandboxTargetHumans = Math.min(h, activePreset.maxHumans);
    },
    onDeadzoneChange: (dz) => {
      input.innerDeadzone = dz;
    },
    onSensitivityChange: (mult) => {
      input.setSensitivity(mult);
    },
    onAdsSensitivityChange: (mult) => {
      input.setAdsSensitivity(mult);
      hud?.setAdsSensitivityUI(mult);
    },
    onOneTapAdsChange: (enabled) => {
      oneTapAdsUserToggled = true;
      player.setOneTapAdsFire(enabled);
      lastSyncedOneTapAds = enabled;
      hud?.setOneTapAdsUI(enabled);
    },
    onAimAssistChange: (level) => {
      player.setAimAssist(level);
      hud?.setAimAssistUI(level);
    },
    onMasterVolumeChange: (vol) => {
      audio.setMasterVolume(vol);
    },
    onToggleVoice: (enabled) => {
      audio.setVoiceEnabled(enabled);
    },
    onModalOpen: () => {
      input.exitPointerLock();
    },
    onSwapWeapon: () => {
      if (
        appState === 'playing' &&
        !cinematics.isActive() &&
        !transitInProgress &&
        !hudEditorOpen &&
        !worldMapOpen &&
        !endingModalOpen &&
        !matchEnded
      ) {
        player.swapWeapon();
      }
    },
    onSkipCinematic: () => {
      skipActiveCinematic();
    },
    onInteractClick: () => {
      if (
        appState === 'playing' &&
        !cinematics.isActive() &&
        !transitInProgress &&
        !hudEditorOpen &&
        !worldMapOpen &&
        !endingModalOpen &&
        !matchEnded
      ) {
        director.interactAt(player.position, player);
      }
    },
    onOpenHudEditor: (open) => {
      handleHudEditorToggle(open);
    },
    onSelectEnding: (choiceId: BranchingEndingId) => {
      director.selectBranchingEnding(choiceId);
      endingModalOpen = false;
      hud?.showEndingModal(false);

      const nowEnded = director.view.victory || !player.alive;
      if (cinematics.isActive()) {
        // Cold Escape triggered the UH-60 Ending Flyout cutscene — keep pointer unlocked and audio active!
        matchEnded = false;
        setAppState('playing');
        hud?.setScreen('playing');
        audio.setPaused(false);
      } else if (nowEnded) {
        matchEnded = true;
        input.exitPointerLock();
        audio.stopVoice();
        audio.setPaused(true);
        showGameOverModal();
      } else {
        // Seamlessly resume combat for Broadcast Truth (35s Uplink Defense) or Scorched Earth (Boss Elimination)!
        matchEnded = false;
        setAppState('playing');
        hud?.setScreen('playing');
        audio.setPaused(false);
        if (input.activeDevice === 'kbm' && (cameraCtrl.mode === 'fps' || cameraCtrl.mode === 'tps')) {
          input.requestPointerLockSafe();
        }
      }
    },
    onRetry: () => {
      void deployMatch();
    }
  });

  // Top-right settings gear also opens Pause when clicked with mouse on desktop
  document.getElementById('tc-pause')?.addEventListener('click', () => {
    if (document.body.classList.contains('touch-active') || hudEditorOpen || worldMapOpen) return;
    if (
      appState === 'playing' &&
      !endingModalOpen &&
      !matchEnded &&
      !cinematics.isActive() &&
      !transitInProgress
    ) {
      setAppState('paused');
      hud?.setScreen('paused');
      hud?.syncPauseTelemetry(
        rendererMgr.getStats(),
        zombies.activeCount,
        humans.activeCount,
        factions.crossfireKills,
        input.activeDevice
      );
      audio.stopVoice();
      audio.setPaused(true);
      input.exitPointerLock();
    }
  });

  applyThermalPresetBudgets(rendererMgr.getActivePreset());
  hud.setLightingUI(nightStorm);
  hud.setSelectedArena(activeArenaId);
  hud.setSelectedMode(selectedMode);
  hud.setGearBuffsUI(gearBuffs);
  hud.setSensitivityUI(input.sensitivityMultiplier);
  hud.setAdsSensitivityUI(input.adsSensitivityMultiplier);
  hud.setOneTapAdsUI(player.oneTapAdsFire);
  hud.setAimAssistUI(player.aimAssistLevel);
  hud.setMasterVolumeUI(audio.getMasterVolume());
  hud.setVoiceEnabledUI(audio.isVoiceEnabled());
  hud.setFpsCapUI(rendererMgr.getActivePreset().fpsCap);

  // Wire Player, Named District Zones, Halo Milestone Banner, Contextual Interactables, Chapter Transit & Ending Cutscene hooks
  player.onStatusToast = (msg) => hud?.showRadioMessage(msg, 3.6);
  player.onNvgToggle = (enabled) => {
    rendererMgr.setNightVision(enabled);
    hud?.setNightVisionUI(enabled);
  };
  player.onInteractPressed = (pos) => director.interactAt(pos, player);
  player.onCombatKill = (info) => {
    director?.recordPlayerKill?.(info);
    if (info.isBoss) {
      hitStopTimer = Math.max(hitStopTimer, 0.055);
    }
  };
  player.onHitStop = (durationSec) => {
    hitStopTimer = Math.max(hitStopTimer, durationSec);
  };
  player.onLowHpTrigger = () => {
    audio?.playSurvivorCallout?.(selectedSurvivor, 'lowhp');
  };

  director.onRadioMessage = (msg, sender) => hud?.showRadioMessage(msg, sender, 5.2);
  director.onZoneChange = (zone) => {
    hud?.showZoneBanner(zone.name, zone.subtitle, zone.accentColor);
  };
  director.onMilestoneBanner = (eyebrow, title, accent) => {
    hud?.showMilestoneBanner(eyebrow, title, accent);
  };
  director.onRequestChapterTransit = (nextArenaId, nextChapter, preserveStats) => {
    handleChapterTransit(nextArenaId, nextChapter, preserveStats);
  };
  director.onRequestOpenWorldMapForTransit = () => {
    setWorldMapOpen(true);
  };
  director.onPlayEndingCutscene = (endingTitle, epilogue) => {
    const session = ++cinematicSessionSeq;
    if (worldMapOpen) setWorldMapOpen(false);
    input.exitPointerLock();
    input.resetTransientStates();
    endingModalOpen = false;
    hud?.showEndingModal(false);
    hud?.setInteractPrompt(null);
    hud?.updateWorldWaypoint(null);
    hud?.setScopeVignette(0);
    hud?.hideMilestoneBanner();
    cameraCtrl.setExternalCameraMode(true);
    player.syncVisibilityForCamera(cameraCtrl.mode);
    audio.setPaused(false);
    cinematics.playEndingFlyout(
      activeArena,
      endingTitle,
      epilogue,
      () => {
        if (session !== cinematicSessionSeq) return;
        cameraCtrl.setExternalCameraMode(false);
        player.syncVisibilityForCamera(cameraCtrl.mode);
        hud?.updateCinematic(null);
        director.completeEndingCutscene();
        syncMatchAndEndingModals();
      },
      director.view.activeEndingMode ?? undefined
    );
    cinematics.update(0, cameraCtrl.perspCamera);
    hud?.updateCinematic(cinematics.state);
  };

  let lastBioScannerToastSec = -Infinity;
  factions.onBioScannerTrigger = () => {
    player.bioScannerFlash = 2.6;
    if (timeSec < lastBioScannerToastSec) {
      lastBioScannerToastSec = -Infinity;
    }
    if (timeSec - lastBioScannerToastSec < 12.0) {
      return;
    }
    lastBioScannerToastSec = timeSec;
    audio.playBioScannerAlert();
    hud?.showRadioMessage('STAGE 2 DETECTED — PURGE CORPS ON HIGH ALERT!', 'AEGIS BIO-SCANNER', 4.2);
  };

  // Chrome 130+ Pointer Lock Esc unlock -> clean pause menu hook (never interrupts Cutscenes, HUD Editor, World Map, Ending, or GameOver!)
  input.setOnPointerUnlock(() => {
    const isEnded = matchEnded || director.view.victory || !player.alive;
    if (
      appState === 'playing' &&
      !endingModalOpen &&
      !isEnded &&
      !hudEditorOpen &&
      !worldMapOpen &&
      !cinematics.isActive() &&
      !transitInProgress &&
      (cameraCtrl.mode === 'fps' || cameraCtrl.mode === 'tps')
    ) {
      setAppState('paused');
      hud?.setScreen('paused');
      audio.stopVoice();
      audio.setPaused(true);
    }
  });

  // Clicking canvas in FPS/TPS engages Pointer Lock cleanly on desktop
  rendererMgr.renderer.domElement.addEventListener('click', () => {
    const isEnded = matchEnded || director.view.victory || !player.alive;
    if (
      appState === 'playing' &&
      !endingModalOpen &&
      !isEnded &&
      !hudEditorOpen &&
      !worldMapOpen &&
      !cinematics.isActive() &&
      !transitInProgress &&
      (cameraCtrl.mode === 'fps' || cameraCtrl.mode === 'tps')
    ) {
      input.requestPointerLockSafe();
    }
  });

  async function deployMatch(): Promise<void> {
    if (deployInProgress) return;
    deployInProgress = true;
    try {
      // Full synchronous reset BEFORE any async arena/survivor load so stale modals/voices/deaths NEVER bleed into cutscene!
      resetMatchOverlayAndTransientState();
      clearShowcaseEnemy();
      zombies.clearAll();
      humans.clearAll();
      vfx.reset();
      physics.clearSmokeClouds();
      debugAdsOverride = null;
      audio.unlock();
      audio.setPaused(false);
      preloadCoreVoiceClips(selectedSurvivor);
      rendererMgr.setNightVision(false);
      hud?.setNightVisionUI(false);

      const effectiveMode = selectedMode;
      hud?.setSelectedMode(effectiveMode);

      const isStoryCampaign = effectiveMode === 'story_campaign';
      const isOpenWorldMode = effectiveMode === 'open_world';
      if (isStoryCampaign && activeArenaId !== 'ward5') {
        // Story Campaign always auto-starts Chapter 1 on Ward 5 Quarantine Hospital,
        // preserving the player's chosen DAY/NIGHT setting from the Deploy menu!
        await mountArena('ward5', { preserveLighting: true });
      } else if (isOpenWorldMode && activeArenaId !== 'new_meridian') {
        // Open World always deploys into the seamless 460m x 300m New Meridian Quarantine Zone!
        await mountArena('new_meridian', { preserveLighting: true });
      } else {
        // Restore shattered barrels, crates, and floodlights cleanly on match retry/re-deploy
        const arenaDamaged =
          activeArena.destructibles.some((d) => !d.alive || d.hp < d.maxHp) ||
          activeArena.shootableLights.some((l) => !l.alive);
        if (arenaDamaged) {
          await mountArena(activeArenaId, { force: true, preserveLighting: true });
        }
      }

      if (effectiveMode === 'blackout_containment') {
        if (!nightStorm) {
          await applyLightingMode(true);
        } else {
          hud?.setLightingUI(true);
        }
      }

      const spawnY = activeArena.getGroundHeight(activeArena.playerSpawn.x, activeArena.playerSpawn.z);
      physics.createPlayerCapsule(activeArena.playerSpawn.x, spawnY + 1.0, activeArena.playerSpawn.z);

      await loadSurvivorSafe(selectedSurvivor, activeArena.playerSpawn);
      player.resetForMatch(activeArena.playerSpawn);
      player.setGearBuffs(gearBuffs, false);
      player.flashlightOn = nightStorm && !player.elenaNvgActive;
      player.syncFlashlightState(nightStorm);
      player.yaw = Math.PI / 2;
      cameraCtrl.yaw = Math.PI / 2;
      cameraCtrl.pitch = -0.04;
      if (player.rigged) {
        player.rigged.root.position.copy(player.position);
        player.rigged.root.rotation.set(0, player.yaw, 0);
      }
      if (activeArena.worldStreamer) {
        activeArena.worldStreamer.update(player.position.x, player.position.z, true);
        instanceCuller.markDirty();
      }

      applyThermalPresetBudgets(rendererMgr.getActivePreset());
      await director.startMode(effectiveMode, player);
      rendererMgr.syncFastRecMaterials();
      rendererMgr.markShadowDirty();
      prewarmSceneShaders(cameraCtrl.activeCamera);

      matchEnded = false;
      endingModalOpen = false;
      hud?.showGameOver(false);
      hud?.showEndingModal(false);
      hud?.hideMilestoneBanner();
      hud?.resetDamageRadar();
      hud?.updateCinematic(null);

      setAppState('playing');
      if (isStoryCampaign) {
        // Activate cinematic-active on body BEFORE showing #hud so combat UI never flashes for even 1 frame!
        startChapterIntroCinematic(1);
        hud?.setScreen('playing');
      } else {
        deployInProgress = false;
        syncCombatVisualFrameNow();
        hud?.setScreen('playing');
        const modeBriefMap: Record<string, string> = {
          open_world: 'mode_open_world_start',
          crossfire_sandbox: 'mode_warzone_start',
          blackout_containment: 'mode_blackout_start',
          scavenge_extraction: 'mode_heist_start',
          endless_siege: 'mode_overdrive_start'
        };
        const briefClip = modeBriefMap[effectiveMode];
        if (briefClip) {
          void audio.playVoiceClip(briefClip as import('./data/voiceManifest').VoiceClipId, { interrupt: true });
        }
        if (input.activeDevice === 'kbm' && (cameraCtrl.mode === 'fps' || cameraCtrl.mode === 'tps')) {
          input.requestPointerLockSafe();
        }
      }
    } finally {
      deployInProgress = false;
    }
  }

  window.addEventListener('resize', () => {
    cameraCtrl.onResize(window.innerWidth, window.innerHeight);
    if (rendererMgr.onResize() && !disposedOnUnload && !arenaSwitchInProgress && activeArena) {
      rendererMgr.render(cameraCtrl.activeCamera, 0);
    }
  });

  let captureMode = false;
  let simTimeScale = 1.0;
  let virtualInputOverride: Partial<UnifiedInput['state']> | null = null;
  const debugPulses = {
    fire: false,
    perk: false,
    flare: false,
    reload: false,
    melee: false,
    slide: false,
    throwFrag: false,
    throwSmoke: false
  };

  // Typed QA / Playwright / Pictorial Review Inspection Hook
  const fpDebugApi: FPDebugAPI = {
    getStats: (): FPDebugStats => {
      const rStats = rendererMgr.getStats();
      const activeBosses = factions.getActiveBosses();
      const bosses: FPDebugBossInfo[] = activeBosses.map((b) => ({
        id: b.id,
        name: b.name,
        faction: b.faction,
        hp: Math.round(b.hp),
        maxHp: Math.round(b.maxHp),
        phase: b.bossPhase ?? 1,
        status: b.bossStatusLabel ?? ''
      }));
      return {
        fps: rStats.fps,
        drawCalls: rStats.drawCalls,
        triangles: rStats.triangles,
        backend: rStats.backend,
        arenaId: activeArenaId,
        arenaName: activeArena.name,
        survivorId: player.profile.id,
        cameraMode: cameraCtrl.mode,
        nightMode: rendererMgr.isNightMode(),
        nvgActive: player.elenaNvgActive,
        appState,
        endingModalOpen,
        matchEnded,
        activeZombies: zombies.activeCount,
        activeHumans: humans.activeCount,
        bosses,
        playerPos: [
          Number(player.position.x.toFixed(2)),
          Number(player.position.y.toFixed(2)),
          Number(player.position.z.toFixed(2))
        ],
        playerHp: Math.round(player.hp),
        playerMaxHp: Math.round(player.maxHp),
        playerArmor: Math.round(player.armor),
        flares: player.flares,
        medkits: player.medkits,
        perkCooldown: Number(player.perkCooldown.toFixed(2)),
        navReady: nav.ready,
        navOffMeshLinks: nav.offMeshLinkCount,
        presetId: rStats.presetId,
        chapter: director.view.chapter,
        currentZone: director.currentZone?.name ?? director.view.currentZoneName ?? '',
        cinematicActive: cinematics.isActive(),
        transitGateUnlocked: Boolean(activeArena.transitGate?.unlocked || director.view.transitGateUnlocked),
        hudEditorOpen: Boolean(hud?.isHudEditorOpen()),
        oneTapAdsFire: player.oneTapAdsFire,
        aimAssistLevel: player.aimAssistLevel
      };
    },
    getOpenWorldStatus: (): FPDebugOpenWorldStatus => {
      const dists = activeArena.worldStreamer?.getDistricts() ?? [];
      const activeDistricts: string[] = [];
      const horizonDistricts: string[] = [];
      for (let i = 0; i < dists.length; i++) {
        if (dists[i].active) activeDistricts.push(dists[i].id);
        else horizonDistricts.push(dists[i].id);
      }
      const cw = director.customWaypoint;
      const d = rendererMgr.getDiagnostics();
      const preset = rendererMgr.getActivePreset();
      const activePointLights = vfx.getActiveLightCount() + (activeArena?.getActiveLightCount?.() ?? 0);
      return {
        isOpenWorld: Boolean(activeArena.isOpenWorld),
        arenaId: activeArenaId,
        mode: director.mode,
        activeDistricts,
        activeDistrictCount: activeDistricts.length,
        totalDistricts: dists.length,
        horizonDistricts,
        poisDiscovered: director.view.poisDiscovered,
        poisTotal: director.view.poisTotal,
        contractsDone: director.view.contractsDone,
        contractsTotal: director.view.contractsTotal,
        navMeshReady: nav.ready,
        drawCalls: d.drawCalls,
        worldMapOpen,
        customWaypoint: cw ? [Number(cw.x.toFixed(2)), Number(cw.z.toFixed(2))] : null,
        playerPos: [
          Number(player.position.x.toFixed(2)),
          Number(player.position.y.toFixed(2)),
          Number(player.position.z.toFixed(2))
        ],
        currentZone: director.currentZone?.name ?? director.view.currentZoneName ?? '',
        presetId: d.presetId,
        fpsCap: d.fpsCap,
        effectiveDpr: d.effectiveDpr,
        shadowMapSize: d.shadowMapSize,
        shadowDistance: d.shadowDistance,
        staticShadowCache: d.staticShadowCache,
        postFxEnabled: d.postFxEnabled,
        bloomEnabled: d.bloomEnabled,
        bloomThreshold: d.bloomThreshold,
        bloomStrength: d.bloomStrength,
        hdriTier: d.hdriTier,
        activeHdri: d.activeHdri,
        farPlane: d.farPlane,
        skylineRadius: d.skylineRadius,
        fogDensity: d.fogDensity,
        activePointLights,
        pointLightBudget: d.pointLightBudget,
        maxAnisotropy: d.maxAnisotropy,
        wetClearcoatScale: d.wetClearcoatScale,
        meshPhysicalCount: getTrackedPhysicalMaterialCount(),
        maxDecals: preset.maxDecals,
        maxZombies: preset.maxZombies,
        maxHumans: preset.maxHumans,
        isSoftwareRasterizer: d.isSoftwareRasterizer,
        gpuRenderer: d.gpuRenderer,
        theaterLzCount: activeArena.theaterLzs?.length ?? 0,
        playerGroundedDiff: Number(
          (player.position.y - activeArena.getGroundHeight(player.position.x, player.position.z)).toFixed(3)
        ),
        waterLevelY: activeArena.waterLevelY ?? null
      };
    },
    getTheaterLzs: () => {
      const lzs = activeArena.theaterLzs ?? [];
      return lzs.map((lz) => ({
        id: lz.id,
        code: lz.code,
        name: lz.name,
        biome: lz.biome,
        x: Number(lz.pos.x.toFixed(2)),
        y: Number(lz.pos.y.toFixed(2)),
        z: Number(lz.pos.z.toFixed(2))
      }));
    },
    getHeliTransitStatus: (): FPDebugHeliTransitStatus => {
      const chPos = cinematics.getActiveChopperWorldPosition(_heliStreamPos);
      const lzs = activeArena.theaterLzs ?? [];
      return {
        active: cinematics.isActive() && cinematics.state.kind === 'heli_transit',
        kind: cinematics.isActive() ? cinematics.state.kind : null,
        chopperPos: chPos
          ? [Number(chPos.x.toFixed(2)), Number(chPos.y.toFixed(2)), Number(chPos.z.toFixed(2))]
          : null,
        lzs: lzs.map((lz) => ({
          id: lz.id,
          code: lz.code,
          x: Number(lz.pos.x.toFixed(2)),
          y: Number(lz.pos.y.toFixed(2)),
          z: Number(lz.pos.z.toFixed(2))
        }))
      };
    },
    flyToLz: (lzId: string): boolean => {
      return startHeliTransit(lzId);
    },
    setWorldMapOpen: (open?: boolean): boolean => {
      const target = open === undefined ? !worldMapOpen : Boolean(open);
      return setWorldMapOpen(target);
    },
    toggleWorldMap: (open?: boolean): boolean => {
      const target = open === undefined ? !worldMapOpen : Boolean(open);
      return setWorldMapOpen(target);
    },
    setCustomWaypoint: (x: number, z: number): [number, number] => {
      const wp = director.setCustomWaypoint(x, z);
      if (worldMapOpen) renderWorldMapNow();
      return [Number(wp.x.toFixed(2)), Number(wp.z.toFixed(2))];
    },
    clearCustomWaypoint: () => {
      director.clearCustomWaypoint();
      if (worldMapOpen) renderWorldMapNow();
    },
    selectArena: async (id: ArenaId) => {
      await switchArena(id);
    },
    selectSurvivor: async (id: SurvivorId) => {
      selectedSurvivor = id;
      deployTurntableTime = 0;
      preloadCoreVoiceClips(id);
      hud?.setSelectedSurvivor(id);
      await loadSurvivorSafe(id, appState === 'deploy' ? turntableOrigin : player.position);
    },
    deploy: async (mode?: GameModeId) => {
      if (mode) {
        selectedMode = mode;
        hud?.setSelectedMode(selectedMode);
      }
      await deployMatch();
    },
    setCameraMode: (mode: CameraModeId) => {
      const resolved: CameraModeId = (mode as string) === 'fps' ? 'fps' : 'tps';
      cameraCtrl.setMode(resolved);
      player.syncVisibilityForCamera(resolved);
      input.touch.setCameraMode(resolved);
      hud?.setCameraModeUI(resolved);
    },
    setNightMode: async (night: boolean) => {
      await applyLightingMode(night);
    },
    setTurntableAngle: (rad: number | null) => {
      turntableAngleOverride = rad;
      if (rad !== null && player.rigged) {
        player.rigged.root.rotation.set(0, rad, 0);
      }
    },
    togglePause: (open?: boolean) => {
      const shouldOpen = open !== undefined ? open : appState !== 'paused';
      if (shouldOpen) {
        setAppState('paused');
        hud?.setScreen('paused');
        hud?.syncPauseTelemetry(
          rendererMgr.getStats(),
          zombies.activeCount,
          humans.activeCount,
          factions.crossfireKills,
          input.activeDevice
        );
        audio.stopVoice();
        audio.setPaused(true);
        input.exitPointerLock();
      } else {
        resumeFromPause();
      }
    },
    triggerFire: () => {
      debugPulses.fire = true;
    },
    triggerPerk: () => {
      debugPulses.perk = true;
    },
    triggerFlare: () => {
      debugPulses.flare = true;
    },
    toggleHolster: (): boolean => {
      player.toggleHolster();
      return player.isHolstered;
    },
    throwFrag: (): boolean => {
      if (player.fragCount <= 0) return false;
      debugPulses.throwFrag = true;
      return true;
    },
    throwSmoke: (): boolean => {
      if (player.smokeCount <= 0) return false;
      debugPulses.throwSmoke = true;
      return true;
    },
    getHolsterState: (): FPDebugHolsterState => ({
      isHolstered: player.isHolstered,
      holsterBlend: Number(player.holsterBlend.toFixed(4)),
      fragCount: player.fragCount,
      maxFragCount: player.maxFragCount,
      smokeCount: player.smokeCount,
      maxSmokeCount: player.maxSmokeCount,
      throwingGrenade: player.isThrowingGrenade()
    }),
    skipCinematic: () => {
      return skipActiveCinematic();
    },
    triggerCutscene: async (
      kind: CinematicKind,
      chapterOrEnding?: 1 | 2 | 3 | BranchingEndingId | ArenaId | string
    ) => {
      cancelActiveCinematics();
      audio.unlock();
      audio.setPaused(false);
      if (appState !== 'playing') {
        setAppState('playing');
        hud?.setScreen('playing');
      }
      const key = typeof chapterOrEnding === 'string' ? chapterOrEnding.toLowerCase() : '';
      if (kind === 'chapter_intro') {
        const ch: 1 | 2 | 3 =
          chapterOrEnding === 2 || key === 'sector7'
            ? 2
            : chapterOrEnding === 3 || key === 'sektor9'
            ? 3
            : 1;
        const targetArena: ArenaId = ch === 1 ? 'ward5' : ch === 2 ? 'sector7' : 'sektor9';
        if (activeArenaId !== targetArena) {
          await mountArena(targetArena, { force: true });
        }
        startChapterIntroCinematic(ch, true);
        return;
      }
      if (kind === 'gate_transit') {
        const isToSektor9 =
          chapterOrEnding === 3 ||
          key === 'sektor9' ||
          key.includes('furnace') ||
          key.includes('3');
        const fromArena: ArenaId = isToSektor9 ? 'sector7' : 'ward5';
        const toArena: ArenaId = isToSektor9 ? 'sektor9' : 'sector7';
        const nextChapter: 1 | 2 | 3 = isToSektor9 ? 3 : 2;
        if (activeArenaId !== fromArena) {
          await mountArena(fromArena, { force: true });
        }
        handleChapterTransit(toArena, nextChapter, true);
        return;
      }
      // ending_flyout -> Sektor-9 Skyhook Extraction
      if (activeArenaId !== 'sektor9') {
        await mountArena('sektor9', { force: true });
      }
      const endingId: BranchingEndingId = key.includes('truth')
        ? 'broadcast_truth'
        : key.includes('scorch')
        ? 'scorched_earth'
        : 'cold_escape';
      const endingTitle =
        endingId === 'broadcast_truth'
          ? 'BROADCAST THE TRUTH'
          : endingId === 'scorched_earth'
          ? 'SCORCHED EARTH'
          : 'COLD ESCAPE';
      const epilogue =
        endingId === 'broadcast_truth'
          ? "One hundred percent — it's out! My immunity ledger just hit every global frequency! Directive Nine is dead!"
          : endingId === 'scorched_earth'
          ? "Vance and Specimen-Zero — both down in the ash! Directive Nine's finished for good — welcome aboard Evac-Zero-Nine!"
          : "Hang on — pulling hard! Wheels up out of Sektor-Nine! You beat the firestorm — we're clear!";

      const session = ++cinematicSessionSeq;
      input.exitPointerLock();
      input.resetTransientStates();
      hud?.setInteractPrompt(null);
      hud?.updateWorldWaypoint(null);
      hud?.setScopeVignette(0);
      hud?.hideMilestoneBanner();
      cameraCtrl.setExternalCameraMode(true);
      player.syncVisibilityForCamera(cameraCtrl.mode);
      cinematics.playEndingFlyout(
        activeArena,
        endingTitle,
        epilogue,
        () => {
          if (session !== cinematicSessionSeq) return;
          finishCutsceneAndResumeCombat();
        },
        endingId
      );
      cinematics.update(0, cameraCtrl.perspCamera);
      hud?.updateCinematic(cinematics.state);
    },
    getCutsceneState: (): FPDebugCutsceneState => {
      const s = cinematics.state;
      const meta = cinematics.getDebugSnapshot();
      const ch = activeArena?.chopper?.group;
      const hr = player.rigged?.root;
      return {
        active: s.active,
        kind: s.kind,
        variant: meta.variant,
        eyebrow: s.eyebrow,
        title: s.title,
        subtitle: s.subtitle,
        dialogueSpeaker: s.dialogueSpeaker,
        dialogueLine: s.dialogueLine,
        shotLabel: s.shotLabel ?? '',
        progress: Number(s.progress.toFixed(3)),
        elapsed: meta.elapsed,
        duration: meta.duration,
        timeScale: Number(s.timeScale.toFixed(3)),
        musicIntensity: Number(s.musicIntensity.toFixed(3)),
        fadeAlpha: Number(s.fadeAlpha.toFixed(3)),
        flashAlpha: Number(s.flashAlpha.toFixed(3)),
        flashColor: s.flashColor,
        desaturate: Number(s.desaturate.toFixed(3)),
        skippable: s.skippable,
        stuntActorCount: meta.stuntActorCount,
        chopperVisible: Boolean(ch?.visible),
        chopperPos: ch
          ? [Number(ch.position.x.toFixed(2)), Number(ch.position.y.toFixed(2)), Number(ch.position.z.toFixed(2))]
          : [0, 0, 0],
        heroVisible: Boolean(hr?.visible),
        heroPos: hr
          ? [Number(hr.position.x.toFixed(2)), Number(hr.position.y.toFixed(2)), Number(hr.position.z.toFixed(2))]
          : [0, 0, 0],
        heroAction: player.rigged?.currentActionName ?? ''
      };
    },
    openHudEditor: (open: boolean) => {
      if (open) {
        hud?.openHudEditor();
      } else {
        hud?.closeHudEditor(true);
      }
    },
    applyHudPreset: (preset: '2thumb' | '3finger' | '4finger' | '4claw') => {
      const mapped: HudPresetId = preset === '4finger' ? '4claw' : preset;
      hud?.hudEditor.applyPreset(mapped, true);
    },
    triggerInteract: () => {
      return director.interactAt(player.position, player);
    },
    triggerChapterTransit: (arenaId: ArenaId) => {
      const nextChapter: 1 | 2 | 3 = arenaId === 'ward5' ? 1 : arenaId === 'sector7' ? 2 : 3;
      handleChapterTransit(arenaId, nextChapter, true);
    },
    setAds: (on: boolean) => {
      debugAdsOverride = on ? true : null;
      player.isAdsActive = on;
      input.externalAdsActive = on;
      if (!on) {
        input.touch.cancelAds();
      }
    },
    selectWeaponSlot: (slot: 0 | 1) => {
      player.selectWeaponSlot(slot);
    },
    triggerReload: () => {
      debugPulses.reload = true;
    },
    triggerMelee: () => {
      debugPulses.melee = true;
    },
    triggerSlide: () => {
      debugPulses.slide = true;
    },
    getNearbyInteractable: (): InteractablePrompt | null => {
      const found = director.getNearbyInteractable(player.position);
      return found ? { ...found } : null;
    },
    teleportPlayer: (x: number, z: number) => {
      const b = activeArena.bounds;
      const cx = THREE.MathUtils.clamp(x, b.minX + 0.5, b.maxX - 0.5);
      const cz = THREE.MathUtils.clamp(z, b.minZ + 0.5, b.maxZ - 0.5);
      const cy = activeArena.getGroundHeight(cx, cz);
      player.position.set(cx, cy, cz);
      lastPlayerSpeed = 0;
      physics.syncPlayerBody(player.position);
      if (player.rigged) {
        player.rigged.root.position.copy(player.position);
      }
      if (activeArena.worldStreamer) {
        activeArena.worldStreamer.update(cx, cz, true);
        instanceCuller.markDirty();
      }
      cameraCtrl.snapFollowPosition(player.position);
      rendererMgr.markShadowDirty();
      if (appState === 'playing' && !cinematics.isActive() && !transitInProgress) {
        hud?.setInteractPrompt(director.getNearbyInteractable(player.position));
      }
    },
    getSightNdc: (): FPDebugSightNdc => {
      const activeCam = cameraCtrl.activeCamera;
      activeCam.updateMatrixWorld(true);
      const sight = player.getSightWorldPosition(_sightTmp);
      const fov =
        activeCam instanceof THREE.PerspectiveCamera
          ? Number(activeCam.fov.toFixed(3))
          : 0;
      const weaponId = player.currentWeaponSpec.id;
      if (!sight) {
        return {
          ndcX: Number.NaN,
          ndcY: Number.NaN,
          fov,
          scopeIntensity: Number(player.adsScopeIntensity.toFixed(4)),
          weaponId
        };
      }
      sight.project(activeCam);
      return {
        ndcX: Number(sight.x.toFixed(6)),
        ndcY: Number(sight.y.toFixed(6)),
        fov,
        scopeIntensity: Number(player.adsScopeIntensity.toFixed(4)),
        weaponId
      };
    },
    getPlayerPoseDiag: (): FPDebugPlayerPoseDiag => {
      let bowWorldHeight = 0;
      if (player.rigged?.weaponSocket) {
        player.rigged.root.updateWorldMatrix(true, true);
        const wChild = player.rigged.weaponSocket.children[0];
        if (wChild) {
          _bowBoxTmp.setFromObject(wChild);
          if (!_bowBoxTmp.isEmpty()) {
            bowWorldHeight = Number((_bowBoxTmp.max.y - _bowBoxTmp.min.y).toFixed(4));
          }
        }
      }
      const pRuntime = player as unknown as { slideTimer?: number; grounded?: boolean };
      const slideTimerVal = typeof pRuntime.slideTimer === 'number' ? pRuntime.slideTimer : 0;
      const groundedVal = typeof pRuntime.grounded === 'boolean' ? pRuntime.grounded : true;
      return {
        spine2RotX: player.rigged?.spine2Bone ? Number(player.rigged.spine2Bone.rotation.x.toFixed(6)) : 0,
        headRotX: player.rigged?.headBone ? Number(player.rigged.headBone.rotation.x.toFixed(6)) : 0,
        fpsAnchorVisible: cameraCtrl.fpsViewmodelAnchor.visible,
        bowWorldHeight,
        isSprinting: player.isSprinting,
        isCrouching: Boolean(input.state.crouch || player.isSliding),
        slideTimer: Number(slideTimerVal.toFixed(4)),
        grounded: groundedVal,
        speed: Number(lastPlayerSpeed.toFixed(3)),
        stamina: Number(player.stamina.toFixed(2)),
        dead: player.dead
      };
    },
    getAiActivityDiag: (): FPDebugAiActivityDiag => {
      const zList: FPDebugZombieActivityDiag[] = zombies.agents.map((z) => ({
        id: z.id,
        kind: z.spec.id,
        state: z.state,
        pos: [
          Number(z.position.x.toFixed(2)),
          Number(z.position.y.toFixed(2)),
          Number(z.position.z.toFixed(2))
        ],
        hasTarget: z.targetActor !== null,
        hasLos: Boolean(z.hasTargetLos),
        anim: z.rigged?.currentActionName || z.currentAnim,
        alive: z.alive
      }));
      const hList: FPDebugHumanActivityDiag[] = humans.agents.map((h) => ({
        id: h.id,
        kind: h.spec.id,
        pos: [
          Number(h.position.x.toFixed(2)),
          Number(h.position.y.toFixed(2)),
          Number(h.position.z.toFixed(2))
        ],
        hasTarget: h.targetActor !== null,
        hasLos: Boolean(h.hasTargetLos),
        anim: h.rigged?.currentActionName || h.currentAnim,
        alive: h.alive
      }));
      return { zombies: zList, humans: hList };
    },
    simulateHitFrom: (
      worldX: number,
      worldZ: number,
      kind: 'bullet' | 'acid' | 'blast' = 'bullet'
    ): void => {
      _simHitTmp.set(worldX, 1.2, worldZ);
      const attackerFaction = kind === 'acid' ? 'INFECTED' : 'PURGE_CORPS';
      const attackerName =
        kind === 'acid'
          ? 'Bio-Spitter Acid'
          : kind === 'blast'
            ? 'Fuel Drum Blast'
            : 'Purge Rifleman';
      player.applyDamage(
        8,
        attackerFaction,
        attackerName,
        _simHitTmp,
        kind === 'acid',
        undefined,
        kind
      );
      hud?.updateDamageRadar(player.damageMarkers, player.position, cameraCtrl.yaw);
    },
    getActiveWaypoint: (): ActiveWaypoint | null => {
      const wp = director.getActiveWaypoint(player.position);
      return wp ? { ...wp } : null;
    },
    playWeaponSfx: (weaponId: AudioWeaponId): void => {
      audio.unlock();
      const prevCombatAudio = audio.combatAudioEnabled;
      audio.combatAudioEnabled = true;
      audio.playWeaponFire(weaponId, 1.0);
      audio.combatAudioEnabled = prevCombatAudio;
    },
    triggerVoiceTest: (
      line = 'Containment breach verified. Proceed to East Ambulance Gate.',
      role: VoiceRole = 'aegis'
    ): { voiceEnabled: boolean; eventCount: number } => {
      audio.unlock();
      audio.speakVoiceLine(line, role, true);
      return {
        voiceEnabled: audio.isVoiceEnabled(),
        eventCount: audio.eventLog.length
      };
    },
    setFixedStepMode: (enabled: boolean): void => {
      fixedStepMode = Boolean(enabled);
      if (fixedStepMode) {
        fixedSimTime = 0;
        audio.simClockSec = 0;
        audio.recordEvents = true;
        audio.eventLog = [];
        simAudioEvents.length = 0;
      } else {
        clearVirtualControls();
        lastPerfMs = performance.now();
        if (!captureMode) {
          audio.recordEvents = false;
        }
      }
    },
    stepFrame: (dtSec = 1 / 30): FPDebugStepResult => {
      const dt = Number.isFinite(dtSec) && dtSec > 0 ? Math.min(0.1, dtSec) : 1 / 30;
      stepSimulationAndRender(dt, false);
      const wState = player.currentWeaponState;
      return {
        simTime: Number(fixedSimTime.toFixed(4)),
        dc: rendererMgr.getDrawCalls(),
        arenaId: activeArenaId,
        chapter: director.view.chapter,
        hp: Math.round(player.hp),
        mag: wState.mag,
        reserve: wState.reserve,
        kills: factions.playerKills,
        score: director.view.score
      };
    },
    setLookAngles: (yaw: number, pitch: number): void => {
      if (!Number.isFinite(yaw) || !Number.isFinite(pitch)) return;
      const clampedPitch = THREE.MathUtils.clamp(pitch, cameraCtrl.minPitch, cameraCtrl.maxPitch);
      player.yaw = yaw;
      player.forward.set(Math.sin(yaw), 0, Math.cos(yaw)).normalize();
      cameraCtrl.yaw = yaw;
      cameraCtrl.pitch = clampedPitch;
      if (player.rigged && appState !== 'deploy') {
        player.rigged.root.rotation.y = yaw;
      }
    },
    setVirtualMove: (x: number, y: number, sprint = false, crouch = false): void => {
      const cx = Number.isFinite(x) ? THREE.MathUtils.clamp(x, -1, 1) : 0;
      const cy = Number.isFinite(y) ? THREE.MathUtils.clamp(y, -1, 1) : 0;
      virtualControls.moveX = cx;
      virtualControls.moveY = cy;
      virtualControls.sprint = Boolean(sprint);
      virtualControls.crouch = Boolean(crouch);
      virtualControls.moveActive =
        Math.abs(cx) > 0.001 || Math.abs(cy) > 0.001 || virtualControls.sprint || virtualControls.crouch;
    },
    setVirtualFire: (firing: boolean): void => {
      const next = Boolean(firing);
      if (next && !virtualControls.firing) {
        virtualControls.fireEdgePending = true;
      }
      virtualControls.firing = next;
    },
    aimAtNearestEnemy: (leadY?: number): boolean => {
      const originY =
        player.position.y +
        (cameraCtrl.mode === 'fps'
          ? player.isSliding
            ? 0.94
            : input.state.crouch
              ? 1.12
              : 1.66
          : player.isSliding
            ? 0.98
            : input.state.crouch
              ? 1.18
              : 1.62);
      _aimEyeTmp.set(player.position.x, originY, player.position.z);

      let bestActor: (typeof factions.actors)[number] | null = null;
      let bestDistSq = 65 * 65;
      let bestTargetY = 0;

      for (let i = 0; i < factions.actors.length; i++) {
        const a = factions.actors[i];
        if (!a.alive || a.faction === 'PLAYER_IMMUNE') continue;
        const offsetY =
          leadY !== undefined && Number.isFinite(leadY)
            ? leadY
            : Math.min(1.55, Math.max(0.85, a.height * 0.72));
        const ty = a.position.y + offsetY;
        const dx = a.position.x - _aimEyeTmp.x;
        const dy = ty - _aimEyeTmp.y;
        const dz = a.position.z - _aimEyeTmp.z;
        const dSq = dx * dx + dy * dy + dz * dz;
        if (dSq < 0.25 || dSq >= bestDistSq) continue;
        _aimTargetTmp.set(a.position.x, ty, a.position.z);
        if (!physics.hasLineOfSight(_aimEyeTmp, _aimTargetTmp)) continue;
        bestDistSq = dSq;
        bestActor = a;
        bestTargetY = ty;
      }

      if (!bestActor) return false;

      let aimX = bestActor.position.x - player.position.x;
      let aimZ = bestActor.position.z - player.position.z;
      let desiredYaw = Math.atan2(aimX, aimZ);

      // Account for TPS right-shoulder camera pivot so center reticle sits dead-on even at close range
      if (cameraCtrl.mode === 'tps') {
        const baseHoriz = Math.hypot(aimX, aimZ);
        if (baseHoriz > 1.6) {
          const shoulder = player.isAdsActive || debugAdsOverride === true ? 0.56 : 0.62;
          const pivotX = player.position.x - Math.cos(desiredYaw) * shoulder;
          const pivotZ = player.position.z + Math.sin(desiredYaw) * shoulder;
          aimX = bestActor.position.x - pivotX;
          aimZ = bestActor.position.z - pivotZ;
          desiredYaw = Math.atan2(aimX, aimZ);
        }
      }

      const horizDist = Math.max(0.25, Math.hypot(aimX, aimZ));
      const rawPitch = Math.atan2(bestTargetY - originY, horizDist) - cameraCtrl.recoilPitch * 0.45;
      const desiredPitch = THREE.MathUtils.clamp(
        rawPitch,
        Math.max(-0.72, cameraCtrl.minPitch),
        Math.min(0.78, cameraCtrl.maxPitch)
      );

      let yawDiff = desiredYaw - cameraCtrl.yaw;
      while (yawDiff > Math.PI) yawDiff -= Math.PI * 2;
      while (yawDiff < -Math.PI) yawDiff += Math.PI * 2;
      const maxYawStep = 0.36;
      const yawStep =
        Math.abs(yawDiff) < 0.015 ? yawDiff : THREE.MathUtils.clamp(yawDiff * 0.36, -maxYawStep, maxYawStep);
      const nextYaw = cameraCtrl.yaw + yawStep;

      const pitchDiff = desiredPitch - cameraCtrl.pitch;
      const pitchStep =
        Math.abs(pitchDiff) < 0.01 ? pitchDiff : THREE.MathUtils.clamp(pitchDiff * 0.36, -0.22, 0.22);
      const nextPitch = THREE.MathUtils.clamp(cameraCtrl.pitch + pitchStep, cameraCtrl.minPitch, cameraCtrl.maxPitch);

      cameraCtrl.yaw = nextYaw;
      if (cameraCtrl.mode === 'fps' || cameraCtrl.mode === 'tps') {
        cameraCtrl.pitch = nextPitch;
      }
      player.yaw = nextYaw;
      player.forward.set(Math.sin(nextYaw), 0, Math.cos(nextYaw)).normalize();
      if (player.rigged && appState !== 'deploy') {
        player.rigged.root.rotation.y = nextYaw;
      }
      return true;
    },
    getSimAudioEvents: (): FPDebugAudioEvent[] => simAudioEvents.map((e) => ({ ...e })),
    clearSimAudioEvents: (): void => {
      simAudioEvents.length = 0;
      audio.eventLog.length = 0;
      if (fixedStepMode) {
        fixedSimTime = 0;
        audio.simClockSec = 0;
      }
    },
    setThermalPreset: (id: ThermalPresetId | string): void => {
      applyThermalPreset(id, { persist: false, resetFpsToTierDefault: true });
    },
    setFpsCap: (fps: FpsCapOption | number): void => {
      rendererMgr.setFpsCap(fps);
      hud?.setFpsCapUI(rendererMgr.getActivePreset().fpsCap);
    },
    getAmmoState: (): FPDebugAmmoState => {
      const wState = player.currentWeaponState;
      const wSpec = player.currentWeaponSpec;
      let activePickups = 0;
      for (let i = 0; i < director.pickups.length; i++) {
        if (!director.pickups[i].collected) activePickups++;
      }
      return {
        weaponId: wSpec.id,
        mag: wState.mag,
        reserve: wState.reserve,
        maxReserve: player.getEffectiveMaxReserve(wSpec),
        isLowAmmo: player.isLowAmmo,
        activePickups
      };
    },
    setGearBuffs: (next: Partial<GearBuffSelection>, preserveVitals?: boolean): GearBuffSelection => {
      const merged: GearBuffSelection = {
        ext_mag: typeof next.ext_mag === 'boolean' ? next.ext_mag : gearBuffs.ext_mag,
        tac_scope: typeof next.tac_scope === 'boolean' ? next.tac_scope : gearBuffs.tac_scope,
        armor_stock: typeof next.armor_stock === 'boolean' ? next.armor_stock : gearBuffs.armor_stock,
        tac_grip: typeof next.tac_grip === 'boolean' ? next.tac_grip : gearBuffs.tac_grip
      };
      gearBuffs = merged;
      saveGearBuffs(gearBuffs);
      const keepVitals =
        preserveVitals !== undefined ? preserveVitals : appState === 'playing' || appState === 'paused';
      player.setGearBuffs(gearBuffs, keepVitals);
      hud?.setGearBuffsUI(gearBuffs);
      return player.getGearBuffs();
    },
    getGearBuffs: (): GearBuffSelection => player.getGearBuffs(),
    getAimAssistDiag: (): FPDebugAimAssistDiag => ({
      level: player.aimAssistLevel,
      active: player.aimAssistDiag.active,
      pulling: player.aimAssistDiag.pulling,
      targetName: player.aimAssistDiag.targetName,
      angleDeg: player.aimAssistDiag.angleDeg,
      pulledYawDeg: player.aimAssistDiag.pulledYawDeg,
      pulledPitchDeg: player.aimAssistDiag.pulledPitchDeg
    }),
    getVoiceManifestCount: (): number => ALL_VOICE_CLIP_IDS.length,
    grantPowerUp: (kind: CombatPowerUpKind = 'overdrive'): void => {
      player.grantPowerUp(kind);
      audio.playPowerUp();
      const od = Math.max(0, player.overdriveTimer);
      const dd = Math.max(0, player.doubleDamageTimer);
      if (od > 0 && dd > 0) {
        director.view.activePowerUpLabel = '⚡ OVERDRIVE · 🔥 2× DMG';
        director.view.activePowerUpSec = Math.max(od, dd);
      } else if (od > 0) {
        director.view.activePowerUpLabel = '⚡ OVERDRIVE';
        director.view.activePowerUpSec = od;
      } else if (dd > 0) {
        director.view.activePowerUpLabel = '🔥 2× OVERCHARGE';
        director.view.activePowerUpSec = dd;
      }
    },
    upgradeOverclock: (): 0 | 1 | 2 => {
      if (!director.tryOverclockAtArmory(player)) {
        const nextLevel = player.upgradeActiveWeaponOverclock();
        audio.playOverclock();
        director.view.overclockLevel = nextLevel;
        director.view.overclockCost = nextLevel === 0 ? 1500 : nextLevel === 1 ? 3500 : 0;
        director.view.canOverclock = nextLevel < 2 && director.view.score >= director.view.overclockCost;
        const tierLabel = nextLevel >= 2 ? 'WEAPON OVERCLOCK MK-III' : 'WEAPON OVERCLOCK MK-II';
        hud?.showMilestoneBanner('ARMORY OVERCLOCK', tierLabel, nextLevel >= 2 ? '#f59e0b' : '#38bdf8');
      }
      return player.weaponOverclockLevel;
    },
    triggerMedalTest: (
      countOrLabel?: number | string,
      opts?: { isHeadshot?: boolean; isBoss?: boolean; isSlideKill?: boolean }
    ): FPDebugMedalTestResult => {
      let killsToRecord = 2;
      let isHeadshot = Boolean(opts?.isHeadshot);
      let isBoss = Boolean(opts?.isBoss);
      let isSlideKill = Boolean(opts?.isSlideKill);
      let customLabel = '';

      if (typeof countOrLabel === 'number' && Number.isFinite(countOrLabel)) {
        killsToRecord = Math.max(1, Math.min(10, Math.round(countOrLabel)));
      } else if (typeof countOrLabel === 'string' && countOrLabel.trim().length > 0) {
        const upper = countOrLabel.trim().toUpperCase();
        if (upper.includes('BOSS')) {
          killsToRecord = 1;
          isBoss = true;
        } else if (upper.includes('UNSTOPPABLE') || upper.includes('8')) {
          killsToRecord = 8;
        } else if (upper.includes('RAMPAGE') || upper.includes('5')) {
          killsToRecord = 5;
        } else if (upper.includes('MULTI') || upper.includes('4')) {
          killsToRecord = 4;
        } else if (upper.includes('TRIPLE') || upper.includes('3')) {
          killsToRecord = 3;
        } else if (upper.includes('DOUBLE') || upper.includes('2')) {
          killsToRecord = 2;
        } else if (upper.includes('SLIDE')) {
          killsToRecord = 1;
          isSlideKill = true;
        } else if (upper.includes('DEADEYE') || upper.includes('HEAD')) {
          killsToRecord = 1;
          isHeadshot = true;
        } else {
          killsToRecord = 2;
          customLabel = upper;
        }
      } else if (isBoss || isHeadshot || isSlideKill) {
        killsToRecord = 1;
      }

      for (let i = 0; i < killsToRecord; i++) {
        director.recordPlayerKill({
          victimName: isBoss ? 'Specimen-0' : 'Purge Trooper',
          isHeadshot,
          isBoss,
          isSlideKill,
          victimFaction: isBoss ? 'INFECTED' : 'PURGE_CORPS'
        });
      }
      if (customLabel) {
        director.view.activeMedal = customLabel;
      }
      return {
        activeMedal: director.view.activeMedal,
        activeMedalColor: director.view.activeMedalColor,
        comboMultiplier: director.view.comboMultiplier
      };
    },
    getDirectorView: (): FPDebugDirectorView => {
      const { convoyPos, helipadPos, radioArchive, activeRadioMessage, ...rest } = director.view;
      return {
        ...rest,
        activeRadioMessage: activeRadioMessage ? { ...activeRadioMessage } : null,
        convoyPos: [
          Number(convoyPos.x.toFixed(2)),
          Number(convoyPos.y.toFixed(2)),
          Number(convoyPos.z.toFixed(2))
        ],
        helipadPos: [
          Number(helipadPos.x.toFixed(2)),
          Number(helipadPos.y.toFixed(2)),
          Number(helipadPos.z.toFixed(2))
        ],
        radioArchiveCount: radioArchive.length
      };
    },
    getEnemyHpList: (): FPDebugEnemyHpEntry[] => {
      const list: FPDebugEnemyHpEntry[] = [];
      for (let i = 0; i < zombies.agents.length; i++) {
        const z = zombies.agents[i];
        list.push({
          id: z.id,
          kind: z.spec.id,
          name: z.actor.name,
          faction: 'INFECTED',
          hp: Math.max(0, Math.round(z.hp)),
          maxHp: Math.round(z.maxHp),
          alive: z.alive,
          isBoss: Boolean(z.spec.isBoss)
        });
      }
      for (let i = 0; i < humans.agents.length; i++) {
        const h = humans.agents[i];
        list.push({
          id: h.id,
          kind: h.spec.id,
          name: h.actor.name,
          faction: 'PURGE_CORPS',
          hp: Math.max(0, Math.round(h.hp)),
          maxHp: Math.round(h.maxHp),
          alive: h.alive,
          isBoss: Boolean(h.spec.isBoss)
        });
      }
      return list;
    }
  };
  window.__FP_DEBUG__ = fpDebugApi;

  // Preserve backward-compatible inspection API for existing verification & gameplay capture scripts
  const legacyApi: Record<string, unknown> = {
    getState: () => ({
      appState,
      arenaId: activeArenaId,
      cameraMode: cameraCtrl.mode,
      survivor: player.profile.id,
      mode: director.mode,
      chapter: director.view.chapter,
      currentZone: director.currentZone?.name ?? director.view.currentZoneName ?? '',
      cinematicActive: cinematics.isActive(),
      playerPos: player.position.toArray(),
      hp: player.hp,
      armor: player.armor,
      zombies: zombies.activeCount,
      humans: humans.activeCount,
      crossfireKills: factions.crossfireKills,
      playerKills: factions.playerKills,
      stats: rendererMgr.getStats(),
      navReady: nav.ready,
      navOffMeshLinks: nav.offMeshLinkCount
    }),
    unlockAudioAndOpenMenu: () => {
      if (appState === 'playing' || appState === 'paused') {
        cleanupCombatForMenu();
      } else {
        audio.unlock();
        audio.setPaused(false);
      }
      preloadCoreVoiceClips(selectedSurvivor);
      deployTurntableTime = 0;
      setAppState('deploy');
      hud?.setScreen('deploy');
      player.position.copy(turntableOrigin);
      if (player.rigged) {
        player.rigged.root.position.copy(turntableOrigin);
        player.rigged.root.rotation.set(0, turntableAngleOverride ?? -0.22, 0);
        player.rigged.root.visible = true;
        player.rigged.layeredAnim?.revive();
        player.rigged.layeredAnim?.update(0.016, 0, false, false, false, false, 0, 0, false);
        player.rigged.mixer.update(0.016);
        assets.applyTacticalAimPose(player.rigged, -0.04, 0, false);
      }
    },
    selectArena: async (id: ArenaId) => {
      await switchArena(id);
    },
    selectSurvivor: async (id: SurvivorId) => {
      selectedSurvivor = id;
      deployTurntableTime = 0;
      preloadCoreVoiceClips(id);
      hud?.setSelectedSurvivor(id);
      await loadSurvivorSafe(id, appState === 'deploy' ? turntableOrigin : player.position);
    },
    deploy: async (mode?: GameModeId, survivor?: SurvivorId) => {
      if (survivor) {
        selectedSurvivor = survivor;
        hud?.setSelectedSurvivor(survivor);
      }
      if (mode) {
        selectedMode = mode;
      }
      hud?.setSelectedMode(selectedMode);
      await deployMatch();
    },
    setCameraMode: (m: CameraModeId) => {
      const resolved: CameraModeId = (m as string) === 'fps' ? 'fps' : 'tps';
      if (resolved === 'fps') player.freeLookActive = false;
      cameraCtrl.setMode(resolved);
      player.syncVisibilityForCamera(resolved);
      input.touch.setCameraMode(resolved);
      hud?.setCameraModeUI(resolved);
      syncOrbitPillUI();
    },
    setThermalPreset: (p: ThermalPresetId | string) => {
      applyThermalPreset(p, { persist: false, resetFpsToTierDefault: true });
    },
    setFpsCap: (fps: FpsCapOption | number) => {
      rendererMgr.setFpsCap(fps);
      hud?.setFpsCapUI(rendererMgr.getActivePreset().fpsCap);
    },
    setTouchMode: (mode: TouchVisibilityMode) => {
      input.touch.setVisibilityMode(mode);
      hud?.setTouchModeUI(mode);
      input.touch.syncVisibility(
        appState === 'playing' &&
          !endingModalOpen &&
          !matchEnded &&
          !hudEditorOpen &&
          !worldMapOpen &&
          !cinematics.isActive() &&
          !transitInProgress,
        input.gamepadConnected,
        input.isMobileBrowser
      );
    },
    setNightStorm: async (night: boolean) => {
      await applyLightingMode(night);
    },
    triggerExtraction: () => director.triggerExtractionClimax(player),
    setPause: (paused: boolean) => {
      fpDebugApi.togglePause(paused);
    },
    getOpenWorldStatus: () => fpDebugApi.getOpenWorldStatus(),
    getTheaterLzs: () => fpDebugApi.getTheaterLzs(),
    getHeliTransitStatus: () => fpDebugApi.getHeliTransitStatus(),
    flyToLz: (lzId: string) => fpDebugApi.flyToLz(lzId),
    skipCinematic: () => fpDebugApi.skipCinematic(),
    setWorldMapOpen: (open?: boolean) => fpDebugApi.setWorldMapOpen(open),
    toggleWorldMap: (open?: boolean) => fpDebugApi.toggleWorldMap(open),
    setCustomWaypoint: (x: number, z: number) => fpDebugApi.setCustomWaypoint(x, z),
    clearCustomWaypoint: () => fpDebugApi.clearCustomWaypoint(),
    teleportPlayer: (x: number, z: number) => fpDebugApi.teleportPlayer(x, z),
    triggerInteract: () => fpDebugApi.triggerInteract(),
    getActiveWaypoint: () => fpDebugApi.getActiveWaypoint(),
    setLookAngles: (yaw: number, pitch: number) => fpDebugApi.setLookAngles(yaw, pitch),
    setCaptureMode: (enabled: boolean) => {
      captureMode = enabled;
      audio.recordEvents = enabled;
      if (enabled) {
        audio.eventLog = [];
        audio.simClockSec = 0;
      }
    },
    setSimTimeScale: (scale: number) => {
      simTimeScale = Math.max(0.05, Math.min(2.0, scale));
    },
    startRealtimeAudioLog: () => {
      audio.resetWallClock();
    },
    setVirtualInput: (override: Partial<UnifiedInput['state']> | null, device?: UnifiedInput['activeDevice']) => {
      virtualInputOverride = override;
      if (device) input.activeDevice = device;
    },
    getAudioEvents: () => audio.eventLog,
    stepCaptureFrame: (dtSec: number, skipRender = false) => stepSimulationAndRender(dtSec, skipRender),
    getAudioStream: () => audio.getAudioStream(),
    openPoseLab: () => openPoseLab(),
    closePoseLab: () => closePoseLab(),
    setPoseLabPose: (id: PoseLabPoseId) => poseLab.setPose(id),
    setPoseLabAngle: (id: PoseLabAngleId) => poseLab.setAngle(id),
    setPoseLabProgress: (p: number | null) => poseLab.setProgressOverride(p),
    showShowcaseEnemy: (id: ZombieCategoryId | HumanClassId) => showShowcaseEnemy(id),
    clearShowcaseEnemy: () => clearShowcaseEnemy(),
    getCharDiagnostics: () => {
      const d = rendererMgr.getDiagnostics();
      const preset = rendererMgr.getActivePreset();
      const dists = activeArena?.worldStreamer?.getDistricts() ?? [];
      const activeDistricts: string[] = [];
      for (let i = 0; i < dists.length; i++) {
        if (dists[i].active) activeDistricts.push(dists[i].id);
      }
      const activePointLights = vfx.getActiveLightCount() + (activeArena?.getActiveLightCount?.() ?? 0);
      return {
        backend: d.backend,
        antialias: d.antialias,
        dpr: d.dpr,
        effectiveDpr: d.effectiveDpr,
        dynamicScale: d.dynamicScale,
        presetId: d.presetId,
        fpsCap: d.fpsCap,
        shadowMapSize: d.shadowMapSize,
        shadowDistance: d.shadowDistance,
        shadowFrustumHalfM: d.shadowFrustumHalfM,
        staticShadowCache: d.staticShadowCache,
        postFxEnabled: d.postFxEnabled,
        bloomEnabled: d.bloomEnabled,
        bloomThreshold: d.bloomThreshold,
        bloomStrength: d.bloomStrength,
        hdriTier: d.hdriTier,
        activeHdri: d.activeHdri,
        farPlane: d.farPlane,
        skylineRadius: d.skylineRadius,
        fogDensity: d.fogDensity,
        activePointLights,
        pointLightBudget: d.pointLightBudget,
        maxAnisotropy: d.maxAnisotropy,
        wetClearcoatScale: d.wetClearcoatScale,
        meshPhysicalCount: getTrackedPhysicalMaterialCount(),
        maxDecals: preset.maxDecals,
        maxZombies: preset.maxZombies,
        maxHumans: preset.maxHumans,
        isSoftwareRasterizer: d.isSoftwareRasterizer,
        gpuRenderer: d.gpuRenderer,
        drawCalls: d.drawCalls,
        triangles: d.triangles,
        activeDistricts,
        activeDistrictCount: activeDistricts.length,
        heroName: showcaseEnemyId ? `enemy:${showcaseEnemyId}` : player.profile.id,
        playerPos: [
          Number(player.position.x.toFixed(2)),
          Number(player.position.y.toFixed(2)),
          Number(player.position.z.toFixed(2))
        ]
      };
    },
    setFreeLook: (active: boolean) => {
      if (Boolean(active) !== player.freeLookActive) {
        player.toggleFreeLook();
        syncOrbitPillUI();
      }
    },
    player,
    cameraCtrl,
    cinematics,
    factions,
    vfx,
    audio,
    zombies,
    humans,
    director,
    input,
    physics,
    rendererMgr
  };
  Object.defineProperty(legacyApi, 'sector', {
    get: () => activeArena,
    enumerable: true
  });
  window.__FALSE_POSITIVE__ = legacyApi;

  // Zero-allocation actor frustum + corridor distance + staggered 3-ray BVH wall-occlusion culling
  const ENDING_FLYOUT_MAX_Z_MINIONS = 5;
  const ENDING_FLYOUT_MAX_H_MINIONS = 3;
  const _occRayDir = new THREE.Vector3();
  const actorOccludedCache = new WeakMap<object, boolean>();
  let actorCullFrameCounter = 0;

  function isActorWallOccluded(
    camPos: THREE.Vector3,
    ax: number,
    ay: number,
    az: number,
    isBoss: boolean
  ): boolean {
    const dx = ax - camPos.x;
    const dz = az - camPos.z;
    const hLen = Math.hypot(dx, dz);
    const rx = hLen > 0.001 ? -dz / hLen : 1;
    const rz = hLen > 0.001 ? dx / hLen : 0;
    const sideW = isBoss ? 0.72 : 0.55;
    const chestH = isBoss ? 1.45 : 1.15;
    const topH = isBoss ? 2.15 : 1.65;

    // Ray 1: Center chest (short-circuits immediately for visible enemies — only 1 ray needed!)
    _occRayDir.set(dx, ay + chestH - camPos.y, dz);
    let dist = _occRayDir.length();
    if (dist <= 1.5) return false;
    _occRayDir.divideScalar(dist);
    if (physics.raycastStatic(camPos, _occRayDir, dist) >= dist - 1.25) return false;

    // Ray 2: Left-top shoulder/head
    _occRayDir.set(ax + rx * sideW - camPos.x, ay + topH - camPos.y, az + rz * sideW - camPos.z);
    dist = _occRayDir.length();
    if (dist <= 1.5) return false;
    _occRayDir.divideScalar(dist);
    if (physics.raycastStatic(camPos, _occRayDir, dist) >= dist - 1.25) return false;

    // Ray 3: Right-top shoulder/head
    _occRayDir.set(ax - rx * sideW - camPos.x, ay + topH - camPos.y, az - rz * sideW - camPos.z);
    dist = _occRayDir.length();
    if (dist <= 1.5) return false;
    _occRayDir.divideScalar(dist);
    if (physics.raycastStatic(camPos, _occRayDir, dist) >= dist - 1.25) return false;

    // All 3 sightline rays hit solid static architecture >= 1.25m in front of the enemy
    return true;
  }

  function applyActorFrustumCulling(renderCam: THREE.Camera, endingFlyoutActive = false): void {
    renderCam.updateMatrixWorld();
    _cullProjMatrix.multiplyMatrices(renderCam.projectionMatrix, renderCam.matrixWorldInverse);
    _cullFrustum.setFromProjectionMatrix(_cullProjMatrix);
    actorCullFrameCounter = (actorCullFrameCounter + 1) % 60000;
    const isFlyout = endingFlyoutActive;
    const allowWallOcclusion = !isFlyout && !cinematics.isActive();
    const camPos = renderCam.position;
    const isMob = rendererMgr.isMobileDevice || rendererMgr.getActivePreset().maxDrawCallsBudget <= 100;
    const maxDistSq = isFlyout
      ? 38 * 38
      : activeArenaId === 'ward5'
        ? isMob
          ? 32 * 32
          : 40 * 40
        : activeArenaId === 'new_meridian'
          ? isMob
            ? 36 * 36
            : 76 * 76
          : activeArenaId === 'sektor9'
            ? isMob
              ? 44 * 44
              : 66 * 66
            : isMob
              ? 52 * 52
              : 95 * 95;
    const refPos = isFlyout
      ? activeArena.helipadCenter
      : cinematics.isActive()
        ? renderCam.position
        : player.position;
    const refX = refPos.x;
    const refZ = refPos.z;
    const suppressR = cinematics.getLiveActorSuppressionSphere(_suppressSpherePos);
    const suppressRSq = suppressR * suppressR;
    let visibleFlyoutZ = 0;
    let visibleFlyoutH = 0;

    for (let i = 0; i < zombies.agents.length; i++) {
      const z = zombies.agents[i];
      if (!z.rigged) continue;
      if (!z.alive && z.deathTimer <= 0) {
        z.rigged.root.visible = false;
        continue;
      }
      if (suppressRSq > 0) {
        const sdx = z.position.x - _suppressSpherePos.x;
        const sdz = z.position.z - _suppressSpherePos.z;
        if (sdx * sdx + sdz * sdz < suppressRSq) {
          z.rigged.root.visible = false;
          continue;
        }
      }
      if (!z.spec.isBoss) {
        if (isFlyout && (!z.alive || visibleFlyoutZ >= ENDING_FLYOUT_MAX_Z_MINIONS)) {
          z.rigged.root.visible = false;
          continue;
        }
        const dx = z.position.x - refX;
        const dz = z.position.z - refZ;
        if (dx * dx + dz * dz > maxDistSq) {
          z.rigged.root.visible = false;
          continue;
        }
      }
      _cullSphere.center.set(z.position.x, z.position.y + 1.05, z.position.z);
      _cullSphere.radius = 2.2;
      let inView = _cullFrustum.intersectsSphere(_cullSphere);
      if (inView && allowWallOcclusion) {
        const cdx = z.position.x - camPos.x;
        const cdy = z.position.y - camPos.y;
        const cdz = z.position.z - camPos.z;
        const camDistSq = cdx * cdx + cdy * cdy + cdz * cdz;
        if (camDistSq <= 110.25) {
          // <= 10.5m: always visible for zero corner-peek pop-in
          actorOccludedCache.set(z, false);
        } else {
          const cached = actorOccludedCache.get(z);
          const stride = cached === true && camDistSq <= 256 ? 2 : 4;
          let occluded = cached ?? false;
          if (cached === undefined || (actorCullFrameCounter + i) % stride === 0) {
            occluded = isActorWallOccluded(camPos, z.position.x, z.position.y, z.position.z, Boolean(z.spec.isBoss));
            actorOccludedCache.set(z, occluded);
          }
          if (occluded) inView = false;
        }
      }
      z.rigged.root.visible = inView;
      if (isFlyout && !z.spec.isBoss && inView) {
        visibleFlyoutZ++;
      }
    }
    for (let i = 0; i < humans.agents.length; i++) {
      const h = humans.agents[i];
      if (!h.rigged) continue;
      if (!h.alive && h.deathTimer <= 0) {
        h.rigged.root.visible = false;
        if (isFlyout && h.laserLine) h.laserLine.visible = false;
        continue;
      }
      if (suppressRSq > 0) {
        const sdx = h.position.x - _suppressSpherePos.x;
        const sdz = h.position.z - _suppressSpherePos.z;
        if (sdx * sdx + sdz * sdz < suppressRSq) {
          h.rigged.root.visible = false;
          if (h.laserLine) h.laserLine.visible = false;
          continue;
        }
      }
      if (!h.spec.isBoss) {
        if (isFlyout && (!h.alive || visibleFlyoutH >= ENDING_FLYOUT_MAX_H_MINIONS)) {
          h.rigged.root.visible = false;
          if (h.laserLine) h.laserLine.visible = false;
          continue;
        }
        const dx = h.position.x - refX;
        const dz = h.position.z - refZ;
        if (dx * dx + dz * dz > maxDistSq) {
          h.rigged.root.visible = false;
          if (h.laserLine) h.laserLine.visible = false;
          continue;
        }
      }
      _cullSphere.center.set(h.position.x, h.position.y + 1.05, h.position.z);
      _cullSphere.radius = 2.2;
      let inView = _cullFrustum.intersectsSphere(_cullSphere);
      if (inView && allowWallOcclusion) {
        const cdx = h.position.x - camPos.x;
        const cdy = h.position.y - camPos.y;
        const cdz = h.position.z - camPos.z;
        const camDistSq = cdx * cdx + cdy * cdy + cdz * cdz;
        if (camDistSq <= 110.25) {
          actorOccludedCache.set(h, false);
        } else {
          const cached = actorOccludedCache.get(h);
          const stride = cached === true && camDistSq <= 256 ? 2 : 4;
          let occluded = cached ?? false;
          if (cached === undefined || (actorCullFrameCounter + i + 2) % stride === 0) {
            occluded = isActorWallOccluded(camPos, h.position.x, h.position.y, h.position.z, Boolean(h.spec.isBoss));
            actorOccludedCache.set(h, occluded);
          }
          if (occluded) inView = false;
        }
      }
      h.rigged.root.visible = inView;
      if (!inView && h.laserLine) {
        h.laserLine.visible = false;
      }
      if (isFlyout && !h.spec.isBoss && inView) {
        visibleFlyoutH++;
      }
    }
  }

  /**
   * Per-instance camera frustum + distance culler for static props & 360° skyline + indoor Ward 5 skyline occlusion.
   * Must run AFTER `rendererMgr.updateSunTarget(...)` so `isShadowUpdatePending()` accurately reflects shadow-rebake frames.
   */
  function applySceneInstanceAndSkylineCulling(
    renderCam: THREE.Camera,
    cutsceneActive = false,
    frustumReady = false
  ): void {
    if (!frustumReady) {
      renderCam.updateMatrixWorld();
      _cullProjMatrix.multiplyMatrices(renderCam.projectionMatrix, renderCam.matrixWorldInverse);
      _cullFrustum.setFromProjectionMatrix(_cullProjMatrix);
    }

    // Inside solid-walled Ward 5 hospital (standalone x < 34 OR New Meridian x in [-186..-124], |z| <= 44),
    // exterior 360° skyline is 100% occluded -> 0 skyline draw calls & tris!
    const inNewMeridianWard5 =
      activeArenaId === 'new_meridian' &&
      renderCam.position.x >= -186 &&
      renderCam.position.x <= -124 &&
      Math.abs(renderCam.position.z) <= 44;
    const wantSkyline = !(
      !cutsceneActive &&
      ((activeArenaId === 'ward5' && renderCam.position.x < 34) || inNewMeridianWard5)
    );
    if (wantSkyline !== lastSkylineVisible) {
      lastSkylineVisible = wantSkyline;
      rendererMgr.atmosphere.setSkylineVisible(wantSkyline);
      instanceCuller.markDirty();
    }

    const isMobProp = rendererMgr.isMobileDevice || rendererMgr.getActivePreset().maxDrawCallsBudget <= 100;
    const maxPropDist = cutsceneActive
      ? Number.POSITIVE_INFINITY
      : activeArenaId === 'ward5'
        ? isMobProp
          ? 52
          : 68
        : activeArenaId === 'new_meridian'
          ? inNewMeridianWard5
            ? isMobProp
              ? 68
              : 72
            : isMobProp
              ? 64
              : 90
          : activeArenaId === 'sektor9'
            ? isMobProp
              ? 68
              : 98
            : isMobProp
              ? 80
              : 125;
    instanceCuller.update(renderCam, _cullFrustum, maxPropDist, rendererMgr.isShadowUpdatePending());
  }

  // =========================================================================
  // MAIN FRAME LOOP (Thermal FPS Cap + Zero Per-Frame Allocations)
  // =========================================================================
  let lastPerfMs = performance.now();

  function stepSimulationAndRender(dt: number, skipRender = false): void {
    try {
      stepSimulationAndRenderInner(dt, skipRender);
    } finally {
      if (fixedStepMode) {
        fixedSimTime += dt;
        audio.simClockSec = fixedSimTime;
      }
    }
  }

  function stepSimulationAndRenderInner(dt: number, skipRender = false): void {
    const simStartMs = performance.now();
    const frameDeltaMs = dt * 1000;
    const nowEndedBeforeStep = matchEnded || director.view.victory || !player.alive;
    const openingVideoPlaying = Boolean(hud?.isOpeningVideoActive());
    const cinematicPlaying = cinematics.isActive() || transitInProgress || openingVideoPlaying;
    const combatPaused =
      appState !== 'playing' ||
      deployInProgress ||
      endingModalOpen ||
      nowEndedBeforeStep ||
      hudEditorOpen ||
      worldMapOpen ||
      cinematicPlaying;

    audio.setPaused(
      appState === 'paused' || hudEditorOpen || worldMapOpen || endingModalOpen || nowEndedBeforeStep
    );
    audio.combatAudioEnabled = !combatPaused;

    if (appState !== 'paused' && !hudEditorOpen && !worldMapOpen) {
      timeSec += dt;
    }
    if (fixedStepMode) {
      audio.simClockSec = fixedSimTime;
    } else if (!combatPaused) {
      audio.simClockSec += dt;
    }

    input.touch.setCameraMode(cameraCtrl.mode);
    input.touch.syncVisibility(
      appState === 'playing' &&
        !deployInProgress &&
        !endingModalOpen &&
        !nowEndedBeforeStep &&
        !hudEditorOpen &&
        !worldMapOpen &&
        !cinematicPlaying,
      input.gamepadConnected,
      input.isMobileBrowser
    );

    const st = input.poll(dt);
    if (virtualInputOverride) {
      Object.assign(st, virtualInputOverride);
    }
    if (virtualControls.moveActive) {
      st.moveX = virtualControls.moveX;
      st.moveY = virtualControls.moveY;
      st.sprint = virtualControls.sprint;
      st.crouch = virtualControls.crouch;
    }
    if (virtualControls.firing) {
      st.firing = true;
      st.firePressed = true;
      if (
        virtualControls.fireEdgePending ||
        (!player.currentWeaponSpec.automatic &&
          player.currentWeaponSpec.id !== 'compound_bow' &&
          player.fireCooldown <= 0)
      ) {
        st.fireJustPressed = true;
        virtualControls.fireEdgePending = false;
      }
    }
    if (debugAdsOverride === true) {
      st.ads = true;
    }
    if (debugPulses.fire) {
      st.firing = true;
      st.firePressed = true;
      st.fireJustPressed = true;
      debugPulses.fire = false;
    }
    if (debugPulses.perk) {
      st.perkJustPressed = true;
      debugPulses.perk = false;
    }
    if (debugPulses.flare) {
      st.flareJustPressed = true;
      debugPulses.flare = false;
    }
    if (debugPulses.reload) {
      st.reloadJustPressed = true;
      debugPulses.reload = false;
    }
    if (debugPulses.melee) {
      st.meleeJustPressed = true;
      debugPulses.melee = false;
    }
    if (debugPulses.slide) {
      st.slideJustPressed = true;
      debugPulses.slide = false;
    }
    if (debugPulses.throwFrag) {
      st.throwFragJustReleased = true;
      debugPulses.throwFrag = false;
    }
    if (debugPulses.throwSmoke) {
      st.throwSmokeJustReleased = true;
      debugPulses.throwSmoke = false;
    }

    hud?.updateGamepadBanner(input.gamepadConnected, input.gamepadLabel);

    if (appState === 'start') {
      if (cameraCtrl.fpsViewmodelAnchor.visible) {
        player.setShowcaseMode(true);
      }
      if (hud?.handleStartGateInput(st)) return;

      const ang = timeSec * 0.14;
      const b = activeArena.bounds;
      const orbitRx = Math.min(44, (b.maxX - b.minX) * 0.3);
      const orbitRz = Math.min(34, (b.maxZ - b.minZ) * 0.3);
      if (Math.abs(cameraCtrl.perspCamera.fov - 38) > 0.01) {
        cameraCtrl.perspCamera.fov = 38;
        cameraCtrl.perspCamera.updateProjectionMatrix();
      }
      cameraCtrl.perspCamera.position.set(
        _arenaCenter.x + Math.cos(ang) * orbitRx,
        24,
        _arenaCenter.z + Math.sin(ang) * orbitRz
      );
      cameraCtrl.perspCamera.lookAt(_arenaCenter.x, 1.5, _arenaCenter.z - 4);

      cameraCtrl.perspCamera.getWorldDirection(_camForward);
      audio.setListenerPose(cameraCtrl.perspCamera.position, _camForward);
      audio.setMusicIntensity(0);

      activeArena.update(dt, timeSec, rendererMgr.isNightMode(), _arenaCenter.x, _arenaCenter.z);
      activeArena.updateVisuals(timeSec, 42, false);
      rendererMgr.atmosphere.update(dt, timeSec, cameraCtrl.perspCamera.position, rendererMgr.sunLight);
      updateArenaWetnessUniforms(
        timeSec,
        activeArenaId !== 'ward5' && rendererMgr.atmosphere.isRainActive() ? 1.0 : 0.0,
        rendererMgr.isNightMode() ? 1.0 : 0.72
      );
      vfx.clearContactShadows();
      rendererMgr.updateSunTarget(_arenaCenter);
      if (!skipRender) {
        applySceneInstanceAndSkylineCulling(cameraCtrl.perspCamera, true, false);
        rendererMgr.render(cameraCtrl.perspCamera, frameDeltaMs, performance.now() - simStartMs);
      }
      return;
    }

    if (appState === 'poselab') {
      if (cameraCtrl.fpsViewmodelAnchor.visible) {
        player.setShowcaseMode(true);
      }
      if (showcaseEnemyRig) {
        if (player.rigged) player.rigged.root.visible = false;
        showcaseEnemyRig.root.visible = true;
        showcaseEnemyRig.root.position.copy(turntableOrigin);
        showcaseEnemyRig.root.rotation.set(0, 0, 0);
        if (showcaseEnemyIsZombie && showcaseEnemyId) {
          showcaseEnemyRig.mixer.update(dt);
          assets.applyZombieHunchPose(showcaseEnemyRig, showcaseEnemyId as ZombieCategoryId, timeSec, 0, 0);
        } else {
          assets.restorePreAimPose(showcaseEnemyRig);
          showcaseEnemyRig.mixer.update(dt);
          assets.applyTacticalAimPose(showcaseEnemyRig, -0.04, 0, false);
        }
        poseLab.updateShowcaseCamera(showcaseEnemyRig, turntableOrigin, cameraCtrl.perspCamera);
      } else {
        poseLab.updatePoseAndCamera(
          dt,
          player.rigged,
          turntableOrigin,
          cameraCtrl.perspCamera,
          assets
        );
      }
      activeArena.update(0, timeSec, rendererMgr.isNightMode(), turntableOrigin.x, turntableOrigin.z);
      activeArena.updateVisuals(timeSec, 42, false);
      syncOpenWorldMenuChopperVisibility();
      if (rendererMgr.isMobileDevice || !rendererMgr.getActivePreset().shadowsEnabled) {
        vfx.updateContactShadows(player, null, null);
      } else {
        vfx.clearContactShadows();
      }
      rendererMgr.updateSunTarget(turntableOrigin);
      if (!skipRender) {
        applySceneInstanceAndSkylineCulling(cameraCtrl.perspCamera, false, false);
        rendererMgr.render(cameraCtrl.perspCamera, frameDeltaMs, performance.now() - simStartMs);
      }
      return;
    }

    if (appState === 'deploy') {
      if (cameraCtrl.fpsViewmodelAnchor.visible) {
        player.setShowcaseMode(true);
      }
      if (hud?.handleDeployMenuInput(st) && appState !== 'deploy') {
        return;
      }

      if (!hudEditorOpen) {
        deployTurntableTime += dt;
      }
      if (player.rigged) {
        player.rigged.root.position.copy(turntableOrigin);
        const targetYaw =
          turntableAngleOverride !== null
            ? turntableAngleOverride
            : -0.22 + Math.sin(deployTurntableTime * 0.55) * 0.34;
        player.rigged.root.rotation.set(0, targetYaw, 0);
        // Never run additive aim pose on frozen frames (hudEditorOpen || dt <= 0) -> 0.0000 spine drift!
        if (!hudEditorOpen && dt > 0) {
          player.rigged.layeredAnim?.update(dt, 0, false, false, false, false, 0, 0, false);
          player.rigged.mixer.update(dt);
          assets.applyTacticalAimPose(player.rigged, -0.04, 0, false);
        }
      }

      if (Math.abs(cameraCtrl.perspCamera.fov - 34) > 0.01) {
        cameraCtrl.perspCamera.fov = 34;
        cameraCtrl.perspCamera.updateProjectionMatrix();
      }
      cameraCtrl.perspCamera.position.set(turntableOrigin.x, turntableOrigin.y + 1.52, turntableOrigin.z + 4.15);
      cameraCtrl.perspCamera.lookAt(turntableOrigin.x, turntableOrigin.y + 1.02, turntableOrigin.z);

      cameraCtrl.perspCamera.getWorldDirection(_camForward);
      audio.setListenerPose(cameraCtrl.perspCamera.position, _camForward);
      audio.setMusicIntensity(hudEditorOpen ? 0 : 0.12);
      audio.updateMusic(hudEditorOpen ? 0 : dt);

      activeArena.update(hudEditorOpen ? 0 : dt, timeSec, rendererMgr.isNightMode(), turntableOrigin.x, turntableOrigin.z);
      activeArena.updateVisuals(timeSec, 42, false);
      syncOpenWorldMenuChopperVisibility();
      rendererMgr.atmosphere.update(
        hudEditorOpen ? 0 : dt,
        timeSec,
        cameraCtrl.perspCamera.position,
        rendererMgr.sunLight
      );
      updateArenaWetnessUniforms(
        timeSec,
        activeArenaId !== 'ward5' && rendererMgr.atmosphere.isRainActive() ? 1.0 : 0.0,
        rendererMgr.isNightMode() ? 1.0 : 0.72
      );
      if (rendererMgr.isMobileDevice || !rendererMgr.getActivePreset().shadowsEnabled) {
        vfx.updateContactShadows(player, null, null);
      } else {
        vfx.clearContactShadows();
      }
      rendererMgr.updateSunTarget(turntableOrigin);
      if (!skipRender) {
        applySceneInstanceAndSkylineCulling(cameraCtrl.perspCamera, false, false);
        rendererMgr.render(cameraCtrl.perspCamera, frameDeltaMs, performance.now() - simStartMs);
      }
      return;
    }

    if (appState === 'paused') {
      lastPlayerSpeed = 0;
      hudOptions.scopeIntensity = 0;
      hudOptions.enemyGrenadePos = null;
      hudOptions.camera = cameraCtrl.activeCamera;
      hud?.updateWorldWaypoint(null);
      hud?.setScopeVignette(0);
      if (!hudEditorOpen && (st.pauseJustPressed || st.menuBack)) {
        resumeFromPause();
      }
      if (!skipRender) {
        cameraCtrl.activeCamera.getWorldDirection(_camForward);
        rendererMgr.render(cameraCtrl.activeCamera, frameDeltaMs, performance.now() - simStartMs);
        hud?.updateCombatHUD(
          0,
          player,
          cameraCtrl.mode,
          false,
          factions,
          zombies,
          humans,
          director,
          rendererMgr.getStats(),
          input,
          hudOptions
        );
      }
      return;
    }

    // Guard async redeploy/retry frames so old combat state never triggers KIA or enemy damage mid-transition
    if (deployInProgress) {
      lastPlayerSpeed = 0;
      hud?.updateWorldWaypoint(null);
      hud?.setScopeVignette(0);
      hud?.setInteractPrompt(null);
      input.setInteractPromptActive(false);
      if (!skipRender) {
        rendererMgr.render(cameraCtrl.activeCamera, frameDeltaMs, performance.now() - simStartMs);
      }
      return;
    }

    // Playing state — 3D Story Cutscenes / 1080p Opening Video / Chapter Gate Transit / Ending Flyout (combat & damage paused!)
    if (cinematics.isActive() || transitInProgress || openingVideoPlaying) {
      lastPlayerSpeed = 0;
      hud?.updateWorldWaypoint(null);
      hud?.setScopeVignette(0);

      if ((cinematics.isActive() || openingVideoPlaying) && hud?.handleCinematicInput(st)) {
        st.jumpJustPressed = false;
        st.pauseJustPressed = false;
        st.menuConfirm = false;
        st.menuStart = false;
      }

      if (openingVideoPlaying && !cinematics.isActive()) {
        hud?.setInteractPrompt(null);
        input.setInteractPromptActive(false);
        audio.setMusicIntensity(0);
        audio.updateMusic(dt);
        return;
      }

      if (cinematics.isActive()) {
        cameraCtrl.setExternalCameraMode(true);
        player.syncVisibilityForCamera(cameraCtrl.mode);
        const kindBeforeUpdate = cinematics.state.kind;
        cinematics.update(dt, cameraCtrl.perspCamera);

        const cinState = cinematics.state;
        const scaledDt = dt * Math.max(0.05, Math.min(2.0, cinState.timeScale));
        if (!hudEditorOpen) {
          cutsceneClockSec += scaledDt;
        }

        if (!cinematics.isActive() && transitInProgress) {
          hud?.updateCinematic(_transitHoldOverlay);
        } else {
          hud?.updateCinematic(cinematics.isActive() ? cinState : null);
        }
        hud?.setInteractPrompt(null);
        input.setInteractPromptActive(false);

        cameraCtrl.perspCamera.getWorldDirection(_camForward);
        audio.setListenerPose(cameraCtrl.perspCamera.position, _camForward);
        audio.setMusicIntensity(cinState.musicIntensity);
        audio.updateMusic(dt);

        if (dt > 0 && !hudEditorOpen) {
          // Keep sparks, fireballs, embers, tracers, shockwaves & flare smoke ALIVE at dynamic slow-mo timeScale!
          vfx.update(scaledDt, noopCutsceneFlareSound, noopCutsceneLureDetonate, cameraCtrl.perspCamera.position);

          if (player.alive && player.rigged && !cinematics.isHeroUnderCutsceneControl()) {
            player.rigged.mixer.update(scaledDt);
            assets.applyTacticalAimPose(player.rigged, -0.04, 0, false);
          }
          // Advance alive zombie & human animation mixers at scaledDt so background enemies breathe/idle naturally (zero T-pose!)
          for (let i = 0; i < zombies.agents.length; i++) {
            const z = zombies.agents[i];
            if (!z.alive || !z.rigged) continue;
            z.rigged.root.rotation.y = z.yaw;
            z.rigged.mixer.update(scaledDt);
            assets.applyZombieHunchPose(z.rigged, z.spec.id, cutsceneClockSec, z.seedPhase, 0);
          }
          for (let i = 0; i < humans.agents.length; i++) {
            const h = humans.agents[i];
            if (!h.alive || !h.rigged) continue;
            h.rigged.root.rotation.y = h.yaw;
            h.rigged.mixer.update(scaledDt);
            assets.applyTacticalAimPose(h.rigged, h.isPerchedSniper ? -0.22 : 0, 0, false);
          }
        }
        const heliPos =
          kindBeforeUpdate === 'heli_transit'
            ? cinematics.getActiveChopperWorldPosition(_heliStreamPos)
            : null;
        if (heliPos && activeArena.worldStreamer?.update(heliPos.x, heliPos.z)) {
          instanceCuller.markDirty();
        }
        activeArena.update(
          scaledDt,
          cutsceneClockSec,
          rendererMgr.isNightMode(),
          heliPos ? heliPos.x : player.position.x,
          heliPos ? heliPos.z : player.position.z
        );
        if (!cinematics.isChopperUnderCutsceneControl() && kindBeforeUpdate !== 'ending_flyout') {
          activeArena.updateVisuals(cutsceneClockSec, director.view.chopperAltitude, director.view.extractionActive);
        }
        rendererMgr.atmosphere.update(scaledDt, cutsceneClockSec, cameraCtrl.perspCamera.position, rendererMgr.sunLight);
        updateArenaWetnessUniforms(
          cutsceneClockSec,
          activeArenaId !== 'ward5' && rendererMgr.atmosphere.isRainActive() ? 1.0 : 0.0,
          rendererMgr.isNightMode() ? 1.0 : 0.72
        );

        if (!skipRender) {
          syncOverheadCeilings(false);
          applyActorFrustumCulling(cameraCtrl.perspCamera, kindBeforeUpdate === 'ending_flyout');
          const shadowsOn = !rendererMgr.isMobileDevice && rendererMgr.getActivePreset().shadowsEnabled;
          vfx.updateContactShadows(player, zombies.agents, humans.agents, shadowsOn);
          rendererMgr.updateSunTarget(
            heliPos
              ? heliPos
              : kindBeforeUpdate === 'ending_flyout'
              ? activeArena.helipadCenter
              : player.rigged
              ? player.rigged.root.position
              : player.position
          );
          applySceneInstanceAndSkylineCulling(cameraCtrl.perspCamera, true, true);
          rendererMgr.render(cameraCtrl.perspCamera, frameDeltaMs, performance.now() - simStartMs);
        }
        return;
      }

      if (transitInProgress) {
        hud?.updateCinematic(_transitHoldOverlay);
        hud?.setInteractPrompt(null);
        input.setInteractPromptActive(false);
        if (!skipRender) {
          rendererMgr.render(cameraCtrl.perspCamera, frameDeltaMs, performance.now() - simStartMs);
        }
        return;
      }
    }

    // Playing state — Full Tactical World Map toggle (Tab / Gamepad View; Escape closes map WITHOUT opening Pause!)
    if (worldMapOpen) {
      if (st.mapJustPressed || st.menuBack || st.pauseJustPressed) {
        setWorldMapOpen(false);
        st.pauseJustPressed = false;
        st.menuBack = false;
        st.mapJustPressed = false;
      }
    } else if (suppressPauseFrame) {
      suppressPauseFrame = false;
      st.pauseJustPressed = false;
      st.menuBack = false;
    } else if (!hudEditorOpen && !endingModalOpen && !nowEndedBeforeStep && st.mapJustPressed) {
      setWorldMapOpen(true);
    }

    // Playing state — Pause menu toggle (ignored while dragging Custom HUD controls or viewing World Map)
    if (!hudEditorOpen && !worldMapOpen && st.pauseJustPressed && !endingModalOpen && !nowEndedBeforeStep) {
      setAppState('paused');
      hud?.setScreen('paused');
      hudOptions.scopeIntensity = 0;
      hudOptions.enemyGrenadePos = null;
      hudOptions.camera = cameraCtrl.activeCamera;
      audio.stopVoice();
      audio.setPaused(true);
      input.exitPointerLock();
      if (!skipRender) {
        cameraCtrl.activeCamera.getWorldDirection(_camForward);
        hud?.updateCombatHUD(
          0,
          player,
          cameraCtrl.mode,
          false,
          factions,
          zombies,
          humans,
          director,
          rendererMgr.getStats(),
          input,
          hudOptions
        );
      }
      return;
    }

    syncMatchAndEndingModals();

    const activeCam = cameraCtrl.activeCamera;
    if (!endingModalOpen && !matchEnded && !hudEditorOpen && !worldMapOpen) {
      const symbiosisOn = director.modules.mod_symbiosis_surge;
      const symbiosisSurging = symbiosisOn && player.antigenMeter >= 60;
      const playerSymbiosisRangeMult = symbiosisSurging ? 1.8 : 1.0;
      const bioScannerThroughCover = symbiosisSurging;

      // Selective AAA impact hit-stop (35ms headshot/shotgun/heavy-melee kills, 55ms boss kills)
      // Throttles world & enemy simDt to 0.15x while keeping camera look & UI buttery responsive!
      let simDt = dt;
      if (hitStopTimer > 0) {
        hitStopTimer = Math.max(0, hitStopTimer - dt);
        simDt = dt * 0.15;
      }

      const preX = player.position.x;
      const preZ = player.position.z;
      player.update(dt, input, physics, symbiosisOn, timeSec, activeArena, false);
      lastPlayerSpeed = dt > 1e-4 ? Math.hypot(player.position.x - preX, player.position.z - preZ) / dt : 0;

      // Seamless Open-World District Streaming (toggles distant districts to 1-DC Horizon Shells -> <= 100 DC!)
      if (activeArena.worldStreamer?.update(player.position.x, player.position.z)) {
        instanceCuller.markDirty();
        rendererMgr.markShadowDirty();
      }

      if (!oneTapAdsUserToggled && player.oneTapAdsFire !== lastSyncedOneTapAds) {
        lastSyncedOneTapAds = player.oneTapAdsFire;
        hud?.setOneTapAdsUI(player.oneTapAdsFire);
      }

      physics.step(simDt);
      physics.updateSmokeClouds(simDt);
      factions.update(simDt);

      const postCam = cameraCtrl.activeCamera;
      postCam.getWorldDirection(_camForward);
      audio.setListenerPose(postCam.position, _camForward);

      const flOn = player.getFlashlightPose(_flashPos, _flashDir);
      zombies.setFlashlightState(flOn, _flashPos, _flashDir);

      vfx.update(simDt, onFlareEmitSound, onLureMineDetonate, postCam.position);
      vfx.updateThrownGrenades(simDt, physics, onFragDetonate, onSmokeDeploy, audio);
      zombies.update(simDt, physics);
      humans.update(
        simDt,
        physics,
        timeSec,
        playerSymbiosisRangeMult,
        bioScannerThroughCover,
        player.scannerLockDelayMult
      );

      activeArena.update(simDt, timeSec, rendererMgr.isNightMode(), player.position.x, player.position.z);
      director.update(simDt, player, timeSec);
      audio.setMusicIntensity(director.view.musicIntensity ?? 0.25);
      audio.updateMusic(dt);
      rendererMgr.atmosphere.update(simDt, timeSec, postCam.position, rendererMgr.sunLight);
      updateArenaWetnessUniforms(
        timeSec,
        activeArenaId !== 'ward5' && rendererMgr.atmosphere.isRainActive() ? 1.0 : 0.0,
        rendererMgr.isNightMode() ? 1.0 : 0.72
      );

      const interactPrompt =
        cinematics.isActive() || transitInProgress ? null : director.getNearbyInteractable(player.position);
      hud?.setInteractPrompt(interactPrompt);
      input.setInteractPromptActive(Boolean(interactPrompt));

      syncMatchAndEndingModals();
    } else {
      hitStopTimer = 0;
      lastPlayerSpeed = 0;
      if (!player.alive && player.rigged && !hudEditorOpen && !worldMapOpen && appState === 'playing') {
        player.rigged.mixer.update(dt);
      }
      activeCam.getWorldDirection(_camForward);
      audio.setListenerPose(activeCam.position, _camForward);
      hud?.setInteractPrompt(null);
      input.setInteractPromptActive(false);
    }

    const renderCam = cameraCtrl.activeCamera;
    if (!skipRender) {
      syncOverheadCeilings(false);
      applyActorFrustumCulling(renderCam);
      const shadowsOn = !rendererMgr.isMobileDevice && rendererMgr.getActivePreset().shadowsEnabled;
      vfx.updateContactShadows(player, zombies.agents, humans.agents, shadowsOn);

      rendererMgr.updateSunTarget(player.position);
      applySceneInstanceAndSkylineCulling(renderCam, false, true);
      rendererMgr.render(renderCam, frameDeltaMs, performance.now() - simStartMs);

      const liveCombatHud =
        appState === 'playing' &&
        !cinematics.isActive() &&
        !transitInProgress &&
        !endingModalOpen &&
        !matchEnded &&
        !hudEditorOpen &&
        !worldMapOpen;

      if (liveCombatHud) {
        const wp = director.getActiveWaypoint(player.position);
        if (wp) {
          _wpWorld.set(wp.x, wp.y, wp.z);
          _wpCam.copy(_wpWorld).applyMatrix4(renderCam.matrixWorldInverse);
          const inFront = _wpCam.z < -0.05;
          _wpNdc.copy(_wpWorld).project(renderCam);
          const screenX = (_wpNdc.x * 0.5 + 0.5) * window.innerWidth;
          const screenY = (-_wpNdc.y * 0.5 + 0.5) * window.innerHeight;
          const distM = player.position.distanceTo(_wpWorld);
          hud?.updateWorldWaypoint(screenX, screenY, inFront, distM, wp.label, wp.kind, wp.color);
        } else {
          hud?.updateWorldWaypoint(null);
        }
        hudOptions.scopeIntensity = player.adsScopeIntensity;
      } else {
        hudOptions.scopeIntensity = 0;
        hud?.updateWorldWaypoint(null);
        hud?.setScopeVignette(0);
      }

      if (!cinematics.isActive() && !transitInProgress) {
        const liveEnemyGrenade =
          liveCombatHud && vfx.getActiveEnemyGrenadePos(_enemyGrenadePosTmp) ? _enemyGrenadePosTmp : null;
        hudOptions.enemyGrenadePos = liveEnemyGrenade;
        hudOptions.camera = renderCam;

        minimapAccumSec += dt;
        const minimapInterval = rendererMgr.isMobileDevice ? 0.10 : 0.033;
        if (minimapAccumSec >= minimapInterval) {
          minimapAccumSec = 0;
          if (worldMapOpen) {
            renderWorldMapNow();
          } else {
            _minimapOverlays.smokeClouds = physics.getActiveSmokeClouds();
            _minimapOverlays.enemyGrenadePos = liveEnemyGrenade;
            minimap.render(player, factions, director, timeSec, _minimapOverlays);
          }
        }

        hud?.updateCombatHUD(
          endingModalOpen || matchEnded || hudEditorOpen || worldMapOpen ? 0 : dt,
          player,
          cameraCtrl.mode,
          player.isAdsActive || st.ads,
          factions,
          zombies,
          humans,
          director,
          rendererMgr.getStats(),
          input,
          hudOptions
        );
        input.touch.syncBadges(
          player.flares,
          player.medkits,
          player.perkCooldown <= 0,
          st.crouch || player.isSliding,
          player.flashlightOn || player.elenaNvgActive,
          player.isSprinting,
          player.profile.id === 'elena'
        );
        input.touch.syncOrdnanceBadges(player.fragCount, player.smokeCount, player.isHolstered);
      }
    }
  }

  let rafId = 0;
  let disposedOnUnload = false;
  const handleBeforeUnload = (): void => {
    if (disposedOnUnload) return;
    disposedOnUnload = true;
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    if (voicePreloadTimer !== null) {
      window.clearTimeout(voicePreloadTimer);
      voicePreloadTimer = null;
    }
    cinematics.cancel();
    zombies.clearAll();
    humans.clearAll();
    vfx.dispose();
    player.dispose();
    director?.dispose();
    instanceCuller.clear(false);
    activeArena?.dispose();
    nav.dispose();
    physics.dispose();
    assets.dispose();
    audio.dispose();
    rendererMgr.dispose();
  };
  window.addEventListener('beforeunload', handleBeforeUnload);

  const tick = (nowMs: number) => {
    if (disposedOnUnload) return;
    rafId = requestAnimationFrame(tick);
    if (captureMode || fixedStepMode || arenaSwitchInProgress) return;
    if (!rendererMgr.shouldRenderFrame(nowMs)) return;

    const frameDeltaMs = Math.min(60, Math.max(1, nowMs - lastPerfMs));
    lastPerfMs = nowMs;
    stepSimulationAndRender((frameDeltaMs / 1000) * simTimeScale);
  };

  rafId = requestAnimationFrame(tick);
}

void bootstrap();
