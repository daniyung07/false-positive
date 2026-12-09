import './styles.css';
import * as THREE from 'three';
import { type SurvivorId } from './config/characters';
import type { ThermalPresetId } from './config/thermalPresets';
import type { WeaponId } from './config/weapons';
import { AssetLoader } from './engine/AssetLoader';
import { AudioManager, type AudioWeaponId, type VoiceRole } from './engine/AudioManager';
import { NavMeshManager } from './engine/NavMeshManager';
import { VFXPool, type WallRaycastHit } from './engine/ObjectPool';
import { PhysicsWorld, type StaticRaycastHit } from './engine/PhysicsWorld';
import { RendererManager } from './engine/RendererManager';
import { clearTrackedMaterials } from './engine/TSLOcclusion';
import {
  AIDirector,
  type ActiveWaypoint,
  type BranchingEndingId,
  type GameModeId,
  type InteractablePrompt
} from './gameplay/AIDirector';
import { CameraController, type CameraModeId } from './gameplay/CameraController';
import { CinematicDirector } from './gameplay/CinematicDirector';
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
import { buildArena, getArenaMeta, type ArenaData, type ArenaId } from './world/ArenaRegistry';

type AppState = 'start' | 'deploy' | 'playing' | 'paused';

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
  dead: boolean;
}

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

export interface FPDebugAPI {
  getStats: () => FPDebugStats;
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
  skipCinematic: () => void;
  openHudEditor: (open: boolean) => void;
  applyHudPreset: (preset: '2thumb' | '3finger' | '4finger' | '4claw') => void;
  triggerInteract: () => boolean;
  triggerChapterTransit: (arenaId: ArenaId) => void;
  setAds: (on: boolean) => void;
  selectWeaponSlot: (slot: 0 | 1) => void;
  triggerReload: () => void;
  triggerMelee: () => void;
  getNearbyInteractable: () => InteractablePrompt | null;
  teleportPlayer: (x: number, z: number) => void;
  getSightNdc: () => FPDebugSightNdc;
  getPlayerPoseDiag: () => FPDebugPlayerPoseDiag;
  simulateHitFrom: (worldX: number, worldZ: number, kind?: 'bullet' | 'acid' | 'blast') => void;
  getActiveWaypoint: () => ActiveWaypoint | null;
  playWeaponSfx: (weaponId: AudioWeaponId) => void;
  triggerVoiceTest: (line?: string, role?: VoiceRole) => { voiceEnabled: boolean; eventCount: number };
}

declare global {
  interface Window {
    __FP_DEBUG__?: FPDebugAPI;
    __FALSE_POSITIVE__?: Record<string, unknown>;
  }
}

async function bootstrap(): Promise<void> {
  const viewport = document.getElementById('viewport')!;
  const isMobile = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
  const initialPreset: ThermalPresetId = isMobile ? 'cool' : 'balanced';

  // 1. Core Thermal WebGPU / WebGL2 Renderer + Atmosphere
  const rendererMgr = new RendererManager(viewport, initialPreset);
  await rendererMgr.init();

  const assets = new AssetLoader(rendererMgr.renderer);
  await assets.initMeshopt();

  // 2. Rapier WASM Physics + three-mesh-bvh + NavCat + Pooled VFX + Spatial Audio + Faction Matrix + Input
  const physics = new PhysicsWorld();
  await physics.init();

  const nav = new NavMeshManager();
  const vfx = new VFXPool(rendererMgr.scene);
  const audio = new AudioManager();
  const cinematics = new CinematicDirector(audio);
  const factions = new FactionMatrix();
  const input = new UnifiedInput(rendererMgr.renderer.domElement);

  const cameraCtrl = new CameraController(window.innerWidth / Math.max(1, window.innerHeight));
  rendererMgr.scene.add(cameraCtrl.perspCamera);
  cameraCtrl.setMode('tps');

  // Wire Thermal Preset budgets & Night Storm lightning thunderclaps
  const initialThermal = rendererMgr.getActivePreset();
  vfx.applyThermalPreset(initialThermal.maxDecals, initialThermal.enableFogParticles);
  rendererMgr.onPresetChange = (preset) => {
    vfx.applyThermalPreset(preset.maxDecals, preset.enableFogParticles);
    syncAtmosphereRain();
  };
  rendererMgr.atmosphere.onLightningFlash = (intensity) => {
    audio.playThunder(intensity);
  };

  // 3. Player Controller (5 Realistic Survivors), Pooled Zombies (<=18), Pooled Purge Corps (<=8)
  const player = new PlayerController(rendererMgr.scene, assets, audio, vfx, factions, cameraCtrl, 'marcus');
  const zombies = new ZombieManager(rendererMgr.scene, assets, audio, vfx, factions, nav);
  const humans = new HumanSquadManager(rendererMgr.scene, assets, audio, vfx, factions, nav);

  // Default 1-Tap ADS Fire strictly from active device unless explicitly toggled in Settings
  player.oneTapAdsFire = input.activeDevice === 'touch';
  let oneTapAdsUserToggled = false;
  let lastSyncedOneTapAds = player.oneTapAdsFire;

  // Non-shadow Deploy-Menu showcase key light (honors 1-shadow-light thermal rule; visible ONLY on deploy turntable!)
  const turntableSpotlight = new THREE.SpotLight(0xfff1dc, 18.0, 18, Math.PI * 0.24, 0.55, 1.4);
  turntableSpotlight.castShadow = false;
  turntableSpotlight.visible = false;
  rendererMgr.scene.add(turntableSpotlight);
  rendererMgr.scene.add(turntableSpotlight.target);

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
  const _bowBoxTmp = new THREE.Box3();
  const turntableOrigin = new THREE.Vector3();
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
  let selectedMode: GameModeId = 'story_campaign';
  let nightStorm = false;
  let endingModalOpen = false;
  let matchEnded = false;
  let hudEditorOpen = false;
  let transitInProgress = false;
  let cinematicSessionSeq = 0;
  let debugAdsOverride: boolean | null = null;
  let turntableAngleOverride: number | null = null;
  let deployTurntableTime = 0;
  let lastPlayerSpeed = 0;
  let timeSec = 0;

  let activeArenaId: ArenaId = 'sector7';
  let activeArena!: ArenaData;
  let director!: AIDirector;
  let minimap!: CircularMinimap;
  let hud: GameHUD | null = null;

  let arenaSwitchInProgress = false;
  let pendingArenaSwitch: { id: ArenaId; force: boolean; preserveLighting: boolean } | null = null;

  function setAppState(next: AppState): void {
    appState = next;
    const isShowcase = next === 'start' || next === 'deploy';
    player.setShowcaseMode(isShowcase);
    if (isShowcase && player.rigged) {
      assets.restorePreAimPose(player.rigged);
    }
    if (next !== 'playing') {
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
      const isShowcase = appState === 'start' || appState === 'deploy';
      player.setShowcaseMode(isShowcase);
      if (isShowcase && player.rigged) {
        assets.restorePreAimPose(player.rigged);
      }
      if (appState === 'deploy' && player.rigged) {
        player.rigged.root.position.copy(turntableOrigin);
        player.rigged.root.visible = true;
        const yaw = turntableAngleOverride !== null ? turntableAngleOverride : -0.18 + deployTurntableTime * 0.52;
        player.rigged.root.rotation.set(0, yaw, 0);
      }
      rendererMgr.syncFastRecMaterials();
    });
    return survivorLoadChain;
  }

  // Persistent HUD options object (zero per-frame allocations)
  const hudOptions: CombatHUDUpdateOptions = {
    cameraForward: _camForward,
    helipadPos: undefined,
    arenaName: '',
    scopeIntensity: 0
  };

  function syncAtmosphereRain(isNight = nightStorm): void {
    const allowRain =
      activeArenaId !== 'ward5' &&
      isNight &&
      rendererMgr.getActivePreset().enableFogParticles;
    rendererMgr.atmosphere.setRainEnabled(allowRain);
  }

  async function applyLightingMode(isNight: boolean): Promise<void> {
    nightStorm = isNight;
    player.flashlightOn = isNight && !player.elenaNvgActive;
    syncAtmosphereRain(isNight);
    rendererMgr.setNightMode(isNight);
    hud?.setLightingUI(isNight);
    const url = isNight
      ? assets.resolveUrl('assets/hdri/st_peters_square_night_1k.hdr')
      : assets.resolveUrl('assets/hdri/overcast_industrial_courtyard_1k.hdr');
    await rendererMgr.loadEnvironmentHDRI(url, isNight);
    syncAtmosphereRain(nightStorm);
  }

  function repositionTurntableAnchors(arena: ArenaData): void {
    const padY = arena.getGroundHeight(arena.helipadCenter.x, arena.helipadCenter.z);
    turntableOrigin.set(arena.helipadCenter.x, padY, arena.helipadCenter.z);
    turntableSpotlight.position.set(turntableOrigin.x + 2.2, turntableOrigin.y + 4.4, turntableOrigin.z + 3.6);
    turntableSpotlight.target.position.set(turntableOrigin.x, turntableOrigin.y + 1.05, turntableOrigin.z);
    turntableSpotlight.target.updateMatrixWorld();

    _arenaCenter.set(
      (arena.bounds.minX + arena.bounds.maxX) * 0.5,
      0,
      (arena.bounds.minZ + arena.bounds.maxZ) * 0.5
    );
    hudOptions.helipadPos = arena.helipadCenter;
    hudOptions.arenaName = arena.name;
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

        if (activeArena) {
          rendererMgr.scene.remove(activeArena.group);
          activeArena.dispose();
        }
        clearTrackedMaterials();
        physics.reset();
      }

      activeArenaId = id;
      activeArena = buildArena(id, assets, physics, rendererMgr.isUsingNodeMaterials(), rendererMgr.scene);

      physics.setBounds(activeArena.bounds);
      physics.setGroundHeightFn(activeArena.getGroundHeight);
      nav.buildFromMeshes(activeArena.navMeshes, activeArena.vaultLinks);

      vfx.setGroundHeightFn(activeArena.getGroundHeight);
      vfx.setWallRaycastFn(vfxWallRaycastFn);

      humans.setCoverNodes(activeArena.coverNodes);
      player.setArena(activeArena);

      if (!director) {
        director = new AIDirector(rendererMgr.scene, activeArena, zombies, humans, factions, audio, vfx);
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
      hud?.setSelectedArena(id);

      activeArena.update(0, timeSec, rendererMgr.isNightMode());
      activeArena.updateVisuals(timeSec, 42, false);
      rendererMgr.syncFastRecMaterials();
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

  // Initial Sector 7 boot via the exact same unified arena pipeline
  await mountArena('sector7', { isBoot: true });
  await loadSurvivorSafe(selectedSurvivor, activeArena.playerSpawn);

  // Wire combat, destructibles & AI Director callbacks
  zombies.onHitPlayer = (stagger, slowDuration, knockDir) => {
    player.applyStagger(stagger, slowDuration, knockDir);
  };
  player.onCrateDestroyed = (pos) => {
    director.spawnCrateDrop(pos);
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

  let deployInProgress = false;

  function cancelActiveCinematics(): void {
    cinematicSessionSeq++;
    transitInProgress = false;
    cinematics.cancel();
    cameraCtrl.setExternalCameraMode(false);
    player.syncVisibilityForCamera(cameraCtrl.mode);
    hud?.updateCinematic(null);
  }

  function resetMatchOverlayAndTransientState(): void {
    cancelActiveCinematics();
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

  function skipActiveCinematic(): void {
    if (!cinematics.isActive()) return;
    input.resetTransientStates();
    cinematics.skip();
    if (!cinematics.isActive() && transitInProgress) {
      hud?.updateCinematic(_transitHoldOverlay);
    } else {
      hud?.updateCinematic(cinematics.isActive() ? cinematics.state : null);
    }
  }

  function finishCutsceneAndResumeCombat(): void {
    cameraCtrl.setExternalCameraMode(false);
    player.syncVisibilityForCamera(cameraCtrl.mode);
    hud?.updateCinematic(cinematics.isActive() ? cinematics.state : null);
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

  function startChapterIntroCinematic(chapterNum: 1 | 2 | 3): void {
    const session = ++cinematicSessionSeq;
    input.exitPointerLock();
    input.resetTransientStates();
    hud?.setInteractPrompt(null);
    hud?.updateWorldWaypoint(null);
    hud?.setScopeVignette(0);
    cameraCtrl.setExternalCameraMode(true);
    player.syncVisibilityForCamera(cameraCtrl.mode);
    audio.setPaused(false);
    cinematics.playChapterIntro(activeArena, chapterNum, selectedSurvivor, () => {
      if (session !== cinematicSessionSeq) return;
      finishCutsceneAndResumeCombat();
    });
    cinematics.update(0, cameraCtrl.perspCamera);
    hud?.updateCinematic(cinematics.state);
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
    const isStoryCampaign = savedMode === 'story_campaign' || savedMode === 'story_escape';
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

    let swapPromise: Promise<void> | null = null;
    const runMidpointSwap = (): void => {
      if (swapPromise || session !== cinematicSessionSeq) return;
      swapPromise = (async () => {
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
        if (player.rigged) {
          player.rigged.root.position.copy(player.position);
          player.rigged.root.rotation.set(0, player.yaw, 0);
        }

        director.mode = savedMode;
        await director.advanceToChapter(activeArena, nextChapter, selectedSurvivor);
        if (session !== cinematicSessionSeq) return;

        if (preserveStats) {
          factions.totalKills = savedTotalKills;
          factions.playerKills = savedPlayerKills;
          factions.crossfireKills = savedCrossfireKills;
          director.view.score = savedScore;
        }
        rendererMgr.syncFastRecMaterials();
      })();
    };

    cinematics.playGateTransition(activeArena, nextMeta.name, runMidpointSwap, () => {
      void (async () => {
        if (!swapPromise) {
          runMidpointSwap();
        }
        try {
          await swapPromise;
        } finally {
          if (session === cinematicSessionSeq) {
            transitInProgress = false;
          }
        }
        if (session !== cinematicSessionSeq || appState !== 'playing') return;

        if (isStoryCampaign) {
          startChapterIntroCinematic(nextChapter);
        } else {
          finishCutsceneAndResumeCombat();
        }
      })();
    });
    cinematics.update(0, cameraCtrl.perspCamera);
    hud?.updateCinematic(cinematics.state);
  }

  function handleHudEditorToggle(open: boolean): void {
    hudEditorOpen = open;
    input.setHudEditing(open);
    if (open) {
      if (player.rigged) {
        assets.restorePreAimPose(player.rigged);
      }
      hud?.updateWorldWaypoint(null);
      hud?.setScopeVignette(0);
      input.exitPointerLock();
      audio.setPaused(true);
    } else {
      input.resetTransientStates();
      if (appState === 'playing') {
        const pausedNow = endingModalOpen || matchEnded;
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
    setAppState('playing');
    hud?.setScreen('playing');
    audio.setPaused(endingModalOpen || matchEnded);
    if (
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
        matchEnded = true;
        endingModalOpen = false;
        hud?.showEndingModal(false);
        hud?.setInteractPrompt(null);
        hud?.updateWorldWaypoint(null);
        hud?.setScopeVignette(0);
        input.exitPointerLock();
        audio.setPaused(true);
        showGameOverModal();
      }
      return;
    }

    if (director.view.endingChoicesAvailable && !endingModalOpen) {
      endingModalOpen = true;
      hud?.setInteractPrompt(null);
      hud?.updateWorldWaypoint(null);
      hud?.setScopeVignette(0);
      input.exitPointerLock();
      audio.setPaused(true);
      hud?.showEndingModal(true);
    }
  }

  hud = new GameHUD({
    onAudioUnlockStart: () => {
      audio.unlock();
      audio.setPaused(false);
      input.touch.requestMobileFullscreen();
      deployTurntableTime = 0;
      setAppState('deploy');
      hud?.setScreen('deploy');
      // Place active survivor flush on the active arena's illuminated helipad turntable facing showcase camera (+Z)
      player.position.copy(turntableOrigin);
      if (player.rigged) {
        player.rigged.root.position.copy(turntableOrigin);
        player.rigged.root.rotation.set(0, turntableAngleOverride ?? -0.18, 0);
        player.rigged.root.visible = true;
      }
    },
    onSelectSurvivor: (id) => {
      selectedSurvivor = id;
      deployTurntableTime = 0;
      void loadSurvivorSafe(id, turntableOrigin);
    },
    onSelectArena: (id) => {
      void switchArena(id);
    },
    onSelectMode: (mode) => {
      selectedMode = mode;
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
      resetMatchOverlayAndTransientState();
      debugAdsOverride = null;
      input.exitPointerLock();
      zombies.clearAll();
      humans.clearAll();
      vfx.reset();
      rendererMgr.setNightVision(false);
      hud?.setNightVisionUI(false);
      audio.setPaused(false);
      deployTurntableTime = 0;
      setAppState('deploy');
      hud?.setScreen('deploy');
      void loadSurvivorSafe(selectedSurvivor, turntableOrigin);
    },
    onSetThermalPreset: (preset) => {
      rendererMgr.setPreset(preset);
      hud?.setPresetUI(preset);
    },
    onSetTouchMode: (mode: TouchVisibilityMode) => {
      input.touch.setVisibilityMode(mode);
      hud?.setTouchModeUI(mode);
    },
    onSetCameraMode: (mode: CameraModeId) => {
      cameraCtrl.setMode(mode);
      player.syncVisibilityForCamera(mode);
      input.touch.setCameraMode(mode);
    },
    onToggleLighting: () => {
      void applyLightingMode(!nightStorm);
    },
    onSandboxSliders: (z, h) => {
      director.sandboxTargetZombies = z;
      director.sandboxTargetHumans = h;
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
    onSkipCinematic: () => {
      skipActiveCinematic();
    },
    onInteractClick: () => {
      if (
        appState === 'playing' &&
        !cinematics.isActive() &&
        !transitInProgress &&
        !hudEditorOpen &&
        !endingModalOpen &&
        !matchEnded
      ) {
        director.interactAt(player.position);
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
    if (document.body.classList.contains('touch-active') || hudEditorOpen) return;
    if (
      appState === 'playing' &&
      !endingModalOpen &&
      !matchEnded &&
      !cinematics.isActive() &&
      !transitInProgress
    ) {
      setAppState('paused');
      hud?.setScreen('paused');
      audio.setPaused(true);
      input.exitPointerLock();
    }
  });

  hud.setPresetUI(initialPreset);
  hud.setLightingUI(nightStorm);
  hud.setSelectedArena(activeArenaId);
  hud.setSelectedMode(selectedMode);
  hud.setSensitivityUI(input.sensitivityMultiplier);
  hud.setAdsSensitivityUI(input.adsSensitivityMultiplier);
  hud.setOneTapAdsUI(player.oneTapAdsFire);
  hud.setAimAssistUI(player.aimAssistLevel);
  hud.setMasterVolumeUI(audio.getMasterVolume());
  hud.setVoiceEnabledUI(audio.isVoiceEnabled());

  // Wire Player, Named District Zones, Halo Milestone Banner, Contextual Interactables, Chapter Transit & Ending Cutscene hooks
  player.onStatusToast = (msg) => hud?.showRadioMessage(msg, 3.6);
  player.onNvgToggle = (enabled) => {
    rendererMgr.setNightVision(enabled);
    hud?.setNightVisionUI(enabled);
  };
  player.onInteractPressed = (pos) => director.interactAt(pos);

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
  director.onPlayEndingCutscene = (endingTitle, epilogue) => {
    const session = ++cinematicSessionSeq;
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
    cinematics.playEndingFlyout(activeArena, endingTitle, epilogue, () => {
      if (session !== cinematicSessionSeq) return;
      cameraCtrl.setExternalCameraMode(false);
      player.syncVisibilityForCamera(cameraCtrl.mode);
      hud?.updateCinematic(null);
      director.completeEndingCutscene();
      syncMatchAndEndingModals();
    });
    cinematics.update(0, cameraCtrl.perspCamera);
    hud?.updateCinematic(cinematics.state);
  };

  factions.onBioScannerTrigger = () => {
    player.bioScannerFlash = 2.6;
    audio.playBioScannerAlert();
    hud?.showRadioMessage('POSITIVE — STAGE 2 DETECTED! PURGE CORPS IN SWEEP_ALERT!', 'AEGIS BIO-SCANNER', 4.2);
  };

  // Chrome 130+ Pointer Lock Esc unlock -> clean pause menu hook (never interrupts Cutscenes, HUD Editor, Ending, or GameOver!)
  input.setOnPointerUnlock(() => {
    const isEnded = matchEnded || director.view.victory || !player.alive;
    if (
      appState === 'playing' &&
      !endingModalOpen &&
      !isEnded &&
      !hudEditorOpen &&
      !cinematics.isActive() &&
      !transitInProgress &&
      (cameraCtrl.mode === 'fps' || cameraCtrl.mode === 'tps')
    ) {
      setAppState('paused');
      hud?.setScreen('paused');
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
      zombies.clearAll();
      humans.clearAll();
      vfx.reset();
      debugAdsOverride = null;
      audio.unlock();
      audio.setPaused(false);
      rendererMgr.setNightVision(false);
      hud?.setNightVisionUI(false);

      const isStoryCampaign = selectedMode === 'story_campaign' || selectedMode === 'story_escape';
      if (isStoryCampaign && activeArenaId !== 'ward5') {
        // Story Campaign always auto-starts Chapter 1 on Ward 5 Quarantine Hospital
        await switchArena('ward5');
      } else {
        // Restore shattered barrels, crates, and floodlights cleanly on match retry/re-deploy
        const arenaDamaged =
          activeArena.destructibles.some((d) => !d.alive || d.hp < d.maxHp) ||
          activeArena.shootableLights.some((l) => !l.alive);
        if (arenaDamaged) {
          await mountArena(activeArenaId, { force: true, preserveLighting: true });
        }
      }

      const spawnY = activeArena.getGroundHeight(activeArena.playerSpawn.x, activeArena.playerSpawn.z);
      physics.createPlayerCapsule(activeArena.playerSpawn.x, spawnY + 1.0, activeArena.playerSpawn.z);

      await loadSurvivorSafe(selectedSurvivor, activeArena.playerSpawn);
      player.resetForMatch(activeArena.playerSpawn);
      player.flashlightOn = nightStorm && !player.elenaNvgActive;
      player.yaw = Math.PI / 2;
      cameraCtrl.yaw = Math.PI / 2;
      cameraCtrl.pitch = -0.04;
      if (player.rigged) {
        player.rigged.root.position.copy(player.position);
        player.rigged.root.rotation.set(0, player.yaw, 0);
      }
      await director.startMode(selectedMode, player);
      rendererMgr.syncFastRecMaterials();

      matchEnded = false;
      endingModalOpen = false;
      hud?.showGameOver(false);
      hud?.showEndingModal(false);
      hud?.hideMilestoneBanner();
      hud?.resetDamageRadar();
      hud?.updateCinematic(null);

      setAppState('playing');
      hud?.setScreen('playing');

      if (isStoryCampaign) {
        startChapterIntroCinematic(1);
      } else if (input.activeDevice === 'kbm' && (cameraCtrl.mode === 'fps' || cameraCtrl.mode === 'tps')) {
        input.requestPointerLockSafe();
      }
    } finally {
      deployInProgress = false;
    }
  }

  window.addEventListener('resize', () => {
    rendererMgr.onResize();
    cameraCtrl.onResize(window.innerWidth, window.innerHeight);
  });

  let captureMode = false;
  let simTimeScale = 1.0;
  let virtualInputOverride: Partial<UnifiedInput['state']> | null = null;
  const debugPulses = {
    fire: false,
    perk: false,
    flare: false,
    reload: false,
    melee: false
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
    selectArena: async (id: ArenaId) => {
      await switchArena(id);
    },
    selectSurvivor: async (id: SurvivorId) => {
      selectedSurvivor = id;
      deployTurntableTime = 0;
      hud?.setSelectedSurvivor(id);
      await loadSurvivorSafe(id, appState === 'deploy' ? turntableOrigin : player.position);
    },
    deploy: async (mode?: GameModeId) => {
      if (mode) {
        selectedMode = mode;
        hud?.setSelectedMode(mode);
      }
      await deployMatch();
    },
    setCameraMode: (mode: CameraModeId) => {
      cameraCtrl.setMode(mode);
      player.syncVisibilityForCamera(mode);
      input.touch.setCameraMode(mode);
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
    skipCinematic: () => {
      skipActiveCinematic();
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
      return director.interactAt(player.position);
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
        dead: player.dead
      };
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
      audio.unlock();
      audio.setPaused(false);
      deployTurntableTime = 0;
      setAppState('deploy');
      hud?.setScreen('deploy');
      player.position.copy(turntableOrigin);
      if (player.rigged) {
        player.rigged.root.position.copy(turntableOrigin);
        player.rigged.root.rotation.set(0, turntableAngleOverride ?? -0.18, 0);
        player.rigged.root.visible = true;
      }
    },
    selectArena: async (id: ArenaId) => {
      await switchArena(id);
    },
    selectSurvivor: async (id: SurvivorId) => {
      selectedSurvivor = id;
      deployTurntableTime = 0;
      hud?.setSelectedSurvivor(id);
      await loadSurvivorSafe(id, appState === 'deploy' ? turntableOrigin : player.position);
    },
    deploy: async (mode: GameModeId, survivor?: SurvivorId) => {
      if (survivor) {
        selectedSurvivor = survivor;
        hud?.setSelectedSurvivor(survivor);
      }
      selectedMode = mode;
      hud?.setSelectedMode(mode);
      await deployMatch();
    },
    setCameraMode: (m: CameraModeId) => {
      cameraCtrl.setMode(m);
      player.syncVisibilityForCamera(m);
      input.touch.setCameraMode(m);
    },
    setThermalPreset: (p: ThermalPresetId) => {
      rendererMgr.setPreset(p);
      hud?.setPresetUI(p);
    },
    setTouchMode: (mode: TouchVisibilityMode) => {
      input.touch.setVisibilityMode(mode);
      hud?.setTouchModeUI(mode);
      input.touch.syncVisibility(
        appState === 'playing' &&
          !endingModalOpen &&
          !matchEnded &&
          !hudEditorOpen &&
          !cinematics.isActive() &&
          !transitInProgress,
        input.gamepadConnected
      );
    },
    setNightStorm: async (night: boolean) => {
      await applyLightingMode(night);
    },
    triggerExtraction: () => director.triggerExtractionClimax(player),
    setPause: (paused: boolean) => {
      fpDebugApi.togglePause(paused);
    },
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
    physics
  };
  Object.defineProperty(legacyApi, 'sector', {
    get: () => activeArena,
    enumerable: true
  });
  window.__FALSE_POSITIVE__ = legacyApi;

  // Zero-allocation actor frustum + corridor distance culling helper (shared by combat and 3D cutscene rendering)
  const ENDING_FLYOUT_MAX_Z_MINIONS = 5;
  const ENDING_FLYOUT_MAX_H_MINIONS = 3;

  function applyActorFrustumCulling(renderCam: THREE.Camera, endingFlyoutActive = false): void {
    renderCam.updateMatrixWorld();
    _cullProjMatrix.multiplyMatrices(renderCam.projectionMatrix, renderCam.matrixWorldInverse);
    _cullFrustum.setFromProjectionMatrix(_cullProjMatrix);
    const isFlyout = endingFlyoutActive;
    const maxDistSq = isFlyout ? 38 * 38 : activeArenaId === 'ward5' ? 40 * 40 : activeArenaId === 'sektor9' ? 66 * 66 : 95 * 95;
    const refPos = isFlyout
      ? activeArena.helipadCenter
      : cinematics.isActive()
        ? renderCam.position
        : player.position;
    const refX = refPos.x;
    const refZ = refPos.z;
    let visibleFlyoutZ = 0;
    let visibleFlyoutH = 0;

    for (let i = 0; i < zombies.agents.length; i++) {
      const z = zombies.agents[i];
      if (!z.rigged) continue;
      if (!z.alive && z.deathTimer <= 0) {
        z.rigged.root.visible = false;
        continue;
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
      const inView = _cullFrustum.intersectsSphere(_cullSphere);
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
      const inView = _cullFrustum.intersectsSphere(_cullSphere);
      h.rigged.root.visible = inView;
      if (isFlyout && !inView && h.laserLine) {
        h.laserLine.visible = false;
      }
      if (isFlyout && !h.spec.isBoss && inView) {
        visibleFlyoutH++;
      }
    }
  }

  // =========================================================================
  // MAIN FRAME LOOP (Thermal FPS Cap + Zero Per-Frame Allocations)
  // =========================================================================
  let lastPerfMs = performance.now();

  function stepSimulationAndRender(dt: number, skipRender = false): void {
    const frameDeltaMs = dt * 1000;
    const nowEndedBeforeStep = matchEnded || director.view.victory || !player.alive;
    const cinematicPlaying = cinematics.isActive() || transitInProgress;
    const combatPaused =
      appState !== 'playing' ||
      deployInProgress ||
      endingModalOpen ||
      nowEndedBeforeStep ||
      hudEditorOpen ||
      cinematicPlaying;

    audio.setPaused(appState === 'paused' || hudEditorOpen || endingModalOpen || nowEndedBeforeStep);
    audio.combatAudioEnabled = !combatPaused;

    if (appState !== 'paused' && !hudEditorOpen) {
      timeSec += dt;
    }
    if (!combatPaused) {
      audio.simClockSec += dt;
    }

    input.touch.setCameraMode(cameraCtrl.mode);
    input.touch.syncVisibility(
      appState === 'playing' &&
        !deployInProgress &&
        !endingModalOpen &&
        !nowEndedBeforeStep &&
        !hudEditorOpen &&
        !cinematicPlaying,
      input.gamepadConnected
    );

    const st = input.poll(dt);
    if (virtualInputOverride) {
      Object.assign(st, virtualInputOverride);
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

    hud?.updateGamepadBanner(input.gamepadConnected, input.gamepadLabel);
    turntableSpotlight.visible = appState === 'deploy';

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

      activeArena.update(dt, timeSec, rendererMgr.isNightMode());
      activeArena.updateVisuals(timeSec, 42, false);
      rendererMgr.atmosphere.update(dt, timeSec, cameraCtrl.perspCamera.position, rendererMgr.sunLight);
      rendererMgr.updateSunTarget(_arenaCenter);
      if (!skipRender) rendererMgr.render(cameraCtrl.perspCamera, frameDeltaMs);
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
          turntableAngleOverride !== null ? turntableAngleOverride : -0.18 + deployTurntableTime * 0.52;
        player.rigged.root.rotation.set(0, targetYaw, 0);
        // Never run additive aim pose on frozen frames (hudEditorOpen || dt <= 0) -> 0.0000 spine drift!
        if (!hudEditorOpen && dt > 0) {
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

      activeArena.update(hudEditorOpen ? 0 : dt, timeSec, rendererMgr.isNightMode());
      activeArena.updateVisuals(timeSec, 42, false);
      rendererMgr.atmosphere.update(
        hudEditorOpen ? 0 : dt,
        timeSec,
        cameraCtrl.perspCamera.position,
        rendererMgr.sunLight
      );
      rendererMgr.updateSunTarget(turntableOrigin);
      if (!skipRender) rendererMgr.render(cameraCtrl.perspCamera, frameDeltaMs);
      return;
    }

    if (appState === 'paused') {
      lastPlayerSpeed = 0;
      hudOptions.scopeIntensity = 0;
      hud?.updateWorldWaypoint(null);
      hud?.setScopeVignette(0);
      if (!hudEditorOpen && (st.pauseJustPressed || st.menuBack)) {
        resumeFromPause();
      }
      if (!skipRender) {
        cameraCtrl.activeCamera.getWorldDirection(_camForward);
        rendererMgr.render(cameraCtrl.activeCamera, frameDeltaMs);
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
      if (!skipRender) {
        rendererMgr.render(cameraCtrl.activeCamera, frameDeltaMs);
      }
      return;
    }

    // Playing state — 3D Story Cutscenes / Chapter Gate Transit / Ending Flyout (combat & damage paused!)
    if (cinematics.isActive() || transitInProgress) {
      lastPlayerSpeed = 0;
      hud?.updateWorldWaypoint(null);
      hud?.setScopeVignette(0);

      if (cinematics.isActive() && hud?.handleCinematicInput(st)) {
        st.jumpJustPressed = false;
        st.pauseJustPressed = false;
        st.menuConfirm = false;
        st.menuStart = false;
      }

      if (cinematics.isActive()) {
        cameraCtrl.setExternalCameraMode(true);
        player.syncVisibilityForCamera(cameraCtrl.mode);
        const kindBeforeUpdate = cinematics.state.kind;
        cinematics.update(dt, cameraCtrl.perspCamera);

        if (!cinematics.isActive() && transitInProgress) {
          hud?.updateCinematic(_transitHoldOverlay);
        } else {
          hud?.updateCinematic(cinematics.isActive() ? cinematics.state : null);
        }
        hud?.setInteractPrompt(null);

        cameraCtrl.perspCamera.getWorldDirection(_camForward);
        audio.setListenerPose(cameraCtrl.perspCamera.position, _camForward);

        if (dt > 0 && !hudEditorOpen) {
          if (player.alive && player.rigged) {
            player.rigged.mixer.update(dt);
            assets.applyTacticalAimPose(player.rigged, -0.04, 0, false);
          }
          // Advance alive zombie & human animation mixers during cutscenes so background enemies breathe/idle naturally (zero T-pose!)
          for (let i = 0; i < zombies.agents.length; i++) {
            const z = zombies.agents[i];
            if (!z.alive || !z.rigged) continue;
            z.rigged.root.rotation.y = z.yaw;
            z.rigged.mixer.update(dt);
            assets.applyZombieHunchPose(z.rigged, z.spec.id, timeSec, z.seedPhase, 0);
          }
          for (let i = 0; i < humans.agents.length; i++) {
            const h = humans.agents[i];
            if (!h.alive || !h.rigged) continue;
            h.rigged.root.rotation.y = h.yaw;
            h.rigged.mixer.update(dt);
            assets.applyTacticalAimPose(h.rigged, h.isPerchedSniper ? -0.22 : 0, 0, false);
          }
        }
        activeArena.update(dt, timeSec, rendererMgr.isNightMode());
        if (kindBeforeUpdate !== 'ending_flyout') {
          activeArena.updateVisuals(timeSec, director.view.chopperAltitude, director.view.extractionActive);
        }
        rendererMgr.atmosphere.update(dt, timeSec, cameraCtrl.perspCamera.position, rendererMgr.sunLight);

        if (!skipRender) {
          applyActorFrustumCulling(cameraCtrl.perspCamera, kindBeforeUpdate === 'ending_flyout');
          rendererMgr.updateSunTarget(
            kindBeforeUpdate === 'ending_flyout' ? activeArena.helipadCenter : player.position
          );
          rendererMgr.render(cameraCtrl.perspCamera, frameDeltaMs);
        }
        return;
      }

      if (transitInProgress) {
        hud?.updateCinematic(_transitHoldOverlay);
        hud?.setInteractPrompt(null);
        if (!skipRender) {
          rendererMgr.render(cameraCtrl.perspCamera, frameDeltaMs);
        }
        return;
      }
    }

    // Playing state — Pause menu toggle (ignored while dragging Custom HUD controls)
    if (!hudEditorOpen && st.pauseJustPressed && !endingModalOpen && !nowEndedBeforeStep) {
      setAppState('paused');
      hud?.setScreen('paused');
      hudOptions.scopeIntensity = 0;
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
    if (!endingModalOpen && !matchEnded && !hudEditorOpen) {
      const symbiosisOn = director.modules.mod_symbiosis_surge;
      const symbiosisSurging = symbiosisOn && player.antigenMeter >= 60;
      const playerSymbiosisRangeMult = symbiosisSurging ? 1.8 : 1.0;
      const bioScannerThroughCover = symbiosisSurging;

      const preX = player.position.x;
      const preZ = player.position.z;
      player.update(dt, input, physics, symbiosisOn, timeSec, activeArena, false);
      lastPlayerSpeed = dt > 1e-4 ? Math.hypot(player.position.x - preX, player.position.z - preZ) / dt : 0;

      if (!oneTapAdsUserToggled && player.oneTapAdsFire !== lastSyncedOneTapAds) {
        lastSyncedOneTapAds = player.oneTapAdsFire;
        hud?.setOneTapAdsUI(player.oneTapAdsFire);
      }

      physics.step(dt);
      factions.update(dt);

      const postCam = cameraCtrl.activeCamera;
      postCam.getWorldDirection(_camForward);
      audio.setListenerPose(postCam.position, _camForward);

      const flOn = player.getFlashlightPose(_flashPos, _flashDir);
      zombies.setFlashlightState(flOn, _flashPos, _flashDir);

      vfx.update(dt, onFlareEmitSound, onLureMineDetonate, postCam.position);
      zombies.update(dt, physics);
      humans.update(
        dt,
        physics,
        timeSec,
        playerSymbiosisRangeMult,
        bioScannerThroughCover,
        player.scannerLockDelayMult
      );

      activeArena.update(dt, timeSec, rendererMgr.isNightMode());
      director.update(dt, player, timeSec);
      rendererMgr.atmosphere.update(dt, timeSec, postCam.position, rendererMgr.sunLight);

      hud?.setInteractPrompt(
        cinematics.isActive() || transitInProgress ? null : director.getNearbyInteractable(player.position)
      );

      syncMatchAndEndingModals();
    } else {
      lastPlayerSpeed = 0;
      activeCam.getWorldDirection(_camForward);
      audio.setListenerPose(activeCam.position, _camForward);
      hud?.setInteractPrompt(null);
    }

    const renderCam = cameraCtrl.activeCamera;
    if (!skipRender) {
      applyActorFrustumCulling(renderCam);

      rendererMgr.updateSunTarget(player.position);
      rendererMgr.render(renderCam, frameDeltaMs);

      const liveCombatHud =
        appState === 'playing' &&
        !cinematics.isActive() &&
        !transitInProgress &&
        !endingModalOpen &&
        !matchEnded &&
        !hudEditorOpen;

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
        minimap.render(player, factions, director, timeSec);

        hud?.updateCombatHUD(
          endingModalOpen || matchEnded || hudEditorOpen ? 0 : dt,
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
      }
    }
  }

  const tick = (nowMs: number) => {
    requestAnimationFrame(tick);
    if (captureMode) return;
    if (!rendererMgr.shouldRenderFrame(nowMs)) return;

    const frameDeltaMs = Math.min(60, Math.max(1, nowMs - lastPerfMs));
    lastPerfMs = nowMs;
    stepSimulationAndRender((frameDeltaMs / 1000) * simTimeScale);
  };

  requestAnimationFrame(tick);
}

void bootstrap();
