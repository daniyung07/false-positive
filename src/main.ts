import './styles.css';
import * as THREE from 'three';
import { SURVIVORS, type SurvivorId } from './config/characters';
import type { ThermalPresetId } from './config/thermalPresets';
import { AssetLoader } from './engine/AssetLoader';
import { AudioManager } from './engine/AudioManager';
import { NavMeshManager } from './engine/NavMeshManager';
import { VFXPool } from './engine/ObjectPool';
import { PhysicsWorld } from './engine/PhysicsWorld';
import { RendererManager } from './engine/RendererManager';
import { AIDirector, type GameModeId } from './gameplay/AIDirector';
import { CameraController, type CameraModeId } from './gameplay/CameraController';
import { FactionMatrix } from './gameplay/FactionMatrix';
import { HumanSquadManager } from './gameplay/HumanSquadAI';
import { PlayerController } from './gameplay/PlayerController';
import { ZombieManager } from './gameplay/ZombieAI';
import { UnifiedInput } from './input/UnifiedInput';
import type { TouchVisibilityMode } from './input/TouchControls';
import { GameHUD } from './ui/HUD';
import { CircularMinimap } from './ui/Minimap';
import { buildSector7Arena } from './world/Sector7Builder';

type AppState = 'start' | 'deploy' | 'playing' | 'paused';

async function bootstrap(): Promise<void> {
  const viewport = document.getElementById('viewport')!;
  const isMobile = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
  const initialPreset: ThermalPresetId = isMobile ? 'cool' : 'balanced';

  // 1. Core Thermal WebGPU / WebGL2 Renderer + Poly Haven HDRI
  const rendererMgr = new RendererManager(viewport, initialPreset);
  await rendererMgr.init();

  const assets = new AssetLoader(rendererMgr.renderer);
  await assets.initMeshopt();

  let nightStorm = false;
  await rendererMgr.loadEnvironmentHDRI(assets.resolveUrl('assets/hdri/overcast_industrial_courtyard_1k.hdr'), false);

  // 2. Rapier WASM Physics + three-mesh-bvh + Sector 7 Urban Transit Yard (160m x 120m)
  const physics = new PhysicsWorld();
  await physics.init();

  const sector = buildSector7Arena(assets, physics, rendererMgr.isWebGPURenderer);
  rendererMgr.scene.add(sector.group);
  physics.createPlayerCapsule(sector.playerSpawn.x, 1.0, sector.playerSpawn.z);

  // 3. Pure-JS navcat NavMesh with off-mesh vault connections across Sector 7 barricades
  const nav = new NavMeshManager();
  nav.buildFromMeshes(sector.navMeshes, sector.vaultLinks);

  // 4. Pooled VFX, Audio, Three-Way Faction Matrix, Unified Gamepad + KB/M Input
  const vfx = new VFXPool(rendererMgr.scene);
  const audio = new AudioManager();
  const factions = new FactionMatrix();
  const input = new UnifiedInput(rendererMgr.renderer.domElement);

  const cameraCtrl = new CameraController(window.innerWidth / Math.max(1, window.innerHeight));
  rendererMgr.scene.add(cameraCtrl.perspCamera);
  cameraCtrl.setMode('tps');

  // 5. Player Controller (5 Realistic Survivors), Pooled Zombies (<=18), Pooled Purge Corps (<=8), Adaptive AI Director
  const player = new PlayerController(rendererMgr.scene, assets, audio, vfx, factions, cameraCtrl, 'marcus');
  const zombies = new ZombieManager(rendererMgr.scene, assets, audio, vfx, factions, nav);
  const humans = new HumanSquadManager(rendererMgr.scene, assets, audio, vfx, factions, nav);
  const director = new AIDirector(rendererMgr.scene, sector, zombies, humans, factions, audio, vfx);
  const minimap = new CircularMinimap(document.getElementById('minimap-canvas') as HTMLCanvasElement, sector);

  await player.loadSurvivor('marcus', sector.playerSpawn);

  let appState: AppState = 'start';
  let selectedSurvivor: SurvivorId = 'marcus';
  let selectedMode: GameModeId = 'crossfire_sandbox';
  let survivorIndex = 0;

  // Live 3D Turntable camera positioned at Sector 7 Helipad for Survivor Selection showcase
  const turntableOrigin = new THREE.Vector3(sector.helipadCenter.x, 0.35, sector.helipadCenter.z);

  const hud = new GameHUD({
    onAudioUnlockStart: () => {
      audio.unlock();
      input.touch.requestMobileFullscreen();
      appState = 'deploy';
      hud.setScreen('deploy');
      // Place active survivor on illuminated concrete helipad turntable
      player.position.copy(turntableOrigin);
      if (player.rigged) {
        player.rigged.root.position.copy(turntableOrigin);
        player.rigged.root.visible = true;
      }
    },
    onSelectSurvivor: (id) => {
      selectedSurvivor = id;
      survivorIndex = SURVIVORS.findIndex((s) => s.id === id);
      void player.loadSurvivor(id, turntableOrigin);
    },
    onSelectMode: (mode) => {
      selectedMode = mode;
    },
    onToggleModule: (key, enabled) => {
      director.modules[key] = enabled;
    },
    onDeploy: () => {
      input.touch.requestMobileFullscreen();
      void deployMatch();
    },
    onResume: () => {
      appState = 'playing';
      hud.setScreen('playing');
      if (cameraCtrl.mode === 'fps' || cameraCtrl.mode === 'tps') {
        input.requestPointerLockSafe();
      }
    },
    onReturnToMenu: () => {
      input.exitPointerLock();
      appState = 'deploy';
      hud.setScreen('deploy');
      void player.loadSurvivor(selectedSurvivor, turntableOrigin);
    },
    onSetThermalPreset: (preset) => {
      rendererMgr.setPreset(preset);
      hud.setPresetUI(preset);
    },
    onSetTouchMode: (mode: TouchVisibilityMode) => {
      input.touch.setVisibilityMode(mode);
      hud.setTouchModeUI(mode);
    },
    onSetCameraMode: (mode: CameraModeId) => {
      cameraCtrl.setMode(mode);
      player.syncVisibilityForCamera(mode);
      input.touch.setCameraMode(mode);
    },
    onToggleLighting: () => {
      nightStorm = !nightStorm;
      player.flashlightOn = nightStorm;
      hud.setLightingUI(nightStorm);
      const url = nightStorm
        ? assets.resolveUrl('assets/hdri/st_peters_square_night_1k.hdr')
        : assets.resolveUrl('assets/hdri/overcast_industrial_courtyard_1k.hdr');
      void rendererMgr.loadEnvironmentHDRI(url, nightStorm);
    },
    onSandboxSliders: (z, h) => {
      director.sandboxTargetZombies = z;
      director.sandboxTargetHumans = h;
    },
    onDeadzoneChange: (dz) => {
      input.innerDeadzone = dz;
    },
    onSelectEnding: (id) => {
      director.selectBranchingEnding(id);
    },
    onRetry: () => {
      void deployMatch();
    }
  });

  // Top-right settings gear also opens Pause when clicked with mouse on desktop
  document.getElementById('tc-pause')?.addEventListener('click', () => {
    if (document.body.classList.contains('touch-active')) return;
    if (appState === 'playing') {
      appState = 'paused';
      hud.setScreen('paused');
      input.exitPointerLock();
    }
  });

  hud.setPresetUI(initialPreset);
  hud.setLightingUI(false);

  player.onStatusToast = (msg) => hud.showRadioMessage(msg, 3.6);
  player.onNvgToggle = (enabled) => {
    rendererMgr.setNightVision(enabled);
    hud.setNightVisionUI(enabled);
  };
  director.onRadioMessage = (msg) => hud.showRadioMessage(msg, 5.2);

  factions.onBioScannerTrigger = () => {
    player.bioScannerFlash = 2.6;
    audio.playBioScannerAlert();
    hud.showRadioMessage('[AEGIS BIO-SCANNER] POSITIVE — STAGE 2 DETECTED! PURGE CORPS IN SWEEP_ALERT!', 4.2);
  };

  // Chrome 130+ Pointer Lock Esc unlock -> clean pause menu hook
  input.setOnPointerUnlock(() => {
    if (appState === 'playing' && (cameraCtrl.mode === 'fps' || cameraCtrl.mode === 'tps')) {
      appState = 'paused';
      hud.setScreen('paused');
    }
  });

  // Clicking canvas in FPS/TPS engages Pointer Lock cleanly on desktop
  rendererMgr.renderer.domElement.addEventListener('click', () => {
    if (appState === 'playing' && (cameraCtrl.mode === 'fps' || cameraCtrl.mode === 'tps')) {
      input.requestPointerLockSafe();
    }
  });

  async function deployMatch(): Promise<void> {
    audio.unlock();
    rendererMgr.setNightVision(false);
    hud.setNightVisionUI(false);

    await player.loadSurvivor(selectedSurvivor, sector.playerSpawn);
    player.yaw = Math.PI / 2;
    cameraCtrl.yaw = Math.PI / 2;
    cameraCtrl.pitch = -0.04;
    await director.startMode(selectedMode, player);

    appState = 'playing';
    hud.setScreen('playing');
    if (cameraCtrl.mode === 'fps' || cameraCtrl.mode === 'tps') {
      input.requestPointerLockSafe();
    }
  }

  window.addEventListener('resize', () => {
    rendererMgr.onResize();
    cameraCtrl.onResize(window.innerWidth, window.innerHeight);
  });

  let captureMode = false;
  let simTimeScale = 1.0;
  let virtualInputOverride: Partial<UnifiedInput['state']> | null = null;

  // Expose live diagnostic & showcase inspection API for automated verification & gameplay capture
  (window as unknown as Record<string, unknown>).__FALSE_POSITIVE__ = {
    getState: () => ({
      appState,
      cameraMode: cameraCtrl.mode,
      survivor: player.profile.id,
      mode: director.mode,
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
      appState = 'deploy';
      hud.setScreen('deploy');
      player.position.copy(turntableOrigin);
      if (player.rigged) {
        player.rigged.root.position.copy(turntableOrigin);
        player.rigged.root.visible = true;
      }
    },
    selectSurvivor: async (id: SurvivorId) => {
      selectedSurvivor = id;
      hud.setSelectedSurvivor(id);
      await player.loadSurvivor(id, appState === 'deploy' ? turntableOrigin : player.position);
    },
    deploy: async (mode: GameModeId, survivor?: SurvivorId) => {
      if (survivor) {
        selectedSurvivor = survivor;
        hud.setSelectedSurvivor(survivor);
      }
      selectedMode = mode;
      hud.setSelectedMode(mode);
      await deployMatch();
    },
    setCameraMode: (m: CameraModeId) => {
      cameraCtrl.setMode(m);
      player.syncVisibilityForCamera(m);
    },
    setThermalPreset: (p: ThermalPresetId) => {
      rendererMgr.setPreset(p);
      hud.setPresetUI(p);
    },
    setTouchMode: (mode: TouchVisibilityMode) => {
      input.touch.setVisibilityMode(mode);
      hud.setTouchModeUI(mode);
      input.touch.syncVisibility(appState === 'playing', input.gamepadConnected);
    },
    setNightStorm: async (night: boolean) => {
      nightStorm = night;
      player.flashlightOn = night;
      hud.setLightingUI(night);
      const url = night
        ? assets.resolveUrl('assets/hdri/st_peters_square_night_1k.hdr')
        : assets.resolveUrl('assets/hdri/overcast_industrial_courtyard_1k.hdr');
      await rendererMgr.loadEnvironmentHDRI(url, night);
    },
    triggerExtraction: () => director.triggerExtractionClimax(player),
    setPause: (paused: boolean) => {
      appState = paused ? 'paused' : 'playing';
      hud.setScreen(appState);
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
    factions,
    vfx,
    audio,
    zombies,
    humans,
    director,
    sector,
    input,
    physics
  };

  // =========================================================================
  // MAIN FRAME LOOP (Thermal FPS Cap + Deterministic Step Support)
  // =========================================================================
  let lastPerfMs = performance.now();
  let timeSec = 0;
  const cullFrustum = new THREE.Frustum();
  const cullProjMatrix = new THREE.Matrix4();
  const cullSphere = new THREE.Sphere();

  function stepSimulationAndRender(dt: number, skipRender = false): void {
    const frameDeltaMs = dt * 1000;
    timeSec += dt;
    audio.simClockSec += dt;
    audio.combatAudioEnabled = appState === 'playing';

    input.touch.setCameraMode(cameraCtrl.mode);
    input.touch.syncVisibility(
      appState === 'playing' && !director.view.victory && !director.view.endingChoicesAvailable && player.alive,
      input.gamepadConnected
    );

    const st = input.poll(dt);
    if (virtualInputOverride) {
      Object.assign(st, virtualInputOverride);
    }
    hud.updateGamepadBanner(input.gamepadConnected, input.gamepadLabel);

    if (appState === 'start') {
      const ang = timeSec * 0.14;
      cameraCtrl.perspCamera.fov = 38;
      cameraCtrl.perspCamera.updateProjectionMatrix();
      cameraCtrl.perspCamera.position.set(Math.cos(ang) * 44, 24, Math.sin(ang) * 34);
      cameraCtrl.perspCamera.lookAt(0, 1.5, -4);
      sector.updateVisuals(timeSec, 42, false);
      rendererMgr.atmosphere.update(dt, timeSec, cameraCtrl.perspCamera.position, rendererMgr.sunLight);
      rendererMgr.updateSunTarget(new THREE.Vector3(0, 0, 0));
      if (!skipRender) rendererMgr.render(cameraCtrl.perspCamera, frameDeltaMs);
      return;
    }

    if (appState === 'deploy') {
      if (st.menuUp || st.menuLeft) {
        survivorIndex = (survivorIndex + SURVIVORS.length - 1) % SURVIVORS.length;
        selectedSurvivor = SURVIVORS[survivorIndex].id;
        hud.setSelectedSurvivor(selectedSurvivor);
        void player.loadSurvivor(selectedSurvivor, turntableOrigin);
      } else if (st.menuDown || st.menuRight) {
        survivorIndex = (survivorIndex + 1) % SURVIVORS.length;
        selectedSurvivor = SURVIVORS[survivorIndex].id;
        hud.setSelectedSurvivor(selectedSurvivor);
        void player.loadSurvivor(selectedSurvivor, turntableOrigin);
      } else if (st.menuConfirm) {
        void deployMatch();
        return;
      }

      if (player.rigged) {
        player.rigged.root.position.copy(turntableOrigin);
        player.rigged.root.rotation.y = timeSec * 0.72;
        player.rigged.mixer.update(dt);
        assets.applyTacticalAimPose(player.rigged, -0.04, 0, false);
      }

      cameraCtrl.perspCamera.fov = 34;
      cameraCtrl.perspCamera.updateProjectionMatrix();
      cameraCtrl.perspCamera.position.set(turntableOrigin.x, turntableOrigin.y + 1.52, turntableOrigin.z + 4.15);
      cameraCtrl.perspCamera.lookAt(turntableOrigin.x, turntableOrigin.y + 1.02, turntableOrigin.z);
      sector.updateVisuals(timeSec, 42, false);
      rendererMgr.atmosphere.update(dt, timeSec, cameraCtrl.perspCamera.position, rendererMgr.sunLight);
      rendererMgr.updateSunTarget(turntableOrigin);
      if (!skipRender) rendererMgr.render(cameraCtrl.perspCamera, frameDeltaMs);
      return;
    }

    if (appState === 'paused') {
      if (st.pauseJustPressed || st.menuBack) {
        appState = 'playing';
        hud.setScreen('playing');
      }
      if (!skipRender) rendererMgr.render(cameraCtrl.activeCamera, frameDeltaMs);
      return;
    }

    if (st.pauseJustPressed) {
      appState = 'paused';
      hud.setScreen('paused');
      input.exitPointerLock();
      return;
    }

    const symbiosisOn = director.modules.mod_symbiosis_surge;
    const scannerRangeMult = symbiosisOn && player.antigenMeter >= 60 ? 1.8 : 1.0;

    player.update(dt, input, physics, symbiosisOn, timeSec);
    physics.step(dt);
    factions.update(dt);

    vfx.update(
      dt,
      (pos, radius, intensity) => {
        factions.emitSound(pos, radius, intensity, 'PLAYER_IMMUNE', true);
      },
      (blastPos) => {
        audio.playExplosion();
        cameraCtrl.addShake(0.32);
        factions.emitSound(blastPos, 68, 1.8, 'PLAYER_IMMUNE', false);
        for (let i = 0; i < factions.actors.length; i++) {
          const a = factions.actors[i];
          if (!a.alive || a.faction === 'PLAYER_IMMUNE') continue;
          const d = a.position.distanceTo(blastPos);
          if (d < 8.5) {
            a.takeDamage((1 - d / 8.5) * 260, 'PLAYER_IMMUNE', player.profile.callsign, a.position, false, 1.5);
          }
        }
      },
      cameraCtrl.activeCamera.position
    );

    zombies.update(dt, physics);
    humans.update(dt, physics, timeSec, scannerRangeMult);
    director.update(dt, player, timeSec);
    rendererMgr.atmosphere.update(dt, timeSec, cameraCtrl.activeCamera.position, rendererMgr.sunLight);

    if (!skipRender) {
      // Zero-allocation camera frustum culling (keeps dying actors visible while crumpling!)
      cameraCtrl.activeCamera.updateMatrixWorld();
      cullProjMatrix.multiplyMatrices(cameraCtrl.activeCamera.projectionMatrix, cameraCtrl.activeCamera.matrixWorldInverse);
      cullFrustum.setFromProjectionMatrix(cullProjMatrix);
      for (let i = 0; i < zombies.agents.length; i++) {
        const z = zombies.agents[i];
        if (!z.rigged) continue;
        if (!z.alive && z.deathTimer <= 0) {
          z.rigged.root.visible = false;
          continue;
        }
        cullSphere.center.set(z.position.x, z.position.y + 1.05, z.position.z);
        cullSphere.radius = 2.2;
        z.rigged.root.visible = cullFrustum.intersectsSphere(cullSphere);
      }
      for (let i = 0; i < humans.agents.length; i++) {
        const h = humans.agents[i];
        if (!h.rigged) continue;
        if (!h.alive && h.deathTimer <= 0) {
          h.rigged.root.visible = false;
          continue;
        }
        cullSphere.center.set(h.position.x, h.position.y + 1.05, h.position.z);
        cullSphere.radius = 2.2;
        h.rigged.root.visible = cullFrustum.intersectsSphere(cullSphere);
      }

      rendererMgr.updateSunTarget(player.position);
      rendererMgr.render(cameraCtrl.activeCamera, frameDeltaMs);
      minimap.render(player, factions, director, timeSec);

      hud.updateCombatHUD(
        dt,
        player,
        cameraCtrl.mode,
        st.ads,
        factions,
        zombies,
        humans,
        director,
        rendererMgr.getStats(),
        input
      );
      input.touch.syncBadges(player.flares, player.medkits, player.perkCooldown <= 0, st.crouch || player.isSliding);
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
