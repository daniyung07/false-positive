import storyData from '../data/storyModules.json';
import { SURVIVORS, type SurvivorId } from '../config/characters';
import type { ThermalPresetId } from '../config/thermalPresets';
import type { RendererStats } from '../engine/RendererManager';
import { CAMERA_MODE_META, type CameraModeId } from '../gameplay/CameraController';
import type { AIDirector, GameModeId, StoryModuleKey } from '../gameplay/AIDirector';
import type { FactionMatrix } from '../gameplay/FactionMatrix';
import type { HumanSquadManager } from '../gameplay/HumanSquadAI';
import type { PlayerController } from '../gameplay/PlayerController';
import type { ZombieManager } from '../gameplay/ZombieAI';
import type { UnifiedInput } from '../input/UnifiedInput';

export interface GameModeMeta {
  id: GameModeId;
  title: string;
  desc: string;
}

export const GAME_MODES: GameModeMeta[] = [
  {
    id: 'crossfire_sandbox',
    title: 'Crossfire Sandbox (Faction Clash)',
    desc: 'Live Infected vs. Purge Corps street war across Sector 7 with live spawn sliders.'
  },
  {
    id: 'endless_siege',
    title: 'Endless Siege (Wave Survival)',
    desc: 'Hold Sector 7 against escalating waves; Purge Corps breach teams drop every 3rd wave.'
  },
  {
    id: 'scavenge_extraction',
    title: 'Scavenge & Extraction (UH-60 LZ)',
    desc: 'Recover 3 Bio-Drives, pop the East Helipad flare, hold for EVAC-04 touchdown.'
  },
  {
    id: 'story_escape',
    title: 'Story Escape (3-Act Campaign)',
    desc: 'Play the FALSE POSITIVE narrative spine with toggleable JSON story modules.'
  }
];

export interface HUDCallbacks {
  onAudioUnlockStart: () => void;
  onSelectSurvivor: (id: SurvivorId) => void;
  onSelectMode: (mode: GameModeId) => void;
  onToggleModule: (key: StoryModuleKey, enabled: boolean) => void;
  onDeploy: () => void;
  onResume: () => void;
  onReturnToMenu: () => void;
  onSetThermalPreset: (preset: ThermalPresetId) => void;
  onToggleLighting: () => void;
  onSandboxSliders: (zombies: number, humans: number) => void;
  onDeadzoneChange: (dz: number) => void;
  onSelectEnding: (id: 'cold_escape' | 'broadcast_truth' | 'scorched_earth') => void;
  onRetry: () => void;
}

export class GameHUD {
  private startGate = document.getElementById('start-gate')!;
  private deployMenu = document.getElementById('deploy-menu')!;
  private hudEl = document.getElementById('hud')!;
  private pauseModal = document.getElementById('pause-modal')!;
  private endingModal = document.getElementById('ending-modal')!;
  private gameoverModal = document.getElementById('gameover-modal')!;
  private nvgOverlay = document.getElementById('nvg-overlay')!;
  private damageVignette = document.getElementById('damage-vignette')!;
  private radioBar = document.getElementById('radio-bar')!;
  private reticleEl = document.getElementById('reticle')!;
  private reticleRing = document.getElementById('reticle-ring')!;
  private hitmarker = document.getElementById('hitmarker')!;

  private survivorListEl = document.getElementById('survivor-list')!;
  private dossierEl = document.getElementById('survivor-dossier')!;
  private modeListEl = document.getElementById('mode-list')!;
  private moduleTogglesEl = document.getElementById('story-module-toggles')!;

  private radioTimer = 0;
  private selectedSurvivor: SurvivorId = 'marcus';
  private selectedMode: GameModeId = 'crossfire_sandbox';
  private nightLighting = false;
  private currentPreset: ThermalPresetId = 'balanced';

  constructor(private cb: HUDCallbacks) {
    this.buildSurvivorCards();
    this.buildModeCards();
    this.buildStoryModuleToggles();
    this.bindStaticButtons();
    this.renderDossier('marcus');
  }

  private bindStaticButtons(): void {
    const unlock = () => this.cb.onAudioUnlockStart();
    document.getElementById('btn-audio-start')?.addEventListener('click', (e) => {
      e.stopPropagation();
      unlock();
    });
    this.startGate.addEventListener('click', unlock);

    document.getElementById('btn-deploy')?.addEventListener('click', () => this.cb.onDeploy());
    document.getElementById('btn-resume')?.addEventListener('click', () => this.cb.onResume());
    document.getElementById('btn-to-menu')?.addEventListener('click', () => this.cb.onReturnToMenu());
    document.getElementById('btn-debrief-menu')?.addEventListener('click', () => this.cb.onReturnToMenu());
    document.getElementById('btn-debrief-retry')?.addEventListener('click', () => this.cb.onRetry());

    document.getElementById('btn-lighting-toggle')?.addEventListener('click', () => this.cb.onToggleLighting());
    document.getElementById('btn-pause-lighting')?.addEventListener('click', () => this.cb.onToggleLighting());

    document.getElementById('btn-thermal-quick')?.addEventListener('click', () => {
      const next: ThermalPresetId = this.currentPreset === 'balanced' ? 'cool' : 'balanced';
      this.cb.onSetThermalPreset(next);
    });
    document.getElementById('btn-preset-cool')?.addEventListener('click', () => this.cb.onSetThermalPreset('cool'));
    document.getElementById('btn-preset-balanced')?.addEventListener('click', () => this.cb.onSetThermalPreset('balanced'));

    const zSlider = document.getElementById('slider-zombies') as HTMLInputElement;
    const hSlider = document.getElementById('slider-humans') as HTMLInputElement;
    const zVal = document.getElementById('val-zombies')!;
    const hVal = document.getElementById('val-humans')!;
    const syncSliders = () => {
      const zv = Number(zSlider.value);
      const hv = Number(hSlider.value);
      zVal.textContent = String(zv);
      hVal.textContent = String(hv);
      this.cb.onSandboxSliders(zv, hv);
    };
    zSlider.addEventListener('input', syncSliders);
    hSlider.addEventListener('input', syncSliders);

    const dzSlider = document.getElementById('slider-deadzone') as HTMLInputElement;
    const dzVal = document.getElementById('val-deadzone')!;
    dzSlider.addEventListener('input', () => {
      const v = Number(dzSlider.value);
      dzVal.textContent = v.toFixed(2);
      this.cb.onDeadzoneChange(v);
    });

    document.getElementById('btn-end-cold')?.addEventListener('click', () => this.cb.onSelectEnding('cold_escape'));
    document.getElementById('btn-end-truth')?.addEventListener('click', () => this.cb.onSelectEnding('broadcast_truth'));
    document.getElementById('btn-end-scorched')?.addEventListener('click', () => this.cb.onSelectEnding('scorched_earth'));
  }

  private buildSurvivorCards(): void {
    this.survivorListEl.innerHTML = '';
    for (const s of SURVIVORS) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `select-card${s.id === this.selectedSurvivor ? ' active' : ''}`;
      btn.dataset.survivorId = s.id;
      btn.innerHTML = `
        <div class="select-card-title">${s.name}</div>
        <div class="select-card-sub">${s.role}</div>
      `;
      btn.addEventListener('click', () => {
        this.setSelectedSurvivor(s.id);
        this.cb.onSelectSurvivor(s.id);
      });
      this.survivorListEl.appendChild(btn);
    }
  }

  public setSelectedSurvivor(id: SurvivorId): void {
    this.selectedSurvivor = id;
    this.survivorListEl.querySelectorAll<HTMLButtonElement>('.select-card').forEach((b) => {
      b.classList.toggle('active', b.dataset.survivorId === id);
    });
    this.renderDossier(id);
  }

  private renderDossier(id: SurvivorId): void {
    const s = SURVIVORS.find((x) => x.id === id) ?? SURVIVORS[0];
    this.dossierEl.innerHTML = `
      <p><strong>LOADOUT:</strong> ${s.primaryWeapon.toUpperCase()} · ${s.secondaryWeapon.toUpperCase()}</p>
      <p><strong>PASSIVE — ${s.passiveTitle}:</strong> ${s.passiveDesc}</p>
      <p><strong>ACTIVE — ${s.activeTitle}:</strong> ${s.activeDesc}</p>
      <p style="color:#8da0ae;"><em>${s.personalArc}</em></p>
    `;
  }

  private buildModeCards(): void {
    this.modeListEl.innerHTML = '';
    for (const m of GAME_MODES) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `select-card${m.id === this.selectedMode ? ' active' : ''}`;
      btn.dataset.modeId = m.id;
      btn.innerHTML = `
        <div class="select-card-title">${m.title}</div>
        <div class="select-card-sub">${m.desc}</div>
      `;
      btn.addEventListener('click', () => {
        this.setSelectedMode(m.id);
        this.cb.onSelectMode(m.id);
      });
      this.modeListEl.appendChild(btn);
    }
  }

  public setSelectedMode(mode: GameModeId): void {
    this.selectedMode = mode;
    this.modeListEl.querySelectorAll<HTMLButtonElement>('.select-card').forEach((b) => {
      b.classList.toggle('active', b.dataset.modeId === mode);
    });
  }

  private buildStoryModuleToggles(): void {
    this.moduleTogglesEl.innerHTML = '';
    const keys = Object.keys(storyData.modules) as StoryModuleKey[];
    for (const key of keys) {
      const mod = storyData.modules[key];
      const row = document.createElement('label');
      row.className = 'toggle-row';
      row.innerHTML = `
        <span>${mod.name}</span>
        <input type="checkbox" ${mod.enabled ? 'checked' : ''} data-mod="${key}" />
      `;
      const input = row.querySelector('input')!;
      input.addEventListener('change', () => this.cb.onToggleModule(key, input.checked));
      this.moduleTogglesEl.appendChild(row);
    }
  }

  public setScreen(screen: 'start' | 'deploy' | 'playing' | 'paused'): void {
    this.startGate.classList.toggle('visible', screen === 'start');
    this.deployMenu.classList.toggle('visible', screen === 'deploy');
    this.hudEl.classList.toggle('visible', screen === 'playing' || screen === 'paused');
    this.pauseModal.classList.toggle('visible', screen === 'paused');
  }

  public setPresetUI(preset: ThermalPresetId): void {
    this.currentPreset = preset;
    document.getElementById('btn-preset-cool')?.classList.toggle('active', preset === 'cool');
    document.getElementById('btn-preset-balanced')?.classList.toggle('active', preset === 'balanced');
    const q = document.getElementById('btn-thermal-quick');
    if (q) {
      q.textContent = preset === 'cool' ? 'THERMAL: COOL LAPTOP (45 FPS)' : 'THERMAL: BALANCED (60 FPS)';
      q.classList.toggle('active', preset === 'cool');
    }
  }

  public setLightingUI(night: boolean): void {
    this.nightLighting = night;
    const btn = document.getElementById('btn-lighting-toggle');
    if (btn) btn.textContent = night ? 'LIGHTING: NIGHT STORM' : 'LIGHTING: OVERCAST DAY';
  }

  public setNightVisionUI(enabled: boolean): void {
    this.nvgOverlay.classList.toggle('active', enabled);
  }

  public showRadioMessage(msg: string, durationSec = 5.5): void {
    this.radioBar.textContent = msg;
    this.radioBar.classList.add('visible');
    this.radioTimer = durationSec;
  }

  public updateGamepadBanner(connected: boolean, label: string): void {
    const pill = document.getElementById('start-gamepad-pill');
    if (!pill) return;
    pill.textContent = connected
      ? `GAMEPAD ACTIVE: ${label.slice(0, 46)} · Ready for zero-touch console play`
      : 'Press any USB / Bluetooth controller button to activate gamepad · Zero touch buttons';
  }

  public updateCombatHUD(
    dt: number,
    player: PlayerController,
    cameraMode: CameraModeId,
    isAds: boolean,
    factions: FactionMatrix,
    zombies: ZombieManager,
    humans: HumanSquadManager,
    director: AIDirector,
    stats: RendererStats,
    input: UnifiedInput
  ): void {
    if (this.radioTimer > 0) {
      this.radioTimer -= dt;
      if (this.radioTimer <= 0) {
        this.radioBar.classList.remove('visible');
      }
    }

    // Objective & score
    const v = director.view;
    document.getElementById('hud-mode-label')!.textContent =
      v.mode.replace('_', ' ').toUpperCase() + (v.extractionActive ? ` · EVAC ${Math.ceil(v.extractionTimer)}s` : ` · ${v.phase.replace('_', ' ')}`);
    document.getElementById('hud-score')!.textContent = `SCORE ${v.score}`;
    document.getElementById('hud-obj-title')!.textContent = v.objectiveTitle;
    document.getElementById('hud-obj-detail')!.textContent = v.objectiveDetail;

    // Bio-scanner alert banner
    const scanBanner = document.getElementById('hud-scanner-banner')!;
    scanBanner.classList.toggle(
      'active',
      factions.purgeBlackboard.alertState === 'SWEEP_ALERT' && (player.bioScannerFlash > 0 || factions.purgeBlackboard.lastKnownFaction === 'PLAYER_IMMUNE')
    );

    // Three-Way Killfeed
    const kfEl = document.getElementById('hud-killfeed')!;
    let kfHtml = '';
    for (let i = 0; i < Math.min(4, factions.killFeed.length); i++) {
      const k = factions.killFeed[i];
      const cls =
        k.killerFaction === 'PLAYER_IMMUNE'
          ? 'player'
          : k.killerFaction !== k.victimFaction
          ? 'crossfire'
          : '';
      kfHtml += `<div class="killfeed-item ${cls}">${k.text}</div>`;
    }
    kfEl.innerHTML = kfHtml;

    // Faction & thermal telemetry
    document.getElementById('cnt-zombies')!.textContent = String(zombies.activeCount);
    document.getElementById('cnt-humans')!.textContent = String(humans.activeCount);
    document.getElementById('cnt-crossfire')!.textContent = String(factions.crossfireKills);
    document.getElementById('stat-fps')!.textContent = String(stats.fps);
    const dcEl = document.getElementById('stat-dc')!;
    dcEl.textContent = String(stats.drawCalls);
    dcEl.className = stats.drawCalls <= 100 ? 'ok' : 'warn';
    document.getElementById('stat-backend')!.textContent = stats.backend.startsWith('WebGPU') ? 'WebGPU' : 'WebGL2';
    document.getElementById('stat-preset')!.textContent = `${stats.presetId.toUpperCase()} ${stats.effectiveDpr}×`;
    document.getElementById('pause-device-tag')!.textContent = `ACTIVE INPUT: ${input.activeDevice.toUpperCase()}`;

    // Vitals & Antigen Meter
    const cleanName = player.profile.name
      .replace(/^(Sgt\.|Dr\.)\s*/i, '')
      .replace(/"[^"]+"\s*/g, '')
      .trim()
      .toUpperCase();
    document.getElementById('hud-callsign')!.textContent = `${player.profile.callsign} // ${cleanName}`;
    document.getElementById('hud-cam-badge')!.textContent = CAMERA_MODE_META[cameraMode].label;

    const hpPct = Math.max(0, Math.min(100, (player.hp / player.maxHp) * 100));
    const barHp = document.getElementById('bar-hp')!;
    barHp.style.width = `${hpPct}%`;
    barHp.classList.toggle('low', hpPct < 32);
    document.getElementById('num-hp')!.textContent = String(Math.ceil(player.hp));

    const armPct = player.maxArmor > 0 ? Math.max(0, Math.min(100, (player.armor / player.maxArmor) * 100)) : 0;
    document.getElementById('bar-armor')!.style.width = `${armPct}%`;
    document.getElementById('num-armor')!.textContent = String(Math.ceil(player.armor));

    const rowAntigen = document.getElementById('row-antigen')!;
    rowAntigen.style.display = director.modules.mod_symbiosis_surge ? 'flex' : 'none';
    const barAnt = document.getElementById('bar-antigen')!;
    barAnt.style.width = `${Math.round(player.antigenMeter)}%`;
    barAnt.classList.toggle('surge', player.antigenMeter >= 60);
    document.getElementById('num-antigen')!.textContent = `${Math.round(player.antigenMeter)}%`;

    // Weapon & equipment
    const wState = player.currentWeaponState;
    const wSpec = player.currentWeaponSpec;
    document.getElementById('hud-weapon-name')!.textContent = wSpec.shortName;
    document.getElementById('hud-mag')!.textContent = String(wState.mag);
    document.getElementById('hud-reserve')!.textContent = String(wState.reserve);
    document.getElementById('hud-reload-label')!.textContent =
      player.reloadTimer > 0 ? `RELOADING ${player.reloadTimer.toFixed(1)}s` : wSpec.suppressed ? 'SUPPRESSED · LOW NOISE' : `ACOUSTIC ${wSpec.noiseRadius}m`;
    document.getElementById('hud-flares')!.textContent = String(player.flares);
    document.getElementById('hud-medkits')!.textContent = String(player.medkits);
    const perkEl = document.getElementById('hud-perk')!;
    if (player.perkCooldown <= 0) {
      perkEl.textContent = 'READY';
      perkEl.className = 'ready';
    } else {
      perkEl.textContent = `${Math.ceil(player.perkCooldown)}s`;
      perkEl.className = '';
    }

    // Dynamic Device-Aware Prompts (KB+M vs Xbox vs PlayStation)
    const p = input.getPromptLabels();
    document.getElementById('hud-controls-bar')!.innerHTML =
      `<span><kbd>${p.fire}</kbd> FIRE</span>` +
      `<span><kbd>${p.ads}</kbd> ADS</span>` +
      `<span><kbd>${p.reload}</kbd> RELOAD</span>` +
      `<span><kbd>${p.flare}</kbd> FLARE</span>` +
      `<span><kbd>${p.perk}</kbd> PERK</span>` +
      `<span><kbd>${p.heal}</kbd> HEAL</span>` +
      `<span><kbd>${p.cam}</kbd> CAM</span>` +
      `<span><kbd>${p.pause}</kbd> PAUSE</span>`;

    // Reticle & hitmarker
    const showCenterReticle = cameraMode === 'fps' || cameraMode === 'tps';
    this.reticleEl.style.display = showCenterReticle ? 'block' : 'none';
    this.reticleRing.classList.toggle('ads-holo', isAds && cameraMode === 'fps');
    this.hitmarker.style.opacity = player.hitMarkerTimer > 0 ? '1' : '0';
    this.hitmarker.classList.toggle('headshot', player.hitMarkerHeadshot);

    // Damage vignette
    this.damageVignette.style.opacity = String(Math.min(1, player.damageFlash * 0.85));

    // Branching Endings modal / Game Over / Victory modal
    this.endingModal.classList.toggle('visible', v.endingChoicesAvailable);
    if (v.victory || !player.alive) {
      this.gameoverModal.classList.add('visible');
      document.getElementById('debrief-eyebrow')!.textContent = v.victory ? 'SECTOR 7 EXTRACTION COMPLETE' : 'SIGNAL LOST — SURVIVOR DOWN';
      document.getElementById('debrief-title')!.textContent = v.victory ? v.victoryTitle : 'TERMINATED UNDER DIRECTIVE 9';
      document.getElementById('debrief-summary')!.textContent = v.victory
        ? v.victorySummary
        : `${player.profile.name} fell inside Sector 7 amidst the three-way quarantine collapse.`;
      document.getElementById('debrief-stats')!.textContent =
        `SCORE: ${v.score} · PLAYER KILLS: ${factions.playerKills} · 3-WAY CROSSFIRE KILLS: ${factions.crossfireKills} · BIO-DRIVES: ${v.bioDrivesCollected}/${v.bioDrivesTotal}`;
    } else {
      this.gameoverModal.classList.remove('visible');
    }
  }
}
