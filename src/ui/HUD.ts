import storyData from '../data/storyModules.json';
import { SURVIVORS, type SurvivorId } from '../config/characters';
import type { ThermalPresetId } from '../config/thermalPresets';
import { WEAPONS } from '../config/weapons';
import type { RendererStats } from '../engine/RendererManager';
import { ARENA_CATALOG, type ArenaId } from '../world/ArenaTypes';
import type { CameraModeId } from '../gameplay/CameraController';
import type { AIDirector, GameModeId, StoryModuleKey } from '../gameplay/AIDirector';
import type { CombatActor, FactionMatrix } from '../gameplay/FactionMatrix';
import type { HumanSquadManager } from '../gameplay/HumanSquadAI';
import type { PlayerController } from '../gameplay/PlayerController';
import type { ZombieManager } from '../gameplay/ZombieAI';
import type { UnifiedInput, UnifiedInputState } from '../input/UnifiedInput';
import type { TouchVisibilityMode } from '../input/TouchControls';

export interface GameModeMeta {
  id: GameModeId;
  title: string;
  desc: string;
}

export const GAME_MODES: GameModeMeta[] = [
  {
    id: 'crossfire_sandbox',
    title: 'Crossfire Sandbox (Faction Clash)',
    desc: 'Live Infected vs. Purge Corps street war with real-time faction spawn sliders.'
  },
  {
    id: 'endless_siege',
    title: 'Endless Siege (Wave Survival)',
    desc: 'Hold the arena against escalating waves; Commander Vance & Specimen-0 deploy on boss waves.'
  },
  {
    id: 'scavenge_extraction',
    title: 'Scavenge & Extraction (UH-60 LZ)',
    desc: 'Recover 3 encrypted Bio-Drives, pop the Extraction flare, and hold until EVAC-04 touchdown.'
  },
  {
    id: 'story_escape',
    title: 'Story Escape (3-Act Campaign)',
    desc: 'Play the 3-Act FALSE POSITIVE campaign with Dr. Voss logs, convoy dilemma, and 3 endings.'
  }
];

export type HitMarkerKind = 'none' | 'body' | 'head' | 'kill' | 'headkill' | 'shield';

export interface CommsLogEntry {
  sender: string;
  text: string;
  timeMs: number;
}

export interface CombatHUDUpdateOptions {
  bosses?: CombatActor[];
  helipadPos?: { x: number; z: number };
  cameraForward?: { x: number; z: number };
  bowCharge?: number;
  hitKind?: HitMarkerKind;
  damageWorldPos?: { x: number; z: number } | null;
  damageAgeSec?: number;
  objectiveProgress?: number | null;
  objectiveProgressStyle?: 'drives' | 'evac' | 'uplink';
  arenaName?: string;
}

export interface HUDCallbacks {
  onAudioUnlockStart: () => void;
  onSelectSurvivor: (id: SurvivorId) => void;
  onSelectMode: (mode: GameModeId) => void;
  onToggleModule: (key: StoryModuleKey, enabled: boolean) => void;
  onDeploy: () => void;
  onResume: () => void;
  onReturnToMenu: () => void;
  onSetThermalPreset: (preset: ThermalPresetId) => void;
  onSetTouchMode: (mode: TouchVisibilityMode) => void;
  onSetCameraMode: (mode: CameraModeId) => void;
  onToggleLighting: () => void;
  onSandboxSliders: (zombies: number, humans: number) => void;
  onDeadzoneChange: (dz: number) => void;
  onSelectEnding: (id: 'cold_escape' | 'broadcast_truth' | 'scorched_earth') => void;
  onRetry: () => void;
  // Sprint 2 optional callbacks (100% backward compatible):
  onSelectArena?: (arenaId: ArenaId) => void;
  onSensitivityChange?: (mult: number) => void;
  onMasterVolumeChange?: (vol: number) => void;
  onToggleRadioSubtitles?: (enabled: boolean) => void;
  onModalOpen?: () => void;
  onSwapWeapon?: () => void;
}

type DeployNavSection = 'survivor' | 'arena' | 'mode' | 'modules';

interface BossSlotRefs {
  card: HTMLElement;
  name: HTMLElement;
  badge: HTMLElement;
  hpTxt: HTMLElement;
  fill: HTMLElement;
  visible: boolean;
  lastName: string;
  lastBadge: string;
  lastBadgeClass: string;
  lastHpTxt: string;
  lastPct: number;
  lastWarden: boolean;
}

interface ExtendedPlayerHUDFields {
  lastHitKind?: HitMarkerKind;
  lastDamageWorldPos?: { x: number; z: number };
  lastDamageTime?: number;
  hasRecentDamage?: boolean;
  bowCharge?: number;
  elenaNvgActive?: boolean;
}

interface ExtendedDirectorViewHUDFields {
  objectiveText?: string;
  objectiveProgress?: number;
  extractionTotal?: number;
  uplinkActive?: boolean;
  uplinkProgress?: number;
  uplinkTimer?: number;
  uplinkTotal?: number;
  activeEndingMode?: string;
  helipadPos?: { x: number; z: number };
  arenaName?: string;
}

interface ExtendedDirectorHUDFields {
  extractionTotal?: number;
  uplinkActive?: boolean;
  uplinkProgress?: number;
  uplinkTimer?: number;
  uplinkTotal?: number;
  helipadPos?: { x: number; z: number };
}

const CAM_SHORT: Record<CameraModeId, string> = {
  tps: 'TPP',
  fps: 'FPP',
  elevated: 'TOP',
  ortho: 'ISO'
};

const ARENA_SHORT_TITLES: Record<ArenaId, { title: string; sub: string }> = {
  sector7: { title: 'SECTOR 7', sub: 'Transit Yard' },
  ward5: { title: 'WARD 5', sub: 'Hospital' },
  sektor9: { title: 'SEKTOR-9', sub: 'Factory' }
};

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

export class GameHUD {
  // Cached screen & modal containers (zero getElementById during rAF!)
  private readonly startGate: HTMLElement;
  private readonly startBadge: HTMLElement | null;
  private readonly startGamepadPill: HTMLElement | null;
  private readonly deployMenu: HTMLElement;
  private readonly hudEl: HTMLElement;
  private readonly pauseModal: HTMLElement;
  private readonly endingModal: HTMLElement;
  private readonly gameoverModal: HTMLElement;
  private readonly nvgOverlay: HTMLElement;
  private readonly damageVignette: HTMLElement;

  // Cached deploy menu refs
  private readonly survivorListEl: HTMLElement;
  private readonly dossierEl: HTMLElement;
  private readonly arenaListEl: HTMLElement | null;
  private readonly arenaTooltipEl: HTMLElement | null;
  private readonly modeListEl: HTMLElement;
  private readonly modeTooltipEl: HTMLElement | null;
  private readonly moduleTogglesEl: HTMLElement;
  private readonly moduleTooltipEl: HTMLElement | null;
  private readonly navSecSurvivor: HTMLElement | null;
  private readonly navSecArena: HTMLElement | null;
  private readonly navSecMode: HTMLElement | null;
  private readonly navSecModules: HTMLElement | null;

  // Cached menu & pause controls
  private readonly btnLightingToggle: HTMLElement | null;
  private readonly btnPauseLighting: HTMLElement | null;
  private readonly btnThermalQuick: HTMLElement | null;
  private readonly btnPresetCool: HTMLElement | null;
  private readonly btnPresetBalanced: HTMLElement | null;
  private readonly btnTouchAuto: HTMLElement | null;
  private readonly btnTouchOn: HTMLElement | null;
  private readonly btnTouchOff: HTMLElement | null;
  private readonly btnRadioSubtitles: HTMLElement | null;
  private readonly btnCamTps: HTMLElement | null;
  private readonly btnCamFps: HTMLElement | null;
  private readonly btnCamElevated: HTMLElement | null;
  private readonly btnCamOrtho: HTMLElement | null;
  private readonly tcCamLabel: HTMLElement | null;

  // Cached pause telemetry & comms log
  private readonly cntZombies: HTMLElement;
  private readonly cntHumans: HTMLElement;
  private readonly cntCrossfire: HTMLElement;
  private readonly statFps: HTMLElement;
  private readonly statDc: HTMLElement;
  private readonly statBackend: HTMLElement;
  private readonly statPreset: HTMLElement;
  private readonly pauseDeviceTag: HTMLElement;
  private readonly hudControlsBar: HTMLElement;
  private readonly pauseCommsLog: HTMLElement | null;
  private readonly sliderSensitivity: HTMLInputElement | null;
  private readonly valSensitivity: HTMLElement | null;
  private readonly sliderVolume: HTMLInputElement | null;
  private readonly valVolume: HTMLElement | null;

  // Cached combat HUD refs
  private readonly hudObjTitle: HTMLElement;
  private readonly hudScore: HTMLElement;
  private readonly hudLzNav: HTMLElement | null;
  private readonly hudLzArrow: HTMLElement | null;
  private readonly hudLzDist: HTMLElement | null;
  private readonly hudObjProgressWrap: HTMLElement | null;
  private readonly hudObjProgressFill: HTMLElement | null;
  private readonly hudKillfeed: HTMLElement;
  private readonly hudScannerBanner: HTMLElement;
  private readonly hudCallsign: HTMLElement;
  private readonly hudCamBadge: HTMLElement;
  private readonly barHp: HTMLElement;
  private readonly numHp: HTMLElement;
  private readonly barArmor: HTMLElement;
  private readonly numArmor: HTMLElement;
  private readonly rowAntigen: HTMLElement;
  private readonly barAntigen: HTMLElement;
  private readonly numAntigen: HTMLElement;
  private readonly barStamina: HTMLElement | null;
  private readonly hudBuffs: HTMLElement | null;
  private readonly hudWeaponName: HTMLElement;
  private readonly hudMag: HTMLElement;
  private readonly hudReserve: HTMLElement;
  private readonly hudReloadLabel: HTMLElement;
  private readonly hudFlares: HTMLElement;
  private readonly hudMedkits: HTMLElement;
  private readonly hudPerk: HTMLElement;

  // Cached center HUD & overlays
  private readonly reticleEl: HTMLElement;
  private readonly reticleRing: HTMLElement;
  private readonly hitmarker: HTMLElement;
  private readonly bowChargeWrap: HTMLElement | null;
  private readonly bowChargeFill: HTMLElement | null;
  private readonly damageIndicator: HTMLElement | null;
  private readonly damageArcSvg: SVGElement | null;
  private readonly radioBar: HTMLElement;
  private readonly radioSender: HTMLElement | null;
  private readonly radioText: HTMLElement | null;

  // Cached boss bar slots (pre-allocated 2 slots)
  private readonly bossBarsWrap: HTMLElement | null;
  private readonly bossSlots: BossSlotRefs[] = [];

  // Cached debrief modal refs
  private readonly debriefEyebrow: HTMLElement;
  private readonly debriefTitle: HTMLElement;
  private readonly debriefSummary: HTMLElement;
  private readonly debriefStats: HTMLElement;

  // Dynamic state
  private currentScreen: 'start' | 'deploy' | 'playing' | 'paused' = 'start';
  private selectedSurvivor: SurvivorId = 'marcus';
  private selectedArena: ArenaId = 'sector7';
  private selectedMode: GameModeId = 'crossfire_sandbox';
  private nightLighting = false;
  private currentPreset: ThermalPresetId = 'balanced';
  private radioSubtitlesEnabled = true;
  private radioTimer = 0;
  private commsArchive: CommsLogEntry[] = [];
  private commsLogDirty = false;
  private lastInputRef: UnifiedInput | null = null;

  // Deploy menu gamepad navigation state
  private navSection: DeployNavSection = 'survivor';
  private navModuleIndex = 0;
  private readonly moduleKeys: StoryModuleKey[];
  private moduleRows: HTMLLabelElement[] = [];

  // Directional damage indicator state
  private damageArcTimer = 0;
  private damageArcWorldX = 0;
  private damageArcWorldZ = 0;
  private hasDamageArcPos = false;
  private lastSeenPlayerDamageTime = -1;
  private readonly damageArcDuration = 0.65;

  // Modal transition state (ensures pointer lock always exits on modal open)
  private endingModalOpen = false;
  private gameoverModalOpen = false;

  // Dirty-check caches to eliminate per-frame DOM mutations
  private lastGamepadBannerText = '';
  private lastObjTitle = '';
  private lastScoreStr = '';
  private lastObjProgressPct = -1;
  private lastObjProgressVisible = false;
  private lastObjProgressClass = '';
  private lastLzVisible = false;
  private lastLzDistStr = '';
  private lastLzAngleDeg = 9999;
  private lastKillfeedKey = '';
  private lastControlsDevice = '';
  private lastCallsign = '';
  private lastCamShort = '';
  private lastHpPct = -1;
  private lastHpNumStr = '';
  private lastArmorPct = -1;
  private lastArmorNumStr = '';
  private lastAntigenVisible: boolean | null = null;
  private lastAntigenPct = -1;
  private lastAntigenNumStr = '';
  private lastStaminaPct = -1;
  private lastBuffMask = -1;
  private lastWeaponName = '';
  private lastMagStr = '';
  private lastLowAmmo = false;
  private lastReserveStr = '';
  private lastReloadStr = '';
  private lastFlaresStr = '';
  private lastMedkitsStr = '';
  private lastPerkStr = '';
  private lastPerkReady: boolean | null = null;
  private lastSpreadStr = '';
  private lastHitOpacity = '';
  private lastHitKindClass = '';
  private lastBowVisible = false;
  private lastBowPct = -1;
  private lastDamageVigOpacity = '';
  private lastDamageArcOpacity = '';
  private lastDamageArcRot = 9999;
  private lastBossContainerVisible = false;
  private lastScannerActive = false;
  private lastShowReticle: boolean | null = null;

  // Pause telemetry dirty cache
  private lastFps = -1;
  private lastDc = -1;
  private lastBackendStr = '';
  private lastPresetStr = '';
  private lastDeviceTag = '';
  private lastCntZ = -1;
  private lastCntH = -1;
  private lastCnt3w = -1;

  constructor(private cb: HUDCallbacks) {
    this.startGate = document.getElementById('start-gate')!;
    this.startBadge = document.getElementById('start-badge');
    this.startGamepadPill = document.getElementById('start-gamepad-pill');
    this.deployMenu = document.getElementById('deploy-menu')!;
    this.hudEl = document.getElementById('hud')!;
    this.pauseModal = document.getElementById('pause-modal')!;
    this.endingModal = document.getElementById('ending-modal')!;
    this.gameoverModal = document.getElementById('gameover-modal')!;
    this.nvgOverlay = document.getElementById('nvg-overlay')!;
    this.damageVignette = document.getElementById('damage-vignette')!;

    this.survivorListEl = document.getElementById('survivor-list')!;
    this.dossierEl = document.getElementById('survivor-dossier')!;
    this.arenaListEl = document.getElementById('arena-list');
    this.arenaTooltipEl = document.getElementById('arena-tooltip');
    this.modeListEl = document.getElementById('mode-list')!;
    this.modeTooltipEl = document.getElementById('mode-tooltip');
    this.moduleTogglesEl = document.getElementById('story-module-toggles')!;
    this.moduleTooltipEl = document.getElementById('module-tooltip');
    this.navSecSurvivor = document.getElementById('nav-sec-survivor');
    this.navSecArena = document.getElementById('nav-sec-arena');
    this.navSecMode = document.getElementById('nav-sec-mode');
    this.navSecModules = document.getElementById('nav-sec-modules');

    this.btnLightingToggle = document.getElementById('btn-lighting-toggle');
    this.btnPauseLighting = document.getElementById('btn-pause-lighting');
    this.btnThermalQuick = document.getElementById('btn-thermal-quick');
    this.btnPresetCool = document.getElementById('btn-preset-cool');
    this.btnPresetBalanced = document.getElementById('btn-preset-balanced');
    this.btnTouchAuto = document.getElementById('btn-touch-auto');
    this.btnTouchOn = document.getElementById('btn-touch-on');
    this.btnTouchOff = document.getElementById('btn-touch-off');
    this.btnRadioSubtitles = document.getElementById('btn-radio-subtitles');
    this.btnCamTps = document.getElementById('btn-cam-tps');
    this.btnCamFps = document.getElementById('btn-cam-fps');
    this.btnCamElevated = document.getElementById('btn-cam-elevated');
    this.btnCamOrtho = document.getElementById('btn-cam-ortho');
    this.tcCamLabel = document.getElementById('tc-cam-label');

    this.cntZombies = document.getElementById('cnt-zombies')!;
    this.cntHumans = document.getElementById('cnt-humans')!;
    this.cntCrossfire = document.getElementById('cnt-crossfire')!;
    this.statFps = document.getElementById('stat-fps')!;
    this.statDc = document.getElementById('stat-dc')!;
    this.statBackend = document.getElementById('stat-backend')!;
    this.statPreset = document.getElementById('stat-preset')!;
    this.pauseDeviceTag = document.getElementById('pause-device-tag')!;
    this.hudControlsBar = document.getElementById('hud-controls-bar')!;
    this.pauseCommsLog = document.getElementById('pause-comms-log');
    this.sliderSensitivity = document.getElementById('slider-sensitivity') as HTMLInputElement | null;
    this.valSensitivity = document.getElementById('val-sensitivity');
    this.sliderVolume = document.getElementById('slider-volume') as HTMLInputElement | null;
    this.valVolume = document.getElementById('val-volume');

    this.hudObjTitle = document.getElementById('hud-obj-title')!;
    this.hudScore = document.getElementById('hud-score')!;
    this.hudLzNav = document.getElementById('hud-lz-nav');
    this.hudLzArrow = document.getElementById('hud-lz-arrow');
    this.hudLzDist = document.getElementById('hud-lz-dist');
    this.hudObjProgressWrap = document.getElementById('hud-obj-progress-wrap');
    this.hudObjProgressFill = document.getElementById('hud-obj-progress-fill');
    this.hudKillfeed = document.getElementById('hud-killfeed')!;
    this.hudScannerBanner = document.getElementById('hud-scanner-banner')!;
    this.hudCallsign = document.getElementById('hud-callsign')!;
    this.hudCamBadge = document.getElementById('hud-cam-badge')!;
    this.barHp = document.getElementById('bar-hp')!;
    this.numHp = document.getElementById('num-hp')!;
    this.barArmor = document.getElementById('bar-armor')!;
    this.numArmor = document.getElementById('num-armor')!;
    this.rowAntigen = document.getElementById('row-antigen')!;
    this.barAntigen = document.getElementById('bar-antigen')!;
    this.numAntigen = document.getElementById('num-antigen')!;
    this.barStamina = document.getElementById('bar-stamina');
    this.hudBuffs = document.getElementById('hud-buffs');
    this.hudWeaponName = document.getElementById('hud-weapon-name')!;
    this.hudMag = document.getElementById('hud-mag')!;
    this.hudReserve = document.getElementById('hud-reserve')!;
    this.hudReloadLabel = document.getElementById('hud-reload-label')!;
    this.hudFlares = document.getElementById('hud-flares')!;
    this.hudMedkits = document.getElementById('hud-medkits')!;
    this.hudPerk = document.getElementById('hud-perk')!;

    this.reticleEl = document.getElementById('reticle')!;
    this.reticleRing = document.getElementById('reticle-ring')!;
    this.hitmarker = document.getElementById('hitmarker')!;
    this.bowChargeWrap = document.getElementById('bow-charge-wrap');
    this.bowChargeFill = document.getElementById('bow-charge-fill');
    this.damageIndicator = document.getElementById('damage-indicator');
    this.damageArcSvg = this.damageIndicator?.querySelector('svg') ?? null;
    this.radioBar = document.getElementById('radio-bar')!;
    this.radioSender = document.getElementById('radio-sender');
    this.radioText = document.getElementById('radio-text');

    this.bossBarsWrap = document.getElementById('hud-boss-bars');
    for (let i = 0; i < 2; i++) {
      const card = document.getElementById(`boss-bar-${i}`);
      const name = document.getElementById(`boss-name-${i}`);
      const badge = document.getElementById(`boss-badge-${i}`);
      const hpTxt = document.getElementById(`boss-hp-txt-${i}`);
      const fill = document.getElementById(`boss-fill-${i}`);
      if (card && name && badge && hpTxt && fill) {
        this.bossSlots.push({
          card,
          name,
          badge,
          hpTxt,
          fill,
          visible: false,
          lastName: '',
          lastBadge: '',
          lastBadgeClass: '',
          lastHpTxt: '',
          lastPct: -1,
          lastWarden: false
        });
      }
    }

    this.debriefEyebrow = document.getElementById('debrief-eyebrow')!;
    this.debriefTitle = document.getElementById('debrief-title')!;
    this.debriefSummary = document.getElementById('debrief-summary')!;
    this.debriefStats = document.getElementById('debrief-stats')!;

    this.moduleKeys = Object.keys(storyData.modules) as StoryModuleKey[];

    this.buildSurvivorCards();
    this.buildArenaCards();
    this.buildModeCards();
    this.buildStoryModuleToggles();
    this.bindStaticButtons();
    this.renderDossier('marcus');
    this.updateDeployNavHighlight();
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

    this.btnLightingToggle?.addEventListener('click', () => this.cb.onToggleLighting());
    this.btnPauseLighting?.addEventListener('click', () => this.cb.onToggleLighting());

    this.btnThermalQuick?.addEventListener('click', () => {
      const next: ThermalPresetId = this.currentPreset === 'balanced' ? 'cool' : 'balanced';
      this.cb.onSetThermalPreset(next);
    });
    this.btnPresetCool?.addEventListener('click', () => this.cb.onSetThermalPreset('cool'));
    this.btnPresetBalanced?.addEventListener('click', () => this.cb.onSetThermalPreset('balanced'));

    this.btnTouchAuto?.addEventListener('click', () => this.cb.onSetTouchMode('auto'));
    this.btnTouchOn?.addEventListener('click', () => this.cb.onSetTouchMode('on'));
    this.btnTouchOff?.addEventListener('click', () => this.cb.onSetTouchMode('off'));

    this.btnRadioSubtitles?.addEventListener('click', () => {
      this.setRadioSubtitlesEnabled(!this.radioSubtitlesEnabled);
      this.cb.onToggleRadioSubtitles?.(this.radioSubtitlesEnabled);
    });

    this.btnCamTps?.addEventListener('click', () => this.cb.onSetCameraMode('tps'));
    this.btnCamFps?.addEventListener('click', () => this.cb.onSetCameraMode('fps'));
    this.btnCamElevated?.addEventListener('click', () => this.cb.onSetCameraMode('elevated'));
    this.btnCamOrtho?.addEventListener('click', () => this.cb.onSetCameraMode('ortho'));

    // Top-right competitive nav pills work reliably on desktop clicks regardless of touch-active state
    // (TouchControls uses touchstart + preventDefault so mobile taps never synthesize a duplicate click)
    document.getElementById('tc-cam')?.addEventListener('click', () => {
      const cur = this.tcCamLabel?.textContent;
      this.cb.onSetCameraMode(cur === 'TPP' ? 'fps' : 'tps');
    });
    document.getElementById('tc-fullscreen')?.addEventListener('click', () => {
      if (document.fullscreenElement) {
        document.exitFullscreen().catch(() => {});
      } else {
        const docEl = document.documentElement as HTMLElement & { webkitRequestFullscreen?: () => Promise<void> };
        const p = docEl.requestFullscreen ? docEl.requestFullscreen() : docEl.webkitRequestFullscreen?.();
        if (p && typeof p.catch === 'function') p.catch(() => {});
      }
    });

    // Optional direct callback hook on weapon tray click (TouchControls already feeds swapJustPressed!)
    document.getElementById('hud-weapon-tray')?.addEventListener('click', () => {
      this.cb.onSwapWeapon?.();
    });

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

    if (this.sliderSensitivity) {
      this.sliderSensitivity.addEventListener('input', () => {
        const mult = Number(this.sliderSensitivity!.value);
        if (this.valSensitivity) this.valSensitivity.textContent = `${mult.toFixed(2)}×`;
        if (this.cb.onSensitivityChange) {
          this.cb.onSensitivityChange(mult);
        } else {
          this.lastInputRef?.setSensitivity(mult);
        }
      });
    }

    if (this.sliderVolume) {
      this.sliderVolume.addEventListener('input', () => {
        const pct = Number(this.sliderVolume!.value);
        if (this.valVolume) this.valVolume.textContent = `${pct}%`;
        this.cb.onMasterVolumeChange?.(pct / 100);
      });
    }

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
        <div class="select-card-title">${escapeHtml(s.name)}</div>
        <div class="select-card-sub">${escapeHtml(s.role)}</div>
      `;
      btn.addEventListener('click', () => {
        this.navSection = 'survivor';
        this.updateDeployNavHighlight();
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
    const primaryName = WEAPONS[s.primaryWeapon]?.shortName ?? s.primaryWeapon.toUpperCase();
    const secondaryName = WEAPONS[s.secondaryWeapon]?.shortName ?? s.secondaryWeapon.toUpperCase();
    const hpPct = Math.min(100, Math.round((s.maxHp / 150) * 100));
    const armorPct = Math.min(100, Math.round((s.maxArmor / 80) * 100));
    const mobScore = Math.max(15, Math.min(100, Math.round(((s.moveSpeed - 4.3) / 1.8) * 100)));

    this.dossierEl.innerHTML = `
      <div class="dossier-weapons">${escapeHtml(primaryName)} · ${escapeHtml(secondaryName)}</div>
      <div class="dossier-stats">
        <div class="dossier-stat">
          <div class="dossier-stat-head"><span>HP</span><strong>${s.maxHp}</strong></div>
          <div class="dossier-stat-track"><div class="dossier-stat-fill hp" style="width:${hpPct}%"></div></div>
        </div>
        <div class="dossier-stat">
          <div class="dossier-stat-head"><span>ARM</span><strong>${s.maxArmor}</strong></div>
          <div class="dossier-stat-track"><div class="dossier-stat-fill armor" style="width:${armorPct}%"></div></div>
        </div>
        <div class="dossier-stat">
          <div class="dossier-stat-head"><span>MOB</span><strong>${s.moveSpeed.toFixed(1)}</strong></div>
          <div class="dossier-stat-track"><div class="dossier-stat-fill mob" style="width:${mobScore}%"></div></div>
        </div>
      </div>
      <div class="dossier-perks">
        <div><span class="dossier-perk-tag">PASSIVE</span><strong>${escapeHtml(s.passiveTitle)}:</strong> ${escapeHtml(s.passiveDesc)}</div>
        <div><span class="dossier-perk-tag">ACTIVE</span><strong>${escapeHtml(s.activeTitle)}:</strong> ${escapeHtml(s.activeDesc)}</div>
      </div>
    `;
  }

  private buildArenaCards(): void {
    if (!this.arenaListEl) return;
    this.arenaListEl.innerHTML = '';
    for (const arena of ARENA_CATALOG) {
      const compact = ARENA_SHORT_TITLES[arena.id] ?? {
        title: arena.name.split(':')[0].trim(),
        sub: arena.subtitle
      };
      const sizeText = arena.sizeLabel.replace(/\s+/g, '');
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `arena-card${arena.id === this.selectedArena ? ' active' : ''}`;
      btn.dataset.arenaId = arena.id;
      btn.innerHTML = `
        <div class="arena-card-title">${escapeHtml(compact.title)}</div>
        <div class="arena-card-sub">${escapeHtml(compact.sub)}</div>
        <div class="arena-size-badge">${escapeHtml(sizeText)}</div>
      `;
      btn.addEventListener('mouseenter', () => this.setArenaTooltip(arena.id));
      btn.addEventListener('focus', () => this.setArenaTooltip(arena.id));
      btn.addEventListener('mouseleave', () => this.setArenaTooltip(this.selectedArena));
      btn.addEventListener('click', () => {
        this.navSection = 'arena';
        this.updateDeployNavHighlight();
        this.setSelectedArena(arena.id);
        this.cb.onSelectArena?.(arena.id);
      });
      this.arenaListEl.appendChild(btn);
    }
    this.setArenaTooltip(this.selectedArena);
  }

  private setArenaTooltip(id: ArenaId): void {
    if (!this.arenaTooltipEl) return;
    const meta = ARENA_CATALOG.find((a) => a.id === id) ?? ARENA_CATALOG[0];
    this.arenaTooltipEl.textContent = `${meta.subtitle} — ${meta.sizeLabel}`;
  }

  public setSelectedArena(id: ArenaId): void {
    this.selectedArena = id;
    if (this.arenaListEl) {
      this.arenaListEl.querySelectorAll<HTMLButtonElement>('.arena-card').forEach((b) => {
        b.classList.toggle('active', b.dataset.arenaId === id);
      });
    }
    this.setArenaTooltip(id);
    if (this.startBadge) {
      const short = ARENA_SHORT_TITLES[id]?.title ?? 'SECTOR 7';
      this.startBadge.textContent = `${short} · DIRECTIVE 9`;
    }
  }

  private buildModeCards(): void {
    this.modeListEl.innerHTML = '';
    for (const m of GAME_MODES) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `select-card${m.id === this.selectedMode ? ' active' : ''}`;
      btn.dataset.modeId = m.id;
      const shortTitle = m.title.split('(')[0].trim();
      btn.innerHTML = `<div class="select-card-title">${escapeHtml(shortTitle)}</div>`;
      btn.addEventListener('mouseenter', () => this.setModeTooltip(m.id));
      btn.addEventListener('focus', () => this.setModeTooltip(m.id));
      btn.addEventListener('mouseleave', () => this.setModeTooltip(this.selectedMode));
      btn.addEventListener('click', () => {
        this.navSection = 'mode';
        this.updateDeployNavHighlight();
        this.setSelectedMode(m.id);
        this.cb.onSelectMode(m.id);
      });
      this.modeListEl.appendChild(btn);
    }
    this.setModeTooltip(this.selectedMode);
  }

  private setModeTooltip(mode: GameModeId): void {
    if (!this.modeTooltipEl) return;
    const meta = GAME_MODES.find((m) => m.id === mode) ?? GAME_MODES[0];
    this.modeTooltipEl.textContent = meta.desc;
  }

  public setSelectedMode(mode: GameModeId): void {
    this.selectedMode = mode;
    this.modeListEl.querySelectorAll<HTMLButtonElement>('.select-card').forEach((b) => {
      b.classList.toggle('active', b.dataset.modeId === mode);
    });
    this.setModeTooltip(mode);
  }

  private buildStoryModuleToggles(): void {
    this.moduleTogglesEl.innerHTML = '';
    this.moduleRows = [];
    for (let i = 0; i < this.moduleKeys.length; i++) {
      const key = this.moduleKeys[i];
      const mod = storyData.modules[key];
      const row = document.createElement('label');
      row.className = 'toggle-row';
      row.innerHTML = `
        <span>${escapeHtml(mod.name)}</span>
        <input type="checkbox" ${mod.enabled ? 'checked' : ''} data-mod="${key}" />
      `;
      const input = row.querySelector('input')!;
      row.addEventListener('mouseenter', () => this.setModuleTooltip(key));
      input.addEventListener('focus', () => this.setModuleTooltip(key));
      input.addEventListener('change', () => {
        this.navSection = 'modules';
        this.navModuleIndex = i;
        this.updateDeployNavHighlight();
        this.setModuleTooltip(key);
        this.cb.onToggleModule(key, input.checked);
      });
      this.moduleTogglesEl.appendChild(row);
      this.moduleRows.push(row);
    }
    if (this.moduleKeys.length > 0) {
      this.setModuleTooltip(this.moduleKeys[0]);
    }
  }

  private setModuleTooltip(key: StoryModuleKey): void {
    if (!this.moduleTooltipEl) return;
    const mod = storyData.modules[key];
    if (mod) this.moduleTooltipEl.textContent = mod.description;
  }

  private updateDeployNavHighlight(): void {
    this.navSecSurvivor?.classList.toggle('nav-focused', this.navSection === 'survivor');
    this.navSecArena?.classList.toggle('nav-focused', this.navSection === 'arena');
    this.navSecMode?.classList.toggle('nav-focused', this.navSection === 'mode');
    this.navSecModules?.classList.toggle('nav-focused', this.navSection === 'modules');
    for (let i = 0; i < this.moduleRows.length; i++) {
      this.moduleRows[i].classList.toggle('nav-item-focused', this.navSection === 'modules' && i === this.navModuleIndex);
    }
  }

  /**
   * Gamepad & keyboard navigation on Start Gate (A / Start begins deployment).
   * Note: Browser Web Audio still requires one user tap/click gesture if not unlocked yet.
   */
  public handleStartGateInput(st: UnifiedInputState): boolean {
    if (st.menuConfirm || st.menuStart) {
      this.cb.onAudioUnlockStart();
      return true;
    }
    return false;
  }

  /**
   * Full Gamepad (D-Pad Up/Down/Left/Right + LB/RB + A + Start) & Keyboard navigation on Deploy Menu.
   */
  public handleDeployMenuInput(st: UnifiedInputState): boolean {
    const sections: DeployNavSection[] = ['survivor', 'arena', 'mode', 'modules'];
    let handled = false;

    if (st.menuPrevTab) {
      const idx = (sections.indexOf(this.navSection) + sections.length - 1) % sections.length;
      this.navSection = sections[idx];
      this.updateDeployNavHighlight();
      handled = true;
    } else if (st.menuNextTab) {
      const idx = (sections.indexOf(this.navSection) + 1) % sections.length;
      this.navSection = sections[idx];
      this.updateDeployNavHighlight();
      handled = true;
    }

    if (st.menuLeft || st.menuRight) {
      const dir = st.menuRight ? 1 : -1;
      if (this.navSection === 'arena') {
        const idx = ARENA_CATALOG.findIndex((a) => a.id === this.selectedArena);
        const nextIdx = (idx + dir + ARENA_CATALOG.length) % ARENA_CATALOG.length;
        const nextArena = ARENA_CATALOG[nextIdx].id;
        this.setSelectedArena(nextArena);
        this.cb.onSelectArena?.(nextArena);
        handled = true;
      } else if (this.navSection === 'survivor' && st.menuRight) {
        this.navSection = 'arena';
        this.updateDeployNavHighlight();
        handled = true;
      } else if (this.navSection !== 'survivor' && st.menuLeft) {
        this.navSection = 'survivor';
        this.updateDeployNavHighlight();
        handled = true;
      }
    }

    if (st.menuUp || st.menuDown) {
      const dir = st.menuDown ? 1 : -1;
      if (this.navSection === 'survivor') {
        const idx = SURVIVORS.findIndex((s) => s.id === this.selectedSurvivor);
        const nextIdx = (idx + dir + SURVIVORS.length) % SURVIVORS.length;
        const nextId = SURVIVORS[nextIdx].id;
        this.setSelectedSurvivor(nextId);
        this.cb.onSelectSurvivor(nextId);
        handled = true;
      } else if (this.navSection === 'arena') {
        if (st.menuDown) {
          this.navSection = 'mode';
          this.updateDeployNavHighlight();
        } else {
          const idx = ARENA_CATALOG.findIndex((a) => a.id === this.selectedArena);
          const nextIdx = (idx + dir + ARENA_CATALOG.length) % ARENA_CATALOG.length;
          const nextArena = ARENA_CATALOG[nextIdx].id;
          this.setSelectedArena(nextArena);
          this.cb.onSelectArena?.(nextArena);
        }
        handled = true;
      } else if (this.navSection === 'mode') {
        const idx = GAME_MODES.findIndex((m) => m.id === this.selectedMode);
        const nextIdx = (idx + dir + GAME_MODES.length) % GAME_MODES.length;
        const nextMode = GAME_MODES[nextIdx].id;
        this.setSelectedMode(nextMode);
        this.cb.onSelectMode(nextMode);
        handled = true;
      } else if (this.navSection === 'modules' && this.moduleKeys.length > 0) {
        this.navModuleIndex = (this.navModuleIndex + dir + this.moduleKeys.length) % this.moduleKeys.length;
        this.setModuleTooltip(this.moduleKeys[this.navModuleIndex]);
        this.updateDeployNavHighlight();
        handled = true;
      }
    }

    if (st.menuConfirm) {
      if (this.navSection === 'modules' && this.moduleRows[this.navModuleIndex]) {
        const key = this.moduleKeys[this.navModuleIndex];
        const input = this.moduleRows[this.navModuleIndex].querySelector<HTMLInputElement>('input');
        if (input) {
          input.checked = !input.checked;
          this.cb.onToggleModule(key, input.checked);
        }
        return true;
      }
      this.cb.onDeploy();
      return true;
    }

    if (st.pauseJustPressed) {
      this.cb.onDeploy();
      return true;
    }

    return handled;
  }

  public setScreen(screen: 'start' | 'deploy' | 'playing' | 'paused'): void {
    this.currentScreen = screen;
    this.startGate.classList.toggle('visible', screen === 'start');
    this.deployMenu.classList.toggle('visible', screen === 'deploy');
    this.hudEl.classList.toggle('visible', screen === 'playing' || screen === 'paused');
    this.pauseModal.classList.toggle('visible', screen === 'paused');
    if (screen === 'paused') {
      this.renderCommsArchiveIfDirty();
      // Force telemetry refresh on opening pause
      this.lastFps = -1;
      this.lastDc = -1;
      this.lastCntZ = -1;
      this.lastCntH = -1;
      this.lastCnt3w = -1;
    }
  }

  public setPresetUI(preset: ThermalPresetId): void {
    this.currentPreset = preset;
    this.btnPresetCool?.classList.toggle('active', preset === 'cool');
    this.btnPresetBalanced?.classList.toggle('active', preset === 'balanced');
    if (this.btnThermalQuick) {
      this.btnThermalQuick.textContent = preset === 'cool' ? 'COOL' : 'BALANCED';
      this.btnThermalQuick.classList.toggle('active', preset === 'cool');
    }
  }

  public setTouchModeUI(mode: TouchVisibilityMode): void {
    this.btnTouchAuto?.classList.toggle('active', mode === 'auto');
    this.btnTouchOn?.classList.toggle('active', mode === 'on');
    this.btnTouchOff?.classList.toggle('active', mode === 'off');
  }

  public setLightingUI(night: boolean): void {
    this.nightLighting = night;
    if (this.btnLightingToggle) {
      this.btnLightingToggle.textContent = night ? 'NIGHT' : 'DAY';
      this.btnLightingToggle.classList.toggle('active', night);
    }
    if (this.btnPauseLighting) {
      this.btnPauseLighting.textContent = night ? 'LIGHT: NIGHT' : 'LIGHT: DAY';
      this.btnPauseLighting.classList.toggle('active', night);
    }
  }

  public setSensitivityUI(mult: number): void {
    const clamped = Math.max(0.4, Math.min(2.2, mult));
    if (this.sliderSensitivity) this.sliderSensitivity.value = clamped.toFixed(2);
    if (this.valSensitivity) this.valSensitivity.textContent = `${clamped.toFixed(2)}×`;
  }

  public setMasterVolumeUI(vol01: number): void {
    const pct = Math.round(Math.max(0, Math.min(1, vol01)) * 100);
    if (this.sliderVolume) this.sliderVolume.value = String(pct);
    if (this.valVolume) this.valVolume.textContent = `${pct}%`;
  }

  public setRadioSubtitlesEnabled(enabled: boolean): void {
    this.radioSubtitlesEnabled = enabled;
    if (this.btnRadioSubtitles) {
      this.btnRadioSubtitles.textContent = enabled ? 'RADIO: ON' : 'RADIO: OFF';
      this.btnRadioSubtitles.classList.toggle('active', enabled);
    }
    if (!enabled) {
      this.radioBar.classList.remove('visible');
      this.radioTimer = 0;
    }
  }

  public setNightVisionUI(enabled: boolean): void {
    this.nvgOverlay.classList.toggle('active', enabled);
  }

  /**
   * Shows a compact 1–2 line translucent radio / intel subtitle pill above the bottom HUD
   * and logs EVERY message into the Pause Modal Comms Archive.
   * Backward-compatible with both showRadioMessage(msg, durationSec) and showRadioMessage(msg, sender, durationSec).
   */
  public showRadioMessage(msg: string, senderOrDuration?: string | number, durationSec?: number): void {
    const raw = (msg ?? '').trim();
    if (!raw) return;

    let sender = '';
    let body = raw;
    let duration = 5.0;

    if (typeof senderOrDuration === 'number') {
      duration = senderOrDuration > 0 ? senderOrDuration : 5.0;
    } else if (typeof senderOrDuration === 'string' && senderOrDuration.trim().length > 0) {
      sender = senderOrDuration.trim();
      duration = durationSec && durationSec > 0 ? durationSec : 5.0;
    } else if (durationSec && durationSec > 0) {
      duration = durationSec;
    }

    // Normalize optional wrapping brackets on explicit sender (e.g. "[ZERO]" -> "ZERO")
    const senderBracketMatch = sender.match(/^\[([^\]]+)\]$/);
    if (senderBracketMatch) {
      sender = senderBracketMatch[1].trim();
    }

    // Always detect and strip leading [TAG] prefix(es) from msg so sender is NEVER duplicated
    let leadingTagMatch = body.match(/^\[([^\]]+)\]\s*(.*)$/);
    while (leadingTagMatch) {
      const tag = leadingTagMatch[1].trim();
      const rest = leadingTagMatch[2].trim();
      if ((!sender || sender.toUpperCase() === 'COMMS') && tag) {
        sender = tag;
      }
      if (!rest) {
        body = tag;
        break;
      }
      body = rest;
      const nextMatch = body.match(/^\[([^\]]+)\]\s*(.*)$/);
      if (nextMatch && nextMatch[1].trim().toUpperCase() === sender.toUpperCase()) {
        leadingTagMatch = nextMatch;
      } else {
        leadingTagMatch = null;
      }
    }

    if (!sender) {
      sender = 'COMMS';
    }

    const nowMs = performance.now();
    const prev = this.commsArchive[this.commsArchive.length - 1];
    if (!prev || prev.text !== body || prev.sender !== sender || nowMs - prev.timeMs > 1500) {
      this.commsArchive.push({ sender, text: body, timeMs: nowMs });
      if (this.commsArchive.length > 40) {
        this.commsArchive.shift();
      }
      this.commsLogDirty = true;
      if (this.currentScreen === 'paused') {
        this.renderCommsArchiveIfDirty();
      }
    }

    if (!this.radioSubtitlesEnabled) {
      this.radioBar.classList.remove('visible');
      this.radioTimer = 0;
      return;
    }

    if (this.radioSender && this.radioText) {
      this.radioSender.textContent = `[${sender}]`;
      this.radioText.textContent = body;
    } else {
      this.radioBar.textContent = `[${sender}] ${body}`;
    }
    this.radioBar.classList.add('visible');
    this.radioTimer = duration;
  }

  public clearCommsArchive(): void {
    this.commsArchive.length = 0;
    this.commsLogDirty = true;
    this.radioBar.classList.remove('visible');
    this.radioTimer = 0;
    if (this.currentScreen === 'paused') {
      this.renderCommsArchiveIfDirty();
    }
  }

  private renderCommsArchiveIfDirty(): void {
    if (!this.pauseCommsLog || !this.commsLogDirty) return;
    this.commsLogDirty = false;
    if (this.commsArchive.length === 0) {
      this.pauseCommsLog.innerHTML = '<div class="comms-empty">No radio transmissions logged yet.</div>';
      return;
    }
    let html = '';
    for (let i = 0; i < this.commsArchive.length; i++) {
      const e = this.commsArchive[i];
      html += `<div class="comms-entry"><span class="comms-entry-sender">[${escapeHtml(e.sender)}]</span>${escapeHtml(e.text)}</div>`;
    }
    this.pauseCommsLog.innerHTML = html;
    this.pauseCommsLog.scrollTop = this.pauseCommsLog.scrollHeight;
  }

  /**
   * Manually triggers the directional red damage arc pointing toward a world-space attacker position.
   */
  public triggerDamageDirection(worldPos: { x: number; z: number }): void {
    this.damageArcWorldX = worldPos.x;
    this.damageArcWorldZ = worldPos.z;
    this.hasDamageArcPos = true;
    this.damageArcTimer = this.damageArcDuration;
  }

  private releasePointerLockForModal(): void {
    try {
      if (document.pointerLockElement) {
        document.exitPointerLock();
      }
    } catch {
      // Ignored if browser denies pointer lock release
    }
    this.cb.onModalOpen?.();
  }

  public showEndingModal(visible: boolean): void {
    if (visible && !this.endingModalOpen) {
      this.endingModalOpen = true;
      this.endingModal.classList.add('visible');
      this.releasePointerLockForModal();
    } else if (!visible && this.endingModalOpen) {
      this.endingModalOpen = false;
      this.endingModal.classList.remove('visible');
    }
  }

  public showGameOver(
    visible: boolean,
    eyebrow?: string,
    title?: string,
    summary?: string,
    statsText?: string
  ): void {
    if (visible) {
      if (eyebrow !== undefined && this.debriefEyebrow.textContent !== eyebrow) {
        this.debriefEyebrow.textContent = eyebrow;
      }
      if (title !== undefined && this.debriefTitle.textContent !== title) {
        this.debriefTitle.textContent = title;
      }
      if (summary !== undefined && this.debriefSummary.textContent !== summary) {
        this.debriefSummary.textContent = summary;
      }
      if (statsText !== undefined && this.debriefStats.textContent !== statsText) {
        this.debriefStats.textContent = statsText;
      }
      if (!this.gameoverModalOpen) {
        this.gameoverModalOpen = true;
        this.gameoverModal.classList.add('visible');
        this.releasePointerLockForModal();
      }
    } else if (this.gameoverModalOpen) {
      this.gameoverModalOpen = false;
      this.gameoverModal.classList.remove('visible');
    }
  }

  public updateGamepadBanner(connected: boolean, label: string): void {
    if (!this.startGamepadPill) return;
    const text = connected
      ? `Gamepad: ${label.slice(0, 26)} · A/Start (Tap for Audio)`
      : 'Touch · Gamepad · KB+M Ready';
    if (text !== this.lastGamepadBannerText) {
      this.lastGamepadBannerText = text;
      this.startGamepadPill.textContent = text;
    }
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
    input: UnifiedInput,
    options?: CombatHUDUpdateOptions
  ): void {
    this.lastInputRef = input;
    const pExt = player as PlayerController & ExtendedPlayerHUDFields;
    const v = director.view as typeof director.view & ExtendedDirectorViewHUDFields;
    const dirExt = director as AIDirector & ExtendedDirectorHUDFields;

    // 1. Radio subtitle ticker auto-fade
    if (this.radioTimer > 0) {
      this.radioTimer -= dt;
      if (this.radioTimer <= 0) {
        this.radioTimer = 0;
        this.radioBar.classList.remove('visible');
      }
    }

    // 2. Objective Pill + Integrated Progress Bar + Helipad LZ Bearing/Distance
    const uplinkActive = Boolean(v.uplinkActive || dirExt.uplinkActive);
    const uplinkTimer = v.uplinkTimer ?? dirExt.uplinkTimer ?? 0;
    const uplinkTotal = Math.max(1, v.uplinkTotal ?? dirExt.uplinkTotal ?? 35);
    const extractionTotal = Math.max(1, v.extractionTotal ?? dirExt.extractionTotal ?? 60);

    const shortObj =
      v.objectiveText && v.objectiveText.length > 0
        ? v.objectiveText
        : uplinkActive
        ? `UPLINK ${Math.ceil(uplinkTimer)}s`
        : v.extractionActive
        ? `EVAC ${Math.ceil(v.extractionTimer)}s`
        : v.mode === 'endless_siege'
        ? `WAVE ${v.wave}`
        : v.mode === 'crossfire_sandbox'
        ? 'CROSSFIRE'
        : `DRIVES ${v.bioDrivesCollected}/${v.bioDrivesTotal}`;
    if (shortObj !== this.lastObjTitle) {
      this.lastObjTitle = shortObj;
      this.hudObjTitle.textContent = shortObj;
    }

    const scoreStr = String(v.score);
    if (scoreStr !== this.lastScoreStr) {
      this.lastScoreStr = scoreStr;
      this.hudScore.textContent = scoreStr;
    }

    // Objective progress (0..1); hidden cleanly in pure Crossfire Sandbox
    let objProg: number | null = options?.objectiveProgress ?? null;
    let objStyle: 'drives' | 'evac' | 'uplink' = options?.objectiveProgressStyle ?? 'drives';
    if (objProg === null) {
      if (uplinkActive) {
        objProg = v.uplinkProgress ?? dirExt.uplinkProgress ?? Math.max(0, Math.min(1, 1 - uplinkTimer / uplinkTotal));
        objStyle = 'uplink';
      } else if (v.extractionActive) {
        objProg = Math.max(0, Math.min(1, 1 - v.extractionTimer / extractionTotal));
        objStyle = 'evac';
      } else if (v.mode !== 'crossfire_sandbox' && typeof v.objectiveProgress === 'number') {
        objProg = Math.max(0, Math.min(1, v.objectiveProgress));
        objStyle = v.activeEndingMode === 'scorched_earth' ? 'uplink' : 'drives';
      } else if (
        (v.mode === 'scavenge_extraction' || v.mode === 'story_escape') &&
        v.bioDrivesTotal > 0
      ) {
        objProg = Math.max(0, Math.min(1, v.bioDrivesCollected / v.bioDrivesTotal));
        objStyle = 'drives';
      }
    }

    if (this.hudObjProgressWrap && this.hudObjProgressFill) {
      const showProg = objProg !== null;
      if (showProg !== this.lastObjProgressVisible) {
        this.lastObjProgressVisible = showProg;
        this.hudObjProgressWrap.style.display = showProg ? 'block' : 'none';
      }
      if (showProg && objProg !== null) {
        const pct = Math.round(objProg * 100);
        if (pct !== this.lastObjProgressPct) {
          this.lastObjProgressPct = pct;
          this.hudObjProgressFill.style.width = `${pct}%`;
        }
        const cls = objStyle === 'evac' ? 'obj-progress-fill evac' : objStyle === 'uplink' ? 'obj-progress-fill uplink' : 'obj-progress-fill';
        if (cls !== this.lastObjProgressClass) {
          this.lastObjProgressClass = cls;
          this.hudObjProgressFill.className = cls;
        }
      }
    }

    // Compact LZ Bearing + Distance once 3/3 Bio-Drives are collected or Extraction/Uplink is active
    const lzPos = options?.helipadPos ?? v.helipadPos ?? dirExt.helipadPos;
    const showLzNav = Boolean(
      lzPos &&
        (v.extractionActive ||
          uplinkActive ||
          ((v.mode === 'scavenge_extraction' || v.mode === 'story_escape') &&
            v.bioDrivesTotal > 0 &&
            v.bioDrivesCollected >= v.bioDrivesTotal))
    );
    if (this.hudLzNav && this.hudLzArrow && this.hudLzDist) {
      if (showLzNav !== this.lastLzVisible) {
        this.lastLzVisible = showLzNav;
        this.hudLzNav.style.display = showLzNav ? 'inline-flex' : 'none';
      }
      if (showLzNav && lzPos) {
        const dx = lzPos.x - player.position.x;
        const dz = lzPos.z - player.position.z;
        const dist = Math.round(Math.hypot(dx, dz));
        const distStr = `${dist}m LZ`;
        if (distStr !== this.lastLzDistStr) {
          this.lastLzDistStr = distStr;
          this.hudLzDist.textContent = distStr;
        }
        const fwd = options?.cameraForward ?? player.forward;
        const fwdDot = dx * fwd.x + dz * fwd.z;
        const rightDot = dx * -fwd.z + dz * fwd.x;
        const deg = Math.round((Math.atan2(rightDot, fwdDot) * 180) / Math.PI);
        if (Math.abs(deg - this.lastLzAngleDeg) >= 2) {
          this.lastLzAngleDeg = deg;
          this.hudLzArrow.style.transform = `rotate(${deg}deg)`;
        }
      }
    }

    // 3. Boss Health Bars (hidden when no bosses are active)
    this.updateBossBars(options?.bosses ?? factions.getActiveBosses());

    // 4. Bio-Scanner Stage-2 Flash
    const scanActive = player.bioScannerFlash > 0;
    if (scanActive !== this.lastScannerActive) {
      this.lastScannerActive = scanActive;
      this.hudScannerBanner.classList.toggle('active', scanActive);
    }

    // 5. Dirty-checked max-2-entry killfeed (zero DOM thrash when unchanged!)
    const now = performance.now();
    let kfKey = '';
    const kfLimit = Math.min(2, factions.killFeed.length);
    for (let i = 0; i < kfLimit; i++) {
      const k = factions.killFeed[i];
      if (now - k.time > 4000) continue;
      kfKey += `${k.time}:${k.text}|`;
    }
    if (kfKey !== this.lastKillfeedKey) {
      this.lastKillfeedKey = kfKey;
      let kfHtml = '';
      for (let i = 0; i < kfLimit; i++) {
        const k = factions.killFeed[i];
        if (now - k.time > 4000) continue;
        const cls =
          k.killerFaction === 'PLAYER_IMMUNE'
            ? 'player'
            : k.killerFaction !== k.victimFaction
            ? 'crossfire'
            : '';
        kfHtml += `<div class="killfeed-item ${cls}">${escapeHtml(k.text)}</div>`;
      }
      this.hudKillfeed.innerHTML = kfHtml;
    }

    // 6. Pause Telemetry & Device Controls Legend (dirty-checked; updated when paused or device changes)
    if (this.currentScreen === 'paused') {
      if (zombies.activeCount !== this.lastCntZ) {
        this.lastCntZ = zombies.activeCount;
        this.cntZombies.textContent = String(zombies.activeCount);
      }
      if (humans.activeCount !== this.lastCntH) {
        this.lastCntH = humans.activeCount;
        this.cntHumans.textContent = String(humans.activeCount);
      }
      if (factions.crossfireKills !== this.lastCnt3w) {
        this.lastCnt3w = factions.crossfireKills;
        this.cntCrossfire.textContent = String(factions.crossfireKills);
      }
      if (stats.fps !== this.lastFps) {
        this.lastFps = stats.fps;
        this.statFps.textContent = String(stats.fps);
      }
      if (stats.drawCalls !== this.lastDc) {
        this.lastDc = stats.drawCalls;
        this.statDc.textContent = String(stats.drawCalls);
        this.statDc.className = stats.drawCalls <= 100 ? 'ok' : 'warn';
      }
      const backendStr = stats.backend.startsWith('WebGPU') ? 'WebGPU' : 'WebGL2';
      if (backendStr !== this.lastBackendStr) {
        this.lastBackendStr = backendStr;
        this.statBackend.textContent = backendStr;
      }
      const presetStr = `${stats.presetId.toUpperCase()} ${stats.effectiveDpr}×`;
      if (presetStr !== this.lastPresetStr) {
        this.lastPresetStr = presetStr;
        this.statPreset.textContent = presetStr;
      }
      const devTag = input.activeDevice.toUpperCase();
      if (devTag !== this.lastDeviceTag) {
        this.lastDeviceTag = devTag;
        this.pauseDeviceTag.textContent = devTag;
      }
    }

    if (input.activeDevice !== this.lastControlsDevice) {
      this.lastControlsDevice = input.activeDevice;
      const p = input.getPromptLabels();
      this.hudControlsBar.innerHTML =
        `<span><kbd>${p.fire}</kbd> Fire</span>` +
        `<span><kbd>${p.ads}</kbd> Scope</span>` +
        `<span><kbd>${p.reload}</kbd> Reload</span>` +
        `<span><kbd>${p.melee}</kbd> Melee</span>` +
        `<span><kbd>${p.flare}</kbd> Flare</span>` +
        `<span><kbd>${p.perk}</kbd> Perk</span>` +
        `<span><kbd>${p.heal}</kbd> Heal</span>` +
        `<span><kbd>${p.light}</kbd> Light</span>` +
        `<span><kbd>${p.cam}</kbd> TPP/FPP</span>` +
        `<span><kbd>${p.pause}</kbd> Pause</span>`;
    }

    // 7. Callsign & Camera Mode Badges (dirty-checked)
    if (player.profile.callsign !== this.lastCallsign) {
      this.lastCallsign = player.profile.callsign;
      this.hudCallsign.textContent = player.profile.callsign;
    }
    const camTag = CAM_SHORT[cameraMode];
    if (camTag !== this.lastCamShort) {
      this.lastCamShort = camTag;
      this.hudCamBadge.textContent = camTag;
      if (this.tcCamLabel) this.tcCamLabel.textContent = camTag;
      this.btnCamTps?.classList.toggle('active', cameraMode === 'tps');
      this.btnCamFps?.classList.toggle('active', cameraMode === 'fps');
      this.btnCamElevated?.classList.toggle('active', cameraMode === 'elevated');
      this.btnCamOrtho?.classList.toggle('active', cameraMode === 'ortho');
    }

    // 8. Vitals: HP, Armor, Antigen, Stamina & Active Buff Badges
    const hpPct = Math.round(Math.max(0, Math.min(100, (player.hp / Math.max(1, player.maxHp)) * 100)));
    if (hpPct !== this.lastHpPct) {
      this.lastHpPct = hpPct;
      this.barHp.style.width = `${hpPct}%`;
      this.barHp.classList.toggle('low', hpPct < 32);
    }
    const hpNumStr = String(Math.ceil(player.hp));
    if (hpNumStr !== this.lastHpNumStr) {
      this.lastHpNumStr = hpNumStr;
      this.numHp.textContent = hpNumStr;
    }

    const armPct =
      player.maxArmor > 0 ? Math.round(Math.max(0, Math.min(100, (player.armor / player.maxArmor) * 100))) : 0;
    if (armPct !== this.lastArmorPct) {
      this.lastArmorPct = armPct;
      this.barArmor.style.width = `${armPct}%`;
    }
    const armNumStr = String(Math.ceil(player.armor));
    if (armNumStr !== this.lastArmorNumStr) {
      this.lastArmorNumStr = armNumStr;
      this.numArmor.textContent = armNumStr;
    }

    const antVis = Boolean(director.modules.mod_symbiosis_surge);
    if (antVis !== this.lastAntigenVisible) {
      this.lastAntigenVisible = antVis;
      this.rowAntigen.style.display = antVis ? 'block' : 'none';
    }
    const antPct = Math.round(Math.max(0, Math.min(100, player.antigenMeter)));
    if (antPct !== this.lastAntigenPct) {
      this.lastAntigenPct = antPct;
      this.barAntigen.style.width = `${antPct}%`;
      this.barAntigen.classList.toggle('surge', antPct >= 60);
    }
    const antNumStr = `${antPct}%`;
    if (antNumStr !== this.lastAntigenNumStr) {
      this.lastAntigenNumStr = antNumStr;
      this.numAntigen.textContent = antNumStr;
    }

    if (this.barStamina) {
      const stamPct = Math.round(Math.max(0, Math.min(100, (player.stamina / Math.max(1, player.maxStamina)) * 100)));
      if (stamPct !== this.lastStaminaPct) {
        this.lastStaminaPct = stamPct;
        this.barStamina.style.width = `${stamPct}%`;
        this.barStamina.classList.toggle('low', stamPct < 20);
      }
    }

    // Active Perk / Symbiosis Buff Pills (bitmask dirty-checked!)
    if (this.hudBuffs) {
      const surgeOn = antVis && player.antigenMeter >= 60;
      const breathOn = player.steadyBreathTimer > 0;
      const biochemOn = player.biochemSurgeTimer > 0;
      const pulseOn = player.tacticalPulseTimer > 0;
      const nvgOn = Boolean(player.nvgActive || pExt.elenaNvgActive);
      const mask =
        (surgeOn ? 1 : 0) |
        (breathOn ? 2 : 0) |
        (biochemOn ? 4 : 0) |
        (pulseOn ? 8 : 0) |
        (nvgOn ? 16 : 0);
      if (mask !== this.lastBuffMask) {
        this.lastBuffMask = mask;
        let html = '';
        if (surgeOn) html += '<span class="buff-pill buff-surge">SYMBIOSIS SURGE</span>';
        if (breathOn) html += '<span class="buff-pill buff-breath">STEADY BREATH</span>';
        if (biochemOn) html += '<span class="buff-pill buff-biochem">BIO-CHEM SURGE</span>';
        if (pulseOn) html += '<span class="buff-pill buff-pulse">TACTICAL PULSE</span>';
        if (nvgOn) html += '<span class="buff-pill buff-nvg">NVG VISOR</span>';
        this.hudBuffs.innerHTML = html;
      }
    }

    // 9. Weapon Tray & Equipment Counters (dirty-checked + low-ammo pulse)
    const wState = player.currentWeaponState;
    const wSpec = player.currentWeaponSpec;
    if (wSpec.shortName !== this.lastWeaponName) {
      this.lastWeaponName = wSpec.shortName;
      this.hudWeaponName.textContent = wSpec.shortName;
    }
    const magStr = String(wState.mag);
    if (magStr !== this.lastMagStr) {
      this.lastMagStr = magStr;
      this.hudMag.textContent = magStr;
    }
    const isLowAmmo = wState.mag === 0 || (wSpec.magSize > 1 && wState.mag <= Math.max(2, Math.ceil(wSpec.magSize * 0.25)));
    if (isLowAmmo !== this.lastLowAmmo) {
      this.lastLowAmmo = isLowAmmo;
      this.hudMag.classList.toggle('low-ammo', isLowAmmo);
    }
    const reserveStr = String(wState.reserve);
    if (reserveStr !== this.lastReserveStr) {
      this.lastReserveStr = reserveStr;
      this.hudReserve.textContent = reserveStr;
    }
    const reloadStr = player.reloadTimer > 0 ? `RLD ${player.reloadTimer.toFixed(1)}s` : '';
    if (reloadStr !== this.lastReloadStr) {
      this.lastReloadStr = reloadStr;
      this.hudReloadLabel.textContent = reloadStr;
    }
    const flaresStr = String(player.flares);
    if (flaresStr !== this.lastFlaresStr) {
      this.lastFlaresStr = flaresStr;
      this.hudFlares.textContent = flaresStr;
    }
    const medkitsStr = String(player.medkits);
    if (medkitsStr !== this.lastMedkitsStr) {
      this.lastMedkitsStr = medkitsStr;
      this.hudMedkits.textContent = medkitsStr;
    }
    const perkReady = player.perkCooldown <= 0;
    const perkStr = perkReady ? 'RDY' : `${Math.ceil(player.perkCooldown)}s`;
    if (perkStr !== this.lastPerkStr || perkReady !== this.lastPerkReady) {
      this.lastPerkStr = perkStr;
      this.lastPerkReady = perkReady;
      this.hudPerk.textContent = perkStr;
      this.hudPerk.className = perkReady ? 'ready' : '';
    }

    // 10. Fixed Center Competitive Crosshair, Bow Charge Bar & Kill-Confirm / Shield-Ricochet Hitmarker
    const showCenterReticle = cameraMode === 'fps' || cameraMode === 'tps';
    if (showCenterReticle !== this.lastShowReticle) {
      this.lastShowReticle = showCenterReticle;
      this.reticleEl.style.display = showCenterReticle ? 'block' : 'none';
    }
    this.reticleRing.classList.toggle('ads-holo', isAds && cameraMode === 'fps');
    this.reticleRing.classList.toggle('ads-tps', isAds && cameraMode === 'tps');
    this.reticleRing.classList.toggle('target-lock', player.aimingAtEnemy);
    const spreadStr = `${(player.crosshairSpread * 11).toFixed(1)}px`;
    if (spreadStr !== this.lastSpreadStr) {
      this.lastSpreadStr = spreadStr;
      this.reticleRing.style.setProperty('--spread', spreadStr);
    }

    const hitOp = player.hitMarkerTimer > 0 ? '1' : '0';
    if (hitOp !== this.lastHitOpacity) {
      this.lastHitOpacity = hitOp;
      this.hitmarker.style.opacity = hitOp;
    }
    const hitKind: HitMarkerKind =
      options?.hitKind ?? pExt.lastHitKind ?? (player.hitMarkerHeadshot ? 'head' : 'body');
    const hitCls =
      hitKind === 'headkill'
        ? 'headkill'
        : hitKind === 'kill'
        ? 'kill-confirm'
        : hitKind === 'shield'
        ? 'shield-ricochet'
        : hitKind === 'head'
        ? 'headshot'
        : '';
    if (hitCls !== this.lastHitKindClass) {
      this.lastHitKindClass = hitCls;
      this.hitmarker.className = hitCls;
    }

    // Bow Charge Bar (visible only when drawing Leo's Compound Bow > 0.05)
    if (this.bowChargeWrap && this.bowChargeFill) {
      const bowCharge = options?.bowCharge ?? pExt.bowCharge ?? 0;
      const showBow = bowCharge > 0.05;
      if (showBow !== this.lastBowVisible) {
        this.lastBowVisible = showBow;
        this.bowChargeWrap.style.opacity = showBow ? '1' : '0';
      }
      if (showBow) {
        const pct = Math.round(Math.max(0, Math.min(1, bowCharge)) * 100);
        if (pct !== this.lastBowPct) {
          this.lastBowPct = pct;
          this.bowChargeFill.style.width = `${pct}%`;
          this.bowChargeFill.classList.toggle('full', pct >= 95);
        }
      }
    }

    // 11. Damage Vignette & Directional Damage Arc (fades cleanly over 0.65s)
    const vigOp = Math.min(1, player.damageFlash * 0.85).toFixed(2);
    if (vigOp !== this.lastDamageVigOpacity) {
      this.lastDamageVigOpacity = vigOp;
      this.damageVignette.style.opacity = vigOp;
    }
    this.updateDirectionalDamageArc(dt, player, pExt, options);

    // 12. Ending & Game Over Modals (guaranteed Pointer Lock release!)
    this.showEndingModal(v.endingChoicesAvailable);
    if (v.victory || !player.alive) {
      const arenaLabel =
        options?.arenaName ??
        v.arenaName ??
        ARENA_CATALOG.find((a) => a.id === this.selectedArena)?.name ??
        'Sector 7';
      this.showGameOver(
        true,
        v.victory ? 'EXTRACTED' : 'KIA',
        v.victory ? v.victoryTitle : 'TERMINATED',
        v.victory ? v.victorySummary : `${player.profile.callsign} down in ${arenaLabel}.`,
        `SCORE ${v.score} · KILLS ${factions.playerKills} · 3-WAY ${factions.crossfireKills}`
      );
    } else {
      this.showGameOver(false);
    }
  }

  private updateBossBars(bosses: CombatActor[]): void {
    if (!this.bossBarsWrap || this.bossSlots.length === 0) return;

    const count = Math.min(this.bossSlots.length, bosses.length);
    const hasAny = count > 0;
    if (hasAny !== this.lastBossContainerVisible) {
      this.lastBossContainerVisible = hasAny;
      this.bossBarsWrap.style.display = hasAny ? 'flex' : 'none';
    }
    if (!hasAny) return;

    for (let i = 0; i < this.bossSlots.length; i++) {
      const slot = this.bossSlots[i];
      if (i >= count) {
        if (slot.visible) {
          slot.visible = false;
          slot.card.style.display = 'none';
        }
        continue;
      }

      const b = bosses[i];
      if (!slot.visible) {
        slot.visible = true;
        slot.card.style.display = 'block';
      }

      const isWarden = b.faction === 'PURGE_CORPS';
      if (isWarden !== slot.lastWarden) {
        slot.lastWarden = isWarden;
        slot.card.classList.toggle('warden', isWarden);
        slot.fill.classList.toggle('warden', isWarden);
      }

      const displayName = isWarden
        ? 'COMMANDER VANCE — THE WARDEN'
        : b.name.toUpperCase().includes('SPECIMEN')
        ? 'SPECIMEN-0'
        : b.name.toUpperCase();
      if (displayName !== slot.lastName) {
        slot.lastName = displayName;
        slot.name.textContent = displayName;
      }

      const statusUpper = (b.bossStatusLabel ?? '').toUpperCase();
      const ventsExposed =
        isWarden &&
        (statusUpper.includes('VENT') ||
          statusUpper.includes('OVERHEAT') ||
          (b.weakspotMultiplier !== undefined && b.weakspotMultiplier >= 2.0));
      const isPhase2 = !isWarden && (b.bossPhase === 2 || statusUpper.includes('PHASE'));

      let badgeText = '';
      let badgeCls = 'boss-badge';
      if (ventsExposed) {
        badgeText = 'VENTS EXPOSED';
        badgeCls = 'boss-badge vents';
      } else if (isPhase2) {
        badgeText = 'PHASE II — APEX';
        badgeCls = 'boss-badge phase2';
      } else if (statusUpper.length > 0) {
        badgeText = statusUpper;
        badgeCls = 'boss-badge status';
      }

      if (badgeText !== slot.lastBadge || badgeCls !== slot.lastBadgeClass) {
        slot.lastBadge = badgeText;
        slot.lastBadgeClass = badgeCls;
        slot.badge.textContent = badgeText;
        slot.badge.className = badgeCls;
        slot.badge.style.display = badgeText ? 'inline-block' : 'none';
      }

      const pct = Math.round(Math.max(0, Math.min(100, (b.hp / Math.max(1, b.maxHp)) * 100)));
      if (pct !== slot.lastPct) {
        slot.lastPct = pct;
        slot.fill.style.width = `${pct}%`;
      }
      const hpTxt = `${pct}%`;
      if (hpTxt !== slot.lastHpTxt) {
        slot.lastHpTxt = hpTxt;
        slot.hpTxt.textContent = hpTxt;
      }
    }
  }

  private updateDirectionalDamageArc(
    dt: number,
    player: PlayerController,
    pExt: ExtendedPlayerHUDFields,
    options?: CombatHUDUpdateOptions
  ): void {
    if (!this.damageIndicator || !this.damageArcSvg) return;

    // Auto-sync from PlayerController Sprint 2 damage fields or explicit options
    if (options?.damageWorldPos && options.damageAgeSec !== undefined) {
      this.damageArcWorldX = options.damageWorldPos.x;
      this.damageArcWorldZ = options.damageWorldPos.z;
      this.hasDamageArcPos = true;
      this.damageArcTimer = Math.max(0, this.damageArcDuration - options.damageAgeSec);
    } else if (pExt.lastDamageWorldPos && typeof pExt.lastDamageTime === 'number') {
      if (pExt.lastDamageTime !== this.lastSeenPlayerDamageTime && pExt.hasRecentDamage !== false) {
        this.lastSeenPlayerDamageTime = pExt.lastDamageTime;
        this.damageArcWorldX = pExt.lastDamageWorldPos.x;
        this.damageArcWorldZ = pExt.lastDamageWorldPos.z;
        this.hasDamageArcPos = true;
        this.damageArcTimer = this.damageArcDuration;
      }
    }

    if (this.damageArcTimer > 0 && this.hasDamageArcPos) {
      this.damageArcTimer = Math.max(0, this.damageArcTimer - dt);
      const op = (this.damageArcTimer / this.damageArcDuration).toFixed(2);
      if (op !== this.lastDamageArcOpacity) {
        this.lastDamageArcOpacity = op;
        this.damageIndicator.style.opacity = op;
      }

      const dx = this.damageArcWorldX - player.position.x;
      const dz = this.damageArcWorldZ - player.position.z;
      if (dx * dx + dz * dz > 0.0004) {
        const fwd = options?.cameraForward ?? player.forward;
        const fwdDot = dx * fwd.x + dz * fwd.z;
        const rightDot = dx * -fwd.z + dz * fwd.x;
        const deg = Math.round((Math.atan2(rightDot, fwdDot) * 180) / Math.PI);
        if (deg !== this.lastDamageArcRot) {
          this.lastDamageArcRot = deg;
          this.damageArcSvg.style.transform = `rotate(${deg}deg)`;
        }
      }
    } else if (this.lastDamageArcOpacity !== '0') {
      this.lastDamageArcOpacity = '0';
      this.damageIndicator.style.opacity = '0';
    }
  }
}
