import * as THREE from 'three';
import storyData from '../data/storyModules.json';
import {
  countActiveGearBuffs,
  GEAR_BUFFS,
  loadGearBuffs,
  saveGearBuffs,
  type GearBuffId,
  type GearBuffSelection
} from '../config/buffs';
import { isSurvivorUnlocked, SURVIVORS, type SurvivorId } from '../config/characters';
import {
  detectMobileDevice,
  getDefaultThermalPresetId,
  getThermalPreset,
  normalizeFpsCap,
  THERMAL_PRESET_ORDER,
  type FpsCapOption,
  type ThermalPreset,
  type ThermalPresetId
} from '../config/thermalPresets';
import { WEAPONS } from '../config/weapons';
import type { RendererStats } from '../engine/RendererManager';
import {
  ARENA_CATALOG,
  GAME_MODE_IDENTITIES,
  type ActiveGameModeId,
  type ArenaId
} from '../world/ArenaTypes';
import type { CameraModeId } from '../gameplay/CameraController';
import type { AIDirector, GameModeId, StoryModuleKey } from '../gameplay/AIDirector';
import type { CombatActor, FactionMatrix } from '../gameplay/FactionMatrix';
import type { HumanSquadManager } from '../gameplay/HumanSquadAI';
import type { PlayerController } from '../gameplay/PlayerController';
import type { ZombieManager } from '../gameplay/ZombieAI';
import type { InputDeviceKind, UnifiedInput, UnifiedInputState } from '../input/UnifiedInput';
import type { TouchVisibilityMode } from '../input/TouchControls';
import { CustomHudEditor } from './CustomHudEditor';

export type AimAssistLevel = 'off' | 'standard' | 'strong';

export interface GameModeMeta {
  id: ActiveGameModeId;
  title: string;
  shortTitle: string;
  badge: string;
  badgeKind: 'openworld' | 'story' | 'roam' | 'waves' | 'blackout' | 'extract';
  tagline: string;
  desc: string;
  accentColor: string;
  signatureArena?: ArenaId;
}

const GAME_MODE_ORDER: readonly ActiveGameModeId[] = [
  'open_world',
  'story_campaign',
  'endless_siege',
  'crossfire_sandbox',
  'blackout_containment',
  'scavenge_extraction'
] as const;

const GAME_MODE_BADGE_KIND: Record<ActiveGameModeId, GameModeMeta['badgeKind']> = {
  open_world: 'openworld',
  story_campaign: 'story',
  endless_siege: 'waves',
  crossfire_sandbox: 'roam',
  blackout_containment: 'blackout',
  scavenge_extraction: 'extract'
};

export const GAME_MODES: GameModeMeta[] = GAME_MODE_ORDER.map((id) => {
  const meta = GAME_MODE_IDENTITIES[id];
  return {
    id: meta.id,
    title: meta.title,
    shortTitle: meta.shortTitle,
    badge: meta.badge,
    badgeKind: GAME_MODE_BADGE_KIND[id],
    tagline: meta.tagline,
    desc: meta.description,
    accentColor: meta.accentColor,
    signatureArena: meta.recommendedArena
  };
});

export type HitMarkerKind = 'none' | 'body' | 'head' | 'kill' | 'headkill' | 'shield';

export type DamageMarkerKind = 'bullet' | 'acid' | 'blast';

export interface DamageRadarMarker {
  active: boolean;
  worldX: number;
  worldZ: number;
  age: number;
  duration: number;
  kind: DamageMarkerKind;
}

export type WaypointKind = 'terminal' | 'drive' | 'gate' | 'lz' | 'boss' | 'waypoint';

export interface WorldWaypointData {
  screenX: number;
  screenY: number;
  inFront: boolean;
  distanceM: number;
  label: string;
  kind: WaypointKind;
  color?: string;
}

export interface CommsLogEntry {
  sender: string;
  text: string;
  timeMs: number;
}

export interface CinematicOverlayState {
  active: boolean;
  kind?: 'chapter_intro' | 'gate_transit' | 'ending_flyout' | 'heli_transit';
  eyebrow: string;
  title: string;
  subtitle?: string;
  dialogueSpeaker?: string;
  dialogueLine?: string;
  progress?: number;
  fadeAlpha?: number;
  skippable?: boolean;
  timeScale?: number;
  musicIntensity?: number;
  flashAlpha?: number;
  flashColor?: string;
  desaturate?: number;
  titleAlpha?: number;
  shotLabel?: string;
}

export interface InteractPromptState {
  label: string;
  kind: 'terminal' | 'gate';
}

export interface CombatHUDUpdateOptions {
  bosses?: CombatActor[];
  helipadPos?: { x: number; z: number };
  cameraForward?: { x: number; z: number };
  /** Nearest live enemy Frag grenade world position for the 3D directional danger indicator (<= 12m). */
  enemyGrenadePos?: THREE.Vector3 | null;
  /** Active Three.js render camera for exact 3D-to-screen projection of incoming grenades. */
  camera?: THREE.Camera;
  bowCharge?: number;
  hitKind?: HitMarkerKind;
  damageWorldPos?: { x: number; z: number } | null;
  damageAgeSec?: number;
  /** Subtle peripheral lens darkening (0..1) for magnified ADS optics (M4A1 / Compound Bow). */
  scopeIntensity?: number;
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
  // Optional callbacks (100% backward compatible):
  onSelectArena?: (arenaId: ArenaId) => void;
  onGearBuffsChange?: (next: GearBuffSelection, inMatch: boolean) => void;
  onSensitivityChange?: (mult: number) => void;
  onAdsSensitivityChange?: (mult: number) => void;
  onOneTapAdsChange?: (enabled: boolean) => void;
  onAimAssistChange?: (level: AimAssistLevel) => void;
  onMasterVolumeChange?: (vol: number) => void;
  onToggleRadioSubtitles?: (enabled: boolean) => void;
  onToggleVoice?: (enabled: boolean) => void;
  onModalOpen?: () => void;
  onSwapWeapon?: () => void;
  onSkipCinematic?: () => void;
  onInteractClick?: () => void;
  onOpenHudEditor?: (open: boolean) => void;
  onSetFpsCap?: (fps: FpsCapOption) => void;
}

type DeployNavSection = 'survivor' | 'arena' | 'mode' | 'buffs' | 'modules';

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

interface DamageWedgeSlot {
  el: HTMLElement;
  lastOpacity: string;
  lastDeg: number;
  lastKind: DamageMarkerKind;
}

interface ExtendedPlayerHUDFields {
  lastHitKind?: HitMarkerKind;
  lastDamageWorldPos?: { x: number; z: number };
  lastDamageTime?: number;
  hasRecentDamage?: boolean;
  damageMarkers?: readonly DamageRadarMarker[];
  adsScopeIntensity?: number;
  bowCharge?: number;
  elenaNvgActive?: boolean;
  isLowAmmo?: boolean;
  isProne?: boolean;
  isDodgeRolling?: boolean;
  isInCover?: boolean;
  isCrouching?: boolean;
  catalystTriageTimer?: number;
  isHolstered?: boolean;
  holsterBlend?: number;
  fragCount?: number;
  maxFragCount?: number;
  smokeCount?: number;
  maxSmokeCount?: number;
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
  poisDiscovered?: number;
  poisTotal?: number;
  contractsDone?: number;
  contractsTotal?: number;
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
  fps: 'FPP'
};

const ARENA_SHORT_TITLES: Record<
  ArenaId,
  { title: string; sub: string; fullLabel: string; plainTip: string }
> = {
  new_meridian: {
    title: 'NEW MERIDIAN',
    sub: 'OPEN WORLD · 760m × 600m',
    fullLabel: 'NEW MERIDIAN · OPEN WORLD',
    plainTip: 'New Meridian · 760m × 600m 6-biome theater (FOB Vanguard, Timber Camp, River Valley, Ward 5, Sector 7, Sektor-9) with UH-60 Transit'
  },
  ward5: {
    title: 'WARD 5',
    sub: 'HOSPITAL',
    fullLabel: 'WARD 5 · HOSPITAL',
    plainTip: 'Ward 5 · Hospital — Close-quarters corridors & 3 power breakers (110m × 90m)'
  },
  sector7: {
    title: 'SECTOR 7',
    sub: 'RAIL YARD',
    fullLabel: 'SECTOR 7 · RAIL YARD',
    plainTip: 'Sector 7 · Rail Yard — Open streets, sniper watchtowers & 3-way war (160m × 120m)'
  },
  sektor9: {
    title: 'SEKTOR-9',
    sub: 'FACTORY',
    fullLabel: 'SEKTOR-9 · FACTORY',
    plainTip: 'Sektor-9 · Factory — Elevated catwalks & extraction helipad (140m × 110m)'
  }
};

const STORY_CAMPAIGN_PROGRESSION_NOTE =
  'Starts at Level 1 (Ward 5) → Level 2 (Sector 7) → Level 3 (Sektor\u20119)';

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

export class GameHUD {
  public readonly hudEditor: CustomHudEditor;

  // Cached screen & modal containers (zero getElementById during rAF!)
  private readonly startGate: HTMLElement;
  private readonly startBackdropEl: HTMLElement | null;
  private readonly startBackdropImgs: HTMLImageElement[] = [];
  private readonly startBadge: HTMLElement | null;
  private readonly startGamepadPill: HTMLElement | null;
  private startGateParallaxMove: ((e: PointerEvent) => void) | null = null;
  private startGateParallaxLeave: (() => void) | null = null;
  private pauseParallaxMove: ((e: PointerEvent) => void) | null = null;
  private pauseParallaxLeave: (() => void) | null = null;
  private readonly deployMenu: HTMLElement;
  private readonly hudEl: HTMLElement;
  private readonly pauseModal: HTMLElement;
  private readonly endingModal: HTMLElement;
  private readonly gameoverModal: HTMLElement;
  private readonly nvgOverlay: HTMLElement;
  private readonly damageVignette: HTMLElement;
  private readonly scopeVignette: HTMLElement | null;

  // Cached cinematic overlay refs
  private readonly viewportEl: HTMLElement | null;
  private readonly cinematicFlashEl: HTMLElement | null;
  private readonly cinematicFadeEl: HTMLElement | null;
  private readonly cineOpeningVideoEl: HTMLVideoElement | null;
  private readonly cinematicOverlayEl: HTMLElement | null;
  private readonly cineBarTagEl: HTMLElement | null;
  private readonly cineTitleStackEl: HTMLElement | null;
  private readonly cineEyebrowEl: HTMLElement | null;
  private readonly cineTitleEl: HTMLElement | null;
  private readonly cineSubtitleEl: HTMLElement | null;
  private readonly cineDialogueBoxEl: HTMLElement | null;
  private readonly cineSpeakerEl: HTMLElement | null;
  private readonly cineLineEl: HTMLElement | null;
  private readonly cineProgressFillEl: HTMLElement | null;
  private readonly btnCineSkip: HTMLElement | null;

  // Cached district zone banner, Halo milestone banner, 3D floating waypoint & contextual interact prompt
  private readonly zoneBannerEl: HTMLElement | null;
  private readonly zoneBannerAccentEl: HTMLElement | null;
  private readonly zoneBannerNameEl: HTMLElement | null;
  private readonly zoneBannerSubEl: HTMLElement | null;
  private readonly milestoneBannerEl: HTMLElement | null;
  private readonly milestoneEyebrowEl: HTMLElement | null;
  private readonly milestoneTitleEl: HTMLElement | null;
  private readonly worldWaypointEl: HTMLElement | null;
  private readonly wpArrowEl: HTMLElement | null;
  private readonly wpDistEl: HTMLElement | null;
  private readonly wpLabelEl: HTMLElement | null;
  private readonly interactPromptEl: HTMLElement | null;
  private readonly interactKeyEl: HTMLElement | null;
  private readonly interactLabelEl: HTMLElement | null;

  // Cached deploy menu refs
  private readonly survivorListEl: HTMLElement;
  private readonly dossierEl: HTMLElement;
  private readonly arenaListEl: HTMLElement | null;
  private readonly arenaTooltipEl: HTMLElement | null;
  private readonly modeListEl: HTMLElement;
  private readonly modeTooltipEl: HTMLElement | null;
  private readonly deployBuffsGridEl: HTMLElement | null;
  private readonly deployBuffsCountEl: HTMLElement | null;
  private readonly pauseBuffsGridEl: HTMLElement | null;
  private readonly pauseBuffsCountEl: HTMLElement | null;
  private readonly btnStoryOptionsToggle: HTMLButtonElement | null;
  private readonly storyOptionsLabelEl: HTMLElement | null;
  private readonly storyOptionsPanelEl: HTMLElement | null;
  private readonly moduleTogglesEl: HTMLElement;
  private readonly moduleTooltipEl: HTMLElement | null;
  private readonly navSecSurvivor: HTMLElement | null;
  private readonly navSecArena: HTMLElement | null;
  private readonly navSecMode: HTMLElement | null;
  private readonly navSecBuffs: HTMLElement | null;
  private readonly navSecModules: HTMLElement | null;

  // Cached menu & pause controls
  private readonly btnLightingToggle: HTMLElement | null;
  private readonly btnPauseLighting: HTMLElement | null;
  private readonly btnThermalQuick: HTMLElement | null;
  private readonly btnQualityCards: Record<ThermalPresetId, HTMLElement | null>;
  private readonly uhdGraphicsSub: HTMLElement | null;
  private readonly btnFps45: HTMLElement | null;
  private readonly btnFps60: HTMLElement | null;
  private readonly btnFps120: HTMLElement | null;
  private readonly btnFpsMax: HTMLElement | null;
  private readonly btnTouchAuto: HTMLElement | null;
  private readonly btnTouchOn: HTMLElement | null;
  private readonly btnTouchOff: HTMLElement | null;
  private readonly btnRadioSubtitles: HTMLElement | null;
  private readonly btnVoiceToggle: HTMLElement | null;
  private readonly btnOneTapAds: HTMLElement | null;
  private readonly btnAaOff: HTMLElement | null;
  private readonly btnAaStd: HTMLElement | null;
  private readonly btnAaHigh: HTMLElement | null;
  private readonly btnCamTps: HTMLElement | null;
  private readonly btnCamFps: HTMLElement | null;
  private readonly tcCamLabel: HTMLElement | null;
  private readonly tcQualityBtn: HTMLElement | null;
  private readonly tcQualityLabel: HTMLElement | null;

  // Cached pause telemetry, sliders & comms log
  private readonly cntZombies: HTMLElement;
  private readonly cntHumans: HTMLElement;
  private readonly cntCrossfire: HTMLElement;
  private readonly statFps: HTMLElement;
  private readonly statDc: HTMLElement;
  private readonly statDcBudget: HTMLElement | null;
  private readonly statBackend: HTMLElement;
  private readonly statPreset: HTMLElement;
  private readonly pauseDeviceTag: HTMLElement;
  private readonly hudControlsBar: HTMLElement;
  private readonly pauseCommsLog: HTMLElement | null;
  private readonly sliderSensitivity: HTMLInputElement | null;
  private readonly valSensitivity: HTMLElement | null;
  private readonly sliderAdsSensitivity: HTMLInputElement | null;
  private readonly valAdsSensitivity: HTMLElement | null;
  private readonly sliderVolume: HTMLInputElement | null;
  private readonly valVolume: HTMLElement | null;

  // Cached combat HUD refs
  private readonly hudObjTitle: HTMLElement;
  private readonly hudObjSubpill: HTMLElement | null;
  private readonly hudScore: HTMLElement;
  private readonly hudLzNav: HTMLElement | null;
  private readonly hudLzArrow: HTMLElement | null;
  private readonly hudLzDist: HTMLElement | null;
  private readonly hudObjProgressWrap: HTMLElement | null;
  private readonly hudObjProgressFill: HTMLElement | null;
  private readonly hudMedalPop: HTMLElement | null;
  private readonly hudMedalLabel: HTMLElement | null;
  private readonly hudMedalCombo: HTMLElement | null;
  private readonly hudKillfeed: HTMLElement;
  private readonly hudScannerBanner: HTMLElement;
  private readonly hudCallsign: HTMLElement;
  private readonly hudCamBadge: HTMLElement;
  private readonly hudStanceBadge: HTMLElement | null;
  private readonly barHp: HTMLElement;
  private readonly numHp: HTMLElement;
  private readonly barArmor: HTMLElement;
  private readonly numArmor: HTMLElement;
  private readonly rowAntigen: HTMLElement;
  private readonly barAntigen: HTMLElement;
  private readonly numAntigen: HTMLElement;
  private readonly barStamina: HTMLElement | null;
  private readonly hudBuffs: HTMLElement | null;
  private readonly lowAmmoPillEl: HTMLElement | null;
  private readonly pickupToastEl: HTMLElement | null;
  private readonly hudWeaponTrayEl: HTMLElement | null;
  private readonly hudWeaponName: HTMLElement;
  private readonly hudMag: HTMLElement;
  private readonly hudReserve: HTMLElement;
  private readonly hudReloadLabel: HTMLElement;
  private readonly hudFlares: HTMLElement;
  private readonly hudMedkits: HTMLElement;
  private readonly hudPerk: HTMLElement;
  private readonly btnDeploy: HTMLButtonElement | null;

  // Cached 2027 Tactical Holster Badge, Bottom-Right Ordnance Slots & Incoming Grenade Danger Indicator
  private readonly hudHolsterBadge: HTMLElement | null;
  private readonly hudHolsterKey: HTMLElement | null;
  private readonly hudFragSlot: HTMLElement | null;
  private readonly hudFragCount: HTMLElement | null;
  private readonly hudFragKey: HTMLElement | null;
  private readonly hudSmokeSlot: HTMLElement | null;
  private readonly hudSmokeCount: HTMLElement | null;
  private readonly hudSmokeKey: HTMLElement | null;
  private readonly grenadeDangerEl: HTMLElement | null;
  private readonly grenadeDangerArrowEl: HTMLElement | null;
  private readonly grenadeDangerTextEl: HTMLElement | null;

  // Cached center HUD & Halo 360° damage radar wedges
  private readonly reticleEl: HTMLElement;
  private readonly reticleRing: HTMLElement;
  private readonly hitmarker: HTMLElement;
  private readonly bowChargeWrap: HTMLElement | null;
  private readonly bowChargeFill: HTMLElement | null;
  private readonly damageWedges: DamageWedgeSlot[] = [];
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

  // Dynamic state (NEW MERIDIAN OPEN WORLD is the default flagship experience on boot!)
  private currentScreen: 'start' | 'deploy' | 'playing' | 'paused' = 'start';
  private currentCameraMode: CameraModeId = 'tps';
  private selectedSurvivor: SurvivorId = 'marcus';
  private selectedArena: ArenaId = 'new_meridian';
  private selectedMode: GameModeId = 'open_world';
  private gearBuffs: GearBuffSelection = loadGearBuffs();
  private nightLighting = false;
  private readonly isMobileHud = detectMobileDevice();
  private currentPreset: ThermalPresetId = getDefaultThermalPresetId();
  private currentPresetMeta: ThermalPreset = getThermalPreset(getDefaultThermalPresetId(), detectMobileDevice());
  private currentFpsCap: FpsCapOption = 60;
  private storyOptionsExpanded = false;
  private radioSubtitlesEnabled = false;
  private voiceEnabled = true;
  private oneTapAdsEnabled = true;
  private aimAssistLevel: AimAssistLevel = 'standard';
  private radioTimer = 0;
  private pickupToastTimer = 0;
  private activeToastKind: 'ammo' | 'medkit' | 'supply' | 'warn' | 'tactical' = 'tactical';
  private pendingToastText = '';
  private pendingToastKind: 'ammo' | 'medkit' | 'supply' | 'warn' | 'tactical' = 'tactical';
  private pendingToastDur = 2.2;
  private zoneBannerTimer = 0;
  private zoneBannerGen = 0;
  private zoneBannerFallbackTimeout: number | null = null;
  private milestoneBannerTimer = 0;
  private milestoneBannerGen = 0;
  private milestoneBannerFallbackTimeout: number | null = null;
  private hudBuffsTimer = 0;
  private commsArchive: CommsLogEntry[] = [];
  private commsLogDirty = false;
  private lastInputRef: UnifiedInput | null = null;
  private lastInteractTouchMs = 0;
  private lastInteractFireMs = -9999;
  private lastQualityTapMs = -9999;

  // Opening 1080p pre-rendered video & cinematic dirty caches
  private openingVideoActive = false;
  private openingVideoCompleteCb: ((didPlayVideo: boolean) => void) | null = null;
  private openingVideoFallbackTimeout: number | null = null;
  private cinematicActive = false;
  private cinematicSkippable = true;
  private lastCineFadeAlpha = '';
  private lastCineFlashAlpha = '';
  private lastCineFlashColor = '';
  private lastCineDesaturate = '';
  private lastCineTitleAlpha = '';
  private lastCineShotLabel = '';
  private lastCineEyebrow = '';
  private lastCineTitle = '';
  private lastCineSubtitle = '';
  private lastCineSpeaker = '';
  private lastCineLine = '';
  private lastCineProgressPct = -1;
  private lastCineSkipVis: boolean | null = null;

  // Contextual interact prompt dirty cache
  private lastInteractVisible = false;
  private lastInteractLabel = '';
  private lastInteractKind: 'terminal' | 'gate' | '' = '';

  // Halo 3D floating world waypoint dirty caches (zero per-frame heap allocations!)
  private lastWpVisible = false;
  private lastWpX = -9999;
  private lastWpY = -9999;
  private lastWpOffscreen = false;
  private lastWpArrowDeg = 9999;
  private lastWpDistStr = '';
  private lastWpLabel = '';
  private lastWpKind: WaypointKind | '' = '';
  private lastWpColor = '';

  // Incoming Enemy Frag Grenade 3D danger indicator scratch vectors & dirty caches (zero allocations!)
  private readonly _grenadeProj = new THREE.Vector3();
  private readonly _grenadeCam = new THREE.Vector3();
  private lastGrenadeVisible = false;
  private lastGrenadeX = -9999;
  private lastGrenadeY = -9999;
  private lastGrenadeArrowDeg = 9999;
  private lastGrenadeDistTenths = -1;
  private lastGrenadeCritical = false;
  private lastGrenadeOnScreen = false;

  // Holster, Ordnance & Dynamic Input Glyph dirty caches
  private lastHolstered: boolean | null = null;
  private lastFragCount = -1;
  private lastSmokeCount = -1;
  private lastGlyphDevice: InputDeviceKind | '' = '';

  // Deploy menu gamepad navigation state
  private navSection: DeployNavSection = 'survivor';
  private navBuffIndex = 0;
  private navModuleIndex = 0;
  private readonly moduleKeys: StoryModuleKey[];
  private moduleRows: HTMLLabelElement[] = [];
  private deployBuffButtons: HTMLButtonElement[] = [];
  private pauseBuffButtons: HTMLButtonElement[] = [];

  // Pre-allocated fallback ring buffer for damage radar (used only if player.damageMarkers isn't populated yet)
  private readonly _fallbackDamageMarkers: DamageRadarMarker[] = [
    { active: false, worldX: 0, worldZ: 0, age: 0, duration: 1.35, kind: 'bullet' },
    { active: false, worldX: 0, worldZ: 0, age: 0, duration: 1.35, kind: 'bullet' },
    { active: false, worldX: 0, worldZ: 0, age: 0, duration: 1.35, kind: 'bullet' },
    { active: false, worldX: 0, worldZ: 0, age: 0, duration: 1.35, kind: 'bullet' }
  ];
  private fallbackDamageWriteIdx = 0;
  private lastSeenPlayerDamageTime = -1;

  // Modal transition state (ensures pointer lock always exits on modal open)
  private endingModalOpen = false;
  private gameoverModalOpen = false;

  // Dirty-check caches to eliminate per-frame DOM mutations
  private lastGamepadBannerText = '';
  private lastObjTitle = '';
  private lastObjSubpillText = '';
  private lastObjSubpillKind: '' | 'mutator' | 'flashpoint' = '';
  private lastScoreStr = '';
  private lastObjProgressPct = -1;
  private lastObjProgressVisible = false;
  private lastObjProgressClass = '';
  private lastMedalVisible = false;
  private lastMedalText = '';
  private lastMedalColor = '';
  private lastMedalCombo = 0;
  private lastLzVisible = false;
  private lastLzDistStr = '';
  private lastLzAngleDeg = 9999;
  private lastKillfeedKey = '';
  private lastControlsDevice = '';
  private lastCallsign = '';
  private lastCamShort = '';
  private lastStanceLabel = '';
  private lastStanceClass = '';
  private lastHpPct = -1;
  private lastHpNumStr = '';
  private lastArmorPct = -1;
  private lastArmorNumStr = '';
  private lastArmorRegenActive = false;
  private lastAntigenVisible: boolean | null = null;
  private lastAntigenPct = -1;
  private lastAntigenNumStr = '';
  private lastStaminaPct = -1;
  private lastBuffMask = -1;
  private lastPowerUpLabel = '';
  private lastPowerUpSecInt = -1;
  private lastRadioFaction = '';
  private lastWeaponName = '';
  private lastMagStr = '';
  private lastLowAmmo = false;
  private lastPlayerLowAmmo = false;
  private lastTrackedProfileId = '';
  private lastTrackedWeaponId = '';
  private lastTrackedAmmoTotal = -1;
  private lastReserveStr = '';
  private lastReloadStr = '';
  private lastFlaresStr = '';
  private lastMedkitsStr = '';
  private lastPerkStr = '';
  private lastPerkReady: boolean | null = null;
  private lastSpreadTenths = -1;
  private lastHitOpacity = '';
  private lastHitKindClass = '';
  private lastBowVisible = false;
  private lastBowPct = -1;
  private lastDamageVigOpacity = '';
  private lastScopeVigOpacity = '0.00';
  private lastBossContainerVisible = false;
  private lastBossCount = 0;
  private lastScannerActive = false;
  private lastShowReticle: boolean | null = null;
  private lastReticleAdsHolo: boolean | null = null;
  private lastReticleAdsTps: boolean | null = null;
  private lastReticleTargetLock: boolean | null = null;

  // Pause telemetry dirty cache
  private lastFpsStr = '';
  private lastDc = -1;
  private lastDcBudget = -1;
  private lastBackendStr = '';
  private lastPresetStr = '';
  private lastDeviceTag = '';
  private lastCntZ = -1;
  private lastCntH = -1;
  private lastCnt3w = -1;

  constructor(private cb: HUDCallbacks) {
    this.startGate = document.getElementById('start-gate')!;
    this.startBackdropEl = document.getElementById('start-backdrop');
    if (this.startBackdropEl) {
      this.startBackdropEl.querySelectorAll<HTMLImageElement>('img.sg-layer').forEach((img) => {
        this.startBackdropImgs.push(img);
      });
    }
    this.startBadge = document.getElementById('start-badge');
    this.startGamepadPill = document.getElementById('start-gamepad-pill');
    this.deployMenu = document.getElementById('deploy-menu')!;
    this.hudEl = document.getElementById('hud')!;
    this.pauseModal = document.getElementById('pause-modal')!;
    this.endingModal = document.getElementById('ending-modal')!;
    this.gameoverModal = document.getElementById('gameover-modal')!;
    this.nvgOverlay = document.getElementById('nvg-overlay')!;
    this.damageVignette = document.getElementById('damage-vignette')!;
    this.scopeVignette = document.getElementById('scope-vignette');

    this.viewportEl = document.getElementById('viewport');
    this.cinematicFadeEl = document.getElementById('cinematic-fade');
    let flashEl = document.getElementById('cinematic-flash');
    if (!flashEl && typeof document !== 'undefined') {
      flashEl = document.createElement('div');
      flashEl.id = 'cinematic-flash';
      flashEl.setAttribute('aria-hidden', 'true');
      if (this.cinematicFadeEl && this.cinematicFadeEl.parentElement) {
        this.cinematicFadeEl.parentElement.insertBefore(flashEl, this.cinematicFadeEl);
      } else {
        document.body.appendChild(flashEl);
      }
    }
    this.cinematicFlashEl = flashEl;
    this.cinematicOverlayEl = document.getElementById('cinematic-overlay');
    this.cineOpeningVideoEl = document.getElementById('cine-opening-video') as HTMLVideoElement | null;
    this.cineBarTagEl = this.cinematicOverlayEl?.querySelector<HTMLElement>('.cine-bar-tag') ?? null;
    this.cineTitleStackEl = this.cinematicOverlayEl?.querySelector<HTMLElement>('.cine-title-stack') ?? null;
    this.cineEyebrowEl = document.getElementById('cine-eyebrow');
    this.cineTitleEl = document.getElementById('cine-title');
    this.cineSubtitleEl = document.getElementById('cine-subtitle');
    this.cineDialogueBoxEl = document.getElementById('cine-dialogue-box');
    this.cineSpeakerEl = document.getElementById('cine-speaker');
    this.cineLineEl = document.getElementById('cine-line');
    this.cineProgressFillEl = document.getElementById('cine-progress-fill');
    this.btnCineSkip = document.getElementById('btn-cine-skip');

    this.zoneBannerEl = document.getElementById('zone-banner');
    this.zoneBannerAccentEl = document.getElementById('zone-banner-accent');
    this.zoneBannerNameEl = document.getElementById('zone-banner-name');
    this.zoneBannerSubEl = document.getElementById('zone-banner-sub');
    this.milestoneBannerEl = document.getElementById('milestone-banner');
    this.milestoneEyebrowEl = document.getElementById('ms-eyebrow');
    this.milestoneTitleEl = document.getElementById('ms-title');
    this.worldWaypointEl = document.getElementById('world-waypoint');
    this.wpArrowEl = document.getElementById('wp-arrow');
    this.wpDistEl = document.getElementById('wp-dist');
    this.wpLabelEl = document.getElementById('wp-label');
    this.interactPromptEl = document.getElementById('interact-prompt');
    this.interactKeyEl = document.getElementById('interact-key');
    this.interactLabelEl = document.getElementById('interact-label');

    this.survivorListEl = document.getElementById('survivor-list')!;
    this.dossierEl = document.getElementById('survivor-dossier')!;
    this.arenaListEl = document.getElementById('arena-list');
    this.arenaTooltipEl = document.getElementById('arena-tooltip');
    this.modeListEl = document.getElementById('mode-list')!;
    this.modeTooltipEl = document.getElementById('mode-tooltip');
    this.deployBuffsGridEl = document.getElementById('deploy-buffs-grid');
    this.deployBuffsCountEl = document.getElementById('deploy-buffs-count');
    this.pauseBuffsGridEl = document.getElementById('pause-buffs-grid');
    this.pauseBuffsCountEl = document.getElementById('pause-buffs-count');
    this.btnStoryOptionsToggle = document.getElementById('btn-story-options-toggle') as HTMLButtonElement | null;
    this.storyOptionsLabelEl = document.getElementById('story-options-label');
    this.storyOptionsPanelEl = document.getElementById('story-options-panel');
    this.moduleTogglesEl = document.getElementById('story-module-toggles')!;
    this.moduleTooltipEl = document.getElementById('module-tooltip');
    this.navSecSurvivor = document.getElementById('nav-sec-survivor');
    this.navSecArena = document.getElementById('nav-sec-arena');
    this.navSecMode = document.getElementById('nav-sec-mode');
    this.navSecBuffs = document.getElementById('nav-sec-buffs');
    this.navSecModules = document.getElementById('nav-sec-modules');

    this.btnLightingToggle = document.getElementById('btn-lighting-toggle');
    this.btnPauseLighting = document.getElementById('btn-pause-lighting');
    this.btnThermalQuick = document.getElementById('btn-thermal-quick');
    this.btnQualityCards = {
      low: document.getElementById('btn-quality-low'),
      medium: document.getElementById('btn-quality-medium'),
      high: document.getElementById('btn-quality-high'),
      ultra: document.getElementById('btn-quality-ultra')
    };
    this.uhdGraphicsSub = document.getElementById('uhd-graphics-sub');
    this.btnFps45 = document.getElementById('btn-fps-45');
    this.btnFps60 = document.getElementById('btn-fps-60');
    this.btnFps120 = document.getElementById('btn-fps-120');
    this.btnFpsMax = document.getElementById('btn-fps-max');
    this.btnTouchAuto = document.getElementById('btn-touch-auto');
    this.btnTouchOn = document.getElementById('btn-touch-on');
    this.btnTouchOff = document.getElementById('btn-touch-off');
    this.btnRadioSubtitles = document.getElementById('btn-radio-subtitles');
    this.btnVoiceToggle = document.getElementById('btn-voice-toggle');
    this.btnOneTapAds = document.getElementById('btn-one-tap-ads');
    this.btnAaOff = document.getElementById('btn-aa-off');
    this.btnAaStd = document.getElementById('btn-aa-std');
    this.btnAaHigh = document.getElementById('btn-aa-high');
    this.btnCamTps = document.getElementById('btn-cam-tps');
    this.btnCamFps = document.getElementById('btn-cam-fps');
    this.tcCamLabel = document.getElementById('tc-cam-label');
    this.tcQualityBtn = document.getElementById('tc-quality');
    this.tcQualityLabel = document.getElementById('tc-quality-label');

    this.cntZombies = document.getElementById('cnt-zombies')!;
    this.cntHumans = document.getElementById('cnt-humans')!;
    this.cntCrossfire = document.getElementById('cnt-crossfire')!;
    this.statFps = document.getElementById('stat-fps')!;
    this.statDc = document.getElementById('stat-dc')!;
    this.statDcBudget = document.getElementById('stat-dc-budget');
    this.statBackend = document.getElementById('stat-backend')!;
    this.statPreset = document.getElementById('stat-preset')!;
    this.pauseDeviceTag = document.getElementById('pause-device-tag')!;
    this.hudControlsBar = document.getElementById('hud-controls-bar')!;
    this.pauseCommsLog = document.getElementById('pause-comms-log');
    this.sliderSensitivity = document.getElementById('slider-sensitivity') as HTMLInputElement | null;
    this.valSensitivity = document.getElementById('val-sensitivity');
    this.sliderAdsSensitivity = document.getElementById('slider-ads-sensitivity') as HTMLInputElement | null;
    this.valAdsSensitivity = document.getElementById('val-ads-sensitivity');
    this.sliderVolume = document.getElementById('slider-volume') as HTMLInputElement | null;
    this.valVolume = document.getElementById('val-volume');

    this.hudObjTitle = document.getElementById('hud-obj-title')!;
    this.hudObjSubpill = document.getElementById('hud-obj-subpill');
    this.hudScore = document.getElementById('hud-score')!;
    this.hudLzNav = document.getElementById('hud-lz-nav');
    this.hudLzArrow = document.getElementById('hud-lz-arrow');
    this.hudLzDist = document.getElementById('hud-lz-dist');
    this.hudObjProgressWrap = document.getElementById('hud-obj-progress-wrap');
    this.hudObjProgressFill = document.getElementById('hud-obj-progress-fill');
    this.hudMedalPop = document.getElementById('hud-medal-pop');
    this.hudMedalLabel = document.getElementById('hud-medal-label');
    this.hudMedalCombo = document.getElementById('hud-medal-combo');
    this.hudKillfeed = document.getElementById('hud-killfeed')!;
    this.hudScannerBanner = document.getElementById('hud-scanner-banner')!;
    this.hudCallsign = document.getElementById('hud-callsign')!;
    this.hudCamBadge = document.getElementById('hud-cam-badge')!;
    this.hudStanceBadge = document.getElementById('hud-stance-badge');
    this.barHp = document.getElementById('bar-hp')!;
    this.numHp = document.getElementById('num-hp')!;
    this.barArmor = document.getElementById('bar-armor')!;
    this.numArmor = document.getElementById('num-armor')!;
    this.rowAntigen = document.getElementById('row-antigen')!;
    this.barAntigen = document.getElementById('bar-antigen')!;
    this.numAntigen = document.getElementById('num-antigen')!;
    this.barStamina = document.getElementById('bar-stamina');
    this.hudBuffs = document.getElementById('hud-buffs');
    this.lowAmmoPillEl = document.getElementById('hud-low-ammo-pill');
    this.pickupToastEl = document.getElementById('hud-pickup-toast');
    this.hudWeaponTrayEl = document.getElementById('hud-weapon-tray');
    this.hudWeaponName = document.getElementById('hud-weapon-name')!;
    this.hudMag = document.getElementById('hud-mag')!;
    this.hudReserve = document.getElementById('hud-reserve')!;
    this.hudReloadLabel = document.getElementById('hud-reload-label')!;
    this.hudFlares = document.getElementById('hud-flares')!;
    this.hudMedkits = document.getElementById('hud-medkits')!;
    this.hudPerk = document.getElementById('hud-perk')!;
    this.btnDeploy = document.getElementById('btn-deploy') as HTMLButtonElement | null;

    this.hudHolsterBadge = document.getElementById('hud-holster-badge');
    this.hudHolsterKey = document.getElementById('hud-holster-key');
    this.hudFragSlot = document.getElementById('hud-frag-slot');
    this.hudFragCount = document.getElementById('hud-frag-count');
    this.hudFragKey = document.getElementById('hud-frag-key');
    this.hudSmokeSlot = document.getElementById('hud-smoke-slot');
    this.hudSmokeCount = document.getElementById('hud-smoke-count');
    this.hudSmokeKey = document.getElementById('hud-smoke-key');
    this.grenadeDangerEl = document.getElementById('grenade-danger-indicator');
    this.grenadeDangerArrowEl = document.getElementById('grenade-danger-arrow');
    this.grenadeDangerTextEl = document.getElementById('grenade-danger-text');

    this.reticleEl = document.getElementById('reticle')!;
    this.reticleRing = document.getElementById('reticle-ring')!;
    this.hitmarker = document.getElementById('hitmarker')!;
    this.bowChargeWrap = document.getElementById('bow-charge-wrap');
    this.bowChargeFill = document.getElementById('bow-charge-fill');

    const radarRoot = document.getElementById('damage-radar');
    if (radarRoot) {
      for (let i = 0; i < 4; i++) {
        const el = radarRoot.querySelector<HTMLElement>(`.dmg-wedge-${i}`);
        if (el) {
          this.damageWedges.push({
            el,
            lastOpacity: '0',
            lastDeg: 9999,
            lastKind: 'bullet'
          });
        }
      }
    }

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

    // Initialize interactive Custom HUD Layout Editor (auto-loads saved layout from fp_custom_hud_v1!)
    this.hudEditor = new CustomHudEditor((open) => {
      if (open) {
        this.releasePointerLockForModal();
      }
      this.lastInputRef?.setHudEditing(open);
      this.cb.onOpenHudEditor?.(open);
    });

    // Default 1-Tap ADS Fire ON on touch devices, OFF on non-touch desktops
    const isTouchCapable =
      'ontouchstart' in window ||
      (navigator.maxTouchPoints ?? 0) > 0 ||
      Boolean(window.matchMedia?.('(pointer: coarse)').matches);
    this.setOneTapAdsUI(isTouchCapable);
    this.setAimAssistUI('standard');
    this.setAdsSensitivityUI(0.55);
    this.setRadioSubtitlesEnabled(false);
    this.setVoiceEnabledUI(true);
    this.setPresetUI(this.currentPreset);
    this.setCameraModeUI(this.currentCameraMode);
    this.syncDynamicInputGlyphs(isTouchCapable ? 'touch' : 'kbm');

    this.buildSurvivorCards();
    this.buildArenaCards();
    this.buildModeCards();
    this.buildGearBuffCards();
    this.setGearBuffsUI(this.gearBuffs);
    this.buildStoryModuleToggles();
    this.setStoryOptionsExpanded(false);
    this.bindStaticButtons();
    this.renderDossier('marcus');
    this.updateDeployLockUI();
    this.updateDeployNavHighlight();
  }

  public setCameraModeUI(mode: CameraModeId): void {
    const resolved: CameraModeId = (mode as string) === 'fps' ? 'fps' : 'tps';
    this.currentCameraMode = resolved;
    const camTag = CAM_SHORT[resolved];
    this.lastCamShort = camTag;
    this.hudCamBadge.textContent = camTag;
    if (this.tcCamLabel) this.tcCamLabel.textContent = camTag;
    this.btnCamTps?.classList.toggle('active', resolved === 'tps');
    this.btnCamFps?.classList.toggle('active', resolved === 'fps');
  }

  public openHudEditor(): void {
    this.hudEditor.open();
  }

  public closeHudEditor(save = true): void {
    this.hudEditor.close(save);
  }

  public isHudEditorOpen(): boolean {
    return this.hudEditor.isOpen;
  }

  private normalizeCardMode(mode: GameModeId): ActiveGameModeId {
    if ((mode as string) === 'story_escape') return 'story_campaign';
    return mode as ActiveGameModeId;
  }

  private resolveEffectiveMode(cardMode: GameModeId): ActiveGameModeId {
    return this.normalizeCardMode(cardMode);
  }

  private initStartGateParallax(): void {
    this.teardownStartGateParallax();
    if (this.currentScreen !== 'start' || typeof window === 'undefined') return;
    if (typeof window.matchMedia === 'function') {
      if (
        window.matchMedia('(pointer: coarse)').matches ||
        window.matchMedia('(prefers-reduced-motion: reduce)').matches ||
        !window.matchMedia('(hover: hover) and (pointer: fine)').matches
      ) {
        return;
      }
    }

    this.startGateParallaxMove = (e: PointerEvent) => {
      if (this.currentScreen !== 'start' || e.pointerType === 'touch') return;
      const vw = window.innerWidth || 1280;
      const vh = window.innerHeight || 720;
      const nx = Math.max(-1, Math.min(1, (e.clientX / vw - 0.5) * 2));
      const ny = Math.max(-1, Math.min(1, (e.clientY / vh - 0.5) * 2));
      this.startGate.style.setProperty('--px', nx.toFixed(3));
      this.startGate.style.setProperty('--py', ny.toFixed(3));
    };
    this.startGateParallaxLeave = () => {
      this.startGate.style.setProperty('--px', '0');
      this.startGate.style.setProperty('--py', '0');
    };
    this.startGate.addEventListener('pointermove', this.startGateParallaxMove, { passive: true });
    this.startGate.addEventListener('pointerleave', this.startGateParallaxLeave, { passive: true });
  }

  private teardownStartGateParallax(): void {
    if (this.startGateParallaxMove) {
      this.startGate.removeEventListener('pointermove', this.startGateParallaxMove);
      this.startGateParallaxMove = null;
    }
    if (this.startGateParallaxLeave) {
      this.startGate.removeEventListener('pointerleave', this.startGateParallaxLeave);
      this.startGateParallaxLeave = null;
    }
    this.startGate.style.removeProperty('--px');
    this.startGate.style.removeProperty('--py');
  }

  private initPauseModalParallax(): void {
    this.teardownPauseModalParallax();
    if (this.currentScreen !== 'paused' || typeof window === 'undefined') return;
    if (typeof window.matchMedia === 'function') {
      if (
        window.matchMedia('(pointer: coarse)').matches ||
        window.matchMedia('(prefers-reduced-motion: reduce)').matches ||
        !window.matchMedia('(hover: hover) and (pointer: fine)').matches
      ) {
        return;
      }
    }
    this.pauseParallaxMove = (e: PointerEvent) => {
      if (this.currentScreen !== 'paused' || e.pointerType === 'touch') return;
      const vw = window.innerWidth || 1280;
      const vh = window.innerHeight || 720;
      const nx = Math.max(-1, Math.min(1, (e.clientX / vw - 0.5) * 2));
      const ny = Math.max(-1, Math.min(1, (e.clientY / vh - 0.5) * 2));
      this.pauseModal.style.setProperty('--px', nx.toFixed(3));
      this.pauseModal.style.setProperty('--py', ny.toFixed(3));
    };
    this.pauseParallaxLeave = () => {
      this.pauseModal.style.setProperty('--px', '0');
      this.pauseModal.style.setProperty('--py', '0');
    };
    this.pauseModal.addEventListener('pointermove', this.pauseParallaxMove, { passive: true });
    this.pauseModal.addEventListener('pointerleave', this.pauseParallaxLeave, { passive: true });
  }

  private teardownPauseModalParallax(): void {
    if (this.pauseParallaxMove) {
      this.pauseModal.removeEventListener('pointermove', this.pauseParallaxMove);
      this.pauseParallaxMove = null;
    }
    if (this.pauseParallaxLeave) {
      this.pauseModal.removeEventListener('pointerleave', this.pauseParallaxLeave);
      this.pauseParallaxLeave = null;
    }
    this.pauseModal.style.removeProperty('--px');
    this.pauseModal.style.removeProperty('--py');
  }

  private bindStaticButtons(): void {
    const unlock = () => this.cb.onAudioUnlockStart();
    document.getElementById('btn-audio-start')?.addEventListener('click', (e) => {
      e.stopPropagation();
      unlock();
    });
    this.startGate.addEventListener('click', unlock);
    this.initStartGateParallax();

    this.btnDeploy?.addEventListener('click', () => {
      if (!isSurvivorUnlocked(this.selectedSurvivor)) return;
      this.cb.onDeploy();
    });
    document.getElementById('btn-resume')?.addEventListener('click', () => this.cb.onResume());
    document.getElementById('btn-to-menu')?.addEventListener('click', () => this.cb.onReturnToMenu());
    document.getElementById('btn-debrief-menu')?.addEventListener('click', () => this.cb.onReturnToMenu());
    document.getElementById('btn-debrief-retry')?.addEventListener('click', () => this.cb.onRetry());

    // Custom HUD Editor launchers (accessible from BOTH Deploy Menu AND Pause / Settings!)
    document.getElementById('btn-deploy-hud')?.addEventListener('click', () => this.openHudEditor());
    document.getElementById('btn-pause-hud')?.addEventListener('click', () => this.openHudEditor());

    // Collapsible Story Options drawer (collapsed by default for instant 2-second Deploy clarity!)
    this.btnStoryOptionsToggle?.addEventListener('click', () => {
      this.navSection = 'modules';
      this.setStoryOptionsExpanded(!this.storyOptionsExpanded);
      this.updateDeployNavHighlight();
    });

    // Cinematic Skip Button + Keyboard Space/Enter Skip (handles both 1080p Opening Video & 3D Cutscenes)
    const triggerSkip = (e: Event) => {
      if ((!this.cinematicActive && !this.openingVideoActive) || !this.cinematicSkippable) return;
      e.preventDefault();
      e.stopPropagation();
      if (this.openingVideoActive) {
        this.stopOpeningVideo(true);
      } else {
        this.cb.onSkipCinematic?.();
      }
    };
    this.btnCineSkip?.addEventListener('click', triggerSkip);
    this.btnCineSkip?.addEventListener('touchstart', triggerSkip, { passive: false });
    window.addEventListener('keydown', (e) => {
      if (
        (this.cinematicActive || this.openingVideoActive) &&
        this.cinematicSkippable &&
        (e.code === 'Space' || e.code === 'Enter' || e.code === 'Escape')
      ) {
        e.preventDefault();
        if (this.openingVideoActive) {
          this.stopOpeningVideo(true);
        } else {
          this.cb.onSkipCinematic?.();
        }
      }
    });

    // Contextual Interact Prompt (250ms debounce guard + single dispatch so mobile/UI taps NEVER double-fire!)
    if (this.interactPromptEl) {
      const fireInteract = (e: Event, fromTouch: boolean) => {
        if (!this.lastInteractVisible || this.hudEditor.isOpen) return;
        e.preventDefault();
        e.stopPropagation();
        const nowMs = performance.now();
        if (nowMs - this.lastInteractFireMs < 250) {
          return;
        }
        if (fromTouch) {
          this.lastInteractTouchMs = nowMs;
        } else if (nowMs - this.lastInteractTouchMs < 450) {
          return;
        }
        this.lastInteractFireMs = nowMs;
        this.interactPromptEl?.classList.add('pressed');
        window.setTimeout(() => this.interactPromptEl?.classList.remove('pressed'), 120);
        if (this.cb.onInteractClick) {
          this.cb.onInteractClick();
        } else {
          this.lastInputRef?.triggerInteract();
        }
      };
      this.interactPromptEl.addEventListener('touchstart', (e) => fireInteract(e, true), { passive: false });
      this.interactPromptEl.addEventListener('click', (e) => fireInteract(e, false));
    }

    this.btnLightingToggle?.addEventListener('click', () => this.cb.onToggleLighting());
    this.btnPauseLighting?.addEventListener('click', () => this.cb.onToggleLighting());

    this.btnThermalQuick?.addEventListener('click', () => {
      const idx = THERMAL_PRESET_ORDER.indexOf(this.currentPreset);
      const next = THERMAL_PRESET_ORDER[(idx + 1) % THERMAL_PRESET_ORDER.length];
      this.cb.onSetThermalPreset(next);
    });

    for (let i = 0; i < THERMAL_PRESET_ORDER.length; i++) {
      const tier = THERMAL_PRESET_ORDER[i];
      this.btnQualityCards[tier]?.addEventListener('click', () => {
        this.cb.onSetThermalPreset(tier);
      });
    }

    const fpsButtons: ReadonlyArray<[HTMLElement | null, FpsCapOption]> = [
      [this.btnFps45, 45],
      [this.btnFps60, 60],
      [this.btnFps120, 120],
      [this.btnFpsMax, 240]
    ];
    for (let i = 0; i < fpsButtons.length; i++) {
      const [btn, fpsOpt] = fpsButtons[i];
      btn?.addEventListener('click', () => {
        this.setFpsCapUI(fpsOpt);
        this.cb.onSetFpsCap?.(fpsOpt);
      });
    }

    this.btnTouchAuto?.addEventListener('click', () => this.cb.onSetTouchMode('auto'));
    this.btnTouchOn?.addEventListener('click', () => this.cb.onSetTouchMode('on'));
    this.btnTouchOff?.addEventListener('click', () => this.cb.onSetTouchMode('off'));

    this.btnRadioSubtitles?.addEventListener('click', () => {
      this.setRadioSubtitlesEnabled(!this.radioSubtitlesEnabled);
      this.cb.onToggleRadioSubtitles?.(this.radioSubtitlesEnabled);
    });

    this.btnVoiceToggle?.addEventListener('click', () => {
      this.setVoiceEnabledUI(!this.voiceEnabled);
      this.cb.onToggleVoice?.(this.voiceEnabled);
    });

    this.btnOneTapAds?.addEventListener('click', () => {
      this.setOneTapAdsUI(!this.oneTapAdsEnabled);
      this.cb.onOneTapAdsChange?.(this.oneTapAdsEnabled);
    });

    this.btnAaOff?.addEventListener('click', () => {
      this.setAimAssistUI('off');
      this.cb.onAimAssistChange?.('off');
    });
    this.btnAaStd?.addEventListener('click', () => {
      this.setAimAssistUI('standard');
      this.cb.onAimAssistChange?.('standard');
    });
    this.btnAaHigh?.addEventListener('click', () => {
      this.setAimAssistUI('strong');
      this.cb.onAimAssistChange?.('strong');
    });

    this.btnCamTps?.addEventListener('click', () => {
      this.setCameraModeUI('tps');
      this.cb.onSetCameraMode('tps');
    });
    this.btnCamFps?.addEventListener('click', () => {
      this.setCameraModeUI('fps');
      this.cb.onSetCameraMode('fps');
    });

    // Top-right competitive nav pills (2-mode TPP <-> FPP toggle matching V / R3)
    document.getElementById('tc-cam')?.addEventListener('click', () => {
      if (this.hudEditor.isOpen) return;
      const order: readonly CameraModeId[] = ['tps', 'fps'];
      const idx = order.indexOf(this.currentCameraMode);
      const next = order[(idx + 1) % order.length];
      this.setCameraModeUI(next);
      this.cb.onSetCameraMode(next);
    });
    const handleQualityCycle = (e: Event, isTouch: boolean) => {
      if (this.hudEditor.isOpen) return;
      const now = performance.now();
      if (isTouch) {
        e.preventDefault();
        e.stopPropagation();
        this.lastQualityTapMs = now;
      } else if (now - this.lastQualityTapMs < 420) {
        return;
      }
      const idx = THERMAL_PRESET_ORDER.indexOf(this.currentPreset);
      const next = THERMAL_PRESET_ORDER[(idx + 1) % THERMAL_PRESET_ORDER.length];
      const nextMeta = getThermalPreset(next, this.isMobileHud);
      this.cb.onSetThermalPreset(next);
      this.showStatusToast(`QUALITY: ${nextMeta.shortLabel.toUpperCase()}`, 'tactical', 1.6);
    };
    this.tcQualityBtn?.addEventListener('touchstart', (e) => handleQualityCycle(e, true), { passive: false });
    this.tcQualityBtn?.addEventListener('click', (e) => handleQualityCycle(e, false));
    window.addEventListener('resize', () => this.syncQualityPillLabel());
    document.getElementById('tc-fullscreen')?.addEventListener('click', () => {
      if (this.hudEditor.isOpen) return;
      if (document.fullscreenElement) {
        document.exitFullscreen().catch(() => {});
      } else {
        const docEl = document.documentElement as HTMLElement & { webkitRequestFullscreen?: () => Promise<void> };
        const p = docEl.requestFullscreen ? docEl.requestFullscreen() : docEl.webkitRequestFullscreen?.();
        if (p && typeof p.catch === 'function') p.catch(() => {});
      }
    });

    document.getElementById('hud-weapon-tray')?.addEventListener('click', () => {
      if (this.hudEditor.isOpen) return;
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

    if (this.sliderAdsSensitivity) {
      this.sliderAdsSensitivity.addEventListener('input', () => {
        const mult = Number(this.sliderAdsSensitivity!.value);
        if (this.valAdsSensitivity) this.valAdsSensitivity.textContent = `${mult.toFixed(2)}×`;
        if (this.cb.onAdsSensitivityChange) {
          this.cb.onAdsSensitivityChange(mult);
        } else {
          this.lastInputRef?.setAdsSensitivity(mult);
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
      const unlocked = isSurvivorUnlocked(s.id);
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `select-card${s.id === this.selectedSurvivor ? ' active' : ''}${unlocked ? '' : ' locked'}`;
      btn.dataset.survivorId = s.id;
      btn.innerHTML = `
        <div class="select-card-head">
          <span class="select-card-title">${escapeHtml(s.name)}</span>
          ${unlocked ? '' : '<span class="survivor-lock-badge">LOCKED</span>'}
        </div>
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

  public refreshSurvivorUnlockUI(): void {
    this.survivorListEl.querySelectorAll<HTMLButtonElement>('.select-card').forEach((b) => {
      const id = b.dataset.survivorId as SurvivorId | undefined;
      if (!id) return;
      const unlocked = isSurvivorUnlocked(id);
      b.classList.toggle('locked', !unlocked);
      const existingBadge = b.querySelector('.survivor-lock-badge');
      if (!unlocked && !existingBadge) {
        const head = b.querySelector('.select-card-head');
        if (head) {
          const span = document.createElement('span');
          span.className = 'survivor-lock-badge';
          span.textContent = 'LOCKED';
          head.appendChild(span);
        }
      } else if (unlocked && existingBadge) {
        existingBadge.remove();
      }
    });
    this.renderDossier(this.selectedSurvivor);
    this.updateDeployLockUI();
  }

  private updateDeployLockUI(): void {
    if (!this.btnDeploy) return;
    const unlocked = isSurvivorUnlocked(this.selectedSurvivor);
    this.btnDeploy.disabled = !unlocked;
    this.btnDeploy.classList.toggle('locked', !unlocked);
    this.btnDeploy.textContent = unlocked ? 'DEPLOY ▶' : 'LOCKED · ACT II CAR-07';
  }

  public setSelectedSurvivor(id: SurvivorId): void {
    this.selectedSurvivor = id;
    this.survivorListEl.querySelectorAll<HTMLButtonElement>('.select-card').forEach((b) => {
      b.classList.toggle('active', b.dataset.survivorId === id);
    });
    this.renderDossier(id);
    this.updateDeployLockUI();
  }

  private renderDossier(id: SurvivorId): void {
    const s = SURVIVORS.find((x) => x.id === id) ?? SURVIVORS[0];
    const unlocked = isSurvivorUnlocked(s.id);
    const primaryName = WEAPONS[s.primaryWeapon]?.shortName ?? s.primaryWeapon.toUpperCase();
    const secondaryName = WEAPONS[s.secondaryWeapon]?.shortName ?? s.secondaryWeapon.toUpperCase();
    const hpPct = Math.min(100, Math.round((s.maxHp / 150) * 100));
    const armorPct = Math.min(100, Math.round((s.maxArmor / 80) * 100));
    const mobScore = Math.max(15, Math.min(100, Math.round(((s.moveSpeed - 4.3) / 1.8) * 100)));
    const lockHtml =
      !unlocked && s.unlockHint
        ? `<div class="dossier-lock-note">LOCKED · ${escapeHtml(s.unlockHint)}</div>`
        : '';

    this.dossierEl.innerHTML = `
      ${lockHtml}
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
        sub: arena.subtitle,
        fullLabel: arena.name,
        plainTip: `${arena.subtitle} — ${arena.sizeLabel}`
      };
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `arena-card${arena.id === this.selectedArena ? ' active' : ''}`;
      btn.dataset.arenaId = arena.id;
      btn.setAttribute('aria-label', compact.fullLabel);
      btn.title = compact.fullLabel;
      btn.innerHTML = `
        <div class="arena-card-title">${escapeHtml(compact.title)}</div>
        <div class="arena-card-sub">· ${escapeHtml(compact.sub)}</div>
      `;
      btn.addEventListener('mouseenter', () => this.setArenaTooltip(arena.id, true));
      btn.addEventListener('focus', () => this.setArenaTooltip(arena.id, true));
      btn.addEventListener('mouseleave', () => this.setArenaTooltip(this.selectedArena, false));
      btn.addEventListener('click', () => {
        this.navSection = 'arena';
        this.updateDeployNavHighlight();
        this.setSelectedArena(arena.id);
        this.cb.onSelectArena?.(arena.id);
      });
      this.arenaListEl.appendChild(btn);
    }
    this.setArenaTooltip(this.selectedArena, false);
  }

  private setArenaTooltip(id: ArenaId, hovering = false): void {
    if (!this.arenaTooltipEl) return;
    const isCampaign = this.normalizeCardMode(this.selectedMode) === 'story_campaign';
    if (isCampaign && !hovering) {
      this.arenaTooltipEl.textContent = STORY_CAMPAIGN_PROGRESSION_NOTE;
      this.arenaTooltipEl.classList.add('story-note');
      return;
    }
    this.arenaTooltipEl.classList.remove('story-note');
    const compact = ARENA_SHORT_TITLES[id];
    if (compact) {
      this.arenaTooltipEl.textContent = compact.plainTip;
      return;
    }
    const meta = ARENA_CATALOG.find((a) => a.id === id) ?? ARENA_CATALOG[0];
    this.arenaTooltipEl.textContent = `${meta.name} — ${meta.sizeLabel}`;
  }

  public setSelectedArena(id: ArenaId): void {
    this.selectedArena = id;
    if (this.arenaListEl) {
      this.arenaListEl.querySelectorAll<HTMLButtonElement>('.arena-card').forEach((b) => {
        b.classList.toggle('active', b.dataset.arenaId === id);
      });
    }
    this.setArenaTooltip(id, false);
    if (this.startBadge) {
      const short = ARENA_SHORT_TITLES[id]?.title ?? 'SECTOR 7';
      this.startBadge.textContent = `${short} · DIRECTIVE 9`;
    }
  }

  private buildModeCards(): void {
    this.modeListEl.innerHTML = '';
    const activeCardMode = this.normalizeCardMode(this.selectedMode);
    for (const m of GAME_MODES) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `select-card mode-card${m.id === activeCardMode ? ' active' : ''}`;
      btn.dataset.modeId = m.id;
      btn.title = m.desc;
      btn.innerHTML = `
        <div class="mode-card-head">
          <span class="select-card-title">${escapeHtml(m.shortTitle)}</span>
          <span class="mode-badge badge-${m.badgeKind}">${escapeHtml(m.badge)}</span>
        </div>
        <div class="mode-card-desc">${escapeHtml(m.tagline)}</div>
      `;
      btn.addEventListener('click', () => {
        this.navSection = 'mode';
        this.updateDeployNavHighlight();
        const effective = this.resolveEffectiveMode(m.id);
        this.setSelectedMode(effective);
        this.cb.onSelectMode(effective);
      });
      this.modeListEl.appendChild(btn);
    }
    this.setModeTooltip(this.selectedMode);
  }

  private setModeTooltip(mode: GameModeId): void {
    if (!this.modeTooltipEl) return;
    const cardMode = this.normalizeCardMode(mode);
    const meta = GAME_MODES.find((m) => m.id === cardMode) ?? GAME_MODES[0];
    this.modeTooltipEl.textContent = meta.desc;
  }

  public setSelectedMode(mode: GameModeId): void {
    const normalized: ActiveGameModeId = this.normalizeCardMode(mode);
    this.selectedMode = normalized;
    this.modeListEl.querySelectorAll<HTMLButtonElement>('.mode-card').forEach((b) => {
      b.classList.toggle('active', b.dataset.modeId === normalized);
    });
    this.setModeTooltip(normalized);
    this.setArenaTooltip(this.selectedArena, false);
  }

  private createGearBuffButton(
    meta: (typeof GEAR_BUFFS)[number],
    index: number,
    inMatch: boolean
  ): HTMLButtonElement {
    const active = Boolean(this.gearBuffs[meta.id]);
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `gear-buff-card${active ? ' active' : ''}`;
    btn.dataset.buffId = meta.id;
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    btn.style.setProperty('--buff-accent', meta.accent);
    btn.title = meta.summary;
    btn.innerHTML = `
      <div class="gear-buff-head">
        <span class="gear-buff-title">${escapeHtml(meta.label)}</span>
        <span class="gear-buff-state">${active ? 'ON' : 'OFF'}</span>
      </div>
      <div class="gear-buff-badge">${escapeHtml(meta.badgeText)}</div>
      <div class="gear-buff-summary">${escapeHtml(meta.summary)}</div>
    `;
    btn.addEventListener('click', () => {
      if (!inMatch) {
        this.navSection = 'buffs';
        this.navBuffIndex = index;
        this.updateDeployNavHighlight();
      }
      this.toggleGearBuff(meta.id, inMatch);
    });
    return btn;
  }

  private buildGearBuffCards(): void {
    this.deployBuffButtons = [];
    this.pauseBuffButtons = [];

    if (this.deployBuffsGridEl) {
      this.deployBuffsGridEl.innerHTML = '';
      for (let i = 0; i < GEAR_BUFFS.length; i++) {
        const btn = this.createGearBuffButton(GEAR_BUFFS[i], i, false);
        this.deployBuffsGridEl.appendChild(btn);
        this.deployBuffButtons.push(btn);
      }
    }

    if (this.pauseBuffsGridEl) {
      this.pauseBuffsGridEl.innerHTML = '';
      for (let i = 0; i < GEAR_BUFFS.length; i++) {
        const btn = this.createGearBuffButton(GEAR_BUFFS[i], i, true);
        this.pauseBuffsGridEl.appendChild(btn);
        this.pauseBuffButtons.push(btn);
      }
    }
  }

  private toggleGearBuff(id: GearBuffId, inMatch: boolean): void {
    const next: GearBuffSelection = {
      ext_mag: this.gearBuffs.ext_mag,
      tac_scope: this.gearBuffs.tac_scope,
      armor_stock: this.gearBuffs.armor_stock,
      tac_grip: this.gearBuffs.tac_grip,
      [id]: !this.gearBuffs[id]
    };
    this.setGearBuffsUI(next);
    saveGearBuffs(next);
    this.cb.onGearBuffsChange?.(next, inMatch);
  }

  public setGearBuffsUI(sel: GearBuffSelection): void {
    this.gearBuffs = {
      ext_mag: Boolean(sel.ext_mag),
      tac_scope: Boolean(sel.tac_scope),
      armor_stock: Boolean(sel.armor_stock),
      tac_grip: Boolean(sel.tac_grip)
    };
    const countText = `${countActiveGearBuffs(this.gearBuffs)}/${GEAR_BUFFS.length} ON`;
    if (this.deployBuffsCountEl) this.deployBuffsCountEl.textContent = countText;
    if (this.pauseBuffsCountEl) this.pauseBuffsCountEl.textContent = countText;

    const syncButtons = (buttons: HTMLButtonElement[]) => {
      for (let i = 0; i < buttons.length; i++) {
        const btn = buttons[i];
        const id = btn.dataset.buffId as GearBuffId | undefined;
        if (!id) continue;
        const on = Boolean(this.gearBuffs[id]);
        btn.classList.toggle('active', on);
        btn.setAttribute('aria-pressed', on ? 'true' : 'false');
        const stateEl = btn.querySelector<HTMLElement>('.gear-buff-state');
        if (stateEl) stateEl.textContent = on ? 'ON' : 'OFF';
      }
    };
    syncButtons(this.deployBuffButtons);
    syncButtons(this.pauseBuffButtons);
    this.lastBuffMask = -1;
  }

  public getGearBuffs(): GearBuffSelection {
    return {
      ext_mag: this.gearBuffs.ext_mag,
      tac_scope: this.gearBuffs.tac_scope,
      armor_stock: this.gearBuffs.armor_stock,
      tac_grip: this.gearBuffs.tac_grip
    };
  }

  public setStoryOptionsExpanded(expanded: boolean): void {
    this.storyOptionsExpanded = expanded;
    if (this.storyOptionsPanelEl) {
      this.storyOptionsPanelEl.hidden = !expanded;
    }
    if (this.btnStoryOptionsToggle) {
      this.btnStoryOptionsToggle.setAttribute('aria-expanded', expanded ? 'true' : 'false');
      this.btnStoryOptionsToggle.classList.toggle('expanded', expanded);
    }
  }

  private updateStoryOptionsCount(): void {
    if (!this.storyOptionsLabelEl) return;
    let enabledCount = 0;
    for (let i = 0; i < this.moduleRows.length; i++) {
      const inp = this.moduleRows[i].querySelector<HTMLInputElement>('input');
      if (inp?.checked) enabledCount++;
    }
    this.storyOptionsLabelEl.textContent = `⚙ STORY OPTIONS (${enabledCount} ON)`;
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
        this.updateStoryOptionsCount();
        this.cb.onToggleModule(key, input.checked);
      });
      this.moduleTogglesEl.appendChild(row);
      this.moduleRows.push(row);
    }
    this.updateStoryOptionsCount();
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
    this.navSecBuffs?.classList.toggle('nav-focused', this.navSection === 'buffs');
    this.navSecModules?.classList.toggle('nav-focused', this.navSection === 'modules');
    for (let i = 0; i < this.deployBuffButtons.length; i++) {
      this.deployBuffButtons[i].classList.toggle(
        'nav-item-focused',
        this.navSection === 'buffs' && i === this.navBuffIndex
      );
    }
    for (let i = 0; i < this.moduleRows.length; i++) {
      this.moduleRows[i].classList.toggle('nav-item-focused', this.navSection === 'modules' && i === this.navModuleIndex);
    }
  }

  /**
   * Gamepad & keyboard navigation on Start Gate (A / Start begins deployment).
   */
  public handleStartGateInput(st: UnifiedInputState): boolean {
    if (st.menuConfirm || st.menuStart) {
      this.cb.onAudioUnlockStart();
      return true;
    }
    return false;
  }

  /**
   * Gamepad / Keyboard Skip handling while a 3D Story Cutscene or Opening Video is playing.
   */
  public handleCinematicInput(st: UnifiedInputState): boolean {
    if (!this.cinematicActive && !this.openingVideoActive) return false;
    if (this.cinematicSkippable && (st.menuConfirm || st.menuStart || st.jumpJustPressed)) {
      if (this.openingVideoActive) {
        this.stopOpeningVideo(true);
      } else {
        this.cb.onSkipCinematic?.();
      }
      return true;
    }
    return false;
  }

  public isCinematicActive(): boolean {
    return this.cinematicActive || this.openingVideoActive;
  }

  public isOpeningVideoActive(): boolean {
    return this.openingVideoActive;
  }

  public stopOpeningVideo(didPlay = true, invokeCb = true): void {
    if (this.openingVideoFallbackTimeout !== null) {
      window.clearTimeout(this.openingVideoFallbackTimeout);
      this.openingVideoFallbackTimeout = null;
    }
    const vid = this.cineOpeningVideoEl;
    if (vid) {
      vid.onplaying = null;
      vid.ontimeupdate = null;
      vid.onended = null;
      vid.onerror = null;
      try {
        vid.pause();
      } catch {
        // Safe cleanup
      }
      vid.classList.remove('active');
      vid.removeAttribute('src');
      try {
        vid.load();
      } catch {
        // Safe cleanup
      }
    }
    const wasActive = this.openingVideoActive;
    const cb = this.openingVideoCompleteCb;
    this.openingVideoActive = false;
    this.openingVideoCompleteCb = null;
    if (wasActive) {
      this.updateCinematic(null);
      if (invokeCb) {
        cb?.(didPlay);
      }
    }
  }

  /**
   * Attempts to play the pre-rendered 1080p opening video (`assets/video/opening_60s.mp4`) inside
   * `#cinematic-overlay`. If the file is missing, invalid, or stalls before first frame (`750ms`),
   * cleans up immediately and invokes `onComplete(false)` so the 3D Ward 5 Breach intro runs with zero delay.
   */
  public tryPlayOpeningVideo(
    url: string,
    unmuted: boolean,
    onComplete: (didPlayVideo: boolean) => void
  ): void {
    this.stopOpeningVideo(false, false);
    const vid = this.cineOpeningVideoEl;
    if (!vid) {
      onComplete(false);
      return;
    }

    let started = false;
    let settled = false;
    this.openingVideoActive = true;
    this.openingVideoCompleteCb = onComplete;
    this.cinematicSkippable = true;

    const failToFallback = () => {
      if (settled) return;
      settled = true;
      this.stopOpeningVideo(false, true);
    };

    const finishPlayed = () => {
      if (settled) return;
      settled = true;
      this.stopOpeningVideo(true, true);
    };

    vid.muted = !unmuted;
    vid.loop = false;
    vid.playsInline = true;

    vid.onplaying = () => {
      if (settled) return;
      started = true;
      if (this.openingVideoFallbackTimeout !== null) {
        window.clearTimeout(this.openingVideoFallbackTimeout);
        this.openingVideoFallbackTimeout = null;
      }
      vid.classList.add('active');
    };

    vid.ontimeupdate = () => {
      if (!this.openingVideoActive || !this.cineProgressFillEl) return;
      if (Number.isFinite(vid.duration) && vid.duration > 0) {
        const pct = Math.max(0, Math.min(100, Math.round((vid.currentTime / vid.duration) * 100)));
        if (pct !== this.lastCineProgressPct) {
          this.lastCineProgressPct = pct;
          this.cineProgressFillEl.style.width = `${pct}%`;
        }
      }
      if (vid.currentTime > 3.2 && this.cineTitleStackEl && this.lastCineTitleAlpha !== '0.00') {
        this.lastCineTitleAlpha = '0.00';
        this.cineTitleStackEl.style.opacity = '0.00';
        this.cineTitleStackEl.classList.add('cine-title-hidden');
      }
    };

    vid.onended = finishPlayed;
    vid.onerror = failToFallback;

    if (this.cinematicOverlayEl) {
      this.cinematicOverlayEl.classList.remove('hidden');
      this.cinematicOverlayEl.style.opacity = '';
      this.cinematicOverlayEl.classList.add('visible');
    }
    document.body.classList.add('cinematic-active');
    this.cinematicActive = true;
    if (this.cineBarTagEl) {
      this.cineBarTagEl.textContent = 'CAM 00 // DIRECTIVE 9 ARCHIVE';
      this.cineBarTagEl.classList.add('has-shot-label');
    }
    if (this.cineEyebrowEl) this.cineEyebrowEl.textContent = 'CHAPTER I · WARD 5 HOSPITAL';
    if (this.cineTitleEl) this.cineTitleEl.textContent = 'FALSE POSITIVE';
    if (this.cineSubtitleEl) {
      this.cineSubtitleEl.textContent = 'Quarantine Containment Breach';
      this.cineSubtitleEl.style.display = 'block';
    }
    if (this.cineTitleStackEl) {
      this.cineTitleStackEl.style.opacity = '1.00';
      this.cineTitleStackEl.classList.remove('cine-title-hidden');
      this.lastCineTitleAlpha = '1.00';
    }
    if (this.btnCineSkip) this.btnCineSkip.style.display = 'inline-flex';
    this.cineDialogueBoxEl?.classList.remove('visible');

    this.openingVideoFallbackTimeout = window.setTimeout(() => {
      if (!started && vid.readyState < 2) {
        failToFallback();
      }
    }, 750);

    vid.src = url;
    try {
      const p = vid.play();
      if (p && typeof p.catch === 'function') {
        p.catch(() => {
          if (!started) failToFallback();
        });
      }
    } catch {
      failToFallback();
    }
  }

  /**
   * Updates the 3D Story Cutscene letterbox overlay, brief non-blocking corner location stamp,
   * transition fade layer, and Skip button (dirty-checked for zero DOM thrash in rAF).
   * Screen-blocking center captions are permanently suppressed so 3D action stays 100% clear.
   */
  public updateCinematic(state: CinematicOverlayState | null): void {
    const active = Boolean(state && state.active);
    const fadeVal = state ? state.fadeAlpha ?? 0 : 0;
    const fadeStr = Math.max(0, Math.min(1, fadeVal)).toFixed(3);
    if (this.cinematicFadeEl && fadeStr !== this.lastCineFadeAlpha) {
      this.lastCineFadeAlpha = fadeStr;
      this.cinematicFadeEl.style.opacity = fadeStr;
    }

    const flashVal = active && state ? Math.max(0, Math.min(1, state.flashAlpha ?? 0)) : 0;
    const flashStr = flashVal.toFixed(3);
    const flashColor = (state?.flashColor || '#ffaa33').trim();
    if (this.cinematicFlashEl) {
      if (flashColor !== this.lastCineFlashColor) {
        this.lastCineFlashColor = flashColor;
        this.cinematicFlashEl.style.backgroundColor = flashColor;
      }
      if (flashStr !== this.lastCineFlashAlpha) {
        this.lastCineFlashAlpha = flashStr;
        this.cinematicFlashEl.style.opacity = flashStr;
      }
    }

    const rawDesat = active && state ? Math.max(0, Math.min(1, state.desaturate ?? 0)) : 0;
    const qDesat = rawDesat <= 0.005 ? 0 : Math.round(rawDesat * 50) / 50;
    const desatFilter =
      qDesat <= 0 ? '' : `grayscale(${qDesat.toFixed(2)}) contrast(${(1 + qDesat * 0.24).toFixed(2)})`;
    if (desatFilter !== this.lastCineDesaturate) {
      this.lastCineDesaturate = desatFilter;
      if (this.viewportEl) {
        this.viewportEl.style.filter = desatFilter;
      }
      document.body.classList.toggle('cinematic-desat', qDesat > 0);
    }

    if (!active || !state) {
      if (this.openingVideoActive) return;
      const needsReset =
        this.cinematicActive ||
        this.lastCineTitle !== '' ||
        this.lastCineLine !== '' ||
        this.lastCineEyebrow !== '' ||
        this.lastCineShotLabel !== '' ||
        (this.cinematicOverlayEl !== null && !this.cinematicOverlayEl.classList.contains('hidden'));
      this.cinematicActive = false;
      if (needsReset) {
        if (this.cinematicOverlayEl) {
          this.cinematicOverlayEl.classList.remove('visible');
          this.cinematicOverlayEl.classList.add('hidden');
          this.cinematicOverlayEl.style.opacity = '0';
        }
        document.body.classList.remove('cinematic-active');
        document.body.classList.remove('cinematic-desat');
        if (this.viewportEl && this.viewportEl.style.filter !== '') {
          this.viewportEl.style.filter = '';
          this.lastCineDesaturate = '';
        }
        if (this.cineBarTagEl) {
          this.cineBarTagEl.textContent = 'FALSE POSITIVE // DIRECTIVE 9';
          this.cineBarTagEl.classList.remove('has-shot-label');
        }
        if (this.cineTitleStackEl) {
          this.cineTitleStackEl.style.opacity = '0';
          this.cineTitleStackEl.classList.add('cine-title-hidden');
        }
        if (this.cineEyebrowEl) this.cineEyebrowEl.textContent = '';
        if (this.cineTitleEl) this.cineTitleEl.textContent = '';
        if (this.cineSubtitleEl) {
          this.cineSubtitleEl.textContent = '';
          this.cineSubtitleEl.style.display = 'none';
        }
        if (this.cineSpeakerEl) this.cineSpeakerEl.textContent = '';
        if (this.cineLineEl) this.cineLineEl.textContent = '';
        this.cineDialogueBoxEl?.classList.remove('visible');
        if (this.cineProgressFillEl) this.cineProgressFillEl.style.width = '0%';
        this.lastCineTitleAlpha = '0.00';
        this.lastCineShotLabel = '';
        this.lastCineEyebrow = '';
        this.lastCineTitle = '';
        this.lastCineSubtitle = '';
        this.lastCineSpeaker = '';
        this.lastCineLine = '';
        this.lastCineProgressPct = -1;
        this.lastCineSkipVis = null;
      }
      return;
    }

    if (!this.cinematicActive) {
      this.cinematicActive = true;
      if (this.cinematicOverlayEl) {
        this.cinematicOverlayEl.classList.remove('hidden');
        this.cinematicOverlayEl.style.opacity = '';
        this.cinematicOverlayEl.classList.add('visible');
      }
      document.body.classList.add('cinematic-active');
    }

    const titleAlphaVal = Math.max(0, Math.min(1, state.titleAlpha ?? 1));
    const titleAlphaStr = titleAlphaVal <= 0.005 ? '0.00' : (Math.round(titleAlphaVal * 50) / 50).toFixed(2);
    if (this.cineTitleStackEl && titleAlphaStr !== this.lastCineTitleAlpha) {
      this.lastCineTitleAlpha = titleAlphaStr;
      this.cineTitleStackEl.style.opacity = titleAlphaStr;
      this.cineTitleStackEl.classList.toggle('cine-title-hidden', titleAlphaVal <= 0.01);
    }

    const shotLabel = (state.shotLabel ?? '').trim();
    if (this.cineBarTagEl && shotLabel !== this.lastCineShotLabel) {
      this.lastCineShotLabel = shotLabel;
      this.cineBarTagEl.textContent = shotLabel || 'FALSE POSITIVE // DIRECTIVE 9';
      this.cineBarTagEl.classList.toggle('has-shot-label', shotLabel.length > 0);
    }

    const skippable = state.skippable !== false;
    this.cinematicSkippable = skippable;
    if (this.btnCineSkip && skippable !== this.lastCineSkipVis) {
      this.lastCineSkipVis = skippable;
      this.btnCineSkip.style.display = skippable ? 'inline-flex' : 'none';
    }

    const eyebrow = state.eyebrow ?? '';
    if (this.cineEyebrowEl && eyebrow !== this.lastCineEyebrow) {
      this.lastCineEyebrow = eyebrow;
      this.cineEyebrowEl.textContent = eyebrow;
    }

    const title = state.title ?? '';
    if (this.cineTitleEl && title !== this.lastCineTitle) {
      this.lastCineTitle = title;
      this.cineTitleEl.textContent = title;
    }

    const subtitle = state.subtitle ?? '';
    if (this.cineSubtitleEl && subtitle !== this.lastCineSubtitle) {
      this.lastCineSubtitle = subtitle;
      this.cineSubtitleEl.textContent = subtitle;
      this.cineSubtitleEl.style.display = subtitle ? 'block' : 'none';
    }

    // Non-blocking cutscene subtitles rendered cleanly inside the lower letterbox bar
    const dlgSpeaker = (state.dialogueSpeaker ?? '').trim();
    const dlgLine = (state.dialogueLine ?? '').trim();
    if (dlgSpeaker !== this.lastCineSpeaker || dlgLine !== this.lastCineLine) {
      this.lastCineSpeaker = dlgSpeaker;
      this.lastCineLine = dlgLine;
      if (this.cineDialogueBoxEl) {
        if (dlgLine.length > 0) {
          this.cineDialogueBoxEl.hidden = false;
          this.cineDialogueBoxEl.removeAttribute('aria-hidden');
          if (this.cineSpeakerEl) {
            this.cineSpeakerEl.textContent = dlgSpeaker ? `${dlgSpeaker.toUpperCase()}:` : '';
            this.cineSpeakerEl.style.display = dlgSpeaker ? 'inline' : 'none';
          }
          if (this.cineLineEl) {
            this.cineLineEl.textContent = dlgLine;
          }
          this.cineDialogueBoxEl.classList.add('visible');
        } else {
          this.cineDialogueBoxEl.classList.remove('visible');
          if (this.cineSpeakerEl) this.cineSpeakerEl.textContent = '';
          if (this.cineLineEl) this.cineLineEl.textContent = '';
        }
      }
    }

    const progPct = Math.round(Math.max(0, Math.min(1, state.progress ?? 0)) * 100);
    if (this.cineProgressFillEl && progPct !== this.lastCineProgressPct) {
      this.lastCineProgressPct = progPct;
      this.cineProgressFillEl.style.width = `${progPct}%`;
    }
  }

  /**
   * Displays the sleek top-center Named District Location Banner for 2.5s when entering a new map area.
   * Single-slot policy: never stacks over an active milestone banner or toast.
   */
  public showZoneBanner(name: string, subtitle?: string, accentColor?: string): void {
    if (!this.zoneBannerEl || !name.trim()) return;
    if (this.milestoneBannerTimer > 0) return;
    this.hidePickupToast();
    if (this.zoneBannerNameEl) this.zoneBannerNameEl.textContent = name.trim();
    if (this.zoneBannerSubEl) {
      const sub = (subtitle ?? '').trim();
      this.zoneBannerSubEl.textContent = sub;
      this.zoneBannerSubEl.style.display = sub ? 'block' : 'none';
    }
    if (this.zoneBannerAccentEl) {
      this.zoneBannerAccentEl.style.background = accentColor || '#e2a43b';
    }
    this.zoneBannerEl.classList.add('visible');
    this.hudEl.classList.add('has-zone-banner');
    this.zoneBannerTimer = 2.5;

    const zoneGen = ++this.zoneBannerGen;
    if (this.zoneBannerFallbackTimeout !== null) {
      window.clearTimeout(this.zoneBannerFallbackTimeout);
    }
    this.zoneBannerFallbackTimeout = window.setTimeout(() => {
      if (this.zoneBannerGen === zoneGen) {
        this.hideZoneBanner();
      }
      this.zoneBannerFallbackTimeout = null;
    }, 2800);
  }

  public hideZoneBanner(): void {
    this.zoneBannerGen++;
    this.zoneBannerTimer = 0;
    if (this.zoneBannerFallbackTimeout !== null) {
      window.clearTimeout(this.zoneBannerFallbackTimeout);
      this.zoneBannerFallbackTimeout = null;
    }
    this.zoneBannerEl?.classList.remove('visible');
    this.hudEl.classList.remove('has-zone-banner');
  }

  /**
   * Displays a concise upper-center Checkpoint / Event Milestone Banner for 2.6s.
   * Single-slot policy: clears any active zone banner and active toast immediately (zero stacking).
   */
  public showMilestoneBanner(eyebrow: string, title: string, accent = '#34d399'): void {
    if (!this.milestoneBannerEl || (!eyebrow.trim() && !title.trim())) return;
    this.hideZoneBanner();
    // Stash any currently showing toast so it plays cleanly AFTER this milestone fades instead of stacking
    if (
      this.pickupToastTimer > 0 &&
      this.pickupToastEl &&
      this.pickupToastEl.classList.contains('visible') &&
      !this.pendingToastText
    ) {
      this.pendingToastText = this.pickupToastEl.textContent ?? '';
      this.pendingToastKind = this.activeToastKind;
      this.pendingToastDur = Math.min(2.4, Math.max(1.2, this.pickupToastTimer));
    }
    this.pickupToastTimer = 0;
    this.pickupToastEl?.classList.remove('visible');

    if (this.milestoneEyebrowEl) this.milestoneEyebrowEl.textContent = eyebrow.trim();
    if (this.milestoneTitleEl) this.milestoneTitleEl.textContent = title.trim();
    this.milestoneBannerEl.style.setProperty('--ms-accent', accent || '#34d399');
    this.milestoneBannerEl.classList.add('visible');
    this.hudEl.classList.add('has-milestone-banner');
    this.milestoneBannerTimer = 2.6;

    const milestoneGen = ++this.milestoneBannerGen;
    if (this.milestoneBannerFallbackTimeout !== null) {
      window.clearTimeout(this.milestoneBannerFallbackTimeout);
    }
    this.milestoneBannerFallbackTimeout = window.setTimeout(() => {
      if (this.milestoneBannerGen === milestoneGen) {
        this.hideMilestoneBanner();
      }
      this.milestoneBannerFallbackTimeout = null;
    }, 2900);
  }

  public hideMilestoneBanner(): void {
    this.milestoneBannerGen++;
    this.milestoneBannerTimer = 0;
    if (this.milestoneBannerFallbackTimeout !== null) {
      window.clearTimeout(this.milestoneBannerFallbackTimeout);
      this.milestoneBannerFallbackTimeout = null;
    }
    this.milestoneBannerEl?.classList.remove('visible');
    this.hudEl.classList.remove('has-milestone-banner');
  }

  /**
   * Updates the Halo-style 3D Floating On-Screen Objective Waypoint (zero per-frame heap allocations).
   * Strictly clamps projected world objective waypoint pills inside safe screen margins
   * (`top: 68px .. bottom: 112px`, `left: 28px .. right: 28px`) so they NEVER collide with top
   * objective/milestone banners or bottom weapon/touch bars!
   */
  public updateWorldWaypoint(data: WorldWaypointData | null): void;
  public updateWorldWaypoint(
    screenX: number,
    screenY: number,
    inFront: boolean,
    distanceM: number,
    label: string,
    kind: WaypointKind,
    color?: string
  ): void;
  public updateWorldWaypoint(
    screenXOrData: number | WorldWaypointData | null,
    screenY?: number,
    inFront?: boolean,
    distanceM?: number,
    label?: string,
    kind?: WaypointKind,
    color?: string
  ): void {
    if (!this.worldWaypointEl) return;

    if (
      screenXOrData === null ||
      this.currentScreen !== 'playing' ||
      this.cinematicActive ||
      this.hudEditor.isOpen
    ) {
      if (this.lastWpVisible) {
        this.lastWpVisible = false;
        this.worldWaypointEl.classList.remove('visible');
      }
      return;
    }

    let sx: number;
    let sy: number;
    let front: boolean;
    let distM: number;
    let rawLabel: string;
    let wpKind: WaypointKind;
    let wpColor: string;

    if (typeof screenXOrData === 'object') {
      sx = screenXOrData.screenX;
      sy = screenXOrData.screenY;
      front = screenXOrData.inFront;
      distM = screenXOrData.distanceM;
      rawLabel = screenXOrData.label;
      wpKind = screenXOrData.kind;
      wpColor = screenXOrData.color ?? '';
    } else {
      sx = screenXOrData;
      sy = screenY ?? 0;
      front = Boolean(inFront);
      distM = distanceM ?? 0;
      rawLabel = label ?? '';
      wpKind = kind ?? 'terminal';
      wpColor = color ?? '';
    }

    if (!Number.isFinite(sx) || !Number.isFinite(sy)) {
      if (this.lastWpVisible) {
        this.lastWpVisible = false;
        this.worldWaypointEl.classList.remove('visible');
      }
      return;
    }

    if (!this.lastWpVisible) {
      this.lastWpVisible = true;
      this.worldWaypointEl.classList.add('visible');
    }

    const vw = window.innerWidth || 1280;
    const vh = window.innerHeight || 720;
    const touchActive = document.body.classList.contains('touch-active');
    const isCompactPhone = touchActive && vw <= 740;
    const wpHalfW = touchActive ? (isCompactPhone ? 46 : 78) : 102;
    const minX = touchActive
      ? Math.max(Math.round(vw * 0.2) + (isCompactPhone ? 78 : wpHalfW), 232)
      : wpHalfW + 14;
    const rightMargin = touchActive
      ? isCompactPhone
        ? Math.round(vw * 0.37)
        : Math.max(Math.round(vw * 0.34), 286)
      : wpHalfW + 14;
    const maxX = Math.max(minX + 48, vw - rightMargin);
    const hasZoneBanner = this.hudEl.classList.contains('has-zone-banner');
    const hasMilestoneBanner = this.hudEl.classList.contains('has-milestone-banner');
    const hasPickupToast = this.pickupToastTimer > 0;
    const minY = touchActive
      ? hasMilestoneBanner
        ? isCompactPhone
          ? 126
          : 108
        : hasZoneBanner
          ? isCompactPhone
            ? 114
            : 100
          : hasPickupToast
            ? isCompactPhone
              ? 118
              : 96
            : 82
      : hasMilestoneBanner || hasZoneBanner
        ? 92
        : 72;
    const maxY = Math.max(minY + 48, vh - (touchActive ? 154 : 162));
    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;

    let vx = sx - cx;
    let vy = sy - cy;
    if (!front) {
      // Behind camera: Three.js perspective projection inverts X & Y; flip vector back so chevron points accurately!
      vx = -vx;
      vy = -vy;
      if (Math.abs(vx) < 1 && Math.abs(vy) < 1) {
        vy = 1; // Directly behind -> clamp cleanly to bottom center safe margin
      }
    }

    const isOnScreen = front && sx >= minX && sx <= maxX && sy >= minY && sy <= maxY;
    let finalX = sx;
    let finalY = sy;

    if (!isOnScreen) {
      const tx = vx > 0.001 ? (maxX - cx) / vx : vx < -0.001 ? (minX - cx) / vx : 1e6;
      const ty = vy > 0.001 ? (maxY - cy) / vy : vy < -0.001 ? (minY - cy) / vy : 1e6;
      const t = Math.max(0, Math.min(tx, ty));
      finalX = Math.max(minX, Math.min(maxX, cx + vx * t));
      finalY = Math.max(minY, Math.min(maxY, cy + vy * t));
    }

    // Compact 667x375 top-right #hud-core-bar clearance guard (never collide with vitals/weapon card)
    if (isCompactPhone && finalX + wpHalfW > 449 && finalY - 26 < 124) {
      finalY = Math.min(maxY, Math.max(finalY, 150));
    }

    // Desktop top-left circular #minimap-wrap clearance guard (keep waypoint & upward chevron clear below minimap)
    if (!touchActive) {
      const isCompact = vw <= 740 && vh <= 440;
      const isNarrow = vw <= 960 || vh <= 500;
      const minimapRight = isCompact ? 76 : isNarrow ? 86 : 132;
      const minimapBottom = isCompact ? 75 : isNarrow ? 84 : 130;
      if (finalX - wpHalfW < minimapRight + 10 && finalY - 42 < minimapBottom + 8) {
        finalY = Math.min(maxY, Math.max(finalY, minimapBottom + 50));
      }
    }

    const px = Math.round(finalX);
    const py = Math.round(finalY);
    if (px !== this.lastWpX || py !== this.lastWpY) {
      this.lastWpX = px;
      this.lastWpY = py;
      this.worldWaypointEl.style.transform = `translate3d(${px}px, ${py}px, 0) translate(-50%, -50%)`;
    }

    const offscreen = !isOnScreen;
    if (offscreen !== this.lastWpOffscreen) {
      this.lastWpOffscreen = offscreen;
      this.worldWaypointEl.classList.toggle('offscreen', offscreen);
    }

    if (offscreen && this.wpArrowEl) {
      const arrowDeg = Math.round((Math.atan2(vx, -vy) * 180) / Math.PI);
      if (arrowDeg !== this.lastWpArrowDeg) {
        this.lastWpArrowDeg = arrowDeg;
        this.wpArrowEl.style.transform = `translate(-50%, -50%) rotate(${arrowDeg}deg)`;
      }
    }

    const distStr = `${Math.max(0, Math.round(distM))}m`;
    if (this.wpDistEl && distStr !== this.lastWpDistStr) {
      this.lastWpDistStr = distStr;
      this.wpDistEl.textContent = distStr;
    }

    const trimmed = rawLabel.trim();
    const displayLabel = wpKind === 'gate' && trimmed.length > 0 && !trimmed.includes('▸') ? `${trimmed} ▸` : trimmed;
    if (this.wpLabelEl && displayLabel !== this.lastWpLabel) {
      this.lastWpLabel = displayLabel;
      this.wpLabelEl.textContent = displayLabel;
      this.wpLabelEl.style.display = displayLabel ? 'inline-block' : 'none';
    }

    if (wpKind !== this.lastWpKind) {
      if (this.lastWpKind) {
        this.worldWaypointEl.classList.remove(`kind-${this.lastWpKind}`);
      }
      this.lastWpKind = wpKind;
      this.worldWaypointEl.classList.add(`kind-${wpKind}`);
    }

    if (wpColor !== this.lastWpColor) {
      this.lastWpColor = wpColor;
      if (wpColor) {
        this.worldWaypointEl.style.setProperty('--wp-color', wpColor);
      } else {
        this.worldWaypointEl.style.removeProperty('--wp-color');
      }
    }
  }

  /**
   * Synchronizes all tactical HUD keycaps & prompt glyphs cleanly whenever the active input device
   * switches between KB/M (`E`, `H`, `G`, `B`), Gamepad (`X`/`□`, `D↓`, `LB`/`L1`, `D→`), and Touch (`TAP`).
   */
  private syncDynamicInputGlyphs(device: InputDeviceKind): void {
    if (device === this.lastGlyphDevice) return;
    this.lastGlyphDevice = device;

    const isTouch = device === 'touch';
    const isPlayStation = device === 'playstation';
    const isGamepad = device === 'xbox' || device === 'gamepad' || device === 'switch' || isPlayStation;

    const interactGlyph = isTouch ? 'TAP' : isPlayStation ? '□' : isGamepad ? 'X' : 'E';
    const holsterGlyph = isTouch ? 'TAP' : isGamepad ? 'D↓' : 'H';
    const fragGlyph = isTouch ? 'TAP' : isPlayStation ? 'L1' : isGamepad ? 'LB' : 'G';
    const smokeGlyph = isTouch ? 'TAP' : isGamepad ? 'D→' : 'B';

    if (this.interactKeyEl) this.interactKeyEl.textContent = interactGlyph;
    if (this.hudHolsterKey) this.hudHolsterKey.textContent = holsterGlyph;
    if (this.hudFragKey) this.hudFragKey.textContent = fragGlyph;
    if (this.hudSmokeKey) this.hudSmokeKey.textContent = smokeGlyph;
  }

  /**
   * Shows or hides the Contextual Interact Prompt right above center-bottom HUD
   * with exact active device glyphs (`[E]` KB/M, `[X]`/`[□]` Gamepad, `[TAP]` Touch).
   */
  public setInteractPrompt(prompt: InteractPromptState | null): void {
    if (!this.interactPromptEl) return;
    const vis = Boolean(prompt && prompt.label.trim().length > 0);
    if (vis !== this.lastInteractVisible) {
      this.lastInteractVisible = vis;
      this.interactPromptEl.classList.toggle('visible', vis);
      (this.lastInputRef as { setInteractPromptActive?: (active: boolean) => void } | null)?.setInteractPromptActive?.(
        vis
      );
    }
    if (!vis || !prompt) return;

    if (this.lastInputRef) {
      this.syncDynamicInputGlyphs(this.lastInputRef.activeDevice);
    }

    const lbl = prompt.label.trim();
    if (lbl !== this.lastInteractLabel) {
      this.lastInteractLabel = lbl;
      if (this.interactLabelEl) this.interactLabelEl.textContent = lbl;
    }
    if (prompt.kind !== this.lastInteractKind) {
      this.lastInteractKind = prompt.kind;
      this.interactPromptEl.classList.toggle('kind-gate', prompt.kind === 'gate');
      this.interactPromptEl.classList.toggle('kind-terminal', prompt.kind === 'terminal');
    }
  }

  /**
   * Full Gamepad (D-Pad Up/Down/Left/Right + LB/RB + A + Start) & Keyboard navigation on Deploy Menu.
   */
  public handleDeployMenuInput(st: UnifiedInputState): boolean {
    if (this.hudEditor.isOpen) return false;
    const sections: DeployNavSection[] = ['survivor', 'arena', 'mode', 'buffs', 'modules'];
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
      } else if (this.navSection === 'buffs' && GEAR_BUFFS.length > 0) {
        this.navBuffIndex = (this.navBuffIndex + dir + GEAR_BUFFS.length) % GEAR_BUFFS.length;
        this.updateDeployNavHighlight();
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
        const curCard = this.normalizeCardMode(this.selectedMode);
        const idx = Math.max(0, GAME_MODES.findIndex((m) => m.id === curCard));
        const nextIdx = (idx + dir + GAME_MODES.length) % GAME_MODES.length;
        const effectiveMode = this.resolveEffectiveMode(GAME_MODES[nextIdx].id);
        this.setSelectedMode(effectiveMode);
        this.cb.onSelectMode(effectiveMode);
        handled = true;
      } else if (this.navSection === 'buffs' && GEAR_BUFFS.length > 0) {
        const step = dir * 2;
        this.navBuffIndex = (this.navBuffIndex + step + GEAR_BUFFS.length) % GEAR_BUFFS.length;
        this.updateDeployNavHighlight();
        handled = true;
      } else if (this.navSection === 'modules' && this.moduleKeys.length > 0) {
        if (!this.storyOptionsExpanded) {
          this.setStoryOptionsExpanded(true);
        } else {
          this.navModuleIndex = (this.navModuleIndex + dir + this.moduleKeys.length) % this.moduleKeys.length;
          this.setModuleTooltip(this.moduleKeys[this.navModuleIndex]);
          this.updateDeployNavHighlight();
        }
        handled = true;
      }
    }

    if (st.menuConfirm) {
      if (this.navSection === 'buffs' && GEAR_BUFFS[this.navBuffIndex]) {
        this.toggleGearBuff(GEAR_BUFFS[this.navBuffIndex].id, false);
        return true;
      }
      if (this.navSection === 'modules') {
        if (!this.storyOptionsExpanded) {
          this.setStoryOptionsExpanded(true);
          this.updateDeployNavHighlight();
          return true;
        }
        if (this.moduleRows[this.navModuleIndex]) {
          const key = this.moduleKeys[this.navModuleIndex];
          const input = this.moduleRows[this.navModuleIndex].querySelector<HTMLInputElement>('input');
          if (input) {
            input.checked = !input.checked;
            this.updateStoryOptionsCount();
            this.cb.onToggleModule(key, input.checked);
          }
          return true;
        }
      }
      if (!isSurvivorUnlocked(this.selectedSurvivor)) {
        this.refreshSurvivorUnlockUI();
        return true;
      }
      this.cb.onDeploy();
      return true;
    }

    if (st.pauseJustPressed) {
      if (!isSurvivorUnlocked(this.selectedSurvivor)) {
        this.refreshSurvivorUnlockUI();
        return true;
      }
      this.cb.onDeploy();
      return true;
    }

    return handled;
  }

  public setScreen(screen: 'start' | 'deploy' | 'playing' | 'paused'): void {
    this.currentScreen = screen;
    if (this.hudEditor.isOpen && screen === 'playing') {
      this.hudEditor.close(true);
    }
    this.startGate.classList.toggle('visible', screen === 'start');
    if (screen === 'start') {
      for (let i = 0; i < this.startBackdropImgs.length; i++) {
        const img = this.startBackdropImgs[i];
        const src = img.dataset.src;
        if (src && !img.getAttribute('src')) {
          img.setAttribute('src', src);
        }
      }
      this.initStartGateParallax();
    } else {
      this.teardownStartGateParallax();
      for (let i = 0; i < this.startBackdropImgs.length; i++) {
        this.startBackdropImgs[i].removeAttribute('src');
      }
    }
    this.deployMenu.classList.toggle('visible', screen === 'deploy');
    this.hudEl.classList.toggle('visible', screen === 'playing' || screen === 'paused');
    this.pauseModal.classList.toggle('visible', screen === 'paused');
    if (screen === 'paused') {
      this.initPauseModalParallax();
    } else {
      this.teardownPauseModalParallax();
    }
    if (screen === 'deploy') {
      this.refreshSurvivorUnlockUI();
    }
    if (screen !== 'playing') {
      this.setInteractPrompt(null);
      this.updateWorldWaypoint(null);
      this.hideGrenadeDangerIndicator();
      this.setScopeVignette(0);
      this.setLowAmmoHintVisible(false);
      this.hidePickupToast();
      this.hideZoneBanner();
      this.pendingToastText = '';
      this.hudBuffsTimer = 0;
      this.hudBuffs?.classList.add('auto-hidden');
      if (this.lastMedalVisible) {
        this.lastMedalVisible = false;
        this.hudMedalPop?.classList.remove('visible');
      }
    }
    if (screen === 'start' || screen === 'deploy') {
      this.updateCinematic(null);
      this.hideMilestoneBanner();
      this.resetDamageRadar();
      this.lastTrackedWeaponId = '';
      this.lastTrackedAmmoTotal = -1;
    }
    if (screen === 'paused') {
      this.renderCommsArchiveIfDirty();
      // Force telemetry refresh on opening pause
      this.lastFpsStr = '';
      this.lastDc = -1;
      this.lastDcBudget = -1;
      this.lastCntZ = -1;
      this.lastCntH = -1;
      this.lastCnt3w = -1;
    }
  }

  private syncQualityPillLabel(): void {
    if (!this.tcQualityLabel) return;
    const compact = typeof window !== 'undefined' && window.innerWidth <= 960;
    const id = this.currentPreset;
    if (compact) {
      this.tcQualityLabel.textContent =
        id === 'low' ? 'LOW' : id === 'medium' ? 'MED' : id === 'high' ? 'HI' : 'ULT';
    } else {
      this.tcQualityLabel.textContent = this.currentPresetMeta.shortLabel;
    }
  }

  private syncThermalQuickButton(): void {
    if (!this.btnThermalQuick) return;
    const fpsLabel = this.currentFpsCap >= 240 ? 'MAX' : `${this.currentFpsCap} FPS`;
    this.btnThermalQuick.textContent = `${this.currentPresetMeta.shortLabel} · ${fpsLabel}`;
    this.btnThermalQuick.classList.toggle('active', this.currentPreset === 'ultra' || this.currentPreset === 'high');
    this.btnThermalQuick.title = `Graphics: ${this.currentPresetMeta.label} (${fpsLabel}) — click to cycle Low / Medium / High / Ultra`;
  }

  public setPresetUI(preset: ThermalPresetId | string, resolved?: ThermalPreset): void {
    const presetMeta = resolved ?? getThermalPreset(preset, this.isMobileHud);
    this.currentPreset = presetMeta.id;
    this.currentPresetMeta = presetMeta;

    for (let i = 0; i < THERMAL_PRESET_ORDER.length; i++) {
      const tid = THERMAL_PRESET_ORDER[i];
      const btn = this.btnQualityCards[tid];
      if (!btn) continue;
      const active = tid === presetMeta.id;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-checked', active ? 'true' : 'false');
    }

    if (this.uhdGraphicsSub) {
      const shdw = presetMeta.staticShadowCache
        ? `${presetMeta.shadowMapSize}px Cached`
        : `${presetMeta.shadowMapSize}px PCF`;
      const bloom = presetMeta.postFxEnabled ? 'HDR Bloom' : 'No Bloom';
      const coat = presetMeta.wetClearcoatScale > 0 ? 'Wet Coat' : 'Wet PBR';
      this.uhdGraphicsSub.textContent = `${presetMeta.maxDpr.toFixed(2)}× DPR · ${presetMeta.hdriTier.toUpperCase()} IBL · ${shdw} · ${bloom} · ${coat}`;
    }

    if (this.tcQualityBtn) {
      this.tcQualityBtn.classList.remove('tier-low', 'tier-medium', 'tier-high', 'tier-ultra');
      this.tcQualityBtn.classList.add(`tier-${presetMeta.id}`);
      this.tcQualityBtn.title = `Graphics Quality: ${presetMeta.label} (Click to cycle Low / Medium / High / Ultra)`;
    }
    this.syncQualityPillLabel();

    const presetStr = `${presetMeta.shortLabel} ${presetMeta.maxDpr.toFixed(2)}×`;
    this.lastPresetStr = presetStr;
    this.statPreset.textContent = presetStr;

    const dcBudget = this.isMobileHud ? 100 : presetMeta.maxDrawCallsBudget;
    this.lastDcBudget = dcBudget;
    if (this.statDcBudget) {
      this.statDcBudget.textContent = `/${dcBudget}`;
    }

    this.syncThermalQuickButton();
  }

  public setFpsCapUI(fps: number): void {
    const normalized = normalizeFpsCap(fps, this.isMobileHud);
    this.currentFpsCap = normalized;
    this.btnFps45?.classList.toggle('active', normalized === 45);
    this.btnFps60?.classList.toggle('active', normalized === 60);
    this.btnFps120?.classList.toggle('active', normalized === 120);
    this.btnFpsMax?.classList.toggle('active', normalized >= 240);
    this.syncThermalQuickButton();
  }

  public syncPauseTelemetry(
    stats: RendererStats,
    zombieCount: number,
    humanCount: number,
    crossfireKills: number,
    activeDevice: InputDeviceKind
  ): void {
    if (zombieCount !== this.lastCntZ) {
      this.lastCntZ = zombieCount;
      this.cntZombies.textContent = String(zombieCount);
    }
    if (humanCount !== this.lastCntH) {
      this.lastCntH = humanCount;
      this.cntHumans.textContent = String(humanCount);
    }
    if (crossfireKills !== this.lastCnt3w) {
      this.lastCnt3w = crossfireKills;
      this.cntCrossfire.textContent = String(crossfireKills);
    }
    const fpsStr = `${stats.fps} (${stats.workTimeMs.toFixed(1)}ms)`;
    if (fpsStr !== this.lastFpsStr) {
      this.lastFpsStr = fpsStr;
      this.statFps.textContent = fpsStr;
    }
    const dcBudget = stats.isMobileDevice
      ? 100
      : stats.maxDrawCallsBudget || this.currentPresetMeta.maxDrawCallsBudget || 100;
    if (dcBudget !== this.lastDcBudget) {
      this.lastDcBudget = dcBudget;
      if (this.statDcBudget) {
        this.statDcBudget.textContent = `/${dcBudget}`;
      }
      this.lastDc = -1;
    }
    if (stats.drawCalls !== this.lastDc) {
      this.lastDc = stats.drawCalls;
      this.statDc.textContent = String(stats.drawCalls);
      this.statDc.className = stats.drawCalls <= dcBudget ? 'ok' : 'warn';
    }
    const backendStr = stats.backend.startsWith('WebGPU') ? 'WebGPU' : 'WebGL2';
    if (backendStr !== this.lastBackendStr) {
      this.lastBackendStr = backendStr;
      this.statBackend.textContent = backendStr;
    }
    const presetStr = `${this.currentPresetMeta.shortLabel} ${stats.effectiveDpr.toFixed(2)}×`;
    if (presetStr !== this.lastPresetStr) {
      this.lastPresetStr = presetStr;
      this.statPreset.textContent = presetStr;
    }
    const devTag = activeDevice.toUpperCase();
    if (devTag !== this.lastDeviceTag) {
      this.lastDeviceTag = devTag;
      this.pauseDeviceTag.textContent = devTag;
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

  public setAdsSensitivityUI(mult: number): void {
    const clamped = Math.max(0.25, Math.min(1.5, mult));
    if (this.sliderAdsSensitivity) this.sliderAdsSensitivity.value = clamped.toFixed(2);
    if (this.valAdsSensitivity) this.valAdsSensitivity.textContent = `${clamped.toFixed(2)}×`;
  }

  public setOneTapAdsUI(enabled: boolean): void {
    this.oneTapAdsEnabled = enabled;
    if (this.btnOneTapAds) {
      this.btnOneTapAds.textContent = enabled ? '1-TAP ADS: ON' : '1-TAP ADS: OFF';
      this.btnOneTapAds.classList.toggle('active', enabled);
    }
  }

  public setAimAssistUI(level: AimAssistLevel): void {
    this.aimAssistLevel = level;
    this.btnAaOff?.classList.toggle('active', level === 'off');
    this.btnAaStd?.classList.toggle('active', level === 'standard');
    this.btnAaHigh?.classList.toggle('active', level === 'strong');
  }

  public getAimAssistUI(): AimAssistLevel {
    return this.aimAssistLevel;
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

  public setVoiceEnabledUI(enabled: boolean): void {
    this.voiceEnabled = enabled;
    if (this.btnVoiceToggle) {
      this.btnVoiceToggle.textContent = enabled ? 'VOICE: ON' : 'VOICE: OFF';
      this.btnVoiceToggle.classList.toggle('active', enabled);
    }
  }

  public isVoiceEnabled(): boolean {
    return this.voiceEnabled;
  }

  public setNightVisionUI(enabled: boolean): void {
    this.nvgOverlay.classList.toggle('active', enabled);
  }

  /**
   * Drives subtle peripheral darkening around magnified ADS optics (`M4A1` / `Compound Bow`, `0..1`).
   */
  public setScopeVignette(intensity: number): void {
    if (!this.scopeVignette) return;
    const clamped = Math.max(0, Math.min(1, Number.isFinite(intensity) ? intensity : 0));
    const op = clamped.toFixed(2);
    if (op !== this.lastScopeVigOpacity) {
      this.lastScopeVigOpacity = op;
      this.scopeVignette.style.opacity = op;
    }
  }

  private setLowAmmoHintVisible(visible: boolean): void {
    if (visible === this.lastPlayerLowAmmo) return;
    this.lastPlayerLowAmmo = visible;
    this.lowAmmoPillEl?.classList.toggle('visible', visible);
    this.hudEl.classList.toggle('has-low-ammo', visible);
  }

  /**
   * Shows a sleek, concise floating status/pickup toast (`+AMMO`, `+MEDKIT`, `STOWED`, `GRENADE EMPTY`,
   * `TERMINAL HACKED`) right above the bottom HUD core — ALWAYS shown even when voice subtitles are OFF!
   */
  public showPickupToast(
    text: string,
    kind: 'ammo' | 'medkit' | 'supply' | 'warn' | 'tactical' = 'ammo',
    durationSec = 2.0
  ): void {
    if (!this.pickupToastEl) return;
    const trimmed = text.trim();
    if (!trimmed) return;
    const clampedDur = Math.min(2.6, Math.max(0.6, durationSec));
    if (this.milestoneBannerTimer > 0 || this.zoneBannerTimer > 0) {
      this.pendingToastText = trimmed;
      this.pendingToastKind = kind;
      this.pendingToastDur = clampedDur;
      return;
    }
    this.pickupToastEl.textContent = trimmed;
    this.pickupToastEl.className = `pickup-toast kind-${kind} visible`;
    this.activeToastKind = kind;
    this.pickupToastTimer = clampedDur;
  }

  public showStatusToast(
    text: string,
    kind: 'ammo' | 'medkit' | 'supply' | 'warn' | 'tactical' = 'tactical',
    durationSec = 2.4
  ): void {
    this.showPickupToast(text, kind, durationSec);
  }

  public hidePickupToast(): void {
    this.pickupToastTimer = 0;
    this.pickupToastEl?.classList.remove('visible');
  }

  private classifyStatusToastKind(text: string): 'ammo' | 'medkit' | 'supply' | 'warn' | 'tactical' {
    if (
      /\b(?:EMPTY|OUT OF|NO\s+(?:FRAG|SMOKE|GRENADE|GRENADES|AMMO|MEDKIT|MEDKITS|FLARE|FLARES)|CANNOT|BLOCKED|LOW CEILING|DEPLETED|COOLDOWN|LOCKED|STAGE\s+2)\b/i.test(
        text
      )
    ) {
      return 'warn';
    }
    if (/\b(?:MEDKIT|INJECTOR|\+\d+\s*HP|HEAL|TRIAGE|BIO-CHEM|TOXIN)\b/i.test(text)) {
      return 'medkit';
    }
    if (
      /(?:^\+\s*\d*\s*(?:AMMO|ARMORY|ARROWS?|ROUNDS?|SHELLS?)|\b(?:AMMO|ARROWS?|OVERCLOCK|2×|OVERCHARGE)\b)/i.test(text)
    ) {
      return 'ammo';
    }
    if (
      /\b(?:SUPPLY|CACHE|STOWED|HOLSTER|\+22%|SPEED\s+BOOST|OVERDRIVE|TERMINAL\s+HACKED|BREAKER|GATE\s+UNLOCKED|UNLOCKED|RESCUED)\b/i.test(
        text
      )
    ) {
      return 'supply';
    }
    return 'tactical';
  }

  /**
   * Shows a compact translucent radio / intel subtitle pill and logs EVERY narrative transmission
   * into the Pause Modal Comms Archive (deduplicating any leading [TAG] prefixes).
   * Tactical status toasts (ammo full, grenade empty, terminal hacked, holster speed boost, perks, pickups)
   * ALWAYS render cleanly in the floating status toast pill even when voice subtitles are toggled OFF!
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

    const senderBracketMatch = sender.match(/^\[([^\]]+)\]$/);
    if (senderBracketMatch) {
      sender = senderBracketMatch[1].trim();
    }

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

    const upperSender = sender.toUpperCase();
    const isGenericStatusToast =
      !sender ||
      upperSender === 'COMMS' ||
      upperSender === 'STATUS' ||
      upperSender === 'AMMO' ||
      upperSender === 'LOOT' ||
      upperSender === 'TACTICAL' ||
      upperSender === 'HUD';

    // Route ALL player status toasts (ammo full, grenade empty, holster speed boost, supply/medkit, perks, low ceiling)
    // directly to the visible floating status pill so they NEVER get dropped when voice subtitles are OFF!
    if (isGenericStatusToast) {
      const kind = this.classifyStatusToastKind(body);
      const isAmmoGain =
        kind === 'ammo' &&
        /(?:^\+\s*\d*\s*(?:AMMO|ARMORY|ARROWS?|ROUNDS?|SHELLS?)|\bAMMO\s+(?:RESUPPLIED|RESTOCK|PACK|CRATE|REFILL|PICKUP|TOP[\s-]?UP)\b|\+AMMO\b)/i.test(
          body
        );
      const label = isAmmoGain && !body.startsWith('+') ? `+${body.toUpperCase()}` : body.toUpperCase();
      this.showPickupToast(label, kind, Math.min(3.2, Math.max(1.8, duration)));
      return;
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
      // Even with narrative subtitles OFF, surface critical tactical system status alerts (e.g. terminal hacked,
      // breaker online, gate unlocked, ammo full, grenade empty, holster boost, stage-2 alert) via status toast!
      const isCriticalSystemStatus =
        body.length <= 96 &&
        /\b(?:AMMO\s+FULL|GRENADE\s+EMPTY|FRAG\s+EMPTY|SMOKE\s+EMPTY|TERMINAL\s+HACKED|BREAKER\s+(?:ONLINE|RESTORED|ACTIVE)|GATE\s+UNLOCKED|STOWED|HOLSTER|SPEED\s+BOOST|SUPPLY\s+CACHE|OVERCLOCK|OVERDRIVE|2×\s+OVERCHARGE|STAGE\s+2\s+DETECTED)\b/i.test(
          body
        );
      if (isCriticalSystemStatus) {
        this.showPickupToast(body.toUpperCase(), this.classifyStatusToastKind(body), 2.5);
      }
      return;
    }

    const faction = this.resolveRadioFaction(sender);
    if (faction !== this.lastRadioFaction) {
      if (this.lastRadioFaction) {
        this.radioBar.classList.remove(`radio-faction-${this.lastRadioFaction}`);
      }
      this.lastRadioFaction = faction;
      if (faction) {
        this.radioBar.classList.add(`radio-faction-${faction}`);
      }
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

  private resolveRadioFaction(sender: string): '' | 'warden' | 'aegis' | 'voss' | 'pilot' | 'survivor' {
    const upper = sender.toUpperCase();
    if (
      upper.includes('WARDEN') ||
      upper.includes('VANCE') ||
      upper.includes('PURGE') ||
      upper.includes('SWEEP')
    ) {
      return 'warden';
    }
    if (
      upper.includes('AEGIS') ||
      upper.includes('INTERCOM') ||
      upper.includes('SCANNER') ||
      upper.includes('POWER GRID') ||
      upper.includes('WARD 5 SYSTEM') ||
      upper.includes('BIO-HAZARD')
    ) {
      return 'aegis';
    }
    if (
      upper.includes('VOSS') ||
      upper.includes('BIO-DRIVE') ||
      upper.includes('UPLINK') ||
      upper.includes('OVERDRIVE')
    ) {
      return 'voss';
    }
    if (
      upper.includes('PILOT') ||
      upper.includes('EVAC') ||
      upper.includes('MEDEVAC') ||
      upper.includes('TRANSIT')
    ) {
      return 'pilot';
    }
    if (
      upper.includes('MARCUS') ||
      upper.includes('ZERO') ||
      upper.includes('ELENA') ||
      upper.includes('SENTRY') ||
      upper.includes('LEO') ||
      upper.includes('GHOST') ||
      upper.includes('TALIA') ||
      upper.includes('DOC') ||
      upper.includes('JAX') ||
      upper.includes('RHINO') ||
      upper.includes('CLARA') ||
      upper.includes('CATALYST') ||
      upper.includes('REYES') ||
      upper.includes('SURVIVOR')
    ) {
      return 'survivor';
    }
    return '';
  }

  public clearCommsArchive(): void {
    this.commsArchive.length = 0;
    this.commsLogDirty = true;
    this.radioBar.classList.remove('visible');
    if (this.lastRadioFaction) {
      this.radioBar.classList.remove(`radio-faction-${this.lastRadioFaction}`);
      this.lastRadioFaction = '';
    }
    if (this.radioSender) this.radioSender.textContent = '';
    if (this.radioText) this.radioText.textContent = '';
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

  public triggerDamageDirection(worldPos: { x: number; z: number }, kind: DamageMarkerKind = 'bullet'): void {
    const slot = this._fallbackDamageMarkers[this.fallbackDamageWriteIdx];
    this.fallbackDamageWriteIdx = (this.fallbackDamageWriteIdx + 1) % this._fallbackDamageMarkers.length;
    slot.active = true;
    slot.worldX = worldPos.x;
    slot.worldZ = worldPos.z;
    slot.age = 0;
    slot.duration = 1.35;
    slot.kind = kind;
  }

  public resetDamageRadar(): void {
    for (let i = 0; i < this._fallbackDamageMarkers.length; i++) {
      this._fallbackDamageMarkers[i].active = false;
      this._fallbackDamageMarkers[i].age = 0;
    }
    for (let i = 0; i < this.damageWedges.length; i++) {
      const w = this.damageWedges[i];
      if (w.lastOpacity !== '0') {
        w.lastOpacity = '0';
        w.el.style.opacity = '0';
      }
    }
  }

  /**
   * Updates all 4 independent directional wedges of the Halo-style 360° Damage Radar Ring
   * live as the player rotates the camera (`relAngle = Math.atan2(dx, dz) - camYaw`), fading
   * smoothly over `1.35s` and color-coded by damage kind (`bullet`, `acid`, `blast`).
   */
  public updateDamageRadar(
    markers: readonly DamageRadarMarker[] | null | undefined,
    playerPos: { x: number; z: number },
    camYaw: number
  ): void {
    if (this.damageWedges.length === 0) return;

    for (let i = 0; i < this.damageWedges.length; i++) {
      const slot = this.damageWedges[i];
      const m = markers && i < markers.length ? markers[i] : null;
      const dur = m && m.duration > 0 ? m.duration : 1.35;
      const isLive = Boolean(m && m.active && m.age >= 0 && m.age < dur);

      if (!isLive || !m) {
        if (slot.lastOpacity !== '0') {
          slot.lastOpacity = '0';
          slot.el.style.opacity = '0';
        }
        continue;
      }

      const frac = Math.max(0, Math.min(1, 1 - m.age / dur));
      const op = Math.pow(frac, 0.85).toFixed(2);
      if (op !== slot.lastOpacity) {
        slot.lastOpacity = op;
        slot.el.style.opacity = op;
      }

      const kind: DamageMarkerKind = m.kind === 'acid' || m.kind === 'blast' ? m.kind : 'bullet';
      if (kind !== slot.lastKind) {
        slot.el.classList.remove(`kind-${slot.lastKind}`);
        slot.lastKind = kind;
        slot.el.classList.add(`kind-${kind}`);
      }

      const dx = m.worldX - playerPos.x;
      const dz = m.worldZ - playerPos.z;
      if (dx * dx + dz * dz > 0.0004) {
        // Three.js Y-up: forward = (sin(yaw), cos(yaw)), right = (-cos(yaw), sin(yaw))
        // So relAngle = atan2(dx, dz) - camYaw is negative on player's right -> CSS clockwise deg = -relAngle!
        const relAngle = Math.atan2(dx, dz) - camYaw;
        const deg = Math.round((-relAngle * 180) / Math.PI);
        if (deg !== slot.lastDeg) {
          slot.lastDeg = deg;
          slot.el.style.transform = `rotate(${deg}deg)`;
        }
      }
    }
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
      if (this.cinematicActive) {
        this.updateCinematic(null);
      }
      this.updateWorldWaypoint(null);
      this.hideGrenadeDangerIndicator();
      this.setScopeVignette(0);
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

    // 1. Radio subtitle ticker, Pickup toast, District zone banner & Halo milestone banner auto-fade
    if (this.radioTimer > 0) {
      this.radioTimer -= dt;
      if (this.radioTimer <= 0) {
        this.radioTimer = 0;
        this.radioBar.classList.remove('visible');
      }
    }
    if (this.pickupToastTimer > 0) {
      this.pickupToastTimer -= dt;
      if (this.pickupToastTimer <= 0) {
        this.pickupToastTimer = 0;
        this.pickupToastEl?.classList.remove('visible');
      }
    }
    if (this.zoneBannerTimer > 0) {
      this.zoneBannerTimer -= dt;
      if (this.zoneBannerTimer <= 0) {
        this.hideZoneBanner();
      }
    }
    if (this.milestoneBannerTimer > 0) {
      this.milestoneBannerTimer -= dt;
      if (this.milestoneBannerTimer <= 0) {
        this.hideMilestoneBanner();
      }
    }
    if (
      this.pendingToastText &&
      this.milestoneBannerTimer <= 0 &&
      this.zoneBannerTimer <= 0 &&
      this.pickupToastTimer <= 0
    ) {
      const nextText = this.pendingToastText;
      const nextKind = this.pendingToastKind;
      const nextDur = this.pendingToastDur;
      this.pendingToastText = '';
      this.showPickupToast(nextText, nextKind, nextDur);
    }
    if (this.hudBuffsTimer > 0) {
      this.hudBuffsTimer -= dt;
      if (this.hudBuffsTimer <= 0) {
        this.hudBuffsTimer = 0;
        this.hudBuffs?.classList.add('auto-hidden');
      }
    }

    // 2. Objective Pill + Integrated Progress Bar + Helipad LZ Bearing/Distance
    const uplinkActive = Boolean(v.uplinkActive || dirExt.uplinkActive);
    const uplinkTimer = v.uplinkTimer ?? dirExt.uplinkTimer ?? 0;
    const uplinkTotal = Math.max(1, v.uplinkTotal ?? dirExt.uplinkTotal ?? 35);
    const extractionTotal = Math.max(1, v.extractionTotal ?? dirExt.extractionTotal ?? 60);
    const modeStr = v.mode as string;

    const shortObj =
      v.objectiveText && v.objectiveText.length > 0
        ? v.objectiveText
        : uplinkActive
        ? `UPLINK ${Math.ceil(uplinkTimer)}s`
        : v.extractionActive
        ? `EVAC ${Math.ceil(v.extractionTimer)}s`
        : v.mode === 'open_world'
        ? `CONTRACTS ${v.contractsDone ?? 0}/${v.contractsTotal ?? 4} · POIs ${v.poisDiscovered ?? 1}/${v.poisTotal ?? 7}`
        : v.mode === 'endless_siege'
        ? `WAVE ${v.wave}`
        : v.mode === 'crossfire_sandbox'
        ? 'WARZONE'
        : v.mode === 'blackout_containment'
        ? 'BREAKERS'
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

    if (this.hudObjSubpill) {
      const mutName = (v.waveMutatorName ?? '').trim();
      const fpName = (v.flashpointName ?? '').trim();
      const subKind: '' | 'mutator' | 'flashpoint' = mutName
        ? 'mutator'
        : fpName
        ? 'flashpoint'
        : '';
      const subText = mutName ? mutName : fpName ? `★ FLASHPOINT: ${fpName}` : '';
      if (subText !== this.lastObjSubpillText || subKind !== this.lastObjSubpillKind) {
        this.lastObjSubpillText = subText;
        this.lastObjSubpillKind = subKind;
        if (subText) {
          this.hudObjSubpill.textContent = subText;
          this.hudObjSubpill.className = `obj-subpill kind-${subKind}`;
          this.hudObjSubpill.style.display = 'inline-flex';
        } else {
          this.hudObjSubpill.textContent = '';
          this.hudObjSubpill.style.display = 'none';
        }
      }
    }

    if (this.hudMedalPop) {
      const medalText =
        this.currentScreen === 'playing' && !this.cinematicActive ? (v.activeMedal ?? '').trim() : '';
      const medalVisible = medalText.length > 0;
      if (!medalVisible) {
        if (this.lastMedalVisible) {
          this.lastMedalVisible = false;
          this.lastMedalText = '';
          this.hudMedalPop.classList.remove('visible');
        }
      } else {
        const medalColor = v.activeMedalColor || '#38bdf8';
        const comboMult = Math.max(1, Math.round(v.comboMultiplier ?? 1));
        if (
          !this.lastMedalVisible ||
          medalText !== this.lastMedalText ||
          medalColor !== this.lastMedalColor ||
          comboMult !== this.lastMedalCombo
        ) {
          this.lastMedalVisible = true;
          this.lastMedalText = medalText;
          this.lastMedalColor = medalColor;
          this.lastMedalCombo = comboMult;
          this.hudMedalPop.style.setProperty('--medal-color', medalColor);
          if (this.hudMedalLabel) {
            this.hudMedalLabel.textContent = medalText;
          }
          if (this.hudMedalCombo) {
            if (comboMult >= 2) {
              this.hudMedalCombo.textContent = `${comboMult}× COMBO`;
              this.hudMedalCombo.style.display = 'inline-block';
            } else {
              this.hudMedalCombo.textContent = '';
              this.hudMedalCombo.style.display = 'none';
            }
          }
          this.hudMedalPop.classList.add('visible');
        }
      }
    }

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
        (modeStr === 'scavenge_extraction' || modeStr === 'story_escape' || modeStr === 'story_campaign') &&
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
        const cls =
          objStyle === 'evac'
            ? 'obj-progress-fill evac'
            : objStyle === 'uplink'
            ? 'obj-progress-fill uplink'
            : 'obj-progress-fill';
        if (cls !== this.lastObjProgressClass) {
          this.lastObjProgressClass = cls;
          this.hudObjProgressFill.className = cls;
        }
      }
    }

    const lzPos = options?.helipadPos ?? v.helipadPos ?? dirExt.helipadPos;
    const showLzNav = Boolean(
      lzPos &&
        (v.extractionActive ||
          uplinkActive ||
          (modeStr === 'open_world' && (v.contractsDone ?? 0) >= 2) ||
          ((modeStr === 'scavenge_extraction' || modeStr === 'story_escape' || modeStr === 'story_campaign') &&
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

    // 3. Boss Health Bars (hidden when no bosses are active; updates #hud.has-boss-* for zero overlap!)
    this.updateBossBars(options?.bosses ?? factions.getActiveBosses());

    // 4. Bio-Scanner Stage-2 Flash
    const scanActive = player.bioScannerFlash > 0;
    if (scanActive !== this.lastScannerActive) {
      this.lastScannerActive = scanActive;
      this.hudScannerBanner.classList.toggle('active', scanActive);
    }

    // 5. Dirty-checked max-2-entry killfeed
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

    // 6. Pause Telemetry, Dynamic Input Glyphs & Device Controls Legend
    this.syncDynamicInputGlyphs(input.activeDevice);
    if (stats.presetId !== this.currentPreset) {
      this.setPresetUI(stats.presetId);
    }
    if (stats.fpsCap !== this.currentFpsCap) {
      this.setFpsCapUI(stats.fpsCap);
    }
    if (this.currentScreen === 'paused') {
      this.syncPauseTelemetry(stats, zombies.activeCount, humans.activeCount, factions.crossfireKills, input.activeDevice);
    }

    if (input.activeDevice !== this.lastControlsDevice) {
      this.lastControlsDevice = input.activeDevice;
      const p = input.getPromptLabels();
      const isKbm = input.activeDevice === 'kbm';
      const isTouch = input.activeDevice === 'touch';
      const isPs = input.activeDevice === 'playstation';
      const stowKey = isTouch ? 'STOW' : isKbm ? 'H' : 'D↓';
      const fragKey = isTouch ? 'FRAG' : isKbm ? 'G' : isPs ? 'L1' : 'LB';
      const smokeKey = isTouch ? 'SMOKE' : isKbm ? 'B' : 'D→';
      const mapKey = isTouch ? 'MAP' : isKbm ? 'M' : 'VIEW';
      const extraStance = isKbm
        ? '<span><kbd>Z</kbd> Prone</span><span><kbd>Alt/X</kbd> Roll</span><span><kbd>Hold F</kbd> Smash</span>'
        : isTouch
        ? '<span><kbd>Hold CROUCH</kbd> Prone</span><span><kbd>2×CROUCH</kbd> Roll</span><span><kbd>Hold KNIFE</kbd> Smash</span>'
        : '<span><kbd>Hold B</kbd> Prone</span><span><kbd>2×B</kbd> Roll</span><span><kbd>Hold RB</kbd> Smash</span>';
      this.hudControlsBar.innerHTML =
        `<span><kbd>${mapKey}</kbd> World Map</span>` +
        `<span><kbd>${p.fire}</kbd> Fire</span>` +
        `<span><kbd>${p.ads}</kbd> Scope</span>` +
        `<span><kbd>${p.interact}</kbd> Interact</span>` +
        `<span><kbd>${p.reload}</kbd> Reload</span>` +
        `<span><kbd>${stowKey}</kbd> Stow (+22% SPD)</span>` +
        `<span><kbd>${fragKey}</kbd> Frag</span>` +
        `<span><kbd>${smokeKey}</kbd> Smoke</span>` +
        `<span><kbd>${p.melee}</kbd> Melee</span>` +
        extraStance +
        `<span><kbd>${p.perk}</kbd> Perk</span>` +
        `<span><kbd>${p.heal}</kbd> Heal</span>` +
        `<span><kbd>${p.light}</kbd> Light</span>` +
        `<span><kbd>${p.cam}</kbd> Cam</span>` +
        `<span><kbd>${p.pause}</kbd> Pause</span>`;
    }

    // 7. Callsign, Camera Mode & Stance Badges
    const resolvedCam: CameraModeId = (cameraMode as string) === 'fps' ? 'fps' : 'tps';
    this.currentCameraMode = resolvedCam;
    if (player.profile.callsign !== this.lastCallsign) {
      this.lastCallsign = player.profile.callsign;
      this.hudCallsign.textContent = player.profile.callsign;
    }
    const camTag = CAM_SHORT[resolvedCam];
    if (camTag !== this.lastCamShort) {
      this.lastCamShort = camTag;
      this.hudCamBadge.textContent = camTag;
      if (this.tcCamLabel) this.tcCamLabel.textContent = camTag;
      this.btnCamTps?.classList.toggle('active', resolvedCam === 'tps');
      this.btnCamFps?.classList.toggle('active', resolvedCam === 'fps');
    }

    if (this.hudStanceBadge) {
      let stanceText = 'STAND';
      let stanceClass = 'stance-mini';
      if (player.isSliding) {
        stanceText = 'SLIDE';
        stanceClass = 'stance-mini stance-slide';
      } else if (pExt.isDodgeRolling) {
        stanceText = 'ROLL';
        stanceClass = 'stance-mini stance-roll';
      } else if (pExt.isProne) {
        stanceText = 'PRONE';
        stanceClass = 'stance-mini stance-prone';
      } else if (pExt.isInCover) {
        stanceText = 'COVER';
        stanceClass = 'stance-mini stance-cover';
      } else if (pExt.isCrouching || input.state.crouch) {
        stanceText = 'CROUCH';
        stanceClass = 'stance-mini stance-crouch';
      }
      if (stanceText !== this.lastStanceLabel) {
        this.lastStanceLabel = stanceText;
        this.hudStanceBadge.textContent = stanceText;
      }
      if (stanceClass !== this.lastStanceClass) {
        this.lastStanceClass = stanceClass;
        this.hudStanceBadge.className = stanceClass;
      }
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
    const armorRegenOn = Boolean(player.armorRegenActive);
    if (armorRegenOn !== this.lastArmorRegenActive) {
      this.lastArmorRegenActive = armorRegenOn;
      this.barArmor.classList.toggle('regen-active', armorRegenOn);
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

    if (this.hudBuffs) {
      const surgeOn = antVis && player.antigenMeter >= 60;
      const breathOn = player.steadyBreathTimer > 0;
      const biochemOn = player.biochemSurgeTimer > 0;
      const pulseOn = player.tacticalPulseTimer > 0;
      const catalystOn = (pExt.catalystTriageTimer ?? 0) > 0;
      const nvgOn = Boolean(player.nvgActive || pExt.elenaNvgActive);
      const ocRaw = Math.max(v.overclockLevel ?? 0, player.weaponOverclockLevel ?? 0);
      const ocLevel = ocRaw >= 2 ? 2 : ocRaw >= 1 ? 1 : 0;

      let puLabel = v.activePowerUpLabel ?? '';
      let puSecRaw = v.activePowerUpSec ?? 0;
      if (!puLabel) {
        const od = player.overdriveTimer ?? 0;
        const dd = player.doubleDamageTimer ?? 0;
        if (od > 0 && dd > 0) {
          puLabel = '⚡ OVERDRIVE · 🔥 2× DMG';
          puSecRaw = Math.max(od, dd);
        } else if (od > 0) {
          puLabel = '⚡ OVERDRIVE';
          puSecRaw = od;
        } else if (dd > 0) {
          puLabel = '🔥 2× OVERCHARGE';
          puSecRaw = dd;
        }
      }
      const puSecInt = puLabel ? Math.max(1, Math.ceil(puSecRaw)) : 0;

      const mask =
        (surgeOn ? 1 : 0) |
        (breathOn ? 2 : 0) |
        (biochemOn ? 4 : 0) |
        (pulseOn ? 8 : 0) |
        (nvgOn ? 16 : 0) |
        ((ocLevel & 3) << 9) |
        (catalystOn ? 2048 : 0);

      if (
        mask !== this.lastBuffMask ||
        puLabel !== this.lastPowerUpLabel ||
        puSecInt !== this.lastPowerUpSecInt
      ) {
        this.lastBuffMask = mask;
        this.lastPowerUpLabel = puLabel;
        this.lastPowerUpSecInt = puSecInt;
        let html = '';
        if (puLabel && puSecInt > 0) {
          const puCls = puLabel.includes('OVERDRIVE') && !puLabel.includes('2×') ? ' overdrive' : '';
          html += `<span class="buff-pill buff-powerup${puCls}">${escapeHtml(puLabel)} ${puSecInt}s</span>`;
        }
        if (ocLevel === 1) {
          html += '<span class="buff-pill buff-overclock mk2">MK-II OVERCLOCK</span>';
        } else if (ocLevel >= 2) {
          html += '<span class="buff-pill buff-overclock mk3">MK-III OVERCLOCK</span>';
        }
        if (surgeOn) html += '<span class="buff-pill buff-surge">SYMBIOSIS SURGE</span>';
        if (breathOn) html += '<span class="buff-pill buff-breath">STEADY BREATH</span>';
        if (biochemOn) html += '<span class="buff-pill buff-biochem">BIO-CHEM SURGE</span>';
        if (catalystOn) html += '<span class="buff-pill buff-catalyst">CATALYST TRIAGE</span>';
        if (pulseOn) html += '<span class="buff-pill buff-pulse">TACTICAL PULSE</span>';
        if (nvgOn) html += '<span class="buff-pill buff-nvg">NVG VISOR</span>';
        this.hudBuffs.innerHTML = html;
        if (html) {
          this.hudBuffsTimer = puSecInt > 0 ? Math.min(3.0, puSecInt) : 2.6;
          this.hudBuffs.classList.remove('auto-hidden');
        } else {
          this.hudBuffsTimer = 0;
          this.hudBuffs.classList.add('auto-hidden');
        }
      }
    }

    // 9. Holster Status Badge, Weapon Tray, Low-Ammo Guidance Pill, Frag/Smoke Ordnance Cluster & Equipment Counters
    const isHolstered = Boolean(pExt.isHolstered);
    if (isHolstered !== this.lastHolstered) {
      this.lastHolstered = isHolstered;
      this.hudHolsterBadge?.classList.toggle('is-stowed', isHolstered);
      this.hudWeaponTrayEl?.classList.toggle('holstered', isHolstered);
    }

    const fragCount = Math.max(0, Math.round(pExt.fragCount ?? 3));
    if (fragCount !== this.lastFragCount) {
      this.lastFragCount = fragCount;
      if (this.hudFragCount) this.hudFragCount.textContent = `x${fragCount}`;
      this.hudFragSlot?.classList.toggle('empty', fragCount <= 0);
    }

    const smokeCount = Math.max(0, Math.round(pExt.smokeCount ?? 2));
    if (smokeCount !== this.lastSmokeCount) {
      this.lastSmokeCount = smokeCount;
      if (this.hudSmokeCount) this.hudSmokeCount.textContent = `x${smokeCount}`;
      this.hudSmokeSlot?.classList.toggle('empty', smokeCount <= 0);
    }

    const wState = player.currentWeaponState;
    const wSpec = player.currentWeaponSpec;
    const isMeleeWeapon = Boolean(wSpec.isMelee || wSpec.category === 'melee');
    if (wSpec.shortName !== this.lastWeaponName) {
      this.lastWeaponName = wSpec.shortName;
      this.hudWeaponName.textContent = wSpec.shortName;
    }
    const magStr = isMeleeWeapon ? 'MELEE' : String(wState.mag);
    if (magStr !== this.lastMagStr) {
      this.lastMagStr = magStr;
      this.hudMag.textContent = magStr;
    }
    const effMagSize = player.getEffectiveMagSize(wSpec);
    const effMaxReserve = player.getEffectiveMaxReserve(wSpec);
    const isLowMag =
      !isMeleeWeapon &&
      (wState.mag === 0 || (effMagSize > 1 && wState.mag <= Math.max(2, Math.ceil(effMagSize * 0.25))));
    if (isLowMag !== this.lastLowAmmo) {
      this.lastLowAmmo = isLowMag;
      this.hudMag.classList.toggle('low-ammo', isLowMag);
    }
    const reserveStr = isMeleeWeapon ? '∞' : String(wState.reserve);
    if (reserveStr !== this.lastReserveStr) {
      this.lastReserveStr = reserveStr;
      this.hudReserve.textContent = reserveStr;
    }

    const totalAmmoNow = wState.mag + wState.reserve;
    const maxAmmoCapacity = Math.max(1, effMagSize + effMaxReserve);
    const isPlayerLowAmmo =
      !isMeleeWeapon &&
      this.currentScreen === 'playing' &&
      !this.cinematicActive &&
      player.alive &&
      (typeof pExt.isLowAmmo === 'boolean'
        ? pExt.isLowAmmo
        : totalAmmoNow / maxAmmoCapacity < 0.25);
    this.setLowAmmoHintVisible(isPlayerLowAmmo);

    if (this.currentScreen === 'playing' && !this.cinematicActive && player.alive && !isMeleeWeapon) {
      if (
        player.profile.id === this.lastTrackedProfileId &&
        wSpec.id === this.lastTrackedWeaponId &&
        this.lastTrackedAmmoTotal >= 0
      ) {
        const gained = totalAmmoNow - this.lastTrackedAmmoTotal;
        if (gained > 0 && this.pickupToastTimer < 1.5) {
          const unit = wSpec.id === 'compound_bow' ? (gained === 1 ? 'ARROW' : 'ARROWS') : 'AMMO';
          this.showPickupToast(`+${gained} ${unit}`, 'ammo', 1.9);
        }
      }
      this.lastTrackedProfileId = player.profile.id;
      this.lastTrackedWeaponId = wSpec.id;
      this.lastTrackedAmmoTotal = totalAmmoNow;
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

    // 10. Fixed Center Competitive Crosshair, Bow Charge Bar & Hitmarker (strictly dirty-checked!)
    const showCenterReticle = cameraMode === 'fps' || cameraMode === 'tps';
    if (showCenterReticle !== this.lastShowReticle) {
      this.lastShowReticle = showCenterReticle;
      this.reticleEl.style.display = showCenterReticle ? 'block' : 'none';
    }
    const adsHolo = isAds && cameraMode === 'fps';
    if (adsHolo !== this.lastReticleAdsHolo) {
      this.lastReticleAdsHolo = adsHolo;
      this.reticleRing.classList.toggle('ads-holo', adsHolo);
    }
    const adsTps = isAds && cameraMode === 'tps';
    if (adsTps !== this.lastReticleAdsTps) {
      this.lastReticleAdsTps = adsTps;
      this.reticleRing.classList.toggle('ads-tps', adsTps);
    }
    if (player.aimingAtEnemy !== this.lastReticleTargetLock) {
      this.lastReticleTargetLock = player.aimingAtEnemy;
      this.reticleRing.classList.toggle('target-lock', player.aimingAtEnemy);
    }
    const spreadTenths = Math.round(player.crosshairSpread * 110);
    if (spreadTenths !== this.lastSpreadTenths) {
      this.lastSpreadTenths = spreadTenths;
      this.reticleRing.style.setProperty('--spread', `${(spreadTenths * 0.1).toFixed(1)}px`);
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

    // 11. Damage Vignette, Magnified Optic Scope Vignette, Halo 360° Damage Radar, Incoming Frag Indicator & Touch Badges
    const vigOp = Math.min(1, player.damageFlash * 0.85).toFixed(2);
    if (vigOp !== this.lastDamageVigOpacity) {
      this.lastDamageVigOpacity = vigOp;
      this.damageVignette.style.opacity = vigOp;
    }
    const rawScope = options?.scopeIntensity ?? pExt.adsScopeIntensity ?? 0;
    this.setScopeVignette(this.currentScreen === 'playing' && !this.cinematicActive ? rawScope : 0);
    this.updateDamageRadarFromCombat(dt, player, pExt, options);
    this.updateGrenadeDangerIndicator(player, options);

    // Sync Elena NVG micro-label (ordnance/holster badges synced once per frame in main.ts)
    input.touch.setLightLabel(player.profile.id === 'elena');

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

  private hideGrenadeDangerIndicator(): void {
    if (this.lastGrenadeVisible && this.grenadeDangerEl) {
      this.lastGrenadeVisible = false;
      this.grenadeDangerEl.classList.remove('visible', 'critical', 'onscreen');
      this.lastGrenadeCritical = false;
      this.lastGrenadeOnScreen = false;
    }
  }

  /**
   * Projects the nearest live enemy Frag grenade (within 12m) onto screen space / a radial danger ring
   * around the crosshair with a pulsing red `⚠ FRAG 4.2m` distance badge (zero per-frame heap allocations!).
   */
  private updateGrenadeDangerIndicator(player: PlayerController, options?: CombatHUDUpdateOptions): void {
    if (!this.grenadeDangerEl) return;

    const gPos = options?.enemyGrenadePos;
    if (
      !gPos ||
      this.currentScreen !== 'playing' ||
      this.cinematicActive ||
      this.hudEditor.isOpen ||
      !player.alive
    ) {
      this.hideGrenadeDangerIndicator();
      return;
    }

    const dx = gPos.x - player.position.x;
    const dy = gPos.y - player.position.y;
    const dz = gPos.z - player.position.z;
    const distM = Math.hypot(dx, dy, dz);
    if (!Number.isFinite(distM) || distM > 12.0) {
      this.hideGrenadeDangerIndicator();
      return;
    }

    const vw = window.innerWidth || 1280;
    const vh = window.innerHeight || 720;
    const cx = vw * 0.5;
    const cy = vh * 0.5;
    const minX = 48;
    const maxX = Math.max(minX + 16, vw - 48);
    const minY = 72;
    const maxY = Math.max(minY + 16, vh - 118);
    const ringR = Math.min(vw, vh) < 460 ? 68 : 96;

    let finalX = cx;
    let finalY = cy + ringR;
    let arrowDeg = 180;
    let onScreenNear = false;

    const cam = options?.camera;
    if (cam) {
      const isOrtho = Boolean((cam as THREE.OrthographicCamera).isOrthographicCamera);
      this._grenadeCam.copy(gPos).applyMatrix4(cam.matrixWorldInverse);
      const inFront = isOrtho || this._grenadeCam.z < -0.05;
      this._grenadeProj.copy(gPos).project(cam);
      const sx = (this._grenadeProj.x * 0.5 + 0.5) * vw;
      const sy = (-this._grenadeProj.y * 0.5 + 0.5) * vh;

      let vx = sx - cx;
      let vy = sy - cy;
      if (!inFront) {
        vx = -vx;
        vy = -vy;
      }
      const len = Math.hypot(vx, vy);
      if (inFront && len <= ringR * 1.6 && sx >= minX && sx <= maxX && sy >= minY && sy <= maxY) {
        onScreenNear = true;
        finalX = sx;
        finalY = sy;
        arrowDeg = 180;
      } else {
        const dirX = len > 0.5 ? vx / len : 0;
        const dirY = len > 0.5 ? vy / len : 1;
        finalX = Math.max(minX, Math.min(maxX, cx + dirX * ringR));
        finalY = Math.max(minY, Math.min(maxY, cy + dirY * ringR));
        arrowDeg = Math.round((Math.atan2(dirX, -dirY) * 180) / Math.PI);
      }
    } else {
      const fwd = options?.cameraForward ?? player.forward;
      const camYaw = fwd && fwd.x * fwd.x + fwd.z * fwd.z > 0.0001 ? Math.atan2(fwd.x, fwd.z) : player.yaw;
      const relAngle = Math.atan2(dx, dz) - camYaw;
      const screenRad = -relAngle;
      const dirX = Math.sin(screenRad);
      const dirY = -Math.cos(screenRad);
      finalX = Math.max(minX, Math.min(maxX, cx + dirX * ringR));
      finalY = Math.max(minY, Math.min(maxY, cy + dirY * ringR));
      arrowDeg = Math.round((screenRad * 180) / Math.PI);
    }

    if (!this.lastGrenadeVisible) {
      this.lastGrenadeVisible = true;
      this.grenadeDangerEl.classList.add('visible');
    }

    const px = Math.round(finalX);
    const py = Math.round(finalY);
    if (px !== this.lastGrenadeX || py !== this.lastGrenadeY) {
      this.lastGrenadeX = px;
      this.lastGrenadeY = py;
      this.grenadeDangerEl.style.transform = `translate3d(${px}px, ${py}px, 0) translate(-50%, -50%)`;
    }

    if (onScreenNear !== this.lastGrenadeOnScreen) {
      this.lastGrenadeOnScreen = onScreenNear;
      this.grenadeDangerEl.classList.toggle('onscreen', onScreenNear);
    }

    if (this.grenadeDangerArrowEl && arrowDeg !== this.lastGrenadeArrowDeg) {
      this.lastGrenadeArrowDeg = arrowDeg;
      this.grenadeDangerArrowEl.style.transform = `translate(-50%, -50%) rotate(${arrowDeg}deg)`;
    }

    const distTenths = Math.max(0, Math.round(distM * 10));
    if (this.grenadeDangerTextEl && distTenths !== this.lastGrenadeDistTenths) {
      this.lastGrenadeDistTenths = distTenths;
      this.grenadeDangerTextEl.textContent = `FRAG ${(distTenths * 0.1).toFixed(1)}m`;
    }

    const isCritical = distM <= 6.5;
    if (isCritical !== this.lastGrenadeCritical) {
      this.lastGrenadeCritical = isCritical;
      this.grenadeDangerEl.classList.toggle('critical', isCritical);
    }
  }

  private updateBossBars(_bosses: CombatActor[]): void {
    // Boss health bars intentionally hidden in gameplay for a clean modern survival-shooter HUD.
    if (this.bossBarsWrap && this.lastBossContainerVisible) {
      this.lastBossContainerVisible = false;
      this.bossBarsWrap.style.display = 'none';
    }
    if (this.lastBossCount !== 0) {
      this.lastBossCount = 0;
      this.hudEl.classList.remove('has-boss-1', 'has-boss-2');
    }
  }

  private updateDamageRadarFromCombat(
    dt: number,
    player: PlayerController,
    pExt: ExtendedPlayerHUDFields,
    options?: CombatHUDUpdateOptions
  ): void {
    if (this.damageWedges.length === 0) return;

    const fwd = options?.cameraForward ?? player.forward;
    const camYaw =
      fwd && (fwd.x * fwd.x + fwd.z * fwd.z) > 0.0001
        ? Math.atan2(fwd.x, fwd.z)
        : player.yaw;

    if (Array.isArray(pExt.damageMarkers) && pExt.damageMarkers.length > 0) {
      this.updateDamageRadar(pExt.damageMarkers, player.position, camYaw);
      return;
    }

    // Backward-compatible fallback ring buffer if player.damageMarkers isn't wired yet
    if (options?.damageWorldPos && options.damageAgeSec !== undefined) {
      const slot = this._fallbackDamageMarkers[0];
      slot.active = options.damageAgeSec < 1.35;
      slot.worldX = options.damageWorldPos.x;
      slot.worldZ = options.damageWorldPos.z;
      slot.age = Math.max(0, options.damageAgeSec);
      slot.duration = 1.35;
      slot.kind = 'bullet';
    } else if (pExt.lastDamageWorldPos && typeof pExt.lastDamageTime === 'number') {
      if (pExt.lastDamageTime !== this.lastSeenPlayerDamageTime && pExt.hasRecentDamage !== false) {
        this.lastSeenPlayerDamageTime = pExt.lastDamageTime;
        this.triggerDamageDirection(pExt.lastDamageWorldPos, 'bullet');
      }
    }

    for (let i = 0; i < this._fallbackDamageMarkers.length; i++) {
      const m = this._fallbackDamageMarkers[i];
      if (!m.active) continue;
      m.age += dt;
      if (m.age >= m.duration) {
        m.active = false;
      }
    }

    this.updateDamageRadar(this._fallbackDamageMarkers, player.position, camYaw);
  }
}
