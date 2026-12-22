import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { HUMAN_SPECS, ZOMBIE_SPECS } from '../config/enemies';
import storyData from '../data/storyModules.json';
import type { AssetLoader, RiggedActorInstance } from '../engine/AssetLoader';
import type { AudioManager, CinematicStingerKind, VoiceClipId, VoiceRole } from '../engine/AudioManager';
import type { VFXPool } from '../engine/ObjectPool';
import type { ArenaData } from '../world/ArenaTypes';
import { buildRibbedSteelDrumGeometry } from '../world/PropGeometry';
import type { PlayerController } from './PlayerController';

export type CinematicKind = 'chapter_intro' | 'gate_transit' | 'ending_flyout' | 'heli_transit';

export type CinematicVariant =
  | 'ward5_breach'
  | 'chapter_generic'
  | 'convoy_breakout'
  | 'into_the_furnace'
  | 'transit_generic'
  | 'skyhook_extraction'
  | 'heli_transit';

export interface CinematicState {
  active: boolean;
  kind: CinematicKind;
  eyebrow: string;
  title: string;
  subtitle: string;
  dialogueSpeaker: string;
  dialogueLine: string;
  progress: number;
  fadeAlpha: number;
  skippable: boolean;
  /** Dynamic slow-motion time multiplier (1.0 normal, 0.18..0.30 slow-mo). */
  timeScale: number;
  /** Dynamic music intensity driven into AudioManager (0..1). */
  musicIntensity: number;
  /** Full-screen explosion/impact flash opacity (0..1). */
  flashAlpha: number;
  /** CSS color string for the full-screen impact flash overlay. */
  flashColor: string;
  /** Monochrome desaturation filter intensity (0..1, e.g. 0.85 during Skyhook spark freeze). */
  desaturate: number;
  /** Center-upper chapter/ending title card opacity envelope (0..1) so mid-cutscene action stays 100% unobstructed. */
  titleAlpha: number;
  /** Optional tactical camera telemetry label rendered in the top letterbox bar. */
  shotLabel?: string;
}

export interface CinematicSceneContext {
  scene: THREE.Scene;
  player: PlayerController;
  assets: AssetLoader;
  vfx: VFXPool;
  audio: AudioManager;
  getArena?: () => ArenaData;
}

export interface CinematicDebugSnapshot {
  variant: CinematicVariant;
  elapsed: number;
  duration: number;
  stuntActorCount: number;
  chopperControlled: boolean;
  heroControlled: boolean;
}

interface CampaignChapterEntry {
  chapter: number;
  arenaId: string;
  eyebrow: string;
  title: string;
  subtitle: string;
  nextArenaId: string | null;
  introBeats: Array<{ atSec: number; speaker: string; line: string; clipId?: string }>;
  transitionTitle: string;
  transitionSubtitle: string;
  transitionClipId?: string;
  transitionRadio: string;
}

interface CharacterNarrativeEntry {
  displayName: string;
  callsign: string;
  chapterIntros: Record<string, string>;
  midChapterBeats: Record<string, string>;
  epilogues: Record<string, string>;
}

interface StuntActorEntry {
  role: 'sprinter' | 'brute' | 'warden' | 'trooper';
  rigged: RiggedActorInstance;
  basePos: THREE.Vector3;
  vel: THREE.Vector3;
  yaw: number;
  seedPhase: number;
  dead: boolean;
  laserLine?: THREE.Mesh | THREE.Line | null;
}

export type StoryVoiceRole = 'player_male' | 'player_female' | 'aegis' | 'overwatch' | 'soldier' | 'warden';

type VoiceAudioBridge = Omit<AudioManager, 'speakVoiceLine'> & {
  speakVoiceLine?: (
    text: string,
    voiceRole: VoiceRole,
    interrupt?: boolean,
    clipId?: VoiceClipId | string,
    allowCutsceneAntagonist?: boolean
  ) => void;
  stopVoice?: () => void;
  playRadioChirp?: (style?: 'comms' | 'aegis' | 'overwatch') => void;
};

// Cutscene durations (Halo-style tight 6-10s multi-shot pacing)
const CH1_BREACH_DURATION = 8.4;
const GENERIC_INTRO_DURATION = 6.6;
const CONVOY_BREAKOUT_DURATION = 7.0;
const CONVOY_BREAKOUT_MIDPOINT = 3.6;
const INTO_FURNACE_DURATION = 8.2;
const INTO_FURNACE_MIDPOINT = 2.5;
const GENERIC_TRANSIT_DURATION = 5.4;
const GENERIC_TRANSIT_MIDPOINT = 2.4;
const SKYHOOK_DURATION = 9.6;
const HELI_TRANSIT_DURATION = 6.6;

// Hollow UH-60 local coordinates confirmed by @world-floors-hd (#148):
// +Z nose forward (+6.44), -Z tail aft (-10.0), +Y up, +X port / -X starboard open sliding doors
// Hollow cargo aperture: x in [-1.22, +1.22], z in [-1.62, +0.92], y in [1.45, 2.74] (1.29m clear headroom)
const CHOPPER_CARGO_DECK_LOCAL = new THREE.Vector3(0, 1.45, -0.4);
const CHOPPER_FREEZE_CAM_LOCAL = new THREE.Vector3(-3.9, 2.12, -0.5);
const CHOPPER_FREEZE_LOOK_LOCAL = new THREE.Vector3(0.0, 2.12, -0.4);

// Persistent module-level scratch math buffers (ZERO per-frame heap allocations!)
const _camPos = new THREE.Vector3();
const _lookPos = new THREE.Vector3();
const _vfxPos = new THREE.Vector3();
const _vfxVel = new THREE.Vector3();
const _tracerFrom = new THREE.Vector3();
const _tracerTo = new THREE.Vector3();
const _chopperPos = new THREE.Vector3();
const _chopperScale = new THREE.Vector3(1, 1, 1);
const _chopperEuler = new THREE.Euler(0, 0, 0, 'YXZ');
const _chopperQuat = new THREE.Quaternion();
const _chopperMat = new THREE.Matrix4();
const _bayWorldPos = new THREE.Vector3();
const _freezeCamWorld = new THREE.Vector3();
const _freezeLookWorld = new THREE.Vector3();
const _pathCamPt = new THREE.Vector3();
const _pathLookPt = new THREE.Vector3();
const _pathTanA = new THREE.Vector3();
const _pathTanB = new THREE.Vector3();
const _pathCross = new THREE.Vector3();
const _heliPos = new THREE.Vector3();
const _heliFwd = new THREE.Vector3();
const _heliRight = new THREE.Vector3();
const _heliTanA = new THREE.Vector3();
const _heliTanB = new THREE.Vector3();
const _heliCross = new THREE.Vector3();
const _heliCam = new THREE.Vector3();
const _heliLook = new THREE.Vector3();
const _heliMistPos = new THREE.Vector3();

function clamp01(t: number): number {
  return t < 0 ? 0 : t > 1 ? 1 : t;
}

function easeInOutCubic(t: number): number {
  const c = clamp01(t);
  return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) * 0.5;
}

function easeOutCubic(t: number): number {
  const c = clamp01(t);
  return 1 - Math.pow(1 - c, 3);
}

function easeInQuad(t: number): number {
  const c = clamp01(t);
  return c * c;
}

function segmentU(elapsed: number, startSec: number, endSec: number): number {
  return clamp01((elapsed - startSec) / Math.max(0.001, endSec - startSec));
}

function sanitizeSpokenLine(raw: string): string {
  return raw
    .replace(/^\[[^\]]+\]\s*/g, '')
    .replace(/→/g, ' to ')
    .replace(/\/\//g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function normalizeSurvivorClipPrefix(
  survivorId: string
): 'marcus' | 'elena' | 'leo' | 'talia' | 'jax' | 'clara' {
  const lower = survivorId.toLowerCase();
  if (lower === 'elena' || lower === 'leo' || lower === 'talia' || lower === 'jax' || lower === 'clara') {
    return lower;
  }
  return 'marcus';
}

function resolveEndingClipId(endingTitle: string, endingId?: string): VoiceClipId {
  const probe = `${endingId ?? ''} ${endingTitle}`.toUpperCase();
  if (probe.includes('TRUTH') || probe.includes('BROADCAST')) return 'ending_truth';
  if (probe.includes('SCORCH') || probe.includes('PROTOCOL ZERO')) return 'ending_scorched';
  return 'ending_cold';
}

function resolveSurvivorVoiceRole(survivorId: string): StoryVoiceRole {
  return survivorId === 'elena' || survivorId === 'talia' || survivorId === 'clara'
    ? 'player_female'
    : 'player_male';
}

function resolveBeatVoiceRole(speaker: string, survivorId?: string): StoryVoiceRole {
  const upper = speaker.toUpperCase();
  if (upper.includes('VANCE') || upper.includes('WARDEN')) {
    return 'warden';
  }
  if (upper.includes('AEGIS') || upper.includes('INTERCOM') || upper.includes('BIO-SCANNER')) {
    return 'aegis';
  }
  if (upper.includes('PURGE') || upper.includes('SWEEP')) {
    return 'soldier';
  }
  if (
    upper.includes('VOSS') ||
    upper.includes('EVAC') ||
    upper.includes('PILOT') ||
    upper.includes('RADIO') ||
    upper.includes('TRANSIT') ||
    upper.includes('EPILOGUE')
  ) {
    return 'overwatch';
  }
  if (
    upper.includes('ELENA') ||
    upper.includes('SENTRY') ||
    upper.includes('TALIA') ||
    upper.includes('DOC') ||
    upper.includes('CLARA') ||
    upper.includes('CATALYST') ||
    upper.includes('REYES')
  ) {
    return 'player_female';
  }
  if (
    upper.includes('MARCUS') ||
    upper.includes('ZERO') ||
    upper.includes('LEO') ||
    upper.includes('GHOST') ||
    upper.includes('JAX') ||
    upper.includes('RHINO')
  ) {
    return 'player_male';
  }
  return survivorId ? resolveSurvivorVoiceRole(survivorId) : 'overwatch';
}

function getCharacterEntry(survivorId: string): CharacterNarrativeEntry | undefined {
  const narratives =
    (storyData as unknown as { characterNarratives?: Record<string, CharacterNarrativeEntry> })
      .characterNarratives ?? {};
  return narratives[survivorId] ?? narratives.marcus;
}

function getChapterEntry(chapterNum: number, arenaId?: string): CampaignChapterEntry | undefined {
  const chapters = (storyData as unknown as { campaignChapters?: CampaignChapterEntry[] }).campaignChapters ?? [];
  return (
    chapters.find((c) => c.chapter === chapterNum) ??
    (arenaId ? chapters.find((c) => c.arenaId === arenaId) : undefined) ??
    chapters[0]
  );
}

/**
 * Zero-allocation Halo-Style Multi-Shot 3D Story Cutscene Director.
 * Orchestrates 4 kinetic action cutscenes (6–10s each, skippable at any frame, <= 4 temp stunt actors,
 * zero leaks, zero per-frame allocations) directly inside the live 3D arena:
 * 1. Ch1 Opening "BREACH & DROP" (Ward 5, 8.4s)
 * 2. Ch1->Ch2 Transit "CONVOY BREAKOUT" (Ward 5 -> Sector 7, 7.0s)
 * 3. Ch2->Ch3 Transit "INTO THE FURNACE" (Sector 7 -> Sektor-9, 8.2s)
 * 4. Ch3 Finale "SKYHOOK EXTRACTION" (Sektor-9, 9.6s — Halo Infinite spire-leap & cargo-catch homage)
 */
export class CinematicDirector {
  public readonly state: CinematicState = {
    active: false,
    kind: 'chapter_intro',
    eyebrow: '',
    title: '',
    subtitle: '',
    dialogueSpeaker: '',
    dialogueLine: '',
    progress: 0,
    fadeAlpha: 0,
    skippable: true,
    timeScale: 1,
    musicIntensity: 0.4,
    flashAlpha: 0,
    flashColor: '#ffaa33',
    desaturate: 0,
    titleAlpha: 0,
    shotLabel: undefined
  };

  private audio: VoiceAudioBridge | null;
  private ctx: CinematicSceneContext | null = null;
  private activeArena: ArenaData | null = null;
  private variant: CinematicVariant = 'ward5_breach';
  private activeChapter = 1;
  private activeSurvivorId = 'marcus';
  private activeEndingClipId: VoiceClipId = 'ending_cold';
  private activeEndingLine = '';
  private activeEndingSpeaker = 'EVAC-09 PILOT · RADIO';

  private elapsed = 0;
  private duration = CH1_BREACH_DURATION;
  private midpointSec = CONVOY_BREAKOUT_MIDPOINT;
  private visualClock = 0;
  private chopperPulseTimer = 0;
  private emberPulseTimer = 0;
  private shakeAmp = 0;
  private firedEvents = 0;
  private midpointFired = false;
  private awaitingMidpointSwap = false;
  private swapWaitTimer = 0;
  private arenaSwappedDuringCutscene = false;
  private chopperControlled = false;
  private heroControlled = false;

  private beat1Speaker = '';
  private beat1Line = '';
  private beat1VoiceRole: StoryVoiceRole = 'overwatch';
  private beat1ClipId: string | undefined = undefined;
  private beat2Speaker = '';
  private beat2Line = '';
  private beat2VoiceRole: StoryVoiceRole = 'player_male';
  private beat2ClipId: string | undefined = undefined;

  private onMidpointSwapCb: (() => void | Promise<ArenaData | void>) | null = null;
  private onCompleteCb: (() => void) | null = null;

  // Stunt cast & temporary cutscene prop management (max 3-4 actors, 100% disposed on end/skip/cancel!)
  private stuntSessionSeq = 0;
  private readonly stuntGroup = new THREE.Group();
  private readonly stuntActors: StuntActorEntry[] = [];
  private readonly stuntProps: THREE.Object3D[] = [];
  private readonly stuntTextures: THREE.Texture[] = [];
  private fuelDrumProp: THREE.Mesh | null = null;

  // Saved exact snapshots of hero & chopper so end/skip/cancel ALWAYS restores 100% cleanly
  private heroSnapshotValid = false;
  private readonly savedHeroPos = new THREE.Vector3();
  private readonly savedHeroRot = new THREE.Euler();
  private readonly savedHeroScale = new THREE.Vector3(1, 1, 1);
  private savedHeroVisible = true;
  private savedHeroAction = 'idle';
  private readonly savedHeroModelPos = new THREE.Vector3();
  private readonly savedHeroModelRot = new THREE.Euler();

  private chopperSnapshotValid = false;
  private chopperSnapshotArena: ArenaData | null = null;
  private readonly savedChopperPos = new THREE.Vector3();
  private readonly savedChopperRot = new THREE.Euler();
  private readonly savedChopperScale = new THREE.Vector3(1, 1, 1);
  private savedChopperVisible = false;
  private savedSpotlightRotZ = 0;
  private savedStrobeOpacity = 1;

  // Live-actor suppression sphere (keeps random combat enemies out of dramatic close-ups like Vance reveal)
  private suppressLiveCenter = new THREE.Vector3();
  private suppressLiveRadius = 0;

  // Continuous Single-Shot Follow-Path splines (Blender Follow-Path + Track-To equivalent, zero per-frame alloc!)
  private activeCamPath: THREE.CatmullRomCurve3 | null = null;
  private activeLookPath: THREE.CatmullRomCurve3 | null = null;

  // Playable UH-60 Black Hawk fast-transit flight state (zero per-frame alloc during flight!)
  private heliFlightPath: THREE.CatmullRomCurve3 | null = null;
  private heliGetGroundHeight: ((x: number, z: number) => number) | null = null;
  private heliOnProgress: ((worldPos: THREE.Vector3, t01: number) => void) | null = null;
  private readonly heliFromPad = new THREE.Vector3();
  private readonly heliToPad = new THREE.Vector3();
  private heliFromGroundY = 0;
  private heliToGroundY = 0;
  private heliChordYaw = 0;
  private heliCurYaw = 0;
  private heliWashTimer = 0;
  private heliFromLabel = '';
  private heliToLabel = '';

  constructor(audio?: AudioManager, sceneCtx?: CinematicSceneContext) {
    this.audio = (audio as unknown as VoiceAudioBridge | undefined) ?? null;
    this.stuntGroup.name = 'Cinematic_StuntStage';
    if (sceneCtx) {
      this.setSceneContext(sceneCtx);
    }
  }

  public setSceneContext(sceneCtx: CinematicSceneContext): void {
    this.ctx = sceneCtx;
    this.audio = sceneCtx.audio as unknown as VoiceAudioBridge;
  }

  public setArena(arena: ArenaData): void {
    this.activeArena = arena;
  }

  public isActive(): boolean {
    return this.state.active;
  }

  public getState(): CinematicState {
    return this.state;
  }

  public isChopperUnderCutsceneControl(): boolean {
    return this.state.active && this.chopperControlled;
  }

  public getActiveChopperWorldPosition(out: THREE.Vector3): THREE.Vector3 | null {
    if (!this.state.active || !this.chopperControlled) return null;
    const ch = (this.activeArena ?? this.ctx?.getArena?.())?.chopper?.group;
    if (!ch) return null;
    return out.copy(ch.position);
  }

  public isHeroUnderCutsceneControl(): boolean {
    return this.state.active && this.heroControlled;
  }

  public getStuntActorCount(): number {
    return this.stuntActors.length;
  }

  public getDebugSnapshot(): CinematicDebugSnapshot {
    return {
      variant: this.variant,
      elapsed: Number(this.elapsed.toFixed(3)),
      duration: Number(this.duration.toFixed(3)),
      stuntActorCount: this.stuntActors.length,
      chopperControlled: this.chopperControlled,
      heroControlled: this.heroControlled
    };
  }

  /**
   * Copies the active live-actor suppression center into `out` and returns the suppression radius (> 0 if active).
   */
  public getLiveActorSuppressionSphere(out: THREE.Vector3): number {
    if (!this.state.active || this.suppressLiveRadius <= 0) return 0;
    out.copy(this.suppressLiveCenter);
    return this.suppressLiveRadius;
  }

  private fireOnce(bit: number): boolean {
    const mask = 1 << bit;
    if ((this.firedEvents & mask) !== 0) return false;
    this.firedEvents |= mask;
    return true;
  }

  private addShake(amp: number): void {
    if (amp > this.shakeAmp) {
      this.shakeAmp = amp;
    }
  }

  private playStinger(kind: CinematicStingerKind): void {
    this.audio?.playCinematicStinger?.(kind);
  }

  private playCutsceneWeaponShot(
    weaponId: 'm4a1' | 'benelli_m4',
    volumeScale: number,
    sourcePos?: THREE.Vector3
  ): void {
    const aud = this.ctx?.audio;
    if (!aud) return;
    const prev = aud.combatAudioEnabled;
    aud.combatAudioEnabled = true;
    try {
      aud.playWeaponFire(weaponId, volumeScale, sourcePos);
    } finally {
      aud.combatAudioEnabled = prev;
    }
  }

  private speakBeat(
    line: string,
    role: StoryVoiceRole,
    interrupt = true,
    clipId?: string,
    allowCutsceneAntagonist = false
  ): void {
    const clean = sanitizeSpokenLine(line);
    if (!clean && !clipId) return;
    if (clipId && allowCutsceneAntagonist && this.audio?.playVoiceClip) {
      void this.audio.playVoiceClip(clipId as VoiceClipId, {
        interrupt,
        allowCutsceneAntagonist: true
      });
      return;
    }
    this.audio?.speakVoiceLine?.(clean, role as VoiceRole, interrupt, clipId, allowCutsceneAntagonist);
  }

  private stopVoice(): void {
    this.audio?.stopVoice?.();
  }

  private clearVisualState(progressValue = 0): void {
    this.state.active = false;
    this.state.fadeAlpha = 0;
    this.state.flashAlpha = 0;
    this.state.flashColor = '#ffaa33';
    this.state.desaturate = 0;
    this.state.titleAlpha = 0;
    this.state.timeScale = 1;
    this.state.musicIntensity = 0.25;
    this.state.shotLabel = undefined;
    this.state.progress = progressValue;
    this.state.eyebrow = '';
    this.state.title = '';
    this.state.subtitle = '';
    this.state.dialogueSpeaker = '';
    this.state.dialogueLine = '';
    this.chopperControlled = false;
    this.heroControlled = false;
    this.suppressLiveRadius = 0;
    this.activeCamPath = null;
    this.activeLookPath = null;
    this.heliFlightPath = null;
    this.heliGetGroundHeight = null;
    this.heliOnProgress = null;
  }

  private captureSnapshots(arena: ArenaData): void {
    const player = this.ctx?.player;
    const rig = player?.rigged;
    if (rig && !this.heroSnapshotValid) {
      this.heroSnapshotValid = true;
      this.savedHeroPos.copy(rig.root.position);
      this.savedHeroRot.copy(rig.root.rotation);
      this.savedHeroScale.copy(rig.root.scale);
      this.savedHeroVisible = rig.root.visible;
      this.savedHeroAction = rig.currentActionName || 'idle';
      this.savedHeroModelPos.copy(rig.model.position);
      this.savedHeroModelRot.copy(rig.model.rotation);
      // Pause LayeredAnimController actions while cutscene drives single-track choreography cleanly
      rig.mixer.stopAllAction();
      rig.activeAction = null;
    }

    if (arena?.chopper && !this.chopperSnapshotValid) {
      this.chopperSnapshotValid = true;
      this.chopperSnapshotArena = arena;
      this.savedChopperPos.copy(arena.chopper.group.position);
      this.savedChopperRot.copy(arena.chopper.group.rotation);
      this.savedChopperScale.copy(arena.chopper.group.scale);
      this.savedChopperVisible = arena.chopper.group.visible;
      this.savedSpotlightRotZ = arena.chopper.spotlightCone.rotation.z;
      this.savedStrobeOpacity = arena.chopper.strobeMat.opacity;
    }
  }

  private refreshHeroBaselineToLivePlayer(): void {
    const player = this.ctx?.player;
    const rig = player?.rigged;
    if (!player || !rig) return;
    this.heroSnapshotValid = true;
    this.savedHeroPos.copy(player.position);
    this.savedHeroRot.set(0, player.yaw, 0);
    this.savedHeroScale.set(1, 1, 1);
    this.savedHeroAction = 'idle';
  }

  private restoreSnapshots(useLivePlayerPose: boolean): void {
    const player = this.ctx?.player;
    const assets = this.ctx?.assets;
    const rig = player?.rigged;

    if (this.heroSnapshotValid && rig) {
      assets?.restorePreAimPose(rig);
      rig.model.position.copy(this.savedHeroModelPos);
      rig.model.rotation.copy(this.savedHeroModelRot);
      rig.root.scale.copy(this.savedHeroScale);
      if (useLivePlayerPose && player) {
        rig.root.position.copy(player.position);
        rig.root.rotation.set(0, player.yaw, 0);
      } else {
        rig.root.position.copy(this.savedHeroPos);
        rig.root.rotation.copy(this.savedHeroRot);
      }
      rig.root.visible = this.savedHeroVisible;
      rig.isDeadAnim = false;
      rig.mixer.stopAllAction();
      rig.activeAction = null;
      if (rig.layeredAnim) {
        rig.layeredAnim.resumeAll();
        rig.layeredAnim.update(0.016, 0, false, false, false, false, 0, 0, false);
      } else {
        rig.playAction('idle', 0.05, false, true);
      }
      rig.mixer.update(0.016);
      this.heroSnapshotValid = false;
    }

    if (this.chopperSnapshotValid && this.chopperSnapshotArena) {
      const ch = this.chopperSnapshotArena.chopper;
      if (ch?.group) {
        ch.group.position.copy(this.savedChopperPos);
        ch.group.rotation.copy(this.savedChopperRot);
        ch.group.scale.copy(this.savedChopperScale);
        ch.group.visible = this.savedChopperVisible;
        ch.spotlightCone.rotation.z = this.savedSpotlightRotZ;
        ch.strobeMat.opacity = this.savedStrobeOpacity;
      }
      this.chopperSnapshotValid = false;
      this.chopperSnapshotArena = null;
    }
  }

  private disposeStuntCast(): void {
    // Invalidate any in-flight async GLB stunt actor loads immediately
    this.stuntSessionSeq++;
    const assets = this.ctx?.assets;

    for (let i = 0; i < this.stuntActors.length; i++) {
      const entry = this.stuntActors[i];
      entry.rigged.mixer.stopAllAction();
      entry.rigged.mixer.uncacheRoot(entry.rigged.root);
      if (entry.rigged.root.parent) {
        entry.rigged.root.parent.remove(entry.rigged.root);
      }
      if (entry.laserLine) {
        if (entry.laserLine.parent) entry.laserLine.parent.remove(entry.laserLine);
        if (!entry.laserLine.geometry.userData?.sharedGeometry) {
          entry.laserLine.geometry.dispose();
        }
        const lm = entry.laserLine.material as THREE.Material;
        if (lm && !lm.userData?.sharedMaterial) {
          lm.dispose();
        }
      }
      assets?.disposeObjectHierarchy(entry.rigged.root);
    }
    this.stuntActors.length = 0;

    for (let i = 0; i < this.stuntProps.length; i++) {
      const prop = this.stuntProps[i];
      if (prop.parent) prop.parent.remove(prop);
      prop.traverse((child) => {
        const mesh = child as THREE.Mesh;
        if (mesh.geometry && !mesh.geometry.userData?.sharedGeometry) {
          mesh.geometry.dispose();
        }
        if (mesh.material) {
          const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
          for (let m = 0; m < mats.length; m++) {
            if (!mats[m].userData?.sharedMaterial) {
              mats[m].dispose();
            }
          }
        }
      });
    }
    this.stuntProps.length = 0;
    for (let i = 0; i < this.stuntTextures.length; i++) {
      this.stuntTextures[i].dispose();
    }
    this.stuntTextures.length = 0;
    this.fuelDrumProp = null;

    if (this.stuntGroup.parent) {
      this.stuntGroup.parent.remove(this.stuntGroup);
    }
  }

  private ensureStuntGroupAttached(): void {
    const scene = this.ctx?.scene;
    if (scene && this.stuntGroup.parent !== scene) {
      scene.add(this.stuntGroup);
    }
  }

  private async spawnStuntZombie(
    sessionId: number,
    kind: 'sprinter' | 'brute',
    x: number,
    y: number,
    z: number,
    yaw: number,
    initialAnim: string,
    seedPhase: number
  ): Promise<void> {
    const assets = this.ctx?.assets;
    if (!assets || !this.ctx?.scene) return;
    const spec = kind === 'brute' ? ZOMBIE_SPECS.brute : ZOMBIE_SPECS.sprinter;
    try {
      const gltf = await assets.loadGLTF(spec.modelUrl);
      if (sessionId !== this.stuntSessionSeq || !this.state.active || this.stuntActors.length >= 4) {
        return;
      }
      const rigged = assets.instantiateRiggedActor(gltf, {
        tint: spec.bodyTint,
        emissive: 0x000000,
        emissiveIntensity: 0,
        scale: spec.scale,
        castShadow: false,
        isZombie: true,
        archetype: kind === 'brute' ? 'mutant' : 'zombie',
        shareMaterials: true,
        stripTinySubmeshes: true,
        modelUrl: spec.modelUrl
      });
      assets.decorateZombie(rigged, spec);
      rigged.root.position.set(x, y, z);
      rigged.root.rotation.set(0, yaw, 0);
      rigged.playAction(initialAnim, 0.05, false, true);
      rigged.mixer.update(0.016);
      assets.applyZombieHunchPose(rigged, spec.id, this.visualClock, seedPhase, 0);

      this.ensureStuntGroupAttached();
      this.stuntGroup.add(rigged.root);
      this.stuntActors.push({
        role: kind,
        rigged,
        basePos: new THREE.Vector3(x, y, z),
        vel: new THREE.Vector3(),
        yaw,
        seedPhase,
        dead: false
      });
    } catch {
      // Non-fatal: cutscene still runs cleanly if a GLB fails to load
    }
  }

  private async spawnStuntHuman(
    sessionId: number,
    kind: 'warden' | 'trooper',
    x: number,
    y: number,
    z: number,
    yaw: number,
    initialAnim: string
  ): Promise<void> {
    const assets = this.ctx?.assets;
    if (!assets || !this.ctx?.scene) return;
    const spec = kind === 'warden' ? HUMAN_SPECS.warden : HUMAN_SPECS.trooper;
    try {
      const gltf = await assets.loadGLTF(spec.modelUrl);
      if (sessionId !== this.stuntSessionSeq || !this.state.active || this.stuntActors.length >= 4) {
        return;
      }
      const rigged = assets.instantiateRiggedActor(gltf, {
        tint: spec.armorTint,
        scale: spec.scale,
        castShadow: false,
        archetype: 'human',
        shareMaterials: true,
        preserveOriginalTextures: kind === 'warden',
        stripTinySubmeshes: kind !== 'warden',
        modelUrl: spec.modelUrl
      });
      const deco = assets.decorateHumanEnemy(rigged, spec);
      if (kind === 'warden') {
        assets.setWardenVentOverheat(rigged, true);
      }
      rigged.root.position.set(x, y, z);
      rigged.root.rotation.set(0, yaw, 0);
      rigged.playAction(initialAnim, 0.05, false, true);
      rigged.mixer.update(0.016);
      assets.applyTacticalAimPose(rigged, 0, 0, false);

      this.ensureStuntGroupAttached();
      this.stuntGroup.add(rigged.root);
      this.stuntActors.push({
        role: kind,
        rigged,
        basePos: new THREE.Vector3(x, y, z),
        vel: new THREE.Vector3(),
        yaw,
        seedPhase: 0,
        dead: false,
        laserLine: deco.laserLine ?? null
      });
    } catch {
      // Non-fatal
    }
  }

  private createWeatheredRedBarrelTexture(): THREE.CanvasTexture | null {
    if (typeof document === 'undefined') return null;
    const canvas = document.createElement('canvas');
    canvas.width = 256;
    canvas.height = 256;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;

    // Matte weathered crimson industrial steel base gradient
    const grad = ctx.createLinearGradient(0, 0, 0, 256);
    grad.addColorStop(0.0, '#5a1611');
    grad.addColorStop(0.12, '#8b2119');
    grad.addColorStop(0.45, '#9d271d');
    grad.addColorStop(0.55, '#862018');
    grad.addColorStop(0.88, '#6e1913');
    grad.addColorStop(1.0, '#44110d');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 256, 256);

    // Horizontal grime streaks & metallic wear along rolling ribs (y ~ 33% & 67%)
    ctx.fillStyle = 'rgba(28, 18, 16, 0.34)';
    ctx.fillRect(0, 0, 256, 18);
    ctx.fillRect(0, 236, 256, 20);
    ctx.fillStyle = 'rgba(185, 192, 198, 0.24)';
    ctx.fillRect(0, 78, 256, 7);
    ctx.fillRect(0, 170, 256, 7);

    // Center weathered yellow-black caution hazard band
    ctx.fillStyle = '#c8941e';
    ctx.fillRect(0, 112, 256, 30);
    ctx.fillStyle = '#181a1d';
    for (let sx = -32; sx < 288; sx += 28) {
      ctx.beginPath();
      ctx.moveTo(sx, 142);
      ctx.lineTo(sx + 14, 142);
      ctx.lineTo(sx + 28, 112);
      ctx.lineTo(sx + 14, 112);
      ctx.closePath();
      ctx.fill();
    }

    // Subtle deterministic rust/scuff mottling (zero text!)
    for (let i = 0; i < 95; i++) {
      const px = ((i * 73) % 251);
      const py = ((i * 137) % 247);
      const w = 6 + (i % 14);
      const h = 2 + (i % 5);
      ctx.fillStyle = i % 3 === 0 ? 'rgba(62, 28, 14, 0.32)' : 'rgba(18, 14, 14, 0.24)';
      ctx.fillRect(px, py, w, h);
    }

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.needsUpdate = true;
    this.stuntTextures.push(tex);
    return tex;
  }

  private createIndustrialDeckTexture(): THREE.CanvasTexture | null {
    if (typeof document === 'undefined') return null;
    const canvas = document.createElement('canvas');
    canvas.width = 256;
    canvas.height = 256;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;

    ctx.fillStyle = '#31373f';
    ctx.fillRect(0, 0, 256, 256);

    // Steel plate seam grid + riveted anti-slip industrial grating lines
    ctx.strokeStyle = 'rgba(15, 19, 24, 0.55)';
    ctx.lineWidth = 3;
    for (let p = 0; p < 256; p += 64) {
      ctx.beginPath();
      ctx.moveTo(p, 0);
      ctx.lineTo(p, 256);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, p);
      ctx.lineTo(256, p);
      ctx.stroke();
    }
    ctx.strokeStyle = 'rgba(120, 134, 148, 0.16)';
    ctx.lineWidth = 1;
    for (let p = 8; p < 256; p += 16) {
      ctx.beginPath();
      ctx.moveTo(p, 0);
      ctx.lineTo(p, 256);
      ctx.stroke();
    }
    // Scorched oil & rust patches
    for (let i = 0; i < 60; i++) {
      const x = (i * 53) % 240;
      const y = (i * 97) % 240;
      ctx.fillStyle = i % 2 === 0 ? 'rgba(16, 18, 22, 0.28)' : 'rgba(92, 52, 26, 0.22)';
      ctx.fillRect(x, y, 10 + (i % 18), 8 + (i % 12));
    }

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(5, 2);
    tex.needsUpdate = true;
    this.stuntTextures.push(tex);
    return tex;
  }

  private createCautionStripeTexture(): THREE.CanvasTexture | null {
    if (typeof document === 'undefined') return null;
    const canvas = document.createElement('canvas');
    canvas.width = 128;
    canvas.height = 128;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;

    ctx.fillStyle = '#d9a11e';
    ctx.fillRect(0, 0, 128, 128);
    ctx.fillStyle = '#17191d';
    for (let s = -128; s < 256; s += 32) {
      ctx.beginPath();
      ctx.moveTo(s, 128);
      ctx.lineTo(s + 16, 128);
      ctx.lineTo(s + 80, 0);
      ctx.lineTo(s + 64, 0);
      ctx.closePath();
      ctx.fill();
    }
    // Slight industrial grime overlay
    ctx.fillStyle = 'rgba(20, 16, 12, 0.16)';
    for (let i = 0; i < 24; i++) {
      ctx.fillRect((i * 37) % 120, (i * 59) % 120, 12, 6);
    }

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(8, 1);
    tex.needsUpdate = true;
    this.stuntTextures.push(tex);
    return tex;
  }

  private spawnCutsceneFuelDrum(x: number, y: number, z: number): void {
    this.ensureStuntGroupAttached();
    const geom = buildRibbedSteelDrumGeometry(0.41, 1.14);
    const barrelTex = this.createWeatheredRedBarrelTexture();
    const mat = new THREE.MeshStandardMaterial({
      color: barrelTex ? 0xffffff : 0x9e251b,
      map: barrelTex ?? undefined,
      emissive: 0x260804,
      emissiveIntensity: 0.25,
      roughness: 0.62,
      metalness: 0.42
    });
    const drum = new THREE.Mesh(geom, mat);
    drum.position.set(x, y, z);
    drum.name = 'Cinematic_VolatileFuelDrum';
    this.stuntGroup.add(drum);
    this.stuntProps.push(drum);
    this.fuelDrumProp = drum;
  }

  private spawnSkyhookCraneGantry(hx: number, hz: number): void {
    this.ensureStuntGroupAttached();
    // 2 merged industrial meshes (weathered grated steel gantry + yellow-black caution edge trim, 100% disposed on end/skip!)
    // Deck spans x = [hx - 21.4, hx - 3.0] (top surface y = 13.50), open at eastern leap lip (x = hx - 3.0)
    const cx = hx - 12.2;
    const topY = 13.5;

    const addBoxPart = (
      list: THREE.BufferGeometry[],
      w: number,
      h: number,
      d: number,
      px: number,
      py: number,
      pz: number,
      rz = 0
    ): void => {
      const g = new THREE.BoxGeometry(w, h, d);
      if (rz !== 0) g.rotateZ(rz);
      g.translate(px, py, pz);
      list.push(g);
    };

    const steelParts: THREE.BufferGeometry[] = [];
    // Main grated steel walkway deck slab (top strictly at y = 13.50)
    addBoxPart(steelParts, 18.4, 0.34, 3.4, cx, topY - 0.17, hz);
    // Twin heavy longitudinal underside I-beam girders (North & South)
    for (const side of [-1, 1]) {
      const gz = hz + side * 1.44;
      addBoxPart(steelParts, 18.4, 0.68, 0.22, cx, topY - 0.68, gz); // Web
      addBoxPart(steelParts, 18.4, 0.12, 0.46, cx, topY - 1.04, gz); // Bottom flange
      // Raised steel toe-kick plate along walkway edge (stops 0.8m before eastern jump lip)
      addBoxPart(steelParts, 17.5, 0.18, 0.08, cx - 0.42, topY + 0.09, hz + side * 1.64);
      // Double horizontal tubular guardrails (open over last 1.6m at eastern leap edge!)
      addBoxPart(steelParts, 16.6, 0.065, 0.065, cx - 0.85, topY + 1.02, hz + side * 1.64);
      addBoxPart(steelParts, 16.6, 0.055, 0.055, cx - 0.85, topY + 0.54, hz + side * 1.64);
      // Vertical guardrail stanchions every 2.4m along North & South edges
      for (let px = hx - 21.0; px <= hx - 4.8; px += 2.35) {
        addBoxPart(steelParts, 0.08, 1.08, 0.08, px, topY + 0.54, hz + side * 1.64);
      }
    }
    // 7 transverse underside steel cross-braces + heavy end bulkhead rib
    for (let bx = hx - 20.6; bx <= hx - 3.2; bx += 2.88) {
      addBoxPart(steelParts, 0.24, 0.52, 3.1, bx, topY - 0.62, hz);
    }
    // Angled underside crane truss struts anchoring deck toward factory superstructure
    addBoxPart(steelParts, 3.2, 0.22, 0.22, hx - 18.5, topY - 1.55, hz - 1.38, 0.52);
    addBoxPart(steelParts, 3.2, 0.22, 0.22, hx - 18.5, topY - 1.55, hz + 1.38, 0.52);
    addBoxPart(steelParts, 3.2, 0.22, 0.22, hx - 11.5, topY - 1.55, hz - 1.38, 0.52);
    addBoxPart(steelParts, 3.2, 0.22, 0.22, hx - 11.5, topY - 1.55, hz + 1.38, 0.52);

    const mergedSteel = mergeGeometries(steelParts, false);
    for (let i = 0; i < steelParts.length; i++) steelParts[i].dispose();

    const deckTex = this.createIndustrialDeckTexture();
    const steelMat = new THREE.MeshStandardMaterial({
      color: deckTex ? 0xd8dfe6 : 0x353c45,
      map: deckTex ?? undefined,
      emissive: 0x261005,
      emissiveIntensity: 0.26,
      roughness: 0.72,
      metalness: 0.62
    });
    if (mergedSteel) {
      const steelMesh = new THREE.Mesh(mergedSteel, steelMat);
      steelMesh.name = 'Cinematic_SkyhookCraneGantrySteel';
      this.stuntGroup.add(steelMesh);
      this.stuntProps.push(steelMesh);
    } else {
      steelMat.dispose();
    }

    // Yellow-black diagonal caution edge trim along North/South fascia + bold eastern leap cliff edge!
    const trimParts: THREE.BufferGeometry[] = [];
    addBoxPart(trimParts, 18.44, 0.22, 0.06, cx, topY - 0.15, hz - 1.72);
    addBoxPart(trimParts, 18.44, 0.22, 0.06, cx, topY - 0.15, hz + 1.72);
    // High-contrast eastern launch cliff caution bar & fascia bumper at x = hx - 3.0
    addBoxPart(trimParts, 0.44, 0.04, 3.42, hx - 3.22, topY + 0.015, hz);
    addBoxPart(trimParts, 0.08, 0.34, 3.44, hx - 2.98, topY - 0.17, hz);

    const mergedTrim = mergeGeometries(trimParts, false);
    for (let i = 0; i < trimParts.length; i++) trimParts[i].dispose();

    const cautionTex = this.createCautionStripeTexture();
    const trimMat = new THREE.MeshStandardMaterial({
      color: cautionTex ? 0xffffff : 0xd9a11e,
      map: cautionTex ?? undefined,
      emissive: 0x362204,
      emissiveIntensity: 0.35,
      roughness: 0.58,
      metalness: 0.28
    });
    if (mergedTrim) {
      const trimMesh = new THREE.Mesh(mergedTrim, trimMat);
      trimMesh.name = 'Cinematic_SkyhookCraneCautionTrim';
      this.stuntGroup.add(trimMesh);
      this.stuntProps.push(trimMesh);
    } else {
      trimMat.dispose();
    }
  }

  private prepareCutsceneStart(arena: ArenaData): void {
    // Clean up any previously running cutscene cleanly before starting a new one
    if (this.state.active) {
      this.disposeStuntCast();
      this.restoreSnapshots(this.arenaSwappedDuringCutscene);
    }
    this.stopVoice();
    this.activeArena = arena;
    this.elapsed = 0;
    this.chopperPulseTimer = 0;
    this.emberPulseTimer = 0;
    this.shakeAmp = 0;
    this.firedEvents = 0;
    this.midpointFired = false;
    this.awaitingMidpointSwap = false;
    this.swapWaitTimer = 0;
    this.arenaSwappedDuringCutscene = false;
    this.chopperControlled = false;
    this.heroControlled = false;
    this.suppressLiveRadius = 0;
    this.onMidpointSwapCb = null;
    this.onCompleteCb = null;
    this.captureSnapshots(arena);
  }

  /**
   * Plays a Halo-style multi-shot Chapter Intro cutscene:
   * - Chapter 1 (Ward 5): Full 4-shot "BREACH & DROP" (8.4s) with UH-60 storm flyover, tactical hero slide,
   *   3 stunt Infected bursting roaring out of North Morgue, and over-the-shoulder smash-cut into live play!
   * - Chapter 2 / 3 (direct trigger): Kinetic 2-shot tactical entry (~6.6s) with VFX & chapter VO.
   */
  public playChapterIntro(
    arena: ArenaData,
    chapterNum: number,
    survivorId: string,
    onComplete: () => void
  ): void {
    this.prepareCutsceneStart(arena);

    const chClamped = Math.max(1, Math.min(3, Math.round(chapterNum)));
    this.activeChapter = chClamped;
    this.activeSurvivorId = survivorId;
    const chapter = getChapterEntry(chClamped, arena.id);
    const charEntry = getCharacterEntry(survivorId);
    const survivorPrefix = normalizeSurvivorClipPrefix(survivorId);

    this.onCompleteCb = onComplete;
    this.variant = chClamped === 1 && arena.id === 'ward5' ? 'ward5_breach' : 'chapter_generic';
    this.duration = this.variant === 'ward5_breach' ? CH1_BREACH_DURATION : GENERIC_INTRO_DURATION;

    const introBeats = chapter?.introBeats ?? [];
    this.beat1Speaker =
      this.variant === 'ward5_breach'
        ? 'DR. VOSS · ENCRYPTED RADIO'
        : introBeats[0]?.speaker ?? (chClamped === 3 ? 'EVAC-09 PILOT · RADIO' : 'DR. VOSS · RADIO');
    this.beat1Line =
      introBeats[0]?.line ??
      `Entering ${arena.name}. Containment protocols active — break out alone and reach the East Transit Gate.`;
    this.beat1VoiceRole = resolveBeatVoiceRole(this.beat1Speaker);
    this.beat1ClipId =
      this.variant === 'ward5_breach'
        ? 'cutscene_breach_voss'
        : introBeats[0]?.clipId ?? (chClamped === 3 ? 'pilot_inbound' : `voss_ch${chClamped}`);

    this.beat2Speaker = charEntry?.callsign ?? survivorId.toUpperCase();
    this.beat2Line =
      charEntry?.chapterIntros?.[String(chClamped)] ??
      introBeats[1]?.line ??
      'I am on my own in this sector. Keep moving toward the extraction route.';
    this.beat2VoiceRole = resolveSurvivorVoiceRole(survivorId);
    this.beat2ClipId = `${survivorPrefix}_ch${chClamped}`;

    this.state.active = true;
    this.state.kind = 'chapter_intro';
    this.state.eyebrow = chapter?.eyebrow ?? `CHAPTER ${chClamped} · ${arena.name}`;
    this.state.title = chapter?.title ?? (this.variant === 'ward5_breach' ? 'BREACH & DROP' : arena.name);
    this.state.subtitle = chapter?.subtitle ?? 'FALSE POSITIVE · STORY CAMPAIGN';
    this.state.dialogueSpeaker = '';
    this.state.dialogueLine = '';
    this.state.progress = 0;
    this.state.fadeAlpha = 0.85;
    this.state.flashAlpha = 0;
    this.state.flashColor = '#ffaa33';
    this.state.desaturate = 0;
    this.state.timeScale = 1.0;
    this.state.musicIntensity = 0.55;
    this.state.skippable = true;
    this.state.shotLabel =
      this.variant === 'ward5_breach' ? 'CAM 01 // WARD 5 TRIAGE CORRIDOR' : `CAM 01 // ${arena.name}`;

    this.heroControlled = true;
    this.chopperControlled = this.variant === 'ward5_breach';

    if (this.variant === 'ward5_breach') {
      // Single-shot continuous Follow-Path spline: glides INSIDE the rain-slick enclosed hospital ward
      // (strictly below the 4.1m..5.2m concrete ceiling beams!) across Nurse Hub -> West Bio-Scanner ->
      // tracks hero slide & North Morgue breach -> banks right behind Marcus's shoulder with ZERO hard cuts!
      this.activeCamPath = new THREE.CatmullRomCurve3(
        [
          new THREE.Vector3(-12.0, 2.75, 13.5),
          new THREE.Vector3(-22.0, 2.45, 7.2),
          new THREE.Vector3(-33.5, 2.05, 3.8),
          new THREE.Vector3(-41.5, 1.48, 3.4),
          new THREE.Vector3(-34.5, 1.85, -3.2),
          new THREE.Vector3(-38.0, 1.92, 1.8),
          new THREE.Vector3(-46.4, 1.82, 1.15),
          new THREE.Vector3(-45.15, 1.66, 0.24)
        ],
        false,
        'centripetal',
        0.5
      );
      this.activeLookPath = new THREE.CatmullRomCurve3(
        [
          new THREE.Vector3(-14.0, 1.65, -2.0),
          new THREE.Vector3(-28.0, 1.60, 0.0),
          new THREE.Vector3(-44.8, 1.25, 0.0),
          new THREE.Vector3(-43.5, 1.05, 0.0),
          new THREE.Vector3(-24.0, 1.55, -19.5),
          new THREE.Vector3(-38.5, 1.4, -4.0),
          new THREE.Vector3(-36.0, 1.48, 0.0),
          new THREE.Vector3(-26.0, 1.48, 0.0)
        ],
        false,
        'centripetal',
        0.5
      );

      // Pre-spawn the 3 North Morgue stunt Infected (2 Sprinters + 1 Brute) immediately
      const sid = this.stuntSessionSeq;
      void this.spawnStuntZombie(sid, 'sprinter', -25.6, 0, -25.5, 0.14, 'sprint', 0.4);
      void this.spawnStuntZombie(sid, 'brute', -24.0, 0, -26.8, 0.0, 'sprint', 1.7);
      void this.spawnStuntZombie(sid, 'sprinter', -22.4, 0, -25.2, -0.16, 'sprint', 3.1);
    } else {
      // Single-shot continuous Follow-Path flythrough for Sector 7 & Sektor-9 chapter intros
      const sp = arena.playerSpawn;
      const spY = arena.getGroundHeight(sp.x, sp.z);
      const mid = arena.cinematicPoints.introMid;
      this.activeCamPath = new THREE.CatmullRomCurve3(
        [
          new THREE.Vector3(mid.x, 12.2, mid.z + 4.0),
          new THREE.Vector3(THREE.MathUtils.lerp(mid.x, sp.x + 12, 0.55), 6.2, THREE.MathUtils.lerp(mid.z, sp.z + 9.0, 0.55)),
          new THREE.Vector3(sp.x + 7.5, spY + 2.8, sp.z + 6.4),
          new THREE.Vector3(sp.x - 1.4, spY + 2.15, sp.z + 3.4),
          new THREE.Vector3(sp.x - 3.2, spY + 1.9, sp.z + 1.0),
          new THREE.Vector3(sp.x - 1.35, spY + 1.66, sp.z + 0.22)
        ],
        false,
        'centripetal',
        0.5
      );
      this.activeLookPath = new THREE.CatmullRomCurve3(
        [
          new THREE.Vector3(sp.x + 18, spY + 2.6, sp.z),
          new THREE.Vector3(sp.x + 10, spY + 1.8, sp.z),
          new THREE.Vector3(sp.x + 2.5, spY + 1.45, sp.z),
          new THREE.Vector3(sp.x + 6.0, spY + 1.45, sp.z),
          new THREE.Vector3(sp.x + 14.0, spY + 1.45, sp.z),
          new THREE.Vector3(sp.x + 20.0, spY + 1.48, sp.z)
        ],
        false,
        'centripetal',
        0.5
      );
    }
  }

  /**
   * Plays a Halo-style multi-shot Chapter Gate Transit cutscene across an async or sync arena swap:
   * - Ward 5 -> Sector 7: Cutscene 2 "CONVOY BREAKOUT" (7.0s, 3 chasing Sprinters, 0.30x slow-mo fuel barrel blast,
   *   amber blast flash masking midpoint swap, Sector 7 crossfire sweep + survivor Ch2 line).
   * - Sector 7 -> Sektor-9: Cutscene 3 "INTO THE FURNACE" (8.2s, red flare barrier vault, swap into Sektor-9,
   *   38° low-angle reveal of Commander Vance + 2 Purge troopers delivering `cutscene_foundry_warden` with
   *   `allowCutsceneAntagonist: true`, hero defiance smash-cut).
   */
  public playGateTransition(
    arena: ArenaData,
    nextArenaName: string,
    onMidpointSwap: () => void | Promise<ArenaData | void>,
    onComplete: () => void,
    explicitTransitionClipId?: string,
    survivorId = 'marcus'
  ): void {
    this.prepareCutsceneStart(arena);
    this.activeSurvivorId = survivorId;
    this.onMidpointSwapCb = onMidpointSwap;
    this.onCompleteCb = onComplete;

    const nextUpper = nextArenaName.toUpperCase();
    const isWard5ToSector7 = arena.id === 'ward5' && nextUpper.includes('SECTOR 7');
    const isSector7ToSektor9 = arena.id === 'sector7' && nextUpper.includes('SEKTOR');

    const charEntry = getCharacterEntry(survivorId);
    const survivorPrefix = normalizeSurvivorClipPrefix(survivorId);

    if (isWard5ToSector7) {
      this.variant = 'convoy_breakout';
      this.duration = CONVOY_BREAKOUT_DURATION;
      this.midpointSec = CONVOY_BREAKOUT_MIDPOINT;
      const ch1 = getChapterEntry(1, 'ward5');
      this.state.eyebrow = 'CHAPTER I → II · SECTOR TRANSIT';
      this.state.title = ch1?.transitionTitle ?? 'CONVOY BREAKOUT';
      this.state.subtitle = ch1?.transitionSubtitle ?? 'Chapter II · Sector 7 Quarantine Rail Switchyard';
      this.beat1Speaker = 'DR. VOSS · ENCRYPTED RADIO';
      this.beat1Line = sanitizeSpokenLine(
        ch1?.transitionRadio ?? "Gate's green — don't look back! Blow that fuel barrel and punch into Sector Seven — go, go!"
      );
      this.beat1VoiceRole = 'overwatch';
      this.beat1ClipId = explicitTransitionClipId ?? 'cutscene_convoy_voss';

      this.beat2Speaker = charEntry?.callsign ?? survivorId.toUpperCase();
      this.beat2Line =
        charEntry?.chapterIntros?.['2'] ??
        "Sector Seven... Vance's private kill box. Let the horde crack his perimeter — I'm taking that relay!";
      this.beat2VoiceRole = resolveSurvivorVoiceRole(survivorId);
      this.beat2ClipId = `${survivorPrefix}_ch2`;

      // Spawn the 3 chasing Ward 5 Sprinters + ribbed weathered red volatile fuel drum at (45.5, 0.57, 22.5)
      const sid = this.stuntSessionSeq;
      this.spawnCutsceneFuelDrum(45.5, 0.57, 22.5);
      void this.spawnStuntZombie(sid, 'sprinter', 35.0, 0, 21.3, Math.PI * 0.5, 'sprint', 0.2);
      void this.spawnStuntZombie(sid, 'sprinter', 34.2, 0, 22.5, Math.PI * 0.5, 'sprint', 1.4);
      void this.spawnStuntZombie(sid, 'sprinter', 35.3, 0, 23.8, Math.PI * 0.5, 'sprint', 2.8);
    } else if (isSector7ToSektor9) {
      this.variant = 'into_the_furnace';
      this.duration = INTO_FURNACE_DURATION;
      this.midpointSec = INTO_FURNACE_MIDPOINT;
      const ch2 = getChapterEntry(2, 'sector7');
      this.state.eyebrow = 'CHAPTER II → III · PROTOCOL ZERO';
      this.state.title = ch2?.transitionTitle ?? 'INTO THE FURNACE';
      this.state.subtitle = ch2?.transitionSubtitle ?? 'Chapter III · Sektor-9 Industrial Foundry';
      this.beat1Speaker = 'COMMANDER VANCE · THE WARDEN';
      this.beat1Line = sanitizeSpokenLine(
        ch2?.transitionRadio ?? 'Still breathing... impressive. Welcome to Sektor-Nine. Purge Squad — burn everything that moves!'
      );
      this.beat1VoiceRole = 'warden';
      this.beat1ClipId = explicitTransitionClipId ?? 'cutscene_foundry_warden';

      this.beat2Speaker = charEntry?.callsign ?? survivorId.toUpperCase();
      this.beat2Line =
        charEntry?.chapterIntros?.['3'] ??
        'Sektor-Nine... where Vance buried the truth. Two jammers left — then I settle this face to face!';
      this.beat2VoiceRole = resolveSurvivorVoiceRole(survivorId);
      this.beat2ClipId = `${survivorPrefix}_ch3`;
    } else {
      this.variant = 'transit_generic';
      this.duration = GENERIC_TRANSIT_DURATION;
      this.midpointSec = GENERIC_TRANSIT_MIDPOINT;
      this.state.eyebrow = 'SECTOR TRANSIT GATE · OPEN';
      this.state.title = `MOVING TO ${nextArenaName.toUpperCase()}`;
      this.state.subtitle = arena.transitGate.label;
      this.beat1Speaker = 'AEGIS INTERCOM';
      this.beat1Line = `Override accepted. Advancing through perimeter gate into ${nextArenaName}.`;
      this.beat1VoiceRole = 'aegis';
      this.beat1ClipId = explicitTransitionClipId ?? 'aegis_gate_open';
      this.beat2Speaker = '';
      this.beat2Line = '';
      this.beat2ClipId = undefined;
    }

    this.state.active = true;
    this.state.kind = 'gate_transit';
    this.state.dialogueSpeaker = '';
    this.state.dialogueLine = '';
    this.state.progress = 0;
    this.state.fadeAlpha = 0;
    this.state.flashAlpha = 0;
    this.state.flashColor = isSector7ToSektor9 ? '#ff551a' : '#ffaa33';
    this.state.desaturate = 0;
    this.state.timeScale = 1.0;
    this.state.musicIntensity = 0.84;
    this.state.skippable = true;
    this.state.shotLabel = isWard5ToSector7
      ? 'CAM 01 // EAST AMBULANCE GATE'
      : isSector7ToSektor9
      ? 'CAM 01 // EAST FREIGHT SPUR'
      : 'CAM 01 // SECTOR TRANSIT';

    this.heroControlled = true;
    this.chopperControlled = false;
  }

  /**
   * Plays Cutscene 4 — Ch3 Finale "SKYHOOK EXTRACTION" (9.6s, Halo Infinite `game_story.mp4` homage):
   * Wide burning orange sky & incoming UH-60 -> crane deck explosions & heroic sprint-leap ->
   * 0.28x slow-mo 2-angle free-fall -> hollow UH-60 swoop & mid-air cargo-bay catch at local (0, 1.45, -0.4)
   * in golden sparks -> 0.18x monochrome spark freeze (desaturate=0.85) -> steep skyward bank + ending VO.
   */
  public playEndingFlyout(
    arena: ArenaData,
    endingTitle: string,
    epilogueLine: string,
    onComplete: () => void,
    endingId?: string
  ): void {
    this.prepareCutsceneStart(arena);
    this.variant = 'skyhook_extraction';
    this.duration = SKYHOOK_DURATION;
    this.onCompleteCb = onComplete;

    this.activeEndingClipId = resolveEndingClipId(endingTitle, endingId);
    this.activeEndingLine = sanitizeSpokenLine(epilogueLine);
    this.activeEndingSpeaker =
      this.activeEndingClipId === 'ending_truth' ? 'DR. VOSS · GLOBAL BROADCAST' : 'EVAC-09 PILOT · RADIO';

    const ch3 = getChapterEntry(3, 'sektor9');
    this.beat1Speaker = 'EVAC-09 PILOT · RADIO';
    this.beat1Line = sanitizeSpokenLine(
      ch3?.transitionRadio ??
        "The whole pad's blowing — don't stop running! I'm banking low, cargo ramp's open — Jump! Jump now — I got you!"
    );
    this.beat1VoiceRole = 'overwatch';
    this.beat1ClipId = 'cutscene_skyhook_pilot';

    arena.chopper.group.visible = true;
    this.spawnSkyhookCraneGantry(arena.helipadCenter.x, arena.helipadCenter.z);

    this.state.active = true;
    this.state.kind = 'ending_flyout';
    this.state.eyebrow = 'EVAC-09 SKYHOOK · DIRECTIVE 9';
    this.state.title = endingTitle || 'SKYHOOK EXTRACTION';
    this.state.subtitle = `${arena.name} · MID-AIR EXTRACTION`;
    this.state.dialogueSpeaker = '';
    this.state.dialogueLine = '';
    this.state.progress = 0;
    this.state.fadeAlpha = 0.65;
    this.state.flashAlpha = 0;
    this.state.flashColor = '#ffd27a';
    this.state.desaturate = 0;
    this.state.timeScale = 1.0;
    this.state.musicIntensity = 0.85;
    this.state.skippable = true;
    this.state.shotLabel = 'CAM 01 // EVAC-09 INBOUND';

    this.heroControlled = true;
    this.chopperControlled = true;
  }

  /**
   * Plays a live 3D Black Ops 2-style UH-60 Black Hawk fast-transit flyover (6.6s, skippable):
   * Vertical takeoff climb (+16m + rotor wash spray) -> elevated CatmullRomCurve3 arc guaranteeing
   * >=22m terrain clearance over mountain ridges & conifers -> banking roll & nose pitch ->
   * flare & vertical touchdown onto toPad. Both normal completion and skip() execute onArrive().
   */
  public playHeliTransit(opts: {
    fromPad: THREE.Vector3;
    toPad: THREE.Vector3;
    fromLabel: string;
    toLabel: string;
    getGroundHeight: (x: number, z: number) => number;
    onArrive: () => void;
    onProgress?: (worldPos: THREE.Vector3, t01: number) => void;
  }): boolean {
    const arena = this.activeArena ?? this.ctx?.getArena?.() ?? null;
    if (!arena || !arena.chopper?.group) {
      opts.onArrive();
      return false;
    }

    this.prepareCutsceneStart(arena);
    this.variant = 'heli_transit';
    this.duration = HELI_TRANSIT_DURATION;
    this.onCompleteCb = opts.onArrive;
    this.heliGetGroundHeight = opts.getGroundHeight;
    this.heliOnProgress = opts.onProgress ?? null;
    this.heliFromLabel = opts.fromLabel;
    this.heliToLabel = opts.toLabel;

    this.heliFromGroundY = opts.getGroundHeight(opts.fromPad.x, opts.fromPad.z);
    this.heliToGroundY = opts.getGroundHeight(opts.toPad.x, opts.toPad.z);
    this.heliFromPad.set(opts.fromPad.x, this.heliFromGroundY, opts.fromPad.z);
    this.heliToPad.set(opts.toPad.x, this.heliToGroundY, opts.toPad.z);

    const dx = this.heliToPad.x - this.heliFromPad.x;
    const dz = this.heliToPad.z - this.heliFromPad.z;
    const horizDist = Math.hypot(dx, dz);
    this.heliChordYaw = horizDist > 0.25 ? Math.atan2(dx, dz) : 0;
    this.heliCurYaw = this.heliChordYaw;
    this.heliWashTimer = 0;

    // Perpendicular lateral curve offset for scenic Black Hawk banking arc over river/valley/bridges
    const dirX = horizDist > 0.25 ? dx / horizDist : 0;
    const dirZ = horizDist > 0.25 ? dz / horizDist : 1;
    const perpX = -dirZ;
    const perpZ = dirX;
    const curveSide = (this.heliFromPad.x + this.heliToPad.z) >= 0 ? 1 : -1;
    const maxBankOffset = Math.min(24, Math.max(8, horizDist * 0.08)) * curveSide;

    // Sample chord every ~14m guaranteeing terrain clearance >= getGroundHeight(x, z) + 22m
    const numSamples = Math.max(4, Math.ceil(Math.max(28, horizDist) / 14));
    const ctrlPts: THREE.Vector3[] = [];
    const baseCruiseLift = Math.max(this.heliFromGroundY, this.heliToGroundY) + 19;
    const startClimbY = Math.max(this.heliFromGroundY + 16, opts.getGroundHeight(this.heliFromPad.x, this.heliFromPad.z) + 16);
    const endFlareY = Math.max(this.heliToGroundY + 14, opts.getGroundHeight(this.heliToPad.x, this.heliToPad.z) + 14);
    for (let i = 0; i <= numSamples; i++) {
      const u = i / numSamples;
      const sway = Math.sin(u * Math.PI) * maxBankOffset;
      const wx = this.heliFromPad.x + dx * u + perpX * sway;
      const wz = this.heliFromPad.z + dz * u + perpZ * sway;
      const gY = opts.getGroundHeight(wx, wz);
      let wy: number;
      if (i === 0) {
        wy = startClimbY;
      } else if (i === numSamples) {
        wy = endFlareY;
      } else {
        const arcY = baseCruiseLift + Math.sin(u * Math.PI) * 16;
        wy = Math.max(gY + 22, arcY);
      }
      ctrlPts.push(new THREE.Vector3(wx, wy, wz));
    }
    this.heliFlightPath = new THREE.CatmullRomCurve3(ctrlPts, false, 'centripetal', 0.45);

    // Hide hero cleanly inside the Black Hawk cabin during transit (restored automatically on end/skip)
    const rig = this.ctx?.player?.rigged;
    if (rig) {
      rig.root.visible = false;
    }

    const ch = arena.chopper.group;
    ch.visible = true;
    ch.position.set(this.heliFromPad.x, this.heliFromGroundY + 0.15, this.heliFromPad.z);
    ch.rotation.order = 'YXZ';
    ch.rotation.set(0, this.heliChordYaw, 0);

    this.state.active = true;
    this.state.kind = 'heli_transit';
    this.state.eyebrow = '';
    this.state.title = '';
    this.state.subtitle = '';
    this.state.dialogueSpeaker = '';
    this.state.dialogueLine = '';
    this.state.progress = 0;
    this.state.fadeAlpha = 0.55;
    this.state.flashAlpha = 0;
    this.state.flashColor = '#ffaa33';
    this.state.desaturate = 0;
    this.state.titleAlpha = 0;
    this.state.timeScale = 1.0;
    this.state.musicIntensity = 0.68;
    this.state.skippable = true;
    this.state.shotLabel = `EN ROUTE // ${this.heliFromLabel} → ${this.heliToLabel}`;

    this.heroControlled = false;
    this.chopperControlled = true;
    return true;
  }

  /**
   * Immediately completes the active cutscene cleanly, disposing all stunt actors/props,
   * restoring exact hero & chopper transforms, and firing `onMidpointSwap` if still pending.
   */
  public skip(): void {
    if (!this.state.active) return;

    const swapCb = this.onMidpointSwapCb;
    const completeCb = this.onCompleteCb;
    const needsSwap = this.state.kind === 'gate_transit' && !this.midpointFired && swapCb !== null;
    const swapped = this.arenaSwappedDuringCutscene || needsSwap;

    this.stopVoice();
    this.disposeStuntCast();
    this.restoreSnapshots(swapped);
    this.clearVisualState(1);
    this.midpointFired = true;
    this.awaitingMidpointSwap = false;
    this.onMidpointSwapCb = null;
    this.onCompleteCb = null;
    this.activeArena = null;

    if (needsSwap && swapCb) {
      void swapCb();
    }
    completeCb?.();
  }

  /**
   * Aborts any active cutscene silently (used when returning to Deploy Menu or redeploying).
   */
  public cancel(): void {
    this.stopVoice();
    this.disposeStuntCast();
    this.restoreSnapshots(this.arenaSwappedDuringCutscene);
    this.clearVisualState(0);
    this.midpointFired = false;
    this.awaitingMidpointSwap = false;
    this.onMidpointSwapCb = null;
    this.onCompleteCb = null;
    this.activeArena = null;
  }

  // =========================================================================
  // INTERNAL CAMERA, ACTOR & VFX HELPERS (ZERO PER-FRAME ALLOCATIONS!)
  // =========================================================================

  private applyCameraShot(
    camera: THREE.PerspectiveCamera,
    camX: number,
    camY: number,
    camZ: number,
    lookX: number,
    lookY: number,
    lookZ: number,
    fov: number,
    rollRad = 0
  ): void {
    _camPos.set(camX, camY, camZ);
    _lookPos.set(lookX, lookY, lookZ);

    if (this.shakeAmp > 0.002) {
      const t = this.visualClock;
      const sx = (Math.sin(t * 37.3) + 0.5 * Math.cos(t * 61.7)) * this.shakeAmp;
      const sy = (Math.cos(t * 43.1) + 0.45 * Math.sin(t * 71.3)) * this.shakeAmp * 0.78;
      const sz = Math.sin(t * 29.9) * this.shakeAmp * 0.45;
      _camPos.x += sx;
      _camPos.y += sy;
      _camPos.z += sz;
      _lookPos.x += sx * 0.35;
      _lookPos.y += sy * 0.35;
    }

    camera.up.set(0, 1, 0);
    camera.position.copy(_camPos);
    camera.lookAt(_lookPos);
    if (Math.abs(rollRad) > 0.0005) {
      camera.rotateZ(rollRad);
    }
    if (Math.abs(camera.fov - fov) > 0.05) {
      camera.fov = fov;
      camera.updateProjectionMatrix();
    }
  }

  /**
   * Evaluates a smooth continuous Follow-Path + Track-To CatmullRomCurve3 trajectory
   * with automatic subtle drone/crane banking roll derived from path curvature (ZERO per-frame allocs).
   */
  private applyFollowPathCamera(
    camera: THREE.PerspectiveCamera,
    u: number,
    fov: number,
    bankScale = 0.09,
    extraRollRad = 0
  ): boolean {
    if (!this.activeCamPath || !this.activeLookPath) return false;
    const t = clamp01(u);
    this.activeCamPath.getPoint(t, _pathCamPt);
    this.activeLookPath.getPoint(t, _pathLookPt);

    // Subtle lateral banking roll from path curvature (gives smooth drone/crane glide feel!)
    let bankRoll = extraRollRad;
    if (bankScale > 0.0001) {
      const tA = clamp01(t - 0.015);
      const tB = clamp01(t + 0.015);
      this.activeCamPath.getTangent(tA, _pathTanA);
      this.activeCamPath.getTangent(tB, _pathTanB);
      _pathCross.crossVectors(_pathTanA, _pathTanB);
      bankRoll += THREE.MathUtils.clamp(_pathCross.y * 1.8 * bankScale, -0.14, 0.14);
    }

    this.applyCameraShot(
      camera,
      _pathCamPt.x,
      _pathCamPt.y,
      _pathCamPt.z,
      _pathLookPt.x,
      _pathLookPt.y,
      _pathLookPt.z,
      fov,
      bankRoll
    );
    return true;
  }

  private updateHeroRig(
    scaledDt: number,
    x: number,
    y: number,
    z: number,
    yaw: number,
    action: string,
    aimPitch: number,
    isCrouching: boolean,
    modelOffsetY = 0,
    modelPitchX = 0,
    modelRollZ = 0,
    applyAim = true
  ): void {
    const rig = this.ctx?.player?.rigged;
    const assets = this.ctx?.assets;
    if (!rig) return;

    rig.root.visible = true;
    rig.root.position.set(x, y, z);
    rig.root.rotation.set(0, yaw, 0);
    rig.model.position.set(
      this.savedHeroModelPos.x,
      this.savedHeroModelPos.y + modelOffsetY,
      this.savedHeroModelPos.z
    );
    rig.model.rotation.set(
      this.savedHeroModelRot.x + modelPitchX,
      this.savedHeroModelRot.y,
      this.savedHeroModelRot.z + modelRollZ
    );

    if (rig.currentActionName !== action) {
      rig.playAction(action, 0.1, false, false);
    }
    assets?.restorePreAimPose(rig);
    if (scaledDt > 0) {
      rig.mixer.update(scaledDt);
    }
    if (applyAim) {
      assets?.applyTacticalAimPose(rig, aimPitch, 0, isCrouching);
    }
  }

  private spinChopperVisuals(arena: ArenaData, scaledDt: number, sweepRate = 2.2): void {
    const ch = arena.chopper;
    ch.mainRotor.rotation.y += scaledDt * 28.0;
    ch.tailRotor.rotation.x += scaledDt * 42.0;
    ch.spotlightCone.rotation.z = Math.sin(this.visualClock * sweepRate) * 0.24;
    ch.strobeMat.opacity = Math.sin(this.visualClock * 9.0) > 0.55 ? 1.0 : 0.14;
  }

  private tickChopperAudio(arena: ArenaData, safeDt: number, maxDistM = 28): void {
    this.chopperPulseTimer -= safeDt;
    if (this.chopperPulseTimer <= 0) {
      this.chopperPulseTimer = 0.15;
      this.audio?.playChopperPulse(arena.chopper.group.position, maxDistM);
    }
  }

  private triggerMidpointSwapIfReady(): boolean {
    if (this.midpointFired) return false;
    this.midpointFired = true;
    this.disposeStuntCast();
    // Release reference to outgoing arena's chopper before mountArena disposes it
    this.chopperSnapshotValid = false;
    this.chopperSnapshotArena = null;

    const swapCb = this.onMidpointSwapCb;
    this.onMidpointSwapCb = null;
    if (!swapCb) return false;

    const result = swapCb();
    if (result && typeof (result as Promise<ArenaData | void>).then === 'function') {
      this.awaitingMidpointSwap = true;
      this.swapWaitTimer = 0;
      const sessionGuard = this.stuntSessionSeq;
      void (result as Promise<ArenaData | void>)
        .then((maybeArena) => {
          if (sessionGuard !== this.stuntSessionSeq || !this.state.active) return;
          this.arenaSwappedDuringCutscene = true;
          this.activeArena = maybeArena ?? this.ctx?.getArena?.() ?? this.activeArena;
          this.awaitingMidpointSwap = false;
          this.refreshHeroBaselineToLivePlayer();
          this.onPhase2ArenaReady();
        })
        .catch(() => {
          if (sessionGuard !== this.stuntSessionSeq) return;
          this.awaitingMidpointSwap = false;
        });
      return true;
    }

    this.arenaSwappedDuringCutscene = true;
    this.activeArena = this.ctx?.getArena?.() ?? this.activeArena;
    this.refreshHeroBaselineToLivePlayer();
    this.onPhase2ArenaReady();
    return false;
  }

  private onPhase2ArenaReady(): void {
    if (this.variant === 'into_the_furnace') {
      // Spawn Commander Vance (warden_vanguard.glb) + 2 Purge troopers inside Sektor-9 Central Turbine Hall!
      const sid = this.stuntSessionSeq;
      void this.spawnStuntHuman(sid, 'warden', -22.0, 0, 0.0, -Math.PI * 0.5, 'walk');
      void this.spawnStuntHuman(sid, 'trooper', -24.0, 0, -3.2, -Math.PI * 0.5, 'idle');
      void this.spawnStuntHuman(sid, 'trooper', -24.0, 0, 3.2, -Math.PI * 0.5, 'idle');
    }
  }

  // =========================================================================
  // CUTSCENE 1 — CH1 OPENING "BREACH & DROP" (WARD 5, 8.4s SINGLE-SHOT FOLLOW-PATH!)
  // =========================================================================

  private updateWard5Breach(safeDt: number, scaledDt: number, camera: THREE.PerspectiveCamera, arena: ArenaData): void {
    const t = this.elapsed;
    const vfx = this.ctx?.vfx;
    const assets = this.ctx?.assets;
    this.chopperControlled = true;
    this.heroControlled = true;
    this.state.desaturate = 0;
    this.suppressLiveCenter.set(-24, 0, -20);
    this.suppressLiveRadius = t >= 4.2 && t < 7.2 ? 11.5 : 0;

    // Opening VO + breach stinger + thunder + bio-scanner alarm
    if (this.fireOnce(0)) {
      this.playStinger('breach_drop');
      this.audio?.playThunder(0.9);
      this.audio?.playBioScannerAlert();
      this.state.dialogueSpeaker = this.beat1Speaker;
      this.state.dialogueLine = this.beat1Line;
      this.speakBeat(this.beat1Line, this.beat1VoiceRole, true, this.beat1ClipId);
    }

    // Smooth brief opening fade-in (0..0.45s)
    this.state.fadeAlpha = t < 0.45 ? 1 - easeOutCubic(t / 0.45) : 0;

    // Render North Morgue stunt Infected during approach & breach beat
    const showMorgueCast = t >= 4.0 && t < 7.1;
    for (let i = 0; i < this.stuntActors.length; i++) {
      this.stuntActors[i].rigged.root.visible = showMorgueCast;
    }

    // Continuous UH-60 storm flyover across the opening 3.4s
    const showChopper = t < 3.4;
    arena.chopper.group.visible = showChopper;
    if (showChopper) {
      const cu = easeInOutCubic(segmentU(t, 0, 3.4));
      arena.chopper.group.position.set(
        THREE.MathUtils.lerp(-32, 24, cu),
        THREE.MathUtils.lerp(13.0, 14.2, cu),
        THREE.MathUtils.lerp(-14, 8, cu)
      );
      arena.chopper.group.rotation.set(-0.08, Math.PI * 0.38, -0.24);
      this.spinChopperVisuals(arena, scaledDt, 2.8);
      this.tickChopperAudio(arena, safeDt);
    }

    // Continuous hero choreography & VFX beats while Follow-Path camera glides in ONE unbroken shot!
    if (t < 2.2) {
      this.state.timeScale = 1.0;
      this.state.musicIntensity = THREE.MathUtils.lerp(0.55, 0.70, segmentU(t, 0, 2.2));
      this.state.shotLabel = 'FOLLOW PATH // WARD 5 TRIAGE CORRIDOR';
      this.state.flashAlpha = 0;
      this.updateHeroRig(scaledDt, -50.5, 0, 0, Math.PI * 0.5, 'run', 0, false);
    } else if (t < 4.6) {
      const isSlide = t >= 3.3;
      const slideU = segmentU(t, 3.3, 4.45);
      this.state.timeScale = isSlide ? THREE.MathUtils.lerp(1.0, 0.58, easeOutCubic(slideU)) : 1.0;
      this.state.musicIntensity = 0.76;
      this.state.shotLabel = 'FOLLOW PATH // WEST OBSERVATION BREACH';

      if (this.fireOnce(1)) {
        _vfxPos.set(-46.8, 1.5, -1.6);
        vfx?.spawnBurst(_vfxPos, 0xffcc55, 22, 6.8, 1.15);
        this.playCutsceneWeaponShot('m4a1', 0.72, _vfxPos);
        this.addShake(0.09);
      }
      if (isSlide && this.fireOnce(2)) {
        _vfxPos.set(-44.6, 0.25, 0.0);
        vfx?.spawnBurst(_vfxPos, 0xffe08a, 16, 4.8, 0.85);
        this.audio?.playFootstep('tile', true);
        this.addShake(0.08);
      }

      const heroX = !isSlide
        ? THREE.MathUtils.lerp(-50.5, -45.6, easeOutCubic(segmentU(t, 2.2, 3.3)))
        : THREE.MathUtils.lerp(-45.6, -44.0, easeOutCubic(slideU));
      const slideWeight = isSlide ? Math.sin(clamp01(slideU) * Math.PI * 0.85) : 0;
      this.updateHeroRig(
        scaledDt,
        heroX,
        0,
        0,
        Math.PI * 0.5,
        isSlide ? 'crouch_idle' : 'run',
        isSlide ? 0.06 : -0.04,
        isSlide,
        -0.14 * slideWeight,
        -0.28 * slideWeight,
        0
      );
      this.state.flashAlpha = t < 2.38 ? 0.20 * (1 - segmentU(t, 2.2, 2.38)) : 0;
      this.state.flashColor = '#ffd27a';
    } else if (t < 6.8) {
      const u = segmentU(t, 4.6, 6.8);
      const ue = easeOutCubic(u);
      this.state.timeScale = 1.0;
      this.state.musicIntensity = 0.84;
      this.state.shotLabel = 'FOLLOW PATH // NORTH MORGUE BREACH';

      if (this.fireOnce(3)) {
        _vfxPos.set(-24.0, 1.3, -22.5);
        vfx?.spawnBurst(_vfxPos, 0xffaa33, 24, 7.6, 1.25);
        vfx?.spawnShockwaveRing(_vfxPos, 6.5, 0xff8833, 0.42);
        this.audio?.playExplosion(_vfxPos, 0.72);
        this.audio?.playInfectedRoar(true, _vfxPos);
        this.addShake(0.16);
      }
      this.state.flashAlpha = t < 4.84 ? 0.30 * (1 - segmentU(t, 4.6, 4.84)) : 0;
      this.state.flashColor = '#ffaa44';

      for (let i = 0; i < this.stuntActors.length; i++) {
        const st = this.stuntActors[i];
        const rig = st.rigged;
        const laneOffset = i === 0 ? -1.5 : i === 1 ? 0 : 1.5;
        const speedMult = st.role === 'brute' ? 0.82 : 1.08;
        const advance = ue * 8.4 * speedMult;
        const zx = -24.0 + laneOffset * (0.9 + ue * 0.45);
        const zz = st.basePos.z + advance;
        rig.root.position.set(zx, 0, zz);
        rig.root.rotation.set(0, st.yaw, 0);
        if (t > 5.75 && st.role === 'brute' && rig.currentActionName !== 'roar') {
          rig.playAction('roar', 0.12, false, true);
        }
        rig.mixer.update(scaledDt);
        assets?.applyZombieHunchPose(
          rig,
          st.role === 'brute' ? 'brute' : 'sprinter',
          this.visualClock,
          st.seedPhase,
          t > 5.75 ? 0.45 : 0.15
        );
      }
      this.updateHeroRig(scaledDt, -44.0, 0, 0, Math.PI * 0.5, 'crouch_idle', 0, true);
    } else {
      this.state.timeScale = 1.0;
      this.state.musicIntensity = 0.86;
      this.state.shotLabel = 'FOLLOW PATH // LOCK & LOAD';

      if (this.fireOnce(4)) {
        this.state.dialogueSpeaker = this.beat2Speaker;
        this.state.dialogueLine = this.beat2Line;
        this.speakBeat(this.beat2Line, this.beat2VoiceRole, true, this.beat2ClipId);
        this.audio?.playReload();
      }
      this.updateHeroRig(scaledDt, -44.0, 0, 0, Math.PI * 0.5, 'idle', -0.03, false);
      this.state.flashAlpha = t > 8.22 ? 0.28 * segmentU(t, 8.22, 8.4) : 0;
      this.state.flashColor = '#eef8ff';
    }

    // Continuous smooth single-shot spline glide across entire 8.4s (zero jarring jump cuts!)
    const pathU = easeInOutCubic(clamp01(t / CH1_BREACH_DURATION));
    const dynFov = THREE.MathUtils.lerp(44, 60, clamp01(t / CH1_BREACH_DURATION));
    this.applyFollowPathCamera(camera, pathU, dynFov, 0.10);
  }

  // =========================================================================
  // GENERIC SINGLE-SHOT FOLLOW-PATH CHAPTER INTRO (SECTOR 7 & SEKTOR-9)
  // =========================================================================

  private updateGenericChapterIntro(
    scaledDt: number,
    camera: THREE.PerspectiveCamera,
    arena: ArenaData
  ): void {
    const t = this.elapsed;
    const vfx = this.ctx?.vfx;
    const sp = arena.playerSpawn;
    const spY = arena.getGroundHeight(sp.x, sp.z);
    this.chopperControlled = false;
    this.heroControlled = true;
    this.state.timeScale = 1.0;
    this.state.desaturate = 0;
    this.state.flashAlpha = 0;

    if (this.fireOnce(0)) {
      this.playStinger(this.activeChapter === 3 ? 'warden_reveal' : 'breach_drop');
      this.audio?.playBossAlert();
      this.state.dialogueSpeaker = this.beat1Speaker;
      this.state.dialogueLine = this.beat1Line;
      this.speakBeat(this.beat1Line, this.beat1VoiceRole, true, this.beat1ClipId);
    }
    this.state.fadeAlpha = t < 0.45 ? 1 - easeOutCubic(t / 0.45) : 0;

    if (t > 0.6 && this.fireOnce(1)) {
      _tracerFrom.set(sp.x + 12, spY + 2.6, sp.z - 12);
      _tracerTo.set(sp.x + 28, spY + 1.8, sp.z + 10);
      vfx?.spawnTracer(_tracerFrom, _tracerTo, 0xffcc55, true);
      _vfxPos.set(sp.x + 18, spY + 0.8, sp.z + 4);
      vfx?.spawnBurst(_vfxPos, 0xff7722, 18, 6.5, 1.2);
    }
    if (t >= 3.4 && this.fireOnce(2)) {
      this.state.dialogueSpeaker = this.beat2Speaker;
      this.state.dialogueLine = this.beat2Line;
      this.speakBeat(this.beat2Line, this.beat2VoiceRole, true, this.beat2ClipId);
    }

    const runU = easeOutCubic(segmentU(t, 0, 3.2));
    this.state.musicIntensity = THREE.MathUtils.lerp(0.65, 0.82, clamp01(t / GENERIC_INTRO_DURATION));
    this.state.shotLabel = t < 3.4 ? `FOLLOW PATH // ${arena.name}` : 'FOLLOW PATH // DEPLOY STANCE';
    this.updateHeroRig(
      scaledDt,
      THREE.MathUtils.lerp(sp.x - 4.5, sp.x, runU),
      spY,
      sp.z,
      Math.PI * 0.5,
      t < 2.9 ? 'run' : 'idle',
      -0.04,
      false
    );

    const pathU = easeInOutCubic(clamp01(t / GENERIC_INTRO_DURATION));
    const dynFov = THREE.MathUtils.lerp(46, 60, pathU);
    this.applyFollowPathCamera(camera, pathU, dynFov, 0.09);
  }

  // =========================================================================
  // CUTSCENE 2 — CH1->CH2 TRANSIT "CONVOY BREAKOUT" (WARD 5 -> SECTOR 7, 7.0s)
  // =========================================================================

  private updateConvoyBreakout(
    scaledDt: number,
    camera: THREE.PerspectiveCamera,
    arena: ArenaData
  ): void {
    const t = this.elapsed;
    const vfx = this.ctx?.vfx;
    const assets = this.ctx?.assets;
    this.chopperControlled = false;
    this.heroControlled = true;
    this.state.desaturate = 0;

    // Fire opening gate alarm + Voss radio immediately
    if (this.fireOnce(0)) {
      this.audio?.playPickup();
      this.audio?.playZombieVocal('attack_snarl');
      this.speakBeat(this.beat1Line, this.beat1VoiceRole, true, this.beat1ClipId);
    }

    if (t < 1.9) {
      // S1 (0.0–1.9s): Hero sprints through unlocked East Gate (51, 0, 22.5) chased by 3 Sprinters!
      const u = segmentU(t, 0, 1.9);
      this.state.timeScale = 1.0;
      this.state.musicIntensity = 0.85;
      this.state.fadeAlpha = 0;
      this.state.flashAlpha = 0;
      this.state.shotLabel = 'CAM 01 // EAST AMBULANCE GATE';

      const heroX = THREE.MathUtils.lerp(38.5, 50.2, u);
      this.updateHeroRig(scaledDt, heroX, 0, 22.5, Math.PI * 0.5, 'run', -0.02, false);

      // 3 Stunt Sprinters charging relentlessly 4m behind hero
      for (let i = 0; i < this.stuntActors.length; i++) {
        const st = this.stuntActors[i];
        const rig = st.rigged;
        const sx = THREE.MathUtils.lerp(st.basePos.x, 44.4 + (i === 1 ? 1.1 : 0), u);
        rig.root.position.set(sx, 0, st.basePos.z);
        rig.root.rotation.set(0, Math.PI * 0.5, 0);
        rig.mixer.update(scaledDt);
        assets?.applyZombieHunchPose(rig, 'sprinter', this.visualClock, st.seedPhase, 0.25);
      }

      // Low front-quarter tracking camera inside the gate lane (z < 26.0 so zero pillar clip!)
      this.applyCameraShot(
        camera,
        THREE.MathUtils.lerp(49.5, 52.0, u),
        THREE.MathUtils.lerp(1.42, 1.55, u),
        THREE.MathUtils.lerp(25.3, 24.4, u),
        heroX - 2.2,
        1.32,
        22.5,
        56
      );
    } else if (t < CONVOY_BREAKOUT_MIDPOINT || this.awaitingMidpointSwap) {
      // S2 (1.9–3.6s): 0.30x slow-mo fuel barrel detonation flinging horde in golden sparks + amber flash swap!
      const u = segmentU(t, 1.9, CONVOY_BREAKOUT_MIDPOINT);
      this.state.timeScale = 0.30;
      this.state.musicIntensity = 0.94;
      this.state.shotLabel = 'CAM 02 // FUEL BARREL DETONATION';

      // Hero pivots west at East Gate threshold and fires a crisp shot back at the red fuel drum!
      this.updateHeroRig(scaledDt, 50.5, 0, 22.5, -Math.PI * 0.5, 'crouch_idle', 0.04, true);

      if (t >= 2.08 && this.fireOnce(1)) {
        _tracerFrom.set(49.8, 1.18, 22.5);
        _tracerTo.set(45.5, 0.65, 22.5);
        vfx?.spawnTracer(_tracerFrom, _tracerTo, 0xffe08a, true);
        this.playCutsceneWeaponShot('m4a1', 1.0, _tracerFrom);
      }

      if (t >= 2.18 && this.fireOnce(2)) {
        // DETONATION!
        if (this.fuelDrumProp) {
          this.fuelDrumProp.visible = false;
        }
        _vfxPos.set(45.5, 0.75, 22.5);
        vfx?.spawnBurst(_vfxPos, 0xff7a1a, 38, 10.5, 1.85);
        vfx?.spawnBurst(_vfxPos, 0xffdd55, 26, 12.2, 1.25);
        vfx?.spawnShockwaveRing(_vfxPos, 11.5, 0xff8c2a, 0.62);
        this.playStinger('slowmo_boom');
        this.audio?.playBarrelExplosion(_vfxPos);
        this.addShake(0.32);

        // Fling all 3 chasing Sprinters backward in slow-mo!
        for (let i = 0; i < this.stuntActors.length; i++) {
          const st = this.stuntActors[i];
          st.dead = true;
          st.vel.set(-10.5 - i * 1.4, 5.2 + (i % 2) * 1.3, (i - 1) * 3.8);
          st.rigged.playAction('death', 0.06, true, true);
        }
      }

      // Advance flung Sprinters in slow-mo ballistic tumble!
      for (let i = 0; i < this.stuntActors.length; i++) {
        const st = this.stuntActors[i];
        const rig = st.rigged;
        if (st.dead) {
          st.vel.y -= 13.5 * scaledDt;
          rig.root.position.addScaledVector(st.vel, scaledDt);
          if (rig.root.position.y < 0) {
            rig.root.position.y = 0;
            st.vel.y = 0;
            st.vel.x *= 0.86;
            st.vel.z *= 0.86;
          }
          rig.model.rotation.x = Math.min(1.15, rig.model.rotation.x + scaledDt * 2.8);
        }
        rig.mixer.update(scaledDt);
      }

      // Amber flash masks midpoint arena swap cleanly (t = 3.10 -> 3.60)
      this.state.flashColor = '#ffaa33';
      if (this.awaitingMidpointSwap) {
        this.state.flashAlpha = 0.96;
        this.state.fadeAlpha = 0.25;
      } else if (t >= 3.08) {
        this.state.flashAlpha = THREE.MathUtils.lerp(0.25, 0.96, easeInQuad(segmentU(t, 3.08, CONVOY_BREAKOUT_MIDPOINT)));
        this.state.fadeAlpha = 0;
      } else if (t >= 2.18) {
        this.state.flashAlpha = 0.48 * (1 - segmentU(t, 2.18, 2.65));
        this.state.fadeAlpha = 0;
      } else {
        this.state.flashAlpha = 0;
        this.state.fadeAlpha = 0;
      }

      this.applyCameraShot(
        camera,
        THREE.MathUtils.lerp(51.6, 51.9, u),
        THREE.MathUtils.lerp(1.4, 1.55, u),
        THREE.MathUtils.lerp(21.3, 21.8, u),
        45.2,
        1.35,
        22.5,
        48
      );
    } else if (t < 5.6) {
      // S3 (3.6–5.6s): Sweep into Sector 7 under live crossfire tracers!
      const u = segmentU(t, CONVOY_BREAKOUT_MIDPOINT, 5.6);
      const ue = easeOutCubic(u);
      const sp = arena.playerSpawn;
      const spY = arena.getGroundHeight(sp.x, sp.z);

      this.state.timeScale = 1.0;
      this.state.musicIntensity = 0.82;
      this.state.fadeAlpha = 0;
      this.state.flashColor = '#ffaa33';
      this.state.flashAlpha = t < 4.02 ? 0.96 * (1 - easeOutCubic(segmentU(t, CONVOY_BREAKOUT_MIDPOINT, 4.02))) : 0;
      this.state.shotLabel = 'CAM 03 // SECTOR 7 CROSSFIRE';

      // Periodic overhead crossfire tracer streaks between Red Depot (z=-18) & Yellow Outpost (z=+16)
      if (t >= 3.72 && this.fireOnce(3)) {
        _tracerFrom.set(-28, 3.4, 15);
        _tracerTo.set(-34, 2.1, -16);
        vfx?.spawnTracer(_tracerFrom, _tracerTo, 0xffaa33, true);
        _tracerFrom.set(-24, 2.8, -14);
        _tracerTo.set(-31, 2.6, 16);
        vfx?.spawnTracer(_tracerFrom, _tracerTo, 0xff5533, true);
        this.playCutsceneWeaponShot('m4a1', 0.68, _tracerFrom);
      }
      if (t >= 4.18 && this.fireOnce(4)) {
        _tracerFrom.set(-22, 3.6, 17);
        _tracerTo.set(-36, 2.2, -12);
        vfx?.spawnTracer(_tracerFrom, _tracerTo, 0xffcc44, true);
        _tracerFrom.set(-32, 2.4, -15);
        _tracerTo.set(-20, 2.9, 14);
        vfx?.spawnTracer(_tracerFrom, _tracerTo, 0xff6622, true);
        _vfxPos.set(-35, 1.3, -4);
        vfx?.spawnBurst(_vfxPos, 0xffbb44, 16, 6.2, 1.0);
        this.playCutsceneWeaponShot('benelli_m4', 0.72, _vfxPos);
      }
      if (t >= 4.65 && this.fireOnce(5)) {
        _tracerFrom.set(-26, 3.2, 14);
        _tracerTo.set(-38, 2.4, -14);
        vfx?.spawnTracer(_tracerFrom, _tracerTo, 0xffdd66, true);
        _tracerFrom.set(-34, 3.0, -16);
        _tracerTo.set(-24, 2.2, 15);
        vfx?.spawnTracer(_tracerFrom, _tracerTo, 0xff4422, true);
      }

      // Survivor Ch2 monologue kicks in right after Voss finishes `cutscene_convoy_voss` (~4.25s)
      if (t >= 4.25 && this.fireOnce(6)) {
        this.state.dialogueSpeaker = '';
        this.state.dialogueLine = '';
        this.speakBeat(this.beat2Line, this.beat2VoiceRole, true, this.beat2ClipId);
      }

      const heroX = THREE.MathUtils.lerp(sp.x - 6.0, sp.x, ue);
      const diveCrouch = u > 0.72;
      this.updateHeroRig(
        scaledDt,
        heroX,
        spY,
        sp.z,
        Math.PI * 0.5,
        diveCrouch ? 'crouch_idle' : 'run',
        -0.02,
        diveCrouch
      );

      this.applyCameraShot(
        camera,
        THREE.MathUtils.lerp(sp.x - 5.0, sp.x + 3.0, u),
        THREE.MathUtils.lerp(2.8, 2.2, u),
        THREE.MathUtils.lerp(sp.z - 8.0, sp.z + 5.2, u),
        heroX + 2.5,
        spY + 1.35,
        sp.z,
        54
      );
    } else {
      // S4 (5.6–7.0s): Tactical whip-in behind hero directly into Sector 7 live combat!
      const u = segmentU(t, 5.6, CONVOY_BREAKOUT_DURATION);
      const ue = easeInOutCubic(u);
      const sp = arena.playerSpawn;
      const spY = arena.getGroundHeight(sp.x, sp.z);

      this.state.timeScale = 1.0;
      this.state.musicIntensity = 0.78;
      this.state.fadeAlpha = 0;
      this.state.flashAlpha = 0;
      this.state.shotLabel = 'CAM 04 // SWITCHYARD BREACH';

      if (this.fireOnce(7)) {
        this.playStinger('breach_drop');
      }

      this.updateHeroRig(scaledDt, sp.x, spY, sp.z, Math.PI * 0.5, 'idle', -0.04, false);
      this.applyCameraShot(
        camera,
        THREE.MathUtils.lerp(sp.x - 3.6, sp.x - 1.4, ue),
        spY + THREE.MathUtils.lerp(2.15, 1.72, ue),
        sp.z + THREE.MathUtils.lerp(1.3, 0.22, ue),
        sp.x + 18,
        spY + 1.42,
        sp.z,
        THREE.MathUtils.lerp(54, 60, ue)
      );
    }
  }

  // =========================================================================
  // CUTSCENE 3 — CH2->CH3 TRANSIT "INTO THE FURNACE" (SECTOR 7 -> SEKTOR-9, 8.2s)
  // =========================================================================

  private updateIntoTheFurnace(
    safeDt: number,
    scaledDt: number,
    camera: THREE.PerspectiveCamera,
    arena: ArenaData
  ): void {
    const t = this.elapsed;
    const vfx = this.ctx?.vfx;
    const assets = this.ctx?.assets;
    this.chopperControlled = false;
    this.heroControlled = true;
    this.state.desaturate = 0;

    // Only render Commander Vance + 2 Purge troopers during Shot 3 reveal (0 extra DC in S2/S4!)
    const showWardenSquad = t >= 4.0 && t < 7.02;
    for (let i = 0; i < this.stuntActors.length; i++) {
      this.stuntActors[i].rigged.root.visible = showWardenSquad;
    }

    if (t < INTO_FURNACE_MIDPOINT || this.awaitingMidpointSwap) {
      // S1 (0.0–2.5s): Hero sprints & hurdles wreckage under red flare smoke at Sector 7 East Gate (74.2, 0, -19)
      const u = segmentU(t, 0, INTO_FURNACE_MIDPOINT);
      const hurdleU = segmentU(t, 0.95, 1.85);
      const inHurdle = t >= 0.95 && t <= 1.85;
      this.state.timeScale = inHurdle ? THREE.MathUtils.lerp(1.0, 0.55, Math.sin(hurdleU * Math.PI)) : 1.0;
      this.state.musicIntensity = 0.82;
      this.state.shotLabel = 'CAM 01 // EAST FREIGHT SPUR';

      if (this.fireOnce(0)) {
        // Ignited crimson flare + distant artillery explosion
        _vfxPos.set(71.5, 0.35, -18.2);
        _vfxVel.set(0.6, 1.8, -0.4);
        vfx?.spawnFlare(_vfxPos, _vfxVel, false, true, 'flare');
        vfx?.spawnBurst(_vfxPos, 0xff3b2f, 22, 5.4, 1.2);
        this.audio?.playFlareToss(_vfxPos);
        this.audio?.playExplosion(_vfxPos, 0.62);
        this.addShake(0.14);
      }
      if (t >= 1.15 && this.fireOnce(1)) {
        _tracerFrom.set(62, 3.2, -13);
        _tracerTo.set(75, 2.0, -21);
        vfx?.spawnTracer(_tracerFrom, _tracerTo, 0xff9944, true);
        _tracerFrom.set(64, 2.6, -24);
        _tracerTo.set(75, 2.8, -17);
        vfx?.spawnTracer(_tracerFrom, _tracerTo, 0xffcc55, true);
        this.playCutsceneWeaponShot('m4a1', 0.7, _tracerFrom);
      }

      const heroX = THREE.MathUtils.lerp(63.2, 74.6, easeOutCubic(u));
      const jumpArcY = inHurdle ? Math.sin(hurdleU * Math.PI) * 0.95 : 0;
      const divePitch = inHurdle ? Math.sin(hurdleU * Math.PI) * 0.32 : 0;
      this.updateHeroRig(scaledDt, heroX, jumpArcY, -19.0, Math.PI * 0.5, 'run', -0.04, false, 0, divePitch, 0);

      // Smooth ember-dark wipe masking midpoint swap into Sektor-9
      this.state.flashColor = '#ff551a';
      if (this.awaitingMidpointSwap) {
        this.state.fadeAlpha = 1.0;
        this.state.flashAlpha = 0.18;
      } else if (t >= 2.0) {
        const w = easeInOutCubic(segmentU(t, 2.0, INTO_FURNACE_MIDPOINT));
        this.state.fadeAlpha = w;
        this.state.flashAlpha = 0.24 * Math.sin(w * Math.PI);
      } else {
        this.state.fadeAlpha = 0;
        this.state.flashAlpha = 0;
      }

      this.applyCameraShot(
        camera,
        THREE.MathUtils.lerp(65.8, 72.2, u),
        THREE.MathUtils.lerp(1.15, 1.52, u),
        THREE.MathUtils.lerp(-15.5, -17.1, u),
        heroX + 1.8,
        1.15 + jumpArcY * 0.6,
        -19.0,
        54
      );
    } else if (t < 4.1) {
      // S2 (2.5–4.1s): Wide establishing push into Sektor-9 molten smelting hall & catwalks!
      const u = segmentU(t, INTO_FURNACE_MIDPOINT, 4.1);
      const ue = easeInOutCubic(u);
      const sp = arena.playerSpawn;
      const spY = arena.getGroundHeight(sp.x, sp.z);
      this.state.timeScale = 1.0;
      this.state.musicIntensity = 0.54;
      this.state.fadeAlpha = t < 2.95 ? 1 - easeOutCubic(segmentU(t, INTO_FURNACE_MIDPOINT, 2.95)) : 0;
      this.state.flashAlpha = 0;
      this.state.shotLabel = 'CAM 02 // SEKTOR-9 FOUNDRY';
      this.suppressLiveCenter.set(-24, 0, 0);
      this.suppressLiveRadius = 14.0;

      if (this.fireOnce(2)) {
        this.audio?.playBossAlert();
        this.playStinger('warden_reveal');
      }

      const heroX = THREE.MathUtils.lerp(sp.x - 3.2, sp.x, ue);
      this.updateHeroRig(scaledDt, heroX, spY, sp.z, Math.PI * 0.5, 'walk', 0.14, false);

      this.applyCameraShot(
        camera,
        THREE.MathUtils.lerp(-62, -50, ue),
        THREE.MathUtils.lerp(5.2, 3.2, ue),
        THREE.MathUtils.lerp(9.0, 4.0, ue),
        -22,
        2.3,
        0,
        46
      );
    } else if (t < 7.0) {
      // S3 (4.1–7.0s): Iconic Halo villain 38° low-angle push-in reveal of Commander Vance + 2 Purge troopers!
      const u = segmentU(t, 4.1, 7.0);
      const ue = easeOutCubic(u);
      this.state.timeScale = 0.85;
      this.state.musicIntensity = 0.90;
      this.state.fadeAlpha = 0;
      this.state.flashAlpha = t < 4.32 ? 0.22 * (1 - segmentU(t, 4.1, 4.32)) : 0;
      this.state.flashColor = '#ff6b1a';
      this.state.shotLabel = 'CAM 03 // COMMANDER VANCE';
      this.suppressLiveCenter.set(-24, 0, 0);
      this.suppressLiveRadius = 15.0;

      if (this.fireOnce(3)) {
        this.state.dialogueSpeaker = '';
        this.state.dialogueLine = '';
        this.playStinger('warden_reveal');
        // Explicitly allow story cutscene antagonist voice line!
        this.speakBeat(this.beat1Line, 'warden', true, this.beat1ClipId, true);
        _vfxPos.set(-20.5, 0.8, 0);
        vfx?.spawnBurst(_vfxPos, 0xff6b1a, 28, 4.2, 1.45);
        this.addShake(0.08);
      }

      // Rising furnace ember bursts behind Vance & squad!
      this.emberPulseTimer -= safeDt;
      if (this.emberPulseTimer <= 0) {
        this.emberPulseTimer = 0.36;
        const zOff = (Math.sin(this.visualClock * 3.7) * 3.2);
        _vfxPos.set(-19.5, 0.4, zOff);
        vfx?.spawnBurst(_vfxPos, 0xff7722, 12, 3.6, 1.25);
      }

      // Animate Commander Vance striding west (-22 -> -27) + 2 flanking Purge troopers snapping rifles up!
      for (let i = 0; i < this.stuntActors.length; i++) {
        const st = this.stuntActors[i];
        const rig = st.rigged;
        assets?.restorePreAimPose(rig);
        if (st.role === 'warden') {
          const strideU = easeOutCubic(segmentU(t, 4.1, 6.2));
          const vx = THREE.MathUtils.lerp(-22.0, -27.0, strideU);
          rig.root.position.set(vx, 0, 0);
          rig.root.rotation.set(0, -Math.PI * 0.5, 0);
          const wantAnim = t < 6.15 ? 'walk' : 'idle';
          if (rig.currentActionName !== wantAnim) {
            rig.playAction(wantAnim, 0.16, false, false);
          }
          rig.mixer.update(scaledDt);
          assets?.applyTacticalAimPose(rig, -0.06, 0, false);
        } else {
          const zLane = st.basePos.z;
          rig.root.position.set(-24.2, 0, zLane);
          rig.root.rotation.set(0, -Math.PI * 0.5 + (zLane > 0 ? 0.12 : -0.12), 0);
          if (rig.currentActionName !== 'idle') {
            rig.playAction('idle', 0.14, false, false);
          }
          rig.mixer.update(scaledDt);
          assets?.applyTacticalAimPose(rig, -0.02, 0, false);
        }
      }

      const sp = arena.playerSpawn;
      this.updateHeroRig(scaledDt, sp.x, arena.getGroundHeight(sp.x, sp.z), sp.z, Math.PI * 0.5, 'idle', 0, false);

      // 38° telephoto low-angle push-in creeping steadily up toward Vance's menacing silhouette!
      const vanceX = THREE.MathUtils.lerp(-22.0, -27.0, easeOutCubic(segmentU(t, 4.1, 6.2)));
      this.applyCameraShot(
        camera,
        THREE.MathUtils.lerp(-32.0, -33.8, ue),
        THREE.MathUtils.lerp(0.95, 1.38, ue),
        THREE.MathUtils.lerp(3.0, 1.6, ue),
        vanceX,
        1.68,
        0,
        38
      );
    } else {
      // S4 (7.0–8.2s): Hero defiance close-up -> rapid whip-pan behind shoulder into Sektor-9 combat!
      const u = segmentU(t, 7.0, INTO_FURNACE_DURATION);
      const sp = arena.playerSpawn;
      const spY = arena.getGroundHeight(sp.x, sp.z);
      this.state.timeScale = 1.0;
      this.state.musicIntensity = 0.88;
      this.state.fadeAlpha = 0;
      this.state.flashAlpha = t > 8.05 ? 0.28 * segmentU(t, 8.05, INTO_FURNACE_DURATION) : 0;
      this.state.flashColor = '#ffaa55';
      this.state.shotLabel = 'CAM 04 // PROTOCOL ZERO';
      this.suppressLiveRadius = 0;

      if (this.fireOnce(4)) {
        this.playStinger('breach_drop');
        this.audio?.playReload();
      }

      this.updateHeroRig(scaledDt, sp.x, spY, sp.z, Math.PI * 0.5, 'idle', -0.03, false);

      if (u < 0.52) {
        // Tight reverse defiance close-up on hero's face & raised rifle
        const u1 = u / 0.52;
        this.applyCameraShot(
          camera,
          THREE.MathUtils.lerp(sp.x + 2.6, sp.x + 2.1, u1),
          spY + 1.66,
          sp.z + THREE.MathUtils.lerp(1.45, 0.95, u1),
          sp.x,
          spY + 1.52,
          sp.z,
          44
        );
      } else {
        // Whip-pan behind hero's right shoulder looking east down the smelting hall!
        const u2 = easeOutCubic((u - 0.52) / 0.48);
        this.applyCameraShot(
          camera,
          THREE.MathUtils.lerp(sp.x - 3.0, sp.x - 1.3, u2),
          spY + THREE.MathUtils.lerp(1.95, 1.68, u2),
          sp.z + THREE.MathUtils.lerp(0.9, 0.2, u2),
          sp.x + 20,
          spY + 1.48,
          sp.z,
          THREE.MathUtils.lerp(50, 60, u2)
        );
      }
    }
  }

  // =========================================================================
  // GENERIC GATE TRANSIT (FREE ROAM SEKTOR-9 -> WARD 5 FALLBACK)
  // =========================================================================

  private updateGenericTransit(
    scaledDt: number,
    camera: THREE.PerspectiveCamera,
    arena: ArenaData
  ): void {
    const t = this.elapsed;
    this.chopperControlled = false;
    this.heroControlled = true;
    this.state.timeScale = 1.0;
    this.state.desaturate = 0;
    this.state.flashAlpha = 0;
    this.state.musicIntensity = 0.78;

    if (this.fireOnce(0)) {
      this.audio?.playPickup();
      this.speakBeat(this.beat1Line, this.beat1VoiceRole, true, this.beat1ClipId);
    }

    if (t < GENERIC_TRANSIT_MIDPOINT || this.awaitingMidpointSwap) {
      const u = segmentU(t, 0, GENERIC_TRANSIT_MIDPOINT);
      const gf = arena.cinematicPoints.gateFocus;
      const gx = THREE.MathUtils.lerp(gf.x - 10, gf.x + 1, u);
      const gy = arena.getGroundHeight(gx, gf.z);
      this.state.shotLabel = 'CAM 01 // SECTOR TRANSIT';
      this.state.fadeAlpha = this.awaitingMidpointSwap
        ? 1
        : t > GENERIC_TRANSIT_MIDPOINT - 0.55
        ? easeInOutCubic(segmentU(t, GENERIC_TRANSIT_MIDPOINT - 0.55, GENERIC_TRANSIT_MIDPOINT))
        : 0;
      this.updateHeroRig(scaledDt, gx, gy, gf.z, Math.PI * 0.5, 'run', 0, false);
      this.applyCameraShot(
        camera,
        THREE.MathUtils.lerp(gf.x - 14, gf.x - 3, u),
        gf.y + 1.8,
        gf.z + 3.4,
        gx + 2,
        gy + 1.4,
        gf.z,
        54
      );
    } else {
      const u = segmentU(t, GENERIC_TRANSIT_MIDPOINT, GENERIC_TRANSIT_DURATION);
      const sp = arena.playerSpawn;
      const spY = arena.getGroundHeight(sp.x, sp.z);
      this.state.shotLabel = `CAM 02 // ${arena.name}`;
      this.state.fadeAlpha = t < GENERIC_TRANSIT_MIDPOINT + 0.45
        ? 1 - easeOutCubic(segmentU(t, GENERIC_TRANSIT_MIDPOINT, GENERIC_TRANSIT_MIDPOINT + 0.45))
        : 0;
      const hx = THREE.MathUtils.lerp(sp.x - 5, sp.x, easeOutCubic(u));
      this.updateHeroRig(scaledDt, hx, spY, sp.z, Math.PI * 0.5, u < 0.7 ? 'run' : 'idle', -0.04, false);
      this.applyCameraShot(
        camera,
        THREE.MathUtils.lerp(sp.x - 4.5, sp.x - 1.5, easeInOutCubic(u)),
        spY + 1.9,
        sp.z + THREE.MathUtils.lerp(2.2, 0.25, u),
        sp.x + 16,
        spY + 1.45,
        sp.z,
        58
      );
    }
  }

  // =========================================================================
  // CUTSCENE 4 — CH3 FINALE "SKYHOOK EXTRACTION" (`game_story.mp4` HOMAGE, 9.6s)
  // =========================================================================

  private updateSkyhookExtraction(
    safeDt: number,
    scaledDt: number,
    camera: THREE.PerspectiveCamera,
    arena: ArenaData
  ): void {
    const t = this.elapsed;
    const vfx = this.ctx?.vfx;
    const hx = arena.helipadCenter.x;
    const hz = arena.helipadCenter.z;
    this.chopperControlled = true;
    this.heroControlled = true;
    arena.chopper.group.visible = true;

    // Spin chopper rotors & rhythmic blade thump across all 5 shots
    this.spinChopperVisuals(arena, scaledDt, 2.6);
    this.tickChopperAudio(arena, safeDt);

    // Opening fade-in (0..0.35s) & finale fade-to-black (8.85..9.60s)
    if (t < 0.35) {
      this.state.fadeAlpha = 0.65 * (1 - easeOutCubic(t / 0.35));
    } else if (t > 8.85) {
      this.state.fadeAlpha = easeInOutCubic(segmentU(t, 8.85, SKYHOOK_DURATION));
    } else {
      this.state.fadeAlpha = 0;
    }

    // Pilot Skyhook radio call at t = 0.10s ("The whole pad's blowing — Jump! Jump now — I got you!")
    if (t >= 0.08 && this.fireOnce(0)) {
      this.speakBeat(this.beat1Line, 'overwatch', true, this.beat1ClipId);
    }

    if (t < 1.5) {
      // S1 (0.0–1.5s): Wide burning orange sky & incoming UH-60 banking hard!
      const u = segmentU(t, 0, 1.5);
      const ue = easeOutCubic(u);
      this.state.timeScale = 1.0;
      this.state.musicIntensity = 0.85;
      this.state.desaturate = 0;
      this.state.flashAlpha = 0;
      this.state.shotLabel = 'CAM 01 // EVAC-09 INBOUND';

      arena.chopper.group.position.set(
        THREE.MathUtils.lerp(hx + 51, hx + 31, ue),
        THREE.MathUtils.lerp(24.0, 18.0, ue),
        THREE.MathUtils.lerp(hz - 14, hz - 6, ue)
      );
      // Nose points west-southwest toward crane yard, banked aggressively
      arena.chopper.group.rotation.set(0.1, -Math.PI * 0.42, -0.28);

      this.updateHeroRig(scaledDt, hx - 16.5, 13.5, hz, Math.PI * 0.5, 'idle', 0.18, false);

      // Foreground hero silhouette on left-third + banking EVAC-09 in fiery sky on right-third (0:00 game_story.mp4 framing!)
      this.applyCameraShot(
        camera,
        hx - 21.5,
        14.8,
        hz + 3.2,
        THREE.MathUtils.lerp(hx + 22, hx + 16, ue),
        THREE.MathUtils.lerp(18.6, 16.8, ue),
        hz - 5.5,
        44
      );
    } else if (t < 3.2) {
      // S2 (1.5–3.2s): Full-speed sprint along exploding crane deck & HEROIC LEAP off the edge!
      const u = segmentU(t, 1.5, 3.2);
      const isLeap = t >= 2.7;
      const leapU = segmentU(t, 2.7, 3.2);
      this.state.timeScale = isLeap ? THREE.MathUtils.lerp(1.0, 0.55, leapU) : 1.0;
      this.state.musicIntensity = 0.92;
      this.state.desaturate = 0;
      this.state.shotLabel = isLeap ? 'CAM 02 // SKYHOOK LEAP' : 'CAM 02 // CRANE DECK SPRINT';

      // 3 sequential explosions erupting right behind hero's heels along the crane gantry!
      if (t >= 1.62 && this.fireOnce(1)) {
        _vfxPos.set(hx - 19, 13.8, hz);
        vfx?.spawnBurst(_vfxPos, 0xff6b1a, 32, 9.2, 1.9);
        vfx?.spawnShockwaveRing(_vfxPos, 7.5, 0xff8822, 0.45);
        this.audio?.playBarrelExplosion(_vfxPos);
        this.addShake(0.24);
      }
      if (t >= 2.12 && this.fireOnce(2)) {
        _vfxPos.set(hx - 14, 13.8, hz + 0.4);
        vfx?.spawnBurst(_vfxPos, 0xff7722, 34, 9.6, 1.95);
        vfx?.spawnShockwaveRing(_vfxPos, 8.2, 0xff9933, 0.45);
        this.audio?.playBarrelExplosion(_vfxPos);
        this.addShake(0.28);
      }
      if (t >= 2.62 && this.fireOnce(3)) {
        _vfxPos.set(hx - 8.5, 13.8, hz - 0.3);
        vfx?.spawnBurst(_vfxPos, 0xffaa33, 36, 10.2, 2.0);
        vfx?.spawnShockwaveRing(_vfxPos, 9.0, 0xffaa33, 0.48);
        this.audio?.playBarrelExplosion(_vfxPos);
        this.addShake(0.32);
      }

      // Brief explosive rim flashes
      const blastFlash =
        t >= 2.62 && t < 2.86
          ? 0.32 * (1 - segmentU(t, 2.62, 2.86))
          : t >= 2.12 && t < 2.34
          ? 0.24 * (1 - segmentU(t, 2.12, 2.34))
          : t >= 1.62 && t < 1.84
          ? 0.22 * (1 - segmentU(t, 1.62, 1.84))
          : 0;
      this.state.flashColor = '#ff9838';
      this.state.flashAlpha = blastFlash;

      // Chopper continues closing dive in the distance
      arena.chopper.group.position.set(
        THREE.MathUtils.lerp(hx + 31, hx + 25, u),
        THREE.MathUtils.lerp(18.0, 15.2, u),
        THREE.MathUtils.lerp(hz - 6, hz - 4.5, u)
      );
      arena.chopper.group.rotation.set(0.12, -Math.PI * 0.26, -0.3);

      // Hero sprints x = hx-17 -> hx-4 (36..49), then leaps off gantry edge at t=2.7s!
      const heroX = !isLeap
        ? THREE.MathUtils.lerp(hx - 17, hx - 4, segmentU(t, 1.5, 2.7))
        : THREE.MathUtils.lerp(hx - 4, hx - 2, leapU);
      const heroY = !isLeap ? 13.5 : 13.5 + Math.sin(leapU * Math.PI * 0.85) * 0.95;
      const leapPitch = isLeap ? THREE.MathUtils.lerp(0, 0.45, leapU) : 0;
      this.updateHeroRig(scaledDt, heroX, heroY, hz, Math.PI * 0.5, 'run', 0, false, 0, leapPitch, 0, !isLeap);

      this.applyCameraShot(
        camera,
        THREE.MathUtils.lerp(hx - 19, hx - 6.5, u),
        THREE.MathUtils.lerp(15.2, 14.9, u),
        THREE.MathUtils.lerp(hz + 2.2, hz + 1.8, u),
        heroX + 3.5,
        heroY + 1.0,
        hz,
        54
      );
    } else if (t < 5.4) {
      // S3 (3.2–5.4s): 0.28x slow-mo 2-angle Halo Infinite free-fall!
      const u = segmentU(t, 3.2, 5.4);
      this.state.timeScale = 0.28;
      this.state.musicIntensity = 1.0;
      this.state.desaturate = 0;
      this.state.flashAlpha = 0;

      if (this.fireOnce(4)) {
        this.playStinger('slowmo_boom');
      }

      // Billowing furnace flames & rising embers surging far below!
      this.emberPulseTimer -= safeDt;
      if (this.emberPulseTimer <= 0) {
        this.emberPulseTimer = 0.34;
        _vfxPos.set(hx + 2 + Math.sin(this.visualClock * 2.7) * 4.5, 1.6, hz + Math.cos(this.visualClock * 3.1) * 3.5);
        vfx?.spawnBurst(_vfxPos, 0xff5500, 22, 6.2, 2.3);
      }

      // Hero ballistic free-fall arc: x = hx-2 -> hx+6 (51 -> 59), y = 13.8 -> 7.6
      const heroX = THREE.MathUtils.lerp(hx - 2.0, hx + 6.0, u);
      const heroY = 13.8 - 6.2 * (0.25 * u + 0.75 * u * u);
      const divePitch = THREE.MathUtils.lerp(0.45, 1.18, easeOutCubic(u));
      const diveRoll = Math.sin(u * Math.PI * 1.5) * 0.16;
      this.updateHeroRig(scaledDt, heroX, heroY, hz, Math.PI * 0.5, 'run', 0, false, 0, divePitch, diveRoll, false);

      // Chopper diving aggressively toward intercept altitude below
      arena.chopper.group.position.set(
        THREE.MathUtils.lerp(hx + 25, hx + 16, u),
        THREE.MathUtils.lerp(15.2, 9.2, u),
        THREE.MathUtils.lerp(hz - 4.5, hz - 2.2, u)
      );
      arena.chopper.group.rotation.set(0.08, 0.12, -0.32);

      if (t < 4.3) {
        // S3a (3.2–4.3s): Front-low hero closeup against orange burning sky
        this.state.shotLabel = 'CAM 03A // FREE-FALL CLOSEUP';
        this.applyCameraShot(camera, hx + 5.2, 9.4, hz + 5.4, heroX, heroY + 0.4, hz, 48, -0.06);
      } else {
        // S3b (4.3–5.4s): Bird's-eye top-down plunging toward churning flames below!
        this.state.shotLabel = 'CAM 03B // INTO THE FLAMES';
        this.applyCameraShot(camera, heroX - 1.4, heroY + 6.4, hz + 1.0, heroX + 0.8, 1.5, hz, 52, 0.04);
      }
    } else if (t < 7.6) {
      // S4 (5.4–7.6s): Hollow UH-60 swoops low underneath & catches hero cleanly onto cargo deck (0, 1.45, -0.4)!
      const u = segmentU(t, 5.4, 7.6);
      const catchSec = 6.95;
      const caught = t >= catchSec;
      this.state.timeScale = caught ? 0.65 : THREE.MathUtils.lerp(0.45, 0.75, segmentU(t, 5.4, catchSec));
      this.state.musicIntensity = 0.96;
      this.state.desaturate = 0;

      // Chopper swoops into catch pose at (hx + 9, 5.9, hz) with nose (+Z) pointing ~+Z/+X (yaw = +0.22 rad)
      // so the wide-open Starboard (-X) sliding cargo door faces straight WEST toward the diving hero!
      const swoopU = easeOutCubic(segmentU(t, 5.4, 6.95));
      const settleU = segmentU(t, 6.95, 7.6);
      _chopperPos.set(
        THREE.MathUtils.lerp(hx + 16.0, hx + 9.0, swoopU) + settleU * 1.4,
        THREE.MathUtils.lerp(9.2, 5.9, swoopU) + settleU * 0.45,
        THREE.MathUtils.lerp(hz - 2.2, hz, swoopU)
      );
      _chopperEuler.set(
        THREE.MathUtils.lerp(0.08, -0.04, swoopU),
        THREE.MathUtils.lerp(0.12, 0.22, swoopU),
        THREE.MathUtils.lerp(-0.32, -0.14, swoopU),
        'YXZ'
      );
      arena.chopper.group.position.copy(_chopperPos);
      arena.chopper.group.rotation.copy(_chopperEuler);
      _chopperScale.copy(arena.chopper.group.scale);
      _chopperQuat.setFromEuler(_chopperEuler);
      _chopperMat.compose(_chopperPos, _chopperQuat, _chopperScale);

      // Compute exact world position of chopper-local cargo bay deck (slideX, 1.45, -0.4)
      const slideU = caught ? easeOutCubic(segmentU(t, catchSec, 7.45)) : 0;
      const localSlideX = THREE.MathUtils.lerp(-0.72, CHOPPER_CARGO_DECK_LOCAL.x, slideU);
      _bayWorldPos.set(localSlideX, CHOPPER_CARGO_DECK_LOCAL.y, CHOPPER_CARGO_DECK_LOCAL.z).applyMatrix4(_chopperMat);

      if (!caught) {
        // Hero streaks cleanly from free-fall right through the open starboard cargo door onto deck!
        const dropU = easeInQuad(segmentU(t, 5.4, catchSec));
        const heroX = THREE.MathUtils.lerp(hx + 6.0, _bayWorldPos.x, dropU);
        const heroY = THREE.MathUtils.lerp(7.6, _bayWorldPos.y + 0.1, dropU);
        const heroZ = THREE.MathUtils.lerp(hz, _bayWorldPos.z, dropU);
        const divePitch = THREE.MathUtils.lerp(1.18, 0.35, dropU);
        this.updateHeroRig(scaledDt, heroX, heroY, heroZ, Math.PI * 0.5, 'run', 0, false, 0, divePitch, 0, false);
        this.state.flashAlpha = 0;
      } else {
        // THE CATCH! Massive golden spark shower + metallic deck clang + skyhook_catch stinger!
        if (this.fireOnce(5)) {
          this.playStinger('skyhook_catch');
          this.audio?.playShieldRicochet(_bayWorldPos);
          vfx?.spawnBurst(_bayWorldPos, 0xffcc44, 42, 8.5, 1.28);
          vfx?.spawnBurst(_bayWorldPos, 0xff8822, 26, 6.2, 1.15);
          this.addShake(0.28);
        }
        // Continuous deck-slide sparks during braced slide
        if (t < 7.45) {
          this.emberPulseTimer -= safeDt;
          if (this.emberPulseTimer <= 0) {
            this.emberPulseTimer = 0.14;
            vfx?.spawnBurst(_bayWorldPos, 0xffd866, 18, 6.8, 1.05);
          }
        }
        this.state.flashColor = '#ffd87a';
        this.state.flashAlpha = t < 7.22 ? 0.52 * (1 - segmentU(t, catchSec, 7.22)) : 0;

        this.updateHeroRig(
          scaledDt,
          _bayWorldPos.x,
          _bayWorldPos.y,
          _bayWorldPos.z,
          _chopperEuler.y - Math.PI * 0.5,
          'crouch_idle',
          -0.06,
          true
        );
      }

      if (t < 6.5) {
        // S4a (5.4–6.5s): Side-profile swoop watching UH-60 roar underneath diving hero
        this.state.shotLabel = 'CAM 04A // EVAC-09 SWOOP';
        this.applyCameraShot(
          camera,
          hx + 7.2,
          7.3,
          hz + 10.6,
          THREE.MathUtils.lerp(hx + 8.5, _chopperPos.x, 0.65),
          THREE.MathUtils.lerp(8.2, _chopperPos.y + 1.4, u),
          hz,
          44,
          -0.05
        );
      } else {
        // S4b (6.5–7.6s): Rear-quarter cargo-bay catch angle framing hero landing inside glowing open deck!
        this.state.shotLabel = 'CAM 04B // CARGO BAY CATCH';
        this.applyCameraShot(
          camera,
          hx + 3.4,
          8.5,
          hz - 5.6,
          _bayWorldPos.x,
          _bayWorldPos.y + 0.75,
          _bayWorldPos.z,
          50
        );
      }
    } else {
      // S5 (7.6–9.6s): 0.18x monochrome spark freeze (0:25-0:26 homage!) -> steep skyward bank + ending VO!
      const isFreeze = t < 8.4;
      const bankU = easeInOutCubic(segmentU(t, 8.4, SKYHOOK_DURATION));

      if (isFreeze) {
        this.state.timeScale = 0.18;
        this.state.desaturate = 0.85;
        this.state.musicIntensity = 0.92;
        this.state.shotLabel = 'CAM 05A // SKYHOOK LOCK';
      } else {
        this.state.timeScale = THREE.MathUtils.lerp(0.22, 1.0, easeOutCubic(bankU));
        this.state.desaturate = 0.85 * (1 - easeOutCubic(segmentU(t, 8.4, 8.9)));
        this.state.musicIntensity = THREE.MathUtils.lerp(0.95, 0.72, bankU);
        this.state.shotLabel = 'CAM 05B // DAWN EXTRACTION';
      }

      // Chopper hovers slightly during 0.18x freeze, then rockets steeply skyward over burning Sektor-9!
      _chopperPos.set(
        THREE.MathUtils.lerp(hx + 10.4, hx + 40.0, bankU),
        THREE.MathUtils.lerp(6.35, 30.5, bankU),
        THREE.MathUtils.lerp(hz, hz - 16.5, bankU)
      );
      _chopperEuler.set(
        THREE.MathUtils.lerp(-0.04, -0.18, bankU),
        THREE.MathUtils.lerp(0.22, Math.PI * 0.62, bankU),
        THREE.MathUtils.lerp(-0.14, -0.28, bankU),
        'YXZ'
      );
      arena.chopper.group.position.copy(_chopperPos);
      arena.chopper.group.rotation.copy(_chopperEuler);
      _chopperScale.copy(arena.chopper.group.scale);
      _chopperQuat.setFromEuler(_chopperEuler);
      _chopperMat.compose(_chopperPos, _chopperQuat, _chopperScale);

      _bayWorldPos.copy(CHOPPER_CARGO_DECK_LOCAL).applyMatrix4(_chopperMat);

      // Trigger golden spark freeze spray + hero_swell + branching Ending VO!
      if (this.fireOnce(6)) {
        vfx?.spawnBurst(_bayWorldPos, 0xffdd66, 36, 7.2, 1.2);
        this.playStinger('hero_swell');
        this.state.dialogueSpeaker = '';
        this.state.dialogueLine = '';
        this.speakBeat(this.activeEndingLine, 'overwatch', true, this.activeEndingClipId);
      }
      this.state.flashColor = '#fff2cc';
      this.state.flashAlpha = t < 7.82 ? 0.34 * (1 - segmentU(t, 7.6, 7.82)) : 0;

      // Hero stays locked cleanly onto hollow cargo bay deck (0, 1.45, -0.4) throughout freeze & ascent!
      this.updateHeroRig(
        scaledDt,
        _bayWorldPos.x,
        _bayWorldPos.y,
        _bayWorldPos.z,
        _chopperEuler.y - Math.PI * 0.5,
        'crouch_idle',
        -0.04,
        true
      );

      if (isFreeze) {
        // S5a: Tight close-up right outside the open port cargo door amidst frozen golden sparks!
        const freezeU = segmentU(t, 7.6, 8.4);
        _freezeCamWorld
          .set(
            CHOPPER_FREEZE_CAM_LOCAL.x - freezeU * 0.55,
            CHOPPER_FREEZE_CAM_LOCAL.y + freezeU * 0.12,
            CHOPPER_FREEZE_CAM_LOCAL.z + freezeU * 0.25
          )
          .applyMatrix4(_chopperMat);
        _freezeLookWorld.copy(CHOPPER_FREEZE_LOOK_LOCAL).applyMatrix4(_chopperMat);
        this.applyCameraShot(
          camera,
          _freezeCamWorld.x,
          _freezeCamWorld.y,
          _freezeCamWorld.z,
          _freezeLookWorld.x,
          _freezeLookWorld.y,
          _freezeLookWorld.z,
          40,
          -0.04
        );
      } else {
        // S5b: Heroic wide pull-back watching EVAC-09 rocket skyward over burning Sektor-9!
        this.applyCameraShot(
          camera,
          hx - 1.0,
          12.0,
          hz + 18.5,
          _chopperPos.x,
          _chopperPos.y + 1.4,
          _chopperPos.z,
          THREE.MathUtils.lerp(46, 40, bankU)
        );
      }
    }
  }

  // =========================================================================
  // UH-60 BLACK HAWK FAST TRANSIT FLYOVER (6.6s, GUARANTEED TERRAIN CLEARANCE)
  // =========================================================================

  private updateHeliTransit(
    safeDt: number,
    camera: THREE.PerspectiveCamera,
    arena: ArenaData
  ): void {
    const ch = arena.chopper?.group;
    const curve = this.heliFlightPath;
    const getG = this.heliGetGroundHeight;
    if (!ch || !curve || !getG) return;

    const vfx = this.ctx?.vfx;
    const t = this.elapsed;
    const dur = HELI_TRANSIT_DURATION;
    const totalU = clamp01(t / dur);

    // Subtle fade-in / fade-out envelope so cut-in and landing handoff feel seamless
    if (t < 0.35) {
      this.state.fadeAlpha = 0.55 * (1 - easeOutCubic(segmentU(t, 0, 0.35)));
    } else if (t > dur - 0.42) {
      this.state.fadeAlpha = 0.65 * easeInQuad(segmentU(t, dur - 0.42, dur));
    } else {
      this.state.fadeAlpha = 0;
    }

    // Phase windows:
    //   0.00 -> 1.05s: Vertical climb (+16m off fromPad with rotor wash mist/spray)
    //   0.78 -> 5.45s: Curved valley-crossing spline (guaranteed >= +22m AGL over ridges & conifers)
    //   5.20 -> 6.60s: Deceleration flare & vertical touchdown onto toPad with rotor wash mist
    const takeoffEnd = 1.05;
    const cruiseStart = 0.78;
    const cruiseEnd = 5.45;
    const landStart = 5.2;

    const cruiseU = easeInOutCubic(segmentU(t, cruiseStart, cruiseEnd));
    curve.getPoint(cruiseU, _heliPos);

    let pitchTarget = 0.02;
    let rollTarget = 0;
    let yawTarget = this.heliChordYaw;

    if (t < takeoffEnd) {
      const upU = easeOutCubic(segmentU(t, 0, takeoffEnd));
      const verticalY = THREE.MathUtils.lerp(this.heliFromGroundY + 0.15, _heliPos.y, upU);
      const blendH = easeInOutCubic(segmentU(t, cruiseStart, takeoffEnd));
      _heliPos.x = THREE.MathUtils.lerp(this.heliFromPad.x, _heliPos.x, blendH);
      _heliPos.z = THREE.MathUtils.lerp(this.heliFromPad.z, _heliPos.z, blendH);
      _heliPos.y = verticalY;
      pitchTarget = THREE.MathUtils.lerp(0.02, 0.19, easeInOutCubic(segmentU(t, 0.25, takeoffEnd)));
    } else if (t > landStart) {
      const downU = easeInOutCubic(segmentU(t, landStart, dur));
      const blendH = easeInOutCubic(segmentU(t, landStart, cruiseEnd));
      _heliPos.x = THREE.MathUtils.lerp(_heliPos.x, this.heliToPad.x, blendH);
      _heliPos.z = THREE.MathUtils.lerp(_heliPos.z, this.heliToPad.z, blendH);
      _heliPos.y = THREE.MathUtils.lerp(_heliPos.y, this.heliToGroundY + 0.15, downU);
      // Black Hawk braking flare nose-up then level on touchdown
      pitchTarget =
        t < dur - 0.55
          ? THREE.MathUtils.lerp(0.18, -0.11, easeOutCubic(segmentU(t, landStart, dur - 0.55)))
          : THREE.MathUtils.lerp(-0.11, 0.0, easeInOutCubic(segmentU(t, dur - 0.55, dur)));
    } else {
      pitchTarget = 0.19 + Math.sin(t * 2.1) * 0.018;
    }

    // Never allow hull below terrain/pad clearance at any intermediate frame
    const groundHere = getG(_heliPos.x, _heliPos.z);
    if (t >= takeoffEnd && t <= landStart) {
      _heliPos.y = Math.max(_heliPos.y, groundHere + 18);
    } else {
      _heliPos.y = Math.max(_heliPos.y, groundHere + 0.15);
    }

    // Heading & dynamic banking roll from spline tangent curvature
    const tA = clamp01(cruiseU - 0.025);
    const tB = clamp01(cruiseU + 0.025);
    curve.getTangent(tA, _heliTanA);
    curve.getTangent(tB, _heliTanB);
    curve.getTangent(cruiseU, _heliFwd);
    if (Math.hypot(_heliFwd.x, _heliFwd.z) > 0.02) {
      yawTarget = Math.atan2(_heliFwd.x, _heliFwd.z);
    }
    _heliCross.crossVectors(_heliTanA, _heliTanB);
    const envBank =
      t < takeoffEnd
        ? easeInOutCubic(segmentU(t, 0.35, takeoffEnd))
        : t > landStart
        ? 1 - easeInOutCubic(segmentU(t, landStart, dur))
        : 1;
    // Combine curvature bank + subtle storm-wind banking roll (matching biome_uh60_insertion_ref.jpg)
    rollTarget =
      (THREE.MathUtils.clamp(_heliCross.y * 2.6, -0.24, 0.24) + Math.sin(cruiseU * Math.PI * 2) * 0.07) * envBank;

    // Smooth angle interpolation (shortest angular path)
    let yawDiff = yawTarget - this.heliCurYaw;
    while (yawDiff > Math.PI) yawDiff -= Math.PI * 2;
    while (yawDiff < -Math.PI) yawDiff += Math.PI * 2;
    this.heliCurYaw += yawDiff * Math.min(1, safeDt * 6.5);

    ch.position.copy(_heliPos);
    ch.rotation.order = 'YXZ';
    ch.rotation.set(pitchTarget, this.heliCurYaw, rollTarget);

    // Rotor spin, strobe, spotlight sweep & long-range spatial rotor thump (maxDistM = 120m!)
    this.spinChopperVisuals(arena, safeDt, 1.8);
    this.tickChopperAudio(arena, safeDt, 120);

    // Rotor wash mist/spray particles on wet helipad at takeoff & touchdown
    const agl = _heliPos.y - groundHere;
    if (this.fireOnce(0)) {
      _heliMistPos.set(this.heliFromPad.x, this.heliFromGroundY + 0.35, this.heliFromPad.z);
      vfx?.spawnTacticalSmokeCloud(_heliMistPos, 5.2, 2.3);
      vfx?.spawnShockwaveRing(_heliMistPos, 8.5, 0xcbd5e1, 0.9);
    }
    if (t >= landStart + 0.35 && this.fireOnce(1)) {
      _heliMistPos.set(this.heliToPad.x, this.heliToGroundY + 0.35, this.heliToPad.z);
      vfx?.spawnTacticalSmokeCloud(_heliMistPos, 5.6, 2.2);
      vfx?.spawnShockwaveRing(_heliMistPos, 9.0, 0xcbd5e1, 0.9);
    }
    if (agl < 13.5) {
      this.heliWashTimer -= safeDt;
      if (this.heliWashTimer <= 0) {
        this.heliWashTimer = 0.16;
        _heliMistPos.set(_heliPos.x, groundHere + 0.28, _heliPos.z);
        vfx?.spawnBurst(_heliMistPos, 0xd4dde5, 8, 5.2, 0.95);
      }
    }

    // Notify main loop for WorldStreamer + sun target updates
    this.heliOnProgress?.(_heliPos, totalU);

    // External chase / wing-3/4 follow camera framing Black Hawk over pines, valley & live SkyDome clouds
    const sinY = Math.sin(this.heliCurYaw);
    const cosY = Math.cos(this.heliCurYaw);
    _heliRight.set(cosY, 0, -sinY); // +X port side relative to +Z nose
    const wingSign = (this.heliFromPad.x + this.heliToPad.z) >= 0 ? -1 : 1;

    // Blend camera framing from hero front-3/4 takeoff view -> rear wing chase -> side-low landing flare
    const toChaseU = easeInOutCubic(segmentU(t, 0.65, 2.0));
    const toLandU = easeInOutCubic(segmentU(t, landStart - 0.35, dur - 0.3));

    const offFwd = THREE.MathUtils.lerp(
      THREE.MathUtils.lerp(8.5, -17.5, toChaseU),
      -12.0,
      toLandU
    );
    const offSide = THREE.MathUtils.lerp(
      THREE.MathUtils.lerp(13.5 * wingSign, 10.5 * wingSign, toChaseU),
      13.0 * wingSign,
      toLandU
    );
    const offUp = THREE.MathUtils.lerp(
      THREE.MathUtils.lerp(-1.2, 5.8, toChaseU),
      2.6,
      toLandU
    );

    _heliCam.set(
      _heliPos.x + sinY * offFwd + _heliRight.x * offSide,
      _heliPos.y + offUp,
      _heliPos.z + cosY * offFwd + _heliRight.z * offSide
    );
    const camGround = getG(_heliCam.x, _heliCam.z);
    if (_heliCam.y < camGround + 4.2) {
      _heliCam.y = camGround + 4.2;
    }

    // Look slightly ahead of the Black Hawk nose into the valley horizon / helipad
    const lookAhead = THREE.MathUtils.lerp(0.8, 7.5, toChaseU * (1 - toLandU));
    _heliLook.set(
      _heliPos.x + sinY * lookAhead,
      _heliPos.y + THREE.MathUtils.lerp(0.8, -0.6, toChaseU),
      _heliPos.z + cosY * lookAhead
    );

    this.state.shotLabel =
      t < takeoffEnd
        ? `LIFTOFF // ${this.heliFromLabel} → ${this.heliToLabel}`
        : t > landStart
        ? `APPROACH // ${this.heliToLabel}`
        : `EN ROUTE // ${this.heliFromLabel} → ${this.heliToLabel}`;

    const fov = THREE.MathUtils.lerp(56, 62, toChaseU * (1 - toLandU * 0.5));
    const camRoll = THREE.MathUtils.clamp(rollTarget * 0.28, -0.06, 0.06);
    this.applyCameraShot(
      camera,
      _heliCam.x,
      _heliCam.y,
      _heliCam.z,
      _heliLook.x,
      _heliLook.y,
      _heliLook.z,
      fov,
      camRoll
    );
  }

  // =========================================================================
  // MAIN FRAME UPDATE (ZERO PER-FRAME ALLOCATIONS!)
  // =========================================================================

  /**
   * Advances the active 3D cutscene choreography and returns `true` while the cutscene owns `camera`.
   * Zero per-frame heap allocations.
   */
  public update(dt: number, camera: THREE.PerspectiveCamera): boolean {
    if (!this.state.active) return false;

    const safeDt = Math.min(0.05, Math.max(0, dt));
    if (this.awaitingMidpointSwap) {
      this.swapWaitTimer += safeDt;
      // Safety fallback if a swap promise somehow stalls > 8s
      if (this.swapWaitTimer > 8.0) {
        this.awaitingMidpointSwap = false;
      }
    } else {
      this.elapsed += safeDt;
    }

    const scaledDt = safeDt * Math.max(0.05, Math.min(2.0, this.state.timeScale));
    this.visualClock += scaledDt;
    this.shakeAmp = Math.max(0, this.shakeAmp - safeDt * 1.45);
    this.state.progress = Math.min(1, this.elapsed / Math.max(0.01, this.duration));

    // Auto-fade big center-upper title card cleanly (suppressed entirely during heli_transit so UH-60 stays unobstructed)
    let tAlpha = 0;
    if (this.variant !== 'heli_transit') {
      if (this.elapsed >= 0.15 && this.elapsed < 0.55) {
        tAlpha = easeOutCubic(segmentU(this.elapsed, 0.15, 0.55));
      } else if (this.elapsed >= 0.55 && this.elapsed < 2.15) {
        tAlpha = 1.0;
      } else if (this.elapsed >= 2.15 && this.elapsed < 2.75) {
        tAlpha = 1.0 - easeInOutCubic(segmentU(this.elapsed, 2.15, 2.75));
      } else if (this.variant === 'skyhook_extraction' && this.elapsed >= 8.55) {
        // Gentle cinematic title reprise during wide skyward climb pull-out (after 0.18x monochrome freeze ends!)
        const inU = easeOutCubic(segmentU(this.elapsed, 8.55, 8.92));
        const outU = this.elapsed > 9.15 ? 1.0 - easeInOutCubic(segmentU(this.elapsed, 9.15, SKYHOOK_DURATION)) : 1.0;
        tAlpha = 0.92 * inU * outU;
      }
    }
    this.state.titleAlpha = tAlpha;

    // Fire gate-transit midpoint swap exactly when reaching midpointSec
    if (
      this.state.kind === 'gate_transit' &&
      !this.midpointFired &&
      this.elapsed >= this.midpointSec
    ) {
      this.elapsed = this.midpointSec;
      this.triggerMidpointSwapIfReady();
    }

    const arena = this.activeArena ?? this.ctx?.getArena?.() ?? null;
    if (arena) {
      if (this.variant === 'ward5_breach') {
        this.updateWard5Breach(safeDt, scaledDt, camera, arena);
      } else if (this.variant === 'chapter_generic') {
        this.updateGenericChapterIntro(scaledDt, camera, arena);
      } else if (this.variant === 'convoy_breakout') {
        this.updateConvoyBreakout(scaledDt, camera, arena);
      } else if (this.variant === 'into_the_furnace') {
        this.updateIntoTheFurnace(safeDt, scaledDt, camera, arena);
      } else if (this.variant === 'transit_generic') {
        this.updateGenericTransit(scaledDt, camera, arena);
      } else if (this.variant === 'skyhook_extraction') {
        this.updateSkyhookExtraction(safeDt, scaledDt, camera, arena);
      } else if (this.variant === 'heli_transit') {
        this.updateHeliTransit(safeDt, camera, arena);
      }
    }

    if (!this.awaitingMidpointSwap && this.elapsed >= this.duration) {
      const completeCb = this.onCompleteCb;
      const swapped = this.arenaSwappedDuringCutscene;
      // Reset camera up cleanly before handing back to CameraController
      camera.up.set(0, 1, 0);
      this.disposeStuntCast();
      this.restoreSnapshots(swapped);
      this.clearVisualState(1);
      this.onMidpointSwapCb = null;
      this.onCompleteCb = null;
      this.activeArena = null;
      completeCb?.();
      return false;
    }

    return true;
  }
}
