import * as THREE from 'three';
import storyData from '../data/storyModules.json';
import type { AudioManager } from '../engine/AudioManager';
import type { ArenaData } from '../world/ArenaTypes';

export type CinematicKind = 'chapter_intro' | 'gate_transit' | 'ending_flyout';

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

export type StoryVoiceRole = 'player_male' | 'player_female' | 'aegis' | 'overwatch' | 'soldier';

type VoiceAudioBridge = Omit<AudioManager, 'speakVoiceLine'> & {
  speakVoiceLine?: (
    text: string,
    voiceRole: StoryVoiceRole,
    interrupt?: boolean,
    clipId?: string
  ) => void;
  stopVoice?: () => void;
  playRadioChirp?: (style?: 'comms' | 'aegis' | 'overwatch') => void;
};

const CHAPTER_INTRO_DURATION = 13.4;
const GATE_TRANSIT_DURATION = 2.6;
const GATE_TRANSIT_MIDPOINT = 1.35;
const ENDING_FLYOUT_DURATION = 5.5;

function easeInOutCubic(t: number): number {
  const c = t < 0 ? 0 : t > 1 ? 1 : t;
  return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) * 0.5;
}

function easeOutCubic(t: number): number {
  const c = t < 0 ? 0 : t > 1 ? 1 : t;
  return 1 - Math.pow(1 - c, 3);
}

function sanitizeSpokenLine(raw: string): string {
  return raw
    .replace(/^\[[^\]]+\]\s*/g, '')
    .replace(/→/g, ' to ')
    .replace(/\/\//g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function normalizeSurvivorClipPrefix(survivorId: string): 'marcus' | 'elena' | 'leo' | 'talia' | 'jax' {
  const lower = survivorId.toLowerCase();
  if (lower === 'elena' || lower === 'leo' || lower === 'talia' || lower === 'jax') {
    return lower;
  }
  return 'marcus';
}

function resolveGateTransitClipId(arenaId: string, nextArenaName: string): string {
  const upper = nextArenaName.toUpperCase();
  if (arenaId === 'ward5' || upper.includes('SECTOR 7')) return 'voss_ch2';
  if (arenaId === 'sector7' || upper.includes('SEKTOR')) return 'aegis_gate_open';
  return 'aegis_gate_open';
}

function resolveEndingClipId(endingTitle: string, endingId?: string): string {
  const probe = `${endingId ?? ''} ${endingTitle}`.toUpperCase();
  if (probe.includes('TRUTH') || probe.includes('BROADCAST')) return 'ending_truth';
  if (probe.includes('SCORCH') || probe.includes('PROTOCOL ZERO')) return 'ending_scorched';
  return 'ending_cold';
}

function resolveSurvivorVoiceRole(survivorId: string): StoryVoiceRole {
  return survivorId === 'elena' || survivorId === 'talia' ? 'player_female' : 'player_male';
}

function resolveBeatVoiceRole(speaker: string, survivorId?: string): StoryVoiceRole {
  const upper = speaker.toUpperCase();
  if (upper.includes('VANCE') || upper.includes('WARDEN')) {
    return 'soldier';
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
  if (upper.includes('ELENA') || upper.includes('SENTRY') || upper.includes('TALIA') || upper.includes('DOC')) {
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

/**
 * Zero-allocation 3D Cinematic Cutscene Engine.
 * Drives smooth Bezier / cubic-eased 3D camera sweeps directly over the live arena for:
 * - Chapter Intro Flyovers with Edge Neural TTS intercom/radio alerts + solo survivor monologues (`playChapterIntro`)
 * - Seamless East Transit Gate Push-Through & Arena Swap (`playGateTransition`)
 * - Ascending UH-60 Black Hawk Ending Flyout Orbit (`playEndingFlyout`)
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
    skippable: true
  };

  private audio: VoiceAudioBridge | null;
  private activeArena: ArenaData | null = null;
  private elapsed = 0;
  private duration = CHAPTER_INTRO_DURATION;
  private visualClock = 0;
  private chopperPulseTimer = 0;
  private midpointFired = false;
  private beat2Applied = false;

  private beat1Speaker = '';
  private beat1Line = '';
  private beat1VoiceRole: StoryVoiceRole = 'aegis';
  private beat1ClipId: string | undefined = undefined;
  private beat2Speaker = '';
  private beat2Line = '';
  private beat2VoiceRole: StoryVoiceRole = 'player_male';
  private beat2ClipId: string | undefined = undefined;
  private beat2SwitchSec = 4.2;

  private onMidpointSwapCb: (() => void) | null = null;
  private onCompleteCb: (() => void) | null = null;

  // Persistent zero-allocation scratch vectors for smooth camera choreography
  private readonly _startPos = new THREE.Vector3();
  private readonly _midPos = new THREE.Vector3();
  private readonly _endPos = new THREE.Vector3();
  private readonly _lookStart = new THREE.Vector3();
  private readonly _lookEnd = new THREE.Vector3();
  private readonly _tmpA = new THREE.Vector3();
  private readonly _tmpB = new THREE.Vector3();
  private readonly _camPos = new THREE.Vector3();
  private readonly _lookPos = new THREE.Vector3();

  constructor(audio?: AudioManager) {
    this.audio = (audio as unknown as VoiceAudioBridge | undefined) ?? null;
  }

  public isActive(): boolean {
    return this.state.active;
  }

  public getState(): CinematicState {
    return this.state;
  }

  private speakBeat(line: string, role: StoryVoiceRole, interrupt = true, clipId?: string): void {
    const clean = sanitizeSpokenLine(line);
    if (!clean) return;
    this.audio?.speakVoiceLine?.(clean, role, interrupt, clipId);
  }

  private stopVoice(): void {
    this.audio?.stopVoice?.();
  }

  private clearVisualState(progressValue = 0): void {
    this.state.active = false;
    this.state.fadeAlpha = 0;
    this.state.progress = progressValue;
    this.state.eyebrow = '';
    this.state.title = '';
    this.state.subtitle = '';
    this.state.dialogueSpeaker = '';
    this.state.dialogueLine = '';
  }

  /**
   * Plays an ~8.6s sweeping 3D aerial intro over the active arena with 2 timed spoken narrative beats
   * (crisp <=3.8s external intercom/Vance alert + 4.2s selected solo survivor Edge Neural TTS chapter monologue).
   */
  public playChapterIntro(
    arena: ArenaData,
    chapterNum: number,
    survivorId: string,
    onComplete: () => void
  ): void {
    this.stopVoice();

    const chClamped = Math.max(1, Math.min(3, Math.round(chapterNum)));
    const chapters = (storyData as unknown as { campaignChapters?: CampaignChapterEntry[] }).campaignChapters ?? [];
    const narratives =
      (storyData as unknown as { characterNarratives?: Record<string, CharacterNarrativeEntry> })
        .characterNarratives ?? {};

    const chapter =
      chapters.find((c) => c.chapter === chClamped) ??
      chapters.find((c) => c.arenaId === arena.id) ??
      chapters[0];
    const charEntry = narratives[survivorId] ?? narratives.marcus;

    this.activeArena = arena;
    this.elapsed = 0;
    this.duration = CHAPTER_INTRO_DURATION;
    this.midpointFired = false;
    this.beat2Applied = false;
    this.onMidpointSwapCb = null;
    this.onCompleteCb = onComplete;

    // Populate camera waypoints from arena.cinematicPoints (zero allocations)
    const cp = arena.cinematicPoints;
    this._startPos.copy(cp.introStart);
    this._midPos.copy(cp.introMid);
    this._endPos.copy(cp.introEnd);
    this._lookStart.copy(cp.lookTarget);
    this._lookEnd.set(arena.playerSpawn.x + 12, arena.playerSpawn.y + 1.5, arena.playerSpawn.z);

    // Beat 1: Friendly Overwatch / EVAC-09 radio briefing; Beat 2: Solo survivor internal monologue
    const introBeats = chapter?.introBeats ?? [];
    this.beat1Speaker = introBeats[0]?.speaker ?? 'DR. VOSS · RADIO';
    this.beat1Line =
      introBeats[0]?.line ??
      `Entering ${arena.name}. Containment protocols active — break out alone and reach the East Transit Gate.`;
    this.beat1VoiceRole = resolveBeatVoiceRole(this.beat1Speaker);
    this.beat1ClipId = introBeats[0]?.clipId ?? (chClamped === 3 ? 'pilot_inbound' : `voss_ch${chClamped}`);

    const chKey = String(chClamped);
    const survivorPrefix = normalizeSurvivorClipPrefix(survivorId);
    this.beat2Speaker = charEntry?.callsign ?? survivorId.toUpperCase();
    this.beat2Line =
      charEntry?.chapterIntros?.[chKey] ??
      introBeats[1]?.line ??
      'I am on my own in this sector. Keep moving toward the extraction route.';
    this.beat2VoiceRole = resolveSurvivorVoiceRole(survivorId);
    this.beat2ClipId = `${survivorPrefix}_ch${chClamped}`;
    this.beat2SwitchSec = introBeats[1]?.atSec && introBeats[1].atSec > 1.5 ? introBeats[1].atSec : 8.0;

    this.state.active = true;
    this.state.kind = 'chapter_intro';
    this.state.eyebrow = chapter?.eyebrow ?? `CHAPTER ${chClamped} · ${arena.name}`;
    this.state.title = chapter?.title ?? arena.name;
    this.state.subtitle = chapter?.subtitle ?? 'FALSE POSITIVE · STORY CAMPAIGN';
    this.state.dialogueSpeaker = this.beat1Speaker;
    this.state.dialogueLine = this.beat1Line;
    this.state.progress = 0;
    this.state.fadeAlpha = 1;
    this.state.skippable = true;

    if (this.audio) {
      if (chClamped === 1) {
        this.audio.playBioScannerAlert();
      } else {
        this.audio.playBossAlert();
      }
      this.speakBeat(this.beat1Line, this.beat1VoiceRole, true, this.beat1ClipId);
    }
  }

  /**
   * Plays a ~2.6s dramatic camera push straight into the open glowing East Transit Gate,
   * triggers `onMidpointSwap()` under the transition fade, and settles cleanly into the next map.
   */
  public playGateTransition(
    arena: ArenaData,
    nextArenaName: string,
    onMidpointSwap: () => void,
    onComplete: () => void,
    explicitTransitionClipId?: string
  ): void {
    this.stopVoice();

    this.activeArena = arena;
    this.elapsed = 0;
    this.duration = GATE_TRANSIT_DURATION;
    this.midpointFired = false;
    this.beat2Applied = false;
    this.onMidpointSwapCb = onMidpointSwap;
    this.onCompleteCb = onComplete;

    const gf = arena.cinematicPoints.gateFocus;
    this._startPos.set(gf.x - 14.5, gf.y + 3.2, gf.z + 3.6);
    this._midPos.set(gf.x - 6.5, gf.y + 0.8, gf.z + 0.6);
    this._endPos.set(gf.x - 1.2, gf.y - 0.1, gf.z);
    this._lookStart.set(gf.x + 2.5, gf.y + 0.2, gf.z);
    this._lookEnd.set(gf.x + 8.0, gf.y - 0.2, gf.z);

    const chapters = (storyData as unknown as { campaignChapters?: CampaignChapterEntry[] }).campaignChapters ?? [];
    const chapter = chapters.find((c) => c.arenaId === arena.id);
    const nextUpper = nextArenaName.toUpperCase();
    const matchesCanonicalNext = Boolean(
      chapter?.nextArenaId &&
        ((chapter.nextArenaId === 'sector7' && nextUpper.includes('SECTOR 7')) ||
          (chapter.nextArenaId === 'sektor9' && nextUpper.includes('SEKTOR')) ||
          (chapter.nextArenaId === 'ward5' && nextUpper.includes('WARD 5')))
    );
    const transitClipId =
      explicitTransitionClipId ??
      (matchesCanonicalNext && chapter?.transitionClipId ? chapter.transitionClipId : undefined) ??
      resolveGateTransitClipId(arena.id, nextArenaName);
    const isAegisGate = transitClipId.startsWith('aegis_');
    const isPilotClip = transitClipId.startsWith('pilot_');

    this.state.active = true;
    this.state.kind = 'gate_transit';
    this.state.eyebrow = 'SECTOR TRANSIT GATE · OPEN';
    this.state.title =
      matchesCanonicalNext && chapter?.transitionTitle
        ? chapter.transitionTitle
        : `MOVING TO ${nextArenaName.toUpperCase()}`;
    this.state.subtitle =
      matchesCanonicalNext && chapter?.transitionSubtitle
        ? chapter.transitionSubtitle
        : arena.transitGate.label;
    this.state.dialogueSpeaker = isAegisGate
      ? 'AEGIS INTERCOM'
      : isPilotClip
      ? 'EVAC-09 PILOT · RADIO'
      : 'DR. VOSS · RADIO';
    this.state.dialogueLine =
      matchesCanonicalNext && chapter?.transitionRadio
        ? sanitizeSpokenLine(chapter.transitionRadio)
        : `Perimeter gate cleared — advancing into ${nextArenaName}.`;
    this.state.progress = 0;
    this.state.fadeAlpha = 0;
    this.state.skippable = true;

    this.audio?.playPickup();
    this.speakBeat(this.state.dialogueLine, isAegisGate ? 'aegis' : 'overwatch', true, transitClipId);
  }

  /**
   * Plays a ~5.5s UH-60 Black Hawk ascending cinematic orbit over the Extraction Helipad
   * with the survivor's personalized branching ending epilogue.
   */
  public playEndingFlyout(
    arena: ArenaData,
    endingTitle: string,
    epilogueLine: string,
    onComplete: () => void,
    endingId?: string
  ): void {
    this.stopVoice();

    this.activeArena = arena;
    this.elapsed = 0;
    this.duration = ENDING_FLYOUT_DURATION;
    this.chopperPulseTimer = 0;
    this.midpointFired = false;
    this.beat2Applied = false;
    this.onMidpointSwapCb = null;
    this.onCompleteCb = onComplete;

    arena.chopper.group.visible = true;
    this._lookStart.copy(arena.helipadCenter);

    this.state.active = true;
    this.state.kind = 'ending_flyout';
    this.state.eyebrow = 'EVAC-09 AIRLIFT · DIRECTIVE 9';
    this.state.title = endingTitle;
    this.state.subtitle = arena.name;
    this.state.dialogueSpeaker = 'EVAC-09 PILOT · RADIO';
    this.state.dialogueLine = epilogueLine;
    this.state.progress = 0;
    this.state.fadeAlpha = 0;
    this.state.skippable = true;

    const endingClipId = resolveEndingClipId(endingTitle, endingId);
    this.audio?.playChopperPulse(arena.helipadCenter);
    this.speakBeat(epilogueLine, 'overwatch', true, endingClipId);
  }

  /**
   * Immediately completes the active cutscene cleanly (guaranteed to execute `onMidpointSwap` if pending).
   */
  public skip(): void {
    if (!this.state.active) return;

    const swapCb = this.onMidpointSwapCb;
    const completeCb = this.onCompleteCb;
    const needsSwap = this.state.kind === 'gate_transit' && !this.midpointFired && swapCb !== null;

    this.stopVoice();
    this.clearVisualState(1);
    this.midpointFired = true;
    this.onMidpointSwapCb = null;
    this.onCompleteCb = null;
    this.activeArena = null;

    if (needsSwap && swapCb) {
      swapCb();
    }
    completeCb?.();
  }

  /**
   * Aborts any active cutscene silently (used when exiting back to Deploy Menu or redeploying).
   */
  public cancel(): void {
    this.stopVoice();
    this.clearVisualState(0);
    this.midpointFired = false;
    this.beat2Applied = false;
    this.onMidpointSwapCb = null;
    this.onCompleteCb = null;
    this.activeArena = null;
  }

  /**
   * Advances the active 3D cutscene camera and returns `true` while the cutscene owns `camera`.
   * Zero per-frame heap allocations.
   */
  public update(dt: number, camera: THREE.PerspectiveCamera): boolean {
    if (!this.state.active) return false;

    const safeDt = Math.min(0.05, Math.max(0, dt));
    this.elapsed += safeDt;
    this.visualClock += safeDt;
    const rawT = Math.min(1, this.elapsed / Math.max(0.01, this.duration));
    this.state.progress = rawT;

    if (this.state.kind === 'chapter_intro') {
      const u = easeInOutCubic(rawT);
      // Quadratic Bezier interpolation through introStart -> introMid -> introEnd
      this._tmpA.lerpVectors(this._startPos, this._midPos, u);
      this._tmpB.lerpVectors(this._midPos, this._endPos, u);
      this._camPos.lerpVectors(this._tmpA, this._tmpB, u);

      // Blend camera gaze smoothly from district overview to player's forward sightline
      const lookT = easeInOutCubic(Math.max(0, (rawT - 0.55) / 0.45));
      this._lookPos.lerpVectors(this._lookStart, this._lookEnd, lookT);

      camera.position.copy(this._camPos);
      camera.lookAt(this._lookPos);
      const targetFov = THREE.MathUtils.lerp(46, 56, u);
      if (Math.abs(camera.fov - targetFov) > 0.05) {
        camera.fov = targetFov;
        camera.updateProjectionMatrix();
      }

      // Smooth opening fade-in (0..0.65s)
      if (this.elapsed < 0.65) {
        this.state.fadeAlpha = 1 - easeOutCubic(this.elapsed / 0.65);
      } else {
        this.state.fadeAlpha = 0;
      }

      // Trigger Beat 2 (selected solo survivor's distinct Edge Neural TTS internal chapter monologue!)
      if (!this.beat2Applied && this.elapsed >= this.beat2SwitchSec) {
        this.beat2Applied = true;
        this.state.dialogueSpeaker = this.beat2Speaker;
        this.state.dialogueLine = this.beat2Line;
        this.speakBeat(this.beat2Line, this.beat2VoiceRole, true, this.beat2ClipId);
      }
    } else if (this.state.kind === 'gate_transit') {
      const pushT = Math.min(1, this.elapsed / GATE_TRANSIT_MIDPOINT);
      const u = easeInOutCubic(pushT);

      this._tmpA.lerpVectors(this._startPos, this._midPos, u);
      this._tmpB.lerpVectors(this._midPos, this._endPos, u);
      this._camPos.lerpVectors(this._tmpA, this._tmpB, u);
      this._lookPos.lerpVectors(this._lookStart, this._lookEnd, u);

      camera.position.copy(this._camPos);
      camera.lookAt(this._lookPos);
      const targetFov = THREE.MathUtils.lerp(52, 64, u);
      if (Math.abs(camera.fov - targetFov) > 0.05) {
        camera.fov = targetFov;
        camera.updateProjectionMatrix();
      }

      // Smooth fade-to-black before midpoint -> arena swap -> fade back in
      if (this.elapsed < 0.85) {
        this.state.fadeAlpha = 0;
      } else if (this.elapsed < GATE_TRANSIT_MIDPOINT) {
        this.state.fadeAlpha = easeInOutCubic((this.elapsed - 0.85) / (GATE_TRANSIT_MIDPOINT - 0.85));
      } else if (this.elapsed < 1.65) {
        this.state.fadeAlpha = 1;
      } else {
        this.state.fadeAlpha = 1 - easeOutCubic((this.elapsed - 1.65) / (GATE_TRANSIT_DURATION - 1.65));
      }

      if (!this.midpointFired && this.elapsed >= GATE_TRANSIT_MIDPOINT) {
        this.midpointFired = true;
        const swapCb = this.onMidpointSwapCb;
        this.onMidpointSwapCb = null;
        swapCb?.();
      }
    } else if (this.state.kind === 'ending_flyout') {
      const u = easeInOutCubic(rawT);
      const arena = this.activeArena;
      const chopperAlt = THREE.MathUtils.lerp(2.2, 28.0, u);

      if (arena) {
        arena.updateVisuals(this.visualClock, chopperAlt, true);
        // Gentle climb pitch & forward departure drift as EVAC-09 clears the roof
        arena.chopper.group.position.x = arena.helipadCenter.x + u * 14.0;
        arena.chopper.group.position.y = chopperAlt;
        arena.chopper.group.position.z = arena.helipadCenter.z - u * 8.0;
        arena.chopper.group.rotation.x = -0.08 * u;

        const orbitAngle = -0.5 + u * 1.45;
        const orbitRadius = THREE.MathUtils.lerp(18.0, 29.0, u);
        this._camPos.set(
          arena.chopper.group.position.x + Math.cos(orbitAngle) * orbitRadius,
          chopperAlt + THREE.MathUtils.lerp(5.5, 11.5, u),
          arena.chopper.group.position.z + Math.sin(orbitAngle) * orbitRadius
        );
        this._lookPos.set(
          arena.chopper.group.position.x,
          chopperAlt + 1.4,
          arena.chopper.group.position.z
        );
        camera.position.copy(this._camPos);
        camera.lookAt(this._lookPos);

        const targetFov = THREE.MathUtils.lerp(50, 42, u);
        if (Math.abs(camera.fov - targetFov) > 0.05) {
          camera.fov = targetFov;
          camera.updateProjectionMatrix();
        }

        this.chopperPulseTimer -= safeDt;
        if (this.chopperPulseTimer <= 0) {
          this.chopperPulseTimer = 0.15;
          this.audio?.playChopperPulse(arena.chopper.group.position);
        }
      }

      if (this.elapsed > ENDING_FLYOUT_DURATION - 0.9) {
        this.state.fadeAlpha = easeInOutCubic((this.elapsed - (ENDING_FLYOUT_DURATION - 0.9)) / 0.9);
      } else {
        this.state.fadeAlpha = 0;
      }
    }

    if (this.elapsed >= this.duration) {
      const completeCb = this.onCompleteCb;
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
