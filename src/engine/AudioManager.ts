import type * as THREE from 'three';
import type { WeaponId } from '../config/weapons';
import {
  VOICE_MANIFEST,
  matchVoiceClipId,
  resolveVoiceClipId,
  type SurvivorCalloutKind,
  type SurvivorVoiceId,
  type VoiceClipId,
  type VoiceFilterStyle,
  type VoiceManifestEntry
} from '../data/voiceManifest';

export { VOICE_MANIFEST, matchVoiceClipId, resolveVoiceClipId };
export type { SurvivorCalloutKind, SurvivorVoiceId, VoiceClipId, VoiceFilterStyle, VoiceManifestEntry };

export type AudioWeaponId = WeaponId | 'remington_700' | 'vector_45';
export type FootstepSurface = 'asphalt' | 'metal' | 'tile' | 'gravel';
export type RadioChirpStyle = 'comms' | 'aegis' | 'overwatch';
export type KillMedalTier = 'double' | 'triple' | 'rampage' | 'headshot' | 'boss';
export type VoiceRole =
  | 'player_male'
  | 'player_female'
  | 'aegis'
  | 'overwatch'
  | 'soldier'
  | 'marcus'
  | 'elena'
  | 'leo'
  | 'talia'
  | 'jax'
  | 'voss'
  | 'pilot'
  | 'purge'
  | 'warden';
export type SoldierBarkEvent =
  | 'spot_player'
  | 'spot_infected'
  | 'flank'
  | 'reload'
  | 'man_down'
  | 'warden_taunt';
export type ZombieVocalKind =
  | 'roar'
  | 'heavy'
  | 'spitter'
  | 'sprinter'
  | 'shambler_groan'
  | 'sprinter_shriek'
  | 'spitter_gurgle'
  | 'stalker_click'
  | 'brute_roar'
  | 'boss_roar'
  | 'attack_snarl'
  | 'death_rattle';

export interface PlayVoiceClipOptions {
  interrupt?: boolean;
  sourcePos?: THREE.Vector3;
  volumeScale?: number;
  skipChirp?: boolean;
}

/**
 * Procedural Spatial 3D Tactical Web Audio Engine + Studio-Mastered Edge Neural TTS Voice Studio
 * + Dynamic 128 BPM Adaptive Combat Music Engine.
 * - Unlocked via single start screen tap/click (`AudioContext.resume()`)
 * - Zero-allocation stereo panning (`StereoPannerNode`, clamped `[-0.85, 0.85]`) & inverse-distance attenuation (`1 / (1 + dist/refDist)`)
 * - 7 distinct multi-layered acoustic weapon signatures (incl. KRISS Vector .45 ACP), horror formant zombie vocals, & spatial Edge TTS squad comms
 * - On-demand cached Web Audio playback of 79 studio-mastered Edge Neural TTS MP3 clips across 11 neural voices with Clean / PA Intercom / Realistic PTT+Squelch Radio DSP
 * - Zero-allocation 128 BPM procedural adaptive combat music engine with automatic 0.35x voice ducking
 * - Seamless cosine-crossfaded ambient wind loop with clean pause ducking
 * - Ring-buffered `eventLog` (capped at 200 entries) & `MediaStreamAudioDestinationNode` capture hook (`getCaptureStream()` / `getAudioStream()`)
 */
export interface AudioLogEvent {
  t: number;
  kind:
    | 'fire'
    | 'hit'
    | 'reload'
    | 'scanner'
    | 'flare'
    | 'explosion'
    | 'roar'
    | 'pickup'
    | 'chopper'
    | 'acid'
    | 'stalker'
    | 'thunder'
    | 'footstep'
    | 'ricochet'
    | 'shock'
    | 'bow_draw'
    | 'kill'
    | 'medal'
    | 'powerup'
    | 'overclock'
    | 'boss_alert'
    | 'radio'
    | 'voice'
    | 'soldier_bark';
  weaponId?: AudioWeaponId;
  clipId?: VoiceClipId;
  volume?: number;
  flag?: boolean;
}

const BASE_MASTER_GAIN = 0.42;
const AMBIENT_WIND_GAIN = 0.06;
const MUSIC_BASE_GAIN = 0.21;
const MUSIC_VOICE_DUCK = 0.35;
const MUSIC_STEP_SEC = 60 / 128 / 4; // 128 BPM 16th-note pulse (0.1171875s)
const MAX_EVENT_LOG = 200;

// Zero-alloc static pitch tables for 32-step (2-bar) D-minor tactical combat score
// Bar 1: Dm driving pedal (D2=73.42, F2=87.31, G2=98.00, A2=110.00)
// Bar 2: Bb1 -> C2 -> A1 tension turnaround (Bb1=58.27, C2=65.41, A1=55.00)
const MUSIC_BASS_HZ = new Float32Array([
  73.42, 73.42, 0, 73.42, 87.31, 0, 73.42, 98.0,
  73.42, 73.42, 110.0, 0, 98.0, 87.31, 73.42, 65.41,
  58.27, 58.27, 0, 58.27, 65.41, 0, 65.41, 73.42,
  55.0, 55.0, 65.41, 0, 73.42, 87.31, 82.41, 69.3
]);

// High-intensity climax minor tension triad frequencies (4 chords x 3 voices: Dm, Dm/F, Gm, A7b9)
const MUSIC_TRIAD_CHORDS = new Float32Array([
  // Chord 0: D minor (D4, F4, A4)
  293.66, 349.23, 440.0,
  // Chord 1: Bb major 7 dark tension (Bb3, D4, F4)
  233.08, 293.66, 349.23,
  // Chord 2: G minor (G3, Bb3, D4)
  196.0, 233.08, 293.66,
  // Chord 3: A minor / Phrygian tension (A3, C#4, G4)
  220.0, 277.18, 392.0
]);

const SOLDIER_BARK_CLIPS: Record<SoldierBarkEvent, readonly VoiceClipId[]> = {
  spot_player: ['purge_spot_player', 'purge_spot_player_2'],
  spot_infected: ['purge_spot_infected', 'purge_spot_infected_2'],
  flank: ['purge_flank', 'purge_flank_2'],
  reload: ['purge_reload'],
  man_down: ['purge_man_down'],
  warden_taunt: ['warden_spawn', 'warden_overheat', 'warden_reinforce']
};

export class AudioManager {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private noiseBuffer: AudioBuffer | null = null;
  private windBuffer: AudioBuffer | null = null;
  private ambientSource: AudioBufferSourceNode | null = null;
  private ambientFilter: BiquadFilterNode | null = null;
  private ambientGain: GainNode | null = null;
  private musicBusGain: GainNode | null = null;
  private streamDest: MediaStreamAudioDestinationNode | null = null;

  private unlocked = false;
  private muted = false;
  private paused = false;
  private masterVolume = 1.0;

  // Procedural 128 BPM adaptive combat music state (scalar-only -> zero per-frame allocations)
  private musicTargetIntensity = 0;
  private musicIntensity = 0;
  private musicStepAccum = 0;
  private musicStepIndex = 0;
  private musicDuckSmoothed = 1.0;
  private musicLastAppliedGain = -1;

  // Pre-baked Microsoft Edge Neural TTS cache & Web Audio voice playback state
  private voiceEnabled = true;
  private voiceBuffers = new Map<VoiceClipId, AudioBuffer>();
  private voicePending = new Map<VoiceClipId, Promise<AudioBuffer | null>>();
  private radioDriveCurve: Float32Array<ArrayBuffer> | null = null;
  private activeVoiceSource: AudioBufferSourceNode | null = null;
  private activeVoiceGain: GainNode | null = null;
  private activeVoicePlaying = false;
  private voicePlaybackToken = 0;

  // Last-resort browser Web Speech fallback & combat bark / survivor callout throttle state
  private cachedVoices: SpeechSynthesisVoice[] = [];
  private voicesBound = false;
  private pendingVoiceTimer: number | null = null;
  private lastSoldierBarkMs = -10000;
  private lastSoldierChirpMs = -10000;
  private lastAmbientZombieMs = -10000;
  private barkCursor: Record<SoldierBarkEvent, number> = {
    spot_player: 0,
    spot_infected: 0,
    flank: 0,
    reload: 0,
    man_down: 0,
    warden_taunt: 0
  };
  private survivorCalloutLastMs: Record<SurvivorCalloutKind, number> = {
    killstreak: -20000,
    boss: -20000,
    lowhp: -20000,
    breach: -20000
  };

  // Listener pose stored as raw floats (zero per-frame / per-call Vector3 allocations!)
  private listenerX = 0;
  private listenerY = 1.6;
  private listenerZ = 0;
  private listenerRightX = 1;
  private listenerRightZ = 0;

  // Scratch spatial outputs (zero heap allocations per sound call)
  private _spatialGain = 1.0;
  private _spatialPan = 0.0;
  private _isSpatial = false;

  public simClockSec = 0;
  public recordEvents = false;
  public combatAudioEnabled = false;
  public eventLog: AudioLogEvent[] = [];

  private logEvent(ev: Omit<AudioLogEvent, 't'>): void {
    if (this.recordEvents && (this.combatAudioEnabled || ev.kind === 'voice')) {
      if (this.eventLog.length >= MAX_EVENT_LOG) {
        this.eventLog.shift();
      }
      this.eventLog.push({ t: this.simClockSec, ...ev });
    }
  }

  public resetWallClock(): void {
    this.simClockSec = 0;
    this.eventLog = [];
    this.recordEvents = true;
  }

  public unlock(): void {
    if (!this.ctx) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return;
      this.ctx = new AudioCtx();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = this.muted ? 0 : BASE_MASTER_GAIN * this.masterVolume;
      this.masterGain.connect(this.ctx.destination);
      this.musicBusGain = this.ctx.createGain();
      this.musicBusGain.gain.value = 0;
      this.musicBusGain.connect(this.masterGain);
      this.musicLastAppliedGain = 0;
      this.createNoiseBuffers();
      this.createRadioDriveCurve();
      this.startAmbientWind();
    }
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }
    this.bindSpeechVoices();
    this.unlocked = true;
  }

  private createRadioDriveCurve(): void {
    if (this.radioDriveCurve) return;
    const samples = 512;
    const curve = new Float32Array(new ArrayBuffer(samples * 4));
    const drive = 2.15;
    const norm = Math.tanh(drive);
    for (let i = 0; i < samples; i++) {
      const x = (i * 2) / (samples - 1) - 1;
      curve[i] = Math.tanh(x * drive) / norm;
    }
    this.radioDriveCurve = curve;
  }

  public getAudioStream(): MediaStream | null {
    if (!this.ctx || !this.masterGain) this.unlock();
    if (!this.ctx || !this.masterGain) return null;
    if (!this.streamDest) {
      this.streamDest = this.ctx.createMediaStreamDestination();
      this.masterGain.connect(this.streamDest);
    }
    return this.streamDest.stream;
  }

  /**
   * Captures ALL Web Audio output (Edge Neural TTS voices, adaptive music, weapon SFX, zombie vocals, and wind)
   * via `MediaStreamAudioDestinationNode` for gameplay video recording.
   */
  public getCaptureStream(): MediaStream | null {
    return this.getAudioStream();
  }

  public isUnlocked(): boolean {
    return this.unlocked;
  }

  public setMuted(mute: boolean): void {
    this.muted = mute;
    if (mute) {
      this.stopVoice();
    }
    if (this.masterGain && this.ctx) {
      const target = mute ? 0 : BASE_MASTER_GAIN * this.masterVolume;
      this.masterGain.gain.setTargetAtTime(target, this.ctx.currentTime, 0.03);
    }
  }

  public setMasterVolume(vol: number): void {
    this.masterVolume = Math.max(0, Math.min(1, Number.isFinite(vol) ? vol : 1));
    if (this.masterVolume <= 0.005) {
      this.stopVoice();
    }
    if (this.masterGain && this.ctx && !this.muted) {
      this.masterGain.gain.setTargetAtTime(
        BASE_MASTER_GAIN * this.masterVolume,
        this.ctx.currentTime,
        0.03
      );
    }
  }

  public getMasterVolume(): number {
    return this.masterVolume;
  }

  public setVoiceEnabled(on: boolean): void {
    this.voiceEnabled = Boolean(on);
    if (!this.voiceEnabled) {
      this.stopVoice();
    }
  }

  public isVoiceEnabled(): boolean {
    return this.voiceEnabled;
  }

  /**
   * Cleanly ducks ambient wind and adaptive music and cancels active speech when paused, restoring smoothly on resume.
   */
  public setPaused(paused: boolean): void {
    if (this.paused === paused) return;
    this.paused = paused;
    if (paused) {
      this.stopVoice();
    }
    if (this.ctx) {
      const now = this.ctx.currentTime;
      if (this.ambientGain) {
        this.ambientGain.gain.cancelScheduledValues(now);
        this.ambientGain.gain.setTargetAtTime(paused ? 0 : AMBIENT_WIND_GAIN, now, 0.06);
      }
      if (this.musicBusGain) {
        this.musicBusGain.gain.cancelScheduledValues(now);
        if (paused) {
          this.musicBusGain.gain.setTargetAtTime(0, now, 0.05);
          this.musicLastAppliedGain = 0;
        }
      }
    }
  }

  /**
   * Updates the 3D audio listener position and forward direction (zero allocations).
   * In Three.js Y-up right-handed space, horizontal Right = forward x up = (-fz, 0, fx).
   */
  public setListenerPose(pos: THREE.Vector3, forward: THREE.Vector3): void {
    this.listenerX = pos.x;
    this.listenerY = pos.y;
    this.listenerZ = pos.z;
    const len = Math.hypot(forward.x, forward.z);
    if (len > 1e-4) {
      const fx = forward.x / len;
      const fz = forward.z / len;
      this.listenerRightX = -fz;
      this.listenerRightZ = fx;
    } else {
      this.listenerRightX = 1;
      this.listenerRightZ = 0;
    }
  }

  /**
   * Computes inverse-distance gain `1 / (1 + dist/refDist)` and stereo pan clamped to `[-0.85, 0.85]`.
   * Returns `false` if the sound is too far away to be audible.
   */
  private computeSpatial(sourcePos?: THREE.Vector3, refDist = 14): boolean {
    if (!sourcePos) {
      this._spatialGain = 1.0;
      this._spatialPan = 0.0;
      this._isSpatial = false;
      return true;
    }
    const dx = sourcePos.x - this.listenerX;
    const dy = sourcePos.y - this.listenerY;
    const dz = sourcePos.z - this.listenerZ;
    const dist = Math.hypot(dx, dy, dz);
    const atten = 1 / (1 + dist / refDist);
    if (atten < 0.015) {
      this._spatialGain = 0;
      this._spatialPan = 0;
      this._isSpatial = true;
      return false;
    }

    const horizDist = Math.hypot(dx, dz);
    let pan = 0;
    if (horizDist > 0.2) {
      const dotRight = (dx * this.listenerRightX + dz * this.listenerRightZ) / horizDist;
      const nearBlend = horizDist < 2.0 ? horizDist * 0.5 : 1.0;
      pan = Math.max(-0.85, Math.min(0.85, dotRight * nearBlend));
    }

    this._spatialGain = atten;
    this._spatialPan = pan;
    this._isSpatial = true;
    return true;
  }

  private getOutputDestination(): AudioNode | null {
    if (!this.ctx || !this.masterGain) return null;
    if (
      this._isSpatial &&
      Math.abs(this._spatialPan) > 0.01 &&
      typeof this.ctx.createStereoPanner === 'function'
    ) {
      const panner = this.ctx.createStereoPanner();
      panner.pan.value = this._spatialPan;
      panner.connect(this.masterGain);
      return panner;
    }
    return this.masterGain;
  }

  private canPlayWorldAudio(): boolean {
    return Boolean(this.ctx && this.masterGain && !this.muted && !this.paused);
  }

  private createNoiseBuffers(): void {
    if (!this.ctx) return;
    const sampleRate = this.ctx.sampleRate;

    // 1. Crisp 1.5s white noise buffer for ballistics, ricochets, & explosions
    const len = Math.floor(sampleRate * 1.5);
    const buf = this.ctx.createBuffer(1, len, sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < len; i++) {
      data[i] = Math.random() * 2 - 1;
    }
    this.noiseBuffer = buf;

    // 2. Seamless 3.0s crossfaded wind noise buffer (0.2s equal-power wrap eliminates 1.5s click seam!)
    const windLen = Math.floor(sampleRate * 3.0);
    const fadeSamples = Math.floor(sampleRate * 0.2);
    const rawLen = windLen + fadeSamples;
    const raw = new Float32Array(rawLen);
    let smooth = 0;
    for (let i = 0; i < rawLen; i++) {
      // Gentle pink/brownian weighting for moody atmospheric air rather than harsh static
      const white = Math.random() * 2 - 1;
      smooth = smooth * 0.86 + white * 0.14;
      raw[i] = smooth * 2.4;
    }
    const windBuf = this.ctx.createBuffer(1, windLen, sampleRate);
    const wData = windBuf.getChannelData(0);
    for (let i = 0; i < windLen; i++) {
      if (i < fadeSamples) {
        const t = i / fadeSamples;
        const fadeIn = Math.sin(t * Math.PI * 0.5);
        const fadeOut = Math.cos(t * Math.PI * 0.5);
        wData[i] = raw[i] * fadeIn + raw[windLen + i] * fadeOut;
      } else {
        wData[i] = raw[i];
      }
    }
    this.windBuffer = windBuf;
  }

  private startAmbientWind(): void {
    if (!this.ctx || !this.masterGain || !this.windBuffer) return;
    const src = this.ctx.createBufferSource();
    src.buffer = this.windBuffer;
    src.loop = true;

    const filter = this.ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.value = 180;
    filter.Q.value = 1.25;

    const g = this.ctx.createGain();
    g.gain.value = this.paused ? 0 : AMBIENT_WIND_GAIN;

    src.connect(filter);
    filter.connect(g);
    g.connect(this.masterGain);
    src.start();

    this.ambientSource = src;
    this.ambientFilter = filter;
    this.ambientGain = g;
  }

  /**
   * 7 unmistakable multi-layered procedural acoustic weapon signatures:
   * - `m4a1`: 5.56mm supersonic crack (2.65 kHz) + mid-punch (210->58 Hz) + AR buffer spring ring (950 Hz) + urban echo tail
   * - `benelli_m4`: 12-gauge chest-thumping boom (115->28 Hz) + wide 350-1200 Hz cannon wall + bolt/shell clank (+0.09s)
   * - `mp5a3`: Fast tight 9mm roller-delayed staccato bark (920 Hz) + dry bolt slap (2.15 kHz) + ultra-short 0.068s decay
   * - `vector_45`: Heavy subsonic .45 ACP KRISS Super-V thump (640 Hz + 142->48 Hz) + rapid 2.8 kHz mechanical bolt buzz-snap + compensated crisp tail
   * - `glock17_sup`: Silenced tactical "PFFFT-CLACK!" (3.4 kHz baffle hiss + 1.85 kHz slide snap, minimal sub boom)
   * - `compound_bow`: Zero gunshot! Elastic bowstring twang (175->92 Hz) + aerodynamic fletching WHOOSH (900->2600 Hz)
   * - `remington_700`: Thunderous .308 whip-crack + booming sub shockwave + long urban echoing tail
   */
  public playWeaponFire(
    weaponId: AudioWeaponId,
    volumeScale = 1.0,
    sourcePos?: THREE.Vector3
  ): void {
    if (!this.combatAudioEnabled) return;
    this.logEvent({ kind: 'fire', weaponId, volume: volumeScale });
    if (!this.canPlayWorldAudio() || !this.ctx || !this.noiseBuffer) return;
    const refDist =
      weaponId === 'compound_bow'
        ? 9
        : weaponId === 'glock17_sup'
        ? 11
        : weaponId === 'vector_45'
        ? 13
        : weaponId === 'remington_700'
        ? 24
        : 16;
    if (!this.computeSpatial(sourcePos, refDist)) return;

    const vol = Math.max(0.002, volumeScale * this._spatialGain);
    const dest = this.getOutputDestination();
    if (!dest) return;
    const ctx = this.ctx;
    const now = ctx.currentTime;
    const jitter = 0.96 + Math.random() * 0.08;
    const noiseOff = Math.random() * 0.35;

    if (weaponId === 'compound_bow') {
      // 1. Elastic carbon bowstring twang (fundamental 175->92 Hz + damped saw harmonic)
      const strFilter = ctx.createBiquadFilter();
      strFilter.type = 'lowpass';
      strFilter.frequency.setValueAtTime(1150 * jitter, now);
      strFilter.frequency.exponentialRampToValueAtTime(280, now + 0.19);
      const strGain = ctx.createGain();
      strGain.gain.setValueAtTime(Math.max(0.002, 0.30 * vol), now);
      strGain.gain.exponentialRampToValueAtTime(0.001, now + 0.20);
      strFilter.connect(strGain);
      strGain.connect(dest);

      const twang = ctx.createOscillator();
      twang.type = 'triangle';
      twang.frequency.setValueAtTime(175 * jitter, now);
      twang.frequency.exponentialRampToValueAtTime(92 * jitter, now + 0.16);
      twang.connect(strFilter);
      twang.start(now);
      twang.stop(now + 0.21);

      const harmonic = ctx.createOscillator();
      harmonic.type = 'sawtooth';
      harmonic.frequency.setValueAtTime(352 * jitter, now);
      harmonic.frequency.exponentialRampToValueAtTime(182 * jitter, now + 0.11);
      const hGain = ctx.createGain();
      hGain.gain.setValueAtTime(0.28, now);
      hGain.gain.exponentialRampToValueAtTime(0.001, now + 0.11);
      harmonic.connect(hGain);
      hGain.connect(strFilter);
      harmonic.start(now);
      harmonic.stop(now + 0.12);

      // 2. Crisp arrow-rest release tick
      const tick = ctx.createOscillator();
      tick.type = 'sine';
      tick.frequency.setValueAtTime(2400 * jitter, now);
      tick.frequency.exponentialRampToValueAtTime(960, now + 0.018);
      const tGain = ctx.createGain();
      tGain.gain.setValueAtTime(Math.max(0.002, 0.09 * vol), now);
      tGain.gain.exponentialRampToValueAtTime(0.001, now + 0.022);
      tick.connect(tGain);
      tGain.connect(dest);
      tick.start(now);
      tick.stop(now + 0.025);

      // 3. Sleek aerodynamic fletching WHOOSH (bandpass noise sweep 900 -> 2600 -> 1300 Hz)
      const whoosh = ctx.createBufferSource();
      whoosh.buffer = this.noiseBuffer;
      const wf = ctx.createBiquadFilter();
      wf.type = 'bandpass';
      wf.frequency.setValueAtTime(900 * jitter, now + 0.012);
      wf.frequency.exponentialRampToValueAtTime(2600 * jitter, now + 0.085);
      wf.frequency.exponentialRampToValueAtTime(1250, now + 0.21);
      wf.Q.value = 2.4;
      const wg = ctx.createGain();
      wg.gain.setValueAtTime(0.001, now);
      wg.gain.linearRampToValueAtTime(Math.max(0.002, 0.26 * vol), now + 0.048);
      wg.gain.exponentialRampToValueAtTime(0.001, now + 0.22);
      whoosh.connect(wf);
      wf.connect(wg);
      wg.connect(dest);
      whoosh.start(now, noiseOff, 0.24);
      return;
    }

    if (weaponId === 'glock17_sup') {
      // SILENCED TACTICAL "PFFFT-CLACK!" — unmistakably suppressed!
      // 1. High-pass air-baffle hiss ("PFFFT")
      const hiss = ctx.createBufferSource();
      hiss.buffer = this.noiseBuffer;
      const hf = ctx.createBiquadFilter();
      hf.type = 'bandpass';
      hf.frequency.setValueAtTime(3400 * jitter, now);
      hf.frequency.exponentialRampToValueAtTime(1750, now + 0.055);
      hf.Q.value = 1.25;
      const hg = ctx.createGain();
      hg.gain.setValueAtTime(Math.max(0.002, 0.34 * vol), now);
      hg.gain.exponentialRampToValueAtTime(0.001, now + 0.058);
      hiss.connect(hf);
      hf.connect(hg);
      hg.connect(dest);
      hiss.start(now, noiseOff, 0.07);

      // 2. Crisp metallic pistol slide snap ("CLACK!") delayed 14ms
      const clackTime = now + 0.014;
      const clackNoise = ctx.createBufferSource();
      clackNoise.buffer = this.noiseBuffer;
      const cf = ctx.createBiquadFilter();
      cf.type = 'bandpass';
      cf.frequency.setValueAtTime(1850 * jitter, clackTime);
      cf.Q.value = 3.2;
      const cg = ctx.createGain();
      cg.gain.setValueAtTime(Math.max(0.002, 0.28 * vol), clackTime);
      cg.gain.exponentialRampToValueAtTime(0.001, clackTime + 0.036);
      clackNoise.connect(cf);
      cf.connect(cg);
      cg.connect(dest);
      clackNoise.start(clackTime, (noiseOff + 0.2) % 0.9, 0.045);

      const slideTone = ctx.createOscillator();
      slideTone.type = 'triangle';
      slideTone.frequency.setValueAtTime(1420 * jitter, clackTime);
      slideTone.frequency.exponentialRampToValueAtTime(520, clackTime + 0.028);
      const sg = ctx.createGain();
      sg.gain.setValueAtTime(Math.max(0.002, 0.16 * vol), clackTime);
      sg.gain.exponentialRampToValueAtTime(0.001, clackTime + 0.032);
      slideTone.connect(sg);
      sg.connect(dest);
      slideTone.start(clackTime);
      slideTone.stop(clackTime + 0.036);

      // 3. Minimal muffled chamber pop (keeps low-end clean & suppressed)
      const pop = ctx.createOscillator();
      pop.type = 'sine';
      pop.frequency.setValueAtTime(148 * jitter, now);
      pop.frequency.exponentialRampToValueAtTime(62, now + 0.042);
      const pg = ctx.createGain();
      pg.gain.setValueAtTime(Math.max(0.002, 0.11 * vol), now);
      pg.gain.exponentialRampToValueAtTime(0.001, now + 0.046);
      pop.connect(pg);
      pg.connect(dest);
      pop.start(now);
      pop.stop(now + 0.05);
      return;
    }

    if (weaponId === 'vector_45') {
      // KRISS VECTOR .45 ACP SUPER-V PDW — heavy 640 Hz subsonic .45 thump + rapid 2.8 kHz mechanical buzz-snap + clean compensated tail!
      // 1. Heavy subsonic .45 ACP body thump (640 -> 210 Hz tight bandpass + 142 -> 48 Hz sub punch)
      const thumpNoise = ctx.createBufferSource();
      thumpNoise.buffer = this.noiseBuffer;
      const tf = ctx.createBiquadFilter();
      tf.type = 'bandpass';
      tf.frequency.setValueAtTime(640 * jitter, now);
      tf.frequency.exponentialRampToValueAtTime(210, now + 0.068);
      tf.Q.value = 1.65;
      const tg = ctx.createGain();
      tg.gain.setValueAtTime(Math.max(0.002, 0.62 * vol), now);
      tg.gain.exponentialRampToValueAtTime(0.001, now + 0.072);
      thumpNoise.connect(tf);
      tf.connect(tg);
      tg.connect(dest);
      thumpNoise.start(now, noiseOff, 0.085);

      const sub45 = ctx.createOscillator();
      sub45.type = 'sine';
      sub45.frequency.setValueAtTime(142 * jitter, now);
      sub45.frequency.exponentialRampToValueAtTime(48, now + 0.066);
      const subG = ctx.createGain();
      subG.gain.setValueAtTime(Math.max(0.002, 0.48 * vol), now);
      subG.gain.exponentialRampToValueAtTime(0.001, now + 0.072);
      sub45.connect(subG);
      subG.connect(dest);
      sub45.start(now);
      sub45.stop(now + 0.078);

      // 2. Signature KRISS Super-V downward-articulating high-speed bolt cycle buzz-snap (2.8 kHz rapid double pulse)
      const buzzNoise = ctx.createBufferSource();
      buzzNoise.buffer = this.noiseBuffer;
      const bf = ctx.createBiquadFilter();
      bf.type = 'bandpass';
      bf.frequency.setValueAtTime(2800 * jitter, now + 0.005);
      bf.frequency.exponentialRampToValueAtTime(1450, now + 0.042);
      bf.Q.value = 3.4;
      const bg = ctx.createGain();
      bg.gain.setValueAtTime(Math.max(0.002, 0.42 * vol), now + 0.005);
      bg.gain.exponentialRampToValueAtTime(0.001, now + 0.045);
      buzzNoise.connect(bf);
      bf.connect(bg);
      bg.connect(dest);
      buzzNoise.start(now + 0.005, (noiseOff + 0.11) % 0.88, 0.052);

      // Rapid 2-stroke mechanical Super-V bolt actuator chirp (t+6ms recoil stroke & t+22ms return lock)
      for (let s = 0; s < 2; s++) {
        const strokeT = now + (s === 0 ? 0.006 : 0.022);
        const mech = ctx.createOscillator();
        mech.type = 'sawtooth';
        mech.frequency.setValueAtTime((s === 0 ? 2820 : 2460) * jitter, strokeT);
        mech.frequency.exponentialRampToValueAtTime(s === 0 ? 1180 : 940, strokeT + 0.015);
        const mf = ctx.createBiquadFilter();
        mf.type = 'bandpass';
        mf.frequency.value = 2650;
        mf.Q.value = 2.4;
        const mg = ctx.createGain();
        mg.gain.setValueAtTime(Math.max(0.002, (s === 0 ? 0.17 : 0.12) * vol), strokeT);
        mg.gain.exponentialRampToValueAtTime(0.001, strokeT + 0.018);
        mech.connect(mf);
        mf.connect(mg);
        mg.connect(dest);
        mech.start(strokeT);
        mech.stop(strokeT + 0.022);
      }

      // 3. Clean compensated/suppressed crisp air tail (tight 0.078s decay, zero heavy rifle echo)
      const tailT = now + 0.012;
      const tail = ctx.createBufferSource();
      tail.buffer = this.noiseBuffer;
      const tailF = ctx.createBiquadFilter();
      tailF.type = 'bandpass';
      tailF.frequency.setValueAtTime(1420 * jitter, tailT);
      tailF.frequency.exponentialRampToValueAtTime(480, tailT + 0.078);
      tailF.Q.value = 1.4;
      const tailG = ctx.createGain();
      tailG.gain.setValueAtTime(Math.max(0.002, 0.24 * vol), tailT);
      tailG.gain.exponentialRampToValueAtTime(0.001, tailT + 0.082);
      tail.connect(tailF);
      tailF.connect(tailG);
      tailG.connect(dest);
      tail.start(tailT, (noiseOff + 0.27) % 0.88, 0.09);
      return;
    }

    if (weaponId === 'mp5a3') {
      // HK MP5A3 9mm ROLLER-DELAYED SMG — fast, bright, punchy dry 9mm staccato!
      // 1. Tight 920 Hz 9mm muzzle bark with ultra-short 0.065s decay
      const bark = ctx.createBufferSource();
      bark.buffer = this.noiseBuffer;
      const bf = ctx.createBiquadFilter();
      bf.type = 'bandpass';
      bf.frequency.setValueAtTime(920 * jitter, now);
      bf.frequency.exponentialRampToValueAtTime(390, now + 0.065);
      bf.Q.value = 1.4;
      const bg = ctx.createGain();
      bg.gain.setValueAtTime(Math.max(0.002, 0.56 * vol), now);
      bg.gain.exponentialRampToValueAtTime(0.001, now + 0.068);
      bark.connect(bf);
      bf.connect(bg);
      bg.connect(dest);
      bark.start(now, noiseOff, 0.08);

      // 2. Sharp dry roller-delayed bolt slap (2.15 kHz crisp transient)
      const slap = ctx.createBufferSource();
      slap.buffer = this.noiseBuffer;
      const sf = ctx.createBiquadFilter();
      sf.type = 'bandpass';
      sf.frequency.setValueAtTime(2150 * jitter, now);
      sf.Q.value = 2.8;
      const sg = ctx.createGain();
      sg.gain.setValueAtTime(Math.max(0.002, 0.34 * vol), now);
      sg.gain.exponentialRampToValueAtTime(0.001, now + 0.034);
      slap.connect(sf);
      sf.connect(sg);
      sg.connect(dest);
      slap.start(now, (noiseOff + 0.15) % 0.9, 0.042);

      // 3. Compact punchy 9mm impulse (195->74 Hz, tight 0.06s)
      const punch = ctx.createOscillator();
      punch.type = 'triangle';
      punch.frequency.setValueAtTime(195 * jitter, now);
      punch.frequency.exponentialRampToValueAtTime(74, now + 0.056);
      const pg = ctx.createGain();
      pg.gain.setValueAtTime(Math.max(0.002, 0.34 * vol), now);
      pg.gain.exponentialRampToValueAtTime(0.001, now + 0.062);
      punch.connect(pg);
      pg.connect(dest);
      punch.start(now);
      punch.stop(now + 0.068);
      return;
    }

    if (weaponId === 'benelli_m4') {
      // BENELLI M4 12-GAUGE COMBAT SHOTGUN — HUGE deep chest boom + wide noise wall + mechanical bolt/shell rattle!
      // 1. Massive chest-thumping sub-bass boom (115 -> 28 Hz)
      const sub = ctx.createOscillator();
      sub.type = 'sine';
      sub.frequency.setValueAtTime(115 * jitter, now);
      sub.frequency.exponentialRampToValueAtTime(28, now + 0.21);
      const subG = ctx.createGain();
      subG.gain.setValueAtTime(Math.max(0.002, 0.82 * vol), now);
      subG.gain.exponentialRampToValueAtTime(0.001, now + 0.24);
      sub.connect(subG);
      subG.connect(dest);
      sub.start(now);
      sub.stop(now + 0.25);

      // 2. Wide low-mid 12-gauge cannon blast wall (350-1200 Hz peaking + lowpass decay)
      const blast = ctx.createBufferSource();
      blast.buffer = this.noiseBuffer;
      const peak = ctx.createBiquadFilter();
      peak.type = 'peaking';
      peak.frequency.value = 620;
      peak.Q.value = 0.9;
      peak.gain.value = 6.5;
      const lp = ctx.createBiquadFilter();
      lp.type = 'lowpass';
      lp.frequency.setValueAtTime(1350 * jitter, now);
      lp.frequency.exponentialRampToValueAtTime(145, now + 0.34);
      const bg = ctx.createGain();
      bg.gain.setValueAtTime(Math.max(0.002, 0.92 * vol), now);
      bg.gain.exponentialRampToValueAtTime(0.001, now + 0.37);
      blast.connect(peak);
      peak.connect(lp);
      lp.connect(bg);
      bg.connect(dest);
      blast.start(now, noiseOff, 0.39);

      // 3. Heavy semi-auto bolt slam & brass hull rattle 0.09s after blast!
      const boltT = now + 0.09;
      const boltNoise = ctx.createBufferSource();
      boltNoise.buffer = this.noiseBuffer;
      const bf = ctx.createBiquadFilter();
      bf.type = 'bandpass';
      bf.frequency.setValueAtTime(1550 * jitter, boltT);
      bf.Q.value = 2.6;
      const boltG = ctx.createGain();
      boltG.gain.setValueAtTime(Math.max(0.002, 0.24 * vol), boltT);
      boltG.gain.exponentialRampToValueAtTime(0.001, boltT + 0.055);
      boltNoise.connect(bf);
      bf.connect(boltG);
      boltG.connect(dest);
      boltNoise.start(boltT, (noiseOff + 0.3) % 0.9, 0.065);

      const clank = ctx.createOscillator();
      clank.type = 'triangle';
      clank.frequency.setValueAtTime(540 * jitter, boltT + 0.025);
      clank.frequency.exponentialRampToValueAtTime(290, boltT + 0.07);
      const cg = ctx.createGain();
      cg.gain.setValueAtTime(Math.max(0.002, 0.14 * vol), boltT + 0.025);
      cg.gain.exponentialRampToValueAtTime(0.001, boltT + 0.075);
      clank.connect(cg);
      cg.connect(dest);
      clank.start(boltT + 0.025);
      clank.stop(boltT + 0.08);
      return;
    }

    if (weaponId === 'remington_700') {
      // PURGE WATCHMAN REMINGTON 700 .308 SNIPER — thunderous whip-crack + booming low-end + long urban echo!
      // 1. Supersonic .308 whip-crack (3.1 kHz sharp snap)
      const crack = ctx.createBufferSource();
      crack.buffer = this.noiseBuffer;
      const cf = ctx.createBiquadFilter();
      cf.type = 'bandpass';
      cf.frequency.setValueAtTime(3100 * jitter, now);
      cf.frequency.exponentialRampToValueAtTime(820, now + 0.08);
      cf.Q.value = 2.0;
      const cg = ctx.createGain();
      cg.gain.setValueAtTime(Math.max(0.002, 0.72 * vol), now);
      cg.gain.exponentialRampToValueAtTime(0.001, now + 0.095);
      crack.connect(cf);
      cf.connect(cg);
      cg.connect(dest);
      crack.start(now, noiseOff, 0.11);

      // 2. Massive booming .308 blast body + deep sub drop
      const body = ctx.createBufferSource();
      body.buffer = this.noiseBuffer;
      const blp = ctx.createBiquadFilter();
      blp.type = 'lowpass';
      blp.frequency.setValueAtTime(2400 * jitter, now);
      blp.frequency.exponentialRampToValueAtTime(140, now + 0.44);
      const bg = ctx.createGain();
      bg.gain.setValueAtTime(Math.max(0.002, 0.90 * vol), now);
      bg.gain.exponentialRampToValueAtTime(0.001, now + 0.48);
      body.connect(blp);
      blp.connect(bg);
      bg.connect(dest);
      body.start(now, (noiseOff + 0.12) % 0.9, 0.50);

      const sub = ctx.createOscillator();
      sub.type = 'sine';
      sub.frequency.setValueAtTime(108 * jitter, now);
      sub.frequency.exponentialRampToValueAtTime(26, now + 0.22);
      const subG = ctx.createGain();
      subG.gain.setValueAtTime(Math.max(0.002, 0.74 * vol), now);
      subG.gain.exponentialRampToValueAtTime(0.001, now + 0.24);
      sub.connect(subG);
      subG.connect(dest);
      sub.start(now);
      sub.stop(now + 0.25);

      // 3. Long echoing canyon/urban reflection tail
      const echoT = now + 0.12;
      const echo = ctx.createBufferSource();
      echo.buffer = this.noiseBuffer;
      const ef = ctx.createBiquadFilter();
      ef.type = 'bandpass';
      ef.frequency.setValueAtTime(920, echoT);
      ef.frequency.exponentialRampToValueAtTime(240, echoT + 0.52);
      ef.Q.value = 0.85;
      const eg = ctx.createGain();
      eg.gain.setValueAtTime(0.001, echoT);
      eg.gain.linearRampToValueAtTime(Math.max(0.002, 0.28 * vol), echoT + 0.05);
      eg.gain.exponentialRampToValueAtTime(0.001, echoT + 0.58);
      echo.connect(ef);
      ef.connect(eg);
      eg.connect(dest);
      echo.start(echoT, (noiseOff + 0.4) % 0.85, 0.62);
      return;
    }

    // M4A1 SOPMOD 5.56mm NATO CARBINE — sharp 2.6 kHz supersonic crack + 210->58 Hz mid-punch + 950 Hz buffer spring + crisp urban tail!
    // 1. Sharp 5.56mm supersonic crack (2.6 kHz high-Q transient)
    const crack = ctx.createBufferSource();
    crack.buffer = this.noiseBuffer;
    const crackF = ctx.createBiquadFilter();
    crackF.type = 'bandpass';
    crackF.frequency.setValueAtTime(2650 * jitter, now);
    crackF.frequency.exponentialRampToValueAtTime(1150, now + 0.048);
    crackF.Q.value = 2.3;
    const crackG = ctx.createGain();
    crackG.gain.setValueAtTime(Math.max(0.002, 0.62 * vol), now);
    crackG.gain.exponentialRampToValueAtTime(0.001, now + 0.056);
    crack.connect(crackF);
    crackF.connect(crackG);
    crackG.connect(dest);
    crack.start(now, noiseOff, 0.068);

    // 2. Authoritative mid-body blast + chest punch (210 -> 58 Hz)
    const body = ctx.createBufferSource();
    body.buffer = this.noiseBuffer;
    const bodyF = ctx.createBiquadFilter();
    bodyF.type = 'lowpass';
    bodyF.frequency.setValueAtTime(1800 * jitter, now);
    bodyF.frequency.exponentialRampToValueAtTime(220, now + 0.17);
    const bodyG = ctx.createGain();
    bodyG.gain.setValueAtTime(Math.max(0.002, 0.58 * vol), now);
    bodyG.gain.exponentialRampToValueAtTime(0.001, now + 0.19);
    body.connect(bodyF);
    bodyF.connect(bodyG);
    bodyG.connect(dest);
    body.start(now, (noiseOff + 0.18) % 0.9, 0.21);

    const punch = ctx.createOscillator();
    punch.type = 'sine';
    punch.frequency.setValueAtTime(210 * jitter, now);
    punch.frequency.exponentialRampToValueAtTime(58, now + 0.105);
    const pg = ctx.createGain();
    pg.gain.setValueAtTime(Math.max(0.002, 0.54 * vol), now);
    pg.gain.exponentialRampToValueAtTime(0.001, now + 0.115);
    punch.connect(pg);
    pg.connect(dest);
    punch.start(now);
    punch.stop(now + 0.12);

    // 3. Signature AR-15 metallic buffer spring ping (950 Hz short ring)
    const ringT = now + 0.012;
    const spring = ctx.createOscillator();
    spring.type = 'triangle';
    spring.frequency.setValueAtTime(950 * jitter, ringT);
    spring.frequency.exponentialRampToValueAtTime(860 * jitter, ringT + 0.068);
    const sg = ctx.createGain();
    sg.gain.setValueAtTime(Math.max(0.002, 0.085 * vol), ringT);
    sg.gain.exponentialRampToValueAtTime(0.001, ringT + 0.072);
    spring.connect(sg);
    sg.connect(dest);
    spring.start(ringT);
    spring.stop(ringT + 0.078);

    // 4. Crisp urban reflection tail
    const tailT = now + 0.055;
    const tail = ctx.createBufferSource();
    tail.buffer = this.noiseBuffer;
    const tf = ctx.createBiquadFilter();
    tf.type = 'bandpass';
    tf.frequency.setValueAtTime(1180, tailT);
    tf.frequency.exponentialRampToValueAtTime(320, tailT + 0.24);
    tf.Q.value = 0.9;
    const tg = ctx.createGain();
    tg.gain.setValueAtTime(Math.max(0.002, 0.18 * vol), tailT);
    tg.gain.exponentialRampToValueAtTime(0.001, tailT + 0.26);
    tail.connect(tf);
    tf.connect(tg);
    tg.connect(dest);
    tail.start(tailT, (noiseOff + 0.45) % 0.85, 0.28);
  }

  public playHitMarker(headshot: boolean): void {
    this.logEvent({ kind: 'hit', flag: headshot });
    if (!this.canPlayWorldAudio() || !this.ctx || !this.masterGain) return;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    osc.type = headshot ? 'triangle' : 'sine';
    osc.frequency.setValueAtTime(headshot ? 1480 : 780, now);
    osc.frequency.exponentialRampToValueAtTime(headshot ? 2100 : 520, now + 0.055);
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(headshot ? 0.28 : 0.16, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.065);
    osc.connect(g);
    g.connect(this.masterGain);
    osc.start(now);
    osc.stop(now + 0.07);
  }

  /**
   * Punchy tactile kill confirmation cue (crisp bone-crunch + chime on headshot).
   */
  public playKillConfirm(isHeadshot: boolean): void {
    this.logEvent({ kind: 'kill', flag: isHeadshot });
    if (!this.canPlayWorldAudio() || !this.ctx || !this.masterGain) return;
    const now = this.ctx.currentTime;

    if (isHeadshot) {
      // Crisp percussive crunch burst
      if (this.noiseBuffer) {
        const n = this.ctx.createBufferSource();
        n.buffer = this.noiseBuffer;
        const f = this.ctx.createBiquadFilter();
        f.type = 'bandpass';
        f.frequency.value = 1950;
        f.Q.value = 1.8;
        const ng = this.ctx.createGain();
        ng.gain.setValueAtTime(0.28, now);
        ng.gain.exponentialRampToValueAtTime(0.001, now + 0.045);
        n.connect(f);
        f.connect(ng);
        ng.connect(this.masterGain);
        n.start(now);
        n.stop(now + 0.055);
      }
      // Ascending precision confirmation chime
      const osc = this.ctx.createOscillator();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(1320, now + 0.015);
      osc.frequency.exponentialRampToValueAtTime(1980, now + 0.11);
      const g = this.ctx.createGain();
      g.gain.setValueAtTime(0.22, now + 0.015);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.125);
      osc.connect(g);
      g.connect(this.masterGain);
      osc.start(now + 0.015);
      osc.stop(now + 0.13);
    } else {
      // Tight low-mid tactile confirm thump + muted tick
      const osc = this.ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(220, now);
      osc.frequency.exponentialRampToValueAtTime(88, now + 0.08);
      const g = this.ctx.createGain();
      g.gain.setValueAtTime(0.20, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.09);
      osc.connect(g);
      g.connect(this.masterGain);
      osc.start(now);
      osc.stop(now + 0.095);

      const tick = this.ctx.createOscillator();
      tick.type = 'triangle';
      tick.frequency.setValueAtTime(640, now + 0.02);
      tick.frequency.exponentialRampToValueAtTime(920, now + 0.075);
      const tg = this.ctx.createGain();
      tg.gain.setValueAtTime(0.14, now + 0.02);
      tg.gain.exponentialRampToValueAtTime(0.001, now + 0.085);
      tick.connect(tg);
      tg.connect(this.masterGain);
      tick.start(now + 0.02);
      tick.stop(now + 0.09);
    }
  }

  public playReload(): void {
    this.logEvent({ kind: 'reload' });
    if (!this.canPlayWorldAudio() || !this.ctx || !this.masterGain) return;
    const now = this.ctx.currentTime;
    for (const [offset, freq] of [
      [0, 420],
      [0.22, 680],
      [0.52, 540]
    ]) {
      const osc = this.ctx.createOscillator();
      osc.type = 'square';
      osc.frequency.setValueAtTime(freq, now + offset);
      const g = this.ctx.createGain();
      g.gain.setValueAtTime(0.08, now + offset);
      g.gain.exponentialRampToValueAtTime(0.001, now + offset + 0.05);
      osc.connect(g);
      g.connect(this.masterGain);
      osc.start(now + offset);
      osc.stop(now + offset + 0.06);
    }
  }

  /**
   * Taut mechanical compound-bow cam & string tension creak.
   */
  public playBowDraw(): void {
    this.logEvent({ kind: 'bow_draw' });
    if (!this.canPlayWorldAudio() || !this.ctx || !this.masterGain) return;
    const now = this.ctx.currentTime;

    const osc = this.ctx.createOscillator();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(112, now);
    osc.frequency.exponentialRampToValueAtTime(255, now + 0.34);

    const f = this.ctx.createBiquadFilter();
    f.type = 'bandpass';
    f.frequency.setValueAtTime(420, now);
    f.frequency.linearRampToValueAtTime(760, now + 0.34);
    f.Q.value = 3.2;

    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.002, now);
    g.gain.linearRampToValueAtTime(0.09, now + 0.12);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.36);

    osc.connect(f);
    f.connect(g);
    g.connect(this.masterGain);
    osc.start(now);
    osc.stop(now + 0.38);

    // Subtle cam lock tick near full draw
    const cam = this.ctx.createOscillator();
    cam.type = 'triangle';
    cam.frequency.setValueAtTime(1240, now + 0.3);
    cam.frequency.exponentialRampToValueAtTime(680, now + 0.34);
    const cg = this.ctx.createGain();
    cg.gain.setValueAtTime(0.06, now + 0.3);
    cg.gain.exponentialRampToValueAtTime(0.001, now + 0.35);
    cam.connect(cg);
    cg.connect(this.masterGain);
    cam.start(now + 0.3);
    cam.stop(now + 0.36);
  }

  public playBioScannerAlert(sourcePos?: THREE.Vector3): void {
    this.logEvent({ kind: 'scanner' });
    if (!this.canPlayWorldAudio() || !this.ctx) return;
    if (!this.computeSpatial(sourcePos, 18)) return;
    const dest = this.getOutputDestination();
    if (!dest) return;
    const vol = this._spatialGain;
    const now = this.ctx.currentTime;

    for (let i = 0; i < 2; i++) {
      const osc = this.ctx.createOscillator();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(i === 0 ? 880 : 620, now + i * 0.14);
      const g = this.ctx.createGain();
      g.gain.setValueAtTime(Math.max(0.002, 0.14 * vol), now + i * 0.14);
      g.gain.exponentialRampToValueAtTime(0.001, now + i * 0.14 + 0.11);
      osc.connect(g);
      g.connect(dest);
      osc.start(now + i * 0.14);
      osc.stop(now + i * 0.14 + 0.12);
    }
  }

  public playFlareToss(sourcePos?: THREE.Vector3): void {
    this.logEvent({ kind: 'flare' });
    if (!this.canPlayWorldAudio() || !this.ctx || !this.noiseBuffer) return;
    if (!this.computeSpatial(sourcePos, 14)) return;
    const dest = this.getOutputDestination();
    if (!dest) return;
    const now = this.ctx.currentTime;
    const n = this.ctx.createBufferSource();
    n.buffer = this.noiseBuffer;
    const f = this.ctx.createBiquadFilter();
    f.type = 'highpass';
    f.frequency.value = 2600;
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(Math.max(0.002, 0.22 * this._spatialGain), now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.55);
    n.connect(f);
    f.connect(g);
    g.connect(dest);
    n.start(now);
    n.stop(now + 0.56);
  }

  public playExplosion(sourcePos?: THREE.Vector3, volumeScale = 1.0): void {
    this.logEvent({ kind: 'explosion', volume: volumeScale });
    if (!this.canPlayWorldAudio() || !this.ctx || !this.noiseBuffer) return;
    if (!this.computeSpatial(sourcePos, 20)) return;
    const dest = this.getOutputDestination();
    if (!dest) return;
    const vol = Math.max(0.002, volumeScale * this._spatialGain);
    const now = this.ctx.currentTime;

    const n = this.ctx.createBufferSource();
    n.buffer = this.noiseBuffer;
    const f = this.ctx.createBiquadFilter();
    f.type = 'lowpass';
    f.frequency.setValueAtTime(520, now);
    f.frequency.exponentialRampToValueAtTime(60, now + 0.75);
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(Math.max(0.002, 0.85 * vol), now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.8);
    n.connect(f);
    f.connect(g);
    g.connect(dest);
    n.start(now);
    n.stop(now + 0.82);
  }

  /**
   * Heavy concussive red oil-barrel detonation with sub-bass shockwave + flying shrapnel/debris crackle.
   */
  public playBarrelExplosion(sourcePos?: THREE.Vector3): void {
    this.logEvent({ kind: 'explosion', flag: true });
    if (!this.canPlayWorldAudio() || !this.ctx || !this.noiseBuffer) return;
    if (!this.computeSpatial(sourcePos, 22)) return;
    const dest = this.getOutputDestination();
    if (!dest) return;
    const vol = Math.max(0.002, this._spatialGain);
    const now = this.ctx.currentTime;

    // 1. Wide concussive blast roar
    const blast = this.ctx.createBufferSource();
    blast.buffer = this.noiseBuffer;
    const bf = this.ctx.createBiquadFilter();
    bf.type = 'lowpass';
    bf.frequency.setValueAtTime(820, now);
    bf.frequency.exponentialRampToValueAtTime(55, now + 1.05);
    const bg = this.ctx.createGain();
    bg.gain.setValueAtTime(Math.max(0.002, 0.95 * vol), now);
    bg.gain.exponentialRampToValueAtTime(0.001, now + 1.1);
    blast.connect(bf);
    bf.connect(bg);
    bg.connect(dest);
    blast.start(now);
    blast.stop(now + 1.12);

    // 2. Heavy sub-bass concussion drop
    const sub = this.ctx.createOscillator();
    sub.type = 'sine';
    sub.frequency.setValueAtTime(88, now);
    sub.frequency.exponentialRampToValueAtTime(24, now + 0.55);
    const sg = this.ctx.createGain();
    sg.gain.setValueAtTime(Math.max(0.002, 0.72 * vol), now);
    sg.gain.exponentialRampToValueAtTime(0.001, now + 0.6);
    sub.connect(sg);
    sg.connect(dest);
    sub.start(now);
    sub.stop(now + 0.62);

    // 3. Staggered metal debris / shrapnel crackle tail
    for (let i = 0; i < 4; i++) {
      const t = now + 0.12 + i * 0.14;
      const deb = this.ctx.createBufferSource();
      deb.buffer = this.noiseBuffer;
      const df = this.ctx.createBiquadFilter();
      df.type = 'bandpass';
      df.frequency.value = 1800 + i * 420;
      df.Q.value = 2.4;
      const dg = this.ctx.createGain();
      dg.gain.setValueAtTime(Math.max(0.002, (0.22 - i * 0.04) * vol), t);
      dg.gain.exponentialRampToValueAtTime(0.001, t + 0.08);
      deb.connect(df);
      df.connect(dg);
      dg.connect(dest);
      deb.start(t);
      deb.stop(t + 0.09);
    }
  }

  public playInfectedRoar(heavy = false, sourcePos?: THREE.Vector3): void {
    this.playZombieVocal(heavy ? 'brute_roar' : 'attack_snarl', sourcePos);
  }

  /**
   * Visceral biological horror formant synthesis for Infected vocals:
   * dual detuned vocal-cord oscillators with sub-glottal growl LFO through sweeping parallel vocal-tract
   * bandpass formants (280-650 Hz throat + cavity overtone) layered with wet raspy breath noise!
   */
  public playZombieVocal(kind: ZombieVocalKind = 'attack_snarl', sourcePos?: THREE.Vector3): void {
    if (kind === 'stalker_click') {
      this.playStalkerClick(sourcePos);
      return;
    }

    // Normalize legacy aliases cleanly
    const normalized =
      kind === 'heavy'
        ? 'brute_roar'
        : kind === 'sprinter'
        ? 'sprinter_shriek'
        : kind === 'spitter'
        ? 'spitter_gurgle'
        : kind === 'roar'
        ? 'attack_snarl'
        : kind;

    const isHeavy = normalized === 'brute_roar' || normalized === 'boss_roar';
    const isAmbientGroan = normalized === 'shambler_groan';
    this.logEvent({ kind: 'roar', flag: isHeavy });
    if (!this.canPlayWorldAudio() || !this.ctx) return;

    // Prevent ambient zombie chorus clipping while letting combat snarls/roars/deaths punch through
    const nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (isAmbientGroan) {
      if (nowMs - this.lastAmbientZombieMs < 520) return;
      this.lastAmbientZombieMs = nowMs;
    }

    const refDist = normalized === 'boss_roar' ? 28 : isHeavy ? 22 : normalized === 'death_rattle' ? 14 : 16;
    if (!this.computeSpatial(sourcePos, refDist)) return;
    const dest = this.getOutputDestination();
    if (!dest) return;

    const ctx = this.ctx;
    const vol = Math.max(0.002, this._spatialGain);
    const now = ctx.currentTime;
    const pitchVar = 0.90 + Math.random() * 0.20;

    // Configure biological formant vocal profile per archetype & event
    let fStart = 180;
    let fMid = 135;
    let fEnd = 90;
    let dur = 0.42;
    let throatStart = 380;
    let throatEnd = 260;
    let cavityFreq = 1080;
    let raspFreq = 1350;
    let raspLevel = 0.22;
    let vocalLevel = 0.26;
    let lfoHz = 24;
    let lfoDepth = 16;
    let detuneRatio = 1.022;

    if (normalized === 'shambler_groan') {
      // Hollow eerie undead moan with wet chest wheeze
      fStart = 122 * pitchVar;
      fMid = 96 * pitchVar;
      fEnd = 70 * pitchVar;
      dur = 0.64;
      throatStart = 350;
      throatEnd = 250;
      cavityFreq = 860;
      raspFreq = 1120;
      raspLevel = 0.20;
      vocalLevel = 0.22;
      lfoHz = 21;
      lfoDepth = 11;
    } else if (normalized === 'sprinter_shriek') {
      // Terrifying raspy feral screech
      fStart = 440 * pitchVar;
      fMid = 640 * pitchVar;
      fEnd = 275 * pitchVar;
      dur = 0.36;
      throatStart = 640;
      throatEnd = 420;
      cavityFreq = 1520;
      raspFreq = 2250;
      raspLevel = 0.30;
      vocalLevel = 0.26;
      lfoHz = 36;
      lfoDepth = 32;
      detuneRatio = 1.032;
    } else if (normalized === 'spitter_gurgle') {
      // Disgusting wet bubbling caustic retch
      fStart = 175 * pitchVar;
      fMid = 295 * pitchVar;
      fEnd = 118 * pitchVar;
      dur = 0.44;
      throatStart = 590;
      throatEnd = 360;
      cavityFreq = 1180;
      raspFreq = 1750;
      raspLevel = 0.32;
      vocalLevel = 0.24;
      lfoHz = 31;
      lfoDepth = 42;
      detuneRatio = 1.04;
    } else if (normalized === 'brute_roar') {
      // Massive chest-rattling armored brute bellow
      fStart = 96 * pitchVar;
      fMid = 74 * pitchVar;
      fEnd = 46 * pitchVar;
      dur = 0.72;
      throatStart = 310;
      throatEnd = 195;
      cavityFreq = 720;
      raspFreq = 1050;
      raspLevel = 0.28;
      vocalLevel = 0.38;
      lfoHz = 18;
      lfoDepth = 14;
      detuneRatio = 1.018;
    } else if (normalized === 'boss_roar') {
      // Apex Specimen-0 tectonic titan roar (deep chest sub + fierce tearing harmonic)
      fStart = 82 * pitchVar;
      fMid = 62 * pitchVar;
      fEnd = 38 * pitchVar;
      dur = 0.94;
      throatStart = 340;
      throatEnd = 170;
      cavityFreq = 820;
      raspFreq = 1280;
      raspLevel = 0.34;
      vocalLevel = 0.44;
      lfoHz = 16;
      lfoDepth = 18;
      detuneRatio = 1.028;
    } else if (normalized === 'death_rattle') {
      // Chilling collapsing wet exhale / death gurgle
      fStart = 165 * pitchVar;
      fMid = 98 * pitchVar;
      fEnd = 52 * pitchVar;
      dur = 0.50;
      throatStart = 460;
      throatEnd = 210;
      cavityFreq = 920;
      raspFreq = 1320;
      raspLevel = 0.28;
      vocalLevel = 0.20;
      lfoHz = 26;
      lfoDepth = 20;
    } else {
      // 'attack_snarl' — explosive lunging bite-snarl
      fStart = 205 * pitchVar;
      fMid = 320 * pitchVar;
      fEnd = 112 * pitchVar;
      dur = 0.26;
      throatStart = 560;
      throatEnd = 330;
      cavityFreq = 1260;
      raspFreq = 1680;
      raspLevel = 0.30;
      vocalLevel = 0.28;
      lfoHz = 30;
      lfoDepth = 26;
      detuneRatio = 1.03;
    }

    // 1. Vocal tract envelope gain bus
    const bus = ctx.createGain();
    bus.gain.setValueAtTime(0.001, now);
    bus.gain.linearRampToValueAtTime(Math.max(0.002, vocalLevel * vol), now + Math.min(0.06, dur * 0.16));
    bus.gain.setValueAtTime(Math.max(0.002, vocalLevel * 0.85 * vol), now + dur * 0.48);
    bus.gain.exponentialRampToValueAtTime(0.001, now + dur);
    bus.connect(dest);

    // 2. Parallel vocal-tract formants (F1 throat 280-650 Hz + F2 mouth/nasal resonance)
    const f1 = ctx.createBiquadFilter();
    f1.type = 'bandpass';
    f1.frequency.setValueAtTime(throatStart, now);
    f1.frequency.exponentialRampToValueAtTime(throatEnd, now + dur);
    f1.Q.value = normalized === 'sprinter_shriek' ? 3.2 : 4.2;
    f1.connect(bus);

    const f2 = ctx.createBiquadFilter();
    f2.type = 'bandpass';
    f2.frequency.setValueAtTime(cavityFreq, now);
    f2.frequency.exponentialRampToValueAtTime(cavityFreq * 0.68, now + dur);
    f2.Q.value = 2.6;
    const f2Gain = ctx.createGain();
    f2Gain.gain.value = 0.55;
    f2.connect(f2Gain);
    f2Gain.connect(bus);

    // 3. Dual detuned vocal-cord oscillators modulated by sub-glottal vocal-fry LFO
    const lfo = ctx.createOscillator();
    lfo.type = 'sine';
    lfo.frequency.value = lfoHz;
    const lfoGain = ctx.createGain();
    lfoGain.gain.value = lfoDepth;
    lfo.connect(lfoGain);

    const cordA = ctx.createOscillator();
    cordA.type = 'sawtooth';
    cordA.frequency.setValueAtTime(fStart, now);
    cordA.frequency.exponentialRampToValueAtTime(fMid, now + dur * 0.35);
    cordA.frequency.exponentialRampToValueAtTime(fEnd, now + dur);

    const cordB = ctx.createOscillator();
    cordB.type = normalized === 'brute_roar' || normalized === 'boss_roar' ? 'sawtooth' : 'triangle';
    cordB.frequency.setValueAtTime(fStart * detuneRatio, now);
    cordB.frequency.exponentialRampToValueAtTime(fMid * detuneRatio, now + dur * 0.35);
    cordB.frequency.exponentialRampToValueAtTime(fEnd * detuneRatio, now + dur);

    lfoGain.connect(cordA.frequency);
    lfoGain.connect(cordB.frequency);
    cordA.connect(f1);
    cordA.connect(f2);
    cordB.connect(f1);
    cordB.connect(f2);

    lfo.start(now);
    cordA.start(now);
    cordB.start(now);
    lfo.stop(now + dur + 0.03);
    cordA.stop(now + dur + 0.03);
    cordB.stop(now + dur + 0.03);

    // Extra harmonic titan snarl overtone for Specimen-0 boss roars
    if (normalized === 'boss_roar') {
      const overtone = ctx.createOscillator();
      overtone.type = 'sawtooth';
      overtone.frequency.setValueAtTime(225 * pitchVar, now);
      overtone.frequency.exponentialRampToValueAtTime(102 * pitchVar, now + dur * 0.85);
      const ovGain = ctx.createGain();
      ovGain.gain.setValueAtTime(0.32, now);
      ovGain.gain.exponentialRampToValueAtTime(0.001, now + dur * 0.9);
      overtone.connect(ovGain);
      ovGain.connect(f2);
      overtone.start(now);
      overtone.stop(now + dur);
    }

    // 4. Wet biological throat rasp noise layer (~1100-2200 Hz bandpass)
    if (this.noiseBuffer) {
      const rasp = ctx.createBufferSource();
      rasp.buffer = this.noiseBuffer;
      const rf = ctx.createBiquadFilter();
      rf.type = 'bandpass';
      rf.frequency.setValueAtTime(raspFreq, now);
      rf.frequency.exponentialRampToValueAtTime(raspFreq * 0.58, now + dur);
      rf.Q.value = normalized === 'spitter_gurgle' ? 3.4 : 2.1;
      const rg = ctx.createGain();
      rg.gain.setValueAtTime(0.001, now);
      rg.gain.linearRampToValueAtTime(Math.max(0.002, raspLevel * vol), now + Math.min(0.05, dur * 0.18));
      rg.gain.exponentialRampToValueAtTime(0.001, now + dur);
      rasp.connect(rf);
      rf.connect(rg);
      rg.connect(dest);
      rasp.start(now, Math.random() * 0.4, dur + 0.04);
    }
  }

  /**
   * Corrosive wet acid impact splash & bubbling hiss for Bio-Spitter projectiles.
   */
  public playAcidSplash(sourcePos?: THREE.Vector3): void {
    this.logEvent({ kind: 'acid' });
    if (!this.canPlayWorldAudio() || !this.ctx || !this.noiseBuffer) return;
    if (!this.computeSpatial(sourcePos, 14)) return;
    const dest = this.getOutputDestination();
    if (!dest) return;
    const vol = this._spatialGain;
    const now = this.ctx.currentTime;

    // Caustic hiss
    const n = this.ctx.createBufferSource();
    n.buffer = this.noiseBuffer;
    const f = this.ctx.createBiquadFilter();
    f.type = 'bandpass';
    f.frequency.setValueAtTime(2900, now);
    f.frequency.exponentialRampToValueAtTime(1400, now + 0.48);
    f.Q.value = 1.8;
    const ng = this.ctx.createGain();
    ng.gain.setValueAtTime(Math.max(0.002, 0.28 * vol), now);
    ng.gain.exponentialRampToValueAtTime(0.001, now + 0.52);
    n.connect(f);
    f.connect(ng);
    ng.connect(dest);
    n.start(now);
    n.stop(now + 0.54);

    // Wet gloop impact thud
    const osc = this.ctx.createOscillator();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(340, now);
    osc.frequency.exponentialRampToValueAtTime(110, now + 0.11);
    const og = this.ctx.createGain();
    og.gain.setValueAtTime(Math.max(0.002, 0.22 * vol), now);
    og.gain.exponentialRampToValueAtTime(0.001, now + 0.12);
    osc.connect(og);
    og.connect(dest);
    osc.start(now);
    osc.stop(now + 0.13);
  }

  /**
   * Eerie Night Stalker wet echolocation double-click audible within ~8m.
   */
  public playStalkerClick(sourcePos?: THREE.Vector3): void {
    this.logEvent({ kind: 'stalker' });
    if (!this.canPlayWorldAudio() || !this.ctx || !this.noiseBuffer) return;
    if (!this.computeSpatial(sourcePos, 8)) return;
    const dest = this.getOutputDestination();
    if (!dest) return;
    const vol = this._spatialGain;
    const now = this.ctx.currentTime;

    for (let i = 0; i < 2; i++) {
      const t = now + i * 0.075;
      // Sharp resonant palatal click
      const n = this.ctx.createBufferSource();
      n.buffer = this.noiseBuffer;
      const f = this.ctx.createBiquadFilter();
      f.type = 'bandpass';
      f.frequency.setValueAtTime(i === 0 ? 2250 : 1850, t);
      f.Q.value = 5.5;
      const ng = this.ctx.createGain();
      ng.gain.setValueAtTime(Math.max(0.002, 0.32 * vol), t);
      ng.gain.exponentialRampToValueAtTime(0.001, t + 0.028);
      n.connect(f);
      f.connect(ng);
      ng.connect(dest);
      n.start(t);
      n.stop(t + 0.035);

      // Wet throat pop overtone
      const pop = this.ctx.createOscillator();
      pop.type = 'sine';
      pop.frequency.setValueAtTime(i === 0 ? 920 : 760, t);
      pop.frequency.exponentialRampToValueAtTime(340, t + 0.026);
      const pg = this.ctx.createGain();
      pg.gain.setValueAtTime(Math.max(0.002, 0.16 * vol), t);
      pg.gain.exponentialRampToValueAtTime(0.001, t + 0.03);
      pop.connect(pg);
      pg.connect(dest);
      pop.start(t);
      pop.stop(t + 0.035);
    }
  }

  /**
   * Deep rolling storm thunderclap synced to Night Storm lightning flashes.
   */
  public playThunder(intensity = 1.0): void {
    this.logEvent({ kind: 'thunder', volume: intensity });
    if (!this.canPlayWorldAudio() || !this.ctx || !this.masterGain || !this.noiseBuffer) return;
    const k = Math.max(0.3, Math.min(1.5, intensity));
    const now = this.ctx.currentTime;

    // Initial atmospheric crack
    const crack = this.ctx.createBufferSource();
    crack.buffer = this.noiseBuffer;
    const cf = this.ctx.createBiquadFilter();
    cf.type = 'bandpass';
    cf.frequency.setValueAtTime(640, now);
    cf.frequency.exponentialRampToValueAtTime(160, now + 0.35);
    cf.Q.value = 0.8;
    const cg = this.ctx.createGain();
    cg.gain.setValueAtTime(Math.max(0.002, 0.38 * k), now);
    cg.gain.exponentialRampToValueAtTime(0.001, now + 0.42);
    crack.connect(cf);
    cf.connect(cg);
    cg.connect(this.masterGain);
    crack.start(now);
    crack.stop(now + 0.45);

    // Deep multi-peaked rolling storm rumble
    const rumble = this.ctx.createBufferSource();
    rumble.buffer = this.windBuffer ?? this.noiseBuffer;
    const rf = this.ctx.createBiquadFilter();
    rf.type = 'lowpass';
    rf.frequency.setValueAtTime(210, now + 0.08);
    rf.frequency.exponentialRampToValueAtTime(48, now + 2.2);
    const rg = this.ctx.createGain();
    rg.gain.setValueAtTime(0.002, now);
    rg.gain.linearRampToValueAtTime(0.55 * k, now + 0.18);
    rg.gain.linearRampToValueAtTime(0.32 * k, now + 0.72);
    rg.gain.linearRampToValueAtTime(0.42 * k, now + 1.05);
    rg.gain.exponentialRampToValueAtTime(0.001, now + 2.35);
    rumble.connect(rf);
    rf.connect(rg);
    rg.connect(this.masterGain);
    rumble.start(now);
    rumble.stop(now + 2.4);
  }

  /**
   * Subtle low-volume tactical footsteps tailored to arena surface materials.
   */
  public playFootstep(surface: FootstepSurface, sprinting: boolean): void {
    this.logEvent({ kind: 'footstep', flag: sprinting });
    if (!this.canPlayWorldAudio() || !this.ctx || !this.masterGain || !this.noiseBuffer) return;
    const now = this.ctx.currentTime;
    const level = sprinting ? 0.105 : 0.055;

    const n = this.ctx.createBufferSource();
    n.buffer = this.noiseBuffer;
    const f = this.ctx.createBiquadFilter();
    f.type = 'bandpass';
    const g = this.ctx.createGain();

    if (surface === 'metal') {
      f.frequency.value = sprinting ? 1280 : 1040;
      f.Q.value = 4.2;
      g.gain.setValueAtTime(level * 1.15, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.085);
      // Hollow catwalk resonance tap
      const tap = this.ctx.createOscillator();
      tap.type = 'triangle';
      tap.frequency.setValueAtTime(260, now);
      tap.frequency.exponentialRampToValueAtTime(140, now + 0.06);
      const tg = this.ctx.createGain();
      tg.gain.setValueAtTime(level * 0.55, now);
      tg.gain.exponentialRampToValueAtTime(0.001, now + 0.07);
      tap.connect(tg);
      tg.connect(this.masterGain);
      tap.start(now);
      tap.stop(now + 0.075);
    } else if (surface === 'tile') {
      // Crisp hard-sole hospital floor click
      f.frequency.value = sprinting ? 1850 : 1520;
      f.Q.value = 2.8;
      g.gain.setValueAtTime(level * 0.95, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.048);
    } else if (surface === 'gravel') {
      // Gritty double-crunch
      f.frequency.value = sprinting ? 2350 : 1900;
      f.Q.value = 1.2;
      g.gain.setValueAtTime(level * 0.9, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.08);
    } else {
      // Asphalt boot thud
      f.frequency.value = sprinting ? 460 : 350;
      f.Q.value = 1.4;
      g.gain.setValueAtTime(level * 1.1, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.058);
    }

    n.connect(f);
    f.connect(g);
    g.connect(this.masterGain);
    n.start(now);
    n.stop(now + 0.095);
  }

  /**
   * Metallic ballistic steel pang + ricochet whine when shots deflect off Shield Enforcers.
   */
  public playShieldRicochet(sourcePos?: THREE.Vector3): void {
    this.logEvent({ kind: 'ricochet' });
    if (!this.canPlayWorldAudio() || !this.ctx) return;
    if (!this.computeSpatial(sourcePos, 16)) return;
    const dest = this.getOutputDestination();
    if (!dest) return;
    const vol = this._spatialGain;
    const now = this.ctx.currentTime;

    // Metallic steel ring
    const ring = this.ctx.createOscillator();
    ring.type = 'triangle';
    ring.frequency.setValueAtTime(1920, now);
    ring.frequency.exponentialRampToValueAtTime(1480, now + 0.16);
    const rg = this.ctx.createGain();
    rg.gain.setValueAtTime(Math.max(0.002, 0.24 * vol), now);
    rg.gain.exponentialRampToValueAtTime(0.001, now + 0.18);
    ring.connect(rg);
    rg.connect(dest);
    ring.start(now);
    ring.stop(now + 0.19);

    // High ricochet zip
    const zip = this.ctx.createOscillator();
    zip.type = 'sine';
    zip.frequency.setValueAtTime(3200 + Math.random() * 500, now);
    zip.frequency.exponentialRampToValueAtTime(980, now + 0.13);
    const zg = this.ctx.createGain();
    zg.gain.setValueAtTime(Math.max(0.002, 0.14 * vol), now);
    zg.gain.exponentialRampToValueAtTime(0.001, now + 0.14);
    zip.connect(zg);
    zg.connect(dest);
    zip.start(now);
    zip.stop(now + 0.15);
  }

  /**
   * High-voltage electric arc discharge for Elena's proximity shock-wire trap.
   */
  public playShockZap(sourcePos?: THREE.Vector3): void {
    this.logEvent({ kind: 'shock' });
    if (!this.canPlayWorldAudio() || !this.ctx || !this.noiseBuffer) return;
    if (!this.computeSpatial(sourcePos, 16)) return;
    const dest = this.getOutputDestination();
    if (!dest) return;
    const vol = this._spatialGain;
    const now = this.ctx.currentTime;

    // Crackling arc buzz pulses
    for (let i = 0; i < 3; i++) {
      const t = now + i * 0.075;
      const buzz = this.ctx.createOscillator();
      buzz.type = 'sawtooth';
      buzz.frequency.setValueAtTime(115 + i * 35, t);
      buzz.frequency.linearRampToValueAtTime(62, t + 0.065);
      const bg = this.ctx.createGain();
      bg.gain.setValueAtTime(Math.max(0.002, 0.22 * vol), t);
      bg.gain.exponentialRampToValueAtTime(0.001, t + 0.07);
      buzz.connect(bg);
      bg.connect(dest);
      buzz.start(t);
      buzz.stop(t + 0.075);
    }

    // High-voltage spark snap
    const spark = this.ctx.createBufferSource();
    spark.buffer = this.noiseBuffer;
    const sf = this.ctx.createBiquadFilter();
    sf.type = 'highpass';
    sf.frequency.value = 3100;
    const sg = this.ctx.createGain();
    sg.gain.setValueAtTime(Math.max(0.002, 0.34 * vol), now);
    sg.gain.exponentialRampToValueAtTime(0.001, now + 0.26);
    spark.connect(sf);
    sf.connect(sg);
    sg.connect(dest);
    spark.start(now);
    spark.stop(now + 0.28);
  }

  /**
   * Ominous low brass war-horn alert when Specimen-0 or Commander Vance enters the arena.
   */
  public playBossAlert(): void {
    this.logEvent({ kind: 'boss_alert' });
    if (!this.canPlayWorldAudio() || !this.ctx || !this.masterGain) return;
    const now = this.ctx.currentTime;

    const filter = this.ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(150, now);
    filter.frequency.exponentialRampToValueAtTime(540, now + 0.38);
    filter.frequency.exponentialRampToValueAtTime(160, now + 1.55);
    filter.Q.value = 2.2;

    const master = this.ctx.createGain();
    master.gain.setValueAtTime(0.002, now);
    master.gain.linearRampToValueAtTime(0.42, now + 0.16);
    master.gain.setValueAtTime(0.38, now + 0.95);
    master.gain.exponentialRampToValueAtTime(0.001, now + 1.65);

    filter.connect(master);
    master.connect(this.masterGain);

    // Detuned low brass triad/octave stack (A1 = 55 Hz)
    for (const freq of [55.0, 55.6, 110.3]) {
      const osc = this.ctx.createOscillator();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(freq, now);
      osc.frequency.linearRampToValueAtTime(freq * 0.96, now + 1.6);
      osc.connect(filter);
      osc.start(now);
      osc.stop(now + 1.68);
    }
  }

  public playPickup(): void {
    this.logEvent({ kind: 'pickup' });
    if (!this.canPlayWorldAudio() || !this.ctx || !this.masterGain) return;
    const now = this.ctx.currentTime;
    for (const [t, freq] of [
      [0, 520],
      [0.08, 780]
    ]) {
      const osc = this.ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq, now + t);
      const g = this.ctx.createGain();
      g.gain.setValueAtTime(0.18, now + t);
      g.gain.exponentialRampToValueAtTime(0.001, now + t + 0.12);
      osc.connect(g);
      g.connect(this.masterGain);
      osc.start(now + t);
      osc.stop(now + t + 0.13);
    }
  }

  public playChopperPulse(sourcePos?: THREE.Vector3): void {
    this.logEvent({ kind: 'chopper' });
    if (!this.canPlayWorldAudio() || !this.ctx || !this.noiseBuffer) return;
    if (!this.computeSpatial(sourcePos, 28)) return;
    const dest = this.getOutputDestination();
    if (!dest) return;
    const now = this.ctx.currentTime;
    const n = this.ctx.createBufferSource();
    n.buffer = this.noiseBuffer;
    const f = this.ctx.createBiquadFilter();
    f.type = 'lowpass';
    f.frequency.value = 92;
    f.Q.value = 1.1;
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.001, now);
    g.gain.linearRampToValueAtTime(Math.max(0.002, 0.12 * this._spatialGain), now + 0.045);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.14);
    n.connect(f);
    f.connect(g);
    g.connect(dest);
    n.start(now);
    n.stop(now + 0.15);
  }

  /** Spatial helicopter rotor thump alias for `playChopperPulse`. */
  public playChopper(sourcePos?: THREE.Vector3): void {
    this.playChopperPulse(sourcePos);
  }

  /**
   * Crisp tactical military walkie-talkie squelch beep + 70ms filtered static hiss.
   * Differentiates facility PA (`'aegis'`), encrypted Overwatch radio (`'overwatch'`), and squad PTT (`'comms'`).
   */
  public playRadioChirp(style: RadioChirpStyle = 'comms', sourcePos?: THREE.Vector3): void {
    this.logEvent({ kind: 'radio' });
    if (!this.canPlayWorldAudio() || !this.ctx || !this.noiseBuffer) return;
    if (!this.computeSpatial(sourcePos, 24)) return;
    const dest = this.getOutputDestination();
    if (!dest) return;

    const ctx = this.ctx;
    const now = ctx.currentTime;
    const vol = Math.max(0.002, this._spatialGain);

    // 1. Tailored PTT squelch tone chirp
    if (style === 'aegis') {
      // Cold clinical facility PA intercom double-tone
      for (let i = 0; i < 2; i++) {
        const t = now + i * 0.055;
        const osc = ctx.createOscillator();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(i === 0 ? 1180 : 880, t);
        const g = ctx.createGain();
        g.gain.setValueAtTime(Math.max(0.002, 0.11 * vol), t);
        g.gain.exponentialRampToValueAtTime(0.001, t + 0.048);
        osc.connect(g);
        g.connect(dest);
        osc.start(t);
        osc.stop(t + 0.054);
      }
    } else if (style === 'overwatch') {
      // Urgent encrypted Overwatch tri-chirp squelch
      const freqs = [2220, 1660, 2440];
      for (let i = 0; i < freqs.length; i++) {
        const t = now + i * 0.022;
        const osc = ctx.createOscillator();
        osc.type = 'triangle';
        osc.frequency.setValueAtTime(freqs[i], t);
        const g = ctx.createGain();
        g.gain.setValueAtTime(Math.max(0.002, 0.095 * vol), t);
        g.gain.exponentialRampToValueAtTime(0.001, t + 0.021);
        osc.connect(g);
        g.connect(dest);
        osc.start(t);
        osc.stop(t + 0.024);
      }
    } else {
      // Standard military squad walkie-talkie PTT beep
      const osc = ctx.createOscillator();
      osc.type = 'square';
      osc.frequency.setValueAtTime(1620, now);
      osc.frequency.setValueAtTime(2140, now + 0.022);
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.value = 1950;
      bp.Q.value = 1.8;
      const g = ctx.createGain();
      g.gain.setValueAtTime(Math.max(0.002, 0.08 * vol), now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.046);
      osc.connect(bp);
      bp.connect(g);
      g.connect(dest);
      osc.start(now);
      osc.stop(now + 0.05);
    }

    // 2. Crisp 70ms filtered radio carrier static hiss
    const hiss = ctx.createBufferSource();
    hiss.buffer = this.noiseBuffer;
    const hf = ctx.createBiquadFilter();
    hf.type = 'bandpass';
    hf.frequency.value = style === 'aegis' ? 1650 : style === 'overwatch' ? 2550 : 2180;
    hf.Q.value = 2.4;
    const hg = ctx.createGain();
    hg.gain.setValueAtTime(Math.max(0.002, 0.13 * vol), now);
    hg.gain.exponentialRampToValueAtTime(0.001, now + 0.072);
    hiss.connect(hf);
    hf.connect(hg);
    hg.connect(dest);
    hiss.start(now, Math.random() * 0.45, 0.078);
  }

  /**
   * Crisp mechanical military radio Push-To-Talk (PTT) key-in click + carrier lock pop.
   */
  private playRadioPttClick(dest: AudioNode, atTime: number, gainScale: number): void {
    if (!this.ctx || !this.noiseBuffer) return;
    const ctx = this.ctx;
    const t = Math.max(ctx.currentTime, atTime);
    const vol = Math.max(0.002, Math.min(1.4, gainScale));

    // Mechanical PTT switch micro-click
    const click = ctx.createOscillator();
    click.type = 'triangle';
    click.frequency.setValueAtTime(2480, t);
    click.frequency.exponentialRampToValueAtTime(860, t + 0.012);
    const cg = ctx.createGain();
    cg.gain.setValueAtTime(Math.max(0.002, 0.14 * vol), t);
    cg.gain.exponentialRampToValueAtTime(0.001, t + 0.015);
    click.connect(cg);
    cg.connect(dest);
    click.start(t);
    click.stop(t + 0.018);

    // Short 26ms carrier open static pop
    const pop = ctx.createBufferSource();
    pop.buffer = this.noiseBuffer;
    const pf = ctx.createBiquadFilter();
    pf.type = 'bandpass';
    pf.frequency.value = 2320;
    pf.Q.value = 2.6;
    const pg = ctx.createGain();
    pg.gain.setValueAtTime(Math.max(0.002, 0.11 * vol), t);
    pg.gain.exponentialRampToValueAtTime(0.001, t + 0.026);
    pop.connect(pf);
    pf.connect(pg);
    pg.connect(dest);
    pop.start(t, Math.random() * 0.5, 0.03);
  }

  /**
   * Short realistic radio squelch release crackle + PTT click-out triggered cleanly on natural radio clip completion.
   */
  private playRadioSquelchTail(
    hasSpatialPos: boolean,
    sx: number,
    sy: number,
    sz: number,
    gainScale: number
  ): void {
    if (!this.canPlayWorldAudio() || !this.ctx || !this.noiseBuffer) return;
    let spatialScale = 1.0;
    if (hasSpatialPos) {
      if (!this.computeSpatialXYZ(sx, sy, sz, 26)) return;
      spatialScale = this._spatialGain;
    } else {
      this._isSpatial = false;
      this._spatialPan = 0;
      this._spatialGain = 1.0;
    }
    const dest = this.getOutputDestination();
    if (!dest) return;

    const ctx = this.ctx;
    const now = ctx.currentTime;
    const vol = Math.max(0.002, Math.min(1.4, gainScale * spatialScale));

    // 1. Crisp 58ms descending radio carrier squelch tail crackle
    const squelch = ctx.createBufferSource();
    squelch.buffer = this.noiseBuffer;
    const sf = ctx.createBiquadFilter();
    sf.type = 'bandpass';
    sf.frequency.setValueAtTime(2480, now);
    sf.frequency.exponentialRampToValueAtTime(1160, now + 0.056);
    sf.Q.value = 2.2;
    const sg = ctx.createGain();
    sg.gain.setValueAtTime(Math.max(0.002, 0.15 * vol), now);
    sg.gain.exponentialRampToValueAtTime(0.001, now + 0.058);
    squelch.connect(sf);
    sf.connect(sg);
    sg.connect(dest);
    squelch.start(now, Math.random() * 0.5, 0.064);

    // 2. Mechanical PTT release click-out
    const rel = ctx.createOscillator();
    rel.type = 'triangle';
    rel.frequency.setValueAtTime(1440, now + 0.014);
    rel.frequency.exponentialRampToValueAtTime(620, now + 0.032);
    const rg = ctx.createGain();
    rg.gain.setValueAtTime(Math.max(0.002, 0.11 * vol), now + 0.014);
    rg.gain.exponentialRampToValueAtTime(0.001, now + 0.036);
    rel.connect(rg);
    rg.connect(dest);
    rel.start(now + 0.014);
    rel.stop(now + 0.04);
  }

  /**
   * Sets target adaptive combat music intensity in `[0, 1]`:
   * - `< 0.25`: dark tense atmospheric sub pulse every 2 beats
   * - `0.25..0.68`: driving tactical D-minor bassline + crisp hi-hat/snare pulse
   * - `> 0.68`: boss / extraction climax pulsing synth-bass + minor tension triad stabs + punchy kick
   */
  public setMusicIntensity(level: number): void {
    const safe = Number.isFinite(level) ? level : 0;
    this.musicTargetIntensity = safe <= 0 ? 0 : safe >= 1 ? 1 : safe;
  }

  /**
   * Drives the zero-allocation 128 BPM procedural adaptive combat music engine.
   * Respects `unlocked`, `muted`, `paused`, `masterVolume`, and smoothly ducks to ~0.35x while `isVoicePlaying()` is true.
   */
  public updateMusic(dt: number): void {
    if (!this.unlocked || this.paused || this.muted || !this.ctx || !this.musicBusGain) {
      return;
    }
    if (this.masterVolume <= 0.005) {
      if (this.musicLastAppliedGain !== 0) {
        this.musicBusGain.gain.setTargetAtTime(0, this.ctx.currentTime, 0.05);
        this.musicLastAppliedGain = 0;
      }
      return;
    }

    const clampedDt = dt > 0 ? (dt < 0.1 ? dt : 0.1) : 0;
    const target = this.musicTargetIntensity;
    const blendRate = target > this.musicIntensity ? 2.1 : 0.85;
    this.musicIntensity += (target - this.musicIntensity) * Math.min(1, clampedDt * blendRate);

    if (this.musicIntensity < 0.005 && target <= 0.005) {
      this.musicIntensity = 0;
      if (this.musicLastAppliedGain !== 0) {
        this.musicBusGain.gain.setTargetAtTime(0, this.ctx.currentTime, 0.08);
        this.musicLastAppliedGain = 0;
      }
      return;
    }

    // Automatically duck music gain to ~0.35x whenever any Edge TTS voice clip or speech line is playing
    const targetDuck = this.isVoicePlaying() ? MUSIC_VOICE_DUCK : 1.0;
    const duckRate = targetDuck < this.musicDuckSmoothed ? 16.0 : 5.5;
    this.musicDuckSmoothed += (targetDuck - this.musicDuckSmoothed) * Math.min(1, clampedDt * duckRate);

    const desiredGain = MUSIC_BASE_GAIN * (0.42 + 0.58 * this.musicIntensity) * this.musicDuckSmoothed;
    if (Math.abs(desiredGain - this.musicLastAppliedGain) > 0.002) {
      this.musicBusGain.gain.setTargetAtTime(desiredGain, this.ctx.currentTime, 0.045);
      this.musicLastAppliedGain = desiredGain;
    }

    this.musicStepAccum += clampedDt;
    if (this.musicStepAccum >= MUSIC_STEP_SEC) {
      const steps = Math.floor(this.musicStepAccum / MUSIC_STEP_SEC);
      this.musicStepAccum -= steps * MUSIC_STEP_SEC;
      this.triggerMusicStep(this.musicStepIndex, this.musicIntensity);
      this.musicStepIndex = (this.musicStepIndex + 1) & 31;
    }
  }

  private triggerMusicStep(step: number, intensity: number): void {
    const ctx = this.ctx;
    const bus = this.musicBusGain;
    if (!ctx || !bus) return;
    const now = ctx.currentTime;
    const subStep = step & 15;

    // Tier 1 (< 0.25): Dark tense atmospheric sub pulse every 2 beats (steps 0, 8, 16, 24)
    if (intensity < 0.25) {
      if ((step & 7) === 0) {
        const rootHz = step < 16 ? 36.71 : 32.7; // D1 -> C1 ominous tension
        const sub = ctx.createOscillator();
        sub.type = 'sine';
        sub.frequency.setValueAtTime(rootHz * 1.04, now);
        sub.frequency.exponentialRampToValueAtTime(rootHz, now + 0.42);
        const sg = ctx.createGain();
        sg.gain.setValueAtTime(0.001, now);
        sg.gain.linearRampToValueAtTime(0.56, now + 0.045);
        sg.gain.exponentialRampToValueAtTime(0.001, now + 0.56);
        sub.connect(sg);
        sg.connect(bus);
        sub.start(now);
        sub.stop(now + 0.58);

        // Soft eerie dark drone breath overtone
        const drone = ctx.createOscillator();
        drone.type = 'triangle';
        drone.frequency.setValueAtTime(rootHz * 2, now);
        const df = ctx.createBiquadFilter();
        df.type = 'lowpass';
        df.frequency.setValueAtTime(190, now);
        df.frequency.exponentialRampToValueAtTime(85, now + 0.48);
        const dg = ctx.createGain();
        dg.gain.setValueAtTime(0.001, now);
        dg.gain.linearRampToValueAtTime(0.18, now + 0.08);
        dg.gain.exponentialRampToValueAtTime(0.001, now + 0.52);
        drone.connect(df);
        df.connect(dg);
        dg.connect(bus);
        drone.start(now);
        drone.stop(now + 0.55);
      }
      if (step === 0) {
        // Subtle distant horror tension pulse (A3 muted)
        const ping = ctx.createOscillator();
        ping.type = 'sine';
        ping.frequency.setValueAtTime(220, now);
        const pg = ctx.createGain();
        pg.gain.setValueAtTime(0.001, now);
        pg.gain.linearRampToValueAtTime(0.07, now + 0.05);
        pg.gain.exponentialRampToValueAtTime(0.001, now + 0.62);
        ping.connect(pg);
        pg.connect(bus);
        ping.start(now);
        ping.stop(now + 0.65);
      }
      return;
    }

    const isClimax = intensity > 0.68;
    const tierDrive = isClimax
      ? Math.min(1, (intensity - 0.68) / 0.32)
      : Math.min(1, (intensity - 0.25) / 0.43);

    // 1. Driving Tactical Synth-Bass (Tier 2 grooved 16ths / Tier 3 full high-octane pulsing 16ths)
    let bassHz = MUSIC_BASS_HZ[step];
    if (isClimax && bassHz <= 0) {
      bassHz = step < 16 ? 73.42 : 55.0;
    }
    if (bassHz > 0) {
      const octaveBoost = isClimax && (step & 3) === 2 ? 2.0 : 1.0;
      const bass = ctx.createOscillator();
      bass.type = 'sawtooth';
      bass.frequency.setValueAtTime(bassHz * octaveBoost, now);

      const bf = ctx.createBiquadFilter();
      bf.type = 'lowpass';
      const cutoffPeak = isClimax ? 680 + tierDrive * 520 : 280 + tierDrive * 320;
      bf.frequency.setValueAtTime(cutoffPeak, now);
      bf.frequency.exponentialRampToValueAtTime(115, now + 0.1);
      bf.Q.value = isClimax ? 3.2 : 2.2;

      const bg = ctx.createGain();
      const bLevel = isClimax ? 0.34 : 0.24 + tierDrive * 0.08;
      bg.gain.setValueAtTime(0.002, now);
      bg.gain.linearRampToValueAtTime(bLevel, now + 0.008);
      bg.gain.exponentialRampToValueAtTime(0.001, now + (isClimax ? 0.11 : 0.105));

      bass.connect(bf);
      bf.connect(bg);
      bg.connect(bus);
      bass.start(now);
      bass.stop(now + 0.118);
    }

    // 2. Punchy Tactical / Boss Kick Drum
    const triggerKick = isClimax
      ? subStep === 0 || subStep === 6 || subStep === 8 || subStep === 10 || (step >= 16 && subStep === 14)
      : subStep === 0 || subStep === 10;
    if (triggerKick) {
      const kick = ctx.createOscillator();
      kick.type = 'sine';
      kick.frequency.setValueAtTime(isClimax ? 132 : 112, now);
      kick.frequency.exponentialRampToValueAtTime(38, now + 0.105);
      const kg = ctx.createGain();
      const kLevel = isClimax ? 0.62 : 0.36 + tierDrive * 0.14;
      kg.gain.setValueAtTime(kLevel, now);
      kg.gain.exponentialRampToValueAtTime(0.001, now + 0.12);
      kick.connect(kg);
      kg.connect(bus);
      kick.start(now);
      kick.stop(now + 0.125);
    }

    // 3. Crisp Tactical Snare on beats 2 & 4 (subStep 4, 12)
    if ((subStep === 4 || subStep === 12) && this.noiseBuffer) {
      const snNoise = ctx.createBufferSource();
      snNoise.buffer = this.noiseBuffer;
      const sf = ctx.createBiquadFilter();
      sf.type = 'bandpass';
      sf.frequency.setValueAtTime(isClimax ? 2150 : 1850, now);
      sf.Q.value = 1.4;
      const sg = ctx.createGain();
      const sLevel = isClimax ? 0.32 : 0.16 + tierDrive * 0.11;
      sg.gain.setValueAtTime(sLevel, now);
      sg.gain.exponentialRampToValueAtTime(0.001, now + 0.088);
      snNoise.connect(sf);
      sf.connect(sg);
      sg.connect(bus);
      snNoise.start(now, (step * 0.037) % 0.85, 0.095);

      const snBody = ctx.createOscillator();
      snBody.type = 'triangle';
      snBody.frequency.setValueAtTime(215, now);
      snBody.frequency.exponentialRampToValueAtTime(118, now + 0.055);
      const sbg = ctx.createGain();
      sbg.gain.setValueAtTime(sLevel * 0.65, now);
      sbg.gain.exponentialRampToValueAtTime(0.001, now + 0.062);
      snBody.connect(sbg);
      sbg.connect(bus);
      snBody.start(now);
      snBody.stop(now + 0.068);
    }

    // 4. Crisp 16th-Note Hi-Hat Pulse
    if (this.noiseBuffer && (isClimax || (step & 1) === 1)) {
      const accent = (step & 3) === 2;
      const hat = ctx.createBufferSource();
      hat.buffer = this.noiseBuffer;
      const hf = ctx.createBiquadFilter();
      hf.type = 'highpass';
      hf.frequency.value = accent ? 6400 : 7600;
      const hg = ctx.createGain();
      const hLevel = (isClimax ? 0.14 : 0.09 + tierDrive * 0.04) * (accent ? 1.25 : 0.65);
      hg.gain.setValueAtTime(hLevel, now);
      hg.gain.exponentialRampToValueAtTime(0.001, now + (accent ? 0.042 : 0.024));
      hat.connect(hf);
      hf.connect(hg);
      hg.connect(bus);
      hat.start(now, (step * 0.041) % 0.9, accent ? 0.048 : 0.028);
    }

    // 5. Tier 3 (> 0.68) Dramatic Minor Tension Triad Stabs (Boss / Extraction Climax)
    if (isClimax && (subStep === 0 || subStep === 6 || subStep === 12)) {
      const chordIdx = step < 8 ? 0 : step < 16 ? 1 : step < 24 ? 2 : 3;
      const baseOffset = chordIdx * 3;
      const stabFilter = ctx.createBiquadFilter();
      stabFilter.type = 'lowpass';
      stabFilter.frequency.setValueAtTime(2450 + tierDrive * 650, now);
      stabFilter.frequency.exponentialRampToValueAtTime(420, now + 0.24);
      stabFilter.Q.value = 1.6;

      const stabGain = ctx.createGain();
      const stabLevel = 0.16 + tierDrive * 0.08;
      stabGain.gain.setValueAtTime(0.002, now);
      stabGain.gain.linearRampToValueAtTime(stabLevel, now + 0.012);
      stabGain.gain.exponentialRampToValueAtTime(0.001, now + 0.25);

      stabFilter.connect(stabGain);
      stabGain.connect(bus);

      for (let v = 0; v < 3; v++) {
        const osc = ctx.createOscillator();
        osc.type = 'sawtooth';
        osc.frequency.setValueAtTime(MUSIC_TRIAD_CHORDS[baseOffset + v], now);
        osc.connect(stabFilter);
        osc.start(now);
        osc.stop(now + 0.26);
      }
    }
  }

  /**
   * Sleek rising Halo / Call of Duty harmonic kill-medal chime, distinct per tier.
   */
  public playKillMedal(tier: KillMedalTier): void {
    this.logEvent({ kind: 'medal', flag: tier === 'headshot' || tier === 'boss' });
    if (!this.canPlayWorldAudio() || !this.ctx || !this.masterGain) return;
    const ctx = this.ctx;
    const dest = this.masterGain;
    const now = ctx.currentTime;

    if (tier === 'headshot') {
      // Razor-crisp crystalline precision ping (D6 -> A6)
      for (let i = 0; i < 2; i++) {
        const t = now + i * 0.042;
        const freq = i === 0 ? 1174.66 : 1760.0;
        const osc = ctx.createOscillator();
        osc.type = i === 0 ? 'triangle' : 'sine';
        osc.frequency.setValueAtTime(freq, t);
        const g = ctx.createGain();
        g.gain.setValueAtTime(0.002, t);
        g.gain.linearRampToValueAtTime(i === 0 ? 0.22 : 0.19, t + 0.008);
        g.gain.exponentialRampToValueAtTime(0.001, t + 0.17);
        osc.connect(g);
        g.connect(dest);
        osc.start(t);
        osc.stop(t + 0.18);
      }
      return;
    }

    if (tier === 'double') {
      // Clean two-note ascending fifth chime (D5 -> A5)
      for (let i = 0; i < 2; i++) {
        const t = now + i * 0.068;
        const freq = i === 0 ? 587.33 : 880.0;
        const osc = ctx.createOscillator();
        osc.type = 'triangle';
        osc.frequency.setValueAtTime(freq, t);
        const g = ctx.createGain();
        g.gain.setValueAtTime(0.002, t);
        g.gain.linearRampToValueAtTime(0.24, t + 0.01);
        g.gain.exponentialRampToValueAtTime(0.001, t + 0.22);
        osc.connect(g);
        g.connect(dest);
        osc.start(t);
        osc.stop(t + 0.24);
      }
      return;
    }

    if (tier === 'triple') {
      // Heroic three-note rising triad (D5 -> F#5 -> D6)
      for (let i = 0; i < 3; i++) {
        const t = now + i * 0.06;
        const freq = i === 0 ? 587.33 : i === 1 ? 739.99 : 1174.66;
        const osc = ctx.createOscillator();
        osc.type = 'triangle';
        osc.frequency.setValueAtTime(freq, t);
        const g = ctx.createGain();
        g.gain.setValueAtTime(0.002, t);
        g.gain.linearRampToValueAtTime(0.23, t + 0.01);
        g.gain.exponentialRampToValueAtTime(0.001, t + (i === 2 ? 0.3 : 0.2));
        osc.connect(g);
        g.connect(dest);
        osc.start(t);
        osc.stop(t + 0.32);
      }
      return;
    }

    if (tier === 'rampage') {
      // Electrifying four-note power arpeggio (D5 -> A5 -> D6 -> F#6) + subtle sub punch
      const sub = ctx.createOscillator();
      sub.type = 'sine';
      sub.frequency.setValueAtTime(146.83, now);
      sub.frequency.exponentialRampToValueAtTime(73.42, now + 0.24);
      const sg = ctx.createGain();
      sg.gain.setValueAtTime(0.24, now);
      sg.gain.exponentialRampToValueAtTime(0.001, now + 0.28);
      sub.connect(sg);
      sg.connect(dest);
      sub.start(now);
      sub.stop(now + 0.3);

      for (let i = 0; i < 4; i++) {
        const t = now + i * 0.052;
        const freq = i === 0 ? 587.33 : i === 1 ? 880.0 : i === 2 ? 1174.66 : 1479.98;
        const osc = ctx.createOscillator();
        osc.type = i === 3 ? 'sine' : 'triangle';
        osc.frequency.setValueAtTime(freq, t);
        const g = ctx.createGain();
        g.gain.setValueAtTime(0.002, t);
        g.gain.linearRampToValueAtTime(0.24, t + 0.008);
        g.gain.exponentialRampToValueAtTime(0.001, t + (i === 3 ? 0.38 : 0.22));
        osc.connect(g);
        g.connect(dest);
        osc.start(t);
        osc.stop(t + 0.4);
      }
      return;
    }

    // 'boss': Triumphant cinematic brass-chime chord + deep sub impact
    const bossSub = ctx.createOscillator();
    bossSub.type = 'sine';
    bossSub.frequency.setValueAtTime(110, now);
    bossSub.frequency.exponentialRampToValueAtTime(36.71, now + 0.48);
    const bsg = ctx.createGain();
    bsg.gain.setValueAtTime(0.42, now);
    bsg.gain.exponentialRampToValueAtTime(0.001, now + 0.56);
    bossSub.connect(bsg);
    bsg.connect(dest);
    bossSub.start(now);
    bossSub.stop(now + 0.58);

    const chordFilter = ctx.createBiquadFilter();
    chordFilter.type = 'lowpass';
    chordFilter.frequency.setValueAtTime(3400, now);
    chordFilter.frequency.exponentialRampToValueAtTime(920, now + 0.65);
    const cg = ctx.createGain();
    cg.gain.setValueAtTime(0.002, now);
    cg.gain.linearRampToValueAtTime(0.26, now + 0.03);
    cg.gain.exponentialRampToValueAtTime(0.001, now + 0.72);
    chordFilter.connect(cg);
    cg.connect(dest);

    for (let i = 0; i < 4; i++) {
      const freq = i === 0 ? 293.66 : i === 1 ? 440.0 : i === 2 ? 587.33 : 880.0;
      const osc = ctx.createOscillator();
      osc.type = i < 2 ? 'sawtooth' : 'triangle';
      osc.frequency.setValueAtTime(freq, now + i * 0.028);
      osc.connect(chordFilter);
      osc.start(now + i * 0.028);
      osc.stop(now + 0.75);
    }
  }

  /**
   * Bright electric synth arpeggio for combat power-up pickups (Overdrive, 2x Overcharge, Max Ammo & Armor).
   */
  public playPowerUp(): void {
    this.logEvent({ kind: 'powerup' });
    if (!this.canPlayWorldAudio() || !this.ctx || !this.masterGain) return;
    const ctx = this.ctx;
    const dest = this.masterGain;
    const now = ctx.currentTime;

    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(1600, now);
    filter.frequency.exponentialRampToValueAtTime(4800, now + 0.24);
    filter.Q.value = 2.0;
    filter.connect(dest);

    // 5-note bright electric ascending arpeggio (D5 -> F#5 -> A5 -> D6 -> A6)
    for (let i = 0; i < 5; i++) {
      const t = now + i * 0.046;
      const freq = i === 0 ? 587.33 : i === 1 ? 739.99 : i === 2 ? 880.0 : i === 3 ? 1174.66 : 1760.0;
      const osc = ctx.createOscillator();
      osc.type = i < 3 ? 'sawtooth' : 'triangle';
      osc.frequency.setValueAtTime(freq, t);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.002, t);
      g.gain.linearRampToValueAtTime(i === 4 ? 0.22 : 0.16, t + 0.008);
      g.gain.exponentialRampToValueAtTime(0.001, t + (i === 4 ? 0.32 : 0.16));
      osc.connect(g);
      g.connect(filter);
      osc.start(t);
      osc.stop(t + 0.34);
    }

    // Warm resonant sub bloom
    const sub = ctx.createOscillator();
    sub.type = 'sine';
    sub.frequency.setValueAtTime(146.83, now);
    sub.frequency.exponentialRampToValueAtTime(293.66, now + 0.22);
    const sg = ctx.createGain();
    sg.gain.setValueAtTime(0.18, now);
    sg.gain.exponentialRampToValueAtTime(0.001, now + 0.32);
    sub.connect(sg);
    sg.connect(dest);
    sub.start(now);
    sub.stop(now + 0.34);
  }

  /**
   * Deep futuristic Pack-a-Punch harmonic power-up sweep for Armory Weapon Overclock (MK-II / MK-III).
   */
  public playOverclock(): void {
    this.logEvent({ kind: 'overclock' });
    if (!this.canPlayWorldAudio() || !this.ctx || !this.masterGain) return;
    const ctx = this.ctx;
    const dest = this.masterGain;
    const now = ctx.currentTime;

    // 1. Deep magnetic turbine spin-up sweep (65 -> 293.66 Hz)
    const sweepFilter = ctx.createBiquadFilter();
    sweepFilter.type = 'lowpass';
    sweepFilter.frequency.setValueAtTime(180, now);
    sweepFilter.frequency.exponentialRampToValueAtTime(3400, now + 0.42);
    sweepFilter.frequency.exponentialRampToValueAtTime(1100, now + 0.85);
    sweepFilter.Q.value = 3.4;

    const sweepGain = ctx.createGain();
    sweepGain.gain.setValueAtTime(0.002, now);
    sweepGain.gain.linearRampToValueAtTime(0.32, now + 0.28);
    sweepGain.gain.setValueAtTime(0.28, now + 0.44);
    sweepGain.gain.exponentialRampToValueAtTime(0.001, now + 0.88);
    sweepFilter.connect(sweepGain);
    sweepGain.connect(dest);

    for (let i = 0; i < 2; i++) {
      const turbine = ctx.createOscillator();
      turbine.type = 'sawtooth';
      const detune = i === 0 ? 1.0 : 1.007;
      turbine.frequency.setValueAtTime(65.41 * detune, now);
      turbine.frequency.exponentialRampToValueAtTime(293.66 * detune, now + 0.42);
      turbine.connect(sweepFilter);
      turbine.start(now);
      turbine.stop(now + 0.9);
    }

    // 2. Mechanical bolt/capacitor lock-in burst + shimmering harmonic chord at +0.42s
    const lockT = now + 0.42;
    if (this.noiseBuffer) {
      const snap = ctx.createBufferSource();
      snap.buffer = this.noiseBuffer;
      const sf = ctx.createBiquadFilter();
      sf.type = 'bandpass';
      sf.frequency.value = 2600;
      sf.Q.value = 2.4;
      const sg = ctx.createGain();
      sg.gain.setValueAtTime(0.26, lockT);
      sg.gain.exponentialRampToValueAtTime(0.001, lockT + 0.08);
      snap.connect(sf);
      sf.connect(sg);
      sg.connect(dest);
      snap.start(lockT, 0.1, 0.09);
    }

    for (let i = 0; i < 4; i++) {
      const freq = i === 0 ? 293.66 : i === 1 ? 440.0 : i === 2 ? 587.33 : 1174.66;
      const chime = ctx.createOscillator();
      chime.type = i === 3 ? 'sine' : 'triangle';
      chime.frequency.setValueAtTime(freq, lockT);
      const cg = ctx.createGain();
      cg.gain.setValueAtTime(0.002, lockT);
      cg.gain.linearRampToValueAtTime(i === 3 ? 0.18 : 0.15, lockT + 0.015);
      cg.gain.exponentialRampToValueAtTime(0.001, lockT + 0.52);
      chime.connect(cg);
      cg.connect(dest);
      chime.start(lockT);
      chime.stop(lockT + 0.55);
    }
  }

  private bindSpeechVoices(): void {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    try {
      const synth = window.speechSynthesis;
      const refresh = () => {
        try {
          const list = synth.getVoices();
          if (list && list.length > 0) {
            this.cachedVoices = list;
          }
        } catch {
          // Ignore browser voice query failures
        }
      };
      refresh();
      if (!this.voicesBound) {
        this.voicesBound = true;
        if (typeof synth.addEventListener === 'function') {
          synth.addEventListener('voiceschanged', refresh);
        }
      }
    } catch {
      // Headless / restricted browser fallback
    }
  }

  private pickVoiceForRole(role: VoiceRole): SpeechSynthesisVoice | null {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return null;
    if (this.cachedVoices.length === 0) {
      try {
        this.cachedVoices = window.speechSynthesis.getVoices() ?? [];
      } catch {
        return null;
      }
    }
    if (this.cachedVoices.length === 0) return null;

    const english = this.cachedVoices.filter((v) => v.lang && v.lang.toLowerCase().startsWith('en'));
    const pool = english.length > 0 ? english : this.cachedVoices;

    const femaleHints = ['samantha', 'victoria', 'karen', 'zira', 'aria', 'jenny', 'susan', 'female', 'moira', 'tessa', 'ava', 'allison'];
    const maleHints = ['daniel', 'alex', 'david', 'guy', 'mark', 'james', 'george', 'male', 'arthur', 'aaron', 'fred', 'tom', 'christopher'];

    const findMatch = (hints: string[]): SpeechSynthesisVoice | null => {
      for (let i = 0; i < hints.length; i++) {
        const h = hints[i];
        const found = pool.find((v) => v.name.toLowerCase().includes(h));
        if (found) return found;
      }
      return null;
    };

    if (role === 'player_female' || role === 'elena' || role === 'talia') {
      return findMatch(femaleHints) ?? pool[0] ?? null;
    }
    if (
      role === 'player_male' ||
      role === 'soldier' ||
      role === 'marcus' ||
      role === 'leo' ||
      role === 'jax' ||
      role === 'purge' ||
      role === 'warden' ||
      role === 'voss' ||
      role === 'pilot'
    ) {
      return findMatch(maleHints) ?? pool[0] ?? null;
    }
    if (role === 'aegis') {
      // Cold clinical intercom prefers neutral/UK/US system voice
      const clinical = pool.find((v) => /en[-_]gb|google us|samantha|alex|daniel/i.test(`${v.lang} ${v.name}`));
      return clinical ?? pool[0] ?? null;
    }
    // 'overwatch' fallback
    return findMatch(maleHints) ?? pool[0] ?? null;
  }

  private computeSpatialXYZ(x: number, y: number, z: number, refDist = 14): boolean {
    const dx = x - this.listenerX;
    const dy = y - this.listenerY;
    const dz = z - this.listenerZ;
    const dist = Math.hypot(dx, dy, dz);
    const atten = 1 / (1 + dist / refDist);
    if (atten < 0.015) {
      this._spatialGain = 0;
      this._spatialPan = 0;
      this._isSpatial = true;
      return false;
    }

    const horizDist = Math.hypot(dx, dz);
    let pan = 0;
    if (horizDist > 0.2) {
      const dotRight = (dx * this.listenerRightX + dz * this.listenerRightZ) / horizDist;
      const nearBlend = horizDist < 2.0 ? horizDist * 0.5 : 1.0;
      pan = Math.max(-0.85, Math.min(0.85, dotRight * nearBlend));
    }

    this._spatialGain = atten;
    this._spatialPan = pan;
    this._isSpatial = true;
    return true;
  }

  private resolveVoiceUrl(relativeUrl: string): string {
    const clean = relativeUrl.replace(/^\.?\//, '');
    return `./${clean}`;
  }

  private async loadVoiceBuffer(clipId: VoiceClipId): Promise<AudioBuffer | null> {
    const cached = this.voiceBuffers.get(clipId);
    if (cached) return cached;

    const existing = this.voicePending.get(clipId);
    if (existing) return existing;

    if (!this.ctx) {
      this.unlock();
    }
    const ctx = this.ctx;
    const entry = VOICE_MANIFEST[clipId];
    if (!ctx || !entry || typeof fetch !== 'function') {
      return null;
    }

    const url = this.resolveVoiceUrl(entry.url);
    const promise = (async (): Promise<AudioBuffer | null> => {
      try {
        const resp = await fetch(url);
        if (!resp.ok) return null;
        const arrayBuf = await resp.arrayBuffer();
        if (!this.ctx || arrayBuf.byteLength < 128) return null;
        const decoded = await this.ctx.decodeAudioData(arrayBuf.slice(0));
        this.voiceBuffers.set(clipId, decoded);
        return decoded;
      } catch {
        return null;
      } finally {
        this.voicePending.delete(clipId);
      }
    })();

    this.voicePending.set(clipId, promise);
    return promise;
  }

  /**
   * Non-blocking preload helper for warming specific Edge Neural TTS voice clips into RAM.
   */
  public preloadVoiceClips(clipIds: readonly VoiceClipId[]): void {
    for (let i = 0; i < clipIds.length; i++) {
      const id = clipIds[i];
      if (!this.voiceBuffers.has(id) && !this.voicePending.has(id)) {
        void this.loadVoiceBuffer(id);
      }
    }
  }

  /**
   * Returns `true` if a pre-baked Edge Neural TTS voice clip or fallback speech line is currently playing.
   */
  public isVoicePlaying(): boolean {
    if (this.activeVoicePlaying) return true;
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      try {
        return Boolean(window.speechSynthesis.speaking || window.speechSynthesis.pending);
      } catch {
        return false;
      }
    }
    return false;
  }

  private stopActiveWebAudioVoice(): void {
    const src = this.activeVoiceSource;
    const gain = this.activeVoiceGain;
    this.activeVoiceSource = null;
    this.activeVoiceGain = null;
    this.activeVoicePlaying = false;

    if (src) {
      src.onended = null;
      try {
        src.stop();
      } catch {
        // Already ended or not yet started
      }
      try {
        src.disconnect();
      } catch {
        // Already disconnected
      }
    }
    if (gain) {
      try {
        gain.disconnect();
      } catch {
        // Already disconnected
      }
    }
  }

  /**
   * Immediately stops any active pre-baked Edge Neural TTS `AudioBufferSourceNode`, cancels in-flight clip loads,
   * clears scheduled radio timers, and cancels fallback Web Speech synthesis cleanly on skip/pause/restart.
   */
  public stopVoice(): void {
    this.voicePlaybackToken++;
    if (this.pendingVoiceTimer !== null) {
      window.clearTimeout(this.pendingVoiceTimer);
      this.pendingVoiceTimer = null;
    }
    this.stopActiveWebAudioVoice();
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      try {
        window.speechSynthesis.cancel();
      } catch {
        // Safe no-op
      }
    }
  }

  /**
   * Fetches & caches a pre-baked Microsoft Edge Neural TTS MP3 on demand and plays it cleanly through Web Audio:
   * - `'clean'`: Crystal-clear direct stereo internal character monologue (Marcus, Elena, Leo, Talia, Jax)
   * - `'intercom'`: Facility PA bandpass (420-2800 Hz) + subtle 2-tap corridor reverb echo + PA chime
   * - `'radio'`: Tactical walkie-talkie bandpass (500-2400 Hz) + mild soft-clip saturation + squelch chirp
   * - Optional 3D spatial `StereoPannerNode` & inverse-distance attenuation when `sourcePos` is supplied!
   */
  public async playVoiceClip(
    clipId: VoiceClipId,
    options?: PlayVoiceClipOptions
  ): Promise<boolean> {
    const entry = VOICE_MANIFEST[clipId];
    if (!entry) return false;

    const interrupt = options?.interrupt ?? true;
    const volumeScale = options?.volumeScale ?? 1.0;
    const hasSpatialPos = Boolean(options?.sourcePos);
    const sx = options?.sourcePos ? options.sourcePos.x : 0;
    const sy = options?.sourcePos ? options.sourcePos.y : 0;
    const sz = options?.sourcePos ? options.sourcePos.z : 0;

    this.logEvent({ kind: 'voice', clipId, volume: volumeScale });
    if (!this.voiceEnabled || this.muted || this.paused || this.masterVolume <= 0.01) {
      return false;
    }

    if (!interrupt && this.isVoicePlaying()) {
      return false;
    }

    if (hasSpatialPos && !this.computeSpatialXYZ(sx, sy, sz, 26)) {
      return false;
    }

    if (!this.ctx || !this.masterGain) {
      this.unlock();
    }
    if (!this.ctx || !this.masterGain) {
      return false;
    }
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }

    if (interrupt) {
      this.stopVoice();
    } else {
      // Reserve voice slot against lower-priority barks while MP3 decodes
      this.activeVoicePlaying = true;
    }

    const token = ++this.voicePlaybackToken;
    this.activeVoicePlaying = true;

    // Pre-roll PA chime or tactical radio squelch for external channels
    let preRollSec = 0;
    if (!options?.skipChirp && entry.filter === 'intercom') {
      this.playRadioChirp('aegis', options?.sourcePos);
      preRollSec = 0.075;
    } else if (!options?.skipChirp && entry.filter === 'radio') {
      const chirpStyle: RadioChirpStyle =
        entry.actor === 'purge' ? 'comms' : 'overwatch';
      this.playRadioChirp(chirpStyle, options?.sourcePos);
      preRollSec = 0.065;
    }

    const requestedStartAt = this.ctx.currentTime + preRollSec;
    const buffer = await this.loadVoiceBuffer(clipId);

    // Abort cleanly if stopped, interrupted, paused, muted, or disposed during fetch/decode
    if (
      token !== this.voicePlaybackToken ||
      !buffer ||
      !this.ctx ||
      !this.masterGain ||
      !this.voiceEnabled ||
      this.muted ||
      this.paused ||
      this.masterVolume <= 0.01
    ) {
      if (token === this.voicePlaybackToken && !this.activeVoiceSource) {
        this.activeVoicePlaying = false;
      }
      return false;
    }

    // Recompute live spatial panning & attenuation at actual playback time (zero allocations)
    let spatialGain = 1.0;
    if (hasSpatialPos) {
      if (!this.computeSpatialXYZ(sx, sy, sz, 26)) {
        this.activeVoicePlaying = false;
        return false;
      }
      spatialGain = this._spatialGain;
    } else {
      this._isSpatial = false;
      this._spatialPan = 0;
      this._spatialGain = 1.0;
    }

    const ctx = this.ctx;
    const dest = this.getOutputDestination();
    if (!dest) {
      this.activeVoicePlaying = false;
      return false;
    }

    const src = ctx.createBufferSource();
    src.buffer = buffer;

    const voiceGain = ctx.createGain();
    // Calibrated for -14 LUFS studio-mastered MP3s: punchy & authoritative over combat without clipping
    const baseBusBoost =
      entry.filter === 'clean' ? 1.24 : entry.filter === 'intercom' ? 1.2 : 1.18;
    const finalGain = Math.max(0.01, Math.min(1.65, baseBusBoost * entry.gain * volumeScale * spatialGain));
    voiceGain.gain.value = finalGain;
    voiceGain.connect(dest);

    if (entry.filter === 'intercom') {
      // Facility PA Intercom: 420-2800 Hz bandpass + presence peak + crisp 2-tap hall reverb echo
      const hp = ctx.createBiquadFilter();
      hp.type = 'highpass';
      hp.frequency.value = 420;
      hp.Q.value = 0.85;

      const lp = ctx.createBiquadFilter();
      lp.type = 'lowpass';
      lp.frequency.value = 2800;
      lp.Q.value = 0.95;

      const peak = ctx.createBiquadFilter();
      peak.type = 'peaking';
      peak.frequency.value = 1650;
      peak.Q.value = 1.1;
      peak.gain.value = 2.8;

      src.connect(hp);
      hp.connect(lp);
      lp.connect(peak);

      // Dry PA core
      peak.connect(voiceGain);

      // Tap 1: 85ms crisp corridor reflection
      const delay1 = ctx.createDelay(0.25);
      delay1.delayTime.value = 0.085;
      const echoLp1 = ctx.createBiquadFilter();
      echoLp1.type = 'lowpass';
      echoLp1.frequency.value = 1900;
      const echoG1 = ctx.createGain();
      echoG1.gain.value = 0.22;
      peak.connect(delay1);
      delay1.connect(echoLp1);
      echoLp1.connect(echoG1);
      echoG1.connect(voiceGain);

      // Tap 2: 165ms distant concrete hall tail
      const delay2 = ctx.createDelay(0.25);
      delay2.delayTime.value = 0.165;
      const echoLp2 = ctx.createBiquadFilter();
      echoLp2.type = 'lowpass';
      echoLp2.frequency.value = 1350;
      const echoG2 = ctx.createGain();
      echoG2.gain.value = 0.1;
      peak.connect(delay2);
      delay2.connect(echoLp2);
      echoLp2.connect(echoG2);
      echoG2.connect(voiceGain);
    } else if (entry.filter === 'radio') {
      // Tactical Walkie-Talkie Radio: 480-2550 Hz bandpass + warm soft-clip saturation + PTT click-in & squelch tail
      const hp = ctx.createBiquadFilter();
      hp.type = 'highpass';
      hp.frequency.value = 480;
      hp.Q.value = 0.95;

      const lp = ctx.createBiquadFilter();
      lp.type = 'lowpass';
      lp.frequency.value = 2550;
      lp.Q.value = 1.1;

      const preDrive = ctx.createGain();
      preDrive.gain.value = 1.22;

      const shaper = ctx.createWaveShaper();
      if (!this.radioDriveCurve) this.createRadioDriveCurve();
      shaper.curve = this.radioDriveCurve;
      shaper.oversample = '2x';

      const postLp = ctx.createBiquadFilter();
      postLp.type = 'lowpass';
      postLp.frequency.value = 2650;
      postLp.Q.value = 0.8;

      src.connect(hp);
      hp.connect(lp);
      lp.connect(preDrive);
      preDrive.connect(shaper);
      shaper.connect(postLp);
      postLp.connect(voiceGain);
    } else {
      // Clean direct stereo internal survivor monologue (gentle 80 Hz rumble cut only)
      const hp = ctx.createBiquadFilter();
      hp.type = 'highpass';
      hp.frequency.value = 80;
      hp.Q.value = 0.7;
      src.connect(hp);
      hp.connect(voiceGain);
    }

    this.activeVoiceSource = src;
    this.activeVoiceGain = voiceGain;
    this.activeVoicePlaying = true;

    const tailGainScale = Math.max(0.25, Math.min(1.15, volumeScale * entry.gain));

    src.onended = () => {
      const wasActive = this.activeVoiceSource === src;
      if (wasActive) {
        this.activeVoiceSource = null;
        this.activeVoiceGain = null;
        this.activeVoicePlaying = false;
      }
      try {
        src.disconnect();
      } catch {
        // Safe cleanup
      }
      if (entry.filter === 'radio' && wasActive && token === this.voicePlaybackToken) {
        // Authentic radio squelch crackle + PTT release click on natural clip finish
        this.playRadioSquelchTail(hasSpatialPos, sx, sy, sz, tailGainScale);
      }
      if (entry.filter === 'intercom') {
        window.setTimeout(() => {
          try {
            voiceGain.disconnect();
          } catch {
            // Already disconnected by stopVoice/dispose
          }
        }, 220);
      } else {
        try {
          voiceGain.disconnect();
        } catch {
          // Safe cleanup
        }
      }
    };

    const startAt = Math.max(ctx.currentTime, requestedStartAt);
    try {
      if (entry.filter === 'radio') {
        // Crisp PTT click-in right as the carrier opens
        this.playRadioPttClick(dest, Math.max(ctx.currentTime, startAt - 0.018), volumeScale * spatialGain);
      }
      src.start(startAt);
      return true;
    } catch {
      this.stopActiveWebAudioVoice();
      return false;
    }
  }

  /**
   * Speaks a story cutscene line, survivor internal monologue, PA alert, or radio dispatch.
   * - ALWAYS resolves to pre-baked Microsoft Edge Neural TTS MP3 clips first (via explicit `clipId` or `matchVoiceClipId(text, voiceRole)`).
   * - Falls back to browser `speechSynthesis` ONLY if an unknown dynamic string has no matching Edge TTS clip.
   */
  public speakVoiceLine(
    text: string,
    voiceRole: VoiceRole,
    interrupt = true,
    clipId?: VoiceClipId | string
  ): void {
    const resolvedClip = resolveVoiceClipId(clipId) ?? matchVoiceClipId(text, voiceRole);
    if (resolvedClip) {
      void this.playVoiceClip(resolvedClip, { interrupt });
      return;
    }
    this.speakVoiceLineFallback(text, voiceRole, interrupt, 1.0, true);
  }

  private speakVoiceLineFallback(
    text: string,
    voiceRole: VoiceRole,
    interrupt: boolean,
    gainScale: number,
    emitRadioChirp: boolean
  ): void {
    const cleaned = text.replace(/^\s*\[[^\]]+\]\s*/, '').replace(/\s+/g, ' ').trim();
    if (!cleaned) return;

    this.logEvent({ kind: 'voice' });
    if (!this.voiceEnabled || this.muted || this.paused || this.masterVolume <= 0.01) return;

    if (!interrupt && this.isVoicePlaying()) {
      return;
    }

    if (typeof window === 'undefined' || !('speechSynthesis' in window) || typeof SpeechSynthesisUtterance === 'undefined') {
      return;
    }

    const synth = window.speechSynthesis;
    if (interrupt) {
      this.stopVoice();
    }

    const isExternalRadio =
      voiceRole === 'aegis' ||
      voiceRole === 'overwatch' ||
      voiceRole === 'soldier' ||
      voiceRole === 'voss' ||
      voiceRole === 'pilot' ||
      voiceRole === 'purge' ||
      voiceRole === 'warden';
    if (emitRadioChirp && isExternalRadio) {
      const chirpStyle: RadioChirpStyle =
        voiceRole === 'aegis'
          ? 'aegis'
          : voiceRole === 'overwatch' || voiceRole === 'voss' || voiceRole === 'pilot'
            ? 'overwatch'
            : 'comms';
      this.playRadioChirp(chirpStyle);
    }

    const dispatchSpeak = () => {
      this.pendingVoiceTimer = null;
      if (!this.voiceEnabled || this.muted || this.paused || this.masterVolume <= 0.01) return;
      try {
        const utter = new SpeechSynthesisUtterance(cleaned);
        utter.lang = 'en-US';
        const picked = this.pickVoiceForRole(voiceRole);
        if (picked) {
          utter.voice = picked;
        }

        if (voiceRole === 'player_male' || voiceRole === 'marcus' || voiceRole === 'leo' || voiceRole === 'jax') {
          utter.pitch = 0.86;
          utter.rate = 0.98;
        } else if (voiceRole === 'player_female' || voiceRole === 'elena' || voiceRole === 'talia') {
          utter.pitch = 1.08;
          utter.rate = 1.02;
        } else if (voiceRole === 'aegis') {
          utter.pitch = 0.78;
          utter.rate = 1.12;
        } else if (voiceRole === 'overwatch' || voiceRole === 'voss' || voiceRole === 'pilot') {
          utter.pitch = 1.02;
          utter.rate = 1.08;
        } else {
          utter.pitch = 0.82;
          utter.rate = 1.16;
        }

        const roleBaseVol = voiceRole === 'soldier' || voiceRole === 'purge' ? 0.64 : 0.92;
        utter.volume = Math.max(0.05, Math.min(1.0, this.masterVolume * roleBaseVol * gainScale));
        synth.speak(utter);
      } catch {
        // Gracefully ignore browser speech restrictions
      }
    };

    if (emitRadioChirp && (voiceRole === 'aegis' || voiceRole === 'overwatch' || voiceRole === 'voss' || voiceRole === 'pilot')) {
      this.pendingVoiceTimer = window.setTimeout(dispatchSpeak, 85);
    } else {
      dispatchSpeak();
    }
  }

  /**
   * Spatial 3D Purge Corps & Commander Vance tactical comms via real pre-baked Edge Neural TTS MP3s
   * routed through the walkie-talkie radio bandpass + mild saturation DSP chain.
   * Global 3.5s cooldown (2.2s for Commander Vance boss taunts) keeps firefights intense like Halo without voice chaos!
   */
  public playSoldierBark(event: SoldierBarkEvent, sourcePos?: THREE.Vector3): void {
    if (!this.combatAudioEnabled) return;
    this.logEvent({ kind: 'soldier_bark' });
    if (!this.canPlayWorldAudio()) return;
    if (!this.computeSpatial(sourcePos, 26)) return;
    const spatialGain = this._spatialGain;
    if (spatialGain < 0.08) return;

    const nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now();

    // Spatialized Purge Corps walkie-talkie squelch crackle (throttled to avoid radio spam)
    let emittedChirp = false;
    if (nowMs - this.lastSoldierChirpMs >= 900) {
      this.lastSoldierChirpMs = nowMs;
      this.playRadioChirp(event === 'warden_taunt' ? 'overwatch' : 'comms', sourcePos);
      emittedChirp = true;
    }

    // Global speech cooldown (3.5s standard / 2.2s Warden boss taunt) + never interrupt active story voice-over!
    const cooldownMs = event === 'warden_taunt' ? 2200 : 3500;
    if (nowMs - this.lastSoldierBarkMs < cooldownMs) return;
    if (this.isVoicePlaying()) return;

    this.lastSoldierBarkMs = nowMs;
    const pool = SOLDIER_BARK_CLIPS[event];
    const idx = this.barkCursor[event] % pool.length;
    this.barkCursor[event] = idx + 1;
    const clipId = pool[idx];

    const barkGain = Math.max(0.42, Math.min(1.1, event === 'warden_taunt' ? 0.96 : 0.78));
    void this.playVoiceClip(clipId, {
      interrupt: false,
      sourcePos,
      volumeScale: barkGain,
      skipChirp: emittedChirp
    });
  }

  /**
   * Plays a short punchy mid-fight callout for the active survivor (`{survivorId}_{killstreak|boss|lowhp|breach}`).
   * Enforces a 10s per-channel cooldown and NEVER interrupts higher-priority story/cutscene voice lines.
   */
  public playSurvivorCallout(survivorId: string, kind: SurvivorCalloutKind): void {
    if (!this.voiceEnabled || this.muted || this.paused || this.masterVolume <= 0.01) return;
    if (this.isVoicePlaying()) return;

    const nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const lastMs = this.survivorCalloutLastMs[kind];
    if (nowMs - lastMs < 10000) return;

    const normalized = survivorId.trim().toLowerCase();
    const clipId = resolveVoiceClipId(`${normalized}_${kind}`);
    if (!clipId) return;

    this.survivorCalloutLastMs[kind] = nowMs;
    void this.playVoiceClip(clipId, {
      interrupt: false,
      volumeScale: 0.96
    });
  }

  /**
   * Cleanly stops ambient audio loops, adaptive music, active Edge TTS & speech voices, releases caches,
   * disconnects nodes, and closes the Web Audio context.
   */
  public dispose(): void {
    this.stopVoice();
    this.voiceBuffers.clear();
    this.voicePending.clear();
    this.radioDriveCurve = null;

    try {
      this.ambientSource?.stop();
    } catch {
      // Already stopped
    }
    this.ambientSource?.disconnect();
    this.ambientFilter?.disconnect();
    this.ambientGain?.disconnect();
    this.musicBusGain?.disconnect();
    this.masterGain?.disconnect();
    this.streamDest?.disconnect();

    this.ambientSource = null;
    this.ambientFilter = null;
    this.ambientGain = null;
    this.musicBusGain = null;
    this.masterGain = null;
    this.streamDest = null;
    this.noiseBuffer = null;
    this.windBuffer = null;

    this.musicTargetIntensity = 0;
    this.musicIntensity = 0;
    this.musicStepAccum = 0;
    this.musicStepIndex = 0;
    this.musicDuckSmoothed = 1.0;
    this.musicLastAppliedGain = -1;
    this.survivorCalloutLastMs.killstreak = -20000;
    this.survivorCalloutLastMs.boss = -20000;
    this.survivorCalloutLastMs.lowhp = -20000;
    this.survivorCalloutLastMs.breach = -20000;

    if (this.ctx) {
      void this.ctx.close().catch(() => {});
      this.ctx = null;
    }

    this.unlocked = false;
    this.paused = false;
    this.eventLog = [];
  }
}
