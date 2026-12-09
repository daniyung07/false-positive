import type * as THREE from 'three';
import type { WeaponId } from '../config/weapons';

export type AudioWeaponId = WeaponId | 'remington_700';
export type FootstepSurface = 'asphalt' | 'metal' | 'tile' | 'gravel';
export type ZombieVocalKind = 'roar' | 'heavy' | 'spitter' | 'sprinter';

/**
 * Procedural Spatial 3D Tactical Web Audio Engine.
 * - Unlocked via single start screen tap/click (`AudioContext.resume()`)
 * - Zero-allocation stereo panning (`StereoPannerNode`, clamped `[-0.85, 0.85]`) & inverse-distance attenuation (`1 / (1 + dist/14)`)
 * - Seamless cosine-crossfaded ambient wind loop with clean pause ducking
 * - Ring-buffered `eventLog` (capped at 200 entries) & `MediaStreamAudioDestinationNode` capture hook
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
    | 'boss_alert';
  weaponId?: AudioWeaponId;
  volume?: number;
  flag?: boolean;
}

const BASE_MASTER_GAIN = 0.42;
const AMBIENT_WIND_GAIN = 0.06;
const MAX_EVENT_LOG = 200;

export class AudioManager {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private noiseBuffer: AudioBuffer | null = null;
  private windBuffer: AudioBuffer | null = null;
  private ambientSource: AudioBufferSourceNode | null = null;
  private ambientFilter: BiquadFilterNode | null = null;
  private ambientGain: GainNode | null = null;
  private streamDest: MediaStreamAudioDestinationNode | null = null;

  private unlocked = false;
  private muted = false;
  private paused = false;
  private masterVolume = 1.0;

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
    if (this.recordEvents && this.combatAudioEnabled) {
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
      this.createNoiseBuffers();
      this.startAmbientWind();
    }
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }
    this.unlocked = true;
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

  public isUnlocked(): boolean {
    return this.unlocked;
  }

  public setMuted(mute: boolean): void {
    this.muted = mute;
    if (this.masterGain && this.ctx) {
      const target = mute ? 0 : BASE_MASTER_GAIN * this.masterVolume;
      this.masterGain.gain.setTargetAtTime(target, this.ctx.currentTime, 0.03);
    }
  }

  public setMasterVolume(vol: number): void {
    this.masterVolume = Math.max(0, Math.min(1, Number.isFinite(vol) ? vol : 1));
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

  /**
   * Cleanly ducks the ambient wind loop when paused and restores it on resume without clicks.
   */
  public setPaused(paused: boolean): void {
    if (this.paused === paused) return;
    this.paused = paused;
    if (this.ctx && this.ambientGain) {
      const now = this.ctx.currentTime;
      this.ambientGain.gain.cancelScheduledValues(now);
      this.ambientGain.gain.setTargetAtTime(paused ? 0 : AMBIENT_WIND_GAIN, now, 0.06);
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

  public playWeaponFire(
    weaponId: AudioWeaponId,
    volumeScale = 1.0,
    sourcePos?: THREE.Vector3
  ): void {
    if (!this.combatAudioEnabled) return;
    this.logEvent({ kind: 'fire', weaponId, volume: volumeScale });
    if (!this.canPlayWorldAudio() || !this.ctx || !this.noiseBuffer) return;
    if (!this.computeSpatial(sourcePos, 14)) return;

    const vol = Math.max(0.002, volumeScale * this._spatialGain);
    const dest = this.getOutputDestination();
    if (!dest) return;
    const now = this.ctx.currentTime;

    if (weaponId === 'compound_bow') {
      const osc = this.ctx.createOscillator();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(240, now);
      osc.frequency.exponentialRampToValueAtTime(75, now + 0.14);
      const g = this.ctx.createGain();
      g.gain.setValueAtTime(Math.max(0.002, 0.26 * vol), now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.16);
      osc.connect(g);
      g.connect(dest);
      osc.start(now);
      osc.stop(now + 0.17);
      return;
    }

    const noise = this.ctx.createBufferSource();
    noise.buffer = this.noiseBuffer;

    const filter = this.ctx.createBiquadFilter();
    const gain = this.ctx.createGain();
    let stopDur = 0.36;

    if (weaponId === 'benelli_m4') {
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(1150, now);
      filter.frequency.exponentialRampToValueAtTime(140, now + 0.30);
      gain.gain.setValueAtTime(Math.max(0.002, 0.80 * vol), now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.34);
    } else if (weaponId === 'remington_700') {
      // Heavy .308 bolt-action sniper crack + long echoing boom
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(2400, now);
      filter.frequency.exponentialRampToValueAtTime(160, now + 0.42);
      gain.gain.setValueAtTime(Math.max(0.002, 0.88 * vol), now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.46);
      stopDur = 0.48;
    } else if (weaponId === 'glock17_sup') {
      filter.type = 'bandpass';
      filter.frequency.setValueAtTime(1450, now);
      filter.Q.value = 1.6;
      gain.gain.setValueAtTime(Math.max(0.002, 0.26 * vol), now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.09);
      stopDur = 0.12;
    } else if (weaponId === 'mp5a3') {
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(1550, now);
      filter.frequency.exponentialRampToValueAtTime(220, now + 0.13);
      gain.gain.setValueAtTime(Math.max(0.002, 0.42 * vol), now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.14);
      stopDur = 0.16;
    } else {
      // M4A1 SOPMOD deep tactical 5.56mm rifle blast
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(1850, now);
      filter.frequency.exponentialRampToValueAtTime(190, now + 0.21);
      gain.gain.setValueAtTime(Math.max(0.002, 0.62 * vol), now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.23);
    }

    noise.connect(filter);
    filter.connect(gain);
    gain.connect(dest);
    noise.start(now);
    noise.stop(now + stopDur);

    // Deep chest thump sub-punch
    const punch = this.ctx.createOscillator();
    punch.type = 'sine';
    punch.frequency.setValueAtTime(
      weaponId === 'benelli_m4' ? 98 : weaponId === 'remington_700' ? 115 : 130,
      now
    );
    punch.frequency.exponentialRampToValueAtTime(30, now + 0.13);
    const pg = this.ctx.createGain();
    const punchAmp = weaponId === 'glock17_sup' ? 0.14 : weaponId === 'remington_700' ? 0.64 : 0.52;
    pg.gain.setValueAtTime(Math.max(0.002, punchAmp * vol), now);
    pg.gain.exponentialRampToValueAtTime(0.001, now + 0.14);
    punch.connect(pg);
    pg.connect(dest);
    punch.start(now);
    punch.stop(now + 0.15);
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
    this.playZombieVocal(heavy ? 'heavy' : 'roar', sourcePos);
  }

  /**
   * Spatialized Infected vocals covering standard growls, Brute/Specimen-0 bellows,
   * Bio-Spitter caustic retches, and Rabid Sprinter high shrieks.
   */
  public playZombieVocal(kind: ZombieVocalKind = 'roar', sourcePos?: THREE.Vector3): void {
    const heavy = kind === 'heavy';
    this.logEvent({ kind: 'roar', flag: heavy });
    if (!this.canPlayWorldAudio() || !this.ctx) return;
    if (!this.computeSpatial(sourcePos, heavy ? 22 : 14)) return;
    const dest = this.getOutputDestination();
    if (!dest) return;
    const vol = this._spatialGain;
    const now = this.ctx.currentTime;

    const osc = this.ctx.createOscillator();
    osc.type = 'sawtooth';
    const f = this.ctx.createBiquadFilter();
    f.type = 'bandpass';
    const g = this.ctx.createGain();

    if (kind === 'heavy') {
      osc.frequency.setValueAtTime(125, now);
      osc.frequency.exponentialRampToValueAtTime(52, now + 0.55);
      f.frequency.value = 220;
      g.gain.setValueAtTime(Math.max(0.002, 0.36 * vol), now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.60);
      osc.connect(f);
      f.connect(g);
      g.connect(dest);
      osc.start(now);
      osc.stop(now + 0.62);
    } else if (kind === 'sprinter') {
      osc.frequency.setValueAtTime(540, now);
      osc.frequency.exponentialRampToValueAtTime(240, now + 0.24);
      f.frequency.value = 1180;
      f.Q.value = 1.6;
      g.gain.setValueAtTime(Math.max(0.002, 0.22 * vol), now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.27);
      osc.connect(f);
      f.connect(g);
      g.connect(dest);
      osc.start(now);
      osc.stop(now + 0.29);
    } else if (kind === 'spitter') {
      osc.frequency.setValueAtTime(240, now);
      osc.frequency.exponentialRampToValueAtTime(420, now + 0.14);
      osc.frequency.exponentialRampToValueAtTime(135, now + 0.30);
      f.frequency.value = 780;
      f.Q.value = 2.2;
      g.gain.setValueAtTime(Math.max(0.002, 0.22 * vol), now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.32);
      osc.connect(f);
      f.connect(g);
      g.connect(dest);
      osc.start(now);
      osc.stop(now + 0.34);
    } else {
      osc.frequency.setValueAtTime(310, now);
      osc.frequency.exponentialRampToValueAtTime(130, now + 0.28);
      f.frequency.value = 620;
      g.gain.setValueAtTime(Math.max(0.002, 0.18 * vol), now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.32);
      osc.connect(f);
      f.connect(g);
      g.connect(dest);
      osc.start(now);
      osc.stop(now + 0.34);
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
   * Cleanly stops ambient audio loops, disconnects nodes, and closes the Web Audio context.
   */
  public dispose(): void {
    try {
      this.ambientSource?.stop();
    } catch {
      // Already stopped
    }
    this.ambientSource?.disconnect();
    this.ambientFilter?.disconnect();
    this.ambientGain?.disconnect();
    this.masterGain?.disconnect();
    this.streamDest?.disconnect();

    this.ambientSource = null;
    this.ambientFilter = null;
    this.ambientGain = null;
    this.masterGain = null;
    this.streamDest = null;
    this.noiseBuffer = null;
    this.windBuffer = null;

    if (this.ctx) {
      void this.ctx.close().catch(() => {});
      this.ctx = null;
    }

    this.unlocked = false;
    this.paused = false;
    this.eventLog = [];
  }
}
