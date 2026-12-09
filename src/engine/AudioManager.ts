import type * as THREE from 'three';
import type { WeaponId } from '../config/weapons';

export type AudioWeaponId = WeaponId | 'remington_700';
export type FootstepSurface = 'asphalt' | 'metal' | 'tile' | 'gravel';
export type RadioChirpStyle = 'comms' | 'aegis' | 'overwatch';
export type VoiceRole = 'player_male' | 'player_female' | 'aegis' | 'overwatch' | 'soldier';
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

/**
 * Procedural Spatial 3D Tactical Web Audio Engine + Spoken Story Voice-Over & Soldier Comms.
 * - Unlocked via single start screen tap/click (`AudioContext.resume()`)
 * - Zero-allocation stereo panning (`StereoPannerNode`, clamped `[-0.85, 0.85]`) & inverse-distance attenuation (`1 / (1 + dist/refDist)`)
 * - 6 distinct multi-layered acoustic weapon signatures, horror formant zombie vocals, & Purge Corps combat barks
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
    | 'boss_alert'
    | 'radio'
    | 'voice'
    | 'soldier_bark';
  weaponId?: AudioWeaponId;
  volume?: number;
  flag?: boolean;
}

const BASE_MASTER_GAIN = 0.42;
const AMBIENT_WIND_GAIN = 0.06;
const MAX_EVENT_LOG = 200;

const SOLDIER_BARK_LINES: Record<SoldierBarkEvent, readonly string[]> = {
  spot_player: [
    'Target sighted! Positive carrier!',
    'Hostile immune! Open fire!',
    'Bio-scan positive! Terminate on sight!',
    'Contact! Carrier in the open!'
  ],
  spot_infected: [
    'Infected on our flank!',
    'Swarm closing in! Light them up!',
    'Infected contact! Hold formation!',
    'Hostiles inbound! Suppress!'
  ],
  flank: [
    'Moving to cover!',
    'Bounding up — cover me!',
    'Flanking target! Keep them pinned!',
    'Sweeping last known position!'
  ],
  reload: [
    'Reloading! Cover me!',
    'Changing mag!',
    'Dry — reloading!'
  ],
  man_down: [
    'Trooper down!',
    'Man down! Return fire!',
    'Squad member down! Push forward!'
  ],
  warden_taunt: [
    'Directive Nine — terminate!',
    'No witnesses leave this sector!',
    'Containment is absolute!',
    'Purge squad — converge on target!'
  ]
};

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

  // Spoken voice-over & Purge Corps comms state
  private voiceEnabled = true;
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
    this.bindSpeechVoices();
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
   * Cleanly ducks the ambient wind loop and cancels active speech when paused, restoring smoothly on resume.
   */
  public setPaused(paused: boolean): void {
    if (this.paused === paused) return;
    this.paused = paused;
    if (paused) {
      this.stopVoice();
    }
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

  /**
   * 6 unmistakable multi-layered procedural acoustic weapon signatures:
   * - `m4a1`: 5.56mm supersonic crack (2.6 kHz) + mid-punch (210->58 Hz) + AR buffer spring ring (950 Hz) + urban echo tail
   * - `benelli_m4`: 12-gauge chest-thumping boom (115->28 Hz) + wide 350-1200 Hz cannon wall + bolt/shell clank (+0.09s)
   * - `mp5a3`: Fast tight 9mm roller-delayed staccato bark (780 Hz) + dry bolt slap (2.1 kHz) + ultra-short 0.065s decay
   * - `glock17_sup`: Silenced tactical "PFFFT-CLACK!" (3.4 kHz baffle hiss + 1.8 kHz slide snap, minimal sub boom)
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

    if (weaponId === 'mp5a3') {
      // HK MP5A3 9mm ROLLER-DELAYED SMG — fast, tight, punchy dry staccato!
      // 1. Tight 780 Hz 9mm muzzle bark with ultra-short 0.065s decay
      const bark = ctx.createBufferSource();
      bark.buffer = this.noiseBuffer;
      const bf = ctx.createBiquadFilter();
      bf.type = 'bandpass';
      bf.frequency.setValueAtTime(820 * jitter, now);
      bf.frequency.exponentialRampToValueAtTime(340, now + 0.065);
      bf.Q.value = 1.35;
      const bg = ctx.createGain();
      bg.gain.setValueAtTime(Math.max(0.002, 0.56 * vol), now);
      bg.gain.exponentialRampToValueAtTime(0.001, now + 0.068);
      bark.connect(bf);
      bf.connect(bg);
      bg.connect(dest);
      bark.start(now, noiseOff, 0.08);

      // 2. Sharp dry roller-delayed bolt slap (2.1 kHz crisp transient)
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

      // 3. Compact punchy 9mm impulse (185->68 Hz, tight 0.06s)
      const punch = ctx.createOscillator();
      punch.type = 'triangle';
      punch.frequency.setValueAtTime(185 * jitter, now);
      punch.frequency.exponentialRampToValueAtTime(68, now + 0.056);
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

    if (role === 'player_female') {
      return findMatch(femaleHints) ?? pool[0] ?? null;
    }
    if (role === 'player_male' || role === 'soldier') {
      return findMatch(maleHints) ?? pool[0] ?? null;
    }
    if (role === 'aegis') {
      // Cold clinical intercom prefers neutral/UK/US system voice
      const clinical = pool.find((v) => /en[-_]gb|google us|samantha|alex|daniel/i.test(`${v.lang} ${v.name}`));
      return clinical ?? pool[0] ?? null;
    }
    // 'overwatch' (Dr. Voss / EVAC Pilot radio dispatch)
    return findMatch(femaleHints) ?? pool[0] ?? null;
  }

  /**
   * Cancels any currently spoken or pending Web Speech synthesis line cleanly.
   */
  public stopVoice(): void {
    if (this.pendingVoiceTimer !== null) {
      window.clearTimeout(this.pendingVoiceTimer);
      this.pendingVoiceTimer = null;
    }
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      try {
        window.speechSynthesis.cancel();
      } catch {
        // Safe no-op
      }
    }
  }

  /**
   * Speaks a story cutscene line, internal monologue, radio dispatch, or Purge Corps callout via Web Speech API.
   * - Automatically plays a tactical radio squelch chirp right before external radio/PA lines (`'aegis'`, `'overwatch'`, `'soldier'`).
   * - NEVER plays a radio chirp before the player's own internal monologue (`'player_male'`, `'player_female'`).
   * - Gracefully no-ops in headless/muted/unsupported environments and respects `masterVolume` & `voiceEnabled`.
   */
  public speakVoiceLine(
    text: string,
    voiceRole: VoiceRole,
    interrupt = true
  ): void {
    this.speakVoiceLineInternal(text, voiceRole, interrupt, 1.0, true);
  }

  private speakVoiceLineInternal(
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

    if (typeof window === 'undefined' || !('speechSynthesis' in window) || typeof SpeechSynthesisUtterance === 'undefined') {
      return;
    }

    const synth = window.speechSynthesis;
    if (!interrupt) {
      try {
        if (synth.speaking || synth.pending) return;
      } catch {
        return;
      }
    } else {
      this.stopVoice();
    }

    const isExternalRadio = voiceRole === 'aegis' || voiceRole === 'overwatch' || voiceRole === 'soldier';
    if (emitRadioChirp && isExternalRadio) {
      const chirpStyle: RadioChirpStyle =
        voiceRole === 'aegis' ? 'aegis' : voiceRole === 'overwatch' ? 'overwatch' : 'comms';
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

        if (voiceRole === 'player_male') {
          utter.pitch = 0.86;
          utter.rate = 0.98;
        } else if (voiceRole === 'player_female') {
          utter.pitch = 1.08;
          utter.rate = 1.02;
        } else if (voiceRole === 'aegis') {
          utter.pitch = 0.78;
          utter.rate = 1.12;
        } else if (voiceRole === 'overwatch') {
          utter.pitch = 1.02;
          utter.rate = 1.08;
        } else {
          // 'soldier' — crisp clipped military combat callout
          utter.pitch = 0.82;
          utter.rate = 1.16;
        }

        const roleBaseVol = voiceRole === 'soldier' ? 0.64 : 0.92;
        utter.volume = Math.max(0.05, Math.min(1.0, this.masterVolume * roleBaseVol * gainScale));
        synth.speak(utter);
      } catch {
        // Gracefully ignore browser speech restrictions
      }
    };

    if (emitRadioChirp && (voiceRole === 'aegis' || voiceRole === 'overwatch')) {
      this.pendingVoiceTimer = window.setTimeout(dispatchSpeak, 85);
    } else {
      dispatchSpeak();
    }
  }

  /**
   * Spatial 3D Purge Corps tactical radio-squelch burst + throttled crisp military combat callouts.
   * Global 3.5s speech cooldown (2.2s for Commander Vance boss taunts) keeps firefights intense like Halo without voice chaos!
   */
  public playSoldierBark(event: SoldierBarkEvent, sourcePos?: THREE.Vector3): void {
    if (!this.combatAudioEnabled) return;
    this.logEvent({ kind: 'soldier_bark' });
    if (!this.canPlayWorldAudio()) return;
    if (!this.computeSpatial(sourcePos, 24)) return;
    const spatialGain = this._spatialGain;
    if (spatialGain < 0.08) return;

    const nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now();

    // Spatialized Purge Corps walkie-talkie squelch crackle (throttled to avoid radio spam)
    if (nowMs - this.lastSoldierChirpMs >= 900) {
      this.lastSoldierChirpMs = nowMs;
      this.playRadioChirp(event === 'warden_taunt' ? 'overwatch' : 'comms', sourcePos);
    }

    // Global speech cooldown (3.5s standard / 2.2s Warden boss taunt) + never interrupt active story voice-over!
    const cooldownMs = event === 'warden_taunt' ? 2200 : 3500;
    if (nowMs - this.lastSoldierBarkMs < cooldownMs) return;

    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      try {
        if (window.speechSynthesis.speaking || window.speechSynthesis.pending) return;
      } catch {
        return;
      }
    }

    this.lastSoldierBarkMs = nowMs;
    const pool = SOLDIER_BARK_LINES[event];
    const idx = this.barkCursor[event] % pool.length;
    this.barkCursor[event] = idx + 1;
    const line = pool[idx];
    const barkGain = Math.max(0.32, Math.min(1.0, spatialGain * 1.15));
    this.speakVoiceLineInternal(line, 'soldier', false, barkGain, false);
  }

  /**
   * Cleanly stops ambient audio loops, cancels active speech, disconnects nodes, and closes the Web Audio context.
   */
  public dispose(): void {
    this.stopVoice();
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
