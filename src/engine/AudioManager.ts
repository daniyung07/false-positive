import type { WeaponId } from '../config/weapons';

/**
 * Procedural Tactical Web Audio Engine.
 * Unlocked via the single minimalist start screen tap/click (AudioContext.resume())
 * to honor Chromium/Safari autoplay rules when playing on Gamepad.
 * Also supports attaching a MediaStreamAudioDestinationNode for live gameplay capture.
 */
export interface AudioLogEvent {
  t: number;
  kind: 'fire' | 'hit' | 'reload' | 'scanner' | 'flare' | 'explosion' | 'roar' | 'pickup' | 'chopper';
  weaponId?: WeaponId;
  volume?: number;
  flag?: boolean;
}

export class AudioManager {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private noiseBuffer: AudioBuffer | null = null;
  private unlocked = false;
  private muted = false;
  private streamDest: MediaStreamAudioDestinationNode | null = null;
  public simClockSec = 0;
  public recordEvents = false;
  public combatAudioEnabled = false;
  public eventLog: AudioLogEvent[] = [];

  private logEvent(ev: Omit<AudioLogEvent, 't'>): void {
    if (this.recordEvents && this.combatAudioEnabled) {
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
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return;
      this.ctx = new AudioCtx();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 0.42;
      this.masterGain.connect(this.ctx.destination);
      this.createNoiseBuffer();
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
      this.masterGain.gain.setTargetAtTime(mute ? 0 : 0.42, this.ctx.currentTime, 0.03);
    }
  }

  private createNoiseBuffer(): void {
    if (!this.ctx) return;
    const sampleRate = this.ctx.sampleRate;
    const len = sampleRate * 1.5;
    const buf = this.ctx.createBuffer(1, len, sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < len; i++) {
      data[i] = Math.random() * 2 - 1;
    }
    this.noiseBuffer = buf;
  }

  private startAmbientWind(): void {
    if (!this.ctx || !this.masterGain || !this.noiseBuffer) return;
    const src = this.ctx.createBufferSource();
    src.buffer = this.noiseBuffer;
    src.loop = true;
    const filter = this.ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.value = 180;
    filter.Q.value = 1.4;
    const g = this.ctx.createGain();
    g.gain.value = 0.06;
    src.connect(filter);
    filter.connect(g);
    g.connect(this.masterGain);
    src.start();
  }

  public playWeaponFire(weaponId: WeaponId, volumeScale = 1.0): void {
    if (!this.combatAudioEnabled) return;
    this.logEvent({ kind: 'fire', weaponId, volume: volumeScale });
    if (!this.ctx || !this.masterGain || !this.noiseBuffer || this.muted) return;
    const now = this.ctx.currentTime;

    if (weaponId === 'compound_bow') {
      const osc = this.ctx.createOscillator();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(240, now);
      osc.frequency.exponentialRampToValueAtTime(75, now + 0.14);
      const g = this.ctx.createGain();
      g.gain.setValueAtTime(0.26 * volumeScale, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.16);
      osc.connect(g);
      g.connect(this.masterGain);
      osc.start(now);
      osc.stop(now + 0.17);
      return;
    }

    const noise = this.ctx.createBufferSource();
    noise.buffer = this.noiseBuffer;

    const filter = this.ctx.createBiquadFilter();
    const gain = this.ctx.createGain();

    if (weaponId === 'benelli_m4') {
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(1150, now);
      filter.frequency.exponentialRampToValueAtTime(140, now + 0.30);
      gain.gain.setValueAtTime(0.80 * volumeScale, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.34);
    } else if (weaponId === 'glock17_sup') {
      filter.type = 'bandpass';
      filter.frequency.setValueAtTime(1450, now);
      filter.Q.value = 1.6;
      gain.gain.setValueAtTime(0.26 * volumeScale, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.09);
    } else if (weaponId === 'mp5a3') {
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(1550, now);
      filter.frequency.exponentialRampToValueAtTime(220, now + 0.13);
      gain.gain.setValueAtTime(0.42 * volumeScale, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.14);
    } else {
      // M4A1 SOPMOD deep tactical 5.56mm rifle blast (lowpass boom + crisp snap, zero tinny snare!)
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(1850, now);
      filter.frequency.exponentialRampToValueAtTime(190, now + 0.21);
      gain.gain.setValueAtTime(0.62 * volumeScale, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.23);
    }

    noise.connect(filter);
    filter.connect(gain);
    gain.connect(this.masterGain);
    noise.start(now);
    noise.stop(now + 0.36);

    // Deep chest thump sub-punch
    const punch = this.ctx.createOscillator();
    punch.type = 'sine';
    punch.frequency.setValueAtTime(weaponId === 'benelli_m4' ? 98 : 130, now);
    punch.frequency.exponentialRampToValueAtTime(30, now + 0.13);
    const pg = this.ctx.createGain();
    pg.gain.setValueAtTime((weaponId === 'glock17_sup' ? 0.14 : 0.52) * volumeScale, now);
    pg.gain.exponentialRampToValueAtTime(0.001, now + 0.14);
    punch.connect(pg);
    pg.connect(this.masterGain);
    punch.start(now);
    punch.stop(now + 0.15);
  }

  public playHitMarker(headshot: boolean): void {
    this.logEvent({ kind: 'hit', flag: headshot });
    if (!this.ctx || !this.masterGain || this.muted) return;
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

  public playReload(): void {
    this.logEvent({ kind: 'reload' });
    if (!this.ctx || !this.masterGain || this.muted) return;
    const now = this.ctx.currentTime;
    for (const [offset, freq] of [[0, 420], [0.22, 680], [0.52, 540]]) {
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

  public playBioScannerAlert(): void {
    this.logEvent({ kind: 'scanner' });
    if (!this.ctx || !this.masterGain || this.muted) return;
    const now = this.ctx.currentTime;
    for (let i = 0; i < 2; i++) {
      const osc = this.ctx.createOscillator();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(i === 0 ? 880 : 620, now + i * 0.14);
      const g = this.ctx.createGain();
      g.gain.setValueAtTime(0.14, now + i * 0.14);
      g.gain.exponentialRampToValueAtTime(0.001, now + i * 0.14 + 0.11);
      osc.connect(g);
      g.connect(this.masterGain);
      osc.start(now + i * 0.14);
      osc.stop(now + i * 0.14 + 0.12);
    }
  }

  public playFlareToss(): void {
    this.logEvent({ kind: 'flare' });
    if (!this.ctx || !this.masterGain || !this.noiseBuffer || this.muted) return;
    const now = this.ctx.currentTime;
    const n = this.ctx.createBufferSource();
    n.buffer = this.noiseBuffer;
    const f = this.ctx.createBiquadFilter();
    f.type = 'highpass';
    f.frequency.value = 2600;
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.22, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.55);
    n.connect(f);
    f.connect(g);
    g.connect(this.masterGain);
    n.start(now);
    n.stop(now + 0.56);
  }

  public playExplosion(): void {
    this.logEvent({ kind: 'explosion' });
    if (!this.ctx || !this.masterGain || !this.noiseBuffer || this.muted) return;
    const now = this.ctx.currentTime;
    const n = this.ctx.createBufferSource();
    n.buffer = this.noiseBuffer;
    const f = this.ctx.createBiquadFilter();
    f.type = 'lowpass';
    f.frequency.setValueAtTime(520, now);
    f.frequency.exponentialRampToValueAtTime(60, now + 0.75);
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.85, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.8);
    n.connect(f);
    f.connect(g);
    g.connect(this.masterGain);
    n.start(now);
    n.stop(now + 0.82);
  }

  public playInfectedRoar(heavy = false): void {
    this.logEvent({ kind: 'roar', flag: heavy });
    if (!this.ctx || !this.masterGain || this.muted) return;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(heavy ? 125 : 310, now);
    osc.frequency.exponentialRampToValueAtTime(heavy ? 52 : 130, now + (heavy ? 0.55 : 0.28));
    const f = this.ctx.createBiquadFilter();
    f.type = 'bandpass';
    f.frequency.value = heavy ? 220 : 620;
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(heavy ? 0.34 : 0.18, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + (heavy ? 0.6 : 0.32));
    osc.connect(f);
    f.connect(g);
    g.connect(this.masterGain);
    osc.start(now);
    osc.stop(now + (heavy ? 0.62 : 0.34));
  }

  public playPickup(): void {
    this.logEvent({ kind: 'pickup' });
    if (!this.ctx || !this.masterGain || this.muted) return;
    const now = this.ctx.currentTime;
    for (const [t, freq] of [[0, 520], [0.08, 780]]) {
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

  public playChopperPulse(): void {
    this.logEvent({ kind: 'chopper' });
    if (!this.ctx || !this.masterGain || !this.noiseBuffer || this.muted) return;
    const now = this.ctx.currentTime;
    const n = this.ctx.createBufferSource();
    n.buffer = this.noiseBuffer;
    const f = this.ctx.createBiquadFilter();
    f.type = 'lowpass';
    f.frequency.value = 92;
    f.Q.value = 1.1;
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.001, now);
    g.gain.linearRampToValueAtTime(0.11, now + 0.045);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.14);
    n.connect(f);
    f.connect(g);
    g.connect(this.masterGain);
    n.start(now);
    n.stop(now + 0.15);
  }
}
