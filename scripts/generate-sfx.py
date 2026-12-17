#!/usr/bin/env python3
"""
FALSE POSITIVE — Studio Weapon SFX Synthesizer
Generates physical-acoustic 44.1 kHz mono 128 kbps MP3s for new v2.0 weapons:
  - public/assets/audio/sfx/fire_barbed_crowbar.mp3
  - public/assets/audio/sfx/fire_tactical_pistol.mp3
"""
import math
import os
import random
import struct
import subprocess
import tempfile
import wave
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SFX_DIR = REPO_ROOT / "public" / "assets" / "audio" / "sfx"
SR = 44100


def write_wav(path: str, samples: list[float]) -> None:
    peak = max((abs(s) for s in samples), default=1.0)
    scale = 0.92 / max(1e-6, peak)
    pcm = bytearray()
    for s in samples:
        v = max(-1.0, min(1.0, s * scale))
        pcm.extend(struct.pack("<h", int(v * 32767)))
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(bytes(pcm))


def master_to_mp3(wav_path: str, mp3_path: Path, af: str) -> None:
    tmp_mp3 = str(mp3_path) + ".tmp.mp3"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "quiet",
            "-i", wav_path,
            "-af", af,
            "-c:a", "libmp3lame", "-b:a", "128k", "-ar", str(SR), "-ac", "1",
            tmp_mp3,
        ],
        check=True,
    )
    os.replace(tmp_mp3, mp3_path)


def synth_barbed_crowbar(out_mp3: Path) -> None:
    """Heavy tempered steel crowbar swing whoosh + barbed scrape + iron ring transient (~0.38s)."""
    dur = 0.38
    n = int(SR * dur)
    rng = random.Random(2049)
    samples = [0.0] * n

    # One-pole filter states for aerodynamic swoosh + metallic grit
    lp_whoosh = 0.0
    hp_grit = 0.0
    prev_noise = 0.0

    for i in range(n):
        t = i / SR
        white = rng.uniform(-1.0, 1.0)

        # 1. Aerodynamic heavy iron bar swoosh peaking around t = 0.085s
        whoosh_env = math.exp(-((t - 0.082) / 0.052) ** 2) * (1.0 - math.exp(-t / 0.015))
        lp_alpha = 0.08 + 0.18 * math.sin(min(1.0, t / 0.16) * math.pi)
        lp_whoosh += lp_alpha * (white - lp_whoosh)
        whoosh = lp_whoosh * whoosh_env * 0.95

        # 2. Barbed wire rip / scrape high-frequency transient (t = 0.05..0.18s)
        hp_grit = 0.72 * (hp_grit + white - prev_noise)
        prev_noise = white
        barb_env = math.exp(-((t - 0.105) / 0.036) ** 2)
        barb_scrape = hp_grit * barb_env * (0.48 + 0.35 * math.sin(2.0 * math.pi * 165.0 * t))

        # 3. Forged hex-steel ring / wrist snap accent at apex t = 0.092s
        ring_t = max(0.0, t - 0.090)
        ring_env = math.exp(-ring_t / 0.068) if t >= 0.090 else 0.0
        ring = ring_env * (
            0.34 * math.sin(2.0 * math.pi * 645.0 * ring_t)
            + 0.24 * math.sin(2.0 * math.pi * 1410.0 * ring_t)
            + 0.14 * math.sin(2.0 * math.pi * 2740.0 * ring_t)
        )

        # 4. Low air-displacement thud
        thud_env = math.exp(-((t - 0.088) / 0.034) ** 2)
        thud = thud_env * 0.42 * math.sin(2.0 * math.pi * (128.0 - 48.0 * min(1.0, t / 0.18)) * t)

        # Smooth 6ms tail fade
        fade = 1.0
        if t > dur - 0.02:
            fade = max(0.0, (dur - t) / 0.02)
        samples[i] = (whoosh + barb_scrape + ring + thud) * fade

    af = (
        "highpass=f=65,"
        "equalizer=f=320:t=q:w=1.2:g=3.5,"
        "equalizer=f=2400:t=q:w=1.4:g=2.8,"
        "acompressor=threshold=-16dB:ratio=3.0:attack=3:release=50:makeup=3.0,"
        "loudnorm=I=-14:TP=-1.2:LRA=9"
    )
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = os.path.join(tmp, "crowbar.wav")
        write_wav(wav_path, samples)
        master_to_mp3(wav_path, out_mp3, af)


def synth_tactical_pistol(out_mp3: Path) -> None:
    """Crisp 9x19mm compensated/match tactical pistol snap + steel slide clack + urban tail (~0.35s)."""
    dur = 0.35
    n = int(SR * dur)
    rng = random.Random(9019)
    samples = [0.0] * n

    lp_body = 0.0
    hp_crack = 0.0
    prev_n = 0.0
    lp_tail = 0.0

    for i in range(n):
        t = i / SR
        white = rng.uniform(-1.0, 1.0)

        # 1. Supersonic / match muzzle crack (0..22ms sharp transient)
        hp_crack = 0.78 * (hp_crack + white - prev_n)
        prev_n = white
        crack_env = math.exp(-t / 0.0085)
        crack = hp_crack * crack_env * 1.45

        # 2. Sub-punch chamber impulse (185 Hz -> 52 Hz over 55ms)
        freq = 52.0 + 138.0 * math.exp(-t / 0.016)
        punch_env = math.exp(-t / 0.032)
        punch = math.sin(2.0 * math.pi * freq * t) * punch_env * 0.92

        # 3. Blast body noise (lowpass sweep)
        lp_body += 0.22 * (white - lp_body)
        body_env = math.exp(-t / 0.044)
        body = lp_body * body_env * 0.95

        # 4. Crisp steel slide cycle clack at t = 18ms
        slide_t = t - 0.018
        slide = 0.0
        if slide_t >= 0.0:
            s_env = math.exp(-slide_t / 0.014)
            slide = s_env * (
                0.32 * math.sin(2.0 * math.pi * 1920.0 * slide_t)
                + 0.22 * math.sin(2.0 * math.pi * 3150.0 * slide_t)
                + 0.18 * white
            )

        # 5. Tight urban reflection tail (t = 0.03..0.34s)
        lp_tail += 0.09 * (white - lp_tail)
        tail_env = math.exp(-max(0.0, t - 0.025) / 0.088) * (1.0 - math.exp(-t / 0.015))
        tail = lp_tail * tail_env * 0.28

        fade = 1.0 if t < dur - 0.025 else max(0.0, (dur - t) / 0.025)
        samples[i] = (crack + punch + body + slide + tail) * fade

    af = (
        "highpass=f=55,"
        "equalizer=f=160:t=q:w=1.2:g=3.2,"
        "equalizer=f=2400:t=q:w=1.4:g=3.5,"
        "asoftclip=type=tanh:threshold=0.84,"
        "loudnorm=I=-13.5:TP=-1.0:LRA=9"
    )
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = os.path.join(tmp, "pistol.wav")
        write_wav(wav_path, samples)
        master_to_mp3(wav_path, out_mp3, af)


def main() -> None:
    SFX_DIR.mkdir(parents=True, exist_ok=True)
    crowbar_out = SFX_DIR / "fire_barbed_crowbar.mp3"
    pistol_out = SFX_DIR / "fire_tactical_pistol.mp3"
    synth_barbed_crowbar(crowbar_out)
    synth_tactical_pistol(pistol_out)
    print(f"Generated {crowbar_out} ({crowbar_out.stat().st_size} bytes)")
    print(f"Generated {pistol_out} ({pistol_out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
