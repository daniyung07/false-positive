#!/usr/bin/env python3
"""
FALSE POSITIVE v1.8.0 — Expressive Multi-Clause Neural Voice Acting Studio
Generates all 83 voice clips (79 canonical VoiceClipIds + 4 dedicated Halo-style cutscene clips)
into public/assets/audio/vo/*.mp3 using:
  - 10 distinct Microsoft Edge Neural TTS actors
  - Directed per-clause prosody arcs (rate, pitch <= 12Hz intra-line spread, volume)
  - Automatic lint guard preventing ALL-CAPS acronym spelling bugs (e.g., "O-W-N")
  - Clean silence trim + 8ms de-click fades + organic dramatic micro-pauses
  - Archetype-tailored ffmpeg vocal mastering (-14 LUFS, 56 kbps, 24 kHz mono MP3)
  - Bounded concurrency (Semaphore(4)) + exponential backoff retries
"""
import argparse
import asyncio
import json
import math
import os
import re
import statistics
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import edge_tts

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "public" / "assets" / "audio" / "vo"

# ---------------------------------------------------------------------------
# Archetype-Tailored ffmpeg Mastering Chains (24 kHz mono, 56 kbps MP3)
# Preserves organic emotional dynamics (LRA=10-11) and cuts cleanly through
# AudioManager.ts live radio bandpass / intercom reverb filters.
# ---------------------------------------------------------------------------
MASTER_CHAINS: dict[str, str] = {
    "hero_grit": (
        "highpass=f=85,"
        "equalizer=f=175:t=q:w=1.2:g=3.0,"
        "equalizer=f=2900:t=q:w=1.3:g=3.2,"
        "equalizer=f=5400:t=q:w=1.5:g=1.5,"
        "acompressor=threshold=-20dB:ratio=3.2:attack=5:release=60:makeup=2.5,"
        "asoftclip=type=tanh:threshold=0.86,"
        "loudnorm=I=-14:TP=-1.5:LRA=11"
    ),
    "radio_urgent": (
        "highpass=f=120,"
        "equalizer=f=220:t=q:w=1.2:g=2.0,"
        "equalizer=f=2400:t=q:w=1.2:g=4.0,"
        "acompressor=threshold=-21dB:ratio=3.8:attack=3:release=50:makeup=3.5,"
        "asoftclip=type=tanh:threshold=0.80,"
        "loudnorm=I=-14:TP=-1.5:LRA=10"
    ),
    "warden_armor": (
        "highpass=f=60,"
        "equalizer=f=110:t=q:w=1.1:g=5.5,"
        "equalizer=f=320:t=q:w=1.4:g=-2.5,"
        "equalizer=f=2200:t=q:w=1.3:g=3.8,"
        "acompressor=threshold=-19dB:ratio=3.5:attack=5:release=65:makeup=3.0,"
        "asoftclip=type=atan:threshold=0.82,"
        "loudnorm=I=-13.5:TP=-1.5:LRA=11"
    ),
    "stealth_cold": (
        "highpass=f=90,"
        "equalizer=f=150:t=q:w=1.2:g=3.0,"
        "equalizer=f=3400:t=q:w=1.4:g=2.5,"
        "acompressor=threshold=-22dB:ratio=2.8:attack=6:release=65:makeup=2.0,"
        "loudnorm=I=-14.5:TP=-1.5:LRA=11"
    ),
    "aegis_clinical": (
        "highpass=f=220,"
        "equalizer=f=1850:t=q:w=1.2:g=3.8,"
        "equalizer=f=3900:t=q:w=1.5:g=2.2,"
        "aecho=0.85:0.7:16:0.15,"
        "acompressor=threshold=-18dB:ratio=3.8:attack=2:release=40:makeup=3.0,"
        "loudnorm=I=-14:TP=-1.5:LRA=7"
    ),
}

# 11-Actor Verified Voice Cast (6 playable survivors + Voss, Pilot, Warden, Aegis, Dual Purge)
ACTORS: dict[str, tuple[str, str]] = {
    "marcus": ("en-US-EricNeural", "hero_grit"),
    "elena": ("en-GB-SoniaNeural", "hero_grit"),
    "leo": ("en-ZA-LukeNeural", "stealth_cold"),
    "talia": ("en-US-AvaMultilingualNeural", "hero_grit"),
    "jax": ("en-NG-AbeoNeural", "warden_armor"),
    "clara": ("en-CA-ClaraNeural", "hero_grit"),
    "voss": ("en-GB-RyanNeural", "radio_urgent"),
    "pilot": ("en-US-BrianMultilingualNeural", "radio_urgent"),
    "warden": ("en-US-ChristopherNeural", "warden_armor"),
    "aegis": ("en-US-AriaNeural", "aegis_clinical"),
    "purge_a": ("en-US-SteffanNeural", "radio_urgent"),
    "purge_b": ("en-IE-ConnorNeural", "radio_urgent"),
}


def b(text: str, rate: str = "+0%", pitch: str = "+0Hz", volume: str = "+0%", pause: float = 0.0) -> dict[str, Any]:
    return {"text": text, "rate": rate, "pitch": pitch, "volume": volume, "pause_after": pause}


# ---------------------------------------------------------------------------
# All 83 Directed Voice Scripts (79 existing VoiceClipIds + 4 new cutscene_*)
# Guardrails enforced at startup:
#   - ZERO short ALL-CAPS English words that Edge-TTS could spell out
#   - Intra-line pitch span <= 12 Hz around actor base
# ---------------------------------------------------------------------------
CLIP_SPECS: dict[str, tuple[str, list[dict[str, Any]]]] = {
    # =========================================================================
    # 0. 4 Dedicated Halo-Style Animated Story Cutscene Clips (NEW in v1.8.0)
    # =========================================================================
    "cutscene_breach_voss": ("voss", [
        b("Hey! Stay low, stay low!", "+22%", "+8Hz", "+16%", 0.10),
        b("You're not infected—it's a false positive!", "+16%", "+4Hz", "+18%", 0.14),
        b("Morgue doors just blew—weapons up, move!", "+24%", "+10Hz", "+26%"),
    ]),
    "cutscene_convoy_voss": ("voss", [
        b("Gate's green—don't look back!", "+22%", "+8Hz", "+20%", 0.10),
        b("Blow that fuel barrel and punch into Sector Seven—go, go!", "+24%", "+10Hz", "+26%"),
    ]),
    "cutscene_foundry_warden": ("warden", [
        b("Still breathing...", "-20%", "-22Hz", "-4%", 0.26),
        b("impressive.", "-16%", "-24Hz", "+0%", 0.28),
        b("Welcome to Sektor-Nine.", "-10%", "-18Hz", "+12%", 0.18),
        b("Purge Squad—burn everything that moves!", "+12%", "-12Hz", "+28%"),
    ]),
    "cutscene_skyhook_pilot": ("pilot", [
        b("The whole pad's blowing—don't stop running!", "+22%", "+6Hz", "+18%", 0.10),
        b("I'm banking low, cargo ramp's open—", "+18%", "+3Hz", "+16%", 0.08),
        b("Jump! Jump now—I got you!", "+22%", "+10Hz", "+28%"),
    ]),
    "cutscene_rescue_clara": ("clara", [
        b("Thanks for cracking Car-Zero-Seven!", "+16%", "+4Hz", "+20%", 0.10),
        b("Vance sealed the cure registry inside Sektor-Nine—", "+14%", "+2Hz", "+18%", 0.10),
        b("I'll meet you at the foundry!", "+18%", "+6Hz", "+24%"),
    ]),

    # =========================================================================
    # 1. 15 Survivor Chapter Intro Monologues (tight 3.0-4.5s punch)
    # =========================================================================
    "marcus_ch1": ("marcus", [
        b("Sealed in Ward Five on a rigged scan...", "-6%", "-8Hz", "-2%", 0.16),
        b("my own platoon wants me buried.", "+0%", "-6Hz", "+8%", 0.14),
        b("Alright, Vance—watch me break out!", "+16%", "+2Hz", "+24%"),
    ]),
    "marcus_ch2": ("marcus", [
        b("Sector Seven... Vance's private kill box.", "-6%", "-8Hz", "+0%", 0.16),
        b("Let the horde crack his perimeter—", "+10%", "-4Hz", "+14%", 0.10),
        b("I'm taking that relay!", "+18%", "+2Hz", "+24%"),
    ]),
    "marcus_ch3": ("marcus", [
        b("Sektor-Nine... where Vance buried the truth.", "-8%", "-9Hz", "+0%", 0.16),
        b("Two jammers left—", "+10%", "-3Hz", "+16%", 0.10),
        b("then I settle this face to face!", "+16%", "+2Hz", "+26%"),
    ]),
    "elena_ch1": ("elena", [
        b("My own brother vented Ward Five to bury me...", "-8%", "-6Hz", "+2%", 0.16),
        b("Big mistake, Vance—", "+12%", "+2Hz", "+18%", 0.10),
        b("Nurse Console first, then I tear your walls down!", "+18%", "+6Hz", "+26%"),
    ]),
    "elena_ch2": ("elena", [
        b("Sector Seven runs on my containment code.", "+2%", "-4Hz", "+6%", 0.14),
        b("I'll fry his relay, grab the drive—", "+14%", "+2Hz", "+16%", 0.10),
        b("and burn straight through his rail lane!", "+18%", "+6Hz", "+24%"),
    ]),
    "elena_ch3": ("elena", [
        b("Those catwalk jammers carry my brother's cipher.", "+0%", "-4Hz", "+8%", 0.16),
        b("No more walls to hide behind—", "+12%", "+2Hz", "+18%", 0.10),
        b("I'm ending this on the pad!", "+18%", "+6Hz", "+26%"),
    ]),
    "leo_ch1": ("leo", [
        b("Flagged Stage-Two and left in the dark...", "-10%", "-10Hz", "-4%", 0.20),
        b("Good.", "-12%", "-12Hz", "+4%", 0.16),
        b("My arrows strike first.", "+6%", "-4Hz", "+16%"),
    ]),
    "leo_ch2": ("leo", [
        b("Snipers on the towers... packs in the depot.", "-8%", "-10Hz", "-2%", 0.18),
        b("Kill the relay, take the drive—", "+6%", "-6Hz", "+10%", 0.12),
        b("vanish like smoke.", "-6%", "-10Hz", "+8%"),
    ]),
    "leo_ch3": ("leo", [
        b("High steel, roaring turbines, nowhere to hide...", "-8%", "-10Hz", "-2%", 0.18),
        b("good thing ghosts own the high ground.", "+6%", "-4Hz", "+14%"),
    ]),
    "talia_ch1": ("talia", [
        b("Wait—no! That reading's immunity, not necrosis!", "+18%", "+10Hz", "+16%", 0.14),
        b("Hack the Nurse Console—", "+14%", "+4Hz", "+16%", 0.10),
        b("I'm not letting this cure die in Ward Five!", "+18%", "+10Hz", "+24%"),
    ]),
    "talia_ch2": ("talia", [
        b("Voss hid the Bio-Drive in Freight Depot—", "+12%", "+4Hz", "+12%", 0.12),
        b("kill their scanner relay and pull that drive intact!", "+20%", "+10Hz", "+24%"),
    ]),
    "talia_ch3": ("talia", [
        b("This foundry built Specimen-Zero...", "+4%", "+2Hz", "+8%", 0.16),
        b("Smash both jammers so Evac-Zero-Nine extracts the cure before dawn!", "+18%", "+10Hz", "+24%"),
    ]),
    "jax_ch1": ("jax", [
        b("Ha! Welded me in with heavy plates and a shotgun?!", "+14%", "+2Hz", "+18%", 0.14),
        b("Bad mistake—", "-8%", "-8Hz", "+18%", 0.12),
        b("I'm blowing that East Gate off its hinges!", "+18%", "+4Hz", "+26%"),
    ]),
    "jax_ch2": ("jax", [
        b("Purge barricades and rabid packs?!", "+14%", "+2Hz", "+16%", 0.12),
        b("Drop a flare right between 'em—", "+8%", "-4Hz", "+18%", 0.10),
        b("and bulldoze that switchyard!", "+18%", "+4Hz", "+26%"),
    ]),
    "jax_ch3": ("jax", [
        b("Fuel drums, steel catwalks, and Vance on the pad...", "+4%", "-4Hz", "+12%", 0.14),
        b("Let's rip those jammers down loud!", "+18%", "+4Hz", "+26%"),
    ]),
    "clara_ch1": ("clara", [
        b("These ward manifests are doctored—our antibodies aren't necrosis!", "+6%", "+2Hz", "+10%", 0.14),
        b("Crack the Nurse Console, grab the truth—", "+14%", "+6Hz", "+18%", 0.10),
        b("and burn straight out of Ward Five!", "+18%", "+8Hz", "+24%"),
    ]),
    "clara_ch2": ("clara", [
        b("Armored railcars, locked towers, and Voss's encrypted drive in the depot...", "+4%", "+0Hz", "+10%", 0.14),
        b("Fry their scanner relay—", "+14%", "+6Hz", "+18%", 0.10),
        b("we're pulling that rail manifest alive!", "+18%", "+8Hz", "+24%"),
    ]),
    "clara_ch3": ("clara", [
        b("Sektor-Nine's cold-vault holds Catalyst Formula Zero-One...", "+2%", "+0Hz", "+10%", 0.14),
        b("Smash both catwalk jammers—", "+14%", "+6Hz", "+18%", 0.10),
        b("and settle Directive Nine with Vance!", "+18%", "+8Hz", "+26%"),
    ]),

    # =========================================================================
    # 2. 6 Survivor Personal Stakes Mid-Mission Monologues
    # =========================================================================
    "marcus_stake": ("marcus", [
        b("My own Aegis squad's got kill orders on my tag.", "-4%", "-8Hz", "+4%", 0.16),
        b("Not dying for Vance's lie—stay sharp!", "+14%", "+0Hz", "+20%"),
    ]),
    "elena_stake": ("elena", [
        b("Vance overrode every containment seal himself...", "-6%", "-6Hz", "+4%", 0.16),
        b("Nobody's coming to save me—watch those Spitter pools!", "+14%", "+4Hz", "+20%"),
    ]),
    "leo_stake": ("leo", [
        b("Solo hunt. Stay off the open rails.", "-8%", "-10Hz", "-2%", 0.18),
        b("Full-draw bow kills won't wake the Sprinters.", "+4%", "-4Hz", "+12%"),
    ]),
    "talia_stake": ("talia", [
        b("Fourteen immune patients executed last night!", "+14%", "+8Hz", "+18%", 0.14),
        b("My antigen surge trips their scanners—keep moving!", "+20%", "+11Hz", "+24%"),
    ]),
    "jax_stake": ("jax", [
        b("Solo breach! Eyes on those Purge perches—", "+12%", "+0Hz", "+16%", 0.12),
        b("toss a flare under their sandbags and watch the fireworks!", "+18%", "+4Hz", "+24%"),
    ]),
    "clara_stake": ("clara", [
        b("Vance incinerated the clinical registry to bury Formula Zero-One.", "-4%", "-2Hz", "+8%", 0.14),
        b("Triage stims primed—crowbar up, keep breathing!", "+16%", "+6Hz", "+22%"),
    ]),

    # =========================================================================
    # 3. 24 Dynamic Survivor Combat Callouts (Punchy 1.2-2.2s L4D/CoD energy)
    # =========================================================================
    "marcus_killstreak": ("marcus", [
        b("Five down!", "+18%", "+2Hz", "+24%", 0.08),
        b("Keep pushing!", "+20%", "+0Hz", "+22%"),
    ]),
    "marcus_boss": ("marcus", [
        b("Vance! Specimen-Zero—", "+14%", "-2Hz", "+22%", 0.09),
        b("come get some!", "+18%", "+2Hz", "+26%"),
    ]),
    "marcus_lowhp": ("marcus", [
        b("Argh—armor's cracked!", "+20%", "+2Hz", "+22%", 0.08),
        b("Stay up!", "+16%", "-4Hz", "+24%"),
    ]),
    "marcus_breach": ("marcus", [
        b("Gate's hot!", "+20%", "+2Hz", "+24%", 0.08),
        b("Punch through—move!", "+22%", "+0Hz", "+26%"),
    ]),

    "elena_killstreak": ("elena", [
        b("Clean sweep!", "+18%", "+6Hz", "+22%", 0.08),
        b("Next!", "+20%", "+2Hz", "+24%"),
    ]),
    "elena_boss": ("elena", [
        b("Vance!", "+16%", "+6Hz", "+24%", 0.10),
        b("You locked the wrong sister in here!", "+18%", "+2Hz", "+26%"),
    ]),
    "elena_lowhp": ("elena", [
        b("Mask seal's slipping—", "+20%", "+6Hz", "+22%", 0.08),
        b("need cover now!", "+22%", "+8Hz", "+26%"),
    ]),
    "elena_breach": ("elena", [
        b("Blast doors open!", "+18%", "+6Hz", "+22%", 0.08),
        b("Push east!", "+20%", "+4Hz", "+24%"),
    ]),

    "leo_killstreak": ("leo", [
        b("Quiet drop.", "-6%", "-10Hz", "+6%", 0.12),
        b("Stay down.", "-2%", "-6Hz", "+12%"),
    ]),
    "leo_boss": ("leo", [
        b("Big target...", "-8%", "-10Hz", "+4%", 0.14),
        b("bigger blind spot.", "+4%", "-4Hz", "+14%"),
    ]),
    "leo_lowhp": ("leo", [
        b("Bleeding hard...", "+4%", "-8Hz", "+10%", 0.12),
        b("back to shadow.", "+0%", "-4Hz", "+12%"),
    ]),
    "leo_breach": ("leo", [
        b("Gate's clear.", "+2%", "-8Hz", "+10%", 0.10),
        b("Slipping through.", "+4%", "-4Hz", "+12%"),
    ]),

    "talia_killstreak": ("talia", [
        b("Hostiles down!", "+18%", "+10Hz", "+20%", 0.08),
        b("Pulse steady!", "+14%", "+6Hz", "+18%"),
    ]),
    "talia_boss": ("talia", [
        b("Apex bio-signature—", "+18%", "+10Hz", "+22%", 0.08),
        b("hit the weak tissue!", "+20%", "+12Hz", "+26%"),
    ]),
    "talia_lowhp": ("talia", [
        b("Antigen spiking—", "+20%", "+10Hz", "+22%", 0.08),
        b("need a trauma patch now!", "+22%", "+12Hz", "+26%"),
    ]),
    "talia_breach": ("talia", [
        b("Lockdown broken!", "+18%", "+8Hz", "+22%", 0.08),
        b("Get the cure out!", "+20%", "+10Hz", "+24%"),
    ]),

    "jax_killstreak": ("jax", [
        b("Ha!", "+14%", "-4Hz", "+24%", 0.08),
        b("That's how Rhino clears a room!", "+16%", "+4Hz", "+26%"),
    ]),
    "jax_boss": ("jax", [
        b("Bring the big boys!", "+14%", "+2Hz", "+26%", 0.09),
        b("More armor to crack!", "+16%", "-4Hz", "+28%"),
    ]),
    "jax_lowhp": ("jax", [
        b("Plates busted—", "+14%", "-6Hz", "+22%", 0.09),
        b("still standing!", "+16%", "+2Hz", "+26%"),
    ]),
    "jax_breach": ("jax", [
        b("Blast gate's wide open—", "+18%", "+0Hz", "+24%", 0.08),
        b("charge!", "+20%", "+4Hz", "+28%"),
    ]),

    "clara_killstreak": ("clara", [
        b("Five cleared!", "+16%", "+4Hz", "+22%", 0.08),
        b("Stay surgical!", "+18%", "+8Hz", "+24%"),
    ]),
    "clara_boss": ("clara", [
        b("Vance! Specimen-Zero—", "+14%", "+2Hz", "+22%", 0.09),
        b("your false positive stops here!", "+18%", "+8Hz", "+26%"),
    ]),
    "clara_lowhp": ("clara", [
        b("Vitals dropping—", "+18%", "+4Hz", "+22%", 0.08),
        b("priming Catalyst triage!", "+20%", "+8Hz", "+24%"),
    ]),
    "clara_breach": ("clara", [
        b("Gate unlocked!", "+16%", "+4Hz", "+22%", 0.08),
        b("Keep moving—don't drop the sample!", "+20%", "+8Hz", "+24%"),
    ]),

    # =========================================================================
    # 4. 6 Dr. Voss Whistleblower Logs + 5 Voss Story Radio Beats
    # =========================================================================
    "voss_log1": ("voss", [
        b("Log one—Kestrel Command knows immunity is real!", "+16%", "+6Hz", "+16%", 0.12),
        b("Our blood kills the pathogen cold—they sealed Ward Five to bury us!", "+20%", "+10Hz", "+22%"),
    ]),
    "voss_log2": ("voss", [
        b("Log two—that forearm flare trips Stage-Two scanners, yet brain scans stay clean!", "+16%", "+6Hz", "+16%", 0.12),
        b("Every execution here was a false positive!", "+12%", "+2Hz", "+24%"),
    ]),
    "voss_log3": ("voss", [
        b("Log three—Specimen-Zero wasn't a lab spill!", "+16%", "+6Hz", "+18%", 0.12),
        b("Aegis shipped it alive by rail straight out of Sektor-Nine!", "+20%", "+10Hz", "+22%"),
    ]),
    "voss_log4": ("voss", [
        b("Log four—check the morgue override!", "+18%", "+8Hz", "+18%", 0.12),
        b("Vance signed sterilization orders forty minutes before containment ever failed!", "+16%", "+4Hz", "+24%"),
    ]),
    "voss_log5": ("voss", [
        b("Log five—dawn firebombing's already armed!", "+20%", "+8Hz", "+20%", 0.12),
        b("Hit the Sektor-Nine uplink and broadcast my ledger before everything burns!", "+22%", "+10Hz", "+26%"),
    ]),
    "voss_log6": ("voss", [
        b("Final transmission—never surrender to an Aegis clean-team!", "+16%", "+6Hz", "+20%", 0.12),
        b("Throw flares into their lanes—let the swarms break Vance's line, and survive!", "+20%", "+10Hz", "+26%"),
    ]),
    "voss_ch1": ("voss", [
        b("Hey—can you hear me?!", "+20%", "+8Hz", "+14%", 0.10),
        b("Listen—you're not infected! It's a false positive!", "+16%", "+4Hz", "+18%", 0.12),
        b("Hack the Nurse Console, blow the East Gate—move!", "+22%", "+10Hz", "+24%"),
    ]),
    "voss_ch2": ("voss", [
        b("Purge and the horde are tearing Sector Seven apart!", "+18%", "+6Hz", "+18%", 0.12),
        b("Use the crossfire—fry the Yellow Zone relay and pull my Bio-Drive!", "+22%", "+10Hz", "+24%"),
    ]),
    "voss_ch3": ("voss", [
        b("Carrier wave locked!", "+18%", "+8Hz", "+20%", 0.10),
        b("Hold that helipad thirty-five seconds—my ledger's flooding every open band!", "+20%", "+10Hz", "+26%"),
    ]),
    "voss_vault_open": ("voss", [
        b("Both jammers are slag—the Cold-Vault Safe in South Security is unlocked!", "+18%", "+6Hz", "+18%", 0.12),
        b("Crack that vault and grab Catalyst Formula Zero-One before Evac-Zero-Nine drops!", "+22%", "+10Hz", "+24%"),
    ]),
    "voss_fp01_secured": ("voss", [
        b("Formula Zero-One is in your hands—humanity's real cure!", "+18%", "+6Hz", "+20%", 0.12),
        b("Sprint to the East Crane Helipad and light that extraction flare—now!", "+22%", "+10Hz", "+26%"),
    ]),

    # =========================================================================
    # 5. 6 Commander Vance ("The Warden") Villain Hijacks & Boss Lines
    # =========================================================================
    "warden_spawn": ("warden", [
        b("Directive Nine...", "-18%", "-22Hz", "+4%", 0.22),
        b("terminate on sight! No witnesses leave alive!", "+10%", "-12Hz", "+26%"),
    ]),
    "warden_overheat": ("warden", [
        b("Armor breached—popping smoke!", "+12%", "-14Hz", "+24%", 0.10),
        b("Hold your firing lanes!", "+14%", "-12Hz", "+28%"),
    ]),
    "warden_reinforce": ("warden", [
        b("Containment is absolute.", "-14%", "-22Hz", "+10%", 0.18),
        b("Purge Squad—converge and erase that target!", "+12%", "-12Hz", "+28%"),
    ]),
    "warden_hijack_w5": ("warden", [
        b("Triage failed, carrier...", "-16%", "-22Hz", "+6%", 0.20),
        b("Purge Squad—breach Ward Five! Leave zero ash standing!", "+12%", "-12Hz", "+28%"),
    ]),
    "warden_hijack_s7": ("warden", [
        b("Every tower in Sector Seven is locked on your heartbeat.", "-10%", "-20Hz", "+12%", 0.18),
        b("Nowhere left to run!", "+12%", "-12Hz", "+26%"),
    ]),
    "warden_final_taunt": ("warden", [
        b("One jammer left?", "-16%", "-22Hz", "+6%", 0.22),
        b("Come up to my crane pad—and die under the sky!", "+10%", "-12Hz", "+28%"),
    ]),

    # =========================================================================
    # 6. 6 Facility Aegis Intercom & Mode Alerts
    # =========================================================================
    "aegis_ch1": ("aegis", [
        b("Warning.", "-10%", "+4Hz", "+12%", 0.14),
        b("Stage-Two flare detected. Directive Nine engaged—", "+8%", "-2Hz", "+8%", 0.14),
        b("sealing Ward Five bulkheads.", "-6%", "-6Hz", "+4%"),
    ]),
    "aegis_ch2": ("purge_a", [
        b("Sweep-Two alert!", "+18%", "+2Hz", "+20%", 0.08),
        b("Ward Five fugitive in Sector Seven—lock down the East Spur!", "+20%", "+6Hz", "+24%"),
    ]),
    "aegis_ch3": ("warden", [
        b("No carrier leaves Sektor-Nine alive.", "-12%", "-20Hz", "+14%", 0.18),
        b("Hold both jammers till dawn firebombing!", "+10%", "-12Hz", "+26%"),
    ]),
    "aegis_scanner_alert": ("aegis", [
        b("Alert—positive Stage-Two bio-signature.", "+4%", "+2Hz", "+12%", 0.14),
        b("Sterilization team dispatched.", "-8%", "-6Hz", "+8%"),
    ]),
    "aegis_gate_open": ("aegis", [
        b("Override accepted.", "+0%", "+2Hz", "+10%", 0.14),
        b("East Transit Blast Gate unlocked—proceed immediately.", "+8%", "-2Hz", "+12%"),
    ]),
    "aegis_blackout": ("aegis", [
        b("Critical failure—sector power grid offline.", "+4%", "+2Hz", "+14%", 0.14),
        b("Stalker containment breached—restore all three breakers.", "+6%", "-4Hz", "+12%"),
    ]),

    # =========================================================================
    # 7. 5 EVAC-09 Pilot & Branching Ending Epilogues
    # =========================================================================
    "pilot_inbound": ("pilot", [
        b("Evac-Zero-Nine sees your flare!", "+20%", "+6Hz", "+18%", 0.10),
        b("Diving through smelter smoke now—hold forty-five seconds, I'm coming in hot!", "+22%", "+10Hz", "+26%"),
    ]),
    "pilot_touchdown": ("pilot", [
        b("Skids down on East Crane Pad—door's wide open!", "+20%", "+8Hz", "+22%", 0.10),
        b("Sprint for the bird—move!", "+24%", "+10Hz", "+28%"),
    ]),
    "ending_cold": ("pilot", [
        b("Hang on—pulling hard!", "+20%", "+8Hz", "+22%", 0.12),
        b("Wheels up out of Sektor-Nine! You beat the firestorm—we're clear!", "+16%", "+6Hz", "+24%"),
    ]),
    "ending_truth": ("voss", [
        b("One hundred percent—it's out!", "+22%", "+10Hz", "+26%", 0.12),
        b("My immunity ledger just hit every global frequency! Directive Nine is dead!", "+18%", "+8Hz", "+26%"),
    ]),
    "ending_scorched": ("pilot", [
        b("Vance and Specimen-Zero—both down in the ash!", "+18%", "+8Hz", "+24%", 0.12),
        b("Directive Nine's finished for good—welcome aboard Evac-Zero-Nine!", "+16%", "+6Hz", "+24%"),
    ]),

    # =========================================================================
    # 8. 8 Varied Purge Corps Trooper Combat Barks (muted in live combat)
    # =========================================================================
    "purge_spot_player": ("purge_a", [
        b("Contact! Positive carrier in the open—open fire!", "+22%", "+4Hz", "+22%"),
    ]),
    "purge_spot_player_2": ("purge_b", [
        b("Visual on the escapee! Weapons free—light them up!", "+22%", "+4Hz", "+22%"),
    ]),
    "purge_spot_infected": ("purge_a", [
        b("Infected swarm on our flank—burn them down!", "+22%", "+6Hz", "+24%"),
    ]),
    "purge_spot_infected_2": ("purge_b", [
        b("Bio-hostiles breaching the wire—hold the barricade!", "+22%", "+6Hz", "+24%"),
    ]),
    "purge_flank": ("purge_a", [
        b("Bounding up, flanking target—keep them pinned!", "+20%", "+4Hz", "+20%"),
    ]),
    "purge_flank_2": ("purge_b", [
        b("Moving wide left—suppress that corner now!", "+20%", "+4Hz", "+20%"),
    ]),
    "purge_reload": ("purge_a", [
        b("Dry! Swapping mag, cover me!", "+24%", "+6Hz", "+22%"),
    ]),
    "purge_man_down": ("purge_b", [
        b("Trooper down! Return fire, push forward!", "+22%", "+6Hz", "+24%"),
    ]),

    # =========================================================================
    # 9. 5 Mode Announcer Stingers
    # =========================================================================
    "announcer_wave_clear": ("aegis", [
        b("Wave cleared—", "+6%", "+4Hz", "+14%", 0.10),
        b("reload fast, next assault inbound!", "+12%", "+0Hz", "+16%"),
    ]),
    "announcer_frenzy": ("aegis", [
        b("Danger—", "+4%", "+4Hz", "+18%", 0.10),
        b("Rabid Sprinter frenzy unleashed!", "+14%", "+0Hz", "+20%"),
    ]),
    "announcer_boss_wave": ("aegis", [
        b("Critical alert—", "+2%", "+4Hz", "+18%", 0.12),
        b("apex boss signatures converging!", "+10%", "-2Hz", "+20%"),
    ]),
    "announcer_overdrive": ("aegis", [
        b("Overdrive engaged—", "+10%", "+4Hz", "+16%", 0.08),
        b("press the attack!", "+14%", "+2Hz", "+18%"),
    ]),
    "announcer_flashpoint": ("aegis", [
        b("Flashpoint live—", "+8%", "+4Hz", "+14%", 0.10),
        b("hold the zone for heavy drops!", "+12%", "+0Hz", "+16%"),
    ]),
}


def validate_guardrails() -> None:
    """Fail fast if any script violates ALL-CAPS acronym guard or >12Hz intra-line pitch jump."""
    all_caps_re = re.compile(r"\b[A-Z]{2,}\b")
    errors = []
    for clip_id, (actor_key, beats) in CLIP_SPECS.items():
        if actor_key not in ACTORS:
            errors.append(f"{clip_id}: unknown actor '{actor_key}'")
        pitches = []
        for idx, beat in enumerate(beats):
            hits = all_caps_re.findall(beat["text"])
            if hits:
                errors.append(f"{clip_id} beat {idx}: ALL-CAPS word(s) {hits} in {beat['text']!r}")
            m = re.match(r"^([+-]?\d+)Hz$", beat["pitch"])
            if not m:
                errors.append(f"{clip_id} beat {idx}: bad pitch format {beat['pitch']!r}")
            else:
                pitches.append(int(m.group(1)))
        if pitches and (max(pitches) - min(pitches) > 12):
            errors.append(
                f"{clip_id}: intra-line pitch span {max(pitches) - min(pitches)}Hz exceeds 12Hz ({pitches})"
            )
    if errors:
        print("GUARDRAIL VALIDATION FAILED:\n  - " + "\n  - ".join(errors), file=sys.stderr)
        sys.exit(1)


async def synth_clause_retry(
    text: str, voice: str, rate: str, pitch: str, volume: str, out_mp3: str, retries: int = 5
) -> None:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch, volume=volume)
            await comm.save(out_mp3)
            if os.path.exists(out_mp3) and os.path.getsize(out_mp3) > 256:
                return
        except Exception as exc:
            last_err = exc
            await asyncio.sleep(0.75 * (attempt + 1))
    raise RuntimeError(f"Edge-TTS failed after {retries} retries for {text!r}: {last_err}")


def make_silence_wav(dur_sec: float, out_wav: str, sr: int = 24000) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "quiet",
            "-f", "lavfi", "-i", f"anullsrc=r={sr}:cl=mono",
            "-t", f"{dur_sec:.3f}", "-ar", str(sr), "-ac", "1", out_wav,
        ],
        check=True,
    )


def trim_and_declick(in_mp3: str, out_wav: str, sr: int = 24000) -> None:
    tmp_wav = out_wav + ".trim.wav"
    trim_af = (
        "silenceremove=start_periods=1:start_duration=0.01:start_threshold=-40dB:detection=peak,"
        "areverse,"
        "silenceremove=start_periods=1:start_duration=0.01:start_threshold=-40dB:detection=peak,"
        "areverse"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-v", "quiet", "-i", in_mp3, "-af", trim_af, "-ar", str(sr), "-ac", "1", tmp_wav],
        check=True,
    )
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", tmp_wav],
        capture_output=True, text=True, check=True,
    )
    dur_str = probe.stdout.strip()
    dur = max(0.05, float(dur_str)) if dur_str else 0.25
    fade_out_st = max(0.0, dur - 0.008)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "quiet", "-i", tmp_wav,
            "-af", f"afade=t=in:st=0:d=0.008,afade=t=out:st={fade_out_st:.4f}:d=0.008",
            "-ar", str(sr), "-ac", "1", out_wav,
        ],
        check=True,
    )
    os.remove(tmp_wav)


async def generate_one_clip(
    sem: asyncio.Semaphore, clip_id: str, actor_key: str, beats: list[dict[str, Any]], bitrate: str = "56k"
) -> tuple[str, float, float]:
    voice, chain_key = ACTORS[actor_key]
    master_af = MASTER_CHAINS[chain_key]
    out_path = OUT_DIR / f"{clip_id}.mp3"

    with tempfile.TemporaryDirectory() as tmp:
        # Synthesize clauses under bounded concurrency semaphore
        raw_paths: list[str] = []
        for idx, beat in enumerate(beats):
            raw_mp3 = os.path.join(tmp, f"c{idx:02d}.mp3")
            async with sem:
                await synth_clause_retry(
                    beat["text"], voice, beat["rate"], beat["pitch"], beat["volume"], raw_mp3
                )
            raw_paths.append(raw_mp3)

        # Trim, de-click, insert organic micro-pauses, concatenate & master in ffmpeg
        parts: list[str] = []
        for idx, (beat, raw_mp3) in enumerate(zip(beats, raw_paths)):
            prep_wav = os.path.join(tmp, f"p{idx:02d}.wav")
            trim_and_declick(raw_mp3, prep_wav)
            parts.append(prep_wav)
            pause = float(beat.get("pause_after", 0.0))
            if pause > 0:
                sil_wav = os.path.join(tmp, f"s{idx:02d}.wav")
                make_silence_wav(pause, sil_wav)
                parts.append(sil_wav)

        tail_wav = os.path.join(tmp, "tail.wav")
        make_silence_wav(0.04, tail_wav)
        parts.append(tail_wav)

        concat_txt = os.path.join(tmp, "concat.txt")
        with open(concat_txt, "w", encoding="utf-8") as fh:
            for p in parts:
                fh.write(f"file '{p}'\n")

        tmp_out = os.path.join(tmp, f"{clip_id}.mp3")
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "quiet",
                "-f", "concat", "-safe", "0", "-i", concat_txt,
                "-af", master_af,
                "-c:a", "libmp3lame", "-b:a", bitrate, "-ar", "24000", "-ac", "1",
                tmp_out,
            ],
            check=True,
        )
        os.replace(tmp_out, out_path)

    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(out_path)],
        capture_output=True, text=True, check=True,
    )
    dur = float(probe.stdout.strip())
    kb = out_path.stat().st_size / 1024.0
    return clip_id, dur, kb


def analyze_metrics(path: Path) -> dict[str, float]:
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(path)],
        capture_output=True, text=True, check=True,
    )
    meta = json.loads(probe.stdout)
    dur = float(meta["format"]["duration"])
    kb = path.stat().st_size / 1024.0

    # Measure integrated LUFS via ebur128
    ebur = subprocess.run(
        ["ffmpeg", "-nostats", "-i", str(path), "-filter_complex", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    lufs_match = re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", ebur.stderr)
    lufs = float(lufs_match[-1]) if lufs_match else -14.0

    # Decode PCM for F0 pitch & RMS dynamics
    raw = subprocess.run(
        ["ffmpeg", "-v", "quiet", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
        capture_output=True, check=True,
    ).stdout
    samples = struct.unpack("<" + "h" * (len(raw) // 2), raw)
    sr = 16000
    flen = int(sr * 0.03)
    hop = int(sr * 0.02)
    rms_list, f0_list = [], []
    for i in range(0, len(samples) - flen, hop):
        fr = samples[i : i + flen]
        e = math.sqrt(sum(x * x for x in fr) / flen) / 32768.0
        if e > 0.025:
            rms_list.append(20 * math.log10(e + 1e-9))
            mean = sum(fr) / flen
            z = [x - mean for x in fr]
            norm = sum(x * x for x in z) + 1e-9
            best_lag, best_val = 0, 0.0
            for lag in range(47, 250):
                c = sum(z[j] * z[j + lag] for j in range(flen - lag)) / norm
                if c > best_val:
                    best_val = c
                    best_lag = lag
            if best_val > 0.45 and best_lag > 0:
                f0_list.append(sr / best_lag)

    rms_std = statistics.stdev(rms_list) if len(rms_list) > 1 else 0.0
    f0_med = statistics.median(f0_list) if f0_list else 0.0
    f0_std = statistics.stdev(f0_list) if len(f0_list) > 1 else 0.0
    f0_sorted = sorted(f0_list)
    p10 = f0_sorted[int(len(f0_sorted) * 0.1)] if len(f0_sorted) > 5 else 0.0
    p90 = f0_sorted[int(len(f0_sorted) * 0.9)] if len(f0_sorted) > 5 else 0.0
    return {
        "dur": dur,
        "kb": kb,
        "lufs": lufs,
        "rms_sd": rms_std,
        "f0_med": f0_med,
        "f0_sd": f0_std,
        "f0_span": p90 - p10,
    }


def verify_all(sample_metrics: list[str]) -> None:
    missing = []
    bad = []
    total_bytes = 0
    for clip_id in CLIP_SPECS:
        p = OUT_DIR / f"{clip_id}.mp3"
        if not p.exists() or p.stat().st_size < 1024:
            missing.append(clip_id)
            continue
        total_bytes += p.stat().st_size
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(p)],
            capture_output=True, text=True,
        )
        if res.returncode != 0 or not res.stdout.strip() or float(res.stdout.strip()) <= 0.2:
            bad.append(clip_id)

    print(f"\n=== VERIFICATION SUMMARY ===")
    print(f"Total clips expected : {len(CLIP_SPECS)}")
    print(f"Missing / tiny       : {len(missing)} {missing}")
    print(f"Corrupt ffprobe      : {len(bad)} {bad}")
    print(f"Total VO size        : {total_bytes / (1024 * 1024):.2f} MB ({total_bytes:,} bytes)")
    if missing or bad:
        sys.exit(1)

    print(f"\n{'CLIP':<26} {'DUR':>5} {'KB':>5} {'LUFS':>6} {'RMSsd':>6} {'F0med':>6} {'F0sd':>6} {'P90-10':>7}")
    print("-" * 76)
    for cid in sample_metrics:
        p = OUT_DIR / f"{cid}.mp3"
        if p.exists():
            m = analyze_metrics(p)
            print(
                f"{cid:<26} {m['dur']:5.2f} {m['kb']:5.1f} {m['lufs']:6.1f} "
                f"{m['rms_sd']:6.1f} {m['f0_med']:6.1f} {m['f0_sd']:6.1f} {m['f0_span']:7.1f}"
            )


async def run_build(only: list[str] | None, concurrency: int) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(concurrency)
    targets = [(k, v) for k, v in CLIP_SPECS.items() if not only or k in only]
    print(f"Synthesizing {len(targets)} expressive multi-clause VO clips (concurrency={concurrency})...")
    tasks = [
        generate_one_clip(sem, clip_id, actor_key, beats)
        for clip_id, (actor_key, beats) in targets
    ]
    done = 0
    for coro in asyncio.as_completed(tasks):
        cid, dur, kb = await coro
        done += 1
        if done % 10 == 0 or done == len(targets):
            print(f"  [{done:2d}/{len(targets)}] last={cid}.mp3 ({dur:.2f}s, {kb:.1f} KB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="FALSE POSITIVE v1.8.0 Expressive VO Studio")
    parser.add_argument("--verify-only", action="store_true", help="Skip synthesis and verify existing clips")
    parser.add_argument("--only", nargs="*", help="Synthesize only specific clip IDs")
    parser.add_argument("--concurrency", type=int, default=4, help="Max parallel Edge-TTS requests")
    args = parser.parse_args()

    validate_guardrails()
    if not args.verify_only:
        asyncio.run(run_build(args.only, max(1, min(6, args.concurrency))))

    sample_ids = [
        "cutscene_breach_voss",
        "cutscene_convoy_voss",
        "cutscene_foundry_warden",
        "cutscene_skyhook_pilot",
        "voss_ch1",
        "marcus_ch1",
        "elena_ch1",
        "leo_ch1",
        "talia_ch1",
        "jax_ch1",
        "clara_ch1",
        "voss_vault_open",
        "voss_fp01_secured",
        "pilot_inbound",
        "warden_hijack_w5",
        "aegis_ch1",
        "ending_truth",
    ]
    verify_all(sample_ids)


if __name__ == "__main__":
    main()
