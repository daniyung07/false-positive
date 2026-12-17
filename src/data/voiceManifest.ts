export type VoiceFilterStyle = 'clean' | 'radio' | 'intercom' | 'room';

export type SurvivorVoiceId = 'marcus' | 'elena' | 'leo' | 'talia' | 'jax' | 'clara';
export type SurvivorCalloutKind = 'killstreak' | 'boss' | 'lowhp' | 'breach';

export type VoiceClipId =
  // 0. 5 Dedicated Halo-Style Animated Story Cutscene & Rescue Clips
  | 'cutscene_breach_voss'
  | 'cutscene_convoy_voss'
  | 'cutscene_foundry_warden'
  | 'cutscene_skyhook_pilot'
  | 'cutscene_rescue_clara'
  // 1. 6 Survivors x 3 Chapters (18 clips)
  | 'marcus_ch1'
  | 'marcus_ch2'
  | 'marcus_ch3'
  | 'elena_ch1'
  | 'elena_ch2'
  | 'elena_ch3'
  | 'leo_ch1'
  | 'leo_ch2'
  | 'leo_ch3'
  | 'talia_ch1'
  | 'talia_ch2'
  | 'talia_ch3'
  | 'jax_ch1'
  | 'jax_ch2'
  | 'jax_ch3'
  | 'clara_ch1'
  | 'clara_ch2'
  | 'clara_ch3'
  // 2. 6 Survivor Personal Stakes Mid-Mission Monologues (6 clips)
  | 'marcus_stake'
  | 'elena_stake'
  | 'leo_stake'
  | 'talia_stake'
  | 'jax_stake'
  | 'clara_stake'
  // 3. 24 Dynamic Survivor Combat Callouts (6 Survivors x 4 kinds)
  | 'marcus_killstreak'
  | 'marcus_boss'
  | 'marcus_lowhp'
  | 'marcus_breach'
  | 'elena_killstreak'
  | 'elena_boss'
  | 'elena_lowhp'
  | 'elena_breach'
  | 'leo_killstreak'
  | 'leo_boss'
  | 'leo_lowhp'
  | 'leo_breach'
  | 'talia_killstreak'
  | 'talia_boss'
  | 'talia_lowhp'
  | 'talia_breach'
  | 'jax_killstreak'
  | 'jax_boss'
  | 'jax_lowhp'
  | 'jax_breach'
  | 'clara_killstreak'
  | 'clara_boss'
  | 'clara_lowhp'
  | 'clara_breach'
  // 4. 6 UNIQUE Dr. Voss Whistleblower Logs + 5 Voss Story Radio Beats (11 clips)
  | 'voss_log1'
  | 'voss_log2'
  | 'voss_log3'
  | 'voss_log4'
  | 'voss_log5'
  | 'voss_log6'
  | 'voss_ch1'
  | 'voss_ch2'
  | 'voss_ch3'
  | 'voss_vault_open'
  | 'voss_fp01_secured'
  // 5. 6 Commander Vance ("The Warden") Villain Hijacks & Boss Taunts (6 clips)
  | 'warden_spawn'
  | 'warden_overheat'
  | 'warden_reinforce'
  | 'warden_hijack_w5'
  | 'warden_hijack_s7'
  | 'warden_final_taunt'
  // 6. 6 Facility Aegis Intercom & Mode Alerts (6 clips)
  | 'aegis_ch1'
  | 'aegis_ch2'
  | 'aegis_ch3'
  | 'aegis_scanner_alert'
  | 'aegis_gate_open'
  | 'aegis_blackout'
  // 7. 5 EVAC-09 Pilot & Branching Ending Epilogues (5 clips)
  | 'pilot_inbound'
  | 'pilot_touchdown'
  | 'ending_cold'
  | 'ending_truth'
  | 'ending_scorched'
  // 8. 8 Varied Purge Corps Soldier Tactical Combat Barks (8 clips)
  | 'purge_spot_player'
  | 'purge_spot_player_2'
  | 'purge_spot_infected'
  | 'purge_spot_infected_2'
  | 'purge_flank'
  | 'purge_flank_2'
  | 'purge_reload'
  | 'purge_man_down'
  // 9. 5 Mode Announcer Stingers (5 clips)
  | 'announcer_wave_clear'
  | 'announcer_frenzy'
  | 'announcer_boss_wave'
  | 'announcer_overdrive'
  | 'announcer_flashpoint';

export interface VoiceManifestEntry {
  url: string;
  filter: VoiceFilterStyle;
  gain: number;
  text: string;
  actor:
    | 'marcus'
    | 'elena'
    | 'leo'
    | 'talia'
    | 'jax'
    | 'clara'
    | 'aegis'
    | 'voss'
    | 'pilot'
    | 'purge'
    | 'warden';
  neuralVoice: string;
}

/**
 * Complete typed manifest of all 93 studio-mastered expressive multi-clause
 * Microsoft Edge Neural TTS MP3 voice clips across 11 distinct character voices
 * (6 immune survivors + Aegis PA/Announcer + Dr. Voss + EVAC-09 Pilot + Dual Purge
 * Corps Troopers + Commander Vance "The Warden"), including 4 bespoke Halo-style
 * animated cutscene performances & Sektor-9 Cold-Vault FP-01 radio beats.
 */
export const VOICE_MANIFEST: Record<VoiceClipId, VoiceManifestEntry> = {
  // =========================================================================
  // 0. 4 Dedicated Halo-Style Animated Story Cutscene Clips (v1.8.0)
  // =========================================================================
  cutscene_breach_voss: {
    url: 'assets/audio/vo/cutscene_breach_voss.mp3',
    filter: 'radio',
    gain: 1.04,
    actor: 'voss',
    neuralVoice: 'en-GB-RyanNeural',
    text: "Hey — stay low, stay low! You're not infected — it's a false positive! Morgue doors just blew — weapons up, move!"
  },
  cutscene_convoy_voss: {
    url: 'assets/audio/vo/cutscene_convoy_voss.mp3',
    filter: 'radio',
    gain: 1.04,
    actor: 'voss',
    neuralVoice: 'en-GB-RyanNeural',
    text: "Gate's green — don't look back! Blow that fuel barrel and punch into Sector Seven — go, go!"
  },
  cutscene_foundry_warden: {
    url: 'assets/audio/vo/cutscene_foundry_warden.mp3',
    filter: 'intercom',
    gain: 1.12,
    actor: 'warden',
    neuralVoice: 'en-US-ChristopherNeural',
    text: 'Still breathing... impressive. Welcome to Sektor-Nine. Purge Squad — burn everything that moves!'
  },
  cutscene_skyhook_pilot: {
    url: 'assets/audio/vo/cutscene_skyhook_pilot.mp3',
    filter: 'radio',
    gain: 1.08,
    actor: 'pilot',
    neuralVoice: 'en-US-BrianMultilingualNeural',
    text: "The whole pad's blowing — don't stop running! I'm banking low, cargo ramp's open — Jump! Jump now — I got you!"
  },
  cutscene_rescue_clara: {
    url: 'assets/audio/vo/cutscene_rescue_clara.mp3',
    filter: 'radio',
    gain: 1.05,
    actor: 'clara',
    neuralVoice: 'en-CA-ClaraNeural',
    text: "Thanks for cracking Car-Zero-Seven! Vance sealed the cure registry inside Sektor-Nine — I'll meet you at the foundry!"
  },

  // =========================================================================
  // 1. 18 Survivor Chapter Intro Monologues
  // =========================================================================
  marcus_ch1: {
    url: 'assets/audio/vo/marcus_ch1.mp3',
    filter: 'room',
    gain: 1.02,
    actor: 'marcus',
    neuralVoice: 'en-US-EricNeural',
    text: 'Sealed in Ward Five on a rigged scan... my own platoon wants me buried. Alright, Vance — watch me break out!'
  },
  marcus_ch2: {
    url: 'assets/audio/vo/marcus_ch2.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'marcus',
    neuralVoice: 'en-US-EricNeural',
    text: "Sector Seven... Vance's private kill box. Let the horde crack his perimeter — I'm taking that relay!"
  },
  marcus_ch3: {
    url: 'assets/audio/vo/marcus_ch3.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'marcus',
    neuralVoice: 'en-US-EricNeural',
    text: 'Sektor-Nine... where Vance buried the truth. Two jammers left — then I settle this face to face!'
  },
  elena_ch1: {
    url: 'assets/audio/vo/elena_ch1.mp3',
    filter: 'room',
    gain: 1.02,
    actor: 'elena',
    neuralVoice: 'en-GB-SoniaNeural',
    text: 'My own brother vented Ward Five to bury me... Big mistake, Vance — Nurse Console first, then I tear your walls down!'
  },
  elena_ch2: {
    url: 'assets/audio/vo/elena_ch2.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'elena',
    neuralVoice: 'en-GB-SoniaNeural',
    text: "Sector Seven runs on my containment code. I'll fry his relay, grab the drive — and burn straight through his rail lane!"
  },
  elena_ch3: {
    url: 'assets/audio/vo/elena_ch3.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'elena',
    neuralVoice: 'en-GB-SoniaNeural',
    text: "Those catwalk jammers carry my brother's cipher. No more walls to hide behind — I'm ending this on the pad!"
  },
  leo_ch1: {
    url: 'assets/audio/vo/leo_ch1.mp3',
    filter: 'room',
    gain: 1.0,
    actor: 'leo',
    neuralVoice: 'en-ZA-LukeNeural',
    text: 'Flagged Stage-Two and left in the dark... Good. My arrows strike first.'
  },
  leo_ch2: {
    url: 'assets/audio/vo/leo_ch2.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'leo',
    neuralVoice: 'en-ZA-LukeNeural',
    text: 'Snipers on the towers... packs in the depot. Kill the relay, take the drive — vanish like smoke.'
  },
  leo_ch3: {
    url: 'assets/audio/vo/leo_ch3.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'leo',
    neuralVoice: 'en-ZA-LukeNeural',
    text: 'High steel, roaring turbines, nowhere to hide... good thing ghosts own the high ground.'
  },
  talia_ch1: {
    url: 'assets/audio/vo/talia_ch1.mp3',
    filter: 'room',
    gain: 1.02,
    actor: 'talia',
    neuralVoice: 'en-US-AvaMultilingualNeural',
    text: "Wait — no! That reading's immunity, not necrosis! Hack the Nurse Console — I'm not letting this cure die in Ward Five!"
  },
  talia_ch2: {
    url: 'assets/audio/vo/talia_ch2.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'talia',
    neuralVoice: 'en-US-AvaMultilingualNeural',
    text: 'Voss hid the Bio-Drive in Freight Depot — kill their scanner relay and pull that drive intact!'
  },
  talia_ch3: {
    url: 'assets/audio/vo/talia_ch3.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'talia',
    neuralVoice: 'en-US-AvaMultilingualNeural',
    text: 'This foundry built Specimen-Zero... Smash both jammers so Evac-Zero-Nine extracts the cure before dawn!'
  },
  jax_ch1: {
    url: 'assets/audio/vo/jax_ch1.mp3',
    filter: 'room',
    gain: 1.06,
    actor: 'jax',
    neuralVoice: 'en-NG-AbeoNeural',
    text: "Ha! Welded me in with heavy plates and a shotgun?! Bad mistake — I'm blowing that East Gate off its hinges!"
  },
  jax_ch2: {
    url: 'assets/audio/vo/jax_ch2.mp3',
    filter: 'clean',
    gain: 1.06,
    actor: 'jax',
    neuralVoice: 'en-NG-AbeoNeural',
    text: "Purge barricades and rabid packs?! Drop a flare right between 'em — and bulldoze that switchyard!"
  },
  jax_ch3: {
    url: 'assets/audio/vo/jax_ch3.mp3',
    filter: 'clean',
    gain: 1.06,
    actor: 'jax',
    neuralVoice: 'en-NG-AbeoNeural',
    text: "Fuel drums, steel catwalks, and Vance on the pad... Let's rip those jammers down loud!"
  },
  clara_ch1: {
    url: 'assets/audio/vo/clara_ch1.mp3',
    filter: 'room',
    gain: 1.02,
    actor: 'clara',
    neuralVoice: 'en-CA-ClaraNeural',
    text: "These ward manifests are doctored — our antibodies aren't necrosis! Crack the Nurse Console, grab the truth — and burn straight out of Ward Five!"
  },
  clara_ch2: {
    url: 'assets/audio/vo/clara_ch2.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'clara',
    neuralVoice: 'en-CA-ClaraNeural',
    text: "Armored railcars, locked towers, and Voss's encrypted drive in the depot... Fry their scanner relay — we're pulling that rail manifest alive!"
  },
  clara_ch3: {
    url: 'assets/audio/vo/clara_ch3.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'clara',
    neuralVoice: 'en-CA-ClaraNeural',
    text: "Sektor-Nine's cold-vault holds Catalyst Formula Zero-One... Smash both catwalk jammers — and settle Directive Nine with Vance!"
  },

  // =========================================================================
  // 2. 6 Survivor Personal Stakes Mid-Mission Monologues
  // =========================================================================
  marcus_stake: {
    url: 'assets/audio/vo/marcus_stake.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'marcus',
    neuralVoice: 'en-US-EricNeural',
    text: "My own Aegis squad's got kill orders on my tag. Not dying for Vance's lie — stay sharp!"
  },
  elena_stake: {
    url: 'assets/audio/vo/elena_stake.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'elena',
    neuralVoice: 'en-GB-SoniaNeural',
    text: "Vance overrode every containment seal himself... Nobody's coming to save me — watch those Spitter pools!"
  },
  leo_stake: {
    url: 'assets/audio/vo/leo_stake.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'leo',
    neuralVoice: 'en-ZA-LukeNeural',
    text: "Solo hunt. Stay off the open rails. Full-draw bow kills won't wake the Sprinters."
  },
  talia_stake: {
    url: 'assets/audio/vo/talia_stake.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'talia',
    neuralVoice: 'en-US-AvaMultilingualNeural',
    text: 'Fourteen immune patients executed last night! My antigen surge trips their scanners — keep moving!'
  },
  jax_stake: {
    url: 'assets/audio/vo/jax_stake.mp3',
    filter: 'clean',
    gain: 1.04,
    actor: 'jax',
    neuralVoice: 'en-NG-AbeoNeural',
    text: 'Solo breach! Eyes on those Purge perches — toss a flare under their sandbags and watch the fireworks!'
  },
  clara_stake: {
    url: 'assets/audio/vo/clara_stake.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'clara',
    neuralVoice: 'en-CA-ClaraNeural',
    text: 'Vance incinerated the clinical registry to bury Formula Zero-One. Triage stims primed — crowbar up, keep breathing!'
  },

  // =========================================================================
  // 3. 24 Dynamic Survivor Combat Callouts (6 Survivors x 4 Callout Kinds)
  // =========================================================================
  marcus_killstreak: {
    url: 'assets/audio/vo/marcus_killstreak.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'marcus',
    neuralVoice: 'en-US-EricNeural',
    text: 'Five down! Keep pushing!'
  },
  marcus_boss: {
    url: 'assets/audio/vo/marcus_boss.mp3',
    filter: 'clean',
    gain: 1.04,
    actor: 'marcus',
    neuralVoice: 'en-US-EricNeural',
    text: 'Vance! Specimen-Zero — come get some!'
  },
  marcus_lowhp: {
    url: 'assets/audio/vo/marcus_lowhp.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'marcus',
    neuralVoice: 'en-US-EricNeural',
    text: "Argh — armor's cracked! Stay up!"
  },
  marcus_breach: {
    url: 'assets/audio/vo/marcus_breach.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'marcus',
    neuralVoice: 'en-US-EricNeural',
    text: "Gate's hot! Punch through — move!"
  },

  elena_killstreak: {
    url: 'assets/audio/vo/elena_killstreak.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'elena',
    neuralVoice: 'en-GB-SoniaNeural',
    text: 'Clean sweep! Next!'
  },
  elena_boss: {
    url: 'assets/audio/vo/elena_boss.mp3',
    filter: 'clean',
    gain: 1.04,
    actor: 'elena',
    neuralVoice: 'en-GB-SoniaNeural',
    text: 'Vance! You locked the wrong sister in here!'
  },
  elena_lowhp: {
    url: 'assets/audio/vo/elena_lowhp.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'elena',
    neuralVoice: 'en-GB-SoniaNeural',
    text: "Mask seal's slipping — need cover now!"
  },
  elena_breach: {
    url: 'assets/audio/vo/elena_breach.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'elena',
    neuralVoice: 'en-GB-SoniaNeural',
    text: 'Blast doors open! Push east!'
  },

  leo_killstreak: {
    url: 'assets/audio/vo/leo_killstreak.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'leo',
    neuralVoice: 'en-ZA-LukeNeural',
    text: 'Quiet drop. Stay down.'
  },
  leo_boss: {
    url: 'assets/audio/vo/leo_boss.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'leo',
    neuralVoice: 'en-ZA-LukeNeural',
    text: 'Big target... bigger blind spot.'
  },
  leo_lowhp: {
    url: 'assets/audio/vo/leo_lowhp.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'leo',
    neuralVoice: 'en-ZA-LukeNeural',
    text: 'Bleeding hard... back to shadow.'
  },
  leo_breach: {
    url: 'assets/audio/vo/leo_breach.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'leo',
    neuralVoice: 'en-ZA-LukeNeural',
    text: "Gate's clear. Slipping through."
  },

  talia_killstreak: {
    url: 'assets/audio/vo/talia_killstreak.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'talia',
    neuralVoice: 'en-US-AvaMultilingualNeural',
    text: 'Hostiles down! Pulse steady!'
  },
  talia_boss: {
    url: 'assets/audio/vo/talia_boss.mp3',
    filter: 'clean',
    gain: 1.04,
    actor: 'talia',
    neuralVoice: 'en-US-AvaMultilingualNeural',
    text: 'Apex bio-signature — hit the weak tissue!'
  },
  talia_lowhp: {
    url: 'assets/audio/vo/talia_lowhp.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'talia',
    neuralVoice: 'en-US-AvaMultilingualNeural',
    text: 'Antigen spiking — need a trauma patch now!'
  },
  talia_breach: {
    url: 'assets/audio/vo/talia_breach.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'talia',
    neuralVoice: 'en-US-AvaMultilingualNeural',
    text: 'Lockdown broken! Get the cure out!'
  },

  jax_killstreak: {
    url: 'assets/audio/vo/jax_killstreak.mp3',
    filter: 'clean',
    gain: 1.06,
    actor: 'jax',
    neuralVoice: 'en-NG-AbeoNeural',
    text: "Ha! That's how Rhino clears a room!"
  },
  jax_boss: {
    url: 'assets/audio/vo/jax_boss.mp3',
    filter: 'clean',
    gain: 1.06,
    actor: 'jax',
    neuralVoice: 'en-NG-AbeoNeural',
    text: 'Bring the big boys! More armor to crack!'
  },
  jax_lowhp: {
    url: 'assets/audio/vo/jax_lowhp.mp3',
    filter: 'clean',
    gain: 1.05,
    actor: 'jax',
    neuralVoice: 'en-NG-AbeoNeural',
    text: 'Plates busted — still standing!'
  },
  jax_breach: {
    url: 'assets/audio/vo/jax_breach.mp3',
    filter: 'clean',
    gain: 1.06,
    actor: 'jax',
    neuralVoice: 'en-NG-AbeoNeural',
    text: "Blast gate's wide open — charge!"
  },

  clara_killstreak: {
    url: 'assets/audio/vo/clara_killstreak.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'clara',
    neuralVoice: 'en-CA-ClaraNeural',
    text: 'Five cleared! Stay surgical!'
  },
  clara_boss: {
    url: 'assets/audio/vo/clara_boss.mp3',
    filter: 'clean',
    gain: 1.04,
    actor: 'clara',
    neuralVoice: 'en-CA-ClaraNeural',
    text: 'Vance! Specimen-Zero — your false positive stops here!'
  },
  clara_lowhp: {
    url: 'assets/audio/vo/clara_lowhp.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'clara',
    neuralVoice: 'en-CA-ClaraNeural',
    text: 'Vitals dropping — priming Catalyst triage!'
  },
  clara_breach: {
    url: 'assets/audio/vo/clara_breach.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'clara',
    neuralVoice: 'en-CA-ClaraNeural',
    text: "Gate unlocked! Keep moving — don't drop the sample!"
  },

  // =========================================================================
  // 4. 6 UNIQUE Dr. Voss Whistleblower Logs + 5 Voss Story Radio Beats
  // =========================================================================
  voss_log1: {
    url: 'assets/audio/vo/voss_log1.mp3',
    filter: 'radio',
    gain: 0.98,
    actor: 'voss',
    neuralVoice: 'en-GB-RyanNeural',
    text: 'Log one — Kestrel Command knows immunity is real! Our blood kills the pathogen cold — they sealed Ward Five to bury us!'
  },
  voss_log2: {
    url: 'assets/audio/vo/voss_log2.mp3',
    filter: 'radio',
    gain: 0.98,
    actor: 'voss',
    neuralVoice: 'en-GB-RyanNeural',
    text: 'Log two — that forearm flare trips Stage-Two scanners, yet brain scans stay clean! Every execution here was a false positive!'
  },
  voss_log3: {
    url: 'assets/audio/vo/voss_log3.mp3',
    filter: 'radio',
    gain: 0.98,
    actor: 'voss',
    neuralVoice: 'en-GB-RyanNeural',
    text: "Log three — Specimen-Zero wasn't a lab spill! Aegis shipped it alive by rail straight out of Sektor-Nine!"
  },
  voss_log4: {
    url: 'assets/audio/vo/voss_log4.mp3',
    filter: 'radio',
    gain: 0.98,
    actor: 'voss',
    neuralVoice: 'en-GB-RyanNeural',
    text: 'Log four — check the morgue override! Vance signed sterilization orders forty minutes before containment ever failed!'
  },
  voss_log5: {
    url: 'assets/audio/vo/voss_log5.mp3',
    filter: 'radio',
    gain: 0.98,
    actor: 'voss',
    neuralVoice: 'en-GB-RyanNeural',
    text: "Log five — dawn firebombing's already armed! Hit the Sektor-Nine uplink and broadcast my ledger before everything burns!"
  },
  voss_log6: {
    url: 'assets/audio/vo/voss_log6.mp3',
    filter: 'radio',
    gain: 0.98,
    actor: 'voss',
    neuralVoice: 'en-GB-RyanNeural',
    text: "Final transmission — never surrender to an Aegis clean-team! Throw flares into their lanes — let the swarms break Vance's line, and survive!"
  },
  voss_ch1: {
    url: 'assets/audio/vo/voss_ch1.mp3',
    filter: 'radio',
    gain: 1.0,
    actor: 'voss',
    neuralVoice: 'en-GB-RyanNeural',
    text: "Hey — can you hear me?! Listen — you're not infected! It's a false positive! Hack the Nurse Console, blow the East Gate — move!"
  },
  voss_ch2: {
    url: 'assets/audio/vo/voss_ch2.mp3',
    filter: 'radio',
    gain: 1.0,
    actor: 'voss',
    neuralVoice: 'en-GB-RyanNeural',
    text: 'Purge and the horde are tearing Sector Seven apart! Use the crossfire — fry the Yellow Zone relay and pull my Bio-Drive!'
  },
  voss_ch3: {
    url: 'assets/audio/vo/voss_ch3.mp3',
    filter: 'radio',
    gain: 1.0,
    actor: 'voss',
    neuralVoice: 'en-GB-RyanNeural',
    text: "Carrier wave locked! Hold that helipad thirty-five seconds — my ledger's flooding every open band!"
  },
  voss_vault_open: {
    url: 'assets/audio/vo/voss_vault_open.mp3',
    filter: 'radio',
    gain: 1.02,
    actor: 'voss',
    neuralVoice: 'en-GB-RyanNeural',
    text: 'Both jammers are slag — the Cold-Vault Safe in South Security is unlocked! Crack that vault and grab Catalyst Formula Zero-One before EVAC-09 drops!'
  },
  voss_fp01_secured: {
    url: 'assets/audio/vo/voss_fp01_secured.mp3',
    filter: 'radio',
    gain: 1.02,
    actor: 'voss',
    neuralVoice: 'en-GB-RyanNeural',
    text: "Formula Zero-One is in your hands — humanity's real cure! Sprint to the East Crane Helipad and light that extraction flare — now!"
  },

  // =========================================================================
  // 5. 6 Commander Vance ("The Warden") Villain Hijacks & Boss Lines
  // =========================================================================
  warden_spawn: {
    url: 'assets/audio/vo/warden_spawn.mp3',
    filter: 'radio',
    gain: 1.08,
    actor: 'warden',
    neuralVoice: 'en-US-ChristopherNeural',
    text: 'Directive Nine... terminate on sight! No witnesses leave alive!'
  },
  warden_overheat: {
    url: 'assets/audio/vo/warden_overheat.mp3',
    filter: 'radio',
    gain: 1.08,
    actor: 'warden',
    neuralVoice: 'en-US-ChristopherNeural',
    text: 'Armor breached — popping smoke! Hold your firing lanes!'
  },
  warden_reinforce: {
    url: 'assets/audio/vo/warden_reinforce.mp3',
    filter: 'radio',
    gain: 1.08,
    actor: 'warden',
    neuralVoice: 'en-US-ChristopherNeural',
    text: 'Containment is absolute. Purge Squad — converge and erase that target!'
  },
  warden_hijack_w5: {
    url: 'assets/audio/vo/warden_hijack_w5.mp3',
    filter: 'intercom',
    gain: 1.1,
    actor: 'warden',
    neuralVoice: 'en-US-ChristopherNeural',
    text: 'Triage failed, carrier... Purge Squad — breach Ward Five! Leave zero ash standing!'
  },
  warden_hijack_s7: {
    url: 'assets/audio/vo/warden_hijack_s7.mp3',
    filter: 'radio',
    gain: 1.1,
    actor: 'warden',
    neuralVoice: 'en-US-ChristopherNeural',
    text: 'Every tower in Sector Seven is locked on your heartbeat. Nowhere left to run!'
  },
  warden_final_taunt: {
    url: 'assets/audio/vo/warden_final_taunt.mp3',
    filter: 'radio',
    gain: 1.1,
    actor: 'warden',
    neuralVoice: 'en-US-ChristopherNeural',
    text: 'One jammer left? Come up to my crane pad — and die under the sky!'
  },

  // =========================================================================
  // 6. 6 Facility Aegis Intercom & Mode Alerts
  // =========================================================================
  aegis_ch1: {
    url: 'assets/audio/vo/aegis_ch1.mp3',
    filter: 'intercom',
    gain: 0.98,
    actor: 'aegis',
    neuralVoice: 'en-US-AriaNeural',
    text: 'Warning. Stage-Two flare detected. Directive Nine engaged — sealing Ward Five bulkheads.'
  },
  aegis_ch2: {
    url: 'assets/audio/vo/aegis_ch2.mp3',
    filter: 'radio',
    gain: 0.96,
    actor: 'purge',
    neuralVoice: 'en-US-SteffanNeural',
    text: 'Sweep-Two alert! Ward Five fugitive in Sector Seven — lock down the East Spur!'
  },
  aegis_ch3: {
    url: 'assets/audio/vo/aegis_ch3.mp3',
    filter: 'intercom',
    gain: 1.08,
    actor: 'warden',
    neuralVoice: 'en-US-ChristopherNeural',
    text: 'No carrier leaves Sektor-Nine alive. Hold both jammers till dawn firebombing!'
  },
  aegis_scanner_alert: {
    url: 'assets/audio/vo/aegis_scanner_alert.mp3',
    filter: 'intercom',
    gain: 0.98,
    actor: 'aegis',
    neuralVoice: 'en-US-AriaNeural',
    text: 'Alert — positive Stage-Two bio-signature. Sterilization team dispatched.'
  },
  aegis_gate_open: {
    url: 'assets/audio/vo/aegis_gate_open.mp3',
    filter: 'intercom',
    gain: 0.98,
    actor: 'aegis',
    neuralVoice: 'en-US-AriaNeural',
    text: 'Override accepted. East Transit Blast Gate unlocked — proceed immediately.'
  },
  aegis_blackout: {
    url: 'assets/audio/vo/aegis_blackout.mp3',
    filter: 'intercom',
    gain: 1.0,
    actor: 'aegis',
    neuralVoice: 'en-US-AriaNeural',
    text: 'Critical failure — sector power grid offline. Stalker containment breached — restore all three breakers.'
  },

  // =========================================================================
  // 7. 5 EVAC-09 Pilot & Branching Endings
  // =========================================================================
  pilot_inbound: {
    url: 'assets/audio/vo/pilot_inbound.mp3',
    filter: 'radio',
    gain: 1.02,
    actor: 'pilot',
    neuralVoice: 'en-US-BrianMultilingualNeural',
    text: "Evac-Zero-Nine sees your flare! Diving through smelter smoke now — hold forty-five seconds, I'm coming in hot!"
  },
  pilot_touchdown: {
    url: 'assets/audio/vo/pilot_touchdown.mp3',
    filter: 'radio',
    gain: 1.04,
    actor: 'pilot',
    neuralVoice: 'en-US-BrianMultilingualNeural',
    text: "Skids down on East Crane Pad — door's wide open! Sprint for the bird — move!"
  },
  ending_cold: {
    url: 'assets/audio/vo/ending_cold.mp3',
    filter: 'radio',
    gain: 1.02,
    actor: 'pilot',
    neuralVoice: 'en-US-BrianMultilingualNeural',
    text: "Hang on — pulling hard! Wheels up out of Sektor-Nine! You beat the firestorm — we're clear!"
  },
  ending_truth: {
    url: 'assets/audio/vo/ending_truth.mp3',
    filter: 'radio',
    gain: 1.02,
    actor: 'voss',
    neuralVoice: 'en-GB-RyanNeural',
    text: "One hundred percent — it's out! My immunity ledger just hit every global frequency! Directive Nine is dead!"
  },
  ending_scorched: {
    url: 'assets/audio/vo/ending_scorched.mp3',
    filter: 'radio',
    gain: 1.02,
    actor: 'pilot',
    neuralVoice: 'en-US-BrianMultilingualNeural',
    text: "Vance and Specimen-Zero — both down in the ash! Directive Nine's finished for good — welcome aboard Evac-Zero-Nine!"
  },

  // =========================================================================
  // 8. 8 Varied Purge Corps Trooper Combat Barks (Steffan + Connor mix)
  // =========================================================================
  purge_spot_player: {
    url: 'assets/audio/vo/purge_spot_player.mp3',
    filter: 'radio',
    gain: 0.92,
    actor: 'purge',
    neuralVoice: 'en-US-SteffanNeural',
    text: 'Contact! Positive carrier in the open — open fire!'
  },
  purge_spot_player_2: {
    url: 'assets/audio/vo/purge_spot_player_2.mp3',
    filter: 'radio',
    gain: 0.92,
    actor: 'purge',
    neuralVoice: 'en-IE-ConnorNeural',
    text: 'Visual on the escapee! Weapons free — light them up!'
  },
  purge_spot_infected: {
    url: 'assets/audio/vo/purge_spot_infected.mp3',
    filter: 'radio',
    gain: 0.92,
    actor: 'purge',
    neuralVoice: 'en-US-SteffanNeural',
    text: 'Infected swarm on our flank — burn them down!'
  },
  purge_spot_infected_2: {
    url: 'assets/audio/vo/purge_spot_infected_2.mp3',
    filter: 'radio',
    gain: 0.92,
    actor: 'purge',
    neuralVoice: 'en-IE-ConnorNeural',
    text: 'Bio-hostiles breaching the wire — hold the barricade!'
  },
  purge_flank: {
    url: 'assets/audio/vo/purge_flank.mp3',
    filter: 'radio',
    gain: 0.9,
    actor: 'purge',
    neuralVoice: 'en-US-SteffanNeural',
    text: 'Bounding up, flanking target — keep them pinned!'
  },
  purge_flank_2: {
    url: 'assets/audio/vo/purge_flank_2.mp3',
    filter: 'radio',
    gain: 0.9,
    actor: 'purge',
    neuralVoice: 'en-IE-ConnorNeural',
    text: 'Moving wide left — suppress that corner now!'
  },
  purge_reload: {
    url: 'assets/audio/vo/purge_reload.mp3',
    filter: 'radio',
    gain: 0.9,
    actor: 'purge',
    neuralVoice: 'en-US-SteffanNeural',
    text: 'Dry! Swapping mag, cover me!'
  },
  purge_man_down: {
    url: 'assets/audio/vo/purge_man_down.mp3',
    filter: 'radio',
    gain: 0.94,
    actor: 'purge',
    neuralVoice: 'en-IE-ConnorNeural',
    text: 'Trooper down! Return fire, push forward!'
  },

  // =========================================================================
  // 9. 5 Mode Announcer Stingers (Authoritative Clinical PA Announcer)
  // =========================================================================
  announcer_wave_clear: {
    url: 'assets/audio/vo/announcer_wave_clear.mp3',
    filter: 'intercom',
    gain: 1.0,
    actor: 'aegis',
    neuralVoice: 'en-US-AriaNeural',
    text: 'Wave cleared — reload fast, next assault inbound!'
  },
  announcer_frenzy: {
    url: 'assets/audio/vo/announcer_frenzy.mp3',
    filter: 'intercom',
    gain: 1.02,
    actor: 'aegis',
    neuralVoice: 'en-US-AriaNeural',
    text: 'Danger — Rabid Sprinter frenzy unleashed!'
  },
  announcer_boss_wave: {
    url: 'assets/audio/vo/announcer_boss_wave.mp3',
    filter: 'intercom',
    gain: 1.04,
    actor: 'aegis',
    neuralVoice: 'en-US-AriaNeural',
    text: 'Critical alert — apex boss signatures converging!'
  },
  announcer_overdrive: {
    url: 'assets/audio/vo/announcer_overdrive.mp3',
    filter: 'intercom',
    gain: 1.0,
    actor: 'aegis',
    neuralVoice: 'en-US-AriaNeural',
    text: 'Overdrive engaged — press the attack!'
  },
  announcer_flashpoint: {
    url: 'assets/audio/vo/announcer_flashpoint.mp3',
    filter: 'intercom',
    gain: 1.02,
    actor: 'aegis',
    neuralVoice: 'en-US-AriaNeural',
    text: 'Flashpoint live — hold the zone for heavy drops!'
  }
};

export const ALL_VOICE_CLIP_IDS: readonly VoiceClipId[] = Object.keys(VOICE_MANIFEST) as VoiceClipId[];

const CLIP_ID_ALIASES: Record<string, VoiceClipId> = {
  ending_cold_escape: 'ending_cold',
  ending_broadcast_truth: 'ending_truth',
  ending_scorched_earth: 'ending_scorched',
  cold_escape: 'ending_cold',
  broadcast_truth: 'ending_truth',
  scorched_earth: 'ending_scorched',
  warden_taunt: 'warden_spawn',
  breach_drop: 'cutscene_breach_voss',
  convoy_breakout: 'cutscene_convoy_voss',
  into_the_furnace: 'cutscene_foundry_warden',
  skyhook_extraction: 'cutscene_skyhook_pilot'
};

function normalizeVoiceText(raw: string): string {
  return raw
    .replace(/^\s*\[[^\]]+\]\s*/, '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, ' ')
    .trim();
}

// Precomputed normalized text lookup table (zero per-call allocation on manifest entries)
const NORMALIZED_ENTRIES: ReadonlyArray<{ id: VoiceClipId; norm: string }> = ALL_VOICE_CLIP_IDS.map((id) => ({
  id,
  norm: normalizeVoiceText(VOICE_MANIFEST[id].text)
}));

/**
 * Resolves an explicit clipId string (including common story ID aliases like `ending_cold_escape`)
 * to a valid canonical `VoiceClipId`, or `null` if unknown.
 */
export function resolveVoiceClipId(rawId?: string | null): VoiceClipId | null {
  if (!rawId) return null;
  const trimmed = rawId.trim().toLowerCase();
  if (trimmed in VOICE_MANIFEST) {
    return trimmed as VoiceClipId;
  }
  if (trimmed in CLIP_ID_ALIASES) {
    return CLIP_ID_ALIASES[trimmed];
  }
  return null;
}

/**
 * Matches an arbitrary spoken story/radio/bark text line (plus optional voice role)
 * to the closest canonical pre-baked Microsoft Edge Neural TTS `VoiceClipId`.
 */
export function matchVoiceClipId(text: string, role?: string): VoiceClipId | null {
  if (!text) return null;
  const rawUpper = text.toUpperCase();
  const norm = normalizeVoiceText(text);
  if (!norm) return null;

  // 1. Exact or high-confidence prefix/substring match against manifest scripts
  for (let i = 0; i < NORMALIZED_ENTRIES.length; i++) {
    const entry = NORMALIZED_ENTRIES[i];
    if (norm === entry.norm) {
      return entry.id;
    }
    if (norm.length >= 24 && (entry.norm.includes(norm) || norm.includes(entry.norm))) {
      return entry.id;
    }
    const prefixLen = Math.min(34, norm.length, entry.norm.length);
    if (prefixLen >= 22 && norm.slice(0, prefixLen) === entry.norm.slice(0, prefixLen)) {
      return entry.id;
    }
  }

  // 2. Dedicated Cutscene & Rescue Clip Matches
  if (norm.includes('morgue doors just blew') || norm.includes('stay low stay low')) {
    return 'cutscene_breach_voss';
  }
  if (norm.includes('blow that fuel barrel') || norm.includes('gate s green don t look back')) {
    return 'cutscene_convoy_voss';
  }
  if (norm.includes('still breathing') || norm.includes('burn everything that moves')) {
    return 'cutscene_foundry_warden';
  }
  if (norm.includes('cargo ramp s open') || norm.includes('whole pad s blowing')) {
    return 'cutscene_skyhook_pilot';
  }
  if (norm.includes('cracking car zero seven') || norm.includes('meet you at the foundry')) {
    return 'cutscene_rescue_clara';
  }

  // 3. Semantic match for dynamic story/radio/intercom/bark lines
  const r = (role ?? '').toLowerCase();
  const isPlayerRole =
    r === 'player_male' ||
    r === 'player_female' ||
    r === 'marcus' ||
    r === 'elena' ||
    r === 'leo' ||
    r === 'talia' ||
    r === 'jax' ||
    r === 'clara';

  // Direct survivor hint when role carries survivor id or callsign tag exists in text
  const survivorHint: SurvivorVoiceId | null =
    r === 'marcus' || rawUpper.includes('[ZERO]') || norm.includes('sergeant cole') || norm.includes('marcus')
      ? 'marcus'
      : r === 'elena' || rawUpper.includes('[SENTRY]') || norm.includes('elena') || norm.includes('m50 seal')
        ? 'elena'
        : r === 'leo' || rawUpper.includes('[GHOST]') || norm.includes('volkov') || norm.includes('ghost')
          ? 'leo'
          : r === 'talia' || rawUpper.includes('[DOC]') || norm.includes('talia') || norm.includes('dr lin')
            ? 'talia'
            : r === 'jax' || rawUpper.includes('[RHINO]') || norm.includes('okafor') || norm.includes('rhino')
              ? 'jax'
              : r === 'clara' || rawUpper.includes('[CATALYST]') || norm.includes('reyes') || norm.includes('clara')
                ? 'clara'
                : null;

  // Player survivor roles must NEVER fall back into an external radio actor's voice!
  if (isPlayerRole) {
    if (survivorHint) {
      if (norm.includes('nurse console') || norm.includes('ward 5') || norm.includes('ward five')) {
        return `${survivorHint}_ch1` as VoiceClipId;
      }
      if (norm.includes('switchyard') || norm.includes('relay') || norm.includes('freight')) {
        return `${survivorHint}_ch2` as VoiceClipId;
      }
      if (
        norm.includes('jammer') ||
        norm.includes('sektor 9') ||
        norm.includes('sektor nine') ||
        norm.includes('foundry') ||
        norm.includes('helipad')
      ) {
        return `${survivorHint}_ch3` as VoiceClipId;
      }
      if (norm.includes('gate') || norm.includes('blast door') || norm.includes('lockdown broken')) {
        return `${survivorHint}_breach` as VoiceClipId;
      }
      if (
        norm.includes('armor cracked') ||
        norm.includes('armor s cracked') ||
        norm.includes('bleeding') ||
        norm.includes('plates busted') ||
        norm.includes('plates shattered') ||
        norm.includes('need cover') ||
        norm.includes('vitals dropping') ||
        norm.includes('catalyst triage')
      ) {
        return `${survivorHint}_lowhp` as VoiceClipId;
      }
      return `${survivorHint}_stake` as VoiceClipId;
    }
    return null;
  }

  // Ending epilogues (personalized per survivor -> canonical ending audio!)
  if (
    norm.includes('erased sektor 9') ||
    norm.includes('escaped directive 9') ||
    norm.includes('slipped aboard evac 09') ||
    norm.includes('cryo drive against her chest') ||
    norm.includes('scarred eod rig aboard') ||
    norm.includes('escaped project false positive') ||
    norm.includes('climbing out of sektor 9') ||
    norm.includes('wheels up out of sektor 9') ||
    norm.includes('wheels up out of sektor nine') ||
    norm.includes('beat the firestorm') ||
    norm.includes('cold escape')
  ) {
    return 'ending_cold';
  }
  if (
    norm.includes('broadcast') ||
    norm.includes('transmitted dr voss') ||
    norm.includes('hotwired evac 09') ||
    norm.includes('whistleblower files flooded') ||
    norm.includes('first real vaccine protocol') ||
    norm.includes('transmission hit 100') ||
    norm.includes('upload one hundred percent') ||
    norm.includes('one hundred percent it s out') ||
    norm.includes('immunity proof broadcast')
  ) {
    return 'ending_truth';
  }
  if (
    norm.includes('scorched earth') ||
    norm.includes('smelting floor') ||
    norm.includes('confronted her brother') ||
    norm.includes('final arrows claimed both') ||
    norm.includes('neutralized both specimen 0') ||
    norm.includes('storm of buckshot') ||
    norm.includes('both down in the ash') ||
    norm.includes('both commander vance and specimen 0 are down') ||
    norm.includes('both specimen 0 and commander vance eliminated')
  ) {
    return 'ending_scorched';
  }

  // Unique Dr. Voss Whistleblower Logs (01..06 — checked BEFORE generic Voss / Vance / Aegis matches!)
  if (rawUpper.includes('LOG 06') || rawUpper.includes('LOG 6') || norm.includes('aegis clean team') || norm.includes('lure the infected')) {
    return 'voss_log6';
  }
  if (rawUpper.includes('LOG 05') || rawUpper.includes('LOG 5') || (norm.includes('ledger') && norm.includes('dawn'))) {
    return 'voss_log5';
  }
  if (
    rawUpper.includes('LOG 04') ||
    rawUpper.includes('LOG 4') ||
    norm.includes('sealed sterilization') ||
    norm.includes('morgue override') ||
    norm.includes('40 minutes before') ||
    norm.includes('forty minutes before')
  ) {
    return 'voss_log4';
  }
  if (
    rawUpper.includes('LOG 03') ||
    rawUpper.includes('LOG 3') ||
    norm.includes('specimen 0 wasn t') ||
    norm.includes('specimen zero wasn t') ||
    norm.includes('moved by rail') ||
    norm.includes('shipped it alive by rail') ||
    norm.includes('armored rail from sektor 9')
  ) {
    return 'voss_log3';
  }
  if (
    rawUpper.includes('LOG 02') ||
    rawUpper.includes('LOG 2') ||
    norm.includes('forearm capillary') ||
    norm.includes('forearm flare') ||
    norm.includes('neural tissue') ||
    norm.includes('brain scans stay clean')
  ) {
    return 'voss_log2';
  }
  if (
    rawUpper.includes('LOG 01') ||
    rawUpper.includes('LOG 1') ||
    norm.includes('kestrel command') ||
    norm.includes('asymptomatic immunity')
  ) {
    return 'voss_log1';
  }

  // Mode Announcer Stingers
  if (norm.includes('wave cleared') || norm.includes('next assault inbound') || norm.includes('next assault incoming')) {
    return 'announcer_wave_clear';
  }
  if (norm.includes('sprinter frenzy') || norm.includes('frenzy unleashed')) {
    return 'announcer_frenzy';
  }
  if (norm.includes('apex boss signatures') || norm.includes('boss wave')) {
    return 'announcer_boss_wave';
  }
  if (norm.includes('combat boost acquired') || norm.includes('overdrive engaged') || norm.includes('overdrive acquired')) {
    return 'announcer_overdrive';
  }
  if (norm.includes('contested flashpoint') || norm.includes('flashpoint live') || norm.includes('flashpoint online')) {
    return 'announcer_flashpoint';
  }

  // Commander Vance / Warden hijacks & taunts
  if (norm.includes('triage failed') || norm.includes('zero ash standing')) {
    return 'warden_hijack_w5';
  }
  if (norm.includes('railgun tower') || norm.includes('locked on your heartbeat') || norm.includes('heart tag') || norm.includes('nowhere left to run')) {
    return 'warden_hijack_s7';
  }
  if (norm.includes('one jammer left') || norm.includes('die under the sky')) {
    return 'warden_final_taunt';
  }
  if (norm.includes('no carrier leaves sektor 9') || norm.includes('no carrier leaves sektor nine')) {
    return 'aegis_ch3';
  }
  if (norm.includes('smoke deployed') || norm.includes('popping smoke') || norm.includes('armor breached') || norm.includes('armor compromised') || norm.includes('overheat')) {
    return 'warden_overheat';
  }
  if (norm.includes('converge on target') || norm.includes('converge and erase') || norm.includes('containment is absolute')) {
    return 'warden_reinforce';
  }
  if (
    norm.includes('no witnesses') ||
    norm.includes('directive 9 terminate') ||
    norm.includes('directive nine terminate') ||
    (norm.includes('commander vance') && (r === 'soldier' || r === 'warden' || rawUpper.includes('VANCE')))
  ) {
    return 'warden_spawn';
  }

  // Purge Corps tactical barks & radio intercepts
  if (norm.includes('sweep 2') || norm.includes('sweep two') || norm.includes('lone ward 5 escapee') || norm.includes('bio drive telemetry tripped')) {
    return 'aegis_ch2';
  }
  if (norm.includes('visual on the escapee') || norm.includes('weapons free')) {
    return 'purge_spot_player_2';
  }
  if (
    norm.includes('target sighted') ||
    norm.includes('positive carrier') ||
    norm.includes('hostile immune') ||
    norm.includes('bio scan positive') ||
    norm.includes('carrier in the open')
  ) {
    return 'purge_spot_player';
  }
  if (norm.includes('breaching the wire') || norm.includes('hold the barricade')) {
    return 'purge_spot_infected_2';
  }
  if (
    norm.includes('infected on our flank') ||
    norm.includes('infected swarm') ||
    norm.includes('swarm closing') ||
    norm.includes('infected contact') ||
    norm.includes('hostiles inbound')
  ) {
    return 'purge_spot_infected';
  }
  if (norm.includes('moving wide left') || norm.includes('suppress that corner')) {
    return 'purge_flank_2';
  }
  if (
    norm.includes('moving to cover') ||
    norm.includes('bounding up') ||
    norm.includes('flanking target') ||
    norm.includes('sweeping last known')
  ) {
    return 'purge_flank';
  }
  if (norm.includes('reloading') || norm.includes('swapping mag') || norm.includes('changing mag') || norm.includes('dry')) {
    return 'purge_reload';
  }
  if (norm.includes('trooper down') || norm.includes('man down') || norm.includes('squad member down')) {
    return 'purge_man_down';
  }

  // Aegis Intercom alerts & mode dispatches
  if (
    norm.includes('power grid failed') ||
    norm.includes('power grid offline') ||
    norm.includes('stalker containment') ||
    norm.includes('stalker pack containment') ||
    norm.includes('restore all three breakers') ||
    norm.includes('blackout')
  ) {
    return 'aegis_blackout';
  }
  if (norm.includes('attention ward 5') || norm.includes('capillary flare') || norm.includes('stage 2 flare') || norm.includes('stage two flare')) {
    return 'aegis_ch1';
  }
  if (
    norm.includes('gate') ||
    norm.includes('proceed to east') ||
    norm.includes('proceed immediately') ||
    norm.includes('advancing into') ||
    norm.includes('containment breach verified') ||
    norm.includes('power grid restored') ||
    norm.includes('override accepted') ||
    norm.includes('security override')
  ) {
    return 'aegis_gate_open';
  }
  if (
    norm.includes('stage 2') ||
    norm.includes('stage two') ||
    norm.includes('directive 9') ||
    norm.includes('directive nine') ||
    norm.includes('sterilization') ||
    norm.includes('nurse console override') ||
    norm.includes('breaker') ||
    norm.includes('specimen 0 phase 2') ||
    norm.includes('containment power grid')
  ) {
    return 'aegis_scanner_alert';
  }

  // Dr. Voss Radio Story Beats (Cold-Vault FP-01 checked before generic ch1..3!)
  if (norm.includes('formula zero one is in your hands') || norm.includes('fp 01') && norm.includes('real cure')) {
    return 'voss_fp01_secured';
  }
  if (norm.includes('cold vault') || norm.includes('south security is unlocked')) {
    return 'voss_vault_open';
  }
  if (norm.includes('carrier wave locked') || norm.includes('35 seconds') || norm.includes('thirty five seconds')) {
    return 'voss_ch3';
  }
  if (
    norm.includes('switchyard') ||
    norm.includes('yellow zone') ||
    norm.includes('bio scanner relay') ||
    norm.includes('bio drive') ||
    norm.includes('freight depot')
  ) {
    return 'voss_ch2';
  }
  if (
    norm.includes('encrypted frequency') ||
    norm.includes('encrypted channel') ||
    norm.includes('false positive') ||
    norm.includes('nurse console')
  ) {
    return 'voss_ch1';
  }

  // EVAC-09 Pilot
  if (norm.includes('skids down') || norm.includes('touching down') || norm.includes('touchdown')) {
    return 'pilot_touchdown';
  }
  if (
    norm.includes('flare') ||
    norm.includes('evac 09') ||
    norm.includes('evac zero nine') ||
    norm.includes('medevac') ||
    norm.includes('jammer') ||
    norm.includes('hover above') ||
    norm.includes('crane yard generator') ||
    norm.includes('45 seconds') ||
    norm.includes('forty five seconds')
  ) {
    return 'pilot_inbound';
  }

  // Role-level fallback ONLY for external radio channels (never confuse one survivor's voice with another!)
  if (r === 'aegis') return 'aegis_scanner_alert';
  if (r === 'soldier' || r === 'purge') return 'purge_spot_player';
  if (r === 'warden') return 'warden_spawn';
  if (r === 'voss') return 'voss_log1';
  if (r === 'pilot') return 'pilot_inbound';

  return null;
}
