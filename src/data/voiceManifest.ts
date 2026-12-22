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
  | 'announcer_flashpoint'
  // 10. 28 Open-World, 6-Biome, UH-60 & Mode Gritty Callouts (VO v3 — Gemini 3.8 TTS)
  | 'ow_lz_alpha'
  | 'ow_lz_echo'
  | 'ow_lz_valkyrie'
  | 'ow_lz_apex'
  | 'ow_lz_bravo'
  | 'ow_lz_whiskey'
  | 'heli_boarding'
  | 'heli_in_flight'
  | 'heli_hot_lz'
  | 'heli_skip_fastrope'
  | 'ow_contract_start'
  | 'ow_contract_clear'
  | 'ow_horde_roam'
  | 'ow_night_fall'
  | 'mode_open_world_start'
  | 'mode_story_brief'
  | 'mode_warzone_start'
  | 'mode_warzone_flashpoint_hot'
  | 'mode_warzone_contested'
  | 'mode_blackout_start'
  | 'mode_blackout_breaker_up'
  | 'mode_blackout_stalker'
  | 'mode_heist_start'
  | 'mode_heist_drive_pulled'
  | 'mode_heist_hvt_down'
  | 'mode_overdrive_start'
  | 'mode_overdrive_mutator'
  | 'mode_overdrive_exfil_open';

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
 * Complete typed manifest of all 122 studio-mastered gritty
 * Gemini 3.8 TTS MP3 voice clips across 11 distinct character voices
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
    gain: 1.05,
    actor: 'voss',
    neuralVoice: "Puck",
    text: "Hey! Down — stay low, stay low! Don't shoot, you're clean — it's a false positive! Morgue blast doors just blew wide open — weapons up, get off that floor now!"
  },
  cutscene_convoy_voss: {
    url: 'assets/audio/vo/cutscene_convoy_voss.mp3',
    filter: 'radio',
    gain: 1.05,
    actor: 'voss',
    neuralVoice: "Puck",
    text: "East Gate's green — stop looking back! Shoot that red fuel barrel, blow their barricade, and punch hard into Sector Seven! Go, go, move!"
  },
  cutscene_foundry_warden: {
    url: 'assets/audio/vo/cutscene_foundry_warden.mp3',
    filter: 'intercom',
    gain: 1.12,
    actor: 'warden',
    neuralVoice: "Algenib",
    text: "Still crawling... stubborn rat. Welcome to Sektor-Nine. Purge Squad — lock the cranes, light the furnaces, and burn every single thing that breathes."
  },
  cutscene_skyhook_pilot: {
    url: 'assets/audio/vo/cutscene_skyhook_pilot.mp3',
    filter: 'radio',
    gain: 1.08,
    actor: 'pilot',
    neuralVoice: "Enceladus",
    text: "Whole pad's going up — don't stop running! I'm skimming the flames, cargo ramp's wide open — jump! Damn it, jump now — I got you!"
  },
  cutscene_rescue_clara: {
    url: 'assets/audio/vo/cutscene_rescue_clara.mp3',
    filter: 'radio',
    gain: 1.05,
    actor: 'clara',
    neuralVoice: "Leda",
    text: "Crowbar held — thanks for cracking Car Zero-Seven! Vance dragged the cure registry straight down into Sektor-Nine. Reload fast — I'll meet you at the foundry!"
  },

  // =========================================================================
  // 1. 18 Survivor Chapter Intro Monologues
  // =========================================================================
  marcus_ch1: {
    url: 'assets/audio/vo/marcus_ch1.mp3',
    filter: 'room',
    gain: 1.03,
    actor: 'marcus',
    neuralVoice: "Fenrir",
    text: "Locked in Ward Five on a rigged blood scan... my own platoon left me to rot. Alright, Vance — pray this concrete holds me."
  },
  marcus_ch2: {
    url: 'assets/audio/vo/marcus_ch2.mp3',
    filter: 'clean',
    gain: 1.03,
    actor: 'marcus',
    neuralVoice: "Fenrir",
    text: "Sector Seven... Vance's private meat grinder. Good — let the horde chew his wire first. I'm taking that relay by force."
  },
  marcus_ch3: {
    url: 'assets/audio/vo/marcus_ch3.mp3',
    filter: 'clean',
    gain: 1.03,
    actor: 'marcus',
    neuralVoice: "Fenrir",
    text: "Sektor-Nine Foundry... steel, ash, and every body Vance buried. Two jammers left — then I settle this muzzle to muzzle."
  },
  elena_ch1: {
    url: 'assets/audio/vo/elena_ch1.mp3',
    filter: 'room',
    gain: 1.03,
    actor: 'elena',
    neuralVoice: "Kore",
    text: "My own brother vented Ward Five to erase me... bad call, Vance. Nurse Console first — then I tear your fortress down brick by brick."
  },
  elena_ch2: {
    url: 'assets/audio/vo/elena_ch2.mp3',
    filter: 'clean',
    gain: 1.03,
    actor: 'elena',
    neuralVoice: "Kore",
    text: "These rail yard locks still run on my cipher. Fry his scanner relay, rip the drive out — and punch straight through his kill lane."
  },
  elena_ch3: {
    url: 'assets/audio/vo/elena_ch3.mp3',
    filter: 'clean',
    gain: 1.03,
    actor: 'elena',
    neuralVoice: "Kore",
    text: "Those foundry jammers carry my brother's dirty signature. No bulkheads left to hide behind, Vance — I'm ending you on that crane pad."
  },
  leo_ch1: {
    url: 'assets/audio/vo/leo_ch1.mp3',
    filter: 'room',
    gain: 1.02,
    actor: 'leo',
    neuralVoice: "Orus",
    text: "Tagged Stage-Two and dumped in the dark with the dead... big mistake. Quiet breath. Broadhead flies first."
  },
  leo_ch2: {
    url: 'assets/audio/vo/leo_ch2.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'leo',
    neuralVoice: "Orus",
    text: "Rifles on the steel towers... rabid packs in the freight lanes. Cut the relay, pull the drive — fade back into the smoke."
  },
  leo_ch3: {
    url: 'assets/audio/vo/leo_ch3.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'leo',
    neuralVoice: "Orus",
    text: "High iron, howling turbines, nowhere for a coward to hide... good thing ghosts own the catwalks."
  },
  talia_ch1: {
    url: 'assets/audio/vo/talia_ch1.mp3',
    filter: 'room',
    gain: 1.03,
    actor: 'talia',
    neuralVoice: "Aoede",
    text: "Wait — no, look at the platelets! That's immunity, not necrosis! Breach the Nurse Console — I won't let them burn the only cure in Ward Five!"
  },
  talia_ch2: {
    url: 'assets/audio/vo/talia_ch2.mp3',
    filter: 'clean',
    gain: 1.03,
    actor: 'talia',
    neuralVoice: "Aoede",
    text: "Voss stashed the raw Bio-Drive in the Freight Depot — kill their scanner relay and pull that blood ledger out intact!"
  },
  talia_ch3: {
    url: 'assets/audio/vo/talia_ch3.mp3',
    filter: 'clean',
    gain: 1.03,
    actor: 'talia',
    neuralVoice: "Aoede",
    text: "Sektor-Nine's ovens cooked Specimen-Zero... smash both jammers so Evac-Zero-Nine gets this cure airborne before the firebombing!"
  },
  jax_ch1: {
    url: 'assets/audio/vo/jax_ch1.mp3',
    filter: 'room',
    gain: 1.06,
    actor: 'jax',
    neuralVoice: "Charon",
    text: "Hah! Welded me inside with ceramic plates and a twelve-gauge?! Dumbest order Vance ever signed — I'm blowing that East Gate off the hinges!"
  },
  jax_ch2: {
    url: 'assets/audio/vo/jax_ch2.mp3',
    filter: 'clean',
    gain: 1.06,
    actor: 'jax',
    neuralVoice: "Charon",
    text: "Purge sandbags and screaming packs?! Pitch a road flare right between 'em — then bulldoze the whole damn switchyard!"
  },
  jax_ch3: {
    url: 'assets/audio/vo/jax_ch3.mp3',
    filter: 'clean',
    gain: 1.06,
    actor: 'jax',
    neuralVoice: "Charon",
    text: "Fuel drums, rotting steel, and Vance waiting up on that pad... hell yes. Let's tear those jammers down loud!"
  },
  clara_ch1: {
    url: 'assets/audio/vo/clara_ch1.mp3',
    filter: 'room',
    gain: 1.03,
    actor: 'clara',
    neuralVoice: "Leda",
    text: "These manifests are butchered — our antibodies aren't necrosis! Rip the Nurse Console open, take the proof, and shoot our way out of Ward Five!"
  },
  clara_ch2: {
    url: 'assets/audio/vo/clara_ch2.mp3',
    filter: 'clean',
    gain: 1.03,
    actor: 'clara',
    neuralVoice: "Leda",
    text: "Armored boxcars, sniper towers, and Voss's drive buried in the depot... burn their scanner relay — we pull that manifest alive."
  },
  clara_ch3: {
    url: 'assets/audio/vo/clara_ch3.mp3',
    filter: 'clean',
    gain: 1.03,
    actor: 'clara',
    neuralVoice: "Leda",
    text: "Sektor-Nine's cold-vault holds Catalyst Formula Zero-One. Break both catwalk jammers — then I cut Directive Nine right out of Vance."
  },

  // =========================================================================
  // 2. 6 Survivor Personal Stakes Mid-Mission Monologues
  // =========================================================================
  marcus_stake: {
    url: 'assets/audio/vo/marcus_stake.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'marcus',
    neuralVoice: "Fenrir",
    text: "My own squad carries kill orders on my dog tags. I'm not bleeding out in the mud for Vance's lie — watch the flanks!"
  },
  elena_stake: {
    url: 'assets/audio/vo/elena_stake.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'elena',
    neuralVoice: "Kore",
    text: "Vance signed every seal himself... nobody's pulling us out of this ditch. Stay off the Spitter pools and keep your muzzle up!"
  },
  leo_stake: {
    url: 'assets/audio/vo/leo_stake.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'leo',
    neuralVoice: "Orus",
    text: "Solo hunt. Keep off the lit rails. Clean bow kills drop 'em silent — one wild shot wakes every Sprinter in the yard."
  },
  talia_stake: {
    url: 'assets/audio/vo/talia_stake.mp3',
    filter: 'clean',
    gain: 1.03,
    actor: 'talia',
    neuralVoice: "Aoede",
    text: "Fourteen immune patients shot in the trench last night! My flare keeps tripping their scanners — stop standing still, move!"
  },
  jax_stake: {
    url: 'assets/audio/vo/jax_stake.mp3',
    filter: 'clean',
    gain: 1.05,
    actor: 'jax',
    neuralVoice: "Charon",
    text: "No backup, no mercy! Clock those Purge perches — chuck a flare beneath their sandbags and let the dead do the breaching!"
  },
  clara_stake: {
    url: 'assets/audio/vo/clara_stake.mp3',
    filter: 'clean',
    gain: 1.03,
    actor: 'clara',
    neuralVoice: "Leda",
    text: "Vance torched the clinical registry to bury Formula Zero-One. Triage stims hot — crowbar out, eyes forward, keep breathing!"
  },

  // =========================================================================
  // 3. 24 Dynamic Survivor Combat Callouts (6 Survivors x 4 Callout Kinds)
  // =========================================================================
  marcus_killstreak: {
    url: 'assets/audio/vo/marcus_killstreak.mp3',
    filter: 'clean',
    gain: 1.03,
    actor: 'marcus',
    neuralVoice: "Fenrir",
    text: "Five down! Reload — keep pushing that line!"
  },
  marcus_boss: {
    url: 'assets/audio/vo/marcus_boss.mp3',
    filter: 'clean',
    gain: 1.05,
    actor: 'marcus',
    neuralVoice: "Fenrir",
    text: "Vance! Specimen-Zero! Right here — come get some!"
  },
  marcus_lowhp: {
    url: 'assets/audio/vo/marcus_lowhp.mp3',
    filter: 'clean',
    gain: 1.03,
    actor: 'marcus',
    neuralVoice: "Fenrir",
    text: "Gah — plates cracked! Get to cover, stay on your feet!"
  },
  marcus_breach: {
    url: 'assets/audio/vo/marcus_breach.mp3',
    filter: 'clean',
    gain: 1.03,
    actor: 'marcus',
    neuralVoice: "Fenrir",
    text: "Gate's open! Hard push — punch through now!"
  },

  elena_killstreak: {
    url: 'assets/audio/vo/elena_killstreak.mp3',
    filter: 'clean',
    gain: 1.03,
    actor: 'elena',
    neuralVoice: "Kore",
    text: "Five dropped! Keep the corridor bleeding — next!"
  },
  elena_boss: {
    url: 'assets/audio/vo/elena_boss.mp3',
    filter: 'clean',
    gain: 1.05,
    actor: 'elena',
    neuralVoice: "Kore",
    text: "Hey Vance! You locked the wrong damn sister in here!"
  },
  elena_lowhp: {
    url: 'assets/audio/vo/elena_lowhp.mp3',
    filter: 'clean',
    gain: 1.03,
    actor: 'elena',
    neuralVoice: "Kore",
    text: "Mask seal's tearing — I'm hit! Need hard cover now!"
  },
  elena_breach: {
    url: 'assets/audio/vo/elena_breach.mp3',
    filter: 'clean',
    gain: 1.03,
    actor: 'elena',
    neuralVoice: "Kore",
    text: "Blast doors broke! Push east before they seal it!"
  },

  leo_killstreak: {
    url: 'assets/audio/vo/leo_killstreak.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'leo',
    neuralVoice: "Orus",
    text: "Five silent drops. Stay in the mud."
  },
  leo_boss: {
    url: 'assets/audio/vo/leo_boss.mp3',
    filter: 'clean',
    gain: 1.04,
    actor: 'leo',
    neuralVoice: "Orus",
    text: "Huge monster... bigger throat to split."
  },
  leo_lowhp: {
    url: 'assets/audio/vo/leo_lowhp.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'leo',
    neuralVoice: "Orus",
    text: "Torn open — bleeding bad... fall back into darkness."
  },
  leo_breach: {
    url: 'assets/audio/vo/leo_breach.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'leo',
    neuralVoice: "Orus",
    text: "Door's cracked. Moving low — slip straight through."
  },

  talia_killstreak: {
    url: 'assets/audio/vo/talia_killstreak.mp3',
    filter: 'clean',
    gain: 1.03,
    actor: 'talia',
    neuralVoice: "Aoede",
    text: "All five down! Don't freeze — keep breathing, keep shooting!"
  },
  talia_boss: {
    url: 'assets/audio/vo/talia_boss.mp3',
    filter: 'clean',
    gain: 1.05,
    actor: 'talia',
    neuralVoice: "Aoede",
    text: "Apex bio-mass incoming — shred the exposed tissue!"
  },
  talia_lowhp: {
    url: 'assets/audio/vo/talia_lowhp.mp3',
    filter: 'clean',
    gain: 1.03,
    actor: 'talia',
    neuralVoice: "Aoede",
    text: "Vision's blurring — antigen spiking! Need a trauma patch now!"
  },
  talia_breach: {
    url: 'assets/audio/vo/talia_breach.mp3',
    filter: 'clean',
    gain: 1.03,
    actor: 'talia',
    neuralVoice: "Aoede",
    text: "Lockdown broke! Grab the drive and run!"
  },

  jax_killstreak: {
    url: 'assets/audio/vo/jax_killstreak.mp3',
    filter: 'clean',
    gain: 1.06,
    actor: 'jax',
    neuralVoice: "Charon",
    text: "Hah! That's how Rhino clears a damn hallway!"
  },
  jax_boss: {
    url: 'assets/audio/vo/jax_boss.mp3',
    filter: 'clean',
    gain: 1.06,
    actor: 'jax',
    neuralVoice: "Charon",
    text: "Send the big uglies! Just more bone to crack!"
  },
  jax_lowhp: {
    url: 'assets/audio/vo/jax_lowhp.mp3',
    filter: 'clean',
    gain: 1.05,
    actor: 'jax',
    neuralVoice: "Charon",
    text: "Armor's shredded — ain't dropped me yet!"
  },
  jax_breach: {
    url: 'assets/audio/vo/jax_breach.mp3',
    filter: 'clean',
    gain: 1.06,
    actor: 'jax',
    neuralVoice: "Charon",
    text: "Blast gate's wide open — stomp 'em flat!"
  },

  clara_killstreak: {
    url: 'assets/audio/vo/clara_killstreak.mp3',
    filter: 'clean',
    gain: 1.03,
    actor: 'clara',
    neuralVoice: "Leda",
    text: "Five down — clean cuts! Keep moving!"
  },
  clara_boss: {
    url: 'assets/audio/vo/clara_boss.mp3',
    filter: 'clean',
    gain: 1.05,
    actor: 'clara',
    neuralVoice: "Leda",
    text: "Vance! Specimen-Zero — your butchered lie dies right here!"
  },
  clara_lowhp: {
    url: 'assets/audio/vo/clara_lowhp.mp3',
    filter: 'clean',
    gain: 1.03,
    actor: 'clara',
    neuralVoice: "Leda",
    text: "Pulse crashing — slamming Catalyst triage now!"
  },
  clara_breach: {
    url: 'assets/audio/vo/clara_breach.mp3',
    filter: 'clean',
    gain: 1.03,
    actor: 'clara',
    neuralVoice: "Leda",
    text: "Door's blown! Guard that sample and move!"
  },

  // =========================================================================
  // 4. 6 UNIQUE Dr. Voss Whistleblower Logs + 5 Voss Story Radio Beats
  // =========================================================================
  voss_log1: {
    url: 'assets/audio/vo/voss_log1.mp3',
    filter: 'radio',
    gain: 1.0,
    actor: 'voss',
    neuralVoice: "Puck",
    text: "Log one — Kestrel Command knows immunity is real! Our blood kills the virus cold — they locked Ward Five to put a bullet in every witness!"
  },
  voss_log2: {
    url: 'assets/audio/vo/voss_log2.mp3',
    filter: 'radio',
    gain: 1.0,
    actor: 'voss',
    neuralVoice: "Puck",
    text: "Log two — that capillary flare trips Stage-Two scanners, yet brain tissue stays spotless! Every execution down here was a damned false positive!"
  },
  voss_log3: {
    url: 'assets/audio/vo/voss_log3.mp3',
    filter: 'radio',
    gain: 1.0,
    actor: 'voss',
    neuralVoice: "Puck",
    text: "Log three — Specimen-Zero wasn't a lab leak! Aegis crated it alive and ran it by armored rail straight out of Sektor-Nine!"
  },
  voss_log4: {
    url: 'assets/audio/vo/voss_log4.mp3',
    filter: 'radio',
    gain: 1.0,
    actor: 'voss',
    neuralVoice: "Puck",
    text: "Log four — pull the morgue override log! Vance signed sterilization forty minutes before a single bulkhead even failed!"
  },
  voss_log5: {
    url: 'assets/audio/vo/voss_log5.mp3',
    filter: 'radio',
    gain: 1.0,
    actor: 'voss',
    neuralVoice: "Puck",
    text: "Log five — dawn firebombing's already armed on the ridge! Hit the Sektor-Nine uplink and dump my ledger across every band before we turn to ash!"
  },
  voss_log6: {
    url: 'assets/audio/vo/voss_log6.mp3',
    filter: 'radio',
    gain: 1.0,
    actor: 'voss',
    neuralVoice: "Puck",
    text: "Final transmission — never kneel to an Aegis clean-team! Toss flares into their firing lanes, let the swarms break Vance's line — and stay alive!"
  },
  voss_ch1: {
    url: 'assets/audio/vo/voss_ch1.mp3',
    filter: 'radio',
    gain: 1.02,
    actor: 'voss',
    neuralVoice: "Puck",
    text: "Hey — can you hear me?! Listen — you're not turning! It's a false positive! Hack the Nurse Console, blow the East Gate, and haul out!"
  },
  voss_ch2: {
    url: 'assets/audio/vo/voss_ch2.mp3',
    filter: 'radio',
    gain: 1.02,
    actor: 'voss',
    neuralVoice: "Puck",
    text: "Purge and the horde are tearing Sector Seven to shreds! Use the crossfire — fry the Yellow Zone relay and pull my Bio-Drive out!"
  },
  voss_ch3: {
    url: 'assets/audio/vo/voss_ch3.mp3',
    filter: 'radio',
    gain: 1.02,
    actor: 'voss',
    neuralVoice: "Puck",
    text: "Carrier wave locked! Hold that crane helipad thirty-five seconds — my ledger's flooding every open frequency on the coast!"
  },
  voss_vault_open: {
    url: 'assets/audio/vo/voss_vault_open.mp3',
    filter: 'radio',
    gain: 1.03,
    actor: 'voss',
    neuralVoice: "Puck",
    text: "Both jammers are slag — South Security's Cold-Vault just popped! Grab Catalyst Formula Zero-One before Evac-Zero-Nine drops in!"
  },
  voss_fp01_secured: {
    url: 'assets/audio/vo/voss_fp01_secured.mp3',
    filter: 'radio',
    gain: 1.03,
    actor: 'voss',
    neuralVoice: "Puck",
    text: "You've got Formula Zero-One — the real cure! Sprint straight for East Crane Pad and pop that extraction flare right now!"
  },

  // =========================================================================
  // 5. 6 Commander Vance ("The Warden") Villain Hijacks & Boss Lines
  // =========================================================================
  warden_spawn: {
    url: 'assets/audio/vo/warden_spawn.mp3',
    filter: 'radio',
    gain: 1.08,
    actor: 'warden',
    neuralVoice: "Algenib",
    text: "Directive Nine is live... execute on sight! No immune rats crawl out of New Meridian alive!"
  },
  warden_overheat: {
    url: 'assets/audio/vo/warden_overheat.mp3',
    filter: 'radio',
    gain: 1.08,
    actor: 'warden',
    neuralVoice: "Algenib",
    text: "Plate's cracked — popping smoke! Purge Squad, lock those firing lanes before I shoot you myself!"
  },
  warden_reinforce: {
    url: 'assets/audio/vo/warden_reinforce.mp3',
    filter: 'radio',
    gain: 1.08,
    actor: 'warden',
    neuralVoice: "Algenib",
    text: "Containment is absolute. Every squad — collapse on that beacon and erase that target!"
  },
  warden_hijack_w5: {
    url: 'assets/audio/vo/warden_hijack_w5.mp3',
    filter: 'intercom',
    gain: 1.1,
    actor: 'warden',
    neuralVoice: "Algenib",
    text: "Triage failed, carrier... Purge Squad, breach Ward Five! Leave nothing breathing in the hallway!"
  },
  warden_hijack_s7: {
    url: 'assets/audio/vo/warden_hijack_s7.mp3',
    filter: 'radio',
    gain: 1.1,
    actor: 'warden',
    neuralVoice: "Algenib",
    text: "Every sniper tower in Sector Seven is sighted on your pulse. Keep running — makes my riflemen smile."
  },
  warden_final_taunt: {
    url: 'assets/audio/vo/warden_final_taunt.mp3',
    filter: 'radio',
    gain: 1.1,
    actor: 'warden',
    neuralVoice: "Algenib",
    text: "One jammer left? Drag yourself up to my crane pad — and bleed out beneath the floodlights!"
  },

  // =========================================================================
  // 6. 6 Facility Aegis Intercom & Mode Alerts
  // =========================================================================
  aegis_ch1: {
    url: 'assets/audio/vo/aegis_ch1.mp3',
    filter: 'intercom',
    gain: 1.0,
    actor: 'aegis',
    neuralVoice: "Gacrux",
    text: "Warning. Stage-Two flare confirmed. Directive Nine active — sealing Ward Five bulkheads for sterilization."
  },
  aegis_ch2: {
    url: 'assets/audio/vo/aegis_ch2.mp3',
    filter: 'radio',
    gain: 0.98,
    actor: 'purge',
    neuralVoice: "Umbriel",
    text: "Sweep-Two alert! Ward Five runner just crossed into Sector Seven — seal the East Spur and shoot to kill!"
  },
  aegis_ch3: {
    url: 'assets/audio/vo/aegis_ch3.mp3',
    filter: 'intercom',
    gain: 1.08,
    actor: 'warden',
    neuralVoice: "Algenib",
    text: "Zero survivors leave Sektor-Nine. Hold both jammers until dawn firebombing wipes this port clean."
  },
  aegis_scanner_alert: {
    url: 'assets/audio/vo/aegis_scanner_alert.mp3',
    filter: 'intercom',
    gain: 1.0,
    actor: 'aegis',
    neuralVoice: "Gacrux",
    text: "Alert. Positive Stage-Two bio-signature. Armed sterilization team dispatched to sector."
  },
  aegis_gate_open: {
    url: 'assets/audio/vo/aegis_gate_open.mp3',
    filter: 'intercom',
    gain: 1.0,
    actor: 'aegis',
    neuralVoice: "Gacrux",
    text: "Security override accepted. East Transit Blast Gate unlocked. Clear the threshold immediately."
  },
  aegis_blackout: {
    url: 'assets/audio/vo/aegis_blackout.mp3',
    filter: 'intercom',
    gain: 1.02,
    actor: 'aegis',
    neuralVoice: "Gacrux",
    text: "Critical failure. Sector power grid offline. Stalker cages breached. Restore all three breakers immediately."
  },

  // =========================================================================
  // 7. 5 EVAC-09 Pilot & Branching Endings
  // =========================================================================
  pilot_inbound: {
    url: 'assets/audio/vo/pilot_inbound.mp3',
    filter: 'radio',
    gain: 1.04,
    actor: 'pilot',
    neuralVoice: "Enceladus",
    text: "Evac-Zero-Nine has eyes on your smoke! Banking hard through smelter ash — hold forty-five seconds, coming in hot!"
  },
  pilot_touchdown: {
    url: 'assets/audio/vo/pilot_touchdown.mp3',
    filter: 'radio',
    gain: 1.06,
    actor: 'pilot',
    neuralVoice: "Enceladus",
    text: "Skids down on East Crane Pad — door gun's hot, ramp is open! Sprint for the bird, move, move!"
  },
  ending_cold: {
    url: 'assets/audio/vo/ending_cold.mp3',
    filter: 'radio',
    gain: 1.04,
    actor: 'pilot',
    neuralVoice: "Enceladus",
    text: "Strap in — pulling full collective! Wheels clear of Sektor-Nine! You beat the firestorm... we're out of that hell!"
  },
  ending_truth: {
    url: 'assets/audio/vo/ending_truth.mp3',
    filter: 'radio',
    gain: 1.04,
    actor: 'voss',
    neuralVoice: "Puck",
    text: "One hundred percent — it broke out! My immunity ledger just slammed every global channel! Directive Nine is dead in the water!"
  },
  ending_scorched: {
    url: 'assets/audio/vo/ending_scorched.mp3',
    filter: 'radio',
    gain: 1.04,
    actor: 'pilot',
    neuralVoice: "Enceladus",
    text: "Vance and Specimen-Zero — both burning in the ash below! Directive Nine ends tonight. Welcome aboard Evac-Zero-Nine!"
  },

  // =========================================================================
  // 8. 8 Varied Purge Corps Trooper Combat Barks (Steffan + Connor mix)
  // =========================================================================
  purge_spot_player: {
    url: 'assets/audio/vo/purge_spot_player.mp3',
    filter: 'radio',
    gain: 0.96,
    actor: 'purge',
    neuralVoice: "Umbriel",
    text: "Contact! Carrier in the open — light 'em up!"
  },
  purge_spot_player_2: {
    url: 'assets/audio/vo/purge_spot_player_2.mp3',
    filter: 'radio',
    gain: 0.96,
    actor: 'purge',
    neuralVoice: "Iapetus",
    text: "Eyes on the runner! Weapons free — put 'em down!"
  },
  purge_spot_infected: {
    url: 'assets/audio/vo/purge_spot_infected.mp3',
    filter: 'radio',
    gain: 0.96,
    actor: 'purge',
    neuralVoice: "Umbriel",
    text: "Swarm on our flank — burn those dead down!"
  },
  purge_spot_infected_2: {
    url: 'assets/audio/vo/purge_spot_infected_2.mp3',
    filter: 'radio',
    gain: 0.96,
    actor: 'purge',
    neuralVoice: "Iapetus",
    text: "Dead heads breaching the wire — hold that sandbag line!"
  },
  purge_flank: {
    url: 'assets/audio/vo/purge_flank.mp3',
    filter: 'radio',
    gain: 0.94,
    actor: 'purge',
    neuralVoice: "Umbriel",
    text: "Bounding hard — flanking right, keep 'em pinned!"
  },
  purge_flank_2: {
    url: 'assets/audio/vo/purge_flank_2.mp3',
    filter: 'radio',
    gain: 0.94,
    actor: 'purge',
    neuralVoice: "Iapetus",
    text: "Pushing wide left — suppress that corner right now!"
  },
  purge_reload: {
    url: 'assets/audio/vo/purge_reload.mp3',
    filter: 'radio',
    gain: 0.94,
    actor: 'purge',
    neuralVoice: "Umbriel",
    text: "Bolt locked dry! Swapping mag — cover me!"
  },
  purge_man_down: {
    url: 'assets/audio/vo/purge_man_down.mp3',
    filter: 'radio',
    gain: 0.96,
    actor: 'purge',
    neuralVoice: "Iapetus",
    text: "Trooper down! Return fire — crush that angle!"
  },

  // =========================================================================
  // 9. 5 Mode Announcer Stingers (Authoritative Clinical PA Announcer)
  // =========================================================================
  announcer_wave_clear: {
    url: 'assets/audio/vo/announcer_wave_clear.mp3',
    filter: 'intercom',
    gain: 1.0,
    actor: 'aegis',
    neuralVoice: "Gacrux",
    text: "Wave cleared. Reload and patch up — next assault breaches in seconds."
  },
  announcer_frenzy: {
    url: 'assets/audio/vo/announcer_frenzy.mp3',
    filter: 'intercom',
    gain: 1.03,
    actor: 'aegis',
    neuralVoice: "Gacrux",
    text: "Danger. Rabid Sprinter frenzy unleashed. Brace perimeter."
  },
  announcer_boss_wave: {
    url: 'assets/audio/vo/announcer_boss_wave.mp3',
    filter: 'intercom',
    gain: 1.05,
    actor: 'aegis',
    neuralVoice: "Gacrux",
    text: "Critical alert. Apex bio-mass signatures converging on your position."
  },
  announcer_overdrive: {
    url: 'assets/audio/vo/announcer_overdrive.mp3',
    filter: 'intercom',
    gain: 1.0,
    actor: 'aegis',
    neuralVoice: "Gacrux",
    text: "Overdrive live. Safeties off — press the slaughter."
  },
  announcer_flashpoint: {
    url: 'assets/audio/vo/announcer_flashpoint.mp3',
    filter: 'intercom',
    gain: 1.02,
    actor: 'aegis',
    neuralVoice: "Gacrux",
    text: "Flashpoint active. Take and hold that zone for heavy ordnance."
  },

  // =========================================================================
  // 10. 28 Open-World, 6-Biome, UH-60 & Mode Gritty Callouts (VO v3)
  // =========================================================================
  ow_lz_alpha: {
    url: 'assets/audio/vo/ow_lz_alpha.mp3',
    filter: 'radio',
    gain: 1.04,
    actor: 'pilot',
    neuralVoice: "Enceladus",
    text: "Touching LZ Alpha — Command FOB Vanguard, forty-eight meters above the rot. Gear up, dead zone starts at the razor wire."
  },
  ow_lz_echo: {
    url: 'assets/audio/vo/ow_lz_echo.mp3',
    filter: 'radio',
    gain: 1.04,
    actor: 'pilot',
    neuralVoice: "Enceladus",
    text: "LZ Echo — Northern Timber Camp! Watch the tree line, packs stalk those logging sheds at dusk. Boots down!"
  },
  ow_lz_valkyrie: {
    url: 'assets/audio/vo/ow_lz_valkyrie.mp3',
    filter: 'radio',
    gain: 1.04,
    actor: 'pilot',
    neuralVoice: "Enceladus",
    text: "LZ Valkyrie — Flooded River Valley! Steel spans are slick and crawling with Spitters — stay tight on the bridge deck!"
  },
  ow_lz_apex: {
    url: 'assets/audio/vo/ow_lz_apex.mp3',
    filter: 'radio',
    gain: 1.04,
    actor: 'pilot',
    neuralVoice: "Enceladus",
    text: "LZ Apex — Ward Five Hospital! That's the morgue that tried to bury you — watch the corridors and check your corners!"
  },
  ow_lz_bravo: {
    url: 'assets/audio/vo/ow_lz_bravo.mp3',
    filter: 'radio',
    gain: 1.04,
    actor: 'pilot',
    neuralVoice: "Enceladus",
    text: "LZ Bravo — Sector Seven Rail Yard! Purge snipers own the switchyard towers — keep low behind the armored boxcars!"
  },
  ow_lz_whiskey: {
    url: 'assets/audio/vo/ow_lz_whiskey.mp3',
    filter: 'radio',
    gain: 1.04,
    actor: 'pilot',
    neuralVoice: "Enceladus",
    text: "LZ Whiskey — Sektor-Nine Coastal Port! Smelters are hot, cranes are rigged — Vance owns every yard of steel down there!"
  },
  heli_boarding: {
    url: 'assets/audio/vo/heli_boarding.mp3',
    filter: 'radio',
    gain: 1.05,
    actor: 'pilot',
    neuralVoice: "Enceladus",
    text: "Ramp's down, turbine's screaming — strap in hard! Lock your rifle before I yank us off this dirt!"
  },
  heli_in_flight: {
    url: 'assets/audio/vo/heli_in_flight.mp3',
    filter: 'radio',
    gain: 1.03,
    actor: 'pilot',
    neuralVoice: "Enceladus",
    text: "En route over New Meridian — crossing dead valley now. Stay on the minigun till we hit marker smoke."
  },
  heli_hot_lz: {
    url: 'assets/audio/vo/heli_hot_lz.mp3',
    filter: 'radio',
    gain: 1.07,
    actor: 'pilot',
    neuralVoice: "Enceladus",
    text: "Taking fire, taking fire — LZ is red hot! Sparks off the belly — clear those roofs right now or we eat dirt!"
  },
  heli_skip_fastrope: {
    url: 'assets/audio/vo/heli_skip_fastrope.mp3',
    filter: 'radio',
    gain: 1.06,
    actor: 'pilot',
    neuralVoice: "Enceladus",
    text: "No time to flare — kicking fast-ropes! Drop, drop, drop! Clear my skids — moving out!"
  },
  ow_contract_start: {
    url: 'assets/audio/vo/ow_contract_start.mp3',
    filter: 'radio',
    gain: 1.02,
    actor: 'voss',
    neuralVoice: "Puck",
    text: "Live contract on your map — hit that marker hard before Purge scrubs the site clean! Get in, grab the Intel, stay sharp!"
  },
  ow_contract_clear: {
    url: 'assets/audio/vo/ow_contract_clear.mp3',
    filter: 'radio',
    gain: 1.02,
    actor: 'voss',
    neuralVoice: "Puck",
    text: "Target locked and scrubbed — clean work! Bank that supply drop fast before the noise drags half the sector onto your boots!"
  },
  ow_horde_roam: {
    url: 'assets/audio/vo/ow_horde_roam.mp3',
    filter: 'radio',
    gain: 0.98,
    actor: 'purge',
    neuralVoice: "Iapetus",
    text: "All squads — massive roving horde crossing the flood road! They're tearing through our checkpoints — stay off open asphalt!"
  },
  ow_night_fall: {
    url: 'assets/audio/vo/ow_night_fall.mp3',
    filter: 'intercom',
    gain: 1.02,
    actor: 'aegis',
    neuralVoice: "Gacrux",
    text: "Advisory. Solar dusk confirmed across New Meridian. Thermal activity spiking. Stalker packs leaving cover."
  },
  mode_open_world_start: {
    url: 'assets/audio/vo/mode_open_world_start.mp3',
    filter: 'radio',
    gain: 1.03,
    actor: 'voss',
    neuralVoice: "Puck",
    text: "Seven hundred meters of dead ground — six biomes, Vance's patrols, and roaming packs. Own FOB Vanguard, run the contracts, and bleed Directive Nine dry!"
  },
  mode_story_brief: {
    url: 'assets/audio/vo/mode_story_brief.mp3',
    filter: 'radio',
    gain: 1.02,
    actor: 'voss',
    neuralVoice: "Puck",
    text: "Ward Five morgue, Sector Seven rails, Sektor-Nine foundry — three sectors to tear Vance's lie apart. Stay alive and pull Formula Zero-One home."
  },
  mode_warzone_start: {
    url: 'assets/audio/vo/mode_warzone_start.mp3',
    filter: 'radio',
    gain: 1.08,
    actor: 'warden',
    neuralVoice: "Algenib",
    text: "Warzone live! Purge Squad, dead swarms, one filthy carrier caught between 'em — kill everything holding a trigger!"
  },
  mode_warzone_flashpoint_hot: {
    url: 'assets/audio/vo/mode_warzone_flashpoint_hot.mp3',
    filter: 'radio',
    gain: 0.98,
    actor: 'purge',
    neuralVoice: "Umbriel",
    text: "Flashpoint's lit up! Carrier's dropping flare smoke on our ridge — converge hard and drown 'em in lead!"
  },
  mode_warzone_contested: {
    url: 'assets/audio/vo/mode_warzone_contested.mp3',
    filter: 'intercom',
    gain: 1.02,
    actor: 'aegis',
    neuralVoice: "Gacrux",
    text: "Zone contested. Hostile forces inside the capture perimeter. Clear the ring to secure resupply."
  },
  mode_blackout_start: {
    url: 'assets/audio/vo/mode_blackout_start.mp3',
    filter: 'intercom',
    gain: 1.02,
    actor: 'aegis',
    neuralVoice: "Gacrux",
    text: "Blackout confirmed. Grid dead across all sectors. Lights failed — Stalkers hunt by sound. Find three breakers now."
  },
  mode_blackout_breaker_up: {
    url: 'assets/audio/vo/mode_blackout_breaker_up.mp3',
    filter: 'radio',
    gain: 1.02,
    actor: 'voss',
    neuralVoice: "Puck",
    text: "Breaker's hot — power surging back down the grid! Don't celebrate, that clang just called every blind killer in the dark!"
  },
  mode_blackout_stalker: {
    url: 'assets/audio/vo/mode_blackout_stalker.mp3',
    filter: 'radio',
    gain: 1.04,
    actor: 'voss',
    neuralVoice: "Puck",
    text: "Kill the beam — stop moving! Stalker pack's right behind you in the dark! Light 'em up before they rip your throat out!"
  },
  mode_heist_start: {
    url: 'assets/audio/vo/mode_heist_start.mp3',
    filter: 'radio',
    gain: 1.03,
    actor: 'voss',
    neuralVoice: "Puck",
    text: "Purge locked our cure data in armed vaults across the theater. Crack the terminals, drop the officer, pull the hard drive — zero hesitation!"
  },
  mode_heist_drive_pulled: {
    url: 'assets/audio/vo/mode_heist_drive_pulled.mp3',
    filter: 'radio',
    gain: 1.04,
    actor: 'voss',
    neuralVoice: "Puck",
    text: "Drive's in your rig! Alarm just tripped every gun tower on the map — sprint hard, don't let them pry that drive off your corpse!"
  },
  mode_heist_hvt_down: {
    url: 'assets/audio/vo/mode_heist_hvt_down.mp3',
    filter: 'radio',
    gain: 0.98,
    actor: 'purge',
    neuralVoice: "Iapetus",
    text: "Commander down! HVT flatlined — carrier's got the cipher! Lock every exit gate right now!"
  },
  mode_overdrive_start: {
    url: 'assets/audio/vo/mode_overdrive_start.mp3',
    filter: 'intercom',
    gain: 1.03,
    actor: 'aegis',
    neuralVoice: "Gacrux",
    text: "Overdrive protocol online. Escalating bio-storm active. Survive until extraction corridor unlocks."
  },
  mode_overdrive_mutator: {
    url: 'assets/audio/vo/mode_overdrive_mutator.mp3',
    filter: 'radio',
    gain: 1.09,
    actor: 'warden',
    neuralVoice: "Algenib",
    text: "Too slow, rat. Mutator spike injected — faster claws, thicker meat, zero air. Let's see your pulse survive this round!"
  },
  mode_overdrive_exfil_open: {
    url: 'assets/audio/vo/mode_overdrive_exfil_open.mp3',
    filter: 'radio',
    gain: 1.06,
    actor: 'pilot',
    neuralVoice: "Enceladus",
    text: "Exfil lane's green — I'm dropping in fast through the ash! Break contact, sprint the smoke, get your boots off this ground!"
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
