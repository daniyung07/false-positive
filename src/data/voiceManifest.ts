export type VoiceFilterStyle = 'clean' | 'radio' | 'intercom';

export type SurvivorVoiceId = 'marcus' | 'elena' | 'leo' | 'talia' | 'jax';
export type SurvivorCalloutKind = 'killstreak' | 'boss' | 'lowhp' | 'breach';

export type VoiceClipId =
  // 1. 5 Survivors x 3 Chapters (15 clips)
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
  // 2. 5 Survivor Personal Stakes Mid-Mission Monologues (5 clips)
  | 'marcus_stake'
  | 'elena_stake'
  | 'leo_stake'
  | 'talia_stake'
  | 'jax_stake'
  // 3. 20 Dynamic Survivor Combat Callouts (5 Survivors x 4 kinds)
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
  // 4. 6 UNIQUE Dr. Voss Whistleblower Logs + 3 Voss Story Radio Beats (9 clips)
  | 'voss_log1'
  | 'voss_log2'
  | 'voss_log3'
  | 'voss_log4'
  | 'voss_log5'
  | 'voss_log6'
  | 'voss_ch1'
  | 'voss_ch2'
  | 'voss_ch3'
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
    | 'aegis'
    | 'voss'
    | 'pilot'
    | 'purge'
    | 'warden';
  neuralVoice: string;
}

/**
 * Complete typed manifest of all 79 studio-mastered Microsoft Edge Neural TTS MP3 voice clips
 * across 11 distinct expressive neural voices (5 immune survivors + Aegis PA/Announcer + Dr. Voss
 * + EVAC-09 Pilot + Dual Purge Corps Troopers + Commander Vance "The Warden").
 */
export const VOICE_MANIFEST: Record<VoiceClipId, VoiceManifestEntry> = {
  // =========================================================================
  // 1. 15 Survivor Chapter Intro Monologues (<= 3.8s studio-mastered)
  // =========================================================================
  marcus_ch1: {
    url: 'assets/audio/vo/marcus_ch1.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'marcus',
    neuralVoice: 'en-US-AndrewMultilingualNeural',
    text: 'Sealed in Ward 5 on a false scan, my own platoon wants me dead!'
  },
  marcus_ch2: {
    url: 'assets/audio/vo/marcus_ch2.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'marcus',
    neuralVoice: 'en-US-AndrewMultilingualNeural',
    text: "Sector 7 is Vance's kill box, let the infected break my old squad first!"
  },
  marcus_ch3: {
    url: 'assets/audio/vo/marcus_ch3.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'marcus',
    neuralVoice: 'en-US-AndrewMultilingualNeural',
    text: "Sektor-9 Foundry holds Specimen-0, kill two jammers and I'm taking Vance's bird!"
  },
  elena_ch1: {
    url: 'assets/audio/vo/elena_ch1.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'elena',
    neuralVoice: 'en-GB-SoniaNeural',
    text: 'My brother Vance vented Ward 5 to kill me, Nurse Console first, then east!'
  },
  elena_ch2: {
    url: 'assets/audio/vo/elena_ch2.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'elena',
    neuralVoice: 'en-GB-SoniaNeural',
    text: "Sector 7 runs on my code, fry their relay and grab Voss's drive!"
  },
  elena_ch3: {
    url: 'assets/audio/vo/elena_ch3.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'elena',
    neuralVoice: 'en-GB-SoniaNeural',
    text: "Those catwalk jammers carry Vance's keys, burn his hardware and end this!"
  },
  leo_ch1: {
    url: 'assets/audio/vo/leo_ch1.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'leo',
    neuralVoice: 'en-AU-WilliamMultilingualNeural',
    text: 'Flagged Stage-2 in Ward 5, let them hunt, my arrows strike first.'
  },
  leo_ch2: {
    url: 'assets/audio/vo/leo_ch2.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'leo',
    neuralVoice: 'en-AU-WilliamMultilingualNeural',
    text: 'Snipers on the towers, swarms below, kill their relay and vanish east.'
  },
  leo_ch3: {
    url: 'assets/audio/vo/leo_ch3.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'leo',
    neuralVoice: 'en-AU-WilliamMultilingualNeural',
    text: 'High catwalks, loud steel in Sektor-9, good thing ghosts own the high ground.'
  },
  talia_ch1: {
    url: 'assets/audio/vo/talia_ch1.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'talia',
    neuralVoice: 'en-US-EmmaMultilingualNeural',
    text: 'They called my immunity necrosis, hack the Nurse Console, get this genome out!'
  },
  talia_ch2: {
    url: 'assets/audio/vo/talia_ch2.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'talia',
    neuralVoice: 'en-US-EmmaMultilingualNeural',
    text: 'Voss hid the Bio-Drive in Freight Depot, kill their relay and pull it intact!'
  },
  talia_ch3: {
    url: 'assets/audio/vo/talia_ch3.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'talia',
    neuralVoice: 'en-US-EmmaMultilingualNeural',
    text: 'This foundry built Specimen-0, kill both jammers so EVAC-09 extracts the cure!'
  },
  jax_ch1: {
    url: 'assets/audio/vo/jax_ch1.mp3',
    filter: 'clean',
    gain: 1.04,
    actor: 'jax',
    neuralVoice: 'en-NG-AbeoNeural',
    text: 'Welded me in with armor and a shotgun, time to blow this gate open!'
  },
  jax_ch2: {
    url: 'assets/audio/vo/jax_ch2.mp3',
    filter: 'clean',
    gain: 1.04,
    actor: 'jax',
    neuralVoice: 'en-NG-AbeoNeural',
    text: 'Purge barricades and screaming packs, drop a flare between them and smash that relay!'
  },
  jax_ch3: {
    url: 'assets/audio/vo/jax_ch3.mp3',
    filter: 'clean',
    gain: 1.04,
    actor: 'jax',
    neuralVoice: 'en-NG-AbeoNeural',
    text: 'Fuel drums, steel catwalks, and Vance waiting ahead, tear those jammers down loud!'
  },

  // =========================================================================
  // 2. 5 Survivor Personal Stakes Mid-Mission Monologues
  // =========================================================================
  marcus_stake: {
    url: 'assets/audio/vo/marcus_stake.mp3',
    filter: 'clean',
    gain: 0.98,
    actor: 'marcus',
    neuralVoice: 'en-US-AndrewMultilingualNeural',
    text: "My old Aegis platoon has kill orders on my tag. Not dying for Vance's cover-up. Stay sharp!"
  },
  elena_stake: {
    url: 'assets/audio/vo/elena_stake.mp3',
    filter: 'clean',
    gain: 0.98,
    actor: 'elena',
    neuralVoice: 'en-GB-SoniaNeural',
    text: "Vance overrode my containment fail-safes personally! Nobody's backing me up. Watch those Spitter acid pools."
  },
  leo_stake: {
    url: 'assets/audio/vo/leo_stake.mp3',
    filter: 'clean',
    gain: 0.98,
    actor: 'leo',
    neuralVoice: 'en-AU-WilliamMultilingualNeural',
    text: "Solo run, stay off the open lanes. Full-draw bow kills won't wake the Sprinters in the dark."
  },
  talia_stake: {
    url: 'assets/audio/vo/talia_stake.mp3',
    filter: 'clean',
    gain: 0.98,
    actor: 'talia',
    neuralVoice: 'en-US-EmmaMultilingualNeural',
    text: 'Fourteen immune patients were purged here last night! My antibody surge spikes their scanners, keep moving!'
  },
  jax_stake: {
    url: 'assets/audio/vo/jax_stake.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'jax',
    neuralVoice: 'en-NG-AbeoNeural',
    text: 'Solo breach! Watch those Purge watchtowers. Toss a flare under their barricades and enjoy the fireworks!'
  },

  // =========================================================================
  // 3. 20 Dynamic Survivor Combat Callouts (5 Survivors x 4 Callout Kinds)
  // =========================================================================
  marcus_killstreak: {
    url: 'assets/audio/vo/marcus_killstreak.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'marcus',
    neuralVoice: 'en-US-AndrewMultilingualNeural',
    text: 'Scratch five! Keep moving!'
  },
  marcus_boss: {
    url: 'assets/audio/vo/marcus_boss.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'marcus',
    neuralVoice: 'en-US-AndrewMultilingualNeural',
    text: 'Vance! Specimen-0! Come get some!'
  },
  marcus_lowhp: {
    url: 'assets/audio/vo/marcus_lowhp.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'marcus',
    neuralVoice: 'en-US-AndrewMultilingualNeural',
    text: 'Armor cracked! Hold together!'
  },
  marcus_breach: {
    url: 'assets/audio/vo/marcus_breach.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'marcus',
    neuralVoice: 'en-US-AndrewMultilingualNeural',
    text: 'Gate is hot! Push forward!'
  },

  elena_killstreak: {
    url: 'assets/audio/vo/elena_killstreak.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'elena',
    neuralVoice: 'en-GB-SoniaNeural',
    text: 'Targets down! Clean sweep!'
  },
  elena_boss: {
    url: 'assets/audio/vo/elena_boss.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'elena',
    neuralVoice: 'en-GB-SoniaNeural',
    text: 'Vance! You sealed the wrong sister inside!'
  },
  elena_lowhp: {
    url: 'assets/audio/vo/elena_lowhp.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'elena',
    neuralVoice: 'en-GB-SoniaNeural',
    text: "Mask seal's strained! Need cover now!"
  },
  elena_breach: {
    url: 'assets/audio/vo/elena_breach.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'elena',
    neuralVoice: 'en-GB-SoniaNeural',
    text: 'Blast doors open! Move east!'
  },

  leo_killstreak: {
    url: 'assets/audio/vo/leo_killstreak.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'leo',
    neuralVoice: 'en-AU-WilliamMultilingualNeural',
    text: 'Drop quiet. Stay buried.'
  },
  leo_boss: {
    url: 'assets/audio/vo/leo_boss.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'leo',
    neuralVoice: 'en-AU-WilliamMultilingualNeural',
    text: 'Big target. Bigger blind spot.'
  },
  leo_lowhp: {
    url: 'assets/audio/vo/leo_lowhp.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'leo',
    neuralVoice: 'en-AU-WilliamMultilingualNeural',
    text: 'Bleeding hard. Back into shadow.'
  },
  leo_breach: {
    url: 'assets/audio/vo/leo_breach.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'leo',
    neuralVoice: 'en-AU-WilliamMultilingualNeural',
    text: 'Path is open. Slipping through.'
  },

  talia_killstreak: {
    url: 'assets/audio/vo/talia_killstreak.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'talia',
    neuralVoice: 'en-US-EmmaMultilingualNeural',
    text: 'Hostiles neutralized! Pulse steady!'
  },
  talia_boss: {
    url: 'assets/audio/vo/talia_boss.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'talia',
    neuralVoice: 'en-US-EmmaMultilingualNeural',
    text: 'Apex bio-signature! Aim for weak tissue!'
  },
  talia_lowhp: {
    url: 'assets/audio/vo/talia_lowhp.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'talia',
    neuralVoice: 'en-US-EmmaMultilingualNeural',
    text: 'Antigen spiking! Need trauma patch!'
  },
  talia_breach: {
    url: 'assets/audio/vo/talia_breach.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'talia',
    neuralVoice: 'en-US-EmmaMultilingualNeural',
    text: 'Lockdown broken! Get the data out!'
  },

  jax_killstreak: {
    url: 'assets/audio/vo/jax_killstreak.mp3',
    filter: 'clean',
    gain: 1.04,
    actor: 'jax',
    neuralVoice: 'en-NG-AbeoNeural',
    text: "That's how Rhino clears a room!"
  },
  jax_boss: {
    url: 'assets/audio/vo/jax_boss.mp3',
    filter: 'clean',
    gain: 1.05,
    actor: 'jax',
    neuralVoice: 'en-NG-AbeoNeural',
    text: 'Bring the big boys! More armor to crack!'
  },
  jax_lowhp: {
    url: 'assets/audio/vo/jax_lowhp.mp3',
    filter: 'clean',
    gain: 1.04,
    actor: 'jax',
    neuralVoice: 'en-NG-AbeoNeural',
    text: 'Plates shattered! Still standing!'
  },
  jax_breach: {
    url: 'assets/audio/vo/jax_breach.mp3',
    filter: 'clean',
    gain: 1.04,
    actor: 'jax',
    neuralVoice: 'en-NG-AbeoNeural',
    text: "Blast gate's wide open! Charge!"
  },

  // =========================================================================
  // 4. 6 UNIQUE Dr. Voss Whistleblower Logs + 3 Voss Story Radio Beats
  // =========================================================================
  voss_log1: {
    url: 'assets/audio/vo/voss_log1.mp3',
    filter: 'radio',
    gain: 0.96,
    actor: 'voss',
    neuralVoice: 'en-GB-ThomasNeural',
    text: 'Log one! Kestrel Command knows asymptomatic immunity is real. They sealed Ward 5 to bury the proof anyway!'
  },
  voss_log2: {
    url: 'assets/audio/vo/voss_log2.mp3',
    filter: 'radio',
    gain: 0.96,
    actor: 'voss',
    neuralVoice: 'en-GB-ThomasNeural',
    text: "Log two! The capillary flare trips Stage-2 scanners, yet neural tissue stays one hundred percent clean. It's a false positive!"
  },
  voss_log3: {
    url: 'assets/audio/vo/voss_log3.mp3',
    filter: 'radio',
    gain: 0.96,
    actor: 'voss',
    neuralVoice: 'en-GB-ThomasNeural',
    text: "Log three! Specimen-0 wasn't a Freight Depot leak. Command shipped it in by armored rail from Sektor-9!"
  },
  voss_log4: {
    url: 'assets/audio/vo/voss_log4.mp3',
    filter: 'radio',
    gain: 0.96,
    actor: 'voss',
    neuralVoice: 'en-GB-ThomasNeural',
    text: 'Log four! Commander Vance received sealed sterilization orders forty minutes before the morgue doors even opened!'
  },
  voss_log5: {
    url: 'assets/audio/vo/voss_log5.mp3',
    filter: 'radio',
    gain: 0.96,
    actor: 'voss',
    neuralVoice: 'en-GB-ThomasNeural',
    text: 'Log five! If you reach the Extraction LZ uplink, broadcast my clinical ledger before dawn firebombing wipes everything!'
  },
  voss_log6: {
    url: 'assets/audio/vo/voss_log6.mp3',
    filter: 'radio',
    gain: 0.96,
    actor: 'voss',
    neuralVoice: 'en-GB-ThomasNeural',
    text: 'Log six! Do not trust any Aegis clean-team. Lure the Infected swarms straight into their barricades, and survive!'
  },
  voss_ch1: {
    url: 'assets/audio/vo/voss_ch1.mp3',
    filter: 'radio',
    gain: 0.96,
    actor: 'voss',
    neuralVoice: 'en-GB-ThomasNeural',
    text: "Encrypted channel! You're immune, it's a false positive! Hack the Nurse Console, flip a breaker, and breach the East Gate!"
  },
  voss_ch2: {
    url: 'assets/audio/vo/voss_ch2.mp3',
    filter: 'radio',
    gain: 0.96,
    actor: 'voss',
    neuralVoice: 'en-GB-ThomasNeural',
    text: 'Infected and Purge troopers are tearing Sector 7 apart! Sabotage the Yellow Zone relay and pull my Bio-Drive from the Freight Depot!'
  },
  voss_ch3: {
    url: 'assets/audio/vo/voss_ch3.mp3',
    filter: 'radio',
    gain: 0.96,
    actor: 'voss',
    neuralVoice: 'en-GB-ThomasNeural',
    text: 'Carrier wave locked! Hold the extraction helipad for thirty-five seconds while my clinical ledger floods every open channel!'
  },

  // =========================================================================
  // 5. 6 Commander Vance ("The Warden") Villain Hijacks & Boss Lines
  // =========================================================================
  warden_spawn: {
    url: 'assets/audio/vo/warden_spawn.mp3',
    filter: 'radio',
    gain: 1.05,
    actor: 'warden',
    neuralVoice: 'en-US-GuyNeural',
    text: 'Directive 9, terminate on sight! No witnesses leave this sector!'
  },
  warden_overheat: {
    url: 'assets/audio/vo/warden_overheat.mp3',
    filter: 'radio',
    gain: 1.05,
    actor: 'warden',
    neuralVoice: 'en-US-GuyNeural',
    text: 'Armor compromised! Deploying smoke! Hold your fire lanes!'
  },
  warden_reinforce: {
    url: 'assets/audio/vo/warden_reinforce.mp3',
    filter: 'radio',
    gain: 1.05,
    actor: 'warden',
    neuralVoice: 'en-US-GuyNeural',
    text: 'Containment is absolute! Purge squad, converge on target!'
  },
  warden_hijack_w5: {
    url: 'assets/audio/vo/warden_hijack_w5.mp3',
    filter: 'intercom',
    gain: 1.06,
    actor: 'warden',
    neuralVoice: 'en-US-GuyNeural',
    text: 'Triage failed, carrier! Purge Squad, breach Ward 5 and leave zero ash standing!'
  },
  warden_hijack_s7: {
    url: 'assets/audio/vo/warden_hijack_s7.mp3',
    filter: 'radio',
    gain: 1.06,
    actor: 'warden',
    neuralVoice: 'en-US-GuyNeural',
    text: 'Every railgun tower in Sector 7 is locked on your heart-tag! Nowhere left to run!'
  },
  warden_final_taunt: {
    url: 'assets/audio/vo/warden_final_taunt.mp3',
    filter: 'radio',
    gain: 1.06,
    actor: 'warden',
    neuralVoice: 'en-US-GuyNeural',
    text: 'One jammer left? Come up to the crane pad and die under the sky!'
  },

  // =========================================================================
  // 6. 6 Facility Aegis Intercom & Mode Alerts
  // =========================================================================
  aegis_ch1: {
    url: 'assets/audio/vo/aegis_ch1.mp3',
    filter: 'intercom',
    gain: 0.96,
    actor: 'aegis',
    neuralVoice: 'en-GB-LibbyNeural',
    text: 'Ward 5 lockdown, Stage-2 flare detected, sterilization team en route.'
  },
  aegis_ch2: {
    url: 'assets/audio/vo/aegis_ch2.mp3',
    filter: 'radio',
    gain: 0.96,
    actor: 'purge',
    neuralVoice: 'en-US-SteffanNeural',
    text: 'Sweep-2 alert, Ward 5 carrier spotted in Sector 7, lock down the East Spur!'
  },
  aegis_ch3: {
    url: 'assets/audio/vo/aegis_ch3.mp3',
    filter: 'intercom',
    gain: 1.04,
    actor: 'warden',
    neuralVoice: 'en-US-GuyNeural',
    text: 'No carrier leaves Sektor-9 alive, hold both jammers until dawn firebombing!'
  },
  aegis_scanner_alert: {
    url: 'assets/audio/vo/aegis_scanner_alert.mp3',
    filter: 'intercom',
    gain: 0.96,
    actor: 'aegis',
    neuralVoice: 'en-GB-LibbyNeural',
    text: 'Positive, Stage 2 detected, Directive 9 engaged, sealing Ward 5 bulkheads.'
  },
  aegis_gate_open: {
    url: 'assets/audio/vo/aegis_gate_open.mp3',
    filter: 'intercom',
    gain: 0.96,
    actor: 'aegis',
    neuralVoice: 'en-GB-LibbyNeural',
    text: 'Security override confirmed, East Transit Blast Gate unlocked, proceed to next sector.'
  },
  aegis_blackout: {
    url: 'assets/audio/vo/aegis_blackout.mp3',
    filter: 'intercom',
    gain: 0.98,
    actor: 'aegis',
    neuralVoice: 'en-GB-LibbyNeural',
    text: 'Warning, sector power grid failed, Stalker pack containment breach in dark corridors, restore all three breakers!'
  },

  // =========================================================================
  // 7. 5 EVAC-09 Pilot & Branching Endings
  // =========================================================================
  pilot_inbound: {
    url: 'assets/audio/vo/pilot_inbound.mp3',
    filter: 'radio',
    gain: 0.98,
    actor: 'pilot',
    neuralVoice: 'en-CA-LiamNeural',
    text: 'EVAC-09 copy your flare! Dropping through smoke to East Crane LZ. Hold forty-five seconds or drop Vance!'
  },
  pilot_touchdown: {
    url: 'assets/audio/vo/pilot_touchdown.mp3',
    filter: 'radio',
    gain: 1.0,
    actor: 'pilot',
    neuralVoice: 'en-CA-LiamNeural',
    text: 'Skids down on East Crane Helipad! Sprint to the LZ now and make your call!'
  },
  ending_cold: {
    url: 'assets/audio/vo/ending_cold.mp3',
    filter: 'radio',
    gain: 0.98,
    actor: 'pilot',
    neuralVoice: 'en-CA-LiamNeural',
    text: 'Wheels up out of Sektor-9! You made it aboard EVAC-09 alive as dawn firebombing erases the valley below.'
  },
  ending_truth: {
    url: 'assets/audio/vo/ending_truth.mp3',
    filter: 'radio',
    gain: 0.98,
    actor: 'voss',
    neuralVoice: 'en-GB-ThomasNeural',
    text: 'Upload one hundred percent complete! My immunity proof just hit every global frequency! Directive 9 is finished!'
  },
  ending_scorched: {
    url: 'assets/audio/vo/ending_scorched.mp3',
    filter: 'radio',
    gain: 0.98,
    actor: 'pilot',
    neuralVoice: 'en-CA-LiamNeural',
    text: 'Vance and Specimen-0 are both down on the smelting floor! Directive 9 is shattered for good. Welcome aboard EVAC-09!'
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
    text: 'Contact! Positive carrier in the open! Open fire!'
  },
  purge_spot_player_2: {
    url: 'assets/audio/vo/purge_spot_player_2.mp3',
    filter: 'radio',
    gain: 0.92,
    actor: 'purge',
    neuralVoice: 'en-IE-ConnorNeural',
    text: 'Visual on the escapee! Weapons free, light them up!'
  },
  purge_spot_infected: {
    url: 'assets/audio/vo/purge_spot_infected.mp3',
    filter: 'radio',
    gain: 0.92,
    actor: 'purge',
    neuralVoice: 'en-US-SteffanNeural',
    text: 'Infected swarm on our flank! Burn them down!'
  },
  purge_spot_infected_2: {
    url: 'assets/audio/vo/purge_spot_infected_2.mp3',
    filter: 'radio',
    gain: 0.92,
    actor: 'purge',
    neuralVoice: 'en-IE-ConnorNeural',
    text: 'Bio-hostiles breaching the wire! Hold the barricade!'
  },
  purge_flank: {
    url: 'assets/audio/vo/purge_flank.mp3',
    filter: 'radio',
    gain: 0.9,
    actor: 'purge',
    neuralVoice: 'en-US-SteffanNeural',
    text: 'Bounding up, flanking target! Keep them pinned!'
  },
  purge_flank_2: {
    url: 'assets/audio/vo/purge_flank_2.mp3',
    filter: 'radio',
    gain: 0.9,
    actor: 'purge',
    neuralVoice: 'en-IE-ConnorNeural',
    text: 'Moving wide left! Suppress that corner now!'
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
  // 9. 5 Mode Announcer Stingers (Authoritative PA Hype Announcer)
  // =========================================================================
  announcer_wave_clear: {
    url: 'assets/audio/vo/announcer_wave_clear.mp3',
    filter: 'intercom',
    gain: 1.0,
    actor: 'aegis',
    neuralVoice: 'en-GB-LibbyNeural',
    text: 'Wave cleared! Weapons hot, next assault incoming!'
  },
  announcer_frenzy: {
    url: 'assets/audio/vo/announcer_frenzy.mp3',
    filter: 'intercom',
    gain: 1.02,
    actor: 'aegis',
    neuralVoice: 'en-GB-LibbyNeural',
    text: 'Caution! Rabid Sprinter frenzy unleashed!'
  },
  announcer_boss_wave: {
    url: 'assets/audio/vo/announcer_boss_wave.mp3',
    filter: 'intercom',
    gain: 1.04,
    actor: 'aegis',
    neuralVoice: 'en-GB-LibbyNeural',
    text: 'Alert! Apex boss signatures converging on your sector!'
  },
  announcer_overdrive: {
    url: 'assets/audio/vo/announcer_overdrive.mp3',
    filter: 'intercom',
    gain: 1.0,
    actor: 'aegis',
    neuralVoice: 'en-GB-LibbyNeural',
    text: 'Combat boost acquired! Press the attack!'
  },
  announcer_flashpoint: {
    url: 'assets/audio/vo/announcer_flashpoint.mp3',
    filter: 'intercom',
    gain: 1.02,
    actor: 'aegis',
    neuralVoice: 'en-GB-LibbyNeural',
    text: 'Contested Flashpoint online! Hold the zone for heavy supplies!'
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
  warden_taunt: 'warden_spawn'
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

  // 2. Semantic match for dynamic story/radio/intercom/bark lines
  const r = (role ?? '').toLowerCase();
  const isPlayerRole =
    r === 'player_male' ||
    r === 'player_female' ||
    r === 'marcus' ||
    r === 'elena' ||
    r === 'leo' ||
    r === 'talia' ||
    r === 'jax';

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
              : null;

  // Player survivor roles must NEVER fall back into an external radio actor's voice!
  if (isPlayerRole) {
    if (survivorHint) {
      if (norm.includes('nurse console') || norm.includes('ward 5')) {
        return `${survivorHint}_ch1` as VoiceClipId;
      }
      if (norm.includes('switchyard') || norm.includes('relay') || norm.includes('freight')) {
        return `${survivorHint}_ch2` as VoiceClipId;
      }
      if (norm.includes('jammer') || norm.includes('sektor 9') || norm.includes('foundry') || norm.includes('helipad')) {
        return `${survivorHint}_ch3` as VoiceClipId;
      }
      if (norm.includes('gate') || norm.includes('blast door') || norm.includes('lockdown broken')) {
        return `${survivorHint}_breach` as VoiceClipId;
      }
      if (norm.includes('armor cracked') || norm.includes('bleeding') || norm.includes('plates shattered') || norm.includes('need cover')) {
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
    norm.includes('climbing out of sektor 9') ||
    norm.includes('wheels up out of sektor 9') ||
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
    norm.includes('both commander vance and specimen 0 are down') ||
    norm.includes('both specimen 0 and commander vance eliminated')
  ) {
    return 'ending_scorched';
  }

  // Unique Dr. Voss Whistleblower Logs (01..06 — checked BEFORE generic Voss / Vance / Aegis matches!)
  if (rawUpper.includes('LOG 06') || rawUpper.includes('LOG 6') || norm.includes('aegis clean team') || norm.includes('lure the infected')) {
    return 'voss_log6';
  }
  if (rawUpper.includes('LOG 05') || rawUpper.includes('LOG 5') || (norm.includes('clinical ledger') && norm.includes('dawn'))) {
    return 'voss_log5';
  }
  if (
    rawUpper.includes('LOG 04') ||
    rawUpper.includes('LOG 4') ||
    norm.includes('sealed sterilization') ||
    norm.includes('40 minutes before') ||
    norm.includes('forty minutes before')
  ) {
    return 'voss_log4';
  }
  if (
    rawUpper.includes('LOG 03') ||
    rawUpper.includes('LOG 3') ||
    norm.includes('specimen 0 wasn t') ||
    norm.includes('moved by rail') ||
    norm.includes('armored rail from sektor 9')
  ) {
    return 'voss_log3';
  }
  if (
    rawUpper.includes('LOG 02') ||
    rawUpper.includes('LOG 2') ||
    norm.includes('forearm capillary') ||
    norm.includes('neural tissue')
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
  if (norm.includes('wave cleared') || norm.includes('next assault incoming')) {
    return 'announcer_wave_clear';
  }
  if (norm.includes('sprinter frenzy') || norm.includes('frenzy unleashed')) {
    return 'announcer_frenzy';
  }
  if (norm.includes('apex boss signatures') || norm.includes('boss wave')) {
    return 'announcer_boss_wave';
  }
  if (norm.includes('combat boost acquired') || norm.includes('overdrive acquired')) {
    return 'announcer_overdrive';
  }
  if (norm.includes('contested flashpoint') || norm.includes('flashpoint online')) {
    return 'announcer_flashpoint';
  }

  // Commander Vance / Warden hijacks & taunts
  if (norm.includes('triage failed') || norm.includes('zero ash standing')) {
    return 'warden_hijack_w5';
  }
  if (norm.includes('railgun tower') || norm.includes('heart tag') || norm.includes('nowhere left to run')) {
    return 'warden_hijack_s7';
  }
  if (norm.includes('one jammer left') || norm.includes('die under the sky')) {
    return 'warden_final_taunt';
  }
  if (norm.includes('no carrier leaves sektor 9')) {
    return 'aegis_ch3';
  }
  if (norm.includes('smoke deployed') || norm.includes('armor compromised') || norm.includes('overheat')) {
    return 'warden_overheat';
  }
  if (norm.includes('converge on target') || norm.includes('containment is absolute')) {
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
  if (norm.includes('sweep 2') || norm.includes('lone ward 5 escapee') || norm.includes('bio drive telemetry tripped')) {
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
    norm.includes('stalker pack containment') ||
    norm.includes('restore all three breakers') ||
    norm.includes('blackout')
  ) {
    return 'aegis_blackout';
  }
  if (norm.includes('attention ward 5') || norm.includes('capillary flare') || norm.includes('stage 2 flare')) {
    return 'aegis_ch1';
  }
  if (
    norm.includes('gate') ||
    norm.includes('proceed to east') ||
    norm.includes('advancing into') ||
    norm.includes('containment breach verified') ||
    norm.includes('power grid restored') ||
    norm.includes('security override')
  ) {
    return 'aegis_gate_open';
  }
  if (
    norm.includes('stage 2') ||
    norm.includes('directive 9') ||
    norm.includes('sterilization') ||
    norm.includes('nurse console override') ||
    norm.includes('breaker') ||
    norm.includes('specimen 0 phase 2') ||
    norm.includes('containment power grid')
  ) {
    return 'aegis_scanner_alert';
  }

  // Dr. Voss Radio Story Beats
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
