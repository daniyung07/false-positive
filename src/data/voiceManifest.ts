export type VoiceFilterStyle = 'clean' | 'radio' | 'intercom';

export type VoiceClipId =
  // 5 Survivors x 3 Chapters (15 clips)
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
  // 5 Survivor Personal Stakes Mid-Mission Monologues (5 clips)
  | 'marcus_stake'
  | 'elena_stake'
  | 'leo_stake'
  | 'talia_stake'
  | 'jax_stake'
  // Facility Aegis Intercom & Chapter Intro Alerts (5 clips)
  | 'aegis_ch1'
  | 'aegis_ch2'
  | 'aegis_ch3'
  | 'aegis_scanner_alert'
  | 'aegis_gate_open'
  // Dr. Voss Radio, EVAC-09 Pilot & Ending Epilogues (8 clips)
  | 'voss_ch2'
  | 'voss_ch3'
  | 'voss_log1'
  | 'pilot_inbound'
  | 'pilot_touchdown'
  | 'ending_cold'
  | 'ending_truth'
  | 'ending_scorched'
  // Purge Corps Soldier Tactical Combat Barks (5 clips)
  | 'purge_spot_player'
  | 'purge_spot_infected'
  | 'purge_flank'
  | 'purge_reload'
  | 'purge_man_down'
  // Commander Vance ("The Warden") Boss Taunts (3 clips)
  | 'warden_spawn'
  | 'warden_overheat'
  | 'warden_reinforce';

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
 * Complete typed manifest of all 41 pre-baked Microsoft Edge Neural TTS MP3 voice clips
 * across 10 distinct voice actors (5 immune survivors + Aegis PA + Dr. Voss + EVAC-09 Pilot
 * + Purge Corps Soldiers + Commander Vance "The Warden").
 */
export const VOICE_MANIFEST: Record<VoiceClipId, VoiceManifestEntry> = {
  // --- 15 Survivor Chapter Intro Monologues ---
  marcus_ch1: {
    url: 'assets/audio/vo/marcus_ch1.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'marcus',
    neuralVoice: 'en-US-ChristopherNeural',
    text: 'Locked inside Ward 5 alone. I took a bite pulling civilians out, and my own Aegis platoon sealed the blast doors behind me. Time to hack that Nurse Console and fight my way east.'
  },
  marcus_ch2: {
    url: 'assets/audio/vo/marcus_ch2.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'marcus',
    neuralVoice: 'en-US-ChristopherNeural',
    text: "Sector 7 Switchyard — Commander Vance's kill box. I'm on my own out here, so I'll let the infected break my old squad's perimeter first."
  },
  marcus_ch3: {
    url: 'assets/audio/vo/marcus_ch3.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'marcus',
    neuralVoice: 'en-US-ChristopherNeural',
    text: "Sektor-9 Foundry. This is where Vance hid the rail manifests and Specimen-0. Two catwalk jammers stand between me and that Black Hawk — I'm finishing what he started."
  },
  elena_ch1: {
    url: 'assets/audio/vo/elena_ch1.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'elena',
    neuralVoice: 'en-GB-SoniaNeural',
    text: "I'm trapped alone in the wing I built. Ward 5's airlocks didn't fail — someone manually vented them from Command. I'm taking back the Nurse Console and cutting my way east."
  },
  elena_ch2: {
    url: 'assets/audio/vo/elena_ch2.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'elena',
    neuralVoice: 'en-GB-SoniaNeural',
    text: "Sector 7's quarantine grid is patched straight into Aegis's bio-scanner towers. Once I short their Yellow Zone relay and pull Voss's drive, that freight gate opens."
  },
  elena_ch3: {
    url: 'assets/audio/vo/elena_ch3.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'elena',
    neuralVoice: 'en-GB-SoniaNeural',
    text: "Sektor-9's catwalk jammers are running my brother's encryption keys. Nobody else is left to stop him — I'll climb those gantries, burn his hardware, and end this nightmare at the helipad."
  },
  leo_ch1: {
    url: 'assets/audio/vo/leo_ch1.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'leo',
    neuralVoice: 'en-AU-WilliamNeural',
    text: "Bitten hauling Dr. Voss's courier across the wire, flagged Stage-2, and left alone to rot in Ward 5. Quiet arrows, dark halls — they won't hear me until the East Gate opens."
  },
  leo_ch2: {
    url: 'assets/audio/vo/leo_ch2.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'leo',
    neuralVoice: 'en-AU-WilliamNeural',
    text: 'Open rail yard ahead, snipers on the towers, infected in the brick depot. Just me and the boxcars — kill the scanner relay and vanish down the freight spur.'
  },
  leo_ch3: {
    url: 'assets/audio/vo/leo_ch3.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'leo',
    neuralVoice: 'en-AU-WilliamNeural',
    text: 'The extraction coordinates end right here in Sektor-9. High catwalks, loud machines, nowhere to hide once that flare pops — good thing ghosts own the high ground.'
  },
  talia_ch1: {
    url: 'assets/audio/vo/talia_ch1.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'talia',
    neuralVoice: 'en-US-AriaNeural',
    text: "I'm the only one left breathing in Ward 5 — my own lab's scanner condemned me. The capillary flare is an immune antibody bloom, not necrosis! I have to hack the Nurse Console and get this proof out."
  },
  talia_ch2: {
    url: 'assets/audio/vo/talia_ch2.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'talia',
    neuralVoice: 'en-US-AriaNeural',
    text: "Dr. Voss hid the paired sequencing Bio-Drive inside Sector 7's Freight Depot before Purge Corps swept the yard. I need to kill their scanner relay and pull that drive intact."
  },
  talia_ch3: {
    url: 'assets/audio/vo/talia_ch3.mp3',
    filter: 'clean',
    gain: 1.0,
    actor: 'talia',
    neuralVoice: 'en-US-AriaNeural',
    text: "Everything starts and ends in Sektor-9 — this foundry is where Specimen-0 was weaponized. I'll kill both catwalk jammers so EVAC-09 can extract the cure data before firebombing."
  },
  jax_ch1: {
    url: 'assets/audio/vo/jax_ch1.mp3',
    filter: 'clean',
    gain: 1.05,
    actor: 'jax',
    neuralVoice: 'en-NG-AbeoNeural',
    text: 'They welded Ward 5 shut with me still inside and called it protocol. Good thing I brought heavy armor and a Benelli — time to crack that Nurse Console and blow the East Gate wide open.'
  },
  jax_ch2: {
    url: 'assets/audio/vo/jax_ch2.mp3',
    filter: 'clean',
    gain: 1.05,
    actor: 'jax',
    neuralVoice: 'en-NG-AbeoNeural',
    text: "Sector 7 Switchyard is crawling with Purge barricades and screaming packs. I'll drop a flare between them, smash their scanner relay, and punch straight down the rail spur."
  },
  jax_ch3: {
    url: 'assets/audio/vo/jax_ch3.mp3',
    filter: 'clean',
    gain: 1.05,
    actor: 'jax',
    neuralVoice: 'en-NG-AbeoNeural',
    text: "Sektor-9 Foundry — steel catwalks, explosive fuel drums, and Commander Vance waiting at the helipad. I'll tear both signal jammers off those gantries and light the biggest flare they've ever seen."
  },

  // --- 5 Survivor Personal Stakes Mid-Mission Lines ---
  marcus_stake: {
    url: 'assets/audio/vo/marcus_stake.mp3',
    filter: 'clean',
    gain: 0.98,
    actor: 'marcus',
    neuralVoice: 'en-US-ChristopherNeural',
    text: "Just me against my old Aegis platoon. They've got kill orders on my tag — stay sharp."
  },
  elena_stake: {
    url: 'assets/audio/vo/elena_stake.mp3',
    filter: 'clean',
    gain: 0.98,
    actor: 'elena',
    neuralVoice: 'en-GB-SoniaNeural',
    text: "Those containment seals were overridden from Command. Nobody's backing me up — watch the Spitter pools."
  },
  leo_stake: {
    url: 'assets/audio/vo/leo_stake.mp3',
    filter: 'clean',
    gain: 0.98,
    actor: 'leo',
    neuralVoice: 'en-AU-WilliamNeural',
    text: "Solo run — stay off the open lanes. Full-draw bow kills won't wake the Sprinters nearby."
  },
  talia_stake: {
    url: 'assets/audio/vo/talia_stake.mp3',
    filter: 'clean',
    gain: 0.98,
    actor: 'talia',
    neuralVoice: 'en-US-AriaNeural',
    text: "I'm on my own here — keep the immunity proof safe. My antibody surge is spiking their bio-scanners."
  },
  jax_stake: {
    url: 'assets/audio/vo/jax_stake.mp3',
    filter: 'clean',
    gain: 1.02,
    actor: 'jax',
    neuralVoice: 'en-NG-AbeoNeural',
    text: 'Solo breach — watch those Purge firing perches. Drop a flare under their barricades and watch the fireworks.'
  },

  // --- 5 Facility Aegis Intercom & Chapter Intro Alerts ---
  aegis_ch1: {
    url: 'assets/audio/vo/aegis_ch1.mp3',
    filter: 'intercom',
    gain: 0.95,
    actor: 'aegis',
    neuralVoice: 'en-GB-LibbyNeural',
    text: 'Attention Ward 5. Stage-2 capillary flare detected. Directive 9 is active — sealing all bulkheads. Purge sterilization team en route.'
  },
  aegis_ch2: {
    url: 'assets/audio/vo/aegis_ch2.mp3',
    filter: 'radio',
    gain: 0.95,
    actor: 'purge',
    neuralVoice: 'en-US-SteffanNeural',
    text: 'Intercepted Sweep-2 channel: lone Ward 5 escapee confirmed inside Sector 7 Switchyard! Lock down the East Freight Spur and sweep every rail lane!'
  },
  aegis_ch3: {
    url: 'assets/audio/vo/aegis_ch3.mp3',
    filter: 'intercom',
    gain: 1.02,
    actor: 'warden',
    neuralVoice: 'en-US-GuyNeural',
    text: 'No carrier leaves Sektor-9 alive. Hold both catwalk signal jammers online until dawn firebombing wipes this valley clean!'
  },
  aegis_scanner_alert: {
    url: 'assets/audio/vo/aegis_scanner_alert.mp3',
    filter: 'intercom',
    gain: 0.95,
    actor: 'aegis',
    neuralVoice: 'en-GB-LibbyNeural',
    text: 'POSITIVE — STAGE 2 DETECTED. DIRECTIVE 9 ENGAGED. SEALING WARD 5 — STERILIZATION TEAM EN ROUTE.'
  },
  aegis_gate_open: {
    url: 'assets/audio/vo/aegis_gate_open.mp3',
    filter: 'intercom',
    gain: 0.95,
    actor: 'aegis',
    neuralVoice: 'en-GB-LibbyNeural',
    text: 'Security override confirmed. East Transit Blast Gate unlocked and open. Proceed to next sector.'
  },

  // --- 8 Dr. Voss Radio, EVAC-09 Pilot & Ending Lines ---
  voss_ch2: {
    url: 'assets/audio/vo/voss_ch2.mp3',
    filter: 'radio',
    gain: 0.95,
    actor: 'voss',
    neuralVoice: 'en-US-RogerNeural',
    text: 'Over encrypted radio: Infected and Purge troopers are tearing into each other across the switchyard. Sabotage the Yellow Zone Bio-Scanner Relay and pull my Bio-Drive from the Red Freight Depot!'
  },
  voss_ch3: {
    url: 'assets/audio/vo/voss_ch3.mp3',
    filter: 'radio',
    gain: 0.95,
    actor: 'voss',
    neuralVoice: 'en-US-RogerNeural',
    text: 'Carrier wave locked! Hold the extraction helipad for 35 seconds while my clinical ledger floods every open channel across the valley!'
  },
  voss_log1: {
    url: 'assets/audio/vo/voss_log1.mp3',
    filter: 'radio',
    gain: 0.95,
    actor: 'voss',
    neuralVoice: 'en-US-RogerNeural',
    text: 'Kestrel Command knows asymptomatic immunity is real. They locked Ward 5 anyway. Reach the extraction uplink and broadcast my clinical ledger before dawn firebombing.'
  },
  pilot_inbound: {
    url: 'assets/audio/vo/pilot_inbound.mp3',
    filter: 'radio',
    gain: 0.98,
    actor: 'pilot',
    neuralVoice: 'en-US-EricNeural',
    text: 'We read your flare! Descending through the smoke to East Crane LZ — hold for 45 seconds or take down Vance and Specimen-0!'
  },
  pilot_touchdown: {
    url: 'assets/audio/vo/pilot_touchdown.mp3',
    filter: 'radio',
    gain: 1.0,
    actor: 'pilot',
    neuralVoice: 'en-US-EricNeural',
    text: 'Skids down on East Crane Helipad! Get to the LZ now and make your call!'
  },
  ending_cold: {
    url: 'assets/audio/vo/ending_cold.mp3',
    filter: 'radio',
    gain: 0.98,
    actor: 'pilot',
    neuralVoice: 'en-US-EricNeural',
    text: 'Climbing out of Sektor-9 airspace — you made it aboard EVAC-09 alive as dawn firebombing erases the quarantine basin below.'
  },
  ending_truth: {
    url: 'assets/audio/vo/ending_truth.mp3',
    filter: 'radio',
    gain: 0.98,
    actor: 'voss',
    neuralVoice: 'en-US-RogerNeural',
    text: 'Transmission one hundred percent complete! My immunity proof just hit every global frequency — Directive 9 is finished!'
  },
  ending_scorched: {
    url: 'assets/audio/vo/ending_scorched.mp3',
    filter: 'radio',
    gain: 0.98,
    actor: 'pilot',
    neuralVoice: 'en-US-EricNeural',
    text: 'Both Commander Vance and Specimen-0 are down on the smelting floor. Directive 9 is shattered for good — welcome aboard EVAC-09.'
  },

  // --- 5 Purge Corps Soldier Tactical Combat Barks ---
  purge_spot_player: {
    url: 'assets/audio/vo/purge_spot_player.mp3',
    filter: 'radio',
    gain: 0.92,
    actor: 'purge',
    neuralVoice: 'en-US-SteffanNeural',
    text: 'Contact! Positive carrier in the open — open fire!'
  },
  purge_spot_infected: {
    url: 'assets/audio/vo/purge_spot_infected.mp3',
    filter: 'radio',
    gain: 0.92,
    actor: 'purge',
    neuralVoice: 'en-US-SteffanNeural',
    text: 'Infected swarm on our flank! Light them up!'
  },
  purge_flank: {
    url: 'assets/audio/vo/purge_flank.mp3',
    filter: 'radio',
    gain: 0.9,
    actor: 'purge',
    neuralVoice: 'en-US-SteffanNeural',
    text: 'Bounding up — flanking target! Keep them pinned!'
  },
  purge_reload: {
    url: 'assets/audio/vo/purge_reload.mp3',
    filter: 'radio',
    gain: 0.9,
    actor: 'purge',
    neuralVoice: 'en-US-SteffanNeural',
    text: 'Dry! Reloading — cover me!'
  },
  purge_man_down: {
    url: 'assets/audio/vo/purge_man_down.mp3',
    filter: 'radio',
    gain: 0.94,
    actor: 'purge',
    neuralVoice: 'en-US-SteffanNeural',
    text: 'Trooper down! Return fire — push forward!'
  },

  // --- 3 Commander Vance ("The Warden") Boss Taunts ---
  warden_spawn: {
    url: 'assets/audio/vo/warden_spawn.mp3',
    filter: 'radio',
    gain: 1.05,
    actor: 'warden',
    neuralVoice: 'en-US-GuyNeural',
    text: 'Directive 9 — terminate on sight! No witnesses leave this sector!'
  },
  warden_overheat: {
    url: 'assets/audio/vo/warden_overheat.mp3',
    filter: 'radio',
    gain: 1.05,
    actor: 'warden',
    neuralVoice: 'en-US-GuyNeural',
    text: 'Armor compromised — deploying smoke! Hold your fire lanes!'
  },
  warden_reinforce: {
    url: 'assets/audio/vo/warden_reinforce.mp3',
    filter: 'radio',
    gain: 1.05,
    actor: 'warden',
    neuralVoice: 'en-US-GuyNeural',
    text: 'Containment is absolute! Purge squad — converge on target!'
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
  voss_ch1: 'voss_log1',
  voss_log2: 'voss_log1',
  voss_log3: 'voss_log1',
  voss_log4: 'voss_log1',
  voss_log5: 'voss_log1',
  voss_log6: 'voss_log1',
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
  const rawUpper = text.toUpperCase();
  const survivorHint: 'marcus' | 'elena' | 'leo' | 'talia' | 'jax' | null =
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

  // Commander Vance / Warden taunts & alerts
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
  if (
    norm.includes('target sighted') ||
    norm.includes('positive carrier') ||
    norm.includes('hostile immune') ||
    norm.includes('bio scan positive') ||
    norm.includes('carrier in the open')
  ) {
    return 'purge_spot_player';
  }
  if (
    norm.includes('infected on our flank') ||
    norm.includes('swarm closing') ||
    norm.includes('infected contact') ||
    norm.includes('hostiles inbound')
  ) {
    return 'purge_spot_infected';
  }
  if (
    norm.includes('moving to cover') ||
    norm.includes('bounding up') ||
    norm.includes('flanking target') ||
    norm.includes('sweeping last known')
  ) {
    return 'purge_flank';
  }
  if (norm.includes('reloading') || norm.includes('changing mag') || norm.includes('dry')) {
    return 'purge_reload';
  }
  if (norm.includes('trooper down') || norm.includes('man down') || norm.includes('squad member down')) {
    return 'purge_man_down';
  }

  // Aegis Intercom alerts & gate transit
  if (norm.includes('attention ward 5') || norm.includes('capillary flare')) {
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

  // Dr. Voss Radio
  if (norm.includes('carrier wave locked') || norm.includes('35 seconds')) {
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
    norm.includes('kestrel command') ||
    norm.includes('asymptomatic') ||
    norm.includes('forearm capillary') ||
    norm.includes('specimen 0 wasn t') ||
    norm.includes('sealed sterilization') ||
    norm.includes('clinical ledger') ||
    norm.includes('aegis clean team') ||
    norm.includes('false positive')
  ) {
    return 'voss_log1';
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
    norm.includes('45 seconds')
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
