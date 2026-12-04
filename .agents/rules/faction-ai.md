---
trigger: model_decision
description: "Apply when creating or editing enemy AI, faction hostility, stealth sensors, sound propagation, or the AI Director."
---

# Three-Way Faction AI Rules

- Maintain three mutually hostile factions: `PLAYER_IMMUNE`, `INFECTED`, and `PURGE_CORPS`.
- Order AI perception checks from cheapest to most expensive: squared distance -> FOV cone dot product -> `three-mesh-bvh` raycast. Update sensors at 5 Hz staggered across actors.
- Acoustic stimuli must broadcast `(origin, radius, intensity)` so zombies and humans investigate the sound's origin rather than teleporting aggro onto the player.
- Purge Corps squads share a Squad Blackboard (`lastKnownTargetPos`, `alertState`) and shift irreversibly from `PATROL` to `SWEEP_ALERT` once combat begins.
- Respect fixed actor pools: max 18 active infected and max 8 active Purge Corps troopers simultaneously.
