---
trigger: always_on
description: "Apply to EVERY task (rendering, assets, animation, code, QA). Read the active mistakes log before starting and never repeat a logged mistake."
---

# Learner Rule — Don't Repeat Logged Mistakes

1. Before starting any task, read the active `.agents/LESSONS_LEARNED.md` (`<= 12 KB` budget). For deep domain workflows (Blender FPS rigging/baking, procedural VFX/cinema archive, film-matte backdrops, Android UHD optimization, GLB compression), load the matching `.agents/skills/<name>/SKILL.md` on demand.
2. Treat every `**Rule:**` entry as a hard constraint for the task.
3. When the user, a reviewer, or a QA gate rejects output (or overrides a prior rule), log the root-cause fix at the top of the relevant section (`- [YYYY-MM-DD] **Mistake:** ... → **Rule:** ... (source: ...)`).
4. **Supersede, never contradict:** If a new lesson replaces an older rule (e.g., `mediump` replaced by `highp` + PMREM clamp), update or prune the superseded line immediately and keep `.agents/LESSONS_LEARNED.md` under `12 KB` by archiving completed milestone logs into skill `references/`.
5. In your final report, cite which lessons applied.
