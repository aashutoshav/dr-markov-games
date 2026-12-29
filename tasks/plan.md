# Implementation Plan: Simple Tag with per-agent networks (Steps 1–2)

Source spec: [SPEC.md](../SPEC.md)

## Overview

Update 2026-11-24: the runs use one network per team (shared by teammates only); the per-agent option stays implemented and tested.


Give each of the 4 Simple Tag agents its own actor and critic, behind `algo.separate_networks`, for both MAPPO and Average-reward MAPPO. Then train 2 algorithms × 5 seeds for 40M frames at the Step 1 settings, evaluate on 5 eval seeds, and publish curves, tables and GIFs. The code goes in tonight so the runs finish before the meeting on Tuesday 2026-11-24.

## Architecture Decisions

- **One learner object per team, with an agent axis.** `SeparateMAPPO` keeps MAPPO's interface (`act`, `env_action`, `critic`, `value_norm`, `value`, `update`, `state_dict`). Values and advantages gain an agent axis, so `collect()`, `eval_tag.py` and `render_tag.py` stay unchanged.
- **Inputs.** Actors use `Actor(obs_dim, 0, …)`: own observation, no ID. Critics use `Critic(N·obs_dim)`: the team's observations.
- **Shared PPO step.** MAPPO's actor loop moves into `fit_actor(...)` in `algos/mappo.py`. Both learners call it, as both already call `fit_critic`. A fixed-seed regression check must show identical metrics; if it doesn't, the per-agent learner gets its own copy instead.
- **Checkpoints.** New learner types `separate_mappo` and `separate_avg_reward_mappo` are registered in `utils/tag.LEARNERS`, so `load_team` and mixed shared/separate matches work without new flags.
- **Config.** `separate_networks: false` goes in both algo YAMLs. Only `train_tag.py` reads it, so Spread code paths are untouched.
- **Summaries.** A new `scripts/summarize_tag_separate.py`; Step 3's `summarize_tag.py` is left alone.
- **Run length.** 40M frames at 60k frames per update is 666 updates, or 39.96M frames.

## Task List

Details for each task are in [todo.md](todo.md).

### Phase 1: Foundation
- [x] Task 1: Branch and record regression baselines
- [x] Task 2: Share the PPO actor step (pure refactor)

### Checkpoint: Foundation
- [x] Baselines identical; `uv run pytest` passes

### Phase 2: Per-agent learners
- [x] Task 3: Separate-network MAPPO on Tag, from config through checkpoint
- [x] Task 4: Separate-network Average-reward MAPPO
- [x] Task 5: Eval, render and mixed matches on separate checkpoints

### Checkpoint A: ready to launch
- [x] `uv run pytest` passes; baselines still identical
- [x] GPU throughput measured: 5.3k frames/s alone, ~6k combined for 3 concurrent runs, so 19–21 h locally
- [x] Go/no-go: the human chose PACE (2026-11-23)

### Phase 3: Experiments and results
- [x] Task 6: Launch the 10 training runs
- [x] Task 7: Summary script (built on partial runs while Task 6 trains)
- [x] Task 8: Evaluate the runs and render GIFs
- [x] Task 9: Results, README and spec status

### Checkpoint: Complete
- [x] All spec success criteria met; `uv run pytest` passes
- [ ] Human review; ask before pushing the branch or opening the PR

## Timeline

| When | What |
|---|---|
| Mon 2026-11-23, evening | Tasks 1–5, Checkpoint A, submit Task 6 to PACE |
| Overnight | 10 PACE array tasks train, evaluate and render (about 2–3 h each once scheduled); Task 7 built meanwhile |
| Tue 2026-11-24, morning | Tasks 8–9, final review |

## Parallelization

- Task 7 runs alongside Task 6.
- Tasks 3–5 are sequential because they share `algos/separate.py` and the test file.
- Task 8's evaluation can start on each run as soon as it finishes.

## Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| The refactor changes numerics | High | Bitwise comparison against the Task 1 baselines; fall back to a local copy of the loop |
| Separate learners train slower than shared | Med | Measure at Checkpoint A; adjust concurrency; ask before cutting seeds or using PACE |
| A closed terminal or laptop sleep kills overnight runs | High | Launch with `setsid nohup`; keep the laptop on power and awake; each run logs every update, so losses are visible |
| 3 concurrent runs exceed GPU memory | Low | Check `nvidia-smi` after launch; drop to 2 |
| Self-play blowups (episodes near 100 catches) skew means | Med | Report medians beside means, as Step 3 did |
| Runs not finished by the meeting | Med | The summarizer works on partial runs and reports n and frames reached |

## Open Questions

- Rerunning shared networks to 40M is deferred unless you ask (spec Open Question 1).
- Runs go to PACE (decided 2026-11-23); the human submits the array job.
