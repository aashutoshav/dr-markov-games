# Spec: Simple Tag with per-agent networks (Steps 1–2) — V1

Status: implemented (2026-12-01)

## Objective

Repeat Steps 1–2 (nominal MAPPO and Average-reward MAPPO) on VMAS Simple Tag 2v2 with a separate actor and critic for every agent, following the team's 2026-11 decisions: longer training, saved training curves for the report, GIFs, and about 5 evaluation seeds. Results are for the report and the meeting on Tuesday 2026-11-24.

Current behavior (merged in #2): two-team self-play in [train_tag.py](train_tag.py), one learner per team with a shared actor (one-hot IDs) and one team critic, 20M frames, 5 training seeds, 5 eval seeds. Eval catches were still falling at 16–20M frames.

## Decisions

| Topic | Decision |
|---|---|
| Scope | Steps 1–2 only: no wind, no Nature, no best response |
| Networks | One network per team (changed 2026-11-24): predators share one actor and critic, prey share another, nothing is shared across teams (`separate_networks: false`). The per-agent option (`true`) stays implemented and tested |
| Actor input | Own observation plus a one-hot agent ID; with per-agent networks, own observation only (18 / 16) |
| Critic input | The agent's team's concatenated observations (36 / 32), as now |
| Reward | Team mean, as now: predators 10·C, prey −10·C/2 each |
| Training settings | Same as the first Step 1 runs: 600 envs (set explicitly; `base.yaml` now defaults to 1,200), 100-step rollouts (60k frames per update), 45 epochs, 4,096-step minibatches, Adam lr 5e-5, [256, 256] tanh networks; MAPPO with γ 0.99, λ 0.9, value normalization and time-limit bootstrapping; Average-reward MAPPO with its Step 2 settings (λ 0.9, α 0.1, ν 0.1, no value normalization); in-training eval on 200 envs every 2 updates |
| Length | 40M frames per run (Step 1 used 10M; this round asks for longer curves) |
| Seeds | 5 training seeds (0–4); 5 eval seeds (20000–20004) × 200 episodes |

## Assumptions (correct before planning)

1. Runs execute on PACE Phoenix as a 10-task array (free `embers` QOS, account `gts-awu36`, L40S GPUs): separate networks train at about 5.3k frames/s on the laptop (update 8.8 s vs 5.5 s per 60k frames for shared), so all 10 runs would need 19–21 h locally. Each task trains, evaluates and (seed 0) renders its GIF.
2. The switch is `algo.separate_networks` (default `false`) in both algo YAMLs; `false` keeps today's behavior exactly.
3. Work happens on branch `feat/tag-separate-networks` and merges through a PR, as #2 did.
4. Tag checkpoints and `runs/` stay out of git, as in Step 3.

## Tech Stack

Python 3.12, PyTorch 2.14 (CUDA 13.0), VMAS 1.5.2, PyYAML, TensorBoard, Pillow for GIFs, matplotlib through `uv run --with matplotlib`, pytest 9. No new dependencies.

## Commands

```bash
uv sync
uv run pytest
uv run python train_tag.py algo=mappo seed=0 \
  run.num_envs=600 run.total_frames=40000000 run.name=tag_team_mappo_none_s0
uv run python train_tag.py algo=avg_reward_mappo seed=0 \
  run.num_envs=600 run.total_frames=40000000 run.name=tag_team_avg_reward_mappo_none_s0
uv run python eval_tag.py --adv runs/tag_team_mappo_none_s0/checkpoints/final.pt --deltas 0 --out runs/tag_team_mappo_none_s0/eval_grid.json
uv run python render_tag.py --adv runs/tag_team_mappo_none_s0/checkpoints/final.pt --mode none --episodes 2 --out runs/videos/mappo_none_test-none.gif
uv run --with matplotlib --with scipy python scripts/summarize_tag_separate.py --runs runs --out results/tag_team
```

## Project Structure

| Path | Change |
|---|---|
| `algos/separate.py` | New: per-agent learner for both MAPPO and Average-reward MAPPO |
| `algos/mappo.py` | Move the PPO actor loop into a function both learners share; results unchanged |
| `utils/tag.py` | Build and load the per-agent learner |
| `train_tag.py` | Values and advantages carry an agent axis when networks are separate |
| `configs/algo/*.yaml` | Add `separate_networks: false` (read only by `train_tag.py`) |
| `scripts/summarize_tag_separate.py` | New: curves and tables for the new runs; `summarize_tag.py` stays Step 3's |
| `tests/test_tag_separate.py` | New tests |
| `results/tag_team/` | New: `RESULTS.md`, curve PNG and CSV, tables |
| `docs/assets/tag_team/` | New: GIFs |
| `README.md` | Short new section |

## Code Style

Match the existing code: type hints, YAML configs with strict overrides, few and short comments, no docstring walls. Keep the team-level interface that `train_tag.py`, `eval_tag.py` and `render_tag.py` already call:

```python
u, logp = learner.act(obs)       # obs [E, N, D] -> u [E, N, A], logp [E, N]
action = learner.env_action(u)
values = learner.value(obs)      # [E] shared critic, [E, N] separate critics
stats = learner.update(batch)    # adv and returns [T, E] or [T, E, N]
```

## Testing Strategy

pytest under `tests/`, run on CPU. New tests:

- The 4 agents have disjoint parameters: updating one agent's actor leaves the others' outputs unchanged.
- Actor and critic input sizes match the table above for both teams.
- `act`, `value` and `update` shapes are correct for both learner types.
- A checkpoint saved with separate networks loads through `load_team` and gives identical deterministic actions.
- `eval_tag.py` and `render_tag.py` run on a separate-network checkpoint, and on a match that mixes a shared-network team with a separate-network team.
- A 1,000-frame `train_tag.py` smoke run passes for both algorithms with `separate_networks=true`.

The existing suite must still pass.

## Boundaries

- **Always:** run `uv run pytest` before each commit; use the same eval seeds for every run; report mean ± std across training seeds; record the exact command of every run; keep comments minimal.
- **Ask first:** changing any training setting away from the Step 1 values; changing Spread code paths, Step 3 results or reward definitions; adding dependencies; pushing or opening the PR; using PACE.
- **Never:** commit Tag checkpoints or `runs/`; overwrite `results/tag_step3/`; force-push; commit secrets.

## Success Criteria

1. With `separate_networks=true`, both algorithms train 4 independent actors and 4 critics with the input sizes above.
2. With `separate_networks=false`, a fixed-seed 2-update run gives the same `metrics.jsonl` as before the change.
3. 10 runs finish: 2 algorithms × 5 seeds × 40M frames, no wind, one network per team.
4. Each run is evaluated on 1,000 deterministic episodes (5 eval seeds × 200), no wind.
5. `results/tag_team/` holds:
   - training curves of eval catches, per-team return and entropy against frames (mean ± std over 5 seeds), as PNG and CSV;
   - a final table of catches and team returns, with a Welch t-test of MAPPO against Average-reward MAPPO;
   - ĝ and mean V for each Average-reward team.
6. GIFs of the seed-0 pair of each algorithm (no wind, 2 episodes, eval seed 10000) are in `docs/assets/tag_team/`.
7. The README gains a concise section with the table, one curve figure and the GIFs.
8. `uv run pytest` passes.

## Out of Scope (Deferred)

- Step 3 with separate networks (DR winds, Gate 0, cross-play): it exists with shared networks.
- Step 4 Nature training on Tag: `train_robust.py` supports only Spread.
- Per-agent best-response exploitability.
- Critics that see all 4 agents, and per-agent prey rewards.
- Rerunning shared networks to 40M for a like-for-like comparison.
- Runs longer than 40M frames.

## Open Questions

1. Should shared-network runs also go to 40M at these settings (another ~14 h of runs) so the two network designs can be compared directly? Step 3's shared runs most likely used `base.yaml`'s default of 1,200 envs, so their curves are not a like-for-like baseline.
2. ~~Laptop or PACE?~~ Decided 2026-11-23: PACE.
