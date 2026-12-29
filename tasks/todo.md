# Tasks: Simple Tag with per-agent networks

Spec: [SPEC.md](../SPEC.md) · Plan: [plan.md](plan.md)

## Phase 1: Foundation

- [x] **Task 1: Branch and record regression baselines**
  - Description: Create `feat/tag-separate-networks` from `main` and commit the spec and plan. Before any code changes, record fixed-seed CPU runs (2 updates, 8 envs, rollout 10, 2 epochs) of `train_tag.py` for both algorithms and of `train.py`.
  - Acceptance:
    - [x] The branch has one commit containing `SPEC.md` and `tasks/`
    - [x] Three baseline `metrics.jsonl` files are saved in the scratchpad
  - Verify: `git log --oneline -1`; the baseline files exist
  - Dependencies: none
  - Files: `SPEC.md`, `tasks/plan.md`, `tasks/todo.md`
  - Scope: XS

- [x] **Task 2: Share the PPO actor step (pure refactor)**
  - Description: Move the loop in `MAPPO.update_actor` into `fit_actor(actor, optimizer, actor_input, batch, cfg)` beside `fit_critic`, and make `update_actor` call it.
  - Acceptance:
    - [x] All three baselines reproduce bit for bit (every key except `time/fps`)
    - [x] `uv run pytest` passes
  - Verify: rerun the Task 1 commands and diff them; `uv run pytest`
  - Dependencies: Task 1
  - Files: `algos/mappo.py`
  - Scope: XS
  - Fallback: if the metrics differ, revert, and give Task 3 its own copy of the loop

### Checkpoint: Foundation
- [x] Baselines identical; `uv run pytest` passes

## Phase 2: Per-agent learners

- [x] **Task 3: Separate-network MAPPO on Tag, from config through checkpoint**
  - Description:
    - `SeparateMAPPO` in `algos/separate.py`. Each agent has an `Actor(obs_dim, 0, …)`, a `Critic(N·obs_dim)`, a ValueNorm and two Adam optimizers.
    - Same interface as MAPPO, with an agent axis: `act` gives `u [E, N, A]` and `logp [E, N]`, `critic(state)` and `value(obs)` give `[…, N]`, and `update` takes `adv` and `returns` shaped `[T, E, N]`. Learner type `separate_mappo`.
    - `separate_networks: false` in `configs/algo/mappo.yaml`.
    - `build_agents` and `LEARNERS` in `utils/tag.py` pick the new learner.
    - `train_tag.advantages()` broadcasts the team reward and `done` over agents. Team-level metric keys stay the same, and per-agent keys are added.
  - Acceptance:
    - [x] With the flag on, the 4 agents have disjoint parameters, actor inputs of 18 / 16, and critic inputs of 36 / 32
    - [x] A saved checkpoint loads through `load_team` and gives identical deterministic actions
    - [x] With the flag off, the Task 1 baselines are still identical
  - Verify: `uv run pytest tests/test_tag_separate.py tests/test_tag.py`; the baseline diff
  - Dependencies: Task 2
  - Files: `algos/separate.py`, `configs/algo/mappo.yaml`, `utils/tag.py`, `train_tag.py`, `tests/test_tag_separate.py`
  - Scope: M

- [x] **Task 4: Separate-network Average-reward MAPPO**
  - Description:
    - `SeparateAvgRewardMAPPO` adds per-agent ĝ and v̄ (shape `[N]`), `update_average_statistics` over `[T, E, N]`, and a per-agent target shift of ν·v̄_i (divided by σ_i when value normalization is on). Learner type `separate_avg_reward_mappo`.
    - `separate_networks: false` in `configs/algo/avg_reward_mappo.yaml`.
    - `train_tag.py` logs `{team}/agent{i}/average_reward` and `{team}/agent{i}/average_value`, plus the team mean under the existing key.
  - Acceptance:
    - [x] A 1,000-frame CPU smoke run passes
    - [x] Each agent's ĝ moves toward its own batch mean
    - [x] A checkpoint round trip restores ĝ and v̄
  - Verify: `uv run pytest tests/test_tag_separate.py`
  - Dependencies: Task 3
  - Files: `algos/separate.py`, `configs/algo/avg_reward_mappo.yaml`, `train_tag.py`, `tests/test_tag_separate.py`
  - Scope: S

- [x] **Task 5: Eval, render and mixed matches on separate checkpoints**
  - Description: Add tests that run `eval_tag.main` and `render_tag` on separate-network checkpoints for both algorithms, and on a mixed match (shared predators against separate prey). Fix whatever fails.
  - Acceptance:
    - [x] Both scripts work on separate and mixed checkpoints with no new flags
    - [x] The existing Tag tests still pass
  - Verify: `uv run pytest tests/test_tag_separate.py tests/test_tag.py`
  - Dependencies: Task 4
  - Files: `tests/test_tag_separate.py`, possibly `utils/tag.py`
  - Scope: S

### Checkpoint A: ready to launch
- [x] `uv run pytest` passes; baselines identical
- [x] Measured 5.3k frames/s alone, ~6k combined for 3 concurrent runs: 19–21 h locally
- [x] Go/no-go: the human chose PACE

## Phase 3: Experiments and results

- [x] **Task 6: Launch the 10 training runs**
  - Status 2026-12-01: all 10 runs finished locally (seed 2 rerun after a WSL restart).
  - Description: A PACE array job (`scripts/tag_sep.sbatch`, kept out of git like other personal job files) runs `train_tag.py algo={mappo,avg_reward_mappo} seed={0..4} run.num_envs=600 run.total_frames=40000000 run.name=tag_team_{algo}_none_s{seed}` (one network per team, decided 2026-11-24), then Task 8's evaluation and GIF, writing to `~/scratch/marl_runs`. The human syncs the code, runs setup and submits.
  - Acceptance:
    - [x] 10 runs reach 39,960,000 frames
    - [x] Each run has `final.pt` and `eval.json`
  - Verify: after fetching the results, `ls runs/tag_team_*/eval.json | wc -l` gives 10; check the last `frames` in each `metrics.jsonl`
  - Dependencies: Checkpoint A
  - Files: none (`runs/` is ignored)
  - Scope: XS (mostly compute)

- [x] **Task 7: Summary script** (in parallel with Task 6)
  - Description: `scripts/summarize_tag_separate.py` writes `results/tag_team/` (`--prefix` selects the runs):
    - curves of eval catches, eval returns per team and entropy per team for both algorithms, mean ± std over seeds, truncated to the common frame count with n shown, as PNG and CSV;
    - a final table from each `eval_grid.json` (mean ± std and median across seeds) with a Welch t-test of MAPPO against Average-reward MAPPO;
    - per-agent ĝ and v̄ read from the checkpoints;
    - a GIF table;
    - `RESULTS.md`.
  - Acceptance:
    - [x] Runs on partial runs without errors
    - [x] Produces every output listed in spec success criterion 5
  - Verify: `uv run --with matplotlib --with scipy python scripts/summarize_tag_separate.py --runs runs --out results/tag_team`, then inspect the PNG
  - Dependencies: Task 4 (metric keys)
  - Files: `scripts/summarize_tag_separate.py`
  - Scope: S

- [x] **Task 8: Evaluate the runs and render GIFs**
  - Status 2026-12-01: done for all 10 runs.
  - Description:
    - `eval_tag.py --deltas 0` on every run: 1,000 episodes over seeds 20000–20004, written to `runs/<run>/eval_grid.json`.
    - `render_tag.py --mode none --episodes 2 --seed 10000` on the seed-0 run of each algorithm, written to `runs/videos/{algo}_none_test-none.gif`; the summarizer copies them to `docs/assets/tag_team/`.
  - Acceptance:
    - [x] 10 `eval_grid.json` files, each with 1,000 episodes
    - [x] 2 GIFs
  - Verify: count the files; open the GIFs
  - Dependencies: Task 6
  - Files: none (`runs/` is ignored)
  - Scope: XS

- [x] **Task 9: Results, README and spec status**
  - Description: Run the summarizer into `results/tag_team/`. Add a concise README section with the table, one curve figure, the GIFs and the commands. Set the spec status to `implemented`.
  - Acceptance:
    - [x] Spec success criteria 5–8 are met
    - [x] `uv run pytest` passes
  - Verify: read `results/tag_team/RESULTS.md` and the README section; `uv run pytest`
  - Dependencies: Tasks 7 and 8
  - Files: `results/tag_team/*`, `docs/assets/tag_team/*`, `README.md`, `SPEC.md`
  - Scope: S

### Checkpoint: Complete
- [x] All spec success criteria met
- [ ] Human review; ask before pushing the branch or opening the PR
