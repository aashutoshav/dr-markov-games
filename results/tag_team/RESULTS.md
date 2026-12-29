# Simple Tag Steps 1–2 at 40M frames

2 predators vs 2 prey; one actor and critic per team, shared by teammates; team-mean rewards; Step 1 training settings; 40M frames per run. Finished runs: MAPPO 5, Avg-reward MAPPO 5. Curves reach MAPPO 40.0M, Avg-reward MAPPO 40.0M.

## Final evaluation

Final deterministic evaluation, no wind: 1000 episodes per run over 5 eval seeds. Mean ± std across training seeds; higher catches means the predators win more.

| Algorithm | n | Catches / episode | Median catches | Predator return | Prey return |
|---|---|---:|---:|---:|---:|
| MAPPO | 5 | 1.57 ± 0.29 | 1.62 | 15.69 ± 2.88 | -7.84 ± 1.44 |
| Avg-reward MAPPO | 5 | 3.38 ± 1.07 | 3.80 | 33.80 ± 10.72 | -16.90 ± 5.36 |

Welch's t-test on per-seed catches, MAPPO vs Avg-reward MAPPO: t = -3.65, p = 0.017.

## Average-reward diagnostics

Final gain estimate ĝ and running mean value v̄, against the team's reward per step in the last batch. Mean ± std across training seeds.

| Learner | ĝ | Team reward / step | v̄ |
|---|---:|---:|---:|
| Predator | 0.32 ± 0.10 | 0.31 ± 0.11 | -2.39 ± 0.70 |
| Prey | -0.16 ± 0.05 | -0.15 ± 0.05 | 1.17 ± 0.42 |

## Training curves

![curves](curves.png)

## Replays

Seed-0 pair, 2 episodes, eval seed 10000, no wind. Red = predators, green = prey.

| Algorithm | Catches per episode | Replay |
|---|---|---|
| MAPPO | 0, 2 | <img src="../../docs/assets/tag_team/mappo_none_test-none.gif" width="260"> |
| Avg-reward MAPPO | 4, 5 | <img src="../../docs/assets/tag_team/avg_reward_mappo_none_test-none.gif" width="260"> |
