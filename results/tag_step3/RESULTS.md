# Simple Tag Step 3 results

Catches per 100-step episode (higher = predators win more). Mean ± std across training seeds; each seed's value is the mean over 1000 deterministic episodes on 5 fixed eval seeds.

## MAPPO: each trained pair on the shared test grid

| Train wind | n | none 0.0 | constant 0.3 | boundary 0.3 | noise 0.3 | constant 1.0 | boundary 1.0 |
|---|---|---:|---:|---:|---:|---:|---:|
| none | 5 | 4.07 ± 0.61 | 5.63 ± 0.50 | 6.41 ± 0.52 | 3.86 ± 0.51 | 8.55 ± 1.02 | 9.20 ± 1.09 |
| constant | 5 | 4.50 ± 0.65 | 5.86 ± 0.79 | 6.47 ± 0.63 | 4.35 ± 0.61 | 9.06 ± 0.99 | 8.65 ± 1.02 |
| boundary | 5 | 4.63 ± 0.46 | 5.90 ± 0.32 | 6.88 ± 0.47 | 4.44 ± 0.50 | 10.13 ± 0.79 | 8.43 ± 0.71 |
| noise | 5 | 4.24 ± 0.55 | 5.35 ± 0.69 | 5.96 ± 0.43 | 4.14 ± 0.52 | 7.15 ± 0.97 | 8.63 ± 1.35 |

## Avg-reward MAPPO: each trained pair on the shared test grid

| Train wind | n | none 0.0 | constant 0.3 | boundary 0.3 | noise 0.3 | constant 1.0 | boundary 1.0 |
|---|---|---:|---:|---:|---:|---:|---:|
| none | 5 | 5.75 ± 0.96 | 7.19 ± 1.00 | 7.57 ± 0.84 | 5.47 ± 1.21 | 8.97 ± 1.00 | 8.90 ± 0.54 |
| constant | 5 | 5.41 ± 0.76 | 7.13 ± 0.72 | 8.08 ± 0.42 | 5.18 ± 0.76 | 10.98 ± 1.49 | 9.23 ± 1.39 |
| boundary | 5 | 5.43 ± 0.29 | 7.20 ± 0.69 | 8.74 ± 0.59 | 4.94 ± 0.39 | 12.29 ± 1.12 | 9.23 ± 1.16 |
| noise | 5 | 5.43 ± 0.88 | 6.80 ± 0.71 | 7.32 ± 0.39 | 5.24 ± 0.88 | 8.92 ± 0.78 | 8.72 ± 1.49 |

## Gate 0: nominal pairs under constant wind

| Algo | n | δ=0 | δ=0.3 | δ=0.5 | δ=1.0 | Δ(0.3) | Δ(1.0) |
|---|---|---:|---:|---:|---:|---:|---:|
| MAPPO | 5 | 4.07 ± 0.61 | 5.63 ± 0.50 | 6.38 ± 0.50 | 8.55 ± 1.02 | 1.55 ± 0.35 | 4.48 ± 1.09 |
| Avg-reward MAPPO | 5 | 5.75 ± 0.96 | 7.19 ± 1.00 | 7.52 ± 0.76 | 8.97 ± 1.00 | 1.44 ± 0.27 | 3.22 ± 0.26 |

Δ is the paired per-seed change from δ=0 (same policies, same eval seeds).

## Cross-play: DR-trained team vs nominal opponent (same algo and seed)

Compare each row with nominal-vs-nominal at the same test condition. For DR predators, higher is better; for DR prey, lower is better.

### MAPPO

| Matchup | test: none | constant 0.3 | boundary 0.3 | noise 0.3 | constant 1.0 |
|---|---:|---:|---:|---:|---:|
| nominal vs nominal | 4.07 ± 0.61 | 5.63 ± 0.50 | 6.41 ± 0.52 | 3.86 ± 0.51 | 8.55 ± 1.02 |
| DR-constant predators vs nominal prey | 8.63 ± 7.24 | 10.77 ± 6.10 | 12.03 ± 5.05 | 8.16 ± 6.79 | 13.80 ± 4.07 |
| nominal predators vs DR-constant prey | 5.54 ± 0.97 | 6.31 ± 0.91 | 6.43 ± 0.73 | 5.41 ± 0.95 | 7.43 ± 0.49 |
| DR-boundary predators vs nominal prey | 26.82 ± 39.57 | 28.00 ± 37.99 | 28.53 ± 35.11 | 24.91 ± 37.16 | 23.47 ± 18.19 |
| nominal predators vs DR-boundary prey | 11.85 ± 14.57 | 11.21 ± 11.70 | 10.77 ± 11.04 | 11.30 ± 13.58 | 8.65 ± 5.45 |
| DR-noise predators vs nominal prey | 16.94 ± 11.18 | 16.84 ± 10.57 | 16.46 ± 9.46 | 15.94 ± 10.72 | 14.40 ± 6.48 |
| nominal predators vs DR-noise prey | 6.41 ± 1.34 | 7.31 ± 0.91 | 7.77 ± 0.68 | 6.37 ± 1.37 | 8.51 ± 1.55 |

### Avg-reward MAPPO

| Matchup | test: none | constant 0.3 | boundary 0.3 | noise 0.3 | constant 1.0 |
|---|---:|---:|---:|---:|---:|
| nominal vs nominal | 5.75 ± 0.96 | 7.19 ± 1.00 | 7.57 ± 0.84 | 5.47 ± 1.21 | 8.97 ± 1.00 |
| DR-constant predators vs nominal prey | 13.95 ± 16.08 | 16.34 ± 14.48 | 17.77 ± 13.67 | 13.38 ± 15.16 | 18.00 ± 6.98 |
| nominal predators vs DR-constant prey | 12.67 ± 13.09 | 13.13 ± 12.72 | 12.65 ± 10.86 | 11.90 ± 12.13 | 11.34 ± 6.30 |
| DR-boundary predators vs nominal prey | 49.62 ± 49.83 | 48.43 ± 45.46 | 47.43 ± 42.09 | 46.73 ± 46.88 | 33.98 ± 19.79 |
| nominal predators vs DR-boundary prey | 19.26 ± 19.51 | 19.55 ± 18.48 | 18.82 ± 17.12 | 18.15 ± 17.70 | 14.36 ± 10.13 |
| DR-noise predators vs nominal prey | 14.83 ± 14.30 | 15.28 ± 12.24 | 15.17 ± 11.70 | 13.78 ± 12.35 | 14.19 ± 7.07 |
| nominal predators vs DR-noise prey | 11.30 ± 5.70 | 11.69 ± 4.94 | 11.75 ± 4.74 | 10.72 ± 5.09 | 10.84 ± 2.10 |

## Training curves

![curves_mappo](curves_mappo.png)
![curves_avg_reward_mappo](curves_avg_reward_mappo.png)

## Replays

Seed-0 pair of each run, 2 episodes, eval seed 10000. Red = predators, green = prey, grey = landmarks, black arrows = wind force on each agent.

| Policy (train wind) | Test condition | Catches per episode | Replay |
|---|---|---|---|
| Avg-reward MAPPO (boundary) | constant δ=0.5 | 9, 9 | <img src="../../docs/assets/step3_tag/avg_reward_mappo_boundary_test-constant0.5.gif" width="260"> |
| Avg-reward MAPPO (none) | constant δ=1.0 | 0, 25 | <img src="../../docs/assets/step3_tag/avg_reward_mappo_none_test-constant1.0.gif" width="260"> |
| Avg-reward MAPPO (none) | no wind | 5, 1 | <img src="../../docs/assets/step3_tag/avg_reward_mappo_none_test-none.gif" width="260"> |
| MAPPO (none) | no wind | 4, 1 | <img src="../../docs/assets/step3_tag/mappo_none_test-none.gif" width="260"> |
