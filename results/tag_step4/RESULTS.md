# Simple Tag Step 4: learned Nature and shared-pool evaluation

Completed: 10 Nature-trained runs (2 algorithms × 5 seeds, 20M transitions each),
evaluated alongside the 40 supplied Step 3 nominal/domain-randomized runs.

## Main finding

On this common saved-opponent/attack bank, learned-Nature training did not
outperform the domain-randomized baselines. Boundary DR had the lowest mean
catch count under the Nature pool for both algorithms. Results vary widely
across training seeds; the tables do not establish statistical significance
or a consistent advantage of average-reward MAPPO over MAPPO.

## Evaluation protocol

- VMAS Simple Tag: 2 predators, 2 prey, 2 collidable landmarks; 100-step episodes.
- All 50 prey policies face the SAME 50 predator policies.
- 14 wind conditions: zero; constant, boundary and noise; all 10 saved Nature policies.
- Every nonzero disturbance uses delta=0.3 relative to each agent's own force limit
  (maximum force norm 0.9 for predators, 1.2 for prey), independently per agent.
- Team actions are deterministic; Nature actions are sampled. Nature attacks prey.
- Evaluation seeds 50000/50001, 128 episodes each: 256 episodes per condition.
- Initial layouts and disturbance random streams are paired across focal prey.
- 35,000 conditions, 70,000 condition/seed rows, 8.96M episodes, 896M evaluation transitions.

**Metric:** cumulative predator–prey contacts per 100-step episode. A contact
can be counted again on later steps. Lower is better for prey; this is not
a win rate or the number of distinct prey caught. With the default rewards,
prey team episode return is -5 times this count.

**Aggregation:** first average episodes/evaluation seeds per condition, then
give all predators equal weight within each prey. Nature scores additionally
give the 10 attackers equal weight (500 predator/Nature combinations per prey).
Finally report mean ± SAMPLE standard deviation over the 5 prey training seeds
for each algorithm AND training condition. Evaluation episodes are not treated
as independent training runs. Zero and sampled-wind scores stay separate.

## Main results

All values below are mean ± standard deviation across five training seeds.

| Training condition | MAPPO: zero wind | MAPPO: Nature pool | Avg MAPPO: zero wind | Avg MAPPO: Nature pool |
|---|---:|---:|---:|---:|
| Nominal (no wind) | 33.19 ± 18.63 | 41.50 ± 16.89 | 32.72 ± 26.06 | 40.83 ± 23.12 |
| DR: constant | 26.66 ± 13.38 | 36.18 ± 14.67 | 24.98 ± 19.20 | 33.12 ± 17.64 |
| DR: boundary | 15.13 ± 10.36 | 22.42 ± 9.15 | 16.51 ± 13.72 | 25.30 ± 15.27 |
| DR: noise | 14.80 ± 18.56 | 23.32 ± 16.40 | 21.32 ± 20.33 | 30.90 ± 17.73 |
| Learned Nature (Step 4) | 34.21 ± 23.00 | 39.74 ± 17.56 | 38.43 ± 29.35 | 43.22 ± 25.75 |

### Sampled-wind evaluations

**MAPPO**

| Training condition | Constant test | Boundary test | Noise test |
|---|---:|---:|---:|
| Nominal (no wind) | 33.00 ± 17.02 | 31.88 ± 15.82 | 30.85 ± 17.39 |
| DR: constant | 25.69 ± 12.07 | 24.76 ± 11.04 | 24.48 ± 12.02 |
| DR: boundary | 15.37 ± 8.95 | 15.07 ± 7.89 | 14.00 ± 9.21 |
| DR: noise | 15.86 ± 17.51 | 16.19 ± 16.35 | 14.21 ± 17.77 |
| Learned Nature (Step 4) | 33.88 ± 21.07 | 32.79 ± 19.37 | 32.52 ± 21.94 |

**Average-reward MAPPO**

| Training condition | Constant test | Boundary test | Noise test |
|---|---:|---:|---:|
| Nominal (no wind) | 32.40 ± 23.69 | 31.56 ± 21.96 | 30.72 ± 24.63 |
| DR: constant | 24.81 ± 17.27 | 24.06 ± 15.84 | 23.14 ± 17.55 |
| DR: boundary | 16.95 ± 12.70 | 16.72 ± 11.60 | 15.42 ± 12.66 |
| DR: noise | 21.98 ± 18.65 | 21.92 ± 17.14 | 19.71 ± 18.59 |
| Learned Nature (Step 4) | 37.61 ± 27.36 | 36.53 ± 25.72 | 36.60 ± 27.89 |

### Difficult Nature conditions

For each prey, average the 50 hardest of its 500 predator/Nature combinations;
then aggregate across the five training seeds. This is NOT the worst 10% of episodes.

| Training condition | MAPPO: worst 10% conditions | Avg MAPPO: worst 10% conditions |
|---|---:|---:|
| Nominal (no wind) | 86.69 ± 28.77 | 83.87 ± 41.45 |
| DR: constant | 82.63 ± 31.79 | 75.60 ± 34.71 |
| DR: boundary | 57.01 ± 25.35 | 61.25 ± 37.13 |
| DR: noise | 49.39 ± 35.15 | 69.51 ± 30.56 |
| Learned Nature (Step 4) | 90.23 ± 31.39 | 85.56 ± 44.07 |

## Interpretation and limits

- Co-trained matchup scores cannot isolate prey quality: both opponent strength
  and co-adaptation affect them. The shared pool gives every prey the same opponents.
- The pool is finite and includes co-trained opponents/attackers. This is not a
  freshly trained best-response evaluation or a robustness guarantee.
- Step 3 and Step 4 differ in more than Nature: Step 3 used constant LR, 1200 envs,
  19.92M transitions and 224,100 Adam steps per team network; Step 4 used linear LR,
  1000 envs, 20M transitions and 225,000 Adam steps. Both used rollout length 100,
  45 epochs and minibatches of 4096. Do not attribute the differences solely to Nature.
- Each side has its own team actor and critic. Nature uses negative prey advantage
  with no separate critic: three actors, two critics, one shared rollout per update.
- These shared-pool scores cannot be compared directly with Step 3's original
  co-trained-pair tables.

## Files

- `algorithm_training_summary.csv`: all mean/std results, grouped by algorithm and training method.
- `comparison_overview.csv`: compact wide version of the main results.
- `prey_scores.csv`: all 50 per-prey scores.
- `prey_predator_{zero,nature}_matrix.csv`: 50×50 matrices; Nature matrix averages ten attackers.
- `training_group_matchups.csv`: breakdown by prey and predator training groups.
- `evaluation_cells.csv.gz`: all 70,000 raw cell/seed means, episode std, p95 and maximum.
- `model_inventory.csv`: logical checkpoint references and SHA256 hashes; weights are not included.
- `training_audit.csv`: actual frame/update/LR differences for all 50 models.
- `formal_training/`: 10-run summaries, learning histories, portable configs and source hashes.
- `curves_eval_catches.png`, `curves_predator_entropy.png`, `curves_prey_entropy.png`: Nature training curves, with five-seed means and sample standard deviations; online evaluation uses co-trained pairs.
- `data_manifest.json`: file sizes and SHA256 hashes for this published bundle.

## Re-evaluate saved checkpoints

```bash
uv run python scripts/eval_tag_step3_step4.py --out runs/tag_joint_eval_20261125 --archive runs/imports/tag_step3_checkpoints.zip --formal runs/tag_nature_linear_20m_20261124
```

Re-evaluation needs the external Step-3 archive (40 checkpoints/configs) and
the completed Step-4 run directory (10 checkpoints, configs and its run manifest).
`balance/`, model weights, imported
archives, process logs and episode-level chunk files stay local under ignored paths.
