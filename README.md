# DR-MAPPO: Distributionally Robust Markov Games with Average Reward

[![Paper](https://img.shields.io/badge/Report-DR-MAPPO_Paper.pdf-blue)](DR-MAPPO_Paper.pdf)
[![Python](https://img.shields.io/badge/Python-3.12%2B-blue)](pyproject.toml)
[![Simulator](https://img.shields.io/badge/Simulator-VMAS%201.5-green)](https://github.com/proroklab/VectorizedMultiAgentSimulator)

**Distributionally Robust Multi-Agent Proximal Policy Optimization (DR-MAPPO)** — a deep actor-critic framework for training cooperative and competitive multi-agent teams against an $L_2$-bounded adversarial **Nature** under both discounted and infinite-horizon average-reward criteria.

> **Report:** *Distributionally Robust Markov Games with Average Reward: From Theory to Applications* ([DR-MAPPO_Paper.pdf](DR-MAPPO_Paper.pdf))  
> **Authors:** Aashutosh Aripirala, Bhavini Jeloka, Hongming Zhang, Satvik Agrawal (Georgia Tech CS 4644/7643)

---

## Overview

Multi-agent reinforcement learning (MARL) policies such as MAPPO often degrade sharply under unmodeled dynamics shifts (e.g., persistent wind or drift), while standard discounted objectives ($\gamma < 1$) can induce myopic behavior in continuing tasks. Building on the Distributionally Robust Markov Game (DR-MG) formulation of Roch & Wang (2026), this repository implements:

1. **Discounted & Average-Reward MAPPO** (`mappo`, `avg_reward_mappo`): Shared decentralized tanh-Gaussian actors with a centralized critic $V_\phi(s_t)$, using either standard discounted GAE ($\gamma = 0.99$, ValueNorm, time-limit bootstrapping) or APO-style differential value estimation with an Average Value Constraint ($\gamma = 1$).
2. **Bounded Physical Disturbances & Domain Randomization**: Additive per-agent forces $w_t^i \in \mathbb{R}^2$ projected onto an $L_2$ ball $\|w_t^i\|_2 \le \delta \cdot u_{\max}$ (`none`, `constant`, `boundary`, and `noise` modes).
3. **Adversarial Nature Training (DR-MAPPO)**: A zero-sum game in which a learned Nature policy $w_\psi(s_t)$ observes the global state and applies $L_2$-bounded perturbations to minimize the team's return ($r^{\text{adv}}_t = -r^{\text{team}}_t$).
4. **Best-Response & Cross-Pool Evaluation**: Tools to freeze trained teams and evaluate them against fixed winds, random disturbances, saved Nature checkpoints, and freshly trained best-response attackers.

**Key Finding:** Across VMAS **Simple Spread** and **Simple Tag** (and the continuing **Battery Patrol** task in [DR-MAPPO_Paper.pdf](DR-MAPPO_Paper.pdf)), average-reward MAPPO matches or outperforms discounted MAPPO on navigation and self-play, and nominal policies degrade monotonically under persistent wind. However, co-training against a single learned Nature does not reliably outperform domain randomization over the same disturbance ball—Nature tends to lock onto a single disturbance mode, causing the team to specialize to that perturbation rather than generalize broadly.

---

## Policy Replays

### Simple Spread (3 agents, 3 landmarks, $\delta = 0.5$)
Robust Average-Reward MAPPO team evaluated over 500 steps (20 fps). Red arrows show applied disturbance forces.

<table>
  <tr>
    <th>Zero force</th>
    <th>Fixed wind (+x, &delta; = 0.5)</th>
  </tr>
  <tr>
    <td><img src="docs/assets/step4/zero.gif" alt="Robust Avg MAPPO with no external force" width="350"></td>
    <td><img src="docs/assets/step4/fixed.gif" alt="Robust Avg MAPPO under constant positive-x wind" width="350"></td>
  </tr>
  <tr>
    <th>Random force (&delta; = 0.5)</th>
    <th>Learned Nature (&delta; = 0.5)</th>
  </tr>
  <tr>
    <td><img src="docs/assets/step4/random.gif" alt="Robust Avg MAPPO under independent random forces" width="350"></td>
    <td><img src="docs/assets/step4/nature_mappo.gif" alt="Robust Avg MAPPO attacked by learned Nature" width="350"></td>
  </tr>
</table>

### Simple Tag (2 predators vs. 2 prey, $\delta = 0.3$)
Red circles are predators, green circles are prey, grey circles are landmarks, and black arrows show wind forces.

<table>
  <tr>
    <th>Avg MAPPO: no wind</th>
    <th>Avg MAPPO: constant wind</th>
    <th>Avg MAPPO: learned Nature</th>
  </tr>
  <tr>
    <td><img src="docs/assets/step4_tag/avg_reward_mappo_nature_s2_test-none.gif" alt="Nature-trained average-reward MAPPO pair with no wind" width="280"></td>
    <td><img src="docs/assets/step4_tag/avg_reward_mappo_nature_s2_test-constant.gif" alt="Nature-trained average-reward MAPPO pair under constant wind" width="280"></td>
    <td><img src="docs/assets/step4_tag/avg_reward_mappo_nature_s2_test-nature.gif" alt="Nature-trained average-reward MAPPO pair under its learned Nature" width="280"></td>
  </tr>
</table>

---

## Method Summary

- **Decentralized Actor & Centralized Critic** ([algos/mappo.py](algos/mappo.py)): Shared actor conditioned on local observation $o_t^i$ and one-hot agent ID, outputting a tanh-squashed Gaussian $a_t^i = u_{\max}\tanh(u_t^i)$. Centralized critic $V_\phi(s_t)$ takes concatenated observations. Updated with clipped PPO ($\epsilon = 0.2$).
- **Average-Reward Critic** ([algos/avg_reward_mappo.py](algos/avg_reward_mappo.py)): Differential TD residual $\delta_t = r_t - \hat{g} + V_\phi(s_{t+1}) - V_\phi(s_t)$ with running reward mean $\hat{g}$ ($\alpha = 0.1$) and APO's Average Value Constraint ($\nu = 0.1$) to prevent constant drift.
- **Disturbance Wrapper** ([envs/disturbances.py](envs/disturbances.py), [envs/perturbed_spread.py](envs/perturbed_spread.py), [envs/perturbed_tag.py](envs/perturbed_tag.py)): Injects bounded forces $u_{\text{net}}^i = a_t^i + w_t^i$ inside `process_action` prior to physics integration, projected to $\|w_t^i\|_2 \le \delta \cdot u_{\max}$.
- **Adversarial Nature** ([algos/nature.py](algos/nature.py)): Centralized diagonal-Gaussian PPO policy observing $s_t$ and outputting per-agent perturbations with a quadratic boundary penalty keeping the mean inside the $L_2$ ball.

---

## Quickstart

### Installation

```bash
uv sync
uv run pytest
```

### Training

All entry points load `configs/base.yaml` plus an algorithm config (`algo=mappo` or `algo=avg_reward_mappo`) and environment config (`env=spread` or `env=tag`). Parameters can be overridden via `key=value` on the CLI.

```bash
# 1. Nominal or Domain-Randomized MAPPO on Simple Spread
uv run python train.py algo=mappo env=spread seed=0

# 2. Average-Reward MAPPO on Simple Spread
uv run python avg_reward_train.py algo=avg_reward_mappo env=spread seed=0

# 3. Adversarial Team vs. Nature training (DR-MAPPO) on Simple Spread
uv run python train_robust.py algo=avg_reward_mappo env=spread seed=0

# 4. Self-play on Simple Tag (optionally with wind)
uv run python train_tag.py algo=avg_reward_mappo env=tag seed=0 env.wind=boundary env.delta=0.3

# 5. Joint Predator / Prey / Nature training on Simple Tag
uv run python train_tag_robust.py algo=avg_reward_mappo env=tag seed=0
```

Each run writes `runs/<name>/` containing `config.yaml`, `metrics.jsonl`, TensorBoard events, `checkpoints/final.pt`, and `eval.json`. View training curves with:

```bash
uv run tensorboard --logdir runs
```

### Evaluation & Rendering

```bash
# Evaluate a frozen Simple Spread team across disturbances
uv run python eval.py eval.team_checkpoint=checkpoints/robust_avg_mappo/final.pt \
  eval.nature_checkpoint=checkpoints/robust_mappo/nature.pt "eval.deltas=[0.5]"

# Train a fresh best-response attacker against a frozen team
uv run python eval_best_response.py algo=mappo best_response.team_checkpoint=runs/TEAM_RUN/checkpoints/final.pt seed=101

# Render a Simple Spread policy replay (window or GIF)
uv run python render_policy.py render.team_checkpoint=checkpoints/robust_avg_mappo/final.pt render.mode=zero

# Evaluate or render Simple Tag policies
uv run python eval_tag.py --adv runs/TAG_RUN/checkpoints/final.pt --out eval.json
uv run python render_tag.py --adv runs/TAG_RUN/checkpoints/final.pt --mode constant --delta 0.3 --out tag.gif
```

---

## Repository Structure

| Path | Description |
|---|---|
| [train.py](train.py), [avg_reward_train.py](avg_reward_train.py), [train_robust.py](train_robust.py) | Simple Spread training scripts (MAPPO, Avg-Reward MAPPO, alternating DR-MAPPO) |
| [train_tag.py](train_tag.py), [avg_reward_tag_train.py](avg_reward_tag_train.py), [train_tag_robust.py](train_tag_robust.py) | Simple Tag training scripts (self-play and joint predator/prey/Nature) |
| [eval.py](eval.py), [eval_best_response.py](eval_best_response.py), [eval_tag.py](eval_tag.py) | Disturbance-grid evaluation and best-response attacker evaluation |
| [render_policy.py](render_policy.py), [render_tag.py](render_tag.py) | Interactive rollout viewer and GIF exporter with force-vector overlays |
| [algos/](algos/) | `mappo.py`, `avg_reward_mappo.py`, `nature.py`, `response_critic.py`, `separate.py` |
| [envs/](envs/) | VMAS wrappers (`vmas_env.py`, `tag_env.py`) and $L_2$-bounded wind perturbations (`disturbances.py`, `perturbed_spread.py`, `perturbed_tag.py`) |
| [configs/](configs/) | YAML configurations for `base`, `algo/`, `env/`, `nature`, `robust`, and `tag_robust` |
| [checkpoints/](checkpoints/) | Pretrained example checkpoints (`mappo`, `avg_mappo`, `robust_mappo`, `robust_avg_mappo`) |
| [results/](results/) | Aggregated multi-seed tables and training curves for Simple Tag |
| [tests/](tests/) | Pytest suite covering disturbances, wind training, and Tag |

---

## Summary of Results

### 1. Simple Spread (VMAS)

- **Nominal Validation:** With ValueNorm and time-limit bootstrapping enabled, our MAPPO baseline achieves **$-156.8 \pm 8.4$** after 10M frames (vs. $-388.6 \pm 53.9$ for BenchMARL 1.5 under the same batch/eval settings). At 15M frames, Average-Reward MAPPO (**$-180.8 \pm 6.8$**) matches MAPPO without ValueNorm (**$-183.9 \pm 7.7$**, Welch $p = 0.52$).
- **Wind Sensitivity (Gate 0):** Frozen nominal policies degrade monotonically as constant wind radius $\delta$ increases from $0.0$ to $1.0 \cdot u_{\max}$ (e.g., Average-Reward MAPPO drops from $-177.7$ at $\delta=0$ to $-199.0$ at $\delta=0.5$ and $-262.0$ at $\delta=1.0$).
- **Example Frozen Comparison ($\delta = 0.5$, 100-step return, higher is better):**

| Team checkpoint | Zero | Fixed wind | Random force | MAPPO Nature | Avg Nature |
|---|---:|---:|---:|---:|---:|
| MAPPO, nominal 15M | -162.34 | -198.90 | -162.29 | -238.73 | -208.95 |
| Avg MAPPO, nominal 30M | -150.42 | -179.36 | -151.29 | -206.33 | -191.75 |
| Robust MAPPO | -156.48 | -192.39 | -157.28 | -218.10 | -202.32 |
| **Robust Avg MAPPO** | **-147.78** | **-176.44** | **-149.10** | **-201.59** | **-183.48** |

### 2. Simple Tag (VMAS, 2 predators vs. 2 prey)

- **40M-Frame Self-Play:** Average-Reward MAPPO pairs converge to **$3.38 \pm 1.07$** catches/episode vs. **$1.57 \pm 0.29$** for MAPPO (Welch $p = 0.017$). Full details: [results/tag_team/RESULTS.md](results/tag_team/RESULTS.md).
- **Domain Randomization vs. Learned Nature ($\delta = 0.3$):** Evaluated against a shared pool of 50 frozen predators and 10 saved Nature policies (catches/episode, **lower is better for prey**). Full tables and curves: [results/tag_step3/RESULTS.md](results/tag_step3/RESULTS.md), [results/tag_step4/RESULTS.md](results/tag_step4/RESULTS.md).

| Training condition (Avg-Reward MAPPO) | Zero wind | Constant | Boundary | Noise | Nature pool |
|---|---:|---:|---:|---:|---:|
| Nominal (no wind) | 32.72 ± 26.06 | 32.40 ± 23.69 | 31.56 ± 21.96 | 30.72 ± 24.63 | 40.83 ± 23.12 |
| DR: constant | 24.98 ± 19.20 | 24.81 ± 17.27 | 24.06 ± 15.84 | 23.14 ± 17.55 | 33.12 ± 17.64 |
| **DR: boundary** | **16.51 ± 13.72** | **16.95 ± 12.70** | **16.72 ± 11.60** | **15.42 ± 12.66** | **25.30 ± 15.27** |
| DR: noise | 21.32 ± 20.33 | 21.98 ± 18.65 | 21.92 ± 17.14 | 19.71 ± 18.59 | 30.90 ± 17.73 |
| Learned Nature | 38.43 ± 29.35 | 37.61 ± 27.36 | 36.53 ± 25.72 | 36.60 ± 27.89 | 43.22 ± 25.75 |

---

## Development Notes

Internal design specs and milestone logs used during development are preserved in [SPEC.md](SPEC.md) and [PLAN.md](PLAN.md).
