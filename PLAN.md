# DR-MAPPO implementation plan

Part A turns the course proposal into an 8-week implementation. Part B lists the stages that would extend it into a full paper.

## Part A: Course project (8 weeks)

### Decisions to fix up front
- **Task: continuing Simple Spread on VMAS.** VMAS is a GPU port of the MPE tasks and runs thousands of environments in parallel. We need that speed for seeds × δ sweeps × adversary training.
  - Episodes never terminate.
  - Each landmark is re-sampled with probability 1/K per step (K ≈ 200). Because the re-sampling is memoryless, the process stays Markov without a hidden timer.
  - Any reset done for practical reasons counts as a truncation, so we bootstrap from V instead of treating it as a terminal state.
- **One objective everywhere: long-run average reward.** Every method is scored on time-averaged reward over long rollouts, whatever criterion it trained with.
- **Uncertainty set.**
  - Nature applies an additive force wⁱ to each agent, with ‖wⁱ‖₂ ≤ δ. δ is set as a fraction of u_max, the per-axis control limit (VMAS `u_range` = 1, so the team reaches √2 on a diagonal); start at 0.3. Gate 0 (Step 3) checks that this δ is large enough to matter.
  - Agent dynamics are deterministic, and landmark re-sampling doesn't depend on w. Coupling the re-sampling, this set is a subset of a Wasserstein ball of radius c·δ around P₀, where c comes from one integrator step. With VMAS defaults (dt = 0.1, mass 1), one step gives Δv = 0.1·wⁱ and Δp = 0.01·wⁱ, so c ≈ 0.1·√N. A learned adversary therefore gives an *upper bound* on the robust value. The report should state this.
- **Codebase.** Fork a compact CleanRL-style PPO and turn it into MAPPO, then cross-check it against BenchMARL's MAPPO on the same VMAS task. We will be changing the advantage estimator and adding a second learner, which is easier in 500 lines we own than inside a framework.

### Step 0: Repo and infrastructure (Week 1, days 1–3)
**Do:**
- Push a skeleton to `github.gatech.edu/sagrawal394/marl-cs-7643`:
  ```
  configs/   envs/   algos/   eval/   scripts/   analysis/
  ```
- Every run is defined by a config plus a seed (Hydra, or YAML plus dataclasses).
- Log to W&B or TensorBoard. Save checkpoints and evaluation JSON.
- Write a Slurm launcher for PACE and a smoke test that runs 1k steps.

**Done when:** `train.py algo=mappo env=spread seed=0` runs end to end on a GPU and logs.

### Step 1: Baseline MAPPO (Weeks 1–2)
**Do:**
- One shared actor π_θ(aⁱ|oⁱ) with a one-hot agent ID, and a centralized critic V_φ(s).
- PPO clipping and value normalization (the MAPPO paper found value normalization important).
- Run the standard episodic Simple Spread first.

**Done when:** our curve sits within seed noise of BenchMARL's MAPPO on 3 seeds.

### Step 2: Continuing task and average-reward critic (Weeks 2–3)
**Do:**
- Build the continuing Simple Spread described above.
- Give the critic two modes: `discounted` (γ ∈ {0.99, 0.999}) and `average`. The `average` mode follows APO (Ma et al., IJCAI 2021). ATRPO (Zhang & Ross 2021) uses a plain batch-mean ρ and has no anchor term.
  ```
  ρ̂   ← (1−β)·ρ̂ + β·mean(r_batch)
  δ_t = r_t − ρ̂ + V(s_{t+1}) − V(s_t)
  A_t = Σ_l λ^l · δ_{t+l}          (λ ≈ 0.95)
  V_target = A_t + V(s_t)
  loss += ν · (mean_batch V)²      # APO's Average Value Constraint; anchors the differential values
  ```
- Without that last line, differential values tend to drift without bound.
- Apply the penalty to the raw (denormalized) V, and log the raw mean of V. The value normalizer's running mean can hide drift.
- Bootstrap at every rollout boundary. There are no terminal masks.
- **Expect a tie on Spread.** Agents top out at about 0.04 units per step, so reaching a landmark takes a few tens of steps, well inside γ=0.99's horizon of about 100. The ATRPO paper saw the same on HalfCheetah, where TRPO with its best γ matched ATRPO. The task where average reward should win is the recharge task (Step 7).

**Done when:** on the nominal task, `average` matches or beats γ=0.99 in long-run average reward over 5 seeds.

**Gate 1 (end of Week 3):** if `average` isn't there yet, use γ=0.999 with value normalization for the rest of the course and report the negative result honestly. γ=0.999 then becomes the headline critic in Step 5.

### Step 3: Perturbation wrapper and Domain Randomization (Week 3; this track can start in Week 1)
**Do:**
- The wrapper takes w ∈ ℝ^{N×2}, projects each wⁱ onto the δ-ball, and adds it to the agent forces before the physics step.
  - Add w inside the scenario's `process_action` hook, which runs after VMAS clamps actions. Adding it to the actions before `env.step` either gets clipped (`clamp_actions=True`) or fails VMAS's action-range assert.
- Add held-out perturbations, used only at test time: mass scale, drag scale, actuator gain, observation noise.
- **DR baseline:**
  - a constant "wind" per segment, drawn uniformly from the ball and re-drawn whenever landmarks are re-sampled;
  - a boundary variant of the same wind, drawn on ‖wⁱ‖ = δ. Wind drawn uniformly from the disk averages only 2δ/3, which would make DR look weaker than Nature for a trivial reason;
  - a per-step i.i.d. noise variant, sampled inside the ball. Don't use VMAS's built-in `u_noise`: it is unbounded per-axis Gaussian noise and leaves the δ-ball.

**Done when:** unit tests confirm that ‖applied wⁱ‖ ≤ δ always holds, and that δ=0 reproduces the nominal environment exactly.

**Gate 0 (end of Week 2; needs a Step 1 policy and this wrapper): is Spread hard enough?**
- On VMAS Spread the team has more than 3× Nature's force at δ = 0.3, the reward has no control cost, and each agent observes its own velocity, so it can cancel a push one step later. One step of w = 0.3 moves an agent 0.003, about 2% of its radius.
- Roll out nominal MAPPO under constant wind at δ ∈ {0.3, 0.5, 1.0}·u_max and compare the drop against seed noise.
- If the drop at δ_train is within seed noise, there is nothing for DR-MAPPO to fix. Raise δ, add an action cost to the reward, or lower `u_range`, and fix δ_train before Step 4.

### Step 4: Nature adversary and alternating training (Week 4; debug from Week 2)
**Do:**
- **Start early.** Alternating training is the riskiest part of the project. The Nature track can build and debug it from Week 2 on the episodic task with the discounted critic, since it doesn't depend on Step 2.
- **Nature's policy:** a Gaussian policy w_ψ(s_t) over ℝ^{N×2}, trained with PPO.
  - The environment receives the projected sample; PPO uses the log-probability of the unprojected sample.
  - Penalize max(0, ‖μⁱ‖ − δ)² on Nature's mean. Once the mean drifts far outside the ball, every sample projects to nearly the same boundary point, the gradient along the radius vanishes, and the boundary fraction logged below is stuck at 1.
- **Reuse the team critic.** The game is zero-sum, so Nature's differential value is exactly −V and its advantage is −A_t. Update the critic in both phases.
- **Schedule:**
  - n_team team updates, then n_adv Nature updates, each on fresh rollouts. Default 1:1, configurable.
  - Separate optimizers, with Nature's learning rate at 0.3–0.5× the team's.
- **Curriculum:** raise δ linearly from 0 to δ_train over the first 30% of training.
- **Log:**
  - team gain and mean ‖w‖;
  - the fraction of steps where Nature sits on the δ boundary. If it's always saturated, the set is too large or the team too weak.
- **Best-response tool.** Build it here, not in Step 6, because Gate 2 needs it in Week 4: freeze the team and train a fresh Nature with its own critic (protocol in Step 6).

**Done when:** 5 seeds train stably without collapse.

**Gate 2 (end of Week 4):** under a fresh best-response adversary, DR-MAPPO beats Nominal MAPPO at δ_train.
- If it fails, first re-run Gate 0 at the current δ_train. Then try more team updates per cycle and training against a pool of past Natures.
- If it still fails, report the negative result honestly and lean on the held-out perturbations in Step 6.

### Step 5: Main experiment grid (Week 5)
| | γ=0.99 | γ=0.999 | average |
|---|---|---|---|
| Nominal MAPPO | 5 seeds | 5 | 5 |
| Domain Randomization | 5 | 5 | 5 |
| DR-MAPPO | 5 | 5 | 5 |

The headline critic is `average`, or γ=0.999 if Gate 1 failed.
- Also sweep δ_train ∈ {0.1, 0.3, 0.5}·u_max for DR-MAPPO with the headline critic, rescaled if Gate 0 moved δ_train.
- Use 10 seeds for the headline critic's column. With 5 runs on one task, the IQM averages roughly the middle 3 and the bootstrap intervals are wide. VMAS makes the extra seeds cheap.
- If compute runs short, cut the other long-horizon column (γ=0.999 or `average`) first.

**Done when:** every run has its checkpoints and evaluation JSON saved.

### Step 6: Evaluation suite (Weeks 6–7)
- **Nominal:** long-run average reward at δ=0, using long rollouts across many parallel environments.
- **Robustness curves:** δ_test from 0 to 2·δ_train, under three disturbances:
  - random per-step noise, at 9 points;
  - constant wind, at 9 points;
  - a best-response Nature, at 3 points only (0.5, 1 and 2 × δ_train), or one δ-conditioned best-response Nature per checkpoint. At 9 points and 20% of a run each, the best responses would cost about 1.8 training runs per checkpoint, more than the whole training grid.
- **Exploitability:**
  - Freeze the team and train a fresh Nature with its own critic (the Step 4 tool). Use the same budget and hyperparameters for every method, e.g. 20% of the training steps.
  - DR-MAPPO's co-trained Nature had far more training than that budget. Check that the fresh best response beats it on DR-MAPPO; if it doesn't, raise the budget for every method. For DR-MAPPO, report the worse of the two.
  - Report the gain under that best response, and the gap g(P₀) − g(P_BR).
- **Held-out perturbations:** mass, drag, actuator gain, observation noise. Adversarial training may overfit to its perturbation family, so this is where DR could win.
- **Statistics:** IQM with 95% stratified-bootstrap confidence intervals, plus performance profiles (rliable).

**Done when:** a single script regenerates every figure from the saved checkpoints.

### Step 7: Stretch goals (Week 7, only if Gates 1 and 2 passed)
- A minimal patrol-with-recharging task (the P1 design with one region and one charger). Spread is unlikely to separate the critics (Step 2), so this is the only task in Part A where average reward should beat γ=0.99. Do it before the other two.
- Simple Tag as a team task: the predators are the team, and the prey is scripted or a frozen pretrained policy.
- Ablate the alternation ratio: 1:1, 5:1, and simultaneous updates.

### Step 8: Report (Week 8)
Scope every claim as "empirically investigates". Include the Wasserstein upper-bound remark, and report Gate failures honestly.

Position the work against K. Zhang et al., "Robust Multi-Agent Reinforcement Learning with Model Uncertainty" (NeurIPS 2020), the closest prior work: a robust Markov game with Nature as a player, solved with actor-critic on particle environments. Our differences are the on-policy MAPPO learner, the average-reward critic and the Wasserstein framing. If `average` only ties on Spread, the learner is the main difference left, and the report should say so.

### Suggested split across four people
| Track | Weeks 1–4 | Weeks 5–8 |
|---|---|---|
| Infrastructure and baseline | Steps 0–1 | Run the grid, keep the launcher working |
| Average-reward critic | Step 2 | Critic ablations; writes the Method section |
| Environment and perturbations | Step 3, Gate 0 and held-out hooks | Robustness curves |
| Nature and evaluation | Step 4, best-response tool | Exploitability, statistics, figures |

Whoever is closest to the Roch et al. theory should own the formulation section and Stage P3 below.

### Risks
| Risk | Symptom | Mitigation |
|---|---|---|
| Task too easy | Nominal MAPPO barely drops under wind at δ_train | Gate 0: raise δ, add an action cost, or lower `u_range` |
| Differential value drift | V grows while ρ̂ looks fine | Mean-V penalty on raw V, lower critic learning rate |
| Nature overpowers the team | Team reward collapses, ‖w‖ saturated | Smaller δ, slower Nature, longer curriculum |
| Min-max cycling | Oscillating gains | More team steps per cycle; evaluate against a pool of past Natures |
| Compute overrun | Grid doesn't finish | Use VMAS vectorization, drop the γ=0.999 column, best-response curves at 3 points |
| Unfair best-response test | The adversary is stronger against some methods | Same best-response budget and hyperparameters for all |
| Weak best response | The fresh best response loses to DR-MAPPO's own Nature | Raise the best-response budget for every method |

## Part B: From course project to full paper

### Stage P1: Show that average reward matters (1–2 months after the course)
- Design a task with a long-horizon trade-off: **patrol with recharging** in VMAS.
  - Agents cover regions while their batteries drain, and must return to a charger.
  - Nature pushes them away from the charger.
  - With γ=0.99 the effective horizon is about 100 steps, so agents should under-plan their returns to the charger. An average-reward critic shouldn't have that problem.
- Add 2 more environments: a VMAS transport or balance task, and MaMuJoCo with friction and mass perturbations.
- Add prior-work baselines:
  - an RARL-style discounted MAPPO (already available as DR-MAPPO with γ=0.99);
  - M3DDPG;
  - the robust multi-agent actor-critic from K. Zhang et al. (NeurIPS 2020). Not H. Zhang et al. 2020, which attacks observations rather than dynamics.
- Use 10 seeds.

**Output:** a workshop paper.

### Stage P2: Connect to the theory (about 1 month; can overlap P1)
- **Tabular sanity check.**
  - Build a tiny DR-MG (a 2-agent gridworld with about 50 states) where Roch et al.'s exact algorithm computes the robust equilibrium.
  - Show that the deep method's robust gains approach the exact values across a range of δ.
  - This is what earns "from theory to applications".
- **A separate Nature per player, in general-sum games.**
  - Give each player its own Nature that minimizes that player's gain, and compare against one shared Nature.
  - Measure approximate NashConv: for each player, train a best response against the others with their Nature fixed.

**Output:** a credible theory-to-practice story; makes AAMAS, L4DC and CDC realistic.

### Stage P3: Replace the adversary network with a principled robust target (about 2 months; the main-track contribution)
- **Write the worst case directly.**
  - With additive forces, the next state is s' = f(s,a) + B·w, where B is fixed by the integrator.
  - For per-agent balls, the worst-case next value to first order is:
  ```
  min_{‖wⁱ‖≤δ} V(s' + Bw)  ≈  V(s') − δ · Σᵢ ‖Bᵢᵀ ∇ₛV(s')‖₂
  ```
- **Robust differential TD target:**
  ```
  δ_t = r_t − ρ̂ + V(s_{t+1}) − δ·Σᵢ‖Bᵢᵀ∇V(s_{t+1})‖ − V(s_t)
  ```
  This costs one autograd call. k projected gradient steps give the exact inner minimum instead.
- **Estimate the robust gain, not the nominal one.** Rollouts here are nominal, so mean(r_batch) estimates the nominal gain. Update ρ̂ from the robust TD error instead (for example ρ̂ ← ρ̂ + β·mean(δ_t)), or use a reference state as in RVI.
- **No adversary network** means no min-max cycling. Compare it against the Nature-network version on stability, compute and exploitability.
  - The two solve different problems. This target's worst case reacts to the team's action, because it perturbs f(s,a), while the Nature network only sees s. The target is therefore more conservative; say so in the comparison.
- **Theory we can actually prove:** if ∇V is L-Lipschitz, the first-order target is within Lε²/2 of the exact inner minimum, where ε = √N·δ·maxᵢ‖Bᵢ‖ is the largest state shift Nature can cause (the per-agent balls add up across N agents).
  - Use smooth activations (tanh or SiLU). With ReLU, ∇V is piecewise constant and not Lipschitz.
  - With VMAS defaults ‖Bᵢ‖ ≈ 0.1, so on Spread the bound is tiny and the first-order target is nearly exact.
- **State the assumptions.** Robust average-reward Bellman equations can have multiple solutions, so assume something like uniform ergodicity across the set. Add Wang et al. (ICML 2023) on model-free robust average-reward RL to related work; it is single-agent.

**Output:** with P1, a candidate for the NeurIPS or ICML main track.

### Stage P4: Real-world validation (optional, 1–2 months)
- GT's Robotarium, if it still accepts remote experiments. Coverage maps directly onto Simple Spread, and a real sim-to-real gap is our motivation. This opens CoRL and ICRA, or makes a strong final section.
- Otherwise, use MaMuJoCo with randomized physics as the heavier benchmark.

### Stage P5: Write-up and venue
| Completed | Target |
|---|---|
| Part A + P1 | Workshop (non-archival) |
| + P2 | AAMAS, L4DC, CDC |
| + P3 | NeurIPS / ICML main track |
| + P4 | CoRL / ICRA |

Release the code and configs with the submission, and check each venue's dates for the current cycle.
