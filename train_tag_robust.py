"""Joint predator/prey/Nature PPO on Simple Tag, all initialized from scratch.

    uv run python train_tag_robust.py algo=mappo env.delta=0.3 seed=0
    uv run python train_tag_robust.py algo=avg_reward_mappo env.delta=0.3 seed=0

Loads base.yaml, algo/<algo>.yaml, env/tag.yaml, nature.yaml, tag_robust.yaml.
Defaults to env=tag, env.delta=0.3; ordinary env.wind must be none. Nature sees
the concatenated observations of BOTH teams and independently pushes all agents
within ||w_i|| <= env.delta * u_max_i. It does not observe their sampled actions.
Nature's minibatch size follows algo.minibatch_size unless explicitly overridden
with nature.minibatch_size (4096 for all players under the default settings).

Reward: r_N = -r_good (default 2v2: 5 * catches). Nature maximizes the negative
prey advantage, reusing its value estimate; there are three actors, two critics.
Each rollout freezes all policies. Both teams' advantages and value targets,
and Nature's negative prey advantages, are fixed BEFORE any optimizer runs.
Each actor and each team critic updates once per rollout. PPO epochs/minibatches
still apply internally; counters distinguish update rounds and optimizer steps.

run.total_frames counts shared environment transitions, not agents or players.
Only complete batches are used. Evaluation is separate, RNG-isolated, and tests
zero wind and the CURRENT Nature (not an independent robustness certificate).
Checkpoints retain the ordinary Tag top-level adversary/good keys, plus Nature,
configuration, objective metadata, and counters. eval_tag.py can load both teams
for ordinary-wind/cross-play evaluation; it does not evaluate the saved Nature.
"""

import hashlib
import json
import math
import random
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from algos.nature import Nature
from envs.tag_env import TEAMS
from train_tag import advantages
from utils.config import load_config
from utils.logger import Logger
from utils.tag import build_agents, make_env


def joint_state(obs):
    return torch.cat([obs[team].flatten(-2) for team in TEAMS], dim=-1)


def build_nature(env, cfg):
    # Creating an extra network must not consume the teams' training RNG stream.
    with torch.random.fork_rng():
        torch.manual_seed(cfg["seed"] + 1_000_000)
        return Nature(sum(env.n[t] * env.obs_dim[t] for t in TEAMS),
                      env.n_agents, env.act_dim, cfg["nature"], cfg["device"])


@torch.no_grad()
def collect(env, agents, nature, obs, rollout_len, delta, *, algo):
    steps = {team: [] for team in TEAMS}
    episodes = {team: [] for team in TEAMS}
    attack, catches, nature_rewards = [], [], []
    for _ in range(rollout_len):
        state = joint_state(obs)
        out = {team: agents[team].act(obs[team]) for team in TEAMS}
        value_n = {team: agents[team].critic(obs[team].flatten(-2)) for team in TEAMS}
        z, logp = nature.act(state)
        next_obs, reward, terminated, truncated, info = env.step(
            {team: agents[team].env_action(out[team][0]) for team in TEAMS}, z, delta=delta,
        )
        for team in TEAMS:
            r = reward[team]
            if algo["name"] == "mappo" and algo.get("bootstrap_truncation", False):
                r = r + algo["gamma"] * (truncated & ~terminated) * agents[team].value(info["final_obs"][team])
            steps[team].append({"obs": obs[team], "u": out[team][0], "logp": out[team][1],
                                "value_n": value_n[team], "reward": r, "reward_raw": reward[team],
                                "done": terminated | truncated})
            episodes[team].append(info["episode_return"][team])
        # PPO likelihoods are for the Gaussian latent, NEVER the projected force.
        # Keep normalized executed forces for Nature's diagnostics; env returns
        # physical forces, whose per-agent limits differ between the teams.
        attack.append({"state": state, "z": z, "logp": logp,
                       "disturbance": info["disturbance"] / env.u_max})
        nature_rewards.append(-reward["good"])
        catches.append(info["catches"])
        obs = next_obs
    batches = {team: {k: torch.stack([s[k] for s in steps[team]]) for k in steps[team][0]} for team in TEAMS}
    attack = {k: torch.stack([s[k] for s in attack]) for k in attack[0]}
    attack["reward"] = torch.stack(nature_rewards)
    return batches, attack, obs, {t: torch.cat(episodes[t]) for t in TEAMS}, torch.stack(catches)


@torch.no_grad()
def prepare_batches(agents, batches, attack, obs, algo, delta):
    """Freeze ALL learning targets before updating any actor or critic."""
    prepared, metrics = {}, {}
    for team in TEAMS:
        agent, batch = agents[team], batches[team]
        values = advantages(agent, batch, obs[team], algo["name"], algo)
        prepared[team] = agent.prepare_update(batch)
        variance = batch["returns"].var(unbiased=False)
        ev = 1 - (batch["returns"] - values).var(unbiased=False) / variance.clamp_min(1e-8)
        metrics[f"{team}/explained_variance"] = ev.item()
        if algo["name"] == "avg_reward_mappo":
            metrics[f"{team}/average_reward"] = agent.average_reward.item()
    n = batches["good"]["adv"].numel()
    nature_batch = {k: attack[k].reshape(n, *attack[k].shape[2:]).detach().clone()
                    for k in ("state", "z", "logp", "disturbance")}
    nature_batch.update(adv=-prepared["good"][0]["adv"].clone(), delta=delta)
    return prepared, nature_batch, metrics


def update_all(agents, nature, prepared, nature_batch):
    metrics = {}
    for team in TEAMS:
        actor_batch, value_batch = prepared[team]
        stats = {**agents[team].update_actor(actor_batch), **agents[team].update_critic(value_batch)}
        metrics.update({f"{team}/{k}": v for k, v in stats.items()})
    metrics.update({f"nature/{k}": v for k, v in nature.update(nature_batch).items()})
    return metrics


def optimizer_steps(optimizer):
    """Actual Adam steps, rather than inferred PPO round counts."""
    return max((int(s["step"]) for s in optimizer.state.values() if "step" in s), default=0)


def learning_rate_factor(update, total_updates, schedule):
    """Zero-based rollout progress; first/last update use progress 0/1.

    A one-update smoke run uses the base rate: no decay interval exists.
    Fractional warmup boundaries need not coincide with a sampled update.
    """
    if total_updates == 1 or schedule["name"] == "constant":
        return 1.0
    progress = update / (total_updates - 1)
    floor = schedule["end_factor"]
    if schedule["name"] == "linear":
        return 1.0 + (floor - 1.0) * progress
    warmup = schedule["warmup_fraction"]
    if progress < warmup:
        return schedule["start_factor"] + (1.0 - schedule["start_factor"]) * progress / warmup
    phase = (progress - warmup) / (1.0 - warmup)
    return floor + 0.5 * (1.0 - floor) * (1.0 + math.cos(math.pi * phase))


def set_learning_rates(agents, nature, cfg, update, total_updates):
    factor = learning_rate_factor(update, total_updates, cfg["tag_robust"]["lr_schedule"])
    metrics = {"lr/multiplier": factor, "lr/progress": update / max(1, total_updates - 1)}
    optimizers = {f"{t}_{net}": (getattr(agents[t], f"{net}_optimizer"), cfg["algo"]["lr"])
                  for t in TEAMS for net in ("actor", "critic")}
    optimizers["nature_actor"] = nature.optimizer, cfg["nature"]["lr"]
    for name, (optimizer, base_lr) in optimizers.items():
        for group in optimizer.param_groups:
            group["lr"] = base_lr * factor
        metrics[f"lr/{name}"] = base_lr * factor
    return metrics


@torch.no_grad()
def evaluate(env, agents, nature, delta, *, seed, nature_deterministic=False, modes=("zero", "nature")):
    """Paired initial layouts; deterministic teams, configurable Nature sampling."""
    # This VMAS version keeps a shared environment RNG as well as global RNGs.
    # Preserve both so evaluation frequency cannot change training trajectories.
    vmas_rng = env.env.vmas_random_state
    saved_vmas, saved_numpy, saved_python = deepcopy(vmas_rng), np.random.get_state(), random.getstate()
    results = {}
    try:
        with torch.random.fork_rng():
            for mode in modes:
                if mode not in ("zero", "nature"):
                    raise ValueError(f"unknown evaluation mode {mode!r}")
                env.env.seed(seed)
                generator = torch.Generator(device=env.device).manual_seed(seed + 1)
                obs = env.reset()
                returns = {team: torch.zeros(env.num_envs, device=env.device) for team in TEAMS}
                catches = torch.zeros(env.num_envs, device=env.device)
                for _ in range(env.max_steps):
                    actions = {t: agents[t].env_action(agents[t].act(obs[t], deterministic=True)[0]) for t in TEAMS}
                    z = nature.act(joint_state(obs), deterministic=nature_deterministic, generator=generator)[0] if mode == "nature" else None
                    obs, reward, _, _, info = env.step(actions, z, delta=delta)
                    for team in TEAMS:
                        returns[team] += reward[team]
                    catches += info["catches"]
                results[mode] = {**{f"{t}_return": r for t, r in returns.items()},
                                 "nature_return": -returns["good"], "catches": catches}
    finally:
        vmas_rng[:] = saved_vmas
        np.random.set_state(saved_numpy)
        random.setstate(saved_python)
    return results


def configuration(args):
    defaults = []
    if not any(a.startswith("env=") for a in args):
        defaults.append("env=tag")
    if not any(a.startswith("env.delta=") for a in args):
        defaults.append("env.delta=0.3")
    cfg = load_config([*defaults, *args], extra_configs=("nature", "tag_robust"))
    if not any(a.startswith("nature.minibatch_size=") for a in args):
        cfg["nature"]["minibatch_size"] = cfg["algo"]["minibatch_size"]
    run, algo, env = cfg["run"], cfg["algo"], cfg["env"]
    if env["name"] != "tag":
        raise ValueError("train_tag_robust.py requires env=tag")
    if env["wind"] != "none":
        raise ValueError("env.wind must be none; Nature supplies all training disturbances")
    if algo["name"] not in ("mappo", "avg_reward_mappo"):
        raise ValueError("expected algo=mappo or algo=avg_reward_mappo")
    if not math.isfinite(env["delta"]) or env["delta"] < 0:
        raise ValueError("env.delta must be finite and nonnegative")
    for key in ("num_envs", "rollout_len", "eval_envs", "total_frames"):
        if type(run[key]) is not int or run[key] <= 0:
            raise ValueError(f"run.{key} must be a positive integer")
    if type(run["eval_every"]) is not int or run["eval_every"] < 0:
        raise ValueError("run.eval_every must be a nonnegative integer (0 = final only)")
    for name in ("algo", "nature"):
        if not isinstance(cfg[name]["lr"], (int, float)) or not math.isfinite(cfg[name]["lr"]) or cfg[name]["lr"] <= 0:
            raise ValueError(f"{name}.lr must be finite and positive")
        for key in ("epochs", "minibatch_size"):
            if type(cfg[name][key]) is not int or cfg[name][key] <= 0:
                raise ValueError(f"{name}.{key} must be a positive integer")
    schedule = cfg["tag_robust"]["lr_schedule"]
    if schedule["name"] not in ("constant", "linear", "warmup_cosine"):
        raise ValueError("lr_schedule.name must be constant, linear or warmup_cosine")
    for key in ("start_factor", "end_factor"):
        if not isinstance(schedule[key], (int, float)) or not math.isfinite(schedule[key]) or not 0 < schedule[key] <= 1:
            raise ValueError(f"lr_schedule.{key} must be in (0, 1]")
    if not isinstance(schedule["warmup_fraction"], (int, float)) or not 0 <= schedule["warmup_fraction"] < 1:
        raise ValueError("lr_schedule.warmup_fraction must be in [0, 1)")
    batch_frames = run["num_envs"] * run["rollout_len"]
    actual = run["total_frames"] // batch_frames * batch_frames
    if actual == 0:
        raise ValueError("run.total_frames must cover at least one complete rollout batch")
    cfg["budget"] = {"requested_frames": run["total_frames"], "actual_train_frames": actual,
                     "discarded_frames": run["total_frames"] - actual, "frames_per_batch": batch_frames,
                     "frame_unit": "environment_transitions", "eval_budget_separate": True}
    cfg["objective"] = {"target": "good", "nature_reward": "-good_reward", "schedule": "joint",
                        "state_order": list(TEAMS), "force_units": "fraction_of_agent_u_max"}
    return cfg


def main(args: list[str]) -> Path:
    cfg = configuration(args)
    run, algo, env_cfg = cfg["run"], cfg["algo"], cfg["env"]
    if cfg["device"] != "cpu" and not torch.cuda.is_available():
        print("CUDA unavailable, using cpu")
        cfg["device"] = "cpu"
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    env = make_env(env_cfg, run["num_envs"], cfg["device"], cfg["seed"])
    eval_env = make_env(env_cfg, run["eval_envs"], cfg["device"], 10_000 + cfg["seed"])
    agents = build_agents(env, algo["name"], algo, cfg["device"])
    nature = build_nature(env, cfg)
    modules = {f"{t}_{net}": getattr(agents[t], net) for t in TEAMS for net in ("actor", "critic")}
    modules["nature_actor"] = nature.actor
    cfg["initialization_sha256"] = {
        name: hashlib.sha256(b"".join(v.detach().cpu().contiguous().numpy().tobytes()
                                     for v in module.state_dict().values())).hexdigest()
        for name, module in modules.items()
    }
    delta = env_cfg["delta"]
    name = run["name"] or f"tag_robust_{algo['name']}_nature_s{cfg['seed']}_{datetime.now():%Y%m%d-%H%M%S}"
    run_dir = Path(run["log_dir"]) / name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    batch_frames = cfg["budget"]["frames_per_batch"]
    n_updates = cfg["budget"]["actual_train_frames"] // batch_frames
    counters = {"train_frames": 0, "eval_frames": 0, "eval_rounds": 0,
                **{f"{t}_{net}_updates": 0 for t in TEAMS for net in ("actor", "critic")},
                "nature_actor_updates": 0}
    print(f"{name}: {n_updates} joint updates of {batch_frames:,} frames, delta={delta}, on {cfg['device']}", flush=True)
    if cfg["budget"]["discarded_frames"]:
        print(f"Using complete batches: {cfg['budget']['discarded_frames']:,} requested frames discarded", flush=True)
    logger = Logger(run_dir)
    training_start = time.perf_counter()
    try:
        obs = env.reset()
        for update in range(1, n_updates + 1):
            start = time.perf_counter()
            lr_metrics = set_learning_rates(agents, nature, cfg, update - 1, n_updates)
            batches, attack, obs, ep_returns, catches = collect(
                env, agents, nature, obs, run["rollout_len"], delta, algo=algo,
            )
            prepared, nature_batch, metrics = prepare_batches(agents, batches, attack, obs, algo, delta)
            metrics.update(lr_metrics)
            metrics.update(update_all(agents, nature, prepared, nature_batch))
            counters["train_frames"] += batch_frames
            counters["nature_actor_updates"] += 1
            counters["nature_actor_optimizer_steps"] = optimizer_steps(nature.optimizer)
            metrics.update({"collection/catches_per_step": catches.mean().item(),
                            "nature/reward_per_step": attack["reward"].mean().item(), "disturbance/delta": delta})
            physical_norm = (attack["disturbance"] * env.u_max).norm(dim=-1)
            metrics["disturbance/physical_norm_max"] = physical_norm.max().item()
            for team in TEAMS:
                for net in ("actor", "critic"):
                    counters[f"{team}_{net}_updates"] += 1
                    counters[f"{team}_{net}_optimizer_steps"] = optimizer_steps(getattr(agents[team], f"{net}_optimizer"))
                if ep_returns[team].numel():
                    metrics[f"collection/{team}_return"] = ep_returns[team].mean().item()
                metrics[f"{team}/reward_per_step"] = batches[team]["reward_raw"].mean().item()
            metrics["time/fps"] = batch_frames / (time.perf_counter() - start)
            if (run["eval_every"] and update % run["eval_every"] == 0) or update == n_updates:
                result = evaluate(eval_env, agents, nature, delta, seed=cfg["tag_robust"]["eval_seed"] + cfg["seed"],
                                  nature_deterministic=cfg["tag_robust"]["nature_deterministic"])
                counters["eval_frames"] += 2 * run["eval_envs"] * env_cfg["max_steps"]
                counters["eval_rounds"] += 1
                for mode, values in result.items():
                    metrics.update({f"eval/{mode}/{k}": v.mean().item() for k, v in values.items()})
            metrics.update({f"budget/{k}": v for k, v in counters.items()})
            metrics["time/update_seconds"] = time.perf_counter() - start
            metrics["time/elapsed_seconds"] = time.perf_counter() - training_start
            logger.log(counters["train_frames"], metrics)
            print(f"[{counters['train_frames']:>11,}] catches/step {metrics['collection/catches_per_step']:.3f}"
                  f"  nature reward {metrics['nature/reward_per_step']:.3f}  fps {metrics['time/fps']:,.0f}", flush=True)
        state = {"frames": counters["train_frames"], "config": cfg, "counters": counters,
                 "lr_schedule": {**cfg["tag_robust"]["lr_schedule"], "last_update": n_updates - 1,
                                 "total_updates": n_updates, "last_multiplier": lr_metrics["lr/multiplier"]},
                 "nature": nature.state_dict(), **{t: agents[t].state_dict() for t in TEAMS}}
        torch.save(state, run_dir / "checkpoints" / "final.pt")
        summary = {"frames": counters["train_frames"], "wind": "nature", "delta": delta,
                   "episodes_per_mode": run["eval_envs"], "counters": counters, "budget": cfg["budget"],
                   "objective": cfg["objective"], "nature_deterministic": cfg["tag_robust"]["nature_deterministic"],
                   "lr_schedule": state["lr_schedule"],
                   "initialization_sha256": cfg["initialization_sha256"],
                   "wall_seconds": time.perf_counter() - training_start,
                   "evaluation": {mode: {stat: {"mean": v.mean().item(), "std": v.std(unbiased=False).item()}
                                         for stat, v in values.items()} for mode, values in result.items()}}
        (run_dir / "eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    finally:
        logger.close()
    return run_dir


if __name__ == "__main__":
    main(sys.argv[1:])
