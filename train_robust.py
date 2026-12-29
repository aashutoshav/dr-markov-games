"""Alternating team/Nature PPO on episodic Spread, with fresh rollouts per phase.

Nature uses a fixed mean penalty for Gaussian means outside the force limit.
"""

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

from algos.avg_reward_mappo import AVG_MAPPO
from algos.nature import Nature
from utils.robust_training import (
    LEARNERS, collect, compute_advantages, disturbance_metrics, evaluate_policies, load_team, make_env,
)
from utils.config import load_config, restore_environment
from utils.logger import Logger


def load_checkpoint(path, device="cpu"):
    """Load robust learners and recorded counters; environment/RNG state is absent."""
    state = torch.load(path, map_location=device, weights_only=True)
    team = load_team(state, device)
    nature_state = state["nature"]
    nature = Nature(**nature_state["dimensions"], cfg=nature_state["config"], device=device)
    nature.load_state_dict(nature_state)
    return team, nature, state


def apply_initialization_overrides(learner, cfg, args, group, optimizers):
    """Retain saved settings unless explicitly overridden; preserve Adam moments."""
    for arg in args:
        key = arg.partition("=")[0]
        if not key.startswith(f"{group}."):
            continue
        field = key.split(".", 1)[1]
        value = cfg[group][field]
        if field == "hidden" and value != learner.cfg["hidden"]:
            raise ValueError(f"cannot change {group} architecture when initializing from a checkpoint")
        learner.cfg[field] = deepcopy(value)
    # Loading Adam restores old param-group settings as well as its moments.
    for optimizer in optimizers:
        for param_group in optimizer.param_groups:
            param_group["lr"], param_group["eps"] = learner.cfg["lr"], learner.cfg["adam_eps"]
    if group == "algo":
        learner.value_norm.enabled = learner.cfg["value_norm"]
        if isinstance(learner, AVG_MAPPO):
            learner.average_reward_alpha = learner.cfg["average_reward_alpha"]
            learner.value_constraint_nu = learner.cfg["value_constraint_nu"]
    cfg[group] = deepcopy(learner.cfg)


def initialize_nature(env, cfg, args):
    path = cfg["robust"]["nature_init_checkpoint"]
    if not path:
        return Nature(env.n_agents * env.obs_dim, env.n_agents, env.act_dim, cfg["nature"], cfg["device"])
    source = torch.load(path, map_location=cfg["device"], weights_only=True)
    state = source["nature"] if "nature" in source else source
    expected = {"state_dim": env.n_agents * env.obs_dim, "n_agents": env.n_agents, "act_dim": env.act_dim}
    if state["dimensions"] != expected:
        raise ValueError("initial Nature checkpoint dimensions do not match the environment")
    nature = Nature(**state["dimensions"], cfg=state["config"], device=cfg["device"])
    nature.load_state_dict(state)
    apply_initialization_overrides(nature, cfg, args, "nature", (nature.optimizer,))
    print(f"Initialized Nature and optimizer from checkpoint; lr={nature.cfg['lr']:g}, "
          f"epochs={nature.cfg['epochs']}", flush=True)
    return nature


def training_budget(cfg):
    run, robust = cfg["run"], cfg["robust"]
    batch_frames = run["num_envs"] * run["rollout_len"]
    actual = run["total_frames"] // batch_frames * batch_frames
    if actual <= 0:
        raise ValueError("run.total_frames must cover at least one complete rollout batch")
    updates = actual // batch_frames
    interval = robust["eval_every"]
    eval_rounds = updates // interval + int(updates % interval != 0) if interval else 1
    eval_frames_per_round = 4 * run["eval_envs"] * robust["eval_len"]
    return {"requested_frames": run["total_frames"], "actual_train_frames": actual,
            "discarded_frames": run["total_frames"] - actual, "frames_per_batch": batch_frames,
            "eval_frames_per_round": eval_frames_per_round, "planned_eval_frames": eval_rounds * eval_frames_per_round,
            "frame_unit": "environment_transitions", "eval_budget_separate": True}


def phase_at(update_index, robust):
    position = update_index % (robust["n_team"] + robust["n_adv"])
    return "team" if position < robust["n_team"] else "nature"


def curriculum_delta(frames, total_frames, robust):
    duration = robust["curriculum_fraction"] * total_frames
    return robust["delta_train"] * (min(1.0, frames / duration) if duration > 0 else 1.0)


@torch.no_grad()
def prepare_batches(team, rollout):
    """Freeze both players' advantages and the positive team value target first."""
    if isinstance(team, AVG_MAPPO):
        team.update_average_statistics(rollout["reward_raw"], rollout["value"])
        adv, returns = compute_advantages(rollout, team.cfg, average_reward=team.average_reward)
    else:
        adv, returns = compute_advantages(rollout, team.cfg)
    actor_batch, value_batch = team.prepare_update({
        "obs": rollout["obs"], "u": rollout["team_u"], "logp": rollout["team_old_logp"],
        "adv": adv, "returns": returns,
    })
    n = adv.numel()
    nature_batch = {
        "state": actor_batch["obs"].flatten(-2),
        "z": rollout["nature_z"].reshape(n, team.n_agents, team.act_dim).detach().clone(),
        "logp": rollout["nature_old_logp"].reshape(n).detach().clone(),
        "adv": -actor_batch["adv"].clone(), "delta": rollout["delta"],
        "disturbance": rollout["disturbance"].reshape(n, team.n_agents, team.act_dim).detach(),
    }
    return actor_batch, value_batch, nature_batch


def update_phase(team, nature, rollout, phase):
    actor_batch, value_batch, nature_batch = prepare_batches(team, rollout)
    if phase == "team":
        stats = {f"team/{key}": value for key, value in team.update_actor(actor_batch).items()}
    else:
        stats = {f"nature/{key}": value for key, value in nature.update(nature_batch).items()}
    stats.update({f"critic/{key}": value for key, value in team.update_critic(value_batch).items()})
    with torch.no_grad():
        target = value_batch["returns"]
        variance = target.var(unbiased=False)
        stats["value/explained_variance"] = (
            (1 - (target - rollout["value"].flatten()).var(unbiased=False) / variance).item()
            if variance.item() > 0 else 0.0
        )
        stats["value/raw_mean"] = rollout["value"].mean().item()
        if isinstance(team, AVG_MAPPO):
            stats["average_reward/estimate"] = team.average_reward.item()
            stats["average_value/estimate"] = team.average_value.item()
    return stats


def evaluate(team, nature, cfg):
    robust = cfg["robust"]
    delta = robust["delta_train"] if robust["eval_delta"] is None else robust["eval_delta"]
    return evaluate_policies(team, {"nature": nature}, cfg, robust, delta)


def main(args: list[str]) -> Path:
    cfg = load_config(args, extra_configs=("nature", "robust"))
    run, robust = cfg["run"], cfg["robust"]
    team_source = None
    if robust["team_init_checkpoint"]:
        path = Path(robust["team_init_checkpoint"])
        team_source = torch.load(path, map_location=cfg["device"], weights_only=True)
        restore_environment(cfg, team_source, path, args)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    env = make_env(cfg, run["num_envs"], cfg["seed"])
    if not env._supports_disturbance or env.max_steps is None or env.max_steps <= 0:
        raise ValueError("robust training currently supports only episodic Simple Spread")
    if team_source is not None:
        team = load_team(team_source, cfg["device"])
        expected = {"obs_dim": env.obs_dim, "n_agents": env.n_agents, "act_dim": env.act_dim}
        if team.state_dict()["dimensions"] != expected or team.learner_type != cfg["algo"]["name"]:
            raise ValueError("initial team checkpoint must match the selected learner and environment dimensions")
        if not torch.equal(team.u_range, env.u_range):
            raise ValueError("initial team checkpoint control range does not match the environment")
        apply_initialization_overrides(team, cfg, args, "algo", (team.actor_optimizer, team.critic_optimizer))
        print("Initialized team from checkpoint, including saved algorithm config and optimizer states", flush=True)
    else:
        team = LEARNERS[cfg["algo"]["name"]](env.obs_dim, env.n_agents, env.act_dim, env.u_range, cfg["algo"], cfg["device"])
    nature = initialize_nature(env, cfg, args)
    budget = training_budget(cfg)
    cfg["budget"] = budget
    cfg["task"] = "episodic_simple_spread"
    name = run["name"] or f"spread_robust_{team.learner_type}_s{cfg['seed']}_{datetime.now():%Y%m%d-%H%M%S}"
    run_dir = Path(run["log_dir"]) / name
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "checkpoints").mkdir()
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    logger = Logger(run_dir)
    counters = {"total_frames": 0, "team_frames": 0, "nature_frames": 0, "eval_frames": 0,
                "updates": 0, "team_updates": 0, "nature_updates": 0}
    batch_frames = budget["frames_per_batch"]
    updates = budget["actual_train_frames"] // batch_frames
    print(f"{name}: requested {budget['requested_frames']:,}, actual {budget['actual_train_frames']:,} "
          f"training env transitions; {updates} batches of {batch_frames:,} on {cfg['device']}", flush=True)
    obs = env.reset()
    try:
        for update in range(updates):
            phase = phase_at(update, robust)
            evaluation = None
            delta = curriculum_delta(counters["total_frames"], budget["actual_train_frames"], robust)
            start = time.perf_counter()
            rollout, obs, episode_returns = collect(env, team, nature, obs, run["rollout_len"], delta)
            collection_seconds = time.perf_counter() - start
            start = time.perf_counter()
            metrics = disturbance_metrics(nature, rollout)
            metrics.update(update_phase(team, nature, rollout, phase))
            update_seconds = time.perf_counter() - start
            counters["total_frames"] += batch_frames
            counters[f"{phase}_frames"] += batch_frames
            counters["updates"] += 1
            counters[f"{phase}_updates"] += 1
            metrics.update({
                "phase": phase, "delta": delta, "collection/reward_per_step": rollout["reward_raw"].mean().item(),
                f"time/{phase}/collection_seconds": collection_seconds,
                f"time/{phase}/update_seconds": update_seconds,
                f"time/{phase}/fps": batch_frames / (collection_seconds + update_seconds),
                "budget/requested_frames": budget["requested_frames"],
                "budget/actual_train_frames": budget["actual_train_frames"],
                "budget/discarded_frames": budget["discarded_frames"],
                "budget/planned_eval_frames": budget["planned_eval_frames"],
                "budget/train_agent_actions": counters["total_frames"] * env.n_agents,
                "ppo/team_epochs": team.cfg["epochs"], "ppo/nature_epochs": nature.cfg["epochs"],
            })
            if episode_returns.numel():
                metrics["collection/episode_return"] = episode_returns.mean().item()
            if (robust["eval_every"] and counters["updates"] % robust["eval_every"] == 0) or update == updates - 1:
                start = time.perf_counter()
                evaluation = evaluate(team, nature, cfg)
                counters["eval_frames"] += evaluation["frames"]
                metrics["time/eval_seconds"] = time.perf_counter() - start
                for mode, result in evaluation["modes"].items():
                    metrics[f"eval/{mode}/gain"] = result["gain"]
                    if result["episode_return_mean"] is not None:
                        metrics[f"eval/{mode}/episode_return"] = result["episode_return_mean"]
                evaluation.update({"counters": dict(counters), "budget": dict(budget)})
                (run_dir / "eval.json").write_text(json.dumps(evaluation, indent=2, allow_nan=False), encoding="utf-8")
            metrics.update({f"budget/{key}": value for key, value in counters.items()})
            for key, value in metrics.items():
                if not isinstance(value, str) and not math.isfinite(value):
                    raise FloatingPointError(f"nonfinite metric {key}: {value}")
            logger.log(counters["total_frames"], metrics)
            episode_return = metrics.get("collection/episode_return")
            return_text = f"{episode_return:8.2f}" if episode_return is not None else "     n/a"
            print(f"[{counters['total_frames']:>11,}] {phase:6s} delta {delta:.3f} "
                  f"return {return_text}  raw reward {metrics['collection/reward_per_step']:.4f} "
                  f"kl {metrics[f'{phase}/policy/approx_kl']:.4f} "
                  f"fps {metrics[f'time/{phase}/fps']:,.0f}", flush=True)
            if evaluation is not None:
                scores = []
                for mode, result in evaluation["modes"].items():
                    value = result["episode_return_mean"]
                    scores.append(f"{mode} {value:.2f}" if value is not None else f"{mode} n/a")
                print(f"  eval delta {evaluation['delta']:.3f}  " + "  ".join(scores), flush=True)
        torch.save({
            "team": team.state_dict(), "nature": nature.state_dict(), "config": cfg,
            "seed": cfg["seed"], "dimensions": team.state_dict()["dimensions"],
            "frames": counters["total_frames"], "counters": counters, "delta": delta,
            "phase": phase, "schedule_position": counters["updates"] % (robust["n_team"] + robust["n_adv"]),
        }, run_dir / "checkpoints" / "final.pt")
    finally:
        logger.close()
    return run_dir


if __name__ == "__main__":
    main(sys.argv[1:])
