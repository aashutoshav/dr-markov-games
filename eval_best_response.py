"""Train a fresh finite-budget attacker against a fully frozen team, then test it.

Usage (run from the repository root; replace TEAM_RUN):
    uv run python eval_best_response.py algo=mappo best_response.team_checkpoint=runs/TEAM_RUN/checkpoints/final.pt seed=101
    uv run python eval_best_response.py algo=avg_reward_mappo best_response.team_checkpoint=runs/TEAM_RUN/checkpoints/final.pt best_response.total_frames=6000000 best_response.delta_test=0.5 nature.lr=3e-5 run.name=br_d05_s101 seed=101

Configuration:
    Always loads configs/base.yaml, configs/algo/<algo>.yaml,
    configs/env/<env>.yaml and the fixed configs/nature.yaml and
    configs/best_response.yaml. Defaults: algo=mappo env=spread. Use dotted
    key=value arguments to override existing fields; quote YAML lists.
    nature=... / best_response=... are not file selectors; robust.yaml and
    eval.yaml are not loaded by this script.
    The saved team type, actor, critic, normalization and average statistics
    are restored and frozen. algo=... configures the NEW response critic,
    not the team: either critic algorithm can be used with either team type.
    nature.* configures a fresh attacker; the team's embedded Nature, when
    available in a robust checkpoint, is only a frozen comparison candidate.
    Saved env settings (embedded config or adjacent config.yaml) are restored
    unless env=... is explicit; env.* overrides take precedence. Currently
    requires episodic Simple Spread matching saved dimensions/control ranges.

Parameters (best_response.*; see configs/best_response.yaml for defaults):
    team_checkpoint: required baseline or robust team checkpoint.
    total_frames: independent attacker-training env-transition budget, rounded
        down to whole run.num_envs * run.rollout_len batches. Must cover at
        least one batch. run.total_frames does not control this script.
    delta_test: fixed nonnegative per-agent L2 force limit throughout training,
        validation and test; no disturbance curriculum.
    validation_seed / validation_len: RNG seed and steps per env/candidate
        for selecting the attack with the lowest validation team gain.
    eval_seed / eval_len: separate test RNG seed and steps per env/mode.
        Top-level seed controls fresh attacker training; training, validation
        and test seeds must all differ.
    team_deterministic: mean vs sampled team actions, shared by BR training,
        validation and test. The team stays frozen in either case.
    nature_deterministic: validation/test only; true projects Nature's mean,
        false samples it. Attacker training always samples Nature.
    random_mode: test baseline forces sampled per agent/step from disk/circle.
    fixed_direction: nonzero 2D test wind direction; normalized, scaled to
        delta_test, and held across steps and resets.
    nature.*: attacker architecture, PPO/Adam settings and force penalty;
        all fields are documented in configs/nature.yaml.
    algo.*: independent response critic architecture, Adam, minibatches,
        epochs, ValueNorm and discounted/average-reward target settings;
        see the selected configs/algo/*.yaml. Actor-only clip_coef is unused
        by this critic; Nature has its own nature.clip_coef.
    run.num_envs / run.rollout_len: training batch shape.
    run.eval_envs: parallel validation/test envs; those budgets are separate.
    run.log_dir / run.name: output location, with an automatic name if null.
    device: compute device from base.yaml; choose device=cpu when needed.
        run.eval_every is unused: validation/test happen after the final batch.

Outputs and interpretation:
    Creates a new runs/<name>/ with config.yaml, metrics.jsonl, TensorBoard
    events, checkpoints/final.pt (frozen team, fresh Nature, response critic)
    and eval.json. Existing directories are rejected. The final fixed-budget
    attacker is compared with co-trained Nature when available. Selection uses
    validation only; the separate test reports zero/fixed/random baselines,
    all Nature candidates and their observed minimum. gain is raw reward per
    step; episode returns include completed episodes only. A finite-budget
    learned attack is an empirical best response, not exact exploitability.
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

from algos.nature import Nature
from algos.response_critic import ResponseCritic
from utils.config import load_config, restore_environment
from utils.logger import Logger
from utils.robust_training import (
    collect, disturbance_metrics, evaluate_policies, load_team, make_env,
)


def training_budget(cfg, candidate_count):
    br, run = cfg["best_response"], cfg["run"]
    seeds = [cfg["seed"], br["validation_seed"], br["eval_seed"]]
    if len(set(seeds)) != 3:
        raise ValueError("training, validation and test seeds must be distinct")
    batch_frames = run["num_envs"] * run["rollout_len"]
    actual = br["total_frames"] // batch_frames * batch_frames
    if actual <= 0:
        raise ValueError("best_response.total_frames must cover at least one complete rollout batch")
    return {
        "requested_br_frames": br["total_frames"], "actual_br_frames": actual,
        "discarded_frames": br["total_frames"] - actual, "frames_per_batch": batch_frames,
        "planned_validation_frames": candidate_count * run["eval_envs"] * br["validation_len"],
        "planned_eval_frames": (3 + candidate_count) * run["eval_envs"] * br["eval_len"],
        "frame_unit": "environment_transitions", "original_training_budget_consumed": 0,
    }


def freeze_team(team):
    for module in (team.actor, team.critic, team.value_norm):
        module.eval()
        module.requires_grad_(False)


def update_attacker(team, nature, critic, rollout):
    adv, value_batch = critic.prepare_update(rollout)
    n = adv.numel()
    nature_batch = {
        "state": value_batch["state"], "z": rollout["nature_z"].reshape(n, team.n_agents, team.act_dim),
        "logp": rollout["nature_old_logp"].reshape(n), "adv": adv,
        "disturbance": rollout["disturbance"].reshape(n, team.n_agents, team.act_dim), "delta": rollout["delta"],
    }
    # All targets are fixed before either independent learner is stepped.
    metrics = {f"nature/{key}": value for key, value in nature.update(nature_batch).items()}
    metrics.update({f"critic/{key}": value for key, value in critic.update(value_batch).items()})
    with torch.no_grad():
        variance = value_batch["returns"].var(unbiased=False)
        metrics["critic/explained_variance"] = (
            (1 - (value_batch["returns"] - rollout["value"].flatten()).var(unbiased=False) / variance).item()
            if variance.item() > 0 else 0.0
        )
        metrics["critic/raw_mean"] = rollout["value"].mean().item()
        if critic.average_mode:
            metrics["attacker/average_reward"] = critic.average_reward.item()
            metrics["attacker/average_value"] = critic.average_value.item()
    return metrics


def compare_attacks(validation, evaluation):
    """Select on validation; also expose all test candidates and their observed minimum."""
    selected = min(validation["modes"], key=lambda name: validation["modes"][name]["gain"])
    modes = evaluation["modes"]
    nominal, fresh = modes["zero"]["gain"], modes["fresh_nature"]["gain"]
    result = {
        "nominal_gain": nominal, "fresh_nature_gain": fresh, "gain_gap": nominal - fresh,
        "selected_attack": selected, "selected_attack_test_gain": modes[selected]["gain"],
        "worst_observed_gain": min(modes[name]["gain"] for name in validation["modes"]),
        "attack_optimization_may_be_insufficient": False,
    }
    if "co_trained_nature" in modes:
        co = modes["co_trained_nature"]["gain"]
        result["co_trained_nature_gain"] = co
        result["fresh_weaker_on_validation"] = (
            validation["modes"]["fresh_nature"]["gain"] > validation["modes"]["co_trained_nature"]["gain"]
        )
        result["fresh_weaker_on_test"] = fresh > co
        result["attack_optimization_may_be_insufficient"] = result["fresh_weaker_on_validation"] or fresh > co
    result["nominal_minus_worst_observed"] = nominal - result["worst_observed_gain"]
    return result


def load_checkpoint(path, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=True)
    team = load_team(state, device)
    freeze_team(team)
    nature_state, critic_state = state["nature"], state["response_critic"]
    nature = Nature(**nature_state["dimensions"], cfg=nature_state["config"], device=device)
    nature.load_state_dict(nature_state)
    critic = ResponseCritic(critic_state["state_dim"], critic_state["config"], device)
    critic.load_state_dict(critic_state)
    return team, nature, critic, state


def main(args: list[str]) -> Path:
    cfg = load_config(args, extra_configs=("nature", "best_response"))
    br, run = cfg["best_response"], cfg["run"]
    source = torch.load(br["team_checkpoint"], map_location=cfg["device"], weights_only=True)
    restore_environment(cfg, source, Path(br["team_checkpoint"]), args)
    team = load_team(source, cfg["device"])
    freeze_team(team)
    env = make_env(cfg, run["num_envs"], cfg["seed"])
    if not env._supports_disturbance or env.max_steps is None or env.max_steps <= 0:
        raise ValueError("best response currently supports only episodic Simple Spread")
    dimensions = {"obs_dim": env.obs_dim, "n_agents": env.n_agents, "act_dim": env.act_dim}
    if team.state_dict()["dimensions"] != dimensions:
        raise ValueError("saved team dimensions do not match the environment")
    if not torch.equal(team.u_range, env.u_range):
        raise ValueError("saved team control range does not match the environment")
    co_trained = None
    if "nature" in source and "robust" in source["config"]:
        saved = source["nature"]
        co_trained = Nature(**saved["dimensions"], cfg=saved["config"], device=cfg["device"])
        co_trained.load_state_dict(saved)
        co_trained.actor.eval().requires_grad_(False)
    budget = training_budget(cfg, 2 if co_trained is not None else 1)
    # Initialization of fresh Nature must not depend on loading the frozen models.
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    env.env.seed(cfg["seed"])
    nature = Nature(env.n_agents * env.obs_dim, env.n_agents, env.act_dim, cfg["nature"], cfg["device"])
    critic = ResponseCritic(env.n_agents * env.obs_dim, cfg["algo"], cfg["device"])
    cfg["budget"], cfg["task"] = budget, "episodic_simple_spread"
    cfg["frozen_team"] = {"learner_type": team.learner_type, "dimensions": dimensions}
    name = run["name"] or f"spread_br_{team.learner_type}_s{cfg['seed']}_{datetime.now():%Y%m%d-%H%M%S}"
    run_dir = Path(run["log_dir"]) / name
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "checkpoints").mkdir()
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    logger = Logger(run_dir)
    counters = {"br_frames": 0, "team_frames": 0, "updates": 0, "validation_frames": 0, "eval_frames": 0}
    delta, batch_frames = br["delta_test"], budget["frames_per_batch"]
    updates = budget["actual_br_frames"] // batch_frames
    print(f"{name}: fresh Nature + independent {cfg['algo']['name']} critic, fixed delta {delta}; "
          f"requested {budget['requested_br_frames']:,}, actual {budget['actual_br_frames']:,} BR env transitions", flush=True)
    obs = env.reset()
    try:
        for _ in range(updates):
            start = time.perf_counter()
            rollout, obs, episode_returns = collect(
                env, team, nature, obs, run["rollout_len"], delta,
                value_source=critic, team_deterministic=br["team_deterministic"],
            )
            collection_seconds = time.perf_counter() - start
            start = time.perf_counter()
            metrics = disturbance_metrics(nature, rollout)
            metrics.update(update_attacker(team, nature, critic, rollout))
            update_seconds = time.perf_counter() - start
            counters["br_frames"] += batch_frames
            counters["updates"] += 1
            metrics.update({
                "phase": "best_response", "delta": delta,
                "collection/team_reward_per_step": rollout["reward_raw"].mean().item(),
                "collection/attacker_reward_per_step": -rollout["reward_raw"].mean().item(),
                "time/collection_seconds": collection_seconds, "time/update_seconds": update_seconds,
                "time/fps": batch_frames / (collection_seconds + update_seconds),
                "budget/requested_br_frames": budget["requested_br_frames"],
                "budget/actual_br_frames": budget["actual_br_frames"], "budget/discarded_frames": budget["discarded_frames"],
                "budget/team_agent_actions": counters["br_frames"] * team.n_agents,
            })
            if episode_returns.numel():
                metrics["collection/team_episode_return"] = episode_returns.mean().item()
            metrics.update({f"budget/{key}": value for key, value in counters.items()})
            for key, value in metrics.items():
                if not isinstance(value, str) and not math.isfinite(value):
                    raise FloatingPointError(f"nonfinite metric {key}: {value}")
            logger.log(counters["br_frames"], metrics)
            print(f"[{counters['br_frames']:>11,}] BR raw team reward "
                  f"{metrics['collection/team_reward_per_step']:.4f}", flush=True)
        opponents = {"fresh_nature": nature}
        if co_trained is not None:
            opponents["co_trained_nature"] = co_trained
        validation_settings = {**br, "eval_seed": br["validation_seed"], "eval_len": br["validation_len"]}
        validation = evaluate_policies(team, opponents, cfg, validation_settings, delta, baselines=False)
        evaluation = evaluate_policies(team, opponents, cfg, br, delta)
        counters["validation_frames"], counters["eval_frames"] = validation["frames"], evaluation["frames"]
        comparison = compare_attacks(validation, evaluation)
        summary = {
            **comparison, "task": cfg["task"], "delta": delta, "nature_seed": cfg["seed"],
            "source_checkpoint": str(Path(br["team_checkpoint"]).resolve()),
            "budget": budget, "counters": dict(counters), "critic_algorithm": cfg["algo"]["name"],
            "critic_config": deepcopy(critic.cfg), "nature_config": deepcopy(nature.cfg),
            "protocol": {
                "fresh_checkpoint": "final_fixed_training_budget", "selection": "lowest_team_gain_on_validation",
                "test_reporting": "all_candidates_and_descriptive_observed_minimum",
                "training_rollouts_used_as_final_evaluation": False, "exact_exploitability_claimed": False,
            },
            "validation": validation, "evaluation": evaluation,
        }
        (run_dir / "eval.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        logger.log(counters["br_frames"], {
            "phase": "evaluation", **{f"eval/{key}": value for key, value in comparison.items()},
            **{f"budget/{key}": value for key, value in counters.items()},
        })
        checkpoint = {
            "team": team.state_dict(), "nature": nature.state_dict(), "response_critic": critic.state_dict(),
            "config": cfg, "counters": counters, "delta": delta, "seed": cfg["seed"], "dimensions": dimensions,
        }
        if co_trained is not None:
            checkpoint["co_trained_nature"] = co_trained.state_dict()
        torch.save(checkpoint, run_dir / "checkpoints" / "final.pt")
        if comparison["attack_optimization_may_be_insufficient"]:
            print("Fresh Nature was weaker than co-trained Nature on validation or test; attack optimization may be insufficient.", flush=True)
    finally:
        logger.close()
    return run_dir


if __name__ == "__main__":
    main(sys.argv[1:])
