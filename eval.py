"""Evaluate frozen teams under zero, fixed, random, episode wind or saved Nature forces.

Usage (run from the repository root; replace TEAM_RUN / ATTACK_RUN):
    uv run python eval.py eval.team_checkpoint=runs/TEAM_RUN/checkpoints/final.pt
    uv run python eval.py eval.team_checkpoint=runs/TEAM_RUN/checkpoints/final.pt "eval.deltas=[0.0,0.3,0.5]" "eval.seeds=[10000,10001,10002]" "eval.modes=[zero,fixed,random]"
    uv run python eval.py eval.team_checkpoint=runs/TEAM_RUN/checkpoints/final.pt "eval.deltas=[0.0,0.3,0.5,1.0]" "eval.modes=[constant,boundary]"
    uv run python eval.py eval.team_checkpoint=runs/TEAM_RUN/checkpoints/final.pt eval.nature_checkpoint=runs/ATTACK_RUN/checkpoints/final.pt "eval.modes=[nature]" device=cpu

    Gate 0-style constant-wind scan (200 complete episodes per radius, seed 0):
    uv run python eval.py eval.team_checkpoint=runs/TEAM_RUN/checkpoints/final.pt "eval.modes=[constant]" "eval.deltas=[0.0,0.3,0.5,1.0]" "eval.seeds=[0]" run.eval_envs=200 env.max_steps=100 eval.eval_len=100

Configuration:
    Always loads configs/base.yaml, configs/algo/<algo>.yaml,
    configs/env/<env>.yaml and the fixed configs/eval.yaml. Group selectors
    default to algo=mappo env=spread. Other arguments override existing keys
    with dotted paths; quote YAML lists. eval=... is not a file selector.
    This script performs no training. Team type (MAPPO or average-reward MAPPO),
    weights, normalization and learner settings come from the checkpoint;
    algo.* does not reconfigure the frozen team. Nature is also loaded with
    its saved settings; configs/nature.yaml is not read.
    The saved environment (embedded config or adjacent config.yaml) is used
    unless env=... is explicit; env.* overrides take precedence over saved
    fields. Simple Spread dimensions/control ranges must match the team.

Parameters (eval.*; defaults and inline notes are in configs/eval.yaml):
    team_checkpoint: required baseline or robust team checkpoint.
    nature_checkpoint: optional robust/BR/standalone Nature checkpoint;
        null uses embedded Nature, if present.
    modes: null selects zero/fixed/random plus nature when available. An
        explicit list may contain zero/fixed/random/constant/boundary/nature. Zero is always
        included as the baseline; nature requires saved attacker weights.
    deltas: nonempty list of distinct nonnegative per-agent L2 force limits.
        Each radius is evaluated in a separate rollout, not ramped within an episode.
    seeds: nonempty list of distinct evaluation RNG seeds, not training seeds.
    eval_len: positive steps per env, mode, delta and seed; may span episodes.
    team_deterministic: true uses mean team actions; false samples them.
    nature_deterministic: false samples Nature; true projects its mean.
    random_mode: disk (uniform disk) or circle (boundary); independent draws
        per agent at every step. random with disk is the ordinary-training noise mode.
    constant mode: independent uniform-disk force per environment and agent,
        held for the episode; redraw only when that environment resets.
    boundary mode: same lifetime, but drawn uniformly on the circle at delta.
        Both reuse the ordinary-training wind sampler with an isolated evaluation RNG.
    fixed_direction: finite nonzero 2D direction, normalized and scaled by
        delta; the same wind is held across agents, steps and resets.
    run.eval_envs: positive parallel env count. run.log_dir / run.name set
        output location; null name generates eval_<algorithm>_<timestamp>.
    device: uses base.yaml's default; choose device=cpu if CUDA is unavailable.
        run.total_frames, run.num_envs, run.rollout_len and run.eval_every are
        training controls and do not set the evaluation budget.

Outputs and interpretation:
    Creates a new runs/<name>/ with config.yaml, eval.json (individual rows
    and summaries) and summary.csv; existing output directories are rejected.
    gain is mean raw reward per step over all transitions. episode_return_mean
    uses completed episodes only. Drops subtract the attacked score from the
    zero-force score at the same seed/delta. Standard deviations across eval
    seeds describe one fixed checkpoint, not variation across training seeds.
    eval.json includes per-seed episode_return_mean/std for each mode and radius;
    summary.csv aggregates seed means and includes the drop from zero force.
"""

import csv
import json
import math
import statistics
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import torch
import yaml

from algos.nature import Nature
from utils.config import load_config, restore_environment
from utils.robust_training import evaluate_policies, load_team, make_env


def validate_config(cfg):
    settings = cfg["eval"]
    if not settings["team_checkpoint"]:
        raise ValueError("eval.team_checkpoint is required")
    for key, value in {"run.eval_envs": cfg["run"]["eval_envs"],
                       "eval.eval_len": settings["eval_len"], "env.max_steps": cfg["env"]["max_steps"]}.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("deltas", "seeds"):
        values = settings[key]
        if not isinstance(values, list) or not values:
            raise ValueError(f"eval.{key} must be a nonempty list")
        if key == "deltas":
            valid = all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in values)
        else:
            valid = all(type(v) is int and 0 <= v < 2**32 for v in values)
        if not valid or len(set(values)) != len(values):
            raise ValueError(f"eval.{key} must contain distinct valid {'nonnegative strengths' if key == 'deltas' else 'integer seeds'}")
    if settings["random_mode"] not in ("disk", "circle"):
        raise ValueError("eval.random_mode must be disk or circle")
    direction = settings["fixed_direction"]
    if (not isinstance(direction, list) or len(direction) != 2
            or not all(type(v) in (int, float) and math.isfinite(v) for v in direction)
            or not any(direction)):
        raise ValueError("eval.fixed_direction must be a finite nonzero 2D direction")
    for key in ("team_deterministic", "nature_deterministic"):
        if type(settings[key]) is not bool:
            raise ValueError(f"eval.{key} must be true or false")
    modes = settings["modes"]
    if modes is not None and (not isinstance(modes, list) or not modes
            or any(v not in ("zero", "fixed", "random", "constant", "boundary", "nature") for v in modes)
            or len(set(modes)) != len(modes)):
        raise ValueError("eval.modes must be a nonempty list of zero/fixed/random/constant/boundary/nature")


def load_models(cfg, source):
    team = load_team(source, cfg["device"])
    for module in (team.actor, team.critic, team.value_norm):
        module.eval().requires_grad_(False)
    nature_path = cfg["eval"]["nature_checkpoint"]
    attack_source = torch.load(nature_path, map_location=cfg["device"], weights_only=True) if nature_path else source
    nature_state = attack_source.get("nature")
    if attack_source.get("learner_type") == "nature":
        nature_state = attack_source
    if nature_path and nature_state is None:
        raise ValueError("eval.nature_checkpoint does not contain Nature weights")
    modes = cfg["eval"]["modes"]
    if modes is None:
        modes = ["zero", "fixed", "random"] + (["nature"] if nature_state is not None else [])
    modes = ["zero", *(mode for mode in modes if mode != "zero")]
    opponents = {}
    if "nature" in modes:
        if nature_state is None:
            raise ValueError("nature mode needs embedded Nature or eval.nature_checkpoint")
        expected = {"state_dim": team.n_agents * team.obs_dim, "n_agents": team.n_agents, "act_dim": team.act_dim}
        if nature_state["dimensions"] != expected:
            raise ValueError("Nature observation/action dimensions do not match the team")
        nature = Nature(**nature_state["dimensions"], cfg=nature_state["config"], device=cfg["device"])
        nature.load_state_dict(nature_state)
        nature.actor.eval().requires_grad_(False)
        opponents["nature"] = nature
    return team, opponents, modes


def summarize(rows):
    summaries = []
    for delta, mode in dict.fromkeys((row["delta"], row["mode"]) for row in rows):
        group = [row for row in rows if row["delta"] == delta and row["mode"] == mode]
        summary = {"delta": delta, "mode": mode, "eval_seed_count": len(group),
                   "frames": sum(row["frames"] for row in group), "episodes": sum(row["episodes"] for row in group)}
        for key in ("gain", "episode_return_mean", "gain_drop", "episode_return_drop", "disturbance_norm_mean"):
            values = [row[key] for row in group if row[key] is not None]
            summary[key] = statistics.mean(values) if values else None
            if key in ("gain", "episode_return_mean"):
                summary[f"{key}_std_across_eval_seeds"] = statistics.pstdev(values) if values else None
        summary["disturbance_norm_max"] = max(row["disturbance_norm_max"] for row in group)
        summaries.append(summary)
    return summaries


def main(args: list[str]) -> Path:
    cfg = load_config(args, extra_configs=("eval",))
    validate_config(cfg)
    if torch.device(cfg["device"]).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; choose device=cpu explicitly")
    checkpoint_path = Path(cfg["eval"]["team_checkpoint"])
    source = torch.load(checkpoint_path, map_location=cfg["device"], weights_only=True)
    restore_environment(cfg, source, checkpoint_path, args)
    validate_config(cfg)
    team, opponents, modes = load_models(cfg, source)
    cfg["algo"] = deepcopy(team.cfg)
    env = make_env(cfg, 1, cfg["eval"]["seeds"][0])
    if (not env._supports_disturbance or team.n_agents != env.n_agents
            or team.obs_dim != env.obs_dim or team.act_dim != env.act_dim
            or not torch.equal(team.u_range, env.u_range)):
        raise ValueError("evaluation environment must be Simple Spread matching the saved team's dimensions and control range")
    settings, run = cfg["eval"], cfg["run"]
    name = run["name"] or f"eval_{team.learner_type}_{datetime.now():%Y%m%d-%H%M%S-%f}"
    run_dir = Path(run["log_dir"]) / name
    run_dir.mkdir(parents=True, exist_ok=False)
    settings["modes"] = modes
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"Frozen {team.learner_type}; modes={modes}; deltas={settings['deltas']}; seeds={settings['seeds']}", flush=True)
    print("mode       delta   raw reward/step   episode return   return drop", flush=True)
    rows = []
    for seed in settings["seeds"]:
        protocol = {**settings, "eval_seed": seed}
        for delta in settings["deltas"]:
            evaluation = evaluate_policies(team, opponents, cfg, protocol, delta, modes=modes)
            baseline = evaluation["modes"]["zero"]
            for mode, metrics in evaluation["modes"].items():
                episode_return = metrics["episode_return_mean"]
                row = {"seed": seed, "delta": delta, "mode": mode, **metrics,
                       "gain_drop": baseline["gain"] - metrics["gain"],
                       "episode_return_drop": baseline["episode_return_mean"] - episode_return if episode_return is not None else None}
                rows.append(row)
            print(f"Finished seed={seed}, delta={delta}", flush=True)
    summaries = summarize(rows)
    for row in summaries:
        ret = f"{row['episode_return_mean']:.2f}" if row["episode_return_mean"] is not None else "n/a"
        drop = f"{row['episode_return_drop']:.2f}" if row["episode_return_drop"] is not None else "n/a"
        print(f"{row['mode']:<10} {row['delta']:5g} {row['gain']:17.4f} {ret:>16} {drop:>13}", flush=True)
    report = {
        "task": "episodic_simple_spread", "team_algorithm": team.learner_type,
        "team_checkpoint": str(checkpoint_path.resolve()),
        "nature_checkpoint": str(Path(settings["nature_checkpoint"]).resolve()) if settings["nature_checkpoint"] else None,
        "nature_source": "external" if settings["nature_checkpoint"] else ("embedded" if opponents else None),
        "settings": deepcopy(settings), "environment": deepcopy(cfg["env"]), "num_envs": run["eval_envs"],
        "attack_rng": evaluation["attack_rng"],
        "constant_scope": evaluation["constant_scope"], "boundary_scope": evaluation["boundary_scope"],
        "frames": sum(row["frames"] for row in rows), "training_frames": 0,
        "statistics": {
            "gain": "mean raw environment reward per step, including all evaluation steps; higher is better",
            "episode_return_mean": "mean raw return over completed episodes; partial episodes excluded",
            "drop": "zero-disturbance score minus attacked score at the same seed; positive means degradation",
            "std_across_eval_seeds": "population std of evaluation-seed means for this fixed checkpoint; not training-seed variability or a confidence interval",
            "gain_std_across_envs": "std across each environment's time-averaged reward",
        },
        "summary": summaries, "results": rows,
    }
    (run_dir / "eval.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    with (run_dir / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(f"Saved evaluation to {run_dir}", flush=True)
    return run_dir


if __name__ == "__main__":
    main(sys.argv[1:])
