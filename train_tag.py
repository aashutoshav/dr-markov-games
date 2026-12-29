"""Two-team self-play MAPPO on VMAS Simple Tag (2 predators vs 2 prey), with DR wind.

Usage:
    uv run python train_tag.py algo=mappo seed=0
    uv run python train_tag.py algo=avg_reward_mappo env.wind=constant env.delta=0.3 seed=0

Loads configs/base.yaml, configs/algo/<algo>.yaml and configs/env/tag.yaml
(env defaults to tag here). Each team gets its own learner of the selected type
(same hyperparameters): a shared actor over that team's agents with one-hot IDs
and a critic on the concatenated observations of that team. Both teams act in
the same rollouts and are updated on them simultaneously.

With algo.separate_networks=true every agent gets its own actor (own observation)
and critic (team observations) instead.

Wind (env.wind / env.delta) is applied to all 4 agents during training and the
built-in evaluation; env.delta is a fraction of each agent's force limit.

Outputs runs/<name>/: config.yaml, metrics.jsonl, TensorBoard events,
checkpoints/final.pt (both teams) and eval.json.
"""

import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from algos import avg_reward_mappo
from algos.mappo import gae
from envs.tag_env import TEAMS
from utils.config import load_config
from utils.logger import Logger
from utils.tag import build_agents, evaluate, make_env, save_checkpoint


def with_agent_axis(x: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Give team-level x an agent axis when like holds one value per agent."""
    return x.unsqueeze(-1) if like.dim() > x.dim() else x


@torch.no_grad()
def collect(env, agents, obs, rollout_len, *, discounted: bool, gamma=None, bootstrap_truncation=False):
    steps = {team: [] for team in TEAMS}
    episode_returns = {team: [] for team in TEAMS}
    catches = []
    for _ in range(rollout_len):
        out = {team: agents[team].act(obs[team]) for team in TEAMS}
        value_n = {team: agents[team].critic(obs[team].flatten(-2)) for team in TEAMS}
        next_obs, reward, terminated, truncated, info = env.step(
            {team: agents[team].env_action(out[team][0]) for team in TEAMS}
        )
        done = terminated | truncated
        for team in TEAMS:
            r = reward[team]
            if discounted and bootstrap_truncation:  # a time limit is not a real end
                bootstrap = agents[team].value(info["final_obs"][team])
                cut = with_agent_axis(truncated & ~terminated, bootstrap)
                r = with_agent_axis(r, bootstrap) + gamma * cut * bootstrap
            steps[team].append({"obs": obs[team], "u": out[team][0], "logp": out[team][1],
                                "value_n": value_n[team], "reward": r, "done": done})
            episode_returns[team].append(info["episode_return"][team])
        catches.append(info["catches"])
        obs = next_obs
    batches = {team: {key: torch.stack([s[key] for s in steps[team]]) for key in steps[team][0]} for team in TEAMS}
    returns = {team: torch.cat(episode_returns[team]) for team in TEAMS}
    return batches, obs, returns, torch.stack(catches)


def advantages(agent, batch, last_obs, algo_name, algo):
    with torch.no_grad():
        values = agent.value_norm.denormalize(batch["value_n"])
        last_value = agent.value(last_obs)
        reward = with_agent_axis(batch["reward"], values).expand_as(values).contiguous()
        done = with_agent_axis(batch["done"], values)
        if algo_name == "mappo":
            adv, ret = gae(reward, values, done, last_value, algo["gamma"], algo["gae_lambda"])
        else:
            next_values = torch.cat([values[1:], last_value.unsqueeze(0)])
            agent.update_average_statistics(reward, values)
            adv, ret = avg_reward_mappo.gae(reward, values, next_values, agent.average_reward, algo["gae_lambda"])
    batch["adv"], batch["returns"] = adv, ret
    return values


def main(args: list[str]) -> Path:
    if not any(a.startswith("env=") for a in args):
        args = ["env=tag", *args]
    cfg = load_config(args)
    run, algo, env_cfg = cfg["run"], cfg["algo"], cfg["env"]
    algo_name = algo["name"]
    if cfg["device"] != "cpu" and not torch.cuda.is_available():
        print("CUDA unavailable, using cpu")
        cfg["device"] = "cpu"
    device = cfg["device"]
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    name = run["name"] or f"tag_{algo_name}_{env_cfg['wind']}_s{cfg['seed']}_{datetime.now():%Y%m%d-%H%M%S}"
    run_dir = Path(run["log_dir"]) / name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    env = make_env(env_cfg, run["num_envs"], device, cfg["seed"])
    eval_env = make_env(env_cfg, run["eval_envs"], device, 10_000 + cfg["seed"])
    agents = build_agents(env, algo_name, algo, device)
    logger = Logger(run_dir)

    frames_per_batch = run["num_envs"] * run["rollout_len"]
    n_updates = max(1, run["total_frames"] // frames_per_batch)
    print(f"{name}: {n_updates} updates of {frames_per_batch:,} frames on {device}", flush=True)

    discounted = algo_name == "mappo"
    obs = env.reset()
    frames = 0
    for update in range(1, n_updates + 1):
        start = time.perf_counter()
        batches, obs, ep_returns, catches = collect(
            env, agents, obs, run["rollout_len"], discounted=discounted,
            gamma=algo.get("gamma"), bootstrap_truncation=algo.get("bootstrap_truncation", False),
        )
        metrics = {"collection/catches_per_step": catches.mean().item()}
        for team in TEAMS:
            batch = batches[team]
            values = advantages(agents[team], batch, obs[team], algo_name, algo)
            stats = agents[team].update(batch)
            metrics.update({f"{team}/{k}": v for k, v in stats.items()})
            metrics[f"{team}/reward_per_step"] = batch["reward"].mean().item()
            metrics[f"{team}/explained_variance"] = (1 - (batch["returns"] - values).var() / batch["returns"].var()).item()
            if not discounted:
                average_reward, average_value = agents[team].average_reward, agents[team].average_value
                metrics[f"{team}/average_reward"] = average_reward.mean().item()
                for i in range(average_reward.numel() if average_reward.dim() else 0):
                    metrics[f"{team}/agent{i}/average_reward"] = average_reward[i].item()
                    metrics[f"{team}/agent{i}/average_value"] = average_value[i].item()
            if ep_returns[team].numel():
                metrics[f"collection/{team}_return"] = ep_returns[team].mean().item()
        frames += frames_per_batch
        metrics["time/fps"] = frames_per_batch / (time.perf_counter() - start)

        if (run["eval_every"] and update % run["eval_every"] == 0) or update == n_updates:
            result = evaluate(eval_env, agents)
            metrics.update({f"eval/{k}": v.mean().item() for k, v in result.items()})
        logger.log(frames, metrics)

        line = f"[{frames:>11,}] catches/step {metrics['collection/catches_per_step']:.3f}"
        if "eval/catches" in metrics:
            line += f"  eval catches/ep {metrics['eval/catches']:6.2f}"
        print(f"{line}  kl adv {metrics['adversary/policy/approx_kl']:.4f} good {metrics['good/policy/approx_kl']:.4f}"
              f"  fps {metrics['time/fps']:,.0f}", flush=True)

    save_checkpoint(run_dir / "checkpoints" / "final.pt", agents, cfg, frames)
    summary = {"frames": frames, "episodes": result["catches"].numel(),
               "wind": env_cfg["wind"], "delta": env_cfg["delta"]}
    for key, value in result.items():
        summary[f"{key}_mean"] = value.mean().item()
        summary[f"{key}_std"] = value.std().item()
    (run_dir / "eval.json").write_text(json.dumps(summary, indent=2))
    logger.close()
    return run_dir


if __name__ == "__main__":
    main(sys.argv[1:])
