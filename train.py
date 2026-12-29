import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from algos.mappo import MAPPO, gae
from envs.vmas_env import VmasEnv
from utils.config import load_config
from utils.logger import Logger


@torch.no_grad()
def collect(env: VmasEnv, agent: MAPPO, obs: torch.Tensor, rollout_len: int, gamma: float, bootstrap_truncation: bool):
    steps, episode_returns = [], []
    for _ in range(rollout_len):
        u, logp = agent.act(obs)
        value_n = agent.critic(obs.flatten(-2))
        next_obs, reward, terminated, truncated, info = env.step(agent.env_action(u))
        if bootstrap_truncation:  # a time limit is not a real end
            reward = reward + gamma * (truncated & ~terminated) * agent.value(info["final_obs"])
        steps.append(
            {"obs": obs, "u": u, "logp": logp, "value_n": value_n, "reward": reward, "done": terminated | truncated}
        )
        episode_returns.append(info["episode_return"])
        obs = next_obs
    batch = {key: torch.stack([step[key] for step in steps]) for key in steps[0]}
    return batch, obs, torch.cat(episode_returns)


@torch.no_grad()
def evaluate(env: VmasEnv, agent: MAPPO) -> torch.Tensor:
    obs = env.reset()
    returns = torch.zeros(env.num_envs, device=env.device)
    running = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for _ in range(env.max_steps):
        u, _ = agent.act(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(agent.env_action(u))
        returns += reward * running
        running &= ~(terminated | truncated)
    return returns


def main(args: list[str]) -> Path:
    cfg = load_config(args)
    run, algo, env_cfg = cfg["run"], cfg["algo"], cfg["env"]
    if cfg["device"] != "cpu" and not torch.cuda.is_available():
        print("CUDA unavailable, using cpu")
        cfg["device"] = "cpu"
    device = cfg["device"]
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    name = run["name"] or f"{env_cfg['name']}_{algo['name']}_s{cfg['seed']}_{datetime.now():%Y%m%d-%H%M%S}"
    run_dir = Path(run["log_dir"]) / name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    wind_settings = {"delta": env_cfg["delta"], "wind": env_cfg["wind"]}
    env = VmasEnv(env_cfg["scenario"], run["num_envs"], device, cfg["seed"], env_cfg["max_steps"],
                  **wind_settings, **env_cfg["kwargs"])
    eval_env = VmasEnv(env_cfg["scenario"], run["eval_envs"], device, None, env_cfg["max_steps"],
                       **wind_settings, **env_cfg["kwargs"])
    agent = MAPPO(env.obs_dim, env.n_agents, env.act_dim, env.u_range, algo, device)
    logger = Logger(run_dir)

    frames_per_batch = run["num_envs"] * run["rollout_len"]
    n_updates = max(1, run["total_frames"] // frames_per_batch)
    print(f"{name}: {n_updates} updates of {frames_per_batch:,} frames on {device}", flush=True)

    obs = env.reset()
    frames = 0
    for update in range(1, n_updates + 1):
        start = time.perf_counter()
        batch, obs, episode_returns = collect(
            env, agent, obs, run["rollout_len"], algo["gamma"], algo["bootstrap_truncation"]
        )
        with torch.no_grad():
            values = agent.value_norm.denormalize(batch["value_n"])
            last_value = agent.value(obs)
        batch["adv"], batch["returns"] = gae(
            batch["reward"], values, batch["done"], last_value, algo["gamma"], algo["gae_lambda"]
        )
        stats = agent.update(batch)
        frames += frames_per_batch

        metrics = {
            **stats,
            "collection/reward_per_step": batch["reward"].mean().item(),
            "value/explained_variance": (1 - (batch["returns"] - values).var() / batch["returns"].var()).item(),
            "time/fps": frames_per_batch / (time.perf_counter() - start),
        }
        if episode_returns.numel():
            metrics["collection/episode_return"] = episode_returns.mean().item()
        if (run["eval_every"] and update % run["eval_every"] == 0) or update == n_updates:
            eval_returns = evaluate(eval_env, agent)
            metrics["eval/episode_return"] = eval_returns.mean().item()
        logger.log(frames, metrics)

        line = f"[{frames:>11,}] return {metrics.get('collection/episode_return', float('nan')):8.2f}"
        if "eval/episode_return" in metrics:
            line += f"  eval {metrics['eval/episode_return']:8.2f}"
        print(f"{line}  kl {stats['policy/approx_kl']:.4f}  fps {metrics['time/fps']:,.0f}", flush=True)

    torch.save({"frames": frames, **agent.state_dict()}, run_dir / "checkpoints" / "final.pt")
    summary = {
        "frames": frames,
        "episodes": eval_returns.numel(),
        "episode_return_mean": eval_returns.mean().item(),
        "episode_return_std": eval_returns.std().item(),
    }
    (run_dir / "eval.json").write_text(json.dumps(summary, indent=2))
    logger.close()
    return run_dir


if __name__ == "__main__":
    main(sys.argv[1:])
