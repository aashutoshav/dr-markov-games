import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import torch
import yaml
from tqdm.auto import tqdm

from algos.avg_reward_mappo import AVG_MAPPO, gae
from envs.tag_env import TEAMS, TagEnv
from utils.config import load_config
from utils.logger import Logger


@torch.no_grad()
def collect(env: TagEnv, agents: dict[str, AVG_MAPPO], obs: dict[str, torch.Tensor], rollout_len: int):
    steps = {team: [] for team in TEAMS}
    episode_returns = {team: [] for team in TEAMS}
    for _ in range(rollout_len):
        actions = {}
        for team in TEAMS:
            agent = agents[team]
            u, logp = agent.act(obs[team])
            actions[team] = agent.env_action(u)
            steps[team].append({"obs": obs[team], "u": u, "logp": logp})
        next_obs, rewards, terminated, truncated, info = env.step(actions)
        done = terminated | truncated
        for team in TEAMS:
            step = steps[team][-1]
            step["value_n"] = agents[team].critic(obs[team].flatten(-2))
            step["reward"] = rewards[team]
            step["done"] = done
            episode_returns[team].append(info["episode_return"][team])
        obs = next_obs
    batches = {
        team: {key: torch.stack([step[key] for step in steps[team]]) for key in steps[team][0]}
        for team in TEAMS
    }
    returns = {team: torch.cat(items) for team, items in episode_returns.items()}
    return batches, obs, returns


@torch.no_grad()
def evaluate(env: TagEnv, agents: dict[str, AVG_MAPPO]) -> dict[str, torch.Tensor]:
    obs = env.reset()
    returns = {team: torch.zeros(env.num_envs, device=env.device) for team in TEAMS}
    running = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for _ in range(env.max_steps):
        actions = {team: agents[team].env_action(agents[team].act(obs[team], deterministic=True)[0]) for team in TEAMS}
        obs, rewards, terminated, truncated, _ = env.step(actions)
        done = terminated | truncated
        for team in TEAMS:
            returns[team] += rewards[team] * running
        running &= ~done
    return returns


def save_reward_plot(path: Path, points: dict[str, list[tuple[int, float]]]):
    """Write a small dependency-free SVG of the evaluation reward curves."""
    width, height, pad = 800, 440, 55
    all_points = [point for series in points.values() for point in series]
    if not all_points:
        return
    x_max = max(x for x, _ in all_points) or 1
    y_min = min(y for _, y in all_points)
    y_max = max(y for _, y in all_points)
    y_span = max(y_max - y_min, 1.0)
    colors = {"good": "#238636", "adversary": "#cf222e"}
    body = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="white"/>',
            f'<text x="{width/2}" y="25" text-anchor="middle" font-family="sans-serif" font-size="18">Tag evaluation returns</text>',
            f'<path d="M {pad} {pad} V {height-pad} H {width-pad}" fill="none" stroke="#777"/>',
            f'<text x="{width/2}" y="{height-10}" text-anchor="middle" font-family="sans-serif" font-size="13">Training frames</text>',
            f'<text transform="translate(16 {height/2}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="13">Episode return</text>']
    for team, series in points.items():
        if not series:
            continue
        coords = []
        for x, y in series:
            px = pad + (width - 2 * pad) * x / x_max
            py = height - pad - (height - 2 * pad) * (y - y_min) / y_span
            coords.append(f"{px:.1f},{py:.1f}")
        body.append(f'<polyline points="{" ".join(coords)}" fill="none" stroke="{colors[team]}" stroke-width="2"/>')
        body.append(f'<text x="{width-130}" y="{pad + (0 if team == "good" else 20)}" font-family="sans-serif" font-size="14" fill="{colors[team]}">{escape(team)}</text>')
    body.append('</svg>')
    path.write_text("\n".join(body))


def main(args: list[str]) -> Path:
    cfg = load_config(["env=tag", "algo=avg_reward_mappo", *args])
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

    env = TagEnv(run["num_envs"], device, cfg["seed"], env_cfg["max_steps"],
                 delta=env_cfg["delta"], wind=env_cfg["wind"], **env_cfg["kwargs"])
    eval_env = TagEnv(run["eval_envs"], device, None, env_cfg["max_steps"],
                      delta=env_cfg["delta"], wind=env_cfg["wind"], **env_cfg["kwargs"])
    team_cfgs = {team: {**{k: v for k, v in algo.items() if k not in ("name", "good", "adversary")}, **algo.get(team, {})}
                 for team in TEAMS}
    agents = {
        team: AVG_MAPPO(env.obs_dim[team], env.n[team], env.act_dim, env.u_range[team], team_cfgs[team], device)
        for team in TEAMS
    }
    logger = Logger(run_dir)

    frames_per_batch = run["num_envs"] * run["rollout_len"]
    n_updates = max(1, run["total_frames"] // frames_per_batch)
    print(f"{name}: {n_updates} updates of {frames_per_batch:,} frames on {device}", flush=True)

    obs = env.reset()
    frames = 0
    curves = {team: [] for team in TEAMS}
    eval_returns = {}
    progress = tqdm(range(1, n_updates + 1), desc=name, unit="update")
    for update in progress:
        start = time.perf_counter()
        batches, obs, episode_returns = collect(env, agents, obs, run["rollout_len"])
        metrics = {}
        for team in TEAMS:
            agent, batch = agents[team], batches[team]
            with torch.no_grad():
                values = agent.value_norm.denormalize(batch["value_n"])
                last_value = agent.value(obs[team])
                next_values = torch.cat([values[1:], last_value.unsqueeze(0)])
                agent.update_average_statistics(batch["reward"], values)
            batch["adv"], batch["returns"] = gae(
                batch["reward"], values, next_values, agent.average_reward, team_cfgs[team].get("gae_lambda", 0.9)
            )
            stats = agent.update(batch)
            metrics.update({f"{team}/{key}": value for key, value in stats.items()})
            metrics[f"{team}/collection/reward_per_step"] = batch["reward"].mean().item()
            metrics[f"{team}/average_reward/estimate"] = agent.average_reward.item()
            metrics[f"{team}/value/explained_variance"] = (
                1 - (batch["returns"] - values).var() / batch["returns"].var().clamp_min(1e-8)
            ).item()
            if episode_returns[team].numel():
                metrics[f"{team}/collection/episode_return"] = episode_returns[team].mean().item()

        frames += frames_per_batch
        metrics["time/fps"] = frames_per_batch / (time.perf_counter() - start)
        if (run["eval_every"] and update % run["eval_every"] == 0) or update == n_updates:
            eval_returns = evaluate(eval_env, agents)
            for team in TEAMS:
                metrics[f"{team}/eval/episode_return"] = eval_returns[team].mean().item()
                curves[team].append((frames, metrics[f"{team}/eval/episode_return"]))
        logger.log(frames, metrics)
        progress.set_postfix(
            frames=f"{frames:,}",
            good=f"{metrics.get('good/collection/episode_return', float('nan')):.2f}",
            adversary=f"{metrics.get('adversary/collection/episode_return', float('nan')):.2f}",
            fps=f"{metrics['time/fps']:.0f}",
        )

    for team in TEAMS:
        torch.save({"frames": frames, **agents[team].state_dict()}, run_dir / "checkpoints" / f"{team}_final.pt")
    save_reward_plot(run_dir / "training_curves.svg", curves)
    summary = {"frames": frames, "teams": {team: {
        "episodes": eval_returns[team].numel(),
        "episode_return_mean": eval_returns[team].mean().item(),
        "episode_return_std": eval_returns[team].std().item(),
    } for team in TEAMS}}
    (run_dir / "eval.json").write_text(json.dumps(summary, indent=2))
    logger.close()
    return run_dir


if __name__ == "__main__":
    main(sys.argv[1:])
