"""Shared helpers for two-team self-play on Simple Tag (train/eval/render)."""

from pathlib import Path

import torch

from algos.avg_reward_mappo import AVG_MAPPO
from algos.mappo import MAPPO
from algos.separate import SeparateAvgRewardMAPPO, SeparateMAPPO
from envs.tag_env import TEAMS, TagEnv

LEARNERS = {"mappo": MAPPO, "avg_reward_mappo": AVG_MAPPO}
LEARNERS |= {"separate_mappo": SeparateMAPPO, "separate_avg_reward_mappo": SeparateAvgRewardMAPPO}
SEPARATE = {"mappo": "separate_mappo", "avg_reward_mappo": "separate_avg_reward_mappo"}


def make_env(env_cfg: dict, num_envs: int, device, seed, **overrides) -> TagEnv:
    settings = {"delta": env_cfg["delta"], "wind": env_cfg["wind"], **overrides}
    return TagEnv(num_envs, device, seed, env_cfg["max_steps"], **settings, **env_cfg["kwargs"])


def build_agents(env: TagEnv, algo_name: str, algo_cfg: dict, device) -> dict:
    if algo_cfg.get("separate_networks"):
        algo_name = SEPARATE[algo_name]
    cls = LEARNERS[algo_name]
    return {team: cls(env.obs_dim[team], env.n[team], env.act_dim, env.u_range[team], algo_cfg, device) for team in TEAMS}


def save_checkpoint(path: Path, agents: dict, cfg: dict, frames: int):
    torch.save({"frames": frames, "config": cfg, **{team: agents[team].state_dict() for team in TEAMS}}, path)


def load_team(path, team: str, env: TagEnv, device):
    """Load one team's learner from a train_tag.py checkpoint."""
    state = torch.load(path, map_location=device, weights_only=False)
    team_state = state[team]
    cls = LEARNERS[team_state["learner_type"]]
    agent = cls(env.obs_dim[team], env.n[team], env.act_dim, env.u_range[team], team_state["config"], device)
    agent.load_state_dict(team_state)
    return agent


@torch.no_grad()
def evaluate(env: TagEnv, agents: dict, deterministic: bool = True) -> dict:
    """One synchronized episode per env (all envs reset together). Returns per-env tensors."""
    obs = env.reset()
    returns = {team: torch.zeros(env.num_envs, device=env.device) for team in TEAMS}
    catches = torch.zeros(env.num_envs, device=env.device)
    for _ in range(env.max_steps):
        actions = {team: agents[team].env_action(agents[team].act(obs[team], deterministic=deterministic)[0]) for team in TEAMS}
        obs, reward, _, _, info = env.step(actions)
        for team in TEAMS:
            returns[team] += reward[team]
        catches += info["catches"]
    return {"adversary_return": returns["adversary"], "good_return": returns["good"], "catches": catches}
