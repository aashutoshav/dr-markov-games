"""Sampling/evaluation shared by alternating training and independent best response."""

import random
from contextlib import contextmanager
from copy import deepcopy

import numpy as np
import torch
from vmas.simulator.environment.environment import Environment

from algos.avg_reward_mappo import AVG_MAPPO, gae as average_gae
from algos.mappo import MAPPO, gae
from algos.nature import mean_penalty
from envs.disturbances import Wind, fixed_wind, sample_uniform_circle, sample_uniform_disk
from envs.vmas_env import VmasEnv

LEARNERS = {"mappo": MAPPO, "avg_reward_mappo": AVG_MAPPO}


def make_env(cfg, num_envs, seed):
    env = cfg["env"]
    return VmasEnv(env["scenario"], num_envs, cfg["device"], seed, env["max_steps"], **env["kwargs"])


def load_team(state, device):
    """Reconstruct a phase-2+ team from either a nominal or robust checkpoint."""
    team_state = state["team"] if "team" in state else state
    team = LEARNERS[team_state["learner_type"]](
        **team_state["dimensions"], u_range=team_state["u_range"], cfg=team_state["config"], device=device
    )
    team.load_state_dict(team_state)
    return team


@torch.no_grad()
def collect(env, team, nature, obs, rollout_len, delta, *, value_source=None, team_deterministic=False):
    value_source = team if value_source is None else value_source
    steps, episode_returns = [], []
    for _ in range(rollout_len):
        state = obs.flatten(-2)
        u, team_logp = team.act(obs, deterministic=team_deterministic)
        z, nature_logp = nature.act(state)
        value = value_source.value(obs)
        next_obs, reward, terminated, truncated, info = env.step(team.env_action(u), z, delta=delta)
        steps.append({
            "obs": obs, "next_obs": next_obs, "team_u": u, "team_old_logp": team_logp,
            "nature_z": z, "nature_old_logp": nature_logp, "reward_raw": reward,
            "terminated": terminated, "truncated": truncated, "value": value,
            "final_value": value_source.value(info["final_obs"]), "disturbance": info["disturbance"],
        })
        episode_returns.append(info["episode_return"])
        obs = next_obs
    batch = {key: torch.stack([step[key] for step in steps]) for key in steps[0]}
    batch["last_value"], batch["delta"] = value_source.value(obs), delta
    return batch, obs, torch.cat(episode_returns)


@torch.no_grad()
def compute_advantages(rollout, cfg, *, reward_sign=1.0, average_reward=None):
    """GAE using the rollout's own value source; preserve its raw team rewards."""
    reward, values = reward_sign * rollout["reward_raw"], rollout["value"]
    if average_reward is not None:
        next_values = torch.cat((values[1:], rollout["last_value"].unsqueeze(0)))
        adv, returns = average_gae(reward, values, next_values, average_reward, cfg["gae_lambda"])
    else:
        if cfg["bootstrap_truncation"]:
            mask = rollout["truncated"] & ~rollout["terminated"]
            reward = reward + cfg["gamma"] * mask * rollout["final_value"]
        adv, returns = gae(reward, values, rollout["terminated"] | rollout["truncated"],
                           rollout["last_value"], cfg["gamma"], cfg["gae_lambda"])
    return adv, returns


@torch.no_grad()
def disturbance_metrics(nature, rollout):
    actual = rollout["disturbance"].norm(dim=-1)
    latent = rollout["nature_z"].norm(dim=-1)
    dist = nature.actor(rollout["obs"].flatten(-2))
    delta = rollout["delta"]
    radius = dist.loc.norm(dim=-1)
    penalty = mean_penalty(dist.loc, delta).item()
    return {
        "disturbance/norm_mean": actual.mean().item(), "disturbance/norm_max": actual.max().item(),
        "disturbance/latent_norm_mean": latent.mean().item(), "disturbance/latent_norm_max": latent.max().item(),
        "disturbance/boundary_fraction": (actual >= delta * (1 - 1e-5)).float().mean().item() if delta > 0 else 0.0,
        "nature/rollout_std": dist.scale.mean().item(),
        "nature/rollout_mean_penalty": penalty,
        "nature/rollout_penalty": penalty,
        "nature/rollout_penalty_radius": radius.mean().item(),
        "nature/rollout_penalty_violation_fraction": (radius > delta).float().mean().item(),
    }


@contextmanager
def isolated_evaluation_rng():
    # VMAS 1.5.2 shares this class-level CPU/NumPy/Python RNG across environments.
    vmas_state = deepcopy(Environment.vmas_random_state)
    numpy_state, python_state = np.random.get_state(), random.getstate()
    cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=cuda_devices):
        try:
            yield
        finally:
            Environment.vmas_random_state[:] = vmas_state
            np.random.set_state(numpy_state)
            random.setstate(python_state)


@torch.no_grad()
def evaluate_policies(team, opponents, cfg, settings, delta, *, baselines=True, modes=None):
    run = cfg["run"]
    seed, length = settings["eval_seed"], settings["eval_len"]
    results = {}
    with isolated_evaluation_rng():
        # A CUDA checkpoint can be loaded on CPU without rewriting its history.
        eval_cfg = {**cfg, "device": str(team.u_range.device)}
        env = make_env(eval_cfg, run["eval_envs"], seed)
        mode_names = ("zero", "fixed", "random") if baselines else ()
        selected = (*mode_names, *opponents) if modes is None else tuple(modes)
        for mode in selected:
            torch.manual_seed(seed)
            env.env.seed(seed)
            obs = env.reset()
            # VMAS isolates CPU RNG, but CUDA resets use the global CUDA RNG.
            # Attack samples must not change the next episode's initial layout.
            attack_seed = (seed + 1_000_003) % 2**32
            attack_generator = torch.Generator(device=env.device).manual_seed(attack_seed)
            episode_wind = None
            if mode in ("constant", "boundary"):
                episode_wind = Wind(mode, delta, env.num_envs, env.n_agents, device=env.device, seed=attack_seed)
                episode_wind.redraw()
            gains = torch.zeros(env.num_envs, device=env.device)
            episode_returns = []
            norm_sum = torch.zeros((), device=env.device)
            norm_max = torch.zeros((), device=env.device)
            wind = fixed_wind(env.num_envs, env.n_agents, delta, settings["fixed_direction"], device=env.device)
            for _ in range(length):
                u, _ = team.act(obs, deterministic=settings["team_deterministic"])
                if mode == "zero":
                    force = None
                elif mode == "fixed":
                    force = wind
                elif mode == "random":
                    sampler = sample_uniform_disk if settings["random_mode"] == "disk" else sample_uniform_circle
                    force = sampler(env.num_envs, env.n_agents, delta, device=env.device, generator=attack_generator)
                elif episode_wind is not None:
                    force = episode_wind.current()
                else:
                    force, _ = opponents[mode].act(
                        obs.flatten(-2), deterministic=settings["nature_deterministic"], generator=attack_generator,
                    )
                obs, reward, terminated, truncated, info = env.step(team.env_action(u), force, delta=delta)
                done = terminated | truncated
                if episode_wind is not None and done.any():
                    episode_wind.redraw(done.nonzero().flatten())
                gains += reward
                episode_returns.append(info["episode_return"])
                norms = info["disturbance"].norm(dim=-1)
                norm_sum += norms.mean()
                norm_max = torch.maximum(norm_max, norms.max())
            gains /= length
            returns = torch.cat(episode_returns)
            results[mode] = {"gain": gains.mean().item(), "gain_std_across_envs": gains.std(unbiased=False).item(),
                           "frames": env.num_envs * length,
                           "episodes": returns.numel(),
                           "episode_return_mean": returns.mean().item() if returns.numel() else None,
                           "episode_return_std": returns.std(unbiased=False).item() if returns.numel() else None,
                           "disturbance_norm_mean": (norm_sum / length).item(),
                           "disturbance_norm_max": norm_max.item()}
    return {
        "task": "episodic_simple_spread", "seed": seed, "delta": delta, "length": length,
        "num_envs": run["eval_envs"], "frames": sum(result["frames"] for result in results.values()),
        "team_deterministic": settings["team_deterministic"], "nature_deterministic": settings["nature_deterministic"],
        "random_mode": settings["random_mode"], "random_scope": "resample_every_step",
        "constant_scope": "per_agent_held_until_environment_reset",
        "boundary_scope": "per_agent_held_until_environment_reset",
        "attack_rng": "dedicated_generator_independent_of_environment_resets",
        "fixed_direction": settings["fixed_direction"], "fixed_scope": "whole_evaluation_rollout_across_resets",
        "modes": results,
    }
