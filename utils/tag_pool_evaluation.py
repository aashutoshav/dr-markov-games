"""Memory-bounded, paired Tag evaluations with sampled and learned wind."""
import numpy as np
import torch

from envs.disturbances import sample_uniform_circle, sample_uniform_disk
from train_tag_robust import joint_state
from utils.robust_training import isolated_evaluation_rng
from utils.tag import make_env

BASE_WINDS = ("zero", "constant", "boundary", "noise")


@torch.no_grad()
def canonical_layouts(env_cfg, episodes, seed, device):
    """Generate layouts independently of evaluation chunk size or policy count."""
    with isolated_evaluation_rng():
        torch.manual_seed(seed)
        env = make_env(env_cfg, episodes, device, seed, wind="none")
        env.reset()
        return {entity.name: entity.state.pos.clone() for entity in env.env.world.entities}


@torch.no_grad()
def evaluate_chunk(env_cfg, teams, attackers, focal, predators, *, episodes, seed,
                   layouts, device, delta=0.3):
    """One prey x a few predators x all wind conditions; no optimizer updates.

    Random streams are specific to each predator/condition, and independent of
    the focal prey. Chunking only changes batching, not the noise for a cell.
    """
    winds = [*BASE_WINDS, *[f"nature:{name}" for name in attackers]]
    p_count, w_count = len(predators), len(winds)
    total = p_count * w_count * episodes
    with isolated_evaluation_rng():
        env = make_env(env_cfg, total, device, seed, wind="none", delta=delta)
        env.reset()
        for entity in env.env.world.entities:
            entity.set_pos(layouts[entity.name].repeat(p_count * w_count, 1), batch_index=None)
        obs = env._split(env.env.get_from_scenario(True, False, False, False)[0])
        indices = torch.arange(total, device=device).reshape(p_count, w_count, episodes)
        predator_numbers = {name: i for i, name in enumerate(teams)}
        generators = {}
        for i, predator in enumerate(predators):
            for j, wind in enumerate(winds):
                # Stable across chunk sizes and focal prey; no Python hash().
                stream = seed * 1_000_003 + predator_numbers[predator] * 1009 + j * 17
                generators[i, j] = torch.Generator(device=device).manual_seed(stream)
        held = {}
        for i in range(p_count):
            for j, mode in enumerate(BASE_WINDS):
                if mode in ("constant", "boundary"):
                    sampler = sample_uniform_circle if mode == "boundary" else sample_uniform_disk
                    held[i, j] = sampler(episodes, env.n_agents, delta, device=device, generator=generators[i, j])
        catches = torch.zeros(total, device=device)
        for _ in range(env_cfg["max_steps"]):
            prey_learner = teams[focal]["good"]
            prey_actions = prey_learner.env_action(prey_learner.act(obs["good"], deterministic=True)[0])
            predator_actions = torch.empty(total, env.n["adversary"], env.act_dim, device=device)
            for i, name in enumerate(predators):
                start, end = i * w_count * episodes, (i + 1) * w_count * episodes
                learner = teams[name]["adversary"]
                predator_actions[start:end] = learner.env_action(learner.act(obs["adversary"][start:end], deterministic=True)[0])
            z = torch.zeros(total, env.n_agents, env.act_dim, device=device)
            for i in range(p_count):
                for j, mode in enumerate(BASE_WINDS):
                    if mode in ("constant", "boundary"):
                        z[indices[i, j]] = held[i, j]
                    elif mode == "noise":
                        z[indices[i, j]] = sample_uniform_disk(episodes, env.n_agents, delta, device=device,
                                                              generator=generators[i, j])
            state = joint_state(obs)
            for j, (name, nature) in enumerate(attackers.items(), start=len(BASE_WINDS)):
                idx = indices[:, j].flatten()
                distribution = nature.actor(state[idx])
                noise = torch.cat([torch.randn(episodes, env.n_agents, env.act_dim, device=device,
                                               generator=generators[i, j]) for i in range(p_count)])
                z[idx] = distribution.loc + distribution.scale * noise
            obs, _, _, _, info = env.step({"good": prey_actions, "adversary": predator_actions}, z, delta=delta)
            catches += info["catches"]
        values = catches.reshape(p_count, w_count, episodes).cpu().numpy()
        if not np.isfinite(values).all() or not ((values >= 0) & (values <= 400)).all():
            raise FloatingPointError("invalid episode catch count")
        records = []
        for i, predator in enumerate(predators):
            for j, wind in enumerate(winds):
                v = values[i, j]
                records.append({"prey": focal, "predator": predator, "wind": wind,
                                "eval_seed": seed, "episodes": episodes,
                                "catches": float(v.mean()), "episode_std": float(v.std()),
                                "episode_p95": float(np.quantile(v, .95)), "episode_max": float(v.max())})
        return records, values.astype(np.uint16)
