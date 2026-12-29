"""Ordinary wind lifecycle, physical execution, and real MAPPO training."""

import json
import math
from copy import deepcopy

import pytest
import torch
import yaml

import avg_reward_train
import train
from envs.disturbances import Wind, project_disturbance
from envs.vmas_env import VmasEnv


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def make_env(device, mode, delta=0.3):
    return VmasEnv("simple_spread", 3, device, seed=12, max_steps=3,
                   n_agents=2, wind=mode, delta=delta)


@pytest.mark.parametrize("mode", ["constant", "boundary", "noise"])
def test_wind_lifetime_partial_reset_and_force_snapshot(device, mode):
    env = make_env(device, mode)
    env.reset()
    zeros = torch.zeros(3, 2, 2, device=device)
    first = env.step(zeros)[4]["disturbance"]
    assert first.norm(dim=-1).max() <= 0.3 + 1e-6
    assert not torch.equal(first[:, 0], first[:, 1])
    env.env.steps[:] = torch.tensor([2, 0, 2], device=device)
    obs, _, _, truncated, info = env.step(zeros)
    assert truncated.tolist() == [True, False, True]
    second = info["disturbance"].clone()
    if mode == "noise":
        assert not torch.equal(first, second)
    else:
        torch.testing.assert_close(second, first, rtol=0, atol=0)
    assert torch.equal(obs[1], info["final_obs"][1])
    assert not torch.equal(obs[[0, 2]], info["final_obs"][[0, 2]])
    third = env.step(zeros)[4]["disturbance"]
    if mode != "noise":
        torch.testing.assert_close(third[1], second[1], rtol=0, atol=0)
    assert not torch.equal(third[[0, 2]], second[[0, 2]])
    torch.testing.assert_close(info["disturbance"], second, rtol=0, atol=0)
    if mode == "boundary":
        torch.testing.assert_close(third.norm(dim=-1), torch.full((3, 2), 0.3, device=device))
    env.reset()
    fourth = env.step(zeros)[4]["disturbance"]
    assert not torch.equal(fourth, third)


@pytest.mark.parametrize("mode", ["constant", "boundary", "noise"])
def test_full_auto_reset_replaces_all_winds(device, mode):
    env = make_env(device, mode)
    env.reset()
    zeros = torch.zeros(3, 2, 2, device=device)
    first = env.step(zeros)[4]["disturbance"].clone()
    env.env.steps.fill_(2)
    _, _, _, truncated, info = env.step(zeros)
    assert truncated.all()
    if mode != "noise":
        torch.testing.assert_close(info["disturbance"], first, rtol=0, atol=0)
    after = env.step(zeros)[4]["disturbance"]
    assert not torch.equal(after, first)


@pytest.mark.parametrize("mode", ["constant", "boundary", "noise"])
def test_explicit_force_and_zero_override_default_wind(device, mode):
    env = make_env(device, mode, delta=0.9)
    env.reset()
    actions = torch.zeros(3, 2, 2, device=device)
    rng = env.wind.generator.get_state().clone()
    raw = torch.tensor([3.0, 4.0], device=device).expand_as(actions)
    expected = project_disturbance(raw, 0.2)
    info = env.step(actions, raw, delta=0.2)[4]
    torch.testing.assert_close(info["disturbance"], expected)
    for index, agent in enumerate(env.env.agents):
        torch.testing.assert_close(agent.state.force, expected[:, index])
    assert torch.equal(env.wind.generator.get_state(), rng)
    zero_info = env.step(actions, delta=0.9)[4]
    assert zero_info["disturbance"].count_nonzero() == 0
    assert torch.equal(env.wind.generator.get_state(), rng)
    with pytest.raises(ValueError, match="explicitly"):
        env.step(actions, raw)


def test_ordinary_wind_enters_physics_after_action_scaling(device):
    env = make_env(device, "constant")
    env.reset()
    actions = torch.full((3, 2, 2), 0.8, device=device)
    for index, agent in enumerate(env.env.agents):
        agent.action.u_multiplier_tensor.fill_(2 + index)
        pos = torch.tensor([-0.6 + 1.2 * index, 0.0], device=device).expand(3, -1)
        agent.set_pos(pos, batch_index=None)
        agent.set_vel(torch.zeros_like(pos), batch_index=None)
    force = env.step(actions)[4]["disturbance"]
    for index, agent in enumerate(env.env.agents):
        total = actions[:, index] * (2 + index) + force[:, index]
        torch.testing.assert_close(agent.state.force, total)
        torch.testing.assert_close(agent.state.vel, total * env.env.world.dt / agent.mass)


def test_zero_radius_and_none_match_nominal_trajectories(device):
    def rollout(mode, delta):
        env = make_env(device, mode, delta)
        env.env.seed(42)
        observations, rewards = [env.reset()], []
        generator = torch.Generator(device=env.device).manual_seed(13)
        for _ in range(8):
            actions = torch.rand(3, 2, 2, device=device, generator=generator) * 2 - 1
            obs, reward, _, _, info = env.step(actions)
            assert info["disturbance"].count_nonzero() == 0
            observations.append(obs)
            rewards.append(reward)
        return torch.stack(observations), torch.stack(rewards)

    reference = rollout("none", 0)
    for mode, delta in [("none", 0.3), ("constant", 0), ("boundary", 0), ("noise", 0)]:
        actual = rollout(mode, delta)
        assert all(torch.equal(value, expected) for value, expected in zip(actual, reference))


def test_wind_rng_is_reproducible_and_independent(device):
    wind = Wind("noise", 0.3, 3, 2, device=device, seed=7)
    reference = Wind("noise", 0.3, 3, 2, device=device, seed=7)
    cpu_rng = torch.random.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state(device).clone() if device == "cuda" else None
    first = wind.current()
    assert torch.equal(first, reference.current())
    wind.redraw()  # Noise is drawn by current(), not by episode resets.
    second = wind.current()
    assert torch.equal(second, reference.current())
    assert not torch.equal(first, second)
    assert torch.equal(cpu_rng, torch.random.get_rng_state())
    if cuda_rng is not None:
        assert torch.equal(cuda_rng, torch.cuda.get_rng_state(device))


@pytest.mark.parametrize("mode,delta", [("gust", 0.3), ("constant", -1), ("noise", float("nan"))])
def test_invalid_wind_settings_fail(mode, delta):
    with pytest.raises(ValueError):
        Wind(mode, delta, 3, 2, device="cpu")


@pytest.mark.parametrize("name,entrypoint", [("mappo", train), ("avg_reward_mappo", avg_reward_train)])
@pytest.mark.parametrize("mode", ["constant", "boundary", "noise"])
def test_original_entrypoints_train_with_wind(name, entrypoint, mode, device, tmp_path, monkeypatch):
    applied, actors_before, agents = [], [], []
    real_env, real_learner = VmasEnv, entrypoint.MAPPO if name == "mappo" else entrypoint.AVG_MAPPO

    def track_env(*args, **kwargs):
        env = real_env(*args, **kwargs)
        original_step = env.step

        def step(*step_args, **step_kwargs):
            result = original_step(*step_args, **step_kwargs)
            applied.append((env.num_envs, result[4]["disturbance"].clone()))
            return result

        env.step = step
        return env

    def track_learner(*args, **kwargs):
        agent = real_learner(*args, **kwargs)
        actors_before.append(deepcopy(agent.actor.state_dict()))
        agents.append(agent)
        return agent

    monkeypatch.setattr(entrypoint, "VmasEnv", track_env)
    monkeypatch.setattr(entrypoint, "MAPPO" if name == "mappo" else "AVG_MAPPO", track_learner)
    run_dir = entrypoint.main([
        f"algo={name}", f"device={device}", f"run.log_dir={tmp_path}", f"run.name={name}_{mode}",
        "run.total_frames=24", "run.num_envs=4", "run.rollout_len=3", "run.eval_envs=2", "env.max_steps=3",
        "algo.hidden=[16]", "algo.epochs=1", "algo.minibatch_size=6",
        f"env.wind={mode}", "env.delta=0.3",
    ])
    for num_envs in (4, 2):  # Both training and the entrypoint's evaluation use wind.
        forces = torch.stack([force for count, force in applied if count == num_envs])
        norms = forces.norm(dim=-1)
        assert norms.min() > 0 and norms.max() <= 0.3 + 1e-6
        if mode == "boundary":
            torch.testing.assert_close(norms, torch.full_like(norms, 0.3))
    assert any(not torch.equal(value, actors_before[0][key])
               for key, value in agents[0].actor.state_dict().items())
    assert agents[0].actor_optimizer.state and agents[0].critic_optimizer.state
    checkpoint = torch.load(run_dir / "checkpoints/final.pt", map_location="cpu", weights_only=True)
    assert checkpoint["frames"] == 24 and checkpoint["learner_type"] == name
    settings = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert settings["env"]["wind"] == mode and settings["env"]["delta"] == 0.3
    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert all(math.isfinite(value) for row in metrics for value in row.values())
