import pytest
import torch
import vmas

from envs.disturbances import fixed_wind, project_disturbance, sample_uniform_circle, sample_uniform_disk
from envs.vmas_env import VmasEnv


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def make_env(device="cpu", *, max_steps=10):
    return VmasEnv("simple_spread", num_envs=3, n_agents=2, device=device, seed=12, max_steps=max_steps)


def test_projection_is_per_agent_and_preserves_interior():
    raw = torch.tensor([[[3.0, 4.0], [-3.0, 4.0], [0.3, 0.4], [0.0, 0.0]]])
    original = raw.clone()
    expected = torch.tensor([[[0.6, 0.8], [-0.6, 0.8], [0.3, 0.4], [0.0, 0.0]]])
    torch.testing.assert_close(project_disturbance(raw, 1.0), expected)
    assert torch.equal(raw, original)
    assert torch.equal(project_disturbance(raw, 0), torch.zeros_like(raw))


def test_samplers_respect_radius_and_disk_distribution():
    delta = 0.7
    generator = torch.Generator().manual_seed(17)
    disk = sample_uniform_disk(4096, 2, delta, device="cpu", generator=generator)
    circle = sample_uniform_circle(32, 2, delta, device="cpu", generator=generator)
    assert (disk.norm(dim=-1) <= delta + 1e-6).all()
    torch.testing.assert_close(circle.norm(dim=-1), torch.full((32, 2), delta))
    # Area-uniform samples have mean radius 2*delta/3, not delta/2.
    assert disk.norm(dim=-1).mean().item() == pytest.approx(2 * delta / 3, abs=0.015)
    torch.testing.assert_close(
        fixed_wind(3, 2, delta, (3, 4), device="cpu"),
        torch.tensor([0.42, 0.56]).expand(3, 2, 2),
    )


def test_step_requires_explicit_radius():
    env = make_env()
    actions = torch.zeros(3, 2, 2)
    with pytest.raises(ValueError, match="explicitly"):
        env.step(actions, actions)


def test_zero_disturbance_matches_nominal_trajectory(device):
    env = make_env(device)
    nominal = vmas.make_env(
        "simple_spread", num_envs=3, n_agents=2, device=device, seed=12,
        max_steps=10, continuous_actions=True, terminated_truncated=True,
    )
    env.env.seed(42)
    obs = env.reset()
    nominal.seed(42)
    assert torch.equal(obs, torch.stack(nominal.reset(), dim=1))
    generator = torch.Generator(device=device).manual_seed(2)
    for step in range(6):
        actions = torch.rand(3, 2, 2, device=device, generator=generator) * 2 - 1
        if step % 3 == 0:
            result = env.step(actions)
        elif step % 3 == 1:
            result = env.step(actions, torch.zeros_like(actions), delta=0.5)
        else:
            result = env.step(actions, torch.ones_like(actions), delta=0)
        original = nominal.step(list(actions.unbind(dim=1)))
        assert torch.equal(result[0], torch.stack(original[0], dim=1))
        assert torch.equal(result[1], torch.stack(original[1], dim=1).mean(dim=1))
        assert torch.equal(result[2], original[2]) and torch.equal(result[3], original[3])
        assert torch.count_nonzero(result[4]["disturbance"]) == 0


def test_force_affects_physics_after_control_scaling_and_does_not_persist(device):
    env = make_env(device)
    env.reset()
    world = env.env.world
    before = []
    for index, agent in enumerate(world.agents):
        # Start stationary and apart so contacts do not obscure the force check.
        pos = torch.tensor([-0.6 + 1.2 * index, 0.0], device=env.device).expand(env.num_envs, -1)
        agent.set_pos(pos, batch_index=None)
        agent.set_vel(torch.zeros_like(pos), batch_index=None)
        agent.action.u_multiplier_tensor.fill_(2.0 + index)
        before.append(pos.clone())

    actions = torch.full((3, 2, 2), 0.8, device=env.device)
    raw = torch.tensor([3.0, 4.0], device=env.device).expand_as(actions)
    _, _, _, _, info = env.step(actions, raw, delta=0.5)
    applied = torch.tensor([0.3, 0.4], device=env.device).expand_as(actions)
    torch.testing.assert_close(info["disturbance"], applied)
    for index, agent in enumerate(world.agents):
        total = actions[:, index] * (2 + index) + applied[:, index]
        torch.testing.assert_close(agent.state.force, total)
        # Check actual integration, not merely a stored force value.
        torch.testing.assert_close(agent.state.vel, total * world.dt / agent.mass)
        assert not torch.equal(agent.state.pos, before[index])

    _, _, _, _, next_info = env.step(torch.zeros_like(actions))
    assert torch.count_nonzero(next_info["disturbance"]) == 0
    assert all(torch.count_nonzero(agent.state.force) == 0 for agent in world.agents)
    torch.testing.assert_close(info["disturbance"], applied)


def test_partial_reset_preserves_final_observation_and_applied_force():
    env = make_env(max_steps=3)
    env.reset()
    actions = torch.zeros(3, 2, 2)
    env.env.steps[:] = torch.tensor([2, 0, 2])
    obs, _, _, truncated, info = env.step(actions, torch.ones_like(actions), delta=0.5)
    assert truncated.tolist() == [True, False, True]
    assert torch.equal(obs[1], info["final_obs"][1])
    assert not torch.equal(obs[[0, 2]], info["final_obs"][[0, 2]])
    torch.testing.assert_close(info["disturbance"].norm(dim=-1), torch.full((3, 2), 0.5))
    _, _, _, _, next_info = env.step(actions)
    assert torch.count_nonzero(next_info["disturbance"]) == 0
    assert all(torch.count_nonzero(agent.state.force) == 0 for agent in env.env.world.agents)
