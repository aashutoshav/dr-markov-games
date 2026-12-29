import math
from copy import deepcopy

import pytest
import torch
import yaml

from algos.avg_reward_mappo import AVG_MAPPO
from algos.nature import Nature, mean_penalty
from envs.disturbances import project_disturbance
from envs.vmas_env import VmasEnv
from utils.config import CONFIG_DIR, load_config


def nature_config():
    cfg = yaml.safe_load((CONFIG_DIR / "nature.yaml").read_text())
    return {**cfg, "hidden": [16], "lr": 1e-3, "epochs": 2, "minibatch_size": 5}


def assert_same(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_same(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for value, reference in zip(actual, expected):
            assert_same(value, reference)
    else:
        assert actual == expected


def test_joint_logp_uses_latents_and_sums_all_agent_action_dimensions():
    torch.manual_seed(3)
    nature = Nature(15, 3, 2, nature_config(), "cpu")
    state = torch.randn(12, 15)
    z, logp = nature.act(state)
    assert z.shape == (12, 3, 2) and logp.shape == (12,)
    dist = nature.actor(state)
    # Independently combine each agent's two-dimensional density.
    expected = sum(dist.log_prob(z)[:, i].sum(-1) for i in range(3))
    torch.testing.assert_close(logp, expected)
    for delta in (0.0, 0.1):
        executed = project_disturbance(z, delta)
        assert not torch.equal(executed, z)
        assert not torch.allclose(dist.log_prob(executed).sum((-1, -2)), logp)
    deterministic, deterministic_logp = nature.act(state, deterministic=True)
    torch.testing.assert_close(deterministic, dist.loc)
    torch.testing.assert_close(deterministic_logp, dist.log_prob(dist.loc).sum((-1, -2)))
    saved_logp = logp.clone()
    nature.update({"state": state, "z": z, "logp": logp, "adv": torch.linspace(-1, 1, 12), "delta": 0.1})
    # Old latent samples remain usable under the new Gaussian after PPO updates.
    assert torch.isfinite(nature.actor(state).log_prob(z).sum((-1, -2))).all()
    assert torch.equal(logp, saved_logp)


def test_mean_penalty_only_pushes_means_outside_the_radius():
    mu = torch.tensor([[[0.0, 0.0], [0.3, 0.4], [1.2, 1.6]]], requires_grad=True)
    penalty = mean_penalty(mu, 0.5)
    assert penalty.item() == pytest.approx(0.75)  # (0 + 0 + (2-0.5)^2) / 3
    penalty.backward()
    assert torch.count_nonzero(mu.grad[:, :2]) == 0
    assert (mu.grad[:, 2] * mu.detach()[:, 2]).sum() > 0
    assert torch.isfinite(mu.grad).all()
    assert mean_penalty(torch.zeros(2, 3, 2), 0.0).item() == 0
    assert mean_penalty(mu.detach(), 0.0).item() == pytest.approx(4.25 / 3)


def test_large_std_is_not_penalized_when_means_are_inside_the_force_limit():
    torch.manual_seed(27)
    nature = Nature(10, 2, 2, nature_config(), "cpu")
    with torch.no_grad():
        nature.actor.net[-1].bias[4:].fill_(10.0)
    state = torch.zeros(8, 10)
    dist = nature.actor(state)
    assert (dist.loc.norm(dim=-1) < 0.5).all()
    assert (dist.scale > 10).all()
    z, logp = nature.act(state)
    before = deepcopy(nature.actor.state_dict())
    metrics = nature.update({"state": state, "z": z, "logp": logp, "adv": torch.zeros(8), "delta": 0.5})
    assert metrics["loss/penalty"] == metrics["loss/mean_penalty"] == 0
    assert_same(nature.actor.state_dict(), before)
    assert (project_disturbance(z, 0.5).norm(dim=-1) <= 0.5 + 1e-6).all()


def test_obsolete_penalty_setting_is_discarded_from_checkpoints():
    nature = Nature(10, 2, 2, nature_config(), "cpu")
    state = torch.randn(8, 10)
    z, logp = nature.act(state)
    nature.update({"state": state, "z": z, "logp": logp, "adv": torch.randn(8), "delta": 0.3})
    checkpoint = deepcopy(nature.state_dict())
    checkpoint["config"]["penalty_type"] = "three_sigma"
    restored = Nature(**checkpoint["dimensions"], cfg=checkpoint["config"], device="cpu")
    assert "penalty_type" not in restored.cfg
    restored.load_state_dict(checkpoint)
    assert_same(restored.state_dict(), nature.state_dict())
    assert_same(restored.act(state, deterministic=True), nature.act(state, deterministic=True))
    assert checkpoint["config"]["penalty_type"] == "three_sigma"


def test_penalty_type_is_no_longer_a_cli_option():
    with pytest.raises(KeyError, match="unknown config key"):
        load_config(["nature.penalty_type=mean"], extra_configs=("nature", "robust"))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_nature_updates_leave_team_unchanged_and_execute_bounded_forces(device):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable; Nature GPU behavior not verified")
        assert torch.cuda.is_available()
    torch.manual_seed(17)
    env = VmasEnv("simple_spread", num_envs=8, n_agents=2, max_steps=5, device=device, seed=2)
    cfg = load_config(["algo=avg_reward_mappo", "algo.hidden=[16]", "algo.value_norm=true"])["algo"]
    team = AVG_MAPPO(env.obs_dim, env.n_agents, env.act_dim, env.u_range, cfg, device)
    team.value_norm.update(torch.tensor([1.0, 3.0], device=device))
    team.update_average_statistics(torch.tensor([2.0], device=device), torch.tensor([3.0], device=device))
    nature = Nature(env.n_agents * env.obs_dim, env.n_agents, env.act_dim, nature_config(), device)
    team_before = deepcopy(team.state_dict())
    obs = env.reset()
    for delta in (0.0, 0.3):
        state = obs.flatten(-2)
        z, logp = nature.act(state)
        u, _ = team.act(obs)
        next_obs, _, _, _, info = env.step(team.env_action(u), z, delta=delta)
        actual_norm = info["disturbance"].norm(dim=-1)
        assert actual_norm.device.type == device
        assert (actual_norm <= delta + 1e-6).all()
        if delta == 0:
            assert torch.count_nonzero(actual_norm) == 0
        else:
            assert torch.count_nonzero(actual_norm) > 0
        assert not torch.equal(z, info["disturbance"])
        # A graph connected to the team's critic must be detached by Nature.
        team_adv = team.value(obs) + torch.linspace(-1, 1, env.num_envs, device=device)
        before = deepcopy(nature.actor.state_dict())
        metrics = nature.update({
            "state": state, "z": z, "logp": logp, "adv": -team_adv, "delta": delta,
            "disturbance": info["disturbance"],
        })
        assert any(not torch.equal(value, before[key]) for key, value in nature.actor.state_dict().items())
        assert all(math.isfinite(value) for value in metrics.values())
        assert metrics["policy/std"] > 0
        assert metrics["loss/penalty"] >= 0 and metrics["policy/penalty_radius"] > 0
        assert metrics["loss/penalty"] == pytest.approx(metrics["loss/mean_penalty"])
        assert metrics["disturbance/norm_max"] <= delta + 1e-6
        assert metrics["disturbance/norm_mean"] == pytest.approx(actual_norm.mean().item())
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in nature.actor.parameters())
        assert all(p.grad is None for module in (team.actor, team.critic) for p in module.parameters())
        assert_same(team.state_dict(), team_before)
        obs = next_obs


def test_negative_team_advantage_improves_attackers_preferred_latents():
    cfg = {**nature_config(), "epochs": 1, "minibatch_size": 16, "mean_penalty_coef": 0.0}
    nature = Nature(10, 2, 2, cfg, "cpu")
    state = torch.zeros(16, 10)
    z = torch.zeros(16, 2, 2)
    z[:8, 0, 0], z[8:, 0, 0] = 1.0, -1.0
    team_adv = -z[:, 0, 0]  # Positive first force coordinate hurts the team.
    old_logp = nature.actor(state).log_prob(z).sum((-1, -2)).detach()
    before, _ = nature.act(state, deterministic=True)
    nature.update({"state": state, "z": z, "logp": old_logp, "adv": -team_adv, "delta": 10.0})
    after, _ = nature.act(state, deterministic=True)
    assert (after[:, 0, 0] > before[:, 0, 0]).all()


def test_nature_checkpoint_round_trip(tmp_path):
    nature = Nature(10, 2, 2, nature_config(), "cpu")
    state = torch.randn(8, 10)
    z, logp = nature.act(state)
    nature.update({"state": state, "z": z, "logp": logp, "adv": torch.randn(8), "delta": 0.3})
    path = tmp_path / "nature.pt"
    torch.save(nature.state_dict(), path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    restored = Nature(**checkpoint["dimensions"], cfg=checkpoint["config"], device="cpu")
    restored.load_state_dict(checkpoint)
    assert_same(restored.state_dict(), checkpoint)
    assert_same(restored.act(state, deterministic=True), nature.act(state, deterministic=True))
