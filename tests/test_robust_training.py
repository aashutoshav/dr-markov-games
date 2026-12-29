import json
import math
import random
from copy import deepcopy
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import yaml
from vmas.simulator.environment.environment import Environment

import train_robust as robust_train
from algos.nature import Nature


def config(name="mappo", device="cpu"):
    return robust_train.load_config([
        f"algo={name}", f"device={device}", "run.num_envs=4", "run.rollout_len=4", "run.total_frames=64",
        "run.eval_envs=2", "env.kwargs.n_agents=2", "env.max_steps=3", "algo.hidden=[16]",
        "algo.lr=1e-3", "algo.epochs=2", "algo.minibatch_size=8", "algo.value_norm=true",
        "nature.hidden=[16]", "nature.lr=1e-3", "nature.epochs=2", "nature.minibatch_size=8",
        "robust.eval_len=4", "robust.eval_every=0", "robust.delta_train=0.3",
        "robust.n_team=1", "robust.n_adv=1", "robust.curriculum_fraction=0.3",
    ], extra_configs=("nature", "robust"))


def learners(cfg):
    env = robust_train.make_env(cfg, cfg["run"]["num_envs"], cfg["seed"])
    team = robust_train.LEARNERS[cfg["algo"]["name"]](
        env.obs_dim, env.n_agents, env.act_dim, env.u_range, cfg["algo"], cfg["device"]
    )
    nature = Nature(env.n_agents * env.obs_dim, env.n_agents, env.act_dim, cfg["nature"], cfg["device"])
    return env, team, nature


def assert_same(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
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


def assert_changed(module, before):
    assert any(not torch.equal(value, before[key]) for key, value in module.state_dict().items())


def require_device(device):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable; robust GPU behavior not verified")
        assert torch.cuda.is_available()


def test_config_budget_schedule_and_curriculum():
    cfg = config()
    cfg["run"]["total_frames"] = 70
    budget = robust_train.training_budget(cfg)
    assert budget["actual_train_frames"] == 64 and budget["discarded_frames"] == 6
    cfg["robust"]["n_team"] = 2
    assert [robust_train.phase_at(i, cfg["robust"]) for i in range(6)] == ["team", "team", "nature"] * 2
    assert robust_train.curriculum_delta(0, 100, cfg["robust"]) == 0
    assert robust_train.curriculum_delta(15, 100, cfg["robust"]) == pytest.approx(0.15)
    assert robust_train.curriculum_delta(30, 100, cfg["robust"]) == pytest.approx(0.3)
    cfg["run"]["total_frames"] = 15
    with pytest.raises(ValueError, match="complete rollout"):
        robust_train.training_budget(cfg)
    with pytest.raises(KeyError):
        robust_train.load_config(["nature.lrr=1e-3"], extra_configs=("nature", "robust"))


@pytest.mark.parametrize("name", robust_train.LEARNERS)
def test_advantages_preserve_raw_reward_and_reset_semantics(name):
    cfg = config(name)
    cfg["algo"]["gamma"] = 0.9  # Only used in discounted mode.
    env, team, nature = learners(cfg)
    obs = torch.randn(1, 2, env.n_agents, env.obs_dim)
    u, team_logp = team.act(obs)
    z, nature_logp = nature.act(obs.flatten(-2))
    rollout = {
        "obs": obs, "team_u": u, "team_old_logp": team_logp, "nature_z": z, "nature_old_logp": nature_logp,
        "reward_raw": torch.tensor([[2.0, 3.0]]), "value": torch.tensor([[0.5, 0.7]]),
        "final_value": torch.tensor([[4.0, 5.0]]), "last_value": torch.tensor([20.0, 30.0]),
        "terminated": torch.tensor([[False, True]]), "truncated": torch.tensor([[True, True]]),
        "disturbance": torch.zeros_like(z), "delta": 0.3,
    }
    original = deepcopy(rollout)
    actor_batch, value_batch, nature_batch = robust_train.prepare_batches(team, rollout)
    if name == "mappo":
        # Only time-limit truncation bootstraps from final V, not reset V=20/30.
        expected_adv = torch.tensor([5.1, 2.3])
        expected_returns = torch.tensor([5.6, 3.0])
    else:
        # rho=.1*mean(2,3)=.25; both resets are ordinary transitions to V=20/30.
        expected_adv = torch.tensor([21.25, 32.05])
        expected_returns = torch.tensor([21.75, 32.75])
        assert team.average_reward.item() == pytest.approx(0.25)
    torch.testing.assert_close(actor_batch["adv"], expected_adv)
    torch.testing.assert_close(nature_batch["adv"], -expected_adv)
    torch.testing.assert_close(value_batch["returns"], expected_returns)
    assert not nature_batch["adv"].requires_grad
    assert_same(rollout, original)


@pytest.mark.parametrize("name", robust_train.LEARNERS)
def test_fresh_phases_update_only_active_player_and_shared_critic(name, monkeypatch):
    torch.manual_seed(5)
    cfg = config(name)
    env, team, nature = learners(cfg)
    norm_update = Mock(wraps=team.value_norm.update)
    monkeypatch.setattr(team.value_norm, "update", norm_update)
    if name == "avg_reward_mappo":
        average_update = Mock(wraps=team.update_average_statistics)
        monkeypatch.setattr(team, "update_average_statistics", average_update)
    obs = env.reset()
    first, obs, _ = robust_train.collect(env, team, nature, obs, 4, 0)
    before_team, before_nature = deepcopy(team.state_dict()), deepcopy(nature.state_dict())
    critic_optimizer = team.critic_optimizer
    stats = robust_train.update_phase(team, nature, first, "team")
    assert_changed(team.actor, before_team["actor"])
    assert_changed(team.critic, before_team["critic"])
    assert_same(nature.state_dict(), before_nature)
    second, next_obs, _ = robust_train.collect(env, team, nature, obs, 4, 0.3)
    assert_same(second["obs"][0], obs)
    assert_same(second["next_obs"][-1], next_obs)
    assert second["team_old_logp"].shape == (4, 4, env.n_agents)
    assert second["nature_old_logp"].shape == (4, 4)
    assert (second["disturbance"].norm(dim=-1) <= 0.3 + 1e-6).all()
    before_team, before_nature = deepcopy(team.state_dict()), deepcopy(nature.state_dict())
    real_nature_update = nature.update

    def inspect_before_critic_update(batch):
        assert_same(team.critic.state_dict(), before_team["critic"])
        assert not batch["adv"].requires_grad
        return real_nature_update(batch)

    monkeypatch.setattr(nature, "update", inspect_before_critic_update)
    stats.update(robust_train.update_phase(team, nature, second, "nature"))
    assert_same(team.actor.state_dict(), before_team["actor"])
    assert_same(team.actor_optimizer.state_dict(), before_team["actor_optimizer"])
    assert_changed(team.critic, before_team["critic"])
    assert_changed(nature.actor, before_nature["actor"])
    assert team.critic_optimizer is critic_optimizer
    assert norm_update.call_count == 2
    if name == "avg_reward_mappo":
        assert average_update.call_count == 2
    assert all(math.isfinite(value) for value in stats.values())
    assert robust_train.disturbance_metrics(nature, first)["disturbance/boundary_fraction"] == 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_evaluation_preserves_training_env_learners_and_rng(device):
    require_device(device)
    cfg = config(device=device)
    env, team, nature = learners(cfg)
    obs = env.reset()
    robust_train.collect(env, team, nature, obs, 1, 0.3)
    team_before, nature_before = deepcopy(team.state_dict()), deepcopy(nature.state_dict())
    world_before = [(agent.state.pos.clone(), agent.state.vel.clone()) for agent in env.env.world.agents]
    steps_before, returns_before = env.env.steps.clone(), env._episode_return.clone()
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    vmas_rng = deepcopy(Environment.vmas_random_state)
    numpy_rng, python_rng = np.random.get_state(), random.getstate()
    evaluation = robust_train.evaluate(team, nature, cfg)
    assert evaluation["frames"] == 4 * 2 * 4
    assert set(evaluation["modes"]) == {"zero", "fixed", "random", "nature"}
    assert all(math.isfinite(result["gain"]) for result in evaluation["modes"].values())
    assert evaluation["nature_deterministic"] is False
    assert_same(team.state_dict(), team_before)
    assert_same(nature.state_dict(), nature_before)
    assert_same([(a.state.pos, a.state.vel) for a in env.env.world.agents], world_before)
    assert_same(env.env.steps, steps_before)
    assert_same(env._episode_return, returns_before)
    assert_same(torch.get_rng_state(), cpu_rng)
    assert_same(torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [], cuda_rng)
    assert_same(Environment.vmas_random_state, vmas_rng)
    assert_same(np.random.get_state(), numpy_rng)
    assert_same(random.getstate(), python_rng)


@pytest.mark.parametrize("name", robust_train.LEARNERS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_robust_entrypoint_budget_logs_and_checkpoint(name, device, tmp_path):
    require_device(device)
    delta = 0 if name == "avg_reward_mappo" and device == "cpu" else 0.3
    eval_every = 2 if name == "mappo" and device == "cpu" else 0
    expected_eval_frames = 112 if eval_every else 56
    args = [
        f"algo={name}", f"device={device}", f"run.log_dir={tmp_path}", f"run.name=robust_{name}_{device}",
        "run.total_frames=85", "run.num_envs=4", "run.rollout_len=5", "run.eval_envs=2", "env.max_steps=5",
        "env.kwargs.n_agents=2", "algo.hidden=[16]", "algo.epochs=2", "algo.minibatch_size=8",
        "nature.hidden=[16]", "nature.epochs=2", "nature.minibatch_size=8", "robust.eval_len=7",
        f"robust.eval_every={eval_every}", f"robust.delta_train={delta}",
        "robust.n_team=1", "robust.n_adv=1", "robust.curriculum_fraction=0.3",
    ]
    if name == "mappo" and device == "cpu":
        # Exercise team initialization from the phase-2 nominal checkpoint format.
        _, initial, _ = learners(config())
        path = tmp_path / "nominal.pt"
        torch.save(initial.state_dict(), path)
        args.append(f"robust.team_init_checkpoint={path}")
    run_dir = robust_train.main(args)
    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert [row["phase"] for row in metrics] == ["team", "nature", "team", "nature"]
    assert metrics[-1]["frames"] == metrics[-1]["budget/total_frames"] == 80
    assert metrics[-1]["budget/team_frames"] == metrics[-1]["budget/nature_frames"] == 40
    assert metrics[-1]["budget/eval_frames"] == expected_eval_frames
    assert metrics[-1]["budget/planned_eval_frames"] == expected_eval_frames
    assert sum("eval/zero/gain" in row for row in metrics) == (2 if eval_every else 1)
    assert metrics[-1]["budget/discarded_frames"] == 5
    assert metrics[-1]["budget/train_agent_actions"] == 160
    assert all(math.isfinite(value) for row in metrics for value in row.values() if not isinstance(value, str))
    assert all(row["nature/rollout_penalty"] == row["nature/rollout_mean_penalty"] for row in metrics)
    assert metrics[0]["delta"] == 0 and metrics[-1]["delta"] == pytest.approx(delta)
    if delta == 0:
        assert all(row["disturbance/boundary_fraction"] == 0 for row in metrics)
    evaluation = json.loads((run_dir / "eval.json").read_text())
    assert evaluation["frames"] == 56
    assert evaluation["counters"]["eval_frames"] == expected_eval_frames
    assert evaluation["task"] == "episodic_simple_spread"
    team, nature, checkpoint = robust_train.load_checkpoint(run_dir / "checkpoints" / "final.pt", device)
    assert team.learner_type == name
    assert next(team.actor.parameters()).device.type == next(nature.actor.parameters()).device.type == device
    assert checkpoint["frames"] == 80 and checkpoint["counters"]["nature_updates"] == 2
    assert_same(team.state_dict(), checkpoint["team"])
    assert_same(nature.state_dict(), checkpoint["nature"])
    resolved = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert resolved == checkpoint["config"]
    assert resolved["budget"]["requested_frames"] == 85
    if device == "cuda" and name == "avg_reward_mappo":
        cpu_team, cpu_nature, saved = robust_train.load_checkpoint(run_dir / "checkpoints" / "final.pt", "cpu")
        cpu_eval = robust_train.evaluate(cpu_team, cpu_nature, saved["config"])
        assert cpu_team.u_range.device.type == "cpu" and cpu_eval["frames"] == 56


@pytest.mark.parametrize("name", robust_train.LEARNERS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("override_team", [False, True])
def test_continue_both_players_preserves_adam_and_applies_explicit_overrides(name, device, override_team, tmp_path, monkeypatch):
    require_device(device)
    cfg = config(name, device)
    env, team, nature = learners(cfg)
    obs = env.reset()
    for phase in ("team", "nature"):
        rollout, obs, _ = robust_train.collect(env, team, nature, obs, 4, 0.5)
        robust_train.update_phase(team, nature, rollout, phase)
    path = tmp_path / "source.pt"
    torch.save({"team": team.state_dict(), "nature": nature.state_dict(), "config": cfg, "frames": 32}, path)
    original_disk = torch.load(path, map_location="cpu", weights_only=True)
    expected_team, expected_nature, _ = robust_train.load_checkpoint(path, device)
    expected_team_state = deepcopy(expected_team.state_dict())
    if override_team:
        expected_team_state["config"].update(lr=7e-5, adam_eps=1e-7, epochs=3)
        for key in ("actor_optimizer", "critic_optimizer"):
            for group in expected_team_state[key]["param_groups"]:
                group.update(lr=7e-5, eps=1e-7)
    expected_nature_state = deepcopy(expected_nature.state_dict())
    expected_nature_state["config"].update(lr=5e-5, epochs=3)
    for group in expected_nature_state["optimizer"]["param_groups"]:
        group["lr"] = 5e-5
    real_collect = robust_train.collect
    calls = []

    def inspect_initialization(env, team, nature, *args, **kwargs):
        if not calls:
            assert_same(team.state_dict(), expected_team_state)
            assert_same(nature.state_dict(), expected_nature_state)
        calls.append(True)
        return real_collect(env, team, nature, *args, **kwargs)

    monkeypatch.setattr(robust_train, "collect", inspect_initialization)
    # No hidden/minibatch overrides: saved settings must win over YAML defaults.
    args = [
        f"algo={name}", f"device={device}", f"run.log_dir={tmp_path}", "run.name=continued",
        "run.total_frames=32", "run.num_envs=4", "run.rollout_len=4", "run.eval_envs=2",
        f"robust.team_init_checkpoint={path}",
        f"robust.nature_init_checkpoint={path}", "nature.lr=5e-5", "nature.epochs=3",
        "robust.n_team=1", "robust.n_adv=1", "robust.delta_train=0.5",
        "robust.curriculum_fraction=0", "robust.eval_every=0", "robust.eval_len=4",
    ]
    if override_team:
        args += ["algo.lr=7e-5", "algo.adam_eps=1e-7", "algo.epochs=3"]
    run_dir = robust_train.main(args)
    restored_team, restored_nature, saved = robust_train.load_checkpoint(run_dir / "checkpoints/final.pt", device)
    assert len(calls) == 2
    assert saved["counters"]["team_frames"] == saved["counters"]["nature_frames"] == 16
    assert saved["frames"] == 32 and saved["delta"] == 0.5
    assert saved["config"]["nature"] == restored_nature.cfg
    assert saved["config"]["algo"] == restored_team.cfg
    assert saved["config"]["env"] == cfg["env"]
    for optimizer in (restored_team.actor_optimizer, restored_team.critic_optimizer):
        assert optimizer.param_groups[0]["lr"] == restored_team.cfg["lr"] == (7e-5 if override_team else 1e-3)
        assert optimizer.param_groups[0]["eps"] == restored_team.cfg["adam_eps"] == (1e-7 if override_team else cfg["algo"]["adam_eps"])
    assert restored_nature.cfg["epochs"] == 3 and restored_nature.cfg["hidden"] == [16]
    assert "penalty_type" not in restored_nature.cfg
    assert restored_nature.optimizer.param_groups[0]["lr"] == restored_nature.cfg["lr"] == 5e-5
    old_step = next(iter(expected_nature_state["optimizer"]["state"].values()))["step"].item()
    new_step = next(iter(restored_nature.optimizer.state_dict()["state"].values()))["step"].item()
    assert new_step == old_step + 6  # 3 epochs x ceil(16/8), rather than restarting Adam
    assert_changed(restored_team.actor, expected_team_state["actor"])
    assert_changed(restored_nature.actor, expected_nature_state["actor"])
    assert_same(torch.load(path, map_location="cpu", weights_only=True), original_disk)


@pytest.mark.parametrize("group", ["algo", "nature"])
def test_checkpoint_initialization_rejects_architecture_overrides(group, tmp_path):
    cfg = config()
    _, team, nature = learners(cfg)
    path = tmp_path / "source.pt"
    torch.save({"team": team.state_dict(), "nature": nature.state_dict()}, path)
    args = [
        "device=cpu", "run.total_frames=16", "run.num_envs=4", "run.rollout_len=4",
        "env.kwargs.n_agents=2", f"robust.team_init_checkpoint={path}",
        f"robust.nature_init_checkpoint={path}", f"{group}.hidden=[32]",
        f"run.log_dir={tmp_path}", "run.name=invalid",
    ]
    with pytest.raises(ValueError, match="architecture"):
        robust_train.main(args)
    assert not (tmp_path / "invalid").exists()
