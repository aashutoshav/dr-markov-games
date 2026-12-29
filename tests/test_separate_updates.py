import json
import math
from copy import deepcopy

import pytest
import torch

import avg_reward_train
import train
from algos.avg_reward_mappo import AVG_MAPPO
from algos.mappo import MAPPO
from utils.config import load_config


LEARNERS = {"mappo": MAPPO, "avg_reward_mappo": AVG_MAPPO}


def make_agent(name, device="cpu", *, value_norm=None):
    cfg = load_config([f"algo={name}", "algo.hidden=[16]", "algo.epochs=2", "algo.minibatch_size=5", "algo.lr=1e-3"])["algo"]
    if value_norm is not None:
        cfg["value_norm"] = value_norm
    return LEARNERS[name](5, 2, 2, torch.tensor([1.0, 0.8], device=device), cfg, device)


def make_batch(agent):
    obs = torch.randn(3, 4, 2, 5, device=agent.u_range.device)
    u, logp = agent.act(obs)
    return {
        "obs": obs,
        "u": u,
        "logp": logp,
        "adv": torch.linspace(-2, 3, 12, device=obs.device).reshape(3, 4),
        "returns": torch.randn(3, 4, device=obs.device) * 3 + 2,
    }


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


def assert_changed(module, before):
    assert any(not torch.equal(value, before[key]) for key, value in module.state_dict().items())
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in module.parameters())


@pytest.mark.parametrize("name", LEARNERS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_independent_updates_freeze_other_parameters_and_state(name, device):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable; GPU update isolation not verified")
        assert torch.cuda.is_available()
    torch.manual_seed(7)
    agent = make_agent(name, device)
    if isinstance(agent, AVG_MAPPO):
        agent.update_average_statistics(torch.tensor([2.0], device=device), torch.tensor([3.0], device=device))
    # Populate both Adam states so freezing checks cover existing momentum too.
    agent.update(make_batch(agent))
    actor_batch, value_batch = agent.prepare_update(make_batch(agent))
    prepared = deepcopy((actor_batch, value_batch))
    before = deepcopy(agent.state_dict())
    actor_stats = agent.update_actor(actor_batch)
    assert_changed(agent.actor, before["actor"])
    assert_same(agent.critic.state_dict(), before["critic"])
    assert_same(agent.critic_optimizer.state_dict(), before["critic_optimizer"])

    after_actor = deepcopy(agent.state_dict())
    critic_optimizer = agent.critic_optimizer
    value_stats = agent.update_critic(value_batch)
    assert_changed(agent.critic, before["critic"])
    assert_same(agent.actor.state_dict(), after_actor["actor"])
    assert_same(agent.actor_optimizer.state_dict(), after_actor["actor_optimizer"])
    # A subsequent critic-only phase uses the very same optimizer and momentum.
    agent.update_critic(value_batch)
    assert agent.critic_optimizer is critic_optimizer
    assert_same(agent.actor.state_dict(), after_actor["actor"])
    assert_same(agent.actor_optimizer.state_dict(), after_actor["actor_optimizer"])
    assert_same(agent.value_norm.state_dict(), before["value_norm"])
    if isinstance(agent, AVG_MAPPO):
        assert_same(agent.average_reward, before["average_reward"])
        assert_same(agent.average_value, before["average_value"])
    assert_same((actor_batch, value_batch), prepared)
    assert all(math.isfinite(value) for value in {**actor_stats, **value_stats}.values())
    # 12 samples, minibatches of 5, two epochs => six steps per method call.
    assert {state["step"].item() for state in agent.actor_optimizer.state.values()} == {12}
    assert {state["step"].item() for state in agent.critic_optimizer.state.values()} == {18}
    actor_ids = {id(p) for group in agent.actor_optimizer.param_groups for p in group["params"]}
    critic_ids = {id(p) for group in agent.critic_optimizer.param_groups for p in group["params"]}
    assert actor_ids == {id(p) for p in agent.actor.parameters()}
    assert critic_ids == {id(p) for p in agent.critic.parameters()}
    assert actor_ids.isdisjoint(critic_ids)


@pytest.mark.parametrize("name", LEARNERS)
def test_preparation_snapshots_detach_and_updates_statistics_once(name):
    agent = make_agent(name, value_norm=True)
    batch = make_batch(agent)
    batch["returns"] = torch.tensor([[1.0, 3.0, 1.0, 3.0]]).expand(3, -1).clone()
    batch = {key: value.requires_grad_() for key, value in batch.items()}
    if isinstance(agent, AVG_MAPPO):
        agent.update_average_statistics(torch.tensor([2.0, 4.0]), torch.tensor([3.0, 5.0]))
    original = {key: value.detach().clone() for key, value in batch.items()}
    norm_before = deepcopy(agent.value_norm.state_dict())
    actor_batch, value_batch = agent.prepare_update(batch)
    assert any(not torch.equal(value, norm_before[key]) for key, value in agent.value_norm.state_dict().items())
    for key, value in actor_batch.items():
        assert not value.requires_grad
        assert_same(value, original[key].reshape_as(value))
    assert not value_batch["target"].requires_grad and not value_batch["returns"].requires_grad
    assert_same(value_batch["returns"], original["returns"].flatten())
    # Raw targets have mean 2/std 1; AVG's saved mean V=0.4 shifts them by 0.04.
    expected_target = torch.tensor([-1.0, 1.0, -1.0, 1.0]).repeat(3)
    if isinstance(agent, AVG_MAPPO):
        expected_target -= 0.04
    torch.testing.assert_close(value_batch["target"], expected_target)
    for key, value in batch.items():
        assert_same(value.detach(), original[key])
    prepared = deepcopy((actor_batch, value_batch))
    # Changing a collector's source buffers must not change saved PPO samples.
    with torch.no_grad():
        for value in batch.values():
            value.add_(100)
    assert_same((actor_batch, value_batch), prepared)
    stats_before = deepcopy(agent.state_dict())
    agent.update_actor(actor_batch)
    agent.update_critic(value_batch)
    assert_same(agent.value_norm.state_dict(), stats_before["value_norm"])
    if isinstance(agent, AVG_MAPPO):
        assert agent.average_reward.item() == pytest.approx(0.3)
        assert agent.average_value.item() == pytest.approx(0.4)
        # A later EMA change cannot alter this batch's already prepared target.
        agent.update_average_statistics(torch.tensor([100.0]), torch.tensor([100.0]))
    assert_same((actor_batch, value_batch), prepared)


def test_average_target_shift_without_value_normalization():
    agent = make_agent("avg_reward_mappo")
    batch = make_batch(agent)
    batch["returns"].fill_(3.0)
    agent.update_average_statistics(torch.tensor([2.0]), torch.tensor([20.0]))
    _, value_batch = agent.prepare_update(batch)
    # Mean V EMA is 2, nu=0.1: preserve the original raw target correction 3-0.2.
    torch.testing.assert_close(value_batch["target"], torch.full((12,), 2.8))


@pytest.mark.parametrize("name", LEARNERS)
def test_checkpoint_round_trip_preserves_subsequent_updates(name, tmp_path):
    torch.manual_seed(11)
    agent = make_agent(name)
    if isinstance(agent, AVG_MAPPO):
        agent.update_average_statistics(torch.tensor([2.0]), torch.tensor([3.0]))
    agent.update(make_batch(agent))
    path = tmp_path / "team.pt"
    torch.save(agent.state_dict(), path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assert checkpoint["learner_type"] == name
    restored = LEARNERS[checkpoint["learner_type"]](
        **checkpoint["dimensions"], u_range=checkpoint["u_range"], cfg=checkpoint["config"], device="cpu"
    )
    restored.load_state_dict(checkpoint)
    assert_same(restored.state_dict(), checkpoint)
    probe = torch.randn(4, 2, 5)
    assert_same(restored.act(probe, deterministic=True), agent.act(probe, deterministic=True))
    assert_same(restored.value(probe), agent.value(probe))
    batch = make_batch(agent)
    torch.manual_seed(13)
    agent.update(batch)
    torch.manual_seed(13)
    restored.update(batch)
    assert_same(restored.state_dict(), agent.state_dict())


@pytest.mark.parametrize("name", LEARNERS)
def test_original_entrypoints_save_and_load_new_checkpoints(name, tmp_path):
    entrypoint = train if name == "mappo" else avg_reward_train
    run_dir = entrypoint.main([
        f"algo={name}", "device=cpu", f"run.log_dir={tmp_path}", f"run.name={name}",
        "run.total_frames=40", "run.num_envs=4", "run.rollout_len=5", "run.eval_envs=2", "env.max_steps=5",
        "algo.hidden=[16]", "algo.epochs=2", "algo.minibatch_size=8",
    ])
    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert len(metrics) == 2 and metrics[-1]["frames"] == 40
    assert all(math.isfinite(value) for row in metrics for value in row.values())
    checkpoint = torch.load(run_dir / "checkpoints" / "final.pt", map_location="cpu", weights_only=True)
    assert checkpoint["learner_type"] == name
    restored = LEARNERS[name](
        **checkpoint["dimensions"], u_range=checkpoint["u_range"], cfg=checkpoint["config"], device="cpu"
    )
    restored.load_state_dict(checkpoint)
    assert_same(restored.actor.state_dict(), checkpoint["actor"])
    assert restored.actor_optimizer.state and restored.critic_optimizer.state
    assert json.loads((run_dir / "eval.json").read_text())["frames"] == 40
