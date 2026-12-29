import json
import math
from copy import deepcopy

import pytest
import torch
import yaml

import algos.mappo as mappo_module
import eval_best_response as br
import train_robust
from algos.nature import Nature
from algos.response_critic import ResponseCritic
from utils.robust_training import LEARNERS, collect, evaluate_policies, make_env


def config(name="mappo", device="cpu"):
    return br.load_config([
        f"algo={name}", f"device={device}", "env.kwargs.n_agents=2", "env.max_steps=3",
        "run.num_envs=4", "run.rollout_len=5", "run.eval_envs=2", "algo.hidden=[16]", "algo.lr=1e-3",
        "algo.epochs=2", "algo.minibatch_size=8", "algo.value_norm=true",
        "nature.hidden=[16]", "nature.lr=1e-3", "nature.epochs=2", "nature.minibatch_size=8",
    ], extra_configs=("nature", "robust", "best_response"))


def assert_same(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_same(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for value, reference in zip(actual, expected):
            assert_same(value, reference)
    else:
        assert actual == expected


def test_response_critic_never_constructs_a_team_actor(monkeypatch):
    def forbidden_actor(*args, **kwargs):
        raise AssertionError("BR critic must not allocate a team actor")

    monkeypatch.setattr(mappo_module, "Actor", forbidden_actor)
    critic = ResponseCritic(10, config()["algo"], "cpu")
    assert not hasattr(critic, "actor")
    assert {id(p) for group in critic.optimizer.param_groups for p in group["params"]} == {
        id(p) for p in critic.critic.parameters()
    }


@pytest.mark.parametrize("name", LEARNERS)
def test_attacker_gae_uses_negative_reward_and_its_own_values(name):
    cfg = config(name)["algo"]
    cfg.update(gamma=0.9, value_norm=False)
    critic = ResponseCritic(10, cfg, "cpu")
    rollout = {
        "obs": torch.zeros(1, 2, 2, 5), "reward_raw": torch.tensor([[2.0, 3.0]]),
        "value": torch.tensor([[0.5, 0.7]]), "final_value": torch.tensor([[4.0, 5.0]]),
        "last_value": torch.tensor([20.0, 30.0]), "terminated": torch.tensor([[False, True]]),
        "truncated": torch.tensor([[True, True]]),
    }
    original = deepcopy(rollout)
    advantage, values = critic.prepare_update(rollout)
    if name == "mappo":
        # -2 + .9*4 - .5 = 1.1; real termination does not bootstrap.
        torch.testing.assert_close(advantage, torch.tensor([1.1, -3.7]))
        torch.testing.assert_close(values["target"], torch.tensor([1.6, -3.0]))
    else:
        # Attacker rho=-.25; resets lead to its own next V=20/30.
        torch.testing.assert_close(advantage, torch.tensor([17.75, 26.55]))
        torch.testing.assert_close(values["returns"], torch.tensor([18.25, 27.25]))
        torch.testing.assert_close(values["target"], torch.tensor([18.244, 27.244]))
        assert critic.average_reward.item() == pytest.approx(-0.25)
        assert critic.average_value.item() == pytest.approx(0.06)
    assert not advantage.requires_grad and not values["target"].requires_grad
    assert_same(rollout, original)


def test_comparison_selects_on_validation_and_reports_all_test_candidates():
    validation = {"modes": {"fresh_nature": {"gain": 1}, "co_trained_nature": {"gain": 0}}}
    evaluation = {"modes": {"zero": {"gain": 2}, "fresh_nature": {"gain": -10}, "co_trained_nature": {"gain": -2}}}
    summary = br.compare_attacks(validation, evaluation)
    assert summary["selected_attack"] == "co_trained_nature"
    assert summary["selected_attack_test_gain"] == -2
    assert summary["worst_observed_gain"] == -10
    assert summary["gain_gap"] == 12
    assert summary["attack_optimization_may_be_insufficient"] is True


@pytest.mark.parametrize("name", LEARNERS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_br_freezes_entire_team_and_trains_independent_learners(name, device, tmp_path, monkeypatch):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable; BR GPU behavior not verified")
        assert torch.cuda.is_available()
    torch.manual_seed(29)
    cfg = config(name, device)
    env = make_env(cfg, 4, 2)
    team = LEARNERS[name](env.obs_dim, env.n_agents, env.act_dim, env.u_range, cfg["algo"], device)
    co_trained = Nature(env.n_agents * env.obs_dim, env.n_agents, env.act_dim, cfg["nature"], device)
    # Populate both team Adam states, normalizer and (in average mode) both EMAs.
    rollout, obs, _ = collect(env, team, co_trained, env.reset(), 5, 0.3)
    train_robust.update_phase(team, co_trained, rollout, "team")
    rollout, _, _ = collect(env, team, co_trained, obs, 5, 0.3)
    train_robust.update_phase(team, co_trained, rollout, "nature")
    has_co_trained = (name == "avg_reward_mappo") != (device == "cuda")
    source = {"team": team.state_dict(), "nature": co_trained.state_dict(), "config": cfg} if has_co_trained else team.state_dict()
    source_path = tmp_path / "source.pt"
    torch.save(source, source_path)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    captured = {}
    real_load_team = br.load_team

    def guarded_team(state, target_device):
        frozen = real_load_team(state, target_device)
        # Loading maps tensors to the requested device (including Adam steps).
        # Freeze invariance is measured from the fully loaded state onward.
        captured["loaded_team_before"] = deepcopy(frozen.state_dict())

        def forbidden(*args, **kwargs):
            raise AssertionError("BR must neither query team values nor update the team")

        frozen.value = forbidden
        frozen.update = forbidden
        frozen.update_actor = forbidden
        frozen.update_critic = forbidden
        captured["team"] = frozen
        return frozen

    monkeypatch.setattr(br, "load_team", guarded_team)
    original_nature_update, original_critic_update = Nature.update, ResponseCritic.update

    def observe_nature(self, batch):
        if "nature_before" not in captured:
            captured["nature_before"] = deepcopy(self.state_dict())
        result = original_nature_update(self, batch)
        captured["nature_after"] = deepcopy(self.state_dict())
        return result

    def observe_critic(self, batch):
        if "critic_before" not in captured:
            captured["critic_before"] = deepcopy(self.state_dict())
        result = original_critic_update(self, batch)
        captured["critic_after"] = deepcopy(self.state_dict())
        return result

    monkeypatch.setattr(Nature, "update", observe_nature)
    monkeypatch.setattr(ResponseCritic, "update", observe_critic)
    delta = 0 if name == "avg_reward_mappo" and device == "cpu" else 0.3
    args = [
        f"algo={name}", f"device={device}", f"run.log_dir={tmp_path}", "run.name=br",
        f"best_response.team_checkpoint={source_path}", "best_response.total_frames=43",
        "run.num_envs=4", "run.rollout_len=5", "run.eval_envs=2",
        "algo.hidden=[16]", "algo.lr=1e-3", "algo.epochs=2", "algo.minibatch_size=8", "algo.value_norm=true",
        "nature.hidden=[16]", "nature.lr=1e-3", "nature.epochs=2", "nature.minibatch_size=8",
        "best_response.eval_len=4", "best_response.validation_len=3", f"best_response.delta_test={delta}",
        "best_response.random_mode=circle" if device == "cuda" else "best_response.random_mode=disk",
    ]
    run_dir = br.main(args)
    assert_same(captured["team"].state_dict(), captured["loaded_team_before"])
    assert all(not p.requires_grad and p.grad is None for module in (captured["team"].actor, captured["team"].critic)
               for p in module.parameters())
    for role, key in (("nature", "actor"), ("critic", "critic")):
        before, after = captured[f"{role}_before"], captured[f"{role}_after"]
        assert any(not torch.equal(value, before[key][param]) for param, value in after[key].items())
        assert after["optimizer"]["state"]
    logs = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    training = [row for row in logs if row["phase"] == "best_response"]
    assert len(training) == 2 and training[-1]["frames"] == 40
    assert all(row["delta"] == delta for row in training)
    assert training[-1]["budget/discarded_frames"] == 3
    assert all(math.isfinite(value) for row in logs for value in row.values() if not isinstance(value, str))
    report = json.loads((run_dir / "eval.json").read_text())
    candidates = 2 if has_co_trained else 1
    assert report["counters"]["br_frames"] == report["budget"]["actual_br_frames"] == 40
    assert report["counters"]["team_frames"] == report["budget"]["original_training_budget_consumed"] == 0
    assert report["counters"]["validation_frames"] == candidates * 2 * 3
    assert report["counters"]["eval_frames"] == (3 + candidates) * 2 * 4
    assert report["validation"]["seed"] != report["evaluation"]["seed"] != report["nature_seed"]
    assert report["selected_attack"] == min(report["validation"]["modes"], key=lambda k: report["validation"]["modes"][k]["gain"])
    assert report["gain_gap"] == pytest.approx(report["nominal_gain"] - report["fresh_nature_gain"])
    assert ("co_trained_nature_gain" in report) == has_co_trained
    monkeypatch.setattr(br, "load_team", real_load_team)
    restored_team, restored_nature, restored_critic, saved = br.load_checkpoint(run_dir / "checkpoints" / "final.pt", "cpu")
    disk_team = torch.load(source_path, map_location="cpu", weights_only=True)
    assert_same(saved["team"], disk_team["team"] if has_co_trained else disk_team)
    assert_same(restored_team.state_dict(), saved["team"])
    assert_same(restored_nature.state_dict(), saved["nature"])
    assert_same(restored_critic.state_dict(), saved["response_critic"])
    assert restored_critic.cfg["name"] == report["critic_algorithm"] == name
    assert saved["config"]["env"] == cfg["env"]
    assert ("co_trained_nature" in saved) == has_co_trained
    if has_co_trained:
        assert_same(saved["co_trained_nature"], disk_team["nature"])
    # Reloaded CUDA-produced artifacts can be independently evaluated on CPU.
    replay = evaluate_policies(restored_team, {"fresh_nature": restored_nature}, saved["config"],
                               saved["config"]["best_response"], delta)
    assert replay["frames"] == 32 and all(math.isfinite(m["gain"]) for m in replay["modes"].values())
