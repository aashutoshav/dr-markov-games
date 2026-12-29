import csv
import json
from copy import deepcopy

import pytest
import torch
import yaml

import eval as evaluation
import utils.robust_training as rollout_tools
from algos.nature import Nature
from utils.robust_training import LEARNERS, make_env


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


@pytest.mark.parametrize("name", LEARNERS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pure_evaluation_all_attacks_freezes_models_and_reports_raw_returns(name, device, tmp_path, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cfg = evaluation.load_config([
        f"algo={name}", "device=cpu", "env.kwargs.n_agents=2", "env.max_steps=3",
        "algo.hidden=[16]", "nature.hidden=[16]",
    ], extra_configs=("nature", "eval"))
    env = make_env(cfg, 2, 7)
    team = LEARNERS[name](env.obs_dim, env.n_agents, env.act_dim, env.u_range, cfg["algo"], "cpu")
    nature = Nature(env.obs_dim * env.n_agents, env.n_agents, env.act_dim, cfg["nature"], "cpu")
    source = {"team": team.state_dict(), "nature": nature.state_dict(), "config": cfg}
    source_path = tmp_path / "checkpoints" / "final.pt"
    source_path.parent.mkdir()
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    # Average teams exercise embedded Nature; nominal teams use external BR/standalone Nature.
    if name == "mappo":
        source = team.state_dict()
    torch.save(source, source_path)
    captured = {}
    real_load_models = evaluation.load_models

    def forbidden(*args, **kwargs):
        raise AssertionError("pure evaluation must not update models or query critic values")

    def capture_models(*args):
        loaded_team, opponents, modes = real_load_models(*args)
        captured["team"], captured["nature"] = loaded_team, opponents["nature"]
        captured["before"] = deepcopy(loaded_team.state_dict()), deepcopy(opponents["nature"].state_dict())
        loaded_team.critic.forward = forbidden
        loaded_team.update = forbidden
        opponents["nature"].update = forbidden
        return loaded_team, opponents, modes

    monkeypatch.setattr(evaluation, "load_models", capture_models)
    monkeypatch.setattr(torch.optim.Adam, "step", forbidden)
    args = [f"device={device}", f"eval.team_checkpoint={source_path}", f"run.log_dir={tmp_path}",
            "run.name=evaluation", "run.eval_envs=2", "eval.eval_len=6",
            "eval.seeds=[101,102]", "eval.deltas=[0.0,0.3]", "eval.random_mode=circle",
            "eval.modes=[zero,fixed,random,constant,boundary,nature]"]
    if name == "avg_reward_mappo" and device == "cpu":
        args.append("eval.nature_deterministic=true")
    if name == "mappo":
        attack_path = tmp_path / "attacker.pt"
        torch.save(nature.state_dict() if device == "cpu" else {"nature": nature.state_dict()}, attack_path)
        args.append(f"eval.nature_checkpoint={attack_path}")
    run_dir = evaluation.main(args)
    report = json.loads((run_dir / "eval.json").read_text())
    assert report["team_algorithm"] == name
    assert report["environment"]["kwargs"]["n_agents"] == 2
    assert report["settings"]["modes"] == ["zero", "fixed", "random", "constant", "boundary", "nature"]
    assert report["frames"] == 288 and report["training_frames"] == 0
    assert len(report["summary"]) == 12 and len(report["results"]) == 24
    assert report["constant_scope"] == report["boundary_scope"] == "per_agent_held_until_environment_reset"
    for row in report["results"]:
        assert row["episodes"] == 4
        assert row["episode_return_mean"] == pytest.approx(row["gain"] * 3, abs=2e-5)
        assert row["disturbance_norm_max"] <= row["delta"] + 1e-6
        if row["mode"] == "zero":
            assert row["gain_drop"] == row["episode_return_drop"] == 0
        elif row["mode"] in ("fixed", "random", "boundary"):
            assert row["disturbance_norm_mean"] == pytest.approx(row["delta"], abs=1e-6)
        elif row["mode"] == "constant" and row["delta"] > 0:
            assert 0 < row["disturbance_norm_mean"] < row["delta"]
        if row["delta"] == 0:
            baseline = next(r for r in report["results"]
                            if r["seed"] == row["seed"] and r["delta"] == 0 and r["mode"] == "zero")
            assert row["gain"] == baseline["gain"]
            assert row["episode_return_mean"] == baseline["episode_return_mean"]
    assert (run_dir / "summary.csv").is_file()
    with (run_dir / "summary.csv").open(newline="") as file:
        csv_rows = list(csv.DictReader(file))
    assert len(csv_rows) == 12
    assert {row["mode"] for row in csv_rows} >= {"constant", "boundary"}
    assert not (run_dir / "checkpoints").exists()
    assert_same(captured["team"].state_dict(), captured["before"][0])
    assert_same(captured["nature"].state_dict(), captured["before"][1])
    assert_same(torch.load(source_path, weights_only=True), source)
    assert all(not p.requires_grad and p.grad is None for p in captured["team"].actor.parameters())
    assert all(not p.requires_grad and p.grad is None for p in captured["nature"].actor.parameters())


def test_missing_nature_and_incompatible_attacker_fail_before_output(tmp_path):
    cfg = evaluation.load_config(["device=cpu", "eval.team_checkpoint=unused", "eval.modes=[nature]"],
                                 extra_configs=("eval",))
    env = make_env(cfg, 1, 7)
    team = LEARNERS["mappo"](env.obs_dim, env.n_agents, env.act_dim, env.u_range, cfg["algo"], "cpu")
    with pytest.raises(ValueError, match="needs embedded Nature"):
        evaluation.load_models(cfg, team.state_dict())
    bad_nature = {"dimensions": {"state_dim": 1, "n_agents": 1, "act_dim": 2}}
    with pytest.raises(ValueError, match="dimensions do not match"):
        evaluation.load_models(cfg, {"team": team.state_dict(), "nature": bad_nature})


def test_partial_episode_is_not_reported_as_a_complete_return():
    cfg = evaluation.load_config(["device=cpu", "run.eval_envs=2", "env.max_steps=3", "algo.hidden=[16]"],
                                 extra_configs=("eval",))
    env = make_env(cfg, 1, 7)
    team = LEARNERS["mappo"](env.obs_dim, env.n_agents, env.act_dim, env.u_range, cfg["algo"], "cpu")
    settings = {**cfg["eval"], "eval_seed": 10000, "eval_len": 2}
    first = evaluation.evaluate_policies(team, {}, cfg, settings, 0.3, modes=["zero"])
    second = evaluation.evaluate_policies(team, {}, cfg, settings, 0.3, modes=["zero"])
    assert first == second
    assert first["modes"]["zero"]["episodes"] == 0
    assert first["modes"]["zero"]["episode_return_mean"] is None


def test_persistent_modes_need_no_nature_and_auto_modes_are_unchanged():
    cfg = evaluation.load_config(["device=cpu", "eval.team_checkpoint=unused", "algo.hidden=[16]"],
                                 extra_configs=("eval",))
    env = make_env(cfg, 1, 7)
    team = LEARNERS["mappo"](env.obs_dim, env.n_agents, env.act_dim, env.u_range, cfg["algo"], "cpu")
    source = team.state_dict()
    _, opponents, modes = evaluation.load_models(cfg, source)
    assert modes == ["zero", "fixed", "random"] and not opponents
    cfg["eval"]["modes"] = ["constant", "boundary"]
    evaluation.validate_config(cfg)
    _, opponents, modes = evaluation.load_models(cfg, source)
    assert modes == ["zero", "constant", "boundary"] and not opponents


@pytest.mark.parametrize("mode", ["constant", "boundary"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_evaluation_holds_wind_until_each_environment_resets(mode, device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cfg = evaluation.load_config([
        f"device={device}", "run.eval_envs=3", "env.kwargs.n_agents=2", "env.max_steps=3",
        "algo.hidden=[16]", "eval.eval_len=8",
    ], extra_configs=("eval",))
    env = make_env(cfg, 1, 7)
    team = LEARNERS["mappo"](env.obs_dim, env.n_agents, env.act_dim, env.u_range, cfg["algo"], device)
    steps = []
    original_make_env = rollout_tools.make_env

    def tracked_env(*args):
        env = original_make_env(*args)
        original_reset, original_step = env.reset, env.step

        def reset():
            obs = original_reset()
            env.env.steps[:] = torch.tensor([0, 1, 2], device=env.device)
            return obs

        def step(*args, **kwargs):
            obs, reward, terminated, truncated, info = original_step(*args, **kwargs)
            steps.append((info["disturbance"].clone(), (terminated | truncated).clone()))
            return obs, reward, terminated, truncated, info

        env.reset, env.step = reset, step
        return env

    monkeypatch.setattr(rollout_tools, "make_env", tracked_env)
    settings = {**cfg["eval"], "eval_seed": 101}
    cpu_rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    before = deepcopy(team.state_dict())
    result = evaluation.evaluate_policies(team, {}, cfg, settings, 0.5, modes=[mode])
    assert len(steps) == 8
    for (force, done), (next_force, _) in zip(steps, steps[1:]):
        assert done.any() and not done.all()
        assert torch.equal(force[~done], next_force[~done])
        assert not torch.equal(force[done], next_force[done])
        assert force.norm(dim=-1).max() <= 0.5 + 1e-6
        if mode == "boundary":
            torch.testing.assert_close(force.norm(dim=-1), torch.full((3, 2), 0.5, device=device))
    assert_same(team.state_dict(), before)
    assert_same(torch.get_rng_state(), cpu_rng)
    assert_same(torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [], cuda_rng)
    first_steps = [(force.clone(), done.clone()) for force, done in steps]
    steps.clear()
    repeated = evaluation.evaluate_policies(team, {}, cfg, settings, 0.5, modes=[mode])
    assert result == repeated
    assert_same(steps, first_steps)
