import json
import random
from copy import deepcopy

import numpy as np
import pytest
import torch

import eval_tag
import train_tag_robust as robust
from envs.tag_env import TEAMS
from utils.tag import build_agents, load_team, make_env


def settings(algo="mappo"):
    return robust.configuration([
        f"algo={algo}", "device=cpu", "seed=3", "run.num_envs=4", "run.rollout_len=6",
        "run.total_frames=48", "run.eval_envs=2", "env.max_steps=4", "algo.hidden=[16]",
        "algo.epochs=2", "algo.minibatch_size=7", "nature.hidden=[16]", "nature.epochs=2",
        "nature.minibatch_size=9", "algo.lr=0.001", "nature.lr=0.001",
    ])


def players(cfg):
    torch.manual_seed(cfg["seed"])
    env = make_env(cfg["env"], cfg["run"]["num_envs"], "cpu", cfg["seed"])
    agents = build_agents(env, cfg["algo"]["name"], cfg["algo"], "cpu")
    rng = torch.get_rng_state().clone()
    nature = robust.build_nature(env, cfg)
    assert torch.equal(rng, torch.get_rng_state())
    return env, agents, nature


def test_nature_replay_uses_bounded_forces_and_paired_layouts(tmp_path, monkeypatch):
    import render_tag
    from PIL import Image

    cfg = settings()
    env, agents, nature = players(cfg)
    checkpoint = tmp_path / "final.pt"
    torch.save({"config": cfg, **{t: agents[t].state_dict() for t in TEAMS},
                "nature": nature.state_dict()}, checkpoint)
    make = render_tag.make_env
    forces = []

    def traced(*args, **kwargs):
        replay_env = make(*args, **kwargs)
        step = replay_env.step

        def traced_step(actions, disturbance=None, **settings):
            result = step(actions, disturbance, **settings)
            force = result[-1]["disturbance"]
            assert (force.norm(dim=-1) <= .3 * replay_env.u_max.squeeze(-1) + 1e-6).all()
            forces.append(force.clone())
            return result

        replay_env.step = traced_step
        return replay_env

    monkeypatch.setattr(render_tag, "make_env", traced)
    metadata = []
    for mode in ("none", "constant", "nature", "nature"):
        out = tmp_path / f"{mode}.gif"
        forces.clear()
        render_tag.render(checkpoint, checkpoint, mode, 0 if mode == "none" else .3,
                          10000, 2, 20, 128, out)
        assert len(forces) == 2 * cfg["env"]["max_steps"]
        if mode == "nature":
            assert any(force.count_nonzero() for force in forces)
        with Image.open(out) as gif:
            # GIF encoders can merge visually identical consecutive frames.
            duration = 0
            for i in range(gif.n_frames):
                gif.seek(i)
                duration += gif.info["duration"]
            assert duration == 2 * cfg["env"]["max_steps"] * 50
        metadata.append(json.loads(out.with_suffix(".json").read_text()))
    assert all(m["initial_layouts"] == metadata[0]["initial_layouts"] for m in metadata)
    assert metadata[-1] == metadata[-2]


def snapshot(modules):
    return [deepcopy(m.state_dict()) for m in modules]


@pytest.mark.parametrize("algo", ["mappo", "avg_reward_mappo"])
def test_shared_rollout_negative_prey_targets_and_all_networks_update(algo):
    cfg = settings(algo)
    env, agents, nature = players(cfg)
    modules = [net for t in TEAMS for net in (agents[t].actor, agents[t].critic)] + [nature.actor]
    before = snapshot(modules)
    batches, attack, obs, _, _ = robust.collect(
        env, agents, nature, env.reset(), 6, 0.3, algo=cfg["algo"],
    )
    # Collection crosses resets, stores OLD likelihoods and applies physical
    # forces consistently to predators (u_max=3) and prey (u_max=4).
    assert batches["good"]["done"].any()
    assert attack["state"].shape == (6, 4, 68)
    assert (attack["disturbance"].norm(dim=-1) <= 0.3 + 1e-6).all()
    assert (attack["z"].norm(dim=-1) > 0.3).any()
    torch.testing.assert_close(attack["reward"], -batches["good"]["reward_raw"])
    torch.testing.assert_close(batches["adversary"]["reward_raw"], 2 * attack["reward"])
    with torch.no_grad():
        old_logp = nature.actor(attack["state"]).log_prob(attack["z"]).sum((-1, -2))
    torch.testing.assert_close(old_logp, attack["logp"])
    for module, old in zip(modules, before):
        assert all(torch.equal(value, old[k]) for k, value in module.state_dict().items())
    if algo == "mappo":
        mask = batches["good"]["done"]
        assert (batches["good"]["reward"][mask] != batches["good"]["reward_raw"][mask]).any()
    prepared, nature_batch, _ = robust.prepare_batches(agents, batches, attack, obs, cfg["algo"], 0.3)
    torch.testing.assert_close(nature_batch["adv"], -prepared["good"][0]["adv"], rtol=0, atol=0)
    assert not nature_batch["adv"].requires_grad
    frozen_adv = nature_batch["adv"].clone()
    if algo == "avg_reward_mappo":
        for t in TEAMS:
            torch.testing.assert_close(agents[t].average_reward,
                                       batches[t]["reward_raw"].mean() * cfg["algo"]["average_reward_alpha"])
    metrics = robust.update_all(agents, nature, prepared, nature_batch)
    assert all(np.isfinite(v) for v in metrics.values())
    for module, old in zip(modules, before):
        assert any(not torch.equal(value, old[k]) for k, value in module.state_dict().items())
    torch.testing.assert_close(nature_batch["adv"], frozen_adv, rtol=0, atol=0)
    for t in TEAMS:
        assert robust.optimizer_steps(agents[t].actor_optimizer) == 8  # 2 * ceil(24/7)
        assert robust.optimizer_steps(agents[t].critic_optimizer) == 8
    assert robust.optimizer_steps(nature.optimizer) == 6  # 2 * ceil(24/9)


def test_evaluation_preserves_policies_statistics_and_all_rngs():
    cfg = settings("avg_reward_mappo")
    env, agents, nature = players(cfg)
    env.reset()
    before = [deepcopy(agents[t].state_dict()) for t in TEAMS] + [deepcopy(nature.state_dict())]
    rng = torch.get_rng_state().clone()
    vm_rng = deepcopy(env.env.vmas_random_state)
    np_rng, py_rng = np.random.get_state(), random.getstate()
    results = robust.evaluate(env, agents, nature, 0.0, seed=90)
    assert torch.equal(rng, torch.get_rng_state())
    assert torch.equal(vm_rng[0], env.env.vmas_random_state[0])
    assert np.array_equal(vm_rng[1][1], env.env.vmas_random_state[1][1])
    assert vm_rng[1][2:] == env.env.vmas_random_state[1][2:]
    assert vm_rng[2] == env.env.vmas_random_state[2]
    assert np.array_equal(np_rng[1], np.random.get_state()[1])
    assert np_rng[2:] == np.random.get_state()[2:]
    assert py_rng == random.getstate()
    # At zero force, both modes must have identical initial layouts and returns.
    for key in results["zero"]:
        torch.testing.assert_close(results["zero"][key], results["nature"][key], rtol=0, atol=0)
    for t, old in zip(TEAMS, before):
        for net in ("actor", "critic"):
            for k, value in getattr(agents[t], net).state_dict().items():
                torch.testing.assert_close(value, old[net][k], rtol=0, atol=0)
        torch.testing.assert_close(agents[t].average_reward, old["average_reward"])
        torch.testing.assert_close(agents[t].average_value, old["average_value"])
    for k, value in nature.actor.state_dict().items():
        torch.testing.assert_close(value, before[-1]["actor"][k], rtol=0, atol=0)


@pytest.mark.parametrize("algo", ["mappo", "avg_reward_mappo"])
def test_training_counters_checkpoint_and_existing_evaluator(tmp_path, algo):
    args = [
        f"algo={algo}", "device=cpu", "seed=0", "run.num_envs=4", "run.rollout_len=6",
        "run.total_frames=50", "run.eval_envs=2", "run.eval_every=0", "env.max_steps=4",
        "algo.hidden=[16]", "algo.epochs=2", "algo.minibatch_size=7", "nature.hidden=[16]",
        "nature.epochs=2", "nature.minibatch_size=9", f"run.log_dir={tmp_path}", "run.name=smoke",
    ]
    run_dir = robust.main(args)
    summary = json.loads((run_dir / "eval.json").read_text())
    assert summary["frames"] == 48 and summary["wind"] == "nature"
    assert summary["budget"]["discarded_frames"] == 2
    assert summary["objective"]["target"] == "good"
    counts = summary["counters"]
    assert counts["eval_frames"] == 16 and counts["eval_rounds"] == 1
    assert counts["nature_actor_updates"] == 2
    assert counts["nature_actor_optimizer_steps"] == 12
    for t in TEAMS:
        for net in ("actor", "critic"):
            assert counts[f"{t}_{net}_updates"] == 2
            assert counts[f"{t}_{net}_optimizer_steps"] == 16
    checkpoint = run_dir / "checkpoints" / "final.pt"
    state = torch.load(checkpoint, weights_only=False)
    assert state["counters"] == counts
    assert state["nature"]["dimensions"] == {"state_dim": 68, "n_agents": 4, "act_dim": 2}
    env = make_env(state["config"]["env"], 2, "cpu", 0)
    restored = {t: load_team(checkpoint, t, env, "cpu") for t in TEAMS}
    nature = robust.Nature(**state["nature"]["dimensions"], cfg=state["nature"]["config"], device="cpu")
    nature.load_state_dict(state["nature"])
    result = robust.evaluate(env, restored, nature, 0.3, seed=10000)
    for mode in result:
        for key, value in result[mode].items():
            assert value.mean().item() == pytest.approx(summary["evaluation"][mode][key]["mean"])
    rows = eval_tag.main(["--adv", str(checkpoint), "--modes", "constant", "--deltas", "0", "0.3",
                          "--episodes", "2", "--seeds", "10", "--device", "cpu", "--out", str(tmp_path / "grid.json")])
    assert len(rows) == 2


@pytest.mark.parametrize("override", [
    "env=spread", "env.wind=noise", "env.delta=-0.1", "env.delta=.nan",
    "run.total_frames=1", "run.num_envs=0", "run.rollout_len=0", "run.eval_envs=0",
    "run.eval_every=-1", "nature.epochs=0", "algo.minibatch_size=0",
])
def test_invalid_settings_fail_before_training(override):
    with pytest.raises(ValueError):
        robust.configuration(["device=cpu", override])


@pytest.mark.parametrize("name", ["constant", "linear", "warmup_cosine"])
def test_learning_rate_schedule_endpoints_and_shared_optimizer_rates(name):
    cfg = settings()
    schedule = cfg["tag_robust"]["lr_schedule"]
    schedule["name"] = name
    factors = [robust.learning_rate_factor(i, 11, schedule) for i in range(11)]
    if name == "constant":
        assert factors == [1.0] * 11
    else:
        assert factors[-1] == pytest.approx(0.1)
        assert all(0.1 - 1e-12 <= f <= 1 for f in factors)
        if name == "linear":
            assert factors[0] == 1
            assert np.diff(factors) == pytest.approx([-0.09] * 10)
        else:
            assert factors[0] == pytest.approx(0.1)
            assert factors[1] == pytest.approx(1)
            assert all(a >= b for a, b in zip(factors[1:], factors[2:]))
    assert robust.learning_rate_factor(0, 1, schedule) == 1
    env, agents, nature = players(cfg)
    metrics = robust.set_learning_rates(agents, nature, cfg, 10, 11)
    for team in TEAMS:
        for net in ("actor", "critic"):
            optimizer = getattr(agents[team], f"{net}_optimizer")
            assert optimizer.param_groups[0]["lr"] == pytest.approx(cfg["algo"]["lr"] * factors[-1])
    assert nature.optimizer.param_groups[0]["lr"] == pytest.approx(cfg["nature"]["lr"] * factors[-1])
    assert metrics["lr/progress"] == 1


@pytest.mark.parametrize("override", [
    "tag_robust.lr_schedule.name=unknown", "tag_robust.lr_schedule.warmup_fraction=1",
    "tag_robust.lr_schedule.start_factor=0", "tag_robust.lr_schedule.end_factor=-1", "algo.lr=.nan",
])
def test_invalid_learning_rate_schedule(override):
    with pytest.raises(ValueError):
        robust.configuration([override])


@pytest.mark.parametrize("name", ["linear", "warmup_cosine"])
def test_scheduled_training_records_actual_lr_and_preserves_update_budget(tmp_path, name):
    run_dir = robust.main([
        "device=cpu", "run.num_envs=4", "run.rollout_len=4", "run.total_frames=48",
        "env.max_steps=4", "run.eval_envs=2", "run.eval_every=0", "algo.hidden=[16]",
        "nature.hidden=[16]", "algo.epochs=1", "nature.epochs=1", "algo.minibatch_size=8",
        f"tag_robust.lr_schedule.name={name}", f"run.log_dir={tmp_path}", "run.name=lr_smoke",
    ])
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    assert rows[-1]["lr/good_actor"] == pytest.approx(5e-6)
    assert rows[-1]["lr/nature_actor"] == pytest.approx(2e-6)
    assert rows[-1]["budget/good_actor_optimizer_steps"] == rows[-1]["budget/nature_actor_optimizer_steps"] == 6
    checkpoint = torch.load(run_dir / "checkpoints" / "final.pt", weights_only=False)
    assert checkpoint["lr_schedule"]["name"] == name
    assert checkpoint["lr_schedule"]["last_multiplier"] == pytest.approx(0.1)
    assert checkpoint["good"]["actor_optimizer"]["param_groups"][0]["lr"] == pytest.approx(5e-6)
