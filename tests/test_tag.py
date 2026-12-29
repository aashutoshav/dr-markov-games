import json

import pytest
import torch

import eval_tag
import train_tag
from envs.tag_env import TEAMS, TagEnv

KW = {"num_good_agents": 2, "num_adversaries": 2, "num_landmarks": 2}


def make(seed=3, num_envs=4, max_steps=10, **kw):
    return TagEnv(num_envs, "cpu", seed, max_steps, **kw, **KW)


def random_actions(env, generator):
    return {t: 2 * torch.rand(env.num_envs, env.n[t], 2, generator=generator) - 1 for t in TEAMS}


def test_team_split_dims_and_force_limits():
    env = make()
    assert env.n == {"adversary": 2, "good": 2}
    assert env.obs_dim == {"adversary": 18, "good": 16}
    torch.testing.assert_close(env.u_max.flatten(), torch.tensor([3.0, 3.0, 4.0, 4.0]))
    obs = env.reset()
    assert obs["adversary"].shape == (4, 2, 18) and obs["good"].shape == (4, 2, 16)


@pytest.mark.parametrize("mode", ["constant", "boundary", "noise"])
def test_applied_wind_never_exceeds_delta_times_u_max(mode):
    delta = 0.5
    env = make(wind=mode, delta=delta, max_steps=5)
    env.reset()
    g = torch.Generator().manual_seed(0)
    limit = delta * env.u_max.squeeze(-1)
    for _ in range(12):  # crosses episode resets, so redraws are covered too
        _, _, _, _, info = env.step(random_actions(env, g))
        norms = info["disturbance"].norm(dim=-1)
        assert (norms <= limit + 1e-5).all()
        if mode == "boundary":
            torch.testing.assert_close(norms, limit.expand_as(norms))


def test_explicit_disturbance_is_projected_per_agent():
    env = make()
    env.reset()
    huge = torch.full((4, 4, 2), 1e6)
    g = torch.Generator().manual_seed(1)
    _, _, _, _, info = env.step(random_actions(env, g), huge, delta=0.3)
    torch.testing.assert_close(info["disturbance"].norm(dim=-1), (0.3 * env.u_max.squeeze(-1)).expand(4, 4))


def rollout(env, steps=25, **step_kw):
    g = torch.Generator().manual_seed(7)
    trajectory = [env.reset()]
    for _ in range(steps):
        obs, reward, *_ = env.step(random_actions(env, g), **step_kw)
        trajectory.append({**obs, "r_adv": reward["adversary"], "r_good": reward["good"]})
    return trajectory


@pytest.mark.parametrize("kw,step_kw", [
    ({"wind": "constant", "delta": 0.0}, {}),
    ({"wind": "noise", "delta": 0.0}, {}),
    ({}, {"disturbance": torch.zeros(4, 4, 2), "delta": 0.7}),
])
def test_zero_delta_reproduces_nominal_exactly(kw, step_kw):
    nominal = rollout(make())
    perturbed = rollout(make(**kw), **step_kw)
    for a, b in zip(nominal, perturbed):
        for key in a:
            assert torch.equal(a[key], b[key]), key


def test_wind_changes_dynamics_and_rewards_are_scaled_zero_sum():
    nominal, windy = make(seed=5), make(seed=5, wind="boundary", delta=1.0)
    nominal.reset(), windy.reset()
    zero = {t: torch.zeros(4, 2, 2) for t in TEAMS}
    on, _, _, _, _ = nominal.step(zero)
    ow, _, _, _, _ = windy.step(zero)
    assert not torch.equal(on["adversary"], ow["adversary"])
    g = torch.Generator().manual_seed(2)
    env = make(seed=9, num_envs=64, max_steps=200)
    env.reset()
    for _ in range(200):
        _, r, _, _, info = env.step(random_actions(env, g))
        torch.testing.assert_close(r["adversary"], -2 * r["good"])
        torch.testing.assert_close(r["adversary"], 10 * info["catches"])


@pytest.mark.parametrize("algo", ["mappo", "avg_reward_mappo"])
def test_train_and_eval_smoke(tmp_path, algo):
    run_dir = train_tag.main([
        f"algo={algo}", "device=cpu", "seed=0", "run.num_envs=8", "run.rollout_len=10",
        "run.total_frames=160", "run.eval_envs=4", "run.eval_every=1", "algo.epochs=1",
        "env.wind=constant", "env.delta=0.3", f"run.log_dir={tmp_path}", "run.name=smoke",
    ])
    summary = json.loads((run_dir / "eval.json").read_text())
    assert summary["frames"] == 160 and summary["wind"] == "constant"
    ckpt = run_dir / "checkpoints" / "final.pt"
    rows = eval_tag.main(["--adv", str(ckpt), "--modes", "constant", "--deltas", "0", "0.5",
                          "--episodes", "4", "--seeds", "1", "2", "--device", "cpu", "--out", str(tmp_path / "g.json")])
    assert [r["delta"] for r in rows] == [0.0, 0.5]
    assert all(r["episodes"] == 4 for r in rows)
