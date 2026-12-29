import json

import pytest
import torch

import train
from algos.mappo import ValueNorm, gae
from envs.vmas_env import VmasEnv
from utils.config import load_config


def test_config_overrides_and_typos():
    cfg = load_config(["seed=3", "algo.lr=3e-4", "run.total_frames=2e6", "algo.hidden=[32, 32]"])
    assert cfg["seed"] == 3
    assert cfg["algo"]["lr"] == pytest.approx(3e-4)
    assert cfg["run"]["total_frames"] == 2_000_000 and isinstance(cfg["run"]["total_frames"], int)
    assert cfg["algo"]["hidden"] == [32, 32]
    assert cfg["env"]["name"] == "spread"
    with pytest.raises(KeyError):
        load_config(["algo.lrr=1e-3"])


def test_gae_matches_hand_computation():
    gamma, lam = 0.9, 0.5
    rewards = torch.tensor([[1.0], [2.0], [3.0]])
    values = torch.tensor([[0.5], [1.0], [1.5]])
    dones = torch.tensor([[False], [True], [False]])
    last_value = torch.tensor([2.0])
    adv, returns = gae(rewards, values, dones, last_value, gamma, lam)

    d2 = 3.0 + gamma * 2.0 - 1.5
    d1 = 2.0 - 1.0
    d0 = 1.0 + gamma * 1.0 - 0.5
    expected = torch.tensor([[d0 + gamma * lam * d1], [d1], [d2]])
    assert torch.allclose(adv, expected)
    assert torch.allclose(returns, expected + values)


def test_value_norm_round_trip():
    norm = ValueNorm()
    x = torch.randn(1000) * 30 - 100
    norm.update(x)
    z = norm.normalize(x)
    assert z.mean().abs() < 1e-3 and (z.std() - 1).abs() < 1e-2
    assert torch.allclose(norm.denormalize(z), x, atol=1e-3)
    assert torch.equal(ValueNorm(enabled=False).normalize(x), x)


def test_env_resets_finished_episodes():
    env = VmasEnv("simple_spread", num_envs=4, device="cpu", seed=0, max_steps=3, n_agents=3)
    obs = env.reset()
    assert obs.shape == (4, 3, env.obs_dim)
    for _ in range(3):
        obs, reward, terminated, truncated, info = env.step(torch.zeros(4, 3, env.act_dim))
        assert reward.shape == (4,)
    assert truncated.all() and not terminated.any()
    assert info["episode_return"].shape == (4,)
    assert not torch.equal(obs, info["final_obs"])
    assert (env._episode_return == 0).all()


def test_train_smoke(tmp_path):
    run_dir = train.main([
        "device=cpu",
        f"run.log_dir={tmp_path}",
        "run.name=smoke",
        "run.total_frames=1000",
        "run.num_envs=10",
        "run.rollout_len=50",
        "run.eval_envs=4",
        "algo.epochs=2",
        "algo.minibatch_size=128",
        "algo.hidden=[32, 32]",
    ])
    lines = (run_dir / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == 2
    last = json.loads(lines[-1])
    assert last["frames"] == 1000 and "eval/episode_return" in last
    assert (run_dir / "checkpoints" / "final.pt").exists()
    assert json.loads((run_dir / "eval.json").read_text())["episodes"] == 4
