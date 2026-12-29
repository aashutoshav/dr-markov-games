import json

import pytest
import torch

import eval_tag
import render_tag
import train_tag
from algos.mappo import gae
from envs.tag_env import TEAMS
from utils.config import load_config
from utils.tag import build_agents, load_team, make_env, save_checkpoint


def make(algo="mappo", num_envs=4):
    cfg = load_config(["env=tag", f"algo={algo}", "algo.separate_networks=true", "device=cpu"])
    env = make_env(cfg["env"], num_envs, "cpu", 0)
    return cfg, env, build_agents(env, algo, cfg["algo"], "cpu")


def test_default_teams_have_distinct_networks_shared_only_within_each_team():
    cfg = load_config(["env=tag", "algo=mappo", "device=cpu"])
    env = make_env(cfg["env"], 4, "cpu", 0)
    agents = build_agents(env, "mappo", cfg["algo"], "cpu")
    params = lambda team: {p.data_ptr() for m in (agents[team].actor, agents[team].critic) for p in m.parameters()}
    assert not params("adversary") & params("good")

    obs = env.reset()
    before = {team: agents[team].act(obs[team], deterministic=True)[0] for team in TEAMS}
    with torch.no_grad():
        for p in agents["adversary"].actor.parameters():
            p.add_(1.0)
    after = {team: agents[team].act(obs[team], deterministic=True)[0] for team in TEAMS}
    assert all(not torch.equal(before["adversary"][:, i], after["adversary"][:, i]) for i in range(env.n["adversary"]))
    assert torch.equal(before["good"], after["good"])


def test_each_agent_has_its_own_actor_and_critic_with_the_spec_inputs():
    _, env, agents = make()
    for team, obs_dim, critic_dim in (("adversary", 18, 36), ("good", 16, 32)):
        learner = agents[team]
        assert len(learner.actors) == env.n[team] == len(learner.critic.critics)
        assert all(actor.net[0].in_features == obs_dim for actor in learner.actors)
        assert all(critic.net[0].in_features == critic_dim for critic in learner.critic.critics)
    pointers = [p.data_ptr() for team in TEAMS for net in (*agents[team].actors, *agents[team].critic.critics)
                for p in net.parameters()]
    assert len(pointers) == len(set(pointers))


def test_changing_one_actor_leaves_its_teammate_unchanged():
    _, env, agents = make()
    learner, obs = agents["adversary"], env.reset()["adversary"]
    before, _ = learner.act(obs, deterministic=True)
    with torch.no_grad():
        for p in learner.actors[0].parameters():
            p.add_(1.0)
    after, _ = learner.act(obs, deterministic=True)
    assert not torch.equal(before[:, 0], after[:, 0])
    assert torch.equal(before[:, 1], after[:, 1])


def test_act_and_value_carry_an_agent_axis():
    _, env, agents = make()
    obs = env.reset()
    for team in TEAMS:
        u, logp = agents[team].act(obs[team])
        assert u.shape == (4, env.n[team], 2) and logp.shape == (4, env.n[team])
        assert agents[team].value(obs[team]).shape == (4, env.n[team])
        assert agents[team].critic(obs[team].flatten(-2)).shape == (4, env.n[team])


def test_per_agent_gae_matches_running_each_agent_alone():
    torch.manual_seed(0)
    reward, values, last = torch.randn(6, 5), torch.randn(6, 5, 2), torch.randn(5, 2)
    done = torch.zeros(6, 5, dtype=torch.bool)
    done[2, 1] = done[5, 3] = True
    team_reward = train_tag.with_agent_axis(reward, values).expand_as(values).contiguous()
    adv, ret = gae(team_reward, values, train_tag.with_agent_axis(done, values), last, 0.99, 0.9)
    for i in range(2):
        adv_i, ret_i = gae(reward, values[..., i], done, last[:, i], 0.99, 0.9)
        torch.testing.assert_close(adv[..., i], adv_i)
        torch.testing.assert_close(ret[..., i], ret_i)


def test_checkpoint_round_trip_gives_identical_actions(tmp_path):
    cfg, env, agents = make()
    path = tmp_path / "final.pt"
    save_checkpoint(path, agents, cfg, frames=0)
    obs = env.reset()
    for team in TEAMS:
        loaded = load_team(path, team, env, "cpu")
        assert loaded.learner_type == "separate_mappo"
        torch.testing.assert_close(loaded.act(obs[team], deterministic=True)[0],
                                   agents[team].act(obs[team], deterministic=True)[0], rtol=0, atol=0)


def test_each_agent_average_reward_moves_toward_its_own_batch_mean():
    _, _, agents = make("avg_reward_mappo")
    learner = agents["good"]
    rewards = torch.stack([torch.full((3, 4), -2.0), torch.full((3, 4), 6.0)], dim=-1)
    learner.update_average_statistics(rewards, torch.zeros(3, 4, 2))
    torch.testing.assert_close(learner.average_reward, torch.tensor([-0.2, 0.6]))


def test_average_value_constraint_shifts_each_agent_target_by_its_own_mean():
    _, _, agents = make("avg_reward_mappo")
    learner = agents["adversary"]
    learner.average_value.copy_(torch.tensor([2.0, -4.0]))
    returns = torch.tensor([1.0, 3.0])
    torch.testing.assert_close(learner.critic_target(0, returns), returns - 0.2)
    torch.testing.assert_close(learner.critic_target(1, returns), returns + 0.4)


def test_avg_reward_checkpoint_restores_both_estimates(tmp_path):
    cfg, env, agents = make("avg_reward_mappo")
    agents["good"].average_reward.copy_(torch.tensor([-1.5, -2.5]))
    agents["good"].average_value.copy_(torch.tensor([0.25, -0.75]))
    path = tmp_path / "final.pt"
    save_checkpoint(path, agents, cfg, frames=0)
    loaded = load_team(path, "good", env, "cpu")
    assert loaded.learner_type == "separate_avg_reward_mappo"
    torch.testing.assert_close(loaded.average_reward, torch.tensor([-1.5, -2.5]))
    torch.testing.assert_close(loaded.average_value, torch.tensor([0.25, -0.75]))


def test_avg_reward_train_smoke_logs_per_agent_diagnostics(tmp_path):
    run_dir = train_tag.main([
        "algo=avg_reward_mappo", "algo.separate_networks=true", "device=cpu", "seed=0", "run.num_envs=8",
        "run.rollout_len=10", "run.total_frames=160", "run.eval_envs=4", "run.eval_every=1",
        "algo.epochs=1", f"run.log_dir={tmp_path}", "run.name=smoke",
    ])
    last = (run_dir / "metrics.jsonl").read_text().splitlines()[-1]
    for key in ("adversary/average_reward", "adversary/agent1/average_reward", "good/agent0/average_value"):
        assert f'"{key}"' in last


def saved_pair(tmp_path, algo, separate):
    cfg = load_config(["env=tag", f"algo={algo}", f"algo.separate_networks={str(separate).lower()}", "device=cpu"])
    env = make_env(cfg["env"], 4, "cpu", 0)
    path = tmp_path / f"{algo}_{'sep' if separate else 'shared'}.pt"
    save_checkpoint(path, build_agents(env, algo, cfg["algo"], "cpu"), cfg, frames=0)
    return path


@pytest.mark.parametrize("algo", ["mappo", "avg_reward_mappo"])
def test_eval_tag_runs_on_separate_checkpoints(tmp_path, algo):
    ckpt = saved_pair(tmp_path, algo, separate=True)
    rows = eval_tag.main(["--adv", str(ckpt), "--modes", "constant", "--deltas", "0", "0.5", "--episodes", "4",
                          "--seeds", "1", "2", "--device", "cpu", "--out", str(tmp_path / "grid.json")])
    assert [r["episodes"] for r in rows] == [4, 4]


def test_eval_tag_runs_shared_predators_against_separate_prey(tmp_path):
    shared, separate = saved_pair(tmp_path, "mappo", False), saved_pair(tmp_path, "avg_reward_mappo", True)
    rows = eval_tag.main(["--adv", str(shared), "--good", str(separate), "--modes", "constant", "--deltas", "0",
                          "--episodes", "2", "--seeds", "1", "--device", "cpu", "--out", str(tmp_path / "mix.json")])
    assert rows[0]["episodes"] == 2


def test_render_tag_writes_a_gif_for_separate_checkpoints(tmp_path):
    ckpt = saved_pair(tmp_path, "mappo", separate=True)
    out = tmp_path / "replay.gif"
    render_tag.render(ckpt, ckpt, "none", 0.0, 10000, 1, 20, 96, out)
    assert out.stat().st_size > 0
    assert len(json.loads(out.with_suffix(".json").read_text())["episode_catches"]) == 1


def test_train_smoke_logs_team_and_per_agent_stats(tmp_path):
    run_dir = train_tag.main([
        "algo=mappo", "algo.separate_networks=true", "device=cpu", "seed=0", "run.num_envs=8",
        "run.rollout_len=10", "run.total_frames=160", "run.eval_envs=4", "run.eval_every=1",
        "algo.epochs=1", f"run.log_dir={tmp_path}", "run.name=smoke",
    ])
    last = (run_dir / "metrics.jsonl").read_text().splitlines()[-1]
    for key in ("adversary/policy/entropy", "adversary/agent1/policy/entropy", "good/agent0/loss/value", "eval/catches"):
        assert f'"{key}"' in last
    assert (run_dir / "checkpoints" / "final.pt").exists()
