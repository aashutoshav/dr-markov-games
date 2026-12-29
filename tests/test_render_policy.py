"""Replay semantics use real physics; native GL is checked separately on desktop."""

import json
from copy import deepcopy

import pytest
import torch
import yaml

import render_policy as rendering
from algos.nature import Nature
from tests.test_eval import assert_same
from utils.robust_training import LEARNERS, make_env


class Recorder:
    def __init__(self, env, settings):
        self.env, self.settings, self.frames = env, settings, []
        self.closed = False

    def draw(self, episode, step, raw_return, force, diagnostics):
        self.frames.append((episode, step, raw_return, force.clone(), diagnostics))

    def close(self):
        self.closed = True


def players(name="mappo", device="cpu"):
    cfg = rendering.load_config([
        f"algo={name}", f"device={device}", "env.kwargs.n_agents=2", "env.max_steps=3",
        "algo.hidden=[16]", "nature.hidden=[16]", "render.episodes=2",
    ], extra_configs=("nature", "render"))
    env = make_env(cfg, 1, 7)
    team = LEARNERS[name](env.obs_dim, env.n_agents, env.act_dim, env.u_range, cfg["algo"], device)
    nature = Nature(env.obs_dim * env.n_agents, env.n_agents, env.act_dim, cfg["nature"], device)
    return cfg, env, team, nature


@pytest.mark.parametrize("name", LEARNERS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_modes_freeze_players_force_matches_step_and_reset_frames(name, device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cfg, env, team, nature = players(name, device)
    cfg["render"]["mode"] = "nature"
    team, nature = rendering.load_models(cfg, {"team": team.state_dict(), "nature": nature.state_dict()})
    before = deepcopy(team.state_dict()), deepcopy(nature.state_dict())

    def forbidden(*args, **kwargs):
        raise AssertionError("replay must never train or query values")

    team.update = team.critic.forward = nature.update = forbidden
    monkeypatch.setattr(torch.optim.Adam, "step", forbidden)
    monkeypatch.setattr(rendering.time, "sleep", lambda _: None)
    for module in (team.actor, team.critic, team.value_norm, nature.actor):
        assert not module.training
        assert all(not p.requires_grad for p in module.parameters())

    baseline = None
    for delta in (0.0, 0.3):
        for mode in ("zero", "fixed", "random", "nature"):
            settings = {**cfg["render"], "mode": mode, "delta": delta}
            recorder = Recorder(env, settings)
            actual_forces, rewards = [], []
            real_step = env.step

            def step(actions, force, **kwargs):
                outcome = real_step(actions, force, **kwargs)
                actual_forces.append(outcome[-1]["disturbance"].clone())
                rewards.append(outcome[1].item())
                return outcome

            with monkeypatch.context() as patch:
                patch.setattr(env, "step", step)
                result = rendering.replay(env, team, nature, settings, recorder, [])
            assert result["total_steps"] == 6
            assert not result["stopped_early"] and result["partial_episode"] is None
            assert [(f[0], f[1]) for f in recorder.frames] == [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)]
            assert recorder.frames[0][2] == recorder.frames[3][2] == 0
            for frame, actual in zip(recorder.frames, actual_forces):
                assert torch.equal(frame[3], actual)
                assert actual.norm(dim=-1).max().item() <= delta + 1e-6
                arrows = rendering.force_arrows([[0, 0], [1, 1]], frame[3][0].tolist(), 0.5)
                if delta == 0 or mode == "zero":
                    assert arrows == []
                else:
                    for (start, end), force in zip(arrows, actual[0].tolist()):
                        assert end == pytest.approx((start[0] + 0.5 * force[0], start[1] + 0.5 * force[1]))
            assert result["episode_returns"] == pytest.approx([sum(rewards[:3]), sum(rewards[3:])])
            if delta == 0:
                if baseline is None:
                    baseline = result["episode_returns"]
                assert result["episode_returns"] == baseline
            # Replaying with a different display scale/window flag cannot alter trajectories.
            repeated = rendering.replay(env, team, nature, {**settings, "force_scale": 9, "show_window": False},
                                        Recorder(env, settings), [])
            assert repeated == result
    assert_same(team.state_dict(), before[0])
    assert_same(nature.state_dict(), before[1])


@pytest.mark.parametrize("stop", [rendering.WindowClosed, KeyboardInterrupt])
def test_partial_episode_on_close_and_interrupt(stop):
    cfg, env, team, nature = players()
    recorder = Recorder(env, cfg["render"])
    draw = recorder.draw

    def close_after_four(*args):
        if len(recorder.frames) == 4:
            raise stop()
        return draw(*args)

    recorder.draw = close_after_four
    result = rendering.replay(env, team, nature, cfg["render"], recorder, [])
    assert result["stopped_early"] and result["total_steps"] == 4
    assert len(result["episode_returns"]) == 1
    assert result["partial_episode"]["steps"] == 1
    assert result["stop_reason"] == ("window_closed" if stop is rendering.WindowClosed else "keyboard_interrupt")


def test_main_loading_sidecar_external_nature_output_and_no_overwrite(tmp_path, monkeypatch):
    cfg, env, team, nature = players("avg_reward_mappo")
    source = tmp_path / "team.pt"
    torch.save(team.state_dict(), source)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    attack_path = tmp_path / "nature.pt"
    torch.save(nature.state_dict(), attack_path)
    original = source.read_bytes(), attack_path.read_bytes()
    recorders = []

    def recorder(*args):
        recorders.append(Recorder(*args))
        return recorders[-1]

    monkeypatch.setattr(rendering, "ReplayRenderer", recorder)
    monkeypatch.setattr(rendering.time, "sleep", lambda _: None)
    args = [f"render.team_checkpoint={source}", f"render.nature_checkpoint={attack_path}",
            "render.mode=nature", "render.episodes=2", f"run.log_dir={tmp_path}", "run.name=replay"]
    directory = rendering.main(args)
    report = json.loads((directory / "replay.json").read_text())
    saved_cfg = yaml.safe_load((directory / "config.yaml").read_text())
    assert saved_cfg["device"] == "cpu" and saved_cfg["run"]["num_envs"] == saved_cfg["run"]["eval_envs"] == 1
    assert report["total_steps"] == 6 and report["nature_source"] == "external" and report["num_envs"] == 1
    assert report["environment"]["kwargs"]["n_agents"] == 2
    assert recorders[-1].closed
    assert (source.read_bytes(), attack_path.read_bytes()) == original
    with pytest.raises(FileExistsError):
        rendering.main(args)
    with pytest.raises(ValueError, match="needs embedded Nature"):
        rendering.load_models({**cfg, "render": {**cfg["render"], "mode": "nature"}}, team.state_dict())
    with pytest.raises(ValueError, match="dimensions"):
        state = nature.state_dict()
        state["dimensions"]["n_agents"] = 99
        rendering.load_models({**cfg, "render": {**cfg["render"], "mode": "nature"}},
                              {"team": team.state_dict(), "nature": state})
    # Explicit environment overrides take precedence over the saved sidecar.
    settings = rendering.load_config(["env.max_steps=5"], extra_configs=("render",))
    rendering.restore_environment(settings, {}, source, ["env.max_steps=5"])
    assert settings["env"]["max_steps"] == 5 and settings["env"]["kwargs"]["n_agents"] == 2
