"""Replay a frozen Spread team with actual external-force overlays.

Usage (run from the repository root; replace TEAM_RUN / ROBUST_RUN):
    uv run python render_policy.py render.team_checkpoint=runs/TEAM_RUN/checkpoints/final.pt render.mode=zero
    uv run python render_policy.py render.team_checkpoint=runs/ROBUST_RUN/checkpoints/final.pt render.mode=nature
    uv run python render_policy.py render.team_checkpoint=runs/TEAM_RUN/checkpoints/final.pt render.mode=fixed render.show_window=false render.save_gif=true run.name=render_fixed_d05
    uv run python render_policy.py render.team_checkpoint=runs/TEAM_RUN/checkpoints/final.pt render.mode=random render.random_mode=circle render.delta=0.3 render.episodes=2 render.save_gif=true

Configuration:
    Always loads configs/base.yaml, configs/algo/<algo>.yaml,
    configs/env/<env>.yaml and the fixed configs/render.yaml. Group selectors
    default to algo=mappo env=spread. Dotted key=value arguments override
    existing fields; quote YAML lists. render=... is not a file selector.
    Team type (MAPPO/average-reward MAPPO), weights, normalization and learner
    settings come from the checkpoint; algo.* does not reconfigure the frozen
    team. Nature uses saved settings; configs/nature.yaml is not read.
    Saved env settings (embedded config or adjacent config.yaml) are restored
    unless env=... is explicit; env.* overrides take precedence. Requires
    episodic Simple Spread matching the saved team's dimensions/control ranges.
    Defaults to CPU unless device=... is explicit. Always replays one env;
    run.num_envs / run.eval_envs are set to 1, and training budgets are unused.

Parameters (render.*; defaults are in configs/render.yaml):
    team_checkpoint: required baseline or robust team checkpoint.
    nature_checkpoint: optional robust/BR/standalone Nature, used in nature
        mode; null uses embedded Nature. Missing Nature weights are an error
        in nature mode.
    mode: zero (no force), fixed (constant wind), random or nature.
    delta: nonnegative per-agent L2 limit on executed external forces.
    seed: replay RNG seed, independent of the top-level training seed.
    episodes: positive number of complete episodes to replay.
    fps: positive playback rate; controls pacing/GIF timing, never physics.
    team_deterministic: true uses mean team actions; false samples them.
    nature_deterministic: true projects Nature's mean; false samples it.
    random_mode: disk or circle; new force per agent at every step.
    fixed_direction: finite nonzero 2D wind direction; normalized, scaled to
        delta and held across agents, steps and episode resets.
    show_window: show the native VMAS window. Close it or press Ctrl+C to stop.
    save_gif: capture replay.gif; can be true while viewing or in hidden mode.
        At least one of show_window/save_gif must be true.
    show_forces: draw red arrows for the actual projected external forces
        before executing the displayed step. Nature also displays mean mu
        norm and sigma (standard deviation).
    force_scale: positive world-coordinate multiplier for arrow lengths only;
        no per-frame normalization and no effect on applied force.
    run.log_dir / run.name: output location; null generates a replay name.

Outputs and rendering notes:
    Creates a new runs/<name>/ with config.yaml, replay.json and optional
    replay.gif; existing directories are rejected. Episode returns include
    complete episodes only; interrupted partial episodes are separate.
    GIF delays are rounded to the format's 10 ms resolution (20 fps = 50 ms).
    Text uses Pillow to avoid a pyglet Windows font-backend error. Hidden
    export still needs working OpenGL; try visible-window recording if needed.
    Use eval.py for formal performance comparisons.
"""

import json
import math
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import torch
import yaml

from algos.nature import Nature
from envs.disturbances import (
    fixed_wind, project_disturbance, sample_uniform_circle, sample_uniform_disk,
    zero_disturbance,
)
from utils.config import load_config, restore_environment
from utils.robust_training import isolated_evaluation_rng, load_team, make_env


def validate_config(cfg):
    settings = cfg["render"]
    if not settings["team_checkpoint"]:
        raise ValueError("render.team_checkpoint is required")
    if settings["mode"] not in ("zero", "fixed", "random", "nature"):
        raise ValueError("render.mode must be zero, fixed, random or nature")
    for key, value in {"render.episodes": settings["episodes"], "env.max_steps": cfg["env"]["max_steps"]}.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("delta", "fps", "force_scale"):
        value = settings[key]
        if (type(value) not in (int, float) or not math.isfinite(value)
                or (value < 0 if key == "delta" else value <= 0)):
            raise ValueError(f"render.{key} must be finite and {'nonnegative' if key == 'delta' else 'positive'}")
    if type(settings["seed"]) is not int or not 0 <= settings["seed"] < 2**32:
        raise ValueError("render.seed must be an integer in [0, 2**32)")
    for key in ("team_deterministic", "nature_deterministic", "show_window", "save_gif", "show_forces"):
        if type(settings[key]) is not bool:
            raise ValueError(f"render.{key} must be true or false")
    if not settings["show_window"] and not settings["save_gif"]:
        raise ValueError("enable render.show_window or render.save_gif")
    if settings["random_mode"] not in ("disk", "circle"):
        raise ValueError("render.random_mode must be disk or circle")
    direction = settings["fixed_direction"]
    if (not isinstance(direction, list) or len(direction) != 2
            or not all(type(v) in (int, float) and math.isfinite(v) for v in direction)
            or not any(direction)):
        raise ValueError("render.fixed_direction must be a finite nonzero 2D direction")


def load_models(cfg, source):
    """Reconstruct saved players only, including their frozen normalizers/EMA."""
    team = load_team(source, cfg["device"])
    for module in (team.actor, team.critic, team.value_norm):
        module.eval().requires_grad_(False)
    nature = None
    settings = cfg["render"]
    if settings["mode"] == "nature":
        path = settings["nature_checkpoint"]
        attack_source = torch.load(path, map_location=cfg["device"], weights_only=True) if path else source
        state = attack_source if attack_source.get("learner_type") == "nature" else attack_source.get("nature")
        if state is None:
            raise ValueError("nature mode needs embedded Nature or render.nature_checkpoint containing saved Nature weights")
        expected = {"state_dim": team.n_agents * team.obs_dim, "n_agents": team.n_agents, "act_dim": team.act_dim}
        if state["dimensions"] != expected:
            raise ValueError("Nature observation/action dimensions do not match the team")
        nature = Nature(**state["dimensions"], cfg=state["config"], device=cfg["device"])
        nature.load_state_dict(state)
        nature.actor.eval().requires_grad_(False)
    return team, nature


@torch.no_grad()
def choose_force(env, obs, nature, settings, generator, wind):
    """Return the environment input and its projected display force for s_t."""
    mode, delta = settings["mode"], settings["delta"]
    diagnostics = {}
    if mode == "zero":
        force = zero_disturbance(1, env.n_agents, device=env.device)
    elif mode == "fixed":
        force = wind
    elif mode == "random":
        sampler = sample_uniform_disk if settings["random_mode"] == "disk" else sample_uniform_circle
        force = sampler(1, env.n_agents, delta, device=env.device, generator=generator)
    else:
        force, _ = nature.act(obs.flatten(-2), deterministic=settings["nature_deterministic"], generator=generator)
        dist = nature.actor(obs.flatten(-2))
        diagnostics = {"mu_norm_mean": dist.loc.norm(dim=-1).mean().item(), "sigma_mean": dist.scale.mean().item()}
    # Reuse exactly the environment's projection, including float32 conversion.
    applied = project_disturbance(force, delta)
    if applied.dtype != torch.float32:
        applied = project_disturbance(applied.float(), delta)
    return force, applied, diagnostics


def force_arrows(positions, forces, scale):
    """World-coordinate shafts; fixed scale, with no per-frame normalization."""
    return [(tuple(pos), (pos[0] + scale * force[0], pos[1] + scale * force[1]))
            for pos, force in zip(positions, forces) if any(component != 0 for component in force)]


class WindowClosed(Exception):
    pass


class ReplayRenderer:
    """Add temporary drawing to VMAS without touching physical world state."""

    def __init__(self, env, settings):
        self.env, self.settings = env.env, settings
        self.original_extra_render = self.env.scenario.extra_render
        self.env.scenario.extra_render = self.extra_render
        self.frame = None
        self.closed = False
        self.hooked = False
        self.labels = {}

    def text(self, key, text, x, y, font_size=11):
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        from vmas.simulator import rendering

        # Pyglet 1.5's Windows GDI+ font backend raises a ctypes signed/unsigned
        # pointer error on this machine. Rasterize only text with Pillow; retain
        # VMAS's screen-space TextLine handling and native scene/force geometry.
        if key not in self.labels or self.labels[key][0] != text:
            class PillowText(rendering.TextLine):
                def __init__(self, bitmap):
                    rendering.Geom.__init__(self)
                    self.bitmap = bitmap

                def render1(self):
                    self.bitmap.render()

            font = ImageFont.load_default(size=round(font_size * 4 / 3))
            box = font.getbbox(text)
            bitmap = Image.new("RGBA", (box[2] + 6, box[3] - box[1] + 6), (255, 255, 255, 235))
            ImageDraw.Draw(bitmap).text((3, 3 - box[1]), text, font=font, fill=(20, 25, 30, 255))
            # VMAS ImageData uses a positive (bottom-up) pixel pitch.
            geom = PillowText(rendering.Image(np.asarray(bitmap)[::-1], x=0, y=0, scale=1))
            if key in self.labels:
                self.labels[key][1].bitmap.sprite.delete()
            self.labels[key] = (text, geom)
        geom = self.labels[key][1]
        geom.bitmap.sprite.update(x=x, y=y)
        return geom

    def extra_render(self, env_index):
        from vmas.simulator.rendering import Geom, Line, TextLine

        viewer = self.env.viewer
        if not self.hooked:
            # VMAS 1.5.2 has no isopen flag. Handle the actual native close event
            # before Viewer.render tries to draw into a destroyed GL context.
            def on_close():
                self.closed = True
                raise WindowClosed()

            viewer.window.on_close = on_close
            self.hooked = True
        episode, step, raw_return, forces, diagnostics = self.frame
        positions = [agent.state.pos[env_index].detach().cpu().tolist() for agent in self.env.agents]
        geoms = list(self.original_extra_render(env_index))
        arrows = []
        if self.settings["show_forces"]:
            for start, end in force_arrows(positions, forces, self.settings["force_scale"]):
                dx, dy = end[0] - start[0], end[1] - start[1]
                length = math.hypot(dx, dy)
                head = min(0.07, length * 0.3)
                ux, uy = dx / length, dy / length
                for a, b in [(start, end), (end, (end[0] - head * ux + head * 0.5 * uy,
                                                 end[1] - head * uy - head * 0.5 * ux)),
                             (end, (end[0] - head * ux - head * 0.5 * uy,
                                    end[1] - head * uy + head * 0.5 * ux))]:
                    line = Line(a, b, width=3)
                    line.set_color(0.85, 0.12, 0.15)
                    arrows.append(line)
        if arrows:
            class ArrowOverlay(TextLine):
                def __init__(self):
                    Geom.__init__(self)

                def render1(self):
                    viewer.transform.enable()
                    try:
                        for arrow in arrows:
                            arrow.render()
                    finally:
                        viewer.transform.disable()

            # TextLine is VMAS's draw-after-scene hook. Keep short arrows visible
            # on top of agent bodies, using world coordinates for their scale.
            geoms.append(ArrowOverlay())
        left, right, bottom, top = viewer.bounds.detach().cpu().tolist()
        for index, pos in enumerate(positions):
            x = (pos[0] - left) / (right - left) * viewer.width + 9
            y = (pos[1] - bottom) / (top - bottom) * viewer.height + 9
            geoms.append(self.text(f"agent{index}", f"A{index}", x, y, 12))
        lines = [
            f"{self.settings['mode']} | delta={self.settings['delta']:g} | episode {episode}/{self.settings['episodes']}",
            f"Step {step} (before action) | raw return so far: {raw_return:.3f}",
            "Agents: large blue circles A0... | Landmarks: small dark circles",
            (f"Red arrows: force applied THIS step | length = {self.settings['force_scale']:g} x force norm"
             if self.settings["show_forces"] else "Force arrows hidden"),
        ]
        if diagnostics:
            lines.append(f"Nature: mean ||mu||={diagnostics['mu_norm_mean']:.3f} | mean sigma (std)={diagnostics['sigma_mean']:.3f}")
        for index, line in enumerate(lines):
            geoms.append(self.text(f"header{index}", line, 12, viewer.height - 24 - 20 * index))
        return geoms

    def draw(self, episode, step, raw_return, force, diagnostics):
        if self.closed:
            raise WindowClosed()
        self.frame = (episode, step, raw_return, force[0].detach().cpu().tolist(), diagnostics)
        try:
            # Keep one visible/headless choice for the viewer's whole lifetime.
            return self.env.render(mode="rgb_array" if self.settings["save_gif"] else "human",
                                   visualize_when_rgb=self.settings["show_window"])
        except (WindowClosed, KeyboardInterrupt):
            raise
        except Exception as error:
            raise RuntimeError(
                f"VMAS rendering failed ({type(error).__name__}: {error}). "
                "For hidden GIF failures try render.show_window=true render.save_gif=true. "
                "If a visible window also fails, run in a local desktop session with a working OpenGL driver."
            ) from error

    def close(self):
        self.env.scenario.extra_render = self.original_extra_render
        if self.env.viewer is not None:
            for _, geom in self.labels.values():
                geom.bitmap.sprite.delete()
            self.env.viewer.close()


@torch.no_grad()
def replay(env, team, nature, settings, renderer, frames, *, result=None):
    """Render s_t and its next force, then step; never render an old force on reset."""
    seed = settings["seed"]
    torch.manual_seed(seed)
    env.env.seed(seed)
    obs = env.reset()
    generator = torch.Generator(device=env.device).manual_seed((seed + 1_000_003) % 2**32)
    wind = fixed_wind(1, env.n_agents, settings["delta"], settings["fixed_direction"], device=env.device)
    if result is None:
        result = {}
    result.update(episode_returns=[], total_steps=0, stopped_early=False,
                  stop_reason="completed", partial_episode=None)
    step, raw_return = 1, 0.0
    try:
        while len(result["episode_returns"]) < settings["episodes"]:
            started = time.perf_counter()
            u, _ = team.act(obs, deterministic=settings["team_deterministic"])
            force, applied, diagnostics = choose_force(env, obs, nature, settings, generator, wind)
            rgb = renderer.draw(len(result["episode_returns"]) + 1, step, raw_return, applied, diagnostics)
            if settings["save_gif"]:
                from PIL import Image

                frames.append(Image.fromarray(rgb).convert("P", palette=Image.Palette.ADAPTIVE))
            obs, reward, terminated, truncated, info = env.step(team.env_action(u), force, delta=settings["delta"])
            if not torch.equal(applied, info["disturbance"]):
                raise RuntimeError("displayed force differs from the environment's actual disturbance")
            result["total_steps"] += 1
            raw_return += reward.item()
            if (terminated | truncated).item():
                completed_return = info["episode_return"].item()
                result["episode_returns"].append(completed_return)
                print(f"Episode {len(result['episode_returns'])}: return={completed_return:.6f}, steps={step}", flush=True)
                raw_return, step = 0.0, 1
            else:
                step += 1
            if settings["show_window"]:
                time.sleep(max(0.0, 1 / settings["fps"] - (time.perf_counter() - started)))
    except (WindowClosed, KeyboardInterrupt) as error:
        result["stopped_early"] = True
        result["stop_reason"] = "window_closed" if isinstance(error, WindowClosed) else "keyboard_interrupt"
    finally:
        if step > 1:
            result["partial_episode"] = {"episode": len(result["episode_returns"]) + 1,
                                         "steps": step - 1, "raw_return": raw_return}
    return result


def save_gif(frames, path, fps):
    if frames:
        # GIF timing has 10 ms resolution. Avoid silently producing zero-delay frames.
        duration = max(10, round(100 / fps) * 10)
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=duration,
                       loop=0, optimize=False, disposal=2)
        return duration
    return None


def main(args: list[str]) -> Path:
    cfg = load_config(args, extra_configs=("render",))
    if not any(arg.partition("=")[0] == "device" for arg in args):
        cfg["device"] = "cpu"
    if torch.device(cfg["device"]).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; choose device=cpu")
    settings = cfg["render"]
    if not settings["team_checkpoint"]:
        raise ValueError("render.team_checkpoint is required")
    checkpoint_path = Path(settings["team_checkpoint"])
    source = torch.load(checkpoint_path, map_location=cfg["device"], weights_only=True)
    restore_environment(cfg, source, checkpoint_path, args)
    validate_config(cfg)
    with isolated_evaluation_rng():
        team, nature = load_models(cfg, source)
        cfg["algo"] = deepcopy(team.cfg)
        cfg["run"]["num_envs"] = cfg["run"]["eval_envs"] = 1
        env = make_env(cfg, 1, settings["seed"])
        if (not env._supports_disturbance or team.n_agents != env.n_agents
                or team.obs_dim != env.obs_dim or team.act_dim != env.act_dim
                or not torch.equal(team.u_range, env.u_range)):
            raise ValueError("replay requires Simple Spread matching saved team dimensions and control range")
        name = cfg["run"]["name"] or f"render_{team.learner_type}_{settings['mode']}_{datetime.now():%Y%m%d-%H%M%S-%f}"
        run_dir = Path(cfg["run"]["log_dir"]) / name
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        renderer, frames = ReplayRenderer(env, settings), []
        report = {
            "team_algorithm": team.learner_type, "team_checkpoint": str(checkpoint_path.resolve()),
            "nature_checkpoint": str(Path(settings["nature_checkpoint"]).resolve()) if nature and settings["nature_checkpoint"] else None,
            "nature_source": ("external" if settings["nature_checkpoint"] else "embedded") if nature else None,
            "mode": settings["mode"], "seed": settings["seed"], "delta": settings["delta"],
            "settings": deepcopy(settings), "environment": deepcopy(cfg["env"]), "num_envs": 1,
            "attack_rng": "dedicated_generator_independent_of_environment_resets",
            "frame_timing": "pre_step_state_and_force_to_be_applied; return_so_far_excludes_this_step",
            "training_frames": 0,
        }
        try:
            replay(env, team, nature, settings, renderer, frames, result=report)
        except BaseException as error:
            report.update(error=f"{type(error).__name__}: {error}", stopped_early=True, stop_reason="error")
            raise
        finally:
            try:
                renderer.close()
            finally:
                report["gif_frame_duration_ms"] = save_gif(frames, run_dir / "replay.gif", settings["fps"])
                report["gif_frames_captured"] = len(frames)
                (run_dir / "replay.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
                for frame in frames:
                    frame.close()
        print(f"Saved replay to {run_dir}", flush=True)
        return run_dir


if __name__ == "__main__":
    main(sys.argv[1:])
