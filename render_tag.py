"""Headless GIF replay of a frozen Simple Tag pair, with wind arrows (Pillow only).

Usage:
    uv run python render_tag.py --adv runs/RUN/checkpoints/final.pt --mode none --out replay.gif
    uv run python render_tag.py --adv runs/DR/checkpoints/final.pt --good runs/NOM/checkpoints/final.pt \
        --mode constant --delta 0.5 --episodes 2 --out cross.gif
    uv run python render_tag.py --adv runs/NATURE/checkpoints/final.pt \
        --mode nature --delta 0.3 --episodes 2 --out nature.gif

Red = predators (adversaries), green = prey, grey = landmarks, dashed square =
arena bound. Black arrows show the executed external force, drawn with length
proportional to force / u_max_i (so a full-delta arrow looks the same on both
teams). Uses deterministic (mean) actions for both teams. No OpenGL needed.
Nature mode samples the saved Nature policy; --nature selects a separate attacker.
"""

import argparse
import json
from pathlib import Path

import torch
import yaml
from PIL import Image, ImageDraw

from algos.nature import Nature
from envs.tag_env import TEAMS
from utils.tag import load_team, make_env

DEFAULT_ENV = Path(__file__).resolve().parent / "configs" / "env" / "tag.yaml"
RED, GREEN, GREY = (214, 69, 65), (60, 170, 90), (150, 150, 150)


def draw_frame(env, force, size, title, catches, step):
    world = env.env.world
    bound = env.env.scenario.bound
    half = bound + 0.25
    scale = size / (2 * half)

    def px(p):
        return ((p[0] + half) * scale, (half - p[1]) * scale)

    img = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(img)
    x0, y0 = px((-bound, bound))
    x1, y1 = px((bound, -bound))
    for i in range(int(x0), int(x1), 12):
        d.line([(i, y0), (i + 6, y0)], fill=(120, 120, 120))
        d.line([(i, y1), (i + 6, y1)], fill=(120, 120, 120))
    for j in range(int(y0), int(y1), 12):
        d.line([(x0, j), (x0, j + 6)], fill=(120, 120, 120))
        d.line([(x1, j), (x1, j + 6)], fill=(120, 120, 120))

    def circle(pos, radius, color):
        cx, cy = px(pos)
        r = radius * scale
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color, outline=(40, 40, 40))

    for lm in world.landmarks:
        circle(lm.state.pos[0].tolist(), lm.shape.radius, GREY)
    for i, agent in enumerate(world.agents):
        pos = agent.state.pos[0].tolist()
        circle(pos, agent.shape.radius, RED if agent.adversary else GREEN)
        f = (force[0, i] / env.u_max[i]).tolist()
        if abs(f[0]) + abs(f[1]) > 1e-6:
            end = (pos[0] + 0.4 * f[0], pos[1] + 0.4 * f[1])
            a, b = px(pos), px(end)
            d.line([a, b], fill=(0, 0, 0), width=3)
            d.ellipse([b[0] - 3, b[1] - 3, b[0] + 3, b[1] + 3], fill=(0, 0, 0))
    d.text((8, 6), f"{title}   step {step:3d}   catches {catches:4.0f}", fill=(0, 0, 0))
    return img


@torch.no_grad()
def render(adv_ckpt, good_ckpt, mode, delta, seed, episodes, fps, size, out, *, nature_ckpt=None):
    env_cfg = yaml.safe_load(DEFAULT_ENV.read_text())
    saved = torch.load(adv_ckpt, map_location="cpu", weights_only=True).get("config", {})
    if "env" in saved:
        env_cfg["max_steps"], env_cfg["kwargs"] = saved["env"]["max_steps"], saved["env"]["kwargs"]
    env = make_env(env_cfg, 1, "cpu", seed, wind="none" if delta == 0 or mode == "nature" else mode, delta=delta)
    # Network construction must not change the initial layouts across wind modes.
    with torch.random.fork_rng(devices=[]):
        agents = {"adversary": load_team(adv_ckpt, "adversary", env, "cpu"), "good": load_team(good_ckpt, "good", env, "cpu")}
        nature = None
        if mode == "nature":
            nature_ckpt = nature_ckpt or adv_ckpt
            state = torch.load(nature_ckpt, map_location="cpu", weights_only=True)["nature"]
            nature = Nature(**state["dimensions"], cfg=state["config"], device="cpu")
            nature.actor.load_state_dict(state["actor"], strict=True)
    nature_seed = seed + 1_000_000
    generator = torch.Generator().manual_seed(nature_seed)
    title = f"wind={mode} delta={delta}"
    frames, ep_catches, layouts = [], [], []
    obs = env.reset()
    for _ in range(episodes):
        catches = 0.0
        layouts.append({entity.name: entity.state.pos[0].tolist() for entity in env.env.world.entities})
        frames.append(draw_frame(env, torch.zeros(1, env.n_agents, 2), size, title, catches, 0))
        for step in range(1, env.max_steps + 1):
            actions = {t: agents[t].env_action(agents[t].act(obs[t], deterministic=True)[0]) for t in TEAMS}
            if nature is None:
                obs, _, _, truncated, info = env.step(actions)
            else:
                state = torch.cat([obs[t].flatten(-2) for t in TEAMS], dim=-1)
                disturbance, _ = nature.act(state, generator=generator)
                obs, _, _, truncated, info = env.step(actions, disturbance, delta=delta)
            catches += info["catches"].item()
            if not truncated.any():  # after the last step VMAS has already reset the world
                frames.append(draw_frame(env, info["disturbance"], size, title, catches, step))
        ep_catches.append(catches)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
    meta = {"adversary_checkpoint": str(adv_ckpt), "good_checkpoint": str(good_ckpt), "mode": mode,
            "delta": delta, "seed": seed, "episode_catches": ep_catches,
            "nature_checkpoint": str(nature_ckpt) if nature is not None else None,
            "team_actions": "deterministic", "nature_actions": "sampled" if nature is not None else None,
            "nature_seed": nature_seed if nature is not None else None, "initial_layouts": layouts}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}  catches per episode {ep_catches}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adv", required=True)
    p.add_argument("--good")
    p.add_argument("--nature", help="Nature checkpoint (defaults to --adv in nature mode)")
    p.add_argument("--mode", default="none", choices=["none", "constant", "boundary", "noise", "nature"])
    p.add_argument("--delta", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=10000)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--size", type=int, default=480)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    render(a.adv, a.good or a.adv, a.mode, 0.0 if a.mode == "none" else a.delta, a.seed, a.episodes, a.fps, a.size, a.out,
           nature_ckpt=a.nature)


if __name__ == "__main__":
    main()
