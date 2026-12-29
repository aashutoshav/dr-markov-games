"""Summarize the 40M-frame Simple Tag runs (SPEC.md): curves, final table, diagnostics, GIFs.

    uv run --with matplotlib --with scipy python scripts/summarize_tag_separate.py --runs runs --out results/tag_team

Reads runs/<prefix>_<algo>_none_s<seed>/{config.yaml, metrics.jsonl, eval_grid.json, checkpoints/final.pt} and
runs/videos/<algo>_none_test-none.gif. Curves use finished runs when any exist, else the runs so far,
and stop at the frames every included seed reached.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml

ALGOS = {"mappo": "MAPPO", "avg_reward_mappo": "Avg-reward MAPPO"}
COLORS = {"mappo": "#2a6fdb", "avg_reward_mappo": "#e07b39"}
CURVES = [("eval/catches", "Eval catches / episode"), ("eval/adversary_return", "Eval predator return"),
          ("eval/good_return", "Eval prey return"), ("adversary/policy/entropy", "Predator policy entropy"),
          ("good/policy/entropy", "Prey policy entropy")]
TEAMS = {"adversary": "Predator", "good": "Prey"}


def find_runs(runs: Path, prefix: str) -> dict[str, dict[int, Path]]:
    found = {}
    for algo in ALGOS:
        dirs = sorted(runs.glob(f"{prefix}_{algo}_none_s*"))
        found[algo] = {int(p.name.rsplit("_s", 1)[1]): p for p in dirs if (p / "metrics.jsonl").exists()}
    return found


def finished(seeds: dict[int, Path]) -> list[Path]:
    return [run for run in seeds.values() if (run / "checkpoints" / "final.pt").exists()]


def metrics(run: Path) -> list[dict]:
    return [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]


def fmt(values) -> str:
    values = [v for v in values if v is not None]
    if not values:
        return "—"
    return f"{np.mean(values):.2f} ± {np.std(values, ddof=1) if len(values) > 1 else 0:.2f}"


def network_design(found) -> str:
    run = next((r for seeds in found.values() for r in seeds.values()), None)
    separate = run is not None and yaml.safe_load((run / "config.yaml").read_text())["algo"].get("separate_networks")
    return "one actor and critic per agent" if separate else "one actor and critic per team, shared by teammates"


def curves(found, out: Path, design: str) -> dict[str, float]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(CURVES), figsize=(4.2 * len(CURVES), 3.6))
    csv, reached = ["algo,metric,frames_M,mean,std,n_seeds"], {}
    for algo, label in ALGOS.items():
        rows = [metrics(run) for run in (finished(found[algo]) or found[algo].values())]
        if not rows:
            continue
        reached[algo] = min(r[-1]["frames"] for r in rows) / 1e6
        for ax, (key, title) in zip(axes, CURVES):
            series = [[(r["frames"], r[key]) for r in run if key in r] for run in rows]
            n = min(len(s) for s in series)
            if n == 0:
                continue
            frames = np.array([f for f, _ in series[0][:n]]) / 1e6
            values = np.array([[v for _, v in s[:n]] for s in series])
            mean, std = values.mean(0), values.std(0)
            ax.plot(frames, mean, color=COLORS[algo], label=f"{label} (n={len(series)})")
            ax.fill_between(frames, mean - std, mean + std, color=COLORS[algo], alpha=0.2)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("frames (M)")
            csv += [f"{algo},{key},{f:.3f},{m:.4f},{s:.4f},{len(series)}" for f, m, s in zip(frames, mean, std)]
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Simple Tag 2v2, {design}, no wind (mean ± std over training seeds)")
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=130)
    plt.close(fig)
    (out / "curves.csv").write_text("\n".join(csv) + "\n")
    return reached


def final_table(found) -> list[str]:
    finals = {}
    for algo, seeds in found.items():
        for seed, run in seeds.items():
            if (run / "eval_grid.json").exists():
                rows = json.loads((run / "eval_grid.json").read_text())["rows"]
                finals.setdefault(algo, {})[seed] = next(r for r in rows if r["delta"] == 0)
    if not finals:
        return ["No final evaluations yet.", ""]
    first = next(iter(next(iter(finals.values())).values()))
    lines = [f"Final deterministic evaluation, no wind: {first['episodes']} episodes per run over "
             f"{len(first['catches_seed_means'])} eval seeds. "
             "Mean ± std across training seeds; higher catches means the predators win more.", "",
             "| Algorithm | n | Catches / episode | Median catches | Predator return | Prey return |",
             "|---|---|---:|---:|---:|---:|"]
    for algo, label in ALGOS.items():
        seeds = finals.get(algo, {})
        if seeds:
            catches = [r["catches_mean"] for r in seeds.values()]
            lines.append(f"| {label} | {len(seeds)} | {fmt(catches)} | {np.median(catches):.2f} | "
                         f"{fmt(r['adversary_return_mean'] for r in seeds.values())} | "
                         f"{fmt(r['good_return_mean'] for r in seeds.values())} |")
    a, b = ([r["catches_mean"] for r in finals.get(algo, {}).values()] for algo in ALGOS)
    if len(a) > 1 and len(b) > 1:
        from scipy import stats

        t, p = stats.ttest_ind(a, b, equal_var=False)
        lines += ["", f"Welch's t-test on per-seed catches, MAPPO vs Avg-reward MAPPO: t = {t:.2f}, p = {p:.3f}."]
    return lines + [""]


def diagnostics(found) -> list[str]:
    gains, values, rewards = {}, {}, {}
    for run in found["avg_reward_mappo"].values():
        ckpt = run / "checkpoints" / "final.pt"
        if not ckpt.exists():
            continue
        state, last = torch.load(ckpt, map_location="cpu", weights_only=False), metrics(run)[-1]
        for team in TEAMS:
            g = torch.atleast_1d(state[team]["average_reward"]).tolist()
            v = torch.atleast_1d(state[team]["average_value"]).tolist()
            for i in range(len(g)):
                key = (team, i if len(g) > 1 else None)
                gains.setdefault(key, []).append(g[i])
                values.setdefault(key, []).append(v[i])
            rewards.setdefault(team, []).append(last[f"{team}/reward_per_step"])
    if not gains:
        return []
    lines = ["## Average-reward diagnostics", "",
             "Final gain estimate ĝ and running mean value v̄, against the team's reward per step in the last batch. "
             "Mean ± std across training seeds.", "",
             "| Learner | ĝ | Team reward / step | v̄ |", "|---|---:|---:|---:|"]
    for (team, i), g in gains.items():
        name = TEAMS[team] if i is None else f"{TEAMS[team]} {i}"
        lines.append(f"| {name} | {fmt(g)} | {fmt(rewards[team])} | {fmt(values[(team, i)])} |")
    return lines + [""]


def replays(runs: Path, out: Path, gif_dir: Path) -> list[str]:
    rel = lambda p: Path(os.path.relpath(p, out)).as_posix()
    lines = []
    for algo, label in ALGOS.items():
        src = runs / "videos" / f"{algo}_none_test-none.gif"
        if not src.exists():
            continue
        gif_dir.mkdir(parents=True, exist_ok=True)
        dst = shutil.copy2(src, gif_dir / src.name)
        meta = src.with_suffix(".json")
        catches = ", ".join(f"{c:g}" for c in json.loads(meta.read_text())["episode_catches"]) if meta.exists() else "—"
        lines.append(f"| {label} | {catches} | <img src=\"{rel(dst)}\" width=\"260\"> |")
    if not lines:
        return []
    return ["## Replays", "", "Seed-0 pair, 2 episodes, eval seed 10000, no wind. Red = predators, green = prey.", "",
            "| Algorithm | Catches per episode | Replay |", "|---|---|---|", *lines, ""]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--prefix", default="tag_team")
    p.add_argument("--out", default="results/tag_team")
    p.add_argument("--gifs", default="docs/assets/tag_team")
    a = p.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    found = find_runs(runs, a.prefix)
    design = network_design(found)
    reached = curves(found, out, design)
    progress = ", ".join(f"{ALGOS[k]} {v:.1f}M" for k, v in reached.items())
    done = ", ".join(f"{label} {len(finished(found[algo]))}" for algo, label in ALGOS.items())
    lines = ["# Simple Tag Steps 1–2 at 40M frames", "",
             f"2 predators vs 2 prey; {design}; team-mean rewards; Step 1 training settings; 40M frames per run. "
             f"Finished runs: {done}. Curves reach {progress or 'no frames yet'}.", "",
             "## Final evaluation", "", *final_table(found), *diagnostics(found),
             "## Training curves", "", "![curves](curves.png)", "", *replays(runs, out, Path(a.gifs))]
    (out / "RESULTS.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
