"""Aggregate the Simple Tag Step 3 sweep: training curves, test-grid tables, Gate 0, cross-play.

    uv run --with matplotlib python scripts/summarize_tag.py --runs runs --out results/tag_step3

Expects runs/tag_<algo>_<wind>_s<seed>/{metrics.jsonl,eval_grid.json} and optionally
runs/crossplay/*.json. Metric: catches per 100-step episode (touching predator-prey
pairs summed over steps); higher = predators better, lower = prey better.
All "±" are std across training seeds of per-seed means.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

ALGOS = {"mappo": "MAPPO", "avg_reward_mappo": "Avg-reward MAPPO"}
WINDS = ["none", "constant", "boundary", "noise"]
COLORS = {"none": "#2a6fdb", "constant": "#e07b39", "boundary": "#3aa655", "noise": "#9b59b6"}


def load_metrics(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return rows


def curves(runs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [("eval/catches", "Eval catches / episode (own training wind)"),
            ("adversary/policy/entropy", "Predator policy entropy"),
            ("good/policy/entropy", "Prey policy entropy")]
    csv_rows = []
    for algo, label in ALGOS.items():
        fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 3.8))
        for wind in WINDS:
            seeds = sorted(runs.glob(f"tag_{algo}_{wind}_s*/metrics.jsonl"))
            if not seeds:
                continue
            for ax, (key, title) in zip(axes, keys):
                series = []
                for s in seeds:
                    pts = [(r["frames"], r[key]) for r in load_metrics(s) if key in r]
                    series.append(pts)
                n = min(len(p) for p in series)
                frames = np.array([p[0] for p in series[0][:n]]) / 1e6
                values = np.array([[v for _, v in p[:n]] for p in series])
                mean, std = values.mean(0), values.std(0)
                ax.plot(frames, mean, color=COLORS[wind], label=f"{wind} (n={len(series)})")
                ax.fill_between(frames, mean - std, mean + std, color=COLORS[wind], alpha=0.2)
                ax.set_title(title, fontsize=10)
                ax.set_xlabel("frames (M)")
                if key == "eval/catches":
                    for f, m, sd in zip(frames, mean, std):
                        csv_rows.append(f"{algo},{wind},{f:.3f},{m:.4f},{sd:.4f},{len(series)}")
        axes[0].legend(fontsize=8)
        fig.suptitle(f"Simple Tag 2v2 self-play, {label}: DR wind delta=0.3 vs nominal (mean ± std over seeds)")
        fig.tight_layout()
        fig.savefig(out / f"curves_{algo}.png", dpi=130)
        plt.close(fig)
    (out / "curves_eval_catches.csv").write_text(
        "algo,train_wind,frames_M,eval_catches_mean,eval_catches_std,n_seeds\n" + "\n".join(csv_rows) + "\n")


def cell(grid_rows, mode, delta):
    for r in grid_rows:
        if r["mode"] == mode and abs(r["delta"] - delta) < 1e-9:
            return r["catches_mean"]
    return None


def fmt(values):
    values = [v for v in values if v is not None]
    if not values:
        return "—"
    return f"{np.mean(values):.2f} ± {np.std(values, ddof=1) if len(values) > 1 else 0:.2f}"


def grids(runs):
    data = {}
    for p in runs.glob("tag_*_s*/eval_grid.json"):
        name = p.parent.name  # tag_<algo>_<wind>_s<seed>
        stem, seed = name.rsplit("_s", 1)
        rest = stem[len("tag_"):]
        algo, wind = next((a, rest[len(a) + 1:]) for a in sorted(ALGOS, key=len, reverse=True) if rest.startswith(a + "_"))
        data.setdefault((algo, wind), {})[int(seed)] = json.loads(p.read_text())["rows"]
    return data


def tables(runs, out):
    data = grids(runs)
    lines = ["# Simple Tag Step 3 results", "",
             "Catches per 100-step episode (higher = predators win more). Mean ± std across training seeds; "
             "each seed's value is the mean over 1000 deterministic episodes on 5 fixed eval seeds.", ""]
    tests = [("none", 0.0), ("constant", 0.3), ("boundary", 0.3), ("noise", 0.3),
             ("constant", 1.0), ("boundary", 1.0)]
    for algo, label in ALGOS.items():
        lines += [f"## {label}: each trained pair on the shared test grid", "",
                  "| Train wind | n | " + " | ".join(f"{m} {d}" for m, d in tests) + " |",
                  "|---|---|" + "---:|" * len(tests)]
        for wind in WINDS:
            seeds = data.get((algo, wind), {})
            if not seeds:
                continue
            vals = [fmt([cell(rows, m, d) for rows in seeds.values()]) for m, d in tests]
            lines.append(f"| {wind} | {len(seeds)} | " + " | ".join(vals) + " |")
        lines.append("")

    lines += ["## Gate 0: nominal pairs under constant wind", "",
              "| Algo | n | δ=0 | δ=0.3 | δ=0.5 | δ=1.0 | Δ(0.3) | Δ(1.0) |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for algo, label in ALGOS.items():
        seeds = data.get((algo, "none"), {})
        if not seeds:
            continue
        cols = {d: [cell(rows, "none" if d == 0 else "constant", d) for rows in seeds.values()] for d in (0.0, 0.3, 0.5, 1.0)}
        d03 = [b - a for a, b in zip(cols[0.0], cols[0.3])]
        d10 = [b - a for a, b in zip(cols[0.0], cols[1.0])]
        lines.append(f"| {label} | {len(seeds)} | " + " | ".join(fmt(cols[d]) for d in cols) + f" | {fmt(d03)} | {fmt(d10)} |")
    lines += ["", "Δ is the paired per-seed change from δ=0 (same policies, same eval seeds).", ""]

    xdir = runs / "crossplay"
    if xdir.is_dir():
        lines += ["## Cross-play: DR-trained team vs nominal opponent (same algo and seed)", "",
                  "Compare each row with nominal-vs-nominal at the same test condition. "
                  "For DR predators, higher is better; for DR prey, lower is better.", ""]
        for algo, label in ALGOS.items():
            nominal = data.get((algo, "none"), {})
            if not nominal:
                continue
            lines += [f"### {label}", "", "| Matchup | test: none | constant 0.3 | boundary 0.3 | noise 0.3 | constant 1.0 |",
                      "|---|---:|---:|---:|---:|---:|"]
            tcols = [("none", 0.0), ("constant", 0.3), ("boundary", 0.3), ("noise", 0.3), ("constant", 1.0)]
            lines.append("| nominal vs nominal | " + " | ".join(fmt([cell(r, m, d) for r in nominal.values()]) for m, d in tcols) + " |")
            for wind in WINDS[1:]:
                for side, pattern in (("pred", f"{algo}_s*_adv-{wind}_vs_good-none.json"),
                                      ("prey", f"{algo}_s*_adv-none_vs_good-{wind}.json")):
                    files = sorted(xdir.glob(pattern))
                    if not files:
                        continue
                    rows = [json.loads(f.read_text())["rows"] for f in files]
                    who = f"DR-{wind} predators vs nominal prey" if side == "pred" else f"nominal predators vs DR-{wind} prey"
                    lines.append(f"| {who} | " + " | ".join(fmt([cell(r, m, d) for r in rows]) for m, d in tcols) + " |")
            lines.append("")
    return lines


def media(runs, out, gif_dir):
    """Curve plots plus replay GIFs (the GIFs in gif_dir, captioned from runs/videos/*.json)."""
    rel = lambda p: Path(os.path.relpath(p, out)).as_posix()
    lines = []
    plots = [out / f"curves_{a}.png" for a in ALGOS if (out / f"curves_{a}.png").exists()]
    if plots:
        lines += ["## Training curves", ""] + [f"![{p.stem}]({p.name})" for p in plots] + [""]
    gifs = sorted(gif_dir.glob("*.gif")) if gif_dir.exists() else []
    if gifs:
        lines += ["## Replays", "",
                  "Seed-0 pair of each run, 2 episodes, eval seed 10000. Red = predators, green = prey, "
                  "grey = landmarks, black arrows = wind force on each agent.", "",
                  "| Policy (train wind) | Test condition | Catches per episode | Replay |", "|---|---|---|---|"]
        for g in gifs:
            algo, rest = next((a, g.stem[len(a) + 1:]) for a in sorted(ALGOS, key=len, reverse=True)
                              if g.stem.startswith(a + "_"))
            wind, test = rest.split("_test-")
            mode, delta = test.rstrip("0123456789."), test[len(test.rstrip("0123456789.")):]
            test = f"{mode} δ={delta}" if delta else "no wind"
            meta = runs / "videos" / f"{g.stem}.json"
            catches = ", ".join(f"{c:g}" for c in json.loads(meta.read_text())["episode_catches"]) if meta.exists() else "—"
            lines.append(f"| {ALGOS[algo]} ({wind}) | {test} | {catches} | <img src=\"{rel(g)}\" width=\"260\"> |")
        lines.append("")
    return lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="results/tag_step3")
    p.add_argument("--gifs", default="docs/assets/step3_tag", help="committed replay GIFs to embed")
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.no_plots:
        curves(runs, out)
    lines = tables(runs, out) + media(runs, out, Path(a.gifs))
    (out / "RESULTS.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
