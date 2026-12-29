"""Gate 0 figure for the report: catches per episode vs wind radius for nominal Tag pairs.

    uv run --with matplotlib python scripts/plot_tag_gate0.py --runs runs --out results/tag_step3

Reads runs/tag_<algo>_none_s<seed>/eval_grid.json (constant-wind rows) and plots the mean
and std across the 5 training seeds, matching the Gate 0 table in RESULTS.md.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ALGOS = {"mappo": ("MAPPO", "#2a6fdb", "o"), "avg_reward_mappo": ("Avg-reward MAPPO", "#e07b39", "s")}
DELTAS = [0.0, 0.3, 0.5, 1.0]


def per_seed(runs: Path, algo: str) -> np.ndarray:
    """[n_seeds, len(DELTAS)] catches per episode of the nominal pairs under constant wind."""
    rows = []
    for path in sorted(runs.glob(f"tag_{algo}_none_s[0-9]/eval_grid.json")):
        grid = json.loads(path.read_text())["rows"]
        by_delta = {r["delta"]: r["catches_mean"] for r in grid if r["mode"] in ("none", "constant")}
        rows.append([by_delta[d] for d in DELTAS])
    return np.array(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="results/tag_step3")
    a = p.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(4.0, 2.6))
    for algo, (label, color, marker) in ALGOS.items():
        data = per_seed(runs, algo)
        mean, std = data.mean(0), data.std(0, ddof=1)
        print(f"{label}: n={len(data)} mean={np.round(mean, 2)} std={np.round(std, 2)}")
        ax.errorbar(DELTAS, mean, yerr=std, color=color, marker=marker, ms=4.5, lw=1.6, capsize=3,
                    elinewidth=1.0, label=label)
    ax.set_xlabel(r"Wind radius $\delta$ (fraction of each agent's $u_{\max}$)")
    ax.set_ylabel("Catches per episode")
    ax.set_xticks(DELTAS)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "tag_gate0.pdf")
    fig.savefig(out / "tag_gate0.png", dpi=200)
    print("wrote", out / "tag_gate0.pdf")


if __name__ == "__main__":
    main()
