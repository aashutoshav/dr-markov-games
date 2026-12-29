"""Report figure: online eval catches during training for the Step 3 Tag runs.

    uv run --with matplotlib python scripts/plot_tag_curves.py --csv results/tag_step3/curves_eval_catches.csv --out results/tag_step3

One panel per algorithm, one line per training wind (mean and std over 5 seeds). Each run
is evaluated under its own training wind against its own partner, as logged by train_tag.py.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ALGOS = {"mappo": "MAPPO", "avg_reward_mappo": "Avg-reward MAPPO"}
WINDS = {"none": ("Nominal", "#2a6fdb"), "constant": ("Constant", "#e07b39"),
         "boundary": ("Boundary", "#3aa655"), "noise": ("Noise", "#9b59b6")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="results/tag_step3/curves_eval_catches.csv")
    p.add_argument("--out", default="results/tag_step3")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    series = defaultdict(list)
    for r in csv.DictReader(open(a.csv)):
        series[(r["algo"], r["train_wind"])].append(
            (float(r["frames_M"]), float(r["eval_catches_mean"]), float(r["eval_catches_std"])))

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.2), sharey=True)
    for ax, (algo, title) in zip(axes, ALGOS.items()):
        for wind, (label, color) in WINDS.items():
            x, m, s = (np.array(v) for v in zip(*sorted(series[(algo, wind)])))
            ax.plot(x, m, color=color, lw=1.2, label=label)
            ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, lw=0)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Training frames (M)")
        ax.set_xlim(0, 20)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#dddddd", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Catches per episode")
    axes[1].legend(frameon=False, loc="upper right", fontsize=8, ncol=2, title="Training wind", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "tag_curves.pdf")
    fig.savefig(out / "tag_curves.png", dpi=200)
    print("wrote", out / "tag_curves.pdf")


if __name__ == "__main__":
    main()
