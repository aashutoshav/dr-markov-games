"""Evaluate frozen Simple Tag teams under wind (Gate 0 and cross-play).

Usage:
    # Gate 0: a nominal pair under constant wind of growing radius
    uv run python eval_tag.py --adv runs/RUN/checkpoints/final.pt --modes constant --deltas 0 0.3 0.5 1.0
    # Cross-play: DR predators vs nominal prey
    uv run python eval_tag.py --adv runs/DR_RUN/checkpoints/final.pt --good runs/NOM_RUN/checkpoints/final.pt

--good defaults to --adv (the pair trained together). Wind hits all 4 agents and
delta is a fraction of each agent's own force limit. Each (mode, delta) is run
for --episodes deterministic episodes split over --seeds evaluation seeds; the
same seeds are used for every cell, so cells are paired. Writes JSON to --out
(default: next to the adversary checkpoint) and prints a table.
"""

import argparse
import json
from pathlib import Path

import torch
import yaml

from envs.tag_env import TEAMS
from utils.tag import evaluate, load_team, make_env

DEFAULT_ENV = Path(__file__).resolve().parent / "configs" / "env" / "tag.yaml"


def run_grid(adv_ckpt, good_ckpt, modes, deltas, episodes, seeds, device):
    env_cfg = yaml.safe_load(DEFAULT_ENV.read_text())
    saved = torch.load(adv_ckpt, map_location="cpu", weights_only=False).get("config", {})
    if "env" in saved:
        env_cfg["max_steps"], env_cfg["kwargs"] = saved["env"]["max_steps"], saved["env"]["kwargs"]
    per_seed = max(1, episodes // len(seeds))
    rows = []
    for mode in modes:
        for delta in deltas:
            if delta == 0 and mode != modes[0]:
                continue  # zero wind is identical for every mode
            results = []
            for seed in seeds:
                env = make_env(env_cfg, per_seed, device, seed, wind="none" if delta == 0 else mode, delta=delta)
                agents = {"adversary": load_team(adv_ckpt, "adversary", env, device),
                          "good": load_team(good_ckpt, "good", env, device)}
                results.append(evaluate(env, agents))
            merged = {k: torch.cat([r[k] for r in results]) for k in results[0]}
            row = {"mode": "none" if delta == 0 else mode, "delta": delta, "episodes": merged["catches"].numel()}
            for key, value in merged.items():
                row[f"{key}_mean"] = value.mean().item()
                row[f"{key}_std"] = value.std().item()
                # Seed-level means, for between-seed spread.
                row[f"{key}_seed_means"] = [r[key].mean().item() for r in results]
            rows.append(row)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adv", required=True, help="checkpoint supplying the adversary (predator) team")
    p.add_argument("--good", help="checkpoint supplying the good (prey) team; defaults to --adv")
    p.add_argument("--modes", nargs="+", default=["constant", "boundary", "noise"])
    p.add_argument("--deltas", nargs="+", type=float, default=[0.0, 0.3, 0.5, 1.0])
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--seeds", nargs="+", type=int, default=[20000, 20001, 20002, 20003, 20004])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out")
    a = p.parse_args(argv)
    good = a.good or a.adv
    rows = run_grid(a.adv, good, a.modes, a.deltas, a.episodes, a.seeds, a.device)
    out = Path(a.out) if a.out else Path(a.adv).parent.parent / "eval_grid.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"adversary_checkpoint": str(a.adv), "good_checkpoint": str(good), "rows": rows}, indent=2))
    print(f"adversary: {a.adv}\ngood:      {good}")
    print(f"{'mode':>9} {'delta':>5} {'catches/ep':>16} {'adv return':>18}")
    for r in rows:
        print(f"{r['mode']:>9} {r['delta']:>5.2f} {r['catches_mean']:>8.2f} ± {r['catches_std']:<6.2f}"
              f" {r['adversary_return_mean']:>9.1f} ± {r['adversary_return_std']:<6.1f}")
    print(f"wrote {out}")
    return rows


if __name__ == "__main__":
    main()
