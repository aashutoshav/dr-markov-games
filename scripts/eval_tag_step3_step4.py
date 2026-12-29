"""Evaluate all 40 Step-3 and 10 Step-4 prey against the same 50 predators.

    python scripts/eval_tag_step3_step4.py --out runs/tag_joint_eval_20261125

No training. Checkpoints are read with weights_only=True; only actors are loaded
onto GPU. Runs are chunked, atomic per-chunk NPZ records support --resume. Wind
conditions: zero, constant/boundary/noise at delta .3, and all 10 saved Nature.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import itertools
import json
import math
import platform
import statistics
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import yaml

from algos.nature import Nature
from envs.tag_env import TEAMS
from utils.tag import LEARNERS, make_env
from utils.tag_pool_evaluation import BASE_WINDS, canonical_layouts, evaluate_chunk

ALGOS = ("mappo", "avg_reward_mappo")
TRAIN_WINDS = ("none", "constant", "boundary", "noise", "nature")


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def save_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def adam_steps(saved, key):
    return max((int(s["step"]) for s in saved[key]["state"].values() if "step" in s), default=0)


def inventory(archive, formal, imported):
    imported.mkdir(parents=True, exist_ok=True)
    items = []
    with zipfile.ZipFile(archive) as z:
        expected = {f"tag_{a}_{w}_s{s}" for a, w, s in itertools.product(ALGOS, TRAIN_WINDS[:-1], range(5))}
        members = [n for n in z.namelist() if n.endswith("/final.pt")]
        if {n.split("/")[-2] for n in members} != expected or len(members) != 40:
            raise ValueError("Step 3 archive must contain exactly 40 algorithm/wind/seed checkpoints")
        for member in sorted(members):
            run = member.split("/")[-2]
            target = imported / run
            target.mkdir(exist_ok=True)
            for filename in ("final.pt", "config.yaml"):
                data = z.read(member.rsplit("/", 1)[0] + "/" + filename)
                destination = target / filename
                if destination.exists() and destination.read_bytes() != data:
                    raise ValueError(f"existing imported file differs: {destination}")
                if not destination.exists():
                    destination.write_bytes(data)
            cfg = yaml.safe_load((target / "config.yaml").read_text(encoding="utf-8"))
            items.append({"id": "step3_" + run, "algo": cfg["algo"]["name"], "training": cfg["env"]["wind"],
                          "seed": cfg["seed"], "stage": "step3", "checkpoint": str(target / "final.pt"), "config": cfg})
    source = json.loads((formal / "manifest.json").read_text(encoding="utf-8"))
    if len(source["trials"]) != 10 or any(t["status"] != "complete" for t in source["trials"]):
        raise ValueError("all ten Step 4 trials must be complete")
    for trial in source["trials"]:
        directory = formal / "training" / trial["name"]
        cfg = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
        items.append({"id": f"step4_{trial['algo']}_nature_s{trial['seed']}", "algo": trial["algo"],
                      "training": "nature", "seed": trial["seed"], "stage": "step4",
                      "checkpoint": str(directory / "checkpoints/final.pt"), "config": cfg})
    items.sort(key=lambda r: (ALGOS.index(r["algo"]), TRAIN_WINDS.index(r["training"]), r["seed"]))
    combinations = {(r["algo"], r["training"], r["seed"]) for r in items}
    if combinations != set(itertools.product(ALGOS, TRAIN_WINDS, range(5))) or len(items) != 50:
        raise ValueError("expected exactly 2 algorithms x 5 training conditions x 5 seeds")
    return items


def load_policies(items, device):
    env_cfg = {"name": "tag", "scenario": "simple_tag", "max_steps": 100, "delta": .3, "wind": "none",
               "kwargs": {"num_good_agents": 2, "num_adversaries": 2, "num_landmarks": 2}}
    env = make_env(env_cfg, 1, device, 50000)
    teams, attackers = {}, {}
    for item in items:
        cfg = item["config"]
        for key in ("scenario", "max_steps", "kwargs"):
            if cfg["env"][key] != env_cfg[key]:
                raise ValueError(f"incompatible task {key}: {item['id']}")
        path = Path(item["checkpoint"])
        state = torch.load(path, map_location="cpu", weights_only=True)
        item["sha256"] = digest(path)
        item["frames"] = state["frames"]
        item["lr_schedule"] = cfg.get("tag_robust", {}).get("lr_schedule", {}).get("name", "constant")
        item["networks"] = {}
        teams[item["id"]] = {}
        for role in TEAMS:
            saved = state[role]
            dims = {"obs_dim": env.obs_dim[role], "n_agents": env.n[role], "act_dim": env.act_dim}
            if saved["dimensions"] != dims or not torch.equal(saved["u_range"], env.u_range[role].cpu()):
                raise ValueError(f"incompatible observation/action dimensions: {item['id']} / {role}")
            cls = LEARNERS[saved["learner_type"]]
            learner = cls(env.obs_dim[role], env.n[role], env.act_dim, env.u_range[role], saved["config"], device)
            # Only actors participate in evaluation; do not load Adam moments.
            learner.actor.load_state_dict(saved["actor"], strict=True)
            teams[item["id"]][role] = learner
            item["networks"][role] = {"actor_adam_steps": adam_steps(saved, "actor_optimizer"),
                                       "critic_adam_steps": adam_steps(saved, "critic_optimizer"),
                                       "final_actor_lr": saved["actor_optimizer"]["param_groups"][0]["lr"]}
        if item["stage"] == "step4":
            saved = state["nature"]
            expected = {"state_dim": 68, "n_agents": 4, "act_dim": 2}
            if saved["dimensions"] != expected:
                raise ValueError(f"incompatible Nature: {item['id']}")
            nature = Nature(**saved["dimensions"], cfg=saved["config"], device=device)
            nature.actor.load_state_dict(saved["actor"], strict=True)
            attackers[item["id"]] = nature
    return env_cfg, teams, attackers


def summarize(out, items, rows, seeds):
    names = [i["id"] for i in items]
    info = {i["id"]: i for i in items}
    winds = list(dict.fromkeys(r["wind"] for r in rows))
    measured = {(r["prey"], r["predator"], r["wind"], int(r["eval_seed"])): float(r["catches"]) for r in rows}
    expected = set(itertools.product(names, names, winds, seeds))
    if len(measured) != len(rows) or set(measured) != expected:
        raise ValueError("incomplete or duplicate joint evaluation cells")
    conditions = {(p, d, w): statistics.mean(measured[p, d, w, s] for s in seeds)
                  for p, d, w in itertools.product(names, names, winds)}
    nature_winds = [w for w in winds if w.startswith("nature:")]
    prey_scores = []
    for p in names:
        metrics = {f"{w}_catches": statistics.mean(conditions[p, d, w] for d in names) for w in BASE_WINDS}
        attacked = sorted((conditions[p, d, w] for d, w in itertools.product(names, nature_winds)), reverse=True)
        metrics.update(nature_catches=statistics.mean(attacked), worst_nature_condition=attacked[0],
                       worst_10pct_nature_conditions=statistics.mean(attacked[:math.ceil(len(attacked)*.1)]),
                       nature_minus_zero=statistics.mean(attacked)-metrics["zero_catches"],
                       own_predator_zero=conditions[p, p, "zero"],
                       other_predators_zero=statistics.mean(conditions[p, d, "zero"] for d in names if d != p))
        prey_scores.append({"prey": p, **{k: info[p][k] for k in ("algo", "training", "seed", "stage")}, **metrics})
    save_csv(out / "prey_scores.csv", prey_scores)
    aggregates = []
    for algo, training in itertools.product(ALGOS, TRAIN_WINDS):
        members = [r for r in prey_scores if r["algo"] == algo and r["training"] == training]
        for metric in metrics:
            values = [r[metric] for r in members]
            aggregates.append({"algo": algo, "training": training, "metric": metric,
                               "n_training_seeds": len(values), "mean": statistics.mean(values),
                               "seed_std": statistics.stdev(values) if len(values) > 1 else None})
    save_csv(out / "algorithm_training_summary.csv", aggregates)
    for label, subset in (("zero", ["zero"]), ("nature", nature_winds)):
        save_csv(out / f"prey_predator_{label}_matrix.csv",
                 [{"prey": p, **{d: statistics.mean(conditions[p, d, w] for w in subset) for d in names}} for p in names])
    matchup = []
    for pa, pt, da, dt in itertools.product(ALGOS, TRAIN_WINDS, ALGOS, TRAIN_WINDS):
        preys = [p for p in names if (info[p]["algo"], info[p]["training"]) == (pa, pt)]
        predators = [d for d in names if (info[d]["algo"], info[d]["training"]) == (da, dt)]
        for label, ws in (("zero", ["zero"]), ("nature", nature_winds)):
            values = [statistics.mean(conditions[p, d, w] for d, w in itertools.product(predators, ws)) for p in preys]
            matchup.append({"prey_algo": pa, "prey_training": pt, "predator_algo": da,
                            "predator_training": dt, "wind": label,
                            "mean_catches": statistics.mean(values),
                            "prey_seed_std": statistics.stdev(values) if len(values)>1 else None})
    save_csv(out / "training_group_matchups.csv", matchup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ROOT/'runs/imports/tag_step3_checkpoints.zip')
    parser.add_argument("--formal", type=Path, default=ROOT/'runs/tag_nature_linear_20m_20261124')
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--eval-seeds", nargs="+", type=int, default=[50000,50001])
    parser.add_argument("--predator-batch", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--max-batches", type=int)
    args = parser.parse_args()
    if args.episodes <= 0 or args.predator_batch <= 0 or len(set(args.eval_seeds)) != len(args.eval_seeds):
        parser.error("positive batch sizes and distinct evaluation seeds are required")
    if args.device != "cpu" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; choose --device cpu explicitly")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    def status(stage, **data):
        save_json(out/'status.json', {"stage": stage, "updated_utc": datetime.now(timezone.utc).isoformat(), **data})
    try:
        items = inventory(args.archive.resolve(), args.formal.resolve(), ROOT/'runs/imports/step3_tag_weights')
        env_cfg, teams, attackers = load_policies(items, args.device)
        protocol = {"prey_count": len(items), "predator_count": len(items), "nature_count": len(attackers),
                    "base_winds": list(BASE_WINDS), "delta": .3, "horizon": 100,
                    "episodes_per_seed": args.episodes, "eval_seeds": args.eval_seeds,
                    "predator_batch": args.predator_batch, "device": args.device,
                    "team_actions": "deterministic", "nature_actions": "sampled",
                    "paired_layouts": True, "paired_disturbance_streams": True,
                    "software": {"python": platform.python_version(), "torch": torch.__version__,
                                 "vmas": importlib.metadata.version("vmas"), "numpy": np.__version__},
                    "gpu": torch.cuda.get_device_name() if args.device != "cpu" else None,
                    "conditions": len(items)**2*(len(BASE_WINDS)+len(attackers)),
                    "total_episodes": len(items)**2*(len(BASE_WINDS)+len(attackers))*args.episodes*len(args.eval_seeds),
                    "limits": ["Step3 fixed LR vs Step4 linear LR", "Step3 19.92M frames vs Step4 20M",
                               "finite saved attack/opponent bank, not independent best responses"]}
        source_files = [ROOT/'scripts/eval_tag_step3_step4.py', ROOT/'utils/tag_pool_evaluation.py',
                        ROOT/'envs/tag_env.py', ROOT/'envs/perturbed_tag.py', ROOT/'envs/disturbances.py',
                        ROOT/'algos/mappo.py', ROOT/'algos/nature.py', ROOT/'algos/avg_reward_mappo.py',
                        ROOT/'train_tag_robust.py', ROOT/'train_tag.py', ROOT/'utils/tag.py',
                        ROOT/'utils/robust_training.py', ROOT/'utils/config.py',
                        ROOT/'uv.lock']
        manifest = {"models": items, "protocol": protocol, "archive_sha256": digest(args.archive),
                    "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in source_files}}
        path = out/'manifest.json'
        if path.exists():
            if not args.resume:
                raise ValueError("evaluation exists; use --resume")
            if json.loads(path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("models, protocol or evaluation sources changed; choose a new output directory")
        else:
            save_json(path, manifest)
            for p in source_files:
                destination = out/'source'/p.relative_to(ROOT)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(p.read_bytes())
        save_csv(out/'model_inventory.csv', [{k: i[k] for k in ("id","algo","training","seed","stage","frames","lr_schedule","sha256","checkpoint")} for i in items])
        save_json(out/'protocol.json', protocol)
        print(json.dumps(protocol), flush=True)
        if args.plan_only:
            status("planned")
            return
        chunks = out/'chunks'
        chunks.mkdir(exist_ok=True)
        names = list(teams)
        pred_chunks = [names[i:i+args.predator_batch] for i in range(0,len(names),args.predator_batch)]
        jobs = [(p,s,j,ds) for p,s in itertools.product(names,args.eval_seeds) for j,ds in enumerate(pred_chunks)]
        rows = []
        completed = 0
        new_batches = 0
        start = time.perf_counter()
        layouts = {s: canonical_layouts(env_cfg,args.episodes,s,args.device) for s in args.eval_seeds}
        for prey, seed, index, predators in jobs:
            chunk = chunks/f'{prey}_e{seed}_p{index:02d}.npz'
            if chunk.exists():
                with np.load(chunk, allow_pickle=False) as saved:
                    records=json.loads(str(saved['records']))
                rows.extend(records)
                completed+=1
                continue
            if args.max_batches is not None and new_batches >= args.max_batches:
                break
            if (out/'STOP_AFTER_CURRENT').exists():
                status("stopped", completed_batches=completed,total_batches=len(jobs))
                return
            records, values = evaluate_chunk(env_cfg,teams,attackers,prey,predators,episodes=args.episodes,
                                             seed=seed,layouts=layouts[seed],device=args.device)
            temporary=chunk.with_suffix('.npz.tmp')
            with temporary.open('wb') as f:
                np.savez_compressed(f, catches=values, records=np.array(json.dumps(records)))
            temporary.replace(chunk)
            rows.extend(records)
            completed+=1
            new_batches+=1
            if completed % len(pred_chunks) == 0:
                save_csv(out/'evaluation_cells.csv',rows)
            elapsed=time.perf_counter()-start
            status("evaluating",prey=prey,eval_seed=seed,completed_batches=completed,total_batches=len(jobs),
                   elapsed_seconds=elapsed,estimated_remaining_seconds=(len(jobs)-completed)*elapsed/new_batches)
            print(f'{completed}/{len(jobs)} batches: {prey}, seed {seed}, predator chunk {index}',flush=True)
        save_csv(out/'evaluation_cells.csv',rows)
        if completed==len(jobs):
            summarize(out,items,rows,args.eval_seeds)
            status("complete",completed_batches=completed,total_batches=len(jobs),rows=len(rows))
        else:
            status("partial",completed_batches=completed,total_batches=len(jobs))
    except Exception as exc:
        status("failed",reason=str(exc))
        raise


if __name__=='__main__':
    main()
