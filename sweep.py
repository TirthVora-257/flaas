"""Tuning and final sweeps. Every command resumes: finished runs (status.json present) are skipped.

    python sweep.py tune                      # 4 methods x 9 configurations, alpha 0.5, seed 100, 50 rounds -> tuning/
    python sweep.py pick-best                 # reads tuning/, writes best_configs.json, warns about grid edges
    python sweep.py extend                    # one follow-up run beyond every grid edge the best configuration sits on -> tuning/
    python sweep.py tau                       # tau in {1e-4, 1e-2} for FedAdam/FedYogi at their best settings -> tuning/
    python sweep.py pick-best                 # again, after extend and tau: the winner may change
    python sweep.py final --alphas 0.1 0.5 1.0 --seeds 0 1 2    # -> runs/
Add --methods fedavg fedprox ... to restrict, --tune_rounds N to shorten tuning runs, and --dry_run to list what would run.
"""
import argparse
import csv
import itertools
import json
import os
import sys

import numpy as np

import fl_core as core

TUNE_SEED, TUNE_ALPHA, TUNE_ROUNDS = 100, 0.5, 50
CORE_METHODS = ["fedavg", "fedprox", "fedadam", "fedyogi"]
CLIENT_LRS = [0.01, 0.03, 0.1]

# (name of the second hyperparameter, its grid, fixed extras)
GRIDS = {
    "fedavg": ("server_lr", [0.3, 1.0, 3.0], {}),
    "fedprox": ("mu", [0.001, 0.01, 0.1], {"server_lr": 1.0}),
    "fedadam": ("server_lr", [0.01, 0.03, 0.1], {"tau": 1e-3}),
    "fedyogi": ("server_lr", [0.01, 0.03, 0.1], {"tau": 1e-3}),
    "fedavgm": ("server_lr", [0.03, 0.1, 0.3], {"momentum": 0.9}),  # effective step = lr / (1 - 0.9)
}
HP_KEYS = ["client_lr", "server_lr", "mu", "tau", "momentum"]


def shown_keys(m):
    keys = ["client_lr", GRIDS[m][0]]
    if m in ("fedadam", "fedyogi"):
        keys.append("tau")
    if m == "fedavgm":
        keys.append("momentum")
    return keys


def next_beyond(key, val, grid):
    """One step beyond the edge of a grid: half a decade for learning rates, one decade for mu."""
    f = 10.0 if key == "mu" else 10 ** 0.5
    return float(f"{(val / f if val == min(grid) else val * f):.3g}")


def tag_of(hp):
    return "_" + "_".join(f"{k}{hp[k]:g}" for k in HP_KEYS if k in hp)


def tuning_configs(methods):
    for m in methods:
        name, grid, extra = GRIDS[m]
        for clr, v in itertools.product(CLIENT_LRS, grid):
            yield {"method": m, "client_lr": clr, name: v, **extra}


def is_done(out):
    return os.path.exists(os.path.join(out, "status.json"))


def run_all(jobs, args, root, data, device):
    todo = [(cfg, tag) for cfg, tag in jobs if not is_done(os.path.join(root, core.run_name(cfg, tag)))]
    print(f"{len(jobs)} runs requested, {len(jobs) - len(todo)} already finished, {len(todo)} to run")
    if args.dry_run:
        for cfg, tag in todo:
            print("  would run", core.run_name(cfg, tag))
        return
    for i, (cfg, tag) in enumerate(todo, 1):
        out = os.path.join(root, core.run_name(cfg, tag))
        print(f"--- {i}/{len(todo)}: {out}", flush=True)
        core.run_experiment(cfg, data, out, device, argv=sys.argv)


def read_score(run_dir, last=5):
    """Mean validation accuracy over the last `last` rounds; -1 if the run diverged or is unfinished."""
    st = os.path.join(run_dir, "status.json")
    if not os.path.exists(st) or json.load(open(st))["status"] != "complete":
        return -1.0
    with open(os.path.join(run_dir, "rounds.csv")) as f:
        vals = [float(r["val_acc"]) for r in csv.DictReader(f)]
    return float(np.mean(vals[-last:])) if vals else -1.0


def collect_tuning(root):
    rows = []
    for d in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        cp = os.path.join(root, d, "config.json")
        if os.path.exists(cp):
            cfg = json.load(open(cp))["cfg"]
            rows.append((cfg, read_score(os.path.join(root, d)), d))
    return rows


def cmd_pick_best(args):
    rows = [r for r in collect_tuning(args.tuning_root) if r[0]["alpha"] == TUNE_ALPHA and r[0]["seed"] == TUNE_SEED]
    best = {}
    for m in sorted({r[0]["method"] for r in rows}):
        mrows = sorted([r for r in rows if r[0]["method"] == m], key=lambda r: -r[1])
        print(f"\n{m}: {len(mrows)} configurations (score = mean val acc over the last 5 rounds; -1 = diverged/unfinished)")
        for cfg, s, d in mrows:
            print(f"  {s:7.4f}  " + "  ".join(f"{k}={cfg[k]:g}" for k in shown_keys(m)))
        cfg, s, _ = mrows[0]
        best[m] = {k: cfg[k] for k in HP_KEYS}
        name, grid, _ = GRIDS[m]
        for key, g in (("client_lr", CLIENT_LRS), (name, grid)):
            if cfg[key] in (min(g), max(g)):
                print(f"  EDGE: best {key}={cfg[key]:g} is on the edge of its grid; 'python sweep.py extend' adds one follow-up run beyond it.")
        best[m]["val_score"] = s
    json.dump(best, open(args.best, "w"), indent=2)
    print("\nwrote", args.best)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["tune", "pick-best", "extend", "tau", "final"])
    p.add_argument("--methods", nargs="+", default=CORE_METHODS, choices=list(core.METHODS))
    p.add_argument("--alphas", nargs="+", type=float, default=[0.1, 0.5, 1.0])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--rounds", type=int, default=100, help="rounds per final run")
    p.add_argument("--tune_rounds", type=int, default=TUNE_ROUNDS, help="rounds per tuning run (50 in the full protocol)")
    p.add_argument("--tuning_root", default="tuning")
    p.add_argument("--runs_root", default="runs")
    p.add_argument("--best", default="best_configs.json")
    p.add_argument("--data_root", default="./data")
    p.add_argument("--device", default="auto")
    p.add_argument("--dry_run", action="store_true")
    a = p.parse_args()

    if a.command == "pick-best":
        return cmd_pick_best(a)

    device = core.pick_device(a.device)
    data = None if a.dry_run else core.load_cifar10_tensors(a.data_root, device)

    if a.command == "tune":
        jobs = [({**cfg, "alpha": TUNE_ALPHA, "seed": TUNE_SEED, "rounds": a.tune_rounds}, tag_of(cfg)) for cfg in tuning_configs(a.methods)]
        run_all(jobs, a, a.tuning_root, data, device)
    elif a.command == "extend":
        best = json.load(open(a.best))
        jobs = []
        for m in [m for m in a.methods if m in best]:
            name, grid, _ = GRIDS[m]
            for key, g in (("client_lr", CLIENT_LRS), (name, grid)):
                if best[m][key] in (min(g), max(g)):
                    hp = {k: v for k, v in best[m].items() if k in HP_KEYS}
                    hp[key] = next_beyond(key, best[m][key], g)
                    cfg = {**hp, "method": m, "alpha": TUNE_ALPHA, "seed": TUNE_SEED, "rounds": a.tune_rounds}
                    jobs.append((cfg, tag_of(cfg)))
        run_all(jobs, a, a.tuning_root, data, device)
    elif a.command == "tau":
        best = json.load(open(a.best))
        jobs = []
        for m in [m for m in a.methods if m in ("fedadam", "fedyogi")]:
            hp = {k: v for k, v in best[m].items() if k in HP_KEYS}
            for tau in (1e-4, 1e-2):
                cfg = {**hp, "tau": tau, "method": m, "alpha": TUNE_ALPHA, "seed": TUNE_SEED, "rounds": a.tune_rounds}
                jobs.append((cfg, tag_of(cfg)))
        run_all(jobs, a, a.tuning_root, data, device)
    elif a.command == "final":
        best = json.load(open(a.best))
        jobs = []
        for alpha in a.alphas:          # smallest alpha first: the hardest setting is the most informative
            for seed in a.seeds:
                for m in a.methods:
                    cfg = {**{k: v for k, v in best[m].items() if k in HP_KEYS}, "method": m, "alpha": alpha, "seed": seed, "rounds": a.rounds}
                    jobs.append((cfg, ""))
        run_all(jobs, a, a.runs_root, data, device)


if __name__ == "__main__":
    main()
