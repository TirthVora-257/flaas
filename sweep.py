"""Validation-only equal-budget tuning, separate sensitivity runs, and frozen final sweeps."""
import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import sys

import numpy as np
import fl_core as core

TUNE_SEED, TUNE_ALPHA, TUNE_ROUNDS = 100, 0.5, 50
CORE_METHODS = ["fedavg", "fedprox", "fedadam", "fedyogi"]
CLIENT_LRS = [0.01, 0.03, 0.1]
GRIDS = {
    "fedavg": ("server_lr", [0.3, 1.0, 3.0], {}),
    "fedprox": ("mu", [0.001, 0.01, 0.1], {"server_lr": 1.0}),
    "fedadam": ("server_lr", [0.01, 0.03, 0.1], {"tau": 1e-3}),
    "fedyogi": ("server_lr", [0.01, 0.03, 0.1], {"tau": 1e-3}),
    "fedavgm": ("server_lr", [0.03, 0.1, 0.3], {"momentum": 0.9}),
}
HP_KEYS = ["client_lr", "server_lr", "mu", "tau", "momentum"]


def tag_of(hp):
    return "_" + "_".join(f"{k}{hp[k]:g}" for k in HP_KEYS if k in hp)


def tuning_configs(methods):
    for m in methods:
        name, grid, extra = GRIDS[m]
        for clr, v in itertools.product(CLIENT_LRS, grid):
            yield {"method": m, "client_lr": clr, name: v, **extra}


def base_jobs(methods, rounds, eval_batch_size=2500):
    return [(core.normalized_config({**hp, "alpha": TUNE_ALPHA, "seed": TUNE_SEED,
             "rounds": rounds, "phase": "tuning", "eval_batch_size": eval_batch_size}), tag_of(hp))
            for hp in tuning_configs(methods)]


def next_beyond(key, val, grid):
    factor = 10.0 if key == "mu" else 10 ** 0.5
    return float(f"{(val / factor if val == min(grid) else val * factor):.3g}")


def run_all(jobs, args, root, device):
    jobs = [(core.normalized_config(c), tag) for c, tag in jobs]
    root = Path(root)
    phase = jobs[0][0]["phase"] if jobs else None
    if not jobs:
        print("0 runs requested")
        return
    expected = {core.run_name(c, tag): c for c, tag in jobs}
    if len(expected) != len(jobs):
        raise ValueError("duplicate run identities in sweep")
    manifest = {"phase": phase, "source_sha256": core.source_fingerprint(), "jobs": expected}
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous["phase"] != phase or previous["source_sha256"] != manifest["source_sha256"]:
            raise ValueError("sweep phase/source mismatch; use a new root")
        if phase == "sensitivity":
            merged = dict(previous["jobs"])
            for name, cfg in expected.items():
                if name in merged and merged[name] != cfg:
                    raise ValueError("incompatible follow-up configuration")
                merged[name] = cfg
            manifest["jobs"] = merged
        elif previous["jobs"] != expected:
            raise ValueError("sweep manifest changed; use a new root")
    elif root.exists() and any(root.iterdir()):
        raise ValueError("nonempty root has no manifest; use a new root")
    todo = []
    for cfg, tag in jobs:
        state = core.inspect_run(root / core.run_name(cfg, tag), cfg, device)
        if state == "interrupted" and not args.restart_incomplete:
            raise ValueError("interrupted job: use --restart-incomplete to archive and restart")
        if state not in ("complete", "diverged"):
            todo.append((cfg, tag))
    print(f"{len(jobs)} runs requested, {len(jobs)-len(todo)} already finished, {len(todo)} to run")
    if args.dry_run:
        for cfg, tag in todo:
            print("  would run", core.run_name(cfg, tag))
        return
    if not todo:
        return
    root.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    # Only the final CLI path can load the held-out test split.
    data = core.load_cifar10_tensors(args.data_root, device, include_test=phase == "final")
    for i, (cfg, tag) in enumerate(todo, 1):
        out = root / core.run_name(cfg, tag)
        print(f"--- {i}/{len(todo)}: {out}", flush=True)
        core.run_experiment(cfg, data, str(out), device, argv=sys.argv,
                            restart_incomplete=args.restart_incomplete)


def read_score(run_dir, last=5):
    run_dir = Path(run_dir)
    status = json.loads((run_dir / "status.json").read_text())
    if status["status"] == "diverged":
        return None
    with (run_dir / "rounds.csv").open() as f:
        rows = list(csv.DictReader(f))
    vals = np.array([float(r["val_acc"]) for r in rows])
    if len(vals) < last or not np.isfinite(vals).all() or ((vals < 0) | (vals > 1)).any():
        raise ValueError(f"invalid or insufficient validation scores: {run_dir}")
    if any("test_acc" in r or "test_loss" in r for r in rows):
        raise ValueError("test metrics found in primary tuning logs")
    return float(vals[-last:].mean())


def select_primary(root, methods, rounds, eval_batch_size=2500):
    """Every expected base-grid attempt must be terminal. Follow-ups never participate."""
    root = Path(root)
    if rounds < 5:
        raise ValueError("selection requires at least five tuning rounds")
    expected = base_jobs(methods, rounds, eval_batch_size)
    if not (root / "manifest.json").exists():
        raise ValueError("primary tuning manifest missing")
    manifest = json.loads((root / "manifest.json").read_text())
    names = {core.run_name(cfg, tag): cfg for cfg, tag in expected}
    if manifest != {"phase": "tuning", "source_sha256": core.source_fingerprint(), "jobs": names}:
        raise ValueError("primary manifest does not match the requested nine-run grids")
    actual = {p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")}
    if actual != set(names):
        raise ValueError("missing or unexpected primary tuning directories")
    by_method = {m: [] for m in methods}
    for cfg, tag in expected:
        name = core.run_name(cfg, tag)
        state = core.inspect_run(root / name, cfg)
        if state not in ("complete", "diverged"):
            raise ValueError(f"primary grid is unfinished: {name}")
        score = read_score(root / name)
        by_method[cfg["method"]].append((cfg, score, name))
    best = {}
    for method, rows in by_method.items():
        valid = [(cfg, score, name) for cfg, score, name in rows if score is not None]
        if not valid:
            raise ValueError(f"no valid completed primary configuration for {method}")
        cfg, score, name = sorted(valid, key=lambda row: (-row[1], row[2]))[0]
        best[method] = {**{k: cfg[k] for k in HP_KEYS}, "val_score": score, "run": name}
    best["_meta"] = {"selection": "primary-nine-only", "methods": methods, "rounds": rounds,
                     "eval_batch_size": eval_batch_size, "tuning_root": str(root),
                     "source_sha256": core.source_fingerprint(), "git_commit": core._git_commit()}
    return best


def load_primary(path, methods):
    best = json.loads(Path(path).read_text())
    meta = best.get("_meta", {})
    if meta.get("selection") != "primary-nine-only" or meta.get("source_sha256") != core.source_fingerprint():
        raise ValueError("winner file is not from this protocol/source")
    if not set(methods) <= set(meta["methods"]):
        raise ValueError("winner file is missing requested methods")
    # Recheck source runs and selected values; do not trust a hand-edited winner file.
    verified = select_primary(meta["tuning_root"], meta["methods"], meta["rounds"], meta["eval_batch_size"])
    if any(best[m] != verified[m] for m in meta["methods"]):
        raise ValueError("winner file differs from primary tuning evidence")
    return best


def validate_targets(path, best_path):
    payload = json.loads(Path(path).read_text())
    targets = payload.get("targets", [])
    if len(targets) != 3 or any(not isinstance(t, (int, float)) or not np.isfinite(t) or not 0 < t < 1 for t in targets):
        raise ValueError("three finite targets strictly between zero and one are required")
    if sorted(set(targets)) != targets:
        raise ValueError("targets must be distinct and increasing")
    best = json.loads(Path(best_path).read_text())
    if payload.get("primary_best_sha256") != core.fingerprint(best):
        raise ValueError("targets are not bound to the selected primary winners")
    return targets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["tune", "pick-best", "extend", "tau", "final"])
    p.add_argument("--methods", nargs="+", default=CORE_METHODS, choices=list(core.METHODS))
    p.add_argument("--alphas", nargs="+", type=float, default=[0.1, 0.5, 1.0])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--tune_rounds", type=int, default=TUNE_ROUNDS)
    p.add_argument("--eval_batch_size", type=int, default=2500)
    p.add_argument("--tuning_root", default="tuning/base_v1")
    p.add_argument("--followup_root", default="tuning/followups_v1")
    p.add_argument("--runs_root", default="runs/primary_v1")
    p.add_argument("--best", default="best_configs_primary.json")
    p.add_argument("--targets", default="targets.json")
    p.add_argument("--data_root", default="./data")
    p.add_argument("--device", default="auto")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--restart-incomplete", action="store_true")
    a = p.parse_args()
    if len(set(a.methods)) != len(a.methods):
        raise ValueError("duplicate methods")
    if a.command == "pick-best":
        best = select_primary(a.tuning_root, a.methods, a.tune_rounds, a.eval_batch_size)
        Path(a.best).write_text(json.dumps(best, indent=2))
        for m in a.methods:
            print(m, "9 attempted; best validation score:", best[m]["val_score"])
        print("wrote", a.best)
        return
    if a.command == "tune":
        jobs = base_jobs(a.methods, a.tune_rounds, a.eval_batch_size)
        root = a.tuning_root
    else:
        best = load_primary(a.best, a.methods)
        meta = best["_meta"]
        jobs = []
        if a.command in ("extend", "tau"):
            if a.tune_rounds != meta["rounds"] or a.eval_batch_size != meta["eval_batch_size"]:
                raise ValueError("follow-ups must use the primary tuning horizon and evaluation batch")
            if Path(a.followup_root).resolve() == Path(meta["tuning_root"]).resolve():
                raise ValueError("follow-ups require a separate output root")
            for m in a.methods:
                hp = {k: best[m][k] for k in HP_KEYS}
                variants = []
                if a.command == "extend":
                    key, grid, _ = GRIDS[m]
                    for name, values in (("client_lr", CLIENT_LRS), (key, grid)):
                        if hp[name] in (min(values), max(values)):
                            variants.append({**hp, name: next_beyond(name, hp[name], values)})
                elif m in ("fedadam", "fedyogi"):
                    variants = [{**hp, "tau": t} for t in (1e-4, 1e-2)]
                for variant in variants:
                    cfg = {**variant, "method": m, "alpha": TUNE_ALPHA, "seed": TUNE_SEED,
                           "rounds": a.tune_rounds, "phase": "sensitivity", "eval_batch_size": a.eval_batch_size}
                    jobs.append((cfg, tag_of(variant)))
            root = a.followup_root
        else:
            validate_targets(a.targets, a.best)
            for path in [a.best, a.targets, "docs/PROTOCOL.md", "NOTES.md", "fl_core.py", "run.py", "sweep.py", "analyze.py", "requirements-lock.txt"]:
                core.require_committed_file(path)
            for alpha, seed, m in itertools.product(a.alphas, a.seeds, a.methods):
                jobs.append(({**{k: best[m][k] for k in HP_KEYS}, "method": m, "alpha": alpha,
                              "seed": seed, "rounds": a.rounds, "phase": "final", "evaluate_test": True,
                              "eval_batch_size": a.eval_batch_size}, ""))
            root = a.runs_root
    run_all(jobs, a, root, core.pick_device(a.device))


if __name__ == "__main__":
    main()
