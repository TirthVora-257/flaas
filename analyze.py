"""Build every table and figure from the CSV files in runs/ and tuning/. No number is typed by hand.

    python analyze.py suggest-targets         # tuned-FedAvg validation curve, to help you pick 3 targets (before looking at test)
    python analyze.py all                     # tables + figures into results/   (reads targets.json)

targets.json:  {"targets": [0.40, 0.50, 0.60]}   (test-accuracy targets, written down in NOTES.md before any test curve is read)
"""
import argparse
import csv
import json
import os
from pathlib import Path

import fl_core as core
import sweep

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHOD_ORDER = ["fedavg", "fedprox", "fedavgm", "fedadam", "fedyogi"]
LABEL = {"fedavg": "FedAvg", "fedprox": "FedProx", "fedavgm": "FedAvgM", "fedadam": "FedAdam", "fedyogi": "FedYogi"}
# Okabe-Ito colour-blind-safe palette, one fixed colour per method in every figure.
COLOR = {"fedavg": "#0072B2", "fedprox": "#E69F00", "fedavgm": "#009E73", "fedadam": "#CC79A7", "fedyogi": "#D55E00"}
SMOOTH = 5     # rounds-to-target uses the trailing mean of this many rounds
LAST = 5       # final accuracy = mean over this many last rounds


def load_runs(root):
    runs = []
    if not os.path.isdir(root):
        return runs
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if d.startswith("_") or not os.path.isdir(p):
            continue
        if not os.path.exists(os.path.join(p, "status.json")):
            raise ValueError(f"unfinished run: {p}")
        cfg = json.load(open(os.path.join(p, "config.json")))["cfg"]
        status = json.load(open(os.path.join(p, "status.json")))["status"]
        with open(os.path.join(p, "rounds.csv")) as f:
            rows = list(csv.DictReader(f))
        arr = {k: np.array([float(r[k]) for r in rows]) for k in
               ("round", "val_acc", "test_acc", "val_loss", "test_loss", "train_loss", "client_drift")
               if rows and k in rows[0]}
        runs.append({"dir": p, "cfg": cfg, "status": status, "curve": arr})
    return runs


def final_acc(run, key="test_acc"):
    c = run["curve"]
    if run["status"] != "complete" or key not in c:
        return np.nan
    return float(np.mean(c[key][-LAST:]))


def rounds_to_target(run, target, key="test_acc"):
    """First round whose trailing SMOOTH-round mean accuracy reaches the target; inf if never (censored)."""
    c = run["curve"]
    if run["status"] != "complete" or key not in c or len(c[key]) < SMOOTH:
        return np.inf
    ma = np.convolve(c[key], np.ones(SMOOTH) / SMOOTH, mode="valid")   # ma[i] covers rounds i+1 .. i+SMOOTH
    hit = np.where(ma >= target)[0]
    return float(hit[0] + SMOOTH) if len(hit) else np.inf


def groups(runs):
    g = {}
    for r in runs:
        g.setdefault((r["cfg"]["method"], r["cfg"]["alpha"]), []).append(r)
    return g


def write_table(path, header, rows):
    with open(path + ".csv", "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
    with open(path + ".md", "w") as f:
        f.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(x) for x in r) + " |\n")


def table1(runs, out):
    g = groups(runs)
    alphas = sorted({a for _, a in g})
    methods = [m for m in METHOD_ORDER if any(k[0] == m for k in g)]
    rows = []
    for m in methods:
        row = [LABEL[m]]
        for a in alphas:
            rs = g.get((m, a), [])
            vals = [final_acc(r) for r in rs]
            ok = [v for v in vals if not np.isnan(v)]
            div = sum(1 for r in rs if r["status"] != "complete")
            cell = f"{100 * np.mean(ok):.1f} ± {100 * np.std(ok, ddof=1):.1f}" if len(ok) > 1 else (f"{100 * ok[0]:.1f}" if ok else "n/a")
            row.append(cell + f" (n={len(rs)}" + (f", {div} diverged" if div else "") + ")")
        rows.append(row)
    write_table(os.path.join(out, "table1_final_test_accuracy"), ["method"] + [f"alpha={a:g}" for a in alphas], rows)


def table2(runs, targets, out):
    g = groups(runs)
    alphas = sorted({a for _, a in g})
    methods = [m for m in METHOD_ORDER if any(k[0] == m for k in g)]
    rows, long_rows = [], []
    for a in alphas:
        for m in methods:
            rs = g.get((m, a), [])
            row = [f"{a:g}", LABEL[m]]
            for tg in targets:
                vals = [rounds_to_target(r, tg) for r in rs]
                reached = [v for v in vals if np.isfinite(v)]
                med = float(np.median(vals)) if vals else np.inf
                row.append((f"{med:.0f}" if np.isfinite(med) else "not reached") + f" ({len(reached)}/{len(rs)} seeds reached)")
                for r, v in zip(rs, vals):
                    long_rows.append([a, m, r["cfg"]["seed"], tg, "" if not np.isfinite(v) else int(v)])
            rows.append(row)
    write_table(os.path.join(out, "table2_rounds_to_target"), ["alpha", "method"] + [f"target {100 * t:g}%" for t in targets], rows)
    with open(os.path.join(out, "table2_long.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["alpha", "method", "seed", "target", "round_or_blank_if_not_reached"]] + long_rows)


def table3(tuning_runs, out):
    """How much tuning matters: spread of validation accuracy across each method's tuning runs (alpha 0.5, seed 100)."""
    rows = []
    for m in METHOD_ORDER:
        rs = [r for r in tuning_runs if r["cfg"]["method"] == m and r["cfg"]["alpha"] == 0.5 and r["cfg"]["seed"] == 100]
        if not rs:
            continue
        sc = [float(np.mean(r["curve"]["val_acc"][-LAST:])) for r in rs if r["status"] == "complete" and r["curve"]]
        div = sum(1 for r in rs if r["status"] != "complete")
        if not sc:
            continue
        rows.append([LABEL[m], len(rs), f"{100 * max(sc):.1f}", f"{100 * np.median(sc):.1f}", f"{100 * min(sc):.1f}",
                     f"{100 * (max(sc) - np.median(sc)):.1f}", div])
    if rows:
        write_table(os.path.join(out, "table3_tuning_spread"),
                    ["method", "configurations tried", "best val acc (%)", "median", "worst completed", "best minus median (points)", "diverged"], rows)


def fig_partitions(runs, out):
    seen = {}
    for r in runs:
        if r["cfg"]["seed"] == 0 and r["cfg"]["alpha"] not in seen:
            seen[r["cfg"]["alpha"]] = r["dir"]
    if not seen:
        return
    alphas = sorted(seen)
    fig, axes = plt.subplots(1, len(alphas), figsize=(4.2 * len(alphas), 3.4), sharey=True, squeeze=False)
    cmap = plt.get_cmap("tab10")
    for ax, a in zip(axes[0], alphas):
        with open(os.path.join(seen[a], "partition.csv")) as f:
            rows = list(csv.DictReader(f))
        counts = np.array([[int(r[f"class{k}"]) for k in range(10)] for r in rows], dtype=float)
        frac = counts / counts.sum(1, keepdims=True)
        bottom = np.zeros(len(frac))
        for k in range(10):
            ax.bar(range(len(frac)), frac[:, k], bottom=bottom, color=cmap(k), width=0.9, label=str(k))
            bottom += frac[:, k]
        ax.set_title(f"alpha = {a:g}")
        ax.set_xlabel("client")
    axes[0][0].set_ylabel("share of client's data")
    axes[0][-1].legend(title="class", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_partitions.png"), dpi=200)
    plt.close(fig)


def fig_curves(runs, out):
    g = groups(runs)
    alphas = sorted({a for _, a in g})
    methods = [m for m in METHOD_ORDER if any(k[0] == m for k in g)]
    fig, axes = plt.subplots(1, len(alphas), figsize=(4.6 * len(alphas), 3.6), sharey=True, squeeze=False)
    for ax, a in zip(axes[0], alphas):
        for m in methods:
            group = g.get((m, a), [])
            rs = [r for r in group if r["status"] == "complete" and "test_acc" in r["curve"]]
            if not rs:
                continue
            lengths = {len(r["curve"]["test_acc"]) for r in rs}
            if len(lengths) != 1:
                raise ValueError("completed seed curves have different horizons")
            n = lengths.pop()
            stack = np.stack([r["curve"]["test_acc"] for r in rs])
            x = np.arange(1, n + 1)
            ax.plot(x, stack.mean(0), color=COLOR[m], label=f"{LABEL[m]} ({len(rs)}/{len(group)} complete)", lw=1.6)
            ax.fill_between(x, stack.min(0), stack.max(0), color=COLOR[m], alpha=0.18, lw=0)
        ax.set_title(f"alpha = {a:g}")
        ax.set_xlabel("round")
        ax.grid(alpha=0.25)
    axes[0][0].set_ylabel("test accuracy")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_test_accuracy_vs_round.png"), dpi=200)
    plt.close(fig)


def fig_seeds(runs, out):
    g = groups(runs)
    alphas = sorted({a for _, a in g})
    methods = [m for m in METHOD_ORDER if any(k[0] == m for k in g)]
    fig, axes = plt.subplots(len(alphas), len(methods), figsize=(3.0 * len(methods), 2.5 * len(alphas)), sharey=True, sharex=True, squeeze=False)
    for i, a in enumerate(alphas):
        for j, m in enumerate(methods):
            ax = axes[i][j]
            for r in g.get((m, a), []):
                if "test_acc" in r["curve"]:
                    ax.plot(r["curve"]["round"], r["curve"]["test_acc"], lw=1,
                            linestyle="-" if r["status"] == "complete" else ":",
                            label=f"seed {r['cfg']['seed']} ({r['status']})")
            ax.set_title(f"{LABEL[m]}, alpha={a:g}", fontsize=8)
            ax.grid(alpha=0.25)
    axes[0][0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig4_every_seed.png"), dpi=200)
    plt.close(fig)


def fig_sensitivity(tuning_runs, out, primary_best=None):
    rs = tuning_runs
    if not rs:
        return
    methods = [m for m in METHOD_ORDER if any(r["cfg"]["method"] == m for r in rs)]
    second = {"fedavg": "server_lr", "fedprox": "mu", "fedavgm": "server_lr", "fedadam": "server_lr", "fedyogi": "server_lr"}
    fig, axes = plt.subplots(1, len(methods) + 1, figsize=(3.6 * (len(methods) + 1), 3.4), squeeze=False)
    for ax, m in zip(axes[0], methods):
        mr = [r for r in rs if r["cfg"]["method"] == m and (m not in ("fedadam", "fedyogi") or abs(r["cfg"]["tau"] - 1e-3) < 1e-12)]
        ys = sorted({r["cfg"]["client_lr"] for r in mr})
        xs = sorted({r["cfg"][second[m]] for r in mr})
        grid = np.full((len(ys), len(xs)), np.nan)
        labels = {}
        for r in mr:
            v = float(np.mean(r["curve"]["val_acc"][-LAST:])) if r["status"] == "complete" else np.nan
            grid[ys.index(r["cfg"]["client_lr"]), xs.index(r["cfg"][second[m]])] = v
            labels[(ys.index(r["cfg"]["client_lr"]), xs.index(r["cfg"][second[m]]))] = "div" if r["status"] == "diverged" else f"{100*v:.0f}"
        ax.imshow(grid, vmin=0, vmax=1, cmap="viridis", origin="lower")
        ax.set_xticks(range(len(xs)), [f"{x:g}" for x in xs])
        ax.set_yticks(range(len(ys)), [f"{y:g}" for y in ys])
        ax.set_xlabel(second[m]); ax.set_ylabel("client_lr"); ax.set_title(LABEL[m], fontsize=9)
        for (i, j), v in np.ndenumerate(grid):
            ax.text(j, i, labels.get((i, j), "not run"), ha="center", va="center", color="k", fontsize=8)
    ax = axes[0][-1]
    for m in ("fedadam", "fedyogi"):
        pts = {}
        for r in rs:
            c = r["cfg"]
            if c["method"] == m and r["status"] == "complete" and (c["phase"] == "tuning" or c["tau"] != 1e-3):
                pts.setdefault(c["tau"], []).append((float(np.mean(r["curve"]["val_acc"][-LAST:])), c["client_lr"], c["server_lr"]))
        if len(pts) > 1:
            anchor = ((primary_best[m]["client_lr"], primary_best[m]["server_lr"])
                      if primary_best else max(pts.get(1e-3, [(0, 0, 0)]))[1:])
            line = sorted((t, [v for v, cl, sl in vs if (cl, sl) == anchor]) for t, vs in pts.items())
            line = [(t, v[0]) for t, v in line if v]
            if line:
                ax.plot([t for t, _ in line], [v for _, v in line], "o-", color=COLOR[m], label=LABEL[m])
    ax.set_xscale("log"); ax.set_xlabel("tau"); ax.set_ylabel("validation accuracy"); ax.set_title("tau check", fontsize=9); ax.legend(fontsize=8); ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_hyperparameter_sensitivity.png"), dpi=200)
    plt.close(fig)


def suggested_targets(best):
    root = best["_meta"]["tuning_root"]
    run = next(r for r in load_runs(root) if os.path.basename(r["dir"]) == best["fedavg"]["run"])
    v = run["curve"]["val_acc"]
    rounds = [max(5, int(np.ceil(f * len(v)))) for f in (0.3, 0.6, 0.9)]
    # Five-round trailing validation means, rounded down to 5 percentage points.
    values = [round(float(np.floor((np.mean(v[t-5:t]) + 1e-10) / 0.05) * 0.05), 2) for t in rounds]
    print("Primary FedAvg validation-only targets:", dict(zip(rounds, values)))
    if len(set(values)) != 3 or values != sorted(values) or not all(0 < t < 1 for t in values):
        raise ValueError("target rule did not yield three distinct increasing valid targets; document a protocol amendment before any final test evaluation")
    return {"targets": values, "primary_best_sha256": core.fingerprint(best),
            "source_run": best["fedavg"]["run"], "validation_rounds": rounds,
            "rule": "trailing-5 validation means at ceil(30/60/90% horizon), floor to 0.05"}


def validate_final_manifest(root):
    manifest = json.loads((Path(root) / "manifest.json").read_text())
    if manifest["phase"] != "final" or manifest["source_sha256"] != core.source_fingerprint():
        raise ValueError("final manifest phase/source mismatch")
    expected = manifest["jobs"]
    actual = {p.name for p in Path(root).iterdir() if p.is_dir() and not p.name.startswith("_")}
    if actual != set(expected):
        raise ValueError("missing or unexpected final runs; cannot report a complete comparison")
    for name, cfg in expected.items():
        if core.inspect_run(Path(root) / name, cfg) not in ("complete", "diverged"):
            raise ValueError(f"unfinished final run: {name}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["all", "suggest-targets", "freeze-targets"])
    p.add_argument("--runs", default="runs/primary_v1")
    p.add_argument("--tuning", default="tuning/base_v1")
    p.add_argument("--followups", default=None)
    p.add_argument("--best", default="best_configs_primary.json")
    p.add_argument("--targets", default="targets.json")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    best = sweep.load_primary(a.best, sweep.CORE_METHODS)
    if a.command in ("suggest-targets", "freeze-targets"):
        payload = suggested_targets(best)
        if a.command == "freeze-targets":
            with open(a.targets, "x") as f:
                json.dump(payload, f, indent=2)
            print("wrote", a.targets, "- record in NOTES.md and commit before final runs")
        return
    if Path(a.tuning).resolve() != Path(best["_meta"]["tuning_root"]).resolve():
        raise ValueError("analysis tuning root differs from primary evidence")
    tuning_runs = load_runs(a.tuning)
    validate_final_manifest(a.runs)
    os.makedirs(a.out, exist_ok=True)
    runs = load_runs(a.runs)
    if not runs:
        raise SystemExit(f"no finished runs in {a.runs}/")
    targets = sweep.validate_targets(a.targets, a.best)
    table1(runs, a.out)
    table2(runs, targets, a.out)
    table3(tuning_runs, a.out)
    fig_partitions(runs, a.out)
    fig_curves(runs, a.out)
    fig_seeds(runs, a.out)
    followups = load_runs(a.followups) if a.followups else []
    if any(r["cfg"]["phase"] != "sensitivity" for r in followups):
        raise ValueError("follow-up root contains a non-sensitivity run")
    fig_sensitivity(tuning_runs + followups, a.out, best)
    print("wrote tables and figures to", a.out)


if __name__ == "__main__":
    main()
