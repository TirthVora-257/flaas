"""Evaluate hypotheses H1-H4 from raw run CSVs under the decision rules in docs/PROTOCOL.md.

    python hypotheses.py --followups tuning/followups_v1 --out results/step8

Every number is recomputed from rounds.csv files with analyze.py's metric definitions
(final accuracy = mean of the last 5 rounds; rounds-to-target = first trailing-5-round mean
at or above the target, censored as infinity). Nothing is read from generated tables.
Writes table4_hypotheses.{md,csv} and table4_hypotheses_detail.json.

Descriptive only: three reporting seeds and one tuning seed; no significance testing.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import analyze
import sweep

ADAPTIVE = ("fedadam", "fedyogi")
TAUS = (1e-4, 1e-3, 1e-2)
GRID_SIZE = 9
TUNE_ALPHA, TUNE_SEED = 0.5, 100


def _close(a, b):
    return abs(float(a) - float(b)) < 1e-12


def _score(run):
    """Validation selection score: mean of the last five tuning rounds; NaN unless complete and finite."""
    v = analyze.final_acc(run, key="val_acc")
    return v if np.isfinite(v) else np.nan


def _pct(x):
    return None if x is None or not np.isfinite(x) else round(100 * float(x), 3)


def _median_rtt(runs, target):
    vals = [analyze.rounds_to_target(r, target) for r in runs]
    return (float(np.median(vals)) if vals else np.inf), sum(np.isfinite(v) for v in vals), len(vals)


def base_grid(tuning_runs, method):
    rs = [r for r in tuning_runs if r["cfg"]["method"] == method and r["cfg"]["phase"] == "tuning"
          and _close(r["cfg"]["alpha"], TUNE_ALPHA) and r["cfg"]["seed"] == TUNE_SEED]
    if len(rs) != GRID_SIZE:
        raise ValueError(f"{method}: expected {GRID_SIZE} base-grid runs, found {len(rs)}")
    return rs


def h1(final_runs, targets, alphas_required=(0.1, 1.0)):
    g = analyze.groups(final_runs)
    alphas = sorted({a for _, a in g})
    medians = {}
    for (m, a), rs in g.items():
        medians[f"{m}@{a:g}"] = [dict(zip(("median", "reached", "attempted"), _median_rtt(rs, t))) for t in targets]
    per_method = {}
    for m in ADAPTIVE:
        low = alphas_required[0]
        wins = []
        for i, t in enumerate(targets):
            fa, ad = medians[f"fedavg@{low:g}"][i]["median"], medians[f"{m}@{low:g}"][i]["median"]
            if np.isfinite(fa) and np.isfinite(ad) and ad < fa:
                wins.append(t)
        gaps = {f"{a:g}": [(medians[f"fedavg@{a:g}"][i]["median"] - medians[f"{m}@{a:g}"][i]["median"])
                           if np.isfinite(medians[f"fedavg@{a:g}"][i]["median"]) and np.isfinite(medians[f"{m}@{a:g}"][i]["median"])
                           else None for i in range(len(targets))] for a in alphas}
        per_method[m] = {"targets_faster_at_low_alpha": wins, "low_alpha_component_met": len(wins) >= 2,
                         "gap_fedavg_minus_method_rounds": gaps}
    missing = [a for a in alphas_required if not any(_close(a, x) for x in alphas)]
    low, high = (f"{a:g}" for a in alphas_required)
    if missing:
        met = [m for m in ADAPTIVE if per_method[m]["low_alpha_component_met"]]
        verdict = ("Partially evaluated (inconclusive): alpha " + ", ".join(f"{a:.1f}" for a in missing) + " not run. "
                   + (f"At alpha {low}, {' and '.join(analyze.LABEL[m] for m in met)} reached at least two targets in fewer median rounds than FedAvg."
                      if met else f"At alpha {low}, no adaptive method was faster than FedAvg on two or more targets."))
    else:
        # Full rule: on targets with finite medians for both methods at both alphas, the adaptive method is
        # faster at the low alpha and its gap is smaller at the high alpha, for at least two such targets.
        parts = []
        for m in ADAPTIVE:
            gl, gh = per_method[m]["gap_fedavg_minus_method_rounds"][low], per_method[m]["gap_fedavg_minus_method_rounds"][high]
            comparable = [i for i in range(len(targets)) if gl[i] is not None and gh[i] is not None]
            ok = [i for i in comparable if gl[i] > 0 and gh[i] < gl[i]]
            per_method[m]["comparable_targets"] = [targets[i] for i in comparable]
            per_method[m]["full_rule_met"] = len(ok) >= 2
            parts.append(f"{analyze.LABEL[m]}: " + ("met" if len(ok) >= 2 else
                         ("inconclusive (fewer than two comparable targets)" if len(comparable) < 2 else "not met")))
        verdict = "; ".join(parts)
    return {"alphas_run": alphas, "alphas_missing": missing, "targets": targets, "medians": medians,
            "per_method": per_method, "verdict": verdict}


def h2(tuning_runs, final_runs):
    scores, counts = {}, {}
    for m in sweep.CORE_METHODS:
        rs = base_grid(tuning_runs, m)
        sc = [_score(r) for r in rs]
        ok = [s for s in sc if np.isfinite(s)]
        scores[m], counts[m] = ok, {"attempted": len(rs), "completed": len(ok)}
    if not scores["fedavg"] or not all(scores[m] for m in ADAPTIVE):
        return {"counts": counts, "verdict": "Inconclusive: a method has no completed base-grid run"}
    G = max(scores["fedavg"]) - float(np.median(scores["fedavg"]))
    A = max(max(scores[m]) for m in ADAPTIVE) - max(scores["fedavg"])
    g = analyze.groups(final_runs)
    test_diff = {}
    for a in sorted({a for _, a in g}):
        fa = np.mean([analyze.final_acc(r) for r in g[("fedavg", a)]])
        test_diff[f"{a:g}"] = {m: _pct(np.mean([analyze.final_acc(r) for r in g[(m, a)]]) - fa) for m in ADAPTIVE}
    met = G > max(0.0, A)
    rel = ">" if met else "<="
    return {"G_points": _pct(G), "A_points": _pct(A), "counts": counts,
            "best_points": {m: _pct(max(scores[m])) for m in sweep.CORE_METHODS},
            "fedavg_median_points": _pct(float(np.median(scores["fedavg"]))),
            "final_test_diff_adaptive_minus_fedavg_points": test_diff, "criterion_met": met,
            "verdict": f"{'Met' if met else 'Not met'}: G = {100 * G:.3f} {rel} max(0, A = {100 * A:.3f}) points"}


def h3(final_runs, planned_seeds=3):
    g = analyze.groups(final_runs)
    out, verdicts = {}, []
    for a in sorted({a for _, a in g}):
        fa = [analyze.final_acc(r) for r in g[("fedavg", a)]]
        fp = [analyze.final_acc(r) for r in g[("fedprox", a)]]
        complete = (len(fa) == len(fp) == planned_seeds and all(np.isfinite(fa)) and all(np.isfinite(fp)))
        inside = complete and min(fa) <= float(np.mean(fp)) <= max(fa)
        out[f"{a:g}"] = {"fedprox_mean": _pct(np.mean(fp)), "fedavg_min": _pct(min(fa)), "fedavg_max": _pct(max(fa)),
                         "fedavg_completed": int(np.isfinite(fa).sum()), "fedprox_completed": int(np.isfinite(fp).sum()),
                         "planned_seeds": planned_seeds, "all_complete": bool(complete), "inside": bool(inside)}
        verdicts.append(None if not complete else inside)
    if any(v is None for v in verdicts):
        verdict = "Inconclusive: not all planned seeds completed"
    elif all(verdicts):
        verdict = "Met (descriptive overlap at every included alpha; not statistical equivalence)"
    else:
        verdict = "Not met at alpha " + ", ".join(a for a, v in zip(out, verdicts) if not v)
    return {"per_alpha": out, "verdict": verdict}


def h4(tuning_runs, followup_runs, best):
    def fixed(rs, method, **kw):
        return [r for r in rs if r["cfg"]["method"] == method and _close(r["cfg"]["alpha"], TUNE_ALPHA)
                and r["cfg"]["seed"] == TUNE_SEED and all(_close(r["cfg"][k], v) for k, v in kw.items())]
    fa_runs = fixed(base_grid(tuning_runs, "fedavg"), "fedavg", client_lr=best["fedavg"]["client_lr"])
    fa = {r["cfg"]["server_lr"]: _score(r) for r in fa_runs}
    fa_ok = len(fa) == 3 and all(np.isfinite(v) for v in fa.values())
    fa_range = max(fa.values()) - min(fa.values()) if fa_ok else np.nan
    res = {"fedavg": {"fixed_client_lr": best["fedavg"]["client_lr"], "scores_by_server_lr": {f"{k:g}": _pct(v) for k, v in sorted(fa.items())},
                      "range_points": _pct(fa_range), "complete": fa_ok}}
    verdicts = []
    for m in ADAPTIVE:
        cl, sl = best[m]["client_lr"], best[m]["server_lr"]
        pool = fixed(base_grid(tuning_runs, m), m, client_lr=cl, server_lr=sl) + fixed(followup_runs, m, client_lr=cl, server_lr=sl)
        sc = {}
        for t in TAUS:
            hits = [r for r in pool if _close(r["cfg"]["tau"], t)]
            if len(hits) > 1:
                raise ValueError(f"{m}: duplicate runs for tau={t}")
            sc[t] = _score(hits[0]) if hits else np.nan
        ok = all(np.isfinite(v) for v in sc.values()) and fa_ok
        rng = max(sc.values()) - min(sc.values()) if ok else np.nan
        more = bool(ok and rng > fa_range)
        res[m] = {"fixed_client_lr": cl, "fixed_server_lr": sl, "scores_by_tau": {f"{t:g}": _pct(v) for t, v in sc.items()},
                  "range_points": _pct(rng), "complete": bool(ok), "more_sensitive_than_fedavg": more}
        verdicts.append(f"{analyze.LABEL[m]}: " + ("inconclusive (missing or diverged value)" if not ok else
                        ("supported" if more else "not supported") + f" (tau range {100 * rng:.3f} vs FedAvg {100 * fa_range:.3f} points)"))
    res["verdict"] = "; ".join(verdicts)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", default="runs/primary_v1")
    p.add_argument("--tuning", default="tuning/base_v1")
    p.add_argument("--followups", default="tuning/followups_v1")
    p.add_argument("--best", default="best_configs_primary.json")
    p.add_argument("--targets", default="targets.json")
    p.add_argument("--out", default="results/step8")
    a = p.parse_args()
    best = sweep.load_primary(a.best, sweep.CORE_METHODS)
    if Path(a.tuning).resolve() != Path(best["_meta"]["tuning_root"]).resolve():
        raise ValueError("tuning root differs from primary evidence")
    analyze.validate_final_manifest(a.runs)
    targets = sweep.validate_targets(a.targets, a.best)
    tuning, final = analyze.load_runs(a.tuning), analyze.load_runs(a.runs)
    followups = analyze.load_runs(a.followups)
    if any(r["cfg"]["phase"] != "sensitivity" for r in followups):
        raise ValueError("follow-up root contains a non-sensitivity run")
    if any("test_acc" in r["curve"] for r in tuning + followups):
        raise ValueError("tuning or follow-up run contains test metrics")
    res = {"H1": h1(final, targets), "H2": h2(tuning, final), "H3": h3(final), "H4": h4(tuning, followups, best),
           "inputs": {"runs": a.runs, "tuning": a.tuning, "followups": a.followups, "best": a.best, "targets": a.targets}}

    lbl = analyze.LABEL
    h1r, h2r, h3r, h4r = res["H1"], res["H2"], res["H3"], res["H4"]
    def fmt_med(key):
        return ", ".join(f"{v['median']:.0f}" if np.isfinite(v["median"]) else "censored" for v in h1r["medians"][key])
    rows = [
        ["H1", "Adaptive faster than FedAvg at alpha 0.1 on >= 2 targets, with a smaller gap at alpha 1.0",
         "; ".join(f"{lbl[m]} {fmt_med(m + '@0.1')} vs FedAvg {fmt_med('fedavg@0.1')} median rounds at alpha 0.1" for m in ADAPTIVE)
         + f" (targets {', '.join(f'{100 * t:g}%' for t in targets)}); seeds reaching each target: "
         + ", ".join(sorted({f"{v['reached']}/{v['attempted']}" for meds in h1r["medians"].values() for v in meds})),
         h1r["verdict"]],
        ["H2", "G = best minus median FedAvg grid score exceeds max(0, A), A = best adaptive minus best FedAvg (alpha 0.5, seed 100)",
         f"G = {h2r['G_points']:.3f}, A = {h2r['A_points']:.3f} points; " +
         ", ".join(f"{lbl[m]} {c['completed']}/{c['attempted']}" for m, c in h2r["counts"].items()) + " base runs completed",
         h2r["verdict"]],
        ["H3", "Mean FedProx final accuracy inside FedAvg seed min-max at each alpha",
         "; ".join(f"alpha {a}: {v['fedprox_mean']:.3f}% in [{v['fedavg_min']:.3f}, {v['fedavg_max']:.3f}]%, "
                   f"{v['fedavg_completed']}+{v['fedprox_completed']}/{2 * v['planned_seeds']} complete" for a, v in h3r["per_alpha"].items()),
         h3r["verdict"]],
        ["H4", "Validation range over tau {1e-4, 1e-3, 1e-2} exceeds FedAvg range over its 3 server LRs",
         f"FedAvg {h4r['fedavg']['range_points']:.3f}; " + "; ".join(f"{lbl[m]} {h4r[m]['range_points']:.3f}" for m in ADAPTIVE) + " points",
         h4r["verdict"]],
    ]
    os.makedirs(a.out, exist_ok=True)
    analyze.write_table(os.path.join(a.out, "table4_hypotheses"), ["hypothesis", "decision rule (PROTOCOL.md)", "evidence", "verdict"], rows)

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.integer):
            return int(o)
        return o
    with open(os.path.join(a.out, "table4_hypotheses_detail.json"), "w") as f:
        json.dump(clean(res), f, indent=2)
    for r in rows:
        print(f"{r[0]}: {r[3]}")
    print("wrote table4_hypotheses.{md,csv} and table4_hypotheses_detail.json to", a.out)


if __name__ == "__main__":
    main()
