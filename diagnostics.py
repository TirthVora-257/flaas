"""Descriptive per-run diagnostics for the Discussion, computed from raw final-run CSVs.

Not a selection or tuning input: every quantity here is read after the frozen final runs
completed. The test-curve peak is an oracle value, reported only to show how far the
last-five-round mean sits below a run's own best round; it is not a performance estimate.
"""
import argparse
import csv
import os
import statistics as st

from analyze import LABEL, final_acc, load_runs, validate_final_manifest, write_table

WINDOW = 20  # late-training window, in rounds


def run_rows(run):
    with open(os.path.join(run["dir"], "rounds.csv")) as f:
        raw = list(csv.DictReader(f))
    test = [100 * float(r["test_acc"]) for r in raw]
    late = raw[-WINDOW:]
    t_late = test[-WINDOW:]
    peak = max(range(len(test)), key=lambda i: test[i])
    last5 = 100 * final_acc(run)
    return {
        "method": run["cfg"]["method"],
        "alpha": run["cfg"]["alpha"],
        "seed": run["cfg"]["seed"],
        "rounds": len(test),
        "final_last5_pct": round(last5, 3),
        "late_mean_abs_round_change_pts": round(st.mean(abs(t_late[i] - t_late[i - 1]) for i in range(1, len(t_late))), 3),
        "late_sd_pts": round(st.stdev(t_late), 3),
        "test_peak_pct_oracle": round(test[peak], 3),
        "test_peak_round_oracle": peak + 1,
        "peak_minus_last5_pts": round(test[peak] - last5, 3),
        "late_mean_client_update_norm": round(st.mean(float(r["client_drift"]) for r in late), 4),
        "late_mean_aggregate_update_norm": round(st.mean(float(r["update_norm"]) for r in late), 4),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", default="runs/primary_v1")
    p.add_argument("--out", default="results/step8")
    a = p.parse_args()
    validate_final_manifest(a.runs)
    runs = [r for r in load_runs(a.runs) if r["status"] == "complete"]
    rows = sorted((run_rows(r) for r in runs), key=lambda r: (float(r["alpha"]), list(LABEL).index(r["method"]), int(r["seed"])))
    assert len(rows) == 24, f"expected 24 complete final runs, found {len(rows)}"
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "table5_diagnostics_long.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = []
    for alpha in sorted({r["alpha"] for r in rows}, key=float):
        for m in LABEL:
            g = [r for r in rows if r["method"] == m and r["alpha"] == alpha]
            if not g:
                continue
            ch = [r["late_mean_abs_round_change_pts"] for r in g]
            gap = [r["peak_minus_last5_pts"] for r in g]
            cu = [r["late_mean_client_update_norm"] for r in g]
            summary.append([alpha, LABEL[m], f"{min(ch):.2f}–{max(ch):.2f}", f"{min(gap):.2f}–{max(gap):.2f}", f"{min(cu):.3f}–{max(cu):.3f}"])
    write_table(os.path.join(a.out, "table5_diagnostics"),
                ["alpha", "Method", f"Mean absolute round-to-round change, last {WINDOW} rounds (pts, seed range)",
                 "Test peak minus last-5 mean (pts, oracle, seed range)", f"Mean client-update L2 norm, last {WINDOW} rounds (seed range)"],
                summary)
    print(f"wrote {a.out}/table5_diagnostics.{{md,csv}} and table5_diagnostics_long.csv")


if __name__ == "__main__":
    main()
