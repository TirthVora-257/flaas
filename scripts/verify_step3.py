"""Save measured synthetic verification evidence; never download CIFAR-10."""
import argparse
import csv
from datetime import datetime
import html
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import fl_core as core
import sweep


def synthetic():
    generator = torch.Generator().manual_seed(0)
    data = {}
    for name, n in [("train", 800), ("val", 100)]:
        y = torch.arange(n) % 10
        data[f"x_{name}"] = torch.randn(n, 3, 32, 32, generator=generator) + y.view(-1, 1, 1, 1).float() * .15
        data[f"y_{name}"] = y.long()
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/step3")
    args = p.parse_args()
    os.chdir(ROOT)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit("use an empty evidence folder to preserve previous attempts")
    torch.set_num_threads(2)
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "MPLCONFIGDIR": str(ROOT / ".mplconfig")}
    summary = {"timestamp_ist": datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(),
               "scope": "Synthetic CPU verification only; not CIFAR-10 training or a compute-profile estimate",
               "git_commit": core._git_commit(), "source_sha256": core.source_fingerprint(),
               "platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
               "packages": {p: importlib.metadata.version(p) for p in ("torch", "torchvision", "numpy", "matplotlib", "pytest")},
               "cpu_threads": torch.get_num_threads(), "commands": []}
    def run(label, arguments):
        start = time.perf_counter()
        result = subprocess.run([sys.executable, *arguments], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        elapsed = time.perf_counter() - start
        (out / f"{label}.txt").write_text(result.stdout)
        summary["commands"].append({"label": label, "argv": [sys.executable, *arguments], "exit_code": result.returncode, "wall_s": elapsed})
        print(f"{label}: exit={result.returncode}, wall={elapsed:.3f}s", flush=True)
        if result.returncode:
            (out / "failed_attempt.json").write_text(json.dumps(summary, indent=2))
            raise SystemExit(result.stdout)
        return result.stdout
    run("dependencies", ["-m", "pip", "check"])
    test_text = run("tests", ["-m", "pytest", "-q", "tests", "--durations=10", f"--junitxml={out / 'tests.xml'}"])
    xml = ET.parse(out / "tests.xml").getroot()
    suites = list(xml.iter("testsuite"))
    summary["tests"] = {key: sum(int(s.get(key, 0)) for s in suites) for key in ("tests", "failures", "errors", "skipped")}
    summary["tests"]["suite_wall_s"] = sum(float(s.get("time", 0)) for s in suites)
    dry = run("tuning_dry_run", ["sweep.py", "tune", "--dry_run", "--device", "cpu"])
    summary["planned_primary_tuning_jobs"] = sum("would run" in line for line in dry.splitlines())
    summary["default_model_parameters"] = sum(p.numel() for p in core.SmallCNN().parameters())
    summary["default_upload_bytes_per_round"] = summary["default_model_parameters"] * 4 * 10
    data = synthetic()
    measurements = []
    for method in sweep.CORE_METHODS:
        for repeat in range(4):  # repeat 0 is a separately retained warmup
            cfg = dict(method=method, alpha=.5, seed=0, rounds=2, n_clients=5, clients_per_round=3,
                       width=8, batch_size=16, eval_batch_size=100, client_lr=.05,
                       server_lr=.05 if method in ("fedadam", "fedyogi") else 1., mu=.01 if method == "fedprox" else 0.)
            folder = out / "synthetic_runs" / ("_warmup" if repeat == 0 else "measured") / f"{method}_repeat{repeat}"
            start = time.perf_counter()
            result = core.run_experiment(cfg, data, str(folder), torch.device("cpu"), quiet=True)
            total = time.perf_counter() - start
            if result["status"] != "complete":
                raise RuntimeError(f"synthetic verification failed: {folder}")
            with (folder / "rounds.csv").open() as f:
                rows = list(csv.DictReader(f))
            if repeat:
                measurements.append({"method": method, "repeat": repeat, "run_wall_s": total,
                    "round1_s": float(rows[0]["wall_s"]), "round2_s": float(rows[1]["wall_s"]),
                    "path": str(folder)})
        print(f"synthetic benchmark completed: {method}", flush=True)
    with (out / "benchmarks.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(measurements[0]))
        writer.writeheader()
        writer.writerows(measurements)
    summary["benchmark_setup"] = {"device": "cpu", "data": "synthetic", "training_examples": 800,
        "validation_examples": 100, "test_examples": 0, "width": 8, "parameters": sum(p.numel() for p in core.SmallCNN(width=8).parameters()),
        "clients": 5, "clients_per_round": 3, "rounds_per_run": 2, "batch_size": 16, "seed": 0,
        "repeats": 3, "warmup_runs_per_method": 1, "thread_count": 2}
    stats = []
    for method in sweep.CORE_METHODS:
        rows = [r for r in measurements if r["method"] == method]
        rounds = [r[k] for r in rows for k in ("round1_s", "round2_s")]
        stats.append({"method": method, "measured_rounds": len(rounds), "median_round_s": statistics.median(rounds),
            "min_round_s": min(rounds), "max_round_s": max(rounds),
            "mean_run_wall_s": statistics.mean(r["run_wall_s"] for r in rows)})
    summary["benchmarks"] = stats
    summary["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if sys.platform == "darwin" else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    summary["peak_rss_scope"] = "verification parent process including imports and synthetic benchmark; excludes child pytest process"
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    table = "\n".join(f"| {r['method']} | {r['measured_rounds']} | {r['median_round_s']:.3f} | {r['min_round_s']:.3f}-{r['max_round_s']:.3f} |" for r in stats)
    (out / "README.md").write_text(f"""# Step 3 verification results

Recorded {summary['timestamp_ist']}. Source commit: `{summary['git_commit']}`.

**Synthetic CPU verification only. No CIFAR-10 training, test accuracy or compute-profile choice is established here.**

- Tests: {summary['tests']['tests']} executed; {summary['tests']['failures']} failures, {summary['tests']['errors']} errors, {summary['tests']['skipped']} skipped. JUnit suite wall time: {summary['tests']['suite_wall_s']:.3f} s. See [raw test output](tests.txt) and [JUnit results](tests.xml).
- Dependency check: passed. [Output](dependencies.txt).
- Tuning dry run: {summary['planned_primary_tuning_jobs']} planned jobs; no data loaded. [Output](tuning_dry_run.txt).
- Default model: {summary['default_model_parameters']:,} parameters; theoretical upload {summary['default_upload_bytes_per_round']:,} bytes/round for ten clients.
- Synthetic benchmark: CPU, two threads, 800 training / 100 validation / zero test examples, width 8 ({summary['benchmark_setup']['parameters']:,} parameters), five clients, three sampled, two rounds/run, three measured repetitions per method after one warmup run.

| Method | Measured rounds | Median seconds/round | Observed range (seconds) |
| --- | --- | --- | --- |
{table}

Raw timings: [benchmarks.csv](benchmarks.csv). Exact versions, command wall times, source hash and peak memory scope: [summary.json](summary.json). All synthetic run configs, partitions, per-round metrics and terminal statuses are retained in `synthetic_runs/`; warmups are separate and excluded from reported timing summaries.

Screenshots `verification.png` and `benchmarks.png` capture the generated HTML evidence report (`report.html`), not an application terminal. The HTML is generated from these actual measurements. Timing is descriptive for this small synthetic workload and must not be extrapolated to full CIFAR-10 or used to rank research performance.

To reproduce, run `python scripts/verify_step3.py --out results/step3-new-attempt` in the validated environment. The runner refuses nonempty output directories. The snapshot can be captured with `scripts/capture_step3.cjs` using Playwright and installed Chrome; these are capture tools, not training dependencies.
""")
    rows_html = "".join(f"<tr><td>{r['method']}</td><td>{r['measured_rounds']}</td><td>{r['median_round_s']:.3f}</td><td>{r['min_round_s']:.3f}–{r['max_round_s']:.3f}</td></tr>" for r in stats)
    report = f"""<!doctype html><html><head><meta charset="utf-8"><title>FLaaS Step 3 evidence</title><style>
body{{font:17px/1.5 system-ui;background:#edf1f5;color:#172b40;margin:0;padding:30px}}section{{background:white;padding:32px;border-radius:12px;margin:0 auto 24px;max-width:1050px}}h1,h2{{margin:0 0 12px}}.tag{{color:#655214;background:#fff2cc;padding:10px 16px}}pre{{font:13px/1.6 monospace;background:#f2f5f8;white-space:pre-wrap;word-break:break-word;padding:16px}}table{{border-collapse:collapse;width:100%}}td,th{{padding:12px;text-align:left;border-bottom:1px solid #ccd6df}}.facts{{display:flex;gap:24px;margin:24px 0}}.fact{{background:#e8f3ed;padding:18px;flex:1}}small{{color:#526273}}
</style></head><body><section id="verification"><h1>FLaaS · Step 3 verification</h1><p class="tag">Synthetic verification only — no CIFAR-10 research results</p><small>{html.escape(summary['timestamp_ist'])} · Source {summary['git_commit'][:12]}</small><div class="facts"><div class="fact"><b>{summary['tests']['tests']} tests</b><br>0 failures / 0 errors</div><div class="fact"><b>{summary['planned_primary_tuning_jobs']} tuning jobs</b><br>Dry run only</div><div class="fact"><b>Dependencies valid</b><br>pip check passed</div></div><p>Validation-only tuning, equal-budget selection, output protection, frozen-input gates and analysis regression checks.</p><pre>{html.escape(test_text)}</pre></section><section id="benchmarks"><h2>Synthetic CPU timing benchmark</h2><p class="tag">Not a CIFAR-10 runtime estimate or an optimizer-quality comparison</p><p>800 training / 100 validation examples · width 8 · 5 clients / 3 per round<br>2 CPU threads · 2 rounds/run · 3 measured repetitions + 1 excluded warmup/method</p><table><tr><th>Method</th><th>Measured rounds</th><th>Median seconds/round</th><th>Observed range</th></tr>{rows_html}</table><p>Default research model: {summary['default_model_parameters']:,} parameters.<br>Theoretical upload: {summary['default_upload_bytes_per_round']:,} bytes/round for 10 clients.</p><p>Python {summary['python']} · torch {summary['packages']['torch']} · NumPy {summary['packages']['numpy']}<br>{html.escape(summary['platform'])}</p><small>Source: benchmarks.csv, summary.json and retained synthetic run logs. Round timers exclude setup; benchmark run wall times are recorded separately.</small></section></body></html>"""
    (out / "report.html").write_text(report)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
