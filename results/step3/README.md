# Step 3 verification results

Recorded 2026-12-12T17:53:36.303246+05:30. Source commit: `e8793353a17087e363d10e7d11657ab10e58332c`.

**Synthetic CPU verification only. No CIFAR-10 training, test accuracy or compute-profile choice is established here.**

- Tests: 38 executed; 0 failures, 0 errors, 0 skipped. JUnit suite wall time: 16.562 s. See [raw test output](tests.txt) and [JUnit results](tests.xml).
- Dependency check: passed. [Output](dependencies.txt).
- Tuning dry run: 36 planned jobs; no data loaded. [Output](tuning_dry_run.txt).
- Default model: 141,034 parameters; theoretical upload 5,641,360 bytes/round for ten clients.
- Synthetic benchmark: CPU, two threads, 800 training / 100 validation / zero test examples, width 8 (9,346 parameters), five clients, three sampled, two rounds/run, three measured repetitions per method after one warmup run.

| Method | Measured rounds | Median seconds/round | Observed range (seconds) |
| --- | --- | --- | --- |
| fedavg | 6 | 0.325 | 0.313-0.364 |
| fedprox | 6 | 0.338 | 0.324-0.352 |
| fedadam | 6 | 0.350 | 0.319-0.473 |
| fedyogi | 6 | 0.336 | 0.312-0.337 |

Raw timings: [benchmarks.csv](benchmarks.csv). Exact versions, command wall times, source hash and peak memory scope: [summary.json](summary.json). All synthetic run configs, partitions, per-round metrics and terminal statuses are retained in `synthetic_runs/`; warmups are separate and excluded from reported timing summaries.

Screenshots `verification.png` and `benchmarks.png` capture the generated HTML evidence report (`report.html`), not an application terminal. The HTML is generated from these actual measurements. Timing is descriptive for this small synthetic workload and must not be extrapolated to full CIFAR-10 or used to rank research performance.

To reproduce, run `python scripts/verify_step3.py --out results/step3-new-attempt` in the validated environment. The runner refuses nonempty output directories. The snapshot can be captured with `scripts/capture_step3.cjs` using Playwright and installed Chrome; these are capture tools, not training dependencies.

Note (14 Dec 2026): the JUnit file `tests.xml` had its machine hostname replaced with `redacted-host` to remove a personal name. Its SHA-256 therefore no longer matches the value recorded in `artifact-sha256.json`; the test counts and timings are unchanged.
