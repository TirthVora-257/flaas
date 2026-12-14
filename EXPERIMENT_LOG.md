# FLaaS experiment and progress log

Keep detailed evidence here. Keep concise, append-only protocol decisions in `NOTES.md`. Do not replace pending fields with estimates presented as measurements.

## Current verified status - 12 December 2026

- Reviewed the final implementation/paper plan and the current source files; findings are in `REVIEW_FINDINGS.md`.
- Current source root: `implementation_part2`; older pilot: `implementation_part1`.
- Existing synthetic suite: **11 passed, 1 warning in 11.29 seconds** using the old Python environment plus temporary pytest. Exact command and limitations are in the review.
- Model parameter count: **141,034**, verified by instantiation.
- Tuning CLI dry run: **36 jobs planned**, zero already finished; no training executed. Command: `../implementation_part1/venv/bin/python sweep.py tune --tune_rounds 50 --tuning_root tuning/base_v1 --dry_run`, from `implementation_part2`.
- CIFAR-10 timing, training, tuning, final evaluation and generated research results: **not run in this review**.
- Git/GitHub initialization and publication: **not performed**.
- Scientific implementation files, original README, NOTES and requirements: **not changed by this review**.

## Milestone tracker

| Milestone | Status | Evidence / next action |
| --- | --- | --- |
| Source and plan review | Complete | `REVIEW_FINDINGS.md` |
| Existing synthetic tests | Passed with protocol regressions | 38 passed; JUnit 16.562 s; `results/step3/tests.xml` |
| GitHub and initial commit | Complete | Private repository: https://github.com/TirthVora-257/flaas; initial commit `608bedc`, branch `main` |
| Clean environment and lockfile | Complete | `.venv`, `requirements-lock.txt`; Python 3.14.7, Apple M4, MPS available |
| Protocol corrections | Complete | Protocol 1.0, source commit `e879335`, 38 passing tests; profile choice was pending step 4 at the time (resolved: profile B). PROTOCOL.md still carries that pending sentence because it is fingerprinted; see the step 12 note |
| Measured pilot and profile | Complete | Apple M4 MPS, profile B, evaluation batch 500. [Measured evidence](results/step4/README.md). |
| Primary tuning | Complete | All 36 base configurations finished and four winners selected |
| Winners and targets frozen | Complete | `best_configs_primary.json` and `targets.json` |
| Final runs | Complete | 24/24 complete, 100 rounds each; 2 interrupted attempts preserved under `runs/primary_v1/_interrupted/`; outputs in `results/step7/` |
| Sensitivity checks | Complete | 7/7 validation-only follow-ups complete in `tuning/followups_v1/`; no divergence; outputs in `results/step8/`; primary winners unchanged |
| Audited tables and figures | Complete; registers filled | `results/step8/` (tables 1–5, figures 1–4); `hypotheses.py` recomputes H1–H4 and `diagnostics.py` writes Table 5 from raw CSVs |
| Results summary and paper draft | All sections drafted | `docs/PAPER_DRAFT.md`: Abstract, Introduction, Setup, Methods, Results (Tables 1–5), Discussion and limitations, Related Work, References; final citation/number pass and conference-template conversion remain |
| Status reconciliation | Complete (step 12) | README, START_AND_RUN.md, this log and Makefile corrected; `make figures` reproduces all 13 committed table files; PROTOCOL.md left unedited (fingerprinted) |
| Final review | Complete (step 13) | Numbers, citations, exhibits and repository contents checked; fresh clone reproduces all 17 exhibits; open user decisions listed in the step 13 section |

## Step 3 completion - 12 December 2026, verification started 17:53 IST

- Scientific source/protocol commit: `e8793353a17087e363d10e7d11657ab10e58332c`. This commit was created before the saved verification/benchmark run so every retained synthetic run points to its owning code.
- Implemented validation-only pilots, tuning and sensitivity; exactly nine eligible primary configurations per method; separate follow-ups; valid-complete winner selection; frozen target/winner gates before final test loading; configuration/source/runtime/device checks; explicit archival/restart; finite-metric failure reasons; manifest-aware analysis; and completed-seed curves without failed-seed truncation.
- Added `docs/PROTOCOL.md` with precise H1-H4 definitions and target/censoring rules, and `docs/PAPER_DRAFT.md` with Setup and Methods. No empirical research results are claimed.
- Final saved test run: **38 passed**, zero failures/errors/skips. JUnit suite duration **16.562 s**; pytest display **16.57 s**; parent-measured command wall time **17.595 s**. Dependency check passed. Tuning dry run listed **36 jobs** and loaded no data.
- Synthetic benchmark: two CPU threads, 800 training / 100 validation / zero test examples, width 8 (**9,346 parameters**), five clients / three participants, batch 16, two rounds/run, one warmup plus three measured repeats per primary method. All **16 attempts** completed; **24 measured rounds** exclude eight warmup rounds.
- Median seconds/round: FedAvg **0.325**, FedProx **0.338**, FedAdam **0.3505**, FedYogi **0.336**. Observed individual-round range across methods: **0.312-0.473 s**. These small-workload measurements are not CIFAR-10 runtime estimates and do not select the compute profile.
- Verification parent-process peak RSS: **329,351,168 bytes (314.094 MiB)**; includes imports and synthetic benchmark, excludes the pytest child. Default research model: **141,034 parameters**, analytical upload **5,641,360 bytes/round** for ten clients.
- Artifacts: `results/step3/README.md`, `summary.json`, `benchmarks.csv`, raw test/dependency/dry-run logs, JUnit XML, 16 sets of synthetic run artifacts, `report.html`, `verification.png`, `benchmarks.png` and `artifact-sha256.json`. Screenshots are captures of the measured HTML report, not fabricated terminal screenshots. Both images were visually inspected.
- Capturing screenshots used temporary Playwright tooling under `/tmp/flaas-capture` and installed Chrome; no training dependencies were added. `.venv` and scientific dependencies remain unchanged.
- Confirmed all retained synthetic configs reference the same source hash/commit and have no test columns; no CIFAR-10 `data/` directory exists.
- Updated the Google lab notebook with status, revised hypothesis rules, benchmark limitations and evidence links: https://docs.google.com/document/d/1HrCOOqiouHOwg4Y64fCAqpVFg6vtq3UUYucxQdXXlQw/edit?tab=t.0.
- Next: **step 4**. Measure validation-only CIFAR-10 pilot timing, memory and learning behavior across the four methods, then select and commit a compute profile before tuning. Real-data accuracy/timing and accelerator training remain unverified.

## Step 4 validation pilot and profile decision, 12–13 December 2026 IST

Four three-round CIFAR-10 validation pilots completed on Apple M4 MPS at alpha 0.5, seed 0 and evaluation batch 500. The 45,000/5,000 train/validation tensors and identical partitions were verified. The 10,000-image holdout remains reserved for final evaluation. Run code was commit `3e34d02` and the run metadata flags newly created evidence files in the working tree. The scientific source was unchanged during the pilots.

| Method | Steady seconds/round | Round 3 validation accuracy | Peak footprint (GiB) |
| --- | --- | --- | --- |
| FedAvg | 15.32 | 22.84% | 4.14 (repeat) |
| FedProx | 16.41 | 22.86% | 4.01 |
| FedAdam | 15.17 | 23.40% | 4.08 |
| FedYogi | 15.25 | 23.42% | 4.26 |

Steady timing averages rounds 2 and 3. Setup took 1,311.08 seconds including the initial download. The 10,000-example inference proxy took a warm median of 3.200 seconds using two validation passes. Peak footprint comes from macOS `time -l`. A duplicate retry was rejected by the output guard, but it replaced FedAvg’s first console log. A fresh run recovered memory evidence and measured 19.76 steady seconds per round. All original CSVs were preserved.

Profile B is frozen for the current project plan. Its estimate is 20.26 hours primary, 22.83 hours with all follow-ups, and 26.26 hours after a 15% runtime buffer. Substituting the slower FedAvg repeat yields 27.89 buffered hours. Profile A reached 33.44 buffered hours. Profile B omits alpha 1.0 and keeps all methods, seeds, and round horizons fixed. H1 is partially evaluated. Estimates use the pilot partition and a proxy for extra final-evaluation cost. See the [pilot report and screenshots](results/step4/README.md) for raw logs, data source and profile calculations.

Step 5 starts with a 36-job tuning grid at alpha 0.5, seed 100 and 50 rounds per job. Use `--device mps --eval_batch_size 500` for the tuning run. Pass `--eval_batch_size 500` to `pick-best` and to subsequent follow-ups and finals. Primary tuning has yet to start.

## Step 5 primary tuning launch, 13 December 2026 IST

Started at 02:01:53 IST on Apple M4 MPS. The manifest at `tuning/base_v1/manifest.json` contains 36 configurations with 50 rounds each, alpha 0.5, seed 100 and evaluation batch 500. The first FedAvg job logged validation accuracy 10.84% and a round time of 18.6 s. Its CSV schema was checked for validation-only output.

The local runner writes progress to `scratch/step5/console.log`. It selects winners after a successful sweep and records the sweep and selection exit codes in `scratch/step5/status.txt`. A successful selection writes `best_configs_primary.json`. Terminal run counts and winning scores remain pending while the sweep runs. Freeze the targets in step 6 after reviewing the completed sweep and winners.

## Steps 5 and 6 completion, 13 December 2026 IST

The base sweep and winner selection finished at 09:23:53 IST, 7 h 22 min after launch. All 36 configurations completed 50 rounds, with 0 diverged and 0 unfinished. All 1,800 logged rounds have validation-only schemas. The median completed job took 715.699 seconds, and the sum of run wall times was 7.364 hours. The grid, status files and round logs are in `tuning/base_v1/`.

| Method | Client LR | Server LR | Method parameter | Mean validation accuracy, rounds 46–50 |
| --- | ---: | ---: | --- | ---: |
| FedAvg | 0.03 | 1.00 | | 53.340% |
| FedProx | 0.03 | 1.00 | mu = 0.001 | 53.292% |
| FedAdam | 0.10 | 0.03 | tau = 0.001 | 57.744% |
| FedYogi | 0.10 | 0.03 | tau = 0.001 | 57.448% |

At 09:32 IST, `analyze.py freeze-targets --tuning tuning/base_v1` applied the protocol rule to the winning FedAvg validation curve. The trailing-five-round means at rounds 15, 30 and 45 were 35.872%, 43.948% and 48.600%. Flooring each to five percentage points yielded **35%, 40% and 45%**. They are distinct and increasing. `targets.json` records the run, round indices, rule and SHA-256 binding to `best_configs_primary.json`.

Profile B final scope is 24 jobs, four methods at alpha 0.1 and 0.5 across seeds 0–2, 100 rounds each. Final training and test evaluation were pending step 7 at this point (completed 14 December; see the Step 7 sections).

## Step 7 final comparison launch, 13 December 2026 IST

Started at 09:33:54 IST on Apple M4 MPS under commit `ec5af3b`. The manifest `runs/primary_v1/manifest.json` lists 24 Profile B jobs (four methods, alpha 0.1 and 0.5, seeds 0–2, 100 rounds each). The runner uses evaluation batch 500, the committed primary winners and frozen targets of 35%, 40% and 45%.

`caffeinate` holds an idle-sleep prevention assertion while Python runs. Live progress is in `scratch/step7/console.log`. The wrapper writes the exit code to `scratch/step7/status.txt`. Record terminal outcomes and final duration after the sweep finishes. The pilot-based estimate for the final stage is about 12.5 hours.

The final sweep was paused for travel after two completed jobs (FedAvg and FedProx at alpha 0.1, seed 0). FedAdam at the same setting saved 32 rounds before the interrupt. The wrapper recorded exit 130 and the sleep assertion cleared. Resume with `--restart-incomplete` to archive the partial attempt and restart that job.

The sweep resumed at 12:33:37 IST on 13 December with `--restart-incomplete`. It skipped two completed jobs and queued 22. The 32-round FedAdam attempt is preserved under `runs/primary_v1/_interrupted/`. Its replacement started at round 1.

At 15:55:21 IST on 13 December, the sweep stopped after FedAvg at alpha 0.1, seed 2 wrote its terminal completion status. All nine completed runs were verified to contain 100 rounds each. The next FedProx job at the same setting wrote its configuration and partition files before the interrupt and had zero saved rounds. Resume with `--restart-incomplete` to archive those setup files and run the 15 remaining jobs. The sweep exited with status 130 and its idle-sleep assertion cleared.

The first resume at 22:07 IST rejected the empty FedProx configuration left by the boundary interrupt. That setup-only folder was preserved at `runs/primary_v1/_interrupted/fedprox_a0.1_s2_boundary_setup`. The retry at 22:07:43 IST skipped nine completed jobs and started the remaining 15 with a fresh FedProx run at alpha 0.1, seed 2.

## Step 7 final comparison completed, 14 December 2026 IST

The final sweep is complete. Manifest validation and per-run status files confirm all 24 expected jobs are present and terminal; all have `status=complete`, `rounds_done=100`, and no failure reason. The 2,400 final rounds are recorded in `runs/primary_v1/`. The sum of the 24 recorded `wall_total_s` values is 11.46 hours of aggregate job time; because the sweep ran serially across multiple sessions, this sum is not the sweep's calendar elapsed time.

`analyze.py all --out results/step7` generated final-accuracy and rounds-to-target tables plus partition, accuracy-curve, seed-level and sensitivity figures. All 3 seeds reached each frozen target (35%, 40%, 45%) for every method/alpha group. Final accuracy is the per-seed mean over rounds 96–100, then group mean ± sample SD. At alpha 0.5: FedYogi 68.7 ± 1.3%, FedAdam 68.4 ± 2.2%, FedAvg 63.6 ± 0.7%, FedProx 63.6 ± 0.7%. At alpha 0.1: FedYogi 54.7 ± 7.2%, FedAdam 54.8 ± 8.3%, FedAvg 54.0 ± 2.9%, FedProx 54.0 ± 2.9%. Treat these as descriptive results only (three seeds); do not infer statistical significance or generalize beyond this dataset, model and protocol.

The analysis emitted a Matplotlib warning that no sensitivity-plot legend artists were available. The primary result tables and other plots were written successfully; this warning means the sensitivity panel did not contain a plotted comparison and should not be described as a completed follow-up sensitivity study. Primary results: `results/step7/`.

## Step 8 sensitivity follow-up, 14 December 2026 IST

Launched at 14:09:22 IST from commit `a1413c7` on Apple M4 MPS, evaluation batch 500, with `caffeinate -i scratch/step8/run_step8.sh`. Dry runs listed 3 `extend` jobs and 4 `tau` jobs; `extend` exited 0 at 14:50:22, `tau` at 19:23:51 and `analyze.py all --followups tuning/followups_v1 --out results/step8` at 19:23:55. All 7 runs are `complete` with 50 rounds and no failure reason. Every follow-up run records the same source hash (`7ffa903c8f8e…`) as the 36 base-tuning runs. Validation only: the test split was not loaded. `momentum0.9` in the run names is the recorded default and only affects FedAvgM, which is not in the study.

Validation scores (mean of rounds 46–50, alpha 0.5, seed 100), next to the primary winner value from `tuning/base_v1`:

| Run | Changed setting | Score | Primary winner score |
| --- | --- | ---: | ---: |
| FedProx | mu 0.0001 (client LR 0.03) | 53.232% | 53.292% (mu 0.001) |
| FedAdam | client LR 0.316 (server LR 0.03, tau 0.001) | 50.516% | 57.744% (client LR 0.1) |
| FedYogi | client LR 0.316 (server LR 0.03, tau 0.001) | 50.544% | 57.448% (client LR 0.1) |
| FedAdam | tau 0.0001 | 50.788% | 57.744% (tau 0.001) |
| FedAdam | tau 0.01 | 44.868% | 57.744% (tau 0.001) |
| FedYogi | tau 0.0001 | 50.360% | 57.448% (tau 0.001) |
| FedYogi | tau 0.01 | 44.356% | 57.448% (tau 0.001) |

No extension scored above its primary winner, so the base-grid edges did not cut off a better validation setting. Per protocol these runs would not replace the winners in any case. The FedProx mu curve is nearly flat from 0.0001 to 0.01 (53.18–53.29%).

H4 under the protocol rule, computed from raw `rounds.csv` files (to be regenerated by the Step 9 hypothesis script): FedAvg's server-LR range at client LR 0.03 is 39.740 points (13.600%, 39.792%, 53.340% at server LR 3.0, 0.3, 1.0). The tau range at the fixed primary learning rates is 12.876 points for FedAdam and 13.092 points for FedYogi, each from three completed finite values. Neither adaptive method is more sensitive to tau than FedAvg is to its server learning rate, so H4 is not supported for either method on this evidence. The two ranges span different grids (tau over two decades, FedAvg server LR over one), and FedAvg's range is driven by the poor server LR 3.0 run; report this as a descriptive single-seed comparison.

`results/step8/fig3_hyperparameter_sensitivity.png` now shows the extension cells and a tau panel with three points and a legend for each adaptive method; no Matplotlib legend warning was emitted. The primary tables regenerated in `results/step8/` are byte-identical to `results/step7/`.

Timing irregularity: the Mac entered clamshell sleep on battery at 15:27:42 IST and stayed lid-closed until 19:15:06 IST, with repeated maintenance sleep/dark-wake cycles. `caffeinate -i` does not prevent lid-close sleep. Training progressed only during wake periods, so two FedYogi tau runs record inflated wall times (88.3 and 156.5 minutes, with single rounds up to 1,494 s); the other five took 12.8–14.7 minutes. Rounds are sequential with no time-dependent logic, so the scores are unaffected; do not use these two wall times as timing evidence. Total recorded follow-up time is 5.24 job-hours.

## Step 9 hypothesis audit, 14 December 2026 IST

Added `hypotheses.py`, which recomputes the H1–H4 decision rules in `docs/PROTOCOL.md` from raw `rounds.csv` files with the metric functions in `analyze.py`. It validates the final manifest, the frozen winners/targets, the nine-run base grids and that tuning/follow-up runs contain no test metrics before computing anything. `python hypotheses.py --followups tuning/followups_v1 --out results/step8` wrote `table4_hypotheses.{md,csv}` and `table4_hypotheses_detail.json`. Five synthetic decision-rule tests in `tests/test_hypotheses.py` cover the nine-grid requirement, censoring, missing/diverged values and the inconclusive paths; the full suite reports 43 passed. The script is outside the source fingerprint, so the Step 7 manifest still validates.

| Hypothesis | Evidence (from raw CSVs) | Verdict |
| --- | --- | --- |
| H1 | Median rounds to 35/40/45% at alpha 0.1: FedAdam and FedYogi 17, 23, 36; FedAvg 23, 38, 52; every group 3/3 seeds reached. At alpha 0.5 the FedAvg-minus-adaptive gaps are −1, −2, 0 rounds (descriptive only). | Partially evaluated (inconclusive): alpha 1.0 not run; the alpha 0.1 component holds for both adaptive methods on all three targets |
| H2 | G = 13.548, A = 4.404 points; 9/9 base runs completed for each method. Final-test differences (adaptive minus FedAvg mean): alpha 0.1 FedAdam +0.808, FedYogi +0.711; alpha 0.5 FedAdam +4.793, FedYogi +5.116 points. | Met (tuning spread, not causality) |
| H3 | alpha 0.1: FedProx mean 53.976% inside FedAvg [51.660, 57.194]%; alpha 0.5: 63.611% inside [62.926, 64.230]%; 6/6 runs complete per alpha. | Met (descriptive overlap, not equivalence) |
| H4 | FedAvg server-LR range 39.740; FedAdam tau range 12.876; FedYogi tau range 13.092 points; all values complete. | Not supported for FedAdam or FedYogi |

These verdicts match the provisional values recorded in steps 7 and 8. Three reporting seeds and one tuning seed; no significance claims.

## Step 12 status reconciliation, 14 December 2026 IST

Out-of-date status text was corrected without rewriting the chronology: earlier entries keep their wording and gain a bracketed note where they could be misread as current.

- `README.md`: status line, the alpha 1.0 omission, paper-draft status, the primary-pipeline output path (`results/step7`) and a pointer to `make figures`.
- `START_AND_RUN.md`: the opening is marked as a historical guide with a pointer to the current records; the analysis command's output path and the dated schedule are labeled as run or historical.
- `Makefile`: the `figures` target previously wrote to a non-existent `results/primary_v1` and omitted the follow-ups. It now runs `analyze.py all` (with `--followups tuning/followups_v1`), `hypotheses.py` and `diagnostics.py` into `OUT` (default `results/step8`). Check: `make figures OUT=scratch/step12_check` reproduced all 13 committed table files (Tables 1–5 `.md`/`.csv`, `table2_long.csv`, `table5_diagnostics_long.csv`, `table4_hypotheses_detail.json`) byte for byte.
- `docs/PROTOCOL.md` line 29 still says the compute profile is pending step 4. It is not edited, because PROTOCOL.md is part of `fl_core.source_fingerprint()` and changing it would make `analyze.py all` reject the final manifest. The correction is recorded here and in README: profile B was selected in step 4.
- The protocol-correction and Step 4 rows in this log and the repository-setup bullet now carry bracketed resolution notes.

## Step 13 final review, 14 December 2026 IST

- **Numbers.** A script compared all 454 numeric tokens in `docs/PAPER_DRAFT.md` with values from `results/step8/` (tables, CSVs, hypothesis detail JSON), the raw tuning/final/follow-up CSVs and the frozen config files. All matched. A deliberately wrong value was not matched, so the check can catch errors. Integers such as round counts were also checked by hand against Table 2 and the per-seed CSVs.
- **Citations.** All 11 cited works have reference entries. Two fixes: CIFAR-10 (Krizhevsky, 2009) was in the list but not cited, so it is now cited in Experimental setup. NIID-Bench is now cited as Li et al. (2022), ICDE 2022, pp. 965–978, doi:10.1109/ICDE53745.2022.00077, confirmed by the dblp record conf/icde/LiDCH22. Hsieh et al., Choi et al. and Sivaprasad et al. are still cited only for claims in their abstracts.
- **Wording.** No significance, novelty, "outperform" or single-winner claims. Every mention of significance or p-values is a statement that none were computed.
- **Exhibits.** Every table and figure the draft names exists in `results/step8/`. Figures 1, 2 and 4 and Tables 1–3 are byte-identical to `results/step7/`.
- **Clean checkout.** Cloned `origin/main` (b4a8779) into a scratch folder: `pytest` passed (43 tests), and `make figures OUT=scratch/cc` reproduced all 17 exhibits (13 table files and 4 PNGs) byte for byte. A validation-only CIFAR-10 run from the clean clone was not repeated because it needs the ignored dataset; Step 4 records the dataset check.
- **Repository contents.** 442 tracked files, about 4.3 MB. No datasets, environments, scratch files, checkpoints, credentials or `implementation_part1/` are tracked, and no email address appears. Tracked files with local `/Users/...` paths: `START_AND_RUN.md`, `results/step3/dependencies.txt`, `results/step3/summary.json` and `results/step4/raw/mirror-duplicate-rejected.txt`.
- **Open decisions for the user before any public release:**
  - whether `results/step7/FLaaS lab notebook - Step 7 complete.docx`, which contains personal notebook text, stays tracked;
  - whether to redact the local paths listed above;
  - whether to commit `AGENTS.md`, which is untracked and no longer matches CLAUDE.md;
  - the conference template for the write-up.

## Privacy clean-up, 14 December 2026 IST

At the user's request:

- `results/step7/FLaaS lab notebook - Step 7 complete.docx` was removed from the repository. The local copy is kept, and `.gitignore` now excludes `results/step7/*.docx`.
- In `results/step3/tests.xml` the hostname was replaced with `redacted-host`, so its recorded SHA-256 in `artifact-sha256.json` no longer matches; this is noted in `results/step3/README.md`.
- The GitHub URL and local `/Users/...` paths are kept, by the user's choice. (A first pass also replaced the GitHub URL; the user asked to restore it, which was done the same day.)
- The untracked `AGENTS.md` was deleted.
- Not changed: earlier commits still contain the .docx and the URLs, and commit author metadata records the Git user name. Removing them would need a history rewrite and force-push, which has not been done.

## Session record template

### Clean environment baseline - 12 December 2026, 17:18 IST

- Created a new `.venv` in `implementation_part2` using Python 3.14.7. Installed from `requirements.txt`; no packages were borrowed from the older pilot environment.
- Host: macOS 27.2.1, arm64, Mac16,12, Apple M4, 16 GiB RAM.
- Direct package versions: torch 2.11.0, torchvision 0.26.0, NumPy 2.5.5, Matplotlib 3.11.2, pytest 9.2.0. Installer: pip 26.2.1. Exact installed package versions are in `requirements-lock.txt` (pip itself is recorded here because ordinary `pip freeze` omits it).
- `pip check`: no broken requirements. `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m pytest -q tests`: **11 passed in 16.32 seconds**, no pytest warnings. These are CPU synthetic tests, not an MPS training benchmark.
- Device probe outside the sandbox: CUDA unavailable, MPS built and available. The prior sandbox-only MPS result did not reflect native accelerator availability.
- Pip reported a sandbox cache-permission warning during checks/freeze; the checks completed successfully. No dependency conflicts were reported.
- NumPy differs from the older review environment (2.4.4 -> 2.5.5), as permitted by the direct requirements. The clean environment passed the existing suite with this version.
- Updated the misleading comment in `requirements.txt`; dependency constraints and scientific Python code are unchanged. `.venv` remains ignored by Git.
- No CIFAR-10 data was downloaded and no real-data experiment was run. Next: step 3, protocol corrections and regression checks.

Commands executed from the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m pytest -q tests
.venv/bin/python -m pip freeze > requirements-lock.txt
```

To activate this environment in a new Terminal session, use `source .venv/bin/activate` from the repository root. To recreate the validated package versions on a compatible Mac/Python environment, install with `python -m pip install -r requirements-lock.txt`. Accelerator availability and compatibility must be checked separately on a different platform.

### Repository setup - 12 December 2026

- Used the Git repository already initialized by the user in `implementation_part2`; renamed the unborn branch from `master` to `main`.
- Added ignore rules for pytest/plot caches, local environment files and model checkpoints; verified data, scratch and virtual environments are excluded.
- Added the current project status and documentation links to README; corrected timing and sweep restart descriptions. Scientific Python code was unchanged.
- Reviewed the staged file list and whitespace checks. Initial commit `608bedc` contains 13 source/documentation files.
- Created the private repository https://github.com/TirthVora-257/flaas and pushed `main`; local `main` tracks `origin/main`.
- The review-time status above is historical. Repository setup is now complete; the clean environment, lockfile, protocol corrections and CIFAR-10 runs remain pending. [Snapshot from 12 December; all of these were completed by 14 December, see the milestone table.]

Copy this block for each session; use explicit IST timestamps.

```text
Date/time (IST):
Goal:
Code commit and dirty/clean state:
Protocol version/profile:
Python and package-lock path:
OS/device/memory:
Exact command and working directory:
Expected run IDs/count:
Output root:
Start/end time and elapsed time:
Completed/diverged/interrupted/missing counts:
Observed validation metrics or final-test metrics (only after freeze):
Warnings/errors and investigation:
Artifacts (CSV/config/status/figure paths):
Decision added to NOTES.md:
Paper section updated:
Next action:
```

## Run register

Add one row per attempt; preserve failed/interrupted attempts. For a new experiment version, use a new output root.

Filled at step 10 (14 December 2026 IST) from each attempt's `config.json`, `status.json` and `rounds.csv`: 69 attempts in total, comprising 36 base tuning (all complete), 24 final (all complete), 2 preserved interrupted final attempts and 7 sensitivity follow-ups (all complete). No attempt diverged. Commit is the short hash recorded at launch. Notes give hyperparameters (clr = client LR, slr = server LR) and the per-run score: mean validation accuracy over the last five rounds for tuning and sensitivity runs, mean test accuracy over rounds 96–100 for final runs. Pilot and synthetic runs are recorded in `results/step4/` and `results/step3/` and are not listed here.

| Run ID / attempt | Stage | Commit | Method | Alpha | Seed | Requested rounds | Status | Output path | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fedadam_a0.5_s100_client_lr0.01_server_lr0.01_tau0.001` | Base tuning | `d775fcb` | FedAdam | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedadam_a0.5_s100_client_lr0.01_server_lr0.01_tau0.001` | clr 0.01, slr 0.01, tau 0.001; val last-5 53.19% |
| `fedadam_a0.5_s100_client_lr0.01_server_lr0.03_tau0.001` | Base tuning | `d775fcb` | FedAdam | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedadam_a0.5_s100_client_lr0.01_server_lr0.03_tau0.001` | clr 0.01, slr 0.03, tau 0.001; val last-5 52.10% |
| `fedadam_a0.5_s100_client_lr0.01_server_lr0.1_tau0.001` | Base tuning | `d775fcb` | FedAdam | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedadam_a0.5_s100_client_lr0.01_server_lr0.1_tau0.001` | clr 0.01, slr 0.1, tau 0.001; val last-5 26.90% |
| `fedadam_a0.5_s100_client_lr0.03_server_lr0.01_tau0.001` | Base tuning | `d775fcb` | FedAdam | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedadam_a0.5_s100_client_lr0.03_server_lr0.01_tau0.001` | clr 0.03, slr 0.01, tau 0.001; val last-5 53.27% |
| `fedadam_a0.5_s100_client_lr0.03_server_lr0.03_tau0.001` | Base tuning | `d775fcb` | FedAdam | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedadam_a0.5_s100_client_lr0.03_server_lr0.03_tau0.001` | clr 0.03, slr 0.03, tau 0.001; val last-5 54.51% |
| `fedadam_a0.5_s100_client_lr0.03_server_lr0.1_tau0.001` | Base tuning | `d775fcb` | FedAdam | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedadam_a0.5_s100_client_lr0.03_server_lr0.1_tau0.001` | clr 0.03, slr 0.1, tau 0.001; val last-5 43.43% |
| `fedadam_a0.5_s100_client_lr0.1_server_lr0.01_tau0.001` | Base tuning | `d775fcb` | FedAdam | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedadam_a0.5_s100_client_lr0.1_server_lr0.01_tau0.001` | clr 0.1, slr 0.01, tau 0.001; val last-5 51.07% |
| `fedadam_a0.5_s100_client_lr0.1_server_lr0.03_tau0.001` | Base tuning | `d775fcb` | FedAdam | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedadam_a0.5_s100_client_lr0.1_server_lr0.03_tau0.001` | clr 0.1, slr 0.03, tau 0.001; val last-5 57.74% |
| `fedadam_a0.5_s100_client_lr0.1_server_lr0.1_tau0.001` | Base tuning | `d775fcb` | FedAdam | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedadam_a0.5_s100_client_lr0.1_server_lr0.1_tau0.001` | clr 0.1, slr 0.1, tau 0.001; val last-5 47.08% |
| `fedavg_a0.5_s100_client_lr0.01_server_lr0.3` | Base tuning | `d775fcb` | FedAvg | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedavg_a0.5_s100_client_lr0.01_server_lr0.3` | clr 0.01, slr 0.3; val last-5 37.26% |
| `fedavg_a0.5_s100_client_lr0.01_server_lr1` | Base tuning | `d775fcb` | FedAvg | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedavg_a0.5_s100_client_lr0.01_server_lr1` | clr 0.01, slr 1; val last-5 50.38% |
| `fedavg_a0.5_s100_client_lr0.01_server_lr3` | Base tuning | `d775fcb` | FedAvg | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedavg_a0.5_s100_client_lr0.01_server_lr3` | clr 0.01, slr 3; val last-5 14.91% |
| `fedavg_a0.5_s100_client_lr0.03_server_lr0.3` | Base tuning | `d775fcb` | FedAvg | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedavg_a0.5_s100_client_lr0.03_server_lr0.3` | clr 0.03, slr 0.3; val last-5 39.79% |
| `fedavg_a0.5_s100_client_lr0.03_server_lr1` | Base tuning | `d775fcb` | FedAvg | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedavg_a0.5_s100_client_lr0.03_server_lr1` | clr 0.03, slr 1; val last-5 53.34% |
| `fedavg_a0.5_s100_client_lr0.03_server_lr3` | Base tuning | `d775fcb` | FedAvg | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedavg_a0.5_s100_client_lr0.03_server_lr3` | clr 0.03, slr 3; val last-5 13.60% |
| `fedavg_a0.5_s100_client_lr0.1_server_lr0.3` | Base tuning | `d775fcb` | FedAvg | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedavg_a0.5_s100_client_lr0.1_server_lr0.3` | clr 0.1, slr 0.3; val last-5 39.90% |
| `fedavg_a0.5_s100_client_lr0.1_server_lr1` | Base tuning | `d775fcb` | FedAvg | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedavg_a0.5_s100_client_lr0.1_server_lr1` | clr 0.1, slr 1; val last-5 52.73% |
| `fedavg_a0.5_s100_client_lr0.1_server_lr3` | Base tuning | `d775fcb` | FedAvg | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedavg_a0.5_s100_client_lr0.1_server_lr3` | clr 0.1, slr 3; val last-5 11.75% |
| `fedprox_a0.5_s100_client_lr0.01_server_lr1_mu0.001` | Base tuning | `d775fcb` | FedProx | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedprox_a0.5_s100_client_lr0.01_server_lr1_mu0.001` | clr 0.01, mu 0.001; val last-5 50.38% |
| `fedprox_a0.5_s100_client_lr0.01_server_lr1_mu0.01` | Base tuning | `d775fcb` | FedProx | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedprox_a0.5_s100_client_lr0.01_server_lr1_mu0.01` | clr 0.01, mu 0.01; val last-5 50.35% |
| `fedprox_a0.5_s100_client_lr0.01_server_lr1_mu0.1` | Base tuning | `d775fcb` | FedProx | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedprox_a0.5_s100_client_lr0.01_server_lr1_mu0.1` | clr 0.01, mu 0.1; val last-5 49.88% |
| `fedprox_a0.5_s100_client_lr0.03_server_lr1_mu0.001` | Base tuning | `d775fcb` | FedProx | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedprox_a0.5_s100_client_lr0.03_server_lr1_mu0.001` | clr 0.03, mu 0.001; val last-5 53.29% |
| `fedprox_a0.5_s100_client_lr0.03_server_lr1_mu0.01` | Base tuning | `d775fcb` | FedProx | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedprox_a0.5_s100_client_lr0.03_server_lr1_mu0.01` | clr 0.03, mu 0.01; val last-5 53.18% |
| `fedprox_a0.5_s100_client_lr0.03_server_lr1_mu0.1` | Base tuning | `d775fcb` | FedProx | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedprox_a0.5_s100_client_lr0.03_server_lr1_mu0.1` | clr 0.03, mu 0.1; val last-5 52.00% |
| `fedprox_a0.5_s100_client_lr0.1_server_lr1_mu0.001` | Base tuning | `d775fcb` | FedProx | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedprox_a0.5_s100_client_lr0.1_server_lr1_mu0.001` | clr 0.1, mu 0.001; val last-5 53.00% |
| `fedprox_a0.5_s100_client_lr0.1_server_lr1_mu0.01` | Base tuning | `d775fcb` | FedProx | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedprox_a0.5_s100_client_lr0.1_server_lr1_mu0.01` | clr 0.1, mu 0.01; val last-5 52.53% |
| `fedprox_a0.5_s100_client_lr0.1_server_lr1_mu0.1` | Base tuning | `d775fcb` | FedProx | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedprox_a0.5_s100_client_lr0.1_server_lr1_mu0.1` | clr 0.1, mu 0.1; val last-5 48.38% |
| `fedyogi_a0.5_s100_client_lr0.01_server_lr0.01_tau0.001` | Base tuning | `d775fcb` | FedYogi | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedyogi_a0.5_s100_client_lr0.01_server_lr0.01_tau0.001` | clr 0.01, slr 0.01, tau 0.001; val last-5 53.13% |
| `fedyogi_a0.5_s100_client_lr0.01_server_lr0.03_tau0.001` | Base tuning | `d775fcb` | FedYogi | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedyogi_a0.5_s100_client_lr0.01_server_lr0.03_tau0.001` | clr 0.01, slr 0.03, tau 0.001; val last-5 51.41% |
| `fedyogi_a0.5_s100_client_lr0.01_server_lr0.1_tau0.001` | Base tuning | `d775fcb` | FedYogi | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedyogi_a0.5_s100_client_lr0.01_server_lr0.1_tau0.001` | clr 0.01, slr 0.1, tau 0.001; val last-5 26.26% |
| `fedyogi_a0.5_s100_client_lr0.03_server_lr0.01_tau0.001` | Base tuning | `d775fcb` | FedYogi | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedyogi_a0.5_s100_client_lr0.03_server_lr0.01_tau0.001` | clr 0.03, slr 0.01, tau 0.001; val last-5 53.21% |
| `fedyogi_a0.5_s100_client_lr0.03_server_lr0.03_tau0.001` | Base tuning | `d775fcb` | FedYogi | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedyogi_a0.5_s100_client_lr0.03_server_lr0.03_tau0.001` | clr 0.03, slr 0.03, tau 0.001; val last-5 55.20% |
| `fedyogi_a0.5_s100_client_lr0.03_server_lr0.1_tau0.001` | Base tuning | `d775fcb` | FedYogi | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedyogi_a0.5_s100_client_lr0.03_server_lr0.1_tau0.001` | clr 0.03, slr 0.1, tau 0.001; val last-5 44.39% |
| `fedyogi_a0.5_s100_client_lr0.1_server_lr0.01_tau0.001` | Base tuning | `d775fcb` | FedYogi | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedyogi_a0.5_s100_client_lr0.1_server_lr0.01_tau0.001` | clr 0.1, slr 0.01, tau 0.001; val last-5 50.82% |
| `fedyogi_a0.5_s100_client_lr0.1_server_lr0.03_tau0.001` | Base tuning | `d775fcb` | FedYogi | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedyogi_a0.5_s100_client_lr0.1_server_lr0.03_tau0.001` | clr 0.1, slr 0.03, tau 0.001; val last-5 57.45% |
| `fedyogi_a0.5_s100_client_lr0.1_server_lr0.1_tau0.001` | Base tuning | `d775fcb` | FedYogi | 0.5 | 100 | 50 | Complete | `tuning/base_v1/fedyogi_a0.5_s100_client_lr0.1_server_lr0.1_tau0.001` | clr 0.1, slr 0.1, tau 0.001; val last-5 47.89% |
| `fedadam_a0.1_s0` | Final | `ec5af3b` | FedAdam | 0.1 | 0 | 100 | Complete | `runs/primary_v1/fedadam_a0.1_s0` | clr 0.1, slr 0.03, tau 0.001; test last-5 63.91% |
| `fedadam_a0.1_s1` | Final | `ec5af3b` | FedAdam | 0.1 | 1 | 100 | Complete | `runs/primary_v1/fedadam_a0.1_s1` | clr 0.1, slr 0.03, tau 0.001; test last-5 47.59% |
| `fedadam_a0.1_s2` | Final | `ec5af3b` | FedAdam | 0.1 | 2 | 100 | Complete | `runs/primary_v1/fedadam_a0.1_s2` | clr 0.1, slr 0.03, tau 0.001; test last-5 52.85% |
| `fedadam_a0.5_s0` | Final | `ec5af3b` | FedAdam | 0.5 | 0 | 100 | Complete | `runs/primary_v1/fedadam_a0.5_s0` | clr 0.1, slr 0.03, tau 0.001; test last-5 65.96% |
| `fedadam_a0.5_s1` | Final | `ec5af3b` | FedAdam | 0.5 | 1 | 100 | Complete | `runs/primary_v1/fedadam_a0.5_s1` | clr 0.1, slr 0.03, tau 0.001; test last-5 69.99% |
| `fedadam_a0.5_s2` | Final | `ec5af3b` | FedAdam | 0.5 | 2 | 100 | Complete | `runs/primary_v1/fedadam_a0.5_s2` | clr 0.1, slr 0.03, tau 0.001; test last-5 69.32% |
| `fedavg_a0.1_s0` | Final | `ec5af3b` | FedAvg | 0.1 | 0 | 100 | Complete | `runs/primary_v1/fedavg_a0.1_s0` | clr 0.03, slr 1; test last-5 57.19% |
| `fedavg_a0.1_s1` | Final | `ec5af3b` | FedAvg | 0.1 | 1 | 100 | Complete | `runs/primary_v1/fedavg_a0.1_s1` | clr 0.03, slr 1; test last-5 53.07% |
| `fedavg_a0.1_s2` | Final | `ec5af3b` | FedAvg | 0.1 | 2 | 100 | Complete | `runs/primary_v1/fedavg_a0.1_s2` | clr 0.03, slr 1; test last-5 51.66% |
| `fedavg_a0.5_s0` | Final | `ec5af3b` | FedAvg | 0.5 | 0 | 100 | Complete | `runs/primary_v1/fedavg_a0.5_s0` | clr 0.03, slr 1; test last-5 62.93% |
| `fedavg_a0.5_s1` | Final | `ec5af3b` | FedAvg | 0.5 | 1 | 100 | Complete | `runs/primary_v1/fedavg_a0.5_s1` | clr 0.03, slr 1; test last-5 63.73% |
| `fedavg_a0.5_s2` | Final | `ec5af3b` | FedAvg | 0.5 | 2 | 100 | Complete | `runs/primary_v1/fedavg_a0.5_s2` | clr 0.03, slr 1; test last-5 64.23% |
| `fedprox_a0.1_s0` | Final | `ec5af3b` | FedProx | 0.1 | 0 | 100 | Complete | `runs/primary_v1/fedprox_a0.1_s0` | clr 0.03, mu 0.001; test last-5 57.18% |
| `fedprox_a0.1_s1` | Final | `ec5af3b` | FedProx | 0.1 | 1 | 100 | Complete | `runs/primary_v1/fedprox_a0.1_s1` | clr 0.03, mu 0.001; test last-5 53.08% |
| `fedprox_a0.1_s2` | Final | `ec5af3b` | FedProx | 0.1 | 2 | 100 | Complete | `runs/primary_v1/fedprox_a0.1_s2` | clr 0.03, mu 0.001; test last-5 51.67% |
| `fedprox_a0.5_s0` | Final | `ec5af3b` | FedProx | 0.5 | 0 | 100 | Complete | `runs/primary_v1/fedprox_a0.5_s0` | clr 0.03, mu 0.001; test last-5 62.88% |
| `fedprox_a0.5_s1` | Final | `ec5af3b` | FedProx | 0.5 | 1 | 100 | Complete | `runs/primary_v1/fedprox_a0.5_s1` | clr 0.03, mu 0.001; test last-5 63.75% |
| `fedprox_a0.5_s2` | Final | `ec5af3b` | FedProx | 0.5 | 2 | 100 | Complete | `runs/primary_v1/fedprox_a0.5_s2` | clr 0.03, mu 0.001; test last-5 64.20% |
| `fedyogi_a0.1_s0` | Final | `ec5af3b` | FedYogi | 0.1 | 0 | 100 | Complete | `runs/primary_v1/fedyogi_a0.1_s0` | clr 0.1, slr 0.03, tau 0.001; test last-5 62.42% |
| `fedyogi_a0.1_s1` | Final | `ec5af3b` | FedYogi | 0.1 | 1 | 100 | Complete | `runs/primary_v1/fedyogi_a0.1_s1` | clr 0.1, slr 0.03, tau 0.001; test last-5 48.23% |
| `fedyogi_a0.1_s2` | Final | `ec5af3b` | FedYogi | 0.1 | 2 | 100 | Complete | `runs/primary_v1/fedyogi_a0.1_s2` | clr 0.1, slr 0.03, tau 0.001; test last-5 53.40% |
| `fedyogi_a0.5_s0` | Final | `ec5af3b` | FedYogi | 0.5 | 0 | 100 | Complete | `runs/primary_v1/fedyogi_a0.5_s0` | clr 0.1, slr 0.03, tau 0.001; test last-5 67.47% |
| `fedyogi_a0.5_s1` | Final | `ec5af3b` | FedYogi | 0.5 | 1 | 100 | Complete | `runs/primary_v1/fedyogi_a0.5_s1` | clr 0.1, slr 0.03, tau 0.001; test last-5 70.03% |
| `fedyogi_a0.5_s2` | Final | `ec5af3b` | FedYogi | 0.5 | 2 | 100 | Complete | `runs/primary_v1/fedyogi_a0.5_s2` | clr 0.1, slr 0.03, tau 0.001; test last-5 68.73% |
| `fedadam_a0.1_s0_1797145423226947000` | Final, interrupted | `ec5af3b` | FedAdam | 0.1 | 0 | 100 | Interrupted at round 32 | `runs/primary_v1/_interrupted/fedadam_a0.1_s0_1797145423226947000` | clr 0.1, slr 0.03, tau 0.001; rerun completed as `fedadam_a0.1_s0` |
| `fedprox_a0.1_s2_boundary_setup` | Final, interrupted | — | FedProx | 0.1 | 2 | 100 | Setup only, empty config | `runs/primary_v1/_interrupted/fedprox_a0.1_s2_boundary_setup` | Boundary interrupt 13 Dec 15:55 IST; rerun completed as `fedprox_a0.1_s2` |
| `fedadam_a0.5_s100_client_lr0.1_server_lr0.03_mu0_tau0.0001_momentum0.9` | Sensitivity | `a1413c7` | FedAdam | 0.5 | 100 | 50 | Complete | `tuning/followups_v1/fedadam_a0.5_s100_client_lr0.1_server_lr0.03_mu0_tau0.0001_momentum0.9` | clr 0.1, slr 0.03, tau 0.0001; val last-5 50.79% |
| `fedadam_a0.5_s100_client_lr0.1_server_lr0.03_mu0_tau0.01_momentum0.9` | Sensitivity | `a1413c7` | FedAdam | 0.5 | 100 | 50 | Complete | `tuning/followups_v1/fedadam_a0.5_s100_client_lr0.1_server_lr0.03_mu0_tau0.01_momentum0.9` | clr 0.1, slr 0.03, tau 0.01; val last-5 44.87% |
| `fedadam_a0.5_s100_client_lr0.316_server_lr0.03_mu0_tau0.001_momentum0.9` | Sensitivity | `a1413c7` | FedAdam | 0.5 | 100 | 50 | Complete | `tuning/followups_v1/fedadam_a0.5_s100_client_lr0.316_server_lr0.03_mu0_tau0.001_momentum0.9` | clr 0.316, slr 0.03, tau 0.001; val last-5 50.52% |
| `fedprox_a0.5_s100_client_lr0.03_server_lr1_mu0.0001_tau0.001_momentum0.9` | Sensitivity | `a1413c7` | FedProx | 0.5 | 100 | 50 | Complete | `tuning/followups_v1/fedprox_a0.5_s100_client_lr0.03_server_lr1_mu0.0001_tau0.001_momentum0.9` | clr 0.03, mu 0.0001; val last-5 53.23% |
| `fedyogi_a0.5_s100_client_lr0.1_server_lr0.03_mu0_tau0.0001_momentum0.9` | Sensitivity | `a1413c7` | FedYogi | 0.5 | 100 | 50 | Complete | `tuning/followups_v1/fedyogi_a0.5_s100_client_lr0.1_server_lr0.03_mu0_tau0.0001_momentum0.9` | clr 0.1, slr 0.03, tau 0.0001; val last-5 50.36% |
| `fedyogi_a0.5_s100_client_lr0.1_server_lr0.03_mu0_tau0.01_momentum0.9` | Sensitivity | `a1413c7` | FedYogi | 0.5 | 100 | 50 | Complete | `tuning/followups_v1/fedyogi_a0.5_s100_client_lr0.1_server_lr0.03_mu0_tau0.01_momentum0.9` | clr 0.1, slr 0.03, tau 0.01; val last-5 44.36% |
| `fedyogi_a0.5_s100_client_lr0.316_server_lr0.03_mu0_tau0.001_momentum0.9` | Sensitivity | `a1413c7` | FedYogi | 0.5 | 100 | 50 | Complete | `tuning/followups_v1/fedyogi_a0.5_s100_client_lr0.316_server_lr0.03_mu0_tau0.001_momentum0.9` | clr 0.316, slr 0.03, tau 0.001; val last-5 50.54% |

## Claim-to-evidence register

Populate only when actual results exist. Synthetic checks must not be presented as CIFAR-10 accuracy evidence.

| Claim for paper or summary | Run group / CSV | Generated table or figure | Metric definition | Limitations / missing runs |
| --- | --- | --- | --- | --- |
| At alpha 0.5, FedAdam (68.4 ± 2.2%) and FedYogi (68.7 ± 1.3%) have higher mean final test accuracy than FedAvg (63.6 ± 0.7%) and FedProx (63.6 ± 0.7%); each adaptive seed (65.96–70.03%) is above every FedAvg seed (62.93–64.23%). | `runs/primary_v1/*_a0.5_s{0,1,2}/rounds.csv` | `results/step8/table1_final_test_accuracy.md`, `fig2_test_accuracy_vs_round.png`, `fig4_every_seed.png` | Per seed: mean test accuracy over rounds 96–100; group mean ± sample SD over 3 seeds | 3 seeds, descriptive only; one dataset/model; hyperparameters tuned at alpha 0.5, seed 100 |
| At alpha 0.1, mean final test accuracy is similar across methods (54.0–54.8%) but adaptive methods vary more across seeds (SD 8.3 and 7.2 vs 2.9 points); on seed 1 both adaptive methods finish below FedAvg (47.59% and 48.23% vs 53.07%). | `runs/primary_v1/*_a0.1_s{0,1,2}/rounds.csv` | `results/step8/table1_final_test_accuracy.md`, `fig4_every_seed.png` | As above | 3 seeds; tuning at alpha 0.5 reused at alpha 0.1 |
| At alpha 0.1, FedAdam and FedYogi reach the 35/40/45% test targets in fewer median rounds than FedAvg (17/23/36 vs 23/38/52); at alpha 0.5 they are equal or slower (14/20/28 vs 13/18/28). Every group reached every target in 3/3 seeds. | `runs/primary_v1/*/rounds.csv`; `results/step8/table2_long.csv` | `results/step8/table2_rounds_to_target.md`, `table4_hypotheses.md` (H1) | First round whose trailing five-round mean test accuracy reaches the frozen target (`targets.json`); median over seeds, censored = infinity | H1 only partially evaluated: alpha 1.0 not run (profile B); targets frozen from FedAvg validation curve |
| FedProx is nearly indistinguishable from FedAvg at one local epoch: per-seed final accuracy differs by at most 0.016 (alpha 0.1) and 0.042 (alpha 0.5) points, and the FedProx mean lies inside the FedAvg seed range at both alphas (H3 met). | `runs/primary_v1/fed{avg,prox}_*/rounds.csv` | `results/step8/table1_final_test_accuracy.md`, `table4_hypotheses.md` (H3) | H3 rule in `docs/PROTOCOL.md` | Descriptive overlap, not equivalence; selected mu 0.001 is the smallest base-grid value |
| Tuning matters more for FedAvg than the adaptive advantage: FedAvg's best-minus-median base-grid validation score G = 13.548 points exceeds A = 4.404 points (best adaptive minus best FedAvg) (H2 met). | `tuning/base_v1/*/rounds.csv` (36 runs, all complete) | `results/step8/table3_tuning_spread.md`, `table4_hypotheses.md` (H2), `fig3_hyperparameter_sensitivity.png` | H2 rule in `docs/PROTOCOL.md`; scores = mean validation accuracy over rounds 46–50 | One tuning seed (100) at alpha 0.5; describes tuning spread, not causality |
| FedAdam and FedYogi are not more sensitive to tau than FedAvg is to its server learning rate: tau ranges 12.876 and 13.092 points vs FedAvg's 39.740 points (H4 not supported). | `tuning/base_v1` (tau 0.001, FedAvg row) and `tuning/followups_v1` (tau 0.0001, 0.01) | `results/step8/table4_hypotheses.md` (H4), `fig3_hyperparameter_sensitivity.png` | H4 rule in `docs/PROTOCOL.md`; validation-only | One seed; grids span different ranges; FedAvg range driven by server LR 3.0 (13.6%) |
| One step beyond each selected grid edge did not improve validation score (FedProx mu 0.0001: 53.232% vs 53.292%; FedAdam/FedYogi client LR 0.316: 50.516%/50.544% vs 57.744%/57.448%); primary winners unchanged. | `tuning/followups_v1/*/rounds.csv` | `results/step8/fig3_hyperparameter_sensitivity.png`; Step 8 table above | Mean validation accuracy over rounds 46–50 | Exploratory; unequal extra budget (1 FedProx, 3 FedAdam, 3 FedYogi, 0 FedAvg jobs) |
| No run diverged: 36/36 base tuning, 24/24 final and 7/7 sensitivity runs completed their requested rounds. | All run `status.json` files | Run register above | Numerical divergence = non-finite weights, losses or metrics | Two interrupted final attempts were preserved and rerun, not counted as divergence |
| Analytical upload per round is 5,641,360 bytes (141,034 FP32 parameters × 4 bytes × 10 clients). | `config.json` (`n_params`) | None (analytical) | Parameter count × 4 bytes × selected clients | Excludes downloads and networking overhead; no network simulated |
| The 24 final runs recorded 11.46 aggregate job-hours on an Apple M4 (MPS). | `runs/primary_v1/*/status.json` (`wall_total_s`) | None | Sum of per-run wall time | Aggregate process time, not calendar time; includes test evaluation; hardware-specific |
| Late in training, test accuracy oscillates more under strong skew: mean absolute round-to-round change over rounds 81–100 is 4.29–6.57 points for FedAvg/FedProx and 3.50–4.74 for FedAdam/FedYogi at alpha 0.1, versus 0.91–1.96 (FedAvg/FedProx) and 2.29–4.16 (adaptive) at alpha 0.5. | `runs/primary_v1/*/rounds.csv` (24 runs) | `results/step8/table5_diagnostics.md`, `table5_diagnostics_long.csv` (`diagnostics.py`) | Mean absolute difference in test accuracy between consecutive rounds over the last 20 rounds, per run; min–max across seeds | Descriptive, computed after the final runs; three seeds; not a protocol metric |
| On alpha 0.1 seed 1 the adaptive final accuracies lie 12.43 (FedAdam) and 11.55 (FedYogi) points below each run's own test peak (60.02% and 59.78%, round 92); FedAvg's lies 4.48 points below. | `runs/primary_v1/*_a0.1_s1/rounds.csv` | `table5_diagnostics_long.csv` | Test peak (oracle) minus last-five-round mean | Peak is selected on test data: illustration only, never a performance estimate or selection input |
| Adaptive winners use client LR 0.1 vs FedAvg 0.03; their late mean client-update norm is about twice FedAvg's (0.799–0.943 vs 0.452–0.511). At client LR 0.03 in tuning, FedAdam/FedYogi scored 54.51%/55.20% vs FedAvg 53.34%; FedAvg at client LR 0.1, server LR 1.0 scored 52.73%. | `runs/primary_v1/*/rounds.csv`; `tuning/base_v1/*/rounds.csv` | `table5_diagnostics.md`; Table 3 / Figure 3 sources | Mean L2 norm of sampled client updates, last 20 rounds; last-five-round validation mean | One tuning seed; independently tuned configurations, so the server optimizer's effect is not isolated |

## Literature notes (step 11, 14 December 2026 IST)

Each entry was checked against the source named in the second column. "Full text" means the PDF text was extracted locally (macOS PDFKit) and the quoted passage read; "listing" means the bibliographic record only. Page numbers refer to the arXiv PDF.

| Reference | Verified from | Content used, with location | Difference from our protocol |
| --- | --- | --- | --- |
| McMahan et al., AISTATS 2017, PMLR 54:1273–1282 | Full text (PMLR PDF), step 14 recheck | FedAvg = local SGD plus server model averaging (§1–2); rounds to reach a target accuracy is their communication measure (Tables 1–2) | Server learning rate η is attributed to Reddi et al., who show FedAvg is η = 1 |
| Li, T. et al., MLSys 2020, pp. 429–450 | Full text, arXiv:1812.06127v5 | Eq. 2 (p. 4): h_k(w; w^t) = F_k(w) + (μ/2)‖w − w^t‖²; Algorithm 2 (p. 4); FedAvg is the special case μ = 0, SGD local solver, constant local work (§3, p. 5); μ chosen from {0.001, 0.01, 0.1, 1} (p. 10) | Our μ grid is {0.001, 0.01, 0.1} plus a 0.0001 follow-up; server step fixed at 1 |
| Reddi et al., ICLR 2021 | Full text, arXiv:2003.00295v5 | Algorithm 2 (p. 4): v_{−1} ≥ τ², m_t, FedAdam/FedYogi v_t updates, x_{t+1} = x_t + η m_t/(√v_t + τ), no bias correction; τ controls degree of adaptivity, smaller is more adaptive (§3, p. 4); Algorithm 5 uses example-count weighting and E local epochs (App., p. 22); β1 = 0.9, β2 = 0.99 in experiments (p. 7, p. 22) | We use v_{−1} = τ², sample-count weighting (their Algorithm 5), one local epoch, nine-config grid; matches `fl_core.ServerOpt` |
| Zaheer et al., NeurIPS 2018, pp. 9793–9803 | Full text (NeurIPS PDF), step 14 recheck | Algorithm 2 (Yogi): v_t = v_{t−1} − (1 − β2) sign(v_{t−1} − g_t²) g_t², matching our FedYogi rule | Used through Reddi et al.'s federated form |
| Hsu, Qi, Brown, arXiv:1909.06335 (NeurIPS 2019 FL workshop per Google Research) | Full text | §3 (p. 2): per-client q ~ Dir(αp), uniform prior, 100 clients × 500 CIFAR-10 images; cites Yurochkin et al. using Dirichlet concentration 0.5 (p. 2); FedAvgM server momentum (§4.2, p. 4) | We split each class across clients instead, so client sizes differ; FedAvgM implemented but excluded |
| Li, Q. et al., ICDE 2022, pp. 965–978 (arXiv:2102.02079; venue confirmed via dblp conf/icde/LiDCH22, step 13) | arXiv HTML v4 (§IV-B, §V-A, §V-B); GitHub README for venue | Label skew: p_k ~ Dir_N(β) per class, party j receives p_{k,j} of class k (§IV-B); β = 0.5 default; no algorithm best in all settings (§V-A); FedProx ≈ FedAvg because best μ is small (§V-B) | Same per-class scheme; we use 20 clients and α ∈ {0.1, 0.5}. ICDE venue not confirmed from proceedings |
| Yurochkin et al., ICML 2019, PMLR 97:7252–7261 | Full text (PMLR PDF), step 14 recheck | Per-class partition p_k ~ Dir_J(0.5), client j gets a p_{k,j} share of class k (experiments section); Li, Q. et al. name this as the scheme's first use ([78]) | Our partition uses the same per-class scheme with α ∈ {0.1, 0.5} and 20 clients; the draft now credits Yurochkin et al. |
| Hsieh et al., ICML 2020, PMLR 119:4387–4398 | Full text (PMLR PDF), step 14 recheck | Three decentralized algorithms suffer major quality loss on skewed labels across applications, models and datasets (§1 findings); BatchNorm models particularly vulnerable; GroupNorm recovers much of the loss (abstract, §1, §5) | Motivates GroupNorm |
| Wu and He, ECCV 2018, pp. 3–19 | Full text (CVF PDF), step 14 recheck | GN divides channels into groups and normalizes within each group; computation independent of batch size (abstract, §1) | Width-32 CNN with GroupNorm |
| Choi et al., arXiv:1910.05446 | Full text (arXiv PDF), step 14 recheck | Optimizer comparisons are sensitive to the tuning protocol; the search space may be the most important factor in published rankings (abstract, §1) | Centralized training; we adapt the concern to server optimizers |
| Sivaprasad et al., ICML 2020, PMLR 119:9036–9045 | Full text (PMLR PDF), step 14 recheck | A fair assessment of optimizers must account for the cost of hyperparameter tuning (abstract, §1) | Centralized training; motivates equal nine-config budget and Table 3 |
| Krizhevsky, 2009, University of Toronto technical report | Full text (author's PDF), step 14 recheck | CIFAR-10: 6,000 examples for each of 10 classes | Validation split carved from the training set |
| Ioffe and Szegedy, ICML 2015, PMLR 37:448–456 | PMLR listing and abstract | Batch normalization normalizes layer inputs with each training minibatch's statistics | Cited only for that definition; our model uses GroupNorm |
| Karimireddy et al., ICML 2020, PMLR 119:5132–5143 | PMLR listing and abstract | Heterogeneity causes client drift in local updates; SCAFFOLD corrects it with control variates | Context only; SCAFFOLD is not in our comparison |
| Kingma and Ba, ICLR 2015, arXiv:1412.6980 | arXiv listing (comments: published at ICLR 2015) | Adam optimizer, the centralized basis of FedAdam | Used through Reddi et al.'s federated form |
| Paszke et al., NeurIPS 2019 (vol. 32) | NeurIPS proceedings listing | PyTorch library | Software citation |

Still to confirm before submission: the full text of the papers cited only from abstracts (Hsieh et al., Choi et al., Sivaprasad et al.) for any claim beyond their abstracts. [Step 13: the ICDE 2022 entry for Li, Q. et al. is confirmed by dblp (conf/icde/LiDCH22), pp. 965–978, doi:10.1109/ICDE53745.2022.00077; the draft now cites it as Li et al. (2022). Section numbers in the notes above refer to arXiv v4.]

Step 14 citation recheck (14 December 2026 IST): every claim attributed to a cited paper was rechecked against its full text (McMahan, Li T., Reddi, Zaheer, Hsu, Li Q., Yurochkin, Hsieh, Wu and He, Choi, Sivaprasad, Krizhevsky). Corrections: the per-class Dirichlet partition is now credited to Yurochkin et al. (2019) rather than only Li, Q. et al.; Li, Q. et al.'s β = 0.5 is described as the value of their main label-skew experiments, not a stated default; the FedAvg server learning rate is attributed to Reddi et al. (who show FedAvg is η = 1). Added missing citations: Kingma and Ba (Adam), Ioffe and Szegedy (batch normalization), Karimireddy et al. (SCAFFOLD, client drift), Paszke et al. (PyTorch); McMahan et al. is now also cited for the rounds-to-target measure, and Reddi et al. for selecting hyperparameters by training loss. No abstract-only claims remain for the four papers previously flagged; the four newly added papers are cited only for statements in their abstracts or definitions.

## Literature-note template

```text
Verified title/authors/year/link/BibTeX:
Research question:
Dataset/model/partition:
Methods and tuning budget:
Relevant result and exact section/table:
Difference from our protocol:
How it informs Methods, Related Work or limitations:
```
