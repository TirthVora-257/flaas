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
| Existing synthetic tests | Passed in clean project environment | 11 passed in 16.32 seconds; no pytest warnings |
| GitHub and initial commit | Complete | Private repository: https://github.com/TirthVora-257/flaas; initial commit `608bedc`, branch `main` |
| Clean environment and lockfile | Complete | `.venv`, `requirements-lock.txt`; Python 3.14.7, Apple M4, MPS available |
| Protocol corrections | Pending | Validation-only tuning, budget policy, result identity, selection guards |
| Measured pilot and profile | Pending | Record seconds/round and memory |
| Primary tuning | Pending | 36 base configurations |
| Winners and targets frozen | Pending | Commit before final test evaluation |
| Final runs | Pending | Expected count depends on profile |
| Sensitivity checks | Pending | Keep separate from primary winners |
| Audited tables and figures | Pending | Rebuild from versioned raw logs |
| Results summary and paper draft | Pending | Claims grounded in actual results |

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
- The review-time status above is historical. Repository setup is now complete; the clean environment, lockfile, protocol corrections and CIFAR-10 runs remain pending.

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

| Run ID / attempt | Stage | Commit | Method | Alpha | Seed | Requested rounds | Status | Output path | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

## Claim-to-evidence register

Populate only when actual results exist. Synthetic checks must not be presented as CIFAR-10 accuracy evidence.

| Claim for paper or summary | Run group / CSV | Generated table or figure | Metric definition | Limitations / missing runs |
| --- | --- | --- | --- | --- |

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
