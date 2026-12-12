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
| Existing synthetic tests | Passed in review environment | 11 passed; repeat in clean project environment |
| GitHub and initial commit | Complete | Private repository: https://github.com/TirthVora-257/flaas; initial commit `608bedc`, branch `main` |
| Clean environment and lockfile | Pending | Record Python/packages/device |
| Protocol corrections | Pending | Validation-only tuning, budget policy, result identity, selection guards |
| Measured pilot and profile | Pending | Record seconds/round and memory |
| Primary tuning | Pending | 36 base configurations |
| Winners and targets frozen | Pending | Commit before final test evaluation |
| Final runs | Pending | Expected count depends on profile |
| Sensitivity checks | Pending | Keep separate from primary winners |
| Audited tables and figures | Pending | Rebuild from versioned raw logs |
| Results summary and paper draft | Pending | Claims grounded in actual results |

## Session record template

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
