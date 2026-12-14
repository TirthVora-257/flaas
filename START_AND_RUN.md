# FLaaS: start, run and document together

**Historical guide.** Written on 12 December 2026, when only steps 1–2 were complete. As of 14 December 2026 every experimental step is complete: profile B tuning (36 runs), the final comparison (24 runs), the sensitivity follow-ups (7 runs), the hypothesis audit and a full paper draft. For the current state use `README.md`, `EXPERIMENT_LOG.md` (milestone table) and `CLAUDE.md`. The steps below are kept as a reusable record of how the study was run; status statements and dates inside them are snapshots from 12 December.

## 1. Choose the project root and create GitHub

Use this existing folder as the local repository root:

```text
/Users/tirthmvora/Documents/Research Paper/flaas-project/implementation_part2
```

Create a repository named **flaas** under your own GitHub account. The remote name need not match the local folder name. Keep `implementation_part1`, its environments, the reference PDF, and the old DOCX outside this repository. Keep the present folder names for now so paths stay stable.

Suggested description: “Reproducible PyTorch study of FedAvg, FedProx, FedAdam and FedYogi under CIFAR-10 label skew.” Start private while establishing the protocol; make it public when the code, results and any coauthor agreements are ready for sharing. A private link is not accessible to an application reviewer unless access is granted.

On [GitHub's new repository page](https://github.com/new), choose your account, enter `flaas`, choose visibility, and leave README, .gitignore and license initialization unchecked because local files already exist. Add an appropriate license later after confirming ownership and collaborator preferences.

Before staging, extend the existing `.gitignore` with:

```gitignore
.pytest_cache/
.mplconfig/
.env
.env.*
!.env.example
*.pt
*.pth
```

Existing rules already exclude `data/`, `scratch/`, virtual environments, bytecode and `.DS_Store`. Keep small research CSV/JSON records and reviewed figures in Git. Do not ignore all of `tuning/`, `runs/` or `results/`: they are reproducibility evidence. Large future checkpoints should use a separately documented artifact location.

Run in Terminal:

```bash
cd "/Users/tirthmvora/Documents/Research Paper/flaas-project/implementation_part2"
git init -b main
git add .gitignore README.md NOTES.md requirements.txt Makefile fl_core.py run.py sweep.py analyze.py tests REVIEW_FINDINGS.md START_AND_RUN.md EXPERIMENT_LOG.md
git diff --cached --stat
git diff --cached
git commit -m "Add FLaaS simulator, tests and project review"
```

After creating the empty GitHub repository, replace `YOUR_USERNAME` below with your account name. Authenticate using your existing GitHub CLI/credential-manager setup; do not place credentials in files or remote URLs.

```bash
git remote add origin https://github.com/YOUR_USERNAME/flaas.git
git push -u origin main
```

Check the repository page shows the simulator and these documents, with no environment or data directories. This follows [GitHub's existing-code import workflow](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github?platform=mac). No repository has been created or pushed by this review.

## 2. Build a clean environment and establish the baseline

From the project root:

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q tests
python -m pip freeze > requirements-lock.txt
python -c "import torch; print('torch', torch.__version__); print('CUDA', torch.cuda.is_available()); print('MPS', torch.backends.mps.is_available())"
```

The existing suite has 11 tests; the review already passed them using the older environment plus temporary pytest. Repeat them in this clean environment, and again after the protocol fixes. Use a platform-appropriate installation from the [official PyTorch instructions](https://pytorch.org/get-started/previous-versions/) if moving to CUDA hardware. Record any environment difference rather than silently changing package versions.

**Document alongside:** append the environment, device, command, test outcome and any warning to `EXPERIMENT_LOG.md`; append the environment decision to `NOTES.md`. Commit the lockfile after validation.

## 3. Fix and freeze the experiment protocol

Before downloading/running CIFAR-10, implement the high-priority items in `REVIEW_FINDINGS.md`: validation-only pilots/tuning, separate base-grid and follow-up selection, configuration-safe output handling, and valid complete winner selection. Correct the README's restart and timing claims. Add focused regression checks for the actual failures, including validation-only execution and rejected stale/incomplete results.

Recommended primary protocol: nine configurations per method, winners chosen only from those nine, with follow-up extensions and tau checks reported separately. This correction to the PDF is adopted in protocol 1.0: primary winners come only from the base grid. Step 4 selected profile B before tuning.

Create `docs/PROTOCOL.md` documenting the split, model, sampling, seed derivation, grids, selected profile, scoring, failure rules, smoothing, target-selection procedure, and primary-versus-exploratory distinction. Define H2-H4 precisely as described in the review. Add `docs/PAPER_DRAFT.md` with the research question, Setup and Methods sections; leave findings empty.

**Completion gate:** tests pass, no pre-final test exposure, protocol is committed, and the run provenance refers to that commit. If scientific code changes later, start a new experiment version and identify affected runs to repeat.

## 4. Time a small pilot and choose compute

The pilot CLI is now validation-only by construction; it does not instantiate or evaluate the held-out test split. Run this after the step 3 verification gate passes.

```bash
python run.py --method fedavg --alpha 0.5 --seed 0 --rounds 3 --out_root scratch/pilot_v1
```

Inspect validation accuracy/loss, `status.json`, memory use and `wall_s`. Download time is outside the per-round timer. Benchmark FedProx and adaptive methods with unique scratch roots as well; use their measured costs to refine the estimate. If needed, extend the validation-only pilot to 10 rounds in a new root and investigate persistently chance-level behavior before sweeping. Three rounds cannot establish final learning quality.

The PDF's budget table includes up to 12 follow-up runs:

| Profile | Final alpha values | Final seeds | Tuning rounds | Final rounds | Maximum rounds including follow-ups |
| --- | --- | --- | --- | --- | --- |
| A | 0.1, 0.5, 1.0 | 0, 1, 2 | 50 | 100 | 6,000 |
| B | 0.1, 0.5 | 0, 1, 2 | 50 | 100 | 4,800 |
| C | 0.1, 0.5 | 0, 1, 2 | 30 | 60 | 2,880 |
| D | 0.1, 0.5 | 0, 1 | 30 | 60 | 2,400 |

For A, the primary study alone is 36 x 50 + 36 x 100 = 5,400 rounds; follow-ups add at most 600. Estimate hours as the sum of each method's rounds times its measured seconds/round, divided by 3,600. Allow time for failed attempts, thermal slowdown and analysis. Choose the largest feasible profile before tuning. Cloud GPU execution is an option if local compute is too slow; check the actual device, quota and persistence before starting, and copy completed logs off ephemeral storage.

**Completed:** [pilot evidence](results/step4/README.md) records timing and memory. Profile B, Apple M4 MPS and evaluation batch 500 are recorded in `NOTES.md`, `EXPERIMENT_LOG.md` and the paper draft.

## 5. Run the primary tuning grid

The pilot selected profile B on MPS with evaluation batch 500. Examples use the selected settings and dedicated roots. They depend on step 3's fixes. For C/D use 30 tuning rounds consistently. Avoid mixing profiles in one root.

```bash
python sweep.py tune --device mps --eval_batch_size 500 --tune_rounds 50 --tuning_root tuning/base_v1 --dry_run
caffeinate -i python sweep.py tune --device mps --eval_batch_size 500 --tune_rounds 50 --tuning_root tuning/base_v1
python sweep.py pick-best --eval_batch_size 500 --tuning_root tuning/base_v1 --best best_configs_primary.json
```

`caffeinate` is macOS-specific; elsewhere run the Python command directly under the compute platform's persistent-job mechanism. Keep the Mac connected to power and avoid lid closure during local runs.

Require 36 attempted configurations, nine per method, with terminal statuses and expected round counts for successful runs. Keep divergence records. If no valid configuration completes for a method, investigate and document it; do not manufacture a winner.

**Document alongside:** record configuration counts, completed/diverged/unfinished counts, winner scores and paths in `EXPERIMENT_LOG.md`. Append the selection rule and winner-file path to `NOTES.md`. During compute, write Methods and take literature notes on FedAvg, FedProx, adaptive federated optimization, partitioning and normalization.

## 6. Freeze targets before final test evaluation

```bash
python analyze.py suggest-targets --tuning tuning/base_v1
```

Use only the selected primary FedAvg validation curve. The protocol computes trailing-five-round means at 30%, 60% and 90% of the actual tuning horizon, rounded down to 0.05. `suggest-targets` prints the values; run `python analyze.py freeze-targets` to create a new `targets.json` bound to the primary winner hash. It refuses duplicate/non-increasing targets and refuses to overwrite an existing file. If the rule fails, document a pre-test protocol amendment; do not invent replacement values silently.

**Document alongside:** append the three values, source run, rationale and timestamp to `NOTES.md`, then commit `targets.json`, `best_configs_primary.json` and the decisions before any final run starts. No target changes after test curves are viewed.

## 7. Run the final comparison

Selected profile B:

```bash
python sweep.py final --device mps --eval_batch_size 500 --best best_configs_primary.json --runs_root runs/primary_v1 --alphas 0.1 0.5 --seeds 0 1 2 --rounds 100 --dry_run
caffeinate -i python sweep.py final --device mps --eval_batch_size 500 --best best_configs_primary.json --runs_root runs/primary_v1 --alphas 0.1 0.5 --seeds 0 1 2 --rounds 100
```

For A add alpha 1.0. For C set `--rounds 60`. For D additionally use `--seeds 0 1`. Expected final run counts are 36, 24, 24 and 16 respectively. Do not modify the code or hyperparameters mid-comparison without recording and versioning the change.

Matching finished/diverged jobs are skipped. Interrupted jobs stop by default; `--restart-incomplete` archives the old attempt under `_interrupted/` and restarts at round one. Configuration/source/runtime/device mismatches stop execution. There is no checkpoint recovery.

**Document alongside:** add one row per attempt to `EXPERIMENT_LOG.md`, including failures. Maintain an expected-versus-finished manifest. Record which full method/seed groups are ready for comparison. Draft limitations and related work while these jobs run; do not use test observations to retune the primary experiment.

## 8. Run sensitivity checks separately

After the primary configurations and targets are frozen, these existing commands can generate follow-ups anchored to the base-grid winners:

```bash
python sweep.py extend --device mps --eval_batch_size 500 --best best_configs_primary.json --followup_root tuning/followups_v1 --tune_rounds 50
python sweep.py tau --device mps --eval_batch_size 500 --best best_configs_primary.json --followup_root tuning/followups_v1 --tune_rounds 50
```

Use 30 rounds for C/D. Do not overwrite `best_configs_primary.json` with follow-up winners. Report budgets for each method and label follow-up results exploratory/sensitivity. Keep tau sweeps anchored to fixed learning rates. Add `--followups tuning/followups_v1` to `analyze.py all` to include separate sensitivity results. The loader is not recursive; do not point it at the parent `tuning/`.

**Document alongside:** record each additional configuration, reason, validation score and budget. Write the sensitivity subsection only from those logged comparisons. An exploratory final comparison using new winners would need its own labeled run root and additional compute.

## 9. Generate, audit and write results

For the primary comparison:

```bash
MPLCONFIGDIR=scratch/mpl python analyze.py all --runs runs/primary_v1 --tuning tuning/base_v1 --best best_configs_primary.json --targets targets.json --out results/step7
```

(As run: Step 7 outputs are in `results/step7/`; the paper uses `make figures`, which writes `results/step8/` with the follow-ups, hypotheses and diagnostics.)

First verify the expected configuration/seed manifest, matching round counts, partition equality across methods for the same alpha/seed, finite metrics, and consistent package/code provenance. Figure 2 now uses full completed-seed curves with completion counts. Missing/interrupted manifest entries stop complete analysis; publish partial subsets only under an explicitly documented separate reporting protocol.

Inspect Tables 1-3 and Figures 1-4 against their source CSVs. Report final accuracy as the mean of the last five rounds and seed mean/spread as specified; rounds-to-target uses a trailing five-round mean, with unreachable targets censored. Never interpret “not reached” as the final round number. Report numerical divergence and finite low-performing runs honestly.

**Document alongside:** create `RESULTS.md` with status/date, five-line setup, Figure 2, Table 2, a supported finding, limitations, remaining runs, and a repository link. Write paper sections in this order: Setup/Methods, Results, Related Work, Introduction, Abstract. Each Results claim should identify its generated table/figure and underlying run group. Keep bibliographic records and reading notes; verify references before citing them.

## 10. Finish with a reproducible handoff

Commit small raw logs, configs, partitions, statuses, target/winner files, analysis outputs and documentation. Test installation and a small validation-only run from a clean checkout. Give the reader the exact experiment roots and command to regenerate tables. Record the environment and commit used for the reported results; tag a reviewed snapshot such as `v0.1-results` when it exists.

(Historical plan.) The PDF proposes 12 December for setup/timing/tuning, 13 December for selection and final runs, and 14 December for analysis, with a 15 December package. Treat these as internal targets conditional on measured compute, not a promise of completion. Verify any external submission deadline independently. A transparent partial-results summary is preferable to implying unfinished experiments are complete.

## Daily working rhythm

| When | Implementation or experiment work | Documentation at the same time |
| --- | --- | --- |
| Before a run | Check tests, protocol, output root and committed code | Record purpose, exact command, expected outputs and stopping rule |
| While it runs | Monitor status, device and validation diagnostics | Write Methods, read related work, record operational events |
| After a run | Audit logs and compare expected versus actual outputs | Record outcome, failures, artifact paths and next action |
| End of session | Review changes and commit coherent work | Append dated decisions; update progress and paper status |

## Google notebook maintenance

After every meaningful step, update [the lab notebook](https://docs.google.com/document/d/1HrCOOqiouHOwg4Y64fCAqpVFg6vtq3UUYucxQdXXlQw/edit?tab=t.0) with changed status, decisions, commands, verification outcomes and evidence links. Keep it aligned with NOTES.md and EXPERIMENT_LOG.md. Store screenshots with their underlying logs under the corresponding results folder; label synthetic evidence separately from research results.
