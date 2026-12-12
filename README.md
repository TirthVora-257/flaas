# FLaaS: tuning-matched comparison of FedAvg, FedProx, FedAdam, FedYogi (CIFAR-10, Dirichlet label skew)

**Status (12 December 2026):** clean project environment established; all 11 synthetic tests passed. Exact package versions are saved in `requirements-lock.txt`. CIFAR-10 experiments have not started. Protocol corrections identified in the review remain pending before research runs.

Start with [the execution guide](START_AND_RUN.md), [review findings](REVIEW_FINDINGS.md), and [experiment log](EXPERIMENT_LOG.md). The commands below describe the current implementation; the guide explains the required corrections and intended research workflow.

Plain-PyTorch simulator (no Flower needed). 20 clients, 10 sampled per round, 1 local epoch, plain SGD, small GroupNorm CNN
(about 141k parameters), central evaluation of the global model on a 5,000-image validation split and the 10,000-image test set
every round. For one seed, every method gets the same partition, initial weights, client-sampling sequence and data order.

## Setup (once)
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python -m pytest -q tests          # must pass before any CIFAR-10 run (about 10 s)

For the validated package versions on a compatible platform, install from `requirements-lock.txt` instead. The baseline uses Python 3.14.7 on macOS arm64; see [the experiment log](EXPERIMENT_LOG.md) for hardware, test commands and device availability.

## Time one round, then pick a compute profile
    python run.py --method fedavg --alpha 0.5 --seed 0 --rounds 3 --out_root scratch
    # wall_s column in scratch/fedavg_a0.5_s0/rounds.csv; download/preprocessing time is excluded

## Pipeline
    python sweep.py tune                  # (--tune_rounds 30 shortens it) 36 runs: 4 methods x 9 configurations, alpha 0.5, seed 100, 50 rounds -> tuning/
    python sweep.py pick-best             # -> best_configs.json (score = mean validation accuracy of the last 5 rounds)
    python sweep.py extend                # one follow-up run beyond each grid edge that a best configuration sits on
    python sweep.py tau                   # tau in {1e-4, 1e-2} for FedAdam and FedYogi
    python sweep.py pick-best             # again: the winner may change
    python analyze.py suggest-targets     # tuned FedAvg validation curve -> choose 3 targets, write NOTES.md, create targets.json
    python sweep.py final --alphas 0.1 0.5 1.0 --seeds 0 1 2     # -> runs/; finished jobs are skipped on rerun
    python analyze.py all                 # tables and figures into results/ (the Makefile in the zip wraps this as: make figures)

Sweep execution skips runs that already have a status.json. An interrupted run restarts from round one; there is no checkpoint recovery. Use distinct output roots when changing a protocol or configuration. `run.py` can overwrite an existing run. Sweep `--dry_run` lists what would run.

The current pipeline evaluates test accuracy during tuning and allows follow-up searches to change winners under unequal total budgets. Resolve these issues using the review and execution guide before running a comparison described as tuning-matched.
Optional fifth method: add `--methods fedavg fedprox fedadam fedyogi fedavgm` (FedAvg with server momentum, Hsu et al. 2019).

## What each run folder holds
rounds.csv (one row per round), config.json (hyperparameters, four seeds, git commit, versions, device, command, client sizes),
partition.csv (20 x 10 class counts), status.json (complete or diverged). Diverged runs are kept and reported.

## Known limits (state them in the paper)
One dataset, one small model, simulation only, hyperparameters tuned at alpha = 0.5 and reused at 0.1 and 1.0,
3 seeds, 1 local epoch. GPU runs are not bitwise reproducible across different hardware.
