# FLaaS: tuning-matched federated optimizer comparison

**Status (12 December 2026):** protocol safeguards implemented; synthetic verification and evidence are recorded in [results/step3](results/step3/README.md). CIFAR-10 experiments have not started. Next: measure validation-only pilot runs and choose a compute profile.

A plain-PyTorch, single-process comparison of FedAvg, FedProx, FedAdam and FedYogi on CIFAR-10 under Dirichlet label skew. This is a simulation study, not a deployed service. Full design: 20 clients, 10 participants/round, one local epoch, GroupNorm CNN (141,034 parameters), alpha {0.1,0.5,1.0}, three reporting seeds. Methods share partition, initialization, participation and data order for a given seed.

## Project records

- [Protocol 1.0](docs/PROTOCOL.md): methods, equal-budget selection, metrics, hypotheses and recovery rules.
- [Execution guide](START_AND_RUN.md): run and document each step together.
- [Experiment log](EXPERIMENT_LOG.md) and [append-only decisions](NOTES.md).
- [Paper draft](docs/PAPER_DRAFT.md): Setup/Methods only; results pending.
- [Google lab notebook](https://docs.google.com/document/d/1HrCOOqiouHOwg4Y64fCAqpVFg6vtq3UUYucxQdXXlQw/edit?tab=t.0): update after meaningful milestones.
- [Initial review](REVIEW_FINDINGS.md): historical findings with current resolution notes.

## Environment and tests

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip check
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q tests
```

The validated baseline is Python 3.14.7 on macOS arm64. Use platform-appropriate PyTorch wheels on other hardware and record any environment changes. `.venv` and datasets are excluded from Git.

## Validation-only pilot

```bash
python run.py --method fedavg --alpha 0.5 --seed 0 --rounds 3 --out_root scratch/pilot_v1
```

`run.py` cannot enable test evaluation. Inspect validation metrics and `wall_s`; download/preprocessing are outside the round timer. Benchmark every primary method and memory use before choosing profile A-D. Use `--eval_batch_size` consistently if memory requires smaller evaluation batches. No real-data runtime has been established yet.

## Primary pipeline (profile A examples)

```bash
python sweep.py tune --dry_run
python sweep.py tune
python sweep.py pick-best
python analyze.py suggest-targets
python analyze.py freeze-targets
# Record targets and profile in NOTES.md; commit winners, targets, notes and scientific source.
python sweep.py final --dry_run
python sweep.py final
python analyze.py all --out results/primary_v1
```

Defaults: base grid in `tuning/base_v1`, winners in `best_configs_primary.json`, targets in `targets.json`, final runs in `runs/primary_v1`. Exactly nine base configurations per method determine primary winners. All attempts must finish or diverge; at least one valid completed configuration is required per method. Missing/extra/corrupt logs stop selection.

Final runs require committed, unchanged winners, targets, protocol, source and lockfile. Targets are hash-bound to the selected winners and derived only from primary FedAvg validation. Test tensors and test metrics are enabled only in this final phase. For reduced profiles, use matching `--tune_rounds` on tune, pick-best and follow-up commands; choose final alpha/seeds/rounds according to the protocol.

## Separate sensitivity study

```bash
python sweep.py extend --followup_root tuning/followups_v1
python sweep.py tau --followup_root tuning/followups_v1
python analyze.py all --followups tuning/followups_v1 --out results/primary_v1
```

Follow-ups use validation only and do not replace primary winners. Their unequal extra budgets are disclosed. Table 3 always describes the base grid; the sensitivity figure may include follow-ups. Do not merge their output directories into the base grid.

## Recovery and provenance

Sweeps skip only matching complete/diverged jobs. Configuration, scientific-source, runtime or device mismatches stop execution. An interrupted job requires `--restart-incomplete`, which archives its prior files under `_interrupted/` and restarts at round one. There are no checkpoints. `run.py` refuses to overwrite finished runs. Use one writer per output root.

Each run writes `config.json`, `partition.csv`, `rounds.csv`, `status.json`; sweeps add a manifest. Pilots/tuning have no test columns. Numerical divergence is recorded with a reason; finite chance-level accuracy is not automatically labeled divergence. Final analysis rejects missing/interrupted runs, retains full completed curves and reports failures separately.

## Limits

One dataset, small model, simulation only, tuning at alpha 0.5 reused elsewhere, one local epoch, few reporting seeds. GPU results are not guaranteed bitwise identical across hardware. Synthetic checks and benchmarks establish implementation behavior, not CIFAR-10 accuracy or publication findings.
