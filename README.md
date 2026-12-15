# Does server-side adaptivity help under label skew?

**Experiments complete, write-up in preparation.** See [RESULTS.md](RESULTS.md) for Figure 2, Table 2 and the run evidence.

A tuning-matched comparison of **FedAvg, FedProx, FedAdam and FedYogi** on CIFAR-10 with Dirichlet label skew.

Every method gets the same nine-configuration tuning budget on a held-out validation split. The winning settings, accuracy targets and hypothesis rules were fixed before any test evaluation. This repository contains the code, the frozen protocol, the raw per-round logs of every run, and the scripts that regenerate every table and figure in the paper draft.

This is a single-process PyTorch **simulation**. It is not a deployed federated-learning service and it does not propose a new optimizer.

## Main results

Final test accuracy is the mean over rounds 96–100 for each seed, reported as the mean ± sample SD over three seeds (0, 1, 2). Lower α means stronger label skew.

| Method | α = 0.1 | α = 0.5 |
| --- | ---: | ---: |
| FedAvg | 54.0 ± 2.9% | 63.6 ± 0.7% |
| FedProx | 54.0 ± 2.9% | 63.6 ± 0.7% |
| FedAdam | 54.8 ± 8.3% | 68.4 ± 2.2% |
| FedYogi | 54.7 ± 7.2% | 68.7 ± 1.3% |

Median rounds to reach the frozen test-accuracy targets of 35%, 40% and 45%:

| Method | α = 0.1 | α = 0.5 |
| --- | --- | --- |
| FedAvg | 23 / 38 / 52 | 13 / 18 / 28 |
| FedProx | 23 / 38 / 52 | 13 / 18 / 28 |
| FedAdam | 17 / 23 / 36 | 14 / 20 / 28 |
| FedYogi | 17 / 23 / 36 | 14 / 20 / 28 |

All method and α groups reached every target in 3 of 3 seeds.

- **α = 0.5:** the adaptive methods finish about 5 points ahead, and every adaptive seed is above every FedAvg seed. The gap only opens after about round 40, once all targets have been reached, so rounds-to-target does not show it.
- **α = 0.1:** the adaptive methods reach the targets sooner, but their final accuracy is noisy. On seed 1 both finish below FedAvg (47.6% and 48.2% against 53.1%).
- **FedProx** is almost identical to FedAvg with one local epoch: per-seed final accuracy differs by at most 0.042 points.
- **Tuning matters:** FedAvg's spread across its tuning grid (13.5 points, best minus median) is larger than the adaptive methods' best validation advantage (4.4 points). Part of that advantage comes with a larger client learning rate (0.1 against 0.03).

![Test accuracy against round](results/step8/fig2_test_accuracy_vs_round.png)

### Hypotheses

The hypotheses and their decision rules were written down before any test evaluation; they are in [docs/PROTOCOL.md](docs/PROTOCOL.md). Verdicts are computed from the raw run logs by `hypotheses.py`.

| | Hypothesis | Verdict |
| --- | --- | --- |
| H1 | Adaptive methods reach targets faster than FedAvg at α = 0.1, with a smaller gap at α = 1.0 | Partially evaluated: α = 1.0 was not run. At α = 0.1, both adaptive methods reached at least two targets in fewer median rounds. |
| H2 | FedAvg's tuning spread exceeds the adaptive advantage | Met (13.548 > 4.404 points) |
| H3 | FedProx's mean lies inside FedAvg's seed range | Met at both α values (descriptive overlap, not statistical equivalence) |
| H4 | Adaptive methods are more sensitive to τ than FedAvg is to its server learning rate | Not supported (τ ranges 12.9 and 13.1 points against 39.7) |

With three seeds these are descriptive comparisons. No significance tests are reported.

## Where each result comes from

Every number below was checked against the file named next to it. Per-seed final accuracies (mean of rounds 96–100) are in the `final_last5_pct` column of `results/step8/table5_diagnostics_long.csv`; each comes from `runs/primary_v1/<method>_a<α>_s<seed>/rounds.csv`. Tuning scores are the mean validation accuracy over rounds 46–50 of the named run's `rounds.csv`.

| Claim | File |
| --- | --- |
| Final accuracy at α = 0.5: FedAdam 68.4 ± 2.2%, FedYogi 68.7 ± 1.3%, FedAvg and FedProx 63.6 ± 0.7% | `results/step8/table1_final_test_accuracy.md` |
| Final accuracy at α = 0.1: FedAvg and FedProx 54.0 ± 2.9%, FedAdam 54.8 ± 8.3%, FedYogi 54.7 ± 7.2% | `results/step8/table1_final_test_accuracy.md` |
| At α = 0.5 every adaptive seed (65.96–70.03%) is above every FedAvg seed (62.93–64.23%) | `results/step8/table5_diagnostics_long.csv` |
| At α = 0.1, seed 1, FedAdam and FedYogi finish at 47.59% and 48.23% against FedAvg's 53.07% | `results/step8/table5_diagnostics_long.csv` |
| FedProx and FedAvg per-seed final accuracy differ by at most 0.016 points (α = 0.1) and 0.042 points (α = 0.5) | `results/step8/table5_diagnostics_long.csv` |
| Median rounds to 35/40/45%: α = 0.1 FedAvg 23/38/52, FedAdam and FedYogi 17/23/36; α = 0.5 FedAvg 13/18/28, FedAdam and FedYogi 14/20/28 | `results/step8/table2_rounds_to_target.md` |
| Every method, α and seed reached all three targets (72 of 72); the latest at α = 0.5 was round 29 | `results/step8/table2_long.csv` |
| Test accuracy against round | `results/step8/fig2_test_accuracy_vs_round.png`, every seed in `results/step8/fig4_every_seed.png` |
| H1–H4 verdicts, including G = 13.548 and A = 4.404 points (H2) and τ ranges 12.876 and 13.092 against 39.740 points (H4) | `results/step8/table4_hypotheses.md`, `results/step8/table4_hypotheses_detail.json` |
| Tuning spread (best, median, worst, best minus median) for each method's nine configurations | `results/step8/table3_tuning_spread.md` |
| FedAvg at client LR 0.03: server LR 0.3 scores 39.79%, 1.0 scores 53.34%, 3.0 scores 13.60% | `tuning/base_v1/fedavg_a0.5_s100_client_lr0.03_server_lr{0.3,1,3}/rounds.csv` |
| FedAvg at server LR 3.0 scores 11.75–14.91% at every client LR | `tuning/base_v1/fedavg_a0.5_s100_client_lr*_server_lr3/rounds.csv` |
| At client LR 0.03 the best FedAdam and FedYogi scores are 54.51% and 55.20%; FedAvg at client LR 0.1, server LR 1.0 scores 52.73% | `tuning/base_v1/fedadam_a0.5_s100_client_lr0.03_*`, `tuning/base_v1/fedyogi_a0.5_s100_client_lr0.03_*`, `tuning/base_v1/fedavg_a0.5_s100_client_lr0.1_server_lr1/` |
| Frozen winners and their validation scores | `best_configs_primary.json` |
| Frozen targets of 35%, 40% and 45%, bound to the winners file by its hash | `targets.json` |
| Follow-ups: FedProx μ 0.0001 53.23%; FedAdam and FedYogi client LR 0.316 50.52% and 50.54%; τ 0.0001 50.79% and 50.36%; τ 0.01 44.87% and 44.36% | `tuning/followups_v1/*/rounds.csv`, plotted in `results/step8/fig3_hyperparameter_sensitivity.png` |
| Late round-to-round change over rounds 81–100: α = 0.1 FedAvg/FedProx 4.29–6.57 points, adaptive 3.50–4.74; α = 0.5 FedAvg/FedProx 0.91–1.96, adaptive 2.29–4.16 | `results/step8/table5_diagnostics.md` |
| On α = 0.1, seed 1, FedAdam and FedYogi end 12.43 and 11.55 points below their own test peaks (60.02% and 59.78%, round 92). Peaks are selected on test data and shown only as an illustration | `results/step8/table5_diagnostics_long.csv` |
| Mean client-update norm: FedAvg 0.452–0.511, FedAdam and FedYogi 0.799–0.943 | `results/step8/table5_diagnostics.md` |
| 36 tuning, 7 follow-up and 24 final runs, all complete, none diverged | `manifest.json` and each run's `status.json` in `tuning/base_v1/`, `tuning/followups_v1/`, `runs/primary_v1/` |
| 141,034 model parameters, hence 5,641,360 bytes uploaded per round (analytical) | `n_params` in `runs/primary_v1/*/config.json` |
| The 24 final runs took 11.46 job-hours in total | `wall_total_s` in `runs/primary_v1/*/status.json` |

## Study design

| Item | Setting |
| --- | --- |
| Data | CIFAR-10. 45,000 training images for clients, a fixed class-balanced validation set of 5,000 (500 per class) taken from the official training split, and the official 10,000-image test set used only in the final phase |
| Clients | 20, partitioned per class with Dirichlet proportions (α = 0.1 and 0.5); 10 sampled per round |
| Local training | One epoch of SGD, batch 32, no momentum or weight decay |
| Model | CNN with GroupNorm, width 32, 141,034 parameters |
| Tuning | Nine configurations per method at α = 0.5, seed 100, 50 rounds; winner = best mean validation accuracy over rounds 46–50 |
| Final runs | Four methods × two α values × three seeds × 100 rounds = 24 runs |
| Sensitivity | Seven validation-only follow-ups: one step beyond each grid edge, plus τ ∈ {0.0001, 0.01}. These never replace the primary winners |
| Hardware | Apple M4 (MPS), 16 GiB, macOS, Python 3.14.7, PyTorch 2.11.0 |

Frozen primary winners, from [best_configs_primary.json](best_configs_primary.json):

| Method | Client LR | Server LR | FedProx μ | τ | Validation score |
| --- | ---: | ---: | ---: | ---: | ---: |
| FedAvg | 0.03 | 1.0 | 0 | — | 53.340% |
| FedProx | 0.03 | 1.0 | 0.001 | — | 53.292% |
| FedAdam | 0.1 | 0.03 | — | 0.001 | 57.744% |
| FedYogi | 0.1 | 0.03 | — | 0.001 | 57.448% |

The targets (35%, 40% and 45%) were derived from the FedAvg winner's validation curve and frozen in [targets.json](targets.json) before any test result existed. That file is bound to the winners file by its hash.

## Repository layout

| Path | Contents |
| --- | --- |
| `fl_core.py` | Data splits, Dirichlet partition, model, client and server updates, run logging, and the validation/test safeguards |
| `run.py` | A single validation-only run; it cannot evaluate on test data |
| `sweep.py` | `tune`, `pick-best`, `extend`, `tau` and `final` sweeps, with manifests and safe resume |
| `analyze.py` | Target derivation and Tables 1–3 and Figures 1–4 from the run logs |
| `hypotheses.py` | Table 4: H1–H4 verdicts from the raw logs |
| `diagnostics.py` | Table 5: post hoc late-training diagnostics (descriptive only, never used for selection) |
| `tests/` | 43 synthetic and protocol regression tests |
| `docs/PROTOCOL.md` | The frozen protocol: methods, selection, metrics and hypothesis rules |
| `docs/PAPER_DRAFT.md` | Paper draft with all sections |
| `NOTES.md` | Dated decision log. `sweep.py final` requires it to be committed |
| `best_configs_primary.json`, `targets.json` | Frozen winners and targets |
| `tuning/base_v1/` | 36 primary tuning runs |
| `tuning/followups_v1/` | 7 sensitivity follow-up runs |
| `runs/primary_v1/` | 24 final runs. `_interrupted/` keeps two earlier attempts that were stopped and rerun |
| `results/step8/` | Tables 1–5, Figures 1–4 and the hypothesis detail file |

Each run folder holds `config.json` (configuration, seeds, commit, source and runtime hashes, device and package versions), `partition.csv`, `rounds.csv` (per-round metrics) and `status.json`.

## Reproducing the results

### Set up and test

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt   # exact validated versions; requirements.txt lists direct dependencies
python -m pip check
make test                                         # 43 tests
```

The lockfile was produced on macOS arm64. On other platforms, install PyTorch wheels for that platform.

### Regenerate every table and figure from the committed logs

No dataset or GPU is needed for this step.

```bash
make figures OUT=scratch/check
```

This runs `analyze.py all`, `hypotheses.py` and `diagnostics.py` and writes into `scratch/check`. Comparing the output with `results/step8/` should show identical files; on the original machine all 17 match byte for byte. `analyze.py all` first checks the final manifest against the frozen winners, targets and source hashes.

### Rerun the experiments

CIFAR-10 is downloaded by torchvision into `data/`, which is not committed. On the Apple M4 a round took about 15 seconds. The full study is about 20 hours of compute: 36 tuning runs, 24 final runs and 7 follow-ups.

```bash
python run.py --method fedavg --alpha 0.5 --seed 0 --rounds 3 --out_root scratch/pilot   # quick validation-only check

# Rerun the 36 tuning jobs into a new folder
python sweep.py tune   --device mps --eval_batch_size 500 --tuning_root tuning/rerun

# Rerun the 24 final jobs with the frozen winners and targets
python sweep.py final  --device mps --eval_batch_size 500 --alphas 0.1 0.5 --runs_root runs/rerun

# Rerun the 7 sensitivity follow-ups
python sweep.py extend --device mps --eval_batch_size 500 --followup_root tuning/followups_rerun
python sweep.py tau    --device mps --eval_batch_size 500 --followup_root tuning/followups_rerun
```

Use `--dry_run` to list jobs without running them, and `python sweep.py --help` for every option. Selecting new winners (`sweep.py pick-best`) and freezing new targets (`analyze.py freeze-targets`) follow the order set out in [docs/PROTOCOL.md](docs/PROTOCOL.md); write them to new file names so the frozen originals stay intact. Existing output folders are never overwritten. A sweep skips finished jobs and stops if the configuration, source or device differs. An interrupted job is restarted only with `--restart-incomplete`, which keeps the old files under `_interrupted/`. `final` evaluates on the test set only if the winners, targets, protocol, source and lockfile are committed and unchanged.

Results on other hardware will not be bitwise identical.

## Provenance notes

- **`git_dirty`:** almost every run records `git_dirty: true`. The flag counts untracked files, and each sweep creates its output folder before training starts. Provenance rests on the recorded commit and the source and runtime hashes instead. All tuning, final and follow-up runs record the same source hash.
- **Interrupted attempts:** two final-run attempts were interrupted, kept under `runs/primary_v1/_interrupted/`, and rerun from round 1. One stopped at round 32 and the other during setup. No run diverged.
- **Wall times:** two FedYogi follow-up runs show inflated wall times because the laptop slept. Their accuracy is unaffected.
- **`docs/PROTOCOL.md` is frozen on purpose.** Its hash is part of every run's source fingerprint, so it has not been edited since the runs began, and three of its lines are out of date:
  - Line 29 says the compute profile is "pending step 4". The reduced profile (α 0.1 and 0.5 only) was chosen after timing pilots.
  - Line 90 names `results/step3` for synthetic checks and `results/primary_v1` for paper exhibits. The synthetic-check outputs were later removed from the repository and remain in the Git history; the paper exhibits are in `results/step8/`.
  - Line 92 links the project's Google lab notebook, which is not public, and mentions `EXPERIMENT_LOG.md`, which was removed and remains in the Git history.
- **Upload size:** the per-round upload of 5,641,360 bytes (141,034 parameters × 4 bytes × 10 clients) is analytical. The simulator does not model networking.

## Limitations

- One dataset (CIFAR-10), one small model, simulation only.
- α = 1.0 was not run, so H1 is only partly tested.
- Hyperparameters were tuned at α = 0.5 and reused at α = 0.1.
- One tuning seed, three final seeds, one local epoch.
- The sensitivity follow-ups give the adaptive methods an unequal extra budget. They are reported separately and never change the winners.
- The adaptive advantage cannot be separated from their larger client learning rate.
- Results are specific to this hardware and software stack.

## Paper and citation

The working draft, with related work and 16 references, is in [docs/PAPER_DRAFT.md](docs/PAPER_DRAFT.md). It has not been peer reviewed. Please cite the repository until a version is published:

```
Does Server-Side Adaptivity Help Under Label Skew? A Tuning-Matched Comparison of
FedAvg, FedProx, FedAdam and FedYogi. https://github.com/TirthVora-257/flaas, 2026.
```

## License

Released under the [MIT License](LICENSE): you may use, modify and share the code, run logs and generated results, provided the copyright and license notice is kept. CIFAR-10 itself is not included and remains under its own terms.
