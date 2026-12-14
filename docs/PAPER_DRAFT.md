# FLaaS empirical study - working draft

Status as of 14 December 2026. CIFAR-10 validation pilots informed the compute profile. Primary tuning, the 24-run final comparison, the sensitivity follow-ups and the hypothesis audit are complete; Results are audited against the generated exhibits in `results/step8/`. Protocol 1.0 is in PROTOCOL.md.

## Working title

Does Server-Side Adaptivity Help Under Label Skew? A Tuning-Matched Comparison of FedAvg, FedProx, FedAdam and FedYogi

## Research question

When methods receive the same base hyperparameter-search budget, do adaptive server optimizers improve accuracy or reduce rounds to a fixed target under Dirichlet label skew? How much do the observed comparisons depend on tuning?

## Experimental setup

We run a single-process PyTorch simulation on CIFAR-10. The official training split is divided into 45,000 client-training examples and a fixed class-balanced validation split of 5,000 examples. The 10,000-image official test split is reserved for final evaluation after configuration selection and target freezing.

Training data are partitioned among 20 clients using per-class Dirichlet proportions. The selected compute profile B covers alpha values 0.1 and 0.5. Partitions are redrawn until each client has at least ten examples. Ten clients are sampled uniformly per round. The architecture is a five-convolution GroupNorm network with 141,034 parameters.

The final comparison uses 100 rounds, one local epoch, SGD, batch size 32 and reporting seeds 0, 1 and 2. Tuning uses seed 100 at alpha 0.5. Partitioning, initialization, participation and local data order are derived independently from the run seed and shared across methods. All runs used an Apple M4 GPU via MPS with an evaluation batch size of 500. The validation pilots informed the compute estimate and profile choice before tuning.

## Methods and tuning

FedAvg aggregates client updates by sample count and applies a tuned server step. FedProx adds a proximal penalty relative to the round-start global parameters during local training. FedAdam and FedYogi apply adaptive server updates with beta1=0.9, beta2=0.99 and initial second-moment state tau squared. Algorithm citations and equation references must be checked against the original papers before manuscript submission.

Each method receives nine base configurations: three client learning rates crossed with three method-specific settings, as specified in PROTOCOL.md. Winners are selected only from complete, finite base-grid runs by mean validation accuracy over the final five tuning rounds. Failed attempts count toward the budget. Edge extensions and tau checks are separate exploratory sensitivity experiments and cannot replace primary winners.

Three target accuracies are fixed from trailing-five-round validation means of the primary FedAvg winner at 30%, 60% and 90% of the tuning horizon, rounded down to five percentage points. If this fails to produce three distinct increasing valid targets, a documented pre-test protocol amendment is required. Targets and winner configurations are committed before any final test evaluation.

## Evaluation and reproducibility

Final accuracy is the last-five-round mean per seed, summarized with mean and sample standard deviation over completed seeds. Rounds-to-target uses trailing-five-round test means, reports the median including censoring, and includes the reached/attempted count. Diverged runs are not assigned invented accuracy or horizon values. Curves of completed runs retain their full horizon; failures are labeled separately.

Every run records its configuration, seeds, commit, source/runtime hashes, device and versions, partition counts, round metrics and terminal status. Scripts regenerate tables and figures from these artifacts. The final sweep contains 24 complete 100-round runs (four methods, alpha 0.1 and 0.5, three seeds per condition). Run-level artifacts are under `runs/primary_v1/`; generated summaries are in `results/step7/`.

## Results

Every number in this section comes from an exhibit in `results/step8/`, generated from the raw run CSVs by `analyze.py` and `hypotheses.py`. Tables 1–3 and Figures 1, 2 and 4 are byte-identical to the Step 7 outputs; Figure 3 adds the validation-only follow-ups. All results are descriptive: three reporting seeds per condition and one tuning seed, with no significance testing.

### Completion

All 24 final runs (four methods, alpha 0.1 and 0.5, seeds 0–2) completed 100 rounds. All 36 base-tuning runs and all 7 sensitivity follow-ups completed 50 rounds. No run diverged. Two final attempts were interrupted (one at round 32, one during setup); both were preserved and restarted from round one, and neither contributes to any statistic.

### Final test accuracy

**Table 1.** Final test accuracy (%), mean ± sample SD over three seeds. Per seed, the value is the mean test accuracy over rounds 96–100. Source: `table1_final_test_accuracy.md`.

| Method | alpha = 0.1 | alpha = 0.5 |
|---|---:|---:|
| FedAvg | 54.0 ± 2.9 | 63.6 ± 0.7 |
| FedProx | 54.0 ± 2.9 | 63.6 ± 0.7 |
| FedAdam | 54.8 ± 8.3 | 68.4 ± 2.2 |
| FedYogi | 54.7 ± 7.2 | 68.7 ± 1.3 |

At alpha 0.5, FedAdam and FedYogi finish 4.8 and 5.1 points above FedAvg on average, and every adaptive seed (65.96–70.03%) is above every FedAvg seed (62.93–64.23%). At alpha 0.1 the four means lie within 0.8 points of each other, but the adaptive methods vary much more across seeds (SD 8.3 and 7.2 points against 2.9). Figure 4 shows the source of that spread: on seed 1 both adaptive methods finish below FedAvg (47.59% and 48.23% against 53.07%), while on seeds 0 and 2 they finish above it. FedProx and FedAvg differ by at most 0.016 points (alpha 0.1) and 0.042 points (alpha 0.5) on any seed.

### Rounds to target

**Table 2.** Median rounds for the trailing five-round mean test accuracy to reach each frozen target. Every method/alpha group reached every target in 3/3 seeds, so no value is censored. Source: `table2_rounds_to_target.md`.

| alpha | Method | 35% | 40% | 45% |
|---|---|---:|---:|---:|
| 0.1 | FedAvg | 23 | 38 | 52 |
| 0.1 | FedProx | 23 | 38 | 52 |
| 0.1 | FedAdam | 17 | 23 | 36 |
| 0.1 | FedYogi | 17 | 23 | 36 |
| 0.5 | FedAvg | 13 | 18 | 28 |
| 0.5 | FedProx | 13 | 18 | 28 |
| 0.5 | FedAdam | 14 | 20 | 28 |
| 0.5 | FedYogi | 14 | 20 | 28 |

At alpha 0.1 both adaptive methods reach every target sooner than FedAvg, by 6, 15 and 16 rounds in median. At alpha 0.5 they are level with FedAvg or one to two rounds slower. Figure 2 explains why the alpha 0.5 accuracy gap does not appear here: the mean curves overlap for roughly the first 40 rounds and separate afterwards, while every seed reached all three targets by round 29 (median at most 28). The targets were frozen from the FedAvg validation curve over the 50-round tuning horizon, so they measure early progress, not the late-training gap.

### Sensitivity to hyperparameters

**Table 3.** Spread of base-grid validation scores at alpha 0.5, seed 100 (nine configurations per method, 50 rounds). Score = mean validation accuracy over rounds 46–50. Source: `table3_tuning_spread.md`.

| Method | Best (%) | Median (%) | Worst (%) | Best minus median (points) | Diverged |
|---|---:|---:|---:|---:|---:|
| FedAvg | 53.3 | 39.8 | 11.8 | 13.5 | 0/9 |
| FedProx | 53.3 | 52.0 | 48.4 | 1.3 | 0/9 |
| FedAdam | 57.7 | 52.1 | 26.9 | 5.6 | 0/9 |
| FedYogi | 57.4 | 51.4 | 26.3 | 6.0 | 0/9 |

FedAvg has the widest spread. Figure 3 shows that it comes from the server learning rate: server LR 3.0 scored 11.8–14.9% at every client learning rate, against 50–53% at server LR 1.0. FedProx's spread is the narrowest because its grid varies mu with the server step fixed at 1.0. FedAdam and FedYogi score lowest at client LR 0.01 with server LR 0.1 (26.9% and 26.3%).

The validation-only follow-ups (Figure 3) change one setting at a time from each primary winner. One grid step beyond each selected edge scored below the winner: FedProx mu 0.0001 reached 53.232% (winner 53.292%), and client LR 0.316 reached 50.516% for FedAdam and 50.544% for FedYogi (winners 57.744% and 57.448%). Moving tau from 0.001 to 0.0001 or 0.01 lowered the score to 50.788% and 44.868% for FedAdam, and 50.360% and 44.356% for FedYogi. These runs do not replace the primary winners, and their extra budget is unequal across methods (zero runs for FedAvg, one for FedProx, three each for FedAdam and FedYogi).

### Hypotheses

**Table 4.** Hypothesis outcomes under the decision rules fixed in `docs/PROTOCOL.md` before the final runs. Source: `table4_hypotheses.md`, with all intermediate values in `table4_hypotheses_detail.json`.

| | Decision rule (abbreviated) | Outcome |
|---|---|---|
| H1 | At alpha 0.1, an adaptive method needs fewer median rounds than FedAvg for at least two targets, with a smaller gap at alpha 1.0 | Partially evaluated. Alpha 1.0 was not run; at alpha 0.1 both adaptive methods are faster on all three targets |
| H2 | G = FedAvg best minus median grid score exceeds max(0, A), A = best adaptive minus best FedAvg | Met: G = 13.548 points, A = 4.404 points |
| H3 | Mean FedProx final accuracy lies inside the FedAvg seed range at each alpha | Met at alpha 0.1 and 0.5 (descriptive overlap, not equivalence) |
| H4 | An adaptive method's validation range over three tau values exceeds FedAvg's range over its three server learning rates | Not supported: 12.876 (FedAdam) and 13.092 (FedYogi) against 39.740 points |

**Figures.** Figure 1 (`fig1_partitions.png`): client class composition for seed 0 at each alpha. Figure 2 (`fig2_test_accuracy_vs_round.png`): mean test accuracy per round with min–max bands over three seeds; the FedAvg line lies under the FedProx line because their curves almost coincide. Figure 3 (`fig3_hyperparameter_sensitivity.png`): base-grid and follow-up validation scores per method, and the tau check for the adaptive methods. Figure 4 (`fig4_every_seed.png`): test accuracy per round for every seed.

## Discussion and limitations

Known design limits: one dataset, small model, simulation only, tuning at alpha 0.5 reused elsewhere, one local epoch, and only three reporting seeds. Follow-up sensitivity budgets are unequal and remain separate from these primary results. Hardware-specific determinism is not guaranteed. Profile B omits alpha 1.0, so we can evaluate H1 only partially.

## Related work and references

Pending verified reading notes and bibliographic records for FedAvg, FedProx, adaptive federated optimization, Dirichlet label-skew studies, GroupNorm and optimizer-comparison methodology. No publication venue or novelty claim is established by this draft.

## Introduction and abstract

Write after the findings are audited. Do not claim a winning method or publication status in advance.
