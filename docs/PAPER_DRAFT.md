# FLaaS empirical study - working draft

Status as of 14 December 2026. CIFAR-10 validation pilots informed the compute profile. Primary tuning, the 24-run final comparison, the sensitivity follow-ups and the hypothesis audit are complete; Results are audited against the generated exhibits in `results/step8/`. All sections are drafted; citations and numbers still need a final pass before conversion to a conference template. Protocol 1.0 is in PROTOCOL.md.

## Working title

Does Server-Side Adaptivity Help Under Label Skew? A Tuning-Matched Comparison of FedAvg, FedProx, FedAdam and FedYogi

## Abstract

Adaptive server optimizers such as FedAdam and FedYogi are often proposed as a remedy for the slow, tuning-sensitive training of federated averaging on non-identically distributed client data. We compare FedAvg, FedProx, FedAdam and FedYogi on CIFAR-10 under Dirichlet label skew (alpha 0.1 and 0.5, 20 simulated clients), giving every method the same nine-configuration tuning budget on a held-out validation split. Winners, accuracy targets and hypothesis decision rules were fixed before any test evaluation. Over three seeds of 100 rounds, the outcome depends on both the degree of skew and the metric. At alpha 0.5 the tuned adaptive methods reach higher final test accuracy than FedAvg (68.4 ± 2.2% and 68.7 ± 1.3% against 63.6 ± 0.7%) but reach fixed accuracy targets no sooner. At alpha 0.1 they reach the targets sooner (median 36 against 52 rounds for 45%), but their mean final accuracy is within one point of FedAvg's and varies widely across seeds. FedProx is indistinguishable from FedAvg with one local epoch. FedAvg's spread across its tuning grid (13.5 points from best to median) exceeds the best adaptive method's validation advantage over FedAvg (4.4 points), and part of that advantage comes with a larger client learning rate that FedAvg did not benefit from. These are descriptive results from one dataset, one small model and a simulation; we report no significance tests.

## Introduction

Federated learning trains a shared model across clients that keep their data local, typically by averaging locally updated models each round (McMahan et al., 2017). When clients hold different label distributions, federated averaging (FedAvg) loses accuracy (Hsu et al., 2019; Hsieh et al., 2020). Two families of remedies modify different sides of the protocol. Client-side methods such as FedProx add a proximal term that keeps local models close to the global one (Li et al., 2020). Server-side methods treat the averaged client update as a pseudo-gradient and apply an adaptive optimizer to it, as in FedAdam and FedYogi (Reddi et al., 2021).

Comparisons between optimizers are sensitive to how much tuning each one receives and over which search space (Choi et al., 2019; Sivaprasad et al., 2020). This matters for federated server optimizers in particular, because one motivation for adaptivity is that FedAvg is hard to tune (Reddi et al., 2021). If FedAvg receives less tuning, or a poorly centred grid, an adaptive method can appear better for reasons that have little to do with adaptivity. We therefore ask: when every method receives the same base hyperparameter-search budget, do adaptive server optimizers improve final accuracy or reduce the rounds needed to reach a fixed accuracy under label skew, and how much do these comparisons depend on tuning?

We answer this with a controlled simulation on CIFAR-10 with 20 clients and per-class Dirichlet label skew at alpha 0.1 and 0.5. Each of the four methods receives nine base configurations, tuned at alpha 0.5 on a class-balanced validation split carved from the training set. Winners are selected by validation score alone. Three accuracy targets are frozen from the FedAvg validation curve, and four hypotheses with explicit decision rules are fixed before the test set is used. The final comparison then runs each winner for 100 rounds on three seeds per condition, with partitions, initialization, client sampling and data order shared across methods. Validation-only follow-up runs check the selected grid edges and the adaptive methods' tau parameter without changing the winners.

The comparison does not produce a single winner. At moderate skew (alpha 0.5) the tuned adaptive methods finish about five points higher than FedAvg, but only after the curves separate late in training, so they reach the frozen targets no sooner. At strong skew (alpha 0.1) they reach the targets sooner, but final accuracy is noisy enough that their mean is within one point of FedAvg's. FedProx behaves like FedAvg. FedAvg's own spread across its tuning grid is larger than the adaptive methods' validation advantage at the tuning point, and that advantage is partly tied to the larger client learning rate the adaptive winners use.

Our contributions are:

- a tuning-matched comparison protocol for federated server optimizers, with validation-only selection and accuracy targets and hypothesis decision rules fixed before test evaluation;
- results for FedAvg, FedProx, FedAdam and FedYogi at two levels of label skew, showing that the comparison changes with the skew level and with the choice between final accuracy and rounds to target;
- an analysis of what limits these conclusions: late-training volatility under strong skew, the coupling between the server optimizer and the client learning rate, and the dependence of tuning-sensitivity measures on grid span.

We do not propose a new optimizer. The study uses one dataset, one small model and a single-machine simulation, and its three-seed results are descriptive.

## Research question

When methods receive the same base hyperparameter-search budget, do adaptive server optimizers improve accuracy or reduce rounds to a fixed target under Dirichlet label skew? How much do the observed comparisons depend on tuning?

## Experimental setup

We run a single-process PyTorch (Paszke et al., 2019) simulation on CIFAR-10 (Krizhevsky, 2009). The official training split is divided into 45,000 client-training examples and a fixed class-balanced validation split of 5,000 examples. The 10,000-image official test split is reserved for final evaluation after configuration selection and target freezing.

Training data are partitioned among 20 clients using per-class Dirichlet proportions. The selected compute profile B covers alpha values 0.1 and 0.5. Partitions are redrawn until each client has at least ten examples. Ten clients are sampled uniformly per round. The architecture is a five-convolution GroupNorm network with 141,034 parameters.

The final comparison uses 100 rounds, one local epoch, SGD, batch size 32 and reporting seeds 0, 1 and 2. Tuning uses seed 100 at alpha 0.5. Partitioning, initialization, participation and local data order are derived independently from the run seed and shared across methods. All runs used an Apple M4 GPU via MPS with an evaluation batch size of 500. The validation pilots informed the compute estimate and profile choice before tuning.

## Methods and tuning

All four methods share the same client procedure: each sampled client runs one epoch of minibatch SGD from the current global model x_t and returns its update Δ_i = x_{t,i} − x_t. The server forms Δ_t as the average of the Δ_i weighted by client sample counts. FedAvg (McMahan et al., 2017) averages the client models, which is the server step x_{t+1} = x_t + η Δ_t with η = 1; following Reddi et al. (2021), we treat η as a server learning rate, so other values scale the averaged update. FedProx (Li et al., 2020) uses the same server step with η = 1 but has each client minimize F_k(w) + (μ/2)‖w − x_t‖², where x_t is the round-start global model (Li et al., 2020, Eq. 2); with μ = 0, SGD and the same amount of local work on every client it reduces to FedAvg (Li et al., 2020, §3).

FedAdam and FedYogi, the server-side counterparts of Adam (Kingma and Ba, 2015) and Yogi (Zaheer et al., 2018), follow Algorithm 2 of Reddi et al. (2021), with the sample-count weighting of their Algorithm 5: m_t = β1 m_{t−1} + (1 − β1) Δ_t; FedAdam sets v_t = β2 v_{t−1} + (1 − β2) Δ_t², FedYogi sets v_t = v_{t−1} − (1 − β2) Δ_t² sign(v_{t−1} − Δ_t²) (Zaheer et al., 2018); and x_{t+1} = x_t + η m_t / (√v_t + τ), all element-wise. As in that algorithm there is no bias correction. We use β1 = 0.9 and β2 = 0.99, the values Reddi et al. use in their experiments, and initialize v_{−1} = τ², the smallest value their initialization condition v_{−1} ≥ τ² allows. The constant τ sets the degree of adaptivity, with smaller values more adaptive (Reddi et al., 2021, §3).

Each method receives nine base configurations: three client learning rates crossed with three method-specific settings, as specified in PROTOCOL.md. Winners are selected only from complete, finite base-grid runs by mean validation accuracy over the final five tuning rounds. Failed attempts count toward the budget. Edge extensions and tau checks are separate exploratory sensitivity experiments and cannot replace primary winners.

Three target accuracies are fixed from trailing-five-round validation means of the primary FedAvg winner at 30%, 60% and 90% of the tuning horizon, rounded down to five percentage points. If this fails to produce three distinct increasing valid targets, a documented pre-test protocol amendment is required. Targets and winner configurations are committed before any final test evaluation.

## Evaluation and reproducibility

Final accuracy is the last-five-round mean per seed, summarized with mean and sample standard deviation over completed seeds. Rounds-to-target, the communication measure reported by McMahan et al. (2017), uses trailing-five-round test means, reports the median including censoring, and includes the reached/attempted count. Diverged runs are not assigned invented accuracy or horizon values. Curves of completed runs retain their full horizon; failures are labeled separately.

Every run records its configuration, seeds, commit, source/runtime hashes, device and versions, partition counts, round metrics and terminal status. Scripts regenerate tables and figures from these artifacts. The final sweep contains 24 complete 100-round runs (four methods, alpha 0.1 and 0.5, three seeds per condition). Run-level artifacts are under `runs/primary_v1/`; the paper's tables and figures are generated into `results/step8/` (the original Step 7 outputs remain in `results/step7/`).

## Results

Every number in this section comes from an exhibit in `results/step8/`, generated from the raw run CSVs by `analyze.py`, `hypotheses.py` and `diagnostics.py` (`make figures` regenerates all of them byte for byte). Tables 1–3 and Figures 1, 2 and 4 are byte-identical to the Step 7 outputs; Figure 3 adds the validation-only follow-ups. All results are descriptive: three reporting seeds per condition and one tuning seed, with no significance testing.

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

### Late-training diagnostics

**Table 5.** Descriptive diagnostics over the last 20 of 100 rounds of each final run, as min–max across the three seeds. Mean abs. change between rounds: mean absolute difference in test accuracy between consecutive rounds. Test peak minus final: highest test accuracy reached in the run minus the final (last-five-round) accuracy; the peak is selected on test data, so it is not a performance estimate and is used for no other result. Client-update norm: mean L2 norm of the sampled clients' local updates. Computed after the final runs by `diagnostics.py`; source: `table5_diagnostics.md`, per-run values in `table5_diagnostics_long.csv`.

| alpha | Method | Mean abs. change between rounds (points) | Test peak minus final (points) | Client-update norm |
|---|---|---|---|---|
| 0.1 | FedAvg | 4.29–6.52 | 4.48–7.20 | 0.482–0.511 |
| 0.1 | FedProx | 4.36–6.57 | 4.41–7.16 | 0.482–0.511 |
| 0.1 | FedAdam | 3.50–4.74 | 1.05–12.43 | 0.886–0.943 |
| 0.1 | FedYogi | 3.65–4.59 | 3.94–11.55 | 0.869–0.942 |
| 0.5 | FedAvg | 0.91–1.93 | 0.54–2.90 | 0.452–0.459 |
| 0.5 | FedProx | 0.93–1.96 | 0.66–2.94 | 0.452–0.459 |
| 0.5 | FedAdam | 3.27–4.16 | 2.36–6.59 | 0.809–0.815 |
| 0.5 | FedYogi | 2.29–3.36 | 2.75–4.36 | 0.799–0.810 |

**Figures.** Figure 1 (`fig1_partitions.png`): client class composition for seed 0 at each alpha. Figure 2 (`fig2_test_accuracy_vs_round.png`): mean test accuracy per round with min–max bands over three seeds; the FedAvg line lies under the FedProx line because their curves almost coincide. Figure 3 (`fig3_hyperparameter_sensitivity.png`): base-grid and follow-up validation scores per method, and the tau check for the adaptive methods. Figure 4 (`fig4_every_seed.png`): test accuracy per round for every seed.

## Discussion and limitations

### What the results show

Under an equal nine-configuration tuning budget, the two adaptive server optimizers and FedAvg rank differently depending on the label skew and on the metric. At alpha 0.5, FedAdam and FedYogi finish about five points higher than FedAvg, and every adaptive seed finishes above every FedAvg seed, but they reach the three frozen targets no sooner. At alpha 0.1 the opposite holds: they reach every target 6–16 rounds sooner in median, but their mean final accuracy is within one point of FedAvg's and varies far more across seeds. FedProx is indistinguishable from FedAvg in both settings. These are three-seed descriptive comparisons on one dataset and model; we make no significance claims.

### The two metrics measure different phases of training

The frozen targets (35%, 40%, 45%) were taken from FedAvg's validation curve over the 50-round tuning horizon, before any test data were seen. At alpha 0.5 every seed reaches all three by round 29, while the adaptive and FedAvg mean curves only separate after about round 40 (Figure 2). Rounds-to-target therefore summarizes early progress, and final accuracy summarizes the end of a 100-round run; at alpha 0.5 they disagree because the gap opens after the targets are met. We keep the frozen targets: choosing higher ones now, after seeing the test curves, would be a post hoc choice. A study aimed at late-training speed would need targets fixed in advance from a longer validation horizon.

### Final accuracy at alpha 0.1 is noisy

Under strong skew the test curves oscillate from round to round. Over the last 20 rounds, the mean absolute change between consecutive rounds is 4.3–6.6 points for FedAvg and FedProx and 3.5–4.7 points for FedAdam and FedYogi, against 0.9–1.9 points for FedAvg at alpha 0.5 (Table 5). A five-round mean taken from such a curve depends on where in the oscillation the run ends. On seed 1, where both adaptive methods finish below FedAvg, their last-five-round means lie 12.4 and 11.6 points below the highest test accuracy each reached earlier in the run (60.0% and 59.8%, both at round 92); FedAvg's lies 4.5 points below its own peak. These peaks are chosen by looking at test accuracy, so they are not performance estimates and play no part in any result; they show only that the seed-1 deficit reflects late fluctuation rather than a run that never improved. With three seeds we cannot tell whether the adaptive methods are generally less stable at alpha 0.1. The protocol's last-five-round metric was fixed in advance, and we report it unchanged.

At alpha 0.5 the pattern reverses: the adaptive curves fluctuate more than FedAvg's late in training (2.3–4.2 against 0.9–1.9 points per round) but stay above them.

### The adaptive gain is not separable from the client learning rate

Both adaptive winners use client learning rate 0.1, while FedAvg's winner uses 0.03. Their mean client-update norm over the last 20 rounds is correspondingly about twice FedAvg's (0.80–0.94 against 0.45–0.51; Table 5). The tuning grid gives a partial check, from one tuning seed: at client learning rate 0.03, FedAdam and FedYogi scored 54.5% and 55.2% against FedAvg's 53.3%, and FedAvg at client learning rate 0.1 (server rate 1.0) scored 52.7%. So the adaptive methods were ahead at equal client rate, but more than half of their tuned advantage (4.1–4.4 points) comes with the larger client step, which FedAvg did not benefit from. Our comparison is between independently tuned configurations, as the protocol intends; it does not isolate the server optimizer's effect.

### Tuning sensitivity depends on the grids

H2 and H4 summarize how much each method's validation score varies across its grid, and both outcomes depend on the grid chosen. FedAvg's large best-minus-median gap arises because only its server learning rate 1.0 works well: server rate 0.3 scored 37.3–39.9% and 3.0 scored 11.8–14.9% at every client rate, so six of its nine configurations lie far below the best, and a grid centred differently would give a different gap. For H4, FedAvg's server rate spans a factor of 10 (0.3–3.0), while tau spans a factor of 100 (0.0001–0.01), and the two parameters act differently. The finding that the adaptive methods were less sensitive to tau than FedAvg was to its server rate holds only for these grids, at one tuning seed. More generally, a fixed nine-configuration budget places the grid edges differently for each method; the follow-ups checked the selected edges, but their extra runs were unequal across methods (zero for FedAvg, one for FedProx, three each for FedAdam and FedYogi) and they do not change any primary result.

### FedProx

The FedProx winner uses the smallest grid value, mu = 0.001, and the follow-up at 0.0001 scored almost the same. With one local epoch (about 70 local steps for a client of average size), local models have limited room to move away from the global model, so the proximal term has little to correct. This is consistent with Li et al. (2022), who also found FedProx close to FedAvg when the best mu is small. We expect the comparison could differ with more local epochs or stronger systems heterogeneity, which we did not test.

### Limitations

- **Scope.** One dataset (CIFAR-10), one small GroupNorm CNN (141,034 parameters), 20 simulated clients with 10 sampled per round, one local epoch and 100 rounds. The simulation does not model networking, client dropout, stragglers or differing client hardware; the upload size (5,641,360 bytes per round) is an analytical count and is the same for all four methods.
- **Alpha 1.0 omitted.** The compute profile dropped alpha 1.0, so H1 is only partially evaluated and we cannot say how the gaps change at milder skew.
- **Tuning transfer.** All methods were tuned once at alpha 0.5, seed 100, for 50 rounds, and the winners were reused at alpha 0.1 and for 100 rounds. Settings tuned for alpha 0.1 or for a longer horizon could rank the methods differently.
- **Seeds.** Each tuning configuration was run on one seed, and each final group on three. Group standard deviations at alpha 0.1 are large, and we report no p-values or confidence intervals.
- **Unequal follow-up budget.** The validation-only follow-ups gave the adaptive methods more extra runs than FedAvg or FedProx; they are reported separately and do not affect the winners.
- **Reproducibility.** All runs used PyTorch on an Apple M4 GPU (MPS). Seeds fix partitions, initialization, client sampling and data order, but bit-identical results on other hardware or software versions are not guaranteed. Run records flag uncommitted files because the sweep writes its outputs into untracked folders; provenance rests instead on the recorded commit and the source and runtime hashes in each run's configuration. Two follow-up runs have inflated wall-clock times because the computer slept; their accuracies are unaffected.

## Related work

**Federated averaging and label skew.** FedAvg trains a shared model by averaging locally updated client models each round (McMahan et al., 2017). Its accuracy falls as client label distributions diverge: Hsu et al. (2019) report this on CIFAR-10 across a range of Dirichlet concentrations, and Hsieh et al. (2020) find skewed labels cause large accuracy losses across several decentralized learning algorithms and models. FedProx adds a proximal term to each client objective to keep local updates near the round-start global model (Li et al., 2020). SCAFFOLD attributes FedAvg's degradation on heterogeneous data to drift in the clients' local updates and corrects it with control variates (Karimireddy et al., 2020); it is outside our comparison. In a benchmark of label, feature and quantity skew, Li et al. (2022) find that no algorithm performs best in all settings and that FedProx usually converges at the same speed and to similar accuracy as FedAvg, because the best μ is small. Our FedProx winner also uses the smallest base-grid μ, and our FedProx and FedAvg runs are nearly identical.

**Adaptive server optimizers.** Reddi et al. (2021) treat the averaged client update as a pseudo-gradient for a server optimizer and introduce FedAdagrad, FedAdam and FedYogi; FedYogi uses the Yogi second-moment update of Zaheer et al. (2018). They motivate this by the difficulty of tuning FedAvg and report improvements from adaptive server optimizers. They select hyperparameters by average training loss, because validation data are often unavailable in federated settings; our simulation can hold out a validation split, so we select on it. Hsu et al. (2019) propose server momentum (FedAvgM) as another server-side remedy for skewed data; our code implements FedAvgM, but it is outside the four-method comparison. We use the published FedAdam and FedYogi update rules (see Methods) rather than proposing a new optimizer; our question is how their advantage over FedAvg looks when every method receives the same tuning budget.

**Synthetic label skew.** Hsu et al. (2019) draw each client's class distribution as q ~ Dir(αp) with a uniform prior p and give every client the same number of examples (100 clients of 500 CIFAR-10 images). Yurochkin et al. (2019) instead draw, for each class k, proportions p_k ~ Dir_J(0.5) over J clients and give client j a p_{k,j} share of that class. Li et al. (2022) adopt this per-class scheme as p_k ~ Dir_N(β) in their benchmark and use β = 0.5 in their main label-skew experiments. We use the same per-class scheme, so client dataset sizes differ, with 20 clients and α ∈ {0.1, 0.5}.

**Normalization.** Batch normalization (Ioffe and Szegedy, 2015) normalizes with statistics of each training minibatch. Group normalization computes its statistics within groups of channels of each example, so its behavior does not depend on batch size (Wu and He, 2018). Hsieh et al. (2020) find that batch normalization is particularly affected by skewed labels in decentralized learning and that group normalization recovers much of the lost accuracy. Our model therefore uses group normalization and has no running batch statistics to aggregate.

**Comparing optimizers fairly.** Choi et al. (2019) show that optimizer rankings in deep learning can change with the hyperparameter search space and tuning protocol. Sivaprasad et al. (2020) argue that benchmarks should account for the cost and difficulty of tuning, not only the best result. These studies concern centralized training. We apply the same concern to federated server optimizers by giving every method the same nine-configuration grid, selecting winners on validation data only, and reporting the spread of the whole grid (Table 3) next to the winners.

## References

- Choi, D., Shallue, C. J., Nado, Z., Lee, J., Maddison, C. J., and Dahl, G. E. On Empirical Comparisons of Optimizers for Deep Learning. arXiv:1910.05446, 2019.
- Hsieh, K., Phanishayee, A., Mutlu, O., and Gibbons, P. B. The Non-IID Data Quagmire of Decentralized Machine Learning. In *Proceedings of the 37th International Conference on Machine Learning (ICML)*, PMLR 119:4387–4398, 2020.
- Hsu, T.-M. H., Qi, H., and Brown, M. Measuring the Effects of Non-Identical Data Distribution for Federated Visual Classification. arXiv:1909.06335, 2019. (NeurIPS 2019 Workshop on Federated Learning.)
- Ioffe, S. and Szegedy, C. Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. In *Proceedings of the 32nd International Conference on Machine Learning (ICML)*, PMLR 37, pp. 448–456, 2015.
- Karimireddy, S. P., Kale, S., Mohri, M., Reddi, S., Stich, S., and Suresh, A. T. SCAFFOLD: Stochastic Controlled Averaging for Federated Learning. In *Proceedings of the 37th International Conference on Machine Learning (ICML)*, PMLR 119, pp. 5132–5143, 2020.
- Kingma, D. P. and Ba, J. Adam: A Method for Stochastic Optimization. In *International Conference on Learning Representations (ICLR)*, 2015. arXiv:1412.6980.
- Krizhevsky, A. Learning Multiple Layers of Features from Tiny Images. Technical report, University of Toronto, 2009.
- Li, Q., Diao, Y., Chen, Q., and He, B. Federated Learning on Non-IID Data Silos: An Experimental Study. In *Proceedings of the IEEE International Conference on Data Engineering (ICDE)*, pp. 965–978, 2022. doi:10.1109/ICDE53745.2022.00077. (Also arXiv:2102.02079.)
- Li, T., Sahu, A. K., Zaheer, M., Sanjabi, M., Talwalkar, A., and Smith, V. Federated Optimization in Heterogeneous Networks. In *Proceedings of Machine Learning and Systems (MLSys)*, vol. 2, pp. 429–450, 2020.
- McMahan, H. B., Moore, E., Ramage, D., Hampson, S., and Agüera y Arcas, B. Communication-Efficient Learning of Deep Networks from Decentralized Data. In *Proceedings of the 20th International Conference on Artificial Intelligence and Statistics (AISTATS)*, PMLR 54:1273–1282, 2017.
- Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Kopf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., Bai, J., and Chintala, S. PyTorch: An Imperative Style, High-Performance Deep Learning Library. In *Advances in Neural Information Processing Systems 32 (NeurIPS)*, 2019.
- Reddi, S. J., Charles, Z., Zaheer, M., Garrett, Z., Rush, K., Konečný, J., Kumar, S., and McMahan, H. B. Adaptive Federated Optimization. In *International Conference on Learning Representations (ICLR)*, 2021.
- Sivaprasad, P. T., Mai, F., Vogels, T., Jaggi, M., and Fleuret, F. Optimizer Benchmarking Needs to Account for Hyperparameter Tuning. In *Proceedings of the 37th International Conference on Machine Learning (ICML)*, PMLR 119:9036–9045, 2020.
- Wu, Y. and He, K. Group Normalization. In *Proceedings of the European Conference on Computer Vision (ECCV)*, pp. 3–19, 2018.
- Yurochkin, M., Agarwal, M., Ghosh, S., Greenewald, K., Hoang, N., and Khazaeni, Y. Bayesian Nonparametric Federated Learning of Neural Networks. In *Proceedings of the 36th International Conference on Machine Learning (ICML)*, PMLR 97:7252–7261, 2019.
- Zaheer, M., Reddi, S., Sachan, D., Kale, S., and Kumar, S. Adaptive Methods for Nonconvex Optimization. In *Advances in Neural Information Processing Systems 31 (NeurIPS)*, pp. 9793–9803, 2018.
