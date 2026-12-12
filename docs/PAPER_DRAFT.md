# FLaaS empirical study - working draft

Status as of 13 December 2026. CIFAR-10 validation pilots informed the compute profile. Primary tuning and final evaluation are pending. Protocol 1.0 is in PROTOCOL.md.

## Working title

Does Server-Side Adaptivity Help Under Label Skew? A Tuning-Matched Comparison of FedAvg, FedProx, FedAdam and FedYogi

## Research question

When methods receive the same base hyperparameter-search budget, do adaptive server optimizers improve accuracy or reduce rounds to a fixed target under Dirichlet label skew? How much do the observed comparisons depend on tuning?

## Experimental setup

We plan a single-process PyTorch simulation on CIFAR-10. The official training split is divided into 45,000 client-training examples and a fixed class-balanced validation split of 5,000 examples. The 10,000-image official test split is reserved for final evaluation after configuration selection and target freezing.

Training data are partitioned among 20 clients using per-class Dirichlet proportions. The selected compute profile B covers alpha values 0.1 and 0.5. Partitions are redrawn until each client has at least ten examples. Ten clients are sampled uniformly per round. The architecture is a five-convolution GroupNorm network with 141,034 parameters.

The final comparison uses 100 rounds, one local epoch, SGD, batch size 32 and reporting seeds 0, 1 and 2. Tuning uses seed 100 at alpha 0.5. Partitioning, initialization, participation and local data order are derived independently from the run seed and shared across methods. The plan uses an Apple M4 GPU via MPS and an evaluation batch size of 500. The validation pilots informed the compute estimate and profile choice before tuning.

## Methods and tuning

FedAvg aggregates client updates by sample count and applies a tuned server step. FedProx adds a proximal penalty relative to the round-start global parameters during local training. FedAdam and FedYogi apply adaptive server updates with beta1=0.9, beta2=0.99 and initial second-moment state tau squared. Algorithm citations and equation references must be checked against the original papers before manuscript submission.

Each method receives nine base configurations: three client learning rates crossed with three method-specific settings, as specified in PROTOCOL.md. Winners are selected only from complete, finite base-grid runs by mean validation accuracy over the final five tuning rounds. Failed attempts count toward the budget. Edge extensions and tau checks are separate exploratory sensitivity experiments and cannot replace primary winners.

Three target accuracies are fixed from trailing-five-round validation means of the primary FedAvg winner at 30%, 60% and 90% of the tuning horizon, rounded down to five percentage points. If this fails to produce three distinct increasing valid targets, a documented pre-test protocol amendment is required. Targets and winner configurations are committed before any final test evaluation.

## Evaluation and reproducibility

Final accuracy is the last-five-round mean per seed, summarized with mean and sample standard deviation over completed seeds. Rounds-to-target uses trailing-five-round test means, reports the median including censoring, and includes the reached/attempted count. Diverged runs are not assigned invented accuracy or horizon values. Curves of completed runs retain their full horizon; failures are labeled separately.

Every run records its configuration, seeds, commit, source/runtime hashes, device and versions, partition counts, round metrics and terminal status. Scripts regenerate tables and figures from these artifacts. Commit and environment details for the actual research runs will be added once those runs exist.

## Results

Pending. Do not insert synthetic-test accuracy, test-suite duration or synthetic throughput as CIFAR-10 findings. Planned exhibits: partition composition, final test accuracy, rounds-to-target, primary tuning spread, sensitivity and per-seed curves.

## Discussion and limitations

Pending results. Known design limits: one dataset, small model, simulation only, tuning at alpha 0.5 reused elsewhere, one local epoch, and a small number of seeds. Follow-up sensitivity budgets are unequal and will be disclosed separately. Hardware-specific determinism is not guaranteed. Profile B omits alpha 1.0, so we can evaluate H1 only partially.

## Related work and references

Pending verified reading notes and bibliographic records for FedAvg, FedProx, adaptive federated optimization, Dirichlet label-skew studies, GroupNorm and optimizer-comparison methodology. No publication venue or novelty claim is established by this draft.

## Introduction and abstract

Write after the findings are audited. Do not claim a winning method or publication status in advance.
