# CIFAR-10 federated optimisation benchmark

**Experiments complete, write-up in preparation.** This is a descriptive simulation study on one dataset.

## Setup

Four methods (FedAvg, FedProx, FedAdam and FedYogi) were benchmarked on CIFAR-10 with 20 simulated clients under Dirichlet label skew. The same held-out validation protocol at α = 0.5 was used to select from nine primary configurations per method; seven separate sensitivity runs did not change those selections. The final comparison used 24 runs: four methods, two α settings, three seeds (0, 1 and 2), and 100 rounds per run.

Final test accuracy is the mean of rounds 96–100 for each seed, then reported as mean ± sample SD over 3 seeds. Rounds to target use a trailing five-round mean of test accuracy.

## Final test accuracy

| Method | α = 0.5 | α = 0.1 |
| --- | ---: | ---: |
| FedAvg | 63.6 ± 0.7% | 54.0 ± 2.9% |
| FedProx | 63.6 ± 0.7% | 54.0 ± 2.9% |
| FedAdam | 68.4 ± 2.2% | 54.8 ± 8.3% |
| FedYogi | 68.7 ± 1.3% | 54.7 ± 7.2% |

At α = 0.5, mean test accuracy (± sample SD over 3 seeds) was 68.4 ± 2.2% for FedAdam and 68.7 ± 1.3% for FedYogi, vs 63.6 ± 0.7% for FedAvg. At α = 0.1, final mean accuracies were within 1 percentage point, but both adaptive methods reached 45% test accuracy in a median of 36 rounds vs 52 for FedAvg. All three seeds in every group reached the target. The adaptive methods had larger between-seed spread at α = 0.1; this comparison does not establish statistical significance or a wall-clock speedup.

## Figure 2 and Table 2

![Figure 2. Test accuracy by communication round](results/step8/fig2_test_accuracy_vs_round.png)

[Table 2: median rounds to target (35%, 40% and 45%)](results/step8/table2_rounds_to_target.md)

See the [full final accuracy table](results/step8/table1_final_test_accuracy.md), [run manifest](runs/primary_v1/manifest.json), [raw per-round logs](runs/primary_v1/), [analysis code](analyze.py) and [protocol](docs/PROTOCOL.md).
