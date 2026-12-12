# FLaaS protocol 1.0

Frozen methodology: 12 December 2026, before CIFAR-10 runs. This supersedes the original plan where noted below. This is an empirical simulator study, not a deployed FLaaS service or a new optimizer.

## Question and comparison

Under Dirichlet label skew, do FedAdam/FedYogi improve final accuracy or rounds-to-target over tuning-matched FedAvg/FedProx? How sensitive are these methods to their searched hyperparameters?

Primary methods: FedAvg, FedProx, FedAdam, FedYogi. Each receives exactly nine base configurations at alpha 0.5, seed 100. Diverged attempts count toward the budget. Follow-up edge extensions and tau checks are exploratory sensitivity experiments and never replace primary winners. FedAvgM is implemented but excluded from the four-method primary study.

## Data and model

- CIFAR-10 official training set: 500 examples per class selected for validation by NumPy RandomState seed 0; remaining 45,000 examples used for client training. Official test split: 10,000 examples.
- The standard dataset archive may physically contain test files when downloaded. Pilots, base tuning and sensitivity runs never instantiate the test dataset, construct test tensors, evaluate it, or write/print test metrics.
- Normalization mean (0.4914, 0.4822, 0.4465), standard deviation (0.2470, 0.2435, 0.2616). No augmentation.
- SmallCNN: five 3x3 convolutional layers, GroupNorm, ReLU, two max-pools, adaptive average pooling and a linear classifier. Width 32; 141,034 trainable parameters; no BatchNorm running-state buffers.
- Per-class Dirichlet proportions across 20 clients; alpha in {0.1, 0.5, 1.0}. Integer cumulative cuts; redraw until every client has at least 10 samples. Client sizes are unequal. Save class counts and client sizes.

## Training and randomness

Ten uniformly sampled clients per round, one local epoch, batch size 32, plain SGD without momentum or weight decay. Aggregate updates by the participating clients' sample counts. FedProx adds mu/2 times squared distance from the frozen round-start global parameters. FedAdam/FedYogi use beta1=0.9, beta2=0.99, initial second moment tau squared, and no bias correction. FedAvg server lr=1 is plain averaging; tuned server learning rates scale that update.

Report seeds 0, 1, 2. For seed s, use partition=s, initialization=s+1000, client sampling=s+2000, local order=s+3000. Methods share these random inputs for a given alpha/seed. CPU repeatability is tested; cross-device bitwise equivalence is not claimed.

## Budget and profile decision

Full profile A: 50 tuning rounds, 100 final rounds, three alpha values and three reporting seeds. Base tuning = 36 jobs / 1,800 rounds; final = 36 jobs / 3,600 rounds. Primary total = 5,400 rounds. Up to 12 follow-up jobs add 600 rounds.

Compute profile is **pending step 4 measurements**; no profile or real-data seconds-per-round is claimed yet. The methods, selection rules and metrics are frozen now. Before tuning, record the chosen profile in NOTES.md and EXPERIMENT_LOG.md and commit that decision. Use a new versioned output root for any change after runs begin.

| Profile | Alpha | Seeds | Tuning / final rounds | Primary rounds | Maximum with follow-ups |
| --- | --- | --- | --- | --- | --- |
| A | 0.1, 0.5, 1.0 | 0, 1, 2 | 50 / 100 | 5,400 | 6,000 |
| B | 0.1, 0.5 | 0, 1, 2 | 50 / 100 | 4,200 | 4,800 |
| C | 0.1, 0.5 | 0, 1, 2 | 30 / 60 | 2,520 | 2,880 |
| D | 0.1, 0.5 | 0, 1 | 30 / 60 | 2,040 | 2,400 |

Cut alpha 1.0 before reducing horizons, then reduce seeds if necessary. Apply cuts equally to all primary methods. H1 is only partially evaluated without alpha 1.0. Evaluation batch size defaults to 2,500; benchmark memory and set a consistent value before tuning. Evaluation batching is a resource setting, not a tuning dimension.

## Primary grids and winner selection

Client lr in {0.01, 0.03, 0.1} for all methods, crossed with:

| Method | Second parameter | Fixed values |
| --- | --- | --- |
| FedAvg | server lr {0.3, 1.0, 3.0} | mu=0 |
| FedProx | mu {0.001, 0.01, 0.1} | server lr=1 |
| FedAdam | server lr {0.01, 0.03, 0.1} | tau=0.001 |
| FedYogi | server lr {0.01, 0.03, 0.1} | tau=0.001 |

Select by mean validation accuracy over the last five tuning rounds. Require the exact expected grid and terminal status for all nine attempts per method. Completed runs must contain all expected rounds and finite scores in [0,1]. Require at least one valid completed run per method. Missing, unfinished, extra or corrupted runs block selection. Ties use lexicographic run-name order. Save winner metadata and source references in best_configs_primary.json.

Extensions move one step beyond each selected grid edge; learning rates move by sqrt(10), mu by 10. Tau checks use {0.0001, 0.01} at the primary adaptive winner's fixed client/server learning rates. Keep these in tuning/followups_v1, separate from tuning/base_v1. Report the extra budget and any divergence separately. Table 3's primary spread uses only the nine-run grids.

## Targets and test-set gate

From the primary selected FedAvg validation curve, take trailing five-round mean accuracies at ceil(0.30T), ceil(0.60T), ceil(0.90T), with a minimum round index of 5. Round each down to the nearest 0.05. The resulting three targets must be distinct, increasing, and strictly between 0 and 1. If not, stop: document a target-rule amendment using validation evidence before viewing any test result; never silently fabricate three targets.

`analyze.py suggest-targets` displays this rule's output. `freeze-targets` creates targets.json exclusively (refuses overwrite), binds it to the primary winner-file hash and records the source curve/rounds. Record the values in NOTES.md and commit winners, targets and decisions before final runs. The final CLI verifies these files and the scientific source/protocol/lockfile are committed and unchanged. It revalidates primary winner evidence before loading test data.

## Metrics, failure and reporting rules

- Final accuracy per seed: mean of the last five test rounds. Report mean and sample SD across completed seeds, with attempted/completed/diverged counts. Do not impute an accuracy for divergence.
- Rounds-to-target: first round whose trailing five-round mean test accuracy reaches the fixed target. Unreached targets remain censored, never replaced by the final round number. Any numerically diverged run is counted as not reaching for this primary metric, even if an earlier partial curve crossed the target.
- Median rounds-to-target includes censored entries as infinity; with two seeds, one censored entry makes the displayed median censored. Always include the reached/attempted fraction.
- Figure 2 summarizes completed full-horizon curves only, with min-max bands and completed/attempted counts. It must not truncate successful curves to a failed seed's prefix. Figure 4 shows individual available curves and labels divergence. Missing/interrupted runs block a complete analysis rather than silently reducing denominators.
- Numerical divergence: non-finite global weights, local losses/drifts or evaluation metrics. Record a reason. Finite chance-level accuracy is a poor-learning result, not numerical divergence; investigate using validation before launching full sweeps.
- Client drift is the unweighted mean client update norm; logged train loss is the participating-sample-weighted average of each client's mean minibatch loss.
- Upload is an analytical FP32 parameter count: parameters x 4 bytes x selected clients = 5,641,360 bytes/default round. It excludes downloads and networking overhead; no network is simulated.
- Per-round timing includes local training, aggregation and enabled evaluation. Dataset download/preprocessing and initial model/partition setup are excluded. Record those separately. Validation-only tuning timing is not interchangeable with final timing, which includes test evaluation.

## Hypothesis decision rules

H1: at alpha 0.1, an adaptive method has lower median rounds-to-target than FedAvg for at least two targets, with a smaller gap at alpha 1.0. Compare only targets with finite medians for both methods at both alphas; report other targets descriptively as censored. Without two comparable targets or alpha 1.0, H1 is inconclusive/partially evaluated.

H2: use only alpha 0.5, seed 100 base-grid validation scores on the same tuning horizon. Let G be best FedAvg minus median completed FedAvg grid score; let A be max(best FedAdam, best FedYogi) minus best FedAvg. The operational criterion is G > max(0, A). Report G, A, completion counts and final-test differences separately. This describes tuning sensitivity, not causality or statistical significance. It corrects the original plan's ambiguous validation/test metric comparison.

H3: at each included alpha, mean completed-seed FedProx final accuracy lies within the min-max interval of completed-seed FedAvg final accuracies. Require all planned seeds of both methods to complete; otherwise label this criterion inconclusive. This is descriptive overlap, not evidence of statistical equivalence.

H4: at each adaptive primary winner's fixed client/server rates, calculate validation-score range across tau {0.0001,0.001,0.01}. Compare with FedAvg's score range across its three server rates at its primary winner's fixed client lr. Evaluate FedAdam and FedYogi separately; require all three completed finite values for each range, otherwise report divergence and mark the comparison inconclusive. No pooling across unrelated learning rates.

No significance claims or p-values are planned with three seeds. Null or inconclusive outcomes are retained.

## Run identity, recovery and evidence

Record normalized configuration, four seeds, configuration/source/runtime hashes, Git commit and dirty state, package versions, device, timezone-aware start time, command, client sizes and parameter count. Sweeps write expected-job manifests. Resuming execution requires matching configuration, scientific source, runtime and device; use a new output root for incompatible changes.

Completed/diverged runs are never overwritten. An unfinished run requires explicit --restart-incomplete: archive its folder under _interrupted and restart at round one. There are no checkpoints. Run one writer per output root; concurrent writers are not supported.

Store tests, raw timings, diagnostic screenshots and benchmark summaries in results/step3. These are synthetic validation artifacts, not paper results. Store real experiments later under tuning/ and runs/, and generated paper exhibits under results/primary_v1.

Maintain the Google lab notebook after meaningful steps: https://docs.google.com/document/d/1HrCOOqiouHOwg4Y64fCAqpVFg6vtq3UUYucxQdXXlQw/edit?tab=t.0. Keep it aligned with NOTES.md and EXPERIMENT_LOG.md.
