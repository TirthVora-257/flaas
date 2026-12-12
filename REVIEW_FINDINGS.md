# FLaaS review findings

Reviewed: 12 December 2026 (IST). This is a source review and synthetic-test result, not a CIFAR-10 experiment result.

## Step 3 resolution update

The review below is the historical pre-fix assessment. Step 3 implemented validation-only pilots/tuning; primary-nine-only winner selection; separate sensitivity roots; strict manifest/configuration/source/runtime/device checks; protected output directories with explicit archival/restart; committed winner/target gates; finite-metric divergence; validation-only analysis; and full-horizon completed-seed figures. Target selection now follows the actual horizon and saves hash-bound targets. Source/runtime hashes and package versions are recorded per run.

Methodology and revised H1-H4 rules are in `docs/PROTOCOL.md`. Setup and Methods are drafted in `docs/PAPER_DRAFT.md`. See `results/step3/README.md` for durable verification, measured synthetic CPU timings and screenshots. Real CIFAR-10 runtime, accelerator training behavior, memory tuning and the selected compute profile remain for step 4. Synthetic evidence is not a research result.

## Sources and current workspace

- Read all 24 pages of `../FLaaS Final Implementation and Paper Plan.pdf`; visually checked the experiment and workflow diagrams on pages 5 and 8.
- Read `NOTES.md`, `README.md`, `requirements.txt`, `.gitignore`, `Makefile`, `fl_core.py`, `run.py`, `sweep.py`, `analyze.py`, and `tests/test_core.py`.
- Inspected the older implementation's requirements and selected pilot code for context; did not comprehensively audit the older pilot or its DOCX report.
- During the review, the folders changed from `implementation` to `implementation_part1`, and from `flaas codes latest` to `implementation_part2`. Instructions in these new documents use the current names. The PDF's `flaas/` directory means the current `implementation_part2/`.
- No Git repository, CIFAR-10 run folders, tuning results, `best_configs.json`, or `targets.json` were present in the new implementation at review time.

## Overall assessment

Continue from `implementation_part2`. It implements a controlled, single-process PyTorch simulation comparing FedAvg, FedProx, FedAdam and FedYogi. Flower is only relevant to the older pilot. This is currently a research simulator, not a deployed federated-learning service or a completed empirical study.

The plan and code agree on CIFAR-10's 45,000/5,000/10,000 train/validation/test split, 20 clients, 10 participants per round, one local epoch, batch size 32, a GroupNorm CNN, sample-count-weighted aggregation, and alpha values 0.1, 0.5 and 1.0. The model has **141,034 parameters**, verified by instantiation. Final seeds are 0, 1 and 2; tuning uses seed 100 at alpha 0.5.

The project is ready for protocol corrections and a measured pilot. It is not yet ready for an unattended paper-producing sweep.

## Verification performed

The existing synthetic tests passed: **11 passed, 1 warning, 11.29 seconds**.

The base-grid tuning dry run also succeeded and listed exactly **36 requested jobs**, with zero previously finished. Python source syntax and the new Markdown code-fence structure were checked. The dry run did not download data or train models.

Command executed from `implementation_part2`:

```bash
PYTHONPATH=/tmp/flaas-review-deps OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  ../implementation_part1/venv/bin/python -m pytest -q tests -p no:cacheprovider
```

The old environment supplied Python 3.14.7, torch 2.11.0, torchvision 0.26.0 and NumPy 2.4.4. Pytest 9.2.0 was installed separately in a temporary review-tools folder, together with PDF-reading tools; the project requirements and old environment were not modified. The warning came from the old environment's AnyIO pytest plugin using a deprecated pytest API.

The tests cover partition properties, model normalization, adaptive server updates, FedAvg averaging, FedProx with mu=0, proximal drift on synthetic data, repeatability, output files, and non-finite divergence. They do not establish CIFAR-10 accuracy, GPU reproducibility, checkpoint recovery, complete sweep selection, or correctness of all statistical summaries.

MPS was unavailable to the sandboxed review process. This does not establish whether it is available in your normal Terminal. No dataset download, CIFAR training, long sweep, Git initialization, commit, push, or GitHub repository creation was performed.

## Findings to resolve before expensive runs

| Priority | Finding and evidence | Action |
| --- | --- | --- |
| High | Test results are exposed before targets are frozen. `fl_core.run_experiment` evaluates and prints `test_acc` during every run, including tuning and the timing pilot. This conflicts with the PDF's validation-only selection and “test set is never touched” wording on page 7. | Add a validation-only mode for pilots/tuning that does not load/evaluate/log test results. Enable test evaluation only for frozen final configurations. Update analysis to accept validation-only tuning logs. Redirecting stdout alone does not fix evaluation or CSV exposure. |
| High | Equal budgets hold for the initial 9 configurations per method, but not for the final winners after `extend`, `tau`, and a second `pick-best`. Follow-ups give methods different total search budgets. | Recommended: primary winners come only from the initial 9-run grids; extensions and tau checks are a separately reported sensitivity study. Alternatively define a truly matched total budget before running. Record this departure from the PDF explicitly. |
| High | `run_name` includes method, alpha, seed and an optional tag, but not rounds, width, epochs or all other settings. `sweep.is_done` skips any folder with `status.json`, without checking the requested configuration. | Add configuration validation or immutable experiment identifiers. Until fixed, use separate roots for each protocol/profile and never reuse a root after changing settings. `run.py` itself overwrites files when the same name is used. |
| High | `cmd_pick_best` can choose an unfinished/diverged configuration if all scores are -1, and can write an incomplete method set. | Require all expected base-grid attempts to have a terminal status; require at least one finite, completed eligible score for every requested method; stop with an explicit error otherwise. |
| Medium | README says interrupted jobs resume. Actually there are no checkpoints: completed/diverged runs are skipped, but an unfinished run restarts at round one and rewrites its logs. | Correct the wording to “resume the sweep; restart the interrupted run.” Archive partial attempts if needed. True checkpointing is optional, but must include global weights, optimizer state, round and configuration if added. |
| Medium | The PDF suggests chance-level accuracy will have `status=diverged`. Code only flags non-finite global weights, so a finite model stuck near 10% can be `complete`. | Separate execution status from learning quality. Investigate chance-level validation curves; do not automatically relabel them as numerical divergence. Add finite-loss checks and document the chosen failure definitions. |
| Medium | `fig_curves` truncates every seed curve to the shortest curve, including early-diverged runs. Incomplete runs are silently omitted by `load_runs`. | Validate the expected run manifest before reporting. Define how failed curves are displayed without concealing later rounds of successful runs; state completed/failed/missing counts. |
| Medium | `suggest-targets` assumes a 50-round budget in its printed guidance and does not write `targets.json`. | Make target selection respect the selected profile, then manually record and freeze three values. The example 0.40/0.50/0.60 is not a result or a required choice. |
| Medium | `wall_s` begins inside each training round, after dataset download/preprocessing. README's claim that its first round includes download is incorrect. | Measure setup/download separately. Benchmark several methods, especially FedProx, rather than estimating all work from a single FedAvg round. |
| Medium | Entire normalized data tensors live on the selected device; evaluation batches default to 2,500 images. | Check memory in the pilot. The image tensors alone occupy about 0.74 GB decimal, before temporary copies, model activations and optimizer storage. Reduce evaluation batching if needed and document changes consistently. |
| Medium | `config.json` logs a commit but not whether the tree was dirty, and records only some package versions. | Commit the protocol/code before runs; save a tested environment lock and hardware details. Add dirty-state/configuration fingerprints for reliable provenance. |

## Notes, README and requirements

`NOTES.md` contains one dated protocol decision followed by placeholders. Those placeholders are not evidence that tests, tuning or experiments were completed. Preserve its append-only decision history and add real dated entries after each event. Use `EXPERIMENT_LOG.md` for detailed execution evidence.

The README is a useful command map, but needs the corrections above, current paths, an accurate “CIFAR-10 experiments not started” status, and a clear distinction between the primary comparison and follow-up sensitivity runs. Its original sequence would select follow-up winners; do not follow that sequence unchanged if claiming equal total tuning budgets.

The new requirements are appropriate to the plain-PyTorch implementation: torch, torchvision, NumPy, Matplotlib and pytest. Do not add Flower merely because the old pilot used it. The comment claiming everything is already installed was not true for the inspected environment: pytest was missing. NumPy, Matplotlib and pytest use lower bounds, so a fresh installation is not an exact reproduction. After a clean environment passes the checks, save `requirements-lock.txt` and record Python, OS and device separately. Use an appropriate PyTorch wheel for the execution platform.

The official [PyTorch version instructions](https://pytorch.org/get-started/previous-versions/) list torch 2.11.0 with torchvision 0.26.0; the [TorchVision compatibility table](https://github.com/pytorch/vision/blob/main/README.md) lists Python 3.10 through 3.14 for that pair. Checked during this review; the local installed pair also imported successfully.

## Paper-plan corrections and decisions

1. Retain the research question and honest empirical-comparison framing. Whether the study is publishable depends on the evidence and venue review; a null result is valid evidence, not guaranteed acceptance.
2. Separate the equal nine-configuration comparison from unequal follow-up searches. Table 3 currently pools all tuning runs, so use the base-grid root for the primary tuning-spread table.
3. H1 requires alpha 1.0 for the stated cross-skew comparison. Profiles B-D omit it; report that hypothesis as only partially evaluated rather than silently changing its criterion.
4. H2 needs a predeclared comparable metric: the current wording mixes tuning-validation spread with a possibly final-test gap. Compare like metrics under one evaluation protocol, or describe the two quantities separately without using the inequality as a formal decision rule.
5. For H3, define precisely whether “seed spread” means min-max final accuracies or another interval. Three seeds provide descriptive variation, not strong statistical evidence of equivalence.
6. For H4, hold client/server learning rates fixed for the tau sweep and hold client learning rate fixed for the FedAvg server-rate comparison. The existing generated tables do not automatically evaluate this hypothesis. Distinguish untested grid cells from divergence in sensitivity plots.
7. `bytes_up` is an analytical FP32 parameter-upload count, not measured network traffic or total communication including downloads and protocol overhead. For the default model and 10 clients it is 5,641,360 bytes per round.
8. FedProx changes the local objective; avoid describing all four methods as only server-side optimizers. Fixed seeding and passing CPU tests are not a guarantee of bitwise determinism on every accelerator.
9. The plan's 12-15 December workflow can be used as an internal target, with runtime deciding feasibility. External application deadlines, workshop dates, venue policies and the literature bibliography were not independently re-audited here. Verify them at their owning sources before acting on them.
10. Start Setup and Methods while experiments run; write results only from audited logs. Keep pilot claims separate from new CIFAR-10 findings. Describe AI assistance accurately; commit history records development but is not proof of sole authorship.

## Next action

Follow `START_AND_RUN.md`. First establish the repository and environment, then fix the high-priority protocol issues and rerun checks before any CIFAR-10 pilot or expensive sweep. These are recommendations from the review; this task did not alter the simulator.
