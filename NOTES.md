# Decision log (one dated line per decision; never edit old lines)

- 12 Dec: started the rebuild. Protocol fixed in the plan before any CIFAR-10 run: 45k/5k/10k split, 20 clients, 10 per round, 1 local epoch, GroupNorm CNN, Dirichlet alpha in {0.1, 0.5, 1.0}.
- (date): tests/ pass (FedProx mu=0 equals FedAvg; mu>0 reduces client drift; same seed gives the same curve).
- (date): time per round on <device> = <seconds>; chosen profile = <A full | B reduced>.
- (date): tuning finished; chosen configurations in best_configs.json (extension and tau runs: <list>).
- (date): targets chosen from the tuned-FedAvg VALIDATION curve: <t1, t2, t3>. Written before any test curve was read.
- (date): final runs finished: <list of alpha/seed/method; anything cut and why>.

- 12 Dec 2026: repository setup uses implementation_part2 as its root; implementation_part1 remains outside the repository as a local pilot reference. GitHub repository will initially be private. Synthetic review tests passed (11); CIFAR-10 experiments and protocol corrections remain pending. Undated entries above are templates, not completed milestones.
- 12 Dec 2026: created private GitHub repository https://github.com/TirthVora-257/flaas and pushed initial commit 608bedc on main. Repository setup is complete; no CIFAR-10 experiment was run during setup.
- 12 Dec 2026, 17:18 IST: step 2 complete. Created clean .venv with Python 3.14.7; pip check passed and all 11 synthetic tests passed in 16.32 seconds. Froze package versions in requirements-lock.txt. Apple M4 / 16 GiB / macOS 27.2.1; native MPS available, CUDA unavailable. Protocol corrections remain pending before CIFAR-10 runs.
- 12 Dec 2026: step 3 adopts protocol 1.0. Primary winners are selected only from nine base configurations per method; edge/tau follow-ups are separate sensitivity experiments. Pilots/tuning do not evaluate test data. Final evaluation requires committed, hash-bound targets and winner evidence. Compute profile remains pending the step 4 pilot.
- 12 Dec 2026: froze target derivation (trailing-five validation means at 30/60/90% of tuning horizon, floor to 0.05; stop if invalid) and explicit H1-H4/failure/censoring rules in docs/PROTOCOL.md before any CIFAR-10 run. Existing outputs may not be overwritten; interrupted attempts require explicit archival/restart.

- 12 Dec 2026: step 3 verified on source commit e879335: 38 tests passed (JUnit 16.562 s), 36-job tuning dry run, 16 successful synthetic benchmark attempts including warmups. Evidence/screenshots are in results/step3 and the Google lab notebook is updated. Synthetic timings do not choose a CIFAR-10 compute profile; step 4 remains next.

- 13 Dec 2026 IST: step 4 complete. Chose profile B on Apple M4 MPS with evaluation batch 500. Tune 36 jobs at alpha 0.5, seed 100, 50 rounds each. Final scope: four methods, alpha 0.1 and 0.5, seeds 0–2, 100 rounds, 24 jobs. Profile B is estimated at 20.26 h primary, 22.83 h with follow-ups, and 26.26 h with a 15% buffer (or 27.89 h using the slower FedAvg repeat). Alpha 1.0 is omitted, so H1 is partially evaluated. Pilot evidence: results/step4.

- 13 Dec 2026, 09:23 IST: step 5 completed all 36 primary-grid jobs and selected winners by mean validation accuracy over rounds 46–50. Evidence is in `tuning/base_v1/` and `best_configs_primary.json`.
- 13 Dec 2026, 09:32 IST: step 6 froze targets at 35%, 40% and 45% before final evaluation. The primary FedAvg winner (client LR 0.03, server LR 1.0) had trailing-five-round validation means of 35.872%, 43.948% and 48.600% at rounds 15, 30 and 45. The protocol floors each to a five-percentage-point increment. `targets.json` binds the targets to `best_configs_primary.json`.
- 14 Dec 2026: step 7 final sweep completed: all 24 planned jobs (four methods, alpha 0.1/0.5, seeds 0–2) have `complete` status and 100 rounds; no failed or missing jobs. The recorded run-time totals sum to 11.46 job-hours (aggregate process time, not elapsed calendar time). Final mean last-five-round test accuracy at alpha 0.5 was 68.7% ± 1.3 for FedYogi, 68.4% ± 2.2 for FedAdam, 63.6% ± 0.7 for FedAvg, and 63.6% ± 0.7 for FedProx. At alpha 0.1 results had greater seed spread for adaptive methods. Generated tables/figures are in `results/step7/`; no inferential significance claim is made from three seeds.
