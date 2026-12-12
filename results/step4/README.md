# Step 4 CIFAR-10 pilot

The four original runs finished on 12 December 2026 IST. The memory repeat and evaluation proxy ran on 13 December IST. All pilots used an Apple M4 with MPS, 20 clients with ten sampled per round, alpha 0.5, seed 0, and a 500-image evaluation batch. The runs share the same partition and contain validation metrics only. Training used the default client rate 0.03, FedProx mu 0.01, adaptive server rates 0.03, and server rate 1 for FedAvg and FedProx.

| Method | Rounds 1 / 2 / 3 (s) | Steady s/round | Round 3 validation accuracy | Peak footprint GiB |
| --- | --- | --- | --- | --- |
| FedAvg | 26.12 / 15.04 / 15.60 | 15.32 | 22.84% | 4.14 |
| FedProx | 16.36 / 16.12 / 16.71 | 16.41 | 22.86% | 4.01 |
| FedAdam | 14.52 / 14.94 / 15.39 | 15.17 | 23.40% | 4.08 |
| FedYogi | 14.65 / 15.01 / 15.48 | 15.25 | 23.42% | 4.26 |

Steady time averages rounds 2–3. Round 1 includes device warm-up. Memory is the macOS `time -l` peak footprint for the process, including dataset preparation. FedAvg memory comes from a fresh repeat. The mirror retry reached a completed output folder, and the output guard preserved all run CSVs. Its shell redirect replaced the first FedAvg console log, so the rejected retry and the repeat have their own logs. The original runs used the configured Toronto archive. The mirror archive matched the expected MD5 and the mirror retry did no training.

The initial archive download and preparation took 1,311.08 s. For final-round forecasting, two passes over the 5,000 validation examples took a warm median of 3.200 s, a proxy for the extra 10,000-image evaluation. Actual final-round memory and wall times can differ. Estimates extrapolate from one partition and two steady measured rounds per method. They allow the full optional follow-up count and a 15% planning buffer for runtime variation. They exclude retries and report writing as separate work.

| Profile | Primary hours | With all follow-ups | With 15% buffer |
| --- | --- | --- | --- |
| A | 26.51 | 29.08 | 33.44 |
| B | 20.26 | 22.83 | 26.26 |
| C | 12.16 | 13.70 | 15.75 |
| D | 9.66 | 11.20 | 12.88 |

Substituting the slower FedAvg repeat (19.76 steady s/round) raises profile B’s buffered estimate to 27.89 h.

**Selected profile B** under the plan’s approximately 30-hour compute allowance. See NOTES.md for the frozen profile and exact scope. These three-round validation curves are pilot diagnostics. Research tuning and final evaluation have yet to start.

[Raw timings](benchmarks.csv) · [Machine-readable summary](summary.json) · [Pilot screenshot](verification.png) · [Profile screenshot](benchmarks.png). The screenshots capture the measured report in `report.html`. Raw commands and provenance are in each run's `config.json`. The `raw/` folder contains setup, console, memory and proxy outputs.
