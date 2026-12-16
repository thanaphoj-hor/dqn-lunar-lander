# dqn-lunar-lander · Hyperparameter review

**Historical airborne baseline settings · 19/19 · 16 December 2026**

[Architecture](architecture.md) · [Algorithm](algorithm.md) · [Requirements](requirement.md) · [Risk register](risk-assessment.md)

This records the settings used for the completed historical 3,000-episode run and its official evaluation. New runs should use the current YAML configuration and save a snapshot; that snapshot is authoritative if defaults have changed. The historical results and limitations are summarized in the [code analysis](code_analysis.md). The configurable target-relative shaping and `relative_x` options are implemented but have not yet been compared in controlled training runs.

## Fixed decisions

| Setting | Value | Source |
|---|---|---|
| Agent | Standard DQN, 9 → 128 → 128 → 4, ReLU hidden layers | DEV-04, ARC-10 |
| Optimization | Adam, Smooth L1 loss with threshold 1, gradient norm clipping | ARC-10, R06 |
| Replay | Uniform minibatches without replacement from a CPU ring buffer | ARC-11 |
| Target network | Independent weights initialized from the online network, periodic hard updates | ARC-10 |
| Training targets | Independent 50/50 left and right draws | ENV-04 |
| Reward | Original shaping, +200 for success, −100 for a non-crash wrong-zone landing | REW-01, C03, C09 |
| Monitoring | Benchmark first 100 episodes, rolling window 100, recovery checkpoint every 50 | R02, REP-01 |
| Selection | Balanced validation, highest target success, then mean return, then earliest checkpoint | ARC-12 |
| Official evaluation | Frozen checkpoint, ε = 0, ten cases per side, separate from validation | EVL-01, R09 |

## Selected hyperparameters

The Selected column gives the approved choice and value. The other options are retained for comparison.

### Learning and replay

| ID | Parameter | A | B | C | Recommend | Selected |
|---|---|---:|---:|---:|:---:|:---:|
| HYP-01 | Adam learning rate | 0.0001 | 0.0005 | 0.001 | B | **B · 0.0005** |
| HYP-02 | Discount γ | 0.98 | 0.99 | 0.995 | B | **B · 0.99** |
| HYP-03 | Replay capacity in transitions | 50,000 | 100,000 | 250,000 | B | **B · 100,000** |
| HYP-04 | Batch size | 32 | 64 | 128 | B | **B · 64** |
| HYP-05 | Warm-up transitions before learning | 1,000 | 5,000 | 10,000 | B | **B · 5,000** |
| HYP-06 | Environment steps per optimizer update | 1 | 4 | 8 | B | **B · 4** |
| HYP-07 | Optimizer updates per target copy | 250 | 500 | 1,000 | B | **B · 500** |
| HYP-08 | Maximum global gradient L2 norm | 1 | 5 | 10 | C | **C · 10** |

### Exploration and validation

| ID | Parameter | A | B | C | Recommend | Selected |
|---|---|---|---|---|:---:|:---:|
| HYP-09 | Training ε schedule | Linear | Exponential | Cosine | A | **A · Linear** |
| HYP-10 | Initial ε → final ε | 1.00 → 0.01 | 1.00 → 0.05 | 1.00 → 0.10 | B | **B · 1.00 → 0.05** |
| HYP-11 | Decay length after warm-up, environment steps | 50,000 | 100,000 | 200,000 | B | **B · 100,000** |
| HYP-12 | Validation episodes per check, equally split | 10 | 20 | 40 | B | **B · 20** |
| HYP-13 | Training episodes between validations | 25 | 50 | 100 | B | **B · 50** |
| HYP-14 | Early stopping patience in validation checks | 5 | 10 | 15 | B | **B · 10** |

### Run limits and reproducibility

| ID | Parameter | A | B | C | Recommend | Selected |
|---|---|---|---|---|:---:|:---:|
| HYP-15 | Maximum training episodes | 1,000 | 2,000 | 3,000 | B | **C · 3,000** |
| HYP-16 | Maximum elapsed training time including validation | 1 hour | 3 hours | 6 hours | B | **Custom · 1.5 hours (90 minutes)** |
| HYP-17 | Seed management | Explicit seed lists | Master seed and named streams | Per-run generated seeds saved to disk | B | **B · Master seed 42 and named streams** |
| HYP-18 | Diagnostic warning profile | Sensitive | Moderate | Conservative | B | **B · Moderate** |
| HYP-19 | Maximum supplemental demo attempts in total | 10 | 25 | 50 | B | **B · 25** |

## How the settings interact

- **HYP-01–02.** The learning rate scales Adam updates. A high value can destabilize Q estimates. A low value can slow progress. The discount controls how strongly the delayed landing adjustment affects earlier actions. For a 200-point bonus 200 steps away, the discounted contribution is approximately 3.52, 26.80, or 73.39 points for A, B, or C respectively.
- **HYP-03–05.** Capacity determines how far back the buffer can sample. Larger batches cost more per update. Start uniformly random collection before learning. Wait for both warm-up and at least one full batch.
- **HYP-06–08.** Count training transitions separately from optimizer updates. With B for HYP-06 and HYP-07, one copy follows 2,000 training steps after warm-up if no updates are skipped. Validation never advances these counters. Monitor the norm before clipping and reject non-finite values.
- **HYP-09–11.** Let p be the fraction of decay steps completed, clamped to [0, 1]. Set ε to the final value plus the initial-to-final difference multiplied by the remaining fraction. Use 1 − p for linear, (exp(−5p) − exp(−5)) / (1 − exp(−5)) for exponential, or (1 + cos(πp)) / 2 for cosine. All reach the selected final value.
- **HYP-12–14.** With 20 validation episodes, one additional success moves the rate by five percentage points. The minimum improvement for patience is one additional success on the same cases. A return tie-break can select a better checkpoint without resetting patience. Start counting patience after exploration decay. Keep official trials out of this decision.
- **HYP-15–16.** Stop at 3,000 training episodes, 90 minutes of elapsed time including validation, or early stopping when enabled, whichever comes first. Early stopping is disabled in the current training config for the extended run. Save the latest state. Count elapsed time across resumes. Recheck time feasibility after the first 100 episodes. Reserve time for evaluation, recording, and rehearsal. A short run may finish before exploration decay ends.
- **HYP-17.** Use master seed 42 with stable named streams for model initialization, training resets, target draws, exploration, replay, validation, evaluation, and demos. Store the seed map and actual schedules. Verify that validation and official reset seeds do not overlap.
- **HYP-18.** Warning profiles use complete, non-overlapping 100-episode windows. The selected moderate profile flags a safe-minus-target gap of at least 30 percentage points or an absolute side gap of at least 25 points for three consecutive windows. Require at least 20 assignments per side for the side comparison. Flag stalled target success if no new high occurs over the same number of windows after decay. Warnings trigger diagnostics only.
- **HYP-19.** Count all extra attempts, including failed or invalid recordings. Stop when the quota is met or the cap is reached. Never include supplemental attempts in the official results.

## Recording decisions

The completed run ID is `20261216T123423Z-1ca14825`. Its saved snapshot—not today's YAML defaults—is the reference for that historical run. The artifact directory is not present in this checkout. Keep future adjustments in separate runs, link validation and official results by run ID, and do not overwrite existing evidence. See the [code analysis](code_analysis.md) before interpreting the baseline's low target-success rate.
