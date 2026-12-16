# dqn-lunar-lander · Risk assessment

**Review date** 16 December 2026 · **Presentation scheduled** 18 December 2026
[Requirements](requirement.md) · [Conflicts and decisions](conflict.md)

The core airborne implementation and a historical 20-case evaluation are complete. The recorded evaluation reached only 1/20 target successes, and its experiment artifacts are not available in this checkout. Risks below therefore focus on reproducibility, interpretation, real video evidence, and optional work; the scores remain planning judgments, not probabilities.

## Rating method

Likelihood (L) and impact (I) each range from 1 to 3. Likelihood increases from unlikely to plausible to likely. Impact increases from minor rework to a repeated experiment to invalid or missing core evidence. Score = L × I. High = 6–9, medium = 3–4, low = 1–2. These scores are subjective prioritization, not calibrated failure probabilities. Reassess residual risk when new evidence is available.

## Risk register

| ID | Req No. | Failure and consequence | L × I | Early warning | Mitigation and verification |
|---|---|---|---|---|---|
| R01 | ENV-02, ENV-03, LDG-03 | A visible target sits on sloped ground, making safe landings unreliable. | 3 × 3 = 9 | Collision edges vary in height across a zone. | Flat geometry, zone markers, and seeded integration checks are implemented. Keep the [terrain tests](../ai-workflow/testing-workflow.md#r01-terrain-validation) in place after geometry or Gymnasium changes. Visual-review files are not in this checkout. |
| R02 | TEM-01, PRS-01, TEM-02, EXT-B | Training or optional work consumes the time needed for evaluation and videos. | 3 × 3 = 9 | Projected run time leaves no time for the 20 trials, clip export, or rehearsal. | Training limits, checkpoints, and resume support are implemented. The historical evaluation is complete; presentation rehearsal and optional work remain. Use [time limits and recovery](../ai-workflow/development-workflow.md#r02-training-time-and-recovery). Defer optional work if time or performance falls short. |
| R03 | REW-01, REP-01, REP-02 | The agent learns to land near the center and ignores the assigned side. | 3 × 3 = 9 | Reward and safe landing rate rise while target success stays low. | **Observed:** the documented evaluation recorded 17 safe landings but only 1 assigned-zone success; 16 were outside the target zone. The target is present in the observation and the one-time landing adjustment is implemented. See [code analysis](code_analysis.md); this identifies the failure pattern, not its cause. Compare reward changes in separate runs. |
| R04 | LDG-01, LDG-02, LDG-03, REW-01 | Contact, a timeout, or an exit is mislabeled as a landing or crash. This corrupts training and evaluation. | 2 × 3 = 6 | Bonuses repeat or appear before rest. Crash count equals all terminations. | Shared landing classification and once-only adjustment are implemented and covered by regression tests. Retain the [landing tests](../ai-workflow/testing-workflow.md#r04-landing-regression-tests). |
| R05 | ENV-04, ENV-05, DEV-07, EVL-01 | A wrapper resamples the assigned side or logs a different target. | 2 × 3 = 6 | Observation index 8 changes mid-episode or disagrees with the evaluation schedule. | Immutable episode context and scheduled cases are implemented. Keep target synchronization and reproducibility checks in the [test workflow](../ai-workflow/testing-workflow.md#r05-target-synchronization). |
| R06 | DRL-01, DEV-04, DEV-06 | A DQN update error silently prevents learning. | 2 × 3 = 6 | Loss is non-finite, weights never change, or restored Q-values differ. | DQN updates, finite-value checks, clipping, and checkpoint tests are implemented. Policy quality still needs controlled experiments; see [future work](future-work.md). |
| R07 | VID-01, VID-02, EVL-02 | Too few successful clips on one side leave the presentation incomplete. | 2 × 3 = 6 | Fewer than five successes overall or fewer than two on either side. | Clip selection and capped demo attempts are implemented and fixture-tested. Real clips are absent from this checkout; verify the [recording quota](../ai-workflow/evaluation-workflow.md#r07-recording-quota) before presenting. |
| R08 | DEV-01, DEV-02, DEV-08 | Configurations cannot be loaded or reproduced in a clean environment. | 2 × 3 = 6 | YAML loading fails or evaluation uses changed defaults. | Config validation, snapshots, manifests, and checksums are implemented. Reproduce historical evidence from its saved run directory when available; the artifact is not bundled here. |
| R09 | EVL-01, EVL-02, DEV-09 | A small sample or repeated selection on the test set overstates model quality. | 2 × 2 = 4 | The best checkpoint is selected using the reported 20 episodes. | Checkpoint selection uses separate validation seeds, and the frozen evaluator uses 20 balanced cases. The small sample remains a limitation; multiple training seeds and a larger held-out set are future work. |
| R10 | REP-01, REP-02, DEV-03, DEV-09 | Overlapping rates are added or a missing side is reported as zero. | 2 × 2 = 4 | Heatmap rows differ from 10 or a zero denominator gives 0%. | Independent metric checks and report blocking are implemented. Preserve synthetic [metric tests](../ai-workflow/testing-workflow.md#r10-metric-tests) when changing reporting. |
| R11 | VID-01, DEV-05, DEV-06 | Video resizing hides zone boundaries or exported files fail during playback. | 2 × 2 = 4 | Cropped flags, stretched lander, illegible text, or wrong final status. | Fixture encoding and decoding are tested. Manually inspect real clips and overlays before presentation; see [export checks](../ai-workflow/testing-workflow.md#r11-export-checks). |
| R12 | DRL-02, PRS-01, DEV-10 | Slides or README describe planned behavior as observed performance. | 2 × 2 = 4 | Figures have no run ID or hyperparameters differ from the checkpoint. | Documentation is being reconciled with source and historical results. Trace every reported number to a run artifact, keep future work separate, and rehearse the [presentation](../ai-workflow/evaluation-workflow.md#r12-report-generation). |
| R13 | EXT-B, DEV-11 | Ground contact at launch triggers a failure or sliding is mistaken for takeoff. | 2 × 2 = 4 | An episode ends at reset or succeeds without leaving the ground. | Ground start is not implemented and the factory rejects it. Only pursue the [takeoff state machine](../ai-workflow/development-workflow.md#r13-ground-takeoff) if Phase 2 entry criteria are met. |

## Suggested delivery sequence

1. **16 December** — Verify terrain, event classification, configuration loading, and a short end-to-end training run. Record throughput and the checkpoint location.
2. **17 December** — Prioritize baseline training, freeze the checkpoint, run the 20 scheduled evaluations, reconcile the CSV and heatmap, and check clip availability.
3. **18 December, before presentation** — Rehearse with local copies of the plots and videos. If a deliverable is incomplete, state the missing evidence and report the actual results without changing the evaluation denominator.

## Evidence behind the ratings

The local Gymnasium 1.4.0 implementation was inspected in `gymnasium/envs/box2d/lunar_lander.py`. Terrain creation, distance shaping, and termination logic motivate R01, R03, and R04. The 3,000-episode run completed and its 20-case official report reconciled successfully. See [code analysis](code_analysis.md) for measured outcomes and the limits of drawing causal conclusions from one run and a small evaluation set.
