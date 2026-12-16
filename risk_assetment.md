# dqn-lunar-lander · Risk assessment

**Review date** 16 December 2026 · **Presentation** 18 December 2026
[Requirements](requirement.md) · [Conflicts and decisions](conflict.md)

The first priority is to prove that both targets are physically reachable and scored correctly. A training run on incorrect terrain or labels could consume the remaining time and produce misleading results.

## Rating method

These are pre-training judgments, not measured failure probabilities. Likelihood (L) and impact (I) each range from 1 to 3. Likelihood increases from unlikely to plausible to likely. Impact increases from minor rework to a repeated experiment to invalid or missing core evidence. Score = L × I. High = 6–9, medium = 3–4, low = 1–2. The solo developer owns all actions. Checks below are proposed and have not yet passed.

## Risk register

| ID | Req No. | Failure and consequence | L × I | Early warning | Mitigation and verification |
|---|---|---|---|---|---|
| R01 | ENV-02, ENV-03, LDG-03 | A visible target sits on sloped ground, making safe landings unreliable. | 3 × 3 = 9 | Collision edges vary in height across a zone. | Inspect physical edges after multiple seeded resets. Verify one continuous flat surface across both zones and the center with leg clearance and align the rendered markers. See C01. |
| R02 | TEM-01, PRS-01, TEM-02, EXT-B | Training or optional work consumes the time needed for evaluation and videos. | 3 × 3 = 9 | Projected run time leaves no time for the 20 trials, clip export, or rehearsal. | Time a short run, estimate remaining episodes from measured throughput, and save checkpoints. Apply C12 before starting EXT-B. Defer optional work if baseline evidence, time, or performance falls short. Keep EXT-A in future work. |
| R03 | REW-01, REP-01, REP-02 | The agent learns to land near the center and ignores the assigned side. | 3 × 3 = 9 | Reward and safe landing rate rise while target success stays low. | Compare all six rolling rates and inspect target-specific trajectories. Verify target input and bonus delivery. Keep REW-01-C as a separately labeled future experiment. |
| R04 | LDG-01, LDG-02, LDG-03, REW-01 | Contact, a timeout, or an exit is mislabeled as a landing or crash. This corrupts training and evaluation. | 2 × 3 = 6 | Bonuses repeat or appear before rest. Crash count equals all terminations. | Check crashes first and require physics sleep before scoring a landing. Use one outcome function for reward, CSV, and video. Run the edge cases in C02–C04 before training. |
| R05 | ENV-04, ENV-05, DEV-07, EVL-01 | A wrapper resamples the assigned side or logs a different target. | 2 × 3 = 6 | Observation index 8 changes mid-episode or disagrees with the evaluation schedule. | Assert shape, dtype, and target on reset and every step. Replay all 20 target/seed pairs twice. |
| R06 | DRL-01, DEV-04, DEV-06 | A DQN update error silently prevents learning. | 2 × 3 = 6 | Loss is non-finite, weights never change, or restored Q-values differ. | Test terminal and truncated targets separately. Verify gradients, frozen target weights between copies, and checkpoint round trips. |
| R07 | VID-01, VID-02, EVL-02 | Too few successful clips on one side leave the presentation incomplete. | 2 × 3 = 6 | Fewer than five successes overall or fewer than two on either side. | Retain successful episodes and their IDs. If needed, record additional labeled demonstrations separately from the fixed evaluation. See C07. |
| R08 | DEV-01, DEV-02, DEV-08 | Configurations cannot be loaded or reproduced in a clean environment. | 2 × 3 = 6 | YAML loading fails or evaluation uses changed defaults. | Load and validate all six saved files in a clean environment. Compare restored reward and zone settings with training. |
| R09 | EVL-01, EVL-02, DEV-09 | A small sample or repeated selection on the test set overstates model quality. | 2 × 2 = 4 | The best checkpoint is selected using the reported 20 episodes. | Choose the checkpoint before final evaluation. Show counts and denominators. One episode changes the total rate by 5 percentage points and a side rate by 10. |
| R10 | REP-01, REP-02, DEV-03, DEV-09 | Overlapping rates are added or a missing side is reported as zero. | 2 × 2 = 4 | Heatmap rows differ from 10 or a zero denominator gives 0%. | Recompute metrics from synthetic logs with known counts, including a 100-episode window with one side absent. See C05 and C06. |
| R11 | VID-01, DEV-05, DEV-06 | Video resizing hides zone boundaries or exported files fail during playback. | 2 × 2 = 4 | Cropped flags, stretched lander, illegible text, or wrong final status. | Export a sample early. Check 1280 × 720, native frame rate, aspect ratio, and final frame. Open both plot formats and play all five clips offline. |
| R12 | DRL-02, PRS-01, DEV-10 | Slides or README describe planned behavior as observed performance. | 2 × 2 = 4 | Figures have no run ID or hyperparameters differ from the checkpoint. | Trace each claim to the saved configuration, CSV, and plots. Label future work explicitly and rehearse the DQN explanation. |
| R13 | EXT-B, DEV-11 | Ground contact at launch triggers a failure or sliding is mistaken for takeoff. | 2 × 2 = 4 | An episode ends at reset or succeeds without leaving the ground. | If Phase 2 starts, test sliding, pre-launch sleep, four qualifying steps followed by contact, and five consecutive qualifying steps at the 0.10 height threshold. Keep the airborne results intact. See C08. |

## Suggested delivery sequence

1. **16 December** — Verify terrain, event classification, configuration loading, and a short end-to-end training run. Record throughput and the checkpoint location.
2. **17 December** — Prioritize baseline training, freeze the checkpoint, run the 20 scheduled evaluations, reconcile the CSV and heatmap, and check clip availability.
3. **18 December, before presentation** — Rehearse with local copies of the plots and videos. If a deliverable is incomplete, state the missing evidence and report the actual results without changing the evaluation denominator.

## Evidence behind the ratings

The local Gymnasium 1.4.0 implementation was inspected in `gymnasium/envs/box2d/lunar_lander.py` during this review. Terrain creation, distance shaping, and termination logic motivate R01, R03, and R04. PyYAML and Pydantic passed a sample configuration check. Validation of the six project files remains pending. The existing smoke test exercises only the unmodified environment. No trained-policy performance is assumed.
