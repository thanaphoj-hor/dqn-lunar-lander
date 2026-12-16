# dqn-lunar-lander · Requirements conflict review

**Status review · 16 December 2026** · [Requirements](requirement.md) · [Risk assessment](risk-assessment.md)

The decisions below record the resolved baseline behavior and the remaining optional work. Core environment, scoring, scheduling, and reporting paths are implemented and covered by tests. The historical evaluation recorded 1/20 target successes; that result does not establish a cause. Run artifacts are not available in this checkout for re-verification.

## Findings and proposed resolutions

| ID | Req No. | Finding | Proposed handling and acceptance check |
|---|---|---|---|
| C01 | ENV-02, ENV-03, LDG-03, VID-01 | **Implemented.** The stock terrain was replaced with a continuous flat surface and two distinct zones; geometry checks are covered by terrain tests. Visual-review artifacts are not in this checkout. | Keep the center outside both targets and reserve elevated center terrain for an optional experiment. Rerun geometry checks after terrain or Gymnasium changes. |
| C02 | LDG-01, LDG-02, REW-01 | **Implemented and regression-tested.** Crashes, exits, sleep, contact, and time-limit endings are distinguished. | Crash has priority; transient contact remains in progress; only a settled landing is scored. Continue to protect these cases with bounce/crash tests. |
| C03 | LDG-01, LDG-03, REW-01, EVL-02 | **Implemented and regression-tested.** Non-crash landings outside the assigned zone receive the wrong-zone adjustment, including unsafe stops. | Unsafe stops remain other failures in the heatmap with a separate wrong-zone flag. Combined penalties remain an unimplemented experiment (C03-C). |
| C04 | LDG-01, LDG-03, DEV-07 | **Implemented and boundary-tested.** Tilt conversion and inclusive float32 comparisons are applied. | Preserve inclusive thresholds without rounding or arbitrary tolerance. |
| C05 | ENV-04, EVL-01, DEV-08 | **Implemented.** Training target draws and fixed balanced evaluation schedules use separate seed streams. | Reuse saved schedules for comparisons and keep reset seeds disjoint from validation. |
| C06 | REP-02, EVL-02, DEV-09 | **Implemented and tested.** Exclusive outcomes and overlapping Boolean flags are reported separately. | Keep heatmap columns exclusive and compute rates from their own denominators. |
| C07 | EVL-01, EVL-02, VID-01, VID-02 | **Implemented and fixture-tested.** Evaluation successes are preferred and separate demos can fill the quota. Real clips are not present here for manual verification. | Keep demos out of official metrics and disclose any clip shortfall. |
| C08 | ENV-03, LDG-03, EXT-B, DEV-11 | **Implemented as opt-in Extra B.** The factory supports configured ground starts with an isolated takeoff state machine and Extra B wrappers. | Keep baseline airborne behavior unchanged; test prelaunch sleep, takeoff qualification, crash, timeout, and exit. Compare ground and airborne performance separately before claiming benefit. |
| C09 | REW-01, ENV-03, REW-01-C | **Baseline and alternative implemented; experiment pending.** Original shaping remains default; `target_relative` is configurable. | Compare target success, safe rate, and wrong-zone rate in a separate run. A higher return alone is not evidence of better targeting. |
| C10 | ENV-05, DEV-04, DEV-07, ENV-05-B, ENV-05-C | **Partially implemented.** The ten-input `relative_x` variant is supported; adding `target_y` is not. | Derive dimensions from the wrapped environment and validate ordered feature metadata. Performance comparisons remain future work. |
| C11 | DEV-02, DEV-08 | **Implemented and tested.** Seven schemas, safe YAML loading, snapshots, and checksums are part of the config flow; older six-file snapshots remain supported. | Keep invalid settings blocked before training. |
| C12 | TEM-02, EXT-B, DEV-11, PRS-01 | **Course comparison threshold remains unmet.** The documented baseline achieved 1/20, below the internal 14/20 and 6/10-per-side thresholds. | Extra B is implemented, but do not present a ground-vs-air performance comparison as course evidence unless the stated entry threshold and remaining-time requirements are met. |

## Proposed scoring tests for C02–C04 and C06

The adjustment is added once to the base reward. The table assumes a left assignment and the approved zone-first rule for C03. Mirror the cases for a right assignment.

| Event | CSV outcome | Success | Safe | Wrong zone | Crash | Adjustment |
|---|---|---|---|---|---|---:|
| Safe rest at x = −0.45 or −0.15 | Safe left | Yes | Yes | No | No | +200 |
| Safe rest at x = +0.30 | Safe right | No | Yes | Yes | No | −100 |
| Safe rest at x = 0 after flight | Safe outside both zones | No | Yes | Yes | No | −100 |
| Rest at x = +0.30 with 12° tilt | Other failure | No | No | Yes | No | −100 |
| Rest at x = −0.30 with 12° tilt | Other failure | No | No | No | No | 0 |
| Crash inside assigned zone | Other failure | No | No | No | Yes | 0 |
| Horizontal exit or time limit alone | Other failure | No | No | No | No | 0 |

A transient touchdown is still in progress. It produces no final CSV row or landing adjustment. A time-limit-only ending counts as an unsuccessful evaluation episode while still allowing DQN to bootstrap from the last observation.

## Evidence and decision order

For C01, C02, and C09, the installed Gymnasium 1.4.0 source in `gymnasium/envs/box2d/lunar_lander.py` defines terrain in lines 342–365, shaping in lines 637–647, and terminal rewards in lines 654–660. A sleeping body can receive a base reward of +100. For a safe wrong-zone landing this yields a final step reward of 0 after the −100 adjustment. The episode still fails.

Before a long training run, prioritize C01–C04 and C11. Verify C05–C07 before reporting evaluation results. C08 and C10 apply only if their optional modes are implemented.
