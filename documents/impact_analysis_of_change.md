# Change impact analysis | CA-01, option C

**17 December 2026 · Baseline revision `c2ab3f1` · Implemented locally**

**Selected design.** Apply phase-based rewards, cap ascent credit and introduce a hard altitude ceiling for Extra B ground starts. This is option C of the [code review](code_analysis.md). The separate observation experiment C (`relative_x`) retains its existing meaning.

**Recommendation.** Implement the bounded reward and ceiling in a versioned ground-start mode. Verify CA-02 and CA-03 before a full precision run. Keep the airborne task, the existing saved runs and the 20-case evaluation schedule intact. Section 2 records the selected thresholds and reward amounts.

## 1. Evidence and expected impact

The completed local run `a-ddqn-precision-extra-b-04` had 0 safe landings in 1,500 training episodes and a best validation score of 0/20. Its last 100 episodes averaged +13,930.49 return. These are training and validation observations. They do not measure official performance.

| Evidence from recorded actions | Mechanism | Impact of C |
|---|---|---|
| EP 1500 reached observation y = 184.25, earned +36,853.19 for ascent and timed out with +15,986.33 total. | [Height progress](../src/dqn_lunar_lander/env/extra_b/takeoff.py#L44) continues paying for new peaks beyond the milestone. | Cap credit on the crossing step. Further ascent cannot increase the ascent component. The ceiling ends runaway flights. |
| EP 1499 reached observation y = 173.39 with zero altitude charges. Its right leg reported contact despite zero touching Box2D contacts. | The high-altitude check requires confirmed takeoff, which a stale contact can prevent. | Apply the altitude guard from reset, independently of the airborne flag. CA-02 now reconciles leg flags against touching Box2D terrain contacts. |
| All four target successes in Extra B DDQN run 01 used the step-1 launch contact for precision. | [LandingWrapper](../src/dqn_lunar_lander/env/wrappers.py#L32) records the first contact of the episode. | CA-03 now arms touchdown tracking after confirmed takeoff in phase mode. |

A lower return is expected when the exploit disappears. A higher landing rate remains a hypothesis. Shorter failures can reduce replay diversity and the number of optimizer updates per episode.

## 2. Scope and selected policy

[EXT-B](requirement.md) requires ground launch, confirmed takeoff and a safe landing inside the assigned zone. The existing center-height milestone is a reward opportunity. It must not become a prerequisite for a successful landing. The hard ceiling adds a project-specific failure condition and must be disclosed in any comparison with the historical task.

| Decision | First implementation | Reason |
|---|---|---|
| Activation | New Extra B reward version, `phase_c_v1`. Missing version resolves to legacy behavior. | Prevent older snapshots from silently acquiring different physics outcomes or scores. |
| IMP-02 · Approved · Option B — Launch confirmation | Keep both legs clear and observation y gain ≥ 0.10 for 5 consecutive steps. | Preserve the approved takeoff contract and existing progress feature. |
| IMP-03 · Approved · Option B — Ascent budget | Cap cumulative ascent credit at +50 per episode. | An explicit budget makes the maximum positive Extra B contribution +85 (+50 ascent, +10 takeoff, +25 center). Base reward and landing adjustments are separate. |
| IMP-04 · Approved · Option B — Takeoff bonus | Award +10 once per episode on confirmed takeoff (IMP-02), separate from the ascent cap. | A bounce or subsequent launch cannot earn another bonus. |
| IMP-05 · Approved · Option B — Center height bonus | Reduce the one-time center height bonus from +50 to +25. | Keep the milestone optional and reduce the incentive to climb. |
| IMP-06 · Option B — Center height | Lower the milestone from 0.75 to 0.60 of ground-to-map-top height. Use 0.60 for both progress and the center bonus. | This leaves 0.20 before the soft limit. The same +50 budget accrues over a shorter climb. |
| IMP-07 · Soft limit | Charge −1 per step strictly above 0.80 and below 1.00, independent of leg flags. | Discourage sustained high flight even with stale contacts. |
| IMP-08 · Hard ceiling | At or above 1.00, terminate with a fixed net reward of −100 for that step. | Bound flight at the map top. Track overshoot frequency in the pilot. |
| Landing | Preserve +200 for target success and −100 for wrong-zone landings. Keep optional precision and existing safety thresholds. | Maintain the definitions used by REW-01 and EVL-02. |
| Algorithm and observations | Keep DQN or Double DQN as configured. No extra input or new action. | Isolate the reward change. Phase state is internal and may be partially observable. |

IMP-06 onward use the recommended defaults for the first pilot. The existing `height_progress_reward_scale: 200` multiplies an observation-space increment. It cannot be interpreted as a total budget without changing the meaning of old configs.

### Phase transitions

**IMP-01 · Approved · Option B** — Use three reward phases for Extra B ground starts. Takeoff → Approach → Landing. Enter Landing at the first leg contact after confirmed takeoff.

| Phase | Entry and exit | Reward behavior |
|---|---|---|
| Takeoff | Reset on the ground. Latch takeoff once the existing confirmation test passes. | Keep the stationary penalty and pre-launch sleep handling. Pay bounded ascent increments and the one-time confirmation bonus. Suppress landing and precision while unconfirmed. |
| Approach | Enter on confirmation. End ascent credit at the first milestone crossing or first post-launch leg contact, whichever occurs first. | Use the remaining ascent budget only while eligible. Pay the center bonus once on a qualifying crossing. Continue the configured original or target-relative shaping. Apply altitude protection throughout. |
| Landing | Enter on the first post-launch leg contact. Retain that contact through bounces until the episode ends. | Disable ascent and milestone bonuses. Apply safety, zone and precision scoring once at rest. Never re-arm takeoff on a bounce. |

A confirmed launch may descend immediately. A launch that first crosses the milestone outside the center corridor earns no delayed milestone bonus for drifting back above it. A pre-confirmation crossing cannot earn a bonus or bypass the ceiling.

### Bounded ascent calculation

Use the existing [map_height_ratio](../src/dqn_lunar_lander/env/extra_b/takeoff.py#L14) for progress and both altitude limits. Keep the observation y difference solely for takeoff confirmation. Never compare raw observation y to a map ratio.

Let `h0` be the settled spawn ratio, `g` the milestone ratio (0.60), `B` the progress budget and `peak` the highest bounded progress seen since reset. Require `h0 < g`. Initialize `peak = 0`.

```text
p = clamp((height_ratio - h0) / (g - h0), 0, 1)
delta = max(0, p - peak)
peak = max(peak, p)
credit = B * delta if eligible and inside_center_corridor else 0
```

Advance the peak even outside the corridor. A return to the center cannot collect earlier missed increments. Preserve the current corridor of |x| ≤ zone_width / 2. A leap from 90% progress to above the milestone earns at most the remaining 10% of B. With B = 50, that is +5. A descent and reclimb to the same peak earns zero. The sum of paid increments cannot exceed B because the peak increases monotonically from 0 to at most 1.

### Event priority and accounting

1. Give physical crashes and horizontal exits priority. Preserve their existing outcomes and suppress positive Extra B events on fatal steps.
2. Check the hard ceiling before bonuses, sleep suppression or ordinary timeout. A crossing is a task failure with `terminated=True`, `truncated=False`, reason `altitude_limit`, outcome `other_failure`, and false crash, safe, success and wrong-zone flags. Do not stack the soft penalty, precision or landing adjustment on this step.
3. Otherwise preserve the existing time-limit behavior, including a valid landing at rest. An airborne timeout remains a truncation. Suppress positive phase bonuses on a failure at timeout.
4. On ordinary steps, update phase state, then calculate applicable shaping and one-time adjustments. The same physical step must never collect a bonus twice.

For the fixed ceiling reward, retain the raw base reward and set the net shaping correction to `ceiling_reward - base_reward` with zero landing adjustment. If another wrapper already applied shaping, replace the net correction on this transition. Preserve `base_return + shaping_return + reward_adjustment = total_return`. The altitude component logged for inspection must not be summed again. Keep the raw height for detecting a breach even though the progress calculation is capped.

## 3. Impact by component

| Priority | Component | Change and verification |
|---|---|---|
| Critical | [Takeoff state](../src/dqn_lunar_lander/env/extra_b/takeoff.py) and [Extra B reward](../src/dqn_lunar_lander/env/extra_b/reward.py) | Introduce one-way phase latches, bounded peak and a ceiling flag. Reset every episode. Confirm the peak cannot be replenished and launch bonuses cannot recur. |
| Critical | [Factory](../src/dqn_lunar_lander/env/factory.py), [landing facts](../src/dqn_lunar_lander/env/landing.py), [decision logic](../src/dqn_lunar_lander/env/reward/reward.py) and [validation](../src/dqn_lunar_lander/env/validation.py) | Detect ceiling inside the ground wrapper and propagate it before classification. The outer reward wrapper currently runs after classification. Changing only the outer reward would leave termination and decision inconsistent. |
| High | [Contact tracking](../src/dqn_lunar_lander/env/wrappers.py) and [precision](../src/dqn_lunar_lander/env/reward/precision.py) | CA-02 and CA-03 are separate changes. Reconcile real leg contacts and ignore launch contacts for precision. Preserve ordinary airborne first contact. |
| High | [Extra B YAML](../configs/extra_b.yaml), [schema](../src/dqn_lunar_lander/config/schemas/extra_b.py) and [project validation](../src/dqn_lunar_lander/config/validator.py) | Add explicit version, budget, ceiling and terminal value. Require finite values, nonnegative budget, negative failure reward and milestone < soft limit < ceiling ≤ 1 in the new version. Check spawn ratio after terrain setup. |
| High | [Replay and DQN targets](../src/dqn_lunar_lander/agent/dqn.py#L119) | A ceiling failure must disable bootstrapping. A pure time limit must retain it. Confirm both standard and Double DQN targets. No network shape change. |
| High | [Training](../src/dqn_lunar_lander/training/trainer.py) and [logs](../src/dqn_lunar_lander/training/logs.py) | Log takeoff confirmation, peak ratio, ascent sum, milestone, ceiling count, terminal reason, episode length and each reward component. Preserve per-episode and cumulative returns. Track environment steps and updates separately. |
| High | [History](../src/dqn_lunar_lander/history.py) and [viewer](../src/dqn_lunar_lander/viewer/flight.py) | Replays depend on saved actions, seeds and environment semantics. Dispatch by saved version. Display ceiling failure explicitly. Do not overwrite old histories or compare reward rankings across versions. |
| Medium | [Evaluation](../src/dqn_lunar_lander/evaluation/runner.py), [metrics](../src/dqn_lunar_lander/evaluation/metrics.py) and [reports](../src/dqn_lunar_lander/reporting/report.py) | Keep the four outcome columns and fixed 20 trials. Expose ceiling as a reason within other failures. Keep diagnostic previews and extra videos separate. |
| Medium | [Behavior probe](../src/dqn_lunar_lander/behavior.py#L79) | CA-05 must be fixed before interpreting target-swap metrics. Preserve takeoff progress and recompute relative_x only when present in feature_names. |
| Low | [Standalone script](../lunar_source_code.py), CLI and documentation | Leave the airborne-only script unchanged. Update package startup summaries, the config guide and the experiment commands when the mode exists. |

## 4. Migration and experiment integrity

- Historical YAML files lack a version key. Preserve the existing schema fallback values, including the difference between the stationary penalty fallback and the checked-in YAML. Verify legacy snapshot checksums without rewriting files.
- Start a fresh run for C. Resume only within an identical effective configuration. Model dimensions can match while reward targets and replay contents are incompatible. Never silently import an old optimizer or replay buffer into C.
- Before using any interrupted run, resolve CA-04 by comparing the last logged episode to the checkpoint. Preserve the original files. CA-06 also remains open. The current YAML uses 1,500 episodes while an existing assertion expects 3,000.
- Keep the original evaluation seeds and quotas. Choose parameters on separate validation seeds. Compare takeoff rate, safe rate, target success by side, ceiling rate, timeouts and physical crashes. Report both training steps and wall time. The new ceiling changes episode lengths.
- The existing validation tie-break uses mean return. Use it only within a single version. Avoid choosing between reward versions by mean return. Record configuration, Git revision, environment version and checkpoint hash for each comparison.

## 5. Acceptance checks before full training

These are proposed manual checks. This review does not change the unit tests.

| ID | Scenario | Required result |
|---|---|---|
| C01 | Replay legacy EP 1498–1500 with original snapshots | Same termination step, score within replay tolerance and historical outcome. Check new mode separately on copied inputs. |
| C02 | Hover, descend and repeat the same ascent | No repeated credit. Sum of ascent rewards stays between zero and B. |
| C03 | Cross 0.60 from below, landing exactly on it or overshooting it, inside and outside the corridor | Credit cannot exceed remaining budget. Award +25 on a qualifying crossing, at most once. Combined positive ascent, takeoff and center rewards cannot exceed +85. No off-center backpay. |
| C04 | Test just below, exactly at and just above both altitude thresholds | No penalty at 0.80. Charge −1 for 0.80 < ratio < 1.00. At or above 1.00, end with −100 for that step. |
| C05 | Continuous main thrust with a stale leg flag | Ceiling protection still works. Confirm zero false landings and no unbounded altitude reward. |
| C06 | Idle start, immediate thrust, brief hop and pre-launch sleep | No launch success before five qualifying steps. Physics contacts agree with the sensor flags. |
| C07 | Valid low-altitude flight, centered two-leg return, asymmetric contact and bounce | Milestone is optional. Score the first post-launch contact only. Pay landing and precision once. |
| C08 | Crash, exit, ordinary timeout and simultaneous ceiling plus timeout | Verify priority, flags, reward reconciliation and replay bootstrap mask. |
| C09 | Compare fixed-action airborne trajectories with Extra B disabled | Same observations, decisions, rewards, step counts and network input order. |
| C10 | Save, restore, replay and attempt a cross-version resume | Identical same-version replay, clear rejection of incompatible resume, no changes to legacy artifacts. |
| C11 | Compare a successful controlled trajectory with an indefinite climb from the same reset | Successful landing earns more. Investigate any reversal before tuning the policy. |

## 6. Rollout and rollback

1. Preserve the current run data. Establish contact correctness separately, then apply phase rewards and ceiling protection behind the version switch.
2. Run C01–C11. Follow with a short pilot across both target sides. Stop if ascent exceeds the budget, sensor flags contradict contacts, or a ceiling breach fails to terminate.
3. Hold the algorithm, seed, shaping, precision setting, schedules and training budget fixed for the paired comparison. Use multiple training seeds if practical. Report uncertainty and separate validation from official evaluation.
4. Roll back by selecting legacy mode for a fresh run or restoring the matching historical code and snapshot. Keep failed pilot data for diagnosis. Never edit the saved configuration to force compatibility.

**Pilot validation** — Compare target success, safe landing rate and ceiling failures against the legacy baseline. The effect on success rates requires measurement.

## 7. Local verification

Replayed the stored training actions from `a-ddqn-precision-extra-b-04` with the original seeds and target sides. Legacy totals matched the saved returns within 1e-6. Each phase run stopped early at the altitude ceiling.

| Episode | Legacy steps | Legacy return | Phase steps | Phase return | Phase ascent credit |
|---|---:|---:|---:|---:|---:|
| 1498 | 1500 | 15747.313 | 88 | −368.731 | 50 |
| 1499 | 1500 | 1706.675 | 95 | −337.501 | 50 |
| 1500 | 1500 | 15986.328 | 82 | −348.378 | 50 |

A two-episode CPU smoke run verified CSV output and snapshot loading. Both episodes timed out before takeoff. Seed 42 thrust probes verified the first post-launch contact and correction of an injected stale right-leg flag. These checks establish behavior for the sampled trajectories. Target success and safe landing rates still require fresh training and evaluation.

For C11, replayed four previously successful trajectories from `a-ddqn-precision-extra-b-01` (363, 364, 365 and 451) against sustained thrust from each identical reset. All four reached their assigned zones (three left, one right). Returns ranged from +72.798 to +231.957 versus −394.723 to −367.758 for sustained thrust. All four made asymmetric first contact. This selected sample checks reward ordering only.
