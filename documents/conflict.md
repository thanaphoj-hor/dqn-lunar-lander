# dqn-lunar-lander · Requirements conflict review

**16 December 2026** · [Requirements](requirement.md) · [Risk assessment](risk_assetment.md)

The 33 reviewed items can coexist when training, evaluation, and optional experiments are kept separate. The main implementation mismatch is the default terrain. All 12 decisions are approved. Implementation and verification remain separate tasks.

## Findings and proposed resolutions

| ID | Req No. | Finding | Proposed handling and acceptance check |
|---|---|---|---|
| C01 | ENV-02, ENV-03, LDG-03, VID-01 | **Decision approved (A), implementation pending.** The stock terrain guarantees a central flat segment only around x = −0.2 to +0.2. Both target centers lie beyond it. Markers alone cannot create flat ground. | Use one continuous flat surface and two distinct marked zones. Reserve the elevated center (C) for ENV-03-C. Verify constant elevation across the entire interval [−0.45, 0.45] over multiple seeded resets. Allow room for both legs. Verify the original flags do not suggest a third goal. |
| C02 | LDG-01, LDG-02, REW-01 | **Decision approved (A), implementation pending.** Both legs can touch briefly. Gymnasium can end an episode on crash, horizontal exit, or sleep. A termination flag cannot identify the outcome alone. | Check the built-in crash indicator first. Treat exit and time-limit-only endings as other failures. Use Box2D sleep (`lander.awake == False`) as the required rest signal, then apply the contact, tilt, velocity, and zone rules. Test a bounce followed by a crash. |
| C03 | LDG-01, LDG-03, REW-01, EVL-02 | **Decision approved (B), implementation pending.** An unsafe non-crash stop can also miss the target. | Apply −100 once for any non-crash landing outside the target. For unsafe stops, use other failure in the heatmap and set the wrong-zone flag independently. Reserve combined penalties for C03-C. See the decision table below. |
| C04 | LDG-01, LDG-03, DEV-07 | **Decision approved (A), implementation pending.** Tilt is specified in degrees, the original angle is in radians, and float32 rounding can exclude exact endpoints. | Compare absolute angle with 10π/180 radians. Compare each absolute observation velocity with 0.10 without converting it to physical units. Cast all thresholds to float32 after unit conversion and compare inclusively without rounding or tolerance. Test both endpoints and the next representable value outside each one. |
| C05 | ENV-04, EVL-01, DEV-08 | **Decision approved (C), implementation pending.** Independent 50/50 draws do not guarantee exactly ten targets per side. | Training draws independently. Evaluation overrides the draw with a fixed shuffled schedule of ten per side. Automatically generate `evaluation_schedule.csv` once from the fixed seed. Reuse its 20 episode IDs, targets, and reset seeds across models and verify observation index 8 against each assigned target. Reuse physical and reward settings across modes. |
| C06 | REP-02, EVL-02, DEV-09 | **Decision approved (C), implementation pending.** Safe and wrong-zone flags overlap, while heatmap columns must be exclusive. | Record one exclusive outcome and four Boolean flags per episode. Derive flags from the landing checks, not from the outcome alone. An unsafe wrong-zone stop is other failure with wrong-zone true. A safe right landing assigned left occupies one cell and sets two flags. Check row totals of ten and verify the two target-matching cells sum to total successes. |
| C07 | EVL-01, EVL-02, VID-01, VID-02 | **Decision approved (C), implementation pending.** Twenty fixed trials cannot guarantee the required 2+2+1 successful clips. The requirements do not restrict clips to those trials. | First use qualifying evaluation clips. If necessary, record only missing clips with the same frozen checkpoint and ε = 0. Label extra demonstrations with separate IDs and exclude them from evaluation metrics. Never substitute them for evaluation failures. If still short, report the shortfall. |
| C08 | ENV-03, LDG-03, EXT-B, DEV-11 | **Decision approved (B), Phase 2 implementation pending.** The optional ground start is outside both zones. Immediate landing checks could end the episode before launch. | In ground mode, enable landing checks only after five consecutive steps with both legs clear and observation y at least 0.10 above its reset value. Reset the streak if either condition fails. Once qualified, keep landing checks enabled through descent. Pre-launch sleep is not a landing. Keep crash checks active. Verify that remaining stationary or sliding cannot earn success. |
| C09 | REW-01, ENV-03, REW-01-C | **Decision approved (A), implementation pending.** Baseline distance shaping favors the center while the terminal bonus favors a side. A high return does not establish target success. | Retain the approved baseline and compare correct, safe, and wrong-zone rates. Reserve Option C for a separate future run under REW-01-C. Log the base reward and one-time adjustment independently. |
| C10 | ENV-05, DEV-04, DEV-07, ENV-05-B, ENV-05-C | **Decision approved (C), implementation pending.** Both feature experiments use ten inputs. Baseline weights expect nine. | Keep the baseline at nine. Derive input and output sizes from the wrapped environment. Validate configuration and checkpoint metadata before loading weights. Reject incompatible feature names or order even when dimensions match. |
| C11 | DEV-02, DEV-08 | **Decision approved (B).** PyYAML and Pydantic are installed and locked. Sample parsing and validation passed. | Implement the six schemas and verify the saved files load after a clean locked installation. Reject invalid settings before training. |
| C12 | TEM-02, EXT-B, DEV-11, PRS-01 | **Decision approved (B).** Phase 2 eligibility awaits baseline results. | Start Phase 2 only if time remains after baseline training, the 20 scheduled evaluations, all required plots, and five qualifying videos are complete. Require at least 14/20 successes overall (70%) and at least 6/10 on each side (60%). These are internal planning thresholds. Only the scheduled trials count. Present a ground comparison only if completed. |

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
