# dqn-lunar-lander · System architecture

**Design proposal · 16 December 2026**

[Requirements](requirement.md) · [Decisions](conflict.md) · [Risks](risk_assetment.md) · [DQN study guide](algorithm.md)

The central question is whether the policy follows the assigned target. One immutable target drives each episode. One landing decision supplies the reward, metrics, and video. The final 20 evaluation episodes stay separate from checkpoint selection and supplemental demonstrations.

The repository currently provides a base-environment smoke test. The modules, interfaces, and artifact paths below describe the planned implementation. The proposed baseline runs locally in one Python process per task. Training and evaluation exchange files through a run directory.

## Architecture decisions

### ARC-01 · Modular architecture with selective constructor injection

**Approved B + C · Implementation pending**

Group code by responsibility. Each task entry point builds the concrete components from validated settings and passes replaceable dependencies through constructors.

| Consumer | Injected dependencies | Test or replacement example |
|---|---|---|
| Trainer | Training environment, agent, replay buffer, logger, checkpoint manager | Exercise recovery using a temporary checkpoint store. |
| Evaluator | Evaluation environment, frozen policy, schedule, result writer | Replay a fixed schedule with a deterministic test policy. |
| DQN agent | Online and target networks, optimizer | Verify Bellman targets with predictable network outputs. |

Keep training state outside the evaluator. Expose only action selection to evaluation. Start with direct Python constructors and introduce a shared interface when components need interchangeable implementations.

### ARC-02 · Standard Python package with task-specific modules

**Approved B + C · Implementation pending**

Use the [repository layout](#2-repository-layout) below. Separate monitoring, recording, and CLI responsibilities. Keep shared interfaces and exceptions near their consumers until reuse justifies dedicated packages.

### ARC-03 · Configuration manager

**Approved C · Implementation pending** · DEV-08, C11, R08

Training, validation, evaluation, and resume use the same `ConfigManager` in `src/dqn_lunar_lander/config/`. The CLI supplies paths and passes validated settings to components. Individual wrappers and agents do not reopen YAML files.

| Module | Responsibility |
|---|---|
| `manager.py` | Coordinate loading, validation, snapshot creation, and restoration. |
| `loader.py` | Read the six YAML files with PyYAML safe loading. Report missing or malformed files by path. |
| `schemas/` | Define one Pydantic model per file in `environment.py`, `reward.py`, `dqn.py`, `training.py`, `evaluation.py`, and `video.py`. |
| `validator.py` | Check cross-file constraints, including zone geometry, observation features, network dimensions, and evaluation quotas. |
| `snapshot.py` | Save the effective settings, including defaults, under the run's `configs/` directory. |
| `checksum.py` | Write and verify per-file SHA-256 digests in `config_checksum.sha256`. |
| `comparator.py` | Compare validated settings by field and identify permitted mode differences and unexpected changes. |

**New run.** Load and validate before training. Save the snapshot and its checksums before the first update. Record their paths in the run manifest.

**Evaluation or resume.** Verify checksums before parsing the snapshot. Validate the six models and compare effective values with the requested mode. Allow documented evaluation changes such as ε = 0 and the fixed schedule. Reject unexpected differences in rewards, zone geometry, or feature order. Report the field and expected and actual values. Leave the original snapshot intact.

See the [clean environment test](../ai-workflow/testing-workflow.md#r08-clean-environment-test) for acceptance cases.

## 1. System overview

```mermaid
flowchart TD
    Config["Six YAML files"] --> Setup["Validate settings and save run manifest"]
    Setup --> Factory["Environment factory"]
    Factory --> Train["Training episodes"]
    Train --> Replay["Replay buffer"]
    Replay --> Update["DQN update"]
    Update -->|Online policy| Train
    Update --> Candidates["Candidate checkpoints"]
    Candidates --> Validation["Validation on separate seeds"]
    Validation --> Frozen["Frozen best checkpoint"]
    Factory --> Evaluation["Official evaluation"]
    Frozen --> Evaluation
    Schedule["20 fixed target and seed pairs"] --> Evaluation
    Train --> Logs["Training CSV and TensorBoard"]
    Evaluation --> Results["Official results CSV"]
    Logs --> Verify["Independent metric checks"]
    Results --> Verify
    Verify -->|Pass| Report["Plots, tables and presentation data"]
    Verify -->|Fail| Diagnostic["Discrepancy report"]
    Evaluation --> Clips["Video selection"]
    Frozen -->|Only if clips are missing| Demo["Separate demo episodes"]
    Demo --> Clips
    Clips --> Videos["Five verified MP4 files"]
```

Use a fresh environment and independent random streams for each mode. The evaluation runner has no optimizer or replay writer. A demo can supply a missing video but has no path into the official results CSV.

## 2. Repository layout

The approved layout describes the implementation target. Create packages as their first modules are implemented.

```text
dqn-lunar-lander/
├── ai-workflow/                 Contributor guides
├── documents/                   Requirements, decisions, risks and design
├── configs/                     Six YAML files from DEV-08
├── src/dqn_lunar_lander/
│   ├── config/                  Schemas, loading and validation
│   ├── env/                     Factory, terrain, wrappers and landing logic
│   ├── agent/                   Q-network, replay buffer and DQN updates
│   ├── training/                Training, validation and checkpoint selection
│   ├── evaluation/              Frozen policy, schedules and demo episodes
│   ├── monitoring/              TensorBoard, progress and diagnostics
│   ├── recording/               Overlays, MP4 encoding and clip checks
│   ├── reporting/               Metrics, independent checks and reports
│   ├── utils/                   Shared helpers for run files and metadata
│   └── cli/                     Task entry points and dependency injection
├── tests/
│   ├── unit/                    Individual components and boundary cases
│   ├── integration/             Wrapper chain, short runs and recovery
│   └── regression/              Reproducible cases for previous failures
├── experiments/<run_id>/        Generated data for one run
├── scripts/                     Optional helpers that call the CLI
├── smoke_test.py                Original environment check
├── .gitignore
├── .python-version
├── README.md
├── pyproject.toml
├── requirements.txt
└── uv.lock
```

Configure package discovery in `pyproject.toml` for the `src/` layout. Use `dqn_lunar_lander` for Python imports. Keep task logic in the package so tests and CLI commands use the same implementation. Keep generated artifacts outside the importable package.

## 3. Environment and wrapper order

```mermaid
flowchart LR
    Base["LunarLander-v3 + TimeLimit"] --> Zone["TargetZoneWrapper"]
    Zone --> Obs["TargetObservationWrapper"]
    Obs --> Landing["LandingWrapper"]
    Landing --> Reward["LandingRewardWrapper"]
    Reward --> Runner["Episode runner"]
    Runner -->|Discrete action| Reward
```

The forward arrows show data returning from reset or step. The runner calls only the outer wrapper. Actions travel inward unchanged. Keep the Gymnasium time limit inside the landing wrapper so the evaluator sees both termination flags.

| Component | Proposed interface | Responsibility |
|---|---|---|
| Environment factory | `make_env(config, mode, render_mode)` | Construct a fresh discrete environment and apply wrappers in the order above. |
| TargetZoneWrapper | `reset(seed, options)` | Configure terrain after base reset. Select one target from the training RNG or a supplied scheduled case. Publish a frozen episode context. |
| TargetObservationWrapper | `observation(base_obs)` | Extend the declared observation space and append the stored center on reset and step. |
| LandingWrapper | `step(action)` | Capture physics facts, call the evaluator, and attach its decision to `info`. |
| LandingEvaluator | `classify(facts, target, limits)` | Apply C02–C04 in one place. Produce an outcome, flags, reason, and adjustment eligibility. |
| LandingRewardWrapper | `step(action)` | Apply REW-01 once. Return the combined reward and expose both components in `info`. |
| Episode runner | `run_episode(policy, case)` | Accumulate returns, emit one final record, and optionally send frames to the recorder. |

Use a full Gymnasium wrapper for the reward adjustment because it needs the decision and termination flags. The renderer and report writer consume recorded decisions without recalculating landings.

### Terrain boundary · ENV-02, ENV-03, C01, R01

In the installed Gymnasium 1.4.0 source, `LunarLander.reset()` builds the terrain and takes an initial step before returning. The proposed terrain adapter isolates access to `env.unwrapped`. For the airborne baseline, rebuild the terrain edge fixtures after each reset and before returning control to the agent. Keep the ground body, its base edge, and the contact listener intact. Replace the old surface edges so no hidden slopes remain. Rebuild `sky_polys` from the same vertices.

Use the base environment's coordinate transformation. For world width W, the world coordinate is `(x + 1) * W / 2`. Flatten the full interval [−0.45, 0.45] plus clearance derived from the lander leg geometry. Connect the outer terrain without gaps. Render both zones from those coordinates and suppress the original central goal flags. The center remains outside both targets.

Before training, verify flatness and leg clearance on 100 distinct reset seeds and inspect marker alignment. Block training when a check fails. Recheck this adapter after Gymnasium upgrades.

## 4. Episode contracts

| Record | Required content | Lifetime |
|---|---|---|
| EpisodeContext | Run ID, mode, episode ID, reset seed, assigned side, center, and inclusive bounds | One reset through the final frame |
| Observation | float32 vector `[x, y, vx, vy, angle, angular_velocity, left_contact, right_contact, target_x]` | Returned on reset and every step |
| Transition | Observation, integer action, combined reward, next observation, terminated, truncated | Training replay only |
| LandingDecision | Reason, final status, exclusive outcome when final, and four Boolean flags | One per step, shared by consumers |
| EpisodeRecord | Context, outcome, flags, original return, adjustment, total return, steps, and final x | One row per completed episode |

The last observation element must match the assigned target at every step. Target centers are −0.30 and +0.30. The inclusive intervals are [−0.45, −0.15] and [0.15, 0.45]. Compare float32 thresholds directly and convert the 10° angle limit to radians before casting. Each absolute velocity limit is 0.10 in observation units. If a target mismatch occurs, log the components and stop before storing the invalid transition.

### Landing decision order

1. A detected crash wins over sleep. A horizontal exit without a crash is an other failure.
2. At physical sleep, require both leg contacts and the tilt and velocity limits for a safe landing. Check center membership independently. A transient contact alone earns no adjustment.
3. If the time limit alone ends the episode, classify it as an other failure. Otherwise continue until an ending condition occurs.

| Final event | Exclusive outcome for the heatmap | True flags | Adjustment |
|---|---|---|---:|
| Safe landing in assigned zone | Safe left or safe right | Success, safe | +200 |
| Safe landing in opposite zone | Safe right or safe left | Safe, wrong zone | −100 |
| Safe stop outside both zones | Safe outside both zones | Safe, wrong zone | −100 |
| Unsafe non-crash stop outside assigned zone | Other failure | Wrong zone | −100 |
| Unsafe non-crash stop inside assigned zone | Other failure | None | 0 |
| Crash | Other failure | Crash | 0 |
| Exit or timeout alone | Other failure | None | 0 |

**Example.** A left assignment followed by a safe stop at x = +0.30 produces one entry in the left-target, safe-right cell. Both safe and wrong-zone flags are true. The −100 adjustment applies exactly once. The episode remains a failure even if its combined return is positive.

## 5. Training and recovery

```mermaid
flowchart LR
    State["9 inputs"] --> H1["128 + ReLU"]
    H1 --> H2["128 + ReLU"]
    H2 --> Q["4 linear Q-values"]
    Q --> Policy["Epsilon-greedy action"]
    Batch["Replay batch"] --> Online["Online Q for sampled action"]
    Batch --> Target["Frozen target network"]
    Target --> Bellman["Bellman target"]
    Online --> Loss["Loss"]
    Bellman --> Loss
    Loss --> Optimize["Check gradients, clip and update online weights"]
    Optimize -->|Periodic copy| Target
```

- Validate the wrapped spaces against the configuration. Both networks start with identical weights and 18,308 parameters each. Only the online network receives gradients.
- Sample transitions after warm-up. For a true terminal transition use reward alone. Otherwise use reward plus discounted maximum target-network Q. A time limit alone still bootstraps from the last observation before reset. See [algorithm.md](algorithm.md) for the equations.
- Reject non-finite updates. Log return components, loss, gradient norms, Q statistics, and target success. Diagnostic alerts do not modify the baseline reward.
- Benchmark the first 100 episodes. Save a resumable checkpoint every 50 episodes and at controlled stops. Save both networks, optimizer, replay, RNG states, counters, exploration schedule, elapsed budget, and selection state. Restore only after verifying configuration and ordered feature metadata.
- Use a separate validation schedule to select `best.pt`. Freeze this checkpoint before official evaluation. Maintain `latest.pt` independently so recovery cannot overwrite the selected model.

## 6. Evaluation and evidence

| Mode | Target source | Learning | Output |
|---|---|---|---|
| Training | Independent 50/50 draws | Enabled | Replay, checkpoints, episode CSV, TensorBoard |
| Validation | Fixed validation cases disjoint from official seeds | Disabled | Candidate scores for selection |
| Official evaluation | Saved 10 left and 10 right cases in shuffled order | Disabled, ε = 0 | Exactly 20 results and candidate clips |
| Supplemental demo | Missing side or either side for the fifth clip | Disabled, ε = 0 | Separate demo IDs and clips only |

Generate the official schedule once per evaluation set and copy the same target/seed pairs into each compared run. Keep every failure. Use the last 100 training episodes for rolling metrics starting at episode 100. A missing side yields N/A. Official denominators are 20 overall and 10 per side.

The metrics calculator produces summaries. An independent verifier recomputes them from raw records, checks training scalars against TensorBoard, and reconciles the heatmap. Each row totals ten. The two matching cells sum to all successes. If verification fails, preserve evidence, emit diagnostics, and block final reports until the checks pass.

Select five distinct successful videos with at least two per side. Check H.264 MP4 playback through the final frame at 1280 × 720 and native frame rate. Preserve the scene aspect ratio. Show both zones, assigned target, ID, cumulative return, and final outcome. Limit extra attempts and disclose any shortfall.

### Artifact ownership · DEV-08, R08, R12

| Path relative to `experiments/<run_id>/` | Writer | Reader |
|---|---|---|
| `configs/`, `manifest.json`, `environment_info.json`, `config_checksum.sha256` | Run setup | Resume, evaluation, audit |
| `checkpoints/` | Trainer | Recovery and frozen policy loader |
| `logs/train.csv`, `logs/validation.csv`, TensorBoard event files | Training and validation runners | Diagnostics and selection |
| `evaluation_schedule.csv`, `logs/evaluation.csv` | Schedule generator and evaluator | Verification and reporting |
| `videos/` with sources, selections, metadata, and summary | Recorder | Presentation and audit |
| `plots/`, `reports/` | Verified reporting pipeline | README and presentation |

Load the six YAML files using safe parsing and Pydantic. Snapshot effective values before training. Permit only documented mode differences on restore. The [evaluation workflow](../ai-workflow/evaluation-workflow.md) defines the full reporting outputs.

## 7. Optional ground takeoff

Only consider EXT-B after the airborne deliverables are complete, time remains, and the official results reach at least 14/20 overall and 6/10 on each side. These are internal planning criteria.

```mermaid
stateDiagram-v2
    [*] --> GroundStart
    GroundStart --> TakingOff: First qualifying step
    TakingOff --> GroundStart: Streak broken
    TakingOff --> Airborne: Five consecutive qualifying steps
    Airborne --> Landing: Contact
    Landing --> Airborne: Bounce
    Landing --> Finished: Rest and decision
    Finished --> [*]
```

Ground mode needs a separate reset path to center the assembled lander at x = 0 with both legs supported, consistent contacts, and a fresh shaping reference. Suppress sleep-only completion and its landing payout before launch. Preserve crash, exit, and time-limit handling from every state. A qualifying step has both legs clear and a height gain of at least 0.10 over reset. Once airborne, keep landing checks active through descent. Compare with the preserved baseline using the same official cases.

## 8. Implementation order and open decisions

| Milestone | Evidence before proceeding |
|---|---|
| Configuration and environment | Six validated snapshots, terrain test across 100 seeds, and target synchronization checks |
| Scoring and transitions | Boundary tests, one-time reward checks, and terminal versus truncation cases |
| DQN and recovery | Hand-checked targets, a short training run, and resume equivalence |
| Frozen evaluation | Separate validation seeds, 20 verified rows, and repeatable schedule |
| Presentation | Verified plots, five playable clips, and source-linked results |

Proposed module names and file paths are design choices. The optimizer, learning rate, discount, replay settings, exploration and target update schedules, clipping limits, validation size and metric, time budget, stopping criteria, and demo attempt cap remain open. See the [development](../ai-workflow/development-workflow.md) and [testing](../ai-workflow/testing-workflow.md) workflows for acceptance checks.
