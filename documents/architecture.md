# dqn-lunar-lander · System architecture

**Current implementation · reviewed 16 December 2026**

[Requirements](requirement.md) · [Decisions](conflict.md) · [Risks](risk-assessment.md) · [DQN study guide](algorithm.md)

The central question is whether the policy follows its assigned target. Each episode has one immutable target; one landing decision is shared by reward, metrics, and video consumers. Validation selects checkpoints separately from the fixed 20-case official evaluation and supplemental demonstrations.

The airborne DQN pipeline is implemented. The current wrapper chain is built by `EnvironmentFactory`; reward scoring is grouped under `env/reward/`. Ground takeoff is an opt-in Extra B mode with dedicated takeoff, observation, and reward modules. The documented historical baseline completed, but its run artifacts are not included in this checkout.

## Decision register

All 21 design decisions are recorded. The airborne implementation follows them; Extra B and Double DQN are implemented options whose performance ablations remain future work.

### ARC-01 · Modular architecture with selective constructor injection

**Implemented**

Group code by responsibility. Each task entry point builds the concrete components from validated settings and passes replaceable dependencies through constructors.

| Consumer | Injected dependencies | Test or replacement example |
|---|---|---|
| Trainer | Training environment, agent, replay buffer, logger, checkpoint manager | Exercise recovery using a temporary checkpoint store. |
| Evaluator | Evaluation environment, frozen policy, schedule, result writer | Replay a fixed schedule with a deterministic test policy. |
| DQN agent | Online and target networks, optimizer | Verify Bellman targets with predictable network outputs. |

Keep training state outside the evaluator. Expose only action selection to evaluation. Start with direct Python constructors and introduce a shared interface when components need interchangeable implementations.

### ARC-02 · Standard Python package with task-specific modules

**Implemented**

Use the [repository layout](#2-repository-layout) below. Separate monitoring, recording, and CLI responsibilities. Keep shared interfaces and exceptions near their consumers until reuse justifies dedicated packages.

### ARC-03 · Configuration manager

**Implemented and integrated** · DEV-08, C11, R08

Training, validation, evaluation, and resume use the same `ConfigManager` in `src/dqn_lunar_lander/config/`. The CLI supplies paths and passes validated settings to components. Individual wrappers and agents do not reopen YAML files.

| Module | Responsibility |
|---|---|
| `manager.py` | Coordinate loading, validation, snapshot creation, and restoration. |
| `loader.py` | Read the seven YAML files with PyYAML safe loading. Report missing or malformed files by path; allow older snapshots to omit optional `extra_b.yaml`. |
| `schemas/` | Define one Pydantic model per file in `environment.py`, `reward.py`, `dqn.py`, `extra_b.py`, `training.py`, `evaluation.py`, and `video.py`. |
| `validator.py` | Check cross-file constraints, including zone geometry, observation features, network dimensions, and evaluation quotas. |
| `snapshot.py` | Save the effective settings, including defaults, under the run's `configs/` directory. |
| `checksum.py` | Write and verify per-file SHA-256 digests in `config_checksum.sha256`. |
| `comparator.py` | Compare validated settings by field and identify permitted mode differences and unexpected changes. |

**New run.** Load and validate before training. Save the snapshot and its checksums before the first update. Record their paths in the run manifest.

**Evaluation or resume.** Verify checksums before parsing the snapshot. Validate the seven models and compare effective values with the requested mode. Allow documented evaluation changes such as ε = 0 and the fixed schedule. Reject unexpected differences in rewards, zone geometry, or feature order. Report the field and expected and actual values. Leave the original snapshot intact.

See the [clean environment test](../ai-workflow/testing-workflow.md#r08-clean-environment-test) for acceptance cases.

### ARC-04 · Configurable environment factory with dependency injection

**Implemented** · ENV-01, ENV-02, EXT-B, C05, R05. Ground-start behavior is opt-in and isolated in `env/extra_b/`.

`EnvironmentFactory` accepts validated configuration and injectable base-environment and terrain-builder providers. Tests may supply deterministic substitutes. Each call to `create(mode, start_mode, render_mode)` builds a fresh environment, wrapper chain, episode state, and RNG state. Never share mutable episode state across instances.

| RunMode | Target source | Purpose |
|---|---|---|
| TRAIN | Independent 50/50 draws | Collect training transitions |
| VALIDATION | Separate fixed validation cases | Rank candidate checkpoints |
| EVALUATION | Official schedule | Score the frozen model on 20 cases |
| DEMO | Requested side for missing footage | Record supplemental clips with separate IDs |
| TEST | Explicit fixtures or seeded draws | Exercise environment contracts without writing official results |

Select `StartMode.AIR` for the baseline. Reserve `StartMode.GROUND` for Phase 2 under C08 and C12. Reject unsupported combinations before creating the environment. For scheduled modes, require the assigned case at reset and reject missing targets instead of resampling. Validate the wrapped observation and action spaces before returning the instance. The caller owns cleanup via `close()`.

Acceptance test: interleave two instances with opposite scheduled targets. Reset one and confirm the other retains its target, RNG state, and landing decision state.

### ARC-05 · Terrain builder and strategy pattern

**Implemented for flat two-zone terrain** · ENV-03, LDG-03, C01, R01

`EnvironmentFactory` composes `EpisodeEnvironment`, `TargetObservationWrapper`, `LandingWrapper`, `LandingRewardWrapper`, and `ValidationWrapper`. `EpisodeEnvironment` assigns the target and reset seed, publishes an immutable context, and asks `TerrainBuilder` to apply the shared collision and rendering geometry after reset.

| Module under `env/terrain/` | Responsibility |
|---|---|
| `geometry.py` | Define surface vertices, zone bounds, leg clearance, and coordinate transforms independently of Box2D. |
| `strategies/flat.py` | Generate one continuous plateau across both zones and the center. Preserve the outer terrain beyond the transition edges. |
| `builder.py` | Apply the geometry to the current environment and synchronize physics and rendering. |
| `validator.py` | Compare installed collision edges and rendered markers with the intended geometry. Report the failing seed and coordinates. |

The baseline uses `FlatTerrainStrategy`. An elevated-center strategy remains future work under ENV-03-C. Keep geometry checks separate from policy-performance experiments and retain the [terrain tests](../ai-workflow/testing-workflow.md#r01-terrain-validation).

### ARC-06 · Thin wrappers with a validation layer

**Implemented**

Keep episode state local to each environment. `ValidationWrapper` rejects invalid actions before the simulation advances. After reset and step, it validates observations, episode targets, and decision/reward invariants before transitions enter replay. Model diagnostics stay in the agent.

### ARC-07 · Data models and interfaces

Use frozen dataclasses for EpisodeContext, LandingDecision, and EpisodeRecord. Use enums for modes, sides, and outcomes. Use Pydantic at configuration boundaries and typed NumPy arrays in the training loop. Copy observations into replay to prevent later mutation. Expose a small policy interface for action selection so the evaluator never needs training methods.

### ARC-08 · Landing evaluator

Use one deterministic classifier for physical facts, target bounds, and limits. The wrapper reads Box2D state and supplies the facts. Keep the classifier independent of Gymnasium so scoring cases can run without a simulator. Use the decision order in section 4 and C02–C06.

### ARC-09 · Reward composition

A landing evaluator selects the configured terminal adjustment; `reward/precision.py` owns optional precision scoring; `reward/wrapper.py` adds Gymnasium reward, shaping, and the one-time landing adjustment. Base return, shaping return, and landing adjustment are logged separately. Target-relative shaping is an implemented option, but its policy performance still needs controlled runs.

### ARC-10 · DQN agent

Use standard or Double DQN with two independent networks, ReLU hidden layers, linear outputs, and periodic hard copies to a gradient-free target. The `dqn.algorithm` setting selects the target calculation. Use Smooth L1 loss and Adam as training defaults. Use the same network class for training and frozen inference. Dueling remains future work.

### ARC-11 · Replay buffer

Use a fixed-capacity CPU ring buffer with preallocated NumPy arrays, uniform sampling without replacement within a batch, and a dedicated seeded generator. Begin updates only after warm-up and at least one full batch. Store the actual final observation and both ending flags. Persist valid entries, write index, size, and sampler state. Test wraparound and the first batch after restore.

### ARC-12 · Training pipeline

Start with one environment and one learner. Keep exploration decay and target copies on explicit step counters. Track completed episodes separately for reporting, validation, and recovery. Evaluate candidate checkpoints greedily on fixed, balanced validation cases. Rank by target success rate, then mean return, then retain the earlier checkpoint on ties. When enabled, use validation progress for early stopping. Never select on the official trials.

### ARC-13 · Checkpoint and recovery

Save complete training state at episode boundaries. Write a temporary file in the checkpoint directory, verify it, then replace the destination atomically. Keep numbered snapshots and latest.pt separate from best.pt. Validate algorithm, dimensions, feature order, and configuration before loading. A recovery test must reproduce the next sampled batch and update on the same deterministic setup.

### ARC-14 · Evaluation pipeline

Use one frozen runner for validation, official evaluation, and demos with separate schedules and output destinations. Set exploration to zero and disable gradient tracking. Validate the 20 official cases and disjoint validation seeds before any scoring. Keep original results when recording supplemental clips. See section 6.

### ARC-15 · Logging and monitoring

Use episode CSV rows as the durable measurement source. Aggregate training diagnostics into TensorBoard once per episode, including per-episode reward and cumulative reward. Record warnings and errors separately with run ID, seed, episode, and step. Alert on stalled target success and bias, reject non-finite updates, and stop on inconsistent environment data. Follow R03, R05, and R06 for the distinct responses.

### ARC-16 · Metrics and reporting

One calculator builds rolling training statistics and evaluation summaries. A separate verifier recomputes expected values from raw rows without calling that calculator. Use population standard deviation for the observed windows and evaluation set (ddof = 0). Label the band as ±1 SD. Generate verified Markdown, JSON, PNG, and PDF outputs under R10 and R12.

### ARC-17 · Video recording

Attach an RGB frame recorder only when requested for evaluation or demos. Compose overlays from the immutable context and shared decision. Stream frames to the encoder to bound memory. Preserve the original scene with padding where needed. Check decoded clips, retain source files, and select the five clips using the R07 quota.

### ARC-18 · Experiment management

Create a distinct run directory per training experiment. Refuse accidental reuse of a run ID. Resume explicitly from a verified checkpoint and record the recovery event. Link validation, evaluation, and demo records to the checkpoint and configuration used. Keep generated files outside the source package. See section 6 for ownership.

### ARC-19 · Test architecture

Use pytest fixtures and injected substitutes for isolated unit tests. Run integration tests against real Gymnasium and Box2D instances. Keep reproducible failures as regression cases. Run the R01 terrain checks before training and R10 consistency checks before reporting. The existing base smoke test remains a separate check.

### ARC-20 · CLI and execution flow

The development task runner is available now. Run `uv run poe check` for lint, configuration validation, tests, and smoke checks. Each task writes a separate timestamped file under `logs/` and preserves the child process exit code. Keep these task logs separate from experiment data.

The application CLI is implemented in `main.py` and `src/app.py`. Commands include `config`, `environment`, `start`, `train`, `watch`, `tensorboard`, `analyze`, `evaluate`, `report`, and `record`. Poe exposes developer tasks for lint, tests, smoke checks, and the full check sequence.

### ARC-21 · Optional ground takeoff

Inject a ground-start initializer and a takeoff state machine only in GROUND mode. Reuse the target, landing, reward, and reporting contracts after launch. Keep the airborne path unchanged. Apply C08 and C12 as detailed in section 7. Additional takeoff telemetry and a separate takeoff timeout remain future work.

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

The current source layout is:

```text
dqn-lunar-lander/
├── ai-workflow/                 Contributor guides
├── documents/                   Requirements, decisions, risks and design
├── configs/                     Seven YAML files from DEV-08
├── src/
│   ├── app.py                   Application command dispatch
│   └── dqn_lunar_lander/
│       ├── config/              Schemas, loading, snapshots and validation
│       ├── env/                 Factory, contracts, terrain and wrappers
│       │   ├── extra_b/         Isolated ground-takeoff state, observation and reward
│       │   └── reward/          Landing scoring, precision and reward wrapper
│       ├── agent/               Q-network, replay buffer, DQN and Double DQN targets
│       ├── training/            Training, monitoring and checkpoint recovery
│       ├── evaluation/          Frozen policy, schedules and recording
│       ├── viewer/              Desktop/browser live viewer and flight history
│       ├── reporting/           Metrics, verification and report exports
│       └── behavior.py          Offline behavior diagnostics
├── tests/
│   ├── unit/                    Individual components and boundary cases
│   ├── integration/             Wrapper chain, short runs and recovery
│   └── regression/              Reproducible cases for previous failures
├── experiments/<run_id>/        Generated data for one run
├── scripts/                     Task logging helper
├── logs/                        Local Poe task logs, ignored by Git
├── smoke_test.py                Original environment check
├── .gitignore
├── .python-version
├── README.md
├── pyproject.toml
├── requirements.txt
└── uv.lock
```

Use `dqn_lunar_lander` for Python imports. Task logic is shared by tests and CLI commands. Generated run artifacts belong under `experiments/<run_id>/`, not in the importable package.

## 3. Environment and wrapper order

```mermaid
flowchart LR
    Base["LunarLander-v3"] --> Episode["EpisodeEnvironment"]
    Episode -->|Extra B off| Obs["TargetObservationWrapper"]
    Episode -->|Extra B on| Takeoff["GroundTakeoffWrapper"]
    Takeoff --> Obs
    Obs --> Landing["LandingWrapper"]
    Landing --> Reward["reward.LandingRewardWrapper"]
    Reward -->|Extra B on| ExtraReward["ExtraBRewardWrapper"]
    ExtraReward --> Check["ValidationWrapper"]
    Reward -->|Extra B off| Check
    Check --> Runner["Training / evaluation runner"]
    Runner -->|Discrete action| Check
```

The runner calls only the outer wrapper. Actions travel inward unchanged. `EpisodeEnvironment` chooses a scheduled target or samples one for training, then applies terrain geometry and returns the target context. When enabled, `GroundTakeoffWrapper` positions the lander at the configured ground start and tracks launch; `TakeoffProgressObservationWrapper` appends progress. `LandingWrapper` captures physics facts; reward wrappers combine the base Gymnasium reward with selected shaping, terminal adjustments, and the optional pre-takeoff sleep replacement.

| Component | Interface | Responsibility |
|---|---|---|
| Environment factory | `EnvironmentFactory.create(mode, start_mode, render_mode)` | Construct a fresh discrete environment and apply the baseline or Extra B wrapper chain. Ground start requires Extra B to be enabled. |
| EpisodeEnvironment | `reset(seed, options)` | Select a sampled or scheduled target, build `EpisodeContext`, and apply terrain geometry. |
| TargetObservationWrapper | `observation(base_obs)` | Extend the declared observation space with target center and optional signed displacement. |
| LandingWrapper | `step(action)` | Capture physics facts, call the evaluator, and attach its decision to `info`. |
| `reward.LandingEvaluator` | `classify(facts, context)` | Determine safety, target success, exclusive outcome, and configured terminal adjustment. |
| `reward.LandingRewardWrapper` | `step(action)` | Apply optional target-relative shaping and terminal adjustment once; expose components in `info`. |
| ValidationWrapper | `reset()`, `step(action)` | Check action membership, observation shape and dtype, finite values, target agreement, termination consistency, and duplicate adjustments. |
| Episode runner | training/evaluation runner | Accumulate returns, emit one final record, and optionally send frames to the recorder. |

Use a full Gymnasium wrapper for the reward adjustment because it needs the decision and termination flags. The renderer and report writer consume recorded decisions without recalculating landings.

### Terrain boundary · ENV-02, ENV-03, C01, R01

In the installed Gymnasium 1.4.0 source, `LunarLander.reset()` builds the terrain and takes an initial step before returning. The terrain builder isolates access to `env.unwrapped`. For the airborne baseline, rebuild the terrain edge fixtures after each reset and before returning control to the agent. Keep the ground body, its base edge, and the contact listener intact. Replace the old surface edges so no hidden slopes remain. Rebuild `sky_polys` from the same vertices.

Use the base environment's coordinate transformation. For world width W, the world coordinate is `(x + 1) * W / 2`. Flatten the full interval [−0.45, 0.45] plus clearance derived from the lander leg geometry. Connect the outer terrain without gaps. Render both zones from those coordinates and suppress the original central goal flags. The center remains outside both targets.

Before training, verify flatness and leg clearance on 100 distinct reset seeds and inspect marker alignment. Block training when a check fails. Recheck this adapter after Gymnasium upgrades.

## 4. Episode contracts

| Record | Required content | Lifetime |
|---|---|---|
| EpisodeContext | Run ID, mode, episode ID, reset seed, assigned side, center, and inclusive bounds | One reset through the final frame |
| Observation | Baseline float32 vector `[x, y, vx, vy, angle, angular_velocity, left_contact, right_contact, target_x]`; optional `relative_x = target_x - x` at index 9 | Returned on reset and every step |
| Transition | Observation, integer action, combined reward, next observation, terminated, truncated | Training replay only |
| LandingDecision | Reason, final status, exclusive outcome when final, and four Boolean flags | One per step, shared by consumers |
| EpisodeRecord | Context, outcome, flags, original return, adjustment, total return, steps, and final x | One row per completed episode |

Observation index 8 must match the assigned target at every step; with `relative_x` enabled, index 9 is the signed target displacement. Baseline centers are −0.30 and +0.30, with inclusive intervals [−0.45, −0.15] and [0.15, 0.45]. These geometry and safety thresholds can be configured. Compare float32 thresholds directly and convert the tilt limit from degrees to radians before casting. If a target mismatch occurs, log the components and stop before storing the invalid transition.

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

With precision disabled, these are the landing adjustments. When enabled, an in-zone landing also receives the configured precision bonus or penalty; a wrong-zone landing does not receive precision adjustment.

## 5. Training and recovery

```mermaid
flowchart LR
    State["9 baseline inputs; optional 10th"] --> H1["128 + ReLU"]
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
| `logs/episodes.csv`, `logs/validation.csv`, `logs/rolling_metrics.csv`, `logs/warnings.jsonl`, `logs/errors.jsonl`, `logs/tensorboard/` | Training and validation | Diagnostics and checkpoint selection |
| `logs/evaluation_schedule.csv`, `evaluation/results.csv` | Schedule generator and evaluator | Verification and reporting |
| `logs/flights.sqlite3` | Training and viewer | Flight history and action replay |
| `videos/` with sources, selections, metadata, and summary | Recorder | Presentation and audit |
| `plots/`, `reports/` | Verified reporting pipeline | README and presentation |

Load the seven YAML files using safe parsing and Pydantic. Snapshot effective values before training. Permit only documented mode differences on restore. The [evaluation workflow](../ai-workflow/evaluation-workflow.md) defines the full reporting outputs.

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

## 8. Delivery status and baseline settings

| Area | Current status |
|---|---|
| Configuration and environment | Implemented; keep schema, wrapper, and terrain regression tests |
| Scoring and transitions | Implemented; reward options need controlled policy comparisons |
| DQN and recovery | Implemented; multi-seed performance evidence remains future work |
| Frozen evaluation | Implemented; historical 20-case results are documented but artifacts are not in this checkout |
| Presentation | Historical metrics are documented; verify actual clips and rehearse before delivery |

The completed historical run used the [19 baseline settings](hyperparameters.md). For new runs, use and preserve the effective YAML snapshot. See the [future-work register](future-work.md) for remaining implementation and experiment tasks.
