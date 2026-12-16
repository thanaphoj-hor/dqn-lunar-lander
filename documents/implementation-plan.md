# dqn-lunar-lander · Implementation plan

**16 December 2026** · Starting revision `03b9594` · Presentation on **18 December 2026**

[Requirements](requirement.md) · [Architecture](architecture.md) · [Hyperparameters](hyperparameters.md) · [Decisions](conflict.md) · [Risks](risk_assetment.md)

**Start with T01.** Complete the airborne baseline through P5 before considering ground takeoff. Verify the recorder and reporting pipeline with test cases before spending the official 20 trials.

| Phase | Tasks | Depends on | Evidence to finish |
|---|---|---|---|
| P0 · Foundation | T00 | Existing repository | Locked environment and passing configuration checks |
| P1 · Two-zone environment | T01–T05 | P0 | Valid terrain, synchronized targets and correct scoring |
| P2 · DQN learner | T06–T08 | P1 interfaces | Verified Bellman targets and replay behavior |
| P3 · Training and recovery | T09–T13 | P1, P2 | Reproducible pilot and restored checkpoint |
| P4 · Evaluation tooling | T14–T17 | P1, P3 interfaces | Dry run with verified metrics and playable video |
| P5 · Baseline delivery | T18–T20 | P3, P4 | Frozen checkpoint, 20 trials, five clips, plots and presentation |
| P6 · Optional ground takeoff | T21–T22 | P5 and C12 | Verified takeoff and comparison with the airborne run |

**Suggested schedule.** Prioritize P1–P2 on 16 December and P3–P5 on 17 December. Reserve 18 December for corrections and rehearsal. Reassess after timing the pilot. Defer P6 first if time is limited.

## How to track progress

- T00–T02 record completed work in the current uncommitted worktree. When completing a task, record the test result, actual commit, and evidence path or run ID. Do not create a commit unless requested. The commit messages below are proposals except for T00.
- Run targeted pytest cases and `uv run poe check` from the repository root. Include regression tests with each change. Application commands such as `train` and `evaluate` are planned under ARC-20.
- Store artifacts under `experiments/<run_id>/`. Keep test data, validation, official trials, and supplemental demos separate. Commit source, tests, and reviewed summaries. Exclude raw logs, checkpoints, and recordings from routine commits.
- Follow the [development](../ai-workflow/development-workflow.md), [testing](../ai-workflow/testing-workflow.md), [evaluation](../ai-workflow/evaluation-workflow.md), and [commit](../ai-workflow/general-workflow.md) guides.

**Current status — T01–T17 code is implemented locally and uncommitted.** `uv run poe check` passes lint, configuration validation, environment preflight, 100 tests, and smoke test. A real two-episode pilot completed 241 environment steps and DQN updates; deterministic tests and synthetic results cover the remaining pipeline. This does not demonstrate policy quality. Terrain frames were manually reviewed and saved under `experiments/pilot-20261216-01/visual_review/`; video overlay review, a frozen model, the official 20 trials, five real clips, and presentation rehearsal remain pending. Do not start the official schedule before a checkpoint is frozen.

## P0 · Foundation

### T00 · Confirm the existing configuration package — complete

- **Acceptance criteria** — Python 3.12, uv, six validated YAML files, independent seed streams, SHA-256 snapshots, and Poe checks are available.
- **Test cases** — Run `uv sync --locked` and `uv run poe check`. The starting revision recorded 58 passing tests plus the original LunarLander smoke check. Repeat malformed YAML and snapshot tests after changes.
- **Existing commit** — `03b9594 feat(config): validate six baseline YAML files and verify run snapshots`

## P1 · Two-zone environment

Covers ENV-01–05, LDG-01–03, REW-01, DEV-06–08, C01–06, R01, R04, and R05.

### T01 · Define episode contracts and the environment factory

**Status — complete locally, not committed.** Added immutable episode contracts, a fresh discrete LunarLander factory, per-instance reset and target RNGs, scheduled-case enforcement, and cleanup when base-environment validation fails. The current project check passes with 100 tests and the smoke check; Box2D emits three dependency deprecation warnings.

- **Acceptance criteria** — Create independent LunarLander-v3 instances with four discrete actions. Define immutable episode context, decision, and result records. Reject unsupported modes and close resources on failure.
- **Test cases** — Interleave two instances. Reset one and verify the other retains its state and RNG sequence. Reject an evaluation reset without a scheduled target. Check cleanup on exceptions.
- **Commit** — `feat(env): add episode contracts and environment factory`

### T02 · Build flat terrain and align markers

**Status — complete locally, not committed.** Rebuilds collision and sky polygons from shared geometry, keeps the base ground edge, provides leg clearance, aligns both markers, and highlights the selected interval. Automated tests cover 100 reset seeds, both assignments, and injected-slope rejection. Both target frames were manually inspected and saved under the pilot's `visual_review/` directory.

- **Acceptance criteria** — Rebuild collision edges and graphics from the same geometry after every reset. Flatten [−0.45, 0.45] plus leg clearance. Highlight the assigned zone and remove misleading central flags.
- **Test cases** — Inspect collision edges across 100 recorded seeds. Verify marker alignment at both centers and save representative frames. Inject a bad slope and verify the check fails.
- **Commit** — `feat(env): build and validate flat two-zone terrain`

### T03 · Assign targets and augment observations

- **Status — implemented and covered by environment/target integration tests.** Assigned targets stay immutable through observation augmentation and scheduled validation.

- **Acceptance criteria** — Draw one 50/50 target per training reset. Accept scheduled cases in evaluation. Preserve the original eight values and append the assigned center at index 8 in a float32 vector of length nine.
- **Test cases** — Force left and right assignments. Replay a separate 20-case fixture twice with identical actions. Verify all components agree through the final observation. Inject a mismatch and reject the transition before replay.
- **Commit** — `feat(env): expose immutable episode targets in observations`

### T04 · Classify landings and apply one adjustment

- **Status — implemented and covered by landing and reward regression tests.**

- **Acceptance criteria** — Implement the [scoring table](conflict.md) once. Crash takes priority. Require sleep, both legs, absolute tilt ≤ 10°, and all three absolute observation velocities ≤ 0.10 for safety. Keep original shaping. Add 200 for success or subtract 100 for a non-crash landing outside the assigned zone, including an unsafe stop.
- **Test cases** — Mirror both sides. Test inclusive float32 boundaries and adjacent outside values, bounce, crash plus sleep, exit, and timeout. A safe opposite-side landing sets safe and wrong-zone flags. An unsafe one sets wrong-zone and counts as other failure. Reject duplicate adjustments.
- **Commit** — `feat(env): centralize landing decisions and one-time reward adjustments`

### T05 · Assemble wrappers and expose environment checks

- **Status — implemented.** The environment preflight is part of `poe check` and runs before training.

- **Acceptance criteria** — Compose target, observation, landing, reward, and validation wrappers in ARC-06 order. Keep TimeLimit inside the landing wrapper. Expose the application check command and block training if prerequisites fail.
- **Test cases** — Exercise valid and invalid actions, NaN observations, inconsistent rewards, and truncation. Verify reset clears the landing guard. Run R01 terrain checks before training.
- **Commit** — `feat(cli): add preflight checks for the wrapped environment`

## P2 · DQN learner

Covers DRL-01–02, DEV-04, C10, R06, and HYP-01–11. Follow the [DQN equations](algorithm.md).

### T06 · Implement the Q-network and action policy

- **Status — implemented and tested:** 9 → 128 → 128 → 4, approved parameter count, exploration schedule, and greedy inference without consuming exploration RNG.

- **Acceptance criteria** — Derive dimensions from wrapped spaces. Validate 9 → 128 → 128 → 4 with ReLU and linear outputs. Initialize an independent frozen target copy. After warm-up decay ε linearly from 1 to 0.05 over 100,000 training steps.
- **Test cases** — Count 18,308 parameters per network. Check batch shapes, independent weights, greedy selection at ε = 0, and training ε at decay start, midpoint (0.525), and end.
- **Commit** — `feat(agent): implement the Q-network and exploration policy`

### T07 · Add replay storage

- **Status — implemented and tested:** CPU ring buffer, distinct sampling, state restore, and length reporting.

- **Acceptance criteria** — Store 100,000 transitions in a CPU ring buffer. Copy observations and retain final observations and both ending flags. Sample 64 distinct indices uniformly using a dedicated generator.
- **Test cases** — Force wraparound in a small buffer. Mutate inputs after insertion. Verify field alignment, insufficient-sample handling, and the next sampled batch after restore.
- **Commit** — `feat(agent): add reproducible uniform replay buffer`

### T08 · Implement DQN updates

- **Status — implemented and tested:** terminal/truncation targets, Smooth L1 updates, clipping, target copies, and finite-value rejection.

- **Acceptance criteria** — After 5,000 warm-up steps, update every four training steps using Adam at 0.0005, γ = 0.99, Smooth L1 with β = 1, and gradient norm clipping at 10. Copy weights every 500 successful updates. Reject non-finite updates.
- **Test cases** — For reward 2 and maximum next Q of 10, expect 2 on termination and 11.9 on truncation alone. Check no target gradients, no copy at update 499, and equality at 500. Fit a fixed batch and verify loss decreases. Inject infinity and verify unchanged weights.
- **Commit** — `feat(agent): train standard DQN with guarded target updates`

## P3 · Training and recovery

Covers DEV-01–04, DEV-08, REP-01–02, C09, C11, R02–03, R08–09, and HYP-12–18.

### T09 · Create experiment directories

- **Status — implemented and tested:** snapshots, checksums, manifest, environment metadata, unique IDs, and verified reopening.

- **Acceptance criteria** — Allocate a unique run ID. Save effective settings, checksums, seed map from master seed 42, code revision, working tree state, dependencies, and hardware details. Reject accidental reuse.
- **Test cases** — Reopen in a clean locked environment. Compare seed streams and settings. Change reward or feature order and reject restoration. Verify switching to evaluation preserves the original snapshot.
- **Commit** — `feat(runs): capture experiment manifests and verified settings`

### T10 · Connect training and monitoring

- **Status — implemented:** training CLI, CSV/TensorBoard, update metrics, rolling six-rate diagnostics, warning/error JSONL, and 100-episode ETA recording. Tests use a deterministic fake environment; no throughput benchmark has been run.

- **Acceptance criteria** — Connect the environment, policy, replay, and learner through the train command. Write CSV, TensorBoard, run logs, and diagnostics. Track original return, adjustment, and total separately. Estimate throughput after 100 episodes.
- **Test cases** — Run past warm-up using test settings. Verify counters, reward sums, and rolling statistics at episodes 99, 100, and 101. Trigger HYP-18 warnings on synthetic windows and verify rewards remain unchanged.
- **Commit** — `feat(training): connect the learner and episode monitoring`

### T11 · Select checkpoints with independent validation

- **Status — implemented and tested:** fixed balanced validation schedule, disjoint official seeds, greedy evaluation, ranking, and early-stop patience. Real-policy validation remains pending.

- **Acceptance criteria** — Every 50 episodes score 20 fixed greedy validation cases, ten per side. Rank by target success, mean return, then earlier checkpoint. After decay, stop after ten checks without one additional success.
- **Test cases** — Reject overlap with official reset seeds. Simulate ties, one extra success, and return-only improvement. The latter cannot reset patience. Confirm validation leaves replay, training RNG streams, and optimizer counters unchanged.
- **Commit** — `feat(training): select the best policy on held-out validation cases`

### T12 · Support recovery and enforce budgets

- **Status — implemented and tested:** atomic latest/best/numbered snapshots, full state restoration, configuration checks, episode/time limits, and stop reasons. Long-run equivalence has not been measured on the real environment.

- **Acceptance criteria** — Save atomic numbered checkpoints every 50 episodes. Maintain separate latest and best files. Restore learner, replay, RNGs, counters, exploration, patience, and elapsed time. Stop at 3,000 training episodes, 90 minutes including validation, or early stopping when enabled, whichever occurs first. Record the reason.
- **Test cases** — Compare resumed and uninterrupted deterministic runs. Simulate time spent validating. Test interrupted writes, corrupted files, and incompatible metadata. Verify resume cannot restart the time budget.
- **Commit** — `feat(training): add resumable checkpoints and training limits`

### T13 · Prove the training path

- **Status — partially verified:** deterministic tests exercise learning updates, validation, checkpoint creation, and episode-boundary resume. A real LunarLander pilot completed two episodes and 241 updates; fresh-process recovery equivalence is still unverified.

- **Acceptance criteria** — Finish a short pilot with separate test settings through an update, validation, checkpoint, and restore. Record settings and runtime separately from the official run.
- **Test cases** — Verify finite loss and changed weights. Load the checkpoint in a fresh process and reproduce greedy actions on fixed inputs. Confirm no official scores were written.
- **Commit** — `test(training): exercise the complete training and recovery path`

## P4 · Evaluation tooling

Covers EVL-01–02, VID-01–02, DEV-05, DEV-09, C05–07, R07, R09–12, and HYP-19. Use fixtures and temporary paths throughout P4.

### T14 · Build the frozen evaluation runner

- **Status — implemented and tested with scheduled fixture episodes:** fixed 20-case schedule, disjoint seeds, frozen policy, result CSV, and single-run protection. No official evaluation has been run.

- **Acceptance criteria** — Generate a reusable shuffled schedule with 20 unique episode IDs, ten left and ten right, and recorded reset seeds disjoint from validation. The evaluate command loads the chosen checkpoint, sets ε = 0, disables gradients, and writes every trial to the EVL-02 CSV.
- **Test cases** — Replay a test schedule twice. Check assignments, reset seeds, final observations, and all outcome flags. Reject duplicate IDs and incompatible checkpoints. Assert no replay insertion, weight updates, or omitted failures.
- **Commit** — `feat(evaluation): run fixed target schedules with frozen policies`

### T15 · Capture and qualify videos

- **Status — implemented and tested with generated fixture clips:** H.264 720p encoding/decoding and demo-quota selection. Actual video overlays require manual review; no policy clips exist yet.

- **Acceptance criteria** — Record H.264 MP4 at 1280 × 720 and native FPS. Preserve aspect ratio, highlight the target, and display the episode ID, side, cumulative reward, and outcome. Select five unique successes with at least two per side. Fill shortfalls with up to 25 separately labeled demo attempts using the same frozen model.
- **Test cases** — Decode through the final frame. Test 3L/2R, 2L/3R, missing right clips, a corrupt file, duplicate IDs, and exhausted attempts. Verify the demo command leaves evaluation rows and metrics unchanged. Save metadata, backups, and the summary.
- **Commit** — `feat(recording): validate landing clips and fill demo shortfalls`

### T16 · Reconcile metrics independently

- **Status — implemented and tested:** independent raw-row checks cover the agreed 15/20 matrix, overlapping flags, six rolling rates, return reconciliation, and report blocking.

- **Acceptance criteria** — Compute REP-01 and REP-02 rolling statistics and EVL-02 results. Verify raw CSV rows independently against reported numbers and matching training events. Block reports on discrepancies. Keep overlapping flags separate from the exclusive outcome matrix.
- **Test cases** — Use a synthetic matrix with rows ordered by assigned left and right and columns ordered safe left, safe right, safe outside, other failure. Rows [8, 1, 0, 1] and [2, 7, 0, 1] must yield 15/20 overall, 80% left, 70% right, and a 10 percentage point gap. Verify N/A for a missing side in training. Inject an incorrect denominator and expect a diagnostic.
- **Commit** — `feat(metrics): verify training and evaluation results from raw records`

### T17 · Export verified evidence

- **Status — implemented and tested on synthetic run data:** CSV consistency gate, rolling return/rate plots, outcome matrix, Markdown, JSON, PNG, and PDF. No real-run report has been generated.

- **Acceptance criteria** — The report command generates reward curves with a trailing 100-episode mean and ±1 population SD, six rolling rates, outcome counts and heatmap, and the evaluation statistics. Save 300 DPI PNG and PDF figures, Markdown summaries, and presentation JSON linked to the run and checkpoint.
- **Test cases** — Check a constant-return fixture has zero SD. Open both plot formats. Recompute mean return, return SD, and episode length. Reject inconsistent run IDs and missing figures. Rehearse the full evaluation-to-report pipeline with test data.
- **Commit** — `feat(reporting): export verified figures and presentation data`

## P5 · Airborne baseline delivery

Covers TEM-01, PRS-01, DEV-10, DRL-02, R02, R09, and R12. The following commits describe reviewed summaries, not generated model files.

### T18 · Train and freeze the baseline

- **Acceptance criteria** — Run the approved airborne configuration after P3 and P4 pass. Record throughput and estimated remaining time at episode 100, or explain any earlier stop. Save the run ID, revision, budget consumed, stop reason, and validation record that selected the frozen model.
- **Test cases** — Compare the run manifest with the approved settings. Restore the best checkpoint and verify the validation ranking. If no valid checkpoint exists, report the blocker and do not consume the official schedule.
- **Commit** — `docs(training): record baseline run and checkpoint selection`

### T19 · Run the official evaluation

- **Acceptance criteria** — Run the frozen checkpoint once on the 20 scheduled cases. Preserve every result, verify both row totals, and select the five clips. Label supplemental demos and disclose any shortfall. Keep additional recordings outside all official statistics.
- **Test cases** — Match each result to its scheduled ID, target, seed, and checkpoint. Verify the two matching cells equal total successes. Confirm plots and selected clips are readable and that overlay results match their source records. Log technical failures rather than replacing poor outcomes.
- **Commit** — `docs(evaluation): publish verified airborne results and video index`

### T20 · Prepare and rehearse the presentation

- **Acceptance criteria** — Update the [README](../README.md), [study guide](algorithm.md), and [presentation](presentation.md) with verified commands and results. Explain target selection, the wrapper chain, Bellman updates, and the difference between safe landing and correct targeting. Show five successes across both zones. Separate limitations and future work from achieved results.
- **Test cases** — Trace every number to its run and CSV. Rehearse the five videos and plots locally. Verify the main talk works without a live demo. State incomplete evidence explicitly.
- **Commit** — `docs(presentation): finalize the airborne project walkthrough`

## P6 · Optional ground takeoff

Covers TEM-02, EXT-B, DEV-11, C08, C12, and R13. This is the optional **Phase 2** in the course-project requirements. P6 is its position in the implementation sequence.

**Entry rule.** Start only if P5 is complete, time remains, and the original 20 trials include at least 14 successes overall and at least six per side. A split of 8/10 and 6/10 qualifies. A split of 9/10 and 5/10 does not. This is an internal planning threshold. Preserve the airborne submission regardless of Phase 2 results.

### T21 · Implement the takeoff state machine

- **Acceptance criteria** — Start upright at x = 0. Suppress sleep-only completion and landing adjustments before launch. Arm landing evaluation after both legs clear the ground and height gain reaches at least 0.10 for five consecutive steps. Keep crash, exit, and time limits active.
- **Test cases** — Test pre-launch sleep, sliding, one leg touching, four steps followed by contact, exactly five qualifying steps, descent, bounce, a crash before launch, and reset. Rerun airborne regression tests.
- **Commit** — `feat(env): support verified ground takeoff for optional runs`

### T22 · Compare start modes

- **Acceptance criteria** — Use a separate ground run and frozen checkpoint. Reuse the official target and seed pairs, record changed settings, and show a successful launch and landing if achieved. Compare success rates, mean return, and mean length while retaining separate denominators.
- **Test cases** — Match both schedules row by row. Check that the airborne artifacts remain unchanged and a ground success always follows confirmed takeoff. Document any failed or incomplete attempt.
- **Commit** — `docs(evaluation): compare ground takeoff with airborne starts`

## Scope after delivery

Keep EXT-A, elevated terrain, additional observation features, alternative rewards, larger networks, Double DQN, dueling networks, and extended evaluations in the [future work register](requirement.md). Revisit risk ratings only after recording the corresponding evidence.
