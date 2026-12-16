# dqn-lunar-lander · Presentation outline

December 18, 2026 · [PRS-01](requirement.md)

## B — Baseline presentation

Use this sequence for the main talk. Take any new figures from the evaluated run's verified artifacts. The documented historical run completed 3,000 episodes and 922,005 training steps, recorded 46 target successes during training, and achieved 1/20 target successes in official evaluation (1/10 left, 0/10 right). Its run artifacts are not in this checkout; label these as historical results.

| Slide | What to show | Speaking point |
|---|---|---|
| 1. Problem | A lander between two zones | Can the agent follow the assigned target even when it can land safely elsewhere? |
| 2. Environment | Left [−0.45, −0.15] and right [0.15, 0.45] | Each training episode assigns one side with equal probability. Both zones share one flat surface. The center is outside both zones. |
| 3. System architecture | Environment → wrappers → nine observations → DQN → four action values → action | Separate wrappers handle target selection, observations, landing checks, and reward. The ninth input is the assigned center. |
| 4. DQN | Online network, replay buffer, and target network | Replay mixes past transitions. A separate target network stabilizes learning. Explain how exploration decreases. |
| 5. Reward and success | Original reward plus 200 for success or minus 100 for a non-crash wrong-zone landing even when unsafe | Check rest, both legs, upright posture, speed limits, and center position. A safe landing can still miss the goal. |
| 6. Training setup | Actual layer sizes, optimizer, learning rate, discount, replay size, batch size, target update interval, exploration schedule, seeds, and training budget | Use the configuration saved with the evaluated checkpoint. |
| 7. Training results | Historical baseline: 46 target successes in 3,000 episodes; show verified returns and rolling rates only when the run artifacts are available | Use 100-episode windows. Did correct landings improve alongside reward? |
| 8. Evaluation | Historical baseline: 1/20 overall, 1/10 left, and 0/10 right; add verified reward and outcome statistics from the matching run artifacts | Explain the fixed seed and greedy policy. Each success changes the overall rate by five percentage points. |
| 9. Video evidence | Five successful clips, two left, two right, and one either side, if the verified clips are available | Point out the highlighted target, episode ID, cumulative return, and final outcome. Use evaluation clips first. Identify any supplemental demonstrations by their demo IDs. Only the original 20 trials determine the rate. |
| 10. Challenges and limitations | Compare safe landings with correct landings and inspect failures | Discuss whether the original center-based reward may compete with the target bonus. Distinguish hypotheses from observed failures. |
| 11. Future work | Controlled comparisons of `target_relative`, `relative_x`, Double DQN, and Extra B ground takeoff; then optional `target_y`, dueling/wider networks | Change one factor at a time and reuse the same evaluation cases. See [future work](future-work.md). |

### Optional ground takeoff comparison (DEV-11)

Treat the C12 thresholds as internal planning criteria, separate from course grading. Extra B is implemented as an opt-in mode; if the planning criteria are met and a controlled run succeeds, show a ground takeoff clip after slide 9. Compare airborne and ground starts side by side using the same 20 target and seed pairs. Report overall and per-side success rates, mean return, and mean episode length. Identify any differences in training budget or reward settings that affect interpretation.

## C — Optional backup for questions or extra time

Use these notes alongside [the DQN study guide](algorithm.md). The main talk is complete without a live run.

### Equations

Let x be the lander center and g the assigned center. The horizontal check is |x − g| ≤ 0.15. Apply the physical checks in LDG-01 as well.

```text
r = r_Gym + 200 I(success) − 100 I(non-crash wrong-zone landing)
y = r + γ (1 − I(terminated)) max_a′ Q_target(s′, a′)
δ = Q_online(s, a) − y
L = mean over the minibatch of SmoothL1(δ)
```

I is 1 when its condition holds and 0 otherwise. Apply landing adjustments once. The baseline uses Smooth L1 loss and Adam. For a threshold of 1, it equals 0.5δ² when |δ| < 1 and |δ| − 0.5 otherwise.

**Worked example.** With r = 2, γ = 0.99, and maximum next Q = 10, a continuing transition has target 11.9. A terminal transition has target 2. A time limit alone still permits bootstrapping from the final observation.

### Training pseudocode

```text
initialize online network, copy weights to target, create replay buffer
for each training episode:
    s = reset wrapped environment with a random assigned side
    repeat:
        choose random action with probability ε, otherwise argmax Q_online(s)
        next_s, r, terminated, truncated, info = step(action)
        store (s, action, r, next_s, terminated, truncated) in replay
        accumulate episode return
        when replay is ready and an update is due:
            sample a minibatch
            compute y with the frozen target network without gradients
            minimize L by updating the online network
        copy online weights to target at the configured interval
        update ε according to schedule
        s = next_s
    until terminated or truncated
    log return, assigned side, and outcome
```

### Live demo rehearsal

**Current status.** The application and evaluation path are implemented, but the historical checkpoint and video files are not included in this checkout. `uv run --locked python smoke_test.py` checks the base environment only; it does not demonstrate a trained agent or reproduce the historical evaluation.

1. Train or obtain a run, then record its run ID, code revision, config snapshot, checkpoint, and two evaluation seed/target pairs in these notes.
2. Rehearse one left and one right example from the frozen checkpoint. Set ε to zero and verify that each overlay matches the logged target and result.
3. Before each run, point out the assigned zone. After landing, compare the observed result with the corresponding CSV row. Explain any failed attempt.
4. If the live run is unavailable, use the five recorded clips from slide 9 and identify them as recordings. Keep the full evaluation table visible for questions.
