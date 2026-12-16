# dqn-lunar-lander · Agent handoff

**Snapshot 16 December 2026 · Next task T01 · Presentation 18 December 2026**

This is a solo DRL course project. Train a standard DQN to land safely in a randomly assigned left or right zone. The presentation must show that the policy follows the target. Reply to the user in Thai and keep repository documents in English.

## Start here

1. Work from the Git root, the `outputs/` directory in the original workspace. Confirm the current state before editing. A later commit or explicit user instruction may supersede this snapshot.
2. Read [T01 and the implementation sequence](../documents/implementation-plan.md), then [architecture](../documents/architecture.md) ARC-01, ARC-04, ARC-06 and ARC-07. Use [requirements](../documents/requirement.md) and the [scoring table](../documents/conflict.md) for exact behavior. Consult [risks](../documents/risk_assetment.md) for required checks.
3. Run the following from the repository root. Inspect unexpected changes and preserve work already in progress.

```sh
git status --short --branch
git log -3 --oneline
git diff --stat
git diff --cached --stat
uv sync --locked
uv run poe check
```

If the default uv cache is read-only, point `UV_CACHE_DIR` to a writable cache. In the original workspace use `export UV_CACHE_DIR="$PWD/../work/cache"`. Individual Poe tasks are `lint`, `config`, `test`, and `smoke`. Their timestamped output goes to `logs/`. For a focused test use `uv run poe test -q -k config`.

## What exists

- [GitHub repository](https://github.com/thanaphoj-hor/dqn-lunar-lander), branch `main`. Last verified pushed revision at handoff creation was `03b9594`. The local implementation plan, README links, workflow pointer, and this handoff were subsequently drafted. A checkout at that revision alone lacks these files. Check Git status and history before assuming they are committed or available remotely.
- T00 is complete. Python 3.12.x, uv, six [YAML files](../configs/), strict Pydantic schemas, named seed streams, configuration comparison, and SHA-256 snapshot restoration exist. The last verified suite had 58 passing tests including logging and config tests. The smoke test exercises the original eight-input environment.
- T01–T22 were open at handoff. No custom environment, agent, trainer, frozen checkpoint, evaluation results, or final videos existed. The CLI commands in ARC-20 describe planned work. Sample results in tests are fixtures only.
- The user approved the requirements, conflict decisions, risk mitigations, architecture and [19 baseline settings](../documents/hyperparameters.md). Proceed with those decisions. Ask only when a real unresolved choice blocks progress. For a new design decision, present concise A/B/C options with a recommendation.

## First implementation session · T01

- Load settings through `from dqn_lunar_lander.config import ConfigManager` and `ConfigManager.load("configs")`. Reuse `config.training.seed_map()`. Keep the six YAML files as the runtime source of truth.
- Add the first types and factory under `src/dqn_lunar_lander/env/`. Define immutable episode context, decision and result records. Separate run mode from start mode. Construct a fresh discrete LunarLander-v3 instance, RNGs and episode state per call. Start with AIR. Keep GROUND disabled pending T21.
- Support test doubles through constructor injection. Require an assigned case for scheduled resets. Close resources after failures. Keep terrain, observation augmentation and reward logic in their later tasks.
- Add unit and integration tests for four actions, independent instances, resetting one without changing the other, missing scheduled targets, unsupported modes, and cleanup after an exception. Run focused tests and `uv run poe check`. Record evidence before marking T01 complete.
- Suggested commit when authorized: `feat(env): add episode contracts and environment factory`. Continue to T02 within the user's requested scope. Do not restart the design review.

## What comes next

| Tasks | Deliverable | Critical check |
|---|---|---|
| T02–T05 | Flat terrain, target assignment, landing evaluator, five wrappers | Reset rebuilds terrain. Verify collision edges and rendered markers over 100 seeds. Validate every observation before replay. |
| T06–T08 | Q-network, replay and DQN updates | 9 → 128 → 128 → 4. Bootstrap on time-limit truncation alone, never on true termination. |
| T09–T13 | Run manifests, training, validation, resume and pilot | Benchmark 100 episodes. Save every 50. Stop at 1,000 training episodes, 90 minutes including validation and resumed time, or early stopping, whichever comes first. |
| T14–T17 | Frozen evaluator, video, metrics and reports | Exercise the entire pipeline on fixtures before official scoring. Keep validation, official, and demo output separate. |
| T18–T20 | Train, evaluate and deliver airborne baseline | Freeze the validation winner before opening official results. Reconcile CSV, heatmap, plots, five videos and slides. |
| T21–T22 | Optional ground takeoff | Only after baseline delivery, if time remains and C12 passes. Require 14/20 overall and at least 6/10 on each side. EXT-A stays in future work. |

## Rules that are easy to miss

- Targets are fixed at x = ±0.30 with width 0.30. Use inclusive float32 endpoints. Preserve the original eight observations and append target x exactly once. The visual flags must match the physical terrain.
- Prioritize crash detection. Require Box2D sleep before landing classification. Apply +200 once for success or −100 once for a non-crash landing outside the assigned zone, even when unsafe. Preserve original shaping. An unsafe wrong-zone stop is an other failure in the heatmap and still has the wrong-zone flag.
- Validation uses 20 balanced cases every 50 training episodes. Official evaluation uses a different fixed schedule of 20 cases, ten per side, with ε = 0. Never select checkpoints from official results. Collect two successful clips per side plus one either side. Cap extra demo attempts at 25 and exclude all demos from scores.
- Follow [development](development-workflow.md), [testing](testing-workflow.md), [evaluation](evaluation-workflow.md), and [general Git rules](general-workflow.md). For new scope use the [requirements workflow](requirement-workflow.md). Keep logs, credentials, checkpoints and generated videos out of routine commits.
- Commit and push only when requested. Use Conventional Commits. Verify the existing repository-local NTNU identity before committing. The original machine used SSH alias `ntnu-git` over port 443. If host verification fails, check the trusted GitHub key and local SSH configuration. Keep strict host checking enabled.

## Before handing off again

Update this file and the task status in the plan. Record the latest completed task, next task, tests and failures, pending files, last verified remote revision, run IDs, remaining time budget, and any unresolved decision. If a run is active, record how to inspect or resume it without starting a duplicate.
