# dqn-lunar-lander · Requirements workflow

Use this process to turn a project brief or change request into decisions that can be implemented and tested. Keep repository documents in English. Discuss decisions in the user's preferred language.

## 1. Draft the requirements

Read the original brief and [requirement.md](../documents/requirement.md). Separate course obligations, proposed implementation choices, optional work, and future experiments. Preserve the exact meaning of mandatory criteria.

Use one testable requirement per row and a stable three-letter category code. Keep an existing ID when wording or row numbers change.

| No | Req No. | Description |
|---:|---|---|
| 7 | ENV-05 | Append the assigned target center to the eight original observations. |

## 2. Review one decision at a time

Show the review number, requirement ID, current wording, and practical effect. Offer labeled choices when there is a real decision. Explain the trade-offs and recommend one with a reason. Do not turn a fixed course rule into an optional choice.

For example, a review of observation features could offer the following alternatives.

| Choice | Additional inputs | Trade-off |
|---|---|---|
| A | Target x | Nine inputs and a simple baseline |
| B | Target x and y | Ten inputs, useful when target heights vary |
| C | Target x and horizontal displacement | Ten inputs, including a derived distance feature |

Wait for the user's selection before recording a new decision. Accept custom answers and revisions. If the user selects A now and C later, record A in the baseline and C under Future Work with a linked ID such as ENV-05-C. Keep unselected alternatives out of scope. Apply explicit choices already supplied without asking again.

## 3. Review conflicts

Create or update [conflict.md](../documents/conflict.md). Check related requirements for incompatible assumptions, overlapping outcome definitions, unclear thresholds, and differences between training and evaluation.

- Assign a stable ID such as C01 and cite each affected requirement.
- Describe a concrete failure case, alternative resolutions, and an acceptance check.
- Review open issues one at a time using the same choice format. Record the selected behavior in words as well as its letter.
- Distinguish a design decision from an implemented and verified fix.

## 4. Assess risks

Create or update [risk-assessment.md](../documents/risk-assessment.md). Keep links pointed at the corrected filename. For each risk record its ID, affected requirements, failure mode, likelihood, impact, warning signs, mitigation, and verification evidence.

Score likelihood and impact from 1 to 3 and multiply them. Review high risks (6–9) first, followed by medium (3–4) and low (1–2). Use choices for mitigation decisions. Reassess after testing and retain unresolved risks even after a related design decision is approved.

## 5. Check consistency

Update affected requirements, conflicts, risks, README, algorithm notes, and presentation notes together. Verify IDs, links, units, thresholds, and baseline versus future scope. Summarize decisions, remaining questions, and tests still needed. Follow the [general workflow](general-workflow.md) for commits.
