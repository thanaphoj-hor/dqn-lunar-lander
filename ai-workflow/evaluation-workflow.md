# dqn-lunar-lander · Evaluation workflow

Use this protocol once the evaluation entry point and trained checkpoint exist. Follow [EVL-01, EVL-02, and DEV-09](../requirement.md) and the [approved scoring rules](../conflict.md).

## 1. Freeze the experiment

Select the checkpoint before inspecting final evaluation results. Record its run ID and restore the saved configuration. Validate feature order and layer sizes. Disable learning and set ε = 0.

## 2. Run the scheduled trials

Generate `evaluation_schedule.csv` once per evaluation set from a recorded seed. Shuffle ten left and ten right targets and save `episode_id`, `target_side`, and `reset_seed`. Reuse the same pairs across models.

Run each scheduled episode once. Verify observation index 8 matches the assigned side throughout. Preserve all failures. If a technical error invalidates the run, document it and retain the original records separately.

## 3. Reconcile results

- Save one CSV row per scheduled ID with target, reset seed, exclusive outcome, success, safe landing, wrong zone, crash, episode return, and step count.
- Verify 20 unique IDs and ten per side. Build the heatmap from safe left, safe right, safe outside both zones, and other failure. Each row totals ten. The two correct-side cells must sum to all successes.
- Report successes out of 20 and out of ten per side, the absolute gap in percentage points, mean and standard deviation of returns, and mean steps. Compute safe, wrong-zone, and crash rates independently over 20 trials.
- Check that original return plus landing adjustment equals total return. Keep training curves separate from frozen-policy metrics.

## 4. Prepare evidence

Export the count table and heatmap. Save plots as 300 DPI PNG and PDF. Select five successful clips with at least two per side. Fill shortfalls using the same frozen policy with separate demo IDs. Exclude extra recordings from the evaluation CSV, metrics, and heatmap. Report any remaining shortfall.

Update the [presentation](../presentation.md) and [README](../README.md) with measured results. Apply C12 only when deciding whether to attempt optional ground takeoff. Preserve the airborne results for comparison.
