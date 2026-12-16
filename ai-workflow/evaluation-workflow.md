# dqn-lunar-lander · Evaluation workflow

The evaluation, reporting, and recording entry points are implemented. Use this protocol after selecting a frozen checkpoint; the historical run artifacts are not included in this checkout. Follow [EVL-01, EVL-02, and DEV-09](../documents/requirement.md) and the [approved scoring rules](../documents/conflict.md).

## 1. Freeze the experiment

Compare candidate checkpoints on the same recorded validation seeds using a predefined metric. Verify that validation and official reset seeds do not overlap. Save the validation scores separately and freeze the selected checkpoint before running the 20 official trials. Never use official results to tune or reselect the checkpoint. Record its run ID and restore the saved configuration. Validate feature order and layer sizes. Disable learning and set ε = 0.

## 2. Run the scheduled trials

Generate `evaluation_schedule.csv` once per evaluation set from a recorded seed. Shuffle ten left and ten right targets and save `episode_id`, `target_side`, and `reset_seed`. Reuse the same pairs across models.

Run each scheduled episode once. Verify observation index 8 matches the assigned target throughout. Preserve all failures. If a technical error invalidates the run, document it and retain the original records separately.

## 3. Reconcile results

- Save one CSV row per scheduled ID with target, reset seed, exclusive outcome, success, safe landing, wrong zone, crash, episode return, and step count.
- Verify 20 unique IDs and ten per side. Build the heatmap from safe left, safe right, safe outside both zones, and other failure. Each row totals ten. The two correct-side cells must sum to all successes.
- Report successes out of 20 and out of ten per side, the absolute gap in percentage points, mean and standard deviation of returns, and mean steps. Compute safe, wrong-zone, and crash rates independently over 20 trials.
- Check that original return plus shaping correction and landing adjustment equals total return. Treat a missing shaping column in legacy results as zero. Keep training curves separate from frozen-policy metrics.

## 4. Prepare evidence

Export the count table and heatmap. Save plots as 300 DPI PNG and PDF. Select five successful clips with at least two per side. Fill shortfalls using the same frozen policy with separate demo IDs. Exclude extra recordings from the evaluation CSV, metrics, and heatmap. Report any remaining shortfall.

Update the [presentation](../documents/presentation.md) and [README](../README.md) with measured results. Apply C12 only when deciding whether to attempt optional ground takeoff. Preserve the airborne results for comparison.

## R07 recording quota

1. Record the 20 scheduled trials under `videos/evaluation/`. Verify each MP4 decodes through the final frame at 1280 × 720 and native frame rate. Match the result and assigned side to the episode record. Count only distinct successful episodes with valid clips.
2. Automatically check for at least two left successes, two right successes, and five total. If needed, record demos under `videos/extra/` with separate IDs, the same frozen checkpoint, and ε = 0. Target the missing side first. Either side may fill the fifth slot.
3. Stop when the quota is met or the configured extra-attempt limit is reached. Count failures and invalid recordings toward the limit. The [HYP-19 baseline](../documents/hyperparameters.md) permits at most 25 additional attempts in total. Never add demos to the 20 evaluation results.
4. Copy the selected clips into `videos/selected/`. Preserve originals and unused successes as backups. Write `videos/metadata.csv` with source, episode or demo ID, seed, checkpoint, side, outcome, path, validation result, and selection status.
5. Automatically generate `videos/recording_summary.json` with counts by side and source, extra attempts, rejected files, selected IDs, and any shortfall. Verify overlays and playback before presenting.

## R10 metric consistency

Before generating plots or final reports, use one shared calculator for the training and evaluation metrics. Independently recompute them from raw episode records without calling that calculator. Keep validation, official trials, and supplemental demos separate.

Compare counts, denominators, rolling windows, and heatmap cells. Match training CSV and TensorBoard metrics by run, episode, and metric. Require exact counts and matching N/A states. Document numerical tolerances for floating-point values. Automatically write a consistency report with expected and observed values for discrepancies. On failure, preserve raw data and diagnostics, block final plots and reports, and rerun checks after correction.

## R12 report generation

After R10 passes, automatically generate the following files under `experiments/<run_id>/reports/` using the manifest, saved configuration, checkpoint metadata, verified evaluation CSV, and plots from that run.

| Output | Content |
|---|---|
| experiment_summary.md | Run ID, code revision, checkpoint, algorithm, training budget, results, and limitations |
| hyperparameters.md | Markdown table of effective settings with configuration references |
| evaluation_results.md | Markdown tables of verified counts, denominators, rates, reward statistics, and outcome breakdown |
| presentation_data.json | Run ID, checkpoint reference, numeric results, units, and source paths for slides |
| plots/ | Verified figures used in the report |

Use one set of verified values for all exports. Link each table and figure to its source. Update the README and presentation notes from these artifacts, label future work separately, and manually review claims before presenting.
