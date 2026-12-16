import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from dqn_lunar_lander.config import ConfigManager
from dqn_lunar_lander.evaluation.metrics import (
    calculate_evaluation_metrics,
    verify_evaluation_metrics,
    verify_training_rolling_metrics,
)
from dqn_lunar_lander.training.run_directory import RunDirectory


@dataclass(frozen=True, slots=True)
class ReportResult:
    report_directory: Path
    metrics: dict


def generate_report(run_directory: RunDirectory) -> ReportResult:
    run_path = run_directory.path
    config = ConfigManager.restore(run_path)
    training_rows = _read_csv(run_path / "logs" / "episodes.csv")
    rolling_path = run_path / "logs" / "rolling_metrics.csv"
    rolling_rows = _read_csv(rolling_path) if rolling_path.exists() else []
    evaluation_rows = _read_csv(run_path / "evaluation" / "results.csv")
    checkpoints = {row.get("checkpoint") for row in evaluation_rows}
    if len(checkpoints) != 1 or None in checkpoints:
        raise ValueError("evaluation rows do not identify one checkpoint")
    checkpoint_reference = checkpoints.pop()
    checkpoint_hashes = {row.get("checkpoint_sha256") for row in evaluation_rows}
    run_ids = {row.get("run_id") for row in evaluation_rows}
    metrics = calculate_evaluation_metrics(evaluation_rows)
    evaluation_verification = verify_evaluation_metrics(
        evaluation_rows,
        metrics,
        expected_episodes=config.evaluation.episodes,
        expected_per_side=config.evaluation.left_episodes,
    )
    training_verification = verify_training_rolling_metrics(
        training_rows,
        rolling_rows,
        window_size=config.training.rolling_window,
    )
    discrepancies = (
        list(evaluation_verification.discrepancies)
        + list(training_verification.discrepancies)
    )
    if len(checkpoint_hashes) != 1 or None in checkpoint_hashes:
        discrepancies.append("evaluation rows do not share one checkpoint hash")
    if run_ids != {run_directory.run_id}:
        discrepancies.append("evaluation rows do not match the run directory")
    passed = (
        evaluation_verification.passed
        and training_verification.passed
        and len(checkpoint_hashes) == 1
        and None not in checkpoint_hashes
        and run_ids == {run_directory.run_id}
    )
    report_directory = run_path / "reports"
    report_directory.mkdir(parents=True, exist_ok=True)
    consistency_path = report_directory / "consistency.json"
    consistency_path.write_text(
        json.dumps(
            {
                "passed": passed,
                "discrepancies": discrepancies,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if not passed:
        raise ValueError(
            f"evaluation consistency checks failed; see {consistency_path}"
        )

    plots_directory = report_directory / "plots"
    plots_directory.mkdir(parents=True, exist_ok=True)
    _plot_training_returns(training_rows, plots_directory)
    _plot_training_rates(rolling_rows, plots_directory)
    _plot_outcome_matrix(metrics["outcome_matrix"], plots_directory)
    _write_json(report_directory / "metrics.json", metrics)
    _write_markdown(
        report_directory / "evaluation_results.md",
        _evaluation_markdown(metrics),
    )
    _write_markdown(
        report_directory / "experiment_summary.md",
        _summary_markdown(
            run_directory,
            config,
            metrics,
            training_rows,
            checkpoint_reference,
        ),
    )
    _write_markdown(
        report_directory / "hyperparameters.md",
        _hyperparameters_markdown(config.model_dump(mode="json")),
    )
    _write_json(
        report_directory / "presentation_data.json",
        {
            "run_id": run_directory.run_id,
            "checkpoint": checkpoint_reference,
            "metrics": metrics,
            "sources": [
                "logs/episodes.csv",
                "evaluation/results.csv",
                "reports/plots/training_returns.png",
                "reports/plots/training_rates.png",
                "reports/plots/outcome_matrix.png",
            ],
        },
    )
    return ReportResult(report_directory, metrics)


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader)


def _plot_training_returns(rows: list[dict], output: Path) -> None:
    if not rows:
        raise ValueError("training episode log is empty")
    returns = np.asarray([float(row["total_return"]) for row in rows])
    episodes = np.asarray([int(row["episode"]) for row in rows])
    means = np.empty_like(returns)
    deviations = np.empty_like(returns)
    for index in range(len(returns)):
        window = returns[max(0, index - 99) : index + 1]
        means[index] = np.mean(window)
        deviations[index] = np.std(window, ddof=0)

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(episodes, returns, color="#8c959f", alpha=0.45, label="Episode return")
    axis.plot(episodes, means, color="#0969da", label="Trailing 100 mean")
    axis.fill_between(
        episodes,
        means - deviations,
        means + deviations,
        color="#54aeff",
        alpha=0.2,
        label="±1 population SD",
    )
    axis.set(title="Training returns", xlabel="Episode", ylabel="Return")
    axis.legend()
    figure.tight_layout()
    _save_figure(figure, output / "training_returns")
    plt.close(figure)


def _plot_outcome_matrix(matrix: dict, output: Path) -> None:
    labels = ("Safe left", "Safe right", "Safe outside", "Other failure")
    values = np.asarray(
        [
            [matrix[side][outcome] for outcome in ("safe_left", "safe_right", "safe_outside", "other_failure")]
            for side in ("left", "right")
        ]
    )
    figure, axis = plt.subplots(figsize=(8, 3.8))
    image = axis.imshow(values, cmap="Blues", vmin=0)
    axis.set_xticks(range(len(labels)), labels=labels)
    axis.set_yticks((0, 1), labels=("Assigned left", "Assigned right"))
    axis.set_title("Evaluation outcomes by assigned target")
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            axis.text(column, row, str(values[row, column]), ha="center", va="center")
    figure.colorbar(image, ax=axis, label="Episodes")
    figure.tight_layout()
    _save_figure(figure, output / "outcome_matrix")
    plt.close(figure)


def _plot_training_rates(rows: list[dict], output: Path) -> None:
    figure, axis = plt.subplots(figsize=(10, 5))
    rates = (
        ("target_success_rate_pct", "Overall target success"),
        ("left_target_success_rate_pct", "Left-target success"),
        ("right_target_success_rate_pct", "Right-target success"),
        ("safe_landing_rate_pct", "Safe landing"),
        ("wrong_zone_rate_pct", "Wrong-zone landing"),
        ("crash_rate_pct", "Crash"),
    )
    if rows:
        episodes = [int(row["end_episode"]) for row in rows]
        for field, label in rates:
            values = [
                float(row[field]) if row.get(field) not in (None, "") else np.nan
                for row in rows
            ]
            axis.plot(episodes, values, label=label)
        axis.legend(loc="best")
    else:
        axis.text(
            0.5,
            0.5,
            "No complete trailing 100-episode windows",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
    axis.set(
        title="Training outcomes (trailing 100 episodes)",
        xlabel="Episode",
        ylabel="Rate (%)",
        ylim=(0, 100),
    )
    figure.tight_layout()
    _save_figure(figure, output / "training_rates")
    plt.close(figure)


def _save_figure(figure, base_path: Path) -> None:
    figure.savefig(base_path.with_suffix(".png"), dpi=300)
    figure.savefig(base_path.with_suffix(".pdf"))


def _evaluation_markdown(metrics: dict) -> str:
    lines = [
        "# Verified evaluation results",
        "",
        f"- Episodes: {metrics['episodes']}",
        (
            f"- Target successes: {metrics['target_successes']}/{metrics['episodes']} "
            f"({metrics['target_success_rate_pct']:.1f}%)"
        ),
        (
            f"- Success by side: left {metrics['left_target_success_rate_pct']:.1f}%, "
            f"right {metrics['right_target_success_rate_pct']:.1f}%"
        ),
        f"- Absolute side gap: {metrics['target_side_gap_pp']:.1f} percentage points",
        (
            f"- Safe landings: {metrics['safe_landings']} "
            f"({metrics['safe_rate_pct']:.1f}%)"
        ),
        (
            f"- Wrong-zone landings: {metrics['wrong_zone_landings']} "
            f"({metrics['wrong_zone_rate_pct']:.1f}%)"
        ),
        f"- Crashes: {metrics['crashes']} ({metrics['crash_rate_pct']:.1f}%)",
        (
            f"- Return: mean {metrics['mean_return']:.2f}, population SD "
            f"{metrics['return_std']:.2f}"
        ),
        f"- Mean episode length: {metrics['mean_steps']:.1f} steps",
        "",
        "| Assigned target | Safe left | Safe right | Safe outside | Other failure | Total |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for side in ("left", "right"):
        row = metrics["outcome_matrix"][side]
        total = sum(row.values())
        lines.append(
            f"| {side.title()} | {row['safe_left']} | {row['safe_right']} | "
            f"{row['safe_outside']} | {row['other_failure']} | {total} |"
        )
    return "\n".join(lines) + "\n"


def _summary_markdown(
    run: RunDirectory,
    config,
    metrics,
    training_rows,
    checkpoint_reference: str,
) -> str:
    manifest = json.loads((run.path / "manifest.json").read_text(encoding="utf-8"))
    return "\n".join(
        (
            "# Experiment summary",
            "",
            f"- Run ID: `{run.run_id}`",
            f"- Git revision: `{manifest.get('git_revision', 'unknown')}`",
            f"- Checkpoint: `{checkpoint_reference}`",
            f"- Training episodes recorded: {len(training_rows)}",
            f"- Training steps: {manifest.get('training_steps', 'unknown')}",
            f"- Stop reason: {manifest.get('stop_reason', 'unknown')}",
            (
                f"- Training limit: {config.training.max_episodes} episodes or "
                f"{config.training.max_minutes} minutes"
            ),
            f"- Evaluation successes: {metrics['target_successes']}/{metrics['episodes']}",
            "- Limitations: no video review or presentation rehearsal is implied by these generated reports.",
            "",
            "See `evaluation_results.md`, `hyperparameters.md`, and `plots/` for details.",
            "",
        )
    )


def _hyperparameters_markdown(config: dict) -> str:
    lines = ["# Effective configuration", "", "| Setting | Value |", "|---|---|"]

    def append(prefix: str, values: dict) -> None:
        for key, value in values.items():
            name = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                append(name, value)
            else:
                lines.append(f"| `{name}` | `{json.dumps(value, sort_keys=True)}` |")

    append("", config)
    return "\n".join(lines) + "\n"


def _write_json(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_markdown(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
