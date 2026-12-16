import csv
import json
from pathlib import Path

import pytest

from dqn_lunar_lander.config import ConfigManager
from dqn_lunar_lander.reporting import generate_report
from dqn_lunar_lander.training import RunDirectory

ROOT = Path(__file__).resolve().parents[2]


def _write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _make_run(tmp_path):
    config = ConfigManager.load(ROOT / "configs")
    run = RunDirectory.create(config, root=tmp_path, run_id="report-001")
    episodes_path = run.path / "logs" / "episodes.csv"
    episodes_path.parent.mkdir(exist_ok=True)
    _write_rows(
        episodes_path,
        [
            {"episode": 1, "total_return": -10},
            {"episode": 2, "total_return": 5},
            {"episode": 3, "total_return": 20},
        ],
    )
    outcome_counts = {
        "left": {"safe_left": 8, "safe_right": 1, "safe_outside": 0, "other_failure": 1},
        "right": {"safe_left": 2, "safe_right": 7, "safe_outside": 0, "other_failure": 1},
    }
    results = []
    for side, outcomes in outcome_counts.items():
        for outcome, count in outcomes.items():
            for _ in range(count):
                success = outcome == f"safe_{side}"
                adjustment = 200 if success else 0
                results.append(
                    {
                        "episode_id": f"evaluation-{len(results):03d}",
                        "target_side": side,
                        "outcome": outcome,
                        "target_success": success,
                        "safe_landing": outcome.startswith("safe_"),
                        "wrong_zone_landing": (
                            outcome.startswith("safe_") and not success
                        ),
                        "crash": False,
                        "base_return": -10,
                        "reward_adjustment": adjustment,
                        "total_return": -10 + adjustment,
                        "steps": 120,
                        "run_id": "report-001",
                        "checkpoint": "checkpoints/best.pt",
                        "checkpoint_sha256": "a" * 64,
                    }
                )
    results_path = run.path / "evaluation" / "results.csv"
    results_path.parent.mkdir()
    _write_rows(results_path, results)
    return run


def test_report_requires_consistency_and_exports_figures_and_summaries(tmp_path):
    run = _make_run(tmp_path)
    result = generate_report(run)

    assert result.metrics["target_successes"] == 15
    assert json.loads(
        (result.report_directory / "consistency.json").read_text()
    )["passed"]
    for name in (
        "experiment_summary.md",
        "evaluation_results.md",
        "hyperparameters.md",
        "metrics.json",
        "presentation_data.json",
        "plots/training_returns.png",
        "plots/training_returns.pdf",
        "plots/training_rates.png",
        "plots/training_rates.pdf",
        "plots/outcome_matrix.png",
        "plots/outcome_matrix.pdf",
    ):
        assert (result.report_directory / name).is_file()
    presentation = json.loads(
        (result.report_directory / "presentation_data.json").read_text()
    )
    assert presentation["checkpoint"] == "checkpoints/best.pt"


def test_report_blocks_inconsistent_raw_rows(tmp_path):
    run = _make_run(tmp_path)
    path = run.path / "evaluation" / "results.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[0]["total_return"] = "999"
    _write_rows(path, rows)

    with pytest.raises(ValueError, match="consistency checks failed"):
        generate_report(run)
    report = json.loads(
        (run.path / "reports" / "consistency.json").read_text()
    )
    assert not report["passed"]
