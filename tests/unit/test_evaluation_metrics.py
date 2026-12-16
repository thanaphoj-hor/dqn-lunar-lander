import pytest

from dqn_lunar_lander.evaluation.metrics import (
    calculate_evaluation_metrics,
    verify_evaluation_metrics,
    verify_training_rolling_metrics,
)


@pytest.fixture
def balanced_results():
    rows = []
    outcome_counts = {
        "left": {"safe_left": 8, "safe_right": 1, "safe_outside": 0, "other_failure": 1},
        "right": {"safe_left": 2, "safe_right": 7, "safe_outside": 0, "other_failure": 1},
    }
    for side, outcomes in outcome_counts.items():
        for outcome, count in outcomes.items():
            for _ in range(count):
                success = outcome == f"safe_{side}"
                adjustment = 200 if success else 0
                rows.append(
                    {
                        "episode_id": f"episode-{len(rows):02d}",
                        "target_side": side,
                        "outcome": outcome,
                        "target_success": success,
                        "safe_landing": outcome.startswith("safe_"),
                        "wrong_zone_landing": (
                            outcome.startswith("safe_") and not success
                        ),
                        "crash": False,
                        "base_return": -10.0,
                        "reward_adjustment": adjustment,
                        "total_return": -10.0 + adjustment,
                        "steps": 100 + len(rows),
                    }
                )
    return rows


def test_evaluation_metrics_match_independent_reconciliation(balanced_results):
    metrics = calculate_evaluation_metrics(balanced_results)

    assert metrics["episodes"] == 20
    assert metrics["target_successes"] == 15
    assert metrics["target_success_rate_pct"] == 75
    assert metrics["left_target_success_rate_pct"] == 80
    assert metrics["right_target_success_rate_pct"] == 70
    assert metrics["target_side_gap_pp"] == 10
    assert metrics["safe_rate_pct"] == 90
    assert metrics["outcome_matrix"]["left"] == {
        "safe_left": 8,
        "safe_right": 1,
        "safe_outside": 0,
        "other_failure": 1,
    }
    verification = verify_evaluation_metrics(balanced_results, metrics)
    assert verification.passed
    assert not verification.discrepancies


def test_verifier_rejects_incorrect_denominator_and_return(balanced_results):
    metrics = calculate_evaluation_metrics(balanced_results)
    metrics["target_success_rate_pct"] = 100
    balanced_results[0]["total_return"] += 1

    verification = verify_evaluation_metrics(balanced_results, metrics)
    assert not verification.passed
    assert "target_success_rate_pct does not match raw rows" in verification.discrepancies
    assert "episode-00: return does not reconcile" in verification.discrepancies


def test_training_rolling_verifier_checks_six_rates_and_missing_side_is_na():
    rows = [
        {
            "episode": str(index + 1),
            "target_side": "left" if index % 2 == 0 else "right",
            "target_success": index % 4 == 0,
            "safe_landing": index % 3 != 0,
            "wrong_zone_landing": index % 5 == 0,
            "crash": index % 7 == 0,
        }
        for index in range(100)
    ]
    rolling = {
        "start_episode": "1",
        "end_episode": "100",
        "episodes": "100",
        "target_success_rate_pct": "25",
        "left_target_success_rate_pct": "50",
        "right_target_success_rate_pct": "0",
        "safe_landing_rate_pct": "66",
        "wrong_zone_rate_pct": "20",
        "crash_rate_pct": "15",
    }

    verification = verify_training_rolling_metrics(rows, [rolling])

    assert verification.passed
    missing_side_rows = [dict(row, target_side="left") for row in rows]
    missing_side = dict(rolling, right_target_success_rate_pct="")
    verification = verify_training_rolling_metrics(
        missing_side_rows,
        [missing_side],
    )
    assert not verification.passed
    assert "left_target_success_rate_pct does not match raw episode rows" in verification.discrepancies
    assert "right_target_success_rate_pct should be N/A" not in verification.discrepancies


def test_shaping_reconciliation(balanced_results):
    row = balanced_results[0]
    row["shaping_return"] = 12.5
    row["total_return"] += 12.5
    metrics = calculate_evaluation_metrics(balanced_results)
    assert verify_evaluation_metrics(balanced_results, metrics).passed
    row["shaping_return"] = 0
    assert not verify_evaluation_metrics(balanced_results, metrics).passed
