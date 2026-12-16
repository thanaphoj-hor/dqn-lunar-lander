from collections import defaultdict
from dataclasses import dataclass

import numpy as np

_OUTCOMES = ("safe_left", "safe_right", "safe_outside", "other_failure")
_ROLLING_FIELDS = (
    "target_success_rate_pct",
    "left_target_success_rate_pct",
    "right_target_success_rate_pct",
    "safe_landing_rate_pct",
    "wrong_zone_rate_pct",
    "crash_rate_pct",
)


@dataclass(frozen=True, slots=True)
class VerificationResult:
    passed: bool
    discrepancies: tuple[str, ...]


def calculate_evaluation_metrics(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("evaluation results are empty")
    matrix = {
        side: {outcome: 0 for outcome in _OUTCOMES}
        for side in ("left", "right")
    }
    returns = []
    steps = []
    side_successes = defaultdict(int)
    side_counts = defaultdict(int)
    safe = wrong_zone = crashes = successes = 0
    for row in rows:
        side = row["target_side"]
        outcome = row["outcome"]
        if side not in matrix or outcome not in _OUTCOMES:
            raise ValueError("evaluation row has an unknown side or outcome")
        matrix[side][outcome] += 1
        is_success = parse_flag(row["target_success"])
        side_counts[side] += 1
        side_successes[side] += int(is_success)
        successes += int(is_success)
        safe += int(parse_flag(row["safe_landing"]))
        wrong_zone += int(parse_flag(row["wrong_zone_landing"]))
        crashes += int(parse_flag(row["crash"]))
        returns.append(float(row["total_return"]))
        steps.append(int(row["steps"]))

    total = len(rows)
    side_rates = {
        side: 100 * side_successes[side] / side_counts[side]
        if side_counts[side]
        else None
        for side in ("left", "right")
    }
    return {
        "episodes": total,
        "target_successes": successes,
        "target_success_rate_pct": 100 * successes / total,
        "left_target_success_rate_pct": side_rates["left"],
        "right_target_success_rate_pct": side_rates["right"],
        "target_side_gap_pp": (
            abs(side_rates["left"] - side_rates["right"])
            if side_rates["left"] is not None and side_rates["right"] is not None
            else None
        ),
        "safe_landings": safe,
        "safe_rate_pct": 100 * safe / total,
        "wrong_zone_landings": wrong_zone,
        "wrong_zone_rate_pct": 100 * wrong_zone / total,
        "crashes": crashes,
        "crash_rate_pct": 100 * crashes / total,
        "mean_return": float(np.mean(returns)),
        "return_std": float(np.std(returns, ddof=0)),
        "mean_steps": float(np.mean(steps)),
        "outcome_matrix": matrix,
        "side_counts": dict(side_counts),
    }


def verify_evaluation_metrics(
    rows: list[dict],
    calculated: dict,
    *,
    expected_episodes: int = 20,
    expected_per_side: int = 10,
) -> VerificationResult:
    discrepancies = []
    identifiers = [row.get("episode_id") for row in rows]
    if len(set(identifiers)) != len(identifiers):
        discrepancies.append("episode IDs are not unique")
    if len(rows) != expected_episodes:
        discrepancies.append(
            f"expected {expected_episodes} rows, observed {len(rows)}"
        )

    observed, matrix, counts = _reconcile_evaluation_rows(rows, discrepancies)
    discrepancies.extend(
        _evaluation_count_discrepancies(
            len(rows), matrix, counts["side"], counts["successes"], expected_per_side
        )
    )
    discrepancies.extend(_calculated_metric_discrepancies(calculated, observed))
    return VerificationResult(not discrepancies, tuple(discrepancies))


def _reconcile_evaluation_rows(
    rows: list[dict],
    discrepancies: list[str],
) -> tuple[dict, dict, dict]:
    matrix = {
        side: {outcome: 0 for outcome in _OUTCOMES}
        for side in ("left", "right")
    }
    side_successes = {"left": 0, "right": 0}
    side_counts = {"left": 0, "right": 0}
    counts = {"successes": 0, "safe": 0, "wrong": 0, "crashes": 0}
    returns, lengths = [], []
    for row in rows:
        values = _evaluation_row_values(row, discrepancies)
        if values is None:
            continue
        side, outcome, success, safe, wrong, crash, total_return, steps = values
        matrix[side][outcome] += 1
        side_counts[side] += 1
        side_successes[side] += int(success)
        counts["successes"] += int(success)
        counts["safe"] += int(safe)
        counts["wrong"] += int(wrong)
        counts["crashes"] += int(crash)
        returns.append(total_return)
        lengths.append(steps)

    observed = _observed_evaluation_metrics(
        len(rows), matrix, side_successes, side_counts, counts, returns, lengths
    )
    return observed, matrix, {"side": side_counts, "successes": counts["successes"]}


def _evaluation_row_values(
    row: dict,
    discrepancies: list[str],
) -> tuple[str, str, bool, bool, bool, bool, float, int] | None:
    side = row.get("target_side")
    outcome = row.get("outcome")
    if side not in ("left", "right"):
        discrepancies.append(f"unknown target side: {side!r}")
        return None
    if outcome not in _OUTCOMES:
        discrepancies.append(f"unknown outcome: {outcome!r}")
        return None

    success = parse_flag(row["target_success"])
    safe = parse_flag(row["safe_landing"])
    wrong = parse_flag(row["wrong_zone_landing"])
    crash = parse_flag(row["crash"])
    base_return = float(row["base_return"])
    adjustment = float(row["reward_adjustment"])
    total_return = float(row["total_return"])
    episode_id = row.get("episode_id")
    if not np.isclose(base_return + float(row.get("shaping_return", 0)) + adjustment, total_return, rtol=0, atol=1e-6):
        discrepancies.append(f"{episode_id}: return does not reconcile")
    if success != (outcome == f"safe_{side}"):
        discrepancies.append(
            f"{episode_id}: success flag disagrees with assigned-zone outcome"
        )
    if safe != outcome.startswith("safe_"):
        discrepancies.append(f"{episode_id}: safe flag disagrees with outcome")
    return side, outcome, success, safe, wrong, crash, total_return, int(row["steps"])


def _evaluation_count_discrepancies(
    row_count: int,
    matrix: dict,
    side_counts: dict[str, int],
    successes: int,
    expected_per_side: int,
) -> list[str]:
    discrepancies = []
    for side in ("left", "right"):
        if side_counts[side] != expected_per_side:
            discrepancies.append(
                f"{side} assignments expected {expected_per_side}, observed {side_counts[side]}"
            )
    matching_cells = matrix["left"]["safe_left"] + matrix["right"]["safe_right"]
    if matching_cells != successes:
        discrepancies.append("matching-side outcome cells do not equal successes")
    matrix_total = sum(sum(values.values()) for values in matrix.values())
    if matrix_total != row_count:
        discrepancies.append("outcome matrix does not reconcile to row count")
    return discrepancies


def _observed_evaluation_metrics(
    total: int,
    matrix: dict,
    side_successes: dict[str, int],
    side_counts: dict[str, int],
    counts: dict[str, int],
    returns: list[float],
    lengths: list[int],
) -> dict:
    side_rates = {
        side: 100 * side_successes[side] / side_counts[side]
        if side_counts[side]
        else None
        for side in ("left", "right")
    }
    return {
        "episodes": total,
        "target_successes": counts["successes"],
        "safe_landings": counts["safe"],
        "wrong_zone_landings": counts["wrong"],
        "crashes": counts["crashes"],
        "outcome_matrix": matrix,
        "side_counts": side_counts,
        "mean_return": float(np.mean(returns)) if returns else None,
        "return_std": float(np.std(returns, ddof=0)) if returns else None,
        "mean_steps": float(np.mean(lengths)) if lengths else None,
        "target_success_rate_pct": 100 * counts["successes"] / total if total else None,
        "safe_rate_pct": 100 * counts["safe"] / total if total else None,
        "wrong_zone_rate_pct": 100 * counts["wrong"] / total if total else None,
        "crash_rate_pct": 100 * counts["crashes"] / total if total else None,
        "left_target_success_rate_pct": side_rates["left"],
        "right_target_success_rate_pct": side_rates["right"],
        "target_side_gap_pp": (
            abs(side_rates["left"] - side_rates["right"])
            if side_rates["left"] is not None and side_rates["right"] is not None
            else None
        ),
    }


def _calculated_metric_discrepancies(calculated: dict, observed: dict) -> list[str]:
    discrepancies = []
    for key, value in observed.items():
        if key not in calculated:
            discrepancies.append(f"calculator omitted {key}")
        elif isinstance(value, dict):
            if calculated[key] != value:
                discrepancies.append(f"{key} does not match raw rows")
        elif value is None:
            if calculated[key] is not None:
                discrepancies.append(f"{key} should be N/A")
        elif isinstance(value, (int, float)) and not np.isclose(
            calculated[key], value, rtol=0, atol=1e-9
        ):
            discrepancies.append(f"{key} does not match raw rows")
    return discrepancies


def verify_training_rolling_metrics(
    episode_rows: list[dict],
    rolling_rows: list[dict],
    *,
    window_size: int = 100,
) -> VerificationResult:
    expected = [
        _rolling_window_metrics(
            episode_rows[index - window_size + 1 : index + 1],
            window_size,
        )
        for index in range(window_size - 1, len(episode_rows))
    ]
    discrepancies = []
    if len(expected) != len(rolling_rows):
        discrepancies.append(
            f"expected {len(expected)} rolling windows, observed {len(rolling_rows)}"
        )
    for expected_row, actual_row in zip(expected, rolling_rows, strict=False):
        discrepancies.extend(
            _rolling_row_discrepancies(expected_row, actual_row, window_size)
        )
    return VerificationResult(not discrepancies, tuple(discrepancies))


def _rolling_window_metrics(window: list[dict], window_size: int) -> dict:
    left = [row for row in window if row["target_side"] == "left"]
    right = [row for row in window if row["target_side"] == "right"]
    success_count = sum(parse_flag(row["target_success"]) for row in window)
    safe_count = sum(parse_flag(row["safe_landing"]) for row in window)
    return {
        "start_episode": int(window[0]["episode"]),
        "end_episode": int(window[-1]["episode"]),
        "episodes": len(window),
        "target_success_rate_pct": 100 * success_count / window_size,
        "left_target_success_rate_pct": _success_rate(left),
        "right_target_success_rate_pct": _success_rate(right),
        "safe_landing_rate_pct": 100 * safe_count / window_size,
        "wrong_zone_rate_pct": (
            100
            * sum(parse_flag(row["wrong_zone_landing"]) for row in window)
            / window_size
        ),
        "crash_rate_pct": (
            100 * sum(parse_flag(row["crash"]) for row in window) / window_size
        ),
    }


def _success_rate(rows: list[dict]) -> float | None:
    if not rows:
        return None
    return 100 * sum(parse_flag(row["target_success"]) for row in rows) / len(rows)


def _rolling_row_discrepancies(
    expected: dict,
    actual: dict,
    window_size: int,
) -> list[str]:
    discrepancies = []
    if int(actual["start_episode"]) != expected["start_episode"]:
        discrepancies.append("rolling window start does not match")
    if int(actual["end_episode"]) != expected["end_episode"]:
        discrepancies.append("rolling window episode boundary does not match")
    if int(actual["episodes"]) != window_size:
        discrepancies.append("rolling window size does not match")
    discrepancies.extend(_rolling_field_discrepancies(expected, actual))
    return discrepancies


def _rolling_field_discrepancies(expected: dict, actual: dict) -> list[str]:
    discrepancies = []
    for field in _ROLLING_FIELDS:
        value = actual.get(field)
        actual_value = None if value in (None, "") else float(value)
        expected_value = expected[field]
        if expected_value is None and actual_value is not None:
            discrepancies.append(f"{field} should be N/A")
        elif expected_value is not None and (
            actual_value is None
            or not np.isclose(actual_value, expected_value, rtol=0, atol=1e-9)
        ):
            discrepancies.append(f"{field} does not match raw episode rows")
    return discrepancies


def parse_flag(value) -> bool:
    if isinstance(value, bool):
        return value
    if value in ("True", "true", "1", 1):
        return True
    if value in ("False", "false", "0", 0):
        return False
    raise ValueError(f"invalid boolean value: {value!r}")
