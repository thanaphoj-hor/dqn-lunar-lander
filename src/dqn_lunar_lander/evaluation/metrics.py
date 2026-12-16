from collections import defaultdict
from dataclasses import dataclass

import numpy as np

_OUTCOMES = ("safe_left", "safe_right", "safe_outside", "other_failure")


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
        is_success = _boolean(row["target_success"])
        side_counts[side] += 1
        side_successes[side] += int(is_success)
        successes += int(is_success)
        safe += int(_boolean(row["safe_landing"]))
        wrong_zone += int(_boolean(row["wrong_zone_landing"]))
        crashes += int(_boolean(row["crash"]))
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

    matrix = {
        side: {outcome: 0 for outcome in _OUTCOMES}
        for side in ("left", "right")
    }
    successes = safe = wrong = crashes = 0
    sums = []
    lengths = []
    side_successes = {"left": 0, "right": 0}
    side_counts = {"left": 0, "right": 0}
    for row in rows:
        side = row.get("target_side")
        outcome = row.get("outcome")
        if side not in side_counts:
            discrepancies.append(f"unknown target side: {side!r}")
            continue
        if outcome not in matrix[side]:
            discrepancies.append(f"unknown outcome: {outcome!r}")
            continue
        matrix[side][outcome] += 1
        side_counts[side] += 1
        success = _boolean(row["target_success"])
        safe_flag = _boolean(row["safe_landing"])
        wrong_flag = _boolean(row["wrong_zone_landing"])
        crash_flag = _boolean(row["crash"])
        successes += int(success)
        side_successes[side] += int(success)
        safe += int(safe_flag)
        wrong += int(wrong_flag)
        crashes += int(crash_flag)
        base_return = float(row["base_return"])
        adjustment = float(row["reward_adjustment"])
        total_return = float(row["total_return"])
        if not np.isclose(base_return + adjustment, total_return, rtol=0, atol=1e-6):
            discrepancies.append(
                f"{row.get('episode_id')}: return does not reconcile"
            )
        sums.append(total_return)
        lengths.append(int(row["steps"]))
        if success != (outcome == f"safe_{side}"):
            discrepancies.append(
                f"{row.get('episode_id')}: success flag disagrees with assigned-zone outcome"
            )
        if safe_flag != outcome.startswith("safe_"):
            discrepancies.append(
                f"{row.get('episode_id')}: safe flag disagrees with outcome"
            )

    for side in ("left", "right"):
        if side_counts[side] != expected_per_side:
            discrepancies.append(
                f"{side} assignments expected {expected_per_side}, observed {side_counts[side]}"
            )
    matching_cells = matrix["left"]["safe_left"] + matrix["right"]["safe_right"]
    if matching_cells != successes:
        discrepancies.append("matching-side outcome cells do not equal successes")
    if sum(sum(values.values()) for values in matrix.values()) != len(rows):
        discrepancies.append("outcome matrix does not reconcile to row count")

    observed = {
        "episodes": len(rows),
        "target_successes": successes,
        "safe_landings": safe,
        "wrong_zone_landings": wrong,
        "crashes": crashes,
        "outcome_matrix": matrix,
        "side_counts": side_counts,
        "mean_return": float(np.mean(sums)) if sums else None,
        "return_std": float(np.std(sums, ddof=0)) if sums else None,
        "mean_steps": float(np.mean(lengths)) if lengths else None,
        "target_success_rate_pct": 100 * successes / len(rows) if rows else None,
        "safe_rate_pct": 100 * safe / len(rows) if rows else None,
        "wrong_zone_rate_pct": 100 * wrong / len(rows) if rows else None,
        "crash_rate_pct": 100 * crashes / len(rows) if rows else None,
        "left_target_success_rate_pct": (
            100 * side_successes["left"] / side_counts["left"]
            if side_counts["left"]
            else None
        ),
        "right_target_success_rate_pct": (
            100 * side_successes["right"] / side_counts["right"]
            if side_counts["right"]
            else None
        ),
    }
    if (
        observed["left_target_success_rate_pct"] is not None
        and observed["right_target_success_rate_pct"] is not None
    ):
        observed["target_side_gap_pp"] = abs(
            observed["left_target_success_rate_pct"]
            - observed["right_target_success_rate_pct"]
        )
    else:
        observed["target_side_gap_pp"] = None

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
            calculated[key],
            value,
            rtol=0,
            atol=1e-9,
        ):
            discrepancies.append(f"{key} does not match raw rows")

    return VerificationResult(not discrepancies, tuple(discrepancies))


def verify_training_rolling_metrics(
    episode_rows: list[dict],
    rolling_rows: list[dict],
    *,
    window_size: int = 100,
) -> VerificationResult:
    discrepancies = []
    expected = []
    for index in range(window_size - 1, len(episode_rows)):
        window = episode_rows[index - window_size + 1 : index + 1]
        left = [row for row in window if row["target_side"] == "left"]
        right = [row for row in window if row["target_side"] == "right"]
        success_count = sum(_boolean(row["target_success"]) for row in window)
        safe_count = sum(_boolean(row["safe_landing"]) for row in window)
        left_successes = sum(_boolean(row["target_success"]) for row in left)
        right_successes = sum(_boolean(row["target_success"]) for row in right)
        expected.append(
            {
                "start_episode": int(window[0]["episode"]),
                "end_episode": int(window[-1]["episode"]),
                "episodes": len(window),
                "target_success_rate_pct": 100 * success_count / window_size,
                "left_target_success_rate_pct": (
                    100 * left_successes / len(left) if left else None
                ),
                "right_target_success_rate_pct": (
                    100 * right_successes / len(right) if right else None
                ),
                "safe_landing_rate_pct": 100
                * safe_count
                / window_size,
                "wrong_zone_rate_pct": 100
                * sum(_boolean(row["wrong_zone_landing"]) for row in window)
                / window_size,
                "crash_rate_pct": 100
                * sum(_boolean(row["crash"]) for row in window)
                / window_size,
            }
        )
    if len(expected) != len(rolling_rows):
        discrepancies.append(
            f"expected {len(expected)} rolling windows, observed {len(rolling_rows)}"
        )
    fields = (
        "target_success_rate_pct",
        "left_target_success_rate_pct",
        "right_target_success_rate_pct",
        "safe_landing_rate_pct",
        "wrong_zone_rate_pct",
        "crash_rate_pct",
    )
    for expected_row, actual_row in zip(expected, rolling_rows, strict=False):
        if int(actual_row["start_episode"]) != expected_row["start_episode"]:
            discrepancies.append("rolling window start does not match")
        if int(actual_row["end_episode"]) != expected_row["end_episode"]:
            discrepancies.append("rolling window episode boundary does not match")
        if int(actual_row["episodes"]) != window_size:
            discrepancies.append("rolling window size does not match")
        for field in fields:
            actual_value = actual_row.get(field)
            if actual_value in (None, ""):
                actual_value = None
            else:
                actual_value = float(actual_value)
            expected_value = expected_row[field]
            if expected_value is None:
                if actual_value is not None:
                    discrepancies.append(f"{field} should be N/A")
            elif actual_value is None or not np.isclose(
                actual_value,
                expected_value,
                rtol=0,
                atol=1e-9,
            ):
                discrepancies.append(f"{field} does not match raw episode rows")
    return VerificationResult(not discrepancies, tuple(discrepancies))


def _boolean(value) -> bool:
    if isinstance(value, bool):
        return value
    if value in ("True", "true", "1", 1):
        return True
    if value in ("False", "false", "0", 0):
        return False
    raise ValueError(f"invalid boolean value: {value!r}")
