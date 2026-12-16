from collections import deque

import numpy as np

from dqn_lunar_lander.config.schemas.training import TrainingConfig
from dqn_lunar_lander.env import EpisodeRecord, TargetSide


class TrainingMonitor:
    def __init__(self, config: TrainingConfig, run_id: str):
        self.window_size = config.rolling_window
        self.warning_config = config.warnings
        self.run_id = run_id
        self._episodes: deque[dict] = deque(
            maxlen=max(config.rolling_window, config.warnings.window_episodes)
        )
        self._streaks = {
            "stalled_target_success": 0,
            "safe_target_gap": 0,
            "target_side_bias": 0,
        }
        self._reported = set()

    def add(
        self,
        record: EpisodeRecord,
        *,
        episode: int,
    ) -> tuple[dict | None, list[dict]]:
        self._episodes.append(
            {
                "episode": episode,
                "target_side": record.context.target_side.value,
                "target_success": record.decision.target_success,
                "safe_landing": record.decision.safe_landing,
                "wrong_zone_landing": record.decision.wrong_zone_landing,
                "crash": record.decision.crash,
                "total_return": record.total_return,
                "steps": record.steps,
                "final_distance": abs(record.final_x - record.context.target_x),
                "reset_seed": record.context.reset_seed,
            }
        )
        metrics = self._metrics()
        warnings = self._warnings(episode)
        return metrics, warnings

    def state_dict(self) -> dict:
        return {
            "episodes": list(self._episodes),
            "streaks": self._streaks.copy(),
            "reported": sorted(self._reported),
        }

    def load_state_dict(self, state: dict) -> None:
        episodes = state.get("episodes")
        streaks = state.get("streaks")
        reported = state.get("reported")
        if not isinstance(episodes, list) or len(episodes) > self._episodes.maxlen:
            raise ValueError("monitor state has invalid episode history")
        if not isinstance(streaks, dict) or set(streaks) != set(self._streaks):
            raise ValueError("monitor state has invalid warning streaks")
        if not isinstance(reported, list) or not set(reported) <= set(self._streaks):
            raise ValueError("monitor state has invalid reported warnings")
        self._episodes.clear()
        self._episodes.extend(episodes)
        self._streaks = streaks.copy()
        self._reported = set(reported)

    def _metrics(self) -> dict | None:
        window = list(self._episodes)[-self.window_size :]
        if len(window) < self.window_size:
            return None
        side_rows = {
            side: [row for row in window if row["target_side"] == side.value]
            for side in TargetSide
        }
        left, right = side_rows[TargetSide.LEFT], side_rows[TargetSide.RIGHT]
        left_rate = self._rate(left, "target_success") if left else None
        right_rate = self._rate(right, "target_success") if right else None
        return {
            "start_episode": window[0]["episode"],
            "end_episode": window[-1]["episode"],
            "episodes": len(window),
            "safe_landing_rate_pct": self._rate(window, "safe_landing") * 100,
            "target_success_rate_pct": self._rate(window, "target_success") * 100,
            "wrong_zone_rate_pct": self._rate(window, "wrong_zone_landing") * 100,
            "crash_rate_pct": self._rate(window, "crash") * 100,
            "safe_target_gap_pp": (
                self._rate(window, "safe_landing")
                - self._rate(window, "target_success")
            )
            * 100,
            "left_assignments": len(left),
            "right_assignments": len(right),
            "left_target_success_rate_pct": (
                left_rate * 100 if left_rate is not None else None
            ),
            "right_target_success_rate_pct": (
                right_rate * 100 if right_rate is not None else None
            ),
            "target_side_gap_pp": (
                abs(left_rate - right_rate) * 100
                if left_rate is not None and right_rate is not None
                else None
            ),
            "mean_final_distance": float(
                np.mean([row["final_distance"] for row in window])
            ),
            "mean_total_return": float(
                np.mean([row["total_return"] for row in window])
            ),
            "mean_episode_length": float(np.mean([row["steps"] for row in window])),
        }

    def _warnings(self, episode: int) -> list[dict]:
        window_size = self.warning_config.window_episodes
        window = list(self._episodes)[-window_size:]
        if len(window) < window_size:
            return []
        sides = {
            side: [row for row in window if row["target_side"] == side.value]
            for side in TargetSide
        }
        if any(
            len(rows) < self.warning_config.min_assignments_per_side
            for rows in sides.values()
        ):
            for trigger in self._streaks:
                self._streaks[trigger] = 0
                self._reported.discard(trigger)
            return []
        left_rate = self._rate(sides[TargetSide.LEFT], "target_success")
        right_rate = self._rate(sides[TargetSide.RIGHT], "target_success")
        measures = {
            "stalled_target_success": sum(
                row["target_success"] for row in window
            )
            == 0,
            "safe_target_gap": (
                self._rate(window, "safe_landing")
                - self._rate(window, "target_success")
            )
            * 100
            >= self.warning_config.safe_target_gap_pp,
            "target_side_bias": (
                abs(left_rate - right_rate) * 100
                >= self.warning_config.side_gap_pp
            ),
        }
        warnings = []
        for trigger, active in measures.items():
            if not active:
                self._streaks[trigger] = 0
                self._reported.discard(trigger)
                continue
            self._streaks[trigger] += 1
            if (
                self._streaks[trigger] >= self.warning_config.consecutive_windows
                and trigger not in self._reported
            ):
                warnings.append(
                    {
                        "run_id": self.run_id,
                        "episode_range": [
                            window[0]["episode"],
                            window[-1]["episode"],
                        ],
                        "episode": episode,
                        "trigger": trigger,
                        "metrics": {
                            "left_assignments": len(sides[TargetSide.LEFT]),
                            "right_assignments": len(sides[TargetSide.RIGHT]),
                            "target_successes": sum(
                                row["target_success"] for row in window
                            ),
                            "target_success_rate_pct": (
                                self._rate(window, "target_success") * 100
                            ),
                            "safe_target_gap_pp": (
                                self._rate(window, "safe_landing")
                                - self._rate(window, "target_success")
                            )
                            * 100,
                            "left_target_success_rate_pct": left_rate * 100,
                            "right_target_success_rate_pct": right_rate * 100,
                        },
                        "suggested_checks": [
                            "target observations",
                            "landing trajectories",
                            "target bonus delivery",
                        ],
                    }
                )
                self._reported.add(trigger)
        return warnings

    @staticmethod
    def _rate(rows: list[dict], field: str) -> float:
        return sum(row[field] for row in rows) / len(rows) if rows else 0.0
