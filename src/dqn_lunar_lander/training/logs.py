"""Training artifacts and TensorBoard metrics, independent of the training loop."""

import csv
import json
import math
from pathlib import Path

import numpy as np
from torch.utils.tensorboard import SummaryWriter

from dqn_lunar_lander.agent import UpdateMetrics
from dqn_lunar_lander.env import EpisodeRecord


def _update_metrics(updates: list[UpdateMetrics], learning_rate: float) -> dict:
    if not updates:
        return {}
    percentiles = np.mean([item.q_value_percentiles for item in updates], axis=0)
    return {
        "Loss": np.mean([item.loss for item in updates]),
        "Learning_Rate": learning_rate,
        "Gradient_Norm": np.mean([item.gradient_norm for item in updates]),
        "Mean_Q_Value": np.mean([item.mean_q_value for item in updates]),
        "Max_Q_Value": np.mean([item.max_q_value for item in updates]),
        "Mean_Absolute_TD_Error": np.mean(
            [item.mean_absolute_td_error for item in updates]
        ),
        "Q_Value_P10": percentiles[0],
        "Q_Value_P50": percentiles[1],
        "Q_Value_P90": percentiles[2],
    }


class TrainingLogs:
    def __init__(
        self, directory: Path, *, tensorboard: bool, include_shaping: bool = False
    ):
        self.include_shaping = include_shaping
        self.directory = directory
        self._cumulative_reward = self._read_cumulative_reward()
        self.writer = (
            SummaryWriter(log_dir=str(directory / "tensorboard"))
            if tensorboard
            else None
        )

    def _read_cumulative_reward(self) -> float:
        path = self.directory / "episodes.csv"
        if not path.exists() or path.stat().st_size == 0:
            return 0.0
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                return 0.0
            if "total_return" not in reader.fieldnames:
                raise ValueError(f"{path} is missing the total_return column")
            total = 0.0
            for line, row in enumerate(reader, start=2):
                try:
                    value = float(row["total_return"])
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"{path} has an invalid total_return on line {line}"
                    ) from error
                total += value
                if not math.isfinite(total):
                    raise ValueError(f"{path} has a non-finite cumulative return")
        return total

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()

    def _append_csv(self, filename: str, row: dict) -> None:
        with (self.directory / filename).open(
            "a", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=tuple(row))
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)

    def append_event(self, filename: str, event: dict) -> None:
        with (self.directory / filename).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, sort_keys=True) + "\n")

    def _scalars(self, group: str, step: int, values: dict) -> None:
        if self.writer is None:
            return
        for name, value in values.items():
            if isinstance(value, (int, float)):
                self.writer.add_scalar(f"{group}/{name}", value, step)

    def episode(
        self,
        step: int,
        record: EpisodeRecord,
        epsilon: float,
        updates: list[UpdateMetrics],
        learning_rate: float,
    ) -> None:
        self._cumulative_reward += record.total_return
        row = record.as_row()
        if not self.include_shaping:
            row.pop("shaping_return")
        self._append_csv("episodes.csv", {"episode": step, **row, "epsilon": epsilon})
        if self.writer is None:
            return
        self._scalars(
            "Training",
            step,
            {
                "Reward_Per_Episode": record.total_return,
                "Cumulative_Reward": self._cumulative_reward,
                "Total_Return": record.total_return,
                "Shaping_Return": record.shaping_return,
                "Base_Return": record.base_return,
                "Precision_Adjustment": record.decision.precision_adjustment,
                "Landing_Adjustment": record.decision.reward_adjustment,
                "Target_Success": float(record.decision.target_success),
                "Epsilon": epsilon,
                "Update_Available": float(bool(updates)),
                **_update_metrics(updates, learning_rate),
            },
        )

    def flight(self, step: int, record: EpisodeRecord, flight: dict, totals: dict) -> None:
        metrics = {
            "peak_ratio": flight["peak_ratio"],
            "takeoff_confirmed": int(flight["airborne"]),
            "altitude_limit": int(flight["altitude_limit"]),
            **totals,
        }
        self._append_csv("extra_b.csv", {
            "episode": step,
            "phase": flight["phase"],
            "reason": record.decision.reason,
            "steps": record.steps,
            **metrics,
        })
        self._scalars("ExtraB", step, metrics)

    def diagnostics(
        self, step: int, reset_seed: int, metrics: dict | None, warnings: list[dict]
    ) -> None:
        if metrics is not None:
            self._append_csv("rolling_metrics.csv", metrics)
            self._scalars("Diagnostics", step, metrics)
        for warning in warnings:
            self.append_event(
                "warnings.jsonl",
                {
                    **warning,
                    "reset_seed": reset_seed,
                    "checkpoint_reference": "checkpoints/latest.pt",
                },
            )

    def validation(self, result: dict) -> None:
        self._append_csv("validation.csv", result)
        self._scalars(
            "Validation",
            result["training_episode"],
            {
                "Target_Successes": result["successes"],
                "Mean_Return": result["mean_return"],
            },
        )
