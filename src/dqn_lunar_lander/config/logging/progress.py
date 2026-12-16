"""Format a completed episode for live progress."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dqn_lunar_lander.env import EpisodeRecord


def episode_summary(record: EpisodeRecord) -> str:
    precision = record.decision.precision_adjustment
    suffix = f" precision={precision:+g}" if precision else ""
    return (
        f"target={record.context.target_side.value} x={record.final_x:+.3f} "
        f"steps={record.steps} reward={record.total_return:+.2f} "
        f"safe={record.decision.safe_landing} success={record.decision.target_success} "
        f"({record.decision.reason}){suffix}"
    )
