"""Per-episode state for the phase_c_v1 ground-start policy."""

from dataclasses import dataclass

from dqn_lunar_lander.config.schemas.extra_b import ExtraBConfig


def sync_leg_contacts(base, observation, reward, terminated, had_potential):
    """Reconcile Gym's single contact flag with all touching terrain fixtures."""
    delta = 0
    for i, leg in enumerate(base.legs, start=6):
        touching = any(
            edge.other == base.moon and edge.contact.touching for edge in leg.contacts
        )
        delta += int(touching) - int(observation[i])
        leg.ground_contact = touching
        observation[i] = float(touching)

    # LunarLander adds 10 per leg to its potential before returning the step.
    # Correct both ends of the difference, preserving first-step and terminal rewards.
    if delta:
        correction = 10.0 * delta
        base.prev_shaping += correction
        if had_potential and not terminated:
            reward += correction
    return reward


@dataclass(slots=True)
class Flight:
    config: ExtraBConfig
    spawn: float
    peak: float = 0.0
    landing: bool = False

    def __post_init__(self):
        if self.spawn >= self.config.center_height_ratio:
            raise ValueError("center_height_ratio must exceed the spawn height ratio")
        self.peak = self.spawn

    def advance(self, ratio, *, launched, contact, centered, fatal, truncated):
        self.landing |= launched and contact
        phase = "landing" if self.landing else "approach" if launched else "takeoff"
        ceiling = not fatal and ratio >= self.config.hard_altitude_ratio
        goal = self.config.center_height_ratio
        previous = self.peak
        self.peak = max(previous, ratio)
        eligible = not (fatal or ceiling or truncated or self.landing)
        progress = 0.0
        if eligible and centered and previous < goal:
            progress = (min(self.peak, goal) - previous) / (goal - self.spawn)
        return {
            "phase": phase,
            "height_ratio": ratio,
            "peak_ratio": self.peak,
            "altitude_limit": ceiling,
            "height_progress": progress,
            "center_height_confirmed": (
                eligible and launched and centered and previous < goal <= ratio
            ),
            "high_altitude": not (fatal or ceiling)
            and ratio > self.config.max_altitude_ratio,
        }
