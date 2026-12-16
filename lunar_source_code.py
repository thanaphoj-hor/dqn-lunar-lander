"""Single-file airborne LunarLander DQN training and evaluation."""

from __future__ import annotations

import argparse
import csv
import math
import time
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from gymnasium.envs.box2d.lunar_lander import (
    LEG_AWAY,
    LEG_DOWN,
    LEG_H,
    LEG_W,
    SCALE,
    VIEWPORT_H,
    VIEWPORT_W,
)
from torch import nn


@dataclass(frozen=True)
class Settings:
    algorithm: str = "double_dqn"
    seed: int = 42
    max_episodes: int = 1500
    max_minutes: int = 90
    max_episode_steps: int = 1500
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 100000
    learning_rate: float = 0.0005
    gamma: float = 0.99
    replay_capacity: int = 100000
    batch_size: int = 64
    warmup_steps: int = 5000
    update_every_steps: int = 4
    target_copy_every_updates: int = 500
    max_grad_norm: float = 10.0
    left_center: float = -0.30
    right_center: float = 0.30
    zone_width: float = 0.30
    max_tilt_degrees: float = 10.0
    max_abs_velocity: float = 0.10
    horizontal_exit_limit: float = 1.0
    success_bonus: float = 200.0
    wrong_zone_adjustment: float = -100.0


@dataclass(frozen=True)
class EpisodeCase:
    episode_id: str
    target_side: str
    reset_seed: int


@dataclass(frozen=True)
class EpisodeResult:
    episode_id: str
    target_side: str
    reset_seed: int
    outcome: str
    target_success: bool
    safe_landing: bool
    wrong_zone_landing: bool
    crash: bool
    base_return: float
    reward_adjustment: float
    total_return: float
    steps: int
    final_x: float
    epsilon: float


class ProjectEnvironment:
    """LunarLander with two flat target pads and target-aware observations."""

    def __init__(self, settings: Settings, *, target_seed: int):
        self.settings = settings
        self.env = gym.make(
            "LunarLander-v3",
            continuous=False,
            render_mode=None,
            max_episode_steps=settings.max_episode_steps,
        )
        self.action_space = self.env.action_space
        base_space = self.env.observation_space
        if base_space.shape != (8,) or base_space.dtype != np.dtype(np.float32):
            self.env.close()
            raise ValueError("LunarLander must expose eight float32 observations")
        if (
            not isinstance(self.action_space, gym.spaces.Discrete)
            or self.action_space.n != 4
        ):
            self.env.close()
            raise ValueError("LunarLander must expose four discrete actions")
        self.observation_space = gym.spaces.Box(
            low=np.concatenate((base_space.low, np.array([-1.0], dtype=np.float32))),
            high=np.concatenate((base_space.high, np.array([1.0], dtype=np.float32))),
            dtype=np.float32,
        )
        self.target_rng = np.random.default_rng(target_seed)
        self.target_side: str | None = None
        self.target_x: float | None = None
        self._terrain_ready = False
        self._episode_finished = False
        self._reward_adjusted = False

    def reset(
        self,
        *,
        seed: int,
        target_side: str | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        observation, info = self.env.reset(seed=seed)
        if not self._terrain_ready:
            self._make_two_zone_terrain()
            self._terrain_ready = True
        if target_side is None:
            target_side = "left" if self.target_rng.random() < 0.5 else "right"
        if target_side not in {"left", "right"}:
            raise ValueError("target_side must be 'left' or 'right'")
        self.target_side = target_side
        self.target_x = (
            self.settings.left_center
            if target_side == "left"
            else self.settings.right_center
        )
        self._episode_finished = False
        self._reward_adjusted = False
        info = dict(info)
        info["target_side"] = target_side
        info["target_x"] = self.target_x
        return self._augment_observation(observation), info

    def step(
        self,
        action: int,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.target_side is None or self.target_x is None:
            raise RuntimeError("reset must be called before step")
        if self._episode_finished:
            raise RuntimeError("cannot step an episode after it has finished")

        observation, base_reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        info["target_side"] = self.target_side
        decision = self._classify_landing(
            observation,
            terminated=terminated,
            truncated=truncated,
        )
        adjustment = 0.0
        if decision is not None:
            if self._reward_adjusted:
                raise RuntimeError("landing reward was already applied")
            adjustment = decision["reward_adjustment"]
            self._reward_adjusted = True
            info.update(decision)
            info["base_reward"] = float(base_reward)
            info["reward_adjustment"] = adjustment
            info["total_reward"] = float(base_reward) + adjustment
            self._episode_finished = True
        else:
            info["base_reward"] = float(base_reward)
            info["reward_adjustment"] = 0.0
            info["total_reward"] = float(base_reward)

        return (
            self._augment_observation(observation),
            float(base_reward) + adjustment,
            bool(terminated),
            bool(truncated),
            info,
        )

    def close(self) -> None:
        self.env.close()

    def _augment_observation(self, observation: np.ndarray) -> np.ndarray:
        if self.target_x is None:
            raise RuntimeError("target is not assigned")
        result = np.empty(9, dtype=np.float32)
        result[:8] = observation
        result[8] = np.float32(self.target_x)
        return result

    def _classify_landing(
        self,
        observation: np.ndarray,
        *,
        terminated: bool,
        truncated: bool,
    ) -> dict[str, Any] | None:
        base = self.env.unwrapped
        x = float(observation[0])
        if bool(base.game_over):
            return self._failure(crash=True)
        if terminated and abs(x) >= self.settings.horizontal_exit_limit:
            return self._failure()
        if bool(base.lander.awake):
            if terminated or truncated:
                return self._failure()
            return None

        left_contact = bool(base.legs[0].ground_contact)
        right_contact = bool(base.legs[1].ground_contact)
        angle_limit = np.float32(np.deg2rad(self.settings.max_tilt_degrees))
        velocity_limit = np.float32(self.settings.max_abs_velocity)
        safe = bool(
            left_contact
            and right_contact
            and abs(np.float32(observation[4])) <= angle_limit
            and abs(np.float32(observation[2])) <= velocity_limit
            and abs(np.float32(observation[3])) <= velocity_limit
            and abs(np.float32(observation[5])) <= velocity_limit
        )
        assigned_low, assigned_high = self._assigned_bounds()
        in_assigned_zone = assigned_low <= np.float32(x) <= assigned_high
        target_success = safe and in_assigned_zone
        wrong_zone = not in_assigned_zone
        if target_success:
            adjustment = self.settings.success_bonus
        elif wrong_zone:
            adjustment = self.settings.wrong_zone_adjustment
        else:
            adjustment = 0.0
        outcome = self._physical_outcome(x, safe)
        return {
            "outcome": outcome,
            "target_success": target_success,
            "safe_landing": safe,
            "wrong_zone_landing": wrong_zone,
            "crash": False,
            "reward_adjustment": adjustment,
        }

    def _failure(self, *, crash: bool = False) -> dict[str, Any]:
        return {
            "outcome": "other_failure",
            "target_success": False,
            "safe_landing": False,
            "wrong_zone_landing": False,
            "crash": crash,
            "reward_adjustment": 0.0,
        }

    def _assigned_bounds(self) -> tuple[np.float32, np.float32]:
        assert self.target_x is not None
        half = self.settings.zone_width / 2
        return (
            np.float32(self.target_x - half),
            np.float32(self.target_x + half),
        )

    def _physical_outcome(self, x: float, safe: bool) -> str:
        if not safe:
            return "other_failure"
        value = np.float32(x)
        half = self.settings.zone_width / 2
        if (
            np.float32(self.settings.left_center - half)
            <= value
            <= np.float32(self.settings.left_center + half)
        ):
            return "safe_left"
        if (
            np.float32(self.settings.right_center - half)
            <= value
            <= np.float32(self.settings.right_center + half)
        ):
            return "safe_right"
        return "safe_outside"

    def _make_two_zone_terrain(self) -> None:
        base = self.env.unwrapped
        if not base.sky_polys:
            raise RuntimeError("LunarLander terrain polygons are missing")
        original = tuple(
            [(float(poly[0][0]), float(poly[0][1])) for poly in base.sky_polys]
            + [
                (
                    float(base.sky_polys[-1][1][0]),
                    float(base.sky_polys[-1][1][1]),
                )
            ]
        )
        world_width = VIEWPORT_W / SCALE
        flat_height = float(base.helipad_y)
        clearance = math.hypot(
            LEG_AWAY + LEG_W,
            LEG_DOWN + LEG_H,
        ) / (VIEWPORT_W / 2)
        flat_left = self.settings.left_center - self.settings.zone_width / 2 - clearance
        flat_right = (
            self.settings.right_center + self.settings.zone_width / 2 + clearance
        )
        if flat_left <= -1 or flat_right >= 1:
            raise ValueError("target zones and landing-gear clearance exceed the map")
        world_left = (flat_left + 1.0) * world_width / 2.0
        world_right = (flat_right + 1.0) * world_width / 2.0
        if not original[0][0] < world_left < world_right < original[-1][0]:
            raise ValueError("flat target terrain does not fit inside the map")
        vertices = tuple(
            [point for point in original if point[0] < world_left]
            + [(world_left, flat_height), (world_right, flat_height)]
            + [point for point in original if point[0] > world_right]
        )

        fixtures = tuple(base.moon.fixtures)
        if not fixtures:
            raise RuntimeError("LunarLander ground fixtures are missing")
        for fixture in fixtures[1:]:
            base.moon.DestroyFixture(fixture)
        for left, right in pairwise(vertices):
            base.moon.CreateEdgeFixture(
                vertices=[left, right],
                density=0,
                friction=0.1,
            )

        base.helipad_x1 = (self.settings.left_center + 1.0) * world_width / 2.0
        base.helipad_x2 = (self.settings.right_center + 1.0) * world_width / 2.0
        base.helipad_y = flat_height
        base.sky_polys = [
            [left, right, (right[0], VIEWPORT_H / SCALE), (left[0], VIEWPORT_H / SCALE)]
            for left, right in pairwise(vertices)
        ]


class QNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(9, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 4),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.layers(observations)


class ReplayBuffer:
    def __init__(self, settings: Settings, *, seed: int):
        self.capacity = settings.replay_capacity
        self.rng = np.random.default_rng(seed)
        self.observations = np.empty((self.capacity, 9), dtype=np.float32)
        self.actions = np.empty(self.capacity, dtype=np.int64)
        self.rewards = np.empty(self.capacity, dtype=np.float32)
        self.next_observations = np.empty((self.capacity, 9), dtype=np.float32)
        self.terminated = np.empty(self.capacity, dtype=np.bool_)
        self.truncated = np.empty(self.capacity, dtype=np.bool_)
        self.size = 0
        self.position = 0

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
        truncated: bool,
    ) -> None:
        index = self.position
        self.observations[index] = observation
        self.actions[index] = action
        self.rewards[index] = reward
        self.next_observations[index] = next_observation
        self.terminated[index] = terminated
        self.truncated[index] = truncated
        self.position = (index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> tuple[np.ndarray, ...]:
        if batch_size > self.size:
            raise ValueError("not enough replay transitions to sample a batch")
        indices = self.rng.choice(self.size, size=batch_size, replace=False)
        return (
            self.observations[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_observations[indices],
            self.terminated[indices],
            self.truncated[indices],
        )


class DQNAgent:
    def __init__(
        self,
        settings: Settings,
        *,
        device: str,
        seed: int,
        action_seed: int,
    ):
        self.settings = settings
        self.device = torch.device(resolve_device(device))
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        self.online = QNetwork().to(self.device)
        self.target = QNetwork().to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(
            self.online.parameters(),
            lr=settings.learning_rate,
        )
        self.loss_function = nn.SmoothL1Loss()
        self.action_rng = np.random.default_rng(action_seed)
        self.update_count = 0

    def epsilon(self, training_steps: int) -> float:
        elapsed = max(0, training_steps - self.settings.warmup_steps)
        fraction = min(elapsed / self.settings.epsilon_decay_steps, 1.0)
        return self.settings.epsilon_start + fraction * (
            self.settings.epsilon_end - self.settings.epsilon_start
        )

    def select_action(self, observation: np.ndarray, epsilon: float) -> int:
        if observation.shape != (9,) or not np.isfinite(observation).all():
            raise ValueError("policy observation must contain nine finite values")
        if self.action_rng.random() < epsilon:
            return int(self.action_rng.integers(0, 4))
        tensor = torch.as_tensor(
            observation,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)
        with torch.no_grad():
            return int(self.online(tensor).argmax(dim=1).item())

    def update(self, batch: tuple[np.ndarray, ...]) -> float:
        observations, actions, rewards, next_observations, terminated, _truncated = (
            batch
        )
        observations_t = torch.as_tensor(
            observations,
            dtype=torch.float32,
            device=self.device,
        )
        actions_t = torch.as_tensor(actions, dtype=torch.int64, device=self.device)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_observations_t = torch.as_tensor(
            next_observations,
            dtype=torch.float32,
            device=self.device,
        )
        terminated_t = torch.as_tensor(
            terminated,
            dtype=torch.float32,
            device=self.device,
        )
        with torch.no_grad():
            if self.settings.algorithm == "double_dqn":
                next_actions = self.online(next_observations_t).argmax(dim=1)
                next_values = (
                    self.target(next_observations_t)
                    .gather(
                        1,
                        next_actions.unsqueeze(1),
                    )
                    .squeeze(1)
                )
            else:
                next_values = self.target(next_observations_t).max(dim=1).values
            targets = rewards_t + self.settings.gamma * next_values * (
                1.0 - terminated_t
            )

        selected_q = (
            self.online(observations_t)
            .gather(
                1,
                actions_t.unsqueeze(1),
            )
            .squeeze(1)
        )
        loss = self.loss_function(selected_q, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("DQN loss is non-finite")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradients = [
            parameter.grad
            for parameter in self.online.parameters()
            if parameter.grad is not None
        ]
        if not gradients or not all(torch.isfinite(grad).all() for grad in gradients):
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("DQN gradients are non-finite")
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            self.online.parameters(),
            self.settings.max_grad_norm,
        )
        if not torch.isfinite(gradient_norm):
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("DQN gradient norm is non-finite")
        self.optimizer.step()
        self.update_count += 1
        if self.update_count % self.settings.target_copy_every_updates == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.detach().item())


class TrainingState:
    def __init__(
        self,
        settings: Settings,
        agent: DQNAgent,
        replay: ReplayBuffer,
    ):
        self.settings = settings
        self.agent = agent
        self.replay = replay
        self.steps = 0

    def observe(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
        truncated: bool,
    ) -> None:
        self.replay.add(
            observation,
            action,
            reward,
            next_observation,
            terminated,
            truncated,
        )
        self.steps += 1
        if (
            self.steps >= self.settings.warmup_steps
            and self.steps % self.settings.update_every_steps == 0
            and len(self.replay) >= self.settings.batch_size
        ):
            self.agent.update(self.replay.sample(self.settings.batch_size))


def resolve_device(requested: str) -> str:
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        if requested == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            raise ValueError("MPS was requested but is not available")
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def make_schedule(
    episodes: int,
    seed_sequence: np.random.SeedSequence,
    prefix: str,
) -> tuple[EpisodeCase, ...]:
    if episodes <= 0 or episodes % 2:
        raise ValueError("schedule size must be a positive even number")
    rng = np.random.default_rng(seed_sequence)
    sides = np.array(["left"] * (episodes // 2) + ["right"] * (episodes // 2))
    rng.shuffle(sides)
    seeds = rng.integers(0, 2**32, size=episodes, dtype=np.uint32)
    return tuple(
        EpisodeCase(
            episode_id=f"{prefix}-{index + 1:03d}",
            target_side=str(side),
            reset_seed=int(seeds[index]),
        )
        for index, side in enumerate(sides)
    )


def write_schedule(path: Path, cases: tuple[EpisodeCase, ...]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("episode_id", "target_side", "reset_seed"),
        )
        writer.writeheader()
        for case in cases:
            writer.writerow(asdict(case))


def play_episode(
    environment: ProjectEnvironment,
    agent: DQNAgent,
    *,
    episode_id: str,
    reset_seed: int,
    target_side: str | None = None,
    training: TrainingState | None = None,
) -> tuple[EpisodeResult, float]:
    observation, _ = environment.reset(
        seed=reset_seed,
        target_side=target_side,
    )
    total_return = base_return = reward_adjustment = 0.0
    epsilon_total = 0.0
    steps = 0
    final_info: dict[str, Any] = {}
    while True:
        epsilon = 0.0 if training is None else agent.epsilon(training.steps)
        action = agent.select_action(observation, epsilon)
        next_observation, reward, terminated, truncated, info = environment.step(action)
        if training is not None:
            training.observe(
                observation,
                action,
                reward,
                next_observation,
                terminated,
                truncated,
            )
        total_return += reward
        base_return += info["base_reward"]
        reward_adjustment += info["reward_adjustment"]
        epsilon_total += epsilon
        steps += 1
        observation = next_observation
        final_info = info
        if terminated or truncated:
            break
    if "outcome" not in final_info:
        raise RuntimeError("episode ended without a landing/failure classification")
    return (
        EpisodeResult(
            episode_id=episode_id,
            target_side=str(final_info["target_side"]),
            reset_seed=reset_seed,
            outcome=str(final_info["outcome"]),
            target_success=bool(final_info["target_success"]),
            safe_landing=bool(final_info["safe_landing"]),
            wrong_zone_landing=bool(final_info["wrong_zone_landing"]),
            crash=bool(final_info["crash"]),
            base_return=base_return,
            reward_adjustment=reward_adjustment,
            total_return=total_return,
            steps=steps,
            final_x=float(observation[0]),
            epsilon=epsilon_total / steps,
        ),
        epsilon_total / steps,
    )


RESULT_FIELDS = (
    "episode_id",
    "target_side",
    "reset_seed",
    "outcome",
    "target_success",
    "safe_landing",
    "wrong_zone_landing",
    "crash",
    "base_return",
    "reward_adjustment",
    "total_return",
    "steps",
    "final_x",
    "epsilon",
)


def write_results(
    path: Path,
    results: list[EpisodeResult],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for result in results:
            writer.writerow(asdict(result))


def append_result(writer: csv.DictWriter, result: EpisodeResult) -> None:
    writer.writerow(asdict(result))


def print_summary(label: str, results: list[EpisodeResult]) -> None:
    if not results:
        return
    successes = sum(result.target_success for result in results)
    safe = sum(result.safe_landing for result in results)
    wrong = sum(result.wrong_zone_landing for result in results)
    crashes = sum(result.crash for result in results)
    returns = np.asarray([result.total_return for result in results], dtype=np.float64)
    steps = np.asarray([result.steps for result in results], dtype=np.float64)
    print(
        f"{label}: target={successes}/{len(results)} "
        f"({100 * successes / len(results):.1f}%), "
        f"safe={100 * safe / len(results):.1f}%, "
        f"wrong-zone={100 * wrong / len(results):.1f}%, "
        f"crash={100 * crashes / len(results):.1f}%, "
        f"return={returns.mean():.2f}±{returns.std():.2f}, "
        f"steps={steps.mean():.1f}"
    )
    for side in ("left", "right"):
        side_results = [result for result in results if result.target_side == side]
        side_successes = sum(result.target_success for result in side_results)
        print(f"  {side}: target={side_successes}/{len(side_results)}")


def run_evaluation(
    settings: Settings,
    agent: DQNAgent,
    cases: tuple[EpisodeCase, ...],
    output_path: Path,
) -> list[EpisodeResult]:
    environment = ProjectEnvironment(settings, target_seed=settings.seed + 20)
    results: list[EpisodeResult] = []
    try:
        for index, case in enumerate(cases, start=1):
            result, _ = play_episode(
                environment,
                agent,
                episode_id=case.episode_id,
                reset_seed=case.reset_seed,
                target_side=case.target_side,
            )
            results.append(result)
            print(
                f"[Evaluate {index}/{len(cases)}] "
                f"{result.target_side} {result.outcome} "
                f"return={result.total_return:.1f} steps={result.steps}"
            )
    finally:
        environment.close()
    write_results(output_path, results)
    return results


class TrainingRun:
    def __init__(self, settings: Settings, args: argparse.Namespace):
        self.settings = settings
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if any(self.output_dir.iterdir()):
            raise FileExistsError(f"output directory is not empty: {self.output_dir}")

        seed_streams = np.random.SeedSequence(settings.seed).spawn(6)
        self.reset_rng = np.random.default_rng(seed_streams[0])
        target_seed = int(seed_streams[1].generate_state(1)[0])
        replay_seed = int(seed_streams[2].generate_state(1)[0])
        torch_seed = int(seed_streams[3].generate_state(1)[0])
        self.evaluation_cases = make_schedule(20, seed_streams[5], "evaluation")
        write_schedule(
            self.output_dir / "evaluation_schedule.csv",
            self.evaluation_cases,
        )
        self.agent = DQNAgent(
            settings,
            device=args.device,
            seed=torch_seed,
            action_seed=int(seed_streams[4].generate_state(1)[0]),
        )
        self.replay = ReplayBuffer(settings, seed=replay_seed)
        self.training_state = TrainingState(settings, self.agent, self.replay)
        self.training_environment = ProjectEnvironment(
            settings,
            target_seed=target_seed,
        )
        self.completed_episodes = 0

    def run(self) -> int:
        started = time.monotonic()
        try:
            self._run_training_loop(started)
        finally:
            self.training_environment.close()

        if self.completed_episodes == 0:
            raise TimeoutError("training time limit expired before the first episode")
        self.agent.online.eval()
        results = run_evaluation(
            self.settings,
            self.agent,
            self.evaluation_cases,
            self.output_dir / "evaluation.csv",
        )
        print_summary("Official evaluation", results)
        print(
            f"Saved evaluation schedule and training/evaluation CSVs under {self.output_dir}."
        )
        return 0

    def _run_training_loop(self, started: float) -> None:
        training_path = self.output_dir / "training.csv"
        with training_path.open("w", encoding="utf-8", newline="") as train_stream:
            train_writer = csv.DictWriter(train_stream, fieldnames=RESULT_FIELDS)
            train_writer.writeheader()
            for episode in range(1, self.settings.max_episodes + 1):
                if time.monotonic() - started >= self.settings.max_minutes * 60:
                    print("Training stopped at the wall-clock time limit.")
                    break
                self._train_episode(episode, train_writer, train_stream)

    def _train_episode(
        self,
        episode: int,
        writer: csv.DictWriter,
        stream,
    ) -> None:
        reset_seed = int(self.reset_rng.integers(0, 2**32, dtype=np.uint32))
        result, mean_epsilon = play_episode(
            self.training_environment,
            self.agent,
            episode_id=f"train-{episode:06d}",
            reset_seed=reset_seed,
            training=self.training_state,
        )
        append_result(writer, result)
        stream.flush()
        self.completed_episodes = episode
        print(
            f"[Train {episode}/{self.settings.max_episodes}] "
            f"{result.target_side} {result.outcome} "
            f"return={result.total_return:.1f} "
            f"epsilon={mean_epsilon:.3f} steps={result.steps}"
        )


def train(args: argparse.Namespace) -> int:
    settings = Settings(
        algorithm=args.algorithm,
        seed=args.seed,
        max_episodes=args.episodes,
        max_minutes=args.max_minutes,
        max_episode_steps=args.max_episode_steps,
        batch_size=args.batch_size,
        warmup_steps=args.warmup_steps,
        replay_capacity=args.replay_capacity,
        update_every_steps=args.update_every_steps,
    )
    run = TrainingRun(settings, args)
    return run.run()


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--algorithm", choices=("dqn", "double_dqn"), default="double_dqn"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=1500)
    parser.add_argument("--max-minutes", type=int, default=90)
    parser.add_argument("--max-episode-steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--warmup-steps", type=int, default=5000)
    parser.add_argument("--replay-capacity", type=int, default=100000)
    parser.add_argument("--update-every-steps", type=int, default=4)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    parser.add_argument("--output-dir", default="project_result_output")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standalone core DQN/Double DQN LunarLander experiment."
    )
    add_training_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(train(args))
    except (ValueError, FileExistsError, FileNotFoundError, TimeoutError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
