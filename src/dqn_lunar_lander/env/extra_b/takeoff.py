from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium.envs.box2d.lunar_lander import SCALE, VIEWPORT_H

from dqn_lunar_lander.config.schemas.environment import EnvironmentConfig
from dqn_lunar_lander.config.schemas.extra_b import ExtraBConfig
from dqn_lunar_lander.env.terrain.geometry import observation_x_to_world

from .flight import Flight, sync_leg_contacts
from .observation import ground_observation


def map_height_ratio(lander_y: float, ground_y: float) -> float:
    world_top = VIEWPORT_H / SCALE
    available_height = world_top - ground_y
    if available_height <= 0:
        raise ValueError("ground height must be below the top of the map")
    return (lander_y - ground_y) / available_height


@dataclass(slots=True)
class TakeoffState:
    config: ExtraBConfig
    initial_height: float = 0.0
    qualifying_steps: int = 0
    airborne: bool = False
    center_height_awarded: bool = False
    highest_y: float = 0.0

    @property
    def progress(self) -> float:
        if self.airborne:
            return 1.0
        return self.qualifying_steps / self.config.takeoff_consecutive_steps

    def reset(self, initial_height: float) -> None:
        self.initial_height = initial_height
        self.qualifying_steps = 0
        self.airborne = False
        self.center_height_awarded = False
        self.highest_y = initial_height

    def observe_height_progress(
        self,
        observation: np.ndarray,
        *,
        center_x_tolerance: float,
    ) -> float:
        current_y = float(observation[1])
        progress = max(0.0, current_y - self.highest_y)
        self.highest_y = max(self.highest_y, current_y)
        return progress if abs(float(observation[0])) <= center_x_tolerance else 0.0

    def observe(self, observation: np.ndarray) -> bool:
        was_airborne = self.airborne
        both_legs_clear = not bool(observation[6]) and not bool(observation[7])
        height_gain = float(observation[1]) - self.initial_height
        if both_legs_clear and height_gain >= self.config.takeoff_height_gain:
            self.qualifying_steps += 1
        else:
            self.qualifying_steps = 0
        self.airborne = self.qualifying_steps >= self.config.takeoff_consecutive_steps
        return self.airborne and not was_airborne

    def observe_center_height(
        self,
        *,
        x: float,
        height_ratio: float,
        center_x_tolerance: float,
    ) -> bool:
        if not self.airborne or self.center_height_awarded:
            return False
        reached = (
            abs(x) <= center_x_tolerance
            and height_ratio >= self.config.center_height_ratio
        )
        if reached:
            self.center_height_awarded = True
        return reached

    def is_high_altitude(self, height_ratio: float) -> bool:
        return self.airborne and height_ratio > self.config.max_altitude_ratio


class GroundTakeoffWrapper(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        config: ExtraBConfig,
        environment_config: EnvironmentConfig,
    ):
        super().__init__(env)
        self._config = config
        self._exit_limit = environment_config.horizontal_exit_limit
        self._stationary_velocity_threshold = environment_config.max_abs_velocity
        self._center_x_tolerance = environment_config.zone_width / 2
        self.state = TakeoffState(config)

    @property
    def airborne(self) -> bool:
        return self.state.airborne

    @property
    def current_context(self):
        return self.env.current_context

    @property
    def progress(self) -> float:
        return self.state.progress

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        _, info = self.env.reset(seed=seed, options=options)
        base_env = self.unwrapped
        self._place_on_ground(base_env)
        observation = ground_observation(base_env)
        self.state.reset(float(observation[1]))
        info = dict(info)
        info["extra_b"] = self._state_info(
            sleep_terminated=False,
            takeoff_confirmed=False,
            stationary_on_ground=False,
            center_height_confirmed=False,
            height_progress=0.0,
            high_altitude=False,
        )
        if self._config.phased:
            ratio = map_height_ratio(
                float(base_env.lander.position.y), self.env.terrain_geometry.flat_height
            )
            self.flight = Flight(self._config, ratio)
            info["extra_b"].update(
                phase="takeoff", height_ratio=ratio, peak_ratio=ratio
            )
        return observation, info

    def step(self, action):
        had_potential = self.unwrapped.prev_shaping is not None
        observation, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        base_env = self.unwrapped
        if self._config.phased:
            reward = sync_leg_contacts(
                base_env, observation, reward, terminated, had_potential
            )
        fatal = bool(base_env.game_over) or self._exited(observation)
        sleep_terminated, takeoff_confirmed, terminated = self._check_launch(
            observation, fatal, terminated
        )
        height_ratio = map_height_ratio(
            float(base_env.lander.position.y),
            self.env.terrain_geometry.flat_height,
        )
        stationary_on_ground = (
            not self.airborne
            and not fatal
            and not truncated
            and bool(observation[6])
            and bool(observation[7])
            and max(
                abs(float(observation[2])),
                abs(float(observation[3])),
                abs(float(observation[5])),
            )
            <= self._stationary_velocity_threshold
        )
        if self._config.phased:
            flight = self.flight.advance(
                height_ratio,
                launched=self.airborne,
                contact=bool(observation[6] or observation[7]),
                centered=abs(float(observation[0])) <= self._center_x_tolerance,
                fatal=fatal,
                truncated=truncated,
            )
            if flight["altitude_limit"]:
                terminated, truncated = True, False
            if terminated or truncated:
                takeoff_confirmed = False
        else:
            flight = self._legacy_height(observation, height_ratio)
        info["extra_b"] = self._state_info(
            sleep_terminated=sleep_terminated,
            takeoff_confirmed=takeoff_confirmed,
            stationary_on_ground=stationary_on_ground,
            **flight,
        )
        return observation, reward, terminated, truncated, info

    def _check_launch(self, observation, fatal, terminated):
        base_env = self.unwrapped
        sleep_terminated = (
            not self.airborne and not fatal and not base_env.lander.awake and terminated
        )

        takeoff_confirmed = False
        if not self.airborne:
            takeoff_confirmed = self.state.observe(observation)
            if not self.airborne and not fatal:
                if not base_env.lander.awake:
                    base_env.lander.awake = True
                if sleep_terminated:
                    terminated = False

        return sleep_terminated, takeoff_confirmed, terminated

    def _legacy_height(self, observation, height_ratio):
        height_progress = self.state.observe_height_progress(
            observation,
            center_x_tolerance=self._center_x_tolerance,
        )
        center_height_confirmed = self.state.observe_center_height(
            x=float(observation[0]),
            height_ratio=height_ratio,
            center_x_tolerance=self._center_x_tolerance,
        )
        high_altitude = self.state.is_high_altitude(height_ratio)
        return {
            "center_height_confirmed": center_height_confirmed,
            "height_progress": height_progress,
            "high_altitude": high_altitude,
        }

    def _place_on_ground(self, base_env) -> None:
        geometry = self.env.terrain_geometry
        world_x = observation_x_to_world(
            self._config.start_x,
            geometry.world_width,
        )
        if (
            not geometry.flat_world_bounds[0]
            <= world_x
            <= geometry.flat_world_bounds[1]
        ):
            raise ValueError("extra_b.start_x must lie on the validated flat terrain")

        lander = base_env.lander
        legs = base_env.legs
        feet = [
            leg.transform * vertex
            for leg in legs
            for fixture in leg.fixtures
            for vertex in fixture.shape.vertices
        ]
        foot_y = min(vertex.y for vertex in feet)
        delta_x = world_x - lander.position.x
        delta_y = geometry.flat_height - foot_y
        if not (
            geometry.flat_world_bounds[0] <= min(vertex.x for vertex in feet) + delta_x
            and max(vertex.x for vertex in feet) + delta_x
            <= geometry.flat_world_bounds[1]
        ):
            raise ValueError("extra_b.start_x does not leave both legs on flat terrain")
        for body in (lander, *legs):
            body.position = (body.position.x + delta_x, body.position.y + delta_y)
            body.linearVelocity = (0.0, 0.0)
            body.angularVelocity = 0.0
            body.awake = True
        for leg in legs:
            leg.ground_contact = True
        base_env.game_over = False
        base_env.prev_shaping = None

    def _exited(self, observation: np.ndarray) -> bool:
        return bool(abs(float(observation[0])) >= self._exit_limit)

    def _state_info(
        self,
        *,
        sleep_terminated: bool,
        takeoff_confirmed: bool,
        stationary_on_ground: bool,
        center_height_confirmed: bool,
        height_progress: float,
        high_altitude: bool,
        **flight,
    ) -> dict:
        return {
            **flight,
            "airborne": self.airborne,
            "takeoff_progress": self.progress,
            "sleep_terminated": sleep_terminated,
            "takeoff_confirmed": takeoff_confirmed,
            "stationary_on_ground": stationary_on_ground,
            "center_height_confirmed": center_height_confirmed,
            "height_progress": height_progress,
            "high_altitude": high_altitude,
        }
