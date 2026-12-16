from math import hypot

import gymnasium as gym

from .contracts import EpisodeStatus, LandingDecision
from .landing import LandingEvaluator, LandingFacts, Touchdown


class LandingWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, evaluator: LandingEvaluator):
        super().__init__(env)
        self._evaluator = evaluator
        self._touchdown: Touchdown | None = None
        self.current_decision: LandingDecision | None = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        observation, info = self.env.reset(seed=seed, options=options)
        self._touchdown = None
        self.current_decision = LandingDecision(
            status=EpisodeStatus.IN_PROGRESS,
            reason="episode active",
        )
        info = dict(info)
        info["landing_decision"] = self.current_decision
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        base_env = self.unwrapped
        context = self.get_wrapper_attr("current_context")
        left = bool(base_env.legs[0].ground_contact)
        right = bool(base_env.legs[1].ground_contact)
        if self._touchdown is None and (left or right):
            self._touchdown = Touchdown(float(observation[0]), left and right)
        facts = LandingFacts(
            x=float(observation[0]),
            vx=float(observation[2]),
            vy=float(observation[3]),
            angle=float(observation[4]),
            angular_velocity=float(observation[5]),
            left_contact=left,
            touchdown=self._touchdown,
            right_contact=right,
            awake=bool(base_env.lander.awake),
            crash=bool(base_env.game_over),
            terminated=terminated,
            truncated=truncated,
        )
        self.current_decision = self._evaluator.classify(facts, context)
        info = dict(info)
        info["landing_decision"] = self.current_decision
        return observation, reward, terminated, truncated, info


class LandingRewardWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, *, target_relative: bool = False):
        self._target_relative = target_relative
        self._previous_offset = 0.0
        super().__init__(env)
        self._adjusted = False

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        self._adjusted = False
        observation, info = self.env.reset(seed=seed, options=options)
        if self._target_relative:
            self._previous_offset = self._position_offset(observation)
        return observation, info

    @staticmethod
    def _position_offset(observation) -> float:
        """Target potential minus Gymnasium's original position potential."""
        x, y, target = map(float, (observation[0], observation[1], observation[8]))
        return 100.0 * (hypot(x, y) - hypot(x - target, y))

    def step(self, action):
        if self._adjusted:
            raise RuntimeError("episode landing reward was already adjusted")
        observation, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        decision = info["landing_decision"]
        base_reward = float(reward)
        adjustment = (
            decision.reward_adjustment
            if decision.status is not EpisodeStatus.IN_PROGRESS
            else 0.0
        )
        correction = 0.0
        if self._target_relative and not (terminated or truncated):
            offset = self._position_offset(observation)
            correction = offset - self._previous_offset
            self._previous_offset = offset
        total_reward = base_reward + correction + adjustment
        info["shaping_correction"] = correction
        info["base_reward"] = base_reward
        info["landing_adjustment"] = adjustment
        info["precision_adjustment"] = decision.precision_adjustment
        info["total_reward"] = total_reward
        if decision.status is not EpisodeStatus.IN_PROGRESS:
            self._adjusted = True
        return observation, total_reward, terminated, truncated, info
