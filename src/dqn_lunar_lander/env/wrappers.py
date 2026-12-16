import gymnasium as gym

from .contracts import EpisodeStatus, LandingDecision
from .landing import LandingEvaluator, LandingFacts


class LandingWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, evaluator: LandingEvaluator):
        super().__init__(env)
        self._evaluator = evaluator
        self.current_decision: LandingDecision | None = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        observation, info = self.env.reset(seed=seed, options=options)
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
        facts = LandingFacts(
            x=float(observation[0]),
            vx=float(observation[2]),
            vy=float(observation[3]),
            angle=float(observation[4]),
            angular_velocity=float(observation[5]),
            left_contact=bool(base_env.legs[0].ground_contact),
            right_contact=bool(base_env.legs[1].ground_contact),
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
    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._adjusted = False

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        self._adjusted = False
        return self.env.reset(seed=seed, options=options)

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
        total_reward = base_reward + adjustment
        info["base_reward"] = base_reward
        info["landing_adjustment"] = adjustment
        info["total_reward"] = total_reward
        if decision.status is not EpisodeStatus.IN_PROGRESS:
            self._adjusted = True
        return observation, total_reward, terminated, truncated, info
