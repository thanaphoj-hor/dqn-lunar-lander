import gymnasium as gym

from .contracts import EpisodeOutcome, EpisodeStatus, LandingDecision
from .landing import LandingFacts, Touchdown
from .reward.reward import LandingEvaluator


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
        flight = info.get("extra_b", {})
        if flight.get("altitude_limit"):
            self.current_decision = LandingDecision(
                status=EpisodeStatus.FAILURE,
                reason="altitude_limit",
                outcome=EpisodeOutcome.OTHER_FAILURE,
            )
            return (
                observation,
                reward,
                terminated,
                truncated,
                {**info, "landing_decision": self.current_decision},
            )
        if (
            self._touchdown is None
            and (left or right)
            and flight.get("phase") != "takeoff"
        ):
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
