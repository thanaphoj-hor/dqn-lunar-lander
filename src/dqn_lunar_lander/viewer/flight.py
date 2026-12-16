from dataclasses import dataclass

import torch

from ..agent import QNetwork
from ..config import ConfigManager
from ..env import EnvironmentFactory, EpisodeCase, TargetSide
from ..training.checkpoint import load_checkpoint, verify_features
from ..training.run_directory import RunDirectory
from ..training.schedules import diagnostic_seeds


@dataclass
class Score:
    completed: int = 0
    safe: int = 0
    successes: int = 0

    def add(self, decision):
        self.completed += 1
        self.safe += int(decision.safe_landing)
        self.successes += int(decision.target_success)


class Flight:
    """Keep physics, counters and inference isolated from training."""

    def __init__(self, path):
        self.run = RunDirectory.open_existing(path)
        self.config = ConfigManager.restore(path)
        dqn = self.config.dqn
        self.policy = QNetwork(dqn.input_dim, dqn.hidden_layers, dqn.output_dim).eval()
        self.env = EnvironmentFactory(self.config).create(
            "test", render_mode="rgb_array"
        )
        self.fps = self.env.metadata["render_fps"]
        self.score = Score()
        self.version = None
        self.replay = None

    def load(self, name):
        path = self.run.path / "checkpoints" / f"{name}.pt"
        if not path.is_file():
            return False
        stat = path.stat()
        version = (name, stat.st_ino, stat.st_mtime_ns)
        if version == self.version:
            return True
        state = load_checkpoint(path)
        checksum = (self.run.path / "config_checksum.sha256").read_text()
        if state.get("schema_version") != 1 or state["run_id"] != self.run.run_id:
            raise ValueError("Incompatible checkpoint or incorrect run")
        if state["config_checksum"] != checksum:
            raise ValueError("Checkpoint configuration mismatch")
        verify_features(state, self.config.environment.features)
        self.policy.load_state_dict(state["agent"]["online"])
        self.episode = state["completed_episodes"]
        self.version = version
        self.score = Score()
        print(f"Loaded {name} at training episode {self.episode}", flush=True)
        return True

    def cases(self):
        for seed in diagnostic_seeds(self.run, self.config):
            for side in TargetSide:
                yield EpisodeCase(f"preview-{seed}-{side.value}", side, seed)

    def reset(self, case):
        self.obs, info = self.env.reset(options={"episode_case": case})
        self.context = info["episode_context"]
        self.reward = 0.0
        self.mismatch = False
        self.steps = 0
        self.actions = bytearray()
        self.result = None

    @torch.inference_mode()
    def step(self):
        if self.replay is None:
            action = (
                self.policy(torch.from_numpy(self.obs).unsqueeze(0)).argmax().item()
            )
        else:
            action = self.replay["actions"][self.steps]
        self.actions.append(action)
        self.obs, reward, done, timeout, info = self.env.step(action)
        self.steps += 1
        self.reward += reward
        if done or timeout:
            self.result = info["landing_decision"]
            if self.replay is None:
                self.score.add(self.result)
        if self.replay is not None:
            self._check_playback()

    def _check_playback(self):
        recorded_end = self.steps == len(self.replay["actions"])
        if recorded_end != (self.result is not None) or (
            recorded_end and abs(self.reward - self.replay["reward"]) > 1e-4
        ):
            raise ValueError(
                "Replay differs from saved flight. Check environment version."
            )

    def replay_saved(self, row):
        self.replay = row
        self.reset(
            EpisodeCase(f"replay-{row['id']}", TargetSide(row["side"]), row["seed"])
        )

    def close(self):
        self.env.close()
