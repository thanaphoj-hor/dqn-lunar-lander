"""Check the base environment, Q-value output, plotting and MP4 recording."""
from pathlib import Path
from tempfile import TemporaryDirectory

import gymnasium as gym
import torch
from matplotlib.figure import Figure

with TemporaryDirectory() as folder:
    path = Path(folder)
    env = gym.make("LunarLander-v3", continuous=False, render_mode="rgb_array")
    env = gym.wrappers.RecordVideo(env, str(path / "video"), episode_trigger=lambda i: True)
    try:
        obs, _ = env.reset(seed=42)
        assert obs.shape == (8,) and env.action_space.n == 4
        layer = torch.nn.Linear(8, 4)
        assert layer(torch.as_tensor(obs)).shape == (4,)
        rewards = []
        for _ in range(30):
            obs, reward, terminated, truncated, _ = env.step(0)
            rewards.append(reward)
            if terminated or truncated:
                break
    finally:
        env.close()
    video = next(path.rglob("*.mp4"))
    assert video.stat().st_size > 0
    fig = Figure()
    fig.subplots().plot(rewards)
    fig.savefig(path / "test.png")
    print("OK: LunarLander-v3, 4 actions, PyTorch, MP4 and PNG")
