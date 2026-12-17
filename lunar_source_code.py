"""Run with Python 3.12 and gymnasium[box2d], numpy, torch, matplotlib, imageio-ffmpeg."""

import argparse
import csv
from contextlib import closing
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
from itertools import pairwise
from math import hypot
from pathlib import Path

import gymnasium as gym
import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
import torch
from gymnasium.envs.box2d import lunar_lander as ll
from torch import nn

SEED = 42
EPISODES = 3000
CENTERS = (-0.30, 0.30)
HALF_WIDTH = 0.15
CAPACITY, BATCH = 100_000, 64
WARMUP, DECAY = 5_000, 100_000
GAMMA, LR = 0.99, 0.0005

# DQN network and optimizer
HIDDEN_LAYERS = (128, 128)
ACTIVATION = nn.ReLU
OPTIMIZER = torch.optim.Adam


def seed(name):
    return int.from_bytes(sha256(f"{SEED}:{name}".encode()).digest()[:4], "big")


def training_rng(name):
    return np.random.default_rng(np.random.SeedSequence(seed(name)).spawn(1)[0])


class TwoPads(gym.Wrapper):
    def __init__(self, render_mode=None, extra_b=False):
        super().__init__(gym.make("LunarLander-v3", max_episode_steps=1500 if extra_b else 1000, render_mode=render_mode))
        box = self.observation_space
        self.extra_b = extra_b
        low, high = ([CENTERS[0], 0], [CENTERS[1], 1]) if extra_b else ([CENTERS[0]], [CENTERS[1]])
        self.observation_space = gym.spaces.Box(
            np.append(box.low, np.float32(low)), np.append(box.high, np.float32(high)), dtype=np.float32
        )
        self.targets = training_rng("targets")

    def observation(self, state):
        features = [self.target, self.clear_steps / 5] if self.extra_b else [self.target]
        return np.append(state, np.float32(features))

    def flatten_ground(self):
        """Replace the central Box2D terrain, leaving clearance for both legs."""
        base = self.unwrapped
        width, height = ll.VIEWPORT_W / ll.SCALE, ll.VIEWPORT_H / ll.SCALE
        margin = hypot(ll.LEG_AWAY + ll.LEG_W, ll.LEG_DOWN + ll.LEG_H) / (ll.VIEWPORT_W / 2)
        left = (1 + CENTERS[0] - HALF_WIDTH - margin) * width / 2
        right = (1 + CENTERS[1] + HALF_WIDTH + margin) * width / 2
        old = [poly[0] for poly in base.sky_polys] + [base.sky_polys[-1][1]]
        points = [p for p in old if p[0] < left]
        points += [(left, base.helipad_y), (right, base.helipad_y)]
        points += [p for p in old if p[0] > right]
        for fixture in list(base.moon.fixtures)[1:]:
            base.moon.DestroyFixture(fixture)
        base.sky_polys = []
        for a, b in pairwise(points):
            base.moon.CreateEdgeFixture(vertices=[a, b], density=0, friction=0.1)
            base.sky_polys.append([a, b, (b[0], height), (a[0], height)])
        base.helipad_x1, base.helipad_x2 = [(1 + x) * width / 2 for x in CENTERS]

    def reset(self, *, seed=None, options=None):
        state, info = self.env.reset(seed=seed)
        self.flatten_ground()
        self.target = (options or {}).get("target")
        if self.target is None:
            self.target = CENTERS[int(self.targets.random() >= 0.5)]
        if self.extra_b:
            self.ground_start(state)
        return self.observation(state), info

    def ground_start(self, state):
        base = self.unwrapped
        ship = base.lander
        foot = min((leg.transform * v).y for leg in base.legs
                   for fixture in leg.fixtures for v in fixture.shape.vertices)
        dx = ll.VIEWPORT_W / (2 * ll.SCALE) - ship.position.x
        dy = base.helipad_y - foot
        for body in (ship, *base.legs):
            body.position = (body.position.x + dx, body.position.y + dy)
            body.linearVelocity, body.angularVelocity, body.awake = (0, 0), 0, True
        for leg in base.legs:
            leg.ground_contact = True
        base.game_over, base.prev_shaping = False, None
        height = ship.position.y - base.helipad_y
        self.map_height = ll.VIEWPORT_H / ll.SCALE - base.helipad_y
        self.start_y = (height - ll.LEG_DOWN / ll.SCALE) / (ll.VIEWPORT_H / ll.SCALE / 2)
        state[:] = [0, self.start_y, 0, 0, ship.angle, 0, 1, 1]
        self.spawn = self.peak = height / self.map_height
        self.clear_steps, self.landing = 0, False

    def launch(self, state, reward, done, timeout, contact):
        base = self.unwrapped
        clear = not contact and float(state[1]) - self.start_y >= 0.10
        self.clear_steps = self.clear_steps + 1 if clear else 0
        if self.clear_steps == 5 and not timeout:
            reward += 10
        elif not base.lander.awake:
            base.lander.awake, done, reward = True, False, 0.0
        if not timeout and state[6] and state[7] and max(abs(state[[2, 3, 5]])) <= 0.1:
            reward -= 1
        return reward, done

    def ground_step(self, state, reward, done, timeout, had_potential):
        base = self.unwrapped
        # Reconcile contact flags with Box2D and Gym's +10 potential per leg.
        for i, leg in enumerate(base.legs, 6):
            touching = any(e.other == base.moon and e.contact.touching for e in leg.contacts)
            correction = 10.0 * (int(touching) - int(state[i]))
            leg.ground_contact = touching
            state[i] = float(touching)
            base.prev_shaping += correction
            if had_potential and not done:
                reward += correction
        if base.game_over or abs(state[0]) >= 1:
            return reward, done, timeout
        height = (base.lander.position.y - base.helipad_y) / self.map_height
        if height >= 1:
            return -100.0, True, False
        contact = bool(state[6] or state[7])
        if self.clear_steps < 5:
            reward, done = self.launch(state, reward, done, timeout, contact)
        # Only new peaks earn ascent credit. Touchdown permanently ends this phase.
        self.landing |= self.clear_steps == 5 and contact
        if not timeout and not self.landing and abs(state[0]) <= HALF_WIDTH:
            gain = max(0, min(height, 0.60) - self.peak)
            reward += 50 * gain / (0.60 - self.spawn)
            if self.clear_steps == 5 and self.peak < 0.60 <= height:
                reward += 25
        self.peak = max(self.peak, height)
        return reward - int(height > 0.80), done, timeout

    def step(self, action):
        base = self.unwrapped
        had_potential = base.prev_shaping is not None
        state, reward, terminated, truncated, info = self.env.step(action)
        if self.extra_b:
            reward, terminated, truncated = self.ground_step(
                state, reward, terminated, truncated, had_potential
            )
        x, _, vx, vy, angle, omega, left, right = state
        resting = terminated and not base.game_over and abs(x) < 1 and not base.lander.awake
        resting = resting and (not self.extra_b or self.landing)
        low, high = self.target - HALF_WIDTH, self.target + HALF_WIDTH
        inside = bool(np.float32(low) <= x <= np.float32(high))
        success = bool(resting and inside and left and right
                       and abs(angle) <= np.float32(np.deg2rad(10))
                       and max(abs(vx), abs(vy), abs(omega)) <= np.float32(0.1))
        if success:
            reward += 200
        elif resting and not inside:
            reward -= 100
        info["success"] = success
        return self.observation(state), float(reward), terminated, truncated, info


class SuccessfulFlights:
    """Replay actual actions, including exploratory moves, only after success."""

    def __init__(self, extra_b=False):
        self.extra_b = extra_b
        self.folder = Path("results") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.folder.mkdir(parents=True)
        self.log = self.folder / "successes.csv"
        self.rows = []
        self.fields = ("phase", "episode", "reward", "target", "video")
        self.log.write_text(",".join(self.fields) + "\n", encoding="utf-8")
        print(f"Success log: {self.log.resolve()}")

    def save(self, phase, episode, reward, pad, reset_seed, actions):
        side = "Left" if pad == CENTERS[0] else "Right"
        path = self.folder / f"{phase}_{episode:04d}_{side}.mp4"
        with TwoPads(render_mode="rgb_array", extra_b=self.extra_b) as replay:
            replay.reset(seed=reset_seed, options={"target": pad})
            fps = replay.metadata["render_fps"]
            writer = imageio_ffmpeg.write_frames(
                str(path), (ll.VIEWPORT_W, ll.VIEWPORT_H), fps=fps, codec="libx264",
                macro_block_size=1, quality=7,
            )
            with closing(writer):
                writer.send(None)
                writer.send(self.frame(replay, pad))
                total = 0.0
                for step, action in enumerate(actions, 1):
                    _, r, done, timeout, info = replay.step(action)
                    total += r
                    frame = self.frame(replay, pad)
                    writer.send(frame)
                    if done or timeout:
                        break
                for _ in range(fps):
                    writer.send(frame)
        if not (step == len(actions) and info["success"] and abs(total - reward) < 1e-5):
            path.unlink(missing_ok=True)
            raise RuntimeError(f"Replay mismatch for {phase} episode {episode}")
        row = {"phase": phase, "episode": episode, "reward": reward, "target": side, "video": path.name}
        self.rows.append(row)
        with self.log.open("a", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, self.fields).writerow(row)
        print(f"Saved {path}", flush=True)

    @staticmethod
    def frame(env, pad):
        frame = env.render()
        x = round((1 + pad) * ll.VIEWPORT_W / 2)
        y = ll.VIEWPORT_H - round(env.unwrapped.helipad_y * ll.SCALE)
        half = round(HALF_WIDTH * ll.VIEWPORT_W / 2)
        frame[y:y + 5, x - half:x + half] = (0, 150, 255)
        return np.ascontiguousarray(frame)

    def summary(self):
        if not self.rows:
            print("No successful landing. No best episode or video.")
            return
        ranked = sorted(self.rows, key=lambda r: r["reward"], reverse=True)
        selected = []
        for side in ("Left", "Right"):
            selected.extend([r for r in ranked if r["target"] == side][:2])
        selected.extend([r for r in ranked if r not in selected][:1])

        folder = self.folder / "best-result-video"
        folder.mkdir(exist_ok=True)
        for row in selected:
            path = self.folder / row["video"]
            saved = path.rename(folder / path.name)
            row["video"] = saved.relative_to(self.folder).as_posix()

        # Only remove clips created by this run, never paths read from disk.
        temp = self.log.with_suffix(".tmp")
        with temp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, self.fields)
            writer.writeheader()
            for row in self.rows:
                if row not in selected and row["video"]:
                    (self.folder / row["video"]).unlink(missing_ok=True)
                    row["video"] = ""
                writer.writerow(row)
        temp.replace(self.log)

        left = sum(r["target"] == "Left" for r in selected)
        print(f"Selected {len(selected)}/5: Left {left}, Right {len(selected) - left}")
        print(f"Folder: {folder.resolve()}")
        if len(selected) < 5:
            print("Incomplete set: need five successes with at least two per side.")
        best = ranked[0]
        print(f"Best successful episode: {best['phase']} #{best['episode']} | "
              f"{best['target']} | Reward {best['reward']:.2f}")
        print(f"Video: {(self.folder / best['video']).resolve()}")


def evaluation_schedule():
    rng = np.random.default_rng(seed("evaluation"))
    pads = [CENTERS[0]] * 10 + [CENTERS[1]] * 10
    rng.shuffle(pads)
    return [(int(rng.integers(2**32, dtype=np.uint32)), pad) for pad in pads]


@torch.no_grad()
def choose_action(model, state, rng=None, epsilon=0.0):
    if epsilon > 0 and rng.random() < epsilon:
        return int(rng.integers(4))
    return model(torch.from_numpy(state).unsqueeze(0)).argmax(1).item()


def evaluate(env, model, flights):
    hits = {pad: 0 for pad in CENTERS}
    returns = []
    for i, (reset_seed, pad) in enumerate(evaluation_schedule(), 1):
        state, _ = env.reset(seed=reset_seed, options={"target": pad})
        total, history = 0.0, bytearray()
        done = timeout = False
        while not (done or timeout):
            action = choose_action(model, state)
            history.append(action)
            state, reward, done, timeout, info = env.step(action)
            total += reward
        if info["success"]:
            flights.save("evaluation", i, total, pad, reset_seed, history)
            hits[pad] += 1
        returns.append(total)
        print(f"{i:2d}  target={pad:+.2f}  x={state[0]:+.3f}  reward={total:7.2f}"
              f"  success={info['success']}")
    successes, mean = sum(hits.values()), np.mean(returns)
    print(f"Success: {successes}/20 ({successes / 20:.0%})")
    print(f"Left: {hits[CENTERS[0]]}/10   Right: {hits[CENTERS[1]]}/10   Mean reward: {mean:.2f}")
    return successes, mean


def train(env, flights):
    torch.manual_seed(seed("model"))
    layers = []
    inputs = env.observation_space.shape[0]
    for width in HIDDEN_LAYERS:
        layers.extend([nn.Linear(inputs, width), ACTIVATION()])
        inputs = width
    online = nn.Sequential(*layers, nn.Linear(inputs, env.action_space.n))
    target = deepcopy(online).eval()
    optimizer = OPTIMIZER(online.parameters(), lr=LR)
    explore = np.random.default_rng(seed("exploration"))
    replay = np.random.default_rng(seed("replay"))
    resets = training_rng("training_resets")
    # Circular replay storage. A time limit still allows bootstrapping.
    states, next_states = np.empty((2, CAPACITY, *env.observation_space.shape), np.float32)
    actions = np.empty(CAPACITY, np.int64)
    rewards = np.empty(CAPACITY, np.float32)
    terminals = np.empty(CAPACITY, bool)
    steps = updates = 0
    returns, successes = [], []

    for episode in range(1, EPISODES + 1):
        reset_seed = int(resets.integers(2**32, dtype=np.uint32))
        state, _ = env.reset(seed=reset_seed)
        total, history = 0.0, bytearray()
        done = timeout = False
        while not (done or timeout):
            epsilon = 1.0 - 0.95 * np.clip((steps - WARMUP) / DECAY, 0, 1)
            action = choose_action(online, state, explore, epsilon)
            history.append(action)
            nxt, reward, done, timeout, info = env.step(action)
            k = steps % CAPACITY
            states[k], actions[k], rewards[k] = state, action, reward
            next_states[k], terminals[k] = nxt, done
            total += reward
            state = nxt
            steps += 1

            if steps >= WARMUP and steps % 4 == 0:
                ix = replay.choice(min(steps, CAPACITY), BATCH, replace=False)
                q = online(torch.from_numpy(states[ix]))
                chosen = q.gather(1, torch.from_numpy(actions[ix, None])).squeeze(1)
                with torch.no_grad():
                    future = target(torch.from_numpy(next_states[ix])).max(1).values
                    y = torch.from_numpy(rewards[ix]) + GAMMA * future * torch.from_numpy(~terminals[ix])
                loss = nn.functional.smooth_l1_loss(chosen, y)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(online.parameters(), 10.0)
                optimizer.step()
                updates += 1
                if updates % 500 == 0:
                    target.load_state_dict(online.state_dict())

        returns.append(total)
        successes.append(info["success"])
        if info["success"]:
            flights.save("train", episode, total, env.target, reset_seed, history)
        print(
            f"Episode {episode}/{EPISODES}  reward={total:.2f}"
            f"  reward(100)={np.mean(returns[-100:]):.2f}"
            f"  success(100)={np.mean(successes[-100:]):.1%}",
            flush=True,
        )
    return online.eval(), returns


def plot_and_save(returns, folder, extra_b=False):
    episodes = np.arange(1, len(returns) + 1)
    window = min(100, len(returns))
    average = np.convolve(returns, np.ones(window) / window, mode="valid")
    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    ax.plot(episodes, returns, lw=0.6, label="Episode return")
    ax.plot(episodes[window - 1 :], average, label=f"{window}-episode mean")
    ax.set(xlabel="Training episode", ylabel="Total reward")
    ax.grid(alpha=0.2)
    ax.legend()
    mode = "Extra B" if extra_b else "Baseline A"
    fig.suptitle(f"{mode}: two-zone LunarLander DQN")
    fig.savefig(folder / "convergence.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra_b", action="store_true", help="Take off from the ground before landing")
    extra_b = parser.parse_args().extra_b
    flights = SuccessfulFlights(extra_b)
    with TwoPads(extra_b=extra_b) as env:
        model, returns = train(env, flights)
        print(f"Evaluating episode {EPISODES} on 20 held-out flights")
        evaluate(env, model, flights)
    flights.summary()
    plot_and_save(returns, flights.folder, extra_b)
