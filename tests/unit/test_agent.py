from pathlib import Path

import numpy as np
import pytest
import torch

from dqn_lunar_lander.agent import DQNAgent, QNetwork, ReplayBuffer, TransitionBatch
from dqn_lunar_lander.config import ConfigManager

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def config():
    return ConfigManager.load(ROOT / "configs")


def make_batch(
    *,
    observations=None,
    next_observations=None,
    actions=None,
    rewards=None,
    terminated=None,
    truncated=None,
):
    return TransitionBatch(
        observations=np.zeros((2, 9), dtype=np.float32)
        if observations is None
        else observations,
        actions=np.array([0, 1], dtype=np.int64) if actions is None else actions,
        rewards=np.array([2, 2], dtype=np.float32) if rewards is None else rewards,
        next_observations=np.zeros((2, 9), dtype=np.float32)
        if next_observations is None
        else next_observations,
        terminated=np.array([True, False]) if terminated is None else terminated,
        truncated=np.array([False, True]) if truncated is None else truncated,
    )


def test_q_network_has_approved_architecture_and_output_shape(config):
    network = QNetwork(
        config.dqn.input_dim,
        config.dqn.hidden_layers,
        config.dqn.output_dim,
    )
    output = network(torch.zeros(5, 9))

    assert output.shape == (5, 4)
    assert sum(parameter.numel() for parameter in network.parameters()) == 18_308


def test_action_selection_and_epsilon_schedule(config):
    agent = DQNAgent(
        config.dqn,
        config.training,
        observation_dim=9,
        action_count=4,
        seed=7,
        exploration_seed=9,
    )
    with torch.no_grad():
        for parameter in agent.online.parameters():
            parameter.zero_()
        agent.online.layers[-1].bias.copy_(torch.tensor([0.0, 1.0, 2.0, 3.0]))

    observation = np.zeros(9, dtype=np.float32)
    assert agent.select_action(observation, epsilon=0) == 3
    assert agent.select_action(observation, epsilon=1) in range(4)
    assert agent.epsilon(0) == 1
    assert agent.epsilon(config.dqn.warmup_steps) == 1
    assert agent.epsilon(config.dqn.warmup_steps + 50_000) == pytest.approx(0.525)
    assert agent.epsilon(config.dqn.warmup_steps + 100_000) == pytest.approx(0.05)

    validated = DQNAgent(
        config.dqn,
        config.training,
        observation_dim=9,
        action_count=4,
        seed=7,
        exploration_seed=9,
    )
    rng_state = validated._rng.bit_generator.state
    validated.select_action(observation, epsilon=0.0)
    assert validated._rng.bit_generator.state == rng_state


def test_target_calculation_bootstraps_truncation_but_not_termination(config):
    agent = DQNAgent(
        config.dqn,
        config.training,
        observation_dim=9,
        action_count=4,
        seed=7,
    )
    with torch.no_grad():
        for parameter in agent.target.parameters():
            parameter.zero_()
        agent.target.layers[-1].bias.fill_(10)

    targets = agent.compute_targets(make_batch())
    assert targets.tolist() == pytest.approx([2.0, 11.9])
    assert all(parameter.grad is None for parameter in agent.target.parameters())


def test_double_dqn_uses_online_argmax_and_target_value(config):
    dqn = config.dqn.model_copy(update={"algorithm": "double_dqn"})
    agent = DQNAgent(
        dqn,
        config.training,
        observation_dim=9,
        action_count=4,
        seed=7,
    )
    with torch.no_grad():
        for parameter in agent.online.parameters():
            parameter.zero_()
        for parameter in agent.target.parameters():
            parameter.zero_()
        agent.online.layers[-1].bias.copy_(torch.tensor([0.0, 5.0, 4.0, 0.0]))
        agent.target.layers[-1].bias.copy_(torch.tensor([1.0, 2.0, 10.0, 3.0]))

    targets = agent.compute_targets(make_batch())

    assert targets.tolist() == pytest.approx([2.0, 3.98])


def test_replay_wraparound_sampling_and_state_restore():
    buffer = ReplayBuffer(3, (2,), seed=11, action_count=4)
    observation = np.array([0, 0], dtype=np.float32)
    for action in range(4):
        source = observation.copy()
        buffer.add(
            source,
            action,
            float(action),
            observation + 1,
            action == 0,
            action == 1,
        )
        source[:] = 99

    state = buffer.state_dict()
    restored = ReplayBuffer(3, (2,), seed=99, action_count=4)
    restored.load_state_dict(state)
    batch = buffer.sample(3)
    restored_batch = restored.sample(3)

    assert buffer.size == 3
    assert buffer.position == 1
    assert set(batch.actions.tolist()) == {1, 2, 3}
    assert np.array_equal(batch.actions, restored_batch.actions)
    assert np.array_equal(batch.observations, restored_batch.observations)
    assert np.array_equal(batch.truncated, restored_batch.truncated)


def test_replay_rejects_insufficient_samples_and_preserves_input_copy():
    buffer = ReplayBuffer(4, (2,), seed=1)
    observation = np.array([1, 2], dtype=np.float32)
    buffer.add(observation, 0, 1.0, observation, False, False)
    observation[0] = 9

    with pytest.raises(ValueError, match="cannot sample"):
        buffer.sample(2)
    assert buffer.observations[0, 0] == 1


def test_dqn_update_changes_online_and_copies_target_on_schedule(config):
    dqn = config.dqn.model_copy(update={"target_copy_every_updates": 2})
    agent = DQNAgent(
        dqn,
        config.training,
        observation_dim=9,
        action_count=4,
        seed=5,
    )
    original = [parameter.detach().clone() for parameter in agent.online.parameters()]
    target_original = [parameter.detach().clone() for parameter in agent.target.parameters()]

    first_metrics = agent.update(make_batch())
    assert first_metrics.update_index == 1
    assert len(first_metrics.q_value_percentiles) == 3
    assert any(
        not torch.equal(before, after)
        for before, after in zip(original, agent.online.parameters())
    )
    assert all(
        torch.equal(before, after)
        for before, after in zip(target_original, agent.target.parameters())
    )

    agent.update(make_batch())
    assert all(
        torch.equal(online, target)
        for online, target in zip(agent.online.parameters(), agent.target.parameters())
    )


def test_non_finite_batch_does_not_update_weights(config):
    agent = DQNAgent(
        config.dqn,
        config.training,
        observation_dim=9,
        action_count=4,
        seed=5,
    )
    original = [parameter.detach().clone() for parameter in agent.online.parameters()]
    next_observations = np.zeros((2, 9), dtype=np.float32)
    next_observations[0, 0] = np.inf

    with pytest.raises(FloatingPointError, match="non-finite"):
        agent.update(make_batch(next_observations=next_observations))
    assert agent.update_count == 0
    assert all(
        torch.equal(before, after)
        for before, after in zip(original, agent.online.parameters())
    )
