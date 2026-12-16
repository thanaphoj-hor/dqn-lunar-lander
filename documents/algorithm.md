# dqn-lunar-lander · Standard DQN study guide

Study guide for [DRL-02](requirement.md). The measured airborne baseline and its limitations are documented in the [code analysis](code_analysis.md).

## 1. Markov decision process (MDP)

At each step, the agent observes the lander, chooses one engine command, and receives a reward and a new observation. The goal is to maximize expected discounted return. Each episode independently assigns the left or right zone with equal probability.

The baseline has nine inputs: `[x, y, vx, vy, angle, angular_velocity, left_contact, right_contact, target_x]`. The optional `relative_x` configuration appends `target_x - x`; Extra B can independently append normalized `takeoff_progress` for ground-start runs. The input width is derived from the active feature list. The same physical state can require different actions depending on the target. Including `target_x` lets the agent distinguish these cases.

The left zone spans [−0.45, −0.15] and the right zone spans [0.15, 0.45]. The respective centers are −0.3 and +0.3. Both endpoints count. Check crashes first. Horizontal exits and time-limit-only endings are other failures. Require Box2D sleep before evaluating tilt, velocity, contact, and zone criteria under LDG-01.

## 2. Q-learning

Q(s, a) estimates the discounted return from taking action a in state s and then following a greedy policy. A tabular learner updates one entry toward a target y using Q ← Q + α(y − Q). With continuous positions and velocities, a neural network can generalize across nearby observations.

## 3. Bellman equation

The optimal action value satisfies Q*(s, a) = E[r + γ maxₐ′ Q*(s′, a′)], with zero future value at terminal states. Standard DQN approximates this expectation using replay samples.

```text
y = r                                                    if terminated
y = r + γ max_a′ Q_target(s′, a′)                        otherwise (DQN)
y = r + γ Q_target(s′, argmax_a′ Q_online(s′, a′))       otherwise (Double DQN)
```

For example, with r = 2, γ = 0.99 and a maximum next value of 10, the target is 11.9. For a terminal transition it is 2. The discount here is illustrative.

Under REW-01, r includes Gymnasium’s original reward. Add 200 once for a successful landing or subtract 100 once for a non-crash landing outside the assigned zone even when unsafe. The baseline uses Gymnasium's original distance shaping. The implemented `target_relative` mode replaces its center-distance signal with a target-relative potential by adding the change in `100 × (hypot(x, y) - hypot(x - target_x, y))` on each nonterminal step. Extra B adds configurable reward for each new episode-high altitude while inside the center area, a one-time takeoff bonus, a one-time bonus for reaching the configured center height, and per-step penalties for remaining stationary on the ground or flying above its altitude limit. Log base return, shaping correction, and landing adjustment separately; their sum is the reported episode return. Both target-relative shaping and the relative observation are configurable, but their performance still needs controlled runs; see [future work](future-work.md).

## 4. Network architecture

The PyTorch baseline uses nine inputs, two fully connected hidden layers with 128 units and ReLU each, and four linear outputs (18,308 trainable parameters per network). Optional `relative_x` and Extra B progress features increase the input width. A 256 × 256 network remains a future comparison. Output indices 0–3 correspond to no thrust, left orientation engine, main engine, and right orientation engine. Read input width from `env.observation_space.shape[0]` and output width from `env.action_space.n` after wrapping. Check them against the configuration. Before loading weights, compare the saved algorithm, layer sizes, and ordered feature names with the active model and environment. A `target_y` input cannot substitute for `relative_x`. Each output estimates a return, which can be negative. No softmax is needed.

## 5. Experience replay

Store (observation, action, reward, next observation, terminated, truncated) in a bounded buffer. Sample random minibatches to reuse past experience and reduce correlations between consecutive steps. Store the final observation before resetting the environment.

## 6. Target network

Initialize the target network from the online network. Keep its weights fixed between periodic copies from the online network. This slows changes to the learning target. In standard DQN, the target network both selects and evaluates the maximizing next action. In Double DQN, the online network selects the next action and the target network evaluates it. Select the calculation with `dqn.algorithm`; controlled performance comparisons remain future work.

## 7. Epsilon-greedy exploration

With probability ε, sample a random action. Otherwise choose the largest online Q-value. Reduce ε during training. For evaluation, use a greedy policy with ε = 0 and freeze learning.

## 8. Loss function

For each sample, select the online output for the action actually taken. Compute y without gradients. The baseline loss is the minibatch mean of Smooth L1 between the selected output and y. It penalizes small errors quadratically and large errors linearly. Use Adam to update only the online network.

## 9. Training loop

1. Reset the wrapped environment and read the assigned target.
2. Choose an action using the exploration policy and step the environment.
3. Store the transition and add its full reward to the episode return.
4. Once replay has enough samples, train on minibatches and periodically refresh the target network.
5. Repeat until termination or truncation. A time-limit truncation ends the episode but still allows bootstrapping from the final observation unless the task also terminated.
6. Log return, assigned side, and landing outcome. Start the next episode.

Select the best checkpoint on a fixed, balanced validation set using target success rate, then mean return, then the earlier checkpoint. Keep validation seeds separate from the official 20 cases. See [ARC-12](architecture.md) for the training pipeline.

For the presentation, show reward and target success together. A safe landing on the wrong side is a failure even if the episode return is high. Report successful landings out of 20 evaluation episodes and show five successes covering both sides.

## 10. Hyperparameters

Use the [approved baseline settings](hyperparameters.md) and record the effective values for each run.

| Setting | What it controls |
|---|---|
| Adam learning rate | Size of parameter updates |
| Discount γ | Weight of future rewards |
| Replay capacity and warm-up | History retained and when learning starts |
| Batch size and update frequency | Samples and updates per training step |
| Target copy interval | How long target weights remain fixed |
| Initial ε, final ε, and decay duration | Exploration schedule |
| Training budget and random seeds | Run length and reproducibility |
