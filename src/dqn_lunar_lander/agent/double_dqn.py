import torch
from torch import nn


def double_dqn_next_values(
    online: nn.Module,
    target: nn.Module,
    next_observations: torch.Tensor,
) -> torch.Tensor:
    actions = online(next_observations).argmax(dim=1)
    return target(next_observations).gather(1, actions.unsqueeze(1)).squeeze(1)
