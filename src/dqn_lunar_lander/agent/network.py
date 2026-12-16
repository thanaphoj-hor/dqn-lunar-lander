import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_layers: tuple[int, ...],
        output_dim: int,
    ):
        super().__init__()
        if input_dim <= 0 or output_dim <= 0 or any(width <= 0 for width in hidden_layers):
            raise ValueError("network dimensions must be positive")
        layers: list[nn.Module] = []
        width = input_dim
        for hidden_width in hidden_layers:
            layers.extend((nn.Linear(width, hidden_width), nn.ReLU()))
            width = hidden_width
        layers.append(nn.Linear(width, output_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.layers(observations)
