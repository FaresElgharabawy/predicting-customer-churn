"""Pure MLP architectures in PyTorch (Chapters 2, 5, 9, 10, 13, 14)."""

from typing import Tuple
import torch
import torch.nn as nn


class Perceptron(nn.Module):
    """Single-layer Perceptron baseline (Chapter 2)."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class ChurnMLP(nn.Module):
    """Pure Sequential Multilayer Perceptron for binary churn prediction."""

    def __init__(
        self,
        input_dim: int,
        hidden_sizes: Tuple[int, ...] = (64, 32),
        dropout: float = 0.3,
    ):
        super().__init__()
        layers = []
        in_features = input_dim

        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_features = hidden_dim

        # Output layer produces raw logits for BCEWithLogitsLoss
        output_layer = nn.Linear(in_features, 1)
        layers.append(output_layer)

        self.network = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        """Apply He initialization to hidden layers and Xavier to output layer."""
        linear_layers = [m for m in self.network if isinstance(m, nn.Linear)]
        for layer in linear_layers[:-1]:
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(linear_layers[-1].weight)
        nn.init.zeros_(linear_layers[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters (Chapter 13)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
