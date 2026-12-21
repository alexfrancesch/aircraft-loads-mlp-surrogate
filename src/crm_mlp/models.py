"""Models utilities (extracted from the lab notebook)."""

import torch
import torch.nn as nn
from torchinfo import summary


class DNNModel(nn.Module):
    """
    Fully-connected feed-forward neural network (multi-layer perceptron).

    Maps `in_channels` input features through one or more hidden layers,
    each followed by a nonlinear activation (Section 2.5 of the notes),
    to `out_channels` output predictions.

    Parameters
    ----------
    in_channels : int
        Number of input features (here: Mach number and angle of attack, so 2).
    hidden_channels : int or list of int
        Width of each hidden layer. A single int gives one hidden layer;
        a list gives one hidden layer per entry, e.g. `[16, 16]` for two
        hidden layers of width 16. Both the depth (list length) and the
        width (list values) are hyperparameters -- see Section 11.
    out_channels : int
        Number of output targets (here: CL and CMy, so 2).
    activation : nn.Module, optional
        Nonlinear activation applied after every hidden layer. Defaults
        to ReLU; try `nn.Tanh()` or `nn.Sigmoid()` instead (Section 2.5).
    """

    def __init__(self, in_channels: int, hidden_channels, out_channels: int,
                 activation: nn.Module | None = None):
        super().__init__()

        # Allow a single int (one hidden layer) or a list (several hidden layers).
        if isinstance(hidden_channels, int):
            hidden_channels = [hidden_channels]

        self.activ_fn = activation if activation is not None else nn.ReLU()

        # Cascade of linear layers: input -> hidden_1 -> ... -> hidden_n -> output.
        layer_sizes = [in_channels] + list(hidden_channels)
        self.hidden_layers = nn.ModuleList([
            nn.Linear(layer_sizes[i], layer_sizes[i + 1])
            for i in range(len(layer_sizes) - 1)
        ])
        self.lin_out = nn.Linear(layer_sizes[-1], out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: cascade of (linear -> activation) blocks, then a linear output layer."""
        for layer in self.hidden_layers:
            x = self.activ_fn(layer(x))
        return self.lin_out(x)


def print_model_info(model: nn.Module, input_data: torch.Tensor | None = None) -> None:
    """Print a human-readable summary of a model's architecture and parameters."""
    print('NN basic model info:')
    print(model)

    if input_data is not None:
        print('Detailed model info:')
        print(summary(model, input_data=input_data))

    print('Model parameters:')
    for name, param in model.named_parameters():
        print(f"{name}: requires_grad={param.requires_grad}, shape={param.shape}")
