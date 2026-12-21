"""Unit tests for the MLP and a short end-to-end training run on synthetic data."""

import os

import numpy as np
import torch
import torch.nn as nn

from crm_mlp.data import normalise_array, split_dataset
from crm_mlp.evaluate import compute_test_set_loss, evaluate_predictions
from crm_mlp.models import DNNModel
from crm_mlp.train import train_model


def test_mlp_single_and_multiple_hidden_layers():
    one = DNNModel(2, 12, 2)
    two = DNNModel(2, [12, 12], 2, activation=nn.Tanh())
    assert len(one.hidden_layers) == 1 and len(two.hidden_layers) == 2
    assert isinstance(two.activ_fn, nn.Tanh)
    x = torch.randn(5, 2)
    assert one(x).shape == (5, 2) and two(x).shape == (5, 2)
    # parameters: (2*12+12) + (12*2+2) = 62 for the single-layer model
    assert sum(p.numel() for p in one.parameters()) == 62


def _synthetic_problem(n=70):
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.uniform(0.70, 0.84, n), rng.uniform(0.0, 5.0, n)])
    y = np.column_stack([0.22 + 0.045 * x[:, 1], -0.065 + 0.009 * x[:, 1]])   # CL, CMy-like linear trends
    xn, _, _ = normalise_array(x, axis_to_reduce=(0,))
    yn, _, _ = normalise_array(y, axis_to_reduce=(0,))
    return xn, yn


def test_training_reduces_loss_and_saves_checkpoint():
    torch.manual_seed(0)
    x, y = _synthetic_problem()
    split = list(split_dataset(len(x), 0.7, 0.15, shuffle_dataset=True))
    untrained = DNNModel(2, 12, 2)
    _, _, loss_before = compute_test_set_loss(untrained, split[1], x, y)
    model, path = train_model(x, y, split, hidden_channels=12, learn_rate=1e-2, epochs=15)
    _, _, loss_after = compute_test_set_loss(model, split[1], x, y)
    assert os.path.isfile(path)
    assert loss_after < loss_before
    assert loss_after < 0.1


def test_evaluate_predictions_perfect_fit(capsys):
    y = [np.array([0.3, -0.05]), np.array([0.4, -0.04]), np.array([0.35, -0.045])]
    evaluate_predictions(y, y, y_labs=["CL", "CMy"])
    out = capsys.readouterr().out
    assert "R2-score          : 1.0000" in out
    assert "Avg Error (%)     : 0.00%" in out
