"""Evaluate utilities (extracted from the lab notebook)."""

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch_geometric.data import Data

from .config import device
from .data import denormalise_array
from .plotting import (
    custom_cmap,
    plot_predictions_vs_targets,
    plot_scatter_with_colormap,
)


def compute_test_set_loss(model: nn.Module, test_idxs: np.ndarray,
                           input_features: np.ndarray, targets: np.ndarray,
                           set_name: str = 'test'):
    """Run the model over `test_idxs` and return predictions, targets and the mean loss."""
    model.eval()
    test_loss = 0.0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for i in test_idxs:
            x = torch.tensor(input_features[i], dtype=torch.float)
            y = torch.tensor(targets[i], dtype=torch.float)
            data = Data(x=x, y=y).to(device)

            out = model(data.x)
            all_preds.append(out.squeeze(0).to('cpu').numpy())
            all_targets.append(data.y.squeeze(0).to('cpu').numpy())

            test_loss += F.mse_loss(out.squeeze(), data.y.squeeze()).item()

    test_loss /= len(test_idxs)
    print(f"Final {set_name} dataset Loss: {test_loss:.4f}")

    return all_preds, all_targets, test_loss


def evaluate_predictions(y_true, y_pred, y_labs: list[str]) -> None:
    """
    Print MAE, MSE, R2-score, and average/worst percentage error for each
    predicted variable, comparing predictions against ground truth.

    Parameters
    ----------
    y_true, y_pred : list of np.ndarray
        Ground-truth and predicted values, one array per sample.
    y_labs : list of str
        Name of each output variable (e.g. ['CL', 'CMy']), for the printout.
    """
    m = len(y_true)
    v = y_true[0].shape[-1]

    assert len(y_true) == len(y_pred), \
        f"Mismatch in number of samples: {len(y_true)} true vs {len(y_pred)} predicted!"
    assert y_pred[0].shape[-1] == v, \
        f"Mismatch in number of variables: {v} true vs {y_pred[0].shape[-1]} predicted!"
    assert len(y_labs) == v, \
        f"Mismatch between labels and number of variables: {v} variables vs {len(y_labs)} labels!"

    # Flatten predictions/targets per variable, across all samples.
    flat_true = [[] for _ in range(v)]
    flat_pred = [[] for _ in range(v)]
    for yt_j, yp_j in zip(y_true, y_pred):
        assert yt_j.shape == yp_j.shape, "Shape mismatch in sample"
        for i in range(v):
            flat_true[i].extend(yt_j[..., i].flatten())
            flat_pred[i].extend(yp_j[..., i].flatten())

    for i in range(v):
        true = np.array(flat_true[i])
        pred = np.array(flat_pred[i])

        mae = mean_absolute_error(true, pred)
        mse = mean_squared_error(true, pred)
        r2 = r2_score(true, pred)

        with np.errstate(divide='ignore', invalid='ignore'):
            percent_errors = np.abs(pred - true) / np.abs(np.where(true != 0, true, 1e-8)) * 100
            avg_percent_error = np.mean(percent_errors)
            worst_percent_error = np.max(percent_errors)

        print(f"\nVariable {y_labs[i]} Evaluation:")
        print(f"  Mean Abs True     : {np.mean(np.abs(true)):.4f}")
        print(f"  Mean Abs Pred     : {np.mean(np.abs(pred)):.4f}")
        print(f"  MAE               : {mae:.1e}")
        print(f"  MSE               : {mse:.1e}")
        print(f"  R2-score          : {r2:.4f}")
        print(f"  Avg Error (%)     : {avg_percent_error:.2f}%")
        print(f"  Worst Error (%)   : {worst_percent_error:.2f}%")


def test_model(model: nn.Module, model_path: str, input_features: np.ndarray,
               targets: np.ndarray, input_features_stats: list, targets_stats: list,
               test_idxs: np.ndarray, targ_label: str = 'test') -> None:
    """
    Evaluate a trained model on a given subset of the data (typically the
    held-out test set) and produce accuracy metrics and diagnostic plots.
    """
    print('Testing the model accuracy...')

    if model_path:
        model.load_state_dict(torch.load(model_path))

    test_start_time = time.time()
    all_preds, all_targs, test_loss = compute_test_set_loss(
        model, test_idxs, input_features, targets, set_name=targ_label
    )

    # Denormalise inputs, predictions and targets back to physical units.
    input_features = denormalise_array(input_features, input_features_stats[0], input_features_stats[1])
    all_preds = np.array(denormalise_array(all_preds, targets_stats[0], targets_stats[1]))
    all_targs = np.array(denormalise_array(all_targs, targets_stats[0], targets_stats[1]))

    test_duration = time.time() - test_start_time
    print(f"- {targ_label.title()} set of {len(test_idxs)} cases predicted in {test_duration:.2f} seconds.")

    all_errs = np.abs((all_preds - all_targs) / all_targs)

    evaluate_predictions(all_targs, all_preds, y_labs=['CL', 'CMy'])

    # Correlation plots (prediction vs ground truth).
    plot_predictions_vs_targets(all_preds[..., 0], all_targs[..., 0], label=f'{targ_label} CL')
    plot_predictions_vs_targets(all_preds[..., 1], all_targs[..., 1], label=f'{targ_label} CMy')

    # Envelope plots: ground truth, prediction, and error, over (Mach, alpha).
    x = input_features[test_idxs, 0]
    y = input_features[test_idxs, 1]
    xlabel, ylabel = '$M_\\infty$', '$\\alpha_\\infty$'
    error_cmap = custom_cmap(colors=['green', 'orange', 'red'], name='GreenOrangeRed')

    plot_scatter_with_colormap(x, y, all_targs[..., 0], xlabel=xlabel, ylabel=ylabel,
                                colormap='plasma', legend=f'{targ_label} $C_L$ ground truth',
                                cmap_limits=(0.2, 0.45))
    plot_scatter_with_colormap(x, y, all_preds[..., 0], xlabel=xlabel, ylabel=ylabel,
                                colormap='plasma', legend=f'{targ_label} $C_L$ prediction',
                                cmap_limits=(0.2, 0.45))
    plot_scatter_with_colormap(x, y, all_errs[..., 0] * 100, xlabel=xlabel, ylabel=ylabel,
                                colormap=error_cmap, legend=f'{targ_label} $C_L$ error %',
                                cmap_limits=(0, 25))

    plot_scatter_with_colormap(x, y, all_targs[..., 1], xlabel=xlabel, ylabel=ylabel,
                                colormap='plasma', legend=f'{targ_label} $C_{{My}}$ ground truth',
                                cmap_limits=(-0.06, -0.02))
    plot_scatter_with_colormap(x, y, all_preds[..., 1], xlabel=xlabel, ylabel=ylabel,
                                colormap='plasma', legend=f'{targ_label} $C_{{My}}$ prediction',
                                cmap_limits=(-0.06, -0.02))
    plot_scatter_with_colormap(x, y, all_errs[..., 1] * 100, xlabel=xlabel, ylabel=ylabel,
                                colormap=error_cmap, legend=f'{targ_label} $C_{{My}}$ error %',
                                cmap_limits=(0, 25))

    print('Model testing completed successfully.\n')
