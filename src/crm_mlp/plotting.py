"""Plotting utilities (extracted from the lab notebook)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


def plot_scatter_with_colormap(x, y, z, xlabel: str = 'x', ylabel: str = 'y',
                                colormap: str = 'viridis', legend: str = 'CL',
                                cmap_limits: tuple | None = None) -> None:
    """
    Scatter plot of (x, y) points coloured by a third variable z.

    Used throughout the notebook to visualise a quantity (e.g. CL, CMy,
    or prediction error) over the (Mach, alpha) flight envelope.

    Parameters
    ----------
    x, y : array-like
        Coordinates of the points (e.g. Mach number and angle of attack).
    z : array-like
        Values used to colour each point.
    xlabel, ylabel : str
        Axis labels.
    colormap : str or Colormap
        Name of the matplotlib colormap to use.
    legend : str
        Label used for the colorbar, the plot title, and the saved filename.
    cmap_limits : tuple(float, float), optional
        (vmin, vmax) to fix the colormap range, e.g. so that ground-truth
        and prediction plots share the same colour scale for comparison.
    """
    sc = plt.scatter(x, y, c=z, cmap=colormap, s=100, edgecolor='k',
                      vmin=cmap_limits[0] if cmap_limits else None,
                      vmax=cmap_limits[1] if cmap_limits else None)

    cbar = plt.colorbar(sc)
    cbar.set_label(legend)

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(f'Envelope of {legend}')
    plt.tight_layout()

    # Build a filesystem-safe filename from the legend text.
    plot_fn = "{}_plot.png".format(
        legend.replace('_', '').replace('$', '').replace(' %', '')
              .replace('{', '').replace('}', '').replace(' ', '_')
    )
    plt.savefig(plot_fn)
    plt.show()


def custom_cmap(colors: list[str] = ['red', 'orange', 'green'],
                 name: str = 'RedOrangeGreen') -> LinearSegmentedColormap:
    """Build a custom colormap that interpolates linearly through `colors`."""
    return LinearSegmentedColormap.from_list(name, colors)


def plot_scatter_dataset_splits(ds_list: list, color_list: list[str] = ['r', 'g', 'b'],
                                 xlabel: str = 'x', ylabel: str = 'y',
                                 legend_list: list[str] = ['train', 'val', 'test'],
                                 title: str = 'DOE samples') -> None:
    """
    Scatter plot comparing several subsets of the design of experiments (DOE),
    e.g. to visualise how the train/validation/test split is distributed
    across the flight envelope.

    Parameters
    ----------
    ds_list : list of array-like
        One (N_i, 2) array of (x, y) points per subset.
    color_list, legend_list : list
        Colour and legend label for each subset, matched by position to `ds_list`.
    """
    marker_list = ['o', '^', 's', '<', '+', 'D', '>', 'p', '*', 'x']
    for x_y, color, label, marker in zip(ds_list, color_list, legend_list, marker_list):
        plt.scatter(x_y[..., 0], x_y[..., 1], marker=marker, color=color,
                    s=100, edgecolor='k', label=label, zorder=5)

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.legend()
    plt.grid(zorder=0)

    plot_fn = "{}_plot.png".format(
        title.replace('_', '').replace('$', '').replace(' %', '')
             .replace('{', '').replace('}', '').replace(' ', '_')
    )
    plt.savefig(plot_fn)
    plt.show()


def plot_train_val_loss(train_losses: list[float], val_losses: list[float],
                         loss_name: str = 'MSE', skip_first: int = 3) -> None:
    """
    Plot the training and validation loss curves recorded during training.

    Parameters
    ----------
    train_losses, val_losses : list of float
        Per-epoch loss values, as accumulated by `train_model`.
    loss_name : str
        Name of the loss function, used in the plot title / filename.
    skip_first : int
        Number of initial epochs to omit from the plot, since the loss is
        often very large in the first few epochs and can dominate the
        y-axis scale, making later (more informative) epochs hard to see.
    """
    plt.figure()
    plt.plot(train_losses[skip_first:], label="Train Loss")
    plt.plot(val_losses[skip_first:], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Training and Validation Loss")
    plt.savefig(f"{loss_name + '_' if loss_name else ''}loss_curve.png")
    plt.show()


def plot_predictions_vs_targets(preds, targs, label: str = 'CL') -> None:
    """
    Correlation plot of model predictions against ground-truth targets.

    A perfect model would place every point exactly on the diagonal
    (black) line; the spread around it is a visual measure of error.
    """
    lim_min = np.min((np.min(preds), np.min(targs)))
    lim_max = np.max((np.max(preds), np.max(targs)))
    lims = [lim_min - 0.01 * np.abs(lim_min), lim_max + 0.01 * np.abs(lim_max)]

    plt.figure()
    plt.scatter(targs, preds, c='b', edgecolor='k', label='predictions')
    plt.plot(lims, lims, c='k', linewidth=1, label='perfect prediction')
    plt.xlabel("Ground truth")
    plt.ylabel("Prediction")
    plt.title(f"{label} Predictions vs Targets Correlation")
    plt.legend()
    plt.savefig(f"{label.replace(' ', '_')}_correlation_plot.png")
    plt.show()
