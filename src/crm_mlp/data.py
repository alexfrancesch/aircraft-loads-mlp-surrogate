"""Data utilities (extracted from the lab notebook)."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .plotting import plot_scatter_dataset_splits, plot_scatter_with_colormap


def load_dataset(file_path: str, inp_idxs: list, targ_idxs: list) -> tuple[np.ndarray, np.ndarray]:
    """
    Load the raw simulation dataset and split it into input and target arrays.

    Supports NumPy (.npy / .npz) and delimited text (.dat / .csv) files.
    For delimited text files, `inp_idxs` and `targ_idxs` are interpreted as
    column *names*; for NumPy files, as column *indices*.

    Parameters
    ----------
    file_path : str
        Path to the dataset file.
    inp_idxs : list
        Column names/indices to use as input features.
    targ_idxs : list
        Column names/indices to use as prediction targets.

    Returns
    -------
    input_features, targets : np.ndarray
        Arrays of shape (N, len(inp_idxs)) and (N, len(targ_idxs)).
    """
    if '.npz' in file_path:
        data = np.load(file_path)['my_data']
        input_features = data[..., inp_idxs]
        targets = data[..., targ_idxs]
    elif '.npy' in file_path:
        data = np.load(file_path, allow_pickle=True)
        input_features = data[..., inp_idxs]
        targets = data[..., targ_idxs]
    elif '.dat' in file_path or '.csv' in file_path:
        data = pd.read_csv(file_path, sep=',', engine='python', header=0)
        input_features = data[inp_idxs].values
        targets = data[targ_idxs].values
    else:
        raise ValueError(f"Unsupported file format for '{file_path}'.")

    return input_features, targets


def np_mean_std(my_array: np.ndarray, axis_to_reduce: tuple = (0, 1)) -> tuple[np.ndarray, np.ndarray]:
    """Compute the mean and standard deviation of an array along given axes."""
    my_mean = np.nanmean(my_array, axis=axis_to_reduce, keepdims=False)
    my_std = np.nanstd(my_array, axis=axis_to_reduce, keepdims=False)

    for axis_to_add in axis_to_reduce:
        my_mean = np.expand_dims(my_mean, axis=axis_to_add)
        my_std = np.expand_dims(my_std, axis=axis_to_add)

    return my_mean, my_std


def normalise_array(my_array: np.ndarray, axis_to_reduce: tuple = (0, 1),
                     my_mean: np.ndarray | None = None,
                     my_std: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardise an array to zero mean and unit standard deviation."""
    if my_mean is None or my_std is None:
        my_mean, my_std = np_mean_std(my_array, axis_to_reduce=axis_to_reduce)

    my_array = (my_array - my_mean) / my_std

    return my_array, my_mean, my_std


def denormalise_array(my_array, my_mean: np.ndarray, my_std: np.ndarray):
    """Invert `normalise_array`, mapping standardised values back to physical units."""
    if isinstance(my_array, list):
        denorm_array = [(my_row * my_std[0]) + my_mean[0] for my_row in my_array]
    else:
        denorm_array = (my_array * my_std) + my_mean

    return denorm_array


def split_dataset(num_samples: int, train_split: float, test_split: float,
                   shuffle_dataset: bool = True, random_state: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split sample indices into training, validation and test subsets.

    The validation fraction is whatever remains after `train_split` and
    `test_split` are accounted for, i.e. `1 - train_split - test_split`.
    """
    indices = np.arange(num_samples)
    train_idxs, temp_idxs = train_test_split(
        indices, train_size=train_split, random_state=random_state, shuffle=shuffle_dataset
    )
    val_idxs, test_idxs = train_test_split(
        temp_idxs, test_size=test_split / (1 - train_split),
        random_state=random_state, shuffle=shuffle_dataset
    )

    print('- Dataset split:')
    print(f'Dataset size: {len(indices)}')
    print(f'Train set size: {len(train_idxs)} ({len(train_idxs) / len(indices):.0%})')
    print(f'Validation set size: {len(val_idxs)} ({len(val_idxs) / len(indices):.0%})')
    print(f'Test set size: {len(test_idxs)} ({len(test_idxs) / len(indices):.0%})')

    return train_idxs, val_idxs, test_idxs


def load_data(data_file: str, normalise_inputs: bool = True, normalise_targets: bool = True,
              train_split: float = 0.7, test_split: float = 0.15,
              shuffle_dataset: bool = False):
    """
    End-to-end data-preparation pipeline: load, visualise, split and
    normalise the CRM aerodynamic-loads dataset.

    Parameters
    ----------
    data_file : str
        Path to the dataset file (see `load_dataset`).
    normalise_inputs, normalise_targets : bool
        Whether to standardise the inputs / targets to zero mean and unit
        standard deviation (see Section 5 discussion above).
    train_split, test_split : float
        Fraction of samples used for training and testing; the remaining
        fraction is used for validation. Exposed here so you can change
        the split as part of Section 11, *Try It Yourself*.
    shuffle_dataset : bool
        Whether to shuffle sample indices before splitting.

    Returns
    -------
    input_features, targets : np.ndarray
        Normalised input and target arrays.
    input_features_stats, targets_stats : list
        [mean, std] used for normalisation, needed later to denormalise
        predictions back into physical units.
    dataset_split_idxs : list
        [train_idxs, val_idxs, test_idxs].
    """
    print('Loading requested data...')

    # Which columns of the dataset are used as inputs and as targets.
    inp_idxs = ['Mach', 'alpha']
    targ_idxs = ['CL', 'CMy']

    input_features, targets = load_dataset(data_file, inp_idxs, targ_idxs)

    # Visualise the design of experiments (DOE) and the raw targets over
    # the flight envelope, before any splitting or normalisation.
    plot_scatter_with_colormap(input_features[..., 0], input_features[..., 1],
                                np.arange(len(input_features)),
                                xlabel='$M_\\infty$', ylabel='$\\alpha_\\infty$',
                                colormap='plasma', legend='DOE samples')
    plot_scatter_with_colormap(input_features[..., 0], input_features[..., 1],
                                targets[..., 0],
                                xlabel='$M_\\infty$', ylabel='$\\alpha_\\infty$',
                                colormap='plasma', legend='dataset $C_L$ ground truth',
                                cmap_limits=(0.2, 0.45))
    plot_scatter_with_colormap(input_features[..., 0], input_features[..., 1],
                                targets[..., 1],
                                xlabel='$M_\\infty$', ylabel='$\\alpha_\\infty$',
                                colormap='plasma', legend='dataset $C_{My}$ ground truth',
                                cmap_limits=(-0.06, -0.02))

    num_samples = input_features.shape[0]
    print('- Dataset info:')
    print(f'Input features size: {input_features.shape}')
    print(f'Target features size: {targets.shape}')

    # Split into train / validation / test index sets.
    train_idxs, val_idxs, test_idxs = split_dataset(
        num_samples, train_split, test_split, shuffle_dataset=shuffle_dataset
    )
    dataset_split_idxs = [train_idxs, val_idxs, test_idxs]

    # Visualise how the split is distributed across the flight envelope.
    ds_splits = [input_features[train_idxs, 0:2], input_features[val_idxs, 0:2],
                 input_features[test_idxs, 0:2]]
    plot_scatter_dataset_splits(ds_splits, color_list=['r', 'g', 'b'],
                                 xlabel='$M_\\infty$', ylabel='$\\alpha_\\infty$',
                                 legend_list=['train', 'val', 'test'],
                                 title='DOE samples split')

    # Normalise inputs and targets (see Section 5 discussion).
    input_features_stats = [0, 1]
    if normalise_inputs:
        input_features, input_feat_mean, input_feat_std = normalise_array(
            input_features, axis_to_reduce=tuple(range(input_features.ndim - 1))
        )
        input_features_stats = [input_feat_mean, input_feat_std]

    targets_stats = [0, 1]
    if normalise_targets:
        targets, targs_mean, targs_std = normalise_array(
            targets, axis_to_reduce=tuple(range(targets.ndim - 1))
        )
        targets_stats = [targs_mean, targs_std]

    print('Data loaded and prepared successfully.\n')

    return input_features, targets, input_features_stats, targets_stats, dataset_split_idxs
