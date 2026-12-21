"""Unit tests for data loading, normalisation and splitting."""

import numpy as np
import pandas as pd
import pytest

from crm_mlp.data import denormalise_array, load_dataset, normalise_array, split_dataset


def test_normalise_gives_zero_mean_unit_std():
    rng = np.random.default_rng(0)
    x = rng.normal(loc=[0.8, 2.5], scale=[0.04, 1.5], size=(70, 2))
    xn, mean, std = normalise_array(x, axis_to_reduce=(0,))
    np.testing.assert_allclose(xn.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(xn.std(axis=0), 1.0, atol=1e-12)
    assert mean.shape == (1, 2) and std.shape == (1, 2)


def test_denormalise_inverts_normalise():
    rng = np.random.default_rng(1)
    x = rng.uniform(size=(30, 2))
    xn, mean, std = normalise_array(x, axis_to_reduce=(0,))
    np.testing.assert_allclose(denormalise_array(xn, mean, std), x)


def test_normalise_reuses_given_statistics():
    x = np.array([[1.0, 2.0], [3.0, 6.0]])
    xn, _, _ = normalise_array(x, axis_to_reduce=(0,), my_mean=np.zeros((1, 2)), my_std=np.ones((1, 2)) * 2)
    np.testing.assert_allclose(xn, x / 2)


@pytest.mark.parametrize("shuffle", [False, True])
def test_split_is_disjoint_and_complete(shuffle):
    train, val, test = split_dataset(70, 0.7, 0.15, shuffle_dataset=shuffle)
    assert (len(train), len(val), len(test)) == (49, 10, 11)   # as reported in the notebook
    allidx = np.concatenate([train, val, test])
    assert len(set(allidx)) == 70 and set(allidx) == set(range(70))


def test_load_dataset_from_csv(tmp_path):
    df = pd.DataFrame({"Mach": [0.7, 0.8], "alpha": [1.0, 2.0], "CL": [0.3, 0.4], "CMy": [-0.05, -0.04]})
    f = tmp_path / "toy.dat"
    df.to_csv(f, index=False)
    x, y = load_dataset(str(f), ["Mach", "alpha"], ["CL", "CMy"])
    assert x.shape == (2, 2) and y.shape == (2, 2)
    np.testing.assert_allclose(y[:, 0], [0.3, 0.4])


def test_load_dataset_rejects_unknown_format(tmp_path):
    with pytest.raises(ValueError):
        load_dataset(str(tmp_path / "data.xyz"), ["a"], ["b"])
