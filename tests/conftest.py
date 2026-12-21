"""Shared pytest fixtures: headless plotting and an isolated working directory."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_workdir(tmp_path, monkeypatch):
    """Run every test in a temporary folder (the lab code saves figures and
    model checkpoints to the current directory) and never open plot windows."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    yield
    plt.close("all")
