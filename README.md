# MLP Surrogate for Aircraft Lift and Pitching Moment

[![tests](https://github.com/alexfrancesch/aero-ml-lab03-crm-loads-mlp/actions/workflows/tests.yml/badge.svg)](https://github.com/alexfrancesch/aero-ml-lab03-crm-loads-mlp/actions/workflows/tests.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A multi-layer perceptron surrogate that replaces RANS CFD for the lift and pitching-moment coefficients of the NASA CRM across the flight envelope.

> Lab 3 of 7 from the module *Machine Learning for Aircraft Applications* (MEng Aeronautics & Astronautics, University of Southampton).
> Series: [Data exploration](https://github.com/alexfrancesch/aero-ml-lab01-crm-data-exploration) · [PyTorch tensors](https://github.com/alexfrancesch/aero-ml-lab02-pytorch-tensors) · **MLP loads surrogate** · [CNN aerofoil pressure](https://github.com/alexfrancesch/aero-ml-lab04-airfoil-pressure-cnn) · [GNN surface pressure](https://github.com/alexfrancesch/aero-ml-lab05-crm-surface-gnn) · [GRU unsteady loads](https://github.com/alexfrancesch/aero-ml-lab06-bscw-unsteady-loads-gru) · [Hyperparameter optimisation](https://github.com/alexfrancesch/aero-ml-lab07-hyperparameter-optimisation)

## Overview

High-fidelity RANS CFD of a full aircraft takes hours per flight condition, which is too slow for design loops or loads databases. This project trains a **multi-layer perceptron (MLP) surrogate** that maps the flight condition $(M_\infty, \alpha_\infty)$ to the lift coefficient $C_L$ and pitching-moment coefficient $C_{My}$ of the NASA CRM. It learns from only 70 CFD samples and predicts in microseconds.

## Method

- **Data:** 70 Latin-hypercube samples; inputs and targets standardised (zero mean, unit variance); 70 / 15 / 15 % train / validation / test split (49 / 10 / 11 samples).
- **Model:** fully connected network, configurable depth/width/activation (`DNNModel`).
- **Training:** Adam, MSE loss, batch size 1, step-decay learning rate; the checkpoint with the lowest validation loss is kept (early-stopping-style model selection).
- **Evaluation:** test-set MAE, MSE, R² and relative errors in physical units; correlation plots and error maps over the flight envelope.
- **Exercise:** hyperparameter exploration (epochs, learning rate, depth, width, activation, split); see Lab 7 for the automated version.

## Results

> Results are **indicative**: they come from single training runs on a laptop CPU with the course dataset (not public). Expect different numbers with your own data, random seed or hardware.

Baseline: 1 hidden layer of 20 neurons, ReLU, learning rate $10^{-3}$, 300 epochs (about 2 s on a laptop CPU). Test set of 11 unseen flight conditions:

| Target | R² | MAE | Mean error | Worst error |
|---|---|---|---|---|
| $C_L$ | **0.9925** | 4.8e-3 | 1.35 % | 3.6 % |
| $C_{My}$ | **0.9602** | 2.2e-3 | 6.96 % | 38.5 % |

$C_{My}$ is harder: it is small (mean $|C_{My}| \approx 0.04$), so relative errors are inflated near zero. It also depends more non-linearly on the envelope. Halving the training to 150 epochs lowered R² to 0.988 / 0.948.

<p><img src="results/figures/test_CL_correlation_plot.png" width="380" alt="test_CL_correlation_plot"> <img src="results/figures/test_CMy_correlation_plot.png" width="380" alt="test_CMy_correlation_plot"></p><p><img src="results/figures/test_CL_error_plot.png" width="380" alt="test_CL_error_plot"> <img src="results/figures/test_CMy_error_plot.png" width="380" alt="test_CMy_error_plot"></p><p><img src="results/figures/MSE_loss_curve.png" width="380" alt="MSE_loss_curve"> <img src="results/figures/DOE_samples_split_plot.png" width="380" alt="DOE_samples_split_plot"></p>

## Status

Complete. The saved loss-curve figure comes from the final (150-epoch) exercise run.

## Repository structure

```
aero-ml-lab03-crm-loads-mlp/
├── notebooks/03_ml_crm_forces.ipynb   # the lab, with outputs from my runs
├── src/crm_mlp/
│   ├── config.py           # device selection and random seed
│   ├── data.py             # loading, normalisation, train/val/test split
│   ├── models.py           # DNNModel: configurable-depth MLP
│   ├── train.py            # training loop with best-validation checkpointing
│   ├── evaluate.py         # test metrics (MAE, MSE, R², % errors) and diagnostic plots
│   └── plotting.py
├── tests/                  # pytest unit tests on synthetic data (no dataset needed)
├── results/figures/        # selected figures from my runs
├── data/README.md          # dataset format; the data itself is not included
├── requirements.txt        # exact package versions used for the results
├── requirements-dev.txt    # pytest, ruff
├── pyproject.toml          # package metadata, pytest and ruff configuration
└── .github/workflows/      # CI: lint + unit tests on every push
```

## Getting started

Requires Python 3.11+ (results produced with **Python 3.13.13**).

```bash
git clone https://github.com/alexfrancesch/aero-ml-lab03-crm-loads-mlp.git
cd aero-ml-lab03-crm-loads-mlp
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt  # pinned versions used for the results
pip install -e . --no-deps                               # makes `crm_mlp` importable

pytest                                                   # unit tests, no dataset needed
```

Then supply your data (next section) and open `notebooks/03_ml_crm_forces.ipynb` in VS Code or Jupyter with the `.venv` kernel. Figures and trained models are written to `workdir/` (git-ignored).

## Data availability

**The dataset is not public and is not distributed with this repository.** It was provided as course material and is referenced here only so the code can be understood and reproduced. To run the notebook, **use your own data in the same format**: see [`data/README.md`](data/README.md) for the exact file layout. Place the files in `data/`, or set `AERO_ML_DATA_DIR` to their folder.

## Acknowledgements

The lab framework (notebook narrative, exercise structure and starter code) was provided by the teaching team of the University of Southampton module *Machine Learning for Aircraft Applications*. My contributions are the completed exercises and experiments, the analysis of the results, the refactoring of the notebook code into a tested Python package, and the repository tooling (tests, CI, packaging, documentation).

## License

Code: [MIT](LICENSE). See the note in the licence file about course-provided material and data.
