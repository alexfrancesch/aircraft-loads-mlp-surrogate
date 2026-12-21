# MLP Surrogate for Aircraft Lift and Pitching Moment

[![tests](https://github.com/GITHUB_USER/aircraft-loads-mlp-surrogate/actions/workflows/tests.yml/badge.svg)](https://github.com/GITHUB_USER/aircraft-loads-mlp-surrogate/actions/workflows/tests.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A multi-layer perceptron surrogate that replaces RANS CFD for the lift and pitching-moment coefficients of the NASA CRM across the flight envelope.

## Overview

High-fidelity RANS CFD of a full aircraft takes hours per flight condition, which is too slow for design loops or loads databases. This project trains a **multi-layer perceptron (MLP) surrogate** that maps the flight condition $(M_\infty, \alpha_\infty)$ to the lift coefficient $C_L$ and pitching-moment coefficient $C_{My}$ of the NASA CRM. It learns from only 70 CFD samples and predicts in microseconds.

## Method

- **Data:** 70 Latin-hypercube samples; inputs and targets standardised (zero mean, unit variance); 70 / 15 / 15 % train / validation / test split (49 / 10 / 11 samples).
- **Model:** fully connected network, configurable depth/width/activation (`DNNModel`).
- **Training:** Adam, MSE loss, batch size 1, step-decay learning rate; the checkpoint with the lowest validation loss is kept (early-stopping-style model selection).
- **Evaluation:** test-set MAE, MSE, R² and relative errors in physical units; correlation plots and error maps over the flight envelope.
- **Sensitivity study:** epochs, learning rate, depth, width, activation and data split; the automated version is in [surrogate-hyperparameter-tuning](https://github.com/alexfrancesch/surrogate-hyperparameter-tuning).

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

Complete. The saved loss-curve figure comes from the final (150-epoch) sensitivity run.

## Repository structure

```
aircraft-loads-mlp-surrogate/
├── notebooks/aircraft_loads_mlp.ipynb   # the full analysis, with outputs from my runs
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
git clone https://github.com/GITHUB_USER/aircraft-loads-mlp-surrogate.git
cd aircraft-loads-mlp-surrogate
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt  # pinned versions used for the results
pip install -e . --no-deps                               # makes `crm_mlp` importable

pytest                                                   # unit tests, no dataset needed
```

Then supply your data (next section) and open `notebooks/aircraft_loads_mlp.ipynb` in VS Code or Jupyter with the `.venv` kernel. Figures and trained models are written to `workdir/` (git-ignored).

## Data availability

**The dataset is not public and is not distributed with this repository.** It was provided as course material and is referenced here only so the code can be understood and reproduced. To run the notebook, **use your own data in the same format**: see [`data/README.md`](data/README.md) for the exact file layout. Place the files in `data/`, or set `AERO_ML_DATA_DIR` to their folder.

## Related projects

- [transonic-aircraft-loads-eda](https://github.com/GITHUB_USER/transonic-aircraft-loads-eda): Exploratory data analysis of RANS CFD loads on the NASA Common Research Model across the transonic flight envelope.
- [cfd-data-to-pytorch-tensors](https://github.com/GITHUB_USER/cfd-data-to-pytorch-tensors): PyTorch tensor fundamentals (dtypes, broadcasting, NumPy interoperability, devices) applied to preparing aerodynamic data for training.
- [aerofoil-pressure-cnn](https://github.com/GITHUB_USER/aerofoil-pressure-cnn): Convolutional surrogates that predict the surface pressure distribution of 1,000 aerofoils, integrated to lift, drag and moment.
- [aircraft-surface-pressure-gnn](https://github.com/GITHUB_USER/aircraft-surface-pressure-gnn): Graph convolutional networks (PyTorch Geometric) predicting the pressure coefficient on a 78,829-node unstructured CRM surface mesh, integrated to aircraft loads.
- [unsteady-wing-loads-gru](https://github.com/GITHUB_USER/unsteady-wing-loads-gru): Quasi-steady MLP versus one-time-delay GRU models forecasting the unsteady lift and pitching moment of the Benchmark Supercritical Wing in forced pitch-plunge motion.
- [surrogate-hyperparameter-tuning](https://github.com/GITHUB_USER/surrogate-hyperparameter-tuning): Random search and asynchronous successive halving (ASHA) with Ray Tune to tune the depth, width, activation, dropout and learning rate of the CRM loads MLP.

## Acknowledgements

Built during my MEng in Aeronautics & Astronautics at the University of Southampton (module *Machine Learning for Aircraft Applications*). The starting framework (notebook outline and starter code) was provided by the module's teaching team. The experiments, analysis, packaging, tests and documentation are my own.

## License

Code: [MIT](LICENSE). See the note in the licence file about course-provided material and data.
