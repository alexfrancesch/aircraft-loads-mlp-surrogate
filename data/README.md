# Data

**The datasets used in this project are not public and are not included in this repository.**
They were provided as course material for the University of Southampton module *Machine Learning for Aircraft Applications*
and must not be redistributed. This folder is git-ignored (except for this file).

To run the notebook, supply **your own data in the same format**, either by putting the files here
(`data/`) or by pointing the `AERO_ML_DATA_DIR` environment variable at the folder that holds them:

```bash
export AERO_ML_DATA_DIR=/path/to/my/data
```

The unit tests in `tests/` use small synthetic data only, so they run without any dataset.

## Expected format

### `crm_dataset_forces.dat`: CRM integrated aerodynamic loads

Comma-separated text file, one header row, one row per CFD solution (70 rows in the course dataset):

| Column | Meaning |
|---|---|
| `Mach` | free-stream Mach number $M_\infty$ (≈ 0.70 to 0.84) |
| `alpha` | angle of attack $\alpha_\infty$ in degrees (≈ 0 to 5) |
| `CD`, `CS`, `CL` | drag, side-force and lift coefficients |
| `CMx`, `CMy`, `CMz` | rolling, pitching and yawing moment coefficients |

The samples are RANS simulations of the NASA Common Research Model (CRM) wing-body configuration, placed across the $(M_\infty, \alpha_\infty)$ envelope by Latin Hypercube Sampling. Any table with these column names works, e.g. your own CFD, wind-tunnel or panel-code results.
