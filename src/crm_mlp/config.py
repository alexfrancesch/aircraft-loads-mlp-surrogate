"""Runtime configuration shared by all modules: compute device and random seed."""

import torch

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

# Fix the random seeds so that results are reproducible from run to run.
SEED = 42
