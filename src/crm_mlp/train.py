"""Train utilities (extracted from the lab notebook)."""

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data

from .config import device
from .models import DNNModel, print_model_info
from .plotting import plot_train_val_loss


def train_epoch(model: nn.Module, optimizer: torch.optim.Optimizer,
                 input_features: np.ndarray, targets: np.ndarray,
                 train_idxs: np.ndarray, val_idxs: np.ndarray) -> tuple[nn.Module, float, float]:
    """
    Run one training epoch (one pass over the training set, batch size 1)
    followed by one validation pass.

    Returns
    -------
    model : nn.Module
        The model, with updated weights.
    train_loss, val_loss : float
        Mean-squared-error loss averaged over the training / validation sets.
    """
    # -------------------------------
    # Training loop (batch size = 1)
    # -------------------------------
    model.train()
    total_loss = 0.0
    for i in train_idxs:
        x = torch.tensor(input_features[i], dtype=torch.float)
        y = torch.tensor(targets[i], dtype=torch.float)
        data = Data(x=x, y=y).to(device)

        optimizer.zero_grad()
        out = model(data.x)
        loss = F.mse_loss(out.squeeze(), data.y.squeeze())
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    # -------------------------------
    # Validation loop (batch size = 1, no gradient tracking)
    # -------------------------------
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for i in val_idxs:
            x = torch.tensor(input_features[i], dtype=torch.float)
            y = torch.tensor(targets[i], dtype=torch.float)
            data = Data(x=x, y=y).to(device)

            out = model(data.x)
            val_loss += F.mse_loss(out.squeeze(), data.y.squeeze()).item()

    val_loss /= len(val_idxs)
    train_loss = total_loss / len(train_idxs)

    return model, train_loss, val_loss


def train_model(input_features: np.ndarray, targets: np.ndarray, dataset_split_idxs: list,
                 hidden_channels=12, activation: nn.Module | None = None,
                 learn_rate: float = 0.001, epochs: int = 10, train_runon: bool = False,
                 model_folder: str = 'models/', model_name: str = 'best_model.pt'):
    """
    Build, train and checkpoint an MLP model on the training/validation split.

    Parameters
    ----------
    input_features, targets : np.ndarray
        Normalised input and target arrays, from `load_data`.
    dataset_split_idxs : list
        [train_idxs, val_idxs, test_idxs], from `load_data`.
    hidden_channels : int or list of int
        Passed straight to `DNNModel` -- see Section 6.
    activation : nn.Module, optional
        Passed straight to `DNNModel` -- see Section 6.
    learn_rate : float
        Adam optimiser learning rate (Section 2.3 of the notes).
    epochs : int
        Number of passes over the training set. Set to 0 to skip training
        and simply reload a previously saved checkpoint.
    train_runon : bool
        If True, resume training from the existing checkpoint instead of
        starting from randomly-initialised weights.
    model_folder, model_name : str
        Where to save/load the best (lowest validation loss) checkpoint.

    Returns
    -------
    model : nn.Module
        The trained model, with the best validation-loss weights loaded.
    best_model_path : str
        Path to the saved checkpoint.
    """
    print('Generating the ML model...')

    train_idxs, val_idxs, test_idxs = dataset_split_idxs

    # Initialise model, optimizer and learning-rate scheduler.
    model = DNNModel(in_channels=input_features[0].shape[-1],
                      hidden_channels=hidden_channels,
                      out_channels=targets[0].shape[-1],
                      activation=activation)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learn_rate)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer=optimizer, milestones=list(range(50, 1000, 30)), gamma=0.333
    )

    # Print model architecture and parameter count.
    x_example = torch.tensor(input_features[0], dtype=torch.float)
    print_model_info(model, input_data=x_example.to(device))

    # Bookkeeping for the best checkpoint (lowest validation loss so far).
    best_val_loss = float('inf')
    train_losses, val_losses = [], []

    os.makedirs(model_folder, exist_ok=True)
    best_model_path = model_folder + model_name

    if train_runon:
        model.load_state_dict(torch.load(best_model_path))

    if epochs > 0:
        print('Starting training sequence...')
    train_start_time = time.time()
    best_model_state = model.state_dict()

    for epoch in range(epochs):
        epoch_start_time = time.time()

        model, train_loss, val_loss = train_epoch(
            model, optimizer, input_features, targets, train_idxs, val_idxs
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        epoch_duration = time.time() - epoch_start_time
        print(f"Epoch {epoch + 1}/{epochs}, Epoch time: {epoch_duration:.2f} seconds; "
              f"Train size: {len(train_idxs)}, Train Loss: {train_loss:.4f}; "
              f"Val size: {len(val_idxs)}, Val Loss: {val_loss:.4f}.")

        scheduler.step()

        # Keep the checkpoint with the best validation loss seen so far
        # (early-stopping-style model selection).
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict()
            torch.save(best_model_state, best_model_path)

    # Load the best checkpoint (or the pre-existing one, if epochs == 0).
    if epochs == 0:
        best_model_state = torch.load(best_model_path)
    model.load_state_dict(best_model_state)

    train_duration = time.time() - train_start_time
    if epochs > 0:
        print(f"Training completed in {train_duration:.2f} seconds.")
        print(f"Model saved to {best_model_path}")
        plot_train_val_loss(train_losses, val_losses, loss_name='MSE')
    else:
        print(f"Training not requested. Model loaded from {best_model_path}")

    print('Model generation completed successfully.\n')

    return model, best_model_path
