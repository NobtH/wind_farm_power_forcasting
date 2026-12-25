"""Training and evaluation utilities — model-agnostic loop."""

import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


# ── Per-epoch train / eval functions ──────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    n_epochs: int,
    lambda_orth: float = 0.0,
) -> float:
    """
    Run one training epoch.

    ``lambda_orth > 0`` activates the orthogonal regularisation term that
    TimeBase returns as a second output from ``forward()``.  Other models
    return a plain tensor; the flag is ignored for them.

    Returns:
        Average MSE loss (without orthogonal term) over the epoch.
    """
    model.train()
    total_loss = 0.0
    pbar = tqdm(
        loader,
        desc=f"  Train E{epoch:03d}/{n_epochs}",
        leave=False,
        unit="batch",
        dynamic_ncols=True,
    )
    for x, y in pbar:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        output = model(x)
        if isinstance(output, tuple):
            pred, orth_loss = output
            mse_loss = criterion(pred, y)
            loss = mse_loss + lambda_orth * orth_loss
        else:
            pred = output
            mse_loss = criterion(pred, y)
            loss = mse_loss

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += mse_loss.item() * x.size(0)
        pbar.set_postfix(batch_mse=f"{mse_loss.item():.5f}")

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Evaluate model on a DataLoader.

    Returns:
        avg_loss : mean MSE over all samples
        preds    : (N_samples, pred_len, n_variates) numpy array
        trues    : (N_samples, pred_len, n_variates) numpy array
    """
    model.eval()
    total_loss = 0.0
    all_pred, all_true = [], []

    pbar = tqdm(loader, desc="  Eval", leave=False, unit="batch", dynamic_ncols=True)
    for x, y in pbar:
        x, y = x.to(device), y.to(device)
        output = model(x)
        pred = output[0] if isinstance(output, tuple) else output
        loss = criterion(pred, y).item()
        total_loss += loss * x.size(0)
        all_pred.append(pred.cpu().numpy())
        all_true.append(y.cpu().numpy())
        pbar.set_postfix(batch_mse=f"{loss:.5f}")

    preds = np.concatenate(all_pred, axis=0)
    trues = np.concatenate(all_true, axis=0)
    return total_loss / len(loader.dataset), preds, trues


# ── Helper: non-overlapping windows ───────────────────────────────────────────

def select_non_overlap_windows(
    preds: np.ndarray,
    trues: np.ndarray,
    valid_indices: np.ndarray,
    pred_len: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select non-overlapping forecast chunks (stride = pred_len)."""
    chunk_sel = np.arange(0, len(valid_indices), pred_len)
    chunk_sel = chunk_sel[chunk_sel < len(preds)]
    return preds[chunk_sel], trues[chunk_sel], chunk_sel


# ── Metric computation ─────────────────────────────────────────────────────────

def inverse_target(
    arr_scaled: np.ndarray,
    turbine_idx: int,
    scaler_y,
) -> np.ndarray:
    """Inverse-transform a single target column from normalized to kW."""
    return arr_scaled * scaler_y.scale_[turbine_idx] + scaler_y.mean_[turbine_idx]


def clip_prediction_kw(arr_kw: np.ndarray, lo: float = 0.0, hi: float = 2000.0) -> np.ndarray:
    return np.clip(arr_kw, lo, hi)


def compute_metrics(
    preds: np.ndarray,
    trues: np.ndarray,
    col_idx: int,
    turbine_idx: int,
    scaler_y,
    pred_min_kw: float = 0.0,
    pred_max_kw: float = 2000.0,
) -> Tuple[float, float, float, float]:
    """
    Compute MSE / MAE / RMSE / MAPE in physical (kW) units.

    Returns:
        (mse, mae, rmse, mape_percent)
    """
    p_kw = clip_prediction_kw(
        inverse_target(preds[:, :, col_idx].ravel(), turbine_idx, scaler_y),
        pred_min_kw,
        pred_max_kw,
    )
    t_kw = inverse_target(trues[:, :, col_idx].ravel(), turbine_idx, scaler_y)

    mse = mean_squared_error(t_kw, p_kw)
    mae = mean_absolute_error(t_kw, p_kw)
    rmse = math.sqrt(mse)
    mape = np.mean(np.abs((t_kw - p_kw) / (np.abs(t_kw) + 1e-6))) * 100
    return mse, mae, rmse, mape


# ── Full training loop ─────────────────────────────────────────────────────────

def run_training(
    model: nn.Module,
    dl_train: DataLoader,
    dl_val: DataLoader,
    device: torch.device,
    pred_len: int,
    ckpt_path: str,
    lr: float = 1e-3,
    epochs: int = 10,
    patience: int = 3,
    lambda_orth: float = 0.0,
) -> Dict:
    """
    Full training loop with early stopping and best-checkpoint saving.

    Returns a history dict: {'train': [...], 'val': [...]}.
    """
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    best_val_loss = float("inf")
    no_improve = 0
    train_losses, val_losses = [], []

    epoch_bar = tqdm(
        range(1, epochs + 1),
        desc=f"H={pred_len}",
        unit="epoch",
        dynamic_ncols=True,
    )

    for epoch in epoch_bar:
        tr_loss = train_one_epoch(
            model, dl_train, optimizer, criterion, device, epoch, epochs, lambda_orth
        )
        vl_loss, _, _ = evaluate(model, dl_val, criterion, device)
        scheduler.step(vl_loss)
        train_losses.append(tr_loss)
        val_losses.append(vl_loss)

        is_best = vl_loss < best_val_loss
        if is_best:
            best_val_loss = vl_loss
            no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_improve += 1

        epoch_bar.set_postfix(
            train=f"{tr_loss:.5f}",
            val=f"{vl_loss:.5f}",
            best=f"{best_val_loss:.5f}",
            es=f"{no_improve}/{patience}",
            flag="✓" if is_best else "",
        )

        if no_improve >= patience:
            tqdm.write(
                f"  [H={pred_len}] Early stop @ epoch {epoch} "
                f"(best val MSE = {best_val_loss:.5f})"
            )
            break

    epoch_bar.close()
    return {"train": train_losses, "val": val_losses}
