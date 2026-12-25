"""Plotting utilities for training curves, forecast visualization, and metrics."""

import os
from typing import Dict, List, Optional

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import TSDataset
from src.training.trainer import evaluate, inverse_target, clip_prediction_kw, select_non_overlap_windows


def plot_data_splits(
    df_all: pd.DataFrame,
    turbines: List[str],
    target: str,
    n_train: int,
    n_val: int,
    save_path: Optional[str] = None,
) -> None:
    """Plot target time series with train / val / test region highlights."""
    fig, axes = plt.subplots(len(turbines), 1, figsize=(16, 10), sharex=True)
    split1 = df_all["timestamp"].iloc[n_train]
    split2 = df_all["timestamp"].iloc[n_train + n_val]

    for ax, turbine in zip(axes, turbines):
        col = f"{turbine}_{target}"
        ts, val = df_all["timestamp"], df_all[col]
        ax.axvspan(ts.iloc[0], split1, alpha=0.08, color="steelblue", label="Train")
        ax.axvspan(split1, split2, alpha=0.12, color="orange", label="Val")
        ax.axvspan(split2, ts.iloc[-1], alpha=0.10, color="green", label="Test")
        ax.plot(ts, val, linewidth=0.5, color="steelblue", alpha=0.85)
        ax.axvline(split1, color="darkorange", linewidth=1.2, linestyle="--")
        ax.axvline(split2, color="green", linewidth=1.2, linestyle="--")
        ax.set_ylabel(f"{turbine}\n(kW)", fontsize=9)
        ax.grid(True, alpha=0.25)
        ax.set_title(
            f"{turbine}  |  mean={val.mean():.0f} kW  max={val.max():.0f} kW  "
            f"NaN={val.isna().sum()} ({val.isna().mean()*100:.1f}%)",
            fontsize=9,
            loc="left",
        )

    axes[0].legend(loc="upper right", fontsize=8, ncol=3)
    axes[-1].set_xlabel("Thời gian", fontsize=10)
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(axes[-1].get_xticklabels(), rotation=30, ha="right", fontsize=8)
    fig.suptitle(f"Cột target: {target} — {len(turbines)} Turbines", fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_training_curves(
    history_all: Dict[int, Dict[str, list]],
    pred_lens: List[int],
    save_path: Optional[str] = None,
) -> None:
    """Plot train / val loss curves for each prediction horizon."""
    fig, axes = plt.subplots(1, len(pred_lens), figsize=(15, 3.5), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, pred_len in zip(axes, pred_lens):
        hist = history_all[pred_len]
        ep = range(1, len(hist["train"]) + 1)
        ax.plot(ep, hist["train"], label="Train", color="steelblue")
        ax.plot(ep, hist["val"], label="Val", color="tomato", linestyle="--")
        ax.set_title(f"H={pred_len} ({pred_len*10//60}h{pred_len*10%60:02d}m)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_forecast_one_turbine(
    trained_models: Dict[int, torch.nn.Module],
    pred_lens: List[int],
    df_test: pd.DataFrame,
    test_arr,
    scaler_y,
    turbine: str,
    target: str,
    target_indices: List[int],
    turbines: List[str],
    seq_len_map: Dict[int, int],
    device: torch.device,
    batch_size: int = 32,
    save_path: Optional[str] = None,
) -> None:
    """Plot prediction vs ground truth for one turbine across all horizons."""
    col_idx = turbines.index(turbine)
    feat_idx = target_indices[col_idx]
    gt_ts = df_test["timestamp"].values
    gt_val = df_test[f"{turbine}_{target}"].values

    criterion = torch.nn.MSELoss()
    fig, axes = plt.subplots(len(pred_lens), 1, figsize=(20, 5 * len(pred_lens)), sharey=False)
    axes = np.atleast_1d(axes)

    for ax, pred_len in zip(axes, pred_lens):
        seq_len = seq_len_map[pred_len]
        ds = TSDataset(test_arr, seq_len, pred_len, valid_mask=None)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        _, preds_all, _ = evaluate(trained_models[pred_len], dl, criterion, device)
        preds, _, chunk_sel = select_non_overlap_windows(
            preds_all, preds_all, ds.valid_indices, pred_len
        )
        # Re-evaluate to get correct preds/trues pair
        _, preds_all, trues_all = evaluate(trained_models[pred_len], dl, criterion, device)
        preds, _, chunk_sel = select_non_overlap_windows(
            preds_all, trues_all, ds.valid_indices, pred_len
        )

        vi = ds.valid_indices
        ts_list, p_list = [], []
        for ci, pred_chunk in zip(chunk_sel, preds):
            ts_chunk = df_test["timestamp"].values[vi[ci] + seq_len : vi[ci] + seq_len + pred_len]
            ts_list.append(ts_chunk)
            p_list.append(pred_chunk[:, feat_idx])

        ts_pred = np.concatenate(ts_list)
        p_flat = clip_prediction_kw(
            inverse_target(np.concatenate(p_list), col_idx, scaler_y)
        )

        gt_interp = np.interp(ts_pred.astype("int64"), gt_ts.astype("int64"), gt_val)
        mae_kw = np.mean(np.abs(p_flat - gt_interp))
        rmse_kw = np.sqrt(np.mean((p_flat - gt_interp) ** 2))

        ax.plot(gt_ts, gt_val, label="Ground Truth", color="steelblue", linewidth=0.5, alpha=0.8)
        ax.plot(ts_pred, p_flat, label="Prediction", color="tomato", linewidth=0.6,
                linestyle="--", alpha=0.85)
        ax.set_title(
            f"H={pred_len} ({pred_len*10//60}h{pred_len*10%60:02d}m)  seq={seq_len}  "
            f"MAE={mae_kw:.1f} kW  RMSE={rmse_kw:.1f} kW",
            fontsize=10,
        )
        ax.set_ylabel("Công suất (kW)", fontsize=9)
        ax.set_ylim(top=2500)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(mdates.AutoDateLocator()))

    axes[-1].set_xlabel("Thời gian", fontsize=9)
    fig.suptitle(f"Forecast — Turbine {turbine}: {target}", fontsize=13, y=1.005)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_metrics_bar(
    results_summary: Dict[int, Dict[str, tuple]],
    pred_lens: List[int],
    turbines: List[str],
    save_path: Optional[str] = None,
) -> None:
    """Bar chart: MSE / MAE / RMSE per turbine and horizon."""
    n_horizons = len(pred_lens)
    n_turbines = len(turbines)
    bar_width = 0.18
    x_base = np.arange(n_horizons)
    colors = ["steelblue", "tomato", "seagreen", "darkorchid"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 5))
    for ti, (turbine, color) in enumerate(zip(turbines, colors)):
        mses = [results_summary[pl][turbine][0] for pl in pred_lens]
        maes = [results_summary[pl][turbine][1] for pl in pred_lens]
        rmses = [results_summary[pl][turbine][2] for pl in pred_lens]
        offset = (ti - (n_turbines - 1) / 2) * bar_width
        ax1.bar(x_base + offset, mses, width=bar_width, label=turbine, color=color, alpha=0.85)
        ax2.bar(x_base + offset, maes, width=bar_width, label=turbine, color=color, alpha=0.85)
        ax3.bar(x_base + offset, rmses, width=bar_width, label=turbine, color=color, alpha=0.85)

    horizon_labels = [f"H={pl}\n({pl*10//60}h{pl*10%60:02d}m)" for pl in pred_lens]
    for ax, metric in zip([ax1, ax2, ax3], ["MSE (kW²)", "MAE (kW)", "RMSE (kW)"]):
        ax.set_xticks(x_base)
        ax.set_xticklabels(horizon_labels)
        ax.set_ylabel(metric)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
