"""Feature importance analysis utilities."""

from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error
from torch.utils.data import DataLoader

from src.data.dataset import TSDataset
from src.training.trainer import evaluate


def pearson_correlation(
    df_test: pd.DataFrame,
    turbines: List[str],
    features: List[str],
    target: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute |Pearson r| between each feature and the power target (test split).

    Returns:
        corr_matrix : (n_turbines, n_features) array of |r| values
        mean_corr   : (n_features,) average across turbines
    """
    corr_matrix = np.zeros((len(turbines), len(features)))
    for ti, turbine in enumerate(turbines):
        power_vals = df_test[f"{turbine}_{target}"].values
        for fi, feat in enumerate(features):
            feat_vals = df_test[f"{turbine}_{feat}"].values
            mask = np.isfinite(feat_vals) & np.isfinite(power_vals)
            r, _ = pearsonr(feat_vals[mask], power_vals[mask])
            corr_matrix[ti, fi] = abs(r)
    mean_corr = corr_matrix.mean(axis=0)
    return corr_matrix, mean_corr


def plot_pearson_importance(
    corr_matrix: np.ndarray,
    mean_corr: np.ndarray,
    turbines: List[str],
    features: List[str],
    save_path: Optional[str] = None,
) -> None:
    """Bar chart + heatmap of |Pearson r| feature importances."""
    sorted_idx = np.argsort(mean_corr)[::-1]
    fig, (ax_bar, ax_heat) = plt.subplots(1, 2, figsize=(20, 6))

    colors_rg = plt.cm.RdYlGn(np.linspace(0.15, 0.9, len(features)))
    ax_bar.barh(
        [features[i] for i in sorted_idx[::-1]],
        [mean_corr[i] for i in sorted_idx[::-1]],
        color=colors_rg[::-1],
        edgecolor="white",
        linewidth=0.4,
    )
    for rank, i in enumerate(sorted_idx[::-1]):
        ax_bar.text(mean_corr[i] + 0.005, rank, f"{mean_corr[i]:.3f}", va="center", fontsize=8)
    ax_bar.axvline(0.5, color="red", linestyle="--", linewidth=1.2, label="|r| = 0.5")
    ax_bar.set_xlabel("|Pearson r| (avg 4 turbines)", fontsize=10)
    ax_bar.set_title("Feature Importance — Pearson |r|", fontsize=11)
    ax_bar.legend(fontsize=9)
    ax_bar.set_xlim(0, 1.05)
    ax_bar.grid(axis="x", alpha=0.3)

    im = ax_heat.imshow(corr_matrix, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    ax_heat.set_xticks(range(len(features)))
    ax_heat.set_xticklabels(features, rotation=45, ha="right", fontsize=8)
    ax_heat.set_yticks(range(len(turbines)))
    ax_heat.set_yticklabels(turbines, fontsize=9)
    ax_heat.set_title("Heatmap |Pearson r| — Feature × Turbine", fontsize=11)
    plt.colorbar(im, ax=ax_heat, label="|r|")
    for i in range(len(turbines)):
        for j in range(len(features)):
            ax_heat.text(
                j, i, f"{corr_matrix[i,j]:.2f}",
                ha="center", va="center", fontsize=6,
                color="white" if corr_matrix[i, j] > 0.6 else "black",
            )

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def gradient_saliency(
    model: torch.nn.Module,
    test_arr: np.ndarray,
    seq_len: int,
    pred_len: int,
    target_indices: List[int],
    turbines: List[str],
    device: torch.device,
    batch_size: int = 32,
    max_batches: int = 60,
) -> Dict[str, np.ndarray]:
    """
    Compute gradient saliency: sensitivity of the predicted power w.r.t.
    each historical timestep.

    Returns:
        grad_accum : {turbine_name: (seq_len,) array of mean |gradient|}
    """
    model.eval()
    dl = DataLoader(
        TSDataset(test_arr, seq_len, pred_len, valid_mask=None),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    grad_accum = {t: np.zeros(seq_len) for t in turbines}
    n_batches = 0

    for x_b, _ in dl:
        x_b = x_b.to(device).float().requires_grad_(True)
        output = model(x_b)
        pred_b = output[0] if isinstance(output, tuple) else output
        power_loss = sum(pred_b[:, :, idx].sum() for idx in target_indices)
        model.zero_grad()
        power_loss.backward()
        with torch.no_grad():
            g = x_b.grad.abs()
            for t_name, fidx in zip(turbines, target_indices):
                grad_accum[t_name] += g[:, :, fidx].mean(dim=0).cpu().numpy()
        n_batches += 1
        if n_batches >= max_batches:
            break

    for t_name in turbines:
        grad_accum[t_name] /= n_batches
    return grad_accum


def plot_gradient_saliency(
    grad_accum: Dict[str, np.ndarray],
    turbines: List[str],
    seq_len: int,
    pred_len: int,
    smooth: int = 4,
    save_path: Optional[str] = None,
) -> None:
    """Plot gradient saliency for all turbines."""
    t_back = np.arange(-seq_len + 1, 1)
    fig, axes = plt.subplots(len(turbines), 1, figsize=(14, 9), sharex=True)

    for ax, t_name in zip(axes, turbines):
        s = grad_accum[t_name]
        s_sm = np.convolve(s, np.ones(smooth) / smooth, mode="same")
        ax.fill_between(t_back, s_sm, alpha=0.55, color="steelblue")
        ax.plot(t_back, s_sm, color="navy", linewidth=0.9)
        ax.set_ylabel(t_name, fontsize=9)
        ax.grid(True, alpha=0.25)
        peak_t = t_back[np.argmax(s_sm)]
        ax.axvline(
            peak_t,
            color="red",
            linestyle=":",
            linewidth=1,
            label=f"Peak t={peak_t} ({abs(peak_t)*10//60}h{abs(peak_t)*10%60}m ago)",
        )
        ax.legend(fontsize=7, loc="upper left")

    axes[-1].set_xlabel("Bước thời gian (×10 phút) tính đến thời điểm dự báo")
    fig.suptitle(
        f"Gradient Saliency (H={pred_len}, smooth={smooth})", fontsize=12
    )
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
