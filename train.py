"""Main training entry point for wind turbine power forecasting.

Usage:
    python train.py --config config/config_timebase.yaml
    python train.py --config config/config_itransformer.yaml
    python train.py --config config/config_pmdformer.yaml
"""

import argparse
import math
import os
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm.auto import tqdm

from src.data import build_loaders, load_all_turbines, print_split_summary, split_and_scale
from src.data.dataset import TSDataset
from src.models import build_model, get_timebase_seq_len
from src.training.trainer import (
    compute_metrics,
    evaluate,
    run_training,
    select_non_overlap_windows,
)
from src.visualization.plots import plot_metrics_bar, plot_training_curves
from torch.utils.data import DataLoader


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main(cfg: dict) -> None:
    # ── Device ────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load & preprocess data ─────────────────────────────────────────────────
    data_cfg = cfg["data"]
    df_all = load_all_turbines(
        data_dir=data_cfg["data_dir"],
        turbines=data_cfg["turbines"],
        features=data_cfg["features"],
        target=data_cfg["target"],
    )

    feature_cols = [c for c in df_all.columns if c != "timestamp"]
    target_cols = [f"{t}_{data_cfg['target']}" for t in data_cfg["turbines"]]

    data = split_and_scale(
        df_all,
        feature_cols,
        target_cols,
        train_ratio=data_cfg.get("train_ratio", 0.70),
        val_ratio=data_cfg.get("val_ratio", 0.15),
    )
    print_split_summary(data, data_cfg["turbines"], data_cfg["target"])

    # ── Config shorthands ──────────────────────────────────────────────────────
    train_cfg = cfg["training"]
    model_cfg = cfg["model"]
    paths_cfg = cfg["paths"]

    pred_lens: list = train_cfg["pred_lens"]
    model_name: str = model_cfg["name"]
    lambda_orth: float = train_cfg.get("lambda_orth", 0.0)
    n_variates: int = data["train_arr"].shape[1]

    # ── Run directory ──────────────────────────────────────────────────────────
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"wind_forecasting_{model_name}_{run_ts}"
    run_dir = os.path.join(paths_cfg.get("results_dir", "results"), run_name)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    print(f"\nRun directory : {run_dir}")

    # ── Experiment loop ────────────────────────────────────────────────────────
    results_summary: dict = {}
    history_all: dict = {}
    trained_models: dict = {}
    seq_len_map: dict = {}  # {pred_len: seq_len}

    pred_len_bar = tqdm(pred_lens, desc="Horizons", unit="horizon", dynamic_ncols=True)
    for pred_len in pred_len_bar:
        # Determine seq_len (TimeBase uses dynamic factor; others use fixed value)
        if model_name.lower() == "timebase":
            seq_len = get_timebase_seq_len(
                pred_len,
                model_cfg.get("seq_len_factor", 4),
                model_cfg.get("seg_len", 6),
                model_cfg.get("n_basis", 8),
            )
        else:
            seq_len = model_cfg.get("seq_len", 720)

        seq_len_map[pred_len] = seq_len

        pred_len_bar.set_description(f"Horizon H={pred_len}")
        tqdm.write(f"\n{'='*60}")
        tqdm.write(f"  Horizon H={pred_len}  |  seq_len={seq_len}  |  model={model_name}")
        tqdm.write(f"{'='*60}")

        dl_train, dl_val, dl_test, _, _, ds_test = build_loaders(
            train_arr=data["train_arr"],
            val_arr=data["val_arr"],
            test_arr=data["test_arr"],
            valid_mask_train=data["valid_mask_train"],
            valid_mask_val=data["valid_mask_val"],
            valid_mask_test=data["valid_mask_test"],
            seq_len=seq_len,
            pred_len=pred_len,
            batch_size=train_cfg["batch_size"],
        )

        model = build_model(model_name, seq_len, pred_len, n_variates, model_cfg).to(device)
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        tqdm.write(f"  Trainable parameters: {total_params:,}")

        ckpt_path = os.path.join(ckpt_dir, f"{model_name.lower()}_h{pred_len}.pt")
        history = run_training(
            model=model,
            dl_train=dl_train,
            dl_val=dl_val,
            device=device,
            pred_len=pred_len,
            ckpt_path=ckpt_path,
            lr=train_cfg["lr"],
            epochs=train_cfg["epochs"],
            patience=train_cfg["patience"],
            lambda_orth=lambda_orth,
        )
        history_all[pred_len] = history

        # Load best checkpoint
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        trained_models[pred_len] = model

        # ── Test evaluation (non-overlapping windows) ──────────────────────────
        criterion = torch.nn.MSELoss()
        ds_eval = TSDataset(data["test_arr"], seq_len, pred_len, valid_mask=None)
        dl_eval = DataLoader(
            ds_eval, batch_size=train_cfg["batch_size"], shuffle=False, num_workers=0
        )
        _, preds_all, trues_all = evaluate(model, dl_eval, criterion, device)
        preds, trues, _ = select_non_overlap_windows(
            preds_all, trues_all, ds_eval.valid_indices, pred_len
        )

        turbine_metrics = {}
        turbine_bar = tqdm(
            zip(data_cfg["turbines"], data["target_indices"]),
            desc=f"  H={pred_len} turbines",
            total=len(data_cfg["turbines"]),
            unit="turbine",
            leave=False,
            dynamic_ncols=True,
        )
        for t_idx, (t_name, col_idx) in enumerate(turbine_bar):
            turbine_bar.set_postfix(turbine=t_name)
            mse, mae, rmse, mape = compute_metrics(
                preds,
                trues,
                col_idx,
                t_idx,
                data["scaler_y"],
                train_cfg.get("pred_min_kw", 0.0),
                train_cfg.get("pred_max_kw", 2000.0),
            )
            turbine_metrics[t_name] = (mse, mae, rmse, mape)
            tqdm.write(
                f"  {t_name}: MSE={mse:.2f} kW\u00b2  MAE={mae:.2f} kW  "
                f"RMSE={rmse:.2f} kW  MAPE={mape:.2f}%"
            )
        results_summary[pred_len] = turbine_metrics

    # ── Save metrics CSV ───────────────────────────────────────────────────────
    rows = []
    for pred_len, turbine_metrics in results_summary.items():
        for t_name, (mse, mae, rmse, mape) in turbine_metrics.items():
            rows.append(
                {
                    "Model": model_name,
                    "Horizon (steps)": pred_len,
                    "Horizon (time)": f"{pred_len*10//60}h {pred_len*10%60:02d}min",
                    "Turbine": t_name,
                    "MSE (kW²)": round(mse, 2),
                    "MAE (kW)": round(mae, 2),
                    "RMSE (kW)": round(rmse, 2),
                    "MAPE (%)": round(mape, 2),
                }
            )
    df_results = pd.DataFrame(rows)
    csv_path = os.path.join(run_dir, "metrics_summary.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"\nMetrics saved: {csv_path}")
    print(df_results.to_string(index=False))

    # ── Plots ──────────────────────────────────────────────────────────────────
    plot_training_curves(
        history_all,
        pred_lens,
        save_path=os.path.join(run_dir, "training_curves.png"),
    )
    plot_metrics_bar(
        results_summary,
        pred_lens,
        data_cfg["turbines"],
        save_path=os.path.join(run_dir, "metrics_bar_chart.png"),
    )

    # Copy best checkpoints to models/ directory
    models_dir = paths_cfg.get("models_dir", "models")
    os.makedirs(models_dir, exist_ok=True)
    import shutil
    for pred_len in pred_lens:
        src = os.path.join(ckpt_dir, f"{model_name.lower()}_h{pred_len}.pt")
        dst = os.path.join(models_dir, f"{model_name.lower()}_h{pred_len}.pt")
        shutil.copy2(src, dst)
    print(f"\nBest checkpoints copied to: {models_dir}/")
    print(f"\nDone!  All outputs in: {run_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wind turbine power forecasting trainer")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config_timebase.yaml",
        help="Path to YAML config file",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    main(cfg)
